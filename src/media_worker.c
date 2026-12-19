#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include "media_worker.h"
#include "platform.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MEDIA_TOKEN "VKLLM_FLASHHEAD_TOKEN"
#define MEDIA_AVI "render.avi"
#define MEDIA_SEGMENT_PREFIX MEDIA_AVI "."

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <sddl.h>
#include <wchar.h>
#ifndef PROC_THREAD_ATTRIBUTE_JOB_LIST
#define PROC_THREAD_ATTRIBUTE_JOB_LIST ProcThreadAttributeValue(13, FALSE, TRUE, FALSE)
#endif
typedef struct {
    HANDLE process, job, input, output;
    int retiring;
} MediaChild;

static wchar_t *media_widen(const char *path) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    wchar_t *wide = n > 0 ? malloc((size_t)n * sizeof *wide) : NULL;
    if (wide && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, n)) {
        free(wide);
        wide = NULL;
    }
    return wide;
}

static char *media_narrow(const wchar_t *path) {
    int n = WideCharToMultiByte(CP_UTF8, 0, path, -1, NULL, 0, NULL, NULL);
    char *utf8 = n > 0 ? malloc((size_t)n) : NULL;
    if (utf8 && !WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, n, NULL, NULL)) {
        free(utf8);
        utf8 = NULL;
    }
    return utf8;
}

static char *media_executable(void) {
    wchar_t image[32768];
    DWORD n = GetModuleFileNameW(NULL, image, (DWORD)(sizeof image / sizeof *image));
    return n && n < sizeof image / sizeof *image ? media_narrow(image) : NULL;
}

static char *media_temp_dir(void) {
    wchar_t base[MAX_PATH], temp[MAX_PATH], name[MAX_PATH];
    DWORD n = GetTempPathW(MAX_PATH, temp);
    if (!n || n >= MAX_PATH) return NULL;
    n = GetFullPathNameW(temp, MAX_PATH, base, NULL);
    if (!n || n > MAX_PATH - 55) return NULL;

    HANDLE token = NULL;
    TOKEN_USER *user = NULL;
    LPWSTR sid = NULL;
    PSECURITY_DESCRIPTOR acl = NULL;
    char *dir = NULL;
    DWORD bytes = 0;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) goto done;
    GetTokenInformation(token, TokenUser, NULL, 0, &bytes);
    if (!bytes || !(user = malloc(bytes)) ||
        !GetTokenInformation(token, TokenUser, user, bytes, &bytes) ||
        !ConvertSidToStringSidW(user->User.Sid, &sid)) goto done;

    wchar_t sddl[256];
    int len = swprintf(sddl, sizeof sddl / sizeof *sddl,
                       L"D:P(A;OICI;FA;;;%ls)(A;OICI;FA;;;SY)", sid);
    if (len < 0 || (size_t)len >= sizeof sddl / sizeof *sddl ||
        !ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &acl, NULL))
        goto done;
    SECURITY_ATTRIBUTES sa = {sizeof sa, acl, FALSE};
    static volatile LONG sequence;
    for (int attempt = 0; attempt < 64; ++attempt) {
        len = swprintf(name, MAX_PATH, L"%ls%lsvkfh-%lx-%llx-%lx", base,
                       base[n - 1] == L'\\' ? L"" : L"\\",
                       (unsigned long)GetCurrentProcessId(),
                       (unsigned long long)GetTickCount64(),
                       (unsigned long)InterlockedIncrement(&sequence));
        if (len < 0 || len >= MAX_PATH) break;
        if (CreateDirectoryW(name, &sa)) {
            dir = media_narrow(name);
            if (!dir) RemoveDirectoryW(name);
            break;
        }
        if (GetLastError() != ERROR_ALREADY_EXISTS) break;
    }
done:
    if (acl) LocalFree(acl);
    if (sid) LocalFree(sid);
    free(user);
    if (token) CloseHandle(token);
    return dir;
}

static void media_remove_dir(const char *path) {
    wchar_t *wide = media_widen(path);
    if (wide) RemoveDirectoryW(wide);
    free(wide);
}

/* Pass an explicit application path and quote argv using the CRT rules. */
static wchar_t *media_cmdline(const char *const argv[]) {
    const size_t capacity = 32767;
    wchar_t *cmd = malloc(capacity * sizeof *cmd);
    size_t used = 0;
    if (!cmd) return NULL;
    for (size_t i = 0; argv[i]; ++i) {
        wchar_t *arg = media_widen(argv[i]);
        if (!arg) goto fail;
        size_t n = wcslen(arg);
        if (n > (capacity - 4) / 2 || 2 * n + 4 > capacity - used) {
            free(arg);
            goto fail;
        }
        if (i) cmd[used++] = L' ';
        cmd[used++] = L'"';
        for (const wchar_t *p = arg;;) {
            size_t slashes = 0;
            while (*p == L'\\') { ++slashes; ++p; }
            /* Closing and literal quotes each consume a doubled run. */
            if (!*p || *p == L'"') slashes *= 2;
            while (slashes--) cmd[used++] = L'\\';
            if (!*p) break;
            if (*p == L'"') cmd[used++] = L'\\';
            cmd[used++] = *p++;
        }
        cmd[used++] = L'"';
        free(arg);
    }
    cmd[used] = 0;
    return cmd;
fail:
    free(cmd);
    return NULL;
}

static wchar_t *media_environment(void) {
    wchar_t *source = GetEnvironmentStringsW();
    if (!source) return NULL;
    const wchar_t *end = source;
    while (*end) end += wcslen(end) + 1;
    wchar_t *env = calloc((size_t)(end - source) + 2, sizeof *env);
    const wchar_t token[] = L"VKLLM_FLASHHEAD_TOKEN=";
    if (env) {
        wchar_t *cursor = env;
        for (const wchar_t *p = source; p < end;) {
            size_t n = wcslen(p) + 1;
            if (_wcsnicmp(p, token, sizeof token / sizeof *token - 1)) {
                memcpy(cursor, p, n * sizeof *p);
                cursor += n;
            }
            p += n;
        }
    }
    FreeEnvironmentStringsW(source);
    return env;
}

static void child_close_input(MediaChild *child) {
    if (child->input) CloseHandle(child->input);
    child->input = NULL;
}

static void child_release(MediaChild *child) {
    child_close_input(child);
    if (child->output) CloseHandle(child->output);
    if (child->job) CloseHandle(child->job);
    if (child->process) CloseHandle(child->process);
    memset(child, 0, sizeof *child);
}

/* 0 running, 1 completed, -1 unavailable. */
static int child_status(MediaChild *child, int *code) {
    DWORD status;
    if (!child->process) return -1;
    DWORD wait = WaitForSingleObject(child->process, 0);
    if (wait == WAIT_TIMEOUT) return 0;
    if (wait != WAIT_OBJECT_0 || !GetExitCodeProcess(child->process, &status)) return -1;
    if (code) *code = (int)status;
    return 1;
}

static int child_start(MediaChild *child, const char *const argv[], int protocol) {
    wchar_t *image = media_widen(argv[0]), *cmd = media_cmdline(argv), *env = media_environment();
    wchar_t absolute[32768];
    HANDLE job = NULL, in = NULL, out = NULL, send = NULL, receive = NULL, log = NULL;
    HANDLE nul = INVALID_HANDLE_VALUE;
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    STARTUPINFOEXW sx = {0};
    PROCESS_INFORMATION pi = {0};
    SIZE_T bytes = 0;
    int attrs_ready = 0, started = 0;
    if (!image || !cmd || !env) goto done;
    DWORD len = GetFullPathNameW(image, (DWORD)(sizeof absolute / sizeof *absolute), absolute, NULL);
    if (!len || len >= sizeof absolute / sizeof *absolute) goto done;

    nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                      &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (nul == INVALID_HANDLE_VALUE) goto done;
    HANDLE self = GetCurrentProcess(), stderr_handle = GetStdHandle(STD_ERROR_HANDLE);
    if (stderr_handle && stderr_handle != INVALID_HANDLE_VALUE)
        DuplicateHandle(self, stderr_handle, self, &log, 0, TRUE, DUPLICATE_SAME_ACCESS);
    if (protocol && (!CreatePipe(&in, &send, &sa, 0) ||
                     !CreatePipe(&receive, &out, &sa, 0) ||
                     !SetHandleInformation(send, HANDLE_FLAG_INHERIT, 0) ||
                     !SetHandleInformation(receive, HANDLE_FLAG_INHERIT, 0))) goto done;

    job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit = {0};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof limit))
        goto done;
    InitializeProcThreadAttributeList(NULL, 2, 0, &bytes);
    if (!bytes || !(sx.lpAttributeList = malloc(bytes)) ||
        !InitializeProcThreadAttributeList(sx.lpAttributeList, 2, 0, &bytes)) goto done;
    attrs_ready = 1;
    HANDLE inherit[3];
    size_t count = 0;
    inherit[count++] = protocol ? in : nul;
    if (protocol) inherit[count++] = out;
    if (log) inherit[count++] = log;
    else if (protocol) inherit[count++] = nul;
    if (!UpdateProcThreadAttribute(sx.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherit, count * sizeof *inherit, NULL, NULL) ||
        !UpdateProcThreadAttribute(sx.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                   &job, sizeof job, NULL, NULL)) goto done;

    sx.StartupInfo.cb = sizeof sx;
    sx.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    sx.StartupInfo.wShowWindow = SW_HIDE;
    sx.StartupInfo.hStdInput = protocol ? in : nul;
    sx.StartupInfo.hStdOutput = protocol ? out : nul;
    sx.StartupInfo.hStdError = log ? log : nul;
    /* Share the server's console for render progress, but keep console
       interrupts owned by the server so it can cancel and reap the job. */
    if (!CreateProcessW(absolute, cmd, NULL, NULL, TRUE, CREATE_NEW_PROCESS_GROUP |
                         CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                        env, NULL, &sx.StartupInfo, &pi)) goto done;
    child->input = send; send = NULL;
    child->output = receive; receive = NULL;
    child->process = pi.hProcess;
    child->job = job; job = NULL;
    CloseHandle(pi.hThread);
    started = 1;
done:
    if (in) CloseHandle(in);
    if (out) CloseHandle(out);
    if (send) CloseHandle(send);
    if (receive) CloseHandle(receive);
    if (log) CloseHandle(log);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (job) CloseHandle(job);
    if (attrs_ready) DeleteProcThreadAttributeList(sx.lpAttributeList);
    free(sx.lpAttributeList);
    free(image);
    free(cmd);
    free(env);
    return started ? 0 : -1;
}

static int child_send(MediaChild *child, const char *message, size_t n) {
    /* Exactly one short command can be in the pipe, including at startup. */
    DWORD sent = 0;
    return WriteFile(child->input, message, (DWORD)n, &sent, NULL) && sent == (DWORD)n ? 0 : -1;
}

static int child_read(MediaChild *child, char *buf, size_t cap) {
    DWORD ready = 0, got = 0;
    if (!PeekNamedPipe(child->output, NULL, 0, NULL, &ready, NULL)) return -1;
    if (!ready) return 0;
    return ReadFile(child->output, buf, ready < (DWORD)cap ? ready : (DWORD)cap, &got, NULL)
        && got ? (int)got : -1;
}

static void child_retire(MediaChild *child) {
    if (!child->process || child->retiring) return;
    child_close_input(child);
    TerminateJobObject(child->job, 1);
    CloseHandle(child->job);
    child->job = NULL;
    child->retiring = 1;
}

static int child_retired(MediaChild *child) {
    if (!child->retiring) return 1;
    if (!child_status(child, NULL)) return 0;
    child_release(child);
    return 1;
}

static void child_destroy(MediaChild *child) {
    child_retire(child);
    if (child->process) WaitForSingleObject(child->process, INFINITE);
    child_release(child);
}

#else
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

typedef struct {
    pid_t pid;
    int input, output, retiring, has_reaper;
    pthread_t reaper;
    atomic_int reaped;
} MediaChild;

static char *media_executable(void) {
#ifdef __linux__
    return strdup("/proc/self/exe"); /* resolves to the calling process after fork */
#elif defined(__APPLE__)
    uint32_t capacity = 0;
    _NSGetExecutablePath(NULL, &capacity);
    char *path = capacity ? malloc(capacity) : NULL;
    char *result = path && !_NSGetExecutablePath(path, &capacity) ? realpath(path, NULL) : NULL;
    free(path);
    return result;
#else
    return NULL;
#endif
}

static char *media_temp_dir(void) {
    const char *base = getenv("TMPDIR");
    if (!base || base[0] != '/') base = "/tmp";
    size_t capacity = strlen(base) + sizeof "/vkfh-XXXXXX";
    char *path = malloc(capacity);
    if (!path) return NULL;
    snprintf(path, capacity, "%s/vkfh-XXXXXX", base);
    if (mkdtemp(path)) return path;
    free(path);
    return NULL;
}

static void media_remove_dir(const char *path) {
    rmdir(path);
}

static char **media_environment(void) {
    extern char **environ;
    size_t count = 0;
    while (environ[count]) ++count;
    char **env = calloc(count + 1, sizeof *env);
    if (!env) return NULL;
    const char token[] = MEDIA_TOKEN "=";
    size_t kept = 0;
    for (size_t i = 0; i < count; ++i)
        if (strncmp(environ[i], token, sizeof token - 1)) env[kept++] = environ[i];
    return env;
}

static int media_private_fd(int fd) {
    if (fd < 0) return -1;
    if (fd > STDERR_FILENO && !fcntl(fd, F_SETFD, FD_CLOEXEC)) return fd;
    int safe = fd <= STDERR_FILENO ? fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1) : -1;
    close(fd);
    return safe;
}

static int media_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL);
    return flags < 0 ? -1 : fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

/* Closing unrelated descriptors protects sockets and unrelated child pipes,
   including ones opened without FD_CLOEXEC. */
static void media_close_fds(long maxfd) {
#if defined(__linux__) && defined(SYS_close_range)
    if (!syscall(SYS_close_range, 3u, UINT_MAX, 0u)) return;
#endif
    for (int fd = 3; fd < maxfd; ++fd) close(fd);
}

static void child_close_input(MediaChild *child) {
    if (child->input >= 0) close(child->input);
    child->input = -1;
}

static void child_release(MediaChild *child) {
    child_close_input(child);
    if (child->output >= 0) close(child->output);
    child->output = -1;
    child->pid = 0;
    child->retiring = child->has_reaper = 0;
}

/* 0 running, 1 completed, -1 unavailable. Called only by the wait owner. */
static int child_status(MediaChild *child, int *code) {
    if (!child->pid) return -1;
    int status;
    pid_t pid;
    do pid = waitpid(child->pid, &status, WNOHANG); while (pid < 0 && errno == EINTR);
    if (!pid) return 0;
    child->pid = 0;
    if (pid < 0) return -1;
    if (code) *code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return 1;
}

static int child_start(MediaChild *child, const char *const argv[], int protocol) {
    int in[] = {-1, -1}, out[] = {-1, -1}, nullfd = -1, log = -1;
    char **env = media_environment();
    pid_t pid = -1;
    long maxfd = sysconf(_SC_OPEN_MAX);
    if (!env || maxfd <= 3 || maxfd > INT_MAX) goto done;
    nullfd = media_private_fd(open("/dev/null", O_RDWR | O_CLOEXEC));
    if (nullfd < 0) goto done;
    log = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    if (protocol) {
#ifdef __linux__
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, in) || pipe2(out, O_CLOEXEC))
            goto done;
#else
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, in) || pipe(out)) goto done;
        int one = 1;
        if (setsockopt(in[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one)) goto done;
#endif
        for (int i = 0; i < 2; ++i) {
            in[i] = media_private_fd(in[i]);
            out[i] = media_private_fd(out[i]);
            if (in[i] < 0 || out[i] < 0) goto done;
        }
        if (media_nonblocking(in[0]) || media_nonblocking(out[0])) goto done;
    }
#ifdef __linux__
    pid_t parent = getpid();
#endif
    pid = fork();
    if (!pid) {
#ifdef __linux__
        /* Linux's parent-death signal follows the creating thread. The
           renderer outlives a request thread and exits on control-pipe EOF.
           FFmpeg has the same lifetime as the request that launched it. */
        if ((!protocol && prctl(PR_SET_PDEATHSIG, SIGKILL)) || getppid()!=parent) _exit(127);
#endif
        if (setpgid(0, 0) ||
            dup2(protocol ? in[1] : nullfd, STDIN_FILENO) < 0 ||
            dup2(protocol ? out[1] : nullfd, STDOUT_FILENO) < 0 ||
            dup2(log >= 0 ? log : nullfd, STDERR_FILENO) < 0) _exit(127);
        media_close_fds(maxfd);
        execve(argv[0], (char *const *)argv, env);
        _exit(127);
    }
    if (pid > 0) {
        (void)setpgid(pid, pid);
        child->pid = pid;
        child->input = in[0]; in[0] = -1;
        child->output = out[0]; out[0] = -1;
    }
done:
    for (int i = 0; i < 2; ++i) {
        if (in[i] >= 0) close(in[i]);
        if (out[i] >= 0) close(out[i]);
    }
    if (log >= 0) close(log);
    if (nullfd >= 0) close(nullfd);
    free(env);
    return pid > 0 ? 0 : -1;
}

static int child_send(MediaChild *child, const char *message, size_t n) {
    int flags = 0;
#ifdef __linux__
    flags = MSG_NOSIGNAL;
#endif
    ssize_t sent;
    do sent = send(child->input, message, n, flags); while (sent < 0 && errno == EINTR);
    return sent == (ssize_t)n ? 0 : -1;
}

static int child_read(MediaChild *child, char *buf, size_t cap) {
    ssize_t got = read(child->output, buf, cap);
    if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return 0;
    return got > 0 ? (int)got : -1;
}

static void *child_reap(void *arg) {
    MediaChild *child = arg;
    while (waitpid(child->pid, NULL, 0) < 0 && errno == EINTR) {}
    atomic_store(&child->reaped, 1);
    return NULL;
}

static void child_retire(MediaChild *child) {
    if (child->retiring) return;
    child_close_input(child);
    if (child_status(child, NULL) != 0) {
        child_release(child);
        return;
    }
    /* The unreaped direct child owns the PID. Kill its process group even
       when the renderer happens to be waiting on a backend helper. */
    if (kill(-child->pid, SIGKILL)) kill(child->pid, SIGKILL);
    child->retiring = 1;
    atomic_store(&child->reaped, 0);
    child->has_reaper = !pthread_create(&child->reaper, NULL, child_reap, child);
}

static int child_retired(MediaChild *child) {
    if (!child->retiring) return 1;
    if (child->has_reaper) {
        if (!atomic_load(&child->reaped)) return 0;
        pthread_join(child->reaper, NULL);
    } else if (!child_status(child, NULL)) return 0;
    child_release(child);
    return 1;
}

static void child_destroy(MediaChild *child) {
    child_retire(child);
    if (child->has_reaper) pthread_join(child->reaper, NULL);
    else if (child->pid)
        while (waitpid(child->pid, NULL, 0) < 0 && errno == EINTR) {}
    child_release(child);
}
#endif

struct media_worker {
    MediaChild renderer, encoder;
    char **renderer_argv;
    char *dir, *exe, *input, *audio, *avi, *mp4;
};

static char *media_path(const char *dir, const char *name) {
    size_t capacity = strlen(dir) + strlen(name) + 2;
    char *path = malloc(capacity);
    if (path) snprintf(path, capacity, "%s/%s", dir, name);
    return path;
}

int media_worker_remove(const char *path) {
    return history_unlink(path);
}

static int media_segments(media_worker *worker, int remove) {
    int status = 0;
#ifdef _WIN32
    char *pattern = media_path(worker->dir, MEDIA_SEGMENT_PREFIX "*");
    wchar_t *wide = pattern ? media_widen(pattern) : NULL;
    free(pattern);
    if (!wide) return -1;
    WIN32_FIND_DATAW file;
    HANDLE find = FindFirstFileW(wide, &file);
    DWORD error = GetLastError();
    free(wide);
    if (find == INVALID_HANDLE_VALUE) return error == ERROR_FILE_NOT_FOUND ? 0 : -1;
    do {
        if (!remove) { status = 1; break; }
        char *leaf = media_narrow(file.cFileName);
        char *path = leaf ? media_path(worker->dir, leaf) : NULL;
        if (!path || media_worker_remove(path)) status = -1;
        free(path);
        free(leaf);
        if (FindNextFileW(find, &file)) continue;
        if (GetLastError() != ERROR_NO_MORE_FILES) status = -1;
        break;
    } while (1);
    FindClose(find);
#else
    DIR *dir = opendir(worker->dir);
    if (!dir) return -1;
    for (;;) {
        errno = 0;
        const struct dirent *entry = readdir(dir);
        if (!entry) {
            if (errno) status = -1;
            break;
        }
        if (strncmp(entry->d_name, MEDIA_SEGMENT_PREFIX, sizeof MEDIA_SEGMENT_PREFIX - 1)) continue;
        if (!remove) { status = 1; break; }
        char *path = media_path(worker->dir, entry->d_name);
        if (!path || media_worker_remove(path)) status = -1;
        free(path);
    }
    closedir(dir);
#endif
    return status;
}

static int media_clear_paths(media_worker *worker) {
    const char *files[] = {worker->input, worker->audio, worker->avi, worker->mp4};
    int status = 0;
    for (size_t i = 0; i < sizeof files / sizeof *files; ++i)
        if (files[i] && media_worker_remove(files[i])) status = -1;
    if (worker->dir && media_segments(worker, 1)) status = -1;
    return status;
}

static void media_free_argv(char **argv) {
    if (!argv) return;
    for (size_t i = 0; argv[i]; ++i) free(argv[i]);
    free(argv);
}

static char **media_copy_argv(const char *const argv[]) {
    size_t count = 0;
    while (argv[count]) ++count;
    char **copy = calloc(count + 1, sizeof *copy);
    if (!copy) return NULL;
    for (size_t i = 0; i < count; ++i) {
        size_t n = strlen(argv[i]) + 1;
        copy[i] = malloc(n);
        if (!copy[i]) { media_free_argv(copy); return NULL; }
        memcpy(copy[i], argv[i], n);
    }
    return copy;
}

static int media_same_argv(const char *const a[], char **b) {
    if (!b) return 0;
    while (*a && *b && !strcmp(*a, *b)) { ++a; ++b; }
    return !*a && !*b;
}

media_worker *media_worker_create(void) {
    media_worker *worker = calloc(1, sizeof *worker);
    if (!worker) return NULL;
#ifndef _WIN32
    worker->renderer.input = worker->renderer.output = -1;
    worker->encoder.input = worker->encoder.output = -1;
    atomic_init(&worker->renderer.reaped, 0);
    atomic_init(&worker->encoder.reaped, 0);
#endif
    worker->exe = media_executable();
    worker->dir = media_temp_dir();
    if (worker->dir) {
        worker->input = media_path(worker->dir, "portrait.img");
        worker->audio = media_path(worker->dir, "audio.wav");
        worker->avi = media_path(worker->dir, MEDIA_AVI);
        worker->mp4 = media_path(worker->dir, "render.mp4");
    }
    if (worker->exe && worker->input && worker->audio && worker->avi && worker->mp4)
        return worker;
    media_worker_destroy(worker);
    return NULL;
}

void media_worker_destroy(media_worker *worker) {
    if (!worker) return;
    child_destroy(&worker->renderer);
    child_destroy(&worker->encoder);
    media_free_argv(worker->renderer_argv);
    media_clear_paths(worker);
    if (worker->dir) media_remove_dir(worker->dir);
    free(worker->dir);
    free(worker->exe);
    free(worker->input);
    free(worker->audio);
    free(worker->avi);
    free(worker->mp4);
    free(worker);
}

const char *media_worker_exe_path(const media_worker *worker) { return worker->exe; }
const char *media_worker_input_path(const media_worker *worker) { return worker->input; }
const char *media_worker_audio_path(const media_worker *worker) { return worker->audio; }
const char *media_worker_avi_path(const media_worker *worker) { return worker->avi; }
const char *media_worker_mp4_path(const media_worker *worker) { return worker->mp4; }

int media_worker_segments_left(media_worker *worker) {
    return media_segments(worker, 0);
}

int media_worker_clear_files(media_worker *worker) {
    /* Do not reuse paths while a terminated child can still hold an open
       file or be inside a kernel call. Normally both exits are immediate. */
    double until = now_sec() + 0.025;
    do {
        int render_done = child_retired(&worker->renderer);
        int encode_done = child_retired(&worker->encoder);
        if (render_done && encode_done) return media_clear_paths(worker);
        sleep_ms(1);
    } while (now_sec() < until);
    return -1;
}

static media_worker_result media_check(double deadline, media_worker_poll_fn poll, void *ctx) {
    if (!(now_sec() < deadline)) return MEDIA_WORKER_TIMEOUT;
    if (poll && poll(ctx)) return MEDIA_WORKER_CANCELLED;
    return now_sec() < deadline ? MEDIA_WORKER_OK : MEDIA_WORKER_TIMEOUT;
}

static media_worker_result media_wait(MediaChild *child, int retiring, double deadline,
                                      media_worker_poll_fn poll, void *ctx) {
    for (;;) {
        media_worker_result result = media_check(deadline, poll, ctx);
        if (result != MEDIA_WORKER_OK) return result;
        if (retiring) {
            if (child_retired(child)) return MEDIA_WORKER_OK;
        } else {
            int code = -1;
            int status = child_status(child, &code);
            if (status) return status > 0 && code == 0 ? MEDIA_WORKER_OK : MEDIA_WORKER_ERROR;
        }
        sleep_ms(2);
    }
}

static media_worker_result media_reply(MediaChild *child, double deadline,
                                       media_worker_poll_fn poll, void *ctx) {
    char reply[5];
    size_t count = 0;
    for (;;) {
        media_worker_result result = media_check(deadline, poll, ctx);
        if (result != MEDIA_WORKER_OK) return result;
        int got = child_read(child, reply + count, sizeof reply - count);
        if (got < 0) return MEDIA_WORKER_ERROR;
        count += (size_t)got;
        if (count > 4 || (count && reply[0] != 'O') || (count > 1 && reply[1] != 'K'))
            return MEDIA_WORKER_ERROR;
        if (count == 3 && reply[2] == '\n') return MEDIA_WORKER_OK;
        if (count == 4)
            return reply[2] == '\r' && reply[3] == '\n' ? MEDIA_WORKER_OK : MEDIA_WORKER_ERROR;
        if (!got) sleep_ms(10);
    }
}

static void media_reset_renderer(media_worker *worker) {
    child_retire(&worker->renderer);
    media_free_argv(worker->renderer_argv);
    worker->renderer_argv = NULL;
}

media_worker_result media_worker_render(media_worker *worker, const char *const argv[],
                                       unsigned seed, int persistent, double deadline,
                                       media_worker_poll_fn poll, void *ctx) {
    if (!worker || !argv || !argv[0] || strcmp(argv[0], worker->exe) || seed > INT_MAX)
        return MEDIA_WORKER_ERROR;
    MediaChild *child = &worker->renderer;
    int reuse = persistent && media_same_argv(argv, worker->renderer_argv) &&
                !child->retiring && child_status(child, NULL) == 0;
    media_worker_result result = media_check(deadline, poll, ctx);
    if (result != MEDIA_WORKER_OK) goto failed;
    if (!reuse) {
        media_reset_renderer(worker);
        result = media_wait(child, 1, deadline, poll, ctx);
        if (result != MEDIA_WORKER_OK) goto failed;
        result = MEDIA_WORKER_ERROR;
        if (persistent && !(worker->renderer_argv = media_copy_argv(argv))) goto failed;
        if (child_start(child, argv, 1)) goto failed;
    }
    result = media_check(deadline, poll, ctx);
    if (result != MEDIA_WORKER_OK) goto failed;
    char request[20];
    int n = snprintf(request, sizeof request, "RUN %u\n", seed);
    if (n <= 0 || (size_t)n >= sizeof request || child_send(child, request, (size_t)n)) {
        result = MEDIA_WORKER_ERROR;
        goto failed;
    }
    result = media_reply(child, deadline, poll, ctx);
    if (result != MEDIA_WORKER_OK) goto failed;
    if (!persistent) {
        child_close_input(child);
        result = media_wait(child, 0, deadline, poll, ctx);
        if (result != MEDIA_WORKER_OK) goto failed;
        child_release(child);
    }
    result = media_check(deadline, poll, ctx);
    if (result == MEDIA_WORKER_OK) return result;
failed:
    media_reset_renderer(worker);
    return result;
}

static int media_is_avi(media_worker *worker, const char *path) {
    if (!path) return 0;
    size_t n = strlen(worker->avi);
    if (strncmp(worker->avi, path, n)) return 0;
    if (!path[n]) return 1;
    if (strlen(path + n) != 11 || path[n] != '.' || strcmp(path + n + 7, ".avi")) return 0;
    for (size_t i = 1; i <= 6; ++i)
        if (path[n + i] < '0' || path[n + i] > '9') return 0;
    return 1;
}

media_worker_result media_worker_encode(media_worker *worker, const char *ffmpeg,
                                       const char *avi_input, double deadline,
                                       media_worker_poll_fn poll, void *ctx) {
    if (!worker || !ffmpeg || !*ffmpeg || !media_is_avi(worker, avi_input)) return MEDIA_WORKER_ERROR;
    MediaChild *child = &worker->encoder;
    media_worker_result result = media_wait(child, 1, deadline, poll, ctx);
    if (result != MEDIA_WORKER_OK) return result;
    const char *const argv[] = {
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror", "-n",
        "-protocol_whitelist", "file", "-f", "avi", "-i", avi_input,
        "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264",
        "-preset", "veryfast", "-pix_fmt", "yuv420p", "-threads", "2",
        "-c:a", "aac", "-movflags", "+faststart", worker->mp4, NULL
    };
    if (child_start(child, argv, 0)) return MEDIA_WORKER_ERROR;
    result = media_wait(child, 0, deadline, poll, ctx);
    if (result == MEDIA_WORKER_OK) child_release(child);
    else child_retire(child);
    return result;
}
