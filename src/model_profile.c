#ifndef _WIN32
#define _GNU_SOURCE
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#elif !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0600
#endif

#include "model_profile.h"
#include "platform.h"
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#include <fcntl.h>
#include <io.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#endif
#endif

#define PROFILE_PREFIX "# vklm-model-profile-v1 "
#define HASH_START UINT64_C(14695981039346656037)
static const char profile_suffix[] = ".ini";

static uint64_t hash_bytes(uint64_t hash, const void *bytes, size_t size) {
    const unsigned char *p = bytes;
    for (size_t i = 0; i < size; ++i)
        hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    return hash;
}

#ifdef _WIN32
typedef HANDLE ProfileFile;
typedef BY_HANDLE_FILE_INFORMATION ProfileStat;

/* A generated sidecar is a regular file. The model itself may be a symlink. */
static int open_file(const char *path, int follow, ProfileFile *file, ProfileStat *info) {
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    wchar_t *wide = count ? malloc((size_t)count * sizeof *wide) : NULL;
    if (!wide) return -1;
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, count);
    HANDLE h = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, follow ? 0 : FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    DWORD error = h == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
    free(wide);
    if (h == INVALID_HANDLE_VALUE)
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? 0 : -1;
    if (GetFileType(h) != FILE_TYPE_DISK || !GetFileInformationByHandle(h, info) ||
        (info->dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        CloseHandle(h);
        return -1;
    }
    *file = h;
    return 1;
}

static void close_file(ProfileFile file) { CloseHandle(file); }

static int read_prefix(ProfileFile file, void *bytes, unsigned size) {
    DWORD got = 0;
    return ReadFile(file, bytes, size, &got, NULL) ? (int)got : -1;
}

static uint64_t file_hash(const ProfileStat *info) {
    const DWORD fields[] = {info->dwVolumeSerialNumber, info->nFileIndexHigh, info->nFileIndexLow,
                            info->nFileSizeHigh, info->nFileSizeLow,
                            info->ftLastWriteTime.dwHighDateTime, info->ftLastWriteTime.dwLowDateTime};
    return hash_bytes(HASH_START, fields, sizeof fields);
}

static int resolved_path(ProfileFile file, const char *model, char *path, size_t cap) {
    (void)model;
    DWORD count = GetFinalPathNameByHandleW(file, NULL, 0, FILE_NAME_NORMALIZED);
    wchar_t *wide = count ? malloc((size_t)count * sizeof *wide) : NULL;
    if (!wide) return -1;
    DWORD n = GetFinalPathNameByHandleW(file, wide, count, FILE_NAME_NORMALIZED);
    /* Return a familiar drive path when it fits the Win32 limit. */
    if (n > 6 && n < count && n < MAX_PATH - 40 && !wcsncmp(wide,L"\\\\?\\",4) && wide[5]==L':') {
        memmove(wide,wide+4,(size_t)(n-3)*sizeof *wide);
        n-=4;
    }
    const wchar_t *leaf = n && n < count ? wcsrchr(wide, L'\\') : NULL;
    /* A stream name refers to part of an existing file rather than a sibling. */
    int len = leaf && !wcschr(leaf + 1, L':')
              ? WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, NULL, 0, NULL, NULL) : 0;
    int rc = len > 0 && (size_t)len <= cap &&
             WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, path, len, NULL, NULL)
             ? 0 : -1;
    free(wide);
    return rc;
}

static uint64_t display_hash(void) {
    /* The OS populates this volatile map for installed video devices. */
    HKEY key;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DEVICEMAP\\VIDEO", 0, KEY_READ, &key))
        return 0;
    uint64_t hash = 0;
    for (DWORD i = 0; i < 256; ++i) {
        wchar_t name[80];
        BYTE data[1024];
        DWORD namesz = (DWORD)(sizeof name / sizeof *name), size = sizeof data, type;
        LONG rc = RegEnumValueW(key, i, name, &namesz, NULL, &type, data, &size);
        if (rc == ERROR_NO_MORE_ITEMS) break;
        if (rc == ERROR_SUCCESS && type == REG_SZ && namesz >= 13 &&
            !wcsncmp(name, L"\\Device\\Video", 13))
            hash += hash_bytes(HASH_START, data, size);
    }
    RegCloseKey(key);
    return hash;
}

#else
typedef int ProfileFile;
typedef struct stat ProfileStat;

static int open_file(const char *path, int follow, ProfileFile *file, ProfileStat *info) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | (follow ? 0 : O_NOFOLLOW));
    if (fd < 0) return errno == ENOENT ? 0 : -1;
    if (fstat(fd, info) || !S_ISREG(info->st_mode)) {
        close(fd);
        return -1;
    }
    *file = fd;
    return 1;
}

static void close_file(ProfileFile file) { close(file); }

static int read_prefix(ProfileFile file, void *bytes, unsigned size) {
    unsigned used = 0;
    while (used < size) {
        ssize_t got = read(file, (char *)bytes + used, size - used);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) return -1;
        if (got == 0) break;
        used += (unsigned)got;
    }
    return (int)used;
}

static uint64_t file_hash(const ProfileStat *info) {
#ifdef __APPLE__
    const struct timespec modified = info->st_mtimespec;
#else
    const struct timespec modified = info->st_mtim;
#endif
    const uint64_t fields[] = {(uint64_t)info->st_dev, (uint64_t)info->st_ino, (uint64_t)info->st_size,
                               (uint64_t)modified.tv_sec, (uint64_t)modified.tv_nsec};
    return hash_bytes(HASH_START, fields, sizeof fields);
}

static int resolved_path(ProfileFile file, const char *model, char *path, size_t cap) {
    (void)file;
    char *resolved = realpath(model, NULL);
    if (!resolved) return -1;
    size_t len = strlen(resolved) + 1;
    if (len <= cap) memcpy(path, resolved, len);
    free(resolved);
    return len <= cap ? 0 : -1;
}

static uint64_t display_hash(void) {
    uint64_t hash = 0;
#ifdef __linux__
    /* Each uevent carries the device's driver and hardware IDs when available. */
    DIR *drm = opendir("/sys/class/drm");
    if (!drm) return 0;
    struct dirent *entry;
    while ((entry = readdir(drm)) != NULL) {
        const char *name = entry->d_name;
        if (strncmp(name, "card", 4)) continue;
        size_t digits = strspn(name + 4, "0123456789");
        if (!digits || name[4 + digits]) continue;
        char path[128];
        int len = snprintf(path, sizeof path, "/sys/class/drm/%s/device/uevent", name);
        if (len < 0 || (size_t)len >= sizeof path) continue;
        FILE *f = fopen(path, "rb");
        if (!f) continue;
        char data[1024];
        size_t used = fread(data, 1, sizeof data, f);
        if (used && !ferror(f)) hash += hash_bytes(HASH_START, data, used);
        fclose(f);
    }
    closedir(drm);
#endif
    return hash;
}
#endif

FILE *model_profile_open(const char *path) {
    ProfileFile file; ProfileStat stat;
    if (open_file(path,0,&file,&stat)!=1) { errno=EINVAL; return NULL; }
#ifdef _WIN32
    int fd=_open_osfhandle((intptr_t)file,_O_RDONLY|_O_BINARY);
    if (fd<0) { CloseHandle(file); return NULL; }
    FILE *f=_fdopen(fd,"rb");
    if (!f) _close(fd);
#else
    FILE *f=fdopen(file,"rb");
    if (!f) close(file);
#endif
    return f;
}

int model_profile_path(const char *model, char *path, size_t cap) {
    if (!model || !*model || !path || cap <= sizeof profile_suffix) return -1;
    ProfileFile file;
    ProfileStat info;
    if (open_file(model, 1, &file, &info) != 1) return -1;
    int rc = resolved_path(file, model, path, cap - (sizeof profile_suffix - 1));
    close_file(file);
    if (!rc) memcpy(path + strlen(path), profile_suffix, sizeof profile_suffix);
    return rc;
}

int model_profile_stamp(const char *model, char *stamp, size_t cap) {
    if (!model || !*model || !stamp || !cap) return -1;
    ProfileFile file;
    ProfileStat info;
    if (open_file(model, 1, &file, &info) != 1) return -1;
    unsigned char prefix[4096];
    int len = read_prefix(file, prefix, sizeof prefix);
    close_file(file);
    if (len <= 0) return -1;
    uint64_t model_id = hash_bytes(file_hash(&info), prefix, (size_t)len);
    char brand[128] = {0};
    cpu_brand(brand, sizeof brand);
    const char *isa = cpu_isa_name();
    const int cores[] = {cpu_count(), cpu_threads()};
    uint64_t cpu_id = hash_bytes(HASH_START, brand, strlen(brand) + 1);
    cpu_id = hash_bytes(cpu_id, isa, strlen(isa) + 1);
    cpu_id = hash_bytes(cpu_id, cores, sizeof cores);
    len = snprintf(stamp, cap, PROFILE_PREFIX "%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64,
                   model_id, cpu_id, sys_ram_total(), display_hash());
    return len >= 0 && (size_t)len < cap ? 0 : -1;
}

/* Validate a complete first line with four fixed-width hex fields. Comparing
   bytes rejects embedded NULs and preserves the remainder of the INI verbatim. */
static int read_header(const char *path, char line[MODEL_PROFILE_STAMP_CAP]) {
    if (!path || !*path) return -1;
    ProfileFile file;
    ProfileStat info;
    int rc = open_file(path, 0, &file, &info);
    if (rc != 1) return rc;
    int got = read_prefix(file, line, MODEL_PROFILE_STAMP_CAP);
    close_file(file);
    if (got <= 0) return -1;
    char *end = memchr(line, '\n', (size_t)got);
    if (!end) return -1;
    if (end > line && end[-1] == '\r') --end;
    const size_t prefix = sizeof PROFILE_PREFIX - 1;
    if (end - line != (ptrdiff_t)(prefix + 4 * 16 + 3) || memcmp(line, PROFILE_PREFIX, prefix))
        return -1;
    for (char *p = line + prefix; p < end; ++p) {
        if ((p - line - (ptrdiff_t)prefix) % 17 == 16) {
            if (*p != ' ') return -1;
        } else if (!*p || !strchr("0123456789abcdef", *p)) return -1;
    }
    *end = '\0';
    return 1;
}

int model_profile_match(const char *path, const char *stamp) {
    char line[MODEL_PROFILE_STAMP_CAP];
    int rc = read_header(path, line);
    return rc == 1 && (!stamp || strcmp(line, stamp)) ? -1 : rc;
}

int model_profile_owned(const char *path) {
    char line[MODEL_PROFILE_STAMP_CAP];
    return read_header(path, line);
}
