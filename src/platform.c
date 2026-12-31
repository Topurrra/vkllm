#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include "platform.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <inttypes.h>
#ifdef _WIN32
#include <wctype.h>
#include <io.h>
#include <fcntl.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <dirent.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define ARCH_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ARCH_ARM64 1
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

/* ------------------------------------------------------------------ atomics */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif
typedef volatile LONG atomic_t;
static LONG at_load(atomic_t *p) { return InterlockedCompareExchange((LONG volatile *)p, 0, 0); }
static LONG at_inc(atomic_t *p) { return InterlockedIncrement((LONG volatile *)p); } /* returns new */
static LONG at_dec(atomic_t *p) { return InterlockedDecrement((LONG volatile *)p); }
static void at_store(atomic_t *p, LONG v) { InterlockedExchange((LONG volatile *)p, v); }
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
typedef volatile int atomic_t;
static int at_load(atomic_t *p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static int at_inc(atomic_t *p) { return __atomic_add_fetch(p, 1, __ATOMIC_SEQ_CST); }
static int at_dec(atomic_t *p) { return __atomic_sub_fetch(p, 1, __ATOMIC_SEQ_CST); }
static void at_store(atomic_t *p, int v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
#endif

/* ------------------------------------------------------------------ files */
/* Counts successful map_file views, including distinct views of the same
   file. OS resident bytes and allocation requests are different quantities. */
static int report_enabled, view_invalid;
static uint64_t view_live, view_peak;
#ifdef _WIN32
static SRWLOCK view_lock=SRWLOCK_INIT;
#define VIEW_ENTER() AcquireSRWLockExclusive(&view_lock)
#define VIEW_LEAVE() ReleaseSRWLockExclusive(&view_lock)
#else
static pthread_mutex_t view_lock=PTHREAD_MUTEX_INITIALIZER;
#define VIEW_ENTER() pthread_mutex_lock(&view_lock)
#define VIEW_LEAVE() pthread_mutex_unlock(&view_lock)
#endif
static void report_view(uint64_t bytes,int add,int ok) {
    if (!report_enabled) return;
    VIEW_ENTER();
    if (!ok || (add ? bytes>UINT64_MAX-view_live : bytes>view_live)) view_invalid=1;
    else if (!view_invalid) {
        view_live=add ? view_live+bytes : view_live-bytes;
        if (view_live>view_peak) view_peak=view_live;
    }
    VIEW_LEAVE();
}
static const char *report_value(char *buf,int valid,uint64_t value) {
    if (!valid) return "unknown";
    snprintf(buf,24,"%" PRIu64,value);
    return buf;
}
int sys_memory_reporting(void) { return report_enabled; }
void sys_memory_report(const char *route,const char *boundary) {
    if (!report_enabled) return;
    SysMemorySnapshot m;
    sys_memory_snapshot(&m);
    VIEW_ENTER();
    uint64_t live=view_live, peak=view_peak;
    int valid=!view_invalid;
    VIEW_LEAVE();
#ifdef _WIN32
    unsigned long pid=(unsigned long)GetCurrentProcessId();
#else
    unsigned long pid=(unsigned long)getpid();
#endif
    char b[9][24];
#ifdef __APPLE__
    /* Collect only for an explicit report. Footprint overlaps RSS and mapped
       memory and must never be added to either by the planner. */
    task_vm_info_data_t task = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    int footprint_known = task_info(mach_task_self(), TASK_VM_INFO,
        (task_info_t)&task, &count) == KERN_SUCCESS && count >= TASK_VM_INFO_REV1_COUNT;
    char footprint[24];
#endif
    fprintf(stderr,"MEMORY_PROCESS pid=%lu route=%s boundary=%s units=bytes"
            " mapped_views=%s mapped_views_peak=%s rss=%s rss_os_peak=%s private_commit=%s"
            " commit_room=%s host_available=%s host_free=%s host_total=%s"
#ifdef __APPLE__
            " host_available_source=mach_vm_estimate phys_footprint=%s"
#endif
            "\n",
            pid,route,boundary,report_value(b[0],valid,live),report_value(b[1],valid,peak),
            report_value(b[2],m.valid&SYS_MEM_RSS_CURRENT,m.rss_current_bytes),
            report_value(b[3],m.valid&SYS_MEM_RSS_PEAK,m.rss_peak_bytes),
            report_value(b[4],m.valid&SYS_MEM_PRIVATE_COMMIT,m.private_commit_bytes),
            report_value(b[5],m.valid&SYS_MEM_COMMIT_ROOM,m.commit_room_bytes),
            report_value(b[6],m.valid&SYS_MEM_HOST_AVAILABLE,m.host_available_bytes),
            report_value(b[7],m.valid&SYS_MEM_HOST_FREE,m.host_free_bytes),
            report_value(b[8],m.valid&SYS_MEM_HOST_TOTAL,m.host_total_bytes)
#ifdef __APPLE__
            , report_value(footprint,footprint_known,task.phys_footprint)
#endif
    );
}
static void report_exit(void) { sys_memory_report("process","exit"); }
void sys_memory_report_enable(void) {
    if (report_enabled) return;
    report_enabled=1;
    sys_memory_report("process","start");
    atexit(report_exit);
}
#ifdef _WIN32
static wchar_t *widen(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w = (wchar_t *)malloc(sizeof(wchar_t) * (n > 0 ? n : 1));
    if (!w || !n || !MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n)) { free(w); errno = n ? ENOMEM : EINVAL; return NULL; }
    return w;
}
int map_file(const char *path, MappedFile *mf) {
    memset(mf, 0, sizeof *mf);
    wchar_t *w = widen(path);
    HANDLE h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h,&sz) || sz.QuadPart<=0) { CloseHandle(h); return -1; }
    HANDLE m = CreateFileMappingW(h, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m) { CloseHandle(h); return -1; }
    void *p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(h); return -1; }
    mf->base = (const uint8_t *)p; mf->size = (uint64_t)sz.QuadPart;
    mf->file_handle = h; mf->map_handle = m;
    report_view(mf->size,1,1);
    return 0;
}
void unmap_file(MappedFile *mf) {
    if (mf->base) report_view(mf->size,0,UnmapViewOfFile((void *)mf->base)!=0);
    if (mf->map_handle) CloseHandle((HANDLE)mf->map_handle);
    if (mf->file_handle) CloseHandle((HANDLE)mf->file_handle);
    memset(mf, 0, sizeof *mf);
}
typedef struct { ULONG_PTR VirtualAddress; SIZE_T NumberOfBytes; } MY_RANGE;
typedef BOOL(WINAPI *PrefetchFn)(HANDLE, ULONG_PTR, MY_RANGE *, ULONG);
void prefetch_range(const void *p, size_t n) {
    static PrefetchFn fn = NULL; static int tried = 0;
    if (!tried) { tried = 1; fn = (PrefetchFn)(void *)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"); }
    if (fn) { MY_RANGE r; r.VirtualAddress = (ULONG_PTR)p; r.NumberOfBytes = n; fn(GetCurrentProcess(), 1, &r, 0); }
}
int raw_open(RawFile *f, const char *path, int want_direct) {
    memset(f, 0, sizeof *f);
    wchar_t *w = widen(path);
    HANDLE h = INVALID_HANDLE_VALUE;
    if (want_direct) {
        h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, NULL);
        f->direct = h != INVALID_HANDLE_VALUE;
    }
    if (h == INVALID_HANDLE_VALUE)
        h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return -1;
    f->h = h;
    return 0;
}
int raw_read(RawFile *f, void *buf, uint64_t off, uint32_t len) {
    OVERLAPPED ov; memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(off & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(off >> 32);
    DWORD got = 0;
    if (!ReadFile((HANDLE)f->h, buf, len, &got, &ov)) return -1;
    return (int)got;
}
int raw_matches_map(const RawFile *f, const MappedFile *mf) {
    BY_HANDLE_FILE_INFORMATION a, b;
    return f && mf && f->h && mf->file_handle &&
           GetFileInformationByHandle((HANDLE)f->h, &a) &&
           GetFileInformationByHandle((HANDLE)mf->file_handle, &b) &&
           (a.nFileIndexHigh || a.nFileIndexLow) &&
           a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
           a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow &&
           (((uint64_t)a.nFileSizeHigh << 32) | a.nFileSizeLow) == mf->size &&
           (((uint64_t)b.nFileSizeHigh << 32) | b.nFileSizeLow) == mf->size;
}
void raw_close(RawFile *f) { if (f->h) CloseHandle((HANDLE)f->h); f->h = NULL; }
int kv_file_open(KVFile *f, const char *path) {   /* the spill file: CREATE_ALWAYS + DELETE_ON_CLOSE (Task 4.6.1) */
    memset(f, 0, sizeof *f);
    wchar_t *w = widen(path);
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return -1;
    f->h = h;
    return 0;
}
static int kv_file_io(KVFile *f, void *buf, uint64_t off, size_t len, int write) {
    if (len > 0x7FFFFFFFu) return -1;   /* one OVERLAPPED call; spill pages are far smaller */
    OVERLAPPED ov; memset(&ov, 0, sizeof ov);
    ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!ov.hEvent) return -1;
    ov.Offset = (DWORD)(off & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(off >> 32);
    DWORD want = (DWORD)len, got = 0;
    BOOL ok = write ? WriteFile((HANDLE)f->h, buf, want, &got, &ov) : ReadFile((HANDLE)f->h, buf, want, &got, &ov);
    if (!ok && GetLastError() != ERROR_IO_PENDING) { CloseHandle(ov.hEvent); return -1; }
    if (!ok && !GetOverlappedResult((HANDLE)f->h, &ov, &got, TRUE)) { CloseHandle(ov.hEvent); return -1; }
    CloseHandle(ov.hEvent);
    return got == want ? 0 : -1;
}
int kv_file_write(KVFile *f, const void *buf, uint64_t off, size_t len) { return kv_file_io(f, (void *)buf, off, len, 1); }
int kv_file_read(KVFile *f, void *buf, uint64_t off, size_t len) { return kv_file_io(f, buf, off, len, 0); }
void kv_file_reset(KVFile *f) {
    LARGE_INTEGER z; z.QuadPart = 0;
    if (!SetFilePointerEx((HANDLE)f->h, z, NULL, FILE_BEGIN) || !SetEndOfFile((HANDLE)f->h))
        fprintf(stderr, "warning: cannot reset the kv spill file\n");
}
void kv_file_close(KVFile *f) {   /* DELETE_ON_CLOSE removes the temporary file */
    if (f->h) CloseHandle((HANDLE)f->h);
    memset(f, 0, sizeof *f);
}
#else
int map_file(const char *path, MappedFile *mf) {
    memset(mf, 0, sizeof *mf);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd,&st) || st.st_size<=0 || (uint64_t)st.st_size>SIZE_MAX) { close(fd); return -1; }
    void *p = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return -1; }
    madvise(p, st.st_size, MADV_RANDOM);
    mf->base = (const uint8_t *)p; mf->size = st.st_size; mf->fd = fd;
    report_view(mf->size,1,1);
    return 0;
}
void unmap_file(MappedFile *mf) {
    if (mf->base) {
        report_view(mf->size,0,munmap((void *)mf->base,mf->size)==0);
        if (mf->fd>=0) close(mf->fd);
    }
    memset(mf, 0, sizeof *mf);
}
void prefetch_range(const void *p, size_t n) {
    long page=sysconf(_SC_PAGE_SIZE);
    if (!p || !n || page<=0) return;
    size_t head=(uintptr_t)p % (size_t)page;
    if (n<=SIZE_MAX-head) madvise((void *)((uintptr_t)p-head), n+head, MADV_WILLNEED);
}
int raw_open(RawFile *f, const char *path, int want_direct) {
    memset(f, 0, sizeof *f);
    int fd = -1;
#ifdef O_DIRECT
    if (want_direct) { fd = open(path, O_RDONLY | O_DIRECT); f->direct = fd >= 0; }
#endif
    if (fd < 0) fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    f->fd = fd;
    return 0;
}
int raw_read(RawFile *f, void *buf, uint64_t off, uint32_t len) {
    ssize_t r = pread(f->fd, buf, len, (off_t)off);
    return (int)r;
}
int raw_matches_map(const RawFile *f, const MappedFile *mf) {
    struct stat a, b;
    return f && mf && f->fd >= 0 && mf->fd >= 0 && mf->base &&
           !fstat(f->fd, &a) && !fstat(mf->fd, &b) && S_ISREG(a.st_mode) && S_ISREG(b.st_mode) &&
           a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size >= 0 && b.st_size >= 0 &&
           (uint64_t)a.st_size == mf->size && (uint64_t)b.st_size == mf->size;
}
void raw_close(RawFile *f) { if (f->fd > 0) close(f->fd); f->fd = 0; }
int kv_file_open(KVFile *f, const char *path) {   /* unlinked right away: the file dies with its descriptor (Task 4.6.1) */
    memset(f, 0, sizeof *f);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    unlink(path);
    const char *nc = getenv("VKLLM_KV_NOCACHE");
    int nocache = !(nc && !strcmp(nc, "0"));
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (nocache) (void)fcntl(fd, F_NOCACHE, 1);
#endif
    f->fd = fd;
    f->nocache = nocache;
    return 0;
}
static int kv_file_io(KVFile *f, void *buf, uint64_t off, size_t len, int write) {
    uint8_t *p = (uint8_t *)buf;
    uint64_t start_off = off;
    size_t total = len;
    while (len) {
        ssize_t n = write ? pwrite(f->fd, p, len, (off_t)off) : pread(f->fd, p, len, (off_t)off);
        if (n <= 0) return -1;
        p += n; off += (uint64_t)n; len -= (size_t)n;
    }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (f->nocache && total > 0) (void)posix_fadvise(f->fd, (off_t)start_off, (off_t)total, POSIX_FADV_DONTNEED);
#else
    (void)start_off; (void)total;
#endif
    return 0;
}
int kv_file_write(KVFile *f, const void *buf, uint64_t off, size_t len) { return kv_file_io(f, (void *)buf, off, len, 1); }
int kv_file_read(KVFile *f, void *buf, uint64_t off, size_t len) { return kv_file_io(f, buf, off, len, 0); }
void kv_file_reset(KVFile *f) {
    if (ftruncate(f->fd, 0)) fprintf(stderr, "warning: cannot reset the kv spill file\n");
}
void kv_file_close(KVFile *f) {   /* unlink already happened at open */
    if (f->fd > 0) close(f->fd);
    memset(f, 0, sizeof *f);
}
#endif

/* A single expendable batch per model. Only immutable file views cross the
   worker boundary. The inference path never waits for a hint or reads from
   a speculative buffer. Model teardown joins before unmapping the file. */
struct MappedHints {
#ifdef _WIN32
    PTP_WORK work;
    PrefetchFn advise;
    MY_RANGE spans[MAPPED_HINT_MAX];
    atomic_t busy;
#else
    pthread_t worker;
    pthread_mutex_t lock;
    pthread_cond_t ready;
    MappedSpan spans[MAPPED_HINT_MAX];
    int stop;
#endif
    int count;
};

#ifdef _WIN32
static VOID CALLBACK hint_worker(PTP_CALLBACK_INSTANCE instance, void *ctx, PTP_WORK work) {
    (void)instance; (void)work;
    MappedHints *h=ctx;
    h->advise(GetCurrentProcess(),(ULONG_PTR)h->count,h->spans,0);
    at_store(&h->busy,0);
}
#else
static void *hint_worker(void *ctx) {
    MappedHints *h=ctx;
    pthread_mutex_lock(&h->lock);
    for (;;) {
        while (!h->count && !h->stop) pthread_cond_wait(&h->ready,&h->lock);
        if (h->stop) break;
        /* Submit uses trylock, so a slow OS call cannot stall the next layer. */
        for (int i=0;i<h->count;++i) prefetch_range(h->spans[i].data,h->spans[i].bytes);
        h->count=0;
    }
    pthread_mutex_unlock(&h->lock);
    return NULL;
}
#endif

MappedHints *mapped_hints_open(size_t *owned) {
    MappedHints *h=calloc(1,sizeof *h);
    *owned=0;
    if (!h) return NULL;
#ifdef _WIN32
    h->advise=(PrefetchFn)(void *)GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"PrefetchVirtualMemory");
    if (!h->advise || !(h->work=CreateThreadpoolWork(hint_worker,h,NULL))) { free(h); return NULL; }
#else
    if (pthread_mutex_init(&h->lock,NULL)) { free(h); return NULL; }
    if (pthread_cond_init(&h->ready,NULL)) { pthread_mutex_destroy(&h->lock); free(h); return NULL; }
    if (pthread_create(&h->worker,NULL,hint_worker,h)) {
        pthread_cond_destroy(&h->ready); pthread_mutex_destroy(&h->lock); free(h); return NULL;
    }
#endif
    *owned=sizeof *h;
    return h;
}
int mapped_hints_try(MappedHints *h,const MappedSpan *spans,int count) {
    if (!h || !spans || count<=0 || count>MAPPED_HINT_MAX) return 0;
#ifdef _WIN32
    if (InterlockedCompareExchange(&h->busy,1,0)) return 0;
    for (int i=0;i<count;++i) {
        h->spans[i].VirtualAddress=(ULONG_PTR)spans[i].data;
        h->spans[i].NumberOfBytes=spans[i].bytes;
    }
    h->count=count;
    SubmitThreadpoolWork(h->work);
#else
    if (pthread_mutex_trylock(&h->lock)) return 0;
    if (h->count) { pthread_mutex_unlock(&h->lock); return 0; }
    memcpy(h->spans,spans,(size_t)count*sizeof *spans);
    h->count=count;
    pthread_cond_signal(&h->ready);
    pthread_mutex_unlock(&h->lock);
#endif
    return 1;
}
void mapped_hints_close(MappedHints *h) {
    if (!h) return;
#ifdef _WIN32
    WaitForThreadpoolWorkCallbacks(h->work,TRUE);
    CloseThreadpoolWork(h->work);
#else
    pthread_mutex_lock(&h->lock);
    h->stop=1;
    pthread_cond_signal(&h->ready);
    pthread_mutex_unlock(&h->lock);
    pthread_join(h->worker,NULL);
    pthread_cond_destroy(&h->ready);
    pthread_mutex_destroy(&h->lock);
#endif
    free(h);
}

/* ------------------------------------------------------------------ memory */
static void *aligned_alloc_n(size_t n, size_t align) {
    if (n == 0) n = align;
#ifdef _WIN32
    void *p = _aligned_malloc(n, align);
#else
    void *p = NULL;
    if (posix_memalign(&p, align, n)) p = NULL;
#endif
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(1); }
    return p;
}
void *aligned_alloc64(size_t n) { void *p = aligned_alloc_n(n, 64); memset(p, 0, n); return p; }
void *aligned_alloc4k(size_t n) { return aligned_alloc_n(n, 4096); }
void aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ------------------------------------------------------------------ huge pages (Task 4.7.4)
   The repack and head2 buffers are the biggest blocks the engine allocates: a 3 GB weight set in
   4 KB pages costs ~1M TLB entries, most of them STLB misses. alloc_huge asks the OS for 2 MB
   pages instead (Windows MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, which needs
   SeLockMemoryPrivilege; Linux mmap + MADV_HUGEPAGE with the block trimmed to a 2 MB-aligned
   range) and silently falls back to the 64-byte zeroed allocator when the OS refuses or the
   block is below 4 MiB / the large-page minimum (whichever is larger). The block is zeroed and
   at least 64-byte aligned on every path.
   free_huge pairs p with the allocator that produced it through a small fixed registry that only
   ever holds the huge blocks (base + length); anything else - NULL, the fallback blocks, an
   unknown pointer - goes to aligned_free. Registry access takes a spinlock, so a pool thread may
   allocate while the main thread frees; freeing the same pointer twice is not supported. */
#define HUGE_SLOTS 4096
#define HUGE_FLOOR (4u * 1024u * 1024u)
#ifndef _WIN32
#define THP_LEN    (2u * 1024u * 1024u)
#endif
typedef struct { void *base; size_t bytes; } HugeRec;   /* bytes: the length to munmap (unused on Windows) */
static HugeRec g_huge[HUGE_SLOTS];
static int g_huge_n;
static atomic_t g_huge_lock;
static void huge_lock(void) {
#ifdef _WIN32
    while (InterlockedCompareExchange((LONG volatile *)&g_huge_lock, 1, 0) != 0) Sleep(0);
#else
    while (__sync_lock_test_and_set(&g_huge_lock, 1)) { }   /* held for microseconds */
#endif
}
static void huge_unlock(void) { at_store(&g_huge_lock, 0); }
static void *huge_add(void *base, size_t bytes) {   /* registers the block; returns NULL when the registry is full */
    void *p = NULL;
    huge_lock();
    if (g_huge_n < HUGE_SLOTS) { g_huge[g_huge_n].base = base; g_huge[g_huge_n].bytes = bytes; g_huge_n++; p = base; }
    huge_unlock();
    return p;
}
static void *alloc_huge_raw(size_t n) {
    (void)n;
#ifdef _WIN32
    {
        size_t lp = GetLargePageMinimum();   /* 0 when large pages are not available */
        size_t floor = lp > HUGE_FLOOR ? lp : HUGE_FLOOR;
        if (lp && n >= floor) {
            size_t bytes = (n + lp - 1) - (n + lp - 1) % lp;   /* a multiple of the large-page minimum */
            void *p = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p) {
                if (huge_add(p, bytes)) return p;
                VirtualFree(p, 0, MEM_RELEASE);   /* registry full: free again and stay on the fallback */
            }
        }
    }
#elif defined(__linux__) && defined(MADV_HUGEPAGE)
    if (n >= HUGE_FLOOR) {
        size_t used = (n + THP_LEN - 1) - (n + THP_LEN - 1) % THP_LEN;
        size_t bytes = used + THP_LEN;   /* up to one THP of headroom to hit a 2 MB boundary from any 4 KB base */
        void *b = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (b != MAP_FAILED) {
            uintptr_t u = ((uintptr_t)b + THP_LEN - 1) & ~(uintptr_t)(THP_LEN - 1);
            size_t head = (size_t)(u - (uintptr_t)b);   /* < THP_LEN, a 4 KB multiple */
            size_t tail = bytes - head - used;          /* 4 KB..THP_LEN: the rest is slop */
            if (head) munmap(b, head);
            if (tail) munmap((void *)(u + (uintptr_t)used), tail);
            madvise((void *)u, used, MADV_HUGEPAGE);    /* advisory; the block is already 2 MB-aligned */
            void *p = (void *)u;
            if (huge_add(p, used)) return p;
            munmap(p, used);   /* registry full (never in practice): stay on the fallback */
        }
    }
#endif
    return NULL;
}
void *alloc_huge(size_t n) {
    void *p = alloc_huge_raw(n);
    return p ? p : aligned_alloc64(n);   /* silent fallback: small block, no huge pages or refused */
}
void *alloc_huge_try(size_t n) {
    if (n == 0) n = 64;
    void *p = alloc_huge_raw(n);
    if (p) return p;
#ifdef _WIN32
    return _aligned_malloc(n, 64);
#else
    if (posix_memalign(&p, 64, n)) p = NULL;
    return p;
#endif
}
void free_huge(void *p, size_t n) {
    (void)n;   /* the registry records everything free_huge needs */
    if (!p) return;
    huge_lock();
    for (int i = 0; i < g_huge_n; i++)
        if (g_huge[i].base == p) {
            void *base = g_huge[i].base;
#ifndef _WIN32
            size_t bytes = g_huge[i].bytes;
#endif
            g_huge[i] = g_huge[--g_huge_n];
            huge_unlock();
#ifdef _WIN32
            VirtualFree(base, 0, MEM_RELEASE);
#else
            munmap(base, bytes);
#endif
            return;
        }
    huge_unlock();
    aligned_free(p);   /* the fallback path, or (harmless) a non-huge pointer */
}

/* ------------------------------------------------------------------ time, cpu */
double now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

int cpu_count(void) {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len) {
        char *buf = (char *)malloc(len);
        int cores = 0;
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
            for (DWORD off = 0; off < len;) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
                cores++; off += e->Size;
            }
        }
        free(buf);
        if (cores > 0) return cores;
    }
    SYSTEM_INFO si; GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

int cpu_pcore_count(void) {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (!len) return 0;
    char *buf = (char *)malloc(len);
    if (!buf) return 0;
    int classes = 0, max_cnt = 0, have = 0;
    unsigned max_cls = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        unsigned char seen[256] = {0};
        for (DWORD off = 0; off < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
            if (!r->Size || r->Size > len - off) break;
            if (r->Relationship == RelationProcessorCore) {
                unsigned c = r->Processor.EfficiencyClass;
                if (!seen[c]) { seen[c] = 1; classes++; }
                if (!have || c > max_cls) { max_cls = c; max_cnt = 1; have = 1; }
                else if (c == max_cls) { max_cnt++; }
            }
            off += r->Size;
        }
    }
    free(buf);
    return classes > 1 ? max_cnt : 0;
#elif defined(__APPLE__)
    uint64_t nlevels = 0, pcores = 0;
    size_t sz = sizeof nlevels;
    if (sysctlbyname("hw.nperflevels", &nlevels, &sz, NULL, 0) == 0 && nlevels > 1) {
        sz = sizeof pcores;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) == 0 && pcores > 0)
            return (int)pcores;
    }
    return 0;
#else
    return 0;
#endif
}

#ifdef ARCH_X86
int cpu_has_avx2_fma_f16c(void) {
    int r[4];
#if defined(_MSC_VER)
    __cpuid(r, 1);
#else
    __cpuid(1, r[0], r[1], r[2], r[3]);
#endif
    int fma = (r[2] >> 12) & 1, f16c = (r[2] >> 29) & 1, osxsave = (r[2] >> 27) & 1;
    if (!fma || !f16c || !osxsave) return 0;
#if defined(_MSC_VER)
    __cpuidex(r, 7, 0);
#else
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return (r[1] >> 5) & 1;
}
/* 1: AVX-VNNI (Intel 12th gen+, AMD Zen 5); 2: AVX512-VNNI with 256-bit vectors (AMD Zen 4,
   Intel 11th gen) and the OS saving AVX-512 registers; 0: neither */
static void cpuid2(int leaf, int sub, int r[4]) {
#if defined(_MSC_VER)
    __cpuidex(r, leaf, sub);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
int cpu_x86_vnni_512(void) {
    int r[4];
    cpuid2(0, 0, r);
    if (r[0] < 7) return 0;
    cpuid2(7, 0, r);
    if (!((r[2] >> 11) & 1) || !((r[1] >> 31) & 1)) return 0;   /* AVX512_VNNI, AVX512VL */
#if defined(_MSC_VER)
    unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    unsigned long long xcr0 = ((unsigned long long)hi << 32) | lo;
#endif
    return (xcr0 & 0xE6) == 0xE6;   /* YMM, opmask and ZMM state enabled */
}
int cpu_x86_vnni(void) {
    int r[4];
    cpuid2(0, 0, r);
    if (r[0] < 7) return 0;
    cpuid2(7, 1, r);
    if ((r[0] >> 4) & 1) return 1;   /* AVX-VNNI */
    return cpu_x86_vnni_512() ? 2 : 0;
}
#else
int cpu_has_avx2_fma_f16c(void) { return 0; }
int cpu_x86_vnni(void) { return 0; }
int cpu_x86_vnni_512(void) { return 0; }
#endif

int cpu_has_arm_dotprod(void) {
#if defined(ARCH_ARM64) && defined(_WIN32)
    return IsProcessorFeaturePresent(43 /* PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE */) != 0;
#elif defined(ARCH_ARM64) && defined(__linux__)
    return (getauxval(AT_HWCAP) & (1UL << 20) /* HWCAP_ASIMDDP */) != 0;
#elif defined(ARCH_ARM64) && defined(__APPLE__)
    return 1;
#else
    return 0;
#endif
}

/* ------------------------------------------------------------------ system facts (--auto) */
#if !defined(_WIN32) && !defined(__APPLE__)
static uint64_t meminfo_kb(const char *key) {   /* a line of /proc/meminfo, in kB */
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[160]; uint64_t v = 0; size_t kl = strlen(key);
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl)) { v = (uint64_t)strtoull(line + kl, NULL, 10); break; }
    fclose(f);
    return v;
}
#endif
uint64_t sys_ram_total(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullTotalPhys : 0;
#elif defined(__APPLE__)
    uint64_t v = 0; size_t n = sizeof v;
    return sysctlbyname("hw.memsize", &v, &n, NULL, 0) == 0 ? v : 0;
#else
    uint64_t kb = meminfo_kb("MemTotal:");
    if (kb) return kb * 1024;
    long pages = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && ps > 0 ? (uint64_t)pages * (uint64_t)ps : 0;
#endif
}
#ifdef __APPLE__
/* One host sample for all planners. Mach free_count includes speculative
   pages. Do not add them or purgeable pages a second time. Inactive pages
   can include anonymous data, so cap the reclaim estimate at the file-backed
   population. This is an estimate, not a count of clean inactive pages. */
static void darwin_host_memory(SysMemorySnapshot *out) {
    out->host_total_bytes = sys_ram_total();
    if (out->host_total_bytes) out->valid |= SYS_MEM_HOST_TOTAL;
    mach_port_t host = mach_host_self();
    if (!MACH_PORT_VALID(host)) return;
    vm_size_t page = 0;
    vm_statistics64_data_t vm = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    int ok = host_page_size(host, &page) == KERN_SUCCESS && page &&
        host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS &&
        count >= HOST_VM_INFO64_COUNT;
    mach_port_deallocate(mach_task_self(), host);
    if (!ok || vm.speculative_count > vm.free_count) return;
    uint64_t reclaim = vm.inactive_count;
    if (reclaim > vm.external_page_count) reclaim = vm.external_page_count;
    uint64_t pages = (uint64_t)vm.free_count + reclaim;
    if (pages > UINT64_MAX / page) return;
    uint64_t available = pages * page;
    if ((out->valid & SYS_MEM_HOST_TOTAL) && available > out->host_total_bytes) return;
    out->host_free_bytes = (uint64_t)(vm.free_count - vm.speculative_count) * page;
    out->host_available_bytes = available;
    out->valid |= SYS_MEM_HOST_FREE | SYS_MEM_HOST_AVAILABLE;
}
#endif

uint64_t sys_ram_avail(void) {
#if defined(_WIN32)
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0;
#elif defined(__APPLE__)
    SysMemorySnapshot ram = {0};
    darwin_host_memory(&ram);
    return ram.host_available_bytes;
#else
    return meminfo_kb("MemAvailable:") * 1024;
#endif
}
#if defined(__linux__)
/* Only accept complete kernel kB fields; signed, malformed and overflowing
   values remain unknown. MemTotal and MemAvailable need not both exist. */
static int proc_kib_field(const char *line, const char *label, uint64_t *out) {
    size_t n = strlen(label);
    if (strncmp(line, label, n) != 0) return 0;
    const char *p = line + n;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') return 0;
    uint64_t kb = 0;
    do {
        unsigned digit = (unsigned)(*p++ - '0');
        if (kb > (UINT64_MAX - digit) / 10u) return 0;
        kb = kb * 10u + digit;
    } while (*p >= '0' && *p <= '9');
    while (*p == ' ' || *p == '\t') ++p;
    if (strncmp(p, "kB", 2) != 0 || kb > UINT64_MAX / 1024u) return 0;
    p += 2;
    while (*p && isspace((unsigned char)*p)) ++p;
    if (*p) return 0;
    *out = kb * 1024u;
    return 1;
}

static void proc_memory_pair(const char *path, const char *a, unsigned abit, uint64_t *av,
                             const char *b, unsigned bbit, uint64_t *bv, unsigned *valid) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[256];
    while ((*valid & (abit | bbit)) != (abit | bbit) && fgets(line, sizeof line, f)) {
        if (!strchr(line, '\n') && !feof(f)) {
            int ch;
            do { ch = fgetc(f); } while (ch != '\n' && ch != EOF);
            continue;
        }
        if (proc_kib_field(line, a, av)) *valid |= abit;
        else if (proc_kib_field(line, b, bv)) *valid |= bbit;
    }
    fclose(f);
}
#endif

int sys_memory_pressure_sample(SysMemoryPressure *p, double now) {
    if (!p) return SYS_PRESSURE_UNKNOWN;
    /* An invalid clock is not permission to act on a stale sample. */
    if (!(now >= 0 && now < 1e15) || (p->sampled && now < p->sampled_s)) {
        memset(p, 0, sizeof *p);
        return SYS_PRESSURE_UNKNOWN;
    }
    if (p->sampled && now - p->sampled_s < 2.0) return p->state;
    p->sampled = 1;
    p->sampled_s = now;
    sys_memory_snapshot(&p->observation);
    const SysMemorySnapshot *m = &p->observation;
    const uint64_t mib = UINT64_C(1024) * 1024;
    if (!(m->valid & SYS_MEM_HOST_AVAILABLE)) {
        p->low_count = p->high_count = 0;
        p->low_bytes = p->recover_bytes = 0;
        return p->state = SYS_PRESSURE_UNKNOWN;
    }
    uint64_t low = m->valid & SYS_MEM_HOST_TOTAL ? m->host_total_bytes / 20 : 256 * mib;
    if (low < 256 * mib) low = 256 * mib;
    if (low > 1024 * mib) low = 1024 * mib;
    p->low_bytes = low; p->recover_bytes = 2 * low;
    if (m->host_available_bytes <= low) {
        p->high_count = 0;
        if (p->low_count < 2) ++p->low_count;
        if (p->low_count == 2) p->state = SYS_PRESSURE_LOW;
    } else if (m->host_available_bytes >= p->recover_bytes) {
        p->low_count = 0;
        if (p->high_count < 3) ++p->high_count;
        if (p->state == SYS_PRESSURE_UNKNOWN || p->high_count == 3) p->state = SYS_PRESSURE_NORMAL;
    } else {
        p->low_count = p->high_count = 0;
        if (p->state == SYS_PRESSURE_UNKNOWN) p->state = SYS_PRESSURE_NORMAL;
    }
    return p->state;
}

void sys_memory_snapshot(SysMemorySnapshot *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
#if defined(_WIN32)
    MEMORYSTATUSEX ms = {0};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        out->host_total_bytes = ms.ullTotalPhys;
        out->host_available_bytes = ms.ullAvailPhys;
        out->commit_room_bytes = ms.ullAvailPageFile;
        out->valid |= SYS_MEM_HOST_TOTAL | SYS_MEM_HOST_AVAILABLE | SYS_MEM_COMMIT_ROOM;
    }
    /* K32 export in the already-loaded system DLL; no psapi link dependency,
       optional on older Windows. No shared mutable function-pointer cache. */
    typedef BOOL (WINAPI *GetCounters)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    GetCounters query = k32 ? (GetCounters)(void *)GetProcAddress(k32, "K32GetProcessMemoryInfo") : NULL;
    PROCESS_MEMORY_COUNTERS_EX pc = {0};
    pc.cb = sizeof pc;
    if (query && query(GetCurrentProcess(), (PPROCESS_MEMORY_COUNTERS)&pc, sizeof pc)) {
        out->rss_current_bytes = (uint64_t)pc.WorkingSetSize;
        out->rss_peak_bytes = (uint64_t)pc.PeakWorkingSetSize;
        out->valid |= SYS_MEM_RSS_CURRENT | SYS_MEM_RSS_PEAK;
        if (pc.cb >= sizeof pc) {
            out->private_commit_bytes = (uint64_t)pc.PrivateUsage;
            out->valid |= SYS_MEM_PRIVATE_COMMIT;
        }
    }
#elif defined(__linux__)
    proc_memory_pair("/proc/meminfo", "MemTotal:", SYS_MEM_HOST_TOTAL, &out->host_total_bytes,
                     "MemAvailable:", SYS_MEM_HOST_AVAILABLE, &out->host_available_bytes, &out->valid);
    if (!(out->valid & SYS_MEM_HOST_TOTAL)) {
        long pages = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && ps > 0 && (uint64_t)pages <= UINT64_MAX / (uint64_t)ps) {
            out->host_total_bytes = (uint64_t)pages * (uint64_t)ps;
            out->valid |= SYS_MEM_HOST_TOTAL;
        }
    }
    proc_memory_pair("/proc/self/status", "VmRSS:", SYS_MEM_RSS_CURRENT, &out->rss_current_bytes,
                     "VmHWM:", SYS_MEM_RSS_PEAK, &out->rss_peak_bytes, &out->valid);
#elif defined(__APPLE__)
    darwin_host_memory(out);
    mach_task_basic_info_data_t ti;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&ti, &count) == KERN_SUCCESS &&
        count >= MACH_TASK_BASIC_INFO_COUNT) {
        out->rss_current_bytes = ti.resident_size;
        out->rss_peak_bytes = ti.resident_size_max;
        out->valid |= SYS_MEM_RSS_CURRENT | SYS_MEM_RSS_PEAK;
    }
#endif
}

int cpu_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si; GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}
static void tune_cache(TuneTopology *t, unsigned level, uint64_t bytes) {
    if (level == 2 && bytes > t->l2_bytes) t->l2_bytes = bytes;
    if (level == 3 && bytes > t->l3_bytes) t->l3_bytes = bytes;
}

#if defined(__linux__)
static int tune_sysfs(const char *dir, const char *key, char *s, int cap) {
    char path[512];
    int n = snprintf(path, sizeof path, "%s/%s", dir, key);
    if (n < 0 || n >= (int)sizeof path) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(s, cap, f) != NULL;
    fclose(f);
    if (ok) s[strcspn(s, "\r\n")] = 0;
    return ok;
}
static int tune_linux_power(void) {
    DIR *d = opendir("/sys/class/power_supply");
    if (!d) return 0;
    struct dirent *e;
    int power = 0;
    while ((e = readdir(d))) {
        char dir[320], s[64];
        if (e->d_name[0] == '.') continue;
        snprintf(dir, sizeof dir, "/sys/class/power_supply/%s", e->d_name);
        if (tune_sysfs(dir, "scope", s, sizeof s) && !strcmp(s, "Device")) continue;
        if (!tune_sysfs(dir, "type", s, sizeof s)) continue;
        if (!strcmp(s, "Mains") && tune_sysfs(dir, "online", s, sizeof s) && !strcmp(s, "1")) {
            power = 1; break;
        }
        if (!strcmp(s, "Battery") && tune_sysfs(dir, "status", s, sizeof s)) {
            if (!strcmp(s, "Charging")) { power = 1; break; }
            if (!strcmp(s, "Discharging")) power = 2;
        }
    }
    closedir(d);
    return power;
}
static void tune_linux_topology(TuneTopology *t) {
    const char *root = "/sys/devices/system/cpu";
    DIR *d = opendir(root);
    if (!d) return;
    struct dirent *e;
    int n = 0, cores = 0, classes = 0, have_cores = 1, have_capacity = 1;
    int (*seen)[2] = calloc((size_t)t->logical, sizeof *seen);
    while (seen && (e = readdir(d))) {
        char dir[96], key[64], s[64], *end;
        if (strncmp(e->d_name, "cpu", 3) || !isdigit((unsigned char)e->d_name[3])) continue;
        unsigned long id = strtoul(e->d_name + 3, &end, 10);
        if (*end) continue;
        snprintf(dir, sizeof dir, "%s/cpu%lu", root, id);
        if (tune_sysfs(dir, "online", s, sizeof s) && !strcmp(s, "0")) continue;
        if (++n > t->logical) break;
        /* The first CPU in the sibling list identifies a core even if that
           particular thread is offline, and unlike core_id spans packages. */
        int first, capacity;
        if (tune_sysfs(dir, "topology/thread_siblings_list", s, sizeof s) && sscanf(s, "%d", &first) == 1) {
            int i = 0;
            while (i < cores && seen[i][0] != first) ++i;
            if (i == cores) seen[cores++][0] = first;
        } else have_cores = 0;
        if (tune_sysfs(dir, "cpu_capacity", s, sizeof s) && sscanf(s, "%d", &capacity) == 1 && capacity > 0) {
            int i = 0;
            while (i < classes && seen[i][1] != capacity) ++i;
            if (i == classes) seen[classes++][1] = capacity;
        } else have_capacity = 0;
        for (int i = 0; i < 32; ++i) {
            snprintf(key, sizeof key, "cache/index%d/level", i);
            if (!tune_sysfs(dir, key, s, sizeof s)) break;
            unsigned level = (unsigned)strtoul(s, NULL, 10);
            if (level != 2 && level != 3) continue;
            snprintf(key, sizeof key, "cache/index%d/type", i);
            if (!tune_sysfs(dir, key, s, sizeof s) || (strcmp(s, "Unified") && strcmp(s, "Data"))) continue;
            snprintf(key, sizeof key, "cache/index%d/size", i);
            if (!tune_sysfs(dir, key, s, sizeof s)) continue;
            uint64_t size = strtoull(s, &end, 10);
            if (!strcmp(end, "K")) tune_cache(t, level, size * 1024);
            if (!strcmp(end, "M")) tune_cache(t, level, size * 1024 * 1024);
        }
    }
    free(seen);
    closedir(d);
    if (n != t->logical) return; /* incomplete sysfs view or concurrent hotplug */
    if (have_cores) t->physical = cores;
    if (have_capacity) t->classes = classes;
}
#elif defined(__APPLE__)
static uint64_t tune_sysctl(const char *name) {
    uint64_t v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, NULL, 0) ? 0 : v;
}
#endif

void tune_topology(TuneTopology *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->power = history_power();
#ifdef _WIN32
    out->logical = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
    char *buf = len ? malloc(len) : NULL;
    if (!buf) return;
    if (GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        unsigned char seen[256] = {0};
        for (DWORD off = 0; off < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
            if (!r->Size || r->Size > len - off) break;
            if (r->Relationship == RelationProcessorCore) {
                ++out->physical;
                unsigned c = r->Processor.EfficiencyClass;
                if (!seen[c]) { seen[c] = 1; ++out->classes; }
            } else if (r->Relationship == RelationCache &&
                       (r->Cache.Type == CacheData || r->Cache.Type == CacheUnified)) {
                tune_cache(out, r->Cache.Level, r->Cache.CacheSize);
            }
            off += r->Size;
        }
    }
    free(buf);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0 && n <= INT32_MAX) out->logical = (int)n;
#if defined(__linux__)
    out->power = tune_linux_power();
    if (out->logical) tune_linux_topology(out);
#elif defined(__APPLE__)
    out->physical = (int)tune_sysctl("hw.physicalcpu");
    out->classes = (int)tune_sysctl("hw.nperflevels");
    out->l2_bytes = tune_sysctl("hw.l2cachesize");
    out->l3_bytes = tune_sysctl("hw.l3cachesize");
    for (int i = 0; i < out->classes; ++i) {
        for (unsigned level = 2; level <= 3; ++level) {
            char key[64];
            snprintf(key, sizeof key, "hw.perflevel%d.l%ucachesize", i, level);
            tune_cache(out, level, tune_sysctl(key));
        }
    }
#endif
#endif
}

void cpu_brand(char *buf, int cap) {
    if (cap > 0) buf[0] = 0;
#ifdef ARCH_X86
    int r[4];
    cpuid2(0x80000000, 0, r);
    if ((unsigned)r[0] < 0x80000004u || cap < 2) return;
    char b[49];
    for (int i = 0; i < 3; i++) { cpuid2(0x80000002 + i, 0, r); memcpy(b + 16 * i, r, 16); }
    b[48] = 0;
    const char *p = b;
    while (*p == ' ') p++;
    snprintf(buf, (size_t)cap, "%s", p);
    for (int n = (int)strlen(buf); n > 0 && buf[n - 1] == ' '; n--) buf[n - 1] = 0;
#endif
}
const char *cpu_isa_name(void) {
#if defined(ARCH_X86)
    int v = cpu_x86_vnni();
    return v == 1 ? "AVX2 + AVX-VNNI" : v == 2 ? "AVX2 + AVX512-VNNI" : cpu_has_avx2_fma_f16c() ? "AVX2" : "no AVX2 (not supported)";
#elif defined(ARCH_ARM64)
    return cpu_has_arm_dotprod() ? "NEON + dot product" : "NEON";
#else
    return "unknown";
#endif
}
int fseek64(FILE *f, long long off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t)off, whence);
#endif
}
uint64_t file_size_utf8(const char *path) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END); long long n = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END); long long n = (long long)ftello(f);
#endif
    fclose(f);
    return n > 0 ? (uint64_t)n : 0;
}
int make_dirs(const char *path) {
    size_t n = strlen(path);
    char *p = (char *)malloc(n + 2);
    memcpy(p, path, n + 1);
    int rc = 0;
    for (size_t i = 1; i <= n && !rc; i++) {
        if (p[i] != '/' && p[i] != '\\' && p[i] != 0) continue;
        if (i == 2 && p[1] == ':') continue;                 /* "C:" */
        char c = p[i]; p[i] = 0;
#if defined(_WIN32)
        wchar_t *w = widen(p);
        if (!CreateDirectoryW(w, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) rc = -1;
        free(w);
#else
        if (mkdir(p, 0777) != 0 && errno != EEXIST) rc = -1;
#endif
        p[i] = c;
        if (!c) break;
    }
    free(p);
    return rc;
}

/* ------------------------------------------------------------------ thread pool
   A token needs hundreds of small parallel steps (pool_run calls), so waking up
   must be fast: idle workers spin for a short while, then sleep.

   A step is finished when all of its TASKS are finished, not when every worker
   has checked in: the caller and whichever workers are awake take all tasks, and
   a worker the OS has not scheduled (other programs using the CPU) simply misses
   the step instead of holding everyone up for a whole time slice.

   Claiming a task. P.work = (generation << 32) | tasks not claimed yet. A task
   is claimed with a compare-and-swap that lowers the count by one while the
   generation is unchanged, so a late worker (one that saw generation g, then
   was preempted) can never claim a task of generation g+1 with g's function:
   its CAS on a word carrying g fails once the caller has stored g+1, and a CAS
   that succeeds proves g still had an unclaimed task, i.e. g is not finished,
   so the caller is still inside pool_run(g) and has not overwritten fn / ctx /
   ntasks. That is why they are read after the claim, never before. A plain
   fetch-and-add could not be used: a stale worker's increment would land on
   the next generation's counter and skip one of its tasks.
   The caller resets P.done and stores the job before it publishes P.work
   (full barriers), and returns only when P.done == ntasks; every increment of
   P.done belongs to the current generation, because a task is counted after it
   has run and all of the previous generation's tasks were counted before the
   caller moved on. After its increment a worker touches only P.work, so the
   caller's ctx (often on its stack) is not read after pool_run returns.
   The generation wraps after 2^32 steps; a worker would have to sleep through
   exactly that many steps between its load and its CAS to be fooled.

   Results do not depend on which thread ran which task: the thread index only
   selects per-thread scratch memory, and every task writes its own outputs. The
   thread index stays in [0, n) and is unique among tasks running at once. */
#define MAX_THREADS 256
#ifdef _WIN32
typedef volatile LONG64 atomic64_t;
static long long at64_cas(atomic64_t *p, long long cmp, long long v) { return InterlockedCompareExchange64(p, v, cmp); } /* returns the old value */
static void at64_store(atomic64_t *p, long long v) { InterlockedExchange64(p, v); }
#else
typedef volatile long long atomic64_t;
static long long at64_cas(atomic64_t *p, long long cmp, long long v) {
    __atomic_compare_exchange_n(p, &cmp, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return cmp;
}
static void at64_store(atomic64_t *p, long long v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
#endif
/* A plain (unordered) read, for spinning only: what it returns is used as a hint and
   then confirmed by a CAS or an at_load, so no locked instruction hammers the cache
   line that other threads are writing. */
#define PEEK(x) (*(x))
static struct {
    int n;
    atomic64_t work;            /* (generation << 32) | tasks not claimed yet */
    atomic_t done, sleepers;
    unsigned gen;               /* the caller's generation counter */
    task_fn fn; void *ctx; int ntasks;   /* the current generation's job: read only after a claim */
#ifdef _WIN32
    CRITICAL_SECTION mu; CONDITION_VARIABLE cv;
#else
    pthread_mutex_t mu; pthread_cond_t cv;
#endif
} P;

static int cal_pool;
static atomic_t cal_width;
static int g_spin = 2000;     /* pause loops an idle worker spins before it sleeps */
static int g_active_spin = 120000; /* pause loops an idle worker spins during an active forward pass */
static int g_wait = 50000;    /* pause loops the caller spins on unfinished tasks before it yields */
static int g_spin_pilot;      /* immutable after workers start */
static atomic_t g_spin_reduced;
static atomic_t g_pool_active; /* nestable active-pass counter */

/* This hint does not publish job data; the unchanged generation protocol
   still orders all worker work. Do not acquire a shared cache line on GNU/Clang. */
static int pool_spin_snapshot(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&g_spin_reduced,__ATOMIC_RELAXED)!=0;
#else
    return at_load(&g_spin_reduced)!=0;
#endif
}

#define WORK_GEN(w) ((unsigned)((unsigned long long)(w) >> 32))
#define WORK_LEFT(w) ((int)((w) & 0xffffffffLL))

/* Claims and runs tasks of generation gen until it has none left to claim. */
static void run_tasks(int tid, unsigned gen) {
    long long w = PEEK(&P.work);
    for (;;) {
        if (WORK_GEN(w) != gen || WORK_LEFT(w) <= 0) return;
        long long old = at64_cas(&P.work, w, w - 1);
        if (old != w) { w = old; continue; }
        P.fn(P.ctx, P.ntasks - WORK_LEFT(w), tid);   /* claimed: g is unfinished, so the job is g's */
        at_inc(&P.done);
        w = PEEK(&P.work);
    }
}

#if defined(ARCH_X86)
static inline void cpu_relax(void) { _mm_pause(); }
#elif defined(ARCH_ARM64) && defined(_MSC_VER)
static inline void cpu_relax(void) { __yield(); }
#elif defined(ARCH_ARM64)
static inline void cpu_relax(void) { __asm__ __volatile__("yield"); }
#else
static inline void cpu_relax(void) {}
#endif

#ifdef _WIN32
static DWORD WINAPI worker(LPVOID arg)
#else
static void *worker(void *arg)
#endif
{
    int tid = (int)(intptr_t)arg;
    unsigned seen = 0;
    for (;;) {
        int spins = 0;
        const int reduced = pool_spin_snapshot();
        const int base_spin = g_spin_pilot && reduced ? g_spin / 2 : g_spin;
        while (WORK_GEN(PEEK(&P.work)) == seen) {
            const int target_spin = (PEEK(&g_pool_active) > 0 && !reduced) ? g_active_spin : base_spin;
            if (++spins < target_spin) { cpu_relax(); continue; }
            /* Sleep. Lost-wakeup proof: sleepers is raised (a full barrier) before the
               generation is read again, and pool_run stores the generation (a full
               barrier) before it reads sleepers, so either this thread sees the new
               generation or pool_run sees a sleeper and wakes it under the lock. */
#ifdef _WIN32
            EnterCriticalSection(&P.mu); at_inc(&P.sleepers);
            while (WORK_GEN(at64_cas(&P.work, 0, 0)) == seen) SleepConditionVariableCS(&P.cv, &P.mu, INFINITE);
            at_dec(&P.sleepers); LeaveCriticalSection(&P.mu);
#else
            pthread_mutex_lock(&P.mu); at_inc(&P.sleepers);
            while (WORK_GEN(at64_cas(&P.work, 0, 0)) == seen) pthread_cond_wait(&P.cv, &P.mu);
            at_dec(&P.sleepers); pthread_mutex_unlock(&P.mu);
#endif
        }
        seen = WORK_GEN(PEEK(&P.work));
        if (!cal_pool || tid < at_load(&cal_width)) run_tasks(tid, seen);
    }
    return 0;
}

#ifdef _WIN32
/* Order group-0 logical processors:
   1) primary logical CPU of each highest-EfficiencyClass (P-core) physical core,
   2) primary logical CPU of each lower-EfficiencyClass (E-core) physical core,
   3) remaining SMT sibling logical CPUs of P-cores. */
static int win_build_ordered_cpus(DWORD *out, int cap) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (!len) return 0;
    char *buf = (char *)malloc(len);
    if (!buf) return 0;
    int n_out = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        const DWORD max_bits = (DWORD)(sizeof(KAFFINITY) * 8);
        unsigned max_cls = 0;
        int have = 0;
        for (DWORD off = 0; off < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
            if (!r->Size || r->Size > len - off) break;
            if (r->Relationship == RelationProcessorCore && r->Processor.GroupCount > 0 &&
                r->Processor.GroupMask[0].Group == 0 && r->Processor.GroupMask[0].Mask != 0) {
                unsigned c = r->Processor.EfficiencyClass;
                if (!have || c > max_cls) { max_cls = c; have = 1; }
            }
            off += r->Size;
        }
        if (have) {
            /* Pass 1: primary logical CPU of each P-core (highest EfficiencyClass). */
            for (DWORD off = 0; off < len && n_out < cap;) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
                if (!r->Size || r->Size > len - off) break;
                if (r->Relationship == RelationProcessorCore && r->Processor.GroupCount > 0 &&
                    r->Processor.GroupMask[0].Group == 0 && r->Processor.EfficiencyClass == max_cls) {
                    KAFFINITY m = r->Processor.GroupMask[0].Mask;
                    for (DWORD bit = 0; bit < max_bits; bit++) {
                        if (m & ((KAFFINITY)1 << bit)) { out[n_out++] = bit; break; }
                    }
                }
                off += r->Size;
            }
            /* Pass 2: primary logical CPU of each E-core (lower EfficiencyClass). */
            for (DWORD off = 0; off < len && n_out < cap;) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
                if (!r->Size || r->Size > len - off) break;
                if (r->Relationship == RelationProcessorCore && r->Processor.GroupCount > 0 &&
                    r->Processor.GroupMask[0].Group == 0 && r->Processor.EfficiencyClass < max_cls) {
                    KAFFINITY m = r->Processor.GroupMask[0].Mask;
                    for (DWORD bit = 0; bit < max_bits; bit++) {
                        if (m & ((KAFFINITY)1 << bit)) { out[n_out++] = bit; break; }
                    }
                }
                off += r->Size;
            }
            /* Pass 3: remaining SMT sibling logical CPUs of P-cores. */
            for (DWORD off = 0; off < len && n_out < cap;) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
                if (!r->Size || r->Size > len - off) break;
                if (r->Relationship == RelationProcessorCore && r->Processor.GroupCount > 0 &&
                    r->Processor.GroupMask[0].Group == 0 && r->Processor.EfficiencyClass == max_cls) {
                    KAFFINITY m = r->Processor.GroupMask[0].Mask;
                    int skipped_first = 0;
                    for (DWORD bit = 0; bit < max_bits && n_out < cap; bit++) {
                        if (m & ((KAFFINITY)1 << bit)) {
                            if (!skipped_first) { skipped_first = 1; continue; }
                            out[n_out++] = bit;
                        }
                    }
                }
                off += r->Size;
            }
        }
    }
    free(buf);
    return n_out;
}
#endif

static void pool_start(int n, int calibration) {
    cal_pool = calibration; at_store(&cal_width, 1);
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    P.n = n;
    const char *spin = getenv("VKLLM_POOL_SPIN"), *wait = getenv("VKLLM_POOL_WAIT");
    const char *aspin = getenv("VKLLM_POOL_ACTIVE_SPIN");
    if (spin) g_spin = atoi(spin);
    if (wait) g_wait = atoi(wait);
    g_active_spin = 120000;
    if (aspin) {
        g_active_spin = atoi(aspin);
        if (g_active_spin < 0) g_active_spin = 0;
    } else if (spin) {
        g_active_spin = g_spin;
    }
    if (cal_pool || spin || wait || g_spin < 2) g_spin_pilot = 0;
#ifdef _WIN32
    { const char *e = getenv("VKLLM_POOL_PRIO"); SetThreadPriority(GetCurrentThread(), e ? atoi(e) : 1); }
    DWORD ordered_cpu[64];
    int n_ordered = win_build_ordered_cpus(ordered_cpu, 64);
    const char *pin_env = getenv("VKLLM_PIN_CORES");
    int pin_cores = (pin_env && strcmp(pin_env, "1") == 0);
    if (n_ordered > 0) {
        DWORD cpu0 = ordered_cpu[0];
        SetThreadIdealProcessor(GetCurrentThread(), cpu0);
        if (pin_cores) SetThreadAffinityMask(GetCurrentThread(), ((DWORD_PTR)1) << cpu0);
    }
    InitializeCriticalSection(&P.mu); InitializeConditionVariable(&P.cv);
    for (int i = 1; i < n; i++) {
        HANDLE t = CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)i, 0, NULL);
        if (!t) { P.n = i; break; }
        if (n_ordered > 0) {
            DWORD cpui = ordered_cpu[i % n_ordered];
            SetThreadIdealProcessor(t, cpui);
            if (pin_cores) SetThreadAffinityMask(t, ((DWORD_PTR)1) << cpui);
        }
        CloseHandle(t);
    }
#else
    /* A single caller can still run all tasks without worker synchronization. */
    if (pthread_mutex_init(&P.mu, NULL)) { P.n = 1; return; }
    if (pthread_cond_init(&P.cv, NULL)) {
        pthread_mutex_destroy(&P.mu);
        P.n = 1;
        return;
    }
    for (int i = 1; i < n; i++) { pthread_t th; if (pthread_create(&th, NULL, worker, (void *)(intptr_t)i)) { P.n=i; break; } pthread_detach(th); }
#endif
}
void pool_init(int n) { pool_start(n, 0); }
int calibration_pool_init(int n) { pool_start(n, 1); return P.n; }
void calibration_pool_width(int n) {
    if (cal_pool) at_store(&cal_width, n < 1 ? 1 : n > P.n ? P.n : n);
}
int pool_size(void) { return P.n; }
void pool_idle_spin_prepare(int enabled) { if (!P.n) g_spin_pilot = enabled != 0; }
int pool_idle_spin_available(void) { return g_spin_pilot && P.n > 1; }
int pool_idle_spin_set(int reduced) {
    if (!pool_idle_spin_available()) return 0;
    at_store(&g_spin_reduced, reduced != 0);
    return reduced != 0;
}
void pool_active_begin(void) {
    at_inc(&g_pool_active);
}
void pool_set_server_interactive(int enabled) {
    if (!enabled) return;
#ifdef _WIN32
    if (!getenv("VKLLM_POOL_PRIO")) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
#endif
    if (!getenv("VKLLM_POOL_ACTIVE_SPIN") && !getenv("VKLLM_POOL_SPIN") && g_active_spin > 4000) g_active_spin = 4000;
    if (!getenv("VKLLM_POOL_SPIN") && g_spin > 2000) g_spin = 2000;
}
void pool_active_end(void) {
    for (;;) {
        long cur = (long)at_load(&g_pool_active);
        if (cur <= 0) return;
#ifdef _WIN32
        if (InterlockedCompareExchange((LONG volatile *)&g_pool_active, (LONG)(cur - 1), (LONG)cur) == (LONG)cur) return;
#else
        int exp = (int)cur;
        if (__atomic_compare_exchange_n(&g_pool_active, &exp, exp - 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return;
#endif
    }
}

void pool_run(task_fn fn, void *ctx, int ntasks) {
    if (ntasks <= 0) return;
    if (P.n == 1 || ntasks == 1) { for (int i = 0; i < ntasks; i++) fn(ctx, i, 0); return; }
    P.fn = fn; P.ctx = ctx; P.ntasks = ntasks;
    at_store(&P.done, 0);
    unsigned g = ++P.gen;
    at64_store(&P.work, (long long)(((unsigned long long)g << 32) | (unsigned)ntasks));
    if (at_load(&P.sleepers) > 0) {
#ifdef _WIN32
        EnterCriticalSection(&P.mu); WakeAllConditionVariable(&P.cv); LeaveCriticalSection(&P.mu);
#else
        pthread_mutex_lock(&P.mu); pthread_cond_broadcast(&P.cv); pthread_mutex_unlock(&P.mu);
#endif
    }
    run_tasks(0, g);
    /* The tasks still running belong to workers; one of them may have been preempted,
       so after a short spin give the CPU away instead of burning it. */
    for (int spins = 0; !(PEEK(&P.done) == ntasks && at_load(&P.done) == ntasks); spins++) {
        if (spins < g_wait) cpu_relax();
#ifdef _WIN32
        else SwitchToThread();
#else
        else sched_yield();
#endif
    }
}

/* ------------------------------------------------------------------ console */
#ifdef _WIN32
static HANDLE hout = NULL; static int out_is_console = 0;
static HANDLE hin = NULL; static int in_is_console = 0;
#endif
static char obuf[1 << 16]; static size_t olen = 0;

static volatile int g_writing, g_ctrlc;
void ctrlc_set_writing(int writing) { g_ctrlc = 0; g_writing = writing; }
int ctrlc_pressed(void) { return g_ctrlc; }
#ifdef _WIN32
static BOOL WINAPI ctrl_handler(DWORD type) {
    if ((type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) && g_writing) { g_ctrlc = 1; return TRUE; }
    return FALSE;   /* not writing: the default action (quit) */
}
#else
#include <signal.h>
#include <unistd.h>
static void sigint_handler(int sig) {
    (void)sig;
    if (g_writing) { g_ctrlc = 1; return; }
    _exit(130);
}
#endif

void console_init(void) {
#ifndef _WIN32
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = sigint_handler;
    sigaction(SIGINT, &sa, NULL);
#endif
#ifdef _WIN32
    SetConsoleCtrlHandler(ctrl_handler, TRUE);
    DWORD mode;
    hout = GetStdHandle(STD_OUTPUT_HANDLE);
    out_is_console = GetConsoleMode(hout, &mode);
    if (out_is_console) SetConsoleMode(hout, mode | 0x0004 /* ENABLE_VIRTUAL_TERMINAL_PROCESSING */);
    hin = GetStdHandle(STD_INPUT_HANDLE);
    in_is_console = GetConsoleMode(hin, &mode);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

/* length of the longest prefix of s[0..n) that ends on a complete UTF-8 character */
static size_t utf8_complete(const char *s, size_t n) {
    size_t i = n, k = 0;
    while (i > 0 && k < 4) {
        unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) == 0x80) { i--; k++; continue; }
        size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return (k + 1 >= need) ? n : i - 1;
    }
    return n;
}

void out_flush(void) {
    size_t n = utf8_complete(obuf, olen);
    if (!n) return;
#ifdef _WIN32
    if (out_is_console) {
        int wn = MultiByteToWideChar(CP_UTF8, 0, obuf, (int)n, NULL, 0);
        wchar_t *w = (wchar_t *)malloc(sizeof(wchar_t) * (wn + 1));
        MultiByteToWideChar(CP_UTF8, 0, obuf, (int)n, w, wn);
        DWORD wr; WriteConsoleW(hout, w, wn, &wr, NULL);
        free(w);
    } else
#endif
    { fwrite(obuf, 1, n, stdout); fflush(stdout); }
    memmove(obuf, obuf + n, olen - n);
    olen -= n;
}

void out_write(const char *s, size_t n) {
    while (n > 0) {
        size_t k = sizeof obuf - olen; if (k > n) k = n;
        memcpy(obuf + olen, s, k); olen += k; s += k; n -= k;
        if (olen > sizeof obuf / 2) out_flush();
    }
    out_flush();
}

int read_line_utf8(char *buf, int cap) {
#ifdef _WIN32
    if (in_is_console) {
        wchar_t w[8192]; DWORD got = 0;
        if (!ReadConsoleW(hin, w, 8191, &got, NULL) || got == 0) return -1;
        while (got > 0 && (w[got - 1] == L'\n' || w[got - 1] == L'\r')) got--;
        if (got == 1 && w[0] == 26) return -1; /* Ctrl+Z */
        int n = WideCharToMultiByte(CP_UTF8, 0, w, (int)got, buf, cap - 1, NULL, NULL);
        buf[n] = 0;
        return n;
    }
#endif
    if (!fgets(buf, cap, stdin)) return -1;
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    return (int)n;
}

char **utf8_argv(int argc, char **argv) {
#ifdef _WIN32
    int n = 0;
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w || n != argc) return argv;
    char **out = (char **)malloc(sizeof(char *) * (argc + 1));
    for (int i = 0; i < argc; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
        out[i] = (char *)malloc(len);
        WideCharToMultiByte(CP_UTF8, 0, w[i], -1, out[i], len, NULL, NULL);
    }
    out[argc] = NULL;
    LocalFree(w);
    return out;
#else
    (void)argc;
    return argv;
#endif
}

/* ------------------------------------------------------------------ files */
FILE *fopen_utf8(const char *path, const char *mode) {
#ifdef _WIN32
    wchar_t *wp = widen(path), wm[8];
    int i = 0;
    for (; mode[i] && i < 7; i++) wm[i] = (wchar_t)mode[i];
    wm[i] = 0;
    FILE *f = wp ? _wfopen(wp, wm) : NULL;
    free(wp);
    return f;
#else
    return fopen(path, mode);
#endif
}

static int atomic_publish_utf8(const char *path, const void *bytes, size_t len, int replace,
                               int (*writer)(FILE *,void *),void *ctx) {
    if (!path || !*path || (!bytes && len)) return -1;
#ifdef _WIN32
    wchar_t *dst = widen(path);
    if (!dst) return -1;
    size_t n = wcslen(dst);
    wchar_t *tmp = calloc(n + 64, sizeof *tmp);
    if (!tmp) { free(dst); return -1; }
    HANDLE h = INVALID_HANDLE_VALUE;
    static volatile LONG seq;
    for (int i = 0; i < 128 && h == INVALID_HANDLE_VALUE; ++i) {
        if (swprintf(tmp, n + 64, L"%ls.vk-%lu-%lu.tmp", dst, (unsigned long)GetCurrentProcessId(),
                     (unsigned long)InterlockedIncrement(&seq)) < 0) break;
        h = CreateFileW(tmp, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE && GetLastError() != ERROR_FILE_EXISTS) break;
    }
    int ok = h != INVALID_HANDLE_VALUE;
    if (ok) {
        size_t pos = 0;
        while (ok && pos < len) {
            DWORD count = len-pos > 1048576 ? 1048576 : (DWORD)(len-pos), wrote = 0;
            ok = WriteFile(h, (const char *)bytes + pos, count, &wrote, NULL) && wrote == count;
            pos += wrote;
        }
        if (writer) {
            int fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_WRONLY);
            if (fd < 0) { CloseHandle(h); ok = 0; }
            else {
                FILE *out = _fdopen(fd,"wb");
                if (!out) { _close(fd); ok = 0; }
                else {
                    ok = !writer(out,ctx) && !ferror(out) && !fflush(out) && FlushFileBuffers(h);
                    if (fclose(out)) ok = 0;
                }
            }
        } else {
            if (ok) ok = FlushFileBuffers(h) != 0;
            if (!CloseHandle(h)) ok = 0;
        }
        if (ok) ok = MoveFileExW(tmp, dst, (replace ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH) != 0;
        if (!ok) DeleteFileW(tmp);
    }
    free(tmp); free(dst); return ok ? 0 : -1;
#else
    size_t n = strlen(path);
    if (n > SIZE_MAX - 16) return -1;
    char *tmp = malloc(n + 16);
    if (!tmp) return -1;
    snprintf(tmp, n+16, "%s.vk-XXXXXX", path);
    int fd = mkstemp(tmp), ok = fd >= 0;
    if (ok) {
        struct stat st;
        if (!lstat(path, &st)) ok = replace && S_ISREG(st.st_mode) && fchmod(fd, st.st_mode & 0777) == 0;
        else if (errno != ENOENT) ok = 0;
        size_t pos = 0;
        while (ok && pos < len) {
            size_t count = len-pos > 1048576 ? 1048576 : len-pos;
            ssize_t wrote = write(fd, (const char *)bytes + pos, count);
            if (wrote < 0 && errno == EINTR) continue;
            if (wrote <= 0) ok = 0; else pos += (size_t)wrote;
        }
        if (ok && writer) {
            FILE *out = fdopen(fd,"wb");
            if (!out) { close(fd); ok = 0; }
            else {
                ok = !writer(out,ctx) && !ferror(out) && !fflush(out) && !fsync(fd);
                if (fclose(out)) ok = 0;
            }
        } else {
            if (ok && fsync(fd)) ok = 0;
            if (close(fd)) ok = 0;
        }
        if (ok && (replace ? rename(tmp, path) : link(tmp, path))) ok = 0;
        if (!ok || !replace) unlink(tmp);
    }
    free(tmp); return ok ? 0 : -1;
#endif
}

int atomic_write_utf8(const char *path, const void *bytes, size_t len) {
    return atomic_publish_utf8(path, bytes, len, 1, NULL, NULL);
}
int atomic_stream_utf8(const char *path,int (*writer)(FILE *,void *),void *ctx) {
    return writer ? atomic_publish_utf8(path,NULL,0,1,writer,ctx) : -1;
}
int atomic_create_utf8(const char *path, const void *bytes, size_t len) {
    return atomic_publish_utf8(path, bytes, len, 0, NULL, NULL);
}

#ifdef __APPLE__
char *platform_executable_path(void) {
    uint32_t size = 0;
    (void)_NSGetExecutablePath(NULL, &size);
    char *raw = size ? malloc(size) : NULL;
    if (!raw) return NULL;
    char *path = _NSGetExecutablePath(raw, &size) == 0 ? realpath(raw, NULL) : NULL;
    free(raw);
    return path;
}
#endif

void exe_dir(char *buf, int cap) {
    if (!buf || cap <= 0) return;
    buf[0] = 0;
#ifdef _WIN32
    wchar_t w[1024];
    DWORD n = GetModuleFileNameW(NULL, w, 1024);
    if (n == 0 || n >= 1024) return;
    while (n > 0 && w[n - 1] != L'\\' && w[n - 1] != L'/') n--;
    w[n] = 0;
    WideCharToMultiByte(CP_UTF8, 0, w, -1, buf, cap, NULL, NULL);
#elif defined(__APPLE__)
    char *path = platform_executable_path();
    if (!path) return;
    const char *slash = strrchr(path, '/');
    size_t len = slash ? (size_t)(slash - path) + 1 : 0;
    if (len && len < (size_t)cap) {
        memcpy(buf, path, len);
        buf[len] = 0;
    }
    free(path);
#else
    ssize_t n = readlink("/proc/self/exe", buf, cap - 1);
    if (n <= 0) { buf[0] = 0; return; }
    while (n > 0 && buf[n - 1] != '/') n--;
    buf[n] = 0;
#endif
}

/* ------------------------------------------------------------------ child processes */
#ifdef _WIN32
struct Proc { HANDLE ph, in_w, out_r; int exited; DWORD code; };
static HANDLE g_job = NULL;

void sleep_ms(int ms) { Sleep((DWORD)ms); }

/* Quotes one argument the way CommandLineToArgvW / the C runtime read it back. */
static void wq_append(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *s, int quote_always) {
    size_t need = wcslen(s) * 2 + 4;
    if (*len + need + 2 > *cap) { *cap = (*len + need + 2) * 2; *buf = (wchar_t *)realloc(*buf, *cap * sizeof(wchar_t)); }
    wchar_t *o = *buf + *len;
    int q = quote_always || !*s || wcspbrk(s, L" \t\n\v\"") != NULL;
    if (!q) { wcscpy(o, s); *len += wcslen(s); return; }
    *o++ = L'"';
    for (const wchar_t *p = s;; p++) {
        int nb = 0;
        while (*p == L'\\') { p++; nb++; }
        if (!*p) { for (int i = 0; i < nb * 2; i++) *o++ = L'\\'; break; }
        if (*p == L'"') { for (int i = 0; i < nb * 2 + 1; i++) *o++ = L'\\'; *o++ = L'"'; }
        else { for (int i = 0; i < nb; i++) *o++ = L'\\'; *o++ = *p; }
    }
    *o++ = L'"';
    *len = (size_t)(o - *buf);
}

/* Finds a program on PATH (trying PATHEXT's .com/.exe/.bat/.cmd). */
static int find_program(const wchar_t *name, wchar_t *out, DWORD cap) {
    static const wchar_t *exts[] = {L".exe", L".com", L".cmd", L".bat", NULL};
    const wchar_t *dot = wcsrchr(name, L'.'), *s1 = wcsrchr(name, L'\\'), *s2 = wcsrchr(name, L'/');
    const wchar_t *sl = s1 > s2 ? s1 : s2;
    if (dot && (!sl || dot > sl)) {   /* it has an extension: try the name as it is first */
        if (SearchPathW(NULL, name, NULL, cap, out, NULL)) return 1;
    }
    for (int i = 0; exts[i]; i++) if (SearchPathW(NULL, name, exts[i], cap, out, NULL)) return 1;
    return 0;
}

Proc *proc_start(const char *const *argv, const char *const *env, const char *cwd, int merge_err,
                 const char *err_path, int allow_script, char *err, int errcap) {
    if (!argv || !argv[0] || !argv[0][0]) { snprintf(err, errcap, "no command given"); return NULL; }
    wchar_t *w0 = widen(argv[0]), prog[MAX_PATH * 2];
    if (!find_program(w0, prog, MAX_PATH * 2)) {
        snprintf(err, errcap, "program '%s' not found (is it installed and on PATH?)", argv[0]); free(w0); return NULL;
    }
    free(w0);
    size_t pl = wcslen(prog);
    int script = pl > 4 && (!_wcsicmp(prog + pl - 4, L".bat") || !_wcsicmp(prog + pl - 4, L".cmd"));
    if (script && !allow_script) {
        snprintf(err, errcap, "'%s' is a .bat/.cmd script; tools whose arguments come from the model must be programs (.exe)", argv[0]);
        return NULL;
    }
    wchar_t *cmd = NULL; size_t len = 0, cap = 0;
    wq_append(&cmd, &len, &cap, prog, 1);
    for (int i = 1; argv[i]; i++) {
        wchar_t *wa = widen(argv[i]);
        cmd[len++] = L' ';
        wq_append(&cmd, &len, &cap, wa, 0);
        free(wa);
    }
    cmd[len] = 0;
    wchar_t *full = cmd;
    if (script) {   /* cmd.exe /d /s /c "<command line>" */
        wchar_t comspec[MAX_PATH];
        if (!GetEnvironmentVariableW(L"ComSpec", comspec, MAX_PATH)) wcscpy(comspec, L"cmd.exe");
        size_t n = wcslen(comspec) + len + 32;
        full = (wchar_t *)malloc(n * sizeof(wchar_t));
        _snwprintf(full, n, L"\"%ls\" /d /s /c \"%ls\"", comspec, cmd);
        free(cmd);
    }
    /* environment: the current one plus the extras */
    wchar_t *envblk = NULL;
    if (env && env[0]) {
        wchar_t *cur = GetEnvironmentStringsW();
        size_t cn = 0;
        while (cur[cn] || cur[cn + 1]) cn++;
        cn += 2;
        size_t en = 0;
        for (int i = 0; env[i]; i++) en += strlen(env[i]) * 2 + 2;
        envblk = (wchar_t *)malloc((cn + en + 2) * sizeof(wchar_t));
        size_t o = 0;
        for (wchar_t *p = cur; *p; p += wcslen(p) + 1) {   /* keep variables not overridden */
            int skip = 0;
            const wchar_t *eq = wcschr(p + 1, L'=');
            for (int i = 0; env[i] && eq && !skip; i++) {
                const char *e2 = strchr(env[i], '=');
                size_t kl = e2 ? (size_t)(e2 - env[i]) : strlen(env[i]);
                if ((size_t)(eq - p) == kl) {
                    int same = 1;
                    for (size_t k = 0; k < kl && same; k++) same = towupper(p[k]) == (wchar_t)toupper((unsigned char)env[i][k]);
                    skip = same;
                }
            }
            if (!skip) { wcscpy(envblk + o, p); o += wcslen(p) + 1; }
        }
        for (int i = 0; env[i]; i++) {
            int n = MultiByteToWideChar(CP_UTF8, 0, env[i], -1, envblk + o, (int)(en + cn - o));
            o += n;
        }
        envblk[o] = 0;
        FreeEnvironmentStringsW(cur);
    }
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE in_r, in_w, out_r, out_w, eh = NULL;
    CreatePipe(&in_r, &in_w, &sa, 0); SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    CreatePipe(&out_r, &out_w, &sa, 1 << 16); SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    if (merge_err) eh = out_w;
    else {
        wchar_t *ep = err_path && err_path[0] ? widen(err_path) : NULL;
        eh = CreateFileW(ep ? ep : L"NUL", ep ? FILE_APPEND_DATA : GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                         ep ? OPEN_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (eh == INVALID_HANDLE_VALUE) eh = NULL;   /* no error output then */
        free(ep);
    }
    STARTUPINFOW si; memset(&si, 0, sizeof si); si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = in_r; si.hStdOutput = out_w; si.hStdError = eh;
    PROCESS_INFORMATION pi;
    wchar_t *wcwd = cwd && cwd[0] ? widen(cwd) : NULL;
    BOOL ok = CreateProcessW(NULL, full, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, envblk, wcwd, &si, &pi);
    DWORD le = GetLastError();
    free(full); free(envblk); free(wcwd);
    CloseHandle(in_r); CloseHandle(out_w);
    if (!merge_err && eh) CloseHandle(eh);
    if (!ok) {
        CloseHandle(in_w); CloseHandle(out_r);
        snprintf(err, errcap, "cannot start '%s' (Windows error %lu)", argv[0], (unsigned long)le);
        return NULL;
    }
    if (!g_job) {   /* children end with this program */
        g_job = CreateJobObjectW(NULL, NULL);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li; memset(&li, 0, sizeof li);
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (g_job) SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &li, sizeof li);
    }
    if (g_job) AssignProcessToJobObject(g_job, pi.hProcess);
    CloseHandle(pi.hThread);
    Proc *p = (Proc *)calloc(1, sizeof(Proc));
    p->ph = pi.hProcess; p->in_w = in_w; p->out_r = out_r;
    return p;
}
int proc_write(Proc *p, const char *buf, size_t n) {
    while (n > 0) {
        DWORD w = 0;
        if (!p->in_w || !WriteFile(p->in_w, buf, (DWORD)(n > (1u << 30) ? (1u << 30) : n), &w, NULL)) return -1;
        buf += w; n -= w;
    }
    return 0;
}
void proc_close_input(Proc *p) { if (p->in_w) { CloseHandle(p->in_w); p->in_w = NULL; } }
int proc_read(Proc *p, char *buf, int cap, int timeout_ms) {
    double t0 = now_sec();
    for (;;) {
        DWORD avail = 0;
        if (!PeekNamedPipe(p->out_r, NULL, 0, NULL, &avail, NULL)) return -1;
        if (avail > 0) {
            DWORD got = 0;
            if (!ReadFile(p->out_r, buf, avail < (DWORD)cap ? avail : (DWORD)cap, &got, NULL)) return -1;
            return (int)got;
        }
        if ((now_sec() - t0) * 1000 >= timeout_ms) return 0;
        Sleep(1);
    }
}
int proc_wait(Proc *p, int timeout_ms, int *code) {
    if (!p->exited) {
        if (WaitForSingleObject(p->ph, (DWORD)(timeout_ms < 0 ? 0 : timeout_ms)) != WAIT_OBJECT_0) return 0;
        GetExitCodeProcess(p->ph, &p->code); p->exited = 1;
    }
    if (code) *code = (int)p->code;
    return 1;
}
void proc_kill(Proc *p) { if (!p->exited) TerminateProcess(p->ph, 1); }
void proc_free(Proc *p) {
    if (!p) return;
    proc_close_input(p);
    if (!proc_wait(p, 0, NULL)) { proc_kill(p); WaitForSingleObject(p->ph, 2000); }
    CloseHandle(p->out_r); CloseHandle(p->ph);
    free(p);
}
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <time.h>
int platform_private_fd(int fd) {
    if (fd < 0) return -1;
    if (fd > STDERR_FILENO && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0) return fd;
    int high = fd <= STDERR_FILENO ? fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1) : -1;
    int saved = errno;
    close(fd);
    errno = saved;
    return high;
}

struct Proc { pid_t pid; int in_w, out_r, exited, code; };
static Proc *g_procs[64]; static int g_nprocs;
static void procs_atexit(void) { for (int i = 0; i < g_nprocs; i++) if (g_procs[i] && !g_procs[i]->exited) kill(g_procs[i]->pid, SIGTERM); }

void sleep_ms(int ms) { struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L}; nanosleep(&ts, NULL); }

Proc *proc_start(const char *const *argv, const char *const *env, const char *cwd, int merge_err,
                 const char *err_path, int allow_script, char *err, int errcap) {
    (void)allow_script;
    if (!argv || !argv[0] || !argv[0][0]) { snprintf(err, errcap, "no command given"); return NULL; }
    static int once;
    if (!once) { once = 1; signal(SIGPIPE, SIG_IGN); atexit(procs_atexit); }
    Proc *p = calloc(1, sizeof *p);
    if (!p) { snprintf(err, errcap, "cannot allocate child process"); return NULL; }
    int pin[2], pout[2], perr[2];
    int *pipes[] = {pin, pout, perr};
    int opened = 0;
    const char *operation = "pipe";
    for (int i = 0; i < 3; ++i) {
        if (pipe(pipes[i])) goto launch_failed;
        ++opened;
        /* A GUI launch may leave stdin/stdout closed. Keep pipe ends out of
           the stdio range so dup2 and subsequent closes cannot alias them. */
        for (int j = 0; j < 2; ++j) {
            pipes[i][j] = platform_private_fd(pipes[i][j]);
            if (pipes[i][j] < 0) goto launch_failed;
        }
    }
    operation = "fork";
    pid_t pid = fork();
    if (pid < 0) goto launch_failed;
    if (pid == 0) {
        if (dup2(pin[0], 0) < 0 || dup2(pout[1], 1) < 0 ||
            (merge_err && dup2(pout[1], 2) < 0)) goto child_failed;
        if (!merge_err) {
            int fd = err_path && err_path[0] ? open(err_path, O_WRONLY | O_CREAT | O_APPEND, 0644) : open("/dev/null", O_WRONLY);
            if (fd >= 0 && fd != 2) {
                if (dup2(fd, 2) < 0) goto child_failed;
                close(fd);
            }
        }
        close(pin[0]); close(pout[1]);
        for (int i = 0; env && env[i]; i++) putenv((char *)env[i]);
        if (cwd && cwd[0] && chdir(cwd)) goto child_failed;
        execvp(argv[0], (char *const *)argv);
child_failed: {
            int e = errno;
            while (write(perr[1], &e, sizeof e) < 0 && errno == EINTR) {}
        }
        _exit(127);
    }
    close(pin[0]); close(pout[1]); close(perr[1]);
    int e = 0;
    ssize_t r;
    do r = read(perr[0], &e, sizeof e); while (r < 0 && errno == EINTR);
    if (r < 0) e = errno;
    close(perr[0]);
    if (r != 0) {
        if (r != sizeof e) {
            if (r > 0) e = EIO;
            kill(pid, SIGKILL);
        }
        while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
        free(p);
        close(pin[1]); close(pout[0]);
        if (e == ENOENT) snprintf(err, errcap, "program '%s' not found (is it installed and on PATH?)", argv[0]);
        else snprintf(err, errcap, "cannot start '%s': %s", argv[0], strerror(e));
        return NULL;
    }
    p->pid = pid; p->in_w = pin[1]; p->out_r = pout[0];
    int slot = 0;
    while (slot < g_nprocs && g_procs[slot]) ++slot;
    if (slot < 64) {
        g_procs[slot] = p;
        if (slot == g_nprocs) ++g_nprocs;
    }
    return p;

launch_failed:
    snprintf(err, errcap, "%s: %s", operation, strerror(errno));
    for (int i = 0; i < opened; ++i) {
        if (pipes[i][0] >= 0) close(pipes[i][0]);
        if (pipes[i][1] >= 0) close(pipes[i][1]);
    }
    free(p);
    return NULL;
}
int proc_write(Proc *p, const char *buf, size_t n) {
    while (n > 0) {
        if (p->in_w < 0) return -1;
        ssize_t w = write(p->in_w, buf, n);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        buf += w; n -= (size_t)w;
    }
    return 0;
}
void proc_close_input(Proc *p) { if (p->in_w >= 0) { close(p->in_w); p->in_w = -1; } }
int proc_read(Proc *p, char *buf, int cap, int timeout_ms) {
    struct pollfd pf = {p->out_r, POLLIN, 0};
    int r;
    do r = poll(&pf, 1, timeout_ms); while (r < 0 && errno == EINTR && !ctrlc_pressed());
    if (r == 0 || (r < 0 && errno == EINTR)) return 0;
    if (r < 0) return -1;
    ssize_t n;
    do n = read(p->out_r, buf, (size_t)cap); while (n < 0 && errno == EINTR);
    return n <= 0 ? -1 : (int)n;
}
int proc_wait(Proc *p, int timeout_ms, int *code) {
    double t0 = now_sec();
    while (!p->exited) {
        int st;
        pid_t r = waitpid(p->pid, &st, WNOHANG);
        if (r == p->pid) { p->exited = 1; p->code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0); break; }
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) { p->exited = 1; p->code = -1; break; }
        if ((now_sec() - t0) * 1000 >= timeout_ms) return 0;
        sleep_ms(2);
    }
    if (code) *code = p->code;
    return 1;
}
void proc_kill(Proc *p) { if (!p->exited) kill(p->pid, SIGKILL); }
void proc_free(Proc *p) {
    if (!p) return;
    proc_close_input(p);
    if (!proc_wait(p, 200, NULL)) { kill(p->pid, SIGTERM); if (!proc_wait(p, 1000, NULL)) { proc_kill(p); proc_wait(p, 2000, NULL); } }
    close(p->out_r);
    for (int i = 0; i < g_nprocs; i++) if (g_procs[i] == p) g_procs[i] = NULL;
    free(p);
}
#endif

/* The MCP launcher supports PATH search, scripts and long-lived pipes. This
   separate transport accepts no external command/path and needs no proc registry. */
typedef struct {
    const void *request;
    size_t request_size, reply_size;
} TuneInput;

static GpuHelperStatus gpu_frame_finish(GpuHelperReply *o) {
    size_t n = o->len, p = sizeof(GPU_HELPER_FRAME) - 1;
    if (n <= p || memcmp(o->payload, GPU_HELPER_FRAME, p) || o->payload[n-1] != '\n')
        return GPU_HELPER_PROTOCOL;
    --n;
    if (n > p && o->payload[n-1] == '\r') --n;
    if (n <= p) return GPU_HELPER_PROTOCOL;
    for (size_t i = p; i < n; ++i) {
        unsigned char c = (unsigned char)o->payload[i];
        if (c < 0x20 || c == 0x7f) return GPU_HELPER_PROTOCOL;
    }
    o->len = n - p;
    memmove(o->payload, o->payload + p, o->len);
    o->payload[o->len] = 0;
    return GPU_HELPER_OK;
}

static GpuHelperStatus child_finish(GpuHelperReply *o, const TuneInput *t) {
    if (!t) return gpu_frame_finish(o);
    return o->len == t->reply_size ? GPU_HELPER_OK : GPU_HELPER_PROTOCOL;
}

#ifdef _WIN32
#define GPU_WIDE_(s) L##s
#define GPU_WIDE(s) GPU_WIDE_(s)
/* Win10 job-list attribute; older SDK headers hide this spelling when building
   the rest of vkllm for Win7. Older kernels must fail closed, not launch first
   and race parent exit before AssignProcessToJobObject. */
#ifdef PROC_THREAD_ATTRIBUTE_JOB_LIST
#define GPU_JOB_LIST PROC_THREAD_ATTRIBUTE_JOB_LIST
#else
#define GPU_JOB_LIST ProcThreadAttributeValue(13, FALSE, TRUE, FALSE)
#endif
static double gpu_clock(void) { return (double)GetTickCount64() * 0.001; }

/* A child that hangs before reading stdin must not block the timer thread.
   The writer owns the pipe and a copy, so termination never needs to join it
   indefinitely or leave a pointer into the caller's request. */
typedef struct { HANDLE pipe; DWORD size; unsigned char data[]; } TrialWriter;
static DWORD WINAPI trial_write(LPVOID arg) {
    TrialWriter *w = arg;
    DWORD sent = 0;
    int ok = WriteFile(w->pipe, w->data, w->size, &sent, NULL) && sent == w->size;
    CloseHandle(w->pipe);
    free(w);
    return ok ? 0 : 1;
}
static GpuHelperStatus child_transport(GpuHelperMode mode, int device, double end,
                                       GpuHelperReply *o, const TuneInput *t) {
    GpuHelperStatus status = GPU_HELPER_LAUNCH;
    HANDLE rd = NULL, wr = NULL, nul = INVALID_HANDLE_VALUE, job = NULL;
    HANDLE input = NULL, send = NULL, writer = NULL;
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    STARTUPINFOEXW sx; PROCESS_INFORMATION pi; SIZE_T bytes = 0; int attr_ready = 0;
    memset(&sx, 0, sizeof sx); memset(&pi, 0, sizeof pi);
    wchar_t *image = (wchar_t *)malloc(32768u * sizeof(wchar_t)), cmd[128];
    if (!image) goto done;
    DWORD n = GetModuleFileNameW(NULL, image, 32768u);
    if (!n || n >= 32768u) goto done;
    /* argv[0] is informational; lpApplicationName is the exact current image.
       Only fixed ASCII words and one formatted int enter the command line. */
    int written = t ? swprintf(cmd, sizeof cmd / sizeof *cmd, L"vkllm " GPU_WIDE(TUNE_HELPER_ARG))
                    : swprintf(cmd, sizeof cmd / sizeof *cmd,
                           L"vkllm " GPU_WIDE(GPU_HELPER_ARG) L" %ls %d",
                           mode == GPU_HELPER_LIST ? L"list" : L"probe", device);
    if (written <= 0 || (size_t)written >= sizeof cmd / sizeof *cmd) goto done;
    if (!CreatePipe(&rd, &wr, &sa, 0) || !SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0))
        goto done;
    if (t && (!CreatePipe(&input, &send, &sa, 0) || !SetHandleInformation(send, HANDLE_FLAG_INHERIT, 0)))
        goto done;
    nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                      &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (nul == INVALID_HANDLE_VALUE) goto done;
    job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim;
    memset(&lim, 0, sizeof lim);
    lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
                                          JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
    lim.BasicLimitInformation.ActiveProcessLimit = 1;
    if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof lim))
        goto done;
    InitializeProcThreadAttributeList(NULL, 2, 0, &bytes);
    if (!bytes || !(sx.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(bytes))) goto done;
    if (!InitializeProcThreadAttributeList(sx.lpAttributeList, 2, 0, &bytes)) goto done;
    attr_ready = 1;
    HANDLE allow[] = {wr, nul, input};
    if (!UpdateProcThreadAttribute(sx.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   allow, (t ? 3 : 2) * sizeof(HANDLE), NULL, NULL)) goto done;
    if (!UpdateProcThreadAttribute(sx.lpAttributeList, 0, GPU_JOB_LIST,
                                   &job, sizeof job, NULL, NULL)) { status = GPU_HELPER_UNAVAILABLE; goto done; }
    sx.StartupInfo.cb = sizeof sx;
    sx.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    sx.StartupInfo.wShowWindow = SW_HIDE;
    sx.StartupInfo.hStdInput = t ? input : nul;
    sx.StartupInfo.hStdError = nul;
    sx.StartupInfo.hStdOutput = wr;
    if (t && ctrlc_pressed()) goto done;
    if (gpu_clock() >= end) { status = GPU_HELPER_TIMEOUT; goto done; }
    if (!CreateProcessW(image, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW |
                        EXTENDED_STARTUPINFO_PRESENT, NULL, NULL, &sx.StartupInfo, &pi)) goto done;
    CloseHandle(wr); wr = NULL;
    CloseHandle(pi.hThread); pi.hThread = NULL;
    if (t) {
        CloseHandle(input); input = NULL;
        TrialWriter *w = malloc(sizeof *w + t->request_size);
        if (!w) goto done;
        w->pipe = send;
        w->size = (DWORD)t->request_size;
        memcpy(w->data, t->request, t->request_size);
        writer = CreateThread(NULL, 0, trial_write, w, 0, NULL);
        if (!writer) { free(w); goto done; }
        send = NULL;
    }
    for (;;) {
        if (t && ctrlc_pressed()) { status = GPU_HELPER_IO; break; }
        if (gpu_clock() >= end) { status = GPU_HELPER_TIMEOUT; break; }
        if (writer) {
            DWORD result = WaitForSingleObject(writer, 0), code;
            if (result == WAIT_OBJECT_0 && GetExitCodeThread(writer, &code) && !code) {
                CloseHandle(writer); writer = NULL;
            } else if (result != WAIT_TIMEOUT) { status = GPU_HELPER_IO; break; }
        }
        DWORD w = WaitForSingleObject(pi.hProcess, 0), avail = 0;
        if (w != WAIT_OBJECT_0 && w != WAIT_TIMEOUT) { status = GPU_HELPER_IO; break; }
        if (w == WAIT_OBJECT_0) {
            DWORD code;
            if (!GetExitCodeProcess(pi.hProcess, &code)) { status = GPU_HELPER_IO; break; }
            o->child_code = (uint32_t)code;
            if (code) { status = code >= 0xc0000000u ? GPU_HELPER_CRASH : GPU_HELPER_BAD_EXIT; break; }
        }
        if (!PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL)) {
            if (GetLastError() != ERROR_BROKEN_PIPE) { status = GPU_HELPER_IO; break; }
            avail = 0;
        }
        if (avail) {
            if (avail > (t ? t->reply_size : GPU_HELPER_MAX_WIRE) - o->len) { status = GPU_HELPER_LIMIT; break; }
            DWORD got = 0;
            if (!ReadFile(rd, o->payload + o->len, avail, &got, NULL) || !got) {
                status = GPU_HELPER_IO; break;
            }
            o->len += got;
        } else if (w == WAIT_OBJECT_0 && !writer) { status = child_finish(o, t); break; }
        else Sleep(1);
    }
done:
    if (pi.hProcess && status != GPU_HELPER_OK)
        TerminateProcess(pi.hProcess, 1); /* handle, never a PID or the shared MCP job */
    if (job) CloseHandle(job); /* kernel terminates job even if caller cannot wait */
    if (writer) { CancelSynchronousIo(writer); CloseHandle(writer); }
    if (input) CloseHandle(input);
    if (send) CloseHandle(send);
    if (pi.hThread) CloseHandle(pi.hThread);
    if (pi.hProcess) CloseHandle(pi.hProcess);
    if (attr_ready) DeleteProcThreadAttributeList(sx.lpAttributeList);
    free(sx.lpAttributeList);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (wr) CloseHandle(wr);
    if (rd) CloseHandle(rd);
    free(image);
    return status;
}
#undef GPU_WIDE
#undef GPU_WIDE_
#undef GPU_JOB_LIST
#elif defined(__linux__) || defined(__APPLE__)
#include <limits.h>
#include <signal.h>
#include <sys/socket.h>
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

static double gpu_clock(void) { return now_sec(); }

/* An uninterruptible driver syscall may take arbitrarily long even after SIGKILL.
   Reserve a reaper before spawning. One active or retiring POSIX helper at a time:
   do not leak zombies, start unlimited reapers, or stall a caller on waitpid(0).
   vkllm uses only specific-child waitpid; never install an outside any-child reaper. */
static pthread_mutex_t gpu_reap_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gpu_reap_cv = PTHREAD_COND_INITIALIZER;
static int gpu_reaper_started, gpu_slot_busy;
static pid_t gpu_retired;
static void *gpu_reaper(void *unused) {
    (void)unused;
    pthread_mutex_lock(&gpu_reap_mu);
    for (;;) {
        while (!gpu_retired) pthread_cond_wait(&gpu_reap_cv, &gpu_reap_mu);
        pid_t child = gpu_retired;
        pthread_mutex_unlock(&gpu_reap_mu);
        while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {}
        pthread_mutex_lock(&gpu_reap_mu);
        gpu_retired = 0; gpu_slot_busy = 0;
    }
    return NULL;
}
static GpuHelperStatus gpu_take_slot(void) {
    GpuHelperStatus s = GPU_HELPER_OK;
    pthread_mutex_lock(&gpu_reap_mu);
    if (gpu_slot_busy) s = GPU_HELPER_BUSY;
    else if (!gpu_reaper_started) {
        pthread_attr_t a;
        if (pthread_attr_init(&a)) s = GPU_HELPER_LAUNCH;
        else {
            pthread_t t;
            if (pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED) ||
                pthread_create(&t, &a, gpu_reaper, NULL)) s = GPU_HELPER_LAUNCH;
            else gpu_reaper_started = 1;
            pthread_attr_destroy(&a);
        }
    }
    if (s == GPU_HELPER_OK) gpu_slot_busy = 1;
    pthread_mutex_unlock(&gpu_reap_mu);
    return s;
}
static void gpu_release_slot(pid_t pid) {
    if (pid > 0) {
        /* An unreaped direct child pins its PID. ECHILD means no ownership:
           never signal it. Under default SIGCHLD and vkllm's targeted waits
           no other thread reaps this helper between the check and kill. */
        pid_t r = waitpid(pid, NULL, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) pid = 0;
        else (void)kill(pid, SIGKILL);
    }
    pthread_mutex_lock(&gpu_reap_mu);
    if (pid > 0) { gpu_retired = pid; pthread_cond_signal(&gpu_reap_cv); }
    else gpu_slot_busy = 0;
    pthread_mutex_unlock(&gpu_reap_mu);
}
static GpuHelperStatus child_transport(GpuHelperMode mode, int device, double end,
                                       GpuHelperReply *o, const TuneInput *t) {
    struct sigaction sa;
    if (sigaction(SIGCHLD, NULL, &sa) != 0 || sa.sa_handler != SIG_DFL ||
        (sa.sa_flags & SA_NOCLDWAIT)) return GPU_HELPER_UNAVAILABLE;
    GpuHelperStatus status = gpu_take_slot();
    if (status != GPU_HELPER_OK) return status;
    status = GPU_HELPER_LAUNCH;
    int pipefd[2] = {-1, -1}, nul = -1, eof = 0;
    int input[2] = {-1, -1}, send_flags = 0;
    size_t sent = 0;
    char *owned_image = NULL, index[32];
    const char *image;
    pid_t pid = 0;
#ifdef __linux__
    /* /proc/self/exe still identifies the same executable in the fork child,
       including a running executable which has been renamed/unlinked. */
    image = "/proc/self/exe";
    pid_t parent = getpid();
    if (pipe2(pipefd, O_CLOEXEC)) goto done;
#else
    owned_image = platform_executable_path();
    if (!owned_image || owned_image[0] != '/') goto done;
    image = owned_image;
    if (pipe(pipefd)) goto done;
#endif
    pipefd[0] = platform_private_fd(pipefd[0]); pipefd[1] = platform_private_fd(pipefd[1]);
    nul = platform_private_fd(open("/dev/null", O_RDWR | O_CLOEXEC));
    if (nul < 0 || pipefd[0] < 0 || pipefd[1] < 0) goto done;
    int fl = fcntl(pipefd[0], F_GETFL);
    if (fl < 0 || fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK) < 0) goto done;
    if (t) {
        /* No process-wide SIGPIPE changes if a trial dies before reading. */
#ifdef __linux__
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input)) goto done;
        send_flags = MSG_NOSIGNAL;
#else
        int one = 1;
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, input) ||
            setsockopt(input[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one)) goto done;
#endif
        input[0] = platform_private_fd(input[0]);
        input[1] = platform_private_fd(input[1]);
        if (input[0] < 0 || input[1] < 0) goto done;
        fl = fcntl(input[0], F_GETFL);
        if (fl < 0 || fcntl(input[0], F_SETFL, fl | O_NONBLOCK) < 0) goto done;
    }
    long maxfd = sysconf(_SC_OPEN_MAX);
    if (maxfd < 3 || maxfd > INT_MAX) goto done;
    snprintf(index, sizeof index, "%d", device);
    char *const argv[] = {(char *)"vkllm", (char *)GPU_HELPER_ARG,
                          mode == GPU_HELPER_LIST ? (char *)"list" : (char *)"probe", index, NULL};
    char *const trial_argv[] = {(char *)"vkllm", (char *)TUNE_HELPER_ARG, NULL};
    if (t && ctrlc_pressed()) goto done;
    if (gpu_clock() >= end) { status = GPU_HELPER_TIMEOUT; goto done; }
    pid = fork();
    if (pid < 0) goto done;
    if (!pid) {
#ifdef __linux__
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) < 0 || getppid() != parent) _exit(127);
#endif
        if (dup2(t ? input[1] : nul, 0) < 0 || dup2(pipefd[1], 1) < 0 || dup2(nul, 2) < 0) _exit(127);
#if defined(__linux__) && defined(SYS_close_range)
        if (syscall(SYS_close_range, 3u, ~0u, 0u) != 0)
#endif
            for (int fd = 3; fd < maxfd; ++fd) close(fd);
        execv(image, t ? trial_argv : argv);
        _exit(127); /* reserved pre-exec failure; fixed helper never uses it */
    }
    close(pipefd[1]); pipefd[1] = -1;
    if (t) { close(input[1]); input[1] = -1; }
    close(nul); nul = -1;
    for (;;) {
        double left = (end - gpu_clock()) * 1000.0;
        if (t && ctrlc_pressed()) { status = GPU_HELPER_IO; break; }
        if (left <= 0) { status = GPU_HELPER_TIMEOUT; break; }
        if (pid > 0) {
            int st;
            pid_t r = waitpid(pid, &st, WNOHANG);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == ECHILD) pid = 0;
                status = GPU_HELPER_IO; break;
            }
            if (r == pid) {
                pid = 0;
                if (WIFSIGNALED(st)) {
                    o->child_code = (uint32_t)WTERMSIG(st); status = GPU_HELPER_CRASH; break;
                }
                if (!WIFEXITED(st)) { status = GPU_HELPER_IO; break; }
                o->child_code = (uint32_t)WEXITSTATUS(st);
                if (o->child_code) {
                    status = o->child_code == 127 ? GPU_HELPER_LAUNCH : GPU_HELPER_BAD_EXIT; break;
                }
            }
        }
        if (input[0] >= 0) {
            ssize_t n = send(input[0], (const char *)t->request + sent, t->request_size - sent, send_flags);
            if (n > 0) {
                sent += (size_t)n;
                if (sent == t->request_size) { close(input[0]); input[0] = -1; }
            } else if (!n || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
                status = GPU_HELPER_IO; break;
            }
        }
        if (!eof) {
            size_t room = (t ? t->reply_size : GPU_HELPER_MAX_WIRE) - o->len;
            char extra;
            ssize_t nr = read(pipefd[0], room ? o->payload + o->len : &extra, room ? room : 1);
            if (nr > 0) {
                if (!room) { status = GPU_HELPER_LIMIT; break; }
                o->len += (size_t)nr; continue;
            }
            if (nr == 0) eof = 1;
            else if (errno == EINTR) continue;
            else if (errno != EAGAIN && errno != EWOULDBLOCK) { status = GPU_HELPER_IO; break; }
        }
        if (!pid) {
            status = t && (!eof || input[0] >= 0) ? GPU_HELPER_IO : child_finish(o, t);
            break;
        }
        /* Empty pipe is not completion, and EOF is not a successful exit. */
        struct pollfd f[] = {{eof ? -1 : pipefd[0], POLLIN, 0}, {input[0], POLLOUT, 0}};
        int ms = left >= 5.0 ? 5 : (int)left;
        if (poll(f, t ? 2 : 1, ms) < 0 && errno != EINTR) { status = GPU_HELPER_IO; break; }
    }
done:
    if (nul >= 0) close(nul);
    if (pipefd[0] >= 0) close(pipefd[0]);
    if (pipefd[1] >= 0) close(pipefd[1]);
    if (input[0] >= 0) close(input[0]);
    if (input[1] >= 0) close(input[1]);
    free(owned_image);
    gpu_release_slot(pid);
    return status;
}
#endif

GpuHelperStatus gpu_helper_run(GpuHelperMode mode, int device, int timeout_ms, GpuHelperReply *out) {
    if (!out) return GPU_HELPER_ARGUMENT;
    out->payload[0] = 0; out->len = 0; out->child_code = 0;
    if (timeout_ms <= 0 || device < -1 || (mode != GPU_HELPER_LIST && mode != GPU_HELPER_PROBE) ||
        (mode == GPU_HELPER_LIST && device != -1)) return GPU_HELPER_ARGUMENT;
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    double end = gpu_clock() + timeout_ms * 0.001;
    GpuHelperStatus result = child_transport(mode, device, end, out, NULL);
    if (result == GPU_HELPER_OK && gpu_clock() >= end) result = GPU_HELPER_TIMEOUT;
    if (result != GPU_HELPER_OK) { out->payload[0] = 0; out->len = 0; }
    return result;
#else
    return GPU_HELPER_UNAVAILABLE;
#endif
}

int tune_child_run(const void *request, size_t request_size,
                   void *reply, size_t reply_size, int timeout_ms) {
    if (!request || !request_size || request_size > TUNE_REQUEST_MAX ||
        !reply || !reply_size || reply_size > TUNE_REPLY_MAX) return TUNE_CHILD_ERROR;
    if (ctrlc_pressed()) return TUNE_CHILD_CANCELLED;
    if (timeout_ms <= 0) return TUNE_CHILD_TIMEOUT;
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    double end = gpu_clock() + timeout_ms * 0.001;
    TuneInput t = {request, request_size, reply_size};
    GpuHelperReply frame;
    frame.len = 0;
    GpuHelperStatus status = child_transport(GPU_HELPER_LIST, -1, end, &frame, &t);
    if (ctrlc_pressed()) return TUNE_CHILD_CANCELLED;
    if (status == GPU_HELPER_TIMEOUT || gpu_clock() >= end) return TUNE_CHILD_TIMEOUT;
    if (status != GPU_HELPER_OK || frame.len != reply_size) return TUNE_CHILD_ERROR;
    memcpy(reply, frame.payload, reply_size);
    return 0;
#else
    return TUNE_CHILD_ERROR;
#endif
}

/* One request per child. Keep a private reply stream before generation can
   write to stdout. Refuse a console, file or ordinary redirected CLI input. */
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
static HANDLE trial_output;
#else
static int trial_output = -1;
#endif

int tune_child_read(void *request, size_t size) {
    if (!request || !size || size > TUNE_REQUEST_MAX) return -1;
#ifdef _WIN32
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE self = GetCurrentProcess(), reply;
    if (trial_output || GetFileType(in) != FILE_TYPE_PIPE || GetFileType(out) != FILE_TYPE_PIPE ||
        !DuplicateHandle(self, out, self, &reply, 0, FALSE, DUPLICATE_SAME_ACCESS)) return -1;
    if (!freopen("NUL", "wb", stdout) || !freopen("NUL", "wb", stderr) ||
        !SetStdHandle(STD_OUTPUT_HANDLE, (HANDLE)_get_osfhandle(_fileno(stdout))) ||
        !SetStdHandle(STD_ERROR_HANDLE, (HANDLE)_get_osfhandle(_fileno(stderr))) ||
        _setmode(_fileno(stdin), _O_BINARY) < 0) goto failed;
#else
    struct stat input, output;
    if (trial_output >= 0 || fstat(0, &input) || !S_ISSOCK(input.st_mode) ||
        fstat(1, &output) || !S_ISFIFO(output.st_mode)) return -1;
    int reply = fcntl(1, F_DUPFD_CLOEXEC, 3);
    if (reply < 0) return -1;
    if (!freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) goto failed;
#endif
    if (fread(request, 1, size, stdin) != size || fgetc(stdin) != EOF || ferror(stdin)) goto failed;
    trial_output = reply;
    return 0;
failed:
#ifdef _WIN32
    CloseHandle(reply);
#else
    close(reply);
#endif
    return -1;
}

int tune_child_reply(const void *reply, size_t size) {
    if (!reply || !size || size > TUNE_REPLY_MAX) return -1;
#ifdef _WIN32
    if (!trial_output) return -1;
    DWORD sent = 0;
    int ok = WriteFile(trial_output, reply, (DWORD)size, &sent, NULL) && sent == size;
    CloseHandle(trial_output);
    trial_output = NULL;
    return ok ? 0 : -1;
#else
    if (trial_output < 0) return -1;
    size_t sent = 0;
    while (sent < size) {
        ssize_t n = write(trial_output, (const char *)reply + sent, size - sent);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += (size_t)n;
    }
    close(trial_output);
    trial_output = -1;
    return sent == size ? 0 : -1;
#endif
}

/* Narrow ownership boundary: only the dedicated per-user directory and lock.
   Refuse a symlink/reparse-point or group/world-accessible POSIX cache root. */
#ifndef _WIN32
#include <sys/file.h>
#endif
int history_dir(char *out, size_t cap, int create) {
    if (!out || cap < 32) return -1;
#ifdef _WIN32
    wchar_t base[4096]; DWORD n=GetEnvironmentVariableW(L"LOCALAPPDATA",base,4096);
    if (!n || n>=4096 || !((n>=3 && base[1]==L':' && (base[2]==L'\\' || base[2]==L'/')) ||
                             (n>=3 && base[0]==L'\\' && base[1]==L'\\'))) return -1;
    if(n+20>=4096) return -1;
    wcscat(base,L"\\vkllm-auto");
    if (create && !CreateDirectoryW(base,NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return -1;
    DWORD attrs=GetFileAttributesW(base);
    if (attrs==INVALID_FILE_ATTRIBUTES) {
        DWORD e=GetLastError(); return e==ERROR_FILE_NOT_FOUND || e==ERROR_PATH_NOT_FOUND ? 1 : -1;
    }
    if (!(attrs&FILE_ATTRIBUTE_DIRECTORY) || (attrs&FILE_ATTRIBUTE_REPARSE_POINT)) return -1;
    return WideCharToMultiByte(CP_UTF8,0,base,-1,out,(int)cap,NULL,NULL)>0 ? 0 : -1;
#else
    const char *base=getenv("XDG_CACHE_HOME"); const char *leaf="/vkllm-auto";
    if(!base || base[0]!='/') {base=getenv("HOME");leaf="/.vkllm-auto";}
    if(!base || base[0]!='/') return -1;
    int n=snprintf(out,cap,"%s%s",base,leaf); if(n<0 || (size_t)n>=cap) return -1;
    if(create && mkdir(out,0700) && errno!=EEXIST) return -1;
    struct stat st; if(lstat(out,&st)) return errno==ENOENT?1:-1;
    return S_ISDIR(st.st_mode) && st.st_uid==geteuid() && !(st.st_mode&0077) ? 0:-1;
#endif
}
int history_lock(const char *dir, HistoryLock *l) {
    char path[4352]; int n=snprintf(path,sizeof path,"%s/history.lock",dir);
    if(n<0 || (size_t)n>=sizeof path) return -1;
#ifdef _WIN32
    wchar_t *w=widen(path); if(!w) return -1;
    HANDLE h=CreateFileW(w,GENERIC_READ|GENERIC_WRITE,0,NULL,OPEN_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OPEN_REPARSE_POINT,NULL);
    free(w); if(h==INVALID_HANDLE_VALUE) return -1;
    BY_HANDLE_FILE_INFORMATION fi;
    if(!GetFileInformationByHandle(h,&fi) || (fi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT))) {CloseHandle(h);return -1;}
    l->handle=h; return 0;
#else
    int fd=open(path,O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600);
    if(fd<0) return -1;
    struct stat st;
    if(fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_uid!=geteuid() || flock(fd,LOCK_EX|LOCK_NB)) {close(fd);return -1;}
    l->fd=fd; return 0;
#endif
}
void history_unlock(HistoryLock *l) {
#ifdef _WIN32
    CloseHandle((HANDLE)l->handle);
#else
    close(l->fd);
#endif
}
int history_unlink(const char *path) {
#ifdef _WIN32
    wchar_t *w=widen(path); if(!w) return -1;
    int ok=DeleteFileW(w) || GetLastError()==ERROR_FILE_NOT_FOUND;free(w);return ok?0:-1;
#else
    return !unlink(path) || errno==ENOENT ? 0:-1;
#endif
}
int history_power(void) {
#ifdef _WIN32
    SYSTEM_POWER_STATUS s;
    if(GetSystemPowerStatus(&s)) return s.ACLineStatus==1?1:s.ACLineStatus==0?2:0;
#endif
    return 0;
}

uint64_t history_build_stamp(void) {
#ifdef _WIN32
    wchar_t path[4096];DWORD n=GetModuleFileNameW(NULL,path,4096); WIN32_FILE_ATTRIBUTE_DATA f;
    if(!n||n>=4096||!GetFileAttributesExW(path,GetFileExInfoStandard,&f))return 0;
    return (((uint64_t)f.ftLastWriteTime.dwHighDateTime<<32)|f.ftLastWriteTime.dwLowDateTime)^
           (((uint64_t)f.nFileSizeHigh<<32)|f.nFileSizeLow);
#else
    struct stat s;
#ifdef __linux__
    if(stat("/proc/self/exe",&s))return 0;
    return (uint64_t)s.st_size ^ ((uint64_t)s.st_mtim.tv_sec<<32) ^ (uint64_t)s.st_mtim.tv_nsec;
#elif defined(__APPLE__)
    char *path = platform_executable_path();
    if (!path) return 0;
    int rc = stat(path, &s);
    free(path);
    if (rc) return 0;
    return (uint64_t)s.st_size ^ ((uint64_t)s.st_mtimespec.tv_sec<<32) ^ (uint64_t)s.st_mtimespec.tv_nsec;
#else
    return 0;
#endif
#endif
}

void *calibration_alloc64(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n,64);
#else
    void *p=NULL;return posix_memalign(&p,64,n)?NULL:p;
#endif
}

int history_read_bytes(const char *path,char *buf,size_t cap,size_t *len) {
    *len=0;
#ifdef _WIN32
    wchar_t *w=widen(path);if(!w)return -1;
    HANDLE h=CreateFileW(w,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,NULL,OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT|FILE_ATTRIBUTE_NORMAL,NULL);
    DWORD e=h==INVALID_HANDLE_VALUE?GetLastError():0;free(w);
    if(h==INVALID_HANDLE_VALUE)return e==ERROR_FILE_NOT_FOUND||e==ERROR_PATH_NOT_FOUND?1:-1;
    BY_HANDLE_FILE_INFORMATION fi;int rc=-2;
    if(GetFileType(h)==FILE_TYPE_DISK && GetFileInformationByHandle(h,&fi) &&
       !(fi.dwFileAttributes&(FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_DIRECTORY)) &&
       !fi.nFileSizeHigh && fi.nFileSizeLow && fi.nFileSizeLow<cap) {
        DWORD n=0;rc=ReadFile(h,buf,(DWORD)cap,&n,NULL) && n==fi.nFileSizeLow?0:-1;*len=n;
    }
    CloseHandle(h);return rc;
#else
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);if(fd<0)return errno==ENOENT?1:-1;
    struct stat st;int rc=-2;
    if(!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_uid==geteuid()&&st.st_size>0&&(uint64_t)st.st_size<cap) {
        size_t n=0;while(n<cap){ssize_t k=read(fd,buf+n,cap-n);
            if(k<0&&errno==EINTR)continue;
            if(k<=0){rc=!k&&n==(size_t)st.st_size?0:-1;break;}n+=(size_t)k;}
        *len=n;
    }
    close(fd);return rc;
#endif
}

/* Private scratch streams must never expose their name to callers. */
FILE *private_temp_stream(void) {
#ifdef _WIN32
    static volatile LONG sequence;
    wchar_t dir[32768], path[32768];
    DWORD n = GetTempPathW((DWORD)(sizeof dir / sizeof dir[0]), dir);
    if (!n || n >= sizeof dir / sizeof dir[0]) return NULL;
    for (int attempt = 0; attempt < 128; ++attempt) {
        LARGE_INTEGER qpc;
        unsigned long long nonce;
        HANDLE h;
        int fd;
        FILE *f;
        QueryPerformanceCounter(&qpc);
        nonce = ((unsigned long long)(unsigned long)GetCurrentProcessId() << 32) ^
                (unsigned long long)qpc.QuadPart ^
                ((unsigned long long)(unsigned long)InterlockedIncrement(&sequence) *
                 0x9e3779b97f4a7c15ULL);
        int len = _snwprintf(path, sizeof path / sizeof path[0],
                             L"%lsvkllm-%08lx-%016llx.tmp", dir,
                             (unsigned long)GetCurrentProcessId(), nonce);
        if (len < 0 || (size_t)len >= sizeof path / sizeof path[0]) return NULL;
        h = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0,
                        NULL, CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                        NULL);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS || GetLastError() == ERROR_ALREADY_EXISTS)
                continue;
            return NULL;
        }
        fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_RDWR | _O_NOINHERIT);
        if (fd < 0) { CloseHandle(h); return NULL; }
        f = _fdopen(fd, "w+b");
        if (!f) { _close(fd); return NULL; }
        return f;
    }
    return NULL;
#else
    char path[] = "/tmp/vkllm-private-XXXXXX";
    int fd = mkstemp(path);
    FILE *f;
    if (fd < 0) return NULL;
    if (unlink(path) != 0) { close(fd); return NULL; }
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) { close(fd); return NULL; }
    f = fdopen(fd, "w+b");
    if (!f) { close(fd); return NULL; }
    return f;
#endif
}
