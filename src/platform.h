/* The few operating-system services the engine needs: memory-mapped files,
   unbuffered (direct) file reads, a thread pool, a clock and console I/O.
   Windows is the main target; Linux is supported so the same code can be tested there. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

typedef struct {
    const uint8_t *base;
    uint64_t size;
    void *file_handle, *map_handle; /* Windows */
    int fd;                         /* POSIX */
} MappedFile;
int  map_file(const char *path_utf8, MappedFile *mf);
void unmap_file(MappedFile *mf);
/* Ask the OS to start loading a range into RAM in the background. */
void prefetch_range(const void *p, size_t n);
/* Single submitter. Mapped pages stay valid until mapped_hints_close returns.
   Busy submissions are dropped. Accepted spans are requests, never cache hits. */
enum { MAPPED_HINT_MAX = 16 };
typedef struct MappedHints MappedHints;
typedef struct { const void *data; size_t bytes; } MappedSpan;
MappedHints *mapped_hints_open(size_t *owned);
int mapped_hints_try(MappedHints *h, const MappedSpan *spans, int count);
void mapped_hints_close(MappedHints *h);

/* A file handle that reads straight from the SSD, bypassing the OS file cache
   when possible (FILE_FLAG_NO_BUFFERING / O_DIRECT). */
typedef struct { void *h; int fd; int direct; } RawFile;
int  raw_open(RawFile *f, const char *path_utf8, int want_direct);
/* Reads len bytes at off into buf. For direct files off, len and buf must be 4096-aligned. */
int  raw_read(RawFile *f, void *buf, uint64_t off, uint32_t len);
void raw_close(RawFile *f);
/* Same file object and size as the immutable mapping; unknown is not a match. */
int raw_matches_map(const RawFile *f, const MappedFile *mf);

/* A temporary spill file for paged key/value caches (kv_ssd, Task 4.6.1): writes and reads carry an
   explicit offset (Windows OVERLAPPED WriteFile/ReadFile; POSIX pwrite/pread). The file is created
   empty and is removed when it is closed. */
typedef struct { void *h; int fd; int nocache; } KVFile;
int  kv_file_open(KVFile *f, const char *path_utf8);
int  kv_file_write(KVFile *f, const void *buf, uint64_t off, size_t len);
int  kv_file_read(KVFile *f, void *buf, uint64_t off, size_t len);
void kv_file_reset(KVFile *f);   /* empty the file again (conversation reset) */
void kv_file_close(KVFile *f);   /* close and remove the temporary file */

void *aligned_alloc64(size_t n);   /* 64-byte aligned, zeroed */
void *aligned_alloc4k(size_t n);   /* 4096-byte aligned */
void  aligned_free(void *p);

/* Task 4.7.4: allocation that prefers 2 MB large/huge pages for the biggest buffers (the repack
   and head2 tables), so they cost a few hundred TLB entries instead of hundreds of thousands.
   Zeroed and at least 64-byte aligned on every path. Falls back silently to aligned_alloc64
   for small blocks or when the OS refuses (Windows MEM_LARGE_PAGES needs SeLockMemoryPrivilege;
   Linux THP is best effort), so it either succeeds or exits like aligned_alloc64. free_huge must
   pair with alloc_huge (accepts NULL; n is the size passed to alloc_huge). */
void *alloc_huge(size_t n);
void *alloc_huge_try(size_t n);    /* unzeroed fallback, returns NULL on OOM instead of exit(1) */
void  free_huge(void *p, size_t n);

double now_sec(void);
int    cpu_count(void);            /* physical cores if known, else logical */
int    cpu_pcore_count(void);      /* performance-core count on hybrid CPUs, else 0 */
int    cpu_has_avx2_fma_f16c(void);   /* x86-64 */
int    cpu_x86_vnni(void);             /* x86-64: 1 = AVX-VNNI, 2 = AVX512-VNNI (256-bit usable), 0 = none */
int    cpu_x86_vnni_512(void);
int    cpu_has_arm_dotprod(void);      /* ARM64: the int8 dot-product instructions (ARMv8.2) */
/* what --auto looks at */
uint64_t sys_ram_total(void);          /* physical RAM in bytes (0 = unknown) */
uint64_t sys_ram_avail(void);          /* RAM programs can use right now (0 = unknown) */
/* Opt-in, read-only point observations in bytes for the host and this process.
   Each bit in valid independently distinguishes a measured zero from unknown;
   the fields are not an atomic snapshot, allocation guarantees or cgroup limits.
   Resident includes resident shared/mapped pages: never add mapping sizes to it.
   Private commit is not residency. Do not substitute host_free for host_available. */
enum {
    SYS_MEM_HOST_TOTAL     = 1u << 0,
    SYS_MEM_HOST_AVAILABLE = 1u << 1,
    SYS_MEM_RSS_CURRENT    = 1u << 2,
    SYS_MEM_RSS_PEAK       = 1u << 3,
    SYS_MEM_PRIVATE_COMMIT = 1u << 4,
    SYS_MEM_HOST_FREE      = 1u << 5, /* macOS free-page bytes, not reclaimable RAM */
    SYS_MEM_COMMIT_ROOM    = 1u << 6  /* additional process commit, not free physical memory */
};
typedef struct {
    unsigned valid;
    uint64_t host_total_bytes, host_available_bytes, host_free_bytes;
    uint64_t rss_current_bytes, rss_peak_bytes, private_commit_bytes;
    uint64_t commit_room_bytes;
} SysMemorySnapshot;
/* Windows: GlobalMemoryStatusEx + kernel32 process counters (working sets,
   PrivateUsage). Linux: one scan each of /proc/meminfo (MemAvailable estimate)
   and /proc/self/status (approximate VmRSS/VmHWM); private commit is unknown.
   macOS: Mach free (excluding speculative), available estimate (free including
   speculative + inactive capped by external pages), task RSS. Commit unknown.
   No polling, GPU calls or allocation changes; call off the per-token path. */
void sys_memory_snapshot(SysMemorySnapshot *out); /* overwrites out; NULL is a no-op */
/* Enable once at startup, before any mappings or worker threads. */
void sys_memory_report_enable(void);
int sys_memory_reporting(void);
void sys_memory_report(const char *route, const char *boundary);
/* Owner-local classifier; zero-initialize, then sample only at safe boundaries
   on the initiating thread. The last raw observation remains separate. */
enum { SYS_PRESSURE_UNKNOWN, SYS_PRESSURE_NORMAL, SYS_PRESSURE_LOW };
typedef struct {
    SysMemorySnapshot observation;
    double sampled_s;
    uint64_t low_bytes, recover_bytes;
    unsigned sampled, low_count, high_count;
    int state;
} SysMemoryPressure;
int sys_memory_pressure_sample(SysMemoryPressure *state, double now);
int    cpu_threads(void);              /* logical processors */
/* Opt-in host observations, independent of pool sizing or affinity. Zero means
   unknown. Count distinct OS core classes and report the largest single data
   or unified cache at each level, never a sum of shared caches. */
typedef struct {
    int physical, logical, classes;
    uint64_t l2_bytes, l3_bytes;
    int power; /* 1 AC, 2 battery */
} TuneTopology;
void tune_topology(TuneTopology *out);
void   cpu_brand(char *buf, int cap);  /* "13th Gen Intel(R) Core(TM) i9-14900KF"; empty if unknown */
const char *cpu_isa_name(void);        /* "AVX2 + AVX-VNNI", "NEON + dot product", ... */
int    fseek64(FILE *f, long long off, int whence);   /* fseek with a 64-bit offset (long is 32 bits on Windows) */
uint64_t file_size_utf8(const char *path);   /* bytes; 0 if the file does not exist */
int    make_dirs(const char *path_utf8);     /* mkdir -p; 0 on success */

typedef void (*task_fn)(void *ctx, int task, int thread);
void pool_init(int nthreads);
int  pool_size(void);
/* Prepare before pool_init. Only the serialized owner publishes a pilot spin
   value between drained jobs; calibration and manual spin/wait pins win. */
void pool_idle_spin_prepare(int enabled);
int  pool_idle_spin_available(void);
int  pool_idle_spin_set(int reduced);
/* Nestable active-pass spin window: while > 0, idle workers spin longer between
   dispatches so hybrid GPU+CPU passes avoid kernel sleep/wake overhead, then
   immediately revert to the short idle spin (0% idle CPU) on pool_active_end(). */
void pool_active_begin(void);
void pool_active_end(void);
/* Interactive server mode: keep normal OS thread priority and short worker spin
   so desktop browsers and Web Studio stay responsive while generating. */
void pool_set_server_interactive(int enabled);
/* Runs fn(ctx, i, thread) for i in [0, ntasks) on all threads and waits. */
void pool_run(task_fn fn, void *ctx, int ntasks);

void console_init(void);
/* Ctrl+C: while an answer is being written it only stops the answer; otherwise it quits. */
void ctrlc_set_writing(int writing);
int  ctrlc_pressed(void);           /* was Ctrl+C pressed since ctrlc_set_writing(1)? */
/* Reads one line of user input as UTF-8 (without the newline). Returns -1 on EOF. */
int  read_line_utf8(char *buf, int cap);
/* Writes UTF-8 bytes to the console (handles characters split across tokens). */
void out_write(const char *s, size_t n);
void out_flush(void);
/* Converts the program arguments to UTF-8 (needed on Windows). */
char **utf8_argv(int argc, char **argv);
#include <stdio.h>
/* fopen with a UTF-8 path (Windows needs the wide-character version). */
FILE *fopen_utf8(const char *path, const char *mode);
#ifdef __APPLE__
/* Canonical path of the running Mach-O image. Caller frees it. NULL on failure. */
char *platform_executable_path(void);
#endif
/* Folder that contains the running program, with a trailing separator. */
void  exe_dir(char *buf, int cap);

#ifndef _WIN32
/* Consumes fd. Returns an owned close-on-exec descriptor above stderr or -1. */
int platform_private_fd(int fd);
#endif

/* Child processes (tool programs). argv[0] is looked up on PATH. The child's input and output
   are pipes; its error output goes to the output pipe (merge_err), to the file err_path
   (appended) or nowhere. env: extra "NAME=value" strings (NULL-terminated list, may be NULL).
   On Windows a .bat/.cmd file is run through cmd.exe only when allow_script is set (its
   arguments are not safe from cmd.exe's own parsing, so never for arguments the model chose).
   Children are stopped when the program exits. */
typedef struct Proc Proc;
Proc *proc_start(const char *const *argv, const char *const *env, const char *cwd, int merge_err,
                 const char *err_path, int allow_script, char *err, int errcap);
int   proc_write(Proc *p, const char *buf, size_t n);         /* 0 on success */
void  proc_close_input(Proc *p);
/* Reads what is available, waiting up to timeout_ms for the first byte.
   Returns the number of bytes, 0 on time-out, -1 when the output is closed. */
int   proc_read(Proc *p, char *buf, int cap, int timeout_ms);
/* Waits up to timeout_ms for the child to exit; returns 1 and sets *code if it did. */
int   proc_wait(Proc *p, int timeout_ms, int *code);
void  proc_kill(Proc *p);
void  proc_free(Proc *p);   /* kills the child if it still runs */
void  sleep_ms(int ms);

/* Internal GPU discovery transport, separate from MCP. Integration must dispatch
   argv[1] == GPU_HELPER_ARG before config, discovery or ordinary CLI handling.
   argv[2] is "list" or "probe"; argv[3] is an ASCII decimal device index.
   LIST requires -1; PROBE accepts -1 (default) or a nonnegative device index.
   Child: stdout = exactly GPU_HELPER_FRAME + nonempty single-line payload + LF
   (CRLF also accepted), then exit 0. Encode control characters in the payload.
   A valid GPU failure is data in that payload, not a transport crash. Stdin and
   stderr are discarded; put only machine-readable results on stdout. */
#define GPU_HELPER_ARG   "--internal-vkllm-gpu-v1"
#define GPU_HELPER_FRAME "VKLLM_GPU/1 "
#define GPU_HELPER_MAX_WIRE 16384u /* bytes including prefix and line ending */
typedef enum { GPU_HELPER_LIST, GPU_HELPER_PROBE } GpuHelperMode;
typedef enum {
    GPU_HELPER_OK, GPU_HELPER_ARGUMENT, GPU_HELPER_UNAVAILABLE, GPU_HELPER_BUSY,
    GPU_HELPER_LAUNCH, GPU_HELPER_IO, GPU_HELPER_TIMEOUT, GPU_HELPER_CRASH,
    GPU_HELPER_BAD_EXIT, GPU_HELPER_LIMIT, GPU_HELPER_PROTOCOL
} GpuHelperStatus;
typedef struct {
    char payload[GPU_HELPER_MAX_WIRE + 1];
    size_t len; /* payload bytes, excluding NUL; zero on every failure */
    uint32_t child_code; /* exit code, POSIX signal or Windows exception; meaningful on
                            OK/BAD_EXIT/CRASH (Windows fatal NTSTATUS is classified as crash) */
} GpuHelperReply;
/* Synchronous. Positive timeout_ms covers setup, stdout and exit against one
   monotonic deadline. OS launch/handle syscalls and OS scheduling cannot be
   preempted. No unbounded child wait on the caller. Structural framing only:
   the caller must check schema, device identity, probe result and finite speed.
   Windows requires creation-time job assignment (Win10+) and keeps the helper
   hidden. Linux requires /proc/self/exe. Linux/macOS need default SIGCHLD and
   exclusive waitpid ownership; POSIX serializes helpers and reserves exit 127
   for pre-exec failure. Linux also requests parent-death SIGKILL; macOS
   cannot guarantee cleanup after abrupt parent death. The fixed helper must
   not launch descendants. Unsupported platforms/errors never authorize GPU use. */
GpuHelperStatus gpu_helper_run(GpuHelperMode mode, int device, int timeout_ms,
                               GpuHelperReply *out);

/* Same-image trial only. Dispatch the exact two-argument invocation before
   config/console setup. Binary, fixed-size, same-build structs only. The child
   reads once (also silencing all ordinary output), writes once and exits.
   The parent owns ctrlc_set_writing around the whole search. Same deadline,
   OS launch and cleanup constraints as gpu_helper_run, plus cancellation. */
#define TUNE_HELPER_ARG "--internal-vkllm-tune-v1"
#define TUNE_REQUEST_MAX (256u * 1024u)
#define TUNE_REPLY_MAX 4096u
enum { TUNE_CHILD_ERROR = -1, TUNE_CHILD_TIMEOUT = -2, TUNE_CHILD_CANCELLED = -3 };
int tune_child_run(const void *request, size_t request_size,
                   void *reply, size_t reply_size, int timeout_ms);
int tune_child_read(void *request, size_t size);
int tune_child_reply(const void *reply, size_t size);

/* Atomic same-directory production replacement; on error existing bytes stay intact.
   Multi-writer merging/locking is the caller's responsibility. */
int atomic_write_utf8(const char *path, const void *bytes, size_t len);
/* Callback borrows a binary stream and returns zero on success. */
int atomic_stream_utf8(const char *path, int (*writer)(FILE *,void *), void *ctx);
/* Same checked publish, but fail if any destination already exists. */
int atomic_create_utf8(const char *path, const void *bytes, size_t len);

/* Calibration-only, process-start APIs. Start the ordinary pool OR this pool,
   exactly once. Width changes are only between completed jobs in calibration. */
int calibration_pool_init(int limit);
void calibration_pool_width(int width);
/* User-local vkllm history directory. An absent read-only lookup creates nothing.
   Writers serialize with the same fixed, nonblocking, OS-released lock file. */
int history_dir(char *out, size_t cap, int create); /* 0 ready, 1 absent, -1 error */
typedef struct { void *handle; int fd; } HistoryLock;
int history_lock(const char *dir, HistoryLock *lock);
void history_unlock(HistoryLock *lock);
int history_unlink(const char *path); /* ENOENT is success */
int history_power(void); /* 0 unknown, 1 AC, 2 battery */

uint64_t history_build_stamp(void); /* engine image identity; zero if unavailable */

void *calibration_alloc64(size_t n); /* NULL on OOM; release with aligned_free */

/* Read regular, bounded local history only; 0 OK, 1 absent, -1 unavailable, -2 invalid. */
int history_read_bytes(const char *path,char *buf,size_t cap,size_t *len);

/* Create an anonymous, seekable binary temporary stream, or return NULL. */
FILE *private_temp_stream(void);
