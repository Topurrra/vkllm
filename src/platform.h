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

/* A file handle that reads straight from the SSD, bypassing the OS file cache
   when possible (FILE_FLAG_NO_BUFFERING / O_DIRECT). */
typedef struct { void *h; int fd; int direct; } RawFile;
int  raw_open(RawFile *f, const char *path_utf8, int want_direct);
/* Reads len bytes at off into buf. For direct files off, len and buf must be 4096-aligned. */
int  raw_read(RawFile *f, void *buf, uint64_t off, uint32_t len);
void raw_close(RawFile *f);

/* A temporary spill file for paged key/value caches (kv_ssd, Task 4.6.1): writes and reads carry an
   explicit offset (Windows OVERLAPPED WriteFile/ReadFile; POSIX pwrite/pread). The file is created
   empty and is removed when it is closed. */
typedef struct { void *h; int fd; } KVFile;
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
void  free_huge(void *p, size_t n);

double now_sec(void);
int    cpu_count(void);            /* physical cores if known, else logical */
int    cpu_has_avx2_fma_f16c(void);   /* x86-64 */
int    cpu_x86_vnni(void);             /* x86-64: 1 = AVX-VNNI, 2 = AVX512-VNNI (256-bit usable), 0 = none */
int    cpu_x86_vnni_512(void);
int    cpu_has_arm_dotprod(void);      /* ARM64: the int8 dot-product instructions (ARMv8.2) */
/* what --auto looks at */
uint64_t sys_ram_total(void);          /* physical RAM in bytes (0 = unknown) */
uint64_t sys_ram_avail(void);          /* RAM programs can use right now (0 = unknown) */
int    cpu_threads(void);              /* logical processors */
void   cpu_brand(char *buf, int cap);  /* "13th Gen Intel(R) Core(TM) i9-14900KF"; empty if unknown */
const char *cpu_isa_name(void);        /* "AVX2 + AVX-VNNI", "NEON + dot product", ... */
int    fseek64(FILE *f, long long off, int whence);   /* fseek with a 64-bit offset (long is 32 bits on Windows) */
uint64_t file_size_utf8(const char *path);   /* bytes; 0 if the file does not exist */
int    make_dirs(const char *path_utf8);     /* mkdir -p; 0 on success */

typedef void (*task_fn)(void *ctx, int task, int thread);
void pool_init(int nthreads);
int  pool_size(void);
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
/* Folder that contains the running program, with a trailing separator. */
void  exe_dir(char *buf, int cap);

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
