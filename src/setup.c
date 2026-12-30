#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "setup.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
typedef wchar_t PathChar;
#define TXT(s) L##s
#define path_len wcslen
#define path_cmp _wcsicmp
#define path_ncmp _wcsnicmp
#define path_dot(s) wcsrchr(s, L'.')
#define path_slash(s) wcschr(s, L'\\')
#define path_sep L'\\'
#define print_path outw
#define parse_number wcstol
#define SETUP_PATH_CAP 4096

static int from_utf8(PathChar *dst, const char *src) {
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, src, -1, dst, SETUP_PATH_CAP) > 0;
}
static int to_utf8(char *dst, size_t cap, const PathChar *src) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, src, -1, NULL, 0, NULL, NULL);
    return n > 0 && (size_t)n <= cap &&
           WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, src, -1, dst, n, NULL, NULL) > 0;
}
static void outw(const wchar_t *s) {
    DWORD n;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (GetConsoleMode(h, &n)) WriteConsoleW(h, s, (DWORD)wcslen(s), &n, NULL);
    else { int bytes = WideCharToMultiByte(CP_UTF8, 0, s, -1, NULL, 0, NULL, NULL); if (bytes > 1) { char *b = (char *)malloc((size_t)bytes); if (b) { WideCharToMultiByte(CP_UTF8, 0, s, -1, b, bytes, NULL, NULL); fwrite(b, 1, (size_t)bytes - 1, stdout); free(b); } } }
}
static int read_line(wchar_t *dst, size_t cap) {
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE); DWORD mode, got = 0;
    if (GetConsoleMode(h, &mode)) {
        /* Consume the full console line before asking for a manual path. */
        if (cap < 2 || !ReadConsoleW(h, dst, (DWORD)(cap - 1), &got, NULL) || !got) return 0;
        if (dst[got - 1] != L'\n') return 0;
        while (got && (dst[got - 1] == L'\r' || dst[got - 1] == L'\n')) --got;
        dst[got] = 0;
        return got > 0;
    }
    char b[SETUP_PATH_CAP];
    if (!fgets(b, sizeof b, stdin)) return 0;
    b[strcspn(b, "\r\n")] = 0;
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, b, -1, dst, (int)cap) > 0 && dst[0] != 0;
}
int setup_terminal(void) {
    DWORD a, b;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &a) && GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &b);
}

#else
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>
#include <errno.h>
typedef char PathChar;
#define TXT(s) s
#define path_len strlen
#define path_cmp strcmp
#define path_ncmp strncmp
#define path_dot(s) strrchr(s, '.')
#define path_slash(s) strchr(s, '/')
#define path_sep '/'
#define print_path safe_print
#define parse_number strtol
#define SETUP_PATH_CAP PATH_MAX
static int to_utf8(char *dst, size_t cap, const PathChar *src) {
    size_t n = strlen(src);
    if (n >= cap) return 0;
    memcpy(dst, src, n + 1);
    return 1;
}
static int from_utf8(PathChar *dst, const char *src) {
    return to_utf8(dst, SETUP_PATH_CAP, src);
}
int setup_terminal(void) { return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO); }
static void safe_print(const char *s) {
    for (; *s; ++s) { unsigned char c = (unsigned char)*s; if (c >= 32 && c != 127) putchar(c); else printf("\\x%02X", c); }
}
static int read_line(char *s, size_t cap) {
    if (!fgets(s, (int)cap, stdin)) return 0;
    if (!strchr(s, '\n')) return 0;
    s[strcspn(s, "\r\n")] = 0; return s[0] != 0;
}
#endif

/* Only the native directory iteration differs. Keep filtering, basename
   ambiguity and selection in one place. The picker never opens a model. */
typedef struct { PathChar *path; uint64_t size; } Entry;
typedef struct {
    Entry *items;
    size_t count, capacity, prefix;
    const PathChar *query;
    int recursive, qualified;
    PathChar path[SETUP_PATH_CAP];
} Scan;

static int suffix_ok(const PathChar *s) {
    const PathChar *dot = path_dot(s);
    if (!dot) return 0;
#ifdef _WIN32
    if (!_wcsicmp(dot,L".vklm") || !_wcsicmp(dot,L".q4pc") || !_wcsicmp(dot,L".gguf") || !_wcsicmp(dot,L".tzf"))
        return 1;
    if (!_wcsicmp(dot,L".gz") && dot >= s + 4 && !_wcsnicmp(dot - 4, L".tzf", 4))
        return 1;
    return 0;
#else
    if (!strcasecmp(dot,".vklm") || !strcasecmp(dot,".q4pc") || !strcasecmp(dot,".gguf") || !strcasecmp(dot,".tzf"))
        return 1;
    if (!strcasecmp(dot,".gz") && dot >= s + 4 && !strncasecmp(dot - 4, ".tzf", 4))
        return 1;
    return 0;
#endif
}
static int entry_cmp(const void *a, const void *b) {
    return path_cmp(((const Entry *)a)->path, ((const Entry *)b)->path);
}
static void release(Scan *s) {
    for (size_t i=0; i<s->count; ++i) free(s->items[i].path);
    free(s->items);
}
static int save(Scan *s, uint64_t size) {
    if (s->count == s->capacity) {
        size_t cap = s->capacity ? 2*s->capacity : 32;
        if (cap < s->capacity || cap > SIZE_MAX / sizeof(Entry)) return -1;
        Entry *p = realloc(s->items, cap * sizeof *p);
        if (!p) return -1;
        s->items=p; s->capacity=cap;
    }
    size_t n=(path_len(s->path)+1)*sizeof(PathChar);
    PathChar *copy=malloc(n);
    if (!copy) return -1;
    memcpy(copy,s->path,n);
    s->items[s->count++]=(Entry){copy,size};
    return 0;
}

static int scan_dir(Scan *s, size_t start, unsigned depth) {
    if (depth > 64 || start+2 >= SETUP_PATH_CAP) return -1;
    int rc=0;
#ifdef _WIN32
    WIN32_FIND_DATAW fd;
    s->path[start]='*'; s->path[start+1]=0;
    HANDLE h=FindFirstFileW(s->path,&fd);
    if (h==INVALID_HANDLE_VALUE) return GetLastError()==ERROR_FILE_NOT_FOUND ? 0 : -1;
    do {
        const PathChar *name=fd.cFileName;
        if (fd.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE)) continue;
#else
    s->path[start]=0;
    DIR *d=opendir(start ? s->path : ".");
    if (!d) return -1;
    for (;;) {
        errno=0;
        struct dirent *de=readdir(d);
        if (!de) { if (errno) rc=-1; break; }
        const PathChar *name=de->d_name;
#endif
        if (!path_cmp(name,TXT(".")) || !path_cmp(name,TXT(".."))) continue;
        size_t n=path_len(name), end=start+n;
        if (end+2 > SETUP_PATH_CAP) { rc=-1; break; }
        memcpy(s->path+start,name,(n+1)*sizeof(PathChar));
#ifdef _WIN32
        int directory=(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)!=0;
        uint64_t size=((uint64_t)fd.nFileSizeHigh<<32)|fd.nFileSizeLow;
#else
        struct stat st;
        if (lstat(s->path,&st)) { rc=-1; break; }
        int directory=S_ISDIR(st.st_mode);
        if (!directory && !S_ISREG(st.st_mode)) continue;
        uint64_t size=(uint64_t)st.st_size;
#endif
        if (directory) {
            if (!s->recursive) continue;
            s->path[end]=path_sep;
            if (s->qualified &&
                path_ncmp(s->path+s->prefix,s->query,end+1-s->prefix)) continue;
            rc=scan_dir(s,end+1,depth+1);
        } else if (s->query ? !path_cmp(s->query,s->qualified ? s->path+s->prefix : name)
                            : suffix_ok(name)) {
            rc=save(s,size);
        }
        if (rc || (s->query && s->count>1)) break;
#ifdef _WIN32
    } while (FindNextFileW(h,&fd));
    if (!rc && !(s->query && s->count>1) && GetLastError()!=ERROR_NO_MORE_FILES) rc=-1;
    FindClose(h);
#else
    }
    closedir(d);
#endif
    return rc;
}

static int collect(Scan *s,const char *root) {
    if (root && *root) {
        if (!from_utf8(s->path,root)) return -1;
        s->prefix=path_len(s->path);
        if (s->path[s->prefix-1]!=path_sep && s->path[s->prefix-1]!='/')
            s->path[s->prefix++]=path_sep;
        s->recursive=1;
    }
    if (scan_dir(s,s->prefix,0)) {
        fprintf(stderr,"Cannot completely scan model directory %s. Check permissions, depth and path lengths.\n",
                root && *root ? root : ".");
        return -1;
    }
    return 0;
}

int setup_resolve(const char *root,char *model,size_t cap) {
    if (!root || !*root || !model || !*model || model[0]=='/') return 1;
    PathChar query[SETUP_PATH_CAP];
    if (!from_utf8(query,model)) return -1;
#ifdef _WIN32
    if (query[0]=='\\' || query[1]==':') return 1;
    for (PathChar *p=query; *p; p++) if (*p=='/') *p=path_sep;
#endif
    Scan s={0};
    s.query=query;
    int direct=query[0]=='.' && query[1]==path_sep;
    if (direct) s.query+=2;
    s.qualified=direct || path_slash(s.query)!=NULL;
    for (const PathChar *part=s.query; part;) {
        if (part[0]=='.' && part[1]=='.' && (!part[2] || part[2]==path_sep)) {
            fprintf(stderr,"Parent traversal is not allowed in library paths.\n");
            return -1;
        }
        const PathChar *sep=path_slash(part);
        part=sep ? sep+1 : NULL;
    }
    int rc=collect(&s,root);
    if (!rc && !s.count) rc=1;
    else if (!rc && s.count>1) {
        fprintf(stderr,"Ambiguous model name '%s' in %s. Supply a relative or absolute path.\n",model,root);
        rc=-1;
    } else if (!rc && !to_utf8(model,cap,s.items[0].path)) {
        fprintf(stderr,"Resolved model path exceeds the path limit.\n");
        rc=-1;
    }
    release(&s);
    return rc;
}

int setup_select(char *model,size_t cap,const char *root) {
    if (model && (!cap || !setup_terminal())) return -1;
    Scan s={0};
    if (collect(&s,root)) { release(&s); return -1; }
    if (s.count>1) qsort(s.items,s.count,sizeof *s.items,entry_cmp);
    puts(s.recursive ? "Local models in configured library:" : "Local models in this directory:");
    for (size_t i=0; i<s.count; ++i) {
        printf("%zu) ",i+1); fflush(stdout);
        print_path(s.items[i].path+s.prefix);
        printf(" (%.2f GiB)\n",(double)s.items[i].size/1073741824.0);
    }
    if (!model) { release(&s); return 0; }
    printf("%zu) Enter a path manually\n0) Cancel\nSelect: ",s.count+1); fflush(stdout);
    PathChar line[SETUP_PATH_CAP], *end;
    int rc=1;
    if (!read_line(line,SETUP_PATH_CAP)) goto done;
    long choice=parse_number(line,&end,10);
    while (*end==' ' || *end=='\t') ++end;
    if (*end || choice<=0 || (size_t)choice>s.count+1) goto done;
    if ((size_t)choice==s.count+1) {
        printf("Model path (blank cancels): "); fflush(stdout);
        if (!read_line(line,SETUP_PATH_CAP)) goto done;
    }
    rc=to_utf8(model,cap,(size_t)choice==s.count+1 ? line : s.items[choice-1].path) ? 0 : -1;
    if (rc) fprintf(stderr,"Selected model path exceeds the path limit.\n");
done:
    release(&s);
    return rc;
}

int setup_list_models(const char *root, SetupModelEntry **out_items, int *out_count) {
    if (!out_items || !out_count) return -1;
    *out_items = NULL;
    *out_count = 0;
    Scan s = {0};
    if (collect(&s, root)) {
        release(&s);
        return -1;
    }
    if (s.count > 1) qsort(s.items, s.count, sizeof *s.items, entry_cmp);
    if (!s.count) {
        release(&s);
        return 0;
    }
    SetupModelEntry *arr = (SetupModelEntry *)calloc(s.count, sizeof *arr);
    if (!arr) {
        release(&s);
        return -1;
    }
    int n = 0;
    for (size_t i = 0; i < s.count; ++i) {
        if (!to_utf8(arr[n].path, sizeof arr[n].path, s.items[i].path)) continue;
        if (!to_utf8(arr[n].display, sizeof arr[n].display, s.items[i].path + s.prefix)) {
            const char *b = arr[n].path;
            for (const char *p = arr[n].path; *p; ++p)
                if (*p == '/' || *p == '\\') b = p + 1;
            snprintf(arr[n].display, sizeof arr[n].display, "%s", b);
        }
        for (char *p = arr[n].display; *p; ++p)
            if (*p == '\\') *p = '/';
        arr[n].size_bytes = s.items[i].size;
        ++n;
    }
    release(&s);
    if (!n) {
        free(arr);
        return 0;
    }
    *out_items = arr;
    *out_count = n;
    return 0;
}
