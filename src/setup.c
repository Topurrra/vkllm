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
#include <io.h>
#include <wchar.h>
#include <fcntl.h>
#include <sys/stat.h>

#define SETUP_MAX_FILES 256
#define SETUP_PATH_CAP 4096
typedef struct { wchar_t path[SETUP_PATH_CAP]; wchar_t name[SETUP_PATH_CAP]; uint64_t size; } Entry;

static int suffix_ok(const wchar_t *s) {
    const wchar_t *dot = wcsrchr(s, L'.');
    return dot && (_wcsicmp(dot, L".vklm") == 0 || _wcsicmp(dot, L".q4pc") == 0 || _wcsicmp(dot, L".gguf") == 0);
}
static int entry_cmp(const void *a, const void *b) {
    return _wcsicmp(((const Entry *)a)->name, ((const Entry *)b)->name);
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
int setup_select(char *model, size_t cap) {
    if (!model || cap == 0 || !setup_terminal()) return -1;
    Entry *items = (Entry *)calloc(SETUP_MAX_FILES, sizeof *items);
    if (!items) return -1;
    WIN32_FIND_DATAW fd; HANDLE h = FindFirstFileW(L"*", &fd); size_t count = 0;
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) continue;
            if (!suffix_ok(fd.cFileName) || count == SETUP_MAX_FILES) continue;
            Entry *e = &items[count++]; wcsncpy(e->name, fd.cFileName, SETUP_PATH_CAP - 1);
            wcsncpy(e->path, fd.cFileName, SETUP_PATH_CAP - 1);
            e->size = ((uint64_t)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    qsort(items, count, sizeof *items, entry_cmp);
    outw(L"Local models in this directory:\n");
    wchar_t line[SETUP_PATH_CAP], display[SETUP_PATH_CAP + 80];
    for (size_t i = 0; i < count; ++i) {
        swprintf(display, sizeof display / sizeof display[0], L"%zu) %ls (%.2f GiB)\n", i + 1, items[i].name, (double)items[i].size / 1073741824.0); outw(display);
    }
    swprintf(display, sizeof display / sizeof display[0], L"%zu) Enter a path manually\n0) Cancel\nSelect: ", count + 1); outw(display);
    if (!read_line(line, SETUP_PATH_CAP)) { free(items); return 1; }
    wchar_t *end; long choice = wcstol(line, &end, 10);
    while (*end == L' ' || *end == L'\t') ++end;
    if (*end || choice < 0 || (uint64_t)choice > count + 1) { free(items); return 1; }
    wchar_t path[SETUP_PATH_CAP];
    if (choice == 0) { free(items); return 1; }
    if ((size_t)choice == count + 1) {
        outw(L"Model path (blank cancels): ");
        if (!read_line(path, SETUP_PATH_CAP)) { free(items); return 1; }
    } else wcscpy(path, items[choice - 1].path);
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, path, -1, model, (int)cap, NULL, NULL);
    free(items); return n > 0 ? 0 : -1;
}

#else
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>
#define SETUP_MAX_FILES 256
typedef struct { char path[PATH_MAX]; uint64_t size; } Entry;
static int suffix_ok(const char *s) {
    const char *dot = strrchr(s, '.');
    return dot && (!strcasecmp(dot, ".vklm") || !strcasecmp(dot, ".q4pc") || !strcasecmp(dot, ".gguf"));
}
static int entry_cmp(const void *a, const void *b) { return strcasecmp(((const Entry *)a)->path, ((const Entry *)b)->path); }
int setup_terminal(void) { return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO); }
static void safe_print(const char *s) {
    for (; *s; ++s) { unsigned char c = (unsigned char)*s; if (c >= 32 && c != 127) putchar(c); else printf("\\x%02X", c); }
}
static int read_line(char *s, size_t cap) {
    if (!fgets(s, (int)cap, stdin)) return 0;
    if (!strchr(s, '\n')) return 0;
    s[strcspn(s, "\r\n")] = 0; return s[0] != 0;
}
int setup_select(char *model, size_t cap) {
    if (!model || !cap || !setup_terminal()) return -1;
    Entry *items = calloc(SETUP_MAX_FILES, sizeof *items); if (!items) return -1;
    size_t count = 0; DIR *d = opendir(".");
    if (!d) { free(items); return -1; }
    struct dirent *de;
    while ((de = readdir(d)) && count < SETUP_MAX_FILES) {
        if (!suffix_ok(de->d_name)) continue;
        struct stat st;
        if (lstat(de->d_name, &st) || !S_ISREG(st.st_mode)) continue;
        snprintf(items[count].path, sizeof items[count].path, "%s", de->d_name);
        items[count++].size = (uint64_t)st.st_size;
    }
    closedir(d); qsort(items, count, sizeof *items, entry_cmp);
    puts("Local models in this directory:");
    for (size_t i = 0; i < count; ++i) { printf("%zu) ", i + 1); safe_print(items[i].path); printf(" (%.2f GiB)\n", (double)items[i].size / 1073741824.0); }
    printf("%zu) Enter a path manually\n0) Cancel\nSelect: ", count + 1); fflush(stdout);
    char line[PATH_MAX]; if (!read_line(line, sizeof line)) { free(items); return 1; }
    char *end; long choice = strtol(line, &end, 10); while (*end == ' ' || *end == '\t') ++end;
    if (*end || choice < 0 || (uint64_t)choice > count + 1) { free(items); return 1; }
    if (choice == 0) { free(items); return 1; }
    const char *path;
    if ((size_t)choice == count + 1) { printf("Model path (blank cancels): "); fflush(stdout); if (!read_line(line, sizeof line)) { free(items); return 1; } path = line; }
    else path = items[choice - 1].path;
    size_t n = strlen(path); if (n + 1 > cap) { free(items); return -1; }
    memcpy(model, path, n + 1); free(items); return 0;
}
#endif
