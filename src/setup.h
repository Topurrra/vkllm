#ifndef VKLLM_SETUP_H
#define VKLLM_SETUP_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char path[1024];      /* full UTF-8 path */
    char display[1024];   /* path relative to root (with forward slashes), or basename */
    uint64_t size_bytes;
} SetupModelEntry;
int setup_list_models(const char *root, SetupModelEntry **out_items, int *out_count);

/* Standalone CLI modes use the library without importing generation settings.
   On success *file either retains the caller's path or points into buf. */
int library_file(const char *root, const char **file, char *buf, size_t cap);

/* NULL model prints the sorted inventory without reading stdin.
   0 selected/listed, 1 cancelled, -1 error. */
int setup_select(char *model, size_t cap, const char *root);
/* Library lookup only. 0 found, 1 absent/absolute, -1 ambiguous or error.
   A path is relative to root, a bare name must be unique in its tree. */
int setup_resolve(const char *root, char *model, size_t cap);
int setup_terminal(void);

#endif
