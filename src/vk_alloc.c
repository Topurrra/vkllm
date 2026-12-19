#include "vk_alloc.h"
#if VKLLM_MIMALLOC
#ifdef MI_MALLOC_OVERRIDE
#error "Scoring must not replace the process allocator"
#endif
#include <mimalloc.h>
void *vk_score_alloc(size_t bytes) { return mi_malloc(bytes); }
void *vk_score_zero(size_t bytes) { return mi_calloc(1, bytes); }
void vk_score_free(void *ptr) { mi_free(ptr); }
const char *vk_score_allocator(void) { return "mimalloc"; }
#else
#include <stdlib.h>
void *vk_score_alloc(size_t bytes) { return malloc(bytes); }
void *vk_score_zero(size_t bytes) { return calloc(1, bytes); }
void vk_score_free(void *ptr) { free(ptr); }
const char *vk_score_allocator(void) { return "system"; }
#endif

#include <stdint.h>
#include <stdlib.h>
typedef union {
    struct { VkWorkBudget *owner; size_t bytes; } block;
    max_align_t align;
} VkWorkBlock;

void *vk_work_resize(VkWorkBudget *budget, void *ptr, size_t bytes) {
    VkWorkBlock *b = ptr ? (VkWorkBlock *)ptr - 1 : NULL;
    if (!budget || (b && b->block.owner != budget) || !bytes ||
        bytes > SIZE_MAX - sizeof *b) return NULL;
    size_t base = budget->live - (b ? b->block.bytes : 0);
    if (bytes > SIZE_MAX - base || (budget->limit && base + bytes > budget->limit))
        return NULL;
    b = realloc(b, sizeof *b + bytes);
    if (!b) return NULL;
    b->block.owner = budget;
    b->block.bytes = bytes;
    budget->live = base + bytes;
    if (budget->peak < budget->live) budget->peak = budget->live;
    return b + 1;
}

void vk_work_free(void *ptr) {
    if (!ptr) return;
    VkWorkBlock *b = (VkWorkBlock *)ptr - 1;
    b->block.owner->live -= b->block.bytes;
    free(b);
}
