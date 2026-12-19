#ifndef VKLLM_VK_ALLOC_H
#define VKLLM_VK_ALLOC_H

#include <stddef.h>

/* One ownership domain for transient host scoring buffers. */
void *vk_score_alloc(size_t bytes);
void *vk_score_zero(size_t bytes);
void vk_score_free(void *ptr);
const char *vk_score_allocator(void);
/* For serial owners of transient tensor storage. The budget must outlive its
   blocks. Zero limit means no explicit cap. Growth failure keeps the old block. */
typedef struct { size_t limit, live, peak; } VkWorkBudget;
void *vk_work_resize(VkWorkBudget *budget, void *ptr, size_t bytes);
void vk_work_free(void *ptr);
#endif
