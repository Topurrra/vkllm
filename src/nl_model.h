/* Single-sequence CPU decoder for the pinned Lightning physical tensor pack. */
#ifndef VKLLM_NL_MODEL_H
#define VKLLM_NL_MODEL_H

#include "text_pack.h"
#include "gpu.h"
#include <stddef.h>
#include <stdint.h>

typedef struct NLModel NLModel;

/* The pack mapping must remain immutable and live until close. The caller
 * initializes the CPU kernels and pool and serializes all decoder operations. */
NLModel *nl_open(TextPack *p, int context, char *err, size_t cap);
void nl_close(NLModel *m);
void nl_reset(NLModel *m);

/* Number of committed tokens in the current sequence. */
int nl_position(const NLModel *m);

/* Owned heap bytes, excluding the mapping, caller's logits and pool. */
uint64_t nl_memory(const NLModel *m);
uint64_t nl_memory_for_context(int context);
int nl_enable_gpu_head(NLModel *m, const GpuCatalogDevice *dev, char *err, size_t cap);

/* Advance by one ID. logits is NULL for prefill, else 131072 floats.
 * Nonzero on error or cancellation, leaving position, committed state and
 * caller logits unchanged. Discarded KV slots are invisible until overwritten. */
int nl_step(NLModel *m, int id, float *logits);

#endif
