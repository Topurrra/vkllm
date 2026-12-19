/* Single-sequence CPU backend for the pinned DiffusionGemma text pack. */
#ifndef VKLLM_DG_MODEL_H
#define VKLLM_DG_MODEL_H

#include "text_pack.h"
#include <stddef.h>
#include <stdint.h>

typedef struct DGModel DGModel;

/* Exact owned heap payload, or zero on invalid capacity. Excludes pack,
 * thread pool, dg_math scratch and the sampler's score/conditioning planes. */
uint64_t dg_memory(int context);
DGModel *dg_open(TextPack *p, int context, char *err, size_t cap);
void dg_close(DGModel *m);
void dg_reset(DGModel *m);

/* Optional cancellation for the current request. Called by the submitting
 * thread between layers and prompt blocks. NULL clears the callback. */
void dg_set_cancel(DGModel *m, int (*cancel)(void *), void *ctx);

/* Keep the pack live and immutable. Use the initialized pool exclusively.
 * Encode one nonempty prompt, then append only complete finalized canvases.
 * On error the previous committed prefix remains intact. */
int dg_append(DGModel *m, const uint32_t *ids, size_t count);

/* DGCallbacks.decode arrays, sizes and return convention. No history writes. */
int dg_decode(DGModel *m, uint32_t prefix_length, unsigned remaining,
              const uint32_t *draft, const uint16_t *previous, float *scores);

#endif
