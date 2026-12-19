#ifndef VKLLM_DIFFUSIONGEMMA_H
#define VKLLM_DIFFUSIONGEMMA_H

/* Isolated single-sequence, single-canvas API. No live model or KV writes. */
#include <stddef.h>
#include <stdint.h>

enum {
    DG_CANVAS = 256,
    DG_VOCAB = 262144,
    DG_CONTEXT = 262144,
    DG_MAX_STEPS = 48
};

typedef enum {
    DG_OK,
    DG_INVALID_ARGUMENT,
    DG_NO_MEMORY,
    DG_CANCELLED,
    DG_RANDOM_ERROR,
    DG_DECODER_ERROR,
    DG_INVALID_LOGITS
} DGStatus;

/* All callback arrays are borrowed for the duration of that call only.
 * The decoder reads a private draft and an immutable prefix of prefix_length
 * positions. remaining counts down from 48 to 1. previous is NULL on step
 * one, then the last temperature-processed logits in native uint16_t BF16
 * bits. Fill scores with all FP32 post-softcap logits in [-30,30]. Both
 * matrices are contiguous [DG_CANVAS,DG_VOCAB], stride one along vocab.
 * The decoder owns any temporary KV and self-conditioning projection scratch.
 *
 * Draw DG_CANVAS independent random IDs in [0,DG_VOCAB) at initialization,
 * then DG_CANVAS uniforms in [0,1) and DG_CANVAS new IDs at EVERY step,
 * including the last. All draws are in position order.
 *
 * Producer callbacks return zero on success, positive on cancellation and
 * negative on failure. Optional cancelled() returns nonzero to abort. Long
 * callbacks should also poll their own cancellation source. */
typedef struct {
    void *user;
    int (*decode)(void *user, uint32_t prefix_length, unsigned remaining,
                  const uint32_t *draft, const uint16_t *previous, float *scores);
    int (*random_ids)(void *user, uint32_t *ids);
    int (*uniforms)(void *user, double *values);
    int (*cancelled)(void *user);
} DGCallbacks;

typedef struct {
    uint32_t ids[DG_CANVAS];
    unsigned count;     /* Includes the first in-budget EOS, if present. */
    unsigned steps;     /* Actual decoder passes. */
    int eos;            /* Terminated by token 1, 106 or 50. */
    int converged;      /* Stable and confident, possibly on the last pass. */
} DGResult;

/* Peak matrix payload in bytes, excluding callbacks and fixed small arrays. */
size_t dg_canvas_workspace_bytes(void);

/* Produce at most min(budget, DG_CANVAS) tokens. A zero budget is a no-op.
 * Otherwise prefix_length must be positive and leave room for a full canvas.
 * result must be separate from callback inputs and context. On error it is
 * empty. Caller advances history only after a successful full non-EOS
 * canvas, by encoding its finalized IDs before requesting another canvas. */
DGStatus dg_generate_canvas(const DGCallbacks *callbacks, uint32_t prefix_length,
                            size_t budget, DGResult *result);

#endif
