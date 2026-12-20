#pragma once
#include "text_pack.h"
#include <stddef.h>
#include <stdint.h>

/* Opaque, single-sequence text model contract. The process initializes and
   serializes the CPU execution pool around calls to this interface. */
typedef struct NLModel NLModel;
NLModel *nl_open(TextPack *pack, int context, char *err, size_t cap);
void nl_close(NLModel *model);
void nl_reset(NLModel *model);
int nl_position(const NLModel *model);
uint64_t nl_memory(const NLModel *model);
uint64_t nl_memory_for_context(int context);
int nl_step(NLModel *model, int id, float *logits);

/* Read-only weight access and CPU row projection for an external head backend.
   Rows are contiguous FP32 values. The callback follows the GPU head fill
   contract: return nonzero on failure. */
typedef struct {
    const void *data, *blocks;
    int rows, cols, type;
    size_t packed_bytes, scale_bytes;
    float scales[256];
} NLHeadView;
typedef int (*NLHeadRowsFn)(void *ctx, size_t first, size_t count, float *dst);
int nl_head_view(const NLModel *model, NLHeadView *out);
int nl_head_rows(void *ctx, size_t first, size_t count, float *dst);

typedef int (*NLHeadProjectFn)(void *ctx, const float *input, float *output,
                               char *err, size_t cap);
typedef void (*NLHeadDestroyFn)(void *ctx);
int nl_head_bind_backend(NLModel *model, void *ctx, NLHeadProjectFn project,
                         NLHeadDestroyFn destroy);
