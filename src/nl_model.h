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

/* Internal CPU parity interfaces for a single serialized sequence owner.
   Normal decode does not attach an adapter. */
enum { NL_SOLOSPEC_WIDTH = 8, NL_SOLOSPEC_CARRY = 8 };
typedef struct {
    int count, id[NL_SOLOSPEC_CARRY];
    float weight[NL_SOLOSPEC_CARRY];
} NLSoloSpecCarry;

/* Exact release binding and shape check, no inference. */
int nl_solospec_check_file(const char *base, const char *dir, char *err, size_t cap);
/* Bind to a fresh CPU-only model. The attachment survives request reset. */
int nl_solospec_attach(NLModel *m, const char *dir, char *err, size_t cap);
/* Compute the seven pre-head features and draft logit rows without mutating
   the committed prefix. Carry entries seed rows 1 onward. Output buffers
   require 7*131072 and 7*2688 floats respectively. Hidden may be NULL.
   Caller discards both outputs on failure. */
int nl_solospec_draft_block(NLModel *m, int known, const NLSoloSpecCarry *carry,
                            int ncarry, float *logits, float *hidden);
/* Score up to eight clean causal rows with n*131072 output floats. Row zero
   is the known token. Caller discards logits on failure. The
   caller owns sampling, terminal rules and publication. Commit keeps row
   zero plus accepted guesses. Abort restores the prefix and requires reset. */
int nl_solospec_verify(NLModel *m, const int *rows, int n, float *logits);
int nl_solospec_commit(NLModel *m, int accepted);
void nl_solospec_abort(NLModel *m);

#endif
