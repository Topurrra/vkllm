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
int nl_prefill(NLModel *model, const int *ids, int count, float *logits);
int nl_has_gpu_pick(const NLModel *model);
int nl_step_pick(NLModel *model, int id, int mask_chat, int *out_id);
int nl_prefill_pick(NLModel *model, const int *ids, int count, int mask_chat, int *out_id);
int nl_verify_limit(const NLModel *model);
int nl_verify(NLModel *model, const int *ids, int count, float *logits);
int nl_verify_pick(NLModel *model, const int *ids, int count, int mask_chat, int *out_ids);
int nl_verify_commit(NLModel *model, int accepted);
void nl_verify_abort(NLModel *model);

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

/* Full-model read-only descriptor and step backend hooks for Vulkan acceleration. */
enum {
    NL_VIEW_LAYERS = 52, NL_VIEW_MAMBAS = 23, NL_VIEW_MOES = 23,
    NL_VIEW_ATTNS = 6, NL_VIEW_EXPERTS = 128
};
typedef struct {
    const uint8_t *data;
    int rows, cols;
    float input_scale;
    const float *lut; /* 256 floats */
} NLFp8View;
typedef struct {
    const uint8_t *data, *blocks;
    int rows, cols;
    const float *lut; /* 256 floats */
} NLNvfp4View;
typedef struct {
    const uint8_t *data;
    int rows, cols;
} NLBf16View;
typedef struct {
    NLFp8View in, out;
    const float *taps, *bias, *a_log, *d, *dt_bias, *gamma;
} NLMambaView;
typedef struct {
    const float *gate, *correction;
    NLNvfp4View up[NL_VIEW_EXPERTS + 1];   /* shared expert at [128] */
    NLNvfp4View down[NL_VIEW_EXPERTS + 1]; /* shared expert at [128] */
} NLMoeView;
typedef struct {
    NLBf16View q, k, v, o;
    float k_scale, v_scale;
    const float *k_lut, *v_lut; /* 256 floats each */
} NLAttnView;
typedef struct {
    const char *schedule; /* 52 chars: 'M', 'E', 'A' */
    const float *e4;      /* 256 floats unit E4M3FN table */
    const float *gamma[NL_VIEW_LAYERS];
    const float *final_gamma;
    NLMambaView mamba[NL_VIEW_MAMBAS];
    NLMoeView moe[NL_VIEW_MOES];
    NLAttnView attn[NL_VIEW_ATTNS];
    NLNvfp4View head;
    const float *cvec[NL_VIEW_LAYERS];
    int cvec_k[NL_VIEW_LAYERS];
    int cvec_mode;
    float cvec_scale;
} NLModelView;

int nl_model_view(const NLModel *model, NLModelView *out);
int nl_model_load_cvec(NLModel *model, const char *path, float scale, int mode,
                       int first, int last, char *err, size_t cap);
int nl_model_cvec_layers(const NLModel *model);
uint64_t nl_model_cvec_bytes(const NLModel *model);
void nl_model_set_hidden_dump(NLModel *model, float *buf);
void nl_embed_token(const NLModel *model, int id, float *out_hidden);
void nl_embed_tokens(const NLModel *model, const int *ids, int count, float *out_hidden);
int nl_eval_experts_cpu(NLModel *model, int moe_idx, const float *x,
                        const int *ids, const float *weights, int count,
                        float *accum_out);
int nl_eval_experts_cpu_batch(NLModel *model, int moe_idx, const float *x,
                              int n_tokens, const int *tok_ids, const int *ex_ids,
                              const float *weights, int count, float *accum_out);

typedef int (*NLStepBackendFn)(void *ctx, int id, int pos, float *logits,
                               char *err, size_t cap);
typedef int (*NLPrefillBackendFn)(void *ctx, const int *ids, int pos0, int count,
                                  float *logits, char *err, size_t cap);
typedef int (*NLSpecCapBackendFn)(void *ctx);
typedef int (*NLVerifyBackendFn)(void *ctx, const int *ids, int pos0, int count,
                                 float *logits, char *err, size_t cap);
typedef int (*NLCommitBackendFn)(void *ctx, int accepted, char *err, size_t cap);
typedef void (*NLResetBackendFn)(void *ctx);
typedef int (*NLStepPickBackendFn)(void *ctx, int id, int pos, int mask_chat, int *out_id,
                                   char *err, size_t cap);
typedef int (*NLPrefillPickBackendFn)(void *ctx, const int *ids, int pos0, int count,
                                      int mask_chat, int *out_id, char *err, size_t cap);
typedef int (*NLVerifyPickBackendFn)(void *ctx, const int *ids, int pos0, int count,
                                     int mask_chat, int *out_ids, char *err, size_t cap);
typedef int (*NLStateSaveBackendFn)(void *ctx, int pos, void *mamba_dst, void *kv_dst,
                                    char *err, size_t cap);
typedef int (*NLStateLoadBackendFn)(void *ctx, int pos, const void *mamba_src, const void *kv_src,
                                    char *err, size_t cap);
int nl_step_bind_backend(NLModel *model, void *ctx, NLStepBackendFn step_fn,
                         NLResetBackendFn reset_fn, NLHeadDestroyFn destroy_fn);
int nl_prefill_bind_backend(NLModel *model, NLPrefillBackendFn prefill_fn);
int nl_verify_bind_backend(NLModel *model, NLSpecCapBackendFn cap_fn,
                           NLVerifyBackendFn verify_fn, NLCommitBackendFn commit_fn);
int nl_pick_bind_backend(NLModel *model, NLStepPickBackendFn step_pick,
                         NLPrefillPickBackendFn prefill_pick,
                         NLVerifyPickBackendFn verify_pick);
int nl_state_bind_backend(NLModel *model, NLStateSaveBackendFn save_fn,
                          NLStateLoadBackendFn load_fn);
void nl_state_sizes(const NLModel *model, int pos, size_t *out_mamba_bytes, size_t *out_kv_bytes);
int nl_state_save(NLModel *model, void *mamba_dst, void *kv_dst, int *out_pos);
int nl_state_load(NLModel *model, int pos, const void *mamba_src, const void *kv_src);
void *nl_backend_handle(const NLModel *model, int *out_is_full);

/* SoloSpec LoRA + 19-tensor LiteTree speculative decoding interface. */
typedef struct {
    const float *a, *b;
    int rows, cols;
} NLLoraView;
typedef struct {
    uint8_t skip[NL_VIEW_LAYERS];
    NLLoraView mamba[NL_VIEW_MAMBAS][2];
    NLLoraView attn[NL_VIEW_ATTNS][4];
} NLSoloSpecView;

typedef int (*NLSoloSpecDraftBackendFn)(void *ctx, const float *embed_rows8, int pos0,
                                        float *out_hidden7, int *out_top20_ids,
                                        float *out_top20_lp, char *err, size_t cap);
typedef int (*NLSoloSpecVerifyTreeBackendFn)(void *ctx, const float *embed_rows, int pos0,
                                             int n_nodes, const int *parents, int mask_chat,
                                             int *out_best_ids, float *out_logits,
                                             int *out_top8_ids, float *out_top8_vals,
                                             char *err, size_t cap);
typedef int (*NLSoloSpecCommitTreeBackendFn)(void *ctx, int pos0,
                                             const int *accepted_nodes, int n_keep,
                                             char *err, size_t cap);
typedef int (*NLSoloSpecSelectFn)(void *ctx, float *scores, int step_offset, int *out_id);

int nl_solospec_enable(NLModel *model, const char *dir, int full_hash,
                       char *err, size_t cap);
int nl_has_solospec(const NLModel *model);
int nl_solospec_ready(const NLModel *model);
uint64_t nl_solospec_mapped_bytes(const NLModel *model);
uint64_t nl_solospec_workspace_bytes(const NLModel *model);
int nl_solospec_view(const NLModel *model, NLSoloSpecView *out);
int nl_solospec_bind_backend(NLModel *model,
                             NLSoloSpecDraftBackendFn draft_fn,
                             NLSoloSpecVerifyTreeBackendFn verify_tree_fn,
                             NLSoloSpecCommitTreeBackendFn commit_tree_fn);
void nl_solospec_reset_carry(NLModel *model);
int nl_solospec_step_round(NLModel *model, int cur, int max_accept, int mask_chat,
                           int out_accepted_ids[7], int *out_accepted_count,
                           int *out_next_id);
int nl_solospec_step_round_ex(NLModel *model, int cur, int max_accept, int mask_chat,
                              NLSoloSpecSelectFn select_fn, void *select_ctx,
                              float *verify_logits8,
                              int out_accepted_ids[7], int *out_accepted_count,
                              int *out_next_id);
