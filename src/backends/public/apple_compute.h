#pragma once
#ifdef __cplusplus
extern "C" {
#endif
#include "core/public/weight_layout.h"
#include "operations/public/delta_decode.h"

/* One serial session. All borrowed ranges expire on return. A nonzero result
   requires CPU recomputation of the entire destination before consumption. */
typedef struct AppleCompute AppleCompute;
/* A borrowed mmap must remain live until destroy, including its last VM page. */
AppleCompute *apple_compute_create(uint64_t workspace_limit, const uint8_t *mapping,
                                   size_t length, uint64_t shared_limit, int q8_only, int affine64);
enum { APPLE_BATCH_MAX = 8 };
typedef struct {
    const QMat *weight;
    const int8_t *input;
    const float *scales;
    float *dst;
    int tokens, stride;
    const float *features;
    int feature_stride;
} AppleQ8Job;
/* When enabled, a prompt job may omit BOTH input and scales to request
   direct FP32 features only. On rejection the caller must pack and retry. */
int apple_compute_defer_pack(const AppleCompute *session);
/* Independent jobs only. Set bits indicate complete outputs. No output is
   published on submission failure. Unset bits retain their reference route. */
unsigned apple_compute_q8(AppleCompute *session,const AppleQ8Job *jobs,int count);
/* Submit independent mapped projections and run host work during GPU
   execution. Callback must not touch this session or its output ranges.
   Caller retains a complete fallback if the operation returns zero. */
typedef void (*AppleIndependentWork)(void *);
int apple_compute_overlap(AppleCompute *,const AppleQ8Job *,int,AppleIndependentWork,void *);
/* Optional output projection and residual path. The host residual is
   immutable until successful completion. projection_trace is diagnostic. */
typedef struct {
    const QMat *projection;
    const float *gamma;
    float *projection_trace;
    int cols,offset_gamma;
    float epsilon;
} ApplePromptTail;
/* A complete native Q8 SwiGLU prompt chain. Returns one only after
   validation and publication. No borrowed scratch escapes the call. */
int apple_compute_prompt_mlp(AppleCompute *,const QMat *,const QMat *,const QMat *,
                             const float *,float *,int,int,int,const ApplePromptTail *);
/* Borrow the interleaved gate/up output through an immediately following gate call.
   With *silu requested and returned true, the borrowed output is instead
   the activated product through the next session call (exclusive).
   NULL leaves both projections to the normal dispatcher. */
const float *apple_compute_pair(AppleCompute *session,const QMat *gate,const QMat *up,
                                const int8_t *input,const float *scales,const float *features,int tokens,int cols,int width,int *silu);
int apple_compute_cpu_decode(const AppleCompute *session);
/* Page-aligned session allocations remain live through destroy. A recurrent
   slot can alternate between two shared buffers. Destroy restores its owner. */
void apple_compute_bind(AppleCompute *session,void *base,size_t bytes,float **state_slot);
void apple_compute_split_head(AppleCompute *,const QMat *);
void apple_compute_seen(AppleCompute *,int id,int vocab);
int apple_compute_pick_ready(const AppleCompute *,const QMat *,int d,int vocab);
int apple_compute_pick(AppleCompute *,const QMat *,const int8_t *,const float *,float,int *,float *);
int apple_compute_chain_enabled(const AppleCompute *);
int apple_compute_stack_enabled(const AppleCompute *session);
/* Optional terminal consumer. Publish normalized features and the winner
   only if every requested layer and both reductions completed together. */
typedef struct {
    const QMat *weight;
    const float *gamma;
    float *normalized;
    float penalty;
    int *token;
    float *score;
    int served;
} AppleFinalPick;
int apple_compute_delta(AppleCompute *session,const DeltaDecodeRun *run,AppleFinalPick *final_pick);
void apple_compute_destroy(AppleCompute *session);
int apple_compute_project(AppleCompute *session, int q8_group, const QMat *weight, int tokens,
                          const float *x, int stride, const int8_t *q, const float *scales,
                          float *dst, int dst_stride);
/* Dense causal attention over immutable CPU-owned KV rows. No selection,
   paged storage, verification forks or speculative writes. */
/* Optional six-plane diagnostic view expires at the next session call.
   Layout is [stage][query][head][key] with the full KV length as stride. */
typedef struct { const float *planes; size_t span; } AppleScanTrace;
int apple_compute_attention(AppleCompute *session, int q8_group, const float *query, const uint8_t *keys,
                            const uint8_t *values, float *out, int start, int tokens,
                            int heads, int kv_heads, int width, int type, int row_bytes,
                            int window, float scale, AppleScanTrace *trace);
int apple_compute_gate(AppleCompute *session, int q8_group, const float *pair, float *out,
                       int tokens, int width, int gelu);
void apple_compute_report(const AppleCompute *session, const char *boundary);
void apple_compute_list(void);
#ifdef __cplusplus
}
#endif
