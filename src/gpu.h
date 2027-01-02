/* Optional GPU backend (Vulkan compute). The last N decoder layers can run on the GPU;
   everything else stays on the CPU. Built without a GPU backend, these are stubs. */
#pragma once
#include "conv3d.h"
#include "core/public/token_candidates.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Borrowed graph and completion contract. Only backend implementations
   and the session binding need the full descriptor. */
typedef struct GpuGraph GpuGraph;

typedef struct Gpu Gpu;

/* Per-handle evidence. Plain values only, no Vulkan SDK types or borrowed pointers.
   Caller owns the context exclusively at an existing quiescent boundary.
   See docs/VULKAN_ACCOUNTING.md for units, coverage and validity rules. */
enum { GPU_SNAPSHOT_OK, GPU_SNAPSHOT_NO_CONTEXT, GPU_SNAPSHOT_NO_BACKEND, GPU_SNAPSHOT_ARGUMENT };
enum { GPU_HEAP_UNKNOWN, GPU_HEAP_DEDICATED, GPU_HEAP_SHARED };
enum { GPU_MAX_HEAPS = 16, GPU_MAX_TYPES = 32 };
typedef enum {
    GPU_MEM_WEIGHTS, GPU_MEM_STATE, GPU_MEM_KV, GPU_MEM_EXPERT_CACHE,
    GPU_MEM_STAGING, GPU_MEM_IO, GPU_MEM_WORKSPACE, GPU_MEM_TEMPORARY,
    GPU_MEM_HEAD, GPU_MEM_HEAD_WORK, GPU_MEM_DRAFT_WEIGHTS, GPU_MEM_DRAFT_WORK,
    GPU_MEM_OP_WEIGHTS, GPU_MEM_ROLE_COUNT
} GpuMemoryRole;
typedef struct {
    uint64_t requested, buffer, reserved, peak_reserved, count;
    uint64_t device_local, host_visible; /* overlapping memory type attributes */
} GpuAllocation;
typedef struct {
    uint64_t size, budget, usage;
    uint32_t flags, classification;
    GpuAllocation owned;
} GpuHeapSnapshot;
typedef struct {
    uint32_t heap, flags;
    uint64_t reserved;
} GpuTypeSnapshot;
typedef struct {
    char name[256];
    uint8_t uuid[16];
    int raw_index;
    uint32_t kind, vendor, product, api_version, driver_version;
    uint32_t heap_count, type_count;
    int budget_known, accounting_valid;
    GpuHeapSnapshot heaps[GPU_MAX_HEAPS];
    GpuTypeSnapshot types[GPU_MAX_TYPES];
    GpuAllocation total, role[GPU_MEM_ROLE_COUNT];
    uint64_t at_peak[GPU_MEM_ROLE_COUNT], buffer_failures;
    int plan_known, requested_layers, requested_expert_layers, requested_cache_mib;
    int planned_layers, planned_slots;
    uint64_t planned_bytes, plan_limit;
    int layers_ready, model_layers, first_layer, end_layer, whole_expert_layers, prefill_only;
    uint64_t whole_expert_mask[4]; /* physical layer indices, low bit first */
    int head_attempted, draft_attempted, head_ready, draft_ready, head_served;
    int operation_context, operation_failed, completion_unknown, device_lost;
    int kv_format, kv_positions, head_format, head_compute_format;
    uint64_t layer_formats, draft_formats;
    uint64_t layer_matrix_bytes, draft_matrix_bytes, head_matrix_bytes;
    int cache_slots, cache_used, cache_mapped, cache_pending, cache_submitted, cache_lent;
    int gate_format, down_format;
    int op_storage_format;
    uint64_t op_weight_payload;
    int64_t layer_calls, replay_calls, cache_hits, cache_uses, promotions;
    int64_t grouped_gpu_uses, grouped_cpu_uses, streamed, queue_completed;
    uint64_t projections, convolutions, attention_projections, feed_forwards;
    int traffic_known;
    int32_t failure_result; /* Vulkan result, zero if absent or non-driver failure */
    uint64_t staged_recorded, local_recorded; /* bytes recorded, never physical traffic */
    uint64_t upload_requested, recorded_in, recorded_out, submits, side_submits, submit_fail, waits, wait_fail;
    double submit_seconds, wait_seconds;
} GpuSnapshot;
int gpu_snapshot(const Gpu *g, GpuSnapshot *out);

#define GPU_HEAD_MARGIN (256ull << 20)
/* Catalog preview and live Vulkan placement share the same reserves.
   The head is uploaded after the pool and requires a separate safety margin. */
static inline uint64_t gpu_auto_cache_room(uint64_t vram, uint64_t budget, uint64_t usage, uint64_t base) {
    const uint64_t reserve = 384ull << 20;
    if (budget <= reserve) return 0;
    uint64_t limit = vram / 100 * 85;
    if (limit > budget - reserve) limit = budget - reserve;
    if (limit <= usage || limit - usage <= base) return 0;
    uint64_t room = limit - usage - base;
    return room > GPU_HEAD_MARGIN ? room - GPU_HEAD_MARGIN : 0;
}

/* Structured discovery for the isolated helper. raw_index is the Vulkan index
   passed to gpu_open; usable_index is the dense compute-capable ordinal (-1
   if unusable). Software devices can be selected explicitly, never by default. */
#define GPU_CATALOG_MAX 16
typedef struct GpuCatalogDevice {
    int raw_index, usable_index;
    /* kind: 0 other, 1 integrated, 2 discrete, 3 virtual, 4 software.
       Version and identity fields use their native Vulkan integer encodings. */
    uint32_t kind, vendor, product, api_version, driver_version, driver_id;
    uint32_t subgroup, subgroup_min, subgroup_max, coop;
    uint64_t vram, budget;
    uint8_t uuid[16];
    char name[256], driver[256];
} GpuCatalogDevice;
typedef struct { int count; GpuCatalogDevice dev[GPU_CATALOG_MAX]; } GpuCatalog;
enum { GPU_CATALOG_OK, GPU_CATALOG_NO_BACKEND, GPU_CATALOG_DRIVER_ERROR, GPU_CATALOG_LIMIT };
int gpu_catalog(GpuCatalog *out); /* no logical device, pipeline or dispatch */
int gpu_selftest_identified(const GpuCatalogDevice *device, int nmats, double *gbs,
                            char *err, int errn); /* refuses a changed device identity */

/* What --auto needs to know about a GPU, without opening it. */
typedef struct {
    char name[256];
    int index, count;            /* which device was looked at, how many usable ones there are */
    int discrete, integrated;    /* a graphics card / a built-in GPU (shares the system RAM) */
    uint64_t vram;               /* size of the device-local memory heap, bytes */
    uint64_t budget;             /* what the OS lets this program use now (VK_EXT_memory_budget), 0 = unknown */
    int coop;                    /* tensor cores (VK_KHR_cooperative_matrix) */
} GpuInfo;
int   gpu_probe(int device, GpuInfo *out);  /* 1 if a usable GPU was found (device < 0: the one gpu_open would take) */
uint64_t gpu_usable_bytes(const Gpu *g);   /* the GPU memory the planner may use (85% of the card, or what the OS lets this program have); 0 = no GPU */
Gpu  *gpu_open(int device);                 /* NULL if no usable GPU (or no GPU support built in) */
/* Reopen only the helper's exact raw index and physical identity. The catalog record is
   borrowed for this call only; no authorization is cached. It must describe a usable
   device with a nonzero UUID. Vendor/product/driver numbers (including zero) are exact
   wire values, never wildcards. Returns 0 and an owned handle (release with gpu_close);
   on failure clears *out, optionally writes err[errn], and returns a negative code.
   Ordinary setup errors use GPU_PROBE_{ARGUMENT,UNSUPPORTED,ALLOCATION,SETUP}.
   Never retry an identity error with gpu_open. Live driver calls are not time-bounded. */
enum { GPU_OPEN_INVALID_IDENTITY = -8, GPU_OPEN_CHANGED_IDENTITY = -9, GPU_OPEN_UNVERIFIABLE = -10 };
int gpu_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn);
/* Private, immutable row-major output projection. Choose one setup per checked
   handle. Setup borrows validated source data until it returns. Run reads cols
   floats and writes rows floats. Verify the first result against the CPU.
   Only UNSUPPORTED before upload permits retry with the F32 setup. */
enum { GPU_FORMAT_NVFP4 = 256 }; /* snapshot head_format only, outside WT_* */
typedef struct {
    int rows, cols;                  /* cols divisible by 16 */
    const uint8_t *values, *scales;  /* E2M1 pairs low first, one E4M3FN code per 16 */
    size_t value_bytes, scale_bytes;
    const float *lut;                /* 256 decoded codes including the matrix scale */
} GpuNvfp4Matrix;
int gpu_projection_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn);
int gpu_projection_setup_nvfp4(Gpu *g, const GpuNvfp4Matrix *w, char *err, int errn);
int gpu_projection_run(Gpu *g, const float *x, float *y, char *err, int errn);
/* Compatibility entry points. The F32 callback fills count * cols floats. */
typedef int (*gpu_nl_head_rows_fn)(void *ud, size_t first, size_t count, float *dst);
int gpu_nl_head_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn);
int gpu_nl_head_setup(Gpu *g, int rows, int cols, gpu_nl_head_rows_fn fill, void *ud, char *err, int errn);
int gpu_nl_head_run(Gpu *g, const float *x, float *logits, char *err, int errn);
/* Full 52-layer Vulkan Nemotron-3.5-Lightning engine (FP8 Mamba-2 + BF16/FP8 Attention +
   NVFP4 shared & hot-cached routed MoE experts + packed NVFP4 lm_head). */
typedef struct { const uint8_t *data; int rows, cols; float input_scale; const float *lut; } GpuNLFp8Mat;
typedef struct { const uint8_t *data, *blocks; int rows, cols; const float *lut; } GpuNLNvfp4Mat;
typedef struct { const uint8_t *data; int rows, cols; } GpuNLBf16Mat;
typedef struct {
    GpuNLFp8Mat in, out;
    const float *taps, *bias, *a_log, *d, *dt_bias, *gamma;
} GpuNLMambaLayer;
typedef struct {
    const float *gate, *correction;
    GpuNLNvfp4Mat up[129], down[129]; /* shared expert at [128] */
} GpuNLMoeLayer;
typedef struct {
    GpuNLBf16Mat q, k, v, o;
    float k_scale, v_scale;
    const float *k_lut, *v_lut;
} GpuNLAttnLayer;
typedef struct {
    const char *schedule;
    const float *e4;
    const float *gamma[52];
    const float *final_gamma;
    GpuNLMambaLayer mamba[23];
    GpuNLMoeLayer moe[23];
    GpuNLAttnLayer attn[6];
    GpuNLNvfp4Mat head;
    const float *cvec[52];
    int cvec_k[52];
    int cvec_mode;
    float cvec_scale;
} GpuNLModelDesc;
typedef int (*gpu_nl_cold_experts_fn)(void *ud, int moe_idx, const float *x,
                                      const int *ids, const float *weights,
                                      int count, float *accum_out);
typedef int (*gpu_nl_cold_experts_batch_fn)(void *ud, int moe_idx, const float *x,
                                            int n_tokens, const int *tok_ids,
                                            const int *ex_ids, const float *weights,
                                            int count, float *accum_out);
int  gpu_nl_full_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn);
int  gpu_nl_full_setup(Gpu *g, const GpuNLModelDesc *desc, int context, int want_cache_mib,
                       int *out_cache_slots, char *err, int errn);
void gpu_nl_full_reset(Gpu *g);
int  gpu_nl_full_state_save(Gpu *g, int pos, void *mamba_dst, void *kv_dst, char *err, int errn);
int  gpu_nl_full_state_load(Gpu *g, int pos, const void *mamba_src, const void *kv_src, char *err, int errn);
int  gpu_nl_full_step(Gpu *g, const float *embed_row, int pos, int want_logits, float *logits,
                      gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn);
int  gpu_nl_full_step_pick(Gpu *g, const float *embed_row, int pos, int mask_chat, int *out_id,
                           gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn);
int  gpu_nl_full_prefill(Gpu *g, const float *embed_rows, int pos0, int count,
                         int want_logits, float *logits,
                         gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                         char *err, int errn);
int  gpu_nl_full_prefill_pick(Gpu *g, const float *embed_rows, int pos0, int count,
                              int mask_chat, int *out_id,
                              gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                              char *err, int errn);
int  gpu_nl_full_spec_cap(const Gpu *g);
int  gpu_nl_full_verify(Gpu *g, const float *embed_rows, int pos0, int count,
                        float *logits, gpu_nl_cold_experts_batch_fn eval_cold_batch,
                        void *cold_ud, char *err, int errn);
int  gpu_nl_full_verify_pick(Gpu *g, const float *embed_rows, int pos0, int count,
                             int mask_chat, int *out_ids,
                             gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                             char *err, int errn);
int  gpu_nl_full_commit(Gpu *g, int accepted, char *err, int errn);
/* Full 52-layer Vulkan SoloSpec LoRA draft + 8-node tree verification (M7.2). */
typedef struct {
    const float *a, *b;
    int rows, cols;
} GpuNLLoraPair;
typedef struct {
    uint8_t skip[52];
    GpuNLLoraPair mamba[23][2];
    GpuNLLoraPair attn[6][4];
} GpuNLSoloSpecDesc;
int  gpu_nl_full_solospec_setup(Gpu *g, const GpuNLSoloSpecDesc *desc, char *err, int errn);
int  gpu_nl_full_solospec_draft(Gpu *g, const float *embed_rows8, int pos0,
                                float *out_hidden7, int *out_top20_ids, float *out_top20_lp,
                                gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                                char *err, int errn);
int  gpu_nl_full_solospec_verify_tree(Gpu *g, const float *embed_rows, int pos0,
                                      int n_nodes, const int *parents, int mask_chat,
                                      int *out_best_ids, float *out_logits,
                                      int *out_top8_ids, float *out_top8_vals,
                                      gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                                      char *err, int errn);
int  gpu_nl_full_solospec_commit_tree(Gpu *g, int pos0, const int *accepted_nodes, int n_keep,
                                      char *err, int errn);
/* Dedicated gpu_nl_head_open_checked handle, no head setup. Cache only mapped immutable weights. */
int gpu_fh_gemm(Gpu *g, const void *w, int half, int immutable, const float *x, float *y,
                int rows, int in, int out, char *err, int errn);
/* Private operation context. No layer state. Negotiation is per operation.
   Optional kernels return 0 on success, 1 for reference fallback, -1 on failure.
   No input/output overlap except attention, where dst can replace q on success. */
#include "core/public/compute_options.h"
int gpu_ops_open_checked(int raw_index,const GpuCatalogDevice *expected,Gpu **out,unsigned flags,char *err,int errn);
unsigned gpu_ops_enabled(const Gpu *g);
typedef int (*GpuOpCancel)(void *);
int gpu_conv3d(Gpu *g,float *dst,const float *src,const void *weight,int weight_half,const float *bias,
               const Conv3D *shape,GpuOpCancel cancel,void *cancel_ctx,char *err,int errn);
int gpu_attention_project(Gpu *g,float *dst,const float *q,const float *k,const float *v,
                          int groups,int queries,int keys,int heads,int dim,const void *weight,int weight_half,
                          const float *bias,GpuOpCancel cancel,void *cancel_ctx,char *err,int errn);
int gpu_gelu_ffn(Gpu *g,const float *x,float *y,int rows,int width,int hidden,
                 const void *up,int up_half,const float *ub,const void *down,int down_half,const float *db,
                 GpuOpCancel cancel,void *cancel_ctx,char *err,int errn);
int gpu_project(Gpu *g,const void *w,int half,int immutable,const float *x,float *y,
                int rows,int in,int out,int packed,GpuOpCancel cancel,void *ctx,char *err,int errn);
/* Shared input check also used by the no-backend stub. A usable ordinal isn't a selector. */
static inline int gpu_open_identity_valid(int raw_index, const GpuCatalogDevice *d) {
    if (!d || raw_index < 0 || raw_index >= GPU_CATALOG_MAX || d->raw_index != raw_index ||
        d->usable_index < 0 || d->usable_index > raw_index || d->api_version < ((1u << 22) | (2u << 12))) return 0;
    for (size_t i = 0; i < sizeof d->uuid; ++i) if (d->uuid[i]) return 1;
    return 0;
}
const char *gpu_name(const Gpu *g);
/* How many trailing layers to offload (want < 0: as many as fit in GPU memory). */
int   gpu_plan(Gpu *g, GpuGraph *m, int want, int want_experts, int want_cache_mb, uint64_t auto_cache_base);
int gpu_layer_experts(const Gpu *g, int layer); /* uploaded whole experts only */
int gpu_expert_slots(const Gpu *g); /* actual allocated hot slots, excluding sentinel */
/* MoE prompt and memory features, before gpu_plan: prefill = run a prompt chunk's experts grouped on the GPU,
   refill = fill the hot-expert cache with the prompt's experts before decoding, kv_initial = positions the key/value
   cache starts with (it grows; 0 = the whole context at once) */
void  gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial);
/* Virtual / NVMe-paged O(1) 3-zone GPU KV cache (before gpu_plan): caps GPU KV to max_tokens
   (rounded up to multiple of 64, min 512; 0 = off) and spills cold pages to cache_dir. */
void  gpu_kv_virtual(Gpu *g, int max_tokens, const char *cache_dir);
/* Grouped prefill, before gpu_plan: an expert the cache lacks is streamed to the GPU when at least min_rows rows of a
   chunk chose it (0 = the built-in default). -1 = tune the cutoff from measured times, as v1.6.0 did: it can be faster,
   but the same prompt can then give a different answer on each run (the GPU and the CPU round differently). */
void  gpu_moe_min(Gpu *g, int min_rows);
/* since the last call: prompt chunk layers run grouped, experts streamed in for them, their expert uses on the GPU /
   CPU, experts put into the cache from prompts; kv_cap: positions the key/value cache holds now */
void  gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap);
/* ms spent waiting for the GPU / computing routed experts on the CPU, and CPU round trips, since the last call */
void  gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions);
int   gpu_upload(Gpu *g, GpuGraph *m, int first, int last);   /* 0 on success */
/* Runs layers [first, last) on the T rows of the residual stream m->H (in place).
   verify: a speculative-check batch (word + drafts, FWD_SPEC): rows 1..T-1 may be rejected. */
void  gpu_run_layers(Gpu *g, GpuGraph *m, int first, int last, int T, int verify);
int gpu_po(const Gpu *g);
void gpu_po_set(Gpu *g, int on);
void gpu_po_sync(Gpu *g, GpuGraph *m, int wr, int T);
/* Bounded tied-head greedy replay. Returns completed rows, zero before submission if ineligible,
   negative on failure. A positive count guarantees all IDs were validated.
   Runtime commits the corresponding input rows and may trim the unused suffix. */
int gpu_chain_greedy(Gpu *g, GpuGraph *m, int token, int *ids, int limit);
int gpu_chain_trim(Gpu *g, GpuGraph *m, int kept_n, const int *kept_ids);
int gpu_chain_can_trim(const Gpu *g, const GpuGraph *m);
int gpu_has_gple(const Gpu *g);
int gpu_vkv_enabled(const Gpu *g);
/* P2.1: zero-sync VRAM-only self-speculative drafting mode (0 extra VRAM). */
int  gpu_self_draft_begin(Gpu *g, GpuGraph *m, int draft_k, int ink_passes);
void gpu_self_draft_end(Gpu *g, GpuGraph *m);
void  gpu_restore_state(Gpu *g, int layer, int snap);      /* undo for speculative decoding */
void  gpu_reset(Gpu *g);
/* Sticky failure. Discard the current request and close the context.
   Reset and snapshot restore cannot repair a failed queue. NULL is CPU-only. */
int   gpu_failed(const Gpu *g);
void  gpu_close(Gpu *g);
/* Conversation state of one layer on the GPU, for snapshots: wr = 1 copies the first `pos` positions' KV cache / the convolution
   ring and the recurrent state out through io(ud, buf, n, 1), wr = 0 reads them back through io(ud, buf, n, 0). Returns 0 on
   success. gpu_state_done after the last layer of a restore. */
typedef int (*gpu_io_fn)(void *ud, void *buf, size_t n, int wr);
int   gpu_state_layer(Gpu *g, GpuGraph *m, int layer, int wr, int pos, gpu_io_fn io, void *ud);
void  gpu_state_done(Gpu *g);
/* Inkling-2: all layer visits on the GPU (see the end of gpu_vk.c). setup returns 0 on success. */
int   gpu_ink_setup(Gpu *g, GpuGraph *m, int want_cache_mb);
void  gpu_ink_forward(Gpu *g, GpuGraph *m, int T, const float *cur0, const float *tau, int rows, int stop_after, int snap_n, float *out);
void  gpu_ink_restore_state(Gpu *g, int row);
void  gpu_ink_reset(Gpu *g);
int   gpu_ink_state(Gpu *g, GpuGraph *m, int wr, int pos, gpu_io_fn io, void *ud);
/* DFlash draft in GPU memory (see the end of gpu_vk.c). gpu_df_want before gpu_plan (force: place it before the
   layers); gpu_df_setup after gpu_upload (0 on success). gpu_df_run appends cT context rows to the draft cache at row
   crow and, with R > 0, runs the noise block x (R x hidden) at rows drow..; out gets the final-normed rows 1..R-1. */
uint64_t gpu_df_bytes(const GpuGraph *m);
void  gpu_df_want(Gpu *g, GpuGraph *m, int force);
int   gpu_df_setup(Gpu *g, GpuGraph *m);
void  gpu_df_run(Gpu *g, GpuGraph *m, int crow, int cslot0, int cT, int drow, int R, int p0, const float *x, float *out);
int   gpu_df_state(Gpu *g, GpuGraph *m, int wr, int rows, gpu_io_fn io, void *ud);
/* Output head in GPU memory (see the end of gpu_vk.c). setup after gpu_upload and gpu_df_setup (0 on success). A request
   makes the next gpu_run_layers that ends with the last layer also run the head on rows t0.. of its T rows: mode 1 copies
   their logits to logits, mode 2 their K best words to pick (temp != 0: the drawn words to draw instead, 4 ints a row, see
   pick.comp; u: a random number per row); x gets the final-normed rows. gpu_head_served says which mode the last request
   was served with (0 = not served: the CPU has to do it). */
typedef struct { int mode, t0, n, K, spec, nban, ban[4]; float pen, temp, topp; const int *tok; const float *u; float *logits, *x; Pick *pick; int *draw; } GpuHeadReq;
int   gpu_head_setup(Gpu *g, GpuGraph *m, int verbose);
int   gpu_head_on(const Gpu *g);
void  gpu_head_request(Gpu *g, const GpuHeadReq *r);
int   gpu_head_served(const Gpu *g);
void  gpu_head_seen(Gpu *g, int id);
void  gpu_head_free(Gpu *g);
void  gpu_set_replay(Gpu *g, int on);   /* record a decode step once and submit it again for the next tokens (see run_replay) */
void  gpu_replay_stats(const Gpu *g, long *runs, long *replayed, long *recorded);
void  gpu_df_pick(Gpu *g, int *ids);   /* the next gpu_df_run also writes the best word of each draft row to ids (the head on the GPU) */

/* Wave ML2: Hot-swappable Vulkan runtime LoRA adapters (separate weight + scratch buffers, zero base reload). */
typedef struct {
    int layer;          /* 0..MAX_LAYERS-1 */
    int role;           /* 0..12 (LORA_ROLE_*) */
    int r_pad;          /* rank padded up to multiple of 4 */
    int rows, cols;     /* target projection dims (cols % 4 == 0) */
    const float *A;     /* [r_pad * cols] FP32 (alpha_scale & Hadamard already applied) */
    const float *B;     /* [rows * r_pad] FP32 */
} GpuLoraModDesc;

int  gpu_lora_upload(Gpu *g, int n_adapters, const float *scales,
                     const GpuLoraModDesc *const *mods, const int *n_mods);
void gpu_lora_set_scales(Gpu *g, int n_adapters, const float *scales);
void gpu_lora_clear(Gpu *g);
/* Wave ML4: Hot-swappable Vulkan runtime control vectors (zero base-model reload). */
int  gpu_cvec_upload(Gpu *g, int nl, int d, const float *const *layer_cvecs, const int *layer_ks);
void gpu_cvec_clear(Gpu *g);
void  gpu_df_pick_topk(Gpu *g, int K, Pick *out);
/* --auto's lean, one-token Q4 matvec probe; nmats is clamped to 1..64 (NOT a certificate for other GPU kernels).
   On success: checked output, positive weight GB/s (median of three passes, one on slow GPUs).
   On failure: negative code, zero GB/s, reason in err if supplied. A slow correct GPU is NOT
   a probe failure. Opening, waiting and destroying the private device can block in the driver. */
enum {
    GPU_PROBE_OK = 0, GPU_PROBE_UNSUPPORTED = -1, GPU_PROBE_ALLOCATION = -2,
    GPU_PROBE_SUBMISSION = -3, GPU_PROBE_BAD_OUTPUT = -4, GPU_PROBE_TIMING = -5,
    GPU_PROBE_SETUP = -6, GPU_PROBE_ARGUMENT = -7
};
#define GST_ROWS 4096
#define GST_COLS 4096
int   gpu_selftest(int device, int nmats, double *gbs, char *err, int errn);
/* Phase L4 Vulkan LUT shader parity self-test (returns 0 on pass or when no Vulkan 1.2 GPU is present). */
int   gpu_lut_selftest(void);
/* Lists GPUs to stderr; returns how many were found. */
int   gpu_list(void);
