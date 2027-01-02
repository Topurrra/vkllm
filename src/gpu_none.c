/* Stub GPU backend for builds without Vulkan support. */
#include "gpu.h"
#include "gpu_projection_args.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>
int gpu_snapshot(const Gpu *g, GpuSnapshot *out) {
    (void)g;
    if (!out) return GPU_SNAPSHOT_ARGUMENT;
    memset(out, 0, sizeof *out);
    return GPU_SNAPSHOT_NO_BACKEND;
}
Gpu *gpu_open(int device) { (void)device; return NULL; }
int gpu_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    if (out) *out = NULL;
    int rc = !out ? GPU_PROBE_ARGUMENT : !gpu_open_identity_valid(raw_index, expected) ?
             GPU_OPEN_INVALID_IDENTITY : GPU_PROBE_UNSUPPORTED;
    if (err && errn > 0) snprintf(err, (size_t)errn, "%s", rc == GPU_PROBE_ARGUMENT ?
        "missing output handle destination" : rc == GPU_OPEN_INVALID_IDENTITY ?
        "missing or invalid GPU identity for requested raw index" : "unsupported: built without a GPU backend");
    return rc;
}
int gpu_nl_head_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return gpu_open_checked(raw_index, expected, out, err, errn);
}
int gpu_projection_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return gpu_nl_head_open_checked(raw_index, expected, out, err, errn);
}
int gpu_projection_setup_nvfp4(Gpu *g, const GpuNvfp4Matrix *w, char *err, int errn) {
    (void)g; (void)w;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_projection_run(Gpu *g, const float *x, float *y, char *err, int errn) {
    return gpu_nl_head_run(g, x, y, err, errn);
}
int gpu_nl_head_setup(Gpu *g, int rows, int cols, gpu_nl_head_rows_fn fill, void *ud, char *err, int errn) {
    (void)g; (void)rows; (void)cols; (void)fill; (void)ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_head_run(Gpu *g, const float *x, float *logits, char *err, int errn) {
    (void)g; (void)x; (void)logits;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return gpu_nl_head_open_checked(raw_index, expected, out, err, errn);
}
int gpu_nl_full_setup(Gpu *g, const GpuNLModelDesc *desc, int context, int want_cache_mib,
                      int *out_cache_slots, char *err, int errn) {
    (void)g; (void)desc; (void)context; (void)want_cache_mib;
    if (out_cache_slots) *out_cache_slots = 0;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
void gpu_nl_full_reset(Gpu *g) { (void)g; }
int gpu_nl_full_state_save(Gpu *g, int pos, void *mamba_dst, void *kv_dst, char *err, int errn) {
    (void)g; (void)pos; (void)mamba_dst; (void)kv_dst;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_state_load(Gpu *g, int pos, const void *mamba_src, const void *kv_src, char *err, int errn) {
    (void)g; (void)pos; (void)mamba_src; (void)kv_src;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_step(Gpu *g, const float *embed_row, int pos, int want_logits, float *logits,
                     gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn) {
    (void)g; (void)embed_row; (void)pos; (void)want_logits; (void)logits; (void)eval_cold; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_step_pick(Gpu *g, const float *embed_row, int pos, int mask_chat, int *out_id,
                          gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn) {
    (void)g; (void)embed_row; (void)pos; (void)mask_chat; (void)out_id; (void)eval_cold; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_prefill(Gpu *g, const float *embed_rows, int pos0, int count,
                        int want_logits, float *logits,
                        gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                        char *err, int errn) {
    (void)g; (void)embed_rows; (void)pos0; (void)count; (void)want_logits; (void)logits;
    (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_prefill_pick(Gpu *g, const float *embed_rows, int pos0, int count,
                             int mask_chat, int *out_id,
                             gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                             char *err, int errn) {
    (void)g; (void)embed_rows; (void)pos0; (void)count; (void)mask_chat; (void)out_id;
    (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_spec_cap(const Gpu *g) { (void)g; return 0; }
int gpu_nl_full_verify(Gpu *g, const float *embed_rows, int pos0, int count,
                       float *logits, gpu_nl_cold_experts_batch_fn eval_cold_batch,
                       void *cold_ud, char *err, int errn) {
    (void)g; (void)embed_rows; (void)pos0; (void)count; (void)logits;
    (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_verify_pick(Gpu *g, const float *embed_rows, int pos0, int count,
                            int mask_chat, int *out_ids,
                            gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                            char *err, int errn) {
    (void)g; (void)embed_rows; (void)pos0; (void)count; (void)mask_chat; (void)out_ids;
    (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_commit(Gpu *g, int accepted, char *err, int errn) {
    (void)g; (void)accepted;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
void gpu_expert_stats(const Gpu *g, uint64_t *hits, uint64_t *uses, uint64_t *promos, int *used_slots, int *cap_slots) {
    (void)g;
    if (hits) *hits = 0;
    if (uses) *uses = 0;
    if (promos) *promos = 0;
    if (used_slots) *used_slots = 0;
    if (cap_slots) *cap_slots = 0;
}
void gpu_set_fmoe(Gpu *g, int on) { (void)g; (void)on; }
int gpu_nl_full_solospec_setup(Gpu *g, const GpuNLSoloSpecDesc *desc, char *err, int errn) {
    (void)g; (void)desc;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_solospec_draft(Gpu *g, const float *embed_rows8, int pos0,
                               float *out_hidden7, int *out_top20_ids, float *out_top20_lp,
                               gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                               char *err, int errn) {
    (void)g; (void)embed_rows8; (void)pos0; (void)out_hidden7; (void)out_top20_ids;
    (void)out_top20_lp; (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_solospec_verify_tree(Gpu *g, const float *embed_rows, int pos0,
                                     int n_nodes, const int *parents, int mask_chat,
                                     int *out_best_ids, float *out_logits,
                                     int *out_top8_ids, float *out_top8_vals,
                                     gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                                     char *err, int errn) {
    (void)g; (void)embed_rows; (void)pos0; (void)n_nodes; (void)parents; (void)mask_chat;
    (void)out_best_ids; (void)out_logits; (void)out_top8_ids; (void)out_top8_vals;
    (void)eval_cold_batch; (void)cold_ud;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_nl_full_solospec_commit_tree(Gpu *g, int pos0, const int *accepted_nodes, int n_keep,
                                     char *err, int errn) {
    (void)g; (void)pos0; (void)accepted_nodes; (void)n_keep;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
const char *gpu_name(const Gpu *g) { (void)g; return "none"; }
int gpu_ops_open_checked(int raw_index,const GpuCatalogDevice *expected,Gpu **out,unsigned flags,char *err,int errn) {
    (void)flags; return gpu_nl_head_open_checked(raw_index,expected,out,err,errn);
}
unsigned gpu_ops_enabled(const Gpu *g) { (void)g; return 0; }
int gpu_failed(const Gpu *g) { (void)g; return 0; }
int gpu_conv3d(Gpu *g,float *dst,const float *src,const void *weight,int weight_half,const float *bias,
               const Conv3D *shape,GpuOpCancel cancel,void *cancel_ctx,char *err,int errn) {
    (void)g;(void)dst;(void)src;(void)weight;(void)weight_half;(void)bias;(void)shape;
    (void)cancel;(void)cancel_ctx;(void)err;(void)errn;return 1;
}
int gpu_attention_project(Gpu *g,float *dst,const float *q,const float *k,const float *v,
                          int groups,int queries,int keys,int heads,int dim,const void *weight,int weight_half,
                          const float *bias,GpuOpCancel cancel,void *cancel_ctx,char *err,int errn) {
    (void)g;(void)dst;(void)q;(void)k;(void)v;(void)groups;(void)queries;(void)keys;(void)heads;(void)dim;
    (void)weight;(void)weight_half;(void)bias;(void)cancel;(void)cancel_ctx;(void)err;(void)errn;return 1;
}
int gpu_gelu_ffn(Gpu *g,const float *x,float *y,int rows,int width,int hidden,
                 const void *up,int up_half,const float *ub,const void *down,int down_half,const float *db,
                 GpuOpCancel cancel,void *cancel_ctx,char *err,int errn) {
    (void)g;(void)x;(void)y;(void)rows;(void)width;(void)hidden;(void)up;(void)up_half;(void)ub;
    (void)down;(void)down_half;(void)db;(void)cancel;(void)cancel_ctx;(void)err;(void)errn;return 1;
}
int gpu_project(Gpu *g,const void *w,int half,int immutable,const float *x,float *y,
                int rows,int in,int out,int packed,GpuOpCancel cancel,void *ctx,char *err,int errn) {
    (void)g;
    return projection_arguments(w,half,immutable,x,y,rows,in,out,packed,cancel,ctx,err,errn) ? -1 : 1;
}
int gpu_fh_gemm(Gpu *g, const void *w, int half, int immutable, const float *x, float *y,
                int rows, int in, int out, char *err, int errn) {
    (void)g; (void)w; (void)half; (void)immutable; (void)x; (void)y; (void)rows; (void)in; (void)out;
    if (err && errn > 0) snprintf(err, (size_t)errn, "built without Vulkan");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_layer_experts(const Gpu *g, int layer) { (void)g; (void)layer; return 0; }
int gpu_expert_slots(const Gpu *g) { (void)g; return 0; }
int gpu_plan_range(Gpu *g, GpuGraph *m, int range_end, int want, int want_experts, int want_cache_mb, uint64_t auto_cache_base) { (void)g; (void)m; (void)range_end; (void)want; (void)want_experts; (void)want_cache_mb; (void)auto_cache_base; return 0; }
int gpu_plan(Gpu *g, GpuGraph *m, int want, int want_experts, int want_cache_mb, uint64_t auto_cache_base) { (void)g; (void)m; (void)want; (void)want_experts; (void)want_cache_mb; (void)auto_cache_base; return 0; }
int gpu_live_alloc_stats(uint64_t *live_allocs, uint64_t *live_bytes, uint64_t *driver_usage_bytes, int device_idx) {
    (void)device_idx;
    if (live_allocs) *live_allocs = 0;
    if (live_bytes) *live_bytes = 0;
    if (driver_usage_bytes) *driver_usage_bytes = 0;
    return 0;
}
void gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions) { (void)g; *wait_ms = *cpu_ms = *cache_hit_pct = 0; *syncs = *promotions = 0; }
void gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap) { (void)g; *xp_layers = *streamed = *gpu_uses = *cpu_uses = *refilled = 0; *kv_cap = 0; }
void gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial) { (void)g; (void)prefill; (void)refill; (void)kv_initial; }
void gpu_kv_virtual(Gpu *g, int max_tokens, const char *cache_dir) { (void)g; (void)max_tokens; (void)cache_dir; }
void gpu_moe_min(Gpu *g, int min_rows) { (void)g; (void)min_rows; }
int gpu_upload(Gpu *g, GpuGraph *m, int first, int last) { (void)g; (void)m; (void)first; (void)last; return -1; }
void gpu_run_layers(Gpu *g, GpuGraph *m, int first, int last, int T, int verify) { (void)g; (void)m; (void)first; (void)last; (void)T; (void)verify; }
void gpu_restore_state(Gpu *g, int layer, int snap) { (void)g; (void)layer; (void)snap; }
void gpu_reset(Gpu *g) { (void)g; }
void gpu_close(Gpu *g) { (void)g; }
int  gpu_lora_upload(Gpu *g, int n_adapters, const float *scales, const GpuLoraModDesc *const *mods, const int *n_mods) {
    (void)g; (void)n_adapters; (void)scales; (void)mods; (void)n_mods; return -1;
}
void gpu_lora_set_scales(Gpu *g, int n_adapters, const float *scales) { (void)g; (void)n_adapters; (void)scales; }
void gpu_lora_clear(Gpu *g) { (void)g; }
int  gpu_cvec_upload(Gpu *g, int nl, int d, const float *const *layer_cvecs, const int *layer_ks) {
    (void)g; (void)nl; (void)d; (void)layer_cvecs; (void)layer_ks; return -1;
}
void gpu_cvec_clear(Gpu *g) { (void)g; }
int gpu_list(void) { return 0; }
int gpu_catalog(GpuCatalog *out) { if (out) out->count = 0; return GPU_CATALOG_NO_BACKEND; }
int gpu_selftest_identified(const GpuCatalogDevice *d, int n, double *g, char *err, int sz) {
    return gpu_selftest(d ? d->raw_index : -1, n, g, err, sz);
}
int gpu_selftest(int device, int nmats, double *gbs, char *err, int errn) {
    (void)device; (void)nmats;
    if (gbs) *gbs = 0;
    if (err && errn > 0) snprintf(err, (size_t)errn, "unsupported: built without a GPU backend");
    return GPU_PROBE_UNSUPPORTED;
}
int gpu_lut_selftest(void) { return 0; }
int gpu_ink_setup(Gpu *g, GpuGraph *m, int want_cache_mb) { (void)g; (void)m; (void)want_cache_mb; return -1; }
void gpu_ink_forward(Gpu *g, GpuGraph *m, int T, const float *cur0, const float *tau, int rows, int stop_after, int snap_n, float *out) { (void)g; (void)m; (void)T; (void)cur0; (void)tau; (void)rows; (void)stop_after; (void)snap_n; (void)out; }
void gpu_ink_restore_state(Gpu *g, int row) { (void)g; (void)row; }
void gpu_ink_reset(Gpu *g) { (void)g; }
int gpu_ink_state(Gpu *g, GpuGraph *m, int wr, int pos, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)wr; (void)pos; (void)io; (void)ud; return -1; }
int gpu_state_layer(Gpu *g, GpuGraph *m, int layer, int wr, int pos, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)layer; (void)wr; (void)pos; (void)io; (void)ud; return -1; }
void gpu_state_done(Gpu *g) { (void)g; }
int gpu_probe(int device, GpuInfo *out) { (void)device; (void)out; return 0; }
uint64_t gpu_usable_bytes(const Gpu *g) { (void)g; return 0; }
uint64_t gpu_df_bytes(const GpuGraph *m) { (void)m; return 0; }
void gpu_df_want(Gpu *g, GpuGraph *m, int force) { (void)g; (void)m; (void)force; }
int gpu_df_setup(Gpu *g, GpuGraph *m) { (void)g; (void)m; return -1; }
void gpu_df_run(Gpu *g, GpuGraph *m, int crow, int cslot0, int cT, int drow, int R, int p0, const float *x, float *out) { (void)g; (void)m; (void)crow; (void)cslot0; (void)cT; (void)drow; (void)R; (void)p0; (void)x; (void)out; }
int gpu_df_state(Gpu *g, GpuGraph *m, int wr, int rows, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)wr; (void)rows; (void)io; (void)ud; return -1; }
int gpu_head_setup(Gpu *g, GpuGraph *m, int verbose) { (void)g; (void)m; (void)verbose; return -1; }
int gpu_head_on(const Gpu *g) { (void)g; return 0; }
void gpu_head_request(Gpu *g, const GpuHeadReq *r) { (void)g; (void)r; }
int gpu_head_served(const Gpu *g) { (void)g; return 0; }
void gpu_head_seen(Gpu *g, int id) { (void)g; (void)id; }
void gpu_head_free(Gpu *g) { (void)g; }
void gpu_df_pick(Gpu *g, int *ids) { (void)g; (void)ids; }
void gpu_df_pick_topk(Gpu *g, int K, Pick *out) { (void)g; (void)K; (void)out; }
void gpu_set_replay(Gpu *g, int on) { (void)g; (void)on; }
int gpu_chain_greedy(Gpu *g,GpuGraph *m,int token,int *ids,int limit) {
    (void)g;
    (void)m; (void)token; (void)ids; (void)limit; return 0;
}
int gpu_chain_trim(Gpu *g, GpuGraph *m, int kept_n, const int *kept_ids) {
    (void)g; (void)m; (void)kept_n; (void)kept_ids; return -1;
}
int gpu_chain_can_trim(const Gpu *g, const GpuGraph *m) {
    (void)g; (void)m; return 0;
}
int gpu_has_gple(const Gpu *g) { (void)g; return 0; }
int gpu_vkv_enabled(const Gpu *g) { (void)g; return 0; }
void gpu_vkv_set_tier_config(Gpu *g, int ram_mb, const char *nvme_dir, int async_nvme) { (void)g; (void)ram_mb; (void)nvme_dir; (void)async_nvme; }
void gpu_vkv_stats(const Gpu *g, uint64_t *spills, uint64_t *ram_hits, uint64_t *nvme_hits, uint64_t *async_writes, uint64_t *ram_bytes) {
    (void)g;
    if (spills) *spills = 0;
    if (ram_hits) *ram_hits = 0;
    if (nvme_hits) *nvme_hits = 0;
    if (async_writes) *async_writes = 0;
    if (ram_bytes) *ram_bytes = 0;
}
int gpu_vkv_truncate(Gpu *g, GpuGraph *m, int pos) { (void)g; (void)m; (void)pos; return 0; }
int gpu_copy_kv_prefix(Gpu *g, const GpuGraph *m, int src_base, int dst_base, int n_tokens) {
    (void)g; (void)m; (void)src_base; (void)dst_base; (void)n_tokens; return -1;
}
int gpu_self_draft_begin(Gpu *g, GpuGraph *m, int draft_k, int ink_passes) { (void)g; (void)m; (void)draft_k; (void)ink_passes; return -1; }
void gpu_self_draft_end(Gpu *g, GpuGraph *m) { (void)g; (void)m; }
void gpu_replay_stats(const Gpu *g, long *runs, long *replayed, long *recorded) { (void)g; *runs = *replayed = *recorded = 0; }
int gpu_po(const Gpu *g) { (void)g; return 0; }
void gpu_po_set(Gpu *g, int on) { (void)g; (void)on; }
void gpu_po_sync(Gpu *g, GpuGraph *m, int wr, int T) { (void)g; (void)m; (void)wr; (void)T; }
void gpu_print_caps(FILE *f) { (void)f; }
