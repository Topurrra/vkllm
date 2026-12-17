/* Stub GPU backend for builds without Vulkan support. */
#include "gpu.h"
#include <stddef.h>
#include <stdio.h>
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
const char *gpu_name(const Gpu *g) { (void)g; return "none"; }
int gpu_plan(Gpu *g, Model *m, int want, int want_experts, int want_cache_mb) { (void)g; (void)m; (void)want; (void)want_experts; (void)want_cache_mb; return 0; }
void gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions) { (void)g; *wait_ms = *cpu_ms = *cache_hit_pct = 0; *syncs = *promotions = 0; }
void gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap) { (void)g; *xp_layers = *streamed = *gpu_uses = *cpu_uses = *refilled = 0; *kv_cap = 0; }
void gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial) { (void)g; (void)prefill; (void)refill; (void)kv_initial; }
void gpu_moe_min(Gpu *g, int min_rows) { (void)g; (void)min_rows; }
int gpu_upload(Gpu *g, Model *m, int first, int last) { (void)g; (void)m; (void)first; (void)last; return -1; }
void gpu_run_layers(Gpu *g, Model *m, int first, int last, int T, int verify) { (void)g; (void)m; (void)first; (void)last; (void)T; (void)verify; }
void gpu_restore_state(Gpu *g, int layer, int snap) { (void)g; (void)layer; (void)snap; }
void gpu_reset(Gpu *g) { (void)g; }
void gpu_close(Gpu *g) { (void)g; }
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
int gpu_ink_setup(Gpu *g, Model *m, int want_cache_mb) { (void)g; (void)m; (void)want_cache_mb; return -1; }
void gpu_ink_forward(Gpu *g, Model *m, int T, const float *cur0, const float *tau, int rows, int stop_after, float *out) { (void)g; (void)m; (void)T; (void)cur0; (void)tau; (void)rows; (void)stop_after; (void)out; }
void gpu_ink_reset(Gpu *g) { (void)g; }
int gpu_state_layer(Gpu *g, Model *m, int layer, int wr, int pos, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)layer; (void)wr; (void)pos; (void)io; (void)ud; return -1; }
void gpu_state_done(Gpu *g) { (void)g; }
int gpu_probe(int device, GpuInfo *out) { (void)device; (void)out; return 0; }
uint64_t gpu_usable_bytes(const Gpu *g) { (void)g; return 0; }
uint64_t gpu_df_bytes(const Model *m) { (void)m; return 0; }
void gpu_df_want(Gpu *g, Model *m, int force) { (void)g; (void)m; (void)force; }
int gpu_df_setup(Gpu *g, Model *m) { (void)g; (void)m; return -1; }
void gpu_df_run(Gpu *g, Model *m, int crow, int cslot0, int cT, int drow, int R, int p0, const float *x, float *out) { (void)g; (void)m; (void)crow; (void)cslot0; (void)cT; (void)drow; (void)R; (void)p0; (void)x; (void)out; }
int gpu_df_state(Gpu *g, Model *m, int wr, int rows, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)wr; (void)rows; (void)io; (void)ud; return -1; }
int gpu_head_setup(Gpu *g, Model *m, int verbose) { (void)g; (void)m; (void)verbose; return -1; }
int gpu_head_on(const Gpu *g) { (void)g; return 0; }
void gpu_head_request(Gpu *g, const GpuHeadReq *r) { (void)g; (void)r; }
int gpu_head_served(const Gpu *g) { (void)g; return 0; }
void gpu_head_seen(Gpu *g, int id) { (void)g; (void)id; }
void gpu_head_free(Gpu *g) { (void)g; }
void gpu_df_pick(Gpu *g, int *ids) { (void)g; (void)ids; }
void gpu_set_replay(Gpu *g, int on) { (void)g; (void)on; }
void gpu_replay_stats(const Gpu *g, long *runs, long *replayed, long *recorded) { (void)g; *runs = *replayed = *recorded = 0; }
int gpu_po(const Gpu *g) { (void)g; return 0; }
void gpu_po_set(Gpu *g, int on) { (void)g; (void)on; }
void gpu_po_sync(Gpu *g, Model *m, int wr, int T) { (void)g; (void)m; (void)wr; (void)T; }
void gpu_print_caps(FILE *f) { (void)f; }
