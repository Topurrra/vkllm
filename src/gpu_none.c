/* Stub GPU backend for builds without Vulkan support. */
#include "gpu.h"
#include <stddef.h>
Gpu *gpu_open(int device) { (void)device; return NULL; }
const char *gpu_name(const Gpu *g) { (void)g; return "none"; }
int gpu_plan(Gpu *g, Model *m, int want, int want_experts, int want_cache_mb) { (void)g; (void)m; (void)want; (void)want_experts; (void)want_cache_mb; return 0; }
void gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions) { (void)g; *wait_ms = *cpu_ms = *cache_hit_pct = 0; *syncs = *promotions = 0; }
void gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap) { (void)g; *xp_layers = *streamed = *gpu_uses = *cpu_uses = *refilled = 0; *kv_cap = 0; }
void gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial) { (void)g; (void)prefill; (void)refill; (void)kv_initial; }
int gpu_upload(Gpu *g, Model *m, int first, int last) { (void)g; (void)m; (void)first; (void)last; return -1; }
void gpu_run_layers(Gpu *g, Model *m, int first, int last, int T) { (void)g; (void)m; (void)first; (void)last; (void)T; }
void gpu_restore_state(Gpu *g, int layer, int snap) { (void)g; (void)layer; (void)snap; }
void gpu_reset(Gpu *g) { (void)g; }
void gpu_close(Gpu *g) { (void)g; }
int gpu_list(void) { return 0; }
int gpu_ink_setup(Gpu *g, Model *m, int want_cache_mb) { (void)g; (void)m; (void)want_cache_mb; return -1; }
void gpu_ink_forward(Gpu *g, Model *m, int T, const float *cur0, const float *tau, int rows, int stop_after, float *out) { (void)g; (void)m; (void)T; (void)cur0; (void)tau; (void)rows; (void)stop_after; (void)out; }
void gpu_ink_reset(Gpu *g) { (void)g; }
int gpu_state_layer(Gpu *g, Model *m, int layer, int wr, int pos, gpu_io_fn io, void *ud) { (void)g; (void)m; (void)layer; (void)wr; (void)pos; (void)io; (void)ud; return -1; }
void gpu_state_done(Gpu *g) { (void)g; }
int gpu_probe(int device, GpuInfo *out) { (void)device; (void)out; return 0; }
uint64_t gpu_usable_bytes(const Gpu *g) { (void)g; return 0; }
