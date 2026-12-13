/* Optional GPU backend (Vulkan compute). The last N decoder layers can run on the GPU;
   everything else stays on the CPU. Built without a GPU backend, these are stubs. */
#pragma once
#include "model.h"

typedef struct Gpu Gpu;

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
const char *gpu_name(const Gpu *g);
/* How many trailing layers to offload (want < 0: as many as fit in GPU memory). */
int   gpu_plan(Gpu *g, Model *m, int want, int want_experts, int want_cache_mb);
/* MoE prompt and memory features, before gpu_plan: prefill = run a prompt chunk's experts grouped on the GPU,
   refill = fill the hot-expert cache with the prompt's experts before decoding, kv_initial = positions the key/value
   cache starts with (it grows; 0 = the whole context at once) */
void  gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial);
/* since the last call: prompt chunk layers run grouped, experts streamed in for them, their expert uses on the GPU /
   CPU, experts put into the cache from prompts; kv_cap: positions the key/value cache holds now */
void  gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap);
/* ms spent waiting for the GPU / computing routed experts on the CPU, and CPU round trips, since the last call */
void  gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions);
int   gpu_upload(Gpu *g, Model *m, int first, int last);   /* 0 on success */
/* Runs layers [first, last) on the T rows of the residual stream m->H (in place). */
void  gpu_run_layers(Gpu *g, Model *m, int first, int last, int T);
void  gpu_restore_state(Gpu *g, int layer, int snap);      /* undo for speculative decoding */
void  gpu_reset(Gpu *g);
void  gpu_close(Gpu *g);
/* Conversation state of one layer on the GPU, for snapshots: wr = 1 copies the first `pos` positions' KV cache / the convolution
   ring and the recurrent state out through io(ud, buf, n, 1), wr = 0 reads them back through io(ud, buf, n, 0). Returns 0 on
   success. gpu_state_done after the last layer of a restore. */
typedef int (*gpu_io_fn)(void *ud, void *buf, size_t n, int wr);
int   gpu_state_layer(Gpu *g, Model *m, int layer, int wr, int pos, gpu_io_fn io, void *ud);
void  gpu_state_done(Gpu *g);
/* Inkling-2: all layer visits on the GPU (see the end of gpu_vk.c). setup returns 0 on success. */
int   gpu_ink_setup(Gpu *g, Model *m, int want_cache_mb);
void  gpu_ink_forward(Gpu *g, Model *m, int T, const float *cur0, const float *tau, int rows, int stop_after, float *out);
void  gpu_ink_reset(Gpu *g);
/* Lists GPUs to stderr; returns how many were found. */
int   gpu_list(void);
