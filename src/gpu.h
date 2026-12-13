/* Optional GPU backend (Vulkan compute). The last N decoder layers can run on the GPU;
   everything else stays on the CPU. Built without a GPU backend, these are stubs. */
#pragma once
#include "model.h"

typedef struct Gpu Gpu;

Gpu  *gpu_open(int device);                 /* NULL if no usable GPU (or no GPU support built in) */
const char *gpu_name(const Gpu *g);
/* How many trailing layers to offload (want < 0: as many as fit in GPU memory). */
int   gpu_plan(Gpu *g, Model *m, int want, int want_experts, int want_cache_mb);
/* ms spent waiting for the GPU / computing routed experts on the CPU, and CPU round trips, since the last call */
void  gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions);
int   gpu_upload(Gpu *g, Model *m, int first, int last);   /* 0 on success */
/* Runs layers [first, last) on the T rows of the residual stream m->H (in place). */
void  gpu_run_layers(Gpu *g, Model *m, int first, int last, int T);
void  gpu_restore_state(Gpu *g, int layer, int snap);      /* undo for speculative decoding */
void  gpu_reset(Gpu *g);
void  gpu_close(Gpu *g);
/* Inkling-2: all layer visits on the GPU (see the end of gpu_vk.c). setup returns 0 on success. */
int   gpu_ink_setup(Gpu *g, Model *m, int want_cache_mb);
void  gpu_ink_forward(Gpu *g, Model *m, int T, const float *cur0, const float *tau, int rows, int stop_after, float *out);
void  gpu_ink_reset(Gpu *g);
/* Lists GPUs to stderr; returns how many were found. */
int   gpu_list(void);
