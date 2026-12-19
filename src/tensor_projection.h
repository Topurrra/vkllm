#pragma once
#include "v5_tensors.h"
#include <signal.h>

/* Y = X W^T, with separate bias and finite-value validation. The caller
   validates shapes, lifetimes and nonoverlap, and owns GPU retry policy. */
typedef struct {
    const V5Tensor *w;
    const float *x;
    float *y;
    int rows, in, out;
} Projection;
typedef enum {
    PROJECTION_OK=0, PROJECTION_INVALID=-1,
    PROJECTION_NONFINITE=-2, PROJECTION_CANCELLED=-3,
    PROJECTION_MISMATCH=-4
} ProjectionStatus;
/* Shared checked shape/byte contract for dense F32 outputs and weights. */
ProjectionStatus projection_f32_bytes(int rows,int in,int out,size_t *weight_bytes,size_t *output_bytes);
ProjectionStatus projection_f32_result(const float *y,int rows,int out,const volatile sig_atomic_t *stop);
ProjectionStatus projection_f32_compare(const float *reference,const float *actual,size_t count,
                                        float absolute_tolerance,float relative_tolerance);
/* Callback form for runtimes whose cancellation state is not a signal flag. */
ProjectionStatus projection_cpu_cancel(const Projection *p,int (*cancel)(void *),void *ctx);
ProjectionStatus projection_cpu(const Projection *p,const volatile sig_atomic_t *stop);
int projection_check(const Projection *p);
int projection_finish(const Projection *p,const float *bias);
