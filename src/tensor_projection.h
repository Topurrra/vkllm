#pragma once
#include <stddef.h>
#include <signal.h>

/* Borrowed contiguous W[out,in]. Only plain F32 and IEEE half rows qualify.
   The caller keeps W, X, Y and optional bias live until the work finishes.
   No mapping ownership, implicit upload permission or packed-file layout. */
typedef struct {
    const void *data;
    size_t bytes, row_bytes;
    int half;
} ProjectionWeights;

/* Y = X W^T. X[rows,in] and Y[rows,out] are contiguous F32 spans.
   Bias and finite-value validation follow the product. */
typedef struct {
    ProjectionWeights w;
    const float *x;
    float *y;
    int rows, in, out;
} Projection;
typedef enum {
    PROJECTION_OK=0, PROJECTION_INVALID=-1,
    PROJECTION_NONFINITE=-2, PROJECTION_CANCELLED=-3,
    PROJECTION_MISMATCH=-4
} ProjectionStatus;
/* Bind before dispatch. A failed bind leaves no usable view. With raw F32
   arrays the caller guarantees the allocation lengths implied by the shape.
   Use the explicit byte span for mapped or mixed-precision weights. */
ProjectionStatus projection_bind(Projection *p,const void *w,size_t weight_bytes,int half,
                                 const float *x,float *y,int rows,int in,int out);
ProjectionStatus projection_bind_f32(Projection *p,const float *w,const float *x,float *y,
                                     int rows,int in,int out);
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
