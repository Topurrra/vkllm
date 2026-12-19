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
void projection_cpu(const Projection *p,const volatile sig_atomic_t *stop);
int projection_check(const Projection *p);
int projection_finish(const Projection *p,const float *bias);
