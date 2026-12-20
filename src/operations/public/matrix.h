#pragma once
#include "core/public/weight_layout.h"

/* Y[t] = W * X[t] for T rows, on all threads (used by the vision encoder). */
void   model_matmul(const QMat *W, const float *X, int T, float *Y);
