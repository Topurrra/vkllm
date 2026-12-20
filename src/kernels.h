/* Math kernels for x86-64 CPUs with AVX2 + FMA + F16C (Intel Haswell / AMD Zen and newer). */
#pragma once
#include "operations/public/cpu_caps.h"
#include "operations/public/quant_math.h"
#include "memory/public/prefetch.h"
#if defined(__x86_64__) || defined(_M_X64)
/* Internal, full Q8 blocks only. The normal x86 startup gate checks AVX2/FMA/F16C.
   Define VKLLM_KV_Q8_REFERENCE when compiling kernels.c to use the unfused reference. */
float kv_q8_dot_x86(const float *q, const uint8_t *row, int nb);
void  kv_q8_axpy_x86(float *y, float a, const uint8_t *row, int nb);
void  kv_q8_dot2_x86(const float *q0, const float *q1, const uint8_t *row, int nb, float out[2]);
void  kv_q8_axpy2_x86(float *y0, float a0, float *y1, float a1, const uint8_t *row, int nb);
#endif
