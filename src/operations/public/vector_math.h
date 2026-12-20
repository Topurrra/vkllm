/* Synchronous host operations on caller-owned contiguous vectors.
   Strides are in elements. The linked CPU implementation owns ISA
   selection. No backend handles or model layouts cross this interface. */
#pragma once
#include <stdint.h>

float dot_f32(const float *a, const float *b, int n);
/* out[i] = dot(a + i*stride, x) for i = 0..3 */
void  dot4_f32(const float *a, int stride, const float *x, int n, float *out);
/* out[t*ostride + i] = dot(a + i*stride, x + t*xstride) for i = 0..3, t = 0..2 */
void  dot4x3_f32(const float *a, int stride, const float *x, int xstride, int n, float *out, int ostride);
void  axpy_f32(float *y, float a, const float *x, int n);              /* y += a*x */
void  rmsnorm(float *out, const float *x, const float *w, int n, float eps, int one_plus_w);
float sum_sq(const float *x, int n);

float dot_f32_f16(const float *a, const uint16_t *b, int n);
void  axpy_f16(float *y, float a, const uint16_t *x, int n);
void  store_f16(uint16_t *dst, const float *src, int n);
