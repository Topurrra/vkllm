/* Math kernels for x86-64 CPUs with AVX2 + FMA + F16C (Intel Haswell / AMD Zen and newer). */
#pragma once
#include "core/public/weight_layout.h"
#include "operations/public/vector_math.h"

extern const int8_t IQ4NL_VALUES[16];
/* Preserve the standalone kernel ABI. Readers can use weight_row_bytes
   directly without linking a CPU backend. */
size_t qmat_row_bytes(int type, int cols);

/* ask the CPU to start loading n bytes at p into cache */
#if defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#include <intrin.h>
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) __prefetch((const char *)p + o); }
#elif defined(_MSC_VER)
#include <xmmintrin.h>
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) _mm_prefetch((const char *)p + o, _MM_HINT_T0); }
#else
static inline void prefetch_lines(const void *p, size_t n) { for (size_t o = 0; o < n; o += 64) __builtin_prefetch((const char *)p + o, 0, 3); }
#endif

extern float g_f16_table[65536];
void kernels_init(void);
/* the instruction set the row kernel uses (e.g. "AVX2 + AVX-VNNI") */
const char *kernels_isa(void);
/* NULL if this CPU can run the kernels, else a message saying what is missing. */
const char *kernels_cpu_check(void);
static inline float f16_to_f32(uint16_t h) { return g_f16_table[h]; }
uint16_t f32_to_f16(float f);

/* Quantize one activation row to int8 blocks of 32 values. d gets XD_ROW(n/32) floats: the
   blocks' scales, then the sums of each block's int8 values. The int8 values are stored in
   an order of the CPU's own (see kernels_x86.c); only the kernels read them. */
void quantize_row_q8(const float *x, int8_t *q, float *d, int n);
#define XD_ROW(nb) (2 * (size_t)(nb))

/* Independent, default-off Wave 9 candidates; no packed format changes. */
#if (defined(__x86_64__) || defined(_M_X64)) && (VKLLM_EXPERIMENT_Q8_PACK_GROUP || VKLLM_EXPERIMENT_Q8_PACK_DECODE)
#define KERNEL_Q8_PACK_GROUP 1
void quantize_row_q8_grouped(const float *x, int8_t *q, float *d, int n);
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_PREFILL8
#define KERNEL_RP4_Q4_PREFILL8 1
int kernels_rp4_q4_prefill8_available(void); /* active ISA is baseline AVX2 */
void dot_rows4_q4_prefill8(const QMat *W, int64_t r, const int8_t *xq, const float *xd, float *out); /* four RP-Q4 rows x eight tokens */
#endif
/* where quantize_row_q8 stored value i of an n-value row (for tests and checks) */
size_t xq_pos(int n, int i);
/* quantize one weight row to the Q2 format (out: qmat_row_bytes(WT_Q2, n) bytes) */
void quantize_row_q2(const float *x, int n, uint8_t *out);
/* Rough scores for the two-step word scoring: res[t] = dot(Q2 row, x_t) for nt (1..8)
   activation rows quantized as for dot_rows (row t at xq + t*cols, xd + t*XD_ROW(nb)). */
void q2_dot(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res);
/* like q2_dot for 4 contiguous rows (row + i*row_bytes for i = 0..3): res[i * nt + t] = dot(Q2 row i, x_t);
   the row bytes are the WT_Q2 layout q2_dot reads (scales, then the 2-bit stream) */
void q2_dot4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res);
/* Input skipping (column pass): W holds one row per input of a layer (the layer's weights
   stored column by column). For t < nt: y[t*ys + o] += sum over i < n of
   c[t*cs + i] * (row idx[i] of W)[o], for the outputs o of blocks b0..b1-1 (32 each).
   Rows: Q8, Q4 or F32. */
void cols_accum(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1);
/* out[t] = dot(W row r, x_t) for nt (1..4) activation rows */
void dot_rows(const QMat *W, int64_t r, int nt, const float *xf, int xf_stride,
              const int8_t *xq, const float *xd, int x_cols, float *res);
/* out[i * nt + t] = dot(W row r+i, x_t) for i = 0..3, nt (1..4) activation rows;
   requires r + 4 <= W->rows. x86: Q8 / Q4 / IQ4_NL / KF4 rows via the 4-row kernel;
   other types and other CPUs fall back to dot_rows one row at a time. */
void dot_rows4(const QMat *W, int64_t r, int nt, const float *xf, int xf_stride,
               const int8_t *xq, const float *xd, int x_cols, float *res);
/* unpack one row of W into floats */
void dequant_row(const QMat *W, int64_t r, float *out);
/* test hook: the plain C row kernel for Q3 / Q2A (type WT_Q3 / WT_Q2A) */
void dot_asym_reference(const uint8_t *row, int type, int cols, int nt, const int8_t *xq, const float *xd, float *res);
void dot_iq4nl_reference(const uint8_t *row, int cols, int nt, const int8_t *xq, const float *xd, float *res);
void dequant_row_raw(int type, const uint8_t *row, int cols, float *out);

/* Gated delta rule, one step for one value head (state S is dk x dv, row = key index):
   S = decay*S;  delta = beta*(v - S^T k);  S += k delta^T;  out = S^T q */
void gated_delta_step(float *S, const float *q, const float *k, const float *v,
                      float decay, float beta, float *out, int dk, int dv);
/* Task 4.7.2: one fused DeltaNet state step for the 128x128 heads (dk = dv = 128):
   sk_j = sum_i S[i*dv+j] k[i];  S[i*dv+j] = g S[i*dv+j] + k[i] beta (v[j] - g sk_j);
   out[j] = sum_i q[i] S[i*dv+j]  - the g scaling is folded into the delta and the update
   (algebraically: S = g S, S += k (x) beta (v - sk), out = S^T q). x86: one AVX2 FMA reduction
   pass over S plus two 64-column update sweeps; the per-column accumulation is i-ascending like
   the scalar loop, FMA replaces the two-round mul+add, so the result is bit-identical to
   gated_delta_step's vector path and within ~1 ulp of its scalar loop. Other shapes and other
   CPUs route to gated_delta_step. */
void deltanet_step_f32(float *S, int dk, int dv, float g, float beta,
                       const float *k, const float *v, const float *q, float *out);

/* Key/value row storage is described in core/public/weight_layout.h. */
void  kv_store(int type, uint8_t *row, const float *src, int hd);
float kv_dot(int type, const float *q, const uint8_t *row, int hd);
void  kv_axpy(int type, float *y, float a, const uint8_t *row, int hd);

/* Two independent operations on the SAME packed Q8 row (one position/KV head).
   hd >= 0; queries/destinations have hd floats, out has two floats. The read-only
   queries may alias each other. Writable ranges must not overlap each other, the
   packed row or any input. No caller scratch, heap allocation or SIMD alignment.
   Use the existing Q8 row format/widths above. With hd > 0 divisible by 64,
   AVX2/FMA/F16C reuses each block's stored half scale and signed values, with
   the single-dot reduction order and single-AXPY dequantize-then-FMA order.
   Other widths, portable and forced-reference builds call the two single ops:
   only whole encoded blocks of 32 count; an unencoded final partial block
   contributes zero to dot and leaves that part of y untouched. hd=0 gives
   two zero dots / no updates. Fallback scratch is bounded as in kv_dot/kv_axpy. */
void kv_q8_dot2(const float *q0, const float *q1, const uint8_t *row, int hd, float out[2]);
void kv_q8_axpy2(float *y0, float a0, float *y1, float a1, const uint8_t *row, int hd);

#if defined(__x86_64__) || defined(_M_X64)
/* Internal, full Q8 blocks only. The normal x86 startup gate checks AVX2/FMA/F16C.
   Define VKLLM_KV_Q8_REFERENCE when compiling kernels.c to use the unfused reference. */
float kv_q8_dot_x86(const float *q, const uint8_t *row, int nb);
void  kv_q8_axpy_x86(float *y, float a, const uint8_t *row, int nb);
void  kv_q8_dot2_x86(const float *q0, const float *q1, const uint8_t *row, int nb, float out[2]);
void  kv_q8_axpy2_x86(float *y0, float a0, float *y1, float a1, const uint8_t *row, int nb);
#endif
