/* Pure operations module for native C23 TinyASR:
 * - Work-thresholded parallel execution helper (tasr_exec_run)
 * - Packed FP32 GEMM (NR=16 panels, AVX2+FMA 6x16 / ARM64 NEON 5x16 / scalar)
 * - Group-quantized INT4/INT8 GEMM with dynamic symmetric INT8 activation quantization
 *   (AVX512-VNNI / AVX-VNNI / AVX2 / ARM64 DotProd / ARM64 NEON / scalar)
 * - Per-row INT8 x FP32 GEMM (TasrQuantF) & TasrLinear dispatch
 * - Attention QK / WV matmuls
 * - Fast branch-free math, activations (sigmoid, GELU, swash, swoosh_l/r, silu, softmax),
 *   layer norm, depthwise taps, grouped-4 decoder conv
 * - 80-bin Kaldi log-mel Fbank (512-pt real FFT) & 400-pt Whisper log-mel spectrogram
 * - Runtime kernel self-test verifying active SIMD paths vs portable reference
 *
 * Depends ONLY on standard C + arch SIMD headers + operations/public/tinyasr_kernels.h
 * + operations/public/cpu_caps.h + platform.h.
 */

#include "operations/public/tinyasr_kernels.h"
#include "operations/public/cpu_caps.h"
#include "platform.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define TASR_ARCH_X64 1
#include <immintrin.h>
#else
#define TASR_ARCH_X64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define TASR_ARCH_ARM64 1
#include <arm_neon.h>
#else
#define TASR_ARCH_ARM64 0
#endif

#if TASR_ARCH_X64 && (defined(__clang__) || defined(__GNUC__))
#define TASR_X64_TARGET_ATTRS 1
#define TASR_ATTR_AVX2       __attribute__((target("avx2,fma")))
#define TASR_ATTR_AVXVNNI    __attribute__((target("avx2,fma,avxvnni")))
#define TASR_ATTR_AVX512VNNI __attribute__((target("avx2,fma,avx512vl,avx512vnni")))
#else
#define TASR_X64_TARGET_ATTRS 0
#define TASR_ATTR_AVX2
#define TASR_ATTR_AVXVNNI
#define TASR_ATTR_AVX512VNNI
#endif

static const double TASR_PI = 3.14159265358979323846;

/* -------------------------------------------------------------------------
 * Parallel Execution Helper
 * ------------------------------------------------------------------------- */

void tasr_exec_run(const TasrExec *ex, size_t count, size_t work, TasrTaskFn fn, void *ctx) {
    if (!fn || count == 0) return;
    if (ex && ex->par && !ex->serial && ex->threads > 1 && count > 1 && work >= 16384u) {
        ex->par(ex->user, count, fn, ctx);
        return;
    }
    for (size_t i = 0; i < count; i++) {
        fn(ctx, i);
    }
}

/* -------------------------------------------------------------------------
 * Runtime CPU Feature Queries (cached once)
 * ------------------------------------------------------------------------- */

#if TASR_ARCH_X64
static int tasr_has_avx2(void) {
    static int cached = -1;
    if (cached < 0) cached = cpu_has_avx2_fma_f16c() ? 1 : 0;
    return cached;
}

static int tasr_vnni_mode(void) {
    static int cached = -1;
    if (cached < 0) cached = cpu_x86_vnni(); /* 0=none, 1=AVX-VNNI, 2=AVX512-VNNI */
    return cached;
}
#endif

#if TASR_ARCH_ARM64 && defined(__ARM_FEATURE_DOTPROD)
static int tasr_has_dotprod(void) {
    static int cached = -1;
    if (cached < 0) cached = cpu_has_arm_dotprod() ? 1 : 0;
    return cached;
}
#endif

/* -------------------------------------------------------------------------
 * Fast Branch-Free Math Primitives (exact match to tinyasr kernels.rs)
 * ------------------------------------------------------------------------- */

float tasr_exp(float x) {
    float t = x * 1.4426950408889634f; /* LOG2_E */
    if (t < -126.0f) t = -126.0f;
    if (t > 126.0f) t = 126.0f;
    float i = floorf(t);
    float f = t - i;
    float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.05550411f +
              f * (0.009618129f + f * 0.001333355f))));
    uint32_t bits = (uint32_t)((int32_t)i + 127) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return scale * p;
}

float tasr_ln(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof(b));
    int32_t diff = (int32_t)(b - 0x3f3504f3u);
    int32_t e = (diff < 0) ? ~((~diff) >> 23) : (diff >> 23);
    uint32_t mb = b - ((uint32_t)e << 23);
    float m;
    memcpy(&m, &mb, sizeof(m));
    float s = (m - 1.0f) / (m + 1.0f);
    float z = s * s;
    float p = 2.0f + z * (0.6666667f + z * (0.4f + z * (0.2857143f +
              z * (0.2222222f + z * 0.1818182f))));
    return (float)e * 0.6931471805599453f + s * p;
}

float tasr_sigmoid(float x) {
    return 1.0f / (1.0f + tasr_exp(-x));
}

float tasr_tanh(float x) {
    return 1.0f - 2.0f / (tasr_exp(2.0f * x) + 1.0f);
}

static inline float tasr_softplus(float x) {
    float pos = (x > 0.0f) ? x : 0.0f;
    return pos + tasr_ln(1.0f + tasr_exp(-fabsf(x)));
}

/* -------------------------------------------------------------------------
 * SIMD Vectorized Activations & Reductions
 * ------------------------------------------------------------------------- */

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static inline __m256 tasr_exp_avx2(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 lo = _mm256_set1_ps(-126.0f);
    const __m256 hi = _mm256_set1_ps(126.0f);
    __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, log2e), lo), hi);
    __m256 iv = _mm256_floor_ps(t);
    __m256 f = _mm256_sub_ps(t, iv);
    __m256 p = _mm256_set1_ps(0.001333355f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550411f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931472f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    __m256i ei = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(iv), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(_mm256_castsi256_ps(ei), p);
}

TASR_ATTR_AVX2
static inline float tasr_hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

TASR_ATTR_AVX2
static void tasr_logistic_avx2(float *x, size_t n, int mul_x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = tasr_exp_avx2(_mm256_xor_ps(v, neg));
        __m256 num = mul_x ? v : one;
        _mm256_storeu_ps(x + i, _mm256_div_ps(num, _mm256_add_ps(one, e)));
    }
    for (; i < n; i++) {
        float v = x[i];
        x[i] = mul_x ? (v * tasr_sigmoid(v)) : tasr_sigmoid(v);
    }
}

TASR_ATTR_AVX2
static void tasr_gelu_avx2(float *x, size_t n) {
    const __m256 inv_s2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 p_c = _mm256_set1_ps(0.3275911f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 z = _mm256_mul_ps(xv, inv_s2);
        __m256 az = _mm256_andnot_ps(sign_mask, z);
        __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p_c, az, one));
        __m256 e = tasr_exp_avx2(_mm256_xor_ps(_mm256_mul_ps(z, z), sign_mask));
        __m256 q = _mm256_set1_ps(1.0614054f);
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(-1.453152f));
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.4214137f));
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(-0.28449674f));
        q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(0.2548296f));
        __m256 erf = _mm256_fnmadd_ps(_mm256_mul_ps(t, q), e, one);
        __m256 serf = _mm256_xor_ps(erf, _mm256_and_ps(z, sign_mask));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(half, xv), _mm256_add_ps(one, serf)));
    }
    for (; i < n; i++) {
        float v = x[i];
        float z = v * 0.7071067811865475244f;
        float t = 1.0f / (1.0f + 0.3275911f * fabsf(z));
        float poly = t * (0.2548296f + t * (-0.28449674f + t * (1.4214137f +
                     t * (-1.453152f + t * 1.0614054f))));
        float erf = 1.0f - poly * tasr_exp(-z * z);
        x[i] = 0.5f * v * (1.0f + (z < 0.0f ? -erf : erf));
    }
}

TASR_ATTR_AVX2
static void tasr_swoosh_affine_avx2(float *x, size_t n, float a, float b, float shift, float c) {
    const __m256 va = _mm256_set1_ps(a);
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 vnshift = _mm256_set1_ps(-shift);
    const __m256 vnc = _mm256_set1_ps(-c);
    const __m256 v008 = _mm256_set1_ps(0.08f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 y = _mm256_fmadd_ps(vb, v, vnshift);
        __m256 nay = _mm256_or_ps(y, sign_mask); /* -|y| */
        __m256 e = tasr_exp_avx2(nay);
        /* ln(1 + e) minimax polynomial for e in [0, 1], exact match to kernels.rs NEON */
        __m256 q = _mm256_set1_ps(-0.0064526126f);
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(0.03608452f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(-0.09532249f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(0.16764785f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(-0.24073076f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(0.33179826f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(-0.49987406f));
        q = _mm256_fmadd_ps(q, e, _mm256_set1_ps(0.9999964f));
        __m256 sp = _mm256_fmadd_ps(e, q, _mm256_max_ps(y, zero));
        __m256 r = _mm256_fnmadd_ps(v008, v, _mm256_fmadd_ps(va, sp, vnc));
        _mm256_storeu_ps(x + i, r);
    }
    for (; i < n; i++) {
        float v = x[i];
        float y = b * v - shift;
        x[i] = a * tasr_softplus(y) - 0.08f * v - c;
    }
}

TASR_ATTR_AVX2
static float tasr_sum_sq_avx2(const float *x, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_loadu_ps(x + i);
        __m256 a1 = _mm256_loadu_ps(x + i + 8);
        s0 = _mm256_fmadd_ps(a0, a0, s0);
        s1 = _mm256_fmadd_ps(a1, a1, s1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a0 = _mm256_loadu_ps(x + i);
        s0 = _mm256_fmadd_ps(a0, a0, s0);
    }
    float sum = tasr_hsum_avx2(_mm256_add_ps(s0, s1));
    for (; i < n; i++) sum += x[i] * x[i];
    return sum;
}

TASR_ATTR_AVX2
static float tasr_sum_diff_sq_avx2(const float *x, const float *b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
    }
    float sum = tasr_hsum_avx2(_mm256_add_ps(s0, s1));
    for (; i < n; i++) {
        float d = x[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#endif

#if TASR_ARCH_ARM64
static inline float32x4_t tasr_exp_neon(float32x4_t x) {
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t lo = vdupq_n_f32(-126.0f);
    const float32x4_t hi = vdupq_n_f32(126.0f);
    float32x4_t t = vmaxq_f32(vminq_f32(vmulq_f32(x, log2e), hi), lo);
    float32x4_t iv = vrndmq_f32(t);
    float32x4_t f = vsubq_f32(t, iv);
    float32x4_t p = vdupq_n_f32(0.001333355f);
    p = vfmaq_f32(vdupq_n_f32(0.009618129f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.05550411f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.2402265f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.6931472f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
    int32x4_t ei = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(iv), vdupq_n_s32(127)), 23);
    return vmulq_f32(vreinterpretq_f32_s32(ei), p);
}

static void tasr_logistic_neon(float *x, size_t n, int mul_x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t e = tasr_exp_neon(vnegq_f32(v));
        float32x4_t num = mul_x ? v : one;
        vst1q_f32(x + i, vdivq_f32(num, vaddq_f32(one, e)));
    }
    for (; i < n; i++) {
        float v = x[i];
        x[i] = mul_x ? (v * tasr_sigmoid(v)) : tasr_sigmoid(v);
    }
}

static void tasr_gelu_neon(float *x, size_t n) {
    const float32x4_t inv_s2 = vdupq_n_f32(0.7071067811865475244f);
    const float32x4_t p_c = vdupq_n_f32(0.3275911f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t z = vmulq_f32(xv, inv_s2);
        float32x4_t az = vabsq_f32(z);
        float32x4_t t = vdivq_f32(one, vfmaq_f32(one, p_c, az));
        float32x4_t e = tasr_exp_neon(vnegq_f32(vmulq_f32(z, z)));
        float32x4_t q = vdupq_n_f32(1.0614054f);
        q = vfmaq_f32(vdupq_n_f32(-1.453152f), q, t);
        q = vfmaq_f32(vdupq_n_f32(1.4214137f), q, t);
        q = vfmaq_f32(vdupq_n_f32(-0.28449674f), q, t);
        q = vfmaq_f32(vdupq_n_f32(0.2548296f), q, t);
        float32x4_t erf = vfmsq_f32(one, vmulq_f32(t, q), e);
        float32x4_t serf = vreinterpretq_f32_u32(
            veorq_u32(vreinterpretq_u32_f32(erf), vandq_u32(vreinterpretq_u32_f32(z), sign_mask)));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(half, xv), vaddq_f32(one, serf)));
    }
    for (; i < n; i++) {
        float v = x[i];
        float z = v * 0.7071067811865475244f;
        float t = 1.0f / (1.0f + 0.3275911f * fabsf(z));
        float poly = t * (0.2548296f + t * (-0.28449674f + t * (1.4214137f +
                     t * (-1.453152f + t * 1.0614054f))));
        float erf = 1.0f - poly * tasr_exp(-z * z);
        x[i] = 0.5f * v * (1.0f + (z < 0.0f ? -erf : erf));
    }
}

static void tasr_swoosh_affine_neon(float *x, size_t n, float a, float b, float shift, float c) {
    const float32x4_t va = vdupq_n_f32(a);
    const float32x4_t vb = vdupq_n_f32(b);
    const float32x4_t vnshift = vdupq_n_f32(-shift);
    const float32x4_t vnc = vdupq_n_f32(-c);
    const float32x4_t v008 = vdupq_n_f32(0.08f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t y = vfmaq_f32(vnshift, v, vb);
        float32x4_t e = tasr_exp_neon(vnegq_f32(vabsq_f32(y)));
        float32x4_t q = vdupq_n_f32(-0.0064526126f);
        q = vfmaq_f32(vdupq_n_f32(0.03608452f), q, e);
        q = vfmaq_f32(vdupq_n_f32(-0.09532249f), q, e);
        q = vfmaq_f32(vdupq_n_f32(0.16764785f), q, e);
        q = vfmaq_f32(vdupq_n_f32(-0.24073076f), q, e);
        q = vfmaq_f32(vdupq_n_f32(0.33179826f), q, e);
        q = vfmaq_f32(vdupq_n_f32(-0.49987406f), q, e);
        q = vfmaq_f32(vdupq_n_f32(0.9999964f), q, e);
        float32x4_t sp = vfmaq_f32(vmaxq_f32(y, zero), e, q);
        vst1q_f32(x + i, vfmsq_f32(vfmaq_f32(vnc, va, sp), v008, v));
    }
    for (; i < n; i++) {
        float v = x[i];
        float y = b * v - shift;
        x[i] = a * tasr_softplus(y) - 0.08f * v - c;
    }
}
#endif

void tasr_sigmoid_inplace(float *x, size_t n) {
    if (!x || n == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_logistic_avx2(x, n, 0);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_logistic_neon(x, n, 0);
    return;
#endif
    for (size_t i = 0; i < n; i++) x[i] = tasr_sigmoid(x[i]);
}

void tasr_silu_inplace(float *x, size_t n) {
    if (!x || n == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_logistic_avx2(x, n, 1);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_logistic_neon(x, n, 1);
    return;
#endif
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = v * tasr_sigmoid(v);
    }
}

void tasr_gelu_inplace(float *x, size_t n) {
    if (!x || n == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_gelu_avx2(x, n);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_gelu_neon(x, n);
    return;
#endif
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        float z = v * 0.7071067811865475244f;
        float t = 1.0f / (1.0f + 0.3275911f * fabsf(z));
        float poly = t * (0.2548296f + t * (-0.28449674f + t * (1.4214137f +
                     t * (-1.453152f + t * 1.0614054f))));
        float erf = 1.0f - poly * tasr_exp(-z * z);
        x[i] = 0.5f * v * (1.0f + (z < 0.0f ? -erf : erf));
    }
}

static void tasr_swoosh_affine(float *x, size_t n, float a, float b, float shift, float c) {
    if (!x || n == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_swoosh_affine_avx2(x, n, a, b, shift, c);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_swoosh_affine_neon(x, n, a, b, shift, c);
    return;
#endif
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = a * tasr_softplus(b * v - shift) - 0.08f * v - c;
    }
}

void tasr_swash_inplace(float *x, size_t n) {
    tasr_swoosh_affine(x, n, 0.25f, 4.0f, 1.0f, 0.07831542f);
}

void tasr_swoosh_l_inplace(float *x, size_t n) {
    tasr_swoosh_affine(x, n, 1.0f, 1.0f, 4.0f, 0.035f);
}

void tasr_swoosh_r_inplace(float *x, size_t n) {
    tasr_swoosh_affine(x, n, 1.0f, 1.0f, 1.0f, 0.3132617f);
}

void tasr_softmax_inplace(float *x, size_t n) {
    if (!x || n == 0) return;
    float mx = -FLT_MAX;
    for (size_t i = 0; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float e = tasr_exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

float tasr_log_sum_exp(const float *x, size_t n, float max_val) {
    if (!x || n == 0) return max_val;
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) sum += tasr_exp(x[i] - max_val);
    return max_val + logf(sum);
}

float tasr_sum_sq(const float *x, size_t n) {
    if (!x || n == 0) return 0.0f;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) return tasr_sum_sq_avx2(x, n);
#elif TASR_ARCH_ARM64
    {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            float32x4_t a0 = vld1q_f32(x + i);
            float32x4_t a1 = vld1q_f32(x + i + 4);
            s0 = vfmaq_f32(s0, a0, a0);
            s1 = vfmaq_f32(s1, a1, a1);
        }
        float sum = vaddvq_f32(vaddq_f32(s0, s1));
        for (; i < n; i++) sum += x[i] * x[i];
        return sum;
    }
#endif
#if !TASR_ARCH_ARM64
    float acc[8] = { 0 };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int l = 0; l < 8; l++) acc[l] += x[i + (size_t)l] * x[i + (size_t)l];
    }
    float sum = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
    for (; i < n; i++) sum += x[i] * x[i];
    return sum;
#endif
}

float tasr_sum_diff_sq(const float *x, const float *b, size_t n) {
    if (!x || !b || n == 0) return 0.0f;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) return tasr_sum_diff_sq_avx2(x, b, n);
#elif TASR_ARCH_ARM64
    {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(x + i), vld1q_f32(b + i));
            float32x4_t d1 = vsubq_f32(vld1q_f32(x + i + 4), vld1q_f32(b + i + 4));
            s0 = vfmaq_f32(s0, d0, d0);
            s1 = vfmaq_f32(s1, d1, d1);
        }
        float sum = vaddvq_f32(vaddq_f32(s0, s1));
        for (; i < n; i++) {
            float d = x[i] - b[i];
            sum += d * d;
        }
        return sum;
    }
#endif
#if !TASR_ARCH_ARM64
    float acc[8] = { 0 };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int l = 0; l < 8; l++) {
            float d = x[i + (size_t)l] - b[i + (size_t)l];
            acc[l] += d * d;
        }
    }
    float sum = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
    for (; i < n; i++) {
        float d = x[i] - b[i];
        sum += d * d;
    }
    return sum;
#endif
}

void tasr_layer_norm_inplace(float *x, size_t n, const float *w, const float *b, float eps) {
    if (!x || n == 0) return;
    float inv_n = 1.0f / (float)n;
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) sum += x[i];
    float mean = sum * inv_n;
    float var = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / sqrtf(var * inv_n + eps);
    if (w && b) {
        for (size_t i = 0; i < n; i++) x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    } else if (w) {
        for (size_t i = 0; i < n; i++) x[i] = (x[i] - mean) * inv_std * w[i];
    } else if (b) {
        for (size_t i = 0; i < n; i++) x[i] = (x[i] - mean) * inv_std + b[i];
    } else {
        for (size_t i = 0; i < n; i++) x[i] = (x[i] - mean) * inv_std;
    }
}

/* -------------------------------------------------------------------------
 * Depthwise Taps & Decoder Grouped-4 Conv1d + ReLU
 * ------------------------------------------------------------------------- */

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static void tasr_taps_avx2(float *out, size_t d, const float *bias,
                           const float *const *w_ptrs, const float *const *x_ptrs, size_t ntaps) {
    size_t c = 0;
    for (; c + 32 <= d; c += 32) {
        __m256 a0 = bias ? _mm256_loadu_ps(bias + c)      : _mm256_setzero_ps();
        __m256 a1 = bias ? _mm256_loadu_ps(bias + c + 8)  : _mm256_setzero_ps();
        __m256 a2 = bias ? _mm256_loadu_ps(bias + c + 16) : _mm256_setzero_ps();
        __m256 a3 = bias ? _mm256_loadu_ps(bias + c + 24) : _mm256_setzero_ps();
        for (size_t k = 0; k < ntaps; k++) {
            const float *wk = w_ptrs[k] + c;
            const float *xk = x_ptrs[k] + c;
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      _mm256_loadu_ps(xk),      a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  _mm256_loadu_ps(xk + 8),  a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), _mm256_loadu_ps(xk + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), _mm256_loadu_ps(xk + 24), a3);
        }
        _mm256_storeu_ps(out + c,      a0);
        _mm256_storeu_ps(out + c + 8,  a1);
        _mm256_storeu_ps(out + c + 16, a2);
        _mm256_storeu_ps(out + c + 24, a3);
    }
    for (; c + 8 <= d; c += 8) {
        __m256 a0 = bias ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
        for (size_t k = 0; k < ntaps; k++) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w_ptrs[k] + c), _mm256_loadu_ps(x_ptrs[k] + c), a0);
        }
        _mm256_storeu_ps(out + c, a0);
    }
    for (; c < d; c++) {
        float acc = bias ? bias[c] : 0.0f;
        for (size_t k = 0; k < ntaps; k++) acc += w_ptrs[k][c] * x_ptrs[k][c];
        out[c] = acc;
    }
}
#endif

void tasr_taps(float *out, size_t d, const float *bias, const float *const *w_ptrs,
               const float *const *x_ptrs, size_t ntaps) {
    if (!out || d == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_taps_avx2(out, d, bias, w_ptrs, x_ptrs, ntaps);
        return;
    }
#elif TASR_ARCH_ARM64
    size_t c = 0;
    for (; c + 16 <= d; c += 16) {
        float32x4_t a0 = bias ? vld1q_f32(bias + c)      : vdupq_n_f32(0.0f);
        float32x4_t a1 = bias ? vld1q_f32(bias + c + 4)  : vdupq_n_f32(0.0f);
        float32x4_t a2 = bias ? vld1q_f32(bias + c + 8)  : vdupq_n_f32(0.0f);
        float32x4_t a3 = bias ? vld1q_f32(bias + c + 12) : vdupq_n_f32(0.0f);
        for (size_t k = 0; k < ntaps; k++) {
            const float *wk = w_ptrs[k] + c;
            const float *xk = x_ptrs[k] + c;
            a0 = vfmaq_f32(a0, vld1q_f32(wk),      vld1q_f32(xk));
            a1 = vfmaq_f32(a1, vld1q_f32(wk + 4),  vld1q_f32(xk + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(wk + 8),  vld1q_f32(xk + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(wk + 12), vld1q_f32(xk + 12));
        }
        vst1q_f32(out + c,      a0);
        vst1q_f32(out + c + 4,  a1);
        vst1q_f32(out + c + 8,  a2);
        vst1q_f32(out + c + 12, a3);
    }
    for (; c < d; c++) {
        float acc = bias ? bias[c] : 0.0f;
        for (size_t k = 0; k < ntaps; k++) acc += w_ptrs[k][c] * x_ptrs[k][c];
        out[c] = acc;
    }
    return;
#endif
    for (size_t c = 0; c < d; c++) out[c] = bias ? bias[c] : 0.0f;
    for (size_t k = 0; k < ntaps; k++) {
        const float *wk = w_ptrs[k];
        const float *xk = x_ptrs[k];
        for (size_t c = 0; c < d; c++) out[c] += wk[c] * xk[c];
    }
}

void tasr_dec_conv_g4(const float *conv_w, const float *rows, size_t d, size_t ctx, float *out) {
    if (!conv_w || !rows || !out || d == 0 || (d & 3u) != 0u) return;
    size_t ng = d / 4u;
#if TASR_ARCH_ARM64
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (size_t g = 0; g < ng; g++) {
        float32x4_t acc = zero;
        const float *wp = conv_w + g * ctx * 16u;
        const float *rp = rows + g * 4u;
        for (size_t k = 0; k < ctx; k++) {
            float32x4_t x = vld1q_f32(rp);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp),      x, 0);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 4),  x, 1);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 8),  x, 2);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 12), x, 3);
            wp += 16u;
            rp += d;
        }
        vst1q_f32(out + g * 4u, vmaxq_f32(acc, zero));
    }
    return;
#else
    for (size_t g = 0; g < ng; g++) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t k = 0; k < ctx; k++) {
            const float *x = rows + k * d + g * 4u;
            const float *wb = conv_w + (g * ctx + k) * 16u;
            for (size_t i = 0; i < 4u; i++) {
                float xi = x[i];
                acc[0] += wb[i * 4u + 0u] * xi;
                acc[1] += wb[i * 4u + 1u] * xi;
                acc[2] += wb[i * 4u + 2u] * xi;
                acc[3] += wb[i * 4u + 3u] * xi;
            }
        }
        for (size_t l = 0; l < 4u; l++) out[g * 4u + l] = (acc[l] > 0.0f) ? acc[l] : 0.0f;
    }
#endif
}

/* -------------------------------------------------------------------------
 * TasrPacked (FP32 NR=16 Panels) & FP32 GEMM
 * ------------------------------------------------------------------------- */

int tasr_packed_from_strided_rows(TasrPacked *p, const float *b, size_t n, size_t k,
                                  size_t stride, size_t col0) {
    if (!p) return -1;
    memset(p, 0, sizeof(*p));
    p->n = n;
    p->k = k;
    if (n == 0 || k == 0) return 0;
    if (!b) return -1;

    size_t np = (n + TASR_PANEL_NR - 1u) / TASR_PANEL_NR;
    if (np > SIZE_MAX / TASR_PANEL_NR || k > SIZE_MAX / (np * TASR_PANEL_NR)) return -1;
    size_t total = np * k * TASR_PANEL_NR;
    if (total > SIZE_MAX / sizeof(float)) return -1;

    float *data = (float *)aligned_alloc64(total * sizeof(float));
    if (!data) return -1;

    for (size_t j = 0; j < n; j++) {
        size_t panel = j / TASR_PANEL_NR;
        size_t l = j % TASR_PANEL_NR;
        const float *row = b + j * stride + col0;
        for (size_t kk = 0; kk < k; kk++) {
            data[(panel * k + kk) * TASR_PANEL_NR + l] = row[kk];
        }
    }
    p->data = data;
    return 0;
}

int tasr_packed_from_rows(TasrPacked *p, const float *b, size_t n, size_t k) {
    return tasr_packed_from_strided_rows(p, b, n, k, k, 0);
}

int tasr_packed_from_strided_cols(TasrPacked *p, const float *b, size_t k, size_t n,
                                  size_t stride, size_t col0) {
    if (!p) return -1;
    memset(p, 0, sizeof(*p));
    p->n = n;
    p->k = k;
    if (n == 0 || k == 0) return 0;
    if (!b) return -1;

    size_t np = (n + TASR_PANEL_NR - 1u) / TASR_PANEL_NR;
    if (np > SIZE_MAX / TASR_PANEL_NR || k > SIZE_MAX / (np * TASR_PANEL_NR)) return -1;
    size_t total = np * k * TASR_PANEL_NR;
    if (total > SIZE_MAX / sizeof(float)) return -1;

    float *data = (float *)aligned_alloc64(total * sizeof(float));
    if (!data) return -1;

    size_t full_p = n / TASR_PANEL_NR;
    size_t j0 = full_p * TASR_PANEL_NR;
    size_t rem = n - j0;
    for (size_t kk = 0; kk < k; kk++) {
        const float *row = b + kk * stride + col0;
        for (size_t panel = 0; panel < full_p; panel++) {
            memcpy(data + (panel * k + kk) * TASR_PANEL_NR, row + panel * TASR_PANEL_NR,
                   TASR_PANEL_NR * sizeof(float));
        }
        if (rem > 0) {
            memcpy(data + (full_p * k + kk) * TASR_PANEL_NR, row + j0, rem * sizeof(float));
        }
    }
    p->data = data;
    return 0;
}

int tasr_packed_from_cols(TasrPacked *p, const float *b, size_t k, size_t n) {
    return tasr_packed_from_strided_cols(p, b, k, n, n, 0);
}

void tasr_packed_free(TasrPacked *p) {
    if (!p) return;
    aligned_free(p->data);
    memset(p, 0, sizeof(*p));
}

/* Portable FP32 panel kernel (reference) */
static void tasr_f32_panel_ref(const float *a, size_t m, size_t k, const float *panel,
                               const float init[16], float *out, size_t stride, size_t cols) {
    size_t i = 0;
    while (i < m) {
        size_t rows = m - i;
        if (rows > 4u) rows = 4u;
        float acc[4][16];
        for (size_t r = 0; r < rows; r++) memcpy(acc[r], init, 16u * sizeof(float));
        for (size_t p = 0; p < k; p++) {
            const float *bp = panel + p * 16u;
            for (size_t r = 0; r < rows; r++) {
                float x = a[(i + r) * k + p];
                for (size_t l = 0; l < 16u; l++) acc[r][l] += x * bp[l];
            }
        }
        for (size_t r = 0; r < rows; r++) {
            memcpy(out + (i + r) * stride, acc[r], cols * sizeof(float));
        }
        i += rows;
    }
}

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static void tasr_f32_panel_avx2(const float *a, size_t m, size_t k, const float *panel,
                                const float init[16], float *out, size_t stride, size_t cols) {
    __m256 i0 = _mm256_loadu_ps(init);
    __m256 i1 = _mm256_loadu_ps(init + 8);
    size_t i = 0;
    while (i + 6u <= m) {
        __m256 c00 = i0, c01 = i1;
        __m256 c10 = i0, c11 = i1;
        __m256 c20 = i0, c21 = i1;
        __m256 c30 = i0, c31 = i1;
        __m256 c40 = i0, c41 = i1;
        __m256 c50 = i0, c51 = i1;
        const float *a0 = a + (i + 0u) * k;
        const float *a1 = a + (i + 1u) * k;
        const float *a2 = a + (i + 2u) * k;
        const float *a3 = a + (i + 3u) * k;
        const float *a4 = a + (i + 4u) * k;
        const float *a5 = a + (i + 5u) * k;
        const float *bp = panel;
        for (size_t p = 0; p < k; p++, bp += 16u) {
            __m256 b0 = _mm256_loadu_ps(bp);
            __m256 b1 = _mm256_loadu_ps(bp + 8);
            __m256 x;
            x = _mm256_broadcast_ss(a0 + p); c00 = _mm256_fmadd_ps(x, b0, c00); c01 = _mm256_fmadd_ps(x, b1, c01);
            x = _mm256_broadcast_ss(a1 + p); c10 = _mm256_fmadd_ps(x, b0, c10); c11 = _mm256_fmadd_ps(x, b1, c11);
            x = _mm256_broadcast_ss(a2 + p); c20 = _mm256_fmadd_ps(x, b0, c20); c21 = _mm256_fmadd_ps(x, b1, c21);
            x = _mm256_broadcast_ss(a3 + p); c30 = _mm256_fmadd_ps(x, b0, c30); c31 = _mm256_fmadd_ps(x, b1, c31);
            x = _mm256_broadcast_ss(a4 + p); c40 = _mm256_fmadd_ps(x, b0, c40); c41 = _mm256_fmadd_ps(x, b1, c41);
            x = _mm256_broadcast_ss(a5 + p); c50 = _mm256_fmadd_ps(x, b0, c50); c51 = _mm256_fmadd_ps(x, b1, c51);
        }
        if (cols == 16u) {
            _mm256_storeu_ps(out + (i + 0u) * stride, c00); _mm256_storeu_ps(out + (i + 0u) * stride + 8, c01);
            _mm256_storeu_ps(out + (i + 1u) * stride, c10); _mm256_storeu_ps(out + (i + 1u) * stride + 8, c11);
            _mm256_storeu_ps(out + (i + 2u) * stride, c20); _mm256_storeu_ps(out + (i + 2u) * stride + 8, c21);
            _mm256_storeu_ps(out + (i + 3u) * stride, c30); _mm256_storeu_ps(out + (i + 3u) * stride + 8, c31);
            _mm256_storeu_ps(out + (i + 4u) * stride, c40); _mm256_storeu_ps(out + (i + 4u) * stride + 8, c41);
            _mm256_storeu_ps(out + (i + 5u) * stride, c50); _mm256_storeu_ps(out + (i + 5u) * stride + 8, c51);
        } else {
            float tmp[6][16];
            _mm256_storeu_ps(tmp[0], c00); _mm256_storeu_ps(tmp[0] + 8, c01);
            _mm256_storeu_ps(tmp[1], c10); _mm256_storeu_ps(tmp[1] + 8, c11);
            _mm256_storeu_ps(tmp[2], c20); _mm256_storeu_ps(tmp[2] + 8, c21);
            _mm256_storeu_ps(tmp[3], c30); _mm256_storeu_ps(tmp[3] + 8, c31);
            _mm256_storeu_ps(tmp[4], c40); _mm256_storeu_ps(tmp[4] + 8, c41);
            _mm256_storeu_ps(tmp[5], c50); _mm256_storeu_ps(tmp[5] + 8, c51);
            for (size_t r = 0; r < 6u; r++) memcpy(out + (i + r) * stride, tmp[r], cols * sizeof(float));
        }
        i += 6u;
    }
    while (i < m) {
        __m256 c0 = i0, c1 = i1;
        const float *ar = a + i * k;
        const float *bp = panel;
        for (size_t p = 0; p < k; p++, bp += 16u) {
            __m256 x = _mm256_broadcast_ss(ar + p);
            c0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(bp), c0);
            c1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(bp + 8), c1);
        }
        if (cols == 16u) {
            _mm256_storeu_ps(out + i * stride, c0);
            _mm256_storeu_ps(out + i * stride + 8, c1);
        } else {
            float tmp[16];
            _mm256_storeu_ps(tmp, c0);
            _mm256_storeu_ps(tmp + 8, c1);
            memcpy(out + i * stride, tmp, cols * sizeof(float));
        }
        i++;
    }
}
#endif

#if TASR_ARCH_ARM64
static void tasr_f32_panel_neon(const float *a, size_t m, size_t k, const float *panel,
                                const float init[16], float *out, size_t stride, size_t cols) {
    float32x4_t i0 = vld1q_f32(init);
    float32x4_t i1 = vld1q_f32(init + 4);
    float32x4_t i2 = vld1q_f32(init + 8);
    float32x4_t i3 = vld1q_f32(init + 12);
    size_t i = 0;
    while (i + 5u <= m) {
        float32x4_t c[5][4];
        for (int r = 0; r < 5; r++) { c[r][0] = i0; c[r][1] = i1; c[r][2] = i2; c[r][3] = i3; }
        const float *ap[5];
        for (int r = 0; r < 5; r++) ap[r] = a + (i + (size_t)r) * k;
        size_t p = 0;
        for (; p + 4u <= k; p += 4u) {
            float32x4_t av0 = vld1q_f32(ap[0] + p);
            float32x4_t av1 = vld1q_f32(ap[1] + p);
            float32x4_t av2 = vld1q_f32(ap[2] + p);
            float32x4_t av3 = vld1q_f32(ap[3] + p);
            float32x4_t av4 = vld1q_f32(ap[4] + p);
#define TASR_NEON_STEP(L, OFF) do { \
                const float *bp = panel + (p + (OFF)) * 16u; \
                float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4), b2 = vld1q_f32(bp + 8), b3 = vld1q_f32(bp + 12); \
                c[0][0] = vfmaq_laneq_f32(c[0][0], b0, av0, L); c[0][1] = vfmaq_laneq_f32(c[0][1], b1, av0, L); \
                c[0][2] = vfmaq_laneq_f32(c[0][2], b2, av0, L); c[0][3] = vfmaq_laneq_f32(c[0][3], b3, av0, L); \
                c[1][0] = vfmaq_laneq_f32(c[1][0], b0, av1, L); c[1][1] = vfmaq_laneq_f32(c[1][1], b1, av1, L); \
                c[1][2] = vfmaq_laneq_f32(c[1][2], b2, av1, L); c[1][3] = vfmaq_laneq_f32(c[1][3], b3, av1, L); \
                c[2][0] = vfmaq_laneq_f32(c[2][0], b0, av2, L); c[2][1] = vfmaq_laneq_f32(c[2][1], b1, av2, L); \
                c[2][2] = vfmaq_laneq_f32(c[2][2], b2, av2, L); c[2][3] = vfmaq_laneq_f32(c[2][3], b3, av2, L); \
                c[3][0] = vfmaq_laneq_f32(c[3][0], b0, av3, L); c[3][1] = vfmaq_laneq_f32(c[3][1], b1, av3, L); \
                c[3][2] = vfmaq_laneq_f32(c[3][2], b2, av3, L); c[3][3] = vfmaq_laneq_f32(c[3][3], b3, av3, L); \
                c[4][0] = vfmaq_laneq_f32(c[4][0], b0, av4, L); c[4][1] = vfmaq_laneq_f32(c[4][1], b1, av4, L); \
                c[4][2] = vfmaq_laneq_f32(c[4][2], b2, av4, L); c[4][3] = vfmaq_laneq_f32(c[4][3], b3, av4, L); \
            } while (0)
            TASR_NEON_STEP(0, 0u);
            TASR_NEON_STEP(1, 1u);
            TASR_NEON_STEP(2, 2u);
            TASR_NEON_STEP(3, 3u);
#undef TASR_NEON_STEP
        }
        for (; p < k; p++) {
            const float *bp = panel + p * 16u;
            float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4), b2 = vld1q_f32(bp + 8), b3 = vld1q_f32(bp + 12);
            for (int r = 0; r < 5; r++) {
                float32x4_t x = vdupq_n_f32(ap[r][p]);
                c[r][0] = vfmaq_f32(c[r][0], b0, x);
                c[r][1] = vfmaq_f32(c[r][1], b1, x);
                c[r][2] = vfmaq_f32(c[r][2], b2, x);
                c[r][3] = vfmaq_f32(c[r][3], b3, x);
            }
        }
        for (size_t r = 0; r < 5u; r++) {
            if (cols == 16u) {
                float *op = out + (i + r) * stride;
                vst1q_f32(op, c[r][0]); vst1q_f32(op + 4, c[r][1]);
                vst1q_f32(op + 8, c[r][2]); vst1q_f32(op + 12, c[r][3]);
            } else {
                float tmp[16];
                vst1q_f32(tmp, c[r][0]); vst1q_f32(tmp + 4, c[r][1]);
                vst1q_f32(tmp + 8, c[r][2]); vst1q_f32(tmp + 12, c[r][3]);
                memcpy(out + (i + r) * stride, tmp, cols * sizeof(float));
            }
        }
        i += 5u;
    }
    while (i < m) {
        float32x4_t c0 = i0, c1 = i1, c2 = i2, c3 = i3;
        const float *ar = a + i * k;
        for (size_t p = 0; p < k; p++) {
            const float *bp = panel + p * 16u;
            float32x4_t x = vdupq_n_f32(ar[p]);
            c0 = vfmaq_f32(c0, vld1q_f32(bp), x);
            c1 = vfmaq_f32(c1, vld1q_f32(bp + 4), x);
            c2 = vfmaq_f32(c2, vld1q_f32(bp + 8), x);
            c3 = vfmaq_f32(c3, vld1q_f32(bp + 12), x);
        }
        if (cols == 16u) {
            float *op = out + i * stride;
            vst1q_f32(op, c0); vst1q_f32(op + 4, c1);
            vst1q_f32(op + 8, c2); vst1q_f32(op + 12, c3);
        } else {
            float tmp[16];
            vst1q_f32(tmp, c0); vst1q_f32(tmp + 4, c1);
            vst1q_f32(tmp + 8, c2); vst1q_f32(tmp + 12, c3);
            memcpy(out + i * stride, tmp, cols * sizeof(float));
        }
        i++;
    }
}
#endif

static void tasr_f32_panel_dispatch(const float *a, size_t m, size_t k, const float *panel,
                                    const float init[16], float *out, size_t stride, size_t cols) {
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_f32_panel_avx2(a, m, k, panel, init, out, stride, cols);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_f32_panel_neon(a, m, k, panel, init, out, stride, cols);
    return;
#endif
    tasr_f32_panel_ref(a, m, k, panel, init, out, stride, cols);
}

typedef struct {
    const float      *a;
    const TasrPacked *b;
    const float      *bias;
    float            *out;
    size_t            m;
    size_t            mb;
    size_t            pg;
    int               by_panels;
} TasrF32GemmCtx;

static void tasr_f32_gemm_task(void *vctx, size_t tid) {
    const TasrF32GemmCtx *c = (const TasrF32GemmCtx *)vctx;
    size_t n = c->b->n, k = c->b->k;
    size_t np = (n + TASR_PANEL_NR - 1u) / TASR_PANEL_NR;
    size_t r0, r1, jp0, jp1;
    if (c->by_panels) {
        r0 = 0;
        r1 = c->m;
        jp0 = tid * c->pg;
        jp1 = jp0 + c->pg;
        if (jp1 > np) jp1 = np;
    } else {
        r0 = tid * c->mb;
        r1 = r0 + c->mb;
        if (r1 > c->m) r1 = c->m;
        jp0 = 0;
        jp1 = np;
    }
    size_t rows = r1 - r0;
    for (size_t jp = jp0; jp < jp1; jp++) {
        size_t j0 = jp * TASR_PANEL_NR;
        size_t cols = n - j0;
        if (cols > TASR_PANEL_NR) cols = TASR_PANEL_NR;
        float init[16] = { 0 };
        if (c->bias) memcpy(init, c->bias + j0, cols * sizeof(float));
        const float *panel = c->b->data + jp * k * TASR_PANEL_NR;
        tasr_f32_panel_dispatch(c->a + r0 * k, rows, k, panel, init, c->out + r0 * n + j0, n, cols);
    }
}

void tasr_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrPacked *b,
                    const float *bias, float *out) {
    if (!a || !b || !out || m == 0 || b->n == 0) return;
    if (b->k == 0) {
        for (size_t r = 0; r < m; r++) {
            if (bias) memcpy(out + r * b->n, bias, b->n * sizeof(float));
            else memset(out + r * b->n, 0, b->n * sizeof(float));
        }
        return;
    }
    size_t n = b->n, k = b->k;
    size_t np = (n + TASR_PANEL_NR - 1u) / TASR_PANEL_NR;
    size_t work = m * n * k;
    TasrF32GemmCtx ctx = { a, b, bias, out, m, 64u, 4u, 0 };
    size_t ntasks;
    if (m <= 16u && np >= 4u) {
        size_t threads = (ex && ex->threads > 1) ? (size_t)ex->threads : 1u;
        size_t pg = (np + 4u * threads - 1u) / (4u * threads);
        if (pg < 2u) pg = 2u;
        ctx.by_panels = 1;
        ctx.pg = pg;
        ntasks = (np + pg - 1u) / pg;
    } else {
        size_t mb = 64u;
        if (ex && ex->threads > 1) {
            size_t t = (size_t)ex->threads;
            size_t want = (m + 4u * t - 1u) / (4u * t);
            want = ((want + 7u) / 8u) * 8u;
            if (want < 16u) want = 16u;
            if (want < mb) mb = want;
        }
        ctx.mb = mb;
        ntasks = (m + mb - 1u) / mb;
    }
    tasr_exec_run(ex, ntasks, work, tasr_f32_gemm_task, &ctx);
}

/* -------------------------------------------------------------------------
 * TasrQuant (Group-Quantized INT4/INT8 + Dynamic Per-Group INT8 Activations)
 * ------------------------------------------------------------------------- */

int tasr_quant_build(TasrQuant *q, size_t n, size_t k, size_t group, int is_int4,
                     const int8_t *w_rows, const float *scales) {
    if (!q || !w_rows || !scales || n == 0 || k == 0 || group == 0 ||
        (group % 16u) != 0u || (k % group) != 0u) {
        return -1;
    }
    memset(q, 0, sizeof(*q));
    if (n > SIZE_MAX / k) return -1;
    size_t nk = n * k;
    size_t ng = k / group;
    if (n > SIZE_MAX / ng) return -1;
    size_t n_ng = n * ng;

    int8_t *w_i8 = (int8_t *)aligned_alloc64(nk * sizeof(int8_t));
    uint8_t *w_u8 = (uint8_t *)aligned_alloc64(nk * sizeof(uint8_t));
    float *sc = (float *)aligned_alloc64(n_ng * sizeof(float));
    int32_t *w_sum = (int32_t *)aligned_alloc64(n_ng * sizeof(int32_t));
    if (!w_i8 || !w_u8 || !sc || !w_sum) {
        aligned_free(w_i8);
        aligned_free(w_u8);
        aligned_free(sc);
        aligned_free(w_sum);
        return -1;
    }

    memcpy(w_i8, w_rows, nk * sizeof(int8_t));
    memcpy(sc, scales, n_ng * sizeof(float));
    for (size_t i = 0; i < nk; i++) {
        w_u8[i] = (uint8_t)((int)w_i8[i] + 128);
    }
    for (size_t r = 0; r < n; r++) {
        for (size_t g = 0; g < ng; g++) {
            const int8_t *wp = w_i8 + r * k + g * group;
            int32_t s = 0;
            for (size_t p = 0; p < group; p++) s += (int32_t)wp[p];
            w_sum[r * ng + g] = s;
        }
    }

    q->n = n;
    q->k = k;
    q->group = group;
    q->is_int4 = is_int4 ? 1 : 0;
    q->k_pad = (int)k;
    q->w_i8 = w_i8;
    q->w_u8 = w_u8;
    q->scales = sc;
    q->w_sum = w_sum;
    return 0;
}

void tasr_quant_free(TasrQuant *q) {
    if (!q) return;
    aligned_free(q->w_i8);
    aligned_free(q->w_u8);
    aligned_free(q->scales);
    aligned_free(q->w_sum);
    memset(q, 0, sizeof(*q));
}

/* Dynamic per-group symmetric INT8 activation quantization:
 * scale = max_abs / 127.0f, round_ties_even, clamped to [-127, 127]. */
static inline int8_t tasr_round_ties_even_i8(float v) {
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    float r = nearbyintf(v);
    int iv = (int)r;
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return (int8_t)iv;
}

static void tasr_quant_act_ref(const float *a, size_t m, size_t k, size_t group,
                               int8_t *aq, float *as, int32_t *asum) {
    size_t ng = k / group;
    for (size_t r = 0; r < m; r++) {
        for (size_t g = 0; g < ng; g++) {
            const float *x = a + r * k + g * group;
            float max_abs = 0.0f;
            for (size_t p = 0; p < group; p++) {
                float v = fabsf(x[p]);
                if (v > max_abs) max_abs = v;
            }
            float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            int8_t *dst = aq + r * k + g * group;
            int32_t sm = 0;
            for (size_t p = 0; p < group; p++) {
                int8_t qv = tasr_round_ties_even_i8(x[p] * inv);
                dst[p] = qv;
                sm += (int32_t)qv;
            }
            as[r * ng + g] = max_abs / 127.0f;
            asum[r * ng + g] = sm;
        }
    }
}

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static void tasr_quant_act_avx2(const float *a, size_t m, size_t k, size_t group,
                                int8_t *aq, float *as, int32_t *asum) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_lo = _mm256_set1_ps(-127.0f);
    const __m256 v_hi = _mm256_set1_ps(127.0f);
    size_t ng = k / group;
    for (size_t r = 0; r < m; r++) {
        for (size_t g = 0; g < ng; g++) {
            const float *x = a + r * k + g * group;
            __m256 mx0 = _mm256_setzero_ps();
            __m256 mx1 = _mm256_setzero_ps();
            for (size_t p = 0; p < group; p += 16u) {
                mx0 = _mm256_max_ps(mx0, _mm256_and_ps(_mm256_loadu_ps(x + p), abs_mask));
                mx1 = _mm256_max_ps(mx1, _mm256_and_ps(_mm256_loadu_ps(x + p + 8u), abs_mask));
            }
            __m256 mx = _mm256_max_ps(mx0, mx1);
            __m128 mlo = _mm256_castps256_ps128(mx);
            __m128 mhi = _mm256_extractf128_ps(mx, 1);
            __m128 m4 = _mm_max_ps(mlo, mhi);
            m4 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
            m4 = _mm_max_ss(m4, _mm_movehl_ps(m4, m4));
            float max_abs = _mm_cvtss_f32(m4);

            float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            __m256 vinv = _mm256_set1_ps(inv);
            __m256i sum32 = _mm256_setzero_si256();
            int8_t *dst = aq + r * k + g * group;
            for (size_t p = 0; p < group; p += 16u) {
                __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + p), vinv), v_lo), v_hi);
                __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + p + 8u), vinv), v_lo), v_hi);
                /* cvtps_epi32 uses IEEE-754 round-to-nearest-even */
                __m256i q0 = _mm256_cvtps_epi32(f0);
                __m256i q1 = _mm256_cvtps_epi32(f1);
                sum32 = _mm256_add_epi32(sum32, _mm256_add_epi32(q0, q1));
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
                _mm_storeu_si128((__m128i *)(dst + p), _mm_packs_epi16(p0, p1));
            }
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            as[r * ng + g] = max_abs / 127.0f;
            asum[r * ng + g] = _mm_cvtsi128_si32(s128);
        }
    }
}
#endif

#if TASR_ARCH_ARM64
static void tasr_quant_act_neon(const float *a, size_t m, size_t k, size_t group,
                                int8_t *aq, float *as, int32_t *asum) {
    const float32x4_t v_lo = vdupq_n_f32(-127.0f);
    const float32x4_t v_hi = vdupq_n_f32(127.0f);
    size_t ng = k / group;
    for (size_t r = 0; r < m; r++) {
        for (size_t g = 0; g < ng; g++) {
            const float *x = a + r * k + g * group;
            float32x4_t m0 = vdupq_n_f32(0.0f), m1 = m0, m2 = m0, m3 = m0;
            for (size_t p = 0; p < group; p += 16u) {
                m0 = vmaxnmq_f32(m0, vabsq_f32(vld1q_f32(x + p)));
                m1 = vmaxnmq_f32(m1, vabsq_f32(vld1q_f32(x + p + 4u)));
                m2 = vmaxnmq_f32(m2, vabsq_f32(vld1q_f32(x + p + 8u)));
                m3 = vmaxnmq_f32(m3, vabsq_f32(vld1q_f32(x + p + 12u)));
            }
            float max_abs = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
            float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            float32x4_t vinv = vdupq_n_f32(inv);
            int32x4_t sum32 = vdupq_n_s32(0);
            int8_t *dst = aq + r * k + g * group;
            for (size_t p = 0; p < group; p += 16u) {
                /* vcvtnq_s32_f32 uses IEEE-754 round-to-nearest-even */
                int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(x + p), vinv), v_hi), v_lo));
                int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(x + p + 4u), vinv), v_hi), v_lo));
                int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(x + p + 8u), vinv), v_hi), v_lo));
                int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(x + p + 12u), vinv), v_hi), v_lo));
                sum32 = vaddq_s32(sum32, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                vst1q_s8(dst + p, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
            }
            as[r * ng + g] = max_abs / 127.0f;
            asum[r * ng + g] = vaddvq_s32(sum32);
        }
    }
}
#endif

static void tasr_quant_act(const float *a, size_t m, size_t k, size_t group,
                           int8_t *aq, float *as, int32_t *asum) {
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_quant_act_avx2(a, m, k, group, aq, as, asum);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_quant_act_neon(a, m, k, group, aq, as, asum);
    return;
#endif
    tasr_quant_act_ref(a, m, k, group, aq, as, asum);
}

/* Portable C23 reference quantized GEMM (exact ground truth) */
static void tasr_quant_rows_ref(const TasrQuant *b, const int8_t *aq, const float *as,
                                const int32_t *asum, size_t m, size_t j0, size_t j1,
                                const float *bias, float *out) {
    (void)asum;
    size_t n = b->n, k = b->k, group = b->group, ng = k / group;
    for (size_t r = 0; r < m; r++) {
        const int8_t *ar = aq + r * k;
        const float *asr = as + r * ng;
        float *orow = out + r * n;
        for (size_t j = j0; j < j1; j++) {
            const int8_t *wr = b->w_i8 + j * k;
            const float *wsr = b->scales + j * ng;
            float acc = bias ? bias[j] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                const int8_t *ap = ar + g * group;
                const int8_t *wp = wr + g * group;
                int32_t d = 0;
                for (size_t p = 0; p < group; p++) d += (int32_t)ap[p] * (int32_t)wp[p];
                acc += (float)d * (asr[g] * wsr[g]);
            }
            orow[j] = acc;
        }
    }
}

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static inline int32_t tasr_hsum_i32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

TASR_ATTR_AVX2
static inline int32_t tasr_hsum_i32_sse(__m128i s) {
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

/* Standard AVX2 integer dot kernel (works on ALL AVX2 CPUs without VNNI):
 * - INT4: u4 = w_i8 + 8 (0..15) x a_i8 (-127..127) via maddubs_epi16, batched in i16 (never saturates!),
 *         then madd_epi16, minus 8 * act_sum at group end.
 * - INT8: abs(w_i8) (0..128) x sign(a_i8, w_i8) (-127..127) via maddubs_epi16 (max 2*128*127=32512 <= 32767!),
 *         then madd_epi16 (exact signed dot product, zero bias term). */
TASR_ATTR_AVX2
static void tasr_quant_rows_avx2(const TasrQuant *b, const int8_t *aq, const float *as,
                                 const int32_t *asum, size_t m, size_t j0, size_t j1,
                                 const float *bias, float *out) {
    const __m256i ones256 = _mm256_set1_epi16(1);
    const __m128i ones128 = _mm_set1_epi16(1);
    const __m256i v8_256  = _mm256_set1_epi8(8);
    const __m128i v8_128  = _mm_set1_epi8(8);
    size_t n = b->n, k = b->k, group = b->group, ng = k / group;
    int is_int4 = b->is_int4;

    for (size_t r = 0; r < m; r++) {
        const int8_t *ar = aq + r * k;
        const float *asr = as + r * ng;
        const int32_t *asumr = asum + r * ng;
        float *orow = out + r * n;
        size_t j = j0;

        for (; j + 4u <= j1; j += 4u) {
            const int8_t *w0 = b->w_i8 + (j + 0u) * k;
            const int8_t *w1 = b->w_i8 + (j + 1u) * k;
            const int8_t *w2 = b->w_i8 + (j + 2u) * k;
            const int8_t *w3 = b->w_i8 + (j + 3u) * k;
            const float *ws0 = b->scales + (j + 0u) * ng;
            const float *ws1 = b->scales + (j + 1u) * ng;
            const float *ws2 = b->scales + (j + 2u) * ng;
            const float *ws3 = b->scales + (j + 3u) * ng;
            float f0 = bias ? bias[j + 0u] : 0.0f;
            float f1 = bias ? bias[j + 1u] : 0.0f;
            float f2 = bias ? bias[j + 2u] : 0.0f;
            float f3 = bias ? bias[j + 3u] : 0.0f;

            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                size_t p = 0;
                if (is_int4) {
                    while (p + 32u <= group) {
                        size_t chunk_end = p + 256u; /* 8 * 32: max 8*2*15*127 = 30480 < 32767 */
                        if (chunk_end > group) chunk_end = group & ~(size_t)31u;
                        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
                        for (; p < chunk_end; p += 32u) {
                            __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p));
                            __m256i u0 = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(w0 + off + p)), v8_256);
                            __m256i u1 = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(w1 + off + p)), v8_256);
                            __m256i u2 = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(w2 + off + p)), v8_256);
                            __m256i u3 = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(w3 + off + p)), v8_256);
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(u0, va));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(u1, va));
                            s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(u2, va));
                            s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(u3, va));
                        }
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones256));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, ones256));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(s2, ones256));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(s3, ones256));
                    }
                    d0 = tasr_hsum_i32_avx2(a0);
                    d1 = tasr_hsum_i32_avx2(a1);
                    d2 = tasr_hsum_i32_avx2(a2);
                    d3 = tasr_hsum_i32_avx2(a3);
                    if (p < group) { /* trailing 16 bytes */
                        __m128i va = _mm_loadu_si128((const __m128i *)(ap + p));
                        __m128i u0 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(w0 + off + p)), v8_128);
                        __m128i u1 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(w1 + off + p)), v8_128);
                        __m128i u2 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(w2 + off + p)), v8_128);
                        __m128i u3 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(w3 + off + p)), v8_128);
                        d0 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(u0, va), ones128));
                        d1 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(u1, va), ones128));
                        d2 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(u2, va), ones128));
                        d3 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(u3, va), ones128));
                    }
                    int32_t corr = 8 * asumr[g];
                    d0 -= corr; d1 -= corr; d2 -= corr; d3 -= corr;
                } else {
                    for (; p + 32u <= group; p += 32u) {
                        __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p));
                        __m256i vw0 = _mm256_loadu_si256((const __m256i *)(w0 + off + p));
                        __m256i vw1 = _mm256_loadu_si256((const __m256i *)(w1 + off + p));
                        __m256i vw2 = _mm256_loadu_si256((const __m256i *)(w2 + off + p));
                        __m256i vw3 = _mm256_loadu_si256((const __m256i *)(w3 + off + p));
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(va, vw0)), ones256));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw1), _mm256_sign_epi8(va, vw1)), ones256));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw2), _mm256_sign_epi8(va, vw2)), ones256));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw3), _mm256_sign_epi8(va, vw3)), ones256));
                    }
                    d0 = tasr_hsum_i32_avx2(a0);
                    d1 = tasr_hsum_i32_avx2(a1);
                    d2 = tasr_hsum_i32_avx2(a2);
                    d3 = tasr_hsum_i32_avx2(a3);
                    if (p < group) {
                        __m128i va = _mm_loadu_si128((const __m128i *)(ap + p));
                        __m128i vw0 = _mm_loadu_si128((const __m128i *)(w0 + off + p));
                        __m128i vw1 = _mm_loadu_si128((const __m128i *)(w1 + off + p));
                        __m128i vw2 = _mm_loadu_si128((const __m128i *)(w2 + off + p));
                        __m128i vw3 = _mm_loadu_si128((const __m128i *)(w3 + off + p));
                        d0 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(vw0), _mm_sign_epi8(va, vw0)), ones128));
                        d1 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(vw1), _mm_sign_epi8(va, vw1)), ones128));
                        d2 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(vw2), _mm_sign_epi8(va, vw2)), ones128));
                        d3 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(vw3), _mm_sign_epi8(va, vw3)), ones128));
                    }
                }
                float asg = asr[g];
                f0 += (float)d0 * (asg * ws0[g]);
                f1 += (float)d1 * (asg * ws1[g]);
                f2 += (float)d2 * (asg * ws2[g]);
                f3 += (float)d3 * (asg * ws3[g]);
            }
            orow[j + 0u] = f0;
            orow[j + 1u] = f1;
            orow[j + 2u] = f2;
            orow[j + 3u] = f3;
        }
        for (; j < j1; j++) {
            const int8_t *w0 = b->w_i8 + j * k;
            const float *ws0 = b->scales + j * ng;
            float f0 = bias ? bias[j] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                __m256i a0 = _mm256_setzero_si256();
                int32_t d0 = 0;
                size_t p = 0;
                if (is_int4) {
                    while (p + 32u <= group) {
                        size_t chunk_end = p + 256u;
                        if (chunk_end > group) chunk_end = group & ~(size_t)31u;
                        __m256i s0 = _mm256_setzero_si256();
                        for (; p < chunk_end; p += 32u) {
                            __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p));
                            __m256i u0 = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(w0 + off + p)), v8_256);
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(u0, va));
                        }
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones256));
                    }
                    d0 = tasr_hsum_i32_avx2(a0);
                    if (p < group) {
                        __m128i va = _mm_loadu_si128((const __m128i *)(ap + p));
                        __m128i u0 = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(w0 + off + p)), v8_128);
                        d0 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(u0, va), ones128));
                    }
                    d0 -= 8 * asumr[g];
                } else {
                    for (; p + 32u <= group; p += 32u) {
                        __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p));
                        __m256i vw0 = _mm256_loadu_si256((const __m256i *)(w0 + off + p));
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(vw0), _mm256_sign_epi8(va, vw0)), ones256));
                    }
                    d0 = tasr_hsum_i32_avx2(a0);
                    if (p < group) {
                        __m128i va = _mm_loadu_si128((const __m128i *)(ap + p));
                        __m128i vw0 = _mm_loadu_si128((const __m128i *)(w0 + off + p));
                        d0 += tasr_hsum_i32_sse(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(vw0), _mm_sign_epi8(va, vw0)), ones128));
                    }
                }
                f0 += (float)d0 * (asr[g] * ws0[g]);
            }
            orow[j] = f0;
        }
    }
}

#if TASR_X64_TARGET_ATTRS
/* VNNI macro generates identical kernels for VEX AVX-VNNI (target avxvnni)
 * and EVEX AVX512-VNNI 256-bit (target avx512vl,avx512vnni), dispatched at runtime via cpu_x86_vnni(). */
#define TASR_DEFINE_VNNI_KERNEL(FN_NAME, ATTR) \
ATTR \
static void FN_NAME(const TasrQuant *b, const int8_t *aq, const float *as, \
                    const int32_t *asum, size_t m, size_t j0, size_t j1, \
                    const float *bias, float *out) { \
    size_t n = b->n, k = b->k, group = b->group, ng = k / group; \
    for (size_t r = 0; r < m; r++) { \
        const int8_t *ar = aq + r * k; \
        const float *asr = as + r * ng; \
        const int32_t *asumr = asum + r * ng; \
        float *orow = out + r * n; \
        size_t j = j0; \
        for (; j + 4u <= j1; j += 4u) { \
            const uint8_t *w0 = b->w_u8 + (j + 0u) * k; \
            const uint8_t *w1 = b->w_u8 + (j + 1u) * k; \
            const uint8_t *w2 = b->w_u8 + (j + 2u) * k; \
            const uint8_t *w3 = b->w_u8 + (j + 3u) * k; \
            const float *ws0 = b->scales + (j + 0u) * ng; \
            const float *ws1 = b->scales + (j + 1u) * ng; \
            const float *ws2 = b->scales + (j + 2u) * ng; \
            const float *ws3 = b->scales + (j + 3u) * ng; \
            float f0 = bias ? bias[j + 0u] : 0.0f; \
            float f1 = bias ? bias[j + 1u] : 0.0f; \
            float f2 = bias ? bias[j + 2u] : 0.0f; \
            float f3 = bias ? bias[j + 3u] : 0.0f; \
            for (size_t g = 0; g < ng; g++) { \
                size_t off = g * group; \
                const int8_t *ap = ar + off; \
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0; \
                size_t p = 0; \
                for (; p + 32u <= group; p += 32u) { \
                    __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p)); \
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(w0 + off + p)), va); \
                    a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(w1 + off + p)), va); \
                    a2 = _mm256_dpbusd_epi32(a2, _mm256_loadu_si256((const __m256i *)(w2 + off + p)), va); \
                    a3 = _mm256_dpbusd_epi32(a3, _mm256_loadu_si256((const __m256i *)(w3 + off + p)), va); \
                } \
                int32_t d0 = tasr_hsum_i32_avx2(a0); \
                int32_t d1 = tasr_hsum_i32_avx2(a1); \
                int32_t d2 = tasr_hsum_i32_avx2(a2); \
                int32_t d3 = tasr_hsum_i32_avx2(a3); \
                if (p < group) { \
                    __m128i va = _mm_loadu_si128((const __m128i *)(ap + p)); \
                    __m128i z = _mm_setzero_si128(); \
                    d0 += tasr_hsum_i32_sse(_mm_dpbusd_epi32(z, _mm_loadu_si128((const __m128i *)(w0 + off + p)), va)); \
                    d1 += tasr_hsum_i32_sse(_mm_dpbusd_epi32(z, _mm_loadu_si128((const __m128i *)(w1 + off + p)), va)); \
                    d2 += tasr_hsum_i32_sse(_mm_dpbusd_epi32(z, _mm_loadu_si128((const __m128i *)(w2 + off + p)), va)); \
                    d3 += tasr_hsum_i32_sse(_mm_dpbusd_epi32(z, _mm_loadu_si128((const __m128i *)(w3 + off + p)), va)); \
                } \
                int32_t corr = 128 * asumr[g]; \
                float asg = asr[g]; \
                f0 += (float)(d0 - corr) * (asg * ws0[g]); \
                f1 += (float)(d1 - corr) * (asg * ws1[g]); \
                f2 += (float)(d2 - corr) * (asg * ws2[g]); \
                f3 += (float)(d3 - corr) * (asg * ws3[g]); \
            } \
            orow[j + 0u] = f0; \
            orow[j + 1u] = f1; \
            orow[j + 2u] = f2; \
            orow[j + 3u] = f3; \
        } \
        for (; j < j1; j++) { \
            const uint8_t *w0 = b->w_u8 + j * k; \
            const float *ws0 = b->scales + j * ng; \
            float f0 = bias ? bias[j] : 0.0f; \
            for (size_t g = 0; g < ng; g++) { \
                size_t off = g * group; \
                const int8_t *ap = ar + off; \
                __m256i a0 = _mm256_setzero_si256(); \
                size_t p = 0; \
                for (; p + 32u <= group; p += 32u) { \
                    __m256i va = _mm256_loadu_si256((const __m256i *)(ap + p)); \
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(w0 + off + p)), va); \
                } \
                int32_t d0 = tasr_hsum_i32_avx2(a0); \
                if (p < group) { \
                    __m128i va = _mm_loadu_si128((const __m128i *)(ap + p)); \
                    d0 += tasr_hsum_i32_sse(_mm_dpbusd_epi32(_mm_setzero_si128(), _mm_loadu_si128((const __m128i *)(w0 + off + p)), va)); \
                } \
                f0 += (float)(d0 - 128 * asumr[g]) * (asr[g] * ws0[g]); \
            } \
            orow[j] = f0; \
        } \
    } \
}

TASR_DEFINE_VNNI_KERNEL(tasr_quant_rows_avxvnni, TASR_ATTR_AVXVNNI)
TASR_DEFINE_VNNI_KERNEL(tasr_quant_rows_avx512vnni, TASR_ATTR_AVX512VNNI)
#undef TASR_DEFINE_VNNI_KERNEL
#endif
#endif /* TASR_ARCH_X64 */

#if TASR_ARCH_ARM64
#if defined(__ARM_FEATURE_DOTPROD)
static void tasr_quant_rows_arm_dotprod(const TasrQuant *b, const int8_t *aq, const float *as,
                                        const int32_t *asum, size_t m, size_t j0, size_t j1,
                                        const float *bias, float *out) {
    (void)asum;
    size_t n = b->n, k = b->k, group = b->group, ng = k / group;
    for (size_t r = 0; r < m; r++) {
        const int8_t *ar = aq + r * k;
        const float *asr = as + r * ng;
        float *orow = out + r * n;
        size_t j = j0;
        for (; j + 4u <= j1; j += 4u) {
            const int8_t *w0 = b->w_i8 + (j + 0u) * k;
            const int8_t *w1 = b->w_i8 + (j + 1u) * k;
            const int8_t *w2 = b->w_i8 + (j + 2u) * k;
            const int8_t *w3 = b->w_i8 + (j + 3u) * k;
            const float *ws0 = b->scales + (j + 0u) * ng;
            const float *ws1 = b->scales + (j + 1u) * ng;
            const float *ws2 = b->scales + (j + 2u) * ng;
            const float *ws3 = b->scales + (j + 3u) * ng;
            float f0 = bias ? bias[j + 0u] : 0.0f;
            float f1 = bias ? bias[j + 1u] : 0.0f;
            float f2 = bias ? bias[j + 2u] : 0.0f;
            float f3 = bias ? bias[j + 3u] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
                for (size_t p = 0; p < group; p += 16u) {
                    int8x16_t va = vld1q_s8(ap + p);
                    a0 = vdotq_s32(a0, vld1q_s8(w0 + off + p), va);
                    a1 = vdotq_s32(a1, vld1q_s8(w1 + off + p), va);
                    a2 = vdotq_s32(a2, vld1q_s8(w2 + off + p), va);
                    a3 = vdotq_s32(a3, vld1q_s8(w3 + off + p), va);
                }
                float asg = asr[g];
                f0 += (float)vaddvq_s32(a0) * (asg * ws0[g]);
                f1 += (float)vaddvq_s32(a1) * (asg * ws1[g]);
                f2 += (float)vaddvq_s32(a2) * (asg * ws2[g]);
                f3 += (float)vaddvq_s32(a3) * (asg * ws3[g]);
            }
            orow[j + 0u] = f0;
            orow[j + 1u] = f1;
            orow[j + 2u] = f2;
            orow[j + 3u] = f3;
        }
        for (; j < j1; j++) {
            const int8_t *w0 = b->w_i8 + j * k;
            const float *ws0 = b->scales + j * ng;
            float f0 = bias ? bias[j] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                int32x4_t a0 = vdupq_n_s32(0);
                for (size_t p = 0; p < group; p += 16u) {
                    a0 = vdotq_s32(a0, vld1q_s8(w0 + off + p), vld1q_s8(ap + p));
                }
                f0 += (float)vaddvq_s32(a0) * (asr[g] * ws0[g]);
            }
            orow[j] = f0;
        }
    }
}
#endif

static void tasr_quant_rows_arm_neon(const TasrQuant *b, const int8_t *aq, const float *as,
                                     const int32_t *asum, size_t m, size_t j0, size_t j1,
                                     const float *bias, float *out) {
    (void)asum;
    size_t n = b->n, k = b->k, group = b->group, ng = k / group;
    for (size_t r = 0; r < m; r++) {
        const int8_t *ar = aq + r * k;
        const float *asr = as + r * ng;
        float *orow = out + r * n;
        size_t j = j0;
        for (; j + 4u <= j1; j += 4u) {
            const int8_t *w0 = b->w_i8 + (j + 0u) * k;
            const int8_t *w1 = b->w_i8 + (j + 1u) * k;
            const int8_t *w2 = b->w_i8 + (j + 2u) * k;
            const int8_t *w3 = b->w_i8 + (j + 3u) * k;
            const float *ws0 = b->scales + (j + 0u) * ng;
            const float *ws1 = b->scales + (j + 1u) * ng;
            const float *ws2 = b->scales + (j + 2u) * ng;
            const float *ws3 = b->scales + (j + 3u) * ng;
            float f0 = bias ? bias[j + 0u] : 0.0f;
            float f1 = bias ? bias[j + 1u] : 0.0f;
            float f2 = bias ? bias[j + 2u] : 0.0f;
            float f3 = bias ? bias[j + 3u] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
                for (size_t p = 0; p < group; p += 16u) {
                    int8x16_t va = vld1q_s8(ap + p);
                    int8x8_t al = vget_low_s8(va), ah = vget_high_s8(va);
                    int8x16_t vw0 = vld1q_s8(w0 + off + p);
                    int8x16_t vw1 = vld1q_s8(w1 + off + p);
                    int8x16_t vw2 = vld1q_s8(w2 + off + p);
                    int8x16_t vw3 = vld1q_s8(w3 + off + p);
                    a0 = vpadalq_s16(a0, vmlal_s8(vmull_s8(vget_low_s8(vw0), al), vget_high_s8(vw0), ah));
                    a1 = vpadalq_s16(a1, vmlal_s8(vmull_s8(vget_low_s8(vw1), al), vget_high_s8(vw1), ah));
                    a2 = vpadalq_s16(a2, vmlal_s8(vmull_s8(vget_low_s8(vw2), al), vget_high_s8(vw2), ah));
                    a3 = vpadalq_s16(a3, vmlal_s8(vmull_s8(vget_low_s8(vw3), al), vget_high_s8(vw3), ah));
                }
                float asg = asr[g];
                f0 += (float)vaddvq_s32(a0) * (asg * ws0[g]);
                f1 += (float)vaddvq_s32(a1) * (asg * ws1[g]);
                f2 += (float)vaddvq_s32(a2) * (asg * ws2[g]);
                f3 += (float)vaddvq_s32(a3) * (asg * ws3[g]);
            }
            orow[j + 0u] = f0;
            orow[j + 1u] = f1;
            orow[j + 2u] = f2;
            orow[j + 3u] = f3;
        }
        for (; j < j1; j++) {
            const int8_t *w0 = b->w_i8 + j * k;
            const float *ws0 = b->scales + j * ng;
            float f0 = bias ? bias[j] : 0.0f;
            for (size_t g = 0; g < ng; g++) {
                size_t off = g * group;
                const int8_t *ap = ar + off;
                int32x4_t a0 = vdupq_n_s32(0);
                for (size_t p = 0; p < group; p += 16u) {
                    int8x16_t va = vld1q_s8(ap + p);
                    int8x16_t vw = vld1q_s8(w0 + off + p);
                    a0 = vpadalq_s16(a0, vmlal_s8(vmull_s8(vget_low_s8(vw), vget_low_s8(va)),
                                                  vget_high_s8(vw), vget_high_s8(va)));
                }
                f0 += (float)vaddvq_s32(a0) * (asr[g] * ws0[g]);
            }
            orow[j] = f0;
        }
    }
}
#endif

static void tasr_quant_rows_dispatch(const TasrQuant *b, const int8_t *aq, const float *as,
                                     const int32_t *asum, size_t m, size_t j0, size_t j1,
                                     const float *bias, float *out) {
#if TASR_ARCH_X64 && TASR_X64_TARGET_ATTRS
    int v = tasr_vnni_mode();
    if (v == 1) {
        tasr_quant_rows_avxvnni(b, aq, as, asum, m, j0, j1, bias, out);
        return;
    }
    if (v == 2) {
        tasr_quant_rows_avx512vnni(b, aq, as, asum, m, j0, j1, bias, out);
        return;
    }
    if (tasr_has_avx2()) {
        tasr_quant_rows_avx2(b, aq, as, asum, m, j0, j1, bias, out);
        return;
    }
#elif TASR_ARCH_X64 && defined(__AVX2__)
    if (tasr_has_avx2()) {
        tasr_quant_rows_avx2(b, aq, as, asum, m, j0, j1, bias, out);
        return;
    }
#elif TASR_ARCH_ARM64
#if defined(__ARM_FEATURE_DOTPROD)
    if (tasr_has_dotprod()) {
        tasr_quant_rows_arm_dotprod(b, aq, as, asum, m, j0, j1, bias, out);
        return;
    }
#endif
    tasr_quant_rows_arm_neon(b, aq, as, asum, m, j0, j1, bias, out);
    return;
#endif
    tasr_quant_rows_ref(b, aq, as, asum, m, j0, j1, bias, out);
}

typedef struct {
    const TasrQuant *b;
    const float     *a;
    const int8_t    *aq;
    const float     *as;
    const int32_t   *asum;
    const float     *bias;
    float           *out;
    size_t           m;
    size_t           mb;
    size_t           nb;
    int              by_cols;
} TasrQuantGemmCtx;

static void tasr_quant_gemm_task(void *vctx, size_t tid) {
    const TasrQuantGemmCtx *c = (const TasrQuantGemmCtx *)vctx;
    size_t n = c->b->n, k = c->b->k, g = c->b->group, ng = k / g;
    if (c->by_cols) {
        size_t j0 = tid * c->nb;
        size_t j1 = j0 + c->nb;
        if (j1 > n) j1 = n;
        tasr_quant_rows_dispatch(c->b, c->aq, c->as, c->asum, c->m, j0, j1, c->bias, c->out);
        return;
    }
    size_t r0 = tid * c->mb;
    size_t r1 = r0 + c->mb;
    if (r1 > c->m) r1 = c->m;
    size_t rows = r1 - r0;

    int8_t  stk_q[16384];
    float   stk_s[1024];
    int32_t stk_sm[1024];
    size_t q_bytes = rows * k;
    size_t s_cnt = rows * ng;
    int8_t  *aq   = (q_bytes <= sizeof(stk_q)) ? stk_q : (int8_t *)malloc(q_bytes);
    float   *as   = (s_cnt <= 1024u) ? stk_s : (float *)malloc(s_cnt * sizeof(float));
    int32_t *asum = (s_cnt <= 1024u) ? stk_sm : (int32_t *)malloc(s_cnt * sizeof(int32_t));
    if (aq && as && asum) {
        tasr_quant_act(c->a + r0 * k, rows, k, g, aq, as, asum);
        tasr_quant_rows_dispatch(c->b, aq, as, asum, rows, 0, n, c->bias, c->out + r0 * n);
    }
    if (aq != stk_q) free(aq);
    if (as != stk_s) free(as);
    if (asum != stk_sm) free(asum);
}

void tasr_quant_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrQuant *b,
                          const float *bias, float *out) {
    if (!a || !b || !out || m == 0 || b->n == 0 || b->k == 0) return;
    size_t n = b->n, k = b->k, g = b->group, ng = k / g;
    size_t work = m * n * k;

    if (m < 16u && n >= 64u) {
        int8_t  stk_q[16384];
        float   stk_s[1024];
        int32_t stk_sm[1024];
        size_t q_bytes = m * k;
        size_t s_cnt = m * ng;
        int8_t  *aq   = (q_bytes <= sizeof(stk_q)) ? stk_q : (int8_t *)malloc(q_bytes);
        float   *as   = (s_cnt <= 1024u) ? stk_s : (float *)malloc(s_cnt * sizeof(float));
        int32_t *asum = (s_cnt <= 1024u) ? stk_sm : (int32_t *)malloc(s_cnt * sizeof(int32_t));
        if (!aq || !as || !asum) {
            if (aq != stk_q) free(aq);
            if (as != stk_s) free(as);
            if (asum != stk_sm) free(asum);
            return;
        }
        tasr_quant_act(a, m, k, g, aq, as, asum);
        size_t threads = (ex && ex->threads > 1) ? (size_t)ex->threads : 1u;
        size_t nb = (n + 4u * threads - 1u) / (4u * threads);
        nb = ((nb + 15u) / 16u) * 16u;
        if (nb < 16u) nb = 16u;
        size_t ntasks = (n + nb - 1u) / nb;
        TasrQuantGemmCtx ctx = { b, a, aq, as, asum, bias, out, m, 0, nb, 1 };
        tasr_exec_run(ex, ntasks, work, tasr_quant_gemm_task, &ctx);
        if (aq != stk_q) free(aq);
        if (as != stk_s) free(as);
        if (asum != stk_sm) free(asum);
        return;
    }

    size_t mb = 32u;
    if (ex && ex->threads > 1) {
        size_t t = (size_t)ex->threads;
        size_t want = (m + 4u * t - 1u) / (4u * t);
        want = ((want + 7u) / 8u) * 8u;
        if (want < 8u) want = 8u;
        if (want < mb) mb = want;
    }
    size_t ntasks = (m + mb - 1u) / mb;
    TasrQuantGemmCtx ctx = { b, a, NULL, NULL, NULL, bias, out, m, mb, 0, 0 };
    tasr_exec_run(ex, ntasks, work, tasr_quant_gemm_task, &ctx);
}

/* -------------------------------------------------------------------------
 * TasrQuantF (Per-Row INT8 * FP32) & TasrLinear Dispatch
 * ------------------------------------------------------------------------- */

int tasr_quantf_build(TasrQuantF *qf, size_t n, size_t k, const int8_t *w_rows, const float *scales) {
    if (!qf || !w_rows || !scales || n == 0 || k == 0) return -1;
    memset(qf, 0, sizeof(*qf));
    if (n > SIZE_MAX / k) return -1;
    int8_t *w = (int8_t *)aligned_alloc64(n * k * sizeof(int8_t));
    float *sc = (float *)aligned_alloc64(n * sizeof(float));
    if (!w || !sc) {
        aligned_free(w);
        aligned_free(sc);
        return -1;
    }
    memcpy(w, w_rows, n * k * sizeof(int8_t));
    memcpy(sc, scales, n * sizeof(float));
    qf->n = n;
    qf->k = k;
    qf->w = w;
    qf->scales = sc;
    return 0;
}

void tasr_quantf_free(TasrQuantF *qf) {
    if (!qf) return;
    aligned_free(qf->w);
    aligned_free(qf->scales);
    memset(qf, 0, sizeof(*qf));
}

static void tasr_quantf_rows_ref(const TasrQuantF *b, const float *a, size_t m,
                                 size_t j0, size_t j1, const float *bias, float *out) {
    size_t n = b->n, k = b->k;
    for (size_t r = 0; r < m; r++) {
        const float *ar = a + r * k;
        float *orow = out + r * n;
        for (size_t j = j0; j < j1; j++) {
            const int8_t *wr = b->w + j * k;
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) acc += ar[p] * (float)wr[p];
            orow[j] = (bias ? bias[j] : 0.0f) + acc * b->scales[j];
        }
    }
}

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static void tasr_quantf_rows_avx2(const TasrQuantF *b, const float *a, size_t m,
                                  size_t j0, size_t j1, const float *bias, float *out) {
    size_t n = b->n, k = b->k;
    for (size_t r = 0; r < m; r++) {
        const float *ar = a + r * k;
        float *orow = out + r * n;
        size_t j = j0;
        for (; j + 4u <= j1; j += 4u) {
            const int8_t *w0 = b->w + (j + 0u) * k;
            const int8_t *w1 = b->w + (j + 1u) * k;
            const int8_t *w2 = b->w + (j + 2u) * k;
            const int8_t *w3 = b->w + (j + 3u) * k;
            __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                __m256 va = _mm256_loadu_ps(ar + p);
                __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w0 + p))));
                __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w1 + p))));
                __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w2 + p))));
                __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w3 + p))));
                c0 = _mm256_fmadd_ps(va, vw0, c0);
                c1 = _mm256_fmadd_ps(va, vw1, c1);
                c2 = _mm256_fmadd_ps(va, vw2, c2);
                c3 = _mm256_fmadd_ps(va, vw3, c3);
            }
            float s0 = tasr_hsum_avx2(c0), s1 = tasr_hsum_avx2(c1), s2 = tasr_hsum_avx2(c2), s3 = tasr_hsum_avx2(c3);
            for (; p < k; p++) {
                float x = ar[p];
                s0 += x * (float)w0[p];
                s1 += x * (float)w1[p];
                s2 += x * (float)w2[p];
                s3 += x * (float)w3[p];
            }
            orow[j + 0u] = (bias ? bias[j + 0u] : 0.0f) + s0 * b->scales[j + 0u];
            orow[j + 1u] = (bias ? bias[j + 1u] : 0.0f) + s1 * b->scales[j + 1u];
            orow[j + 2u] = (bias ? bias[j + 2u] : 0.0f) + s2 * b->scales[j + 2u];
            orow[j + 3u] = (bias ? bias[j + 3u] : 0.0f) + s3 * b->scales[j + 3u];
        }
        for (; j < j1; j++) {
            const int8_t *w0 = b->w + j * k;
            __m256 c0 = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                __m256 va = _mm256_loadu_ps(ar + p);
                __m256 vw = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w0 + p))));
                c0 = _mm256_fmadd_ps(va, vw, c0);
            }
            float s0 = tasr_hsum_avx2(c0);
            for (; p < k; p++) s0 += ar[p] * (float)w0[p];
            orow[j] = (bias ? bias[j] : 0.0f) + s0 * b->scales[j];
        }
    }
}
#endif

#if TASR_ARCH_ARM64
static void tasr_quantf_rows_neon(const TasrQuantF *b, const float *a, size_t m,
                                  size_t j0, size_t j1, const float *bias, float *out) {
    size_t n = b->n, k = b->k;
    for (size_t r = 0; r < m; r++) {
        const float *ar = a + r * k;
        float *orow = out + r * n;
        for (size_t j = j0; j < j1; j++) {
            const int8_t *w0 = b->w + j * k;
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = c0, c2 = c0, c3 = c0;
            size_t p = 0;
            for (; p + 16u <= k; p += 16u) {
                int8x16_t qw = vld1q_s8(w0 + p);
                int16x8_t lo = vmovl_s8(vget_low_s8(qw));
                int16x8_t hi = vmovl_high_s8(qw);
                c0 = vfmaq_f32(c0, vld1q_f32(ar + p),      vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
                c1 = vfmaq_f32(c1, vld1q_f32(ar + p + 4),  vcvtq_f32_s32(vmovl_high_s16(lo)));
                c2 = vfmaq_f32(c2, vld1q_f32(ar + p + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
                c3 = vfmaq_f32(c3, vld1q_f32(ar + p + 12), vcvtq_f32_s32(vmovl_high_s16(hi)));
            }
            float s0 = vaddvq_f32(vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3)));
            for (; p < k; p++) s0 += ar[p] * (float)w0[p];
            orow[j] = (bias ? bias[j] : 0.0f) + s0 * b->scales[j];
        }
    }
}
#endif

static void tasr_quantf_rows_dispatch(const TasrQuantF *b, const float *a, size_t m,
                                      size_t j0, size_t j1, const float *bias, float *out) {
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_quantf_rows_avx2(b, a, m, j0, j1, bias, out);
        return;
    }
#elif TASR_ARCH_ARM64
    tasr_quantf_rows_neon(b, a, m, j0, j1, bias, out);
    return;
#endif
    tasr_quantf_rows_ref(b, a, m, j0, j1, bias, out);
}

typedef struct {
    const TasrQuantF *b;
    const float      *a;
    const float      *bias;
    float            *out;
    size_t            m;
    size_t            mb;
    size_t            nb;
    int               by_cols;
} TasrQuantFGemmCtx;

static void tasr_quantf_gemm_task(void *vctx, size_t tid) {
    const TasrQuantFGemmCtx *c = (const TasrQuantFGemmCtx *)vctx;
    if (c->by_cols) {
        size_t j0 = tid * c->nb;
        size_t j1 = j0 + c->nb;
        if (j1 > c->b->n) j1 = c->b->n;
        tasr_quantf_rows_dispatch(c->b, c->a, c->m, j0, j1, c->bias, c->out);
        return;
    }
    size_t r0 = tid * c->mb;
    size_t r1 = r0 + c->mb;
    if (r1 > c->m) r1 = c->m;
    tasr_quantf_rows_dispatch(c->b, c->a + r0 * c->b->k, r1 - r0, 0, c->b->n, c->bias, c->out + r0 * c->b->n);
}

void tasr_quantf_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrQuantF *b,
                           const float *bias, float *out) {
    if (!a || !b || !out || m == 0 || b->n == 0 || b->k == 0) return;
    size_t work = m * b->n * b->k;
    TasrQuantFGemmCtx ctx = { b, a, bias, out, m, 32u, 32u, 0 };
    size_t ntasks;
    if (m <= 8u && b->n >= 32u) {
        size_t t = (ex && ex->threads > 1) ? (size_t)ex->threads : 1u;
        size_t nb = (b->n + 4u * t - 1u) / (4u * t);
        nb = ((nb + 15u) / 16u) * 16u;
        if (nb < 16u) nb = 16u;
        ctx.by_cols = 1;
        ctx.nb = nb;
        ntasks = (b->n + nb - 1u) / nb;
    } else {
        ctx.mb = 32u;
        ntasks = (m + ctx.mb - 1u) / ctx.mb;
    }
    tasr_exec_run(ex, ntasks, work, tasr_quantf_gemm_task, &ctx);
}

void tasr_linear_free(TasrLinear *l) {
    if (!l) return;
    if (l->kind == TASR_LIN_F32) tasr_packed_free(&l->f32);
    else if (l->kind == TASR_LIN_QUANT) tasr_quant_free(&l->q);
    else if (l->kind == TASR_LIN_QUANTF) tasr_quantf_free(&l->qf);
    free(l->bias);
    memset(l, 0, sizeof(*l));
}

void tasr_linear_apply_into(const TasrExec *ex, const TasrLinear *l, const float *a, size_t m, float *out) {
    if (!l || !a || !out || m == 0) return;
    switch (l->kind) {
    case TASR_LIN_F32:
        tasr_gemm_into(ex, a, m, &l->f32, l->bias, out);
        break;
    case TASR_LIN_QUANT:
        tasr_quant_gemm_into(ex, a, m, &l->q, l->bias, out);
        break;
    case TASR_LIN_QUANTF:
        tasr_quantf_gemm_into(ex, a, m, &l->qf, l->bias, out);
        break;
    default:
        break;
    }
}

/* -------------------------------------------------------------------------
 * Attention Matmuls: QK^T * scale and W * V
 * ------------------------------------------------------------------------- */

#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
TASR_ATTR_AVX2
static void tasr_attn_qk_avx2(const float *q, size_t q_stride, const float *k_mat, size_t k_stride,
                              size_t m, size_t n, size_t k, float scale, float *out) {
    for (size_t r = 0; r < m; r++) {
        const float *qr = q + r * q_stride;
        float *orow = out + r * n;
        size_t j = 0;
        for (; j + 4u <= n; j += 4u) {
            const float *k0 = k_mat + (j + 0u) * k_stride;
            const float *k1 = k_mat + (j + 1u) * k_stride;
            const float *k2 = k_mat + (j + 2u) * k_stride;
            const float *k3 = k_mat + (j + 3u) * k_stride;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                __m256 vq = _mm256_loadu_ps(qr + p);
                a0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + p), a0);
                a1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + p), a1);
                a2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + p), a2);
                a3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + p), a3);
            }
            float s0 = tasr_hsum_avx2(a0), s1 = tasr_hsum_avx2(a1), s2 = tasr_hsum_avx2(a2), s3 = tasr_hsum_avx2(a3);
            for (; p < k; p++) {
                float qv = qr[p];
                s0 += qv * k0[p]; s1 += qv * k1[p]; s2 += qv * k2[p]; s3 += qv * k3[p];
            }
            orow[j + 0u] = s0 * scale;
            orow[j + 1u] = s1 * scale;
            orow[j + 2u] = s2 * scale;
            orow[j + 3u] = s3 * scale;
        }
        for (; j < n; j++) {
            const float *k0 = k_mat + j * k_stride;
            __m256 a0 = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qr + p), _mm256_loadu_ps(k0 + p), a0);
            float s0 = tasr_hsum_avx2(a0);
            for (; p < k; p++) s0 += qr[p] * k0[p];
            orow[j] = s0 * scale;
        }
    }
}

TASR_ATTR_AVX2
static void tasr_attn_wv_avx2(const float *w, const float *v, size_t v_stride,
                              size_t m, size_t n, size_t d, float *out, size_t out_stride) {
    for (size_t r = 0; r < m; r++) {
        const float *wr = w + r * n;
        float *orow = out + r * out_stride;
        memset(orow, 0, d * sizeof(float));
        for (size_t t = 0; t < n; t++) {
            float wt = wr[t];
            if (wt == 0.0f) continue;
            __m256 vw = _mm256_set1_ps(wt);
            const float *vt = v + t * v_stride;
            size_t c = 0;
            for (; c + 16u <= d; c += 16u) {
                _mm256_storeu_ps(orow + c,      _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt + c),      _mm256_loadu_ps(orow + c)));
                _mm256_storeu_ps(orow + c + 8u, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt + c + 8u), _mm256_loadu_ps(orow + c + 8u)));
            }
            for (; c + 8u <= d; c += 8u) {
                _mm256_storeu_ps(orow + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt + c), _mm256_loadu_ps(orow + c)));
            }
            for (; c < d; c++) orow[c] += wt * vt[c];
        }
    }
}
#endif

void tasr_gemm_attn_qk(const float *q, size_t q_stride, const float *k_mat, size_t k_stride,
                       size_t m, size_t n, size_t k, float scale, float *out) {
    if (!q || !k_mat || !out || m == 0 || n == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_attn_qk_avx2(q, q_stride, k_mat, k_stride, m, n, k, scale, out);
        return;
    }
#elif TASR_ARCH_ARM64
    for (size_t r = 0; r < m; r++) {
        const float *qr = q + r * q_stride;
        float *orow = out + r * n;
        for (size_t j = 0; j < n; j++) {
            const float *kj = k_mat + j * k_stride;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
            size_t p = 0;
            for (; p + 8u <= k; p += 8u) {
                a0 = vfmaq_f32(a0, vld1q_f32(qr + p), vld1q_f32(kj + p));
                a1 = vfmaq_f32(a1, vld1q_f32(qr + p + 4u), vld1q_f32(kj + p + 4u));
            }
            float s = vaddvq_f32(vaddq_f32(a0, a1));
            for (; p < k; p++) s += qr[p] * kj[p];
            orow[j] = s * scale;
        }
    }
    return;
#endif
    for (size_t r = 0; r < m; r++) {
        const float *qr = q + r * q_stride;
        float *orow = out + r * n;
        for (size_t j = 0; j < n; j++) {
            const float *kj = k_mat + j * k_stride;
            float s = 0.0f;
            for (size_t p = 0; p < k; p++) s += qr[p] * kj[p];
            orow[j] = s * scale;
        }
    }
}

void tasr_gemm_attn_wv(const float *w, const float *v, size_t v_stride,
                       size_t m, size_t n, size_t d, float *out, size_t out_stride) {
    if (!w || !v || !out || m == 0 || d == 0) return;
#if TASR_ARCH_X64 && (TASR_X64_TARGET_ATTRS || defined(__AVX2__))
    if (tasr_has_avx2()) {
        tasr_attn_wv_avx2(w, v, v_stride, m, n, d, out, out_stride);
        return;
    }
#elif TASR_ARCH_ARM64
    for (size_t r = 0; r < m; r++) {
        const float *wr = w + r * n;
        float *orow = out + r * out_stride;
        memset(orow, 0, d * sizeof(float));
        for (size_t t = 0; t < n; t++) {
            float wt = wr[t];
            if (wt == 0.0f) continue;
            float32x4_t vw = vdupq_n_f32(wt);
            const float *vt = v + t * v_stride;
            size_t c = 0;
            for (; c + 8u <= d; c += 8u) {
                vst1q_f32(orow + c,      vfmaq_f32(vld1q_f32(orow + c),      vld1q_f32(vt + c),      vw));
                vst1q_f32(orow + c + 4u, vfmaq_f32(vld1q_f32(orow + c + 4u), vld1q_f32(vt + c + 4u), vw));
            }
            for (; c + 4u <= d; c += 4u) {
                vst1q_f32(orow + c, vfmaq_f32(vld1q_f32(orow + c), vld1q_f32(vt + c), vw));
            }
            for (; c < d; c++) orow[c] += wt * vt[c];
        }
    }
    return;
#endif
    for (size_t r = 0; r < m; r++) {
        const float *wr = w + r * n;
        float *orow = out + r * out_stride;
        memset(orow, 0, d * sizeof(float));
        for (size_t t = 0; t < n; t++) {
            float wt = wr[t];
            const float *vt = v + t * v_stride;
            for (size_t c = 0; c < d; c++) orow[c] += wt * vt[c];
        }
    }
}

/* -------------------------------------------------------------------------
 * 80-Bin Kaldi Log-Mel Filterbank (exact match to tinyasr fbank.rs)
 * ------------------------------------------------------------------------- */

static double tasr_mel_scale(double f) {
    return 1127.0 * log(1.0 + f / 700.0);
}

int tasr_fbank_init(TasrFbank *fb) {
    if (!fb) return -1;
    memset(fb, 0, sizeof(*fb));

    for (size_t i = 0; i < TASR_FBANK_LEN; i++) {
        double h = 0.5 - 0.5 * cos(2.0 * TASR_PI * (double)i / (double)(TASR_FBANK_LEN - 1u));
        fb->window[i] = (float)pow(h, 0.85);
    }

    double lo = tasr_mel_scale(20.0);
    double hi = tasr_mel_scale(8000.0 - 400.0);
    double delta = (hi - lo) / (double)(TASR_FBANK_BINS + 1u);

    for (size_t b = 0; b < TASR_FBANK_BINS; b++) {
        double l = lo + (double)b * delta;
        double c = lo + (double)(b + 1u) * delta;
        double r = lo + (double)(b + 2u) * delta;
        size_t first = SIZE_MAX;
        size_t cnt = 0;
        float tmp[TASR_FBANK_FFT / 2];
        for (size_t i = 0; i < TASR_FBANK_FFT / 2u; i++) {
            double m = tasr_mel_scale((double)i * 16000.0 / (double)TASR_FBANK_FFT);
            if (m > l && m < r) {
                if (first == SIZE_MAX) first = i;
                double w = (m <= c) ? ((m - l) / (c - l)) : ((r - m) / (r - c));
                tmp[cnt++] = (float)w;
            }
        }
        fb->mel_first[b] = (first == SIZE_MAX) ? 0u : first;
        fb->mel_len[b] = cnt;
        if (cnt > 0) {
            fb->mel_w[b] = (float *)malloc(cnt * sizeof(float));
            if (!fb->mel_w[b]) {
                tasr_fbank_free(fb);
                return -1;
            }
            memcpy(fb->mel_w[b], tmp, cnt * sizeof(float));
        }
    }

    for (size_t k = 0; k < TASR_FBANK_FFT / 2u; k++) {
        double a = -2.0 * TASR_PI * (double)k / (double)TASR_FBANK_FFT;
        fb->tw_re[k] = (float)cos(a);
        fb->tw_im[k] = (float)sin(a);
    }
    return 0;
}

void tasr_fbank_free(TasrFbank *fb) {
    if (!fb) return;
    for (size_t b = 0; b < TASR_FBANK_BINS; b++) {
        free(fb->mel_w[b]);
    }
    memset(fb, 0, sizeof(*fb));
}

size_t tasr_fbank_num_frames(size_t n_samples) {
    return (n_samples + TASR_FBANK_SHIFT / 2u) / TASR_FBANK_SHIFT;
}

size_t tasr_fbank_num_ready(size_t n_samples) {
    if (n_samples < 280u) return 0u;
    return (n_samples - 280u) / TASR_FBANK_SHIFT + 1u;
}

static void tasr_fbank_fft_half(const TasrFbank *fb, float re[TASR_FBANK_FFT / 2],
                                float im[TASR_FBANK_FFT / 2]) {
    const size_t H = TASR_FBANK_FFT / 2u;
    size_t j = 0;
    for (size_t i = 1u; i < H; i++) {
        size_t bit = H >> 1;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (size_t len = 2u; len <= H; len <<= 1) {
        size_t half = len >> 1;
        size_t step = TASR_FBANK_FFT / len;
        for (size_t s = 0; s < H; s += len) {
            for (size_t k = 0; k < half; k++) {
                float c = fb->tw_re[k * step];
                float d = fb->tw_im[k * step];
                size_t a = s + k;
                size_t b = a + half;
                float xr = re[b] * c - im[b] * d;
                float xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

void tasr_fbank_frame(const TasrFbank *fb, const float *x, size_t x_len, size_t off,
                      size_t frame_idx, float *out80) {
    if (!fb || !out80) return;
    size_t total_u = off + x_len;
    if (!x || x_len == 0 || total_u == 0) {
        float fl = logf(FLT_EPSILON);
        for (size_t b = 0; b < TASR_FBANK_BINS; b++) out80[b] = fl;
        return;
    }

    ptrdiff_t n = (ptrdiff_t)total_u;
    ptrdiff_t start = (ptrdiff_t)(frame_idx * TASR_FBANK_SHIFT) +
                      (ptrdiff_t)(TASR_FBANK_SHIFT / 2u) -
                      (ptrdiff_t)(TASR_FBANK_LEN / 2u);
    float w[TASR_FBANK_LEN];
    if (start >= (ptrdiff_t)off && (size_t)start + TASR_FBANK_LEN <= total_u) {
        memcpy(w, x + ((size_t)start - off), TASR_FBANK_LEN * sizeof(float));
    } else {
        for (size_t j = 0; j < TASR_FBANK_LEN; j++) {
            ptrdiff_t s = start + (ptrdiff_t)j;
            while (s < 0 || s >= n) {
                s = (s < 0) ? (-s - 1) : (2 * n - 1 - s);
            }
            size_t idx = ((size_t)s >= off) ? ((size_t)s - off) : 0u;
            if (idx >= x_len) idx = x_len - 1u;
            w[j] = x[idx];
        }
    }

    float mean = 0.0f;
    for (size_t j = 0; j < TASR_FBANK_LEN; j++) mean += w[j];
    mean /= (float)TASR_FBANK_LEN;
    for (size_t j = 0; j < TASR_FBANK_LEN; j++) w[j] -= mean;

    for (size_t j = TASR_FBANK_LEN - 1u; j > 0u; j--) w[j] -= 0.97f * w[j - 1u];
    w[0] -= 0.97f * w[0];

    const size_t H = TASR_FBANK_FFT / 2u;
    float re[TASR_FBANK_FFT / 2];
    float im[TASR_FBANK_FFT / 2];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (size_t k = 0; k < TASR_FBANK_LEN / 2u; k++) {
        re[k] = w[2u * k] * fb->window[2u * k];
        im[k] = w[2u * k + 1u] * fb->window[2u * k + 1u];
    }
    tasr_fbank_fft_half(fb, re, im);

    float pwr[TASR_FBANK_FFT / 2];
    float x0 = re[0] + im[0];
    pwr[0] = x0 * x0;
    for (size_t k = 1u; k < H / 2u; k++) {
        size_t nk = H - k;
        float zr = re[k], zi = im[k];
        float znr = re[nk], zni = im[nk];
        float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
        float or_ = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
        float c = fb->tw_re[k], s = fb->tw_im[k];
        float tr = or_ * c - oi * s;
        float ti = or_ * s + oi * c;
        float ar = er + tr, ai = ei + ti;
        float br = er - tr, bi = ti - ei;
        pwr[k] = ar * ar + ai * ai;
        pwr[nk] = br * br + bi * bi;
    }
    size_t q = H / 2u;
    pwr[q] = re[q] * re[q] + im[q] * im[q];

    for (size_t b = 0; b < TASR_FBANK_BINS; b++) {
        float e = 0.0f;
        const float *mw = fb->mel_w[b];
        const float *pp = pwr + fb->mel_first[b];
        size_t mlen = fb->mel_len[b];
        for (size_t k = 0; k < mlen; k++) e += mw[k] * pp[k];
        out80[b] = logf(e > FLT_EPSILON ? e : FLT_EPSILON);
    }
}

typedef struct {
    const TasrFbank *fb;
    const float     *x;
    size_t           x_len;
    size_t           off;
    size_t           lo;
    size_t           hi;
    float           *out;
} TasrFbankCtx;

static void tasr_fbank_task(void *vctx, size_t blk) {
    const TasrFbankCtx *c = (const TasrFbankCtx *)vctx;
    size_t i0 = blk * 64u;
    size_t total = c->hi - c->lo;
    size_t i1 = i0 + 64u;
    if (i1 > total) i1 = total;
    for (size_t j = i0; j < i1; j++) {
        tasr_fbank_frame(c->fb, c->x, c->x_len, c->off, c->lo + j, c->out + j * TASR_FBANK_BINS);
    }
}

void tasr_fbank_frames_at(const TasrExec *ex, const TasrFbank *fb, const float *x, size_t x_len,
                          size_t off, size_t lo, size_t hi, float *out) {
    if (!fb || !out || hi <= lo) return;
    size_t n = hi - lo;
    size_t nblk = (n + 63u) / 64u;
    TasrFbankCtx ctx = { fb, x, x_len, off, lo, hi, out };
    tasr_exec_run(ex, nblk, n * 10000u, tasr_fbank_task, &ctx);
}

/* -------------------------------------------------------------------------
 * Whisper 400-pt Hann-Windowed Log-Mel Spectrogram (exact match to lid/mod.rs)
 * ------------------------------------------------------------------------- */

#define TASR_W_NFFT 400u
#define TASR_W_HOP  160u
#define TASR_W_BINS 201u
#define TASR_W_MAXS (30u * 16000u)

typedef struct {
    float hann[TASR_W_NFFT];
    float tw16_r[8], tw16_i[8];
    float tw25_r[25], tw25_i[25];
    float tw400_r[TASR_W_NFFT], tw400_i[TASR_W_NFFT];
} TasrFft400;

static void tasr_fft400_init(TasrFft400 *f) {
    for (size_t n = 0; n < TASR_W_NFFT; n++) {
        f->hann[n] = (float)(0.5 - 0.5 * cos(2.0 * TASR_PI * (double)n / (double)TASR_W_NFFT));
    }
    for (size_t k = 0; k < 8u; k++) {
        double a = -2.0 * TASR_PI * (double)k / 16.0;
        f->tw16_r[k] = (float)cos(a);
        f->tw16_i[k] = (float)sin(a);
    }
    for (size_t k = 0; k < 25u; k++) {
        double a = -2.0 * TASR_PI * (double)k / 25.0;
        f->tw25_r[k] = (float)cos(a);
        f->tw25_i[k] = (float)sin(a);
    }
    for (size_t k = 0; k < TASR_W_NFFT; k++) {
        double a = -2.0 * TASR_PI * (double)k / (double)TASR_W_NFFT;
        f->tw400_r[k] = (float)cos(a);
        f->tw400_i[k] = (float)sin(a);
    }
}

static inline void tasr_fft5(float r[5], float i[5]) {
    const float C1 =  0.309017f;
    const float S1 =  0.9510565f;
    const float C2 = -0.809017f;
    const float S2 =  0.58778524f;
    float t1r = r[1] + r[4], t1i = i[1] + i[4];
    float t2r = r[2] + r[3], t2i = i[2] + i[3];
    float t3r = r[1] - r[4], t3i = i[1] - i[4];
    float t4r = r[2] - r[3], t4i = i[2] - i[3];
    float r0 = r[0], i0 = i[0];
    r[0] = r0 + t1r + t2r;
    i[0] = i0 + t1i + t2i;
    float m1r = r0 + C1 * t1r + C2 * t2r, m1i = i0 + C1 * t1i + C2 * t2i;
    float m2r = r0 + C2 * t1r + C1 * t2r, m2i = i0 + C2 * t1i + C1 * t2i;
    float s1r = S1 * t3i + S2 * t4i, s1i = -(S1 * t3r + S2 * t4r);
    float s2r = S2 * t3i - S1 * t4i, s2i = -(S2 * t3r - S1 * t4r);
    r[1] = m1r + s1r; i[1] = m1i + s1i;
    r[4] = m1r - s1r; i[4] = m1i - s1i;
    r[2] = m2r + s2r; i[2] = m2i + s2i;
    r[3] = m2r - s2r; i[3] = m2i - s2i;
}

static void tasr_fft400_power(const TasrFft400 *f, const float x[TASR_W_NFFT], float out[TASR_W_BINS]) {
    static const uint8_t bitrev16[16] = { 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 };
    float gr[16][25], gi[16][25];
    for (size_t n2 = 0; n2 < 25u; n2++) {
        float rr[16], ii[16];
        memset(ii, 0, sizeof(ii));
        for (size_t n1 = 0; n1 < 16u; n1++) {
            size_t idx = 25u * n1 + n2;
            rr[bitrev16[n1]] = x[idx] * f->hann[idx];
        }
        for (size_t s = 0; s < 16u; s += 2u) {
            float a = rr[s], b = rr[s + 1u];
            rr[s] = a + b;
            rr[s + 1u] = a - b;
        }
        for (size_t len = 4u; len <= 16u; len <<= 1) {
            size_t half = len >> 1;
            size_t step = 16u / len;
            for (size_t s = 0; s < 16u; s += len) {
                for (size_t k = 0; k < half; k++) {
                    float c = f->tw16_r[k * step], d = f->tw16_i[k * step];
                    size_t a = s + k, b = a + half;
                    float xr = rr[b] * c - ii[b] * d;
                    float xi = rr[b] * d + ii[b] * c;
                    rr[b] = rr[a] - xr;
                    ii[b] = ii[a] - xi;
                    rr[a] += xr;
                    ii[a] += xi;
                }
            }
        }
        for (size_t k1 = 0; k1 < 16u; k1++) {
            size_t twi = (k1 * n2) % TASR_W_NFFT;
            float c = f->tw400_r[twi], d = f->tw400_i[twi];
            gr[k1][n2] = rr[k1] * c - ii[k1] * d;
            gi[k1][n2] = rr[k1] * d + ii[k1] * c;
        }
    }
    for (size_t k1 = 0; k1 < 16u; k1++) {
        const float *ar = gr[k1], *ai = gi[k1];
        float tr[5][5], ti[5][5];
        for (size_t m2 = 0; m2 < 5u; m2++) {
            float r[5] = { ar[m2], ar[5 + m2], ar[10 + m2], ar[15 + m2], ar[20 + m2] };
            float i[5] = { ai[m2], ai[5 + m2], ai[10 + m2], ai[15 + m2], ai[20 + m2] };
            tasr_fft5(r, i);
            for (size_t q1 = 0; q1 < 5u; q1++) {
                size_t twi = (q1 * m2) % 25u;
                float c = f->tw25_r[twi], d = f->tw25_i[twi];
                tr[q1][m2] = r[q1] * c - i[q1] * d;
                ti[q1][m2] = r[q1] * d + i[q1] * c;
            }
        }
        for (size_t q1 = 0; q1 < 5u; q1++) {
            tasr_fft5(tr[q1], ti[q1]);
            for (size_t q2 = 0; q2 < 5u; q2++) {
                size_t k2 = 5u * q2 + q1;
                size_t k = 16u * k2 + k1;
                if (k < TASR_W_BINS) {
                    out[k] = tr[q1][q2] * tr[q1][q2] + ti[q1][q2] * ti[q1][q2];
                }
            }
        }
    }
}

typedef struct {
    const TasrFft400 *fft;
    const float      *x;
    size_t            padded;
    size_t            frames;
    float            *power;
} TasrWhisperPwrCtx;

static void tasr_whisper_pwr_task(void *vctx, size_t blk) {
    const TasrWhisperPwrCtx *c = (const TasrWhisperPwrCtx *)vctx;
    size_t t0 = blk * 64u;
    size_t t1 = t0 + 64u;
    if (t1 > c->frames) t1 = c->frames;
    ptrdiff_t last = (ptrdiff_t)c->padded - 1;
    float win[TASR_W_NFFT];
    for (size_t t = t0; t < t1; t++) {
        ptrdiff_t start = (ptrdiff_t)(t * TASR_W_HOP) - (ptrdiff_t)(TASR_W_NFFT / 2u);
        if (start >= 0 && (size_t)start + TASR_W_NFFT <= c->padded) {
            memcpy(win, c->x + (size_t)start, TASR_W_NFFT * sizeof(float));
        } else {
            for (size_t k = 0; k < TASR_W_NFFT; k++) {
                ptrdiff_t idx = start + (ptrdiff_t)k;
                if (idx < 0) idx = -idx;
                if (idx > last) idx = 2 * last - idx;
                if (idx < 0) idx = 0;
                if (idx > last) idx = last;
                win[k] = c->x[(size_t)idx];
            }
        }
        tasr_fft400_power(c->fft, win, c->power + t * TASR_W_BINS);
    }
}

int tasr_whisper_log_mel(const TasrExec *ex, const TasrPacked *mel_filters, size_t n_mels,
                         const float *audio, size_t n_samples, int exact_30s,
                         float **out_mel, size_t *out_frames) {
    if (!mel_filters || !out_mel || !out_frames || n_mels == 0 ||
        mel_filters->n != n_mels || mel_filters->k != TASR_W_BINS) {
        return -1;
    }
    *out_mel = NULL;
    *out_frames = 0;

    size_t n = (n_samples < TASR_W_MAXS) ? n_samples : TASR_W_MAXS;
    size_t padded;
    if (exact_30s) {
        padded = TASR_W_MAXS;
    } else {
        size_t enc_frames = (n + 2u * TASR_W_HOP - 1u) / (2u * TASR_W_HOP);
        if (enc_frames < 1u) enc_frames = 1u;
        padded = enc_frames * 2u * TASR_W_HOP;
    }
    size_t frames = padded / TASR_W_HOP;

    float *x = (float *)calloc(padded, sizeof(float));
    float *power = (float *)malloc(frames * TASR_W_BINS * sizeof(float));
    float *mel_tm = (float *)malloc(frames * n_mels * sizeof(float));
    float *mel_cm = (float *)malloc(n_mels * frames * sizeof(float));
    if (!x || !power || !mel_tm || !mel_cm) {
        free(x); free(power); free(mel_tm); free(mel_cm);
        return -1;
    }
    if (n > 0 && audio) memcpy(x, audio, n * sizeof(float));

    TasrFft400 fft;
    tasr_fft400_init(&fft);
    TasrWhisperPwrCtx pctx = { &fft, x, padded, frames, power };
    tasr_exec_run(ex, (frames + 63u) / 64u, frames * 8000u, tasr_whisper_pwr_task, &pctx);
    free(x);

    tasr_gemm_into(ex, power, frames, mel_filters, NULL, mel_tm);
    free(power);

    const float log10_e = 0.43429448190325182765f;
    size_t total = frames * n_mels;
    float mx = -FLT_MAX;
    for (size_t i = 0; i < total; i++) {
        float v = mel_tm[i];
        v = tasr_ln(v > 1e-10f ? v : 1e-10f) * log10_e;
        mel_tm[i] = v;
        if (v > mx) mx = v;
    }
    float floor_v = mx - 8.0f;
    for (size_t t = 0; t < frames; t++) {
        const float *row = mel_tm + t * n_mels;
        for (size_t m = 0; m < n_mels; m++) {
            float v = row[m];
            if (v < floor_v) v = floor_v;
            mel_cm[m * frames + t] = (v + 4.0f) * 0.25f;
        }
    }
    free(mel_tm);

    *out_mel = mel_cm;
    *out_frames = frames;
    return 0;
}

/* -------------------------------------------------------------------------
 * Self-Test: Active SIMD Paths vs Portable C23 Reference
 * ------------------------------------------------------------------------- */

static void tasr_st_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static float tasr_st_rng(uint64_t *seed) {
    *seed = (*seed) * 6364136223846793005ull + 1442695040888963407ull;
    return ((float)((*seed) >> 33) / (float)(1ull << 31)) * 2.0f - 1.0f;
}

int tasr_kernels_selftest(char *err, size_t cap) {
    uint64_t seed = 42u;
    int status = 0;

    /* 1. FP32 TasrPacked GEMM vs reference */
    {
        const size_t m = 13u, n = 37u, k = 48u;
        float a[13u * 48u], b[37u * 48u], bias[37u];
        float got[13u * 37u], ref[13u * 37u];
        for (size_t i = 0; i < m * k; i++) a[i] = tasr_st_rng(&seed);
        for (size_t i = 0; i < n * k; i++) b[i] = tasr_st_rng(&seed);
        for (size_t i = 0; i < n; i++) bias[i] = tasr_st_rng(&seed);

        TasrPacked pk;
        if (tasr_packed_from_rows(&pk, b, n, k) != 0) {
            tasr_st_err(err, cap, "selftest: packed_from_rows failed");
            return -1;
        }
        tasr_gemm_into(NULL, a, m, &pk, bias, got);
        for (size_t r = 0; r < m; r++) {
            for (size_t j = 0; j < n; j++) {
                float s = bias[j];
                for (size_t p = 0; p < k; p++) s += a[r * k + p] * b[j * k + p];
                ref[r * n + j] = s;
            }
        }
        for (size_t i = 0; i < m * n; i++) {
            if (fabsf(got[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                tasr_st_err(err, cap, "selftest: FP32 GEMM mismatch at %zu: %g vs %g", i, got[i], ref[i]);
                tasr_packed_free(&pk);
                return -1;
            }
        }
        tasr_packed_free(&pk);
    }

    /* 2. Quantized INT4 & INT8 GEMM: active SIMD path vs portable reference */
    for (int mode = 0; mode < 2; mode++) {
        int is_int4 = (mode == 0);
        const size_t m = 7u, n = 19u, k = 80u, g = 16u; /* exercises 32B + 16B tail */
        const size_t ng = k / g;
        float a[7u * 80u], bias[19u], scales[19u * 5u];
        int8_t w[19u * 80u];
        float got[7u * 19u], ref[7u * 19u];
        int8_t aq_ref[7u * 80u], aq_act[7u * 80u];
        float as_ref[7u * 5u], as_act[7u * 5u];
        int32_t sm_ref[7u * 5u], sm_act[7u * 5u];

        for (size_t i = 0; i < m * k; i++) a[i] = tasr_st_rng(&seed) * 3.0f;
        for (size_t i = 0; i < n; i++) bias[i] = tasr_st_rng(&seed);
        for (size_t i = 0; i < n * ng; i++) scales[i] = 0.01f + fabsf(tasr_st_rng(&seed)) * 0.05f;
        for (size_t i = 0; i < n * k; i++) {
            float v = tasr_st_rng(&seed) * (is_int4 ? 8.0f : 128.0f);
            int iv = (int)floorf(v);
            if (is_int4) { if (iv < -8) iv = -8; if (iv > 7) iv = 7; }
            else         { if (iv < -128) iv = -128; if (iv > 127) iv = 127; }
            w[i] = (int8_t)iv;
        }

        TasrQuant q;
        if (tasr_quant_build(&q, n, k, g, is_int4, w, scales) != 0) {
            tasr_st_err(err, cap, "selftest: quant_build failed (int4=%d)", is_int4);
            return -1;
        }

        tasr_quant_act_ref(a, m, k, g, aq_ref, as_ref, sm_ref);
        tasr_quant_act(a, m, k, g, aq_act, as_act, sm_act);
        if (memcmp(aq_ref, aq_act, m * k) != 0) {
            tasr_st_err(err, cap, "selftest: activation quant mismatch (int4=%d)", is_int4);
            tasr_quant_free(&q);
            return -1;
        }

        tasr_quant_rows_ref(&q, aq_ref, as_ref, sm_ref, m, 0, n, bias, ref);
        tasr_quant_gemm_into(NULL, a, m, &q, bias, got);
        for (size_t i = 0; i < m * n; i++) {
            if (fabsf(got[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                tasr_st_err(err, cap, "selftest: Quant(int4=%d) mismatch at %zu: %g vs %g",
                            is_int4, i, got[i], ref[i]);
                tasr_quant_free(&q);
                return -1;
            }
        }
        tasr_quant_free(&q);
    }

    /* 3. QuantF GEMM vs reference */
    {
        const size_t m = 5u, n = 13u, k = 35u;
        float a[5u * 35u], bias[13u], scales[13u], got[5u * 13u], ref[5u * 13u];
        int8_t w[13u * 35u];
        for (size_t i = 0; i < m * k; i++) a[i] = tasr_st_rng(&seed);
        for (size_t i = 0; i < n; i++) { bias[i] = tasr_st_rng(&seed); scales[i] = 0.02f + fabsf(tasr_st_rng(&seed)); }
        for (size_t i = 0; i < n * k; i++) w[i] = (int8_t)((int)(tasr_st_rng(&seed) * 127.0f));

        TasrQuantF qf;
        if (tasr_quantf_build(&qf, n, k, w, scales) != 0) {
            tasr_st_err(err, cap, "selftest: quantf_build failed");
            return -1;
        }
        tasr_quantf_rows_ref(&qf, a, m, 0, n, bias, ref);
        tasr_quantf_gemm_into(NULL, a, m, &qf, bias, got);
        for (size_t i = 0; i < m * n; i++) {
            if (fabsf(got[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                tasr_st_err(err, cap, "selftest: QuantF mismatch at %zu: %g vs %g", i, got[i], ref[i]);
                tasr_quantf_free(&qf);
                return -1;
            }
        }
        tasr_quantf_free(&qf);
    }

    /* 4. Activations & Kaldi 80-bin Fbank sanity */
    {
        float v[33], ref_v[33];
        for (size_t i = 0; i < 33u; i++) {
            v[i] = ((float)i - 16.0f) * 0.35f;
            ref_v[i] = 0.25f * tasr_softplus(4.0f * v[i] - 1.0f) - 0.08f * v[i] - 0.07831542f;
        }
        tasr_swash_inplace(v, 33u);
        for (size_t i = 0; i < 33u; i++) {
            if (fabsf(v[i] - ref_v[i]) > 5e-6f * (1.0f + fabsf(ref_v[i]))) {
                tasr_st_err(err, cap, "selftest: swash mismatch at %zu: %g vs %g", i, v[i], ref_v[i]);
                return -1;
            }
        }

        TasrFbank fb;
        if (tasr_fbank_init(&fb) != 0) {
            tasr_st_err(err, cap, "selftest: fbank_init failed");
            return -1;
        }
        float pcm[640], f_sil[TASR_FBANK_BINS], f_tone[TASR_FBANK_BINS];
        memset(pcm, 0, sizeof(pcm));
        tasr_fbank_frame(&fb, pcm, 640u, 0, 1u, f_sil);
        for (size_t i = 0; i < 640u; i++) {
            pcm[i] = 0.5f * sinf(2.0f * (float)TASR_PI * 1000.0f * (float)i / 16000.0f);
        }
        tasr_fbank_frame(&fb, pcm, 640u, 0, 1u, f_tone);
        float sum_sil = 0.0f, sum_tone = 0.0f;
        for (size_t b = 0; b < TASR_FBANK_BINS; b++) {
            if (!isfinite(f_sil[b]) || !isfinite(f_tone[b])) {
                tasr_st_err(err, cap, "selftest: non-finite fbank output");
                tasr_fbank_free(&fb);
                return -1;
            }
            sum_sil += f_sil[b];
            sum_tone += f_tone[b];
        }
        tasr_fbank_free(&fb);
        if (!(sum_tone > sum_sil)) {
            tasr_st_err(err, cap, "selftest: fbank tone energy not above silence");
            status = -1;
        }
    }

    return status;
}
