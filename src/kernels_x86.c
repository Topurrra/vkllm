/* Kernels for x86-64 CPUs with AVX2 + FMA + F16C (Intel Haswell / AMD Zen and newer). */
#if defined(__x86_64__) || defined(_M_X64)
#include "kernels.h"
#include "platform.h"
#include "env.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <immintrin.h>

const char *kernels_cpu_check(void) {
    if (!cpu_has_avx2_fma_f16c())
        return "this CPU does not support AVX2/FMA/F16C (needs Intel Haswell (2013) / AMD Zen or newer)";
    return NULL;
}

uint16_t f32_to_f16(float f) {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_extract_epi16(h, 0);
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

#if defined(_MSC_VER)
#define FORCE_INLINE static __forceinline
#else
#define FORCE_INLINE static inline __attribute__((always_inline))
#endif

static inline int hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* ---- The order of the int8 activations. Each group of 8 whole blocks (256 values) is
   stored as 8 vectors of 32 bytes: vector 2i+h holds, in bytes 4k..4k+3, the values
   16h+4i .. 16h+4i+3 of block k. Weights put in the same order (tr8x4: a few shuffles per
   block, done once for all token rows) give every block its own 32-bit lane, so the 8
   multiplies of a group leave the 8 block sums side by side: no adding across lanes per
   block, which is what made several token rows at once (checking guesses) slow. Blocks after
   the last whole group keep the plain order. */

/* 8 pieces of 16 bytes at p, p+st, ..., p+7st -> o[i]: dword i of piece k in lane k */
FORCE_INLINE void tr8x4(const uint8_t *p, size_t st, __m256i o[4]) {
#define LD2(x, y) _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(x))), \
                                          _mm_loadu_si128((const __m128i *)(y)), 1)
    __m256i a0 = LD2(p, p + 4 * st), a1 = LD2(p + st, p + 5 * st);
    __m256i a2 = LD2(p + 2 * st, p + 6 * st), a3 = LD2(p + 3 * st, p + 7 * st);
#undef LD2
    __m256i t0 = _mm256_unpacklo_epi32(a0, a1), t1 = _mm256_unpackhi_epi32(a0, a1);
    __m256i t2 = _mm256_unpacklo_epi32(a2, a3), t3 = _mm256_unpackhi_epi32(a2, a3);
    o[0] = _mm256_unpacklo_epi64(t0, t2); o[1] = _mm256_unpackhi_epi64(t0, t2);
    o[2] = _mm256_unpacklo_epi64(t1, t3); o[3] = _mm256_unpackhi_epi64(t1, t3);
}
/* 8 blocks of 32 bytes in plain order -> the group order above */
static void to_group_order(const uint8_t *src, uint8_t *dst) {
    for (int h = 0; h < 2; h++) {
        __m256i o[4];
        tr8x4(src + 16 * h, QBLOCK, o);
        for (int i = 0; i < 4; i++) _mm256_storeu_si256((__m256i *)(dst + (2 * i + h) * 32), o[i]);
    }
}

FORCE_INLINE __m256i quantize_q8_vecs(__m256 v0, __m256 v1, __m256 v2, __m256 v3, float *d, float *sum) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(signbit, v0), _mm256_andnot_ps(signbit, v1)),
                             _mm256_max_ps(_mm256_andnot_ps(signbit, v2), _mm256_andnot_ps(signbit, v3)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = _mm_cvtss_f32(m4);
    float scale = amax / 127.0f;
    *d = scale;
    __m256 inv = _mm256_set1_ps(scale > 0 ? 1.0f / scale : 0.0f);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, inv), _MM_FROUND_TO_NEAREST_INT));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, inv), _MM_FROUND_TO_NEAREST_INT));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, inv), _MM_FROUND_TO_NEAREST_INT));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, inv), _MM_FROUND_TO_NEAREST_INT));
    /* pack 32-bit -> 16-bit -> 8-bit; packs interleave lanes, fix order with a permute */
    __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
    __m256i p = _mm256_packs_epi16(p01, p23);
    p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    *sum = (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), p), _mm256_set1_epi16(1)));
    return p;
}

FORCE_INLINE __m256i quantize_q8_block(const float *xb, float *d, float *sum) {
    return quantize_q8_vecs(_mm256_loadu_ps(xb), _mm256_loadu_ps(xb + 8),
                            _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24), d, sum);
}

void quantize_row_q8(const float *x, int8_t *q, float *d, int n) {
    int nb = n / QBLOCK, nb8 = nb & ~7;
    uint8_t grp[8 * QBLOCK];
    for (int b = 0; b < nb; b++) {
        __m256i p = quantize_q8_block(x + (size_t)b * QBLOCK, d + b, d + nb + b);
        if (b >= nb8) { _mm256_storeu_si256((__m256i *)(q + b * QBLOCK), p); continue; }
        _mm256_storeu_si256((__m256i *)(grp + (b & 7) * QBLOCK), p);
        if ((b & 7) == 7) to_group_order(grp, (uint8_t *)q + (b - 7) * QBLOCK);
    }
}

/* Fast AVX2+FMA expf(x) with Cody-Waite range reduction and degree-6 polynomial (< 2 ULP).
   Clamps x to [-87.33654475f, 88.0f] so 2^n stays strictly normal and exp(-g) never overflows
   to Inf/NaN when computing silu(g) = g / (1 + exp(-g)) for extreme negative g. */
FORCE_INLINE __m256 exp_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    const __m256 c6 = _mm256_set1_ps(1.3888888889e-3f);
    const __m256 c5 = _mm256_set1_ps(8.3333333333e-3f);
    const __m256 c4 = _mm256_set1_ps(4.1666666667e-2f);
    const __m256 c3 = _mm256_set1_ps(1.6666666667e-1f);
    const __m256 c2 = _mm256_set1_ps(5.0000000000e-1f);
    const __m256 one = _mm256_set1_ps(1.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);
    __m256i ni = _mm256_cvtps_epi32(n);
    __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
}

FORCE_INLINE __m256 swiglu_vec_avx2(__m256 g, __m256 u) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 denom = _mm256_add_ps(one, exp_avx2(_mm256_xor_ps(g, signbit)));
    return _mm256_mul_ps(_mm256_div_ps(g, denom), u);
}

static void swiglu_quant_q8_rows_scalar(const float *gu, int rows, int inter, int gu_stride,
                                        float *hs, int hs_stride, int8_t *q, float *d, int do_q) {
    const int nb = inter / QBLOCK;
    const size_t d_stride = XD_ROW(nb);
    for (int r = 0; r < rows; r++) {
        const float *g = gu + (size_t)r * (size_t)gu_stride;
        const float *u = g + inter;
        float *hr = hs ? hs + (size_t)r * (size_t)hs_stride : NULL;
        if (!do_q) {
            if (hr) {
                for (int i = 0; i < inter; i++) {
                    float gi = g[i];
                    hr[i] = (gi / (1.0f + expf(-gi))) * u[i];
                }
            }
            continue;
        }
        int8_t *qr = q + (size_t)r * (size_t)inter;
        float *dr = d + (size_t)r * d_stride;
        for (int b = 0; b < nb; b++) {
            float hb[QBLOCK], amax = 0.0f;
            int base = b * QBLOCK;
            for (int j = 0; j < QBLOCK; j++) {
                int i = base + j;
                float gi = g[i];
                float v = (gi / (1.0f + expf(-gi))) * u[i];
                hb[j] = v;
                if (hr) hr[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float scale = amax / 127.0f;
            float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            dr[b] = scale;
            int sum = 0;
            for (int j = 0; j < QBLOCK; j++) {
                int qv = (int)lrintf(hb[j] * inv);
                if (qv > 127) qv = 127;
                else if (qv < -127) qv = -127;
                qr[xq_pos(inter, base + j)] = (int8_t)qv;
                sum += qv;
            }
            dr[nb + b] = (float)sum;
        }
    }
}

void swiglu_quant_q8_rows(const float *gu, int rows, int inter, int gu_stride,
                          float *hs, int hs_stride, int8_t *q, float *d) {
    if (rows <= 0 || inter <= 0) return;
    const int do_q = (q != NULL && d != NULL && (inter % QBLOCK) == 0);
    if (!hs && !do_q) return;
    if ((inter % QBLOCK) != 0 || !cpu_has_avx2_fma_f16c()) {
        swiglu_quant_q8_rows_scalar(gu, rows, inter, gu_stride, hs, hs_stride, q, d, do_q);
        return;
    }
    const int nb = inter / QBLOCK, nb8 = nb & ~7;
    const size_t d_stride = XD_ROW(nb);
    uint8_t grp[8 * QBLOCK];
    for (int r = 0; r < rows; r++) {
        const float *g = gu + (size_t)r * (size_t)gu_stride;
        const float *u = g + inter;
        float *hr = hs ? hs + (size_t)r * (size_t)hs_stride : NULL;
        int8_t *qr = do_q ? q + (size_t)r * (size_t)inter : NULL;
        float *dr = do_q ? d + (size_t)r * d_stride : NULL;
        for (int b = 0; b < nb; b++) {
            const size_t off = (size_t)b * QBLOCK;
            __m256 h0 = swiglu_vec_avx2(_mm256_loadu_ps(g + off),      _mm256_loadu_ps(u + off));
            __m256 h1 = swiglu_vec_avx2(_mm256_loadu_ps(g + off + 8),  _mm256_loadu_ps(u + off + 8));
            __m256 h2 = swiglu_vec_avx2(_mm256_loadu_ps(g + off + 16), _mm256_loadu_ps(u + off + 16));
            __m256 h3 = swiglu_vec_avx2(_mm256_loadu_ps(g + off + 24), _mm256_loadu_ps(u + off + 24));
            if (hr) {
                _mm256_storeu_ps(hr + off,      h0);
                _mm256_storeu_ps(hr + off + 8,  h1);
                _mm256_storeu_ps(hr + off + 16, h2);
                _mm256_storeu_ps(hr + off + 24, h3);
            }
            if (do_q) {
                __m256i p = quantize_q8_vecs(h0, h1, h2, h3, dr + b, dr + nb + b);
                if (b >= nb8) { _mm256_storeu_si256((__m256i *)(qr + off), p); continue; }
                _mm256_storeu_si256((__m256i *)(grp + (b & 7) * QBLOCK), p);
                if ((b & 7) == 7) to_group_order(grp, (uint8_t *)qr + (size_t)(b - 7) * QBLOCK);
            }
        }
    }
}

#if KERNEL_Q8_PACK_GROUP
/* The two halves of each block travel together through the 8x8 dword
   transpose. The old order (dword 0, 4, 1, 5, ... across blocks);
   no alternate activation format or mathematical approximation. */
void quantize_row_q8_grouped(const float *x, int8_t *q, float *d, int n) {
    int nb = n / QBLOCK, b = 0;
    for (; b + 8 <= nb; b += 8) {
        __m256i v[8];
        for (int k = 0; k < 8; k++)
            v[k] = quantize_q8_block(x + (size_t)(b + k) * QBLOCK, d + b + k, d + nb + b + k);
        __m256i u0 = _mm256_unpacklo_epi32(v[0], v[1]), u1 = _mm256_unpackhi_epi32(v[0], v[1]);
        __m256i u2 = _mm256_unpacklo_epi32(v[2], v[3]), u3 = _mm256_unpackhi_epi32(v[2], v[3]);
        __m256i u4 = _mm256_unpacklo_epi32(v[4], v[5]), u5 = _mm256_unpackhi_epi32(v[4], v[5]);
        __m256i u6 = _mm256_unpacklo_epi32(v[6], v[7]), u7 = _mm256_unpackhi_epi32(v[6], v[7]);
        __m256i top[4] = {_mm256_unpacklo_epi64(u0, u2), _mm256_unpackhi_epi64(u0, u2),
                          _mm256_unpacklo_epi64(u1, u3), _mm256_unpackhi_epi64(u1, u3)};
        __m256i bot[4] = {_mm256_unpacklo_epi64(u4, u6), _mm256_unpackhi_epi64(u4, u6),
                          _mm256_unpacklo_epi64(u5, u7), _mm256_unpackhi_epi64(u5, u7)};
        int8_t *out = q + (size_t)b * QBLOCK;
        for (int j = 0; j < 4; j++) {
            _mm256_storeu_si256((__m256i *)(out + 64 * j), _mm256_permute2x128_si256(top[j], bot[j], 0x20));
            _mm256_storeu_si256((__m256i *)(out + 64 * j + 32), _mm256_permute2x128_si256(top[j], bot[j], 0x31));
        }
    }
    for (; b < nb; b++) {
        __m256i p = quantize_q8_block(x + (size_t)b * QBLOCK, d + b, d + nb + b);
        _mm256_storeu_si256((__m256i *)(q + (size_t)b * QBLOCK), p); /* old plain tail */
    }
}
#endif

/* ---- dot products */
static inline __m256i unpack_q4(const uint8_t *p) {
    __m128i b = _mm_loadu_si128((const __m128i *)p);
    __m256i v = _mm256_set_m128i(_mm_srli_epi16(b, 4), b);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    return _mm256_sub_epi8(v, _mm256_set1_epi8(8));
}

/* IQ4_NL: a nibble is an index into a table of 16 signed int8 values; the weights come out signed (like Q8) */
static inline __m256i iq4nl_table(void) {
    return _mm256_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
}
static inline __m256i unpack_iq4nl(const uint8_t *p) {
    __m128i b = _mm_loadu_si128((const __m128i *)p);
    __m256i v = _mm256_set_m128i(_mm_srli_epi16(b, 4), b);
    return _mm256_shuffle_epi8(iq4nl_table(), _mm256_and_si256(v, _mm256_set1_epi8(0x0F)));
}

/* KF4: the 16-level grid, same unpacking as IQ4_NL with its own table */
static inline __m256i kf4_table(void) {
    return _mm256_setr_epi8(-127, -96, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 96, 127,
                            -127, -96, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 96, 127);
}
static inline __m256i unpack_kf4(const uint8_t *p) {
    __m128i b = _mm_loadu_si128((const __m128i *)p);
    __m256i v = _mm256_set_m128i(_mm_srli_epi16(b, 4), b);
    return _mm256_shuffle_epi8(kf4_table(), _mm256_and_si256(v, _mm256_set1_epi8(0x0F)));
}

/* block b of a Q2 row -> 32 weights (-2..1), for blocks after the last whole group of 8:
   bits 2k..2k+1 of its 4-block group's 32 bytes, k = b%4 */
static inline __m256i unpack_q2(const uint8_t *q, int b) {
    __m256i g = _mm256_srl_epi16(_mm256_loadu_si256((const __m256i *)(q + (b >> 2) * 32)), _mm_cvtsi32_si128(2 * (b & 3)));
    return _mm256_sub_epi8(_mm256_and_si256(g, _mm256_set1_epi8(3)), _mm256_set1_epi8(2));
}

/* Signed int8 x int8 for one block in plain order: |w| * (y with the sign of w) fits maddubs. */
FORCE_INLINE __m256i dot_i8_block(__m256i w, __m256i y) {
    __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(y, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}
FORCE_INLINE __m256i load_w(const uint8_t *q, int b, int mode) {
    return mode == 1 ? unpack_q4(q + b * 16) : mode == 2 ? unpack_q2(q, b) : mode == 5 ? unpack_iq4nl(q + b * 16)
         : mode == 6 ? unpack_kf4(q + b * 16)
                     : _mm256_loadu_si256((const __m256i *)(q + b * QBLOCK));
}

/* One group of 8 blocks of weights in the group order: w[2i+h], lane k = block k.
   Q4 (16 bytes per block; byte j holds value j in its low half, j+16 in its high half) and
   Q2 come out unsigned (0..15, 0..3: the offset is taken off with the activation sums),
   Q8 signed. */
FORCE_INLINE void group_q4(const uint8_t *q, __m256i w[8]) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256i p[4];
    tr8x4(q, 16, p);
    for (int i = 0; i < 4; i++) {
        w[2 * i] = _mm256_and_si256(p[i], m4);
        w[2 * i + 1] = _mm256_and_si256(_mm256_srli_epi16(p[i], 4), m4);
    }
}
FORCE_INLINE void group_iq4nl(const uint8_t *q, __m256i w[8]) {   /* signed, like group_q8 */
    group_q4(q, w);
    const __m256i lut = iq4nl_table();
    for (int i = 0; i < 8; i++) w[i] = _mm256_shuffle_epi8(lut, w[i]);
}
FORCE_INLINE void group_kf4(const uint8_t *q, __m256i w[8]) {   /* signed, the KF4 levels */
    group_q4(q, w);
    const __m256i lut = kf4_table();
    for (int i = 0; i < 8; i++) w[i] = _mm256_shuffle_epi8(lut, w[i]);
}
FORCE_INLINE void group_q8(const uint8_t *q, __m256i w[8]) {
    __m256i p[4];
    for (int h = 0; h < 2; h++) {
        tr8x4(q + 16 * h, QBLOCK, p);
        for (int i = 0; i < 4; i++) w[2 * i + h] = p[i];
    }
}
/* Q2 (built at load, see quantize_row_q2): a group is two 32-byte vectors; bits 2i..2i+1 of
   vector h hold the values of activation vector 2i+h */
FORCE_INLINE void group_q2(const uint8_t *q, __m256i w[8]) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i g0 = _mm256_loadu_si256((const __m256i *)q), g1 = _mm256_loadu_si256((const __m256i *)(q + 32));
    w[0] = _mm256_and_si256(g0, m3);                        w[1] = _mm256_and_si256(g1, m3);
    w[2] = _mm256_and_si256(_mm256_srli_epi16(g0, 2), m3);  w[3] = _mm256_and_si256(_mm256_srli_epi16(g1, 2), m3);
    w[4] = _mm256_and_si256(_mm256_srli_epi16(g0, 4), m3);  w[5] = _mm256_and_si256(_mm256_srli_epi16(g1, 4), m3);
    w[6] = _mm256_srli_epi16(_mm256_andnot_si256(_mm256_set1_epi8(0x3F), g0), 6);
    w[7] = _mm256_srli_epi16(_mm256_andnot_si256(_mm256_set1_epi8(0x3F), g1), 6);
}
/* Q3 / Q2A: the low two bits come out of group_q2's layout; Q3 adds the high bit from the third vector H (bit v of a
   byte = the high bit of the weight that goes into w[v]). Unsigned weights 0..7 / 0..3 (the minimum is taken off with the
   activation sums, like the offset of Q4). */
FORCE_INLINE void group_q3(const uint8_t *q, __m256i w[8]) {
    group_q2(q, w);
    const __m256i H = _mm256_loadu_si256((const __m256i *)(q + 64)), one = _mm256_set1_epi8(1);
#define HI(i) w[i] = _mm256_or_si256(w[i], _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(H, i), one), 2))
    HI(0); HI(1); HI(2); HI(3); HI(4); HI(5); HI(6); HI(7);
#undef HI
}
/* The 4-row kernel's loaders: the four vectors 2i+h (i = 0..3) of one group, from the half-group's
   own 32-byte vector (vector 2i+h of a Q3 / Q2A group puts weights 16h+4i..16h+4i+3 of each
   block in bits 2i..2i+1 of its bytes), and, for Q3, the high bits from the group's third vector. */
FORCE_INLINE void group_q2_h(const uint8_t *q, int h, __m256i w[4]) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i g = _mm256_loadu_si256((const __m256i *)(q + 32 * h));
    w[0] = _mm256_and_si256(g, m3);
    w[1] = _mm256_and_si256(_mm256_srli_epi16(g, 2), m3);
    w[2] = _mm256_and_si256(_mm256_srli_epi16(g, 4), m3);
    w[3] = _mm256_srli_epi16(_mm256_andnot_si256(_mm256_set1_epi8(0x3F), g), 6);
}
FORCE_INLINE void group_q3_h(const uint8_t *q, int h, __m256i w[4]) {
    group_q2_h(q, h, w);
    const __m256i H = _mm256_loadu_si256((const __m256i *)(q + 64)), one = _mm256_set1_epi8(1);
    for (int i = 0; i < 4; i++)
        w[i] = _mm256_or_si256(w[i], _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(H, 2 * i + h), one), 2));
}
/* Unpack 8 bytes of one WT_TQ2 block -> 32 signed int8 weights {-1, 0, +1} in plain order. */
FORCE_INLINE __m256i unpack_tq2(const uint8_t *qb) {
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i tbl0 = _mm_setr_epi8(-1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0);
    const __m128i tbl1 = _mm_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0);
    __m128i r    = _mm_loadl_epi64((const __m128i *)qb);
    __m128i lo_n = _mm_and_si128(r, m0f);
    __m128i hi_n = _mm_and_si128(_mm_srli_epi16(r, 4), m0f);
    __m128i c0 = _mm_shuffle_epi8(tbl0, lo_n);
    __m128i c1 = _mm_shuffle_epi8(tbl1, lo_n);
    __m128i c2 = _mm_shuffle_epi8(tbl0, hi_n);
    __m128i c3 = _mm_shuffle_epi8(tbl1, hi_n);
    __m128i p01 = _mm_unpacklo_epi8(c0, c1);
    __m128i p23 = _mm_unpacklo_epi8(c2, c3);
    return _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23), _mm_unpacklo_epi16(p01, p23));
}

FORCE_INLINE void tq2_expand_pair(__m128i r, __m128i tbl0, __m128i tbl1, __m128i m0f,
                                  __m256i *w_a, __m256i *w_b) {
    __m128i lo_n = _mm_and_si128(r, m0f);
    __m128i hi_n = _mm_and_si128(_mm_srli_epi16(r, 4), m0f);
    __m128i c0 = _mm_shuffle_epi8(tbl0, lo_n);
    __m128i c1 = _mm_shuffle_epi8(tbl1, lo_n);
    __m128i c2 = _mm_shuffle_epi8(tbl0, hi_n);
    __m128i c3 = _mm_shuffle_epi8(tbl1, hi_n);
    __m128i p01_a = _mm_unpacklo_epi8(c0, c1);
    __m128i p23_a = _mm_unpacklo_epi8(c2, c3);
    *w_a = _mm256_set_m128i(_mm_unpackhi_epi16(p01_a, p23_a), _mm_unpacklo_epi16(p01_a, p23_a));
    __m128i p01_b = _mm_unpackhi_epi8(c0, c1);
    __m128i p23_b = _mm_unpackhi_epi8(c2, c3);
    *w_b = _mm256_set_m128i(_mm_unpackhi_epi16(p01_b, p23_b), _mm_unpacklo_epi16(p01_b, p23_b));
}

/* Unpack 8 consecutive WT_TQ2 blocks (64 bytes) -> 8 unsigned vectors w[0..7] ({0,1,2}) in x86 group order. */
FORCE_INLINE void group_tq2(const uint8_t *q, __m256i w[8]) {
    const __m128i shuf = _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i tbl0 = _mm_setr_epi8(0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1);
    const __m128i tbl1 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1);
    __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(q +  0)), shuf);
    __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(q + 16)), shuf);
    __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(q + 32)), shuf);
    __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(q + 48)), shuf);
    __m128i u0 = _mm_unpacklo_epi16(s0, s1), u1 = _mm_unpackhi_epi16(s0, s1);
    __m128i u2 = _mm_unpacklo_epi16(s2, s3), u3 = _mm_unpackhi_epi16(s2, s3);
    tq2_expand_pair(_mm_unpacklo_epi32(u0, u2), tbl0, tbl1, m0f, &w[0], &w[2]);
    tq2_expand_pair(_mm_unpackhi_epi32(u0, u2), tbl0, tbl1, m0f, &w[4], &w[6]);
    tq2_expand_pair(_mm_unpacklo_epi32(u1, u3), tbl0, tbl1, m0f, &w[1], &w[3]);
    tq2_expand_pair(_mm_unpackhi_epi32(u1, u3), tbl0, tbl1, m0f, &w[5], &w[7]);
}

/* The row kernel in three versions: plain AVX2, and with the VNNI int8 multiply-add of newer
   CPUs: AVX-VNNI (Intel 12th gen and newer, AMD Zen 5) or AVX512-VNNI on 256-bit vectors
   (AMD Zen 4, Intel 11th gen). Chosen at start-up (kernels_init); VKLLM_ISA=avx2 forces
   the plain one. The VNNI versions need GCC 11+ or Clang 12+ (a Visual Studio build uses
   plain AVX2). */
/* Repacked weight IDs are shared in core/public/weight_layout.h.
   These mode numbers are private to the x86 row kernel. */
enum { KQ_RPQ8 = 7, KQ_RPQ4 = 8, KQ_RPKF4 = 9, KQ_TQ2 = 10 };

#define VARIANT avx2
#define ATTR
#include "kernels_x86_dot.h"
#if (defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define HAVE_VNNI_BUILD 1
#define VARIANT avxvnni
#define ATTR __attribute__((target("avx2,fma,f16c,avxvnni")))
#define DPBUSD(acc, a, b) _mm256_dpbusd_avx_epi32(acc, a, b)
#include "kernels_x86_dot.h"
#define VARIANT vnni512
#define ATTR __attribute__((target("avx2,fma,f16c,avx512vnni,avx512vl")))
#define DPBUSD(acc, a, b) _mm256_dpbusd_epi32(acc, a, b)
#include "kernels_x86_dot.h"
#endif

typedef void (*kq_fn)(const uint8_t *, int, int, const int8_t *, const float *, int, float *, int);
static kq_fn g_kq = kq_dot_avx2;
/* the 4-row versions of the same kernel (see kq_dot_quant4) */
typedef void (*kq_fn4)(const uint8_t *, size_t, int, int, const int8_t *, const float *, int, float *, int);
static kq_fn4 g_kq4 = kq_dot4_avx2;
/* the 4-row versions of the Q3 / Q2A row kernel (see kq_dot_asym4) */
static kq_fn4 g_kqa4 = kq_dot_asym4_avx2;
/* the repacked 4-row blocks (Task 4.7.1): one sequential pointer, no row stride (see kq_dot_rp4) */
typedef void (*kq_rp4_fn)(const uint8_t *, int, int, const int8_t *, const float *, int, float *, int);
static kq_rp4_fn g_kqr4 = kq_rp4_avx2;
#if KERNEL_RP4_Q4_PREFILL8
typedef void (*kq_rp4_p8_fn)(const uint8_t *, int, const int8_t *, const float *, int, float *);
static kq_rp4_p8_fn g_kqr4_p8 = kq_rp4_q4_prefill8_avx2;
#endif
static const char *g_isa = "AVX2";
void kernels_init_isa(void) {
#if KERNEL_RP4_Q4_PREFILL8
    g_kqr4_p8 = kq_rp4_q4_prefill8_avx2;
#endif
#ifdef HAVE_VNNI_BUILD
    const char *e = env_get("ISA");
    int v = cpu_x86_vnni();
    if (e && !strcmp(e, "avx2")) v = 0;
    else if (e && !strcmp(e, "avx512vnni") && v) v = cpu_x86_vnni_512() ? 2 : v;
    if (v == 1) {
        g_kq = kq_dot_avxvnni; g_kq4 = kq_dot4_avxvnni; g_kqa4 = kq_dot_asym4_avxvnni; g_kqr4 = kq_rp4_avxvnni;
#if KERNEL_RP4_Q4_PREFILL8
        g_kqr4_p8 = kq_rp4_q4_prefill8_avxvnni;
#endif
        g_isa = "AVX2 + AVX-VNNI";
    } else if (v == 2) {
        g_kq = kq_dot_vnni512; g_kq4 = kq_dot4_vnni512; g_kqa4 = kq_dot_asym4_vnni512; g_kqr4 = kq_rp4_vnni512;
#if KERNEL_RP4_Q4_PREFILL8
        g_kqr4_p8 = kq_rp4_q4_prefill8_vnni512;
#endif
        g_isa = "AVX2 + AVX512-VNNI";
    }
#endif
#if KERNEL_RP4_Q4_PREFILL8
    {
        const char *p8 = env_get("RP4_PREFILL8");
        if (p8 && !strcmp(p8, "0")) g_kqr4_p8 = NULL;
    }
#endif
}
const char *kernels_isa(void) { return g_isa; }
#if KERNEL_RP4_Q4_PREFILL8
int kernels_rp4_q4_prefill8_available(void) { return g_kqr4_p8 != NULL; }
void kq_dot_rp4_q4_prefill8(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *out) {
    g_kqr4_p8(row, nb, xq, xd, cols, out);
}
#endif

void kq_dot_quant(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    g_kq(row, nb, nt, xq, xd, cols, res, mode);
}

/* four weight rows at once (rows are row_bytes apart): res[i * nt + t] = dot(row i, x_t).
   mode: 0 = Q8, 1 = Q4, 5 = IQ4_NL, 6 = KF4. */
void kq_dot_quant4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    g_kq4(row, row_bytes, nb, nt, xq, xd, cols, res, mode);
}

/* the repacked 4-row block of rows 4r..4r+3, one contiguous pointer (Task 4.7.1):
   res[i * nt + t] = dot(row i, x_t). mode: 7 = RP_Q8, 8 = RP_Q4, 9 = RP_KF4. */
void kq_dot_rp4(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    g_kqr4(row, nb, nt, xq, xd, cols, res, mode);
}

/* four Q3 / Q2A weight rows at once (rows are row_bytes apart): res[i * nt + t] = dot(row i, x_t).
   mode: 3 = Q3, 4 = Q2A. */
void kq_dot_asym4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    g_kqa4(row, row_bytes, nb, nt, xq, xd, cols, res, mode);
}

float dot_f32(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float s = hsum256(_mm256_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void axpy_f32(float *y, float a, const float *x, int n) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * x[i];
}

/* A Q8 cache row has a prefix of nb half scales followed by nb signed 32-byte
   blocks. Scale loads need no alignment; byte loads consume exactly eight
   bytes even at the very end of the row. Convert the stored scale, not a
   recomputed scale, and form the same FP32 dequantized value before the FMA. */
FORCE_INLINE __m256 kv_q8_scale(const uint8_t *p) {
    uint16_t bits;
    memcpy(&bits, p, sizeof(bits));
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int)bits)));
}
FORCE_INLINE __m256 kv_q8_values8(const uint8_t *p, __m256 d) {
    __m128i b = _mm_loadl_epi64((const __m128i *)p);
    return _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)));
}

float kv_q8_dot_x86(const float *q, const uint8_t *row, int nb) {
    const uint8_t *p = row + (size_t)nb * 2;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, p += QBLOCK, q += QBLOCK) {
        __m256 d = kv_q8_scale(row + (size_t)b * 2);
        /* Match dot_f32's two ascending streams and horizontal reduction. */
        for (int i = 0; i < QBLOCK; i += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q+i),   kv_q8_values8(p+i,   d), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q+i+8), kv_q8_values8(p+i+8, d), s1);
        }
    }
    return hsum256(_mm256_add_ps(s0, s1));
}

void kv_q8_axpy_x86(float *y, float a, const uint8_t *row, int nb) {
    const uint8_t *p = row + (size_t)nb * 2;
    __m256 va = _mm256_set1_ps(a);
    for (int b = 0; b < nb; b++, p += QBLOCK, y += QBLOCK) {
        __m256 d = kv_q8_scale(row + (size_t)b * 2);
        for (int i = 0; i < QBLOCK; i += 8) {
            __m256 x = kv_q8_values8(p+i, d);
            _mm256_storeu_ps(y+i, _mm256_fmadd_ps(va, x, _mm256_loadu_ps(y+i)));
        }
    }
}

/* Paired queries keep separate copies of the single-dot reduction; only the
   dequantized key is shared. Do not combine either query's partial sums early. */
void kv_q8_dot2_x86(const float *q0, const float *q1, const uint8_t *row, int nb, float out[2]) {
    const uint8_t *p = row + (size_t)nb * 2;
    __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
    __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, p += QBLOCK, q0 += QBLOCK, q1 += QBLOCK) {
        __m256 d = kv_q8_scale(row + (size_t)b * 2);
        for (int i = 0; i < QBLOCK; i += 16) {
            __m256 lo = kv_q8_values8(p+i, d), hi = kv_q8_values8(p+i+8, d);
            s00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0+i),   lo, s00);
            s01 = _mm256_fmadd_ps(_mm256_loadu_ps(q0+i+8), hi, s01);
            s10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1+i),   lo, s10);
            s11 = _mm256_fmadd_ps(_mm256_loadu_ps(q1+i+8), hi, s11);
        }
    }
    out[0] = hsum256(_mm256_add_ps(s00, s01));
    out[1] = hsum256(_mm256_add_ps(s10, s11));
}

void kv_q8_axpy2_x86(float *y0, float a0, float *y1, float a1, const uint8_t *row, int nb) {
    const uint8_t *p = row + (size_t)nb * 2;
    __m256 va0 = _mm256_set1_ps(a0), va1 = _mm256_set1_ps(a1);
    for (int b = 0; b < nb; b++, p += QBLOCK, y0 += QBLOCK, y1 += QBLOCK) {
        __m256 d = kv_q8_scale(row + (size_t)b * 2);
        for (int i = 0; i < QBLOCK; i += 8) {
            __m256 x = kv_q8_values8(p+i, d);
            _mm256_storeu_ps(y0+i, _mm256_fmadd_ps(va0, x, _mm256_loadu_ps(y0+i)));
            _mm256_storeu_ps(y1+i, _mm256_fmadd_ps(va1, x, _mm256_loadu_ps(y1+i)));
        }
    }
}

/* The Gated DeltaNet kernel. The 128x128 state of a head is 64 KB, so it stays in the
   core's L2 cache; we stream over it twice per token (read pass, then update+output pass),
   64 value columns at a time so the accumulators live in registers. */
void gated_delta_step(float *S, const float *q, const float *k, const float *v,
                      float decay, float beta, float *out, int dk, int dv) {
    for (int j0 = 0; j0 < dv; j0 += 64) {
        int w = dv - j0 < 64 ? dv - j0 : 64;
        if (w == 64) {
            __m256 acc[8];
            for (int c = 0; c < 8; c++) acc[c] = _mm256_setzero_ps();
            for (int i = 0; i < dk; i++) {
                const float *Si = S + (size_t)i * dv + j0;
                __m256 ki = _mm256_set1_ps(k[i]);
                for (int c = 0; c < 8; c++) acc[c] = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 8 * c), ki, acc[c]);
            }
            /* delta = beta * (v - decay * S^T k) */
            __m256 vd = _mm256_set1_ps(decay), vb = _mm256_set1_ps(beta);
            __m256 delta[8], o[8];
            for (int c = 0; c < 8; c++) {
                __m256 kv = _mm256_mul_ps(acc[c], vd);
                delta[c] = _mm256_mul_ps(vb, _mm256_sub_ps(_mm256_loadu_ps(v + j0 + 8 * c), kv));
                o[c] = _mm256_setzero_ps();
            }
            for (int i = 0; i < dk; i++) {
                float *Si = S + (size_t)i * dv + j0;
                __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
                for (int c = 0; c < 8; c++) {
                    __m256 s = _mm256_fmadd_ps(ki, delta[c], _mm256_mul_ps(vd, _mm256_loadu_ps(Si + 8 * c)));
                    _mm256_storeu_ps(Si + 8 * c, s);
                    o[c] = _mm256_fmadd_ps(qi, s, o[c]);
                }
            }
            for (int c = 0; c < 8; c++) _mm256_storeu_ps(out + j0 + 8 * c, o[c]);
        } else {
            float kv[64], delta[64];
            for (int j = 0; j < w; j++) kv[j] = 0;
            for (int i = 0; i < dk; i++) for (int j = 0; j < w; j++) kv[j] += S[(size_t)i * dv + j0 + j] * k[i];
            for (int j = 0; j < w; j++) { delta[j] = beta * (v[j0 + j] - decay * kv[j]); out[j0 + j] = 0; }
            for (int i = 0; i < dk; i++)
                for (int j = 0; j < w; j++) {
                    float s = decay * S[(size_t)i * dv + j0 + j] + k[i] * delta[j];
                    S[(size_t)i * dv + j0 + j] = s;
                    out[j0 + j] += q[i] * s;
                }
        }
    }
}

/* Task 4.7.2: the DeltaNet state step fused into two streaming passes over S (dk = dv = 128).
   Pass 1 reduces sk in one sweep with one SIMD lane per value column (the scalar loop's
   i-ascending order); delta and the g scaling then repeat the scalar operation sequence exactly;
   pass 2 stores the new state and accumulates out in two 64-column sweeps so the 8 delta + 8 out
   accumulator lanes stay in registers. The FMA chains are the same ones gated_delta_step used,
   so this is bit-identical to it and within ~1 ulp of the plain scalar loop (mul, then add). */
void deltanet_step_f32(float *S, int dk, int dv, float g, float beta,
                       const float *k, const float *v, const float *q, float *out) {
    if (dk != 128 || dv != 128) { gated_delta_step(S, q, k, v, g, beta, out, dk, dv); return; }
    __m256 acc[16];
    for (int c = 0; c < 16; c++) acc[c] = _mm256_setzero_ps();
    for (int i = 0; i < dk; i++) {
        const float *Si = S + (size_t)i * dv;
        __m256 ki = _mm256_set1_ps(k[i]);
        for (int c = 0; c < 16; c++) acc[c] = _mm256_fmadd_ps(_mm256_loadu_ps(Si + 8 * c), ki, acc[c]);
    }
    __m256 vg = _mm256_set1_ps(g), vb = _mm256_set1_ps(beta), delta[16];
    for (int c = 0; c < 16; c++)
        delta[c] = _mm256_mul_ps(vb, _mm256_sub_ps(_mm256_loadu_ps(v + 8 * c), _mm256_mul_ps(acc[c], vg)));
    for (int h = 0; h < 2; h++) {
        __m256 o[8];
        for (int c = 0; c < 8; c++) o[c] = _mm256_setzero_ps();
        for (int i = 0; i < dk; i++) {
            float *Si = S + (size_t)i * dv + 64 * h;
            __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
            for (int c = 0; c < 8; c++) {
                __m256 s = _mm256_fmadd_ps(ki, delta[8 * h + c], _mm256_mul_ps(vg, _mm256_loadu_ps(Si + 8 * c)));
                _mm256_storeu_ps(Si + 8 * c, s);
                o[c] = _mm256_fmadd_ps(qi, s, o[c]);
            }
        }
        for (int c = 0; c < 8; c++) _mm256_storeu_ps(out + 64 * h + 8 * c, o[c]);
    }
}

void dot4_f32(const float *a, int stride, const float *x, int n, float *out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), v, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + stride + i), v, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 2 * stride + i), v, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 3 * stride + i), v, s3);
    }
    out[0] = hsum256(s0); out[1] = hsum256(s1); out[2] = hsum256(s2); out[3] = hsum256(s3);
    for (; i < n; i++)
        for (int k = 0; k < 4; k++) out[k] += a[k * stride + i] * x[i];
}

void dot4x3_f32(const float *a, int stride, const float *x, int xstride, int n, float *out, int ostride) {
    __m256 acc[4][3];
    for (int r = 0; r < 4; r++) for (int t = 0; t < 3; t++) acc[r][t] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x0 = _mm256_loadu_ps(x + i), x1 = _mm256_loadu_ps(x + xstride + i), x2 = _mm256_loadu_ps(x + 2 * xstride + i);
        for (int r = 0; r < 4; r++) {
            __m256 w = _mm256_loadu_ps(a + (size_t)r * stride + i);
            acc[r][0] = _mm256_fmadd_ps(w, x0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(w, x1, acc[r][1]);
            acc[r][2] = _mm256_fmadd_ps(w, x2, acc[r][2]);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int t = 0; t < 3; t++) {
            float v = hsum256(acc[r][t]);
            for (int j = i; j < n; j++) v += a[(size_t)r * stride + j] * x[(size_t)t * xstride + j];
            out[t * ostride + r] = v;
        }
}

float dot_f32_f16(const float *a, const uint16_t *b, int n) {
    __m256 s = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + i))), s);
    float r = hsum256(s);
    for (; i < n; i++) r += a[i] * f16_to_f32(b[i]);
    return r;
}
void axpy_f16(float *y, float a, const uint16_t *x, int n) {
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x + i))), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * f16_to_f32(x[i]);
}
void store_f16(uint16_t *dst, const float *src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) dst[i] = f32_to_f16(src[i]);
}
/* Two-step word scoring, rough pass: the Q2 case of the row kernel, up to 4 token rows at a time */
void q2_dot(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    for (int t0 = 0; t0 < nt; t0 += 4)
        kq_dot_quant(row, nb, nt - t0 < 4 ? nt - t0 : 4, xq + (size_t)t0 * cols, xd + t0 * XD_ROW(nb), cols, res + t0, 2);
}
/* 4 contiguous Q2 rows at once (Task 4.7.3): res[i * nt + t] = dot(Q2 row i, x_t). Per half-group
   of 8 blocks the 4 activation vectors 2i+h sit in registers while the 4 weight rows' vectors go
   through gsum4_u, so each xq block is loaded once and reused for all 4 rows; the two half-group
   block sums are added as int32 before one conversion, so every float is the one q2_dot's row
   kernel computes (same FMA order, same tail): bit-identical to 4 x q2_dot. */
FORCE_INLINE void q2_dot4_n(const uint8_t *row, size_t row_bytes, int nb, const int8_t *xq, const float *xd, int cols, float *res, const int nt, const int t0, const int NT) {
    const size_t xr = XD_ROW(nb);
    const int nb8 = nb & ~7;
    const __m256 off = _mm256_set1_ps(2.0f);   /* unsigned weights 0..3: value + 2 */
    __m256 acc[16];
    for (int i = 0; i < 4 * NT; i++) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
        __m256 dw[4];
        for (int i = 0; i < 4; i++)
            dw[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const uint16_t *)(row + i * row_bytes) + b)));
        for (int t = 0; t < NT; t++) {
            const int8_t *y = xq + (size_t)t * cols + (size_t)b * QBLOCK;
            const float *dx = xd + t * xr + b;
            const __m256 xs = _mm256_loadu_ps(dx + nb);
            __m256i s[4];
            for (int i = 0; i < 4; i++) s[i] = _mm256_setzero_si256();
            for (int h = 0; h < 2; h++) {
                __m256i Y[4];
                for (int k = 0; k < 4; k++) Y[k] = _mm256_loadu_si256((const __m256i *)(y + (2 * k + h) * 32));
                for (int i = 0; i < 4; i++) {
                    __m256i w[4];
                    group_q2_h(row + i * row_bytes + (size_t)nb * 2 + (size_t)b * 8, h, w);
                    s[i] = _mm256_add_epi32(s[i], gsum4_u_avx2(w, Y));
                }
            }
            for (int i = 0; i < 4; i++) {
                __m256 v = _mm256_cvtepi32_ps(s[i]);
                v = _mm256_fnmadd_ps(off, xs, v);
                acc[i * NT + t] = _mm256_fmadd_ps(_mm256_mul_ps(dw[i], _mm256_loadu_ps(dx)), v, acc[i * NT + t]);
            }
        }
    }
    float ac[16];
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) ac[i * NT + t] = hsum256(acc[i * NT + t]);
    for (int b = nb8; b < nb; b++) {   /* blocks after the last whole group: plain order, signed weights */
        for (int i = 0; i < 4; i++) {
            const uint8_t *ri = row + i * row_bytes;
            __m256i w = unpack_q2(ri + (size_t)nb * 2, b);
            float dwv = f16_to_f32(((const uint16_t *)ri)[b]);
            for (int t = 0; t < NT; t++) {
                __m256i p = dot_i8_block(w, _mm256_loadu_si256((const __m256i *)(xq + (size_t)t * cols + (size_t)b * QBLOCK)));
                ac[i * NT + t] += dwv * xd[t * xr + b] * (float)hsum_epi32(p);
            }
        }
    }
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < 4; i++) res[i * nt + t0 + t] = ac[i * NT + t];
}

void q2_dot4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    for (int t0 = 0; t0 < nt; t0 += 4) {   /* NT (1..4) is a constant in each call, like the row kernel */
        int NT = nt - t0 < 4 ? nt - t0 : 4;
        if (NT == 1) q2_dot4_n(row, row_bytes, nb, xq + (size_t)t0 * cols, xd + t0 * XD_ROW(nb), cols, res, nt, t0, 1);
        else if (NT == 2) q2_dot4_n(row, row_bytes, nb, xq + (size_t)t0 * cols, xd + t0 * XD_ROW(nb), cols, res, nt, t0, 2);
        else if (NT == 3) q2_dot4_n(row, row_bytes, nb, xq + (size_t)t0 * cols, xd + t0 * XD_ROW(nb), cols, res, nt, t0, 3);
        else q2_dot4_n(row, row_bytes, nb, xq + (size_t)t0 * cols, xd + t0 * XD_ROW(nb), cols, res, nt, t0, 4);
    }
}

/* Weight row -> Q2 (the 2-bit table for two-step word scoring). Per block, three scales are
   tried (the largest value maps to -2, -1.75 or -1.5) and the one with the smallest squared
   error is kept. */
void quantize_row_q2(const float *x, int n, uint8_t *out) {
    int nb = n / QBLOCK, nb8 = nb & ~7;
    uint8_t grp[8 * QBLOCK];
    uint16_t *sc = (uint16_t *)out;
    uint8_t *q = out + (size_t)nb * 2;
    memset(q, 0, (size_t)(nb + 3) / 4 * 32);
    const __m256 lo = _mm256_set1_ps(-2.0f), hi = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * QBLOCK;
        __m256 v[4];
        for (int i = 0; i < 4; i++) v[i] = _mm256_loadu_ps(xb + 8 * i);
        /* the value with the largest magnitude (keeping its sign) */
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v[0], v[1]), _mm256_max_ps(v[2], v[3]));
        __m256 vmin = _mm256_min_ps(_mm256_min_ps(v[0], v[1]), _mm256_min_ps(v[2], v[3]));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        __m128 n4 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4)); m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        n4 = _mm_min_ps(n4, _mm_movehl_ps(n4, n4)); n4 = _mm_min_ss(n4, _mm_shuffle_ps(n4, n4, 1));
        float pmax = _mm_cvtss_f32(m4), nmin = _mm_cvtss_f32(n4), mx = -nmin > pmax ? nmin : pmax;
        /* the three scales, rounded to fp16 as stored, and their inverses, in one go */
        __m128 d4 = _mm_cvtph_ps(_mm_cvtps_ph(_mm_mul_ps(_mm_set1_ps(mx), _mm_setr_ps(-0.5f, -1.0f / 1.75f, -1.0f / 1.5f, 1.0f)), 0));
        float dd[4], idd[4];
        _mm_storeu_ps(dd, d4);
        _mm_storeu_ps(idd, _mm_div_ps(_mm_set1_ps(1.0f), d4));
        float best_d = 0, best_err = -1;
        for (int c = 0; c < 3 && mx != 0; c++) {
            float d = dd[c];
            __m256 vd = _mm256_set1_ps(d), vid = _mm256_set1_ps(idd[c]), acc = _mm256_setzero_ps();
            for (int i = 0; i < 4; i++) {
                __m256 k = _mm256_floor_ps(_mm256_fmadd_ps(v[i], vid, half));
                k = _mm256_min_ps(_mm256_max_ps(k, lo), hi);
                __m256 e = _mm256_fmsub_ps(k, vd, v[i]);
                acc = _mm256_fmadd_ps(e, e, acc);
            }
            float err = hsum256(acc);
            if (best_err < 0 || err < best_err) { best_err = err; best_d = d; }
        }
        sc[b] = f32_to_f16(best_d);
        __m256 vid = _mm256_set1_ps(best_d != 0 ? 1.0f / best_d : 0.0f);
        __m256i k[4];
        for (int i = 0; i < 4; i++) {
            __m256 f = _mm256_floor_ps(_mm256_fmadd_ps(v[i], vid, half));
            k[i] = _mm256_cvtps_epi32(_mm256_add_ps(_mm256_min_ps(_mm256_max_ps(f, lo), hi), _mm256_set1_ps(2.0f)));
        }
        __m256i p = _mm256_packus_epi16(_mm256_packs_epi32(k[0], k[1]), _mm256_packs_epi32(k[2], k[3]));
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        if (b < nb8) {   /* whole groups of 8 blocks: the group order, see group_q2 */
            _mm256_storeu_si256((__m256i *)(grp + (b & 7) * QBLOCK), p);
            if ((b & 7) == 7) {
                uint8_t *g = q + (size_t)(b - 7) * 8;
                for (int h = 0; h < 2; h++) {
                    __m256i o[4];
                    tr8x4(grp + 16 * h, QBLOCK, o);   /* values <= 3: shifted, no carry between bytes */
                    __m256i v = _mm256_or_si256(_mm256_or_si256(o[0], _mm256_slli_epi16(o[1], 2)),
                                                _mm256_or_si256(_mm256_slli_epi16(o[2], 4), _mm256_slli_epi16(o[3], 6)));
                    _mm256_storeu_si256((__m256i *)(g + 32 * h), v);
                }
            }
            continue;
        }
        p = _mm256_sll_epi16(p, _mm_cvtsi32_si128(2 * (b & 3)));   /* values <= 3 << 6: no carry between bytes */
        uint8_t *g = q + (b >> 2) * 32;
        _mm256_storeu_si256((__m256i *)g, _mm256_or_si256(_mm256_loadu_si256((const __m256i *)g), p));
    }
}

/* Input skipping, column pass (see cols_accum): 4 columns at a time, so each part of y is
   loaded and stored once per 4 columns; each weight is converted to float once and used for
   all nt rows. The scales are converted 8 at a time, already multiplied by the coefficients.
   mode 0 = Q8, 1 = Q4. */
static void cols_accum_f(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1, int mode) {
    enum { CB = 64 };   /* blocks per chunk (2048 outputs) */
    if (nt > 8) {
        cols_accum_f(W, idx, n, c, cs, 8, y, ys, b0, b1, mode);
        cols_accum_f(W, idx, n, c + 8 * cs, cs, nt - 8, y + (size_t)8 * ys, ys, b0, b1, mode);
        return;
    }
    int nb = W->cols / QBLOCK;
    size_t rb = W->row_bytes, vb = mode ? 16 : QBLOCK;
    const __m128i m4 = _mm_set1_epi8(0x0F), e8 = _mm_set1_epi8(8);
    float cd[8][4][CB];   /* coefficient x scale, per word, column and block */
    for (int i0 = 0; i0 < n; i0 += 4) {
        const uint8_t *row[4];
        float cf[8][4];
        for (int k = 0; k < 4; k++) {   /* a short last group repeats column 0 with coefficient 0 */
            int ok = i0 + k < n;
            row[k] = W->data + (size_t)idx[ok ? i0 + k : i0] * rb;
            for (int t = 0; t < nt; t++) cf[t][k] = ok ? c[t * cs + i0 + k] : 0.0f;
        }
        if (i0 + 4 < n)   /* start loading the next columns (the hardware follows on from there) */
            for (int k = 0; k < 4 && i0 + 4 + k < n; k++) {
                const uint8_t *r = W->data + (size_t)idx[i0 + 4 + k] * rb;
                prefetch_lines(r + (size_t)b0 * 2, (size_t)(b1 - b0) * 2);
                size_t vlen = (size_t)(b1 - b0) * vb;
                prefetch_lines(r + (size_t)nb * 2 + (size_t)b0 * vb, vlen < 1024 ? vlen : 1024);
            }
        for (int bc = b0; bc < b1; bc += CB) {
            int be = bc + CB < b1 ? bc + CB : b1, nc = be - bc;
            for (int k = 0; k < 4; k++) {
                const uint16_t *sc = (const uint16_t *)row[k] + bc;
                int b = 0;
                for (; b + 8 <= nc; b += 8) {
                    __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sc + b)));
                    for (int t = 0; t < nt; t++) _mm256_storeu_ps(&cd[t][k][b], _mm256_mul_ps(d, _mm256_set1_ps(cf[t][k])));
                }
                for (; b < nc; b++)
                    for (int t = 0; t < nt; t++) cd[t][k][b] = cf[t][k] * f16_to_f32(sc[b]);
            }
#define UNPACK(k, b)                                                                                     \
            __m128i lo, hi;                                                                              \
            if (mode == 1) {                                                                             \
                __m128i raw = _mm_loadu_si128((const __m128i *)(row[k] + (size_t)nb * 2 + (size_t)(b) * 16)); \
                lo = _mm_sub_epi8(_mm_and_si128(raw, m4), e8);                                           \
                hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m4), e8);                        \
            } else {                                                                                     \
                lo = _mm_loadu_si128((const __m128i *)(row[k] + (size_t)nb * 2 + (size_t)(b) * QBLOCK)); \
                hi = _mm_loadu_si128((const __m128i *)(row[k] + (size_t)nb * 2 + (size_t)(b) * QBLOCK + 16)); \
            }
#define W8(v, half) _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(v, 8) : v))
            if (nt == 1) {   /* one word: the sums of 32 outputs stay in registers for 4 columns */
                for (int b = bc; b < be; b++) {
                    float *yb = y + (size_t)b * QBLOCK;
                    __m256 a0 = _mm256_loadu_ps(yb), a1 = _mm256_loadu_ps(yb + 8), a2 = _mm256_loadu_ps(yb + 16), a3 = _mm256_loadu_ps(yb + 24);
                    for (int k = 0; k < 4; k++) {
                        UNPACK(k, b)
                        __m256 s = _mm256_broadcast_ss(&cd[0][k][b - bc]);
                        a0 = _mm256_fmadd_ps(s, W8(lo, 0), a0); a1 = _mm256_fmadd_ps(s, W8(lo, 1), a1);
                        a2 = _mm256_fmadd_ps(s, W8(hi, 0), a2); a3 = _mm256_fmadd_ps(s, W8(hi, 1), a3);
                    }
                    _mm256_storeu_ps(yb, a0); _mm256_storeu_ps(yb + 8, a1); _mm256_storeu_ps(yb + 16, a2); _mm256_storeu_ps(yb + 24, a3);
                }
            } else {         /* several words: unpack 2 columns, then add them to each word's sums */
                for (int b = bc; b < be; b++)
                    for (int k = 0; k < 4; k += 2) {
                        __m256 w[2][4];
                        for (int u = 0; u < 2; u++) {
                            UNPACK(k + u, b)
                            w[u][0] = W8(lo, 0); w[u][1] = W8(lo, 1); w[u][2] = W8(hi, 0); w[u][3] = W8(hi, 1);
                        }
                        for (int t = 0; t < nt; t++) {
                            float *yb = y + (size_t)t * ys + (size_t)b * QBLOCK;
                            __m256 s0 = _mm256_broadcast_ss(&cd[t][k][b - bc]), s1 = _mm256_broadcast_ss(&cd[t][k + 1][b - bc]);
                            for (int q = 0; q < 4; q++)
                                _mm256_storeu_ps(yb + 8 * q, _mm256_fmadd_ps(s1, w[1][q], _mm256_fmadd_ps(s0, w[0][q], _mm256_loadu_ps(yb + 8 * q))));
                        }
                    }
            }
#undef UNPACK
#undef W8
        }
    }
}

/* The same for Q4 copies, with integer arithmetic: 8 columns at a time, their coefficients
   (coefficient x scale) are rounded to 8 bits with one shared scale per 32 outputs (finer than
   the normal path's 8-bit inputs), the 4-bit weights of the 8 columns are interleaved so that
   one maddubs adds up 2 columns and one madd 4, and only the sum of the 8 is converted to float.
   Inside a call the sums of a block are kept in a shuffled order (lane 0: outputs 4i..4i+3,
   lane 1: 16+4i..), put back in order at the end. */
static void perm_block(float *yb, int back) {   /* natural <-> (0-3,16-19)(4-7,20-23)(8-11,24-27)(12-15,28-31) */
    __m256 v0 = _mm256_loadu_ps(yb), v1 = _mm256_loadu_ps(yb + 8), v2 = _mm256_loadu_ps(yb + 16), v3 = _mm256_loadu_ps(yb + 24);
    if (!back) {
        _mm256_storeu_ps(yb, _mm256_permute2f128_ps(v0, v2, 0x20)); _mm256_storeu_ps(yb + 8, _mm256_permute2f128_ps(v0, v2, 0x31));
        _mm256_storeu_ps(yb + 16, _mm256_permute2f128_ps(v1, v3, 0x20)); _mm256_storeu_ps(yb + 24, _mm256_permute2f128_ps(v1, v3, 0x31));
    } else {
        _mm256_storeu_ps(yb, _mm256_permute2f128_ps(v0, v1, 0x20)); _mm256_storeu_ps(yb + 8, _mm256_permute2f128_ps(v2, v3, 0x20));
        _mm256_storeu_ps(yb + 16, _mm256_permute2f128_ps(v0, v1, 0x31)); _mm256_storeu_ps(yb + 24, _mm256_permute2f128_ps(v2, v3, 0x31));
    }
}
static void cols_accum_q4(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1) {
    enum { CB = 64 };
    int nb = W->cols / QBLOCK;
    size_t rb = W->row_bytes;
    int32_t qa[8][2][CB], cr[8][CB];   /* per word and block: packed 8-bit coefficients of columns 0-3 and 4-7, 8 x their sum */
    float sv[8][CB], dk[8][CB];        /* per word and block: the shared scale; per column and block: the weight scale */
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1), sh = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i tr = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int t = 0; t < nt; t++) for (int b = b0; b < b1; b++) perm_block(y + (size_t)t * ys + (size_t)b * QBLOCK, 0);
    for (int i0 = 0; i0 < n; i0 += 8) {
        const uint8_t *row[8];
        float cf[8][8];
        for (int k = 0; k < 8; k++) {   /* a short last group repeats column 0 with coefficient 0 */
            int ok = i0 + k < n;
            row[k] = W->data + (size_t)idx[ok ? i0 + k : i0] * rb;
            for (int t = 0; t < nt; t++) cf[t][k] = ok ? c[t * cs + i0 + k] : 0.0f;
        }
        if (i0 + 8 < n)   /* start loading the next columns (the hardware follows on from there) */
            for (int k = 0; k < 8 && i0 + 8 + k < n; k++) {
                const uint8_t *r = W->data + (size_t)idx[i0 + 8 + k] * rb;
                prefetch_lines(r + (size_t)b0 * 2, (size_t)(b1 - b0) * 2);
                size_t vlen = (size_t)(b1 - b0) * 16;
                prefetch_lines(r + (size_t)nb * 2 + (size_t)b0 * 16, vlen < 512 ? vlen : 512);
            }
        for (int bc = b0; bc < b1; bc += CB) {
            int be = bc + CB < b1 ? bc + CB : b1, nc = be - bc;
            for (int k = 0; k < 8; k++) {   /* weight scales, 8 blocks at a time */
                const uint16_t *sc = (const uint16_t *)row[k] + bc;
                for (int b = 0; b < nc; b += 8) {
                    __m128i h;
                    if (b + 8 <= nc) h = _mm_loadu_si128((const __m128i *)(sc + b));
                    else { uint16_t tmp[8] = {0}; memcpy(tmp, sc + b, sizeof(uint16_t) * (nc - b)); h = _mm_loadu_si128((const __m128i *)tmp); }
                    _mm256_storeu_ps(&dk[k][b], _mm256_cvtph_ps(h));
                }
            }
            for (int t = 0; t < nt; t++)   /* 8-bit coefficients, 8 blocks at a time */
                for (int b = 0; b < nc; b += 8) {
                    __m256 a[8], m = _mm256_setzero_ps();
                    for (int k = 0; k < 8; k++) {
                        a[k] = _mm256_mul_ps(_mm256_loadu_ps(&dk[k][b]), _mm256_set1_ps(cf[t][k]));
                        m = _mm256_max_ps(m, _mm256_and_ps(a[k], absm));
                    }
                    __m256 nz = _mm256_cmp_ps(m, _mm256_setzero_ps(), _CMP_GT_OQ);
                    __m256 inv = _mm256_and_ps(_mm256_div_ps(_mm256_set1_ps(127.0f), m), nz);
                    __m256i q[8], sum = _mm256_setzero_si256();
                    for (int k = 0; k < 8; k++) { q[k] = _mm256_cvtps_epi32(_mm256_mul_ps(a[k], inv)); sum = _mm256_add_epi32(sum, q[k]); }
                    __m256i lo = _mm256_shuffle_epi8(_mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3])), tr);
                    __m256i hi = _mm256_shuffle_epi8(_mm256_packs_epi16(_mm256_packs_epi32(q[4], q[5]), _mm256_packs_epi32(q[6], q[7])), tr);
                    /* lanes are blocks b..b+3 | b+4..b+7, so the dwords are in block order (CB is a multiple of 8) */
                    _mm256_storeu_si256((__m256i *)&qa[t][0][b], lo); _mm256_storeu_si256((__m256i *)&qa[t][1][b], hi);
                    _mm256_storeu_si256((__m256i *)&cr[t][b], _mm256_slli_epi32(sum, 3));
                    _mm256_storeu_ps(&sv[t][b], _mm256_mul_ps(m, _mm256_set1_ps(1.0f / 127.0f)));
                }
#define QUAD(g, D) {   /* columns 4g..4g+3 -> dwords holding the 4 columns' weights of one output */ \
                __m256i a0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row[4 * (g)] + vo))), sh), m4); \
                __m256i a1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row[4 * (g) + 1] + vo))), sh), m4); \
                __m256i a2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row[4 * (g) + 2] + vo))), sh), m4); \
                __m256i a3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row[4 * (g) + 3] + vo))), sh), m4); \
                __m256i p01 = _mm256_unpacklo_epi8(a0, a1), p01h = _mm256_unpackhi_epi8(a0, a1); \
                __m256i p23 = _mm256_unpacklo_epi8(a2, a3), p23h = _mm256_unpackhi_epi8(a2, a3); \
                D[0] = _mm256_unpacklo_epi16(p01, p23); D[1] = _mm256_unpackhi_epi16(p01, p23); \
                D[2] = _mm256_unpacklo_epi16(p01h, p23h); D[3] = _mm256_unpackhi_epi16(p01h, p23h); }
            if (nt == 1) for (int b = bc; b < be; b++) {   /* one word: columns 0-3, then 4-7 added */
                const size_t vo = (size_t)nb * 2 + (size_t)b * 16;
                const int u = b - bc;
                __m256i D[4], p[4];
                QUAD(0, D)
                __m256i c0 = _mm256_set1_epi32(qa[0][0][u]), c1 = _mm256_set1_epi32(qa[0][1][u]);
                for (int i = 0; i < 4; i++) p[i] = _mm256_maddubs_epi16(D[i], c0);
                QUAD(1, D)
                __m256i corr = _mm256_set1_epi32(cr[0][u]);
                __m256 s = _mm256_set1_ps(sv[0][u]);
                float *yb = y + (size_t)b * QBLOCK;
                for (int i = 0; i < 4; i++) {
                    __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_add_epi16(p[i], _mm256_maddubs_epi16(D[i], c1)), ones), corr);
                    _mm256_storeu_ps(yb + 8 * i, _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), _mm256_loadu_ps(yb + 8 * i)));
                }
            }
            else for (int b = bc; b < be; b++) {
                __m256i A[8];
                for (int k = 0; k < 8; k++) {   /* lane 0: weights 0-15 (low nibbles), lane 1: 16-31 */
                    __m256i r = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row[k] + (size_t)nb * 2 + (size_t)b * 16)));
                    A[k] = _mm256_and_si256(_mm256_srlv_epi32(r, sh), m4);
                }
                __m256i D[2][4];   /* per group of 4 columns: dwords = the 4 columns' weights of one output */
                for (int g = 0; g < 2; g++) {
                    __m256i p01 = _mm256_unpacklo_epi8(A[4 * g], A[4 * g + 1]), p01h = _mm256_unpackhi_epi8(A[4 * g], A[4 * g + 1]);
                    __m256i p23 = _mm256_unpacklo_epi8(A[4 * g + 2], A[4 * g + 3]), p23h = _mm256_unpackhi_epi8(A[4 * g + 2], A[4 * g + 3]);
                    D[g][0] = _mm256_unpacklo_epi16(p01, p23); D[g][1] = _mm256_unpackhi_epi16(p01, p23);
                    D[g][2] = _mm256_unpacklo_epi16(p01h, p23h); D[g][3] = _mm256_unpackhi_epi16(p01h, p23h);
                }
                for (int t = 0; t < nt; t++) {
                    const int u = b - bc;
                    __m256i c0 = _mm256_set1_epi32(qa[t][0][u]), c1 = _mm256_set1_epi32(qa[t][1][u]), corr = _mm256_set1_epi32(cr[t][u]);
                    __m256 s = _mm256_set1_ps(sv[t][u]);
                    float *yb = y + (size_t)t * ys + (size_t)b * QBLOCK;
                    for (int i = 0; i < 4; i++) {
                        __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(D[0][i], c0), _mm256_maddubs_epi16(D[1][i], c1));
                        __m256i d = _mm256_sub_epi32(_mm256_madd_epi16(p, ones), corr);
                        _mm256_storeu_ps(yb + 8 * i, _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(d), _mm256_loadu_ps(yb + 8 * i)));
                    }
                }
            }
        }
    }
    for (int t = 0; t < nt; t++) for (int b = b0; b < b1; b++) perm_block(y + (size_t)t * ys + (size_t)b * QBLOCK, 1);
}

void kq_cols_accum(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1, int mode) {
    if (nt > 8) {
        kq_cols_accum(W, idx, n, c, cs, 8, y, ys, b0, b1, mode);
        kq_cols_accum(W, idx, n, c + 8 * cs, cs, nt - 8, y + (size_t)8 * ys, ys, b0, b1, mode);
        return;
    }
    if (mode == 1) cols_accum_q4(W, idx, n, c, cs, nt, y, ys, b0, b1);
    else cols_accum_f(W, idx, n, c, cs, nt, y, ys, b0, b1, mode);
}

#endif
