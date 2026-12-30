/* x86-64 AVX2 vpshufb LUT activation builder and 16-row matvec kernels (Phase L0). */
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)

#include "backends/cpu/lut_cpu_internal.h"
#include "operations/public/quant_math.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static inline __m256 lut_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float lut_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline uint16_t lut_read_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint32_t lut_read_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

void lut_act_build_x86_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst) {
    if (!x || !dst || cols <= 0 || nt <= 0) return;
    dst->act_kind = act_kind;
    int nb = (cols + QBLOCK - 1) / QBLOCK;
    const __m256  sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i mask_lo   = _mm256_set1_epi16(0x00FF);

    if (act_kind == LUT_ACT_TL1) {
        const __m256i vmin_q = _mm256_set1_epi32(-2047);
        const __m256i vmax_q = _mm256_set1_epi32(2047);
        for (int t = 0; t < nt; t++) {
            const float *xt = x + (size_t)t * (size_t)x_stride;
            for (int b = 0; b < nb; b++) {
                _Alignas(32) float buf[QBLOCK];
                const float *xv;
                int base = b * QBLOCK;
                if (base + QBLOCK <= cols) {
                    xv = xt + base;
                } else {
                    int rem = cols - base;
                    memset(buf, 0, sizeof(buf));
                    if (rem > 0) memcpy(buf, xt + base, (size_t)rem * sizeof(float));
                    xv = buf;
                }

                __m256 vlo_arr[16], vhi_arr[16];
                __m256 vmax = _mm256_setzero_ps();
                float S_b = 0.0f;

                for (int p = 0; p < 16; p++) {
                    float a = xv[2 * p + 0];
                    float c = xv[2 * p + 1];
                    S_b += a + c;
                    __m256 vlo = _mm256_setr_ps(-a - c, -c, a - c, 0.0f, -a, 0.0f, a, 0.0f);
                    __m256 vhi = _mm256_setr_ps(-a + c,  c, a + c, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                    vlo_arr[p] = vlo;
                    vhi_arr[p] = vhi;
                    vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_andnot_ps(sign_mask, vlo),
                                                             _mm256_andnot_ps(sign_mask, vhi)));
                }

                size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
                dst->bsum[tb] = S_b;
                if (prec == LUT_PREC_FP32) {
                    dst->scale[tb] = 1.0f;
                    float *df = dst->f32 + tb * 256u;
                    for (int p = 0; p < 16; p++) {
                        _mm256_storeu_ps(df + p * 16 + 0, vlo_arr[p]);
                        _mm256_storeu_ps(df + p * 16 + 8, vhi_arr[p]);
                    }
                } else {
                    float A_b = lut_hmax256_ps(vmax);
                    float sb  = A_b / 2047.0f;
                    float inv = (A_b > 0.0f) ? (2047.0f / A_b) : 0.0f;
                    dst->scale[tb] = sb;
                    __m256 vinv = _mm256_set1_ps(inv);
                    uint8_t *dlo = dst->lo + tb * 256u;
                    int8_t  *dhi = dst->hi + tb * 256u;
                    for (int p = 0; p < 16; p++) {
                        __m256i qlo = _mm256_cvtps_epi32(_mm256_round_ps(
                            _mm256_mul_ps(vlo_arr[p], vinv),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        __m256i qhi = _mm256_cvtps_epi32(_mm256_round_ps(
                            _mm256_mul_ps(vhi_arr[p], vinv),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        qlo = _mm256_min_epi32(_mm256_max_epi32(qlo, vmin_q), vmax_q);
                        qhi = _mm256_min_epi32(_mm256_max_epi32(qhi, vmin_q), vmax_q);
                        __m256i q16 = _mm256_permute4x64_epi64(
                            _mm256_packs_epi32(qlo, qhi), _MM_SHUFFLE(3, 1, 2, 0));
                        __m256i lo16 = _mm256_and_si256(q16, mask_lo);
                        __m256i hi16 = _mm256_srai_epi16(q16, 8);
                        __m256i lo8 = _mm256_permute4x64_epi64(
                            _mm256_packus_epi16(lo16, lo16), _MM_SHUFFLE(3, 1, 2, 0));
                        __m256i hi8 = _mm256_permute4x64_epi64(
                            _mm256_packs_epi16(hi16, hi16), _MM_SHUFFLE(3, 1, 2, 0));
                        _mm_storeu_si128((__m128i *)(dlo + p * 16), _mm256_castsi256_si128(lo8));
                        _mm_storeu_si128((__m128i *)(dhi + p * 16), _mm256_castsi256_si128(hi8));
                    }
                }
            }
        }
        return;
    }

    if (act_kind == LUT_ACT_TL2) {
        const __m256i vmin_q = _mm256_set1_epi32(-2047);
        const __m256i vmax_q = _mm256_set1_epi32(2047);
        for (int t = 0; t < nt; t++) {
            const float *xt = x + (size_t)t * (size_t)x_stride;
            for (int b = 0; b < nb; b++) {
                _Alignas(32) float buf[QBLOCK];
                const float *xv;
                int base = b * QBLOCK;
                if (base + QBLOCK <= cols) {
                    xv = xt + base;
                } else {
                    int rem = cols - base;
                    memset(buf, 0, sizeof(buf));
                    if (rem > 0) memcpy(buf, xt + base, (size_t)rem * sizeof(float));
                    xv = buf;
                }

                __m256 vlo_arr[11], vhi_arr[11];
                __m256 vmax = _mm256_setzero_ps();
                float S_b = 0.0f;

                for (int g = 0; g < 11; g++) {
                    float x0 = xv[3 * g + 0];
                    float x1 = xv[3 * g + 1];
                    float x2 = (g < 10) ? xv[3 * g + 2] : 0.0f;
                    S_b += x0 + x1 + x2;
                    float x0_m_x1 = x0 - x1;
                    float x0_p_x1 = x0 + x1;
                    __m256 vlo = _mm256_setr_ps(
                        0.0f, x2, x1 - x2, x1, x1 + x2,
                        x0_m_x1 - x2, x0_m_x1, x0_m_x1 + x2);
                    __m256 vhi = _mm256_setr_ps(
                        x0 - x2, x0, x0 + x2,
                        x0_p_x1 - x2, x0_p_x1, x0_p_x1 + x2,
                        0.0f, 0.0f);
                    vlo_arr[g] = vlo;
                    vhi_arr[g] = vhi;
                    vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_andnot_ps(sign_mask, vlo),
                                                             _mm256_andnot_ps(sign_mask, vhi)));
                }

                size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
                dst->bsum[tb] = S_b;
                if (prec == LUT_PREC_FP32) {
                    dst->scale[tb] = 1.0f;
                    float *df = dst->f32 + tb * 176u;
                    for (int g = 0; g < 11; g++) {
                        _mm256_storeu_ps(df + g * 16 + 0, vlo_arr[g]);
                        _mm256_storeu_ps(df + g * 16 + 8, vhi_arr[g]);
                    }
                } else {
                    float A_b = lut_hmax256_ps(vmax);
                    float sb  = A_b / 2047.0f;
                    float inv = (A_b > 0.0f) ? (2047.0f / A_b) : 0.0f;
                    dst->scale[tb] = sb;
                    __m256 vinv = _mm256_set1_ps(inv);
                    uint8_t *dlo = dst->lo + tb * 176u;
                    int8_t  *dhi = dst->hi + tb * 176u;
                    for (int g = 0; g < 11; g++) {
                        __m256i qlo = _mm256_cvtps_epi32(_mm256_round_ps(
                            _mm256_mul_ps(vlo_arr[g], vinv),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        __m256i qhi = _mm256_cvtps_epi32(_mm256_round_ps(
                            _mm256_mul_ps(vhi_arr[g], vinv),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        qlo = _mm256_min_epi32(_mm256_max_epi32(qlo, vmin_q), vmax_q);
                        qhi = _mm256_min_epi32(_mm256_max_epi32(qhi, vmin_q), vmax_q);
                        __m256i q16 = _mm256_permute4x64_epi64(
                            _mm256_packs_epi32(qlo, qhi), _MM_SHUFFLE(3, 1, 2, 0));
                        __m256i lo16 = _mm256_and_si256(q16, mask_lo);
                        __m256i hi16 = _mm256_srai_epi16(q16, 8);
                        __m256i lo8 = _mm256_permute4x64_epi64(
                            _mm256_packus_epi16(lo16, lo16), _MM_SHUFFLE(3, 1, 2, 0));
                        __m256i hi8 = _mm256_permute4x64_epi64(
                            _mm256_packs_epi16(hi16, hi16), _MM_SHUFFLE(3, 1, 2, 0));
                        _mm_storeu_si128((__m128i *)(dlo + g * 16), _mm256_castsi256_si128(lo8));
                        _mm_storeu_si128((__m128i *)(dhi + g * 16), _mm256_castsi256_si128(hi8));
                    }
                }
            }
        }
        return;
    }

    const __m256i vmin_q    = _mm256_set1_epi32(-4095);
    const __m256i vmax_q    = _mm256_set1_epi32(4095);

    for (int t = 0; t < nt; t++) {
        const float *xt = x + (size_t)t * (size_t)x_stride;
        for (int b = 0; b < nb; b++) {
            _Alignas(32) float buf[QBLOCK];
            const float *xv;
            int base = b * QBLOCK;
            if (base + QBLOCK <= cols) {
                xv = xt + base;
            } else {
                int rem = cols - base;
                memset(buf, 0, sizeof(buf));
                if (rem > 0) memcpy(buf, xt + base, (size_t)rem * sizeof(float));
                xv = buf;
            }

            __m256 vlo_arr[8];
            __m256 vhi_arr[8];
            __m256 vmax = _mm256_setzero_ps();
            float S_b = 0.0f;

            for (int m = 0; m < 8; m++) {
                float x0 = xv[4 * m + 0];
                float x1 = xv[4 * m + 1];
                float x2 = xv[4 * m + 2];
                float x3 = xv[4 * m + 3];
                float a  = x0 + x1;
                float d0 = x0 - x1;
                float c  = x2 + x3;
                float d2 = x2 - x3;
                S_b += a + c;

                /* L[8..15] = (-a-d2, d0-d2, -d0-d2, a-d2, -a+c, d0+c, -d0+c, a+c) */
                __m256 base8 = _mm256_setr_ps(-a, d0, -d0, a, -a, d0, -d0, a);
                __m256 add8  = _mm256_setr_ps(-d2, -d2, -d2, -d2, c, c, c, c);
                __m256 vhi   = _mm256_add_ps(base8, add8);

                /* Mirror symmetry: L[0..7] = -reverse(L[8..15]). */
                __m256 neg = _mm256_xor_ps(vhi, sign_mask);
                __m256 vlo = _mm256_permute_ps(_mm256_permute2f128_ps(neg, neg, 0x01), _MM_SHUFFLE(0, 1, 2, 3));

                vlo_arr[m] = vlo;
                vhi_arr[m] = vhi;
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, vhi));
            }

            size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
            dst->bsum[tb] = S_b;
            if (prec == LUT_PREC_FP32) {
                dst->scale[tb] = 1.0f;
                float *df = dst->f32 + tb * 128u;
                for (int m = 0; m < 8; m++) {
                    _mm256_storeu_ps(df + m * 16 + 0, vlo_arr[m]);
                    _mm256_storeu_ps(df + m * 16 + 8, vhi_arr[m]);
                }
            } else {
                float A_b = lut_hmax256_ps(vmax);
                float sb  = A_b / 4095.0f;
                float inv = (A_b > 0.0f) ? (4095.0f / A_b) : 0.0f;
                dst->scale[tb] = sb;
                __m256 vinv = _mm256_set1_ps(inv);
                uint8_t *dlo = dst->lo + tb * 128u;
                int8_t  *dhi = dst->hi + tb * 128u;

                for (int m = 0; m < 8; m++) {
                    __m256i qlo = _mm256_cvtps_epi32(_mm256_round_ps(
                        _mm256_mul_ps(vlo_arr[m], vinv),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    __m256i qhi = _mm256_cvtps_epi32(_mm256_round_ps(
                        _mm256_mul_ps(vhi_arr[m], vinv),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    qlo = _mm256_min_epi32(_mm256_max_epi32(qlo, vmin_q), vmax_q);
                    qhi = _mm256_min_epi32(_mm256_max_epi32(qhi, vmin_q), vmax_q);

                    __m256i q16 = _mm256_permute4x64_epi64(
                        _mm256_packs_epi32(qlo, qhi), _MM_SHUFFLE(3, 1, 2, 0));

                    __m256i lo16 = _mm256_and_si256(q16, mask_lo);
                    __m256i hi16 = _mm256_srai_epi16(q16, 8);

                    __m256i lo8 = _mm256_permute4x64_epi64(
                        _mm256_packus_epi16(lo16, lo16), _MM_SHUFFLE(3, 1, 2, 0));
                    __m256i hi8 = _mm256_permute4x64_epi64(
                        _mm256_packs_epi16(hi16, hi16), _MM_SHUFFLE(3, 1, 2, 0));

                    _mm_storeu_si128((__m128i *)(dlo + m * 16), _mm256_castsi256_si128(lo8));
                    _mm_storeu_si128((__m128i *)(dhi + m * 16), _mm256_castsi256_si128(hi8));
                }
            }
        }
    }
}

void lut_act_build_x86(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst) {
    lut_act_build_x86_ex(x, x_stride, cols, nt, prec, LUT_ACT_BP4, dst);
}

/* Transpose 16 rows x 4 bytes (mask[0..15]) into 4 x __m128i vectors p[0..3]:
   byte r of p[u] holds byte u of mask[r] (low nibble = block 2u, high nibble = block 2u+1). */
static inline void lut_transpose_16x4(const uint32_t mask[16], __m128i p[4]) {
    const __m128i shuf = _mm_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15);
    __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(mask +  0)), shuf);
    __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(mask +  4)), shuf);
    __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(mask +  8)), shuf);
    __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(mask + 12)), shuf);

    __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    __m128i t1 = _mm_unpackhi_epi32(s0, s1);
    __m128i t2 = _mm_unpacklo_epi32(s2, s3);
    __m128i t3 = _mm_unpackhi_epi32(s2, s3);

    p[0] = _mm_unpacklo_epi64(t0, t2);
    p[1] = _mm_unpackhi_epi64(t0, t2);
    p[2] = _mm_unpacklo_epi64(t1, t3);
    p[3] = _mm_unpackhi_epi64(t1, t3);
}

/* 16-row AVX2 vpshufb kernel for WT_Q2A (B=2) and WT_Q3 (B=3) under LUT_PREC_INT16. */
static inline void lut_asym16_int16_avx2(const QMat *W0, int64_t r0,
                                         const LutActTable *act,
                                         float *out, int out_stride,
                                         const int B) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t G = (B == 3) ? 96u : 64u;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vhalf_mq  = _mm256_set1_ps(0.5f * (float)((1 << B) - 1));

    const uint8_t *row_ptr[16];
    float dsc_arr[16], dmn_arr[16];
    for (int i = 0; i < 16; i++) {
        const uint8_t *rp = W0->data + (size_t)(r0 + i) * W0->row_bytes;
        row_ptr[i] = rp;
        dsc_arr[i] = f16_to_f32(lut_read_u16(rp));
        dmn_arr[i] = f16_to_f32(lut_read_u16(rp + 2));
    }
    const __m256 dsc_lo = _mm256_loadu_ps(dsc_arr);
    const __m256 dsc_hi = _mm256_loadu_ps(dsc_arr + 8);
    const __m256 dmn_lo = _mm256_loadu_ps(dmn_arr);
    const __m256 dmn_hi = _mm256_loadu_ps(dmn_arr + 8);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b + 8 <= nb; b += 8) {
        const size_t q_off = 4u + 2u * (size_t)nb + (size_t)(b >> 3) * G;
        _Alignas(32) uint32_t mask[3][8][16];

        /* 1. Extract bit-plane masks across all 16 rows in one sequential weight sweep. */
        for (int i = 0; i < 16; i++) {
            const uint8_t *gi = row_ptr[i] + q_off;
            __m256i g0 = _mm256_loadu_si256((const __m256i *)(gi));
            __m256i g1 = _mm256_loadu_si256((const __m256i *)(gi + 32));

            /* h = 0 (m = 0..3): bit 2*i_g (p=0) and 2*i_g + 1 (p=1). */
            mask[0][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 7));
            mask[1][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 6));
            mask[0][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 5));
            mask[1][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 4));
            mask[0][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 3));
            mask[1][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 2));
            mask[0][3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 1));
            mask[1][3][i] = (uint32_t)_mm256_movemask_epi8(g0);

            /* h = 1 (m = 4..7): bit 2*i_g (p=0) and 2*i_g + 1 (p=1). */
            mask[0][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 7));
            mask[1][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 6));
            mask[0][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 5));
            mask[1][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 4));
            mask[0][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 3));
            mask[1][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 2));
            mask[0][7][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 1));
            mask[1][7][i] = (uint32_t)_mm256_movemask_epi8(g1);

            if (B == 3) {
                /* High bit plane p = 2: bit v = 2*(m&3) + (m>>2), shift = 7 - v. */
                __m256i hv = _mm256_loadu_si256((const __m256i *)(gi + 64));
                mask[2][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 7));
                mask[2][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 6));
                mask[2][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 5));
                mask[2][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 4));
                mask[2][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 3));
                mask[2][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 2));
                mask[2][3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 1));
                mask[2][7][i] = (uint32_t)_mm256_movemask_epi8(hv);
            }
        }

        /* 2. Transpose 16 rows x 8 blocks once for all tokens. */
        __m128i pm[3][8][4];
        for (int p = 0; p < B; p++) {
            for (int m = 0; m < 8; m++) {
                lut_transpose_16x4(mask[p][m], pm[p][m]);
            }
        }

        /* 3. Precompute per-block 16-row scale and bias vectors for blocks b..b+7. */
        __m256 half_d_lo[8], half_d_hi[8], bias_lo[8], bias_hi[8];
        for (int k = 0; k < 8; k++) {
            size_t sc_off = 4u + (size_t)(b + k);
            size_t mn_off = 4u + (size_t)nb + (size_t)(b + k);
            __m256 sc_lo = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[0][sc_off], row_ptr[1][sc_off], row_ptr[2][sc_off], row_ptr[3][sc_off],
                row_ptr[4][sc_off], row_ptr[5][sc_off], row_ptr[6][sc_off], row_ptr[7][sc_off]));
            __m256 sc_hi = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[8][sc_off],  row_ptr[9][sc_off],  row_ptr[10][sc_off], row_ptr[11][sc_off],
                row_ptr[12][sc_off], row_ptr[13][sc_off], row_ptr[14][sc_off], row_ptr[15][sc_off]));
            __m256 mn_lo = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[0][mn_off], row_ptr[1][mn_off], row_ptr[2][mn_off], row_ptr[3][mn_off],
                row_ptr[4][mn_off], row_ptr[5][mn_off], row_ptr[6][mn_off], row_ptr[7][mn_off]));
            __m256 mn_hi = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[8][mn_off],  row_ptr[9][mn_off],  row_ptr[10][mn_off], row_ptr[11][mn_off],
                row_ptr[12][mn_off], row_ptr[13][mn_off], row_ptr[14][mn_off], row_ptr[15][mn_off]));

            __m256 d_lo = _mm256_mul_ps(dsc_lo, sc_lo);
            __m256 d_hi = _mm256_mul_ps(dsc_hi, sc_hi);
            __m256 m_lo = _mm256_mul_ps(dmn_lo, mn_lo);
            __m256 m_hi = _mm256_mul_ps(dmn_hi, mn_hi);

            half_d_lo[k] = _mm256_mul_ps(vhalf, d_lo);
            half_d_hi[k] = _mm256_mul_ps(vhalf, d_hi);
            bias_lo[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_lo), m_lo);
            bias_hi[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_hi), m_hi);
        }

        /* 4. Per-token LUT lookups, deferred S_hi(i8)/S_lo(u16) accumulation, recombination & FMA. */
        for (int t = 0; t < nt; t++) {
            const size_t tb_base = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb_base * 128u;
            const int8_t  *thi_b = act->hi + tb_base * 128u;

            __m256i tot_lo[8], tot_hi[8];
            for (int p = 0; p < B; p++) {
                __m256i shi[4];
                __m256i slo[8];
                for (int u = 0; u < 4; u++) shi[u] = _mm256_setzero_si256();
                for (int k = 0; k < 8; k++) slo[k] = _mm256_setzero_si256();

                for (int m = 0; m < 8; m++) {
                    for (int u = 0; u < 4; u++) {
                        __m128i pu   = pm[p][m][u];
                        __m128i ilo  = _mm_and_si128(pu, m0f_128);
                        __m128i ihi  = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                        __m256i idxu = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                        size_t off0 = ((size_t)(2 * u) * 8u + (size_t)m) * 16u;
                        size_t off1 = ((size_t)(2 * u + 1) * 8u + (size_t)m) * 16u;
                        __m256i tlo_pair = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(tlo_b + off0))),
                            _mm_loadu_si128((const __m128i *)(tlo_b + off1)), 1);
                        __m256i thi_pair = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(thi_b + off0))),
                            _mm_loadu_si128((const __m128i *)(thi_b + off1)), 1);

                        __m256i vlo = _mm256_shuffle_epi8(tlo_pair, idxu);
                        __m256i vhi = _mm256_shuffle_epi8(thi_pair, idxu);

                        /* Guaranteed overflow-proof: 8 * [-16, +15] = [-128, +120] in int8. */
                        shi[u] = _mm256_add_epi8(shi[u], vhi);
                        slo[2 * u]     = _mm256_add_epi16(
                            slo[2 * u],     _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                        slo[2 * u + 1] = _mm256_add_epi16(
                            slo[2 * u + 1], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
                    }
                }

                /* Recombine (S_hi << 8) + S_lo in int16 (exact in [-32760, +32760]), widen to int32. */
                for (int u = 0; u < 4; u++) {
                    __m256i s16_0 = _mm256_add_epi16(
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(shi[u])), 8),
                        slo[2 * u]);
                    __m256i s16_1 = _mm256_add_epi16(
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(shi[u], 1)), 8),
                        slo[2 * u + 1]);

                    __m256i v0_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_0));
                    __m256i v0_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_0, 1));
                    __m256i v1_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_1));
                    __m256i v1_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_1, 1));

                    if (p == 0) {
                        tot_lo[2 * u]     = v0_lo;
                        tot_hi[2 * u]     = v0_hi;
                        tot_lo[2 * u + 1] = v1_lo;
                        tot_hi[2 * u + 1] = v1_hi;
                    } else if (p == 1) {
                        tot_lo[2 * u]     = _mm256_add_epi32(tot_lo[2 * u],     _mm256_slli_epi32(v0_lo, 1));
                        tot_hi[2 * u]     = _mm256_add_epi32(tot_hi[2 * u],     _mm256_slli_epi32(v0_hi, 1));
                        tot_lo[2 * u + 1] = _mm256_add_epi32(tot_lo[2 * u + 1], _mm256_slli_epi32(v1_lo, 1));
                        tot_hi[2 * u + 1] = _mm256_add_epi32(tot_hi[2 * u + 1], _mm256_slli_epi32(v1_hi, 1));
                    } else {
                        tot_lo[2 * u]     = _mm256_add_epi32(tot_lo[2 * u],     _mm256_slli_epi32(v0_lo, 2));
                        tot_hi[2 * u]     = _mm256_add_epi32(tot_hi[2 * u],     _mm256_slli_epi32(v0_hi, 2));
                        tot_lo[2 * u + 1] = _mm256_add_epi32(tot_lo[2 * u + 1], _mm256_slli_epi32(v1_lo, 2));
                        tot_hi[2 * u + 1] = _mm256_add_epi32(tot_hi[2 * u + 1], _mm256_slli_epi32(v1_hi, 2));
                    }
                }
            }

            for (int k = 0; k < 8; k++) {
                __m256 vs = _mm256_set1_ps(act->scale[tb_base + (size_t)k]);
                __m256 vS = _mm256_set1_ps(act->bsum[tb_base + (size_t)k]);
                __m256 fsum_lo = _mm256_cvtepi32_ps(tot_lo[k]);
                __m256 fsum_hi = _mm256_cvtepi32_ps(tot_hi[k]);
                facc_lo[t] = lut_fmadd_ps(
                    _mm256_mul_ps(half_d_lo[k], vs), fsum_lo,
                    lut_fmadd_ps(bias_lo[k], vS, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(
                    _mm256_mul_ps(half_d_hi[k], vs), fsum_hi,
                    lut_fmadd_ps(bias_hi[k], vS, facc_hi[t]));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* 16-row AVX2 vpshufb kernel for WT_Q4 (B=4, --lut on) under LUT_PREC_INT16. */
static void lut_q4_16_int16_avx2(const QMat *W0, int64_t r0,
                                 const LutActTable *act,
                                 float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = (size_t)nb * 2u;
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);

    const uint8_t *row_ptr[16];
    for (int i = 0; i < 16; i++) {
        row_ptr[i] = W0->data + (size_t)(r0 + i) * W0->row_bytes;
    }

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        /* 1. Extract bit-plane LUT indices for all 16 rows x 8 groups via SWAR. */
        _Alignas(32) uint8_t idx_buf[4][8][16];
        const size_t blk_off = q_base + (size_t)b * 16u;
        for (int i = 0; i < 16; i++) {
            const uint8_t *qb = row_ptr[i] + blk_off;
            for (int j = 0; j < 4; j++) {
                uint32_t dw = lut_read_u32(qb + (size_t)j * 4u);
                /* Low nibbles -> groups m = 0..3; high nibbles -> groups m = 4..7. */
                idx_buf[0][j][i]     = (uint8_t)(((((dw >> 0) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[1][j][i]     = (uint8_t)(((((dw >> 1) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[2][j][i]     = (uint8_t)(((((dw >> 2) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[3][j][i]     = (uint8_t)(((((dw >> 3) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[0][j + 4][i] = (uint8_t)(((((dw >> 4) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[1][j + 4][i] = (uint8_t)(((((dw >> 5) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[2][j + 4][i] = (uint8_t)(((((dw >> 6) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[3][j + 4][i] = (uint8_t)(((((dw >> 7) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
            }
        }

        /* 2. Load block scales d_b for all 16 rows (for Q4: 0.5*15*d_b - 8*d_b = -0.5*d_b). */
        float d_arr[16];
        const size_t sc_off = (size_t)b * 2u;
        for (int i = 0; i < 16; i++) {
            d_arr[i] = f16_to_f32(lut_read_u16(row_ptr[i] + sc_off));
        }
        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);

        /* 3. Per-token LUT lookups pairing consecutive groups (2u, 2u+1) into one 256-bit vpshufb. */
        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb * 128u;
            const int8_t  *thi_b = act->hi + tb * 128u;

            __m256i tot_lo = _mm256_setzero_si256();
            __m256i tot_hi = _mm256_setzero_si256();

            for (int p = 0; p < 4; p++) {
                __m256i shi_pair = _mm256_setzero_si256();
                __m256i slo_0    = _mm256_setzero_si256();
                __m256i slo_1    = _mm256_setzero_si256();

                for (int u = 0; u < 4; u++) {
                    __m256i idx2 = _mm256_loadu_si256((const __m256i *)&idx_buf[p][2 * u][0]);
                    __m256i tlo2 = _mm256_loadu_si256((const __m256i *)(tlo_b + (size_t)u * 32u));
                    __m256i thi2 = _mm256_loadu_si256((const __m256i *)(thi_b + (size_t)u * 32u));

                    __m256i vlo = _mm256_shuffle_epi8(tlo2, idx2);
                    __m256i vhi = _mm256_shuffle_epi8(thi2, idx2);

                    shi_pair = _mm256_add_epi8(shi_pair, vhi);
                    slo_0 = _mm256_add_epi16(slo_0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                    slo_1 = _mm256_add_epi16(slo_1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
                }

                __m128i shi_128 = _mm_add_epi8(
                    _mm256_castsi256_si128(shi_pair),
                    _mm256_extracti128_si256(shi_pair, 1));
                __m256i slo_tot = _mm256_add_epi16(slo_0, slo_1);
                __m256i s16 = _mm256_add_epi16(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(shi_128), 8), slo_tot);

                __m256i v_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16));
                __m256i v_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16, 1));

                if (p == 0) {
                    tot_lo = v_lo;
                    tot_hi = v_hi;
                } else if (p == 1) {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 1));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 1));
                } else if (p == 2) {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 2));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 2));
                } else {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 3));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 3));
                }
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            __m256 fsum_lo = _mm256_cvtepi32_ps(tot_lo);
            __m256 fsum_hi = _mm256_cvtepi32_ps(tot_hi);
            facc_lo[t] = lut_fmadd_ps(
                _mm256_mul_ps(half_d_lo, vs), fsum_lo,
                lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(
                _mm256_mul_ps(half_d_hi, vs), fsum_hi,
                lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

static inline __m256 lut_f16x8_to_ps(const uint8_t *p) {
#ifdef __F16C__
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
#else
    float tmp[8];
    for (int i = 0; i < 8; i++) tmp[i] = f16_to_f32(lut_read_u16(p + (size_t)i * 2u));
    return _mm256_loadu_ps(tmp);
#endif
}

/* 1-cycle register lookup for 8 rows in exact FP32 using mirror symmetry:
   tbl_hi holds L[m][8..15]; for idx < 8, L[m][idx] = -L[m][15 - idx] = -tbl_hi[(~idx) & 7]. */
static inline __m256 lut_lookup8_fp32_avx2(__m256 tbl_hi, __m256i idx8) {
    const __m256i bit3  = _mm256_set1_epi32(8);
    const __m256i mask7 = _mm256_set1_epi32(7);
    __m256i sgn_i = _mm256_slli_epi32(_mm256_andnot_si256(idx8, bit3), 28);
    __m256i inv   = _mm256_srai_epi32(sgn_i, 31);
    __m256i lane  = _mm256_and_si256(_mm256_xor_si256(idx8, inv), mask7);
    __m256  val   = _mm256_permutevar8x32_ps(tbl_hi, lane);
    return _mm256_xor_ps(val, _mm256_castsi256_ps(sgn_i));
}

/* 16-row on-the-fly AVX2 vpermps kernel for WT_Q2A (B=2) and WT_Q3 (B=3) under LUT_PREC_FP32. */
static inline void lut_asym16_fp32_avx2(const QMat *W0, int64_t r0,
                                        const LutActTable *act,
                                        float *out, int out_stride,
                                        const int B) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t G = (B == 3) ? 96u : 64u;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf    = _mm256_set1_ps(0.5f);
    const __m256 vhalf_mq = _mm256_set1_ps(0.5f * (float)((1 << B) - 1));
    const __m256 v2       = _mm256_set1_ps(2.0f);
    const __m256 v4       = _mm256_set1_ps(4.0f);

    const uint8_t *row_ptr[16];
    float dsc_arr[16], dmn_arr[16];
    for (int i = 0; i < 16; i++) {
        const uint8_t *rp = W0->data + (size_t)(r0 + i) * W0->row_bytes;
        row_ptr[i] = rp;
        dsc_arr[i] = f16_to_f32(lut_read_u16(rp));
        dmn_arr[i] = f16_to_f32(lut_read_u16(rp + 2));
    }
    const __m256 dsc_lo = _mm256_loadu_ps(dsc_arr);
    const __m256 dsc_hi = _mm256_loadu_ps(dsc_arr + 8);
    const __m256 dmn_lo = _mm256_loadu_ps(dmn_arr);
    const __m256 dmn_hi = _mm256_loadu_ps(dmn_arr + 8);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b + 8 <= nb; b += 8) {
        const size_t q_off = 4u + 2u * (size_t)nb + (size_t)(b >> 3) * G;
        _Alignas(32) uint32_t mask[3][8][16];
        for (int i = 0; i < 16; i++) {
            const uint8_t *gi = row_ptr[i] + q_off;
            __m256i g0 = _mm256_loadu_si256((const __m256i *)(gi));
            __m256i g1 = _mm256_loadu_si256((const __m256i *)(gi + 32));
            mask[0][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 7));
            mask[1][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 6));
            mask[0][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 5));
            mask[1][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 4));
            mask[0][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 3));
            mask[1][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 2));
            mask[0][3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g0, 1));
            mask[1][3][i] = (uint32_t)_mm256_movemask_epi8(g0);
            mask[0][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 7));
            mask[1][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 6));
            mask[0][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 5));
            mask[1][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 4));
            mask[0][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 3));
            mask[1][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 2));
            mask[0][7][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(g1, 1));
            mask[1][7][i] = (uint32_t)_mm256_movemask_epi8(g1);
            if (B == 3) {
                __m256i hv = _mm256_loadu_si256((const __m256i *)(gi + 64));
                mask[2][0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 7));
                mask[2][4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 6));
                mask[2][1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 5));
                mask[2][5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 4));
                mask[2][2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 3));
                mask[2][6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 2));
                mask[2][3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(hv, 1));
                mask[2][7][i] = (uint32_t)_mm256_movemask_epi8(hv);
            }
        }

        __m128i pm[3][8][4];
        for (int p = 0; p < B; p++)
            for (int m = 0; m < 8; m++)
                lut_transpose_16x4(mask[p][m], pm[p][m]);

        __m256 half_d_lo[8], half_d_hi[8], bias_lo[8], bias_hi[8];
        for (int k = 0; k < 8; k++) {
            size_t sc_off = 4u + (size_t)(b + k);
            size_t mn_off = 4u + (size_t)nb + (size_t)(b + k);
            __m256 sc_lo = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[0][sc_off], row_ptr[1][sc_off], row_ptr[2][sc_off], row_ptr[3][sc_off],
                row_ptr[4][sc_off], row_ptr[5][sc_off], row_ptr[6][sc_off], row_ptr[7][sc_off]));
            __m256 sc_hi = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[8][sc_off],  row_ptr[9][sc_off],  row_ptr[10][sc_off], row_ptr[11][sc_off],
                row_ptr[12][sc_off], row_ptr[13][sc_off], row_ptr[14][sc_off], row_ptr[15][sc_off]));
            __m256 mn_lo = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[0][mn_off], row_ptr[1][mn_off], row_ptr[2][mn_off], row_ptr[3][mn_off],
                row_ptr[4][mn_off], row_ptr[5][mn_off], row_ptr[6][mn_off], row_ptr[7][mn_off]));
            __m256 mn_hi = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                row_ptr[8][mn_off],  row_ptr[9][mn_off],  row_ptr[10][mn_off], row_ptr[11][mn_off],
                row_ptr[12][mn_off], row_ptr[13][mn_off], row_ptr[14][mn_off], row_ptr[15][mn_off]));

            __m256 d_lo = _mm256_mul_ps(dsc_lo, sc_lo);
            __m256 d_hi = _mm256_mul_ps(dsc_hi, sc_hi);
            __m256 m_lo = _mm256_mul_ps(dmn_lo, mn_lo);
            __m256 m_hi = _mm256_mul_ps(dmn_hi, mn_hi);
            half_d_lo[k] = _mm256_mul_ps(vhalf, d_lo);
            half_d_hi[k] = _mm256_mul_ps(vhalf, d_hi);
            bias_lo[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_lo), m_lo);
            bias_hi[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_hi), m_hi);
        }

        for (int t = 0; t < nt; t++) {
            const size_t tb_base = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb_base * 128u;

            for (int u = 0; u < 4; u++) {
                const float *tf0 = tf_b + (size_t)(2 * u) * 128u;
                const float *tf1 = tf_b + (size_t)(2 * u + 1) * 128u;
                __m256 blk0_lo = _mm256_setzero_ps(), blk0_hi = _mm256_setzero_ps();
                __m256 blk1_lo = _mm256_setzero_ps(), blk1_hi = _mm256_setzero_ps();

                for (int p = 0; p < B; p++) {
                    __m256 p0_lo = _mm256_setzero_ps(), p0_hi = _mm256_setzero_ps();
                    __m256 p1_lo = _mm256_setzero_ps(), p1_hi = _mm256_setzero_ps();
                    for (int m = 0; m < 8; m++) {
                        __m128i pu  = pm[p][m][u];
                        __m128i ilo = _mm_and_si128(pu, m0f_128);
                        __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                        __m256 tbl0 = _mm256_loadu_ps(tf0 + (size_t)m * 16u + 8u);
                        __m256 tbl1 = _mm256_loadu_ps(tf1 + (size_t)m * 16u + 8u);

                        p0_lo = _mm256_add_ps(p0_lo, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(ilo)));
                        p0_hi = _mm256_add_ps(p0_hi, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))));
                        p1_lo = _mm256_add_ps(p1_lo, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(ihi)));
                        p1_hi = _mm256_add_ps(p1_hi, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))));
                    }
                    if (p == 0) {
                        blk0_lo = p0_lo; blk0_hi = p0_hi;
                        blk1_lo = p1_lo; blk1_hi = p1_hi;
                    } else if (p == 1) {
                        blk0_lo = lut_fmadd_ps(v2, p0_lo, blk0_lo);
                        blk0_hi = lut_fmadd_ps(v2, p0_hi, blk0_hi);
                        blk1_lo = lut_fmadd_ps(v2, p1_lo, blk1_lo);
                        blk1_hi = lut_fmadd_ps(v2, p1_hi, blk1_hi);
                    } else {
                        blk0_lo = lut_fmadd_ps(v4, p0_lo, blk0_lo);
                        blk0_hi = lut_fmadd_ps(v4, p0_hi, blk0_hi);
                        blk1_lo = lut_fmadd_ps(v4, p1_lo, blk1_lo);
                        blk1_hi = lut_fmadd_ps(v4, p1_hi, blk1_hi);
                    }
                }

                int k0 = 2 * u, k1 = 2 * u + 1;
                __m256 vs0 = _mm256_set1_ps(act->scale[tb_base + (size_t)k0]);
                __m256 vS0 = _mm256_set1_ps(act->bsum[tb_base + (size_t)k0]);
                __m256 vs1 = _mm256_set1_ps(act->scale[tb_base + (size_t)k1]);
                __m256 vS1 = _mm256_set1_ps(act->bsum[tb_base + (size_t)k1]);

                facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo[k0], vs0), blk0_lo,
                                          lut_fmadd_ps(bias_lo[k0], vS0, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi[k0], vs0), blk0_hi,
                                          lut_fmadd_ps(bias_hi[k0], vS0, facc_hi[t]));
                facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo[k1], vs1), blk1_lo,
                                          lut_fmadd_ps(bias_lo[k1], vS1, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi[k1], vs1), blk1_hi,
                                          lut_fmadd_ps(bias_hi[k1], vS1, facc_hi[t]));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* 16-row on-the-fly AVX2 vpermps kernel for WT_Q4 (B=4) under LUT_PREC_FP32. */
static void lut_q4_16_fp32_avx2(const QMat *W0, int64_t r0,
                                const LutActTable *act,
                                float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = (size_t)nb * 2u;
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);
    const __m256 v2        = _mm256_set1_ps(2.0f);
    const __m256 v4        = _mm256_set1_ps(4.0f);
    const __m256 v8        = _mm256_set1_ps(8.0f);

    const uint8_t *row_ptr[16];
    for (int i = 0; i < 16; i++) row_ptr[i] = W0->data + (size_t)(r0 + i) * W0->row_bytes;

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        _Alignas(32) uint8_t idx_buf[4][8][16];
        const size_t blk_off = q_base + (size_t)b * 16u;
        for (int i = 0; i < 16; i++) {
            const uint8_t *qb = row_ptr[i] + blk_off;
            for (int j = 0; j < 4; j++) {
                uint32_t dw = lut_read_u32(qb + (size_t)j * 4u);
                idx_buf[0][j][i]     = (uint8_t)(((((dw >> 0) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[1][j][i]     = (uint8_t)(((((dw >> 1) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[2][j][i]     = (uint8_t)(((((dw >> 2) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[3][j][i]     = (uint8_t)(((((dw >> 3) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[0][j + 4][i] = (uint8_t)(((((dw >> 4) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[1][j + 4][i] = (uint8_t)(((((dw >> 5) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[2][j + 4][i] = (uint8_t)(((((dw >> 6) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
                idx_buf[3][j + 4][i] = (uint8_t)(((((dw >> 7) & 0x01010101u) * 0x01020408u) >> 24) & 0x0Fu);
            }
        }

        float d_arr[16];
        const size_t sc_off = (size_t)b * 2u;
        for (int i = 0; i < 16; i++) d_arr[i] = f16_to_f32(lut_read_u16(row_ptr[i] + sc_off));
        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb * 128u;
            __m256 blk_lo = _mm256_setzero_ps(), blk_hi = _mm256_setzero_ps();

            for (int p = 0; p < 4; p++) {
                __m256 p_lo = _mm256_setzero_ps(), p_hi = _mm256_setzero_ps();
                for (int m = 0; m < 8; m++) {
                    __m128i id16 = _mm_load_si128((const __m128i *)&idx_buf[p][m][0]);
                    __m256 tbl   = _mm256_loadu_ps(tf_b + (size_t)m * 16u + 8u);
                    p_lo = _mm256_add_ps(p_lo, lut_lookup8_fp32_avx2(tbl, _mm256_cvtepu8_epi32(id16)));
                    p_hi = _mm256_add_ps(p_hi, lut_lookup8_fp32_avx2(tbl, _mm256_cvtepu8_epi32(_mm_srli_si128(id16, 8))));
                }
                if (p == 0) {
                    blk_lo = p_lo; blk_hi = p_hi;
                } else if (p == 1) {
                    blk_lo = lut_fmadd_ps(v2, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v2, p_hi, blk_hi);
                } else if (p == 2) {
                    blk_lo = lut_fmadd_ps(v4, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v4, p_hi, blk_hi);
                } else {
                    blk_lo = lut_fmadd_ps(v8, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v8, p_hi, blk_hi);
                }
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo, vs), blk_lo,
                                      lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi, vs), blk_hi,
                                      lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* -------------------------------------------------------------------------
 * Phase L1: Compiled .vklut single-pointer streaming 16-row AVX2 kernels
 * ------------------------------------------------------------------------- */

static inline void lut_bp4_asym16_int16_avx2(const uint8_t *tile, int cols,
                                             const LutActTable *act,
                                             float *out, int out_stride,
                                             int64_t r0, const int B,
                                             const uint8_t *nz_grp) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const int ngrp = nb / 8;
    const size_t cell_stride = 16u * (16u + (size_t)B * 32u);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf    = _mm256_set1_ps(0.5f);
    const __m256 vhalf_mq = _mm256_set1_ps(0.5f * (float)((1 << B) - 1));

    const __m256 dsc_lo = lut_f16x8_to_ps(tile + 0u);
    const __m256 dsc_hi = lut_f16x8_to_ps(tile + 16u);
    const __m256 dmn_lo = lut_f16x8_to_ps(tile + 32u);
    const __m256 dmn_hi = lut_f16x8_to_ps(tile + 48u);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cell = tile + 64u;
    for (int g = 0; g < ngrp; g++, cell += cell_stride) {
        uint8_t gmask = nz_grp ? nz_grp[g] : 0xFFu;
        if (!gmask) continue;
        const int b = g * 8;
        const uint8_t *sc_p  = cell;
        const uint8_t *mn_p  = cell + 128u;
        const uint8_t *idx_p = cell + 256u;

        __m256 half_d_lo[8], half_d_hi[8], bias_lo[8], bias_hi[8];
        for (int k = 0; k < 8; k++) {
            if (!((gmask >> (k & ~1)) & 3u)) continue;
            __m128i sc16 = _mm_loadu_si128((const __m128i *)(sc_p + (size_t)k * 16u));
            __m128i mn16 = _mm_loadu_si128((const __m128i *)(mn_p + (size_t)k * 16u));
            __m256 sc_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc16));
            __m256 sc_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(sc16, 8)));
            __m256 mn_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn16));
            __m256 mn_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mn16, 8)));

            __m256 d_lo = _mm256_mul_ps(dsc_lo, sc_lo);
            __m256 d_hi = _mm256_mul_ps(dsc_hi, sc_hi);
            __m256 m_lo = _mm256_mul_ps(dmn_lo, mn_lo);
            __m256 m_hi = _mm256_mul_ps(dmn_hi, mn_hi);
            half_d_lo[k] = _mm256_mul_ps(vhalf, d_lo);
            half_d_hi[k] = _mm256_mul_ps(vhalf, d_hi);
            bias_lo[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_lo), m_lo);
            bias_hi[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_hi), m_hi);
        }

        for (int t = 0; t < nt; t++) {
            const size_t tb_base = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb_base * 128u;
            const int8_t  *thi_b = act->hi + tb_base * 128u;

            __m256i tot_lo[8], tot_hi[8];
            for (int p = 0; p < B; p++) {
                __m256i shi[4];
                __m256i slo[8];
                for (int u = 0; u < 4; u++) shi[u] = _mm256_setzero_si256();
                for (int k = 0; k < 8; k++) slo[k] = _mm256_setzero_si256();

                const uint8_t *p_base = idx_p + (size_t)p * 512u;
                for (int m = 0; m < 8; m++) {
                    const uint8_t *pm_base = p_base + (size_t)m * 64u;
                    for (int u = 0; u < 4; u++) {
                        if (!((gmask >> (2 * u)) & 3u)) continue;
                        __m128i pu   = _mm_loadu_si128((const __m128i *)(pm_base + (size_t)u * 16u));
                        __m128i ilo  = _mm_and_si128(pu, m0f_128);
                        __m128i ihi  = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                        __m256i idxu = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                        size_t off0 = ((size_t)(2 * u) * 8u + (size_t)m) * 16u;
                        size_t off1 = ((size_t)(2 * u + 1) * 8u + (size_t)m) * 16u;
                        __m256i tlo_pair = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(tlo_b + off0))),
                            _mm_loadu_si128((const __m128i *)(tlo_b + off1)), 1);
                        __m256i thi_pair = _mm256_inserti128_si256(
                            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(thi_b + off0))),
                            _mm_loadu_si128((const __m128i *)(thi_b + off1)), 1);

                        __m256i vlo = _mm256_shuffle_epi8(tlo_pair, idxu);
                        __m256i vhi = _mm256_shuffle_epi8(thi_pair, idxu);

                        shi[u] = _mm256_add_epi8(shi[u], vhi);
                        slo[2 * u]     = _mm256_add_epi16(
                            slo[2 * u],     _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                        slo[2 * u + 1] = _mm256_add_epi16(
                            slo[2 * u + 1], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
                    }
                }

                for (int u = 0; u < 4; u++) {
                    if (!((gmask >> (2 * u)) & 3u)) continue;
                    __m256i s16_0 = _mm256_add_epi16(
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(shi[u])), 8),
                        slo[2 * u]);
                    __m256i s16_1 = _mm256_add_epi16(
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(shi[u], 1)), 8),
                        slo[2 * u + 1]);

                    __m256i v0_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_0));
                    __m256i v0_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_0, 1));
                    __m256i v1_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16_1));
                    __m256i v1_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16_1, 1));

                    if (p == 0) {
                        tot_lo[2 * u]     = v0_lo;
                        tot_hi[2 * u]     = v0_hi;
                        tot_lo[2 * u + 1] = v1_lo;
                        tot_hi[2 * u + 1] = v1_hi;
                    } else if (p == 1) {
                        tot_lo[2 * u]     = _mm256_add_epi32(tot_lo[2 * u],     _mm256_slli_epi32(v0_lo, 1));
                        tot_hi[2 * u]     = _mm256_add_epi32(tot_hi[2 * u],     _mm256_slli_epi32(v0_hi, 1));
                        tot_lo[2 * u + 1] = _mm256_add_epi32(tot_lo[2 * u + 1], _mm256_slli_epi32(v1_lo, 1));
                        tot_hi[2 * u + 1] = _mm256_add_epi32(tot_hi[2 * u + 1], _mm256_slli_epi32(v1_hi, 1));
                    } else {
                        tot_lo[2 * u]     = _mm256_add_epi32(tot_lo[2 * u],     _mm256_slli_epi32(v0_lo, 2));
                        tot_hi[2 * u]     = _mm256_add_epi32(tot_hi[2 * u],     _mm256_slli_epi32(v0_hi, 2));
                        tot_lo[2 * u + 1] = _mm256_add_epi32(tot_lo[2 * u + 1], _mm256_slli_epi32(v1_lo, 2));
                        tot_hi[2 * u + 1] = _mm256_add_epi32(tot_hi[2 * u + 1], _mm256_slli_epi32(v1_hi, 2));
                    }
                }
            }

            for (int k = 0; k < 8; k++) {
                if (!((gmask >> (k & ~1)) & 3u)) continue;
                __m256 vs = _mm256_set1_ps(act->scale[tb_base + (size_t)k]);
                __m256 vS = _mm256_set1_ps(act->bsum[tb_base + (size_t)k]);
                facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo[k], vs), _mm256_cvtepi32_ps(tot_lo[k]),
                                          lut_fmadd_ps(bias_lo[k], vS, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi[k], vs), _mm256_cvtepi32_ps(tot_hi[k]),
                                          lut_fmadd_ps(bias_hi[k], vS, facc_hi[t]));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

static inline void lut_bp4_asym16_fp32_avx2(const uint8_t *tile, int cols,
                                            const LutActTable *act,
                                            float *out, int out_stride,
                                            int64_t r0, const int B,
                                            const uint8_t *nz_grp) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const int ngrp = nb / 8;
    const size_t cell_stride = 16u * (16u + (size_t)B * 32u);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf    = _mm256_set1_ps(0.5f);
    const __m256 vhalf_mq = _mm256_set1_ps(0.5f * (float)((1 << B) - 1));
    const __m256 v2       = _mm256_set1_ps(2.0f);
    const __m256 v4       = _mm256_set1_ps(4.0f);

    const __m256 dsc_lo = lut_f16x8_to_ps(tile + 0u);
    const __m256 dsc_hi = lut_f16x8_to_ps(tile + 16u);
    const __m256 dmn_lo = lut_f16x8_to_ps(tile + 32u);
    const __m256 dmn_hi = lut_f16x8_to_ps(tile + 48u);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cell = tile + 64u;
    for (int g = 0; g < ngrp; g++, cell += cell_stride) {
        uint8_t gmask = nz_grp ? nz_grp[g] : 0xFFu;
        if (!gmask) continue;
        const int b = g * 8;
        const uint8_t *sc_p  = cell;
        const uint8_t *mn_p  = cell + 128u;
        const uint8_t *idx_p = cell + 256u;

        __m256 half_d_lo[8], half_d_hi[8], bias_lo[8], bias_hi[8];
        for (int k = 0; k < 8; k++) {
            if (!((gmask >> (k & ~1)) & 3u)) continue;
            __m128i sc16 = _mm_loadu_si128((const __m128i *)(sc_p + (size_t)k * 16u));
            __m128i mn16 = _mm_loadu_si128((const __m128i *)(mn_p + (size_t)k * 16u));
            __m256 sc_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc16));
            __m256 sc_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(sc16, 8)));
            __m256 mn_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn16));
            __m256 mn_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mn16, 8)));

            __m256 d_lo = _mm256_mul_ps(dsc_lo, sc_lo);
            __m256 d_hi = _mm256_mul_ps(dsc_hi, sc_hi);
            __m256 m_lo = _mm256_mul_ps(dmn_lo, mn_lo);
            __m256 m_hi = _mm256_mul_ps(dmn_hi, mn_hi);
            half_d_lo[k] = _mm256_mul_ps(vhalf, d_lo);
            half_d_hi[k] = _mm256_mul_ps(vhalf, d_hi);
            bias_lo[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_lo), m_lo);
            bias_hi[k]   = _mm256_sub_ps(_mm256_mul_ps(vhalf_mq, d_hi), m_hi);
        }

        for (int t = 0; t < nt; t++) {
            const size_t tb_base = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb_base * 128u;

            for (int u = 0; u < 4; u++) {
                if (!((gmask >> (2 * u)) & 3u)) continue;
                const float *tf0 = tf_b + (size_t)(2 * u) * 128u;
                const float *tf1 = tf_b + (size_t)(2 * u + 1) * 128u;
                __m256 blk0_lo = _mm256_setzero_ps(), blk0_hi = _mm256_setzero_ps();
                __m256 blk1_lo = _mm256_setzero_ps(), blk1_hi = _mm256_setzero_ps();

                for (int p = 0; p < B; p++) {
                    __m256 p0_lo = _mm256_setzero_ps(), p0_hi = _mm256_setzero_ps();
                    __m256 p1_lo = _mm256_setzero_ps(), p1_hi = _mm256_setzero_ps();
                    const uint8_t *p_base = idx_p + (size_t)p * 512u + (size_t)u * 16u;
                    for (int m = 0; m < 8; m++) {
                        __m128i pu  = _mm_loadu_si128((const __m128i *)(p_base + (size_t)m * 64u));
                        __m128i ilo = _mm_and_si128(pu, m0f_128);
                        __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                        __m256 tbl0 = _mm256_loadu_ps(tf0 + (size_t)m * 16u + 8u);
                        __m256 tbl1 = _mm256_loadu_ps(tf1 + (size_t)m * 16u + 8u);
                        p0_lo = _mm256_add_ps(p0_lo, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(ilo)));
                        p0_hi = _mm256_add_ps(p0_hi, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))));
                        p1_lo = _mm256_add_ps(p1_lo, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(ihi)));
                        p1_hi = _mm256_add_ps(p1_hi, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))));
                    }
                    if (p == 0) {
                        blk0_lo = p0_lo; blk0_hi = p0_hi;
                        blk1_lo = p1_lo; blk1_hi = p1_hi;
                    } else if (p == 1) {
                        blk0_lo = lut_fmadd_ps(v2, p0_lo, blk0_lo);
                        blk0_hi = lut_fmadd_ps(v2, p0_hi, blk0_hi);
                        blk1_lo = lut_fmadd_ps(v2, p1_lo, blk1_lo);
                        blk1_hi = lut_fmadd_ps(v2, p1_hi, blk1_hi);
                    } else {
                        blk0_lo = lut_fmadd_ps(v4, p0_lo, blk0_lo);
                        blk0_hi = lut_fmadd_ps(v4, p0_hi, blk0_hi);
                        blk1_lo = lut_fmadd_ps(v4, p1_lo, blk1_lo);
                        blk1_hi = lut_fmadd_ps(v4, p1_hi, blk1_hi);
                    }
                }

                int k0 = 2 * u, k1 = 2 * u + 1;
                __m256 vs0 = _mm256_set1_ps(act->scale[tb_base + (size_t)k0]);
                __m256 vS0 = _mm256_set1_ps(act->bsum[tb_base + (size_t)k0]);
                __m256 vs1 = _mm256_set1_ps(act->scale[tb_base + (size_t)k1]);
                __m256 vS1 = _mm256_set1_ps(act->bsum[tb_base + (size_t)k1]);

                facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo[k0], vs0), blk0_lo,
                                          lut_fmadd_ps(bias_lo[k0], vS0, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi[k0], vs0), blk0_hi,
                                          lut_fmadd_ps(bias_hi[k0], vS0, facc_hi[t]));
                facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo[k1], vs1), blk1_lo,
                                          lut_fmadd_ps(bias_lo[k1], vS1, facc_lo[t]));
                facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi[k1], vs1), blk1_hi,
                                          lut_fmadd_ps(bias_hi[k1], vS1, facc_hi[t]));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

static void lut_bp4_q4_16_int16_avx2(const uint8_t *tile, int cols,
                                     const LutActTable *act,
                                     float *out, int out_stride,
                                     int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const __m128i m0f_128  = _mm_set1_epi8(0x0F);
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cell = tile;
    for (int b = 0; b < nb; b++, cell += 288u) {
        __m256 d_lo = lut_f16x8_to_ps(cell + 0u);
        __m256 d_hi = lut_f16x8_to_ps(cell + 16u);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);
        const uint8_t *idx_p = cell + 32u;

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb * 128u;
            const int8_t  *thi_b = act->hi + tb * 128u;

            __m256i tot_lo = _mm256_setzero_si256();
            __m256i tot_hi = _mm256_setzero_si256();

            for (int p = 0; p < 4; p++) {
                __m256i shi_pair = _mm256_setzero_si256();
                __m256i slo_0    = _mm256_setzero_si256();
                __m256i slo_1    = _mm256_setzero_si256();
                const uint8_t *p_base = idx_p + (size_t)p * 64u;

                for (int u = 0; u < 4; u++) {
                    __m128i pu   = _mm_loadu_si128((const __m128i *)(p_base + (size_t)u * 16u));
                    __m128i ilo  = _mm_and_si128(pu, m0f_128);
                    __m128i ihi  = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                    __m256i idx2 = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                    __m256i tlo2 = _mm256_loadu_si256((const __m256i *)(tlo_b + (size_t)u * 32u));
                    __m256i thi2 = _mm256_loadu_si256((const __m256i *)(thi_b + (size_t)u * 32u));
                    __m256i vlo  = _mm256_shuffle_epi8(tlo2, idx2);
                    __m256i vhi  = _mm256_shuffle_epi8(thi2, idx2);

                    shi_pair = _mm256_add_epi8(shi_pair, vhi);
                    slo_0 = _mm256_add_epi16(slo_0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                    slo_1 = _mm256_add_epi16(slo_1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
                }

                __m128i shi_128 = _mm_add_epi8(
                    _mm256_castsi256_si128(shi_pair),
                    _mm256_extracti128_si256(shi_pair, 1));
                __m256i slo_tot = _mm256_add_epi16(slo_0, slo_1);
                __m256i s16 = _mm256_add_epi16(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(shi_128), 8), slo_tot);

                __m256i v_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16));
                __m256i v_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16, 1));

                if (p == 0) {
                    tot_lo = v_lo; tot_hi = v_hi;
                } else if (p == 1) {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 1));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 1));
                } else if (p == 2) {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 2));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 2));
                } else {
                    tot_lo = _mm256_add_epi32(tot_lo, _mm256_slli_epi32(v_lo, 3));
                    tot_hi = _mm256_add_epi32(tot_hi, _mm256_slli_epi32(v_hi, 3));
                }
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo, vs), _mm256_cvtepi32_ps(tot_lo),
                                      lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi, vs), _mm256_cvtepi32_ps(tot_hi),
                                      lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

static void lut_bp4_q4_16_fp32_avx2(const uint8_t *tile, int cols,
                                    const LutActTable *act,
                                    float *out, int out_stride,
                                    int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const __m128i m0f_128  = _mm_set1_epi8(0x0F);
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);
    const __m256 v2        = _mm256_set1_ps(2.0f);
    const __m256 v4        = _mm256_set1_ps(4.0f);
    const __m256 v8        = _mm256_set1_ps(8.0f);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cell = tile;
    for (int b = 0; b < nb; b++, cell += 288u) {
        __m256 d_lo = lut_f16x8_to_ps(cell + 0u);
        __m256 d_hi = lut_f16x8_to_ps(cell + 16u);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);
        const uint8_t *idx_p = cell + 32u;

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb * 128u;
            __m256 blk_lo = _mm256_setzero_ps(), blk_hi = _mm256_setzero_ps();

            for (int p = 0; p < 4; p++) {
                __m256 p_lo = _mm256_setzero_ps(), p_hi = _mm256_setzero_ps();
                const uint8_t *p_base = idx_p + (size_t)p * 64u;
                for (int u = 0; u < 4; u++) {
                    __m128i pu  = _mm_loadu_si128((const __m128i *)(p_base + (size_t)u * 16u));
                    __m128i ilo = _mm_and_si128(pu, m0f_128);
                    __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                    __m256 tbl0 = _mm256_loadu_ps(tf_b + (size_t)(2 * u) * 16u + 8u);
                    __m256 tbl1 = _mm256_loadu_ps(tf_b + (size_t)(2 * u + 1) * 16u + 8u);

                    p_lo = _mm256_add_ps(p_lo, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(ilo)));
                    p_hi = _mm256_add_ps(p_hi, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))));
                    p_lo = _mm256_add_ps(p_lo, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(ihi)));
                    p_hi = _mm256_add_ps(p_hi, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))));
                }
                if (p == 0) {
                    blk_lo = p_lo; blk_hi = p_hi;
                } else if (p == 1) {
                    blk_lo = lut_fmadd_ps(v2, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v2, p_hi, blk_hi);
                } else if (p == 2) {
                    blk_lo = lut_fmadd_ps(v4, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v4, p_hi, blk_hi);
                } else {
                    blk_lo = lut_fmadd_ps(v8, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(v8, p_hi, blk_hi);
                }
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo, vs), blk_lo,
                                      lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi, vs), blk_hi,
                                      lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* 16-row AVX2 vpshufb kernel for WT_Q8 (B=8, u = q ^ 0x80) under LUT_PREC_INT16. */
static void lut_q8_16_int16_avx2(const uint8_t *const row_ptr[16], int cols,
                                 const LutActTable *act,
                                 float *out, int out_stride, int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = (size_t)nb * 2u;
    const __m256i sign80  = _mm256_set1_epi8((char)0x80);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        _Alignas(32) uint32_t mask[8][16];
        const size_t blk_off = q_base + (size_t)b * 32u;
        for (int i = 0; i < 16; i++) {
            __m256i u = _mm256_xor_si256(
                _mm256_loadu_si256((const __m256i *)(row_ptr[i] + blk_off)), sign80);
            mask[0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 7));
            mask[1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 6));
            mask[2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 5));
            mask[3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 4));
            mask[4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 3));
            mask[5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 2));
            mask[6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 1));
            mask[7][i] = (uint32_t)_mm256_movemask_epi8(u);
        }

        __m128i pm[8][4];
        for (int p = 0; p < 8; p++) {
            lut_transpose_16x4(mask[p], pm[p]);
        }

        float d_arr[16];
        const size_t sc_off = (size_t)b * 2u;
        for (int i = 0; i < 16; i++) d_arr[i] = f16_to_f32(lut_read_u16(row_ptr[i] + sc_off));
        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb * 128u;
            const int8_t  *thi_b = act->hi + tb * 128u;

            __m256i blk_lo = _mm256_setzero_si256();
            __m256i blk_hi = _mm256_setzero_si256();
            for (int p = 0; p < 8; p++) {
                __m128i shi = _mm_setzero_si128();
                __m256i slo = _mm256_setzero_si256();
                for (int u = 0; u < 4; u++) {
                    __m128i pu   = pm[p][u];
                    __m128i ilo  = _mm_and_si128(pu, m0f_128);
                    __m128i ihi  = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                    __m256i idxu = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                    size_t off0 = (size_t)(2 * u) * 16u;
                    size_t off1 = (size_t)(2 * u + 1) * 16u;
                    __m256i tlo_pair = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(tlo_b + off0))),
                        _mm_loadu_si128((const __m128i *)(tlo_b + off1)), 1);
                    __m256i thi_pair = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(thi_b + off0))),
                        _mm_loadu_si128((const __m128i *)(thi_b + off1)), 1);

                    __m256i vlo = _mm256_shuffle_epi8(tlo_pair, idxu);
                    __m256i vhi = _mm256_shuffle_epi8(thi_pair, idxu);

                    shi = _mm_add_epi8(shi, _mm_add_epi8(_mm256_castsi256_si128(vhi),
                                                         _mm256_extracti128_si256(vhi, 1)));
                    slo = _mm256_add_epi16(slo, _mm256_add_epi16(
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)),
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1))));
                }
                __m256i sum16 = _mm256_add_epi16(_mm256_slli_epi16(_mm256_cvtepi8_epi16(shi), 8), slo);
                __m256i p_lo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum16));
                __m256i p_hi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum16, 1));
                blk_lo = _mm256_add_epi32(blk_lo, _mm256_slli_epi32(p_lo, p));
                blk_hi = _mm256_add_epi32(blk_hi, _mm256_slli_epi32(p_hi, p));
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo, vs), _mm256_cvtepi32_ps(blk_lo),
                                      lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi, vs), _mm256_cvtepi32_ps(blk_hi),
                                      lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* 16-row AVX2 vpermps kernel for WT_Q8 (B=8, u = q ^ 0x80) under LUT_PREC_FP32. */
static void lut_q8_16_fp32_avx2(const uint8_t *const row_ptr[16], int cols,
                                const LutActTable *act,
                                float *out, int out_stride, int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = (size_t)nb * 2u;
    const __m256i sign80  = _mm256_set1_epi8((char)0x80);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256 vhalf     = _mm256_set1_ps(0.5f);
    const __m256 vneg_half = _mm256_set1_ps(-0.5f);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        _Alignas(32) uint32_t mask[8][16];
        const size_t blk_off = q_base + (size_t)b * 32u;
        for (int i = 0; i < 16; i++) {
            __m256i u = _mm256_xor_si256(
                _mm256_loadu_si256((const __m256i *)(row_ptr[i] + blk_off)), sign80);
            mask[0][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 7));
            mask[1][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 6));
            mask[2][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 5));
            mask[3][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 4));
            mask[4][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 3));
            mask[5][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 2));
            mask[6][i] = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(u, 1));
            mask[7][i] = (uint32_t)_mm256_movemask_epi8(u);
        }

        __m128i pm[8][4];
        for (int p = 0; p < 8; p++) {
            lut_transpose_16x4(mask[p], pm[p]);
        }

        float d_arr[16];
        const size_t sc_off = (size_t)b * 2u;
        for (int i = 0; i < 16; i++) d_arr[i] = f16_to_f32(lut_read_u16(row_ptr[i] + sc_off));
        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);
        __m256 half_d_lo = _mm256_mul_ps(vhalf, d_lo);
        __m256 half_d_hi = _mm256_mul_ps(vhalf, d_hi);
        __m256 bias_lo   = _mm256_mul_ps(vneg_half, d_lo);
        __m256 bias_hi   = _mm256_mul_ps(vneg_half, d_hi);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb * 128u;
            __m256 blk_lo = _mm256_setzero_ps();
            __m256 blk_hi = _mm256_setzero_ps();

            for (int p = 0; p < 8; p++) {
                __m256 p_lo = _mm256_setzero_ps();
                __m256 p_hi = _mm256_setzero_ps();
                for (int u = 0; u < 4; u++) {
                    __m128i pu  = pm[p][u];
                    __m128i ilo = _mm_and_si128(pu, m0f_128);
                    __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                    __m256 tbl0 = _mm256_loadu_ps(tf_b + (size_t)(2 * u) * 16u + 8u);
                    p_lo = _mm256_add_ps(p_lo, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(ilo)));
                    p_hi = _mm256_add_ps(p_hi, lut_lookup8_fp32_avx2(tbl0, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))));

                    __m256 tbl1 = _mm256_loadu_ps(tf_b + (size_t)(2 * u + 1) * 16u + 8u);
                    p_lo = _mm256_add_ps(p_lo, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(ihi)));
                    p_hi = _mm256_add_ps(p_hi, lut_lookup8_fp32_avx2(tbl1, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))));
                }
                if (p == 0) {
                    blk_lo = p_lo;
                    blk_hi = p_hi;
                } else {
                    __m256 pw = _mm256_set1_ps((float)(1 << p));
                    blk_lo = lut_fmadd_ps(pw, p_lo, blk_lo);
                    blk_hi = lut_fmadd_ps(pw, p_hi, blk_hi);
                }
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 vS = _mm256_set1_ps(act->bsum[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_lo, vs), blk_lo,
                                      lut_fmadd_ps(bias_lo, vS, facc_lo[t]));
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(half_d_hi, vs), blk_hi,
                                      lut_fmadd_ps(bias_hi, vS, facc_hi[t]));
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, facc_lo[t]);
        _mm256_storeu_ps(dst_row + 8, facc_hi[t]);
    }
}

/* -------------------------------------------------------------------------
 * Phase L3: Native 1.58-Bit Ternary (WT_TQ2) AVX2 Kernels (raw TL1 + compiled TL2)
 * ------------------------------------------------------------------------- */

static inline __m256i lut_mask16_to_sign16(uint16_t m) {
    const __m256i bits = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        256, 512, 1024, 2048, 4096, 8192, 16384, (short)0x8000);
    __m256i mv = _mm256_set1_epi16((short)m);
    __m256i is_neg = _mm256_cmpeq_epi16(_mm256_and_si256(mv, bits), bits);
    return _mm256_or_si256(is_neg, _mm256_set1_epi16(1));
}

static inline __m256 lut_lookup8_fp32_16_avx2(__m256 tbl_lo, __m256 tbl_hi, __m256i idx8) {
    __m256 vlo = _mm256_permutevar8x32_ps(tbl_lo, idx8);
    __m256 vhi = _mm256_permutevar8x32_ps(tbl_hi, idx8);
    __m256 sel = _mm256_castsi256_ps(_mm256_slli_epi32(idx8, 28));
    return _mm256_blendv_ps(vlo, vhi, sel);
}

static inline __m256 lut_mask8_to_signps(uint8_t m) {
    const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256i mv = _mm256_set1_epi32((int)m);
    __m256i eq = _mm256_cmpeq_epi32(_mm256_and_si256(mv, bits), bits);
    return _mm256_castsi256_ps(_mm256_slli_epi32(eq, 31));
}

/* 16-row raw WT_TQ2 AVX2 vpshufb kernel against LUT_ACT_TL1 (LUT_PREC_INT16). */
static void lut_tq2_raw16_int16_avx2(const QMat *W0, int64_t r0,
                                     const LutActTable *act,
                                     float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = 4u + 2u * (size_t)nb;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i san_128 = _mm_setr_epi8(0, 1, 2, 1,  4, 5, 6, 5,  8, 9, 10, 9,  4, 5, 6, 5);

    const uint8_t *row_ptr[16];
    float row_d_arr[16];
    for (int i = 0; i < 16; i++) {
        const uint8_t *rp = W0->data + (size_t)(r0 + i) * W0->row_bytes;
        row_ptr[i] = rp;
        memcpy(&row_d_arr[i], rp, 4u);
    }
    const __m256 row_d_lo = _mm256_loadu_ps(row_d_arr);
    const __m256 row_d_hi = _mm256_loadu_ps(row_d_arr + 8);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        _Alignas(16) uint32_t w_lo[16], w_hi[16];
        float d_arr[16];
        const size_t sc_off = 4u + 2u * (size_t)b;
        const size_t qb_off = q_base + (size_t)b * 8u;
        for (int i = 0; i < 16; i++) {
            const uint8_t *rp = row_ptr[i];
            d_arr[i] = f16_to_f32(lut_read_u16(rp + sc_off));
            w_lo[i] = lut_read_u32(rp + qb_off + 0u);
            w_hi[i] = lut_read_u32(rp + qb_off + 4u);
        }

        __m128i p8[8];
        lut_transpose_16x4(w_lo, &p8[0]);
        lut_transpose_16x4(w_hi, &p8[4]);

        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo_b = act->lo + tb * 256u;
            const int8_t  *thi_b = act->hi + tb * 256u;

            __m256i shi_pair = _mm256_setzero_si256();
            __m256i slo_0    = _mm256_setzero_si256();
            __m256i slo_1    = _mm256_setzero_si256();

            for (int k = 0; k < 8; k++) {
                __m128i ilo = _mm_shuffle_epi8(san_128, _mm_and_si128(p8[k], m0f_128));
                __m128i ihi = _mm_shuffle_epi8(san_128, _mm_and_si128(_mm_srli_epi16(p8[k], 4), m0f_128));
                __m256i idx2 = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                __m256i tlo2 = _mm256_loadu_si256((const __m256i *)(tlo_b + (size_t)k * 32u));
                __m256i thi2 = _mm256_loadu_si256((const __m256i *)(thi_b + (size_t)k * 32u));

                __m256i vlo = _mm256_shuffle_epi8(tlo2, idx2);
                __m256i vhi = _mm256_shuffle_epi8(thi2, idx2);

                /* 8 * [-8, +7] = [-64, +56] per half -> sum of halves in [-128, +112] (overflow-free). */
                shi_pair = _mm256_add_epi8(shi_pair, vhi);
                slo_0 = _mm256_add_epi16(slo_0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                slo_1 = _mm256_add_epi16(slo_1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
            }

            __m128i shi_128 = _mm_add_epi8(
                _mm256_castsi256_si128(shi_pair),
                _mm256_extracti128_si256(shi_pair, 1));
            __m256i slo_tot = _mm256_add_epi16(slo_0, slo_1);
            __m256i s16 = _mm256_add_epi16(
                _mm256_slli_epi16(_mm256_cvtepi8_epi16(shi_128), 8), slo_tot);

            __m256 fsum_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s16)));
            __m256 fsum_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s16, 1)));
            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d_lo, vs), fsum_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d_hi, vs), fsum_hi, facc_hi[t]);
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, _mm256_mul_ps(row_d_lo, facc_lo[t]));
        _mm256_storeu_ps(dst_row + 8, _mm256_mul_ps(row_d_hi, facc_hi[t]));
    }
}

/* 16-row raw WT_TQ2 AVX2 vpermps kernel against LUT_ACT_TL1 (LUT_PREC_FP32). */
static void lut_tq2_raw16_fp32_avx2(const QMat *W0, int64_t r0,
                                    const LutActTable *act,
                                    float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    const int nt = act->nt;
    const size_t q_base = 4u + 2u * (size_t)nb;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i san_128 = _mm_setr_epi8(0, 1, 2, 1,  4, 5, 6, 5,  8, 9, 10, 9,  4, 5, 6, 5);

    const uint8_t *row_ptr[16];
    float row_d_arr[16];
    for (int i = 0; i < 16; i++) {
        const uint8_t *rp = W0->data + (size_t)(r0 + i) * W0->row_bytes;
        row_ptr[i] = rp;
        memcpy(&row_d_arr[i], rp, 4u);
    }
    const __m256 row_d_lo = _mm256_loadu_ps(row_d_arr);
    const __m256 row_d_hi = _mm256_loadu_ps(row_d_arr + 8);

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; b++) {
        _Alignas(16) uint32_t w_lo[16], w_hi[16];
        float d_arr[16];
        const size_t sc_off = 4u + 2u * (size_t)b;
        const size_t qb_off = q_base + (size_t)b * 8u;
        for (int i = 0; i < 16; i++) {
            const uint8_t *rp = row_ptr[i];
            d_arr[i] = f16_to_f32(lut_read_u16(rp + sc_off));
            w_lo[i] = lut_read_u32(rp + qb_off + 0u);
            w_hi[i] = lut_read_u32(rp + qb_off + 4u);
        }

        __m128i p8[8];
        lut_transpose_16x4(w_lo, &p8[0]);
        lut_transpose_16x4(w_hi, &p8[4]);

        __m256 d_lo = _mm256_loadu_ps(d_arr);
        __m256 d_hi = _mm256_loadu_ps(d_arr + 8);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf_b = act->f32 + tb * 256u;
            __m256 blk_lo = _mm256_setzero_ps();
            __m256 blk_hi = _mm256_setzero_ps();

            for (int k = 0; k < 8; k++) {
                __m128i ilo = _mm_shuffle_epi8(san_128, _mm_and_si128(p8[k], m0f_128));
                __m128i ihi = _mm_shuffle_epi8(san_128, _mm_and_si128(_mm_srli_epi16(p8[k], 4), m0f_128));

                const float *f0 = tf_b + (size_t)(2 * k) * 16u;
                const float *f1 = f0 + 16u;
                __m256 t0_lo = _mm256_loadu_ps(f0 + 0u), t0_hi = _mm256_loadu_ps(f0 + 8u);
                __m256 t1_lo = _mm256_loadu_ps(f1 + 0u), t1_hi = _mm256_loadu_ps(f1 + 8u);

                blk_lo = _mm256_add_ps(blk_lo, lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(ilo)));
                blk_hi = _mm256_add_ps(blk_hi, lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))));
                blk_lo = _mm256_add_ps(blk_lo, lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(ihi)));
                blk_hi = _mm256_add_ps(blk_hi, lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))));
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d_lo, vs), blk_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d_hi, vs), blk_hi, facc_hi[t]);
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, _mm256_mul_ps(row_d_lo, facc_lo[t]));
        _mm256_storeu_ps(dst_row + 8, _mm256_mul_ps(row_d_hi, facc_hi[t]));
    }
}

/* Compiled .vklut 16-row LUT_KIND_TL2 AVX2 vpshufb + sign_epi16 kernel (LUT_PREC_INT16). */
static void lut_tl2_tile16_int16_avx2(const uint8_t *tile, int cols,
                                      const LutActTable *act,
                                      float *out, int out_stride, int64_t r0) {
    const int nb = cols / QBLOCK;
    const int npairs = nb / 2;
    const int nt = act->nt;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    const __m256 row_d_lo = _mm256_loadu_ps((const float *)(tile + 0u));
    const __m256 row_d_hi = _mm256_loadu_ps((const float *)(tile + 32u));

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cur = tile + 64u;
    for (int p = 0; p < npairs; p++, cur += 288u) {
        const int b0 = 2 * p;
        const __m256 d0_lo = lut_f16x8_to_ps(cur + 0u);
        const __m256 d0_hi = lut_f16x8_to_ps(cur + 16u);
        const __m256 d1_lo = lut_f16x8_to_ps(cur + 32u);
        const __m256 d1_hi = lut_f16x8_to_ps(cur + 48u);
        const uint8_t *idx_p = cur + 64u;
        const uint8_t *sgn_p = cur + 240u;

        uint16_t sgn0[11], sgn1[11];
        memcpy(sgn0, sgn_p, 22u);
        memcpy(sgn1, sgn_p + 22u, 22u);

        for (int t = 0; t < nt; t++) {
            const size_t tb0 = (size_t)t * (size_t)act->nb + (size_t)b0;
            const size_t tb1 = tb0 + 1u;
            const uint8_t *tlo0 = act->lo + tb0 * 176u;
            const int8_t  *thi0 = act->hi + tb0 * 176u;
            const uint8_t *tlo1 = act->lo + tb1 * 176u;
            const int8_t  *thi1 = act->hi + tb1 * 176u;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();

            for (int g = 0; g < 11; g++) {
                __m128i pu  = _mm_loadu_si128((const __m128i *)(idx_p + (size_t)g * 16u));
                __m128i ilo = _mm_and_si128(pu, m0f_128);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                __m256i idxu = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                __m256i tlo_pair = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(tlo0 + (size_t)g * 16u))),
                    _mm_loadu_si128((const __m128i *)(tlo1 + (size_t)g * 16u)), 1);
                __m256i thi_pair = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(thi0 + (size_t)g * 16u))),
                    _mm_loadu_si128((const __m128i *)(thi1 + (size_t)g * 16u)), 1);

                __m256i vlo = _mm256_shuffle_epi8(tlo_pair, idxu);
                __m256i vhi = _mm256_shuffle_epi8(thi_pair, idxu);

                __m256i val0 = _mm256_or_si256(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vhi)), 8),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                __m256i val1 = _mm256_or_si256(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vhi, 1)), 8),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));

                acc0 = _mm256_add_epi16(acc0, _mm256_sign_epi16(val0, lut_mask16_to_sign16(sgn0[g])));
                acc1 = _mm256_add_epi16(acc1, _mm256_sign_epi16(val1, lut_mask16_to_sign16(sgn1[g])));
            }

            __m256 vs0 = _mm256_set1_ps(act->scale[tb0]);
            __m256 vs1 = _mm256_set1_ps(act->scale[tb1]);
            __m256 f0_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc0)));
            __m256 f0_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc0, 1)));
            __m256 f1_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)));
            __m256 f1_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)));

            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d0_lo, vs0), f0_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d0_hi, vs0), f0_hi, facc_hi[t]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d1_lo, vs1), f1_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d1_hi, vs1), f1_hi, facc_hi[t]);
        }
    }

    if (nb & 1) {
        const int b = nb - 1;
        const __m256 d_lo = lut_f16x8_to_ps(cur + 0u);
        const __m256 d_hi = lut_f16x8_to_ps(cur + 16u);
        const uint8_t *idx_p = cur + 32u;
        const uint8_t *sgn_p = cur + 128u;
        uint16_t sgn[11];
        memcpy(sgn, sgn_p, 22u);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo = act->lo + tb * 176u;
            const int8_t  *thi = act->hi + tb * 176u;
            __m256i acc = _mm256_setzero_si256();

            for (int u = 0; u < 5; u++) {
                __m128i pu  = _mm_loadu_si128((const __m128i *)(idx_p + (size_t)u * 16u));
                __m128i ilo = _mm_and_si128(pu, m0f_128);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);
                __m256i idxu = _mm256_inserti128_si256(_mm256_castsi128_si256(ilo), ihi, 1);

                __m256i tlo2 = _mm256_loadu_si256((const __m256i *)(tlo + (size_t)u * 32u));
                __m256i thi2 = _mm256_loadu_si256((const __m256i *)(thi + (size_t)u * 32u));
                __m256i vlo = _mm256_shuffle_epi8(tlo2, idxu);
                __m256i vhi = _mm256_shuffle_epi8(thi2, idxu);

                __m256i v0 = _mm256_or_si256(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(vhi)), 8),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vlo)));
                __m256i v1 = _mm256_or_si256(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(vhi, 1)), 8),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vlo, 1)));
                acc = _mm256_add_epi16(acc, _mm256_sign_epi16(v0, lut_mask16_to_sign16(sgn[2 * u])));
                acc = _mm256_add_epi16(acc, _mm256_sign_epi16(v1, lut_mask16_to_sign16(sgn[2 * u + 1])));
            }
            {
                __m128i ilo = _mm_and_si128(_mm_loadu_si128((const __m128i *)(idx_p + 80u)), m0f_128);
                __m128i vlo = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(tlo + 160u)), ilo);
                __m128i vhi = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(thi + 160u)), ilo);
                __m256i v10 = _mm256_or_si256(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(vhi), 8),
                    _mm256_cvtepu8_epi16(vlo));
                acc = _mm256_add_epi16(acc, _mm256_sign_epi16(v10, lut_mask16_to_sign16(sgn[10])));
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            __m256 f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc)));
            __m256 f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc, 1)));
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d_lo, vs), f_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d_hi, vs), f_hi, facc_hi[t]);
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, _mm256_mul_ps(row_d_lo, facc_lo[t]));
        _mm256_storeu_ps(dst_row + 8, _mm256_mul_ps(row_d_hi, facc_hi[t]));
    }
}

/* Compiled .vklut 16-row LUT_KIND_TL2 AVX2 vpermps kernel (LUT_PREC_FP32). */
static void lut_tl2_tile16_fp32_avx2(const uint8_t *tile, int cols,
                                     const LutActTable *act,
                                     float *out, int out_stride, int64_t r0) {
    const int nb = cols / QBLOCK;
    const int npairs = nb / 2;
    const int nt = act->nt;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);

    const __m256 row_d_lo = _mm256_loadu_ps((const float *)(tile + 0u));
    const __m256 row_d_hi = _mm256_loadu_ps((const float *)(tile + 32u));

    __m256 facc_lo[4], facc_hi[4];
    for (int t = 0; t < nt; t++) {
        facc_lo[t] = _mm256_setzero_ps();
        facc_hi[t] = _mm256_setzero_ps();
    }

    const uint8_t *cur = tile + 64u;
    for (int p = 0; p < npairs; p++, cur += 288u) {
        const int b0 = 2 * p;
        const __m256 d0_lo = lut_f16x8_to_ps(cur + 0u);
        const __m256 d0_hi = lut_f16x8_to_ps(cur + 16u);
        const __m256 d1_lo = lut_f16x8_to_ps(cur + 32u);
        const __m256 d1_hi = lut_f16x8_to_ps(cur + 48u);
        const uint8_t *idx_p = cur + 64u;
        const uint8_t *sgn_p = cur + 240u;

        uint16_t sgn0[11], sgn1[11];
        memcpy(sgn0, sgn_p, 22u);
        memcpy(sgn1, sgn_p + 22u, 22u);

        for (int t = 0; t < nt; t++) {
            const size_t tb0 = (size_t)t * (size_t)act->nb + (size_t)b0;
            const size_t tb1 = tb0 + 1u;
            const float *tf0 = act->f32 + tb0 * 176u;
            const float *tf1 = act->f32 + tb1 * 176u;

            __m256 s0_lo = _mm256_setzero_ps(), s0_hi = _mm256_setzero_ps();
            __m256 s1_lo = _mm256_setzero_ps(), s1_hi = _mm256_setzero_ps();

            for (int g = 0; g < 11; g++) {
                __m128i pu  = _mm_loadu_si128((const __m128i *)(idx_p + (size_t)g * 16u));
                __m128i ilo = _mm_and_si128(pu, m0f_128);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                __m256 t0_lo = _mm256_loadu_ps(tf0 + (size_t)g * 16u + 0u);
                __m256 t0_hi = _mm256_loadu_ps(tf0 + (size_t)g * 16u + 8u);
                __m256 t1_lo = _mm256_loadu_ps(tf1 + (size_t)g * 16u + 0u);
                __m256 t1_hi = _mm256_loadu_ps(tf1 + (size_t)g * 16u + 8u);

                __m256 v0_lo = _mm256_xor_ps(lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(ilo)),
                                             lut_mask8_to_signps((uint8_t)(sgn0[g] & 0xFFu)));
                __m256 v0_hi = _mm256_xor_ps(lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))),
                                             lut_mask8_to_signps((uint8_t)(sgn0[g] >> 8)));
                __m256 v1_lo = _mm256_xor_ps(lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(ihi)),
                                             lut_mask8_to_signps((uint8_t)(sgn1[g] & 0xFFu)));
                __m256 v1_hi = _mm256_xor_ps(lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))),
                                             lut_mask8_to_signps((uint8_t)(sgn1[g] >> 8)));

                s0_lo = _mm256_add_ps(s0_lo, v0_lo);
                s0_hi = _mm256_add_ps(s0_hi, v0_hi);
                s1_lo = _mm256_add_ps(s1_lo, v1_lo);
                s1_hi = _mm256_add_ps(s1_hi, v1_hi);
            }

            __m256 vs0 = _mm256_set1_ps(act->scale[tb0]);
            __m256 vs1 = _mm256_set1_ps(act->scale[tb1]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d0_lo, vs0), s0_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d0_hi, vs0), s0_hi, facc_hi[t]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d1_lo, vs1), s1_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d1_hi, vs1), s1_hi, facc_hi[t]);
        }
    }

    if (nb & 1) {
        const int b = nb - 1;
        const __m256 d_lo = lut_f16x8_to_ps(cur + 0u);
        const __m256 d_hi = lut_f16x8_to_ps(cur + 16u);
        const uint8_t *idx_p = cur + 32u;
        const uint8_t *sgn_p = cur + 128u;
        uint16_t sgn[11];
        memcpy(sgn, sgn_p, 22u);

        for (int t = 0; t < nt; t++) {
            const size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf = act->f32 + tb * 176u;
            __m256 s_lo = _mm256_setzero_ps(), s_hi = _mm256_setzero_ps();

            for (int u = 0; u < 5; u++) {
                __m128i pu  = _mm_loadu_si128((const __m128i *)(idx_p + (size_t)u * 16u));
                __m128i ilo = _mm_and_si128(pu, m0f_128);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pu, 4), m0f_128);

                int g0 = 2 * u, g1 = 2 * u + 1;
                __m256 t0_lo = _mm256_loadu_ps(tf + (size_t)g0 * 16u + 0u);
                __m256 t0_hi = _mm256_loadu_ps(tf + (size_t)g0 * 16u + 8u);
                __m256 t1_lo = _mm256_loadu_ps(tf + (size_t)g1 * 16u + 0u);
                __m256 t1_hi = _mm256_loadu_ps(tf + (size_t)g1 * 16u + 8u);

                s_lo = _mm256_add_ps(s_lo, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(ilo)),
                    lut_mask8_to_signps((uint8_t)(sgn[g0] & 0xFFu))));
                s_hi = _mm256_add_ps(s_hi, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t0_lo, t0_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))),
                    lut_mask8_to_signps((uint8_t)(sgn[g0] >> 8))));
                s_lo = _mm256_add_ps(s_lo, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(ihi)),
                    lut_mask8_to_signps((uint8_t)(sgn[g1] & 0xFFu))));
                s_hi = _mm256_add_ps(s_hi, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t1_lo, t1_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ihi, 8))),
                    lut_mask8_to_signps((uint8_t)(sgn[g1] >> 8))));
            }
            {
                __m128i ilo = _mm_and_si128(_mm_loadu_si128((const __m128i *)(idx_p + 80u)), m0f_128);
                __m256 t_lo = _mm256_loadu_ps(tf + 160u);
                __m256 t_hi = _mm256_loadu_ps(tf + 168u);
                s_lo = _mm256_add_ps(s_lo, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t_lo, t_hi, _mm256_cvtepu8_epi32(ilo)),
                    lut_mask8_to_signps((uint8_t)(sgn[10] & 0xFFu))));
                s_hi = _mm256_add_ps(s_hi, _mm256_xor_ps(
                    lut_lookup8_fp32_16_avx2(t_lo, t_hi, _mm256_cvtepu8_epi32(_mm_srli_si128(ilo, 8))),
                    lut_mask8_to_signps((uint8_t)(sgn[10] >> 8))));
            }

            __m256 vs = _mm256_set1_ps(act->scale[tb]);
            facc_lo[t] = lut_fmadd_ps(_mm256_mul_ps(d_lo, vs), s_lo, facc_lo[t]);
            facc_hi[t] = lut_fmadd_ps(_mm256_mul_ps(d_hi, vs), s_hi, facc_hi[t]);
        }
    }

    for (int t = 0; t < nt; t++) {
        float *dst_row = out + (size_t)t * (size_t)out_stride + (size_t)r0;
        _mm256_storeu_ps(dst_row + 0, _mm256_mul_ps(row_d_lo, facc_lo[t]));
        _mm256_storeu_ps(dst_row + 8, _mm256_mul_ps(row_d_hi, facc_hi[t]));
    }
}

static void lut_dot_rows_tail_ref(const QMat *W0, int64_t r0, int64_t r_end,
                                  const LutActTable *act, float *out, int out_stride) {
    float res[4];
    int nt = act->nt;
    if (W0->type == WT_TQ2) {
        for (int64_t r = r0; r < r_end; r++) {
            lut_dot_tq2_ref(W0->data + (size_t)r * W0->row_bytes, W0->cols, act, res);
            for (int t = 0; t < nt; t++) {
                out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
            }
        }
        return;
    }
    if (W0->type == WT_RP_Q4 || W0->type == WT_RP_Q8) {
        uint8_t stack_row[18432];
        uint8_t *heap_row = NULL;
        uint8_t *buf = stack_row;
        if (W0->row_bytes > sizeof(stack_row)) {
            heap_row = (uint8_t *)malloc(W0->row_bytes);
            if (!heap_row) return;
            buf = heap_row;
        }
        int base_t = weight_rp_base(W0->type);
        for (int64_t r = r0; r < r_end; r++) {
            const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
            weight_unrepack_row(W0->type, tile4, (int)(r & 3), W0->cols, buf);
            lut_dot_asym_ref(buf, base_t, W0->cols, act, res);
            for (int t = 0; t < nt; t++) {
                out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
            }
        }
        free(heap_row);
        return;
    }
    for (int64_t r = r0; r < r_end; r++) {
        lut_dot_asym_ref(W0->data + (size_t)r * W0->row_bytes, W0->type, W0->cols, act, res);
        for (int t = 0; t < nt; t++) {
            out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
    }
}

static void lut_dot_rows_rpq4_x86(const QMat *W0, int64_t r0, int64_t r_end,
                                  const LutActTable *act, float *out, int out_stride) {
    int64_t r = r0;
    if ((r & 3) != 0) {
        int64_t next4 = (r + 3) & ~(int64_t)3;
        if (next4 > r_end) next4 = r_end;
        lut_dot_rows_tail_ref(W0, r, next4, act, out, out_stride);
        r = next4;
    }
    if (W0->row_bytes > 0u && r + 16 <= r_end) {
        _Alignas(32) uint8_t stack_buf[16u * 2048u];
        uint8_t *heap_buf = NULL;
        uint8_t *rp_buf = stack_buf;
        if (W0->row_bytes > 2048u) {
            heap_buf = (uint8_t *)malloc(16u * W0->row_bytes);
            if (heap_buf) rp_buf = heap_buf;
        }
        if (W0->row_bytes <= 2048u || heap_buf) {
            QMat tmp = { .data = rp_buf, .type = WT_Q4, .rows = 16, .cols = W0->cols, .row_bytes = W0->row_bytes };
            for (; r + 16 <= r_end; r += 16) {
                for (int i = 0; i < 16; i++) {
                    const uint8_t *tile4 = W0->data + (size_t)((r + i) & ~(int64_t)3) * W0->row_bytes;
                    weight_unrepack_row(WT_RP_Q4, tile4, (int)((r + i) & 3), W0->cols,
                                        rp_buf + (size_t)i * W0->row_bytes);
                }
                if (act->prec == LUT_PREC_INT16) {
                    lut_q4_16_int16_avx2(&tmp, 0, act, out + r, out_stride);
                } else {
                    lut_q4_16_fp32_avx2(&tmp, 0, act, out + r, out_stride);
                }
            }
        }
        free(heap_buf);
    }
    if (r < r_end) {
        lut_dot_rows_tail_ref(W0, r, r_end, act, out, out_stride);
    }
}

static void lut_dot_rows_rpq8_x86(const QMat *W0, int64_t r0, int64_t r_end,
                                  const LutActTable *act, float *out, int out_stride) {
    int64_t r = r0;
    if ((r & 3) != 0) {
        int64_t next4 = (r + 3) & ~(int64_t)3;
        if (next4 > r_end) next4 = r_end;
        lut_dot_rows_tail_ref(W0, r, next4, act, out, out_stride);
        r = next4;
    }
    if (W0->row_bytes > 0u && r + 16 <= r_end) {
        _Alignas(32) uint8_t stack_buf[16u * 2048u];
        uint8_t *heap_buf = NULL;
        uint8_t *rp_buf = stack_buf;
        if (W0->row_bytes > 2048u) {
            heap_buf = (uint8_t *)malloc(16u * W0->row_bytes);
            if (heap_buf) rp_buf = heap_buf;
        }
        if (W0->row_bytes <= 2048u || heap_buf) {
            const uint8_t *rp_ptrs[16];
            for (int i = 0; i < 16; i++) rp_ptrs[i] = rp_buf + (size_t)i * W0->row_bytes;
            for (; r + 16 <= r_end; r += 16) {
                for (int i = 0; i < 16; i++) {
                    const uint8_t *tile4 = W0->data + (size_t)((r + i) & ~(int64_t)3) * W0->row_bytes;
                    weight_unrepack_row(WT_RP_Q8, tile4, (int)((r + i) & 3), W0->cols,
                                        rp_buf + (size_t)i * W0->row_bytes);
                }
                if (act->prec == LUT_PREC_INT16) {
                    lut_q8_16_int16_avx2(rp_ptrs, W0->cols, act, out, out_stride, r);
                } else {
                    lut_q8_16_fp32_avx2(rp_ptrs, W0->cols, act, out, out_stride, r);
                }
            }
        }
        free(heap_buf);
    }
    if (r < r_end) {
        lut_dot_rows_tail_ref(W0, r, r_end, act, out, out_stride);
    }
}

void lut_dot_rows_x86(const QMat *W0, int64_t r0, int nrows,
                      const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || !act || !out || nrows <= 0 || act->nt < 1 || act->nt > 4) return;
    int64_t r = r0;
    int64_t r_end = r0 + nrows;

    if (W0->type == WT_TQ2 && (W0->cols % QBLOCK) == 0) {
        if (act->act_kind == LUT_ACT_TL1) {
            if (act->prec == LUT_PREC_INT16) {
                for (; r + 16 <= r_end; r += 16) lut_tq2_raw16_int16_avx2(W0, r, act, out, out_stride);
            } else {
                for (; r + 16 <= r_end; r += 16) lut_tq2_raw16_fp32_avx2(W0, r, act, out, out_stride);
            }
        }
        if (r < r_end) lut_dot_rows_tail_ref(W0, r, r_end, act, out, out_stride);
        return;
    }

    if (W0->type == WT_RP_Q4 && W0->cols >= 256 && (W0->cols % 256) == 0) {
        lut_dot_rows_rpq4_x86(W0, r, r_end, act, out, out_stride);
        return;
    }
    if (W0->type == WT_RP_Q8 && W0->cols >= 256 && (W0->cols % 256) == 0) {
        lut_dot_rows_rpq8_x86(W0, r, r_end, act, out, out_stride);
        return;
    }

    if (act->prec == LUT_PREC_INT16) {
        if (W0->type == WT_Q2A && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_asym16_int16_avx2(W0, r, act, out, out_stride, 2);
        } else if (W0->type == WT_Q3 && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_asym16_int16_avx2(W0, r, act, out, out_stride, 3);
        } else if (W0->type == WT_Q4 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_q4_16_int16_avx2(W0, r, act, out, out_stride);
        } else if (W0->type == WT_Q8 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end; r += 16) {
                const uint8_t *ptrs[16];
                for (int i = 0; i < 16; i++) ptrs[i] = W0->data + (size_t)(r + i) * W0->row_bytes;
                lut_q8_16_int16_avx2(ptrs, W0->cols, act, out, out_stride, r);
            }
        }
    } else if (act->prec == LUT_PREC_FP32) {
        if (W0->type == WT_Q2A && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_asym16_fp32_avx2(W0, r, act, out, out_stride, 2);
        } else if (W0->type == WT_Q3 && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_asym16_fp32_avx2(W0, r, act, out, out_stride, 3);
        } else if (W0->type == WT_Q4 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end; r += 16) lut_q4_16_fp32_avx2(W0, r, act, out, out_stride);
        } else if (W0->type == WT_Q8 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end; r += 16) {
                const uint8_t *ptrs[16];
                for (int i = 0; i < 16; i++) ptrs[i] = W0->data + (size_t)(r + i) * W0->row_bytes;
                lut_q8_16_fp32_avx2(ptrs, W0->cols, act, out, out_stride, r);
            }
        }
    }

    if (r < r_end) {
        lut_dot_rows_tail_ref(W0, r, r_end, act, out, out_stride);
    }
}

void lut_dot_rows_compiled_x86(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || !act || !out || nrows <= 0 || act->nt < 1 || act->nt > 4) return;
    if (W0->type == WT_TQ2) {
        if (!compiled || !compiled->data || compiled->cols != W0->cols || compiled->src_type != WT_TQ2) {
            lut_dot_rows_x86(W0, r0, nrows, act, out, out_stride);
            return;
        }
        if (compiled->kind != LUT_KIND_TL2 || compiled->tile_rows != 16u || act->act_kind != LUT_ACT_TL2) {
            lut_dot_tl_tile_ref(W0, compiled, r0, nrows, act, out, out_stride);
            return;
        }
        int64_t r = r0;
        int64_t r_end = r0 + nrows;
        const size_t tile_stride = 16u * lut_bp4_row_bytes(LUT_KIND_TL2, compiled->cols);
        if ((r & 15) != 0) {
            int64_t next16 = (r + 15) & ~(int64_t)15;
            if (next16 > r_end) next16 = r_end;
            lut_dot_rows_tail_ref(W0, r, next16, act, out, out_stride);
            r = next16;
        }
        if (act->prec == LUT_PREC_INT16) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_tl2_tile16_int16_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                          W0->cols, act, out, out_stride, r);
        } else {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_tl2_tile16_fp32_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                         W0->cols, act, out, out_stride, r);
        }
        if (r < r_end) {
            lut_dot_rows_tail_ref(W0, r, r_end, act, out, out_stride);
        }
        return;
    }

    if (!compiled || !compiled->data || compiled->tile_rows != 16u ||
        compiled->cols != W0->cols || compiled->src_type != (uint32_t)W0->type) {
        lut_dot_rows_x86(W0, r0, nrows, act, out, out_stride);
        return;
    }

    int64_t r = r0;
    int64_t r_end = r0 + nrows;
    const size_t tile_stride = 16u * lut_bp4_row_bytes((int)compiled->kind, compiled->cols);

    /* Unaligned leading rows before a 16-row tile boundary run on W0. */
    if ((r & 15) != 0) {
        int64_t next16 = (r + 15) & ~(int64_t)15;
        if (next16 > r_end) next16 = r_end;
        lut_dot_rows_tail_ref(W0, r, next16, act, out, out_stride);
        r = next16;
    }

    /* Full 16-row aligned tiles stream directly from the pre-transposed .vklut payload. */
    const int ngrp = W0->cols / 256;
    const uint8_t *nz_base = ((compiled->flags & LUT_F_ZERO_BITMAP) && compiled->nz_tile_map)
                           ? compiled->nz_tile_map : NULL;
    if (act->prec == LUT_PREC_INT16) {
        if (compiled->kind == LUT_KIND_BP4_Q2A && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_asym16_int16_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                          W0->cols, act, out, out_stride, r, 2,
                                          nz_base ? (nz_base + (size_t)(r >> 4) * (size_t)ngrp) : NULL);
        } else if (compiled->kind == LUT_KIND_BP4_Q3 && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_asym16_int16_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                          W0->cols, act, out, out_stride, r, 3,
                                          nz_base ? (nz_base + (size_t)(r >> 4) * (size_t)ngrp) : NULL);
        } else if (compiled->kind == LUT_KIND_BP4_Q4 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_q4_16_int16_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                         W0->cols, act, out, out_stride, r);
        }
    } else if (act->prec == LUT_PREC_FP32) {
        if (compiled->kind == LUT_KIND_BP4_Q2A && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_asym16_fp32_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                         W0->cols, act, out, out_stride, r, 2,
                                         nz_base ? (nz_base + (size_t)(r >> 4) * (size_t)ngrp) : NULL);
        } else if (compiled->kind == LUT_KIND_BP4_Q3 && (W0->cols % 256) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_asym16_fp32_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                         W0->cols, act, out, out_stride, r, 3,
                                         nz_base ? (nz_base + (size_t)(r >> 4) * (size_t)ngrp) : NULL);
        } else if (compiled->kind == LUT_KIND_BP4_Q4 && (W0->cols % QBLOCK) == 0) {
            for (; r + 16 <= r_end && r + 16 <= compiled->rows_tiled; r += 16)
                lut_bp4_q4_16_fp32_avx2(compiled->data + (size_t)(r >> 4) * tile_stride,
                                        W0->cols, act, out, out_stride, r);
        }
    }

    if (r < r_end) {
        lut_dot_rows_x86(W0, r, (int)(r_end - r), act, out, out_stride);
    }
}

#else
typedef int lut_x86_iso_c_t;
#endif
