/* ARM64 NEON activation-LUT and codebook-LUT kernels (Phase L0, Gap G2 fix). */
#if defined(__aarch64__) || defined(_M_ARM64)

#include "backends/cpu/lut_cpu_internal.h"
#include "operations/public/quant_math.h"
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Small NEON helpers
 * ------------------------------------------------------------------------- */

static inline uint16_t load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float32x4_t rev4_f32(float32x4_t v) {
    float32x4_t r = vrev64q_f32(v);
    return vextq_f32(r, r, 2);
}

static inline int32x4_t rev4_s32(int32x4_t v) {
    int32x4_t r = vrev64q_s32(v);
    return vextq_s32(r, r, 2);
}

/* Matches src/kernels_arm.c:77-86 bit-for-bit on both DOTPROD and baseline NEON. */
static inline int32x4_t dot_block_s8(int8x16_t w0, int8x16_t w1, int8x16_t y0, int8x16_t y1) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, y0), w1, y1);
#else
    int16x8_t p = vmull_s8(vget_low_s8(w0), vget_low_s8(y0));
    p = vmlal_s8(p, vget_high_s8(w0), vget_high_s8(y0));
    int16x8_t r = vmull_s8(vget_low_s8(w1), vget_low_s8(y1));
    r = vmlal_s8(r, vget_high_s8(w1), vget_high_s8(y1));
    return vpadalq_s16(vpaddlq_s16(p), r);
#endif
}

/* Collapse two bit-planes (mask_a, mask_b) from a 32-byte (8 blocks x 4 bytes) slice
   into 16 4-bit LUT indices: lanes 0..7 = mask_a (k=0..7), lanes 8..15 = mask_b (k=0..7). */
static inline uint8x16_t collapse_bit_pair_8b(uint8x16_t v0, uint8x16_t v1,
                                              uint8x16_t mask_a, uint8x16_t mask_b,
                                              uint8x16_t bit_w) {
    uint8x16_t a0 = vandq_u8(vtstq_u8(v0, mask_a), bit_w);
    uint8x16_t a1 = vandq_u8(vtstq_u8(v1, mask_a), bit_w);
    uint8x16_t b0 = vandq_u8(vtstq_u8(v0, mask_b), bit_w);
    uint8x16_t b1 = vandq_u8(vtstq_u8(v1, mask_b), bit_w);
    return vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(b0, b1));
}

/* Collapse one bit-plane (mask) across two rows' 32-byte slices into 16 4-bit LUT indices:
   lanes 0..7 = row 0 (k=0..7), lanes 8..15 = row 1 (k=0..7). */
static inline uint8x16_t collapse_bit_2rows_8b(uint8x16_t r0_v0, uint8x16_t r0_v1,
                                               uint8x16_t r1_v0, uint8x16_t r1_v1,
                                               uint8x16_t mask, uint8x16_t bit_w) {
    uint8x16_t a0 = vandq_u8(vtstq_u8(r0_v0, mask), bit_w);
    uint8x16_t a1 = vandq_u8(vtstq_u8(r0_v1, mask), bit_w);
    uint8x16_t b0 = vandq_u8(vtstq_u8(r1_v0, mask), bit_w);
    uint8x16_t b1 = vandq_u8(vtstq_u8(r1_v1, mask), bit_w);
    return vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(b0, b1));
}

/* Collapse one bit-plane (mask) for a single row's 32-byte slice -> 8 4-bit LUT indices (k=0..7). */
static inline uint8x8_t collapse_bit_1row_8b(uint8x16_t v0, uint8x16_t v1,
                                             uint8x16_t mask, uint8x16_t bit_w) {
    uint8x16_t a0 = vandq_u8(vtstq_u8(v0, mask), bit_w);
    uint8x16_t a1 = vandq_u8(vtstq_u8(v1, mask), bit_w);
    uint8x16_t p  = vpaddq_u8(a0, a1);
    return vpadd_u8(vget_low_u8(p), vget_high_u8(p));
}

/* Transpose 8 x uint8x8_t: z[row][col] -> out[col][row]. */
static inline void transpose_8x8_u8(const uint8x8_t z[8], uint8x8_t out[8]) {
    uint8x8_t t0 = vtrn1_u8(z[0], z[1]);
    uint8x8_t t1 = vtrn2_u8(z[0], z[1]);
    uint8x8_t t2 = vtrn1_u8(z[2], z[3]);
    uint8x8_t t3 = vtrn2_u8(z[2], z[3]);
    uint8x8_t t4 = vtrn1_u8(z[4], z[5]);
    uint8x8_t t5 = vtrn2_u8(z[4], z[5]);
    uint8x8_t t6 = vtrn1_u8(z[6], z[7]);
    uint8x8_t t7 = vtrn2_u8(z[6], z[7]);

    uint32x2_t u0 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2)));
    uint32x2_t u2 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t0), vreinterpret_u16_u8(t2)));
    uint32x2_t u1 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3)));
    uint32x2_t u3 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t1), vreinterpret_u16_u8(t3)));
    uint32x2_t u4 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6)));
    uint32x2_t u6 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t4), vreinterpret_u16_u8(t6)));
    uint32x2_t u5 = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7)));
    uint32x2_t u7 = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(t5), vreinterpret_u16_u8(t7)));

    out[0] = vreinterpret_u8_u32(vtrn1_u32(u0, u4));
    out[4] = vreinterpret_u8_u32(vtrn2_u32(u0, u4));
    out[1] = vreinterpret_u8_u32(vtrn1_u32(u1, u5));
    out[5] = vreinterpret_u8_u32(vtrn2_u32(u1, u5));
    out[2] = vreinterpret_u8_u32(vtrn1_u32(u2, u6));
    out[6] = vreinterpret_u8_u32(vtrn2_u32(u2, u6));
    out[3] = vreinterpret_u8_u32(vtrn1_u32(u3, u7));
    out[7] = vreinterpret_u8_u32(vtrn2_u32(u3, u7));
}

/* Collapse 4 consecutive bit-planes (shift..shift+3) of a 16-byte Q4 block into
   4 x 4-byte groups: u32 lane m holds bytes {p0, p1, p2, p3} for group m (0..3). */
static inline uint32x4_t collapse_q4_nibble(uint8x16_t raw, int shift,
                                            uint8x16_t bit_w, uint8x16_t tr4x4) {
    uint8x16_t b0 = vandq_u8(vtstq_u8(raw, vdupq_n_u8((uint8_t)(1u << (shift + 0)))), bit_w);
    uint8x16_t b1 = vandq_u8(vtstq_u8(raw, vdupq_n_u8((uint8_t)(1u << (shift + 1)))), bit_w);
    uint8x16_t b2 = vandq_u8(vtstq_u8(raw, vdupq_n_u8((uint8_t)(1u << (shift + 2)))), bit_w);
    uint8x16_t b3 = vandq_u8(vtstq_u8(raw, vdupq_n_u8((uint8_t)(1u << (shift + 3)))), bit_w);
    uint8x16_t idx = vpaddq_u8(vpaddq_u8(b0, b1), vpaddq_u8(b2, b3));
    return vreinterpretq_u32_u8(vqtbl1q_u8(idx, tr4x4));
}

/* Recombine 16 lanes (4 rows x 4 bit-planes) of (acc_hi, acc_lo0, acc_lo1) into
   4 per-row weighted int32 sums: sum32[r] = sum_{p=0..3} w_bp[p] * ((S_hi << 8) + S_lo). */
static inline int32x4_t recombine_4x4_planes(int8x16_t acc_hi, uint16x8_t acc_lo0, uint16x8_t acc_lo1,
                                             int32x4_t w_bp) {
    int16x8_t hi_lo = vmovl_s8(vget_low_s8(acc_hi));
    int16x8_t hi_hi = vmovl_s8(vget_high_s8(acc_hi));

    int32x4_t r0 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(hi_lo)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo0))));
    int32x4_t r1 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(hi_lo)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(acc_lo0))));
    int32x4_t r2 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(hi_hi)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo1))));
    int32x4_t r3 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(hi_hi)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(acc_lo1))));

    r0 = vmulq_s32(r0, w_bp);
    r1 = vmulq_s32(r1, w_bp);
    r2 = vmulq_s32(r2, w_bp);
    r3 = vmulq_s32(r3, w_bp);
    return vpaddq_s32(vpaddq_s32(r0, r1), vpaddq_s32(r2, r3));
}

/* -------------------------------------------------------------------------
 * 1. Vectorized NEON mirror-symmetric g = 4 activation-LUT builder
 * ------------------------------------------------------------------------- */

void lut_act_build_arm_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst) {
    if (!x || !dst || cols <= 0 || nt <= 0) return;
    dst->act_kind = act_kind;

    if (act_kind == LUT_ACT_TL2) {
        lut_act_build_ref_ex(x, x_stride, cols, nt, prec, act_kind, dst);
        return;
    }

    const int nb = (cols + QBLOCK - 1) / QBLOCK;
    const int dst_nb = (dst->nb > 0) ? dst->nb : nb;

    if (act_kind == LUT_ACT_TL1) {
        const int32x4_t q_min = vdupq_n_s32(-2047);
        const int32x4_t q_max = vdupq_n_s32(2047);
        const float32x4_t zf  = vdupq_n_f32(0.0f);
        for (int t = 0; t < nt; t++) {
            const float *xt = x + (size_t)t * (size_t)x_stride;
            for (int b = 0; b < nb; b++) {
                float tail_buf[QBLOCK];
                const float *xb;
                int base = b * QBLOCK;
                if (base + QBLOCK <= cols) {
                    xb = xt + base;
                } else {
                    int rem = cols - base;
                    memset(tail_buf, 0, sizeof(tail_buf));
                    if (rem > 0) memcpy(tail_buf, xt + base, (size_t)rem * sizeof(float));
                    xb = tail_buf;
                }
                size_t blk_idx = (size_t)t * (size_t)dst_nb + (size_t)b;
                float S_b = 0.0f;
                float32x4_t L0[16], L1[16], L2[16];
                float32x4_t amax_v = zf;
                for (int p = 0; p < 16; p++) {
                    float a = xb[2 * p + 0];
                    float c = xb[2 * p + 1];
                    S_b += a + c;
                    const float r0[4] = { -a - c, -c, a - c, 0.0f };
                    const float r1[4] = { -a, 0.0f, a, 0.0f };
                    const float r2[4] = { -a + c, c, a + c, 0.0f };
                    L0[p] = vld1q_f32(r0);
                    L1[p] = vld1q_f32(r1);
                    L2[p] = vld1q_f32(r2);
                    amax_v = vmaxq_f32(amax_v, vmaxq_f32(vabsq_f32(L0[p]), vabsq_f32(L2[p])));
                }
                dst->bsum[blk_idx] = S_b;
                if (prec == LUT_PREC_FP32) {
                    dst->scale[blk_idx] = 1.0f;
                    float *f32_b = dst->f32 + blk_idx * 256u;
                    for (int p = 0; p < 16; p++) {
                        float *fp = f32_b + (size_t)p * 16u;
                        vst1q_f32(fp + 0u,  L0[p]);
                        vst1q_f32(fp + 4u,  L1[p]);
                        vst1q_f32(fp + 8u,  L2[p]);
                        vst1q_f32(fp + 12u, zf);
                    }
                } else {
                    float amax = vmaxvq_f32(amax_v);
                    float sb   = amax / 2047.0f;
                    float inv  = (amax > 0.0f) ? (2047.0f / amax) : 0.0f;
                    dst->scale[blk_idx] = sb;
                    uint8_t *lo_b = dst->lo + blk_idx * 256u;
                    int8_t  *hi_b = dst->hi + blk_idx * 256u;
                    const int32x4_t zi = vdupq_n_s32(0);
                    for (int p = 0; p < 16; p++) {
                        int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(L0[p], inv)), q_max), q_min);
                        int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(L1[p], inv)), q_max), q_min);
                        int32x4_t q2 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(L2[p], inv)), q_max), q_min);
                        int16x8_t h01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                        int16x8_t h23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(zi));
                        uint8x16_t lo_v = vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(h01)),
                                                      vmovn_u16(vreinterpretq_u16_s16(h23)));
                        int8x16_t  hi_v = vcombine_s8(vshrn_n_s16(h01, 8),
                                                      vshrn_n_s16(h23, 8));
                        vst1q_u8(lo_b + (size_t)p * 16u, lo_v);
                        vst1q_s8(hi_b + (size_t)p * 16u, hi_v);
                    }
                }
            }
        }
        return;
    }

    const int32x4_t q_min = vdupq_n_s32(-4095);
    const int32x4_t q_max = vdupq_n_s32(4095);

    for (int t = 0; t < nt; t++) {
        const float *xt = x + (size_t)t * (size_t)x_stride;
        for (int b = 0; b < nb; b++) {
            float tail_buf[QBLOCK];
            const float *xb;
            int base = b * QBLOCK;
            if (base + QBLOCK <= cols) {
                xb = xt + base;
            } else {
                int rem = cols - base;
                memset(tail_buf, 0, sizeof(tail_buf));
                if (rem > 0) memcpy(tail_buf, xt + base, (size_t)rem * sizeof(float));
                xb = tail_buf;
            }

            float32x4_t bsum_v = vdupq_n_f32(0.0f);
            size_t blk_idx = (size_t)t * (size_t)dst_nb + (size_t)b;

            if (prec == LUT_PREC_FP32) {
                float *f32_b = dst->f32 + blk_idx * 128;
                for (int m = 0; m < 8; m++) {
                    float32x4_t a = vld1q_f32(xb + 4 * m);
                    bsum_v = vaddq_f32(bsum_v, a);

                    float a0 = vgetq_lane_f32(a, 0);
                    float a1 = vgetq_lane_f32(a, 1);
                    float a2 = vgetq_lane_f32(a, 2);
                    float a3 = vgetq_lane_f32(a, 3);

                    const float s01_arr[4] = { -a0 - a1, a0 - a1, -a0 + a1, a0 + a1 };
                    float32x4_t s01 = vld1q_f32(s01_arr);
                    float32x4_t v0  = vaddq_f32(s01, vdupq_n_f32(-a2 - a3));
                    float32x4_t v1  = vaddq_f32(s01, vdupq_n_f32( a2 - a3));
                    float32x4_t v2  = vnegq_f32(rev4_f32(v1));
                    float32x4_t v3  = vnegq_f32(rev4_f32(v0));

                    float *fm = f32_b + (size_t)m * 16;
                    vst1q_f32(fm + 0,  v0);
                    vst1q_f32(fm + 4,  v1);
                    vst1q_f32(fm + 8,  v2);
                    vst1q_f32(fm + 12, v3);
                }
                dst->scale[blk_idx] = 1.0f;
                dst->bsum[blk_idx]  = vaddvq_f32(bsum_v);
            } else {
                float32x4_t L0[8], L1[8];
                float32x4_t amax_v = vdupq_n_f32(0.0f);

                for (int m = 0; m < 8; m++) {
                    float32x4_t a = vld1q_f32(xb + 4 * m);
                    bsum_v = vaddq_f32(bsum_v, a);

                    float a0 = vgetq_lane_f32(a, 0);
                    float a1 = vgetq_lane_f32(a, 1);
                    float a2 = vgetq_lane_f32(a, 2);
                    float a3 = vgetq_lane_f32(a, 3);

                    const float s01_arr[4] = { -a0 - a1, a0 - a1, -a0 + a1, a0 + a1 };
                    float32x4_t s01 = vld1q_f32(s01_arr);
                    float32x4_t v0  = vaddq_f32(s01, vdupq_n_f32(-a2 - a3));
                    float32x4_t v1  = vaddq_f32(s01, vdupq_n_f32( a2 - a3));
                    L0[m] = v0;
                    L1[m] = v1;

                    /* Mirror symmetry L[m][15-k] == -L[m][k] guarantees max|L[0..15]| == max|L[0..7]|. */
                    amax_v = vmaxq_f32(amax_v, vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)));
                }

                float amax = vmaxvq_f32(amax_v);
                float sb   = amax / 4095.0f;
                float inv  = (amax > 0.0f) ? (4095.0f / amax) : 0.0f;
                dst->scale[blk_idx] = sb;
                dst->bsum[blk_idx]  = vaddvq_f32(bsum_v);

                uint8_t *lo_b = dst->lo + blk_idx * 128;
                int8_t  *hi_b = dst->hi + blk_idx * 128;
                for (int m = 0; m < 8; m++) {
                    int32x4_t q0 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(L0[m], inv)), q_max), q_min);
                    int32x4_t q1 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(L1[m], inv)), q_max), q_min);
                    int32x4_t q2 = vnegq_s32(rev4_s32(q1));
                    int32x4_t q3 = vnegq_s32(rev4_s32(q0));

                    int16x8_t h01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                    int16x8_t h23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));

                    uint8x16_t lo_v = vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(h01)),
                                                  vmovn_u16(vreinterpretq_u16_s16(h23)));
                    int8x16_t  hi_v = vcombine_s8(vshrn_n_s16(h01, 8),
                                                  vshrn_n_s16(h23, 8));

                    vst1q_u8(lo_b + (size_t)m * 16, lo_v);
                    vst1q_s8(hi_b + (size_t)m * 16, hi_v);
                }
            }
        }
    }
}

void lut_act_build_arm(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst) {
    lut_act_build_arm_ex(x, x_stride, cols, nt, prec, LUT_ACT_BP4, dst);
}

/* -------------------------------------------------------------------------
 * 2. Gap G2 Fix: NEON vqtbl1q_s8 Codebook-LUT + SDOT for WT_IQ4NL & WT_KF4
 * ------------------------------------------------------------------------- */

static void lut_codebook_arm(const QMat *W0, int64_t r0, int nrows,
                             const int8_t *xq, const float *xd, int x_cols,
                             int nt, float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    const size_t rb = W0->row_bytes;
    const int8x16_t tbl = vld1q_s8(W0->type == WT_IQ4NL ? IQ4NL_VALUES : KF4_VALUES);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int64_t r_end = r0 + nrows;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tc = (nt - t0 < 4) ? (nt - t0) : 4;
        int64_t r = r0;

        /* 4-row tile loop: share activation loads (a, c) and block scales xd across 4 rows. */
        for (; r + 4 <= r_end; r += 4) {
            const uint16_t *sc[4];
            const uint8_t  *q[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *row = W0->data + (size_t)(r + i) * rb;
                sc[i] = (const uint16_t *)row;
                q[i]  = row + (size_t)nb * 2;
            }

            if (tc == 1) {
                const int8_t *xt = xq + (size_t)t0 * (size_t)x_cols;
                const float  *dt = xd + (size_t)t0 * XD_ROW(nb);
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f);
                float32x4_t acc3 = vdupq_n_f32(0.0f);

                for (int b = 0; b < nb; b++) {
                    const int8_t *x = xt + (size_t)b * QBLOCK;
                    int8x16_t a = vld1q_s8(x);
                    int8x16_t c = vld1q_s8(x + 16);
                    float xs = dt[b];

                    uint8x16_t raw0 = vld1q_u8(q[0] + (size_t)b * 16);
                    int8x16_t  w00  = vqtbl1q_s8(tbl, vandq_u8(raw0, m4));
                    int8x16_t  w01  = vqtbl1q_s8(tbl, vshrq_n_u8(raw0, 4));
                    acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(dot_block_s8(w00, w01, a, c)),
                                       f16_to_f32(sc[0][b]) * xs);

                    uint8x16_t raw1 = vld1q_u8(q[1] + (size_t)b * 16);
                    int8x16_t  w10  = vqtbl1q_s8(tbl, vandq_u8(raw1, m4));
                    int8x16_t  w11  = vqtbl1q_s8(tbl, vshrq_n_u8(raw1, 4));
                    acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(dot_block_s8(w10, w11, a, c)),
                                       f16_to_f32(sc[1][b]) * xs);

                    uint8x16_t raw2 = vld1q_u8(q[2] + (size_t)b * 16);
                    int8x16_t  w20  = vqtbl1q_s8(tbl, vandq_u8(raw2, m4));
                    int8x16_t  w21  = vqtbl1q_s8(tbl, vshrq_n_u8(raw2, 4));
                    acc2 = vfmaq_n_f32(acc2, vcvtq_f32_s32(dot_block_s8(w20, w21, a, c)),
                                       f16_to_f32(sc[2][b]) * xs);

                    uint8x16_t raw3 = vld1q_u8(q[3] + (size_t)b * 16);
                    int8x16_t  w30  = vqtbl1q_s8(tbl, vandq_u8(raw3, m4));
                    int8x16_t  w31  = vqtbl1q_s8(tbl, vshrq_n_u8(raw3, 4));
                    acc3 = vfmaq_n_f32(acc3, vcvtq_f32_s32(dot_block_s8(w30, w31, a, c)),
                                       f16_to_f32(sc[3][b]) * xs);
                }

                float *ot = out + (size_t)t0 * (size_t)out_stride + (size_t)r;
                ot[0] = vaddvq_f32(acc0);
                ot[1] = vaddvq_f32(acc1);
                ot[2] = vaddvq_f32(acc2);
                ot[3] = vaddvq_f32(acc3);
            } else {
                float32x4_t acc[4][4];
                for (int i = 0; i < 4; i++) {
                    for (int t = 0; t < tc; t++) acc[i][t] = vdupq_n_f32(0.0f);
                }

                for (int b = 0; b < nb; b++) {
                    int8x16_t a[4], c[4];
                    float xs[4];
                    for (int t = 0; t < tc; t++) {
                        const int8_t *x = xq + (size_t)(t0 + t) * (size_t)x_cols + (size_t)b * QBLOCK;
                        a[t]  = vld1q_s8(x);
                        c[t]  = vld1q_s8(x + 16);
                        xs[t] = xd[(size_t)(t0 + t) * XD_ROW(nb) + (size_t)b];
                    }

                    for (int i = 0; i < 4; i++) {
                        uint8x16_t raw = vld1q_u8(q[i] + (size_t)b * 16);
                        int8x16_t  w0  = vqtbl1q_s8(tbl, vandq_u8(raw, m4));
                        int8x16_t  w1  = vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4));
                        float dw = f16_to_f32(sc[i][b]);
                        for (int t = 0; t < tc; t++) {
                            int32x4_t p = dot_block_s8(w0, w1, a[t], c[t]);
                            acc[i][t] = vfmaq_n_f32(acc[i][t], vcvtq_f32_s32(p), dw * xs[t]);
                        }
                    }
                }

                for (int t = 0; t < tc; t++) {
                    float *ot = out + (size_t)(t0 + t) * (size_t)out_stride + (size_t)r;
                    for (int i = 0; i < 4; i++) ot[i] = vaddvq_f32(acc[i][t]);
                }
            }
        }

        /* 1-row tail loop. */
        for (; r < r_end; r++) {
            const uint8_t  *row = W0->data + (size_t)r * rb;
            const uint16_t *sc  = (const uint16_t *)row;
            const uint8_t  *q   = row + (size_t)nb * 2;

            float32x4_t acc[4];
            for (int t = 0; t < tc; t++) acc[t] = vdupq_n_f32(0.0f);

            for (int b = 0; b < nb; b++) {
                uint8x16_t raw = vld1q_u8(q + (size_t)b * 16);
                int8x16_t  w0  = vqtbl1q_s8(tbl, vandq_u8(raw, m4));
                int8x16_t  w1  = vqtbl1q_s8(tbl, vshrq_n_u8(raw, 4));
                float dw = f16_to_f32(sc[b]);

                for (int t = 0; t < tc; t++) {
                    const int8_t *x = xq + (size_t)(t0 + t) * (size_t)x_cols + (size_t)b * QBLOCK;
                    int32x4_t p = dot_block_s8(w0, w1, vld1q_s8(x), vld1q_s8(x + 16));
                    float xs = xd[(size_t)(t0 + t) * XD_ROW(nb) + (size_t)b];
                    acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), dw * xs);
                }
            }

            for (int t = 0; t < tc; t++) {
                out[(size_t)(t0 + t) * (size_t)out_stride + (size_t)r] = vaddvq_f32(acc[t]);
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 3. Gap G2 Fix: NEON vqtbl1q_u8 / vqtbl1q_s8 Activation-LUT Kernels
 *    for WT_Q2A, WT_Q3, and WT_Q4
 * ------------------------------------------------------------------------- */

static void lut_asym_q2a_arm(const QMat *W0, int64_t r0, int nrows,
                             const LutActTable *act, float *out, int out_stride) {
    static const uint8_t k_bit_w[16] = { 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8 };
    const uint8x16_t bit_w = vld1q_u8(k_bit_w);
    const int nb     = W0->cols / QBLOCK;
    const int act_nb = act->nb;
    const int nt     = act->nt;
    const int prec   = act->prec;
    const size_t rb  = W0->row_bytes;
    const int64_t r_end = r0 + nrows;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tc = (nt - t0 < 4) ? (nt - t0) : 4;
        int64_t r = r0;

        /* 4-row tile loop. */
        for (; r + 4 <= r_end; r += 4) {
            float dsc[4], dmn[4];
            const uint8_t *sc8[4], *mn8[4], *q[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *row = W0->data + (size_t)(r + i) * rb;
                dsc[i] = f16_to_f32(load_u16(row));
                dmn[i] = f16_to_f32(load_u16(row + 2));
                sc8[i] = row + 4;
                mn8[i] = row + 4 + nb;
                q[i]   = row + 4 + 2 * nb;
            }

            float32x4_t acc[4];
            for (int t = 0; t < tc; t++) acc[t] = vdupq_n_f32(0.0f);

            for (int b0 = 0; b0 + 8 <= nb; b0 += 8) {
                /* idx_buf[k][m] holds 8 4-bit LUT indices: [r0p0,r0p1,r1p0,r1p1,r2p0,r2p1,r3p0,r3p1]. */
                alignas(16) uint8_t idx_buf[8][8][8];

                for (int h = 0; h < 2; h++) {
                    uint8x16_t gv0[4], gv1[4];
                    for (int i = 0; i < 4; i++) {
                        const uint8_t *gh = q[i] + (size_t)(b0 >> 3) * 64 + (size_t)h * 32;
                        gv0[i] = vld1q_u8(gh);
                        gv1[i] = vld1q_u8(gh + 16);
                    }
                    for (int ii = 0; ii < 4; ii++) {
                        uint8x16_t mask_p0 = vdupq_n_u8((uint8_t)(1u << (2 * ii)));
                        uint8x16_t mask_p1 = vdupq_n_u8((uint8_t)(1u << (2 * ii + 1)));
                        uint8x8_t z[8], idx_k[8];
                        for (int i = 0; i < 4; i++) {
                            uint8x16_t rp = collapse_bit_pair_8b(gv0[i], gv1[i], mask_p0, mask_p1, bit_w);
                            z[2 * i + 0] = vget_low_u8(rp);
                            z[2 * i + 1] = vget_high_u8(rp);
                        }
                        transpose_8x8_u8(z, idx_k);
                        int m = 4 * h + ii;
                        for (int k = 0; k < 8; k++) vst1_u8(idx_buf[k][m], idx_k[k]);
                    }
                }

                for (int k = 0; k < 8; k++) {
                    int b = b0 + k;
                    const float d_arr[4] = {
                        dsc[0] * (float)sc8[0][b],
                        dsc[1] * (float)sc8[1][b],
                        dsc[2] * (float)sc8[2][b],
                        dsc[3] * (float)sc8[3][b]
                    };
                    const float m_arr[4] = {
                        dmn[0] * (float)mn8[0][b],
                        dmn[1] * (float)mn8[1][b],
                        dmn[2] * (float)mn8[2][b],
                        dmn[3] * (float)mn8[3][b]
                    };
                    float32x4_t dv   = vld1q_f32(d_arr);
                    float32x4_t mv   = vld1q_f32(m_arr);
                    float32x4_t bias = vsubq_f32(vmulq_n_f32(dv, 1.5f), mv);

                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        float Sb = act->bsum[blk_idx];

                        if (prec == LUT_PREC_INT16) {
                            const uint8_t *lo_b = act->lo + blk_idx * 128;
                            const int8_t  *hi_b = act->hi + blk_idx * 128;
                            int8x8_t   acc_hi = vdup_n_s8(0);
                            uint16x8_t acc_lo = vdupq_n_u16(0);

                            for (int m = 0; m < 8; m++) {
                                uint8x8_t  idx = vld1_u8(idx_buf[k][m]);
                                uint8x16_t tlo = vld1q_u8(lo_b + (size_t)m * 16);
                                int8x16_t  thi = vld1q_s8(hi_b + (size_t)m * 16);
                                acc_hi = vadd_s8(acc_hi, vqtbl1_s8(thi, idx));
                                acc_lo = vaddw_u8(acc_lo, vqtbl1_u8(tlo, idx));
                            }

                            int16x8_t hi16  = vmovl_s8(acc_hi);
                            int32x4_t s32_0 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(hi16)), 8),
                                                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo))));
                            int32x4_t s32_1 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(hi16)), 8),
                                                        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(acc_lo))));
                            int32x4_t p0_v  = vuzp1q_s32(s32_0, s32_1);
                            int32x4_t p1_v  = vuzp2q_s32(s32_0, s32_1);
                            int32x4_t sum32 = vaddq_s32(p0_v, vshlq_n_s32(p1_v, 1));

                            float sb = act->scale[blk_idx];
                            float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * sb), vcvtq_f32_s32(sum32));
                            acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                        } else {
                            const float *f32_b = act->f32 + blk_idx * 128;
                            float p0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            float p1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            for (int m = 0; m < 8; m++) {
                                const float   *fm = f32_b + (size_t)m * 16;
                                const uint8_t *im = idx_buf[k][m];
                                for (int i = 0; i < 4; i++) {
                                    p0[i] += fm[im[2 * i + 0]];
                                    p1[i] += fm[im[2 * i + 1]];
                                }
                            }
                            float32x4_t sum_f = vfmaq_n_f32(vld1q_f32(p0), vld1q_f32(p1), 2.0f);
                            float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f), sum_f);
                            acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                        }
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                vst1q_f32(out + (size_t)(t0 + t) * (size_t)out_stride + (size_t)r, acc[t]);
            }
        }

        /* 1-row tail loop. */
        for (; r < r_end; r++) {
            const uint8_t *row = W0->data + (size_t)r * rb;
            float dsc = f16_to_f32(load_u16(row));
            float dmn = f16_to_f32(load_u16(row + 2));
            const uint8_t *sc8 = row + 4;
            const uint8_t *mn8 = row + 4 + nb;
            const uint8_t *q   = row + 4 + 2 * nb;

            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (int b0 = 0; b0 + 8 <= nb; b0 += 8) {
                alignas(16) uint8_t p0_buf[8][8];
                alignas(16) uint8_t p1_buf[8][8];

                for (int h = 0; h < 2; h++) {
                    const uint8_t *gh = q + (size_t)(b0 >> 3) * 64 + (size_t)h * 32;
                    uint8x16_t gv0 = vld1q_u8(gh);
                    uint8x16_t gv1 = vld1q_u8(gh + 16);
                    for (int ii = 0; ii < 4; ii++) {
                        uint8x16_t mask_p0 = vdupq_n_u8((uint8_t)(1u << (2 * ii)));
                        uint8x16_t mask_p1 = vdupq_n_u8((uint8_t)(1u << (2 * ii + 1)));
                        uint8x16_t rp = collapse_bit_pair_8b(gv0, gv1, mask_p0, mask_p1, bit_w);
                        int m = 4 * h + ii;
                        vst1_u8(p0_buf[m], vget_low_u8(rp));
                        vst1_u8(p1_buf[m], vget_high_u8(rp));
                    }
                }

                for (int k = 0; k < 8; k++) {
                    int b = b0 + k;
                    float db   = dsc * (float)sc8[b];
                    float mb   = dmn * (float)mn8[b];
                    float bias = 1.5f * db - mb;

                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        float Sb = act->bsum[blk_idx];
                        if (prec == LUT_PREC_INT16) {
                            const uint8_t *lo_b = act->lo + blk_idx * 128;
                            const int8_t  *hi_b = act->hi + blk_idx * 128;
                            int8_t   sh0 = 0, sh1 = 0;
                            uint16_t sl0 = 0, sl1 = 0;
                            for (int m = 0; m < 8; m++) {
                                uint8_t k0 = p0_buf[m][k];
                                uint8_t k1 = p1_buf[m][k];
                                sh0 = (int8_t)(sh0 + hi_b[(size_t)m * 16 + k0]);
                                sl0 = (uint16_t)(sl0 + lo_b[(size_t)m * 16 + k0]);
                                sh1 = (int8_t)(sh1 + hi_b[(size_t)m * 16 + k1]);
                                sl1 = (uint16_t)(sl1 + lo_b[(size_t)m * 16 + k1]);
                            }
                            int32_t s0 = (int32_t)sh0 * 256 + (int32_t)sl0;
                            int32_t s1 = (int32_t)sh1 * 256 + (int32_t)sl1;
                            int32_t sum32 = s0 + 2 * s1;
                            float sb = act->scale[blk_idx];
                            acc[t] += fmaf(bias, Sb, (0.5f * sb * db) * (float)sum32);
                        } else {
                            const float *f32_b = act->f32 + blk_idx * 128;
                            float s0 = 0.0f, s1 = 0.0f;
                            for (int m = 0; m < 8; m++) {
                                const float *fm = f32_b + (size_t)m * 16;
                                s0 += fm[p0_buf[m][k]];
                                s1 += fm[p1_buf[m][k]];
                            }
                            acc[t] += fmaf(bias, Sb, (0.5f * db) * (s0 + 2.0f * s1));
                        }
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                out[(size_t)(t0 + t) * (size_t)out_stride + (size_t)r] = acc[t];
            }
        }
    }
}

static void lut_asym_q3_arm(const QMat *W0, int64_t r0, int nrows,
                            const LutActTable *act, float *out, int out_stride) {
    static const uint8_t k_bit_w[16] = { 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8 };
    static const int32_t k_wbp[4]    = { 1, 2, 4, 0 };
    const uint8x16_t bit_w = vld1q_u8(k_bit_w);
    const int32x4_t  w_bp  = vld1q_s32(k_wbp);
    const uint8x8_t  z0    = vdup_n_u8(0);
    const int nb     = W0->cols / QBLOCK;
    const int act_nb = act->nb;
    const int nt     = act->nt;
    const int prec   = act->prec;
    const size_t rb  = W0->row_bytes;
    const int64_t r_end = r0 + nrows;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tc = (nt - t0 < 4) ? (nt - t0) : 4;
        int64_t r = r0;

        /* 4-row tile loop. */
        for (; r + 4 <= r_end; r += 4) {
            float dsc[4], dmn[4];
            const uint8_t *sc8[4], *mn8[4], *q[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *row = W0->data + (size_t)(r + i) * rb;
                dsc[i] = f16_to_f32(load_u16(row));
                dmn[i] = f16_to_f32(load_u16(row + 2));
                sc8[i] = row + 4;
                mn8[i] = row + 4 + nb;
                q[i]   = row + 4 + 2 * nb;
            }

            float32x4_t acc[4];
            for (int t = 0; t < tc; t++) acc[t] = vdupq_n_f32(0.0f);

            for (int b0 = 0; b0 + 8 <= nb; b0 += 8) {
                /* idx_buf[k][m] holds 16 bytes: 4 rows x {p0, p1, p2, 0}. */
                alignas(16) uint8_t idx_buf[8][8][16];
                uint8x16_t hv0[4], hv1[4];
                for (int i = 0; i < 4; i++) {
                    const uint8_t *hp = q[i] + (size_t)(b0 >> 3) * 96 + 64;
                    hv0[i] = vld1q_u8(hp);
                    hv1[i] = vld1q_u8(hp + 16);
                }

                for (int h = 0; h < 2; h++) {
                    uint8x16_t gv0[4], gv1[4];
                    for (int i = 0; i < 4; i++) {
                        const uint8_t *gh = q[i] + (size_t)(b0 >> 3) * 96 + (size_t)h * 32;
                        gv0[i] = vld1q_u8(gh);
                        gv1[i] = vld1q_u8(gh + 16);
                    }
                    for (int ii = 0; ii < 4; ii++) {
                        uint8x16_t mask_p0 = vdupq_n_u8((uint8_t)(1u << (2 * ii)));
                        uint8x16_t mask_p1 = vdupq_n_u8((uint8_t)(1u << (2 * ii + 1)));
                        uint8x16_t mask_p2 = vdupq_n_u8((uint8_t)(1u << (2 * ii + h)));

                        uint8x16_t p2_01 = collapse_bit_2rows_8b(hv0[0], hv1[0], hv0[1], hv1[1], mask_p2, bit_w);
                        uint8x16_t p2_23 = collapse_bit_2rows_8b(hv0[2], hv1[2], hv0[3], hv1[3], mask_p2, bit_w);
                        uint8x8_t p2[4]  = {
                            vget_low_u8(p2_01), vget_high_u8(p2_01),
                            vget_low_u8(p2_23), vget_high_u8(p2_23)
                        };

                        uint32x2_t c0[4], c1[4], c2[4], c3[4];
                        for (int i = 0; i < 4; i++) {
                            uint8x16_t rp = collapse_bit_pair_8b(gv0[i], gv1[i], mask_p0, mask_p1, bit_w);
                            uint8x8_t a0  = vtrn1_u8(vget_low_u8(rp), vget_high_u8(rp));
                            uint8x8_t a1  = vtrn2_u8(vget_low_u8(rp), vget_high_u8(rp));
                            uint8x8_t b0v = vtrn1_u8(p2[i], z0);
                            uint8x8_t b1v = vtrn2_u8(p2[i], z0);
                            c0[i] = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(b0v)));
                            c2[i] = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(b0v)));
                            c1[i] = vreinterpret_u32_u16(vtrn1_u16(vreinterpret_u16_u8(a1), vreinterpret_u16_u8(b1v)));
                            c3[i] = vreinterpret_u32_u16(vtrn2_u16(vreinterpret_u16_u8(a1), vreinterpret_u16_u8(b1v)));
                        }

                        int m = 4 * h + ii;
                        vst1q_u8(idx_buf[0][m], vreinterpretq_u8_u32(vcombine_u32(vtrn1_u32(c0[0], c0[1]), vtrn1_u32(c0[2], c0[3]))));
                        vst1q_u8(idx_buf[4][m], vreinterpretq_u8_u32(vcombine_u32(vtrn2_u32(c0[0], c0[1]), vtrn2_u32(c0[2], c0[3]))));
                        vst1q_u8(idx_buf[1][m], vreinterpretq_u8_u32(vcombine_u32(vtrn1_u32(c1[0], c1[1]), vtrn1_u32(c1[2], c1[3]))));
                        vst1q_u8(idx_buf[5][m], vreinterpretq_u8_u32(vcombine_u32(vtrn2_u32(c1[0], c1[1]), vtrn2_u32(c1[2], c1[3]))));
                        vst1q_u8(idx_buf[2][m], vreinterpretq_u8_u32(vcombine_u32(vtrn1_u32(c2[0], c2[1]), vtrn1_u32(c2[2], c2[3]))));
                        vst1q_u8(idx_buf[6][m], vreinterpretq_u8_u32(vcombine_u32(vtrn2_u32(c2[0], c2[1]), vtrn2_u32(c2[2], c2[3]))));
                        vst1q_u8(idx_buf[3][m], vreinterpretq_u8_u32(vcombine_u32(vtrn1_u32(c3[0], c3[1]), vtrn1_u32(c3[2], c3[3]))));
                        vst1q_u8(idx_buf[7][m], vreinterpretq_u8_u32(vcombine_u32(vtrn2_u32(c3[0], c3[1]), vtrn2_u32(c3[2], c3[3]))));
                    }
                }

                for (int k = 0; k < 8; k++) {
                    int b = b0 + k;
                    const float d_arr[4] = {
                        dsc[0] * (float)sc8[0][b],
                        dsc[1] * (float)sc8[1][b],
                        dsc[2] * (float)sc8[2][b],
                        dsc[3] * (float)sc8[3][b]
                    };
                    const float m_arr[4] = {
                        dmn[0] * (float)mn8[0][b],
                        dmn[1] * (float)mn8[1][b],
                        dmn[2] * (float)mn8[2][b],
                        dmn[3] * (float)mn8[3][b]
                    };
                    float32x4_t dv   = vld1q_f32(d_arr);
                    float32x4_t mv   = vld1q_f32(m_arr);
                    float32x4_t bias = vsubq_f32(vmulq_n_f32(dv, 3.5f), mv);

                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        float Sb = act->bsum[blk_idx];

                        if (prec == LUT_PREC_INT16) {
                            const uint8_t *lo_b = act->lo + blk_idx * 128;
                            const int8_t  *hi_b = act->hi + blk_idx * 128;
                            int8x16_t  acc_hi  = vdupq_n_s8(0);
                            uint16x8_t acc_lo0 = vdupq_n_u16(0);
                            uint16x8_t acc_lo1 = vdupq_n_u16(0);

                            for (int m = 0; m < 8; m++) {
                                uint8x16_t idx = vld1q_u8(idx_buf[k][m]);
                                uint8x16_t tlo = vld1q_u8(lo_b + (size_t)m * 16);
                                int8x16_t  thi = vld1q_s8(hi_b + (size_t)m * 16);
                                uint8x16_t lv  = vqtbl1q_u8(tlo, idx);
                                acc_hi  = vaddq_s8(acc_hi, vqtbl1q_s8(thi, idx));
                                acc_lo0 = vaddw_u8(acc_lo0, vget_low_u8(lv));
                                acc_lo1 = vaddw_high_u8(acc_lo1, lv);
                            }

                            int32x4_t sum32 = recombine_4x4_planes(acc_hi, acc_lo0, acc_lo1, w_bp);
                            float sb = act->scale[blk_idx];
                            float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * sb), vcvtq_f32_s32(sum32));
                            acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                        } else {
                            const float *f32_b = act->f32 + blk_idx * 128;
                            float p0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            float p1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            float p2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            for (int m = 0; m < 8; m++) {
                                const float   *fm = f32_b + (size_t)m * 16;
                                const uint8_t *im = idx_buf[k][m];
                                for (int i = 0; i < 4; i++) {
                                    p0[i] += fm[im[4 * i + 0]];
                                    p1[i] += fm[im[4 * i + 1]];
                                    p2[i] += fm[im[4 * i + 2]];
                                }
                            }
                            float32x4_t sum_f = vfmaq_n_f32(vfmaq_n_f32(vld1q_f32(p0), vld1q_f32(p1), 2.0f),
                                                            vld1q_f32(p2), 4.0f);
                            float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f), sum_f);
                            acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                        }
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                vst1q_f32(out + (size_t)(t0 + t) * (size_t)out_stride + (size_t)r, acc[t]);
            }
        }

        /* 1-row tail loop. */
        for (; r < r_end; r++) {
            const uint8_t *row = W0->data + (size_t)r * rb;
            float dsc = f16_to_f32(load_u16(row));
            float dmn = f16_to_f32(load_u16(row + 2));
            const uint8_t *sc8 = row + 4;
            const uint8_t *mn8 = row + 4 + nb;
            const uint8_t *q   = row + 4 + 2 * nb;

            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (int b0 = 0; b0 + 8 <= nb; b0 += 8) {
                alignas(16) uint8_t p0_buf[8][8];
                alignas(16) uint8_t p1_buf[8][8];
                alignas(16) uint8_t p2_buf[8][8];

                const uint8_t *hp = q + (size_t)(b0 >> 3) * 96 + 64;
                uint8x16_t hv0 = vld1q_u8(hp);
                uint8x16_t hv1 = vld1q_u8(hp + 16);

                for (int h = 0; h < 2; h++) {
                    const uint8_t *gh = q + (size_t)(b0 >> 3) * 96 + (size_t)h * 32;
                    uint8x16_t gv0 = vld1q_u8(gh);
                    uint8x16_t gv1 = vld1q_u8(gh + 16);
                    for (int ii = 0; ii < 4; ii++) {
                        uint8x16_t mask_p0 = vdupq_n_u8((uint8_t)(1u << (2 * ii)));
                        uint8x16_t mask_p1 = vdupq_n_u8((uint8_t)(1u << (2 * ii + 1)));
                        uint8x16_t mask_p2 = vdupq_n_u8((uint8_t)(1u << (2 * ii + h)));
                        uint8x16_t rp = collapse_bit_pair_8b(gv0, gv1, mask_p0, mask_p1, bit_w);
                        uint8x8_t  r2 = collapse_bit_1row_8b(hv0, hv1, mask_p2, bit_w);
                        int m = 4 * h + ii;
                        vst1_u8(p0_buf[m], vget_low_u8(rp));
                        vst1_u8(p1_buf[m], vget_high_u8(rp));
                        vst1_u8(p2_buf[m], r2);
                    }
                }

                for (int k = 0; k < 8; k++) {
                    int b = b0 + k;
                    float db   = dsc * (float)sc8[b];
                    float mb   = dmn * (float)mn8[b];
                    float bias = 3.5f * db - mb;

                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        float Sb = act->bsum[blk_idx];
                        if (prec == LUT_PREC_INT16) {
                            const uint8_t *lo_b = act->lo + blk_idx * 128;
                            const int8_t  *hi_b = act->hi + blk_idx * 128;
                            int8_t   sh0 = 0, sh1 = 0, sh2 = 0;
                            uint16_t sl0 = 0, sl1 = 0, sl2 = 0;
                            for (int m = 0; m < 8; m++) {
                                uint8_t k0 = p0_buf[m][k];
                                uint8_t k1 = p1_buf[m][k];
                                uint8_t k2 = p2_buf[m][k];
                                sh0 = (int8_t)(sh0 + hi_b[(size_t)m * 16 + k0]);
                                sl0 = (uint16_t)(sl0 + lo_b[(size_t)m * 16 + k0]);
                                sh1 = (int8_t)(sh1 + hi_b[(size_t)m * 16 + k1]);
                                sl1 = (uint16_t)(sl1 + lo_b[(size_t)m * 16 + k1]);
                                sh2 = (int8_t)(sh2 + hi_b[(size_t)m * 16 + k2]);
                                sl2 = (uint16_t)(sl2 + lo_b[(size_t)m * 16 + k2]);
                            }
                            int32_t s0 = (int32_t)sh0 * 256 + (int32_t)sl0;
                            int32_t s1 = (int32_t)sh1 * 256 + (int32_t)sl1;
                            int32_t s2 = (int32_t)sh2 * 256 + (int32_t)sl2;
                            int32_t sum32 = s0 + 2 * s1 + 4 * s2;
                            float sb = act->scale[blk_idx];
                            acc[t] += fmaf(bias, Sb, (0.5f * sb * db) * (float)sum32);
                        } else {
                            const float *f32_b = act->f32 + blk_idx * 128;
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                            for (int m = 0; m < 8; m++) {
                                const float *fm = f32_b + (size_t)m * 16;
                                s0 += fm[p0_buf[m][k]];
                                s1 += fm[p1_buf[m][k]];
                                s2 += fm[p2_buf[m][k]];
                            }
                            acc[t] += fmaf(bias, Sb, (0.5f * db) * (s0 + 2.0f * s1 + 4.0f * s2));
                        }
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                out[(size_t)(t0 + t) * (size_t)out_stride + (size_t)r] = acc[t];
            }
        }
    }
}

static void lut_asym_q4_arm(const QMat *W0, int64_t r0, int nrows,
                            const LutActTable *act, float *out, int out_stride) {
    static const uint8_t k_bit_w[16] = { 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8 };
    static const uint8_t k_tr4x4[16] = { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 };
    static const int32_t k_wbp[4]    = { 1, 2, 4, 8 };
    const uint8x16_t bit_w = vld1q_u8(k_bit_w);
    const uint8x16_t tr4x4 = vld1q_u8(k_tr4x4);
    const int32x4_t  w_bp  = vld1q_s32(k_wbp);
    const int nb     = W0->cols / QBLOCK;
    const int act_nb = act->nb;
    const int nt     = act->nt;
    const int prec   = act->prec;
    const size_t rb  = W0->row_bytes;
    const int64_t r_end = r0 + nrows;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tc = (nt - t0 < 4) ? (nt - t0) : 4;
        int64_t r = r0;

        /* 4-row tile loop. */
        for (; r + 4 <= r_end; r += 4) {
            const uint16_t *sc[4];
            const uint8_t  *q[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *row = W0->data + (size_t)(r + i) * rb;
                sc[i] = (const uint16_t *)row;
                q[i]  = row + (size_t)nb * 2;
            }

            float32x4_t acc[4];
            for (int t = 0; t < tc; t++) acc[t] = vdupq_n_f32(0.0f);

            for (int b = 0; b < nb; b++) {
                uint32x4_t tr_lo[4], tr_hi[4];
                for (int i = 0; i < 4; i++) {
                    uint8x16_t raw = vld1q_u8(q[i] + (size_t)b * 16);
                    tr_lo[i] = collapse_q4_nibble(raw, 0, bit_w, tr4x4);
                    tr_hi[i] = collapse_q4_nibble(raw, 4, bit_w, tr4x4);
                }

                /* Transpose 4 rows x 4 groups -> idx_m[m] holds 4 rows x {p0,p1,p2,p3}. */
                uint32x4_t q01_lo = vtrn1q_u32(tr_lo[0], tr_lo[1]);
                uint32x4_t q01_hi = vtrn2q_u32(tr_lo[0], tr_lo[1]);
                uint32x4_t q23_lo = vtrn1q_u32(tr_lo[2], tr_lo[3]);
                uint32x4_t q23_hi = vtrn2q_u32(tr_lo[2], tr_lo[3]);

                uint32x4_t h01_lo = vtrn1q_u32(tr_hi[0], tr_hi[1]);
                uint32x4_t h01_hi = vtrn2q_u32(tr_hi[0], tr_hi[1]);
                uint32x4_t h23_lo = vtrn1q_u32(tr_hi[2], tr_hi[3]);
                uint32x4_t h23_hi = vtrn2q_u32(tr_hi[2], tr_hi[3]);

                uint8x16_t idx_m[8];
                idx_m[0] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(q01_lo), vreinterpretq_u64_u32(q23_lo)));
                idx_m[2] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(q01_lo), vreinterpretq_u64_u32(q23_lo)));
                idx_m[1] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(q01_hi), vreinterpretq_u64_u32(q23_hi)));
                idx_m[3] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(q01_hi), vreinterpretq_u64_u32(q23_hi)));
                idx_m[4] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(h01_lo), vreinterpretq_u64_u32(h23_lo)));
                idx_m[6] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(h01_lo), vreinterpretq_u64_u32(h23_lo)));
                idx_m[5] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(h01_hi), vreinterpretq_u64_u32(h23_hi)));
                idx_m[7] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(h01_hi), vreinterpretq_u64_u32(h23_hi)));

                const float d_arr[4] = {
                    f16_to_f32(sc[0][b]),
                    f16_to_f32(sc[1][b]),
                    f16_to_f32(sc[2][b]),
                    f16_to_f32(sc[3][b])
                };
                float32x4_t dv = vld1q_f32(d_arr);
                /* B = 4, m_b = 8.0f * d_b => 0.5f * ((1 << 4) - 1) * d_b - m_b = -0.5f * d_b. */
                float32x4_t bias = vmulq_n_f32(dv, -0.5f);

                if (prec == LUT_PREC_INT16) {
                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        const uint8_t *lo_b = act->lo + blk_idx * 128;
                        const int8_t  *hi_b = act->hi + blk_idx * 128;

                        int8x16_t  acc_hi  = vdupq_n_s8(0);
                        uint16x8_t acc_lo0 = vdupq_n_u16(0);
                        uint16x8_t acc_lo1 = vdupq_n_u16(0);

                        for (int m = 0; m < 8; m++) {
                            uint8x16_t tlo = vld1q_u8(lo_b + (size_t)m * 16);
                            int8x16_t  thi = vld1q_s8(hi_b + (size_t)m * 16);
                            uint8x16_t lv  = vqtbl1q_u8(tlo, idx_m[m]);
                            acc_hi  = vaddq_s8(acc_hi, vqtbl1q_s8(thi, idx_m[m]));
                            acc_lo0 = vaddw_u8(acc_lo0, vget_low_u8(lv));
                            acc_lo1 = vaddw_high_u8(acc_lo1, lv);
                        }

                        int32x4_t sum32 = recombine_4x4_planes(acc_hi, acc_lo0, acc_lo1, w_bp);
                        float sb = act->scale[blk_idx];
                        float Sb = act->bsum[blk_idx];
                        float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * sb), vcvtq_f32_s32(sum32));
                        acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                    }
                } else {
                    alignas(16) uint8_t idx_b[8][16];
                    for (int m = 0; m < 8; m++) vst1q_u8(idx_b[m], idx_m[m]);

                    for (int t = 0; t < tc; t++) {
                        size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                        const float *f32_b = act->f32 + blk_idx * 128;
                        float p0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        float p1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        float p2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        float p3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

                        for (int m = 0; m < 8; m++) {
                            const float   *fm = f32_b + (size_t)m * 16;
                            const uint8_t *im = idx_b[m];
                            for (int i = 0; i < 4; i++) {
                                p0[i] += fm[im[4 * i + 0]];
                                p1[i] += fm[im[4 * i + 1]];
                                p2[i] += fm[im[4 * i + 2]];
                                p3[i] += fm[im[4 * i + 3]];
                            }
                        }

                        float32x4_t sum_f = vfmaq_n_f32(
                            vfmaq_n_f32(vfmaq_n_f32(vld1q_f32(p0), vld1q_f32(p1), 2.0f),
                                        vld1q_f32(p2), 4.0f),
                            vld1q_f32(p3), 8.0f);
                        float Sb = act->bsum[blk_idx];
                        float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f), sum_f);
                        acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                vst1q_f32(out + (size_t)(t0 + t) * (size_t)out_stride + (size_t)r, acc[t]);
            }
        }

        /* 1-row tail loop. */
        for (; r < r_end; r++) {
            const uint8_t  *row = W0->data + (size_t)r * rb;
            const uint16_t *sc  = (const uint16_t *)row;
            const uint8_t  *q   = row + (size_t)nb * 2;
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (int b = 0; b < nb; b++) {
                uint8x16_t raw = vld1q_u8(q + (size_t)b * 16);
                alignas(16) uint8_t idx_b[8][4];
                vst1q_u8(idx_b[0], vreinterpretq_u8_u32(collapse_q4_nibble(raw, 0, bit_w, tr4x4)));
                vst1q_u8(idx_b[4], vreinterpretq_u8_u32(collapse_q4_nibble(raw, 4, bit_w, tr4x4)));

                float db   = f16_to_f32(sc[b]);
                float bias = -0.5f * db;

                for (int t = 0; t < tc; t++) {
                    size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                    float Sb = act->bsum[blk_idx];
                    if (prec == LUT_PREC_INT16) {
                        const uint8_t *lo_b = act->lo + blk_idx * 128;
                        const int8_t  *hi_b = act->hi + blk_idx * 128;
                        int8_t   sh[4] = { 0, 0, 0, 0 };
                        uint16_t sl[4] = { 0, 0, 0, 0 };
                        for (int m = 0; m < 8; m++) {
                            const uint8_t *lm = lo_b + (size_t)m * 16;
                            const int8_t  *hm = hi_b + (size_t)m * 16;
                            for (int p = 0; p < 4; p++) {
                                uint8_t k = idx_b[m][p];
                                sh[p] = (int8_t)(sh[p] + hm[k]);
                                sl[p] = (uint16_t)(sl[p] + lm[k]);
                            }
                        }
                        int32_t s0 = (int32_t)sh[0] * 256 + (int32_t)sl[0];
                        int32_t s1 = (int32_t)sh[1] * 256 + (int32_t)sl[1];
                        int32_t s2 = (int32_t)sh[2] * 256 + (int32_t)sl[2];
                        int32_t s3 = (int32_t)sh[3] * 256 + (int32_t)sl[3];
                        int32_t sum32 = s0 + 2 * s1 + 4 * s2 + 8 * s3;
                        float sb = act->scale[blk_idx];
                        acc[t] += fmaf(bias, Sb, (0.5f * sb * db) * (float)sum32);
                    } else {
                        const float *f32_b = act->f32 + blk_idx * 128;
                        float sp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        for (int m = 0; m < 8; m++) {
                            const float *fm = f32_b + (size_t)m * 16;
                            for (int p = 0; p < 4; p++) sp[p] += fm[idx_b[m][p]];
                        }
                        float sum_f = sp[0] + 2.0f * sp[1] + 4.0f * sp[2] + 8.0f * sp[3];
                        acc[t] += fmaf(bias, Sb, (0.5f * db) * sum_f);
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                out[(size_t)(t0 + t) * (size_t)out_stride + (size_t)r] = acc[t];
            }
        }
    }
}

static void lut_asym_rpq4_arm(const QMat *W0, int64_t r0, int nrows,
                              const LutActTable *act, float *out, int out_stride) {
    int64_t r = r0, r_end = r0 + nrows;
    uint8_t stack_buf[4u * 4096u];
    uint8_t *heap_buf = NULL;
    uint8_t *buf = stack_buf;
    if (W0->row_bytes > 4096u) {
        heap_buf = (uint8_t *)malloc(W0->row_bytes);
        if (!heap_buf) return;
        buf = heap_buf;
    }

    if ((r & 3) != 0 || heap_buf != NULL) {
        float res[4];
        int64_t stop = heap_buf ? r_end : ((r + 3) & ~(int64_t)3);
        if (stop > r_end) stop = r_end;
        for (; r < stop; r++) {
            const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
            weight_unrepack_row(WT_RP_Q4, tile4, (int)(r & 3), W0->cols, buf);
            lut_dot_asym_ref(buf, WT_Q4, W0->cols, act, res);
            for (int t = 0; t < act->nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
    }

    if (!heap_buf) {
        QMat tmp = { .data = buf, .type = WT_Q4, .rows = 4, .cols = W0->cols, .row_bytes = W0->row_bytes };
        for (; r + 4 <= r_end; r += 4) {
            const uint8_t *tile4 = W0->data + (size_t)r * W0->row_bytes;
            for (int i = 0; i < 4; i++) {
                weight_unrepack_row(WT_RP_Q4, tile4, i, W0->cols, buf + (size_t)i * W0->row_bytes);
            }
            lut_asym_q4_arm(&tmp, 0, 4, act, out + r, out_stride);
        }
        if (r < r_end) {
            float res[4];
            for (; r < r_end; r++) {
                const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
                weight_unrepack_row(WT_RP_Q4, tile4, (int)(r & 3), W0->cols, buf);
                lut_dot_asym_ref(buf, WT_Q4, W0->cols, act, res);
                for (int t = 0; t < act->nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
            }
        }
    }
    free(heap_buf);
}

static void lut_asym_q8_arm(const QMat *W0, int64_t r0, int nrows,
                            const LutActTable *act, float *out, int out_stride) {
    static const uint8_t k_bit_w[16] = { 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8 };
    static const uint8_t k_tr4x4[16] = { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 };
    static const int32_t k_wbp_lo[4] = { 1, 2, 4, 8 };
    static const int32_t k_wbp_hi[4] = { 16, 32, 64, 128 };
    const uint8x16_t bit_w   = vld1q_u8(k_bit_w);
    const uint8x16_t tr4x4   = vld1q_u8(k_tr4x4);
    const uint8x16_t sign80  = vdupq_n_u8(0x80u);
    const int32x4_t  w_bp_lo = vld1q_s32(k_wbp_lo);
    const int32x4_t  w_bp_hi = vld1q_s32(k_wbp_hi);
    const int nb     = W0->cols / QBLOCK;
    const int act_nb = act->nb;
    const int nt     = act->nt;
    const int prec   = act->prec;
    const size_t rb  = W0->row_bytes;
    const int64_t r_end = r0 + nrows;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tc = (nt - t0 < 4) ? (nt - t0) : 4;
        int64_t r = r0;

        /* 4-row NEON tile loop for WT_Q8 (B=8, u = q ^ 0x80). */
        for (; r + 4 <= r_end; r += 4) {
            const uint16_t *sc[4];
            const uint8_t  *q[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *row = W0->data + (size_t)(r + i) * rb;
                sc[i] = (const uint16_t *)row;
                q[i]  = row + (size_t)nb * 2;
            }

            float32x4_t acc[4];
            for (int t = 0; t < tc; t++) acc[t] = vdupq_n_f32(0.0f);

            for (int b = 0; b < nb; b++) {
                /* Each half (groups 0..3 and 4..7) has 16 bytes -> two 4-plane passes (p=0..3, p=4..7). */
                uint32x4_t lo_p0[4], lo_p4[4], hi_p0[4], hi_p4[4];
                for (int i = 0; i < 4; i++) {
                    uint8x16_t u_lo = veorq_u8(vld1q_u8(q[i] + (size_t)b * 32u), sign80);
                    uint8x16_t u_hi = veorq_u8(vld1q_u8(q[i] + (size_t)b * 32u + 16u), sign80);
                    lo_p0[i] = collapse_q4_nibble(u_lo, 0, bit_w, tr4x4);
                    lo_p4[i] = collapse_q4_nibble(u_lo, 4, bit_w, tr4x4);
                    hi_p0[i] = collapse_q4_nibble(u_hi, 0, bit_w, tr4x4);
                    hi_p4[i] = collapse_q4_nibble(u_hi, 4, bit_w, tr4x4);
                }

                uint8x16_t idx_lo[8], idx_hi[8];
                for (int half = 0; half < 2; half++) {
                    const uint32x4_t *src_p0 = (half == 0) ? lo_p0 : hi_p0;
                    const uint32x4_t *src_p4 = (half == 0) ? lo_p4 : hi_p4;
                    int base_m = half * 4;

                    uint32x4_t a01_lo = vtrn1q_u32(src_p0[0], src_p0[1]);
                    uint32x4_t a01_hi = vtrn2q_u32(src_p0[0], src_p0[1]);
                    uint32x4_t a23_lo = vtrn1q_u32(src_p0[2], src_p0[3]);
                    uint32x4_t a23_hi = vtrn2q_u32(src_p0[2], src_p0[3]);
                    idx_lo[base_m + 0] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(a01_lo), vreinterpretq_u64_u32(a23_lo)));
                    idx_lo[base_m + 2] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(a01_lo), vreinterpretq_u64_u32(a23_lo)));
                    idx_lo[base_m + 1] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(a01_hi), vreinterpretq_u64_u32(a23_hi)));
                    idx_lo[base_m + 3] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(a01_hi), vreinterpretq_u64_u32(a23_hi)));

                    uint32x4_t b01_lo = vtrn1q_u32(src_p4[0], src_p4[1]);
                    uint32x4_t b01_hi = vtrn2q_u32(src_p4[0], src_p4[1]);
                    uint32x4_t b23_lo = vtrn1q_u32(src_p4[2], src_p4[3]);
                    uint32x4_t b23_hi = vtrn2q_u32(src_p4[2], src_p4[3]);
                    idx_hi[base_m + 0] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(b01_lo), vreinterpretq_u64_u32(b23_lo)));
                    idx_hi[base_m + 2] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(b01_lo), vreinterpretq_u64_u32(b23_lo)));
                    idx_hi[base_m + 1] = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(b01_hi), vreinterpretq_u64_u32(b23_hi)));
                    idx_hi[base_m + 3] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(b01_hi), vreinterpretq_u64_u32(b23_hi)));
                }

                float d_arr[4] = {
                    f16_to_f32(sc[0][b]), f16_to_f32(sc[1][b]),
                    f16_to_f32(sc[2][b]), f16_to_f32(sc[3][b])
                };
                float32x4_t dv   = vld1q_f32(d_arr);
                float32x4_t bias = vmulq_n_f32(dv, -0.5f);

                for (int t = 0; t < tc; t++) {
                    size_t blk_idx = (size_t)(t0 + t) * (size_t)act_nb + (size_t)b;
                    float Sb = act->bsum[blk_idx];

                    if (prec == LUT_PREC_INT16) {
                        const uint8_t *lo_b = act->lo + blk_idx * 128u;
                        const int8_t  *hi_b = act->hi + blk_idx * 128u;

                        int8x16_t  ahi_0 = vdupq_n_s8(0), ahi_4 = vdupq_n_s8(0);
                        uint16x8_t alo0_0 = vdupq_n_u16(0), alo1_0 = vdupq_n_u16(0);
                        uint16x8_t alo0_4 = vdupq_n_u16(0), alo1_4 = vdupq_n_u16(0);

                        for (int m = 0; m < 8; m++) {
                            uint8x16_t tlo = vld1q_u8(lo_b + (size_t)m * 16u);
                            int8x16_t  thi = vld1q_s8(hi_b + (size_t)m * 16u);

                            uint8x16_t v0_lo = vqtbl1q_u8(tlo, idx_lo[m]);
                            int8x16_t  v0_hi = vqtbl1q_s8(thi, idx_lo[m]);
                            ahi_0  = vaddq_s8(ahi_0, v0_hi);
                            alo0_0 = vaddw_u8(alo0_0, vget_low_u8(v0_lo));
                            alo1_0 = vaddw_u8(alo1_0, vget_high_u8(v0_lo));

                            uint8x16_t v4_lo = vqtbl1q_u8(tlo, idx_hi[m]);
                            int8x16_t  v4_hi = vqtbl1q_s8(thi, idx_hi[m]);
                            ahi_4  = vaddq_s8(ahi_4, v4_hi);
                            alo0_4 = vaddw_u8(alo0_4, vget_low_u8(v4_lo));
                            alo1_4 = vaddw_u8(alo1_4, vget_high_u8(v4_lo));
                        }

                        int32x4_t s0 = recombine_4x4_planes(ahi_0, alo0_0, alo1_0, w_bp_lo);
                        int32x4_t s4 = recombine_4x4_planes(ahi_4, alo0_4, alo1_4, w_bp_hi);
                        int32x4_t sum32 = vaddq_s32(s0, s4);
                        float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * act->scale[blk_idx]), vcvtq_f32_s32(sum32));
                        acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                    } else {
                        const float *f32_b = act->f32 + blk_idx * 128u;
                        float sf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        alignas(16) uint8_t ilo_a[16], ihi_a[16];
                        for (int m = 0; m < 8; m++) {
                            const float *fm = f32_b + (size_t)m * 16u;
                            vst1q_u8(ilo_a, idx_lo[m]);
                            vst1q_u8(ihi_a, idx_hi[m]);
                            for (int i = 0; i < 4; i++) {
                                sf[i] += fm[ilo_a[4 * i + 0]] +
                                         2.0f   * fm[ilo_a[4 * i + 1]] +
                                         4.0f   * fm[ilo_a[4 * i + 2]] +
                                         8.0f   * fm[ilo_a[4 * i + 3]] +
                                         16.0f  * fm[ihi_a[4 * i + 0]] +
                                         32.0f  * fm[ihi_a[4 * i + 1]] +
                                         64.0f  * fm[ihi_a[4 * i + 2]] +
                                         128.0f * fm[ihi_a[4 * i + 3]];
                            }
                        }
                        float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f), vld1q_f32(sf));
                        acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, Sb));
                    }
                }
            }

            for (int t = 0; t < tc; t++) {
                vst1q_f32(out + (size_t)(t0 + t) * (size_t)out_stride + (size_t)r, acc[t]);
            }
        }

        /* 1-row tail loop via exact portable reference. */
        if (r < r_end) {
            LutActTable sub = lut_act_slice(act, t0, tc);
            float res[4];
            for (; r < r_end; r++) {
                lut_dot_asym_ref(W0->data + (size_t)r * rb, WT_Q8, W0->cols, &sub, res);
                for (int t = 0; t < tc; t++) {
                    out[(size_t)(t0 + t) * (size_t)out_stride + (size_t)r] = res[t];
                }
            }
        }
    }
}

static void lut_asym_rpq8_arm(const QMat *W0, int64_t r0, int nrows,
                              const LutActTable *act, float *out, int out_stride) {
    int64_t r = r0, r_end = r0 + nrows;
    uint8_t stack_buf[4u * 4096u];
    uint8_t *heap_buf = NULL;
    uint8_t *buf = stack_buf;
    if (W0->row_bytes > 4096u) {
        heap_buf = (uint8_t *)malloc(4u * W0->row_bytes);
        if (!heap_buf) return;
        buf = heap_buf;
    }

    if ((r & 3) != 0) {
        float res[4];
        int64_t stop = (r + 3) & ~(int64_t)3;
        if (stop > r_end) stop = r_end;
        for (; r < stop; r++) {
            const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
            weight_unrepack_row(WT_RP_Q8, tile4, (int)(r & 3), W0->cols, buf);
            lut_dot_asym_ref(buf, WT_Q8, W0->cols, act, res);
            for (int t = 0; t < act->nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
    }

    QMat tmp = { .data = buf, .type = WT_Q8, .rows = 4, .cols = W0->cols, .row_bytes = W0->row_bytes };
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t *tile4 = W0->data + (size_t)r * W0->row_bytes;
        for (int i = 0; i < 4; i++) {
            weight_unrepack_row(WT_RP_Q8, tile4, i, W0->cols, buf + (size_t)i * W0->row_bytes);
        }
        lut_asym_q8_arm(&tmp, 0, 4, act, out + r, out_stride);
    }
    if (r < r_end) {
        float res[4];
        for (; r < r_end; r++) {
            const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
            weight_unrepack_row(WT_RP_Q8, tile4, (int)(r & 3), W0->cols, buf);
            lut_dot_asym_ref(buf, WT_Q8, W0->cols, act, res);
            for (int t = 0; t < act->nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
    }
    free(heap_buf);
}

static void lut_asym_arm(const QMat *W0, int64_t r0, int nrows,
                         const LutActTable *act, float *out, int out_stride) {
    const int nb = W0->cols / QBLOCK;
    if (nb <= 0 || act->nb < nb) return;

    switch (W0->type) {
    case WT_Q2A:   lut_asym_q2a_arm(W0, r0, nrows, act, out, out_stride);  break;
    case WT_Q3:    lut_asym_q3_arm(W0, r0, nrows, act, out, out_stride);   break;
    case WT_Q4:    lut_asym_q4_arm(W0, r0, nrows, act, out, out_stride);   break;
    case WT_RP_Q4: lut_asym_rpq4_arm(W0, r0, nrows, act, out, out_stride); break;
    case WT_Q8:    lut_asym_q8_arm(W0, r0, nrows, act, out, out_stride);   break;
    case WT_RP_Q8: lut_asym_rpq8_arm(W0, r0, nrows, act, out, out_stride); break;
    default: break;
    }
}

/* -------------------------------------------------------------------------
 * 4. Phase L1: Compiled .vklut 4-row NEON streaming kernels
 * ------------------------------------------------------------------------- */

static inline int32x4_t recombine_plane_major_4r(int8x16_t acc_hi, uint16x8_t acc_lo0,
                                                 uint16x8_t acc_lo1, int B) {
    int16x8_t hi_lo = vmovl_s8(vget_low_s8(acc_hi));
    int16x8_t hi_hi = vmovl_s8(vget_high_s8(acc_hi));
    int32x4_t p0 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(hi_lo)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo0))));
    int32x4_t p1 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(hi_lo)), 8),
                             vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(acc_lo0))));
    int32x4_t sum = vaddq_s32(p0, vshlq_n_s32(p1, 1));
    if (B >= 3) {
        int32x4_t p2 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(hi_hi)), 8),
                                 vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo1))));
        sum = vaddq_s32(sum, vshlq_n_s32(p2, 2));
    }
    if (B == 4) {
        int32x4_t p3 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(hi_hi)), 8),
                                 vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(acc_lo1))));
        sum = vaddq_s32(sum, vshlq_n_s32(p3, 3));
    }
    return sum;
}

static inline uint32_t load_u32_arm(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void lut_bp4_asym4_arm(const uint8_t *tile, int cols,
                              const LutActTable *act, float *out, int out_stride,
                              int64_t r0, int B, const uint8_t *nz_grp) {
    const int nb = cols / QBLOCK;
    const int ngrp = nb / 8;
    const int nt = act->nt;
    const int act_nb = (act->nb > 0) ? act->nb : nb;
    const int prec = act->prec;
    const size_t cell_stride = 4u * (16u + (size_t)B * 32u);
    const float half_mq = 0.5f * (float)((1 << B) - 1);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);

    const float dsc_a[4] = {
        f16_to_f32(load_u16(tile + 0u)), f16_to_f32(load_u16(tile + 2u)),
        f16_to_f32(load_u16(tile + 4u)), f16_to_f32(load_u16(tile + 6u))
    };
    const float dmn_a[4] = {
        f16_to_f32(load_u16(tile + 8u)),  f16_to_f32(load_u16(tile + 10u)),
        f16_to_f32(load_u16(tile + 12u)), f16_to_f32(load_u16(tile + 14u))
    };
    float32x4_t dsc_v = vld1q_f32(dsc_a);
    float32x4_t dmn_v = vld1q_f32(dmn_a);

    float32x4_t acc[4];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);

    const uint8_t *cell = tile + 16u;
    for (int g = 0; g < ngrp; g++, cell += cell_stride) {
        uint8_t gmask = nz_grp ? nz_grp[g] : 0xFFu;
        if (!gmask) continue;
        const uint8_t *sc_p  = cell;
        const uint8_t *mn_p  = cell + 32u;
        const uint8_t *idx_p = cell + 64u;

        float32x4_t d_v[8], bias_v[8];
        for (int k = 0; k < 8; k++) {
            if (!((gmask >> (k & ~1)) & 3u)) continue;
            const uint8_t *s = sc_p + (size_t)k * 4u;
            const uint8_t *m = mn_p + (size_t)k * 4u;
            const float sf[4] = { (float)s[0], (float)s[1], (float)s[2], (float)s[3] };
            const float mf[4] = { (float)m[0], (float)m[1], (float)m[2], (float)m[3] };
            d_v[k]    = vmulq_f32(dsc_v, vld1q_f32(sf));
            bias_v[k] = vsubq_f32(vmulq_n_f32(d_v[k], half_mq), vmulq_f32(dmn_v, vld1q_f32(mf)));
        }

        for (int t = 0; t < nt; t++) {
            const size_t tb_base = (size_t)t * (size_t)act_nb + (size_t)(g * 8);
            for (int u = 0; u < 4; u++) {
                if (!((gmask >> (2 * u)) & 3u)) continue;
                int k0 = 2 * u, k1 = 2 * u + 1;
                size_t blk0 = tb_base + (size_t)k0;
                size_t blk1 = tb_base + (size_t)k1;

                if (prec == LUT_PREC_INT16) {
                    const uint8_t *lo0 = act->lo + blk0 * 128u;
                    const int8_t  *hi0 = act->hi + blk0 * 128u;
                    const uint8_t *lo1 = act->lo + blk1 * 128u;
                    const int8_t  *hi1 = act->hi + blk1 * 128u;

                    int8x16_t  ahi0 = vdupq_n_s8(0),  ahi1 = vdupq_n_s8(0);
                    uint16x8_t alo00 = vdupq_n_u16(0), alo01 = vdupq_n_u16(0);
                    uint16x8_t alo10 = vdupq_n_u16(0), alo11 = vdupq_n_u16(0);

                    for (int m = 0; m < 8; m++) {
                        alignas(16) uint32_t w4[4] = { 0u, 0u, 0u, 0u };
                        for (int p = 0; p < B; p++) {
                            size_t off = ((((size_t)p * 8u + (size_t)m) * 4u + (size_t)u) * 4u);
                            w4[p] = load_u32_arm(idx_p + off);
                        }
                        uint8x16_t pu = vld1q_u8((const uint8_t *)w4);
                        uint8x16_t i0 = vandq_u8(pu, m0f);
                        uint8x16_t i1 = vshrq_n_u8(pu, 4);

                        uint8x16_t lv0 = vqtbl1q_u8(vld1q_u8(lo0 + (size_t)m * 16u), i0);
                        ahi0  = vaddq_s8(ahi0, vqtbl1q_s8(vld1q_s8(hi0 + (size_t)m * 16u), i0));
                        alo00 = vaddw_u8(alo00, vget_low_u8(lv0));
                        alo01 = vaddw_high_u8(alo01, lv0);

                        uint8x16_t lv1 = vqtbl1q_u8(vld1q_u8(lo1 + (size_t)m * 16u), i1);
                        ahi1  = vaddq_s8(ahi1, vqtbl1q_s8(vld1q_s8(hi1 + (size_t)m * 16u), i1));
                        alo10 = vaddw_u8(alo10, vget_low_u8(lv1));
                        alo11 = vaddw_high_u8(alo11, lv1);
                    }

                    int32x4_t sum0 = recombine_plane_major_4r(ahi0, alo00, alo01, B);
                    int32x4_t sum1 = recombine_plane_major_4r(ahi1, alo10, alo11, B);
                    float32x4_t t0v = vmulq_f32(vmulq_n_f32(d_v[k0], 0.5f * act->scale[blk0]), vcvtq_f32_s32(sum0));
                    float32x4_t t1v = vmulq_f32(vmulq_n_f32(d_v[k1], 0.5f * act->scale[blk1]), vcvtq_f32_s32(sum1));
                    acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(t0v, bias_v[k0], act->bsum[blk0]));
                    acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(t1v, bias_v[k1], act->bsum[blk1]));
                } else {
                    const float *f0 = act->f32 + blk0 * 128u;
                    const float *f1 = act->f32 + blk1 * 128u;
                    float s0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    float s1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (int p = 0; p < B; p++) {
                        float pw = (float)(1 << p);
                        float ps0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        float ps1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        for (int m = 0; m < 8; m++) {
                            const uint8_t *im = idx_p + ((((size_t)p * 8u + (size_t)m) * 4u + (size_t)u) * 4u);
                            const float *fm0 = f0 + (size_t)m * 16u;
                            const float *fm1 = f1 + (size_t)m * 16u;
                            for (int i = 0; i < 4; i++) {
                                ps0[i] += fm0[im[i] & 0x0Fu];
                                ps1[i] += fm1[im[i] >> 4];
                            }
                        }
                        for (int i = 0; i < 4; i++) { s0[i] += pw * ps0[i]; s1[i] += pw * ps1[i]; }
                    }
                    float32x4_t t0v = vmulq_f32(vmulq_n_f32(d_v[k0], 0.5f * act->scale[blk0]), vld1q_f32(s0));
                    float32x4_t t1v = vmulq_f32(vmulq_n_f32(d_v[k1], 0.5f * act->scale[blk1]), vld1q_f32(s1));
                    acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(t0v, bias_v[k0], act->bsum[blk0]));
                    acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(t1v, bias_v[k1], act->bsum[blk1]));
                }
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        vst1q_f32(out + (size_t)t * (size_t)out_stride + (size_t)r0, acc[t]);
    }
}

static void lut_bp4_q4_4_arm(const uint8_t *tile, int cols,
                             const LutActTable *act, float *out, int out_stride,
                             int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const int act_nb = (act->nb > 0) ? act->nb : nb;
    const int prec = act->prec;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);

    float32x4_t acc[4];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);

    const uint8_t *cell = tile;
    for (int b = 0; b < nb; b++, cell += 72u) {
        const float d_arr[4] = {
            f16_to_f32(load_u16(cell + 0u)), f16_to_f32(load_u16(cell + 2u)),
            f16_to_f32(load_u16(cell + 4u)), f16_to_f32(load_u16(cell + 6u))
        };
        float32x4_t dv   = vld1q_f32(d_arr);
        float32x4_t bias = vmulq_n_f32(dv, -0.5f);
        const uint8_t *idx_p = cell + 8u;

        for (int t = 0; t < nt; t++) {
            size_t blk_idx = (size_t)t * (size_t)act_nb + (size_t)b;
            if (prec == LUT_PREC_INT16) {
                const uint8_t *lo_b = act->lo + blk_idx * 128u;
                const int8_t  *hi_b = act->hi + blk_idx * 128u;
                int8x16_t  acc_hi  = vdupq_n_s8(0);
                uint16x8_t acc_lo0 = vdupq_n_u16(0);
                uint16x8_t acc_lo1 = vdupq_n_u16(0);

                for (int u = 0; u < 4; u++) {
                    alignas(16) uint32_t w4[4] = {
                        load_u32_arm(idx_p + ((0u * 4u + (size_t)u) * 4u)),
                        load_u32_arm(idx_p + ((1u * 4u + (size_t)u) * 4u)),
                        load_u32_arm(idx_p + ((2u * 4u + (size_t)u) * 4u)),
                        load_u32_arm(idx_p + ((3u * 4u + (size_t)u) * 4u))
                    };
                    uint8x16_t pu = vld1q_u8((const uint8_t *)w4);
                    uint8x16_t i0 = vandq_u8(pu, m0f);
                    uint8x16_t i1 = vshrq_n_u8(pu, 4);

                    uint8x16_t lv0 = vqtbl1q_u8(vld1q_u8(lo_b + (size_t)(2 * u) * 16u), i0);
                    acc_hi  = vaddq_s8(acc_hi, vqtbl1q_s8(vld1q_s8(hi_b + (size_t)(2 * u) * 16u), i0));
                    acc_lo0 = vaddw_u8(acc_lo0, vget_low_u8(lv0));
                    acc_lo1 = vaddw_high_u8(acc_lo1, lv0);

                    uint8x16_t lv1 = vqtbl1q_u8(vld1q_u8(lo_b + (size_t)(2 * u + 1) * 16u), i1);
                    acc_hi  = vaddq_s8(acc_hi, vqtbl1q_s8(vld1q_s8(hi_b + (size_t)(2 * u + 1) * 16u), i1));
                    acc_lo0 = vaddw_u8(acc_lo0, vget_low_u8(lv1));
                    acc_lo1 = vaddw_high_u8(acc_lo1, lv1);
                }

                int32x4_t sum32 = recombine_plane_major_4r(acc_hi, acc_lo0, acc_lo1, 4);
                float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * act->scale[blk_idx]), vcvtq_f32_s32(sum32));
                acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, act->bsum[blk_idx]));
            } else {
                const float *f32_b = act->f32 + blk_idx * 128u;
                float sf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int p = 0; p < 4; p++) {
                    float pw = (float)(1 << p);
                    float ps[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (int u = 0; u < 4; u++) {
                        const uint8_t *im = idx_p + (((size_t)p * 4u + (size_t)u) * 4u);
                        const float *fm0 = f32_b + (size_t)(2 * u) * 16u;
                        const float *fm1 = f32_b + (size_t)(2 * u + 1) * 16u;
                        for (int i = 0; i < 4; i++) {
                            ps[i] += fm0[im[i] & 0x0Fu] + fm1[im[i] >> 4];
                        }
                    }
                    for (int i = 0; i < 4; i++) sf[i] += pw * ps[i];
                }
                float32x4_t term1 = vmulq_f32(vmulq_n_f32(dv, 0.5f * act->scale[blk_idx]), vld1q_f32(sf));
                acc[t] = vaddq_f32(acc[t], vfmaq_n_f32(term1, bias, act->bsum[blk_idx]));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        vst1q_f32(out + (size_t)t * (size_t)out_stride + (size_t)r0, acc[t]);
    }
}

/* -------------------------------------------------------------------------
 * 4b. Phase L3: Native 1.58-Bit Ternary (WT_TQ2) NEON TL1 Kernels (raw + .vklut)
 * ------------------------------------------------------------------------- */

static void lut_tq2_raw4_arm(const QMat *W0, int64_t r0, int nrows,
                             const LutActTable *act, float *out, int out_stride) {
    static const uint8_t k_san[16] = { 0, 1, 2, 1, 4, 5, 6, 5, 8, 9, 10, 9, 4, 5, 6, 5 };
    const uint8x16_t san = vld1q_u8(k_san);
    const uint8x8_t  m0f = vdup_n_u8(0x0F);
    const int nb     = W0->cols / QBLOCK;
    const int act_nb = (act->nb > 0) ? act->nb : nb;
    const int nt     = act->nt;
    const int prec   = act->prec;
    const size_t rb  = W0->row_bytes;
    const size_t q_base = 4u + 2u * (size_t)nb;
    const int64_t r_end = r0 + nrows;

    int64_t r = r0;
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t *rp[4];
        float row_d_arr[4];
        for (int i = 0; i < 4; i++) {
            rp[i] = W0->data + (size_t)(r + i) * rb;
            memcpy(&row_d_arr[i], rp[i], 4u);
        }
        float32x4_t row_dv = vld1q_f32(row_d_arr);
        float32x4_t acc[4];
        for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);

        for (int b = 0; b < nb; b++) {
            const float d_arr[4] = {
                f16_to_f32(load_u16(rp[0] + 4u + 2u * (size_t)b)),
                f16_to_f32(load_u16(rp[1] + 4u + 2u * (size_t)b)),
                f16_to_f32(load_u16(rp[2] + 4u + 2u * (size_t)b)),
                f16_to_f32(load_u16(rp[3] + 4u + 2u * (size_t)b))
            };
            float32x4_t dv = vld1q_f32(d_arr);
            uint8_t idx_lo[8][8], idx_hi[8][8];
            for (int k = 0; k < 8; k++) {
                uint8_t raw4[8] = {
                    rp[0][q_base + (size_t)b * 8u + (size_t)k],
                    rp[1][q_base + (size_t)b * 8u + (size_t)k],
                    rp[2][q_base + (size_t)b * 8u + (size_t)k],
                    rp[3][q_base + (size_t)b * 8u + (size_t)k],
                    0u, 0u, 0u, 0u
                };
                uint8x8_t v = vld1_u8(raw4);
                vst1_u8(idx_lo[k], vqtbl1_u8(san, vand_u8(v, m0f)));
                vst1_u8(idx_hi[k], vqtbl1_u8(san, vshr_n_u8(v, 4)));
            }

            for (int t = 0; t < nt; t++) {
                size_t blk_idx = (size_t)t * (size_t)act_nb + (size_t)b;
                if (prec == LUT_PREC_INT16) {
                    const uint8_t *lo_b = act->lo + blk_idx * 256u;
                    const int8_t  *hi_b = act->hi + blk_idx * 256u;
                    int8x8_t   acc_hi = vdup_n_s8(0);
                    uint16x8_t acc_lo = vdupq_n_u16(0);

                    for (int k = 0; k < 8; k++) {
                        uint8x8_t i0 = vld1_u8(idx_lo[k]);
                        uint8x8_t i1 = vld1_u8(idx_hi[k]);
                        acc_hi = vadd_s8(acc_hi, vqtbl1_s8(vld1q_s8(hi_b + (size_t)(2 * k) * 16u), i0));
                        acc_lo = vaddw_u8(acc_lo, vqtbl1_u8(vld1q_u8(lo_b + (size_t)(2 * k) * 16u), i0));
                        acc_hi = vadd_s8(acc_hi, vqtbl1_s8(vld1q_s8(hi_b + (size_t)(2 * k + 1) * 16u), i1));
                        acc_lo = vaddw_u8(acc_lo, vqtbl1_u8(vld1q_u8(lo_b + (size_t)(2 * k + 1) * 16u), i1));
                    }
                    int32x4_t sum32 = vaddq_s32(
                        vshlq_n_s32(vmovl_s16(vget_low_s16(vmovl_s8(acc_hi))), 8),
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo))));
                    acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(dv, act->scale[blk_idx]), vcvtq_f32_s32(sum32));
                } else {
                    const float *f32_b = act->f32 + blk_idx * 256u;
                    float sf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (int k = 0; k < 8; k++) {
                        const float *f0 = f32_b + (size_t)(2 * k) * 16u;
                        const float *f1 = f0 + 16u;
                        for (int i = 0; i < 4; i++) {
                            sf[i] += f0[idx_lo[k][i]] + f1[idx_hi[k][i]];
                        }
                    }
                    acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(dv, act->scale[blk_idx]), vld1q_f32(sf));
                }
            }
        }

        for (int t = 0; t < nt; t++) {
            vst1q_f32(out + (size_t)t * (size_t)out_stride + (size_t)r, vmulq_f32(row_dv, acc[t]));
        }
    }

    if (r < r_end) {
        float res[4];
        for (; r < r_end; r++) {
            lut_dot_tq2_ref(W0->data + (size_t)r * rb, W0->cols, act, res);
            for (int t = 0; t < nt; t++) {
                out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
            }
        }
    }
}

static void lut_tl1_tile4_arm(const uint8_t *tile, int cols,
                              const LutActTable *act, float *out, int out_stride,
                              int64_t r0) {
    const int nb = cols / QBLOCK;
    const int nt = act->nt;
    const int act_nb = (act->nb > 0) ? act->nb : nb;
    const int prec = act->prec;
    const uint8x8_t m0f = vdup_n_u8(0x0F);

    float row_d_arr[4];
    memcpy(row_d_arr, tile, 16u);
    float32x4_t row_dv = vld1q_f32(row_d_arr);
    float32x4_t acc[4];
    for (int t = 0; t < nt; t++) acc[t] = vdupq_n_f32(0.0f);

    const uint8_t *cell = tile + 16u;
    for (int b = 0; b < nb; b++, cell += 40u) {
        const float d_arr[4] = {
            f16_to_f32(load_u16(cell + 0u)), f16_to_f32(load_u16(cell + 2u)),
            f16_to_f32(load_u16(cell + 4u)), f16_to_f32(load_u16(cell + 6u))
        };
        float32x4_t dv = vld1q_f32(d_arr);
        const uint8_t *idx_p = cell + 8u;

        for (int t = 0; t < nt; t++) {
            size_t blk_idx = (size_t)t * (size_t)act_nb + (size_t)b;
            if (prec == LUT_PREC_INT16) {
                const uint8_t *lo_b = act->lo + blk_idx * 256u;
                const int8_t  *hi_b = act->hi + blk_idx * 256u;
                int8x8_t   acc_hi = vdup_n_s8(0);
                uint16x8_t acc_lo = vdupq_n_u16(0);

                for (int k = 0; k < 8; k++) {
                    uint32_t w4 = load_u32_arm(idx_p + (size_t)k * 4u);
                    uint8x8_t v = vreinterpret_u8_u32(vdup_n_u32(w4));
                    uint8x8_t i0 = vand_u8(v, m0f);
                    uint8x8_t i1 = vshr_n_u8(v, 4);
                    acc_hi = vadd_s8(acc_hi, vqtbl1_s8(vld1q_s8(hi_b + (size_t)(2 * k) * 16u), i0));
                    acc_lo = vaddw_u8(acc_lo, vqtbl1_u8(vld1q_u8(lo_b + (size_t)(2 * k) * 16u), i0));
                    acc_hi = vadd_s8(acc_hi, vqtbl1_s8(vld1q_s8(hi_b + (size_t)(2 * k + 1) * 16u), i1));
                    acc_lo = vaddw_u8(acc_lo, vqtbl1_u8(vld1q_u8(lo_b + (size_t)(2 * k + 1) * 16u), i1));
                }
                int32x4_t sum32 = vaddq_s32(
                    vshlq_n_s32(vmovl_s16(vget_low_s16(vmovl_s8(acc_hi))), 8),
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(acc_lo))));
                acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(dv, act->scale[blk_idx]), vcvtq_f32_s32(sum32));
            } else {
                const float *f32_b = act->f32 + blk_idx * 256u;
                float sf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int k = 0; k < 8; k++) {
                    const uint8_t *im = idx_p + (size_t)k * 4u;
                    const float *f0 = f32_b + (size_t)(2 * k) * 16u;
                    const float *f1 = f0 + 16u;
                    for (int i = 0; i < 4; i++) {
                        sf[i] += f0[im[i] & 0x0Fu] + f1[im[i] >> 4];
                    }
                }
                acc[t] = vfmaq_f32(acc[t], vmulq_n_f32(dv, act->scale[blk_idx]), vld1q_f32(sf));
            }
        }
    }

    for (int t = 0; t < nt; t++) {
        vst1q_f32(out + (size_t)t * (size_t)out_stride + (size_t)r0, vmulq_f32(row_dv, acc[t]));
    }
}

/* -------------------------------------------------------------------------
 * 5. Top-level ARM64 LUT dispatch
 * ------------------------------------------------------------------------- */

void lut_dot_rows_arm(const QMat *W0, int64_t r0, int nrows,
                      const int8_t *xq, const float *xd, int x_cols,
                      const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || nrows <= 0 || !out) return;

    if (W0->type == WT_TQ2 && act && act->nt > 0) {
        if (act->act_kind == LUT_ACT_TL1 && (W0->cols % QBLOCK) == 0) {
            lut_tq2_raw4_arm(W0, r0, nrows, act, out, out_stride);
        } else {
            lut_dot_tl_tile_ref(W0, NULL, r0, nrows, act, out, out_stride);
        }
        return;
    }
    if ((W0->type == WT_IQ4NL || W0->type == WT_KF4) && xq && xd) {
        int nt = (act && act->nt > 0) ? act->nt : 1;
        lut_codebook_arm(W0, r0, nrows, xq, xd, x_cols, nt, out, out_stride);
        return;
    }
    if ((W0->type == WT_Q2A || W0->type == WT_Q3 || W0->type == WT_Q4 || W0->type == WT_RP_Q4 ||
         W0->type == WT_Q8 || W0->type == WT_RP_Q8) && act && act->nt > 0) {
        lut_asym_arm(W0, r0, nrows, act, out, out_stride);
        return;
    }
}

void lut_dot_rows_compiled_arm(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const int8_t *xq, const float *xd, int x_cols,
                               const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || nrows <= 0 || !out) return;
    if (W0->type == WT_TQ2) {
        if (!act || act->nt < 1 || act->nt > 4) return;
        if (!compiled || !compiled->data || compiled->cols != W0->cols || compiled->src_type != WT_TQ2) {
            lut_dot_rows_arm(W0, r0, nrows, xq, xd, x_cols, act, out, out_stride);
            return;
        }
        if (compiled->kind != LUT_KIND_TL1 || compiled->tile_rows != 4u || act->act_kind != LUT_ACT_TL1) {
            lut_dot_tl_tile_ref(W0, compiled, r0, nrows, act, out, out_stride);
            return;
        }
        int64_t r = r0;
        int64_t r_end = r0 + nrows;
        const size_t tile_stride = 4u * lut_bp4_row_bytes(LUT_KIND_TL1, compiled->cols);
        if ((r & 3) != 0) {
            int64_t next4 = (r + 3) & ~(int64_t)3;
            if (next4 > r_end) next4 = r_end;
            lut_dot_rows_arm(W0, r, (int)(next4 - r), xq, xd, x_cols, act, out, out_stride);
            r = next4;
        }
        for (; r + 4 <= r_end && r + 4 <= compiled->rows_tiled; r += 4)
            lut_tl1_tile4_arm(compiled->data + (size_t)(r >> 2) * tile_stride,
                              W0->cols, act, out, out_stride, r);
        if (r < r_end) {
            lut_dot_rows_arm(W0, r, (int)(r_end - r), xq, xd, x_cols, act, out, out_stride);
        }
        return;
    }

    if (!compiled || !compiled->data || compiled->tile_rows != 4u ||
        compiled->cols != W0->cols || compiled->src_type != (uint32_t)W0->type ||
        !act || act->nt < 1 || act->nt > 4 ||
        (compiled->kind != LUT_KIND_BP4_Q2A && compiled->kind != LUT_KIND_BP4_Q3 &&
         compiled->kind != LUT_KIND_BP4_Q4)) {
        lut_dot_rows_arm(W0, r0, nrows, xq, xd, x_cols, act, out, out_stride);
        return;
    }

    int64_t r = r0;
    int64_t r_end = r0 + nrows;
    const size_t tile_stride = 4u * lut_bp4_row_bytes((int)compiled->kind, compiled->cols);

    if ((r & 3) != 0) {
        int64_t next4 = (r + 3) & ~(int64_t)3;
        if (next4 > r_end) next4 = r_end;
        lut_dot_rows_arm(W0, r, (int)(next4 - r), xq, xd, x_cols, act, out, out_stride);
        r = next4;
    }

    const int ngrp = W0->cols / 256;
    const uint8_t *nz_base = ((compiled->flags & LUT_F_ZERO_BITMAP) && compiled->nz_tile_map)
                           ? compiled->nz_tile_map : NULL;
    if (compiled->kind == LUT_KIND_BP4_Q2A && (W0->cols % 256) == 0) {
        for (; r + 4 <= r_end && r + 4 <= compiled->rows_tiled; r += 4)
            lut_bp4_asym4_arm(compiled->data + (size_t)(r >> 2) * tile_stride,
                              W0->cols, act, out, out_stride, r, 2,
                              nz_base ? (nz_base + (size_t)(r >> 2) * (size_t)ngrp) : NULL);
    } else if (compiled->kind == LUT_KIND_BP4_Q3 && (W0->cols % 256) == 0) {
        for (; r + 4 <= r_end && r + 4 <= compiled->rows_tiled; r += 4)
            lut_bp4_asym4_arm(compiled->data + (size_t)(r >> 2) * tile_stride,
                              W0->cols, act, out, out_stride, r, 3,
                              nz_base ? (nz_base + (size_t)(r >> 2) * (size_t)ngrp) : NULL);
    } else if (compiled->kind == LUT_KIND_BP4_Q4 && (W0->cols % QBLOCK) == 0) {
        for (; r + 4 <= r_end && r + 4 <= compiled->rows_tiled; r += 4)
            lut_bp4_q4_4_arm(compiled->data + (size_t)(r >> 2) * tile_stride,
                             W0->cols, act, out, out_stride, r);
    }

    if (r < r_end) {
        lut_dot_rows_arm(W0, r, (int)(r_end - r), xq, xd, x_cols, act, out, out_stride);
    }
}

#else
typedef int lut_cpu_arm_iso_c_t;
#endif
