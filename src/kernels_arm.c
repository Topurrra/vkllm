/* Kernels for ARM64 CPUs (Snapdragon X / 8cx and other Windows-on-ARM laptops, Apple M,
   Linux ARM boards). NEON is always there on ARM64; the int8 dot-product instructions
   (SDOT, ARMv8.2, present on every Snapdragon X) are used when the compiler is allowed to
   (-march=armv8.2-a+dotprod), with a slower plain-NEON fallback otherwise. */
#if defined(__aarch64__) || defined(_M_ARM64)
#include "kernels.h"
#include "platform.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

#if defined(__ARM_FEATURE_DOTPROD)
#define HAVE_SDOT 1
#endif

const char *kernels_cpu_check(void) {
#ifdef HAVE_SDOT
    if (!cpu_has_arm_dotprod())
        return "this ARM CPU lacks the int8 dot-product instructions (ARMv8.2); use the vkllm-arm64-basic build";
#endif
    return NULL;
}

void kernels_init_isa(void) {}
const char *kernels_isa(void) {
#ifdef HAVE_SDOT
    return "NEON + dot product";
#else
    return "NEON";
#endif
}

uint16_t f32_to_f16(float f) {
    float16x4_t h = vcvt_f16_f32(vdupq_n_f32(f));
    return vget_lane_u16(vreinterpret_u16_f16(h), 0);
}

static inline float32x4_t load_f16x4(const uint16_t *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }

void quantize_row_q8(const float *x, int8_t *q, float *d, int n) {
    for (int b = 0; b < n / QBLOCK; b++) {
        const float *xb = x + b * QBLOCK;
        float32x4_t v[8];
        float32x4_t m = vdupq_n_f32(0);
        for (int i = 0; i < 8; i++) { v[i] = vld1q_f32(xb + 4 * i); m = vmaxq_f32(m, vabsq_f32(v[i])); }
        float amax = vmaxvq_f32(m), scale = amax / 127.0f;
        d[b] = scale;
        float inv = scale > 0 ? 1.0f / scale : 0.0f;
        int16x8_t h[4];
        for (int i = 0; i < 4; i++) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i], inv)), c = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i + 1], inv));
            h[i] = vcombine_s16(vqmovn_s32(a), vqmovn_s32(c));
        }
        int8x16_t lo = vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])), hi = vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3]));
        vst1q_s8(q + b * QBLOCK, lo);
        vst1q_s8(q + b * QBLOCK + 16, hi);
        d[n / QBLOCK + b] = (float)(vaddlvq_s8(lo) + vaddlvq_s8(hi));   /* the block's sum */
    }
}

/* one 32-value block: the int8 weights as two 16-byte halves */
static inline void load_block(const uint8_t *q, int b, int mode, int8x16_t *w0, int8x16_t *w1) {
    if (mode == 2) {   /* bits 2k..2k+1 of the block's group (32 bytes), k = b%4 */
        const uint8_t *g = q + (b >> 2) * 32;
        int8x16_t sh = vdupq_n_s8((int8_t)(-2 * (b & 3))), two = vdupq_n_s8(2);
        uint8x16_t three = vdupq_n_u8(3);
        *w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(g), sh), three)), two);
        *w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vld1q_u8(g + 16), sh), three)), two);
    } else if (mode == 1) {
        uint8x16_t raw = vld1q_u8(q + b * 16);
        int8x16_t eight = vdupq_n_s8(8);
        *w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F))), eight);
        *w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), eight);
    } else {
        *w0 = vld1q_s8((const int8_t *)q + b * QBLOCK);
        *w1 = vld1q_s8((const int8_t *)q + b * QBLOCK + 16);
    }
}
static inline int32x4_t dot_block(int8x16_t w0, int8x16_t w1, const int8_t *y) {
    int8x16_t y0 = vld1q_s8(y), y1 = vld1q_s8(y + 16);
#ifdef HAVE_SDOT
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, y0), w1, y1);
#else
    int16x8_t p = vmull_s8(vget_low_s8(w0), vget_low_s8(y0));
    p = vmlal_s8(p, vget_high_s8(w0), vget_high_s8(y0));
    int16x8_t r = vmull_s8(vget_low_s8(w1), vget_low_s8(y1));
    r = vmlal_s8(r, vget_high_s8(w1), vget_high_s8(y1));
    return vpadalq_s16(vpaddlq_s16(p), r);
#endif
}

/* Unpack one WT_TQ2 8-byte block -> 32 signed int8 weights {-1, 0, +1} in two 16-byte halves. */
static inline void load_block_tq2(const uint8_t *q, int b, int8x16_t *w0, int8x16_t *w1) {
    static const int8_t k_t0[16] = { -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0 };
    static const int8_t k_t1[16] = { -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0 };
    const int8x16_t tbl0 = vld1q_s8(k_t0);
    const int8x16_t tbl1 = vld1q_s8(k_t1);
    const uint8x8_t m0f  = vdup_n_u8(0x0F);
    uint8x8_t raw  = vld1_u8(q + (size_t)b * 8u);
    uint8x8_t lo_n = vand_u8(raw, m0f);
    uint8x8_t hi_n = vshr_n_u8(raw, 4);
    int8x8_t c0 = vqtbl1_s8(tbl0, lo_n);
    int8x8_t c1 = vqtbl1_s8(tbl1, lo_n);
    int8x8_t c2 = vqtbl1_s8(tbl0, hi_n);
    int8x8_t c3 = vqtbl1_s8(tbl1, hi_n);
    int8x8_t p01_lo = vzip1_s8(c0, c1), p01_hi = vzip2_s8(c0, c1);
    int8x8_t p23_lo = vzip1_s8(c2, c3), p23_hi = vzip2_s8(c2, c3);
    int8x8_t q0 = vreinterpret_s8_s16(vzip1_s16(vreinterpret_s16_s8(p01_lo), vreinterpret_s16_s8(p23_lo)));
    int8x8_t q1 = vreinterpret_s8_s16(vzip2_s16(vreinterpret_s16_s8(p01_lo), vreinterpret_s16_s8(p23_lo)));
    int8x8_t q2 = vreinterpret_s8_s16(vzip1_s16(vreinterpret_s16_s8(p01_hi), vreinterpret_s16_s8(p23_hi)));
    int8x8_t q3 = vreinterpret_s8_s16(vzip2_s16(vreinterpret_s16_s8(p01_hi), vreinterpret_s16_s8(p23_hi)));
    *w0 = vcombine_s8(q0, q1);
    *w1 = vcombine_s8(q2, q3);
}

/* NT activation rows at once: each weight block is unpacked once and used NT times */
static inline void dot_n(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *res, int mode,
                         const int NT) {
    if (mode == 10) {
        float row_d;
        memcpy(&row_d, row, 4u);
        const uint16_t *sc = (const uint16_t *)(row + 4u);
        const uint8_t *q = row + 4u + (size_t)nb * 2u;
        float32x4_t acc[4];
        for (int t = 0; t < NT; t++) acc[t] = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            int8x16_t w0, w1;
            load_block_tq2(q, b, &w0, &w1);
            float dw = f16_to_f32(sc[b]);
            for (int t = 0; t < NT; t++) {
                int32x4_t p = dot_block(w0, w1, xq + (size_t)t * cols + b * QBLOCK);
                acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), dw * xd[t * XD_ROW(nb) + b]);
            }
        }
        for (int t = 0; t < NT; t++) res[t] = row_d * vaddvq_f32(acc[t]);
        return;
    }
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    float32x4_t acc[4];
    for (int t = 0; t < NT; t++) acc[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        int8x16_t w0, w1;
        load_block(q, b, mode, &w0, &w1);
        float dw = f16_to_f32(sc[b]);
        for (int t = 0; t < NT; t++) {
            int32x4_t p = dot_block(w0, w1, xq + (size_t)t * cols + b * QBLOCK);
            acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(p), dw * xd[t * XD_ROW(nb) + b]);
        }
    }
    for (int t = 0; t < NT; t++) res[t] = vaddvq_f32(acc[t]);
}

void kq_dot_quant(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode) {
    switch (nt) {
    case 1: dot_n(row, nb, xq, xd, cols, res, mode, 1); break;
    case 2: dot_n(row, nb, xq, xd, cols, res, mode, 2); break;
    case 3: dot_n(row, nb, xq, xd, cols, res, mode, 3); break;
    default: dot_n(row, nb, xq, xd, cols, res, mode, 4); break;
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
/* Share the two activation vectors and one scale across four output rows.
   Each accumulator follows dot_n's SDOT lanes, block order and final reduction. */
void kq_dot_quant4(const uint8_t *row, size_t rb, int nb, int nt,
                   const int8_t *xq, const float *xd, int cols, float *out, int mode) {
    if (nt != 1 || mode != 0) {
        for (int r=0;r<4;r++)
            kq_dot_quant(row+r*rb,nb,nt,xq,xd,cols,out+r*nt,mode);
        return;
    }
    float32x4_t acc[4] = {0};
    int b=0;
    /* Widen four adjacent block scales in hardware instead of sixteen
       scattered table reads. Keep each row's FMA sequence unchanged. */
#if defined(VKLLM_ARM_Q8_VECTOR) || (defined(__APPLE__) && !defined(VKLLM_ARM_Q8_TABLE))
    for (;b+4<=nb;b+=4) {
        float32x4_t scales[4];
        float32x4_t xs=vld1q_f32(xd+b);
        for (int r=0;r<4;r++) {
            scales[r]=vmulq_f32(load_f16x4((const uint16_t *)(row+r*rb)+b),xs);
        }
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int k=0;k<4;k++) {
            const int8_t *x=xq+(size_t)(b+k)*QBLOCK;
            int8x16_t a=vld1q_s8(x), c=vld1q_s8(x+16);
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
            for (int r=0;r<4;r++) {
                const int8_t *w=(const int8_t *)(row+r*rb+2*(size_t)nb)+(size_t)(b+k)*QBLOCK;
                int32x4_t dot=vdotq_s32(vdupq_n_s32(0),vld1q_s8(w),a);
                dot=vdotq_s32(dot,vld1q_s8(w+16),c);
                acc[r]=vfmaq_n_f32(acc[r],vcvtq_f32_s32(dot),scales[r][k]);
            }
        }
    }
#endif
    for (;b<nb;b++) {
        const int8_t *x=xq+(size_t)b*QBLOCK;
        int8x16_t a=vld1q_s8(x), c=vld1q_s8(x+16);
        const float scale=xd[b];
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (int r=0;r<4;r++) {
            const uint8_t *base=row+r*rb;
            const int8_t *w=(const int8_t *)(base+2*(size_t)nb)+(size_t)b*QBLOCK;
            int32x4_t dot=vdotq_s32(vdupq_n_s32(0),vld1q_s8(w),a);
            dot=vdotq_s32(dot,vld1q_s8(w+16),c);
            float dw=f16_to_f32(((const uint16_t *)base)[b]);
            acc[r]=vfmaq_n_f32(acc[r],vcvtq_f32_s32(dot),dw*scale);
        }
    }
    for (int r=0;r<4;r++) out[r]=vaddvq_f32(acc[r]);
}
#endif

float dot_f32(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void axpy_f32(float *y, float a, const float *x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    for (; i < n; i++) y[i] += a * x[i];
}

/* Gated DeltaNet step (see kernels_x86.c), 32 value columns at a time: the 8+8+8
   accumulators fit in NEON's 32 registers. */
void gated_delta_step(float *S, const float *q, const float *k, const float *v,
                      float decay, float beta, float *out, int dk, int dv) {
    for (int j0 = 0; j0 < dv; j0 += 32) {
        int w = dv - j0 < 32 ? dv - j0 : 32;
        if (w == 32) {
            float32x4_t acc[8], delta[8], o[8];
            for (int c = 0; c < 8; c++) acc[c] = vdupq_n_f32(0);
            for (int i = 0; i < dk; i++) {
                const float *Si = S + (size_t)i * dv + j0;
                for (int c = 0; c < 8; c++) acc[c] = vfmaq_n_f32(acc[c], vld1q_f32(Si + 4 * c), k[i]);
            }
            for (int c = 0; c < 8; c++) {
                delta[c] = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j0 + 4 * c), vmulq_n_f32(acc[c], decay)), beta);
                o[c] = vdupq_n_f32(0);
            }
            for (int i = 0; i < dk; i++) {
                float *Si = S + (size_t)i * dv + j0;
                for (int c = 0; c < 8; c++) {
                    float32x4_t s = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(Si + 4 * c), decay), delta[c], k[i]);
                    vst1q_f32(Si + 4 * c, s);
                    o[c] = vfmaq_n_f32(o[c], s, q[i]);
                }
            }
            for (int c = 0; c < 8; c++) vst1q_f32(out + j0 + 4 * c, o[c]);
        } else {
            float kv[32], delta[32];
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

/* Task 4.7.2: fused DeltaNet state step. The NEON gated_delta_step already streams S in
   32-column passes with one lane per value column (the scalar order), so the fused entry point
   routes straight to it; same results as before on ARM builds. */
void deltanet_step_f32(float *S, int dk, int dv, float g, float beta,
                       const float *k, const float *v, const float *q, float *out) {
    gated_delta_step(S, q, k, v, g, beta, out, dk, dv);
}

void dot4_f32(const float *a, int stride, const float *x, int n, float *out) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), v);
        s1 = vfmaq_f32(s1, vld1q_f32(a + stride + i), v);
        s2 = vfmaq_f32(s2, vld1q_f32(a + 2 * stride + i), v);
        s3 = vfmaq_f32(s3, vld1q_f32(a + 3 * stride + i), v);
    }
    out[0] = vaddvq_f32(s0); out[1] = vaddvq_f32(s1); out[2] = vaddvq_f32(s2); out[3] = vaddvq_f32(s3);
    for (; i < n; i++)
        for (int k = 0; k < 4; k++) out[k] += a[k * stride + i] * x[i];
}

void dot4x3_f32(const float *a, int stride, const float *x, int xstride, int n, float *out, int ostride) {
    float32x4_t acc[4][3];
    for (int r = 0; r < 4; r++) for (int t = 0; t < 3; t++) acc[r][t] = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + xstride + i), x2 = vld1q_f32(x + 2 * xstride + i);
        for (int r = 0; r < 4; r++) {
            float32x4_t w = vld1q_f32(a + (size_t)r * stride + i);
            acc[r][0] = vfmaq_f32(acc[r][0], w, x0);
            acc[r][1] = vfmaq_f32(acc[r][1], w, x1);
            acc[r][2] = vfmaq_f32(acc[r][2], w, x2);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int t = 0; t < 3; t++) {
            float v = vaddvq_f32(acc[r][t]);
            for (int j = i; j < n; j++) v += a[(size_t)r * stride + j] * x[(size_t)t * xstride + j];
            out[t * ostride + r] = v;
        }
}

float dot_f32_f16(const float *a, const uint16_t *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), load_f16x4(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), load_f16x4(b + i + 4));
    }
    float r = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) r += a[i] * f16_to_f32(b[i]);
    return r;
}
void axpy_f16(float *y, float a, const uint16_t *x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), load_f16x4(x + i), a));
    for (; i < n; i++) y[i] += a * f16_to_f32(x[i]);
}
void store_f16(uint16_t *dst, const float *src, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    for (; i < n; i++) dst[i] = f32_to_f16(src[i]);
}
/* Two-step word scoring, rough pass: 4 blocks per step from two 16-byte loads; weights are
   used as 0..3 and the offset of 2 is taken off at the end with the activation block sums. */
void q2_dot(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    const uint8x16_t three = vdupq_n_u8(3);
    int nb4 = nb & ~3;
    for (int t = 0; t < nt; t++) {
        const int8_t *y = xq + (size_t)t * cols;
        const float *dx = xd + t * XD_ROW(nb), *xs = dx + nb;
        float32x4_t acc = vdupq_n_f32(0), cor = vdupq_n_f32(0);
        int b = 0;
        for (; b < nb4; b += 4) {
            uint8x16_t g0 = vld1q_u8(q + b * 8), g1 = vld1q_u8(q + b * 8 + 16);
            const int8_t *yb = y + b * QBLOCK;
            int32x4_t s0 = dot_block(vreinterpretq_s8_u8(vandq_u8(g0, three)), vreinterpretq_s8_u8(vandq_u8(g1, three)), yb);
            int32x4_t s1 = dot_block(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(g0, 2), three)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(g1, 2), three)), yb + QBLOCK);
            int32x4_t s2 = dot_block(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(g0, 4), three)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(g1, 4), three)), yb + 2 * QBLOCK);
            int32x4_t s3 = dot_block(vreinterpretq_s8_u8(vshrq_n_u8(g0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(g1, 6)), yb + 3 * QBLOCK);
            int32x4_t s = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            float32x4_t dw = load_f16x4(sc + b);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(s), vmulq_f32(dw, vld1q_f32(dx + b)));
            cor = vfmaq_f32(cor, vmulq_f32(dw, vld1q_f32(dx + b)), vld1q_f32(xs + b));
        }
        float r = vaddvq_f32(vfmsq_n_f32(acc, cor, 2.0f));
        for (; b < nb; b++) {   /* leftover blocks: signed weights, no offset to take off */
            int8x16_t w0, w1;
            load_block(q, b, 2, &w0, &w1);
            r += f16_to_f32(sc[b]) * dx[b] * (float)vaddvq_s32(dot_block(w0, w1, y + b * QBLOCK));
        }
        res[t] = r;
    }
}
/* 4 contiguous Q2 rows at once (Task 4.7.3): the NEON fallback runs the q2_dot above once per
   row, so the four outputs are bit-identical to 4 x q2_dot. res[i * nt + t] = dot(Q2 row i, x_t). */
void q2_dot4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    for (int i = 0; i < 4; i++)
        q2_dot(row + i * row_bytes, nb, nt, xq, xd, cols, res + i * nt);
}

/* Weight row -> Q2 (the 2-bit table for two-step word scoring). Per block, three scales are
   tried (the largest value maps to -2, -1.75 or -1.5) and the one with the smallest squared
   error is kept. */
void quantize_row_q2(const float *x, int n, uint8_t *out) {
    int nb = n / QBLOCK;
    uint16_t *sc = (uint16_t *)out;
    uint8_t *q = out + (size_t)nb * 2;
    memset(q, 0, (size_t)(nb + 3) / 4 * 32);
    const float32x4_t lo = vdupq_n_f32(-2.0f), hi = vdupq_n_f32(1.0f), half = vdupq_n_f32(0.5f);
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * QBLOCK;
        float32x4_t v[8];
        for (int i = 0; i < 8; i++) v[i] = vld1q_f32(xb + 4 * i);
        /* the value with the largest magnitude (keeping its sign) */
        float32x4_t vmax = v[0], vmin = v[0];
        for (int i = 1; i < 8; i++) { vmax = vmaxq_f32(vmax, v[i]); vmin = vminq_f32(vmin, v[i]); }
        float pmax = vmaxvq_f32(vmax), nmin = vminvq_f32(vmin), mx = -nmin > pmax ? nmin : pmax;
        /* the three scales, rounded to fp16 as stored, and their inverses, in one go */
        static const float inv_c[4] = {-0.5f, -1.0f / 1.75f, -1.0f / 1.5f, 1.0f};
        float32x4_t d4 = vcvt_f32_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(inv_c), mx)));
        float dd[4], idd[4];
        vst1q_f32(dd, d4);
        vst1q_f32(idd, vdivq_f32(vdupq_n_f32(1.0f), d4));
        float best_d = 0, best_err = -1;
        for (int c = 0; c < 3 && mx != 0; c++) {
            float d = dd[c];
            float32x4_t vid = vdupq_n_f32(idd[c]), acc = vdupq_n_f32(0);
            for (int i = 0; i < 8; i++) {
                float32x4_t k = vminq_f32(vmaxq_f32(vrndmq_f32(vfmaq_f32(half, v[i], vid)), lo), hi);
                float32x4_t e = vsubq_f32(vmulq_n_f32(k, d), v[i]);
                acc = vfmaq_f32(acc, e, e);
            }
            float err = vaddvq_f32(acc);
            if (best_err < 0 || err < best_err) { best_err = err; best_d = d; }
        }
        sc[b] = f32_to_f16(best_d);
        float32x4_t vid = vdupq_n_f32(best_d != 0 ? 1.0f / best_d : 0.0f), two = vdupq_n_f32(2.0f);
        int16x8_t h[4];
        for (int i = 0; i < 4; i++) {
            int32x4_t a = vcvtq_s32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vrndmq_f32(vfmaq_f32(half, v[2 * i], vid)), lo), hi), two));
            int32x4_t c = vcvtq_s32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vrndmq_f32(vfmaq_f32(half, v[2 * i + 1], vid)), lo), hi), two));
            h[i] = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
        }
        int8x16_t sh = vdupq_n_s8((int8_t)(2 * (b & 3)));
        uint8x16_t p0 = vshlq_u8(vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1]))), sh);
        uint8x16_t p1 = vshlq_u8(vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(h[2]), vmovn_s16(h[3]))), sh);
        uint8_t *g = q + (b >> 2) * 32;
        vst1q_u8(g, vorrq_u8(vld1q_u8(g), p0));
        vst1q_u8(g + 16, vorrq_u8(vld1q_u8(g + 16), p1));
    }
}

/* Input skipping, column pass (see cols_accum): 4 columns at a time, so each part of y is
   loaded and stored once per 4 columns; the scales are converted 4 at a time, already
   multiplied by the coefficients. mode 0 = Q8, 1 = Q4. */
void kq_cols_accum(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1, int mode) {
    enum { CB = 64 };
    if (nt > 8) {
        kq_cols_accum(W, idx, n, c, cs, 8, y, ys, b0, b1, mode);
        kq_cols_accum(W, idx, n, c + 8 * cs, cs, nt - 8, y + (size_t)8 * ys, ys, b0, b1, mode);
        return;
    }
    int nb = W->cols / QBLOCK;
    size_t rb = W->row_bytes, vb = mode ? 16 : QBLOCK;
    float cd[8][4][CB];
    for (int i0 = 0; i0 < n; i0 += 4) {
        const uint8_t *row[4];
        float cf[8][4];
        for (int k = 0; k < 4; k++) {   /* a short last group repeats column 0 with coefficient 0 */
            int ok = i0 + k < n;
            row[k] = W->data + (size_t)idx[ok ? i0 + k : i0] * rb;
            for (int t = 0; t < nt; t++) cf[t][k] = ok ? c[t * cs + i0 + k] : 0.0f;
        }
        if (i0 + 4 < n)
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
                for (; b + 4 <= nc; b += 4) {
                    float32x4_t d = load_f16x4(sc + b);
                    for (int t = 0; t < nt; t++) vst1q_f32(&cd[t][k][b], vmulq_n_f32(d, cf[t][k]));
                }
                for (; b < nc; b++)
                    for (int t = 0; t < nt; t++) cd[t][k][b] = cf[t][k] * f16_to_f32(sc[b]);
            }
            for (int b = bc; b < be; b++) {
                if (nt == 1) {   /* one word: the sums stay in registers for 4 columns */
                    float *yb = y + (size_t)b * QBLOCK;
                    float32x4_t a[8];
                    for (int j = 0; j < 8; j++) a[j] = vld1q_f32(yb + 4 * j);
                    for (int k = 0; k < 4; k++) {
                        int8x16_t w0, w1;
                        load_block(row[k] + (size_t)nb * 2, b, mode, &w0, &w1);
                        float s = cd[0][k][b - bc];
                        int16x8_t h[4] = {vmovl_s8(vget_low_s8(w0)), vmovl_s8(vget_high_s8(w0)), vmovl_s8(vget_low_s8(w1)), vmovl_s8(vget_high_s8(w1))};
                        for (int j = 0; j < 4; j++) {
                            a[2 * j] = vfmaq_n_f32(a[2 * j], vcvtq_f32_s32(vmovl_s16(vget_low_s16(h[j]))), s);
                            a[2 * j + 1] = vfmaq_n_f32(a[2 * j + 1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(h[j]))), s);
                        }
                    }
                    for (int j = 0; j < 8; j++) vst1q_f32(yb + 4 * j, a[j]);
                } else {         /* several words: unpack one column, add it to each word's sums */
                    for (int k = 0; k < 4; k++) {
                        int8x16_t w0, w1;
                        load_block(row[k] + (size_t)nb * 2, b, mode, &w0, &w1);
                        float32x4_t w[8];
                        int16x8_t h[4] = {vmovl_s8(vget_low_s8(w0)), vmovl_s8(vget_high_s8(w0)), vmovl_s8(vget_low_s8(w1)), vmovl_s8(vget_high_s8(w1))};
                        for (int j = 0; j < 4; j++) {
                            w[2 * j] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h[j])));
                            w[2 * j + 1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h[j])));
                        }
                        for (int t = 0; t < nt; t++) {
                            float *yb = y + (size_t)t * ys + (size_t)b * QBLOCK;
                            float s = cd[t][k][b - bc];
                            for (int j = 0; j < 8; j++) vst1q_f32(yb + 4 * j, vfmaq_n_f32(vld1q_f32(yb + 4 * j), w[j], s));
                        }
                    }
                }
            }
        }
    }
}

#endif
