/* Native WT_EXL3 (Hadamard mul1 tail-biting trellis) & MXFP4 helpers (P3.1 / P3.2).
 * Placed in core/public/ so CLI converters, CPU kernels, Vulkan backend, and runtime
 * share bit-exact decode, FWHT_128, canonical humming unrotation, and IQ2_XXS embed decode. */
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "core/public/weight_layout.h"

/* Exact IEEE-754 binary16 -> binary32 conversion (matches GLSL unpackHalf2x16 bit-for-bit). */
static inline float exl3_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)(h & 0x3FFu);
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline uint16_t exl3_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    uint32_t s = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
}

/* Procedural EXL3 mul1 codebook (0 B LUT):
 * x = s * 0x83DCD12D; bs = byte_sum(x); val = fp16(bs + 0x6400) * fp16(0x1EEE) + fp16(0xC931). */
static inline float exl3_mul1_scalar(uint16_t s) {
    uint32_t x = (uint32_t)s * 0x83DCD12Du;
    uint32_t bs = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
    /* fp16(0x1EEE) = 0.002910614013671875f, fp16(0xC931) = -10.3828125f? Use exact bit decode! */
    float a = exl3_f16_to_f32((uint16_t)(bs + 0x6400u));
    float b = exl3_f16_to_f32(0x1EEEu);
    float c = exl3_f16_to_f32(0xC931u);
    return a * b + c;
}

/* Decode one pair of weights (w0, w1) from 16-bit trellis state s. */
static inline void exl3_mul1_pair(uint16_t s, float *w0, float *w1) {
    *w0 = exl3_mul1_scalar(s);
    *w1 = exl3_mul1_scalar((uint16_t)((uint32_t)s * 0x517Cu + 0x9E37u));
}

/* Extract a 16-bit window from a circular bit-ring of nbits = 128 * k2 bits (4 * k2 uint32 words). */
static inline uint16_t exl3_ring16(const uint32_t *words, int nwords, int bit_pos) {
    int nbits = nwords * 32;
    int bp = bit_pos % nbits;
    if (bp < 0) bp += nbits;
    int wi = bp >> 5;
    int sh = bp & 31;
    uint32_t lo = words[wi] >> sh;
    if (sh > 16) {
        uint32_t hi = words[(wi + 1 < nwords) ? (wi + 1) : 0];
        lo |= hi << (32 - sh);
    }
    return (uint16_t)(lo & 0xFFFFu);
}

/* Orthogonal 128-point Fast Walsh-Hadamard Transform: v = H_128 * v / sqrt(128). */
static inline void exl3_fwht128(float *v) {
    for (int st = 1; st < 128; st <<= 1) {
        int step = st << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < st; j++) {
                float a = v[i + j];
                float b = v[i + j + st];
                v[i + j] = a + b;
                v[i + j + st] = a - b;
            }
        }
    }
    const float sc = 0.08838834764831845f; /* 1 / sqrt(128) */
    for (int i = 0; i < 128; i++) v[i] *= sc;
}

/* Decode one 128 x 256 tile-block (128 tiles of 16x16 = 8 row-tiles x 16 col-tiles) into W_rot[128][256].
 * Tile order inside block kb_i: tile_idx = rt * 16 + ct (rt = 0..7, ct = 0..15).
 * Each 16x16 tile stores 4*k2 uint32 words; step p=0..127 decodes (row=p>>3, col=(p&7)*2 .. +1). */
static inline void exl3_decode_block_rot(const uint32_t *blk_words, int k2, float *out_128x256) {
    int nwords = 4 * k2;
    for (int rt = 0; rt < 8; rt++) {
        for (int ct = 0; ct < 16; ct++) {
            const uint32_t *tw = blk_words + (size_t)(rt * 16 + ct) * (size_t)nwords;
            for (int p = 0; p < 128; p++) {
                uint16_t st = exl3_ring16(tw, nwords, p * k2);
                float v0, v1;
                exl3_mul1_pair(st, &v0, &v1);
                int r = rt * 16 + (p >> 3);
                int c = ct * 16 + ((p & 7) << 1);
                out_128x256[r * 256 + c + 0] = v0;
                out_128x256[r * 256 + c + 1] = v1;
            }
        }
    }
}

/* Dequantize one full 128-row WT_EXL3 strip into dense FP32 out[128 * cols].
 * strip layout: [128 x fp16 sv][kb blocks of 128 * 4 * k2 u32 words]. */
static inline void exl3_dequant_strip_f32(const uint8_t *strip, int cols, int k2,
                                          const uint16_t *su, float *out_128xcols) {
    const uint16_t *sv = (const uint16_t *)strip;
    const uint32_t *payload = (const uint32_t *)(strip + 256u);
    int kb = cols / 256;
    size_t blk_words = (size_t)128 * (size_t)(4 * k2);
    float tile_rot[128 * 256];
    /* Decode each 128x256 block in Hadamard space, apply right FWHT_128 on cols, then left FWHT_128 on rows. */
    for (int b = 0; b < kb; b++) {
        exl3_decode_block_rot(payload + (size_t)b * blk_words, k2, tile_rot);
        for (int r = 0; r < 128; r++) {
            float *row = tile_rot + r * 256;
            exl3_fwht128(row);
            exl3_fwht128(row + 128);
            float *dst = out_128xcols + (size_t)r * (size_t)cols + (size_t)b * 256u;
            for (int c = 0; c < 256; c++) {
                float sc_u = su ? exl3_f16_to_f32(su[b * 256 + c]) : 1.0f;
                dst[c] = row[c] * sc_u;
            }
        }
    }
    /* Apply left FWHT_128 down every column + output row scale sv[r]. */
    float colbuf[128];
    for (int c = 0; c < cols; c++) {
        for (int r = 0; r < 128; r++) colbuf[r] = out_128xcols[(size_t)r * (size_t)cols + (size_t)c];
        exl3_fwht128(colbuf);
        for (int r = 0; r < 128; r++)
            out_128xcols[(size_t)r * (size_t)cols + (size_t)c] = colbuf[r] * exl3_f16_to_f32(sv[r]);
    }
}

/* Fast strip GEMV/GEMM in Hadamard domain (zero full-matrix materialization):
 * xh[t][0..cols-1] is already pre-transformed: FWHT_128(x[t] * su).
 * Computes y[t][s*128 .. s*128+127] = sv * FWHT_128(W_strip_rot * xh[t]). */
static inline void exl3_strip_gemv_xh(const uint8_t *strip, int cols, int k2, int nt,
                                      const float *xh, int xh_stride, float *y_strip, int y_stride) {
    const uint16_t *sv = (const uint16_t *)strip;
    const uint32_t *payload = (const uint32_t *)(strip + 256u);
    int kb = cols / 256;
    int nwords = 4 * k2;
    size_t blk_words = (size_t)128 * (size_t)nwords;
    float svf[128];
    for (int r = 0; r < 128; r++) svf[r] = exl3_f16_to_f32(sv[r]);

    for (int t = 0; t < nt; t++) {
        const float *xt = xh + (size_t)t * (size_t)xh_stride;
        float acc[128];
        memset(acc, 0, sizeof acc);
        for (int b = 0; b < kb; b++) {
            const uint32_t *bw = payload + (size_t)b * blk_words;
            const float *xb = xt + (size_t)b * 256u;
            for (int rt = 0; rt < 8; rt++) {
                float *ar = acc + rt * 16;
                for (int ct = 0; ct < 16; ct++) {
                    const uint32_t *tw = bw + (size_t)(rt * 16 + ct) * (size_t)nwords;
                    const float *xc = xb + ct * 16;
                    for (int p = 0; p < 128; p++) {
                        uint16_t st = exl3_ring16(tw, nwords, p * k2);
                        float v0, v1;
                        exl3_mul1_pair(st, &v0, &v1);
                        int r = p >> 3;
                        int c = (p & 7) << 1;
                        ar[r] += v0 * xc[c] + v1 * xc[c + 1];
                    }
                }
            }
        }
        exl3_fwht128(acc);
        float *yt = y_strip + (size_t)t * (size_t)y_stride;
        for (int r = 0; r < 128; r++) yt[r] = acc[r] * svf[r];
    }
}

/* Greedy tail-biting trellis encoder for one 128xcols FP32 strip -> WT_EXL3 strip (used by
 * self-tests and synthetic Ora EXL3 checkpoint verification). */
static inline void exl3_encode_strip_f32(const float *w_128xcols, int cols, int k2,
                                         const uint16_t *su, uint8_t *dst_strip) {
    uint16_t *sv = (uint16_t *)dst_strip;
    uint32_t *payload = (uint32_t *)(dst_strip + 256u);
    int kb = cols / 256;
    int nwords = 4 * k2;
    size_t blk_words = (size_t)128 * (size_t)nwords;
    memset(payload, 0, (size_t)kb * blk_words * sizeof(uint32_t));

    /* Compute row scales sv[r] so rotated strip has unit RMS (~1.0), matching mul1 Gaussian range. */
    float *rot = (float *)malloc((size_t)128 * (size_t)cols * sizeof(float));
    if (!rot) { memset(dst_strip, 0, 256u); return; }
    for (int r = 0; r < 128; r++) {
        double ss = 0.0;
        const float *src = w_128xcols + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) {
            float sc_u = su ? exl3_f16_to_f32(su[c]) : 1.0f;
            float inv_u = fabsf(sc_u) > 1e-8f ? (1.0f / sc_u) : 1.0f;
            float v = src[c] * inv_u;
            rot[(size_t)r * (size_t)cols + (size_t)c] = v;
            ss += (double)v * (double)v;
        }
        float rms = (float)sqrt(ss / (double)cols);
        if (rms < 1e-7f) rms = 1e-7f;
        sv[r] = exl3_f32_to_f16(rms);
        float inv_v = 1.0f / exl3_f16_to_f32(sv[r]);
        for (int c = 0; c < cols; c++) rot[(size_t)r * (size_t)cols + (size_t)c] *= inv_v;
    }
    /* Apply left FWHT_128 on cols, then right FWHT_128 on 128-col chunks. */
    float colbuf[128];
    for (int c = 0; c < cols; c++) {
        for (int r = 0; r < 128; r++) colbuf[r] = rot[(size_t)r * (size_t)cols + (size_t)c];
        exl3_fwht128(colbuf);
        for (int r = 0; r < 128; r++) rot[(size_t)r * (size_t)cols + (size_t)c] = colbuf[r];
    }
    for (int r = 0; r < 128; r++) {
        for (int c = 0; c < cols; c += 128) exl3_fwht128(rot + (size_t)r * (size_t)cols + (size_t)c);
    }

    uint32_t mask = (1u << k2) - 1u;
    for (int b = 0; b < kb; b++) {
        uint32_t *bw = payload + (size_t)b * blk_words;
        for (int rt = 0; rt < 8; rt++) {
            for (int ct = 0; ct < 16; ct++) {
                uint32_t *tw = bw + (size_t)(rt * 16 + ct) * (size_t)nwords;
                uint32_t state = 0u;
                for (int p = 0; p < 128; p++) {
                    int r = rt * 16 + (p >> 3);
                    int c = b * 256 + ct * 16 + ((p & 7) << 1);
                    float t0 = rot[(size_t)r * (size_t)cols + (size_t)c + 0];
                    float t1 = rot[(size_t)r * (size_t)cols + (size_t)c + 1];
                    uint32_t best_q = 0u;
                    float best_err = 1e30f;
                    uint32_t base_st = (state >> k2) & 0xFFFFu;
                    for (uint32_t q = 0; q <= mask; q++) {
                        uint16_t cand = (uint16_t)((base_st | (q << (16 - k2))) & 0xFFFFu);
                        float v0, v1;
                        exl3_mul1_pair(cand, &v0, &v1);
                        float e = (v0 - t0) * (v0 - t0) + (v1 - t1) * (v1 - t1);
                        if (e < best_err) { best_err = e; best_q = q; }
                    }
                    state = (base_st | (best_q << (16 - k2))) & 0xFFFFu;
                    /* Write best_q into bits [p*k2 .. (p+1)*k2) */
                    int bp = (p * k2 + (16 - k2)) % (nwords * 32);
                    for (int bi = 0; bi < k2; bi++) {
                        if ((best_q >> bi) & 1u) {
                            int pos = (bp + bi) % (nwords * 32);
                            tw[pos >> 5] |= (1u << (pos & 31));
                        }
                    }
                }
            }
        }
    }
    free(rot);
}

/* Unrotate Ora canonical humming 2D I32 trellis tensor [K/16, (N*k2)/4] -> vkllm strip-major WT_EXL3.
 * Both Ora canonical exact wire and vkllm strip layout have identical byte size (128 * row_bytes per strip). */
static inline void exl3_canonical_humming_to_strip(const uint32_t *humming_i32, int rows, int cols, int k2,
                                                   const uint16_t *sv_all, uint8_t *dst_all) {
    int n_strips = rows / 128;
    int kb = cols / 256;
    int nwords = 4 * k2;
    size_t row_bytes = exl3_row_bytes(cols, k2);
    size_t strip_bytes = 128u * row_bytes;
    int stride_k = (rows * k2) / 4; /* uint32 words per 16-col K-row in canonical [K/16, (N*k2)/4] */
    for (int s = 0; s < n_strips; s++) {
        uint8_t *dst = dst_all + (size_t)s * strip_bytes;
        memcpy(dst, sv_all + (size_t)s * 128u, 256u);
        uint32_t *payload = (uint32_t *)(dst + 256u);
        for (int b = 0; b < kb; b++) {
            uint32_t *bw = payload + (size_t)b * (size_t)(128 * nwords);
            for (int rt = 0; rt < 8; rt++) {
                int nr_tile = s * 8 + rt;
                for (int ct = 0; ct < 16; ct++) {
                    int kr_tile = b * 16 + ct;
                    const uint32_t *src = humming_i32 + (size_t)kr_tile * (size_t)stride_k + (size_t)nr_tile * (size_t)nwords;
                    uint32_t *tw = bw + (size_t)(rt * 16 + ct) * (size_t)nwords;
                    memcpy(tw, src, (size_t)nwords * sizeof(uint32_t));
                }
            }
        }
    }
}

/* MXFP4 (OCP Microscaling FP4, P3.2): 17 bytes per 32 weights = [1B UE8M0][16B E2M1 nibbles].
 * E2M1 magnitude table: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign. */
static const float MXFP4_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float mxfp4_ue8m0_to_f32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    if (u == 0u) return ldexpf(1.0f, -127);
    uint32_t bits = (uint32_t)u << 23;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline uint8_t mxfp4_f32_to_ue8m0(float amax) {
    if (!(amax > 0.0f)) return 0u;
    int exp2_v = 0;
    float m = frexpf(amax / 6.0f, &exp2_v);
    int e = (m > 0.5f) ? exp2_v : (exp2_v - 1);
    int u = e + 127;
    if (u < 1) u = 1;
    if (u > 254) u = 254;
    return (uint8_t)u;
}

static inline uint8_t mxfp4_quant_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return sign | code;
}

static inline void mxfp4_quantize_row_f32(const float *src, int cols, uint8_t *dst) {
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        uint8_t *out = dst + (size_t)b * 17u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        uint8_t u = mxfp4_f32_to_ue8m0(amax);
        float sc = mxfp4_ue8m0_to_f32(u);
        float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        out[0] = u;
        for (int j = 0; j < 16; j++) {
            uint8_t lo = mxfp4_quant_nibble(x[j] * inv);
            uint8_t hi = mxfp4_quant_nibble(x[j + 16] * inv);
            out[1 + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static inline void mxfp4_dequant_row_f32(const uint8_t *row, int cols, float *out) {
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = row + (size_t)b * 17u;
        float sc = mxfp4_ue8m0_to_f32(bp[0]);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = bp[1 + j];
            out[b * 32 + j]      = sc * MXFP4_E2M1[byte & 15u];
            out[b * 32 + 16 + j] = sc * MXFP4_E2M1[byte >> 4];
        }
    }
}
