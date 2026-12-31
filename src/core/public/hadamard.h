/* Deterministic Rademacher + Fast Walsh-Hadamard outlier rotation (P2.2 / P2.3).
   Header-only in core/ so CLI converters, CPU runtime, and Vulkan backend share
   exact bit-compatible sign hashes and orthogonal transforms:
     R(u) = H_B * diag(s) * u   with  R^T * R = I,  so  <R(w), R(x)> = <w, x>. */
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

enum {
    HAD_BIT_ATTN_IN    = 1u << 0, /* standard attention {q, k, v, attn_gate} */
    HAD_BIT_ATTN_OUT   = 1u << 1, /* o_proj / DeltaNet out_proj / Inkling wo */
    HAD_BIT_MLP_IN     = 1u << 2, /* dense {mlp_gate, mlp_up} */
    HAD_BIT_MLP_DOWN   = 1u << 3, /* dense mlp_down */
    HAD_BIT_SH_IN      = 1u << 4, /* shared expert {sh_gate, sh_up} */
    HAD_BIT_SH_DOWN    = 1u << 5, /* shared expert sh_down */
    HAD_BIT_EX_HOT_GU  = 1u << 6, /* hot routed ex_gate_up */
    HAD_BIT_EX_HOT_DN  = 1u << 7, /* hot routed ex_down */
    HAD_BIT_EX_COLD_GU = 1u << 8, /* cold routed ex_cold_gu (--slim-moe) */
    HAD_BIT_EX_COLD_DN = 1u << 9  /* cold routed ex_cold_dn (--slim-moe) */
};

#define HAD_DEFAULT_SEED  0x564B4844u /* "VKHD" */
#define HAD_DEFAULT_BLOCK 64

static inline int had_valid_block(int block) {
    return block == 32 || block == 64 || block == 128 || block == 256;
}

static inline float had_scale_for_block(int block) {
    switch (block) {
    case 32:  return 0.17677669529663689f; /* 1 / sqrt(32) */
    case 64:  return 0.125f;               /* 1 / sqrt(64), exact in IEEE-754 */
    case 128: return 0.08838834764831845f; /* 1 / sqrt(128) */
    case 256: return 0.0625f;              /* 1 / sqrt(256), exact in IEEE-754 */
    default:  return 1.0f / sqrtf((float)block);
    }
}

static inline uint32_t had_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline uint32_t had_role_seed(uint32_t base_seed, int layer, uint32_t role_bit) {
    return had_mix32(base_seed ^ ((uint32_t)layer * 0x9e3779b9u) ^ (role_bit * 0x85ebca6bu));
}

static inline float had_sign_at(uint32_t rseed, int col) {
    uint32_t w = had_mix32(rseed ^ (uint32_t)(col >> 5));
    return ((w >> (col & 31)) & 1u) ? -1.0f : 1.0f;
}

static inline void had_fwht_scalar(float *v, int block) {
    for (int st = 1; st < block; st <<= 1) {
        int step = st << 1;
        for (int i = 0; i < block; i += step) {
            for (int j = 0; j < st; j++) {
                float a = v[i + j];
                float b = v[i + j + st];
                v[i + j] = a + b;
                v[i + j + st] = a - b;
            }
        }
    }
}

#if defined(__AVX2__)
static inline __m256 had_sign_mask8(uint32_t word, int shift) {
    uint32_t bits = (word >> shift) & 0xffu;
    uint32_t m[8];
    for (int i = 0; i < 8; i++) m[i] = ((bits >> i) & 1u) ? 0x80000000u : 0u;
    return _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)m));
}

static inline __m256 had_butterfly8_avx2(__m256 v) {
    /* Stage 0: stride 1 within 128-bit lanes */
    __m256 lo = _mm256_moveldup_ps(v);
    __m256 hi = _mm256_movehdup_ps(v);
    __m256 s0_add = _mm256_add_ps(lo, hi);
    __m256 s0_sub = _mm256_sub_ps(lo, hi);
    v = _mm256_blend_ps(s0_add, s0_sub, 0xaa);
    /* Stage 1: stride 2 within 128-bit lanes */
    __m256 p01 = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 p23 = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s1_add = _mm256_add_ps(p01, p23);
    __m256 s1_sub = _mm256_sub_ps(p01, p23);
    v = _mm256_blend_ps(s1_add, s1_sub, 0xcc);
    /* Stage 2: stride 4 across 128-bit lanes */
    __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
    __m256 s2_add = _mm256_add_ps(v, sw);
    __m256 s2_sub = _mm256_sub_ps(sw, v);
    return _mm256_blend_ps(s2_add, s2_sub, 0xf0);
}

static inline void had64_block_avx2(float *v, uint32_t w0, uint32_t w1) {
    __m256 x0 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v +  0), had_sign_mask8(w0,  0)));
    __m256 x1 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v +  8), had_sign_mask8(w0,  8)));
    __m256 x2 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 16), had_sign_mask8(w0, 16)));
    __m256 x3 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 24), had_sign_mask8(w0, 24)));
    __m256 x4 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 32), had_sign_mask8(w1,  0)));
    __m256 x5 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 40), had_sign_mask8(w1,  8)));
    __m256 x6 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 48), had_sign_mask8(w1, 16)));
    __m256 x7 = had_butterfly8_avx2(_mm256_xor_ps(_mm256_loadu_ps(v + 56), had_sign_mask8(w1, 24)));
    /* Stage 3: stride 8 */
    __m256 a0 = _mm256_add_ps(x0, x1), a1 = _mm256_sub_ps(x0, x1);
    __m256 a2 = _mm256_add_ps(x2, x3), a3 = _mm256_sub_ps(x2, x3);
    __m256 a4 = _mm256_add_ps(x4, x5), a5 = _mm256_sub_ps(x4, x5);
    __m256 a6 = _mm256_add_ps(x6, x7), a7 = _mm256_sub_ps(x6, x7);
    /* Stage 4: stride 16 */
    __m256 b0 = _mm256_add_ps(a0, a2), b2 = _mm256_sub_ps(a0, a2);
    __m256 b1 = _mm256_add_ps(a1, a3), b3 = _mm256_sub_ps(a1, a3);
    __m256 b4 = _mm256_add_ps(a4, a6), b6 = _mm256_sub_ps(a4, a6);
    __m256 b5 = _mm256_add_ps(a5, a7), b7 = _mm256_sub_ps(a5, a7);
    /* Stage 5: stride 32 + exact * 0.125f scale */
    const __m256 sc = _mm256_set1_ps(0.125f);
    _mm256_storeu_ps(v +  0, _mm256_mul_ps(_mm256_add_ps(b0, b4), sc));
    _mm256_storeu_ps(v +  8, _mm256_mul_ps(_mm256_add_ps(b1, b5), sc));
    _mm256_storeu_ps(v + 16, _mm256_mul_ps(_mm256_add_ps(b2, b6), sc));
    _mm256_storeu_ps(v + 24, _mm256_mul_ps(_mm256_add_ps(b3, b7), sc));
    _mm256_storeu_ps(v + 32, _mm256_mul_ps(_mm256_sub_ps(b0, b4), sc));
    _mm256_storeu_ps(v + 40, _mm256_mul_ps(_mm256_sub_ps(b1, b5), sc));
    _mm256_storeu_ps(v + 48, _mm256_mul_ps(_mm256_sub_ps(b2, b6), sc));
    _mm256_storeu_ps(v + 56, _mm256_mul_ps(_mm256_sub_ps(b3, b7), sc));
}
#elif defined(__aarch64__) || defined(_M_ARM64)
static inline void had_fwht_neon(float *v, int block, float sc) {
    /* Stages 0..1 on 4-wide vectors */
    for (int i = 0; i < block; i += 4) {
        float a0 = v[i + 0], a1 = v[i + 1], a2 = v[i + 2], a3 = v[i + 3];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        v[i + 0] = b0 + b2;
        v[i + 1] = b1 + b3;
        v[i + 2] = b0 - b2;
        v[i + 3] = b1 - b3;
    }
    for (int st = 4; st < block; st <<= 1) {
        int step = st << 1;
        for (int i = 0; i < block; i += step) {
            for (int j = 0; j < st; j += 4) {
                float32x4_t a = vld1q_f32(v + i + j);
                float32x4_t b = vld1q_f32(v + i + j + st);
                vst1q_f32(v + i + j, vaddq_f32(a, b));
                vst1q_f32(v + i + j + st, vsubq_f32(a, b));
            }
        }
    }
    float32x4_t vsc = vdupq_n_f32(sc);
    for (int i = 0; i < block; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vsc));
}
#endif

/* Forward transform R(u) = H_B * diag(s) * u in place on one row. */
static inline void had_transform_row(float *row, int cols, int block, uint32_t rseed) {
    if (!row || cols <= 0 || !had_valid_block(block) || (cols % block) != 0) return;
#if defined(__AVX2__)
    if (block == 64) {
        for (int c = 0; c < cols; c += 64) {
            uint32_t w0 = had_mix32(rseed ^ (uint32_t)(c >> 5));
            uint32_t w1 = had_mix32(rseed ^ (uint32_t)((c >> 5) + 1));
            had64_block_avx2(row + c, w0, w1);
        }
        return;
    }
#endif
    const float sc = had_scale_for_block(block);
    for (int c = 0; c < cols; c += block) {
        float *v = row + c;
        for (int j = 0; j < block; j += 32) {
            uint32_t w = had_mix32(rseed ^ (uint32_t)((c + j) >> 5));
            for (int k = 0; k < 32; k++) {
                if ((w >> k) & 1u) v[j + k] = -v[j + k];
            }
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        had_fwht_neon(v, block, sc);
#else
        had_fwht_scalar(v, block);
        for (int j = 0; j < block; j++) v[j] *= sc;
#endif
    }
}

/* Inverse transform R^T(u) = diag(s) * H_B * u in place on one row (for self-tests). */
static inline void had_inverse_row(float *row, int cols, int block, uint32_t rseed) {
    if (!row || cols <= 0 || !had_valid_block(block) || (cols % block) != 0) return;
    const float sc = had_scale_for_block(block);
    for (int c = 0; c < cols; c += block) {
        float *v = row + c;
        had_fwht_scalar(v, block);
        for (int j = 0; j < block; j += 32) {
            uint32_t w = had_mix32(rseed ^ (uint32_t)((c + j) >> 5));
            for (int k = 0; k < 32; k++) {
                float val = v[j + k] * sc;
                v[j + k] = ((w >> k) & 1u) ? -val : val;
            }
        }
    }
}

static inline void had_transform_rows(float *x, int rows, int cols, int stride, int block, uint32_t rseed) {
    if (!x || rows <= 0 || cols <= 0 || !had_valid_block(block) || (cols % block) != 0) return;
    for (int r = 0; r < rows; r++) had_transform_row(x + (size_t)r * (size_t)stride, cols, block, rseed);
}
