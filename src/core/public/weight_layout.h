/* Wire type IDs and read-only matrix descriptions shared by readers,
   planners and executors. A QMat borrows storage. Validate the file type
   and block geometry before calling the legacy row-size helpers. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { WT_F32 = 0, WT_Q8 = 1, WT_Q4 = 2, WT_I64 = 3, WT_F16 = 4, WT_Q2 = 5, WT_Q3 = 6, WT_Q2A = 7, WT_IQ4NL = 8, WT_KF4 = 9, WT_Q8A64 = 10, WT_TQ2 = 11, WT_EXL3 = 12, WT_MXFP4 = 13 };   /* F16: vision encoder; Q2: quick word scores; Q3, Q2A: routed experts; KF4: 16-level non-uniform grid; TQ2: 1.58-bit ternary; EXL3: Hadamard mul1 trellis (Muse-Glimmer); MXFP4: block-32 UE8M0+E2M1 (NemoChonk) */
static inline int weight_is_q8(int type) { return type == WT_Q8 || type == WT_Q8A64; }
#define Q8A64_BLOCK 64
#define QBLOCK 32   /* weights share one scale per 32 values */
/* Runtime-only direct GGUF types. Never accepted in the native directory. */
enum { WT_GG_Q4_K=50, WT_GG_Q6_K=51 };

/* A weight matrix. Quantized rows are stored as [scales (f16, one per 32)] [packed values].
   Q8: one signed byte per weight. Q4: two weights per byte (low nibble = weight j,
   high nibble = weight j+16 of the block), stored as value+8.
   Q2 (built in memory, never stored in files): the values come in groups of 4 blocks, 32
   bytes per group (the last group may be partial): byte i of group g holds weight i of block
   4g+k in bits 2k..2k+1, stored as value+2 (values -2..1). One load gives 4 blocks. */
/* IQ4NL (llama.cpp's IQ4_NL, kept as it is in the Inkling-2 files): laid out like Q4 (scales, then 16 bytes per block of 32:
   low nibble = weight j, high nibble = weight j+16) but a nibble is an index into IQ4NL_VALUES, and weight = scale * value. */
/* Q3 and Q2A (stored in files, for the routed experts of MoE models; the width must be a multiple of 256):
   asymmetric 3-bit / 2-bit blocks of 32, value = d_b * q - m_b with q = 0..7 / 0..3. A row is
     [f16 dsc, f16 dmn] [u8 sc8 x nb] [u8 mn8 x nb] [groups of 8 blocks = 256 weights: 96 bytes (Q3) / 64 bytes (Q2A)]
   with d_b = dsc * sc8[b] and m_b = dmn * mn8[b] (8-bit block scales and minimums, scaled per row: 3.5 / 2.5 bits per
   weight in all). A group is two 32-byte vectors G0, G1 (+ H for Q3): byte 4k+s of G_h holds, in bits 2i..2i+1, the low
   two bits of weight 16h+4i+s of block k (k = 0..7, s = 0..3); byte 4k+s of H holds in bit v = 2i+h the high bit of the
   same weight. The CPU kernel and the GPU shader read the groups as they are. */
/* Q8A64 rows store one little-endian BF16 (scale, bias) pair per 64 values,
   followed by the unsigned bytes. weight = scale * code + bias. */
/* TQ2 (native lossless 1.58-bit ternary, cols % QBLOCK == 0):
   [f32 row_d (4 B)] [f16 sc x nb (2*nb B)] [u8 qs x (nb*8) (cols/4 B)].
   In block b (qb = qs + b*8), byte m (0..7) packs 4 consecutive ternary weights
   4m+s (s=0..3) in bits 2s..2s+1 as code = trit + 1 in {0, 1, 2} -> {-1, 0, +1}
   (code 3 clamps to 0). weight = (row_d * sc[b]) * trit. */
typedef struct {
    const uint8_t *data;
    int type;
    int64_t rows;
    int cols;
    size_t row_bytes;
    const uint16_t *aux_f16; /* WT_EXL3: companion .su [cols] FP16 input pre-scale (NULL otherwise) */
} QMat;

static inline int exl3_valid_k2(int k2) {
    return (k2 >= 2 && k2 <= 8) || k2 == 10 || k2 == 12 || k2 == 14 || k2 == 16;
}
static inline size_t exl3_row_bytes(int cols, int k2) {
    if (cols <= 0 || (cols % 256) != 0 || !exl3_valid_k2(k2)) return 0;
    return 2u + (size_t)(cols / 256) * 16u * (size_t)k2;
}
static inline int exl3_k2_from_row_bytes(size_t rb, int cols) {
    if (cols <= 0 || (cols % 256) != 0 || rb <= 2u) return 0;
    size_t unit = (size_t)(cols / 256) * 16u;
    if (((rb - 2u) % unit) != 0) return 0;
    int k2 = (int)((rb - 2u) / unit);
    return exl3_valid_k2(k2) ? k2 : 0;
}

/* Repacked 4-row tile layouts (rows % 4 == 0, cols % 256 == 0). Valid both in memory and in native .vklm files. */
enum { WT_RP_Q8 = 40, WT_RP_Q4 = 41, WT_RP_KF4 = 42 };

static inline int weight_is_rp(int type) {
    return type == WT_RP_Q8 || type == WT_RP_Q4 || type == WT_RP_KF4;
}
static inline int weight_rp_base(int type) {
    return type == WT_RP_Q8 ? WT_Q8 : type == WT_RP_Q4 ? WT_Q4 : type == WT_RP_KF4 ? WT_KF4 : type;
}
static inline int weight_to_rp(int type) {
    return type == WT_Q8 ? WT_RP_Q8 : type == WT_Q4 ? WT_RP_Q4 : type == WT_KF4 ? WT_RP_KF4 : type;
}

static inline size_t weight_row_bytes(int type, int cols) {
    int nb = cols / QBLOCK;
    switch (type) {
    case WT_F32: return (size_t)cols * 4;
    case WT_GG_Q4_K: return (size_t)(cols / 256) * 144;
    case WT_GG_Q6_K: return (size_t)(cols / 256) * 210;
    case WT_Q8A64: return cols > 0 && cols % Q8A64_BLOCK == 0 ?
        (size_t)cols + (size_t)(cols / Q8A64_BLOCK) * 4 : 0;
    case WT_Q8: case WT_RP_Q8: return (size_t)nb * 2 + (size_t)cols;
    case WT_Q4: case WT_IQ4NL: case WT_KF4: case WT_RP_Q4: case WT_RP_KF4: return (size_t)nb * 2 + (size_t)cols / 2;
    case WT_F16: return (size_t)cols * 2;
    case WT_Q2: return (size_t)nb * 2 + (size_t)(nb + 3) / 4 * 32;
    case WT_Q3: return 4 + (size_t)nb * 2 + (size_t)(nb / 8) * 96;
    case WT_Q2A: return 4 + (size_t)nb * 2 + (size_t)(nb / 8) * 64;
    case WT_TQ2: return (cols > 0 && (cols % QBLOCK) == 0) ? (4u + (size_t)nb * 10u) : 0u;
    case WT_EXL3: return 0u; /* variable k2 per tensor: use exl3_row_bytes(cols, k2) / QMat.row_bytes */
    case WT_MXFP4: return (cols > 0 && (cols % QBLOCK) == 0) ? (size_t)nb * 17u : 0u;
    default: return (size_t)cols * 8;
    }
}

/* Pack 4 contiguous standard WT_Q8 / WT_Q4 / WT_KF4 rows (cols % 256 == 0) into one 4-row WT_RP_* tile. */
static inline void weight_repack_tile(int base_type, const uint8_t *src4, int cols, uint8_t *dst_tile) {
    int nb = cols / QBLOCK, ngrp = nb / 8;
    size_t srb = weight_row_bytes(base_type, cols);
    size_t wb = base_type == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb;
    for (int g = 0; g < ngrp; g++) {
        uint8_t *cell = dst_tile + (size_t)g * gsz;
        for (int i = 0; i < 4; i++) {
            const uint8_t *s = src4 + (size_t)i * srb;
            memcpy(cell + (size_t)16 * i, s + (size_t)16 * g, 16);
            const uint8_t *sq = s + (size_t)nb * 2 + (size_t)g * wb;
            uint8_t *dq = cell + 64 + (size_t)i * wb;
            if (base_type == WT_Q8) {
                for (int h = 0; h < 2; h++)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 8; k++)
                            memcpy(dq + (size_t)(2 * j + h) * 32 + 4 * k, sq + 16 * h + 32 * k + 4 * j, 4);
            } else {
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 8; k++)
                        memcpy(dq + (size_t)j * 32 + 4 * k, sq + 16 * k + 4 * j, 4);
            }
        }
    }
}

/* Exact inverse for single row sub (0..3) of a 4-row WT_RP_* tile -> standard [scales][weights] row. */
static inline void weight_unrepack_row(int rp_type, const uint8_t *tile_base, int sub, int cols, uint8_t *dst_row) {
    int nb = cols / QBLOCK, ngrp = nb / 8;
    size_t wb = rp_type == WT_RP_Q8 ? 256 : 128, gsz = 64 + 4 * wb;
    for (int g = 0; g < ngrp; g++) {
        const uint8_t *cell = tile_base + (size_t)g * gsz;
        memcpy(dst_row + (size_t)16 * g, cell + (size_t)16 * sub, 16);
        const uint8_t *sq = cell + 64 + (size_t)sub * wb;
        uint8_t *dq = dst_row + (size_t)nb * 2 + (size_t)g * wb;
        if (rp_type == WT_RP_Q8) {
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 8; k++)
                        memcpy(dq + 16 * h + 32 * k + 4 * j, sq + (size_t)(2 * j + h) * 32 + 4 * k, 4);
        } else {
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 8; k++)
                    memcpy(dq + 16 * k + 4 * j, sq + (size_t)j * 32 + 4 * k, 4);
        }
    }
}

/* Key / value cache rows (one row = the hd values of one position and one kv head). kv_type: 0 = f16, 1 = q8, 2 = q4, 3 = biphasic.
   q8: [hd/32 x f16 scale][hd x int8]; value = scale * q.
   q4: [hd/32 x (f16 scale, f16 minimum)][hd/2 bytes: element j of a block of 32 is the low nibble of byte j (j < 16) or the
       high nibble of byte j - 16]; value = scale * nibble + minimum.
   biphasic (P2.5): lossless FP16 circular frontier [w_front x nkv x 2*hd] appended after a HAD64-rotated 2-bit Gaussian Lloyd-Max
       archive [cap x nkv x (hd/32)*10]. Archive row: [hd/32 x f16 scale][hd/4 B packed 2-bit codes: 2 u32 words per 32-block,
       bits 2*j..2*j+1]. Key scales fold 1/(1 - NMSE_K) temperature equalization; Value scales use MMSE.
   hd must be a multiple of 64 for q8 / q4 / biphasic (the GPU reads whole words and HAD64 blocks). */
enum { KV_F16 = 0, KV_Q8 = 1, KV_Q4 = 2, KV_BIPHASIC = 3 };
#define KV_BIPHASIC_DEFAULT_FRONTIER 1024
#define KV_BIPHASIC_MIN_FRONTIER 16
#define KV_BIPHASIC_MAX_FRONTIER 4096
static inline uint32_t kv_biphasic_seed(int kvh) {
    uint32_t x = 0x564B4B56u ^ ((uint32_t)kvh * 0x9e3779b9u);
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    return x;
}
static inline int kv_biphasic_clamp_frontier(int req, int ctx) {
    int w = req > 0 ? req : KV_BIPHASIC_DEFAULT_FRONTIER;
    if (w < KV_BIPHASIC_MIN_FRONTIER) w = KV_BIPHASIC_MIN_FRONTIER;
    if (w > KV_BIPHASIC_MAX_FRONTIER) w = KV_BIPHASIC_MAX_FRONTIER;
    if (ctx > 0 && w > ctx) w = ctx;
    return w;
}
static inline size_t kv_biphasic_front_bytes(int nkv, int hd, int w_front) {
    return (size_t)w_front * (size_t)nkv * (size_t)(hd * 2);
}
int   kv_row_bytes(int type, int hd);
