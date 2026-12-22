/* Wire type IDs and read-only matrix descriptions shared by readers,
   planners and executors. A QMat borrows storage. Validate the file type
   and block geometry before calling the legacy row-size helpers. */
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { WT_F32 = 0, WT_Q8 = 1, WT_Q4 = 2, WT_I64 = 3, WT_F16 = 4, WT_Q2 = 5, WT_Q3 = 6, WT_Q2A = 7, WT_IQ4NL = 8, WT_KF4 = 9, WT_Q8A64 = 10 };   /* F16: vision encoder; Q2: quick word scores; Q3, Q2A: routed experts; KF4: the 16-level non-uniform grid (Q4 layout) */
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
typedef struct {
    const uint8_t *data;
    int type;
    int64_t rows;
    int cols;
    size_t row_bytes;
} QMat;

static inline size_t weight_row_bytes(int type, int cols) {
    int nb = cols / QBLOCK;
    switch (type) {
    case WT_F32: return (size_t)cols * 4;
    case WT_GG_Q4_K: return (size_t)(cols / 256) * 144;
    case WT_GG_Q6_K: return (size_t)(cols / 256) * 210;
    case WT_Q8A64: return cols > 0 && cols % Q8A64_BLOCK == 0 ?
        (size_t)cols + (size_t)(cols / Q8A64_BLOCK) * 4 : 0;
    case WT_Q8: return (size_t)nb * 2 + cols;
    case WT_Q4: case WT_IQ4NL: case WT_KF4: return (size_t)nb * 2 + cols / 2;
    case WT_F16: return (size_t)cols * 2;
    case WT_Q2: return (size_t)nb * 2 + (size_t)(nb + 3) / 4 * 32;
    case WT_Q3: return 4 + (size_t)nb * 2 + (size_t)(nb / 8) * 96;
    case WT_Q2A: return 4 + (size_t)nb * 2 + (size_t)(nb / 8) * 64;
    default: return (size_t)cols * 8;
    }
}

/* Runtime-only layouts. These are never valid native directory types. */
enum { WT_RP_Q8 = 40, WT_RP_Q4 = 41, WT_RP_KF4 = 42 };

/* Key / value cache rows (one row = the hd values of one position and one kv head). kv_type: 0 = f16, 1 = q8, 2 = q4.
   q8: [hd/32 x f16 scale][hd x int8]; value = scale * q.
   q4: [hd/32 x (f16 scale, f16 minimum)][hd/2 bytes: element j of a block of 32 is the low nibble of byte j (j < 16) or the
       high nibble of byte j - 16]; value = scale * nibble + minimum.  hd must be a multiple of 64 for q8 / q4 (the GPU reads whole words). */
enum { KV_F16 = 0, KV_Q8 = 1, KV_Q4 = 2 };
int   kv_row_bytes(int type, int hd);
