/* Hardware-adaptive LUT execution layer wire/mode definitions (Phase L0-L5).
   Pure core header: zero cross-module dependencies. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/weight_layout.h"

/* Reserved native lossless 2-bit-packed ternary wire type (Phase L3; never emitted silently). */
enum { WT_TQ2 = 11 };

typedef enum {
    LUT_MODE_OFF  = 0,
    LUT_MODE_AUTO = 1,
    LUT_MODE_ON   = 2
} LutMode;

typedef enum {
    LUT_PREC_INT16 = 0, /* [-4095, +4095] block-32 scaled, overflow-proof */
    LUT_PREC_FP32  = 1  /* exact algebraic FP32 LUT entries */
} LutPrecision;

typedef enum {
    LUT_ISA_REF        = 0,
    LUT_ISA_X86_AVX2   = 1,
    LUT_ISA_X86_AVX512 = 2,
    LUT_ISA_ARM_NEON   = 3,
    LUT_ISA_ARM_SVE2   = 4,
    LUT_ISA_VK_FLUTE   = 5,
    LUT_ISA_VK_IGPU    = 6
} LutIsaTag;

typedef enum {
    LUT_KIND_NONE     = 0,
    LUT_KIND_BP4_Q2A  = 1,
    LUT_KIND_BP4_Q3   = 2,
    LUT_KIND_TL1      = 3,
    LUT_KIND_TL2      = 4,
    LUT_KIND_FLUTE_Q4 = 5,
    LUT_KIND_FLUTE_Q3 = 6
} LutLayoutKind;

/* Aligned scratch byte count needed to hold one LutActTable for [nt] tokens of width [cols].
   Rounds cols up to a multiple of QBLOCK (32). Returns 0 on invalid/overflowing arguments. */
static inline size_t lut_act_scratch_bytes(int cols, int nt, int prec) {
    if (cols <= 0 || nt <= 0 || cols > (1 << 20) || nt > 64) return 0;
    size_t nb = (size_t)((cols + QBLOCK - 1) / QBLOCK);
    size_t ng = nb * 8u; /* 8 groups of g=4 per 32-element block */
    size_t T  = (size_t)nt;
    size_t align_mask = 31u;
    size_t meta = ((T * nb * sizeof(float) + align_mask) & ~align_mask) * 2u; /* scale + bsum */
    if (prec == LUT_PREC_FP32) {
        size_t tbl = (T * ng * 16u * sizeof(float) + align_mask) & ~align_mask;
        return tbl + meta + 64u;
    }
    size_t lo = (T * ng * 16u + align_mask) & ~align_mask;
    size_t hi = (T * ng * 16u + align_mask) & ~align_mask;
    return lo + hi + meta + 64u;
}
