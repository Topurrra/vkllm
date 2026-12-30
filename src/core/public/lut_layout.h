/* Hardware-adaptive LUT execution layer wire/mode/container definitions (Phase L0-L5).
   Pure core header: zero cross-module dependencies. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/weight_layout.h"

/* WT_TQ2 = 11 is defined in core/public/weight_layout.h. */

typedef enum {
    LUT_ACT_BP4 = 0, /* 8 groups of g=4 bipolar {-1,+1} subset sums per 32-block */
    LUT_ACT_TL1 = 1, /* 16 pairs of g=2 ternary {-1,0,+1} sums per 32-block */
    LUT_ACT_TL2 = 2  /* 11 triples of g=3 canonical ternary sums per 32-block */
} LutActKind;

static inline size_t lut_act_groups_per_block(int act_kind) {
    return act_kind == LUT_ACT_TL1 ? 16u : (act_kind == LUT_ACT_TL2 ? 11u : 8u);
}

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
    LUT_KIND_BP4_Q2A  = 1, /* 2 bit-planes, g=4 nibbles, TR-row tiled */
    LUT_KIND_BP4_Q3   = 2, /* 3 bit-planes, g=4 nibbles, TR-row tiled */
    LUT_KIND_TL1      = 3, /* 2 ternary -> 4-bit nibble (9 states), ARM preferred */
    LUT_KIND_TL2      = 4, /* 3 ternary -> 4-bit canonical + 1-bit sign, x86 preferred */
    LUT_KIND_FLUTE_Q4 = 5, /* non-straddling 4-bit codebook tile for Vulkan SMEM */
    LUT_KIND_FLUTE_Q3 = 6, /* non-straddling 3-bit tile for Vulkan SMEM */
    LUT_KIND_BP4_Q4   = 7  /* 4 bit-planes, g=4 nibbles, TR-row tiled */
} LutLayoutKind;

/* Optional read-only compiled bit-plane sidecar container (Phase L1/L5, data-only). */
#define VKLUT_MAGIC           "VKLUT001"
#define VKLUT_VERSION         1u
#define VKLUT_COMPILER_VER    1u
#define VKLUT_MAX_TENSORS     8192u
#define LUT_ZERO_SKIP_MIN_PCT 15u

enum {
    LUT_F_ZERO_BITMAP = 1u << 0 /* trailing [n_tiles*ngrp] tile-OR + [rows_tiled*ngrp] per-row non-zero bitmap */
};

typedef struct {
    char     magic[8];           /* "VKLUT001" */
    uint32_t version;            /* VKLUT_VERSION (1) */
    uint32_t compiler_ver;       /* VKLUT_COMPILER_VER (1) */
    uint32_t isa_tag;            /* LutIsaTag */
    uint32_t n_entries;          /* 1 .. VKLUT_MAX_TENSORS */
    uint8_t  package_sha256[32]; /* model_sha256() of immutable source file */
    uint8_t  header_sha256[32];  /* SHA-256 over LutCacheHdr (header_sha256 zeroed) + LutCacheEnt[n_entries] */
    uint64_t src_size;           /* source MappedFile.size */
    uint64_t dir_offset;         /* 64-byte aligned offset of LutCacheEnt[n_entries] */
    uint64_t total_size;         /* exact file byte length */
    uint64_t reserved[2];        /* must be 0 */
} LutCacheHdr;

typedef struct {
    uint64_t src_off;            /* byte offset of source tensor in source MappedFile */
    uint64_t lut_off;            /* 64-byte aligned offset in .vklut payload */
    uint64_t nbytes;             /* exact compiled payload byte length (rows_tiled * row_bytes) */
    int64_t  rows;               /* original tensor rows */
    int64_t  cols;               /* original tensor cols */
    uint32_t src_type;           /* original WT_* wire type (never altered) */
    uint32_t lut_kind;           /* LutLayoutKind */
    uint32_t payload_crc32c;     /* Castagnoli CRC32C of [lut_off, lut_off + nbytes) */
    uint32_t flags;              /* reserved flags (0 in L1) */
} LutCacheEnt;

_Static_assert(sizeof(LutCacheHdr) == 128, "LutCacheHdr must be 128 bytes");
_Static_assert(sizeof(LutCacheEnt) == 56,  "LutCacheEnt must be 56 bytes");

/* Borrowed view over one compiled (or sub-sliced) .vklut tensor payload. */
typedef struct {
    const uint8_t *data;
    size_t         nbytes;
    int64_t        rows;
    int64_t        rows_tiled;
    int            cols;
    uint32_t       src_type;
    uint32_t       kind;        /* LutLayoutKind */
    uint32_t       tile_rows;   /* 16 (LUT_ISA_X86_AVX2/512) or 4 (LUT_ISA_ARM_NEON/SVE2/REF) */
    uint32_t       flags;       /* LUT_F_* */
    const uint8_t *nz_tile_map; /* optional [n_tiles * (cols/256)] tile-OR non-zero mask when LUT_F_ZERO_BITMAP */
} LutTensorView;

static inline uint32_t lut_isa_tile_rows(int isa_tag) {
    switch (isa_tag) {
    case LUT_ISA_X86_AVX2:
    case LUT_ISA_X86_AVX512:
        return 16u;
    case LUT_ISA_ARM_NEON:
    case LUT_ISA_ARM_SVE2:
    case LUT_ISA_REF:
        return 4u;
    default:
        return 0u;
    }
}

static inline int lut_kind_for_wire_isa(int wire_type, int isa_tag) {
    switch (wire_type) {
    case WT_Q2A:   return LUT_KIND_BP4_Q2A;
    case WT_Q3:    return LUT_KIND_BP4_Q3;
    case WT_Q4:
    case WT_RP_Q4: return LUT_KIND_BP4_Q4;
    case WT_TQ2:
        return (isa_tag == LUT_ISA_X86_AVX2 || isa_tag == LUT_ISA_X86_AVX512)
                   ? LUT_KIND_TL2
                   : LUT_KIND_TL1;
    default:       return LUT_KIND_NONE;
    }
}

static inline int lut_kind_for_wire(int wire_type) {
    return lut_kind_for_wire_isa(wire_type, LUT_ISA_REF);
}

static inline int lut_kind_bits(int kind) {
    switch (kind) {
    case LUT_KIND_BP4_Q2A: return 2;
    case LUT_KIND_BP4_Q3:  return 3;
    case LUT_KIND_BP4_Q4:  return 4;
    case LUT_KIND_TL1:     return 2;
    case LUT_KIND_TL2:     return 2;
    default:               return 0;
    }
}

static inline size_t lut_bp4_row_bytes(int kind, int cols) {
    if (cols <= 0 || cols > (1 << 20)) return 0;
    switch (kind) {
    case LUT_KIND_BP4_Q2A:
        return (cols >= 256 && (cols % 256) == 0) ? weight_row_bytes(WT_Q2A, cols) : 0u;
    case LUT_KIND_BP4_Q3:
        return (cols >= 256 && (cols % 256) == 0) ? weight_row_bytes(WT_Q3, cols) : 0u;
    case LUT_KIND_BP4_Q4:
        return (cols >= QBLOCK && (cols % QBLOCK) == 0) ? weight_row_bytes(WT_Q4, cols) : 0u;
    case LUT_KIND_TL1:
        return (cols >= QBLOCK && (cols % QBLOCK) == 0) ? weight_row_bytes(WT_TQ2, cols) : 0u;
    case LUT_KIND_TL2:
        if (cols < QBLOCK || (cols % QBLOCK) != 0) return 0u;
        {
            size_t nb = (size_t)(cols / QBLOCK);
            return 4u + (nb / 2u) * 18u + (nb & 1u) * 10u;
        }
    default:
        return 0u;
    }
}

static inline uint64_t lut_tile_bytes(int kind, uint32_t tile_rows, int64_t rows, int cols) {
    if ((tile_rows != 4u && tile_rows != 16u) || rows < (int64_t)tile_rows) return 0u;
    size_t rb = lut_bp4_row_bytes(kind, cols);
    if (!rb) return 0u;
    int64_t rows_tiled = rows & ~(int64_t)(tile_rows - 1u);
    if (rows_tiled <= 0) return 0u;
    if ((uint64_t)rows_tiled > UINT64_MAX / (uint64_t)rb) return 0u;
    return (uint64_t)rows_tiled * (uint64_t)rb;
}

static inline uint64_t lut_zero_tile_map_bytes(int kind, uint32_t tile_rows, int64_t rows, int cols) {
    if (kind != LUT_KIND_BP4_Q2A && kind != LUT_KIND_BP4_Q3) return 0u;
    if ((tile_rows != 4u && tile_rows != 16u) || rows < (int64_t)tile_rows ||
        cols < 256 || (cols % 256) != 0) return 0u;
    uint64_t n_tiles = (uint64_t)(rows / (int64_t)tile_rows);
    uint64_t ngrp    = (uint64_t)(cols / 256);
    if (n_tiles > UINT64_MAX / ngrp) return 0u;
    return n_tiles * ngrp;
}

/* Trailing bitmap payload when LUT_F_ZERO_BITMAP is set:
   [n_tiles * ngrp] tile-OR group mask + [rows_tiled * ngrp] 1-bit-per-block per-row bitmap. */
static inline uint64_t lut_zero_bitmap_bytes(int kind, uint32_t tile_rows, int64_t rows, int cols) {
    uint64_t tmap = lut_zero_tile_map_bytes(kind, tile_rows, rows, cols);
    if (!tmap) return 0u;
    uint64_t mult = (uint64_t)tile_rows + 1u;
    if (tmap > UINT64_MAX / mult) return 0u;
    return tmap * mult;
}

/* Aligned scratch byte count needed to hold one LutActTable for [nt] tokens of width [cols] and [act_kind].
   Rounds cols up to a multiple of QBLOCK (32). Returns 0 on invalid/overflowing arguments. */
static inline size_t lut_act_scratch_bytes_ex(int cols, int nt, int prec, int act_kind) {
    if (cols <= 0 || nt <= 0 || cols > (1 << 20) || nt > 64) return 0;
    size_t nb = (size_t)((cols + QBLOCK - 1) / QBLOCK);
    size_t ng = nb * lut_act_groups_per_block(act_kind);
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

static inline size_t lut_act_scratch_bytes(int cols, int nt, int prec) {
    return lut_act_scratch_bytes_ex(cols, nt, prec, LUT_ACT_BP4);
}
