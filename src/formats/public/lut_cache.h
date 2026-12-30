/* Optional read-only .vklut (VKLUT001) compiled bit-plane sidecar cache (Phase L1).
   Formats module public header: depends only on core and formats headers. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/lut_layout.h"
#include "formats/public/vklm_format.h"
#include "platform.h"

/* Embeddable read-only cache handle (zero heap allocations on open/lookup/close). */
typedef struct LutCache {
    MappedFile  mf;
    LutCacheHdr hdr;
    uint32_t    tile_rows;
    uint16_t    active;
    uint16_t    verify_all_crc;
    int8_t      crc_state[VKLUT_MAX_TENSORS]; /* 0=unchecked, 1=valid, -1=corrupt */
} LutCache;

typedef struct {
    uint64_t src_off;
    int64_t  rows;
    int      cols;
    uint32_t src_type;
} LutSourceTensor;

typedef struct {
    const char            *cache_dir;       /* from lut_default_cache_dir() */
    const MappedFile      *src_mf;          /* immutable mapped source model file */
    const LutSourceTensor *tensors;         /* eligible source tensors */
    size_t                 n_tensors;
    uint32_t               isa_tag;         /* LUT_ISA_X86_AVX2 / LUT_ISA_ARM_NEON / LUT_ISA_REF */
    uint64_t               max_cache_bytes; /* bounded LRU eviction cap (default 16 GiB) */
    int                    verify_pkg_sha;  /* 1 = also verify full model_sha256 on open */
    int                    force_allow_cap; /* 1 = allow single explicitly-compiled file > cap after evicting others */
} LutCacheSpec;

/* Resolve platform-local cache directory (VKLLM_CACHE_DIR, LOCALAPPDATA\vkllm\cache, XDG_CACHE_HOME/vkllm). */
int      lut_default_cache_dir(char *out, size_t cap);

/* Preferred CPU LUT ISA tag for the current build target. */
uint32_t lut_host_cpu_isa_tag(void);

/* Castagnoli CRC-32C (0x82F63B78 reflected) and in-memory FIPS 180-4 SHA-256 helpers. */
uint32_t lut_crc32c(uint32_t crc_init, const void *data, size_t len);
void     lut_sha256_mem(const void *data, size_t len, uint8_t out[32]);

/* Collect canonical LUT-eligible tensors from a .vklm directory (shared by runtime load & --lut-compile-only).
   When include_q4 != 0, includes both WT_Q4 and invertible native WT_RP_Q4 tensors. Caller frees *out_list. */
int lut_collect_vklm_tensors(const VkllmTensor *dir, uint32_t ndir, uint64_t mf_size,
                             uint32_t tile_rows, int include_q4,
                             LutSourceTensor **out_list, size_t *out_n);

/* Compile one tile (tile_rows rows) of [src_rows] into [dst_tile] for [lut_kind].
   Supports BP4 (Q2A/Q3/Q4/RP_Q4) and ternary TL1/TL2 (WT_TQ2). */
int lut_compile_tile_mem(const uint8_t *src_rows, int cols, uint32_t src_type,
                         uint32_t lut_kind, uint32_t tile_rows, uint8_t *dst_tile);

/* Compile one source matrix [rows x cols] into pre-transposed [lut_kind] tiles [dst]
   (rows_tiled * lut_bp4_row_bytes(lut_kind, cols)). Uses pool_run when use_pool != 0 and n_tiles >= 4. */
int lut_compile_tensor_kind(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                            uint32_t lut_kind, uint32_t tile_rows, uint8_t *dst, size_t dst_cap,
                            int use_pool);

/* Measure exact algebraic zero-block density for WT_Q2A, WT_Q3, and WT_TQ2 tensors (Phase L5). */
int lut_audit_zero_blocks(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                          uint64_t *out_zero_blocks, uint64_t *out_total_blocks);

/* Build trailing LUT_F_ZERO_BITMAP payload ([n_tiles*ngrp] tile-OR + [rows_tiled*ngrp] per-row)
   for WT_Q2A / WT_Q3 tensors. Returns 0 on success. */
int lut_build_zero_bitmap(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                          uint32_t tile_rows, uint8_t *dst_bitmap, size_t dst_cap);

/* Compile one source matrix [rows x cols] into pre-transposed BP4 tiles [dst] (rows_tiled * row_bytes).
   Supports WT_Q2A, WT_Q3, WT_Q4, and WT_RP_Q4. Uses pool_run when use_pool != 0 and n_tiles >= 4. */
int lut_compile_bp4_tensor(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                           uint32_t tile_rows, uint8_t *dst, size_t dst_cap, int use_pool);

/* Open an existing valid .vklut sidecar read-only in-place via map_file (0 private RAM).
   Returns 0 on hit (out->active = 1), 1 on cache miss, < 0 on invalid/corrupt sidecar. */
int lut_cache_open(const LutCacheSpec *spec, LutCache *out, char *why, size_t why_cap);

/* Compile all eligible tensors in [spec], commit atomically, verify SHA-256 + every payload CRC32C,
   and update the bounded LRU journal (vklut_journal.bin). Returns 0 on success. */
int lut_cache_compile_and_commit(const LutCacheSpec *spec,
                                 int (*cancel)(void *), void *ctx,
                                 char *out_path, size_t out_path_cap);

/* O(log N) lookup by source byte offset [src_off] (supports full tensors and tile-aligned MoE sub_rows).
   Verifies payload_crc32c on first bind for entries <= 16 MiB (or all entries when VKLLM_LUT_VERIFY=1 /
   verify_pkg_sha) and caches the verdict for the session.
   Returns 1 and populates *view on hit; 0 on miss or CRC failure (caller falls back to W0). */
int lut_cache_lookup(LutCache *c, uint64_t src_off, int64_t rows, int cols, uint32_t src_type,
                     LutTensorView *view);

uint64_t lut_cache_mapped_bytes(const LutCache *c);
uint32_t lut_cache_entry_count(const LutCache *c);
void     lut_cache_close(LutCache *c);

/* Standalone offline compiler for `vkllm --lut-compile-only FILE`. Returns 0 on success. */
int lut_compile_vklm_file(const char *model_path, int include_q4, uint64_t max_cache_bytes);
