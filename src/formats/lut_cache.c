/* Optional .vklut (VKLUT001) offline bit-plane compiler, verifier, read-only mmap loader,
   and bounded LRU journal (Phase L1). Pure formats module: depends only on core + formats. */
#include "formats/public/lut_cache.h"
#include "model_hash.h"
#include "model_meta.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
#include <nmmintrin.h>
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* -------------------------------------------------------------------------
 * 1. Platform cache directory & host ISA tag
 * ------------------------------------------------------------------------- */

int lut_default_cache_dir(char *out, size_t cap) {
    if (!out || cap < 16) return -1;
    const char *env = getenv("VKLLM_CACHE_DIR");
    int n = -1;
    if (env && env[0]) {
        n = snprintf(out, cap, "%s", env);
    } else {
#ifdef _WIN32
        const char *la = getenv("LOCALAPPDATA");
        const char *tmp = getenv("TEMP");
        if (la && la[0]) n = snprintf(out, cap, "%s\\vkllm\\cache", la);
        else if (tmp && tmp[0]) n = snprintf(out, cap, "%s\\vkllm-cache", tmp);
        else return -1;
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && xdg[0]) n = snprintf(out, cap, "%s/vkllm", xdg);
        else if (home && home[0]) n = snprintf(out, cap, "%s/.cache/vkllm", home);
        else n = snprintf(out, cap, "/tmp/vkllm-cache");
#endif
    }
    if (n <= 0 || (size_t)n >= cap) return -1;
    if (make_dirs(out) != 0) return -1;
    return 0;
}

uint32_t lut_host_cpu_isa_tag(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    return (uint32_t)LUT_ISA_X86_AVX2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return (uint32_t)LUT_ISA_ARM_NEON;
#else
    return (uint32_t)LUT_ISA_REF;
#endif
}

static const char *lut_isa_tag_name(uint32_t isa_tag) {
    switch (isa_tag) {
    case LUT_ISA_X86_AVX2:   return "AVX2-16r";
    case LUT_ISA_X86_AVX512: return "AVX512-16r";
    case LUT_ISA_ARM_NEON:   return "NEON-4r";
    case LUT_ISA_ARM_SVE2:   return "SVE2-4r";
    case LUT_ISA_REF:        return "REF-4r";
    default:                 return "unknown";
    }
}

static int lc_env_flag_on(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    return !strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "ON") || !strcmp(v, "true");
}

/* -------------------------------------------------------------------------
 * 2. Castagnoli CRC-32C (hardware SSE4.2 / ARM CRC32 + identical C23 table)
 * ------------------------------------------------------------------------- */

#if !((defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)) && \
    !((defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_CRC32))
static uint32_t lc_crc32c_table[256];
static int lc_crc32c_ready = 0;

static void lc_crc32c_init_table(void) {
    if (lc_crc32c_ready) return;
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        lc_crc32c_table[i] = c;
    }
    lc_crc32c_ready = 1;
}
#endif

uint32_t lut_crc32c(uint32_t crc_init, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~crc_init;
    if (!p || !len) return crc_init;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
    uint64_t c64 = (uint64_t)crc;
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, 8u);
        c64 = _mm_crc32_u64(c64, v);
        p += 8u;
        len -= 8u;
    }
    crc = (uint32_t)c64;
    while (len--) {
        crc = _mm_crc32_u8(crc, *p++);
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_CRC32)
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, 8u);
        crc = __crc32cd(crc, v);
        p += 8u;
        len -= 8u;
    }
    while (len--) {
        crc = __crc32cb(crc, *p++);
    }
#else
    lc_crc32c_init_table();
    while (len--) {
        crc = (crc >> 8) ^ lc_crc32c_table[(crc ^ *p++) & 0xFFu];
    }
#endif
    return ~crc;
}

/* -------------------------------------------------------------------------
 * 3. Streaming FIPS 180-4 SHA-256
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total_bytes;
} LutSha256Ctx;

static inline uint32_t lc_rotr32(uint32_t x, unsigned b) {
    return (x >> b) | (x << (32u - b));
}

static void lc_sha256_block(uint32_t h[8], const uint8_t p[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (unsigned i = 0; i < 16u; i++) {
        const uint8_t *v = p + 4u * i;
        w[i] = ((uint32_t)v[0] << 24) | ((uint32_t)v[1] << 16) |
               ((uint32_t)v[2] << 8)  | (uint32_t)v[3];
    }
    for (unsigned i = 16u; i < 64u; i++) {
        uint32_t x = w[i - 15u], y = w[i - 2u];
        w[i] = w[i - 16u] + (lc_rotr32(x, 7u) ^ lc_rotr32(x, 18u) ^ (x >> 3)) +
               w[i - 7u]  + (lc_rotr32(y, 17u) ^ lc_rotr32(y, 19u) ^ (y >> 10));
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], z = h[7];
    for (unsigned i = 0; i < 64u; i++) {
        uint32_t t = z + (lc_rotr32(e, 6u) ^ lc_rotr32(e, 11u) ^ lc_rotr32(e, 25u)) +
                     ((e & f) ^ (~e & g)) + k[i] + w[i];
        uint32_t v = (lc_rotr32(a, 2u) ^ lc_rotr32(a, 13u) ^ lc_rotr32(a, 22u)) +
                     ((a & b) ^ (a & c) ^ (b & c));
        z = g; g = f; f = e; e = d + t;
        d = c; c = b; b = a; a = t + v;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += z;
}

static void lc_sha256_init(LutSha256Ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
    ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
    ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->buf_len = 0u;
    ctx->total_bytes = 0u;
}

static void lc_sha256_update(LutSha256Ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    if (!p || !len) return;
    ctx->total_bytes += (uint64_t)len;
    if (ctx->buf_len > 0u) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            lc_sha256_block(ctx->h, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len >= 64u) {
        lc_sha256_block(ctx->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

static void lc_sha256_final(LutSha256Ctx *ctx, uint8_t out[32]) {
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    if (ctx->buf_len > 0u) memcpy(pad, ctx->buf, ctx->buf_len);
    pad[ctx->buf_len] = 0x80u;
    size_t last = (ctx->buf_len < 56u) ? 64u : 128u;
    uint64_t bits = ctx->total_bytes * 8u;
    for (unsigned j = 0; j < 8u; j++) {
        pad[last - 1u - j] = (uint8_t)(bits >> (8u * j));
    }
    lc_sha256_block(ctx->h, pad);
    if (last == 128u) lc_sha256_block(ctx->h, pad + 64u);
    for (unsigned j = 0; j < 32u; j++) {
        out[j] = (uint8_t)(ctx->h[j / 4u] >> (24u - 8u * (j % 4u)));
    }
}

void lut_sha256_mem(const void *data, size_t len, uint8_t out[32]) {
    LutSha256Ctx ctx;
    lc_sha256_init(&ctx);
    lc_sha256_update(&ctx, data, len);
    lc_sha256_final(&ctx, out);
}

static void lc_compute_header_sha256(const LutCacheHdr *hdr, const LutCacheEnt *ents, uint8_t out[32]) {
    LutCacheHdr hcopy = *hdr;
    memset(hcopy.header_sha256, 0, sizeof(hcopy.header_sha256));
    LutSha256Ctx ctx;
    lc_sha256_init(&ctx);
    lc_sha256_update(&ctx, &hcopy, sizeof(hcopy));
    lc_sha256_update(&ctx, ents, (size_t)hdr->n_entries * sizeof(LutCacheEnt));
    lc_sha256_final(&ctx, out);
}

/* -------------------------------------------------------------------------
 * 4. Offline Bit-Plane Tile Compiler (BP4_Q2A, BP4_Q3, BP4_Q4; TR = 16 or 4)
 * ------------------------------------------------------------------------- */

static inline int lc_asym_code(const uint8_t *q, int type, int b, int j) {
    int G   = (type == WT_Q3) ? 96 : 64;
    int v   = 2 * ((j >> 2) & 3) + (j >> 4);
    int pos = 4 * (b & 7) + (j & 3);
    const uint8_t *g = q + (size_t)(b >> 3) * (size_t)G;
    int c = (g[(v & 1) * 32 + pos] >> (2 * (v >> 1))) & 3;
    if (type == WT_Q3) c |= ((g[64 + pos] >> v) & 1) << 2;
    return c;
}

static void lc_compile_asym_tile(const uint8_t *src_tile, int cols, uint32_t src_type,
                                 uint32_t tile_rows, size_t srb, uint8_t *dst_tile) {
    const int B    = (src_type == WT_Q3) ? 3 : 2;
    const int nb   = cols / QBLOCK;
    const int ngrp = nb / 8;
    const size_t tr = (size_t)tile_rows;
    const size_t cell_stride = tr * (16u + (size_t)B * 32u);

    uint8_t *dsc_dst = dst_tile;
    uint8_t *dmn_dst = dst_tile + 2u * tr;
    for (size_t i = 0; i < tr; i++) {
        const uint8_t *rp = src_tile + i * srb;
        memcpy(dsc_dst + 2u * i, rp, 2u);
        memcpy(dmn_dst + 2u * i, rp + 2u, 2u);
    }

    for (int g = 0; g < ngrp; g++) {
        uint8_t *cell    = dst_tile + 4u * tr + (size_t)g * cell_stride;
        uint8_t *sc_dst  = cell;
        uint8_t *mn_dst  = cell + 8u * tr;
        uint8_t *idx_dst = cell + 16u * tr;

        for (size_t i = 0; i < tr; i++) {
            const uint8_t *rp  = src_tile + i * srb;
            const uint8_t *sc8 = rp + 4u + (size_t)g * 8u;
            const uint8_t *mn8 = rp + 4u + (size_t)nb + (size_t)g * 8u;
            const uint8_t *q   = rp + 4u + 2u * (size_t)nb;

            for (int k = 0; k < 8; k++) {
                sc_dst[(size_t)k * tr + i] = sc8[k];
                mn_dst[(size_t)k * tr + i] = mn8[k];
            }
            for (int u = 0; u < 4; u++) {
                int b0 = 8 * g + 2 * u;
                int b1 = b0 + 1;
                for (int m = 0; m < 8; m++) {
                    uint8_t lo_p[3] = {0u, 0u, 0u};
                    uint8_t hi_p[3] = {0u, 0u, 0u};
                    for (int s = 0; s < 4; s++) {
                        int c0 = lc_asym_code(q, (int)src_type, b0, 4 * m + s);
                        int c1 = lc_asym_code(q, (int)src_type, b1, 4 * m + s);
                        for (int p = 0; p < B; p++) {
                            lo_p[p] |= (uint8_t)(((c0 >> p) & 1) << s);
                            hi_p[p] |= (uint8_t)(((c1 >> p) & 1) << s);
                        }
                    }
                    for (int p = 0; p < B; p++) {
                        size_t off = ((((size_t)p * 8u + (size_t)m) * 4u + (size_t)u) * tr) + i;
                        idx_dst[off] = (uint8_t)(lo_p[p] | (uint8_t)(hi_p[p] << 4));
                    }
                }
            }
        }
    }
}

static void lc_compile_q4_tile(const uint8_t *src_tile, int cols, uint32_t src_type,
                               uint32_t tile_rows, size_t srb, uint8_t *dst_tile) {
    const int nb = cols / QBLOCK;
    const size_t tr = (size_t)tile_rows;
    const size_t blk_stride = 18u * tr;
    const size_t q_base = 2u * (size_t)nb;

    uint8_t stack_row[18432];
    uint8_t *heap_row = NULL;
    uint8_t *unpacked = NULL;
    if (src_type == WT_RP_Q4) {
        if (srb <= sizeof(stack_row)) {
            unpacked = stack_row;
        } else {
            heap_row = (uint8_t *)malloc(srb);
            if (!heap_row) return;
            unpacked = heap_row;
        }
    }

    for (size_t i = 0; i < tr; i++) {
        const uint8_t *rp;
        if (src_type == WT_RP_Q4) {
            weight_unrepack_row(WT_RP_Q4, src_tile + (i & ~(size_t)3u) * srb, (int)(i & 3u), cols, unpacked);
            rp = unpacked;
        } else {
            rp = src_tile + i * srb;
        }

        for (int b = 0; b < nb; b++) {
            uint8_t *cell    = dst_tile + (size_t)b * blk_stride;
            uint8_t *d_dst   = cell;
            uint8_t *idx_dst = cell + 2u * tr;

            memcpy(d_dst + 2u * i, rp + 2u * (size_t)b, 2u);
            const uint8_t *qb = rp + q_base + (size_t)b * 16u;

            uint8_t idx[4][8];
            for (int m = 0; m < 4; m++) {
                uint8_t i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
                uint8_t j0 = 0u, j1 = 0u, j2 = 0u, j3 = 0u;
                for (int s = 0; s < 4; s++) {
                    uint8_t byte = qb[4 * m + s];
                    uint8_t lo_n = byte & 0x0Fu;
                    uint8_t hi_n = (uint8_t)(byte >> 4);
                    i0 |= (uint8_t)((lo_n & 1u) << s);
                    i1 |= (uint8_t)(((lo_n >> 1) & 1u) << s);
                    i2 |= (uint8_t)(((lo_n >> 2) & 1u) << s);
                    i3 |= (uint8_t)(((lo_n >> 3) & 1u) << s);
                    j0 |= (uint8_t)((hi_n & 1u) << s);
                    j1 |= (uint8_t)(((hi_n >> 1) & 1u) << s);
                    j2 |= (uint8_t)(((hi_n >> 2) & 1u) << s);
                    j3 |= (uint8_t)(((hi_n >> 3) & 1u) << s);
                }
                idx[0][m]     = i0; idx[1][m]     = i1; idx[2][m]     = i2; idx[3][m]     = i3;
                idx[0][m + 4] = j0; idx[1][m + 4] = j1; idx[2][m + 4] = j2; idx[3][m + 4] = j3;
            }
            for (int p = 0; p < 4; p++) {
                for (int u = 0; u < 4; u++) {
                    size_t off = (((size_t)p * 4u + (size_t)u) * tr) + i;
                    idx_dst[off] = (uint8_t)(idx[p][2 * u] | (uint8_t)(idx[p][2 * u + 1] << 4));
                }
            }
        }
    }
    free(heap_row);
}

static inline uint8_t lc_tq2_code(const uint8_t *qb, int j) {
    uint8_t c = (uint8_t)((qb[j >> 2] >> (2 * (j & 3))) & 3u);
    return (c > 2u) ? 1u : c;
}

static void lc_compile_tl1_tile(const uint8_t *src_tile, int cols,
                                uint32_t tile_rows, size_t srb, uint8_t *dst_tile) {
    const int nb = cols / QBLOCK;
    const size_t tr = (size_t)tile_rows;
    const size_t blk_stride = 10u * tr;
    const size_t q_base = 4u + 2u * (size_t)nb;

    uint8_t *row_d_dst = dst_tile;
    for (size_t i = 0; i < tr; i++) {
        const uint8_t *rp = src_tile + i * srb;
        memcpy(row_d_dst + 4u * i, rp, 4u);
    }

    for (int b = 0; b < nb; b++) {
        uint8_t *cell    = dst_tile + 4u * tr + (size_t)b * blk_stride;
        uint8_t *sc_dst  = cell;
        uint8_t *idx_dst = cell + 2u * tr;

        for (size_t i = 0; i < tr; i++) {
            const uint8_t *rp = src_tile + i * srb;
            memcpy(sc_dst + 2u * i, rp + 4u + 2u * (size_t)b, 2u);
            const uint8_t *qb = rp + q_base + (size_t)b * 8u;
            for (int k = 0; k < 8; k++) {
                uint8_t c0 = lc_tq2_code(qb, 4 * k + 0);
                uint8_t c1 = lc_tq2_code(qb, 4 * k + 1);
                uint8_t c2 = lc_tq2_code(qb, 4 * k + 2);
                uint8_t c3 = lc_tq2_code(qb, 4 * k + 3);
                uint8_t lo = (uint8_t)(c0 | (c1 << 2));
                uint8_t hi = (uint8_t)(c2 | (c3 << 2));
                idx_dst[(size_t)k * tr + i] = (uint8_t)(lo | (uint8_t)(hi << 4));
            }
        }
    }
}

static inline void lc_tl2_canon_triple(const uint8_t *qb, int g, uint8_t *out_idx, uint8_t *out_sgn) {
    uint8_t c0 = lc_tq2_code(qb, 3 * g + 0);
    uint8_t c1 = lc_tq2_code(qb, 3 * g + 1);
    uint8_t c2 = (g < 10) ? lc_tq2_code(qb, 3 * g + 2) : 1u;
    int raw = 9 * (int)c0 + 3 * (int)c1 + (int)c2;
    if (raw >= 13) {
        *out_idx = (uint8_t)(raw - 13);
        *out_sgn = 0u;
    } else {
        *out_idx = (uint8_t)(13 - raw);
        *out_sgn = 1u;
    }
}

static void lc_compile_tl2_tile(const uint8_t *src_tile, int cols,
                                uint32_t tile_rows, size_t srb, uint8_t *dst_tile) {
    const int nb = cols / QBLOCK;
    const int npairs = nb / 2;
    const size_t tr = (size_t)tile_rows;
    const size_t q_base = 4u + 2u * (size_t)nb;

    uint8_t *row_d_dst = dst_tile;
    for (size_t i = 0; i < tr; i++) {
        const uint8_t *rp = src_tile + i * srb;
        memcpy(row_d_dst + 4u * i, rp, 4u);
    }

    uint8_t *cur = dst_tile + 4u * tr;
    for (int p = 0; p < npairs; p++) {
        const int b0 = 2 * p;
        const int b1 = b0 + 1;
        uint8_t *sc0_dst = cur;
        uint8_t *sc1_dst = cur + 2u * tr;
        uint8_t *idx_dst = cur + 4u * tr;
        uint8_t *sgn_dst = cur + 15u * tr;
        memset(sgn_dst, 0, 3u * tr);

        uint16_t sgn0_16[11] = {0};
        uint16_t sgn1_16[11] = {0};

        for (size_t i = 0; i < tr; i++) {
            const uint8_t *rp  = src_tile + i * srb;
            memcpy(sc0_dst + 2u * i, rp + 4u + 2u * (size_t)b0, 2u);
            memcpy(sc1_dst + 2u * i, rp + 4u + 2u * (size_t)b1, 2u);
            const uint8_t *qb0 = rp + q_base + (size_t)b0 * 8u;
            const uint8_t *qb1 = rp + q_base + (size_t)b1 * 8u;
            for (int g = 0; g < 11; g++) {
                uint8_t idx0 = 0u, s0 = 0u, idx1 = 0u, s1 = 0u;
                lc_tl2_canon_triple(qb0, g, &idx0, &s0);
                lc_tl2_canon_triple(qb1, g, &idx1, &s1);
                idx_dst[(size_t)g * tr + i] = (uint8_t)(idx0 | (uint8_t)(idx1 << 4));
                if (s0) sgn0_16[g] |= (uint16_t)(1u << i);
                if (s1) sgn1_16[g] |= (uint16_t)(1u << i);
            }
        }

        if (tile_rows == 16u) {
            memcpy(sgn_dst, sgn0_16, 22u);
            memcpy(sgn_dst + 22u, sgn1_16, 22u);
        } else {
            for (int g = 0; g < 11; g++) {
                sgn_dst[g] = (uint8_t)((sgn0_16[g] & 0x0Fu) | ((sgn1_16[g] & 0x0Fu) << 4));
            }
        }
        cur += 18u * tr;
    }

    if (nb & 1) {
        const int b = nb - 1;
        uint8_t *sc_dst  = cur;
        uint8_t *idx_dst = cur + 2u * tr;
        uint8_t *sgn_dst = cur + 8u * tr;
        memset(sgn_dst, 0, 2u * tr);

        uint16_t sgn_16[11] = {0};
        for (size_t i = 0; i < tr; i++) {
            const uint8_t *rp = src_tile + i * srb;
            memcpy(sc_dst + 2u * i, rp + 4u + 2u * (size_t)b, 2u);
            const uint8_t *qb = rp + q_base + (size_t)b * 8u;
            uint8_t idx_row[12] = {0};
            for (int g = 0; g < 11; g++) {
                uint8_t idx = 0u, s = 0u;
                lc_tl2_canon_triple(qb, g, &idx, &s);
                idx_row[g] = idx;
                if (s) sgn_16[g] |= (uint16_t)(1u << i);
            }
            for (int u = 0; u < 6; u++) {
                idx_dst[(size_t)u * tr + i] =
                    (uint8_t)(idx_row[2 * u] | (uint8_t)(idx_row[2 * u + 1] << 4));
            }
        }

        if (tile_rows == 16u) {
            memcpy(sgn_dst, sgn_16, 22u);
        } else {
            for (int u = 0; u < 5; u++) {
                sgn_dst[u] = (uint8_t)((sgn_16[2 * u] & 0x0Fu) | ((sgn_16[2 * u + 1] & 0x0Fu) << 4));
            }
            sgn_dst[5] = (uint8_t)(sgn_16[10] & 0x0Fu);
        }
    }
}

int lut_compile_tile_mem(const uint8_t *src_rows, int cols, uint32_t src_type,
                         uint32_t lut_kind, uint32_t tile_rows, uint8_t *dst_tile) {
    if (!src_rows || !dst_tile || (tile_rows != 4u && tile_rows != 16u)) return -1;
    size_t srb = weight_row_bytes((int)src_type, cols);
    size_t drb = lut_bp4_row_bytes((int)lut_kind, cols);
    if (!srb || !drb) return -1;
    if (src_type == WT_RP_Q4 && (cols < 256 || (cols % 256) != 0)) return -1;

    switch (lut_kind) {
    case LUT_KIND_BP4_Q2A:
    case LUT_KIND_BP4_Q3:
        if ((lut_kind == LUT_KIND_BP4_Q2A && src_type != WT_Q2A) ||
            (lut_kind == LUT_KIND_BP4_Q3  && src_type != WT_Q3)) return -1;
        lc_compile_asym_tile(src_rows, cols, src_type, tile_rows, srb, dst_tile);
        return 0;
    case LUT_KIND_BP4_Q4:
        if (src_type != WT_Q4 && src_type != WT_RP_Q4) return -1;
        lc_compile_q4_tile(src_rows, cols, src_type, tile_rows, srb, dst_tile);
        return 0;
    case LUT_KIND_TL1:
        if (src_type != WT_TQ2) return -1;
        lc_compile_tl1_tile(src_rows, cols, tile_rows, srb, dst_tile);
        return 0;
    case LUT_KIND_TL2:
        if (src_type != WT_TQ2) return -1;
        lc_compile_tl2_tile(src_rows, cols, tile_rows, srb, dst_tile);
        return 0;
    default:
        return -1;
    }
}

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    int            cols;
    uint32_t       src_type;
    uint32_t       lut_kind;
    uint32_t       tile_rows;
    size_t         src_tile_stride;
    size_t         dst_tile_stride;
    int64_t        n_tiles;
    int64_t        tiles_per_task;
} LutCompileTaskCtx;

static void lc_compile_task(void *vctx, int task, int thread) {
    (void)thread;
    const LutCompileTaskCtx *c = (const LutCompileTaskCtx *)vctx;
    int64_t t0 = (int64_t)task * c->tiles_per_task;
    int64_t t1 = t0 + c->tiles_per_task;
    if (t1 > c->n_tiles) t1 = c->n_tiles;
    for (int64_t ti = t0; ti < t1; ti++) {
        const uint8_t *sp = c->src + (size_t)ti * c->src_tile_stride;
        uint8_t       *dp = c->dst + (size_t)ti * c->dst_tile_stride;
        (void)lut_compile_tile_mem(sp, c->cols, c->src_type, c->lut_kind, c->tile_rows, dp);
    }
}

int lut_compile_tensor_kind(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                            uint32_t lut_kind, uint32_t tile_rows, uint8_t *dst, size_t dst_cap,
                            int use_pool) {
    if (!src || !dst) return -1;
    if (src_type == WT_RP_Q4 && (cols < 256 || (cols % 256) != 0 || (rows & 3) != 0)) return -1;
    if (lut_kind == LUT_KIND_NONE) return -1;
    if ((lut_kind == LUT_KIND_BP4_Q2A && src_type != WT_Q2A) ||
        (lut_kind == LUT_KIND_BP4_Q3  && src_type != WT_Q3) ||
        (lut_kind == LUT_KIND_BP4_Q4  && src_type != WT_Q4 && src_type != WT_RP_Q4) ||
        ((lut_kind == LUT_KIND_TL1 || lut_kind == LUT_KIND_TL2) && src_type != WT_TQ2)) {
        return -1;
    }
    uint64_t need = lut_tile_bytes((int)lut_kind, tile_rows, rows, cols);
    if (!need || need > (uint64_t)dst_cap) return -1;

    size_t srb = weight_row_bytes((int)src_type, cols);
    size_t drb = lut_bp4_row_bytes((int)lut_kind, cols);
    if (!srb || !drb) return -1;
    size_t src_tile_stride = (size_t)tile_rows * srb;
    size_t dst_tile_stride = (size_t)tile_rows * drb;
    int64_t n_tiles = (int64_t)(need / (uint64_t)dst_tile_stride);
    if (n_tiles <= 0) return -1;

    LutCompileTaskCtx ctx;
    ctx.src             = src;
    ctx.dst             = dst;
    ctx.cols            = cols;
    ctx.src_type        = src_type;
    ctx.lut_kind        = lut_kind;
    ctx.tile_rows       = tile_rows;
    ctx.src_tile_stride = src_tile_stride;
    ctx.dst_tile_stride = dst_tile_stride;
    ctx.n_tiles         = n_tiles;

    int workers = use_pool ? pool_size() : 1;
    if (workers > 1 && n_tiles >= 4) {
        int64_t target_tasks = (int64_t)workers * 4;
        int64_t tpt = (n_tiles + target_tasks - 1) / target_tasks;
        if (tpt < 1) tpt = 1;
        ctx.tiles_per_task = tpt;
        int ntasks = (int)((n_tiles + tpt - 1) / tpt);
        pool_run(lc_compile_task, &ctx, ntasks);
    } else {
        ctx.tiles_per_task = n_tiles;
        lc_compile_task(&ctx, 0, 0);
    }
    return 0;
}

int lut_audit_zero_blocks(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                          uint64_t *out_zero_blocks, uint64_t *out_total_blocks) {
    if (out_zero_blocks)  *out_zero_blocks  = 0u;
    if (out_total_blocks) *out_total_blocks = 0u;
    if (!src || rows <= 0 || cols <= 0 || (cols % QBLOCK) != 0) return -1;
    size_t srb = weight_row_bytes((int)src_type, cols);
    if (!srb) return -1;
    int nb = cols / QBLOCK;
    uint64_t z = 0u, tot = (uint64_t)rows * (uint64_t)nb;

    if (src_type == WT_Q2A || src_type == WT_Q3) {
        if (cols < 256 || (cols % 256) != 0) return -1;
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = src + (size_t)r * srb;
            uint16_t hd[2];
            memcpy(hd, rp, 4u);
            int dsc_z = (hd[0] & 0x7FFFu) == 0u;
            int dmn_z = (hd[1] & 0x7FFFu) == 0u;
            const uint8_t *sc8 = rp + 4u;
            const uint8_t *mn8 = sc8 + nb;
            for (int b = 0; b < nb; b++) {
                if ((dsc_z || sc8[b] == 0u) && (dmn_z || mn8[b] == 0u)) z++;
            }
        }
    } else if (src_type == WT_TQ2) {
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = src + (size_t)r * srb;
            float rd;
            memcpy(&rd, rp, 4u);
            if (rd == 0.0f) {
                z += (uint64_t)nb;
                continue;
            }
            const uint8_t *sc = rp + 4u;
            const uint8_t *qs = sc + (size_t)nb * 2u;
            for (int b = 0; b < nb; b++) {
                uint16_t h;
                memcpy(&h, sc + (size_t)b * 2u, 2u);
                if ((h & 0x7FFFu) == 0u) {
                    z++;
                    continue;
                }
                const uint8_t *qb = qs + (size_t)b * 8u;
                int all_zero = 1;
                for (int k = 0; k < 8; k++) {
                    if (qb[k] != 0x55u) { all_zero = 0; break; } /* code 1 = trit 0 -> 01010101 = 0x55 */
                }
                if (all_zero) z++;
            }
        }
    } else {
        return 0;
    }

    if (out_zero_blocks)  *out_zero_blocks  = z;
    if (out_total_blocks) *out_total_blocks = tot;
    return 0;
}

int lut_build_zero_bitmap(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                          uint32_t tile_rows, uint8_t *dst_bitmap, size_t dst_cap) {
    if (!src || !dst_bitmap || (src_type != WT_Q2A && src_type != WT_Q3)) return -1;
    int kind = (src_type == WT_Q3) ? LUT_KIND_BP4_Q3 : LUT_KIND_BP4_Q2A;
    uint64_t need = lut_zero_bitmap_bytes(kind, tile_rows, rows, cols);
    uint64_t tmap_sz = lut_zero_tile_map_bytes(kind, tile_rows, rows, cols);
    if (!need || need > (uint64_t)dst_cap) return -1;

    size_t srb = weight_row_bytes((int)src_type, cols);
    int nb = cols / QBLOCK;
    int ngrp = nb / 8;
    int64_t n_tiles = rows / (int64_t)tile_rows;
    int64_t rows_tiled = n_tiles * (int64_t)tile_rows;
    uint8_t *tmap = dst_bitmap;
    uint8_t *rmap = dst_bitmap + (size_t)tmap_sz;
    memset(tmap, 0, (size_t)tmap_sz);

    for (int64_t r = 0; r < rows_tiled; r++) {
        const uint8_t *rp = src + (size_t)r * srb;
        uint16_t hd[2];
        memcpy(hd, rp, 4u);
        int dsc_z = (hd[0] & 0x7FFFu) == 0u;
        int dmn_z = (hd[1] & 0x7FFFu) == 0u;
        const uint8_t *sc8 = rp + 4u;
        const uint8_t *mn8 = sc8 + nb;
        int64_t ti = r / (int64_t)tile_rows;
        uint8_t *r_dst = rmap + (size_t)r * (size_t)ngrp;
        uint8_t *t_dst = tmap + (size_t)ti * (size_t)ngrp;
        for (int g = 0; g < ngrp; g++) {
            uint8_t mask = 0u;
            for (int k = 0; k < 8; k++) {
                int b = g * 8 + k;
                if (!((dsc_z || sc8[b] == 0u) && (dmn_z || mn8[b] == 0u))) {
                    mask |= (uint8_t)(1u << k);
                }
            }
            r_dst[g] = mask;
            t_dst[g] |= mask;
        }
    }
    return 0;
}

int lut_compile_bp4_tensor(const uint8_t *src, int64_t rows, int cols, uint32_t src_type,
                           uint32_t tile_rows, uint8_t *dst, size_t dst_cap, int use_pool) {
    int isa_tag = (tile_rows == 16u) ? LUT_ISA_X86_AVX2 : LUT_ISA_ARM_NEON;
    int kind = lut_kind_for_wire_isa((int)src_type, isa_tag);
    return lut_compile_tensor_kind(src, rows, cols, src_type, (uint32_t)kind, tile_rows, dst, dst_cap, use_pool);
}

/* -------------------------------------------------------------------------
 * 5. Canonical tensor collector & descriptor SHA-256 key
 * ------------------------------------------------------------------------- */

static int lc_skip_vklm_name(const char *name) {
    if (!name || !name[0]) return 1;
    if (!strcmp(name, "embed_tokens.weight") ||
        !strcmp(name, "embed_tokens_per_layer.weight")) return 1;
    if (strstr(name, ".ple.engram.") != NULL) return 1;
    if (strstr(name, ".c_in") != NULL || strstr(name, ".c_out") != NULL ||
        strstr(name, ".c_gu") != NULL || strstr(name, ".c_down") != NULL) return 1;
    return 0;
}

int lut_collect_vklm_tensors(const VkllmTensor *dir, uint32_t ndir, uint64_t mf_size,
                             uint32_t tile_rows, int include_q4,
                             LutSourceTensor **out_list, size_t *out_n) {
    if (!out_list || !out_n) return -1;
    *out_list = NULL;
    *out_n = 0;
    if (!dir || !ndir || (tile_rows != 4u && tile_rows != 16u)) return 0;

    int isa_tag = (tile_rows == 16u) ? LUT_ISA_X86_AVX2 : LUT_ISA_ARM_NEON;
    LutSourceTensor *list = NULL;
    size_t n = 0, cap = 0;
    for (uint32_t i = 0; i < ndir; i++) {
        const VkllmTensor *t = &dir[i];
        if (t->ndim < 2u || t->ndim > 4u) continue;
        if (t->type != WT_Q2A && t->type != WT_Q3 && t->type != WT_TQ2 &&
            !(include_q4 && (t->type == WT_Q4 || t->type == WT_RP_Q4))) continue;
        if (lc_skip_vklm_name(t->name)) continue;

        uint64_t ucols = t->shape[t->ndim - 1u];
        if (ucols == 0u || ucols > (uint64_t)INT_MAX) continue;
        int cols = (int)ucols;

        uint64_t urows = 1u;
        int overflow = 0;
        for (uint32_t d = 0; d + 1u < t->ndim; d++) {
            if (!t->shape[d] || urows > UINT64_MAX / t->shape[d]) { overflow = 1; break; }
            urows *= t->shape[d];
        }
        if (overflow || urows == 0u || urows > (uint64_t)INT64_MAX) continue;
        int64_t rows = (int64_t)urows;
        if (t->type == WT_RP_Q4 && (cols < 256 || (cols % 256) != 0 || (rows & 3) != 0)) continue;

        int kind = lut_kind_for_wire_isa((int)t->type, isa_tag);
        size_t src_rb = weight_row_bytes((int)t->type, cols);
        if (kind == LUT_KIND_NONE || !src_rb || urows > UINT64_MAX / (uint64_t)src_rb) continue;
        uint64_t full_bytes = urows * (uint64_t)src_rb;
        if (t->nbytes != full_bytes) continue;
        if (t->offset > mf_size || full_bytes > mf_size - t->offset) continue;
        if (!lut_tile_bytes(kind, tile_rows, rows, cols)) continue;

        if (n == cap) {
            size_t ncap = cap ? cap * 2u : 64u;
            LutSourceTensor *tmp = (LutSourceTensor *)realloc(list, ncap * sizeof(*tmp));
            if (!tmp) { free(list); return -1; }
            list = tmp;
            cap = ncap;
        }
        list[n].src_off  = t->offset;
        list[n].rows     = rows;
        list[n].cols     = cols;
        list[n].src_type = t->type;
        n++;
    }
    *out_list = list;
    *out_n = n;
    return 0;
}

static int lc_cmp_src_tensor(const void *a, const void *b) {
    const LutSourceTensor *x = (const LutSourceTensor *)a;
    const LutSourceTensor *y = (const LutSourceTensor *)b;
    if (x->src_off < y->src_off) return -1;
    if (x->src_off > y->src_off) return  1;
    if (x->src_type < y->src_type) return -1;
    if (x->src_type > y->src_type) return  1;
    if (x->rows < y->rows) return -1;
    if (x->rows > y->rows) return  1;
    if (x->cols < y->cols) return -1;
    if (x->cols > y->cols) return  1;
    return 0;
}

/* Filter, sort ascending by src_off, deduplicate identical entries, and verify non-overlap. */
static int lc_canonicalize_tensors(const LutCacheSpec *spec, uint32_t tile_rows,
                                   LutSourceTensor **out_list, size_t *out_n) {
    *out_list = NULL;
    *out_n = 0;
    if (!spec || !spec->src_mf || !spec->src_mf->base || !spec->src_mf->size) return -1;
    if (!spec->tensors || !spec->n_tensors) return 0;

    LutSourceTensor *tmp = (LutSourceTensor *)malloc(spec->n_tensors * sizeof(*tmp));
    if (!tmp) return -1;
    size_t n = 0;
    for (size_t i = 0; i < spec->n_tensors; i++) {
        const LutSourceTensor *t = &spec->tensors[i];
        int kind = lut_kind_for_wire_isa((int)t->src_type, (int)spec->isa_tag);
        if (kind == LUT_KIND_NONE) continue;
        if (t->src_type == WT_RP_Q4 && (t->cols < 256 || (t->cols % 256) != 0 || (t->rows & 3) != 0)) continue;
        size_t src_rb = weight_row_bytes((int)t->src_type, t->cols);
        if (!src_rb || t->rows <= 0 || (uint64_t)t->rows > UINT64_MAX / (uint64_t)src_rb) continue;
        uint64_t full_bytes = (uint64_t)t->rows * (uint64_t)src_rb;
        if (t->src_off > spec->src_mf->size || full_bytes > spec->src_mf->size - t->src_off) continue;
        if (!lut_tile_bytes(kind, tile_rows, t->rows, t->cols)) continue;
        tmp[n++] = *t;
    }
    if (!n) { free(tmp); return 0; }

    qsort(tmp, n, sizeof(*tmp), lc_cmp_src_tensor);

    size_t u = 0;
    uint64_t prev_end = 0u;
    for (size_t i = 0; i < n; i++) {
        if (u > 0u &&
            tmp[i].src_off == tmp[u - 1u].src_off &&
            tmp[i].rows == tmp[u - 1u].rows &&
            tmp[i].cols == tmp[u - 1u].cols &&
            tmp[i].src_type == tmp[u - 1u].src_type) {
            continue;
        }
        size_t src_rb = weight_row_bytes((int)tmp[i].src_type, tmp[i].cols);
        uint64_t full_bytes = (uint64_t)tmp[i].rows * (uint64_t)src_rb;
        if (u > 0u && tmp[i].src_off < prev_end) {
            free(tmp);
            return -1;
        }
        prev_end = tmp[i].src_off + full_bytes;
        tmp[u++] = tmp[i];
    }
    if (u > VKLUT_MAX_TENSORS) {
        free(tmp);
        return -1;
    }
    *out_list = tmp;
    *out_n = u;
    return 0;
}

static void lc_compute_cache_key(const LutCacheSpec *spec,
                                 const LutSourceTensor *canon, size_t n_canon,
                                 uint8_t out_key[32]) {
    LutSha256Ctx ctx;
    lc_sha256_init(&ctx);
    static const char tag[] = "VKLUT_KEY_V1";
    lc_sha256_update(&ctx, tag, 12u);

    uint32_t meta32[4] = { VKLUT_VERSION, VKLUT_COMPILER_VER, spec->isa_tag, (uint32_t)n_canon };
    lc_sha256_update(&ctx, meta32, sizeof(meta32));
    uint64_t sz = spec->src_mf->size;
    lc_sha256_update(&ctx, &sz, sizeof(sz));

    size_t head = (sz < 65536u) ? (size_t)sz : 65536u;
    lc_sha256_update(&ctx, spec->src_mf->base, head);
    if (sz > 65536u) {
        size_t tail = (sz - head < 65536u) ? (size_t)(sz - head) : 65536u;
        lc_sha256_update(&ctx, spec->src_mf->base + (sz - tail), tail);
    }

    for (size_t i = 0; i < n_canon; i++) {
        uint64_t rec[5] = {
            canon[i].src_off,
            (uint64_t)canon[i].rows,
            (uint64_t)(uint32_t)canon[i].cols,
            (uint64_t)canon[i].src_type,
            (uint64_t)(uint32_t)lut_kind_for_wire_isa((int)canon[i].src_type, (int)spec->isa_tag)
        };
        lc_sha256_update(&ctx, rec, sizeof(rec));
    }
    lc_sha256_final(&ctx, out_key);
}

static int lc_format_vklut_path(const char *cache_dir, const uint8_t key[32],
                                char *out_path, size_t path_cap,
                                char *out_name, size_t name_cap) {
    static const char hex[] = "0123456789abcdef";
    char name[48];
    memcpy(name, "lut_", 4u);
    for (int i = 0; i < 16; i++) {
        name[4 + 2 * i]     = hex[key[i] >> 4];
        name[4 + 2 * i + 1] = hex[key[i] & 0x0Fu];
    }
    memcpy(name + 36, ".vklut", 7u); /* includes NUL */

    if (out_name && name_cap > 0u) {
        if (strlen(name) >= name_cap) return -1;
        strcpy(out_name, name);
    }
    if (out_path && path_cap > 0u) {
#ifdef _WIN32
        int n = snprintf(out_path, path_cap, "%s\\%s", cache_dir, name);
#else
        int n = snprintf(out_path, path_cap, "%s/%s", cache_dir, name);
#endif
        if (n <= 0 || (size_t)n >= path_cap) return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 6. Bounded LRU Eviction Journal (vklut_journal.bin)
 * ------------------------------------------------------------------------- */

#define VKLUT_JRN_MAGIC   "VKLJRN01"
#define VKLUT_JRN_VERSION 1u
#define VKLUT_JRN_MAX     256u

typedef struct {
    char     filename[96];
    uint64_t size_bytes;
    int64_t  last_used;
} LutJrnEnt;

typedef struct {
    char      magic[8];
    uint32_t  version;
    uint32_t  n_entries;
    LutJrnEnt entries[VKLUT_JRN_MAX];
} LutJrnFile;

static int lc_jrn_path(const char *cache_dir, char *out, size_t cap) {
#ifdef _WIN32
    int n = snprintf(out, cap, "%s\\vklut_journal.bin", cache_dir);
#else
    int n = snprintf(out, cap, "%s/vklut_journal.bin", cache_dir);
#endif
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int lc_join_cache_file(const char *cache_dir, const char *filename, char *out, size_t cap) {
    if (!filename || !filename[0] || strchr(filename, '/') || strchr(filename, '\\') ||
        strstr(filename, "..")) return -1;
#ifdef _WIN32
    int n = snprintf(out, cap, "%s\\%s", cache_dir, filename);
#else
    int n = snprintf(out, cap, "%s/%s", cache_dir, filename);
#endif
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static void lc_jrn_load(const char *cache_dir, LutJrnFile *jrn) {
    memset(jrn, 0, sizeof(*jrn));
    memcpy(jrn->magic, VKLUT_JRN_MAGIC, 8u);
    jrn->version = VKLUT_JRN_VERSION;

    char jpath[1088];
    if (lc_jrn_path(cache_dir, jpath, sizeof(jpath)) != 0) return;
    FILE *f = fopen_utf8(jpath, "rb");
    if (!f) return;

    LutJrnFile tmp;
    size_t got = fread(&tmp, 1u, sizeof(tmp), f);
    fclose(f);
    if (got != sizeof(tmp)) return;
    if (memcmp(tmp.magic, VKLUT_JRN_MAGIC, 8u) != 0 ||
        tmp.version != VKLUT_JRN_VERSION || tmp.n_entries > VKLUT_JRN_MAX) return;

    /* Prune stale entries whose .vklut files no longer exist on disk. */
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < tmp.n_entries; i++) {
        LutJrnEnt e = tmp.entries[i];
        e.filename[sizeof(e.filename) - 1u] = '\0';
        char fpath[1152];
        if (lc_join_cache_file(cache_dir, e.filename, fpath, sizeof(fpath)) != 0) continue;
        uint64_t fsz = file_size_utf8(fpath);
        if (!fsz) continue;
        e.size_bytes = fsz;
        jrn->entries[kept++] = e;
    }
    jrn->n_entries = kept;
}

static void lc_jrn_save(const char *cache_dir, const LutJrnFile *jrn) {
    char jpath[1088];
    if (lc_jrn_path(cache_dir, jpath, sizeof(jpath)) != 0) return;
    (void)atomic_write_utf8(jpath, jrn, sizeof(*jrn));
}

static void lc_jrn_touch(const char *cache_dir, const char *filename, uint64_t size_bytes) {
    LutJrnFile jrn;
    lc_jrn_load(cache_dir, &jrn);
    int64_t now = (int64_t)time(NULL);
    for (uint32_t i = 0; i < jrn.n_entries; i++) {
        if (!strcmp(jrn.entries[i].filename, filename)) {
            jrn.entries[i].size_bytes = size_bytes;
            jrn.entries[i].last_used = now;
            lc_jrn_save(cache_dir, &jrn);
            return;
        }
    }
    if (jrn.n_entries == VKLUT_JRN_MAX) {
        /* Evict oldest journal slot. */
        uint32_t oldest = 0u;
        for (uint32_t i = 1u; i < jrn.n_entries; i++) {
            if (jrn.entries[i].last_used < jrn.entries[oldest].last_used) oldest = i;
        }
        char fpath[1152];
        if (lc_join_cache_file(cache_dir, jrn.entries[oldest].filename, fpath, sizeof(fpath)) == 0) {
            (void)history_unlink(fpath);
        }
        jrn.entries[oldest] = jrn.entries[--jrn.n_entries];
    }
    LutJrnEnt *dst = &jrn.entries[jrn.n_entries++];
    memset(dst, 0, sizeof(*dst));
    snprintf(dst->filename, sizeof(dst->filename), "%s", filename);
    dst->size_bytes = size_bytes;
    dst->last_used = now;
    lc_jrn_save(cache_dir, &jrn);
}

static int lc_jrn_evict_for(const char *cache_dir, const char *target_filename,
                            uint64_t new_bytes, uint64_t max_cache_bytes, int force_allow_cap) {
    if (!max_cache_bytes) return -1;
    LutJrnFile jrn;
    lc_jrn_load(cache_dir, &jrn);

    /* Compute current size of other .vklut files. */
    uint64_t used_other = 0u;
    uint32_t other_count = 0u;
    for (uint32_t i = 0; i < jrn.n_entries; i++) {
        if (!strcmp(jrn.entries[i].filename, target_filename)) continue;
        used_other += jrn.entries[i].size_bytes;
        other_count++;
    }

    while (other_count > 0u &&
           (new_bytes > max_cache_bytes || used_other > max_cache_bytes - new_bytes)) {
        uint32_t oldest = UINT32_MAX;
        for (uint32_t i = 0; i < jrn.n_entries; i++) {
            if (!strcmp(jrn.entries[i].filename, target_filename)) continue;
            if (oldest == UINT32_MAX || jrn.entries[i].last_used < jrn.entries[oldest].last_used) {
                oldest = i;
            }
        }
        if (oldest == UINT32_MAX) break;
        char fpath[1152];
        if (lc_join_cache_file(cache_dir, jrn.entries[oldest].filename, fpath, sizeof(fpath)) == 0) {
            (void)history_unlink(fpath);
        }
        used_other -= jrn.entries[oldest].size_bytes;
        jrn.entries[oldest] = jrn.entries[--jrn.n_entries];
        other_count--;
    }

    lc_jrn_save(cache_dir, &jrn);

    if (new_bytes > max_cache_bytes) {
        if (!force_allow_cap) return -1;
        fprintf(stderr, "note: lut_cache: compiled sidecar (%.2f GB) exceeds lut_cache_max_mb cap (%.2f GB); "
                        "evicted older caches (raise --lut-cache-max-mb to keep multiple models)\n",
                (double)new_bytes / 1e9, (double)max_cache_bytes / 1e9);
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 7. LutCache object, strict validation, atomic compilation, and lookup
 * ------------------------------------------------------------------------- */

static int lc_fail_why(char *why, size_t cap, const char *msg) {
    if (why && cap > 0u) snprintf(why, cap, "%s", msg);
    return -1;
}

static int lc_check_zeroes(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (p[i] != 0u) return 0;
    }
    return 1;
}

static int lc_validate_mapped(const MappedFile *mf, const LutCacheSpec *spec,
                              uint32_t tile_rows, LutCacheHdr *out_hdr,
                              char *why, size_t why_cap) {
    if (!mf || !mf->base || mf->size < sizeof(LutCacheHdr)) {
        return lc_fail_why(why, why_cap, "truncated VKLUT001 header");
    }
    LutCacheHdr hdr;
    memcpy(&hdr, mf->base, sizeof(hdr));
    if (memcmp(hdr.magic, VKLUT_MAGIC, 8u) != 0) {
        return lc_fail_why(why, why_cap, "invalid VKLUT001 magic");
    }
    if (hdr.version != VKLUT_VERSION || hdr.compiler_ver != VKLUT_COMPILER_VER) {
        return lc_fail_why(why, why_cap, "incompatible VKLUT001 version or compiler");
    }
    if (hdr.isa_tag != spec->isa_tag) {
        return lc_fail_why(why, why_cap, "VKLUT001 ISA mismatch");
    }
    if (hdr.n_entries == 0u || hdr.n_entries > VKLUT_MAX_TENSORS) {
        return lc_fail_why(why, why_cap, "VKLUT001 entry count out of bounds");
    }
    if (hdr.reserved[0] != 0u || hdr.reserved[1] != 0u) {
        return lc_fail_why(why, why_cap, "VKLUT001 non-zero reserved header fields");
    }
    if (hdr.src_size != spec->src_mf->size || hdr.total_size != mf->size) {
        return lc_fail_why(why, why_cap, "VKLUT001 source or file size mismatch");
    }
    if ((hdr.dir_offset & 63u) != 0u ||
        hdr.dir_offset < sizeof(LutCacheHdr) || hdr.dir_offset > hdr.total_size) {
        return lc_fail_why(why, why_cap, "VKLUT001 directory offset invalid");
    }
    uint64_t dir_bytes = (uint64_t)hdr.n_entries * (uint64_t)sizeof(LutCacheEnt);
    if (hdr.total_size - hdr.dir_offset != dir_bytes) {
        return lc_fail_why(why, why_cap, "VKLUT001 directory extent mismatch");
    }

    const LutCacheEnt *ents = (const LutCacheEnt *)(mf->base + hdr.dir_offset);
    uint8_t actual_hdr_sha[32];
    lc_compute_header_sha256(&hdr, ents, actual_hdr_sha);
    if (memcmp(actual_hdr_sha, hdr.header_sha256, 32u) != 0) {
        return lc_fail_why(why, why_cap, "VKLUT001 header SHA-256 mismatch");
    }

    if (spec->verify_pkg_sha || lc_env_flag_on("VKLLM_LUT_VERIFY")) {
        uint8_t actual_pkg_sha[32];
        if (model_sha256(spec->src_mf, actual_pkg_sha, NULL, NULL) != 0 ||
            memcmp(actual_pkg_sha, hdr.package_sha256, 32u) != 0) {
            return lc_fail_why(why, why_cap, "VKLUT001 source package SHA-256 mismatch");
        }
    }

    uint64_t expected_lut_off = sizeof(LutCacheHdr);
    uint64_t prev_src_end = 0u;
    for (uint32_t i = 0; i < hdr.n_entries; i++) {
        LutCacheEnt ent;
        memcpy(&ent, mf->base + hdr.dir_offset + (uint64_t)i * sizeof(LutCacheEnt), sizeof(ent));
        if ((ent.flags & ~LUT_F_ZERO_BITMAP) != 0u) {
            return lc_fail_why(why, why_cap, "VKLUT001 unsupported entry flags");
        }
        if ((ent.flags & LUT_F_ZERO_BITMAP) != 0u &&
            ent.lut_kind != LUT_KIND_BP4_Q2A && ent.lut_kind != LUT_KIND_BP4_Q3) {
            return lc_fail_why(why, why_cap, "VKLUT001 zero bitmap flag on non-asymmetric entry");
        }
        if ((ent.lut_off & 63u) != 0u || ent.lut_off != expected_lut_off ||
            ent.lut_off > hdr.dir_offset || ent.nbytes == 0u ||
            ent.nbytes > hdr.dir_offset - ent.lut_off) {
            return lc_fail_why(why, why_cap, "VKLUT001 entry offset or length invalid");
        }
        int expected_kind = lut_kind_for_wire_isa((int)ent.src_type, (int)spec->isa_tag);
        if (expected_kind == LUT_KIND_NONE || ent.lut_kind != (uint32_t)expected_kind) {
            return lc_fail_why(why, why_cap, "VKLUT001 unsupported entry wire type or kind");
        }
        if (ent.rows <= 0 || ent.cols <= 0 || ent.cols > (1 << 20)) {
            return lc_fail_why(why, why_cap, "VKLUT001 invalid entry dimensions");
        }
        if (ent.src_type == WT_RP_Q4 && (ent.cols < 256 || (ent.cols % 256) != 0 || (ent.rows & 3) != 0)) {
            return lc_fail_why(why, why_cap, "VKLUT001 invalid WT_RP_Q4 dimensions");
        }
        uint64_t need = lut_tile_bytes((int)ent.lut_kind, tile_rows, ent.rows, (int)ent.cols);
        uint64_t bm_need = (ent.flags & LUT_F_ZERO_BITMAP)
                         ? lut_zero_bitmap_bytes((int)ent.lut_kind, tile_rows, ent.rows, (int)ent.cols) : 0u;
        if (!need || bm_need > UINT64_MAX - need || ent.nbytes != need + bm_need) {
            return lc_fail_why(why, why_cap, "VKLUT001 entry payload byte count mismatch");
        }
        size_t src_rb = weight_row_bytes((int)ent.src_type, (int)ent.cols);
        if (!src_rb || (uint64_t)ent.rows > UINT64_MAX / (uint64_t)src_rb) {
            return lc_fail_why(why, why_cap, "VKLUT001 source size overflow");
        }
        uint64_t src_bytes = (uint64_t)ent.rows * (uint64_t)src_rb;
        if (ent.src_off > spec->src_mf->size || src_bytes > spec->src_mf->size - ent.src_off) {
            return lc_fail_why(why, why_cap, "VKLUT001 entry source offset out of bounds");
        }
        if (i > 0u && ent.src_off < prev_src_end) {
            return lc_fail_why(why, why_cap, "VKLUT001 unsorted or overlapping source ranges");
        }
        prev_src_end = ent.src_off + src_bytes;

        uint64_t next_off = ent.lut_off + ent.nbytes;
        uint64_t pad = (64u - (next_off & 63u)) & 63u;
        if (pad > hdr.dir_offset - next_off || !lc_check_zeroes(mf->base + next_off, (size_t)pad)) {
            return lc_fail_why(why, why_cap, "VKLUT001 non-zero or truncated alignment padding");
        }
        expected_lut_off = next_off + pad;
    }
    if (expected_lut_off != hdr.dir_offset) {
        return lc_fail_why(why, why_cap, "VKLUT001 payload end does not match directory offset");
    }

    if (out_hdr) *out_hdr = hdr;
    return 0;
}

int lut_cache_open(const LutCacheSpec *spec, LutCache *out, char *why, size_t why_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (why && why_cap > 0u) why[0] = '\0';
    if (!spec || !out || !spec->cache_dir || !spec->cache_dir[0] || !spec->src_mf) {
        return lc_fail_why(why, why_cap, "invalid LutCacheSpec");
    }
    uint32_t tile_rows = lut_isa_tile_rows((int)spec->isa_tag);
    if (!tile_rows) return lc_fail_why(why, why_cap, "unsupported LUT ISA tag");

    LutSourceTensor *canon = NULL;
    size_t n_canon = 0u;
    if (lc_canonicalize_tensors(spec, tile_rows, &canon, &n_canon) != 0) {
        return lc_fail_why(why, why_cap, "invalid or overlapping source tensor descriptors");
    }
    if (!n_canon) {
        free(canon);
        return 1; /* nothing eligible -> cache miss */
    }

    uint8_t key[32];
    lc_compute_cache_key(spec, canon, n_canon, key);
    free(canon);

    char vklut_path[1152], filename[64];
    if (lc_format_vklut_path(spec->cache_dir, key, vklut_path, sizeof(vklut_path),
                             filename, sizeof(filename)) != 0) {
        return lc_fail_why(why, why_cap, "cache path too long");
    }
    if (!file_size_utf8(vklut_path)) {
        return 1; /* cache miss */
    }

    if (map_file(vklut_path, &out->mf) != 0) {
        return lc_fail_why(why, why_cap, "could not map .vklut sidecar");
    }

    if (lc_validate_mapped(&out->mf, spec, tile_rows, &out->hdr, why, why_cap) != 0) {
        unmap_file(&out->mf);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    out->tile_rows      = tile_rows;
    out->active         = 1u;
    out->verify_all_crc = (spec->verify_pkg_sha || lc_env_flag_on("VKLLM_LUT_VERIFY")) ? 1u : 0u;

    /* Best-effort LRU touch (a read-only cache dir never blocks open). */
    lc_jrn_touch(spec->cache_dir, filename, out->mf.size);
    return 0;
}

typedef struct {
    const LutCacheSpec    *spec;
    const LutSourceTensor *canon;
    size_t                 n_canon;
    uint32_t               tile_rows;
    LutCacheHdr            hdr;
    LutCacheEnt           *ents;
    int                  (*cancel)(void *);
    void                  *cancel_ctx;
} LutWriteCtx;

static int lc_write_stream_cb(FILE *f, void *vctx) {
    LutWriteCtx *w = (LutWriteCtx *)vctx;
    static const uint8_t zpad[64] = {0};

    /* Write placeholder header (header_sha256 will be finalized at end). */
    memset(w->hdr.header_sha256, 0, sizeof(w->hdr.header_sha256));
    if (fwrite(&w->hdr, sizeof(w->hdr), 1u, f) != 1u) return -1;

    /* Bounded <= 32 MiB streaming scratch buffer so huge 3D MoE tensors never spike RAM. */
    const size_t max_chunk_cap = (size_t)32u << 20;
    size_t scratch_cap = 0u;
    for (size_t i = 0; i < w->n_canon; i++) {
        size_t need = (w->ents[i].nbytes > (uint64_t)max_chunk_cap)
                    ? max_chunk_cap : (size_t)w->ents[i].nbytes;
        if (need > scratch_cap) scratch_cap = need;
    }
    if (scratch_cap < 4096u) scratch_cap = 4096u;
    uint8_t *scratch = (uint8_t *)aligned_alloc64(scratch_cap);
    if (!scratch) return -1;

    int rc = 0;
    uint64_t written_bytes = 0u;
    int next_pct = 25;
    int show_progress = w->hdr.total_size >= (UINT64_C(512) << 20);
    for (size_t i = 0; i < w->n_canon && rc == 0; i++) {
        if (w->cancel && w->cancel(w->cancel_ctx)) { rc = -1; break; }
        const LutSourceTensor *t = &w->canon[i];
        LutCacheEnt *ent = &w->ents[i];
        size_t src_rb = weight_row_bytes((int)t->src_type, t->cols);
        size_t dst_rb = lut_bp4_row_bytes((int)ent->lut_kind, t->cols);
        size_t src_tile_stride = (size_t)w->tile_rows * src_rb;
        size_t dst_tile_stride = (size_t)w->tile_rows * dst_rb;
        if (!src_tile_stride || !dst_tile_stride) { rc = -1; break; }

        /* Ensure scratch can hold at least 1 tile even for extraordinarily wide matrices. */
        if (dst_tile_stride > scratch_cap) {
            aligned_free(scratch);
            scratch_cap = dst_tile_stride;
            scratch = (uint8_t *)aligned_alloc64(scratch_cap);
            if (!scratch) { rc = -1; break; }
        }

        uint64_t base_tile_bytes = lut_tile_bytes((int)ent->lut_kind, w->tile_rows, t->rows, t->cols);
        if (!base_tile_bytes) { rc = -1; break; }
        int64_t total_tiles = (int64_t)(base_tile_bytes / (uint64_t)dst_tile_stride);
        int64_t batch_tiles = (int64_t)(scratch_cap / dst_tile_stride);
        if (batch_tiles < 1) batch_tiles = 1;

        uint32_t crc = 0u;
        int64_t done_tiles = 0;
        while (done_tiles < total_tiles) {
            if (w->cancel && w->cancel(w->cancel_ctx)) { rc = -1; break; }
            int64_t cur_tiles = total_tiles - done_tiles;
            if (cur_tiles > batch_tiles) cur_tiles = batch_tiles;
            size_t chunk_bytes = (size_t)cur_tiles * dst_tile_stride;
            const uint8_t *src_ptr = w->spec->src_mf->base + t->src_off +
                                     (size_t)done_tiles * src_tile_stride;
            if (lut_compile_tensor_kind(src_ptr, cur_tiles * (int64_t)w->tile_rows,
                                        t->cols, t->src_type, ent->lut_kind, w->tile_rows,
                                        scratch, scratch_cap, 1) != 0) {
                rc = -1;
                break;
            }
            crc = lut_crc32c(crc, scratch, chunk_bytes);
            if (fwrite(scratch, 1u, chunk_bytes, f) != chunk_bytes) {
                rc = -1;
                break;
            }
            done_tiles += cur_tiles;
            written_bytes += (uint64_t)chunk_bytes;
            if (show_progress && next_pct <= 75 &&
                written_bytes * 100u >= (uint64_t)next_pct * w->hdr.total_size) {
                fprintf(stderr, "lut_cache:  %d%% (%.2f / %.2f GB)...\n",
                        next_pct, (double)written_bytes / 1e9, (double)w->hdr.total_size / 1e9);
                next_pct += 25;
            }
        }
        if (rc != 0) break;

        if ((ent->flags & LUT_F_ZERO_BITMAP) != 0u) {
            uint64_t bm_bytes = lut_zero_bitmap_bytes((int)ent->lut_kind, w->tile_rows, t->rows, t->cols);
            uint8_t *bm_buf = bm_bytes ? (uint8_t *)malloc((size_t)bm_bytes) : NULL;
            if (!bm_buf ||
                lut_build_zero_bitmap(w->spec->src_mf->base + t->src_off, t->rows, t->cols,
                                      t->src_type, w->tile_rows, bm_buf, (size_t)bm_bytes) != 0 ||
                fwrite(bm_buf, 1u, (size_t)bm_bytes, f) != (size_t)bm_bytes) {
                free(bm_buf);
                rc = -1;
                break;
            }
            crc = lut_crc32c(crc, bm_buf, (size_t)bm_bytes);
            written_bytes += bm_bytes;
            free(bm_buf);
        }

        ent->payload_crc32c = crc;
        size_t pad = (size_t)((64u - (ent->nbytes & 63u)) & 63u);
        if (pad && fwrite(zpad, 1u, pad, f) != pad) { rc = -1; break; }
    }

    aligned_free(scratch);
    if (rc != 0) return -1;

    if (fwrite(w->ents, sizeof(LutCacheEnt), w->n_canon, f) != w->n_canon) return -1;

    lc_compute_header_sha256(&w->hdr, w->ents, w->hdr.header_sha256);
    if (fseek64(f, 0, SEEK_SET) != 0) return -1;
    if (fwrite(&w->hdr, sizeof(w->hdr), 1u, f) != 1u) return -1;
    return 0;
}

int lut_cache_compile_and_commit(const LutCacheSpec *spec,
                                 int (*cancel)(void *), void *ctx,
                                 char *out_path, size_t out_path_cap) {
    if (!spec || !spec->cache_dir || !spec->cache_dir[0] || !spec->src_mf) return -1;
    uint32_t tile_rows = lut_isa_tile_rows((int)spec->isa_tag);
    if (!tile_rows) return -1;

    LutSourceTensor *canon = NULL;
    size_t n_canon = 0u;
    if (lc_canonicalize_tensors(spec, tile_rows, &canon, &n_canon) != 0 || !n_canon) {
        free(canon);
        return -1;
    }

    uint8_t key[32];
    lc_compute_cache_key(spec, canon, n_canon, key);

    char vklut_path[1152], filename[64];
    if (lc_format_vklut_path(spec->cache_dir, key, vklut_path, sizeof(vklut_path),
                             filename, sizeof(filename)) != 0) {
        free(canon);
        return -1;
    }

    LutCacheEnt *ents = (LutCacheEnt *)calloc(n_canon, sizeof(*ents));
    if (!ents) { free(canon); return -1; }

    uint64_t off = sizeof(LutCacheHdr);
    int ok = 1;
    uint64_t audit_z = 0u, audit_tot = 0u;
    size_t bm_emitted = 0u;
    for (size_t i = 0; i < n_canon; i++) {
        int kind = lut_kind_for_wire_isa((int)canon[i].src_type, (int)spec->isa_tag);
        uint64_t nb = lut_tile_bytes(kind, tile_rows, canon[i].rows, canon[i].cols);
        uint32_t eflags = 0u;
        uint64_t bm_sz = 0u;
        if (kind == LUT_KIND_BP4_Q2A || kind == LUT_KIND_BP4_Q3) {
            uint64_t tz = 0u, ttot = 0u;
            if (lut_audit_zero_blocks(spec->src_mf->base + canon[i].src_off,
                                      canon[i].rows, canon[i].cols, canon[i].src_type, &tz, &ttot) == 0) {
                audit_z += tz;
                audit_tot += ttot;
                if (ttot > 0u && tz * 100u > ttot * LUT_ZERO_SKIP_MIN_PCT) {
                    bm_sz = lut_zero_bitmap_bytes(kind, tile_rows, canon[i].rows, canon[i].cols);
                    if (bm_sz > 0u) {
                        eflags = LUT_F_ZERO_BITMAP;
                        bm_emitted++;
                    }
                }
            }
        }
        if (!nb || bm_sz > UINT64_MAX - nb || (nb + bm_sz) > UINT64_MAX - off) { ok = 0; break; }
        ents[i].src_off  = canon[i].src_off;
        ents[i].lut_off  = off;
        ents[i].nbytes   = nb + bm_sz;
        ents[i].rows     = canon[i].rows;
        ents[i].cols     = (int64_t)canon[i].cols;
        ents[i].src_type = canon[i].src_type;
        ents[i].lut_kind = (uint32_t)kind;
        ents[i].payload_crc32c = 0u;
        ents[i].flags    = eflags;

        off += nb + bm_sz;
        uint64_t pad = (64u - (off & 63u)) & 63u;
        if (pad > UINT64_MAX - off) { ok = 0; break; }
        off += pad;
    }
    if (audit_tot > 0u) {
        fprintf(stderr, "lut_cache: zero-block audit: %" PRIu64 " / %" PRIu64 " blocks (%.2f%%), "
                        "LUT_F_ZERO_BITMAP emitted on %zu tensor(s) (gate > %u%%)\n",
                audit_z, audit_tot, 100.0 * (double)audit_z / (double)audit_tot,
                bm_emitted, (unsigned)LUT_ZERO_SKIP_MIN_PCT);
    }
    uint64_t dir_bytes = (uint64_t)n_canon * (uint64_t)sizeof(LutCacheEnt);
    if (!ok || dir_bytes > UINT64_MAX - off) {
        free(ents);
        free(canon);
        return -1;
    }
    uint64_t total_size = off + dir_bytes;

    if (lc_jrn_evict_for(spec->cache_dir, filename, total_size,
                         spec->max_cache_bytes, spec->force_allow_cap) != 0) {
        free(ents);
        free(canon);
        return -1;
    }

    LutWriteCtx wctx;
    memset(&wctx, 0, sizeof(wctx));
    wctx.spec       = spec;
    wctx.canon      = canon;
    wctx.n_canon    = n_canon;
    wctx.tile_rows  = tile_rows;
    wctx.ents       = ents;
    wctx.cancel     = cancel;
    wctx.cancel_ctx = ctx;

    memcpy(wctx.hdr.magic, VKLUT_MAGIC, 8u);
    wctx.hdr.version      = VKLUT_VERSION;
    wctx.hdr.compiler_ver = VKLUT_COMPILER_VER;
    wctx.hdr.isa_tag      = spec->isa_tag;
    wctx.hdr.n_entries    = (uint32_t)n_canon;
    wctx.hdr.src_size     = spec->src_mf->size;
    wctx.hdr.dir_offset   = off;
    wctx.hdr.total_size   = total_size;

    /* Cryptographic full-file SHA-256 of the immutable source model. */
    if (model_sha256(spec->src_mf, wctx.hdr.package_sha256, cancel, ctx) != 0) {
        free(ents);
        free(canon);
        return -1;
    }

    int wrc = atomic_stream_utf8(vklut_path, lc_write_stream_cb, &wctx);
    free(ents);
    free(canon);
    if (wrc != 0) return -1;

    /* Post-write fail-closed readback verification (header SHA-256 + every entry CRC32C). */
    LutCacheSpec verify_spec = *spec;
    verify_spec.verify_pkg_sha = 0; /* package_sha256 just computed from src_mf */
    LutCache *vc = (LutCache *)calloc(1u, sizeof(*vc));
    char vwhy[192] = {0};
    if (!vc || lut_cache_open(&verify_spec, vc, vwhy, sizeof(vwhy)) != 0 || !vc->active) {
        free(vc);
        (void)history_unlink(vklut_path);
        return -1;
    }
    int crc_ok = 1;
    for (uint32_t i = 0; i < vc->hdr.n_entries; i++) {
        LutCacheEnt ent;
        memcpy(&ent, vc->mf.base + vc->hdr.dir_offset + (uint64_t)i * sizeof(LutCacheEnt), sizeof(ent));
        uint32_t actual = lut_crc32c(0u, vc->mf.base + ent.lut_off, (size_t)ent.nbytes);
        if (actual != ent.payload_crc32c) {
            crc_ok = 0;
            break;
        }
    }
    lut_cache_close(vc);
    free(vc);
    if (!crc_ok) {
        (void)history_unlink(vklut_path);
        return -1;
    }

    lc_jrn_touch(spec->cache_dir, filename, total_size);
    if (out_path && out_path_cap > 0u) {
        snprintf(out_path, out_path_cap, "%s", vklut_path);
    }
    return 0;
}

int lut_cache_lookup(LutCache *c, uint64_t src_off, int64_t rows, int cols, uint32_t src_type,
                     LutTensorView *view) {
    if (!c || !c->active || !c->mf.base || !view || rows <= 0 || cols <= 0) return 0;
    const uint8_t *dir_base = c->mf.base + c->hdr.dir_offset;
    uint32_t n = c->hdr.n_entries;
    if (!n) return 0;

    /* Binary search for largest index with ent.src_off <= src_off. */
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        LutCacheEnt m_ent;
        memcpy(&m_ent, dir_base + (uint64_t)mid * sizeof(LutCacheEnt), sizeof(m_ent));
        if (m_ent.src_off <= src_off) lo = mid + 1u;
        else hi = mid;
    }
    if (lo == 0u) return 0;
    uint32_t idx = lo - 1u;

    LutCacheEnt ent;
    memcpy(&ent, dir_base + (uint64_t)idx * sizeof(LutCacheEnt), sizeof(ent));
    if (ent.src_type != src_type || ent.cols != (int64_t)cols) return 0;

    size_t src_rb = weight_row_bytes((int)src_type, cols);
    size_t dst_rb = lut_bp4_row_bytes((int)ent.lut_kind, cols);
    if (!src_rb || !dst_rb) return 0;
    uint64_t src_tile_bytes = (uint64_t)c->tile_rows * (uint64_t)src_rb;
    uint64_t rel_src = src_off - ent.src_off;
    if ((rel_src % src_tile_bytes) != 0u) return 0;

    int64_t r_sub = (int64_t)(rel_src / (uint64_t)src_rb);
    if (r_sub < 0 || rows > ent.rows - r_sub) return 0;
    int64_t rows_tiled = rows & ~(int64_t)(c->tile_rows - 1u);
    if (rows_tiled <= 0) return 0;
    uint64_t base_tile_bytes = lut_tile_bytes((int)ent.lut_kind, c->tile_rows, ent.rows, cols);
    uint64_t rel_dst = (uint64_t)r_sub * (uint64_t)dst_rb;
    uint64_t slice_bytes = (uint64_t)rows_tiled * (uint64_t)dst_rb;
    if (!base_tile_bytes || rel_dst > base_tile_bytes || slice_bytes > base_tile_bytes - rel_dst) return 0;

    /* Verify per-tensor CRC32C on first bind for entries <= 16 MiB (or all entries when requested);
       cache verdict for the session. */
    if (c->crc_state[idx] == 0) {
        if (ent.nbytes <= (UINT64_C(16) << 20) || c->verify_all_crc) {
            uint32_t actual = lut_crc32c(0u, c->mf.base + ent.lut_off, (size_t)ent.nbytes);
            if (actual == ent.payload_crc32c) {
                c->crc_state[idx] = 1;
            } else {
                c->crc_state[idx] = -1;
                fprintf(stderr, "note: lut_cache: CRC32C mismatch at tensor offset %" PRIu64
                                "; falling back to source weights\n", ent.src_off);
                return 0;
            }
        } else {
            /* > 16 MiB 3D MoE expert banks were 100% CRC-verified at compile/commit and
               header_sha256-verified at open; avoid faulting all 256 cold experts on first hit. */
            c->crc_state[idx] = 1;
        }
    } else if (c->crc_state[idx] < 0) {
        return 0;
    }

    view->data       = c->mf.base + ent.lut_off + rel_dst;
    view->nbytes     = (size_t)slice_bytes;
    view->rows       = rows;
    view->rows_tiled = rows_tiled;
    view->cols       = cols;
    view->src_type   = src_type;
    view->kind       = ent.lut_kind;
    view->tile_rows  = c->tile_rows;
    view->flags      = ent.flags;
    if ((ent.flags & LUT_F_ZERO_BITMAP) != 0u && cols >= 256 && (cols % 256) == 0) {
        uint64_t ngrp = (uint64_t)(cols / 256);
        uint64_t tile_off = (uint64_t)(r_sub / (int64_t)c->tile_rows) * ngrp;
        view->nz_tile_map = c->mf.base + ent.lut_off + base_tile_bytes + tile_off;
    } else {
        view->nz_tile_map = NULL;
    }
    return 1;
}

uint64_t lut_cache_mapped_bytes(const LutCache *c) {
    return (c && c->active && c->mf.base) ? c->mf.size : 0u;
}

uint32_t lut_cache_entry_count(const LutCache *c) {
    return (c && c->active) ? c->hdr.n_entries : 0u;
}

void lut_cache_close(LutCache *c) {
    if (!c) return;
    if (c->mf.base) unmap_file(&c->mf);
    memset(c, 0, sizeof(*c));
}

/* -------------------------------------------------------------------------
 * 8. Standalone Offline Compiler (`vkllm --lut-compile-only FILE`)
 * ------------------------------------------------------------------------- */

static int lc_ctrlc_stop(void *user) {
    (void)user;
    return ctrlc_pressed();
}

int lut_compile_vklm_file(const char *model_path, int include_q4, uint64_t max_cache_bytes) {
    if (!model_path || !model_path[0]) {
        fputs("error: lut_compile: missing model file path\n", stderr);
        return -1;
    }
    char err[256] = {0};
    ModelMeta *meta = NULL;
    if (model_meta_open(model_path, &meta, err, sizeof(err)) != MODEL_META_OK || !meta) {
        fprintf(stderr, "error: lut_compile: cannot open .vklm metadata for '%s': %s\n",
                model_path, err[0] ? err : "unsupported or invalid file");
        return -1;
    }
    const VkllmHeader *hdr = model_meta_header(meta);
    if (!hdr || hdr->n_tensors == 0u) {
        fputs("error: lut_compile: empty .vklm tensor directory\n", stderr);
        model_meta_free(meta);
        return -1;
    }

    MappedFile src_mf;
    memset(&src_mf, 0, sizeof(src_mf));
    if (map_file(model_path, &src_mf) != 0) {
        fprintf(stderr, "error: lut_compile: cannot map '%s'\n", model_path);
        model_meta_free(meta);
        return -1;
    }

    char cache_dir[1024];
    if (lut_default_cache_dir(cache_dir, sizeof(cache_dir)) != 0) {
        fputs("error: lut_compile: could not resolve or create local cache directory\n", stderr);
        unmap_file(&src_mf);
        model_meta_free(meta);
        return -1;
    }

    uint32_t isa_tag = lut_host_cpu_isa_tag();
    uint32_t tile_rows = lut_isa_tile_rows((int)isa_tag);

    /* Copy tensor directory array from ModelMeta so lut_collect_vklm_tensors shares one exact path. */
    VkllmTensor *dir = (VkllmTensor *)malloc((size_t)hdr->n_tensors * sizeof(*dir));
    if (!dir) {
        unmap_file(&src_mf);
        model_meta_free(meta);
        return -1;
    }
    for (uint32_t i = 0; i < hdr->n_tensors; i++) {
        const VkllmTensor *t = model_meta_tensor(meta, i);
        if (!t) { free(dir); unmap_file(&src_mf); model_meta_free(meta); return -1; }
        dir[i] = *t;
    }

    LutSourceTensor *list = NULL;
    size_t n_list = 0u;
    int col_rc = lut_collect_vklm_tensors(dir, hdr->n_tensors, src_mf.size, tile_rows, include_q4,
                                          &list, &n_list);
    free(dir);
    model_meta_free(meta);

    if (col_rc != 0 || !n_list) {
        fprintf(stderr, "note: lut_compile: no LUT-eligible Q2A/Q3/TQ2%s tensors found in '%s'\n",
                include_q4 ? "/Q4" : "", model_path);
        free(list);
        unmap_file(&src_mf);
        return col_rc != 0 ? -1 : 0;
    }

    LutCacheSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.cache_dir       = cache_dir;
    spec.src_mf          = &src_mf;
    spec.tensors         = list;
    spec.n_tensors       = n_list;
    spec.isa_tag         = isa_tag;
    spec.max_cache_bytes = max_cache_bytes ? max_cache_bytes : (UINT64_C(16384) << 20);
    spec.verify_pkg_sha  = 1;
    spec.force_allow_cap = 1;

    double t0 = now_sec();
    fprintf(stderr, "lut_cache: compiling %zu bit-plane tensors (ISA %s) from '%s'...\n",
            n_list, lut_isa_tag_name(isa_tag), model_path);
    char out_path[1152] = {0};
    ctrlc_set_writing(1);
    int rc = lut_cache_compile_and_commit(&spec, lc_ctrlc_stop, NULL, out_path, sizeof(out_path));
    ctrlc_set_writing(0);

    if (rc == 0) {
        uint64_t fsz = file_size_utf8(out_path);
        fprintf(stderr, "lut_cache: compiled %zu tensors into %s (%.2f GB, ISA %s) in %.1f s\n",
                n_list, out_path, (double)fsz / 1e9, lut_isa_tag_name(isa_tag), now_sec() - t0);
    } else {
        fprintf(stderr, "error: lut_compile: compilation %s\n",
                ctrlc_pressed() ? "cancelled" : "failed");
    }

    free(list);
    unmap_file(&src_mf);
    return rc;
}
