/* Pure formats module for native C23 TinyASR:
 * - RFC 1951/1952 DEFLATE/gzip decompressor with CRC-32 & ISIZE verification
 * - Zero-copy mmap / SHA-256 sidecar-cached blob loader (tasr_blob_open)
 * - Lightweight TZF1..TZF7 magic probe (raw or gzipped)
 * - Minimal ONNX protobuf tensor extractor (Silero VAD v5/v6)
 * - TZF1..TZF7 binary model directory parser (Zipformer2 / Zapformer)
 * - TPAR4 binary + JSON header parser (tinypar)
 * - Bounds-checked binary reader (tinylid.bin)
 *
 * Depends ONLY on standard C + formats/public/tinyasr_io.h + platform.h + model_hash.h.
 */

#include "formats/public/tinyasr_io.h"
#include "model_hash.h"
#include "platform.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Error & Little-Endian Helpers
 * ------------------------------------------------------------------------- */

static void tasr_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static inline uint16_t tasr_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t tasr_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t tasr_le64(const uint8_t *p) {
    return (uint64_t)tasr_le32(p) | ((uint64_t)tasr_le32(p + 4) << 32);
}

static inline float tasr_le_f32(const uint8_t *p) {
    uint32_t u = tasr_le32(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int tasr_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int tasr_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static char *tasr_strndup_checked(const uint8_t *s, size_t n) {
    char *p = (char *)malloc(n + 1);
    if (!p) return NULL;
    if (n > 0) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

/* -------------------------------------------------------------------------
 * IEEE-754 binary16 -> binary32
 * ------------------------------------------------------------------------- */

float tasr_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h >> 15)) << 31;
    uint32_t e = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t m = (uint32_t)(h & 0x3ffu);
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t exp = 127u - 15u + 1u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                exp -= 1u;
            }
            bits = s | (exp << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        bits = s | (0xffu << 23) | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* -------------------------------------------------------------------------
 * RFC 1951 / 1952 DEFLATE & GZIP Decompressor
 * ------------------------------------------------------------------------- */

static uint32_t tasr_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    static uint32_t table[256];
    static int ready = 0;
    if (!ready) {
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            }
            table[i] = c;
        }
        ready = 1;
    }
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; i++) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

typedef struct {
    const uint8_t *in;
    size_t         len;
    size_t         pos;
    uint64_t       bitbuf;
    int            bitcnt;
} TasrBitReader;

static inline void br_fill(TasrBitReader *br) {
    while (br->bitcnt <= 56 && br->pos < br->len) {
        br->bitbuf |= ((uint64_t)br->in[br->pos++]) << br->bitcnt;
        br->bitcnt += 8;
    }
}

static inline int br_read_bits(TasrBitReader *br, int n, uint32_t *out) {
    if (n == 0) {
        *out = 0;
        return 0;
    }
    if (br->bitcnt < n) {
        br_fill(br);
        if (br->bitcnt < n) return -1;
    }
    *out = (uint32_t)(br->bitbuf & ((1ull << n) - 1ull));
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return 0;
}

static inline void br_align_byte(TasrBitReader *br) {
    int drop = br->bitcnt & 7;
    br->bitbuf >>= drop;
    br->bitcnt -= drop;
    size_t rewind = (size_t)(br->bitcnt / 8);
    br->pos -= rewind;
    br->bitbuf = 0;
    br->bitcnt = 0;
}

#define TASR_HUFF_MAX_BITS  15
#define TASR_HUFF_FAST_BITS 9
#define TASR_HUFF_FAST_SIZE (1u << TASR_HUFF_FAST_BITS)
#define TASR_HUFF_MAX_SYMS  288

typedef struct {
    uint16_t fast[TASR_HUFF_FAST_SIZE]; /* (sym << 4) | len, or 0 if slow/invalid */
    uint16_t count[TASR_HUFF_MAX_BITS + 1];
    uint16_t first_code[TASR_HUFF_MAX_BITS + 1];
    uint16_t first_sym[TASR_HUFF_MAX_BITS + 1];
    uint16_t syms[TASR_HUFF_MAX_SYMS];
    int      max_len;
    int      num_codes;
} TasrHuff;

static uint32_t tasr_rev_bits(uint32_t code, int len) {
    uint32_t r = 0;
    for (int i = 0; i < len; i++) {
        r = (r << 1) | (code & 1u);
        code >>= 1;
    }
    return r;
}

/* allow_incomplete: 0 = strict complete tree (code-length / litlen), 1 = allow 0 or 1 code (distance). */
static int tasr_huff_build(TasrHuff *h, const uint8_t *lens, int nsyms, int allow_incomplete) {
    if (nsyms <= 0 || nsyms > TASR_HUFF_MAX_SYMS) return -1;
    memset(h, 0, sizeof(*h));

    int total = 0;
    int max_len = 0;
    for (int i = 0; i < nsyms; i++) {
        uint8_t l = lens[i];
        if (l > TASR_HUFF_MAX_BITS) return -1;
        if (l > 0) {
            h->count[l]++;
            total++;
            if (l > max_len) max_len = l;
        }
    }
    h->max_len = max_len;
    h->num_codes = total;

    if (total == 0) {
        return allow_incomplete ? 0 : -1;
    }

    int left = 1;
    for (int len = 1; len <= TASR_HUFF_MAX_BITS; len++) {
        left <<= 1;
        left -= (int)h->count[len];
        if (left < 0) return -1; /* over-subscribed */
    }
    if (left > 0) {
        /* RFC 1951 permits incomplete tree only with 1 symbol of length 1 (commonly in distance tree). */
        if (!(allow_incomplete && total == 1 && h->count[1] == 1)) {
            if (!(total == 1 && h->count[1] == 1)) {
                return -1;
            }
        }
    }

    uint16_t offs[TASR_HUFF_MAX_BITS + 1];
    uint16_t next_code[TASR_HUFF_MAX_BITS + 1];
    uint32_t code = 0;
    uint16_t sym_off = 0;
    for (int len = 1; len <= TASR_HUFF_MAX_BITS; len++) {
        code <<= 1;
        h->first_code[len] = (uint16_t)code;
        next_code[len] = (uint16_t)code;
        h->first_sym[len] = sym_off;
        offs[len] = sym_off;
        sym_off = (uint16_t)(sym_off + h->count[len]);
        code += h->count[len];
    }

    for (int sym = 0; sym < nsyms; sym++) {
        uint8_t len = lens[sym];
        if (len == 0) continue;
        uint16_t c = next_code[len]++;
        h->syms[offs[len]++] = (uint16_t)sym;
        if (len <= TASR_HUFF_FAST_BITS) {
            uint32_t rev = tasr_rev_bits(c, len);
            uint32_t step = 1u << len;
            uint16_t entry = (uint16_t)(((uint32_t)sym << 4) | (uint32_t)len);
            for (uint32_t idx = rev; idx < TASR_HUFF_FAST_SIZE; idx += step) {
                h->fast[idx] = entry;
            }
        }
    }
    return 0;
}

static inline int tasr_huff_decode(TasrBitReader *br, const TasrHuff *h, uint32_t *sym_out) {
    if (h->num_codes == 0) return -1;
    if (br->bitcnt < TASR_HUFF_MAX_BITS) br_fill(br);

    if (br->bitcnt >= TASR_HUFF_FAST_BITS) {
        uint16_t entry = h->fast[br->bitbuf & (TASR_HUFF_FAST_SIZE - 1u)];
        if (entry != 0) {
            int len = entry & 15;
            br->bitbuf >>= len;
            br->bitcnt -= len;
            *sym_out = (uint32_t)(entry >> 4);
            return 0;
        }
    } else if (br->bitcnt > 0) {
        uint16_t entry = h->fast[br->bitbuf & (TASR_HUFF_FAST_SIZE - 1u)];
        int len = entry & 15;
        if (entry != 0 && len <= br->bitcnt) {
            br->bitbuf >>= len;
            br->bitcnt -= len;
            *sym_out = (uint32_t)(entry >> 4);
            return 0;
        }
    }

    /* Canonical bit-by-bit fallback (lengths 10..15 or exact end-of-buffer) */
    uint32_t code = 0;
    for (int len = 1; len <= h->max_len; len++) {
        uint32_t bit = 0;
        if (br_read_bits(br, 1, &bit) != 0) return -1;
        code = (code << 1) | bit;
        uint32_t cnt = h->count[len];
        if (cnt > 0) {
            uint32_t first = h->first_code[len];
            if (code >= first && (code - first) < cnt) {
                *sym_out = h->syms[h->first_sym[len] + (code - first)];
                return 0;
            }
        }
    }
    return -1;
}

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    size_t   max_out;
    size_t   member_start;
    size_t   stop_at; /* 0 = full inflate, >0 = stop once len >= stop_at (for prefix peek) */
    int      fixed_buf; /* 1 = caller-provided fixed buffer (no realloc) */
} TasrOutBuf;

static int out_reserve(TasrOutBuf *o, size_t need) {
    size_t req;
    if (tasr_add_size(o->len, need, &req) != 0) return -1;
    if (req > o->max_out) return -1;
    if (req <= o->cap) return 0;
    if (o->fixed_buf) return -1;
    size_t ncap = o->cap ? o->cap : 4096u;
    while (ncap < req) {
        if (ncap > o->max_out / 2u) {
            ncap = o->max_out;
            break;
        }
        ncap *= 2u;
    }
    if (ncap < req) ncap = req;
    uint8_t *nb = (uint8_t *)realloc(o->buf, ncap);
    if (!nb) return -1;
    o->buf = nb;
    o->cap = ncap;
    return 0;
}

static int tasr_deflate_member(TasrBitReader *br, TasrOutBuf *o, char *err, size_t cap) {
    static const uint16_t len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const uint8_t cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    TasrHuff litlen, dist, cl;
    uint32_t bfinal = 0;

    do {
        uint32_t btype = 0;
        if (br_read_bits(br, 1, &bfinal) != 0 || br_read_bits(br, 2, &btype) != 0) {
            tasr_set_err(err, cap, "gzip: truncated block header");
            return -1;
        }
        if (btype == 0u) {
            /* Stored block */
            br_align_byte(br);
            if (br->len - br->pos < 4u) {
                tasr_set_err(err, cap, "gzip: truncated stored block");
                return -1;
            }
            uint16_t blen = tasr_le16(br->in + br->pos);
            uint16_t nlen = tasr_le16(br->in + br->pos + 2);
            br->pos += 4u;
            if ((uint16_t)(~blen) != nlen) {
                tasr_set_err(err, cap, "gzip: stored block length mismatch");
                return -1;
            }
            size_t copy_n = blen;
            if (o->stop_at > 0 && o->len + copy_n > o->stop_at) {
                copy_n = (o->stop_at > o->len) ? (o->stop_at - o->len) : 0u;
            }
            if (br->len - br->pos < copy_n) {
                tasr_set_err(err, cap, "gzip: truncated stored payload");
                return -1;
            }
            if (out_reserve(o, copy_n) != 0) {
                tasr_set_err(err, cap, "gzip: output exceeds limit");
                return -1;
            }
            if (copy_n > 0) {
                memcpy(o->buf + o->len, br->in + br->pos, copy_n);
                o->len += copy_n;
                br->pos += copy_n;
            }
            if (o->stop_at > 0 && o->len >= o->stop_at) return 0;
            if (copy_n < blen) {
                if (br->len - br->pos < (size_t)blen - copy_n) {
                    tasr_set_err(err, cap, "gzip: truncated stored payload");
                    return -1;
                }
                br->pos += (size_t)blen - copy_n;
            }
            continue;
        } else if (btype == 1u) {
            /* Fixed Huffman */
            uint8_t ll[288], dl[32];
            for (int i = 0; i <= 143; i++) ll[i] = 8;
            for (int i = 144; i <= 255; i++) ll[i] = 9;
            for (int i = 256; i <= 279; i++) ll[i] = 7;
            for (int i = 280; i <= 287; i++) ll[i] = 8;
            for (int i = 0; i < 32; i++) dl[i] = 5;
            if (tasr_huff_build(&litlen, ll, 288, 0) != 0 || tasr_huff_build(&dist, dl, 32, 0) != 0) {
                tasr_set_err(err, cap, "gzip: internal fixed huffman error");
                return -1;
            }
        } else if (btype == 2u) {
            /* Dynamic Huffman */
            uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
            if (br_read_bits(br, 5, &hlit_r) != 0 ||
                br_read_bits(br, 5, &hdist_r) != 0 ||
                br_read_bits(br, 4, &hclen_r) != 0) {
                tasr_set_err(err, cap, "gzip: truncated dynamic header");
                return -1;
            }
            int hlit = (int)hlit_r + 257;
            int hdist = (int)hdist_r + 1;
            int hclen = (int)hclen_r + 4;
            if (hlit > 286 || hdist > 32) {
                tasr_set_err(err, cap, "gzip: invalid dynamic table sizes");
                return -1;
            }
            uint8_t cl_lens[19];
            memset(cl_lens, 0, sizeof(cl_lens));
            for (int i = 0; i < hclen; i++) {
                uint32_t v = 0;
                if (br_read_bits(br, 3, &v) != 0) {
                    tasr_set_err(err, cap, "gzip: truncated code-length table");
                    return -1;
                }
                cl_lens[cl_order[i]] = (uint8_t)v;
            }
            if (tasr_huff_build(&cl, cl_lens, 19, 0) != 0) {
                tasr_set_err(err, cap, "gzip: invalid code-length huffman tree");
                return -1;
            }
            uint8_t lens[286 + 32];
            int total = hlit + hdist;
            int idx = 0;
            while (idx < total) {
                uint32_t sym = 0;
                if (tasr_huff_decode(br, &cl, &sym) != 0) {
                    tasr_set_err(err, cap, "gzip: bad code-length symbol");
                    return -1;
                }
                if (sym < 16u) {
                    lens[idx++] = (uint8_t)sym;
                } else {
                    uint32_t rep = 0;
                    uint8_t val = 0;
                    if (sym == 16u) {
                        if (idx == 0 || br_read_bits(br, 2, &rep) != 0) {
                            tasr_set_err(err, cap, "gzip: bad RLE code 16");
                            return -1;
                        }
                        val = lens[idx - 1];
                        rep += 3u;
                    } else if (sym == 17u) {
                        if (br_read_bits(br, 3, &rep) != 0) {
                            tasr_set_err(err, cap, "gzip: bad RLE code 17");
                            return -1;
                        }
                        val = 0;
                        rep += 3u;
                    } else if (sym == 18u) {
                        if (br_read_bits(br, 7, &rep) != 0) {
                            tasr_set_err(err, cap, "gzip: bad RLE code 18");
                            return -1;
                        }
                        val = 0;
                        rep += 11u;
                    } else {
                        tasr_set_err(err, cap, "gzip: invalid code-length symbol");
                        return -1;
                    }
                    if (idx + (int)rep > total) {
                        tasr_set_err(err, cap, "gzip: code-length RLE overflow");
                        return -1;
                    }
                    for (uint32_t r = 0; r < rep; r++) lens[idx++] = val;
                }
            }
            if (lens[256] == 0) {
                tasr_set_err(err, cap, "gzip: missing end-of-block symbol");
                return -1;
            }
            if (tasr_huff_build(&litlen, lens, hlit, 0) != 0 ||
                tasr_huff_build(&dist, lens + hlit, hdist, 1) != 0) {
                tasr_set_err(err, cap, "gzip: invalid dynamic huffman tree");
                return -1;
            }
        } else {
            tasr_set_err(err, cap, "gzip: invalid block type 3");
            return -1;
        }

        /* Decode compressed block symbols */
        for (;;) {
            uint32_t sym = 0;
            if (tasr_huff_decode(br, &litlen, &sym) != 0) {
                tasr_set_err(err, cap, "gzip: invalid literal/length code");
                return -1;
            }
            if (sym < 256u) {
                if (out_reserve(o, 1u) != 0) {
                    tasr_set_err(err, cap, "gzip: output exceeds limit");
                    return -1;
                }
                o->buf[o->len++] = (uint8_t)sym;
                if (o->stop_at > 0 && o->len >= o->stop_at) return 0;
            } else if (sym == 256u) {
                break;
            } else if (sym <= 285u) {
                uint32_t li = sym - 257u;
                uint32_t lex = 0;
                if (br_read_bits(br, len_extra[li], &lex) != 0) {
                    tasr_set_err(err, cap, "gzip: truncated length extra bits");
                    return -1;
                }
                size_t match_len = (size_t)len_base[li] + (size_t)lex;

                uint32_t dsym = 0;
                if (tasr_huff_decode(br, &dist, &dsym) != 0 || dsym >= 30u) {
                    tasr_set_err(err, cap, "gzip: invalid distance code");
                    return -1;
                }
                uint32_t dex = 0;
                if (br_read_bits(br, dist_extra[dsym], &dex) != 0) {
                    tasr_set_err(err, cap, "gzip: truncated distance extra bits");
                    return -1;
                }
                size_t match_dist = (size_t)dist_base[dsym] + (size_t)dex;
                size_t member_out = o->len - o->member_start;
                if (match_dist == 0 || match_dist > member_out) {
                    tasr_set_err(err, cap, "gzip: invalid back-reference distance");
                    return -1;
                }
                size_t emit_len = match_len;
                if (o->stop_at > 0 && o->len + emit_len > o->stop_at) {
                    emit_len = (o->stop_at > o->len) ? (o->stop_at - o->len) : 0u;
                }
                if (out_reserve(o, emit_len) != 0) {
                    tasr_set_err(err, cap, "gzip: output exceeds limit");
                    return -1;
                }
                if (match_dist >= emit_len) {
                    memcpy(o->buf + o->len, o->buf + o->len - match_dist, emit_len);
                    o->len += emit_len;
                } else {
                    for (size_t k = 0; k < emit_len; k++) {
                        o->buf[o->len] = o->buf[o->len - match_dist];
                        o->len++;
                    }
                }
                if (o->stop_at > 0 && o->len >= o->stop_at) return 0;
            } else {
                tasr_set_err(err, cap, "gzip: invalid symbol %u", sym);
                return -1;
            }
        }
    } while (!bfinal);

    br_align_byte(br);
    return 0;
}

static int tasr_gzip_skip_header(const uint8_t *in, size_t in_len, size_t *pos_io, char *err, size_t cap) {
    size_t start = *pos_io;
    if (in_len - start < 10u) {
        tasr_set_err(err, cap, "gzip: truncated header");
        return -1;
    }
    if (in[start] != 0x1fu || in[start + 1] != 0x8bu || in[start + 2] != 8u) {
        tasr_set_err(err, cap, "gzip: invalid header magic or compression method");
        return -1;
    }
    uint8_t flg = in[start + 3];
    if ((flg & 0xe0u) != 0u) {
        tasr_set_err(err, cap, "gzip: reserved header flags set");
        return -1;
    }
    size_t p = start + 10u;
    if (flg & 0x04u) { /* FEXTRA */
        if (in_len - p < 2u) {
            tasr_set_err(err, cap, "gzip: truncated FEXTRA length");
            return -1;
        }
        uint16_t xlen = tasr_le16(in + p);
        p += 2u;
        if (in_len - p < xlen) {
            tasr_set_err(err, cap, "gzip: truncated FEXTRA data");
            return -1;
        }
        p += xlen;
    }
    if (flg & 0x08u) { /* FNAME */
        while (p < in_len && in[p] != 0u) p++;
        if (p >= in_len) {
            tasr_set_err(err, cap, "gzip: unterminated FNAME");
            return -1;
        }
        p++;
    }
    if (flg & 0x10u) { /* FCOMMENT */
        while (p < in_len && in[p] != 0u) p++;
        if (p >= in_len) {
            tasr_set_err(err, cap, "gzip: unterminated FCOMMENT");
            return -1;
        }
        p++;
    }
    if (flg & 0x02u) { /* FHCRC */
        if (in_len - p < 2u) {
            tasr_set_err(err, cap, "gzip: truncated FHCRC");
            return -1;
        }
        uint16_t expected_hcrc = tasr_le16(in + p);
        uint32_t actual_hcrc = tasr_crc32_update(0u, in + start, p - start) & 0xffffu;
        if (actual_hcrc != expected_hcrc) {
            tasr_set_err(err, cap, "gzip: header CRC-16 mismatch");
            return -1;
        }
        p += 2u;
    }
    *pos_io = p;
    return 0;
}

int tasr_gzip_inflate(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len,
                      size_t max_out, char *err, size_t cap) {
    if (!in || !out || !out_len || in_len < 18u) {
        tasr_set_err(err, cap, "gzip: invalid or truncated input");
        return -1;
    }
    *out = NULL;
    *out_len = 0;

    if (max_out == 0) max_out = (size_t)1024u * 1024u * 1024u;

    /* Heuristic initial capacity from final gzip member's ISIZE */
    size_t init_cap = 4096u;
    uint32_t isize_hint = tasr_le32(in + in_len - 4u);
    if (isize_hint > init_cap) {
        size_t h = (size_t)isize_hint;
        if (h > max_out) h = max_out;
        if (h > (size_t)256u * 1024u * 1024u) h = (size_t)256u * 1024u * 1024u;
        init_cap = h;
    }

    TasrOutBuf ob;
    memset(&ob, 0, sizeof(ob));
    ob.buf = (uint8_t *)malloc(init_cap);
    if (!ob.buf) {
        tasr_set_err(err, cap, "gzip: out of memory");
        return -1;
    }
    ob.cap = init_cap;
    ob.max_out = max_out;

    size_t pos = 0;
    int members = 0;
    while (pos < in_len) {
        if (tasr_gzip_skip_header(in, in_len, &pos, err, cap) != 0) {
            free(ob.buf);
            return -1;
        }
        ob.member_start = ob.len;
        TasrBitReader br = { in, in_len, pos, 0, 0 };
        if (tasr_deflate_member(&br, &ob, err, cap) != 0) {
            free(ob.buf);
            return -1;
        }
        pos = br.pos;
        if (in_len - pos < 8u) {
            free(ob.buf);
            tasr_set_err(err, cap, "gzip: truncated trailer");
            return -1;
        }
        uint32_t expected_crc = tasr_le32(in + pos);
        uint32_t expected_isize = tasr_le32(in + pos + 4u);
        pos += 8u;

        size_t member_len = ob.len - ob.member_start;
        uint32_t actual_crc = tasr_crc32_update(0u, ob.buf + ob.member_start, member_len);
        if (actual_crc != expected_crc) {
            free(ob.buf);
            tasr_set_err(err, cap, "gzip: CRC-32 mismatch");
            return -1;
        }
        if ((uint32_t)(member_len & 0xffffffffu) != expected_isize) {
            free(ob.buf);
            tasr_set_err(err, cap, "gzip: ISIZE mismatch");
            return -1;
        }
        members++;
    }

    if (members == 0) {
        free(ob.buf);
        tasr_set_err(err, cap, "gzip: empty stream");
        return -1;
    }

    *out = ob.buf;
    *out_len = ob.len;
    return 0;
}

/* -------------------------------------------------------------------------
 * Zero-Copy Mmap / Sidecar-Cached Blob Loader & Lightweight TZF Probe
 * ------------------------------------------------------------------------- */

static int tasr_getenv_copy(const char *name, char *out, size_t cap) {
    if (!name || !out || cap == 0) return -1;
#ifdef _WIN32
    char *val = NULL;
    size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || !val || !val[0]) {
        free(val);
        return -1;
    }
    int n = snprintf(out, cap, "%s", val);
    free(val);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
#else
    const char *val = getenv(name);
    if (!val || !val[0]) return -1;
    int n = snprintf(out, cap, "%s", val);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
#endif
}

static int tasr_cache_dir(char *out, size_t cap) {
    if (!out || cap < 16u) return -1;
    char tmp_env[1024];
    int n = -1;
    if (tasr_getenv_copy("VKLLM_CACHE_DIR", tmp_env, sizeof(tmp_env)) == 0) {
        n = snprintf(out, cap, "%s", tmp_env);
    } else {
#ifdef _WIN32
        if (tasr_getenv_copy("LOCALAPPDATA", tmp_env, sizeof(tmp_env)) == 0) {
            n = snprintf(out, cap, "%s\\vkllm\\cache", tmp_env);
        } else if (tasr_getenv_copy("TEMP", tmp_env, sizeof(tmp_env)) == 0) {
            n = snprintf(out, cap, "%s\\vkllm-cache", tmp_env);
        } else {
            return -1;
        }
#else
        if (tasr_getenv_copy("XDG_CACHE_HOME", tmp_env, sizeof(tmp_env)) == 0) {
            n = snprintf(out, cap, "%s/vkllm", tmp_env);
        } else if (tasr_getenv_copy("HOME", tmp_env, sizeof(tmp_env)) == 0) {
            n = snprintf(out, cap, "%s/.cache/vkllm", tmp_env);
        } else {
            n = snprintf(out, cap, "/tmp/vkllm-cache");
        }
#endif
    }
    if (n <= 0 || (size_t)n >= cap) return -1;
    if (make_dirs(out) != 0) return -1;
    return 0;
}

int tasr_blob_open(const char *path, size_t cache_min_bytes, TasrBlob *out, char *err, size_t cap) {
    if (!path || !out) {
        tasr_set_err(err, cap, "blob: invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));

    MappedFile mf;
    memset(&mf, 0, sizeof(mf));
    if (map_file(path, &mf) != 0) {
        tasr_set_err(err, cap, "blob: cannot map file '%s'", path);
        return -1;
    }
    if (mf.size > (uint64_t)SIZE_MAX) {
        unmap_file(&mf);
        tasr_set_err(err, cap, "blob: file too large");
        return -1;
    }

    int is_gz = (mf.size >= 2u && mf.base[0] == 0x1fu && mf.base[1] == 0x8bu);
    if (!is_gz) {
        out->mf = mf;
        out->data = (uint8_t *)(uintptr_t)mf.base;
        out->size = (size_t)mf.size;
        out->is_mapped = 1;
        return 0;
    }

    const size_t max_out = (size_t)1024u * 1024u * 1024u;
    if ((size_t)mf.size >= cache_min_bytes) {
        uint8_t hash[32];
        char cdir[1024];
        char cpath[1280];
        if (model_sha256(&mf, hash, NULL, NULL) == 0 && tasr_cache_dir(cdir, sizeof(cdir)) == 0) {
            static const char hex[] = "0123456789abcdef";
            char hstr[65];
            for (int i = 0; i < 32; i++) {
                hstr[2 * i] = hex[(hash[i] >> 4) & 0xfu];
                hstr[2 * i + 1] = hex[hash[i] & 0xfu];
            }
            hstr[64] = '\0';
#ifdef _WIN32
            int cn = snprintf(cpath, sizeof(cpath), "%s\\tasr_%s.bin", cdir, hstr);
#else
            int cn = snprintf(cpath, sizeof(cpath), "%s/tasr_%s.bin", cdir, hstr);
#endif
            if (cn > 0 && (size_t)cn < sizeof(cpath)) {
                MappedFile cmf;
                memset(&cmf, 0, sizeof(cmf));
                if (map_file(cpath, &cmf) == 0 && cmf.size > 0 && cmf.size <= (uint64_t)SIZE_MAX) {
                    unmap_file(&mf);
                    out->mf = cmf;
                    out->data = (uint8_t *)(uintptr_t)cmf.base;
                    out->size = (size_t)cmf.size;
                    out->is_mapped = 1;
                    return 0;
                }
                if (cmf.base) unmap_file(&cmf);

                /* Cache miss: inflate, atomically publish, then mmap read-only */
                uint8_t *raw = NULL;
                size_t raw_len = 0;
                if (tasr_gzip_inflate(mf.base, (size_t)mf.size, &raw, &raw_len, max_out, err, cap) != 0) {
                    unmap_file(&mf);
                    return -1;
                }
                unmap_file(&mf);

                (void)atomic_create_utf8(cpath, raw, raw_len);
                memset(&cmf, 0, sizeof(cmf));
                if (map_file(cpath, &cmf) == 0 && cmf.size == (uint64_t)raw_len) {
                    free(raw);
                    out->mf = cmf;
                    out->data = (uint8_t *)(uintptr_t)cmf.base;
                    out->size = (size_t)cmf.size;
                    out->is_mapped = 1;
                    return 0;
                }
                if (cmf.base) unmap_file(&cmf);

                /* Cache publish/mmap failed: fall back to heap buffer */
                out->data = raw;
                out->size = raw_len;
                out->is_mapped = 0;
                return 0;
            }
        }
    }

    /* Small .gz file or cache unavailable: inflate directly into heap */
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    if (tasr_gzip_inflate(mf.base, (size_t)mf.size, &raw, &raw_len, max_out, err, cap) != 0) {
        unmap_file(&mf);
        return -1;
    }
    unmap_file(&mf);
    out->data = raw;
    out->size = raw_len;
    out->is_mapped = 0;
    return 0;
}

void tasr_blob_close(TasrBlob *b) {
    if (!b) return;
    if (b->is_mapped) {
        unmap_file(&b->mf);
    } else {
        free(b->data);
    }
    memset(b, 0, sizeof(*b));
}

static int tasr_is_tzf_magic(const uint8_t m[4]) {
    return m[0] == 'T' && m[1] == 'Z' && m[2] == 'F' && m[3] >= '1' && m[3] <= '7';
}

int tasr_peek_tzf_file(const char *path) {
    if (!path) return 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    uint8_t buf[4096];
    size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);

    if (n >= 4u && tasr_is_tzf_magic(buf)) return 1;
    if (n >= 18u && buf[0] == 0x1fu && buf[1] == 0x8bu && buf[2] == 8u) {
        size_t pos = 0;
        if (tasr_gzip_skip_header(buf, n, &pos, NULL, 0) != 0) return 0;
        uint8_t out4[4] = { 0, 0, 0, 0 };
        TasrOutBuf ob;
        memset(&ob, 0, sizeof(ob));
        ob.buf = out4;
        ob.cap = 4u;
        ob.max_out = 4u;
        ob.stop_at = 4u;
        ob.fixed_buf = 1;
        TasrBitReader br = { buf, n, pos, 0, 0 };
        if (tasr_deflate_member(&br, &ob, NULL, 0) == 0 && ob.len >= 4u) {
            return tasr_is_tzf_magic(out4);
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Minimal ONNX Protobuf Tensor Extractor (Silero VAD v5/v6)
 * ------------------------------------------------------------------------- */

enum {
    TASR_PB_VARINT  = 0,
    TASR_PB_FIXED64 = 1,
    TASR_PB_BYTES   = 2,
    TASR_PB_FIXED32 = 5
};

typedef struct {
    int            wire;
    uint64_t       field_num;
    uint64_t       varint;
    uint32_t       fixed32;
    const uint8_t *bytes;
    size_t         bytes_len;
} TasrPbField;

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
} TasrPbIter;

static int pb_read_varint(const uint8_t *b, size_t len, size_t *p, uint64_t *out) {
    uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (*p >= len) return -1;
        uint8_t c = b[(*p)++];
        v |= ((uint64_t)(c & 0x7fu)) << shift;
        if ((c & 0x80u) == 0u) {
            *out = v;
            return 0;
        }
    }
    return -1;
}

/* Returns 1 if field read, 0 on EOF, -1 on error. */
static int pb_next(TasrPbIter *it, TasrPbField *f, char *err, size_t cap) {
    if (it->pos >= it->len) return 0;
    uint64_t key = 0;
    if (pb_read_varint(it->buf, it->len, &it->pos, &key) != 0) {
        tasr_set_err(err, cap, "ONNX model: bad varint");
        return -1;
    }
    memset(f, 0, sizeof(*f));
    f->field_num = key >> 3;
    f->wire = (int)(key & 7u);
    switch (f->wire) {
    case TASR_PB_VARINT:
        if (pb_read_varint(it->buf, it->len, &it->pos, &f->varint) != 0) {
            tasr_set_err(err, cap, "ONNX model: bad varint");
            return -1;
        }
        return 1;
    case TASR_PB_FIXED64:
        if (it->len - it->pos < 8u) {
            tasr_set_err(err, cap, "ONNX model: truncated");
            return -1;
        }
        it->pos += 8u;
        return 1;
    case TASR_PB_BYTES: {
        uint64_t n64 = 0;
        if (pb_read_varint(it->buf, it->len, &it->pos, &n64) != 0 || n64 > (uint64_t)(it->len - it->pos)) {
            tasr_set_err(err, cap, "ONNX model: truncated");
            return -1;
        }
        f->bytes = it->buf + it->pos;
        f->bytes_len = (size_t)n64;
        it->pos += (size_t)n64;
        return 1;
    }
    case TASR_PB_FIXED32:
        if (it->len - it->pos < 4u) {
            tasr_set_err(err, cap, "ONNX model: truncated");
            return -1;
        }
        f->fixed32 = tasr_le32(it->buf + it->pos);
        it->pos += 4u;
        return 1;
    default:
        tasr_set_err(err, cap, "ONNX model: unsupported field type");
        return -1;
    }
}

typedef struct {
    int64_t *data;
    size_t   len;
    size_t   cap;
} TasrI64Vec;

typedef struct {
    float  *data;
    size_t  len;
    size_t  cap;
} TasrF32Vec;

static int i64vec_push(TasrI64Vec *v, int64_t x) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 16u;
        int64_t *nd = (int64_t *)realloc(v->data, ncap * sizeof(int64_t));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = x;
    return 0;
}

static int f32vec_push(TasrF32Vec *v, float x) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 16u;
        float *nd = (float *)realloc(v->data, ncap * sizeof(float));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = x;
    return 0;
}

static int pb_read_ints(const TasrPbField *f, TasrI64Vec *out, char *err, size_t cap) {
    if (f->wire == TASR_PB_VARINT) {
        if (i64vec_push(out, (int64_t)f->varint) != 0) {
            tasr_set_err(err, cap, "ONNX model: out of memory");
            return -1;
        }
        return 0;
    }
    if (f->wire == TASR_PB_BYTES) {
        size_t p = 0;
        while (p < f->bytes_len) {
            uint64_t v = 0;
            if (pb_read_varint(f->bytes, f->bytes_len, &p, &v) != 0) {
                tasr_set_err(err, cap, "ONNX model: bad packed varint");
                return -1;
            }
            if (i64vec_push(out, (int64_t)v) != 0) {
                tasr_set_err(err, cap, "ONNX model: out of memory");
                return -1;
            }
        }
        return 0;
    }
    tasr_set_err(err, cap, "ONNX model: unexpected field type");
    return -1;
}

static int pb_read_floats(const TasrPbField *f, TasrF32Vec *out, char *err, size_t cap) {
    if (f->wire == TASR_PB_FIXED32) {
        float fv;
        memcpy(&fv, &f->fixed32, sizeof(fv));
        if (f32vec_push(out, fv) != 0) {
            tasr_set_err(err, cap, "ONNX model: out of memory");
            return -1;
        }
        return 0;
    }
    if (f->wire == TASR_PB_BYTES) {
        size_t cnt = f->bytes_len / 4u;
        for (size_t i = 0; i < cnt; i++) {
            if (f32vec_push(out, tasr_le_f32(f->bytes + i * 4u)) != 0) {
                tasr_set_err(err, cap, "ONNX model: out of memory");
                return -1;
            }
        }
        return 0;
    }
    tasr_set_err(err, cap, "ONNX model: unexpected field type");
    return -1;
}

static int onnx_insert(TasrOnnxGraph *g, char *name, float *data, size_t count) {
    for (size_t i = 0; i < g->count; i++) {
        if (strcmp(g->items[i].name, name) == 0) {
            free(name);
            free(g->items[i].data);
            g->items[i].data = data;
            g->items[i].count = count;
            return 0;
        }
    }
    if (g->count == g->cap) {
        size_t ncap = g->cap ? g->cap * 2u : 32u;
        TasrOnnxTensor *ni = (TasrOnnxTensor *)realloc(g->items, ncap * sizeof(TasrOnnxTensor));
        if (!ni) {
            free(name);
            free(data);
            return -1;
        }
        g->items = ni;
        g->cap = ncap;
    }
    g->items[g->count].name = name;
    g->items[g->count].data = data;
    g->items[g->count].count = count;
    g->count++;
    return 0;
}

static int onnx_parse_tensor(const uint8_t *buf, size_t len, char **name_out,
                             float **data_out, size_t *count_out, char *err, size_t cap) {
    TasrI64Vec dims = { 0 };
    TasrF32Vec floats = { 0 };
    TasrI64Vec i32s = { 0 };
    TasrI64Vec i64s = { 0 };
    int64_t ty = 0;
    const uint8_t *raw = NULL;
    size_t raw_len = 0;
    char *name = NULL;

    TasrPbIter it = { buf, len, 0 };
    TasrPbField f;
    int rc;
    while ((rc = pb_next(&it, &f, err, cap)) > 0) {
        switch (f.field_num) {
        case 1:
            if (pb_read_ints(&f, &dims, err, cap) != 0) goto fail;
            break;
        case 2:
            if (f.wire != TASR_PB_VARINT) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            ty = (int64_t)f.varint;
            break;
        case 4:
            if (pb_read_floats(&f, &floats, err, cap) != 0) goto fail;
            break;
        case 5:
            if (pb_read_ints(&f, &i32s, err, cap) != 0) goto fail;
            break;
        case 7:
            if (pb_read_ints(&f, &i64s, err, cap) != 0) goto fail;
            break;
        case 8:
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            free(name);
            name = tasr_strndup_checked(f.bytes, f.bytes_len);
            if (!name) {
                tasr_set_err(err, cap, "ONNX model: out of memory");
                goto fail;
            }
            break;
        case 9:
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            raw = f.bytes;
            raw_len = f.bytes_len;
            break;
        default:
            break;
        }
    }
    if (rc < 0) goto fail;

    size_t n = 1;
    for (size_t i = 0; i < dims.len; i++) {
        if (dims.data[i] < 0 || (uint64_t)dims.data[i] > (uint64_t)SIZE_MAX) {
            tasr_set_err(err, cap, "ONNX model: negative tensor size");
            goto fail;
        }
        if (tasr_mul_size(n, (size_t)dims.data[i], &n) != 0) {
            tasr_set_err(err, cap, "ONNX model: tensor too large");
            goto fail;
        }
    }

    float *vals = NULL;
    size_t count = 0;
    if (ty == 1) { /* FLOAT */
        if (raw_len > 0) {
            count = raw_len / 4u;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = tasr_le_f32(raw + i * 4u);
            }
        } else {
            vals = floats.data;
            count = floats.len;
            floats.data = NULL;
            floats.len = floats.cap = 0;
        }
    } else if (ty == 2) { /* UINT8 */
        if (raw_len > 0) {
            count = raw_len;
            vals = (float *)malloc(count * sizeof(float));
            if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
            for (size_t i = 0; i < count; i++) vals[i] = (float)raw[i];
        } else {
            count = i32s.len;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)(uint8_t)i32s.data[i];
            }
        }
    } else if (ty == 3) { /* INT8 */
        if (raw_len > 0) {
            count = raw_len;
            vals = (float *)malloc(count * sizeof(float));
            if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
            for (size_t i = 0; i < count; i++) vals[i] = (float)(int8_t)raw[i];
        } else {
            count = i32s.len;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)(int8_t)i32s.data[i];
            }
        }
    } else if (ty == 6) { /* INT32 */
        if (raw_len > 0) {
            count = raw_len / 4u;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)(int32_t)tasr_le32(raw + i * 4u);
            }
        } else {
            count = i32s.len;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)(int32_t)i32s.data[i];
            }
        }
    } else if (ty == 7) { /* INT64 */
        if (raw_len > 0) {
            count = raw_len / 8u;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)(int64_t)tasr_le64(raw + i * 8u);
            }
        } else {
            count = i64s.len;
            if (count > 0) {
                vals = (float *)malloc(count * sizeof(float));
                if (!vals) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
                for (size_t i = 0; i < count; i++) vals[i] = (float)i64s.data[i];
            }
        }
    } else {
        /* Other types (bool=9, string=8, undef=0, etc.) ignored as empty */
        vals = NULL;
        count = 0;
    }

    if (count != n && ty != 9 && ty != 8 && ty != 0) {
        free(vals);
        tasr_set_err(err, cap, "ONNX model: tensor size does not match its shape");
        goto fail;
    }

    if (!name) {
        name = tasr_strndup_checked((const uint8_t *)"", 0);
        if (!name) {
            free(vals);
            tasr_set_err(err, cap, "ONNX model: out of memory");
            goto fail;
        }
    }

    free(dims.data);
    free(floats.data);
    free(i32s.data);
    free(i64s.data);
    *name_out = name;
    *data_out = vals;
    *count_out = count;
    return 0;

fail:
    free(dims.data);
    free(floats.data);
    free(i32s.data);
    free(i64s.data);
    free(name);
    return -1;
}

static int onnx_parse_graph(TasrOnnxGraph *g, const uint8_t *buf, size_t len,
                            int depth, char *err, size_t cap);

static int onnx_parse_node(TasrOnnxGraph *g, const uint8_t *buf, size_t len,
                           int depth, char *err, size_t cap) {
    char *op = NULL;
    char *output = NULL;
    float *val_data = NULL;
    size_t val_count = 0;
    int has_val = 0;

    TasrPbIter it = { buf, len, 0 };
    TasrPbField f;
    int rc;
    while ((rc = pb_next(&it, &f, err, cap)) > 0) {
        if (f.field_num == 2 && !output) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            output = tasr_strndup_checked(f.bytes, f.bytes_len);
            if (!output) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
        } else if (f.field_num == 4) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            free(op);
            op = tasr_strndup_checked(f.bytes, f.bytes_len);
            if (!op) { tasr_set_err(err, cap, "ONNX model: out of memory"); goto fail; }
        } else if (f.field_num == 5) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                goto fail;
            }
            TasrPbIter ait = { f.bytes, f.bytes_len, 0 };
            TasrPbField af;
            int arc;
            while ((arc = pb_next(&ait, &af, err, cap)) > 0) {
                if (af.field_num == 5) {
                    if (af.wire != TASR_PB_BYTES) {
                        tasr_set_err(err, cap, "ONNX model: unexpected field type");
                        goto fail;
                    }
                    char *tname = NULL;
                    float *tdata = NULL;
                    size_t tcnt = 0;
                    if (onnx_parse_tensor(af.bytes, af.bytes_len, &tname, &tdata, &tcnt, err, cap) != 0) goto fail;
                    free(tname);
                    free(val_data);
                    val_data = tdata;
                    val_count = tcnt;
                    has_val = 1;
                } else if (af.field_num == 6) {
                    if (af.wire != TASR_PB_BYTES) {
                        tasr_set_err(err, cap, "ONNX model: unexpected field type");
                        goto fail;
                    }
                    if (onnx_parse_graph(g, af.bytes, af.bytes_len, depth + 1, err, cap) != 0) goto fail;
                }
            }
            if (arc < 0) goto fail;
        }
    }
    if (rc < 0) goto fail;

    if (op && strcmp(op, "Constant") == 0 && has_val && output) {
        if (onnx_insert(g, output, val_data, val_count) != 0) {
            tasr_set_err(err, cap, "ONNX model: out of memory");
            free(op);
            return -1;
        }
        output = NULL;
        val_data = NULL;
    }

    free(op);
    free(output);
    free(val_data);
    return 0;

fail:
    free(op);
    free(output);
    free(val_data);
    return -1;
}

static int onnx_parse_graph(TasrOnnxGraph *g, const uint8_t *buf, size_t len,
                            int depth, char *err, size_t cap) {
    if (depth > 8) {
        tasr_set_err(err, cap, "ONNX model: subgraphs nested too deep");
        return -1;
    }
    TasrPbIter it = { buf, len, 0 };
    TasrPbField f;
    int rc;
    while ((rc = pb_next(&it, &f, err, cap)) > 0) {
        if (f.field_num == 1) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                return -1;
            }
            if (onnx_parse_node(g, f.bytes, f.bytes_len, depth, err, cap) != 0) return -1;
        } else if (f.field_num == 5) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                return -1;
            }
            char *tname = NULL;
            float *tdata = NULL;
            size_t tcnt = 0;
            if (onnx_parse_tensor(f.bytes, f.bytes_len, &tname, &tdata, &tcnt, err, cap) != 0) return -1;
            if (onnx_insert(g, tname, tdata, tcnt) != 0) {
                tasr_set_err(err, cap, "ONNX model: out of memory");
                return -1;
            }
        }
    }
    return (rc < 0) ? -1 : 0;
}

int tasr_onnx_parse(const uint8_t *buf, size_t len, TasrOnnxGraph *out, char *err, size_t cap) {
    if (!buf || !out) {
        tasr_set_err(err, cap, "ONNX model: invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    int found = 0;
    TasrPbIter it = { buf, len, 0 };
    TasrPbField f;
    int rc;
    while ((rc = pb_next(&it, &f, err, cap)) > 0) {
        if (f.field_num == 7) {
            if (f.wire != TASR_PB_BYTES) {
                tasr_set_err(err, cap, "ONNX model: unexpected field type");
                tasr_onnx_free(out);
                return -1;
            }
            if (onnx_parse_graph(out, f.bytes, f.bytes_len, 0, err, cap) != 0) {
                tasr_onnx_free(out);
                return -1;
            }
            found = 1;
        }
    }
    if (rc < 0) {
        tasr_onnx_free(out);
        return -1;
    }
    if (!found) {
        tasr_onnx_free(out);
        tasr_set_err(err, cap, "not an ONNX model");
        return -1;
    }
    return 0;
}

const TasrOnnxTensor *tasr_onnx_find(const TasrOnnxGraph *g, const char *name) {
    if (!g || !name) return NULL;
    for (size_t i = 0; i < g->count; i++) {
        if (g->items[i].name && strcmp(g->items[i].name, name) == 0) {
            return &g->items[i];
        }
    }
    return NULL;
}

void tasr_onnx_free(TasrOnnxGraph *g) {
    if (!g) return;
    for (size_t i = 0; i < g->count; i++) {
        free(g->items[i].name);
        free(g->items[i].data);
    }
    free(g->items);
    memset(g, 0, sizeof(*g));
}

/* -------------------------------------------------------------------------
 * TZF1..TZF7 Binary Model Directory Parser (Zipformer2 & Zapformer v10)
 * ------------------------------------------------------------------------- */

static int tzf_align4(TasrBinReader *r) {
    size_t pad = (4u - (r->pos & 3u)) & 3u;
    if (pad != 0 && !tasr_br_take(r, pad)) return -1;
    return 0;
}

static char *tzf_read_str(TasrBinReader *r) {
    uint16_t n = 0;
    if (tasr_br_u16(r, &n) != 0) return NULL;
    const uint8_t *s = tasr_br_take(r, n);
    if (!s) return NULL;
    return tasr_strndup_checked(s, n);
}

int tasr_tzf_parse(const uint8_t *buf, size_t len, TasrTzfFile *out, char *err, size_t cap) {
    if (!buf || !out) {
        tasr_set_err(err, cap, "model file: invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->base = buf;
    out->size = len;

    TasrBinReader r = { buf, len, 0 };
    const uint8_t *magic = tasr_br_take(&r, 4u);
    if (!magic || !tasr_is_tzf_magic(magic)) {
        tasr_set_err(err, cap, "not a tinyasr model file (TZF1..TZF7)");
        return -1;
    }
    out->version = (int)(magic[3] - '0');
    int v2 = (out->version >= 2);
    int v3 = (out->version >= 3);

    uint32_t n_cfg = 0;
    if (tasr_br_u32(&r, &n_cfg) != 0) {
        tasr_set_err(err, cap, "model file: truncated cfg count");
        goto fail;
    }
    if (n_cfg > 0) {
        if ((size_t)n_cfg > len / 6u) {
            tasr_set_err(err, cap, "model file: invalid cfg count");
            goto fail;
        }
        out->cfg = (TasrTzfCfg *)calloc(n_cfg, sizeof(TasrTzfCfg));
        if (!out->cfg) { tasr_set_err(err, cap, "model file: out of memory"); goto fail; }
        for (uint32_t i = 0; i < n_cfg; i++) {
            char *k = tzf_read_str(&r);
            uint32_t uv = 0;
            if (!k || tasr_br_u32(&r, &uv) != 0) {
                free(k);
                tasr_set_err(err, cap, "model file: truncated cfg entry");
                goto fail;
            }
            out->cfg[out->n_cfg].key = k;
            out->cfg[out->n_cfg].val = (int32_t)uv;
            out->n_cfg++;
        }
    }

    if (v3) {
        uint32_t n_text = 0;
        if (tasr_br_u32(&r, &n_text) != 0) {
            tasr_set_err(err, cap, "model file: truncated text count");
            goto fail;
        }
        if (n_text > 0) {
            if ((size_t)n_text > len / 4u) {
                tasr_set_err(err, cap, "model file: invalid text count");
                goto fail;
            }
            out->text = (TasrTzfText *)calloc(n_text, sizeof(TasrTzfText));
            if (!out->text) { tasr_set_err(err, cap, "model file: out of memory"); goto fail; }
            for (uint32_t i = 0; i < n_text; i++) {
                char *k = tzf_read_str(&r);
                char *v = tzf_read_str(&r);
                if (!k || !v) {
                    free(k);
                    free(v);
                    tasr_set_err(err, cap, "model file: truncated text entry");
                    goto fail;
                }
                out->text[out->n_text].key = k;
                out->text[out->n_text].val = v;
                out->n_text++;
            }
        }
    }

    uint32_t n_tensors = 0;
    if (tasr_br_u32(&r, &n_tensors) != 0) {
        tasr_set_err(err, cap, "model file: truncated tensor count");
        goto fail;
    }
    if (n_tensors > 0) {
        if ((size_t)n_tensors > len / 4u) {
            tasr_set_err(err, cap, "model file: invalid tensor count");
            goto fail;
        }
        out->tensors = (TasrTzfTensor *)calloc(n_tensors, sizeof(TasrTzfTensor));
        if (!out->tensors) { tasr_set_err(err, cap, "model file: out of memory"); goto fail; }

        for (uint32_t i = 0; i < n_tensors; i++) {
            TasrTzfTensor *t = &out->tensors[out->n_tensors];
            t->name = tzf_read_str(&r);
            if (!t->name) {
                tasr_set_err(err, cap, "model file: truncated tensor name");
                goto fail;
            }
            out->n_tensors++;

            int is_int = 0;
            if (v2) {
                uint8_t flag = 0;
                if (tasr_br_u8(&r, &flag) != 0) {
                    tasr_set_err(err, cap, "model file: truncated tensor flag");
                    goto fail;
                }
                is_int = (flag == 1u);
            }
            t->is_int = is_int;

            uint8_t nd = 0;
            if (tasr_br_u8(&r, &nd) != 0 || nd > 8u) {
                tasr_set_err(err, cap, "model file: invalid tensor ndims");
                goto fail;
            }
            t->ndims = nd;

            size_t numel = 1u;
            for (uint8_t d = 0; d < nd; d++) {
                uint32_t dv = 0;
                if (tasr_br_u32(&r, &dv) != 0) {
                    tasr_set_err(err, cap, "model file: truncated tensor dims");
                    goto fail;
                }
                t->dims[d] = (size_t)dv;
                if (tasr_mul_size(numel, (size_t)dv, &numel) != 0) {
                    tasr_set_err(err, cap, "model file: tensor shape overflow");
                    goto fail;
                }
            }
            t->numel = numel;

            if (!is_int) {
                if (tzf_align4(&r) != 0) {
                    tasr_set_err(err, cap, "model file: truncated alignment padding");
                    goto fail;
                }
                size_t flen = 0;
                if (tasr_mul_size(numel, 4u, &flen) != 0) {
                    tasr_set_err(err, cap, "model file: f32 byte size overflow");
                    goto fail;
                }
                t->f32_off = r.pos;
                t->f32_len = flen;
                if (!tasr_br_take(&r, flen)) {
                    tasr_set_err(err, cap, "model file: truncated f32 tensor payload");
                    goto fail;
                }
            } else {
                uint8_t bits = 0, st = 0;
                uint32_t group32 = 0;
                if (tasr_br_u8(&r, &bits) != 0 ||
                    tasr_br_u32(&r, &group32) != 0 ||
                    tasr_br_u8(&r, &st) != 0) {
                    tasr_set_err(err, cap, "model file: truncated int tensor header");
                    goto fail;
                }
                size_t group = (size_t)group32;
                if (nd == 0 || numel == 0 || group == 0) {
                    tasr_set_err(err, cap, "model file: corrupted tensor header");
                    goto fail;
                }
                if (tzf_align4(&r) != 0) {
                    tasr_set_err(err, cap, "model file: truncated int alignment");
                    goto fail;
                }
                size_t rows = t->dims[0];
                size_t k_row = numel / rows;
                size_t n_grp = (k_row - 1u) / group + 1u;
                size_t row_padded = 0;
                size_t total = 0;
                if (tasr_mul_size(n_grp, group, &row_padded) != 0 ||
                    tasr_mul_size(rows, row_padded, &total) != 0) {
                    tasr_set_err(err, cap, "model file: int tensor size overflow");
                    goto fail;
                }
                size_t raw_len = 0;
                if (bits == 8u) {
                    raw_len = total;
                } else if (bits == 4u) {
                    raw_len = (total / 2u) + (total & 1u);
                } else {
                    tasr_set_err(err, cap, "model file: unsupported integer width %u", (unsigned)bits);
                    goto fail;
                }
                t->bits = bits;
                t->group = group;
                t->row_padded = row_padded;
                t->scale_type = st;
                t->raw_off = r.pos;
                t->raw_len = raw_len;
                if (!tasr_br_take(&r, raw_len)) {
                    tasr_set_err(err, cap, "model file: truncated int tensor payload");
                    goto fail;
                }
                if (tzf_align4(&r) != 0) {
                    tasr_set_err(err, cap, "model file: truncated scale alignment");
                    goto fail;
                }
                size_t ns = total / group;
                size_t scale_len = 0;
                if (tasr_mul_size(ns, (st == 1u) ? 2u : 4u, &scale_len) != 0) {
                    tasr_set_err(err, cap, "model file: scale size overflow");
                    goto fail;
                }
                t->scale_off = r.pos;
                t->scale_len = scale_len;
                if (!tasr_br_take(&r, scale_len)) {
                    tasr_set_err(err, cap, "model file: truncated scale payload");
                    goto fail;
                }
            }
        }
    }

    uint32_t n_pieces = 0;
    if (tasr_br_u32(&r, &n_pieces) != 0) {
        tasr_set_err(err, cap, "model file: truncated pieces count");
        goto fail;
    }
    if (n_pieces > 0) {
        if ((size_t)n_pieces > len / 2u) {
            tasr_set_err(err, cap, "model file: invalid pieces count");
            goto fail;
        }
        out->pieces = (char **)calloc(n_pieces, sizeof(char *));
        if (!out->pieces) { tasr_set_err(err, cap, "model file: out of memory"); goto fail; }
        for (uint32_t i = 0; i < n_pieces; i++) {
            char *p = tzf_read_str(&r);
            if (!p) {
                tasr_set_err(err, cap, "model file: truncated piece string");
                goto fail;
            }
            out->pieces[out->n_pieces++] = p;
        }
    }

    return 0;

fail:
    tasr_tzf_free(out);
    return -1;
}

void tasr_tzf_free(TasrTzfFile *f) {
    if (!f) return;
    for (size_t i = 0; i < f->n_cfg; i++) free(f->cfg[i].key);
    free(f->cfg);
    for (size_t i = 0; i < f->n_text; i++) {
        free(f->text[i].key);
        free(f->text[i].val);
    }
    free(f->text);
    for (size_t i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
    free(f->tensors);
    for (size_t i = 0; i < f->n_pieces; i++) free(f->pieces[i]);
    free(f->pieces);
    memset(f, 0, sizeof(*f));
}

int tasr_tzf_cfg_get(const TasrTzfFile *f, const char *key, int32_t *out) {
    if (!f || !key || !out) return -1;
    for (size_t i = f->n_cfg; i-- > 0;) {
        if (f->cfg[i].key && strcmp(f->cfg[i].key, key) == 0) {
            *out = f->cfg[i].val;
            return 0;
        }
    }
    return -1;
}

int32_t tasr_tzf_cfg_or(const TasrTzfFile *f, const char *key, int32_t def) {
    int32_t v = def;
    if (tasr_tzf_cfg_get(f, key, &v) == 0) return v;
    return def;
}

const char *tasr_tzf_text_get(const TasrTzfFile *f, const char *key) {
    if (!f || !key) return NULL;
    for (size_t i = f->n_text; i-- > 0;) {
        if (f->text[i].key && strcmp(f->text[i].key, key) == 0) {
            return f->text[i].val;
        }
    }
    return NULL;
}

const TasrTzfTensor *tasr_tzf_find(const TasrTzfFile *f, const char *name) {
    if (!f || !name) return NULL;
    for (size_t i = f->n_tensors; i-- > 0;) {
        if (f->tensors[i].name && strcmp(f->tensors[i].name, name) == 0) {
            return &f->tensors[i];
        }
    }
    return NULL;
}

int8_t tasr_tzf_int_code(const TasrTzfFile *f, const TasrTzfTensor *t, size_t r, size_t c) {
    if (!f || !t || !t->is_int) return 0;
    size_t i = r * t->row_padded + c;
    const uint8_t *raw = f->base + t->raw_off;
    if (t->bits == 8u) {
        return (int8_t)raw[i];
    }
    uint8_t b = raw[i >> 1];
    uint8_t nib = ((i & 1u) == 0u) ? (uint8_t)(b & 0x0fu) : (uint8_t)(b >> 4);
    return (int8_t)((int)nib - 8);
}

int tasr_tzf_tensor_scales(const TasrTzfFile *f, const TasrTzfTensor *t, float **out, size_t *out_n) {
    if (!f || !t || !t->is_int || !out || !out_n) return -1;
    *out = NULL;
    *out_n = 0;
    size_t elem_sz = (t->scale_type == 1u) ? 2u : 4u;
    size_t ns = t->scale_len / elem_sz;
    float *sc = (float *)malloc((ns > 0 ? ns : 1u) * sizeof(float));
    if (!sc) return -1;
    const uint8_t *sraw = f->base + t->scale_off;
    if (t->scale_type == 1u) {
        for (size_t i = 0; i < ns; i++) {
            sc[i] = tasr_f16_to_f32(tasr_le16(sraw + i * 2u));
        }
    } else {
        for (size_t i = 0; i < ns; i++) {
            sc[i] = tasr_le_f32(sraw + i * 4u);
        }
    }
    *out = sc;
    *out_n = ns;
    return 0;
}

int tasr_tzf_tensor_f32(const TasrTzfFile *f, const TasrTzfTensor *t, float **out, size_t *out_n) {
    if (!f || !t || !out || !out_n) return -1;
    *out = NULL;
    *out_n = 0;
    size_t n = t->numel;
    float *dst = (float *)malloc((n > 0 ? n : 1u) * sizeof(float));
    if (!dst) return -1;

    if (!t->is_int) {
        const uint8_t *raw = f->base + t->f32_off;
        for (size_t i = 0; i < n; i++) {
            dst[i] = tasr_le_f32(raw + i * 4u);
        }
        *out = dst;
        *out_n = n;
        return 0;
    }

    float *sc = NULL;
    size_t ns = 0;
    if (tasr_tzf_tensor_scales(f, t, &sc, &ns) != 0) {
        free(dst);
        return -1;
    }
    size_t rows = t->dims[0];
    size_t k = (rows > 0) ? (n / rows) : 0u;
    size_t gpr = t->row_padded / t->group;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < k; c++) {
            size_t si = r * gpr + c / t->group;
            float s = (si < ns) ? sc[si] : 0.0f;
            dst[r * k + c] = (float)tasr_tzf_int_code(f, t, r, c) * s;
        }
    }
    free(sc);
    *out = dst;
    *out_n = n;
    return 0;
}

/* -------------------------------------------------------------------------
 * TPAR4 Binary + Minimal JSON Header Parser (tinypar.tpar)
 * ------------------------------------------------------------------------- */

static const char *tpar_find_key(const char *s, const char *end, const char *key) {
    char needle[64];
    int nn = snprintf(needle, sizeof(needle), "\"%s\":", key);
    if (nn <= 0 || (size_t)nn >= sizeof(needle)) return NULL;
    size_t nlen = (size_t)nn;
    for (const char *p = s; p + nlen <= end; p++) {
        if (memcmp(p, needle, nlen) == 0) {
            return p + nlen;
        }
    }
    return NULL;
}

static const char *tpar_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int tpar_json_str(const char *s, const char *end, const char *key, char **out) {
    const char *p = tpar_find_key(s, end, key);
    if (!p) return -1;
    p = tpar_skip_ws(p, end);
    if (p >= end || *p != '"') return -1;
    p++;
    const char *q = p;
    while (q < end && *q != '"') q++;
    if (q >= end) return -1;
    *out = tasr_strndup_checked((const uint8_t *)p, (size_t)(q - p));
    return (*out != NULL) ? 0 : -1;
}

static int tpar_json_size(const char *s, const char *end, const char *key, size_t *out) {
    const char *p = tpar_find_key(s, end, key);
    if (!p) return -1;
    p = tpar_skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return -1;
    size_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        size_t d = (size_t)(*p - '0');
        if (v > (SIZE_MAX - d) / 10u) return -1;
        v = v * 10u + d;
        p++;
    }
    *out = v;
    return 0;
}

static int tpar_json_f32(const char *s, const char *end, const char *key, float *out) {
    const char *p = tpar_find_key(s, end, key);
    if (!p) return -1;
    p = tpar_skip_ws(p, end);
    const char *q = p;
    while (q < end && (isdigit((unsigned char)*q) || *q == '.' || *q == '-' || *q == '+' || *q == 'e' || *q == 'E')) {
        q++;
    }
    if (q == p || (size_t)(q - p) >= 64u) return -1;
    char tmp[64];
    memcpy(tmp, p, (size_t)(q - p));
    tmp[q - p] = '\0';
    char *ep = NULL;
    float v = strtof(tmp, &ep);
    if (!ep || ep != tmp + (q - p)) return -1;
    *out = v;
    return 0;
}

static int tpar_json_str_array(const char *s, const char *end, const char *key,
                               char ***out_arr, size_t *out_n) {
    const char *p = tpar_find_key(s, end, key);
    if (!p) return -1;
    while (p < end && *p != '[') p++;
    if (p >= end) return -1;
    p++;
    const char *close = p;
    while (close < end && *close != ']') close++;
    if (close >= end) return -1;

    char **arr = NULL;
    size_t n = 0, cap = 0;
    const char *cur = p;
    while (cur < close) {
        while (cur < close && *cur != '"') cur++;
        if (cur >= close) break;
        cur++;
        const char *q2 = cur;
        while (q2 < close && *q2 != '"') q2++;
        if (q2 >= close) goto fail;
        char *item = tasr_strndup_checked((const uint8_t *)cur, (size_t)(q2 - cur));
        if (!item) goto fail;
        if (n == cap) {
            size_t ncap = cap ? cap * 2u : 16u;
            char **na = (char **)realloc(arr, ncap * sizeof(char *));
            if (!na) { free(item); goto fail; }
            arr = na;
            cap = ncap;
        }
        arr[n++] = item;
        cur = q2 + 1;
    }
    *out_arr = arr;
    *out_n = n;
    return 0;

fail:
    for (size_t i = 0; i < n; i++) free(arr[i]);
    free(arr);
    return -1;
}

int tasr_tpar_parse(const uint8_t *buf, size_t len, TasrTparFile *out, char *err, size_t cap) {
    if (!buf || !out) {
        tasr_set_err(err, cap, "TPAR4: invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->base = buf;
    out->size = len;

    if (len < 12u || memcmp(buf, "TPAR4\0\0\0", 8u) != 0) {
        tasr_set_err(err, cap, "not a TPAR4 paragraph model");
        return -1;
    }
    size_t hlen = (size_t)tasr_le32(buf + 8u);
    if (hlen > len - 12u || hlen > (size_t)1024u * 1024u) {
        tasr_set_err(err, cap, "truncated or oversized TPAR4 header");
        return -1;
    }

    const char *hdr = (const char *)(buf + 12u);
    const char *hdr_end = hdr + hlen;

    if (tpar_json_str_array(hdr, hdr_end, "lang_list", &out->langs, &out->n_langs) != 0 ||
        out->n_langs == 0 || out->n_langs > 512u) {
        tasr_set_err(err, cap, "invalid TPAR4 lang_list");
        goto fail;
    }

    float tau_pp = 0.34f;
    float tau_nl = 0.45f;
    (void)tpar_json_f32(hdr, hdr_end, "tau_pp", &tau_pp);
    (void)tpar_json_f32(hdr, hdr_end, "tau_nl", &tau_nl);
    if (!isfinite(tau_pp) || !isfinite(tau_nl)) {
        tasr_set_err(err, cap, "non-finite TPAR4 thresholds");
        goto fail;
    }
    if (tau_pp < 0.05f) tau_pp = 0.05f;
    if (tau_pp > 0.95f) tau_pp = 0.95f;
    if (tau_nl < 0.05f) tau_nl = 0.05f;
    if (tau_nl > 0.95f) tau_nl = 0.95f;
    out->tau_pp = tau_pp;
    out->tau_nl = tau_nl;

    const char *tp = tpar_find_key(hdr, hdr_end, "tensors");
    if (!tp) {
        tasr_set_err(err, cap, "missing TPAR4 tensors header");
        goto fail;
    }
    while (tp < hdr_end && *tp != '[') tp++;
    if (tp >= hdr_end) {
        tasr_set_err(err, cap, "invalid TPAR4 tensors header");
        goto fail;
    }
    tp++;

    size_t tcap = 0;
    size_t off = 12u + hlen;
    const char *cur = tp;
    while (cur < hdr_end) {
        cur = tpar_skip_ws(cur, hdr_end);
        if (cur >= hdr_end || *cur == ']') break;
        if (*cur == ',') { cur++; continue; }
        if (*cur != '{') {
            tasr_set_err(err, cap, "invalid TPAR4 tensor entry");
            goto fail;
        }
        const char *obj_start = cur + 1;
        const char *obj_end = obj_start;
        while (obj_end < hdr_end && *obj_end != '}') obj_end++;
        if (obj_end >= hdr_end) {
            tasr_set_err(err, cap, "unterminated TPAR4 tensor entry");
            goto fail;
        }

        char *tname = NULL;
        char *dtype = NULL;
        if (tpar_json_str(obj_start, obj_end, "name", &tname) != 0 ||
            tpar_json_str(obj_start, obj_end, "dtype", &dtype) != 0) {
            free(tname);
            free(dtype);
            tasr_set_err(err, cap, "invalid TPAR4 tensor metadata");
            goto fail;
        }

        const char *sp = tpar_find_key(obj_start, obj_end, "shape");
        if (!sp) {
            free(tname);
            free(dtype);
            tasr_set_err(err, cap, "missing TPAR4 tensor shape");
            goto fail;
        }
        while (sp < obj_end && *sp != '[') sp++;
        const char *se = sp;
        while (se < obj_end && *se != ']') se++;
        if (sp >= obj_end || se >= obj_end) {
            free(tname);
            free(dtype);
            tasr_set_err(err, cap, "invalid TPAR4 tensor shape");
            goto fail;
        }
        size_t numel = 1u;
        const char *dp = sp + 1;
        int got_dim = 0;
        while (dp < se) {
            dp = tpar_skip_ws(dp, se);
            if (dp >= se) break;
            if (*dp == ',') { dp++; continue; }
            if (!isdigit((unsigned char)*dp)) {
                free(tname);
                free(dtype);
                tasr_set_err(err, cap, "invalid TPAR4 shape dimension");
                goto fail;
            }
            size_t dim = 0;
            while (dp < se && isdigit((unsigned char)*dp)) {
                size_t d = (size_t)(*dp - '0');
                if (dim > (SIZE_MAX - d) / 10u) {
                    free(tname);
                    free(dtype);
                    tasr_set_err(err, cap, "TPAR4 shape overflow");
                    goto fail;
                }
                dim = dim * 10u + d;
                dp++;
            }
            got_dim = 1;
            if (tasr_mul_size(numel, dim, &numel) != 0) {
                free(tname);
                free(dtype);
                tasr_set_err(err, cap, "TPAR4 numel overflow");
                goto fail;
            }
        }
        if (!got_dim || numel == 0 || numel > 2000000u) {
            free(tname);
            free(dtype);
            tasr_set_err(err, cap, "invalid TPAR4 tensor numel");
            goto fail;
        }

        int is_q4 = (strcmp(dtype, "q4g64") == 0);
        free(dtype);

        size_t n_packed = 0, n_scales = 0, n_bytes = 0;
        if (is_q4) {
            if (tpar_json_size(obj_start, obj_end, "n_packed", &n_packed) != 0 ||
                tpar_json_size(obj_start, obj_end, "n_scales", &n_scales) != 0) {
                free(tname);
                tasr_set_err(err, cap, "missing TPAR4 q4 sizes");
                goto fail;
            }
            size_t total_bytes = 0, end_off = 0;
            size_t need_groups = (numel + 63u) / 64u;
            size_t need_packed = (numel + 1u) / 2u;
            if (tasr_add_size(n_packed, n_scales, &total_bytes) != 0 ||
                tasr_add_size(off, total_bytes, &end_off) != 0 ||
                end_off > len || n_packed < need_packed ||
                (n_scales & 1u) != 0u || (n_scales / 2u) < need_groups) {
                free(tname);
                tasr_set_err(err, cap, "truncated TPAR4 q4 tensor");
                goto fail;
            }
            n_bytes = total_bytes;
        } else {
            if (tpar_json_size(obj_start, obj_end, "n_bytes", &n_bytes) != 0) {
                free(tname);
                tasr_set_err(err, cap, "missing TPAR4 f16 n_bytes");
                goto fail;
            }
            size_t expect_bytes = 0, end_off = 0;
            if (tasr_mul_size(numel, 2u, &expect_bytes) != 0 ||
                tasr_add_size(off, n_bytes, &end_off) != 0 ||
                end_off > len || n_bytes != expect_bytes) {
                free(tname);
                tasr_set_err(err, cap, "truncated TPAR4 f16 tensor");
                goto fail;
            }
        }

        if (out->n_tensors >= 256u) {
            free(tname);
            tasr_set_err(err, cap, "too many TPAR4 tensors");
            goto fail;
        }
        if (out->n_tensors == tcap) {
            size_t ncap = tcap ? tcap * 2u : 32u;
            TasrTparTensor *nt = (TasrTparTensor *)realloc(out->tensors, ncap * sizeof(TasrTparTensor));
            if (!nt) {
                free(tname);
                tasr_set_err(err, cap, "TPAR4: out of memory");
                goto fail;
            }
            out->tensors = nt;
            tcap = ncap;
        }
        TasrTparTensor *tt = &out->tensors[out->n_tensors++];
        tt->name = tname;
        tt->is_q4 = is_q4;
        tt->numel = numel;
        tt->n_packed = n_packed;
        tt->n_scales = n_scales;
        tt->data_off = off;
        tt->n_bytes = n_bytes;

        off += n_bytes;
        cur = obj_end + 1;
    }

    if (out->n_tensors == 0) {
        tasr_set_err(err, cap, "invalid TPAR4 tensor count");
        goto fail;
    }
    return 0;

fail:
    tasr_tpar_free(out);
    return -1;
}

void tasr_tpar_free(TasrTparFile *f) {
    if (!f) return;
    for (size_t i = 0; i < f->n_langs; i++) free(f->langs[i]);
    free(f->langs);
    for (size_t i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
    free(f->tensors);
    memset(f, 0, sizeof(*f));
}

const TasrTparTensor *tasr_tpar_find(const TasrTparFile *f, const char *name) {
    if (!f || !name) return NULL;
    for (size_t i = 0; i < f->n_tensors; i++) {
        if (f->tensors[i].name && strcmp(f->tensors[i].name, name) == 0) {
            return &f->tensors[i];
        }
    }
    return NULL;
}

/* -------------------------------------------------------------------------
 * Bounds-Checked Sequential Binary Reader (tinylid.bin)
 * ------------------------------------------------------------------------- */

const uint8_t *tasr_br_take(TasrBinReader *r, size_t n) {
    if (!r) return NULL;
    if (n == 0) return r->buf ? (r->buf + r->pos) : (const uint8_t *)"";
    if (!r->buf || r->pos > r->len || n > r->len - r->pos) return NULL;
    const uint8_t *p = r->buf + r->pos;
    r->pos += n;
    return p;
}

int tasr_br_u8(TasrBinReader *r, uint8_t *out) {
    if (!out) return -1;
    const uint8_t *p = tasr_br_take(r, 1u);
    if (!p) return -1;
    *out = p[0];
    return 0;
}

int tasr_br_u16(TasrBinReader *r, uint16_t *out) {
    if (!out) return -1;
    const uint8_t *p = tasr_br_take(r, 2u);
    if (!p) return -1;
    *out = tasr_le16(p);
    return 0;
}

int tasr_br_u32(TasrBinReader *r, uint32_t *out) {
    if (!out) return -1;
    const uint8_t *p = tasr_br_take(r, 4u);
    if (!p) return -1;
    *out = tasr_le32(p);
    return 0;
}

int tasr_br_f32s(TasrBinReader *r, float *dst, size_t n) {
    if (n == 0) return 0;
    if (!dst || n > SIZE_MAX / 4u) return -1;
    const uint8_t *p = tasr_br_take(r, n * 4u);
    if (!p) return -1;
    for (size_t i = 0; i < n; i++) {
        dst[i] = tasr_le_f32(p + i * 4u);
    }
    return 0;
}
