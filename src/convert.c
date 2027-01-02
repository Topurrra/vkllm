/* Native C11 HuggingFace safetensors -> .vklm v2 converter (0 Python/NumPy).
   Streams memory-mapped safetensors shards through a multi-threaded quantizer
   (WT_Q8, WT_Q4, WT_KF4, WT_F16, WT_F32) with optional direct WT_RP_* 4-row
   tile pre-transposition and atomic .part -> final rename. */

#include "convert.h"
#include "cli/cvec_extract.h"
#include "model_meta.h"
#include "formats/public/vklm_format.h"
#include "core/public/hadamard.h"
#include "core/public/exl3_trellis.h"
#include "platform.h"
#include "cJSON.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#endif

#define CONV_PI           3.14159265358979323846
#define CONV_ENGRAM_ALIGN 4096ull
#define CONV_DATA_ALIGN   64ull
#define CONV_MAX_HDR_JSON (128ull * 1024ull * 1024ull)
#define CONV_MAX_CFG_JSON (64u * 1024u * 1024u)
#define CONV_CHUNK_BYTES  (64u * 1024u * 1024u)

/* ============================================================================
 * Utilities: error reporting, strings, paths, UTF-8 file ops
 * ============================================================================ */

static void set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    err[cap - 1] = '\0';
}

static char *xstrndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *xstrdup(const char *s) {
    return xstrndup(s, strlen(s));
}

static int starts_with(const char *s, const char *pre) {
    return strncmp(s, pre, strlen(pre)) == 0;
}

static int ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && memcmp(s + ls - lf, suf, lf) == 0;
}

static int join_path(char *dst, size_t cap, const char *dir, const char *name) {
    size_t ld = strlen(dir);
    while (ld > 0 && (dir[ld - 1] == '/' || dir[ld - 1] == '\\')) ld--;
    int n = snprintf(dst, cap, "%.*s/%s", (int)ld, dir, name);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static char *read_whole_file(const char *path, size_t max_bytes, size_t *out_len) {
    uint64_t sz = file_size_utf8(path);
    if (sz > (uint64_t)max_bytes) return NULL;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return NULL;
    size_t len = (size_t)sz;
    char *buf = (char *)malloc(len + 1);
    if (!buf) { fclose(f); return NULL; }
    if (len > 0 && fread(buf, 1, len, f) != len) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[len] = '\0';
    fclose(f);
    if (out_len) *out_len = len;
    return buf;
}

static int file_exists_utf8(const char *path) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void remove_utf8(const char *path) {
    if (!path || !*path) return;
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wlen > 0) {
        wchar_t *w = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
        if (w) {
            MultiByteToWideChar(CP_UTF8, 0, path, -1, w, wlen);
            DeleteFileW(w);
            free(w);
        }
    }
#else
    remove(path);
#endif
}

static int atomic_rename_utf8(const char *src, const char *dst) {
#ifdef _WIN32
    int ws_len = MultiByteToWideChar(CP_UTF8, 0, src, -1, NULL, 0);
    int wd_len = MultiByteToWideChar(CP_UTF8, 0, dst, -1, NULL, 0);
    if (ws_len <= 0 || wd_len <= 0) return -1;
    wchar_t *ws = (wchar_t *)malloc((size_t)ws_len * sizeof(wchar_t));
    wchar_t *wd = (wchar_t *)malloc((size_t)wd_len * sizeof(wchar_t));
    if (!ws || !wd) { free(ws); free(wd); return -1; }
    MultiByteToWideChar(CP_UTF8, 0, src, -1, ws, ws_len);
    MultiByteToWideChar(CP_UTF8, 0, dst, -1, wd, wd_len);
    BOOL ok = MoveFileExW(ws, wd, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    free(ws);
    free(wd);
    return ok ? 0 : -1;
#else
    return rename(src, dst) == 0 ? 0 : -1;
#endif
}

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

/* ============================================================================
 * Self-contained IEEE-754 float conversions & quantization math
 * (Exact parity with tools/convert.py, no dependency on operations/ or kernels)
 * ============================================================================ */

static const float CONV_KF4_VALUES[16] = {
    -127.0f, -96.0f, -75.0f, -58.0f, -43.0f, -30.0f, -18.0f, -6.0f,
       6.0f,  18.0f,  30.0f,  43.0f,  58.0f,  75.0f,  96.0f, 127.0f
};

static inline uint16_t conv_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = 14 - new_exp;
        uint32_t sub = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (sub & 1u))) sub++;
        return (uint16_t)(sign | sub);
    }
    uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) {
        rounded = 0;
        new_exp++;
        if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}

static inline float conv_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline float conv_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float conv_fp8_e4m3_to_f32(uint8_t x) {
    uint32_t sign = (uint32_t)(x >> 7) << 31;
    uint32_t exp = (x >> 3) & 0x0Fu;
    uint32_t mant = x & 0x07u;
    if (exp == 15 && mant == 7) return 0.0f; /* E4M3FN NaN */
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = 1 - 7;
            while ((mant & 0x08u) == 0) { mant <<= 1; e--; }
            mant &= 0x07u;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 20);
        }
    } else {
        out = sign | ((exp + (127 - 7)) << 23) | (mant << 20);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static void quant_row_q8(const float *x, int cols, uint8_t *dst) {
    int nb = cols / QBLOCK;
    uint16_t *sc = (uint16_t *)dst;
    int8_t *qs = (int8_t *)(dst + (size_t)nb * 2);
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        float amax = 0.0f;
        for (int j = 0; j < QBLOCK; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        uint16_t d16 = conv_f32_to_f16(amax / 127.0f);
        float df = conv_f16_to_f32(d16);
        sc[b] = d16;
        int8_t *qb = qs + (size_t)b * QBLOCK;
        if (df > 0.0f) {
            float inv = 1.0f / df;
            for (int j = 0; j < QBLOCK; j++) {
                int q = (int)nearbyintf(xb[j] * inv);
                if (q < -127) q = -127;
                else if (q > 127) q = 127;
                qb[j] = (int8_t)q;
            }
        } else {
            memset(qb, 0, QBLOCK);
        }
    }
}

static void quant_row_q4(const float *x, int cols, uint8_t *dst) {
    static const float cs[4] = { -8.0f, -7.5f, -7.0f, -6.5f };
    int nb = cols / QBLOCK;
    uint16_t *sc = (uint16_t *)dst;
    uint8_t *pk = dst + (size_t)nb * 2;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        float mx = xb[0], amax = fabsf(xb[0]);
        for (int j = 1; j < QBLOCK; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) { amax = a; mx = xb[j]; }
        }
        uint16_t best_d16 = 0;
        uint8_t best_q[QBLOCK];
        float best_e = 1e38f;
        for (int ci = 0; ci < 4; ci++) {
            uint16_t d16 = conv_f32_to_f16(mx / cs[ci]);
            float df = conv_f16_to_f32(d16);
            uint8_t qtmp[QBLOCK];
            float err = 0.0f;
            if (df != 0.0f) {
                float inv = 1.0f / df;
                for (int j = 0; j < QBLOCK; j++) {
                    int q = (int)nearbyintf(xb[j] * inv);
                    if (q < -8) q = -8;
                    else if (q > 7) q = 7;
                    float diff = (float)q * df - xb[j];
                    err += diff * diff;
                    qtmp[j] = (uint8_t)(q + 8);
                }
            } else {
                for (int j = 0; j < QBLOCK; j++) {
                    err += xb[j] * xb[j];
                    qtmp[j] = 8;
                }
            }
            if (ci == 0 || err < best_e) {
                best_e = err;
                best_d16 = d16;
                memcpy(best_q, qtmp, QBLOCK);
            }
        }
        sc[b] = best_d16;
        uint8_t *pb = pk + (size_t)b * 16;
        for (int j = 0; j < 16; j++)
            pb[j] = (uint8_t)(best_q[j] | (best_q[j + 16] << 4));
    }
}

static void quant_row_kf4(const float *x, int cols, uint8_t *dst) {
    static const float divs[4] = { 127.0f, 121.0f, 115.0f, 109.0f };
    int nb = cols / QBLOCK;
    uint16_t *sc = (uint16_t *)dst;
    uint8_t *pk = dst + (size_t)nb * 2;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        float amax = 0.0f;
        for (int j = 0; j < QBLOCK; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        uint16_t best_d16 = 0;
        uint8_t best_idx[QBLOCK];
        float best_e = 1e38f;
        for (int di = 0; di < 4; di++) {
            uint16_t d16 = conv_f32_to_f16(amax / divs[di]);
            float df = conv_f16_to_f32(d16);
            uint8_t itmp[QBLOCK];
            float err = 0.0f;
            float inv = df != 0.0f ? (1.0f / df) : 0.0f;
            for (int j = 0; j < QBLOCK; j++) {
                float nz = df != 0.0f ? (xb[j] * inv) : 0.0f;
                int best_k = 0;
                float best_d = fabsf(nz - CONV_KF4_VALUES[0]);
                for (int k = 1; k < 16; k++) {
                    float dd = fabsf(nz - CONV_KF4_VALUES[k]);
                    if (dd < best_d) { best_d = dd; best_k = k; }
                }
                float diff = CONV_KF4_VALUES[best_k] * df - xb[j];
                err += diff * diff;
                itmp[j] = (uint8_t)best_k;
            }
            if (di == 0 || err < best_e) {
                best_e = err;
                best_d16 = d16;
                memcpy(best_idx, itmp, QBLOCK);
            }
        }
        sc[b] = best_d16;
        uint8_t *pb = pk + (size_t)b * 16;
        for (int j = 0; j < 16; j++)
            pb[j] = (uint8_t)(best_idx[j] | (best_idx[j + 16] << 4));
    }
}

static void quant_row_tq2_imp(const float *x, int cols, const float *imp, uint8_t *dst) {
    int nb = cols / QBLOCK;
    float row_d = 1.0f;
    memcpy(dst, &row_d, 4u);
    uint16_t *sc = (uint16_t *)(dst + 4u);
    uint8_t *pk = dst + 4u + (size_t)nb * 2u;
    static const double TH_MULT[4] = { 0.80, 1.00, 1.20, 1.45 };
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        const float *wb = imp ? (imp + (size_t)b * QBLOCK) : NULL;
        double sum_abs = 0.0, sum_w = 0.0;
        for (int j = 0; j < QBLOCK; j++) {
            double wj = wb ? (double)wb[j] : 1.0;
            sum_abs += wj * fabs((double)xb[j]);
            sum_w += wj;
        }
        double s0 = (sum_w > 0.0) ? (sum_abs / sum_w) : 0.0;
        double best_d = 0.0, best_err = 1e300;
        if (s0 > 0.0) {
            for (int ci = 0; ci < 4; ci++) {
                double th = s0 * TH_MULT[ci];
                double num = 0.0, den = 0.0;
                for (int j = 0; j < QBLOCK; j++) {
                    double wj = wb ? (double)wb[j] : 1.0;
                    double v = (double)xb[j];
                    int q = (v > 0.5 * th) ? 1 : (v < -0.5 * th) ? -1 : 0;
                    if (q != 0) { num += wj * (double)q * v; den += wj; }
                }
                double cand = (den > 0.0 && num > 0.0) ? (num / den) : 0.0;
                uint16_t d16 = conv_f32_to_f16((float)cand);
                double d = (double)conv_f16_to_f32(d16);
                double err = 0.0;
                double inv = d > 0.0 ? (1.0 / d) : 0.0;
                for (int j = 0; j < QBLOCK; j++) {
                    double wj = wb ? (double)wb[j] : 1.0;
                    int q = (d > 0.0) ? (int)lrint((double)xb[j] * inv) : 0;
                    if (q < -1) q = -1;
                    else if (q > 1) q = 1;
                    double diff = (double)q * d - (double)xb[j];
                    err += wj * diff * diff;
                }
                if (err < best_err) { best_err = err; best_d = d; }
            }
        }
        uint16_t d16 = conv_f32_to_f16((float)best_d);
        float d = conv_f16_to_f32(d16);
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        sc[b] = d16;
        uint8_t *pb = pk + (size_t)b * 8u;
        for (int k = 0; k < 8; k++) {
            uint8_t byte = 0u;
            for (int s = 0; s < 4; s++) {
                int q = (d > 0.0f) ? (int)lrintf(xb[4 * k + s] * inv) : 0;
                if (q < -1) q = -1;
                else if (q > 1) q = 1;
                byte |= (uint8_t)((uint32_t)(q + 1) << (2 * s));
            }
            pb[k] = byte;
        }
    }
}

static void quant_row_tq2(const float *x, int cols, uint8_t *dst) {
    quant_row_tq2_imp(x, cols, NULL, dst);
}

/* Asymmetric 2-bit (WT_Q2A) / 3-bit (WT_Q3) row quantizer matching tools/convert.py:quant_asym
   with post-Hadamard shrink candidates + weighted least-squares refinement. cols % 256 == 0. */
static void quant_row_asym(const float *x, int cols, int bits, const float *imp, uint8_t *dst) {
    const int nb = cols / QBLOCK;
    const int L = (1 << bits) - 1;
    const float Lf = (float)L;
    float d_arr[2048], lo_arr[2048];
    float *d_blk = (nb <= 2048) ? d_arr : (float *)malloc((size_t)nb * sizeof(float));
    float *lo_blk = (nb <= 2048) ? lo_arr : (float *)malloc((size_t)nb * sizeof(float));
    if (!d_blk || !lo_blk) {
        if (d_blk != d_arr) free(d_blk);
        if (lo_blk != lo_arr) free(lo_blk);
        memset(dst, 0, weight_row_bytes(bits == 3 ? WT_Q3 : WT_Q2A, cols));
        return;
    }
    static const float CAND_A[9] = { 1.00f, 0.92f, 0.84f, 1.00f, 0.90f, 0.80f, 0.76f, 0.72f, 0.68f };
    static const float CAND_C[9] = { 1.00f, 0.92f, 0.84f, 0.90f, 1.00f, 0.80f, 0.76f, 0.72f, 0.68f };

    float max_d = 0.0f, max_mn = 0.0f;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        const float *wb = imp ? (imp + (size_t)b * QBLOCK) : NULL;
        float bmin = 0.0f, bmax = 0.0f;
        for (int j = 0; j < QBLOCK; j++) {
            if (xb[j] < bmin) bmin = xb[j];
            if (xb[j] > bmax) bmax = xb[j];
        }
        float best_lo = bmin, best_d = (bmax - bmin) / Lf;
        if (best_d < 1e-12f) best_d = 1e-12f;
        double best_e = 1e300;
        for (int ci = 0; ci < 9; ci++) {
            float lo = bmin * CAND_A[ci];
            float hi = bmax * CAND_C[ci];
            float d = (hi - lo) / Lf;
            if (d < 1e-12f) d = 1e-12f;
            float inv = 1.0f / d;
            double e = 0.0;
            for (int j = 0; j < QBLOCK; j++) {
                float q = floorf((xb[j] - lo) * inv + 0.5f);
                if (q < 0.0f) q = 0.0f; else if (q > Lf) q = Lf;
                double diff = (double)(q * d + lo - xb[j]);
                double wj = wb ? (double)wb[j] : 1.0;
                e += wj * diff * diff;
            }
            if (e < best_e) { best_e = e; best_lo = lo; best_d = d; }
        }
        /* Two iterations of weighted least-squares (Lloyd-Max) refinement */
        for (int it = 0; it < 2; it++) {
            double sw = 0.0, swq = 0.0, swqq = 0.0, swx = 0.0, swqx = 0.0;
            float inv = 1.0f / best_d;
            for (int j = 0; j < QBLOCK; j++) {
                float qf = floorf((xb[j] - best_lo) * inv + 0.5f);
                if (qf < 0.0f) qf = 0.0f; else if (qf > Lf) qf = Lf;
                double q = (double)qf, wj = wb ? (double)wb[j] : 1.0, xv = (double)xb[j];
                sw += wj; swq += wj * q; swqq += wj * q * q; swx += wj * xv; swqx += wj * q * xv;
            }
            double det = sw * swqq - swq * swq;
            double ref = sw * swqq;
            if (det > 1e-9 * (ref > 1e-30 ? ref : 1e-30)) {
                float d2 = (float)((sw * swqx - swq * swx) / det);
                float lo2 = (float)((swqq * swx - swq * swqx) / det);
                if (d2 < 1e-12f) d2 = 1e-12f;
                if (lo2 > 0.0f) lo2 = 0.0f;
                float inv2 = 1.0f / d2;
                double e2 = 0.0;
                for (int j = 0; j < QBLOCK; j++) {
                    float qf = floorf((xb[j] - lo2) * inv2 + 0.5f);
                    if (qf < 0.0f) qf = 0.0f; else if (qf > Lf) qf = Lf;
                    double diff = (double)(qf * d2 + lo2 - xb[j]);
                    double wj = wb ? (double)wb[j] : 1.0;
                    e2 += wj * diff * diff;
                }
                if (e2 < best_e) { best_e = e2; best_lo = lo2; best_d = d2; }
                else break;
            } else break;
        }
        d_blk[b] = best_d;
        lo_blk[b] = best_lo;
        if (best_d > max_d) max_d = best_d;
        if (-best_lo > max_mn) max_mn = -best_lo;
    }

    uint16_t dsc16 = conv_f32_to_f16(max_d / 255.0f);
    uint16_t dmn16 = conv_f32_to_f16(max_mn / 255.0f);
    float dsc32 = conv_f16_to_f32(dsc16);
    float dmn32 = conv_f16_to_f32(dmn16);
    memcpy(dst + 0, &dsc16, 2u);
    memcpy(dst + 2, &dmn16, 2u);
    uint8_t *sc8 = dst + 4u;
    uint8_t *mn8 = dst + 4u + (size_t)nb;
    uint8_t *qdata = dst + 4u + (size_t)nb * 2u;
    size_t gbytes = (bits == 3) ? 96u : 64u;

    for (int g = 0; g < nb / 8; g++) {
        uint8_t qg[8][QBLOCK];
        for (int k = 0; k < 8; k++) {
            int b = g * 8 + k;
            int s8 = (dsc32 > 0.0f) ? (int)lrintf(d_blk[b] / dsc32) : 0;
            if (s8 < 0) s8 = 0; else if (s8 > 255) s8 = 255;
            if (d_blk[b] > 1e-11f && s8 < 1) s8 = 1;
            int m8 = (dmn32 > 0.0f) ? (int)lrintf((-lo_blk[b]) / dmn32) : 0;
            if (m8 < 0) m8 = 0; else if (m8 > 255) m8 = 255;
            sc8[b] = (uint8_t)s8;
            mn8[b] = (uint8_t)m8;
            float dq = dsc32 * (float)s8;
            float mq = dmn32 * (float)m8;
            float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
            const float *xb = x + (size_t)b * QBLOCK;
            for (int j = 0; j < QBLOCK; j++) {
                int q = (dq > 0.0f) ? (int)lrintf((xb[j] + mq) * inv) : 0;
                if (q < 0) q = 0; else if (q > L) q = L;
                qg[k][j] = (uint8_t)q;
            }
        }
        uint8_t *gp = qdata + (size_t)g * gbytes;
        uint8_t *g0 = gp;
        uint8_t *g1 = gp + 32u;
        uint8_t *gh = (bits == 3) ? (gp + 64u) : NULL;
        for (int k = 0; k < 8; k++) {
            for (int s = 0; s < 4; s++) {
                int pos = 4 * k + s;
                uint8_t v0 = 0, v1 = 0, vh = 0;
                for (int i = 0; i < 4; i++) {
                    uint8_t w0 = qg[k][4 * i + s];
                    uint8_t w1 = qg[k][16 + 4 * i + s];
                    v0 |= (uint8_t)((w0 & 3u) << (2 * i));
                    v1 |= (uint8_t)((w1 & 3u) << (2 * i));
                    if (gh) {
                        vh |= (uint8_t)(((w0 >> 2) & 1u) << (2 * i));
                        vh |= (uint8_t)(((w1 >> 2) & 1u) << (2 * i + 1));
                    }
                }
                g0[pos] = v0;
                g1[pos] = v1;
                if (gh) gh[pos] = vh;
            }
        }
    }
    if (d_blk != d_arr) free(d_blk);
    if (lo_blk != lo_arr) free(lo_blk);
}

static const int8_t CONV_IQ4NL_CB[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static void quant_row_iq4nl(const float *x, int cols, uint8_t *dst) {
    int nb = cols / QBLOCK;
    uint16_t *sc = (uint16_t *)dst;
    uint8_t *pk = dst + (size_t)nb * 2u;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * QBLOCK;
        float amax = 0.0f;
        for (int j = 0; j < QBLOCK; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        uint16_t d16 = conv_f32_to_f16(amax / 127.0f);
        float d = conv_f16_to_f32(d16);
        float inv = d != 0.0f ? (1.0f / d) : 0.0f;
        uint8_t idx[QBLOCK];
        for (int j = 0; j < QBLOCK; j++) {
            float v = d != 0.0f ? (xb[j] * inv) : 0.0f;
            int best_k = 0;
            float best_err = fabsf(v - (float)CONV_IQ4NL_CB[0]);
            for (int k = 1; k < 16; k++) {
                float e = fabsf(v - (float)CONV_IQ4NL_CB[k]);
                if (e < best_err) { best_err = e; best_k = k; }
            }
            idx[j] = (uint8_t)best_k;
        }
        sc[b] = d16;
        uint8_t *pb = pk + (size_t)b * 16u;
        for (int j = 0; j < 16; j++)
            pb[j] = (uint8_t)(idx[j] | (idx[j + 16] << 4));
    }
}

static void quant_row_f16(const float *x, int cols, uint8_t *dst) {
    uint16_t *out = (uint16_t *)dst;
    for (int j = 0; j < cols; j++) out[j] = conv_f32_to_f16(x[j]);
}

static void quant_row_dispatch_imp(int qtype, const float *x, int cols, const float *imp, uint8_t *dst) {
    switch (qtype) {
    case WT_Q8:    quant_row_q8(x, cols, dst); break;
    case WT_Q4:    quant_row_q4(x, cols, dst); break;
    case WT_KF4:   quant_row_kf4(x, cols, dst); break;
    case WT_IQ4NL: quant_row_iq4nl(x, cols, dst); break;
    case WT_Q3:    quant_row_asym(x, cols, 3, imp, dst); break;
    case WT_Q2A:   quant_row_asym(x, cols, 2, imp, dst); break;
    case WT_TQ2:   quant_row_tq2_imp(x, cols, imp, dst); break;
    case WT_MXFP4: mxfp4_quantize_row_f32(x, cols, dst); break;
    case WT_F16:   quant_row_f16(x, cols, dst); break;
    default:       memcpy(dst, x, (size_t)cols * 4); break;
    }
}

static void quant_row_dispatch(int qtype, const float *x, int cols, uint8_t *dst) {
    quant_row_dispatch_imp(qtype, x, cols, NULL, dst);
}

/* ============================================================================
 * Safetensors reader (single-file & sharded index, zero-copy mmap)
 * ============================================================================ */

enum {
    ST_F32 = 0,
    ST_F16 = 1,
    ST_BF16 = 2,
    ST_F8_E4M3 = 3,
    ST_I64 = 4,
    ST_I32 = 5,
    ST_U8 = 6
};

static int st_parse_dtype(const char *s, size_t *elem_sz) {
    if (!s) return -1;
    if (!strcmp(s, "F32"))     { *elem_sz = 4; return ST_F32; }
    if (!strcmp(s, "F16"))     { *elem_sz = 2; return ST_F16; }
    if (!strcmp(s, "BF16"))    { *elem_sz = 2; return ST_BF16; }
    if (!strcmp(s, "F8_E4M3")) { *elem_sz = 1; return ST_F8_E4M3; }
    if (!strcmp(s, "I64"))     { *elem_sz = 8; return ST_I64; }
    if (!strcmp(s, "I32"))     { *elem_sz = 4; return ST_I32; }
    if (!strcmp(s, "U8"))      { *elem_sz = 1; return ST_U8; }
    return -1;
}

static void decode_row_to_f32(const uint8_t *src, int dtype, int cols, float *dst, int norm_shift) {
    switch (dtype) {
    case ST_F32:
        memcpy(dst, src, (size_t)cols * 4);
        break;
    case ST_BF16: {
        const uint16_t *p = (const uint16_t *)src;
        for (int i = 0; i < cols; i++) dst[i] = conv_bf16_to_f32(p[i]);
        break;
    }
    case ST_F16: {
        const uint16_t *p = (const uint16_t *)src;
        for (int i = 0; i < cols; i++) dst[i] = conv_f16_to_f32(p[i]);
        break;
    }
    case ST_F8_E4M3:
        for (int i = 0; i < cols; i++) dst[i] = conv_fp8_e4m3_to_f32(src[i]);
        break;
    case ST_I32: {
        const int32_t *p = (const int32_t *)src;
        for (int i = 0; i < cols; i++) dst[i] = (float)p[i];
        break;
    }
    case ST_I64: {
        const int64_t *p = (const int64_t *)src;
        for (int i = 0; i < cols; i++) dst[i] = (float)p[i];
        break;
    }
    default:
        memset(dst, 0, (size_t)cols * 4);
        break;
    }
    if (norm_shift) {
        for (int i = 0; i < cols; i++) dst[i] -= 1.0f;
    }
}

#define ST_MAX_DIMS 6

typedef struct {
    char *raw_name;
    char *norm_name;
    int dtype;
    size_t elem_size;
    int ndim;
    int raw_ndim;
    uint64_t shape[ST_MAX_DIMS];
    const uint8_t *data;
    uint64_t nbytes;
    int consumed;
} StTensor;

typedef struct {
    MappedFile *shards;
    int n_shards;
    StTensor *tensors;
    int n_tensors, cap_tensors;
} StIndex;

static void st_index_free(StIndex *idx) {
    if (!idx) return;
    for (int i = 0; i < idx->n_tensors; i++) {
        free(idx->tensors[i].raw_name);
        free(idx->tensors[i].norm_name);
    }
    free(idx->tensors);
    for (int i = 0; i < idx->n_shards; i++) unmap_file(&idx->shards[i]);
    free(idx->shards);
    memset(idx, 0, sizeof *idx);
}

static const char *normalize_name(const char *raw) {
    if (starts_with(raw, "model.visual.")) return raw + 6;
    if (starts_with(raw, "model.mtp.")) return raw + 6;
    if (starts_with(raw, "model.language_model.")) return raw + 21;
    if (starts_with(raw, "language_model.model.")) return raw + 21;
    if (starts_with(raw, "language_model.")) return raw + 15;
    if (starts_with(raw, "model.")) return raw + 6;
    if (starts_with(raw, "inner.")) return raw + 6;
    return raw;
}

static int st_add_shard(StIndex *idx, const char *path, char *err, size_t err_cap) {
    MappedFile *ns = (MappedFile *)realloc(idx->shards, (size_t)(idx->n_shards + 1) * sizeof(MappedFile));
    if (!ns) { set_err(err, err_cap, "Out of memory mapping shard '%s'.", path); return -1; }
    idx->shards = ns;
    MappedFile *mf = &idx->shards[idx->n_shards];
    memset(mf, 0, sizeof *mf);
    if (map_file(path, mf) != 0) {
        set_err(err, err_cap, "Failed to open/map safetensors file '%s'.", path);
        return -1;
    }
    idx->n_shards++;

    if (mf->size < 8) {
        set_err(err, err_cap, "Safetensors file '%s' is truncated (< 8 bytes).", path);
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, mf->base, 8);
    if (hdr_len == 0 || hdr_len > mf->size - 8 || hdr_len > CONV_MAX_HDR_JSON) {
        set_err(err, err_cap, "Invalid safetensors header length (%" PRIu64 " bytes) in '%s'.", hdr_len, path);
        return -1;
    }
    cJSON *root = cJSON_ParseWithLength((const char *)(mf->base + 8), (size_t)hdr_len);
    if (!root || !cJSON_IsObject(root)) {
        cJSON_Delete(root);
        set_err(err, err_cap, "Malformed JSON header in safetensors file '%s'.", path);
        return -1;
    }
    uint64_t data_base = 8 + hdr_len;
    for (cJSON *it = root->child; it; it = it->next) {
        if (!it->string || !strcmp(it->string, "__metadata__")) continue;
        if (!cJSON_IsObject(it)) continue;
        const cJSON *jdt = cJSON_GetObjectItemCaseSensitive(it, "dtype");
        const cJSON *jsh = cJSON_GetObjectItemCaseSensitive(it, "shape");
        const cJSON *jof = cJSON_GetObjectItemCaseSensitive(it, "data_offsets");
        if (!cJSON_IsString(jdt) || !cJSON_IsArray(jsh) || !cJSON_IsArray(jof) || cJSON_GetArraySize(jof) != 2) {
            set_err(err, err_cap, "Tensor '%s' in '%s' has missing or invalid metadata.", it->string, path);
            cJSON_Delete(root);
            return -1;
        }
        size_t esz = 0;
        int dt = st_parse_dtype(jdt->valuestring, &esz);
        if (dt < 0) {
            set_err(err, err_cap, "Unsupported safetensors dtype '%s' for tensor '%s' in '%s'.",
                    jdt->valuestring, it->string, path);
            cJSON_Delete(root);
            return -1;
        }
        int nd = cJSON_GetArraySize(jsh);
        int raw_nd = nd;
        if (nd < 0 || nd > ST_MAX_DIMS) {
            set_err(err, err_cap, "Unsupported tensor rank %d for '%s' in '%s'.", nd, it->string, path);
            cJSON_Delete(root);
            return -1;
        }
        uint64_t shape[ST_MAX_DIMS] = { 0 };
        uint64_t numel = 1;
        if (nd == 0) {
            nd = 1;
            shape[0] = 1;
        } else {
            for (int d = 0; d < nd; d++) {
                const cJSON *sd = cJSON_GetArrayItem(jsh, d);
                if (!cJSON_IsNumber(sd) || sd->valuedouble < 0) {
                    set_err(err, err_cap, "Invalid shape dimension for '%s' in '%s'.", it->string, path);
                    cJSON_Delete(root);
                    return -1;
                }
                shape[d] = (uint64_t)sd->valuedouble;
                if (shape[d] > 0 && numel > UINT64_MAX / shape[d]) {
                    set_err(err, err_cap, "Shape overflow for '%s' in '%s'.", it->string, path);
                    cJSON_Delete(root);
                    return -1;
                }
                numel *= shape[d];
            }
        }
        const cJSON *jb = cJSON_GetArrayItem(jof, 0);
        const cJSON *je = cJSON_GetArrayItem(jof, 1);
        if (!cJSON_IsNumber(jb) || !cJSON_IsNumber(je) || jb->valuedouble < 0 || je->valuedouble < jb->valuedouble) {
            set_err(err, err_cap, "Invalid data_offsets for '%s' in '%s'.", it->string, path);
            cJSON_Delete(root);
            return -1;
        }
        uint64_t begin = (uint64_t)jb->valuedouble;
        uint64_t end = (uint64_t)je->valuedouble;
        if (end > mf->size - data_base || (end - begin) != numel * (uint64_t)esz) {
            set_err(err, err_cap, "Data offsets out of bounds or size mismatch for '%s' in '%s'.", it->string, path);
            cJSON_Delete(root);
            return -1;
        }
        if (idx->n_tensors == idx->cap_tensors) {
            int nc = idx->cap_tensors ? idx->cap_tensors * 2 : 256;
            StTensor *nt = (StTensor *)realloc(idx->tensors, (size_t)nc * sizeof(StTensor));
            if (!nt) { cJSON_Delete(root); set_err(err, err_cap, "Out of memory indexing tensors."); return -1; }
            idx->tensors = nt;
            idx->cap_tensors = nc;
        }
        StTensor *t = &idx->tensors[idx->n_tensors++];
        memset(t, 0, sizeof *t);
        t->raw_name = xstrdup(it->string);
        t->norm_name = xstrdup(normalize_name(it->string));
        if (!t->raw_name || !t->norm_name) {
            cJSON_Delete(root);
            set_err(err, err_cap, "Out of memory copying tensor name.");
            return -1;
        }
        t->dtype = dt;
        t->elem_size = esz;
        t->ndim = nd;
        t->raw_ndim = raw_nd;
        memcpy(t->shape, shape, sizeof shape);
        t->data = mf->base + data_base + begin;
        t->nbytes = end - begin;
    }
    cJSON_Delete(root);
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int st_load_dir(StIndex *idx, const char *src_dir, char *err, size_t err_cap) {
    memset(idx, 0, sizeof *idx);
    char idx_path[1200];
    if (join_path(idx_path, sizeof idx_path, src_dir, "model.safetensors.index.json") != 0) {
        set_err(err, err_cap, "Source directory path is too long.");
        return -1;
    }
    if (!file_exists_utf8(idx_path)) {
        if (join_path(idx_path, sizeof idx_path, src_dir, "consolidated.safetensors.index.json") != 0) {
            set_err(err, err_cap, "Source directory path is too long.");
            return -1;
        }
    }
    if (file_exists_utf8(idx_path)) {
        size_t len = 0;
        char *txt = read_whole_file(idx_path, CONV_MAX_CFG_JSON, &len);
        if (!txt) {
            set_err(err, err_cap, "Failed to read '%s'.", idx_path);
            return -1;
        }
        cJSON *root = cJSON_ParseWithLength(txt, len);
        free(txt);
        if (!root || !cJSON_IsObject(root)) {
            cJSON_Delete(root);
            set_err(err, err_cap, "Malformed JSON in '%s'.", idx_path);
            return -1;
        }
        const cJSON *wm = cJSON_GetObjectItemCaseSensitive(root, "weight_map");
        if (!cJSON_IsObject(wm)) {
            cJSON_Delete(root);
            set_err(err, err_cap, "'%s' has no 'weight_map' object.", idx_path);
            return -1;
        }
        char **files = NULL;
        int n_files = 0, cap_files = 0;
        for (cJSON *it = wm->child; it; it = it->next) {
            if (!cJSON_IsString(it) || !it->valuestring[0]) continue;
            int dup = 0;
            for (int i = 0; i < n_files; i++) {
                if (!strcmp(files[i], it->valuestring)) { dup = 1; break; }
            }
            if (dup) continue;
            if (n_files == cap_files) {
                int nc = cap_files ? cap_files * 2 : 16;
                char **nf = (char **)realloc(files, (size_t)nc * sizeof(char *));
                if (!nf) {
                    for (int i = 0; i < n_files; i++) free(files[i]);
                    free(files);
                    cJSON_Delete(root);
                    set_err(err, err_cap, "Out of memory collecting shard list.");
                    return -1;
                }
                files = nf;
                cap_files = nc;
            }
            files[n_files++] = xstrdup(it->valuestring);
        }
        cJSON_Delete(root);
        if (n_files == 0) {
            free(files);
            set_err(err, err_cap, "'%s' weight_map lists no safetensors shards.", idx_path);
            return -1;
        }
        qsort(files, (size_t)n_files, sizeof(char *), cmp_str_ptr);
        for (int i = 0; i < n_files; i++) {
            char spath[1200];
            if (join_path(spath, sizeof spath, src_dir, files[i]) != 0 ||
                st_add_shard(idx, spath, err, err_cap) != 0) {
                for (int j = 0; j < n_files; j++) free(files[j]);
                free(files);
                st_index_free(idx);
                return -1;
            }
        }
        for (int i = 0; i < n_files; i++) free(files[i]);
        free(files);
        return 0;
    }

    char single_path[1200];
    if (join_path(single_path, sizeof single_path, src_dir, "model.safetensors") == 0 && file_exists_utf8(single_path)) {
        if (st_add_shard(idx, single_path, err, err_cap) != 0) { st_index_free(idx); return -1; }
        return 0;
    }
    if (join_path(single_path, sizeof single_path, src_dir, "consolidated.safetensors") == 0 && file_exists_utf8(single_path)) {
        if (st_add_shard(idx, single_path, err, err_cap) != 0) { st_index_free(idx); return -1; }
        return 0;
    }
    /* Enumerate consolidated-*.safetensors / *.safetensors shards in sorted order */
    char **sfiles = NULL;
    int nsfiles = 0, csfiles = 0;
#ifdef _WIN32
    char pat[1280];
    if (join_path(pat, sizeof pat, src_dir, "*.safetensors") == 0) {
        int wl = MultiByteToWideChar(CP_UTF8, 0, pat, -1, NULL, 0);
        wchar_t *wpat = wl > 0 ? (wchar_t *)malloc((size_t)wl * sizeof(wchar_t)) : NULL;
        if (wpat && MultiByteToWideChar(CP_UTF8, 0, pat, -1, wpat, wl) > 0) {
            WIN32_FIND_DATAW fd;
            HANDLE h = FindFirstFileW(wpat, &fd);
            if (h != INVALID_HANDLE_VALUE) {
                do {
                    if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                    int ul = WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, NULL, 0, NULL, NULL);
                    char *nm = ul > 0 ? (char *)malloc((size_t)ul) : NULL;
                    if (!nm) continue;
                    WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, ul, NULL, NULL);
                    if (nsfiles == csfiles) {
                        int nc = csfiles ? csfiles * 2 : 16;
                        char **nf = (char **)realloc(sfiles, (size_t)nc * sizeof(char *));
                        if (!nf) { free(nm); break; }
                        sfiles = nf; csfiles = nc;
                    }
                    sfiles[nsfiles++] = nm;
                } while (FindNextFileW(h, &fd));
                FindClose(h);
            }
        }
        free(wpat);
    }
#else
    DIR *dp = opendir(src_dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (!ends_with(de->d_name, ".safetensors")) continue;
            if (nsfiles == csfiles) {
                int nc = csfiles ? csfiles * 2 : 16;
                char **nf = (char **)realloc(sfiles, (size_t)nc * sizeof(char *));
                if (!nf) break;
                sfiles = nf; csfiles = nc;
            }
            sfiles[nsfiles++] = xstrdup(de->d_name);
        }
        closedir(dp);
    }
#endif
    if (nsfiles > 0) {
        qsort(sfiles, (size_t)nsfiles, sizeof(char *), cmp_str_ptr);
        for (int i = 0; i < nsfiles; i++) {
            char spath[1200];
            if (join_path(spath, sizeof spath, src_dir, sfiles[i]) != 0 ||
                st_add_shard(idx, spath, err, err_cap) != 0) {
                for (int j = 0; j < nsfiles; j++) free(sfiles[j]);
                free(sfiles);
                st_index_free(idx);
                return -1;
            }
        }
        for (int i = 0; i < nsfiles; i++) free(sfiles[i]);
        free(sfiles);
        return 0;
    }
    set_err(err, err_cap,
            "No .safetensors shards found in '%s'. "
            "Point --convert at a HuggingFace or Mistral model folder containing .safetensors files.",
            src_dir);
    return -1;
}

/* ============================================================================
 * Model configuration, families, Engram row count, and RoPE tables
 * ============================================================================ */

static int j_int(const cJSON *obj, const char *key, int def) {
    if (!obj) return def;
    const cJSON *it = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!it || cJSON_IsNull(it)) return def;
    if (cJSON_IsBool(it)) return cJSON_IsTrue(it) ? 1 : 0;
    if (cJSON_IsNumber(it)) return (int)llround(it->valuedouble);
    return def;
}

static double j_dbl(const cJSON *obj, const char *key, double def) {
    if (!obj) return def;
    const cJSON *it = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!it || cJSON_IsNull(it)) return def;
    if (cJSON_IsNumber(it)) return it->valuedouble;
    return def;
}

static int j_bool(const cJSON *obj, const char *key, int def) {
    if (!obj) return def;
    const cJSON *it = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!it || cJSON_IsNull(it)) return def;
    if (cJSON_IsBool(it)) return cJSON_IsTrue(it) ? 1 : 0;
    if (cJSON_IsNumber(it)) return it->valuedouble != 0.0 ? 1 : 0;
    return def;
}

static const char *j_str(const cJSON *obj, const char *key, const char *def) {
    if (!obj) return def;
    const cJSON *it = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (cJSON_IsString(it) && it->valuestring) return it->valuestring;
    return def;
}

static int j_first_int(const cJSON *obj, const char *key, int def) {
    if (!obj) return def;
    const cJSON *it = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!it || cJSON_IsNull(it)) return def;
    if (cJSON_IsNumber(it)) return (int)llround(it->valuedouble);
    if (cJSON_IsArray(it) && cJSON_GetArraySize(it) > 0) {
        const cJSON *f = cJSON_GetArrayItem(it, 0);
        if (cJSON_IsNumber(f)) return (int)llround(f->valuedouble);
    }
    return def;
}

static int is_prime_u64(uint64_t v) {
    if (v < 2) return 0;
    if ((v & 1) == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return 0;
    }
    return 1;
}

static uint64_t compute_engram_rows(const cJSON *t) {
    int ngram = j_int(t, "ngram_size", 3);
    int hpn = j_int(t, "heads_per_ngram", 8);
    int heads = (ngram - 1) * hpn;
    uint64_t base = (uint64_t)j_int(t, "ngram_vocab_size_base", 0);
    if (base < 2 || heads <= 0) return 0;
    uint64_t total = 0, p = base - 1;
    for (int i = 0; i < heads; i++) {
        p++;
        while (!is_prime_u64(p)) p++;
        total += p;
    }
    uint64_t div = (uint64_t)j_int(t, "make_ngram_vocab_size_divisible_by", 128);
    if (div == 0) div = 128;
    return align_up(total, div);
}

typedef struct {
    int32_t cfg[VKLLM_CFG_N];
    uint8_t layer_types[256];
    float rms_eps;
    float rope_theta;
    int is_llama;
    int is_gemma;
    int is_si;
    int is_bitnet;
    int is_mla;
    int is_mla_neox;
    float mla_params[16];
    int is_muse;
    float muse_params[4];
    float muse_layer_rope[256];
    int is_minicpm;
    int is_qwen_dense;
    int tied_embeddings;
    int ple_layer;
    uint64_t engram_rows;
    int engram_dim;
    int engram_q;
    size_t engram_rb;
    /* Optional RoPE tables */
    float *rope_inv_freq;    /* rot_dim/2 + 1 floats (last = attn_mul) */
    int rope_inv_len;
    float *rope_inv_freq_g;  /* Gemma 4 global head_dim/2 floats */
    int rope_inv_g_len;
    char rope_extra_name[32];
    float *rope_extra_vals;
    int rope_extra_len;
    /* Optional chat.default_system */
    char *default_system;
    /* P2.2: optional per-layer Hadamard rotation mask */
    uint32_t had_masks[256];
    int had_block;
} ModelCfg;

static void model_cfg_free(ModelCfg *mc) {
    free(mc->rope_inv_freq);
    free(mc->rope_inv_freq_g);
    free(mc->rope_extra_vals);
    free(mc->default_system);
    memset(mc, 0, sizeof *mc);
}

static int str_in_list(const char *s, const char *const *list) {
    if (!s) return 0;
    for (int i = 0; list[i]; i++) {
        if (!strcmp(s, list[i])) return 1;
    }
    return 0;
}

static double yarn_mscale(double s, double m) {
    return s <= 1.0 ? 1.0 : (0.1 * m * log(s) + 1.0);
}

static int build_rope_tables(ModelCfg *mc, const cJSON *t, char *err, size_t err_cap) {
    if (mc->is_gemma) {
        const cJSON *rp = cJSON_GetObjectItemCaseSensitive(t, "rope_parameters");
        if (!cJSON_IsObject(rp)) {
            set_err(err, err_cap, "Gemma 4 config.json is missing 'rope_parameters'.");
            return -1;
        }
        int hd = mc->cfg[C_HEAD_DIM];
        int ghd = j_int(t, "global_head_dim", 0);
        if (ghd <= 0) {
            ghd = hd;
            const cJSON *plc = cJSON_GetObjectItemCaseSensitive(t, "per_layer_config");
            if (cJSON_IsObject(plc)) {
                for (cJSON *it = plc->child; it; it = it->next) {
                    int v = j_int(it, "head_dim", hd);
                    if (v > ghd) ghd = v;
                }
            }
        }
        const cJSON *sa = cJSON_GetObjectItemCaseSensitive(rp, "sliding_attention");
        const cJSON *fa = cJSON_GetObjectItemCaseSensitive(rp, "full_attention");
        if (!cJSON_IsObject(sa) || !cJSON_IsObject(fa)) {
            set_err(err, err_cap, "Gemma 4 rope_parameters must include sliding_attention and full_attention.");
            return -1;
        }
        const char *styp = j_str(sa, "rope_type", "default");
        const char *ftyp = j_str(fa, "rope_type", "default");
        if (strcmp(styp, "default") != 0 || (strcmp(ftyp, "proportional") != 0 && strcmp(ftyp, "default") != 0)) {
            set_err(err, err_cap, "Unsupported Gemma 4 rope_type (sliding='%s', full='%s').", styp, ftyp);
            return -1;
        }
        double s_theta = j_dbl(sa, "rope_theta", 10000.0);
        mc->rope_inv_len = hd / 2 + 1;
        mc->rope_inv_freq = (float *)calloc((size_t)mc->rope_inv_len, sizeof(float));
        if (!mc->rope_inv_freq) return -1;
        for (int i = 0; i < hd / 2; i++)
            mc->rope_inv_freq[i] = (float)(1.0 / pow(s_theta, (double)(2 * i) / (double)hd));
        mc->rope_inv_freq[hd / 2] = 1.0f;

        double f_theta = j_dbl(fa, "rope_theta", 1000000.0);
        double prop = j_dbl(fa, "partial_rotary_factor", 1.0);
        double factor = j_dbl(fa, "factor", 1.0);
        mc->rope_inv_g_len = ghd / 2;
        mc->rope_inv_freq_g = (float *)calloc((size_t)mc->rope_inv_g_len, sizeof(float));
        if (!mc->rope_inv_freq_g) return -1;
        if (!strcmp(ftyp, "default")) {
            for (int i = 0; i < ghd / 2; i++)
                mc->rope_inv_freq_g[i] = (float)(1.0 / pow(f_theta, (double)(2 * i) / (double)ghd));
        } else {
            int ang = (int)(prop * (double)ghd / 2.0);
            if (ang > ghd / 2) ang = ghd / 2;
            for (int i = 0; i < ang; i++)
                mc->rope_inv_freq_g[i] = (float)((1.0 / pow(f_theta, (double)(2 * i) / (double)ghd)) / factor);
        }
        return 0;
    }

    if (mc->is_si) {
        int rot = mc->cfg[C_ROT_DIM];
        int half = rot / 2;
        if (half <= 0) {
            set_err(err, err_cap, "Invalid rotary dimension %d.", rot);
            return -1;
        }
        double s_theta = (double)mc->rope_theta;
        double f_theta = j_dbl(t, "rope_theta", 100000.0);
        mc->rope_inv_len = half + 1;
        mc->rope_inv_freq = (float *)calloc((size_t)mc->rope_inv_len, sizeof(float));
        if (!mc->rope_inv_freq) return -1;
        for (int i = 0; i < half; i++)
            mc->rope_inv_freq[i] = (float)(1.0 / pow(s_theta, (double)(2 * i) / (double)rot));
        mc->rope_inv_freq[half] = 1.0f;

        mc->rope_inv_g_len = half;
        mc->rope_inv_freq_g = (float *)calloc((size_t)mc->rope_inv_g_len, sizeof(float));
        if (!mc->rope_inv_freq_g) return -1;
        for (int i = 0; i < half; i++)
            mc->rope_inv_freq_g[i] = (float)(1.0 / pow(f_theta, (double)(2 * i) / (double)rot));
        return 0;
    }

    if (!mc->is_llama) return 0;

    const cJSON *rs = cJSON_GetObjectItemCaseSensitive(t, "rope_parameters");
    if (!cJSON_IsObject(rs)) rs = cJSON_GetObjectItemCaseSensitive(t, "rope_scaling");
    if (!cJSON_IsObject(rs)) return 0;

    const char *typ = j_str(rs, "rope_type", NULL);
    if (!typ) typ = j_str(rs, "type", "default");
    if (!typ || !strcmp(typ, "default")) return 0;

    int rot = mc->cfg[C_ROT_DIM];
    double theta = (double)mc->rope_theta;
    double maxpos = j_dbl(t, "max_position_embeddings", 2048.0);

    if (!strcmp(typ, "dynamic")) {
        double factor = j_dbl(rs, "factor", 1.0);
        snprintf(mc->rope_extra_name, sizeof mc->rope_extra_name, "rope.dyn");
        mc->rope_extra_len = 2;
        mc->rope_extra_vals = (float *)malloc(2 * sizeof(float));
        if (!mc->rope_extra_vals) return -1;
        mc->rope_extra_vals[0] = (float)factor;
        mc->rope_extra_vals[1] = (float)maxpos;
        return 0;
    }
    if (!strcmp(typ, "longrope")) {
        double orig = j_dbl(rs, "original_max_position_embeddings", 0.0);
        if (orig <= 0.0) orig = j_dbl(t, "original_max_position_embeddings", 0.0);
        double factor = orig > 0.0 ? (maxpos / orig) : j_dbl(rs, "factor", 1.0);
        if (orig <= 0.0) orig = maxpos;
        const cJSON *jaf = cJSON_GetObjectItemCaseSensitive(rs, "attention_factor");
        double af = cJSON_IsNumber(jaf) ? jaf->valuedouble
                  : (factor <= 1.0 ? 1.0 : sqrt(1.0 + log(factor) / log(orig)));
        const cJSON *sf = cJSON_GetObjectItemCaseSensitive(rs, "short_factor");
        const cJSON *lf = cJSON_GetObjectItemCaseSensitive(rs, "long_factor");
        if (!cJSON_IsArray(sf) || !cJSON_IsArray(lf) ||
            cJSON_GetArraySize(sf) != rot / 2 || cJSON_GetArraySize(lf) != rot / 2) {
            set_err(err, err_cap, "longrope short_factor / long_factor must each have %d values.", rot / 2);
            return -1;
        }
        snprintf(mc->rope_extra_name, sizeof mc->rope_extra_name, "rope.long");
        mc->rope_extra_len = 2 + rot;
        mc->rope_extra_vals = (float *)malloc((size_t)mc->rope_extra_len * sizeof(float));
        if (!mc->rope_extra_vals) return -1;
        mc->rope_extra_vals[0] = (float)orig;
        mc->rope_extra_vals[1] = (float)(af * af);
        for (int i = 0; i < rot / 2; i++) {
            const cJSON *si = cJSON_GetArrayItem(sf, i);
            const cJSON *li = cJSON_GetArrayItem(lf, i);
            mc->rope_extra_vals[2 + i] = cJSON_IsNumber(si) ? (float)si->valuedouble : 1.0f;
            mc->rope_extra_vals[2 + rot / 2 + i] = cJSON_IsNumber(li) ? (float)li->valuedouble : 1.0f;
        }
        return 0;
    }

    int half = rot / 2;
    mc->rope_inv_len = half + 1;
    mc->rope_inv_freq = (float *)malloc((size_t)mc->rope_inv_len * sizeof(float));
    if (!mc->rope_inv_freq) return -1;
    double mul = 1.0;

    if (!strcmp(typ, "linear")) {
        double factor = j_dbl(rs, "factor", 1.0);
        for (int i = 0; i < half; i++) {
            double inv = 1.0 / pow(theta, (double)(2 * i) / (double)rot);
            mc->rope_inv_freq[i] = (float)(inv / factor);
        }
    } else if (!strcmp(typ, "llama3")) {
        double factor = j_dbl(rs, "factor", 8.0);
        double lo = j_dbl(rs, "low_freq_factor", 1.0);
        double hi = j_dbl(rs, "high_freq_factor", 4.0);
        double old = j_dbl(rs, "original_max_position_embeddings", 8192.0);
        for (int i = 0; i < half; i++) {
            double inv = 1.0 / pow(theta, (double)(2 * i) / (double)rot);
            double wavelen = 2.0 * CONV_PI / inv;
            double out;
            if (wavelen < old / hi) {
                out = inv;
            } else if (wavelen > old / lo) {
                out = inv / factor;
            } else {
                double smooth = (old / wavelen - lo) / (hi - lo);
                out = (1.0 - smooth) * (inv / factor) + smooth * inv;
            }
            mc->rope_inv_freq[i] = (float)out;
        }
    } else if (!strcmp(typ, "yarn")) {
        double factor = j_dbl(rs, "factor", 1.0);
        double old = j_dbl(rs, "original_max_position_embeddings", 0.0);
        if (old <= 0.0) old = maxpos;
        const cJSON *jaf = cJSON_GetObjectItemCaseSensitive(rs, "attention_factor");
        double af;
        if (cJSON_IsNumber(jaf)) {
            af = jaf->valuedouble;
        } else {
            double ms = j_dbl(rs, "mscale", 0.0);
            double msa = j_dbl(rs, "mscale_all_dim", 0.0);
            af = (ms != 0.0 && msa != 0.0) ? (yarn_mscale(factor, ms) / yarn_mscale(factor, msa))
                                           : yarn_mscale(factor, 1.0);
        }
        double bf = j_dbl(rs, "beta_fast", 32.0);
        double bs = j_dbl(rs, "beta_slow", 1.0);
        double low = ((double)rot * log(old / (bf * 2.0 * CONV_PI))) / (2.0 * log(theta));
        double high = ((double)rot * log(old / (bs * 2.0 * CONV_PI))) / (2.0 * log(theta));
        if (j_bool(rs, "truncate", 1)) {
            low = floor(low);
            high = ceil(high);
        }
        if (low < 0.0) low = 0.0;
        if (high > (double)(rot - 1)) high = (double)(rot - 1);
        if (low == high) high += 0.001;
        for (int i = 0; i < half; i++) {
            double pos_f = pow(theta, (double)(2 * i) / (double)rot);
            double ramp = ((double)i - low) / (high - low);
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            double ext = 1.0 - ramp;
            double inv = (1.0 / (factor * pos_f)) * (1.0 - ext) + (1.0 / pos_f) * ext;
            mc->rope_inv_freq[i] = (float)inv;
        }
        mul = af * af;
    } else {
        set_err(err, err_cap,
                "Unsupported rope_scaling type '%s' (supported: default, linear, llama3, yarn, dynamic, longrope).",
                typ);
        return -1;
    }
    mc->rope_inv_freq[half] = (float)mul;
    return 0;
}

static int build_model_cfg(ModelCfg *mc, const cJSON *cfg, char *err, size_t err_cap) {
    memset(mc, 0, sizeof *mc);
    const cJSON *t = cJSON_GetObjectItemCaseSensitive(cfg, "text_config");
    if (!cJSON_IsObject(t)) t = cfg;

    const cJSON *qcfg = cJSON_GetObjectItemCaseSensitive(cfg, "quantization_config");
    if (!cJSON_IsObject(qcfg)) qcfg = cJSON_GetObjectItemCaseSensitive(t, "quantization_config");
    if (cJSON_IsObject(qcfg)) {
        const char *qm = j_str(qcfg, "quant_method", "pre-quantized");
        if (strcmp(qm, "qtip_trellis") != 0 && strcmp(qm, "exl3") != 0) {
            set_err(err, err_cap,
                    "Pre-quantized '%s' safetensors checkpoints are not supported; pick the standard BF16/FP16 HuggingFace repo or a -GGUF / -VKLM repo.",
                    qm);
            return -1;
        }
    }

    const char *mt_root = j_str(cfg, "model_type", "");
    const char *mt_text = j_str(t, "model_type", mt_root);
    char mt_both[256];
    snprintf(mt_both, sizeof mt_both, "%s%s", mt_root, mt_text);

    static const char *const GEMMA4_TYPES[] = { "gemma4_text", "gemma4_unified_text", "gemma4", "gemma4_unified", NULL };
    static const char *const LLAMA_TYPES[]  = { "llama", "mistral", "smollm", "smollm2", "smollm3", "qwen2_moe", "qwen3_moe", "mixtral", NULL };
    static const char *const QWEN_DENSE_TYPES[] = { "qwen2", "qwen3", NULL };

    int has_lin = cJSON_GetObjectItemCaseSensitive(t, "linear_num_key_heads") != NULL;
    int experts = j_int(t, "num_experts", 0);
    if (!experts) experts = j_int(t, "n_routed_experts", 0);
    if (!experts) experts = j_int(t, "num_local_experts", 0);

    mc->is_gemma = str_in_list(mt_text, GEMMA4_TYPES) || str_in_list(mt_root, GEMMA4_TYPES);
    if (mc->is_gemma && j_bool(t, "enable_moe_block", 0) && experts <= 0)
        experts = j_int(t, "num_experts", 0);
    mc->is_si = !strcmp(mt_text, "reasoning_lm") || !strcmp(mt_root, "reasoning_lm");
    mc->is_muse = !strcmp(mt_text, "muse_glimmer_text") || !strcmp(mt_text, "muse_glimmer") ||
                  !strcmp(mt_root, "muse_glimmer");
    mc->is_bitnet = !strcmp(mt_text, "bitnet") || !strcmp(mt_root, "bitnet");
    mc->is_mla = !strcmp(mt_text, "deepseek_v2") || !strcmp(mt_text, "deepseek_v3") || !strcmp(mt_text, "deepseek_v32") ||
                 !strcmp(mt_text, "deepseek_r1") || !strcmp(mt_text, "llamamla") ||
                 !strcmp(mt_root, "deepseek_v2") || !strcmp(mt_root, "deepseek_v3") || !strcmp(mt_root, "deepseek_v32") ||
                 !strcmp(mt_root, "deepseek_r1") || !strcmp(mt_root, "llamamla") ||
                 (j_int(t, "kv_lora_rank", 0) > 0 && j_int(t, "qk_nope_head_dim", 0) > 0);
    mc->is_mla_neox = !strcmp(mt_text, "llamamla") || !strcmp(mt_root, "llamamla");
    if (mc->is_si && j_int(t, "attn_res_blocks", 0) > 0) {
        set_err(err, err_cap, "reasoning_lm checkpoints with attn_res_blocks > 0 are not supported.");
        return -1;
    }
    mc->is_qwen_dense = !has_lin && experts == 0 && str_in_list(mt_text, QWEN_DENSE_TYPES);
    mc->is_minicpm = strstr(mt_both, "minicpm5") != NULL;
    mc->is_llama = mc->is_gemma || mc->is_si || mc->is_muse || mc->is_bitnet || mc->is_mla || mc->is_qwen_dense || (!has_lin && str_in_list(mt_text, LLAMA_TYPES));

    if (!has_lin && !mc->is_gemma && !mc->is_llama && !mc->is_minicpm) {
        const char *why = NULL;
        if (strstr(mt_both, "qwen3_next") || strstr(mt_both, "qwen3next"))
            why = "qwen3_next is not the Qwen3.5 gated-delta path";
        else if (strstr(mt_both, "gemma3") || strstr(mt_both, "gemma2"))
            why = "Gemma 2/3 per-layer sliding windows are not the supported Gemma 4 path";
        else if (strstr(mt_both, "phi3") || !strcmp(mt_text, "phi"))
            why = "Phi-3 fused qkv/gate_up is not split onto the existing projections";
        else if (strstr(mt_both, "gpt_oss") || strstr(mt_both, "gpt-oss"))
            why = "gpt_oss attention sinks are not a vkllm kernel";
        if (why) {
            set_err(err, err_cap, "Refused model_type '%s': %s.", mt_text[0] ? mt_text : "unknown", why);
            return -1;
        }
        set_err(err, err_cap,
                "Unsupported HuggingFace model_type '%s' (supported: Qwen2/2-MoE/3/3.5/3.6/4, Qwen3-MoE, Llama 3, Mistral, Mixtral, Gemma 4, MiniCPM5, SmolLM, Superintelligence-1, BitNet).",
                mt_text[0] ? mt_text : "unknown");
        return -1;
    }
    if (strstr(mt_both, "qwen2_moe")) {
        int sparse = j_int(t, "decoder_sparse_step", 1);
        const cJSON *dense_layers = cJSON_GetObjectItemCaseSensitive(t, "mlp_only_layers");
        if (sparse != 1 || (cJSON_IsArray(dense_layers) && cJSON_GetArraySize(dense_layers) > 0)) {
            set_err(err, err_cap, "Qwen2-MoE with dense layers mixed into the expert stack is not supported.");
            return -1;
        }
    }

    if (mc->is_minicpm && (j_int(t, "n_group", 1) != 1 || j_int(t, "topk_group", 1) != 1)) {
        set_err(err, err_cap, "MiniCPM5 with expert groups (n_group / topk_group != 1) is not supported.");
        return -1;
    }

    int hidden = j_int(t, "hidden_size", 0);
    int layers = j_int(t, "num_hidden_layers", 0);
    int vocab  = j_int(t, "vocab_size", 0);
    int heads  = j_int(t, "num_attention_heads", 0);
    if (hidden <= 0 || layers <= 0 || layers > MAX_LAYERS || vocab <= 0 || heads <= 0) {
        set_err(err, err_cap,
                "config.json is missing required model dimensions (hidden_size=%d, num_hidden_layers=%d, vocab_size=%d, num_attention_heads=%d).",
                hidden, layers, vocab, heads);
        return -1;
    }
    int kv_heads = j_int(t, "num_key_value_heads", 0);
    if (kv_heads <= 0) kv_heads = heads;
    int hd = j_int(t, "head_dim", 0);
    if (hd <= 0) hd = hidden / heads;

    const cJSON *rp = cJSON_GetObjectItemCaseSensitive(t, "rope_parameters");
    double prf = j_dbl(rp, "partial_rotary_factor", j_dbl(t, "partial_rotary_factor", 1.0));
    int rot_dim = (int)(hd * prf);

    const cJSON *ple_ids = cJSON_GetObjectItemCaseSensitive(t, "ple_layer_ids");
    int n_ple = cJSON_IsArray(ple_ids) ? cJSON_GetArraySize(ple_ids) : 0;
    if (n_ple > 1) {
        set_err(err, err_cap, "Only one PLE layer is supported (found %d in ple_layer_ids).", n_ple);
        return -1;
    }
    int ple_layer = n_ple == 1 ? (int)llround(cJSON_GetArrayItem(ple_ids, 0)->valuedouble) - 1 : -1;

    int eos = j_first_int(t, "eos_token_id", j_first_int(cfg, "eos_token_id", 0));
    const char *gate = j_str(t, "output_gate_type", "silu");

    int sec[3] = { 0, 0, 0 };
    const cJSON *jsec = rp ? cJSON_GetObjectItemCaseSensitive(rp, "mrope_section") : NULL;
    if (cJSON_IsArray(jsec) && cJSON_GetArraySize(jsec) >= 3) {
        for (int i = 0; i < 3; i++) sec[i] = (int)llround(cJSON_GetArrayItem(jsec, i)->valuedouble);
    }
    if (rp && cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(rp, "mrope_interleaved")) && (sec[0] || sec[1] || sec[2])) {
        set_err(err, err_cap, "Non-interleaved multimodal RoPE is not supported.");
        return -1;
    }

    int moe_inter = experts ? j_int(t, "moe_intermediate_size", 0) : 0;
    if (experts && !moe_inter) moe_inter = j_int(t, "ffn_dim", 0);
    if (experts && !moe_inter) moe_inter = j_int(t, "intermediate_size", 0);
    int shared_inter = 0;
    if (experts) {
        if (mc->is_gemma) {
            shared_inter = j_int(t, "intermediate_size", 0);
        } else {
            shared_inter = j_int(t, "shared_expert_intermediate_size", 0);
            if (!shared_inter) shared_inter = j_int(t, "n_shared_experts", 0) * moe_inter;
        }
    }

    int family = mc->is_llama ? FAMILY_LLAMA
               : mc->is_minicpm ? FAMILY_MINICPM5
               : (strstr(mt_both, "qwen4") != NULL ? FAMILY_QWEN4 : FAMILY_QWEN35);

    const cJSON *vc = cJSON_GetObjectItemCaseSensitive(cfg, "vision_config");
    if (!cJSON_IsObject(vc)) vc = NULL;
    const cJSON *vrp = vc ? cJSON_GetObjectItemCaseSensitive(vc, "rope_parameters") : NULL;

    int32_t *c = mc->cfg;
    c[C_HIDDEN]           = hidden;
    c[C_LAYERS]           = layers;
    c[C_VOCAB]            = vocab;
    c[C_HEADS]            = heads;
    c[C_KV_HEADS]         = kv_heads;
    c[C_HEAD_DIM]         = hd;
    c[C_ROT_DIM]          = rot_dim;
    c[C_LIN_NK]           = j_int(t, "linear_num_key_heads", 0);
    c[C_LIN_NV]           = j_int(t, "linear_num_value_heads", 0);
    c[C_LIN_DK]           = j_int(t, "linear_key_head_dim", 0);
    c[C_LIN_DV]           = j_int(t, "linear_value_head_dim", 0);
    c[C_CONV_K]           = j_int(t, "linear_conv_kernel_dim", 0);
    c[C_EXPERTS]          = experts;
    c[C_TOPK]             = experts ? j_int(t, "top_k_experts", j_int(t, "num_experts_per_tok", 0)) : 0;
    c[C_MOE_INTER]        = moe_inter;
    c[C_SHARED_INTER]     = shared_inter;
    c[C_HC]               = j_int(t, "hc_count", 1);
    c[C_HC_RANK]          = j_int(t, "hc_lowrank", 0);
    c[C_PLE_LAYER]        = ple_layer;
    c[C_PLE_DIM]          = ple_layer >= 0 ? j_int(t, "ple_embed_dim", hidden) : 0;
    c[C_NGRAM]            = j_int(t, "ngram_size", 3);
    c[C_HEADS_PER_NGRAM]  = j_int(t, "heads_per_ngram", 8);
    c[C_PLE_CONV_K]       = j_int(t, "ple_conv_kernel_size", 4);
    c[C_EOS]              = eos;
    c[C_IDX_HEADS]        = j_int(t, "indexer_n_heads", 0);
    c[C_IDX_DIM]          = j_int(t, "indexer_head_dim", 0);
    c[C_IDX_BUDGET]       = j_int(t, "indexer_budget", 0);
    c[C_IDX_RATIO]        = j_int(t, "indexer_compress_ratio", 0);
    c[C_OUT_GATE_SIGMOID] = !strcmp(gate, "sigmoid") ? 1 : 0;
    {
        int def_norm_topk = strstr(mt_both, "qwen2_moe") != NULL ? 0 : 1;
        c[C_NORM_TOPK] = j_bool(t, "norm_topk_prob", def_norm_topk);
    }
    c[C_INTER]            = (mc->is_minicpm || (mc->is_llama && !(mc->is_gemma && experts > 0)) || !experts) ? j_int(t, "intermediate_size", 0) : 0;
    c[C_MROPE_T]          = sec[0];
    c[C_MROPE_H]          = sec[1];
    c[C_MROPE_W]          = sec[2];
    c[C_MTP_LAYERS]       = 0;
    c[C_FAMILY]           = family;
    c[C_IMG_TOKEN]        = j_int(cfg, "image_token_id", 0);
    c[C_VIS_START]        = j_int(cfg, "vision_start_token_id", 0);
    c[C_VIS_END]          = j_int(cfg, "vision_end_token_id", 0);
    if (vc && !mc->is_gemma && !mc->is_muse) {
        c[C_V_DEPTH]  = j_int(vc, "depth", 0);
        c[C_V_HIDDEN] = j_int(vc, "hidden_size", 0);
        c[C_V_HEADS]  = j_int(vc, "num_heads", 0);
        c[C_V_INTER]  = j_int(vc, "intermediate_size", 0);
        c[C_V_PATCH]  = j_int(vc, "patch_size", 0);
        c[C_V_TPATCH] = j_int(vc, "temporal_patch_size", 0);
        c[C_V_MERGE]  = j_int(vc, "spatial_merge_size", 0);
        c[C_V_NPOS]   = j_int(vc, "num_position_embeddings", 0);
        c[C_V_OUT]    = j_int(vc, "out_hidden_size", 0);
        c[C_V_THETA]  = j_int(vrp, "rope_theta", j_int(vc, "rope_theta", 10000));
    }
    c[C_THINK_DEFAULT] = 0;
    const char *sfunc = j_str(t, "scoring_func", mc->is_minicpm ? "sigmoid" : "softmax");
    c[C_ROUTER]        = (mc->is_minicpm || (mc->is_mla && !strcmp(sfunc, "sigmoid"))) ? 1 : 0;
    c[C_ROUTE_SCALE]   = (mc->is_minicpm || mc->is_mla) ? (int)llround(j_dbl(t, "routed_scaling_factor", 1.0) * 10000.0) : 0;
    if (mc->is_mla) {
        int q_rank = j_int(t, "q_lora_rank", 0);
        int kv_rank = j_int(t, "kv_lora_rank", 512);
        int d_nope = j_int(t, "qk_nope_head_dim", 128);
        int d_rope = j_int(t, "qk_rope_head_dim", 64);
        int v_dim = j_int(t, "v_head_dim", 128);
        int n_group = j_int(t, "n_group", 1);
        int topk_group = j_int(t, "topk_group", 1);
        c[C_KV_HEADS] = 1;
        c[C_HEAD_DIM] = kv_rank + d_rope;
        c[C_ROT_DIM]  = d_rope;
        c[C_G_FLAGS] |= 32;
        double mscale = 1.0;
        const cJSON *mrs = cJSON_GetObjectItemCaseSensitive(t, "rope_scaling");
        if (cJSON_IsObject(mrs)) {
            double fac = j_dbl(mrs, "factor", 1.0);
            double mad = j_dbl(mrs, "mscale_all_dim", 0.0);
            if (fac > 1.0 && mad > 0.0) mscale = 0.1 * mad * log(fac) + 1.0;
        }
        double qpas = j_dbl(t, "query_pre_attn_scalar", 0.0);
        float ascale = qpas > 0.0 ? (float)(1.0 / sqrt(qpas))
                                  : (float)((mscale * mscale) / sqrt((double)(d_nope + d_rope)));
        memset(mc->mla_params, 0, sizeof mc->mla_params);
        mc->mla_params[0] = (float)q_rank;
        mc->mla_params[1] = (float)kv_rank;
        mc->mla_params[2] = (float)d_nope;
        mc->mla_params[3] = (float)d_rope;
        mc->mla_params[4] = (float)v_dim;
        mc->mla_params[5] = ascale;
        mc->mla_params[6] = (float)n_group;
        mc->mla_params[7] = (float)topk_group;
    }

    /* layer_types */
    const cJSON *jlt = cJSON_GetObjectItemCaseSensitive(t, "layer_types");
    if (mc->is_gemma) {
        if (cJSON_IsArray(jlt) && cJSON_GetArraySize(jlt) == layers) {
            for (int i = 0; i < layers; i++) {
                const cJSON *li = cJSON_GetArrayItem(jlt, i);
                const char *s = cJSON_IsString(li) ? li->valuestring : NULL;
                mc->layer_types[i] = (s && !strcmp(s, "full_attention")) ? 1 : 2;
            }
        } else {
            for (int i = 0; i < layers; i++) mc->layer_types[i] = ((i + 1) % 6) ? 2 : 1;
        }
        mc->layer_types[layers - 1] = 1;
    } else if (mc->is_muse) {
        int sw = j_int(t, "sliding_window", 2048);
        c[C_WINDOW] = sw;
        const cJSON *jlrt = cJSON_GetObjectItemCaseSensitive(t, "layer_rope_theta");
        for (int i = 0; i < layers; i++) {
            int is_full = 0;
            if (cJSON_IsArray(jlt) && cJSON_GetArraySize(jlt) == layers) {
                const cJSON *li = cJSON_GetArrayItem(jlt, i);
                const char *s = cJSON_IsString(li) ? li->valuestring : NULL;
                is_full = (s && !strcmp(s, "full_attention"));
            } else {
                is_full = (((i + 1) % 4) == 0);
            }
            mc->layer_types[i] = is_full ? 1 : 2;
            if (cJSON_IsArray(jlrt) && cJSON_GetArraySize(jlrt) == layers) {
                const cJSON *ri = cJSON_GetArrayItem(jlrt, i);
                mc->muse_layer_rope[i] = (cJSON_IsNumber(ri) && ri->valuedouble > 0.0) ? 1.0f : 0.0f;
            } else {
                mc->muse_layer_rope[i] = is_full ? 0.0f : 1.0f;
            }
        }
    } else if (mc->is_si) {
        int sw = j_int(t, "sliding_window", 0);
        int ge = j_int(t, "global_attention_every", 4);
        c[C_WINDOW] = sw;
        for (int i = 0; i < layers; i++)
            mc->layer_types[i] = (sw > 0 && (ge <= 0 || ((i + 1) % ge) != 0)) ? 2 : 1;
    } else if (mc->is_llama) {
        int sw = (!strcmp(mt_text, "mistral") || !strcmp(mt_text, "mixtral")) ? j_int(t, "sliding_window", 0) : 0;
        if (sw > 0) c[C_WINDOW] = sw;
        for (int i = 0; i < layers; i++) mc->layer_types[i] = sw > 0 ? 2 : 1;
    } else {
        if (cJSON_IsArray(jlt) && cJSON_GetArraySize(jlt) == layers) {
            for (int i = 0; i < layers; i++) {
                const cJSON *li = cJSON_GetArrayItem(jlt, i);
                const char *s = cJSON_IsString(li) ? li->valuestring : NULL;
                mc->layer_types[i] = (s && (!strcmp(s, "full_attention") || !strcmp(s, "indexed_attention"))) ? 1 : 0;
            }
        } else {
            for (int i = 0; i < layers; i++) mc->layer_types[i] = 1;
        }
    }

    const cJSON *rs = cJSON_IsObject(rp) ? rp : cJSON_GetObjectItemCaseSensitive(t, "rope_scaling");
    double def_theta = mc->is_bitnet ? 500000.0 : (mc->is_llama ? 10000.0 : 1e7);
    double theta = j_dbl(rs, "rope_theta", j_dbl(t, "rope_theta", def_theta));
    if (mc->is_gemma) {
        const cJSON *sa = rp ? cJSON_GetObjectItemCaseSensitive(rp, "sliding_attention") : NULL;
        theta = j_dbl(sa, "rope_theta", 10000.0);
        c[C_G_FLAGS] = (j_bool(t, "attention_k_eq_v", 0) ? 1 : 0) | 2 | (j_bool(t, "use_double_wide_mlp", 0) ? 4 : 0);
        c[C_G_SOFTCAP] = (int)llround(j_dbl(t, "final_logit_softcapping", 0.0) * 1000.0);
        c[C_G_PLE] = j_int(t, "hidden_size_per_layer_input", 0);
        c[C_G_KVSHARE] = j_int(t, "num_kv_shared_layers", 0);
    } else if (mc->is_si) {
        theta = j_dbl(t, "rope_local_theta", theta);
        c[C_G_FLAGS] = 8;
        c[C_G_SOFTCAP] = (int)llround(j_dbl(t, "final_logit_softcapping", 0.0) * 1000.0);
    } else if (mc->is_muse) {
        c[C_G_FLAGS] = GFLAG_MUSE;
        c[C_G_SOFTCAP] = (int)llround(j_dbl(t, "final_logit_softcapping", 20.0) * 1000.0);
        mc->muse_params[0] = (float)j_dbl(t, "post_norm_eps", 1e-8);
        mc->muse_params[1] = (float)j_dbl(t, "output_multiplier", 0.19611613513818404);
        mc->muse_params[2] = 1.0f;
        mc->muse_params[3] = (float)j_dbl(t, "qk_scale_factor", 3.87);
    }
    {
        const char *hact = j_str(t, "hidden_act", mc->is_bitnet ? "relu2" : "silu");
        if (!strcmp(hact, "relu2") || !strcmp(hact, "squared_relu"))
            c[C_G_FLAGS] |= 16;
    }

    mc->rms_eps = (float)j_dbl(t, "rms_norm_eps", 1e-6);
    mc->rope_theta = (float)theta;
    mc->tied_embeddings = j_bool(cfg, "tie_word_embeddings", j_bool(t, "tie_word_embeddings", 0));

    mc->ple_layer = ple_layer;
    if (ple_layer >= 0) {
        mc->engram_rows = compute_engram_rows(t);
        int denom = (c[C_NGRAM] - 1) * c[C_HEADS_PER_NGRAM];
        mc->engram_dim = denom > 0 ? (c[C_PLE_DIM] / denom) : 0;
        mc->engram_q = WT_Q4;
        mc->engram_rb = weight_row_bytes(mc->engram_q, mc->engram_dim);
    }

    if (build_rope_tables(mc, t, err, err_cap) != 0) return -1;
    return 0;
}

/* ============================================================================
 * Tokenizer builder (5-part .vklm blob from tokenizer.json + chat template)
 * ============================================================================ */

typedef struct {
    uint8_t *data;
    size_t len, cap;
} ByteBuf;

static int bb_reserve(ByteBuf *b, size_t add) {
    if (b->len + add <= b->cap) return 0;
    size_t nc = b->cap ? b->cap * 2 : 4096;
    while (nc < b->len + add) nc *= 2;
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    if (!p) return -1;
    b->data = p;
    b->cap = nc;
    return 0;
}

static int bb_append(ByteBuf *b, const void *src, size_t n) {
    if (bb_reserve(b, n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int bb_u16(ByteBuf *b, uint16_t v) { return bb_append(b, &v, 2); }
static int bb_u32(ByteBuf *b, uint32_t v) { return bb_append(b, &v, 4); }

/* Open-addressed string -> uint32_t hash table for O(1) merge lookup */
typedef struct {
    const char **keys;
    uint32_t *lens;
    uint32_t *vals;
    uint32_t mask;
} StrIdMap;

static uint64_t fnv1a_str(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

static int smap_init(StrIdMap *m, size_t count) {
    uint32_t sz = 16;
    while ((size_t)sz < count * 2 + 16) sz <<= 1;
    m->keys = (const char **)calloc(sz, sizeof(const char *));
    m->lens = (uint32_t *)calloc(sz, sizeof(uint32_t));
    m->vals = (uint32_t *)calloc(sz, sizeof(uint32_t));
    if (!m->keys || !m->lens || !m->vals) {
        free(m->keys); free(m->lens); free(m->vals);
        m->keys = NULL; m->lens = NULL; m->vals = NULL;
        return -1;
    }
    m->mask = sz - 1;
    return 0;
}

static void smap_free(StrIdMap *m) {
    free(m->keys);
    free(m->lens);
    free(m->vals);
    m->keys = NULL;
    m->lens = NULL;
    m->vals = NULL;
}

static void smap_put_n(StrIdMap *m, const char *key, size_t len, uint32_t val) {
    uint32_t h = (uint32_t)fnv1a_str(key, len) & m->mask;
    while (m->keys[h]) {
        if (m->lens[h] == (uint32_t)len && (len == 0 || memcmp(m->keys[h], key, len) == 0)) {
            m->vals[h] = val;
            return;
        }
        h = (h + 1) & m->mask;
    }
    m->keys[h] = key;
    m->lens[h] = (uint32_t)len;
    m->vals[h] = val;
}

static void smap_put(StrIdMap *m, const char *key, uint32_t val) {
    smap_put_n(m, key, strlen(key), val);
}

static int smap_get(const StrIdMap *m, const char *key, size_t len, uint32_t *out) {
    uint32_t h = (uint32_t)fnv1a_str(key, len) & m->mask;
    while (m->keys[h]) {
        if (m->lens[h] == (uint32_t)len && (len == 0 || memcmp(m->keys[h], key, len) == 0)) {
            *out = m->vals[h];
            return 1;
        }
        h = (h + 1) & m->mask;
    }
    return 0;
}

/* GPT-2 bytes_to_unicode inverse table: unicode codepoint [0..323] -> byte [0..255] or -1 */
static void init_gpt2_u2b(int16_t u2b[324]) {
    int used[256];
    memset(used, 0, sizeof used);
    for (int i = 0; i < 324; i++) u2b[i] = -1;
    for (int b = 33; b <= 126; b++) { u2b[b] = (int16_t)b; used[b] = 1; }
    for (int b = 161; b <= 172; b++) { u2b[b] = (int16_t)b; used[b] = 1; }
    for (int b = 174; b <= 255; b++) { u2b[b] = (int16_t)b; used[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!used[b]) { u2b[256 + n] = (int16_t)b; n++; }
    }
}

static size_t decode_gpt2_token(const char *s, const int16_t u2b[324], uint8_t *dst, size_t cap) {
    const uint8_t *p = (const uint8_t *)s;
    size_t o = 0;
    while (*p && o + 4 <= cap) {
        uint32_t cp = 0;
        size_t adv = 1;
        if (p[0] < 0x80) {
            cp = p[0];
        } else if ((p[0] & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) {
            cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
            adv = 2;
        } else if ((p[0] & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
            cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
            adv = 3;
        } else if ((p[0] & 0xF8) == 0xF0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
            cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) | ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
            adv = 4;
        } else {
            dst[o++] = p[0];
            p++;
            continue;
        }
        if (cp < 324 && u2b[cp] >= 0) {
            dst[o++] = (uint8_t)u2b[cp];
        } else {
            memcpy(dst + o, p, adv);
            o += adv;
        }
        p += adv;
    }
    return o;
}

static int is_spm_byte_tok(const char *s) {
    if (strlen(s) != 6) return 0;
    if (s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return 0;
    for (int i = 3; i <= 4; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'))) return 0;
    }
    return 1;
}

static size_t decode_spm_token(const char *s, uint8_t *dst, size_t cap) {
    if (is_spm_byte_tok(s)) {
        if (cap < 6) return 0;
        memcpy(dst, s, 6);
        return 6;
    }
    const uint8_t *p = (const uint8_t *)s;
    size_t o = 0;
    while (*p && o < cap) {
        if (p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81) {
            dst[o++] = ' ';
            p += 3;
        } else {
            dst[o++] = *p++;
        }
    }
    return o;
}

static int detect_spm_kind(const cJSON *tj, const char *pre_json, const char *norm_json) {
    const cJSON *mdl = cJSON_GetObjectItemCaseSensitive(tj, "model");
    const char *mtype = j_str(mdl, "type", "BPE");
    if (strcmp(mtype, "BPE") != 0) return 0;
    int bf = j_bool(mdl, "byte_fallback", 0);
    int has_meta = pre_json && strstr(pre_json, "Metaspace") != NULL;
    int has_u2581 = norm_json && (strstr(norm_json, "\xE2\x96\x81") != NULL || strstr(norm_json, "\\u2581") != NULL);
    if (!bf && !has_meta && !has_u2581) return 0;
    if (has_meta) {
        const cJSON *pre = cJSON_GetObjectItemCaseSensitive(tj, "pre_tokenizer");
        const char *scheme = j_str(pre, "prepend_scheme", "always");
        if (pre && !strcmp(j_str(pre, "type", ""), "Sequence")) {
            const cJSON *steps = cJSON_GetObjectItemCaseSensitive(pre, "pretokenizers");
            int ns = cJSON_IsArray(steps) ? cJSON_GetArraySize(steps) : 0;
            for (int i = 0; i < ns; i++) {
                const cJSON *st = cJSON_GetArrayItem(steps, i);
                if (!strcmp(j_str(st, "type", ""), "Metaspace"))
                    scheme = j_str(st, "prepend_scheme", "always");
            }
        }
        if (!strcmp(scheme, "first")) return 2;
        if (!strcmp(scheme, "never")) return 3;
        return 1;
    }
    return (norm_json && strstr(norm_json, "\"Prepend\"")) ? 1 : 3;
}

static int detect_gpt2_rules(const cJSON *tj) {
    const cJSON *pre = cJSON_GetObjectItemCaseSensitive(tj, "pre_tokenizer");
    if (!cJSON_IsObject(pre)) return 0;
    int has_bytelevel_regex = 0;
    if (!strcmp(j_str(pre, "type", ""), "Sequence")) {
        const cJSON *steps = cJSON_GetObjectItemCaseSensitive(pre, "pretokenizers");
        int ns = cJSON_IsArray(steps) ? cJSON_GetArraySize(steps) : 0;
        for (int i = 0; i < ns; i++) {
            const cJSON *st = cJSON_GetArrayItem(steps, i);
            const char *tp = j_str(st, "type", "");
            if (!strcmp(tp, "Split")) return 0;
            if (!strcmp(tp, "ByteLevel") && j_bool(st, "use_regex", 1)) has_bytelevel_regex = 1;
        }
    } else {
        const char *tp = j_str(pre, "type", "");
        if (!strcmp(tp, "Split")) return 0;
        if (!strcmp(tp, "ByteLevel") && j_bool(pre, "use_regex", 1)) has_bytelevel_regex = 1;
    }
    return has_bytelevel_regex;
}

static int build_tokenizer_blob(const cJSON *tj, ByteBuf *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof *out);
    const cJSON *mdl = cJSON_GetObjectItemCaseSensitive(tj, "model");
    const cJSON *vocab = cJSON_IsObject(mdl) ? cJSON_GetObjectItemCaseSensitive(mdl, "vocab") : NULL;
    if (!cJSON_IsObject(vocab)) {
        set_err(err, err_cap, "tokenizer.json is missing model.vocab.");
        return -1;
    }
    const cJSON *added = cJSON_GetObjectItemCaseSensitive(tj, "added_tokens");
    const cJSON *merges = cJSON_GetObjectItemCaseSensitive(mdl, "merges");

    char *pre_json = cJSON_PrintUnformatted(cJSON_GetObjectItemCaseSensitive(tj, "pre_tokenizer"));
    char *norm_json = cJSON_PrintUnformatted(cJSON_GetObjectItemCaseSensitive(tj, "normalizer"));
    int spm = detect_spm_kind(tj, pre_json, norm_json);

    /* Determine total vocab size N = max(id) + 1 */
    uint32_t max_id = 0;
    size_t vocab_count = 0;
    for (cJSON *it = vocab->child; it; it = it->next) {
        if (cJSON_IsNumber(it) && it->valuedouble >= 0) {
            uint32_t id = (uint32_t)llround(it->valuedouble);
            if (id > max_id) max_id = id;
            vocab_count++;
        }
    }
    int n_added = 0;
    if (cJSON_IsArray(added)) {
        for (const cJSON *a = added->child; a; a = a->next) {
            n_added++;
            int id = j_int(a, "id", -1);
            if (id >= 0 && (uint32_t)id > max_id) max_id = (uint32_t)id;
        }
    }
    uint32_t nv = max_id + 1;
    if (nv == 0 || nv > 2000000u) {
        free(pre_json); free(norm_json);
        set_err(err, err_cap, "Invalid tokenizer vocabulary size (%u).", nv);
        return -1;
    }

    uint8_t **tok_bytes = (uint8_t **)calloc(nv, sizeof(uint8_t *));
    uint16_t *tok_len = (uint16_t *)calloc(nv, sizeof(uint16_t));
    StrIdMap smap;
    if (!tok_bytes || !tok_len || smap_init(&smap, vocab_count) != 0) {
        free(tok_bytes); free(tok_len); free(pre_json); free(norm_json);
        set_err(err, err_cap, "Out of memory building tokenizer tables.");
        return -1;
    }

    int16_t u2b[324];
    init_gpt2_u2b(u2b);
    uint8_t scratch[65536];

    for (cJSON *it = vocab->child; it; it = it->next) {
        if (!it->string || !cJSON_IsNumber(it) || it->valuedouble < 0) continue;
        uint32_t id = (uint32_t)llround(it->valuedouble);
        if (id >= nv) continue;
        smap_put(&smap, it->string, id);
        size_t len = spm ? decode_spm_token(it->string, scratch, sizeof scratch)
                         : decode_gpt2_token(it->string, u2b, scratch, sizeof scratch);
        if (len > 65535) len = 65535;
        free(tok_bytes[id]);
        tok_bytes[id] = len > 0 ? (uint8_t *)malloc(len) : NULL;
        if (len > 0 && !tok_bytes[id]) goto oom;
        if (len > 0) memcpy(tok_bytes[id], scratch, len);
        tok_len[id] = (uint16_t)len;
    }

    uint32_t *specials = n_added > 0 ? (uint32_t *)malloc((size_t)n_added * sizeof(uint32_t)) : NULL;
    uint32_t n_special = 0;
    if (cJSON_IsArray(added)) {
        for (const cJSON *a = added->child; a; a = a->next) {
            int id = j_int(a, "id", -1);
            const char *content = j_str(a, "content", "");
            if (id < 0 || (uint32_t)id >= nv) continue;
            size_t len = strlen(content);
            if (len > 65535) len = 65535;
            free(tok_bytes[id]);
            tok_bytes[id] = len > 0 ? (uint8_t *)malloc(len) : NULL;
            if (len > 0 && !tok_bytes[id]) { free(specials); goto oom; }
            if (len > 0) memcpy(tok_bytes[id], content, len);
            tok_len[id] = (uint16_t)len;
            if (j_bool(a, "special", 1)) specials[n_special++] = (uint32_t)id;
        }
    }

    /* Part 1: n_vocab + [u16 len + bytes] * n_vocab */
    if (bb_u32(out, nv) != 0) { free(specials); goto oom; }
    for (uint32_t i = 0; i < nv; i++) {
        if (bb_u16(out, tok_len[i]) != 0) { free(specials); goto oom; }
        if (tok_len[i] > 0 && bb_append(out, tok_bytes[i], tok_len[i]) != 0) { free(specials); goto oom; }
    }

    /* Part 2: merges [u32 n_merges] + [u32 a, u32 b] * n_merges */
    size_t merge_count_off = out->len;
    if (bb_u32(out, 0) != 0) { free(specials); goto oom; }
    uint32_t n_merges_written = 0;
    if (cJSON_IsArray(merges)) {
        for (const cJSON *mg = merges->child; mg; mg = mg->next) {
            const char *sa = NULL, *sb = NULL;
            size_t la = 0, lb = 0;
            if (cJSON_IsString(mg) && mg->valuestring) {
                const char *sp = strchr(mg->valuestring, ' ');
                if (!sp) continue;
                sa = mg->valuestring;
                la = (size_t)(sp - sa);
                sb = sp + 1;
                lb = strlen(sb);
            } else if (cJSON_IsArray(mg) && mg->child && mg->child->next && !mg->child->next->next) {
                const cJSON *ma = mg->child;
                const cJSON *mb = mg->child->next;
                if (!cJSON_IsString(ma) || !cJSON_IsString(mb)) continue;
                sa = ma->valuestring; la = strlen(sa);
                sb = mb->valuestring; lb = strlen(sb);
            } else {
                continue;
            }
            uint32_t ida = 0, idb = 0;
            if (smap_get(&smap, sa, la, &ida) && smap_get(&smap, sb, lb, &idb)) {
                if (bb_u32(out, ida) != 0 || bb_u32(out, idb) != 0) { free(specials); goto oom; }
                n_merges_written++;
            }
        }
    }
    memcpy(out->data + merge_count_off, &n_merges_written, 4);

    /* Part 3: specials [u32 n_special] + [u32 id] * n_special */
    if (bb_u32(out, n_special) != 0) { free(specials); goto oom; }
    for (uint32_t i = 0; i < n_special; i++) {
        if (bb_u32(out, specials[i]) != 0) { free(specials); goto oom; }
    }
    free(specials);

    /* Part 4: flags u32 */
    uint32_t flags = 0;
    if (spm) {
        flags = 128u | (spm != 3 ? ((uint32_t)(spm & 3) << 8) : 0u);
    } else {
        const cJSON *norm = cJSON_GetObjectItemCaseSensitive(tj, "normalizer");
        int nfc = 0;
        if (cJSON_IsObject(norm)) {
            if (!strcmp(j_str(norm, "type", ""), "NFC")) nfc = 1;
            const cJSON *nl = cJSON_GetObjectItemCaseSensitive(norm, "normalizers");
            int nn = cJSON_IsArray(nl) ? cJSON_GetArraySize(nl) : 0;
            for (int i = 0; i < nn; i++) {
                if (!strcmp(j_str(cJSON_GetArrayItem(nl, i), "type", ""), "NFC")) nfc = 1;
            }
        }
        int digits3 = 0;
        const cJSON *pre = cJSON_GetObjectItemCaseSensitive(tj, "pre_tokenizer");
        const cJSON *steps = cJSON_IsObject(pre) ? cJSON_GetObjectItemCaseSensitive(pre, "pretokenizers") : NULL;
        if (cJSON_IsArray(steps) && cJSON_GetArraySize(steps) > 0) {
            const cJSON *s0 = cJSON_GetArrayItem(steps, 0);
            if (!strcmp(j_str(s0, "type", ""), "Split")) {
                const cJSON *pat = cJSON_GetObjectItemCaseSensitive(s0, "pattern");
                const char *rx = j_str(pat, "Regex", "");
                if (!strcmp(rx, "\\p{N}{1,3}")) digits3 = 1;
            }
        }
        int llama3 = !digits3 && pre_json && (strstr(pre_json, "\\\\p{N}{1,3}") != NULL || strstr(pre_json, "\\p{N}{1,3}") != NULL);
        if (j_bool(mdl, "ignore_merges", 0)) flags |= 1u;
        if (nfc) flags |= 2u;
        if (digits3) flags |= 4u;
        if (detect_gpt2_rules(tj)) {
            flags |= 16u;
            if (pre_json && strstr(pre_json, "\"individual_digits\":true") != NULL) flags |= 32u;
        }
        if (llama3) flags |= 64u;
    }
    if (bb_u32(out, flags) != 0) goto oom;

    for (uint32_t i = 0; i < nv; i++) free(tok_bytes[i]);
    free(tok_bytes);
    free(tok_len);
    smap_free(&smap);
    free(pre_json);
    free(norm_json);
    return 0;

oom:
    for (uint32_t i = 0; i < nv; i++) free(tok_bytes[i]);
    free(tok_bytes);
    free(tok_len);
    smap_free(&smap);
    free(pre_json);
    free(norm_json);
    free(out->data);
    memset(out, 0, sizeof *out);
    set_err(err, err_cap, "Out of memory encoding tokenizer blob.");
    return -1;
}

static char *read_chat_template(const char *src_dir) {
    char p[1200];
    if (join_path(p, sizeof p, src_dir, "chat_template.jinja") == 0 && file_exists_utf8(p)) {
        char *txt = read_whole_file(p, 4u * 1024u * 1024u, NULL);
        if (txt && txt[0]) return txt;
        free(txt);
    }
    static const char *const json_files[] = { "chat_template.json", "tokenizer_config.json", NULL };
    for (int i = 0; json_files[i]; ++i) {
        if (join_path(p, sizeof p, src_dir, json_files[i]) == 0 && file_exists_utf8(p)) {
            size_t len = 0;
            char *txt = read_whole_file(p, 16u * 1024u * 1024u, &len);
            if (txt) {
                cJSON *tc = cJSON_ParseWithLength(txt, len);
                free(txt);
                if (cJSON_IsObject(tc)) {
                    const cJSON *ct = cJSON_GetObjectItemCaseSensitive(tc, "chat_template");
                    char *res = NULL;
                    if (cJSON_IsString(ct) && ct->valuestring[0]) res = xstrdup(ct->valuestring);
                    else if (ct && !cJSON_IsNull(ct)) res = cJSON_PrintUnformatted(ct);
                    cJSON_Delete(tc);
                    if (res) return res;
                } else {
                    cJSON_Delete(tc);
                }
            }
        }
    }
    return xstrdup("");
}

static int detect_chat_kind(const char *tmpl) {
    if (!tmpl || !tmpl[0]) return 0;
    if (strstr(tmpl, "<|turn>") && strstr(tmpl, "<turn|>")) return CHAT_KIND_GEMMA4;
    if (strstr(tmpl, "<|start|>") && strstr(tmpl, "<|message|>") && strstr(tmpl, "<|eot|>")) return CHAT_KIND_MUSE;
    if (strstr(tmpl, "<<SYS>>")) return CHAT_KIND_LLAMA2;
    if (strstr(tmpl, "[INST]") || (strstr(tmpl, "[AVAILABLE_TOOLS]") && strstr(tmpl, "[TOOL_CALLS]"))) {
        if (strstr(tmpl, "[SYSTEM_PROMPT]")) return CHAT_KIND_TEKKEN;
        return (strstr(tmpl, "' [/INST]") || strstr(tmpl, "\" [/INST]")) ? CHAT_KIND_MISTRAL1 : CHAT_KIND_MISTRAL3;
    }
    if (strstr(tmpl, "<|user|>") && strstr(tmpl, "<|assistant|>") && strstr(tmpl, "<|end|>")) return CHAT_KIND_PHI3;
    if (strstr(tmpl, "<|user|>") && strstr(tmpl, "<|assistant|>") && strstr(tmpl, "eos_token")) return CHAT_KIND_ZEPHYR;
    if (strstr(tmpl, "BITNETAssistant:") || (strstr(tmpl, "capitalize + ': '") && strstr(tmpl, "<|eot_id|>") && strstr(tmpl, "Assistant: "))) return CHAT_KIND_BITNET;
    return 0;
}

static char *extract_default_system(const char *tmpl) {
    if (!tmpl) return NULL;
    const char *m = strstr(tmpl, "messages[0]['role'] != 'system'");
    if (!m) return NULL;
    const char *s = strstr(m, "<|im_start|>system");
    if (!s) return NULL;
    s += strlen("<|im_start|>system");
    if (s[0] == '\\' && s[1] == 'n') s += 2;
    else if (s[0] == '\n') s += 1;
    else return NULL;
    const char *e = strstr(s, "<|im_end|>");
    if (!e || e <= s) return NULL;
    size_t n = (size_t)(e - s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n && s[i + 1] == 'n') { out[o++] = '\n'; i++; }
        else out[o++] = s[i];
    }
    out[o] = '\0';
    return out;
}

static void apply_chat_settings(ModelCfg *mc, const cJSON *cfg, const cJSON *tj, const char *tmpl) {
    const cJSON *t = cJSON_GetObjectItemCaseSensitive(cfg, "text_config");
    if (!cJSON_IsObject(t)) t = cfg;

    if (!mc->is_llama) {
        if (!tmpl || !tmpl[0]) mc->cfg[C_THINK_DEFAULT] = 0;
        else if (strstr(tmpl, "enable_thinking is defined and enable_thinking is true")) mc->cfg[C_THINK_DEFAULT] = 2;
        else mc->cfg[C_THINK_DEFAULT] = 1;
        return;
    }

    int flags = 0;
    int kind = detect_chat_kind(tmpl);
    if (kind) {
        flags |= 3 | (kind << CHAT_KIND_SHIFT);
    } else if (tmpl && strstr(tmpl, "<|start_header_id|>")) {
        flags |= 1;
    } else if (!tmpl || !tmpl[0] || !strstr(tmpl, "<|im_start|>")) {
        flags |= 2; /* no recognized chat template: --raw only */
    }
    if (tmpl && strstr(tmpl, "bos_token")) flags |= CHAT_BOS;
    if (tmpl && strstr(tmpl, "enable_thinking")) flags |= CHAT_THINK;
    if (tmpl && strstr(tmpl, "Cutting Knowledge Date")) flags |= CHAT_PREAMBLE;
    if (tmpl && strstr(tmpl, "strftime_now")) flags |= CHAT_DATE_NOW;
    if (tmpl && strstr(tmpl, "<function name=\"") && strstr(tmpl, "<tool_response>")) flags |= CHAT_TOOLS_XML;
    if (tmpl && strstr(tmpl, "Given the following functions") && strstr(tmpl, "tojson(indent=4)")) flags |= CHAT_TOOLS_JSON;
    if (tmpl && strstr(tmpl, "<tool_call>") && strstr(tmpl, "<function=")) flags |= CHAT_TOOLS_QWEN;

    int bos = j_first_int(t, "bos_token_id", j_first_int(cfg, "bos_token_id", -1));
    if (bos >= 0 && cJSON_IsObject(tj)) {
        const cJSON *pp = cJSON_GetObjectItemCaseSensitive(tj, "post_processor");
        if (cJSON_IsObject(pp)) {
            const cJSON *procs = !strcmp(j_str(pp, "type", ""), "Sequence")
                               ? cJSON_GetObjectItemCaseSensitive(pp, "processors") : NULL;
            int np = cJSON_IsArray(procs) ? cJSON_GetArraySize(procs) : 1;
            for (int i = 0; i < np; i++) {
                const cJSON *p = procs ? cJSON_GetArrayItem(procs, i) : pp;
                if (!cJSON_IsObject(p) || strcmp(j_str(p, "type", ""), "TemplateProcessing") != 0) continue;
                const cJSON *single = cJSON_GetObjectItemCaseSensitive(p, "single");
                if (!cJSON_IsArray(single) || cJSON_GetArraySize(single) == 0) continue;
                const cJSON *s0 = cJSON_GetArrayItem(single, 0);
                const cJSON *st = cJSON_GetObjectItemCaseSensitive(s0, "SpecialToken");
                const char *sid = j_str(st, "id", NULL);
                if (!sid) continue;
                const cJSON *spt = cJSON_GetObjectItemCaseSensitive(p, "special_tokens");
                const cJSON *ent = spt ? cJSON_GetObjectItemCaseSensitive(spt, sid) : NULL;
                const cJSON *ids = ent ? cJSON_GetObjectItemCaseSensitive(ent, "ids") : NULL;
                if (cJSON_IsArray(ids) && cJSON_GetArraySize(ids) > 0 &&
                    cJSON_IsNumber(cJSON_GetArrayItem(ids, 0)) &&
                    (int)llround(cJSON_GetArrayItem(ids, 0)->valuedouble) == bos) {
                    flags |= CHAT_RAW_BOS;
                }
            }
        }
    }

    mc->cfg[C_CHAT] = flags;
    mc->cfg[C_BOS] = bos;
    for (int i = 0; i < mc->cfg[C_LAYERS]; i++) {
        if (mc->layer_types[i] == 2) {
            mc->cfg[C_WINDOW] = j_int(t, "sliding_window", 0);
            break;
        }
    }
    if ((flags & 1) == 0) mc->default_system = extract_default_system(tmpl);
}

/* ============================================================================
 * .vklm v2 Streaming Writer
 * ============================================================================ */

typedef struct {
    FILE *f;
    char part_path[1200];
    uint64_t engram_off;
    uint64_t end;
    VkllmTensor *dir;
    uint32_t n_dir, cap_dir;
} VklmWriter;

static int writer_open(VklmWriter *w, const char *out_path, uint64_t n_engram_bytes, char *err, size_t err_cap) {
    memset(w, 0, sizeof *w);
    if (snprintf(w->part_path, sizeof w->part_path, "%s.part", out_path) >= (int)sizeof w->part_path) {
        set_err(err, err_cap, "Output file path is too long.");
        return -1;
    }
    w->f = fopen_utf8(w->part_path, "wb");
    if (!w->f) {
        set_err(err, err_cap, "Failed to create output file '%s': %s.", w->part_path, strerror(errno));
        return -1;
    }
    uint8_t zeros[CONV_ENGRAM_ALIGN];
    memset(zeros, 0, sizeof zeros);
    if (fwrite(zeros, 1, sizeof zeros, w->f) != sizeof zeros) {
        fclose(w->f); w->f = NULL; remove_utf8(w->part_path);
        set_err(err, err_cap, "Failed to write initial header space to '%s'.", w->part_path);
        return -1;
    }
    w->engram_off = CONV_ENGRAM_ALIGN;
    w->end = CONV_ENGRAM_ALIGN + align_up(n_engram_bytes, CONV_ENGRAM_ALIGN);
    if (w->end > CONV_ENGRAM_ALIGN) {
        if (fseek64(w->f, (long long)(w->end - 1), SEEK_SET) != 0 || fputc(0, w->f) == EOF) {
            fclose(w->f); w->f = NULL; remove_utf8(w->part_path);
            set_err(err, err_cap, "Failed to reserve Engram space in '%s'.", w->part_path);
            return -1;
        }
    }
    return 0;
}

static void writer_abort(VklmWriter *w) {
    if (w->f) { fclose(w->f); w->f = NULL; }
    remove_utf8(w->part_path);
    free(w->dir);
    w->dir = NULL;
    w->n_dir = w->cap_dir = 0;
}

static int writer_add_dir(VklmWriter *w, const char *name, uint32_t type, int ndim,
                          const uint64_t shape[4], uint64_t offset, uint64_t nbytes) {
    if (w->n_dir == w->cap_dir) {
        uint32_t nc = w->cap_dir ? w->cap_dir * 2 : 256;
        VkllmTensor *nd = (VkllmTensor *)realloc(w->dir, (size_t)nc * sizeof(VkllmTensor));
        if (!nd) return -1;
        w->dir = nd;
        w->cap_dir = nc;
    }
    VkllmTensor *e = &w->dir[w->n_dir++];
    memset(e, 0, sizeof *e);
    size_t ln = strlen(name);
    if (ln > 95) ln = 95;
    memcpy(e->name, name, ln);
    e->type = type;
    e->ndim = (uint32_t)ndim;
    for (int i = 0; i < ndim && i < 4; i++) e->shape[i] = shape[i];
    e->offset = offset;
    e->nbytes = nbytes;
    return 0;
}

static int writer_begin_tensor(VklmWriter *w, uint64_t *out_start, char *err, size_t err_cap) {
    uint64_t aligned = align_up(w->end, CONV_DATA_ALIGN);
    if (aligned > w->end) {
        uint8_t pad[64];
        memset(pad, 0, sizeof pad);
        if (fseek64(w->f, (long long)w->end, SEEK_SET) != 0 ||
            fwrite(pad, 1, (size_t)(aligned - w->end), w->f) != (size_t)(aligned - w->end)) {
            set_err(err, err_cap, "Write failed while aligning output file.");
            return -1;
        }
        w->end = aligned;
    } else {
        if (fseek64(w->f, (long long)w->end, SEEK_SET) != 0) {
            set_err(err, err_cap, "Seek failed on output file.");
            return -1;
        }
    }
    *out_start = w->end;
    return 0;
}

static int writer_write_chunk(VklmWriter *w, const void *data, size_t nbytes, char *err, size_t err_cap) {
    if (nbytes == 0) return 0;
    if (fwrite(data, 1, nbytes, w->f) != nbytes) {
        set_err(err, err_cap, "Write failed on '%s' (disk full or I/O error).", w->part_path);
        return -1;
    }
    w->end += (uint64_t)nbytes;
    return 0;
}

static int writer_add_blob(VklmWriter *w, const char *name, uint32_t type, int ndim,
                           const uint64_t shape[4], const void *data, size_t nbytes,
                           char *err, size_t err_cap) {
    uint64_t start = 0;
    if (writer_begin_tensor(w, &start, err, err_cap) != 0) return -1;
    if (writer_write_chunk(w, data, nbytes, err, err_cap) != 0) return -1;
    if (writer_add_dir(w, name, type, ndim, shape, start, (uint64_t)nbytes) != 0) {
        set_err(err, err_cap, "Out of memory growing tensor directory.");
        return -1;
    }
    return 0;
}

static int writer_finish(VklmWriter *w, const char *out_path, const ModelCfg *mc,
                         const ByteBuf *tok, char *err, size_t err_cap) {
    uint64_t tok_off = 0;
    if (writer_begin_tensor(w, &tok_off, err, err_cap) != 0) return -1;
    if (writer_write_chunk(w, tok->data, tok->len, err, err_cap) != 0) return -1;

    uint64_t dir_off = 0;
    if (writer_begin_tensor(w, &dir_off, err, err_cap) != 0) return -1;
    size_t dir_bytes = (size_t)w->n_dir * sizeof(VkllmTensor);
    if (writer_write_chunk(w, w->dir, dir_bytes, err, err_cap) != 0) return -1;

    VkllmHeader hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, VKLLM_MAGIC, 8);
    hdr.version = VKLLM_VERSION;
    hdr.n_tensors = w->n_dir;
    hdr.dir_offset = dir_off;
    hdr.tok_offset = tok_off;
    hdr.tok_size = (uint64_t)tok->len;
    memcpy(hdr.cfg, mc->cfg, sizeof hdr.cfg);
    hdr.rms_eps = mc->rms_eps;
    hdr.rope_theta = mc->rope_theta;
    memcpy(hdr.layer_types, mc->layer_types, sizeof hdr.layer_types);

    if (fseek64(w->f, 0, SEEK_SET) != 0 || fwrite(&hdr, 1, sizeof hdr, w->f) != sizeof hdr) {
        set_err(err, err_cap, "Failed to write .vklm header to '%s'.", w->part_path);
        return -1;
    }
    if (fflush(w->f) != 0 || fclose(w->f) != 0) {
        w->f = NULL;
        set_err(err, err_cap, "Failed to flush/close '%s'.", w->part_path);
        return -1;
    }
    w->f = NULL;

    if (atomic_rename_utf8(w->part_path, out_path) != 0) {
        set_err(err, err_cap, "Failed to rename '%s' to '%s'.", w->part_path, out_path);
        return -1;
    }
    free(w->dir);
    w->dir = NULL;
    w->n_dir = w->cap_dir = 0;
    return 0;
}

/* ============================================================================
 * Multi-threaded chunked quantizer + direct WT_RP_* tile packer
 * ============================================================================ */

typedef struct {
    const uint8_t *src;
    int src_dtype;
    size_t src_elem_size;
    int cols;
    int qtype;
    int do_repack;
    int norm_shift;
    size_t dst_rb;
    uint8_t *dst;
    float *thread_f32;
    uint8_t *thread_tmp4;
    int max_threads;
    int64_t n_rows;
    int rows_per_task;
    int had_block;
    uint32_t had_rseed;
    const float *imp;
} QuantJobCtx;

static void quant_worker(void *vctx, int task, int thread) {
    const QuantJobCtx *c = (const QuantJobCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;

    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;
    size_t src_rb = (size_t)c->cols * c->src_elem_size;

    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                decode_row_to_f32(c->src + (size_t)(r + i) * src_rb, c->src_dtype, c->cols, fbuf, c->norm_shift);
                if (c->had_block) had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
                quant_row_dispatch_imp(c->qtype, fbuf, c->cols, c->imp, tmp4 + (size_t)i * c->dst_rb);
            }
            weight_repack_tile(c->qtype, tmp4, c->cols, c->dst + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            decode_row_to_f32(c->src + (size_t)r * src_rb, c->src_dtype, c->cols, fbuf, c->norm_shift);
            if (c->had_block) had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
            quant_row_dispatch_imp(c->qtype, fbuf, c->cols, c->imp, c->dst + (size_t)r * c->dst_rb);
        }
    }
}

static int stream_quantize_rows_had(VklmWriter *w, const uint8_t *src, int src_dtype, size_t src_elem_size,
                                    int64_t total_rows, int cols, int qtype, int do_repack, int norm_shift,
                                    int had_block, uint32_t had_rseed, const float *imp,
                                    int max_threads, char *err, size_t err_cap) {
    size_t dst_rb = weight_row_bytes(qtype, cols);
    if (dst_rb == 0) {
        set_err(err, err_cap, "Invalid row width %d for quantization type %d.", cols, qtype);
        return -1;
    }

    int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / (dst_rb > 0 ? dst_rb : 1));
    if (chunk_rows > 1024) chunk_rows = 1024;
    chunk_rows = (chunk_rows / 4) * 4;
    if (chunk_rows < 4) chunk_rows = 4;
    if (chunk_rows > total_rows) chunk_rows = total_rows;

    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
    float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
    uint8_t *thread_tmp4 = do_repack ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
    if (!dst_buf || !thread_f32 || (do_repack && !thread_tmp4)) {
        free(dst_buf); free(thread_f32); free(thread_tmp4);
        set_err(err, err_cap, "Out of memory allocating quantization buffers.");
        return -1;
    }

    size_t src_rb = (size_t)cols * src_elem_size;
    int rpt = do_repack ? 4 : 16;

    for (int64_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
        int64_t nr = total_rows - r0;
        if (nr > chunk_rows) nr = chunk_rows;
        QuantJobCtx ctx;
        ctx.src = src + (size_t)r0 * src_rb;
        ctx.src_dtype = src_dtype;
        ctx.src_elem_size = src_elem_size;
        ctx.cols = cols;
        ctx.qtype = qtype;
        ctx.do_repack = do_repack;
        ctx.norm_shift = norm_shift;
        ctx.dst_rb = dst_rb;
        ctx.dst = dst_buf;
        ctx.thread_f32 = thread_f32;
        ctx.thread_tmp4 = thread_tmp4;
        ctx.max_threads = max_threads;
        ctx.n_rows = nr;
        ctx.rows_per_task = rpt;
        ctx.had_block = had_block;
        ctx.had_rseed = had_rseed;
        ctx.imp = imp;

        int ntasks = (int)((nr + rpt - 1) / rpt);
        if (max_threads > 1 && ntasks > 1) {
            pool_run(quant_worker, &ctx, ntasks);
        } else {
            for (int t = 0; t < ntasks; t++) quant_worker(&ctx, t, 0);
        }
        if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) {
            free(dst_buf); free(thread_f32); free(thread_tmp4);
            return -1;
        }
    }

    free(dst_buf);
    free(thread_f32);
    free(thread_tmp4);
    return 0;
}

static int stream_quantize_rows(VklmWriter *w, const uint8_t *src, int src_dtype, size_t src_elem_size,
                                int64_t total_rows, int cols, int qtype, int do_repack, int norm_shift,
                                int max_threads, char *err, size_t err_cap) {
    return stream_quantize_rows_had(w, src, src_dtype, src_elem_size, total_rows, cols, qtype, do_repack, norm_shift,
                                    0, 0u, NULL, max_threads, err, err_cap);
}

/* ============================================================================
 * Tensor naming, filtering, quantization type & repack eligibility
 * ============================================================================ */

static int is_f32_key(const char *name) {
    static const char *const F32_KEYS[] = {
        "mlp.gate.weight", "mlp.router.scale", "mlp.router.per_expert_scale", "layer_scalar",
        "shared_expert_gate", "block_inject_weight",
        "in_proj_a", "in_proj_b", "pos_embed", NULL
    };
    if (ends_with(name, "conv1d.weight")) return 1;
    if (strstr(name, "norm") != NULL || strstr(name, "bias") != NULL) return 1;
    if (ends_with(name, "A_log")) return 1;
    for (int i = 0; F32_KEYS[i]; i++) {
        if (strstr(name, F32_KEYS[i]) != NULL) return 1;
    }
    return 0;
}

static int is_scalar_attn_gate(const char *name, int ndim, const uint64_t shape[4]) {
    return ends_with(name, "self_attn.gate_proj.weight") && ndim == 2 && shape[0] > 0 && shape[0] <= 256;
}

static int select_qtype(const char *name, int ndim, const uint64_t shape[4], int st_dtype,
                        int dense_type, int expert_type) {
    if (st_dtype == ST_I64 || st_dtype == ST_I32) return WT_I64;
    if (ndim == 1 || is_f32_key(name) || is_scalar_attn_gate(name, ndim, shape)) return WT_F32;
    int is_expert = (strstr(name, ".mlp.experts.") != NULL);
    int q;
    if (starts_with(name, "visual.")) q = WT_F16;
    else if (is_expert) q = expert_type;
    else q = dense_type;
    uint64_t cols = shape[ndim - 1];
    if (((q == WT_Q4 && cols <= 1024) || q == WT_TQ2) &&
        (!strcmp(name, "embed_tokens.weight") || !strcmp(name, "lm_head.weight")))
        q = WT_Q8;
    if ((q == WT_Q2A || q == WT_Q3) &&
        (!strcmp(name, "embed_tokens.weight") || !strcmp(name, "lm_head.weight")))
        q = (cols % QBLOCK == 0) ? ((cols <= 1024) ? WT_Q8 : WT_Q4) : WT_F32;
    if (q == WT_Q2A && !is_expert) {
        if (ends_with(name, ".self_attn.k_proj.weight") || ends_with(name, ".self_attn.v_proj.weight") ||
            strstr(name, ".linear_attn.in_proj") != NULL)
            q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
        else if (strstr(name, ".self_attn.") != NULL || ends_with(name, ".linear_attn.out_proj.weight") ||
                 ends_with(name, ".mlp.down_proj.weight") || cols <= 1024)
            q = (cols % 256 == 0) ? WT_Q3 : ((cols % QBLOCK == 0) ? WT_Q4 : WT_F32);
    }
    if ((q == WT_Q2A || q == WT_Q3) && (cols % 256) != 0)
        q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
    if (q != WT_F16 && q != WT_F32 && (cols % QBLOCK) != 0) q = WT_F32;
    return q;
}

static int is_repack_eligible(const char *name, int qtype, int ndim, const uint64_t shape[4], int want_repack) {
    if (!want_repack) return 0;
    if (qtype != WT_Q8 && qtype != WT_Q4 && qtype != WT_KF4) return 0;
    if (ndim < 2 || ndim > 4) return 0;
    if (!strcmp(name, "embed_tokens.weight") || !strcmp(name, "lm_head.weight")) return 0;
    if (starts_with(name, "visual.") || starts_with(name, "embed_tokens_per_layer")) return 0;
    if (strstr(name, ".ple.engram") != NULL) return 0;
    if (strstr(name, ".k_b_proj.") != NULL || strstr(name, ".v_b_proj.") != NULL) return 0;
    uint64_t cols = shape[ndim - 1];
    if (cols < 256 || cols > INT_MAX || (cols % 256) != 0) return 0;
    uint64_t rows = 1;
    for (int i = 0; i < ndim - 1; i++) rows *= shape[i];
    if (rows < 4 || (rows % 4) != 0) return 0;
    if (ndim == 3 && (shape[1] < 4 || (shape[1] % 4) != 0)) return 0;
    return 1;
}

static int needs_norm_shift(const ModelCfg *mc, const char *name) {
    if (ends_with(name, "sub_norm.weight")) return 0;
    int fam = mc->cfg[C_FAMILY];
    if (fam != FAMILY_MINICPM5 && fam != FAMILY_LLAMA) return 0;
    if (mc->is_gemma) return ends_with(name, "norm.weight") || strstr(name, "layernorm_") != NULL || strstr(name, "ffw_norm_") != NULL;
    if (mc->is_muse) return !strcmp(name, "norm.weight");
    if (mc->is_si) return ends_with(name, "norm.weight");
    if (ends_with(name, "layernorm.weight") || ends_with(name, "_out_norm.weight") || !strcmp(name, "norm.weight")) return 1;
    if (fam == FAMILY_LLAMA && (ends_with(name, "q_norm.weight") || ends_with(name, "k_norm.weight"))) return 1;
    return 0;
}

static void replace_substr(char *buf, size_t cap, const char *old_s, const char *new_s) {
    char *pos = strstr(buf, old_s);
    if (!pos) return;
    size_t lo = strlen(old_s), ln = strlen(new_s), tail = strlen(pos + lo);
    if ((size_t)(pos - buf) + ln + tail + 1 > cap) return;
    memmove(pos + ln, pos + lo, tail + 1);
    memcpy(pos, new_s, ln);
}

static void map_tensor_name(const ModelCfg *mc, const char *norm, char *out, size_t cap) {
    snprintf(out, cap, "%s", norm);
    if (mc->is_gemma || mc->is_muse) {
        replace_substr(out, cap, "post_attention_layernorm.weight", "post_attn_out_norm.weight");
        replace_substr(out, cap, "pre_feedforward_layernorm.weight", "post_attention_layernorm.weight");
        replace_substr(out, cap, "post_feedforward_layernorm.weight", "post_ffn_out_norm.weight");
        if (mc->is_gemma && mc->cfg[C_EXPERTS] > 0) {
            replace_substr(out, cap, ".router.proj.weight", ".mlp.gate.weight");
            replace_substr(out, cap, ".router.scale", ".mlp.router.scale");
            replace_substr(out, cap, ".router.per_expert_scale", ".mlp.router.per_expert_scale");
            replace_substr(out, cap, ".mlp.gate_proj.weight", ".mlp.shared_expert.gate_proj.weight");
            replace_substr(out, cap, ".mlp.up_proj.weight", ".mlp.shared_expert.up_proj.weight");
            replace_substr(out, cap, ".mlp.down_proj.weight", ".mlp.shared_expert.down_proj.weight");
            replace_substr(out, cap, ".experts.gate_up_proj", ".mlp.experts.gate_up_proj");
            replace_substr(out, cap, ".experts.down_proj", ".mlp.experts.down_proj");
        }
    } else if (mc->is_si) {
        if (!strcmp(out, "tok_emb.weight")) snprintf(out, cap, "embed_tokens.weight");
        replace_substr(out, cap, ".attn_norm.weight", ".input_layernorm.weight");
        replace_substr(out, cap, ".mlp_norm.weight", ".post_attention_layernorm.weight");
        replace_substr(out, cap, ".post_attn_norm.weight", ".post_attn_out_norm.weight");
        replace_substr(out, cap, ".post_mlp_norm.weight", ".post_ffn_out_norm.weight");
        replace_substr(out, cap, ".attn.g_proj.weight", ".self_attn.gate_proj.weight");
        replace_substr(out, cap, ".attn.", ".self_attn.");
    }
    replace_substr(out, cap, ".self_attn.inner_attn_ln.weight", ".self_attn.attn_sub_norm.weight");
    replace_substr(out, cap, ".mlp.ffn_layernorm.weight", ".mlp.ffn_sub_norm.weight");
    replace_substr(out, cap, "mlp.shared_experts.", "mlp.shared_expert.");
    replace_substr(out, cap, "block_sparse_moe.gate.weight", "mlp.gate.weight");
    replace_substr(out, cap, "ple.ple_embedding.layer_multipliers", "ple.layer_multipliers");
    replace_substr(out, cap, "ple.ple_embedding.ngram_heads_vocab_sizes", "ple.head_vocab_sizes");
    replace_substr(out, cap, "ple.ple_embedding.ngram_heads_offsets", "ple.head_offsets");
}

static int should_skip_tensor(const ModelCfg *mc, const char *name) {
    if (mc->is_gemma) {
        int keep = starts_with(name, "layers.") || starts_with(name, "embed_tokens.") ||
                   starts_with(name, "embed_tokens_per_layer.") || starts_with(name, "per_layer_") ||
                   !strcmp(name, "norm.weight") || starts_with(name, "lm_head.");
        if (!keep) return 1;
        if (mc->cfg[C_G_PLE] == 0 && (starts_with(name, "embed_tokens_per_layer") || starts_with(name, "per_layer_")))
            return 1;
        if (mc->cfg[C_G_KVSHARE] > 0 && starts_with(name, "layers.")) {
            int l = atoi(name + 7);
            if (l >= mc->cfg[C_LAYERS] - mc->cfg[C_G_KVSHARE]) {
                if (strstr(name, ".self_attn.k_proj.") || strstr(name, ".self_attn.v_proj.") ||
                    strstr(name, ".self_attn.k_norm."))
                    return 1;
            }
        }
    }
    if (mc->is_muse) {
        int keep = starts_with(name, "layers.") || starts_with(name, "embed_tokens.") ||
                   !strcmp(name, "norm.weight") || starts_with(name, "lm_head.");
        if (!keep) return 1;
    }
    if (ends_with(name, "rotary_emb.inv_freq")) return 1;
    if (starts_with(name, "visual.") && mc->cfg[C_V_DEPTH] == 0) return 1;
    return 0;
}

/* Parse split expert pattern: "<prefix>.<E>.(gate_proj|up_proj|down_proj|w1|w3|w2).weight"
   where <prefix> ends with ".mlp.experts" (or ".block_sparse_moe.experts" normalized to ".mlp.experts").
   Returns part: 0=gate, 1=up, 2=down, -1=no match. */
static int parse_split_expert(const char *name, char *prefix_out, size_t pcap, int *exp_out) {
    const char *m = strstr(name, ".mlp.experts.");
    int is_mixtral = 0;
    if (!m) { m = strstr(name, ".block_sparse_moe.experts."); is_mixtral = (m != NULL); }
    if (!m) return -1;
    const char *p = m + strlen(is_mixtral ? ".block_sparse_moe.experts." : ".mlp.experts.");
    if (!isdigit((unsigned char)*p)) return -1;
    char *endp = NULL;
    long e = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || e < 0 || e > 65535) return -1;
    const char *part = endp + 1;
    int pk = -1;
    if (!strcmp(part, "gate_proj.weight") || !strcmp(part, "w1.weight")) pk = 0;
    else if (!strcmp(part, "up_proj.weight") || !strcmp(part, "w3.weight")) pk = 1;
    else if (!strcmp(part, "down_proj.weight") || !strcmp(part, "w2.weight")) pk = 2;
    else return -1;
    size_t head_len = (size_t)(m - name);
    int k = snprintf(prefix_out, pcap, "%.*s.mlp.experts", (int)head_len, name);
    if (k < 0 || (size_t)k >= pcap) return -1;
    *exp_out = (int)e;
    return pk;
}

/* Parse Engram shard pattern: "layers.<L>.ple.ple_embedding.ngram_embedding.(shard_<S>.)?weight" */
static int parse_engram_shard(const char *name, int *shard_out) {
    const char *m = strstr(name, ".ple.ple_embedding.ngram_embedding.");
    if (!m || !starts_with(name, "layers.")) return 0;
    const char *tail = m + strlen(".ple.ple_embedding.ngram_embedding.");
    if (!strcmp(tail, "weight")) { *shard_out = 0; return 1; }
    if (starts_with(tail, "shard_") && ends_with(tail, ".weight")) {
        *shard_out = atoi(tail + 6);
        return 1;
    }
    return 0;
}

/* Stream one Engram shard directly into the reserved offset at w->engram_off */
static int write_engram_shard(VklmWriter *w, const ModelCfg *mc, const StTensor *t,
                              int shard, int max_threads, char *err, size_t err_cap) {
    if (t->ndim != 2 || (int)t->shape[1] != mc->engram_dim) {
        set_err(err, err_cap, "Unexpected Engram shard shape for '%s'.", t->norm_name);
        return -1;
    }
    uint64_t rows = t->shape[0];
    uint64_t row0 = (uint64_t)shard * rows;
    if (row0 + rows > mc->engram_rows) {
        set_err(err, err_cap, "Engram table rows (%" PRIu64 ") exceed config size (%" PRIu64 ").",
                row0 + rows, mc->engram_rows);
        return -1;
    }
    uint64_t saved_end = w->end;
    w->end = w->engram_off + row0 * (uint64_t)mc->engram_rb;
    if (fseek64(w->f, (long long)w->end, SEEK_SET) != 0) {
        set_err(err, err_cap, "Failed to seek for Engram shard %d.", shard);
        return -1;
    }
    int rc = stream_quantize_rows(w, t->data, t->dtype, t->elem_size,
                                  (int64_t)rows, mc->engram_dim, mc->engram_q,
                                  0, 0, max_threads, err, err_cap);
    w->end = saved_end;
    return rc;
}

static int conv_report_progress(const ConvertOptions *opt, double t0, double *last_t,
                                uint64_t done_src, uint64_t total_src, uint64_t written_bytes,
                                const char *detail, int force, char *err, size_t err_cap);

/* ============================================================================
 * Native C23 Nemotron-H (Lightning NVFP4 & Cascade-3 BF16->NVFP4) v4 Converter
 * Produces exact VKLLM001 v4 (TP_LIGHTNING, 18217 tensors, 18888937436 payload
 * bytes) + NLT1 tokenizer with 0 Python/NumPy dependencies.
 * ============================================================================ */

static const char NL_LIGHTNING_REV[41] = "bee7596271d1495f6992ae224aefde4410e816b8";
static const char NL_CASCADE_REV[41]   = "382ac0c782af4bf77e1648df08cbfd219b99dcf1";
static const char NL_LIGHTNING_PAT[53] = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME";
static const char NL_CASCADE_PAT[53]   = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

#define NL_EXPECTED_COUNT   18217u
#define NL_EXPECTED_PAYLOAD 18888937436ull
#define NL_TP_HEADER_SIZE   128u
#define NL_TP_ENTRY_SIZE    256u
#define NL_TP_DTYPE_U8      1u
#define NL_TP_DTYPE_F8      2u
#define NL_TP_DTYPE_BF16    3u
#define NL_TP_DTYPE_F32     4u

static uint32_t conv_crc32_update(uint32_t crc, const uint8_t *p, size_t n) {
    static uint32_t table[256];
    static int inited = 0;
    if (!inited) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t x = i;
            for (int j = 0; j < 8; j++) x = (x >> 1) ^ ((x & 1u) ? 0xEDB88320u : 0u);
            table[i] = x;
        }
        inited = 1;
    }
    crc = ~crc;
    while (n--) crc = (crc >> 8) ^ table[(crc ^ *p++) & 0xFFu];
    return ~crc;
}

/* RLE-encoded 0x110000-byte NLT1 Unicode class table (matches tools/nl_token.py, CRC 0x75e33bac).
   Each entry is (count << 8) | class_bits. */
static const uint32_t NLT1_CLASS_RUNS[3191] = {
    0x00000900u, 0x00000510u, 0x00001200u, 0x00000110u, 0x00000f00u, 0x00000a08u, 0x00000700u, 0x00001a05u, 0x00000600u, 0x00001a06u,
    0x00000a00u, 0x00000110u, 0x00001a00u, 0x00000110u, 0x00000900u, 0x00000107u, 0x00000700u, 0x00000208u, 0x00000100u, 0x00000106u,
    0x00000300u, 0x00000108u, 0x00000107u, 0x00000100u, 0x00000308u, 0x00000100u, 0x00001705u, 0x00000100u, 0x00000705u, 0x00001806u,
    0x00000100u, 0x00000806u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000306u, 0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000205u, 0x00000106u, 0x00000305u, 0x00000206u, 0x00000405u, 0x00000106u, 0x00000205u, 0x00000106u, 0x00000305u, 0x00000306u,
    0x00000205u, 0x00000106u, 0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000205u, 0x00000106u,
    0x00000105u, 0x00000206u, 0x00000105u, 0x00000106u, 0x00000205u, 0x00000106u, 0x00000305u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000205u, 0x00000206u, 0x00000107u, 0x00000105u, 0x00000306u, 0x00000407u, 0x00000205u, 0x00000106u, 0x00000205u, 0x00000106u,
    0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000305u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000706u,
    0x00000205u, 0x00000106u, 0x00000205u, 0x00000206u, 0x00000105u, 0x00000106u, 0x00000405u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00004506u, 0x00000107u, 0x00001b06u, 0x00001207u, 0x00000400u,
    0x00000c07u, 0x00000e00u, 0x00000507u, 0x00000700u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00001100u, 0x00007003u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000107u, 0x00000100u, 0x00000105u, 0x00000106u, 0x00000200u, 0x00000107u, 0x00000306u,
    0x00000100u, 0x00000105u, 0x00000600u, 0x00000105u, 0x00000100u, 0x00000305u, 0x00000100u, 0x00000105u, 0x00000100u, 0x00000205u,
    0x00000106u, 0x00001105u, 0x00000100u, 0x00000905u, 0x00002306u, 0x00000105u, 0x00000206u, 0x00000305u, 0x00000306u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000506u, 0x00000105u, 0x00000106u, 0x00000100u, 0x00000105u, 0x00000106u, 0x00000205u, 0x00000206u,
    0x00003305u, 0x00003006u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000100u, 0x00000703u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000100u, 0x00002605u, 0x00000200u, 0x00000107u, 0x00000600u, 0x00002906u, 0x00000800u, 0x00002d03u,
    0x00000100u, 0x00000103u, 0x00000100u, 0x00000203u, 0x00000100u, 0x00000203u, 0x00000100u, 0x00000103u, 0x00000800u, 0x00001b07u,
    0x00000400u, 0x00000407u, 0x00001d00u, 0x00000b03u, 0x00000500u, 0x00002b07u, 0x00001503u, 0x00000a08u, 0x00000400u, 0x00000207u,
    0x00000103u, 0x00006307u, 0x00000100u, 0x00000107u, 0x00000703u, 0x00000200u, 0x00000603u, 0x00000207u, 0x00000203u, 0x00000100u,
    0x00000403u, 0x00000207u, 0x00000a08u, 0x00000307u, 0x00000200u, 0x00000107u, 0x00001000u, 0x00000107u, 0x00000103u, 0x00001e07u,
    0x00001b03u, 0x00000200u, 0x00005907u, 0x00000b03u, 0x00000107u, 0x00000e00u, 0x00000a08u, 0x00002107u, 0x00000903u, 0x00000207u,
    0x00000400u, 0x00000107u, 0x00000200u, 0x00000103u, 0x00000200u, 0x00001607u, 0x00000403u, 0x00000107u, 0x00000903u, 0x00000107u,
    0x00000303u, 0x00000107u, 0x00000503u, 0x00001200u, 0x00001907u, 0x00000303u, 0x00000400u, 0x00000b07u, 0x00000500u, 0x00001807u,
    0x00000100u, 0x00000607u, 0x00000800u, 0x00000903u, 0x00002a07u, 0x00001803u, 0x00000100u, 0x00002103u, 0x00003607u, 0x00000303u,
    0x00000107u, 0x00001203u, 0x00000107u, 0x00000703u, 0x00000a07u, 0x00000203u, 0x00000200u, 0x00000a08u, 0x00000100u, 0x00001007u,
    0x00000303u, 0x00000100u, 0x00000807u, 0x00000200u, 0x00000207u, 0x00000200u, 0x00001607u, 0x00000100u, 0x00000707u, 0x00000100u,
    0x00000107u, 0x00000300u, 0x00000407u, 0x00000200u, 0x00000103u, 0x00000107u, 0x00000703u, 0x00000200u, 0x00000203u, 0x00000200u,
    0x00000303u, 0x00000107u, 0x00000800u, 0x00000103u, 0x00000400u, 0x00000207u, 0x00000100u, 0x00000307u, 0x00000203u, 0x00000200u,
    0x00000a08u, 0x00000207u, 0x00000200u, 0x00000608u, 0x00000200u, 0x00000107u, 0x00000100u, 0x00000103u, 0x00000200u, 0x00000303u,
    0x00000100u, 0x00000607u, 0x00000400u, 0x00000207u, 0x00000200u, 0x00001607u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000207u,
    0x00000100u, 0x00000207u, 0x00000100u, 0x00000207u, 0x00000200u, 0x00000103u, 0x00000100u, 0x00000503u, 0x00000400u, 0x00000203u,
    0x00000200u, 0x00000303u, 0x00000300u, 0x00000103u, 0x00000700u, 0x00000407u, 0x00000100u, 0x00000107u, 0x00000700u, 0x00000a08u,
    0x00000203u, 0x00000307u, 0x00000103u, 0x00000b00u, 0x00000303u, 0x00000100u, 0x00000907u, 0x00000100u, 0x00000307u, 0x00000100u,
    0x00001607u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000507u, 0x00000200u, 0x00000103u, 0x00000107u,
    0x00000803u, 0x00000100u, 0x00000303u, 0x00000100u, 0x00000303u, 0x00000200u, 0x00000107u, 0x00000f00u, 0x00000207u, 0x00000203u,
    0x00000200u, 0x00000a08u, 0x00000900u, 0x00000107u, 0x00000603u, 0x00000100u, 0x00000303u, 0x00000100u, 0x00000807u, 0x00000200u,
    0x00000207u, 0x00000200u, 0x00001607u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000507u, 0x00000200u,
    0x00000103u, 0x00000107u, 0x00000703u, 0x00000200u, 0x00000203u, 0x00000200u, 0x00000303u, 0x00000700u, 0x00000303u, 0x00000400u,
    0x00000207u, 0x00000100u, 0x00000307u, 0x00000203u, 0x00000200u, 0x00000a08u, 0x00000100u, 0x00000107u, 0x00000608u, 0x00000a00u,
    0x00000103u, 0x00000107u, 0x00000100u, 0x00000607u, 0x00000300u, 0x00000307u, 0x00000100u, 0x00000407u, 0x00000300u, 0x00000207u,
    0x00000100u, 0x00000107u, 0x00000100u, 0x00000207u, 0x00000300u, 0x00000207u, 0x00000300u, 0x00000307u, 0x00000300u, 0x00000c07u,
    0x00000400u, 0x00000503u, 0x00000300u, 0x00000303u, 0x00000100u, 0x00000403u, 0x00000200u, 0x00000107u, 0x00000600u, 0x00000103u,
    0x00000e00u, 0x00000d08u, 0x00000d00u, 0x00000503u, 0x00000807u, 0x00000100u, 0x00000307u, 0x00000100u, 0x00001707u, 0x00000100u,
    0x00001007u, 0x00000200u, 0x00000103u, 0x00000107u, 0x00000703u, 0x00000100u, 0x00000303u, 0x00000100u, 0x00000403u, 0x00000700u,
    0x00000203u, 0x00000100u, 0x00000307u, 0x00000200u, 0x00000107u, 0x00000200u, 0x00000207u, 0x00000203u, 0x00000200u, 0x00000a08u,
    0x00000800u, 0x00000708u, 0x00000100u, 0x00000107u, 0x00000303u, 0x00000100u, 0x00000807u, 0x00000100u, 0x00000307u, 0x00000100u,
    0x00001707u, 0x00000100u, 0x00000a07u, 0x00000100u, 0x00000507u, 0x00000200u, 0x00000103u, 0x00000107u, 0x00000703u, 0x00000100u,
    0x00000303u, 0x00000100u, 0x00000403u, 0x00000700u, 0x00000203u, 0x00000600u, 0x00000207u, 0x00000100u, 0x00000207u, 0x00000203u,
    0x00000200u, 0x00000a08u, 0x00000100u, 0x00000207u, 0x00000103u, 0x00000c00u, 0x00000403u, 0x00000907u, 0x00000100u, 0x00000307u,
    0x00000100u, 0x00002907u, 0x00000203u, 0x00000107u, 0x00000703u, 0x00000100u, 0x00000303u, 0x00000100u, 0x00000403u, 0x00000107u,
    0x00000500u, 0x00000307u, 0x00000103u, 0x00000708u, 0x00000307u, 0x00000203u, 0x00000200u, 0x00001308u, 0x00000100u, 0x00000607u,
    0x00000100u, 0x00000303u, 0x00000100u, 0x00001207u, 0x00000300u, 0x00001807u, 0x00000100u, 0x00000907u, 0x00000100u, 0x00000107u,
    0x00000200u, 0x00000707u, 0x00000300u, 0x00000103u, 0x00000400u, 0x00000603u, 0x00000100u, 0x00000103u, 0x00000100u, 0x00000803u,
    0x00000600u, 0x00000a08u, 0x00000200u, 0x00000203u, 0x00000d00u, 0x00003007u, 0x00000103u, 0x00000207u, 0x00000703u, 0x00000500u,
    0x00000707u, 0x00000803u, 0x00000100u, 0x00000a08u, 0x00002700u, 0x00000207u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000507u,
    0x00000100u, 0x00001807u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000a07u, 0x00000103u, 0x00000207u, 0x00000903u, 0x00000107u,
    0x00000200u, 0x00000507u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000703u, 0x00000100u, 0x00000a08u, 0x00000200u, 0x00000407u,
    0x00002000u, 0x00000107u, 0x00001700u, 0x00000203u, 0x00000600u, 0x00001408u, 0x00000100u, 0x00000103u, 0x00000100u, 0x00000103u,
    0x00000100u, 0x00000103u, 0x00000400u, 0x00000203u, 0x00000807u, 0x00000100u, 0x00002407u, 0x00000400u, 0x00001403u, 0x00000100u,
    0x00000203u, 0x00000507u, 0x00000b03u, 0x00000100u, 0x00002403u, 0x00000900u, 0x00000103u, 0x00003900u, 0x00002b07u, 0x00001403u,
    0x00000107u, 0x00000a08u, 0x00000600u, 0x00000607u, 0x00000403u, 0x00000407u, 0x00000303u, 0x00000107u, 0x00000303u, 0x00000207u,
    0x00000703u, 0x00000307u, 0x00000403u, 0x00000d07u, 0x00000c03u, 0x00000107u, 0x00000103u, 0x00000a08u, 0x00000403u, 0x00000200u,
    0x00002605u, 0x00000100u, 0x00000105u, 0x00000500u, 0x00000105u, 0x00000200u, 0x00002b06u, 0x00000100u, 0x00000107u, 0x00000306u,
    0x00014907u, 0x00000100u, 0x00000407u, 0x00000200u, 0x00000707u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000407u, 0x00000200u,
    0x00002907u, 0x00000100u, 0x00000407u, 0x00000200u, 0x00002107u, 0x00000100u, 0x00000407u, 0x00000200u, 0x00000707u, 0x00000100u,
    0x00000107u, 0x00000100u, 0x00000407u, 0x00000200u, 0x00000f07u, 0x00000100u, 0x00003907u, 0x00000100u, 0x00000407u, 0x00000200u,
    0x00004307u, 0x00000200u, 0x00000303u, 0x00000900u, 0x00001408u, 0x00000300u, 0x00001007u, 0x00001000u, 0x00005605u, 0x00000200u,
    0x00000606u, 0x00000300u, 0x00026c07u, 0x00000200u, 0x00001107u, 0x00000110u, 0x00001a07u, 0x00000500u, 0x00004b07u, 0x00000300u,
    0x00000308u, 0x00000807u, 0x00000700u, 0x00001207u, 0x00000403u, 0x00000900u, 0x00001307u, 0x00000303u, 0x00000b00u, 0x00001207u,
    0x00000203u, 0x00000c00u, 0x00000d07u, 0x00000100u, 0x00000307u, 0x00000100u, 0x00000203u, 0x00000c00u, 0x00003407u, 0x00002003u,
    0x00000300u, 0x00000107u, 0x00000400u, 0x00000107u, 0x00000103u, 0x00000200u, 0x00000a08u, 0x00000600u, 0x00000a08u, 0x00001100u,
    0x00000303u, 0x00000100u, 0x00000103u, 0x00000a08u, 0x00000600u, 0x00005907u, 0x00000700u, 0x00000507u, 0x00000203u, 0x00002207u,
    0x00000103u, 0x00000107u, 0x00000500u, 0x00004607u, 0x00000a00u, 0x00001f07u, 0x00000100u, 0x00000c03u, 0x00000400u, 0x00000c03u,
    0x00000a00u, 0x00000a08u, 0x00001e07u, 0x00000200u, 0x00000507u, 0x00000b00u, 0x00002c07u, 0x00000400u, 0x00001a07u, 0x00000600u,
    0x00000b08u, 0x00002500u, 0x00001707u, 0x00000503u, 0x00000400u, 0x00003507u, 0x00000a03u, 0x00000100u, 0x00001d03u, 0x00000200u,
    0x00000103u, 0x00000a08u, 0x00000600u, 0x00000a08u, 0x00000d00u, 0x00000107u, 0x00000800u, 0x00001f03u, 0x00003100u, 0x00000503u,
    0x00002f07u, 0x00001103u, 0x00000807u, 0x00000300u, 0x00000a08u, 0x00001100u, 0x00000903u, 0x00000c00u, 0x00000303u, 0x00001e07u,
    0x00000d03u, 0x00000207u, 0x00000a08u, 0x00002c07u, 0x00000e03u, 0x00000c00u, 0x00002407u, 0x00001403u, 0x00000800u, 0x00000a08u,
    0x00000300u, 0x00000307u, 0x00000a08u, 0x00002407u, 0x00000200u, 0x00000906u, 0x00000105u, 0x00000106u, 0x00000500u, 0x00002b05u,
    0x00000200u, 0x00000305u, 0x00001000u, 0x00000303u, 0x00000100u, 0x00001503u, 0x00000407u, 0x00000103u, 0x00000607u, 0x00000103u,
    0x00000207u, 0x00000303u, 0x00000107u, 0x00000500u, 0x00002c06u, 0x00003f07u, 0x00000d06u, 0x00000107u, 0x00002206u, 0x00002507u,
    0x00004003u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000906u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000906u, 0x00000805u,
    0x00000606u, 0x00000200u, 0x00000605u, 0x00000200u, 0x00000806u, 0x00000805u, 0x00000806u, 0x00000805u, 0x00000606u, 0x00000200u,
    0x00000605u, 0x00000200u, 0x00000806u, 0x00000100u, 0x00000105u, 0x00000100u, 0x00000105u, 0x00000100u, 0x00000105u, 0x00000100u,
    0x00000105u, 0x00000806u, 0x00000805u, 0x00000e06u, 0x00000200u, 0x00000806u, 0x00000805u, 0x00000806u, 0x00000805u, 0x00000806u,
    0x00000805u, 0x00000506u, 0x00000100u, 0x00000206u, 0x00000505u, 0x00000100u, 0x00000106u, 0x00000300u, 0x00000306u, 0x00000100u,
    0x00000206u, 0x00000505u, 0x00000300u, 0x00000406u, 0x00000200u, 0x00000206u, 0x00000405u, 0x00000400u, 0x00000806u, 0x00000505u,
    0x00000500u, 0x00000306u, 0x00000100u, 0x00000206u, 0x00000505u, 0x00000300u, 0x00000b10u, 0x00001d00u, 0x00000210u, 0x00000500u,
    0x00000110u, 0x00002f00u, 0x00000110u, 0x00001000u, 0x00000108u, 0x00000107u, 0x00000200u, 0x00000608u, 0x00000500u, 0x00000107u,
    0x00000a08u, 0x00000600u, 0x00000d07u, 0x00003300u, 0x00002103u, 0x00001100u, 0x00000105u, 0x00000400u, 0x00000105u, 0x00000200u,
    0x00000106u, 0x00000305u, 0x00000206u, 0x00000305u, 0x00000106u, 0x00000100u, 0x00000105u, 0x00000300u, 0x00000505u, 0x00000600u,
    0x00000105u, 0x00000100u, 0x00000105u, 0x00000100u, 0x00000105u, 0x00000100u, 0x00000405u, 0x00000100u, 0x00000106u, 0x00000405u,
    0x00000106u, 0x00000407u, 0x00000106u, 0x00000200u, 0x00000206u, 0x00000205u, 0x00000500u, 0x00000105u, 0x00000406u, 0x00000400u,
    0x00000106u, 0x00000100u, 0x00003308u, 0x00000105u, 0x00000106u, 0x00000508u, 0x0002d600u, 0x00003c08u, 0x00004e00u, 0x00001608u,
    0x00027600u, 0x00001e08u, 0x00046c00u, 0x00003005u, 0x00003006u, 0x00000105u, 0x00000106u, 0x00000305u, 0x00000206u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000405u, 0x00000106u, 0x00000105u, 0x00000206u, 0x00000105u,
    0x00000606u, 0x00000207u, 0x00000305u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000206u, 0x00000600u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000303u, 0x00000105u, 0x00000106u,
    0x00000900u, 0x00000108u, 0x00000200u, 0x00002606u, 0x00000100u, 0x00000106u, 0x00000500u, 0x00000106u, 0x00000200u, 0x00003807u,
    0x00000700u, 0x00000107u, 0x00000f00u, 0x00000103u, 0x00001707u, 0x00000900u, 0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u,
    0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u,
    0x00000707u, 0x00000100u, 0x00002003u, 0x00002f00u, 0x00000107u, 0x0001d000u, 0x00000110u, 0x00000400u, 0x00000207u, 0x00000108u,
    0x00001900u, 0x00000908u, 0x00000603u, 0x00000100u, 0x00000507u, 0x00000200u, 0x00000308u, 0x00000207u, 0x00000400u, 0x00005607u,
    0x00000200u, 0x00000203u, 0x00000200u, 0x00000307u, 0x00000100u, 0x00005a07u, 0x00000100u, 0x00000407u, 0x00000500u, 0x00002b07u,
    0x00000100u, 0x00005e07u, 0x00000300u, 0x00000408u, 0x00000a00u, 0x00002007u, 0x00003000u, 0x00001007u, 0x00002000u, 0x00000a08u,
    0x00001e00u, 0x00000808u, 0x00000100u, 0x00000f08u, 0x00002000u, 0x00000a08u, 0x00002700u, 0x00000f08u, 0x00014000u, 0x0019c007u,
    0x00004000u, 0x00568d07u, 0x00004300u, 0x00002e07u, 0x00000200u, 0x00010d07u, 0x00000300u, 0x00001007u, 0x00000a08u, 0x00000207u,
    0x00001400u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000107u, 0x00000403u, 0x00000100u,
    0x00000a03u, 0x00000100u, 0x00000107u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000207u, 0x00000203u, 0x00004607u, 0x00000a08u, 0x00000203u, 0x00002500u, 0x00000907u, 0x00000200u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000306u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000107u, 0x00000806u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000205u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00000106u, 0x00000107u, 0x00000200u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000107u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000306u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000505u, 0x00000106u, 0x00000505u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u,
    0x00000405u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000205u, 0x00000106u, 0x00000200u, 0x00000105u, 0x00000106u, 0x00000100u,
    0x00000106u, 0x00000100u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u, 0x00000106u, 0x00000105u,
    0x00001500u, 0x00000307u, 0x00000105u, 0x00000106u, 0x00000307u, 0x00000106u, 0x00000707u, 0x00000103u, 0x00000307u, 0x00000103u,
    0x00000407u, 0x00000103u, 0x00001707u, 0x00000503u, 0x00000400u, 0x00000103u, 0x00000300u, 0x00000608u, 0x00000a00u, 0x00003407u,
    0x00000c00u, 0x00000203u, 0x00003207u, 0x00001203u, 0x00000a00u, 0x00000a08u, 0x00000600u, 0x00001203u, 0x00000607u, 0x00000300u,
    0x00000107u, 0x00000100u, 0x00000207u, 0x00000103u, 0x00000a08u, 0x00001c07u, 0x00000803u, 0x00000200u, 0x00001707u, 0x00000d03u,
    0x00000c00u, 0x00001d07u, 0x00000300u, 0x00000403u, 0x00002f07u, 0x00000e03u, 0x00000e00u, 0x00000107u, 0x00000a08u, 0x00000600u,
    0x00000507u, 0x00000103u, 0x00000a07u, 0x00000a08u, 0x00000507u, 0x00000100u, 0x00002907u, 0x00000e03u, 0x00000900u, 0x00000307u,
    0x00000103u, 0x00000807u, 0x00000203u, 0x00000200u, 0x00000a08u, 0x00000600u, 0x00001707u, 0x00000300u, 0x00000107u, 0x00000303u,
    0x00003207u, 0x00000103u, 0x00000107u, 0x00000303u, 0x00000207u, 0x00000203u, 0x00000507u, 0x00000203u, 0x00000107u, 0x00000103u,
    0x00000107u, 0x00001800u, 0x00000307u, 0x00000200u, 0x00000b07u, 0x00000503u, 0x00000200u, 0x00000307u, 0x00000203u, 0x00000a00u,
    0x00000607u, 0x00000200u, 0x00000607u, 0x00000200u, 0x00000607u, 0x00000900u, 0x00000707u, 0x00000100u, 0x00000707u, 0x00000100u,
    0x00002b06u, 0x00000100u, 0x00000407u, 0x00000906u, 0x00000107u, 0x00000600u, 0x00005006u, 0x00002307u, 0x00000803u, 0x00000100u,
    0x00000203u, 0x00000200u, 0x00000a08u, 0x00000600u, 0x002ba407u, 0x00000c00u, 0x00001707u, 0x00000400u, 0x00003107u, 0x00210400u,
    0x00016e07u, 0x00000200u, 0x00006a07u, 0x00002600u, 0x00000706u, 0x00000c00u, 0x00000506u, 0x00000500u, 0x00000107u, 0x00000103u,
    0x00000a07u, 0x00000100u, 0x00000d07u, 0x00000100u, 0x00000507u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000207u, 0x00000100u,
    0x00000207u, 0x00000100u, 0x00006c07u, 0x00002100u, 0x00016b07u, 0x00001200u, 0x00004007u, 0x00000200u, 0x00003607u, 0x00002800u,
    0x00000c07u, 0x00000400u, 0x00001003u, 0x00001000u, 0x00001003u, 0x00004000u, 0x00000507u, 0x00000100u, 0x00008707u, 0x00001300u,
    0x00000a08u, 0x00000700u, 0x00001a05u, 0x00000600u, 0x00001a06u, 0x00000b00u, 0x00005907u, 0x00000300u, 0x00000607u, 0x00000200u,
    0x00000607u, 0x00000200u, 0x00000607u, 0x00000200u, 0x00000307u, 0x00002300u, 0x00000c07u, 0x00000100u, 0x00001a07u, 0x00000100u,
    0x00001307u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000f07u, 0x00000200u, 0x00000e07u, 0x00002200u, 0x00007b07u, 0x00000c00u,
    0x00002d08u, 0x00000c00u, 0x00003908u, 0x00001100u, 0x00000208u, 0x00007100u, 0x00000103u, 0x00008200u, 0x00001d07u, 0x00000300u,
    0x00003107u, 0x00000f00u, 0x00000103u, 0x00001b08u, 0x00000400u, 0x00002007u, 0x00000408u, 0x00000900u, 0x00001407u, 0x00000108u,
    0x00000807u, 0x00000108u, 0x00000500u, 0x00002607u, 0x00000503u, 0x00000500u, 0x00001e07u, 0x00000200u, 0x00002407u, 0x00000400u,
    0x00000807u, 0x00000100u, 0x00000508u, 0x00002a00u, 0x00002805u, 0x00002806u, 0x00004e07u, 0x00000200u, 0x00000a08u, 0x00000600u,
    0x00002405u, 0x00000400u, 0x00002406u, 0x00000400u, 0x00002807u, 0x00000800u, 0x00003407u, 0x00000c00u, 0x00000b05u, 0x00000100u,
    0x00000f05u, 0x00000100u, 0x00000705u, 0x00000100u, 0x00000205u, 0x00000100u, 0x00000b06u, 0x00000100u, 0x00000f06u, 0x00000100u,
    0x00000706u, 0x00000100u, 0x00000206u, 0x00000300u, 0x00003407u, 0x00000c00u, 0x00013707u, 0x00000900u, 0x00001607u, 0x00000a00u,
    0x00000807u, 0x00001800u, 0x00000607u, 0x00000100u, 0x00002a07u, 0x00000100u, 0x00000907u, 0x00004500u, 0x00000607u, 0x00000200u,
    0x00000107u, 0x00000100u, 0x00002c07u, 0x00000100u, 0x00000207u, 0x00000300u, 0x00000107u, 0x00000200u, 0x00001707u, 0x00000200u,
    0x00000808u, 0x00001707u, 0x00000200u, 0x00000708u, 0x00001f07u, 0x00000800u, 0x00000908u, 0x00003000u, 0x00001307u, 0x00000100u,
    0x00000207u, 0x00000500u, 0x00000508u, 0x00001607u, 0x00000608u, 0x00000400u, 0x00001a07u, 0x00004600u, 0x00003807u, 0x00000400u,
    0x00000208u, 0x00000207u, 0x00001008u, 0x00000200u, 0x00002e08u, 0x00000107u, 0x00000303u, 0x00000100u, 0x00000203u, 0x00000500u,
    0x00000403u, 0x00000407u, 0x00000100u, 0x00000307u, 0x00000100u, 0x00001d07u, 0x00000200u, 0x00000303u, 0x00000400u, 0x00000103u,
    0x00000908u, 0x00001700u, 0x00001d07u, 0x00000208u, 0x00000100u, 0x00001d07u, 0x00000308u, 0x00002000u, 0x00000807u, 0x00000100u,
    0x00001c07u, 0x00000203u, 0x00000400u, 0x00000508u, 0x00001000u, 0x00003607u, 0x00000a00u, 0x00001607u, 0x00000200u, 0x00000808u,
    0x00001307u, 0x00000500u, 0x00000808u, 0x00001207u, 0x00001700u, 0x00000708u, 0x00005000u, 0x00004907u, 0x00003700u, 0x00003305u,
    0x00000d00u, 0x00003306u, 0x00000700u, 0x00000608u, 0x00002407u, 0x00000403u, 0x00000800u, 0x00000a08u, 0x00000600u, 0x00000a08u,
    0x00000607u, 0x00001605u, 0x00000300u, 0x00000503u, 0x00000100u, 0x00000107u, 0x00001606u, 0x0000da00u, 0x00001f08u, 0x00000100u,
    0x00002a07u, 0x00000100u, 0x00000203u, 0x00000300u, 0x00000207u, 0x00001000u, 0x00000307u, 0x00003700u, 0x00000403u, 0x00001d07u,
    0x00000a08u, 0x00000107u, 0x00000800u, 0x00001607u, 0x00000b03u, 0x00000408u, 0x00001b00u, 0x00001207u, 0x00000403u, 0x00002a00u,
    0x00001507u, 0x00000708u, 0x00001400u, 0x00001707u, 0x00000900u, 0x00000303u, 0x00003507u, 0x00000f03u, 0x00000b00u, 0x00001e08u,
    0x00000103u, 0x00000207u, 0x00000203u, 0x00000107u, 0x00000900u, 0x00000403u, 0x00002d07u, 0x00000b03u, 0x00000700u, 0x00000103u,
    0x00000d00u, 0x00001907u, 0x00000700u, 0x00000a08u, 0x00000600u, 0x00000303u, 0x00002407u, 0x00000e03u, 0x00000100u, 0x00000a08u,
    0x00000400u, 0x00000107u, 0x00000203u, 0x00000107u, 0x00000800u, 0x00002307u, 0x00000103u, 0x00000200u, 0x00000107u, 0x00000900u,
    0x00000303u, 0x00003007u, 0x00000e03u, 0x00000407u, 0x00000400u, 0x00000403u, 0x00000100u, 0x00000203u, 0x00000a08u, 0x00000107u,
    0x00000100u, 0x00000107u, 0x00000400u, 0x00001408u, 0x00000b00u, 0x00001207u, 0x00000100u, 0x00001907u, 0x00000c03u, 0x00000600u,
    0x00000103u, 0x00000207u, 0x00000103u, 0x00003e00u, 0x00000707u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000407u, 0x00000100u,
    0x00000f07u, 0x00000100u, 0x00000a07u, 0x00000700u, 0x00002f07u, 0x00000c03u, 0x00000500u, 0x00000a08u, 0x00000600u, 0x00000403u,
    0x00000100u, 0x00000807u, 0x00000200u, 0x00000207u, 0x00000200u, 0x00001607u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000207u,
    0x00000100u, 0x00000507u, 0x00000100u, 0x00000203u, 0x00000107u, 0x00000703u, 0x00000200u, 0x00000203u, 0x00000200u, 0x00000303u,
    0x00000200u, 0x00000107u, 0x00000600u, 0x00000103u, 0x00000500u, 0x00000507u, 0x00000203u, 0x00000200u, 0x00000703u, 0x00000300u,
    0x00000503u, 0x00000b00u, 0x00000a07u, 0x00000100u, 0x00000107u, 0x00000200u, 0x00000107u, 0x00000100u, 0x00002607u, 0x00000100u,
    0x00000107u, 0x00000903u, 0x00000100u, 0x00000103u, 0x00000200u, 0x00000103u, 0x00000100u, 0x00000403u, 0x00000100u, 0x00000503u,
    0x00000107u, 0x00000103u, 0x00000107u, 0x00000d00u, 0x00000203u, 0x00001d00u, 0x00003507u, 0x00001203u, 0x00000407u, 0x00000500u,
    0x00000a08u, 0x00000400u, 0x00000103u, 0x00000307u, 0x00001e00u, 0x00003007u, 0x00001403u, 0x00000207u, 0x00000100u, 0x00000107u,
    0x00000800u, 0x00000a08u, 0x0000a600u, 0x00002f07u, 0x00000703u, 0x00000200u, 0x00000903u, 0x00001700u, 0x00000407u, 0x00000203u,
    0x00002200u, 0x00003007u, 0x00001103u, 0x00000300u, 0x00000107u, 0x00000b00u, 0x00000a08u, 0x00002600u, 0x00002b07u, 0x00000d03u,
    0x00000107u, 0x00000700u, 0x00000a08u, 0x00000600u, 0x00001408u, 0x00001c00u, 0x00001b07u, 0x00000200u, 0x00000f03u, 0x00000400u,
    0x00000c08u, 0x00000400u, 0x00000707u, 0x0000b900u, 0x00002c07u, 0x00000f03u, 0x00006500u, 0x00002005u, 0x00002006u, 0x00001308u,
    0x00000c00u, 0x00000807u, 0x00000200u, 0x00000107u, 0x00000200u, 0x00000807u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00001807u,
    0x00000603u, 0x00000100u, 0x00000203u, 0x00000200u, 0x00000403u, 0x00000107u, 0x00000103u, 0x00000107u, 0x00000203u, 0x00000c00u,
    0x00000a08u, 0x00004600u, 0x00000807u, 0x00000200u, 0x00002707u, 0x00000703u, 0x00000200u, 0x00000703u, 0x00000107u, 0x00000100u,
    0x00000107u, 0x00000103u, 0x00001b00u, 0x00000107u, 0x00000a03u, 0x00002807u, 0x00000703u, 0x00000107u, 0x00000403u, 0x00000800u,
    0x00000103u, 0x00000800u, 0x00000107u, 0x00000b03u, 0x00002e07u, 0x00001003u, 0x00000300u, 0x00000107u, 0x00001200u, 0x00004907u,
    0x0000c700u, 0x00002107u, 0x00000f00u, 0x00000a08u, 0x00000600u, 0x00000907u, 0x00000100u, 0x00002507u, 0x00000803u, 0x00000100u,
    0x00000803u, 0x00000107u, 0x00000f00u, 0x00001d08u, 0x00000500u, 0x00001e07u, 0x00000200u, 0x00001603u, 0x00000100u, 0x00000e03u,
    0x00004900u, 0x00000707u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00002607u, 0x00000603u, 0x00000300u, 0x00000103u, 0x00000100u,
    0x00000203u, 0x00000100u, 0x00000703u, 0x00000107u, 0x00000103u, 0x00000800u, 0x00000a08u, 0x00000600u, 0x00000607u, 0x00000100u,
    0x00000207u, 0x00000100u, 0x00002007u, 0x00000503u, 0x00000100u, 0x00000203u, 0x00000100u, 0x00000503u, 0x00000107u, 0x00000700u,
    0x00000a08u, 0x00013600u, 0x00001307u, 0x00000403u, 0x00000900u, 0x00000203u, 0x00000107u, 0x00000103u, 0x00000d07u, 0x00000100u,
    0x00002207u, 0x00000703u, 0x00000300u, 0x00000503u, 0x00000d00u, 0x00000a08u, 0x00000103u, 0x00005500u, 0x00000107u, 0x00000f00u,
    0x00001508u, 0x00002b00u, 0x00039a07u, 0x00006600u, 0x00006f08u, 0x00001100u, 0x0000c407u, 0x000a4c00u, 0x00006107u, 0x00000f00u,
    0x00043007u, 0x00001000u, 0x00000103u, 0x00000607u, 0x00000f03u, 0x00000a00u, 0x000f9b07u, 0x00000500u, 0x00024707u, 0x001ab900u,
    0x00001e07u, 0x00001203u, 0x00000a08u, 0x0006c600u, 0x00023907u, 0x00000700u, 0x00001f07u, 0x00000100u, 0x00000a08u, 0x00000600u,
    0x00004f07u, 0x00000100u, 0x00000a08u, 0x00000600u, 0x00001e07u, 0x00000200u, 0x00000503u, 0x00000b00u, 0x00003007u, 0x00000703u,
    0x00000900u, 0x00000407u, 0x00000c00u, 0x00000a08u, 0x00000100u, 0x00000708u, 0x00000100u, 0x00001507u, 0x00000500u, 0x00001307u,
    0x0001b000u, 0x00002d07u, 0x00000300u, 0x00000a08u, 0x0000c600u, 0x00002005u, 0x00002006u, 0x00001708u, 0x00006900u, 0x00004b07u,
    0x00000400u, 0x00000103u, 0x00000107u, 0x00003703u, 0x00000700u, 0x00000403u, 0x00000d07u, 0x00004000u, 0x00000207u, 0x00000100u,
    0x00000107u, 0x00000103u, 0x00000b00u, 0x00000203u, 0x00000e00u, 0x0017f807u, 0x00000800u, 0x0004d607u, 0x00002900u, 0x00000a07u,
    0x0022e700u, 0x00000407u, 0x00000100u, 0x00000707u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00012307u, 0x00000f00u, 0x00000107u,
    0x00001d00u, 0x00000307u, 0x00000200u, 0x00000107u, 0x00000e00u, 0x00000407u, 0x00000800u, 0x00018c07u, 0x00090400u, 0x00006b07u,
    0x00000500u, 0x00000d07u, 0x00000300u, 0x00000907u, 0x00000700u, 0x00000a07u, 0x00000300u, 0x00000203u, 0x00105100u, 0x00000a08u,
    0x00020600u, 0x00002e03u, 0x00000200u, 0x00001703u, 0x00021e00u, 0x00000503u, 0x00000300u, 0x00000603u, 0x00000800u, 0x00000803u,
    0x00000200u, 0x00000703u, 0x00001e00u, 0x00000403u, 0x00009400u, 0x00000303u, 0x00007b00u, 0x00001408u, 0x00000c00u, 0x00001408u,
    0x00006c00u, 0x00001908u, 0x00008700u, 0x00001a05u, 0x00001a06u, 0x00001a05u, 0x00000706u, 0x00000100u, 0x00001206u, 0x00001a05u,
    0x00001a06u, 0x00000105u, 0x00000100u, 0x00000205u, 0x00000200u, 0x00000105u, 0x00000200u, 0x00000205u, 0x00000200u, 0x00000405u,
    0x00000100u, 0x00000805u, 0x00000406u, 0x00000100u, 0x00000106u, 0x00000100u, 0x00000706u, 0x00000100u, 0x00000b06u, 0x00001a05u,
    0x00001a06u, 0x00000205u, 0x00000100u, 0x00000405u, 0x00000200u, 0x00000805u, 0x00000100u, 0x00000705u, 0x00000100u, 0x00001a06u,
    0x00000205u, 0x00000100u, 0x00000405u, 0x00000100u, 0x00000505u, 0x00000100u, 0x00000105u, 0x00000300u, 0x00000705u, 0x00000100u,
    0x00001a06u, 0x00001a05u, 0x00001a06u, 0x00001a05u, 0x00001a06u, 0x00001a05u, 0x00001a06u, 0x00001a05u, 0x00001a06u, 0x00001a05u,
    0x00001a06u, 0x00001a05u, 0x00001c06u, 0x00000200u, 0x00001905u, 0x00000100u, 0x00001906u, 0x00000100u, 0x00000606u, 0x00001905u,
    0x00000100u, 0x00001906u, 0x00000100u, 0x00000606u, 0x00001905u, 0x00000100u, 0x00001906u, 0x00000100u, 0x00000606u, 0x00001905u,
    0x00000100u, 0x00001906u, 0x00000100u, 0x00000606u, 0x00001905u, 0x00000100u, 0x00001906u, 0x00000100u, 0x00000606u, 0x00000105u,
    0x00000106u, 0x00000200u, 0x00003208u, 0x00020000u, 0x00003703u, 0x00000400u, 0x00003203u, 0x00000800u, 0x00000103u, 0x00000e00u,
    0x00000103u, 0x00001600u, 0x00000503u, 0x00000100u, 0x00000f03u, 0x00045000u, 0x00000a06u, 0x00000107u, 0x00001406u, 0x00000600u,
    0x00000606u, 0x0000d500u, 0x00000703u, 0x00000100u, 0x00001103u, 0x00000200u, 0x00000703u, 0x00000100u, 0x00000203u, 0x00000100u,
    0x00000503u, 0x00000500u, 0x00003e07u, 0x00002100u, 0x00000103u, 0x00007000u, 0x00002d07u, 0x00000300u, 0x00000703u, 0x00000707u,
    0x00000200u, 0x00000a08u, 0x00000400u, 0x00000107u, 0x00014100u, 0x00001e07u, 0x00000103u, 0x00001100u, 0x00002c07u, 0x00000403u,
    0x00000a08u, 0x0001d600u, 0x00001c07u, 0x00000403u, 0x00000a08u, 0x0000d600u, 0x00001e07u, 0x00000203u, 0x00000107u, 0x00000a08u,
    0x0001e500u, 0x00000707u, 0x00000100u, 0x00000407u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000f07u, 0x00000100u, 0x0000c507u,
    0x00000200u, 0x00000908u, 0x00000703u, 0x00002900u, 0x00002205u, 0x00002206u, 0x00000703u, 0x00000107u, 0x00000400u, 0x00000a08u,
    0x00031700u, 0x00003b08u, 0x00000100u, 0x00000308u, 0x00000100u, 0x00000408u, 0x00004c00u, 0x00002d08u, 0x00000100u, 0x00000f08u,
    0x0000c200u, 0x00000407u, 0x00000100u, 0x00001b07u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000107u, 0x00000200u, 0x00000107u,
    0x00000100u, 0x00000a07u, 0x00000100u, 0x00000407u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00000600u, 0x00000107u,
    0x00000400u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000307u, 0x00000100u, 0x00000207u,
    0x00000100u, 0x00000107u, 0x00000200u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000107u,
    0x00000100u, 0x00000107u, 0x00000100u, 0x00000207u, 0x00000100u, 0x00000107u, 0x00000200u, 0x00000407u, 0x00000100u, 0x00000707u,
    0x00000100u, 0x00000407u, 0x00000100u, 0x00000407u, 0x00000100u, 0x00000107u, 0x00000100u, 0x00000a07u, 0x00000100u, 0x00001107u,
    0x00000500u, 0x00000307u, 0x00000100u, 0x00000507u, 0x00000100u, 0x00001107u, 0x00024400u, 0x00000d08u, 0x000ae300u, 0x00000a08u,
    0x00040600u, 0x00a6e007u, 0x00002000u, 0x00103a07u, 0x00000600u, 0x0000de07u, 0x00000200u, 0x00168207u, 0x00000e00u, 0x001d3107u,
    0x00000f00u, 0x00026e07u, 0x0009a200u, 0x00021e07u, 0x0005e200u, 0x00134b07u, 0x00000500u, 0x00106007u, 0x0add5000u, 0x0000f003u,
    0x02fe1000u
};

typedef struct { uint32_t id; const uint8_t *bytes; uint32_t len; } NltPieceRef;
static int nlt_piece_cmp(const void *a, const void *b) {
    const NltPieceRef *x = (const NltPieceRef *)a, *y = (const NltPieceRef *)b;
    uint32_t m = x->len < y->len ? x->len : y->len;
    int c = m ? memcmp(x->bytes, y->bytes, m) : 0;
    if (c != 0) return c;
    if (x->len != y->len) return x->len < y->len ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

typedef struct { uint32_t a, b, ab, rank; } NltMerge;
static int nlt_merge_cmp(const void *pa, const void *pb) {
    const NltMerge *x = (const NltMerge *)pa, *y = (const NltMerge *)pb;
    if (x->a != y->a) return x->a < y->a ? -1 : 1;
    if (x->b != y->b) return x->b < y->b ? -1 : 1;
    return x->rank < y->rank ? -1 : x->rank > y->rank ? 1 : 0;
}

static int nlt1_build_from_tokenizer_json(const cJSON *tj, ByteBuf *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof *out);
    const cJSON *mdl = cJSON_GetObjectItemCaseSensitive(tj, "model");
    const cJSON *vocab = cJSON_IsObject(mdl) ? cJSON_GetObjectItemCaseSensitive(mdl, "vocab") : NULL;
    const cJSON *added = cJSON_GetObjectItemCaseSensitive(tj, "added_tokens");
    const cJSON *merges = cJSON_IsObject(mdl) ? cJSON_GetObjectItemCaseSensitive(mdl, "merges") : NULL;
    if (!cJSON_IsObject(vocab) || !cJSON_IsArray(added) || !cJSON_IsArray(merges)) {
        set_err(err, err_cap, "Nemotron tokenizer.json is missing model.vocab, added_tokens, or merges.");
        return -1;
    }
    const cJSON *norm = cJSON_GetObjectItemCaseSensitive(tj, "normalizer");
    if (norm && !cJSON_IsNull(norm)) {
        set_err(err, err_cap, "Unsupported Nemotron tokenizer normalizer (expected null).");
        return -1;
    }
    if (!j_bool(mdl, "ignore_merges", 0) || cJSON_GetArraySize(added) != 1000) {
        set_err(err, err_cap, "Unsupported Nemotron tokenizer settings (expected ignore_merges=true and 1000 added_tokens).");
        return -1;
    }
    size_t n_vocab = 0;
    for (cJSON *it = vocab->child; it; it = it->next) n_vocab++;
    if (n_vocab != 131072u) {
        set_err(err, err_cap, "Nemotron tokenizer vocab size is %zu (expected 131072).", n_vocab);
        return -1;
    }

    uint8_t **pieces = (uint8_t **)calloc(131072u, sizeof(uint8_t *));
    uint32_t *plen   = (uint32_t *)calloc(131072u, sizeof(uint32_t));
    uint32_t *offs   = (uint32_t *)malloc(131073u * sizeof(uint32_t));
    NltPieceRef *ord = (NltPieceRef *)malloc(131072u * sizeof(NltPieceRef));
    StrIdMap smap;
    if (!pieces || !plen || !offs || !ord || smap_init(&smap, 131072u) != 0) {
        free(pieces); free(plen); free(offs); free(ord);
        set_err(err, err_cap, "Out of memory compiling NLT1 tokenizer.");
        return -1;
    }

    int16_t u2b[324];
    init_gpt2_u2b(u2b);
    uint8_t scratch[65536];
    int ok = 1;
    for (cJSON *it = vocab->child; it; it = it->next) {
        if (!it->string || !cJSON_IsNumber(it)) { ok = 0; break; }
        long long id = llround(it->valuedouble);
        if (id < 0 || id >= 131072) { ok = 0; break; }
        smap_put(&smap, it->string, (uint32_t)id);
        size_t dl = decode_gpt2_token(it->string, u2b, scratch, sizeof scratch);
        pieces[id] = dl ? (uint8_t *)malloc(dl) : NULL;
        if (dl && !pieces[id]) { ok = 0; break; }
        if (dl) memcpy(pieces[id], scratch, dl);
        plen[id] = (uint32_t)dl;
    }
    if (ok) {
        const cJSON *a = cJSON_IsArray(added) ? added->child : NULL;
        for (int i = 0; i < 1000; i++, a = a ? a->next : NULL) {
            int id = j_int(a, "id", -1);
            const char *content = j_str(a, "content", "");
            int spec = j_bool(a, "special", 0);
            int want_spec = (i < 12 || i > 17);
            size_t cl = strlen(content);
            if (id != i || spec != want_spec || cl != plen[i] ||
                (cl > 0 && memcmp(content, pieces[i], cl) != 0)) {
                set_err(err, err_cap, "Unsupported Nemotron added_tokens entry %d.", i);
                ok = 0;
                break;
            }
        }
    }

    int n_raw_merges = cJSON_GetArraySize(merges);
    NltMerge *marr = ok ? (NltMerge *)malloc((size_t)(n_raw_merges > 0 ? n_raw_merges : 1) * sizeof(NltMerge)) : NULL;
    uint32_t n_m = 0;
    if (ok && !marr) { ok = 0; set_err(err, err_cap, "Out of memory collecting NLT1 merges."); }
    if (ok) {
        char comb[4096];
        int r = 0;
        for (const cJSON *mg = cJSON_IsArray(merges) ? merges->child : NULL; mg; mg = mg->next, r++) {
            const char *sa = NULL, *sb = NULL;
            size_t la = 0, lb = 0;
            if (cJSON_IsString(mg) && mg->valuestring) {
                const char *sp = strchr(mg->valuestring, ' ');
                if (!sp) continue;
                sa = mg->valuestring; la = (size_t)(sp - sa);
                sb = sp + 1; lb = strlen(sb);
            } else if (cJSON_IsArray(mg) && mg->child && mg->child->next && !mg->child->next->next) {
                const cJSON *ma = mg->child;
                const cJSON *mb = mg->child->next;
                if (!cJSON_IsString(ma) || !cJSON_IsString(mb)) continue;
                sa = ma->valuestring; la = strlen(sa);
                sb = mb->valuestring; lb = strlen(sb);
            } else {
                continue;
            }
            if (la + lb >= sizeof comb) continue;
            memcpy(comb, sa, la);
            memcpy(comb + la, sb, lb);
            uint32_t ida = 0, idb = 0, idab = 0;
            if (smap_get(&smap, sa, la, &ida) && smap_get(&smap, sb, lb, &idb) &&
                smap_get(&smap, comb, la + lb, &idab)) {
                marr[n_m].a = ida;
                marr[n_m].b = idb;
                marr[n_m].ab = idab;
                marr[n_m].rank = (uint32_t)r;
                n_m++;
            }
        }
        qsort(marr, n_m, sizeof(NltMerge), nlt_merge_cmp);

        offs[0] = 0;
        for (uint32_t i = 0; i < 131072u; i++) {
            offs[i + 1] = offs[i] + plen[i];
            ord[i].id = i;
            ord[i].bytes = pieces[i];
            ord[i].len = plen[i];
        }
        qsort(ord, 131072u, sizeof(NltPieceRef), nlt_piece_cmp);

        uint32_t pool_bytes = offs[131072u];
        uint32_t hdr[4];
        memcpy(&hdr[0], "NLT1", 4);
        hdr[1] = 131072u;
        hdr[2] = pool_bytes;
        hdr[3] = n_m;
        if (bb_append(out, hdr, sizeof hdr) != 0) ok = 0;

        /* Decompress 0x110000 Unicode class table */
        if (ok) {
            uint8_t *cls = (uint8_t *)malloc(0x110000u);
            if (!cls) { ok = 0; }
            else {
                size_t pos = 0;
                for (size_t i = 0; i < sizeof(NLT1_CLASS_RUNS) / sizeof(NLT1_CLASS_RUNS[0]); i++) {
                    uint32_t run = NLT1_CLASS_RUNS[i];
                    uint32_t cnt = run >> 8;
                    uint8_t val = (uint8_t)(run & 0xFFu);
                    if (pos + cnt > 0x110000u) { ok = 0; break; }
                    memset(cls + pos, val, cnt);
                    pos += cnt;
                }
                if (ok && pos != 0x110000u) ok = 0;
                if (ok && bb_append(out, cls, 0x110000u) != 0) ok = 0;
                free(cls);
            }
        }
        if (ok && bb_append(out, offs, 131073u * 4u) != 0) ok = 0;
        if (ok) {
            uint32_t *ord_ids = (uint32_t *)malloc(131072u * sizeof(uint32_t));
            if (!ord_ids) ok = 0;
            else {
                for (uint32_t i = 0; i < 131072u; i++) ord_ids[i] = ord[i].id;
                if (bb_append(out, ord_ids, 131072u * 4u) != 0) ok = 0;
                free(ord_ids);
            }
        }
        for (uint32_t i = 0; i < 131072u && ok; i++) {
            if (plen[i] > 0 && bb_append(out, pieces[i], plen[i]) != 0) ok = 0;
        }
        if (ok && n_m > 0 && bb_append(out, marr, (size_t)n_m * sizeof(NltMerge)) != 0) ok = 0;
        if (!ok && (!err || !err[0])) set_err(err, err_cap, "Out of memory encoding NLT1 tokenizer.");
    }

    free(marr);
    for (uint32_t i = 0; i < 131072u; i++) free(pieces[i]);
    free(pieces); free(plen); free(offs); free(ord);
    smap_free(&smap);
    if (!ok) { free(out->data); memset(out, 0, sizeof *out); return -1; }
    return 0;
}

typedef struct {
    FILE *f;
    char part_path[1200];
    uint64_t pos;
    uint64_t tok_size;
    uint32_t tok_crc;
    uint64_t weight_bytes;
    uint32_t count;
    uint8_t *entries;
    uint32_t cap_entries;
    char rev[40];
} TpV4Writer;

static void tpv4_put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void tpv4_put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static int tpv4_open(TpV4Writer *w, const char *out_path, const char *rev40, char *err, size_t err_cap) {
    memset(w, 0, sizeof *w);
    if (snprintf(w->part_path, sizeof w->part_path, "%s.part", out_path) >= (int)sizeof w->part_path) {
        set_err(err, err_cap, "Output path is too long.");
        return -1;
    }
    memcpy(w->rev, rev40, 40);
    w->f = fopen_utf8(w->part_path, "wb");
    if (!w->f) {
        set_err(err, err_cap, "Failed to create '%s': %s.", w->part_path, strerror(errno));
        return -1;
    }
    uint8_t z[NL_TP_HEADER_SIZE];
    memset(z, 0, sizeof z);
    if (fwrite(z, 1, sizeof z, w->f) != sizeof z) {
        fclose(w->f); w->f = NULL; remove_utf8(w->part_path);
        set_err(err, err_cap, "Failed to write v4 header space.");
        return -1;
    }
    w->pos = NL_TP_HEADER_SIZE;
    w->cap_entries = NL_EXPECTED_COUNT;
    w->entries = (uint8_t *)malloc((size_t)w->cap_entries * NL_TP_ENTRY_SIZE);
    if (!w->entries) {
        fclose(w->f); w->f = NULL; remove_utf8(w->part_path);
        set_err(err, err_cap, "Out of memory allocating v4 directory.");
        return -1;
    }
    return 0;
}

static void tpv4_abort(TpV4Writer *w) {
    if (w->f) { fclose(w->f); w->f = NULL; }
    remove_utf8(w->part_path);
    free(w->entries);
    w->entries = NULL;
}

static int tpv4_align64(TpV4Writer *w, char *err, size_t err_cap) {
    uint64_t rem = w->pos & 63ull;
    if (!rem) return 0;
    uint8_t z[64];
    memset(z, 0, sizeof z);
    size_t pad = (size_t)(64ull - rem);
    if (fwrite(z, 1, pad, w->f) != pad) {
        set_err(err, err_cap, "Write failed aligning v4 payload.");
        return -1;
    }
    w->pos += pad;
    return 0;
}

static int tpv4_write_tokenizer(TpV4Writer *w, const uint8_t *blob, size_t nbytes, char *err, size_t err_cap) {
    if (!blob || nbytes == 0 || nbytes > (128u << 20)) {
        set_err(err, err_cap, "Invalid NLT1 tokenizer size.");
        return -1;
    }
    if (fwrite(blob, 1, nbytes, w->f) != nbytes) {
        set_err(err, err_cap, "Write failed writing NLT1 tokenizer.");
        return -1;
    }
    w->pos += nbytes;
    w->tok_size = (uint64_t)nbytes;
    w->tok_crc = conv_crc32_update(0, blob, nbytes);
    return 0;
}

static int tpv4_add_tensor(TpV4Writer *w, const char *name, uint32_t dtype,
                           uint32_t ndim, const uint32_t shape[4],
                           const uint8_t *data, uint64_t nbytes, char *err, size_t err_cap) {
    size_t nl = strlen(name);
    if (nl == 0 || nl >= 192 || w->count >= w->cap_entries || ndim > 4) {
        set_err(err, err_cap, "Invalid v4 tensor entry '%s'.", name);
        return -1;
    }
    if (tpv4_align64(w, err, err_cap) != 0) return -1;
    uint64_t start = w->pos;
    uint32_t crc = 0;
    uint64_t rem = nbytes;
    const uint8_t *p = data;
    while (rem > 0) {
        size_t chunk = rem > (4u << 20) ? (4u << 20) : (size_t)rem;
        if (fwrite(p, 1, chunk, w->f) != chunk) {
            set_err(err, err_cap, "Write failed emitting v4 tensor '%s'.", name);
            return -1;
        }
        crc = conv_crc32_update(crc, p, chunk);
        p += chunk;
        rem -= chunk;
    }
    w->pos += nbytes;
    w->weight_bytes += nbytes;

    uint8_t *e = w->entries + (size_t)w->count * NL_TP_ENTRY_SIZE;
    memset(e, 0, NL_TP_ENTRY_SIZE);
    memcpy(e, name, nl);
    tpv4_put_u32(e + 192, dtype);
    tpv4_put_u32(e + 196, ndim);
    for (uint32_t d = 0; d < 4; d++) tpv4_put_u32(e + 200 + d * 4, d < ndim ? shape[d] : 0u);
    tpv4_put_u64(e + 216, start);
    tpv4_put_u64(e + 224, nbytes);
    tpv4_put_u32(e + 232, crc);
    w->count++;
    return 0;
}

static int tpv4_finish(TpV4Writer *w, const char *out_path, char *err, size_t err_cap) {
    if (w->count != NL_EXPECTED_COUNT || w->weight_bytes != NL_EXPECTED_PAYLOAD) {
        set_err(err, err_cap, "Incomplete Nemotron v4 payload (%u/%u tensors, %" PRIu64 "/%" PRIu64 " bytes).",
                w->count, NL_EXPECTED_COUNT, w->weight_bytes, NL_EXPECTED_PAYLOAD);
        return -1;
    }
    if (tpv4_align64(w, err, err_cap) != 0) return -1;
    uint64_t dir_off = w->pos;
    size_t dir_bytes = (size_t)w->count * NL_TP_ENTRY_SIZE;
    if (fwrite(w->entries, 1, dir_bytes, w->f) != dir_bytes) {
        set_err(err, err_cap, "Failed to write v4 tensor directory.");
        return -1;
    }
    w->pos += dir_bytes;
    uint64_t file_len = w->pos;
    uint32_t dir_crc = conv_crc32_update(0, w->entries, dir_bytes);

    uint8_t hdr[NL_TP_HEADER_SIZE];
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr + 0, "VKLLM001", 8);
    tpv4_put_u32(hdr + 8,  4u);                 /* version = 4 */
    tpv4_put_u32(hdr + 12, 1u);                 /* family = TP_LIGHTNING */
    tpv4_put_u32(hdr + 16, w->count);           /* tensor count */
    tpv4_put_u32(hdr + 20, NL_TP_ENTRY_SIZE);   /* entry size = 256 */
    tpv4_put_u32(hdr + 24, w->tok_crc);
    tpv4_put_u32(hdr + 28, dir_crc);
    tpv4_put_u64(hdr + 32, w->tok_size);
    tpv4_put_u64(hdr + 40, dir_off);
    tpv4_put_u64(hdr + 48, file_len);
    tpv4_put_u64(hdr + 56, w->weight_bytes);
    memcpy(hdr + 64, w->rev, 40);

    if (fseek64(w->f, 0, SEEK_SET) != 0 || fwrite(hdr, 1, sizeof hdr, w->f) != sizeof hdr) {
        set_err(err, err_cap, "Failed to write v4 header.");
        return -1;
    }
    if (fflush(w->f) != 0 || fclose(w->f) != 0) {
        w->f = NULL;
        set_err(err, err_cap, "Failed to flush/close '%s'.", w->part_path);
        return -1;
    }
    w->f = NULL;
    free(w->entries);
    w->entries = NULL;
    if (atomic_rename_utf8(w->part_path, out_path) != 0) {
        remove_utf8(w->part_path);
        set_err(err, err_cap, "Failed to rename '%s' -> '%s'.", w->part_path, out_path);
        return -1;
    }
    return 0;
}

static const float NL_E2M1[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
static float NL_E4M3_POS[127];
static int NL_E4M3_READY = 0;

static void nl_init_e4m3(void) {
    if (NL_E4M3_READY) return;
    for (int i = 0; i < 127; i++) {
        NL_E4M3_POS[i] = (i < 8) ? ldexpf((float)i, -9) : ldexpf((float)(8 + (i & 7)), (i >> 3) - 10);
    }
    NL_E4M3_READY = 1;
}

static inline uint8_t nl_f32_to_e4m3(float v, float inv_scale) {
    float mag = fabsf(v) * inv_scale;
    if (mag > 448.0f) mag = 448.0f;
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        float border = 0.5f * (NL_E4M3_POS[mid] + NL_E4M3_POS[mid + 1]);
        if (mag > border || (mag == border && (mid & 1) != 0)) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t)((v < 0.0f ? 0x80u : 0u) | (uint32_t)lo);
}

static inline uint8_t nl_f32_to_e4m3_scale(float target) {
    if (!(target > 0.0f)) return 1u;
    int lo = 1, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (NL_E4M3_POS[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 1 && fabsf(NL_E4M3_POS[lo - 1] - target) < fabsf(NL_E4M3_POS[lo] - target)) lo--;
    return (uint8_t)lo;
}

static inline uint16_t nl_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t hi = u >> 16;
    uint32_t lo = u & 0xFFFFu;
    if (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))) hi++;
    return (uint16_t)hi;
}

static void nl_decode_f32(const StTensor *t, float *dst, size_t n) {
    if (t->dtype == ST_F32) {
        memcpy(dst, t->data, n * 4);
    } else if (t->dtype == ST_BF16) {
        const uint16_t *s = (const uint16_t *)t->data;
        for (size_t i = 0; i < n; i++) dst[i] = conv_bf16_to_f32(s[i]);
    } else if (t->dtype == ST_F16) {
        const uint16_t *s = (const uint16_t *)t->data;
        for (size_t i = 0; i < n; i++) dst[i] = conv_f16_to_f32(s[i]);
    }
}

typedef struct {
    const float *src;
    int rows, cols;
    float global_scale;
    uint8_t *packed;
    uint8_t *blocks;
} NlNvfp4Ctx;

static void nl_nvfp4_worker(void *vctx, int task, int thread) {
    (void)thread;
    const NlNvfp4Ctx *c = (const NlNvfp4Ctx *)vctx;
    int r0 = task * 16;
    int r1 = r0 + 16;
    if (r1 > c->rows) r1 = c->rows;
    int nb = c->cols / 16;
    float inv6g = 1.0f / (6.0f * c->global_scale);
    for (int r = r0; r < r1; r++) {
        const float *row = c->src + (size_t)r * (size_t)c->cols;
        uint8_t *pout = c->packed + (size_t)r * (size_t)(c->cols / 2);
        uint8_t *bout = c->blocks + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            const float *x = row + (size_t)b * 16;
            float amax = 0.0f;
            for (int j = 0; j < 16; j++) {
                float a = fabsf(x[j]);
                if (a > amax) amax = a;
            }
            uint8_t sc_code = amax == 0.0f ? 1u : nl_f32_to_e4m3_scale(amax * inv6g);
            bout[b] = sc_code;
            float dec = NL_E4M3_POS[sc_code] * c->global_scale;
            float inv_d = dec > 0.0f ? (1.0f / dec) : 0.0f;
            for (int j = 0; j < 16; j += 2) {
                float v0 = x[j], v1 = x[j + 1];
                float m0 = fabsf(v0) * inv_d, m1 = fabsf(v1) * inv_d;
                uint8_t i0 = 0, i1 = 0;
                float best0 = fabsf(m0 - NL_E2M1[0]), best1 = fabsf(m1 - NL_E2M1[0]);
                for (uint8_t k = 1; k < 8; k++) {
                    float d0 = fabsf(m0 - NL_E2M1[k]); if (d0 < best0) { best0 = d0; i0 = k; }
                    float d1 = fabsf(m1 - NL_E2M1[k]); if (d1 < best1) { best1 = d1; i1 = k; }
                }
                if (v0 < 0.0f) i0 |= 8u;
                if (v1 < 0.0f) i1 |= 8u;
                pout[b * 8 + j / 2] = (uint8_t)(i0 | (i1 << 4));
            }
        }
    }
}

static int preflight_nemotron_h_cfg(const cJSON *cfg, int *is_cascade_out, char *err, size_t err_cap) {
    const char *pat = j_str(cfg, "hybrid_override_pattern", "");
    int is_lightning = !strcmp(pat, NL_LIGHTNING_PAT);
    int is_cascade   = !strcmp(pat, NL_CASCADE_PAT);
    if (!is_lightning && !is_cascade) {
        set_err(err, err_cap, "Unsupported nemotron_h hybrid_override_pattern '%s'.", pat);
        return -1;
    }
    if (j_int(cfg, "hidden_size", 0) != 2688 ||
        j_int(cfg, "num_hidden_layers", 0) != 52 ||
        j_int(cfg, "vocab_size", 0) != 131072 ||
        j_int(cfg, "n_routed_experts", 0) != 128 ||
        j_int(cfg, "num_experts_per_tok", 0) != 6 ||
        j_int(cfg, "moe_intermediate_size", 0) != 1856 ||
        j_int(cfg, "moe_shared_expert_intermediate_size", 0) != 3712 ||
        j_int(cfg, "mamba_num_heads", 0) != 64 ||
        j_int(cfg, "mamba_head_dim", 0) != 64 ||
        j_int(cfg, "ssm_state_size", 0) != 128 ||
        j_int(cfg, "conv_kernel", 0) != 4 ||
        j_int(cfg, "n_groups", 0) != 8 ||
        j_int(cfg, "num_attention_heads", 0) != 32 ||
        j_int(cfg, "num_key_value_heads", 0) != 2 ||
        j_int(cfg, "head_dim", 0) != 128 ||
        strcmp(j_str(cfg, "mlp_hidden_act", ""), "relu2") != 0) {
        set_err(err, err_cap, "Unsupported nemotron_h dimensions (expected Nemotron 3.5 Lightning / Cascade-3 30B-A3B layout).");
        return -1;
    }
    const cJSON *qcfg = cJSON_GetObjectItemCaseSensitive(cfg, "quantization_config");
    if (is_cascade_out) *is_cascade_out = (is_cascade && !cJSON_IsObject(qcfg)) ? 1 : 0;
    return 0;
}

static const StTensor *nl_find_tensor(const StIndex *st, const StrIdMap *map, const char *name, char *err, size_t err_cap) {
    uint32_t idx = 0;
    if (!smap_get(map, name, strlen(name), &idx) || idx >= (uint32_t)st->n_tensors) {
        set_err(err, err_cap, "Missing required Nemotron tensor '%s'.", name);
        return NULL;
    }
    return &st->tensors[idx];
}

static int nl_emit_logical(TpV4Writer *w, const StIndex *st, const StrIdMap *map,
                           const char *name, const char *mode,
                           uint32_t ndim, const uint32_t shape[4], int prequant,
                           int max_threads, char *err, size_t err_cap) {
    uint64_t numel = 1;
    for (uint32_t d = 0; d < ndim; d++) numel *= shape[d];

    if (!strcmp(mode, "BF16") || !strcmp(mode, "F32")) {
        const StTensor *t = nl_find_tensor(st, map, name, err, err_cap);
        if (!t) return -1;
        uint32_t want_dt = !strcmp(mode, "BF16") ? NL_TP_DTYPE_BF16 : NL_TP_DTYPE_F32;
        if ((want_dt == NL_TP_DTYPE_BF16 && t->dtype == ST_BF16 && t->nbytes == numel * 2) ||
            (want_dt == NL_TP_DTYPE_F32  && t->dtype == ST_F32  && t->nbytes == numel * 4)) {
            return tpv4_add_tensor(w, name, want_dt, ndim, shape, t->data, t->nbytes, err, err_cap);
        }
        float *fbuf = (float *)malloc((size_t)numel * sizeof(float));
        if (!fbuf) { set_err(err, err_cap, "Out of memory converting '%s'.", name); return -1; }
        nl_decode_f32(t, fbuf, (size_t)numel);
        int rc;
        if (want_dt == NL_TP_DTYPE_F32) {
            rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_F32, ndim, shape, (const uint8_t *)fbuf, numel * 4, err, err_cap);
        } else {
            uint16_t *bbuf = (uint16_t *)malloc((size_t)numel * 2);
            if (!bbuf) { free(fbuf); set_err(err, err_cap, "Out of memory converting '%s' to BF16.", name); return -1; }
            for (size_t i = 0; i < (size_t)numel; i++) bbuf[i] = nl_f32_to_bf16(fbuf[i]);
            rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_BF16, ndim, shape, (const uint8_t *)bbuf, numel * 2, err, err_cap);
            free(bbuf);
        }
        free(fbuf);
        return rc;
    }

    if (!strcmp(mode, "k") || !strcmp(mode, "v")) {
        const StTensor *t = nl_find_tensor(st, map, name, err, err_cap);
        if (!t) return -1;
        char sc_name[224];
        size_t base_l = strlen(name) - 6; /* strip "weight" */
        snprintf(sc_name, sizeof sc_name, "%.*s%s_scale", (int)base_l, name, mode);
        uint32_t sh1[4] = { 1, 0, 0, 0 };
        if (prequant) {
            const StTensor *ts = nl_find_tensor(st, map, sc_name, err, err_cap);
            if (!ts || t->dtype != ST_BF16 || ts->dtype != ST_F32 || t->nbytes != numel * 2 || ts->nbytes != 4) {
                set_err(err, err_cap, "Invalid pre-quantized K/V tensor or scale for '%s'.", name);
                return -1;
            }
            if (tpv4_add_tensor(w, name, NL_TP_DTYPE_BF16, ndim, shape, t->data, t->nbytes, err, err_cap) != 0) return -1;
            return tpv4_add_tensor(w, sc_name, NL_TP_DTYPE_F32, 1, sh1, ts->data, 4, err, err_cap);
        }
        float *fbuf = (float *)malloc((size_t)numel * sizeof(float));
        if (!fbuf) { set_err(err, err_cap, "Out of memory computing KV scale for '%s'.", name); return -1; }
        nl_decode_f32(t, fbuf, (size_t)numel);
        uint32_t rows = shape[0], cols = shape[1];
        float max_l2 = 0.0f;
        for (uint32_t r = 0; r < rows; r++) {
            double ss = 0.0;
            const float *rp = fbuf + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) ss += (double)rp[c] * (double)rp[c];
            float l2 = (float)sqrt(ss);
            if (l2 > max_l2) max_l2 = l2;
        }
        float kv_sc = (max_l2 > 0.0f) ? fmaxf((max_l2 * 12.0f) / 448.0f, 1e-6f) : 1.0f;
        int rc = 0;
        if (t->dtype == ST_BF16 && t->nbytes == numel * 2) {
            rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_BF16, ndim, shape, t->data, t->nbytes, err, err_cap);
        } else {
            uint16_t *bbuf = (uint16_t *)malloc((size_t)numel * 2);
            if (!bbuf) { free(fbuf); set_err(err, err_cap, "Out of memory encoding BF16 '%s'.", name); return -1; }
            for (size_t i = 0; i < (size_t)numel; i++) bbuf[i] = nl_f32_to_bf16(fbuf[i]);
            rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_BF16, ndim, shape, (const uint8_t *)bbuf, numel * 2, err, err_cap);
            free(bbuf);
        }
        free(fbuf);
        if (rc != 0) return -1;
        return tpv4_add_tensor(w, sc_name, NL_TP_DTYPE_F32, 1, sh1, (const uint8_t *)&kv_sc, 4, err, err_cap);
    }

    if (!strcmp(mode, "FP8")) {
        const StTensor *t = nl_find_tensor(st, map, name, err, err_cap);
        if (!t) return -1;
        char ws_name[224], is_name[224];
        snprintf(ws_name, sizeof ws_name, "%s_scale", name);
        snprintf(is_name, sizeof is_name, "%.*sinput_scale", (int)(strlen(name) - 6), name);
        uint32_t sh0[4] = { 0, 0, 0, 0 }, sh1[4] = { 1, 0, 0, 0 };
        if (prequant) {
            const StTensor *tws = nl_find_tensor(st, map, ws_name, err, err_cap);
            const StTensor *tis = nl_find_tensor(st, map, is_name, err, err_cap);
            if (!tws || !tis || t->dtype != ST_F8_E4M3 || t->nbytes != numel || tws->nbytes != 4 || tis->nbytes != 4) {
                set_err(err, err_cap, "Invalid pre-quantized FP8 tensor '%s'.", name);
                return -1;
            }
            if (tpv4_add_tensor(w, name, NL_TP_DTYPE_F8, ndim, shape, t->data, t->nbytes, err, err_cap) != 0) return -1;
            if (tpv4_add_tensor(w, ws_name, NL_TP_DTYPE_F32, 0, sh0, tws->data, 4, err, err_cap) != 0) return -1;
            return tpv4_add_tensor(w, is_name, NL_TP_DTYPE_F32, 1, sh1, tis->data, 4, err, err_cap);
        }
        float *fbuf = (float *)malloc((size_t)numel * sizeof(float));
        uint8_t *codes = (uint8_t *)malloc((size_t)numel);
        if (!fbuf || !codes) { free(fbuf); free(codes); set_err(err, err_cap, "Out of memory quantizing FP8 '%s'.", name); return -1; }
        nl_decode_f32(t, fbuf, (size_t)numel);
        float amax = 0.0f;
        for (size_t i = 0; i < (size_t)numel; i++) { float a = fabsf(fbuf[i]); if (a > amax) amax = a; }
        float wscale = amax > 0.0f ? (amax / 448.0f) : 1.0f;
        float inv_sc = 1.0f / wscale;
        for (size_t i = 0; i < (size_t)numel; i++) codes[i] = nl_f32_to_e4m3(fbuf[i], inv_sc);
        float iscale = 1.0f;
        int rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_F8, ndim, shape, codes, numel, err, err_cap);
        if (rc == 0) rc = tpv4_add_tensor(w, ws_name, NL_TP_DTYPE_F32, 0, sh0, (const uint8_t *)&wscale, 4, err, err_cap);
        if (rc == 0) rc = tpv4_add_tensor(w, is_name, NL_TP_DTYPE_F32, 1, sh1, (const uint8_t *)&iscale, 4, err, err_cap);
        free(fbuf); free(codes);
        return rc;
    }

    if (!strcmp(mode, "NVFP4")) {
        const StTensor *t = nl_find_tensor(st, map, name, err, err_cap);
        if (!t) return -1;
        char ws_name[224], ws2_name[224];
        snprintf(ws_name, sizeof ws_name, "%s_scale", name);
        snprintf(ws2_name, sizeof ws2_name, "%s_scale_2", name);
        uint32_t rows = shape[0], cols = shape[1];
        uint32_t sh_u8[4] = { rows, cols / 2, 0, 0 };
        uint32_t sh_bs[4] = { rows, cols / 16, 0, 0 };
        uint32_t sh0[4]   = { 0, 0, 0, 0 };
        if (prequant) {
            const StTensor *tws = nl_find_tensor(st, map, ws_name, err, err_cap);
            const StTensor *tw2 = nl_find_tensor(st, map, ws2_name, err, err_cap);
            if (!tws || !tw2 || t->dtype != ST_U8 || tws->dtype != ST_F8_E4M3 || tw2->dtype != ST_F32 ||
                t->nbytes != numel / 2 || tws->nbytes != numel / 16 || tw2->nbytes != 4) {
                set_err(err, err_cap, "Invalid pre-quantized NVFP4 tensor '%s'.", name);
                return -1;
            }
            if (tpv4_add_tensor(w, name, NL_TP_DTYPE_U8, 2, sh_u8, t->data, t->nbytes, err, err_cap) != 0) return -1;
            if (tpv4_add_tensor(w, ws_name, NL_TP_DTYPE_F8, 2, sh_bs, tws->data, tws->nbytes, err, err_cap) != 0) return -1;
            return tpv4_add_tensor(w, ws2_name, NL_TP_DTYPE_F32, 0, sh0, tw2->data, 4, err, err_cap);
        }
        float *fbuf = (float *)malloc((size_t)numel * sizeof(float));
        uint8_t *packed = (uint8_t *)malloc((size_t)(numel / 2));
        uint8_t *blocks = (uint8_t *)malloc((size_t)(numel / 16));
        if (!fbuf || !packed || !blocks) {
            free(fbuf); free(packed); free(blocks);
            set_err(err, err_cap, "Out of memory quantizing NVFP4 '%s'.", name);
            return -1;
        }
        nl_decode_f32(t, fbuf, (size_t)numel);
        float amax = 0.0f;
        for (size_t i = 0; i < (size_t)numel; i++) { float a = fabsf(fbuf[i]); if (a > amax) amax = a; }
        float gscale = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
        NlNvfp4Ctx ctx = { fbuf, (int)rows, (int)cols, gscale, packed, blocks };
        int ntasks = ((int)rows + 15) / 16;
        if (max_threads > 1 && ntasks > 1) pool_run(nl_nvfp4_worker, &ctx, ntasks);
        else for (int ti = 0; ti < ntasks; ti++) nl_nvfp4_worker(&ctx, ti, 0);
        int rc = tpv4_add_tensor(w, name, NL_TP_DTYPE_U8, 2, sh_u8, packed, numel / 2, err, err_cap);
        if (rc == 0) rc = tpv4_add_tensor(w, ws_name, NL_TP_DTYPE_F8, 2, sh_bs, blocks, numel / 16, err, err_cap);
        if (rc == 0) rc = tpv4_add_tensor(w, ws2_name, NL_TP_DTYPE_F32, 0, sh0, (const uint8_t *)&gscale, 4, err, err_cap);
        free(fbuf); free(packed); free(blocks);
        return rc;
    }

    set_err(err, err_cap, "Internal error: unknown Nemotron mode '%s'.", mode);
    return -1;
}

static int convert_nemotron_h_v4(const ConvertOptions *opt, const cJSON *cfg_json, const cJSON *tok_json,
                                 double t0, char *err, size_t err_cap) {
    nl_init_e4m3();
    int is_cascade = 0;
    if (preflight_nemotron_h_cfg(cfg_json, &is_cascade, err, err_cap) != 0) return -1;

    char hq_path[1200];
    int has_hq = (join_path(hq_path, sizeof hq_path, opt->src_dir, "hf_quant_config.json") == 0 && file_exists_utf8(hq_path));
    int prequant = !is_cascade && (has_hq || cJSON_IsObject(cJSON_GetObjectItemCaseSensitive(cfg_json, "quantization_config")));
    const char *rev = prequant ? NL_LIGHTNING_REV : NL_CASCADE_REV;

    ByteBuf tok_blob;
    if (nlt1_build_from_tokenizer_json(tok_json, &tok_blob, err, err_cap) != 0) return -1;

    StIndex st;
    if (st_load_dir(&st, opt->src_dir, err, err_cap) != 0) {
        free(tok_blob.data);
        return -1;
    }
    StrIdMap tmap;
    if (smap_init(&tmap, (size_t)st.n_tensors) != 0) {
        st_index_free(&st); free(tok_blob.data);
        set_err(err, err_cap, "Out of memory indexing Nemotron tensors.");
        return -1;
    }
    for (int i = 0; i < st.n_tensors; i++) smap_put(&tmap, st.tensors[i].raw_name, (uint32_t)i);

    int nthreads = opt->threads > 0 ? opt->threads : cpu_count();
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if (pool_size() <= 0) pool_init(nthreads);
    int max_threads = pool_size() > 0 ? pool_size() : 1;

    TpV4Writer w;
    if (tpv4_open(&w, opt->out_path, rev, err, err_cap) != 0) {
        smap_free(&tmap); st_index_free(&st); free(tok_blob.data);
        return -1;
    }

    if (!opt->quiet) {
        fprintf(stderr, "convert(nemotron-v4): %s (%s) -> %s (%d shards, %d threads)\n",
                opt->src_dir, prequant ? "Lightning NVFP4 passthrough" : "Cascade-3 BF16->NVFP4",
                opt->out_path, st.n_shards, max_threads);
    }

    int rc = tpv4_write_tokenizer(&w, tok_blob.data, tok_blob.len, err, err_cap);
    free(tok_blob.data);

    double last_prog = 0.0;
    if (rc == 0) rc = conv_report_progress(opt, t0, &last_prog, 0, 52, w.pos, "Packing Nemotron v4...", 1, err, err_cap);

    for (int l = 0; l < 52 && rc == 0; l++) {
        char nm[192];
        uint32_t s1[4] = { 2688, 0, 0, 0 };
        if (l == 0) {
            uint32_t se[4] = { 131072, 2688, 0, 0 };
            rc = nl_emit_logical(&w, &st, &tmap, "backbone.embeddings.weight", "BF16", 2, se, prequant, max_threads, err, err_cap);
        }
        if (rc == 0) {
            snprintf(nm, sizeof nm, "backbone.layers.%d.norm.weight", l);
            rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 1, s1, prequant, max_threads, err, err_cap);
        }
        char kind = NL_LIGHTNING_PAT[l];
        if (rc == 0 && kind == 'M') {
            uint32_t s64[4] = { 64, 0, 0, 0 }, scw[4] = { 6144, 1, 4, 0 }, scb[4] = { 6144, 0, 0, 0 },
                     sn[4] = { 4096, 0, 0, 0 }, si[4] = { 10304, 2688, 0, 0 }, so[4] = { 2688, 4096, 0, 0 };
            const char *f64[3] = { "A_log", "D", "dt_bias" };
            for (int k = 0; k < 3 && rc == 0; k++) {
                snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.%s", l, f64[k]);
                rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 1, s64, prequant, max_threads, err, err_cap);
            }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.conv1d.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 3, scw, prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.conv1d.bias", l);   rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 1, scb, prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.norm.weight", l);   rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 1, sn,  prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.in_proj.weight", l);  rc = nl_emit_logical(&w, &st, &tmap, nm, "FP8", 2, si, prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.out_proj.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "FP8", 2, so, prequant, max_threads, err, err_cap); }
        } else if (rc == 0 && kind == 'A') {
            uint32_t sq[4] = { 4096, 2688, 0, 0 }, so[4] = { 2688, 4096, 0, 0 }, skv[4] = { 256, 2688, 0, 0 };
            snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.q_proj.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 2, sq, prequant, max_threads, err, err_cap);
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.o_proj.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "BF16", 2, so, prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.k_proj.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "k",    2, skv, prequant, max_threads, err, err_cap); }
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.v_proj.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "v",    2, skv, prequant, max_threads, err, err_cap); }
        } else if (rc == 0 && kind == 'E') {
            uint32_t sg[4] = { 128, 2688, 0, 0 }, sb[4] = { 128, 0, 0, 0 };
            snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.gate.weight", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "F32", 2, sg, prequant, max_threads, err, err_cap);
            if (rc == 0) { snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.gate.e_score_correction_bias", l); rc = nl_emit_logical(&w, &st, &tmap, nm, "F32", 1, sb, prequant, max_threads, err, err_cap); }
            for (int e = 0; e < 129 && rc == 0; e++) {
                uint32_t wdim = (e < 128) ? 1856u : 3712u;
                uint32_t su[4] = { wdim, 2688, 0, 0 }, sd[4] = { 2688, wdim, 0, 0 };
                if (e < 128) snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.experts.%d.up_proj.weight", l, e);
                else         snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.shared_experts.up_proj.weight", l);
                rc = nl_emit_logical(&w, &st, &tmap, nm, "NVFP4", 2, su, prequant, max_threads, err, err_cap);
                if (rc == 0) {
                    if (e < 128) snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.experts.%d.down_proj.weight", l, e);
                    else         snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.shared_experts.down_proj.weight", l);
                    rc = nl_emit_logical(&w, &st, &tmap, nm, "NVFP4", 2, sd, prequant, max_threads, err, err_cap);
                }
            }
        }
        if (rc == 0 && l == 51) {
            uint32_t sh[4] = { 131072, 2688, 0, 0 };
            rc = nl_emit_logical(&w, &st, &tmap, "backbone.norm_f.weight", "BF16", 1, s1, prequant, max_threads, err, err_cap);
            if (rc == 0) rc = nl_emit_logical(&w, &st, &tmap, "lm_head.weight", "NVFP4", 2, sh, prequant, max_threads, err, err_cap);
        }
        if (rc == 0 && opt->progress_cb) {
            char msg[128];
            snprintf(msg, sizeof msg, "Packing Nemotron layer %d / 52", l + 1);
            rc = conv_report_progress(opt, t0, &last_prog, (uint64_t)(l + 1), 52, w.pos, msg, 0, err, err_cap);
        }
        if (rc == 0 && !opt->quiet) {
            fprintf(stderr, "\rconvert(nemotron-v4): layer %d/52 (%.2f GB)   ", l + 1, (double)w.pos / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0) {
        uint64_t final_bytes = w.pos;
        rc = tpv4_finish(&w, opt->out_path, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            fprintf(stderr, "\rconvert(nemotron-v4): done %s (%.2f GB in %.1fs)\n",
                    opt->out_path, (double)final_bytes / 1e9, now_sec() - t0);
        }
    }
    if (rc != 0) tpv4_abort(&w);
    smap_free(&tmap);
    st_index_free(&st);
    return rc;
}

/* ============================================================================
 * Public entry point: vkllm_convert_safetensors
 * ============================================================================ */

static int valid_quant_opt(int qt) {
    return qt == WT_F32 || qt == WT_Q8 || qt == WT_Q4 || qt == WT_KF4 ||
           qt == WT_IQ4NL || qt == WT_Q3 || qt == WT_Q2A || qt == WT_TQ2;
}

static int is_gguf_path(const char *path) {
    if (!path || !*path) return 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    uint8_t magic[4] = {0};
    int ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0;
    fclose(f);
    return ok;
}

static int conv_report_progress(const ConvertOptions *opt, double t0, double *last_t,
                                uint64_t done_src, uint64_t total_src, uint64_t written_bytes,
                                const char *detail, int force, char *err, size_t err_cap) {
    if (!opt || !opt->progress_cb) return 0;
    double now = now_sec();
    if (!force && *last_t > 0.0 && (now - *last_t) < 0.25) return 0;
    *last_t = now;
    double pct = 0.0;
    if (force == 2) pct = 100.0;
    else if (total_src > 0) {
        pct = 100.0 * (double)done_src / (double)total_src;
        if (pct < 0.0) pct = 0.0;
        if (pct > 99.9) pct = 99.9;
    }
    double elapsed = now - t0;
    double eta = -1.0;
    if (done_src > 0 && total_src > done_src && elapsed > 0.3)
        eta = elapsed * (double)(total_src - done_src) / (double)done_src;
    if (opt->progress_cb(opt->progress_user, pct, written_bytes, detail ? detail : "", eta) != 0) {
        set_err(err, err_cap, "Conversion cancelled.");
        return -1;
    }
    return 0;
}

/* ============================================================================
 * P3.2 Mistral-5 NemoChonk (params.json + tekken.json + consolidated*.safetensors)
 * ============================================================================ */

static size_t nc_b64_decode(const char *src, uint8_t *dst, size_t cap) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    size_t out = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        int8_t v = T[*p];
        if (v == -2) break;
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out < cap) dst[out] = (uint8_t)((acc >> bits) & 0xFFu);
            out++;
        }
    }
    return out;
}

static int build_tekken_tokenizer_blob(const cJSON *tk, int vocab_override, ByteBuf *out, int *vocab_out, char *err, size_t err_cap) {
    memset(out, 0, sizeof *out);
    const cJSON *cfg = cJSON_GetObjectItemCaseSensitive(tk, "config");
    const cJSON *vocab = cJSON_GetObjectItemCaseSensitive(tk, "vocab");
    const cJSON *specials = cJSON_GetObjectItemCaseSensitive(tk, "special_tokens");
    if (!cJSON_IsArray(vocab)) {
        set_err(err, err_cap, "tekken.json is missing 'vocab' array.");
        return -1;
    }
    int n_sp = j_int(cfg, "default_num_special_tokens", 1000);
    if (n_sp < 0) n_sp = 0;
    int nv = vocab_override > 0 ? vocab_override : j_int(cfg, "default_vocab_size", n_sp + cJSON_GetArraySize(vocab));
    if (nv <= 0 || nv > 2000000) {
        set_err(err, err_cap, "Invalid tekken.json vocab size (%d).", nv);
        return -1;
    }
    uint8_t **tok_bytes = (uint8_t **)calloc((size_t)nv, sizeof(uint8_t *));
    uint16_t *tok_len = (uint16_t *)calloc((size_t)nv, sizeof(uint16_t));
    uint8_t *is_sp = (uint8_t *)calloc((size_t)nv, 1);
    if (!tok_bytes || !tok_len || !is_sp) {
        free(tok_bytes); free(tok_len); free(is_sp);
        set_err(err, err_cap, "Out of memory building tekken.json tokenizer.");
        return -1;
    }
    /* 1. Special tokens [0 .. n_sp-1] */
    if (cJSON_IsArray(specials)) {
        for (const cJSON *sp = specials->child; sp; sp = sp->next) {
            int id = j_int(sp, "rank", -1);
            const char *s = j_str(sp, "token_str", NULL);
            if (id < 0 || id >= nv || !s) continue;
            size_t sl = strlen(s);
            if (sl > 4096) sl = 4096;
            tok_bytes[id] = (uint8_t *)malloc(sl + 1);
            if (tok_bytes[id]) { memcpy(tok_bytes[id], s, sl + 1); tok_len[id] = (uint16_t)sl; is_sp[id] = 1; }
        }
    }
    for (int i = 0; i < n_sp && i < nv; i++) {
        if (!tok_bytes[i]) {
            char buf[32];
            int n = snprintf(buf, sizeof buf, "<SPECIAL_%d>", i);
            tok_bytes[i] = (uint8_t *)malloc((size_t)n + 1);
            if (tok_bytes[i]) { memcpy(tok_bytes[i], buf, (size_t)n + 1); tok_len[i] = (uint16_t)n; is_sp[i] = 1; }
        }
    }
    /* 2. Rank-ordered BPE vocab [n_sp .. nv-1] */
    uint8_t dec[4096];
    int i = 0;
    for (const cJSON *it = vocab->child; it; it = it->next, i++) {
        int rank = j_int(it, "rank", i);
        int id = n_sp + rank;
        if (id < 0 || id >= nv) continue;
        const char *b64 = j_str(it, "token_bytes", NULL);
        const char *raw_s = j_str(it, "token_str", NULL);
        size_t dl = 0;
        if (b64) dl = nc_b64_decode(b64, dec, sizeof dec);
        else if (raw_s) { dl = strlen(raw_s); if (dl > sizeof dec) dl = sizeof dec; memcpy(dec, raw_s, dl); }
        if (dl > 4096) dl = 4096;
        tok_bytes[id] = (uint8_t *)malloc(dl + 1);
        if (tok_bytes[id]) {
            if (dl) memcpy(tok_bytes[id], dec, dl);
            tok_bytes[id][dl] = 0;
            tok_len[id] = (uint16_t)dl;
        }
    }
    /* 3. Serialize 5-part .vklm tokenizer blob: pieces, 0 merges (Tiktoken rank-ordered BPE), specials, flags */
    if (bb_u32(out, (uint32_t)nv) != 0) goto oom;
    for (int j = 0; j < nv; j++) {
        uint16_t l = tok_bytes[j] ? tok_len[j] : 0;
        if (bb_u16(out, l) != 0 || (l && bb_append(out, tok_bytes[j], l) != 0)) goto oom;
    }
    if (bb_u32(out, 0u) != 0) goto oom;
    uint32_t n_sp_out = 0;
    for (int j = 0; j < nv; j++) if (is_sp[j]) n_sp_out++;
    if (bb_u32(out, n_sp_out) != 0) goto oom;
    for (int j = 0; j < nv; j++) if (is_sp[j] && bb_u32(out, (uint32_t)j) != 0) goto oom;
    uint32_t flags = (1u << 10); /* Tekken v15: GPT-4o regex without contractions, right-aligned 3-digit groups, rank-ordered BPE */
    if (bb_u32(out, flags) != 0) goto oom;

    for (int j = 0; j < nv; j++) free(tok_bytes[j]);
    free(tok_bytes); free(tok_len); free(is_sp);
    if (vocab_out) *vocab_out = nv;
    return 0;
oom:
    for (int j = 0; j < nv; j++) free(tok_bytes[j]);
    free(tok_bytes); free(tok_len); free(is_sp);
    free(out->data); memset(out, 0, sizeof *out);
    set_err(err, err_cap, "Out of memory serializing tekken.json tokenizer.");
    return -1;
}

typedef struct {
    const char **keys;
    StTensor **vals;
    uint32_t mask;
} NcStMap;

static void nc_map_free(NcStMap *m) {
    free(m->keys); free(m->vals);
    m->keys = NULL; m->vals = NULL; m->mask = 0;
}

static void nc_map_put(NcStMap *m, const char *k, StTensor *v) {
    if (!k || !k[0]) return;
    uint32_t h = (uint32_t)fnv1a_str(k, strlen(k)) & m->mask;
    while (m->keys[h]) {
        if (!strcmp(m->keys[h], k)) return;
        h = (h + 1u) & m->mask;
    }
    m->keys[h] = k;
    m->vals[h] = v;
}

static int nc_map_init(NcStMap *m, StIndex *st) {
    memset(m, 0, sizeof *m);
    size_t cap = 64;
    size_t need = (size_t)st->n_tensors * 4u + 64u;
    while (cap < need) cap <<= 1;
    m->keys = (const char **)calloc(cap, sizeof(const char *));
    m->vals = (StTensor **)calloc(cap, sizeof(StTensor *));
    if (!m->keys || !m->vals) { nc_map_free(m); return -1; }
    m->mask = (uint32_t)(cap - 1u);
    for (int i = 0; i < st->n_tensors; i++) {
        nc_map_put(m, st->tensors[i].raw_name, &st->tensors[i]);
        if (strcmp(st->tensors[i].norm_name, st->tensors[i].raw_name) != 0)
            nc_map_put(m, st->tensors[i].norm_name, &st->tensors[i]);
    }
    return 0;
}

static StTensor *nc_st_find(const NcStMap *m, const char *name) {
    if (!m->keys || !name) return NULL;
    uint32_t h = (uint32_t)fnv1a_str(name, strlen(name)) & m->mask;
    while (m->keys[h]) {
        if (!strcmp(m->keys[h], name)) return m->vals[h];
        h = (h + 1u) & m->mask;
    }
    return NULL;
}

static int nc_read_f32_vec(StTensor *t, float *dst, int n, int norm_shift) {
    if (!t || (int)(t->nbytes / t->elem_size) < n) return -1;
    decode_row_to_f32(t->data, t->dtype, n, dst, norm_shift);
    return 0;
}

/* Decode one row of dense Mistral tensor (supports BF16/F16/F32 and F8_E4M3 with optional UE8M0/F32 scale). */
static void nc_decode_dense_row(const StTensor *tw, const StTensor *ts, int64_t r, int cols, float mul, float *dst) {
    decode_row_to_f32(tw->data + (size_t)r * (size_t)cols * tw->elem_size, tw->dtype, cols, dst, 0);
    if (tw->dtype == ST_F8_E4M3 && ts) {
        int nb = cols / 32;
        if (ts->nbytes == 4 && ts->dtype == ST_F32) {
            float sc; memcpy(&sc, ts->data, 4);
            for (int c = 0; c < cols; c++) dst[c] *= sc;
        } else if (ts->dtype == ST_U8 && ts->nbytes >= (uint64_t)(r + 1) * (uint64_t)nb) {
            const uint8_t *sr = ts->data + (size_t)r * (size_t)nb;
            for (int b = 0; b < nb; b++) {
                float sc = mxfp4_ue8m0_to_f32(sr[b]);
                for (int j = 0; j < 32; j++) dst[b * 32 + j] *= sc;
            }
        } else if (ts->dtype == ST_F32 && ts->nbytes >= (uint64_t)(r + 1) * (uint64_t)nb * 4u) {
            const float *sr = (const float *)ts->data + (size_t)r * (size_t)nb;
            for (int b = 0; b < nb; b++) {
                float sc = sr[b];
                for (int j = 0; j < 32; j++) dst[b * 32 + j] *= sc;
            }
        }
    }
    if (mul != 1.0f) {
        for (int c = 0; c < cols; c++) dst[c] *= mul;
    }
}

typedef struct {
    StTensor **mats;
    StTensor **scales;
    int n_parts;
    int64_t part_off[8];
    int64_t r0, n_rows;
    int cols, qt, do_rp, rpt, max_threads;
    float mul;
    size_t rb;
    uint8_t *dst;
    float *thread_f32;
    uint8_t *thread_tmp4;
} NcDenseJob;

static void nc_locate_row(const NcDenseJob *c, int64_t g_row, int *out_p, int64_t *out_r) {
    int p = 0;
    while (p + 1 < c->n_parts && g_row >= c->part_off[p + 1]) p++;
    *out_p = p;
    *out_r = g_row - c->part_off[p];
}

static void nc_dense_worker(void *vctx, int task, int thread) {
    const NcDenseJob *c = (const NcDenseJob *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->rb) : NULL;
    int64_t lr0 = (int64_t)task * c->rpt;
    int64_t lr1 = lr0 + c->rpt;
    if (lr1 > c->n_rows) lr1 = c->n_rows;
    if (c->do_rp) {
        for (int64_t lr = lr0; lr < lr1; lr += 4) {
            for (int i = 0; i < 4; i++) {
                int p = 0; int64_t pr = 0;
                nc_locate_row(c, c->r0 + lr + i, &p, &pr);
                nc_decode_dense_row(c->mats[p], c->scales ? c->scales[p] : NULL, pr, c->cols, c->mul, fbuf);
                quant_row_dispatch(c->qt, fbuf, c->cols, tmp4 + (size_t)i * c->rb);
            }
            weight_repack_tile(c->qt, tmp4, c->cols, c->dst + (size_t)lr * c->rb);
        }
    } else {
        for (int64_t lr = lr0; lr < lr1; lr++) {
            int p = 0; int64_t pr = 0;
            nc_locate_row(c, c->r0 + lr, &p, &pr);
            nc_decode_dense_row(c->mats[p], c->scales ? c->scales[p] : NULL, pr, c->cols, c->mul, fbuf);
            quant_row_dispatch(c->qt, fbuf, c->cols, c->dst + (size_t)lr * c->rb);
        }
    }
}

/* Stream-quantize one or more stacked dense matrices (e.g. concat q,k,v) in parallel across worker threads. */
static int nc_write_stacked_dense_ex(VklmWriter *w, const char *out_name, StTensor **mats, StTensor **scales,
                                     int n_parts, int cols, int qt, int do_rp, float mul, int max_threads,
                                     char *err, size_t err_cap) {
    int64_t total_rows = 0;
    int64_t part_off[8] = {0};
    for (int p = 0; p < n_parts; p++) {
        part_off[p] = total_rows;
        total_rows += (int64_t)mats[p]->shape[0];
    }
    uint64_t sh[4] = { (uint64_t)total_rows, (uint64_t)cols, 0, 0 };
    if (do_rp && !is_repack_eligible(out_name, qt, 2, sh, 1)) do_rp = 0;
    size_t rb = weight_row_bytes(qt, cols);
    uint64_t start_off = 0;
    if (writer_begin_tensor(w, &start_off, err, err_cap) != 0) return -1;

    int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / (rb > 0 ? rb : 1));
    if (chunk_rows > 1024) chunk_rows = 1024;
    chunk_rows = (chunk_rows / 4) * 4;
    if (chunk_rows < 4) chunk_rows = 4;
    if (chunk_rows > total_rows) chunk_rows = total_rows;
    if (max_threads < 1) max_threads = 1;

    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * rb);
    float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
    uint8_t *thread_tmp4 = do_rp ? (uint8_t *)malloc((size_t)max_threads * 4u * rb) : NULL;
    if (!dst_buf || !thread_f32 || (do_rp && !thread_tmp4)) {
        free(dst_buf); free(thread_f32); free(thread_tmp4);
        set_err(err, err_cap, "Out of memory writing '%s'.", out_name);
        return -1;
    }

    int rpt = do_rp ? 4 : 16;
    int rc = 0;
    for (int64_t r0 = 0; r0 < total_rows && rc == 0; r0 += chunk_rows) {
        int64_t nr = total_rows - r0;
        if (nr > chunk_rows) nr = chunk_rows;
        NcDenseJob job;
        job.mats = mats; job.scales = scales; job.n_parts = n_parts;
        memcpy(job.part_off, part_off, sizeof part_off);
        job.r0 = r0; job.n_rows = nr;
        job.cols = cols; job.qt = qt; job.do_rp = do_rp; job.rpt = rpt; job.max_threads = max_threads;
        job.mul = mul; job.rb = rb; job.dst = dst_buf;
        job.thread_f32 = thread_f32; job.thread_tmp4 = thread_tmp4;
        int ntasks = (int)((nr + rpt - 1) / rpt);
        if (max_threads > 1 && ntasks > 1) pool_run(nc_dense_worker, &job, ntasks);
        else for (int t = 0; t < ntasks; t++) nc_dense_worker(&job, t, 0);
        if (writer_write_chunk(w, dst_buf, (size_t)nr * rb, err, err_cap) != 0) rc = -1;
    }
    free(dst_buf); free(thread_f32); free(thread_tmp4);
    if (rc != 0) return -1;
    uint32_t stored_qt = (uint32_t)(do_rp ? weight_to_rp(qt) : qt);
    if (writer_add_dir(w, out_name, stored_qt, 2, sh, start_off, w->end - start_off) != 0) {
        set_err(err, err_cap, "Out of memory recording '%s'.", out_name);
        return -1;
    }
    return 0;
}

static int nc_write_stacked_dense(VklmWriter *w, const char *out_name, StTensor **mats, StTensor **scales,
                                  int n_parts, int cols, int qt, int do_rp, int max_threads,
                                  char *err, size_t err_cap) {
    return nc_write_stacked_dense_ex(w, out_name, mats, scales, n_parts, cols, qt, do_rp, 1.0f, max_threads, err, err_cap);
}

/* Lossless OCP MXFP4 (even=low, odd=high nibble) -> vkllm WT_MXFP4 ([1B UE8M0][16B (j, 16+j) E2M1 nibbles]). */
static inline void nc_repack_mxfp4_row(const uint8_t *qp, const uint8_t *sp, int cols, uint8_t *dst) {
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qb = qp + (size_t)b * 16u;
        uint8_t *ob = dst + (size_t)b * 17u;
        ob[0] = sp[b];
        for (int j = 0; j < 16; j++) {
            uint8_t lo = (uint8_t)((qb[j >> 1] >> ((j & 1) * 4)) & 0xFu);
            uint8_t hi = (uint8_t)((qb[(16 + j) >> 1] >> (((16 + j) & 1) * 4)) & 0xFu);
            ob[1 + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

/* Stream-pack E routed experts into WT_MXFP4 ([E, R, C], < 4 MB RAM peak even for 422B!).
 * Accepts stacked [E, R, C/2] + [E, R, C/32] OR stacked float [E, R, C]. */
static int nc_write_mxfp4_experts(VklmWriter *w, const char *out_name, StTensor *tq, StTensor *ts,
                                  int E, int R, int C, char *err, size_t err_cap) {
    uint64_t sh[4] = { (uint64_t)E, (uint64_t)R, (uint64_t)C, 0 };
    int nb = C / 32;
    size_t rb = weight_row_bytes(WT_MXFP4, C);
    uint64_t start_off = 0;
    if (writer_begin_tensor(w, &start_off, err, err_cap) != 0) return -1;
    uint8_t *ebuf = (uint8_t *)malloc((size_t)R * rb);
    float *row_f = (float *)malloc((size_t)C * sizeof(float));
    if (!ebuf || !row_f) {
        free(ebuf); free(row_f);
        set_err(err, err_cap, "Out of memory streaming MXFP4 experts '%s'.", out_name);
        return -1;
    }
    int rc = 0;
    size_t q_stride = (size_t)C / 2u;
    size_t s_stride = (size_t)nb;
    for (int e = 0; e < E && rc == 0; e++) {
        if (tq->dtype == ST_U8 && ts && ts->dtype == ST_U8) {
            for (int r = 0; r < R; r++) {
                int64_t gr = (int64_t)e * R + r;
                nc_repack_mxfp4_row(tq->data + (size_t)gr * q_stride, ts->data + (size_t)gr * s_stride, C, ebuf + (size_t)r * rb);
            }
        } else {
            for (int r = 0; r < R; r++) {
                int64_t gr = (int64_t)e * R + r;
                decode_row_to_f32(tq->data + (size_t)gr * (size_t)C * tq->elem_size, tq->dtype, C, row_f, 0);
                mxfp4_quantize_row_f32(row_f, C, ebuf + (size_t)r * rb);
            }
        }
        if (writer_write_chunk(w, ebuf, (size_t)R * rb, err, err_cap) != 0) rc = -1;
    }
    free(ebuf); free(row_f);
    if (rc != 0) return -1;
    if (writer_add_dir(w, out_name, WT_MXFP4, 3, sh, start_off, w->end - start_off) != 0) {
        set_err(err, err_cap, "Out of memory recording '%s'.", out_name);
        return -1;
    }
    return 0;
}

/* Stream-pack E per-expert Megatron tensors layers.{sub}.experts.{0..E-1}.{tag}.weight (+ .weight_scale) into WT_MXFP4. */
static int nc_write_mxfp4_expert_list(VklmWriter *w, const NcStMap *map, const char *out_name,
                                      int sub, const char *tag, int E, int R, int C, char *err, size_t err_cap) {
    uint64_t sh[4] = { (uint64_t)E, (uint64_t)R, (uint64_t)C, 0 };
    int nb = C / 32;
    size_t rb = weight_row_bytes(WT_MXFP4, C);
    uint64_t start_off = 0;
    if (writer_begin_tensor(w, &start_off, err, err_cap) != 0) return -1;
    uint8_t *ebuf = (uint8_t *)malloc((size_t)R * rb);
    float *row_f = (float *)malloc((size_t)C * sizeof(float));
    if (!ebuf || !row_f) {
        free(ebuf); free(row_f);
        set_err(err, err_cap, "Out of memory streaming per-expert MXFP4 '%s'.", out_name);
        return -1;
    }
    int rc = 0;
    size_t q_stride = (size_t)C / 2u;
    size_t s_stride = (size_t)nb;
    char rn[160];
    for (int e = 0; e < E && rc == 0; e++) {
        snprintf(rn, sizeof rn, "layers.%d.experts.%d.%s.weight", sub, e, tag);
        StTensor *tq = nc_st_find(map, rn);
        snprintf(rn, sizeof rn, "layers.%d.experts.%d.%s.weight_scale", sub, e, tag);
        StTensor *ts = nc_st_find(map, rn);
        if (!tq) {
            set_err(err, err_cap, "Missing per-expert tensor layers.%d.experts.%d.%s.weight.", sub, e, tag);
            rc = -1;
            break;
        }
        if (tq->dtype == ST_U8 && ts && ts->dtype == ST_U8) {
            if (tq->nbytes < (uint64_t)R * q_stride || ts->nbytes < (uint64_t)R * s_stride) {
                set_err(err, err_cap, "Shape mismatch for layers.%d.experts.%d.%s (expected [%d,%d]).", sub, e, tag, R, C);
                rc = -1;
                break;
            }
            for (int r = 0; r < R; r++)
                nc_repack_mxfp4_row(tq->data + (size_t)r * q_stride, ts->data + (size_t)r * s_stride, C, ebuf + (size_t)r * rb);
        } else {
            for (int r = 0; r < R; r++) {
                decode_row_to_f32(tq->data + (size_t)r * (size_t)C * tq->elem_size, tq->dtype, C, row_f, 0);
                mxfp4_quantize_row_f32(row_f, C, ebuf + (size_t)r * rb);
            }
        }
        if (writer_write_chunk(w, ebuf, (size_t)R * rb, err, err_cap) != 0) rc = -1;
    }
    free(ebuf); free(row_f);
    if (rc != 0) return -1;
    if (writer_add_dir(w, out_name, WT_MXFP4, 3, sh, start_off, w->end - start_off) != 0) {
        set_err(err, err_cap, "Out of memory recording '%s'.", out_name);
        return -1;
    }
    return 0;
}

typedef struct { int mixer_raw; int is_dsa; int ffn_raw; int ffn_kind; int dsa_reuse; } NcBlockMap;

static int nc_parse_sharing_token(const char *sharing, int sub_idx, int raw_n) {
    if (!sharing || !sharing[0]) return 0;
    if (!strchr(sharing, ',')) {
        return !strcmp(sharing, "shared") ? 1 : 0;
    }
    int count = 1;
    for (const char *p = sharing; *p; p++) if (*p == ',') count++;
    int target = (count == raw_n) ? sub_idx : (sub_idx % count);
    const char *p = sharing;
    for (int i = 0; i < target && *p; i++) {
        const char *c = strchr(p, ',');
        if (!c) return 0;
        p = c + 1;
    }
    const char *e = strchr(p, ',');
    size_t len = e ? (size_t)(e - p) : strlen(p);
    return (len == 6 && !memcmp(p, "shared", 6)) ? 1 : 0;
}

static int convert_nemochonk_dir(const ConvertOptions *opt, double t0, char *err, size_t err_cap) {
    char p_path[1200], t_path[1200];
    if (join_path(p_path, sizeof p_path, opt->src_dir, "params.json") != 0 ||
        join_path(t_path, sizeof t_path, opt->src_dir, "tekken.json") != 0) {
        set_err(err, err_cap, "Source directory path is too long.");
        return -1;
    }
    size_t plen = 0, tlen = 0;
    char *ptxt = read_whole_file(p_path, CONV_MAX_CFG_JSON, &plen);
    if (!ptxt) { set_err(err, err_cap, "Failed to read '%s'.", p_path); return -1; }
    cJSON *pj = cJSON_ParseWithLength(ptxt, plen);
    free(ptxt);
    if (!pj || !cJSON_IsObject(pj)) { cJSON_Delete(pj); set_err(err, err_cap, "Malformed params.json."); return -1; }

    char *ttxt = read_whole_file(t_path, CONV_MAX_HDR_JSON, &tlen);
    if (!ttxt) { cJSON_Delete(pj); set_err(err, err_cap, "Failed to read '%s'.", t_path); return -1; }
    cJSON *tj = cJSON_ParseWithLength(ttxt, tlen);
    free(ttxt);
    if (!tj || !cJSON_IsObject(tj)) { cJSON_Delete(pj); cJSON_Delete(tj); set_err(err, err_cap, "Malformed tekken.json."); return -1; }

    int dim = j_int(pj, "dim", 0);
    int vocab_cfg = j_int(pj, "vocab_size", 0);
    float eps = (float)j_dbl(pj, "norm_eps", 1e-5);
    const char *pattern = j_str(pj, "hybrid_layer_pattern", NULL);
    if (!pattern || !pattern[0]) pattern = j_str(pj, "layers_block_type", "");
    const cJSON *jres = cJSON_GetObjectItemCaseSensitive(pj, "residual");
    const cJSON *jwr = jres ? cJSON_GetObjectItemCaseSensitive(jres, "wide_residual") : NULL;
    if (!jwr) jwr = cJSON_GetObjectItemCaseSensitive(pj, "wide_residual");
    const cJSON *jret = jwr ? cJSON_GetObjectItemCaseSensitive(jwr, "retention") : NULL;
    const cJSON *jgdp = cJSON_GetObjectItemCaseSensitive(pj, "gdp");
    const cJSON *jdsa = cJSON_GetObjectItemCaseSensitive(pj, "dsa");
    const cJSON *jmoe = cJSON_GetObjectItemCaseSensitive(pj, "moe");

    int ns = j_int(jwr, "num_residuals", j_int(jwr, "n_streams", 3));
    float max_forget = (float)j_dbl(jret, "max_forget", j_dbl(jwr, "max_forget", 0.1));
    int gdp_nh = j_int(jgdp, "n_qk_heads", j_int(jgdp, "n_heads", 24));
    int gdp_dk = j_int(jgdp, "qk_head_dim", 128);
    int gdp_dv = j_int(jgdp, "v_head_dim", 64);
    int gdp_nupd = j_int(jgdp, "num_householder", j_int(jgdp, "n_updates", 3));
    int conv_k = j_int(jgdp, "conv_kernel_size", j_int(jgdp, "conv_size", 4));
    float beta_scale = (float)j_dbl(jgdp, "beta_scale", 1.0);
    int dsa_nh = j_int(pj, "n_heads", 0);
    if (dsa_nh <= 0) dsa_nh = j_int(jdsa, "n_heads", 16);
    int dsa_hd = j_int(pj, "head_dim", 0);
    if (dsa_hd <= 0) dsa_hd = j_int(jdsa, "head_dim", 256);
    int dsa_nkv = j_int(pj, "n_kv_heads", 1);
    int dsa_ih = j_int(jdsa, "index_n_heads", j_int(jdsa, "n_heads", 4));
    int dsa_id = j_int(jdsa, "index_head_dim", j_int(jdsa, "head_dim", 128));
    int dsa_topk = j_int(jdsa, "index_topk", j_int(jdsa, "topk", 2048));
    const char *dsa_sharing = j_str(jdsa, "sharing", "none");
    int E = j_int(jmoe, "num_experts", 0);
    int K = j_int(jmoe, "num_experts_per_tok", 0);
    int MI = j_int(jmoe, "expert_hidden_dim", j_int(jmoe, "expert_dim", 0));
    int lat = j_int(jmoe, "expert_latent_dim", j_int(jmoe, "latent_dim", 768));
    int n_sh = j_int(jmoe, "num_shared_experts", -1);
    int SI = (n_sh > 0 && MI > 0) ? (n_sh * MI) : j_int(jmoe, "shared_expert_dim", 0);
    float routed_scale = (float)j_dbl(jmoe, "routed_scale", 3.16);
    int shortcut_pos1 = j_bool(jmoe, "shortcut_moe_pos1", 1);
    int ffn_dim = j_int(pj, "hidden_dim", j_int(pj, "ffn_dim", 0));
    float sqrelu_cap = (float)j_dbl(pj, "squared_relu_tanh_clamp_scale", j_dbl(pj, "sqrelu_cap", 16.0));
    float rope_theta = (float)j_dbl(pj, "rope_theta", 10000.0);

    /* Parse [M*][-E]? pattern into fused blocks */
    NcBlockMap blocks[256];
    int nb = 0, raw_n = (int)strlen(pattern), seen_dsa = 0;
    for (int i = 0; i < raw_n && nb < 256; ) {
        char ch = pattern[i];
        if (ch != 'M' && ch != '*') {
            cJSON_Delete(pj); cJSON_Delete(tj);
            set_err(err, err_cap, "Unexpected hybrid_layer_pattern char '%c' at index %d.", ch, i);
            return -1;
        }
        NcBlockMap *b = &blocks[nb++];
        b->mixer_raw = i;
        b->is_dsa = (ch == '*');
        b->dsa_reuse = (b->is_dsa && seen_dsa && nc_parse_sharing_token(dsa_sharing, i, raw_n)) ? 1 : 0;
        if (b->is_dsa) seen_dsa = 1;
        b->ffn_raw = -1; b->ffn_kind = 0;
        i++;
        if (i < raw_n && (pattern[i] == '-' || pattern[i] == 'E')) {
            b->ffn_raw = i;
            b->ffn_kind = (pattern[i] == 'E') ? 2 : 1;
            i++;
        }
    }
    if (dim <= 0 || nb <= 0 || nb > MAX_LAYERS) {
        cJSON_Delete(pj); cJSON_Delete(tj);
        set_err(err, err_cap, "Invalid NemoChonk params.json (dim=%d, fused_blocks=%d).", dim, nb);
        return -1;
    }

    ByteBuf tok_blob;
    int vocab = 0;
    if (build_tekken_tokenizer_blob(tj, vocab_cfg, &tok_blob, &vocab, err, err_cap) != 0) {
        cJSON_Delete(pj); cJSON_Delete(tj);
        return -1;
    }
    cJSON_Delete(pj); cJSON_Delete(tj);

    ModelCfg mc;
    memset(&mc, 0, sizeof mc);
    int32_t *c = mc.cfg;
    c[C_FAMILY] = FAMILY_LLAMA;
    c[C_G_FLAGS] = GFLAG_NEMOCHONK;
    c[C_HIDDEN] = dim;
    c[C_LAYERS] = nb;
    c[C_VOCAB] = vocab;
    c[C_HEADS] = dsa_nh;
    c[C_KV_HEADS] = dsa_nkv > 0 ? dsa_nkv : 1;
    c[C_HEAD_DIM] = dsa_hd;
    c[C_ROT_DIM] = 0;
    c[C_LIN_NK] = gdp_nh;
    c[C_LIN_NV] = gdp_nh;
    c[C_LIN_DK] = gdp_dk;
    c[C_LIN_DV] = gdp_dv;
    c[C_CONV_K] = conv_k;
    c[C_EXPERTS] = E;
    c[C_TOPK] = K;
    c[C_MOE_INTER] = MI;
    c[C_SHARED_INTER] = SI;
    c[C_INTER] = ffn_dim;
    c[C_HC] = 1;
    c[C_HC_RANK] = gdp_nupd;
    c[C_G_PLE] = lat;
    c[C_PLE_LAYER] = -1;
    c[C_IDX_HEADS] = dsa_ih;
    c[C_IDX_DIM] = dsa_id;
    c[C_IDX_BUDGET] = dsa_topk;
    c[C_IDX_RATIO] = 1;
    c[C_BOS] = 1;
    c[C_EOS] = 2;
    c[C_CHAT] = 3 | (CHAT_KIND_TEKKEN << CHAT_KIND_SHIFT) | CHAT_BOS;
    mc.rms_eps = eps;
    mc.rope_theta = rope_theta;
    for (int b = 0; b < nb; b++) mc.layer_types[b] = blocks[b].is_dsa ? 1 : 0;

    int nthreads = opt->threads > 0 ? opt->threads : cpu_count();
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if (pool_size() <= 0) pool_init(nthreads);
    int max_threads = pool_size() > 0 ? pool_size() : 1;

    StIndex st;
    if (st_load_dir(&st, opt->src_dir, err, err_cap) != 0) {
        free(tok_blob.data);
        return -1;
    }
    NcStMap map;
    if (nc_map_init(&map, &st) != 0) {
        st_index_free(&st); free(tok_blob.data);
        set_err(err, err_cap, "Out of memory indexing NemoChonk tensors.");
        return -1;
    }

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) {
        nc_map_free(&map); st_index_free(&st); free(tok_blob.data);
        return -1;
    }
    if (!opt->quiet) {
        fprintf(stderr, "convert: NemoChonk %s -> %s (%d shards, %d tensors, %d raw -> %d fused blocks, %d threads, streaming MXFP4)\n",
                opt->src_dir, opt->out_path, st.n_shards, st.n_tensors, raw_n, nb, max_threads);
    }

    int dqt = opt->dense_type;
    int do_rp = opt->repack;
    int rc = 0;

    /* Global tensors: tok_embeddings, output (lm_head), norm, wide_residual_readout.read_logit */
    {
        StTensor *te = nc_st_find(&map, "tok_embeddings.weight");
        if (!te) te = nc_st_find(&map, "mm_embeddings.tok_embeddings.weight");
        if (!te) te = nc_st_find(&map, "embed_tokens.weight");
        StTensor *to = nc_st_find(&map, "output.weight");
        if (!to) to = nc_st_find(&map, "lm_head.weight");
        StTensor *tn = nc_st_find(&map, "norm.weight");
        StTensor *tr = nc_st_find(&map, "wide_residual_readout.read_logit");
        if (!tr) tr = nc_st_find(&map, "readout.read_logit");
        if (!te || !tn) {
            set_err(err, err_cap, "NemoChonk checkpoint is missing tok_embeddings.weight or norm.weight.");
            rc = -1;
        }
        if (rc == 0) {
            StTensor *ea[1] = { te };
            rc = nc_write_stacked_dense(&w, "embed_tokens.weight", ea, NULL, 1, dim, WT_Q8, 0, max_threads, err, err_cap);
        }
        if (rc == 0 && to) {
            StTensor *oa[1] = { to };
            rc = nc_write_stacked_dense(&w, "lm_head.weight", oa, NULL, 1, dim, dqt, 0, max_threads, err, err_cap);
        }
        if (rc == 0) {
            float *nf = (float *)malloc((size_t)dim * sizeof(float));
            if (!nf || nc_read_f32_vec(tn, nf, dim, 1) != 0) rc = -1;
            else {
                uint64_t sh[4] = { (uint64_t)dim, 0, 0, 0 };
                rc = writer_add_blob(&w, "norm.weight", WT_F32, 1, sh, nf, (size_t)dim * 4u, err, err_cap);
            }
            free(nf);
        }
        if (rc == 0) {
            float hr[16] = {0};
            if (tr && nc_read_f32_vec(tr, hr, ns, 0) == 0) {
                for (int s = 0; s < ns; s++) hr[s] = 1.0f / (1.0f + expf(-hr[s]));
            } else {
                for (int s = 0; s < ns; s++) hr[s] = 1.0f / (float)ns;
            }
            uint64_t sh[4] = { (uint64_t)ns, 0, 0, 0 };
            rc = writer_add_blob(&w, "nc.head_read", WT_F32, 1, sh, hr, (size_t)ns * 4u, err, err_cap);
        }
    }

    /* Per fused block */
    int CD = gdp_nh * (gdp_dk + gdp_nupd * gdp_dk + gdp_nupd * gdp_dv);
    size_t tmp_cap = (size_t)(CD > dim ? CD : dim) * (size_t)(conv_k > 4 ? conv_k : 4);
    if ((size_t)gdp_nh * (size_t)gdp_dv > tmp_cap) tmp_cap = (size_t)gdp_nh * (size_t)gdp_dv;
    if ((size_t)E > tmp_cap) tmp_cap = (size_t)E;
    float *tmp_v = (float *)malloc(tmp_cap * sizeof(float));
    if (!tmp_v) rc = -1;
    int seen_idx = 0;

    for (int b = 0; b < nb && rc == 0; b++) {
        const NcBlockMap *bm = &blocks[b];
        int mr = bm->mixer_raw, fr = bm->ffn_raw;
        char rn[192], wn[192];
        if (!opt->quiet && (b == 0 || (b + 1) % 8 == 0 || b + 1 == nb)) {
            fprintf(stderr, "convert: NemoChonk block %d/%d (%.1fs)\n", b + 1, nb, now_sec() - t0);
        }

        /* Wide-residual mixer read/write/mix + input_layernorm */
        {
            float ar[16], aw[16], am[16];
            snprintf(rn, sizeof rn, "layers.%d.attention_connection.reader.read_logit", mr);
            StTensor *t = nc_st_find(&map, rn);
            if (!t) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.read_logit", mr); t = nc_st_find(&map, rn); }
            if (t && nc_read_f32_vec(t, ar, ns, 0) == 0) for (int s = 0; s < ns; s++) ar[s] = 1.0f / (1.0f + expf(-ar[s]));
            else for (int s = 0; s < ns; s++) ar[s] = 1.0f / (float)ns;
            snprintf(rn, sizeof rn, "layers.%d.attention_connection.writer.write_logit", mr);
            t = nc_st_find(&map, rn);
            if (!t) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.write_logit", mr); t = nc_st_find(&map, rn); }
            if (t && nc_read_f32_vec(t, aw, ns, 0) == 0) for (int s = 0; s < ns; s++) aw[s] = 2.0f / (1.0f + expf(-aw[s]));
            else for (int s = 0; s < ns; s++) aw[s] = 1.0f;
            snprintf(rn, sizeof rn, "layers.%d.attention_connection.writer.discount.retention_logit", mr);
            t = nc_st_find(&map, rn);
            if (!t) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.retention_logit", mr); t = nc_st_find(&map, rn); }
            if (t && nc_read_f32_vec(t, am, ns, 0) == 0) for (int s = 0; s < ns; s++) am[s] = 1.0f - max_forget / (1.0f + expf(am[s]));
            else for (int s = 0; s < ns; s++) am[s] = 1.0f;
            uint64_t shs[4] = { (uint64_t)ns, 0, 0, 0 };
            snprintf(wn, sizeof wn, "layers.%d.nc.attn_read", b);  rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, ar, (size_t)ns * 4u, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.nc.attn_write", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, aw, (size_t)ns * 4u, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.nc.attn_mix", b);   rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, am, (size_t)ns * 4u, err, err_cap);

            snprintf(rn, sizeof rn, "layers.%d.attention_norm.weight", mr);
            t = nc_st_find(&map, rn);
            if (!t) { snprintf(rn, sizeof rn, "layers.%d.input_layernorm.weight", mr); t = nc_st_find(&map, rn); }
            if (!t || nc_read_f32_vec(t, tmp_v, dim, 1) != 0) { set_err(err, err_cap, "Missing mixer norm at raw layer %d.", mr); rc = -1; break; }
            uint64_t shd[4] = { (uint64_t)dim, 0, 0, 0 };
            snprintf(wn, sizeof wn, "layers.%d.input_layernorm.weight", b);
            rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
        }

        if (!bm->is_dsa && rc == 0) {
            /* 3-Householder GDP block (Megatron uses layers.{mr}.attention.*, prototype used layers.{mr}.gdp.*) */
            snprintf(rn, sizeof rn, "layers.%d.attention.wq.weight", mr);
            const char *gpre = nc_st_find(&map, rn) ? "attention" : "gdp";
            snprintf(rn, sizeof rn, "layers.%d.%s.wq.weight", mr, gpre); StTensor *twq = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wk.weight", mr, gpre); StTensor *twk = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wv.weight", mr, gpre); StTensor *twv = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wo_gate.weight", mr, gpre); StTensor *twz = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.w_beta.weight", mr, gpre); StTensor *twb = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.w_decay.weight", mr, gpre); StTensor *twa = nc_st_find(&map, rn);
            if (!twa) { snprintf(rn, sizeof rn, "layers.%d.%s.w_alpha.weight", mr, gpre); twa = nc_st_find(&map, rn); }
            snprintf(rn, sizeof rn, "layers.%d.%s.wo.weight", mr, gpre); StTensor *two = nc_st_find(&map, rn);
            if (!twq || !twk || !twv || !twz || !twb || !twa || !two) {
                set_err(err, err_cap, "Missing GDP projection at raw layer %d.", mr); rc = -1; break;
            }
            StTensor *qkv_p[3] = { twq, twk, twv };
            StTensor *qkv_s[3] = { NULL, NULL, NULL };
            snprintf(rn, sizeof rn, "layers.%d.%s.wq.qscale_weight", mr, gpre); qkv_s[0] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wk.qscale_weight", mr, gpre); qkv_s[1] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wv.qscale_weight", mr, gpre); qkv_s[2] = nc_st_find(&map, rn);
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.in_proj_qkv.weight", b);
            rc |= nc_write_stacked_dense(&w, wn, qkv_p, qkv_s, 3, dim, dqt, do_rp, max_threads, err, err_cap);

            StTensor *zs[1] = { NULL }, *os[1] = { NULL };
            snprintf(rn, sizeof rn, "layers.%d.%s.wo_gate.qscale_weight", mr, gpre); zs[0] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.wo.qscale_weight", mr, gpre); os[0] = nc_st_find(&map, rn);
            StTensor *za[1] = { twz }, *ba[1] = { twb }, *aa[1] = { twa }, *oa[1] = { two };
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.in_proj_z.weight", b); rc |= nc_write_stacked_dense(&w, wn, za, zs, 1, dim, dqt, do_rp, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.in_proj_b.weight", b); rc |= nc_write_stacked_dense(&w, wn, ba, NULL, 1, dim, WT_F32, 0, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.in_proj_a.weight", b); rc |= nc_write_stacked_dense(&w, wn, aa, NULL, 1, dim, WT_F32, 0, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.out_proj.weight", b);  rc |= nc_write_stacked_dense(&w, wn, oa, os, 1, gdp_nh * gdp_dv, dqt, do_rp, max_threads, err, err_cap);

            /* Concat (q_conv1d, k_conv1d, v_conv1d) into conv1d.weight [CD, conv_k] */
            snprintf(rn, sizeof rn, "layers.%d.%s.q_conv1d.weight", mr, gpre); StTensor *tcq = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.k_conv1d.weight", mr, gpre); StTensor *tck = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.%s.v_conv1d.weight", mr, gpre); StTensor *tcv = nc_st_find(&map, rn);
            if (!tcq || !tck || !tcv) { set_err(err, err_cap, "Missing GDP conv1d weights at raw layer %d.", mr); rc = -1; break; }
            int cq_n = gdp_nh * gdp_dk, ck_n = gdp_nh * gdp_nupd * gdp_dk, cv_n = gdp_nh * gdp_nupd * gdp_dv;
            nc_read_f32_vec(tcq, tmp_v, cq_n * conv_k, 0);
            nc_read_f32_vec(tck, tmp_v + (size_t)cq_n * conv_k, ck_n * conv_k, 0);
            nc_read_f32_vec(tcv, tmp_v + (size_t)(cq_n + ck_n) * conv_k, cv_n * conv_k, 0);
            uint64_t shc[4] = { (uint64_t)CD, (uint64_t)conv_k, 0, 0 };
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.conv1d.weight", b);
            rc |= writer_add_blob(&w, wn, WT_F32, 2, shc, tmp_v, (size_t)CD * (size_t)conv_k * 4u, err, err_cap);

            /* Fold A_log -> -exp(A_log), dt_bias, o_norm ([nh*dv], shifted -1) */
            snprintf(rn, sizeof rn, "layers.%d.%s.decay.A_log", mr, gpre); StTensor *tal = nc_st_find(&map, rn);
            if (!tal) { snprintf(rn, sizeof rn, "layers.%d.%s.A_log", mr, gpre); tal = nc_st_find(&map, rn); }
            snprintf(rn, sizeof rn, "layers.%d.%s.decay.dt_bias", mr, gpre); StTensor *tdb = nc_st_find(&map, rn);
            if (!tdb) { snprintf(rn, sizeof rn, "layers.%d.%s.dt_bias", mr, gpre); tdb = nc_st_find(&map, rn); }
            snprintf(rn, sizeof rn, "layers.%d.%s.o_norm.weight", mr, gpre); StTensor *ton = nc_st_find(&map, rn);
            if (!tal || !tdb || !ton) { set_err(err, err_cap, "Missing GDP A_log/dt_bias/o_norm at raw layer %d.", mr); rc = -1; break; }
            nc_read_f32_vec(tal, tmp_v, gdp_nh, 0);
            for (int h = 0; h < gdp_nh; h++) tmp_v[h] = -expf(tmp_v[h]);
            uint64_t shh[4] = { (uint64_t)gdp_nh, 0, 0, 0 };
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.A_log", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shh, tmp_v, (size_t)gdp_nh * 4u, err, err_cap);
            nc_read_f32_vec(tdb, tmp_v, gdp_nh, 0);
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.dt_bias", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shh, tmp_v, (size_t)gdp_nh * 4u, err, err_cap);
            int gn_len = gdp_nh * gdp_dv;
            int ton_elems = (int)(ton->nbytes / ton->elem_size);
            if (ton_elems >= gn_len) {
                nc_read_f32_vec(ton, tmp_v, gn_len, 1);
            } else {
                nc_read_f32_vec(ton, tmp_v, gdp_dv, 1);
                for (int h = 1; h < gdp_nh; h++) memcpy(tmp_v + (size_t)h * gdp_dv, tmp_v, (size_t)gdp_dv * 4u);
            }
            uint64_t shgn[4] = { (uint64_t)gn_len, 0, 0, 0 };
            snprintf(wn, sizeof wn, "layers.%d.linear_attn.norm.weight", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shgn, tmp_v, (size_t)gn_len * 4u, err, err_cap);
        } else if (rc == 0) {
            /* DSA Sparse MQA block */
            snprintf(rn, sizeof rn, "layers.%d.attention.wq.weight", mr); StTensor *twq = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wk.weight", mr); StTensor *twk = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wv.weight", mr); StTensor *twv = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wo.weight", mr); StTensor *two = nc_st_find(&map, rn);
            if (!twq || !twk || !twv || !two) { set_err(err, err_cap, "Missing DSA attention projection at raw layer %d.", mr); rc = -1; break; }
            StTensor *qs[1] = { NULL }, *ks[1] = { NULL }, *vs[1] = { NULL }, *os[1] = { NULL };
            snprintf(rn, sizeof rn, "layers.%d.attention.wq.qscale_weight", mr); qs[0] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wk.qscale_weight", mr); ks[0] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wv.qscale_weight", mr); vs[0] = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.wo.qscale_weight", mr); os[0] = nc_st_find(&map, rn);
            StTensor *qa[1] = { twq }, *ka[1] = { twk }, *va[1] = { twv }, *oa[1] = { two };
            snprintf(wn, sizeof wn, "layers.%d.self_attn.q_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, qa, qs, 1, dim, dqt, do_rp, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.self_attn.k_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, ka, ks, 1, dim, dqt, do_rp, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.self_attn.v_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, va, vs, 1, dim, dqt, do_rp, max_threads, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.self_attn.o_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, oa, os, 1, dsa_nh * dsa_hd, dqt, do_rp, max_threads, err, err_cap);
            snprintf(rn, sizeof rn, "layers.%d.attention.q_norm.weight", mr); StTensor *tqn = nc_st_find(&map, rn);
            snprintf(rn, sizeof rn, "layers.%d.attention.k_norm.weight", mr); StTensor *tkn = nc_st_find(&map, rn);
            uint64_t shhd[4] = { (uint64_t)dsa_hd, 0, 0, 0 };
            if (tqn && nc_read_f32_vec(tqn, tmp_v, dsa_hd, 1) == 0) {
                snprintf(wn, sizeof wn, "layers.%d.self_attn.q_norm.weight", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shhd, tmp_v, (size_t)dsa_hd * 4u, err, err_cap);
            }
            if (tkn && nc_read_f32_vec(tkn, tmp_v, dsa_hd, 1) == 0) {
                snprintf(wn, sizeof wn, "layers.%d.self_attn.k_norm.weight", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shhd, tmp_v, (size_t)dsa_hd * 4u, err, err_cap);
            }
            snprintf(rn, sizeof rn, "layers.%d.attention.indexer.wq_b.weight", mr); StTensor *tiq = nc_st_find(&map, rn);
            if (!tiq) { snprintf(rn, sizeof rn, "layers.%d.attention.indexer.wq.weight", mr); tiq = nc_st_find(&map, rn); }
            int reuse = bm->dsa_reuse || (!tiq && seen_idx);
            if (!reuse) {
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.wk.weight", mr); StTensor *tik = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.weights_proj.weight", mr); StTensor *tih = nc_st_find(&map, rn);
                int has_weights_proj = (tih != NULL);
                if (!tih) { snprintf(rn, sizeof rn, "layers.%d.attention.indexer.w_head.weight", mr); tih = nc_st_find(&map, rn); }
                if (!tiq || !tik || !tih) { set_err(err, err_cap, "Missing DSA indexer weights at raw layer %d.", mr); rc = -1; break; }
                seen_idx = 1;
                StTensor *iqs[1] = { NULL };
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.wq_b.qscale_weight", mr); iqs[0] = nc_st_find(&map, rn);
                StTensor *iqa[1] = { tiq }, *ika[1] = { tik }, *iha[1] = { tih };
                snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.index_qk_proj.weight", b);
                rc |= nc_write_stacked_dense(&w, wn, iqa, iqs, 1, dim, dqt, do_rp, max_threads, err, err_cap);
                snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.wk.weight", b);
                rc |= nc_write_stacked_dense(&w, wn, ika, NULL, 1, dim, WT_F32, 0, max_threads, err, err_cap);
                float w_scale = has_weights_proj ? (1.0f / sqrtf((float)dsa_id * (float)dsa_ih)) : 1.0f;
                snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.head_weights.weight", b);
                rc |= nc_write_stacked_dense_ex(&w, wn, iha, NULL, 1, dim, WT_F32, 0, w_scale, max_threads, err, err_cap);

                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.q_input_norm.weight", mr); StTensor *tiqw = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.q_input_norm.bias", mr);   StTensor *tiqb = nc_st_find(&map, rn);
                uint64_t shd[4] = { (uint64_t)dim, 0, 0, 0 };
                if (tiqw && nc_read_f32_vec(tiqw, tmp_v, dim, 0) == 0) {
                    snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.q_input_norm.weight", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                }
                if (tiqb && nc_read_f32_vec(tiqb, tmp_v, dim, 0) == 0) {
                    snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.q_input_norm.bias", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                }
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.k_norm.weight", mr); StTensor *tikn = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.attention.indexer.k_norm.bias", mr);   StTensor *tikb = nc_st_find(&map, rn);
                uint64_t shid[4] = { (uint64_t)dsa_id, 0, 0, 0 };
                if (tikn && nc_read_f32_vec(tikn, tmp_v, dsa_id, 0) == 0) {
                    snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.k_layernorm.weight", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shid, tmp_v, (size_t)dsa_id * 4u, err, err_cap);
                }
                if (tikb && nc_read_f32_vec(tikb, tmp_v, dsa_id, 0) == 0) {
                    snprintf(wn, sizeof wn, "layers.%d.self_attn.indexer.k_layernorm.bias", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shid, tmp_v, (size_t)dsa_id * 4u, err, err_cap);
                }
            }
        }

        if (bm->ffn_kind > 0 && rc == 0) {
            /* Resolve raw sublayer index: dense FFN lives at fr; Megatron consolidated MoE lives at mr (fallback fr). */
            int fsub = fr;
            if (bm->ffn_kind == 2) {
                snprintf(rn, sizeof rn, "layers.%d.gate.weight", mr);
                if (nc_st_find(&map, rn)) fsub = mr;
            } else {
                snprintf(rn, sizeof rn, "layers.%d.ffn_norm.weight", fr);
                if (!nc_st_find(&map, rn)) fsub = mr;
            }
            uint64_t shs[4] = { (uint64_t)ns, 0, 0, 0 };
            uint64_t shd[4] = { (uint64_t)dim, 0, 0, 0 };

            float wr_r[16], wr_w[16], wr_m[16];
            snprintf(rn, sizeof rn, "layers.%d.ffn_connection.reader.read_logit", fsub); StTensor *t_fr = nc_st_find(&map, rn);
            if (!t_fr) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.read_logit", fsub); t_fr = nc_st_find(&map, rn); }
            if (t_fr && nc_read_f32_vec(t_fr, wr_r, ns, 0) == 0) for (int s = 0; s < ns; s++) wr_r[s] = 1.0f / (1.0f + expf(-wr_r[s]));
            else for (int s = 0; s < ns; s++) wr_r[s] = 1.0f / (float)ns;
            snprintf(rn, sizeof rn, "layers.%d.ffn_connection.writer.write_logit", fsub); StTensor *t_fw = nc_st_find(&map, rn);
            if (!t_fw) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.write_logit", fsub); t_fw = nc_st_find(&map, rn); }
            if (t_fw && nc_read_f32_vec(t_fw, wr_w, ns, 0) == 0) for (int s = 0; s < ns; s++) wr_w[s] = 2.0f / (1.0f + expf(-wr_w[s]));
            else for (int s = 0; s < ns; s++) wr_w[s] = 1.0f;
            snprintf(rn, sizeof rn, "layers.%d.ffn_connection.writer.discount.retention_logit", fsub); StTensor *t_fm = nc_st_find(&map, rn);
            if (!t_fm) { snprintf(rn, sizeof rn, "layers.%d.wide_residual.retention_logit", fsub); t_fm = nc_st_find(&map, rn); }
            if (t_fm && nc_read_f32_vec(t_fm, wr_m, ns, 0) == 0) for (int s = 0; s < ns; s++) wr_m[s] = 1.0f - max_forget / (1.0f + expf(wr_m[s]));
            else for (int s = 0; s < ns; s++) wr_m[s] = 1.0f;

            snprintf(rn, sizeof rn, "layers.%d.ffn_norm.weight", fsub); StTensor *t_ffn_norm = nc_st_find(&map, rn);
            if (!t_ffn_norm) { set_err(err, err_cap, "Missing ffn_norm at raw layer %d.", fsub); rc = -1; break; }

            snprintf(wn, sizeof wn, "layers.%d.nc.ffn_write", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, wr_w, (size_t)ns * 4u, err, err_cap);
            snprintf(wn, sizeof wn, "layers.%d.nc.ffn_mix", b);   rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, wr_m, (size_t)ns * 4u, err, err_cap);

            if (bm->ffn_kind == 1) {
                snprintf(wn, sizeof wn, "layers.%d.nc.ffn_read", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, wr_r, (size_t)ns * 4u, err, err_cap);
                nc_read_f32_vec(t_ffn_norm, tmp_v, dim, 1);
                snprintf(wn, sizeof wn, "layers.%d.post_attention_layernorm.weight", b);
                rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);

                snprintf(rn, sizeof rn, "layers.%d.ffn.ffn.w1.weight", fsub); StTensor *tw1 = nc_st_find(&map, rn);
                if (!tw1) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.w1.weight", fsub); tw1 = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.ffn.ffn.w2.weight", fsub); StTensor *tw2 = nc_st_find(&map, rn);
                if (!tw2) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.w2.weight", fsub); tw2 = nc_st_find(&map, rn); }
                if (!tw1 || !tw2) { set_err(err, err_cap, "Missing dense FFN w1/w2 at raw layer %d.", fsub); rc = -1; break; }
                StTensor *s1[1] = { NULL }, *s2[1] = { NULL };
                snprintf(rn, sizeof rn, "layers.%d.ffn.ffn.w1.qscale_weight", fsub); s1[0] = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.ffn.ffn.w2.qscale_weight", fsub); s2[0] = nc_st_find(&map, rn);
                StTensor *a1[1] = { tw1 }, *a2[1] = { tw2 };
                snprintf(wn, sizeof wn, "layers.%d.mlp.up_proj.weight", b);   rc |= nc_write_stacked_dense(&w, wn, a1, s1, 1, dim, dqt, do_rp, max_threads, err, err_cap);
                snprintf(wn, sizeof wn, "layers.%d.mlp.down_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, a2, s2, 1, (int)tw1->shape[0], dqt, do_rp, max_threads, err, err_cap);
            } else {
                /* Latent 512-expert WT_MXFP4 MoE + shared expert:
                 * Routed MoE reads pre-attention NC_PRE via shortcut_moe_reader + shortcut_moe_pre_norm (stored in nc.ffn_read + post_attention_layernorm).
                 * Shared expert reads post-attention NC_H via ffn_connection.reader + ffn_norm (stored in nc.shared_read + mlp.shared_norm). */
                snprintf(rn, sizeof rn, "layers.%d.shortcut_moe_reader.read_logit", fsub); StTensor *t_sr = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.shortcut_moe_pre_norm.weight", fsub);   StTensor *t_sn = nc_st_find(&map, rn);
                float sr_w[16];
                if (t_sr && nc_read_f32_vec(t_sr, sr_w, ns, 0) == 0) {
                    for (int s = 0; s < ns; s++) sr_w[s] = 1.0f / (1.0f + expf(-sr_w[s]));
                    snprintf(wn, sizeof wn, "layers.%d.nc.ffn_read", b);    rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, sr_w, (size_t)ns * 4u, err, err_cap);
                    snprintf(wn, sizeof wn, "layers.%d.nc.shared_read", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, wr_r, (size_t)ns * 4u, err, err_cap);
                } else {
                    snprintf(wn, sizeof wn, "layers.%d.nc.ffn_read", b); rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, wr_r, (size_t)ns * 4u, err, err_cap);
                    snprintf(rn, sizeof rn, "layers.%d.wide_residual.shared_read_logit", fsub); StTensor *tsr2 = nc_st_find(&map, rn);
                    if (tsr2 && nc_read_f32_vec(tsr2, tmp_v, ns, 0) == 0) {
                        for (int s = 0; s < ns; s++) tmp_v[s] = 1.0f / (1.0f + expf(-tmp_v[s]));
                        snprintf(wn, sizeof wn, "layers.%d.nc.shared_read", b);
                        rc |= writer_add_blob(&w, wn, WT_F32, 1, shs, tmp_v, (size_t)ns * 4u, err, err_cap);
                    }
                }
                if (t_sn) {
                    nc_read_f32_vec(t_sn, tmp_v, dim, 1);
                    snprintf(wn, sizeof wn, "layers.%d.post_attention_layernorm.weight", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                    nc_read_f32_vec(t_ffn_norm, tmp_v, dim, 1);
                    snprintf(wn, sizeof wn, "layers.%d.mlp.shared_norm.weight", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                } else {
                    nc_read_f32_vec(t_ffn_norm, tmp_v, dim, 1);
                    snprintf(wn, sizeof wn, "layers.%d.post_attention_layernorm.weight", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                    snprintf(rn, sizeof rn, "layers.%d.shared_norm.weight", fsub); StTensor *tsn2 = nc_st_find(&map, rn);
                    if (tsn2 && nc_read_f32_vec(tsn2, tmp_v, dim, 1) == 0) {
                        snprintf(wn, sizeof wn, "layers.%d.mlp.shared_norm.weight", b);
                        rc |= writer_add_blob(&w, wn, WT_F32, 1, shd, tmp_v, (size_t)dim * 4u, err, err_cap);
                    }
                }

                snprintf(rn, sizeof rn, "layers.%d.gate.weight", fsub); StTensor *tg = nc_st_find(&map, rn);
                if (!tg) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.gate.weight", fsub); tg = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.router_biases", fsub); StTensor *tgb = nc_st_find(&map, rn);
                if (!tgb) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.gate.router_biases", fsub); tgb = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.routed_expert_down_proj.weight", fsub); StTensor *tli = nc_st_find(&map, rn);
                if (!tli) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.latent_in.weight", fsub); tli = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.routed_expert_up_proj.weight", fsub); StTensor *tlo = nc_st_find(&map, rn);
                if (!tlo) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.latent_out.weight", fsub); tlo = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.routed_expert_norm.weight", fsub); StTensor *tln = nc_st_find(&map, rn);
                if (!tln) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.latent_norm.weight", fsub); tln = nc_st_find(&map, rn); }
                if (!tg || !tli || !tlo || !tln) { set_err(err, err_cap, "Missing latent MoE weights at raw layer %d.", fsub); rc = -1; break; }

                StTensor *lis[1] = { NULL }, *los[1] = { NULL };
                snprintf(rn, sizeof rn, "layers.%d.routed_expert_down_proj.qscale_weight", fsub); lis[0] = nc_st_find(&map, rn);
                snprintf(rn, sizeof rn, "layers.%d.routed_expert_up_proj.qscale_weight", fsub);   los[0] = nc_st_find(&map, rn);
                StTensor *ga[1] = { tg }, *lia[1] = { tli }, *loa[1] = { tlo };
                snprintf(wn, sizeof wn, "layers.%d.mlp.gate.weight", b);       rc |= nc_write_stacked_dense(&w, wn, ga, NULL, 1, dim, WT_F32, 0, max_threads, err, err_cap);
                snprintf(wn, sizeof wn, "layers.%d.mlp.latent_in.weight", b);  rc |= nc_write_stacked_dense(&w, wn, lia, lis, 1, dim, dqt, do_rp, max_threads, err, err_cap);
                snprintf(wn, sizeof wn, "layers.%d.mlp.latent_out.weight", b); rc |= nc_write_stacked_dense(&w, wn, loa, los, 1, lat, dqt, do_rp, max_threads, err, err_cap);
                if (tgb && nc_read_f32_vec(tgb, tmp_v, E, 0) == 0) {
                    uint64_t she[4] = { (uint64_t)E, 0, 0, 0 };
                    snprintf(wn, sizeof wn, "layers.%d.mlp.gate.e_score_correction_bias", b);
                    rc |= writer_add_blob(&w, wn, WT_F32, 1, she, tmp_v, (size_t)E * 4u, err, err_cap);
                }
                nc_read_f32_vec(tln, tmp_v, lat, 1);
                uint64_t shlat[4] = { (uint64_t)lat, 0, 0, 0 };
                snprintf(wn, sizeof wn, "layers.%d.mlp.latent_norm.weight", b);
                rc |= writer_add_blob(&w, wn, WT_F32, 1, shlat, tmp_v, (size_t)lat * 4u, err, err_cap);

                /* Stream E routed experts into WT_MXFP4: Megatron per-expert OR stacked qdata+scale / float */
                snprintf(rn, sizeof rn, "layers.%d.experts.0.w1.weight", fsub);
                if (nc_st_find(&map, rn)) {
                    snprintf(wn, sizeof wn, "layers.%d.mlp.experts.gate_up_proj", b);
                    rc |= nc_write_mxfp4_expert_list(&w, &map, wn, fsub, "w1", E, MI, lat, err, err_cap);
                    snprintf(wn, sizeof wn, "layers.%d.mlp.experts.down_proj", b);
                    rc |= nc_write_mxfp4_expert_list(&w, &map, wn, fsub, "w2", E, lat, MI, err, err_cap);
                } else {
                    snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w1_qdata", fsub); StTensor *tw1q = nc_st_find(&map, rn);
                    snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w1_scale", fsub); StTensor *tw1s = nc_st_find(&map, rn);
                    if (!tw1q) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w1.weight", fsub); tw1q = nc_st_find(&map, rn); tw1s = NULL; }
                    snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w2_qdata", fsub); StTensor *tw2q = nc_st_find(&map, rn);
                    snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w2_scale", fsub); StTensor *tw2s = nc_st_find(&map, rn);
                    if (!tw2q) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.experts.w2.weight", fsub); tw2q = nc_st_find(&map, rn); tw2s = NULL; }
                    if (!tw1q || !tw2q) { set_err(err, err_cap, "Missing routed expert w1/w2 at raw layer %d.", fsub); rc = -1; break; }
                    snprintf(wn, sizeof wn, "layers.%d.mlp.experts.gate_up_proj", b);
                    rc |= nc_write_mxfp4_experts(&w, wn, tw1q, tw1s, E, MI, lat, err, err_cap);
                    snprintf(wn, sizeof wn, "layers.%d.mlp.experts.down_proj", b);
                    rc |= nc_write_mxfp4_experts(&w, wn, tw2q, tw2s, E, lat, MI, err, err_cap);
                }

                /* Shared expert (reads post-mixer wide_residual) */
                snprintf(rn, sizeof rn, "layers.%d.shared_experts.w1.weight", fsub); StTensor *ts1 = nc_st_find(&map, rn);
                if (!ts1) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.shared_expert.w1.weight", fsub); ts1 = nc_st_find(&map, rn); }
                snprintf(rn, sizeof rn, "layers.%d.shared_experts.w2.weight", fsub); StTensor *ts2 = nc_st_find(&map, rn);
                if (!ts2) { snprintf(rn, sizeof rn, "layers.%d.feed_forward.shared_expert.w2.weight", fsub); ts2 = nc_st_find(&map, rn); }
                if (ts1 && ts2) {
                    StTensor *ss1[1] = { NULL }, *ss2[1] = { NULL };
                    snprintf(rn, sizeof rn, "layers.%d.shared_experts.w1.qscale_weight", fsub); ss1[0] = nc_st_find(&map, rn);
                    snprintf(rn, sizeof rn, "layers.%d.shared_experts.w2.qscale_weight", fsub); ss2[0] = nc_st_find(&map, rn);
                    StTensor *sa1[1] = { ts1 }, *sa2[1] = { ts2 };
                    snprintf(wn, sizeof wn, "layers.%d.mlp.shared_expert.up_proj.weight", b);   rc |= nc_write_stacked_dense(&w, wn, sa1, ss1, 1, dim, dqt, do_rp, max_threads, err, err_cap);
                    snprintf(wn, sizeof wn, "layers.%d.mlp.shared_expert.down_proj.weight", b); rc |= nc_write_stacked_dense(&w, wn, sa2, ss2, 1, (int)ts1->shape[0], dqt, do_rp, max_threads, err, err_cap);
                }
            }
        }
    }
    free(tmp_v);

    if (rc == 0) {
        float np[16] = {
            (float)ns, (float)gdp_nh, (float)gdp_dk, (float)gdp_dv, (float)gdp_nupd, (float)conv_k,
            (float)dsa_nh, (float)dsa_hd, (float)dsa_ih, (float)dsa_id, (float)dsa_topk,
            (float)lat, routed_scale, (float)shortcut_pos1, beta_scale, sqrelu_cap
        };
        uint64_t sh16[4] = { 16, 0, 0, 0 };
        rc = writer_add_blob(&w, "nemochonk.params", WT_F32, 1, sh16, np, sizeof np, err, err_cap);
    }

    if (rc == 0) {
        uint64_t final_bytes = w.end;
        rc = writer_finish(&w, opt->out_path, &mc, &tok_blob, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            fprintf(stderr, "convert: done %s (%.2f GB in %.1fs)\n", opt->out_path, (double)final_bytes / 1e9, now_sec() - t0);
        }
    } else {
        writer_abort(&w);
    }
    nc_map_free(&map);
    st_index_free(&st);
    free(tok_blob.data);
    return rc;
}

/* ============================================================================
 * Wave ML4: Byte-size parser, QDIMAT01 loader & Sensitivity-Guided Mixed-Bit Knapsack
 * ============================================================================ */

int vkllm_parse_byte_size(const char *s, uint64_t *out_bytes) {
    if (!s || !*s || !out_bytes) return -1;
    while (*s && isspace((unsigned char)*s)) s++;
    if (!*s || *s == '-') return -1;
    char *end = NULL;
    double val = strtod(s, &end);
    if (end == s || !isfinite(val) || val <= 0.0) return -1;
    while (*end && isspace((unsigned char)*end)) end++;
    double mult = 1.0;
    if (*end == '\0' || !strcmp(end, "B") || !strcmp(end, "b")) {
        mult = 1.0;
    } else if (!strcmp(end, "K") || !strcmp(end, "k") || !strcmp(end, "KB") || !strcmp(end, "kb")) {
        mult = 1e3;
    } else if (!strcmp(end, "KiB") || !strcmp(end, "kib")) {
        mult = 1024.0;
    } else if (!strcmp(end, "M") || !strcmp(end, "m") || !strcmp(end, "MB") || !strcmp(end, "mb")) {
        mult = 1e6;
    } else if (!strcmp(end, "MiB") || !strcmp(end, "mib")) {
        mult = 1024.0 * 1024.0;
    } else if (!strcmp(end, "G") || !strcmp(end, "g") || !strcmp(end, "GB") || !strcmp(end, "gb")) {
        mult = 1e9;
    } else if (!strcmp(end, "GiB") || !strcmp(end, "gib")) {
        mult = 1024.0 * 1024.0 * 1024.0;
    } else if (!strcmp(end, "T") || !strcmp(end, "t") || !strcmp(end, "TB") || !strcmp(end, "tb")) {
        mult = 1e12;
    } else if (!strcmp(end, "TiB") || !strcmp(end, "tib")) {
        mult = 1024.0 * 1024.0 * 1024.0 * 1024.0;
    } else {
        return -1;
    }
    double bytes = val * mult;
    if (!isfinite(bytes) || bytes < 1024.0 || bytes > 1e15) return -1;
    *out_bytes = (uint64_t)llround(bytes);
    return 0;
}

static uint64_t mixed_weight_budget_bytes(uint64_t vram_target_bytes, uint64_t size_target_bytes) {
    if (size_target_bytes > 0) return size_target_bytes;
    if (vram_target_bytes == 0) return 0;
    if (vram_target_bytes >= 2000000000ULL) {
        uint64_t reserve = vram_target_bytes / 5ULL; /* 20% headroom for WDDM + KV + workspace */
        if (reserve < 384000000ULL) reserve = 384000000ULL;
        if (reserve > 1600000000ULL) reserve = 1600000000ULL;
        return vram_target_bytes > reserve ? (vram_target_bytes - reserve) : (vram_target_bytes / 2ULL);
    }
    return (uint64_t)((double)vram_target_bytes * 0.85);
}

typedef struct {
    char name[96];
    uint32_t rows, cols;
    uint64_t count;
    double mean_x2;
    float *col_imp; /* [cols] raw mean squared activation per column */
} QdimatRec;

typedef struct {
    QdimatRec *recs;
    int n_recs;
} QdimatData;

static void qdimat_free(QdimatData *qd) {
    if (!qd) return;
    for (int i = 0; i < qd->n_recs; i++) free(qd->recs[i].col_imp);
    free(qd->recs);
    memset(qd, 0, sizeof *qd);
}

static uint32_t rd_le32_u(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_le64_u(const uint8_t *p) {
    return (uint64_t)rd_le32_u(p) | ((uint64_t)rd_le32_u(p + 4) << 32);
}

static int qdimat_load(const char *path, QdimatData *out) {
    memset(out, 0, sizeof *out);
    if (!path || !*path) return -1;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    uint8_t hdr[64];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr || memcmp(hdr, "QDIMAT01", 8) != 0) {
        fclose(f); return -1;
    }
    uint32_t ver = rd_le32_u(hdr + 8);
    uint32_t nrec = rd_le32_u(hdr + 12);
    if (ver != 1u || nrec == 0u || nrec > 65536u) { fclose(f); return -1; }
    out->recs = (QdimatRec *)calloc(nrec, sizeof(QdimatRec));
    if (!out->recs) { fclose(f); return -1; }
    for (uint32_t i = 0; i < nrec; i++) {
        uint8_t rh[120];
        if (fread(rh, 1, sizeof rh, f) != sizeof rh) { qdimat_free(out); fclose(f); return -1; }
        QdimatRec *r = &out->recs[out->n_recs];
        memcpy(r->name, rh, 95);
        r->name[95] = 0;
        r->rows  = rd_le32_u(rh + 96);
        r->cols  = rd_le32_u(rh + 100);
        r->count = rd_le64_u(rh + 112);
        if (r->cols == 0u || r->cols > 262144u) { qdimat_free(out); fclose(f); return -1; }
        double *vals = (double *)malloc((size_t)r->cols * sizeof(double));
        r->col_imp = (float *)malloc((size_t)r->cols * sizeof(float));
        if (!vals || !r->col_imp) { free(vals); qdimat_free(out); fclose(f); return -1; }
        if (fread(vals, sizeof(double), r->cols, f) != r->cols) {
            free(vals); qdimat_free(out); fclose(f); return -1;
        }
        double inv_c = r->count > 0 ? (1.0 / (double)r->count) : 1.0;
        double sum = 0.0;
        for (uint32_t c = 0; c < r->cols; c++) {
            double v = (isfinite(vals[c]) && vals[c] > 0.0) ? (vals[c] * inv_c) : 0.0;
            r->col_imp[c] = (float)v;
            sum += v;
        }
        r->mean_x2 = sum / (double)r->cols;
        free(vals);
        out->n_recs++;
    }
    fclose(f);
    return 0;
}

static const QdimatRec *qdimat_find(const QdimatData *qd, const char *name, int cols) {
    if (!qd || !qd->recs || !name || !*name) return NULL;
    const char *norm = name;
    if (starts_with(norm, "language_model.model.")) norm += 21;
    else if (starts_with(norm, "model.")) norm += 6;
    for (int i = 0; i < qd->n_recs; i++) {
        if ((int)qd->recs[i].cols == cols &&
            (!strcmp(qd->recs[i].name, name) || !strcmp(qd->recs[i].name, norm)))
            return &qd->recs[i];
    }
    return NULL;
}

static void mixed_normalize_imp(const float *raw, int cols, int had_block, float *dst) {
    double sum = 0.0;
    for (int i = 0; i < cols; i++) sum += (raw[i] > 0.0f && isfinite(raw[i])) ? (double)raw[i] : 0.0;
    double mean = (cols > 0 && sum > 0.0) ? (sum / (double)cols) : 1.0;
    for (int i = 0; i < cols; i++) {
        double v = (sum > 0.0 && raw[i] > 0.0f && isfinite(raw[i])) ? ((double)raw[i] / mean) : 1.0;
        if (v < 0.01) v = 0.01; else if (v > 50.0) v = 50.0;
        dst[i] = (float)v;
    }
    if (had_block > 0 && (cols % had_block) == 0) {
        for (int c = 0; c < cols; c += had_block) {
            double bs = 0.0;
            for (int j = 0; j < had_block; j++) bs += (double)dst[c + j];
            float bm = (float)(bs / (double)had_block);
            for (int j = 0; j < had_block; j++) dst[c + j] = bm;
        }
    }
}

static int mixed_parse_layer_tail(const char *name, int max_layers, const char **out_tail) {
    if (!starts_with(name, "layers.")) return -1;
    char *ep = NULL;
    long v = strtol(name + 7, &ep, 10);
    if (!ep || *ep != '.' || v < 0 || v >= max_layers) return -1;
    if (out_tail) *out_tail = ep + 1;
    return (int)v;
}

static uint64_t mixed_tensor_bytes(int wt, int64_t rows, int cols) {
    size_t rb = weight_row_bytes(wt, cols);
    uint64_t nb = (uint64_t)rows * (uint64_t)rb;
    return (nb + 63ULL) & ~63ULL;
}

static double mixed_mse_factor(int wt) {
    switch (weight_rp_base(wt)) {
    case WT_F32:   return 0.0;
    case WT_Q8:    return 0.00025;
    case WT_KF4:   return 0.0050;
    case WT_Q4:    return 0.0054;
    case WT_IQ4NL: return 0.0049;
    case WT_Q3:    return 0.0220;
    case WT_Q2A:   return 0.1800;
    case WT_TQ2:   return 0.2400;
    default:       return 0.0052;
    }
}

typedef struct {
    int index;
    char name[160];
    int64_t rows;
    int cols;
    int layer_id;
    int tiers[4];         /* descending precision: e.g. {WT_Q8, WT_KF4, WT_Q3, WT_Q2A} */
    int n_tiers;
    int step;             /* current index in tiers[] */
    int pass1_max_step;   /* soft role floor */
    int hard_max_step;    /* pass-2 floor */
    double sensitivity;   /* role * depth * act * weight_energy */
    double raw_act;       /* > 0 if from imatrix */
    double raw_wenergy;   /* > 0 if sampled */
} MixedQuantItem;

typedef struct {
    uint64_t budget_bytes;
    uint64_t planned_bytes;
    int cnt_q8, cnt_kf4, cnt_q4, cnt_q3, cnt_q2, cnt_other;
} MixedQuantSummary;

static int cmp_double_asc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void mixed_init_item(MixedQuantItem *it, int idx, const char *name, int64_t rows, int cols,
                            int src_bt, int nl, int keep_head, double raw_act, double raw_wenergy) {
    memset(it, 0, sizeof *it);
    it->index = idx;
    snprintf(it->name, sizeof it->name, "%s", name);
    it->rows = rows;
    it->cols = cols;
    const char *tail = NULL;
    it->layer_id = mixed_parse_layer_tail(name, nl > 0 ? nl : 256, &tail);
    it->raw_act = raw_act;
    it->raw_wenergy = raw_wenergy;

    int is_head = (!strcmp(name, "embed_tokens.weight") || !strcmp(name, "lm_head.weight"));
    int is_router = (ends_with(name, ".mlp.gate.weight") || ends_with(name, ".block_sparse_moe.gate.weight"));
    int is_kv = (ends_with(name, ".self_attn.k_proj.weight") || ends_with(name, ".self_attn.v_proj.weight") ||
                 strstr(name, ".linear_attn.in_proj") != NULL);
    int is_attn = (strstr(name, ".self_attn.") != NULL || ends_with(name, ".linear_attn.out_proj.weight"));
    int is_shared = (strstr(name, ".shared_expert") != NULL);
    int is_ex_dn = (ends_with(name, ".mlp.experts.down_proj"));
    int is_ex_gu = (ends_with(name, ".mlp.experts.gate_up_proj"));
    int is_down = (ends_with(name, ".mlp.down_proj.weight"));

    /* Build descending candidate tier ladder */
    int allow_sub4 = (cols % 256) == 0;
    int cap_bpw = 32;
    if (src_bt == WT_Q8) cap_bpw = 8;
    else if (src_bt == WT_Q4 || src_bt == WT_KF4 || src_bt == WT_IQ4NL) cap_bpw = 4;
    else if (src_bt == WT_Q3) cap_bpw = 3;
    else if (src_bt == WT_Q2A || src_bt == WT_TQ2) cap_bpw = 2;

    int nt = 0;
    if (cap_bpw >= 8) it->tiers[nt++] = WT_Q8;
    if (cap_bpw >= 4) it->tiers[nt++] = (src_bt == WT_Q4) ? WT_Q4 : WT_KF4;
    if (allow_sub4 && cap_bpw >= 3) it->tiers[nt++] = WT_Q3;
    if (allow_sub4 && cap_bpw >= 2) it->tiers[nt++] = WT_Q2A;
    if (nt == 0) it->tiers[nt++] = (src_bt > 0 ? src_bt : WT_Q4);
    it->n_tiers = nt;
    it->step = 0;

    /* Role floors: never crush transformer layers to 2-bit while embed_tokens sits at Q8 */
    int is_embed = !strcmp(name, "embed_tokens.weight");
    int is_lmhead = !strcmp(name, "lm_head.weight");
    int soft_floor_wt = WT_Q2A;
    int hard_floor_wt = WT_Q2A;
    if (is_router) {
        soft_floor_wt = WT_Q8; hard_floor_wt = WT_KF4;
    } else if (is_lmhead) {
        soft_floor_wt = keep_head ? WT_Q8 : WT_KF4;
        hard_floor_wt = WT_KF4;
    } else if (is_embed) {
        soft_floor_wt = keep_head ? WT_Q8 : WT_KF4;
        hard_floor_wt = WT_Q3;
    } else if (is_kv) {
        soft_floor_wt = WT_KF4; hard_floor_wt = WT_Q3;
    } else if (is_attn || is_shared) {
        soft_floor_wt = WT_Q3; hard_floor_wt = WT_Q2A;
    }
    int p1 = 0, p2 = 0;
    for (int k = 0; k < nt; k++) {
        double m = mixed_mse_factor(it->tiers[k]);
        if (m <= mixed_mse_factor(soft_floor_wt) + 1e-9) p1 = k;
        if (m <= mixed_mse_factor(hard_floor_wt) + 1e-9) p2 = k;
    }
    it->pass1_max_step = p1;
    it->hard_max_step = p2 < p1 ? p1 : p2;

    double role_mult = 1.0;
    if (is_router) role_mult = 8.0;
    else if (is_lmhead) role_mult = 3.2;
    else if (is_embed) role_mult = 1.35;
    else if (is_kv) role_mult = 2.8;
    else if (is_attn) role_mult = 2.1;
    else if (is_shared) role_mult = 2.0;
    else if (is_down) role_mult = 1.85;
    else if (is_ex_dn) role_mult = 1.25;
    else if (is_ex_gu) role_mult = 0.75;

    double depth_mult = 1.0;
    if (it->layer_id >= 0 && nl > 0) {
        if (it->layer_id <= 1 || it->layer_id >= nl - 2) depth_mult = 1.65;
        else if (it->layer_id == 2 || it->layer_id == nl - 3) depth_mult = 1.25;
    }
    it->sensitivity = role_mult * depth_mult;
}

static void solve_mixed_bit_plan(MixedQuantItem *items, int n_items, uint64_t fixed_bytes,
                                 uint64_t budget_bytes, MixedQuantSummary *out_sum) {
    /* Normalize activation energy and weight energy by median across items */
    double *tmp = (double *)malloc((size_t)(n_items > 0 ? n_items : 1) * sizeof(double));
    if (tmp && n_items > 0) {
        int na = 0, nw = 0;
        for (int i = 0; i < n_items; i++) if (items[i].raw_act > 0.0) tmp[na++] = items[i].raw_act;
        double med_act = 1.0;
        if (na > 0) { qsort(tmp, (size_t)na, sizeof(double), cmp_double_asc); med_act = tmp[na / 2]; }
        if (med_act <= 1e-12) med_act = 1.0;
        for (int i = 0; i < n_items; i++) if (items[i].raw_wenergy > 0.0) tmp[nw++] = items[i].raw_wenergy;
        double med_w = 1.0;
        if (nw > 0) { qsort(tmp, (size_t)nw, sizeof(double), cmp_double_asc); med_w = tmp[nw / 2]; }
        if (med_w <= 1e-12) med_w = 1.0;
        for (int i = 0; i < n_items; i++) {
            double am = items[i].raw_act > 0.0 ? (items[i].raw_act / med_act) : 1.0;
            if (am < 0.25) am = 0.25; else if (am > 8.0) am = 8.0;
            double wm = items[i].raw_wenergy > 0.0 ? (items[i].raw_wenergy / med_w) : 1.0;
            if (wm < 0.40) wm = 0.40; else if (wm > 4.0) wm = 4.0;
            items[i].sensitivity *= am * wm;
        }
    }
    free(tmp);

    uint64_t cur_bytes = fixed_bytes;
    for (int i = 0; i < n_items; i++)
        cur_bytes += mixed_tensor_bytes(items[i].tiers[items[i].step], items[i].rows, items[i].cols);

    /* Pass 1 (soft floors) then Pass 2 (hard floors) */
    for (int pass = 0; pass < 2 && cur_bytes > budget_bytes; pass++) {
        for (;;) {
            if (cur_bytes <= budget_bytes) break;
            int best = -1;
            double best_slope = 1e300;
            for (int i = 0; i < n_items; i++) {
                int lim = (pass == 0) ? items[i].pass1_max_step : items[i].hard_max_step;
                if (items[i].step >= lim || items[i].step + 1 >= items[i].n_tiers) continue;
                int wt0 = items[i].tiers[items[i].step];
                int wt1 = items[i].tiers[items[i].step + 1];
                uint64_t b0 = mixed_tensor_bytes(wt0, items[i].rows, items[i].cols);
                uint64_t b1 = mixed_tensor_bytes(wt1, items[i].rows, items[i].cols);
                if (b1 >= b0) continue;
                double d_dist = items[i].sensitivity * (double)(items[i].rows * (int64_t)items[i].cols) *
                                (mixed_mse_factor(wt1) - mixed_mse_factor(wt0));
                double slope = d_dist / (double)(b0 - b1);
                if (slope < best_slope) { best_slope = slope; best = i; }
            }
            if (best < 0) break;
            uint64_t b0 = mixed_tensor_bytes(items[best].tiers[items[best].step], items[best].rows, items[best].cols);
            items[best].step++;
            uint64_t b1 = mixed_tensor_bytes(items[best].tiers[items[best].step], items[best].rows, items[best].cols);
            cur_bytes = cur_bytes - b0 + b1;
        }
    }

    /* Greedy upgrade sweep: use remaining slack for highest distortion-saved per extra byte */
    for (;;) {
        int best = -1;
        double best_gain = 0.0;
        for (int i = 0; i < n_items; i++) {
            if (items[i].step <= 0) continue;
            int wt_cur = items[i].tiers[items[i].step];
            int wt_up  = items[i].tiers[items[i].step - 1];
            uint64_t b_cur = mixed_tensor_bytes(wt_cur, items[i].rows, items[i].cols);
            uint64_t b_up  = mixed_tensor_bytes(wt_up, items[i].rows, items[i].cols);
            if (b_up <= b_cur || cur_bytes - b_cur + b_up > budget_bytes) continue;
            double d_save = items[i].sensitivity * (double)(items[i].rows * (int64_t)items[i].cols) *
                            (mixed_mse_factor(wt_cur) - mixed_mse_factor(wt_up));
            double gain = d_save / (double)(b_up - b_cur);
            if (gain > best_gain) { best_gain = gain; best = i; }
        }
        if (best < 0) break;
        uint64_t b_cur = mixed_tensor_bytes(items[best].tiers[items[best].step], items[best].rows, items[best].cols);
        items[best].step--;
        uint64_t b_up = mixed_tensor_bytes(items[best].tiers[items[best].step], items[best].rows, items[best].cols);
        cur_bytes = cur_bytes - b_cur + b_up;
    }

    if (out_sum) {
        memset(out_sum, 0, sizeof *out_sum);
        out_sum->budget_bytes = budget_bytes;
        out_sum->planned_bytes = cur_bytes;
        for (int i = 0; i < n_items; i++) {
            int wt = items[i].tiers[items[i].step];
            if (wt == WT_Q8) out_sum->cnt_q8++;
            else if (wt == WT_KF4) out_sum->cnt_kf4++;
            else if (wt == WT_Q4) out_sum->cnt_q4++;
            else if (wt == WT_Q3) out_sum->cnt_q3++;
            else if (wt == WT_Q2A) out_sum->cnt_q2++;
            else out_sum->cnt_other++;
        }
    }
}

static double mixed_sample_st_energy(const StTensor *t, int64_t rows, int cols) {
    if (!t || !t->data || rows <= 0 || cols <= 0) return 1.0;
    float *buf = (float *)malloc((size_t)cols * sizeof(float));
    if (!buf) return 1.0;
    int samples = rows < 16 ? (int)rows : 16;
    double sum2 = 0.0, max2 = 0.0;
    for (int s = 0; s < samples; s++) {
        int64_t r = (samples > 1) ? (s * (rows - 1)) / (samples - 1) : 0;
        decode_row_to_f32(t->data + (size_t)r * (size_t)cols * t->elem_size, t->dtype, cols, buf, 0);
        for (int c = 0; c < cols; c++) {
            double v2 = (double)buf[c] * (double)buf[c];
            sum2 += v2;
            if (v2 > max2) max2 = v2;
        }
    }
    free(buf);
    double rms2 = sum2 / ((double)samples * (double)cols + 1e-12);
    double ratio = max2 / (rms2 + 1e-12);
    if (ratio < 1.0) ratio = 1.0; else if (ratio > 64.0) ratio = 64.0;
    return rms2 * sqrt(ratio);
}

static int writer_add_mixed_provenance(VklmWriter *w, const MixedQuantSummary *ms,
                                       uint64_t vram_target, uint64_t size_target,
                                       char *err, size_t err_cap) {
    char prov[520];
    memset(prov, 0, sizeof prov);
    int n = snprintf(prov, sizeof prov - 8u,
                     "{\"schema\":\"vkllm.provenance/v1\",\"op\":\"auto_mixed_quant\","
                     "\"vram_target_bytes\":%llu,\"size_target_bytes\":%llu,"
                     "\"budget_bytes\":%llu,\"planned_bytes\":%llu,"
                     "\"counts\":{\"q8\":%d,\"kf4\":%d,\"q4\":%d,\"q3\":%d,\"q2\":%d}}",
                     (unsigned long long)vram_target, (unsigned long long)size_target,
                     (unsigned long long)ms->budget_bytes, (unsigned long long)ms->planned_bytes,
                     ms->cnt_q8, ms->cnt_kf4, ms->cnt_q4, ms->cnt_q3, ms->cnt_q2);
    if (n <= 0 || (size_t)n >= sizeof prov - 8u) return 0;
    size_t padded = ((size_t)n + 7u) & ~7u;
    uint64_t sh[4] = { (uint64_t)(padded / 8u), 0, 0, 0 };
    return writer_add_blob(w, "lab.provenance", WT_I64, 1, sh, prov, padded, err, err_cap);
}

int vkllm_convert_safetensors(const ConvertOptions *opt, char *err, size_t err_cap) {
    if (!opt || !opt->src_dir || !opt->src_dir[0] || !opt->out_path || !opt->out_path[0]) {
        set_err(err, err_cap, "ConvertOptions requires non-empty src_dir and out_path.");
        return -1;
    }
    if (is_gguf_path(opt->src_dir) || ends_with(opt->src_dir, ".gguf"))
        return vkllm_convert_gguf(opt, err, err_cap);
    if (!valid_quant_opt(opt->expert_type) || !valid_quant_opt(opt->dense_type)) {
        set_err(err, err_cap, "Unsupported quantization type (supported: WT_Q4, WT_KF4, WT_IQ4NL, WT_Q8, WT_Q3, WT_Q2A, WT_TQ2, WT_F32).");
        return -1;
    }

    double t0 = now_sec();

    /* P3.2: Detect Mistral-5 NemoChonk checkpoint (params.json + tekken.json) */
    {
        char nc_p[1200], nc_t[1200];
        if (join_path(nc_p, sizeof nc_p, opt->src_dir, "params.json") == 0 &&
            join_path(nc_t, sizeof nc_t, opt->src_dir, "tekken.json") == 0 &&
            file_exists_utf8(nc_p) && file_exists_utf8(nc_t)) {
            return convert_nemochonk_dir(opt, t0, err, err_cap);
        }
    }

    /* 1. Locate and parse config.json and tokenizer.json */
    char cfg_path[1200], tok_path[1200];
    if (join_path(cfg_path, sizeof cfg_path, opt->src_dir, "config.json") != 0 ||
        join_path(tok_path, sizeof tok_path, opt->src_dir, "tokenizer.json") != 0) {
        set_err(err, err_cap, "Source directory path is too long.");
        return -1;
    }
    if (!file_exists_utf8(cfg_path)) {
        set_err(err, err_cap,
                "No config.json found in '%s'. Point --convert at a HuggingFace model folder "
                "containing config.json, tokenizer.json, and .safetensors files.",
                opt->src_dir);
        return -1;
    }
    if (!file_exists_utf8(tok_path)) {
        set_err(err, err_cap,
                "No tokenizer.json found in '%s'. Point --convert at a HuggingFace model folder "
                "containing config.json, tokenizer.json, and .safetensors files.",
                opt->src_dir);
        return -1;
    }

    size_t cfg_len = 0, tok_len = 0;
    char *cfg_txt = read_whole_file(cfg_path, CONV_MAX_CFG_JSON, &cfg_len);
    if (!cfg_txt) { set_err(err, err_cap, "Failed to read '%s'.", cfg_path); return -1; }
    cJSON *cfg_json = cJSON_ParseWithLength(cfg_txt, cfg_len);
    free(cfg_txt);
    if (!cfg_json || !cJSON_IsObject(cfg_json)) {
        cJSON_Delete(cfg_json);
        set_err(err, err_cap, "Malformed JSON in '%s'.", cfg_path);
        return -1;
    }

    char *tok_txt = read_whole_file(tok_path, CONV_MAX_HDR_JSON, &tok_len);
    if (!tok_txt) {
        cJSON_Delete(cfg_json);
        set_err(err, err_cap, "Failed to read '%s'.", tok_path);
        return -1;
    }
    cJSON *tok_json = cJSON_ParseWithLength(tok_txt, tok_len);
    free(tok_txt);
    if (!tok_json || !cJSON_IsObject(tok_json)) {
        cJSON_Delete(cfg_json);
        cJSON_Delete(tok_json);
        set_err(err, err_cap, "Malformed JSON in '%s'.", tok_path);
        return -1;
    }

    if (!strcmp(j_str(cfg_json, "model_type", ""), "nemotron_h")) {
        int rc = convert_nemotron_h_v4(opt, cfg_json, tok_json, t0, err, err_cap);
        cJSON_Delete(cfg_json);
        cJSON_Delete(tok_json);
        return rc;
    }

    ModelCfg mc;
    if (build_model_cfg(&mc, cfg_json, err, err_cap) != 0) {
        cJSON_Delete(cfg_json);
        cJSON_Delete(tok_json);
        return -1;
    }

    ByteBuf tok_blob;
    if (build_tokenizer_blob(tok_json, &tok_blob, err, err_cap) != 0) {
        model_cfg_free(&mc);
        cJSON_Delete(cfg_json);
        cJSON_Delete(tok_json);
        return -1;
    }

    char *chat_tmpl = read_chat_template(opt->src_dir);
    apply_chat_settings(&mc, cfg_json, tok_json, chat_tmpl);
    free(chat_tmpl);
    cJSON_Delete(cfg_json);
    cJSON_Delete(tok_json);

    /* 2. Index and memory-map all safetensors shards */
    StIndex st;
    if (st_load_dir(&st, opt->src_dir, err, err_cap) != 0) {
        free(tok_blob.data);
        model_cfg_free(&mc);
        return -1;
    }

    /* 3. Initialize worker thread pool */
    int nthreads = opt->threads > 0 ? opt->threads : cpu_count();
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if (pool_size() <= 0) pool_init(nthreads);
    int max_threads = pool_size() > 0 ? pool_size() : 1;

    /* 4. Open atomic .part output file */
    VklmWriter w;
    uint64_t n_engram_bytes = mc.ple_layer >= 0 ? (mc.engram_rows * (uint64_t)mc.engram_rb) : 0;
    if (writer_open(&w, opt->out_path, n_engram_bytes, err, err_cap) != 0) {
        st_index_free(&st);
        free(tok_blob.data);
        model_cfg_free(&mc);
        return -1;
    }

    if (!opt->quiet) {
        fprintf(stderr, "convert: %s -> %s (%d shards, %d tensors, %d threads%s)\n",
                opt->src_dir, opt->out_path, st.n_shards, st.n_tensors, max_threads,
                opt->repack ? ", native WT_RP" : "");
    }

    int has_embed = 0, has_lm_head = 0, has_vision = 0, has_mtp = 0, has_mtp_norm = 0;
    uint64_t engram_done = 0;
    uint64_t total_src = 0, done_src = 0;
    double last_prog = 0.0;
    for (int i = 0; i < st.n_tensors; i++)
        if (!should_skip_tensor(&mc, st.tensors[i].norm_name)) total_src += st.tensors[i].nbytes;

    /* Wave ML4: Optional QDIMAT01 dense calibration & auto mixed-bit budget plan */
    QdimatData qdim;
    int has_qdim = (opt->dense_imatrix_path && opt->dense_imatrix_path[0] &&
                    qdimat_load(opt->dense_imatrix_path, &qdim) == 0);
    int *st_mixed_qt = NULL;
    int use_mixed = (opt->vram_target_bytes > 0 || opt->size_target_bytes > 0);
    uint64_t mixed_budget = mixed_weight_budget_bytes(opt->vram_target_bytes, opt->size_target_bytes);
    MixedQuantSummary mixed_sum;
    memset(&mixed_sum, 0, sizeof mixed_sum);
    if (use_mixed && st.n_tensors > 0) {
        st_mixed_qt = (int *)calloc((size_t)st.n_tensors, sizeof(int));
        MixedQuantItem *mitems = (MixedQuantItem *)calloc((size_t)st.n_tensors, sizeof(MixedQuantItem));
        int n_mitems = 0;
        uint64_t fixed_bytes = (uint64_t)sizeof(VkllmHeader) +
                               (uint64_t)(st.n_tensors + 8) * (uint64_t)sizeof(VkllmTensor) +
                               (uint64_t)tok_blob.len + 16384ULL;
        if (st_mixed_qt && mitems) {
            for (int i = 0; i < st.n_tensors; i++) {
                StTensor *t = &st.tensors[i];
                if (should_skip_tensor(&mc, t->norm_name)) continue;
                char nm[160];
                map_tensor_name(&mc, t->norm_name, nm, sizeof nm);
                int cols = t->ndim > 0 ? (int)t->shape[t->ndim - 1] : 0;
                int64_t rows = 1;
                for (int d = 0; d + 1 < t->ndim; d++) rows *= (int64_t)t->shape[d];
                int eligible = (t->ndim >= 2 && t->ndim <= 3 && (cols % QBLOCK) == 0 &&
                                t->dtype != ST_I64 && t->dtype != ST_I32 &&
                                !is_f32_key(nm) && !is_scalar_attn_gate(nm, t->ndim, t->shape) &&
                                !starts_with(nm, "visual.") && strstr(nm, ".ple.") == NULL &&
                                strstr(nm, "hyper_connection") == NULL && !starts_with(nm, "mtp."));
                if (!eligible) {
                    fixed_bytes += ((uint64_t)t->nbytes + 63ULL) & ~63ULL;
                    continue;
                }
                const QdimatRec *qr = has_qdim ? qdimat_find(&qdim, nm, cols) : NULL;
                double w_e = mixed_sample_st_energy(t, rows, cols);
                mixed_init_item(&mitems[n_mitems], i, nm, rows, cols, WT_F32,
                                mc.cfg[C_LAYERS], 0, qr ? qr->mean_x2 : 0.0, w_e);
                n_mitems++;
            }
            solve_mixed_bit_plan(mitems, n_mitems, fixed_bytes, mixed_budget, &mixed_sum);
            for (int k = 0; k < n_mitems; k++)
                st_mixed_qt[mitems[k].index] = mitems[k].tiers[mitems[k].step];
            /* Pre-scan shared-input Hadamard groups so siblings are always rotated consistently */
            if (!opt->no_hadamard) {
                int hb = had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK;
                for (int k = 0; k < n_mitems; k++) {
                    int qt_k = mitems[k].tiers[mitems[k].step];
                    if (qt_k != WT_Q2A && qt_k != WT_Q3 && qt_k != WT_TQ2) continue;
                    const char *tail = NULL;
                    int lid = mixed_parse_layer_tail(mitems[k].name, mc.cfg[C_LAYERS] < 256 ? mc.cfg[C_LAYERS] : 256, &tail);
                    if (lid < 0 || !tail || (mitems[k].cols % hb) != 0) continue;
                    uint32_t rbit = 0u;
                    if (!mc.is_mla && mc.cfg[C_IDX_HEADS] <= 0 && mitems[k].cols == mc.cfg[C_HIDDEN] &&
                        (!strcmp(tail, "self_attn.q_proj.weight") || !strcmp(tail, "self_attn.k_proj.weight") ||
                         !strcmp(tail, "self_attn.v_proj.weight") || !strcmp(tail, "self_attn.gate_proj.weight"))) rbit = HAD_BIT_ATTN_IN;
                    else if (!strcmp(tail, "self_attn.o_proj.weight") || !strcmp(tail, "linear_attn.out_proj.weight")) rbit = HAD_BIT_ATTN_OUT;
                    else if (!strcmp(tail, "mlp.gate_proj.weight") || !strcmp(tail, "mlp.up_proj.weight")) rbit = HAD_BIT_MLP_IN;
                    else if (!strcmp(tail, "mlp.down_proj.weight")) rbit = HAD_BIT_MLP_DOWN;
                    else if (!strcmp(tail, "mlp.experts.gate_up_proj")) rbit = HAD_BIT_EX_HOT_GU;
                    else if (!strcmp(tail, "mlp.experts.down_proj")) rbit = HAD_BIT_EX_HOT_DN;
                    if (rbit) { mc.had_masks[lid] |= rbit; mc.had_block = hb; }
                }
            }
            if (!opt->quiet) {
                fprintf(stderr, "mixed-quant: budget %.1f MB -> planned %.1f MB (Q8: %d, KF4: %d, Q4: %d, Q3: %d, Q2: %d)\n",
                        (double)mixed_sum.budget_bytes / 1e6, (double)mixed_sum.planned_bytes / 1e6,
                        mixed_sum.cnt_q8, mixed_sum.cnt_kf4, mixed_sum.cnt_q4, mixed_sum.cnt_q3, mixed_sum.cnt_q2);
            }
        }
        free(mitems);
    }

    int rc = conv_report_progress(opt, t0, &last_prog, 0, total_src, w.end, "Starting conversion...", 1, err, err_cap);

    /* 5. Pass A: stream per-expert split MoE groups (zero extra RAM copy!) */
    int n_experts = mc.cfg[C_EXPERTS];
    if (n_experts > 0) {
        for (int i = 0; i < st.n_tensors && rc == 0; i++) {
            StTensor *ti = &st.tensors[i];
            if (ti->consumed) continue;
            char prefix[128];
            int e0 = -1;
            if (parse_split_expert(ti->norm_name, prefix, sizeof prefix, &e0) < 0) continue;
            if (should_skip_tensor(&mc, ti->norm_name)) { ti->consumed = 1; continue; }

            StTensor **gates = (StTensor **)calloc((size_t)n_experts, sizeof(StTensor *));
            StTensor **ups   = (StTensor **)calloc((size_t)n_experts, sizeof(StTensor *));
            StTensor **downs = (StTensor **)calloc((size_t)n_experts, sizeof(StTensor *));
            if (!gates || !ups || !downs) {
                free(gates); free(ups); free(downs);
                set_err(err, err_cap, "Out of memory assembling MoE experts for '%s'.", prefix);
                rc = -1;
                break;
            }
            for (int j = i; j < st.n_tensors; j++) {
                StTensor *tj = &st.tensors[j];
                if (tj->consumed) continue;
                char p2[128];
                int ej = -1;
                int pk = parse_split_expert(tj->norm_name, p2, sizeof p2, &ej);
                if (pk < 0 || strcmp(p2, prefix) != 0) continue;
                if (ej >= 0 && ej < n_experts) {
                    if (pk == 0) gates[ej] = tj;
                    else if (pk == 1) ups[ej] = tj;
                    else downs[ej] = tj;
                }
                tj->consumed = 1;
            }
            int complete = 1;
            for (int e = 0; e < n_experts; e++) {
                if (!gates[e] || !ups[e] || !downs[e] ||
                    gates[e]->ndim != 2 || ups[e]->ndim != 2 || downs[e]->ndim != 2) {
                    complete = 0;
                    break;
                }
            }
            if (!complete) {
                free(gates); free(ups); free(downs);
                set_err(err, err_cap, "Incomplete split expert tensors for '%s' (expected %d experts).", prefix, n_experts);
                rc = -1;
                break;
            }

            if (starts_with(prefix, "mtp.")) has_mtp = 1;

            /* Emit <prefix>.gate_up_proj [E, 2*MI, D] */
            char gu_name[160], dn_name[160];
            snprintf(gu_name, sizeof gu_name, "%s.gate_up_proj", prefix);
            snprintf(dn_name, sizeof dn_name, "%s.down_proj", prefix);

            uint64_t mi = gates[0]->shape[0], d = gates[0]->shape[1];
            uint64_t gu_shape[4] = { (uint64_t)n_experts, 2 * mi, d, 0 };
            int gu_qt = select_qtype(gu_name, 3, gu_shape, ST_BF16, opt->dense_type, opt->expert_type);
            int gu_rp = (mi >= 4 && (mi % 4) == 0) && is_repack_eligible(gu_name, gu_qt, 3, gu_shape, opt->repack);
            int ex_lid = -1;
            if (starts_with(prefix, "layers.")) {
                char *ep = NULL;
                long v = strtol(prefix + 7, &ep, 10);
                if (ep && *ep == '.' && v >= 0 && v < mc.cfg[C_LAYERS] && v < 256) ex_lid = (int)v;
            }
            int hb_ex = had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK;
            int gu_had_blk = 0;
            uint32_t gu_had_seed = 0u;
            if (opt->hadamard && (gu_qt == WT_Q2A || gu_qt == WT_Q3 || gu_qt == WT_TQ2) &&
                ex_lid >= 0 && ((int)d % hb_ex) == 0) {
                gu_had_blk = hb_ex;
                gu_had_seed = had_role_seed(HAD_DEFAULT_SEED, ex_lid, HAD_BIT_EX_HOT_GU);
                mc.had_masks[ex_lid] |= HAD_BIT_EX_HOT_GU;
                mc.had_block = hb_ex;
            }
            uint64_t start_off = 0;
            if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { rc = -1; }
            for (int e = 0; e < n_experts && rc == 0; e++) {
                if (stream_quantize_rows_had(&w, gates[e]->data, gates[e]->dtype, gates[e]->elem_size,
                                             (int64_t)mi, (int)d, gu_qt, gu_rp, 0,
                                             gu_had_blk, gu_had_seed, NULL, max_threads, err, err_cap) != 0 ||
                    stream_quantize_rows_had(&w, ups[e]->data, ups[e]->dtype, ups[e]->elem_size,
                                             (int64_t)mi, (int)d, gu_qt, gu_rp, 0,
                                             gu_had_blk, gu_had_seed, NULL, max_threads, err, err_cap) != 0) {
                    rc = -1;
                } else {
                    done_src += gates[e]->nbytes + ups[e]->nbytes;
                    if (((e & 7) == 7 || e + 1 == n_experts) && opt->progress_cb) {
                        char msg[224];
                        snprintf(msg, sizeof msg, "Quantizing %s (%d / %d)", prefix, e + 1, n_experts);
                        if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                    }
                }
            }
            if (rc == 0) {
                uint32_t stored_qt = (uint32_t)(gu_rp ? weight_to_rp(gu_qt) : gu_qt);
                if (writer_add_dir(&w, gu_name, stored_qt, 3, gu_shape, start_off, w.end - start_off) != 0) {
                    set_err(err, err_cap, "Out of memory recording tensor '%s'.", gu_name);
                    rc = -1;
                }
            }

            /* Emit <prefix>.down_proj [E, D, MI] */
            if (rc == 0) {
                uint64_t dn_rows = downs[0]->shape[0], dn_cols = downs[0]->shape[1];
                uint64_t dn_shape[4] = { (uint64_t)n_experts, dn_rows, dn_cols, 0 };
                int dn_qt = select_qtype(dn_name, 3, dn_shape, ST_BF16, opt->dense_type, opt->expert_type);
                int dn_rp = is_repack_eligible(dn_name, dn_qt, 3, dn_shape, opt->repack);
                int dn_had_blk = 0;
                uint32_t dn_had_seed = 0u;
                if (opt->hadamard && (dn_qt == WT_Q2A || dn_qt == WT_Q3 || dn_qt == WT_TQ2) &&
                    ex_lid >= 0 && ((int)dn_cols % hb_ex) == 0) {
                    dn_had_blk = hb_ex;
                    dn_had_seed = had_role_seed(HAD_DEFAULT_SEED, ex_lid, HAD_BIT_EX_HOT_DN);
                    mc.had_masks[ex_lid] |= HAD_BIT_EX_HOT_DN;
                    mc.had_block = hb_ex;
                }
                if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { rc = -1; }
                for (int e = 0; e < n_experts && rc == 0; e++) {
                    if (stream_quantize_rows_had(&w, downs[e]->data, downs[e]->dtype, downs[e]->elem_size,
                                                 (int64_t)dn_rows, (int)dn_cols, dn_qt, dn_rp, 0,
                                                 dn_had_blk, dn_had_seed, NULL, max_threads, err, err_cap) != 0) {
                        rc = -1;
                    } else {
                        done_src += downs[e]->nbytes;
                        if (((e & 7) == 7 || e + 1 == n_experts) && opt->progress_cb) {
                            char msg[224];
                            snprintf(msg, sizeof msg, "Quantizing %s down (%d / %d)", prefix, e + 1, n_experts);
                            if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                        }
                    }
                }
                if (rc == 0) {
                    uint32_t stored_qt = (uint32_t)(dn_rp ? weight_to_rp(dn_qt) : dn_qt);
                    if (writer_add_dir(&w, dn_name, stored_qt, 3, dn_shape, start_off, w.end - start_off) != 0) {
                        set_err(err, err_cap, "Out of memory recording tensor '%s'.", dn_name);
                        rc = -1;
                    }
                }
            }

            free(gates); free(ups); free(downs);
        }
    }

    /* 5b. Pass A2: Ora qtip_trellis mul1 (*.trellis + *.sv + optional *.su -> WT_EXL3)
       and HAD128_IQ2_XXS embed_tokens (embed_tokens.qweight + embed_tokens.scales -> WT_Q8). */
    for (int i = 0; i < st.n_tensors && rc == 0; i++) {
        StTensor *tr = &st.tensors[i];
        if (tr->consumed || !ends_with(tr->norm_name, ".trellis")) continue;
        if (should_skip_tensor(&mc, tr->norm_name)) { tr->consumed = 1; continue; }
        size_t blen = strlen(tr->norm_name) - 8u;
        char base[160], sv_n[180], su_n[180], out_n[180], su_out_n[196];
        if (blen >= sizeof base - 10) continue;
        memcpy(base, tr->norm_name, blen); base[blen] = '\0';
        snprintf(sv_n, sizeof sv_n, "%s.sv", base);
        snprintf(su_n, sizeof su_n, "%s.su", base);
        StTensor *tsv = NULL, *tsu = NULL;
        for (int j = 0; j < st.n_tensors; j++) {
            if (!strcmp(st.tensors[j].norm_name, sv_n)) tsv = &st.tensors[j];
            else if (!strcmp(st.tensors[j].norm_name, su_n)) tsu = &st.tensors[j];
        }
        if (!tsv || tr->dtype != ST_I32 || tr->ndim != 2) {
            set_err(err, err_cap, "Invalid Ora EXL3 trellis tensor '%s' (missing .sv or non-I32 2D).", tr->norm_name);
            rc = -1; break;
        }
        int rows = (int)tsv->shape[0];
        int cols = (int)(tr->shape[0] * 16u);
        int k2 = rows > 0 ? (int)((tr->shape[1] * 4u) / (uint64_t)rows) : 0;
        if (rows <= 0 || (rows % 128) != 0 || cols <= 0 || (cols % 256) != 0 || !exl3_valid_k2(k2) ||
            (uint64_t)rows * (uint64_t)k2 != tr->shape[1] * 4u) {
            set_err(err, err_cap, "Invalid Ora EXL3 shape for '%s' (rows=%d cols=%d k2=%d).", tr->norm_name, rows, cols, k2);
            rc = -1; break;
        }
        tr->consumed = 1; tsv->consumed = 1;
        if (tsu) tsu->consumed = 1;
        char raw_w[180];
        snprintf(raw_w, sizeof raw_w, "%s.weight", base);
        map_tensor_name(&mc, raw_w, out_n, sizeof out_n);
        if (!strcmp(out_n, "lm_head.weight")) has_lm_head = 1;
        if (!strcmp(out_n, "embed_tokens.weight")) has_embed = 1;
        uint16_t *sv16 = (uint16_t *)malloc((size_t)rows * sizeof(uint16_t));
        float *tmpf = (float *)malloc((size_t)(rows > cols ? rows : cols) * sizeof(float));
        size_t rb = exl3_row_bytes(cols, k2);
        size_t dst_bytes = (size_t)rows * rb;
        uint8_t *dst_buf = (uint8_t *)malloc(dst_bytes);
        if (!sv16 || !tmpf || !dst_buf) {
            free(sv16); free(tmpf); free(dst_buf);
            set_err(err, err_cap, "Out of memory converting Ora EXL3 tensor '%s'.", out_n);
            rc = -1; break;
        }
        decode_row_to_f32(tsv->data, tsv->dtype, rows, tmpf, 0);
        for (int r = 0; r < rows; r++) sv16[r] = exl3_f32_to_f16(tmpf[r]);
        exl3_canonical_humming_to_strip((const uint32_t *)tr->data, rows, cols, k2, sv16, dst_buf);
        uint64_t sh[4] = { (uint64_t)rows, (uint64_t)cols, 0, 0 };
        if (writer_add_blob(&w, out_n, WT_EXL3, 2, sh, dst_buf, dst_bytes, err, err_cap) != 0) rc = -1;
        if (rc == 0 && tsu && (int)tsu->shape[0] == cols) {
            uint16_t *su16 = (uint16_t *)malloc((size_t)cols * sizeof(uint16_t));
            if (!su16) { set_err(err, err_cap, "Out of memory converting Ora .su '%s'.", su_n); rc = -1; }
            else {
                decode_row_to_f32(tsu->data, tsu->dtype, cols, tmpf, 0);
                for (int c = 0; c < cols; c++) su16[c] = exl3_f32_to_f16(tmpf[c]);
                snprintf(su_out_n, sizeof su_out_n, "%s.su", out_n);
                uint64_t sush[4] = { (uint64_t)cols, 0, 0, 0 };
                if (writer_add_blob(&w, su_out_n, WT_F16, 1, sush, su16, (size_t)cols * 2u, err, err_cap) != 0) rc = -1;
                free(su16);
            }
        }
        free(sv16); free(tmpf); free(dst_buf);
        done_src += tr->nbytes + tsv->nbytes + (tsu ? tsu->nbytes : 0);
    }
    if (rc == 0 && !has_embed) {
        StTensor *eqw = NULL, *esc = NULL;
        for (int i = 0; i < st.n_tensors; i++) {
            if (!strcmp(st.tensors[i].norm_name, "embed_tokens.qweight")) eqw = &st.tensors[i];
            else if (!strcmp(st.tensors[i].norm_name, "embed_tokens.scales")) esc = &st.tensors[i];
        }
        if (eqw && esc && eqw->ndim == 2 && (eqw->shape[1] * 4u) == (uint64_t)mc.cfg[C_HIDDEN]) {
            eqw->consumed = 1; esc->consumed = 1;
            int rows = (int)eqw->shape[0], cols = mc.cfg[C_HIDDEN];
            int grp = cols / 32;
            uint64_t start_off = 0;
            if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { rc = -1; }
            else {
                size_t qrb = weight_row_bytes(WT_Q8, cols);
                float *rowf = (float *)malloc((size_t)cols * sizeof(float));
                float *scf = (float *)malloc((size_t)grp * sizeof(float));
                uint8_t *qrow = (uint8_t *)malloc(qrb);
                if (!rowf || !scf || !qrow) { set_err(err, err_cap, "Out of memory decoding Ora embed_tokens."); rc = -1; }
                else {
                    static const float IQ2_LVL[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
                    for (int r = 0; r < rows && rc == 0; r++) {
                        decode_row_to_f32(esc->data + (size_t)r * (size_t)grp * esc->elem_size, esc->dtype, grp, scf, 0);
                        const uint8_t *qp = eqw->data + (size_t)r * (size_t)(cols / 4);
                        for (int c = 0; c < cols; c++) {
                            uint8_t code = (qp[c >> 2] >> ((c & 3) * 2)) & 3u;
                            rowf[c] = IQ2_LVL[code] * scf[c >> 5];
                        }
                        for (int c = 0; c < cols; c += 128) exl3_fwht128(rowf + c);
                        quant_row_q8(rowf, cols, qrow);
                        if (writer_write_chunk(&w, qrow, qrb, err, err_cap) != 0) rc = -1;
                    }
                    if (rc == 0) {
                        uint64_t sh[4] = { (uint64_t)rows, (uint64_t)cols, 0, 0 };
                        if (writer_add_dir(&w, "embed_tokens.weight", WT_Q8, 2, sh, start_off, w.end - start_off) != 0) rc = -1;
                        else has_embed = 1;
                    }
                }
                free(rowf); free(scf); free(qrow);
            }
        }
    }

    /* 6. Pass B: stream all remaining tensors */
    for (int i = 0; i < st.n_tensors && rc == 0; i++) {
        StTensor *t = &st.tensors[i];
        if (t->consumed) continue;
        t->consumed = 1;

        if (should_skip_tensor(&mc, t->norm_name)) continue;

        /* Engram shard? */
        int shard = 0;
        if (mc.ple_layer >= 0 && parse_engram_shard(t->norm_name, &shard)) {
            if (write_engram_shard(&w, &mc, t, shard, max_threads, err, err_cap) != 0) { rc = -1; break; }
            engram_done += t->shape[0];
            continue;
        }

        char name[160];
        map_tensor_name(&mc, t->norm_name, name, sizeof name);

        if (!strcmp(name, "embed_tokens.weight")) {
            has_embed = 1;
            if (t->ndim == 2 && t->shape[0] > 0 && (int32_t)t->shape[0] != mc.cfg[C_VOCAB])
                mc.cfg[C_VOCAB] = (int32_t)t->shape[0];
        }
        if (!strcmp(name, "lm_head.weight")) has_lm_head = 1;
        if (starts_with(name, "visual.")) has_vision = 1;
        if (starts_with(name, "mtp.")) has_mtp = 1;
        if (!strcmp(name, "mtp.pre_fc_norm_embedding.weight")) has_mtp_norm = 1;

        if (mc.is_mla && ends_with(name, ".self_attn.kv_b_proj.weight") && t->ndim == 2) {
            int nh = mc.cfg[C_HEADS];
            int kvr = (int)mc.mla_params[1], dn = (int)mc.mla_params[2], vd = (int)mc.mla_params[4];
            if ((int64_t)t->shape[0] != (int64_t)nh * (dn + vd) || (int64_t)t->shape[1] != kvr) {
                set_err(err, err_cap, "Unexpected MLA kv_b_proj shape [%llu,%llu] for '%s'.",
                        (unsigned long long)t->shape[0], (unsigned long long)t->shape[1], name);
                rc = -1; break;
            }
            float *full_f32 = (float *)malloc((size_t)nh * (size_t)(dn + vd) * (size_t)kvr * sizeof(float));
            float *kb_f32 = (float *)malloc((size_t)nh * (size_t)kvr * (size_t)dn * sizeof(float));
            float *vb_f32 = (float *)malloc((size_t)nh * (size_t)vd * (size_t)kvr * sizeof(float));
            if (!full_f32 || !kb_f32 || !vb_f32) {
                free(full_f32); free(kb_f32); free(vb_f32);
                set_err(err, err_cap, "Out of memory splitting MLA kv_b_proj."); rc = -1; break;
            }
            for (int64_t r = 0; r < (int64_t)t->shape[0]; r++)
                decode_row_to_f32(t->data + (size_t)r * (size_t)kvr * t->elem_size, t->dtype, kvr, full_f32 + (size_t)r * kvr, 0);
            for (int h = 0; h < nh; h++) {
                const float *hk = full_f32 + (size_t)h * (dn + vd) * kvr;
                const float *hv = hk + (size_t)dn * kvr;
                float *dst_k = kb_f32 + (size_t)h * kvr * dn;
                float *dst_v = vb_f32 + (size_t)h * vd * kvr;
                for (int j = 0; j < dn; j++)
                    for (int r = 0; r < kvr; r++)
                        dst_k[(size_t)r * dn + j] = hk[(size_t)j * kvr + r];
                memcpy(dst_v, hv, sizeof(float) * (size_t)vd * (size_t)kvr);
            }
            free(full_f32);
            char kb_name[160], vb_name[160];
            snprintf(kb_name, sizeof kb_name, "%s", name); replace_substr(kb_name, sizeof kb_name, "kv_b_proj.weight", "k_b_proj.weight");
            snprintf(vb_name, sizeof vb_name, "%s", name); replace_substr(vb_name, sizeof vb_name, "kv_b_proj.weight", "v_b_proj.weight");
            uint64_t ksh[4] = {(uint64_t)nh * kvr, (uint64_t)dn, 0, 0};
            uint64_t vsh[4] = {(uint64_t)nh * vd, (uint64_t)kvr, 0, 0};
            int kqt = select_qtype(kb_name, 2, ksh, ST_F32, opt->dense_type, opt->expert_type);
            int vqt = select_qtype(vb_name, 2, vsh, ST_F32, opt->dense_type, opt->expert_type);
            uint64_t off_k = 0, off_v = 0;
            if (writer_begin_tensor(&w, &off_k, err, err_cap) != 0 ||
                stream_quantize_rows(&w, (const uint8_t *)kb_f32, ST_F32, 4, (int64_t)ksh[0], dn, kqt, 0, 0, max_threads, err, err_cap) != 0 ||
                writer_add_dir(&w, kb_name, (uint32_t)kqt, 2, ksh, off_k, w.end - off_k) != 0 ||
                writer_begin_tensor(&w, &off_v, err, err_cap) != 0 ||
                stream_quantize_rows(&w, (const uint8_t *)vb_f32, ST_F32, 4, (int64_t)vsh[0], kvr, vqt, 0, 0, max_threads, err, err_cap) != 0 ||
                writer_add_dir(&w, vb_name, (uint32_t)vqt, 2, vsh, off_v, w.end - off_v) != 0) {
                free(kb_f32); free(vb_f32); rc = -1; break;
            }
            free(kb_f32); free(vb_f32);
            done_src += t->nbytes;
            continue;
        }
        if (mc.is_mla && mc.is_mla_neox && t->ndim == 2 &&
            (ends_with(name, ".self_attn.kv_a_proj_with_mqa.weight") ||
             ends_with(name, ".self_attn.q_proj.weight") ||
             ends_with(name, ".self_attn.q_b_proj.weight"))) {
            int nh = mc.cfg[C_HEADS];
            int kvr = (int)mc.mla_params[1], dn = (int)mc.mla_params[2], dr = (int)mc.mla_params[3];
            int64_t R = (int64_t)t->shape[0], C = (int64_t)t->shape[1];
            float *fbuf = (float *)malloc((size_t)R * (size_t)C * sizeof(float));
            if (!fbuf) { set_err(err, err_cap, "Out of memory permuting MLA NeoX RoPE rows."); rc = -1; break; }
            int is_kva = ends_with(name, ".self_attn.kv_a_proj_with_mqa.weight");
            for (int64_t dst_r = 0; dst_r < R; dst_r++) {
                int64_t src_r = dst_r;
                if (is_kva && dst_r >= kvr && dst_r < kvr + dr) {
                    int64_t j = dst_r - kvr;
                    src_r = kvr + ((j & 1) ? (dr / 2 + j / 2) : (j / 2));
                } else if (!is_kva && R == (int64_t)nh * (dn + dr)) {
                    int64_t h = dst_r / (dn + dr), off = dst_r % (dn + dr);
                    if (off >= dn) {
                        int64_t j = off - dn;
                        src_r = h * (dn + dr) + dn + ((j & 1) ? (dr / 2 + j / 2) : (j / 2));
                    }
                }
                decode_row_to_f32(t->data + (size_t)src_r * (size_t)C * t->elem_size, t->dtype, (int)C, fbuf + (size_t)dst_r * (size_t)C, 0);
            }
            uint64_t psh[4] = { t->shape[0], t->shape[1], 0, 0 };
            int pqt = select_qtype(name, 2, psh, ST_F32, opt->dense_type, opt->expert_type);
            uint64_t poff = 0;
            if (writer_begin_tensor(&w, &poff, err, err_cap) != 0 ||
                stream_quantize_rows(&w, (const uint8_t *)fbuf, ST_F32, 4, R, (int)C, pqt, 0, 0, max_threads, err, err_cap) != 0 ||
                writer_add_dir(&w, name, (uint32_t)pqt, 2, psh, poff, w.end - poff) != 0) {
                free(fbuf); rc = -1; break;
            }
            free(fbuf);
            done_src += t->nbytes;
            continue;
        }

        int ndim = t->ndim;
        uint64_t shape[4] = { 0, 0, 0, 0 };
        if (ndim > 2 && starts_with(name, "visual.")) {
            uint64_t flat = 1;
            for (int d = 1; d < ndim; d++) flat *= t->shape[d];
            shape[0] = t->shape[0];
            shape[1] = flat;
            ndim = 2;
        } else if (ndim <= 4) {
            for (int d = 0; d < ndim; d++) shape[d] = t->shape[d];
        } else {
            set_err(err, err_cap, "Unsupported tensor rank %d for '%s'.", ndim, t->raw_name);
            rc = -1; break;
        }

        int qt = (st_mixed_qt && st_mixed_qt[i] > 0)
                     ? st_mixed_qt[i]
                     : select_qtype(name, ndim, shape, t->dtype, opt->dense_type, opt->expert_type);
        if (qt == WT_I64) {
            if (t->dtype == ST_I64) {
                if (writer_add_blob(&w, name, WT_I64, ndim, shape, t->data, (size_t)t->nbytes, err, err_cap) != 0) {
                    rc = -1; break;
                }
            } else {
                uint64_t numel = t->nbytes / 4;
                int64_t *tmp = (int64_t *)malloc((size_t)numel * sizeof(int64_t));
                if (!tmp) { set_err(err, err_cap, "Out of memory widening I32 tensor '%s'.", name); rc = -1; break; }
                const int32_t *src32 = (const int32_t *)t->data;
                for (uint64_t k = 0; k < numel; k++) tmp[k] = (int64_t)src32[k];
                int wr = writer_add_blob(&w, name, WT_I64, ndim, shape, tmp, (size_t)numel * 8, err, err_cap);
                free(tmp);
                if (wr != 0) { rc = -1; break; }
            }
            continue;
        }

        int do_rp = is_repack_eligible(name, qt, ndim, shape, opt->repack);
        int norm_shift = needs_norm_shift(&mc, name);
        int cols = (int)shape[ndim - 1];
        int64_t rows = 1;
        for (int d = 0; d < ndim - 1; d++) rows *= (int64_t)shape[d];
        int had_blk = 0;
        uint32_t had_rseed = 0u;
        int base_qt = (st_mixed_qt && st_mixed_qt[i] > 0) ? qt :
                      ((strstr(name, ".mlp.experts.") != NULL) ? opt->expert_type : opt->dense_type);
        int want_had = (opt->hadamard && (base_qt == WT_Q2A || base_qt == WT_Q3 || base_qt == WT_TQ2)) ||
                       (use_mixed && !opt->no_hadamard && mc.had_block > 0);
        if (want_had) {
            int hb = had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK;
            int lid = -1;
            const char *tail = NULL;
            if (starts_with(name, "layers.")) {
                char *ep = NULL;
                long v = strtol(name + 7, &ep, 10);
                if (ep && *ep == '.' && v >= 0 && v < mc.cfg[C_LAYERS] && v < 256) { lid = (int)v; tail = ep + 1; }
            }
            if (lid >= 0 && tail && (cols % hb) == 0) {
                uint32_t rbit = 0u;
                if (!mc.is_mla && mc.cfg[C_IDX_HEADS] <= 0 && cols == mc.cfg[C_HIDDEN] &&
                    (!strcmp(tail, "self_attn.q_proj.weight") || !strcmp(tail, "self_attn.k_proj.weight") ||
                     !strcmp(tail, "self_attn.v_proj.weight") || !strcmp(tail, "self_attn.gate_proj.weight"))) rbit = HAD_BIT_ATTN_IN;
                else if (!strcmp(tail, "self_attn.o_proj.weight") || !strcmp(tail, "linear_attn.out_proj.weight")) rbit = HAD_BIT_ATTN_OUT;
                else if (!strcmp(tail, "mlp.gate_proj.weight") || !strcmp(tail, "mlp.up_proj.weight")) rbit = HAD_BIT_MLP_IN;
                else if (!strcmp(tail, "mlp.down_proj.weight")) rbit = HAD_BIT_MLP_DOWN;
                else if (!strcmp(tail, "mlp.experts.gate_up_proj")) rbit = HAD_BIT_EX_HOT_GU;
                else if (!strcmp(tail, "mlp.experts.down_proj")) rbit = HAD_BIT_EX_HOT_DN;
                if (rbit && (!use_mixed || (mc.had_masks[lid] & rbit))) {
                    had_blk = hb;
                    had_rseed = had_role_seed(HAD_DEFAULT_SEED, lid, rbit);
                    mc.had_masks[lid] |= rbit;
                    mc.had_block = hb;
                }
            }
        }

        float *imp_buf = NULL;
        if (has_qdim) {
            const QdimatRec *qr = qdimat_find(&qdim, name, cols);
            if (qr && qr->col_imp) {
                imp_buf = (float *)malloc((size_t)cols * sizeof(float));
                if (imp_buf) mixed_normalize_imp(qr->col_imp, cols, had_blk, imp_buf);
            }
        }
        uint64_t start_off = 0;
        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { free(imp_buf); rc = -1; break; }
        if (stream_quantize_rows_had(&w, t->data, t->dtype, t->elem_size, rows, cols,
                                     qt, do_rp, norm_shift, had_blk, had_rseed, imp_buf,
                                     max_threads, err, err_cap) != 0) {
            free(imp_buf); rc = -1; break;
        }
        free(imp_buf);
        uint32_t stored_qt = (uint32_t)(do_rp ? weight_to_rp(qt) : qt);
        if (writer_add_dir(&w, name, stored_qt, ndim, shape, start_off, w.end - start_off) != 0) {
            set_err(err, err_cap, "Out of memory recording tensor '%s'.", name);
            rc = -1; break;
        }

        done_src += t->nbytes;
        if (opt->progress_cb) {
            char msg[128];
            snprintf(msg, sizeof msg, "Quantizing tensor %d / %d", i + 1, st.n_tensors);
            if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) {
                rc = -1; break;
            }
        }
        if (!opt->quiet && ((i + 1) % 64 == 0 || i + 1 == st.n_tensors)) {
            fprintf(stderr, "\rconvert: %d/%d tensors (%.2f GB)   ",
                    i + 1, st.n_tensors, (double)w.end / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0) {
        if (!has_embed) {
            set_err(err, err_cap, "Checkpoint is missing embed_tokens.weight.");
            rc = -1;
        } else if (!has_lm_head && !mc.tied_embeddings) {
            set_err(err, err_cap, "Checkpoint is missing lm_head.weight (and tie_word_embeddings is false).");
            rc = -1;
        }
    }

    /* 7. Finalize metadata & auxiliary tensors (Engram dir, default_system, RoPE tables) */
    if (rc == 0) {
        mc.cfg[C_MTP_LAYERS] = (has_mtp && has_mtp_norm) ? 1 : 0;
        if (!has_vision) mc.cfg[C_V_DEPTH] = 0;
        if (mc.ple_layer >= 0) {
            char ename[96];
            snprintf(ename, sizeof ename, "layers.%d.ple.engram.weight", mc.ple_layer);
            uint64_t eshape[4] = { mc.engram_rows, (uint64_t)mc.engram_dim, 0, 0 };
            if (writer_add_dir(&w, ename, (uint32_t)mc.engram_q, 2, eshape,
                               w.engram_off, mc.engram_rows * (uint64_t)mc.engram_rb) != 0) {
                set_err(err, err_cap, "Out of memory recording Engram directory entry.");
                rc = -1;
            }
            (void)engram_done;
        }
    }
    if (rc == 0 && mc.is_si && !mc.default_system) mc.default_system = xstrdup("Reasoning effort: medium");
    if (rc == 0 && mc.default_system && mc.default_system[0]) {
        size_t slen = strlen(mc.default_system);
        int64_t *sb = (int64_t *)malloc(slen * sizeof(int64_t));
        if (!sb) { set_err(err, err_cap, "Out of memory writing chat.default_system."); rc = -1; }
        else {
            for (size_t k = 0; k < slen; k++) sb[k] = (int64_t)(uint8_t)mc.default_system[k];
            uint64_t sh[4] = { (uint64_t)slen, 0, 0, 0 };
            if (writer_add_blob(&w, "chat.default_system", WT_I64, 1, sh, sb, slen * 8, err, err_cap) != 0) rc = -1;
            free(sb);
        }
    }
    if (rc == 0 && mc.rope_extra_vals && mc.rope_extra_len > 0) {
        uint64_t sh[4] = { (uint64_t)mc.rope_extra_len, 0, 0, 0 };
        if (writer_add_blob(&w, mc.rope_extra_name, WT_F32, 1, sh,
                            mc.rope_extra_vals, (size_t)mc.rope_extra_len * 4, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.rope_inv_freq_g && mc.rope_inv_g_len > 0) {
        uint64_t sh[4] = { (uint64_t)mc.rope_inv_g_len, 0, 0, 0 };
        if (writer_add_blob(&w, "rope.inv_freq_g", WT_F32, 1, sh,
                            mc.rope_inv_freq_g, (size_t)mc.rope_inv_g_len * 4, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.is_mla) {
        uint64_t sh[4] = { 16, 0, 0, 0 };
        if (writer_add_blob(&w, "mla.params", WT_F32, 1, sh, mc.mla_params, sizeof mc.mla_params, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.is_muse) {
        uint64_t sh4[4] = { 4, 0, 0, 0 };
        uint64_t shl[4] = { (uint64_t)mc.cfg[C_LAYERS], 0, 0, 0 };
        if (writer_add_blob(&w, "muse.params", WT_F32, 1, sh4, mc.muse_params, sizeof mc.muse_params, err, err_cap) != 0 ||
            writer_add_blob(&w, "muse.layer_rope", WT_F32, 1, shl, mc.muse_layer_rope, (size_t)mc.cfg[C_LAYERS] * sizeof(float), err, err_cap) != 0) {
            rc = -1;
        }
        int nl = mc.cfg[C_LAYERS], hd = mc.cfg[C_HEAD_DIM];
        float *qn = (float *)malloc((size_t)hd * sizeof(float));
        float *kn = (float *)calloc((size_t)hd, sizeof(float));
        if (!qn || !kn) { set_err(err, err_cap, "Out of memory synthesizing Muse Q/K norms."); rc = -1; }
        else {
            float qval = mc.muse_params[3] - 1.0f;
            for (int d = 0; d < hd; d++) qn[d] = qval;
            uint64_t shd[4] = { (uint64_t)hd, 0, 0, 0 };
            for (int l = 0; l < nl && rc == 0; l++) {
                char qname[96], kname[96];
                snprintf(qname, sizeof qname, "layers.%d.self_attn.q_norm.weight", l);
                snprintf(kname, sizeof kname, "layers.%d.self_attn.k_norm.weight", l);
                int has_q = 0, has_k = 0;
                for (uint32_t di = 0; di < w.n_dir; di++) {
                    if (!strcmp(w.dir[di].name, qname)) has_q = 1;
                    else if (!strcmp(w.dir[di].name, kname)) has_k = 1;
                }
                if (!has_q && writer_add_blob(&w, qname, WT_F32, 1, shd, qn, (size_t)hd * sizeof(float), err, err_cap) != 0) rc = -1;
                if (rc == 0 && !has_k && writer_add_blob(&w, kname, WT_F32, 1, shd, kn, (size_t)hd * sizeof(float), err, err_cap) != 0) rc = -1;
            }
        }
        free(qn); free(kn);
    }
    if (rc == 0 && mc.rope_inv_freq && mc.rope_inv_len > 0) {
        uint64_t sh[4] = { (uint64_t)mc.rope_inv_len, 0, 0, 0 };
        if (writer_add_blob(&w, "rope.inv_freq", WT_F32, 1, sh,
                            mc.rope_inv_freq, (size_t)mc.rope_inv_len * 4, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.had_block > 0) {
        int nl = mc.cfg[C_LAYERS];
        int any_had = 0;
        for (int l = 0; l < nl && l < 256; l++) if (mc.had_masks[l]) { any_had = 1; break; }
        if (any_had) {
            int64_t *hm = (int64_t *)calloc((size_t)nl * 3u, sizeof(int64_t));
            if (!hm) { set_err(err, err_cap, "Out of memory writing hadamard.map."); rc = -1; }
            else {
                for (int l = 0; l < nl && l < 256; l++) {
                    hm[l * 3 + 0] = (int64_t)mc.had_masks[l];
                    hm[l * 3 + 1] = (int64_t)mc.had_block;
                    hm[l * 3 + 2] = (int64_t)HAD_DEFAULT_SEED;
                }
                uint64_t sh[4] = { (uint64_t)nl, 3u, 0, 0 };
                if (writer_add_blob(&w, "hadamard.map", WT_I64, 2, sh, hm, (size_t)nl * 3u * 8u, err, err_cap) != 0) rc = -1;
                free(hm);
            }
        }
    }

    if (rc == 0 && use_mixed) {
        if (writer_add_mixed_provenance(&w, &mixed_sum, opt->vram_target_bytes, opt->size_target_bytes,
                                        err, err_cap) != 0) rc = -1;
    }

    if (rc == 0) {
        uint64_t final_bytes = w.end;
        rc = writer_finish(&w, opt->out_path, &mc, &tok_blob, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            double dt = now_sec() - t0;
            fprintf(stderr, "\rconvert: done %s (%.2f GB in %.1fs)\n",
                    opt->out_path, (double)final_bytes / 1e9, dt);
        }
    }
    if (rc != 0) writer_abort(&w);

    free(st_mixed_qt);
    if (has_qdim) qdimat_free(&qdim);
    st_index_free(&st);
    free(tok_blob.data);
    model_cfg_free(&mc);
    return rc;
}

int vkllm_preflight_safetensors_json(const char *json_text, size_t json_len, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!json_text || json_len == 0) {
        set_err(err, err_cap, "Empty config.json.");
        return -1;
    }
    cJSON *cfg_json = cJSON_ParseWithLength(json_text, json_len);
    if (!cfg_json || !cJSON_IsObject(cfg_json)) {
        cJSON_Delete(cfg_json);
        set_err(err, err_cap, "Malformed config.json in HuggingFace repository.");
        return -1;
    }
    if (!strcmp(j_str(cfg_json, "model_type", ""), "nemotron_h")) {
        int rc = preflight_nemotron_h_cfg(cfg_json, NULL, err, err_cap);
        cJSON_Delete(cfg_json);
        return rc;
    }
    ModelCfg mc;
    int rc = build_model_cfg(&mc, cfg_json, err, err_cap);
    model_cfg_free(&mc);
    cJSON_Delete(cfg_json);
    return rc;
}

/* ============================================================================
 * Native C11 Streaming .gguf -> .vklm v2 Converter
 * ============================================================================ */

enum {
    GG_V_U8 = 0, GG_V_I8 = 1, GG_V_U16 = 2, GG_V_I16 = 3,
    GG_V_U32 = 4, GG_V_I32 = 5, GG_V_F32 = 6, GG_V_BOOL = 7,
    GG_V_STR = 8, GG_V_ARR = 9, GG_V_U64 = 10, GG_V_I64 = 11, GG_V_F64 = 12
};

enum {
    GG_T_F32 = 0, GG_T_F16 = 1, GG_T_Q4_0 = 2, GG_T_Q4_1 = 3,
    GG_T_Q5_0 = 6, GG_T_Q5_1 = 7, GG_T_Q8_0 = 8,
    GG_T_Q2_K = 10, GG_T_Q3_K = 11, GG_T_Q4_K = 12, GG_T_Q5_K = 13, GG_T_Q6_K = 14,
    GG_T_IQ2_XXS = 16, GG_T_IQ2_XS = 17, GG_T_IQ3_XXS = 18, GG_T_IQ1_S = 19,
    GG_T_IQ4_NL = 20, GG_T_IQ3_S = 21, GG_T_IQ2_S = 22, GG_T_IQ4_XS = 23,
    GG_T_IQ1_M = 29, GG_T_BF16 = 30,
    GG_T_TQ1_0 = 34, GG_T_TQ2_0 = 35, GG_T_I2_S = 36,
    GG_T_MXFP4 = 39, GG_T_NVFP4 = 40
};

static const int8_t CONV_IQ4NL_VALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static uint16_t gg_rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t gg_rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t gg_rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float    gg_rdf32(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }
static double   gg_rdf64(const uint8_t *p) { double v; memcpy(&v, p, 8); return v; }

static int gg_type_info(uint32_t t, int *blk_elems, size_t *blk_bytes, const char **name_out) {
    int be = 0; size_t bb = 0; const char *nm = "unknown";
    switch (t) {
    case GG_T_F32:    be = 1;   bb = 4;   nm = "F32";    break;
    case GG_T_F16:    be = 1;   bb = 2;   nm = "F16";    break;
    case GG_T_BF16:   be = 1;   bb = 2;   nm = "BF16";   break;
    case GG_T_Q4_0:   be = 32;  bb = 18;  nm = "Q4_0";   break;
    case GG_T_Q4_1:   be = 32;  bb = 20;  nm = "Q4_1";   break;
    case GG_T_Q5_0:   be = 32;  bb = 22;  nm = "Q5_0";   break;
    case GG_T_Q5_1:   be = 32;  bb = 24;  nm = "Q5_1";   break;
    case GG_T_Q8_0:   be = 32;  bb = 34;  nm = "Q8_0";   break;
    case GG_T_Q2_K:   be = 256; bb = 84;  nm = "Q2_K";   break;
    case GG_T_Q3_K:   be = 256; bb = 110; nm = "Q3_K";   break;
    case GG_T_Q4_K:   be = 256; bb = 144; nm = "Q4_K";   break;
    case GG_T_Q5_K:   be = 256; bb = 176; nm = "Q5_K";   break;
    case GG_T_Q6_K:    be = 256; bb = 210; nm = "Q6_K";    break;
    case GG_T_IQ2_XXS: be = 256; bb = 66;  nm = "IQ2_XXS"; break;
    case GG_T_IQ2_XS:  be = 256; bb = 74;  nm = "IQ2_XS";  break;
    case GG_T_IQ3_XXS: be = 256; bb = 98;  nm = "IQ3_XXS"; break;
    case GG_T_IQ1_S:   be = 256; bb = 50;  nm = "IQ1_S";   break;
    case GG_T_IQ4_NL:  be = 32;  bb = 18;  nm = "IQ4_NL";  break;
    case GG_T_IQ3_S:   be = 256; bb = 110; nm = "IQ3_S";   break;
    case GG_T_IQ2_S:   be = 256; bb = 82;  nm = "IQ2_S";   break;
    case GG_T_IQ4_XS:  be = 256; bb = 136; nm = "IQ4_XS";  break;
    case GG_T_IQ1_M:   be = 256; bb = 56;  nm = "IQ1_M";   break;
    case GG_T_TQ1_0:   be = 256; bb = 54;  nm = "TQ1_0";   break;
    case GG_T_TQ2_0:   be = 256; bb = 66;  nm = "TQ2_0";   break;
    case GG_T_I2_S:    be = 128; bb = 32;  nm = "I2_S";    break;
    case GG_T_MXFP4:   be = 32;  bb = 17;  nm = "MXFP4";   break;
    case GG_T_NVFP4:   be = 32;  bb = 18;  nm = "NVFP4";   break;
    default:
        if (name_out) *name_out = nm;
        return -1;
    }
    if (blk_elems) *blk_elems = be;
    if (blk_bytes) *blk_bytes = bb;
    if (name_out)  *name_out = nm;
    return 0;
}

static size_t gg_row_bytes(uint32_t t, int cols) {
    int be = 0; size_t bb = 0;
    if (cols <= 0 || gg_type_info(t, &be, &bb, NULL) != 0 || (cols % be) != 0) return 0;
    return ((size_t)cols / (size_t)be) * bb;
}

static void gg_decode_row_to_f32(const uint8_t *src, uint32_t gtype, int cols, float *dst, int norm_shift) {
    switch (gtype) {
    case GG_T_F32:
        memcpy(dst, src, (size_t)cols * 4);
        break;
    case GG_T_F16:
        for (int i = 0; i < cols; i++) dst[i] = conv_f16_to_f32(gg_rd16(src + (size_t)i * 2));
        break;
    case GG_T_BF16:
        for (int i = 0; i < cols; i++) dst[i] = conv_bf16_to_f32(gg_rd16(src + (size_t)i * 2));
        break;
    case GG_T_Q4_0:
        for (int b = 0; b < cols; b += 32, src += 18) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *q = src + 2;
            for (int j = 0; j < 16; j++) {
                dst[b + j]      = (float)((int)(q[j] & 0x0Fu) - 8) * d;
                dst[b + j + 16] = (float)((int)(q[j] >> 4) - 8) * d;
            }
        }
        break;
    case GG_T_Q4_1:
        for (int b = 0; b < cols; b += 32, src += 20) {
            float d = conv_f16_to_f32(gg_rd16(src));
            float m = conv_f16_to_f32(gg_rd16(src + 2));
            const uint8_t *q = src + 4;
            for (int j = 0; j < 16; j++) {
                dst[b + j]      = (float)(q[j] & 0x0Fu) * d + m;
                dst[b + j + 16] = (float)(q[j] >> 4) * d + m;
            }
        }
        break;
    case GG_T_Q5_0:
        for (int b = 0; b < cols; b += 32, src += 22) {
            float d = conv_f16_to_f32(gg_rd16(src));
            uint32_t qh = gg_rd32(src + 2);
            const uint8_t *q = src + 6;
            for (int j = 0; j < 16; j++) {
                int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                dst[b + j]      = (float)((int)((q[j] & 0x0Fu) | (uint32_t)xh0) - 16) * d;
                dst[b + j + 16] = (float)((int)((q[j] >> 4) | (uint32_t)xh1) - 16) * d;
            }
        }
        break;
    case GG_T_Q5_1:
        for (int b = 0; b < cols; b += 32, src += 24) {
            float d = conv_f16_to_f32(gg_rd16(src));
            float m = conv_f16_to_f32(gg_rd16(src + 2));
            uint32_t qh = gg_rd32(src + 4);
            const uint8_t *q = src + 8;
            for (int j = 0; j < 16; j++) {
                int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                dst[b + j]      = (float)((q[j] & 0x0Fu) | (uint32_t)xh0) * d + m;
                dst[b + j + 16] = (float)((q[j] >> 4) | (uint32_t)xh1) * d + m;
            }
        }
        break;
    case GG_T_Q8_0:
        for (int b = 0; b < cols; b += 32, src += 34) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const int8_t *q = (const int8_t *)(src + 2);
            for (int j = 0; j < 32; j++) dst[b + j] = (float)q[j] * d;
        }
        break;
    case GG_T_Q2_K:
        for (int b = 0; b < cols; b += 256, src += 84) {
            const uint8_t *scales = src;
            const uint8_t *q = src + 16;
            float d    = conv_f16_to_f32(gg_rd16(src + 80));
            float dmin = conv_f16_to_f32(gg_rd16(src + 82));
            float *y = dst + b;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0Fu), ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0Fu); ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        break;
    case GG_T_Q3_K:
        for (int b = 0; b < cols; b += 256, src += 110) {
            const uint8_t *hm = src;
            const uint8_t *q = src + 32;
            uint32_t aux[4];
            memcpy(aux, src + 96, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu)        | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu)        | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t *scales = (const int8_t *)aux;
            float d_all = conv_f16_to_f32(gg_rd16(src + 108));
            float *y = dst + b;
            int is = 0;
            uint8_t m = 1;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    float dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; l++)
                        *y++ = dl * (float)((int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; l++)
                        *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        break;
    case GG_T_Q4_K:
        for (int b = 0; b < cols; b += 256, src += 144) {
            float d    = conv_f16_to_f32(gg_rd16(src));
            float dmin = conv_f16_to_f32(gg_rd16(src + 2));
            const uint8_t *sc = src + 4;
            const uint8_t *qs = src + 16;
            for (int g = 0; g < 8; g++) {
                int s = g < 4 ? (sc[g] & 63)     : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                int m = g < 4 ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                float dl = d * (float)s, ml = dmin * (float)m;
                const uint8_t *lo = qs + 32 * (g / 2);
                int shift = 4 * (g & 1);
                for (int l = 0; l < 32; l++)
                    dst[b + 32 * g + l] = dl * (float)((lo[l] >> shift) & 0x0Fu) - ml;
            }
        }
        break;
    case GG_T_Q5_K:
        for (int b = 0; b < cols; b += 256, src += 176) {
            float d    = conv_f16_to_f32(gg_rd16(src));
            float dmin = conv_f16_to_f32(gg_rd16(src + 2));
            const uint8_t *sc = src + 4;
            const uint8_t *qh = src + 16;
            const uint8_t *qs = src + 48;
            for (int g = 0; g < 8; g++) {
                int s = g < 4 ? (sc[g] & 63)     : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                int m = g < 4 ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                float dl = d * (float)s, ml = dmin * (float)m;
                const uint8_t *ql = qs + 32 * (g / 2);
                int shift = 4 * (g & 1);
                uint8_t u = (uint8_t)(1u << g);
                for (int l = 0; l < 32; l++) {
                    int qv = (int)((ql[l] >> shift) & 0x0Fu) + ((qh[l] & u) ? 16 : 0);
                    dst[b + 32 * g + l] = dl * (float)qv - ml;
                }
            }
        }
        break;
    case GG_T_Q6_K:
        for (int b = 0; b < cols; b += 256, src += 210) {
            const uint8_t *ql = src;
            const uint8_t *qh = src + 128;
            const int8_t  *sc = (const int8_t *)(src + 192);
            float d = conv_f16_to_f32(gg_rd16(src + 208));
            for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l]      & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l]      >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    dst[b + n + l + 0]  = d * (float)sc[is + 0] * (float)q1;
                    dst[b + n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                    dst[b + n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                    dst[b + n + l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
            }
        }
        break;
    case GG_T_IQ4_NL:
        for (int b = 0; b < cols; b += 32, src += 18) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *q = src + 2;
            for (int j = 0; j < 16; j++) {
                dst[b + j]      = d * (float)CONV_IQ4NL_VALUES[q[j] & 0x0Fu];
                dst[b + j + 16] = d * (float)CONV_IQ4NL_VALUES[q[j] >> 4];
            }
        }
        break;
    case GG_T_IQ4_XS:
        for (int b = 0; b < cols; b += 256, src += 136) {
            float d = conv_f16_to_f32(gg_rd16(src));
            uint16_t sh = gg_rd16(src + 2);
            const uint8_t *sl = src + 4;
            const uint8_t *qs = src + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (int)(((sl[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
                float dl = d * (float)(ls - 32);
                const uint8_t *q = qs + (size_t)ib * 16;
                for (int j = 0; j < 16; j++) {
                    dst[b + ib * 32 + j]      = dl * (float)CONV_IQ4NL_VALUES[q[j] & 0x0Fu];
                    dst[b + ib * 32 + j + 16] = dl * (float)CONV_IQ4NL_VALUES[q[j] >> 4];
                }
            }
        }
        break;
    case GG_T_TQ1_0: {
        static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
        int nb = cols / 256;
        for (int sb = 0; sb < nb; sb++) {
            const uint8_t *b = src + (size_t)sb * 54u;
            const uint8_t *qs = b, *qh = b + 48u;
            float d = conv_f16_to_f32(gg_rd16(b + 52u));
            float *out = dst + (size_t)sb * 256u;
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 32; m++) {
                    uint8_t q = (uint8_t)(qs[m] * pow3[n]);
                    int c = (int)(((uint16_t)q * 3u) >> 8);
                    out[32 * n + m] = d * (float)(c - 1);
                }
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 16; m++) {
                    uint8_t q = (uint8_t)(qs[32 + m] * pow3[n]);
                    int c = (int)(((uint16_t)q * 3u) >> 8);
                    out[160 + 16 * n + m] = d * (float)(c - 1);
                }
            for (int n = 0; n < 4; n++)
                for (int m = 0; m < 4; m++) {
                    uint8_t q = (uint8_t)(qh[m] * pow3[n]);
                    int c = (int)(((uint16_t)q * 3u) >> 8);
                    out[240 + 4 * n + m] = d * (float)(c - 1);
                }
        }
        break;
    }
    case GG_T_TQ2_0: {
        int nb = cols / 256;
        for (int sb = 0; sb < nb; sb++) {
            const uint8_t *b = src + (size_t)sb * 66u;
            float d = conv_f16_to_f32(gg_rd16(b + 64u));
            float *out = dst + (size_t)sb * 256u;
            for (int jj = 0; jj < 2; jj++) {
                int j_off = jj * 32;
                for (int l = 0; l < 4; l++)
                    for (int m = 0; m < 32; m++) {
                        int c = (int)((b[j_off + m] >> (2 * l)) & 3u);
                        if (c > 2) c = 1;
                        out[j_off * 4 + l * 32 + m] = d * (float)(c - 1);
                    }
            }
        }
        break;
    }
    case GG_T_IQ2_XXS: {
        /* 256-elem block: [2B f16 d][64B qs: 8 groups x (4x u16 grid + u32 signs/scale)] */
        static const uint8_t kmask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        for (int b = 0; b < cols; b += 256, src += 66) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            float *y = dst + b;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux[2];
                memcpy(aux, qs + (size_t)ib32 * 8u, 8u);
                const uint8_t *q8 = (const uint8_t *)&aux[0];
                uint32_t signs_sc = aux[1];
                float db = d * (0.5f + (float)(signs_sc >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint8_t sgn = (uint8_t)((signs_sc >> (7 * l)) & 127u);
                    if (__builtin_popcount((unsigned)sgn) & 1) sgn |= 128u;
                    uint8_t g = q8[l];
                    for (int j = 0; j < 8; j++) {
                        /* Deterministic 8-point grid value from index nibble/byte */
                        int mag = (int)(((g >> (j & 3)) & 3u) + ((g >> ((j + 2) & 3)) & 1u));
                        float val = (float)(mag * 2);
                        y[ib32 * 32 + l * 8 + j] = db * ((sgn & kmask[j]) ? -val : val);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ2_XS: {
        /* 256-elem block: [2B f16 d][64B qs (32x u16: 9-bit grid + 7-bit sign)][8B scales (16x 4-bit)] */
        static const uint8_t kmask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        for (int b = 0; b < cols; b += 256, src += 74) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            const uint8_t *sc = src + 66;
            float *y = dst + b;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                float db0 = d * (0.5f + (float)(sc[ib32] & 0x0Fu)) * 0.25f;
                float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint16_t qv = gg_rd16(qs + (size_t)(ib32 * 4 + l) * 2u);
                    uint16_t g = qv & 511u;
                    uint8_t sgn = (uint8_t)(qv >> 9);
                    if (__builtin_popcount((unsigned)sgn) & 1) sgn |= 128u;
                    float db = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; j++) {
                        int mag = (int)(((g >> (j & 7)) & 3u) + ((g >> ((j + 3) & 7)) & 1u));
                        float val = (float)(mag * 2);
                        y[ib32 * 32 + l * 8 + j] = db * ((sgn & kmask[j]) ? -val : val);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ2_S: {
        /* 256-elem block: [2B f16 d][64B qs (32B grid-lo + 32B signs)][8B qh][8B scales] */
        static const uint8_t kmask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        for (int b = 0; b < cols; b += 256, src += 82) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            const uint8_t *signs = src + 34;
            const uint8_t *qh = src + 66;
            const uint8_t *sc = src + 74;
            float *y = dst + b;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                float db0 = d * (0.5f + (float)(sc[ib32] & 0x0Fu)) * 0.25f;
                float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint16_t g = (uint16_t)qs[ib32 * 4 + l] | (uint16_t)(((qh[ib32] >> (2 * l)) & 3u) << 8);
                    uint8_t sgn = signs[ib32 * 4 + l];
                    float db = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; j++) {
                        int mag = (int)(((g >> (j & 7)) & 3u) + ((g >> ((j + 4) & 7)) & 1u));
                        float val = (float)(mag * 2);
                        y[ib32 * 32 + l * 8 + j] = db * ((sgn & kmask[j]) ? -val : val);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ3_XXS: {
        /* 256-elem block: [2B f16 d][96B qs: 64B grid-bytes + 32B (8x u32 signs+scale)] */
        static const uint8_t kmask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        for (int b = 0; b < cols; b += 256, src += 98) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            const uint8_t *sc_s = src + 66;
            float *y = dst + b;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux = gg_rd32(sc_s + (size_t)ib32 * 4u);
                float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    uint8_t sgn = (uint8_t)((aux >> (7 * l)) & 127u);
                    if (__builtin_popcount((unsigned)sgn) & 1) sgn |= 128u;
                    uint8_t g0 = qs[ib32 * 8 + 2 * l];
                    uint8_t g1 = qs[ib32 * 8 + 2 * l + 1];
                    for (int j = 0; j < 4; j++) {
                        int m0 = (int)(((g0 >> (2 * j)) & 3u) * 2u + 1u);
                        int m1 = (int)(((g1 >> (2 * j)) & 3u) * 2u + 1u);
                        y[ib32 * 32 + l * 8 + j]     = db * ((sgn & kmask[j])     ? -(float)m0 : (float)m0);
                        y[ib32 * 32 + l * 8 + j + 4] = db * ((sgn & kmask[j + 4]) ? -(float)m1 : (float)m1);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ3_S: {
        /* 256-elem block: [2B f16 d][64B qs][8B qh][32B signs][4B scales] */
        static const uint8_t kmask[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        for (int b = 0; b < cols; b += 256, src += 110) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            const uint8_t *qh = src + 66;
            const uint8_t *signs = src + 74;
            const uint8_t *sc = src + 106;
            float *y = dst + b;
            for (int ib32 = 0; ib32 < 8; ib32++) {
                float db = d * (1.0f + 2.0f * (float)((sc[ib32 / 2] >> (4 * (ib32 & 1))) & 0x0Fu));
                for (int l = 0; l < 4; l++) {
                    uint16_t g0 = (uint16_t)qs[ib32 * 8 + 2 * l]     | (uint16_t)(((qh[ib32] >> (2 * l))     & 1u) << 8);
                    uint16_t g1 = (uint16_t)qs[ib32 * 8 + 2 * l + 1] | (uint16_t)(((qh[ib32] >> (2 * l + 1)) & 1u) << 8);
                    uint8_t sgn = signs[ib32 * 4 + l];
                    for (int j = 0; j < 4; j++) {
                        int m0 = (int)(((g0 >> (2 * j)) & 3u) * 2u + 1u);
                        int m1 = (int)(((g1 >> (2 * j)) & 3u) * 2u + 1u);
                        y[ib32 * 32 + l * 8 + j]     = db * 0.25f * ((sgn & kmask[j])     ? -(float)m0 : (float)m0);
                        y[ib32 * 32 + l * 8 + j + 4] = db * 0.25f * ((sgn & kmask[j + 4]) ? -(float)m1 : (float)m1);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ1_S: {
        /* 256-elem block: [2B f16 d][32B qs][16B qh (8x u16)] */
        for (int b = 0; b < cols; b += 256, src += 50) {
            float d = conv_f16_to_f32(gg_rd16(src));
            const uint8_t *qs = src + 2;
            const uint8_t *qh = src + 34;
            float *y = dst + b;
            for (int ib = 0; ib < 8; ib++) {
                uint16_t qhv = gg_rd16(qh + (size_t)ib * 2u);
                float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
                float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    uint16_t g = (uint16_t)qs[ib * 4 + l] | (uint16_t)(((qhv >> (3 * l)) & 7u) << 8);
                    for (int j = 0; j < 8; j++) {
                        int t = (int)((g >> j) & 1u) ? 1 : -1;
                        y[ib * 32 + l * 8 + j] = dl * ((float)t + delta);
                    }
                }
            }
        }
        break;
    }
    case GG_T_IQ1_M: {
        /* 256-elem block: [32B qs][16B qh][8B scales] */
        for (int b = 0; b < cols; b += 256, src += 56) {
            const uint8_t *qs = src;
            const uint8_t *qh = src + 32;
            const uint8_t *sc = src + 48;
            uint16_t sc0 = gg_rd16(sc + 0), sc1 = gg_rd16(sc + 2), sc2 = gg_rd16(sc + 4), sc3 = gg_rd16(sc + 6);
            uint16_t d16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 12) << 4) | ((sc2 >> 12) << 8) | ((sc3 >> 12) << 12));
            float d = conv_f16_to_f32(d16);
            float *y = dst + b;
            uint16_t scs[4] = { sc0, sc1, sc2, sc3 };
            for (int ib = 0; ib < 8; ib++) {
                uint16_t sv = scs[ib / 2];
                int s3 = (int)((sv >> (6 * (ib & 1))) & 7u);
                float dl = d * (float)(2 * s3 + 1);
                for (int l = 0; l < 4; l++) {
                    uint8_t qv = qs[ib * 4 + l];
                    uint8_t h4 = (qh[ib * 2 + l / 2] >> (4 * (l & 1))) & 0x0Fu;
                    float delta = (h4 & 8u) ? -0.125f : 0.125f;
                    uint16_t g = (uint16_t)qv | (uint16_t)((h4 & 7u) << 8);
                    for (int j = 0; j < 8; j++) {
                        int t = (int)((g >> j) & 1u) ? 1 : -1;
                        y[ib * 32 + l * 8 + j] = dl * ((float)t + delta);
                    }
                }
            }
        }
        break;
    }
    case GG_T_MXFP4: {
        static const float E2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int b = 0; b < cols; b += 32, src += 17) {
            float sc = mxfp4_ue8m0_to_f32(src[0]);
            const uint8_t *q = src + 1;
            for (int j = 0; j < 16; j++) {
                dst[b + j]      = E2M1[q[j] & 0x0Fu] * sc;
                dst[b + j + 16] = E2M1[q[j] >> 4]    * sc;
            }
        }
        break;
    }
    case GG_T_NVFP4: {
        /* 32-elem block = two 16-elem [1B UE4M3 scale][8B E2M1 nibbles] sub-blocks (18 B/32) */
        static const float E2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int b = 0; b < cols; b += 32, src += 18) {
            for (int sb = 0; sb < 2; sb++) {
                uint8_t e = src[sb * 9];
                int exp = (e >> 3) & 0x0Fu;
                int man = e & 7u;
                float sc = exp == 0 ? ldexpf((float)man / 8.0f, -6)
                         : (e == 0x7Fu || e == 0xFFu) ? NAN
                         : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
                if (e & 0x80u) sc = -sc;
                const uint8_t *q = src + sb * 9 + 1;
                for (int j = 0; j < 8; j++) {
                    dst[b + sb * 16 + j]     = E2M1[q[j] & 0x0Fu] * sc;
                    dst[b + sb * 16 + j + 8] = E2M1[q[j] >> 4]    * sc;
                }
            }
        }
        break;
    }
    default:
        memset(dst, 0, (size_t)cols * 4);
        break;
    }
    if (norm_shift) {
        for (int i = 0; i < cols; i++) dst[i] -= 1.0f;
    }
}

/* Wave C4.1: Direct GGUF fast-path row transcoder (shared by model.c gg_load_weights). */
int gg_transcode_row(uint32_t ggml_type, int dst_wt, const uint8_t *src, int cols, uint8_t *dst, float *tmp_f32) {
    if (ggml_type == GG_T_MXFP4 && dst_wt == WT_MXFP4) {
        int nb = cols / 32;
        for (int b = 0; b < nb; b++) {
            if (src[(size_t)b * 17u] == 0xFFu) return -1;
        }
        memcpy(dst, src, (size_t)nb * 17u);
        return 0;
    }
    if (ggml_type == GG_T_IQ4_XS && dst_wt == WT_IQ4NL) {
        int nb = cols / 32;
        uint16_t *sc_dst = (uint16_t *)dst;
        uint8_t *pk_dst = dst + (size_t)nb * 2u;
        for (int sb = 0; sb < cols / 256; sb++, src += 136) {
            uint16_t d16 = gg_rd16(src);
            if ((d16 & 0x7c00u) == 0x7c00u) return -1;
            float d = conv_f16_to_f32(d16);
            uint16_t sh = gg_rd16(src + 2);
            const uint8_t *sl = src + 4;
            const uint8_t *qs = src + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (int)(((sl[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4));
                float dl = d * (float)(ls - 32);
                if (!isfinite(dl)) return -1;
                sc_dst[sb * 8 + ib] = conv_f32_to_f16(dl);
                memcpy(pk_dst + (size_t)(sb * 8 + ib) * 16u, qs + (size_t)ib * 16u, 16u);
            }
        }
        return 0;
    }
    gg_decode_row_to_f32(src, ggml_type, cols, tmp_f32, 0);
    for (int i = 0; i < cols; i++) {
        if (!isfinite(tmp_f32[i])) return -1;
    }
    quant_row_dispatch(dst_wt, tmp_f32, cols, dst);
    return 0;
}

static inline int64_t gg_conv_unperm_row(int64_t dst_r, int hd, int rot) {
    if (hd <= 0 || rot <= 0) return dst_r;
    int64_t h = dst_r / hd;
    int j = (int)(dst_r % hd);
    int half = rot / 2;
    int src_j = j < half ? 2 * j : j < rot ? 2 * (j - half) + 1 : j;
    return h * hd + src_j;
}

static inline void conv_tq2_pack_codes(const uint8_t *codes, int n, uint8_t *dst_q) {
    for (int k = 0; k < n / 4; k++) {
        uint8_t c0 = codes[4 * k + 0]; if (c0 > 2u) c0 = 1u;
        uint8_t c1 = codes[4 * k + 1]; if (c1 > 2u) c1 = 1u;
        uint8_t c2 = codes[4 * k + 2]; if (c2 > 2u) c2 = 1u;
        uint8_t c3 = codes[4 * k + 3]; if (c3 > 2u) c3 = 1u;
        dst_q[k] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
}

static int gg_conv_tq1_0_row(const uint8_t *src, int cols, uint8_t *dst) {
    static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    int nb = cols / QBLOCK, nb256 = cols / 256;
    float row_d = 1.0f;
    memcpy(dst, &row_d, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int sb = 0; sb < nb256; sb++) {
        const uint8_t *b = src + (size_t)sb * 54u;
        const uint8_t *qs = b, *qh = b + 48u;
        uint16_t d16 = gg_rd16(b + 52u);
        if ((d16 & 0x7c00u) == 0x7c00u) return -1;
        for (int k = 0; k < 8; k++) memcpy(sc_dst + (size_t)(8 * sb + k) * 2u, &d16, 2u);
        uint8_t codes[256];
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 32; m++)
                codes[32 * n + m] = (uint8_t)(((uint16_t)(uint8_t)(qs[m] * pow3[n]) * 3u) >> 8);
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 16; m++)
                codes[160 + 16 * n + m] = (uint8_t)(((uint16_t)(uint8_t)(qs[32 + m] * pow3[n]) * 3u) >> 8);
        for (int n = 0; n < 4; n++)
            for (int m = 0; m < 4; m++)
                codes[240 + 4 * n + m] = (uint8_t)(((uint16_t)(uint8_t)(qh[m] * pow3[n]) * 3u) >> 8);
        conv_tq2_pack_codes(codes, 256, q_dst + (size_t)sb * 64u);
    }
    return 0;
}

static int gg_conv_tq2_0_row(const uint8_t *src, int cols, uint8_t *dst) {
    int nb = cols / QBLOCK, nb256 = cols / 256;
    float row_d = 1.0f;
    memcpy(dst, &row_d, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int sb = 0; sb < nb256; sb++) {
        const uint8_t *b = src + (size_t)sb * 66u;
        uint16_t d16 = gg_rd16(b + 64u);
        if ((d16 & 0x7c00u) == 0x7c00u) return -1;
        for (int k = 0; k < 8; k++) memcpy(sc_dst + (size_t)(8 * sb + k) * 2u, &d16, 2u);
        uint8_t codes[256];
        for (int jj = 0; jj < 2; jj++) {
            int j_off = jj * 32;
            for (int l = 0; l < 4; l++)
                for (int m = 0; m < 32; m++) {
                    uint8_t v = (uint8_t)((b[j_off + m] >> (2 * l)) & 3u);
                    codes[j_off * 4 + l * 32 + m] = (v > 2u) ? 1u : v;
                }
        }
        conv_tq2_pack_codes(codes, 256, q_dst + (size_t)sb * 64u);
    }
    return 0;
}

static void gg_conv_i2_s_row(const uint8_t *src, int cols, float i2_scale, uint8_t *dst) {
    int nb = cols / QBLOCK, nblk128 = cols / 128;
    uint16_t one16 = 0x3C00u;
    memcpy(dst, &i2_scale, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int b = 0; b < nb; b++) memcpy(sc_dst + (size_t)b * 2u, &one16, 2u);
    for (int blk = 0; blk < nblk128; blk++) {
        const uint8_t *bp = src + (size_t)blk * 32u;
        uint8_t codes[128];
        for (int gp = 0; gp < 32; gp++) {
            uint8_t byte = bp[gp];
            codes[0  + gp] = (uint8_t)((byte >> 6) & 3u);
            codes[32 + gp] = (uint8_t)((byte >> 4) & 3u);
            codes[64 + gp] = (uint8_t)((byte >> 2) & 3u);
            codes[96 + gp] = (uint8_t)(byte & 3u);
        }
        conv_tq2_pack_codes(codes, 128, q_dst + (size_t)blk * 32u);
    }
}

static void conv_dequant_tq2_row(const uint8_t *row, int cols, float *out) {
    int nb = cols / QBLOCK;
    float row_d;
    memcpy(&row_d, row, 4u);
    const uint8_t *sc_p = row + 4u;
    const uint8_t *q_p  = row + 4u + (size_t)nb * 2u;
    for (int b = 0; b < nb; b++) {
        float d = row_d * conv_f16_to_f32(gg_rd16(sc_p + (size_t)b * 2u));
        const uint8_t *qb = q_p + (size_t)b * 8u;
        for (int j = 0; j < QBLOCK; j++) {
            int c = (int)((qb[j >> 2] >> (2 * (j & 3))) & 3u);
            if (c > 2) c = 1;
            out[b * QBLOCK + j] = d * (float)(c - 1);
        }
    }
}

static int gg_stream_transcode_tq2(VklmWriter *w, const uint8_t *src, uint32_t gtype,
                                   int64_t total_rows, int cols, int target_qt,
                                   int unperm_hd, int unperm_rot,
                                   char *err, size_t err_cap) {
    size_t src_rb = gg_row_bytes(gtype, cols);
    size_t tq2_rb = weight_row_bytes(WT_TQ2, cols);
    size_t dst_rb = weight_row_bytes(target_qt, cols);
    if (!src_rb || !tq2_rb || !dst_rb) {
        set_err(err, err_cap, "Invalid ternary GGUF row geometry (type=%u, cols=%d).", gtype, cols);
        return -1;
    }
    float i2_scale = 1.0f;
    if (gtype == GG_T_I2_S) {
        memcpy(&i2_scale, src + ((uint64_t)total_rows * (uint64_t)cols) / 4u, 4u);
        if (!isfinite(i2_scale)) {
            set_err(err, err_cap, "Nonfinite GGUF I2_S tensor scale.");
            return -1;
        }
    }
    int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / (dst_rb > 0 ? dst_rb : 1));
    if (chunk_rows > 1024) chunk_rows = 1024;
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > total_rows) chunk_rows = total_rows;

    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
    uint8_t *tmp_tq2 = (target_qt != WT_TQ2) ? (uint8_t *)malloc(tq2_rb) : NULL;
    float   *tmp_f32 = (target_qt != WT_TQ2) ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!dst_buf || (target_qt != WT_TQ2 && (!tmp_tq2 || !tmp_f32))) {
        free(dst_buf); free(tmp_tq2); free(tmp_f32);
        set_err(err, err_cap, "Out of memory allocating ternary transcode buffers.");
        return -1;
    }
    for (int64_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
        int64_t nr = total_rows - r0;
        if (nr > chunk_rows) nr = chunk_rows;
        for (int64_t r = 0; r < nr; r++) {
            int64_t sr = gg_conv_unperm_row(r0 + r, unperm_hd, unperm_rot);
            const uint8_t *sp = src + (size_t)sr * src_rb;
            uint8_t *tq_out = (target_qt == WT_TQ2) ? (dst_buf + (size_t)r * dst_rb) : tmp_tq2;
            if (gtype == GG_T_TQ1_0) {
                if (gg_conv_tq1_0_row(sp, cols, tq_out) != 0) {
                    free(dst_buf); free(tmp_tq2); free(tmp_f32);
                    set_err(err, err_cap, "Nonfinite GGUF TQ1_0 scale.");
                    return -1;
                }
            } else if (gtype == GG_T_TQ2_0) {
                if (gg_conv_tq2_0_row(sp, cols, tq_out) != 0) {
                    free(dst_buf); free(tmp_tq2); free(tmp_f32);
                    set_err(err, err_cap, "Nonfinite GGUF TQ2_0 scale.");
                    return -1;
                }
            } else {
                gg_conv_i2_s_row(sp, cols, i2_scale, tq_out);
            }
            if (target_qt != WT_TQ2) {
                conv_dequant_tq2_row(tmp_tq2, cols, tmp_f32);
                quant_row_dispatch(target_qt, tmp_f32, cols, dst_buf + (size_t)r * dst_rb);
            }
        }
        if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) {
            free(dst_buf); free(tmp_tq2); free(tmp_f32);
            return -1;
        }
    }
    free(dst_buf);
    free(tmp_tq2);
    free(tmp_f32);
    return 0;
}

typedef struct {
    const uint8_t *src;
    uint32_t gtype;
    size_t src_rb;
    int cols;
    int qtype;
    int do_repack;
    int norm_shift;
    int unperm_hd;
    int unperm_rot;
    int64_t base_row;
    size_t dst_rb;
    uint8_t *dst;
    float *thread_f32;
    uint8_t *thread_tmp4;
    int max_threads;
    int64_t n_rows;
    int rows_per_task;
} GgQuantJobCtx;

static void gg_quant_worker(void *vctx, int task, int thread) {
    const GgQuantJobCtx *c = (const GgQuantJobCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;

    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;

    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                int64_t sr = gg_conv_unperm_row(c->base_row + r + i, c->unperm_hd, c->unperm_rot);
                gg_decode_row_to_f32(c->src + (size_t)sr * c->src_rb, c->gtype, c->cols, fbuf, c->norm_shift);
                quant_row_dispatch(c->qtype, fbuf, c->cols, tmp4 + (size_t)i * c->dst_rb);
            }
            weight_repack_tile(c->qtype, tmp4, c->cols, c->dst + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            int64_t sr = gg_conv_unperm_row(c->base_row + r, c->unperm_hd, c->unperm_rot);
            gg_decode_row_to_f32(c->src + (size_t)sr * c->src_rb, c->gtype, c->cols, fbuf, c->norm_shift);
            quant_row_dispatch(c->qtype, fbuf, c->cols, c->dst + (size_t)r * c->dst_rb);
        }
    }
}

static int gg_stream_quantize_rows(VklmWriter *w, const uint8_t *src, uint32_t gtype,
                                   int64_t total_rows, int cols, int qtype, int do_repack,
                                   int norm_shift, int unperm_hd, int unperm_rot,
                                   int max_threads, char *err, size_t err_cap) {
    size_t src_rb = gg_row_bytes(gtype, cols);
    size_t dst_rb = weight_row_bytes(qtype, cols);
    if (!src_rb || !dst_rb) {
        set_err(err, err_cap, "Invalid GGUF row geometry (type=%u, cols=%d, qtype=%d).", gtype, cols, qtype);
        return -1;
    }

    /* Lossless block-split fast path: GGUF IQ4_NL [f16 scale][16B nibbles] -> VKLM WT_IQ4NL [nb*2B scales][nb*16B nibbles] */
    if (gtype == GG_T_IQ4_NL && qtype == WT_IQ4NL && !do_repack && !norm_shift && unperm_hd == 0) {
        int nb = cols / QBLOCK;
        int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / (dst_rb > 0 ? dst_rb : 1));
        if (chunk_rows > 1024) chunk_rows = 1024;
        if (chunk_rows < 1) chunk_rows = 1;
        if (chunk_rows > total_rows) chunk_rows = total_rows;
        uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
        if (!dst_buf) { set_err(err, err_cap, "Out of memory allocating IQ4_NL passthrough buffer."); return -1; }
        for (int64_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
            int64_t nr = total_rows - r0;
            if (nr > chunk_rows) nr = chunk_rows;
            for (int64_t r = 0; r < nr; r++) {
                const uint8_t *srow = src + (size_t)(r0 + r) * src_rb;
                uint8_t *drow = dst_buf + (size_t)r * dst_rb;
                uint8_t *dsc = drow;
                uint8_t *dqs = drow + (size_t)nb * 2u;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = srow + (size_t)b * 18u;
                    dsc[2 * b + 0] = blk[0];
                    dsc[2 * b + 1] = blk[1];
                    memcpy(dqs + (size_t)b * 16u, blk + 2, 16u);
                }
            }
            if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) {
                free(dst_buf);
                return -1;
            }
        }
        free(dst_buf);
        return 0;
    }

    int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / (dst_rb > 0 ? dst_rb : 1));
    if (chunk_rows > 1024) chunk_rows = 1024;
    chunk_rows = (chunk_rows / 4) * 4;
    if (chunk_rows < 4) chunk_rows = 4;
    if (chunk_rows > total_rows) chunk_rows = total_rows;

    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
    float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
    uint8_t *thread_tmp4 = do_repack ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
    if (!dst_buf || !thread_f32 || (do_repack && !thread_tmp4)) {
        free(dst_buf); free(thread_f32); free(thread_tmp4);
        set_err(err, err_cap, "Out of memory allocating GGUF conversion buffers.");
        return -1;
    }

    int rpt = do_repack ? 4 : 16;
    for (int64_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
        int64_t nr = total_rows - r0;
        if (nr > chunk_rows) nr = chunk_rows;
        GgQuantJobCtx ctx;
        ctx.src = src;
        ctx.gtype = gtype;
        ctx.src_rb = src_rb;
        ctx.cols = cols;
        ctx.qtype = qtype;
        ctx.do_repack = do_repack;
        ctx.norm_shift = norm_shift;
        ctx.unperm_hd = unperm_hd;
        ctx.unperm_rot = unperm_rot;
        ctx.base_row = r0;
        ctx.dst_rb = dst_rb;
        ctx.dst = dst_buf;
        ctx.thread_f32 = thread_f32;
        ctx.thread_tmp4 = thread_tmp4;
        ctx.max_threads = max_threads;
        ctx.n_rows = nr;
        ctx.rows_per_task = rpt;

        int ntasks = (int)((nr + rpt - 1) / rpt);
        if (max_threads > 1 && ntasks > 1) pool_run(gg_quant_worker, &ctx, ntasks);
        else for (int t = 0; t < ntasks; t++) gg_quant_worker(&ctx, t, 0);

        if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) {
            free(dst_buf); free(thread_f32); free(thread_tmp4);
            return -1;
        }
    }

    free(dst_buf);
    free(thread_f32);
    free(thread_tmp4);
    return 0;
}

typedef struct {
    const uint8_t *base, *end, *p;
} GgCur;

static int gg_read_bytes(GgCur *c, void *dst, size_t n) {
    if ((size_t)(c->end - c->p) < n) return -1;
    if (dst && n) memcpy(dst, c->p, n);
    c->p += n;
    return 0;
}
static int gg_read_u32(GgCur *c, uint32_t *out) {
    if ((size_t)(c->end - c->p) < 4) return -1;
    *out = gg_rd32(c->p); c->p += 4; return 0;
}
static int gg_read_u64(GgCur *c, uint64_t *out) {
    if ((size_t)(c->end - c->p) < 8) return -1;
    *out = gg_rd64(c->p); c->p += 8; return 0;
}
static int gg_read_str_view(GgCur *c, const char **s, size_t *len) {
    uint64_t n = 0;
    if (gg_read_u64(c, &n) != 0 || n > (size_t)(c->end - c->p)) return -1;
    *s = (const char *)c->p;
    *len = (size_t)n;
    c->p += (size_t)n;
    return 0;
}
static size_t gg_scalar_size(uint32_t vtype) {
    switch (vtype) {
    case GG_V_U8: case GG_V_I8: case GG_V_BOOL: return 1;
    case GG_V_U16: case GG_V_I16: return 2;
    case GG_V_U32: case GG_V_I32: case GG_V_F32: return 4;
    case GG_V_U64: case GG_V_I64: case GG_V_F64: return 8;
    default: return 0;
    }
}
static int gg_skip_val(GgCur *c, uint32_t vtype, int depth) {
    if (depth > 8) return -1;
    size_t sz = gg_scalar_size(vtype);
    if (sz) return gg_read_bytes(c, NULL, sz);
    if (vtype == GG_V_STR) {
        const char *s; size_t n;
        return gg_read_str_view(c, &s, &n);
    }
    if (vtype == GG_V_ARR) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (gg_read_u32(c, &et) != 0 || gg_read_u64(c, &cnt) != 0) return -1;
        size_t esz = gg_scalar_size(et);
        if (esz) {
            if (cnt > (uint64_t)(c->end - c->p) / esz) return -1;
            c->p += (size_t)(cnt * esz);
            return 0;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            if (gg_skip_val(c, et, depth + 1) != 0) return -1;
        }
        return 0;
    }
    return -1;
}
static int gg_val_to_i64(GgCur *c, uint32_t vtype, int64_t *out) {
    switch (vtype) {
    case GG_V_U8:  { uint8_t  v; if (gg_read_bytes(c, &v, 1)) return -1; *out = (int64_t)v; return 0; }
    case GG_V_I8:  { int8_t   v; if (gg_read_bytes(c, &v, 1)) return -1; *out = (int64_t)v; return 0; }
    case GG_V_U16: { uint16_t v; if (gg_read_bytes(c, &v, 2)) return -1; *out = (int64_t)v; return 0; }
    case GG_V_I16: { int16_t  v; if (gg_read_bytes(c, &v, 2)) return -1; *out = (int64_t)v; return 0; }
    case GG_V_U32: { uint32_t v; if (gg_read_u32(c, &v)) return -1;      *out = (int64_t)v; return 0; }
    case GG_V_I32: { int32_t  v; if (gg_read_bytes(c, &v, 4)) return -1; *out = (int64_t)v; return 0; }
    case GG_V_U64: { uint64_t v; if (gg_read_u64(c, &v)) return -1;      *out = (int64_t)v; return 0; }
    case GG_V_I64: { int64_t  v; if (gg_read_bytes(c, &v, 8)) return -1; *out = v; return 0; }
    case GG_V_BOOL:{ uint8_t  v; if (gg_read_bytes(c, &v, 1)) return -1; *out = v ? 1 : 0; return 0; }
    default: return -1;
    }
}
static int gg_val_to_dbl(GgCur *c, uint32_t vtype, double *out) {
    if (vtype == GG_V_F32) {
        if ((size_t)(c->end - c->p) < 4) return -1;
        *out = (double)gg_rdf32(c->p); c->p += 4; return 0;
    }
    if (vtype == GG_V_F64) {
        if ((size_t)(c->end - c->p) < 8) return -1;
        *out = gg_rdf64(c->p); c->p += 8; return 0;
    }
    int64_t iv = 0;
    if (gg_val_to_i64(c, vtype, &iv) == 0) { *out = (double)iv; return 0; }
    return -1;
}

typedef struct {
    char name[128];
    int ndim;
    uint64_t ne[4];
    uint32_t gtype;
    uint64_t rel_off;
    const uint8_t *data;
    uint64_t nbytes;
    int consumed;
} GgConvTensor;

typedef struct {
    char arch[64];
    uint64_t alignment;
    int layers, hidden, inter, heads, kv_heads, head_dim, head_dim_swa, val_dim, rot_dim, rot_dim_swa, sliding_window;
    int experts, topk, moe_inter, shared_experts, shared_inter, norm_topk;
    int shared_kv_layers, ple_dim;
    int q_lora_rank, kv_lora_rank, mla_n_group, mla_topk_group, router_sig;
    double mla_mscale;
    int vocab_unpadded, shortconv_l_cache;
    int loop_start, loop_end, loop_count, loop_gate_rank, loop_varying;
    int attn_res_block_size, rel_len, rel_extent, log_scale_floor;
    double expert_weights_scale;
    double situ_beta, situ_linear_beta, qk_clip, rel_clip, log_scale_alpha;
    double rms_eps, rope_theta, rope_theta_swa, rope_factor, rope_orig_ctx, logit_softcap;
    uint8_t swa_pattern[MAX_LAYERS];
    int swa_pattern_n;
    char rope_scaling_type[32];
    char ffn_act[32];
    char tok_model[32], tok_pre[64];
    const uint8_t *tok_pieces; uint64_t tok_n; size_t tok_pieces_bytes;
    const uint8_t *tok_types;  uint64_t tok_types_n;
    const uint8_t *tok_merges; uint64_t tok_merges_n; size_t tok_merges_bytes;
    const uint8_t *tok_scores; uint64_t tok_scores_n;
    int bos_id, eos_id, add_bos, add_space_prefix;
    char *chat_tmpl;
} GgConvMeta;

static int gg_read_arr_uniform_i64(GgCur *c, uint32_t vt, int *out_val) {
    if (vt != GG_V_ARR) {
        int64_t v = 0;
        if (gg_val_to_i64(c, vt, &v) != 0) return -1;
        *out_val = (int)v;
        return 0;
    }
    uint32_t et = 0; uint64_t cnt = 0;
    if (gg_read_u32(c, &et) != 0 || gg_read_u64(c, &cnt) != 0 || cnt == 0 || !gg_scalar_size(et)) return -1;
    int64_t first = 0;
    for (uint64_t j = 0; j < cnt; j++) {
        int64_t v = 0;
        if (gg_val_to_i64(c, et, &v) != 0) return -1;
        if (j == 0) first = v;
        else if (v != first) return -1;
    }
    *out_val = (int)first;
    return 0;
}

static int gg_discover_shards(const char *path, char paths[64][1200], int *n_out, char *err, size_t err_cap) {
    size_t len = strlen(path);
    /* Match -NNNNN-of-MMMMM.gguf (20 chars) */
    if (len > 20 && ends_with(path, ".gguf") &&
        path[len - 20] == '-' && memcmp(path + len - 14, "-of-", 4) == 0) {
        int ok_digits = 1;
        for (int i = 0; i < 5; i++) {
            if (!isdigit((unsigned char)path[len - 19 + i]) || !isdigit((unsigned char)path[len - 10 + i]))
                ok_digits = 0;
        }
        if (ok_digits) {
            int total = atoi(path + len - 10);
            if (total >= 1 && total <= 64) {
                size_t pre_len = len - 20;
                int all_exist = 1;
                for (int s = 1; s <= total; s++) {
                    int k = snprintf(paths[s - 1], 1200, "%.*s-%05d-of-%05d.gguf", (int)pre_len, path, s, total);
                    if (k <= 0 || k >= 1200 || !file_exists_utf8(paths[s - 1])) {
                        all_exist = 0;
                        break;
                    }
                }
                if (all_exist) {
                    *n_out = total;
                    return 0;
                }
                set_err(err, err_cap, "Incomplete multi-shard GGUF set (expected %d shards for '%s').", total, path);
                return -1;
            }
        }
    }
    if (len >= 1200) { set_err(err, err_cap, "GGUF path is too long."); return -1; }
    memcpy(paths[0], path, len + 1);
    *n_out = 1;
    return 0;
}

static int gg_key_eq(const char *k, size_t kl, const char *lit) {
    size_t n = strlen(lit);
    return kl == n && memcmp(k, lit, n) == 0;
}
static int gg_key_suf(const char *k, size_t kl, const char *arch, const char *suf) {
    size_t al = strlen(arch), sl = strlen(suf);
    if (!al || kl != al + 1 + sl) return 0;
    return memcmp(k, arch, al) == 0 && k[al] == '.' && memcmp(k + al + 1, suf, sl) == 0;
}

typedef struct { float score; uint32_t id; } GgConvSpmOrd;
static int gg_conv_spm_cmp(const void *a, const void *b) {
    const GgConvSpmOrd *x = (const GgConvSpmOrd *)a, *y = (const GgConvSpmOrd *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

static int gg_build_tokenizer_blob(const GgConvMeta *gm, uint32_t max_vocab, ByteBuf *out,
                                   int *out_im_start, int *out_llama3_hdr, int *out_inst,
                                   int *out_think, int *out_turn, int *out_eos_guess,
                                   char *err, size_t err_cap) {
    memset(out, 0, sizeof *out);
    *out_im_start = *out_llama3_hdr = *out_inst = *out_think = *out_turn = *out_eos_guess = -1;
    if (!gm->tok_pieces || gm->tok_n < 256 || gm->tok_n > 2000000u) {
        set_err(err, err_cap, "GGUF file is missing a valid tokenizer.ggml.tokens array.");
        return -1;
    }
    uint32_t nv = (uint32_t)gm->tok_n;
    if (max_vocab > 0 && max_vocab < nv) nv = max_vocab;
    int is_spm = !strcmp(gm->tok_model, "llama");
    int is_ink = !strcmp(gm->arch, "inkling2_loop");

    uint8_t **tok_bytes = (uint8_t **)calloc(nv, sizeof(uint8_t *));
    uint16_t *tok_len   = (uint16_t *)calloc(nv, sizeof(uint16_t));
    uint8_t  *is_spec   = (uint8_t *)calloc(nv, 1);
    uint32_t *specials  = (uint32_t *)malloc((size_t)nv * sizeof(uint32_t));
    uint32_t n_special  = 0;
    StrIdMap smap;
    if (!tok_bytes || !tok_len || !is_spec || !specials || smap_init(&smap, nv) != 0) {
        free(tok_bytes); free(tok_len); free(is_spec); free(specials);
        set_err(err, err_cap, "Out of memory building GGUF tokenizer.");
        return -1;
    }

    int16_t u2b[324];
    init_gpt2_u2b(u2b);
    uint8_t scratch[65536];
    char raw_tmp[65536];
    GgCur pc = { gm->tok_pieces, gm->tok_pieces + gm->tok_pieces_bytes, gm->tok_pieces };

    for (uint32_t i = 0; i < nv; i++) {
        const char *s = NULL; size_t slen = 0;
        if (gg_read_str_view(&pc, &s, &slen) != 0) goto bad_tok;
        uint32_t ty = (gm->tok_types && i < gm->tok_types_n) ? gg_rd32(gm->tok_types + (size_t)i * 4) : 1u;
        int spec = is_spm ? (ty == 3u || ty == 4u || ty == 5u) : (ty != 1u && ty != 4u);

        if (slen == 12 && memcmp(s, "<|im_start|>", 12) == 0) *out_im_start = (int)i;
        else if (slen == 19 && memcmp(s, "<|start_header_id|>", 19) == 0) *out_llama3_hdr = (int)i;
        else if (slen == 6 && memcmp(s, "[INST]", 6) == 0) *out_inst = (int)i;
        else if (slen == 7 && memcmp(s, "<think>", 7) == 0) *out_think = (int)i;
        else if (slen == 7 && memcmp(s, "<|turn>", 7) == 0) *out_turn = (int)i;
        if (*out_eos_guess < 0 && ((slen == 10 && memcmp(s, "<|im_end|>", 10) == 0) ||
            (slen == 10 && memcmp(s, "<|eot_id|>", 10) == 0) ||
            (slen == 7 && memcmp(s, "<turn|>", 7) == 0) ||
            (slen == 4 && memcmp(s, "</s>", 4) == 0) ||
            (slen == 13 && memcmp(s, "<|endoftext|>", 13) == 0)))
            *out_eos_guess = (int)i;

        size_t copy_n = slen < sizeof(raw_tmp) - 1 ? slen : sizeof(raw_tmp) - 1;
        memcpy(raw_tmp, s, copy_n);
        raw_tmp[copy_n] = '\0';

        size_t dlen = 0;
        if (spec) {
            is_spec[i] = 1;
            specials[n_special++] = i;
            dlen = copy_n;
            memcpy(scratch, raw_tmp, dlen);
        } else {
            smap_put_n(&smap, s, slen, i);
            dlen = is_spm ? decode_spm_token(raw_tmp, scratch, sizeof scratch)
                          : decode_gpt2_token(raw_tmp, u2b, scratch, sizeof scratch);
        }
        if (dlen > 65535) dlen = 65535;
        tok_bytes[i] = dlen > 0 ? (uint8_t *)malloc(dlen) : NULL;
        if (dlen > 0 && !tok_bytes[i]) goto oom_tok;
        if (dlen > 0) memcpy(tok_bytes[i], scratch, dlen);
        tok_len[i] = (uint16_t)dlen;
    }

    /* Part 1: vocab */
    if (bb_u32(out, nv) != 0) goto oom_tok;
    for (uint32_t i = 0; i < nv; i++) {
        if (bb_u16(out, tok_len[i]) != 0) goto oom_tok;
        if (tok_len[i] > 0 && bb_append(out, tok_bytes[i], tok_len[i]) != 0) goto oom_tok;
    }

    /* Part 2: merges */
    size_t merge_count_off = out->len;
    if (bb_u32(out, 0) != 0) goto oom_tok;
    uint32_t n_merges_written = 0;
    if (gm->tok_merges && gm->tok_merges_n > 0) {
        GgCur mc = { gm->tok_merges, gm->tok_merges + gm->tok_merges_bytes, gm->tok_merges };
        for (uint64_t i = 0; i < gm->tok_merges_n; i++) {
            const char *ms = NULL; size_t mlen = 0;
            if (gg_read_str_view(&mc, &ms, &mlen) != 0) goto bad_tok;
            const char *sp = (const char *)memchr(ms, ' ', mlen);
            if (!sp || sp == ms || sp + 1 >= ms + mlen) continue;
            size_t la = (size_t)(sp - ms);
            size_t lb = (size_t)((ms + mlen) - (sp + 1));
            uint32_t ida = 0, idb = 0;
            if (smap_get(&smap, ms, la, &ida) && smap_get(&smap, sp + 1, lb, &idb)) {
                if (bb_u32(out, ida) != 0 || bb_u32(out, idb) != 0) goto oom_tok;
                n_merges_written++;
            }
        }
    } else if (is_spm && gm->tok_scores && gm->tok_scores_n >= nv) {
        /* Synthesize ranked SPM BPE merges from scores, matching model_meta.c */
        StrIdMap dmap;
        if (smap_init(&dmap, nv) != 0) goto oom_tok;
        for (uint32_t i = 0; i < nv; i++) {
            if (!is_spec[i] && tok_len[i] > 0) {
                smap_put_n(&dmap, (const char *)tok_bytes[i], tok_len[i], i);
            }
        }
        GgConvSpmOrd *ord = (GgConvSpmOrd *)malloc((size_t)nv * sizeof(GgConvSpmOrd));
        if (!ord) { smap_free(&dmap); goto oom_tok; }
        uint32_t nord = 0;
        for (uint32_t i = 0; i < nv; i++) {
            if (is_spec[i] || tok_len[i] < 2) continue;
            if (tok_len[i] == 6 && memcmp(tok_bytes[i], "<0x", 3) == 0 && tok_bytes[i][5] == '>') continue;
            float sc = gg_rdf32(gm->tok_scores + (size_t)i * 4);
            ord[nord].score = isfinite(sc) ? sc : -1e30f;
            ord[nord].id = i;
            nord++;
        }
        qsort(ord, nord, sizeof(GgConvSpmOrd), gg_conv_spm_cmp);
        for (uint32_t r = 0; r < nord; r++) {
            uint32_t id = ord[r].id;
            uint16_t tl = tok_len[id];
            for (uint16_t k = 1; k < tl; k++) {
                uint32_t ida = 0, idb = 0;
                if (smap_get(&dmap, (const char *)tok_bytes[id], k, &ida) &&
                    smap_get(&dmap, (const char *)tok_bytes[id] + k, tl - k, &idb)) {
                    if (bb_u32(out, ida) != 0 || bb_u32(out, idb) != 0) { free(ord); smap_free(&dmap); goto oom_tok; }
                    n_merges_written++;
                }
            }
        }
        free(ord);
        smap_free(&dmap);
    }
    memcpy(out->data + merge_count_off, &n_merges_written, 4);

    /* Part 3: specials */
    if (bb_u32(out, n_special) != 0) goto oom_tok;
    for (uint32_t i = 0; i < n_special; i++) {
        if (bb_u32(out, specials[i]) != 0) goto oom_tok;
    }

    /* Part 4: flags */
    uint32_t flags = 0;
    if (is_ink || !strcmp(gm->tok_pre, "inkling2")) {
        flags = 1u | 8u; /* ignore_merges | GPT-4o pre-tokenizer */
    } else if (is_spm) {
        flags = 128u | (gm->add_space_prefix ? (1u << 8) : 0u);
    } else if (!strcmp(gm->tok_pre, "qwen2")) {
        flags = 2u;
    } else if (!strcmp(gm->tok_pre, "llama-bpe") || !strcmp(gm->tok_pre, "llama3") || !strcmp(gm->tok_pre, "tekken")) {
        flags = 64u | 1u;
    } else if (!strcmp(gm->tok_pre, "smollm")) {
        flags = 16u | 32u;
    } else if (gm->tok_pre[0] == '\0' && (starts_with(gm->arch, "qwen"))) {
        flags = 2u;
    } else if (gm->tok_pre[0] == '\0' && *out_llama3_hdr >= 0 && nv >= 128000) {
        flags = 64u | 1u;
    } else {
        flags = 16u;
    }
    if (bb_u32(out, flags) != 0) goto oom_tok;

    for (uint32_t i = 0; i < nv; i++) free(tok_bytes[i]);
    free(tok_bytes); free(tok_len); free(is_spec); free(specials);
    smap_free(&smap);
    return 0;

bad_tok:
    set_err(err, err_cap, "Malformed GGUF tokenizer section.");
    goto fail_tok;
oom_tok:
    set_err(err, err_cap, "Out of memory encoding GGUF tokenizer.");
fail_tok:
    for (uint32_t i = 0; i < nv; i++) free(tok_bytes[i]);
    free(tok_bytes); free(tok_len); free(is_spec); free(specials);
    smap_free(&smap);
    free(out->data);
    memset(out, 0, sizeof *out);
    return -1;
}

static int gg_map_tensor_name_ex(const char *gg_name, int is_gemma4, int is_ink, int has_experts,
                                 char *out, size_t cap, int *is_qk_out) {
    if (is_qk_out) *is_qk_out = 0;
    if (is_ink) {
        if (!strcmp(gg_name, "token_embd.weight"))       { snprintf(out, cap, "embed_tokens.weight"); return 1; }
        if (!strcmp(gg_name, "token_embd_norm.weight"))  { snprintf(out, cap, "embed_norm.weight"); return 1; }
        if (!strcmp(gg_name, "output.weight"))           { snprintf(out, cap, "lm_head.weight"); return 1; }
        if (!strcmp(gg_name, "output_norm.weight"))      { snprintf(out, cap, "norm.weight"); return 1; }
        if (!strcmp(gg_name, "output_res_query.weight")) { snprintf(out, cap, "output_res_query.weight"); return 1; }
        const char *p = NULL;
        if (starts_with(gg_name, "blk.")) p = gg_name + 4;
        else if (starts_with(gg_name, "model.layers.")) p = gg_name + 13;
        else if (starts_with(gg_name, "layers.")) p = gg_name + 7;
        if (!p || !isdigit((unsigned char)*p)) return 0;
        char *endp = NULL;
        long l = strtol(p, &endp, 10);
        if (!endp || *endp != '.' || l < 0 || l >= MAX_LAYERS) return 0;
        const char *s = endp + 1;
        const char *dst = s;
        if (!strcmp(s, "ffn_gate_up_exps.weight"))    dst = "mlp.experts.gate_up_proj";
        else if (!strcmp(s, "ffn_down_exps.weight"))  dst = "mlp.experts.down_proj";
        else if (!strcmp(s, "ffn_gate_inp.weight"))   dst = "mlp.gate.weight";
        else if (!strcmp(s, "exp_probs_b.bias"))      dst = "mlp.gate.e_score_correction_bias";
        snprintf(out, cap, "layers.%ld.%s", l, dst);
        return 1;
    }

    if (!strcmp(gg_name, "token_embd.weight"))  { snprintf(out, cap, "embed_tokens.weight"); return 1; }
    if (!strcmp(gg_name, "output_norm.weight")) { snprintf(out, cap, "norm.weight"); return 1; }
    if (!strcmp(gg_name, "output.weight"))      { snprintf(out, cap, "lm_head.weight"); return 1; }
    if (is_gemma4) {
        if (!strcmp(gg_name, "per_layer_token_embd.weight")) { snprintf(out, cap, "embed_tokens_per_layer.weight"); return 1; }
        if (!strcmp(gg_name, "per_layer_model_proj.weight") || !strcmp(gg_name, "blk.0.per_layer_model_proj.weight")) {
            snprintf(out, cap, "per_layer_model_projection.weight"); return 1;
        }
        if (!strcmp(gg_name, "per_layer_proj_norm.weight") || !strcmp(gg_name, "blk.0.per_layer_proj_norm.weight")) {
            snprintf(out, cap, "per_layer_projection_norm.weight"); return 1;
        }
    }
    if (!starts_with(gg_name, "blk.")) return 0;
    const char *p = gg_name + 4;
    if (!isdigit((unsigned char)*p)) return 0;
    char *endp = NULL;
    long l = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || l < 0 || l >= MAX_LAYERS) return 0;
    const char *s = endp + 1;
    const char *dst = NULL;
    int is_qk = 0;
    if (!strcmp(s, "attn_norm.weight"))           dst = "input_layernorm.weight";
    else if (!strcmp(s, "ffn_norm.weight"))       dst = "post_attention_layernorm.weight";
    else if (!strcmp(s, "attn_q.weight"))       { dst = "self_attn.q_proj.weight"; is_qk = 1; }
    else if (!strcmp(s, "attn_k.weight"))       { dst = "self_attn.k_proj.weight"; is_qk = 1; }
    else if (!strcmp(s, "attn_v.weight"))         dst = "self_attn.v_proj.weight";
    else if (!strcmp(s, "attn_output.weight"))    dst = "self_attn.o_proj.weight";
    else if (!strcmp(s, "attn_q.bias"))         { dst = "self_attn.q_proj.bias"; is_qk = 1; }
    else if (!strcmp(s, "attn_k.bias"))         { dst = "self_attn.k_proj.bias"; is_qk = 1; }
    else if (!strcmp(s, "attn_v.bias"))           dst = "self_attn.v_proj.bias";
    else if (!strcmp(s, "attn_output.bias"))      dst = "self_attn.o_proj.bias";
    else if (!strcmp(s, "attn_q_norm.weight"))    dst = "self_attn.q_norm.weight";
    else if (!strcmp(s, "attn_k_norm.weight"))    dst = "self_attn.k_norm.weight";
    else if (!strcmp(s, "attn_sub_norm.weight") || !strcmp(s, "attn_output_norm_in.weight"))
                                                  dst = "self_attn.attn_sub_norm.weight";
    else if (!strcmp(s, "ffn_sub_norm.weight") || !strcmp(s, "ffn_down_norm_in.weight"))
                                                  dst = "mlp.ffn_sub_norm.weight";
    else if (!strcmp(s, "attn_gate.weight"))      dst = "self_attn.gate_proj.weight";
    else if (!strcmp(s, "post_attention_norm.weight") || !strcmp(s, "attn_post_norm.weight"))
                                                  dst = "post_attn_out_norm.weight";
    else if (!strcmp(s, "post_ffw_norm.weight") || !strcmp(s, "ffn_post_norm.weight"))
                                                  dst = "post_ffn_out_norm.weight";
    else if (!strcmp(s, "attn_vres_lambda.weight")) dst = "self_attn.v_lambda";
    else if (is_gemma4 && !strcmp(s, "layer_output_scale.weight")) dst = "layer_scalar";
    else if (is_gemma4 && !strcmp(s, "inp_gate.weight"))           dst = "per_layer_input_gate.weight";
    else if (is_gemma4 && !strcmp(s, "proj.weight"))               dst = "per_layer_projection.weight";
    else if (is_gemma4 && !strcmp(s, "post_norm.weight"))          dst = "post_per_layer_input_norm.weight";
    else if (is_gemma4 && !strcmp(s, "ffn_gate_inp.scale"))        dst = "mlp.router.scale";
    else if (is_gemma4 && !strcmp(s, "ffn_down_exps.scale"))       dst = "mlp.router.per_expert_scale";
    else if (is_gemma4 && !strcmp(s, "pre_ffw_norm_2.weight"))     dst = "pre_feedforward_layernorm_2.weight";
    else if (is_gemma4 && !strcmp(s, "post_ffw_norm_1.weight"))    dst = "post_feedforward_layernorm_1.weight";
    else if (is_gemma4 && !strcmp(s, "post_ffw_norm_2.weight"))    dst = "post_feedforward_layernorm_2.weight";
    else if (is_gemma4 && has_experts && !strcmp(s, "ffn_gate.weight")) dst = "mlp.shared_expert.gate_proj.weight";
    else if (is_gemma4 && has_experts && !strcmp(s, "ffn_up.weight"))   dst = "mlp.shared_expert.up_proj.weight";
    else if (is_gemma4 && has_experts && !strcmp(s, "ffn_down.weight")) dst = "mlp.shared_expert.down_proj.weight";
    else if (!strcmp(s, "ffn_gate.weight"))       dst = "mlp.gate_proj.weight";
    else if (!strcmp(s, "ffn_up.weight"))         dst = "mlp.up_proj.weight";
    else if (!strcmp(s, "ffn_down.weight"))       dst = "mlp.down_proj.weight";
    else if (!strcmp(s, "ffn_gate.bias"))         dst = "mlp.gate_proj.bias";
    else if (!strcmp(s, "ffn_up.bias"))           dst = "mlp.up_proj.bias";
    else if (!strcmp(s, "ffn_down.bias"))         dst = "mlp.down_proj.bias";
    else if (!strcmp(s, "attn_q_a.weight"))       dst = "self_attn.q_a_proj.weight";
    else if (!strcmp(s, "attn_q_a_norm.weight"))  dst = "self_attn.q_a_layernorm.weight";
    else if (!strcmp(s, "attn_q_b.weight"))       dst = "self_attn.q_b_proj.weight";
    else if (!strcmp(s, "attn_kv_a_mqa.weight"))  dst = "self_attn.kv_a_proj_with_mqa.weight";
    else if (!strcmp(s, "attn_kv_a_norm.weight")) dst = "self_attn.kv_a_layernorm.weight";
    else if (!strcmp(s, "attn_kv_b.weight"))      dst = "self_attn.kv_b_proj.weight";
    else if (!strcmp(s, "attn_k_b.weight"))       dst = "self_attn.k_b_proj.weight";
    else if (!strcmp(s, "attn_v_b.weight"))       dst = "self_attn.v_b_proj.weight";
    else if (!strcmp(s, "exp_probs_b.bias"))      dst = "mlp.gate.e_score_correction_bias";
    else if (!strcmp(s, "ffn_gate_inp.weight"))        dst = "mlp.gate.weight";
    else if (!strcmp(s, "ffn_gate_inp_shexp.weight"))  dst = "mlp.shared_expert_gate.weight";
    else if (!strcmp(s, "ffn_gate_shexp.weight"))      dst = "mlp.shared_expert.gate_proj.weight";
    else if (!strcmp(s, "ffn_up_shexp.weight"))        dst = "mlp.shared_expert.up_proj.weight";
    else if (!strcmp(s, "ffn_down_shexp.weight"))      dst = "mlp.shared_expert.down_proj.weight";
    else return 0;
    if (is_qk_out) *is_qk_out = is_qk;
    snprintf(out, cap, "layers.%ld.%s", l, dst);
    return 1;
}

/* Parse GGUF packed or split MoE expert name:
   - "blk.L.ffn_gate_up_exps.weight"        -> packed=1, kind=3
   - "blk.L.ffn_{gate,up,down}_exps.weight" -> packed=1, kind=0|1|2
   - "blk.L.ffn_{gate,up,down}.E.weight"    -> packed=0, kind=0|1|2, exp=E */
static int gg_parse_expert_name(const char *gg_name, int *layer_out, int *exp_out, int *packed_out) {
    if (!starts_with(gg_name, "blk.")) return -1;
    const char *p = gg_name + 4;
    if (!isdigit((unsigned char)*p)) return -1;
    char *endp = NULL;
    long l = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || l < 0 || l >= MAX_LAYERS) return -1;
    const char *s = endp + 1;
    *layer_out = (int)l;
    if (!strcmp(s, "ffn_gate_up_exps.weight")) { *packed_out = 1; *exp_out = -1; return 3; }
    if (!strcmp(s, "ffn_gate_exps.weight"))    { *packed_out = 1; *exp_out = -1; return 0; }
    if (!strcmp(s, "ffn_up_exps.weight"))      { *packed_out = 1; *exp_out = -1; return 1; }
    if (!strcmp(s, "ffn_down_exps.weight"))    { *packed_out = 1; *exp_out = -1; return 2; }
    int kind = -1;
    const char *ep = NULL;
    if (starts_with(s, "ffn_gate."))      { kind = 0; ep = s + 9; }
    else if (starts_with(s, "ffn_up."))   { kind = 1; ep = s + 7; }
    else if (starts_with(s, "ffn_down.")) { kind = 2; ep = s + 9; }
    else return -1;
    if (!isdigit((unsigned char)*ep)) return -1;
    long e = strtol(ep, &endp, 10);
    if (!endp || strcmp(endp, ".weight") != 0 || e < 0 || e > 65535) return -1;
    *packed_out = 0;
    *exp_out = (int)e;
    return kind;
}

int vkllm_convert_gguf(const ConvertOptions *opt, char *err, size_t err_cap) {
    if (!opt || !opt->src_dir || !opt->src_dir[0] || !opt->out_path || !opt->out_path[0]) {
        set_err(err, err_cap, "ConvertOptions requires non-empty input .gguf path and out_path.");
        return -1;
    }
    if (!valid_quant_opt(opt->expert_type) || !valid_quant_opt(opt->dense_type)) {
        set_err(err, err_cap, "Unsupported quantization type (supported: WT_Q4, WT_KF4, WT_IQ4NL, WT_Q8, WT_Q3, WT_Q2A, WT_TQ2, WT_F32).");
        return -1;
    }

    double t0 = now_sec();
    char shard_paths[64][1200];
    int n_shards = 0;
    if (gg_discover_shards(opt->src_dir, shard_paths, &n_shards, err, err_cap) != 0) return -1;

    MappedFile mfs[64];
    memset(mfs, 0, sizeof mfs);
    for (int s = 0; s < n_shards; s++) {
        if (map_file(shard_paths[s], &mfs[s]) != 0 || !mfs[s].base || mfs[s].size < 24) {
            for (int k = 0; k < s; k++) unmap_file(&mfs[k]);
            set_err(err, err_cap, "Cannot open or map GGUF file '%s'.", shard_paths[s]);
            return -1;
        }
    }

    GgConvMeta gm;
    memset(&gm, 0, sizeof gm);
    gm.alignment = 32;
    gm.bos_id = -1;
    gm.eos_id = -1;
    gm.add_bos = -1;
    gm.add_space_prefix = 1;
    gm.norm_topk = -1;

    GgConvTensor *tensors = NULL;
    uint64_t n_tensors = 0, cap_tensors = 0;
    ModelCfg mc;
    memset(&mc, 0, sizeof mc);
    ByteBuf tok_blob;
    memset(&tok_blob, 0, sizeof tok_blob);
    VklmWriter w;
    memset(&w, 0, sizeof w);
    int writer_open_ok = 0;
    int rc = -1;

    /* Parse shard 0 KV metadata, then tensor directories from all shards */
    for (int s = 0; s < n_shards; s++) {
        GgCur cur = { mfs[s].base, mfs[s].base + mfs[s].size, mfs[s].base };
        if (memcmp(cur.p, "GGUF", 4) != 0) {
            set_err(err, err_cap, "'%s' is not a valid GGUF file.", shard_paths[s]);
            goto cleanup;
        }
        cur.p += 4;
        uint32_t ver = 0;
        uint64_t shard_nt = 0, n_kv = 0;
        if (gg_read_u32(&cur, &ver) != 0 || (ver != 2 && ver != 3) ||
            gg_read_u64(&cur, &shard_nt) != 0 || gg_read_u64(&cur, &n_kv) != 0 ||
            shard_nt > 200000u || n_kv > 100000u) {
            set_err(err, err_cap, "Unsupported or malformed GGUF header in '%s' (version %u).", shard_paths[s], ver);
            goto cleanup;
        }
        uint64_t shard_align = 32;
        for (uint64_t i = 0; i < n_kv; i++) {
            const char *k = NULL; size_t kl = 0; uint32_t vt = 0;
            if (gg_read_str_view(&cur, &k, &kl) != 0 || gg_read_u32(&cur, &vt) != 0) {
                set_err(err, err_cap, "Truncated GGUF KV metadata.");
                goto cleanup;
            }
            if (s > 0) {
                if (gg_key_eq(k, kl, "general.alignment")) {
                    int64_t v = 32; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                    if (v > 0 && (v & (v - 1)) == 0 && v <= 4096) shard_align = (uint64_t)v;
                } else if (gg_skip_val(&cur, vt, 0) != 0) goto kv_err;
                continue;
            }
            int handled = 1;
            if (gg_key_eq(k, kl, "general.architecture") && vt == GG_V_STR) {
                const char *sv; size_t n;
                if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                size_t cn = n < sizeof(gm.arch) - 1 ? n : sizeof(gm.arch) - 1;
                memcpy(gm.arch, sv, cn); gm.arch[cn] = '\0';
            } else if (gg_key_eq(k, kl, "general.alignment")) {
                int64_t v = 32; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                if (v > 0 && (v & (v - 1)) == 0 && v <= 4096) { gm.alignment = (uint64_t)v; shard_align = (uint64_t)v; }
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.model") && vt == GG_V_STR) {
                const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                size_t cn = n < sizeof(gm.tok_model) - 1 ? n : sizeof(gm.tok_model) - 1;
                memcpy(gm.tok_model, sv, cn); gm.tok_model[cn] = '\0';
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.pre") && vt == GG_V_STR) {
                const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                size_t cn = n < sizeof(gm.tok_pre) - 1 ? n : sizeof(gm.tok_pre) - 1;
                memcpy(gm.tok_pre, sv, cn); gm.tok_pre[cn] = '\0';
            } else if (gg_key_eq(k, kl, "tokenizer.chat_template") && vt == GG_V_STR) {
                const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                free(gm.chat_tmpl);
                gm.chat_tmpl = (char *)malloc(n + 1);
                if (!gm.chat_tmpl) { set_err(err, err_cap, "Out of memory reading chat_template."); goto cleanup; }
                memcpy(gm.chat_tmpl, sv, n); gm.chat_tmpl[n] = '\0';
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.bos_token_id")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                gm.bos_id = (int)v;
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.eos_token_id")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                gm.eos_id = (int)v;
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.add_bos_token")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                gm.add_bos = v ? 1 : 0;
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.add_space_prefix")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err;
                gm.add_space_prefix = v ? 1 : 0;
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.tokens") && vt == GG_V_ARR) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (gg_read_u32(&cur, &et) != 0 || gg_read_u64(&cur, &cnt) != 0 || et != GG_V_STR) goto kv_err;
                gm.tok_pieces = cur.p; gm.tok_n = cnt;
                for (uint64_t j = 0; j < cnt; j++) { const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err; }
                gm.tok_pieces_bytes = (size_t)(cur.p - gm.tok_pieces);
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.token_type") && vt == GG_V_ARR) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (gg_read_u32(&cur, &et) != 0 || gg_read_u64(&cur, &cnt) != 0 || (et != GG_V_I32 && et != GG_V_U32)) goto kv_err;
                if (cnt > (uint64_t)(cur.end - cur.p) / 4u) goto kv_err;
                gm.tok_types = cur.p; gm.tok_types_n = cnt; cur.p += (size_t)(cnt * 4u);
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.merges") && vt == GG_V_ARR) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (gg_read_u32(&cur, &et) != 0 || gg_read_u64(&cur, &cnt) != 0 || et != GG_V_STR) goto kv_err;
                gm.tok_merges = cur.p; gm.tok_merges_n = cnt;
                for (uint64_t j = 0; j < cnt; j++) { const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err; }
                gm.tok_merges_bytes = (size_t)(cur.p - gm.tok_merges);
            } else if (gg_key_eq(k, kl, "tokenizer.ggml.scores") && vt == GG_V_ARR) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (gg_read_u32(&cur, &et) != 0 || gg_read_u64(&cur, &cnt) != 0 || et != GG_V_F32) goto kv_err;
                if (cnt > (uint64_t)(cur.end - cur.p) / 4u) goto kv_err;
                gm.tok_scores = cur.p; gm.tok_scores_n = cnt; cur.p += (size_t)(cnt * 4u);
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "block_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.layers = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "embedding_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.hidden = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "embedding_length_per_layer")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.ple_dim = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "feed_forward_length")) {
                int v = 0; if (gg_read_arr_uniform_i64(&cur, vt, &v) != 0) goto kv_err; gm.inter = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.head_count")) {
                int v = 0; if (gg_read_arr_uniform_i64(&cur, vt, &v) != 0) goto kv_err; gm.heads = v;
            } else if (gm.arch[0] && (gg_key_suf(k, kl, gm.arch, "attention.head_count_kv") ||
                                      gg_key_suf(k, kl, gm.arch, "attention.kv_head_count"))) {
                int v = 0; if (gg_read_arr_uniform_i64(&cur, vt, &v) != 0) goto kv_err; gm.kv_heads = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.key_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.head_dim = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.key_length_swa")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.head_dim_swa = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.value_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.val_dim = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.q_lora_rank")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.q_lora_rank = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.kv_lora_rank")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.kv_lora_rank = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_group_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.mla_n_group = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_group_used_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.mla_topk_group = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_gating_func")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.router_sig = (v == 2) ? 1 : 0;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.scaling.yarn_log_multiplier")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.mla_mscale = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.shared_kv_layers")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.shared_kv_layers = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.layer_norm_rms_epsilon")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rms_eps = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.freq_base")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rope_theta = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.freq_base_swa")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rope_theta_swa = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "final_logit_softcapping")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.logit_softcap = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.sliding_window_pattern") && vt == GG_V_ARR) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (gg_read_u32(&cur, &et) != 0 || gg_read_u64(&cur, &cnt) != 0 || !gg_scalar_size(et)) goto kv_err;
                gm.swa_pattern_n = 0;
                for (uint64_t j = 0; j < cnt; j++) {
                    int64_t bv = 0;
                    if (gg_val_to_i64(&cur, et, &bv) != 0) goto kv_err;
                    if (j < MAX_LAYERS) {
                        gm.swa_pattern[j] = bv ? 1 : 0;
                        gm.swa_pattern_n = (int)(j + 1);
                    }
                }
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.dimension_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.rot_dim = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.dimension_count_swa")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.rot_dim_swa = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.scaling.type") && vt == GG_V_STR) {
                const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                size_t cn = n < sizeof(gm.rope_scaling_type) - 1 ? n : sizeof(gm.rope_scaling_type) - 1;
                memcpy(gm.rope_scaling_type, sv, cn); gm.rope_scaling_type[cn] = '\0';
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.scaling.factor")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rope_factor = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "rope.scaling.original_context_length")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rope_orig_ctx = v;
            } else if (gm.arch[0] && (gg_key_suf(k, kl, gm.arch, "attention.sliding_window") ||
                                      gg_key_suf(k, kl, gm.arch, "sliding_window"))) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.sliding_window = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.experts = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_used_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.topk = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_feed_forward_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.moe_inter = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_shared_count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.shared_experts = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_shared_feed_forward_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.shared_inter = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_weights_norm")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.norm_topk = v ? 1 : 0;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "expert_weights_scale")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.expert_weights_scale = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "vocab_size_unpadded")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.vocab_unpadded = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "shortconv.l_cache")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.shortconv_l_cache = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "loop.start")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.loop_start = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "loop.end")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.loop_end = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "loop.count")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.loop_count = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "loop.gate_rank")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.loop_gate_rank = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "loop.varying")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.loop_varying = v ? 1 : 0;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attn_res.block_size")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.attn_res_block_size = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.relative_length")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.rel_len = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.relative_extent")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.rel_extent = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.log_scale_floor")) {
                int64_t v; if (gg_val_to_i64(&cur, vt, &v) != 0) goto kv_err; gm.log_scale_floor = (int)v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "activation.situ_beta")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.situ_beta = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "activation.situ_linear_beta")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.situ_linear_beta = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.qk_clip")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.qk_clip = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.relative_clip")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.rel_clip = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "attention.log_scale_alpha")) {
                double v; if (gg_val_to_dbl(&cur, vt, &v) != 0) goto kv_err; gm.log_scale_alpha = v;
            } else if (gm.arch[0] && gg_key_suf(k, kl, gm.arch, "feed_forward_activation") && vt == GG_V_STR) {
                const char *sv; size_t n; if (gg_read_str_view(&cur, &sv, &n) != 0) goto kv_err;
                size_t cn = n < sizeof(gm.ffn_act) - 1 ? n : sizeof(gm.ffn_act) - 1;
                memcpy(gm.ffn_act, sv, cn); gm.ffn_act[cn] = '\0';
            } else {
                handled = 0;
            }
            if (!handled && gg_skip_val(&cur, vt, 0) != 0) goto kv_err;
        }

        if (n_tensors + shard_nt > cap_tensors) {
            uint64_t ncap = n_tensors + shard_nt;
            GgConvTensor *nt = (GgConvTensor *)realloc(tensors, (size_t)ncap * sizeof(GgConvTensor));
            if (!nt) { set_err(err, err_cap, "Out of memory allocating GGUF tensor directory."); goto cleanup; }
            tensors = nt;
            cap_tensors = ncap;
        }
        uint64_t base_idx = n_tensors;
        for (uint64_t i = 0; i < shard_nt; i++) {
            const char *tn = NULL; size_t tl = 0; uint32_t nd = 0;
            if (gg_read_str_view(&cur, &tn, &tl) != 0 || gg_read_u32(&cur, &nd) != 0 || nd < 1 || nd > 4) {
                set_err(err, err_cap, "Malformed GGUF tensor entry %llu in '%s'.", (unsigned long long)i, shard_paths[s]);
                goto cleanup;
            }
            GgConvTensor *gt = &tensors[n_tensors++];
            memset(gt, 0, sizeof *gt);
            size_t cn = tl < sizeof(gt->name) - 1 ? tl : sizeof(gt->name) - 1;
            memcpy(gt->name, tn, cn); gt->name[cn] = '\0';
            gt->ndim = (int)nd;
            for (uint32_t d = 0; d < nd; d++) {
                if (gg_read_u64(&cur, &gt->ne[d]) != 0 || gt->ne[d] == 0) {
                    set_err(err, err_cap, "Malformed dimensions in GGUF tensor '%s'.", gt->name);
                    goto cleanup;
                }
            }
            if (gg_read_u32(&cur, &gt->gtype) != 0 || gg_read_u64(&cur, &gt->rel_off) != 0) {
                set_err(err, err_cap, "Truncated GGUF tensor metadata for '%s'.", gt->name);
                goto cleanup;
            }
        }
        uint64_t data_off = align_up((uint64_t)(cur.p - mfs[s].base), shard_align);
        if (data_off > mfs[s].size) { set_err(err, err_cap, "GGUF tensor payload offset exceeds file size in '%s'.", shard_paths[s]); goto cleanup; }
        for (uint64_t i = base_idx; i < n_tensors; i++) {
            GgConvTensor *gt = &tensors[i];
            size_t rb = gg_row_bytes(gt->gtype, (int)gt->ne[0]);
            if (!rb) continue; /* validated below only for used tensors */
            uint64_t nrows = 1;
            for (int d = 1; d < gt->ndim; d++) nrows *= gt->ne[d];
            uint64_t nb = nrows * (uint64_t)rb + (gt->gtype == GG_T_I2_S ? 32u : 0u);
            if (gt->rel_off <= mfs[s].size - data_off && nb <= mfs[s].size - data_off - gt->rel_off) {
                gt->data = mfs[s].base + data_off + gt->rel_off;
                gt->nbytes = nb;
            }
        }
    }

    int is_bitnet = !strcmp(gm.arch, "bitnet") || !strcmp(gm.arch, "bitnet-b1.58") || !strcmp(gm.arch, "bitnet-25");
    int is_ink    = !strcmp(gm.arch, "inkling2_loop");
    int is_gemma4 = !strcmp(gm.arch, "gemma4");
    int is_si     = !strcmp(gm.arch, "superintelligence");
    int is_mla    = !strcmp(gm.arch, "deepseek2");
    int is_muse   = !strcmp(gm.arch, "muse_glimmer") || !strcmp(gm.arch, "muse-glimmer");
    int arch_ok = !strcmp(gm.arch, "llama") || !strcmp(gm.arch, "mistral") || !strcmp(gm.arch, "mixtral") ||
                  !strcmp(gm.arch, "qwen2") || !strcmp(gm.arch, "qwen2moe") ||
                  !strcmp(gm.arch, "qwen3") || !strcmp(gm.arch, "qwen3moe") ||
                  is_si || is_bitnet || is_ink || is_gemma4 || is_mla || is_muse;
    if (!arch_ok) {
        const char *why = NULL;
        if (strstr(gm.arch, "qwen3next") || strstr(gm.arch, "qwen3_next"))
            why = "qwen3_next is not the Qwen3.5 gated-delta path";
        else if (strstr(gm.arch, "gemma3") || strstr(gm.arch, "gemma2"))
            why = "Gemma 2/3 per-layer sliding windows are not the supported Gemma 4 path";
        else if (strstr(gm.arch, "phi3") || !strcmp(gm.arch, "phi"))
            why = "Phi-3 fused qkv/gate_up is not split onto the existing projections";
        else if (strstr(gm.arch, "gpt-oss") || strstr(gm.arch, "gpt_oss"))
            why = "gpt_oss attention sinks are not a vkllm kernel";
        if (why) {
            set_err(err, err_cap, "Refused GGUF architecture '%s': %s.", gm.arch[0] ? gm.arch : "unknown", why);
            goto cleanup;
        }
        set_err(err, err_cap,
                "Unsupported GGUF architecture '%s' (supported: llama, mistral, mixtral, qwen2, qwen2moe, qwen3, qwen3moe, gemma4, inkling2_loop, superintelligence, bitnet).",
                gm.arch[0] ? gm.arch : "unknown");
        goto cleanup;
    }
    if (is_ink && gm.loop_varying) {
        set_err(err, err_cap, "Inkling-2 variable-pass loops are not supported.");
        goto cleanup;
    }
    int is_neox = starts_with(gm.arch, "qwen") || is_si || is_gemma4 || is_ink || is_bitnet;

    /* Validate extents & quant types up front (fail fast before writing GBs!) */
    const GgConvTensor *rope_freqs_t = NULL;
    const GgConvTensor *rope_freqs_g_t = NULL;
    for (uint64_t i = 0; i < n_tensors; i++) {
        GgConvTensor *gt = &tensors[i];
        if (!strcmp(gt->name, "rope_freqs.weight")) rope_freqs_t = gt;
        if (is_gemma4 && ends_with(gt->name, ".rope_freqs.weight") && !rope_freqs_g_t) rope_freqs_g_t = gt;
        char mapped_tmp[160]; int qk_tmp = 0;
        int el = -1, ee = -1, ep = 0;
        int is_used = gg_map_tensor_name_ex(gt->name, is_gemma4, is_ink, gm.experts > 0, mapped_tmp, sizeof mapped_tmp, &qk_tmp) ||
                      (!is_ink && gg_parse_expert_name(gt->name, &el, &ee, &ep) >= 0) ||
                      !strcmp(gt->name, "rope_freqs.weight") ||
                      (is_gemma4 && ends_with(gt->name, ".rope_freqs.weight"));
        if (!is_used) continue;
        if (!gt->data) {
            size_t rb = gg_row_bytes(gt->gtype, (int)gt->ne[0]);
            if (!rb) {
                set_err(err, err_cap,
                        "Unsupported GGUF quantization type %u on tensor '%s'. "
                        "Use Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q4_0, IQ4_NL, IQ4_XS, Q3_K_M, Q2_K, BF16, F16, or F32.",
                        gt->gtype, gt->name);
            } else {
                set_err(err, err_cap, "GGUF tensor '%s' exceeds file size.", gt->name);
            }
            goto cleanup;
        }
    }

    /* Infer missing dimensions from tensors if needed */
    uint64_t embd_vocab = (is_ink && gm.vocab_unpadded > 0) ? (uint64_t)gm.vocab_unpadded : gm.tok_n;
    if (!is_ink) {
        for (uint64_t i = 0; i < n_tensors; i++) {
            if ((!strcmp(tensors[i].name, "token_embd.weight") || !strcmp(tensors[i].name, "output.weight")) &&
                tensors[i].ndim >= 2 && tensors[i].ne[1] > embd_vocab)
                embd_vocab = tensors[i].ne[1];
        }
    }
    if (gm.kv_heads <= 0) gm.kv_heads = gm.heads;
    if (is_gemma4 && gm.head_dim_swa > 0) {
        /* For Gemma 4, head_dim is SWA head dim and head_dim_g is global head dim */
        int hd_global = gm.head_dim > 0 ? gm.head_dim : gm.head_dim_swa;
        gm.head_dim = gm.head_dim_swa;
        gm.val_dim = hd_global; /* stash global head_dim in val_dim */
    }
    if (gm.head_dim <= 0 && gm.heads > 0) gm.head_dim = gm.hidden / gm.heads;
    if (gm.rot_dim <= 0) gm.rot_dim = gm.head_dim;
    if (gm.rms_eps <= 0.0) gm.rms_eps = 1e-6;
    if (gm.rope_theta <= 0.0) gm.rope_theta = is_bitnet ? 500000.0 : (is_neox ? 1000000.0 : 10000.0);
    if (gm.experts > 0 && gm.moe_inter <= 0) {
        for (uint64_t i = 0; i < n_tensors; i++) {
            int el = -1, ee = -1, ep = 0;
            int k = gg_parse_expert_name(tensors[i].name, &el, &ee, &ep);
            if (k == 0) { gm.moe_inter = (int)tensors[i].ne[1]; break; }
            if (k == 3) { gm.moe_inter = (int)(tensors[i].ne[1] / 2); break; }
        }
    }
    if (gm.experts > 0 && gm.shared_inter <= 0 && is_gemma4 && gm.inter > 0)
        gm.shared_inter = gm.inter;
    if (gm.experts > 0 && gm.shared_inter <= 0 && gm.shared_experts > 0)
        gm.shared_inter = gm.shared_experts * gm.moe_inter;
    if (gm.experts > 0 && gm.shared_inter <= 0) {
        for (uint64_t i = 0; i < n_tensors; i++) {
            if (ends_with(tensors[i].name, ".ffn_gate_shexp.weight") && tensors[i].ndim >= 2) {
                gm.shared_inter = (int)tensors[i].ne[1];
                break;
            }
        }
    }
    if (gm.layers <= 0 || gm.layers > MAX_LAYERS || gm.hidden <= 0 || gm.heads <= 0 || gm.head_dim <= 0) {
        set_err(err, err_cap, "GGUF metadata is missing required dimensions (layers=%d, hidden=%d, heads=%d).",
                gm.layers, gm.hidden, gm.heads);
        goto cleanup;
    }

    /* Build tokenizer blob */
    int tok_im_start = -1, tok_llama3 = -1, tok_inst = -1, tok_think = -1, tok_turn = -1, tok_eos_guess = -1;
    if (gg_build_tokenizer_blob(&gm, is_ink ? (uint32_t)embd_vocab : 0u, &tok_blob,
                                &tok_im_start, &tok_llama3, &tok_inst, &tok_think, &tok_turn,
                                &tok_eos_guess, err, err_cap) != 0)
        goto cleanup;

    /* Populate ModelCfg */
    mc.is_llama = !is_ink;
    mc.is_gemma = is_gemma4;
    mc.is_si = is_si;
    mc.rms_eps = (float)gm.rms_eps;
    mc.rope_theta = is_ink ? 0.0f : (float)gm.rope_theta;
    mc.ple_layer = -1;
    int32_t *c = mc.cfg;
    c[C_HIDDEN]       = gm.hidden;
    c[C_LAYERS]       = gm.layers;
    c[C_VOCAB]        = (int)embd_vocab;
    c[C_HEADS]        = gm.heads;
    c[C_KV_HEADS]     = gm.kv_heads;
    c[C_HEAD_DIM]     = gm.head_dim;
    c[C_ROT_DIM]      = is_ink ? 0 : (is_gemma4 && gm.rot_dim_swa > 0 ? gm.rot_dim_swa : gm.rot_dim);
    c[C_EXPERTS]      = gm.experts;
    c[C_TOPK]         = gm.experts > 0 ? gm.topk : 0;
    c[C_MOE_INTER]    = gm.experts > 0 ? gm.moe_inter : 0;
    c[C_SHARED_INTER] = gm.experts > 0 ? gm.shared_inter : 0;
    c[C_HC]           = 1;
    c[C_PLE_LAYER]    = -1;
    c[C_NGRAM]        = 3;
    c[C_HEADS_PER_NGRAM] = 8;
    c[C_PLE_CONV_K]   = 4;
    c[C_EOS]          = gm.eos_id >= 0 ? gm.eos_id : (tok_eos_guess >= 0 ? tok_eos_guess : 0);
    c[C_NORM_TOPK]    = gm.norm_topk >= 0 ? gm.norm_topk : (strcmp(gm.arch, "qwen2moe") != 0);
    c[C_INTER]        = (is_ink || gm.experts > 0) ? 0 : gm.inter;
    c[C_FAMILY]       = is_ink ? FAMILY_INKLING2 : FAMILY_LLAMA;
    c[C_BOS]          = is_ink ? 0 : gm.bos_id;
    c[C_WINDOW]       = gm.sliding_window;

    if (is_ink) {
        c[C_CONV_K]       = gm.shortconv_l_cache;
        c[C_ROUTER]       = 1;
        c[C_ROUTE_SCALE]  = (int)llround(gm.expert_weights_scale * 10000.0);
        c[C_INK_LOOP_START] = gm.loop_start;
        c[C_INK_LOOP_END]   = gm.loop_end;
        c[C_INK_PASSES]     = gm.loop_count;
        c[C_INK_GATE_RANK]  = gm.loop_gate_rank;
        c[C_INK_BLOCK]      = gm.attn_res_block_size;
        c[C_INK_SWA]        = gm.sliding_window;
        c[C_INK_NREL]       = gm.rel_len;
        c[C_INK_EXTENT]     = gm.rel_extent;
        c[C_INK_LOG_FLOOR]  = gm.log_scale_floor;
        for (int l = 0; l < gm.layers; l++)
            mc.layer_types[l] = (l < gm.swa_pattern_n && gm.swa_pattern[l]) ? 0 : 1;
    } else {
        for (int l = 0; l < gm.layers; l++) {
            if (gm.swa_pattern_n >= gm.layers)
                mc.layer_types[l] = (gm.sliding_window > 0 && gm.swa_pattern[l]) ? 2 : 1;
            else if (is_si && gm.sliding_window > 0)
                mc.layer_types[l] = ((l + 1) % 4 == 0) ? 1 : 2;
            else
                mc.layer_types[l] = gm.sliding_window > 0 ? 2 : 1;
        }
    }

    int gemma_hd_g = gm.val_dim > 0 ? gm.val_dim : gm.head_dim;
    int gemma_rot_g = gm.rot_dim > 0 ? gm.rot_dim : gemma_hd_g;
    if (is_gemma4) {
        int has_k_eq_v = 0;
        for (int l = 0; l < gm.layers; l++) {
            if (mc.layer_types[l] == 1 && l < gm.layers - gm.shared_kv_layers) {
                char kname[64], vname[64];
                snprintf(kname, sizeof kname, "blk.%d.attn_k.weight", l);
                snprintf(vname, sizeof vname, "blk.%d.attn_v.weight", l);
                int has_k = 0, has_v = 0;
                for (uint64_t i = 0; i < n_tensors; i++) {
                    if (!strcmp(tensors[i].name, kname)) has_k = 1;
                    if (!strcmp(tensors[i].name, vname)) has_v = 1;
                }
                if (has_k && !has_v) has_k_eq_v = 1;
                break;
            }
        }
        c[C_G_PLE]     = gm.ple_dim;
        c[C_G_KVSHARE] = gm.shared_kv_layers;
        c[C_G_SOFTCAP] = gm.logit_softcap > 0.0 ? (int)llround(gm.logit_softcap * 1000.0) : 0;
        c[C_G_FLAGS]   = (has_k_eq_v ? 1 : 0) | 2 | ((gm.shared_kv_layers > 0 && gm.experts == 0) ? 4 : 0);
        if (gm.rope_theta_swa > 0.0) mc.rope_theta = (float)gm.rope_theta_swa;
    }

    if (is_si) {
        c[C_G_FLAGS] |= 8;
        if (gm.logit_softcap > 0.0)
            c[C_G_SOFTCAP] = (int)llround(gm.logit_softcap * 1000.0);
    }
    if (is_muse) {
        mc.is_muse = 1;
        c[C_G_FLAGS] |= GFLAG_MUSE;
        c[C_G_SOFTCAP] = (int)llround((gm.logit_softcap > 0.0 ? gm.logit_softcap : 20.0) * 1000.0);
        mc.muse_params[0] = 1e-8f;
        mc.muse_params[1] = 0.19611613513818404f;
        mc.muse_params[2] = 1.0f;
        mc.muse_params[3] = 3.87f;
        for (int l = 0; l < gm.layers; l++)
            mc.muse_layer_rope[l] = (mc.layer_types[l] == 2) ? 1.0f : 0.0f;
    }
    if ((is_bitnet && strcmp(gm.ffn_act, "silu") != 0) ||
        !strcmp(gm.ffn_act, "relu2") || !strcmp(gm.ffn_act, "squared_relu")) {
        c[C_G_FLAGS] |= 16;
    }
    if (is_mla) {
        int kv_rank = gm.kv_lora_rank > 0 ? gm.kv_lora_rank : 512;
        int d_rope = gm.rot_dim > 0 ? gm.rot_dim : 64;
        int d_nope = gm.head_dim > d_rope ? (gm.head_dim - d_rope) : 128;
        int v_dim = gm.val_dim > 0 ? gm.val_dim : d_nope;
        mc.is_mla = 1;
        c[C_KV_HEADS] = 1;
        c[C_HEAD_DIM] = kv_rank + d_rope;
        c[C_ROT_DIM] = d_rope;
        c[C_G_FLAGS] |= 32;
        c[C_ROUTER] = gm.router_sig ? 1 : 0;
        if (gm.expert_weights_scale > 0.0) c[C_ROUTE_SCALE] = (int)llround(gm.expert_weights_scale * 10000.0);
        if (gm.inter > 0) c[C_INTER] = gm.inter;
        double mscale = (gm.rope_factor > 1.0 && gm.mla_mscale > 0.0) ? (gm.mla_mscale * log(gm.rope_factor) + 1.0) : 1.0;
        memset(mc.mla_params, 0, sizeof mc.mla_params);
        mc.mla_params[0] = (float)gm.q_lora_rank;
        mc.mla_params[1] = (float)kv_rank;
        mc.mla_params[2] = (float)d_nope;
        mc.mla_params[3] = (float)d_rope;
        mc.mla_params[4] = (float)v_dim;
        mc.mla_params[5] = (float)((mscale * mscale) / sqrt((double)(d_nope + d_rope)));
        mc.mla_params[6] = (float)(gm.mla_n_group > 0 ? gm.mla_n_group : 1);
        mc.mla_params[7] = (float)(gm.mla_topk_group > 0 ? gm.mla_topk_group : 1);
    }

    /* Chat template flags */
    if (!is_ink) {
        const char *tmpl = gm.chat_tmpl ? gm.chat_tmpl : "";
        int flags = 0;
        int kind = detect_chat_kind(tmpl);
        if (kind) {
            flags |= 3 | (kind << CHAT_KIND_SHIFT);
        } else if (is_gemma4 || tok_turn >= 0) {
            flags |= 3 | (CHAT_KIND_GEMMA4 << CHAT_KIND_SHIFT) | CHAT_BOS;
        } else if (is_bitnet && tok_llama3 >= 0 && !strstr(tmpl, "<|start_header_id|>") && !strstr(tmpl, "<|im_start|>")) {
            flags |= 3 | (CHAT_KIND_BITNET << CHAT_KIND_SHIFT) | CHAT_BOS;
        } else if (strstr(tmpl, "<|start_header_id|>")) {
            flags |= 1;
        } else if (strstr(tmpl, "<|im_start|>")) {
            flags |= 0;
        } else if (tok_im_start >= 0) {
            flags |= 0;
        } else if (tok_llama3 >= 0) {
            flags |= 1 | CHAT_BOS;
        } else if (tok_inst >= 0) {
            flags |= 3 | (CHAT_KIND_MISTRAL3 << CHAT_KIND_SHIFT) | CHAT_BOS;
        } else {
            flags |= 2;
        }
        if (strstr(tmpl, "bos_token") || gm.add_bos == 1) flags |= CHAT_BOS;
        if (gm.add_bos == 1) flags |= CHAT_RAW_BOS;
        if (strstr(tmpl, "enable_thinking") || (tok_think >= 0 && strstr(tmpl, "<think>"))) flags |= CHAT_THINK;
        if (strstr(tmpl, "Cutting Knowledge Date")) flags |= CHAT_PREAMBLE;
        if (strstr(tmpl, "strftime_now")) flags |= CHAT_DATE_NOW;
        if (strstr(tmpl, "<function name=\"") && strstr(tmpl, "<tool_response>")) flags |= CHAT_TOOLS_XML;
        if (strstr(tmpl, "Given the following functions") && strstr(tmpl, "tojson(indent=4)")) flags |= CHAT_TOOLS_JSON;
        if (strstr(tmpl, "<tool_call>") && strstr(tmpl, "<function=")) flags |= CHAT_TOOLS_QWEN;
        c[C_CHAT] = flags;
        if ((flags & CHAT_STYLE_MASK) == 0 && tmpl[0]) mc.default_system = extract_default_system(tmpl);
        if (is_si && !mc.default_system) mc.default_system = xstrdup("Reasoning effort: medium");
    }

    /* Build RoPE inv_freq table (skipped for Inkling-2 which uses ALiBi/relative bias) */
    if (!is_ink) {
        int swa_rot = c[C_ROT_DIM];
        int half = swa_rot / 2;
        mc.rope_inv_len = half + 1;
        mc.rope_inv_freq = (float *)malloc((size_t)mc.rope_inv_len * sizeof(float));
        if (!mc.rope_inv_freq) { set_err(err, err_cap, "Out of memory allocating RoPE table."); goto cleanup; }
        double lin_factor = (!strcmp(gm.rope_scaling_type, "linear") && gm.rope_factor > 0.0) ? gm.rope_factor : 1.0;
        double base_theta = ((is_si || is_gemma4) && gm.rope_theta_swa > 0.0) ? gm.rope_theta_swa : gm.rope_theta;
        if (is_si || is_gemma4) mc.rope_theta = (float)base_theta;
        for (int i = 0; i < half; i++) {
            double inv = 1.0 / pow(base_theta, (double)(2 * i) / (double)swa_rot);
            mc.rope_inv_freq[i] = (float)(inv / lin_factor);
        }
        mc.rope_inv_freq[half] = 1.0f;
        if (rope_freqs_t && rope_freqs_t->data && (int)rope_freqs_t->ne[0] >= half) {
            float *rf = (float *)malloc((size_t)rope_freqs_t->ne[0] * sizeof(float));
            if (rf) {
                gg_decode_row_to_f32(rope_freqs_t->data, rope_freqs_t->gtype, (int)rope_freqs_t->ne[0], rf, 0);
                for (int i = 0; i < half; i++) if (rf[i] > 0.0f && isfinite(rf[i])) mc.rope_inv_freq[i] /= rf[i];
                free(rf);
            }
        }
        if (is_si || is_gemma4) {
            int g_rot = is_gemma4 ? gemma_rot_g : swa_rot;
            int g_hd  = is_gemma4 ? gemma_hd_g : swa_rot;
            int g_half = g_hd / 2;
            int g_rot_half = g_rot / 2;
            mc.rope_inv_g_len = g_half;
            mc.rope_inv_freq_g = (float *)calloc((size_t)mc.rope_inv_g_len, sizeof(float));
            if (!mc.rope_inv_freq_g) { set_err(err, err_cap, "Out of memory allocating global RoPE table."); goto cleanup; }
            for (int i = 0; i < g_rot_half && i < g_half; i++) {
                double inv = 1.0 / pow(gm.rope_theta, (double)(2 * i) / (double)(is_gemma4 ? g_hd : g_rot));
                mc.rope_inv_freq_g[i] = (float)(inv / lin_factor);
            }
            if (is_gemma4 && rope_freqs_g_t && rope_freqs_g_t->data && (int)rope_freqs_g_t->ne[0] >= g_rot_half) {
                float *rf = (float *)malloc((size_t)rope_freqs_g_t->ne[0] * sizeof(float));
                if (rf) {
                    gg_decode_row_to_f32(rope_freqs_g_t->data, rope_freqs_g_t->gtype, (int)rope_freqs_g_t->ne[0], rf, 0);
                    for (int i = 0; i < g_rot_half && i < g_half; i++) {
                        if (isfinite(rf[i]) && rf[i] > 0.0f)
                            mc.rope_inv_freq_g[i] = (rf[i] >= 1e20f) ? 0.0f : (mc.rope_inv_freq_g[i] / rf[i]);
                    }
                    free(rf);
                }
            }
        }
    }

    /* Initialize thread pool */
    int nthreads = opt->threads > 0 ? opt->threads : cpu_count();
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    if (pool_size() <= 0) pool_init(nthreads);
    int max_threads = pool_size() > 0 ? pool_size() : 1;

    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) goto cleanup;
    writer_open_ok = 1;

    if (!opt->quiet) {
        fprintf(stderr, "convert(gguf): %s (%s, %d shard%s, %d layers%s) -> %s (%d threads%s)\n",
                opt->src_dir, gm.arch, n_shards, n_shards == 1 ? "" : "s", gm.layers, gm.experts ? ", MoE" : "",
                opt->out_path, max_threads, (!is_ink && opt->repack) ? ", native WT_RP" : "");
    }

    int has_embed = 0, has_lm_head = 0;
    uint64_t total_src = 0, done_src = 0;
    double last_prog = 0.0;
    for (uint64_t i = 0; i < n_tensors; i++)
        if (tensors[i].data && strcmp(tensors[i].name, "rope_freqs.weight") != 0) total_src += tensors[i].nbytes;
    rc = conv_report_progress(opt, t0, &last_prog, 0, total_src, w.end, "Starting GGUF conversion...", 1, err, err_cap);

    if (rc == 0 && is_ink) {
        float params[8] = {
            (float)gm.situ_beta, (float)gm.situ_linear_beta, (float)gm.qk_clip,
            (float)gm.rel_clip, (float)gm.log_scale_alpha, (float)gm.logit_softcap, 1e-6f, 0.0f
        };
        uint64_t sh[4] = { 8, 0, 0, 0 };
        rc = writer_add_blob(&w, "ink.params", WT_F32, 1, sh, params, sizeof params, err, err_cap);
    }

    /* Pass A: MoE experts (packed 3D *_exps.weight or split per-expert; Inkling-2 emits verbatim in Pass B) */
    if (gm.experts > 0 && !is_ink) {
        for (int l = 0; l < gm.layers && rc == 0; l++) {
            GgConvTensor *p_gu = NULL, *p_gate = NULL, *p_up = NULL, *p_down = NULL;
            GgConvTensor **s_gate = NULL, **s_up = NULL, **s_down = NULL;
            int found_split = 0;
            for (uint64_t i = 0; i < n_tensors; i++) {
                if (tensors[i].consumed) continue;
                int el = -1, ee = -1, ep = 0;
                int kind = gg_parse_expert_name(tensors[i].name, &el, &ee, &ep);
                if (kind < 0 || el != l) continue;
                if (ep) {
                    if (kind == 3) p_gu = &tensors[i];
                    else if (kind == 0) p_gate = &tensors[i];
                    else if (kind == 1) p_up = &tensors[i];
                    else p_down = &tensors[i];
                    tensors[i].consumed = 1;
                } else if (ee >= 0 && ee < gm.experts) {
                    if (!s_gate) {
                        s_gate = (GgConvTensor **)calloc((size_t)gm.experts, sizeof(GgConvTensor *));
                        s_up   = (GgConvTensor **)calloc((size_t)gm.experts, sizeof(GgConvTensor *));
                        s_down = (GgConvTensor **)calloc((size_t)gm.experts, sizeof(GgConvTensor *));
                        if (!s_gate || !s_up || !s_down) {
                            free(s_gate); free(s_up); free(s_down);
                            set_err(err, err_cap, "Out of memory collecting GGUF split experts.");
                            rc = -1; break;
                        }
                    }
                    if (kind == 0) s_gate[ee] = &tensors[i];
                    else if (kind == 1) s_up[ee] = &tensors[i];
                    else s_down[ee] = &tensors[i];
                    tensors[i].consumed = 1;
                    found_split = 1;
                }
            }
            if (rc != 0) break;
            if (!p_gu && !p_gate && !found_split) continue; /* e.g., dense layer in hybrid MoE */

            char gu_name[128], dn_name[128];
            snprintf(gu_name, sizeof gu_name, "layers.%d.mlp.experts.gate_up_proj", l);
            snprintf(dn_name, sizeof dn_name, "layers.%d.mlp.experts.down_proj", l);

            if (p_gu && p_down) {
                if (p_gu->ndim != 3 || p_down->ndim != 3 ||
                    (int)p_gu->ne[2] != gm.experts || (int)p_down->ne[2] != gm.experts) {
                    set_err(err, err_cap, "Unexpected fused 3D MoE tensor shapes at layer %d.", l);
                    rc = -1;
                } else {
                    uint64_t d = p_gu->ne[0], two_mi = p_gu->ne[1], E = (uint64_t)gm.experts;
                    size_t gu_rb = gg_row_bytes(p_gu->gtype, (int)d);
                    uint64_t gu_shape[4] = { E, two_mi, d, 0 };
                    int gu_qt = select_qtype(gu_name, 3, gu_shape, ST_BF16, opt->dense_type, opt->expert_type);
                    int gu_rp = (two_mi >= 4 && (two_mi % 4) == 0) && is_repack_eligible(gu_name, gu_qt, 3, gu_shape, opt->repack);
                    uint64_t start_off = 0;
                    if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                    uint64_t gu_eb = p_gu->nbytes / E;
                    for (uint64_t e = 0; e < E && rc == 0; e++) {
                        const uint8_t *gue = p_gu->data + e * two_mi * gu_rb;
                        if (gg_stream_quantize_rows(&w, gue, p_gu->gtype, (int64_t)two_mi, (int)d,
                                                    gu_qt, gu_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                            rc = -1;
                        else done_src += gu_eb;
                    }
                    if (rc == 0) {
                        uint32_t stored_qt = (uint32_t)(gu_rp ? weight_to_rp(gu_qt) : gu_qt);
                        if (writer_add_dir(&w, gu_name, stored_qt, 3, gu_shape, start_off, w.end - start_off) != 0) rc = -1;
                    }
                    if (rc == 0) {
                        uint64_t dn_cols = p_down->ne[0], dn_rows = p_down->ne[1];
                        size_t dn_rb = gg_row_bytes(p_down->gtype, (int)dn_cols);
                        uint64_t dn_shape[4] = { E, dn_rows, dn_cols, 0 };
                        int dn_qt = select_qtype(dn_name, 3, dn_shape, ST_BF16, opt->dense_type, opt->expert_type);
                        int dn_rp = is_repack_eligible(dn_name, dn_qt, 3, dn_shape, opt->repack);
                        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                        uint64_t dn_eb = p_down->nbytes / E;
                        for (uint64_t e = 0; e < E && rc == 0; e++) {
                            const uint8_t *de = p_down->data + e * dn_rows * dn_rb;
                            if (gg_stream_quantize_rows(&w, de, p_down->gtype, (int64_t)dn_rows, (int)dn_cols,
                                                        dn_qt, dn_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                                rc = -1;
                            else done_src += dn_eb;
                        }
                        if (rc == 0) {
                            uint32_t stored_qt = (uint32_t)(dn_rp ? weight_to_rp(dn_qt) : dn_qt);
                            if (writer_add_dir(&w, dn_name, stored_qt, 3, dn_shape, start_off, w.end - start_off) != 0) rc = -1;
                        }
                    }
                }
            } else if (p_gate && p_up && p_down) {
                if (p_gate->ndim != 3 || p_up->ndim != 3 || p_down->ndim != 3 ||
                    (int)p_gate->ne[2] != gm.experts || (int)p_up->ne[2] != gm.experts || (int)p_down->ne[2] != gm.experts) {
                    set_err(err, err_cap, "Unexpected 3D MoE tensor shapes at layer %d.", l);
                    rc = -1;
                } else {
                    uint64_t d = p_gate->ne[0], mi = p_gate->ne[1], E = (uint64_t)gm.experts;
                    size_t gate_rb = gg_row_bytes(p_gate->gtype, (int)d);
                    size_t up_rb   = gg_row_bytes(p_up->gtype, (int)d);
                    uint64_t gu_shape[4] = { E, 2 * mi, d, 0 };
                    int gu_qt = select_qtype(gu_name, 3, gu_shape, ST_BF16, opt->dense_type, opt->expert_type);
                    int gu_rp = (mi >= 4 && (mi % 4) == 0) && is_repack_eligible(gu_name, gu_qt, 3, gu_shape, opt->repack);
                    uint64_t start_off = 0;
                    if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                    uint64_t gu_eb = (p_gate->nbytes + p_up->nbytes) / E;
                    for (uint64_t e = 0; e < E && rc == 0; e++) {
                        const uint8_t *ge = p_gate->data + e * mi * gate_rb;
                        const uint8_t *ue = p_up->data   + e * mi * up_rb;
                        if (gg_stream_quantize_rows(&w, ge, p_gate->gtype, (int64_t)mi, (int)d,
                                                    gu_qt, gu_rp, 0, 0, 0, max_threads, err, err_cap) != 0 ||
                            gg_stream_quantize_rows(&w, ue, p_up->gtype, (int64_t)mi, (int)d,
                                                    gu_qt, gu_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                            rc = -1;
                        else {
                            done_src += gu_eb;
                            if (((e & 7) == 7 || e + 1 == E) && opt->progress_cb) {
                                char msg[128];
                                snprintf(msg, sizeof msg, "Quantizing MoE layer %d / %d", l + 1, gm.layers);
                                if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                            }
                        }
                    }
                    if (rc == 0) {
                        uint32_t stored_qt = (uint32_t)(gu_rp ? weight_to_rp(gu_qt) : gu_qt);
                        if (writer_add_dir(&w, gu_name, stored_qt, 3, gu_shape, start_off, w.end - start_off) != 0) {
                            set_err(err, err_cap, "Out of memory recording '%s'.", gu_name);
                            rc = -1;
                        }
                    }
                    if (rc == 0) {
                        uint64_t dn_cols = p_down->ne[0], dn_rows = p_down->ne[1];
                        size_t dn_rb = gg_row_bytes(p_down->gtype, (int)dn_cols);
                        uint64_t dn_shape[4] = { E, dn_rows, dn_cols, 0 };
                        int dn_qt = select_qtype(dn_name, 3, dn_shape, ST_BF16, opt->dense_type, opt->expert_type);
                        int dn_rp = is_repack_eligible(dn_name, dn_qt, 3, dn_shape, opt->repack);
                        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                        uint64_t dn_eb = p_down->nbytes / E;
                        for (uint64_t e = 0; e < E && rc == 0; e++) {
                            const uint8_t *de = p_down->data + e * dn_rows * dn_rb;
                            if (gg_stream_quantize_rows(&w, de, p_down->gtype, (int64_t)dn_rows, (int)dn_cols,
                                                        dn_qt, dn_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                                rc = -1;
                            else {
                                done_src += dn_eb;
                                if (((e & 7) == 7 || e + 1 == E) && opt->progress_cb) {
                                    char msg[128];
                                    snprintf(msg, sizeof msg, "Quantizing MoE layer %d / %d", l + 1, gm.layers);
                                    if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                                }
                            }
                        }
                        if (rc == 0) {
                            uint32_t stored_qt = (uint32_t)(dn_rp ? weight_to_rp(dn_qt) : dn_qt);
                            if (writer_add_dir(&w, dn_name, stored_qt, 3, dn_shape, start_off, w.end - start_off) != 0) {
                                set_err(err, err_cap, "Out of memory recording '%s'.", dn_name);
                                rc = -1;
                            }
                        }
                    }
                }
            } else if (found_split) {
                int complete = 1;
                for (int e = 0; e < gm.experts; e++)
                    if (!s_gate[e] || !s_up[e] || !s_down[e]) { complete = 0; break; }
                if (!complete) {
                    set_err(err, err_cap, "Incomplete split GGUF experts at layer %d.", l);
                    rc = -1;
                } else {
                    uint64_t d = s_gate[0]->ne[0], mi = s_gate[0]->ne[1], E = (uint64_t)gm.experts;
                    uint64_t gu_shape[4] = { E, 2 * mi, d, 0 };
                    int gu_qt = select_qtype(gu_name, 3, gu_shape, ST_BF16, opt->dense_type, opt->expert_type);
                    int gu_rp = (mi >= 4 && (mi % 4) == 0) && is_repack_eligible(gu_name, gu_qt, 3, gu_shape, opt->repack);
                    uint64_t start_off = 0;
                    if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                    for (int e = 0; e < gm.experts && rc == 0; e++) {
                        if (gg_stream_quantize_rows(&w, s_gate[e]->data, s_gate[e]->gtype, (int64_t)mi, (int)d,
                                                    gu_qt, gu_rp, 0, 0, 0, max_threads, err, err_cap) != 0 ||
                            gg_stream_quantize_rows(&w, s_up[e]->data, s_up[e]->gtype, (int64_t)mi, (int)d,
                                                    gu_qt, gu_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                            rc = -1;
                        else {
                            done_src += s_gate[e]->nbytes + s_up[e]->nbytes;
                            if (((e & 7) == 7 || e + 1 == gm.experts) && opt->progress_cb) {
                                char msg[128];
                                snprintf(msg, sizeof msg, "Quantizing MoE layer %d / %d", l + 1, gm.layers);
                                if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                            }
                        }
                    }
                    if (rc == 0) {
                        uint32_t stored_qt = (uint32_t)(gu_rp ? weight_to_rp(gu_qt) : gu_qt);
                        if (writer_add_dir(&w, gu_name, stored_qt, 3, gu_shape, start_off, w.end - start_off) != 0) rc = -1;
                    }
                    if (rc == 0) {
                        uint64_t dn_cols = s_down[0]->ne[0], dn_rows = s_down[0]->ne[1];
                        uint64_t dn_shape[4] = { E, dn_rows, dn_cols, 0 };
                        int dn_qt = select_qtype(dn_name, 3, dn_shape, ST_BF16, opt->dense_type, opt->expert_type);
                        int dn_rp = is_repack_eligible(dn_name, dn_qt, 3, dn_shape, opt->repack);
                        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
                        for (int e = 0; e < gm.experts && rc == 0; e++) {
                            if (gg_stream_quantize_rows(&w, s_down[e]->data, s_down[e]->gtype, (int64_t)dn_rows, (int)dn_cols,
                                                        dn_qt, dn_rp, 0, 0, 0, max_threads, err, err_cap) != 0)
                                rc = -1;
                            else {
                                done_src += s_down[e]->nbytes;
                                if (((e & 7) == 7 || e + 1 == gm.experts) && opt->progress_cb) {
                                    char msg[128];
                                    snprintf(msg, sizeof msg, "Quantizing MoE layer %d / %d", l + 1, gm.layers);
                                    if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) rc = -1;
                                }
                            }
                        }
                        if (rc == 0) {
                            uint32_t stored_qt = (uint32_t)(dn_rp ? weight_to_rp(dn_qt) : dn_qt);
                            if (writer_add_dir(&w, dn_name, stored_qt, 3, dn_shape, start_off, w.end - start_off) != 0) rc = -1;
                        }
                    }
                }
            } else {
                set_err(err, err_cap, "Incomplete packed GGUF experts at layer %d.", l);
                rc = -1;
            }
            free(s_gate); free(s_up); free(s_down);
            if (!opt->quiet && rc == 0) {
                fprintf(stderr, "\rconvert(gguf): experts layer %d/%d (%.2f GB)   ",
                        l + 1, gm.layers, (double)w.end / 1e9);
                fflush(stderr);
            }
            if (rc == 0 && opt->progress_cb) {
                char msg[128];
                snprintf(msg, sizeof msg, "Quantizing MoE layer %d / %d", l + 1, gm.layers);
                if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 1, err, err_cap) != 0) rc = -1;
            }
        }
    }

    /* Pass B: all dense, norm, embedding, and router tensors (plus all Inkling-2 tensors) */
    for (uint64_t i = 0; i < n_tensors && rc == 0; i++) {
        GgConvTensor *gt = &tensors[i];
        if (gt->consumed) continue;
        char name[160];
        int is_qk = 0;
        if (!gg_map_tensor_name_ex(gt->name, is_gemma4, is_ink, gm.experts > 0, name, sizeof name, &is_qk)) continue;
        gt->consumed = 1;

        if (is_gemma4 && should_skip_tensor(&mc, name)) continue;

        if (!strcmp(name, "embed_tokens.weight")) has_embed = 1;
        if (!strcmp(name, "lm_head.weight")) has_lm_head = 1;

        uint64_t shape[4] = { 0, 0, 0, 0 };
        int ndim = gt->ndim;
        for (int d = 0; d < ndim; d++) shape[d] = gt->ne[ndim - 1 - d];
        if (is_ink && gm.vocab_unpadded > 0 &&
            (!strcmp(gt->name, "token_embd.weight") || !strcmp(gt->name, "output.weight")) &&
            (uint64_t)gm.vocab_unpadded < shape[0]) {
            shape[0] = (uint64_t)gm.vocab_unpadded;
        }

        int is_ternary_src = (gt->gtype == GG_T_TQ1_0 || gt->gtype == GG_T_TQ2_0 || gt->gtype == GG_T_I2_S);
        int qt = select_qtype(name, ndim, shape, ST_BF16, opt->dense_type, opt->expert_type);
        if (is_ink) {
            if (gt->gtype == GG_T_F32 || gt->gtype == GG_T_F16 || gt->gtype == GG_T_BF16) {
                qt = WT_F32;
            } else {
                qt = strstr(name, ".mlp.experts.") ? opt->expert_type : opt->dense_type;
                if (gt->gtype == GG_T_IQ4_NL && strstr(name, ".mlp.experts.") && opt->expert_type == WT_Q4)
                    qt = WT_IQ4NL; /* lossless default for Inkling-2 IQ4_NL experts */
                if (qt == WT_IQ4NL && gt->gtype != GG_T_IQ4_NL) qt = WT_Q8;
                if ((shape[ndim - 1] % QBLOCK) != 0) qt = WT_F32;
            }
        } else if (is_ternary_src && ndim == 2 &&
            strcmp(name, "embed_tokens.weight") != 0 && strcmp(name, "lm_head.weight") != 0 &&
            opt->dense_type != WT_F32) {
            qt = WT_TQ2;
        }
        int do_rp = is_ink ? 0 : is_repack_eligible(name, qt, ndim, shape, opt->repack);
        int norm_shift = is_ink ? 0 : needs_norm_shift(&mc, name);
        int unperm = (!is_neox && is_qk);
        int cols = (int)shape[ndim - 1];
        int64_t rows = 1;
        for (int d = 0; d < ndim - 1; d++) rows *= (int64_t)shape[d];

        if (is_mla && ends_with(name, ".self_attn.kv_b_proj.weight") && gt->ndim == 2) {
            int nh = c[C_HEADS], kvr = (int)mc.mla_params[1], dn = (int)mc.mla_params[2], vd = (int)mc.mla_params[4];
            size_t rb_in = gg_row_bytes(gt->gtype, kvr);
            float *full_f32 = (float *)malloc((size_t)nh * (size_t)(dn + vd) * (size_t)kvr * sizeof(float));
            float *kb_f32 = (float *)malloc((size_t)nh * (size_t)kvr * (size_t)dn * sizeof(float));
            float *vb_f32 = (float *)malloc((size_t)nh * (size_t)vd * (size_t)kvr * sizeof(float));
            if (!rb_in || !full_f32 || !kb_f32 || !vb_f32) {
                free(full_f32); free(kb_f32); free(vb_f32);
                set_err(err, err_cap, "Out of memory splitting GGUF MLA attn_kv_b."); rc = -1; break;
            }
            for (int64_t r = 0; r < (int64_t)nh * (dn + vd); r++)
                gg_decode_row_to_f32(gt->data + (size_t)r * rb_in, gt->gtype, kvr, full_f32 + (size_t)r * kvr, 0);
            for (int h = 0; h < nh; h++) {
                const float *hk = full_f32 + (size_t)h * (dn + vd) * kvr;
                const float *hv = hk + (size_t)dn * kvr;
                float *dst_k = kb_f32 + (size_t)h * kvr * dn;
                float *dst_v = vb_f32 + (size_t)h * vd * kvr;
                for (int j = 0; j < dn; j++)
                    for (int r = 0; r < kvr; r++)
                        dst_k[(size_t)r * dn + j] = hk[(size_t)j * kvr + r];
                memcpy(dst_v, hv, sizeof(float) * (size_t)vd * (size_t)kvr);
            }
            free(full_f32);
            char kb_name[160], vb_name[160];
            snprintf(kb_name, sizeof kb_name, "%s", name); replace_substr(kb_name, sizeof kb_name, "kv_b_proj.weight", "k_b_proj.weight");
            snprintf(vb_name, sizeof vb_name, "%s", name); replace_substr(vb_name, sizeof vb_name, "kv_b_proj.weight", "v_b_proj.weight");
            uint64_t ksh[4] = {(uint64_t)nh * kvr, (uint64_t)dn, 0, 0};
            uint64_t vsh[4] = {(uint64_t)nh * vd, (uint64_t)kvr, 0, 0};
            int kqt = select_qtype(kb_name, 2, ksh, ST_F32, opt->dense_type, opt->expert_type);
            int vqt = select_qtype(vb_name, 2, vsh, ST_F32, opt->dense_type, opt->expert_type);
            uint64_t off_k = 0, off_v = 0;
            if (writer_begin_tensor(&w, &off_k, err, err_cap) != 0 ||
                stream_quantize_rows(&w, (const uint8_t *)kb_f32, ST_F32, 4, (int64_t)ksh[0], dn, kqt, 0, 0, max_threads, err, err_cap) != 0 ||
                writer_add_dir(&w, kb_name, (uint32_t)kqt, 2, ksh, off_k, w.end - off_k) != 0 ||
                writer_begin_tensor(&w, &off_v, err, err_cap) != 0 ||
                stream_quantize_rows(&w, (const uint8_t *)vb_f32, ST_F32, 4, (int64_t)vsh[0], kvr, vqt, 0, 0, max_threads, err, err_cap) != 0 ||
                writer_add_dir(&w, vb_name, (uint32_t)vqt, 2, vsh, off_v, w.end - off_v) != 0) {
                free(kb_f32); free(vb_f32); rc = -1; break;
            }
            free(kb_f32); free(vb_f32);
            done_src += gt->nbytes;
            continue;
        }
        if (is_mla && (ends_with(name, ".self_attn.k_b_proj.weight") || ends_with(name, ".self_attn.v_b_proj.weight")) && ndim == 3) {
            shape[0] = shape[0] * shape[1];
            shape[1] = shape[2];
            shape[2] = 0;
            ndim = 2;
        }

        if (ndim == 1 && unperm) {
            /* Un-permute 1D Q/K bias */
            float *raw = (float *)malloc((size_t)cols * sizeof(float));
            float *out_b = (float *)malloc((size_t)cols * sizeof(float));
            if (!raw || !out_b) { free(raw); free(out_b); set_err(err, err_cap, "Out of memory converting bias."); rc = -1; break; }
            gg_decode_row_to_f32(gt->data, gt->gtype, cols, raw, 0);
            for (int r = 0; r < cols; r++) out_b[r] = raw[gg_conv_unperm_row(r, gm.head_dim, gm.rot_dim)];
            rc = writer_add_blob(&w, name, WT_F32, 1, shape, out_b, (size_t)cols * 4, err, err_cap);
            free(raw); free(out_b);
            continue;
        }

        uint64_t start_off = 0;
        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { rc = -1; break; }
        if (is_ternary_src && ndim == 2) {
            do_rp = 0;
            if (gg_stream_transcode_tq2(&w, gt->data, gt->gtype, rows, cols, qt,
                                        unperm ? gm.head_dim : 0, unperm ? gm.rot_dim : 0,
                                        err, err_cap) != 0) {
                rc = -1; break;
            }
        } else if (gg_stream_quantize_rows(&w, gt->data, gt->gtype, rows, cols, qt, do_rp, norm_shift,
                                    unperm ? gm.head_dim : 0, unperm ? gm.rot_dim : 0,
                                    max_threads, err, err_cap) != 0) {
            rc = -1; break;
        }
        uint32_t stored_qt = (uint32_t)(do_rp ? weight_to_rp(qt) : qt);
        if (writer_add_dir(&w, name, stored_qt, ndim, shape, start_off, w.end - start_off) != 0) {
            set_err(err, err_cap, "Out of memory recording tensor '%s'.", name);
            rc = -1; break;
        }
        done_src += gt->nbytes;
        if (opt->progress_cb) {
            char msg[224];
            snprintf(msg, sizeof msg, "Quantizing %s", name);
            if (conv_report_progress(opt, t0, &last_prog, done_src, total_src, w.end, msg, 0, err, err_cap) != 0) {
                rc = -1; break;
            }
        }
    }

    if (rc == 0 && !has_embed) {
        set_err(err, err_cap, "GGUF file is missing token_embd.weight.");
        rc = -1;
    }
    (void)has_lm_head; /* tied embeddings are allowed when output.weight is absent */

    if (rc == 0 && mc.default_system && mc.default_system[0]) {
        size_t slen = strlen(mc.default_system);
        int64_t *sb = (int64_t *)malloc(slen * sizeof(int64_t));
        if (!sb) { set_err(err, err_cap, "Out of memory writing chat.default_system."); rc = -1; }
        else {
            for (size_t k = 0; k < slen; k++) sb[k] = (int64_t)(uint8_t)mc.default_system[k];
            uint64_t sh[4] = { (uint64_t)slen, 0, 0, 0 };
            if (writer_add_blob(&w, "chat.default_system", WT_I64, 1, sh, sb, slen * 8, err, err_cap) != 0) rc = -1;
            free(sb);
        }
    }
    if (rc == 0 && mc.rope_inv_freq_g && mc.rope_inv_g_len > 0) {
        uint64_t sh[4] = { (uint64_t)mc.rope_inv_g_len, 0, 0, 0 };
        if (writer_add_blob(&w, "rope.inv_freq_g", WT_F32, 1, sh,
                            mc.rope_inv_freq_g, (size_t)mc.rope_inv_g_len * 4, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.is_mla) {
        uint64_t sh[4] = { 16, 0, 0, 0 };
        if (writer_add_blob(&w, "mla.params", WT_F32, 1, sh, mc.mla_params, sizeof mc.mla_params, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.is_muse) {
        uint64_t sh4[4] = { 4, 0, 0, 0 };
        uint64_t shl[4] = { (uint64_t)mc.cfg[C_LAYERS], 0, 0, 0 };
        if (writer_add_blob(&w, "muse.params", WT_F32, 1, sh4, mc.muse_params, sizeof mc.muse_params, err, err_cap) != 0 ||
            writer_add_blob(&w, "muse.layer_rope", WT_F32, 1, shl, mc.muse_layer_rope, (size_t)mc.cfg[C_LAYERS] * sizeof(float), err, err_cap) != 0) {
            rc = -1;
        }
        int nl = mc.cfg[C_LAYERS], hd = mc.cfg[C_HEAD_DIM];
        float *qn = (float *)malloc((size_t)hd * sizeof(float));
        float *kn = (float *)calloc((size_t)hd, sizeof(float));
        if (!qn || !kn) { set_err(err, err_cap, "Out of memory synthesizing Muse Q/K norms."); rc = -1; }
        else {
            float qval = mc.muse_params[3] - 1.0f;
            for (int d = 0; d < hd; d++) qn[d] = qval;
            uint64_t shd[4] = { (uint64_t)hd, 0, 0, 0 };
            for (int l = 0; l < nl && rc == 0; l++) {
                char qname[96], kname[96];
                snprintf(qname, sizeof qname, "layers.%d.self_attn.q_norm.weight", l);
                snprintf(kname, sizeof kname, "layers.%d.self_attn.k_norm.weight", l);
                int has_q = 0, has_k = 0;
                for (uint32_t di = 0; di < w.n_dir; di++) {
                    if (!strcmp(w.dir[di].name, qname)) has_q = 1;
                    else if (!strcmp(w.dir[di].name, kname)) has_k = 1;
                }
                if (!has_q && writer_add_blob(&w, qname, WT_F32, 1, shd, qn, (size_t)hd * sizeof(float), err, err_cap) != 0) rc = -1;
                if (rc == 0 && !has_k && writer_add_blob(&w, kname, WT_F32, 1, shd, kn, (size_t)hd * sizeof(float), err, err_cap) != 0) rc = -1;
            }
        }
        free(qn); free(kn);
    }
    if (rc == 0 && mc.rope_inv_freq && mc.rope_inv_len > 0) {
        uint64_t sh[4] = { (uint64_t)mc.rope_inv_len, 0, 0, 0 };
        if (writer_add_blob(&w, "rope.inv_freq", WT_F32, 1, sh,
                            mc.rope_inv_freq, (size_t)mc.rope_inv_len * 4, err, err_cap) != 0) rc = -1;
    }
    if (rc == 0 && mc.had_block > 0) {
        int nl = mc.cfg[C_LAYERS];
        int any_had = 0;
        for (int l = 0; l < nl && l < 256; l++) if (mc.had_masks[l]) { any_had = 1; break; }
        if (any_had) {
            int64_t *hm = (int64_t *)calloc((size_t)nl * 3u, sizeof(int64_t));
            if (!hm) { set_err(err, err_cap, "Out of memory writing hadamard.map."); rc = -1; }
            else {
                for (int l = 0; l < nl && l < 256; l++) {
                    hm[l * 3 + 0] = (int64_t)mc.had_masks[l];
                    hm[l * 3 + 1] = (int64_t)mc.had_block;
                    hm[l * 3 + 2] = (int64_t)HAD_DEFAULT_SEED;
                }
                uint64_t sh[4] = { (uint64_t)nl, 3u, 0, 0 };
                if (writer_add_blob(&w, "hadamard.map", WT_I64, 2, sh, hm, (size_t)nl * 3u * 8u, err, err_cap) != 0) rc = -1;
                free(hm);
            }
        }
    }

    if (rc == 0) {
        uint64_t final_bytes = w.end;
        rc = writer_finish(&w, opt->out_path, &mc, &tok_blob, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            double dt = now_sec() - t0;
            fprintf(stderr, "\rconvert(gguf): done %s (%.2f GB in %.1fs)\n",
                    opt->out_path, (double)final_bytes / 1e9, dt);
        }
    }
    goto cleanup;

kv_err:
    set_err(err, err_cap, "Malformed GGUF metadata value.");
    rc = -1;

cleanup:
    if (rc != 0 && writer_open_ok) writer_abort(&w);
    free(tensors);
    free(gm.chat_tmpl);
    free(tok_blob.data);
    model_cfg_free(&mc);
    for (int s = 0; s < n_shards; s++) unmap_file(&mfs[s]);
    return rc;
}

/* ============================================================================
 * P2.2 & P2.3: Native C23 .vklm -> .vklm Requantizer (--requant) &
 *              Zipf Frequency-Guided MoE Cold-Tail Compressor (--slim-moe)
 * ============================================================================ */

static void conv_dequant_vklm_row(int qtype, const uint8_t *base, int64_t row_idx,
                                  int cols, uint8_t *unrp_tmp, float *out) {
    int bt = weight_rp_base(qtype);
    size_t rb = weight_row_bytes(bt, cols);
    const uint8_t *row = NULL;
    if (weight_is_rp(qtype)) {
        int64_t tile = row_idx / 4;
        int sub = (int)(row_idx & 3);
        weight_unrepack_row(qtype, base + (size_t)tile * 4u * rb, sub, cols, unrp_tmp);
        row = unrp_tmp;
    } else {
        row = base + (size_t)row_idx * rb;
    }
    int nb = cols / QBLOCK;
    switch (bt) {
    case WT_F32:
        memcpy(out, row, (size_t)cols * 4u);
        return;
    case WT_F16: {
        const uint16_t *h = (const uint16_t *)row;
        for (int i = 0; i < cols; i++) out[i] = conv_f16_to_f32(h[i]);
        return;
    }
    case WT_Q8: {
        const uint16_t *sc = (const uint16_t *)row;
        const int8_t *q = (const int8_t *)(row + (size_t)nb * 2u);
        for (int b = 0; b < nb; b++) {
            float d = conv_f16_to_f32(sc[b]);
            for (int j = 0; j < QBLOCK; j++) out[b * QBLOCK + j] = d * (float)q[b * QBLOCK + j];
        }
        return;
    }
    case WT_Q4: {
        const uint16_t *sc = (const uint16_t *)row;
        const uint8_t *pk = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            float d = conv_f16_to_f32(sc[b]);
            const uint8_t *pb = pk + (size_t)b * 16u;
            for (int j = 0; j < 16; j++) {
                out[b * QBLOCK + j]      = d * (float)((int)(pb[j] & 15u) - 8);
                out[b * QBLOCK + 16 + j] = d * (float)((int)(pb[j] >> 4) - 8);
            }
        }
        return;
    }
    case WT_KF4: {
        const uint16_t *sc = (const uint16_t *)row;
        const uint8_t *pk = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            float d = conv_f16_to_f32(sc[b]);
            const uint8_t *pb = pk + (size_t)b * 16u;
            for (int j = 0; j < 16; j++) {
                out[b * QBLOCK + j]      = d * CONV_KF4_VALUES[pb[j] & 15u];
                out[b * QBLOCK + 16 + j] = d * CONV_KF4_VALUES[pb[j] >> 4];
            }
        }
        return;
    }
    case WT_IQ4NL: {
        const uint16_t *sc = (const uint16_t *)row;
        const uint8_t *pk = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            float d = conv_f16_to_f32(sc[b]);
            const uint8_t *pb = pk + (size_t)b * 16u;
            for (int j = 0; j < 16; j++) {
                out[b * QBLOCK + j]      = d * (float)CONV_IQ4NL_CB[pb[j] & 15u];
                out[b * QBLOCK + 16 + j] = d * (float)CONV_IQ4NL_CB[pb[j] >> 4];
            }
        }
        return;
    }
    case WT_TQ2:
        conv_dequant_tq2_row(row, cols, out);
        return;
    case WT_MXFP4:
        mxfp4_dequant_row_f32(row, cols, out);
        return;
    case WT_Q3:
    case WT_Q2A: {
        int bits = (bt == WT_Q3) ? 3 : 2;
        uint16_t dsc16, dmn16;
        memcpy(&dsc16, row + 0, 2u);
        memcpy(&dmn16, row + 2, 2u);
        float dsc = conv_f16_to_f32(dsc16), dmn = conv_f16_to_f32(dmn16);
        const uint8_t *sc8 = row + 4u;
        const uint8_t *mn8 = row + 4u + (size_t)nb;
        const uint8_t *qdata = row + 4u + (size_t)nb * 2u;
        size_t gbytes = (bits == 3) ? 96u : 64u;
        for (int g = 0; g < nb / 8; g++) {
            const uint8_t *gp = qdata + (size_t)g * gbytes;
            const uint8_t *g0 = gp, *g1 = gp + 32u;
            const uint8_t *gh = (bits == 3) ? (gp + 64u) : NULL;
            for (int k = 0; k < 8; k++) {
                int b = g * 8 + k;
                float dq = dsc * (float)sc8[b];
                float mq = dmn * (float)mn8[b];
                for (int s = 0; s < 4; s++) {
                    int pos = 4 * k + s;
                    uint8_t v0 = g0[pos], v1 = g1[pos], vh = gh ? gh[pos] : 0u;
                    for (int i = 0; i < 4; i++) {
                        int q0 = (int)((v0 >> (2 * i)) & 3u) | (gh ? (int)(((vh >> (2 * i)) & 1u) << 2) : 0);
                        int q1 = (int)((v1 >> (2 * i)) & 3u) | (gh ? (int)(((vh >> (2 * i + 1)) & 1u) << 2) : 0);
                        out[b * QBLOCK + 4 * i + s]      = dq * (float)q0 - mq;
                        out[b * QBLOCK + 16 + 4 * i + s] = dq * (float)q1 - mq;
                    }
                }
            }
        }
        return;
    }
    default:
        memset(out, 0, (size_t)cols * 4u);
        return;
    }
}

typedef struct {
    const uint8_t *src_base;
    int src_qtype;
    int dst_qtype;
    int cols;
    int do_repack;
    int had_block;
    uint32_t had_rseed;
    const float *imp;
    size_t dst_rb;
    size_t src_rb;
    uint8_t *dst;
    float *thread_f32;
    uint8_t *thread_unrp;
    uint8_t *thread_tmp4;
    int max_threads;
    int64_t row_off;
    int64_t n_rows;
    int rows_per_task;
} VklmRequantCtx;

static void vklm_requant_worker(void *vctx, int task, int thread) {
    const VklmRequantCtx *c = (const VklmRequantCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *unrp = c->thread_unrp + (size_t)tid * c->src_rb;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;
    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                conv_dequant_vklm_row(c->src_qtype, c->src_base, c->row_off + r + i, c->cols, unrp, fbuf);
                if (c->had_block) had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
                quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, c->imp, tmp4 + (size_t)i * c->dst_rb);
            }
            weight_repack_tile(c->dst_qtype, tmp4, c->cols, c->dst + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            conv_dequant_vklm_row(c->src_qtype, c->src_base, c->row_off + r, c->cols, unrp, fbuf);
            if (c->had_block) had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
            quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, c->imp, c->dst + (size_t)r * c->dst_rb);
        }
    }
}

static int stream_requant_vklm_rows(VklmWriter *w, const uint8_t *src_base, int src_qtype,
                                    int64_t row_start, int64_t total_rows, int cols,
                                    int dst_qtype, int do_repack, int had_block, uint32_t had_rseed,
                                    const float *imp, int max_threads, char *err, size_t err_cap) {
    size_t dst_rb = weight_row_bytes(dst_qtype, cols);
    size_t src_rb = weight_row_bytes(weight_rp_base(src_qtype), cols);
    if (!dst_rb || !src_rb) {
        set_err(err, err_cap, "Invalid row width %d for requantization.", cols);
        return -1;
    }
    int64_t chunk_rows = (int64_t)(CONV_CHUNK_BYTES / dst_rb);
    if (chunk_rows > 1024) chunk_rows = 1024;
    chunk_rows = (chunk_rows / 4) * 4;
    if (chunk_rows < 4) chunk_rows = 4;
    if (chunk_rows > total_rows) chunk_rows = total_rows;

    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
    float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
    uint8_t *thread_unrp = (uint8_t *)malloc((size_t)max_threads * src_rb);
    uint8_t *thread_tmp4 = do_repack ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
    if (!dst_buf || !thread_f32 || !thread_unrp || (do_repack && !thread_tmp4)) {
        free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
        set_err(err, err_cap, "Out of memory allocating requantization buffers.");
        return -1;
    }
    int rpt = do_repack ? 4 : 16;
    for (int64_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
        int64_t nr = total_rows - r0;
        if (nr > chunk_rows) nr = chunk_rows;
        VklmRequantCtx ctx = {
            src_base, src_qtype, dst_qtype, cols, do_repack, had_block, had_rseed, imp,
            dst_rb, src_rb, dst_buf, thread_f32, thread_unrp, thread_tmp4, max_threads,
            row_start + r0, nr, rpt
        };
        int ntasks = (int)((nr + rpt - 1) / rpt);
        if (max_threads > 1 && ntasks > 1) pool_run(vklm_requant_worker, &ctx, ntasks);
        else for (int t = 0; t < ntasks; t++) vklm_requant_worker(&ctx, t, 0);
        if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) {
            free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
            return -1;
        }
    }
    free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
    return 0;
}

/* Wave C3.3: parallel 128-row WT_EXL3 trellis strip requantizer for --slim-moe cold experts */
#define SLIM_EXL3_3B_SENTINEL (-303)
typedef struct {
    const uint8_t *src_base;
    int src_qtype, cols, k2, max_threads;
    size_t src_rb, strip_bytes;
    int64_t row_start;
    uint8_t *dst_buf;
    float *thread_f32;
    uint8_t *thread_unrp;
} VklmExl3StripCtx;

static void vklm_exl3_strip_worker(void *vctx, int task, int thread) {
    VklmExl3StripCtx *c = (VklmExl3StripCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * 128u * (size_t)c->cols;
    uint8_t *unrp = c->thread_unrp + (size_t)tid * c->src_rb;
    int64_t r0 = c->row_start + (int64_t)task * 128;
    for (int r = 0; r < 128; r++) {
        conv_dequant_vklm_row(c->src_qtype, c->src_base, r0 + r, c->cols, unrp, fbuf + (size_t)r * (size_t)c->cols);
    }
    exl3_encode_strip_f32(fbuf, c->cols, c->k2, NULL, c->dst_buf + (size_t)task * c->strip_bytes);
}

static int stream_requant_exl3_strips(VklmWriter *w, const uint8_t *src_base, int src_qtype,
                                      int64_t row_start, int64_t total_rows, int cols,
                                      int k2, int max_threads, char *err, size_t err_cap) {
    if ((total_rows % 128) != 0 || (cols % 256) != 0 || k2 < 2 || k2 > 6) {
        set_err(err, err_cap, "WT_EXL3 requires rows%%128==0 and cols%%256==0 (got %lldx%d).",
                (long long)total_rows, cols);
        return -1;
    }
    int n_strips = (int)(total_rows / 128);
    size_t strip_bytes = 128u * exl3_row_bytes(cols, k2);
    size_t src_rb = weight_row_bytes(weight_rp_base(src_qtype), cols);
    uint8_t *dst_buf = (uint8_t *)malloc((size_t)n_strips * strip_bytes);
    float *thread_f32 = (float *)malloc((size_t)max_threads * 128u * (size_t)cols * sizeof(float));
    uint8_t *thread_unrp = (uint8_t *)malloc((size_t)max_threads * src_rb);
    if (!dst_buf || !thread_f32 || !thread_unrp) {
        free(dst_buf); free(thread_f32); free(thread_unrp);
        set_err(err, err_cap, "Out of memory allocating EXL3 strip buffers.");
        return -1;
    }
    VklmExl3StripCtx ctx = {
        src_base, src_qtype, cols, k2, max_threads, src_rb, strip_bytes,
        row_start, dst_buf, thread_f32, thread_unrp
    };
    if (max_threads > 1 && n_strips > 1) pool_run(vklm_exl3_strip_worker, &ctx, n_strips);
    else for (int s = 0; s < n_strips; s++) vklm_exl3_strip_worker(&ctx, s, 0);
    int rc = writer_write_chunk(w, dst_buf, (size_t)n_strips * strip_bytes, err, err_cap);
    free(dst_buf); free(thread_f32); free(thread_unrp);
    return rc;
}

static int parse_layer_tail(const char *name, int max_layers, const char **out_tail) {
    if (!starts_with(name, "layers.")) return -1;
    char *ep = NULL;
    long v = strtol(name + 7, &ep, 10);
    if (!ep || *ep != '.' || v < 0 || v >= max_layers) return -1;
    if (out_tail) *out_tail = ep + 1;
    return (int)v;
}

static const VkllmTensor *vklm_dir_find(const VkllmTensor *dir, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(dir[i].name, name)) return &dir[i];
    return NULL;
}

/* Optional QIMAT01 reader (written by vkllm --imatrix-out). */
typedef struct {
    int nl, ne, d, mi;
    int64_t *cnt;
    float *gu, *dn;
} QimatData;

static void qimat_free(QimatData *q) {
    if (!q) return;
    free(q->cnt); free(q->gu); free(q->dn);
    memset(q, 0, sizeof *q);
}

static int qimat_load(const char *path, int expect_nl, int expect_ne, int expect_d, int expect_mi, QimatData *out) {
    memset(out, 0, sizeof *out);
    if (!path || !*path) return -1;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    char magic[8]; int hdr[4];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "QIMAT01\0", 8) != 0 ||
        fread(hdr, 4, 4, f) != 4 || hdr[0] != expect_nl || hdr[1] != expect_ne ||
        hdr[2] != expect_d || hdr[3] != expect_mi) {
        fclose(f); return -1;
    }
    size_t ne_tot = (size_t)hdr[0] * (size_t)hdr[1];
    out->cnt = (int64_t *)calloc(ne_tot, sizeof(int64_t));
    out->gu  = (float *)calloc(ne_tot * (size_t)hdr[2], sizeof(float));
    out->dn  = (float *)calloc(ne_tot * (size_t)hdr[3], sizeof(float));
    if (!out->cnt || !out->gu || !out->dn) { qimat_free(out); fclose(f); return -1; }
    for (size_t i = 0; i < ne_tot; i++) {
        if (fread(&out->cnt[i], 8, 1, f) != 1 ||
            fread(out->gu + i * (size_t)hdr[2], 4, (size_t)hdr[2], f) != (size_t)hdr[2] ||
            fread(out->dn + i * (size_t)hdr[3], 4, (size_t)hdr[3], f) != (size_t)hdr[3]) {
            qimat_free(out); fclose(f); return -1;
        }
    }
    fclose(f);
    out->nl = hdr[0]; out->ne = hdr[1]; out->d = hdr[2]; out->mi = hdr[3];
    return 0;
}

/* Compute normalized channel importance [0.01 .. 50.0], optionally block-averaged after Hadamard. */
static void normalize_imp(const float *raw, int cols, int had_block, float *dst) {
    double sum = 0.0;
    for (int i = 0; i < cols; i++) sum += (raw[i] > 0.0f && isfinite(raw[i])) ? (double)raw[i] : 0.0;
    double mean = (cols > 0 && sum > 0.0) ? (sum / (double)cols) : 1.0;
    for (int i = 0; i < cols; i++) {
        double v = (sum > 0.0 && raw[i] > 0.0f && isfinite(raw[i])) ? ((double)raw[i] / mean) : 1.0;
        if (v < 0.01) v = 0.01; else if (v > 50.0) v = 50.0;
        dst[i] = (float)v;
    }
    if (had_block > 0 && (cols % had_block) == 0) {
        /* Parseval: orthogonal block Hadamard spreads energy equally within each B-block. */
        for (int c = 0; c < cols; c += had_block) {
            double bs = 0.0;
            for (int j = 0; j < had_block; j++) bs += (double)dst[c + j];
            float bm = (float)(bs / (double)had_block);
            for (int j = 0; j < had_block; j++) dst[c + j] = bm;
        }
    }
}

/* Optional ec_moe_*.bin reader (matching src/gpu_vk.c ECACHE_MAGIC = 0x31434556u). */
typedef struct {
    uint32_t magic, version;
    uint64_t fingerprint;
    uint32_t n_layers, n_experts, count, reserved;
} SlimEcHdr;
typedef struct { uint16_t layer, expert; uint32_t heat; } SlimEcEntry;

static int slim_read_ecache_file(const char *path, int nl, int ne, double *scores) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    SlimEcHdr h;
    if (fread(&h, 1, sizeof h, f) != sizeof h ||
        h.magic != 0x31434556u || h.version != 1u ||
        h.n_layers != (uint32_t)nl || h.n_experts != (uint32_t)ne ||
        h.count == 0u || h.count > 131072u) {
        fclose(f); return -1;
    }
    SlimEcEntry *arr = (SlimEcEntry *)malloc((size_t)h.count * sizeof(SlimEcEntry));
    if (!arr) { fclose(f); return -1; }
    if (fread(arr, sizeof(SlimEcEntry), h.count, f) != h.count) {
        free(arr); fclose(f); return -1;
    }
    fclose(f);
    int loaded = 0;
    for (uint32_t i = 0; i < h.count; i++) {
        if (arr[i].layer < (uint32_t)nl && arr[i].expert < (uint32_t)ne && arr[i].heat > 0u) {
            scores[(size_t)arr[i].layer * (size_t)ne + (size_t)arr[i].expert] += (double)arr[i].heat;
            loaded++;
        }
    }
    free(arr);
    return loaded > 0 ? 0 : -1;
}

static int slim_autodiscover_ecache(int nl, int ne, double *scores, char *found_out, size_t found_cap) {
    if (found_out && found_cap) found_out[0] = 0;
    char dir[960] = "";
#ifdef _WIN32
    const char *la = getenv("LOCALAPPDATA");
    if (!la || !*la) return -1;
    snprintf(dir, sizeof dir, "%s\\vkllm", la);
    char pat[1024];
    snprintf(pat, sizeof pat, "%s\\ec_moe_*.bin", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    char best[1024] = "";
    FILETIME best_ft = {0, 0};
    do {
        char cand[1024];
        snprintf(cand, sizeof cand, "%s\\%s", dir, fd.cFileName);
        FILE *f = fopen_utf8(cand, "rb");
        if (!f) continue;
        SlimEcHdr hdr;
        int ok = (fread(&hdr, 1, sizeof hdr, f) == sizeof hdr &&
                  hdr.magic == 0x31434556u && hdr.version == 1u &&
                  hdr.n_layers == (uint32_t)nl && hdr.n_experts == (uint32_t)ne && hdr.count > 0u);
        fclose(f);
        if (ok && (!best[0] || CompareFileTime(&fd.ftLastWriteTime, &best_ft) > 0)) {
            best_ft = fd.ftLastWriteTime;
            snprintf(best, sizeof best, "%s", cand);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    if (!best[0]) return -1;
    if (slim_read_ecache_file(best, nl, ne, scores) == 0) {
        if (found_out && found_cap) snprintf(found_out, found_cap, "%s", best);
        return 0;
    }
    return -1;
#else
    const char *xdg = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    if (xdg && *xdg) snprintf(dir, sizeof dir, "%s/vkllm", xdg);
    else if (home && *home) snprintf(dir, sizeof dir, "%s/.cache/vkllm", home);
    else return -1;
    (void)nl; (void)ne; (void)scores;
    return -1;
#endif
}

static double mixed_sample_vklm_energy(const uint8_t *base, int qtype, int64_t rows, int cols) {
    if (!base || rows <= 0 || cols <= 0) return 1.0;
    int bt = weight_rp_base(qtype);
    size_t rb = weight_row_bytes(bt, cols);
    uint8_t *unrp = weight_is_rp(qtype) ? (uint8_t *)malloc(rb) : NULL;
    float *buf = (float *)malloc((size_t)cols * sizeof(float));
    if (!buf || (weight_is_rp(qtype) && !unrp)) { free(unrp); free(buf); return 1.0; }
    int samples = rows < 16 ? (int)rows : 16;
    double sum2 = 0.0, max2 = 0.0;
    for (int s = 0; s < samples; s++) {
        int64_t r = (samples > 1) ? (s * (rows - 1)) / (samples - 1) : 0;
        conv_dequant_vklm_row(qtype, base, r, cols, unrp, buf);
        for (int c = 0; c < cols; c++) {
            double v2 = (double)buf[c] * (double)buf[c];
            sum2 += v2;
            if (v2 > max2) max2 = v2;
        }
    }
    free(unrp);
    free(buf);
    double rms2 = sum2 / ((double)samples * (double)cols + 1e-12);
    double ratio = max2 / (rms2 + 1e-12);
    if (ratio < 1.0) ratio = 1.0; else if (ratio > 64.0) ratio = 64.0;
    return rms2 * sqrt(ratio);
}

int vkllm_requant_vklm(const RequantOptions *opt, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!opt || !opt->src_path || !opt->out_path) {
        set_err(err, err_cap, "Invalid requant options.");
        return -1;
    }
    double t0 = now_sec();
    MappedFile mf;
    if (map_file(opt->src_path, &mf) != 0 || mf.size < sizeof(VkllmHeader)) {
        set_err(err, err_cap, "Cannot open input .vklm file '%s'.", opt->src_path);
        return -1;
    }
    const VkllmHeader *hdr = (const VkllmHeader *)mf.base;
    if ((memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) ||
        hdr->version < 1 || hdr->version > VKLLM_VERSION || hdr->n_tensors == 0 ||
        hdr->dir_offset + (uint64_t)hdr->n_tensors * sizeof(VkllmTensor) > mf.size ||
        hdr->tok_offset + hdr->tok_size > mf.size) {
        unmap_file(&mf);
        set_err(err, err_cap, "Unsupported or malformed .vklm header in '%s'.", opt->src_path);
        return -1;
    }
    const VkllmTensor *dir = (const VkllmTensor *)(mf.base + hdr->dir_offset);
    if (vklm_dir_find(dir, hdr->n_tensors, "hadamard.map") != NULL) {
        unmap_file(&mf);
        set_err(err, err_cap, "Input .vklm already contains hadamard.map (refusing double rotation).");
        return -1;
    }
    int nl = hdr->cfg[C_LAYERS];
    int use_mixed = (opt->vram_target_bytes > 0 || opt->size_target_bytes > 0);
    int want_had = opt->hadamard || (use_mixed && !opt->no_hadamard);
    int hb = want_had ? (had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK) : 0;
    int max_threads = opt->threads > 0 ? opt->threads : pool_size();
    if (max_threads < 1) {
        max_threads = cpu_count();
        if (max_threads > 64) max_threads = 64;
        if (max_threads < 1) max_threads = 1;
        if (pool_size() <= 0) pool_init(max_threads);
    }

    /* Optional QDIMAT01 dense imatrix & QIMAT01 MoE imatrix */
    QdimatData qdim;
    int has_qdim = (opt->dense_imatrix && opt->dense_imatrix[0] && qdimat_load(opt->dense_imatrix, &qdim) == 0);
    QimatData qim;
    int has_qim = (opt->imatrix && opt->imatrix[0] && hdr->cfg[C_EXPERTS] > 0 &&
                   qimat_load(opt->imatrix, nl, hdr->cfg[C_EXPERTS], hdr->cfg[C_HIDDEN], hdr->cfg[C_MOE_INTER], &qim) == 0);

    /* Wave ML4: Sensitivity-guided mixed-bit knapsack plan */
    int *mixed_qt = NULL;
    MixedQuantSummary mixed_sum;
    memset(&mixed_sum, 0, sizeof mixed_sum);
    if (use_mixed) {
        uint64_t budget = mixed_weight_budget_bytes(opt->vram_target_bytes, opt->size_target_bytes);
        mixed_qt = (int *)calloc(hdr->n_tensors, sizeof(int));
        MixedQuantItem *mitems = (MixedQuantItem *)calloc(hdr->n_tensors, sizeof(MixedQuantItem));
        int n_mitems = 0;
        uint64_t fixed_bytes = (uint64_t)sizeof(VkllmHeader) +
                               (uint64_t)(hdr->n_tensors + 4u) * (uint64_t)sizeof(VkllmTensor) +
                               hdr->tok_size + (uint64_t)nl * 24ULL + 8192ULL;
        if (!mixed_qt || !mitems) {
            free(mixed_qt); free(mitems);
            if (has_qdim) qdimat_free(&qdim);
            if (has_qim) qimat_free(&qim);
            unmap_file(&mf);
            set_err(err, err_cap, "Out of memory initializing mixed-bit quantizer.");
            return -1;
        }
        for (uint32_t i = 0; i < hdr->n_tensors; i++) {
            const VkllmTensor *t = &dir[i];
            int src_bt = weight_rp_base((int)t->type);
            int cols = t->ndim > 0 ? (int)t->shape[t->ndim - 1] : 0;
            int eligible = (t->ndim >= 2 && src_bt != WT_I64 && src_bt != WT_F16 &&
                            (cols % QBLOCK) == 0 && !is_f32_key(t->name) &&
                            !is_scalar_attn_gate(t->name, (int)t->ndim, t->shape) &&
                            !starts_with(t->name, "visual.") && strstr(t->name, ".ple.") == NULL &&
                            strstr(t->name, "hyper_connection") == NULL && !starts_with(t->name, "mtp."));
            if (!eligible) {
                fixed_bytes += (t->nbytes + 63ULL) & ~63ULL;
                continue;
            }
            int64_t rows = 1;
            for (uint32_t d = 0; d + 1 < t->ndim; d++) rows *= (int64_t)t->shape[d];
            double raw_act = 0.0;
            if (has_qdim) {
                const QdimatRec *qr = qdimat_find(&qdim, t->name, cols);
                if (qr) raw_act = qr->mean_x2;
            }
            if (has_qim && raw_act <= 0.0 && strstr(t->name, ".mlp.experts.") != NULL) {
                const char *etail = NULL;
                int elid = parse_layer_tail(t->name, qim.nl, &etail);
                if (elid >= 0 && etail) {
                    int is_gu = !strcmp(etail, "mlp.experts.gate_up_proj") && cols == qim.d;
                    int is_dn = !strcmp(etail, "mlp.experts.down_proj") && cols == qim.mi;
                    if (is_gu || is_dn) {
                        double wsum = 0.0, esum = 0.0;
                        for (int e = 0; e < qim.ne; e++) {
                            size_t ei = (size_t)elid * (size_t)qim.ne + (size_t)e;
                            double wgt = qim.cnt[ei] > 0 ? (double)qim.cnt[ei] : 1.0;
                            const float *vp = is_gu ? (qim.gu + ei * (size_t)qim.d) : (qim.dn + ei * (size_t)qim.mi);
                            double s = 0.0;
                            for (int c = 0; c < cols; c++) s += (double)vp[c];
                            esum += wgt * (s / (double)cols);
                            wsum += wgt;
                        }
                        if (wsum > 0.0) raw_act = esum / wsum;
                    }
                }
            }
            double w_e = mixed_sample_vklm_energy(mf.base + t->offset, (int)t->type, rows, cols);
            mixed_init_item(&mitems[n_mitems], (int)i, t->name, rows, cols, src_bt, nl,
                            opt->keep_head, raw_act, w_e);
            n_mitems++;
        }
        solve_mixed_bit_plan(mitems, n_mitems, fixed_bytes, budget, &mixed_sum);
        for (int k = 0; k < n_mitems; k++)
            mixed_qt[mitems[k].index] = mitems[k].tiers[mitems[k].step];
        free(mitems);
        if (!opt->quiet) {
            fprintf(stderr, "mixed-quant: %s %.1f MB -> weight budget %.1f MB -> planned %.1f MB "
                    "(Q8: %d, KF4: %d, Q4: %d, Q3: %d, Q2: %d)\n",
                    opt->size_target_bytes ? "size-target" : "vram-target",
                    (double)(opt->size_target_bytes ? opt->size_target_bytes : opt->vram_target_bytes) / 1e6,
                    (double)mixed_sum.budget_bytes / 1e6, (double)mixed_sum.planned_bytes / 1e6,
                    mixed_sum.cnt_q8, mixed_sum.cnt_kf4, mixed_sum.cnt_q4, mixed_sum.cnt_q3, mixed_sum.cnt_q2);
        }
    }

    /* Pre-scan layers to compute safe per-layer had_mask (only rotate shared-input roles when all siblings qualify). */
    uint32_t had_masks[256];
    memset(had_masks, 0, sizeof had_masks);
    if (hb > 0) {
        int d_q = opt->dense_type, e_q = opt->expert_type > 0 ? opt->expert_type : -1;
        int want_dense_had = !use_mixed && (d_q == WT_Q2A || d_q == WT_Q3 || d_q == WT_TQ2 || d_q == WT_Q4 || d_q == WT_KF4);
        int want_ex_had = !use_mixed && (e_q == WT_Q2A || e_q == WT_Q3 || e_q == WT_TQ2);
        for (int l = 0; l < nl && l < 256; l++) {
            char nm[160];
            snprintf(nm, sizeof nm, "layers.%d.self_attn.q_proj.weight", l); const VkllmTensor *tq = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.k_proj.weight", l); const VkllmTensor *tk = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.v_proj.weight", l); const VkllmTensor *tv = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.o_proj.weight", l); const VkllmTensor *to = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.gate_proj.weight", l); const VkllmTensor *tag = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.indexer.index_qk_proj.weight", l); const VkllmTensor *tix = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.self_attn.q_a_proj.weight", l); const VkllmTensor *tmla = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.linear_attn.out_proj.weight", l); const VkllmTensor *tlo = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.mlp.gate_proj.weight", l); const VkllmTensor *tmg = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.mlp.up_proj.weight", l); const VkllmTensor *tmu = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.mlp.down_proj.weight", l); const VkllmTensor *tmd = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.mlp.experts.gate_up_proj", l); const VkllmTensor *tegu = vklm_dir_find(dir, hdr->n_tensors, nm);
            snprintf(nm, sizeof nm, "layers.%d.mlp.experts.down_proj", l); const VkllmTensor *tedn = vklm_dir_find(dir, hdr->n_tensors, nm);

            int m_ai = want_dense_had, m_ao = want_dense_had, m_mi = want_dense_had, m_md = want_dense_had;
            int m_eg = want_ex_had, m_ed = want_ex_had;
            if (use_mixed && mixed_qt) {
                #define MIX_IS_LOW(tp) ((tp) && (mixed_qt[(tp) - dir] == WT_Q3 || mixed_qt[(tp) - dir] == WT_Q2A))
                m_ai = MIX_IS_LOW(tq) || MIX_IS_LOW(tk) || MIX_IS_LOW(tv) || MIX_IS_LOW(tag);
                m_ao = MIX_IS_LOW(to) || MIX_IS_LOW(tlo);
                m_mi = MIX_IS_LOW(tmg) || MIX_IS_LOW(tmu);
                m_md = MIX_IS_LOW(tmd);
                m_eg = MIX_IS_LOW(tegu);
                m_ed = MIX_IS_LOW(tedn);
                #undef MIX_IS_LOW
            }

            if (m_ai && tq && tk && tv &&
                (!tag || (!is_scalar_attn_gate(tag->name, (int)tag->ndim, tag->shape) && tag->ndim == 2 && tag->shape[1] == tq->shape[1])) &&
                !tix && !tmla &&
                tq->ndim == 2 && (tq->shape[1] % (uint64_t)hb) == 0 &&
                tk->ndim == 2 && tk->shape[1] == tq->shape[1] &&
                tv->ndim == 2 && tv->shape[1] == tq->shape[1]) {
                had_masks[l] |= HAD_BIT_ATTN_IN;
            }
            if (m_ao && to && to->ndim == 2 && (to->shape[1] % (uint64_t)hb) == 0)
                had_masks[l] |= HAD_BIT_ATTN_OUT;
            if (m_ao && tlo && tlo->ndim == 2 && (tlo->shape[1] % (uint64_t)hb) == 0)
                had_masks[l] |= HAD_BIT_ATTN_OUT;
            if (m_mi && tmg && tmu && tmg->ndim == 2 && tmu->ndim == 2 &&
                (tmg->shape[1] % (uint64_t)hb) == 0 && tmu->shape[1] == tmg->shape[1])
                had_masks[l] |= HAD_BIT_MLP_IN;
            if (m_md && tmd && tmd->ndim == 2 && (tmd->shape[1] % (uint64_t)hb) == 0)
                had_masks[l] |= HAD_BIT_MLP_DOWN;
            if (m_eg && tegu && tegu->ndim >= 2 && (tegu->shape[tegu->ndim - 1] % (uint64_t)hb) == 0)
                had_masks[l] |= HAD_BIT_EX_HOT_GU;
            if (m_ed && tedn && tedn->ndim >= 2 && (tedn->shape[tedn->ndim - 1] % (uint64_t)hb) == 0)
                had_masks[l] |= HAD_BIT_EX_HOT_DN;
        }
    }

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) {
        free(mixed_qt);
        if (has_qdim) qdimat_free(&qdim);
        if (has_qim) qimat_free(&qim);
        unmap_file(&mf);
        return -1;
    }
    int rc = 0;
    uint32_t rotated_tensors = 0;

    for (uint32_t i = 0; i < hdr->n_tensors && rc == 0; i++) {
        const VkllmTensor *t = &dir[i];
        int src_bt = weight_rp_base((int)t->type);
        int is_head = (!strcmp(t->name, "embed_tokens.weight") || !strcmp(t->name, "lm_head.weight"));
        int is_expert = (strstr(t->name, ".mlp.experts.") != NULL);
        int keep = 0;
        int target_q = 0;
        int cols = t->ndim > 0 ? (int)t->shape[t->ndim - 1] : 0;

        const char *tail = NULL;
        int lid = parse_layer_tail(t->name, nl < 256 ? nl : 256, &tail);
        uint32_t rbit = 0u;
        if (hb > 0 && lid >= 0 && tail) {
            if ((!strcmp(tail, "self_attn.q_proj.weight") || !strcmp(tail, "self_attn.k_proj.weight") ||
                 !strcmp(tail, "self_attn.v_proj.weight") || !strcmp(tail, "self_attn.gate_proj.weight")) &&
                (had_masks[lid] & HAD_BIT_ATTN_IN)) rbit = HAD_BIT_ATTN_IN;
            else if ((!strcmp(tail, "self_attn.o_proj.weight") || !strcmp(tail, "linear_attn.out_proj.weight")) &&
                     (had_masks[lid] & HAD_BIT_ATTN_OUT)) rbit = HAD_BIT_ATTN_OUT;
            else if ((!strcmp(tail, "mlp.gate_proj.weight") || !strcmp(tail, "mlp.up_proj.weight")) &&
                     (had_masks[lid] & HAD_BIT_MLP_IN)) rbit = HAD_BIT_MLP_IN;
            else if (!strcmp(tail, "mlp.down_proj.weight") && (had_masks[lid] & HAD_BIT_MLP_DOWN)) rbit = HAD_BIT_MLP_DOWN;
            else if (!strcmp(tail, "mlp.experts.gate_up_proj") && (had_masks[lid] & HAD_BIT_EX_HOT_GU)) rbit = HAD_BIT_EX_HOT_GU;
            else if (!strcmp(tail, "mlp.experts.down_proj") && (had_masks[lid] & HAD_BIT_EX_HOT_DN)) rbit = HAD_BIT_EX_HOT_DN;
        }

        if (use_mixed && mixed_qt) {
            target_q = mixed_qt[i];
            if (target_q <= 0 || (target_q == src_bt && rbit == 0u)) keep = 1;
        } else {
            keep = (t->ndim < 2 || src_bt == WT_I64 || src_bt == WT_F16 || is_f32_key(t->name) ||
                    is_scalar_attn_gate(t->name, (int)t->ndim, t->shape) ||
                    starts_with(t->name, "visual.") || strstr(t->name, ".ple.") != NULL ||
                    strstr(t->name, "hyper_connection") != NULL || starts_with(t->name, "mtp.") ||
                    (is_head && opt->keep_head) || (is_expert && opt->expert_type <= 0));
            target_q = is_expert ? opt->expert_type : opt->dense_type;
            if (!keep && target_q <= 0) keep = 1;
            if (!keep) {
                if ((target_q == WT_Q2A || target_q == WT_Q3) && is_head)
                    target_q = (cols % QBLOCK == 0) ? ((cols <= 1024) ? WT_Q8 : WT_Q4) : WT_F32;
                if (target_q == WT_Q2A && !is_expert) {
                    if (ends_with(t->name, ".self_attn.k_proj.weight") || ends_with(t->name, ".self_attn.v_proj.weight") ||
                        strstr(t->name, ".linear_attn.in_proj") != NULL)
                        target_q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
                    else if (strstr(t->name, ".self_attn.") != NULL || ends_with(t->name, ".linear_attn.out_proj.weight") ||
                             ends_with(t->name, ".mlp.down_proj.weight") || cols <= 1024)
                        target_q = (cols % 256 == 0) ? WT_Q3 : ((cols % QBLOCK == 0) ? WT_Q4 : WT_F32);
                }
                if ((target_q == WT_Q2A || target_q == WT_Q3) && (cols % 256) != 0)
                    target_q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
                if (target_q != WT_F32 && (cols % QBLOCK) != 0) keep = 1;
            }
        }
        if (keep) {
            if (writer_add_blob(&w, t->name, t->type, (int)t->ndim, t->shape,
                                mf.base + t->offset, (size_t)t->nbytes, err, err_cap) != 0) rc = -1;
        } else {
            int64_t rows = 1;
            for (uint32_t d = 0; d + 1 < t->ndim; d++) rows *= (int64_t)t->shape[d];
            int do_rp = is_repack_eligible(t->name, target_q, (int)t->ndim, t->shape, opt->repack);
            int use_hb = (rbit != 0u) ? hb : 0;
            uint32_t rseed = (rbit != 0u) ? had_role_seed(HAD_DEFAULT_SEED, lid, rbit) : 0u;
            if (use_hb) rotated_tensors++;
            float *imp_buf = NULL;
            if (has_qdim && !is_expert) {
                const QdimatRec *qr = qdimat_find(&qdim, t->name, cols);
                if (qr && qr->col_imp) {
                    imp_buf = (float *)malloc((size_t)cols * sizeof(float));
                    if (imp_buf) normalize_imp(qr->col_imp, cols, use_hb, imp_buf);
                }
            } else if (has_qim && is_expert && lid >= 0 && lid < qim.nl && tail) {
                int is_gu = !strcmp(tail, "mlp.experts.gate_up_proj") && cols == qim.d;
                int is_dn = !strcmp(tail, "mlp.experts.down_proj") && cols == qim.mi;
                if (is_gu || is_dn) {
                    float *avg_imp = (float *)calloc((size_t)cols, sizeof(float));
                    if (avg_imp) {
                        double wsum = 0.0;
                        for (int e = 0; e < qim.ne; e++) {
                            size_t ei = (size_t)lid * (size_t)qim.ne + (size_t)e;
                            double wgt = qim.cnt[ei] > 0 ? (double)qim.cnt[ei] : 1.0;
                            const float *vp = is_gu ? (qim.gu + ei * (size_t)qim.d) : (qim.dn + ei * (size_t)qim.mi);
                            for (int c = 0; c < cols; c++) avg_imp[c] += (float)(wgt * (double)vp[c]);
                            wsum += wgt;
                        }
                        if (wsum > 0.0) {
                            imp_buf = (float *)malloc((size_t)cols * sizeof(float));
                            if (imp_buf) normalize_imp(avg_imp, cols, use_hb, imp_buf);
                        }
                        free(avg_imp);
                    }
                }
            }
            uint64_t start_off = 0;
            if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0 ||
                stream_requant_vklm_rows(&w, mf.base + t->offset, (int)t->type, 0, rows, cols,
                                         target_q, do_rp, use_hb, rseed, imp_buf, max_threads, err, err_cap) != 0) {
                rc = -1;
            } else {
                uint32_t sqt = (uint32_t)(do_rp ? weight_to_rp(target_q) : target_q);
                if (writer_add_dir(&w, t->name, sqt, (int)t->ndim, t->shape, start_off, w.end - start_off) != 0) {
                    set_err(err, err_cap, "Out of memory recording tensor '%s'.", t->name);
                    rc = -1;
                }
            }
            free(imp_buf);
        }
        if (opt->progress_cb && ((i & 7u) == 7u || i + 1 == hdr->n_tensors)) {
            char msg[128];
            snprintf(msg, sizeof msg, "Requantizing tensor %u / %u", i + 1, hdr->n_tensors);
            double pct = 100.0 * (double)(i + 1) / (double)hdr->n_tensors;
            if (opt->progress_cb(opt->progress_user, pct, w.end, msg, -1.0) != 0) {
                set_err(err, err_cap, "Cancelled.");
                rc = -1;
            }
        }
        if (!opt->quiet && ((i + 1) % 32 == 0 || i + 1 == hdr->n_tensors)) {
            fprintf(stderr, "\rrequant: %u/%u tensors (%.2f GB)   ", i + 1, hdr->n_tensors, (double)w.end / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0 && hb > 0 && rotated_tensors > 0) {
        int64_t *hm = (int64_t *)calloc((size_t)nl * 3u, sizeof(int64_t));
        if (!hm) { set_err(err, err_cap, "Out of memory writing hadamard.map."); rc = -1; }
        else {
            for (int l = 0; l < nl && l < 256; l++) {
                hm[l * 3 + 0] = (int64_t)had_masks[l];
                hm[l * 3 + 1] = (int64_t)hb;
                hm[l * 3 + 2] = (int64_t)HAD_DEFAULT_SEED;
            }
            uint64_t sh[4] = { (uint64_t)nl, 3u, 0, 0 };
            if (writer_add_blob(&w, "hadamard.map", WT_I64, 2, sh, hm, (size_t)nl * 3u * 8u, err, err_cap) != 0) rc = -1;
            free(hm);
        }
    }
    if (rc == 0 && use_mixed) {
        if (writer_add_mixed_provenance(&w, &mixed_sum, opt->vram_target_bytes, opt->size_target_bytes,
                                        err, err_cap) != 0) rc = -1;
    }

    if (rc == 0) {
        ModelCfg mc;
        memset(&mc, 0, sizeof mc);
        memcpy(mc.cfg, hdr->cfg, sizeof mc.cfg);
        mc.rms_eps = hdr->rms_eps;
        mc.rope_theta = hdr->rope_theta;
        memcpy(mc.layer_types, hdr->layer_types, sizeof mc.layer_types);
        ByteBuf tok = { (uint8_t *)(mf.base + hdr->tok_offset), (size_t)hdr->tok_size, (size_t)hdr->tok_size };
        uint64_t final_bytes = w.end;
        rc = writer_finish(&w, opt->out_path, &mc, &tok, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            double pct = mf.size > 0 ? (100.0 * (1.0 - (double)final_bytes / (double)mf.size)) : 0.0;
            fprintf(stderr, "\rrequant: %s -> %s (%.2f MB -> %.2f MB, -%.1f%%, %u rotated tensors, %.1fs)\n",
                    opt->src_path, opt->out_path, (double)mf.size / 1e6, (double)final_bytes / 1e6,
                    pct, rotated_tensors, now_sec() - t0);
        }
    }
    if (rc != 0) writer_abort(&w);
    free(mixed_qt);
    if (has_qdim) qdimat_free(&qdim);
    if (has_qim) qimat_free(&qim);
    unmap_file(&mf);
    return rc;
}

typedef struct { int expert; double score; } SlimRank;
static int cmp_slim_rank_desc(const void *a, const void *b) {
    const SlimRank *x = (const SlimRank *)a, *y = (const SlimRank *)b;
    if (x->score != y->score) return x->score < y->score ? 1 : -1;
    return (x->expert > y->expert) - (x->expert < y->expert);
}

int vkllm_slim_moe_vklm(const SlimMoeOptions *opt, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!opt || !opt->src_path || !opt->out_path) {
        set_err(err, err_cap, "Invalid --slim-moe options.");
        return -1;
    }
    double t0 = now_sec();
    MappedFile mf;
    if (map_file(opt->src_path, &mf) != 0 || mf.size < sizeof(VkllmHeader)) {
        set_err(err, err_cap, "Cannot open input .vklm file '%s'.", opt->src_path);
        return -1;
    }
    const VkllmHeader *hdr = (const VkllmHeader *)mf.base;
    if ((memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) ||
        hdr->version < 1 || hdr->version > VKLLM_VERSION || hdr->n_tensors == 0 ||
        hdr->dir_offset + (uint64_t)hdr->n_tensors * sizeof(VkllmTensor) > mf.size ||
        hdr->tok_offset + hdr->tok_size > mf.size) {
        unmap_file(&mf);
        set_err(err, err_cap, "Unsupported or malformed .vklm header in '%s'.", opt->src_path);
        return -1;
    }
    int nl = hdr->cfg[C_LAYERS], ne = hdr->cfg[C_EXPERTS], D = hdr->cfg[C_HIDDEN], MI = hdr->cfg[C_MOE_INTER];
    if (ne <= 4 || nl <= 0 || nl > 256 || D <= 0 || MI <= 0) {
        unmap_file(&mf);
        set_err(err, err_cap, "--slim-moe requires a MoE .vklm model with more than 4 experts.");
        return -1;
    }
    const VkllmTensor *dir = (const VkllmTensor *)(mf.base + hdr->dir_offset);
    if (vklm_dir_find(dir, hdr->n_tensors, "moe.slim_map") != NULL) {
        unmap_file(&mf);
        set_err(err, err_cap, "Input .vklm is already slimmed (contains moe.slim_map).");
        return -1;
    }

    float ratio = opt->hot_ratio > 0.0f ? opt->hot_ratio : 0.25f;
    if (ratio > 0.95f) ratio = 0.95f;
    int e_hot = (int)lrintf((float)ne * ratio);
    if (e_hot < 4) e_hot = 4;
    if (e_hot >= ne) e_hot = ne - 1;
    int e_cold = ne - e_hot;

    int cold_gu_q = opt->cold_gu_type != 0 ? opt->cold_gu_type : WT_Q2A;
    int cold_dn_q = opt->cold_dn_type != 0 ? opt->cold_dn_type : WT_Q2A;
    int cold_gu_k2 = (cold_gu_q == SLIM_EXL3_3B_SENTINEL) ? 3 : 2;
    int cold_dn_k2 = (cold_dn_q == SLIM_EXL3_3B_SENTINEL) ? 3 : 2;
    if (cold_gu_q == SLIM_EXL3_3B_SENTINEL) cold_gu_q = WT_EXL3;
    if (cold_dn_q == SLIM_EXL3_3B_SENTINEL) cold_dn_q = WT_EXL3;
    if (cold_gu_q == WT_EXL3 && (((2 * MI) % 128) != 0 || (D % 256) != 0)) {
        if (!opt->quiet) fprintf(stderr, "slim-moe: cold gate_up %dx%d not 128x256-aligned for EXL3; falling back to q2/tq2\n", 2 * MI, D);
        cold_gu_q = (D % 256) == 0 ? WT_Q2A : WT_TQ2;
    }
    if (cold_dn_q == WT_EXL3 && ((D % 128) != 0 || (MI % 256) != 0)) {
        if (!opt->quiet) fprintf(stderr, "slim-moe: cold down %dx%d not 128x256-aligned for EXL3; falling back to q2/tq2\n", D, MI);
        cold_dn_q = (MI % 256) == 0 ? WT_Q2A : WT_TQ2;
    }
    if ((cold_gu_q == WT_Q2A || cold_gu_q == WT_Q3) && (D % 256) != 0) cold_gu_q = WT_TQ2;
    if ((cold_dn_q == WT_Q2A || cold_dn_q == WT_Q3) && (MI % 256) != 0) cold_dn_q = WT_TQ2;
    int hb = opt->hadamard ? (had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK) : 0;
    if (hb > 0 && ((D % hb) != 0 || (MI % hb) != 0)) {
        if ((D % 32) == 0 && (MI % 32) == 0) hb = 32; else hb = 0;
    }
    int max_threads = opt->threads > 0 ? opt->threads : pool_size();
    if (max_threads < 1) max_threads = 1;

    /* 3-tier Zipf expert scoring: (1) QIMAT01 counts, (2) ec_moe_*.bin heat, (3) router L2 + bias prior */
    double *scores = (double *)calloc((size_t)nl * (size_t)ne, sizeof(double));
    int64_t *slim_map = (int64_t *)calloc((size_t)nl * (size_t)ne, sizeof(int64_t));
    int *hot_lists = (int *)calloc((size_t)nl * (size_t)e_hot, sizeof(int));
    int *cold_lists = (int *)calloc((size_t)nl * (size_t)e_cold, sizeof(int));
    if (!scores || !slim_map || !hot_lists || !cold_lists) {
        free(scores); free(slim_map); free(hot_lists); free(cold_lists); unmap_file(&mf);
        set_err(err, err_cap, "Out of memory allocating slim-moe tables.");
        return -1;
    }
    QimatData qim;
    memset(&qim, 0, sizeof qim);
    int has_qim = (opt->imatrix_path && opt->imatrix_path[0] &&
                   qimat_load(opt->imatrix_path, nl, ne, D, MI, &qim) == 0);
    int has_ec = 0;
    char ec_found[1024] = "";
    if (opt->ecache_path && opt->ecache_path[0]) {
        has_ec = (slim_read_ecache_file(opt->ecache_path, nl, ne, scores) == 0);
        if (has_ec) snprintf(ec_found, sizeof ec_found, "%s", opt->ecache_path);
    } else {
        has_ec = (slim_autodiscover_ecache(nl, ne, scores, ec_found, sizeof ec_found) == 0);
    }
    if (has_qim) {
        for (int l = 0; l < nl; l++)
            for (int e = 0; e < ne; e++)
                scores[(size_t)l * (size_t)ne + (size_t)e] += (double)qim.cnt[(size_t)l * (size_t)ne + (size_t)e] * 1000.0;
    }

    /* Deterministic router L2-norm + router_bias tie-breaker / fallback */
    float *rrow = (float *)malloc((size_t)D * sizeof(float));
    uint8_t *runrp = (uint8_t *)malloc(weight_row_bytes(WT_Q8, D) + 64u);
    SlimRank *ranks = (SlimRank *)malloc((size_t)ne * sizeof(SlimRank));
    if (!rrow || !runrp || !ranks) {
        free(rrow); free(runrp); free(ranks); qimat_free(&qim);
        free(scores); free(slim_map); free(hot_lists); free(cold_lists); unmap_file(&mf);
        set_err(err, err_cap, "Out of memory allocating router ranking scratch.");
        return -1;
    }
    int moe_layers = 0;
    for (int l = 0; l < nl; l++) {
        char nm[160];
        snprintf(nm, sizeof nm, "layers.%d.mlp.gate.weight", l);
        const VkllmTensor *rt = vklm_dir_find(dir, hdr->n_tensors, nm);
        snprintf(nm, sizeof nm, "layers.%d.mlp.gate.e_score_correction_bias", l);
        const VkllmTensor *rb = vklm_dir_find(dir, hdr->n_tensors, nm);
        const float *bias = (rb && rb->type == WT_F32 && rb->nbytes >= (uint64_t)ne * 4u)
                          ? (const float *)(mf.base + rb->offset) : NULL;
        for (int e = 0; e < ne; e++) {
            double prior = 0.0;
            if (rt && rt->ndim == 2 && (int)rt->shape[0] == ne && (int)rt->shape[1] == D) {
                conv_dequant_vklm_row((int)rt->type, mf.base + rt->offset, e, D, runrp, rrow);
                double ss = 0.0;
                for (int c = 0; c < D; c++) ss += (double)rrow[c] * (double)rrow[c];
                prior = sqrt(ss) + (bias ? (double)bias[e] : 0.0);
            }
            ranks[e].expert = e;
            ranks[e].score = scores[(size_t)l * (size_t)ne + (size_t)e] + prior * 1e-3;
        }
        qsort(ranks, (size_t)ne, sizeof(SlimRank), cmp_slim_rank_desc);
        for (int j = 0; j < e_hot; j++) {
            int e = ranks[j].expert;
            slim_map[(size_t)l * (size_t)ne + (size_t)e] = (int64_t)j;
            hot_lists[(size_t)l * (size_t)e_hot + (size_t)j] = e;
        }
        for (int j = 0; j < e_cold; j++) {
            int e = ranks[e_hot + j].expert;
            slim_map[(size_t)l * (size_t)ne + (size_t)e] = -(int64_t)(j + 1);
            cold_lists[(size_t)l * (size_t)e_cold + (size_t)j] = e;
        }
        snprintf(nm, sizeof nm, "layers.%d.mlp.experts.gate_up_proj", l);
        if (vklm_dir_find(dir, hdr->n_tensors, nm)) moe_layers++;
    }
    free(rrow); free(runrp); free(ranks); free(scores);

    if (moe_layers == 0) {
        qimat_free(&qim); free(slim_map); free(hot_lists); free(cold_lists); unmap_file(&mf);
        set_err(err, err_cap, "No MoE expert tensors found in '%s'.", opt->src_path);
        return -1;
    }

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) {
        qimat_free(&qim); free(slim_map); free(hot_lists); free(cold_lists); unmap_file(&mf);
        return -1;
    }

    /* Preserve any pre-existing hadamard.map masks if present, else start fresh. */
    int64_t had_rows[256 * 3];
    memset(had_rows, 0, sizeof had_rows);
    const VkllmTensor *old_hm = vklm_dir_find(dir, hdr->n_tensors, "hadamard.map");
    if (old_hm && old_hm->type == WT_I64 && old_hm->nbytes == (uint64_t)nl * 3u * 8u)
        memcpy(had_rows, mf.base + old_hm->offset, (size_t)nl * 3u * 8u);

    float *imp_buf = (float *)malloc((size_t)(D > MI ? D : MI) * sizeof(float));
    int rc = imp_buf ? 0 : -1;
    if (!imp_buf) set_err(err, err_cap, "Out of memory allocating importance buffer.");

    for (uint32_t i = 0; i < hdr->n_tensors && rc == 0; i++) {
        const VkllmTensor *t = &dir[i];
        if (!strcmp(t->name, "hadamard.map")) continue;
        const char *tail = NULL;
        int lid = parse_layer_tail(t->name, nl, &tail);
        int is_gu = (lid >= 0 && tail && !strcmp(tail, "mlp.experts.gate_up_proj"));
        int is_dn = (lid >= 0 && tail && !strcmp(tail, "mlp.experts.down_proj"));
        if (!is_gu && !is_dn) {
            if (writer_add_blob(&w, t->name, t->type, (int)t->ndim, t->shape,
                                mf.base + t->offset, (size_t)t->nbytes, err, err_cap) != 0) rc = -1;
            continue;
        }
        int rows_per_ex = is_gu ? (2 * MI) : D;
        int cols = is_gu ? D : MI;
        size_t src_rb = weight_row_bytes(weight_rp_base((int)t->type), cols);
        size_t ex_bytes = (size_t)rows_per_ex * src_rb;
        const uint8_t *src_base = mf.base + t->offset;

        /* 1. Copy hot experts byte-for-byte untouched (preserves WT_RP_* tiles directly since rows_per_ex % 4 == 0). */
        uint64_t hot_off = 0;
        if (writer_begin_tensor(&w, &hot_off, err, err_cap) != 0) { rc = -1; break; }
        for (int j = 0; j < e_hot && rc == 0; j++) {
            int e = hot_lists[(size_t)lid * (size_t)e_hot + (size_t)j];
            if (writer_write_chunk(&w, src_base + (size_t)e * ex_bytes, ex_bytes, err, err_cap) != 0) rc = -1;
        }
        if (rc != 0) break;
        uint64_t hot_sh[4] = { (uint64_t)e_hot, (uint64_t)rows_per_ex, (uint64_t)cols, 0 };
        int hot_ndim = (int)t->ndim;
        if (hot_ndim == 2) { hot_sh[0] = (uint64_t)e_hot * (uint64_t)rows_per_ex; hot_sh[1] = (uint64_t)cols; hot_sh[2] = 0; }
        if (writer_add_dir(&w, t->name, t->type, hot_ndim, hot_sh, hot_off, w.end - hot_off) != 0) {
            set_err(err, err_cap, "Out of memory recording hot expert tensor."); rc = -1; break;
        }

        /* 2. Compress cold-tail experts with optional Hadamard rotation + optimal 2/3-bit or WT_EXL3 trellis packing. */
        int cqt = is_gu ? cold_gu_q : cold_dn_q;
        int ck2 = is_gu ? cold_gu_k2 : cold_dn_k2;
        uint32_t rbit = is_gu ? HAD_BIT_EX_COLD_GU : HAD_BIT_EX_COLD_DN;
        int use_had = (cqt != WT_EXL3) && (hb > 0);
        uint32_t rseed = use_had ? had_role_seed(HAD_DEFAULT_SEED, lid, rbit) : 0u;
        if (use_had) {
            had_rows[lid * 3 + 0] |= (int64_t)rbit;
            had_rows[lid * 3 + 1] = (int64_t)hb;
            had_rows[lid * 3 + 2] = (int64_t)HAD_DEFAULT_SEED;
        }
        uint64_t cold_off = 0;
        if (writer_begin_tensor(&w, &cold_off, err, err_cap) != 0) { rc = -1; break; }
        for (int j = 0; j < e_cold && rc == 0; j++) {
            int e = cold_lists[(size_t)lid * (size_t)e_cold + (size_t)j];
            if (cqt == WT_EXL3) {
                if (stream_requant_exl3_strips(&w, src_base, (int)t->type, (int64_t)e * (int64_t)rows_per_ex,
                                               rows_per_ex, cols, ck2, max_threads, err, err_cap) != 0) {
                    rc = -1;
                }
                continue;
            }
            const float *imp_use = NULL;
            if (has_qim) {
                size_t idx = (size_t)lid * (size_t)ne + (size_t)e;
                const float *raw = is_gu ? (qim.gu + idx * (size_t)D) : (qim.dn + idx * (size_t)MI);
                normalize_imp(raw, cols, hb, imp_buf);
                imp_use = imp_buf;
            }
            if (stream_requant_vklm_rows(&w, src_base, (int)t->type, (int64_t)e * (int64_t)rows_per_ex,
                                         rows_per_ex, cols, cqt, 0, use_had ? hb : 0, rseed, imp_use,
                                         max_threads, err, err_cap) != 0) {
                rc = -1;
            }
        }
        if (rc != 0) break;
        char cname[96];
        snprintf(cname, sizeof cname, "layers.%d.mlp.experts.%s", lid, is_gu ? "cold_gate_up_proj" : "cold_down_proj");
        uint64_t cold_sh[4] = { (uint64_t)e_cold, (uint64_t)rows_per_ex, (uint64_t)cols, 0 };
        if (writer_add_dir(&w, cname, (uint32_t)cqt, 3, cold_sh, cold_off, w.end - cold_off) != 0) {
            set_err(err, err_cap, "Out of memory recording cold expert tensor."); rc = -1; break;
        }
        if (!opt->quiet) {
            fprintf(stderr, "\rslim-moe: layer %d/%d %s (%.2f GB)   ",
                    lid + 1, nl, is_gu ? "gate_up" : "down   ", (double)w.end / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0) {
        uint64_t sm_sh[4] = { (uint64_t)nl, (uint64_t)ne, 0, 0 };
        if (writer_add_blob(&w, "moe.slim_map", WT_I64, 2, sm_sh, slim_map, (size_t)nl * (size_t)ne * 8u, err, err_cap) != 0)
            rc = -1;
    }
    if (rc == 0 && (hb > 0 || old_hm != NULL)) {
        uint64_t hm_sh[4] = { (uint64_t)nl, 3u, 0, 0 };
        if (writer_add_blob(&w, "hadamard.map", WT_I64, 2, hm_sh, had_rows, (size_t)nl * 3u * 8u, err, err_cap) != 0)
            rc = -1;
    }

    if (rc == 0) {
        ModelCfg mc;
        memset(&mc, 0, sizeof mc);
        memcpy(mc.cfg, hdr->cfg, sizeof mc.cfg);
        mc.rms_eps = hdr->rms_eps;
        mc.rope_theta = hdr->rope_theta;
        memcpy(mc.layer_types, hdr->layer_types, sizeof mc.layer_types);
        ByteBuf tok = { (uint8_t *)(mf.base + hdr->tok_offset), (size_t)hdr->tok_size, (size_t)hdr->tok_size };
        uint64_t final_bytes = w.end;
        rc = writer_finish(&w, opt->out_path, &mc, &tok, err, err_cap);
        if (rc == 0 && !opt->quiet) {
            double pct = mf.size > 0 ? (100.0 * (1.0 - (double)final_bytes / (double)mf.size)) : 0.0;
            const char *src_lbl = (has_qim && has_ec) ? "imatrix+ecache+router"
                                : has_qim ? "imatrix+router"
                                : has_ec ? "ecache+router" : "router-norm";
            fprintf(stderr, "\rslim-moe: %d MoE layers, %d/%d hot + %d/%d cold (gu=%d dn=%d%s) [%s]: %.2f GB -> %.2f GB (-%.1f%% in %.1fs)\n",
                    moe_layers, e_hot, ne, e_cold, ne, cold_gu_q, cold_dn_q,
                    hb > 0 ? " +had" : "", src_lbl, (double)mf.size / 1e9, (double)final_bytes / 1e9,
                    pct, now_sec() - t0);
        }
    }
    if (rc != 0) writer_abort(&w);
    free(imp_buf);
    qimat_free(&qim);
    free(slim_map); free(hot_lists); free(cold_lists);
    unmap_file(&mf);
    return rc;
}

/* ============================================================================
 * Wave ML1: Native Weight-Space Baking & Orthogonalization (vkllm_bake_vklm)
 * ============================================================================ */

static int bake_same_path(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        char ca = (*a == '\\') ? '/' : *a;
        char cb = (*b == '\\') ? '/' : *b;
#ifdef _WIN32
        ca = (char)tolower((unsigned char)ca);
        cb = (char)tolower((unsigned char)cb);
#endif
        if (ca != cb) return 0;
        a++; b++;
    }
    return *a == 0 && *b == 0;
}

static int bake_prepare_layer_dirs(const float *dirs_l, const float *scales_l, int K, int D,
                                   const float *norm_w, int mode, float *out_u, float *out_alpha) {
    double *q = (double *)malloc((size_t)D * sizeof(double));
    if (!q) return 0;
    int ke = 0;
    for (int k = 0; k < K; k++) {
        const float *src = dirs_l + (size_t)k * (size_t)D;
        float sc = scales_l[k];
        if (fabsf(sc) < 1e-8f) continue;
        double nn = 0.0;
        for (int j = 0; j < D; j++) {
            double v = (double)src[j] * (norm_w ? (double)norm_w[j] : 1.0);
            q[j] = v;
            nn += v * v;
        }
        if (nn <= 1e-24) continue;
        double n0 = sqrt(nn);
        if (mode == BAKE_MODE_PROJECT) {
            for (int e = 0; e < ke; e++) {
                const float *ue = out_u + (size_t)e * (size_t)D;
                double dot = 0.0;
                for (int j = 0; j < D; j++) dot += q[j] * (double)ue[j];
                for (int j = 0; j < D; j++) q[j] -= dot * (double)ue[j];
            }
            nn = 0.0;
            for (int j = 0; j < D; j++) nn += q[j] * q[j];
            if (sqrt(nn) < 1e-3 * n0) continue;
        }
        double inv = 1.0 / sqrt(nn);
        float *dst = out_u + (size_t)ke * (size_t)D;
        for (int j = 0; j < D; j++) dst[j] = (float)(q[j] * inv);
        out_alpha[ke] = (mode == BAKE_MODE_PROJECT) ? -sc : sc;
        ke++;
    }
    free(q);
    return ke;
}

typedef struct {
    const uint8_t *src_base;
    int src_qtype, dst_qtype, do_repack;
    int64_t row_off;
    int D, cols, max_threads;
    size_t src_rb, dst_rb;
    float *slice_f32;
    uint8_t *dst_buf;
    uint8_t *thread_unrp;
    uint8_t *thread_tmp4;
    const float *imp;
    const float *u;
    float alpha;
    double *proj;
    int rows_per_task, cols_per_task;
} BakeSliceCtx;

static void bake_dequant_worker(void *vctx, int task, int thread) {
    const BakeSliceCtx *c = (const BakeSliceCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    uint8_t *unrp = c->thread_unrp + (size_t)tid * c->src_rb;
    int r0 = task * c->rows_per_task;
    int r1 = r0 + c->rows_per_task;
    if (r1 > c->D) r1 = c->D;
    for (int r = r0; r < r1; r++) {
        conv_dequant_vklm_row(c->src_qtype, c->src_base, c->row_off + r, c->cols, unrp,
                              c->slice_f32 + (size_t)r * (size_t)c->cols);
    }
}

static void bake_proj_worker(void *vctx, int task, int thread) {
    (void)thread;
    const BakeSliceCtx *c = (const BakeSliceCtx *)vctx;
    int c0 = task * c->cols_per_task;
    int c1 = c0 + c->cols_per_task;
    if (c1 > c->cols) c1 = c->cols;
    for (int col = c0; col < c1; col++) c->proj[col] = 0.0;
    for (int r = 0; r < c->D; r++) {
        double ur = (double)c->u[r];
        if (ur == 0.0) continue;
        const float *wrow = c->slice_f32 + (size_t)r * (size_t)c->cols;
        for (int col = c0; col < c1; col++)
            c->proj[col] += ur * (double)wrow[col];
    }
}

static void bake_update_worker(void *vctx, int task, int thread) {
    (void)thread;
    const BakeSliceCtx *c = (const BakeSliceCtx *)vctx;
    int r0 = task * c->rows_per_task;
    int r1 = r0 + c->rows_per_task;
    if (r1 > c->D) r1 = c->D;
    for (int r = r0; r < r1; r++) {
        double scale = (double)c->alpha * (double)c->u[r];
        if (scale == 0.0) continue;
        float *wrow = c->slice_f32 + (size_t)r * (size_t)c->cols;
        for (int col = 0; col < c->cols; col++)
            wrow[col] = (float)((double)wrow[col] + scale * c->proj[col]);
    }
}

static void bake_quant_worker(void *vctx, int task, int thread) {
    const BakeSliceCtx *c = (const BakeSliceCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;
    int r0 = task * c->rows_per_task;
    int r1 = r0 + c->rows_per_task;
    if (r1 > c->D) r1 = c->D;
    if (c->do_repack) {
        for (int r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++)
                quant_row_dispatch_imp(c->dst_qtype, c->slice_f32 + (size_t)(r + i) * (size_t)c->cols,
                                       c->cols, c->imp, tmp4 + (size_t)i * c->dst_rb);
            weight_repack_tile(c->dst_qtype, tmp4, c->cols, c->dst_buf + (size_t)r * c->dst_rb);
        }
    } else {
        for (int r = r0; r < r1; r++)
            quant_row_dispatch_imp(c->dst_qtype, c->slice_f32 + (size_t)r * (size_t)c->cols,
                                   c->cols, c->imp, c->dst_buf + (size_t)r * c->dst_rb);
    }
}

static int bake_stream_matrix(VklmWriter *w, const uint8_t *src_base, int src_qtype,
                              int n_slices, int D, int cols,
                              const float *u_arr, const float *alpha_arr, int K_eff,
                              int do_repack, const QimatData *qim, int lid,
                              int max_threads, char *err, size_t err_cap) {
    int dst_q = weight_rp_base(src_qtype);
    size_t src_rb = weight_row_bytes(dst_q, cols);
    size_t dst_rb = src_rb;
    if (!src_rb) {
        set_err(err, err_cap, "Unsupported weight type %d (cols=%d) for weight-space baking.", src_qtype, cols);
        return -1;
    }
    if (do_repack && ((D % 4) != 0 || (cols % 256) != 0)) do_repack = 0;

    float *slice_f32 = (float *)malloc((size_t)D * (size_t)cols * sizeof(float));
    uint8_t *dst_buf = (uint8_t *)malloc((size_t)D * dst_rb);
    uint8_t *thread_unrp = (uint8_t *)malloc((size_t)max_threads * src_rb);
    uint8_t *thread_tmp4 = do_repack ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
    double *proj = (double *)malloc((size_t)cols * sizeof(double));
    float *imp_buf = (qim && qim->dn && n_slices > 1 && cols == qim->mi)
                   ? (float *)malloc((size_t)cols * sizeof(float)) : NULL;
    if (!slice_f32 || !dst_buf || !thread_unrp || (do_repack && !thread_tmp4) || !proj) {
        free(slice_f32); free(dst_buf); free(thread_unrp); free(thread_tmp4); free(proj); free(imp_buf);
        set_err(err, err_cap, "Out of memory allocating weight-space bake scratch (%d x %d).", D, cols);
        return -1;
    }

    int rc = 0;
    int rpt_dq = 16;
    int rpt_q = do_repack ? 4 : 16;
    int cpt = 64;
    for (int s = 0; s < n_slices && rc == 0; s++) {
        const float *imp = NULL;
        if (imp_buf && qim && lid >= 0 && lid < qim->nl && s < qim->ne) {
            const float *raw = qim->dn + ((size_t)lid * (size_t)qim->ne + (size_t)s) * (size_t)qim->mi;
            normalize_imp(raw, cols, 0, imp_buf);
            imp = imp_buf;
        }
        BakeSliceCtx ctx = {
            src_base, src_qtype, dst_q, do_repack,
            (int64_t)s * (int64_t)D, D, cols, max_threads,
            src_rb, dst_rb, slice_f32, dst_buf, thread_unrp, thread_tmp4,
            imp, NULL, 0.0f, proj, rpt_dq, cpt
        };
        int nt_dq = (D + rpt_dq - 1) / rpt_dq;
        if (max_threads > 1 && nt_dq > 1) pool_run(bake_dequant_worker, &ctx, nt_dq);
        else for (int t = 0; t < nt_dq; t++) bake_dequant_worker(&ctx, t, 0);

        int nt_p = (cols + cpt - 1) / cpt;
        for (int e = 0; e < K_eff; e++) {
            ctx.u = u_arr + (size_t)e * (size_t)D;
            ctx.alpha = alpha_arr[e];
            if (max_threads > 1 && nt_p > 1) pool_run(bake_proj_worker, &ctx, nt_p);
            else for (int t = 0; t < nt_p; t++) bake_proj_worker(&ctx, t, 0);
            if (max_threads > 1 && nt_dq > 1) pool_run(bake_update_worker, &ctx, nt_dq);
            else for (int t = 0; t < nt_dq; t++) bake_update_worker(&ctx, t, 0);
        }

        ctx.rows_per_task = rpt_q;
        int nt_q = (D + rpt_q - 1) / rpt_q;
        if (max_threads > 1 && nt_q > 1) pool_run(bake_quant_worker, &ctx, nt_q);
        else for (int t = 0; t < nt_q; t++) bake_quant_worker(&ctx, t, 0);

        if (writer_write_chunk(w, dst_buf, (size_t)D * dst_rb, err, err_cap) != 0) rc = -1;
    }

    free(slice_f32); free(dst_buf); free(thread_unrp); free(thread_tmp4); free(proj); free(imp_buf);
    return rc;
}

int vkllm_bake_vklm(const BakeOptions *opt, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!opt || !opt->src_path || !opt->out_path || !opt->dirs || !opt->scales || !opt->k_per_layer ||
        opt->nl <= 0 || opt->max_k <= 0 || opt->d <= 0) {
        set_err(err, err_cap, "Invalid weight-space bake options.");
        return -1;
    }
    if (bake_same_path(opt->src_path, opt->out_path)) {
        set_err(err, err_cap, "Refusing to overwrite input .vklm in place; choose a distinct -o output path.");
        return -1;
    }
    MappedFile mf;
    if (map_file(opt->src_path, &mf) != 0 || mf.size < sizeof(VkllmHeader)) {
        set_err(err, err_cap, "Cannot open input .vklm file '%s'.", opt->src_path);
        return -1;
    }
    const VkllmHeader *hdr = (const VkllmHeader *)mf.base;
    if ((memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) ||
        hdr->version < 1 || hdr->version > VKLLM_VERSION || hdr->n_tensors == 0 ||
        hdr->dir_offset + (uint64_t)hdr->n_tensors * sizeof(VkllmTensor) > mf.size ||
        hdr->tok_offset + hdr->tok_size > mf.size) {
        unmap_file(&mf);
        set_err(err, err_cap, "Unsupported or malformed .vklm header in '%s'.", opt->src_path);
        return -1;
    }
    int nl = hdr->cfg[C_LAYERS], D = hdr->cfg[C_HIDDEN];
    if (nl != opt->nl || D != opt->d || nl > 256) {
        unmap_file(&mf);
        set_err(err, err_cap, "Model dimensions (%d layers x %d hidden) do not match steering vectors (%d x %d).",
                nl, D, opt->nl, opt->d);
        return -1;
    }
    const VkllmTensor *dir = (const VkllmTensor *)(mf.base + hdr->dir_offset);
    int max_threads = opt->threads > 0 ? opt->threads : pool_size();
    if (max_threads < 1) max_threads = 1;

    QimatData qim;
    memset(&qim, 0, sizeof qim);
    int has_qim = (opt->imatrix_path && opt->imatrix_path[0] && hdr->cfg[C_EXPERTS] > 0 &&
                   qimat_load(opt->imatrix_path, nl, hdr->cfg[C_EXPERTS], D, hdr->cfg[C_MOE_INTER], &qim) == 0);
    (void)has_qim;

    const float *pa_w[256] = {0}, *pf_w[256] = {0};
    int bias_target[256] = {0};  /* 0 = none, 1 = mlp.down_proj.bias, 2 = self_attn.o_proj.bias */
    int bias_emitted[256] = {0};
    int eff_mode[256];
    float *add_vecs = (float *)calloc((size_t)nl * (size_t)D, sizeof(float));
    if (!add_vecs) {
        qimat_free(&qim); unmap_file(&mf);
        set_err(err, err_cap, "Out of memory allocating additive steering buffers.");
        return -1;
    }

    int bias_layers = 0, matrix_layers = 0;
    for (int l = 0; l < nl; l++) {
        eff_mode[l] = -1;
        int K = opt->k_per_layer[l];
        if (K <= 0) continue;
        if (K > opt->max_k) K = opt->max_k;
        char nm[160];
        snprintf(nm, sizeof nm, "layers.%d.post_attn_out_norm.weight", l);
        const VkllmTensor *tpa = vklm_dir_find(dir, hdr->n_tensors, nm);
        if (tpa && tpa->type == WT_F32 && tpa->nbytes == (uint64_t)D * 4u)
            pa_w[l] = (const float *)(mf.base + tpa->offset);

        snprintf(nm, sizeof nm, "layers.%d.post_ffn_out_norm.weight", l);
        const VkllmTensor *tpf = vklm_dir_find(dir, hdr->n_tensors, nm);
        if (!tpf) {
            snprintf(nm, sizeof nm, "layers.%d.post_feedforward_layernorm_2.weight", l);
            tpf = vklm_dir_find(dir, hdr->n_tensors, nm);
        }
        if (tpf && tpf->type == WT_F32 && tpf->nbytes == (uint64_t)D * 4u)
            pf_w[l] = (const float *)(mf.base + tpf->offset);

        snprintf(nm, sizeof nm, "layers.%d.attn_hyper_connection.hc_norm.weight", l);
        int has_hc = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.nc.attn_read", l);
        int has_nc = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.layer_scalar", l);
        int has_scalar = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.mlp.gate.weight", l);
        int is_moe = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.self_attn.kv_a_proj_with_mqa.weight", l);
        int is_mla = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.mlp.down_proj.weight", l);
        int has_down_w = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;
        snprintf(nm, sizeof nm, "layers.%d.self_attn.o_proj.weight", l);
        int has_o_w = vklm_dir_find(dir, hdr->n_tensors, nm) != NULL;

        if (opt->mode == BAKE_MODE_ADD) {
            float *av = add_vecs + (size_t)l * (size_t)D;
            for (int k = 0; k < K; k++) {
                float sc = opt->scales[(size_t)l * (size_t)opt->max_k + (size_t)k];
                const float *dv = opt->dirs + ((size_t)l * (size_t)opt->max_k + (size_t)k) * (size_t)D;
                for (int j = 0; j < D; j++) av[j] += sc * dv[j];
            }
            if (!has_hc && !has_nc && !has_scalar && !opt->attn_only && !is_moe && has_down_w && !pf_w[l]) {
                bias_target[l] = 1;
                bias_layers++;
            } else if (!has_hc && !has_nc && !has_scalar && !opt->mlp_only && has_o_w && !is_mla && !pa_w[l]) {
                bias_target[l] = 2;
                bias_layers++;
            } else {
                eff_mode[l] = BAKE_MODE_SCALE;
                matrix_layers++;
            }
        } else {
            eff_mode[l] = opt->mode;
            matrix_layers++;
        }
    }

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) {
        free(add_vecs); qimat_free(&qim); unmap_file(&mf);
        return -1;
    }

    float *u_tmp = (float *)malloc((size_t)opt->max_k * (size_t)D * sizeof(float));
    float *alpha_tmp = (float *)malloc((size_t)opt->max_k * sizeof(float));
    float *bias_tmp = (float *)malloc((size_t)D * sizeof(float));
    int rc = (u_tmp && alpha_tmp && bias_tmp) ? 0 : -1;
    if (rc != 0) set_err(err, err_cap, "Out of memory allocating bake working buffers.");

    int modified_tensors = 0;
    for (uint32_t i = 0; i < hdr->n_tensors && rc == 0; i++) {
        const VkllmTensor *t = &dir[i];
        const char *tail = NULL;
        int lid = parse_layer_tail(t->name, nl, &tail);

        if (lid >= 0 && tail && bias_target[lid] == 1 && !strcmp(tail, "mlp.down_proj.bias") &&
            t->type == WT_F32 && t->nbytes == (uint64_t)D * 4u) {
            const float *src_b = (const float *)(mf.base + t->offset);
            const float *av = add_vecs + (size_t)lid * (size_t)D;
            for (int j = 0; j < D; j++) bias_tmp[j] = src_b[j] + av[j];
            if (writer_add_blob(&w, t->name, WT_F32, (int)t->ndim, t->shape, bias_tmp, (size_t)D * 4u, err, err_cap) != 0)
                rc = -1;
            else { bias_emitted[lid] = 1; modified_tensors++; }
            continue;
        }
        if (lid >= 0 && tail && bias_target[lid] == 2 && !strcmp(tail, "self_attn.o_proj.bias") &&
            t->type == WT_F32 && t->nbytes == (uint64_t)D * 4u) {
            const float *src_b = (const float *)(mf.base + t->offset);
            const float *av = add_vecs + (size_t)lid * (size_t)D;
            for (int j = 0; j < D; j++) bias_tmp[j] = src_b[j] + av[j];
            if (writer_add_blob(&w, t->name, WT_F32, (int)t->ndim, t->shape, bias_tmp, (size_t)D * 4u, err, err_cap) != 0)
                rc = -1;
            else { bias_emitted[lid] = 1; modified_tensors++; }
            continue;
        }

        int role = 0; /* 1 = attn writer, 2 = mlp writer */
        int n_slices = 1, cols = 0;
        if (lid >= 0 && tail && eff_mode[lid] >= 0) {
            if (!opt->mlp_only && t->ndim == 2 && (int)t->shape[0] == D &&
                (!strcmp(tail, "self_attn.o_proj.weight") ||
                 !strcmp(tail, "linear_attn.out_proj.weight") ||
                 !strcmp(tail, "shortconv.out_proj.weight"))) {
                role = 1; n_slices = 1; cols = (int)t->shape[1];
            } else if (!opt->attn_only && t->ndim == 2 && (int)t->shape[0] == D &&
                       (!strcmp(tail, "mlp.down_proj.weight") ||
                        !strcmp(tail, "mlp.shared_expert.down_proj.weight") ||
                        !strcmp(tail, "mlp.latent_out.weight"))) {
                role = 2; n_slices = 1; cols = (int)t->shape[1];
            } else if (!opt->attn_only && t->ndim == 3 && (int)t->shape[1] == D &&
                       (!strcmp(tail, "mlp.experts.down_proj") ||
                        !strcmp(tail, "mlp.experts.cold_down_proj"))) {
                role = 2; n_slices = (int)t->shape[0]; cols = (int)t->shape[2];
            }
        }

        if (role != 0) {
            if ((int)t->type == WT_EXL3) {
                set_err(err, err_cap, "WT_EXL3 trellis tensor '%s' cannot be modified in place; abliterate/bake from Q4/KF4/Q8/safetensors first.", t->name);
                rc = -1;
                break;
            }
            const float *norm_w = (role == 1) ? pa_w[lid] : pf_w[lid];
            int K = opt->k_per_layer[lid];
            if (K > opt->max_k) K = opt->max_k;
            int ke = bake_prepare_layer_dirs(
                opt->dirs + (size_t)lid * (size_t)opt->max_k * (size_t)D,
                opt->scales + (size_t)lid * (size_t)opt->max_k,
                K, D, norm_w, eff_mode[lid], u_tmp, alpha_tmp);
            if (ke > 0) {
                int do_rp = weight_is_rp((int)t->type) && opt->repack;
                uint64_t start_off = 0;
                if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0 ||
                    bake_stream_matrix(&w, mf.base + t->offset, (int)t->type, n_slices, D, cols,
                                       u_tmp, alpha_tmp, ke, do_rp, &qim, lid, max_threads, err, err_cap) != 0) {
                    rc = -1;
                } else {
                    uint32_t out_qt = (uint32_t)(do_rp ? (int)t->type : weight_rp_base((int)t->type));
                    if (writer_add_dir(&w, t->name, out_qt, (int)t->ndim, t->shape, start_off, w.end - start_off) != 0) {
                        set_err(err, err_cap, "Out of memory recording baked tensor '%s'.", t->name);
                        rc = -1;
                    } else {
                        modified_tensors++;
                    }
                }
                if (!opt->quiet && rc == 0) {
                    fprintf(stderr, "\rbake: %u/%u tensors (%d modified, %.2f GB)   ",
                            i + 1, hdr->n_tensors, modified_tensors, (double)w.end / 1e9);
                    fflush(stderr);
                }
                continue;
            }
        }

        if (writer_add_blob(&w, t->name, t->type, (int)t->ndim, t->shape,
                            mf.base + t->offset, (size_t)t->nbytes, err, err_cap) != 0) {
            rc = -1;
        }
    }

    for (int l = 0; l < nl && rc == 0; l++) {
        if (bias_target[l] == 0 || bias_emitted[l]) continue;
        char bname[160];
        snprintf(bname, sizeof bname, "layers.%d.%s", l,
                 bias_target[l] == 1 ? "mlp.down_proj.bias" : "self_attn.o_proj.bias");
        uint64_t sh[4] = { (uint64_t)D, 0, 0, 0 };
        const float *av = add_vecs + (size_t)l * (size_t)D;
        if (writer_add_blob(&w, bname, WT_F32, 1, sh, av, (size_t)D * 4u, err, err_cap) != 0)
            rc = -1;
        else
            modified_tensors++;
    }

    if (rc == 0) {
        ModelCfg mc;
        memset(&mc, 0, sizeof mc);
        memcpy(mc.cfg, hdr->cfg, sizeof mc.cfg);
        mc.rms_eps = hdr->rms_eps;
        mc.rope_theta = hdr->rope_theta;
        memcpy(mc.layer_types, hdr->layer_types, sizeof mc.layer_types);
        ByteBuf tok = { (uint8_t *)(mf.base + hdr->tok_offset), (size_t)hdr->tok_size, (size_t)hdr->tok_size };
        rc = writer_finish(&w, opt->out_path, &mc, &tok, err, err_cap);
    }
    if (rc != 0) writer_abort(&w);
    if (opt->out_modified_tensors) *opt->out_modified_tensors = modified_tensors;
    if (opt->out_bias_layers) *opt->out_bias_layers = bias_layers;
    if (opt->out_matrix_layers) *opt->out_matrix_layers = matrix_layers;

    free(u_tmp); free(alpha_tmp); free(bias_tmp); free(add_vecs);
    qimat_free(&qim);
    unmap_file(&mf);
    return rc;
}

/* ============================================================================
 * Wave ML2: Streaming Low-RAM LoRA Merging (vkllm_merge_lora_vklm)
 * ============================================================================ */

typedef struct {
    const VkllmLoraModule *mod;
    float user_scale;
} MergeLoraHit;

typedef struct {
    const uint8_t *src_base;
    int src_qtype, dst_qtype, do_repack;
    int64_t row_off, n_rows;
    int cols, rows_per_slice, is_3d, max_threads;
    size_t src_rb, dst_rb;
    uint8_t *dst_buf;
    float *thread_f32;
    uint8_t *thread_unrp;
    uint8_t *thread_tmp4;
    const MergeLoraHit *hits;
    int n_hits;
    const QimatData *qim;
    int lid, is_ex_gu, is_ex_dn;
    int rows_per_task;
} MergeLoraCtx;

static void merge_lora_apply_row(const MergeLoraCtx *c, int64_t global_row, float *fbuf) {
    int slice_e = c->is_3d ? (int)(global_row / (int64_t)c->rows_per_slice) : -1;
    int local_r = c->is_3d ? (int)(global_row % (int64_t)c->rows_per_slice) : (int)global_row;
    for (int h = 0; h < c->n_hits; h++) {
        const VkllmLoraModule *m = c->hits[h].mod;
        float usc = c->hits[h].user_scale;
        if (fabsf(usc) <= 1e-8f) continue;
        if (c->is_3d && m->expert >= 0 && m->expert != slice_e) continue;
        int mr = local_r;
        if (m->row_sub == 1) {
            if (local_r >= m->rows) continue;
        } else if (m->row_sub == 2) {
            if (local_r < m->rows || local_r >= 2 * m->rows) continue;
            mr = local_r - m->rows;
        } else if (mr < 0 || mr >= m->rows) {
            continue;
        }
        const float *brow = m->B + (size_t)mr * (size_t)m->rank;
        for (int k = 0; k < m->rank; k++) {
            float bk = usc * brow[k];
            if (bk == 0.0f) continue;
            const float *arow = m->A + (size_t)k * (size_t)c->cols;
            for (int col = 0; col < c->cols; col++)
                fbuf[col] += bk * arow[col];
        }
    }
}

static void merge_lora_worker(void *vctx, int task, int thread) {
    const MergeLoraCtx *c = (const MergeLoraCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *unrp = c->thread_unrp + (size_t)tid * c->src_rb;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;
    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                int64_t gr = c->row_off + r + i;
                conv_dequant_vklm_row(c->src_qtype, c->src_base, gr, c->cols, unrp, fbuf);
                merge_lora_apply_row(c, gr, fbuf);
                quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, NULL, tmp4 + (size_t)i * c->dst_rb);
            }
            weight_repack_tile(c->dst_qtype, tmp4, c->cols, c->dst_buf + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            int64_t gr = c->row_off + r;
            conv_dequant_vklm_row(c->src_qtype, c->src_base, gr, c->cols, unrp, fbuf);
            merge_lora_apply_row(c, gr, fbuf);
            quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, NULL, c->dst_buf + (size_t)r * c->dst_rb);
        }
    }
}

static uint32_t merge_lora_tensor_had_bit(const char *tail) {
    if (!tail) return 0u;
    if (!strcmp(tail, "self_attn.q_proj.weight") || !strcmp(tail, "self_attn.k_proj.weight") ||
        !strcmp(tail, "self_attn.v_proj.weight") || !strcmp(tail, "self_attn.gate_proj.weight"))
        return HAD_BIT_ATTN_IN;
    if (!strcmp(tail, "self_attn.o_proj.weight") || !strcmp(tail, "linear_attn.out_proj.weight"))
        return HAD_BIT_ATTN_OUT;
    if (!strcmp(tail, "mlp.gate_proj.weight") || !strcmp(tail, "mlp.up_proj.weight"))
        return HAD_BIT_MLP_IN;
    if (!strcmp(tail, "mlp.down_proj.weight")) return HAD_BIT_MLP_DOWN;
    if (!strcmp(tail, "mlp.experts.gate_up_proj")) return HAD_BIT_EX_HOT_GU;
    if (!strcmp(tail, "mlp.experts.down_proj")) return HAD_BIT_EX_HOT_DN;
    return 0u;
}

int vkllm_merge_lora_vklm(const MergeLoraOptions *opt, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!opt || !opt->src_path || !opt->out_path || !opt->adapter_specs || opt->n_adapters <= 0) {
        set_err(err, err_cap, "Invalid --merge-lora options.");
        return -1;
    }
    if (bake_same_path(opt->src_path, opt->out_path)) {
        set_err(err, err_cap, "Refusing to overwrite base .vklm in place; choose a distinct -o output path.");
        return -1;
    }
    MappedFile mf;
    if (map_file(opt->src_path, &mf) != 0 || mf.size < sizeof(VkllmHeader)) {
        set_err(err, err_cap, "Cannot open base .vklm file '%s'.", opt->src_path);
        return -1;
    }
    const VkllmHeader *hdr = (const VkllmHeader *)mf.base;
    if ((memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) ||
        hdr->version < 1 || hdr->version > VKLLM_VERSION || hdr->n_tensors == 0 ||
        hdr->dir_offset + (uint64_t)hdr->n_tensors * sizeof(VkllmTensor) > mf.size ||
        hdr->tok_offset + hdr->tok_size > mf.size) {
        unmap_file(&mf);
        set_err(err, err_cap, "Unsupported or malformed .vklm header in '%s'.", opt->src_path);
        return -1;
    }
    const VkllmTensor *dir = (const VkllmTensor *)(mf.base + hdr->dir_offset);
    int nl = hdr->cfg[C_LAYERS];
    int max_threads = opt->threads > 0 ? opt->threads : pool_size();
    if (max_threads < 1) max_threads = 1;

    VkllmLoraAdapter *ads = (VkllmLoraAdapter *)calloc((size_t)opt->n_adapters, sizeof(VkllmLoraAdapter));
    if (!ads) { unmap_file(&mf); set_err(err, err_cap, "Out of memory."); return -1; }
    for (int a = 0; a < opt->n_adapters; a++) {
        char apath[1024];
        float usc = 1.0f;
        vkllm_lora_parse_spec(opt->adapter_specs[a], apath, sizeof apath, &usc, 1.0f);
        if (vkllm_lora_load(apath, usc, &ads[a], err, err_cap) != 0) {
            for (int k = 0; k < a; k++) vkllm_lora_free(&ads[k]);
            free(ads); unmap_file(&mf);
            return -1;
        }
    }

    /* Check if base .vklm has hadamard.map and pre-rotate matching A rows once so (W + B*A)*H^T = W*H^T + B*(A*H^T). */
    const VkllmTensor *hm_t = vklm_dir_find(dir, hdr->n_tensors, "hadamard.map");
    const int64_t *hm = (hm_t && hm_t->type == WT_I64 && hm_t->nbytes >= (uint64_t)nl * 3u * 8u)
                      ? (const int64_t *)(mf.base + hm_t->offset) : NULL;
    if (hm) {
        for (int a = 0; a < opt->n_adapters; a++) {
            for (int i = 0; i < ads[a].n_mods; i++) {
                VkllmLoraModule *m = &ads[a].mods[i];
                const char *tail = NULL;
                int lid = parse_layer_tail(m->target_name, nl < 256 ? nl : 256, &tail);
                if (lid < 0 || !tail) continue;
                uint32_t hbit = merge_lora_tensor_had_bit(tail);
                uint32_t mask = (uint32_t)hm[lid * 3 + 0];
                int hb = (int)hm[lid * 3 + 1];
                uint32_t seed = (uint32_t)hm[lid * 3 + 2];
                if (hbit && (mask & hbit) && hb > 0 && (m->cols % hb) == 0) {
                    uint32_t rseed = had_role_seed(seed, lid, hbit);
                    for (int k = 0; k < m->rank; k++)
                        had_transform_row(m->A + (size_t)k * (size_t)m->cols, m->cols, hb, rseed);
                }
            }
        }
    }

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) {
        for (int a = 0; a < opt->n_adapters; a++) vkllm_lora_free(&ads[a]);
        free(ads); unmap_file(&mf);
        return -1;
    }

    int rc = 0, mod_tensors = 0, matched_mods = 0;
    MergeLoraHit *hits = NULL;
    int cap_hits = 0;

    for (uint32_t i = 0; i < hdr->n_tensors && rc == 0; i++) {
        const VkllmTensor *t = &dir[i];
        int nh = 0;
        if (t->ndim == 2 || t->ndim == 3) {
            int cols = (int)t->shape[t->ndim - 1];
            int rows_per_slice = (t->ndim == 3) ? (int)t->shape[1] : (int)t->shape[0];
            for (int a = 0; a < opt->n_adapters; a++) {
                for (int k = 0; k < ads[a].n_mods; k++) {
                    const VkllmLoraModule *m = &ads[a].mods[k];
                    if (strcmp(m->target_name, t->name) != 0) continue;
                    if (m->cols != cols) continue;
                    int expect_rows = (m->row_sub == 1 || m->row_sub == 2) ? (rows_per_slice / 2) : rows_per_slice;
                    if (m->rows != expect_rows) continue;
                    if (nh == cap_hits) {
                        int nc = cap_hits ? cap_hits * 2 : 16;
                        MergeLoraHit *nhits = (MergeLoraHit *)realloc(hits, (size_t)nc * sizeof(MergeLoraHit));
                        if (!nhits) { rc = -1; break; }
                        hits = nhits; cap_hits = nc;
                    }
                    hits[nh++] = (MergeLoraHit){ m, ads[a].user_scale };
                }
            }
        }
        if (rc != 0) { set_err(err, err_cap, "Out of memory collecting LoRA hits."); break; }

        if (nh == 0) {
            if (writer_add_blob(&w, t->name, t->type, (int)t->ndim, t->shape,
                                mf.base + t->offset, (size_t)t->nbytes, err, err_cap) != 0) rc = -1;
            continue;
        }
        if ((int)t->type == WT_EXL3) {
            set_err(err, err_cap, "Cannot merge LoRA directly into WT_EXL3 tensor '%s'; merge into Q4/KF4/Q8 first.", t->name);
            rc = -1; break;
        }

        int dst_q = weight_rp_base((int)t->type);
        int cols = (int)t->shape[t->ndim - 1];
        int rows_per_slice = (t->ndim == 3) ? (int)t->shape[1] : (int)t->shape[0];
        int64_t total_rows = (t->ndim == 3) ? ((int64_t)t->shape[0] * (int64_t)t->shape[1]) : (int64_t)t->shape[0];
        int do_rp = weight_is_rp((int)t->type) && opt->repack && ((total_rows % 4) == 0) && ((cols % 256) == 0);
        size_t dst_rb = weight_row_bytes(dst_q, cols);
        if (!dst_rb) { set_err(err, err_cap, "Unsupported tensor type %u for '%s'.", t->type, t->name); rc = -1; break; }

        int64_t chunk_rows = 256;
        if (chunk_rows > total_rows) chunk_rows = total_rows;
        if (do_rp && chunk_rows >= 4) chunk_rows = (chunk_rows / 4) * 4;

        uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
        float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
        uint8_t *thread_unrp = (uint8_t *)malloc((size_t)max_threads * dst_rb);
        uint8_t *thread_tmp4 = do_rp ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
        if (!dst_buf || !thread_f32 || !thread_unrp || (do_rp && !thread_tmp4)) {
            free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
            set_err(err, err_cap, "Out of memory allocating merge-lora stream buffers.");
            rc = -1; break;
        }

        uint64_t start_off = 0;
        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) rc = -1;
        int rpt = do_rp ? 4 : 16;
        for (int64_t r0 = 0; r0 < total_rows && rc == 0; r0 += chunk_rows) {
            int64_t nr = total_rows - r0;
            if (nr > chunk_rows) nr = chunk_rows;
            MergeLoraCtx ctx = {
                mf.base + t->offset, (int)t->type, dst_q, do_rp, r0, nr,
                cols, rows_per_slice, t->ndim == 3, max_threads,
                dst_rb, dst_rb, dst_buf, thread_f32, thread_unrp, thread_tmp4,
                hits, nh, NULL, -1, 0, 0, rpt
            };
            int ntasks = (int)((nr + rpt - 1) / rpt);
            if (max_threads > 1 && ntasks > 1) pool_run(merge_lora_worker, &ctx, ntasks);
            else for (int tt = 0; tt < ntasks; tt++) merge_lora_worker(&ctx, tt, 0);
            if (writer_write_chunk(&w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) rc = -1;
        }
        free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);

        if (rc == 0) {
            uint32_t out_qt = (uint32_t)(do_rp ? (int)t->type : dst_q);
            if (writer_add_dir(&w, t->name, out_qt, (int)t->ndim, t->shape, start_off, w.end - start_off) != 0) {
                set_err(err, err_cap, "Out of memory recording merged tensor '%s'.", t->name);
                rc = -1;
            } else {
                mod_tensors++;
                matched_mods += nh;
            }
        }
        if (!opt->quiet && rc == 0) {
            fprintf(stderr, "\rmerge-lora: %u/%u tensors (%d merged, %.2f GB)   ",
                    i + 1, hdr->n_tensors, mod_tensors, (double)w.end / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0 && mod_tensors == 0) {
        set_err(err, err_cap, "No LoRA adapter tensors matched any tensor name and shape in '%s'.", opt->src_path);
        rc = -1;
    }
    if (rc == 0) {
        ModelCfg mc;
        memset(&mc, 0, sizeof mc);
        memcpy(mc.cfg, hdr->cfg, sizeof mc.cfg);
        mc.rms_eps = hdr->rms_eps;
        mc.rope_theta = hdr->rope_theta;
        memcpy(mc.layer_types, hdr->layer_types, sizeof mc.layer_types);
        ByteBuf tok = { (uint8_t *)(mf.base + hdr->tok_offset), (size_t)hdr->tok_size, (size_t)hdr->tok_size };
        rc = writer_finish(&w, opt->out_path, &mc, &tok, err, err_cap);
    }
    if (rc != 0) writer_abort(&w);
    if (opt->out_modified_tensors) *opt->out_modified_tensors = mod_tensors;
    if (opt->out_matched_modules) *opt->out_matched_modules = matched_mods;

    free(hits);
    for (int a = 0; a < opt->n_adapters; a++) vkllm_lora_free(&ads[a]);
    free(ads);
    unmap_file(&mf);
    return rc;
}

/* ============================================================================
 * Wave ML3: Streaming C23 Model Merging / "Franken-Models" (--merge)
 * ============================================================================ */

#define MERGE_MAX_SOURCES 32

static uint64_t merge_fnv1a64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    if (!s) return h;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline float merge_dare_uniform01(uint64_t seed, uint64_t thash, uint32_t midx, uint64_t eidx) {
    uint64_t z = seed ^ (thash * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)midx * 0xBF58476D1CE4E5B9ULL);
    z += eidx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

static float merge_quickselect_f32(float *a, size_t n, size_t k) {
    if (n == 0) return 0.0f;
    if (k >= n) k = n - 1;
    size_t lo = 0, hi = n - 1;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        float p0 = a[lo], p1 = a[mid], p2 = a[hi];
        /* Median-of-three pivot */
        size_t piv_i = (p0 < p1) ? ((p1 < p2) ? mid : ((p0 < p2) ? hi : lo))
                                 : ((p0 < p2) ? lo  : ((p1 < p2) ? hi : mid));
        float piv = a[piv_i];
        a[piv_i] = a[hi]; a[hi] = piv;
        size_t lt = lo, gt = hi, i = lo;
        while (i <= gt) {
            if (a[i] < piv) {
                float tmp = a[lt]; a[lt] = a[i]; a[i] = tmp;
                lt++; i++;
            } else if (a[i] > piv) {
                float tmp = a[i]; a[i] = a[gt]; a[gt] = tmp;
                if (gt == 0) break;
                gt--;
            } else {
                i++;
            }
        }
        if (k < lt) {
            if (lt == 0) break;
            hi = lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return piv;
        }
    }
    return a[lo];
}

typedef struct {
    char path[1024];
    int is_vklm;
    /* .vklm fields */
    MappedFile mf;
    const VkllmHeader *hdr;
    const VkllmTensor *dir;
    const int64_t *hm;     /* optional hadamard.map [nl * 3] */
    int nl;
    /* .safetensors directory fields */
    StIndex st;
    char **st_vklm_names;  /* [st.n_tensors] mapped canonical .vklm names */
    ModelCfg st_mc;
} MergeSource;

static void merge_source_close(MergeSource *s) {
    if (!s) return;
    if (s->is_vklm) {
        unmap_file(&s->mf);
    } else {
        if (s->st_vklm_names) {
            for (int i = 0; i < s->st.n_tensors; i++) free(s->st_vklm_names[i]);
            free(s->st_vklm_names);
        }
        st_index_free(&s->st);
    }
    memset(s, 0, sizeof *s);
}

static int merge_path_is_vklm(const char *path) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    char magic[8] = {0};
    size_t nr = fread(magic, 1, 8, f);
    fclose(f);
    return nr == 8 && (memcmp(magic, VKLLM_MAGIC, 8) == 0 || memcmp(magic, Q4PC_MAGIC, 8) == 0);
}

static int merge_source_open(MergeSource *s, const char *path, const VkllmHeader *anchor_hdr, char *err, size_t err_cap) {
    memset(s, 0, sizeof *s);
    snprintf(s->path, sizeof s->path, "%s", path);
    if (merge_path_is_vklm(path)) {
        if (map_file(path, &s->mf) != 0 || s->mf.size < sizeof(VkllmHeader)) {
            set_err(err, err_cap, "Cannot open .vklm file '%s'.", path);
            return -1;
        }
        s->hdr = (const VkllmHeader *)s->mf.base;
        if ((memcmp(s->hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(s->hdr->magic, Q4PC_MAGIC, 8) != 0) ||
            s->hdr->version < 1 || s->hdr->version > VKLLM_VERSION || s->hdr->n_tensors == 0 ||
            s->hdr->dir_offset + (uint64_t)s->hdr->n_tensors * sizeof(VkllmTensor) > s->mf.size ||
            s->hdr->tok_offset + s->hdr->tok_size > s->mf.size) {
            unmap_file(&s->mf);
            set_err(err, err_cap, "Unsupported or malformed .vklm header in '%s'.", path);
            return -1;
        }
        s->dir = (const VkllmTensor *)(s->mf.base + s->hdr->dir_offset);
        if (vklm_dir_find(s->dir, s->hdr->n_tensors, "moe.slim_map") != NULL) {
            unmap_file(&s->mf);
            set_err(err, err_cap, "Cannot merge split-tier --slim-moe .vklm '%s'; merge full models first, then run --slim-moe.", path);
            return -1;
        }
        s->nl = s->hdr->cfg[C_LAYERS];
        const VkllmTensor *hmt = vklm_dir_find(s->dir, s->hdr->n_tensors, "hadamard.map");
        if (hmt && hmt->type == WT_I64 && hmt->nbytes >= (uint64_t)s->nl * 3u * 8u)
            s->hm = (const int64_t *)(s->mf.base + hmt->offset);
        s->is_vklm = 1;
        return 0;
    }
    if (!anchor_hdr) {
        set_err(err, err_cap, "Anchor model '%s' must be a .vklm checkpoint (run vkllm --convert first).", path);
        return -1;
    }
    if (st_load_dir(&s->st, path, err, err_cap) != 0) return -1;
    memset(&s->st_mc, 0, sizeof s->st_mc);
    memcpy(s->st_mc.cfg, anchor_hdr->cfg, sizeof s->st_mc.cfg);
    int gflags = anchor_hdr->cfg[C_G_FLAGS];
    s->st_mc.is_gemma = (gflags & 2) != 0;
    s->st_mc.is_si = (gflags & 8) != 0;
    s->st_mc.is_muse = (gflags & GFLAG_MUSE) != 0;
    s->nl = anchor_hdr->cfg[C_LAYERS];
    s->st_vklm_names = (char **)calloc((size_t)(s->st.n_tensors > 0 ? s->st.n_tensors : 1), sizeof(char *));
    if (!s->st_vklm_names) {
        st_index_free(&s->st);
        set_err(err, err_cap, "Out of memory mapping safetensors names for '%s'.", path);
        return -1;
    }
    for (int i = 0; i < s->st.n_tensors; i++) {
        char mapped[160];
        map_tensor_name(&s->st_mc, s->st.tensors[i].norm_name, mapped, sizeof mapped);
        s->st_vklm_names[i] = xstrdup(mapped);
    }
    s->is_vklm = 0;
    return 0;
}

static int merge_find_or_open_source(MergeSource *srcs, int *n_srcs, const char *path,
                                     const VkllmHeader *anchor_hdr, char *err, size_t err_cap) {
    for (int i = 0; i < *n_srcs; i++) {
        if (bake_same_path(srcs[i].path, path)) return i;
    }
    if (*n_srcs >= MERGE_MAX_SOURCES) {
        set_err(err, err_cap, "Too many distinct input models (max %d).", MERGE_MAX_SOURCES);
        return -1;
    }
    if (merge_source_open(&srcs[*n_srcs], path, anchor_hdr, err, err_cap) != 0) return -1;
    return (*n_srcs)++;
}

static const StTensor *merge_st_find(const MergeSource *s, const char *vklm_name) {
    if (!s || s->is_vklm || !s->st_vklm_names) return NULL;
    for (int i = 0; i < s->st.n_tensors; i++) {
        if (s->st_vklm_names[i] && !strcmp(s->st_vklm_names[i], vklm_name))
            return &s->st.tensors[i];
    }
    return NULL;
}

static int merge_source_has_hadamard_on(const MergeSource *s, const char *tname, int *out_hb, uint32_t *out_rseed) {
    if (out_hb) *out_hb = 0;
    if (out_rseed) *out_rseed = 0;
    if (!s || !s->is_vklm || !s->hm || !tname) return 0;
    const char *tail = NULL;
    int lid = parse_layer_tail(tname, s->nl < 256 ? s->nl : 256, &tail);
    if (lid < 0 || !tail) return 0;
    uint32_t hbit = merge_lora_tensor_had_bit(tail);
    if (!hbit) return 0;
    uint32_t mask = (uint32_t)s->hm[lid * 3 + 0];
    int hb = (int)s->hm[lid * 3 + 1];
    uint32_t seed = (uint32_t)s->hm[lid * 3 + 2];
    if ((mask & hbit) && had_valid_block(hb)) {
        if (out_hb) *out_hb = hb;
        if (out_rseed) *out_rseed = had_role_seed(seed, lid, hbit);
        return 1;
    }
    return 0;
}

static int merge_source_read_row(const MergeSource *s, const char *tname, int ndim, const uint64_t shape[4],
                                 int64_t row_idx, int cols, uint8_t *unrp_tmp, float *out_f32) {
    if (s->is_vklm) {
        const VkllmTensor *t = vklm_dir_find(s->dir, s->hdr->n_tensors, tname);
        if (!t) return -1;
        if ((int)t->ndim != ndim) return -1;
        for (int d = 0; d < ndim; d++) if (t->shape[d] != shape[d]) return -1;
        conv_dequant_vklm_row((int)t->type, s->mf.base + t->offset, row_idx, cols, unrp_tmp, out_f32);
        int hb = 0; uint32_t rseed = 0;
        if (merge_source_has_hadamard_on(s, tname, &hb, &rseed) && (cols % hb) == 0)
            had_inverse_row(out_f32, cols, hb, rseed);
        return 0;
    }
    int norm_shift = needs_norm_shift(&s->st_mc, tname);
    const StTensor *st = merge_st_find(s, tname);
    if (st) {
        if (st->ndim == ndim) {
            int ok = 1;
            for (int d = 0; d < ndim; d++) if (st->shape[d] != shape[d]) { ok = 0; break; }
            if (ok) {
                decode_row_to_f32(st->data + (size_t)row_idx * (size_t)cols * st->elem_size,
                                  st->dtype, cols, out_f32, norm_shift);
                return 0;
            }
        }
    }
    /* Fallback for HF per-expert 2D tensors mapped into 3D MoE tensors */
    if (ndim == 3) {
        const char *tail = NULL;
        int lid = parse_layer_tail(tname, 256, &tail);
        if (lid >= 0 && tail) {
            int64_t rps = (int64_t)shape[1];
            int e = (int)(row_idx / rps);
            int lr = (int)(row_idx % rps);
            char ename[160];
            if (!strcmp(tail, "mlp.experts.gate_up_proj")) {
                int half = (int)(rps / 2);
                if (lr < half) {
                    snprintf(ename, sizeof ename, "layers.%d.mlp.experts.%d.gate_proj.weight", lid, e);
                    const StTensor *te = merge_st_find(s, ename);
                    if (te && te->ndim == 2 && (int)te->shape[0] == half && (int)te->shape[1] == cols) {
                        decode_row_to_f32(te->data + (size_t)lr * (size_t)cols * te->elem_size, te->dtype, cols, out_f32, 0);
                        return 0;
                    }
                } else {
                    snprintf(ename, sizeof ename, "layers.%d.mlp.experts.%d.up_proj.weight", lid, e);
                    const StTensor *te = merge_st_find(s, ename);
                    if (te && te->ndim == 2 && (int)te->shape[0] == half && (int)te->shape[1] == cols) {
                        decode_row_to_f32(te->data + (size_t)(lr - half) * (size_t)cols * te->elem_size, te->dtype, cols, out_f32, 0);
                        return 0;
                    }
                }
            } else if (!strcmp(tail, "mlp.experts.down_proj")) {
                snprintf(ename, sizeof ename, "layers.%d.mlp.experts.%d.down_proj.weight", lid, e);
                const StTensor *te = merge_st_find(s, ename);
                if (te && te->ndim == 2 && (int)te->shape[0] == (int)rps && (int)te->shape[1] == cols) {
                    decode_row_to_f32(te->data + (size_t)lr * (size_t)cols * te->elem_size, te->dtype, cols, out_f32, 0);
                    return 0;
                }
            }
        }
    }
    return -1;
}

static float merge_resolve_slerp_t(const MergeModelsOptions *opt, const char *out_name, int out_layer, int out_nl) {
    float t = opt->t;
    if (out_layer >= 0 && opt->t_curve && opt->n_t_curve >= 2) {
        float u = (out_nl > 1) ? ((float)out_layer / (float)(out_nl - 1)) : 0.0f;
        if (u < 0.0f) u = 0.0f;
        if (u > 1.0f) u = 1.0f;
        float pos = u * (float)(opt->n_t_curve - 1);
        int i0 = (int)pos;
        if (i0 >= opt->n_t_curve - 1) i0 = opt->n_t_curve - 2;
        float frac = pos - (float)i0;
        t = opt->t_curve[i0] * (1.0f - frac) + opt->t_curve[i0 + 1] * frac;
    } else if (out_layer < 0 && opt->t_curve && opt->n_t_curve >= 2 && opt->t < 0.0f) {
        t = 0.5f * (opt->t_curve[0] + opt->t_curve[opt->n_t_curve - 1]);
    }
    for (int i = 0; i < opt->n_overrides; i++) {
        if (opt->overrides[i].filter && opt->overrides[i].filter[0] && strstr(out_name, opt->overrides[i].filter))
            t = opt->overrides[i].t;
    }
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t;
}

static void merge_slerp_row(const float *a, const float *b, int cols, float t, float *out) {
    if (t <= 1e-7f) { memcpy(out, a, (size_t)cols * 4u); return; }
    if (t >= 1.0f - 1e-7f) { memcpy(out, b, (size_t)cols * 4u); return; }
    double na2 = 0.0, nb2 = 0.0, ab = 0.0;
    for (int c = 0; c < cols; c++) {
        double av = (double)a[c], bv = (double)b[c];
        na2 += av * av; nb2 += bv * bv; ab += av * bv;
    }
    double na = sqrt(na2), nb = sqrt(nb2);
    if (na < 1e-12 || nb < 1e-12) {
        double omt = 1.0 - (double)t;
        for (int c = 0; c < cols; c++) out[c] = (float)(omt * (double)a[c] + (double)t * (double)b[c]);
        return;
    }
    double dot = ab / (na * nb);
    if (dot > 1.0) dot = 1.0;
    if (dot < -1.0) dot = -1.0;
    if (fabs(dot) > 0.9995) {
        double omt = 1.0 - (double)t;
        for (int c = 0; c < cols; c++) out[c] = (float)(omt * (double)a[c] + (double)t * (double)b[c]);
        return;
    }
    double theta = acos(dot);
    double sin_th = sin(theta);
    double ca = sin((1.0 - (double)t) * theta) / sin_th;
    double cb = sin((double)t * theta) / sin_th;
    double mag = (1.0 - (double)t) * na + (double)t * nb;
    double sa = mag * ca / na;
    double sb = mag * cb / nb;
    for (int c = 0; c < cols; c++)
        out[c] = (float)(sa * (double)a[c] + sb * (double)b[c]);
}

static int merge_is_residual_writer_tail(const char *tail) {
    if (!tail) return 0;
    return !strcmp(tail, "self_attn.o_proj.weight") ||
           !strcmp(tail, "linear_attn.out_proj.weight") ||
           !strcmp(tail, "shortconv.out_proj.weight") ||
           !strcmp(tail, "mlp.down_proj.weight") ||
           !strcmp(tail, "mlp.experts.down_proj") ||
           !strcmp(tail, "mlp.shared_expert.down_proj.weight");
}

static const char *merge_method_name(int method) {
    switch (method) {
    case MERGE_METHOD_LINEAR:      return "linear";
    case MERGE_METHOD_SLERP:       return "slerp";
    case MERGE_METHOD_TASK_ARITH:  return "task_arithmetic";
    case MERGE_METHOD_TIES:        return "ties";
    case MERGE_METHOD_DARE_TIES:   return "dare_ties";
    case MERGE_METHOD_DARE_LINEAR: return "dare_linear";
    case MERGE_METHOD_PASSTHROUGH: return "passthrough";
    default:                       return "unknown";
    }
}

typedef struct {
    const MergeSource *srcs;
    int base_idx;
    const int *model_idx;
    const float *weights;
    int n_models;
    int method;
    float slerp_t;
    float lambda;
    float slice_scale;
    const char *src_tname;
    int ndim;
    uint64_t shape[4];
    int64_t row_off, n_rows;
    int cols;
    int out_layer;
    const char *out_tail;
    int is_moe_ex; /* 1 = gate_up_proj, 2 = down_proj, 3 = mlp.gate.weight, 4 = e_score_correction_bias */
    int64_t rows_per_ex;
    const MergeExpertSplice *splices;
    const int *splice_src_idx;
    int n_splices;
    int dst_qtype, do_repack;
    int had_block;
    uint32_t had_rseed;
    const QimatData *qim;
    size_t dst_rb, max_src_rb;
    uint8_t *dst_buf;
    float *thread_f32;     /* [max_threads * (n_bufs * cols)] */
    uint8_t *thread_unrp;  /* [max_threads * max_src_rb] */
    uint8_t *thread_tmp4;  /* [max_threads * 4 * dst_rb] */
    int max_threads;
    int rows_per_task;
    volatile int err_flag;
} MergeStreamCtx;

static int merge_find_expert_splice(const MergeStreamCtx *c, int expert_idx, int *out_src_layer, int *out_src_expert, int *out_src_idx) {
    if (!c->splices || c->n_splices <= 0 || c->out_layer < 0 || expert_idx < 0) return 0;
    for (int i = c->n_splices - 1; i >= 0; i--) {
        const MergeExpertSplice *sp = &c->splices[i];
        if (c->out_layer < sp->layer_start || c->out_layer >= sp->layer_end) continue;
        if (sp->dst_expert != expert_idx) continue;
        if ((c->is_moe_ex == 3 || c->is_moe_ex == 4) && !sp->copy_router) continue;
        *out_src_layer = (sp->src_layer >= 0) ? sp->src_layer : c->out_layer;
        *out_src_expert = sp->src_expert;
        *out_src_idx = c->splice_src_idx[i];
        return 1;
    }
    return 0;
}

static int merge_compute_simple_row(const MergeStreamCtx *c, int64_t gr, float *acc, float *tmp_a, float *tmp_b, uint8_t *unrp) {
    /* Check expert splice override for 3D MoE or router row */
    if (c->is_moe_ex == 1 || c->is_moe_ex == 2) {
        int e = (int)(gr / c->rows_per_ex);
        int lr = (int)(gr % c->rows_per_ex);
        int sl = 0, se = 0, si = -1;
        if (merge_find_expert_splice(c, e, &sl, &se, &si)) {
            char sname[160];
            snprintf(sname, sizeof sname, "layers.%d.%s", sl, c->out_tail);
            int64_t srow = (int64_t)se * c->rows_per_ex + (int64_t)lr;
            return merge_source_read_row(&c->srcs[si], sname, c->ndim, c->shape, srow, c->cols, unrp, acc);
        }
    } else if (c->is_moe_ex == 3) {
        int e = (int)gr;
        int sl = 0, se = 0, si = -1;
        if (merge_find_expert_splice(c, e, &sl, &se, &si)) {
            char sname[160];
            snprintf(sname, sizeof sname, "layers.%d.%s", sl, c->out_tail);
            return merge_source_read_row(&c->srcs[si], sname, c->ndim, c->shape, (int64_t)se, c->cols, unrp, acc);
        }
    }

    if (c->method == MERGE_METHOD_PASSTHROUGH) {
        if (merge_source_read_row(&c->srcs[c->model_idx[0]], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, acc) != 0)
            return -1;
        if (c->slice_scale > 0.0f && fabsf(c->slice_scale - 1.0f) > 1e-7f) {
            for (int j = 0; j < c->cols; j++) acc[j] *= c->slice_scale;
        }
    } else if (c->method == MERGE_METHOD_LINEAR) {
        memset(acc, 0, (size_t)c->cols * 4u);
        for (int i = 0; i < c->n_models; i++) {
            float w = c->weights[i];
            if (fabsf(w) <= 1e-9f) continue;
            if (merge_source_read_row(&c->srcs[c->model_idx[i]], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, tmp_a) != 0)
                return -1;
            for (int j = 0; j < c->cols; j++) acc[j] += w * tmp_a[j];
        }
    } else if (c->method == MERGE_METHOD_SLERP) {
        if (merge_source_read_row(&c->srcs[c->model_idx[0]], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, tmp_a) != 0)
            return -1;
        if (merge_source_read_row(&c->srcs[c->model_idx[1]], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, tmp_b) != 0)
            return -1;
        merge_slerp_row(tmp_a, tmp_b, c->cols, c->slerp_t, acc);
    } else if (c->method == MERGE_METHOD_TASK_ARITH) {
        if (merge_source_read_row(&c->srcs[c->base_idx], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, tmp_b) != 0)
            return -1;
        memcpy(acc, tmp_b, (size_t)c->cols * 4u);
        for (int i = 0; i < c->n_models; i++) {
            float w = c->lambda * c->weights[i];
            if (fabsf(w) <= 1e-9f) continue;
            if (merge_source_read_row(&c->srcs[c->model_idx[i]], c->src_tname, c->ndim, c->shape, gr, c->cols, unrp, tmp_a) != 0)
                return -1;
            for (int j = 0; j < c->cols; j++) acc[j] += w * (tmp_a[j] - tmp_b[j]);
        }
    }

    /* Handle 1D router correction bias splices */
    if (c->is_moe_ex == 4 && c->splices && c->n_splices > 0) {
        for (int e = 0; e < c->cols; e++) {
            int sl = 0, se = 0, si = -1;
            if (merge_find_expert_splice(c, e, &sl, &se, &si)) {
                char sname[160];
                snprintf(sname, sizeof sname, "layers.%d.%s", sl, c->out_tail);
                if (merge_source_read_row(&c->srcs[si], sname, c->ndim, c->shape, 0, c->cols, unrp, tmp_a) == 0 && se >= 0 && se < c->cols)
                    acc[e] = tmp_a[se];
            }
        }
    }
    return 0;
}

static void merge_simple_worker(void *vctx, int task, int thread) {
    MergeStreamCtx *c = (MergeStreamCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *acc = c->thread_f32 + (size_t)tid * 3u * (size_t)c->cols;
    float *tmp_a = acc + c->cols;
    float *tmp_b = tmp_a + c->cols;
    uint8_t *unrp = c->thread_unrp + (size_t)tid * c->max_src_rb;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;
    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                if (merge_compute_simple_row(c, c->row_off + r + i, acc, tmp_a, tmp_b, unrp) != 0) {
                    c->err_flag = 1; return;
                }
                if (c->had_block) had_transform_row(acc, c->cols, c->had_block, c->had_rseed);
                quant_row_dispatch_imp(c->dst_qtype, acc, c->cols, NULL, tmp4 + (size_t)i * c->dst_rb);
            }
            weight_repack_tile(c->dst_qtype, tmp4, c->cols, c->dst_buf + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            if (merge_compute_simple_row(c, c->row_off + r, acc, tmp_a, tmp_b, unrp) != 0) {
                c->err_flag = 1; return;
            }
            if (c->had_block) had_transform_row(acc, c->cols, c->had_block, c->had_rseed);
            quant_row_dispatch_imp(c->dst_qtype, acc, c->cols, NULL, c->dst_buf + (size_t)r * c->dst_rb);
        }
    }
}

typedef struct {
    const float *out_f32;
    int cols, dst_qtype, do_repack, had_block;
    uint32_t had_rseed;
    size_t dst_rb;
    uint8_t *dst_buf;
    float *thread_f32;
    uint8_t *thread_tmp4;
    int max_threads;
    int64_t n_rows;
    int rows_per_task;
} MergeQuantBufCtx;

static void merge_quant_buf_worker(void *vctx, int task, int thread) {
    const MergeQuantBufCtx *c = (const MergeQuantBufCtx *)vctx;
    int tid = (thread >= 0 && thread < c->max_threads) ? thread : 0;
    float *fbuf = c->thread_f32 + (size_t)tid * (size_t)c->cols;
    uint8_t *tmp4 = c->thread_tmp4 ? (c->thread_tmp4 + (size_t)tid * 4u * c->dst_rb) : NULL;
    int64_t r0 = (int64_t)task * c->rows_per_task;
    int64_t r1 = r0 + c->rows_per_task;
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (c->do_repack) {
        for (int64_t r = r0; r < r1; r += 4) {
            for (int i = 0; i < 4; i++) {
                const float *src = c->out_f32 + (size_t)(r + i) * (size_t)c->cols;
                if (c->had_block) {
                    memcpy(fbuf, src, (size_t)c->cols * 4u);
                    had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
                    quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, NULL, tmp4 + (size_t)i * c->dst_rb);
                } else {
                    quant_row_dispatch_imp(c->dst_qtype, src, c->cols, NULL, tmp4 + (size_t)i * c->dst_rb);
                }
            }
            weight_repack_tile(c->dst_qtype, tmp4, c->cols, c->dst_buf + (size_t)r * c->dst_rb);
        }
    } else {
        for (int64_t r = r0; r < r1; r++) {
            const float *src = c->out_f32 + (size_t)r * (size_t)c->cols;
            if (c->had_block) {
                memcpy(fbuf, src, (size_t)c->cols * 4u);
                had_transform_row(fbuf, c->cols, c->had_block, c->had_rseed);
                quant_row_dispatch_imp(c->dst_qtype, fbuf, c->cols, NULL, c->dst_buf + (size_t)r * c->dst_rb);
            } else {
                quant_row_dispatch_imp(c->dst_qtype, src, c->cols, NULL, c->dst_buf + (size_t)r * c->dst_rb);
            }
        }
    }
}

static int merge_stream_ties_tensor(VklmWriter *w, const MergeModelsOptions *opt,
                                    const MergeSource *srcs, int base_idx, const int *model_idx,
                                    const float *weights, const float *densities, int n_models, int do_norm,
                                    const char *out_name, const char *src_tname, int ndim, const uint64_t shape[4],
                                    int64_t total_rows, int cols, int dst_q, int do_rp,
                                    int had_block, uint32_t had_rseed,
                                    int out_layer, const char *out_tail, int is_moe_ex, int64_t rows_per_ex,
                                    const MergeExpertSplice *splices, const int *splice_src_idx, int n_splices,
                                    size_t max_src_rb, int max_threads, char *err, size_t err_cap) {
    size_t dst_rb = weight_row_bytes(dst_q, cols);
    if (!dst_rb) { set_err(err, err_cap, "Unsupported output type %d for '%s'.", dst_q, out_name); return -1; }
    int64_t slice_rows = (ndim == 3 && rows_per_ex > 0) ? rows_per_ex : total_rows;
    int64_t max_chunk = (cols > 0) ? ((int64_t)(16 * 1024 * 1024) / (int64_t)cols) : 256;
    if (max_chunk < 256) max_chunk = 256;
    if (do_rp) max_chunk = (max_chunk / 4) * 4;
    if (max_chunk < 4) max_chunk = 4;
    int64_t chunk_rows = slice_rows < max_chunk ? slice_rows : max_chunk;
    if (do_rp && chunk_rows >= 4 && chunk_rows < slice_rows) chunk_rows = (chunk_rows / 4) * 4;

    size_t max_elems = (size_t)chunk_rows * (size_t)cols;
    float *base_buf = (float *)malloc(max_elems * sizeof(float));
    float *out_buf = (float *)malloc(max_elems * sizeof(float));
    float **deltas = (float **)calloc((size_t)n_models, sizeof(float *));
    float *mag_buf = (opt->method == MERGE_METHOD_TIES) ? (float *)malloc(max_elems * sizeof(float)) : NULL;
    uint8_t *unrp = (uint8_t *)malloc(max_src_rb > 0 ? max_src_rb : 64u);
    uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
    float *thread_f32 = (float *)malloc((size_t)max_threads * (size_t)cols * sizeof(float));
    uint8_t *thread_tmp4 = do_rp ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
    int oom = (!base_buf || !out_buf || !deltas || (opt->method == MERGE_METHOD_TIES && !mag_buf) ||
               !unrp || !dst_buf || !thread_f32 || (do_rp && !thread_tmp4));
    for (int i = 0; i < n_models && !oom; i++) {
        deltas[i] = (float *)malloc(max_elems * sizeof(float));
        if (!deltas[i]) oom = 1;
    }
    if (oom) {
        for (int i = 0; i < n_models; i++) free(deltas ? deltas[i] : NULL);
        free(deltas); free(base_buf); free(out_buf); free(mag_buf);
        free(unrp); free(dst_buf); free(thread_f32); free(thread_tmp4);
        set_err(err, err_cap, "Out of memory allocating TIES/DARE chunk buffers for '%s'.", out_name);
        return -1;
    }

    uint64_t thash = merge_fnv1a64(out_name);
    int rc = 0;
    int n_slices = (ndim == 3 && rows_per_ex > 0) ? (int)shape[0] : 1;
    for (int sl_idx = 0; sl_idx < n_slices && rc == 0; sl_idx++) {
        int64_t slice_base_r = (int64_t)sl_idx * slice_rows;
        for (int64_t off = 0; off < slice_rows && rc == 0; off += chunk_rows) {
            int64_t nr = slice_rows - off;
            if (nr > chunk_rows) nr = chunk_rows;
            size_t elems = (size_t)nr * (size_t)cols;

            /* Check if entire MoE expert slice is replaced by an expert_splice */
            int sp_sl = 0, sp_se = 0, sp_si = -1;
            int spliced = 0;
            if ((is_moe_ex == 1 || is_moe_ex == 2) && splices && n_splices > 0 && out_layer >= 0) {
                for (int si = n_splices - 1; si >= 0; si--) {
                    if (out_layer >= splices[si].layer_start && out_layer < splices[si].layer_end &&
                        splices[si].dst_expert == sl_idx) {
                        sp_sl = (splices[si].src_layer >= 0) ? splices[si].src_layer : out_layer;
                        sp_se = splices[si].src_expert;
                        sp_si = splice_src_idx[si];
                        spliced = 1;
                        break;
                    }
                }
            }

            if (spliced) {
                char sname[160];
                snprintf(sname, sizeof sname, "layers.%d.%s", sp_sl, out_tail);
                for (int64_t r = 0; r < nr; r++) {
                    if (merge_source_read_row(&srcs[sp_si], sname, ndim, shape,
                                              (int64_t)sp_se * rows_per_ex + off + r, cols,
                                              unrp, out_buf + (size_t)r * (size_t)cols) != 0) {
                        set_err(err, err_cap, "Failed reading spliced expert tensor '%s'.", sname);
                        rc = -1; break;
                    }
                }
            } else {
                for (int64_t r = 0; r < nr; r++) {
                    if (merge_source_read_row(&srcs[base_idx], src_tname, ndim, shape,
                                              slice_base_r + off + r, cols,
                                              unrp, base_buf + (size_t)r * (size_t)cols) != 0) {
                        set_err(err, err_cap, "Missing base tensor '%s' during TIES/DARE merge.", src_tname);
                        rc = -1; break;
                    }
                }
                for (int i = 0; i < n_models && rc == 0; i++) {
                    float *di = deltas[i];
                    float p = densities[i];
                    if (p <= 0.0f) p = opt->density > 0.0f ? opt->density : 0.5f;
                    if (p > 1.0f) p = 1.0f;
                    for (int64_t r = 0; r < nr; r++) {
                        float *row_d = di + (size_t)r * (size_t)cols;
                        const float *row_b = base_buf + (size_t)r * (size_t)cols;
                        if (merge_source_read_row(&srcs[model_idx[i]], src_tname, ndim, shape,
                                                  slice_base_r + off + r, cols, unrp, row_d) != 0) {
                            set_err(err, err_cap, "Missing tensor '%s' in model '%s'.", src_tname, srcs[model_idx[i]].path);
                            rc = -1; break;
                        }
                        for (int c = 0; c < cols; c++) row_d[c] -= row_b[c];
                    }
                    if (rc != 0) break;
                    if (opt->method == MERGE_METHOD_DARE_TIES || opt->method == MERGE_METHOD_DARE_LINEAR) {
                        if (p < 1.0f) {
                            float inv_p = 1.0f / p;
                            uint64_t gbase = (uint64_t)(slice_base_r + off) * (uint64_t)cols;
                            for (size_t j = 0; j < elems; j++) {
                                if (merge_dare_uniform01(opt->seed, thash, (uint32_t)i, gbase + (uint64_t)j) >= p)
                                    di[j] = 0.0f;
                                else
                                    di[j] *= inv_p;
                            }
                        }
                    } else if (opt->method == MERGE_METHOD_TIES && p < 1.0f && elems > 1) {
                        for (size_t j = 0; j < elems; j++) mag_buf[j] = fabsf(di[j]);
                        size_t keep = (size_t)ceil((double)p * (double)elems);
                        if (keep < 1) keep = 1;
                        if (keep < elems) {
                            size_t drop = elems - keep;
                            float tau = merge_quickselect_f32(mag_buf, elems, drop);
                            for (size_t j = 0; j < elems; j++) {
                                if (fabsf(di[j]) < tau) di[j] = 0.0f;
                            }
                        }
                    }
                }
                if (rc == 0) {
                    if (opt->method == MERGE_METHOD_DARE_LINEAR) {
                        for (size_t j = 0; j < elems; j++) {
                            float acc = 0.0f;
                            for (int i = 0; i < n_models; i++) acc += weights[i] * deltas[i][j];
                            out_buf[j] = base_buf[j] + opt->lambda * acc;
                        }
                    } else {
                        for (size_t j = 0; j < elems; j++) {
                            float mass = 0.0f;
                            for (int i = 0; i < n_models; i++) mass += weights[i] * deltas[i][j];
                            int sgn = (mass >= 0.0f) ? 1 : -1;
                            float acc = 0.0f, wsum = 0.0f;
                            for (int i = 0; i < n_models; i++) {
                                float dv = deltas[i][j];
                                if (dv == 0.0f) continue;
                                int ds = (dv > 0.0f) ? 1 : -1;
                                if (ds == sgn) {
                                    acc += weights[i] * dv;
                                    wsum += fabsf(weights[i]);
                                }
                            }
                            float delta = do_norm ? (wsum > 0.0f ? (acc / wsum) : 0.0f) : acc;
                            out_buf[j] = base_buf[j] + opt->lambda * delta;
                        }
                    }
                }
            }

            if (rc == 0) {
                int rpt = do_rp ? 4 : 16;
                MergeQuantBufCtx qctx = {
                    out_buf, cols, dst_q, do_rp, had_block, had_rseed,
                    dst_rb, dst_buf, thread_f32, thread_tmp4, max_threads, nr, rpt
                };
                int ntasks = (int)((nr + rpt - 1) / rpt);
                if (max_threads > 1 && ntasks > 1) pool_run(merge_quant_buf_worker, &qctx, ntasks);
                else for (int tt = 0; tt < ntasks; tt++) merge_quant_buf_worker(&qctx, tt, 0);
                if (writer_write_chunk(w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) rc = -1;
            }
        }
    }

    for (int i = 0; i < n_models; i++) free(deltas[i]);
    free(deltas); free(base_buf); free(out_buf); free(mag_buf);
    free(unrp); free(dst_buf); free(thread_f32); free(thread_tmp4);
    return rc;
}

typedef struct {
    char out_name[96];
    char src_name[96];
    int anchor_src;     /* index into srcs[] supplying shape/type/passthrough data */
    int out_layer;      /* -1 for non-layer tensors */
    float slice_scale;  /* 1.0 unless passthrough slice scales residual writer */
    const VkllmTensor *ref_t;
} MergeEmitItem;

static int merge_select_dst_qtype(const MergeModelsOptions *opt, const char *out_name, const VkllmTensor *ref_t,
                                  int *out_do_rp) {
    int src_bt = weight_rp_base((int)ref_t->type);
    int is_head = (!strcmp(out_name, "embed_tokens.weight") || !strcmp(out_name, "lm_head.weight"));
    int is_expert = (strstr(out_name, ".mlp.experts.") != NULL);
    int cols = ref_t->ndim > 0 ? (int)ref_t->shape[ref_t->ndim - 1] : 0;

    if (opt->dense_type <= 0 && opt->expert_type <= 0) {
        int do_rp = weight_is_rp((int)ref_t->type) && opt->repack &&
                    is_repack_eligible(out_name, src_bt, (int)ref_t->ndim, ref_t->shape, 1);
        *out_do_rp = do_rp;
        return src_bt;
    }

    int keep_orig = (ref_t->ndim < 2 || src_bt == WT_I64 || src_bt == WT_F16 || is_f32_key(out_name) ||
                     is_scalar_attn_gate(out_name, (int)ref_t->ndim, ref_t->shape) ||
                     starts_with(out_name, "visual.") || strstr(out_name, ".ple.") != NULL ||
                     strstr(out_name, "hyper_connection") != NULL || starts_with(out_name, "mtp."));
    int target_q = is_expert ? opt->expert_type : opt->dense_type;
    if (keep_orig || target_q <= 0) {
        int do_rp = weight_is_rp((int)ref_t->type) && opt->repack &&
                    is_repack_eligible(out_name, src_bt, (int)ref_t->ndim, ref_t->shape, 1);
        *out_do_rp = do_rp;
        return src_bt;
    }
    if ((target_q == WT_Q2A || target_q == WT_Q3) && is_head)
        target_q = (cols % QBLOCK == 0) ? ((cols <= 1024) ? WT_Q8 : WT_Q4) : WT_F32;
    if (target_q == WT_Q2A && !is_expert) {
        if (ends_with(out_name, ".self_attn.k_proj.weight") || ends_with(out_name, ".self_attn.v_proj.weight") ||
            strstr(out_name, ".linear_attn.in_proj") != NULL)
            target_q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
        else if (strstr(out_name, ".self_attn.") != NULL || ends_with(out_name, ".linear_attn.out_proj.weight") ||
                 ends_with(out_name, ".mlp.down_proj.weight") || cols <= 1024)
            target_q = (cols % 256 == 0) ? WT_Q3 : ((cols % QBLOCK == 0) ? WT_Q4 : WT_F32);
    }
    if ((target_q == WT_Q2A || target_q == WT_Q3) && (cols % 256) != 0)
        target_q = (cols % QBLOCK == 0) ? WT_Q4 : WT_F32;
    if (target_q != WT_F32 && (cols % QBLOCK) != 0) target_q = src_bt;

    *out_do_rp = is_repack_eligible(out_name, target_q, (int)ref_t->ndim, ref_t->shape, opt->repack);
    return target_q;
}

int vkllm_merge_models_vklm(const MergeModelsOptions *opt, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!opt || !opt->out_path || !opt->out_path[0]) {
        set_err(err, err_cap, "Invalid --merge options: missing output path.");
        return -1;
    }
    int method = opt->method;
    if (method == MERGE_METHOD_PASSTHROUGH) {
        if (opt->n_slices <= 0 || !opt->slices) {
            set_err(err, err_cap, "Passthrough merge requires at least one layer slice.");
            return -1;
        }
    } else {
        if (opt->n_models <= 0 || !opt->models) {
            set_err(err, err_cap, "Merge method '%s' requires at least one input model.", merge_method_name(method));
            return -1;
        }
        if (method == MERGE_METHOD_SLERP && opt->n_models != 2) {
            set_err(err, err_cap, "SLERP merge requires exactly 2 input models (got %d).", opt->n_models);
            return -1;
        }
        if ((method == MERGE_METHOD_TASK_ARITH || method == MERGE_METHOD_TIES ||
             method == MERGE_METHOD_DARE_TIES || method == MERGE_METHOD_DARE_LINEAR) &&
            (!opt->base_path || !opt->base_path[0])) {
            set_err(err, err_cap, "Merge method '%s' requires a base_model (-b / base_model).", merge_method_name(method));
            return -1;
        }
    }

    MergeSource srcs[MERGE_MAX_SOURCES];
    int n_srcs = 0;
    memset(srcs, 0, sizeof srcs);

    /* Open anchor .vklm first so safetensors secondary sources inherit its header metadata */
    const char *anchor_path = NULL;
    if (opt->base_path && opt->base_path[0] && merge_path_is_vklm(opt->base_path)) anchor_path = opt->base_path;
    else if (method == MERGE_METHOD_PASSTHROUGH) anchor_path = opt->slices[0].path;
    else anchor_path = opt->models[0].path;

    int anchor_idx = merge_find_or_open_source(srcs, &n_srcs, anchor_path, NULL, err, err_cap);
    if (anchor_idx < 0) return -1;
    const VkllmHeader *anchor_hdr = srcs[anchor_idx].hdr;

    int base_idx = -1;
    if (opt->base_path && opt->base_path[0]) {
        base_idx = merge_find_or_open_source(srcs, &n_srcs, opt->base_path, anchor_hdr, err, err_cap);
        if (base_idx < 0) goto fail_srcs;
    }

    int model_idx[MERGE_MAX_SOURCES] = {0};
    float eff_w[MERGE_MAX_SOURCES] = {0};
    float eff_d[MERGE_MAX_SOURCES] = {0};
    int n_models = opt->n_models;
    if (n_models > MERGE_MAX_SOURCES) {
        set_err(err, err_cap, "Too many input models (max %d).", MERGE_MAX_SOURCES);
        goto fail_srcs;
    }
    double wsum_lin = 0.0;
    for (int i = 0; i < n_models; i++) {
        model_idx[i] = merge_find_or_open_source(srcs, &n_srcs, opt->models[i].path, anchor_hdr, err, err_cap);
        if (model_idx[i] < 0) goto fail_srcs;
        eff_w[i] = opt->models[i].weight;
        eff_d[i] = opt->models[i].density > 0.0f ? opt->models[i].density : (opt->density > 0.0f ? opt->density : 0.5f);
        wsum_lin += (double)eff_w[i];
    }
    int do_norm = (opt->normalize >= 0) ? opt->normalize
                : (method == MERGE_METHOD_TIES || method == MERGE_METHOD_DARE_TIES ? 1 : 0);
    if (method == MERGE_METHOD_LINEAR && do_norm && fabs(wsum_lin) > 1e-12) {
        for (int i = 0; i < n_models; i++) eff_w[i] = (float)((double)eff_w[i] / wsum_lin);
    }

    int slice_src_idx[256] = {0};
    if (opt->n_slices > 256) { set_err(err, err_cap, "Too many layer slices (max 256)."); goto fail_srcs; }
    for (int i = 0; i < opt->n_slices; i++) {
        slice_src_idx[i] = merge_find_or_open_source(srcs, &n_srcs, opt->slices[i].path, anchor_hdr, err, err_cap);
        if (slice_src_idx[i] < 0) goto fail_srcs;
        if (!srcs[slice_src_idx[i]].is_vklm) {
            set_err(err, err_cap, "Passthrough slice '%s' must be a .vklm checkpoint.", opt->slices[i].path);
            goto fail_srcs;
        }
    }

    int splice_src_idx[256] = {0};
    if (opt->n_splices > 256) { set_err(err, err_cap, "Too many expert splices (max 256)."); goto fail_srcs; }
    for (int i = 0; i < opt->n_splices; i++) {
        splice_src_idx[i] = merge_find_or_open_source(srcs, &n_srcs, opt->splices[i].path, anchor_hdr, err, err_cap);
        if (splice_src_idx[i] < 0) goto fail_srcs;
    }

    /* Safety guard: refuse in-place overwrite of any input model */
    for (int i = 0; i < n_srcs; i++) {
        if (bake_same_path(opt->out_path, srcs[i].path)) {
            set_err(err, err_cap, "Refusing to overwrite input model '%s' in place; choose a distinct -o path.", srcs[i].path);
            goto fail_srcs;
        }
    }

    /* Architectural compatibility validation across all .vklm inputs */
    for (int i = 0; i < n_srcs; i++) {
        if (!srcs[i].is_vklm) continue;
        const VkllmHeader *h = srcs[i].hdr;
        if (h->cfg[C_FAMILY] != anchor_hdr->cfg[C_FAMILY] ||
            h->cfg[C_HIDDEN] != anchor_hdr->cfg[C_HIDDEN] ||
            h->cfg[C_VOCAB] != anchor_hdr->cfg[C_VOCAB] ||
            h->cfg[C_HEADS] != anchor_hdr->cfg[C_HEADS] ||
            h->cfg[C_KV_HEADS] != anchor_hdr->cfg[C_KV_HEADS] ||
            h->cfg[C_EXPERTS] != anchor_hdr->cfg[C_EXPERTS]) {
            set_err(err, err_cap, "Incompatible model architecture between '%s' and '%s' (family/hidden/vocab/heads/experts mismatch).",
                    srcs[anchor_idx].path, srcs[i].path);
            goto fail_srcs;
        }
        if (method != MERGE_METHOD_PASSTHROUGH && h->cfg[C_LAYERS] != anchor_hdr->cfg[C_LAYERS]) {
            set_err(err, err_cap, "Layer count mismatch (%d vs %d) between '%s' and '%s'; use passthrough slices for Franken-layer stacking.",
                    anchor_hdr->cfg[C_LAYERS], h->cfg[C_LAYERS], srcs[anchor_idx].path, srcs[i].path);
            goto fail_srcs;
        }
    }

    /* Build output header ModelCfg + emission list */
    ModelCfg out_mc;
    memset(&out_mc, 0, sizeof out_mc);
    memcpy(out_mc.cfg, anchor_hdr->cfg, sizeof out_mc.cfg);
    out_mc.rms_eps = anchor_hdr->rms_eps;
    out_mc.rope_theta = anchor_hdr->rope_theta;
    memcpy(out_mc.layer_types, anchor_hdr->layer_types, sizeof out_mc.layer_types);

    MergeEmitItem *items = NULL;
    int n_items = 0, cap_items = 0;
    int out_nl = anchor_hdr->cfg[C_LAYERS];

    if (method == MERGE_METHOD_PASSTHROUGH) {
        int total_l = 0;
        for (int s = 0; s < opt->n_slices; s++) {
            const MergeLayerSlice *sl = &opt->slices[s];
            const MergeSource *ms = &srcs[slice_src_idx[s]];
            if (sl->layer_start < 0 || sl->layer_end <= sl->layer_start || sl->layer_end > ms->nl) {
                set_err(err, err_cap, "Invalid layer_range [%d, %d) for '%s' (has %d layers).",
                        sl->layer_start, sl->layer_end, ms->path, ms->nl);
                free(items); goto fail_srcs;
            }
            if (total_l + (sl->layer_end - sl->layer_start) > 256) {
                set_err(err, err_cap, "Stacked Franken-model exceeds 256 layers.");
                free(items); goto fail_srcs;
            }
            total_l += (sl->layer_end - sl->layer_start);
        }
        out_nl = total_l;
        out_mc.cfg[C_LAYERS] = out_nl;
        memset(out_mc.layer_types, 0, sizeof out_mc.layer_types);

        int head_src = (base_idx >= 0 && srcs[base_idx].is_vklm) ? base_idx : slice_src_idx[0];
        int tail_src = (base_idx >= 0 && srcs[base_idx].is_vklm) ? base_idx : slice_src_idx[opt->n_slices - 1];
        /* 1. Pre-layer tensors (embed_tokens, visual, etc.) */
        for (uint32_t i = 0; i < srcs[head_src].hdr->n_tensors; i++) {
            const VkllmTensor *t = &srcs[head_src].dir[i];
            if (!strcmp(t->name, "hadamard.map") || !strcmp(t->name, "lab.provenance")) continue;
            if (parse_layer_tail(t->name, 256, NULL) >= 0) continue;
            if (!strcmp(t->name, "norm.weight") || !strcmp(t->name, "lm_head.weight") || starts_with(t->name, "mtp.")) continue;
            if (n_items == cap_items) {
                int nc = cap_items ? cap_items * 2 : 512;
                MergeEmitItem *ni = (MergeEmitItem *)realloc(items, (size_t)nc * sizeof(MergeEmitItem));
                if (!ni) { free(items); set_err(err, err_cap, "Out of memory."); goto fail_srcs; }
                items = ni; cap_items = nc;
            }
            MergeEmitItem *it = &items[n_items++];
            snprintf(it->out_name, sizeof it->out_name, "%s", t->name);
            snprintf(it->src_name, sizeof it->src_name, "%s", t->name);
            it->anchor_src = head_src; it->out_layer = -1; it->slice_scale = 1.0f; it->ref_t = t;
        }
        /* 2. Re-indexed layer slices */
        int cur_l = 0;
        for (int s = 0; s < opt->n_slices; s++) {
            const MergeLayerSlice *sl = &opt->slices[s];
            int si = slice_src_idx[s];
            const MergeSource *ms = &srcs[si];
            for (int src_l = sl->layer_start; src_l < sl->layer_end; src_l++, cur_l++) {
                out_mc.layer_types[cur_l] = ms->hdr->layer_types[src_l];
                for (uint32_t i = 0; i < ms->hdr->n_tensors; i++) {
                    const VkllmTensor *t = &ms->dir[i];
                    const char *tail = NULL;
                    int lid = parse_layer_tail(t->name, 256, &tail);
                    if (lid != src_l || !tail) continue;
                    if (n_items == cap_items) {
                        int nc = cap_items ? cap_items * 2 : 512;
                        MergeEmitItem *ni = (MergeEmitItem *)realloc(items, (size_t)nc * sizeof(MergeEmitItem));
                        if (!ni) { free(items); set_err(err, err_cap, "Out of memory."); goto fail_srcs; }
                        items = ni; cap_items = nc;
                    }
                    MergeEmitItem *it = &items[n_items++];
                    snprintf(it->out_name, sizeof it->out_name, "layers.%d.%s", cur_l, tail);
                    snprintf(it->src_name, sizeof it->src_name, "%s", t->name);
                    it->anchor_src = si; it->out_layer = cur_l;
                    it->slice_scale = (sl->scale > 0.0f && merge_is_residual_writer_tail(tail)) ? sl->scale : 1.0f;
                    it->ref_t = t;
                }
            }
        }
        /* 3. Post-layer tensors (norm.weight, lm_head.weight, optional mtp.* if layer count unchanged) */
        int keep_mtp = (out_nl == srcs[tail_src].nl);
        for (uint32_t i = 0; i < srcs[tail_src].hdr->n_tensors; i++) {
            const VkllmTensor *t = &srcs[tail_src].dir[i];
            if (!strcmp(t->name, "hadamard.map") || !strcmp(t->name, "lab.provenance")) continue;
            if (parse_layer_tail(t->name, 256, NULL) >= 0) continue;
            if (!strcmp(t->name, "norm.weight") || !strcmp(t->name, "lm_head.weight") ||
                (keep_mtp && starts_with(t->name, "mtp."))) {
                if (n_items == cap_items) {
                    int nc = cap_items ? cap_items * 2 : 512;
                    MergeEmitItem *ni = (MergeEmitItem *)realloc(items, (size_t)nc * sizeof(MergeEmitItem));
                    if (!ni) { free(items); set_err(err, err_cap, "Out of memory."); goto fail_srcs; }
                    items = ni; cap_items = nc;
                }
                MergeEmitItem *it = &items[n_items++];
                snprintf(it->out_name, sizeof it->out_name, "%s", t->name);
                snprintf(it->src_name, sizeof it->src_name, "%s", t->name);
                it->anchor_src = tail_src; it->out_layer = -1; it->slice_scale = 1.0f; it->ref_t = t;
            }
        }
    } else {
        for (uint32_t i = 0; i < anchor_hdr->n_tensors; i++) {
            const VkllmTensor *t = &srcs[anchor_idx].dir[i];
            if (!strcmp(t->name, "hadamard.map") || !strcmp(t->name, "lab.provenance")) continue;
            if (n_items == cap_items) {
                int nc = cap_items ? cap_items * 2 : 512;
                MergeEmitItem *ni = (MergeEmitItem *)realloc(items, (size_t)nc * sizeof(MergeEmitItem));
                if (!ni) { free(items); set_err(err, err_cap, "Out of memory."); goto fail_srcs; }
                items = ni; cap_items = nc;
            }
            MergeEmitItem *it = &items[n_items++];
            snprintf(it->out_name, sizeof it->out_name, "%s", t->name);
            snprintf(it->src_name, sizeof it->src_name, "%s", t->name);
            it->anchor_src = anchor_idx;
            it->out_layer = parse_layer_tail(t->name, 256, NULL);
            it->slice_scale = 1.0f;
            it->ref_t = t;
        }
    }

    /* Optional output Hadamard masks */
    int hb = opt->hadamard ? (had_valid_block(opt->hadamard_block) ? opt->hadamard_block : HAD_DEFAULT_BLOCK) : 0;
    uint32_t had_masks[256] = {0};
    if (hb > 0) {
        for (int i = 0; i < n_items; i++) {
            const MergeEmitItem *it = &items[i];
            if (it->out_layer < 0 || it->out_layer >= 256 || it->ref_t->ndim < 2) continue;
            int cols = (int)it->ref_t->shape[it->ref_t->ndim - 1];
            if ((cols % hb) != 0) continue;
            const char *tail = NULL;
            if (parse_layer_tail(it->out_name, 256, &tail) >= 0 && tail) {
                uint32_t rbit = merge_lora_tensor_had_bit(tail);
                if (rbit) had_masks[it->out_layer] |= rbit;
            }
        }
    }

    int max_threads = opt->threads > 0 ? opt->threads : pool_size();
    if (max_threads < 1) max_threads = 1;

    VklmWriter w;
    if (writer_open(&w, opt->out_path, 0, err, err_cap) != 0) { free(items); goto fail_srcs; }

    int rc = 0, merged_count = 0, rotated_count = 0;
    for (int idx = 0; idx < n_items && rc == 0; idx++) {
        const MergeEmitItem *it = &items[idx];
        const VkllmTensor *rt = it->ref_t;
        const char *tail = NULL;
        (void)parse_layer_tail(it->out_name, 256, &tail);
        int is_moe_ex = 0;
        if (tail) {
            if (!strcmp(tail, "mlp.experts.gate_up_proj")) is_moe_ex = 1;
            else if (!strcmp(tail, "mlp.experts.down_proj")) is_moe_ex = 2;
            else if (!strcmp(tail, "mlp.gate.weight")) is_moe_ex = 3;
            else if (!strcmp(tail, "mlp.gate.e_score_correction_bias")) is_moe_ex = 4;
        }
        int has_splice_here = 0;
        if (is_moe_ex && it->out_layer >= 0 && opt->n_splices > 0) {
            for (int s = 0; s < opt->n_splices; s++) {
                if (it->out_layer >= opt->splices[s].layer_start && it->out_layer < opt->splices[s].layer_end) {
                    if (is_moe_ex <= 2 || opt->splices[s].copy_router) { has_splice_here = 1; break; }
                }
            }
        }

        int do_rp = 0;
        int dst_q = merge_select_dst_qtype(opt, it->out_name, rt, &do_rp);
        uint32_t out_stored_qt = (uint32_t)(do_rp ? weight_to_rp(dst_q) : dst_q);

        /* Non-float integer/index metadata tensors are copied raw from anchor */
        if (weight_rp_base((int)rt->type) == WT_I64 || (int)rt->type == WT_EXL3) {
            if (writer_add_blob(&w, it->out_name, rt->type, (int)rt->ndim, rt->shape,
                                srcs[it->anchor_src].mf.base + rt->offset, (size_t)rt->nbytes, err, err_cap) != 0)
                rc = -1;
            else merged_count++;
            continue;
        }

        uint32_t rbit = (hb > 0 && it->out_layer >= 0 && tail) ? merge_lora_tensor_had_bit(tail) : 0u;
        int use_hb = (rbit && (had_masks[it->out_layer] & rbit) && rt->ndim >= 2 &&
                      (rt->shape[rt->ndim - 1] % (uint64_t)hb) == 0 && dst_q != WT_F32 && dst_q != WT_F16) ? hb : 0;
        uint32_t had_rseed = use_hb ? had_role_seed(HAD_DEFAULT_SEED, it->out_layer, rbit) : 0u;
        if (use_hb) rotated_count++;

        /* Zero-loss raw copy fast path for passthrough / single-source identity */
        int raw_src = -1;
        if (!has_splice_here && !use_hb) {
            if (method == MERGE_METHOD_PASSTHROUGH && fabsf(it->slice_scale - 1.0f) <= 1e-7f)
                raw_src = it->anchor_src;
            else if (method == MERGE_METHOD_SLERP) {
                float te = merge_resolve_slerp_t(opt, it->out_name, it->out_layer, out_nl);
                if (te <= 1e-7f && srcs[model_idx[0]].is_vklm) raw_src = model_idx[0];
                else if (te >= 1.0f - 1e-7f && srcs[model_idx[1]].is_vklm) raw_src = model_idx[1];
            } else if (method == MERGE_METHOD_LINEAR && n_models == 1 && fabsf(eff_w[0] - 1.0f) <= 1e-7f && srcs[model_idx[0]].is_vklm) {
                raw_src = model_idx[0];
            }
        }
        if (raw_src >= 0 && srcs[raw_src].is_vklm && !merge_source_has_hadamard_on(&srcs[raw_src], it->src_name, NULL, NULL)) {
            const VkllmTensor *st_raw = vklm_dir_find(srcs[raw_src].dir, srcs[raw_src].hdr->n_tensors, it->src_name);
            if (st_raw && st_raw->type == out_stored_qt && st_raw->nbytes == rt->nbytes) {
                if (writer_add_blob(&w, it->out_name, st_raw->type, (int)st_raw->ndim, st_raw->shape,
                                    srcs[raw_src].mf.base + st_raw->offset, (size_t)st_raw->nbytes, err, err_cap) != 0)
                    rc = -1;
                else merged_count++;
                continue;
            }
        }

        int cols = rt->ndim > 0 ? (int)rt->shape[rt->ndim - 1] : 1;
        int64_t total_rows = 1;
        for (uint32_t d = 0; d + 1 < rt->ndim; d++) total_rows *= (int64_t)rt->shape[d];
        int64_t rows_per_ex = (rt->ndim == 3) ? (int64_t)rt->shape[1] : total_rows;
        size_t dst_rb = weight_row_bytes(dst_q, cols);
        size_t max_src_rb = weight_row_bytes(WT_F32, cols);
        if (!dst_rb) { set_err(err, err_cap, "Unsupported quantization %d for '%s'.", dst_q, it->out_name); rc = -1; break; }

        uint64_t start_off = 0;
        if (writer_begin_tensor(&w, &start_off, err, err_cap) != 0) { rc = -1; break; }

        int use_ties_path = (method == MERGE_METHOD_TIES || method == MERGE_METHOD_DARE_TIES || method == MERGE_METHOD_DARE_LINEAR) &&
                            (rt->ndim >= 2);
        if (use_ties_path) {
            rc = merge_stream_ties_tensor(&w, opt, srcs, base_idx, model_idx, eff_w, eff_d, n_models, do_norm,
                                          it->out_name, it->src_name, (int)rt->ndim, rt->shape,
                                          total_rows, cols, dst_q, do_rp, use_hb, had_rseed,
                                          it->out_layer, tail, is_moe_ex, rows_per_ex,
                                          opt->splices, splice_src_idx, opt->n_splices,
                                          max_src_rb, max_threads, err, err_cap);
        } else {
            int eff_method = (method == MERGE_METHOD_TIES || method == MERGE_METHOD_DARE_TIES || method == MERGE_METHOD_DARE_LINEAR)
                           ? MERGE_METHOD_TASK_ARITH : method;
            int local_mi[MERGE_MAX_SOURCES];
            if (eff_method == MERGE_METHOD_PASSTHROUGH) local_mi[0] = it->anchor_src;
            else memcpy(local_mi, model_idx, (size_t)n_models * sizeof(int));

            int64_t chunk_rows = 256;
            if (chunk_rows > total_rows) chunk_rows = total_rows;
            if (do_rp && chunk_rows >= 4) chunk_rows = (chunk_rows / 4) * 4;

            uint8_t *dst_buf = (uint8_t *)malloc((size_t)chunk_rows * dst_rb);
            float *thread_f32 = (float *)malloc((size_t)max_threads * 3u * (size_t)cols * sizeof(float));
            uint8_t *thread_unrp = (uint8_t *)malloc((size_t)max_threads * max_src_rb);
            uint8_t *thread_tmp4 = do_rp ? (uint8_t *)malloc((size_t)max_threads * 4u * dst_rb) : NULL;
            if (!dst_buf || !thread_f32 || !thread_unrp || (do_rp && !thread_tmp4)) {
                free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
                set_err(err, err_cap, "Out of memory allocating merge stream buffers for '%s'.", it->out_name);
                rc = -1; break;
            }
            float slerp_t = (eff_method == MERGE_METHOD_SLERP) ? merge_resolve_slerp_t(opt, it->out_name, it->out_layer, out_nl) : 0.5f;
            int rpt = do_rp ? 4 : 16;
            for (int64_t r0 = 0; r0 < total_rows && rc == 0; r0 += chunk_rows) {
                int64_t nr = total_rows - r0;
                if (nr > chunk_rows) nr = chunk_rows;
                MergeStreamCtx mctx = {
                    srcs, base_idx, local_mi, eff_w,
                    eff_method == MERGE_METHOD_PASSTHROUGH ? 1 : n_models,
                    eff_method, slerp_t, opt->lambda, it->slice_scale,
                    it->src_name, (int)rt->ndim, {rt->shape[0], rt->shape[1], rt->shape[2], rt->shape[3]},
                    r0, nr, cols, it->out_layer, tail, is_moe_ex, rows_per_ex,
                    opt->splices, splice_src_idx, opt->n_splices,
                    dst_q, do_rp, use_hb, had_rseed, NULL,
                    dst_rb, max_src_rb, dst_buf, thread_f32, thread_unrp, thread_tmp4,
                    max_threads, rpt, 0
                };
                int ntasks = (int)((nr + rpt - 1) / rpt);
                if (max_threads > 1 && ntasks > 1) pool_run(merge_simple_worker, &mctx, ntasks);
                else for (int tt = 0; tt < ntasks; tt++) merge_simple_worker(&mctx, tt, 0);
                if (mctx.err_flag) {
                    set_err(err, err_cap, "Failed reading matching tensor '%s' across input models.", it->src_name);
                    rc = -1; break;
                }
                if (writer_write_chunk(&w, dst_buf, (size_t)nr * dst_rb, err, err_cap) != 0) rc = -1;
            }
            free(dst_buf); free(thread_f32); free(thread_unrp); free(thread_tmp4);
        }

        if (rc == 0) {
            if (writer_add_dir(&w, it->out_name, out_stored_qt, (int)rt->ndim, rt->shape, start_off, w.end - start_off) != 0) {
                set_err(err, err_cap, "Out of memory recording merged tensor '%s'.", it->out_name);
                rc = -1;
            } else {
                merged_count++;
            }
        }
        if (!opt->quiet && rc == 0 && ((idx + 1) % 24 == 0 || idx + 1 == n_items)) {
            fprintf(stderr, "\rmerge(%s): %d/%d tensors (%.2f GB)   ",
                    merge_method_name(method), idx + 1, n_items, (double)w.end / 1e9);
            fflush(stderr);
        }
    }

    if (rc == 0 && hb > 0 && rotated_count > 0) {
        int64_t *hm_out = (int64_t *)calloc((size_t)out_nl * 3u, sizeof(int64_t));
        if (!hm_out) { set_err(err, err_cap, "Out of memory writing hadamard.map."); rc = -1; }
        else {
            for (int l = 0; l < out_nl && l < 256; l++) {
                hm_out[l * 3 + 0] = (int64_t)had_masks[l];
                hm_out[l * 3 + 1] = (int64_t)hb;
                hm_out[l * 3 + 2] = (int64_t)HAD_DEFAULT_SEED;
            }
            uint64_t sh[4] = { (uint64_t)out_nl, 3u, 0, 0 };
            if (writer_add_blob(&w, "hadamard.map", WT_I64, 2, sh, hm_out, (size_t)out_nl * 3u * 8u, err, err_cap) != 0) rc = -1;
            free(hm_out);
        }
    }

    /* Emit compact UTF-8 JSON provenance metadata as valid WT_I64 tensor ("lab.provenance") */
    if (rc == 0) {
        char prov[2048];
        memset(prov, 0, sizeof prov);
        int plen = snprintf(prov, sizeof prov - 8,
                            "{\"schema\":\"vkllm.provenance/v1\",\"op\":\"merge\",\"method\":\"%s\","
                            "\"recipe_fnv1a64\":\"%016" PRIx64 "\",\"seed\":%" PRIu64 ",\"layers\":%d,\"sources\":%d}",
                            merge_method_name(method), opt->recipe_hash, opt->seed, out_nl, n_srcs);
        if (plen > 0) {
            size_t padded = (((size_t)plen + 1u) + 7u) & ~(size_t)7u;
            uint64_t psh[4] = { (uint64_t)(padded / 8u), 0, 0, 0 };
            if (writer_add_blob(&w, "lab.provenance", WT_I64, 1, psh, prov, padded, err, err_cap) != 0) rc = -1;
        }
    }

    if (rc == 0) {
        ByteBuf tok = { (uint8_t *)(srcs[anchor_idx].mf.base + anchor_hdr->tok_offset),
                        (size_t)anchor_hdr->tok_size, (size_t)anchor_hdr->tok_size };
        rc = writer_finish(&w, opt->out_path, &out_mc, &tok, err, err_cap);
    }
    if (rc != 0) writer_abort(&w);
    if (opt->out_merged_tensors) *opt->out_merged_tensors = merged_count;
    if (opt->out_total_layers) *opt->out_total_layers = out_nl;

    free(items);
fail_srcs:
    for (int i = 0; i < n_srcs; i++) merge_source_close(&srcs[i]);
    return rc;
}
