/* Zipformer2 (icefall, causal) encoder + Zapformer dispatch, stateless / DecConv2 / hybrid LSTM
 * RNN-T & TDT decoder, joiner, greedy & modified/TDT beam search (with TasrCtxGraph shallow fusion),
 * neural EOU head, and streaming state.
 * Ported line-by-line from tinyasr/src/model.rs and tinyasr/src/lib.rs (one_lang). */

#include "models/tinyasr_internal.h"
#include "formats/public/tinyasr_io.h"
#include "operations/public/tinyasr_kernels.h"

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ZIP_FW          = 19,
    ZIP_C3          = 128,
    ZIP_RB          = 64,
    ZIP_HEAD_K      = 50,
    ZIP_TDT_MAX_SYM = 5,
    ZIP_IH_CACHE    = 64
};

static const float ZIP_PI_F = 3.14159265358979323846f;

static void zip_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) {
        snprintf(err, cap, "%s", msg);
    }
}

static char *zip_strdup(const char *s) {
    if (!s) {
        return NULL;
    }
    size_t n = strlen(s);
    char *p  = (char *)malloc(n + 1u);
    if (p) {
        memcpy(p, s, n + 1u);
    }
    return p;
}

static int zip_float_total_gt(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    int32_t ia = (int32_t)(ua ^ (uint32_t)(((int32_t)ua >> 31) & 0x7fffffff));
    int32_t ib = (int32_t)(ub ^ (uint32_t)(((int32_t)ub >> 31) & 0x7fffffff));
    return ia > ib;
}

static int zip_cfg_range(const TasrTzfFile *tf, const char *key,
                         size_t lo, size_t hi, size_t *out,
                         char *err, size_t cap) {
    int32_t v = 0;
    if (tasr_tzf_cfg_get(tf, key, &v) != 0 || v < 0) {
        zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
        return -1;
    }
    size_t u = (size_t)v;
    if (u < lo || u > hi) {
        zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
        return -1;
    }
    *out = u;
    return 0;
}

static int zip_load_vec_exact(const TasrTzfFile *tf, const char *name, size_t expected_n,
                              float **out, char *err, size_t cap) {
    const TasrTzfTensor *t = tasr_tzf_find(tf, name);
    if (!t) {
        zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    float *v = NULL;
    size_t n = 0;
    if (tasr_tzf_tensor_f32(tf, t, &v, &n) != 0) {
        zip_set_err(err, cap, "model file: out of memory reading tensor");
        return -1;
    }
    if (n != expected_n) {
        free(v);
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    *out = v;
    return 0;
}

static int zip_load_vec_range(const TasrTzfFile *tf, const char *name,
                              size_t lo, size_t hi, float **out, size_t *n_out,
                              char *err, size_t cap) {
    const TasrTzfTensor *t = tasr_tzf_find(tf, name);
    if (!t) {
        zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    float *v = NULL;
    size_t n = 0;
    if (tasr_tzf_tensor_f32(tf, t, &v, &n) != 0) {
        zip_set_err(err, cap, "model file: out of memory reading tensor");
        return -1;
    }
    if (n < lo || n > hi) {
        free(v);
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    *out   = v;
    *n_out = n;
    return 0;
}

static int zip_load_scalar(const TasrTzfFile *tf, const char *name, float *out,
                           char *err, size_t cap) {
    float *v = NULL;
    if (zip_load_vec_exact(tf, name, 1u, &v, err, cap) != 0) {
        return -1;
    }
    *out = v[0];
    free(v);
    return 0;
}

static float *zip_transpose_2d(const float *x, size_t rows, size_t cols) {
    float *t = (float *)malloc(rows * cols * sizeof(float));
    if (!t) {
        return NULL;
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            t[c * rows + r] = x[r * cols + c];
        }
    }
    return t;
}

static void zip_add_inplace(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        x[i] += y[i];
    }
}

static void zip_softmax_vec(const float *in, float *out, size_t n) {
    float m = -FLT_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (in[i] > m) {
            m = in[i];
        }
    }
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        out[i] = tasr_exp(in[i] - m);
        s += out[i];
    }
    float inv = 1.0f / s;
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv;
    }
}

/* -------------------------------------------------------------------------
 * Shared TZF Linear Loader (declared in tinyasr_internal.h)
 * ------------------------------------------------------------------------- */
int tasr_tzf_load_linear(const TasrTzfFile *tf, const char *w_name, const char *b_name,
                         int transpose, TasrLinear *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    if (!tf || !w_name) {
        zip_set_err(err, cap, "model file: invalid linear load args");
        return -1;
    }
    const TasrTzfTensor *t = tasr_tzf_find(tf, w_name);
    if (!t) {
        zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    if (t->ndims == 0 || t->dims[0] == 0) {
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    size_t rows = t->dims[0];
    size_t cols = 1u;
    for (uint8_t d = 1; d < t->ndims; ++d) {
        if (t->dims[d] == 0 || cols > SIZE_MAX / t->dims[d]) {
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            return -1;
        }
        cols *= t->dims[d];
    }

    if (!transpose) {
        out->n = rows;
        out->k = cols;
        if (t->is_int && t->row_padded == cols && t->group > 0u &&
            (t->group % 16u) == 0u && (cols % t->group) == 0u) {
            int8_t *w_rows = (int8_t *)malloc(rows * cols * sizeof(int8_t));
            float *scales  = NULL;
            size_t n_sc    = 0;
            size_t need_sc = rows * (cols / t->group);
            if (!w_rows || tasr_tzf_tensor_scales(tf, t, &scales, &n_sc) != 0 || n_sc < need_sc) {
                free(w_rows);
                free(scales);
                zip_set_err(err, cap, "model file: out of memory loading quantized linear");
                return -1;
            }
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    w_rows[r * cols + c] = tasr_tzf_int_code(tf, t, r, c);
                }
            }
            int rc = tasr_quant_build(&out->q, rows, cols, t->group, t->bits == 4, w_rows, scales);
            free(w_rows);
            free(scales);
            if (rc != 0) {
                zip_set_err(err, cap, "model file: out of memory building quantized linear");
                return -1;
            }
            out->kind = TASR_LIN_QUANT;
        } else {
            float *wf = NULL;
            size_t n_wf = 0;
            if (tasr_tzf_tensor_f32(tf, t, &wf, &n_wf) != 0 || n_wf != rows * cols) {
                free(wf);
                zip_set_err(err, cap, "model file: failed to unpack linear weight");
                return -1;
            }
            int rc = tasr_packed_from_rows(&out->f32, wf, rows, cols);
            free(wf);
            if (rc != 0) {
                zip_set_err(err, cap, "model file: out of memory packing linear");
                return -1;
            }
            out->kind = TASR_LIN_F32;
        }
    } else {
        out->n = cols;
        out->k = rows;
        float *wf = NULL;
        size_t n_wf = 0;
        if (tasr_tzf_tensor_f32(tf, t, &wf, &n_wf) != 0 || n_wf != rows * cols) {
            free(wf);
            zip_set_err(err, cap, "model file: failed to unpack transposed linear weight");
            return -1;
        }
        int rc = tasr_packed_from_cols(&out->f32, wf, rows, cols);
        free(wf);
        if (rc != 0) {
            zip_set_err(err, cap, "model file: out of memory packing transposed linear");
            return -1;
        }
        out->kind = TASR_LIN_F32;
    }

    if (b_name) {
        if (zip_load_vec_exact(tf, b_name, out->n, &out->bias, err, cap) != 0) {
            tasr_linear_free(out);
            return -1;
        }
    }
    return 0;
}

static int zip_load_linear_checked(const TasrTzfFile *tf, const char *prefix,
                                   int has_bias, int has_n, size_t expected_n, size_t expected_k,
                                   TasrLinear *out, char *err, size_t cap) {
    char wname[192], bname[192];
    snprintf(wname, sizeof(wname), "%s.weight", prefix);
    if (has_bias) {
        snprintf(bname, sizeof(bname), "%s.bias", prefix);
    }
    if (tasr_tzf_load_linear(tf, wname, has_bias ? bname : NULL, 0, out, err, cap) != 0) {
        return -1;
    }
    if (out->k != expected_k || (has_n && out->n != expected_n)) {
        tasr_linear_free(out);
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    return 0;
}

static int zip_load_linear_named(const TasrTzfFile *tf, const char *w_name, const char *b_name,
                                 int has_n, size_t expected_n, size_t expected_k,
                                 TasrLinear *out, char *err, size_t cap) {
    if (tasr_tzf_load_linear(tf, w_name, b_name, 0, out, err, cap) != 0) {
        return -1;
    }
    if (out->k != expected_k || (has_n && out->n != expected_n)) {
        tasr_linear_free(out);
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    return 0;
}

static int zip_load_conv_linear(const TasrTzfFile *tf, const char *prefix,
                                size_t cout, size_t cin, TasrLinear *out,
                                char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    char wname[192], bname[192];
    snprintf(wname, sizeof(wname), "%s.weight", prefix);
    snprintf(bname, sizeof(bname), "%s.bias", prefix);
    const TasrTzfTensor *t = tasr_tzf_find(tf, wname);
    if (!t) {
        zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    size_t kk   = 9u * cin;
    size_t cols = 1u;
    for (uint8_t d = 1; d < t->ndims; ++d) {
        cols *= t->dims[d];
    }
    if (t->ndims < 2 || t->dims[0] != cout || cols != kk) {
        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    float *bias = NULL;
    if (zip_load_vec_exact(tf, bname, cout, &bias, err, cap) != 0) {
        return -1;
    }
    out->n    = cout;
    out->k    = kk;
    out->bias = bias;
    if (t->is_int && t->row_padded == kk && t->group == kk && (kk % 16u) == 0u) {
        int8_t *w_rows = (int8_t *)malloc(cout * kk * sizeof(int8_t));
        float *scales  = NULL;
        size_t n_sc    = 0;
        if (!w_rows || tasr_tzf_tensor_scales(tf, t, &scales, &n_sc) != 0 || n_sc < cout) {
            free(w_rows);
            free(scales);
            tasr_linear_free(out);
            zip_set_err(err, cap, "model file: out of memory");
            return -1;
        }
        for (size_t j = 0; j < cout; ++j) {
            for (size_t p = 0; p < kk; ++p) {
                size_t src_p = (p % cin) * 9u + (p / cin);
                w_rows[j * kk + p] = tasr_tzf_int_code(tf, t, j, src_p);
            }
        }
        int rc = tasr_quant_build(&out->q, cout, kk, kk, t->bits == 4, w_rows, scales);
        free(w_rows);
        free(scales);
        if (rc != 0) {
            tasr_linear_free(out);
            zip_set_err(err, cap, "model file: out of memory");
            return -1;
        }
        out->kind = TASR_LIN_QUANT;
    } else {
        float *raw = NULL;
        size_t n_raw = 0;
        if (tasr_tzf_tensor_f32(tf, t, &raw, &n_raw) != 0 || n_raw != cout * kk) {
            free(raw);
            tasr_linear_free(out);
            zip_set_err(err, cap, "model file: failed to unpack conv weights");
            return -1;
        }
        float *pv = (float *)malloc(cout * kk * sizeof(float));
        if (!pv) {
            free(raw);
            tasr_linear_free(out);
            zip_set_err(err, cap, "model file: out of memory");
            return -1;
        }
        for (size_t j = 0; j < cout; ++j) {
            for (size_t p = 0; p < kk; ++p) {
                size_t src_p = (p % cin) * 9u + (p / cin);
                pv[j * kk + p] = raw[j * kk + src_p];
            }
        }
        free(raw);
        int rc = tasr_packed_from_rows(&out->f32, pv, cout, kk);
        free(pv);
        if (rc != 0) {
            tasr_linear_free(out);
            zip_set_err(err, cap, "model file: out of memory");
            return -1;
        }
        out->kind = TASR_LIN_F32;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Zipformer2 Encoder Components
 * ------------------------------------------------------------------------- */
typedef struct {
    float *bias;
    size_t dim;
    float  scale;
} ZipBiasNorm;

static void zip_biasnorm_free(ZipBiasNorm *bn) {
    free(bn->bias);
    bn->bias = NULL;
}

static int zip_biasnorm_load(const TasrTzfFile *tf, const char *prefix, size_t dim,
                             ZipBiasNorm *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    char kb[192], ks[192];
    snprintf(kb, sizeof(kb), "%s.bias", prefix);
    snprintf(ks, sizeof(ks), "%s.log_scale", prefix);
    float log_scale = 0.0f;
    if (zip_load_vec_exact(tf, kb, dim, &out->bias, err, cap) != 0 ||
        zip_load_scalar(tf, ks, &log_scale, err, cap) != 0) {
        zip_biasnorm_free(out);
        return -1;
    }
    out->dim   = dim;
    out->scale = tasr_exp(log_scale);
    return 0;
}

static void zip_biasnorm_apply(const ZipBiasNorm *bn, float *x, size_t rows) {
    size_t d    = bn->dim;
    float inv_d = 1.0f / (float)d;
    for (size_t r = 0; r < rows; ++r) {
        float *row = x + r * d;
        float ms   = tasr_sum_diff_sq(row, bn->bias, d) * inv_d;
        float s    = bn->scale / sqrtf(ms);
        for (size_t c = 0; c < d; ++c) {
            row[c] *= s;
        }
    }
}

static void zip_bypass(const float *orig, float *x, const float *scale, size_t rows, size_t d) {
    for (size_t r = 0; r < rows; ++r) {
        const float *orow = orig + r * d;
        float *xrow       = x + r * d;
        for (size_t c = 0; c < d; ++c) {
            xrow[c] = orow[c] + (xrow[c] - orow[c]) * scale[c];
        }
    }
}

static void zip_rel_pe(float v, size_t dim, float *out) {
    float cl   = sqrtf((float)dim);
    float sign = (v < 0.0f) ? -1.0f : 1.0f;
    float xc   = cl * sign * (logf(fabsf(v) + cl) - logf(cl));
    float ls   = (float)dim / (2.0f * ZIP_PI_F);
    float a    = atanf(xc / ls);
    size_t h   = dim / 2u;
    for (size_t f = 0; f < h; ++f) {
        float ang      = a * (float)(f + 1u);
        out[2u * f]     = cosf(ang);
        out[2u * f + 1] = sinf(ang);
    }
    out[dim - 1u] = 1.0f;
}

typedef struct {
    TasrLinear inp;
    TasrLinear out;
} ZipFF;

static void zip_ff_free(ZipFF *ff) {
    tasr_linear_free(&ff->inp);
    tasr_linear_free(&ff->out);
}

typedef struct {
    const ZipFF *ff;
    float       *x;
    size_t       t;
    size_t       d;
    size_t       rb;
    _Atomic int  oom;
} ZipFFCtx;

static void zip_ff_task(void *ctx_ptr, size_t blk) {
    ZipFFCtx *ctx = (ZipFFCtx *)ctx_ptr;
    size_t r0 = blk * ctx->rb;
    size_t nr = ctx->t - r0;
    if (nr > ctx->rb) {
        nr = ctx->rb;
    }
    size_t d   = ctx->d;
    size_t hid = ctx->ff->inp.n;
    float *h   = (float *)malloc(nr * hid * sizeof(float));
    float *y   = (float *)malloc(nr * d * sizeof(float));
    if (!h || !y) {
        free(h);
        free(y);
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }
    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    float *xb = ctx->x + r0 * d;
    tasr_linear_apply_into(&serial, &ctx->ff->inp, xb, nr, h);
    tasr_swoosh_l_inplace(h, nr * hid);
    tasr_linear_apply_into(&serial, &ctx->ff->out, h, nr, y);
    zip_add_inplace(xb, y, nr * d);
    free(h);
    free(y);
}

static int zip_ff_add(const ZipFF *ff, const TasrExec *ex, float *x, size_t t, size_t d) {
    size_t rb = ZIP_RB;
    size_t nb = (t + rb - 1u) / rb;
    ZipFFCtx ctx;
    ctx.ff = ff;
    ctx.x  = x;
    ctx.t  = t;
    ctx.d  = d;
    ctx.rb = rb;
    atomic_init(&ctx.oom, 0);
    tasr_exec_run(ex, nb, 2u * t * d * ff->inp.n, zip_ff_task, &ctx);
    return atomic_load_explicit(&ctx.oom, memory_order_relaxed) ? -1 : 0;
}

static float *zip_cat_cache(float *cache, size_t cache_len,
                            const float *new_data, size_t new_len) {
    if (!cache || cache_len == 0u) {
        float *all = (float *)malloc(new_len * sizeof(float));
        if (all) {
            memcpy(all, new_data, new_len * sizeof(float));
        }
        return all;
    }
    float *all = (float *)malloc((cache_len + new_len) * sizeof(float));
    if (!all) {
        return NULL;
    }
    memcpy(all, cache, cache_len * sizeof(float));
    memcpy(all + cache_len, new_data, new_len * sizeof(float));
    memcpy(cache, all + new_len, cache_len * sizeof(float));
    return all;
}

typedef struct {
    TasrLinear in_proj;
    TasrLinear pos;
    size_t     heads;
    size_t     qd;
    size_t     pd;
} ZipAttnWeights;

static void zip_attn_weights_free(ZipAttnWeights *aw) {
    tasr_linear_free(&aw->in_proj);
    tasr_linear_free(&aw->pos);
}

typedef struct {
    const float   *y;
    const float   *k;
    const float   *p;
    const uint8_t *masked;
    float         *out;
    size_t         h;
    size_t         t;
    size_t         tk;
    size_t         w;
    size_t         qdim;
    size_t         qd;
    size_t         pd;
    size_t         np;
    _Atomic int    oom;
} ZipAttnWtsCtx;

static void zip_attn_wts_task(void *ctx_ptr, size_t hh) {
    ZipAttnWtsCtx *ctx = (ZipAttnWtsCtx *)ctx_ptr;
    size_t t    = ctx->t;
    size_t tk   = ctx->tk;
    size_t qd   = ctx->qd;
    size_t pd   = ctx->pd;
    size_t np   = ctx->np;
    size_t h    = ctx->h;
    size_t w    = ctx->w;
    size_t qdim = ctx->qdim;

    float *pt = (float *)malloc(pd * np * sizeof(float));
    if (!pt) {
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }
    float *out_h = ctx->out + hh * t * tk;
    tasr_gemm_attn_qk(ctx->y + hh * qd, w, ctx->k + hh * qd, qdim, t, tk, qd, 1.0f, out_h);

    for (size_t n = 0; n < np; ++n) {
        for (size_t c = 0; c < pd; ++c) {
            pt[c * np + n] = ctx->p[n * h * pd + hh * pd + c];
        }
    }
    for (size_t i = 0; i < t; ++i) {
        float *row = out_h + i * tk;
        size_t n0  = t - 1u - i;
        for (size_t c = 0; c < pd; ++c) {
            float pq = ctx->y[i * w + 2u * qdim + hh * pd + c];
            const float *prow = pt + c * np + n0;
            for (size_t j = 0; j < tk; ++j) {
                row[j] += pq * prow[j];
            }
        }
        for (size_t j = 0; j < tk; ++j) {
            if (ctx->masked[j]) {
                row[j] = -1000.0f;
            }
        }
        tasr_softmax_inplace(row, tk);
    }
    free(pt);
}

static float *zip_attn_weights_apply(const ZipAttnWeights *aw, const TasrExec *ex,
                                     const float *x, size_t t,
                                     float *keys_cache, size_t left,
                                     const uint8_t *masked, const float *pe) {
    size_t h    = aw->heads;
    size_t qd   = aw->qd;
    size_t pd   = aw->pd;
    size_t qdim = h * qd;
    size_t w    = aw->in_proj.n;
    size_t tk   = left + t;
    size_t np   = left + 2u * t - 1u;

    float *y     = (float *)malloc(t * w * sizeof(float));
    float *k_new = (float *)malloc(t * qdim * sizeof(float));
    float *p     = (float *)malloc(np * aw->pos.n * sizeof(float));
    float *out   = (float *)malloc(h * t * tk * sizeof(float));
    if (!y || !k_new || !p || !out) {
        free(y);
        free(k_new);
        free(p);
        free(out);
        return NULL;
    }

    tasr_linear_apply_into(ex, &aw->in_proj, x, t, y);
    for (size_t i = 0; i < t; ++i) {
        memcpy(k_new + i * qdim, y + i * w + qdim, qdim * sizeof(float));
    }
    float *k = zip_cat_cache(keys_cache, left * qdim, k_new, t * qdim);
    free(k_new);
    if (!k) {
        free(y);
        free(p);
        free(out);
        return NULL;
    }

    tasr_linear_apply_into(ex, &aw->pos, pe, np, p);

    ZipAttnWtsCtx ctx;
    ctx.y      = y;
    ctx.k      = k;
    ctx.p      = p;
    ctx.masked = masked;
    ctx.out    = out;
    ctx.h      = h;
    ctx.t      = t;
    ctx.tk     = tk;
    ctx.w      = w;
    ctx.qdim   = qdim;
    ctx.qd     = qd;
    ctx.pd     = pd;
    ctx.np     = np;
    atomic_init(&ctx.oom, 0);

    tasr_exec_run(ex, h, h * t * tk * (qd + pd), zip_attn_wts_task, &ctx);
    free(y);
    free(k);
    free(p);
    if (atomic_load_explicit(&ctx.oom, memory_order_relaxed)) {
        free(out);
        return NULL;
    }
    return out;
}

typedef struct {
    const float *wts;
    const float *v;
    float       *head_outs;
    size_t       t;
    size_t       tk;
    size_t       vd_total;
    size_t       d;
} ZipWeightedCtx;

static void zip_weighted_task(void *ctx_ptr, size_t hh) {
    ZipWeightedCtx *ctx = (ZipWeightedCtx *)ctx_ptr;
    size_t t  = ctx->t;
    size_t tk = ctx->tk;
    size_t d  = ctx->d;
    tasr_gemm_attn_wv(ctx->wts + hh * t * tk, ctx->v + hh * d, ctx->vd_total,
                      t, tk, d, ctx->head_outs + hh * t * d, d);
}

static float *zip_weighted(const TasrExec *ex, const float *wts, size_t heads,
                           size_t t, size_t tk, const float *v, size_t vd_total, size_t d) {
    float *head_outs = (float *)malloc(heads * t * d * sizeof(float));
    float *out       = (float *)malloc(t * heads * d * sizeof(float));
    if (!head_outs || !out) {
        free(head_outs);
        free(out);
        return NULL;
    }
    ZipWeightedCtx ctx;
    ctx.wts       = wts;
    ctx.v         = v;
    ctx.head_outs = head_outs;
    ctx.t         = t;
    ctx.tk        = tk;
    ctx.vd_total  = vd_total;
    ctx.d         = d;
    tasr_exec_run(ex, heads, heads * t * tk * d, zip_weighted_task, &ctx);
    for (size_t hh = 0; hh < heads; ++hh) {
        const float *ho = head_outs + hh * t * d;
        for (size_t i = 0; i < t; ++i) {
            memcpy(out + i * heads * d + hh * d, ho + i * d, d * sizeof(float));
        }
    }
    free(head_outs);
    return out;
}

typedef struct {
    TasrLinear inp;
    TasrLinear out;
    size_t     heads;
} ZipSelfAttn;

static void zip_self_attn_free(ZipSelfAttn *sa) {
    tasr_linear_free(&sa->inp);
    tasr_linear_free(&sa->out);
}

static int zip_self_attn_add(const ZipSelfAttn *sa, const TasrExec *ex,
                             float *x, size_t t, size_t dim,
                             const float *wts, size_t tk,
                             float *cache, size_t left) {
    size_t vn    = sa->inp.n;
    float *v_new = (float *)malloc(t * vn * sizeof(float));
    if (!v_new) {
        return -1;
    }
    tasr_linear_apply_into(ex, &sa->inp, x, t, v_new);
    float *v = zip_cat_cache(cache, left * vn, v_new, t * vn);
    free(v_new);
    if (!v) {
        return -1;
    }
    size_t d = vn / sa->heads;
    float *o = zip_weighted(ex, wts, sa->heads, t, tk, v, vn, d);
    free(v);
    if (!o) {
        return -1;
    }
    float *y = (float *)malloc(t * dim * sizeof(float));
    if (!y) {
        free(o);
        return -1;
    }
    tasr_linear_apply_into(ex, &sa->out, o, t, y);
    free(o);
    zip_add_inplace(x, y, t * dim);
    free(y);
    return 0;
}

typedef struct {
    TasrLinear inp;
    TasrLinear out;
    size_t     hid;
} ZipNonlinAttn;

static void zip_nonlin_free(ZipNonlinAttn *nl) {
    tasr_linear_free(&nl->inp);
    tasr_linear_free(&nl->out);
}

static int zip_nonlin_add(const ZipNonlinAttn *nl, const TasrExec *ex,
                          float *x, size_t t, size_t dim,
                          const float *wts, size_t tk,
                          float *cache, size_t left) {
    size_t hid = nl->hid;
    float *z   = (float *)malloc(t * 3u * hid * sizeof(float));
    float *xs  = (float *)malloc(t * hid * sizeof(float));
    if (!z || !xs) {
        free(z);
        free(xs);
        return -1;
    }
    tasr_linear_apply_into(ex, &nl->inp, x, t, z);
    for (size_t i = 0; i < t; ++i) {
        const float *r = z + i * 3u * hid;
        float *row     = xs + i * hid;
        for (size_t c = 0; c < hid; ++c) {
            row[c] = r[hid + c] * tasr_tanh(r[c]);
        }
    }
    float *xs_all = zip_cat_cache(cache, left * hid, xs, t * hid);
    free(xs);
    if (!xs_all) {
        free(z);
        return -1;
    }
    float *o = zip_weighted(ex, wts, 1u, t, tk, xs_all, hid, hid);
    free(xs_all);
    if (!o) {
        free(z);
        return -1;
    }
    for (size_t i = 0; i < t; ++i) {
        float *orow     = o + i * hid;
        const float *zr = z + i * 3u * hid + 2u * hid;
        for (size_t c = 0; c < hid; ++c) {
            orow[c] *= zr[c];
        }
    }
    free(z);
    float *y = (float *)malloc(t * dim * sizeof(float));
    if (!y) {
        free(o);
        return -1;
    }
    tasr_linear_apply_into(ex, &nl->out, o, t, y);
    free(o);
    zip_add_inplace(x, y, t * dim);
    free(y);
    return 0;
}

typedef struct {
    TasrLinear inp;
    float     *causal_w; /* half x dim */
    float     *causal_b; /* dim */
    float     *chunk_w;  /* kernel x dim */
    float     *chunk_b;  /* dim */
    float     *scale;    /* 2 x kernel x dim */
    TasrLinear out;
    size_t     dim;
    size_t     kernel;
} ZipConv;

static void zip_conv_free(ZipConv *cv) {
    tasr_linear_free(&cv->inp);
    free(cv->causal_w);
    free(cv->causal_b);
    free(cv->chunk_w);
    free(cv->chunk_b);
    free(cv->scale);
    tasr_linear_free(&cv->out);
    memset(cv, 0, sizeof(*cv));
}

typedef struct {
    const ZipConv *cv;
    const float   *g;
    const float   *pad;
    float         *x;
    size_t         t;
    size_t         rb;
    _Atomic int    oom;
} ZipConvBodyCtx;

static void zip_conv_body_task(void *ctx_ptr, size_t blk) {
    ZipConvBodyCtx *ctx = (ZipConvBodyCtx *)ctx_ptr;
    const ZipConv *cv   = ctx->cv;
    size_t d    = cv->dim;
    size_t k    = cv->kernel;
    size_t lp   = k / 2u;
    size_t half = lp + 1u;
    size_t t    = ctx->t;
    size_t r0   = blk * ctx->rb;
    size_t rows = t - r0;
    if (rows > ctx->rb) {
        rows = ctx->rb;
    }

    float *yo = (float *)malloc(rows * d * sizeof(float));
    float *b  = (float *)malloc(d * sizeof(float));
    float *y  = (float *)malloc(rows * d * sizeof(float));
    if (!yo || !b || !y) {
        free(yo);
        free(b);
        free(y);
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }

    const float *w_ptrs[256];
    const float *x_ptrs[256];
    for (size_t i = r0; i < r0 + rows; ++i) {
        float *a = yo + (i - r0) * d;
        for (size_t u = 0; u < half; ++u) {
            w_ptrs[u] = cv->causal_w + u * d;
            x_ptrs[u] = ctx->pad + (i + u) * d;
        }
        tasr_taps(a, d, cv->causal_b, w_ptrs, x_ptrs, half);

        size_t u0 = (lp > i) ? (lp - i) : 0u;
        size_t u1 = (t + lp - i < k) ? (t + lp - i) : k;
        size_t nt = 0;
        for (size_t u = u0; u < u1; ++u) {
            w_ptrs[nt] = cv->chunk_w + u * d;
            x_ptrs[nt] = ctx->g + (i + u - lp) * d;
            nt++;
        }
        tasr_taps(b, d, cv->chunk_b, w_ptrs, x_ptrs, nt);

        const float *le = NULL;
        const float *re = NULL;
        if (t < k) {
            le = cv->scale + i * d;
            re = cv->scale + (k + (k - t + i)) * d;
        } else {
            if (i < k) {
                le = cv->scale + i * d;
            }
            if (i >= t - k) {
                re = cv->scale + (k + (i - (t - k))) * d;
            }
        }
        if (!le && !re) {
            for (size_t c = 0; c < d; ++c) {
                a[c] += b[c];
            }
        } else if (le && !re) {
            for (size_t c = 0; c < d; ++c) {
                a[c] += b[c] * (1.0f + le[c]);
            }
        } else if (!le && re) {
            for (size_t c = 0; c < d; ++c) {
                a[c] += b[c] * (1.0f + re[c]);
            }
        } else {
            for (size_t c = 0; c < d; ++c) {
                a[c] += b[c] * (1.0f + le[c] + re[c]);
            }
        }
    }

    tasr_swoosh_r_inplace(yo, rows * d);
    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_linear_apply_into(&serial, &cv->out, yo, rows, y);
    zip_add_inplace(ctx->x + r0 * d, y, rows * d);

    free(yo);
    free(b);
    free(y);
}

static int zip_conv_add(const ZipConv *cv, const TasrExec *ex,
                        float *x, size_t t, float *cache) {
    size_t d    = cv->dim;
    size_t k    = cv->kernel;
    size_t lp   = k / 2u;
    size_t half = lp + 1u;

    float *z   = (float *)malloc(t * 2u * d * sizeof(float));
    float *g   = (float *)malloc(t * d * sizeof(float));
    float *pad = (float *)calloc((lp + t) * d, sizeof(float));
    if (!z || !g || !pad) {
        free(z);
        free(g);
        free(pad);
        return -1;
    }
    tasr_linear_apply_into(ex, &cv->inp, x, t, z);
    for (size_t i = 0; i < t; ++i) {
        const float *zr = z + i * 2u * d;
        float *gr       = g + i * d;
        for (size_t c = 0; c < d; ++c) {
            gr[c] = zr[c] * tasr_sigmoid(zr[d + c]);
        }
    }
    free(z);

    if (cache && lp > 0u) {
        memcpy(pad, cache, lp * d * sizeof(float));
    }
    memcpy(pad + lp * d, g, t * d * sizeof(float));
    if (cache && lp > 0u) {
        memcpy(cache, pad + t * d, lp * d * sizeof(float));
    }

    size_t rb = ZIP_RB;
    size_t nb = (t + rb - 1u) / rb;
    ZipConvBodyCtx ctx;
    ctx.cv  = cv;
    ctx.g   = g;
    ctx.pad = pad;
    ctx.x   = x;
    ctx.t   = t;
    ctx.rb  = rb;
    atomic_init(&ctx.oom, 0);
    tasr_exec_run(ex, nb, t * d * (half + k + d), zip_conv_body_task, &ctx);
    free(g);
    free(pad);
    return atomic_load_explicit(&ctx.oom, memory_order_relaxed) ? -1 : 0;
}

typedef struct {
    float *key;
    float *nonlin;
    float *val1;
    float *val2;
    float *conv1;
    float *conv2;
} ZipLayerState;

static void zip_layer_state_free(ZipLayerState *s) {
    free(s->key);
    free(s->nonlin);
    free(s->val1);
    free(s->val2);
    free(s->conv1);
    free(s->conv2);
    memset(s, 0, sizeof(*s));
}

typedef struct {
    ZipAttnWeights attn;
    ZipFF          ff1;
    ZipFF          ff2;
    ZipFF          ff3;
    ZipNonlinAttn  nonlin;
    ZipSelfAttn    sa1;
    ZipSelfAttn    sa2;
    ZipConv        conv1;
    ZipConv        conv2;
    ZipBiasNorm    norm;
    float         *bypass;
    float         *bypass_mid;
} ZipLayer;

static void zip_layer_free(ZipLayer *l) {
    zip_attn_weights_free(&l->attn);
    zip_ff_free(&l->ff1);
    zip_ff_free(&l->ff2);
    zip_ff_free(&l->ff3);
    zip_nonlin_free(&l->nonlin);
    zip_self_attn_free(&l->sa1);
    zip_self_attn_free(&l->sa2);
    zip_conv_free(&l->conv1);
    zip_conv_free(&l->conv2);
    zip_biasnorm_free(&l->norm);
    free(l->bypass);
    free(l->bypass_mid);
    memset(l, 0, sizeof(*l));
}

static int zip_layer_forward(const ZipLayer *l, const TasrExec *ex,
                             float *x, size_t t, size_t d,
                             ZipLayerState *st, size_t left,
                             const uint8_t *masked, const float *pe) {
    float *orig = (float *)malloc(t * d * sizeof(float));
    if (!orig) {
        return -1;
    }
    memcpy(orig, x, t * d * sizeof(float));
    size_t tk = left + t;

    float *w = zip_attn_weights_apply(&l->attn, ex, x, t, st ? st->key : NULL, left, masked, pe);
    if (!w) {
        free(orig);
        return -1;
    }

    int rc = 0;
    if (zip_ff_add(&l->ff1, ex, x, t, d) != 0 ||
        zip_nonlin_add(&l->nonlin, ex, x, t, d, w, tk, st ? st->nonlin : NULL, left) != 0 ||
        zip_self_attn_add(&l->sa1, ex, x, t, d, w, tk, st ? st->val1 : NULL, left) != 0 ||
        zip_conv_add(&l->conv1, ex, x, t, st ? st->conv1 : NULL) != 0 ||
        zip_ff_add(&l->ff2, ex, x, t, d) != 0) {
        rc = -1;
    }
    if (rc == 0) {
        zip_bypass(orig, x, l->bypass_mid, t, d);
        if (zip_self_attn_add(&l->sa2, ex, x, t, d, w, tk, st ? st->val2 : NULL, left) != 0 ||
            zip_conv_add(&l->conv2, ex, x, t, st ? st->conv2 : NULL) != 0 ||
            zip_ff_add(&l->ff3, ex, x, t, d) != 0) {
            rc = -1;
        }
    }
    if (rc == 0) {
        zip_biasnorm_apply(&l->norm, x, t);
        zip_bypass(orig, x, l->bypass, t, d);
    }

    free(orig);
    free(w);
    return rc;
}

typedef struct {
    ZipLayer *layers;
    size_t    n_layers;
    size_t    dim;
    size_t    ds;
    float    *down;    /* ds (when ds > 1) */
    float    *combine; /* dim (when ds > 1) */
} ZipStack;

static void zip_stack_free(ZipStack *st) {
    if (st->layers) {
        for (size_t i = 0; i < st->n_layers; ++i) {
            zip_layer_free(&st->layers[i]);
        }
        free(st->layers);
    }
    free(st->down);
    free(st->combine);
    memset(st, 0, sizeof(*st));
}

static float *zip_downsample(const float *x, size_t t, size_t d,
                             const float *w, size_t ds, size_t *dt_out) {
    size_t dt  = (t + ds - 1u) / ds;
    float *out = (float *)calloc(dt * d, sizeof(float));
    if (!out) {
        *dt_out = 0;
        return NULL;
    }
    for (size_t i = 0; i < dt; ++i) {
        float *orow = out + i * d;
        for (size_t k = 0; k < ds; ++k) {
            size_t s = i * ds + k;
            if (s >= t) {
                s = t - 1u;
            }
            const float *srow = x + s * d;
            float wk = w[k];
            for (size_t c = 0; c < d; ++c) {
                orow[c] += wk * srow[c];
            }
        }
    }
    *dt_out = dt;
    return out;
}

static int zip_run_layers(const ZipLayer *layers, size_t n_layers, const TasrExec *ex,
                          float *x, size_t t, size_t d,
                          ZipLayerState *st, size_t left,
                          const uint8_t *masked, size_t pos_dim) {
    size_t np = left + 2u * t - 1u;
    float *pe = (float *)malloc(np * pos_dim * sizeof(float));
    if (!pe) {
        return -1;
    }
    float offset = (float)(left + t - 1u);
    for (size_t i = 0; i < np; ++i) {
        zip_rel_pe((float)i - offset, pos_dim, pe + i * pos_dim);
    }
    int rc = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        if (zip_layer_forward(&layers[l], ex, x, t, d, st ? &st[l] : NULL, left, masked, pe) != 0) {
            rc = -1;
            break;
        }
    }
    free(pe);
    return rc;
}

static int zip_stack_forward(const ZipStack *st, const TasrExec *ex,
                             float **x_io, size_t t,
                             ZipLayerState *states,
                             size_t left_full, const uint8_t *masked_full,
                             size_t pos_dim) {
    size_t d    = st->dim;
    size_t left = left_full / st->ds;
    if (st->ds == 1u) {
        uint8_t *masked = (uint8_t *)calloc(left + t, sizeof(uint8_t));
        if (!masked) {
            return -1;
        }
        for (size_t j = 0; j < left; ++j) {
            if (masked_full && j < left_full) {
                masked[j] = masked_full[j];
            }
        }
        int rc = zip_run_layers(st->layers, st->n_layers, ex, *x_io, t, d, states, left, masked, pos_dim);
        free(masked);
        return rc;
    }

    size_t dt = 0;
    float *y  = zip_downsample(*x_io, t, d, st->down, st->ds, &dt);
    if (!y) {
        return -1;
    }
    uint8_t *masked = (uint8_t *)calloc(left + dt, sizeof(uint8_t));
    if (!masked) {
        free(y);
        return -1;
    }
    for (size_t j = 0; j < left; ++j) {
        if (masked_full && j * st->ds < left_full) {
            masked[j] = masked_full[j * st->ds];
        }
    }
    int rc = zip_run_layers(st->layers, st->n_layers, ex, y, dt, d, states, left, masked, pos_dim);
    free(masked);
    if (rc != 0) {
        free(y);
        return -1;
    }
    float *up = (float *)malloc(t * d * sizeof(float));
    if (!up) {
        free(y);
        return -1;
    }
    for (size_t i = 0; i < t; ++i) {
        memcpy(up + i * d, y + (i / st->ds) * d, d * sizeof(float));
    }
    free(y);
    zip_bypass(*x_io, up, st->combine, t, d);
    free(*x_io);
    *x_io = up;
    return 0;
}

/* -------------------------------------------------------------------------
 * Zipformer2 Front-end: Conv2dSubsampling + ConvNeXt
 * ------------------------------------------------------------------------- */
typedef struct {
    TasrLinear  c0;   /* 1 -> 8, 3x3 */
    TasrLinear  c1;   /* 8 -> 32, 3x3 stride 2 */
    TasrLinear  c2;   /* 32 -> 128, 3x3 stride (1, 2) */
    float      *dw_w; /* 7 x 7 x 128 (tap-major) */
    float      *dw_b; /* 128 */
    TasrLinear  pw1;
    TasrLinear  pw2;
    TasrLinear  out;  /* input order (f, c) */
    ZipBiasNorm norm;
} ZipEmbed;

static void zip_embed_free(ZipEmbed *e) {
    if (!e) {
        return;
    }
    tasr_linear_free(&e->c0);
    tasr_linear_free(&e->c1);
    tasr_linear_free(&e->c2);
    free(e->dw_w);
    free(e->dw_b);
    tasr_linear_free(&e->pw1);
    tasr_linear_free(&e->pw2);
    tasr_linear_free(&e->out);
    zip_biasnorm_free(&e->norm);
    free(e);
}

typedef struct {
    const float      *x;
    size_t            f;
    size_t            cin;
    const TasrLinear *lin;
    size_t            st;
    size_t            sf;
    size_t            pf;
    size_t            to;
    size_t            fo;
    size_t            tb;
    float            *y_mid;
    _Atomic int       oom;
} ZipConv3Ctx;

static void zip_conv3_task(void *ctx_ptr, size_t blk) {
    ZipConv3Ctx *ctx = (ZipConv3Ctx *)ctx_ptr;
    size_t i0 = blk * ctx->tb;
    size_t nb = ctx->to - i0;
    if (nb > ctx->tb) {
        nb = ctx->tb;
    }
    size_t cin   = ctx->cin;
    size_t fo    = ctx->fo;
    size_t n     = ctx->lin->n;
    size_t col_w = 9u * cin;

    float *col = (float *)calloc(nb * fo * col_w, sizeof(float));
    float *yb  = (float *)malloc(nb * fo * n * sizeof(float));
    if (!col || !yb) {
        free(col);
        free(yb);
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }
    for (size_t i = i0; i < i0 + nb; ++i) {
        for (size_t j = 0; j < fo; ++j) {
            float *row = col + ((i - i0) * fo + j) * col_w;
            for (size_t a = 0; a < 3u; ++a) {
                size_t tt = i * ctx->st + a;
                for (size_t b = 0; b < 3u; ++b) {
                    ptrdiff_t ff = (ptrdiff_t)(j * ctx->sf + b) - (ptrdiff_t)ctx->pf;
                    float *dst   = row + (a * 3u + b) * cin;
                    if (ff >= 0 && (size_t)ff < ctx->f) {
                        memcpy(dst, ctx->x + (tt * ctx->f + (size_t)ff) * cin, cin * sizeof(float));
                    }
                }
            }
        }
    }
    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_linear_apply_into(&serial, ctx->lin, col, nb * fo, yb);
    tasr_swoosh_r_inplace(yb, nb * fo * n);
    memcpy(ctx->y_mid + i0 * fo * n, yb, nb * fo * n * sizeof(float));
    free(col);
    free(yb);
}

static float *zip_conv3(const TasrExec *ex, const float *x, size_t t, size_t f,
                        size_t cin, const TasrLinear *lin,
                        size_t st, size_t sf, size_t pf, size_t pad,
                        size_t *to_out, size_t *fo_out) {
    if (t < 3u || f + 2u * pf < 3u) {
        *to_out = 0;
        *fo_out = 0;
        return NULL;
    }
    size_t to = (t - 3u) / st + 1u;
    size_t fo = (f + 2u * pf - 3u) / sf + 1u;
    size_t n  = lin->n;
    size_t tb = (size_t)(1u << 18) / (fo * 9u * cin);
    if (tb < 1u) {
        tb = 1u;
    }
    float *y = (float *)calloc((to + 2u * pad) * fo * n, sizeof(float));
    if (!y) {
        *to_out = 0;
        *fo_out = 0;
        return NULL;
    }
    ZipConv3Ctx ctx;
    ctx.x     = x;
    ctx.f     = f;
    ctx.cin   = cin;
    ctx.lin   = lin;
    ctx.st    = st;
    ctx.sf    = sf;
    ctx.pf    = pf;
    ctx.to    = to;
    ctx.fo    = fo;
    ctx.tb    = tb;
    ctx.y_mid = y + pad * fo * n;
    atomic_init(&ctx.oom, 0);
    size_t nb = (to + tb - 1u) / tb;
    tasr_exec_run(ex, nb, to * fo * 9u * cin * n, zip_conv3_task, &ctx);
    if (atomic_load_explicit(&ctx.oom, memory_order_relaxed)) {
        free(y);
        *to_out = 0;
        *fo_out = 0;
        return NULL;
    }
    *to_out = to;
    *fo_out = fo;
    return y;
}

static float *zip_embed_convs(const ZipEmbed *emb, const TasrExec *ex,
                              const float *feats, size_t t, size_t pad, size_t *tc_out) {
    size_t t0 = 0, f0 = 0;
    float *x0 = zip_conv3(ex, feats, t, 80u, 1u, &emb->c0, 1u, 1u, 1u, 0u, &t0, &f0);
    if (!x0) {
        *tc_out = 0;
        return NULL;
    }
    size_t t1 = 0, f1 = 0;
    float *x1 = zip_conv3(ex, x0, t0, f0, 8u, &emb->c1, 2u, 2u, 0u, 0u, &t1, &f1);
    free(x0);
    if (!x1) {
        *tc_out = 0;
        return NULL;
    }
    size_t tc = 0, f2 = 0;
    float *x2 = zip_conv3(ex, x1, t1, f1, 32u, &emb->c2, 1u, 2u, 0u, pad, &tc, &f2);
    free(x1);
    *tc_out = tc;
    return x2;
}

typedef struct {
    const ZipEmbed *emb;
    const float    *rows;
    size_t          t;
    size_t          tb;
    float          *z;
    _Atomic int     oom;
} ZipConvNextCtx;

static void zip_convnext_task(void *ctx_ptr, size_t blk) {
    ZipConvNextCtx *ctx = (ZipConvNextCtx *)ctx_ptr;
    const ZipEmbed *emb = ctx->emb;
    const size_t row    = (size_t)ZIP_FW * (size_t)ZIP_C3;
    size_t i0 = blk * ctx->tb;
    size_t nb = ctx->t - i0;
    if (nb > ctx->tb) {
        nb = ctx->tb;
    }
    float *y  = (float *)malloc(nb * row * sizeof(float));
    float *h  = (float *)malloc(nb * (size_t)ZIP_FW * emb->pw1.n * sizeof(float));
    float *zb = (float *)malloc(nb * row * sizeof(float));
    if (!y || !h || !zb) {
        free(y);
        free(h);
        free(zb);
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }
    const float *w_ptrs[49];
    const float *x_ptrs[49];
    for (size_t i = i0; i < i0 + nb; ++i) {
        for (size_t f = 0; f < ZIP_FW; ++f) {
            float *a  = y + (i - i0) * row + f * ZIP_C3;
            size_t f0 = (f < 3u) ? (3u - f) : 0u;
            size_t f1 = (ZIP_FW + 3u - f < 7u) ? (ZIP_FW + 3u - f) : 7u;
            size_t nt = 0;
            for (size_t dt = 0; dt < 7u; ++dt) {
                const float *r_dt = ctx->rows + (i + dt) * row;
                for (size_t df = f0; df < f1; ++df) {
                    size_t ff = f + df - 3u;
                    w_ptrs[nt] = emb->dw_w + (dt * 7u + df) * ZIP_C3;
                    x_ptrs[nt] = r_dt + ff * ZIP_C3;
                    nt++;
                }
            }
            tasr_taps(a, ZIP_C3, emb->dw_b, w_ptrs, x_ptrs, nt);
        }
    }
    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_linear_apply_into(&serial, &emb->pw1, y, nb * ZIP_FW, h);
    tasr_swoosh_l_inplace(h, nb * ZIP_FW * emb->pw1.n);
    tasr_linear_apply_into(&serial, &emb->pw2, h, nb * ZIP_FW, zb);
    zip_add_inplace(zb, ctx->rows + (3u + i0) * row, nb * row);
    memcpy(ctx->z + i0 * row, zb, nb * row * sizeof(float));
    free(y);
    free(h);
    free(zb);
}

static float *zip_embed_convnext(const ZipEmbed *emb, const TasrExec *ex,
                                 const float *rows, size_t t_in) {
    if (t_in <= 6u) {
        return NULL;
    }
    size_t t   = t_in - 6u;
    size_t row = (size_t)ZIP_FW * (size_t)ZIP_C3;
    size_t tb  = ZIP_RB / ZIP_FW;
    if (tb < 1u) {
        tb = 1u;
    }
    float *z = (float *)malloc(t * row * sizeof(float));
    if (!z) {
        return NULL;
    }
    ZipConvNextCtx ctx;
    ctx.emb  = emb;
    ctx.rows = rows;
    ctx.t    = t;
    ctx.tb   = tb;
    ctx.z    = z;
    atomic_init(&ctx.oom, 0);
    size_t nb   = (t + tb - 1u) / tb;
    size_t work = t * ZIP_FW * (2u * ZIP_C3 * emb->pw1.n + 49u * ZIP_C3);
    tasr_exec_run(ex, nb, work, zip_convnext_task, &ctx);
    if (atomic_load_explicit(&ctx.oom, memory_order_relaxed)) {
        free(z);
        return NULL;
    }
    return z;
}

static float *zip_embed_finish(const ZipEmbed *emb, const TasrExec *ex,
                               const float *x, size_t t) {
    float *y = (float *)malloc(t * emb->out.n * sizeof(float));
    if (!y) {
        return NULL;
    }
    tasr_linear_apply_into(ex, &emb->out, x, t, y);
    zip_biasnorm_apply(&emb->norm, y, t);
    return y;
}

/* -------------------------------------------------------------------------
 * Decoder, Joiner, LSTM, DecConv2, EOU Head
 * ------------------------------------------------------------------------- */
typedef struct {
    int     is_i8;
    size_t  vocab;
    size_t  d;
    float  *f32; /* vocab * d (when !is_i8) */
    int8_t *q;   /* vocab * d (when is_i8) */
    float  *s;   /* vocab (when is_i8) */
} ZipEmb;

static void zip_emb_free(ZipEmb *e) {
    free(e->f32);
    free(e->q);
    free(e->s);
    memset(e, 0, sizeof(*e));
}

static void zip_emb_row_into(const ZipEmb *e, uint32_t id, float *out) {
    size_t d   = e->d;
    size_t idx = (size_t)id;
    if (!e->is_i8) {
        memcpy(out, e->f32 + idx * d, d * sizeof(float));
    } else {
        float sc = e->s[idx];
        const int8_t *qr = e->q + idx * d;
        for (size_t i = 0; i < d; ++i) {
            out[i] = (float)qr[i] * sc;
        }
    }
}

typedef struct {
    size_t     k2;
    float     *dw_w; /* dec_dim * k2 */
    float     *dw_b; /* dec_dim */
    TasrLinear lin_in;
    TasrLinear lin_out;
    float      gate;
} ZipDecConv2;

static void zip_dec_conv2_free(ZipDecConv2 *c2) {
    if (!c2) {
        return;
    }
    free(c2->dw_w);
    free(c2->dw_b);
    tasr_linear_free(&c2->lin_in);
    tasr_linear_free(&c2->lin_out);
    free(c2);
}

typedef struct {
    TasrLinear ih;   /* 4H x D, bias = b_ih + b_hh */
    TasrLinear hh;   /* 4H x H */
    TasrLinear proj; /* D x H */
    float      gate;
    size_t     hidden;
} ZipLstm;

static void zip_lstm_free(ZipLstm *l) {
    if (!l) {
        return;
    }
    tasr_linear_free(&l->ih);
    tasr_linear_free(&l->hh);
    tasr_linear_free(&l->proj);
    free(l);
}

static int zip_lstm_step(const ZipLstm *l, const TasrExec *ex,
                         const float *x, float *h, float *c) {
    size_t n = l->hidden;
    float *g = (float *)malloc(4u * n * sizeof(float));
    float *r = (float *)malloc(4u * n * sizeof(float));
    if (!g || !r) {
        free(g);
        free(r);
        return -1;
    }
    tasr_linear_apply_into(ex, &l->ih, x, 1u, g);
    tasr_linear_apply_into(ex, &l->hh, h, 1u, r);
    for (size_t j = 0; j < 4u * n; ++j) {
        g[j] += r[j];
    }
    for (size_t j = 0; j < n; ++j) {
        float gi = tasr_sigmoid(g[j]);
        float gf = tasr_sigmoid(g[n + j]);
        float gg = tasr_tanh(g[2u * n + j]);
        float go = tasr_sigmoid(g[3u * n + j]);
        c[j] = gf * c[j] + gi * gg;
        h[j] = go * tasr_tanh(c[j]);
    }
    free(g);
    free(r);
    return 0;
}

typedef struct {
    TasrLinear lin;
    uint32_t  *ids;
    size_t     n_ids;
} ZipJoinerLang;

typedef struct {
    TasrLinear     enc;
    TasrLinear     dec;
    ZipJoinerLang *out;
    size_t         n_langs;
} ZipJoiner;

static void zip_joiner_free(ZipJoiner *j) {
    tasr_linear_free(&j->enc);
    tasr_linear_free(&j->dec);
    if (j->out) {
        for (size_t k = 0; k < j->n_langs; ++k) {
            tasr_linear_free(&j->out[k].lin);
            free(j->out[k].ids);
        }
        free(j->out);
    }
    memset(j, 0, sizeof(*j));
}

typedef struct {
    TasrLinear e;
    float     *pos; /* HEAD_K * hd */
    TasrLinear att;
    TasrLinear d;
    TasrLinear out0;
    TasrLinear out2;
} ZipHead;

static void zip_head_free(ZipHead *h) {
    if (!h) {
        return;
    }
    tasr_linear_free(&h->e);
    free(h->pos);
    tasr_linear_free(&h->att);
    tasr_linear_free(&h->d);
    tasr_linear_free(&h->out0);
    tasr_linear_free(&h->out2);
    free(h);
}

static int zip_head_load(const TasrTzfFile *tf, size_t enc_dim, size_t dec_dim,
                         ZipHead **out_head, char *err, size_t cap) {
    *out_head = NULL;
    if (!tasr_tzf_find(tf, "eou_head.e.0.weight")) {
        return 0;
    }
    ZipHead *h = (ZipHead *)calloc(1, sizeof(*h));
    if (!h) {
        zip_set_err(err, cap, "model file: out of memory");
        return -1;
    }
    if (zip_load_linear_checked(tf, "eou_head.e.0", 1, 0, 0, enc_dim, &h->e, err, cap) != 0) {
        goto fail;
    }
    size_t hd = h->e.n;
    if (zip_load_linear_checked(tf, "eou_head.d.0", 1, 0, 0, dec_dim, &h->d, err, cap) != 0 ||
        zip_load_linear_checked(tf, "eou_head.out.0", 1, 0, 0, 2u * hd + h->d.n, &h->out0, err, cap) != 0 ||
        zip_load_vec_exact(tf, "eou_head.pos", ZIP_HEAD_K * hd, &h->pos, err, cap) != 0 ||
        zip_load_linear_checked(tf, "eou_head.att", 1, 1, 1u, hd, &h->att, err, cap) != 0 ||
        zip_load_linear_checked(tf, "eou_head.out.2", 1, 0, 0, h->out0.n, &h->out2, err, cap) != 0) {
        goto fail;
    }
    *out_head = h;
    return 0;

fail:
    zip_head_free(h);
    return -1;
}

static int zip_head_prob(const ZipHead *head, const TasrExec *ex,
                         const float *enc_last, size_t enc_dim, size_t valid,
                         const float *dec_y, float *p_out) {
    const size_t k = ZIP_HEAD_K;
    if (valid < 1u) {
        valid = 1u;
    }
    if (valid > k) {
        valid = k;
    }
    size_t hd = head->e.n;
    size_t dn = head->d.n;
    size_t o0 = head->out0.n;
    size_t o2 = head->out2.n;

    float *h   = (float *)malloc(valid * hd * sizeof(float));
    float *sc  = (float *)malloc(valid * sizeof(float));
    float *wts = (float *)malloc(valid * sizeof(float));
    float *x   = (float *)calloc(2u * hd + dn, sizeof(float));
    float *y0  = (float *)malloc(o0 * sizeof(float));
    float *y2  = (float *)malloc(o2 * sizeof(float));
    if (!h || !sc || !wts || !x || !y0 || !y2) {
        free(h);
        free(sc);
        free(wts);
        free(x);
        free(y0);
        free(y2);
        return -1;
    }

    tasr_linear_apply_into(ex, &head->e, enc_last + (k - valid) * enc_dim, valid, h);
    tasr_gelu_inplace(h, valid * hd);
    for (size_t i = 0; i < valid; ++i) {
        zip_add_inplace(h + i * hd, head->pos + (k - valid + i) * hd, hd);
    }
    tasr_linear_apply_into(ex, &head->att, h, valid, sc);
    zip_softmax_vec(sc, wts, valid);
    for (size_t i = 0; i < valid; ++i) {
        float w = wts[i];
        const float *row = h + i * hd;
        for (size_t j = 0; j < hd; ++j) {
            x[j] += w * row[j];
        }
    }
    memcpy(x + hd, h + (valid - 1u) * hd, hd * sizeof(float));
    tasr_linear_apply_into(ex, &head->d, dec_y, 1u, x + 2u * hd);
    tasr_gelu_inplace(x + 2u * hd, dn);
    tasr_linear_apply_into(ex, &head->out0, x, 1u, y0);
    tasr_gelu_inplace(y0, o0);
    tasr_linear_apply_into(ex, &head->out2, y0, 1u, y2);
    *p_out = tasr_sigmoid(y2[0]);

    free(h);
    free(sc);
    free(wts);
    free(x);
    free(y0);
    free(y2);
    return 0;
}

/* -------------------------------------------------------------------------
 * Language metadata helpers
 * ------------------------------------------------------------------------- */
static void zip_lang_info_free(TasrLangInfo *l) {
    free(l->code);
    free(l->ends);
    free(l->trim);
    free(l->own_chars);
    memset(l, 0, sizeof(*l));
}

static int zip_decode_codepoints(const char *s, uint32_t **arr_out, size_t *n_out) {
    *arr_out = NULL;
    *n_out   = 0;
    if (!s || !s[0]) {
        return 0;
    }
    size_t slen = strlen(s);
    uint32_t *arr = (uint32_t *)malloc(slen * sizeof(uint32_t));
    if (!arr) {
        return -1;
    }
    size_t pos = 0, cnt = 0;
    while (pos < slen) {
        uint32_t cp = 0;
        int adv = tasr_utf8_decode(s + pos, slen - pos, &cp);
        if (adv <= 0) {
            pos++;
            continue;
        }
        arr[cnt++] = cp;
        pos += (size_t)adv;
    }
    *arr_out = arr;
    *n_out   = cnt;
    return 0;
}

static int zip_load_legacy_langs(const TasrTzfFile *tf, size_t n,
                                 TasrLangInfo **out_langs, char *err, size_t cap) {
    static const char *const V2[9] = {"en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"};
    TasrLangInfo *langs = (TasrLangInfo *)calloc(n, sizeof(TasrLangInfo));
    if (!langs) {
        zip_set_err(err, cap, "model file: out of memory");
        return -1;
    }
    int32_t dummy = 0;
    int has_lang0 = (tasr_tzf_cfg_get(tf, "lang.0", &dummy) == 0);
    for (size_t k = 0; k < n; ++k) {
        const char *code = NULL;
        if (has_lang0) {
            char key[32];
            size_t idx = 0;
            snprintf(key, sizeof(key), "lang.%zu", k);
            if (zip_cfg_range(tf, key, 0u, 8u, &idx, err, cap) != 0) {
                goto fail;
            }
            code = V2[idx];
        } else if (n == 3u) {
            static const char *const L3[3] = {"en", "ru", "uk"};
            code = L3[k];
        } else if (n == 4u) {
            static const char *const L4[4] = {"en", "es", "it", "pt"};
            code = L4[k];
        } else {
            zip_set_err(err, cap, "model file: unknown language set");
            goto fail;
        }
        langs[k].code      = zip_strdup(code);
        langs[k].full_stop = '.';
        langs[k].units     = TASR_UNITS_WORD;
        if (!langs[k].code) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        if (strcmp(code, "uk") == 0) {
            langs[k].own_chars = (uint32_t *)malloc(2u * sizeof(uint32_t));
            if (!langs[k].own_chars) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            langs[k].own_chars[0] = 0x0491u; /* ґ */
            langs[k].own_chars[1] = 0x0490u; /* Ґ */
            langs[k].n_own        = 2u;
        } else if (strcmp(code, "km") == 0) {
            langs[k].full_stop  = 0x17D4u; /* ។ */
            langs[k].has_quotes = 1;
            langs[k].q_open     = 0x201Cu; /* “ */
            langs[k].q_close    = 0x201Du; /* ” */
            langs[k].units      = TASR_UNITS_KHMER;
        }
    }
    *out_langs = langs;
    return 0;

fail:
    for (size_t k = 0; k < n; ++k) {
        zip_lang_info_free(&langs[k]);
    }
    free(langs);
    return -1;
}

static int zip_load_file_langs(const TasrTzfFile *tf, size_t n,
                               TasrLangInfo **out_langs, char *err, size_t cap) {
    TasrLangInfo *langs = (TasrLangInfo *)calloc(n, sizeof(TasrLangInfo));
    if (!langs) {
        zip_set_err(err, cap, "model file: out of memory");
        return -1;
    }
    for (size_t k = 0; k < n; ++k) {
        char key[64];
        snprintf(key, sizeof(key), "lang.%zu", k);
        const char *code = tasr_tzf_text_get(tf, key);
        if (!code || !code[0]) {
            zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
            goto fail;
        }
        langs[k].code      = zip_strdup(code);
        langs[k].full_stop = '.';
        langs[k].units     = TASR_UNITS_WORD;
        if (!langs[k].code) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        snprintf(key, sizeof(key), "lang.%zu.full_stop", k);
        const char *fs = tasr_tzf_text_get(tf, key);
        if (fs && fs[0]) {
            uint32_t cp = 0;
            if (tasr_utf8_decode(fs, strlen(fs), &cp) > 0) {
                langs[k].full_stop = cp;
            }
        }

        snprintf(key, sizeof(key), "lang.%zu.quotes", k);
        const char *qs = tasr_tzf_text_get(tf, key);
        if (qs && qs[0]) {
            size_t qlen = strlen(qs);
            uint32_t c0 = 0, c1 = 0;
            int a0 = tasr_utf8_decode(qs, qlen, &c0);
            if (a0 > 0 && (size_t)a0 < qlen) {
                int a1 = tasr_utf8_decode(qs + a0, qlen - (size_t)a0, &c1);
                if (a1 > 0) {
                    langs[k].has_quotes = 1;
                    langs[k].q_open     = c0;
                    langs[k].q_close    = c1;
                }
            }
        }

        snprintf(key, sizeof(key), "lang.%zu.own", k);
        if (zip_decode_codepoints(tasr_tzf_text_get(tf, key), &langs[k].own_chars, &langs[k].n_own) != 0) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        snprintf(key, sizeof(key), "lang.%zu.syllables", k);
        if (tasr_tzf_cfg_or(tf, key, 0) != 0) {
            langs[k].units = TASR_UNITS_KHMER;
        }

        snprintf(key, sizeof(key), "lang.%zu.units", k);
        const char *us = tasr_tzf_text_get(tf, key);
        if (us) {
            if (strcmp(us, "char") == 0) {
                langs[k].units = TASR_UNITS_CHAR;
            } else if (strcmp(us, "khmer") == 0) {
                langs[k].units = TASR_UNITS_KHMER;
            } else if (strcmp(us, "word") == 0) {
                langs[k].units = TASR_UNITS_WORD;
            } else {
                zip_set_err(err, cap, "model file: unknown lang.K.units");
                goto fail;
            }
        }

        snprintf(key, sizeof(key), "lang.%zu.ends", k);
        if (zip_decode_codepoints(tasr_tzf_text_get(tf, key), &langs[k].ends, &langs[k].n_ends) != 0) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        snprintf(key, sizeof(key), "lang.%zu.trim", k);
        if (zip_decode_codepoints(tasr_tzf_text_get(tf, key), &langs[k].trim, &langs[k].n_trim) != 0) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
    }
    *out_langs = langs;
    return 0;

fail:
    for (size_t k = 0; k < n; ++k) {
        zip_lang_info_free(&langs[k]);
    }
    free(langs);
    return -1;
}

static int zip_parse_prob(const char *s, float *out) {
    if (!s || !s[0]) {
        return -1;
    }
    char *end = NULL;
    float v = strtof(s, &end);
    if (!end || end == s || *end != '\0' || !isfinite(v) || v < 0.0f || v > 1.0f) {
        return -1;
    }
    *out = v;
    return 0;
}

static int zip_parse_vad_thresholds(const TasrTzfFile *tf, float *on_out, float *off_out,
                                    char *err, size_t cap) {
    const char *s_on  = tasr_tzf_text_get(tf, "vad_on");
    const char *s_off = tasr_tzf_text_get(tf, "vad_off");
    float vad_on  = 0.5f;
    float vad_off = 0.35f;
    if (s_on) {
        if (zip_parse_prob(s_on, &vad_on) != 0) {
            zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
            return -1;
        }
        vad_off = vad_on * 0.7f;
    }
    if (s_off) {
        if (zip_parse_prob(s_off, &vad_off) != 0) {
            zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
            return -1;
        }
    }
    if (vad_off > vad_on) {
        zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
        return -1;
    }
    *on_out  = vad_on;
    *off_out = vad_off;
    return 0;
}

static int zip_cp_in_list(uint32_t cp, const uint32_t *list, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (list[i] == cp) {
            return 1;
        }
    }
    return 0;
}

static int zip_piece_has_any_cp(const char *piece, const uint32_t *cps, size_t n_cps) {
    if (!piece || n_cps == 0u) {
        return 0;
    }
    size_t len = strlen(piece);
    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = 0;
        int adv = tasr_utf8_decode(piece + pos, len - pos, &cp);
        if (adv <= 0) {
            pos++;
            continue;
        }
        if (zip_cp_in_list(cp, cps, n_cps)) {
            return 1;
        }
        pos += (size_t)adv;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Top-level TasrCoreModel
 * ------------------------------------------------------------------------- */
struct TasrCoreModel {
    ZipHead      *head;
    ZipEmbed     *embed;
    ZipStack     *stacks;
    size_t        n_stacks;
    float        *out_down;
    size_t        out_down_len;
    TasrZap      *zap;
    size_t        d0;
    size_t        enc_dim;
    float        *lang_vec;    /* n_langs * d0 */
    float        *lang_dec;    /* n_langs * dec_dim, or NULL */
    ZipEmb        dec_emb;
    float        *dec_conv;    /* packed (dec_dim/4)*k1*16 */
    size_t        dec_k1;
    ZipDecConv2  *dec_conv2;
    size_t        dec_dim;
    size_t        context;
    ZipJoiner     joiner;
    ZipLstm      *lstm;
    TasrLinear   *dur;
    size_t        pos_dim;
    size_t        left;
    size_t        chunk;
    char        **pieces;
    size_t        n_pieces;
    TasrLangInfo *langs;
    size_t        n_langs;
    float         vad_on;
    float         vad_off;
    size_t        max_symbols;
    TasrFbank     fb;
    int           fb_ready;
};

void tasr_core_free(TasrCoreModel *m) {
    if (!m) {
        return;
    }
    zip_head_free(m->head);
    zip_embed_free(m->embed);
    if (m->stacks) {
        for (size_t s = 0; s < m->n_stacks; ++s) {
            zip_stack_free(&m->stacks[s]);
        }
        free(m->stacks);
    }
    free(m->out_down);
    tasr_zap_free(m->zap);
    free(m->lang_vec);
    free(m->lang_dec);
    zip_emb_free(&m->dec_emb);
    free(m->dec_conv);
    zip_dec_conv2_free(m->dec_conv2);
    zip_joiner_free(&m->joiner);
    zip_lstm_free(m->lstm);
    if (m->dur) {
        tasr_linear_free(m->dur);
        free(m->dur);
    }
    if (m->pieces) {
        for (size_t i = 0; i < m->n_pieces; ++i) {
            free(m->pieces[i]);
        }
        free(m->pieces);
    }
    if (m->langs) {
        for (size_t i = 0; i < m->n_langs; ++i) {
            zip_lang_info_free(&m->langs[i]);
        }
        free(m->langs);
    }
    if (m->fb_ready) {
        tasr_fbank_free(&m->fb);
    }
    free(m);
}

static size_t zip_read_max_symbols(void) {
    const char *env = getenv("MAX_SYMBOLS");
    if (env && env[0]) {
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end && *end == '\0' && v >= 1ul && v <= 64ul) {
            return (size_t)v;
        }
    }
    return 3u;
}

TasrCoreModel *tasr_core_load(const uint8_t *tzf_bytes, size_t len, char *err, size_t cap) {
    if (!tzf_bytes || len == 0) {
        zip_set_err(err, cap, "model file: truncated");
        return NULL;
    }
    TasrTzfFile tf;
    memset(&tf, 0, sizeof(tf));
    if (tasr_tzf_parse(tzf_bytes, len, &tf, err, cap) != 0) {
        return NULL;
    }

    TasrCoreModel *m = (TasrCoreModel *)calloc(1, sizeof(*m));
    if (!m) {
        tasr_tzf_free(&tf);
        zip_set_err(err, cap, "model file: out of memory");
        return NULL;
    }
    m->max_symbols = zip_read_max_symbols();
    if (tasr_fbank_init(&m->fb) != 0) {
        zip_set_err(err, cap, "model file: out of memory");
        goto fail;
    }
    m->fb_ready = 1;

    if (zip_cfg_range(&tf, "left_context", 0u, 1024u, &m->left, err, cap) != 0 ||
        zip_cfg_range(&tf, "chunk", 1u, 512u, &m->chunk, err, cap) != 0 ||
        zip_cfg_range(&tf, "context", 1u, 16u, &m->context, err, cap) != 0) {
        goto fail;
    }

    const char *arch_txt = tasr_tzf_text_get(&tf, "arch");
    int is_zap = (arch_txt && strcmp(arch_txt, "zapformer") == 0) ||
                 (tasr_tzf_cfg_or(&tf, "arch", 0) == 1);

    if (is_zap) {
        m->zap = tasr_zap_load(&tf, err, cap);
        if (!m->zap) {
            goto fail;
        }
        if (zip_cfg_range(&tf, "encoder_dim.0", 4u, 4096u, &m->d0, err, cap) != 0) {
            goto fail;
        }
        m->enc_dim = tasr_zap_enc_dim(m->zap);
        m->pos_dim = 0;
    } else {
        size_t ns = 0;
        if (zip_cfg_range(&tf, "n_stacks", 1u, 16u, &ns, err, cap) != 0 ||
            zip_cfg_range(&tf, "pos_dim", 2u, 1024u, &m->pos_dim, err, cap) != 0) {
            goto fail;
        }
        m->n_stacks = ns;
        m->stacks   = (ZipStack *)calloc(ns, sizeof(ZipStack));
        if (!m->stacks) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        for (size_t s = 0; s < ns; ++s) {
            char kbuf[96];
            size_t dim = 0, nl = 0, ds = 0, heads = 0, qd = 0, pd = 0, kernel = 0;
            snprintf(kbuf, sizeof(kbuf), "encoder_dim.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 4u, 4096u, &dim, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "num_encoder_layers.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 64u, &nl, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "downsampling_factor.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 64u, &ds, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "num_heads.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 64u, &heads, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "query_head_dim.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 1024u, &qd, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "pos_head_dim.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 1024u, &pd, err, cap) != 0) goto fail;
            snprintf(kbuf, sizeof(kbuf), "cnn_module_kernel.%zu", s);
            if (zip_cfg_range(&tf, kbuf, 1u, 255u, &kernel, err, cap) != 0) goto fail;

            size_t half = kernel / 2u + 1u;
            size_t hid  = 3u * dim / 4u;

            ZipStack *st = &m->stacks[s];
            st->dim      = dim;
            st->ds       = ds;
            st->n_layers = nl;
            st->layers   = (ZipLayer *)calloc(nl, sizeof(ZipLayer));
            if (!st->layers) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }

            char base[96];
            snprintf(base, sizeof(base), "encoder.encoders.%zu%s", s, ds == 1u ? "" : ".encoder");

            for (size_t l = 0; l < nl; ++l) {
                ZipLayer *ly = &st->layers[l];
                char p[128], kp[192], kp2[192];
                snprintf(p, sizeof(p), "%s.layers.%zu", base, l);

                /* self_attn_weights */
                ly->attn.heads = heads;
                ly->attn.qd    = qd;
                ly->attn.pd    = pd;
                snprintf(kp, sizeof(kp), "%s.self_attn_weights.in_proj", p);
                snprintf(kp2, sizeof(kp2), "%s.self_attn_weights.linear_pos", p);
                if (zip_load_linear_checked(&tf, kp, 1, 1, 2u * heads * qd + heads * pd, dim, &ly->attn.in_proj, err, cap) != 0 ||
                    zip_load_linear_checked(&tf, kp2, 0, 1, heads * pd, m->pos_dim, &ly->attn.pos, err, cap) != 0) {
                    goto fail;
                }

                /* feed_forward1 / 2 / 3 */
                ZipFF *ffs[3] = {&ly->ff1, &ly->ff2, &ly->ff3};
                static const char *const ff_names[3] = {"feed_forward1", "feed_forward2", "feed_forward3"};
                for (size_t fi = 0; fi < 3u; ++fi) {
                    snprintf(kp, sizeof(kp), "%s.%s.in_proj", p, ff_names[fi]);
                    snprintf(kp2, sizeof(kp2), "%s.%s.out_proj", p, ff_names[fi]);
                    if (zip_load_linear_checked(&tf, kp, 1, 0, 0, dim, &ffs[fi]->inp, err, cap) != 0 ||
                        zip_load_linear_checked(&tf, kp2, 1, 1, dim, ffs[fi]->inp.n, &ffs[fi]->out, err, cap) != 0) {
                        goto fail;
                    }
                }

                /* nonlin_attention */
                ly->nonlin.hid = hid;
                snprintf(kp, sizeof(kp), "%s.nonlin_attention.in_proj", p);
                snprintf(kp2, sizeof(kp2), "%s.nonlin_attention.out_proj", p);
                if (zip_load_linear_checked(&tf, kp, 1, 1, 3u * hid, dim, &ly->nonlin.inp, err, cap) != 0 ||
                    zip_load_linear_checked(&tf, kp2, 1, 1, dim, hid, &ly->nonlin.out, err, cap) != 0) {
                    goto fail;
                }

                /* self_attn1 / self_attn2 */
                ZipSelfAttn *sas[2] = {&ly->sa1, &ly->sa2};
                static const char *const sa_names[2] = {"self_attn1", "self_attn2"};
                for (size_t si = 0; si < 2u; ++si) {
                    sas[si]->heads = heads;
                    snprintf(kp, sizeof(kp), "%s.%s.in_proj", p, sa_names[si]);
                    snprintf(kp2, sizeof(kp2), "%s.%s.out_proj", p, sa_names[si]);
                    if (zip_load_linear_checked(&tf, kp, 1, 0, 0, dim, &sas[si]->inp, err, cap) != 0) {
                        goto fail;
                    }
                    if (sas[si]->inp.n % heads != 0u) {
                        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                        goto fail;
                    }
                    if (zip_load_linear_checked(&tf, kp2, 1, 1, dim, sas[si]->inp.n, &sas[si]->out, err, cap) != 0) {
                        goto fail;
                    }
                }

                /* conv_module1 / conv_module2 */
                ZipConv *cvs[2] = {&ly->conv1, &ly->conv2};
                static const char *const cv_names[2] = {"conv_module1", "conv_module2"};
                for (size_t ci = 0; ci < 2u; ++ci) {
                    ZipConv *cv = cvs[ci];
                    cv->dim    = dim;
                    cv->kernel = kernel;
                    snprintf(kp, sizeof(kp), "%s.%s.in_proj", p, cv_names[ci]);
                    if (zip_load_linear_checked(&tf, kp, 1, 1, 2u * dim, dim, &cv->inp, err, cap) != 0) {
                        goto fail;
                    }
                    float *sc = NULL;
                    snprintf(kp, sizeof(kp), "%s.%s.depthwise_conv.chunkwise_conv_scale", p, cv_names[ci]);
                    if (zip_load_vec_exact(&tf, kp, 2u * dim * kernel, &sc, err, cap) != 0) {
                        goto fail;
                    }
                    float *sl = zip_transpose_2d(sc, dim, kernel);
                    float *sr = zip_transpose_2d(sc + dim * kernel, dim, kernel);
                    free(sc);
                    cv->scale = (float *)malloc(2u * dim * kernel * sizeof(float));
                    if (!sl || !sr || !cv->scale) {
                        free(sl);
                        free(sr);
                        zip_set_err(err, cap, "model file: out of memory");
                        goto fail;
                    }
                    memcpy(cv->scale, sl, dim * kernel * sizeof(float));
                    memcpy(cv->scale + dim * kernel, sr, dim * kernel * sizeof(float));
                    free(sl);
                    free(sr);

                    float *cw_raw = NULL;
                    snprintf(kp, sizeof(kp), "%s.%s.depthwise_conv.causal_conv.weight", p, cv_names[ci]);
                    if (zip_load_vec_exact(&tf, kp, dim * half, &cw_raw, err, cap) != 0) {
                        goto fail;
                    }
                    cv->causal_w = zip_transpose_2d(cw_raw, dim, half);
                    free(cw_raw);
                    if (!cv->causal_w) {
                        zip_set_err(err, cap, "model file: out of memory");
                        goto fail;
                    }

                    snprintf(kp, sizeof(kp), "%s.%s.depthwise_conv.causal_conv.bias", p, cv_names[ci]);
                    if (zip_load_vec_exact(&tf, kp, dim, &cv->causal_b, err, cap) != 0) {
                        goto fail;
                    }

                    float *kw_raw = NULL;
                    snprintf(kp, sizeof(kp), "%s.%s.depthwise_conv.chunkwise_conv.weight", p, cv_names[ci]);
                    if (zip_load_vec_exact(&tf, kp, dim * kernel, &kw_raw, err, cap) != 0) {
                        goto fail;
                    }
                    cv->chunk_w = zip_transpose_2d(kw_raw, dim, kernel);
                    free(kw_raw);
                    if (!cv->chunk_w) {
                        zip_set_err(err, cap, "model file: out of memory");
                        goto fail;
                    }

                    snprintf(kp, sizeof(kp), "%s.%s.depthwise_conv.chunkwise_conv.bias", p, cv_names[ci]);
                    if (zip_load_vec_exact(&tf, kp, dim, &cv->chunk_b, err, cap) != 0) {
                        goto fail;
                    }

                    snprintf(kp, sizeof(kp), "%s.%s.out_proj", p, cv_names[ci]);
                    if (zip_load_linear_checked(&tf, kp, 1, 1, dim, dim, &cv->out, err, cap) != 0) {
                        goto fail;
                    }
                }

                /* norm, bypass, bypass_mid */
                snprintf(kp, sizeof(kp), "%s.norm", p);
                if (zip_biasnorm_load(&tf, kp, dim, &ly->norm, err, cap) != 0) {
                    goto fail;
                }
                snprintf(kp, sizeof(kp), "%s.bypass.bypass_scale", p);
                if (zip_load_vec_exact(&tf, kp, dim, &ly->bypass, err, cap) != 0) {
                    goto fail;
                }
                snprintf(kp, sizeof(kp), "%s.bypass_mid.bypass_scale", p);
                if (zip_load_vec_exact(&tf, kp, dim, &ly->bypass_mid, err, cap) != 0) {
                    goto fail;
                }

                if (l > 0u) {
                    if (ly->sa1.inp.n != st->layers[0].sa1.inp.n ||
                        ly->sa2.inp.n != st->layers[0].sa2.inp.n) {
                        zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                        goto fail;
                    }
                }
            }

            if (ds > 1u) {
                char kdown[96], kcomb[128];
                snprintf(kdown, sizeof(kdown), "encoder.encoders.%zu.downsample.bias", s);
                snprintf(kcomb, sizeof(kcomb), "encoder.encoders.%zu.out_combiner.bypass_scale", s);
                float *db = NULL;
                if (zip_load_vec_exact(&tf, kdown, ds, &db, err, cap) != 0) {
                    goto fail;
                }
                st->down = (float *)malloc(ds * sizeof(float));
                if (!st->down) {
                    free(db);
                    zip_set_err(err, cap, "model file: out of memory");
                    goto fail;
                }
                zip_softmax_vec(db, st->down, ds);
                free(db);
                if (zip_load_vec_exact(&tf, kcomb, dim, &st->combine, err, cap) != 0) {
                    goto fail;
                }
            }
        }

        m->d0      = m->stacks[0].dim;
        m->enc_dim = m->d0;
        for (size_t s = 0; s < ns; ++s) {
            if (m->stacks[s].dim > m->enc_dim) {
                m->enc_dim = m->stacks[s].dim;
            }
        }

        float *od_raw = NULL;
        if (zip_load_vec_range(&tf, "encoder.downsample_output.bias", 1u, 64u,
                               &od_raw, &m->out_down_len, err, cap) != 0) {
            goto fail;
        }
        m->out_down = (float *)malloc(m->out_down_len * sizeof(float));
        if (!m->out_down) {
            free(od_raw);
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        zip_softmax_vec(od_raw, m->out_down, m->out_down_len);
        free(od_raw);

        /* Zipformer2 Embed */
        m->embed = (ZipEmbed *)calloc(1, sizeof(ZipEmbed));
        if (!m->embed) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        const TasrTzfTensor *ot = tasr_tzf_find(&tf, "encoder_embed.out.weight");
        if (!ot) {
            zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
            goto fail;
        }
        const size_t ok = (size_t)ZIP_FW * (size_t)ZIP_C3;
        size_t ocols = 1u;
        for (uint8_t d = 1; d < ot->ndims; ++d) {
            ocols *= ot->dims[d];
        }
        if (ot->ndims < 2 || ot->dims[0] != m->d0 || ocols != ok) {
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
        if (zip_load_vec_exact(&tf, "encoder_embed.out.bias", m->d0, &m->embed->out.bias, err, cap) != 0) {
            goto fail;
        }
        m->embed->out.n = m->d0;
        m->embed->out.k = ok;
        if (ot->is_int && ot->bits == 8 && ot->row_padded == ok && ot->group == ok) {
            int8_t *w_rows = (int8_t *)malloc(m->d0 * ok * sizeof(int8_t));
            float *scales  = NULL;
            size_t n_sc    = 0;
            if (!w_rows || tasr_tzf_tensor_scales(&tf, ot, &scales, &n_sc) != 0 || n_sc < m->d0) {
                free(w_rows);
                free(scales);
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            for (size_t j = 0; j < m->d0; ++j) {
                for (size_t p = 0; p < ok; ++p) {
                    size_t src_p = (p % ZIP_C3) * ZIP_FW + (p / ZIP_C3);
                    w_rows[j * ok + p] = tasr_tzf_int_code(&tf, ot, j, src_p);
                }
            }
            int rc = tasr_quantf_build(&m->embed->out.qf, m->d0, ok, w_rows, scales);
            free(w_rows);
            free(scales);
            if (rc != 0) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            m->embed->out.kind = TASR_LIN_QUANTF;
        } else {
            float *ow = NULL;
            size_t n_ow = 0;
            if (tasr_tzf_tensor_f32(&tf, ot, &ow, &n_ow) != 0 || n_ow != m->d0 * ok) {
                free(ow);
                zip_set_err(err, cap, "model file: failed to unpack embed.out");
                goto fail;
            }
            float *ow2 = (float *)malloc(m->d0 * ok * sizeof(float));
            if (!ow2) {
                free(ow);
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            for (size_t j = 0; j < m->d0; ++j) {
                for (size_t p = 0; p < ok; ++p) {
                    size_t src_p = (p % ZIP_C3) * ZIP_FW + (p / ZIP_C3);
                    ow2[j * ok + p] = ow[j * ok + src_p];
                }
            }
            free(ow);
            int rc = tasr_packed_from_rows(&m->embed->out.f32, ow2, m->d0, ok);
            free(ow2);
            if (rc != 0) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            m->embed->out.kind = TASR_LIN_F32;
        }

        if (zip_load_conv_linear(&tf, "encoder_embed.conv.0", 8u, 1u, &m->embed->c0, err, cap) != 0 ||
            zip_load_conv_linear(&tf, "encoder_embed.conv.4", 32u, 8u, &m->embed->c1, err, cap) != 0 ||
            zip_load_conv_linear(&tf, "encoder_embed.conv.7", ZIP_C3, 32u, &m->embed->c2, err, cap) != 0) {
            goto fail;
        }
        float *dw_raw = NULL;
        if (zip_load_vec_exact(&tf, "encoder_embed.convnext.depthwise_conv.weight", ZIP_C3 * 49u, &dw_raw, err, cap) != 0) {
            goto fail;
        }
        m->embed->dw_w = zip_transpose_2d(dw_raw, ZIP_C3, 49u);
        free(dw_raw);
        if (!m->embed->dw_w ||
            zip_load_vec_exact(&tf, "encoder_embed.convnext.depthwise_conv.bias", ZIP_C3, &m->embed->dw_b, err, cap) != 0 ||
            zip_load_linear_checked(&tf, "encoder_embed.convnext.pointwise_conv1", 1, 0, 0, ZIP_C3, &m->embed->pw1, err, cap) != 0 ||
            zip_load_linear_checked(&tf, "encoder_embed.convnext.pointwise_conv2", 1, 1, ZIP_C3, m->embed->pw1.n, &m->embed->pw2, err, cap) != 0 ||
            zip_biasnorm_load(&tf, "encoder_embed.out_norm", m->d0, &m->embed->norm, err, cap) != 0) {
            goto fail;
        }
    }

    /* Languages */
    if (zip_cfg_range(&tf, "n_langs", 1u, 256u, &m->n_langs, err, cap) != 0) {
        goto fail;
    }
    if (tf.n_text == 0u) {
        if (zip_load_legacy_langs(&tf, m->n_langs, &m->langs, err, cap) != 0) {
            goto fail;
        }
    } else {
        if (zip_load_file_langs(&tf, m->n_langs, &m->langs, err, cap) != 0) {
            goto fail;
        }
    }

    /* lang_embed.weight */
    {
        const TasrTzfTensor *lt = tasr_tzf_find(&tf, "lang_embed.weight");
        if (!lt) {
            zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
            goto fail;
        }
        float *le = NULL;
        size_t n_le = 0;
        if (tasr_tzf_tensor_f32(&tf, lt, &le, &n_le) != 0) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        if (n_le < m->n_langs * m->d0) {
            free(le);
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
        m->lang_vec = le;
    }

    /* Decoder embedding */
    size_t emb_vocab = 0;
    {
        const TasrTzfTensor *dt = tasr_tzf_find(&tf, "decoder.embedding.weight");
        if (!dt) {
            zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
            goto fail;
        }
        size_t dec_dim = 1u;
        for (uint8_t d = 1; d < dt->ndims; ++d) {
            dec_dim *= dt->dims[d];
        }
        if (dt->ndims < 2 || dt->dims[0] == 0 || dec_dim == 0 || (dec_dim % 4u) != 0u) {
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
        emb_vocab      = dt->dims[0];
        m->dec_dim     = dec_dim;
        m->dec_emb.vocab = emb_vocab;
        m->dec_emb.d     = dec_dim;
        if (dt->is_int && dt->bits == 8 && dt->row_padded == dec_dim && dt->group == dec_dim) {
            m->dec_emb.is_i8 = 1;
            m->dec_emb.q = (int8_t *)malloc(emb_vocab * dec_dim * sizeof(int8_t));
            size_t n_sc = 0;
            if (!m->dec_emb.q || tasr_tzf_tensor_scales(&tf, dt, &m->dec_emb.s, &n_sc) != 0 || n_sc < emb_vocab) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            for (size_t r = 0; r < emb_vocab; ++r) {
                for (size_t c = 0; c < dec_dim; ++c) {
                    m->dec_emb.q[r * dec_dim + c] = tasr_tzf_int_code(&tf, dt, r, c);
                }
            }
        } else {
            size_t n_f = 0;
            if (tasr_tzf_tensor_f32(&tf, dt, &m->dec_emb.f32, &n_f) != 0 || n_f != emb_vocab * dec_dim) {
                zip_set_err(err, cap, "model file: failed to unpack decoder.embedding.weight");
                goto fail;
            }
        }
    }

    /* Decoder conv1 (+ optional DecConv2) */
    size_t dec_conv2_k = 0;
    {
        int32_t tmp = 0;
        if (tasr_tzf_cfg_get(&tf, "dec_conv2_k", &tmp) == 0) {
            if (zip_cfg_range(&tf, "dec_conv2_k", 0u, 16u, &dec_conv2_k, err, cap) != 0) {
                goto fail;
            }
        }
        size_t k1 = m->context;
        if (dec_conv2_k > 1u) {
            if (m->context < dec_conv2_k - 1u) {
                zip_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
                goto fail;
            }
            k1 = m->context - (dec_conv2_k - 1u);
            if (k1 == 0u || (m->dec_dim % 2u) != 0u) {
                zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                goto fail;
            }
        }
        m->dec_k1 = k1;
        float *raw = NULL;
        if (zip_load_vec_exact(&tf, "decoder.conv.weight", m->dec_dim * 4u * k1, &raw, err, cap) != 0) {
            goto fail;
        }
        /* Pack into ((g * k1 + k) * 4 + i) * 4 + (o % 4) for tasr_dec_conv_g4 (dec_dim % 4 == 0 guaranteed). */
        size_t ng = m->dec_dim / 4u;
        m->dec_conv = (float *)malloc(ng * k1 * 16u * sizeof(float));
        if (!m->dec_conv) {
            free(raw);
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        for (size_t g = 0; g < ng; ++g) {
            for (size_t l = 0; l < 4u; ++l) {
                size_t o = g * 4u + l;
                for (size_t i = 0; i < 4u; ++i) {
                    for (size_t k = 0; k < k1; ++k) {
                        m->dec_conv[(g * k1 + k) * 16u + i * 4u + l] = raw[(o * 4u + i) * k1 + k];
                    }
                }
            }
        }
        free(raw);

        if (dec_conv2_k > 1u) {
            m->dec_conv2 = (ZipDecConv2 *)calloc(1, sizeof(ZipDecConv2));
            if (!m->dec_conv2) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            m->dec_conv2->k2 = dec_conv2_k;
            if (zip_load_vec_exact(&tf, "decoder.conv2_dw.weight", m->dec_dim * dec_conv2_k, &m->dec_conv2->dw_w, err, cap) != 0 ||
                zip_load_vec_exact(&tf, "decoder.conv2_dw.bias", m->dec_dim, &m->dec_conv2->dw_b, err, cap) != 0 ||
                zip_load_linear_checked(&tf, "decoder.conv2_in", 1, 1, m->dec_dim, m->dec_dim, &m->dec_conv2->lin_in, err, cap) != 0 ||
                zip_load_linear_checked(&tf, "decoder.conv2_out", 0, 1, m->dec_dim, m->dec_dim / 2u, &m->dec_conv2->lin_out, err, cap) != 0 ||
                zip_load_scalar(&tf, "decoder.conv2_gate.g", &m->dec_conv2->gate, err, cap) != 0 ||
                !isfinite(m->dec_conv2->gate)) {
                if (!isfinite(m->dec_conv2->gate)) {
                    zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                }
                goto fail;
            }
        }
    }

    /* Optional lang_dec.weight (TZF4+) */
    {
        const TasrTzfTensor *ldt = tasr_tzf_find(&tf, "lang_dec.weight");
        if (ldt) {
            float *ld = NULL;
            size_t n_ld = 0;
            if (tasr_tzf_tensor_f32(&tf, ldt, &ld, &n_ld) != 0) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            if (n_ld < m->n_langs * m->dec_dim) {
                free(ld);
                zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                goto fail;
            }
            m->lang_dec = ld;
        }
    }

    /* Copy vocabulary pieces before building per-language joiner slices */
    if (tf.n_pieces > 0u) {
        m->pieces = (char **)calloc(tf.n_pieces, sizeof(char *));
        if (!m->pieces) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        m->n_pieces = tf.n_pieces;
        for (size_t i = 0; i < tf.n_pieces; ++i) {
            m->pieces[i] = zip_strdup(tf.pieces[i] ? tf.pieces[i] : "");
            if (!m->pieces[i]) {
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
        }
    }

    /* Joiner */
    {
        size_t shared = 0, lsize = 0;
        if (zip_cfg_range(&tf, "shared", 0u, 65536u, &shared, err, cap) != 0 ||
            zip_cfg_range(&tf, "lang_size", 0u, 65536u, &lsize, err, cap) != 0) {
            goto fail;
        }
        if (zip_load_linear_checked(&tf, "joiner.encoder_proj", 1, 0, 0, m->enc_dim, &m->joiner.enc, err, cap) != 0) {
            goto fail;
        }
        size_t jdim = m->joiner.enc.n;
        if (zip_load_linear_checked(&tf, "joiner.decoder_proj", 1, 1, jdim, m->dec_dim, &m->joiner.dec, err, cap) != 0) {
            goto fail;
        }
        const TasrTzfTensor *jt = tasr_tzf_find(&tf, "joiner.output_linear.weight");
        if (!jt) {
            zip_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
            goto fail;
        }
        size_t vocab = (jt->ndims >= 1) ? jt->dims[0] : 0u;
        size_t jcols = 1u;
        for (uint8_t d = 1; d < jt->ndims; ++d) {
            jcols *= jt->dims[d];
        }
        if (vocab == 0u || jcols != jdim || shared + lsize == 0u ||
            shared + m->n_langs * lsize > vocab || vocab > emb_vocab) {
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }

        float *jb = NULL;
        if (zip_load_vec_exact(&tf, "joiner.output_linear.bias", vocab, &jb, err, cap) != 0) {
            goto fail;
        }

        int j_is_per_row_i8 = (jt->is_int && jt->bits == 8 && jt->row_padded == jdim && jt->group == jdim);
        float *jw_f32 = NULL;
        float *jw_sc  = NULL;
        if (j_is_per_row_i8) {
            size_t n_sc = 0;
            if (tasr_tzf_tensor_scales(&tf, jt, &jw_sc, &n_sc) != 0 || n_sc < vocab) {
                free(jb);
                free(jw_sc);
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
        } else {
            size_t n_jw = 0;
            if (tasr_tzf_tensor_f32(&tf, jt, &jw_f32, &n_jw) != 0 || n_jw != vocab * jdim) {
                free(jb);
                free(jw_f32);
                zip_set_err(err, cap, "model file: failed to unpack joiner.output_linear.weight");
                goto fail;
            }
        }

        int first_all = (tasr_tzf_cfg_or(&tf, "first_block_all", 1) != 0);
        m->joiner.n_langs = m->n_langs;
        m->joiner.out     = (ZipJoinerLang *)calloc(m->n_langs, sizeof(ZipJoinerLang));
        if (!m->joiner.out) {
            free(jb);
            free(jw_f32);
            free(jw_sc);
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        /* Compute total own_chars count across all languages for temporary `theirs` array. */
        size_t max_theirs = 0;
        for (size_t k = 0; k < m->n_langs; ++k) {
            max_theirs += m->langs[k].n_own;
        }
        uint32_t *theirs = max_theirs ? (uint32_t *)malloc(max_theirs * sizeof(uint32_t)) : NULL;
        if (max_theirs && !theirs) {
            free(jb);
            free(jw_f32);
            free(jw_sc);
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }

        for (size_t k = 0; k < m->n_langs; ++k) {
            size_t n_theirs = 0;
            for (size_t j = 0; j < m->n_langs; ++j) {
                for (size_t ci = 0; ci < m->langs[j].n_own; ++ci) {
                    uint32_t cp = m->langs[j].own_chars[ci];
                    if (!zip_cp_in_list(cp, m->langs[k].own_chars, m->langs[k].n_own) &&
                        !zip_cp_in_list(cp, theirs, n_theirs)) {
                        theirs[n_theirs++] = cp;
                    }
                }
            }

            size_t first    = (first_all || k == 0u) ? (shared + lsize) : shared;
            size_t max_ids  = first + ((k != 0u) ? lsize : 0u);
            uint32_t *ids   = (uint32_t *)malloc(max_ids * sizeof(uint32_t));
            if (!ids) {
                free(theirs);
                free(jb);
                free(jw_f32);
                free(jw_sc);
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            size_t n_ids = 0;
            for (size_t i = 0; i < first; ++i) {
                if (n_theirs == 0u || i >= m->n_pieces || !zip_piece_has_any_cp(m->pieces[i], theirs, n_theirs)) {
                    ids[n_ids++] = (uint32_t)i;
                }
            }
            if (k != 0u) {
                size_t lo = shared + k * lsize;
                size_t hi = shared + (k + 1u) * lsize;
                for (size_t i = lo; i < hi; ++i) {
                    if (n_theirs == 0u || i >= m->n_pieces || !zip_piece_has_any_cp(m->pieces[i], theirs, n_theirs)) {
                        ids[n_ids++] = (uint32_t)i;
                    }
                }
            }

            if (n_ids == 0u || ids[0] != 0u) {
                free(ids);
                free(theirs);
                free(jb);
                free(jw_f32);
                free(jw_sc);
                zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
                goto fail;
            }

            ZipJoinerLang *jl = &m->joiner.out[k];
            jl->ids   = ids;
            jl->n_ids = n_ids;
            jl->lin.n = n_ids;
            jl->lin.k = jdim;
            jl->lin.bias = (float *)malloc(n_ids * sizeof(float));
            if (!jl->lin.bias) {
                free(theirs);
                free(jb);
                free(jw_f32);
                free(jw_sc);
                zip_set_err(err, cap, "model file: out of memory");
                goto fail;
            }
            for (size_t j = 0; j < n_ids; ++j) {
                jl->lin.bias[j] = jb[ids[j]];
            }

            if (j_is_per_row_i8) {
                int8_t *w_rows = (int8_t *)malloc(n_ids * jdim * sizeof(int8_t));
                float *sc_rows = (float *)malloc(n_ids * sizeof(float));
                if (!w_rows || !sc_rows) {
                    free(w_rows);
                    free(sc_rows);
                    free(theirs);
                    free(jb);
                    free(jw_f32);
                    free(jw_sc);
                    zip_set_err(err, cap, "model file: out of memory");
                    goto fail;
                }
                for (size_t j = 0; j < n_ids; ++j) {
                    size_t row_id = (size_t)ids[j];
                    sc_rows[j]    = jw_sc[row_id];
                    for (size_t p = 0; p < jdim; ++p) {
                        w_rows[j * jdim + p] = tasr_tzf_int_code(&tf, jt, row_id, p);
                    }
                }
                int rc = tasr_quantf_build(&jl->lin.qf, n_ids, jdim, w_rows, sc_rows);
                free(w_rows);
                free(sc_rows);
                if (rc != 0) {
                    free(theirs);
                    free(jb);
                    free(jw_f32);
                    free(jw_sc);
                    zip_set_err(err, cap, "model file: out of memory");
                    goto fail;
                }
                jl->lin.kind = TASR_LIN_QUANTF;
            } else {
                float *rows = (float *)malloc(n_ids * jdim * sizeof(float));
                if (!rows) {
                    free(theirs);
                    free(jb);
                    free(jw_f32);
                    free(jw_sc);
                    zip_set_err(err, cap, "model file: out of memory");
                    goto fail;
                }
                for (size_t j = 0; j < n_ids; ++j) {
                    memcpy(rows + j * jdim, jw_f32 + (size_t)ids[j] * jdim, jdim * sizeof(float));
                }
                int rc = tasr_packed_from_rows(&jl->lin.f32, rows, n_ids, jdim);
                free(rows);
                if (rc != 0) {
                    free(theirs);
                    free(jb);
                    free(jw_f32);
                    free(jw_sc);
                    zip_set_err(err, cap, "model file: out of memory");
                    goto fail;
                }
                jl->lin.kind = TASR_LIN_F32;
            }
        }
        free(theirs);
        free(jb);
        free(jw_f32);
        free(jw_sc);
    }

    /* Optional TDT duration head */
    if (tasr_tzf_find(&tf, "joiner.duration_linear.weight")) {
        m->dur = (TasrLinear *)calloc(1, sizeof(TasrLinear));
        if (!m->dur) {
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        if (zip_load_linear_checked(&tf, "joiner.duration_linear", 1, 0, 0, m->joiner.enc.n, m->dur, err, cap) != 0) {
            goto fail;
        }
        if (m->dur->n < 2u) {
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
    }

    /* Optional hybrid LSTM decoder */
    if (tasr_tzf_find(&tf, "decoder.lstm.weight_ih_l0")) {
        float *b2 = NULL, *b1 = NULL;
        size_t nb2 = 0;
        if (zip_load_vec_range(&tf, "decoder.lstm.bias_hh_l0", 4u, 65536u, &b2, &nb2, err, cap) != 0) {
            goto fail;
        }
        if ((nb2 % 4u) != 0u) {
            free(b2);
            zip_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
        size_t hidden = nb2 / 4u;
        if (zip_load_vec_exact(&tf, "decoder.lstm.bias_ih_l0", 4u * hidden, &b1, err, cap) != 0) {
            free(b2);
            goto fail;
        }
        m->lstm = (ZipLstm *)calloc(1, sizeof(ZipLstm));
        if (!m->lstm) {
            free(b1);
            free(b2);
            zip_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        m->lstm->hidden = hidden;
        if (zip_load_linear_named(&tf, "decoder.lstm.weight_ih_l0", NULL, 1, 4u * hidden, m->dec_dim, &m->lstm->ih, err, cap) != 0) {
            free(b1);
            free(b2);
            goto fail;
        }
        for (size_t i = 0; i < 4u * hidden; ++i) {
            b1[i] += b2[i];
        }
        free(b2);
        m->lstm->ih.bias = b1;

        if (zip_load_linear_named(&tf, "decoder.lstm.weight_hh_l0", NULL, 1, 4u * hidden, hidden, &m->lstm->hh, err, cap) != 0 ||
            zip_load_linear_named(&tf, "decoder.lstm_proj.weight", NULL, 1, m->dec_dim, hidden, &m->lstm->proj, err, cap) != 0 ||
            zip_load_scalar(&tf, "decoder.lstm_gate_m.g", &m->lstm->gate, err, cap) != 0) {
            goto fail;
        }
    }

    if (zip_head_load(&tf, m->enc_dim, m->dec_dim, &m->head, err, cap) != 0 ||
        zip_parse_vad_thresholds(&tf, &m->vad_on, &m->vad_off, err, cap) != 0) {
        goto fail;
    }

    tasr_tzf_free(&tf);
    return m;

fail:
    tasr_tzf_free(&tf);
    tasr_core_free(m);
    return NULL;
}

/* -------------------------------------------------------------------------
 * Accessors & Language Lookup
 * ------------------------------------------------------------------------- */
size_t tasr_core_lang_count(const TasrCoreModel *m) {
    return m ? m->n_langs : 0u;
}

const TasrLangInfo *tasr_core_lang_info(const TasrCoreModel *m, size_t idx) {
    if (!m || idx >= m->n_langs) {
        return NULL;
    }
    return &m->langs[idx];
}

static int zip_lang_eq(const char *a, size_t alen, const char *b, size_t blen) {
    if (alen != blen) {
        return 0;
    }
    for (size_t i = 0; i < alen; ++i) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if ((ca == '-' || ca == '_') && (cb == '-' || cb == '_')) {
            continue;
        }
        if (tolower(ca) != tolower(cb)) {
            return 0;
        }
    }
    return 1;
}

int tasr_core_find_lang(const TasrCoreModel *m, const char *lang, char *err, size_t cap) {
    if (!m || m->n_langs == 0u) {
        zip_set_err(err, cap, "model has no languages");
        return -1;
    }
    const char *s = lang ? lang : "";
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') {
        s++;
    }
    size_t slen = strlen(s);
    while (slen > 0u && (s[slen - 1u] == ' ' || s[slen - 1u] == '\t' ||
                         s[slen - 1u] == '\r' || s[slen - 1u] == '\n')) {
        slen--;
    }

    const char *what = NULL;
    if (slen == 0u) {
        what = "no language given: ";
    } else {
        for (size_t i = 0; i < slen; ++i) {
            if (s[i] == ',' || s[i] == ';' || s[i] == ' ' || s[i] == '|' || s[i] == '+') {
                what = "several languages given: ";
                break;
            }
        }
    }

    if (!what) {
        for (size_t k = 0; k < m->n_langs; ++k) {
            const char *c = m->langs[k].code;
            if (zip_lang_eq(c, strlen(c), s, slen)) {
                return (int)k;
            }
        }
        for (size_t k = 0; k < m->n_langs; ++k) {
            const char *c = m->langs[k].code;
            size_t base_len = 0;
            while (c[base_len] && c[base_len] != '-' && c[base_len] != '_') {
                base_len++;
            }
            if (base_len > 0u && zip_lang_eq(c, base_len, s, slen)) {
                return (int)k;
            }
        }
        what = "this model does not have the language given: ";
    }

    if (err && cap > 0u) {
        char codes[512];
        size_t pos = 0;
        codes[0] = '\0';
        for (size_t k = 0; k < m->n_langs; ++k) {
            int w = snprintf(codes + pos, sizeof(codes) - pos, "%s%s",
                             k > 0u ? ", " : "", m->langs[k].code);
            if (w < 0 || (size_t)w >= sizeof(codes) - pos) {
                break;
            }
            pos += (size_t)w;
        }
        snprintf(err, cap, "%stinyasr recognizes in exactly one, of this model's: %s", what, codes);
    }
    return -1;
}

char *const *tasr_core_pieces(const TasrCoreModel *m, size_t *n_out) {
    if (!m) {
        if (n_out) *n_out = 0;
        return NULL;
    }
    if (n_out) *n_out = m->n_pieces;
    return m->pieces;
}

const uint32_t *tasr_core_lang_ids(const TasrCoreModel *m, size_t lang_idx, size_t *n_out) {
    if (!m || lang_idx >= m->joiner.n_langs) {
        if (n_out) *n_out = 0;
        return NULL;
    }
    if (n_out) *n_out = m->joiner.out[lang_idx].n_ids;
    return m->joiner.out[lang_idx].ids;
}

float tasr_core_vad_on(const TasrCoreModel *m) {
    return m ? m->vad_on : 0.5f;
}

float tasr_core_vad_off(const TasrCoreModel *m) {
    return m ? m->vad_off : 0.35f;
}

size_t tasr_core_chunk_frames(const TasrCoreModel *m) {
    return m ? m->chunk : 0u;
}

int tasr_core_has_head(const TasrCoreModel *m) {
    return (m && m->head != NULL) ? 1 : 0;
}

/* -------------------------------------------------------------------------
 * Encoder Forward (Zipformer2 + Zapformer dispatch)
 * ------------------------------------------------------------------------- */
static int zip_encode_stacks(const TasrCoreModel *m, const TasrExec *ex,
                             float *x_owned, size_t t,
                             ZipLayerState **states, const uint8_t *masked,
                             float **enc_out, size_t *te_out) {
    *enc_out = NULL;
    *te_out  = 0;
    size_t ns   = m->n_stacks;
    size_t cd   = m->stacks[0].dim;
    size_t left = states ? m->left : 0u;
    float *cur  = x_owned;
    float **outs = (float **)calloc(ns, sizeof(float *));
    if (!outs) {
        free(cur);
        return -1;
    }

    for (size_t s = 0; s < ns; ++s) {
        const ZipStack *st = &m->stacks[s];
        if (st->dim != cd) {
            float *y = (float *)calloc(t * st->dim, sizeof(float));
            if (!y) {
                goto fail;
            }
            size_t copy_d = (st->dim < cd) ? st->dim : cd;
            for (size_t i = 0; i < t; ++i) {
                memcpy(y + i * st->dim, cur + i * cd, copy_d * sizeof(float));
            }
            free(cur);
            cur = y;
            cd  = st->dim;
        }
        if (zip_stack_forward(st, ex, &cur, t, states ? states[s] : NULL, left, masked, m->pos_dim) != 0) {
            goto fail;
        }
        outs[s] = (float *)malloc(t * st->dim * sizeof(float));
        if (!outs[s]) {
            goto fail;
        }
        memcpy(outs[s], cur, t * st->dim * sizeof(float));
    }
    free(cur);
    cur = NULL;

    /* Full-dim output: the last stack, then extra channels of earlier, wider stacks. */
    size_t piece_s[16], piece_a[16], piece_b[16];
    size_t n_pieces = 0;
    size_t last = ns - 1u;
    size_t od   = m->stacks[last].dim;
    piece_s[n_pieces] = last;
    piece_a[n_pieces] = 0u;
    piece_b[n_pieces] = od;
    n_pieces++;
    for (size_t idx = last; idx > 0u; --idx) {
        size_t i = idx - 1u;
        size_t d = m->stacks[i].dim;
        if (d > od) {
            piece_s[n_pieces] = i;
            piece_a[n_pieces] = od;
            piece_b[n_pieces] = d;
            n_pieces++;
            od = d;
        }
    }

    float *full = (float *)malloc(t * od * sizeof(float));
    if (!full) {
        goto fail;
    }
    for (size_t i = 0; i < t; ++i) {
        size_t o = 0;
        for (size_t pi = 0; pi < n_pieces; ++pi) {
            size_t s  = piece_s[pi];
            size_t a  = piece_a[pi];
            size_t b  = piece_b[pi];
            size_t sd = m->stacks[s].dim;
            memcpy(full + i * od + o, outs[s] + i * sd + a, (b - a) * sizeof(float));
            o += b - a;
        }
    }
    for (size_t s = 0; s < ns; ++s) {
        free(outs[s]);
    }
    free(outs);

    size_t te = 0;
    float *r  = zip_downsample(full, t, od, m->out_down, m->out_down_len, &te);
    free(full);
    if (!r) {
        return -1;
    }
    *enc_out = r;
    *te_out  = te;
    return 0;

fail:
    free(cur);
    for (size_t s = 0; s < ns; ++s) {
        free(outs[s]);
    }
    free(outs);
    return -1;
}

static int zip_encode_full(const TasrCoreModel *m, const TasrExec *ex,
                           const float *feats, size_t t, size_t lang,
                           float **enc_out, size_t *te_out) {
    *enc_out = NULL;
    *te_out  = 0;
    if (m->zap) {
        return tasr_zap_encode(m->zap, ex, feats, t,
                               m->lang_vec + lang * m->d0, m->d0, 0u, 0u,
                               enc_out, te_out);
    }
    if (!m->embed) {
        return 0;
    }
    size_t tc = 0;
    float *rows = zip_embed_convs(m->embed, ex, feats, t, 3u, &tc);
    if (!rows || tc == 0u) {
        free(rows);
        return rows ? 0 : -1;
    }
    float *x = zip_embed_convnext(m->embed, ex, rows, tc + 6u);
    free(rows);
    if (!x) {
        return -1;
    }
    float *e = zip_embed_finish(m->embed, ex, x, tc);
    free(x);
    if (!e) {
        return -1;
    }
    const float *lv = m->lang_vec + lang * m->d0;
    for (size_t i = 0; i < tc; ++i) {
        zip_add_inplace(e + i * m->d0, lv, m->d0);
    }
    return zip_encode_stacks(m, ex, e, tc, NULL, NULL, enc_out, te_out);
}

int tasr_core_encode_audio(const TasrCoreModel *m, const TasrExec *ex,
                           const float *audio, size_t n_samples, size_t lang_idx,
                           float **enc_out, size_t *te_out) {
    *enc_out = NULL;
    *te_out  = 0;
    if (!m || !audio || lang_idx >= m->n_langs) {
        return -1;
    }
    size_t t = tasr_fbank_num_frames(n_samples);
    if (t < 16u) {
        return 0;
    }
    float *feats = (float *)malloc(t * TASR_FBANK_BINS * sizeof(float));
    if (!feats) {
        return -1;
    }
    tasr_fbank_frames_at(ex, &m->fb, audio, n_samples, 0u, 0u, t, feats);
    int rc = zip_encode_full(m, ex, feats, t, lang_idx, enc_out, te_out);
    free(feats);
    return rc;
}

/* -------------------------------------------------------------------------
 * Decoder & Search State (RNN-T & TDT, Greedy & Beam)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t *ctx;
    size_t    ctx_len;
    size_t    ctx_cap;
    float    *out;    /* jdim */
    float    *h;      /* lstm->hidden (NULL if no lstm) */
    float    *c;      /* lstm->hidden (NULL if no lstm) */
    size_t    lang;
    size_t    skip;   /* TDT frames skipped */
    size_t    run;    /* TDT zero-duration run */
} ZipDecoding;

static void zip_decoding_free(ZipDecoding *d) {
    free(d->ctx);
    free(d->out);
    free(d->h);
    free(d->c);
    memset(d, 0, sizeof(*d));
}

static int zip_decoding_push_ctx(ZipDecoding *d, uint32_t id) {
    if (d->ctx_len == d->ctx_cap) {
        size_t ncap = d->ctx_cap ? d->ctx_cap * 2u : 16u;
        uint32_t *p = (uint32_t *)realloc(d->ctx, ncap * sizeof(uint32_t));
        if (!p) {
            return -1;
        }
        d->ctx     = p;
        d->ctx_cap = ncap;
    }
    d->ctx[d->ctx_len++] = id;
    return 0;
}

static int zip_decoding_clone(const TasrCoreModel *m, const ZipDecoding *src, ZipDecoding *dst) {
    memset(dst, 0, sizeof(*dst));
    size_t jdim = m->joiner.enc.n;
    size_t hn   = m->lstm ? m->lstm->hidden : 0u;
    dst->ctx_cap = src->ctx_len > 16u ? src->ctx_len : 16u;
    dst->ctx_len = src->ctx_len;
    dst->ctx     = (uint32_t *)malloc(dst->ctx_cap * sizeof(uint32_t));
    dst->out     = (float *)malloc(jdim * sizeof(float));
    if (!dst->ctx || !dst->out) {
        zip_decoding_free(dst);
        return -1;
    }
    memcpy(dst->ctx, src->ctx, src->ctx_len * sizeof(uint32_t));
    memcpy(dst->out, src->out, jdim * sizeof(float));
    if (hn > 0u) {
        dst->h = (float *)malloc(hn * sizeof(float));
        dst->c = (float *)malloc(hn * sizeof(float));
        if (!dst->h || !dst->c) {
            zip_decoding_free(dst);
            return -1;
        }
        memcpy(dst->h, src->h, hn * sizeof(float));
        memcpy(dst->c, src->c, hn * sizeof(float));
    }
    dst->lang = src->lang;
    dst->skip = src->skip;
    dst->run  = src->run;
    return 0;
}

static int zip_decoder_conv2_pre(const TasrCoreModel *m, const uint32_t *ctx, size_t ctx_len,
                                 const ZipDecConv2 *c2, float *dw_out, float *last_h1_out) {
    size_t d  = m->dec_dim;
    size_t c  = m->context;
    size_t k2 = c2->k2;
    size_t k1 = m->dec_k1;

    float *rows = (float *)malloc(c * d * sizeof(float));
    float *h1   = (float *)malloc(k2 * d * sizeof(float));
    if (!rows || !h1) {
        free(rows);
        free(h1);
        return -1;
    }
    const uint32_t *tail = ctx + (ctx_len - c);
    for (size_t idx = 0; idx < c; ++idx) {
        zip_emb_row_into(&m->dec_emb, tail[idx], rows + idx * d);
    }
    for (size_t t = 0; t < k2; ++t) {
        tasr_dec_conv_g4(m->dec_conv, rows + t * d, d, k1, h1 + t * d);
    }
    for (size_t o = 0; o < d; ++o) {
        float a = c2->dw_b[o];
        const float *wrow = c2->dw_w + o * k2;
        for (size_t t = 0; t < k2; ++t) {
            a += wrow[t] * h1[t * d + o];
        }
        dw_out[o] = a;
    }
    memcpy(last_h1_out, h1 + (k2 - 1u) * d, d * sizeof(float));
    free(rows);
    free(h1);
    return 0;
}

static int zip_decoder_y(const TasrCoreModel *m, const TasrExec *ex,
                         const uint32_t *ctx, size_t ctx_len, float *y_out) {
    size_t d = m->dec_dim;
    size_t c = m->context;
    if (m->dec_conv2) {
        const ZipDecConv2 *c2 = m->dec_conv2;
        size_t half = d / 2u;
        float *dw  = (float *)malloc(d * sizeof(float));
        float *vg  = (float *)malloc(d * sizeof(float));
        float *mid = (float *)malloc(half * sizeof(float));
        float *res = (float *)malloc(d * sizeof(float));
        if (!dw || !vg || !mid || !res) {
            free(dw);
            free(vg);
            free(mid);
            free(res);
            return -1;
        }
        if (zip_decoder_conv2_pre(m, ctx, ctx_len, c2, dw, y_out) != 0) {
            free(dw);
            free(vg);
            free(mid);
            free(res);
            return -1;
        }
        tasr_linear_apply_into(ex, &c2->lin_in, dw, 1u, vg);
        for (size_t j = 0; j < half; ++j) {
            float g = vg[half + j];
            mid[j] = vg[j] * (g * tasr_sigmoid(g));
        }
        tasr_linear_apply_into(ex, &c2->lin_out, mid, 1u, res);
        for (size_t o = 0; o < d; ++o) {
            y_out[o] += c2->gate * res[o];
        }
        free(dw);
        free(vg);
        free(mid);
        free(res);
        return 0;
    }

    float *rows = (float *)malloc(c * d * sizeof(float));
    if (!rows) {
        return -1;
    }
    const uint32_t *tail = ctx + (ctx_len - c);
    for (size_t idx = 0; idx < c; ++idx) {
        zip_emb_row_into(&m->dec_emb, tail[idx], rows + idx * d);
    }
    tasr_dec_conv_g4(m->dec_conv, rows, d, c, y_out);
    free(rows);
    return 0;
}

static int zip_decoder_out(const TasrCoreModel *m, const TasrExec *ex,
                           const uint32_t *ctx, size_t ctx_len,
                           const float *h, size_t lang, float *out_jdim) {
    size_t d = m->dec_dim;
    float *y = (float *)malloc(d * sizeof(float));
    if (!y) {
        return -1;
    }
    if (zip_decoder_y(m, ex, ctx, ctx_len, y) != 0) {
        free(y);
        return -1;
    }
    if (m->lstm) {
        float *p = (float *)malloc(d * sizeof(float));
        if (!p) {
            free(y);
            return -1;
        }
        tasr_linear_apply_into(ex, &m->lstm->proj, h, 1u, p);
        for (size_t i = 0; i < d; ++i) {
            y[i] += m->lstm->gate * p[i];
        }
        free(p);
    }
    if (m->lang_dec && lang < m->n_langs) {
        zip_add_inplace(y, m->lang_dec + lang * d, d);
    }
    tasr_linear_apply_into(ex, &m->joiner.dec, y, 1u, out_jdim);
    free(y);
    return 0;
}

static int zip_decoding_init(const TasrCoreModel *m, const TasrExec *ex,
                             size_t lang, ZipDecoding *dec) {
    memset(dec, 0, sizeof(*dec));
    size_t jdim = m->joiner.enc.n;
    dec->ctx_cap = m->context > 16u ? m->context : 16u;
    dec->ctx_len = m->context;
    dec->ctx     = (uint32_t *)calloc(dec->ctx_cap, sizeof(uint32_t));
    dec->out     = (float *)malloc(jdim * sizeof(float));
    if (!dec->ctx || !dec->out) {
        zip_decoding_free(dec);
        return -1;
    }
    dec->lang = lang;
    if (m->lstm) {
        size_t hn = m->lstm->hidden;
        dec->h = (float *)calloc(hn, sizeof(float));
        dec->c = (float *)calloc(hn, sizeof(float));
        float *emb0 = (float *)malloc(m->dec_dim * sizeof(float));
        if (!dec->h || !dec->c || !emb0) {
            free(emb0);
            zip_decoding_free(dec);
            return -1;
        }
        zip_emb_row_into(&m->dec_emb, 0u, emb0);
        int rc = zip_lstm_step(m->lstm, ex, emb0, dec->h, dec->c);
        free(emb0);
        if (rc != 0) {
            zip_decoding_free(dec);
            return -1;
        }
    }
    if (zip_decoder_out(m, ex, dec->ctx, dec->ctx_len, dec->h, lang, dec->out) != 0) {
        zip_decoding_free(dec);
        return -1;
    }
    return 0;
}

static int zip_ensure_lang(const TasrCoreModel *m, const TasrExec *ex,
                           ZipDecoding *dec, size_t lang) {
    if (dec->lang != lang) {
        dec->lang = lang;
        return zip_decoder_out(m, ex, dec->ctx, dec->ctx_len, dec->h, lang, dec->out);
    }
    return 0;
}

static int zip_advance(const TasrCoreModel *m, const TasrExec *ex,
                       ZipDecoding *dec, uint32_t id) {
    if (zip_decoding_push_ctx(dec, id) != 0) {
        return -1;
    }
    if (m->lstm) {
        float *emb = (float *)malloc(m->dec_dim * sizeof(float));
        if (!emb) {
            return -1;
        }
        zip_emb_row_into(&m->dec_emb, id, emb);
        int rc = zip_lstm_step(m->lstm, ex, emb, dec->h, dec->c);
        free(emb);
        if (rc != 0) {
            return -1;
        }
    }
    return zip_decoder_out(m, ex, dec->ctx, dec->ctx_len, dec->h, dec->lang, dec->out);
}

/* LSTM W_ih x + b token cache for beam search. */
typedef struct {
    uint32_t ids[ZIP_IH_CACHE];
    float   *rows[ZIP_IH_CACHE];
    size_t   count;
} ZipIhCache;

static void zip_ih_cache_free(ZipIhCache *c) {
    for (size_t i = 0; i < c->count; ++i) {
        free(c->rows[i]);
    }
    memset(c, 0, sizeof(*c));
}

static const float *zip_ih_cache_get(const ZipIhCache *c, uint32_t id) {
    for (size_t i = 0; i < c->count; ++i) {
        if (c->ids[i] == id) {
            return c->rows[i];
        }
    }
    return NULL;
}

static int zip_ih_cache_put(ZipIhCache *c, uint32_t id, const float *row, size_t len) {
    float *copy = (float *)malloc(len * sizeof(float));
    if (!copy) {
        return -1;
    }
    memcpy(copy, row, len * sizeof(float));
    if (c->count == ZIP_IH_CACHE) {
        free(c->rows[0]);
        memmove(&c->ids[0], &c->ids[1], (ZIP_IH_CACHE - 1u) * sizeof(uint32_t));
        memmove(&c->rows[0], &c->rows[1], (ZIP_IH_CACHE - 1u) * sizeof(float *));
        c->count--;
    }
    c->ids[c->count]  = id;
    c->rows[c->count] = copy;
    c->count++;
    return 0;
}

static int zip_advance_batch(const TasrCoreModel *m, const TasrExec *ex,
                             ZipDecoding **decs, const uint32_t *ids, size_t n,
                             ZipIhCache *ihc) {
    if (n == 0u) {
        return 0;
    }
    size_t d = m->dec_dim;
    float *ys = (float *)malloc(n * d * sizeof(float));
    if (!ys) {
        return -1;
    }

    if (m->dec_conv2) {
        const ZipDecConv2 *c2 = m->dec_conv2;
        size_t half = d / 2u;
        float *dws  = (float *)malloc(n * d * sizeof(float));
        float *vg   = (float *)malloc(n * d * sizeof(float));
        float *mids = (float *)malloc(n * half * sizeof(float));
        float *res  = (float *)malloc(n * d * sizeof(float));
        if (!dws || !vg || !mids || !res) {
            free(ys);
            free(dws);
            free(vg);
            free(mids);
            free(res);
            return -1;
        }
        for (size_t b = 0; b < n; ++b) {
            if (zip_decoding_push_ctx(decs[b], ids[b]) != 0 ||
                zip_decoder_conv2_pre(m, decs[b]->ctx, decs[b]->ctx_len, c2, dws + b * d, ys + b * d) != 0) {
                free(ys);
                free(dws);
                free(vg);
                free(mids);
                free(res);
                return -1;
            }
        }
        tasr_linear_apply_into(ex, &c2->lin_in, dws, n, vg);
        for (size_t b = 0; b < n; ++b) {
            const float *vgr = vg + b * d;
            float *mr        = mids + b * half;
            for (size_t j = 0; j < half; ++j) {
                float g = vgr[half + j];
                mr[j] = vgr[j] * (g * tasr_sigmoid(g));
            }
        }
        tasr_linear_apply_into(ex, &c2->lin_out, mids, n, res);
        float gate = c2->gate;
        for (size_t o = 0; o < n * d; ++o) {
            ys[o] += gate * res[o];
        }
        free(dws);
        free(vg);
        free(mids);
        free(res);
    } else {
        for (size_t b = 0; b < n; ++b) {
            if (zip_decoding_push_ctx(decs[b], ids[b]) != 0 ||
                zip_decoder_y(m, ex, decs[b]->ctx, decs[b]->ctx_len, ys + b * d) != 0) {
                free(ys);
                return -1;
            }
        }
    }

    if (m->lstm) {
        const ZipLstm *l = m->lstm;
        size_t hn = l->hidden;
        float *hp = (float *)malloc(n * hn * sizeof(float));
        uint32_t *new_ids = (uint32_t *)malloc(n * sizeof(uint32_t));
        size_t n_new = 0;
        if (!hp || !new_ids) {
            free(ys);
            free(hp);
            free(new_ids);
            return -1;
        }
        for (size_t b = 0; b < n; ++b) {
            memcpy(hp + b * hn, decs[b]->h, hn * sizeof(float));
            uint32_t id = ids[b];
            if (!zip_ih_cache_get(ihc, id)) {
                int dup = 0;
                for (size_t j = 0; j < n_new; ++j) {
                    if (new_ids[j] == id) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) {
                    new_ids[n_new++] = id;
                }
            }
        }

        float *gi = NULL;
        if (n_new > 0u) {
            float *x_in = (float *)malloc(n_new * d * sizeof(float));
            gi          = (float *)malloc(n_new * 4u * hn * sizeof(float));
            if (!x_in || !gi) {
                free(x_in);
                free(gi);
                free(ys);
                free(hp);
                free(new_ids);
                return -1;
            }
            for (size_t j = 0; j < n_new; ++j) {
                zip_emb_row_into(&m->dec_emb, new_ids[j], x_in + j * d);
            }
            tasr_linear_apply_into(ex, &l->ih, x_in, n_new, gi);
            free(x_in);
        }

        float *g = (float *)malloc(n * 4u * hn * sizeof(float));
        float *r = (float *)malloc(n * 4u * hn * sizeof(float));
        if (!g || !r) {
            free(g);
            free(r);
            free(gi);
            free(ys);
            free(hp);
            free(new_ids);
            return -1;
        }
        for (size_t b = 0; b < n; ++b) {
            uint32_t id = ids[b];
            const float *cached = zip_ih_cache_get(ihc, id);
            if (cached) {
                memcpy(g + b * 4u * hn, cached, 4u * hn * sizeof(float));
            } else {
                for (size_t j = 0; j < n_new; ++j) {
                    if (new_ids[j] == id) {
                        memcpy(g + b * 4u * hn, gi + j * 4u * hn, 4u * hn * sizeof(float));
                        break;
                    }
                }
            }
        }
        for (size_t j = 0; j < n_new; ++j) {
            if (zip_ih_cache_put(ihc, new_ids[j], gi + j * 4u * hn, 4u * hn) != 0) {
                free(g);
                free(r);
                free(gi);
                free(ys);
                free(hp);
                free(new_ids);
                return -1;
            }
        }
        free(gi);
        free(new_ids);

        tasr_linear_apply_into(ex, &l->hh, hp, n, r);
        for (size_t i = 0; i < n * 4u * hn; ++i) {
            g[i] += r[i];
        }
        free(r);

        for (size_t b = 0; b < n; ++b) {
            const float *gb = g + b * 4u * hn;
            float *ch       = decs[b]->c;
            float *hh       = decs[b]->h;
            for (size_t j = 0; j < hn; ++j) {
                float ii = tasr_sigmoid(gb[j]);
                float ff = tasr_sigmoid(gb[hn + j]);
                float gg = tasr_tanh(gb[2u * hn + j]);
                float oo = tasr_sigmoid(gb[3u * hn + j]);
                ch[j] = ff * ch[j] + ii * gg;
                hh[j] = oo * tasr_tanh(ch[j]);
            }
            memcpy(hp + b * hn, hh, hn * sizeof(float));
        }
        free(g);

        float *p = (float *)malloc(n * d * sizeof(float));
        if (!p) {
            free(hp);
            free(ys);
            return -1;
        }
        tasr_linear_apply_into(ex, &l->proj, hp, n, p);
        free(hp);
        for (size_t i = 0; i < n * d; ++i) {
            ys[i] += l->gate * p[i];
        }
        free(p);
    }

    if (m->lang_dec) {
        for (size_t b = 0; b < n; ++b) {
            if (decs[b]->lang < m->n_langs) {
                zip_add_inplace(ys + b * d, m->lang_dec + decs[b]->lang * d, d);
            }
        }
    }

    size_t jd = m->joiner.dec.n;
    float *o  = (float *)malloc(n * jd * sizeof(float));
    if (!o) {
        free(ys);
        return -1;
    }
    tasr_linear_apply_into(ex, &m->joiner.dec, ys, n, o);
    free(ys);
    for (size_t b = 0; b < n; ++b) {
        memcpy(decs[b]->out, o + b * jd, jd * sizeof(float));
    }
    free(o);
    return 0;
}

typedef struct {
    TasrToken *data;
    size_t     len;
    size_t     cap;
} ZipTokVec;

static int zip_tokvec_push(ZipTokVec *v, TasrToken t) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 32u;
        TasrToken *p = (TasrToken *)realloc(v->data, ncap * sizeof(TasrToken));
        if (!p) {
            return -1;
        }
        v->data = p;
        v->cap  = ncap;
    }
    v->data[v->len++] = t;
    return 0;
}

static size_t zip_argmax(const float *v, size_t from, size_t len) {
    size_t best = from;
    for (size_t j = from + 1u; j < len; ++j) {
        if (v[j] > v[best]) {
            best = j;
        }
    }
    return best;
}

static int zip_greedy_tdt(const TasrCoreModel *m, const TasrExec *ex,
                          const TasrLinear *dur, const float *enc, size_t t,
                          size_t lang, ZipDecoding *dec, uint32_t frame0,
                          ZipTokVec *out_toks) {
    size_t jd = m->joiner.enc.n;
    const ZipJoinerLang *jl = &m->joiner.out[lang];
    size_t vn = jl->lin.n;
    size_t dn = dur->n;

    float *ep    = (float *)malloc(t * jd * sizeof(float));
    float *h     = (float *)malloc(jd * sizeof(float));
    float *logit = (float *)malloc(vn * sizeof(float));
    float *dl    = (float *)malloc(dn * sizeof(float));
    if (!ep || !h || !logit || !dl) {
        free(ep);
        free(h);
        free(logit);
        free(dl);
        return -1;
    }
    tasr_linear_apply_into(ex, &m->joiner.enc, enc, t, ep);

    size_t i = dec->skip;
    while (i < t) {
        const float *e = ep + i * jd;
        for (size_t j = 0; j < jd; ++j) {
            h[j] = tasr_tanh(e[j] + dec->out[j]);
        }
        tasr_linear_apply_into(ex, &jl->lin, h, 1u, logit);
        tasr_linear_apply_into(ex, dur, h, 1u, dl);
        size_t best = zip_argmax(logit, 0u, vn);
        uint32_t id = jl->ids[best];
        size_t d    = 0;
        if (id == 0u) {
            d        = zip_argmax(dl, 1u, dn);
            dec->run = 0u;
        } else {
            d = zip_argmax(dl, 0u, dn);
            float mv  = logit[best];
            float lse = tasr_log_sum_exp(logit, vn, mv);
            TasrToken tk = {id, frame0 + (uint32_t)i, mv - lse};
            if (zip_tokvec_push(out_toks, tk) != 0 || zip_advance(m, ex, dec, id) != 0) {
                free(ep);
                free(h);
                free(logit);
                free(dl);
                return -1;
            }
            dec->run = (d == 0u) ? (dec->run + 1u) : 0u;
            if (dec->run >= ZIP_TDT_MAX_SYM) {
                d        = 1u;
                dec->run = 0u;
            }
        }
        i += d;
    }
    dec->skip = i - t;

    free(ep);
    free(h);
    free(logit);
    free(dl);
    return 0;
}

static int zip_greedy(const TasrCoreModel *m, const TasrExec *ex,
                      const float *enc, size_t t, size_t lang,
                      ZipDecoding *dec, uint32_t frame0, ZipTokVec *out_toks) {
    if (t == 0u) {
        return 0;
    }
    if (zip_ensure_lang(m, ex, dec, lang) != 0) {
        return -1;
    }
    if (m->dur) {
        return zip_greedy_tdt(m, ex, m->dur, enc, t, lang, dec, frame0, out_toks);
    }

    size_t jd = m->joiner.enc.n;
    const ZipJoinerLang *jl = &m->joiner.out[lang];
    size_t vn = jl->lin.n;

    float *ep    = (float *)malloc(t * jd * sizeof(float));
    float *h     = (float *)malloc(jd * sizeof(float));
    float *logit = (float *)malloc(vn * sizeof(float));
    if (!ep || !h || !logit) {
        free(ep);
        free(h);
        free(logit);
        return -1;
    }
    tasr_linear_apply_into(ex, &m->joiner.enc, enc, t, ep);

    for (size_t i = 0; i < t; ++i) {
        const float *e = ep + i * jd;
        for (size_t sym = 0; sym < m->max_symbols; ++sym) {
            for (size_t j = 0; j < jd; ++j) {
                h[j] = tasr_tanh(e[j] + dec->out[j]);
            }
            tasr_linear_apply_into(ex, &jl->lin, h, 1u, logit);
            size_t best = 0u;
            float mv    = -FLT_MAX;
            for (size_t k = 0; k < vn; ++k) {
                if (logit[k] > mv) {
                    mv   = logit[k];
                    best = k;
                }
            }
            uint32_t id = jl->ids[best];
            if (id == 0u) {
                break;
            }
            float lse = tasr_log_sum_exp(logit, vn, mv);
            TasrToken tk = {id, frame0 + (uint32_t)i, mv - lse};
            if (zip_tokvec_push(out_toks, tk) != 0 || zip_advance(m, ex, dec, id) != 0) {
                free(ep);
                free(h);
                free(logit);
                return -1;
            }
        }
    }

    free(ep);
    free(h);
    free(logit);
    return 0;
}

/* Beam search hypothesis & list */
typedef struct {
    ZipDecoding dec;
    float       logp;
    ZipTokVec   toks;
    int         pending;
    uint16_t    ctx;
} ZipHyp;

typedef struct {
    ZipHyp *items;
    size_t  len;
    size_t  cap;
} ZipHypList;

static void zip_hyp_free(ZipHyp *h) {
    zip_decoding_free(&h->dec);
    free(h->toks.data);
    memset(h, 0, sizeof(*h));
}

static void zip_hyplist_free(ZipHypList *l) {
    for (size_t i = 0; i < l->len; ++i) {
        zip_hyp_free(&l->items[i]);
    }
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static int zip_hyp_clone(const TasrCoreModel *m, const ZipHyp *src, ZipHyp *dst) {
    memset(dst, 0, sizeof(*dst));
    if (zip_decoding_clone(m, &src->dec, &dst->dec) != 0) {
        return -1;
    }
    if (src->toks.len > 0u) {
        dst->toks.data = (TasrToken *)malloc(src->toks.len * sizeof(TasrToken));
        if (!dst->toks.data) {
            zip_hyp_free(dst);
            return -1;
        }
        memcpy(dst->toks.data, src->toks.data, src->toks.len * sizeof(TasrToken));
        dst->toks.len = src->toks.len;
        dst->toks.cap = src->toks.len;
    }
    dst->logp    = src->logp;
    dst->pending = src->pending;
    dst->ctx     = src->ctx;
    return 0;
}

static int zip_hyp_same_toks(const ZipHyp *a, const ZipHyp *b) {
    if (a->toks.len != b->toks.len) {
        return 0;
    }
    for (size_t i = 0; i < a->toks.len; ++i) {
        if (a->toks.data[i].id != b->toks.data[i].id) {
            return 0;
        }
    }
    return 1;
}

/* Takes ownership of *hy (either merges into existing and frees *hy, or moves into list). */
static int zip_hyplist_push_merge(ZipHypList *list, ZipHyp *hy) {
    for (size_t i = 0; i < list->len; ++i) {
        if (zip_hyp_same_toks(&list->items[i], hy)) {
            float a = list->items[i].logp > hy->logp ? list->items[i].logp : hy->logp;
            float b = list->items[i].logp < hy->logp ? list->items[i].logp : hy->logp;
            list->items[i].logp = a + logf(1.0f + tasr_exp(b - a));
            zip_hyp_free(hy);
            return 0;
        }
    }
    if (list->len == list->cap) {
        size_t ncap = list->cap ? list->cap * 2u : 8u;
        ZipHyp *p   = (ZipHyp *)realloc(list->items, ncap * sizeof(ZipHyp));
        if (!p) {
            zip_hyp_free(hy);
            return -1;
        }
        list->items = p;
        list->cap   = ncap;
    }
    list->items[list->len++] = *hy;
    memset(hy, 0, sizeof(*hy));
    return 0;
}

static int zip_hyplist_advance_pending(const TasrCoreModel *m, const TasrExec *ex,
                                       ZipHypList *list, ZipIhCache *ihc) {
    size_t np = 0;
    for (size_t i = 0; i < list->len; ++i) {
        if (list->items[i].pending) {
            np++;
        }
    }
    if (np == 0u) {
        return 0;
    }
    ZipDecoding **decs = (ZipDecoding **)malloc(np * sizeof(ZipDecoding *));
    uint32_t *pids     = (uint32_t *)malloc(np * sizeof(uint32_t));
    if (!decs || !pids) {
        free(decs);
        free(pids);
        return -1;
    }
    size_t k = 0;
    for (size_t i = 0; i < list->len; ++i) {
        if (list->items[i].pending) {
            list->items[i].pending = 0;
            decs[k] = &list->items[i].dec;
            pids[k] = list->items[i].toks.data[list->items[i].toks.len - 1u].id;
            k++;
        }
    }
    int rc = zip_advance_batch(m, ex, decs, pids, np, ihc);
    free(decs);
    free(pids);
    return rc;
}

static int zip_extract_best_toks(const ZipHypList *list, TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (list->len == 0u) {
        return 0;
    }
    size_t best = 0u;
    for (size_t i = 1u; i < list->len; ++i) {
        if (zip_float_total_gt(list->items[i].logp, list->items[best].logp)) {
            best = i;
        }
    }
    size_t n = list->items[best].toks.len;
    if (n == 0u) {
        return 0;
    }
    TasrToken *out = (TasrToken *)malloc(n * sizeof(TasrToken));
    if (!out) {
        return -1;
    }
    memcpy(out, list->items[best].toks.data, n * sizeof(TasrToken));
    *toks_out   = out;
    *n_toks_out = n;
    return 0;
}

typedef struct {
    float  score;
    size_t hi;
    size_t k;
    float  lp;
} ZipRnntCand;

static int zip_beam_rnnt(const TasrCoreModel *m, const TasrExec *ex,
                         const float *enc, size_t t, size_t lang,
                         size_t beam, const TasrCtxGraph *ctx,
                         TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (t == 0u) {
        return 0;
    }
    size_t jd = m->joiner.enc.n;
    const ZipJoinerLang *jl = &m->joiner.out[lang];
    size_t vn = jl->lin.n;

    float *ep = (float *)malloc(t * jd * sizeof(float));
    if (!ep) {
        return -1;
    }
    tasr_linear_apply_into(ex, &m->joiner.enc, enc, t, ep);

    ZipHypList hyps;
    memset(&hyps, 0, sizeof(hyps));
    ZipHyp h0;
    memset(&h0, 0, sizeof(h0));
    if (zip_decoding_init(m, ex, lang, &h0.dec) != 0 || zip_hyplist_push_merge(&hyps, &h0) != 0) {
        free(ep);
        zip_hyplist_free(&hyps);
        return -1;
    }

    ZipIhCache ihc;
    memset(&ihc, 0, sizeof(ihc));
    ZipRnntCand *cand = (ZipRnntCand *)malloc((beam + 1u) * sizeof(ZipRnntCand));
    float *hrows      = (float *)malloc(beam * jd * sizeof(float));
    float *lg         = (float *)malloc(beam * vn * sizeof(float));
    if (!cand || !hrows || !lg) {
        free(cand);
        free(hrows);
        free(lg);
        free(ep);
        zip_ih_cache_free(&ihc);
        zip_hyplist_free(&hyps);
        return -1;
    }

    int rc = 0;
    for (size_t i = 0; i < t && rc == 0; ++i) {
        size_t nh     = hyps.len;
        const float *e = ep + i * jd;
        for (size_t hi = 0; hi < nh; ++hi) {
            float *hr = hrows + hi * jd;
            const float *do_v = hyps.items[hi].dec.out;
            for (size_t j = 0; j < jd; ++j) {
                hr[j] = tasr_tanh(e[j] + do_v[j]);
            }
        }
        tasr_linear_apply_into(ex, &jl->lin, hrows, nh, lg);

        size_t n_cand = 0;
        for (size_t hi = 0; hi < nh; ++hi) {
            const float *logit = lg + hi * vn;
            float mv = -FLT_MAX;
            for (size_t k = 0; k < vn; ++k) {
                if (logit[k] > mv) {
                    mv = logit[k];
                }
            }
            float lse = tasr_log_sum_exp(logit, vn, mv);
            for (size_t k = 0; k < vn; ++k) {
                float lp    = logit[k] - lse;
                float score = hyps.items[hi].logp + lp;
                uint32_t id = jl->ids[k];
                if (ctx && id != 0u) {
                    score += tasr_ctx_delta(ctx, hyps.items[hi].ctx, id);
                }
                if (n_cand < beam || zip_float_total_gt(score, cand[n_cand - 1u].score)) {
                    size_t pos = n_cand;
                    while (pos > 0u && zip_float_total_gt(score, cand[pos - 1u].score)) {
                        pos--;
                    }
                    if (n_cand < beam) {
                        n_cand++;
                    }
                    for (size_t sh = n_cand - 1u; sh > pos; --sh) {
                        cand[sh] = cand[sh - 1u];
                    }
                    cand[pos].score = score;
                    cand[pos].hi    = hi;
                    cand[pos].k     = k;
                    cand[pos].lp    = lp;
                }
            }
        }

        ZipHypList next;
        memset(&next, 0, sizeof(next));
        for (size_t ci = 0; ci < n_cand; ++ci) {
            uint32_t id = jl->ids[cand[ci].k];
            ZipHyp hy;
            if (zip_hyp_clone(m, &hyps.items[cand[ci].hi], &hy) != 0) {
                rc = -1;
                break;
            }
            hy.logp = cand[ci].score;
            if (id != 0u) {
                if (ctx) {
                    hy.ctx = tasr_ctx_step(ctx, hy.ctx, id, NULL);
                }
                TasrToken tk = {id, (uint32_t)i, cand[ci].lp};
                if (zip_tokvec_push(&hy.toks, tk) != 0) {
                    zip_hyp_free(&hy);
                    rc = -1;
                    break;
                }
                hy.pending = 1;
            }
            if (zip_hyplist_push_merge(&next, &hy) != 0) {
                rc = -1;
                break;
            }
        }
        if (rc == 0) {
            rc = zip_hyplist_advance_pending(m, ex, &next, &ihc);
        }
        zip_hyplist_free(&hyps);
        hyps = next;
    }

    if (rc == 0 && ctx) {
        for (size_t i = 0; i < hyps.len; ++i) {
            hyps.items[i].logp += tasr_ctx_finalize(ctx, hyps.items[i].ctx);
        }
    }
    if (rc == 0) {
        rc = zip_extract_best_toks(&hyps, toks_out, n_toks_out);
    }

    free(cand);
    free(hrows);
    free(lg);
    free(ep);
    zip_ih_cache_free(&ihc);
    zip_hyplist_free(&hyps);
    return rc;
}

typedef struct {
    float  val;
    size_t idx;
} ZipTopTok;

typedef struct {
    float  score;
    size_t k;
    size_t d;
} ZipTdtCand;

static void zip_lsm_into(const float *v, size_t n, float *dst) {
    float mv = -FLT_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (v[i] > mv) {
            mv = v[i];
        }
    }
    float lse = tasr_log_sum_exp(v, n, mv);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = v[i] - lse;
    }
}

static int zip_beam_tdt(const TasrCoreModel *m, const TasrExec *ex,
                        const TasrLinear *dur, const float *enc, size_t t,
                        size_t lang, size_t beam, const TasrCtxGraph *ctx,
                        TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (t == 0u) {
        return 0;
    }
    size_t jd = m->joiner.enc.n;
    const ZipJoinerLang *jl = &m->joiner.out[lang];
    size_t vn = jl->lin.n;
    size_t dn = dur->n;

    float *ep = (float *)malloc(t * jd * sizeof(float));
    ZipHypList *buckets = (ZipHypList *)calloc(t, sizeof(ZipHypList));
    float *hrows = (float *)malloc(beam * jd * sizeof(float));
    float *lgall = (float *)malloc(beam * vn * sizeof(float));
    float *ldall = (float *)malloc(beam * dn * sizeof(float));
    float *lt    = (float *)malloc(vn * sizeof(float));
    float *ld    = (float *)malloc(dn * sizeof(float));
    ZipTopTok *top   = (ZipTopTok *)malloc((beam + 1u) * sizeof(ZipTopTok));
    ZipTdtCand *cand = (ZipTdtCand *)malloc((beam + 1u) * sizeof(ZipTdtCand));
    if (!ep || !buckets || !hrows || !lgall || !ldall || !lt || !ld || !top || !cand) {
        free(ep);
        free(buckets);
        free(hrows);
        free(lgall);
        free(ldall);
        free(lt);
        free(ld);
        free(top);
        free(cand);
        return -1;
    }

    tasr_linear_apply_into(ex, &m->joiner.enc, enc, t, ep);

    ZipHypList done;
    memset(&done, 0, sizeof(done));
    ZipIhCache ihc;
    memset(&ihc, 0, sizeof(ihc));

    ZipHyp h0;
    memset(&h0, 0, sizeof(h0));
    int rc = 0;
    if (zip_decoding_init(m, ex, lang, &h0.dec) != 0 ||
        zip_hyplist_push_merge(&buckets[0], &h0) != 0) {
        rc = -1;
    }

    for (size_t i = 0; i < t && rc == 0; ++i) {
        ZipHypList cur = buckets[i];
        memset(&buckets[i], 0, sizeof(buckets[i]));

        for (size_t round = 0; round <= ZIP_TDT_MAX_SYM && rc == 0; ++round) {
            if (cur.len == 0u) {
                break;
            }
            size_t keep = (beam < cur.len) ? beam : cur.len;
            for (size_t j = 0; j < keep; ++j) {
                size_t best = j;
                for (size_t mm = j + 1u; mm < cur.len; ++mm) {
                    if (zip_float_total_gt(cur.items[mm].logp, cur.items[best].logp)) {
                        best = mm;
                    }
                }
                if (best != j) {
                    ZipHyp tmp     = cur.items[j];
                    cur.items[j]   = cur.items[best];
                    cur.items[best] = tmp;
                }
            }
            for (size_t j = keep; j < cur.len; ++j) {
                zip_hyp_free(&cur.items[j]);
            }
            cur.len = keep;

            if (zip_hyplist_advance_pending(m, ex, &cur, &ihc) != 0) {
                rc = -1;
                break;
            }

            ZipHypList stay;
            memset(&stay, 0, sizeof(stay));
            size_t nh      = cur.len;
            const float *e = ep + i * jd;
            for (size_t hi = 0; hi < nh; ++hi) {
                float *hr         = hrows + hi * jd;
                const float *do_v = cur.items[hi].dec.out;
                for (size_t j = 0; j < jd; ++j) {
                    hr[j] = tasr_tanh(e[j] + do_v[j]);
                }
            }
            tasr_linear_apply_into(ex, &jl->lin, hrows, nh, lgall);
            tasr_linear_apply_into(ex, dur, hrows, nh, ldall);

            for (size_t hi = 0; hi < nh && rc == 0; ++hi) {
                const ZipHyp *hy = &cur.items[hi];
                zip_lsm_into(lgall + hi * vn, vn, lt);
                zip_lsm_into(ldall + hi * dn, dn, ld);

                size_t kk    = (beam < vn) ? beam : vn;
                size_t n_top = 0;
                for (size_t idx = 0; idx < vn; ++idx) {
                    float biased = lt[idx];
                    if (ctx) {
                        uint32_t id = jl->ids[idx];
                        if (id != 0u) {
                            biased += tasr_ctx_delta(ctx, hy->ctx, id);
                        }
                    }
                    if (n_top < kk || biased > top[n_top - 1u].val) {
                        size_t pos = n_top;
                        while (pos > 0u && biased > top[pos - 1u].val) {
                            pos--;
                        }
                        if (n_top < kk) {
                            n_top++;
                        }
                        for (size_t sh = n_top - 1u; sh > pos; --sh) {
                            top[sh] = top[sh - 1u];
                        }
                        top[pos].val = biased;
                        top[pos].idx = idx;
                    }
                }

                size_t n_cand = 0;
                for (size_t ti = 0; ti < n_top; ++ti) {
                    size_t k     = top[ti].idx;
                    float biased = top[ti].val;
                    for (size_t d = 0; d < dn; ++d) {
                        if (jl->ids[k] == 0u && d == 0u) {
                            continue;
                        }
                        float score = hy->logp + biased + ld[d];
                        if (n_cand < beam || zip_float_total_gt(score, cand[n_cand - 1u].score)) {
                            size_t pos = n_cand;
                            while (pos > 0u && zip_float_total_gt(score, cand[pos - 1u].score)) {
                                pos--;
                            }
                            if (n_cand < beam) {
                                n_cand++;
                            }
                            for (size_t sh = n_cand - 1u; sh > pos; --sh) {
                                cand[sh] = cand[sh - 1u];
                            }
                            cand[pos].score = score;
                            cand[pos].k     = k;
                            cand[pos].d     = d;
                        }
                    }
                }

                for (size_t ci = 0; ci < n_cand; ++ci) {
                    uint32_t id = jl->ids[cand[ci].k];
                    size_t d    = cand[ci].d;
                    ZipHyp nhy;
                    if (zip_hyp_clone(m, hy, &nhy) != 0) {
                        rc = -1;
                        break;
                    }
                    nhy.logp = cand[ci].score;
                    if (id != 0u) {
                        if (ctx) {
                            nhy.ctx = tasr_ctx_step(ctx, nhy.ctx, id, NULL);
                        }
                        TasrToken tk = {id, (uint32_t)i, lt[cand[ci].k]};
                        if (zip_tokvec_push(&nhy.toks, tk) != 0) {
                            zip_hyp_free(&nhy);
                            rc = -1;
                            break;
                        }
                        nhy.pending = 1;
                    }
                    ZipHypList *target = (d == 0u) ? &stay : ((i + d >= t) ? &done : &buckets[i + d]);
                    if (zip_hyplist_push_merge(target, &nhy) != 0) {
                        rc = -1;
                        break;
                    }
                }
            }
            zip_hyplist_free(&cur);
            cur = stay;
        }

        /* Still on this frame after TDT_MAX_SYM zero-duration rounds: forced on by one frame. */
        for (size_t hi = 0; hi < cur.len && rc == 0; ++hi) {
            ZipHyp hy = cur.items[hi];
            memset(&cur.items[hi], 0, sizeof(cur.items[hi]));
            if (hy.pending) {
                uint32_t id = (hy.toks.len > 0u) ? hy.toks.data[hy.toks.len - 1u].id : 0u;
                if (zip_advance(m, ex, &hy.dec, id) != 0) {
                    zip_hyp_free(&hy);
                    rc = -1;
                    break;
                }
                hy.pending = 0;
            }
            ZipHypList *target = (i + 1u >= t) ? &done : &buckets[i + 1u];
            if (zip_hyplist_push_merge(target, &hy) != 0) {
                rc = -1;
                break;
            }
        }
        zip_hyplist_free(&cur);
    }

    if (rc == 0 && ctx) {
        for (size_t i = 0; i < done.len; ++i) {
            done.items[i].logp += tasr_ctx_finalize(ctx, done.items[i].ctx);
        }
    }
    if (rc == 0) {
        rc = zip_extract_best_toks(&done, toks_out, n_toks_out);
    }

    for (size_t i = 0; i < t; ++i) {
        zip_hyplist_free(&buckets[i]);
    }
    free(buckets);
    zip_hyplist_free(&done);
    zip_ih_cache_free(&ihc);
    free(ep);
    free(hrows);
    free(lgall);
    free(ldall);
    free(lt);
    free(ld);
    free(top);
    free(cand);
    return rc;
}

int tasr_core_search(const TasrCoreModel *m, const TasrExec *ex,
                     const float *enc, size_t te, size_t lang_idx,
                     int beam, int serial_dec, const TasrCtxGraph *ctx,
                     TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (!m || lang_idx >= m->n_langs) {
        return -1;
    }
    if (te == 0u || !enc) {
        return 0;
    }

    TasrExec local_ex;
    if (ex) {
        local_ex = *ex;
    } else {
        memset(&local_ex, 0, sizeof(local_ex));
    }
    if (serial_dec) {
        local_ex.serial = 1;
    }

    if (beam > 1) {
        if (m->dur) {
            return zip_beam_tdt(m, &local_ex, m->dur, enc, te, lang_idx, (size_t)beam, ctx, toks_out, n_toks_out);
        }
        return zip_beam_rnnt(m, &local_ex, enc, te, lang_idx, (size_t)beam, ctx, toks_out, n_toks_out);
    }

    ZipDecoding dec;
    if (zip_decoding_init(m, &local_ex, lang_idx, &dec) != 0) {
        return -1;
    }
    ZipTokVec tv = {0};
    int rc = zip_greedy(m, &local_ex, enc, te, lang_idx, &dec, 0u, &tv);
    zip_decoding_free(&dec);
    if (rc != 0) {
        free(tv.data);
        return -1;
    }
    *toks_out   = tv.data;
    *n_toks_out = tv.len;
    return 0;
}

int tasr_core_head_on(const TasrCoreModel *m, const TasrExec *ex,
                      const float *enc, size_t te, size_t lang_idx,
                      TasrToken **toks_out, size_t *n_toks_out,
                      int *has_p_out, float *p_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (has_p_out) *has_p_out = 0;
    if (p_out)     *p_out     = 0.0f;
    if (!m || lang_idx >= m->n_langs) {
        return -1;
    }
    if (te == 0u || !enc || m->enc_dim == 0u) {
        return 0;
    }

    ZipDecoding dec;
    if (zip_decoding_init(m, ex, lang_idx, &dec) != 0) {
        return -1;
    }
    ZipTokVec tv = {0};
    int rc = zip_greedy(m, ex, enc, te, lang_idx, &dec, 0u, &tv);
    zip_decoding_free(&dec);
    if (rc != 0) {
        free(tv.data);
        return -1;
    }

    if (m->head) {
        size_t d = m->enc_dim;
        size_t n = (te < ZIP_HEAD_K) ? te : ZIP_HEAD_K;
        float *last = (float *)calloc(ZIP_HEAD_K * d, sizeof(float));
        uint32_t *ctx_buf = (uint32_t *)calloc(m->context + tv.len, sizeof(uint32_t));
        float *y = (float *)malloc(m->dec_dim * sizeof(float));
        if (!last || !ctx_buf || !y) {
            free(last);
            free(ctx_buf);
            free(y);
            free(tv.data);
            return -1;
        }
        memcpy(last + (ZIP_HEAD_K - n) * d, enc + (te - n) * d, n * d * sizeof(float));

        size_t n_ids = 0;
        for (size_t i = 0; i < tv.len; ++i) {
            if (tv.data[i].id != TASR_EOU_TOKEN) {
                ctx_buf[m->context + n_ids++] = tv.data[i].id;
            }
        }
        rc = zip_decoder_y(m, ex, ctx_buf, m->context + n_ids, y);
        if (rc == 0 && m->lstm) {
            const ZipLstm *l = m->lstm;
            float *hs  = (float *)calloc(l->hidden, sizeof(float));
            float *cs  = (float *)calloc(l->hidden, sizeof(float));
            float *emb = (float *)malloc(m->dec_dim * sizeof(float));
            float *p   = (float *)malloc(m->dec_dim * sizeof(float));
            if (!hs || !cs || !emb || !p) {
                rc = -1;
            } else {
                zip_emb_row_into(&m->dec_emb, 0u, emb);
                rc = zip_lstm_step(l, ex, emb, hs, cs);
                for (size_t i = 0; i < n_ids && rc == 0; ++i) {
                    zip_emb_row_into(&m->dec_emb, ctx_buf[m->context + i], emb);
                    rc = zip_lstm_step(l, ex, emb, hs, cs);
                }
                if (rc == 0) {
                    tasr_linear_apply_into(ex, &l->proj, hs, 1u, p);
                    for (size_t i = 0; i < m->dec_dim; ++i) {
                        y[i] += l->gate * p[i];
                    }
                }
            }
            free(hs);
            free(cs);
            free(emb);
            free(p);
        }
        float prob = 0.0f;
        if (rc == 0) {
            rc = zip_head_prob(m->head, ex, last, d, n, y, &prob);
        }
        free(last);
        free(ctx_buf);
        free(y);
        if (rc != 0) {
            free(tv.data);
            return -1;
        }
        if (has_p_out) *has_p_out = 1;
        if (p_out)     *p_out     = prob;
    }

    *toks_out   = tv.data;
    *n_toks_out = tv.len;
    return 0;
}

/* -------------------------------------------------------------------------
 * Streaming Encoder + Greedy Decoder (Zipformer2 + Zapformer)
 * ------------------------------------------------------------------------- */
struct TasrCoreStream {
    const TasrCoreModel *m;
    size_t               lang;
    float               *audio;
    size_t               audio_len;
    size_t               audio_cap;
    size_t               audio0;
    float               *feats;      /* frames * 80 */
    size_t               feats_n;    /* frames currently stored */
    size_t               feats_cap;  /* capacity in frames */
    size_t               feat0;
    size_t               nfeat;
    size_t               chunks;
    float               *embed_cache; /* 3 * 19 * 128 */
    ZipLayerState      **states;      /* n_stacks x n_layers */
    size_t               processed;
    ZipDecoding          dec;
    int                  finished;
    float               *zap_feats;     /* sliding fbank window for Zapformer */
    size_t               zap_frames;
    size_t               zap_frames_cap;
};

static size_t zip_stream_window(const TasrCoreStream *st) {
    return 2u * st->m->chunk + 13u;
}

void tasr_core_stream_free(TasrCoreStream *st) {
    if (!st) {
        return;
    }
    free(st->audio);
    free(st->feats);
    free(st->embed_cache);
    if (st->states) {
        for (size_t s = 0; s < st->m->n_stacks; ++s) {
            if (st->states[s]) {
                for (size_t l = 0; l < st->m->stacks[s].n_layers; ++l) {
                    zip_layer_state_free(&st->states[s][l]);
                }
                free(st->states[s]);
            }
        }
        free(st->states);
    }
    zip_decoding_free(&st->dec);
    free(st->zap_feats);
    free(st);
}

TasrCoreStream *tasr_core_stream_new(const TasrCoreModel *m, size_t lang_idx) {
    if (!m || lang_idx >= m->n_langs) {
        return NULL;
    }
    TasrCoreStream *st = (TasrCoreStream *)calloc(1, sizeof(*st));
    if (!st) {
        return NULL;
    }
    st->m    = m;
    st->lang = lang_idx;

    if (m->n_stacks > 0u) {
        st->embed_cache = (float *)calloc(3u * ZIP_FW * ZIP_C3, sizeof(float));
        st->states      = (ZipLayerState **)calloc(m->n_stacks, sizeof(ZipLayerState *));
        if (!st->embed_cache || !st->states) {
            goto fail;
        }
        for (size_t s = 0; s < m->n_stacks; ++s) {
            const ZipStack *sk = &m->stacks[s];
            size_t left = m->left / sk->ds;
            size_t d    = sk->dim;
            const ZipLayer *l0 = &sk->layers[0];
            st->states[s] = (ZipLayerState *)calloc(sk->n_layers, sizeof(ZipLayerState));
            if (!st->states[s]) {
                goto fail;
            }
            for (size_t l = 0; l < sk->n_layers; ++l) {
                ZipLayerState *ls = &st->states[s][l];
                size_t n_key = left * l0->attn.heads * l0->attn.qd;
                size_t n_nl  = left * l0->nonlin.hid;
                size_t n_v1  = left * l0->sa1.inp.n;
                size_t n_v2  = left * l0->sa2.inp.n;
                size_t n_c1  = (l0->conv1.kernel / 2u) * d;
                size_t n_c2  = (l0->conv2.kernel / 2u) * d;
                ls->key    = (float *)calloc(n_key ? n_key : 1u, sizeof(float));
                ls->nonlin = (float *)calloc(n_nl  ? n_nl  : 1u, sizeof(float));
                ls->val1   = (float *)calloc(n_v1  ? n_v1  : 1u, sizeof(float));
                ls->val2   = (float *)calloc(n_v2  ? n_v2  : 1u, sizeof(float));
                ls->conv1  = (float *)calloc(n_c1  ? n_c1  : 1u, sizeof(float));
                ls->conv2  = (float *)calloc(n_c2  ? n_c2  : 1u, sizeof(float));
                if (!ls->key || !ls->nonlin || !ls->val1 || !ls->val2 || !ls->conv1 || !ls->conv2) {
                    goto fail;
                }
            }
        }
    }

    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    if (zip_decoding_init(m, &serial, lang_idx, &st->dec) != 0) {
        goto fail;
    }
    return st;

fail:
    tasr_core_stream_free(st);
    return NULL;
}

static int zip_stream_append_zap_feats(TasrCoreStream *st, const float *src, size_t n_frames) {
    if (n_frames == 0u) {
        return 0;
    }
    if (st->zap_frames + n_frames > st->zap_frames_cap) {
        size_t ncap = st->zap_frames_cap ? st->zap_frames_cap * 2u : 256u;
        while (ncap < st->zap_frames + n_frames) {
            ncap *= 2u;
        }
        float *p = (float *)realloc(st->zap_feats, ncap * TASR_FBANK_BINS * sizeof(float));
        if (!p) {
            return -1;
        }
        st->zap_feats      = p;
        st->zap_frames_cap = ncap;
    }
    memcpy(st->zap_feats + st->zap_frames * TASR_FBANK_BINS, src, n_frames * TASR_FBANK_BINS * sizeof(float));
    st->zap_frames += n_frames;
    return 0;
}

static int zip_stream_chunk(TasrCoreStream *st, const TasrExec *ex,
                            const float *feats, ZipTokVec *out_toks) {
    const TasrCoreModel *m = st->m;
    size_t win = zip_stream_window(st);

    if (m->zap) {
        size_t step  = 2u * m->chunk;
        size_t max_f = 2u * (m->left + m->chunk) + 16u;
        if (st->zap_frames == 0u) {
            if (zip_stream_append_zap_feats(st, feats, win) != 0) {
                return -1;
            }
        } else {
            if (zip_stream_append_zap_feats(st, feats + (win - step) * TASR_FBANK_BINS, step) != 0) {
                return -1;
            }
            if (st->zap_frames > max_f) {
                size_t drop = st->zap_frames - max_f;
                memmove(st->zap_feats, st->zap_feats + drop * TASR_FBANK_BINS,
                        max_f * TASR_FBANK_BINS * sizeof(float));
                st->zap_frames = max_f;
            }
        }
        float *enc = NULL;
        size_t te  = 0;
        if (tasr_zap_encode(m->zap, ex, st->zap_feats, st->zap_frames,
                            m->lang_vec + st->lang * m->d0, m->d0,
                            m->chunk, m->left, &enc, &te) != 0) {
            return -1;
        }
        size_t out_step = (m->chunk / 2u > 1u) ? (m->chunk / 2u) : 1u;
        size_t take     = (out_step < te) ? out_step : te;
        if (take == 0u) {
            free(enc);
            return 0;
        }
        size_t enc_dim    = tasr_zap_enc_dim(m->zap);
        const float *slc  = enc + (te - take) * enc_dim;
        uint32_t frame0   = (uint32_t)(st->chunks * out_step);
        int rc = zip_greedy(m, ex, slc, take, st->lang, &st->dec, frame0, out_toks);
        free(enc);
        return rc;
    }

    if (!m->embed) {
        return 0;
    }
    size_t tc = 0;
    float *x  = zip_embed_convs(m->embed, ex, feats, win, 0u, &tc);
    if (!x || tc <= 3u) {
        free(x);
        return -1;
    }
    const size_t row = (size_t)ZIP_FW * (size_t)ZIP_C3;
    float *rows = (float *)malloc((tc + 3u) * row * sizeof(float));
    if (!rows) {
        free(x);
        return -1;
    }
    memcpy(rows, st->embed_cache, 3u * row * sizeof(float));
    memcpy(rows + 3u * row, x, tc * row * sizeof(float));
    free(x);

    size_t t = tc - 3u;
    float *y = zip_embed_convnext(m->embed, ex, rows, tc + 3u);
    memcpy(st->embed_cache, rows + t * row, 3u * row * sizeof(float));
    free(rows);
    if (!y) {
        return -1;
    }
    float *e = zip_embed_finish(m->embed, ex, y, t);
    free(y);
    if (!e) {
        return -1;
    }
    const float *lv = m->lang_vec + st->lang * m->d0;
    for (size_t i = 0; i < t; ++i) {
        zip_add_inplace(e + i * m->d0, lv, m->d0);
    }

    size_t left     = m->left;
    uint8_t *masked = (uint8_t *)calloc(left ? left : 1u, sizeof(uint8_t));
    if (!masked) {
        free(e);
        return -1;
    }
    for (size_t j = 0; j < left; ++j) {
        masked[j] = (j + st->processed < left) ? 1u : 0u;
    }
    st->processed += t;

    float *enc = NULL;
    size_t te  = 0;
    int rc = zip_encode_stacks(m, ex, e, t, st->states, masked, &enc, &te);
    free(masked);
    if (rc != 0) {
        free(enc);
        return -1;
    }
    uint32_t frame0 = (uint32_t)(st->chunks * t / 2u);
    rc = zip_greedy(m, ex, enc, te, st->lang, &st->dec, frame0, out_toks);
    free(enc);
    return rc;
}

int tasr_core_stream_accept(TasrCoreStream *st, const TasrExec *ex,
                            const float *pcm, size_t n,
                            TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (!st) {
        return -1;
    }

    if (n > 0u && pcm) {
        if (st->audio_len + n > st->audio_cap) {
            size_t ncap = st->audio_cap ? st->audio_cap * 2u : 4096u;
            while (ncap < st->audio_len + n) {
                ncap *= 2u;
            }
            float *p = (float *)realloc(st->audio, ncap * sizeof(float));
            if (!p) {
                return -1;
            }
            st->audio     = p;
            st->audio_cap = ncap;
        }
        memcpy(st->audio + st->audio_len, pcm, n * sizeof(float));
        st->audio_len += n;
    }

    size_t total_n = st->audio0 + st->audio_len;
    size_t ready   = st->finished ? tasr_fbank_num_frames(total_n) : tasr_fbank_num_ready(total_n);
    if (ready > st->nfeat) {
        size_t add_f = ready - st->nfeat;
        if (st->feats_n + add_f > st->feats_cap) {
            size_t ncap = st->feats_cap ? st->feats_cap * 2u : 128u;
            while (ncap < st->feats_n + add_f) {
                ncap *= 2u;
            }
            float *p = (float *)realloc(st->feats, ncap * TASR_FBANK_BINS * sizeof(float));
            if (!p) {
                return -1;
            }
            st->feats     = p;
            st->feats_cap = ncap;
        }
        tasr_fbank_frames_at(ex, &st->m->fb, st->audio, st->audio_len, st->audio0,
                             st->nfeat, ready, st->feats + st->feats_n * TASR_FBANK_BINS);
        st->feats_n += add_f;
        st->nfeat    = ready;
    }

    ZipTokVec out = {0};
    size_t win  = zip_stream_window(st);
    size_t step = 2u * st->m->chunk;
    while (st->chunks * step + win <= st->nfeat) {
        size_t s = st->chunks * step - st->feat0;
        if (zip_stream_chunk(st, ex, st->feats + s * TASR_FBANK_BINS, &out) != 0) {
            free(out.data);
            return -1;
        }
        st->chunks++;
    }

    size_t f0 = st->chunks * step;
    if (f0 > st->feat0) {
        size_t drop = f0 - st->feat0;
        if (drop >= st->feats_n) {
            st->feats_n = 0u;
        } else {
            memmove(st->feats, st->feats + drop * TASR_FBANK_BINS,
                    (st->feats_n - drop) * TASR_FBANK_BINS * sizeof(float));
            st->feats_n -= drop;
        }
        st->feat0 = f0;
    }

    size_t a0 = (st->nfeat * 160u > 120u) ? (st->nfeat * 160u - 120u) : 0u;
    if (a0 < st->audio0) {
        a0 = st->audio0;
    }
    if (st->nfeat > 0u && a0 > st->audio0) {
        size_t drop = a0 - st->audio0;
        if (drop >= st->audio_len) {
            st->audio_len = 0u;
        } else {
            memmove(st->audio, st->audio + drop, (st->audio_len - drop) * sizeof(float));
            st->audio_len -= drop;
        }
        st->audio0 = a0;
    }

    *toks_out   = out.data;
    *n_toks_out = out.len;
    return 0;
}

int tasr_core_stream_finish(TasrCoreStream *st, const TasrExec *ex,
                            TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out   = NULL;
    *n_toks_out = 0;
    if (!st) {
        return -1;
    }
    size_t win   = zip_stream_window(st);
    size_t pad_n = win * 160u;
    if (pad_n < 16000u) {
        pad_n = 16000u;
    }
    float *pad = (float *)calloc(pad_n, sizeof(float));
    if (!pad) {
        return -1;
    }
    TasrToken *t1 = NULL, *t2 = NULL;
    size_t n1 = 0, n2 = 0;
    int rc = tasr_core_stream_accept(st, ex, pad, pad_n, &t1, &n1);
    free(pad);
    if (rc != 0) {
        free(t1);
        return -1;
    }
    st->finished = 1;
    rc = tasr_core_stream_accept(st, ex, NULL, 0u, &t2, &n2);
    if (rc != 0) {
        free(t1);
        free(t2);
        return -1;
    }
    if (n1 == 0u) {
        free(t1);
        *toks_out   = t2;
        *n_toks_out = n2;
        return 0;
    }
    if (n2 == 0u) {
        free(t2);
        *toks_out   = t1;
        *n_toks_out = n1;
        return 0;
    }
    TasrToken *all = (TasrToken *)realloc(t1, (n1 + n2) * sizeof(TasrToken));
    if (!all) {
        free(t1);
        free(t2);
        return -1;
    }
    memcpy(all + n1, t2, n2 * sizeof(TasrToken));
    free(t2);
    *toks_out   = all;
    *n_toks_out = n1 + n2;
    return 0;
}
