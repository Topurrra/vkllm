/* Zapformer v10 (causal) encoder for TinyASR.
 * Ported line-by-line from tinyasr/src/zapformer.rs. */

#include "models/tinyasr_internal.h"
#include "formats/public/tinyasr_io.h"
#include "operations/public/tinyasr_kernels.h"

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ZAP_FW        = 19,  /* frequency width after the 3 front-end 3x3 convolutions */
    ZAP_C3        = 128, /* channels out of conv.5 / into ConvNeXt */
    ZAP_NUM_FREQS = 64
};

static const double ZAP_PI = 3.14159265358979323846264338327950288;

static void zap_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) {
        snprintf(err, cap, "%s", msg);
    }
}

static int zap_cfg_range(const TasrTzfFile *tf, const char *key,
                         size_t lo, size_t hi, size_t *out,
                         char *err, size_t cap) {
    int32_t v = 0;
    if (tasr_tzf_cfg_get(tf, key, &v) != 0 || v < 0) {
        zap_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
        return -1;
    }
    size_t u = (size_t)v;
    if (u < lo || u > hi) {
        zap_set_err(err, cap, "model file: a setting is missing or out of range (corrupted or wrong version?)");
        return -1;
    }
    *out = u;
    return 0;
}

static int zap_load_vec(const TasrTzfFile *tf, const char *name, size_t expected_n,
                        float **out, char *err, size_t cap) {
    const TasrTzfTensor *t = tasr_tzf_find(tf, name);
    if (!t) {
        zap_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    float *v = NULL;
    size_t n = 0;
    if (tasr_tzf_tensor_f32(tf, t, &v, &n) != 0) {
        zap_set_err(err, cap, "model file: out of memory reading tensor");
        return -1;
    }
    if (n != expected_n) {
        free(v);
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    *out = v;
    return 0;
}

static int zap_load_scalar(const TasrTzfFile *tf, const char *name, float *out,
                           char *err, size_t cap) {
    float *v = NULL;
    if (zap_load_vec(tf, name, 1u, &v, err, cap) != 0) {
        return -1;
    }
    *out = v[0];
    free(v);
    return 0;
}

static float *zap_transpose_2d(const float *x, size_t rows, size_t cols) {
    float *y = (float *)malloc(rows * cols * sizeof(float));
    if (!y) {
        return NULL;
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    return y;
}

static int zap_load_linear_checked(const TasrTzfFile *tf, const char *prefix,
                                   int has_bias, int has_n, size_t expected_n, size_t expected_k,
                                   TasrLinear *out, char *err, size_t cap) {
    char wname[192];
    char bname[192];
    snprintf(wname, sizeof(wname), "%s.weight", prefix);
    if (has_bias) {
        snprintf(bname, sizeof(bname), "%s.bias", prefix);
    }
    if (tasr_tzf_load_linear(tf, wname, has_bias ? bname : NULL, 0, out, err, cap) != 0) {
        return -1;
    }
    if (out->k != expected_k || (has_n && out->n != expected_n)) {
        tasr_linear_free(out);
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    return 0;
}

static int zap_load_conv_linear(const TasrTzfFile *tf, const char *prefix,
                                size_t cout, size_t cin, TasrLinear *out,
                                char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    char wname[192];
    char bname[192];
    snprintf(wname, sizeof(wname), "%s.weight", prefix);
    snprintf(bname, sizeof(bname), "%s.bias", prefix);

    const TasrTzfTensor *t = tasr_tzf_find(tf, wname);
    if (!t) {
        zap_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    size_t kk = 9u * cin;
    size_t cols = 1u;
    for (uint8_t d = 1; d < t->ndims; ++d) {
        cols *= t->dims[d];
    }
    if (t->ndims < 2 || t->dims[0] != cout || cols != kk) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }

    float *bias = NULL;
    if (zap_load_vec(tf, bname, cout, &bias, err, cap) != 0) {
        return -1;
    }

    out->n = cout;
    out->k = kk;
    out->bias = bias;

    if (t->is_int && t->row_padded == kk && t->group == kk && (kk % 16u) == 0u) {
        int8_t *w_rows = (int8_t *)malloc(cout * kk * sizeof(int8_t));
        float *scales  = NULL;
        size_t n_sc    = 0;
        if (!w_rows || tasr_tzf_tensor_scales(tf, t, &scales, &n_sc) != 0 || n_sc < cout) {
            free(w_rows);
            free(scales);
            tasr_linear_free(out);
            zap_set_err(err, cap, "model file: out of memory loading conv weights");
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
            zap_set_err(err, cap, "model file: out of memory building quantized conv");
            return -1;
        }
        out->kind = TASR_LIN_QUANT;
    } else {
        float *raw = NULL;
        size_t n_raw = 0;
        if (tasr_tzf_tensor_f32(tf, t, &raw, &n_raw) != 0 || n_raw != cout * kk) {
            free(raw);
            tasr_linear_free(out);
            zap_set_err(err, cap, "model file: failed to unpack conv weights");
            return -1;
        }
        float *pv = (float *)malloc(cout * kk * sizeof(float));
        if (!pv) {
            free(raw);
            tasr_linear_free(out);
            zap_set_err(err, cap, "model file: out of memory");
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
            zap_set_err(err, cap, "model file: out of memory packing conv");
            return -1;
        }
        out->kind = TASR_LIN_F32;
    }
    return 0;
}

static void zap_add_inplace(float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        a[i] += b[i];
    }
}

/* -------------------------------------------------------------------------
 * Norms
 * ------------------------------------------------------------------------- */
typedef struct {
    float scale;
    float eps2;
} ZapRmsNorm;

static int zap_rmsnorm_load(const TasrTzfFile *tf, const char *prefix,
                            ZapRmsNorm *out, char *err, size_t cap) {
    char k_scale[192];
    char k_eps[192];
    snprintf(k_scale, sizeof(k_scale), "%s.scale", prefix);
    snprintf(k_eps, sizeof(k_eps), "%s.eps", prefix);
    float scale = 0.0f;
    float eps   = 0.0f;
    if (zap_load_scalar(tf, k_scale, &scale, err, cap) != 0 ||
        zap_load_scalar(tf, k_eps, &eps, err, cap) != 0) {
        return -1;
    }
    if (!isfinite(scale) || !isfinite(eps)) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    float eps2 = eps * eps;
    out->scale = scale;
    out->eps2  = eps2 > 1e-12f ? eps2 : 1e-12f;
    return 0;
}

static void zap_rmsnorm_apply(const ZapRmsNorm *n, float *x, size_t rows, size_t d) {
    float inv_d = 1.0f / (float)d;
    for (size_t r = 0; r < rows; ++r) {
        float *row = x + r * d;
        float s    = tasr_sum_sq(row, d);
        float mult = n->scale / sqrtf(s * inv_d + n->eps2);
        for (size_t c = 0; c < d; ++c) {
            row[c] *= mult;
        }
    }
}

typedef struct {
    float scale;
    float offset;
    float ballast_frames;
    float ballast_sum;
} ZapCausalSeqNorm;

static int zap_seqnorm_load(const TasrTzfFile *tf, const char *prefix,
                            ZapCausalSeqNorm *out, char *err, size_t cap) {
    char k_scale[192], k_off[192], k_brms[192], k_bf[192];
    snprintf(k_scale, sizeof(k_scale), "%s.scale", prefix);
    snprintf(k_off, sizeof(k_off), "%s.offset", prefix);
    snprintf(k_brms, sizeof(k_brms), "%s.ballast_rms", prefix);
    snprintf(k_bf, sizeof(k_bf), "%s.ballast_frames", prefix);
    float scale = 0.0f, offset = 0.0f, brms = 0.0f, bf_raw = 0.0f;
    if (zap_load_scalar(tf, k_scale, &scale, err, cap) != 0 ||
        zap_load_scalar(tf, k_off, &offset, err, cap) != 0 ||
        zap_load_scalar(tf, k_brms, &brms, err, cap) != 0 ||
        zap_load_scalar(tf, k_bf, &bf_raw, err, cap) != 0) {
        return -1;
    }
    if (!isfinite(scale) || !isfinite(offset) || !isfinite(brms) || !isfinite(bf_raw)) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }
    float bf = 100.0f * fabsf(bf_raw);
    out->scale          = scale;
    out->offset         = offset;
    out->ballast_frames = bf;
    out->ballast_sum    = bf * brms * brms;
    return 0;
}

static void zap_seqnorm_apply(const ZapCausalSeqNorm *n, float *x, size_t rows, size_t d) {
    float inv_d = 1.0f / (float)d;
    float run   = n->ballast_sum;
    for (size_t t = 0; t < rows; ++t) {
        float *row  = x + t * d;
        float s     = tasr_sum_sq(row, d);
        run        += s * inv_d;
        float len   = n->ballast_frames + (float)(t + 1u);
        float denom = run > 1e-12f ? run : 1e-12f;
        float mult  = n->scale * sqrtf(len / denom) + n->offset;
        for (size_t c = 0; c < d; ++c) {
            row[c] *= mult;
        }
    }
}

/* -------------------------------------------------------------------------
 * Front-end: ZapEmbed (3x 3x3 Swash convs + 7x7 ConvNeXt + Linear * 0.15)
 * ------------------------------------------------------------------------- */
typedef struct {
    TasrLinear c0;   /* 1 -> 16, 3x3 stride (1,1) pad (0,1) */
    TasrLinear c1;   /* 16 -> 64, 3x3 stride (2,2) pad (0,0) */
    TasrLinear c2;   /* 64 -> 128, 3x3 stride (1,2) pad (0,0) */
    float     *dw_w; /* 7 x 7 x 128 (tap-major) */
    float     *dw_b; /* 128 */
    TasrLinear pw1;
    TasrLinear pw2;
    TasrLinear out;  /* input order (f, c) permuted at load from PyTorch's (c, f) */
} ZapEmbed;

static void zap_embed_free(ZapEmbed *e) {
    tasr_linear_free(&e->c0);
    tasr_linear_free(&e->c1);
    tasr_linear_free(&e->c2);
    free(e->dw_w);
    free(e->dw_b);
    tasr_linear_free(&e->pw1);
    tasr_linear_free(&e->pw2);
    tasr_linear_free(&e->out);
    memset(e, 0, sizeof(*e));
}

static int zap_embed_load(const TasrTzfFile *tf, size_t d0, ZapEmbed *e, char *err, size_t cap) {
    memset(e, 0, sizeof(*e));
    const TasrTzfTensor *ot = tasr_tzf_find(tf, "encoder_embed.out.weight");
    if (!ot) {
        zap_set_err(err, cap, "model file: a tensor is missing (corrupted or wrong version?)");
        return -1;
    }
    const size_t ok = (size_t)ZAP_FW * (size_t)ZAP_C3;
    size_t ocols = 1u;
    for (uint8_t d = 1; d < ot->ndims; ++d) {
        ocols *= ot->dims[d];
    }
    if (ot->ndims < 2 || ot->dims[0] != d0 || ocols != ok) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return -1;
    }

    float *obias = NULL;
    if (zap_load_vec(tf, "encoder_embed.out.bias", d0, &obias, err, cap) != 0) {
        goto fail;
    }
    e->out.n    = d0;
    e->out.k    = ok;
    e->out.bias = obias;

    if (ot->is_int && ot->bits == 8 && ot->row_padded == ok && ot->group == ok) {
        int8_t *w_rows = (int8_t *)malloc(d0 * ok * sizeof(int8_t));
        float *scales  = NULL;
        size_t n_sc    = 0;
        if (!w_rows || tasr_tzf_tensor_scales(tf, ot, &scales, &n_sc) != 0 || n_sc < d0) {
            free(w_rows);
            free(scales);
            zap_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        for (size_t j = 0; j < d0; ++j) {
            for (size_t p = 0; p < ok; ++p) {
                size_t src_p = (p % ZAP_C3) * ZAP_FW + (p / ZAP_C3);
                w_rows[j * ok + p] = tasr_tzf_int_code(tf, ot, j, src_p);
            }
        }
        int rc = tasr_quantf_build(&e->out.qf, d0, ok, w_rows, scales);
        free(w_rows);
        free(scales);
        if (rc != 0) {
            zap_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        e->out.kind = TASR_LIN_QUANTF;
    } else {
        float *ow = NULL;
        size_t n_ow = 0;
        if (tasr_tzf_tensor_f32(tf, ot, &ow, &n_ow) != 0 || n_ow != d0 * ok) {
            free(ow);
            zap_set_err(err, cap, "model file: failed to unpack encoder_embed.out.weight");
            goto fail;
        }
        float *ow2 = (float *)malloc(d0 * ok * sizeof(float));
        if (!ow2) {
            free(ow);
            zap_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        for (size_t j = 0; j < d0; ++j) {
            for (size_t p = 0; p < ok; ++p) {
                size_t src_p = (p % ZAP_C3) * ZAP_FW + (p / ZAP_C3);
                ow2[j * ok + p] = ow[j * ok + src_p];
            }
        }
        free(ow);
        int rc = tasr_packed_from_rows(&e->out.f32, ow2, d0, ok);
        free(ow2);
        if (rc != 0) {
            zap_set_err(err, cap, "model file: out of memory");
            goto fail;
        }
        e->out.kind = TASR_LIN_F32;
    }

    if (zap_load_conv_linear(tf, "encoder_embed.conv.0", 16u, 1u, &e->c0, err, cap) != 0 ||
        zap_load_conv_linear(tf, "encoder_embed.conv.3", 64u, 16u, &e->c1, err, cap) != 0 ||
        zap_load_conv_linear(tf, "encoder_embed.conv.5", ZAP_C3, 64u, &e->c2, err, cap) != 0) {
        goto fail;
    }

    float *dw_raw = NULL;
    if (zap_load_vec(tf, "encoder_embed.convnext.depthwise_conv.weight", ZAP_C3 * 49u, &dw_raw, err, cap) != 0) {
        goto fail;
    }
    e->dw_w = zap_transpose_2d(dw_raw, ZAP_C3, 49u);
    free(dw_raw);
    if (!e->dw_w) {
        zap_set_err(err, cap, "model file: out of memory");
        goto fail;
    }
    if (zap_load_vec(tf, "encoder_embed.convnext.depthwise_conv.bias", ZAP_C3, &e->dw_b, err, cap) != 0) {
        goto fail;
    }
    if (zap_load_linear_checked(tf, "encoder_embed.convnext.pointwise_conv1", 1, 0, 0, ZAP_C3, &e->pw1, err, cap) != 0 ||
        zap_load_linear_checked(tf, "encoder_embed.convnext.pointwise_conv2", 1, 1, ZAP_C3, e->pw1.n, &e->pw2, err, cap) != 0) {
        goto fail;
    }
    return 0;

fail:
    zap_embed_free(e);
    return -1;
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
} ZapConv3Ctx;

static void zap_conv3_task(void *ctx_ptr, size_t blk) {
    ZapConv3Ctx *ctx = (ZapConv3Ctx *)ctx_ptr;
    size_t i0 = blk * ctx->tb;
    size_t nb = ctx->to - i0;
    if (nb > ctx->tb) {
        nb = ctx->tb;
    }
    size_t cin = ctx->cin;
    size_t fo  = ctx->fo;
    size_t n   = ctx->lin->n;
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
                    float *dst = row + (a * 3u + b) * cin;
                    if (ff >= 0 && (size_t)ff < ctx->f) {
                        const float *src = ctx->x + (tt * ctx->f + (size_t)ff) * cin;
                        memcpy(dst, src, cin * sizeof(float));
                    }
                }
            }
        }
    }

    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_linear_apply_into(&serial, ctx->lin, col, nb * fo, yb);
    tasr_swash_inplace(yb, nb * fo * n);
    memcpy(ctx->y_mid + i0 * fo * n, yb, nb * fo * n * sizeof(float));

    free(col);
    free(yb);
}

static float *zap_conv3_swash(const TasrExec *ex, const float *x, size_t t, size_t f,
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
    size_t total_rows = to + 2u * pad;
    float *y = (float *)calloc(total_rows * fo * n, sizeof(float));
    if (!y) {
        *to_out = 0;
        *fo_out = 0;
        return NULL;
    }

    ZapConv3Ctx ctx;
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

    size_t n_blocks = (to + tb - 1u) / tb;
    tasr_exec_run(ex, n_blocks, to * fo * 9u * cin * n, zap_conv3_task, &ctx);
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

typedef struct {
    const ZapEmbed *emb;
    const float    *rows;
    size_t          tc;
    size_t          tb;
    float          *z;
    _Atomic int     oom;
} ZapConvNextCtx;

static void zap_convnext_task(void *ctx_ptr, size_t blk) {
    ZapConvNextCtx *ctx = (ZapConvNextCtx *)ctx_ptr;
    const ZapEmbed *emb = ctx->emb;
    const size_t row    = (size_t)ZAP_FW * (size_t)ZAP_C3;
    size_t i0 = blk * ctx->tb;
    size_t nb = ctx->tc - i0;
    if (nb > ctx->tb) {
        nb = ctx->tb;
    }

    float *y  = (float *)malloc(nb * row * sizeof(float));
    float *h  = (float *)malloc(nb * (size_t)ZAP_FW * emb->pw1.n * sizeof(float));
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
        for (size_t f = 0; f < ZAP_FW; ++f) {
            float *a  = y + (i - i0) * row + f * ZAP_C3;
            size_t f0 = f < 3u ? (3u - f) : 0u;
            size_t f1 = (ZAP_FW + 3u - f < 7u) ? (ZAP_FW + 3u - f) : 7u;
            size_t nt = 0;
            for (size_t dt = 0; dt < 7u; ++dt) {
                const float *r_dt = ctx->rows + (i + dt) * row;
                for (size_t df = f0; df < f1; ++df) {
                    size_t ff = f + df - 3u;
                    w_ptrs[nt] = emb->dw_w + (dt * 7u + df) * ZAP_C3;
                    x_ptrs[nt] = r_dt + ff * ZAP_C3;
                    nt++;
                }
            }
            tasr_taps(a, ZAP_C3, emb->dw_b, w_ptrs, x_ptrs, nt);
        }
    }

    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_linear_apply_into(&serial, &emb->pw1, y, nb * ZAP_FW, h);
    tasr_swash_inplace(h, nb * ZAP_FW * emb->pw1.n);
    tasr_linear_apply_into(&serial, &emb->pw2, h, nb * ZAP_FW, zb);
    zap_add_inplace(zb, ctx->rows + (3u + i0) * row, nb * row);
    memcpy(ctx->z + i0 * row, zb, nb * row * sizeof(float));

    free(y);
    free(h);
    free(zb);
}

static float *zap_embed_forward(const ZapEmbed *emb, const TasrExec *ex,
                                const float *feats, size_t t, size_t *tc_out) {
    size_t t0 = 0, f0 = 0;
    float *x0 = zap_conv3_swash(ex, feats, t, 80u, 1u, &emb->c0, 1u, 1u, 1u, 0u, &t0, &f0);
    if (!x0) {
        *tc_out = 0;
        return NULL;
    }
    size_t t1 = 0, f1 = 0;
    float *x1 = zap_conv3_swash(ex, x0, t0, f0, 16u, &emb->c1, 2u, 2u, 0u, 0u, &t1, &f1);
    free(x0);
    if (!x1) {
        *tc_out = 0;
        return NULL;
    }
    size_t tc = 0, f2 = 0;
    float *rows = zap_conv3_swash(ex, x1, t1, f1, 64u, &emb->c2, 1u, 2u, 0u, 3u, &tc, &f2);
    free(x1);
    if (!rows || tc == 0) {
        free(rows);
        *tc_out = 0;
        return NULL;
    }

    const size_t row = (size_t)ZAP_FW * (size_t)ZAP_C3;
    size_t tb = 128u / ZAP_FW;
    if (tb < 1u) {
        tb = 1u;
    }
    float *z = (float *)malloc(tc * row * sizeof(float));
    if (!z) {
        free(rows);
        *tc_out = 0;
        return NULL;
    }

    ZapConvNextCtx cn_ctx;
    cn_ctx.emb  = emb;
    cn_ctx.rows = rows;
    cn_ctx.tc   = tc;
    cn_ctx.tb   = tb;
    cn_ctx.z    = z;
    atomic_init(&cn_ctx.oom, 0);

    size_t n_blocks = (tc + tb - 1u) / tb;
    size_t work     = tc * ZAP_FW * (2u * ZAP_C3 * emb->pw1.n + 49u * ZAP_C3);
    tasr_exec_run(ex, n_blocks, work, zap_convnext_task, &cn_ctx);
    free(rows);
    if (atomic_load_explicit(&cn_ctx.oom, memory_order_relaxed)) {
        free(z);
        *tc_out = 0;
        return NULL;
    }

    float *out = (float *)malloc(tc * emb->out.n * sizeof(float));
    if (!out) {
        free(z);
        *tc_out = 0;
        return NULL;
    }
    tasr_linear_apply_into(ex, &emb->out, z, tc, out);
    free(z);
    size_t total = tc * emb->out.n;
    for (size_t i = 0; i < total; ++i) {
        out[i] *= 0.15f;
    }
    *tc_out = tc;
    return out;
}

/* -------------------------------------------------------------------------
 * Triangular angular-frequency relative positional basis
 * ------------------------------------------------------------------------- */
static float *zap_angular_freq_basis(size_t t) {
    const double low = 0.001;
    const double lo  = log(low);
    const double hi  = log(1.0 + low);
    double freqs[ZAP_NUM_FREQS];
    freqs[0] = 0.0;
    for (size_t k = 1; k < ZAP_NUM_FREQS; ++k) {
        double a = lo + (hi - lo) * (double)k / (double)(ZAP_NUM_FREQS - 1);
        freqs[k] = ZAP_PI * (exp(a) - low);
    }
    double wl[ZAP_NUM_FREQS], wr[ZAP_NUM_FREQS], sf[ZAP_NUM_FREQS];
    for (size_t k = 0; k < ZAP_NUM_FREQS; ++k) {
        wl[k] = (k == 0) ? (freqs[1] - freqs[0]) : (freqs[k] - freqs[k - 1]);
        wr[k] = (k + 1u == ZAP_NUM_FREQS)
                    ? (freqs[ZAP_NUM_FREQS - 1] - freqs[ZAP_NUM_FREQS - 2])
                    : (freqs[k + 1] - freqs[k]);
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    size_t n_lags   = 2u * t - 1u;
    size_t nf2      = 2u * ZAP_NUM_FREQS;
    float *basis    = (float *)calloc(n_lags * nf2, sizeof(float));
    if (!basis) {
        return NULL;
    }
    size_t zero_idx = t - 1u;
    for (size_t k = 0; k < ZAP_NUM_FREQS; ++k) {
        basis[zero_idx * nf2 + k] = 1.0f;
    }
    for (size_t d = 1; d < t; ++d) {
        double dt      = (double)d;
        double t2      = dt * dt;
        size_t pos_off = (zero_idx + d) * nf2;
        size_t neg_off = (zero_idx - d) * nf2;
        for (size_t k = 0; k < ZAP_NUM_FREQS; ++k) {
            double c      = freqs[k];
            double ang    = c * dt;
            double ang_r  = (c - wr[k]) * dt;
            double ang_l  = (c + wl[k]) * dt;
            double inv_sf = 1.0 / sf[k];
            float re = (float)((((cos(ang) - cos(ang_r)) / (wr[k] * t2) +
                                 (cos(ang) - cos(ang_l)) / (wl[k] * t2)) * inv_sf));
            float im = (float)((((sin(ang) - sin(ang_r)) / (wr[k] * t2) +
                                 (sin(ang) - sin(ang_l)) / (wl[k] * t2)) * inv_sf));
            basis[pos_off + k]                 = re;
            basis[pos_off + ZAP_NUM_FREQS + k] = im;
            basis[neg_off + k]                 = re;
            basis[neg_off + ZAP_NUM_FREQS + k] = -im;
        }
    }
    return basis;
}

/* -------------------------------------------------------------------------
 * Zapformer Blocks: FFN, Conv, Attention, Layer, Stack
 * ------------------------------------------------------------------------- */
typedef struct {
    TasrLinear in_proj;
    TasrLinear out_proj;
} ZapFfn;

static void zap_ffn_free(ZapFfn *f) {
    tasr_linear_free(&f->in_proj);
    tasr_linear_free(&f->out_proj);
}

static int zap_ffn_load(const TasrTzfFile *tf, const char *p, size_t dim,
                        ZapFfn *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    char k_in[192], k_out[192];
    snprintf(k_in, sizeof(k_in), "%s.in_proj", p);
    snprintf(k_out, sizeof(k_out), "%s.out_proj", p);
    if (zap_load_linear_checked(tf, k_in, 1, 0, 0, dim, &out->in_proj, err, cap) != 0 ||
        zap_load_linear_checked(tf, k_out, 1, 1, dim, out->in_proj.n, &out->out_proj, err, cap) != 0) {
        zap_ffn_free(out);
        return -1;
    }
    return 0;
}

static int zap_ffn_add(const ZapFfn *f, const TasrExec *ex, float *src, size_t t, size_t dim) {
    float *h = (float *)malloc(t * f->in_proj.n * sizeof(float));
    float *y = (float *)malloc(t * dim * sizeof(float));
    if (!h || !y) {
        free(h);
        free(y);
        return -1;
    }
    tasr_linear_apply_into(ex, &f->in_proj, src, t, h);
    tasr_silu_inplace(h, t * f->in_proj.n);
    tasr_linear_apply_into(ex, &f->out_proj, h, t, y);
    zap_add_inplace(src, y, t * dim);
    free(h);
    free(y);
    return 0;
}

typedef struct {
    TasrLinear in_proj;
    float     *dw_w; /* kernel x dim (tap-major) */
    float     *wm_w; /* dim */
    TasrLinear out_proj;
    size_t     dim;
    size_t     kernel;
} ZapConv;

static void zap_conv_free(ZapConv *c) {
    tasr_linear_free(&c->in_proj);
    free(c->dw_w);
    free(c->wm_w);
    tasr_linear_free(&c->out_proj);
    memset(c, 0, sizeof(*c));
}

static int zap_conv_load(const TasrTzfFile *tf, const char *p, size_t dim, size_t kernel,
                         ZapConv *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    out->dim    = dim;
    out->kernel = kernel;
    char k_in[192], k_dw[192], k_wm[192], k_out[192];
    snprintf(k_in, sizeof(k_in), "%s.in_proj", p);
    snprintf(k_dw, sizeof(k_dw), "%s.depthwise_conv.weight", p);
    snprintf(k_wm, sizeof(k_wm), "%s.weighted_mean.weights", p);
    snprintf(k_out, sizeof(k_out), "%s.out_proj", p);
    if (zap_load_linear_checked(tf, k_in, 1, 1, 2u * dim, dim, &out->in_proj, err, cap) != 0) {
        goto fail;
    }
    float *dw_raw = NULL;
    if (zap_load_vec(tf, k_dw, dim * kernel, &dw_raw, err, cap) != 0) {
        goto fail;
    }
    out->dw_w = zap_transpose_2d(dw_raw, dim, kernel);
    free(dw_raw);
    if (!out->dw_w) {
        zap_set_err(err, cap, "model file: out of memory");
        goto fail;
    }
    if (zap_load_vec(tf, k_wm, dim, &out->wm_w, err, cap) != 0 ||
        zap_load_linear_checked(tf, k_out, 1, 1, dim, dim, &out->out_proj, err, cap) != 0) {
        goto fail;
    }
    return 0;

fail:
    zap_conv_free(out);
    return -1;
}

static int zap_conv_add(const ZapConv *cv, const TasrExec *ex, float *src, size_t t) {
    size_t d        = cv->dim;
    size_t k        = cv->kernel;
    size_t left_pad = k - 1u;

    float *xs = (float *)malloc(t * d * sizeof(float));
    float *xy = (float *)malloc(t * 2u * d * sizeof(float));
    if (!xs || !xy) {
        free(xs);
        free(xy);
        return -1;
    }
    for (size_t i = 0; i < t * d; ++i) {
        xs[i] = src[i] * 3.0f;
    }
    tasr_linear_apply_into(ex, &cv->in_proj, xs, t, xy);
    free(xs);

    float *x_part = (float *)malloc(t * d * sizeof(float));
    float *y_gate = (float *)malloc(t * d * sizeof(float));
    float *h      = (float *)malloc(t * d * sizeof(float));
    float *cumsum = (float *)calloc(d, sizeof(float));
    if (!x_part || !y_gate || !h || !cumsum) {
        free(xy);
        free(x_part);
        free(y_gate);
        free(h);
        free(cumsum);
        return -1;
    }
    for (size_t i = 0; i < t; ++i) {
        const float *s = xy + i * 2u * d;
        memcpy(x_part + i * d, s, d * sizeof(float));
        memcpy(y_gate + i * d, s + d, d * sizeof(float));
    }
    free(xy);
    tasr_sigmoid_inplace(y_gate, t * d);

    const float *w_ptrs[256];
    const float *x_ptrs[256];
    for (size_t i = 0; i < t; ++i) {
        const float *cur = x_part + i * d;
        for (size_t c = 0; c < d; ++c) {
            cumsum[c] += cur[c];
        }
        float inv_n = 1.0f / (float)(i + 1u);
        float *dst  = h + i * d;
        size_t j0   = (left_pad > i) ? (left_pad - i) : 0u;
        size_t nt   = 0;
        for (size_t j = j0; j < k; ++j) {
            size_t ti  = i + j - left_pad;
            w_ptrs[nt] = cv->dw_w + j * d;
            x_ptrs[nt] = x_part + ti * d;
            nt++;
        }
        tasr_taps(dst, d, NULL, w_ptrs, x_ptrs, nt);
        const float *yg = y_gate + i * d;
        for (size_t c = 0; c < d; ++c) {
            dst[c] = (dst[c] + cumsum[c] * inv_n * cv->wm_w[c]) * yg[c];
        }
    }
    free(x_part);
    free(y_gate);
    free(cumsum);

    tasr_silu_inplace(h, t * d);
    float *out = (float *)malloc(t * d * sizeof(float));
    if (!out) {
        free(h);
        return -1;
    }
    tasr_linear_apply_into(ex, &cv->out_proj, h, t, out);
    free(h);
    zap_add_inplace(src, out, t * d);
    free(out);
    return 0;
}

typedef struct {
    ZapRmsNorm in_norm;
    TasrLinear qkp_in_proj;
    float     *rel_w; /* heads * pd * (2 * ZAP_NUM_FREQS) */
    TasrLinear vg_in_proj;
    float     *wm_w;  /* heads * vd */
    TasrLinear out_proj;
    size_t     heads;
    size_t     qd;
    size_t     pd;
    size_t     vd;
} ZapAttn;

static void zap_attn_free(ZapAttn *a) {
    tasr_linear_free(&a->qkp_in_proj);
    free(a->rel_w);
    tasr_linear_free(&a->vg_in_proj);
    free(a->wm_w);
    tasr_linear_free(&a->out_proj);
    memset(a, 0, sizeof(*a));
}

static int zap_attn_load(const TasrTzfFile *tf, const char *p, size_t dim,
                         size_t heads, size_t qd, size_t pd, size_t vd,
                         ZapAttn *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    out->heads = heads;
    out->qd    = qd;
    out->pd    = pd;
    out->vd    = vd;
    const size_t nf2 = 2u * ZAP_NUM_FREQS;
    char k_norm[192], k_qkp[192], k_rel[192], k_vg[192], k_wm[192], k_out[192];
    snprintf(k_norm, sizeof(k_norm), "%s.in_norm", p);
    snprintf(k_qkp, sizeof(k_qkp), "%s.qkp_in_proj", p);
    snprintf(k_rel, sizeof(k_rel), "%s.rel_pos.weight", p);
    snprintf(k_vg, sizeof(k_vg), "%s.vg_in_proj", p);
    snprintf(k_wm, sizeof(k_wm), "%s.weighted_mean.weights", p);
    snprintf(k_out, sizeof(k_out), "%s.out_proj", p);

    if (zap_rmsnorm_load(tf, k_norm, &out->in_norm, err, cap) != 0 ||
        zap_load_linear_checked(tf, k_qkp, 1, 1, heads * (2u * qd + pd), dim, &out->qkp_in_proj, err, cap) != 0 ||
        zap_load_vec(tf, k_rel, heads * pd * nf2, &out->rel_w, err, cap) != 0 ||
        zap_load_linear_checked(tf, k_vg, 1, 1, 3u * heads * vd, dim, &out->vg_in_proj, err, cap) != 0 ||
        zap_load_vec(tf, k_wm, heads * vd, &out->wm_w, err, cap) != 0 ||
        zap_load_linear_checked(tf, k_out, 1, 1, dim, heads * vd, &out->out_proj, err, cap) != 0) {
        zap_attn_free(out);
        return -1;
    }
    return 0;
}

typedef struct {
    const float *qkp;
    const float *rwb;
    const float *v_all;
    float       *head_outs;
    size_t       t;
    size_t       qdim;
    size_t       vdim;
    size_t       qkp_dim;
    size_t       qd;
    size_t       pd;
    size_t       vd;
    size_t       n_lags;
    size_t       chunk_s;
    size_t       left_chunks;
    float        k_scale;
    _Atomic int  oom;
} ZapAttnHeadCtx;

static void zap_attn_head_task(void *ctx_ptr, size_t hi) {
    ZapAttnHeadCtx *ctx = (ZapAttnHeadCtx *)ctx_ptr;
    size_t t       = ctx->t;
    size_t qd      = ctx->qd;
    size_t pd      = ctx->pd;
    size_t vd      = ctx->vd;
    size_t n_lags  = ctx->n_lags;
    size_t qkp_dim = ctx->qkp_dim;

    float *qh      = (float *)malloc(t * qd * sizeof(float));
    float *ph      = (float *)malloc(t * pd * sizeof(float));
    float *scores  = (float *)malloc(t * t * sizeof(float));
    float *pos_all = (float *)malloc(t * n_lags * sizeof(float));
    TasrPacked rwb_p;
    memset(&rwb_p, 0, sizeof(rwb_p));
    if (!qh || !ph || !scores || !pos_all ||
        tasr_packed_from_cols(&rwb_p, ctx->rwb + hi * pd * n_lags, pd, n_lags) != 0) {
        free(qh);
        free(ph);
        free(scores);
        free(pos_all);
        tasr_packed_free(&rwb_p);
        atomic_store_explicit(&ctx->oom, 1, memory_order_relaxed);
        return;
    }

    float k_scale = ctx->k_scale;
    for (size_t i = 0; i < t; ++i) {
        const float *row = ctx->qkp + i * qkp_dim;
        const float *qs  = row + hi * qd;
        float *qd_dst    = qh + i * qd;
        for (size_t c = 0; c < qd; ++c) {
            qd_dst[c] = qs[c] * k_scale;
        }
        memcpy(ph + i * pd, row + 2u * ctx->qdim + hi * pd, pd * sizeof(float));
    }

    /* scores = (qh * k_scale) @ kh^T: (t x t) */
    tasr_gemm_attn_qk(qh, qd, ctx->qkp + ctx->qdim + hi * qd, qkp_dim, t, t, qd, 1.0f, scores);

    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;
    tasr_gemm_into(&serial, ph, t, &rwb_p, NULL, pos_all);
    tasr_packed_free(&rwb_p);

    for (size_t i = 0; i < t; ++i) {
        float *srow       = scores + i * t;
        const float *prow = pos_all + i * n_lags + (t - 1u - i);
        size_t lo_j = 0;
        size_t hi_j = t;
        if (ctx->chunk_s > 0u) {
            size_t tc   = i / ctx->chunk_s;
            size_t lo_c = (tc > ctx->left_chunks) ? (tc - ctx->left_chunks) : 0u;
            lo_j        = lo_c * ctx->chunk_s;
            hi_j        = (tc + 1u) * ctx->chunk_s;
            if (hi_j > t) {
                hi_j = t;
            }
        }
        if (lo_j == 0u && hi_j == t) {
            for (size_t j = 0; j < t; ++j) {
                srow[j] += prow[j];
            }
        } else {
            for (size_t j = 0; j < t; ++j) {
                srow[j] = (j < lo_j || j >= hi_j) ? -1000.0f : (srow[j] + prow[j]);
            }
        }
        tasr_softmax_inplace(srow, t);
    }

    /* out_h = scores (t x t) @ vh (t x vd) */
    tasr_gemm_attn_wv(scores, ctx->v_all + hi * vd, ctx->vdim, t, t, vd,
                      ctx->head_outs + hi * t * vd, vd);

    free(qh);
    free(ph);
    free(scores);
    free(pos_all);
}

static int zap_attn_add(const ZapAttn *a, const TasrExec *ex,
                        const float *x_qkp, float *x_vg_accum,
                        size_t t, size_t dim, const TasrPacked *basis_p,
                        size_t chunk_s, size_t left_chunks) {
    size_t h       = a->heads;
    size_t qd      = a->qd;
    size_t pd      = a->pd;
    size_t vd      = a->vd;
    size_t qdim    = h * qd;
    size_t vdim    = h * vd;
    size_t qkp_dim = 2u * qdim + h * pd;
    size_t n_lags  = 2u * t - 1u;

    float *xq  = (float *)malloc(t * dim * sizeof(float));
    float *qkp = (float *)malloc(t * qkp_dim * sizeof(float));
    float *rwb = (float *)malloc(h * pd * n_lags * sizeof(float));
    float *vg  = (float *)malloc(t * 3u * vdim * sizeof(float));
    if (!xq || !qkp || !rwb || !vg) {
        free(xq);
        free(qkp);
        free(rwb);
        free(vg);
        return -1;
    }

    memcpy(xq, x_qkp, t * dim * sizeof(float));
    zap_rmsnorm_apply(&a->in_norm, xq, t, dim);
    tasr_linear_apply_into(ex, &a->qkp_in_proj, xq, t, qkp);
    free(xq);

    /* rel_w_basis = rel_w @ basis.T: (h * pd) x n_lags */
    tasr_gemm_into(ex, a->rel_w, h * pd, basis_p, NULL, rwb);

    /* Value & gates */
    tasr_linear_apply_into(ex, &a->vg_in_proj, x_vg_accum, t, vg);

    float *v_all     = (float *)malloc(t * vdim * sizeof(float));
    float *g_in      = (float *)malloc(t * vdim * sizeof(float));
    float *g_out     = (float *)malloc(t * vdim * sizeof(float));
    float *wm        = (float *)malloc(t * vdim * sizeof(float));
    float *cumsum    = (float *)calloc(vdim, sizeof(float));
    float *head_outs = (float *)malloc(h * t * vd * sizeof(float));
    float *out_v     = (float *)malloc(t * vdim * sizeof(float));
    if (!v_all || !g_in || !g_out || !wm || !cumsum || !head_outs || !out_v) {
        free(qkp);
        free(rwb);
        free(vg);
        free(v_all);
        free(g_in);
        free(g_out);
        free(wm);
        free(cumsum);
        free(head_outs);
        free(out_v);
        return -1;
    }

    for (size_t i = 0; i < t; ++i) {
        const float *src = vg + i * 3u * vdim;
        memcpy(v_all + i * vdim, src, vdim * sizeof(float));
        memcpy(g_in + i * vdim, src + vdim, vdim * sizeof(float));
        memcpy(g_out + i * vdim, src + 2u * vdim, vdim * sizeof(float));
    }
    free(vg);
    tasr_sigmoid_inplace(g_in, t * vdim);
    tasr_sigmoid_inplace(g_out, t * vdim);
    for (size_t i = 0; i < t * vdim; ++i) {
        v_all[i] *= g_in[i];
    }
    free(g_in);

    /* Causal weighted mean over gated v_all */
    for (size_t i = 0; i < t; ++i) {
        const float *vrow = v_all + i * vdim;
        float *wrow       = wm + i * vdim;
        float inv_n       = 1.0f / (float)(i + 1u);
        for (size_t c = 0; c < vdim; ++c) {
            cumsum[c] += vrow[c];
            wrow[c]    = cumsum[c] * inv_n * a->wm_w[c];
        }
    }
    free(cumsum);

    ZapAttnHeadCtx hctx;
    hctx.qkp         = qkp;
    hctx.rwb         = rwb;
    hctx.v_all       = v_all;
    hctx.head_outs   = head_outs;
    hctx.t           = t;
    hctx.qdim        = qdim;
    hctx.vdim        = vdim;
    hctx.qkp_dim     = qkp_dim;
    hctx.qd          = qd;
    hctx.pd          = pd;
    hctx.vd          = vd;
    hctx.n_lags      = n_lags;
    hctx.chunk_s     = chunk_s;
    hctx.left_chunks = left_chunks;
    hctx.k_scale     = 1.0f / sqrtf((float)qd);
    atomic_init(&hctx.oom, 0);

    tasr_exec_run(ex, h, h * t * t * (qd + vd), zap_attn_head_task, &hctx);
    free(qkp);
    free(rwb);
    free(v_all);
    if (atomic_load_explicit(&hctx.oom, memory_order_relaxed)) {
        free(head_outs);
        free(out_v);
        free(wm);
        free(g_out);
        return -1;
    }

    for (size_t hi = 0; hi < h; ++hi) {
        const float *oh = head_outs + hi * t * vd;
        for (size_t i = 0; i < t; ++i) {
            memcpy(out_v + i * vdim + hi * vd, oh + i * vd, vd * sizeof(float));
        }
    }
    free(head_outs);

    for (size_t i = 0; i < t * vdim; ++i) {
        out_v[i] = (out_v[i] + wm[i]) * g_out[i];
    }
    free(wm);
    free(g_out);

    float *y = (float *)malloc(t * dim * sizeof(float));
    if (!y) {
        free(out_v);
        return -1;
    }
    tasr_linear_apply_into(ex, &a->out_proj, out_v, t, y);
    free(out_v);
    zap_add_inplace(x_vg_accum, y, t * dim);
    free(y);
    return 0;
}

typedef struct {
    ZapFfn           ff1;
    ZapAttn          attn;
    int              has_conv;
    ZapConv          conv;
    int              has_ff2;
    ZapFfn           ff2;
    ZapCausalSeqNorm norm;
} ZapLayer;

static void zap_layer_free(ZapLayer *l) {
    zap_ffn_free(&l->ff1);
    zap_attn_free(&l->attn);
    if (l->has_conv) {
        zap_conv_free(&l->conv);
    }
    if (l->has_ff2) {
        zap_ffn_free(&l->ff2);
    }
}

static int zap_layer_forward(const ZapLayer *l, const TasrExec *ex, float *src,
                             size_t t, size_t dim, const TasrPacked *basis_p,
                             size_t chunk_s, size_t left_chunks) {
    float *src_orig = (float *)malloc(t * dim * sizeof(float));
    if (!src_orig) {
        return -1;
    }
    memcpy(src_orig, src, t * dim * sizeof(float));

    if (zap_ffn_add(&l->ff1, ex, src, t, dim) != 0 ||
        zap_attn_add(&l->attn, ex, src_orig, src, t, dim, basis_p, chunk_s, left_chunks) != 0) {
        free(src_orig);
        return -1;
    }
    if (l->has_conv) {
        if (zap_conv_add(&l->conv, ex, src, t) != 0) {
            free(src_orig);
            return -1;
        }
        if (l->has_ff2 && zap_ffn_add(&l->ff2, ex, src, t, dim) != 0) {
            free(src_orig);
            return -1;
        }
    }

    size_t total = t * dim;
    for (size_t i = 0; i < total; ++i) {
        src[i] = src_orig[i] + 0.25f * (src[i] - src_orig[i]);
    }
    free(src_orig);

    zap_seqnorm_apply(&l->norm, src, t, dim);
    for (size_t i = 0; i < total; ++i) {
        if (src[i] < -5.0f) {
            src[i] = -5.0f;
        } else if (src[i] > 5.0f) {
            src[i] = 5.0f;
        }
    }
    return 0;
}

typedef struct {
    size_t      ds;
    size_t      dim;
    TasrLinear  proj;   /* dim x (d0 * ds) */
    TasrLinear  proj_t; /* (d0 * ds) x dim */
    float       input_scale;
    float      *residual_scales; /* n_layers + 1 */
    ZapLayer   *layers;
    size_t      n_layers;
} ZapStack;

static void zap_stack_free(ZapStack *st) {
    tasr_linear_free(&st->proj);
    tasr_linear_free(&st->proj_t);
    free(st->residual_scales);
    if (st->layers) {
        for (size_t l = 0; l < st->n_layers; ++l) {
            zap_layer_free(&st->layers[l]);
        }
        free(st->layers);
    }
    memset(st, 0, sizeof(*st));
}

static int zap_stack_forward(const ZapStack *st, const TasrExec *ex, float *x_full,
                             size_t t_pad, size_t d0, size_t chunk_size, size_t left_chunks) {
    size_t t        = t_pad / st->ds;
    size_t full_dim = d0 * st->ds;
    size_t dim      = st->dim;
    size_t chunk_s  = (chunk_size >= st->ds) ? (chunk_size / st->ds) : 0u;

    float *src    = (float *)malloc(t * dim * sizeof(float));
    float *bypass = (float *)malloc(t * dim * sizeof(float));
    float *basis  = zap_angular_freq_basis(t);
    TasrPacked basis_p;
    memset(&basis_p, 0, sizeof(basis_p));
    if (!src || !bypass || !basis ||
        tasr_packed_from_rows(&basis_p, basis, 2u * t - 1u, 2u * ZAP_NUM_FREQS) != 0) {
        free(src);
        free(bypass);
        free(basis);
        tasr_packed_free(&basis_p);
        return -1;
    }
    free(basis);

    /* Zero-copy downsample_by: x_full (t_pad x d0) is already row-major (t x (ds * d0)) */
    tasr_linear_apply_into(ex, &st->proj, x_full, t, src);
    float r0  = st->residual_scales[0];
    float isc = st->input_scale;
    for (size_t i = 0; i < t * dim; ++i) {
        bypass[i] = r0 * src[i];
        src[i]   *= isc;
    }

    for (size_t l = 0; l < st->n_layers; ++l) {
        if (zap_layer_forward(&st->layers[l], ex, src, t, dim, &basis_p, chunk_s, left_chunks) != 0) {
            free(src);
            free(bypass);
            tasr_packed_free(&basis_p);
            return -1;
        }
        float rl = st->residual_scales[l + 1u];
        for (size_t i = 0; i < t * dim; ++i) {
            bypass[i] += rl * src[i];
        }
    }
    free(src);
    tasr_packed_free(&basis_p);

    float *delta = (float *)malloc(t * full_dim * sizeof(float));
    if (!delta) {
        free(bypass);
        return -1;
    }
    tasr_linear_apply_into(ex, &st->proj_t, bypass, t, delta);
    free(bypass);
    zap_add_inplace(x_full, delta, t * full_dim);
    free(delta);
    return 0;
}

/* -------------------------------------------------------------------------
 * Top-level TasrZap Encoder
 * ------------------------------------------------------------------------- */
struct TasrZap {
    ZapEmbed   embed;
    ZapStack  *stacks;
    size_t     n_stacks;
    ZapRmsNorm out_norm;
    size_t     d0;
    size_t     enc_dim;
    size_t     ds_max;
    size_t     out_ds;
};

void tasr_zap_free(TasrZap *z) {
    if (!z) {
        return;
    }
    zap_embed_free(&z->embed);
    if (z->stacks) {
        for (size_t s = 0; s < z->n_stacks; ++s) {
            zap_stack_free(&z->stacks[s]);
        }
        free(z->stacks);
    }
    free(z);
}

size_t tasr_zap_enc_dim(const TasrZap *z) {
    return z ? z->enc_dim : 0u;
}

TasrZap *tasr_zap_load(const TasrTzfFile *tf, char *err, size_t cap) {
    if (!tf) {
        zap_set_err(err, cap, "zapformer: null TZF file");
        return NULL;
    }
    size_t ns = 0, d0 = 0, out_ds = 2u;
    if (zap_cfg_range(tf, "n_stacks", 1u, 16u, &ns, err, cap) != 0 ||
        zap_cfg_range(tf, "encoder_dim.0", 4u, 4096u, &d0, err, cap) != 0) {
        return NULL;
    }
    int32_t out_ds_raw = 0;
    if (tasr_tzf_cfg_get(tf, "output_downsampling_factor", &out_ds_raw) == 0) {
        if (zap_cfg_range(tf, "output_downsampling_factor", 1u, 16u, &out_ds, err, cap) != 0) {
            return NULL;
        }
    }
    if (d0 > SIZE_MAX / out_ds) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        return NULL;
    }
    size_t enc_dim = d0 * out_ds;

    TasrZap *z = (TasrZap *)calloc(1, sizeof(*z));
    if (!z) {
        zap_set_err(err, cap, "zapformer: out of memory");
        return NULL;
    }
    z->d0       = d0;
    z->enc_dim  = enc_dim;
    z->out_ds   = out_ds;
    z->ds_max   = 1u;
    z->n_stacks = ns;
    z->stacks   = (ZapStack *)calloc(ns, sizeof(ZapStack));
    if (!z->stacks) {
        zap_set_err(err, cap, "zapformer: out of memory");
        goto fail;
    }

    for (size_t s = 0; s < ns; ++s) {
        char kbuf[96];
        size_t dim = 0, nl = 0, ds = 0, heads = 0, qd = 0, vd = 0, pd = 0, kernel = 0;

        snprintf(kbuf, sizeof(kbuf), "encoder_dim.%zu", s);
        if (zap_cfg_range(tf, kbuf, 4u, 4096u, &dim, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "num_encoder_layers.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 64u, &nl, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "downsampling_factor.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 64u, &ds, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "num_heads.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 64u, &heads, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "query_head_dim.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 1024u, &qd, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "value_head_dim.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 1024u, &vd, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "pos_head_dim.%zu", s);
        if (zap_cfg_range(tf, kbuf, 1u, 1024u, &pd, err, cap) != 0) goto fail;
        snprintf(kbuf, sizeof(kbuf), "cnn_module_kernel.%zu", s);
        if (zap_cfg_range(tf, kbuf, 0u, 255u, &kernel, err, cap) != 0) goto fail;

        if (ds > z->ds_max) {
            z->ds_max = ds;
        }
        if (d0 > SIZE_MAX / ds) {
            zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }
        size_t full_dim = d0 * ds;

        ZapStack *st = &z->stacks[s];
        st->ds       = ds;
        st->dim      = dim;
        st->n_layers = nl;

        char base[96], wname[160], k_is[160], k_rs[160];
        snprintf(base, sizeof(base), "encoder.encoders.%zu", s);
        snprintf(wname, sizeof(wname), "%s.proj.weight", base);
        snprintf(k_is, sizeof(k_is), "%s.input_scale", base);
        snprintf(k_rs, sizeof(k_rs), "%s.residual_scales", base);

        if (tasr_tzf_load_linear(tf, wname, NULL, 0, &st->proj, err, cap) != 0 ||
            tasr_tzf_load_linear(tf, wname, NULL, 1, &st->proj_t, err, cap) != 0) {
            goto fail;
        }
        if (st->proj.n != dim || st->proj.k != full_dim ||
            st->proj_t.n != full_dim || st->proj_t.k != dim) {
            zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            goto fail;
        }

        if (zap_load_scalar(tf, k_is, &st->input_scale, err, cap) != 0 ||
            !isfinite(st->input_scale) ||
            zap_load_vec(tf, k_rs, nl + 1u, &st->residual_scales, err, cap) != 0) {
            if (!isfinite(st->input_scale)) {
                zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
            }
            goto fail;
        }

        st->layers = (ZapLayer *)calloc(nl, sizeof(ZapLayer));
        if (!st->layers) {
            zap_set_err(err, cap, "zapformer: out of memory");
            goto fail;
        }

        for (size_t l = 0; l < nl; ++l) {
            ZapLayer *ly = &st->layers[l];
            char lp[128], p_ff1[160], p_attn[160], p_conv[160], p_ff2[160], p_norm[160];
            snprintf(lp, sizeof(lp), "%s.layers.%zu", base, l);
            snprintf(p_ff1, sizeof(p_ff1), "%s.feed_forward1", lp);
            snprintf(p_attn, sizeof(p_attn), "%s.self_attn", lp);
            snprintf(p_norm, sizeof(p_norm), "%s.norm", lp);

            if (zap_ffn_load(tf, p_ff1, dim, &ly->ff1, err, cap) != 0 ||
                zap_attn_load(tf, p_attn, dim, heads, qd, pd, vd, &ly->attn, err, cap) != 0) {
                goto fail;
            }
            if (kernel > 0u) {
                snprintf(p_conv, sizeof(p_conv), "%s.conv_module", lp);
                snprintf(p_ff2, sizeof(p_ff2), "%s.feed_forward2", lp);
                if (zap_conv_load(tf, p_conv, dim, kernel, &ly->conv, err, cap) != 0) {
                    goto fail;
                }
                ly->has_conv = 1;
                if (zap_ffn_load(tf, p_ff2, dim, &ly->ff2, err, cap) != 0) {
                    goto fail;
                }
                ly->has_ff2 = 1;
            }
            if (zap_seqnorm_load(tf, p_norm, &ly->norm, err, cap) != 0) {
                goto fail;
            }
        }
    }

    if (z->ds_max % z->out_ds != 0u) {
        zap_set_err(err, cap, "model file: a tensor has an unexpected shape (corrupted or wrong version?)");
        goto fail;
    }
    if (zap_rmsnorm_load(tf, "encoder.out_norm", &z->out_norm, err, cap) != 0 ||
        zap_embed_load(tf, d0, &z->embed, err, cap) != 0) {
        goto fail;
    }
    return z;

fail:
    tasr_zap_free(z);
    return NULL;
}

int tasr_zap_encode(const TasrZap *z, const TasrExec *ex, const float *feats, size_t n_frames,
                    const float *lang_vec, size_t lang_vec_len, size_t chunk, size_t left,
                    float **enc_out, size_t *te_out) {
    *enc_out = NULL;
    *te_out  = 0;
    if (!z || !feats || !lang_vec || n_frames < 9u || lang_vec_len != z->d0) {
        return 0;
    }

    size_t tc = 0;
    float *e = zap_embed_forward(&z->embed, ex, feats, n_frames, &tc);
    if (!e) {
        return -1;
    }
    if (tc == 0u) {
        free(e);
        return 0;
    }

    size_t d0 = z->d0;
    for (size_t i = 0; i < tc; ++i) {
        zap_add_inplace(e + i * d0, lang_vec, d0);
    }

    /* Pad to multiple of ds_max by repeating the last frame. */
    size_t t_pad = ((tc + z->ds_max - 1u) / z->ds_max) * z->ds_max;
    if (t_pad > tc) {
        float *e2 = (float *)realloc(e, t_pad * d0 * sizeof(float));
        if (!e2) {
            free(e);
            return -1;
        }
        e = e2;
        const float *last = e + (tc - 1u) * d0;
        for (size_t i = tc; i < t_pad; ++i) {
            memcpy(e + i * d0, last, d0 * sizeof(float));
        }
    }

    size_t left_chunks = (chunk > 0u) ? (left / chunk) : 0u;
    for (size_t s = 0; s < z->n_stacks; ++s) {
        if (zap_stack_forward(&z->stacks[s], ex, e, t_pad, d0, chunk, left_chunks) != 0) {
            free(e);
            return -1;
        }
    }

    /* Output downsample_by(out_ds) + truncate to ceil(tc / out_ds) + out_norm */
    size_t t_out   = (tc + z->out_ds - 1u) / z->out_ds;
    size_t enc_dim = z->enc_dim;
    zap_rmsnorm_apply(&z->out_norm, e, t_out, enc_dim);
    *enc_out = e;
    *te_out  = t_out;
    return 0;
}
