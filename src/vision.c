/* Image input for Qwen4 / Qwen3.5 / Qwen3.6: picture -> patches -> vision transformer -> tokens.
 *
 *  1. Decode the file (stb_image) and scale it so both sides are multiples of 32 pixels
 *     and the pixel count stays within [64K, image_max_pixels] (same rule as the reference
 *     "smart_resize", antialiased bicubic like the reference image processor).
 *  2. Cut it into 16x16 patches. Each patch (3 colours x 2 identical "frames" x 16 x 16)
 *     becomes a vector; patches are ordered in 2x2 groups.
 *  3. Run the ViT: patch embedding + learned position table (bilinearly resized), then
 *     `depth` blocks of LayerNorm -> attention (2-D rotary positions, every patch sees every
 *     patch) -> LayerNorm -> MLP (GELU).
 *  4. The merger joins each 2x2 group into one vector of the language model's width.
 */
#include "vision.h"
#include "operations/public/vector_math.h"
#include "platform.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "third_party/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

typedef struct {
    const float *n1w, *n1b, *n2w, *n2b, *qkv_b, *proj_b, *fc1_b, *fc2_b;
    QMat qkv, proj, fc1, fc2;
} VBlock;

struct Vision {
    Model *m;
    int depth, D, heads, hd, inter, patch, tpatch, merge, npos, side, out, max_pixels;
    float theta;
    QMat patch_w; const float *patch_b, *pos;
    VBlock *blk;
    const float *mn_w, *mn_b, *mfc1_b, *mfc2_b;
    QMat mfc1, mfc2;
};

static const float *vf32(Model *m, const char *name) {
    QMat q;
    if (model_tensor(m, name, &q) || q.type != WT_F32) return NULL;
    return (const float *)q.data;
}

Vision *vision_load(Model *m, int max_pixels) {
    if (model_cfg(m, C_V_DEPTH) <= 0 || model_cfg(m, C_V_HIDDEN) <= 0) return NULL;
    Vision *v = (Vision *)calloc(1, sizeof(Vision));
    v->m = m;
    v->depth = model_cfg(m, C_V_DEPTH); v->D = model_cfg(m, C_V_HIDDEN); v->heads = model_cfg(m, C_V_HEADS);
    v->hd = v->D / v->heads; v->inter = model_cfg(m, C_V_INTER); v->patch = model_cfg(m, C_V_PATCH);
    v->tpatch = model_cfg(m, C_V_TPATCH); v->merge = model_cfg(m, C_V_MERGE); v->npos = model_cfg(m, C_V_NPOS);
    v->out = model_cfg(m, C_V_OUT); v->theta = (float)model_cfg(m, C_V_THETA);
    v->side = (int)(sqrt((double)v->npos) + 0.5);
    v->max_pixels = max_pixels > 0 ? max_pixels : 1024 * 1024;
    int ok = v->out == model_cfg(m, C_HIDDEN) && v->hd % 4 == 0;
    ok = ok && !model_tensor(m, "visual.patch_embed.proj.weight", &v->patch_w);
    ok = ok && (v->patch_b = vf32(m, "visual.patch_embed.proj.bias")) && (v->pos = vf32(m, "visual.pos_embed.weight"));
    ok = ok && v->patch_w.cols == 3 * v->tpatch * v->patch * v->patch;
    v->blk = (VBlock *)calloc(v->depth, sizeof(VBlock));
    char n[128];
    for (int l = 0; ok && l < v->depth; l++) {
        VBlock *b = &v->blk[l];
#define VF(f, s) (snprintf(n, sizeof n, "visual.blocks.%d.%s", l, s), (b->f = vf32(m, n)) != NULL)
#define VM(f, s) (snprintf(n, sizeof n, "visual.blocks.%d.%s", l, s), !model_tensor(m, n, &b->f))
        ok = VF(n1w, "norm1.weight") && VF(n1b, "norm1.bias") && VF(n2w, "norm2.weight") && VF(n2b, "norm2.bias") &&
             VM(qkv, "attn.qkv.weight") && VF(qkv_b, "attn.qkv.bias") && VM(proj, "attn.proj.weight") &&
             VF(proj_b, "attn.proj.bias") && VM(fc1, "mlp.linear_fc1.weight") && VF(fc1_b, "mlp.linear_fc1.bias") &&
             VM(fc2, "mlp.linear_fc2.weight") && VF(fc2_b, "mlp.linear_fc2.bias");
    }
    ok = ok && (v->mn_w = vf32(m, "visual.merger.norm.weight")) && (v->mn_b = vf32(m, "visual.merger.norm.bias")) &&
         !model_tensor(m, "visual.merger.linear_fc1.weight", &v->mfc1) &&
         (v->mfc1_b = vf32(m, "visual.merger.linear_fc1.bias")) &&
         !model_tensor(m, "visual.merger.linear_fc2.weight", &v->mfc2) &&
         (v->mfc2_b = vf32(m, "visual.merger.linear_fc2.bias"));
    if (!ok) {
        fprintf(stderr, "warning: the model's vision encoder is incomplete; pictures are disabled\n");
        vision_free(v);
        return NULL;
    }
    return v;
}

void vision_free(Vision *v) {
    if (!v) return;
    free(v->blk);
    free(v);
}

/* ------------------------------------------------------------------ small helpers */
static void layernorm(float *out, const float *x, const float *w, const float *b, int n) {
    float mean = 0, var = 0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float r = 1.0f / sqrtf(var / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = (x[i] - mean) * r * w[i] + b[i];
}
static inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
static inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678f)); }

static void add_bias(float *y, const float *b, int T, int n) {
    for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) y[(size_t)t * n + i] += b[i];
}

typedef struct { float *x; int n, cols, kind; } ActCtx;
static void act_task(void *c_, int task, int th) {
    (void)th; ActCtx *c = (ActCtx *)c_;
    float *x = c->x + (size_t)task * c->cols;
    for (int i = 0; i < c->cols; i++) x[i] = c->kind ? gelu_erf(x[i]) : gelu_tanh(x[i]);
}

/* Bidirectional attention. Values are first transposed per head (vt: hd x N) so both
   products become blocked dot products. One task = one head x 24 queries. */
typedef struct { const float *qkv; float *vt, *out; int N, D, hd, heads; } AttCtx;
static void transpose_task(void *c_, int task, int th) {
    (void)th; AttCtx *c = (AttCtx *)c_;
    int h = task, which = 1, hd = c->hd, N = c->N, D3 = 3 * c->D;
    float *dst = c->vt + (size_t)h * hd * N;
    const float *src = c->qkv + (size_t)(which ? 2 : 1) * c->D + h * hd;
    for (int k = 0; k < N; k++)
        for (int d = 0; d < hd; d++) dst[(size_t)d * N + k] = src[(size_t)k * D3 + d];
}
/* C[t*ldc + i] = dot(A row i, B row t) over n values, 4x3 blocks at a time */
static void dots(const float *A, int lda, int na, const float *B, int ldb, int nb, int n, float *C, int ldc) {
    int t = 0;
    for (; t + 3 <= nb; t += 3) {
        int i = 0;
        for (; i + 4 <= na; i += 4) dot4x3_f32(A + (size_t)i * lda, lda, B + (size_t)t * ldb, ldb, n, C + (size_t)t * ldc + i, ldc);
        for (; i < na; i++)
            for (int k = 0; k < 3; k++) C[(size_t)(t + k) * ldc + i] = dot_f32(A + (size_t)i * lda, B + (size_t)(t + k) * ldb, n);
    }
    for (; t < nb; t++)
        for (int i = 0; i < na; i++) C[(size_t)t * ldc + i] = dot_f32(A + (size_t)i * lda, B + (size_t)t * ldb, n);
}
#define QBLK 24
static void att_task(void *c_, int task, int th) {
    (void)th; AttCtx *c = (AttCtx *)c_;
    int N = c->N, hd = c->hd, D3 = 3 * c->D, nqb = (N + QBLK - 1) / QBLK, h = task / nqb, q0 = (task % nqb) * QBLK;
    int nq = q0 + QBLK < N ? QBLK : N - q0;
    const float *vt = c->vt + (size_t)h * hd * N;
    float *s = (float *)malloc(sizeof(float) * (size_t)QBLK * N);
    float scale = 1.0f / sqrtf((float)hd);
    /* scores = Q K^T */
    dots(c->qkv + c->D + h * hd, D3, N, c->qkv + (size_t)q0 * D3 + h * hd, D3, nq, hd, s, N);
    float inv[QBLK];
    for (int q = 0; q < nq; q++) {
        float *sq = s + (size_t)q * N, mx = -1e30f, sum = 0;
        for (int k = 0; k < N; k++) if (sq[k] > mx) mx = sq[k];
        for (int k = 0; k < N; k++) { sq[k] = expf((sq[k] - mx) * scale); sum += sq[k]; }
        inv[q] = 1.0f / sum;
    }
    /* out = P V (V transposed: rows = dims) */
    float *o = c->out + (size_t)q0 * c->D + h * hd;
    dots(vt, N, hd, s, N, nq, N, o, c->D);
    for (int q = 0; q < nq; q++) for (int d = 0; d < hd; d++) o[(size_t)q * c->D + d] *= inv[q];
    free(s);
}

/* ------------------------------------------------------------------ the encoder */
int vision_encode_patches(Vision *v, const float *patches, int gh, int gw, float **emb) {
    int N = gh * gw, D = v->D, hd = v->hd, M = v->merge;
    if (gh % M || gw % M || N <= 0) return -1;
    float *x = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *h = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *big = (float *)malloc(sizeof(float) * (size_t)N * (v->inter > 3 * D ? v->inter : 3 * D));
    float *att = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *vt = (float *)malloc(sizeof(float) * (size_t)N * D);

    /* patch embedding + interpolated learned positions */
    model_tensor_project(v->m, &v->patch_w, patches, N, x);
    add_bias(x, v->patch_b, N, D);
    int bw = gw / M, side = v->side;
    int *ph = (int *)malloc(sizeof(int) * N), *pw = (int *)malloc(sizeof(int) * N);
    for (int p = 0; p < N; p++) {
        int blk = p / (M * M), w = p % (M * M);
        ph[p] = (blk / bw) * M + w / M;
        pw[p] = (blk % bw) * M + w % M;
        float sy = gh > 1 ? (float)ph[p] * (side - 1) / (gh - 1) : 0, sx = gw > 1 ? (float)pw[p] * (side - 1) / (gw - 1) : 0;
        int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
        float fy = sy - y0, fx = sx - x0;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                float wy = a ? fy : 1 - fy, wx = b ? fx : 1 - fx;
                if (wy * wx == 0) continue;
                int yy = y0 + a < side ? y0 + a : side - 1, xx = x0 + b < side ? x0 + b : side - 1;
                axpy_f32(x + (size_t)p * D, wy * wx, v->pos + (size_t)(yy * side + xx) * D, D);
            }
    }
    /* 2-D rotary tables: first quarter of frequencies from the row, second from the column */
    int q4 = hd / 4;
    float *cs = (float *)malloc(sizeof(float) * (size_t)N * hd);  /* cos[half] then sin[half] */
    for (int p = 0; p < N; p++)
        for (int i = 0; i < hd / 2; i++) {
            int fi = i % q4;
            float f = powf(v->theta, -(float)(2 * fi) / (hd / 2));
            float a = (i < q4 ? ph[p] : pw[p]) * f;
            cs[(size_t)p * hd + i] = cosf(a); cs[(size_t)p * hd + hd / 2 + i] = sinf(a);
        }

    for (int l = 0; l < v->depth; l++) {
        const VBlock *b = &v->blk[l];
        for (int t = 0; t < N; t++) layernorm(h + (size_t)t * D, x + (size_t)t * D, b->n1w, b->n1b, D);
        model_tensor_project(v->m, &b->qkv, h, N, big);
        add_bias(big, b->qkv_b, N, 3 * D);
        for (int t = 0; t < N; t++)   /* rotate q and k of every head */
            for (int part = 0; part < 2; part++)
                for (int hh = 0; hh < v->heads; hh++) {
                    float *u = big + (size_t)t * 3 * D + part * D + hh * hd;
                    const float *c = cs + (size_t)t * hd, *s = c + hd / 2;
                    for (int i = 0; i < hd / 2; i++) {
                        float a = u[i], bb = u[i + hd / 2];
                        u[i] = a * c[i] - bb * s[i];
                        u[i + hd / 2] = bb * c[i] + a * s[i];
                    }
                }
        AttCtx ac = {big, vt, att, N, D, hd, v->heads};
        pool_run(transpose_task, &ac, v->heads);
        pool_run(att_task, &ac, v->heads * ((N + QBLK - 1) / QBLK));
        model_tensor_project(v->m, &b->proj, att, N, h);
        add_bias(h, b->proj_b, N, D);
        for (size_t i = 0; i < (size_t)N * D; i++) x[i] += h[i];
        for (int t = 0; t < N; t++) layernorm(h + (size_t)t * D, x + (size_t)t * D, b->n2w, b->n2b, D);
        model_tensor_project(v->m, &b->fc1, h, N, big);
        add_bias(big, b->fc1_b, N, v->inter);
        ActCtx gc = {big, N, v->inter, 0};
        pool_run(act_task, &gc, N);
        model_tensor_project(v->m, &b->fc2, big, N, h);
        add_bias(h, b->fc2_b, N, D);
        for (size_t i = 0; i < (size_t)N * D; i++) x[i] += h[i];
    }

    /* merger: LayerNorm per patch, then each group of M*M patches -> one token */
    int G = N / (M * M), GD = D * M * M;
    for (int t = 0; t < N; t++) layernorm(h + (size_t)t * D, x + (size_t)t * D, v->mn_w, v->mn_b, D);
    float *g1 = (float *)malloc(sizeof(float) * (size_t)G * GD);
    model_tensor_project(v->m, &v->mfc1, h, G, g1);   /* h viewed as G rows of GD */
    add_bias(g1, v->mfc1_b, G, GD);
    ActCtx gc = {g1, G, GD, 1};
    pool_run(act_task, &gc, G);
    float *o = (float *)malloc(sizeof(float) * (size_t)G * v->out);
    model_tensor_project(v->m, &v->mfc2, g1, G, o);
    add_bias(o, v->mfc2_b, G, v->out);
    free(g1); free(x); free(h); free(big); free(att); free(vt); free(ph); free(pw); free(cs);
    *emb = o;
    return G;
}

/* ------------------------------------------------------------------ picture loading */
/* Antialiased bicubic resampling along one axis (the PIL / torchvision method, a = -0.5). */
static float cubic(float x) {
    const float a = -0.5f;
    x = fabsf(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
/* in: n_in samples with stride `is`; out: n_out samples with stride `os`, for `lines` lines */
static void resample_axis(const uint8_t *in, int n_in, size_t is, size_t il, uint8_t *out, int n_out, size_t os,
                          size_t ol, int lines) {
    double scale = (double)n_in / n_out, ss = scale > 1 ? scale : 1, support = 2.0 * ss;
    int ksize = (int)ceil(support) * 2 + 1;
    float *w = (float *)malloc(sizeof(float) * ksize);
    for (int i = 0; i < n_out; i++) {
        double center = (i + 0.5) * scale;
        int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > n_in) xmax = n_in;
        float tot = 0;
        int n = xmax - xmin;
        for (int k = 0; k < n; k++) { w[k] = cubic((float)((k + xmin - center + 0.5) / ss)); tot += w[k]; }
        for (int k = 0; k < n; k++) w[k] /= tot;
        for (int l = 0; l < lines; l++) {
            float acc = 0;
            for (int k = 0; k < n; k++) acc += w[k] * in[l * il + (size_t)(xmin + k) * is];
            int r = (int)lrintf(acc);
            out[l * ol + (size_t)i * os] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
        }
    }
    free(w);
}

int vision_encode_memory(Vision *v, const uint8_t *data, size_t size, float **emb, int *rows, int *cols, char *err, int errcap) {
    if (!v || !data || !size || size > 64u * 1024u * 1024u) {
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "invalid image buffer");
        return -1;
    }
    int W, H, ch;
    uint8_t *img = stbi_load_from_memory(data, (int)size, &W, &H, &ch, 4);
    if (!img) {
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "cannot decode picture: %s", stbi_failure_reason());
        return -1;
    }
    /* transparent parts become white; RGBA -> RGB */
    uint8_t *rgb = (uint8_t *)malloc((size_t)W * H * 3);
    if (!rgb) { stbi_image_free(img); if (err && errcap > 0) snprintf(err, (size_t)errcap, "out of memory decoding image"); return -1; }
    for (size_t i = 0; i < (size_t)W * H; i++) {
        int a = img[4 * i + 3];
        for (int c = 0; c < 3; c++) rgb[3 * i + c] = (uint8_t)((img[4 * i + c] * a + 255 * (255 - a) + 127) / 255);
    }
    stbi_image_free(img);
    if (W <= 0 || H <= 0 || (W > H ? W : H) > 200 * (W < H ? W : H)) {
        free(rgb);
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "picture is too narrow");
        return -1;
    }

    /* target size (the reference smart_resize) */
    int factor = v->patch * v->merge;
    double minp = 65536, maxp = v->max_pixels;
    int hb = (int)lrint((double)H / factor) * factor, wb = (int)lrint((double)W / factor) * factor;
    if ((double)hb * wb > maxp) {
        double beta = sqrt((double)H * W / maxp);
        hb = (int)floor(H / beta / factor) * factor; wb = (int)floor(W / beta / factor) * factor;
        if (hb < factor) hb = factor;
        if (wb < factor) wb = factor;
    } else if ((double)hb * wb < minp) {
        double beta = sqrt(minp / ((double)H * W));
        hb = (int)ceil(H * beta / factor) * factor; wb = (int)ceil(W * beta / factor) * factor;
    }
    if (hb < factor) hb = factor;
    if (wb < factor) wb = factor;
    /* resize: rows first, then columns */
    uint8_t *tmp = (uint8_t *)malloc((size_t)wb * H * 3), *rs = (uint8_t *)malloc((size_t)wb * hb * 3);
    if (!tmp || !rs) {
        free(rgb); free(tmp); free(rs);
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "out of memory resizing image");
        return -1;
    }
    for (int c = 0; c < 3; c++) {
        resample_axis(rgb + c, W, 3, (size_t)W * 3, tmp + c, wb, 3, (size_t)wb * 3, H);
        resample_axis(tmp + c, H, (size_t)wb * 3, 3, rs + c, hb, (size_t)wb * 3, 3, wb);
    }
    free(rgb); free(tmp);

    /* patches in 2x2-group order, each (colour, frame, y, x) */
    int P = v->patch, TP = v->tpatch, M = v->merge, gh = hb / P, gw = wb / P, PD = 3 * TP * P * P;
    float *pt = (float *)malloc(sizeof(float) * (size_t)gh * gw * PD);
    if (!pt) {
        free(rs);
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "out of memory patchifying image");
        return -1;
    }
    int idx = 0;
    for (int br = 0; br < gh / M; br++)
        for (int bc = 0; bc < gw / M; bc++)
            for (int ir = 0; ir < M; ir++)
                for (int ic = 0; ic < M; ic++, idx++) {
                    int y0 = (br * M + ir) * P, x0 = (bc * M + ic) * P;
                    float *d = pt + (size_t)idx * PD;
                    for (int c = 0; c < 3; c++)
                        for (int t = 0; t < TP; t++)
                            for (int y = 0; y < P; y++)
                                for (int x = 0; x < P; x++)
                                    *d++ = rs[((size_t)(y0 + y) * wb + x0 + x) * 3 + c] / 127.5f - 1.0f;
                }
    free(rs);
    int n = vision_encode_patches(v, pt, gh, gw, emb);
    free(pt);
    if (n < 0) {
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "vision encoder failed");
        return -1;
    }
    *rows = gh / M; *cols = gw / M;
    return n;
}

int vision_encode_file(Vision *v, const char *path, float **emb, int *rows, int *cols, char *err, int errcap) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) { if (err && errcap > 0) snprintf(err, (size_t)errcap, "cannot open '%s'", path); return -1; }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    if (len <= 0 || (size_t)len > 64u * 1024u * 1024u) {
        fclose(f);
        if (err && errcap > 0) snprintf(err, (size_t)errcap, "cannot read picture '%s': invalid file size", path);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)len);
    if (!buf) { fclose(f); if (err && errcap > 0) snprintf(err, (size_t)errcap, "out of memory reading '%s'", path); return -1; }
    size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
    int n = vision_encode_memory(v, buf, got, emb, rows, cols, err, errcap);
    free(buf);
    return n;
}
