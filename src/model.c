/* The forward pass of the Qwen "DeltaNet hybrid" family, hand-written.
 *
 * Shape of the model (per token):
 *   embedding -> residual stream(s): 4 parallel streams with hyper-connections (Qwen4) or 1 (Qwen3.5)
 *   N layers, each:  [Qwen4 layer 2 only: Engram n-gram memory]
 *                    norm/mix -> token mixer (Gated DeltaNet, or gated attention every 4th layer) -> add back
 *                    norm/mix -> MLP (dense SwiGLU, or 8 of 256 experts + 1 shared expert)       -> add back
 *   final norm/mix -> output head -> 248,320 next-token scores
 * Optional: one extra "multi-token prediction" layer that guesses the token after next,
 * used to verify several tokens per step (speculative decoding).
 */
#include "model_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void df_capture(Model *m, int slot, int T, const float *src);

#define ROW_CHUNK 16
#define PREFETCH_ROWS 1

/* ------------------------------------------------------------------ tensor lookup */
static const VkllmTensor *find_tensor(const Model *m, const char *name) {
    for (int i = 0; i < m->ndir; i++) if (strncmp(m->dir[i].name, name, 96) == 0) return &m->dir[i];
    return NULL;
}
static QMat get_mat(Model *m, const char *name, int required) {
    QMat q; memset(&q, 0, sizeof q);
    const VkllmTensor *t = find_tensor(m, name);
    if (!t) {
        if (required) { fprintf(stderr, "error: tensor '%s' missing from model file\n", name); exit(1); }
        return q;
    }
    q.data = m->mf.base + t->offset;
    q.type = (int)t->type;
    q.cols = (int)t->shape[t->ndim - 1];
    q.rows = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) q.rows *= (int64_t)t->shape[d];
    q.row_bytes = qmat_row_bytes(q.type, q.cols);
    if (q.type != WT_I64 && q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: tensor '%s' has unexpected size\n", name); exit(1);
    }
    return q;
}
static const float *get_f32(Model *m, const char *name) {
    QMat q = get_mat(m, name, 1);
    if (q.type != WT_F32) { fprintf(stderr, "error: tensor '%s' must be f32\n", name); exit(1); }
    return (const float *)q.data;
}
static QMat sub_rows(const QMat *W, int64_t r0, int64_t n) {
    QMat s = *W; s.data = W->data + (size_t)r0 * W->row_bytes; s.rows = n; return s;
}
int model_tensor(const Model *m, const char *name, QMat *out) {
    *out = get_mat((Model *)m, name, 0);
    return out->data ? 0 : -1;
}

/* ------------------------------------------------------------------ batched matmul */
typedef struct {
    QMat W; int T;
    const float *xf; int xf_stride;
    const int8_t *xq; const float *xd;
    float *out; int out_stride;
} MMJob;
typedef struct { MMJob *jobs; int njobs; int *first; int *chunk; } MMCtx;

static void mm_task(void *vctx, int task, int thread) {
    (void)thread;
    MMCtx *c = (MMCtx *)vctx;
    int lo = 0, hi = c->njobs - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (c->first[mid] <= task) lo = mid; else hi = mid - 1; }
    const MMJob *j = &c->jobs[lo];
    int64_t r0 = (int64_t)(task - c->first[lo]) * c->chunk[lo], r1 = r0 + c->chunk[lo];
    if (r1 > j->W.rows) r1 = j->W.rows;
    int cols = j->W.cols, nb = cols / QBLOCK;
    float res[4];
    size_t rb = j->W.row_bytes;
    for (int64_t r = r0; r < r1; r++) {
        if (r + PREFETCH_ROWS < r1) prefetch_lines((const char *)j->W.data + (size_t)(r + PREFETCH_ROWS) * rb, rb);
        for (int t0 = 0; t0 < j->T; t0 += 4) {
            int nt = j->T - t0 < 4 ? j->T - t0 : 4;
            dot_rows(&j->W, r, nt, j->xf ? j->xf + (size_t)t0 * j->xf_stride : NULL, j->xf_stride,
                     j->xq ? j->xq + (size_t)t0 * cols : NULL, j->xd ? j->xd + t0 * XD_ROW(nb) : NULL, cols, res);
            for (int i = 0; i < nt; i++) j->out[(size_t)(t0 + i) * j->out_stride + r] = res[i];
        }
    }
}
static void mm_run(MMJob *jobs, int njobs) {
    int stack_first[64], stack_chunk[64];
    int *first = njobs <= 64 ? stack_first : (int *)malloc(sizeof(int) * njobs);
    int *chunk = njobs <= 64 ? stack_chunk : (int *)malloc(sizeof(int) * njobs);
    int total = 0, n = 0;
    MMJob *packed = jobs;
    int64_t all_rows = 0;
    for (int i = 0; i < njobs; i++) if (jobs[i].T > 0) all_rows += jobs[i].W.rows;
    /* Each task streams a contiguous run of rows (long runs keep the hardware prefetcher
       busy), while leaving ~6 tasks per thread for load balancing. */
    int64_t target = all_rows / ((int64_t)pool_size() * 6);
    for (int i = 0; i < njobs; i++) {
        if (jobs[i].T <= 0 || jobs[i].W.rows <= 0) continue;
        int64_t ch = target / (jobs[i].T > 4 ? 4 : jobs[i].T);
        ch = ch < ROW_CHUNK ? ROW_CHUNK : ch > 1024 ? 1024 : ch;
        packed[n] = jobs[i];
        chunk[n] = (int)ch;
        first[n++] = total;
        total += (int)((jobs[i].W.rows + ch - 1) / ch);
    }
    if (n) { MMCtx c = {packed, n, first, chunk}; pool_run(mm_task, &c, total); }
    if (first != stack_first) { free(first); free(chunk); }
}
static MMJob job(const QMat *W, int T, const float *xf, int xf_stride, const int8_t *xq, const float *xd,
                 float *out, int out_stride) {
    MMJob j; j.W = *W; j.T = T; j.xf = xf; j.xf_stride = xf_stride; j.xq = xq; j.xd = xd;
    j.out = out; j.out_stride = out_stride; return j;
}

/* quantize T rows (row stride `stride`) of width cols into q (stride cols) */
typedef struct { const float *x; int stride, cols; int8_t *q; float *d; } QCtx;
static void q_task(void *v, int t, int th) {
    (void)th; QCtx *c = (QCtx *)v;
    quantize_row_q8(c->x + (size_t)t * c->stride, c->q + (size_t)t * c->cols, c->d + t * XD_ROW(c->cols / QBLOCK), c->cols);
}
static void quant_rows(const float *x, int T, int cols, int stride, int8_t *q, float *d) {
    QCtx c = {x, stride, cols, q, d};
    if ((size_t)T * cols < 65536) { for (int t = 0; t < T; t++) q_task(&c, t, 0); return; }
    pool_run(q_task, &c, T);
}
/* ------------------------------------------------------------------ input skipping
   While writing (1-5 tokens at a time), the inputs of a projection that are close to zero
   barely change its output, so their columns of weights are not read at all ("TEAL"). Per
   token, the `frac` smallest |x| are dropped (a k-th-smallest search, no calibration); the
   weights come from a copy stored column by column, so a dropped input skips one
   contiguous run of memory. With several tokens (checking guesses), a column is read if any
   token needs it. Prompts use the normal path. */
static float kth_smallest(float *a, int n, int k) {   /* k: 0-based; reorders a */
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float x = a[(lo + hi) >> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < x) i++;
            while (a[j] > x) j--;
            if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return a[k];
}
/* the k-th smallest (0-based) of |a[0..n)|, exactly: a count of the values by their top bits
   finds the narrow range that holds it, then only the values in that range are searched.
   tmp: room for n floats */
static float kth_abs(const float *a, int n, int k, float *tmp) {
    uint32_t h[2][2048];   /* two counts (even/odd values), so equal neighbours don't wait for each other */
    memset(h, 0, sizeof h);
    int j = 0;
    for (; j + 2 <= n; j += 2) {
        uint32_t u0, u1;
        memcpy(&u0, a + j, 4); memcpy(&u1, a + j + 1, 4);
        h[0][(u0 & 0x7FFFFFFFu) >> 20]++; h[1][(u1 & 0x7FFFFFFFu) >> 20]++;
    }
    if (j < n) { uint32_t u; memcpy(&u, a + j, 4); h[0][(u & 0x7FFFFFFFu) >> 20]++; }
    uint32_t bin = 0, below = 0;
    while (below + h[0][bin] + h[1][bin] <= (uint32_t)k) { below += h[0][bin] + h[1][bin]; bin++; }
    int m = 0;
    for (j = 0; j < n; j++) {
        uint32_t u;
        memcpy(&u, a + j, 4); u &= 0x7FFFFFFFu;
        memcpy(tmp + m, &u, 4);
        m += (u >> 20) == bin;
    }
    return kth_smallest(tmp, m, k - (int)below);
}
/* The inputs are split into one share per thread; each share's sums (whole columns: long reads
   from RAM) go to its own buffer, and the buffers are added up in order, so the result does not
   depend on which thread did what. */
typedef struct { Model *m; const QMat *W; int n, T, per, nt; float *y; int ys; } SkCtx;
static void skip_task(void *v, int task, int th) {
    (void)th;
    SkCtx *c = (SkCtx *)v;
    Model *m = c->m;
    int i0 = task * c->per, i1 = i0 + c->per < c->n ? i0 + c->per : c->n, cols = c->W->cols;
    float *p = m->sk_part + (size_t)task * m->sk_ps;
    memset(p, 0, sizeof(float) * (size_t)c->T * cols);
    if (i1 > i0) cols_accum(c->W, m->sk_idx + i0, i1 - i0, m->sk_c + i0, m->sk_cs, c->T, p, cols, 0, cols / QBLOCK);
}
static void skip_sum_task(void *v, int task, int th) {
    (void)th;
    SkCtx *c = (SkCtx *)v;
    Model *m = c->m;
    int cols = c->W->cols, per = ((cols + m->nthreads - 1) / m->nthreads + 63) & ~63;
    int o0 = task * per, o1 = o0 + per < cols ? o0 + per : cols;
    if (o1 <= o0) return;
    for (int t = 0; t < c->T; t++) {
        float *y = c->y + (size_t)t * c->ys;
        if (!c->nt) { memset(y + o0, 0, sizeof(float) * (o1 - o0)); continue; }
        memcpy(y + o0, m->sk_part + (size_t)t * cols + o0, sizeof(float) * (o1 - o0));
        for (int h = 1; h < c->nt; h++) axpy_f32(y + o0, 1.0f, m->sk_part + (size_t)h * m->sk_ps + (size_t)t * cols + o0, o1 - o0);
    }
}
/* A projection is skipped from its column copy when writing (a few words at a time) and when at
   least m->skip_min (20%) of its inputs would be left out: below that the column pass costs more than it
   saves, so it is computed the normal way. */
static int skip_on(const Model *m, const QMat *WT, int T, float frac) {
    return m->skip > 0 && WT->data && T <= SPEC_MAX + 1 && frac >= m->skip_min;
}
/* y (T rows, stride ys) = W x, from W's column copy WT, leaving out the inputs of each row
   whose |x| is among the `frac` smallest */
static void skip_mm(Model *m, const QMat *WT, float frac, const float *x, int xs, int T, float *y, int ys) {
    int I = (int)WT->rows, k = (int)(frac * (float)I), cs = m->sk_cs;
    float thr[SPEC_MAX + 1];
    for (int t = 0; t < T; t++) {
        thr[t] = -1.0f;
        if (k < 1) continue;
        thr[t] = kth_abs(x + (size_t)t * xs, I, k - 1, m->sk_abs);   /* like torch.kthvalue(k): keep |x| > thr */
    }
    int n = 0;   /* the list of inputs kept by at least one row (written without branches) */
    if (T == 1) {
        float th = thr[0];
        for (int j = 0; j < I; j++) { float v = x[j]; m->sk_idx[n] = j; m->sk_c[n] = v; n += fabsf(v) > th; }
    } else
        for (int j = 0; j < I; j++) {
            int any = 0;
            for (int t = 0; t < T; t++) {
                float v = x[(size_t)t * xs + j];
                int keep = fabsf(v) > thr[t];
                m->sk_c[t * cs + n] = keep ? v : 0.0f;
                any |= keep;
            }
            m->sk_idx[n] = j;
            n += any;
        }
    /* one share of the inputs per thread (at least 32 each), then the outputs split to add up */
    int nth = m->nthreads, per = ((n + nth - 1) / nth + 7) & ~7;
    if (per < 32) per = 32;
    SkCtx c = {m, WT, n, T, per, n > 0 ? (n + per - 1) / per : 0, y, ys};
    pool_run(skip_task, &c, c.nt);
    pool_run(skip_sum_task, &c, nth);
}

/* Full-precision activations (the vision encoder has a few tokens with huge values that
   8-bit activation rounding would damage): each task unpacks 16 weight rows to floats and
   multiplies them with all T rows. */
typedef struct { const QMat *W; const float *X; int T; float *Y; } FMCtx;
static void fm_task(void *vc, int task, int th) {
    (void)th; const FMCtx *c = (const FMCtx *)vc;
    int cols = c->W->cols;
    int64_t r0 = (int64_t)task * 16, r1 = r0 + 16 < c->W->rows ? r0 + 16 : c->W->rows;
    float *w = (float *)malloc(sizeof(float) * (size_t)16 * cols);
    for (int64_t r = r0; r < r1; r++) dequant_row(c->W, r, w + (size_t)(r - r0) * cols);
    int64_t rows = c->W->rows, nr = r1 - r0;
    int t = 0;
    for (; t + 3 <= c->T; t += 3) {
        const float *x = c->X + (size_t)t * cols;
        float *y = c->Y + (size_t)t * rows;
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) dot4x3_f32(w + (size_t)(r - r0) * cols, cols, x, cols, cols, y + r, (int)rows);
        for (; r < r1; r++)
            for (int k = 0; k < 3; k++) y[k * rows + r] = dot_f32(w + (size_t)(r - r0) * cols, x + (size_t)k * cols, cols);
    }
    for (; t < c->T; t++) {
        const float *x = c->X + (size_t)t * cols;
        float *y = c->Y + (size_t)t * rows;
        for (int64_t r = r0; r < r1; r++) y[r] = dot_f32(w + (size_t)(r - r0) * cols, x, cols);
    }
    (void)nr;
    free(w);
}
void model_matmul(const QMat *W, const float *X, int T, float *Y) {
    FMCtx c = {W, X, T, Y};
    pool_run(fm_task, &c, (int)((W->rows + 15) / 16));
}
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
/* y[t][0..n) += b for T rows of stride `stride` (Llama attention_bias / mlp_bias) */
static void bias_rows(float *y, int stride, const float *b, int n, int T) {
    if (!b) return;
    for (int t = 0; t < T; t++) { float *r = y + (size_t)t * stride; for (int i = 0; i < n; i++) r[i] += b[i]; }
}
static inline float siluf(float x) { return x / (1.0f + expf(-x)); }
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/* RoPE on the first `rot` dims (rotate-half layout). With multimodal positions, frequency
   i uses the height (i%3==1) or width (i%3==2) coordinate, interleaved, as in Qwen3.5/Qwen4. */
static void rope3(const Model *m, float *x, const int *p3) {
    int rot = m->c[C_ROT_DIM], half = rot / 2;
    int sh = m->c[C_MROPE_H], sw = m->c[C_MROPE_W];
    for (int i = 0; i < half; i++) {
        int p = p3[0];
        if (i % 3 == 1 && i < 3 * sh) p = p3[1];
        else if (i % 3 == 2 && i < 3 * sw) p = p3[2];
        float f = (float)p * m->inv_freq[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

/* RoPE of one head with this layer's table and size (the model's own for most models; Gemma 4's global layers have another table) */
static void rope_l(const Model *m, const Layer *L, float *x, const int *p3) {
    int half = L->rot / 2, sh = m->c[C_MROPE_H], sw = m->c[C_MROPE_W];
    const float *inv = L->inv ? L->inv : m->inv_freq;
    for (int i = 0; i < half; i++) {
        int p = p3[0];
        if (i % 3 == 1 && i < 3 * sh) p = p3[1];
        else if (i % 3 == 2 && i < 3 * sw) p = p3[2];
        float f = (float)p * inv[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}
/* RMS normalisation without a weight (Gemma 4's value norm); out may be x */
static void rms_plain(float *out, const float *x, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r;
}
static inline float gelu_tanhf(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

/* ------------------------------------------------------------------ residual stream(s)
   Qwen4: the hidden state is 4 parallel streams. Before each block, a small learned
   network decides how to blend the 4 streams into one input; after the block, its output
   is added back into every stream with a learned strength (hyper-connections).
   Qwen3.5: one stream, RMS-normalised before each block, block output added back. */
static void hyper_in(Model *m, const HyperConn *hc, int T, float *X, float *inj) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D, R = m->c[C_HC_RANK];
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++)
            rmsnorm(m->normed + (size_t)t * W + s * D, m->H + (size_t)t * W + s * D, hc->norm + s * D, D, m->eps, 1);
    MMJob j[2]; int nj = 0;
    if (hc->down.type != WT_F32) quant_rows(m->normed, T, W, W, m->qa, m->qad);
    j[nj++] = job(&hc->down, T, m->normed, W, m->qa, m->qad, m->mid, R);
    if (inj) j[nj++] = job(&hc->inj, T, m->normed, W, m->qa, m->qad, m->injraw, HC);
    mm_run(j, nj);
    for (int i = 0; i < T * R; i++) m->mid[i] = siluf(m->mid[i] / (float)HC);
    if (hc->up.type != WT_F32) quant_rows(m->mid, T, R, R, m->qb, m->qbd);
    j[0] = job(&hc->up, T, m->mid, R, m->qb, m->qbd, m->upb, W);
    mm_run(j, 1);
    for (int t = 0; t < T; t++) {
        const float *nr = m->normed + (size_t)t * W, *u = m->upb + (size_t)t * W;
        float *x = X + (size_t)t * D;
        for (int i = 0; i < D; i++) {
            float acc = 0;
            for (int s = 0; s < HC; s++) acc += sigmoidf(u[s * D + i]) * nr[s * D + i];
            x[i] = acc / (float)HC;
        }
        if (inj) for (int s = 0; s < HC; s++) inj[t * HC + s] = 2.0f * sigmoidf(m->injraw[t * HC + s] / (float)HC);
    }
}
static void mix_in(Model *m, const HyperConn *hc, const float *norm, int T) {
    int D = m->c[C_HIDDEN];
    if (m->HCn > 1) { hyper_in(m, hc, T, m->X, m->inj); return; }
    for (int t = 0; t < T; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)t * D, norm, D, m->eps, 1);
}
static void mix_out(Model *m, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D;
    if (HC > 1) {
        for (int t = 0; t < T; t++)
            for (int s = 0; s < HC; s++) axpy_f32(m->H + (size_t)t * W + s * D, m->inj[t * HC + s], m->Y + (size_t)t * D, D);
    } else {
        for (int t = 0; t < T; t++) axpy_f32(m->H + (size_t)t * D, 1.0f, m->Y + (size_t)t * D, D);
    }
}

/* ------------------------------------------------------------------ Engram (PLE)
   A 160-million-row table of n-gram embeddings. For each token we hash the last 2 and 3
   tokens 8 ways each, fetch 16 rows (only ~1 KB), and mix them into the residual streams. */
static int ngram_tok(const Model *m, int p, int shift) {
    int eos = m->c[C_EOS];
    if (shift == 0) return m->hist[p];
    if (p - shift < 0) return eos;
    for (int q = p - shift; q < p; q++) if (m->hist[q] == eos) return eos;
    return m->hist[p - shift];
}
typedef struct { Model *m; int T; int64_t *ids; } PleCtx;
static void ple_fetch_task(void *v, int task, int thread) {
    PleCtx *c = (PleCtx *)v; Model *m = c->m; Ple *P = &m->ple;
    int t = task / P->n_heads, h = task % P->n_heads;
    int64_t row = c->ids[task];
    float *dst = m->E + (size_t)t * m->c[C_PLE_DIM] + (size_t)h * P->head_dim;
    size_t rb = P->table.row_bytes;
    if (m->engram_direct) {
        uint64_t off = P->table_file_off + (uint64_t)row * rb;
        uint64_t a = off & ~(uint64_t)4095;
        uint32_t len = (uint32_t)(((off + rb) - a + 4095) & ~(uint64_t)4095);
        uint8_t *buf = m->iobuf + (size_t)thread * 65536;
        if (len <= 65536 && raw_read(&m->raw, buf, a, len) >= (int)(off + rb - a)) {
            dequant_row_raw(P->table.type, buf + (off - a), P->head_dim, dst);
            return;
        }
    }
    dequant_row(&P->table, row, dst);
}
static void ple_forward(Model *m, int T) {
    Ple *P = &m->ple;
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D, PD = m->c[C_PLE_DIM];
    int ng = m->c[C_NGRAM], hpn = m->c[C_HEADS_PER_NGRAM], K = m->c[C_PLE_CONV_K], dil = ng;
    int NS = P->nslot;
    int64_t *ids = (int64_t *)malloc(sizeof(int64_t) * T * P->n_heads);
    for (int t = 0; t < T; t++) {
        int p = m->pos + t;
        uint64_t tk[8];
        for (int s = 0; s < ng; s++) tk[s] = (uint64_t)ngram_tok(m, p, s);
        for (int n = 2; n <= ng; n++) {
            uint64_t mixed = tk[0] * (uint64_t)P->mult[0];
            for (int s = 1; s < n; s++) mixed ^= tk[s] * (uint64_t)P->mult[s];
            for (int h = (n - 2) * hpn; h < (n - 1) * hpn; h++)
                ids[t * P->n_heads + h] = (int64_t)(mixed % (uint64_t)P->head_size[h]) + P->head_off[h];
        }
    }
    PleCtx pc = {m, T, ids};
    pool_run(ple_fetch_task, &pc, T * P->n_heads);
    free(ids);

    if (P->key.type != WT_F32 || P->value.type != WT_F32) quant_rows(m->E, T, PD, PD, m->qa, m->qad);
    MMJob j[2];
    j[0] = job(&P->key, T, m->E, PD, m->qa, m->qad, m->KB, W);
    j[1] = job(&P->value, T, m->E, PD, m->qa, m->qad, m->VB, D);
    mm_run(j, 2);

    float *kn = m->tmp, *qn = m->tmp + D, *gvn = m->tmp + 2 * D;
    for (int t = 0; t < T; t++) {
        int p = m->pos + t;
        float *h = m->H + (size_t)t * W, *gv = m->GV;
        for (int s = 0; s < HC; s++) {
            rmsnorm(kn, m->KB + (size_t)t * W + s * D, P->norm_key + s * D, D, m->eps, 1);
            rmsnorm(qn, h + s * D, P->norm_query + s * D, D, m->eps, 1);
            float g = dot_f32(kn, qn, D) / sqrtf((float)D);
            float a = fabsf(g); if (a < 1e-6f) a = 1e-6f;
            g = sqrtf(a) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
            float sg = sigmoidf(g);
            for (int i = 0; i < D; i++) gv[s * D + i] = sg * m->VB[(size_t)t * D + i];
        }
        for (int s = 0; s < HC; s++) rmsnorm(gvn + s * D, gv + s * D, P->norm_conv + s * D, D, m->eps, 1);
        for (int c = 0; c < W; c++) {
            const float *w = P->conv_w + (size_t)c * K;
            float y = w[K - 1] * gvn[c];
            for (int jj = 0; jj < K - 1; jj++) {
                int pp = p - dil * (K - 1 - jj);
                if (pp >= 0) y += w[jj] * P->ring[(size_t)(pp % NS) * W + c];
            }
            h[c] += gv[c] + siluf(y);
        }
        memcpy(P->ring + (size_t)(p % NS) * W, gvn, sizeof(float) * W);
    }
}

/* ------------------------------------------------------------------ Gated DeltaNet
   A "linear attention" layer: instead of looking back at every past token, each head
   keeps a fixed 128x128 memory matrix that is updated with the delta rule every token. */
typedef struct { Model *m; Layer *L; int T; } LinCtx;
static int conv_slots(const Model *m) { int K = m->c[C_CONV_K]; return (K > 1 ? K - 1 : 1) + RING_EXTRA; }
static void lin_conv_task(void *v, int task, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v; Model *m = c->m; Layer *L = c->L;
    int K = m->c[C_CONV_K], CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    int NS = conv_slots(m);
    int c0 = task * 256, c1 = c0 + 256 < CD ? c0 + 256 : CD;
    for (int t = 0; t < c->T; t++) {
        int p = m->slot0 + t;
        float *x = m->QKV + (size_t)t * CD;
        float *keep = L->conv_ring + (size_t)(p % NS) * CD;
        for (int ch = c0; ch < c1; ch++) {
            const float *w = L->conv_w + (size_t)ch * K;
            float in = x[ch], y = w[K - 1] * in;
            for (int j = 0; j < K - 1; j++) {
                int pp = p - (K - 1) + j;
                if (pp >= 0) y += w[j] * L->conv_ring[(size_t)(pp % NS) * CD + ch];
            }
            keep[ch] = in;
            x[ch] = siluf(y);
        }
    }
}
static void lin_head_task(void *v, int h, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v; Model *m = c->m; Layer *L = c->L;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int KD = nk * dk, VD = nv * dv, CD = 2 * KD + VD;
    int kh = h / (nv / nk);
    float q[512], k[512], o[512];
    size_t ssz = (size_t)dk * dv;
    float *S = L->S + (size_t)h * ssz;
    float A = expf(L->A_log[h]), qs = 1.0f / sqrtf((float)dk);
    for (int t = 0; t < c->T; t++) {
        const float *row = m->QKV + (size_t)t * CD;
        memcpy(q, row + kh * dk, sizeof(float) * dk);
        memcpy(k, row + KD + kh * dk, sizeof(float) * dk);
        const float *vv = row + 2 * KD + h * dv;
        float nq = 1.0f / sqrtf(sum_sq(q, dk) + 1e-6f), nkk = 1.0f / sqrtf(sum_sq(k, dk) + 1e-6f);
        for (int i = 0; i < dk; i++) { q[i] *= nq * qs; k[i] *= nkk; }
        float g = -A * softplusf(m->BA[(size_t)t * 2 * nv + nv + h] + L->dt_bias[h]);
        float beta = sigmoidf(m->BA[(size_t)t * 2 * nv + h]);
        gated_delta_step(S, q, k, vv, expf(g), beta, o, dk, dv);
        if (t < m->snap_n) memcpy(L->S_snap + ((size_t)t * nv + h) * ssz, S, sizeof(float) * ssz);
        /* gated RMSNorm: norm(o) * w * gate(z) */
        float inv = 1.0f / sqrtf(sum_sq(o, dv) / (float)dv + m->eps);
        const float *z = m->Z + (size_t)t * VD + h * dv;
        float *dst = m->CORE + (size_t)t * VD + h * dv;
        for (int i = 0; i < dv; i++) {
            float gate = m->c[C_OUT_GATE_SIGMOID] ? sigmoidf(z[i]) : siluf(z[i]);
            dst[i] = o[i] * inv * L->gnorm[i] * gate;
        }
    }
}
static void deltanet(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv;
    MMJob j[4];
    if (skip_on(m, &L->c_in, T, 0.5f * m->skip)) {   /* fused columns: qkv | z | b | a */
        int O = CD + VD + 2 * nv;
        skip_mm(m, &L->c_in, 0.5f * m->skip, m->X, D, T, m->sk_y, O);
        for (int t = 0; t < T; t++) {
            const float *r = m->sk_y + (size_t)t * O;
            memcpy(m->QKV + (size_t)t * CD, r, sizeof(float) * CD);
            memcpy(m->Z + (size_t)t * VD, r + CD, sizeof(float) * VD);
            memcpy(m->BA + (size_t)t * 2 * nv, r + CD + VD, sizeof(float) * 2 * nv);
        }
    } else {
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[0] = job(&L->qkv, T, m->X, D, m->qa, m->qad, m->QKV, CD);
        j[1] = job(&L->z, T, m->X, D, m->qa, m->qad, m->Z, VD);
        j[2] = job(&L->b, T, m->X, D, m->qa, m->qad, m->BA, 2 * nv);
        j[3] = job(&L->a, T, m->X, D, m->qa, m->qad, m->BA + nv, 2 * nv);
        mm_run(j, 4);
    }
    LinCtx c = {m, L, T};
    pool_run(lin_conv_task, &c, (CD + 255) / 256);
    pool_run(lin_head_task, &c, nv);
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->CORE, VD, T, m->Y, D); return; }
    quant_rows(m->CORE, T, VD, VD, m->qa, m->qad);
    j[0] = job(&L->out, T, m->CORE, VD, m->qa, m->qad, m->Y, D);
    mm_run(j, 1);
}

/* ------------------------------------------------------------------ gated attention (+ QSA indexer)
   Classic attention over the key/value cache. In Qwen4, for long chats the indexer picks
   the most relevant 2,048 earlier tokens (in blocks of 4) so the cost stays bounded. */
typedef struct { Model *m; Layer *L; int T; } AttCtx;
static int cmp_desc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y);
}
static void att_select_task(void *v, int t, int th) {
    AttCtx *c = (AttCtx *)v; Model *m = c->m; Layer *L = c->L;
    if (!L->has_idx) { m->nsel[t] = -1; return; }
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO], budget = m->c[C_IDX_BUDGET];
    int p = m->slot0 + t, qc = p + 1, cg = qc / ratio, gb = budget / ratio;
    int *sel = m->sel + (size_t)t * (budget + ratio);
    if (cg <= gb) { m->nsel[t] = -1; return; }  /* everything fits: plain causal attention */
    float *sc = m->tscore + (size_t)th * m->ctx * 2, *tmp = sc + m->ctx;
    const float *iq = m->IQ + (size_t)t * ih * id;
    float norm = 1.0f / sqrtf((float)id);
    for (int g = 0; g < cg; g++) {
        const float *kg = L->idx_comp + (size_t)g * id;
        float s = 0;
        for (int h = 0; h < ih; h++) { float d = dot_f32(iq + h * id, kg, id); s += d > 0 ? d : 0; }
        sc[g] = s * norm; tmp[g] = sc[g];
    }
    qsort(tmp, cg, sizeof(float), cmp_desc);
    float thr = tmp[gb - 1];
    int above = 0; for (int g = 0; g < gb; g++) if (tmp[g] > thr) above++;
    int need_eq = gb - above, n = 0;
    for (int g = 0; g < cg; g++) {
        int take = sc[g] > thr || (sc[g] == thr && need_eq-- > 0);
        if (take) for (int r = 0; r < ratio; r++) sel[n++] = g * ratio + r;
    }
    for (int q = cg * ratio; q <= p; q++) sel[n++] = q;   /* the unfinished block */
    m->nsel[t] = n;
}
static void att_head_task(void *v, int task, int th) {
    AttCtx *c = (AttCtx *)v; Model *m = c->m; Layer *L = c->L;
    int nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int t = task / nh, h = task % nh, kvh = h / (nh / nkv), p = m->slot0 + t;
    int budget = m->c[C_IDX_BUDGET], ratio = m->c[C_IDX_RATIO];
    const float *q = m->QH + (size_t)t * nh * hd + h * hd;
    float *sc = m->tscore + (size_t)th * m->ctx * 2;
    int n = m->nsel[t] < 0 ? p + 1 : m->nsel[t];
    const int *sel = m->nsel[t] < 0 ? NULL : m->sel + (size_t)t * (budget + ratio);
    float scale = L->scale > 0 ? L->scale : m->attn_mul / sqrtf((float)hd), mx = -1e30f;
    int i0 = L->window && !sel && n > L->window ? n - L->window : 0;   /* sliding window: the last `window` positions */
    for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        sc[i] = kv_dot(m->kvt, q, L->kc + ((size_t)j * nkv + kvh) * L->kv_row, hd) * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    float sum = 0;
    for (int i = i0; i < n; i++) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
    float *o = m->AO + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        kv_axpy(m->kvt, o, sc[i] / sum, L->vc + ((size_t)j * nkv + kvh) * L->kv_row, hd);
    }
    if (m->qgate) {
        const float *gate = m->QP + (size_t)t * nh * hd * 2 + h * hd * 2 + hd;
        for (int i = 0; i < hd; i++) o[i] *= sigmoidf(gate[i]);
    }
}
static int idx_slots(const Model *m) { return m->c[C_IDX_RATIO] + RING_EXTRA; }
static void attention(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    int IW = (ih + 1) * id, NSI = L->has_idx ? idx_slots(m) : 1;
    int qm = 1 + m->qgate;   /* q_proj rows per head: hd (Llama) or 2*hd (with the output gate) */
    int own = L->kv_src < 0;   /* Gemma 4: a layer that shares the cache of an earlier one has only q and o */
    MMJob j[4]; int nj = 0;
    if (own && !L->has_idx && skip_on(m, &L->c_in, T, 0.5f * m->skip)) {   /* fused columns: q (with gate) | k | v */
        int QW = nh * hd * qm, KW = nkv * hd, O = QW + 2 * KW;
        skip_mm(m, &L->c_in, 0.5f * m->skip, m->X, D, T, m->sk_y, O);
        for (int t = 0; t < T; t++) {
            const float *r = m->sk_y + (size_t)t * O;
            memcpy(m->QP + (size_t)t * QW, r, sizeof(float) * QW);
            memcpy(m->KP + (size_t)t * KW, r + QW, sizeof(float) * KW);
            memcpy(m->VP + (size_t)t * KW, r + QW + KW, sizeof(float) * KW);
        }
    } else {
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[nj++] = job(&L->q, T, m->X, D, m->qa, m->qad, m->QP, nh * hd * qm);
        if (own) {
            j[nj++] = job(&L->k, T, m->X, D, m->qa, m->qad, m->KP, nkv * hd);
            if (L->v.data) j[nj++] = job(&L->v, T, m->X, D, m->qa, m->qad, m->VP, nkv * hd);
        }
        if (L->has_idx) j[nj++] = job(&L->idx_qk, T, m->X, D, m->qa, m->qad, m->IDX, IW);
        mm_run(j, nj);
    }
    if (L->q_b) bias_rows(m->QP, nh * hd * qm, L->q_b, nh * hd * qm, T);
    if (own && L->k_b) bias_rows(m->KP, nkv * hd, L->k_b, nkv * hd, T);
    if (own && L->v_b) bias_rows(m->VP, nkv * hd, L->v_b, nkv * hd, T);
    float *tmp = m->tmp;
    for (int t = 0; t < T; t++) {
        int p = m->slot0 + t;
        const int *p3 = L->rp + 3 * p;
        for (int g = 0; own && g < nkv; g++) {
            const float *kr = m->KP + (size_t)t * nkv * hd + g * hd;
            if (L->k_norm) rmsnorm(tmp, kr, L->k_norm, hd, m->eps, 1); else memcpy(tmp, kr, sizeof(float) * hd);
            rope_l(m, L, tmp, p3);
            kv_store(m->kvt, L->kc + ((size_t)p * nkv + g) * L->kv_row, tmp, hd);
            const float *vr = L->v.data ? m->VP + (size_t)t * nkv * hd + g * hd : kr;   /* Gemma 4 without v_proj: the value is the (un-normalised) key */
            if (L->vnorm) { rms_plain(tmp, vr, hd, m->eps); vr = tmp; }
            kv_store(m->kvt, L->vc + ((size_t)p * nkv + g) * L->kv_row, vr, hd);
        }
        for (int h = 0; h < nh; h++) {
            float *qh = m->QH + (size_t)t * nh * hd + h * hd;
            const float *qr = m->QP + (size_t)t * nh * hd * qm + h * hd * qm;
            if (L->q_norm) rmsnorm(qh, qr, L->q_norm, hd, m->eps, 1); else memcpy(qh, qr, sizeof(float) * hd);
            rope_l(m, L, qh, p3);
        }
        if (!L->has_idx) continue;
        /* indexer: queries, and compressed keys (mean of 4 raw keys -> norm -> RoPE at block start) */
        const float *irow = m->IDX + (size_t)t * IW;
        for (int h = 0; h < ih; h++) {
            float *iq = m->IQ + (size_t)t * ih * id + h * id;
            rmsnorm(iq, irow + h * id, L->idx_qn, id, m->eps, 1);
            rope3(m, iq, p3);
        }
        memcpy(L->idx_raw + (size_t)(p % NSI) * id, irow + ih * id, sizeof(float) * id);
        if ((p + 1) % ratio == 0) {
            int g = p / ratio;
            for (int i = 0; i < id; i++) {
                float s = 0;
                for (int r = 0; r < ratio; r++) s += L->idx_raw[(size_t)((g * ratio + r) % NSI) * id + i];
                tmp[i] = s / (float)ratio;
            }
            float *kg = L->idx_comp + (size_t)g * id;
            rmsnorm(kg, tmp, L->idx_kn, id, m->eps, 1);
            rope3(m, kg, L->rp + 3 * (g * ratio));
        }
    }
    AttCtx c = {m, L, T};
    pool_run(att_select_task, &c, T);
    pool_run(att_head_task, &c, T * nh);
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->AO, nh * hd, T, m->Y, D); bias_rows(m->Y, D, L->o_b, D, T); return; }
    quant_rows(m->AO, T, nh * hd, nh * hd, m->qa, m->qad);
    j[0] = job(&L->o, T, m->AO, nh * hd, m->qa, m->qad, m->Y, D);
    mm_run(j, 1);
    bias_rows(m->Y, D, L->o_b, D, T);
}

/* ------------------------------------------------------------------ MLP
   Mixture of experts: a router scores 256 experts per token and keeps the best 8; only
   those 8 small networks (plus one always-on shared expert) run. All selected experts
   of the layer are computed in one parallel step: first every expert's gate/up rows,
   then every expert's down rows, then a weighted sum.
   Dense (smaller models): one SwiGLU MLP. */
static void dense_mlp(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], I = L->inter ? L->inter : m->c[C_INTER];
    MMJob j[2];
    if (skip_on(m, &L->c_gu, T, 0.5f * m->skip)) skip_mm(m, &L->c_gu, 0.5f * m->skip, m->X, D, T, m->GU, 2 * I);
    else {
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[0] = job(&L->mlp_gate, T, m->X, D, m->qa, m->qad, m->GU, 2 * I);
        j[1] = job(&L->mlp_up, T, m->X, D, m->qa, m->qad, m->GU + I, 2 * I);
        mm_run(j, 2);
    }
    bias_rows(m->GU, 2 * I, L->gate_b, I, T);
    bias_rows(m->GU + I, 2 * I, L->up_b, I, T);
    for (int t = 0; t < T; t++) {
        const float *g = m->GU + (size_t)t * 2 * I;
        float *h = m->Hs + (size_t)t * I;
        if (m->gelu) for (int i = 0; i < I; i++) h[i] = gelu_tanhf(g[i]) * g[I + i];
        else for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
    }
    if (skip_on(m, &L->c_down, T, m->skip)) { skip_mm(m, &L->c_down, m->skip, m->Hs, I, T, m->Y, D); bias_rows(m->Y, D, L->down_b, D, T); return; }
    quant_rows(m->Hs, T, I, I, m->qb, m->qbd);
    j[0] = job(&L->mlp_down, T, m->Hs, I, m->qb, m->qbd, m->Y, D);
    mm_run(j, 1);
    bias_rows(m->Y, D, L->down_b, D, T);
}
/* ---- imatrix: squared expert inputs, per layer and expert */
static struct { int on, NL, E, D, MI; float *gu, *dn; int64_t *cnt; } g_im;
void model_imatrix_begin(Model *m) {
    g_im.NL = m->c[C_LAYERS]; g_im.E = m->c[C_EXPERTS]; g_im.D = m->c[C_HIDDEN]; g_im.MI = m->c[C_MOE_INTER];
    size_t ne = (size_t)g_im.NL * g_im.E;
    g_im.gu = (float *)calloc(ne * g_im.D, sizeof(float)); g_im.dn = (float *)calloc(ne * g_im.MI, sizeof(float));
    g_im.cnt = (int64_t *)calloc(ne, sizeof(int64_t));
    g_im.on = g_im.gu && g_im.dn && g_im.cnt;
}
int model_imatrix_write(const Model *m, const char *path) {
    (void)m;
    FILE *f = fopen(path, "wb");
    if (!f || !g_im.on) return -1;
    int hdr[4] = {g_im.NL, g_im.E, g_im.D, g_im.MI};
    fwrite("QIMAT01\0", 1, 8, f); fwrite(hdr, 4, 4, f);
    for (int l = 0; l < g_im.NL; l++)
        for (int e = 0; e < g_im.E; e++) {
            size_t i = (size_t)l * g_im.E + e;
            fwrite(&g_im.cnt[i], 8, 1, f); fwrite(g_im.gu + i * g_im.D, 4, g_im.D, f); fwrite(g_im.dn + i * g_im.MI, 4, g_im.MI, f);
        }
    return fclose(f);
}
static void imatrix_add(Model *m, const Layer *L, int NA, int IM) {
    int D = g_im.D, MI = g_im.MI, layer = (int)(L - m->layers);
    for (int e = 0; e < g_im.E; e++) {
        size_t i = (size_t)layer * g_im.E + e;
        for (int s = m->ex_start[e]; s < m->ex_start[e] + m->ex_count[e] && s < NA; s++) {
            const float *x = m->X + (size_t)m->slot_tok[s] * D, *h = m->Hs + (size_t)s * IM;
            float *a = g_im.gu + i * D, *b = g_im.dn + i * MI;
            for (int c = 0; c < D; c++) a[c] += x[c] * x[c];
            for (int c = 0; c < MI; c++) b[c] += h[c] * h[c];
            g_im.cnt[i]++;
        }
    }
}
static void moe(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int IM = MI > SI ? MI : SI, nb = D / QBLOCK;
    MMJob j[2];
    int nj0 = 0, sig = m->c[C_ROUTER] == 1;
    j[nj0++] = job(&L->router, T, m->X, D, NULL, NULL, m->RL, E);
    if (L->shared_gate.data) j[nj0++] = job(&L->shared_gate, T, m->X, D, NULL, NULL, m->SG, 1);
    mm_run(j, nj0);
    /* routing. Qwen: softmax over experts, keep top-K. MiniCPM5: sigmoid scores; the top-K are
       chosen by score + bias, but weighted by the score alone. Then renormalise and scale. */
    float scale = m->c[C_ROUTE_SCALE] > 0 ? (float)m->c[C_ROUTE_SCALE] / 10000.0f : 1.0f;
    float *pick = m->tmp;
    for (int t = 0; t < T; t++) {
        float *r = m->RL + (size_t)t * E, mx = -1e30f, sum = 0;
        if (sig) {
            for (int e = 0; e < E; e++) { r[e] = 1.0f / (1.0f + expf(-r[e])); pick[e] = r[e] + (L->router_bias ? L->router_bias[e] : 0); }
        } else {
            for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
            for (int e = 0; e < E; e++) { r[e] = expf(r[e] - mx); sum += r[e]; }
            for (int e = 0; e < E; e++) pick[e] = r[e] /= sum;
        }
        int *ti = m->topi + t * K; float *tw = m->topw + t * K;
        for (int k = 0; k < K; k++) {
            int best = -1;
            for (int e = 0; e < E; e++) {
                int used = 0;
                for (int q = 0; q < k; q++) if (ti[q] == e) { used = 1; break; }
                if (!used && (best < 0 || pick[e] > pick[best])) best = e;
            }
            ti[k] = best; tw[k] = r[best];
        }
        if (m->c[C_NORM_TOPK]) { float s = sig ? 1e-20f : 0; for (int k = 0; k < K; k++) s += tw[k]; for (int k = 0; k < K; k++) tw[k] /= s; }
        for (int k = 0; k < K; k++) tw[k] *= scale;
    }
    /* slots: expert assignments grouped by expert, then one shared-expert slot per token */
    memset(m->ex_count, 0, sizeof(int) * E);
    for (int i = 0; i < T * K; i++) m->ex_count[m->topi[i]]++;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int NA = T * K;
    quant_rows(m->X, T, D, D, m->qb, m->qbd);  /* quantize each token once, then copy into its slots */
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            int e = m->topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = m->topw[t * K + k];
        }
    for (int s = 0; s < NA + T; s++) {
        int t = s < NA ? m->slot_tok[s] : s - NA;
        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
        if (L->ex_gate_up.type == WT_F32 || L->sh_gate.type == WT_F32)
            memcpy(m->Xs + (size_t)s * D, m->X + (size_t)t * D, sizeof(float) * D);
    }
    /* phase 1: gate+up projections of every active expert */
    MMJob *jobs = (MMJob *)malloc(sizeof(MMJob) * (E + 4));
    int nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_gate_up, (int64_t)e * 2 * MI, 2 * MI);
        jobs[nj++] = job(&w, n, m->Xs + (size_t)s0 * D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb),
                         m->GU + (size_t)s0 * 2 * IM, 2 * IM);
    }
    jobs[nj++] = job(&L->sh_gate, T, m->Xs + (size_t)NA * D, D, m->qa + (size_t)NA * D, m->qad + NA * XD_ROW(nb),
                     m->GU + (size_t)NA * 2 * IM, 2 * IM);
    jobs[nj++] = job(&L->sh_up, T, m->Xs + (size_t)NA * D, D, m->qa + (size_t)NA * D, m->qad + NA * XD_ROW(nb),
                     m->GU + (size_t)NA * 2 * IM + SI, 2 * IM);
    mm_run(jobs, nj);
    /* SwiGLU */
    for (int s = 0; s < NA + T; s++) {
        int I = s < NA ? MI : SI;
        const float *g = m->GU + (size_t)s * 2 * IM;
        float *h = m->Hs + (size_t)s * IM;
        for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
    }
    if (g_im.on && m->HCn >= 1 && L->ex_gate_up.type != WT_F32) imatrix_add(m, L, NA, IM);
    int8_t *qe = m->qb, *qs = m->qb + (size_t)NA * MI;
    float *de = m->qbd, *ds = m->qbd + NA * XD_ROW(MI / QBLOCK);
    quant_rows(m->Hs, NA, MI, IM, qe, de);
    quant_rows(m->Hs + (size_t)NA * IM, T, SI, IM, qs, ds);
    /* phase 2: down projections */
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_down, (int64_t)e * D, D);
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * IM, IM, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK),
                         m->DS + (size_t)s0 * D, D);
    }
    jobs[nj++] = job(&L->sh_down, T, m->Hs + (size_t)NA * IM, IM, qs, ds, m->DS + (size_t)NA * D, D);
    mm_run(jobs, nj);
    free(jobs);
    /* combine */
    memset(m->Y, 0, sizeof(float) * T * D);
    for (int s = 0; s < NA; s++) axpy_f32(m->Y + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
    for (int t = 0; t < T; t++)   /* shared expert: gated (Qwen) or always fully on (MiniCPM5) */
        axpy_f32(m->Y + (size_t)t * D, L->shared_gate.data ? sigmoidf(m->SG[t]) : 1.0f, m->DS + (size_t)(NA + t) * D, D);
}

/* Hybrid GPU path: the GPU did everything up to the router; the routed experts that are not in GPU
   memory run here. X = the T rows the experts read, topi / topw = their T x top-k expert ids and
   weights, cpu[i] != 0 (NULL = all) selects the assignments computed here. out = T x D: the
   weighted sum of those experts' outputs (the shared expert is added by the GPU). Same steps as
   moe() above, without the shared expert. */
void model_moe_cpu(Model *m, const Layer *L, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], nb = D / QBLOCK;
    memset(out, 0, sizeof(float) * (size_t)T * D);
    memset(m->ex_count, 0, sizeof(int) * E);
    int NA = 0;
    for (int i = 0; i < T * K; i++) if (!cpu || cpu[i]) { m->ex_count[topi[i]]++; NA++; }
    if (!NA) return;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    quant_rows(X, T, D, D, m->qb, m->qbd);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            if (cpu && !cpu[t * K + k]) continue;
            int e = topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = topw[t * K + k];
        }
    for (int s = 0; s < NA; s++) {
        int t = m->slot_tok[s];
        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
        if (L->ex_gate_up.type == WT_F32) memcpy(m->Xs + (size_t)s * D, X + (size_t)t * D, sizeof(float) * D);
    }
    MMJob *jobs = (MMJob *)malloc(sizeof(MMJob) * (E + 1));
    int nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_gate_up, (int64_t)e * 2 * MI, 2 * MI);
        jobs[nj++] = job(&w, n, m->Xs + (size_t)s0 * D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb),
                         m->GU + (size_t)s0 * 2 * MI, 2 * MI);
    }
    mm_run(jobs, nj);
    for (int s = 0; s < NA; s++) {
        const float *g = m->GU + (size_t)s * 2 * MI;
        float *h = m->Hs + (size_t)s * MI;
        for (int i = 0; i < MI; i++) h[i] = siluf(g[i]) * g[MI + i];
    }
    int8_t *qe = m->qb; float *de = m->qbd;
    quant_rows(m->Hs, NA, MI, MI, qe, de);
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_down, (int64_t)e * D, D);
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * MI, MI, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK),
                         m->DS + (size_t)s0 * D, D);
    }
    mm_run(jobs, nj);
    free(jobs);
    for (int s = 0; s < NA; s++) axpy_f32(out + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
}

/* one decoder layer on the T rows in m->H (cache slots m->slot0 ...) */
/* Gemma 4: the output of a block is normalised (post norm) before it joins the residual stream */
static void post_norm_rows(Model *m, const float *w, int T) {
    int D = m->c[C_HIDDEN];
    for (int t = 0; t < T; t++) {
        float *y = m->Y + (size_t)t * D;
        rmsnorm(m->tmp, y, w, D, m->eps, 1);
        memcpy(y, m->tmp, sizeof(float) * D);
    }
}
/* Gemma 4 E-models: the per-layer inputs of the T new rows, (norm(proj(embedding) / sqrt(D)) + table row * sqrt(width)) / sqrt(2), for every layer */
static void gple_prepare(Model *m, const int *tokens, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim, PW = NL * pd;
    quant_rows(m->X, T, D, D, m->qa, m->qad);
    MMJob j = job(&m->gple_proj, T, m->X, D, m->qa, m->qad, m->PLP, PW);
    mm_run(&j, 1);
    float *tab = m->PG;   /* scratch: one table row */
    for (int t = 0; t < T; t++) {
        dequant_row(&m->gple_embed, tokens[t], tab);
        float *pe = m->PLI + (size_t)t * PW, *pp = m->PLP + (size_t)t * PW;
        for (int l = 0; l < NL; l++) {
            float *a = pp + (size_t)l * pd;
            for (int i = 0; i < pd; i++) a[i] *= 1.0f / sqrtf((float)D);
            rmsnorm(a, a, m->gple_norm, pd, m->eps, 1);
            for (int i = 0; i < pd; i++) pe[(size_t)l * pd + i] = (a[i] + tab[(size_t)l * pd + i] * sqrtf((float)pd)) * 0.70710678118654752f;
        }
    }
}
static void ple_block(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim;
    quant_rows(m->H, T, D, D, m->qa, m->qad);
    MMJob j = job(&L->ple_gate, T, m->H, D, m->qa, m->qad, m->PG, pd);
    mm_run(&j, 1);
    for (int t = 0; t < T; t++) {
        float *g = m->PG + (size_t)t * pd;
        const float *pli = m->PLI + ((size_t)t * NL + L->idx) * pd;
        for (int i = 0; i < pd; i++) g[i] = gelu_tanhf(g[i]) * pli[i];
    }
    quant_rows(m->PG, T, pd, pd, m->qb, m->qbd);
    j = job(&L->ple_proj, T, m->PG, pd, m->qb, m->qbd, m->Y, D);
    mm_run(&j, 1);
    post_norm_rows(m, L->ple_norm, T);
    mix_out(m, T);
}
static void layer_forward(Model *m, Layer *L, int T) {
    mix_in(m, &L->attn_hc, L->in_norm, T);
    if (m->df.on && m->cap_slot >= 0) { df_capture(m, m->cap_slot, T, m->X); m->cap_slot = -1; }
    if (L->full) attention(m, L, T); else deltanet(m, L, T);
    if (L->pa_norm) post_norm_rows(m, L->pa_norm, T);
    mix_out(m, T);
    mix_in(m, &L->mlp_hc, L->post_norm, T);
    if (L->moe) moe(m, L, T); else dense_mlp(m, L, T);
    if (L->pf_norm) post_norm_rows(m, L->pf_norm, T);
    mix_out(m, T);
    if (L->ple_gate.data) ple_block(m, L, T);
    if (L->scalar != 0.0f) {
        int D = m->c[C_HIDDEN];
        for (size_t i = 0; i < (size_t)T * D; i++) m->H[i] *= L->scalar;
    }
}

/* final mix/norm of n rows of m->H (starting at row r0) into m->X */
static void final_mix(Model *m, int r0, int n) {
    int D = m->c[C_HIDDEN], W = m->W;
    if (m->HCn > 1) {
        if (r0) memmove(m->H, m->H + (size_t)r0 * W, sizeof(float) * (size_t)n * W);
        hyper_in(m, &m->final_hc, n, m->X, NULL);
    } else {
        for (int t = 0; t < n; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)(r0 + t) * D, m->final_norm, D, m->eps, 1);
    }
}
static void lm_head(Model *m, const float *x, int n, float *logits) {
    int D = m->c[C_HIDDEN];
    if (m->lm_head.type != WT_F32) quant_rows(x, n, D, D, m->qa, m->qad);
    MMJob j = job(&m->lm_head, n, x, D, m->qa, m->qad, logits, m->c[C_VOCAB]);
    mm_run(&j, 1);
}

/* ------------------------------------------------------------------ two-step word scoring
   Scoring every word of a 248,000-word vocabulary reads the whole output table (hundreds of
   MB) for each token. Instead a 2-bit copy of the table (built at load) scores all words
   roughly, the C best are kept, and only those are scored with the real table. Every other
   word gets -infinity. Measured on Qwen3.5-4B: the true top-20 words were always among the
   256 candidates, so sampling with top-k <= 64 (or greedy) gives the same answers. */
typedef struct { const QMat *src; QMat *dst; float *tmp; } H2Ctx;
#define H2_ROWS 2048                /* rows per task, for building the table and for scoring */
#define HEAD_NT (SPEC_MAX + 1)      /* token rows scored together */
#define DX_MAX H2_ROWS              /* rarer words remembered for the draft layer */
static void head2_task(void *v, int task, int th) {
    H2Ctx *c = (H2Ctx *)v;
    int D = c->src->cols;
    float *t = c->tmp + (size_t)th * D;
    int64_t r1 = (int64_t)(task + 1) * H2_ROWS;
    if (r1 > c->src->rows) r1 = c->src->rows;
    for (int64_t r = (int64_t)task * H2_ROWS; r < r1; r++) {
        dequant_row(c->src, r, t);
        quantize_row_q2(t, D, (uint8_t *)c->dst->data + (size_t)r * c->dst->row_bytes);
    }
}
static void build_head2(Model *m, int force) {
    int V = m->c[C_VOCAB], D = m->c[C_HIDDEN];
    if ((V < 32768 && !force) || (m->lm_head.type != WT_Q8 && m->lm_head.type != WT_Q4) || m->lm_head.rows < V) return;
    QMat *h = &m->head2;
    h->type = WT_Q2; h->rows = V; h->cols = D; h->row_bytes = qmat_row_bytes(WT_Q2, D);
    int ntask = (V + H2_ROWS - 1) / H2_ROWS;
    /* Measured on Qwen3.5-0.8B and -4B: with 1024 candidates the true top-40 words were
       always among them (top-64: 99.8%); with 256 the 0.8B missed one of its top 20 words at
       0.4% of positions. Drafts only need the best word. */
    m->head_c = V >= 4096 ? 1024 : V / 8;
    m->draft_c = V >= 4096 ? 32 : V / 16;
    uint8_t *buf = (uint8_t *)aligned_alloc64(h->row_bytes * (size_t)V);
    float *tmp = (float *)malloc(sizeof(float) * (size_t)D * pool_size());
    int nt1 = ntask + 1;   /* + the task scoring the draft layer's rarer words */
    m->cand = (int *)malloc(sizeof(int) * (size_t)nt1 * HEAD_NT * m->head_c);
    m->candv = (float *)malloc(sizeof(float) * (size_t)nt1 * HEAD_NT * m->head_c);
    m->ncand = (int *)malloc(sizeof(int) * (size_t)nt1 * HEAD_NT);
    m->mcand = (int *)malloc(sizeof(int) * (size_t)nt1 * m->head_c);
    m->mcandv = (float *)malloc(sizeof(float) * (size_t)nt1 * m->head_c);
    m->hsel = (int *)malloc(sizeof(int) * (size_t)HEAD_NT * m->head_c);
    m->cthr = (float *)malloc(sizeof(float) * (size_t)nt1 * HEAD_NT);
    m->dseen = (uint8_t *)calloc((size_t)V / 8 + 1, 1);
    m->dx = (int *)malloc(sizeof(int) * DX_MAX);
    if (!m->dseen || !m->dx) { free(m->dseen); free(m->dx); m->dseen = NULL; m->dx = NULL; m->draft_v = V; }
    if (!buf || !tmp || !m->cand || !m->candv || !m->ncand || !m->mcand || !m->mcandv || !m->hsel || !m->cthr) { free(tmp); h->data = NULL; return; }
    h->data = buf;
    H2Ctx c = {&m->lm_head, h, tmp};
    pool_run(head2_task, &c, ntask);
    free(tmp);
}
/* Moves the C largest of val[0..n) (and their idx) to the front, in any order (quickselect). */
static void select_top(float *val, int *idx, int n, int C) {
    int lo = 0, hi = n - 1;
    if (C <= 0 || C >= n) return;
    while (lo < hi) {
        float a = val[lo], b = val[(lo + hi) >> 1], c = val[hi];
        float pivot = a > b ? (b > c ? b : a > c ? c : a) : (a > c ? a : b > c ? c : b);   /* median of 3 */
        int i = lo, j = hi;
        while (i <= j) {
            while (val[i] > pivot) i++;
            while (val[j] < pivot) j--;
            if (i <= j) {
                float tv = val[i]; val[i] = val[j]; val[j] = tv;
                int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                i++; j--;
            }
        }
        if (C - 1 <= j) hi = j;
        else if (C - 1 >= i) lo = i;
        else break;
    }
}
/* rough pass: each task scores H2_ROWS words for all n rows, keeps its C best per row and
   sets the rest to -infinity */
typedef struct { Model *m; int n, C; float *logits; int vlim, nmain; const int *list; int nlist; } HSCtx;
static void head_task(void *v, int task, int th) {
    (void)th;
    HSCtx *c = (HSCtx *)v;
    Model *m = c->m;
    const QMat *W = &m->head2;
    int V = m->c[C_VOCAB], D = m->c[C_HIDDEN], nb = D / QBLOCK, C = c->C;
    /* tasks below nmain: H2_ROWS consecutive words (up to vlim); the last one: the word list */
    const int *list = task < c->nmain ? NULL : c->list;
    int64_t r0 = list ? 0 : (int64_t)task * H2_ROWS;
    int nr = list ? c->nlist : (int)((r0 + H2_ROWS < c->vlim ? r0 + H2_ROWS : c->vlim) - r0);
    size_t rb = W->row_bytes;
    float res[HEAD_NT];
    for (int i = 0; i < nr; i++) {
        int64_t r = list ? list[i] : r0 + i;
        if (!list && i + 2 < nr) prefetch_lines(W->data + (size_t)(r + 2) * rb, rb);   /* 2 short rows ahead */
        q2_dot(W->data + (size_t)r * rb, nb, c->n, m->qa, m->qad, D, res);
        for (int t = 0; t < c->n; t++) c->logits[(size_t)t * V + r] = res[t];
    }
    int k = nr < C ? nr : C;
    for (int t = 0; t < c->n; t++) {
        float *lg = c->logits + (size_t)t * V;
        size_t o = ((size_t)task * HEAD_NT + t) * C;
        float tv[H2_ROWS]; int ti[H2_ROWS];
        for (int i = 0; i < nr; i++) { int r = list ? list[i] : (int)r0 + i; tv[i] = lg[r]; ti[i] = r; lg[r] = -INFINITY; }
        select_top(tv, ti, nr, k);
        float lo = INFINITY;
        for (int i = 0; i < k; i++) lo = tv[i] < lo ? tv[i] : lo;
        memcpy(m->cand + o, ti, sizeof(int) * k);
        memcpy(m->candv + o, tv, sizeof(float) * k);
        m->ncand[task * HEAD_NT + t] = k;
        /* this chunk alone has C scores >= lo, so the overall C best are all >= lo */
        m->cthr[task * HEAD_NT + t] = nr > C ? lo : -INFINITY;
    }
}
/* exact scores of the chosen candidates: EXACT_ROWS of them per task */
#define EXACT_ROWS 64
typedef struct { Model *m; const float *x; float *logits; int C; int k[HEAD_NT]; } EXCtx;
static void exact_task(void *v, int task, int th) {
    (void)th;
    EXCtx *c = (EXCtx *)v;
    Model *m = c->m;
    int D = m->c[C_HIDDEN], V = m->c[C_VOCAB], nb = D / QBLOCK, per = (c->C + EXACT_ROWS - 1) / EXACT_ROWS;
    int t = task / per, i1 = (task % per + 1) * EXACT_ROWS;
    if (i1 > c->k[t]) i1 = c->k[t];
    const int *sel = m->hsel + (size_t)t * c->C;
    for (int i = (task % per) * EXACT_ROWS; i < i1; i++) {
        float r;
        dot_rows(&m->lm_head, sel[i], 1, c->x + (size_t)t * D, D, m->qa + (size_t)t * D, m->qad + t * XD_ROW(nb), D, &r);
        c->logits[(size_t)t * V + sel[i]] = r;
    }
}
/* logits of n rows: all words (C == 0 or no 2-bit table) or the C best candidates (the
   others get -infinity). With vlim < the vocabulary only the words < vlim and those in
   list are looked at (the rest of logits is left as it was). Returns how many candidates
   the first row has (they are in m->hsel when n == 1), or 0 when all words were scored. */
static int head_scores_part(Model *m, const float *x, int n, float *logits, int C, int vlim, const int *list, int nlist) {
    if (!m->head2.data || C <= 0) { lm_head(m, x, n, logits); return 0; }
    int k0 = 0;
    int D = m->c[C_HIDDEN], V = m->c[C_VOCAB], nmain = (vlim + H2_ROWS - 1) / H2_ROWS;
    int ntask = nmain + (vlim < V && nlist > 0);
    for (int g = 0; g < n; g += HEAD_NT) {
        int ng = n - g < HEAD_NT ? n - g : HEAD_NT;
        const float *xg = x + (size_t)g * D;
        float *lg0 = logits + (size_t)g * V;
        quant_rows(xg, ng, D, D, m->qa, m->qad);
        HSCtx c = {m, ng, C, lg0, vlim, nmain, list, nlist};
        pool_run(head_task, &c, ntask);
        /* the C best of all tasks' candidates, then those scored exactly (on all threads) */
        EXCtx e = {m, xg, lg0, C, {0}};
        for (int t = 0; t < ng; t++) {
            float thr = -INFINITY;
            for (int k = 0; k < ntask; k++) thr = m->cthr[k * HEAD_NT + t] > thr ? m->cthr[k * HEAD_NT + t] : thr;
            int tot = 0;
            for (int k = 0; k < ntask; k++) {
                size_t o = ((size_t)k * HEAD_NT + t) * C;
                int nk = m->ncand[k * HEAD_NT + t];
                for (int i = 0; i < nk; i++)
                    if (m->candv[o + i] >= thr) { m->mcand[tot] = m->cand[o + i]; m->mcandv[tot] = m->candv[o + i]; tot++; }
            }
            select_top(m->mcandv, m->mcand, tot, C);
            e.k[t] = tot < C ? tot : C;
            if (g + t == 0) k0 = e.k[0];
            memcpy(m->hsel + (size_t)t * C, m->mcand, sizeof(int) * e.k[t]);
        }
        int per = (C + EXACT_ROWS - 1) / EXACT_ROWS;
        pool_run(exact_task, &e, ng * per);
    }
    return k0;
}
static void head_scores(Model *m, const float *x, int n, float *logits, int C) {
    head_scores_part(m, x, n, logits, C, m->c[C_VOCAB], NULL, 0);
}
static int argmax(const float *x, int n);
/* the draft layer's guess for one row: its best word among the draft words */
static int draft_best(Model *m, const float *x, float *logits) {
    int V = m->c[C_VOCAB];
    /* all words when the chat keeps bringing new rare ones (e.g. a language written with them) */
    if (!m->head2.data || m->draft_c <= 0 || m->draft_v >= V || (m->dn_new * 16 > m->dn_tot && !m->d_strict)) {
        head_scores(m, x, 1, logits, m->draft_c);
        return argmax(logits, V);
    }
    int k = head_scores_part(m, x, 1, logits, m->draft_c, m->draft_v, m->dx, m->ndx);
    int best = m->hsel[0];
    for (int i = 1; i < k; i++) if (logits[m->hsel[i]] > logits[best]) best = m->hsel[i];
    return best;
}
/* remember the rarer words (ids >= draft_v) that come up, so the draft layer can guess them */
static void draft_note(Model *m, const int *tok, const uint8_t *is_embed, int n) {
    if (!m->dseen) return;
    for (int i = 0; i < n; i++) {
        int t = tok[i];
        if (is_embed && is_embed[i]) continue;
        m->dn_tot++;
        if (t < m->draft_v || (m->dseen[t >> 3] >> (t & 7) & 1)) continue;
        m->dn_new++;
        if (m->ndx >= DX_MAX) continue;
        m->dseen[t >> 3] |= (uint8_t)(1 << (t & 7));
        m->dx[m->ndx++] = t;
    }
}
static int argmax(const float *x, int n) {
    int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b;
}

/* ------------------------------------------------------------------ profile (--profile) */
static double prof_t[4]; static long prof_n[4];   /* layers, output head, draft layer, draft head */
static long prof_copy[3];                         /* copy-ahead: times used, words guessed, DFlash forwards it made unneeded */
static const char *prof_name[4] = {"layers", "word scores (output head)", "draft layer (MTP/DFlash)", "draft word scores"};
#define PROF_START double prof_t0 = now_sec()
#define PROF_END(i) do { prof_t[i] += now_sec() - prof_t0; prof_n[i]++; } while (0)
static Gpu *prof_gpu;
void model_profile_print(void) {
    double tot = 0;
    for (int i = 0; i < 4; i++) tot += prof_t[i];
    if (tot <= 0) return;
    fprintf(stderr, "time spent:");
    for (int i = 0; i < 4; i++) if (prof_t[i] > 0) fprintf(stderr, " %s %.0f%% (%.1f ms x %ld) |", prof_name[i], 100 * prof_t[i] / tot, 1e3 * prof_t[i] / prof_n[i], prof_n[i]);
    if (prof_gpu) {
        double wait, cpu, hit; long n, promo;
        gpu_stats(prof_gpu, &wait, &cpu, &n, &hit, &promo);
        if (n) fprintf(stderr, " gpu: %.1f ms waiting on the GPU + %.1f ms of CPU experts in %ld round trips |", wait, cpu, n);
        else if (wait > 0) fprintf(stderr, " gpu: %.1f ms waiting on the GPU |", wait);
        if (hit >= 0) fprintf(stderr, " expert cache: %.0f%% of expert uses in GPU memory (%ld promotions) |", hit, promo);
        long runs, rep, rec;
        gpu_replay_stats(prof_gpu, &runs, &rep, &rec);
        if (rep) fprintf(stderr, " replayed GPU steps: %ld of %ld (%ld recorded) |", rep - rec, runs, rec);
        long xl, xs, xg, xc, rf; int kc;
        gpu_moe_stats(prof_gpu, &xl, &xs, &xg, &xc, &rf, &kc);
        if (xl) fprintf(stderr, " grouped prefill: %ld layer chunks, %.0f%% of their expert uses on the GPU, %ld experts streamed in |", xl, 100.0 * xg / (xg + xc > 0 ? xg + xc : 1), xs);
        if (rf) fprintf(stderr, " prompt refill: %ld experts |", rf);
        if (kc) fprintf(stderr, " kv cache: %d positions |", kc);
    }
    if (prof_copy[0]) {
        fprintf(stderr, " copy-ahead: %ld words guessed in %ld steps", prof_copy[1], prof_copy[0]);
        if (prof_copy[2]) fprintf(stderr, " (%ld without a draft forward)", prof_copy[2]);
        fprintf(stderr, " |");
    }
    fprintf(stderr, "\n");
    memset(prof_t, 0, sizeof prof_t); memset(prof_n, 0, sizeof prof_n); memset(prof_copy, 0, sizeof prof_copy);
}

/* ------------------------------------------------------------------ multi-token prediction
   One extra decoder layer that sees the main model's hidden state for position p and the
   embedding of token p+1, and guesses token p+2. Its guesses are checked by the main model
   in one batched step; whatever is wrong is undone, so the output is exactly the same as
   without it - only faster when the guesses are right. */
static void mtp_rows(Model *m, const float *hid, const int *next, int slot0, int R, int want_logits) {
    Mtp *P = &m->mtp;
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    for (int r = 0; r < R; r++) {
        int s = slot0 + r, q = s + 1;   /* the input token sits at main position s+1 */
        int *p3 = P->rp + 3 * s;
        if (q < m->pos) memcpy(p3, m->rp + 3 * q, sizeof(int) * 3);
        else { int tp = m->nrp[m->pos - 1] + (q - m->pos); p3[0] = p3[1] = p3[2] = tp; }
    }
    /* input: projected token embedding + projected (normalised) main hidden state */
    float *e = m->X;
    for (int r = 0; r < R; r++) {
        dequant_row(&m->embed, next[r], m->tmp);
        rmsnorm(e + (size_t)r * D, m->tmp, P->enorm, D, m->eps, 1);
    }
    if (!P->hc) {
        for (int r = 0; r < R; r++) {
            memcpy(m->cat2 + (size_t)r * 2 * D, e + (size_t)r * D, sizeof(float) * D);
            rmsnorm(m->cat2 + (size_t)r * 2 * D + D, hid + (size_t)r * D, P->hnorm, D, m->eps, 1);
        }
        if (P->fc.type != WT_F32) quant_rows(m->cat2, R, 2 * D, 2 * D, m->qa, m->qad);
        MMJob j = job(&P->fc, R, m->cat2, 2 * D, m->qa, m->qad, m->H, D);
        mm_run(&j, 1);
    } else {
        if (P->e_proj.type != WT_F32) quant_rows(e, R, D, D, m->qa, m->qad);
        MMJob j = job(&P->e_proj, R, e, D, m->qa, m->qad, m->Y, D);
        mm_run(&j, 1);
        for (int r = 0; r < R; r++)
            for (int s = 0; s < HC; s++)
                rmsnorm(m->cat2 + (size_t)r * W + s * D, hid + (size_t)r * W + s * D, P->hnorm + s * D, D, m->eps, 1);
        if (P->h_proj.type != WT_F32) quant_rows(m->cat2, R * HC, D, D, m->qa, m->qad);
        j = job(&P->h_proj, R * HC, m->cat2, D, m->qa, m->qad, m->H, D);
        mm_run(&j, 1);
        for (int r = 0; r < R; r++)
            for (int s = 0; s < HC; s++) axpy_f32(m->H + (size_t)r * W + s * D, 1.0f, m->Y + (size_t)r * D, D);
    }
    int save = m->slot0;
    m->slot0 = slot0;
    { PROF_START; layer_forward(m, &P->L, R); PROF_END(2); }
    m->slot0 = save;
    if (m->mtp_dump) {   /* test hook: logits of every row */
        if (!P->hc) for (int r = 0; r < R; r++) rmsnorm(m->X + (size_t)r * D, m->H + (size_t)r * D, P->norm, D, m->eps, 1);
        else hyper_in(m, &P->mixer, R, m->X, NULL);
        lm_head(m, m->X, R, m->mtp_dump + (size_t)slot0 * m->c[C_VOCAB]);
    }
    /* output: norm (Qwen3.5) or hyper-connection mixer (Qwen4) of the last row */
    float *out = m->X;
    if (!P->hc) rmsnorm(out, m->H + (size_t)(R - 1) * D, P->norm, D, m->eps, 1);
    else {
        if (R > 1) memmove(m->H, m->H + (size_t)(R - 1) * W, sizeof(float) * W);
        hyper_in(m, &P->mixer, 1, out, NULL);
    }
    memcpy(P->chain, out, sizeof(float) * D);
    if (want_logits) { PROF_START; P->best = draft_best(m, out, P->logits); PROF_END(3); }
}
/* draft k tokens starting from MTP slot `slot` whose row was just computed into logits */
static int mtp_chain(Model *m, int slot, int k, int *drafts) {
    Mtp *P = &m->mtp;
    int n = 0;
    drafts[n++] = P->best;
    /* further drafts reuse the MTP layer on its own output (Qwen3.5 only: Qwen4's layer needs all 4 streams) */
    while (n < k && !P->hc && slot + n < m->ctx - 1) {
        memcpy(P->spec_hid, P->chain, sizeof(float) * m->c[C_HIDDEN]);
        mtp_rows(m, P->spec_hid, &drafts[n - 1], slot + n, 1, 1);
        drafts[n] = P->best;
        n++;
    }
    return n;
}
/* Copy-ahead guesses: when the answer repeats earlier text (code being edited, a name, a
   quote), the words that followed the last earlier occurrence of the latest 3 words are good
   guesses, and cost nothing to make. They are used only when their first word is also the
   draft layer's guess, which filters out most chance matches. */
static int copy_ahead(const Model *m, int next_tok, int kmax, int *out) {
    const int *h = m->hist;
    int n = m->pos;
    if (n < 3) return 0;
    int a = h[n - 2], b = h[n - 1];
    for (int i = n - 1; i >= 2; i--) {   /* h[i-2..i] == a b next_tok, the latest first */
        if (h[i] != next_tok || h[i - 1] != b || h[i - 2] != a) continue;
        int k = 0;
        while (k < kmax && i + 1 + k < n) { out[k] = h[i + 1 + k]; k++; }
        if (k > 0) return k;
    }
    return 0;
}
/* For DFlash: the earlier occurrence that matches the most of the latest words (at least 3, up to 64; the latest one
   on a tie). *len gets the match length; returns how many of the words that followed it were copied to out. The copy
   may run into the words it copies, as in LZ77, so a repeating pattern continues past the end of the text. */
static int copy_match(const Model *m, int next_tok, int kmax, int *out, int *len) {
    const int *h = m->hist;
    int n = m->pos, best = -1, bl = 0;
    *len = 0;
    if (n < 3) return 0;
    for (int i = n - 1; i >= 2; i--) {   /* h[i-2..i] == h[n-2] h[n-1] next_tok */
        if (h[i] != next_tok || h[i - 1] != h[n - 1] || h[i - 2] != h[n - 2]) continue;
        int L = 3;
        while (L < 64 && i - L >= 0 && h[i - L] == h[n - L]) L++;
        if (L > bl) { bl = L; best = i; if (L == 64) break; }
    }
    if (best < 0) return 0;
    for (int k = 0; k < kmax; k++) {
        int j = best + 1 + k;
        out[k] = j < n ? h[j] : j == n ? next_tok : out[j - n - 1];
    }
    *len = bl;
    return kmax;
}
static int copy_or_chain(Model *m, int slot, int next_tok, int k, int *drafts) {
    int c[SPEC_MAX];
    int nc = m->copy_on ? copy_ahead(m, next_tok, m->spec_cap, c) : 0;
    if (nc > k && c[0] == m->mtp.best) {
        memcpy(drafts, c, sizeof(int) * nc);
        prof_copy[0]++; prof_copy[1] += nc;
        return nc;
    }
    return mtp_chain(m, slot, k, drafts);
}
int model_mtp_available(const Model *m) { return m->mtp.on; }
void model_print_columns(const Model *m) {
    static const char *nm[4] = {"attn_in", "attn_out", "gate_up", "down"};
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const QMat *cm[4] = {&m->layers[l].c_in, &m->layers[l].c_out, &m->layers[l].c_gu, &m->layers[l].c_down};
        for (int i = 0; i < 4; i++) if (cm[i]->data) printf("layers.%d.cols.%s\n", l, nm[i]);
    }
}
int model_has_columns(const Model *m) {
    for (int l = 0; l < m->c[C_LAYERS]; l++) if (m->layers[l].c_gu.data || m->layers[l].c_down.data) return 1;
    return 0;
}
void model_set_mtp_dump(Model *m, float *buf) { m->mtp_dump = buf; }
int model_mtp_draft(Model *m, int next_tok, int k, int *drafts) {
    Mtp *P = &m->mtp;
    if (!P->on || !P->have_pend || k < 1) return 0;
    if (k > SPEC_MAX) k = SPEC_MAX;
    int slot = m->pos - 1;
    mtp_rows(m, P->pend, &next_tok, slot, 1, 1);
    P->have_pend = 0;
    P->pos = slot + 1;
    return copy_or_chain(m, slot, next_tok, k, drafts);
}
static void rollback(Model *m, int keep) {
    /* keep the first `keep` rows of the last verification */
    int nv = m->c[C_LIN_NV];
    size_t sz = (size_t)nv * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    int n_rows = m->pos - m->spec_base;
    if (keep < n_rows) {
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            Layer *L = &m->layers[l];
            if (L->full) continue;
            if (L->gpu) gpu_restore_state(m->gpu, l, keep - 1);
            else memcpy(L->S, L->S_snap + (size_t)(keep - 1) * sz, sizeof(float) * sz);
        }
        m->pos = m->spec_base + keep;
    }
    m->snap_n = 0;
}
int model_spec_accept(Model *m, int accepted, int next_tok, int k, int *drafts) {
    Mtp *P = &m->mtp;
    int keep = accepted + 1;
    rollback(m, keep);
    if (!P->on) return 0;
    if (k > SPEC_MAX) k = SPEC_MAX;
    int slot = m->spec_base;
    /* MTP rows for the kept positions: hidden of row j with the token that followed it */
    int next[SPEC_MAX + 2];
    for (int j = 0; j < accepted; j++) next[j] = m->hist[slot + j + 1];
    next[accepted] = next_tok;
    mtp_rows(m, P->spec_hid, next, slot, keep, 1);
    P->pos = slot + keep;
    P->have_pend = 0;
    if (k < 1) return 0;
    return copy_or_chain(m, slot + accepted, next_tok, k, drafts);
}

/* ------------------------------------------------------------------ DFlash draft
   A small separate draft model ("block diffusion") that guesses a whole block of tokens in
   one forward pass, conditioned on hidden states of the target model at a few layers. The
   target then checks the block in one batched step, exactly like the MTP path: whatever is
   wrong is undone, so the output is the same as without it. Two versions:
   v1 (Qwen3.5-4B-DFlash): plain Qwen3-style layers; the context feature is the target's
   residual stream after each named layer.
   v2 (Qwen4-35B-A3B-Dflash2): adds a grouped dynamic causal conv around attention and MLP,
   and a candidate selector (rank-256 codebooks, top-16) that walks the block token by token.
   For Qwen4 the captured feature is the mixed hyper-connection input of the layer AFTER the
   named one; the last named layer (the final one) means the final mix. Reference: z-lab/dflash
   (PyTorch), SGLang's dflash, and justrach/nanoattention (MIT). */
#define DF_MAX_LAYERS 16
#define DF_MAX_CAP 8

static const VkllmTensor *df_find(const DFlash *df, const char *name) {
    for (int i = 0; i < df->ndir; i++) if (strncmp(df->dir[i].name, name, 96) == 0) return &df->dir[i];
    return NULL;
}
static QMat df_mat(DFlash *df, const char *name, int required) {
    QMat q; memset(&q, 0, sizeof q);
    const VkllmTensor *t = df_find(df, name);
    if (!t) {
        if (required) { fprintf(stderr, "error: tensor '%s' missing from draft file\n", name); exit(1); }
        return q;
    }
    q.data = df->mf.base + t->offset;
    q.type = (int)t->type;
    q.cols = (int)t->shape[t->ndim - 1];
    q.rows = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) q.rows *= (int64_t)t->shape[d];
    q.row_bytes = qmat_row_bytes(q.type, q.cols);
    if (q.type != WT_I64 && q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: draft tensor '%s' has unexpected size\n", name); exit(1);
    }
    return q;
}
static const float *df_f32(DFlash *df, const char *name) {
    QMat q = df_mat(df, name, 1);
    if (q.type != WT_F32) { fprintf(stderr, "error: draft tensor '%s' must be f32\n", name); exit(1); }
    return (const float *)q.data;
}

/* RoPE of the draft: rotate-half over the first rot dims, one text position (no multimodal). */
static void df_rope(const DFlash *df, float *x, int pos) {
    int half = df->rot / 2;
    for (int i = 0; i < half; i++) {
        float f = (float)pos * df->inv_freq[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

/* Append T context rows (target features captured at slots slot0..) to the draft KV cache. */
static void df_commit(Model *m, int slot0, int T) {
    DFlash *df = &m->df;
    int H = df->H, nkv = df->nkv, hd = df->hd, fw = df->feat_w;
    for (int c0 = 0; c0 < T; c0 += 16) {
        int Tc = T - c0 < 16 ? T - c0 : 16;
        const float *feat = df->feat + (size_t)c0 * fw;
        if (df->fc.type != WT_F32) quant_rows(feat, Tc, fw, fw, df->qa, df->qad);
        MMJob j = job(&df->fc, Tc, feat, fw, df->qa, df->qad, df->ctxproj, H);
        mm_run(&j, 1);
        for (int t = 0; t < Tc; t++)
            rmsnorm(df->ctxproj + (size_t)t * H, df->ctxproj + (size_t)t * H, df->hidden_norm, H, df->eps, 0);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            if (L->k.type != WT_F32) quant_rows(df->ctxproj, Tc, H, H, df->qa, df->qad);
            MMJob jj[2];
            jj[0] = job(&L->k, Tc, df->ctxproj, H, df->qa, df->qad, df->k, nkv * hd);
            jj[1] = job(&L->v, Tc, df->ctxproj, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(jj, 2);
            for (int t = 0; t < Tc; t++) {
                int p = slot0 + c0 + t;
                int pos = m->rp[3 * p];
                for (int g = 0; g < nkv; g++) {
                    float *kr = df->k + (size_t)t * nkv * hd + g * hd;
                    rmsnorm(df->convx, kr, L->k_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, pos);
                    store_f16(L->kc + (size_t)(df->pos + c0 + t) * nkv * hd + g * hd, df->convx, hd);
                    store_f16(L->vc + (size_t)(df->pos + c0 + t) * nkv * hd + g * hd,
                              df->v + (size_t)t * nkv * hd + g * hd, hd);
                }
            }
        }
    }
    df->pos += T;
}

/* Capture one slot of the target features for the T rows just computed (src: T x D, contiguous). */
static void df_capture(Model *m, int slot, int T, const float *src) {
    DFlash *df = &m->df;
    int D = m->c[C_HIDDEN];
    for (int t = 0; t < T; t++)
        memcpy(df->feat + (size_t)t * df->feat_w + (size_t)slot * D, src + (size_t)t * D, sizeof(float) * D);
}

static void df_load(Model *m, const char *path) {
    DFlash *df = &m->df;
    if (map_file(path, &df->mf)) { fprintf(stderr, "error: cannot open draft file '%s'\n", path); exit(1); }
    const VkllmHeader *h = (const VkllmHeader *)df->mf.base;
    if (df->mf.size < sizeof(VkllmHeader) || memcmp(h->magic, "DFLASH1\0", 8) != 0 || h->version < 1 || h->version > VKLLM_VERSION) {
        fprintf(stderr, "error: '%s' is not a DFlash draft file (run tools/convert.py --draft-model ...)\n", path); exit(1);
    }
    const int32_t *c = h->cfg;
    df->H = c[0]; df->NL = c[1]; df->nh = c[2]; df->nkv = c[3]; df->hd = c[4]; df->I = c[5];
    df->block = c[6]; df->mask = c[7]; df->ncap = c[8];
    for (int i = 0; i < df->ncap && i < DF_MAX_CAP; i++) df->ids[i] = c[9 + i];
    df->sel_rank = c[17]; df->sel_topk = c[18]; df->conv_k = c[19]; df->conv_group = c[20];
    df->window = c[21]; df->v2 = c[22]; df->rot = c[25] > 0 ? c[25] : df->hd;
    df->eps = h->rms_eps; df->theta = h->rope_theta;
    df->dir = (const VkllmTensor *)(df->mf.base + h->dir_offset); df->ndir = (int)h->n_tensors;
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], V = m->c[C_VOCAB];
    if (df->H != D || c[23] != V || df->mask >= V || df->NL < 1 || df->NL > DF_MAX_LAYERS ||
        df->ncap < 1 || df->ncap > DF_MAX_CAP || df->block < 2 || df->block > SPEC_MAX + 1 ||
        df->nh % df->nkv || df->hd % 2 || df->rot % 2 || df->rot > df->hd) {
        fprintf(stderr, "error: draft file '%s' does not fit this model (hidden/vocab/layers)\n", path); exit(1);
    }
    for (int i = 0; i < df->ncap; i++) if (df->ids[i] < 0 || df->ids[i] >= NL) {
        fprintf(stderr, "error: draft capture layer %d out of range (model has %d layers)\n", df->ids[i], NL); exit(1);
    }
    df->fc = df_mat(df, "fc.weight", 1);
    if (df->fc.cols != df->ncap * D || df->fc.rows != df->H) { fprintf(stderr, "error: draft fc has the wrong shape\n"); exit(1); }
    df->hidden_norm = df_f32(df, "hidden_norm.weight");
    df->norm = df_f32(df, "norm.weight");
    char n[200];
    for (int l = 0; l < df->NL; l++) {
        DLayer *L = &df->L[l];
        L->full = h->layer_types[l] == 1;
#define DM(f, nm) snprintf(n, sizeof n, "layers.%d.%s", l, nm); L->f = df_mat(df, n, 1)
#define DF(f, nm) snprintf(n, sizeof n, "layers.%d.%s", l, nm); L->f = df_f32(df, n)
        DF(in_norm, "input_layernorm.weight"); DF(post_norm, "post_attention_layernorm.weight");
        DM(q, "self_attn.q_proj.weight"); DM(k, "self_attn.k_proj.weight"); DM(v, "self_attn.v_proj.weight");
        DM(o, "self_attn.o_proj.weight");
        DF(q_norm, "self_attn.q_norm.weight"); DF(k_norm, "self_attn.k_norm.weight");
        DM(gate, "mlp.gate_proj.weight"); DM(up, "mlp.up_proj.weight"); DM(down, "mlp.down_proj.weight");
        if (df->v2) {
            DM(ac_proj, "attention_conv.kernel_projection.weight"); DM(mc_proj, "mlp_conv.kernel_projection.weight");
            DF(ac_base, "attention_conv.base_kernel"); DF(mc_base, "mlp_conv.base_kernel");
        }
#undef DM
#undef DF
    }
    if (df->v2) {
        df->sel_proj = df_mat(df, "candidate_selector.hidden_projection.weight", 1);
        df->pred_cb = df_mat(df, "candidate_selector.predecessor_codebook.weight", 1);
        df->succ_cb = df_mat(df, "candidate_selector.successor_codebook.weight", 1);
        if (df->sel_rank < 1 || df->sel_topk < 1 || df->sel_topk > 64 || df->conv_k < 1 ||
            df->H % df->conv_group || df->pred_cb.rows < V || df->succ_cb.rows < V) {
            fprintf(stderr, "error: bad DFlash2 selector/conv config\n"); exit(1);
        }
    }
    /* which target layer feeds which capture slot */
    for (int l = 0; l < MAX_LAYERS; l++) { df->cap_after[l] = -1; df->cap_attn[l] = -1; }
    df->cap_final = -1;
    for (int s = 0; s < df->ncap; s++) {
        int id = df->ids[s];
        if (m->HCn > 1) {
            if (id == NL - 1) df->cap_final = s;   /* the final mix */
            else df->cap_attn[id + 1] = s;         /* mixed attention input of the next layer */
        } else df->cap_after[id] = s;              /* residual stream after the layer */
    }
    /* buffers (row scratch must also hold the 16-row chunks of df_commit) */
    int ctx = m->ctx, B = m->Bcap, R = df->block < 16 ? 16 : df->block;
    size_t kv = (size_t)df->nkv * df->hd;
    for (int l = 0; l < df->NL; l++) {
        df->L[l].kc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * kv);
        df->L[l].vc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * kv);
    }
    df->feat_w = df->ncap * D;
    df->feat = (float *)aligned_alloc64(sizeof(float) * (size_t)B * df->feat_w);
    df->captmp = (float *)aligned_alloc64(sizeof(float) * (size_t)B * D);
    size_t qmax = (size_t)df->feat_w;
    size_t cand[] = {(size_t)df->H, (size_t)df->nh * df->hd, (size_t)2 * df->I, (size_t)df->sel_rank};
    for (int i = 0; i < 4; i++) if (cand[i] > qmax) qmax = cand[i];
    df->qmax = qmax;
    df->qa = (int8_t *)aligned_alloc64((size_t)B * qmax);
    df->qad = (float *)aligned_alloc64(XD_ROW(B * qmax / QBLOCK) + 64);
    df->ctxproj = (float *)aligned_alloc64(sizeof(float) * 16 * df->H);
    df->x = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->xn = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->convx = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->dyn = (float *)aligned_alloc64(sizeof(float) * R * 2 * df->conv_k * (df->H / (df->conv_group ? df->conv_group : 1)));
    df->q = (float *)aligned_alloc64(sizeof(float) * R * df->nh * df->hd);
    df->k = (float *)aligned_alloc64(sizeof(float) * R * kv);
    df->v = (float *)aligned_alloc64(sizeof(float) * R * kv);
    df->o = (float *)aligned_alloc64(sizeof(float) * R * df->nh * df->hd);
    df->gu = (float *)aligned_alloc64(sizeof(float) * R * 2 * df->I);
    df->hs = (float *)aligned_alloc64(sizeof(float) * R * df->I);
    df->logits = (float *)aligned_alloc64(sizeof(float) * (size_t)(R - 1) * V);
    df->hproj = (float *)aligned_alloc64(sizeof(float) * R * (df->sel_rank ? df->sel_rank : 1));
    df->cb_a = (float *)aligned_alloc64(sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    df->cb_b = (float *)aligned_alloc64(sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    int scw = ctx + R + 1;   /* the full-attention layer sees the whole context */
    df->scw = scw;
    df->scores = (float *)aligned_alloc64(sizeof(float) * (size_t)m->nthreads * scw);
    df->inv_freq = (float *)aligned_alloc64(sizeof(float) * (df->rot / 2 + 1));
    for (int i = 0; i < df->rot / 2; i++)
        df->inv_freq[i] = (float)(1.0 / pow((double)df->theta, (2.0 * i) / (double)df->rot));
    if (m->spec_cap < df->block - 1) m->spec_cap = df->block - 1;   /* undo snapshots for the whole block */
    df->present = df->on = 1;
    m->mtp.on = 0;   /* the DFlash draft replaces MTP drafting */
}
/* v2 grouped dynamic causal conv. prepare: y = conv(x) with base[0] + dynamic[0], and keeps
   dynamic[1] for finish (applied to the block output before the residual add). The conv sees
   only the noise block, zero-padded on the left, exactly as in the reference. */
static void df_conv_prepare(DFlash *df, const QMat *proj, const float *base, const float *x, float *y, float *dyn, int R) {
    int H = df->H, K = df->conv_k, groups = H / df->conv_group, dw = 2 * K * groups;
    if (proj->type != WT_F32) quant_rows(x, R, H, H, df->qa, df->qad);
    MMJob j = job(proj, R, x, H, df->qa, df->qad, dyn, dw);
    mm_run(&j, 1);
    for (int t = 0; t < R; t++) {
        for (int c = 0; c < H; c++) {
            int g = c / df->conv_group;
            float acc = 0;
            for (int o = 0; o < K && o <= t; o++) {
                float w = base[(size_t)o * H + c] + dyn[(size_t)t * dw + o * groups + g];
                acc += w * x[(size_t)(t - o) * H + c];
            }
            y[(size_t)t * H + c] = acc;
        }
    }
}
static void df_conv_finish(DFlash *df, const float *base, const float *x, float *y, const float *dyn, int R) {
    int H = df->H, K = df->conv_k, groups = H / df->conv_group, dw = 2 * K * groups;
    for (int t = 0; t < R; t++) {
        for (int c = 0; c < H; c++) {
            int g = c / df->conv_group;
            float acc = 0;
            for (int o = 0; o < K && o <= t; o++) {
                float w = base[(size_t)(K + o) * H + c] + dyn[(size_t)t * dw + (K + o) * groups + g];
                acc += w * x[(size_t)(t - o) * H + c];
            }
            y[(size_t)t * H + c] = acc;
        }
    }
}

/* one query row/head of the noise block: attends to the cached context (sliding window or
   full) and to the earlier noise rows (causal). Keys/values of the context are fp16. */
typedef struct { Model *m; DLayer *L; int R, p0; } DFACtx;
static void df_att_task(void *v, int task, int th) {
    DFACtx *c = (DFACtx *)v;
    Model *m = c->m; DFlash *df = &m->df; DLayer *L = c->L;
    int nh = df->nh, nkv = df->nkv, hd = df->hd;
    int t = task / nh, h = task % nh, kvh = h / (nh / nkv);
    const float *q = df->q + (size_t)t * nh * hd + h * hd;
    int pos = c->p0 + t;
    int lo = L->full ? 0 : pos - df->window + 1;
    if (lo < 0) lo = 0;
    if (lo > df->pos) lo = df->pos;
    int nctx = df->pos - lo, n = nctx + t + 1;
    float *sc = df->scores + (size_t)th * df->scw;
    float scale = 1.0f / sqrtf((float)hd);
    size_t kv = (size_t)nkv * hd;
    for (int j = 0; j < nctx; j++)
        sc[j] = dot_f32_f16(q, L->kc + (size_t)(lo + j) * kv + kvh * hd, hd) * scale;
    for (int j = 0; j <= t; j++)
        sc[nctx + j] = dot_f32(q, df->k + (size_t)j * kv + kvh * hd, hd) * scale;
    float mx = sc[0];
    for (int j = 1; j < n; j++) if (sc[j] > mx) mx = sc[j];
    float sum = 0;
    for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
    float inv = 1.0f / sum;
    float *o = df->o + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int j = 0; j < nctx; j++) axpy_f16(o, sc[j] * inv, L->vc + (size_t)(lo + j) * kv + kvh * hd, hd);
    for (int j = 0; j <= t; j++) axpy_f32(o, sc[nctx + j] * inv, df->v + (size_t)j * kv + kvh * hd, hd);
}

/* v2 candidate selector: top-k words per slot, then a walk scored with the codebooks:
   score = logit + <pred_codebook[prev] * hidden_proj, succ_codebook[cand]>. Greedy walk;
   the target's acceptance rule keeps the output distribution exact either way. */
static void df_selector(Model *m, int anchor, int k, int *drafts) {
    DFlash *df = &m->df;
    int V = m->c[C_VOCAB], rank = df->sel_rank, K = df->sel_topk;
    if (df->sel_proj.type != WT_F32) quant_rows(df->xn + df->H, k, df->H, df->H, df->qa, df->qad);
    MMJob j = job(&df->sel_proj, k, df->xn + df->H, df->H, df->qa, df->qad, df->hproj, rank);
    mm_run(&j, 1);
    int prev = anchor;
    for (int i = 0; i < k; i++) {
        const float *lg = df->logits + (size_t)i * V;
        int cid[64] = {0}; float cv[64] = {0}; int nc = 0;
        /* the K best logits (same result as replacing the smallest kept one whenever a larger one comes along, but the
           smallest is only searched for after a replacement: one compare per word instead of K) */
        int mi = 0; float thr = -INFINITY;
        for (int v = 0; v < V; v++) {
            float s = lg[v];
            if (nc < K) {
                cid[nc] = v; cv[nc] = s; nc++;
                if (nc == K) { mi = 0; for (int u = 1; u < K; u++) if (cv[u] < cv[mi]) mi = u; thr = cv[mi]; }
            } else if (s > thr) {
                cid[mi] = v; cv[mi] = s;
                mi = 0; for (int u = 1; u < K; u++) if (cv[u] < cv[mi]) mi = u;
                thr = cv[mi];
            }
        }
        dequant_row(&df->pred_cb, prev, df->cb_a);
        const float *hp = df->hproj + (size_t)i * rank;
        for (int r = 0; r < rank; r++) df->cb_a[r] *= hp[r];
        int best = 0; float bs = -INFINITY;
        for (int u = 0; u < nc; u++) {
            dequant_row(&df->succ_cb, cid[u], df->cb_b);
            float sc = cv[u] + dot_f32(df->cb_a, df->cb_b, rank);
            if (sc > bs) { bs = sc; best = u; }
        }
        prev = cid[best];
        drafts[i] = prev;
    }
}

/* Draft up to k guesses after the known next token: one forward of the whole noise block [next_tok, MASK x k]. First the
   draft cache gets the cT context rows of target positions cs0.. (what the last verification kept). Returns the number of
   guesses written.
   Two drafters: copy-ahead looks for the earlier text that matches the most of the latest words. Its block (at most
   copy_cap words) replaces the draft's guesses when it is longer and agrees with ALL of the draft's guesses, or when the
   match is long (copy_strong words), the last copy was accepted whole and the block is at least as long as the draft's.
   After a copy block was accepted whole, a long match skips the draft forward altogether. (v1.6.0 took the copy when it
   agreed with the draft's first guess only, or on a long match alone: in a code edit with renames the copy then
   overrode a draft that was right 96% of the time, at the renamed words.) Every choice here depends only on the text,
   never on timings, and only decides which words are guessed: the target checks them all, so the output is the same
   as without any draft. */
static int df_draft(Model *m, int next_tok, int k, int *drafts, int cs0, int cT) {
    DFlash *df = &m->df;
    int c[SPEC_MAX], len = 0, cmax = m->copy_max < m->spec_cap ? m->copy_max : m->spec_cap;
    if (m->copy_cap > 0 && cmax > m->copy_cap) cmax = m->copy_cap;
    int nc = m->copy_on && k > 0 ? copy_match(m, next_tok, cmax, c, &len) : 0;
    int strong = m->copy_strong > 0 && len >= m->copy_strong;
    if (k < 1 || (nc > k && strong && m->copy_full)) {   /* no draft forward: only the cache rows */
        if (cT > 0) {
            PROF_START;
            if (m->df_gpu) { gpu_df_run(m->gpu, m, df->pos, cs0, cT, 0, 0, 0, NULL, NULL); df->pos += cT; }
            else df_commit(m, cs0, cT);
            prof_t[2] += now_sec() - prof_t0;
        }
        m->copy_last = 0;
        if (k < 1) return 0;
        memcpy(drafts, c, sizeof(int) * nc);
        prof_copy[0]++; prof_copy[1] += nc; prof_copy[2]++;
        m->copy_last = nc;
        return nc;
    }
    if (k > df->block - 1) k = df->block - 1;
    if (k > SPEC_MAX) k = SPEC_MAX;
    int R = k + 1, H = df->H, nh = df->nh, nkv = df->nkv, hd = df->hd, V = m->c[C_VOCAB];
    int p0 = m->pos ? m->nrp[m->pos - 1] : 0;
    dequant_row(&m->embed, next_tok, df->x);
    for (int t = 1; t < R; t++) dequant_row(&m->embed, df->mask, df->x + (size_t)t * H);
    PROF_START;
    int gpick = m->df_gpu && m->head_gpu && !df->v2 && !m->df_dump;   /* v1 drafts: the best word per row, picked on the GPU */
    if (m->df_gpu) {
        if (gpick) gpu_df_pick(m->gpu, drafts);
        gpu_df_run(m->gpu, m, df->pos, cs0, cT, df->pos + cT, R, p0, df->x, df->xn + H);
        df->pos += cT;
    } else {
        if (cT > 0) df_commit(m, cs0, cT);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->in_norm, H, df->eps, 0);
            const float *ain = df->xn;
            if (df->v2) { df_conv_prepare(df, &L->ac_proj, L->ac_base, df->xn, df->convx, df->dyn, R); ain = df->convx; }
            if (L->q.type != WT_F32) quant_rows(ain, R, H, H, df->qa, df->qad);
            MMJob j[3];
            j[0] = job(&L->q, R, ain, H, df->qa, df->qad, df->q, nh * hd);
            j[1] = job(&L->k, R, ain, H, df->qa, df->qad, df->k, nkv * hd);
            j[2] = job(&L->v, R, ain, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(j, 3);
            for (int t = 0; t < R; t++) {
                for (int h = 0; h < nh; h++) {
                    float *qh = df->q + (size_t)t * nh * hd + h * hd;
                    rmsnorm(df->convx, qh, L->q_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, p0 + t);
                    memcpy(qh, df->convx, sizeof(float) * hd);
                }
                for (int g = 0; g < nkv; g++) {
                    float *kh = df->k + (size_t)t * nkv * hd + g * hd;
                    rmsnorm(df->convx, kh, L->k_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, p0 + t);
                    memcpy(kh, df->convx, sizeof(float) * hd);
                }
            }
            DFACtx ac = {m, L, R, p0};
            pool_run(df_att_task, &ac, R * nh);
            if (L->o.type != WT_F32) quant_rows(df->o, R, nh * hd, nh * hd, df->qa, df->qad);
            MMJob jo = job(&L->o, R, df->o, nh * hd, df->qa, df->qad, df->xn, H);
            mm_run(&jo, 1);
            if (df->v2) {
                df_conv_finish(df, L->ac_base, df->xn, df->convx, df->dyn, R);
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->convx + (size_t)t * H, H);
            } else {
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->xn + (size_t)t * H, H);
            }
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->post_norm, H, df->eps, 0);
            const float *min = df->xn;
            if (df->v2) { df_conv_prepare(df, &L->mc_proj, L->mc_base, df->xn, df->convx, df->dyn, R); min = df->convx; }
            if (L->gate.type != WT_F32) quant_rows(min, R, H, H, df->qa, df->qad);
            MMJob jm[2];
            jm[0] = job(&L->gate, R, min, H, df->qa, df->qad, df->gu, 2 * df->I);
            jm[1] = job(&L->up, R, min, H, df->qa, df->qad, df->gu + df->I, 2 * df->I);
            mm_run(jm, 2);
            for (int t = 0; t < R; t++) {
                const float *g = df->gu + (size_t)t * 2 * df->I;
                float *h = df->hs + (size_t)t * df->I;
                for (int i = 0; i < df->I; i++) h[i] = siluf(g[i]) * g[df->I + i];
            }
            if (L->down.type != WT_F32) quant_rows(df->hs, R, df->I, df->I, df->qa, df->qad);
            MMJob jd = job(&L->down, R, df->hs, df->I, df->qa, df->qad, df->xn, H);
            mm_run(&jd, 1);
            if (df->v2) {
                df_conv_finish(df, L->mc_base, df->xn, df->convx, df->dyn, R);
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->convx + (size_t)t * H, H);
            } else {
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->xn + (size_t)t * H, H);
            }
        }
        for (int t = 1; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, df->norm, H, df->eps, 0);
    }
    PROF_END(2);
    { PROF_START;
    if (!gpick) {
        head_scores(m, df->xn + H, k, df->logits, m->head_c);   /* rows 1..k: the MASK slots */
        if (df->v2) df_selector(m, next_tok, k, drafts);
        else for (int i = 0; i < k; i++) drafts[i] = argmax(df->logits + (size_t)i * V, V);
    }
    PROF_END(3); }
    if (m->df_dump) memcpy(m->df_dump, df->logits, sizeof(float) * (size_t)k * V);
    m->copy_last = 0;
    int agree = 0;   /* how many of the draft's guesses the copy repeats */
    while (agree < k && agree < nc && c[agree] == drafts[agree]) agree++;
    if ((nc > k && agree == k) || (strong && m->copy_full && nc >= k)) {
        memcpy(drafts, c, sizeof(int) * nc);
        prof_copy[0]++; prof_copy[1] += nc;
        m->copy_last = nc;
        return nc;
    }
    return k;
}
int model_dflash_draft(Model *m, int next_tok, int k, int *drafts) {
    if (!m->df.on) return 0;
    return df_draft(m, next_tok, k, drafts, 0, 0);
}

int model_dflash_available(const Model *m) { return m->df.on; }
int model_dflash_block(const Model *m) { return m->df.block; }
void model_set_dflash_dump(Model *m, float *buf) { m->df_dump = buf; }
/* Keep the accepted rows of the last verification (target state and draft KV), then draft again. */
int model_dflash_accept(Model *m, int accepted, int next_tok, int k, int *drafts) {
    m->copy_full = m->copy_last > 0 && accepted >= m->copy_last;
    if (m->copy_last > 0) {   /* the copy length follows how well copies are doing: every checked row costs (MoE: experts) */
        int lo = m->df.block > 2 ? m->df.block : 2;
        m->copy_cap = m->copy_full ? 2 * m->copy_cap : m->copy_cap / 2;
        if (m->copy_cap > m->copy_max) m->copy_cap = m->copy_max;
        if (m->copy_cap < lo) m->copy_cap = lo;
    }
    rollback(m, accepted + 1);
    return df_draft(m, next_tok, k, drafts, m->spec_base, accepted + 1);
}
/* ------------------------------------------------------------------ control vectors
   A control vector file (GGUF, the llama.cpp format) holds one direction per layer, named
   direction.N: it acts on the output of layer N (counting from 0). "project" removes the part of
   the hidden state that points along the (unit-length) direction, x -= scale * (x.d) d, which is
   how refusal directions are removed ("abliteration" without changing the weights); "add" adds
   scale * d. Qwen4 keeps 4 streams of the hidden state: each stream is changed the same way, so
   any mix of them has the direction removed too. */
typedef struct { const uint8_t *p, *end; int bad; } GgufRd;
static uint64_t gg_u(GgufRd *r, int n) {
    uint64_t v = 0;
    if (r->p + n > r->end) { r->bad = 1; return 0; }
    for (int i = 0; i < n; i++) v |= (uint64_t)r->p[i] << (8 * i);
    r->p += n;
    return v;
}
static const uint8_t *gg_str(GgufRd *r, uint64_t *len) {
    *len = gg_u(r, 8);
    if (r->bad || *len > (uint64_t)(r->end - r->p)) { r->bad = 1; return NULL; }
    const uint8_t *s = r->p; r->p += *len;
    return s;
}
static void gg_skip(GgufRd *r, uint32_t type) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { uint64_t n; gg_str(r, &n); return; }
    if (type == 9) {
        uint32_t et = (uint32_t)gg_u(r, 4); uint64_t n = gg_u(r, 8);
        for (uint64_t i = 0; i < n && !r->bad; i++) gg_skip(r, et);
        return;
    }
    if (type > 12) { r->bad = 1; return; }
    gg_u(r, sz[type]);
}
static void cvec_load(Model *m, const ModelOptions *opt) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS];
    MappedFile f;
    if (map_file(opt->control_vector, &f)) { fprintf(stderr, "error: cannot open control vector %s\n", opt->control_vector); exit(1); }
    GgufRd r = {f.base, f.base + f.size, 0};
    if (f.size < 24 || memcmp(f.base, "GGUF", 4)) { fprintf(stderr, "error: %s is not a GGUF file\n", opt->control_vector); exit(1); }
    r.p += 4;
    uint32_t ver = (uint32_t)gg_u(&r, 4);
    uint64_t nt = gg_u(&r, 8), nkv = gg_u(&r, 8), align = 32;
    if (ver < 2) { fprintf(stderr, "error: %s: GGUF version %u is too old\n", opt->control_vector, ver); exit(1); }
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
        uint64_t kl; const uint8_t *k = gg_str(&r, &kl);
        uint32_t type = (uint32_t)gg_u(&r, 4);
        if (k && kl == 17 && !memcmp(k, "general.alignment", 17) && type == 4) align = gg_u(&r, 4);
        else gg_skip(&r, type);
    }
    typedef struct { int layer, k; uint64_t off; } TI;
    TI *ti = (TI *)calloc(nt ? nt : 1, sizeof(TI));
    int n = 0;
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        uint64_t nl; const uint8_t *name = gg_str(&r, &nl);
        uint32_t nd = (uint32_t)gg_u(&r, 4); uint64_t cnt = 1;
        for (uint32_t d = 0; d < nd && d < 4; d++) cnt *= gg_u(&r, 8);
        uint32_t type = (uint32_t)gg_u(&r, 4); uint64_t off = gg_u(&r, 8);
        char nm[64] = {0};
        if (!name || nl >= sizeof nm || nd > 4) { r.bad = 1; break; }
        memcpy(nm, name, nl);
        /* direction.N (llama.cpp), and vkllm's extra directions for the same layer: direction_K.N (K = 1..3) */
        int k = 0;
        const char *num;
        if (!strncmp(nm, "direction.", 10)) num = nm + 10;
        else if (!strncmp(nm, "direction_", 10) && nm[10] >= '1' && nm[10] < '0' + CVEC_MAXK && nm[11] == '.') { k = nm[10] - '0'; num = nm + 12; }
        else continue;
        int layer = atoi(num);
        if (type != 0 || cnt != (uint64_t)D) {
            fprintf(stderr, "error: %s: %s has %llu values (type %u); this model needs %d float32 values per layer "
                    "(the vector was made for another model)\n", opt->control_vector, nm, (unsigned long long)cnt, type, D);
            exit(1);
        }
        if (layer < 0 || layer >= NL) {
            fprintf(stderr, "error: %s: %s is for a layer this model does not have (it has %d; the vector was made for "
                    "another model)\n", opt->control_vector, nm, NL);
            exit(1);
        }
        ti[n].layer = layer; ti[n].k = k; ti[n].off = off; n++;
    }
    uint64_t data = ((uint64_t)(r.p - f.base) + align - 1) / align * align;
    if (r.bad) { fprintf(stderr, "error: %s: damaged GGUF file\n", opt->control_vector); exit(1); }
    m->cvec_buf = (float *)aligned_alloc64(sizeof(float) * (size_t)NL * CVEC_MAXK * D);
    float *raw = (float *)calloc((size_t)NL * CVEC_MAXK * D, sizeof(float));
    m->cvec_scale = opt->cvec_scale; m->cvec_mode = opt->cvec_mode; m->cvec_n = 0;
    int first = opt->cvec_first, last = opt->cvec_last;
    if (first == 0 && last == 0) last = NL - 1;
    for (int i = 0; i < n; i++) {
        if (data + ti[i].off + (uint64_t)D * 4 > f.size) { fprintf(stderr, "error: %s: file is cut short\n", opt->control_vector); exit(1); }
        memcpy(raw + ((size_t)ti[i].layer * CVEC_MAXK + ti[i].k) * D, f.base + data + ti[i].off, sizeof(float) * D);
    }
    double *q = (double *)malloc(sizeof(double) * D);
    for (int l = first < 0 ? 0 : first; l <= last && l < NL; l++) {
        int K = 0;
        float *dst = m->cvec_buf + (size_t)l * CVEC_MAXK * D;
        for (int k = 0; k < CVEC_MAXK; k++) {
            const float *src = raw + ((size_t)l * CVEC_MAXK + k) * D;
            double nn = 0;
            for (int j = 0; j < D; j++) { q[j] = src[j]; nn += q[j] * q[j]; }
            if (nn == 0) continue;
            if (m->cvec_mode == CVEC_PROJECT) {   /* orthonormal set (Gram-Schmidt), so the directions are removed together */
                double n0 = sqrt(nn);
                for (int e = 0; e < K; e++) {
                    double dot = 0;
                    for (int j = 0; j < D; j++) dot += q[j] * dst[(size_t)e * D + j];
                    for (int j = 0; j < D; j++) q[j] -= dot * dst[(size_t)e * D + j];
                }
                nn = 0;
                for (int j = 0; j < D; j++) nn += q[j] * q[j];
                if (sqrt(nn) < 1e-3 * n0) continue;   /* (nearly) the same as an earlier one */
                for (int j = 0; j < D; j++) q[j] /= sqrt(nn);
            }
            for (int j = 0; j < D; j++) dst[(size_t)K * D + j] = (float)q[j];
            K++;
        }
        if (!K) continue;
        m->layers[l].cvec = dst; m->layers[l].cvec_k = K;
        m->cvec_n++;
    }
    free(q); free(raw); free(ti);
    unmap_file(&f);
    if (!m->cvec_n) fprintf(stderr, "warning: the control vector has no directions for layers %d-%d\n", first, last);
}
static void cvec_apply(Model *m, const Layer *L, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    float sc = m->cvec_scale;
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++)
            for (int k = 0; k < L->cvec_k; k++) {
                float *x = m->H + (size_t)t * W + (size_t)s * D;
                const float *d = L->cvec + (size_t)k * D;
                if (m->cvec_mode == CVEC_ADD) { for (int j = 0; j < D; j++) x[j] += sc * d[j]; continue; }
                float dot = 0;
                for (int j = 0; j < D; j++) dot += x[j] * d[j];
                dot *= sc;
                for (int j = 0; j < D; j++) x[j] -= dot * d[j];
            }
}
static void hid_capture(Model *m, int l, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn;
    const float *x = m->H + (size_t)(T - 1) * m->W;
    float *o = m->hid_dump + (size_t)l * D;
    for (int j = 0; j < D; j++) { float a = 0; for (int s = 0; s < HC; s++) a += x[(size_t)s * D + j]; o[j] = a / HC; }
}
void model_set_hidden_dump(Model *m, float *buf) { m->hid_dump = buf; }
int model_cvec_layers(const Model *m) { return m->cvec_n; }

/* ------------------------------------------------------------------ forward */
/* Gemma 4: logits = cap * tanh(logits / cap) (words the two-step scoring left out stay -infinity) */
static void softcap_rows(const Model *m, float *x, int n) {
    int V = m->c[C_VOCAB]; float cap = m->softcap;
    for (int r = 0; r < n; r++) {
        float *l = x + (size_t)r * V;
        for (int i = 0; i < V; i++) if (l[i] > -1e30f) l[i] = cap * tanhf(l[i] / cap);
    }
}
static void forward_chunk(Model *m, const int *tokens, const float *embeds, const uint8_t *is_embed, int T,
                          float *logits, int flags, const int *next_tokens) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    m->slot0 = m->pos;
    for (int t = 0; t < T; t++) {
        m->hist[m->pos + t] = tokens[t];
        if (embeds && is_embed && is_embed[t]) memcpy(m->X + (size_t)t * D, embeds + (size_t)t * D, sizeof(float) * D);
        else {
            dequant_row(&m->embed, tokens[t], m->X + (size_t)t * D);
            if (m->embed_scale > 0) for (int i = 0; i < D; i++) m->X[(size_t)t * D + i] *= m->embed_scale;   /* Gemma 4: embeddings times sqrt(hidden) */
        }
        for (int s = 0; s < HC; s++) memcpy(m->H + (size_t)t * W + s * D, m->X + (size_t)t * D, sizeof(float) * D);
    }
    if (m->gple_dim) gple_prepare(m, tokens, T);
    /* the output head on the GPU: requested before the layers run, done in the same submit as the last one */
    int t0 = (flags & FWD_ALL_LOGITS) ? 0 : T - 1, ghead = logits && !(flags & FWD_HIDDEN) && m->head_gpu && T - t0 <= SPEC_MAX + 1;
    m->picked = m->drew = 0;
    if (ghead) {
        GpuHeadReq r = {0};
        r.mode = (flags & FWD_PICK) ? 2 : 1; r.t0 = t0; r.K = m->pick_K; r.spec = (flags & FWD_SPEC) != 0;
        r.nban = m->pick_nban; memcpy(r.ban, m->pick_ban, sizeof r.ban); r.pen = m->pick_pen;
        r.tok = tokens; r.logits = logits; r.x = m->X; r.pick = m->picks;
        if (flags & FWD_PICK) { r.temp = m->samp_temp; r.topp = m->samp_topp; r.u = m->samp_u; r.draw = m->draws; }
        gpu_head_request(m->gpu, &r);
    }
    m->snap_n = (flags & FWD_SPEC) ? T - 1 : 0;
    if (flags & FWD_SPEC) m->spec_base = m->pos;
    PROF_START;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (l == m->gpu_first && m->gpu_last > m->gpu_first) {
            /* the Engram injection (CPU) sits before layer PLE: split the GPU run there */
            int a = l, b = m->gpu_last, ple = m->c[C_PLE_LAYER];
            if (ple >= a && ple < b) {
                if (ple > a) gpu_run_layers(m->gpu, m, a, ple, T);
                ple_forward(m, T);
                a = ple;
            }
            gpu_run_layers(m->gpu, m, a, b, T);
            l = b - 1;
            continue;
        }
        if (l == m->c[C_PLE_LAYER]) ple_forward(m, T);
        m->cap_slot = m->df.on ? m->df.cap_attn[l] : -1;
        layer_forward(m, L, T);
        if (L->cvec) cvec_apply(m, L, T);
        if (m->hid_dump) hid_capture(m, l, T);
        if (m->df.on && m->df.cap_after[l] >= 0) df_capture(m, m->df.cap_after[l], T, m->H);
    }
    m->cap_slot = -1;
    if (m->df.on && m->df.cap_final >= 0) {   /* the final mix/norm is the last capture slot */
        if (m->HCn > 1) {
            hyper_in(m, &m->final_hc, T, m->df.captmp, NULL);
            df_capture(m, m->df.cap_final, T, m->df.captmp);
        } else {
            for (int t = 0; t < T; t++)
                rmsnorm(m->df.feat + (size_t)t * m->df.feat_w + (size_t)m->df.cap_final * D,
                        m->H + (size_t)t * D, m->final_norm, D, m->eps, 1);
        }
    }
    PROF_END(0);
    /* hidden states the MTP layer reads: final-normed (Qwen3.5) or the 4 streams (Qwen4) */
    Mtp *P = &m->mtp;
    int need_hid = P->on;
    if (need_hid) {
        if (P->hc) memcpy(m->hidrows, m->H, sizeof(float) * (size_t)T * W);
        else for (int t = 0; t < T; t++) rmsnorm(m->hidrows + (size_t)t * D, m->H + (size_t)t * D, m->final_norm, D, m->eps, 1);
    }
    if (logits) {
        int n = T - t0, served = ghead ? gpu_head_served(m->gpu) : 0;
        if (ghead && !served) { GpuHeadReq r0 = {0}; gpu_head_request(m->gpu, &r0); }
        if (served) {   /* m->X has the final-normed rows; logits (mode 1) or m->picks (mode 2) the result */
            if (served == 1 && m->softcap > 0) softcap_rows(m, logits, n);
            m->drew = served == 2 && (flags & FWD_PICK) && m->samp_temp != 0;
            m->picked = served == 2 && !m->drew;
        } else {
            if (need_hid && !P->hc) memcpy(m->X, m->hidrows + (size_t)t0 * D, sizeof(float) * (size_t)n * D);
            else final_mix(m, t0, n);
            if (flags & FWD_HIDDEN) memcpy(logits, m->X + (size_t)(n - 1) * D, sizeof(float) * D);
            else {
                PROF_START; head_scores(m, m->X, n, logits, m->head_c); PROF_END(1);
                if (m->softcap > 0) softcap_rows(m, logits, n);
            }
        }
        m->nlastx = n < SPEC_MAX + 1 ? n : SPEC_MAX + 1;
        memcpy(m->lastx, m->X, sizeof(float) * (size_t)m->nlastx * D);
    }
    if (m->df.on) {
        if (flags & FWD_SPEC) m->df.feat_n = T;   /* kept until model_dflash_accept */
        else if (m->df_gpu) { gpu_df_run(m->gpu, m, m->df.pos, m->pos, T, 0, 0, 0, NULL, NULL); m->df.pos += T; }
        else df_commit(m, m->pos, T);
    }
    m->pos += T;
    if (!need_hid) return;
    if (flags & FWD_SPEC) { memcpy(P->spec_hid, m->hidrows, sizeof(float) * (size_t)T * P->HW); return; }
    /* run the MTP layer on every row whose next token is already known; the last row waits */
    int HW = P->HW, base = m->pos - T, R = 0, s0 = base;
    float *hb = (float *)malloc(sizeof(float) * (size_t)(T + 1) * HW);
    int *nn = (int *)malloc(sizeof(int) * (T + 1));
    if (P->have_pend) { memcpy(hb, P->pend, sizeof(float) * HW); nn[R++] = tokens[0]; s0 = base - 1; }
    P->have_pend = 0;
    for (int t = 0; t < T; t++) {
        if (next_tokens[t] < 0) { memcpy(P->pend, m->hidrows + (size_t)t * HW, sizeof(float) * HW); P->have_pend = 1; break; }
        memcpy(hb + (size_t)R * HW, m->hidrows + (size_t)t * HW, sizeof(float) * HW);
        nn[R++] = next_tokens[t];
    }
    if (R > 0) { mtp_rows(m, hb, nn, s0, R, 0); P->pos = s0 + R; }
    free(hb); free(nn);
}

#include "model_inkling2.inc"

int model_forward_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                     const int *pos3, float *logits, int flags) {
    if (n <= 0) return 0;
    if (m->ink && embeds) return -4;   /* no pictures */
    if (m->pos + n > m->ctx) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= m->c[C_VOCAB]) return -2;
    draft_note(m, tokens, is_embed, n);
    /* RoPE positions of the new slots; text continues after the largest position so far */
    int tp = m->pos ? m->nrp[m->pos - 1] : 0;
    for (int i = 0; i < n; i++) {
        int *p3 = m->rp + 3 * (m->pos + i);
        if (pos3) memcpy(p3, pos3 + 3 * i, sizeof(int) * 3);
        else p3[0] = p3[1] = p3[2] = tp;
        for (int d = 0; d < 3; d++) if (p3[d] + 1 > tp) tp = p3[d] + 1;
        m->nrp[m->pos + i] = tp;
    }
    int *next = (int *)malloc(sizeof(int) * (m->B + 1));
    for (int i = 0; i < n; i += m->B) {
        int T = n - i < m->B ? n - i : m->B;
        int last = i + T == n;
        float *lg = NULL;
        if (logits && (flags & FWD_ALL_LOGITS)) lg = logits + (size_t)i * m->c[C_VOCAB];
        else if (logits && last) lg = logits;
        for (int t = 0; t < T; t++) next[t] = i + t + 1 < n ? tokens[i + t + 1] : -1;
        if (m->ink) ink_forward(m, tokens + i, T, lg, flags);
        else forward_chunk(m, tokens + i, embeds ? embeds + (size_t)i * m->c[C_HIDDEN] : NULL, is_embed ? is_embed + i : NULL,
                      T, lg, flags, next);
    }
    free(next);
    return 0;
}
int model_gpu_head(const Model *m) { return m->head_gpu; }
void model_pick_config(Model *m, int K, float pen, const int *ban, int nban) {
    m->pick_K = K < 1 ? 1 : K > PICK_MAX ? PICK_MAX : K;
    m->pick_pen = pen;
    m->pick_nban = nban < 0 ? 0 : nban > 4 ? 4 : nban;
    for (int i = 0; i < 4; i++) m->pick_ban[i] = i < m->pick_nban ? ban[i] : -1;
}
void model_pick_seen(Model *m, int id) { if (m->head_gpu) gpu_head_seen(m->gpu, id); }
const Pick *model_picks(const Model *m) { return m->picked ? m->picks : NULL; }
void model_sample_config(Model *m, float temp, float top_p, const float *u, int n) {
    m->samp_temp = temp; m->samp_topp = top_p;
    if (n > SPEC_MAX + 1) n = SPEC_MAX + 1;
    for (int i = 0; i < n; i++) m->samp_u[i] = u ? u[i] : 0.0f;
}
const int *model_draws(const Model *m) { return m->drew ? m->draws : NULL; }
void model_row_logits(Model *m, int row, float *logits) {
    if (row < 0 || row >= m->nlastx) return;
    head_scores(m, m->lastx + (size_t)row * m->c[C_HIDDEN], 1, logits, m->head_c);
    if (m->softcap > 0) softcap_rows(m, logits, 1);
}
int model_rope_next(const Model *m) { return m->pos ? m->nrp[m->pos - 1] : 0; }
int model_forward(Model *m, const int *tokens, int n, float *logits, int flags) {
    if ((flags & FWD_SPEC) && n > SPEC_MAX + 1) return -3;
    return model_forward_mm(m, tokens, n, NULL, NULL, NULL, logits, flags);
}

void model_reset(Model *m) {
    m->pos = 0; m->snap_n = 0;
    int CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (L->full || L->gpu) continue;
        memset(L->conv_ring, 0, sizeof(float) * conv_slots(m) * CD);
        memset(L->S, 0, sizeof(float) * m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV]);
    }
    if (m->ple.ring) memset(m->ple.ring, 0, sizeof(float) * m->ple.nslot * m->W);
    m->mtp.pos = 0; m->mtp.have_pend = 0;
    m->df.pos = 0; m->copy_last = m->copy_full = 0; m->copy_cap = m->copy_max;
    if (m->dseen) { memset(m->dseen, 0, (size_t)m->c[C_VOCAB] / 8 + 1); m->ndx = m->dn_tot = m->dn_new = 0; }
    if (m->ink) ink_reset(m);
    if (m->gpu) gpu_reset(m->gpu);
}

/* ------------------------------------------------------------------ JEV decisions */
int model_jev_available(const Model *m) { return m->jev_n > 0; }
int model_jev_nslots(const Model *m) { return m->jev_n; }
int model_jev_slots(Model *m, const int *tokens, int n, float *slots, float *hidden) {
    if (m->jev_n <= 0) return -10;
    int D = m->c[C_HIDDEN];
    float *h = hidden ? hidden : (float *)malloc(sizeof(float) * D);
    model_reset(m);
    int bad = model_forward(m, tokens, n, h, FWD_HIDDEN);
    if (!bad)
        for (int i = 0; i < m->jev_n; i++) {
            const float *w = m->jev_W + (size_t)i * D;
            double a = m->jev_b[i];
            for (int j = 0; j < D; j++) a += (double)w[j] * h[j];
            slots[i] = (float)a;
        }
    if (!hidden) free(h);
    return bad;
}
int model_jev_probs(const Model *m, int kind, int nopt, const float *slots, float *probs) {
    if (m->jev_n <= 0 || kind < 0 || kind >= JEV_KINDS) return -1;
    int s = (int)m->jev_rg[2 * kind], width = (int)m->jev_rg[2 * kind + 1] - s;
    if (nopt < 2 || nopt > width || (kind == JEV_NOUL && nopt != 2) || (kind == JEV_SCORE && nopt != width)) return -2;
    float T = m->jev_T[kind] > 0 ? m->jev_T[kind] : 1.0f, mx = -INFINITY;
    for (int i = 0; i < nopt; i++) {
        float z = slots[s + i];
        if (m->jev_cap > 0) z = m->jev_cap * tanhf(z / m->jev_cap);
        probs[i] = z / T;
        if (probs[i] > mx) mx = probs[i];
    }
    double sum = 0;
    for (int i = 0; i < nopt; i++) { probs[i] = expf(probs[i] - mx); sum += probs[i]; }
    for (int i = 0; i < nopt; i++) probs[i] = (float)(probs[i] / sum);
    return 0;
}

void model_rescore(Model *m, int row, const int *ids, int n, float *logits_row) {
    int D = m->c[C_HIDDEN];
    if (row < 0 || row >= m->nlastx || n <= 0) return;
    const float *x = m->lastx + (size_t)row * D;
    quant_rows(x, 1, D, D, m->qa, m->qad);
    for (int i = 0; i < n; i++) {
        float r;
        dot_rows(&m->lm_head, ids[i], 1, x, D, m->qa, m->qad, D, &r);
        logits_row[ids[i]] = m->softcap > 0 ? m->softcap * tanhf(r / m->softcap) : r;
    }
}

/* ------------------------------------------------------------------ saved state */
/* The file holds a header with the model's sizes, then every buffer that makes up the
   conversation so far. Writing and reading go through the same function. */
/* a file, or a growing / replayed memory block (snapshots) */
typedef struct { FILE *f; uint8_t *buf; size_t n, cap, rd; } SIO;
static int sio_rw(SIO *s, void *p, size_t nb, int wr) {
    if (!nb) return 0;
    if (s->f) return (wr ? fwrite(p, 1, nb, s->f) : fread(p, 1, nb, s->f)) == nb ? 0 : -1;
    if (wr) {
        if (s->n + nb > s->cap) {
            size_t c = (s->n + nb) * 3 / 2 + 65536;
            uint8_t *b = (uint8_t *)realloc(s->buf, c);
            if (!b) return -1;
            s->buf = b; s->cap = c;
        }
        memcpy(s->buf + s->n, p, nb); s->n += nb;
        return 0;
    }
    if (s->rd + nb > s->n) return -1;
    memcpy(p, s->buf + s->rd, nb); s->rd += nb;
    return 0;
}
static int sio_gpu(void *ud, void *p, size_t nb, int wr) { return sio_rw((SIO *)ud, p, nb, wr); }
typedef struct {
    char magic[8];
    int32_t version, layers, vocab, hidden, width, nv, dk, dv, nkv, hd, conv_k, idx_dim, idx_ratio, ple_slots;
    int32_t mtp, df_on, kvt;
    uint64_t key;
    int32_t pos, mtp_pos, have_pend, ndx, dn_tot, dn_new, df_pos;
} StateHdr;
static int state_io(Model *m, SIO *f, int wr, const StateHdr *h) {
#define IO(ptr, bytes) do { if (sio_rw(f, (void *)(ptr), (size_t)(bytes), wr)) return -1; } while (0)
    int pos = h->pos, D = m->c[C_HIDDEN];
    int CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    size_t ssz = (size_t)m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    IO(m->hist, sizeof(int) * pos);
    IO(m->rp, sizeof(int) * 3 * pos);
    IO(m->nrp, sizeof(int) * pos);
    Mtp *P = &m->mtp;
    int nl = m->c[C_LAYERS];
    for (int l = 0; l <= nl; l++) {
        Layer *L = l < nl ? &m->layers[l] : (P->on ? &P->L : NULL);
        if (!L) break;
        if (l < nl && L->gpu) { if (gpu_state_layer(m->gpu, m, l, wr, pos, sio_gpu, f)) return -1; continue; }
        if (L->full) {
            if (L->kv_src < 0) {
                IO(L->kc, (size_t)L->nkv * L->kv_row * pos);
                IO(L->vc, (size_t)L->nkv * L->kv_row * pos);
            }
            if (L->has_idx) {
                IO(L->idx_raw, sizeof(float) * idx_slots(m) * m->c[C_IDX_DIM]);
                IO(L->idx_comp, sizeof(float) * (size_t)(pos / m->c[C_IDX_RATIO] + 1) * m->c[C_IDX_DIM]);
            }
        } else {
            IO(L->conv_ring, sizeof(float) * (size_t)conv_slots(m) * CD);
            IO(L->S, sizeof(float) * ssz);
        }
    }
    if (m->ple.ring) IO(m->ple.ring, sizeof(float) * (size_t)m->ple.nslot * m->W);
    if (P->on) {
        IO(P->rp, sizeof(int) * 3 * (pos + 1));
        IO(P->pend, sizeof(float) * P->HW);
    }
    if (m->df.on && m->df_gpu) { if (gpu_df_state(m->gpu, m, wr, pos, sio_gpu, f)) return -1; }
    else if (m->df.on) {
        size_t kvd = (size_t)m->df.nkv * m->df.hd;
        for (int l = 0; l < m->df.NL; l++) {
            IO(m->df.L[l].kc, sizeof(uint16_t) * kvd * pos);
            IO(m->df.L[l].vc, sizeof(uint16_t) * kvd * pos);
        }
    }
    if (m->dseen) {
        IO(m->dx, sizeof(int) * h->ndx);
        IO(m->dseen, (size_t)m->c[C_VOCAB] / 8 + 1);
    }
    (void)D;
    return 0;
#undef IO
}
static void state_hdr(const Model *m, StateHdr *h, uint64_t key) {
    memset(h, 0, sizeof *h);
    memcpy(h->magic, "Q4STATE1", 8);
    h->version = 2; h->layers = m->c[C_LAYERS]; h->vocab = m->c[C_VOCAB]; h->hidden = m->c[C_HIDDEN]; h->width = m->W;
    h->nv = m->c[C_LIN_NV]; h->dk = m->c[C_LIN_DK]; h->dv = m->c[C_LIN_DV]; h->nkv = m->c[C_KV_HEADS]; h->hd = m->c[C_HEAD_DIM];
    h->conv_k = m->c[C_CONV_K]; h->idx_dim = m->c[C_IDX_DIM]; h->idx_ratio = m->c[C_IDX_RATIO];
    h->ple_slots = m->ple.ring ? m->ple.nslot : 0; h->mtp = m->mtp.on; h->df_on = m->df.on; h->kvt = m->kvt; h->key = key;
    h->pos = m->pos; h->mtp_pos = m->mtp.pos; h->have_pend = m->mtp.have_pend;
    h->ndx = m->dseen ? m->ndx : 0; h->dn_tot = m->dn_tot; h->dn_new = m->dn_new;
    h->df_pos = m->df.pos;
}
int model_state_save(const Model *m, const char *path, uint64_t key) {
    if (m->gpu_last > m->gpu_first || m->snap_n) return -1;
    StateHdr h; state_hdr(m, &h, key);
    FILE *f = fopen_utf8(path, "wb");
    if (!f) return -1;
    SIO io = {f};
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || state_io((Model *)m, &io, 1, &h);
    bad |= fclose(f) != 0;
    if (bad) remove(path);
    return bad ? -1 : 0;
}
int model_state_load(Model *m, const char *path, uint64_t key) {
    if (m->gpu_last > m->gpu_first) return -1;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    StateHdr h, want;
    state_hdr(m, &want, key);
    int ok = fread(&h, sizeof h, 1, f) == 1;
    /* the same model and settings: everything but the counters must match */
    ok = ok && !memcmp(&h, &want, offsetof(StateHdr, pos)) && h.pos > 0 && h.pos < m->ctx && h.ndx >= 0 && h.ndx <= DX_MAX;
    if (ok) {
        model_reset(m);
        SIO io = {f};
        ok = !state_io(m, &io, 0, &h);
        if (ok) {
            m->pos = h.pos; m->snap_n = 0;
            m->mtp.pos = h.mtp_pos; m->mtp.have_pend = h.have_pend;
            m->df.pos = h.df_pos;
            if (m->dseen) { m->ndx = h.ndx; m->dn_tot = h.dn_tot; m->dn_new = h.dn_new; }
        } else model_reset(m);
    }
    fclose(f);
    return ok ? 0 : -1;
}

/* ---- snapshots in memory (the server's prefix cache) */
struct ModelSnap { StateHdr h; SIO s; };
ModelSnap *model_snap_take(Model *m) {
    if (m->ink || m->snap_n) return NULL;
    ModelSnap *p = (ModelSnap *)calloc(1, sizeof *p);
    state_hdr(m, &p->h, 0);
    if (state_io(m, &p->s, 1, &p->h)) { free(p->s.buf); free(p); return NULL; }
    return p;
}
int model_snap_restore(Model *m, const ModelSnap *p) {
    StateHdr want;
    state_hdr(m, &want, 0);
    if (m->ink || memcmp(&p->h, &want, offsetof(StateHdr, pos)) || p->h.pos <= 0 || p->h.pos >= m->ctx) return -1;
    model_reset(m);
    SIO io = p->s; io.rd = 0;
    if (state_io(m, &io, 0, &p->h)) { model_reset(m); return -1; }
    const StateHdr *h = &p->h;
    m->pos = h->pos; m->snap_n = 0;
    m->mtp.pos = h->mtp_pos; m->mtp.have_pend = h->have_pend;
    m->df.pos = h->df_pos;
    if (m->dseen) { m->ndx = h->ndx; m->dn_tot = h->dn_tot; m->dn_new = h->dn_new; }
    if (m->gpu) gpu_state_done(m->gpu);
    return 0;
}
int model_snap_pos(const ModelSnap *p) { return p->h.pos; }
size_t model_snap_bytes(const ModelSnap *p) { return p->s.n; }
void model_snap_free(ModelSnap *p) { if (p) { free(p->s.buf); free(p); } }
int model_truncatable(const Model *m) {
    if (m->ink || m->ple.ring || m->mtp.on || m->df.on) return 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) if (!m->layers[l].full || m->layers[l].has_idx) return 0;
    return 1;
}
int model_history(const Model *m, int *out, int cap) {
    int n = m->pos < cap ? m->pos : cap;
    if (n > 0) memcpy(out, m->hist, sizeof(int) * (size_t)n);
    return n;
}
int model_truncate(Model *m, int pos) {
    if (!model_truncatable(m) || pos < 0 || pos > m->pos) return -1;
    m->pos = pos; m->snap_n = 0;
    return 0;
}
int model_file_has_tensor(const char *path, const char *name) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    VkllmHeader h; int found = 0;
    if (fread(&h, sizeof h, 1, f) == 1 && (!memcmp(h.magic, VKLLM_MAGIC, 8) || !memcmp(h.magic, Q4PC_MAGIC, 8)) && h.n_tensors < 100000 &&
        fseek64(f, (long long)h.dir_offset, SEEK_SET) == 0) {
        for (uint32_t i = 0; i < h.n_tensors && !found; i++) {
            VkllmTensor t;
            if (fread(&t, sizeof t, 1, f) != 1) break;
            t.name[sizeof t.name - 1] = 0;
            found = !strcmp(t.name, name);
        }
    }
    fclose(f);
    return found;
}

int model_file_info(const char *path, ModelFileInfo *fi) {
    memset(fi, 0, sizeof *fi);
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    VkllmHeader h; int ok = 0;
    if (fread(&h, sizeof h, 1, f) == 1 && (!memcmp(h.magic, VKLLM_MAGIC, 8) || !memcmp(h.magic, Q4PC_MAGIC, 8)) && h.n_tensors < 100000 &&
        fseek64(f, (long long)h.dir_offset, SEEK_SET) == 0) {
        ok = 1;
        fi->family = h.cfg[C_FAMILY]; fi->layers = h.cfg[C_LAYERS]; fi->experts = h.cfg[C_EXPERTS]; fi->topk = h.cfg[C_TOPK]; fi->hidden = h.cfg[C_HIDDEN];
        for (uint32_t i = 0; i < h.n_tensors; i++) {
            VkllmTensor t;
            if (fread(&t, sizeof t, 1, f) != 1) break;
            t.name[sizeof t.name - 1] = 0;
            if (strstr(t.name, ".mlp.experts.")) fi->expert_bytes += t.nbytes;
            else if (strstr(t.name, ".ple.engram")) fi->engram_bytes += t.nbytes;
            else if (!strncmp(t.name, "visual.", 7)) fi->has_vision = 1;
            else {
                fi->dense_bytes += t.nbytes;
                if (!strncmp(t.name, "layers.", 7)) fi->gpu_dense_bytes += t.nbytes;
            }
            if (!strncmp(t.name, "mtp.", 4)) fi->has_mtp = 1;
            if (!strcmp(t.name, "jev.proj.weight")) fi->has_jev = 1;
        }
    }
    fclose(f);
    fi->file_bytes = file_size_utf8(path);
    return ok;
}

/* ------------------------------------------------------------------ loading */
static void load_hc(Model *m, HyperConn *hc, const char *prefix, int with_inj) {
    char n[160];
    snprintf(n, sizeof n, "%s.hc_norm.weight", prefix); hc->norm = get_f32(m, n);
    snprintf(n, sizeof n, "%s.input_mix_weight_down.weight", prefix); hc->down = get_mat(m, n, 1);
    snprintf(n, sizeof n, "%s.input_mix_weight_up.weight", prefix); hc->up = get_mat(m, n, 1);
    if (with_inj) { snprintf(n, sizeof n, "%s.block_inject_weight.weight", prefix); hc->inj = get_mat(m, n, 1); }
}
static void load_layer(Model *m, Layer *L, const char *pre, int full) {
    char n[200];
    L->full = full != 0; L->window = full == 2 ? m->c[C_WINDOW] : 0;
    L->idx = -1; L->kv_src = -1; L->hd = m->c[C_HEAD_DIM]; L->nkv = m->c[C_KV_HEADS]; L->rot = m->c[C_ROT_DIM];
#define M(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_mat(m, n, 1)
#define F(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_f32(m, n)
#define FO(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = find_tensor(m, n) ? get_f32(m, n) : NULL   /* optional */
    if (m->HCn > 1) {
        snprintf(n, sizeof n, "%sattn_hyper_connection", pre); load_hc(m, &L->attn_hc, n, 1);
        snprintf(n, sizeof n, "%smlp_hyper_connection", pre); load_hc(m, &L->mlp_hc, n, 1);
    } else {
        F(in_norm, "input_layernorm.weight"); F(post_norm, "post_attention_layernorm.weight");
    }
    if (full) {
        M(q, "self_attn.q_proj.weight"); M(o, "self_attn.o_proj.weight");
        if (m->gemma) { snprintf(n, sizeof n, "%sself_attn.k_proj.weight", pre); L->k = get_mat(m, n, 0); snprintf(n, sizeof n, "%sself_attn.v_proj.weight", pre); L->v = get_mat(m, n, 0); }   /* none in layers that share KV; no v_proj with keys = values */
        else { M(k, "self_attn.k_proj.weight"); M(v, "self_attn.v_proj.weight"); }
        FO(q_b, "self_attn.q_proj.bias"); FO(k_b, "self_attn.k_proj.bias"); FO(v_b, "self_attn.v_proj.bias"); FO(o_b, "self_attn.o_proj.bias");
        snprintf(n, sizeof n, "%sself_attn.q_norm.weight", pre);
        if (find_tensor(m, n)) { F(q_norm, "self_attn.q_norm.weight"); FO(k_norm, "self_attn.k_norm.weight"); }   /* MiniCPM5 has none; Gemma 4's sharing layers have no k_norm */
        snprintf(n, sizeof n, "%sself_attn.indexer.index_qk_proj.weight", pre);
        L->has_idx = m->c[C_IDX_HEADS] > 0 && find_tensor(m, n) != NULL;
        if (L->has_idx) {
            M(idx_qk, "self_attn.indexer.index_qk_proj.weight");
            F(idx_qn, "self_attn.indexer.q_layernorm.weight"); F(idx_kn, "self_attn.indexer.k_layernorm.weight");
        }
    } else {
        M(qkv, "linear_attn.in_proj_qkv.weight"); M(z, "linear_attn.in_proj_z.weight");
        M(b, "linear_attn.in_proj_b.weight"); M(a, "linear_attn.in_proj_a.weight");
        M(out, "linear_attn.out_proj.weight");
        F(conv_w, "linear_attn.conv1d.weight"); F(A_log, "linear_attn.A_log");
        F(dt_bias, "linear_attn.dt_bias"); F(gnorm, "linear_attn.norm.weight");
    }
    snprintf(n, sizeof n, "%smlp.gate.weight", pre);
    L->moe = m->c[C_EXPERTS] > 0 && find_tensor(m, n) != NULL;   /* MiniCPM5: the first layer is dense */
    if (L->moe) {
        M(router, "mlp.gate.weight");
        snprintf(n, sizeof n, "%smlp.shared_expert_gate.weight", pre); L->shared_gate = get_mat(m, n, 0);
        snprintf(n, sizeof n, "%smlp.gate.e_score_correction_bias", pre);
        L->router_bias = find_tensor(m, n) ? get_f32(m, n) : NULL;
        M(sh_gate, "mlp.shared_expert.gate_proj.weight"); M(sh_up, "mlp.shared_expert.up_proj.weight");
        M(sh_down, "mlp.shared_expert.down_proj.weight");
        M(ex_gate_up, "mlp.experts.gate_up_proj"); M(ex_down, "mlp.experts.down_proj");
    } else {
        M(mlp_gate, "mlp.gate_proj.weight"); M(mlp_up, "mlp.up_proj.weight"); M(mlp_down, "mlp.down_proj.weight");
        FO(gate_b, "mlp.gate_proj.bias"); FO(up_b, "mlp.up_proj.bias"); FO(down_b, "mlp.down_proj.bias");
        L->inter = (int)L->mlp_gate.rows;
    }
    if (m->gemma) {
        FO(pa_norm, "post_attn_out_norm.weight"); FO(pf_norm, "post_ffn_out_norm.weight");
        snprintf(n, sizeof n, "%slayer_scalar", pre);
        L->scalar = find_tensor(m, n) ? get_f32(m, n)[0] : 0.0f;
        if (m->c[C_G_PLE]) { M(ple_gate, "per_layer_input_gate.weight"); M(ple_proj, "per_layer_projection.weight"); F(ple_norm, "post_per_layer_input_norm.weight"); }
    }
#define C(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_mat(m, n, 0)
    C(c_in, "cols.attn_in"); C(c_out, "cols.attn_out"); C(c_gu, "cols.gate_up"); C(c_down, "cols.down");
#undef C
#undef M
#undef F
#undef FO
}
#define AF(n) (float *)aligned_alloc64(sizeof(float) * (size_t)(n))
static void alloc_layer_state(Model *m, Layer *L, int spec) {
    int ctx = m->ctx, nkv = L->nkv;
    L->kv_row = kv_row_bytes(m->kvt, L->hd);
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    if (L->gpu) return;   /* lives in GPU memory */
    if (L->full && L->kv_src >= 0) {   /* Gemma 4: the cache of an earlier layer */
        L->kc = m->layers[L->kv_src].kc; L->vc = m->layers[L->kv_src].vc;
    } else if (L->full) {
        L->kc = (uint8_t *)aligned_alloc64((size_t)ctx * nkv * L->kv_row);
        L->vc = (uint8_t *)aligned_alloc64((size_t)ctx * nkv * L->kv_row);
        if (L->has_idx) {
            L->idx_raw = AF((size_t)idx_slots(m) * id);
            L->idx_comp = AF((size_t)(ctx / ratio + 1) * id);
        }
    } else {
        L->conv_ring = AF((size_t)conv_slots(m) * CD);
        L->S = AF((size_t)nv * dk * dv);
        if (spec) L->S_snap = AF((size_t)m->spec_cap * nv * dk * dv);
    }
}

/* The key/value cache format. Auto: the most precise one whose cache stays under 30% of the GPU memory the planner may use (25% of the
   free RAM without a GPU), so a long context does not push the dense weights and the hot-expert cache out of VRAM. gpu: the opened GPU or NULL. */
static void kv_pick(Model *m, const ModelOptions *opt, const Gpu *gpu) {
    int nfull = 0, hd = m->c[C_HEAD_DIM], bad = 0;
    double elems[3] = {0, 0, 0};   /* bytes of the cache at full context for f16 / q8 / q4 */
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const Layer *L = &m->layers[l];
        if (!L->full) continue;
        nfull++;
        if (L->hd % 64) bad = 1;
        if (L->kv_src >= 0) continue;   /* shares the cache of an earlier layer */
        for (int t = 0; t < 3; t++) elems[t] += 2.0 * L->nkv * (double)m->ctx * kv_row_bytes(t, L->hd);
    }
    m->kvt = KV_F16; m->kv_auto = 0;
    if (m->ink || !nfull || bad) {
        m->kv_row = kv_row_bytes(KV_F16, hd);
        for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(KV_F16, m->layers[l].hd);
        m->kv_gb = m->ink ? 0 : elems[0] / 1e9; m->kv_f16_gb = m->kv_gb;
        if (opt->kv_type > 0) fprintf(stderr, "note: kv_type %s is not available for this model (%s); using f16\n", opt->kv_type == 1 ? "q8" : "q4",
                                      m->ink ? "Inkling-2" : bad ? "head size not a multiple of 64" : "no attention layers");
        return;
    }
    double gb[3];
    for (int t = 0; t < 3; t++) gb[t] = elems[t] / 1e9;
    if (opt->kv_type >= 0) m->kvt = opt->kv_type > 2 ? 2 : opt->kv_type;
    else {
        uint64_t usable = gpu ? gpu_usable_bytes(gpu) : 0;
        double limit = usable ? 0.30 * (double)usable : 0.25 * (double)(sys_ram_avail() ? sys_ram_avail() : sys_ram_total() / 2);
        m->kv_auto = 1;
        m->kvt = limit <= 0 || gb[0] * 1e9 <= limit ? KV_F16 : gb[1] * 1e9 <= limit ? KV_Q8 : KV_Q4;
    }
    m->kv_row = kv_row_bytes(m->kvt, hd); m->kv_gb = gb[m->kvt]; m->kv_f16_gb = gb[0];
    for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(m->kvt, m->layers[l].hd);
}

Model *model_load(const char *path, const ModelOptions *opt) {
    Model *m = (Model *)calloc(1, sizeof(Model));
    if (map_file(path, &m->mf)) { fprintf(stderr, "error: cannot open model file '%s'\n", path); free(m); return NULL; }
    const VkllmHeader *hdr = (const VkllmHeader *)m->mf.base;
    if (m->mf.size < sizeof(VkllmHeader) || (memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) || hdr->version < 1 || hdr->version > VKLLM_VERSION) {
        fprintf(stderr, "error: '%s' is not a vkllm model file (run tools/convert.py first)\n", path); exit(1);
    }
    memcpy(m->c, hdr->cfg, sizeof(int) * C_COUNT);
    m->eps = hdr->rms_eps; m->theta = hdr->rope_theta;
    m->gemma = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 2) != 0;   /* Gemma 4 (text) */
    m->dir = (const VkllmTensor *)(m->mf.base + hdr->dir_offset); m->ndir = (int)hdr->n_tensors;
    if (tok_load(&m->tok, m->mf.base + hdr->tok_offset, hdr->tok_size)) { fprintf(stderr, "error: bad tokenizer\n"); exit(1); }

    m->HCn = m->c[C_HC] > 1 ? m->c[C_HC] : 1;
    int D = m->c[C_HIDDEN], HC = m->HCn, NL = m->c[C_LAYERS];
    m->W = HC * D;
    int W = m->W;
    if (NL > MAX_LAYERS) { fprintf(stderr, "error: too many layers\n"); exit(1); }
    m->embed = get_mat(m, "embed_tokens.weight", 1);
    m->lm_head = get_mat(m, "lm_head.weight", 0);
    if (!m->lm_head.data) m->lm_head = m->embed;   /* tied embeddings (small models) */
    if (HC > 1) load_hc(m, &m->final_hc, "hyper_connection_mixer", 0);
    else m->final_norm = get_f32(m, "norm.weight");
    char n[200];
    m->jev_n = m->c[C_JEV_SLOTS];
    if (m->jev_n > 0) {   /* JEV decision head (see model_jev_slots) */
        QMat w = get_mat(m, "jev.proj.weight", 1), r = get_mat(m, "jev.slot_ranges", 1);
        if (m->jev_n > JEV_MAX_SLOTS || w.type != WT_F32 || w.rows != m->jev_n || w.cols != D || r.rows != JEV_KINDS) {
            fprintf(stderr, "error: bad JEV decision head in the model file\n"); exit(1);
        }
        m->jev_W = (const float *)w.data; m->jev_b = get_f32(m, "jev.proj.bias"); m->jev_T = get_f32(m, "jev.temperature");
        m->jev_rg = (const int64_t *)r.data;
        for (int k = 0; k < JEV_KINDS; k++)
            if (m->jev_rg[2 * k] < 0 || m->jev_rg[2 * k] >= m->jev_rg[2 * k + 1] || m->jev_rg[2 * k + 1] > m->jev_n) { fprintf(stderr, "error: bad JEV slot ranges\n"); exit(1); }
        m->jev_cap = m->c[C_JEV_SOFTCAP] / 10000.0f;
    }
    if (m->c[C_FAMILY] == FAMILY_INKLING2) ink_load(m);
    else
    for (int l = 0; l < NL; l++) {
        snprintf(n, sizeof n, "layers.%d.", l);
        load_layer(m, &m->layers[l], n, hdr->layer_types[l]);
        m->layers[l].idx = l;
    }
    m->qgate = 1; m->attn_mul = 1.0f;
    {   /* the chat template's default system prompt, one byte per element of an i64 tensor */
        const VkllmTensor *cs = find_tensor(m, "chat.default_system");
        if (cs && cs->nbytes >= 8 && cs->nbytes < (1u << 20)) {
            const int64_t *v = (const int64_t *)(m->mf.base + cs->offset);
            size_t n = (size_t)(cs->nbytes / 8);
            m->chat_system = (char *)malloc(n + 1);
            for (size_t i = 0; i < n; i++) m->chat_system[i] = (char)v[i];
            m->chat_system[n] = 0;
        }
    }
    /* largest sizes of any layer (buffers); Gemma 4: every layer's own head size, KV heads and the layers that share a cache */
    m->hdm = m->c[C_HEAD_DIM]; m->nkvm = m->c[C_KV_HEADS]; m->imax = m->c[C_INTER];
    if (m->gemma) {
        int nh = m->c[C_HEADS], first_shared = NL - m->c[C_G_KVSHARE];
        m->qgate = 0; m->embed_scale = sqrtf((float)D); m->gelu = 1;
        m->softcap = m->c[C_G_SOFTCAP] / 1000.0f;
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (!L->full) { fprintf(stderr, "error: bad layer types in the Gemma 4 file\n"); exit(1); }
            if (l >= first_shared && m->c[C_G_KVSHARE] > 0) {   /* the checkpoints still carry k / v weights for the layers that share (transformers ignores them) */
                memset(&L->k, 0, sizeof L->k); memset(&L->v, 0, sizeof L->v); L->k_norm = NULL;
            }
            L->hd = (int)(L->q.rows / nh); L->rot = L->hd; L->scale = 1.0f; L->vnorm = 1;
            L->k_eq_v = L->k.data && !L->v.data;
            if (L->k.data) L->nkv = (int)(L->k.rows / L->hd);
            else if (l >= first_shared) {   /* shares the cache of the last earlier layer of its kind that has one */
                for (int p = first_shared - 1; p >= 0; p--)
                    if ((m->layers[p].window > 0) == (L->window > 0) && m->layers[p].k.data) { L->kv_src = p; L->nkv = m->layers[p].nkv; break; }
                if (L->kv_src < 0) { fprintf(stderr, "error: Gemma 4 layer %d has no key projection and nothing to share\n", l); exit(1); }
            } else { fprintf(stderr, "error: Gemma 4 layer %d has no key projection\n", l); exit(1); }
        }
        m->gple_dim = m->c[C_G_PLE];
        if (m->gple_dim) {
            m->gple_embed = get_mat(m, "embed_tokens_per_layer.weight", 1);
            m->gple_proj = get_mat(m, "per_layer_model_projection.weight", 1);
            m->gple_norm = get_f32(m, "per_layer_projection_norm.weight");
            if (m->gple_embed.cols != (int64_t)NL * m->gple_dim || m->gple_proj.rows != (int64_t)NL * m->gple_dim) { fprintf(stderr, "error: bad per-layer embeddings in the model file\n"); exit(1); }
        }
    }
    for (int l = 0; l < NL && !m->ink; l++) {
        const Layer *L = &m->layers[l];
        if (L->full && L->hd > m->hdm) m->hdm = L->hd;
        if (L->full && L->nkv > m->nkvm) m->nkvm = L->nkv;
        if (!L->moe && L->inter > m->imax) m->imax = L->inter;
    }
    if (!m->ink && !m->gemma)   /* is there an output gate in q_proj? (Qwen3.5 / Qwen4 / MiniCPM5-MoE yes; Llama no) */
        for (int l = 0; l < NL; l++) {
            const Layer *L0 = &m->layers[l];
            if (!L0->full) continue;
            int64_t qr = L0->q.rows, per = (int64_t)m->c[C_HEADS] * m->c[C_HEAD_DIM];
            if (qr == per) m->qgate = 0;
            else if (qr != 2 * per) { fprintf(stderr, "error: q_proj has %lld rows; expected %lld or %lld\n", (long long)qr, (long long)per, (long long)(2 * per)); exit(1); }
            break;
        }
    int pl = m->c[C_PLE_LAYER];
    if (pl >= 0) {
        Ple *P = &m->ple;
        snprintf(n, sizeof n, "layers.%d.ple.key_proj.weight", pl); P->key = get_mat(m, n, 1);
        snprintf(n, sizeof n, "layers.%d.ple.value_proj.weight", pl); P->value = get_mat(m, n, 1);
        snprintf(n, sizeof n, "layers.%d.ple.norm_key.weight", pl); P->norm_key = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.norm_query.weight", pl); P->norm_query = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.norm_conv.weight", pl); P->norm_conv = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.conv1d.weight", pl); P->conv_w = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.engram.weight", pl); P->table = get_mat(m, n, 1);
        P->table_file_off = (uint64_t)(P->table.data - m->mf.base);
        P->n_heads = (m->c[C_NGRAM] - 1) * m->c[C_HEADS_PER_NGRAM];
        P->head_dim = m->c[C_PLE_DIM] / P->n_heads;
        if (P->n_heads > 64 || m->c[C_NGRAM] > 8 || P->table.cols != P->head_dim) { fprintf(stderr, "error: bad n-gram config\n"); exit(1); }
        QMat t;
        snprintf(n, sizeof n, "layers.%d.ple.layer_multipliers", pl); t = get_mat(m, n, 1);
        memcpy(P->mult, t.data, sizeof(int64_t) * m->c[C_NGRAM]);
        snprintf(n, sizeof n, "layers.%d.ple.head_vocab_sizes", pl); t = get_mat(m, n, 1);
        memcpy(P->head_size, t.data, sizeof(int64_t) * P->n_heads);
        snprintf(n, sizeof n, "layers.%d.ple.head_offsets", pl); t = get_mat(m, n, 1);
        memcpy(P->head_off, t.data, sizeof(int64_t) * P->n_heads);
        P->nslot = (m->c[C_PLE_CONV_K] - 1) * m->c[C_NGRAM] + RING_EXTRA;
        P->ring = AF((size_t)P->nslot * W);
        m->engram_direct = opt->engram_direct;
        if (raw_open(&m->raw, path, opt->engram_direct)) m->engram_direct = 0;
    }
    /* multi-token prediction layer */
    Mtp *P = &m->mtp;
    P->present = m->c[C_MTP_LAYERS] > 0 && find_tensor(m, "mtp.pre_fc_norm_embedding.weight") != NULL;
    P->on = P->present && opt->mtp;
    if (P->on) {
        P->hc = HC > 1;
        P->HW = P->hc ? W : D;
        P->enorm = get_f32(m, "mtp.pre_fc_norm_embedding.weight");
        P->hnorm = get_f32(m, "mtp.pre_fc_norm_hidden.weight");
        if (P->hc) {
            P->e_proj = get_mat(m, "mtp.fc_embedding.weight", 1);
            P->h_proj = get_mat(m, "mtp.fc_hidden.weight", 1);
            load_hc(m, &P->mixer, "mtp.hyper_connection_mixer", 0);
        } else {
            P->fc = get_mat(m, "mtp.fc.weight", 1);
            P->norm = get_f32(m, "mtp.norm.weight");
        }
        load_layer(m, &P->L, "mtp.layers.0.", 1);
    }

    /* runtime buffers */
    m->ctx = opt->ctx_len; m->nthreads = pool_size();
    m->spec_cap = opt->spec_max > 0 ? opt->spec_max : 4;
    if (m->spec_cap > SPEC_MAX) m->spec_cap = SPEC_MAX;
    m->B = opt->batch > 0 ? opt->batch : 1;
    if (m->B < SPEC_MAX + 1) m->B = SPEC_MAX + 1;
    if (m->ink && opt->gpu_layers != 0 && m->B < 512) m->B = 512;   /* Inkling-2 on the GPU: the experts of a chunk run on the CPU in one pass per expert, so bigger chunks are faster (128: 43 tok/s, 512: 54, 1024: 62) */
    if (!m->ink && m->c[C_EXPERTS] > 0 && opt->gpu_layers != 0 && opt->moe_prefill_gpu && m->B < 512) m->B = 512;   /* grouped expert prefill: more rows per expert per chunk */
    m->Bcap = m->B + 1;
    int B = m->Bcap, ctx = m->ctx;
    int nh = m->c[C_HEADS], nkv = m->nkvm, hd = m->hdm;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv, E = m->c[C_EXPERTS] > 0 ? m->c[C_EXPERTS] : 1, K = m->c[C_TOPK];
    int MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER], IM = MI > SI ? MI : SI, DI = m->imax;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO] > 0 ? m->c[C_IDX_RATIO] : 1, budget = m->c[C_IDX_BUDGET];
    int PD = m->c[C_PLE_DIM], R = m->c[C_HC_RANK] > 0 ? m->c[C_HC_RANK] : 1;
    if (dk > 512 || dv > 512) { fprintf(stderr, "error: head too large\n"); exit(1); }
    if (m->c[C_EXPERTS] <= 0) K = 0;
    size_t qmax = (size_t)W * 2;
    size_t cand[] = {(size_t)(K + 1) * D, (size_t)PD, (size_t)VD, (size_t)nh * hd, (size_t)CD, (size_t)(K + 1) * IM, (size_t)DI};
    for (int i = 0; i < 7; i++) if (cand[i] > qmax) qmax = cand[i];
    size_t wide = (size_t)(2 * DI > 2 * (K + 1) * IM ? 2 * DI : 2 * (K + 1) * IM);
    m->H = AF(B * W); m->normed = AF(B * W); m->mid = AF(B * R); m->upb = AF(B * W);
    m->X = AF(B * D); m->Y = AF(B * D); m->inj = AF(B * HC); m->injraw = AF(B * HC);
    m->tmp = AF(4 * (W > 4096 ? W : 4096));
    m->qa = (int8_t *)aligned_alloc64((size_t)B * qmax); m->qad = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->qb = (int8_t *)aligned_alloc64((size_t)B * qmax); m->qbd = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->QKV = AF(B * CD); m->Z = AF(B * VD); m->BA = AF(B * 2 * nv); m->CORE = AF(B * VD);
    m->QP = AF(B * nh * hd * 2); m->KP = AF(B * nkv * hd); m->VP = AF(B * nkv * hd);
    m->IDX = AF(B * (ih + 1) * (id > 0 ? id : 1)); m->QH = AF(B * nh * hd); m->IQ = AF(B * (ih > 0 ? ih : 1) * (id > 0 ? id : 1)); m->AO = AF(B * nh * hd);
    m->sel = (int *)aligned_alloc64(sizeof(int) * (size_t)B * (budget + ratio + 1)); m->nsel = (int *)aligned_alloc64(sizeof(int) * B);
    m->tscore = AF((size_t)m->nthreads * ctx * 2);
    m->RL = AF(B * E); m->SG = AF(B); m->Xs = AF((size_t)B * ((K + 1) * D > W ? (K + 1) * D : W));
    m->GU = AF((size_t)B * wide); m->Hs = AF((size_t)B * (wide / 2)); m->DS = AF((size_t)B * (K + 1) * D);
    m->slot_tok = (int *)aligned_alloc64(sizeof(int) * B * (K + 1)); m->slot_w = AF(B * (K + 1));
    m->ex_count = (int *)aligned_alloc64(sizeof(int) * E); m->ex_start = (int *)aligned_alloc64(sizeof(int) * E);
    m->topi = (int *)aligned_alloc64(sizeof(int) * B * (K + 1)); m->topw = AF(B * (K + 1));
    m->E = AF(B * (PD > 0 ? PD : 1)); m->KB = AF(B * W); m->VB = AF(B * D); m->GV = AF(W);
    m->hidrows = AF((size_t)B * W); m->cat2 = AF((size_t)B * (2 * D > W ? 2 * D : W));
    m->iobuf = (uint8_t *)aligned_alloc4k((size_t)m->nthreads * 65536);
    m->hist = (int *)aligned_alloc64(sizeof(int) * (ctx + 1));
    if (m->gple_dim) {   /* Gemma 4 E-models: per-layer inputs of a chunk, their projection, and a scratch row */
        size_t PW = (size_t)NL * m->gple_dim;
        m->PLI = AF((size_t)B * PW); m->PLP = AF((size_t)B * PW); m->PG = AF(PW > (size_t)B * m->gple_dim ? PW : (size_t)B * m->gple_dim);
    }
    m->lastx = AF((size_t)(SPEC_MAX + 1) * D);
    if (opt->skip_inputs > 0 && model_has_columns(m)) {   /* input skipping buffers */
        int64_t imax = 0, omax = 0;
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            const QMat *cm[4] = {&m->layers[l].c_in, &m->layers[l].c_out, &m->layers[l].c_gu, &m->layers[l].c_down};
            for (int i = 0; i < 4; i++) if (cm[i]->data) {
                if (cm[i]->rows > imax) imax = cm[i]->rows;
                if (cm[i]->cols > omax) omax = cm[i]->cols;
                if (cm[i]->cols % QBLOCK) { fprintf(stderr, "error: bad column copy in the model file\n"); exit(1); }
            }
        }
        m->skip = opt->skip_inputs > 1 ? 1 : opt->skip_inputs;
        m->skip_min = opt->skip_all ? 0.0f : 0.2f;
        m->sk_cs = (int)imax;
        m->sk_idx = (int *)aligned_alloc64(sizeof(int) * (size_t)imax);
        m->sk_c = AF((size_t)(SPEC_MAX + 1) * imax); m->sk_abs = AF(imax);
        m->sk_y = AF((size_t)(SPEC_MAX + 1) * omax);
        m->sk_ps = (size_t)(SPEC_MAX + 1) * omax;
        m->sk_part = AF(m->sk_ps * m->nthreads);
    }
    m->rp = (int *)aligned_alloc64(sizeof(int) * 3 * (ctx + 1));
    m->nrp = (int *)aligned_alloc64(sizeof(int) * (ctx + 1));
    m->inv_freq = AF(m->c[C_ROT_DIM] / 2 + 1);
    for (int i = 0; i < m->c[C_ROT_DIM] / 2; i++)
        m->inv_freq[i] = (float)(1.0 / pow((double)m->theta, (2.0 * i) / (double)m->c[C_ROT_DIM]));
    {   /* "rope.inv_freq": the converter's own table (Llama-3 / linear / YaRN scaling); its last value is the attention-score multiplier */
        const VkllmTensor *rt = find_tensor(m, "rope.inv_freq");
        int half = m->c[C_ROT_DIM] / 2;
        if (rt) {
            if (rt->nbytes != sizeof(float) * (size_t)(half + 1)) { fprintf(stderr, "error: bad rope.inv_freq in the model file\n"); exit(1); }
            const float *f = get_f32(m, "rope.inv_freq");
            memcpy(m->inv_freq, f, sizeof(float) * (size_t)half);
            m->attn_mul = f[half] > 0 ? f[half] : 1.0f;
        }
        /* length-dependent types: the table for the configured context (transformers recomputes it from the length of each forward pass) */
        const VkllmTensor *dyn = find_tensor(m, "rope.dyn"), *lng = find_tensor(m, "rope.long");
        int rot = m->c[C_ROT_DIM];
        if (dyn && dyn->nbytes == 8) {   /* NTK-aware: base * (factor * len / max - (factor - 1)) ^ (dim / (dim - 2)) once len > max */
            const float *f = get_f32(m, "rope.dyn");
            if ((float)m->ctx > f[1]) {
                double base = m->theta * pow((double)f[0] * m->ctx / f[1] - (f[0] - 1.0), (double)rot / (rot - 2.0));
                for (int i = 0; i < half; i++) m->inv_freq[i] = (float)(1.0 / pow(base, (2.0 * i) / rot));
            }
        }
        if (lng && lng->nbytes == sizeof(float) * (size_t)(2 + 2 * half)) {   /* longrope: the long factors past the original window */
            const float *f = get_f32(m, "rope.long");
            const float *ext = (float)m->ctx > f[0] ? f + 2 + half : f + 2;
            for (int i = 0; i < half; i++) m->inv_freq[i] = (float)(1.0 / ((double)ext[i] * pow((double)m->theta, (2.0 * i) / rot)));
            m->attn_mul = f[1] > 0 ? f[1] : 1.0f;
        }
    }
    if (m->gemma) {   /* the global layers' RoPE table */
        const VkllmTensor *rg = find_tensor(m, "rope.inv_freq_g");
        if (!rg) { fprintf(stderr, "error: rope.inv_freq_g is missing in the Gemma 4 file\n"); exit(1); }
        m->inv_freq_g = get_f32(m, "rope.inv_freq_g");
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (!L->window && rg->nbytes != sizeof(float) * (size_t)(L->hd / 2)) { fprintf(stderr, "error: bad rope.inv_freq_g in the model file\n"); exit(1); }
            L->inv = L->window ? NULL : m->inv_freq_g;
        }
    }
    /* GPU offload */
    m->gpu_first = m->gpu_last = 0;
    if (opt->draft_model && opt->draft_model[0]) df_load(m, opt->draft_model);   /* before the GPU plan: undo snapshots */
    m->copy_max = opt->copy_max > 0 ? opt->copy_max : 16;
    if (m->copy_max > SPEC_MAX) m->copy_max = SPEC_MAX;
    m->copy_strong = opt->copy_strong ? opt->copy_strong : 8;
    m->copy_cap = m->copy_max;
    if (m->df.present && opt->copy_ahead && m->spec_cap < m->copy_max) m->spec_cap = m->copy_max;   /* room for a copy block */
    int df_gpu_want = m->df.present && opt->draft_gpu_layers != 0 && !m->ink;
    if (opt->gpu_layers != 0 && m->ink) {   /* Inkling-2: all 48 layer visits on the GPU (gpu_ink_setup) */
        m->gpu = gpu_open(opt->gpu_device);
        prof_gpu = m->gpu;
        if (m->gpu) {
            if (gpu_ink_setup(m->gpu, m, opt->gpu_expert_cache) == 0) {
                m->ink->gpu_on = 1; m->gpu_first = 0; m->gpu_last = NL;
                for (int l = 0; l < NL; l++) m->layers[l].gpu = 1;
            } else { gpu_close(m->gpu); m->gpu = NULL; prof_gpu = NULL; }
        }
    } else if (opt->gpu_layers != 0 || df_gpu_want) {
        m->gpu = gpu_open(opt->gpu_device);
        prof_gpu = m->gpu;
        if (m->gpu && df_gpu_want) gpu_df_want(m->gpu, m, opt->draft_gpu_layers > 0);
        if (m->gpu && opt->gpu_layers != 0) {
            gpu_moe_options(m->gpu, opt->moe_prefill_gpu, opt->prompt_refill, opt->kv_initial);
            gpu_moe_min(m->gpu, opt->moe_prefill_min);
            kv_pick(m, opt, m->gpu);   /* before the plan: the caches of the full-attention layers are part of what it fits into VRAM */
            int n_gpu = gpu_plan(m->gpu, m, opt->gpu_layers, opt->gpu_experts, opt->gpu_expert_cache);
            if (n_gpu > 0) { m->gpu_first = NL - n_gpu; m->gpu_last = NL; }
            for (int l = m->gpu_first; m->gemma && l < m->gpu_last; l++)   /* a layer on the GPU shares the cache of a layer on the GPU */
                if (m->layers[l].kv_src >= 0 && m->layers[l].kv_src < m->gpu_first) { m->gpu_first = m->layers[l].kv_src; l = m->gpu_first; }
            for (int l = m->gpu_first; l < m->gpu_last; l++) m->layers[l].gpu = 1;
        }
    }
    if (!m->kv_row) kv_pick(m, opt, NULL);   /* no GPU (or Inkling-2): the cache lives in RAM */
    if (opt->control_vector && opt->control_vector[0]) cvec_load(m, opt);
    for (int l = 0; l < NL; l++) {
        m->layers[l].rp = m->rp;
        if (!m->ink) alloc_layer_state(m, &m->layers[l], P->on || m->df.on);
    }
    if (m->ink) ink_alloc(m);
    if (m->gpu && !m->ink && m->gpu_last > m->gpu_first && gpu_upload(m->gpu, m, m->gpu_first, m->gpu_last)) {
        fprintf(stderr, "warning: GPU setup failed, running on the CPU only\n");
        for (int l = m->gpu_first; l < m->gpu_last; l++) { m->layers[l].gpu = 0; m->layers[l].gpu_experts = 0; alloc_layer_state(m, &m->layers[l], P->on || m->df.on); }
        m->gpu_first = m->gpu_last = 0;
    }
    if (m->gpu && df_gpu_want && gpu_df_setup(m->gpu, m) == 0) m->df_gpu = 1;
    if (m->gpu && opt->gpu_head != 0 && !m->ink && m->gpu_last == NL && m->gpu_first < NL && gpu_head_setup(m->gpu, m, 1) == 0) m->head_gpu = 1;
    if (m->gpu) gpu_set_replay(m->gpu, opt->gpu_replay);
    if (m->gpu && !m->df_gpu && opt->gpu_layers == 0 && !m->ink) { gpu_close(m->gpu); m->gpu = NULL; prof_gpu = NULL; }   /* opened only for the draft */
    if (P->on) {
        P->rp = (int *)aligned_alloc64(sizeof(int) * 3 * (ctx + 1));
        P->L.rp = P->rp;
        alloc_layer_state(m, &P->L, 0);
        P->pend = AF(W); P->spec_hid = AF((size_t)(SPEC_MAX + 1) * W); P->chain = AF(D);
        P->logits = AF(m->c[C_VOCAB]);
    }
    m->draft_v = opt->draft_words > 0 && opt->draft_words < m->c[C_VOCAB] ? opt->draft_words : m->c[C_VOCAB];
    m->d_strict = opt->draft_strict;
    m->copy_on = opt->copy_ahead;
    if (opt->fast_scores) build_head2(m, opt->fast_scores == 2);
    if (opt->preload) {
        /* everything except the Engram table, which stays on the SSD */
        uint64_t eoff = m->ple.table.data ? m->ple.table_file_off : 0, esz = m->ple.table.data ? m->ple.table.row_bytes * m->ple.table.rows : 0;
        if (esz) { prefetch_range(m->mf.base, eoff); prefetch_range(m->mf.base + eoff + esz, m->mf.size - eoff - esz); }
        else prefetch_range(m->mf.base, m->mf.size);
    }
    model_reset(m);
    return m;
}
#undef AF

void model_free(Model *m) {
    if (!m) return;
    if (m->gpu) gpu_close(m->gpu);
    raw_close(&m->raw);
    tok_free(&m->tok);
    unmap_file(&m->mf);
    if (m->df.present) unmap_file(&m->df.mf);
    aligned_free((void *)m->head2.data); free(m->cand); free(m->candv); free(m->ncand); free(m->mcand); free(m->mcandv); free(m->hsel); free(m->cthr); free(m->dseen); free(m->dx);
    /* other buffers are released by the OS at exit */
    free(m);
}

int model_pos(const Model *m) { return m->pos; }
int model_gpu_layers(const Model *m) { return m->gpu_last - m->gpu_first; }
int model_kv_type(const Model *m) { return m->kvt; }
const char *model_chat_system(const Model *m) { return m->chat_system; }
int model_ctx(const Model *m) { return m->ctx; }
int model_vocab(const Model *m) { return m->c[C_VOCAB]; }
int model_cfg(const Model *m, int key) { return key >= 0 && key < C_COUNT ? m->c[key] : 0; }
const Tokenizer *model_tokenizer(const Model *m) { return &m->tok; }
const uint8_t *model_file_base(const Model *m) { return m->mf.base; }

static const char *tname(int t) { return t == WT_F32 ? "f32" : t == WT_Q8 ? "q8" : t == WT_Q4 ? "q4" : t == WT_IQ4NL ? "iq4_nl" : t == WT_Q3 ? "q3" : t == WT_Q2A ? "q2" : "?"; }
void model_print_info(const Model *m) {
    int nfull = 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) nfull += m->layers[l].full;
    if (m->ink) ink_print_info(m);
    else {
    fprintf(stderr, "model: %d layers (%d DeltaNet + %d attention), hidden %d", m->c[C_LAYERS], m->c[C_LAYERS] - nfull, nfull, m->c[C_HIDDEN]);
    if (m->HCn > 1) fprintf(stderr, " x %d streams", m->HCn);
    if (m->c[C_EXPERTS] > 0) fprintf(stderr, ", %d experts (top %d)", m->c[C_EXPERTS], m->c[C_TOPK]);
    else fprintf(stderr, ", dense MLP %d", m->c[C_INTER]);
    fprintf(stderr, ", vocab %d\n", m->c[C_VOCAB]);
    }
    const Layer *L0 = &m->layers[m->c[C_LAYERS] - 1];   /* the last: MiniCPM5's first layer is dense */
    {   /* experts: the types of the middle layer (a mixed file has other ones at its ends) */
        const Layer *Lm = &m->layers[m->c[C_LAYERS] / 2];
        if (Lm->moe && Lm->ex_gate_up.type != Lm->ex_down.type)
            fprintf(stderr, "weights: experts gate/up %s + down %s, dense %s", tname(Lm->ex_gate_up.type), tname(Lm->ex_down.type), tname(m->lm_head.type));
        else
            fprintf(stderr, "weights: %s %s, dense %s", L0->moe ? "experts" : "mlp", tname(L0->moe ? L0->ex_gate_up.type : L0->mlp_gate.type), tname(m->lm_head.type));
    }
    if (m->ple.table.data)
        fprintf(stderr, ", engram %s (%.1f GB, %s)", tname(m->ple.table.type),
                m->ple.table.row_bytes * (double)m->ple.table.rows / 1e9,
                m->engram_direct ? "read directly from SSD" : "read through OS cache");
    fprintf(stderr, "\nfile: %.1f GB memory-mapped, context %d tokens", m->mf.size / 1e9, m->ctx);
    if (m->kv_gb > 0) {
        static const char *kn[3] = {"f16", "q8", "q4"};
        fprintf(stderr, ", kv: %s %.2f GB", kn[m->kvt], m->kv_gb);
        if (m->kv_auto && m->kvt) fprintf(stderr, " (auto: f16 would take %.2f GB)", m->kv_f16_gb);
    }
    fprintf(stderr, ", %d CPU threads (%s)", m->nthreads, kernels_isa());
    if (m->mtp.on) fprintf(stderr, ", multi-token prediction on");
    if (m->df.on) fprintf(stderr, ", DFlash draft (block %d)", m->df.block);
    if (m->head2.data) fprintf(stderr, ", two-step word scoring on (+%.0f MB)", m->head2.row_bytes * (double)m->head2.rows / 1e6);
    if (m->skip > 0) fprintf(stderr, ", input skipping %.2f", m->skip);
    if (m->cvec_n) fprintf(stderr, ", control vector on %d layers (%s, %.2f)", m->cvec_n, m->cvec_mode == CVEC_ADD ? "add" : "project", m->cvec_scale);
    if (m->gpu_last > m->gpu_first) fprintf(stderr, "\ngpu: %s, layers %d-%d", gpu_name(m->gpu), m->gpu_first, m->gpu_last - 1);
    fprintf(stderr, "\n");
}
