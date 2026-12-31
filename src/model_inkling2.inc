/* Inkling-2-Mini ("inkling2_loop"): CPU forward pass. Included by model.c (it uses the matmul / MoE helpers that are static there).

   The graph (checked against llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp):
   - 24 physical layers; layers [start, end) (the loop core) run "passes" times. Every visit has its own KV cache and
     convolution state (48 of them), the weights are shared.
   - no RoPE: a per-head learned relative-position bias (a table of "extent" distances x nrel values, mixed by a per-token
     per-head vector R) is added to the attention scores; global layers scale q and R by 1 + alpha*log(max(1, (pos+1)/floor)).
     Local layers look back "swa" tokens. Attention sinks: a per-token per-head logit with no value.
   - q, k (per head) and R are clipped to a maximum L2 norm; v is RMS-normalised per head.
   - K, V, the attention output and the FFN output go through a causal depthwise convolution of length 4 with a residual
     (K and V of global layers also have input-dependent taps per head).
   - "block attention residuals": layers do not add to one residual stream. Every "block" layers a new stream starts and the
     layer inputs are softmax mixes over the normalised earlier block inputs and the current state (learned queries).
   - pass > 0 of the loop core: the layer inputs get a message from the previous pass (a mix over its blocks and output)
     through gated controllers: x = x - tanh(forget)*x + tanh(gain)*message.
   - MoE: sigmoid router + bias for the choice, 8 of 128, weights normalised and scaled, SiTU activation, no shared expert.
   - the output is a mix over the blocks, an RMS norm, the output matrix and a soft cap. */
#include "ink.h"

static void ink_rms(float *out, const float *x, int n) {   /* RMS norm without weights */
    float inv = 1.0f / sqrtf(sum_sq(x, n) / (float)n + INK_EPS);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv;
}
static void ink_rmsw(float *out, const float *x, const float *w, int n) {
    float inv = 1.0f / sqrtf(sum_sq(x, n) / (float)n + INK_EPS);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}
/* Y (T rows of W->rows) = W X, several matrices of the same input at once (one quantization, one parallel run) */
static void ink_mm_n(Model *m, const float *X, int T, int cols, const QMat **W, float **Y, int n) {
    MMJob jobs[8]; int quant = 0, sens = lut_is_sensitive(m);
    for (int i = 0; i < n; i++) if (mm_needs_q8_input(m, W[i], T, 0, sens)) quant = 1;
    if (quant) quant_rows(X, T, cols, cols, m->qa, m->qad);
    for (int i = 0; i < n; i++) jobs[i] = job(W[i], T, X, cols, quant ? m->qa : NULL, quant ? m->qad : NULL, Y[i], (int)W[i]->rows);
    mm_run(m, jobs, n);
}
static void ink_mm(Model *m, const QMat *W, const float *X, int T, float *Y) { const QMat *w[1] = {W}; float *y[1] = {Y}; ink_mm_n(m, X, T, W->cols, w, y, 1); }

typedef struct { int T, D, ns, nq; const float *const *st; const float *query; float *out; } InkMixCtx;
static void ink_mix_task(void *v, int t, int th) {
    (void)th; InkMixCtx *c = (InkMixCtx *)v;
    float sc[INK_POOL + 4], inv = 1.0f / sqrtf((float)c->D);
    for (int q = 0; q < c->nq; q++) {
        float mx = -1e30f, sum = 0;
        for (int s = 0; s < c->ns; s++) { sc[s] = dot_f32(c->st[s] + (size_t)t * c->D, c->query + (size_t)q * c->D, c->D) * inv; if (sc[s] > mx) mx = sc[s]; }
        for (int s = 0; s < c->ns; s++) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
        float *o = c->out + ((size_t)t * c->nq + q) * c->D;
        memset(o, 0, sizeof(float) * c->D);
        for (int s = 0; s < c->ns; s++) axpy_f32(o, sc[s] / sum, c->st[s] + (size_t)t * c->D, c->D);
    }
}
/* attention over the depth: out[t][q] = sum_s softmax_s(<state_s[t], query_q> / sqrt(D)) state_s[t]  (states are RMS-normalised) */
static void ink_mix(int T, int D, const float *const *st, int ns, const float *query, int nq, float *out) {
    InkMixCtx c = {T, D, ns, nq, st, query, out};
    pool_run(ink_mix_task, &c, T);
}

/* x = x - tanh(forget) x + tanh(gain) message, gates from the RMS-normalised x and message (in place on x allowed) */
static void ink_control(Model *m, const InkLayer *IL, int c, int T, const float *x, const float *msg, float *out) {
    Ink *k = m->ink; int D = k->D, R = m->c[C_INK_GATE_RANK];
    for (int t = 0; t < T; t++) { ink_rms(k->gin + (size_t)t * 2 * D, x + (size_t)t * D, D); ink_rms(k->gin + (size_t)t * 2 * D + D, msg + (size_t)t * D, D); }
    ink_mm(m, &IL->cdown[c], k->gin, T, k->g64);
    const QMat *w[2] = {&IL->cgain[c], &IL->cforget[c]}; float *y[2] = {k->gain, k->forget};
    ink_mm_n(m, k->g64, T, R, w, y, 2);
    for (size_t i = 0; i < (size_t)T * D; i++) out[i] = x[i] - tanhf(k->forget[i]) * x[i] + tanhf(k->gain[i]) * msg[i];
}

/* causal depthwise convolution of length 4 over time with a residual; dyn: per-head input-dependent taps (T x nheads x 4) */
static void ink_conv(int T, int ch, const float *x, const float *w, const float *dyn, int nheads,
                     float *hist, float *out, float *snap, int snap_n) {
    float sc = 1.0f / sqrtf((float)((dyn ? 2 : 1) * INK_NCV + 1));
    int per = dyn ? ch / nheads : 1;
    for (int c = 0; c < ch; c++) {
        const float *wc = w + (size_t)c * INK_NCV; float *hc = hist + (size_t)c * (INK_NCV - 1);
        float a = hc[0], b = hc[1], d = hc[2];
        for (int t = 0; t < T; t++) {
            float cur = x[(size_t)t * ch + c];
            float acc = wc[0] * a + wc[1] * b + wc[2] * d + wc[3] * cur;
            if (dyn) {
                const float *dt = dyn + (size_t)t * nheads * INK_NCV + (size_t)(c / per) * INK_NCV;
                acc += cur * dt[0] + d * dt[1] + b * dt[2] + a * dt[3];
            }
            out[(size_t)t * ch + c] = (cur + acc) * sc;
            a = b; b = d; d = cur;
            if (snap && t < snap_n) {
                float *sp = snap + ((size_t)t * ch + c) * (INK_NCV - 1);
                sp[0] = a; sp[1] = b; sp[2] = d;
            }
        }
        hc[0] = a; hc[1] = b; hc[2] = d;
    }
}
static void ink_restore_conv_cpu(Ink *k, int row) {
    if (!k || row < 0 || row >= SPEC_MAX) return;
    size_t kvf = (size_t)(k->nkv * k->hd) * (INK_NCV - 1);
    size_t df = (size_t)k->D * (INK_NCV - 1);
    for (int v = 0; v < k->nvis; v++) {
        InkVisit *V = &k->V[v];
        if (!V->conv || !V->conv_snap) continue;
        const float *sn = V->conv_snap;
        memcpy(V->conv, sn + (size_t)row * kvf, sizeof(float) * kvf);
        memcpy(V->conv + kvf, sn + (size_t)(SPEC_MAX + row) * kvf, sizeof(float) * kvf);
        memcpy(V->conv + 2 * kvf, sn + (size_t)(2 * SPEC_MAX) * kvf + (size_t)row * df, sizeof(float) * df);
        memcpy(V->conv + 2 * kvf + df, sn + (size_t)(2 * SPEC_MAX) * kvf + (size_t)(SPEC_MAX + row) * df, sizeof(float) * df);
    }
}
static void ink_restore_state(Model *m, int row) {
    Ink *k = m ? m->ink : NULL;
    if (!k || row < 0 || row >= SPEC_MAX) return;
    if (k->gpu_on) {
        gpu_ink_restore_state(m->gpu, row);
        if (profile) ++profile->gpu_restore_requests;
    } else {
        ink_restore_conv_cpu(k, row);
    }
}
/* x *= scale (if any), then scaled down to an L2 norm of at most thr */
static void ink_clip(float *x, int n, const float *scale, float thr) {
    if (scale) for (int i = 0; i < n; i++) x[i] *= scale[i];
    float nrm = sqrtf(sum_sq(x, n)), f = thr / (nrm > thr ? nrm : thr);
    for (int i = 0; i < n; i++) x[i] *= f;
}

typedef struct { Model *m; Ink *k; const InkLayer *IL; const InkVisit *V; int T, pos0; } InkAttCtx;
static void ink_att_task(void *v, int task, int th) {
    InkAttCtx *c = (InkAttCtx *)v; Model *m = c->m; Ink *k = c->k; const InkLayer *IL = c->IL;
    int nh = k->nh, nkv = k->nkv, hd = k->hd, nrel = k->nrel;
    int t = task / nh, h = task % nh, g = h / (nh / nkv), p = c->pos0 + t;
    const float *q = k->Q + ((size_t)t * nh + h) * hd, *r = k->Rb + ((size_t)t * nh + h) * nrel;
    float sink = k->Sk[(size_t)t * nh + h], scale = 1.0f / sqrtf((float)hd);
    int lo = IL->swa ? (p - (k->swa - 1) > 0 ? p - (k->swa - 1) : 0) : 0;
    float *sc = m->tscore + (size_t)th * m->ctx * 2, mx = 0.0f;   /* the sink's logit is 0 after subtracting it from every score */
    size_t stride = (size_t)nkv * hd;
    for (int j = lo; j <= p; j++) {
        int d = p - j;
        float bias = d < k->extent ? dot_f32(IL->rel_bias + (size_t)d * nrel, r, nrel) : 0.0f;
        float z = dot_f32_f16(q, c->V->kc + (size_t)j * stride + g * hd, hd) * scale + bias - sink;
        sc[j - lo] = z; if (z > mx) mx = z;
    }
    float sum = expf(-mx);
    for (int j = lo; j <= p; j++) { sc[j - lo] = expf(sc[j - lo] - mx); sum += sc[j - lo]; }
    float *o = k->AO + ((size_t)t * nh + h) * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int j = lo; j <= p; j++) axpy_f16(o, sc[j - lo] / sum, c->V->vc + (size_t)j * stride + g * hd, hd);
}

typedef struct { const float *gu; float *hs; int NA, MI; float beta, lb; } InkSituCtx;
static void ink_situ_task(void *v, int task, int th) {
    (void)th; InkSituCtx *c = (InkSituCtx *)v;
    int s0 = task * 4, s1 = s0 + 4;
    if (s1 > c->NA) s1 = c->NA;
    const float beta = c->beta, lb = c->lb;
    const int MI = c->MI;
    for (int s = s0; s < s1; s++) {
        const float *g = c->gu + (size_t)s * 2 * MI;
        float *h = c->hs + (size_t)s * MI;
        for (int i = 0; i < MI; i++) {
            float gate = g[i], up = g[MI + i];
            float act = beta * tanhf(gate / beta) * (1.0f / (1.0f + expf(-gate)));
            h[i] = act * (lb > 0 ? lb * tanhf(up / lb) : up);
        }
    }
}
static void ink_apply_situ(const float *gu, float *hs, int NA, int MI, float beta, float lb) {
    if ((size_t)NA * (size_t)MI >= 4096 && NA > 4) {
        InkSituCtx sc = {gu, hs, NA, MI, beta, lb};
        pool_run(ink_situ_task, &sc, (NA + 3) / 4);
        return;
    }
    for (int s = 0; s < NA; s++) {
        const float *g = gu + (size_t)s * 2 * MI;
        float *h = hs + (size_t)s * MI;
        for (int i = 0; i < MI; i++) {
            float gate = g[i], up = g[MI + i];
            float act = beta * tanhf(gate / beta) * (1.0f / (1.0f + expf(-gate)));
            h[i] = act * (lb > 0 ? lb * tanhf(up / lb) : up);
        }
    }
}

typedef struct { float *ao; const float *gt; size_t n; } InkGateCtx;
static void ink_gate_task(void *v, int task, int th) {
    (void)th; InkGateCtx *c = (InkGateCtx *)v;
    size_t i0 = (size_t)task * 2048, i1 = i0 + 2048;
    if (i1 > c->n) i1 = c->n;
    for (size_t i = i0; i < i1; i++) c->ao[i] *= 1.0f / (1.0f + expf(-c->gt[i]));
}

typedef struct { float *logits; size_t n; float cap; } InkCapCtx;
static void ink_softcap_task(void *v, int task, int th) {
    (void)th; InkCapCtx *c = (InkCapCtx *)v;
    size_t i0 = (size_t)task * 4096, i1 = i0 + 4096;
    if (i1 > c->n) i1 = c->n;
    const float cap = c->cap, inv_cap = 1.0f / cap;
    for (size_t i = i0; i < i1; i++)
        if (isfinite(c->logits[i])) c->logits[i] = cap * tanhf(c->logits[i] * inv_cap);
}

/* MoE of one layer: m->X (T rows, already normalised) -> m->Y. Same steps as moe() above: sigmoid scores, the best K by
   score + bias, weights = scores renormalised and scaled; SiTU instead of SwiGLU; no shared expert. */
static void ink_moe(Model *m, const InkLayer *IL, int T) {
    Ink *k = m->ink;
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], nb = D / QBLOCK;
    int sens = lut_is_sensitive(m);
    float scale = m->c[C_ROUTE_SCALE] > 0 ? (float)m->c[C_ROUTE_SCALE] / 10000.0f : 1.0f;
    lut_hoist_begin(m, m->X, D, D, T);
    MMJob j0 = job(&IL->router, T, m->X, D, NULL, NULL, m->RL, E);
    mm_run(m, &j0, 1);
    float *pick = m->tmp;
    for (int t = 0; t < T; t++) {
        float *r = m->RL + (size_t)t * E;
        for (int e = 0; e < E; e++) { r[e] = 1.0f / (1.0f + expf(-r[e])); pick[e] = r[e] + (IL->router_bias ? IL->router_bias[e] : 0); }
        int *ti = m->topi + t * K; float *tw = m->topw + t * K;
        for (int kk = 0; kk < K; kk++) {
            int best = -1;
            for (int e = 0; e < E; e++) {
                int used = 0;
                for (int q = 0; q < kk; q++) if (ti[q] == e) { used = 1; break; }
                if (!used && (best < 0 || pick[e] > pick[best])) best = e;
            }
            ti[kk] = best; tw[kk] = r[best];
        }
        if (k->dbg_margin) {   /* gap between the weakest chosen expert and the best one left out */
            float p8 = 1e30f, p9 = -1e30f;
            for (int kk = 0; kk < K; kk++) if (pick[ti[kk]] < p8) p8 = pick[ti[kk]];
            for (int e = 0; e < E; e++) { int used = 0; for (int q = 0; q < K; q++) if (ti[q] == e) used = 1; if (!used && pick[e] > p9) p9 = pick[e]; }
            if (p8 - p9 < k->min_margin[t]) { k->min_margin[t] = p8 - p9; k->min_visit[t] = k->cur_il; }
        }
        float s = 1e-20f; for (int kk = 0; kk < K; kk++) s += tw[kk];
        for (int kk = 0; kk < K; kk++) tw[kk] = tw[kk] / s * scale;
    }
    memset(m->ex_count, 0, sizeof(int) * E);
    for (int i = 0; i < T * K; i++) m->ex_count[m->topi[i]]++;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int NA = T * K;
    int ip_id = (int)(IL - k->L);
    int slim = (IL->ex_tier != NULL && IL->ex_cold_gu.data != NULL && IL->ex_cold_dn.data != NULL);
    int had_hot_gu = !slim && (IL->had_mask & HAD_BIT_EX_HOT_GU) && IL->had_block && (D % (int)IL->had_block) == 0;
    int had_hot_dn = !slim && (IL->had_mask & HAD_BIT_EX_HOT_DN) && IL->had_block && (MI % (int)IL->had_block) == 0;
    int had_cold_gu = slim && (IL->had_mask & HAD_BIT_EX_COLD_GU) && IL->had_block && (D % (int)IL->had_block) == 0;
    int had_cold_dn = slim && (IL->had_mask & HAD_BIT_EX_COLD_DN) && IL->had_block && (MI % (int)IL->had_block) == 0;
    if (had_hot_gu) {
        lut_hoist_end(m);
        had_transform_rows(m->X, T, D, D, (int)IL->had_block, had_role_seed(IL->had_seed, ip_id, HAD_BIT_EX_HOT_GU));
        lut_hoist_begin(m, m->X, D, D, T);
    }
    int all_lut_ex = (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, T, sens) == 1);
    int ex_need_q = !all_lut_ex && needs_packed_input(&IL->ex_gate_up);
    if (ex_need_q) quant_rows(m->X, T, D, D, m->qb, m->qbd);
    for (int t = 0; t < T; t++)
        for (int kk = 0; kk < K; kk++) {
            int e = m->topi[t * K + kk], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = m->topw[t * K + kk];
        }
    int hoist_on = rm_view(m)->lut_hoist_active;
    MMJob jobs_stack[258];
    MMJob *jobs = (E + 1 <= 258) ? jobs_stack : (MMJob *)malloc(sizeof(MMJob) * (size_t)(E + 1));
    int nj = 0, has_cold_act = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        if (slim && IL->ex_tier[e] < 0) { has_cold_act = 1; continue; }
        const float *xf_e;
        const int8_t *xq_e;
        const float *xd_e;
        const int *tok_ids = NULL;
        if (n == 1) {
            int t = m->slot_tok[s0];
            xf_e = m->X + (size_t)t * D;
            xq_e = ex_need_q ? (m->qb + (size_t)t * D) : NULL;
            xd_e = ex_need_q ? (m->qbd + t * XD_ROW(nb)) : NULL;
        } else {
            int lut_e = (m->lut_mode != LUT_MODE_OFF) &&
                        (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, n, sens) == 1);
            int use_hoist_gather = lut_e && hoist_on && (n <= LUT_MAX_KERNEL_T);
            int need_xs = (IL->ex_gate_up.type == WT_F32) || (lut_e && !use_hoist_gather);
            if (ex_need_q || need_xs) {
                for (int s = s0; s < s0 + n; s++) {
                    int t = m->slot_tok[s];
                    if (ex_need_q) {
                        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
                        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
                    }
                    if (need_xs) memcpy(m->Xs + (size_t)s * D, m->X + (size_t)t * D, sizeof(float) * D);
                }
            }
            xf_e = need_xs ? (m->Xs + (size_t)s0 * D) : NULL;
            xq_e = ex_need_q ? (m->qa + (size_t)s0 * D) : NULL;
            xd_e = ex_need_q ? (m->qad + s0 * XD_ROW(nb)) : NULL;
            if (use_hoist_gather) tok_ids = m->slot_tok + s0;
        }
        int64_t he = slim ? IL->ex_tier[e] : (int64_t)e;
        QMat w = sub_rows(&IL->ex_gate_up, he * 2 * MI, 2 * MI);
        jobs[nj] = job(&w, n, xf_e, D, xq_e, xd_e, m->GU + (size_t)s0 * 2 * MI, 2 * MI);
        jobs[nj].lut_tok_ids = tok_ids;
        nj++;
    }
    if (nj) mm_run(m, jobs, nj);
    lut_hoist_end(m);
    if (has_cold_act) {
        uint32_t rseed_cgu = had_role_seed(IL->had_seed, ip_id, HAD_BIT_EX_COLD_GU);
        int cold_need_q = needs_packed_input(&IL->ex_cold_gu);
        int njc = 0;
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (!n || IL->ex_tier[e] >= 0) continue;
            for (int s = s0; s < s0 + n; s++)
                memcpy(m->Xs + (size_t)s * D, m->X + (size_t)m->slot_tok[s] * D, sizeof(float) * (size_t)D);
            if (had_cold_gu) had_transform_rows(m->Xs + (size_t)s0 * D, n, D, D, (int)IL->had_block, rseed_cgu);
            int lut_c = (m->lut_mode != LUT_MODE_OFF) &&
                        (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_cold_gu.type, D, n, sens) == 1);
            int q_c = !lut_c && cold_need_q;
            if (q_c) quant_rows(m->Xs + (size_t)s0 * D, n, D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb));
            QMat w = sub_rows(&IL->ex_cold_gu, (-1 - IL->ex_tier[e]) * 2 * MI, 2 * MI);
            jobs[njc] = job(&w, n, m->Xs + (size_t)s0 * D, D,
                            q_c ? (m->qa + (size_t)s0 * D) : NULL,
                            q_c ? (m->qad + s0 * XD_ROW(nb)) : NULL,
                            m->GU + (size_t)s0 * 2 * MI, 2 * MI);
            jobs[njc].lut_tok_ids = NULL;
            njc++;
        }
        if (njc) mm_run(m, jobs, njc);
    }
    ink_apply_situ(m->GU, m->Hs, NA, MI, k->situ_b, k->situ_lb);
    if (had_hot_dn) had_transform_rows(m->Hs, NA, MI, MI, (int)IL->had_block, had_role_seed(IL->had_seed, ip_id, HAD_BIT_EX_HOT_DN));
    if (had_cold_dn) {
        uint32_t rseed_cdn = had_role_seed(IL->had_seed, ip_id, HAD_BIT_EX_COLD_DN);
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (n && IL->ex_tier[e] < 0)
                had_transform_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, (int)IL->had_block, rseed_cdn);
        }
    }
    int all_lut_dn = !slim && (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_down.type, MI, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_down.type, MI, T, sens) == 1);
    int need_q_dn = !all_lut_dn && needs_packed_input(&IL->ex_down);
    if (!slim && need_q_dn) quant_rows(m->Hs, NA, MI, MI, m->qb, m->qbd);
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        int is_c = slim && IL->ex_tier[e] < 0;
        QMat w = is_c ? sub_rows(&IL->ex_cold_dn, (-1 - IL->ex_tier[e]) * D, D)
                      : sub_rows(&IL->ex_down, (slim ? IL->ex_tier[e] : (int64_t)e) * D, D);
        int use_q = slim ? (needs_packed_input(&w) && !((m->lut_mode != LUT_MODE_OFF) && (lut_cpu_route_ex(m->lut_mode, m->lut_prec, w.type, MI, n, sens) == 1))) : need_q_dn;
        if (slim && use_q) quant_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, m->qb + (size_t)s0 * MI, m->qbd + s0 * XD_ROW(MI / QBLOCK));
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * MI, MI,
                         use_q ? (m->qb + (size_t)s0 * MI) : NULL,
                         use_q ? (m->qbd + s0 * XD_ROW(MI / QBLOCK)) : NULL,
                         m->DS + (size_t)s0 * D, D);
    }
    mm_run(m, jobs, nj);
    if (jobs != jobs_stack) free(jobs);
    memset(m->Y, 0, sizeof(float) * (size_t)T * D);
    for (int s = 0; s < NA; s++) axpy_f32(m->Y + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
}

/* Hybrid GPU path: like ink_moe for the assignments of the T rows of X (topi / topw from the GPU's router) whose cpu flag is set */
void model_ink_moe_cpu(Model *m, int ip, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out) {
    Ink *k = m->ink; const InkLayer *IL = &k->L[ip];
    int D = k->D, E = k->E, K = k->K, MI = k->MI, nb = D / QBLOCK;
    int sens = lut_is_sensitive(m);
    memset(out, 0, sizeof(float) * (size_t)T * D);
    memset(m->ex_count, 0, sizeof(int) * E);
    int NA = 0;
    for (int i = 0; i < T * K; i++) if (!cpu || cpu[i]) { m->ex_count[topi[i]]++; NA++; }
    if (!NA) return;
    int slim = (IL->ex_tier != NULL && IL->ex_cold_gu.data != NULL && IL->ex_cold_dn.data != NULL);
    int had_hot_dn = !slim && (IL->had_mask & HAD_BIT_EX_HOT_DN) && IL->had_block && (MI % (int)IL->had_block) == 0;
    int had_cold_gu = slim && (IL->had_mask & HAD_BIT_EX_COLD_GU) && IL->had_block && (D % (int)IL->had_block) == 0;
    int had_cold_dn = slim && (IL->had_mask & HAD_BIT_EX_COLD_DN) && IL->had_block && (MI % (int)IL->had_block) == 0;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int all_lut_ex = (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, T, sens) == 1);
    int ex_need_q = !all_lut_ex && needs_packed_input(&IL->ex_gate_up);
    if (ex_need_q) quant_rows(X, T, D, D, m->qb, m->qbd);
    for (int t = 0; t < T; t++)
        for (int kk = 0; kk < K; kk++) {
            if (cpu && !cpu[t * K + kk]) continue;
            int e = topi[t * K + kk], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = topw[t * K + kk];
        }
    lut_hoist_begin(m, X, D, D, T);
    int hoist_on = rm_view(m)->lut_hoist_active;
    MMJob jobs_stack[258];
    MMJob *jobs = (E + 1 <= 258) ? jobs_stack : (MMJob *)malloc(sizeof(MMJob) * (size_t)(E + 1));
    int nj = 0, has_cold_act = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        if (slim && IL->ex_tier[e] < 0) { has_cold_act = 1; continue; }
        const float *xf_e;
        const int8_t *xq_e;
        const float *xd_e;
        const int *tok_ids = NULL;
        if (n == 1) {
            int t = m->slot_tok[s0];
            xf_e = X + (size_t)t * D;
            xq_e = ex_need_q ? (m->qb + (size_t)t * D) : NULL;
            xd_e = ex_need_q ? (m->qbd + t * XD_ROW(nb)) : NULL;
        } else {
            int lut_e = (m->lut_mode != LUT_MODE_OFF) &&
                        (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_gate_up.type, D, n, sens) == 1);
            int use_hoist_gather = lut_e && hoist_on && (n <= LUT_MAX_KERNEL_T);
            int need_xs = (IL->ex_gate_up.type == WT_F32) || (lut_e && !use_hoist_gather);
            if (ex_need_q || need_xs) {
                for (int s = s0; s < s0 + n; s++) {
                    int t = m->slot_tok[s];
                    if (ex_need_q) {
                        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
                        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
                    }
                    if (need_xs) memcpy(m->Xs + (size_t)s * D, X + (size_t)t * D, sizeof(float) * D);
                }
            }
            xf_e = need_xs ? (m->Xs + (size_t)s0 * D) : NULL;
            xq_e = ex_need_q ? (m->qa + (size_t)s0 * D) : NULL;
            xd_e = ex_need_q ? (m->qad + s0 * XD_ROW(nb)) : NULL;
            if (use_hoist_gather) tok_ids = m->slot_tok + s0;
        }
        int64_t he = slim ? IL->ex_tier[e] : (int64_t)e;
        QMat w = sub_rows(&IL->ex_gate_up, he * 2 * MI, 2 * MI);
        jobs[nj] = job(&w, n, xf_e, D, xq_e, xd_e, m->GU + (size_t)s0 * 2 * MI, 2 * MI);
        jobs[nj].lut_tok_ids = tok_ids;
        nj++;
    }
    if (nj) mm_run(m, jobs, nj);
    lut_hoist_end(m);
    if (has_cold_act) {
        uint32_t rseed_cgu = had_role_seed(IL->had_seed, ip, HAD_BIT_EX_COLD_GU);
        int cold_need_q = needs_packed_input(&IL->ex_cold_gu);
        int njc = 0;
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (!n || IL->ex_tier[e] >= 0) continue;
            for (int s = s0; s < s0 + n; s++)
                memcpy(m->Xs + (size_t)s * D, X + (size_t)m->slot_tok[s] * D, sizeof(float) * (size_t)D);
            if (had_cold_gu) had_transform_rows(m->Xs + (size_t)s0 * D, n, D, D, (int)IL->had_block, rseed_cgu);
            int lut_c = (m->lut_mode != LUT_MODE_OFF) &&
                        (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_cold_gu.type, D, n, sens) == 1);
            int q_c = !lut_c && cold_need_q;
            if (q_c) quant_rows(m->Xs + (size_t)s0 * D, n, D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb));
            QMat w = sub_rows(&IL->ex_cold_gu, (-1 - IL->ex_tier[e]) * 2 * MI, 2 * MI);
            jobs[njc] = job(&w, n, m->Xs + (size_t)s0 * D, D,
                            q_c ? (m->qa + (size_t)s0 * D) : NULL,
                            q_c ? (m->qad + s0 * XD_ROW(nb)) : NULL,
                            m->GU + (size_t)s0 * 2 * MI, 2 * MI);
            jobs[njc].lut_tok_ids = NULL;
            njc++;
        }
        if (njc) mm_run(m, jobs, njc);
    }
    ink_apply_situ(m->GU, m->Hs, NA, MI, k->situ_b, k->situ_lb);
    if (had_hot_dn) had_transform_rows(m->Hs, NA, MI, MI, (int)IL->had_block, had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_DN));
    if (had_cold_dn) {
        uint32_t rseed_cdn = had_role_seed(IL->had_seed, ip, HAD_BIT_EX_COLD_DN);
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (n && IL->ex_tier[e] < 0)
                had_transform_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, (int)IL->had_block, rseed_cdn);
        }
    }
    int all_lut_dn = !slim && (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_down.type, MI, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || lut_cpu_route_ex(m->lut_mode, m->lut_prec, IL->ex_down.type, MI, T, sens) == 1);
    int need_q_dn = !all_lut_dn && needs_packed_input(&IL->ex_down);
    if (!slim && need_q_dn) quant_rows(m->Hs, NA, MI, MI, m->qb, m->qbd);
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        int is_c = slim && IL->ex_tier[e] < 0;
        QMat w = is_c ? sub_rows(&IL->ex_cold_dn, (-1 - IL->ex_tier[e]) * D, D)
                      : sub_rows(&IL->ex_down, (slim ? IL->ex_tier[e] : (int64_t)e) * D, D);
        int use_q = slim ? (needs_packed_input(&w) && !((m->lut_mode != LUT_MODE_OFF) && (lut_cpu_route_ex(m->lut_mode, m->lut_prec, w.type, MI, n, sens) == 1))) : need_q_dn;
        if (slim && use_q) quant_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, m->qb + (size_t)s0 * MI, m->qbd + s0 * XD_ROW(MI / QBLOCK));
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * MI, MI,
                         use_q ? (m->qb + (size_t)s0 * MI) : NULL,
                         use_q ? (m->qbd + s0 * XD_ROW(MI / QBLOCK)) : NULL,
                         m->DS + (size_t)s0 * D, D);
    }
    mm_run(m, jobs, nj);
    if (jobs != jobs_stack) free(jobs);
    for (int s = 0; s < NA; s++) axpy_f32(out + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
}

typedef struct { const float *n[INK_POOL]; int cnt; } InkBlocks;   /* normalised block inputs */

/* One visit of a physical layer ip (cache slot il) on T rows. cur -> out. msg: the loop message mix (T x 4 x D) or NULL. */
static void ink_layer(Model *m, int ip, int il, const float *cur, float *out, int T, InkBlocks *bl, const float *msg) {
    Ink *k = m->ink; const InkLayer *IL = &k->L[ip]; InkVisit *V = &k->V[il];
    k->cur_il = il;
    int D = k->D, nh = k->nh, nkv = k->nkv, hd = k->hd, nrel = k->nrel, pos0 = m->slot0, KV = nkv * hd, sn = m->snap_n;
    float *conv_k = V->conv, *conv_v = V->conv + (size_t)KV * (INK_NCV - 1), *conv_a = V->conv + (size_t)2 * KV * (INK_NCV - 1),
          *conv_f = V->conv + (size_t)(2 * KV + D) * (INK_NCV - 1);
    float *snap_k = (sn > 0 && V->conv_snap) ? V->conv_snap : NULL;
    float *snap_v = snap_k ? snap_k + (size_t)SPEC_MAX * KV * (INK_NCV - 1) : NULL;
    float *snap_a = snap_k ? snap_k + (size_t)SPEC_MAX * 2 * KV * (INK_NCV - 1) : NULL;
    float *snap_f = snap_k ? snap_k + (size_t)SPEC_MAX * (2 * KV + D) * (INK_NCV - 1) : NULL;
    const float *inp[3] = {cur, cur, cur};
    /* attention inputs */
    if (IL->nres) {
        for (int t = 0; t < T; t++) ink_rms(k->curn + (size_t)t * D, cur + (size_t)t * D, D);
        const float *st[INK_POOL + 1]; int ns = 0;
        for (int b = 0; b < bl->cnt; b++) st[ns++] = bl->n[b];
        st[ns++] = k->curn;
        ink_mix(T, D, st, ns, IL->attn_res, IL->nres, k->mixed);
        for (int j = 0; j < 3; j++) {
            for (int t = 0; t < T; t++) memcpy(k->in[j] + (size_t)t * D, k->mixed + ((size_t)t * IL->nres + (IL->swa ? 0 : j)) * D, sizeof(float) * D);
            inp[j] = k->in[j];
        }
    }
    if (msg) {
        for (int j = 0; j < 3; j++) {
            for (int t = 0; t < T; t++) memcpy(k->msgc + (size_t)t * D, msg + ((size_t)t * 4 + j) * D, sizeof(float) * D);
            ink_control(m, IL, INK_CTL_Q + j, T, inp[j], k->msgc, k->in[j]);
            inp[j] = k->in[j];
        }
    }
    /* norms */
    const float *xn[3];
    if (IL->swa && msg) {
        for (int j = 0; j < 3; j++) { for (int t = 0; t < T; t++) ink_rmsw(k->xn[j] + (size_t)t * D, inp[j] + (size_t)t * D, IL->attn_norm, D); xn[j] = k->xn[j]; }
    } else if (IL->swa) {
        for (int t = 0; t < T; t++) ink_rmsw(k->xn[0] + (size_t)t * D, inp[0] + (size_t)t * D, IL->attn_norm, D);
        xn[0] = xn[1] = xn[2] = k->xn[0];
    } else {
        const float *nw[3] = {IL->q_inp_norm, IL->k_inp_norm, IL->v_inp_norm};
        for (int j = 0; j < 3; j++) { for (int t = 0; t < T; t++) ink_rmsw(k->xn[j] + (size_t)t * D, inp[j] + (size_t)t * D, nw[j], D); xn[j] = k->xn[j]; }
    }
    /* projections: the q input also feeds the gate, R and the sink; k and v have their own inputs when the layer is global or looped */
    {
        const QMat *w0[6] = {&IL->wq, &IL->wgate, &IL->wrel, &IL->wsink}; float *y0[6] = {k->Q, k->Gt, k->Rb, k->Sk}; int n0 = 4;
        int shared = xn[1] == xn[0];
        if (shared) { w0[n0] = &IL->wk; y0[n0++] = k->Kb; w0[n0] = &IL->wv; y0[n0++] = k->Vb; }
        if (shared && !IL->swa) lut_hoist_begin(m, xn[0], D, D, T);
        ink_mm_n(m, xn[0], T, D, w0, y0, n0);
        if (!shared) {
            const QMat *w1[2] = {&IL->wk, &IL->kcp}; float *y1[2] = {k->Kb, k->dynK};
            ink_mm_n(m, xn[1], T, D, w1, y1, IL->swa ? 1 : 2);
            const QMat *w2[2] = {&IL->wv, &IL->vcp}; float *y2[2] = {k->Vb, k->dynV};
            ink_mm_n(m, xn[2], T, D, w2, y2, IL->swa ? 1 : 2);
        } else if (!IL->swa) {
            const QMat *w1[2] = {&IL->kcp, &IL->vcp}; float *y1[2] = {k->dynK, k->dynV};
            ink_mm_n(m, xn[0], T, D, w1, y1, 2);
            lut_hoist_end(m);
        }
    }
    ink_conv(T, KV, k->Kb, IL->k_conv, IL->swa ? NULL : k->dynK, nkv, conv_k, k->Kc, snap_k, sn);
    ink_conv(T, KV, k->Vb, IL->v_conv, IL->swa ? NULL : k->dynV, nkv, conv_v, k->Vc, snap_v, sn);
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < nh; h++) {
            ink_clip(k->Q + ((size_t)t * nh + h) * hd, hd, IL->q_clip + (size_t)h * hd, k->qk_clip);
            ink_clip(k->Rb + ((size_t)t * nh + h) * nrel, nrel, IL->rel_clip + (size_t)h * nrel, k->rel_clip_max);
        }
        for (int g = 0; g < nkv; g++) {
            ink_clip(k->Kc + ((size_t)t * nkv + g) * hd, hd, NULL, k->qk_clip);
            float *v = k->Vc + ((size_t)t * nkv + g) * hd;
            ink_rms(v, v, hd);
        }
        if (!IL->swa) {
            float tau = k->tau[t];
            for (int i = 0; i < nh * hd; i++) k->Q[(size_t)t * nh * hd + i] *= tau;
            for (int i = 0; i < nh * nrel; i++) k->Rb[(size_t)t * nh * nrel + i] *= tau;
        }
        store_f16(V->kc + (size_t)(pos0 + t) * KV, k->Kc + (size_t)t * KV, KV);
        store_f16(V->vc + (size_t)(pos0 + t) * KV, k->Vc + (size_t)t * KV, KV);
    }
    InkAttCtx ac = {m, k, IL, V, T, pos0};
    pool_run(ink_att_task, &ac, T * nh);
    {
        size_t ng = (size_t)T * (size_t)nh * (size_t)hd;
        if (ng >= 4096) {
            InkGateCtx gc = {k->AO, k->Gt, ng};
            pool_run(ink_gate_task, &gc, (int)((ng + 2047) / 2048));
        } else {
            for (size_t i = 0; i < ng; i++) k->AO[i] *= 1.0f / (1.0f + expf(-k->Gt[i]));
        }
    }
    ink_mm(m, &IL->wo, k->AO, T, k->Ob);
    ink_conv(T, D, k->Ob, IL->post_conv, NULL, 0, conv_a, k->Oc, snap_a, sn);
    /* residual: the first layer of a block starts a new stream */
    if (ip % k->block == 0) {
        float *b = k->pool[k->npool++];
        for (int t = 0; t < T; t++) ink_rms(b + (size_t)t * D, cur + (size_t)t * D, D);
        bl->n[bl->cnt++] = b;
        memcpy(out, k->Oc, sizeof(float) * (size_t)T * D);
    } else {
        for (size_t i = 0; i < (size_t)T * D; i++) out[i] = cur[i] + k->Oc[i];
    }
    /* feed-forward */
    for (int t = 0; t < T; t++) ink_rms(k->curn + (size_t)t * D, out + (size_t)t * D, D);
    {
        const float *st[INK_POOL + 1]; int ns = 0;
        for (int b = 0; b < bl->cnt; b++) st[ns++] = bl->n[b];
        st[ns++] = k->curn;
        ink_mix(T, D, st, ns, IL->ffn_res, 1, k->Ff);
    }
    if (msg) {
        for (int t = 0; t < T; t++) memcpy(k->msgc + (size_t)t * D, msg + ((size_t)t * 4 + INK_CTL_FFN) * D, sizeof(float) * D);
        ink_control(m, IL, INK_CTL_FFN, T, k->Ff, k->msgc, k->Ff);
    }
    for (int t = 0; t < T; t++) ink_rmsw(m->X + (size_t)t * D, k->Ff + (size_t)t * D, IL->ffn_norm, D);
    ink_moe(m, IL, T);
    ink_conv(T, D, m->Y, IL->ffn_conv, NULL, 0, conv_f, k->Oc, snap_f, sn);
    for (size_t i = 0; i < (size_t)T * D; i++) out[i] += k->Oc[i];
    const float *cv = k->visit_cvec[il] ? k->visit_cvec[il] : m->layers[ip].cvec;
    int cvk = k->visit_cvec[il] ? k->visit_cvec_k[il] : m->layers[ip].cvec_k;
    if (cv && cvk > 0) {
        float sc = m->cvec_scale;
        for (int t = 0; t < T; t++) {
            float *xr = out + (size_t)t * D;
            for (int ck = 0; ck < cvk; ck++) {
                const float *dv = cv + (size_t)ck * D;
                if (m->cvec_mode == CVEC_ADD) {
                    for (int j = 0; j < D; j++) xr[j] += sc * dv[j];
                } else {
                    float dot = 0.0f;
                    for (int j = 0; j < D; j++) dot += xr[j] * dv[j];
                    dot *= sc;
                    for (int j = 0; j < D; j++) xr[j] -= dot * dv[j];
                }
            }
        }
    }
    if (m->hid_dump) memcpy(m->hid_dump + (size_t)ip * D, out + (size_t)(T - 1) * D, sizeof(float) * (size_t)D);
}

/* m->X holds the final hidden rows (n of them): debugging dump, scores, soft cap */
static void ink_head(Model *m, int n, float *logits, int flags) {
    Ink *k = m->ink; int D = k->D;
    const char *dump = getenv("VKLLM_INK_HIDDEN");   /* debugging: append the final hidden rows (n x D floats) to this file */
    if (dump) { FILE *df = fopen(dump, "ab"); if (df) { fwrite(m->X, sizeof(float), (size_t)n * D, df); fclose(df); } }
    if (flags & FWD_HIDDEN) memcpy(logits, m->X + (size_t)(n - 1) * D, sizeof(float) * D);
    else if (k->stop_after) memset(logits, 0, sizeof(float) * (size_t)n * m->c[C_VOCAB]);   /* VKLLM_INK_STOP: no scores, only the dump */
    else {
        { PROF_START; head_scores(m, m->X, n, logits, m->head_c); PROF_END(1); }
        size_t V = (size_t)m->c[C_VOCAB];
        if (k->softcap > 0) {
            size_t tot = (size_t)n * V;
            if (tot >= 4096) {
                InkCapCtx cc = {logits, tot, k->softcap};
                pool_run(ink_softcap_task, &cc, (int)((tot + 4095) / 4096));
            } else {
                for (size_t i = 0; i < tot; i++) if (isfinite(logits[i])) logits[i] = k->softcap * tanhf(logits[i] / k->softcap);
            }
        }
    }
    m->nlastx = n < SPEC_MAX + 1 ? n : SPEC_MAX + 1;
    memcpy(m->lastx, m->X, sizeof(float) * (size_t)m->nlastx * D);
}

static void ink_forward(Model *m, const int *tokens, int T, float *logits, int flags) {
    Ink *k = m->ink; int D = k->D;
    PROF_START;
    m->slot0 = m->pos;
    m->picked = m->drew = 0;
    m->snap_n = (flags & FWD_SPEC) ? T - 1 : 0;
    if (flags & FWD_SPEC) m->spec_base = m->pos;
    k->npool = 0;
    for (int t = 0; t < T; t++) {
        m->hist[m->pos + t] = tokens[t];
        dequant_row(&m->embed, tokens[t], k->tmp1);
        ink_rmsw(k->cur[0] + (size_t)t * D, k->tmp1, k->embed_norm, D);
        float v = (float)(m->pos + t + 1) / (float)k->log_floor;
        k->tau[t] = 1.0f + k->alpha * logf(v < 1.0f ? 1.0f : v);
    }
    if (k->gpu_on && !m->hid_dump) {   /* the visits run on the GPU */
        int tg = (flags & FWD_ALL_LOGITS) ? 0 : T - 1, ng = T - tg;
        int ghead = logits && !(flags & FWD_HIDDEN) && !k->stop_after && m->head_gpu &&
                    ng <= SPEC_MAX + 1 && !getenv("VKLLM_INK_HIDDEN") && env_bool_default("VKLLM_INK_GPU_HEAD", 1);
        if (ghead) {
            GpuHeadReq r = {0};
            r.mode = (flags & FWD_PICK) ? 2 : 1; r.t0 = 0; r.K = m->pick_K; r.spec = (flags & FWD_SPEC) != 0;
            r.nban = m->pick_nban; memcpy(r.ban, m->pick_ban, sizeof r.ban); r.pen = m->pick_pen;
            r.tok = tokens + tg; r.logits = logits; r.x = m->X; r.pick = m->picks;
            if (flags & FWD_PICK) { r.temp = m->samp_temp; r.topp = m->samp_topp; r.u = m->samp_u; r.draw = m->draws; }
            gpu_head_request(m->gpu, &r);
        } else if (m->head_gpu) {
            GpuHeadReq r0 = {0};
            gpu_head_request(m->gpu, &r0);
        }
        gpu_ink_forward(m->gpu, session_graph(m), T, k->cur[0], k->tau, logits ? ng : 0, k->stop_after, m->snap_n, m->X);
        if (gpu_failed(m->gpu)) { PROF_END(0); return; }
        PROF_END(0);
        if (logits) {
            int served = ghead ? gpu_head_served(m->gpu) : 0;
            if (ghead && !served) { GpuHeadReq r0 = {0}; gpu_head_request(m->gpu, &r0); }
            if (served) {
                if (served == 1 && k->softcap > 0) {
                    size_t tot = (size_t)ng * (size_t)m->c[C_VOCAB];
                    if (tot >= 4096) {
                        InkCapCtx cc = {logits, tot, k->softcap};
                        pool_run(ink_softcap_task, &cc, (int)((tot + 4095) / 4096));
                    } else {
                        for (size_t i = 0; i < tot; i++) if (isfinite(logits[i])) logits[i] = k->softcap * tanhf(logits[i] / k->softcap);
                    }
                }
                m->drew = served == 2 && (flags & FWD_PICK) && m->samp_temp != 0;
                m->picked = served == 2 && !m->drew;
                m->nlastx = ng < SPEC_MAX + 1 ? ng : SPEC_MAX + 1;
                memcpy(m->lastx, m->X, sizeof(float) * (size_t)m->nlastx * D);
            } else {
                ink_head(m, ng, logits, flags);
            }
        }
        m->pos += T;
        return;
    }
    InkBlocks bl; bl.cnt = 0;
    int vis = 0;
    float *cur = k->cur[0], *oth = k->cur[1];
    if (k->dbg_margin) for (int t = 0; t < T; t++) { k->min_margin[t] = 1e30f; k->min_visit[t] = -1; }
    for (int ip = 0; ip < k->start; ip++) { ink_layer(m, ip, ip, cur, oth, T, &bl, NULL); float *s = cur; cur = oth; oth = s; if (k->stop_after && ++vis >= k->stop_after) goto stopped; }
    memcpy(k->pre, cur, sizeof(float) * (size_t)T * D);
    int nprelude = bl.cnt;
    InkBlocks bank; bank.cnt = 0;
    for (int pass = 0; pass < k->passes; pass++) {
        if (pass > 0) {
            memcpy(k->bank_out, cur, sizeof(float) * (size_t)T * D);
            for (int t = 0; t < T; t++) ink_rms(k->bank_outn + (size_t)t * D, k->bank_out + (size_t)t * D, D);
            bank.cnt = 0;
            for (int b = nprelude + 1; b < bl.cnt; b++) bank.n[bank.cnt++] = bl.n[b];
            memcpy(cur, k->pre, sizeof(float) * (size_t)T * D);
            bl.cnt = nprelude;
        }
        for (int ip = k->start; ip < k->end; ip++) {
            int il = pass == 0 ? ip : k->NP + (pass - 1) * (k->end - k->start) + (ip - k->start);
            if (pass > 0) {   /* every layer of the core has its own message queries */
                const float *st[INK_POOL + 1]; int ns = 0;
                for (int b = 0; b < bank.cnt; b++) st[ns++] = bank.n[b];
                st[ns++] = k->bank_outn;
                ink_mix(T, D, st, ns, k->L[ip].msg_query, 4, k->msg);
            }
            ink_layer(m, ip, il, cur, oth, T, &bl, pass > 0 ? k->msg : NULL);
            float *s = cur; cur = oth; oth = s;
            if (k->stop_after && ++vis >= k->stop_after) goto stopped;
        }
    }
    for (int ip = k->end; ip < k->NP; ip++) {
        ink_layer(m, ip, ip, cur, oth, T, &bl, NULL);   /* the coda uses the cache slots of its physical layers */
        float *s = cur; cur = oth; oth = s;
        if (k->stop_after && ++vis >= k->stop_after) goto stopped;
    }
stopped:;
    PROF_END(0);
    /* output: mix over the blocks, norm, head, soft cap */
    int t0 = (flags & FWD_ALL_LOGITS) ? 0 : T - 1, n = T - t0;
    if (logits) {
        if (k->stop_after && vis >= k->stop_after) memcpy(m->X, cur + (size_t)t0 * D, sizeof(float) * (size_t)n * D);   /* debugging: the layer output */
        else {
            for (int t = t0; t < T; t++) ink_rms(k->curn + (size_t)t * D, cur + (size_t)t * D, D);
            const float *st[INK_POOL + 1]; int ns = 0;
            for (int b = 0; b < bl.cnt; b++) st[ns++] = bl.n[b];
            st[ns++] = k->curn;
            /* mix only the rows needed */
            InkMixCtx c = {n, D, ns, 1, NULL, k->out_res, k->Ff};
            const float *sto[INK_POOL + 1];
            for (int s = 0; s < ns; s++) sto[s] = st[s] + (size_t)t0 * D;
            c.st = sto;
            pool_run(ink_mix_task, &c, n);
            for (int t = 0; t < n; t++) ink_rmsw(m->X + (size_t)t * D, k->Ff + (size_t)t * D, k->out_norm, D);
        }
        ink_head(m, n, logits, flags);
    }
    if (k->dbg_margin) for (int t = 0; t < T; t++) fprintf(stderr, "[router] token %d: smallest margin %.5f at visit %d\n", m->pos + t, k->min_margin[t], k->min_visit[t]);
    m->pos += T;
}

/* ink_passes: overrides the loop core depth (0 = the model file's own value). Every visit has its
   own KV cache and convolution state and every pass starts a new block stream per core block, so
   both must fit the fixed buffers: a depth the build cannot hold fails here with the numbers,
   before any per-visit memory is allocated. Called after ink_load and before ink_alloc. */
static void ink_passes_set(Model *m, int p) {
    Ink *k = m->ink;
    if (p <= 0 || p == k->passes) return;
    int nvis = k->NP + (p - 1) * (k->end - k->start);
    int nstreams = k->NP / k->block + (p - 1) * ((k->end - k->start) / k->block);
    if (nvis > INK_MAXV || nstreams > INK_POOL) {
        fprintf(stderr, "error: ink_passes = %d needs %d layer visits and %d block streams; this build holds %d visits (INK_MAXV) and %d streams (INK_POOL)\n"
                        "       lower ink_passes, or raise INK_MAXV / INK_POOL in src/ink.h and rebuild\n", p, nvis, nstreams, INK_MAXV, INK_POOL);
        exit(1);
    }
    fprintf(stderr, "inkling: ink_passes overrides the loop depth: %d -> %d passes through layers [%d, %d) (%d visits, %d block streams)\n",
            k->passes, p, k->start, k->end, nvis, nstreams);
    k->passes = p;
    k->nvis = nvis;
}

static void ink_reset(Model *m) {
    Ink *k = m->ink;
    if (k->gpu_on) { gpu_ink_reset(m->gpu); return; }
    for (int v = 0; v < k->nvis; v++) memset(k->V[v].conv, 0, sizeof(float) * (size_t)k->nch * (INK_NCV - 1));
}

static void ink_alloc(Model *m) {
    Ink *k = m->ink; int B = m->Bcap, D = k->D, nh = k->nh, nkv = k->nkv, hd = k->hd, ctx = m->ctx, R = m->c[C_INK_GATE_RANK];
    k->B = B;
#define AFB(n) (float *)aligned_alloc64(sizeof(float) * (size_t)(n))
    for (int i = 0; i < 2; i++) k->cur[i] = AFB((size_t)B * D);
    k->pre = AFB((size_t)B * D); k->bank_out = AFB((size_t)B * D); k->bank_outn = AFB((size_t)B * D); k->curn = AFB((size_t)B * D);
    int npool_max = k->NP / k->block + (k->passes - 1) * ((k->end - k->start) / k->block);   /* only what this depth needs */
    for (int i = 0; i < npool_max; i++) k->pool[i] = AFB((size_t)B * D);
    for (int i = 0; i < 3; i++) { k->in[i] = AFB((size_t)B * D); k->xn[i] = AFB((size_t)B * D); }
    k->Q = AFB((size_t)B * nh * hd); k->Kb = AFB((size_t)B * nkv * hd); k->Vb = AFB((size_t)B * nkv * hd);
    k->Kc = AFB((size_t)B * nkv * hd); k->Vc = AFB((size_t)B * nkv * hd); k->Rb = AFB((size_t)B * nh * k->nrel);
    k->dynK = AFB((size_t)B * nkv * INK_NCV); k->dynV = AFB((size_t)B * nkv * INK_NCV); k->Sk = AFB((size_t)B * nh);
    k->AO = AFB((size_t)B * nh * hd); k->Gt = AFB((size_t)B * nh * hd); k->Ob = AFB((size_t)B * D); k->Oc = AFB((size_t)B * D); k->Ff = AFB((size_t)B * D);
    k->mixed = AFB((size_t)B * 3 * D); k->msg = AFB((size_t)B * 4 * D); k->msgc = AFB((size_t)B * D);
    k->gin = AFB((size_t)B * 2 * D); k->g64 = AFB((size_t)B * R); k->gain = AFB((size_t)B * D); k->forget = AFB((size_t)B * D);
    k->tau = AFB(B); k->tmp1 = AFB(D);
    k->dbg_margin = getenv("VKLLM_INK_MARGIN") != NULL;
    k->min_margin = (float *)malloc(sizeof(float) * (size_t)B); k->min_visit = (int *)malloc(sizeof(int) * (size_t)B);
#undef AFB
    k->stop_after = getenv("VKLLM_INK_STOP") ? atoi(getenv("VKLLM_INK_STOP")) : 0;
    for (int v = 0; v < k->nvis && !k->gpu_on; v++) {
        k->V[v].kc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * nkv * hd);
        k->V[v].vc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * nkv * hd);
        k->V[v].conv = (float *)aligned_alloc64(sizeof(float) * (size_t)k->nch * (INK_NCV - 1));
        k->V[v].conv_snap = (float *)aligned_alloc64(sizeof(float) * (size_t)SPEC_MAX * k->nch * (INK_NCV - 1));
    }
}

static void ink_free_cpu(Model *m) {
    Ink *k = m ? m->ink : NULL;
    if (!k) return;
    for (int i = 0; i < 2; i++) aligned_free(k->cur[i]);
    aligned_free(k->pre); aligned_free(k->bank_out); aligned_free(k->bank_outn); aligned_free(k->curn);
    for (int i = 0; i < INK_POOL; i++) aligned_free(k->pool[i]);
    for (int i = 0; i < 3; i++) { aligned_free(k->in[i]); aligned_free(k->xn[i]); }
    aligned_free(k->Q); aligned_free(k->Kb); aligned_free(k->Vb); aligned_free(k->Kc); aligned_free(k->Vc);
    aligned_free(k->Rb); aligned_free(k->dynK); aligned_free(k->dynV); aligned_free(k->Sk);
    aligned_free(k->AO); aligned_free(k->Gt); aligned_free(k->Ob); aligned_free(k->Oc); aligned_free(k->Ff);
    aligned_free(k->mixed); aligned_free(k->msg); aligned_free(k->msgc);
    aligned_free(k->gin); aligned_free(k->g64); aligned_free(k->gain); aligned_free(k->forget);
    aligned_free(k->tau); aligned_free(k->tmp1);
    free(k->min_margin); free(k->min_visit);
    for (int v = 0; v < INK_MAXV; v++) {
        aligned_free(k->V[v].kc);
        aligned_free(k->V[v].vc);
        aligned_free(k->V[v].conv);
        aligned_free(k->V[v].conv_snap);
    }
    free(k);
    m->ink = NULL;
}

static void ink_print_info(const Model *m) {
    const Ink *k = m->ink;
    fprintf(stderr, "model: Inkling-2 looped MoE, %d layers (layers %d-%d run %d times = %d visits, each with its own KV cache), hidden %d, %d experts (top %d), vocab %d\n",
            k->NP, k->start, k->end - 1, k->passes, k->nvis, k->D, k->E, k->K, m->c[C_VOCAB]);
}
