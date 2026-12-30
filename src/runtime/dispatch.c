/* Session-to-backend binding. Refresh views at submission, including after
   CPU fallback, draft toggles and snapshot restore. No new weight storage. */
#include "model_internal.h"
#include "ink.h"

static void host_experts(void *u, const Layer *l, int n, const float *x, const int *ids,
                         const float *weights, const uint8_t *mask, float *out) {
    model_moe_cpu(u, l, n, x, ids, weights, mask, out);
}
static void loop_experts(void *u, int ip, int n, const float *x, const int *ids,
                         const float *weights, const uint8_t *mask, float *out) {
    model_ink_moe_cpu(u, ip, n, x, ids, weights, mask, out);
}
static void capture_stage(void *u, const char *name, int rows, int width, const float *values) {
    moe_stage(u, name, rows, width, values);
}
static void capture_route(void *u, int layer, int rows, const float *state, int fixed, const float *scores) {
    moe_trace_rows(u, layer, rows, state, fixed, scores);
}
static void prefetch_experts_cb(void *u, int layer, int rows) {
    model_prefetch_layer_experts((Model *)u, layer, rows);
}

GpuGraph *session_graph(Model *m) {
    GpuGraph *g = &m->dispatch;
    const DFlash *d = &m->df;
    *g = (GpuGraph){
        .c=m->c, .layers=m->layers, .ctx=m->ctx, .Bcap=m->Bcap, .W=m->W, .HCn=m->HCn,
        .hdm=m->hdm, .nkvm=m->nkvm, .imax=m->imax, .gple_dim=m->gple_dim, .kvt=m->kvt,
        .slot0=m->slot0, .pos=m->pos, .snap_n=m->snap_n, .gpu_first=m->gpu_first,
        .gpu_last=m->gpu_last, .head_gpu=m->head_gpu, .qgate=m->qgate, .gelu=m->gelu,
        .cvec_mode=m->cvec_mode, .mtp_present=m->mtp.present, .eps=m->eps,
        .attn_mul=m->attn_mul, .cvec_scale=m->cvec_scale, .softcap=m->softcap,
        .embed_scale=m->embed_scale, .inv_freq=m->inv_freq, .inv_freq_g=m->inv_freq_g,
        .final_norm=m->final_norm, .nrp=m->nrp, .rp=m->rp, .topi=m->topi, .H=m->H,
        .X=m->X, .Y=m->Y, .PLI=m->PLI, .topw=m->topw, .embed=m->embed,
        .lm_head=m->lm_head, .final_hc=m->final_hc,
        .df={.present=d->present, .on=d->on, .v2=d->v2, .H=d->H, .NL=d->NL, .nh=d->nh,
             .nkv=d->nkv, .hd=d->hd, .I=d->I, .ncap=d->ncap, .window=d->window,
             .conv_k=d->conv_k, .conv_group=d->conv_group, .rot=d->rot, .eps=d->eps,
             .fc=d->fc, .hidden_norm=d->hidden_norm, .norm=d->norm, .L=d->L,
             .cap_after=d->cap_after, .cap_attn=d->cap_attn, .feat=d->feat,
             .inv_freq=d->inv_freq, .feat_w=d->feat_w},
        .user=m, .experts=host_experts, .loop_experts=loop_experts,
        .prefetch_layer=prefetch_experts_cb,
        .moe_stages=m->moe_stages, .moe_hc=m->moe_hc, .stage=capture_stage,
        .trace=m->moe_trace ? capture_route : NULL
    };
    /* Grant only the previously validated graph contracts. Kernel-specific
       packing, windows, KV widths, head ratios and resources are checked again
       at dispatch. A matching filename or width grants no capabilities. */
    g->short_conv = m->lfm2;
    g->direct_gamma = model_is_gguf(m) != 0;
    g->scalar_gate = m->lfm3 || m->si;
    g->post_norm = m->lfm3;
    g->separate_rope = m->gemma || m->lfm3 || m->si;
    g->vres = m->vres;
    g->packed_prompt = g->packed_gate = g->short_conv;
    g->grouped_decode = g->short_conv;
    g->wide_decode = m->lfm3;
    g->residual_norm = g->short_conv || g->post_norm;
    g->greedy_replay = g->short_conv || (!m->ink && m->HCn == 1 && !m->gple_dim && !m->ple.ring && model_truncatable(m));
    g->lut_mode = m->lut_mode;
    g->lut_plan = model_lut_plan(m);
    if (m->ink) {
        const Ink *k = m->ink;
        g->loop = (LoopGraph){
            .NP=k->NP, .start=k->start, .end=k->end, .passes=k->passes, .nvis=k->nvis,
            .block=k->block, .swa=k->swa, .nrel=k->nrel, .extent=k->extent,
            .log_floor=k->log_floor, .nch=k->nch, .nh=k->nh, .nkv=k->nkv, .hd=k->hd,
            .D=k->D, .MI=k->MI, .K=k->K, .B=k->B, .E=k->E, .situ_b=k->situ_b,
            .situ_lb=k->situ_lb, .qk_clip=k->qk_clip, .rel_clip_max=k->rel_clip_max,
            .alpha=k->alpha, .softcap=k->softcap, .scale_w=k->scale_w, .L=k->L,
            .embed_norm=k->embed_norm, .out_res=k->out_res, .out_norm=k->out_norm
        };
        g->ink = &g->loop;
    }
    return g;
}

int session_upload(Model *m) {
    if (gpu_upload(m->gpu, session_graph(m), m->gpu_first, m->gpu_last)) return -1;
    for (int i=m->gpu_first; i<m->gpu_last; ++i)
        m->layers[i].gpu_experts=m->layers[i].moe && gpu_layer_experts(m->gpu,i);
    return 0;
}

int model_chain_greedy(Model *m, int token, int *ids, int limit) {
    GpuGraph *g = session_graph(m);
    pool_active_begin();
    int n = gpu_chain_greedy(m->gpu, g, token, ids, limit);
    pool_active_end();
    if (n <= 0) return n;
    /* The backend validates every returned ID before any history is visible. */
    m->slot0 = m->pos;
    for (int i=0; i<n; ++i) {
        int p=m->pos+i;
        m->hist[p]=i ? ids[i-1] : token;
        m->nrp[p]=p+1;
        for (int d=0; d<3; ++d) m->rp[3*p+d]=p;
    }
    m->pos+=n;
    m->nlastx=m->picked=m->drew=0;
    return n;
}
