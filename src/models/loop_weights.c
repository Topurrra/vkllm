/* Bind each physical layer once. Each logical visit owns separate state. */
#include "ink.h"
#include <stdio.h>
#include <stdlib.h>

void decoder_loop_weights(const DecoderWeights *m, const VkllmHeader *hdr,
                          Ink *k, Layer *layers) {
    char n[200];
    k->NP = m->c[C_LAYERS]; k->D = m->c[C_HIDDEN]; k->nh = m->c[C_HEADS]; k->nkv = m->c[C_KV_HEADS]; k->hd = m->c[C_HEAD_DIM];
    k->start = m->c[C_INK_LOOP_START]; k->end = m->c[C_INK_LOOP_END]; k->passes = m->c[C_INK_PASSES]; k->block = m->c[C_INK_BLOCK];
    k->swa = m->c[C_INK_SWA]; k->nrel = m->c[C_INK_NREL]; k->extent = m->c[C_INK_EXTENT]; k->log_floor = m->c[C_INK_LOG_FLOOR];
    k->MI = m->c[C_MOE_INTER]; k->K = m->c[C_TOPK]; k->E = m->c[C_EXPERTS];
    if (k->NP > MAX_LAYERS || k->block <= 0 || k->start <= 0 || k->start >= k->end || k->end > k->NP || k->passes < 1 ||
        k->start % k->block || k->end % k->block || k->passes > 8 || k->nrel <= 0 || m->c[C_CONV_K] != INK_NCV) {
        fprintf(stderr, "error: unsupported Inkling-2 layout in the model file\n"); exit(1);
    }
    k->nvis = k->NP + (k->passes - 1) * (k->end - k->start);
    if (k->nvis > INK_MAXV) { fprintf(stderr, "error: too many layer visits\n"); exit(1); }
    k->nch = 2 * k->nkv * k->hd + 2 * k->D;
    QMat p = m->matrix(m->source, "ink.params", 1); const float *pf = (const float *)p.data;
    k->situ_b = pf[0]; k->situ_lb = pf[1]; k->qk_clip = pf[2]; k->rel_clip_max = pf[3]; k->alpha = pf[4]; k->softcap = pf[5];
    k->embed_norm = m->vector(m->source, "embed_norm.weight"); k->out_res = m->vector(m->source, "output_res_query.weight"); k->out_norm = m->vector(m->source, "norm.weight");
#define IM_(f, nm) do { snprintf(n, sizeof n, "layers.%d.%s", ip, nm); IL->f = m->matrix(m->source, n, 1); } while (0)
#define IF_(f, nm) do { snprintf(n, sizeof n, "layers.%d.%s", ip, nm); IL->f = m->vector(m->source, n); } while (0)
    for (int ip = 0; ip < k->NP; ip++) {
        InkLayer *IL = &k->L[ip];
        IL->swa = !hdr->layer_types[ip];
        IM_(wq, "attn_q.weight"); IM_(wk, "attn_k.weight"); IM_(wv, "attn_v.weight"); IM_(wo, "attn_output.weight");
        IM_(wgate, "attn_gate.weight"); IM_(wrel, "attn_rel.weight"); IM_(wsink, "attn_sink_proj.weight");
        IF_(q_clip, "attn_q_clip.weight"); IF_(rel_clip, "attn_rel_clip.weight"); IF_(rel_bias, "attn_rel_bias.weight");
        IF_(k_conv, "attn_k_conv.weight"); IF_(v_conv, "attn_v_conv.weight"); IF_(post_conv, "attn_post_conv.weight"); IF_(ffn_conv, "ffn_post_conv.weight");
        if (IL->swa) { IF_(attn_norm, "attn_norm.weight"); }
        else {
            IF_(q_inp_norm, "attn_q_inp_norm.weight"); IF_(k_inp_norm, "attn_k_inp_norm.weight"); IF_(v_inp_norm, "attn_v_inp_norm.weight");
            IM_(kcp, "attn_k_conv_proj.weight"); IM_(vcp, "attn_v_conv_proj.weight");
        }
        if (ip > 0) { snprintf(n, sizeof n, "layers.%d.attn_res_query.weight", ip); QMat q = m->matrix(m->source, n, 1); IL->attn_res = (const float *)q.data; IL->nres = (int)q.rows; }
        IF_(ffn_res, "ffn_res_query.weight"); IF_(ffn_norm, "ffn_norm.weight");
        IM_(router, "mlp.gate.weight"); IL->router_bias = NULL;
        snprintf(n, sizeof n, "layers.%d.mlp.gate.e_score_correction_bias", ip); if (m->has(m->source, n)) IL->router_bias = m->vector(m->source, n);
        IM_(ex_gate_up, "mlp.experts.gate_up_proj"); IM_(ex_down, "mlp.experts.down_proj");
        snprintf(n, sizeof n, "layers.%d.mlp.experts.cold_gate_up_proj", ip); IL->ex_cold_gu = m->matrix(m->source, n, 0);
        snprintf(n, sizeof n, "layers.%d.mlp.experts.cold_down_proj", ip); IL->ex_cold_dn = m->matrix(m->source, n, 0);
        if (ip >= k->start && ip < k->end) {
            static const char *cn[4] = {"q", "k", "v", "ffn"};
            IL->looped = 1; IF_(msg_query, "loop_msg_query.weight");
            for (int c = 0; c < 4; c++) {
                snprintf(n, sizeof n, "layers.%d.loop_%s_ctrl_down.weight", ip, cn[c]); IL->cdown[c] = m->matrix(m->source, n, 1);
                snprintf(n, sizeof n, "layers.%d.loop_%s_ctrl_gain.weight", ip, cn[c]); IL->cgain[c] = m->matrix(m->source, n, 1);
                snprintf(n, sizeof n, "layers.%d.loop_%s_ctrl_forget.weight", ip, cn[c]); IL->cforget[c] = m->matrix(m->source, n, 1);
            }
        }
        Layer *L = &layers[ip];   /* what the generic code (info, GPU planning) looks at */
        L->full = 1; L->moe = 1; L->router = IL->router; L->router_bias = IL->router_bias;
        L->ex_gate_up = IL->ex_gate_up; L->ex_down = IL->ex_down;
        L->ex_cold_gu = IL->ex_cold_gu; L->ex_cold_dn = IL->ex_cold_dn;
    }
#undef IM_
#undef IF_
}
