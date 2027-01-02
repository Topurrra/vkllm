#include "models/public/decoder_layers.h"
#include <math.h>
#include <stdio.h>

void decoder_hc(const DecoderWeights *m, HyperConn *hc, const char *prefix, int with_inj) {
    char n[160];
    snprintf(n, sizeof n, "%s.hc_norm.weight", prefix); hc->norm = m->vector(m->source, n);
    snprintf(n, sizeof n, "%s.input_mix_weight_down.weight", prefix); hc->down = m->matrix(m->source, n, 1);
    snprintf(n, sizeof n, "%s.input_mix_weight_up.weight", prefix); hc->up = m->matrix(m->source, n, 1);
    if (with_inj) { snprintf(n, sizeof n, "%s.block_inject_weight.weight", prefix); hc->inj = m->matrix(m->source, n, 1); }
}
void decoder_layer(const DecoderWeights *m, Layer *L, const char *pre, int full) {
    char n[200];
    L->full = full != 0; L->window = full == 2 ? m->c[C_WINDOW] : 0;
    L->idx = -1; L->kv_src = -1; L->hd = m->c[C_HEAD_DIM]; L->nkv = m->c[C_KV_HEADS]; L->rot = m->c[C_ROT_DIM];
#define M(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = m->matrix(m->source, n, 1)
#define F(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = m->vector(m->source, n)
#define FO(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = m->has(m->source, n) ? m->vector(m->source, n) : NULL   /* optional */
    if (m->nemochonk) {
        F(in_norm, "input_layernorm.weight");
        F(nc_ar, "nc.attn_read"); F(nc_aw, "nc.attn_write"); F(nc_am, "nc.attn_mix");
        if (full) {
            M(q, "self_attn.q_proj.weight"); M(k, "self_attn.k_proj.weight");
            M(v, "self_attn.v_proj.weight"); M(o, "self_attn.o_proj.weight");
            FO(q_norm, "self_attn.q_norm.weight"); FO(k_norm, "self_attn.k_norm.weight");
            snprintf(n, sizeof n, "%sself_attn.indexer.index_qk_proj.weight", pre);
            L->has_idx = m->has(m->source, n);
            L->nc_dsa_reuse = !L->has_idx;
            if (L->has_idx) {
                M(idx_qk, "self_attn.indexer.index_qk_proj.weight");
                snprintf(n, sizeof n, "%sself_attn.indexer.wk.weight", pre);
                L->nc_idx_wk = m->matrix(m->source, n, 0);
                M(nc_idx_head, "self_attn.indexer.head_weights.weight");
                FO(nc_idx_qin_w, "self_attn.indexer.q_input_norm.weight");
                FO(nc_idx_qin_b, "self_attn.indexer.q_input_norm.bias");
                FO(idx_kn, "self_attn.indexer.k_layernorm.weight");
                FO(idx_qn, "self_attn.indexer.k_layernorm.bias");
            }
        } else {
            M(qkv, "linear_attn.in_proj_qkv.weight"); M(z, "linear_attn.in_proj_z.weight");
            M(b, "linear_attn.in_proj_b.weight"); M(a, "linear_attn.in_proj_a.weight");
            M(out, "linear_attn.out_proj.weight");
            F(conv_w, "linear_attn.conv1d.weight"); F(A_log, "linear_attn.A_log");
            F(dt_bias, "linear_attn.dt_bias"); F(gnorm, "linear_attn.norm.weight");
        }
        snprintf(n, sizeof n, "%smlp.gate.weight", pre);
        if (m->has(m->source, n)) {
            L->moe = 1; L->nc_has_ffn = 2;
            F(post_norm, "post_attention_layernorm.weight");
            F(nc_fr, "nc.ffn_read"); F(nc_fw, "nc.ffn_write"); F(nc_fm, "nc.ffn_mix");
            FO(nc_sr, "nc.shared_read"); FO(nc_sh_norm, "mlp.shared_norm.weight");
            M(router, "mlp.gate.weight");
            FO(router_bias, "mlp.gate.e_score_correction_bias");
            M(nc_lat_in, "mlp.latent_in.weight"); M(nc_lat_out, "mlp.latent_out.weight");
            F(nc_lat_norm, "mlp.latent_norm.weight");
            M(ex_gate_up, "mlp.experts.gate_up_proj"); M(ex_down, "mlp.experts.down_proj");
            snprintf(n, sizeof n, "%smlp.shared_expert.up_proj.weight", pre);
            if (m->has(m->source, n)) { M(sh_up, "mlp.shared_expert.up_proj.weight"); M(sh_down, "mlp.shared_expert.down_proj.weight"); }
        } else {
            snprintf(n, sizeof n, "%smlp.up_proj.weight", pre);
            if (m->has(m->source, n)) {
                L->moe = 0; L->nc_has_ffn = 1;
                F(post_norm, "post_attention_layernorm.weight");
                F(nc_fr, "nc.ffn_read"); F(nc_fw, "nc.ffn_write"); F(nc_fm, "nc.ffn_mix");
                M(mlp_up, "mlp.up_proj.weight"); M(mlp_down, "mlp.down_proj.weight");
                L->inter = (int)L->mlp_up.rows;
            } else {
                L->moe = 0; L->nc_has_ffn = 0;
            }
        }
        return;
    }
    if (m->HCn > 1) {
        snprintf(n, sizeof n, "%sattn_hyper_connection", pre); decoder_hc(m, &L->attn_hc, n, 1);
        snprintf(n, sizeof n, "%smlp_hyper_connection", pre); decoder_hc(m, &L->mlp_hc, n, 1);
    } else {
        F(in_norm, "input_layernorm.weight"); F(post_norm, "post_attention_layernorm.weight");
    }
    if (full) {
        int is_mla = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 32);
        if (is_mla) {
            M(o, "self_attn.o_proj.weight");
            snprintf(n, sizeof n, "%sself_attn.q_a_proj.weight", pre);
            if (m->has(m->source, n)) {
                M(mla_qa, "self_attn.q_a_proj.weight");
                F(mla_qa_norm, "self_attn.q_a_layernorm.weight");
                M(mla_qb, "self_attn.q_b_proj.weight");
            } else {
                M(q, "self_attn.q_proj.weight");
            }
            M(mla_kva, "self_attn.kv_a_proj_with_mqa.weight");
            FO(mla_kva_norm, "self_attn.kv_a_layernorm.weight");
            M(mla_kb, "self_attn.k_b_proj.weight");
            M(mla_vb, "self_attn.v_b_proj.weight");
        } else {
            M(q, "self_attn.q_proj.weight"); M(o, "self_attn.o_proj.weight");
            if (m->scalar_gate || m->muse) { M(attn_gate, "self_attn.gate_proj.weight"); }
            if (m->gemma) { snprintf(n, sizeof n, "%sself_attn.k_proj.weight", pre); L->k = m->matrix(m->source, n, 0); snprintf(n, sizeof n, "%sself_attn.v_proj.weight", pre); L->v = m->matrix(m->source, n, 0); }   /* none in layers that share KV; no v_proj with keys = values */
            else { M(k, "self_attn.k_proj.weight"); M(v, "self_attn.v_proj.weight"); }
            FO(q_b, "self_attn.q_proj.bias"); FO(k_b, "self_attn.k_proj.bias"); FO(v_b, "self_attn.v_proj.bias"); FO(o_b, "self_attn.o_proj.bias");
            snprintf(n, sizeof n, "%sself_attn.q_norm.weight", pre);
            if (m->has(m->source, n)) { F(q_norm, "self_attn.q_norm.weight"); FO(k_norm, "self_attn.k_norm.weight"); }   /* MiniCPM5 has none; Gemma 4's sharing layers have no k_norm */
            snprintf(n, sizeof n, "%sself_attn.v_lambda", pre);
            if (m->has(m->source, n)) {
                const float *vl = m->vector(m->source, n);
                L->has_vres = 1;
                L->vres_lam = 1.0f / (1.0f + expf(-vl[0]));
            }
            snprintf(n, sizeof n, "%sself_attn.indexer.index_qk_proj.weight", pre);
            L->has_idx = m->c[C_IDX_HEADS] > 0 && m->has(m->source, n);
            if (L->has_idx) {
                M(idx_qk, "self_attn.indexer.index_qk_proj.weight");
                F(idx_qn, "self_attn.indexer.q_layernorm.weight"); F(idx_kn, "self_attn.indexer.k_layernorm.weight");
            }
        }
    } else if (m->short_conv) {
        M(short_in,"shortconv.in_proj.weight");
        M(short_out,"shortconv.out_proj.weight");
        F(short_conv,"shortconv.conv.weight");
    } else {
        M(qkv, "linear_attn.in_proj_qkv.weight"); M(z, "linear_attn.in_proj_z.weight");
        M(b, "linear_attn.in_proj_b.weight"); M(a, "linear_attn.in_proj_a.weight");
        M(out, "linear_attn.out_proj.weight");
        F(conv_w, "linear_attn.conv1d.weight"); F(A_log, "linear_attn.A_log");
        F(dt_bias, "linear_attn.dt_bias"); F(gnorm, "linear_attn.norm.weight");
    }
    snprintf(n, sizeof n, "%smlp.gate.weight", pre);
    L->moe = m->c[C_EXPERTS] > 0 && m->has(m->source, n);   /* MiniCPM5: the first layer is dense */
    if (L->moe) {
        M(router, "mlp.gate.weight");
        snprintf(n, sizeof n, "%smlp.shared_expert_gate.weight", pre); L->shared_gate = m->matrix(m->source, n, 0);
        snprintf(n, sizeof n, "%smlp.gate.e_score_correction_bias", pre);
        L->router_bias = m->has(m->source, n) ? m->vector(m->source, n) : NULL;
        int req_sh = m->c[C_SHARED_INTER] > 0;
        snprintf(n, sizeof n, "%smlp.shared_expert.gate_proj.weight", pre); L->sh_gate = m->matrix(m->source, n, req_sh);
        snprintf(n, sizeof n, "%smlp.shared_expert.up_proj.weight", pre); L->sh_up = m->matrix(m->source, n, req_sh);
        snprintf(n, sizeof n, "%smlp.shared_expert.down_proj.weight", pre); L->sh_down = m->matrix(m->source, n, req_sh);
        M(ex_gate_up, "mlp.experts.gate_up_proj"); M(ex_down, "mlp.experts.down_proj");
        snprintf(n, sizeof n, "%smlp.experts.cold_gate_up_proj", pre); L->ex_cold_gu = m->matrix(m->source, n, 0);
        snprintf(n, sizeof n, "%smlp.experts.cold_down_proj", pre); L->ex_cold_dn = m->matrix(m->source, n, 0);
        if (m->gemma) {
            FO(router_scale, "mlp.router.scale");
            FO(per_expert_scale, "mlp.router.per_expert_scale");
            FO(pre_ffn_norm2, "pre_feedforward_layernorm_2.weight");
            FO(pf_norm1, "post_feedforward_layernorm_1.weight");
            FO(pf_norm2, "post_feedforward_layernorm_2.weight");
        }
    } else {
        M(mlp_gate, "mlp.gate_proj.weight"); M(mlp_up, "mlp.up_proj.weight"); M(mlp_down, "mlp.down_proj.weight");
        FO(gate_b, "mlp.gate_proj.bias"); FO(up_b, "mlp.up_proj.bias"); FO(down_b, "mlp.down_proj.bias");
        L->inter = (int)L->mlp_gate.rows;
    }
    if (m->scalar_gate || m->muse) {
        F(pa_norm, "post_attn_out_norm.weight"); F(pf_norm, "post_ffn_out_norm.weight");
    } else if (m->gemma) {
        FO(pa_norm, "post_attn_out_norm.weight"); FO(pf_norm, "post_ffn_out_norm.weight");
        snprintf(n, sizeof n, "%slayer_scalar", pre);
        L->scalar = m->has(m->source, n) ? m->vector(m->source, n)[0] : 0.0f;
        if (m->c[C_G_PLE]) { M(ple_gate, "per_layer_input_gate.weight"); M(ple_proj, "per_layer_projection.weight"); F(ple_norm, "post_per_layer_input_norm.weight"); }
    }
#define C(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = m->matrix(m->source, n, 0)
    C(c_in, "cols.attn_in"); C(c_out, "cols.attn_out"); C(c_gu, "cols.gate_up"); C(c_down, "cols.down");
#undef C
#undef M
#undef F
#undef FO
}
