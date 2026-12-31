#pragma once
#include "operations/public/layer_graph.h"

struct LutPlan;

/* Borrowed for one serialized model lifetime. The runtime refreshes cursor,
   scratch and placement at each entry. An implementation may retain this
   address until close, never a pointer to the application's Model. */
typedef struct GpuGraph {
    const int *c;
    const Layer *layers;
    int ctx, Bcap, W, HCn, hdm, nkvm, imax, gple_dim, kvt, kv_frontier;
    int slot0, pos, snap_n, gpu_first, gpu_last, head_gpu;
    int kv_base_lo, batch_decode, batch_max_slot;
    const int *batch_meta;
    int qgate, gelu, cvec_mode, mtp_present;
    float eps, post_norm_eps, attn_mul, cvec_scale, softcap, muse_out_mul, embed_scale;
    const float *inv_freq, *inv_freq_g, *final_norm;
    const int *nrp;
    int *rp, *topi, *hist;
    float *H, *X, *Y, *PLI, *topw;
    QMat embed, lm_head, gple_embed, gple_proj;
    const float *gple_norm;
    HyperConn final_hc;
    DraftGraph df;
    LoopGraph loop;
    const LoopGraph *ink;

    /* Operator semantics and opt-in routes granted by the validated graph.
       A grant still requires each backend's geometry and resource checks. */
    int short_conv, direct_gamma, scalar_gate, muse, nemochonk, separate_rope, post_norm, vres;
    int nc_streams, nc_gdp_nupd, nc_dsa_topk, nc_latent, nc_shortcut_pos1;
    float nc_routed_scale, nc_sqrelu_cap, nc_beta_scale;
    const float *nc_head_read;
    float *nc_h;
    int *nc_dsa_sel, *nc_dsa_nsel;
    int mla, mla_q_rank, mla_kv_rank, mla_nope, mla_rope, mla_v_dim, mla_n_group, mla_topk_group;
    float mla_scale;
    int packed_prompt, packed_gate, grouped_decode, wide_decode, residual_norm, greedy_replay;
    int lut_mode;
    const struct LutPlan *lut_plan;

    /* Callbacks consume ready host data synchronously. Expert work can overlap
       other queued device work. Do not re-enter the session or retain views. */
    void *user;
    void (*experts)(void *, const Layer *, int, const float *, const int *, const float *, const uint8_t *, float *);
    void (*loop_experts)(void *, int, int, const float *, const int *, const float *, const uint8_t *, float *);
    void (*prefetch_layer)(void *, int layer, int rows);
    int moe_stages, moe_hc;
    void (*stage)(void *, const char *, int, int, const float *);
    void (*trace)(void *, int, int, const float *, int, const float *);
} GpuGraph;
