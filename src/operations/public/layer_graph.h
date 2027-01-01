/* Borrowed operation data. The session owns weight storage, history and
   scratch. No tokenizer, mapped-file owner, device objects or CLI options. */
#pragma once
#include "core/public/graph_dims.h"
#include "core/public/weight_layout.h"

typedef struct { const float *norm; QMat down, up, inj; } HyperConn;

typedef struct {
    int full, has_idx, moe;
    QMat short_in, short_out;
    const float *short_conv; /* causal depthwise taps [hidden, kernel] */
    int window;                               /* sliding-window attention: only the last `window` positions are visible (0 = all) */
    int kv_ring;                              /* SWA KV ring buffer capacity in physical slots (0 = full ctx linear cache) */
    HyperConn attn_hc, mlp_hc;                /* hyper-connections (Qwen4) */
    const float *in_norm, *post_norm;         /* plain pre-norms (Qwen3.5) */
    /* Gated DeltaNet */
    QMat qkv, z, b, a, out;
    const float *conv_w, *A_log, *dt_bias, *gnorm;
    /* attention */
    QMat q, k, v, o, idx_qk, attn_gate;
    QMat mla_qa, mla_qb, mla_kva, mla_kb, mla_vb; /* DeepSeek MLA: compressed query/KV projections and absorbed k_b/v_b */
    const float *mla_qa_norm, *mla_kva_norm;
    const float *q_norm, *k_norm, *idx_qn, *idx_kn;
    const float *router_bias;   /* MiniCPM5: added to the expert scores when choosing (not when weighting) */
    const float *q_b, *k_b, *v_b, *o_b;          /* Llama / Qwen2 style attention biases (NULL = none); q_b has one value per q_proj output row */
    const float *gate_b, *up_b, *down_b;         /* dense MLP biases (Llama mlp_bias; NULL = none) */
    /* MLP: experts or dense */
    QMat router, shared_gate, sh_gate, sh_up, sh_down, ex_gate_up, ex_down;
    QMat ex_cold_gu, ex_cold_dn;              /* P2.3 --slim-moe cold-tier routed experts (NULL data when unslimmed) */
    const int64_t *ex_tier;                   /* mmap-backed [E]: >=0 hot idx in ex_gate_up/down, <0 -(cold_idx+1) in ex_cold_* */
    uint32_t had_mask, had_block, had_seed;   /* P2.2/P2.3 Hadamard rotation bitmask, block size (32/64/128/256), base seed */
    QMat mlp_gate, mlp_up, mlp_down;
    /* the same weights stored column by column, for input skipping (optional, made by
       tools/requant.py --columns): attention/DeltaNet input projections (fused), output
       projection, MLP gate+up (fused), MLP down */
    QMat c_in, c_out, c_gu, c_down;
    /* per-conversation state */
    float *conv_ring;                         /* DeltaNet: recent inputs of the short convolution, by position */
    float *S, *S_snap;                        /* DeltaNet: nv x dk x dv recurrent memory (+ copies for undo) */
    uint8_t *kc, *vc;                         /* attention: key/value cache, one row per position and kv head (m->kv_row bytes; see kv_type) */
    float *idx_raw, *idx_comp;                /* indexer: raw keys (ring by position), compressed block keys */
    int *rp;                                  /* RoPE positions of each cache slot (3 ints: t, h, w) */
    int gpu;                                  /* this layer's dense part (attention / DeltaNet / router / shared expert) runs on the GPU */
    int gpu_experts;                          /* its routed experts are resident in GPU memory too */
    const float *cvec; int cvec_k;            /* control vector: cvec_k directions applied to this layer's output */
    /* attention geometry of this layer (the model's values, except for Gemma 4, whose global layers have wider heads) */
    int idx;                                  /* layer number (-1: the MTP layer) */
    int hd, nkv, rot, kv_row;                 /* head size, KV heads, rotated dims, bytes of one cache row */
    const float *inv;                         /* RoPE table (NULL = the model's) */
    float scale;                              /* score multiplier (0 = attn_mul / sqrt(hd); Gemma 4: 1) */
    int kv_src;                               /* >= 0: reads the key/value cache of that layer (Gemma 4 KV sharing; no k / v projections here) */
    /* Task 4.6.1: Quest sparse pages / SSD-backed paged KV (NULL / 0 with the default settings) */
    float *kmin, *kmax;                       /* per-KV-head min/max key envelope of each full 16-token page (nkv x qnbl x hd) */
    uint8_t *pfill, *res;                     /* tokens written in the page so far / resident-page bitmap (qnbl bytes each) */
    int qpb;                                  /* bytes of one page record in the spill file (K rows then V rows); 0 = unpaged, RAM-only */
    int vnorm, k_eq_v;                        /* Gemma 4: values are RMS-normalised (no weight); the value is the key projection (no v_proj) */
    int has_vres; float vres_lam;             /* Value Residual (Superintelligence-1): V = (1 - lam) * V + lam * V0 before KV cache write */
    int inter;                                /* dense MLP width of this layer */
    const float *pa_norm, *pf_norm;           /* Gemma 4: norms on the attention / MLP output before it joins the residual */
    const float *router_scale, *router_scale_eff, *per_expert_scale; /* Gemma 4 MoE: router input scale (pre-baked /sqrt(D)-1) and per-expert multiplier */
    const float *pre_ffn_norm2, *pf_norm1, *pf_norm2;                /* Gemma 4 MoE: parallel dense/routed sandwich norms */
    float scalar;                             /* Gemma 4: the residual stream is multiplied by this after the layer (0 = none) */
    QMat ple_gate, ple_proj; const float *ple_norm;   /* Gemma 4 E-models: per-layer embedding gate / projection / norm */
    /* P3.2 Mistral-5 NemoChonk (GFLAG_NEMOCHONK): 3-stream wide_residual, 3-Householder GDP, DSA, latent MoE */
    int nc_has_ffn, nc_dsa_reuse; /* nc_has_ffn: 0=mixer-only, 1=dense clamped-sqrelu, 2=latent MoE + shared */
    const float *nc_ar, *nc_aw, *nc_am, *nc_fr, *nc_fw, *nc_fm, *nc_sr; /* 3-stream read/write/mix vectors */
    const float *nc_sh_norm, *nc_lat_norm;                              /* shared-expert pre-norm [D] & latent out norm [latent] */
    const float *nc_idx_qin_w, *nc_idx_qin_b;                           /* DSA indexer q_input_norm [D] weight & bias */
    QMat nc_idx_wk, nc_idx_head, nc_lat_in, nc_lat_out;                 /* DSA indexer wk [id, D], head weights [ih, D], latent bottleneck */
} Layer;

typedef struct {
    const float *in_norm, *post_norm, *q_norm, *k_norm;
    QMat q, k, v, o, gate, up, down;
    const float *ac_base, *mc_base;      /* v2 conv base kernels [2][K][H], f32 */
    QMat ac_proj, mc_proj;               /* v2 conv kernel_projection */
    uint16_t *kc, *vc;                   /* CPU draft K/V, modulo ring_rows if enabled */
    int ring_rows;
    int full;                            /* full attention (no sliding window) */
} DLayer;

/* A draft invocation borrows its layer array and target capture plan.
   CPU-only workspaces and the mapped directory stay private. */
typedef struct {
    int present, on, v2, H, NL, nh, nkv, hd, I, ncap, window, conv_k, conv_group, rot;
    float eps;
    QMat fc;
    const float *hidden_norm, *norm;
    const DLayer *L;
    const int *cap_after, *cap_attn;
    float *feat, *inv_freq;
    int feat_w;
} DraftGraph;

#define INK_MAXV 128
#define INK_POOL 32   /* most block streams a loop of any supported depth starts (passes x blocks per pass) */
enum { INK_CTL_Q, INK_CTL_K, INK_CTL_V, INK_CTL_FFN };

typedef struct {
    int swa, nres;                                       /* local attention layer; queries of the attention mix (0 = none) */
    const float *attn_norm, *q_inp_norm, *k_inp_norm, *v_inp_norm, *ffn_norm;
    QMat wq, wk, wv, wo, wgate, wrel, wsink, kcp, vcp;
    const float *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *post_conv, *ffn_conv, *attn_res, *ffn_res;
    QMat router, ex_gate_up, ex_down; const float *router_bias;
    QMat ex_cold_gu, ex_cold_dn;
    const int64_t *ex_tier;
    uint32_t had_mask, had_block, had_seed;
    int looped; const float *msg_query; QMat cdown[4], cgain[4], cforget[4];
} InkLayer;
#define INK_NCV 4
#define INK_EPS 1e-6f

typedef struct {
    int NP, start, end, passes, nvis, block, swa, nrel, extent, log_floor, nch, nh, nkv, hd, D, MI, K, B, E;
    float situ_b, situ_lb, qk_clip, rel_clip_max, alpha, softcap, scale_w;
    const float *embed_norm, *out_res, *out_norm;
    const InkLayer *L;
    const float *const *visit_cvec;
    const int *visit_cvec_k;
} LoopGraph;

enum { MOE_STAGE_ROWS=8, MOE_STAGE_WIDTH=65536 };
