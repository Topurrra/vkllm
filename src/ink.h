/* Inkling-2 weights and buffers, shared by the CPU forward pass (model_inkling2.inc) and the GPU backend (gpu_vk.c). */
#pragma once
#include "model_internal.h"

#define INK_MAXV 128
#define INK_POOL 32   /* most block streams a loop of any supported depth starts (passes x blocks per pass) */
enum { INK_CTL_Q, INK_CTL_K, INK_CTL_V, INK_CTL_FFN };

typedef struct {
    int swa, nres;                                       /* local attention layer; queries of the attention mix (0 = none) */
    const float *attn_norm, *q_inp_norm, *k_inp_norm, *v_inp_norm, *ffn_norm;
    QMat wq, wk, wv, wo, wgate, wrel, wsink, kcp, vcp;
    const float *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *post_conv, *ffn_conv, *attn_res, *ffn_res;
    QMat router, ex_gate_up, ex_down; const float *router_bias;
    int looped; const float *msg_query; QMat cdown[4], cgain[4], cforget[4];
} InkLayer;
typedef struct { uint16_t *kc, *vc; float *conv; } InkVisit;
struct Ink {
    int NP, start, end, passes, nvis, block, swa, nrel, extent, log_floor, nch, nh, nkv, hd, D, MI, K, B, E;
    float situ_b, situ_lb, qk_clip, rel_clip_max, alpha, softcap, scale_w;
    const float *embed_norm, *out_res, *out_norm;
    InkLayer L[MAX_LAYERS];
    InkVisit V[INK_MAXV];
    /* work buffers (B rows) */
    float *cur[2], *pre, *bank_out, *bank_outn, *curn, *pool[INK_POOL]; int npool;
    float *in[3], *xn[3], *Q, *Kb, *Vb, *Kc, *Vc, *Rb, *dynK, *dynV, *Sk, *AO, *Gt, *Ob, *Oc, *Ff, *mixed, *msg, *msgc;
    float *gin, *g64, *gain, *forget, *tau, *tmp1;
    int cur_il, dbg_margin; float *min_margin; int *min_visit;   /* debugging (VKLLM_INK_MARGIN): smallest router margin per token */
    int gpu_on;      /* the visits run on the GPU (gpu_vk.c); the CPU keeps the embedding, the output matrix and the experts the GPU does not hold */
    int stop_after;  /* debugging (VKLLM_INK_STOP=n): run only n visits and write the layer output instead of the logits */
};

#define INK_NCV 4
#define INK_EPS 1e-6f

/* Hybrid GPU path: the routed experts of the T rows of X (topi / topw) whose cpu flag is set (NULL = all) of physical layer ip; out = T x D */
void model_ink_moe_cpu(Model *m, int ip, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out);
