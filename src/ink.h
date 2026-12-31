/* Loop graph CPU state and workspaces. */
#pragma once
#include "models/public/decoder_layers.h"
typedef struct Ink Ink;

typedef struct { uint16_t *kc, *vc; float *conv, *conv_snap; } InkVisit;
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
    const float *visit_cvec[INK_MAXV];
    int visit_cvec_k[INK_MAXV];
};


void decoder_loop_weights(const DecoderWeights *source, const VkllmHeader *header,
                          Ink *loop, Layer *layers);
