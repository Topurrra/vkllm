/* Internal layout of a loaded model, shared by the CPU forward pass (model.c) and the GPU backend. */
#pragma once
#include "model.h"
#include "kernels.h"
#include "platform.h"
#include "gpu.h"

#define MAX_LAYERS 256
#define RING_EXTRA (SPEC_MAX + 4)   /* extra history slots so undone draft tokens never clobber needed ones */

typedef struct { const float *norm; QMat down, up, inj; } HyperConn;

/* Inkling-2 (looped MoE): see model_inkling2.inc */
typedef struct Ink Ink;

typedef struct {
    int full, has_idx, moe;
    QMat short_in, short_out;
    const float *short_conv; /* causal depthwise taps [hidden, kernel] */
    int window;                               /* sliding-window attention: only the last `window` positions are visible (0 = all) */
    HyperConn attn_hc, mlp_hc;                /* hyper-connections (Qwen4) */
    const float *in_norm, *post_norm;         /* plain pre-norms (Qwen3.5) */
    /* Gated DeltaNet */
    QMat qkv, z, b, a, out;
    const float *conv_w, *A_log, *dt_bias, *gnorm;
    /* attention */
    QMat q, k, v, o, idx_qk, attn_gate;
    const float *q_norm, *k_norm, *idx_qn, *idx_kn;
    const float *router_bias;   /* MiniCPM5: added to the expert scores when choosing (not when weighting) */
    const float *q_b, *k_b, *v_b, *o_b;          /* Llama / Qwen2 style attention biases (NULL = none); q_b has one value per q_proj output row */
    const float *gate_b, *up_b, *down_b;         /* dense MLP biases (Llama mlp_bias; NULL = none) */
    /* MLP: experts or dense */
    QMat router, shared_gate, sh_gate, sh_up, sh_down, ex_gate_up, ex_down;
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
    int inter;                                /* dense MLP width of this layer */
    const float *pa_norm, *pf_norm;           /* Gemma 4: norms on the attention / MLP output before it joins the residual */
    float scalar;                             /* Gemma 4: the residual stream is multiplied by this after the layer (0 = none) */
    QMat ple_gate, ple_proj; const float *ple_norm;   /* Gemma 4 E-models: per-layer embedding gate / projection / norm */
} Layer;

typedef struct {
    QMat key, value;
    const float *norm_key, *norm_query, *norm_conv, *conv_w;
    int64_t mult[8], head_size[64], head_off[64];
    int n_heads, head_dim, nslot;
    QMat table;                               /* the Engram table, as mapped in memory */
    uint64_t table_file_off;
    float *ring;                              /* recent inputs of the dilated convolution, by position */
} Ple;

typedef struct {
    int present, on, hc, HW;                  /* HW: width of the main model's hidden state it reads */
    QMat fc, e_proj, h_proj;
    const float *enorm, *hnorm, *norm;
    HyperConn mixer;
    Layer L;
    int pos;                                  /* MTP cache slots filled (slot s = main position s) */
    float *pend; int have_pend;               /* hidden state of the last main row, waiting for its next token */
    float *spec_hid;                          /* hidden states of the rows of the last verification */
    float *chain;                             /* output hidden of the last MTP row (for drafting further) */
    int *rp;
    float *logits;
    int best;                                 /* the guess from the last row (its best word) */
} Mtp;

typedef struct {
    const float *in_norm, *post_norm, *q_norm, *k_norm;
    QMat q, k, v, o, gate, up, down;
    const float *ac_base, *mc_base;      /* v2 conv base kernels [2][K][H], f32 */
    QMat ac_proj, mc_proj;               /* v2 conv kernel_projection */
    uint16_t *kc, *vc;                   /* CPU draft K/V, modulo ring_rows if enabled */
    int ring_rows;
    int full;                            /* full attention (no sliding window) */
} DLayer;

typedef struct {
    int present, on, v2, ring_layers;
    int H, NL, nh, nkv, hd, I, block, mask, ncap, ids[8], window;
    int sel_rank, sel_topk, conv_k, conv_group, rot;
    float eps, theta;
    MappedFile mf;
    const VkllmTensor *dir; int ndir;
    QMat fc;
    const float *hidden_norm, *norm;
    DLayer L[16];
    QMat sel_proj, pred_cb, succ_cb;     /* v2 candidate selector */
    int pos;                             /* context rows in the KV cache */
    int cap_after[MAX_LAYERS], cap_attn[MAX_LAYERS], cap_final;   /* capture slot per layer, -1 none */
    float *feat; int feat_n, feat_w;     /* target features of the last forward (rows x ncap*D) */
    float *captmp;
    float *inv_freq;
    float *ctxproj, *x, *xn, *convx, *dyn, *q, *k, *v, *o, *gu, *hs, *logits, *hproj, *cb_a, *cb_b;
    int8_t *qa; float *qad; size_t qmax;
    float *scores; int scw;              /* attention softmax scratch, per thread */
} DFlash;

/* Hybrid GPU path: the routed experts of the T rows of `X` (topi / topw: T x top-k expert ids and
   weights) whose `cpu` flag is set (NULL = all), computed on the CPU. out = T x D weighted sum. */
void model_moe_cpu(Model *m, const Layer *L, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out);

struct Solospec {
    int rank, nmods, ln, has_head;   /* has_head: a litetree/ learned head is stored in the file (unused by this build) */
    float scale;                     /* alpha / r */
    int *slot;                       /* ln x 7: module of q, k, v, o, mlp_gate, mlp_up, mlp_down; -1 = this layer has none */
    uint32_t *ao, *bo;               /* f32 offsets of each module's A (rank x cols) and B (rows x rank) in Ab / Bb */
    int *mc, *mr;                     /* module input cols (the A dot runs over these) / output rows (the B blobs) */
    float *Ab, *Bb;
    float *t0;                       /* rank * pool_size(): per-thread A x scratch of the draft pass */
    float *lg;                       /* one row of logits for the draft argmax */
};
typedef struct Solospec Solospec;

/* Single plain CLI generation only. The diagnostic never owns model state. */
int moe_trace_begin(Model *m, const char *mode, const char *path);
enum { MOE_STAGE_ROWS=8, MOE_STAGE_WIDTH=65536 };
void moe_stage(Model *m,const char *name,int rows,int width,const float *values);
void moe_trace_rows(Model *m, int layer, int rows, const float *residual, int allow_fixed,const float *router);
int moe_trace_end(Model *m);
int model_hc_precision(Model *m,int full);

struct Model {
    int c[C_COUNT];
    struct MoeTrace *moe_trace;
    int moe_stages, moe_hc;
    int lfm2, lfm3; /* lfm2 denotes the shared Liquid graph, lfm3 its gated variant */
    int cli_chain;
    float *hc_work;             /* optional per-worker full-activation tile */
    int hc_measured;
    uint64_t hc_projections;
    struct LoopRes *loopres;          /* graph scratch only; state lives in layers[visit] */
    struct Solospec *ss; int ss_on;   /* the adapter delta is applied while ss_on (the draft pass only) */
    float eps, theta;
    MappedFile mf;
    const VkllmTensor *dir; int ndir;
    Tokenizer tok;
    QMat embed, lm_head;
    QMat head2; int head_c, head_capacity, draft_c;          /* 2-bit copy of lm_head and candidates kept (two-step scoring) */
    float skip, skip_min;                     /* input skipping level (0 = off); the smallest share worth it */
    int *sk_idx, sk_cs; float *sk_c, *sk_abs, *sk_y;
    float *sk_part; size_t sk_ps;   /* each share's partial sums */
    int *cand, *ncand, *mcand, *hsel; float *candv, *mcandv, *cthr;
    int draft_v, *dx, ndx; uint8_t *dseen;    /* draft words: ids < draft_v, plus the rarer ones seen (dx) */
    struct DraftWordsPilot *words_pilot;       /* request-local only, never serialized */
    /* Pre-note bookmarks for short plain-KV rewinds (e.g. an external draft).
       Transient, never serialized. pos1 == 0 is invalid. */
    struct { int pos1, ndx, total, novel; } draft_mark[SPEC_MAX + 1];
    int verify_cap;  /* final placement's undo capacity in guesses; -1 if unsupported */
    int spec_rows; uint8_t spec_embed[SPEC_MAX + 1]; /* open verification; 0 rows means closed */
    int dn_tot, dn_new, d_strict;             /* words seen in the chat, how many were new rarer ones; test flag */
    struct CopyIndex *ci; int ci_active, ci_floor, ci_last, ci_full; /* request-local: not copied into slot/disk snapshots */
    int copy_on;                              /* copy-ahead guesses (see copy_ahead) */
    int copy_max, copy_strong;                /* DFlash + copy-ahead: longest copy block; match length that prefers the copy */
    int copy_last, copy_full;                 /* the last DFlash step's copy block (0 = none); it was accepted whole */
    int copy_cap;                             /* DFlash + copy-ahead: longest copy now (doubles after a copy accepted whole, halves after one that was not) */
    int df_gpu;                               /* the DFlash draft runs in GPU memory (gpu_df_run) */
    int head_gpu, picked;                     /* the output head runs on the GPU; the last forward picked words there (picks) */
    int pick_K, pick_nban, pick_ban[4]; float pick_pen;
    Pick picks[SPEC_MAX + 1];
    float samp_temp, samp_topp, samp_u[SPEC_MAX + 2]; int drew, draws[4 * (SPEC_MAX + 1)];
    HyperConn final_hc; const float *final_norm;
    int jev_n; const float *jev_W, *jev_b, *jev_T; const int64_t *jev_rg; float jev_cap;   /* JEV decision head (jev_n = 0: none) */
    Ink *ink;                                 /* Inkling-2 weights, state and buffers (NULL for the other families) */
    Layer layers[MAX_LAYERS];
    Ple ple;
    Mtp mtp;
    DFlash df; int cap_slot, spec_cap; float *df_dump;
    float *cvec_buf; float cvec_scale; int cvec_mode, cvec_n;   /* control vector (see model_open) */
    float *hid_dump;                          /* test/tool hook: last row of every layer's output (NL x D) */
    RawFile raw; int engram_direct;
    struct WeightIO *weight_io;              /* immutable CPU weight cache + current-window Engram telemetry, never snapshotted */
    ModelStopFn weight_stop; void *weight_stop_user; /* borrowed only across forward_chunk */
    float *inv_freq;
    char *chat_system;                        /* default system prompt of the chat template ("chat.default_system" tensor; Llama-style models), or NULL */
    int gemma, gelu, hdm, nkvm, imax;         /* Gemma 4: on, GELU (tanh) MLP, the largest head size / KV heads / MLP width of any layer (buffer sizes) */
    float embed_scale, softcap;               /* Gemma 4: embeddings times sqrt(hidden); final logits = softcap * tanh(logits / softcap) (0 = none) */
    const float *inv_freq_g;                  /* Gemma 4: RoPE table of the global layers (the model's inv_freq is the sliding layers') */
    int gple_dim;                             /* Gemma 4 E-models: width of the per-layer embeddings (0 = none) */
    QMat gple_embed, gple_proj; const float *gple_norm; float *PLI, *PLP, *PG;   /* their table (vocab x layers * width), projection, norm and the scratch rows */
    int qgate;                                /* q_proj also outputs the attention output gate (Qwen3.5 / Qwen4 / MiniCPM5-MoE: 2*hd per head); Llama: 0 */
    float attn_mul;                           /* multiplies the attention scores' 1/sqrt(hd) (YaRN's attention factor squared; 1 = none) */
    int ctx, B, Bcap, nthreads, HCn, W;
    int kvt, kv_row; double kv_gb, kv_f16_gb; int kv_auto;   /* key/value cache format (KV_F16 / KV_Q8 / KV_Q4), bytes per row, its size at full context, and what f16 would take */
    /* Task 4.6.1: Quest page selection + SSD-backed paged KV (all off with the defaults) */
    int qsp, qnbl, qhot, qsel_w;             /* pages selected per decode, pages per layer (16 tokens), hot page budget, quest list width */
    int qssd;                                /* 1: cold pages spill to kfile */
    KVFile kfile;                            /* the spill file (platform.h) */
    char *qpath;                             /* its path (kv_ssd; NULL = off) */
    uint64_t qoff[MAX_LAYERS];               /* per-layer offset of its pages in the spill file */
    int *qsel, *qnsel;                       /* quest: selected token positions of the decode row / row counts */
    float *qscore;                           /* quest: per-page score scratch */
    int pos, slot0;
    int *hist, *rp, *nrp;                     /* token ids, RoPE positions and next text position, per slot */
    int snap_n, spec_base;
    int df_replay, q8_min_context;  /* opt-in CPU experiments, fixed for this load */
    float *mtp_dump;                          /* test hook: logits of every MTP row */
    float *lastx; int nlastx;                 /* final hidden rows behind the last logits (for model_rescore) */
    Gpu *gpu; int gpu_first, gpu_last;        /* layers [gpu_first, gpu_last) run on the GPU */
    /* Per-model CPU dispatch workspace, never part of a conversation snapshot. */
    struct MMJob *moe_jobs;
    /* scratch */
    float *H, *normed, *mid, *upb, *X, *Y, *inj, *injraw, *tmp;
    int8_t *qa, *qb; float *qad, *qbd;
    float *QKV, *Z, *BA, *CORE;
    float *QP, *KP, *VP, *IDX, *QH, *IQ, *AO; int *sel; int *nsel; float *tscore;
    float *RL, *SG, *Xs, *GU, *Hs, *DS; int *slot_tok; float *slot_w; int *ex_count, *ex_start; int *topi; float *topw;
    float *E, *KB, *VB, *GV;
    float *hidrows, *cat2;
    uint8_t *iobuf;
};

