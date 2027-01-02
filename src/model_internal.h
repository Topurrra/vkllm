/* Private session ownership. Backends receive borrowed operation descriptions. */
#pragma once
#include "model.h"
#include "operations/public/quant_math.h"
#include "operations/public/cpu_caps.h"
#include "memory/public/prefetch.h"
#include "operations/public/layer_graph.h"
#include "platform.h"
#include "gpu.h"
#include "backends/public/graph.h"

/* Inkling-2 (looped MoE): see model_inkling2.inc */
typedef struct Ink Ink;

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
    float best_margin;                        /* top-1 minus top-2 score margin of the last draft row */
    int hc_chain;                             /* allow multi-step 4-stream HC MTP chaining (VKLLM_MTP_HC_CHAIN) */
    float hc_margin, moe_margin;              /* minimum score margin to chain further drafts */
} Mtp;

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
void model_prefetch_layer_experts(Model *m, int layer, int rows);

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
struct LutPlan;
int moe_trace_begin(Model *m, const char *mode, const char *path);
GpuGraph *session_graph(Model *m);
int session_upload(Model *m);
const struct LutPlan *model_lut_plan(const Model *m);
void moe_stage(Model *m,const char *name,int rows,int width,const float *values);
void moe_trace_rows(Model *m, int layer, int rows, const float *residual, int allow_fixed,const float *router);
int moe_trace_end(Model *m);
int model_hc_precision(Model *m,int full);
void model_gple_prepare_one(Model *m, int token);
void model_draft_note_one(Model *m, int pos, int token);

struct Model {
#ifdef VKLLM_METAL
    struct AppleCompute *apple;
    int apple_head_only;
#endif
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
    struct LoraRuntime *lora; int lora_active; /* Wave ML2: universal runtime LoRA adapters (CPU + Vulkan GPU) */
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
    struct AutoCopy *ac;                                             /* request-local universal copy-ahead drafter */
    int copy_on, syntax_spec;                 /* copy-ahead guesses (see copy_ahead) and syntax-aware indentation continuation */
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
    float *cvec_buf; float *cvec_dyn; float cvec_scale; int cvec_mode, cvec_n;   /* control vector (see model_open / model_cvec_set) */
    float *hid_dump;                          /* test/tool hook: last row of every layer's output (NL x D) */
    RawFile raw; int engram_direct;
    struct WeightIO *weight_io;              /* immutable CPU weight cache + current-window Engram telemetry, never snapshotted */
    ModelStopFn weight_stop; void *weight_stop_user; /* borrowed only across forward_chunk */
    float *inv_freq;
    char *chat_system;                        /* default system prompt of the chat template ("chat.default_system" tensor; Llama-style models), or NULL */
    int gemma, si, muse, embed_rms_norm, nemochonk, vres, gelu, hdm, nkvm, imax; /* Gemma 4 / Superintelligence-1 / Muse-Glimmer / NemoChonk */
    float embed_scale, softcap, post_norm_eps, muse_out_mul; /* Gemma 4 / Muse-Glimmer: embed scale, logit softcap, sandwich post-norm eps, logit output multiplier */
    /* P3.2 Mistral-5 NemoChonk runtime parameters & scratch */
    int nc_streams, nc_gdp_nupd, nc_dsa_topk, nc_latent, nc_shortcut_pos1;
    float nc_routed_scale, nc_sqrelu_cap, nc_beta_scale;
    const float *nc_head_read;
    float *NC_H, *NC_PRE, *NC_LAT, *NC_IDX_W, *NC_DSA_SC;
    int *NC_DSA_SEL, *NC_DSA_NSEL;
    const float *inv_freq_g;                  /* Gemma 4: RoPE table of the global layers (the model's inv_freq is the sliding layers') */
    int gple_dim;                             /* Gemma 4 E-models: width of the per-layer embeddings (0 = none) */
    QMat gple_embed, gple_proj; const float *gple_norm; float *PLI, *PLP, *PG;   /* their table (vocab x layers * width), projection, norm and the scratch rows */
    int qgate;                                /* q_proj also outputs the attention output gate (Qwen3.5 / Qwen4 / MiniCPM5-MoE: 2*hd per head); Llama: 0 */
    float attn_mul;                           /* multiplies the attention scores' 1/sqrt(hd) (YaRN's attention factor squared; 1 = none) */
    int ctx, B, Bcap, nthreads, HCn, W;
    int kvt, kv_row, kv_frontier; double kv_gb, kv_f16_gb; int kv_auto;   /* key/value cache format (KV_F16 / KV_Q8 / KV_Q4 / KV_BIPHASIC), bytes per row, frontier ring slots, size at full context */
    /* Task 4.6.1: Quest page selection + SSD-backed paged KV (all off with the defaults) */
    int qsp, qnbl, qhot, qsel_w;             /* pages selected per decode, pages per layer (16 tokens), hot page budget, quest list width */
    int qssd;                                /* 1: cold pages spill to kfile */
    KVFile kfile;                            /* the spill file (platform.h) */
    char *qpath;                             /* its path (kv_ssd; NULL = off) */
    uint64_t qoff[MAX_LAYERS];               /* per-layer offset of its pages in the spill file */
    int *qsel, *qnsel;                       /* quest: selected token positions of the decode row / row counts */
    float *qscore;                           /* quest: per-page score scratch */
    int pos, slot0;
    int mla, mla_q_rank, mla_kv_rank, mla_nope, mla_rope, mla_v_dim, mla_n_group, mla_topk_group;
    float mla_scale;
    float *mla_q, *mla_qa, *mla_kva, *mla_qnope, *mla_qabs, *mla_qpe, *mla_olat, *mla_vout;
    int kv_base_lo, batch_decode, batch_max_slot;
    int batch_meta[8 * 4];
    int *hist, *rp, *nrp;                     /* token ids, RoPE positions and next text position, per slot */
    int snap_n, spec_base;
    int df_replay, q8_min_context;  /* opt-in CPU experiments, fixed for this load */
    uint16_t last_cpu_ex[MAX_LAYERS][8];
    uint8_t last_cpu_ex_n[MAX_LAYERS];
    int ex_prefetch;
    int lut_mode, lut_prec;
    float *mtp_dump;                          /* test hook: logits of every MTP row */
    float *lastx; int nlastx;                 /* final hidden rows behind the last logits (for model_rescore) */
    GpuGraph dispatch;
    Gpu *gpu; int gpu_first, gpu_last;        /* layers [gpu_first, gpu_last) run on the GPU */
    /* Per-model CPU dispatch workspace, never part of a conversation snapshot. */
    struct MMJob *moe_jobs;
    /* scratch */
    float *H, *normed, *mid, *upb, *X, *Y, *inj, *injraw, *tmp;
    int8_t *qa, *qb; float *qad, *qbd;
    float *QKV, *Z, *BA, *CORE;
    float *QP, *KP, *VP, *V0, *IDX, *QH, *IQ, *AO; int *sel; int *nsel; float *tscore;
    float *RL, *SG, *Xs, *GU, *Hs, *DS; int *slot_tok; float *slot_w; int *ex_count, *ex_start; int *topi; float *topw;
    float *E, *KB, *VB, *GV;
    float *hidrows, *cat2;
    uint8_t *iobuf;
};

void model_ink_moe_cpu(Model *m, int ip, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out);
