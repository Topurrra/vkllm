/* The Qwen "DeltaNet hybrid" family: Qwen4-35B-A3B (with hyper-connections, Engram and a
   sparse attention indexer) and the smaller Qwen3.5 / Qwen3.6 models (0.8B ... 27B dense,
   35B-A3B MoE). One engine, with each architectural feature switched on by the model file. */
#pragma once
#include <stdint.h>
#include "tokenizer.h"
#include "kernels.h"
#include "session_caps.h"

/* ---- .vklm file layout (written by tools/convert.py) ---- */
#define VKLLM_MAGIC "VKLLM001"
#define Q4PC_MAGIC "QWEN4PC1"   /* the old magic: files made before the rename (.q4pc) load as they are */
#define VKLLM_VERSION 2
/* Isolated manual CPU artifact. Keep the generic metadata/Auto/draft reader cap
   above at 2; only the checked target loader and xray know this v3 subtype. */
#define VKLLM_DENSE_PILOT_VERSION 3
#define VKLLM_CFG_N 64
typedef struct {
    char magic[8];
    uint32_t version, n_tensors;
    uint64_t dir_offset, tok_offset, tok_size;
    int32_t cfg[VKLLM_CFG_N];
    float rms_eps, rope_theta;
    uint8_t layer_types[256];          /* 0 = Gated DeltaNet, 1 = full (gated) attention, 2 = sliding-window attention (Llama-style: C_WINDOW positions) */
} VkllmHeader;
typedef struct {
    char name[96];
    uint32_t type, ndim;
    uint64_t shape[4];
    uint64_t offset, nbytes;
} VkllmTensor;

enum {
    C_HIDDEN, C_LAYERS, C_VOCAB, C_HEADS, C_KV_HEADS, C_HEAD_DIM, C_ROT_DIM,
    C_LIN_NK, C_LIN_NV, C_LIN_DK, C_LIN_DV, C_CONV_K,
    C_EXPERTS, C_TOPK, C_MOE_INTER, C_SHARED_INTER,
    C_HC, C_HC_RANK,
    C_PLE_LAYER, C_PLE_DIM, C_NGRAM, C_HEADS_PER_NGRAM, C_PLE_CONV_K, C_EOS,
    C_IDX_HEADS, C_IDX_DIM, C_IDX_BUDGET, C_IDX_RATIO,
    C_OUT_GATE_SIGMOID, C_NORM_TOPK,
    /* version 2 */
    C_INTER,                           /* dense MLP width (models without experts) */
    C_MROPE_T, C_MROPE_H, C_MROPE_W,   /* multimodal RoPE sections (interleaved) */
    C_MTP_LAYERS,                      /* multi-token-prediction layers stored in the file */
    C_FAMILY,                          /* 0 = Qwen4, 1 = Qwen3.5/3.6, 2 = MiniCPM5 (chat template differences) */
    C_IMG_TOKEN, C_VIS_START, C_VIS_END,
    C_V_DEPTH, C_V_HIDDEN, C_V_HEADS, C_V_INTER, C_V_PATCH, C_V_TPATCH, C_V_MERGE, C_V_NPOS, C_V_OUT, C_V_THETA,
    C_THINK_DEFAULT,                   /* the model's own thinking default: 1 = on, 2 = off, 0 = not stored */
    C_ROUTER,                          /* expert scores: 0 = softmax (Qwen), 1 = sigmoid, chosen with a bias (MiniCPM5) */
    C_ROUTE_SCALE,                     /* expert weights times this / 10000 (0 = 1) */
    /* JEV decision models (tools/convert.py packs head.safetensors as "jev.*" tensors; 0 = not a JEV file) */
    C_JEV_SLOTS,                       /* decision head outputs (24) */
    C_JEV_TEMPLATE,                    /* prompt template: 1 = "bare-v1" */
    C_JEV_SOFTCAP,                     /* logit soft-cap * 10000 (0 = none) */
    /* Inkling-2 (looped MoE, tools/convert.py --gguf; more parameters are floats in the "ink.params" tensor) */
    C_INK_LOOP_START, C_INK_LOOP_END,  /* layers [start, end) are the loop core */
    C_INK_PASSES,                      /* passes through the core (each pass has its own KV cache / conv state) */
    C_INK_GATE_RANK,                   /* width of the loop controllers */
    C_INK_BLOCK,                       /* attention-residual block size (layers) */
    C_INK_SWA,                         /* sliding window of the local attention layers */
    C_INK_NREL, C_INK_EXTENT,          /* learned relative-position bias: values per head, distances covered */
    C_INK_LOG_FLOOR,                   /* position scaling of global attention: 1 + alpha*log(max(1, (pos+1)/floor)) */
    C_COUNT
};
enum { FAMILY_QWEN4 = 0, FAMILY_QWEN35 = 1, FAMILY_MINICPM5 = 2, FAMILY_INKLING2 = 3, FAMILY_LLAMA = 4 };
/* FAMILY_LLAMA (LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, ...) is a plain dense decoder; the 64 config slots are all in use, so
   its chat settings reuse two of the Inkling-2 slots (that family never reads them there). */
#define C_CHAT C_INK_LOOP_START   /* chat template: bits 0-1 style (0 = ChatML, 1 = Llama-3 headers, 2 = none: --raw only), CHAT_* flags below */
/* style 3 = the [INST] / Zephyr family (SentencePiece-style models): the template kind is in bits CHAT_KIND_SHIFT.. */
enum { CHAT_KIND_SHIFT = 8, CHAT_KIND_MASK = 15, CHAT_KIND_MISTRAL3 = 1, CHAT_KIND_MISTRAL1 = 2, CHAT_KIND_LLAMA2 = 3, CHAT_KIND_ZEPHYR = 4, CHAT_KIND_GEMMA4 = 5 };
/* Gemma 4 (text path; FAMILY_LLAMA with these settings, which reuse more Inkling-2 slots): layer_types 1 = global attention, 2 = sliding window (C_WINDOW);
   every layer's head size, KV heads and MLP width come from its tensors */
#define C_G_FLAGS   C_INK_PASSES      /* bit 0: the global layers have keys = values (no v_proj), bit 1: Gemma 4, bit 2: double-wide MLP in the layers that share KV */
#define C_G_SOFTCAP C_INK_GATE_RANK   /* final logit soft-cap * 1000 (0 = none) */
#define C_G_PLE     C_INK_BLOCK       /* width of the per-layer embeddings of the E2B / E4B models (0 = none) */
#define C_G_KVSHARE C_INK_NREL        /* the last n layers read the key/value cache of earlier layers */
#define C_WINDOW C_INK_SWA        /* sliding window (positions) of the layers whose layer_types entry is 2 */
#define C_BOS  C_INK_LOOP_END     /* id of the token that starts a conversation (<s>, <|begin_of_text|>), -1 / 0 = none (see CHAT_BOS) */
enum { CHAT_STYLE_MASK = 3, CHAT_BOS = 4, CHAT_THINK = 8, CHAT_PREAMBLE = 16, CHAT_DATE_NOW = 32, CHAT_RAW_BOS = 64, CHAT_TOOLS_XML = 128, CHAT_TOOLS_JSON = 256 };   /* THINK: <think> control (enable_thinking); PREAMBLE: Llama 3.1+ "Cutting Knowledge Date" system header; DATE_NOW: its date is today's, RAW_BOS: the tokenizer starts every plain text with BOS, TOOLS_XML: MiniCPM5's tool format (<function name="..."><param name="...">), TOOLS_JSON: Llama 3.1+ ({"name": ..., "parameters": ...}) */

typedef struct Model Model;
struct ModelMeta;
struct ModelSnap;
/* Static allocation ledger, not RSS or bandwidth. Unknown bits identify missing
   evidence; an incomplete total is a lower bound, never proof of a fit. */
enum {
    MODEL_MEM_INK = 1u, MODEL_MEM_SIDECAR = 2u, MODEL_MEM_MEDIA = 4u,
    MODEL_MEM_DEVICE = 8u, MODEL_MEM_DISK = 16u, MODEL_MEM_OVERHEAD = 32u
};
typedef struct {
    uint64_t mapped, cache, repack, head_index, kv, recurrent, undo, scratch;
    uint64_t repack_payload; /* subset before the per-allocation large-page allowance */
    uint64_t snapshot_payload, snapshots, temporary, host_peak;
    uint64_t device, device_growth, staging, device_kv_initial, host_fallback_peak;
    uint64_t draft, draft_mapped;
    uint64_t converted_weights, format_metadata, format_parse_workspace;
    unsigned unknown;
    int batch_rows, kv_format, kv_auto_bound, kv_attention, kernel_repack;
    int gpu_layers, draft_gpu_layers, prefill_only, snapshot_copies;
} ModelMemory;

/* Actual requested bytes of selected engine allocations, not RSS. Totals
   are a tracked lower bound (not allocator rounding, stacks or GPU budgets).
   Storage and occupancy/traffic fields overlap and must not be summed. */
typedef struct {
    uint64_t mapped, prefetched_requests, repack, score_index;
    uint64_t kv, kv_logical, kv_published, kv_dirty, kv_disk;
    uint64_t convolution, recurrent, undo, scratch, moe_jobs, dflash, dflash_mapped;
    uint64_t owned, retained_snapshots, request_live, request_peak, overlap_peak;
    uint64_t weight_io, gguf, bookkeeping; /* included in owned */
    uint64_t kv_transfer_peak, snapshot_transfer_peak, kv_generation;
    unsigned overflow;
    int device_unknown, occupied_rows;
} ModelRuntimeMemory;
enum { MODEL_RT_SCORING, MODEL_RT_COPY_LOGITS, MODEL_RT_PARKED, MODEL_RT_CANDIDATE };
void model_runtime_begin(Model *m);
void model_runtime_end(Model *m);
void model_runtime_set(Model *m, int component, uint64_t bytes);
void model_runtime_memory(const Model *m, ModelRuntimeMemory *out);
/* Exclusive retained capacity incl. object; scoped page allocations are accounted separately. */
uint64_t model_snap_capacity(const struct ModelSnap *p);

typedef struct {
    int ctx_len;        /* maximum tokens in a conversation */
    int batch;          /* prompt tokens processed together */
    int engram_direct;  /* read the n-gram table straight from SSD (bypassing the OS cache) */
    int preload;        /* ask the OS to load all non-Engram weights into RAM at start */
    int repack;         /* Task 4.6.3: x86 only - at load time copy the dense Q8/Q4/KF4 weights that run on the CPU
                           into RAM pre-transposed into the 4-row kernel's group order, so dot_rows4 streams
                           contiguous groups instead of re-transposing every token (faster writing, +RAM for the
                           copy); 0 = off (bit-for-bit unchanged) */
    double ram_budget;  /* GB of host RAM the preload may use (0 = auto from the physical RAM): beyond it, routed experts read from the SSD on demand */
    int mtp;            /* enable the multi-token-prediction draft head (if the file has one) */
    int gpu_layers;     /* layers to run on the GPU (-1 = as many as fit, 0 = none) */
    int gpu_prefill_only; /* prefill-sized chunks (16+ tokens; not verify batches) run on the GPU while decode stays on the CPU:
                             for shared-RAM built-in GPUs (e.g. Intel UHD) where prefill is compute-bound and decode is
                             RAM-bandwidth-bound; 0 = off (everything routes by gpu_layers, unchanged) */
    int gpu_device;     /* which GPU (index in the Vulkan device list) */
    int gpu_experts;    /* MoE: layers whose routed experts live in GPU memory (-1 = automatic, 0 = none) */
    int gpu_expert_cache; /* MoE: MB of GPU memory for the hot-expert cache (-1 = automatic, 0 = off) */
    int moe_prefill_gpu;  /* MoE: prompt chunks run their experts grouped on the GPU (cached ones and streamed ones) */
    int prompt_refill;    /* MoE: the experts a prompt used most go into the hot-expert cache before the answer */
    int moe_prefill_min;  /* MoE grouped prefill: stream an uncached expert chosen by at least this many rows of a chunk
                             (0 = built-in default 32, -1 = tuned from timings: answers can then differ between runs) */
    int kv_initial;       /* GPU key/value cache: positions to start with, grown as needed (0 = the whole context) */
    int fast_scores;    /* two-step word scoring: 0 = off, 1 = on for big vocabularies, 2 = always (tests) */
    float skip_inputs;  /* input skipping while writing: 0 = off; 0.5 = skip the smallest half of the inputs of
                           the down/output projections and a quarter of the others (needs column copies) */
    int skip_all;       /* test: also skip projections where less than 20% would be left out */
    int draft_words;    /* the draft layer guesses among the words with the lowest numbers (the common ones)
                           and the rarer words already in the chat; 0 = all words */
    int draft_strict;   /* test: keep to those words even when the chat brings many new rare ones */
    int copy_ahead;     /* when the answer repeats earlier text, guess the words that followed it there */
    int copy_max;       /* with DFlash: the longest copy block (0 = 16, at most SPEC_MAX) */
    int copy_strong;    /* with DFlash: a match of this many words makes the copy block win over the draft (0 = 8; -1 = never) */
    int draft_gpu_layers; /* DFlash draft in GPU memory: 0 = no (CPU), -1 = if it fits, > 0 = yes, placed before the model's layers */
    const char *draft_model; /* DFlash draft file (convert.py --draft-model); empty = none */
    int dflash_block;   /* tokens a DFlash block verifies at once (2-16; 0 = the block size of the draft) */
    int spec_max;       /* most draft tokens to keep undo snapshots for (0 = 4) */
    const char *control_vector; /* control vector file (GGUF, llama.cpp format: direction.N = one vector per layer) */
    float cvec_scale;   /* how strongly it is applied (1 = fully) */
    int cvec_mode;      /* CVEC_PROJECT: remove the direction from the layer output; CVEC_ADD: add it */
    int cvec_first, cvec_last;  /* only layers first..last (0, 0 = every layer the file has) */
    int kv_type;        /* key/value cache of the full-attention layers: -1 = auto (the best that fits), 0 = f16, 1 = q8, 2 = q4 */
    int kv_sparse_pages; /* Quest sparse decode attention (Task 4.6.1): attend to the first 64 tokens, the last 64 and the top
                           kv_sparse_pages 16-token pages between them, chosen with the max(q.kmin, q.kmax) envelope bound;
                           0 = full attention over the whole conversation (unchanged) */
    const char *kv_ssd; /* temporary spill file for cold 16-token KV pages ("" = off: the whole cache stays in RAM) */
    int ink_passes;     /* Inkling-2: run the loop core this many times (0 = the model file's own value, e.g. 4 for Inkblot-2-mini) */
    const char *solospec; /* SoloSpec draft sidecar (tools/convert.py --solospec-adapter): the base model drafts through its
                             own dense layers with this LoRA applied on the fly, then verifies the guesses in one batch */
    int gpu_head;       /* output head (final norm + lm_head) and word picking on the GPU: -1 = when all layers are there and
                           it fits in the GPU memory left over (never at the cost of layers or the hot-expert cache), 0 = never */
    int gpu_replay;     /* record a decode step on the GPU once and submit it again for the next tokens (0 = record every step) */
    int auto_gpu_limit; /* managed advisory cap on -1 (not an explicit count) */
    uint64_t auto_cache_base; /* protected bytes for live Auto cache sizing */
    int loopres;        /* explicit raw CPU target only, requires a validated repeated-layer graph */
    int evidence_role;  /* opt-in GPU diagnostics, 0 off, 1 target, 2 external draft */
} ModelOptions;
void model_gpu_evidence(const Model *target,const Model *draft,const char *boundary);
/* Directory-only. Both views are borrowed. Does not map weights or create
   a device. gpu_layers is the selected positive layer count (0 means CPU). */
int model_memory_estimate(const struct ModelMeta *meta, const ModelOptions *opt,
                          int threads, int gpu_layers, int slots, int prefix,
                          int vision, ModelMemory *out);
/* Bounded fixed-header sizing for DFlash. Return 0 for a compatible shape,
   1 for absent/unsupported evidence, -1 for a known incompatible header.
   No payload, allocator, or device validation. */
int model_memory_dflash(const struct ModelMeta *target, const char *path,
                        ModelOptions *opt, int threads, ModelMemory *out);
int model_memory_plain_draft(const struct ModelMeta *meta);

enum { CVEC_PROJECT = 0, CVEC_ADD = 1 };
#define CVEC_MAXK 4     /* most directions per layer in a control vector */

enum { FWD_ALL_LOGITS = 1, FWD_SPEC = 2,
       FWD_HIDDEN = 4,     /* write the final-normed hidden state of the last token (hidden-size floats) into logits
                              instead of the word scores: skips the 248k-word output table (decision models) */
       FWD_PICK = 8 };     /* with the output head on the GPU: keep only the K best words per row (model_pick_config) and
                              leave logits untouched; model_picks says whether that happened */
#define SPEC_MAX 16     /* most draft tokens verified in one step (a DFlash block needs 16) */
#define PICK_MAX 64     /* most words kept per row by FWD_PICK */
typedef struct { int n; int id[PICK_MAX]; float v[PICK_MAX]; } Pick;   /* largest first; v: logit after soft cap, penalty and bans */

Model *model_load(const char *path, const ModelOptions *opt);
/* Consumes a successfully validated local GGUF metadata handle even on failure.
   The model retains that exact read-only mapping, not a second path lookup. */
Model *model_load_gguf(struct ModelMeta *meta, const ModelOptions *opt);
int model_is_gguf(const Model *m);
int    model_is_dense_pilot(const Model *m);   /* accepted mapped native v3 target */
/* Shared only across this startup's target and external draft. Never retry a failed
   checked open on another model. expected is borrowed until both loads return. */
struct GpuCatalogDevice;
typedef struct { const struct GpuCatalogDevice *expected; int failed, explicit_device; } ModelGpuAdmission;
Model *model_load_gguf_admitted(struct ModelMeta *meta,const ModelOptions *opt,
                                ModelGpuAdmission *gate,int require_target);
Model *model_load_admitted(const char *path, const ModelOptions *opt, ModelGpuAdmission *gate,
                           int require_target, int require_draft);
void   model_free(Model *m);
void   model_reset(Model *m);
unsigned model_session_caps(const Model *m);
/* Runs the model over n new tokens. If logits != NULL, writes the next-token logits of the
   last token (or of every token with FWD_ALL_LOGITS; n * vocab floats). Returns 0 on success.
   FWD_SPEC: verification of drafted tokens (keeps what is needed to undo some of them).
   MODEL_KV_IO_ERROR leaves a reset model. Discard all logits and request-local
   state for the failed call, including any earlier completed rows. */
int    model_forward(Model *m, const int *tokens, int n, float *logits, int flags);
/* Like model_forward, but rows with is_embed[i] != 0 take their input vector from
   embeds (row i, hidden-size floats) instead of the token table (used for image patches),
   and pos3 (3 ints per row, may be NULL) gives explicit multimodal RoPE positions. */
int    model_forward_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                        const int *pos3, float *logits, int flags);
/* Prompt-only cancellable forward (flags=0). Callback polled around model batches.
   MODEL_PREFILL_CANCELLED leaves a reset/empty model; the caller must invalidate
   any association of its live state with a request, including external draft history. */
typedef int (*ModelStopFn)(void *);
enum { MODEL_PREFILL_CANCELLED = -7, MODEL_KV_IO_ERROR = -8 };
int    model_prefill_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                        const int *pos3, float *logits, ModelStopFn stop, void *user);
int    model_pos(const Model *m);
/* Experimental request-local Quest-Verify. Caller has exclusive access to a
   fresh text-only CPU turn: no other mutators or publication during this lease.
   0/1 from propose/verify = no candidate/ready; a negative result must be handled.
   Only commit publishes verified rows. Closing a lease drops all tentative data. */
typedef struct QuestVerify QuestVerify;
typedef struct {
    uint64_t attempts, proposed, verified, accepted, rejected, dropped, skipped, selected_rows, dense_rows;
    uint64_t envelope_pages, copy_bytes, failed_verify, abandoned;
    size_t private_bytes;
    double prepare_s, propose_s, selection_s, verify_s, commit_s, fallback_s, release_s;
} QuestVerifyStats;
#define MODEL_QUEST_MAX_PAGES 128
#define MODEL_QUEST_MAX_RECENT 16
QuestVerify *model_quest_begin(Model *m, int pages, int recent, int max_append, const char **reason);
int model_quest_propose(Model *m, QuestVerify *q, int known, int *guess, ModelStopFn stop, void *user);
int model_quest_verify(Model *m, QuestVerify *q, int known, int guess, float **scores,
                       ModelStopFn stop, void *user);
int model_quest_commit(Model *m, QuestVerify *q, int keep);
int model_quest_abandon(Model *m, QuestVerify *q);  /* drop exact but unscorable tail, use ordinary path */
int model_quest_full_one(Model *m, QuestVerify *q, int tok, float *logits);
void model_quest_end(QuestVerify *q, QuestVerifyStats *stats);
/* Native CPU NT=1 subset, using the same grouped/tail scores as the full head.
   IDs must be the complete legal set in increasing order; sparse output writes
   only those entries. used is false if ordinary scoring was needed instead. */
#define MODEL_GRAMMAR_HEAD_MAX 32
int    model_grammar_head_available(const Model *m);
int    model_forward_grammar(Model *m, int token, float *logits, const int *ids, int n, int *used);
/* ---- output head on the GPU */
int    model_gpu_head(const Model *m);          /* 1 if the output head runs on the GPU */
/* For FWD_PICK: keep the K best words (1..PICK_MAX) of each row after subtracting pen from the words marked with model_pick_seen
   (and, with FWD_SPEC, row r also from tokens 1..r of that forward: the guesses before it) and setting the nban words of ban to -inf. */
void   model_pick_config(Model *m, int K, float pen, const int *ban, int nban);
void   model_pick_seen(Model *m, int id);       /* id < 0: forget all */
const Pick *model_picks(const Model *m);        /* the rows of the last forward if it picked on the GPU, else NULL */
/* FWD_PICK can also draw the word on the GPU: temp > 0 temperature (then top_p, then a draw with u[row] as main.c's
   dist_sample), temp < 0 the best word, 0 off (only picks). model_draws then gives 4 ints a row: the word drawn, whether
   the forward's token row+1 (a guess) passes, the word drawn without that guess (with u[row + 1]), whether it used u[row + 1]. */
void   model_sample_config(Model *m, float temp, float top_p, const float *u, int n);
const int *model_draws(const Model *m);
/* Temporarily permit the approximate two-step target head; returns the previous
   permission. Call under exclusive model access. No allocation or state snapshot. */
int    model_target_shortlist(Model *m, int enable);
void   model_row_logits(Model *m, int row, float *logits);   /* the full logits of row `row` of the last forward, on the CPU */
/* ---- JEV System 1 decisions: one prefill pass, no decoding. The head is a linear fp32 layer on the last token's
   final-normed hidden state; each question kind owns a range of its slots (noul 0-1, score 2-7, choice 8-23). ---- */
enum { JEV_NOUL = 0, JEV_SCORE = 1, JEV_CHOICE = 2, JEV_KINDS = 3 };
#define JEV_MAX_SLOTS 64
int    model_jev_available(const Model *m);
int    model_jev_nslots(const Model *m);
/* Resets the conversation, runs the tokens, writes the raw slot values W h + b (model_jev_nslots floats) into slots
   and, if hidden != NULL, the hidden state (hidden-size floats). Returns 0 on success. */
int    model_jev_slots(Model *m, const int *tokens, int n, float *slots, float *hidden);
/* Probabilities over nopt options of a kind: soft-cap, per-kind temperature, softmax over the kind's slots (noul needs
   2 options, score 6, choice 2-16). Returns 0 on success. */
int    model_jev_probs(const Model *m, int kind, int nopt, const float *slots, float *probs);
/* Calibration for Q3 / Q2 experts: while on, every forward pass on the CPU adds the squared inputs of each routed expert
   (gate/up and down) per layer and expert; model_imatrix_write saves them (tools/requant.py --imatrix). */
void   model_imatrix_begin(Model *m);
int    model_imatrix_write(const Model *m, const char *path);
/* Independent QDIMAT01 dense collector. One model, one CPU text-only run,
   exact mapped base identity. Each feed is one whole reset window. Write
   atomically to a fresh path only after every window succeeded. Return
   MODEL_PREFILL_CANCELLED when a stop is observed, otherwise 0/-1. */
int    model_dense_imatrix_begin(Model *m, int window, int windows, ModelStopFn stop, void *user);
int    model_dense_imatrix_feed(Model *m, const int *tokens, ModelStopFn stop, void *user);
int    model_dense_imatrix_write(Model *m, const char *path, ModelStopFn stop, void *user);
void   model_dense_imatrix_end(Model *m);
int    model_gpu_layers(const Model *m);   /* how many layers run on the GPU */
int    model_gpu_prefill_only(const Model *m);   /* 1 if gpu_prefill_only is active: prefill-sized chunks run on the GPU,
                                                     decode and small verify batches on the CPU */
int    model_kv_type(const Model *m);      /* key/value cache format in use: 0 = f16, 1 = q8, 2 = q4 */
const char *model_chat_system(const Model *m);   /* the chat template's default system prompt (used when there is none), or NULL */
/* Request-owned, aggregate-only telemetry. Bind on the serial dispatch thread;
   workers never mutate this record. Save/restore the previous binding on every exit. */
enum ModelProfPhase { MP_PROMPT, MP_DECODE, MP_VERIFY, MP_DRAFT, MP_CACHE, MP_PHASES };
enum ModelProfStage {
    MP_LAYERS, MP_PACK, MP_PROJECT, MP_ATTN, MP_MLP, MP_DELTA, MP_CONV, MP_UPDATE,
    MP_TARGET_HEAD, MP_DRAFT_LAYER, MP_DRAFT_HEAD, MP_SCREEN, MP_SELECT, MP_RESCORE, MP_FULL_HEAD,
    MP_VERIFY_CALL, MP_COMMIT, MP_RESTORE, MP_SNAP_TAKE, MP_SNAP_RESTORE, MP_SAMPLE, MP_DRAW, MP_GPU_HOST, MP_STAGES
};
enum ModelProfSource { MP_NONE, MP_MTP, MP_EXTERNAL, MP_DFLASH, MP_SOLOSPEC, MP_COPY, MP_SOURCES };
/* Request-local instrumentation for opt-in speculation. Bind on the serialized
   initiating thread only; restore the returned binding on every exit. */
typedef struct { uint64_t copy_selected, cpu_expert_sets; } ModelSpecMeter;
ModelSpecMeter *model_spec_meter_bind(ModelSpecMeter *meter);
/* Optional request-local indexed proposal source. floor excludes restored/cached
   history lacking proven text provenance. Caller must close at every request exit. */
void model_copy_index_begin(Model *m, int floor);
void model_copy_index_end(Model *m);
size_t model_copy_index_bytes(const Model *m);
int model_copy_index_limit(const Model *m, int independent);
int model_copy_index_probe(Model *m, int current, int cap, int periodic, int *out);
void model_copy_index_selected(int n);
int model_spec_limit(const Model *m); /* safe speculative guesses; 0 means ordinary only */
/* Before FWD_SPEC with a non-MTP proposal: align an outstanding MTP row
   to the known current token, without scoring it. Return 0 or -1. */
int model_spec_prepare(Model *m, int current);
/* After a successful non-Solo FWD_SPEC, keep 1+accepted inputs and update
   loaded draft state, leaving the final MTP row pending. No new proposals.
   Return 0 on success, -1 on invalid/repeated commit; on failure discard. */
int model_spec_commit_deferred(Model *m, int accepted);
enum ModelProfWiden { MP_WIDE_INDEX, MP_WIDE_DISABLED, MP_WIDE_LIMIT, MP_WIDE_RARE, MP_WIDENS };
typedef struct { double seconds; uint64_t n; } ModelProfTime;
typedef struct {
    double producer_s, bound_producer_s;
    uint64_t attempts, proposed, offered, accepted, rounds, completed, outputs, policy_reject;
    uint64_t accepted_len[SPEC_MAX + 1];
} ModelProfDraft;
typedef struct {
    const Model *target;
    enum ModelProfPhase phase;
    const char *scope;                  /* static label supplied by the entrypoint */
    int prompt_tokens, cached_tokens, status, cancelled, decode_started;
    double prompt_s, decode_s, first_sample_s, first_visible_s, total_s;
    double pending_producer_s;          /* assigned once if that proposal is sent to verify */
    uint64_t routed_tokens;
    uint64_t forward_calls[MP_PHASES], forward_chunks[MP_PHASES];
    uint64_t attempted_rows[MP_PHASES], completed_rows[MP_PHASES];
    uint64_t widths[5];                 /* 1, 2, 3, 4, wider, actual target chunks */
    uint64_t width_commits[5], width_accepted[5];
    ModelProfTime time[MP_PHASES][MP_STAGES];
    ModelProfDraft draft[MP_SOURCES];
    const char *words_reason; /* static label, never includes request data */
    int words_base, words_alt, words_current, words_effective, words_transitions;
    uint64_t words_samples[2], words_tokens[2], words_skipped;
    double words_elapsed[2], words_switch_s;
    uint64_t draft_restricted, draft_full, draft_widen[MP_WIDENS];
    uint64_t screen_rows[MP_PHASES], screen_candidates[MP_PHASES], rescored[MP_PHASES], full_rows[MP_PHASES];
    uint64_t copy_attempts, copy_selected, copy_words, copy_without_forward;
    uint64_t recur_saves, recur_restore, gpu_restore_requests, snap_written, snap_read;
    uint64_t request_scratch, cpu_undo_capacity, moe_job_capacity;
} ModelProfile;
ModelProfile *model_profile_bind(ModelProfile *profile);
ModelProfile *model_profile_current(void);
void model_profile_capacity(ModelProfile *profile, const Model *draft);
void model_profile_timing(ModelProfile *profile, enum ModelProfStage stage, double seconds);
void model_profile_print(void);
/* RoPE position the next text token gets (after an image this is ahead of model_pos). */
int    model_rope_next(const Model *m);
int    model_ctx(const Model *m);
int    model_vocab(const Model *m);
int    model_cfg(const Model *m, int key);
const Tokenizer *model_tokenizer(const Model *m);
void   model_print_info(const Model *m);
const uint8_t *model_file_base(const Model *m);
/* Y[t] = W * X[t] for T rows, on all threads (used by the vision encoder). */
void   model_matmul(const QMat *W, const float *X, int T, float *Y);
/* Look up a tensor stored in the model file (used by the vision encoder). */
int    model_tensor(const Model *m, const char *name, QMat *out);

/* ---- multi-token prediction (speculative decoding) ----
   After a model_forward whose logits gave the next token `next_tok`, model_mtp_draft
   proposes up to k further tokens (k <= SPEC_MAX). The caller then runs
   model_forward([next_tok, drafts...], FWD_SPEC | FWD_ALL_LOGITS), decides how many
   drafts to accept (a), samples the token after them (next_tok2) and calls
   model_spec_accept(a, next_tok2, k, drafts) which undoes the rejected tokens and
   drafts again. Returns the number of drafts written. */
int    model_mtp_available(const Model *m);
int    model_has_columns(const Model *m);   /* does the file have the column copies input skipping needs? */
void   model_print_columns(const Model *m); /* test: names of the column copies, one per line */
int    model_mtp_draft(Model *m, int next_tok, int k, int *drafts);
int    model_spec_accept(Model *m, int accepted, int next_tok, int k, int *drafts);
/* Checked accept for ordinary verification (dflash != 0 selects DFlash; not SoloSpec).
   Returns 0 on success and writes the nonnegative next proposal count. On failure
   discard the turn; do not treat an invalid commit as a successful zero-guess round. */
/* Optional native greedy MTP pilot. All scores, masks, and target settings remain untouched. */
void model_draft_words_begin(Model *m, const char *inactive, int depth, int phase);
void model_draft_words_round(Model *m, int complete, int phase, int remaining);
void model_draft_words_end(Model *m);
int    model_accept_checked(Model *m, int dflash, int accepted, int next_tok, int k, int *drafts, int *count);
void   model_set_mtp_dump(Model *m, float *buf);   /* test hook */
/* ---- DFlash: a separate block-diffusion draft model (its own file) ----
   Same verify/accept flow as MTP: model_dflash_draft proposes up to block-1 guesses after
   the known next token; after checking them, model_dflash_accept keeps the accepted rows
   (target state and draft KV cache) and drafts again. */
/* ---- SoloSpec: two-pass LoRA speculative decoding (the same weights draft and verify) ---- */
int    model_ss_ok(const Model *m);
struct SoloSpecOps;
const struct SoloSpecOps *model_ss_ops(void);  /* checked CPU chain, ctx is Model * */
/* Checked form: status 0 + count=0 is safe plain decode (e.g. no snapshot memory);
   status < 0 is a hard generation error: discard guesses and stop BEFORE emission/verification.
   A failed restore also blocks forward and snapshot/save until reset or trusted restoration.
   Supply a SPEC_MAX-sized output and a nonnull count. Drafts use no sampler RNG.
   Supported: CPU-owned ordinary attention/DeltaNet (also CPU decode with prefill-only GPU),
   with or without MTP. Extra persistent undo: depth * nv * dk * dv floats per recurrent
   layer without existing undo. Each draft also temporarily snapshots all occupied state. */
int    model_ss_draft_checked(Model *m, int next_tok, int k, int *drafts, int *count);
/* After a nonempty checked draft, verify [current, guesses...] into n full-sized
   logits rows at the configured target scoring policy. Pair each successful verify
   immediately with commit(0..n-1): keeps current + emitted guesses only. A zero
   draft uses ordinary model_forward instead. Mutation is exclusive; on any error
   abort the request and reset or restore a trusted snapshot before reuse. */
int    model_ss_verify(Model *m, const int *seq, int n, float *logits);
int    model_ss_commit(Model *m, int accepted);
int    model_ss_draft(Model *m, int next_tok, int k, int *drafts);   /* legacy nonnegative count only */
void   model_ss_on(Model *m, int on);   /* the on-the-fly deltas of the next CPU forward (draft pass) */
int    model_dflash_available(const Model *m);
int    model_dflash_block(const Model *m);
int    model_dflash_draft(Model *m, int next_tok, int k, int *drafts);
int    model_dflash_accept(Model *m, int accepted, int next_tok, int k, int *drafts);
void   model_set_dflash_dump(Model *m, float *buf);   /* test hook */

/* Exact scores of the words ids, written into logits_row, for row `row` of the logits the last
   model_forward returned (with two-step scoring only the likely words have exact scores). */
void   model_rescore(Model *m, int row, const int *ids, int n, float *logits_row);
/* test/tool hook: after each forward, buf (layers x hidden floats) holds every layer's output for the
   last row (the mean of the streams for Qwen4), after the control vector */
void   model_set_hidden_dump(Model *m, float *buf);
int    model_cvec_layers(const Model *m);   /* layers a control vector is applied to (0 = none) */
/* Saves / restores the whole conversation state (used to keep the tools part of the prompt
   between runs). Not possible while layers run on the GPU. Return 0 on success. */
int    model_state_save(const Model *m, const char *path, uint64_t key);
int    model_state_load(Model *m, const char *path, uint64_t key);   /* key: what the state belongs to */
/* In-memory snapshots of the whole conversation (CPU and GPU layers), for the server's prefix cache. NULL / -1 where the
   model cannot do it (Inkling-2). model_truncatable: the state is only a KV cache per position (no recurrent layers, no
   draft layer), so model_truncate(m, pos) can drop the newest tokens without a snapshot. */
typedef struct ModelSnap ModelSnap;
ModelSnap *model_snap_take(Model *m);
/* Scoped server snapshots: the caller authorizes both scopes before inspecting
   either token list, and passes their exact common text prefix length. Only
   complete equivalent CPU KV pages share storage, never mutable live state.
   Capture/restore/release are serialized by the engine. budget bounds new
   requested bytes; limited distinguishes budget refusal from generic failure.
   The scoped restore also requires the requested exact text/absolute position. */
int model_snap_scoped_supported(const Model *m);
ModelSnap *model_snap_take_scoped(Model *m, const int *tokens, int n,
                                 const ModelSnap *parent, int prefix, size_t budget, int *limited);
uint64_t model_snap_page_bytes(const Model *m);   /* unique page allocations incl. headers, once per model */
uint64_t model_snap_page_savings(const Model *m); /* gross duplicate KV payload avoided, not net RSS */
uint64_t model_snap_pool_bytes(const Model *m);
uint64_t model_snap_reclaimable(const ModelSnap *s); /* exclusive allocation + last-ref pages */
int model_snap_restore_scoped(Model *m, const ModelSnap *s, const int *tokens, int n);
int    model_snap_restore(Model *m, const ModelSnap *s);
int    model_snap_pos(const ModelSnap *s);
size_t model_snap_bytes(const ModelSnap *s);
void   model_snap_free(ModelSnap *s);
int    model_truncatable(const Model *m);
/* The token ids the model has read, one per position (a draft model keeps its own context equal to the target's). Returns how many (model_pos). */
int    model_history(const Model *m, int *out, int cap);
int    model_truncate(Model *m, int pos);
/* Does the .vklm file at path store a tensor called name? (reads only the directory) */
int    model_file_has_tensor(const char *path, const char *name);
/* What a .vklm file holds, from its header and tensor directory alone (for --auto and --pull). */
typedef struct {
    uint64_t file_bytes, expert_bytes, engram_bytes, dense_bytes;   /* dense: everything else except the picture encoder */
    uint64_t gpu_dense_bytes;    /* the layers' non-expert weights: what the GPU keeps */
    int family, layers, experts, topk, hidden;
    int has_mtp, has_jev, has_vision;
} ModelFileInfo;
int    model_file_info(const char *path, ModelFileInfo *fi);   /* 1 if it is a model file */
