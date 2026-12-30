/* Serialized session services for CLI and HTTP request adapters. */
#pragma once
#include "model.h"
#include "platform.h"
#include "solospec_round.h"
#include "vision.h"

/* Scalar observation, plus a read-only directory valid until unload.
   No backend handle, tokenizer storage or mutable session memory escapes. */
typedef struct {
    int B, Bcap, nthreads, qsp, qhot, engram_direct, gpu_first, gpu_last;
    int mtp_hc, verify_cap, head_c, draft_c, draft_v;
    int dflash, solospec, looped, spill, accelerated;
    float skip, skip_min;
    int c[C_COUNT], ndir;
    const VkllmTensor *dir;
} SessionIdentity;
SessionIdentity session_identity(const Model *m);
uint64_t mapped_stamp(const MappedFile *file);
uint64_t latency_file_stamp(const Model *m);

typedef struct {
    int accelerated, draft_accelerated, weight_io, copying, mtp_hc;
    int liquid_chat, liquid_thinking_template;
    int short_conv, thinking_chain, chain_limit, paged_or_looped, has_table;
} SessionFeatures;
SessionFeatures session_features(const Model *m);
int session_failed(const Model *m);
int session_batch(const Model *m);
int session_resident_experts(const Model *m);
int session_expert_slots(const Model *m);
int session_head_served(const Model *m);
int session_history_id(const Model *m, int pos);
int session_chain_trim(Model *m, int count);
int session_chain_can_trim(const Model *m);
void session_chain_limit(Model *m, int limit);
uint64_t session_hc_projections(const Model *m);
int model_hc_precision(Model *m, int full);
int moe_trace_begin(Model *m, const char *mode, const char *path);
int session_finish_trace(Model *m);

/* Each request owns a single draft transaction, and aborts a pending
   proposal before its session can be reused. */
SoloSpecRound request_draft_begin(Model *m, int *rows, int capacity);
int request_draft_finish(SoloSpecRound *round);
typedef struct {
    void *candidates;
    uint8_t *seen;
    float *verification;
} ScoreScratch;
ScoreScratch request_scores(size_t candidates, int vocab, int speculative);
void request_scores_release(ScoreScratch *s);
const char *request_allocator(void);

/* v4 consumers share the exact token mask and block-size rules. */
int request_canvas_room(int room);
int request_lightning_vocab(void);
int request_lightning_scores(float *scores, int count, int raw);
int request_adapter_check(const char *base, const char *dir, char *err, size_t cap);

/* A CPU path is needed even with device offload. */
const char *session_cpu_check(void);
void session_cpu_init(void);
const char *session_cpu_isa(void);
int session_identity_valid(int raw, const struct GpuCatalogDevice *device);
