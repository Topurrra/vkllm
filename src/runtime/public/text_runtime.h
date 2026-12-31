#pragma once
#include "session_caps.h"
#include <stddef.h>
#include <stdint.h>

typedef struct GpuCatalogDevice GpuCatalogDevice;
typedef struct TextRuntime TextRuntime;

typedef struct {
    int threads, context, verify_weights, quiet, expected_family;
    const GpuCatalogDevice *head_device;
    int full_gpu, gpu_cache_mib;
    const char *solospec;
    const char *control_vector;
    float cvec_scale;
    int cvec_mode, cvec_first, cvec_last;
} TextRuntimeOptions;

typedef struct {
    const char *prompt, *prompt_ids;
    int limit, raw, ids, seed, seed_set;
    const char *system;
    /* Alternating user/assistant messages, ending with a user message. */
    const char *const *turns;
    const uint8_t *turn_flags;
    int turn_count;
    /* Lightning only. Return the selected ID or -1 on failure. */
    int (*sample)(void *ctx, float *scores, int vocab, int generated_count);
    void *sample_ctx;
    /* Lightning greedy on-GPU argmax hint: 0 = off, 1 = raw, 2 = chat-masked, 3 = chat-think. */
    int greedy_pick;
    int cache_prefix, thinking, thinking_budget, allow_tools;
    int force_tool;          /* 0 = auto, 1 = required/any, 2 = forced function */
    const char *force_tool_name;
    int (*reasoning_output)(void *ctx, const char *bytes, size_t count);
    void (*on_sample_mode)(void *sample_ctx, int in_think);
} TextRequest;

typedef struct {
    int prompt_tokens, cached_tokens, output_tokens, reasoning_tokens, stop_token, passes;
    int spec_drafted, spec_accepted, spec_rounds, spec_solospec;
    double prefill_s, restore_s, first_token_s, generation_s;
} TextResult;

typedef struct {
    int family, quiet, workers, ram_unknown;
    uint64_t mapped_bytes, workspace_bytes;
    const char *family_name;
} TextRuntimeInfo;

typedef int (*TextOutputFn)(void *ctx, const char *bytes, size_t count);
typedef int (*TextCancelFn)(void *ctx);

enum { TEXT_RUN_OK, TEXT_RUN_ERROR, TEXT_RUN_CANCELLED, TEXT_RUN_INVALID };

/* The process owns the CPU pool. Serialize runtime operations, including
   calls from callbacks, against any other use of the engine or pool. */
TextRuntime *text_runtime_open(const char *path, const TextRuntimeOptions *opts,
                               char *err, size_t cap);
void text_runtime_close(TextRuntime *rt);
int text_runtime_family(const TextRuntime *rt);
unsigned text_runtime_caps(const TextRuntime *rt);
int text_runtime_info(const TextRuntime *rt, TextRuntimeInfo *info);
void text_runtime_reset(TextRuntime *rt);

/* A staged session validates before binding the model. One-shot input is
   staged by open. Chat callers stage one message before each execution.
   Keep the same request and borrowed inputs alive through execute.
   Do not interleave count/run with an outstanding staged turn. */
TextRuntime *text_session_open(const char *path,const TextRuntimeOptions *opts,
                               const TextRequest *request,int interactive,int legacy,
                               char *err,size_t cap);
int text_session_stage(TextRuntime *rt,const TextRequest *q,int *cached,char *err,size_t cap);
int text_session_rows(const TextRuntime *rt);
int text_session_execute(TextRuntime *rt,const TextRequest *q,TextOutputFn output,
                         const char *label,TextResult *result,char *err,size_t cap);

/* Count the formatted prompt up to the runtime context, ignoring limit. */
int text_runtime_count(TextRuntime *rt, const TextRequest *request, int *count);

/* Start a fresh sequence. Output chunks contain complete UTF-8 scalars (or
   decimal ID lines). A nonzero output return aborts, and cancel is polled on
   the calling thread. Both callbacks and result are optional. first_token_s
   is relative to prefill start, or -1 if no output token was generated. */
int text_runtime_run(TextRuntime *rt, const TextRequest *request, TextOutputFn output,
                     TextCancelFn cancel, void *ctx, TextResult *result,
                     char *err, size_t cap);

/* Speculatively prefill up to target_tokens (< full prompt) into the live prefix cache. */
int text_runtime_prefill(TextRuntime *rt, const TextRequest *request, int target_tokens,
                         TextCancelFn cancel, void *ctx,
                         int *out_cached, int *out_prefilled);

/* Discard both live state and any retained NlRadix prefix snapshots. */
void text_runtime_clear_cache(TextRuntime *rt);

/* Keyed persistent disk session checkpoints (Lightning only). */
int text_runtime_session_disk_ok(const TextRuntime *rt);
int text_runtime_session_tokens(const TextRuntime *rt);
int text_runtime_session_save(TextRuntime *rt, const char *path, uint64_t model_key,
                              char *err, size_t cap);
int text_runtime_session_load(TextRuntime *rt, const char *path, uint64_t model_key,
                              int *out_tokens, char *err, size_t cap);

/* P2.4: Per-layer hidden-state capture for native --extract-vector on Lightning/Cascade-3. */
int text_runtime_hidden_dims(const TextRuntime *rt, int *out_layers, int *out_dim);
int text_runtime_hidden_capture(TextRuntime *rt, const char *prompt, int raw, int thinking,
                                float *out_hidden, char *err, size_t cap);
