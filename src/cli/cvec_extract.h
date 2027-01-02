#pragma once
#include <stddef.h>
#include <stdint.h>

enum { BAKE_MODE_PROJECT = 0, BAKE_MODE_ADD = 1, BAKE_MODE_SCALE = 2 };

typedef struct {
    const char *src_path;
    const char *out_path;
    const char *imatrix_path;
    const float *dirs;        /* [nl * max_k * d] unit float32 directions */
    const float *scales;      /* [nl * max_k] strength/scale per (layer, k) */
    const int *k_per_layer;   /* [nl] active direction count (0..max_k) on layer l */
    int nl, max_k, d;
    int mode;                 /* BAKE_MODE_PROJECT, BAKE_MODE_ADD, or BAKE_MODE_SCALE */
    int attn_only, mlp_only;
    int repack;
    int threads, quiet;
    int *out_modified_tensors;
    int *out_bias_layers;
    int *out_matrix_layers;
} BakeOptions;

int vkllm_bake_vklm(const BakeOptions *opt, char *err, size_t err_cap);

typedef struct {
    const char *src_path;
    const char *out_path;
    const char *imatrix_path;
    const char *const *adapter_specs; /* [n_adapters] PATH[:SCALE] */
    int n_adapters;
    int repack;
    int threads, quiet;
    int *out_modified_tensors;
    int *out_matched_modules;
} MergeLoraOptions;

int vkllm_merge_lora_vklm(const MergeLoraOptions *opt, char *err, size_t err_cap);

enum {
    MERGE_METHOD_LINEAR = 0,
    MERGE_METHOD_SLERP = 1,
    MERGE_METHOD_TASK_ARITH = 2,
    MERGE_METHOD_TIES = 3,
    MERGE_METHOD_DARE_TIES = 4,
    MERGE_METHOD_DARE_LINEAR = 5,
    MERGE_METHOD_PASSTHROUGH = 6
};

typedef struct {
    const char *path;
    float weight;
    float density;      /* <= 0 means use global density */
} MergeModelInput;

typedef struct {
    const char *path;
    int layer_start;    /* inclusive */
    int layer_end;      /* exclusive */
    float scale;        /* optional residual-writer scale (<= 0 or 1 = untouched) */
} MergeLayerSlice;

typedef struct {
    int layer_start;    /* inclusive output layer */
    int layer_end;      /* exclusive output layer */
    int dst_expert;
    const char *path;
    int src_layer;      /* -1 = same as output layer (or mapped src layer) */
    int src_expert;
    int copy_router;    /* 1 = also splice mlp.gate.weight row & e_score_correction_bias */
} MergeExpertSplice;

typedef struct {
    const char *filter; /* substring matched against tensor name */
    float t;            /* SLERP t override */
} MergeFilterOverride;

typedef struct {
    int method;
    const char *base_path;
    const char *out_path;
    const char *imatrix_path;
    const MergeModelInput *models;
    int n_models;
    const MergeLayerSlice *slices;
    int n_slices;
    const MergeExpertSplice *splices;
    int n_splices;
    const MergeFilterOverride *overrides;
    int n_overrides;
    float t;
    const float *t_curve;
    int n_t_curve;
    float density;
    float lambda;
    int normalize;      /* -1 = method default, 0 = off, 1 = on */
    uint64_t seed;
    int dense_type;     /* <= 0 = keep anchor tensor type */
    int expert_type;    /* <= 0 = keep anchor tensor type */
    int hadamard;
    int hadamard_block;
    int repack;
    int threads;
    int quiet;
    uint64_t recipe_hash;
    int *out_merged_tensors;
    int *out_total_layers;
} MergeModelsOptions;

int vkllm_merge_models_vklm(const MergeModelsOptions *opt, char *err, size_t err_cap);

/* Wave ML4: In-process Model Lab helpers for --serve (/v1/models/lab) with progress & cancellation. */
struct Model;
typedef int (*LabProgressFn)(void *user, const char *stage, double pct, const char *detail);

typedef struct {
    const char *model_path;
    const char *suite;          /* "all" or comma-subset of ppl,coding,json,think,refusal */
    const char *ppl_file;       /* optional custom corpus path */
    const char *out_json_path;  /* optional path to write vkllm.eval/v1 JSON */
    const char *baseline_path;  /* optional baseline vkllm.eval/v1 JSON */
    int eval_window;            /* default 512 */
    int gpu_layers;             /* used only when borrowed_m == NULL */
    int threads;
    LabProgressFn progress_cb;
    void *progress_user;
} LabEvalOptions;

typedef struct {
    int do_ppl, do_coding, do_json, do_think, do_refusal;
    double ppl, prefill_tok_per_s, decode_tok_per_s, elapsed_s;
    int ppl_tokens;
    int coding_passed, coding_total;
    int json_passed, json_total;
    double avg_think_tokens, think_closed_pct;
    int refusal_count, refusal_total;
    double refusal_rate_pct;
} LabEvalResult;

typedef struct {
    const char *model_path;
    const char *out_path;
    const char *preset;         /* "concise-think" | "refusal" */
    const char *layers;         /* NULL or "FIRST-LAST" */
    const char *method;         /* "svd" | "mean" */
    int rank;                   /* 1..4 */
    int max_pairs;              /* 2..256 */
    int gpu_layers;
    int threads;
    LabProgressFn progress_cb;
    void *progress_user;
} LabExtractOptions;

typedef struct {
    const char *src_path;
    const char *out_path;
    const char *preset;         /* "refusal" | "concise-think" */
    const char *cvec_path;      /* optional pre-extracted vector */
    const char *save_cvec_path; /* optional output vector path */
    const char *layers;         /* "auto" or "FIRST-LAST" */
    float strength;             /* default 1.0 */
    int rank;                   /* default 1 */
    int max_pairs;              /* default 16 */
    int attn_only, mlp_only;
    int gpu_layers, threads;
    LabProgressFn progress_cb;
    void *progress_user;
} LabAbliterateOptions;

typedef struct {
    const char *src_path;
    const char *out_path;
    const char *cvec_spec;      /* PATH[:SCALE] */
    const char *mode;           /* "add" | "project" | "scale" */
    const char *layers;         /* NULL or "FIRST-LAST" */
    int threads;
    LabProgressFn progress_cb;
    void *progress_user;
} LabBakeOptions;

int vkllm_lab_eval(struct Model *borrowed_m, const LabEvalOptions *opt, LabEvalResult *out, char *err, size_t err_cap);
int vkllm_lab_extract_vector(struct Model *borrowed_m, const LabExtractOptions *opt, char *err, size_t err_cap);
int vkllm_lab_abliterate(struct Model *borrowed_m, const LabAbliterateOptions *opt, int *out_layers, int *out_tensors, char *err, size_t err_cap);
int vkllm_lab_bake_vector(const LabBakeOptions *opt, int *out_tensors, char *err, size_t err_cap);

/* Wave ML5: Local batched rollout & deterministic verifier engine (GRPO / DPO / SFT JSONL). */
typedef struct {
    const char *model_path;
    const char *prompts_path;   /* JSONL or plain-text file (1 prompt per line) */
    const char *out_path;       /* output JSONL path */
    const char *format;         /* "grpo" (default), "dpo", "sft" */
    const char *verifier;       /* "auto" (default), "json", "number", "contains", "none" */
    const char *verify_cmd;     /* CLI-only external command (MUST be NULL in --serve!) */
    const char *system_prompt;  /* optional system prompt override */
    const char *cvec_spec;      /* optional runtime steering PATH[:SCALE] */
    const char *cvec_mode;      /* "project" | "add" */
    const char *const *lora_specs;
    int n_lora;
    int n_rollouts;             /* --n (default 4, 1..32) */
    int max_tokens;             /* default 256 */
    float temperature;          /* default 0.8 */
    float top_p;                /* default 0.95 */
    int top_k;                  /* default 40 */
    float min_gap;              /* DPO min (best - worst) gap or SFT min reward */
    int min_gap_set;
    int no_think;               /* 1 = prefill empty <think></think> prefix */
    int verify_timeout_ms;      /* default 15000 */
    uint64_t seed;              /* default 42 */
    int gpu_layers;             /* default 99 */
    int threads;
    int quiet;
    LabProgressFn progress_cb;
    void *progress_user;
} LabRolloutOptions;

typedef struct {
    int n_prompts;
    int total_rollouts;
    int emitted_records;
    int passed_rollouts;        /* reward >= 0.5 */
    double mean_reward;
    double pass_rate_pct;
    double decode_tok_per_s;
    double elapsed_s;
} LabRolloutResult;

int vkllm_lab_rollout(struct Model *borrowed_m, const LabRolloutOptions *opt,
                      LabRolloutResult *out, char *err, size_t err_cap);

int run_extract_vector_cli(int argc, char **argv);
int run_eval_cli(int argc, char **argv);
int run_abliterate_cli(int argc, char **argv);
int run_bake_vector_cli(int argc, char **argv);
int run_merge_lora_cli(int argc, char **argv);
int run_merge_cli(int argc, char **argv);
int run_rollout_cli(int argc, char **argv);
