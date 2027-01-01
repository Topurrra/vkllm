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

int run_extract_vector_cli(int argc, char **argv);
int run_eval_cli(int argc, char **argv);
int run_abliterate_cli(int argc, char **argv);
int run_bake_vector_cli(int argc, char **argv);
int run_merge_lora_cli(int argc, char **argv);
int run_merge_cli(int argc, char **argv);
