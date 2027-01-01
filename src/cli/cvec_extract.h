#pragma once
#include <stddef.h>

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
int run_extract_vector_cli(int argc, char **argv);
int run_eval_cli(int argc, char **argv);
int run_abliterate_cli(int argc, char **argv);
int run_bake_vector_cli(int argc, char **argv);
int run_merge_lora_cli(int argc, char **argv);
