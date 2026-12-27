#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *src_dir;      /* local directory containing config.json, tokenizer.json, *.safetensors */
    const char *out_path;     /* destination .vklm file path */
    int expert_type;          /* WT_Q4 (default), WT_KF4, WT_Q8, or WT_F32 */
    int dense_type;           /* WT_Q4, WT_KF4, WT_Q8 (default), or WT_F32 */
    int repack;               /* 1 = emit pre-transposed WT_RP_* tiles on eligible matrices (default 1) */
    int threads;              /* worker threads (0 = auto) */
    int quiet;                /* 1 = suppress stderr progress */
    /* Optional live progress / cancellation callback (pct in 0..100, eta_s < 0 if unknown).
       Return non-zero to cancel conversion cleanly (deletes .part output). */
    int (*progress_cb)(void *user, double pct, uint64_t written_bytes, const char *detail, double eta_s);
    void *progress_user;
} ConvertOptions;

/* Validate config.json text in memory before downloading multi-GB safetensors shards.
   Caller must hold server_json_enter() if called concurrently inside --serve.
   Returns 0 if supported by vkllm_convert_safetensors; writes friendly error to err and returns -1 otherwise. */
int vkllm_preflight_safetensors_json(const char *json_text, size_t json_len, char *err, size_t err_cap);

/* Native C11 HuggingFace safetensors -> .vklm v2 converter (0 Python/NumPy).
   Also automatically delegates single-file .gguf inputs to vkllm_convert_gguf.
   Returns 0 on success; on error writes human-friendly message to err[err_cap] and returns -1. */
int vkllm_convert_safetensors(const ConvertOptions *opt, char *err, size_t err_cap);

/* Native C11 single-file .gguf -> .vklm v2 converter (0 Python/NumPy).
   Supports dense & MoE GGUF architectures (llama, mistral, qwen2, qwen3, qwen3moe, superintelligence)
   and streaming dequantization of F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K..Q6_K/IQ4_NL/IQ4_XS
   into pre-transposed WT_RP_* tiles. opt->src_dir is the path to the input .gguf file. */
int vkllm_convert_gguf(const ConvertOptions *opt, char *err, size_t err_cap);
