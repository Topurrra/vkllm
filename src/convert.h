#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *src_dir;      /* local directory containing config.json, tokenizer.json, *.safetensors */
    const char *out_path;     /* destination .vklm file path */
    int expert_type;          /* WT_Q4 (default), WT_KF4, WT_IQ4NL, WT_Q3, WT_Q2A, WT_TQ2, WT_Q8, or WT_F32 */
    int dense_type;           /* WT_Q4, WT_KF4, WT_IQ4NL, WT_Q3, WT_Q2A, WT_TQ2, WT_Q8 (default), or WT_F32 */
    int repack;               /* 1 = emit pre-transposed WT_RP_* tiles on eligible matrices (default 1) */
    int threads;              /* worker threads (0 = auto) */
    int quiet;                /* 1 = suppress stderr progress */
    int hadamard;             /* P2.2: 1 = apply offline Rademacher + Hadamard outlier rotation before low-bit quant */
    int hadamard_block;       /* 32, 64 (default), 128, or 256 */
    /* Wave ML4: Auto mixed-bit quantization under a VRAM or exact file-size budget */
    uint64_t vram_target_bytes;
    uint64_t size_target_bytes;
    const char *imatrix_path;       /* optional QIMAT01 calibration file */
    const char *dense_imatrix_path; /* optional QDIMAT01 calibration file */
    int no_hadamard;                /* 1 = user explicitly passed --no-hadamard */
    /* Optional live progress / cancellation callback (pct in 0..100, eta_s < 0 if unknown).
       Return non-zero to cancel conversion cleanly (deletes .part output). */
    int (*progress_cb)(void *user, double pct, uint64_t written_bytes, const char *detail, double eta_s);
    void *progress_user;
} ConvertOptions;

typedef struct {
    const char *src_path;       /* input .vklm file */
    const char *out_path;       /* output .vklm file */
    int dense_type;             /* target dense weight type (WT_Q2A, WT_Q3, WT_TQ2, WT_Q4, WT_KF4, WT_Q8) */
    int expert_type;            /* target expert weight type (0 or <0 = keep source) */
    int keep_head;              /* 1 = keep embed_tokens & lm_head at source precision (default 1 for 2/3-bit) */
    int hadamard;               /* 1 = apply HAD64/HAD128 outlier rotation to eligible re-quantized projections */
    int hadamard_block;         /* 32, 64 (default), 128, or 256 */
    int repack;                 /* 1 = emit WT_RP_* tiles where eligible (default 1) */
    const char *dense_imatrix;  /* optional QDIMAT01 file path */
    const char *imatrix;        /* optional QIMAT01 file path */
    uint64_t vram_target_bytes; /* Wave ML4: GPU VRAM target (reserves KV + workspace headroom) */
    uint64_t size_target_bytes; /* Wave ML4: exact .vklm output byte target */
    int no_hadamard;            /* 1 = user explicitly passed --no-hadamard */
    int threads;
    int quiet;
    int (*progress_cb)(void *user, double pct, uint64_t written_bytes, const char *detail, double eta_s);
    void *progress_user;
} RequantOptions;

/* Wave ML4: parse human byte size strings like "8G", "6.5GB", "512MiB", "450M", "400000000". Returns 0 on success. */
int vkllm_parse_byte_size(const char *s, uint64_t *out_bytes);

typedef struct {
    const char *src_path;       /* input MoE .vklm file */
    const char *out_path;       /* output slimmed .vklm file */
    float hot_ratio;            /* fraction of experts kept untouched in hot tier (default 0.25) */
    int cold_gu_type;           /* cold gate_up quantization (default WT_Q2A, fallback WT_TQ2 if cols%256!=0) */
    int cold_dn_type;           /* cold down quantization (default WT_Q2A, or WT_Q3 for q2_mix) */
    int hadamard;               /* 1 = rotate cold-tier experts with HAD64/HAD128 (default 1) */
    int hadamard_block;         /* 32, 64 (default), 128, or 256 */
    const char *ecache_path;    /* optional ec_moe_*.bin path (NULL = auto-discover) */
    const char *imatrix_path;   /* optional QIMAT01 path */
    int threads;
    int quiet;
} SlimMoeOptions;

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

/* P2.2: Native C23 .vklm -> .vklm requantizer with Hadamard outlier rotation & optional imatrix. */
int vkllm_requant_vklm(const RequantOptions *opt, char *err, size_t err_cap);

/* P2.3: Native C23 Zipf frequency-guided MoE cold-tail compression (.vklm -> .vklm). */
int vkllm_slim_moe_vklm(const SlimMoeOptions *opt, char *err, size_t err_cap);
