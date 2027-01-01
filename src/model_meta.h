/* Planning-only reader for VKLLM001 / QWEN4PC1. Not an executable-model
   validator: names/layouts needed by a particular architecture, tokenizer
   contents and weight values are the responsibilities of its loader. */
#pragma once
#include "formats/public/vklm_format.h"
#include "formats/public/gguf_tokenizer.h"
#include "platform.h"

typedef struct ModelMeta ModelMeta;
typedef enum {
    MODEL_META_OK = 0, MODEL_META_ABSENT, MODEL_META_UNSUPPORTED,
    MODEL_META_MALFORMED, MODEL_META_IO, MODEL_META_NOMEM, MODEL_META_ARGUMENT
} ModelMetaStatus;

/* Opens the UTF-8 path once; reads just the fixed header and complete tensor
   directory from that handle. No mmap, tokenizer/weight reads or model load.
   *out receives a new owned object only on OK, NULL on failure. Do not reuse
   a slot holding a live object. Optional err[errcap] gets a bounded diagnostic.
   The directory is capped at 100,000 records (15.2 MB plus one pointer/record).
   Changing the file in place while reading is unsupported; an opened object's
   contents do not track subsequent changes. */
ModelMetaStatus model_meta_open(const char *path, ModelMeta **out, char *err, size_t errcap);
void model_meta_free(ModelMeta *m);

/* All views are borrowed until free; tensor index is the original file order.
   Header carries raw config (VKLLM_CFG_N entries) and layer types (first
   cfg[C_LAYERS] entries). Unknown/unused slots are not inferred. Named lookup
   doesn't rewrite aliases or synthesize a missing tied lm_head descriptor. */
const VkllmHeader *model_meta_header(const ModelMeta *m);
const VkllmTensor *model_meta_tensor(const ModelMeta *m, uint32_t index);
const VkllmTensor *model_meta_find(const ModelMeta *m, const char *name);
const ModelFileInfo *model_meta_info(const ModelMeta *m);

/* ModelFileInfo keeps legacy per-descriptor category accounting. For total
   physical payload represented in the directory, count the union of ranges:
   tied/aliased views, padding, header, directory and tokenizer aren't extra
   weights. This is neither resident memory nor traffic per pass. */
uint64_t model_meta_storage_bytes(const ModelMeta *m);

/* Separate local GGUF contract; native reader/pull/catalog admission unchanged.
   Successful GGUF metadata owns the actual read-only mapping used by load.
   Parsing/tokenizer construction reads header metadata and directory, not weight
   payload. No converted model is written. Open files must stay immutable. */
typedef struct {
    uint64_t converted_bytes, tokenizer_bytes, metadata_bytes, parse_workspace;
    uint32_t context, version, q4_tensors, q8_tensors, q4_k_tensors, q6_k_tensors, tq2_tensors, iq4_nl_tensors;
    float rope_multiplier;
    int qwen3; /* dense Qwen3 uses split-half rotation and Q/K RMS */
    int lfm2;  /* dense Liquid short-convolution/attention stack */
    int lfm3;
    int gemma4; /* Gemma 4 dense, PLE, KV-sharing, or MoE */
    int hd_global, rot_global, nkv_global;
    int chat_ok;   /* 1 when a built-in chat template was detected from GGUF metadata/tokens */
    int rope_neox; /* 1 for split-half RoPE (qwen2/qwen3/lfm2/lfm3/gemma4); 0 for interleaved (llama/mistral) */
    char arch[16]; /* normalized general.architecture */
    float swa_theta;
    float rope_theta_global;
} ModelGgufInfo;
typedef struct {
    uint64_t source_bytes, converted_offset; /* UINT64_MAX = mapped F32 or K block */
    uint32_t ggml_type;
} ModelGgufTensor;
int model_path_has_gguf_magic(const char *path);
ModelMetaStatus model_meta_open_local(const char *path, ModelMeta **out, char *err, size_t errcap);
const ModelGgufInfo *model_meta_gguf_info(const ModelMeta *m);
const ModelGgufTensor *model_meta_gguf_tensor(const ModelMeta *m, uint32_t i);
const MappedFile *model_meta_gguf_mapping(const ModelMeta *m);
const Tokenizer *model_meta_gguf_tokenizer(const ModelMeta *m);
static inline uint64_t gguf_arena_bytes(const ModelGgufInfo *g) {
    return g->converted_bytes ? g->converted_bytes+63u : 0;
}

/* Wave ML2: Universal LoRA adapter loader (HuggingFace PEFT dir / .safetensors & llama.cpp .gguf). */
#define VKLLM_LORA_MAX_ADAPTERS 4

enum {
    LORA_ROLE_OTHER = -1,
    LORA_ROLE_ATTN_Q = 0,
    LORA_ROLE_ATTN_K = 1,
    LORA_ROLE_ATTN_V = 2,
    LORA_ROLE_ATTN_O = 3,
    LORA_ROLE_MLP_GATE = 4,
    LORA_ROLE_MLP_UP = 5,
    LORA_ROLE_MLP_DOWN = 6,
    LORA_ROLE_SH_GATE = 7,
    LORA_ROLE_SH_UP = 8,
    LORA_ROLE_SH_DOWN = 9,
    LORA_ROLE_LIN_IN = 10,
    LORA_ROLE_LIN_OUT = 11,
    LORA_ROLE_LIN_Z = 12,
    LORA_ROLE_COUNT = 13
};

typedef struct {
    char target_name[128];   /* canonical .vklm tensor name, e.g. "layers.0.self_attn.q_proj.weight" */
    int layer;               /* 0..MAX_LAYERS-1, or -1 for non-layer tensors (embed_tokens / lm_head) */
    int role;                /* LORA_ROLE_* (0..11 runtime, LORA_ROLE_OTHER merge-only) */
    int expert;              /* -1 for 2D matrix, >= 0 for per-expert slice in 3D MoE tensor */
    int row_sub;             /* 0 = full rows, 1 = first half of gate_up_proj, 2 = second half */
    int rank;                /* adapter rank r (1..256) */
    int rows, cols;          /* target slice dims: B is [rows, rank], A is [rank, cols] */
    float alpha_scale;       /* use_rslora ? alpha / sqrt(r) : alpha / r */
    float *A;                /* owned FP32 [rank * cols], already scaled by alpha_scale */
    float *B;                /* owned FP32 [rows * rank] */
} VkllmLoraModule;

typedef struct {
    char path[1024];
    float user_scale;
    float base_alpha;
    int max_rank;
    int use_rslora;
    VkllmLoraModule *mods;
    int n_mods, cap_mods;
} VkllmLoraAdapter;

int  vkllm_lora_parse_spec(const char *spec, char *path_out, size_t path_cap, float *scale_out, float def_scale);
int  vkllm_lora_load(const char *path, float user_scale, VkllmLoraAdapter *out, char *err, size_t err_cap);
void vkllm_lora_free(VkllmLoraAdapter *ad);
