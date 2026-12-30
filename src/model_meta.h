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
