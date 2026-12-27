#pragma once
#include <stdint.h>
#include "core/public/weight_layout.h"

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

#include "core/public/graph_dims.h"
enum { FAMILY_QWEN4 = 0, FAMILY_QWEN35 = 1, FAMILY_MINICPM5 = 2, FAMILY_INKLING2 = 3, FAMILY_LLAMA = 4 };
/* FAMILY_LLAMA (LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, ...) is a plain dense decoder; the 64 config slots are all in use, so
   its chat settings reuse two of the Inkling-2 slots (that family never reads them there). */
#define C_CHAT C_INK_LOOP_START   /* chat template: bits 0-1 style (0 = ChatML, 1 = Llama-3 headers, 2 = none: --raw only), CHAT_* flags below */
/* style 3 = the [INST] / Zephyr family (SentencePiece-style models): the template kind is in bits CHAT_KIND_SHIFT.. */
enum { CHAT_KIND_SHIFT = 8, CHAT_KIND_MASK = 15, CHAT_KIND_MISTRAL3 = 1, CHAT_KIND_MISTRAL1 = 2, CHAT_KIND_LLAMA2 = 3, CHAT_KIND_ZEPHYR = 4, CHAT_KIND_GEMMA4 = 5, CHAT_KIND_PHI3 = 6 };
/* Gemma 4 (text path; FAMILY_LLAMA with these settings, which reuse more Inkling-2 slots): layer_types 1 = global attention, 2 = sliding window (C_WINDOW);
   every layer's head size, KV heads and MLP width come from its tensors */
#define C_G_FLAGS   C_INK_PASSES      /* bit 0: the global layers have keys = values (no v_proj), bit 1: Gemma 4, bit 2: double-wide MLP in the layers that share KV, bit 3: Superintelligence / reasoning_lm (scalar attn_gate, sandwich post-norms, dual RoPE, softcap, optional value residual) */
#define C_G_SOFTCAP C_INK_GATE_RANK   /* final logit soft-cap * 1000 (0 = none) */
#define C_G_PLE     C_INK_BLOCK       /* width of the per-layer embeddings of the E2B / E4B models (0 = none) */
#define C_G_KVSHARE C_INK_NREL        /* the last n layers read the key/value cache of earlier layers */
#define C_WINDOW C_INK_SWA        /* sliding window (positions) of the layers whose layer_types entry is 2 */
#define C_BOS  C_INK_LOOP_END     /* id of the token that starts a conversation (<s>, <|begin_of_text|>), -1 / 0 = none (see CHAT_BOS) */
enum { CHAT_STYLE_MASK = 3, CHAT_BOS = 4, CHAT_THINK = 8, CHAT_PREAMBLE = 16, CHAT_DATE_NOW = 32, CHAT_RAW_BOS = 64, CHAT_TOOLS_XML = 128, CHAT_TOOLS_JSON = 256, CHAT_TOOLS_QWEN = 4096 };   /* THINK: <think> control (enable_thinking); PREAMBLE: Llama 3.1+ "Cutting Knowledge Date" system header; DATE_NOW: its date is today's, RAW_BOS: the tokenizer starts every plain text with BOS, TOOLS_XML: MiniCPM5's tool format (<function name="..."><param name="...">), TOOLS_JSON: Llama 3.1+ ({"name": ..., "parameters": ...}), TOOLS_QWEN: ChatML <tool_call><function=...> (Qwen3-Coder) */

/* What a .vklm file holds, from its header and tensor directory alone (for --auto and --pull). */
typedef struct {
    uint64_t file_bytes, expert_bytes, engram_bytes, dense_bytes;   /* dense: everything else except the picture encoder */
    uint64_t gpu_dense_bytes;    /* the layers' non-expert weights: what the GPU keeps */
    int family, layers, experts, topk, hidden;
    int has_mtp, has_jev, has_vision;
} ModelFileInfo;
