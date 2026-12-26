/* The planner borrows validated metadata and requests a resource estimate.
   The execution provider prices its actual state sizes without exposing them. */
#pragma once
#include "core/public/graph_dims.h"
#include <stdint.h>

struct ModelMeta;
/* Static allocation ledger, not RSS or bandwidth. Unknown bits identify missing
   evidence; an incomplete total is a lower bound, never proof of a fit. */
enum {
    MODEL_MEM_INK = 1u, MODEL_MEM_SIDECAR = 2u, MODEL_MEM_MEDIA = 4u,
    MODEL_MEM_DEVICE = 8u, MODEL_MEM_DISK = 16u, MODEL_MEM_OVERHEAD = 32u
};
typedef struct {
    uint64_t mapped, cache, repack, head_index, kv, recurrent, undo, scratch;
    uint64_t repack_payload; /* subset before the per-allocation large-page allowance */
    uint64_t snapshot_payload, snapshots, temporary, host_peak;
    uint64_t device, device_growth, staging, device_kv_initial, host_fallback_peak;
    uint64_t draft, draft_mapped;
    uint64_t converted_weights, format_metadata, format_parse_workspace;
    unsigned unknown;
    int batch_rows, kv_format, kv_auto_bound, kv_attention, kernel_repack;
    int gpu_layers, draft_gpu_layers, prefill_only, snapshot_copies;
} ModelMemory;

typedef struct {
    int ctx_len;        /* maximum tokens in a conversation */
    int batch;          /* prompt tokens processed together */
    int engram_direct;  /* read the n-gram table straight from SSD (bypassing the OS cache) */
    int preload;        /* ask the OS to load all non-Engram weights into RAM at start */
    int repack;         /* Task 4.6.3: x86 only - at load time copy the dense Q8/Q4/KF4 weights that run on the CPU
                           into RAM pre-transposed into the 4-row kernel's group order, so dot_rows4 streams
                           contiguous groups instead of re-transposing every token (faster writing, +RAM for the
                           copy); 0 = off (bit-for-bit unchanged) */
    int repack_experts; /* x86 only - at load time copy routed CPU expert weights into 2 MB huge pages
                           pre-transposed into the 4-row kernel's group order (+RAM); 0 = off */
    int repack_cache;   /* x86 only - cache pre-transposed 4-row repack tables on disk (<model>.rp4)
                           for instant zero-RAM mapping; 0 = off */
    double ram_budget;  /* GB of host RAM the preload may use (0 = auto from the physical RAM): beyond it, routed experts read from the SSD on demand */
    int mtp;            /* enable the multi-token-prediction draft head (if the file has one) */
    int gpu_layers;     /* layers to run on the GPU (-1 = as many as fit, 0 = none) */
    int gpu_prefill_only; /* prefill-sized chunks (16+ tokens; not verify batches) run on the GPU while decode stays on the CPU:
                             for shared-RAM built-in GPUs (e.g. Intel UHD) where prefill is compute-bound and decode is
                             RAM-bandwidth-bound; 0 = off (everything routes by gpu_layers, unchanged) */
    int gpu_device;     /* which GPU (index in the Vulkan device list) */
    int gpu_experts;    /* MoE: layers whose routed experts live in GPU memory (-1 = automatic, 0 = none) */
    int gpu_expert_cache; /* MoE: MB of GPU memory for the hot-expert cache (-1 = automatic, 0 = off) */
    int moe_prefill_gpu;  /* MoE: prompt chunks run their experts grouped on the GPU (cached ones and streamed ones) */
    int prompt_refill;    /* MoE: the experts a prompt used most go into the hot-expert cache before the answer */
    int moe_prefill_min;  /* MoE grouped prefill: stream an uncached expert chosen by at least this many rows of a chunk
                             (0 = built-in default 32, -1 = tuned from timings: answers can then differ between runs) */
    int kv_initial;       /* GPU key/value cache: positions to start with, grown as needed (0 = the whole context) */
    int fast_scores;    /* two-step word scoring: 0 = off, 1 = on for big vocabularies, 2 = always (tests) */
    float skip_inputs;  /* input skipping while writing: 0 = off; 0.5 = skip the smallest half of the inputs of
                           the down/output projections and a quarter of the others (needs column copies) */
    int skip_all;       /* test: also skip projections where less than 20% would be left out */
    int draft_words;    /* the draft layer guesses among the words with the lowest numbers (the common ones)
                           and the rarer words already in the chat; 0 = all words */
    int draft_strict;   /* test: keep to those words even when the chat brings many new rare ones */
    int copy_ahead;     /* when the answer repeats earlier text, guess the words that followed it there */
    int copy_max;       /* with DFlash: the longest copy block (0 = 16, at most SPEC_MAX) */
    int copy_strong;    /* with DFlash: a match of this many words makes the copy block win over the draft (0 = 8; -1 = never) */
    int draft_gpu_layers; /* DFlash draft in GPU memory: 0 = no (CPU), -1 = if it fits, > 0 = yes, placed before the model's layers */
    const char *draft_model; /* DFlash draft file (convert.py --draft-model); empty = none */
    int dflash_block;   /* tokens a DFlash block verifies at once (2-16; 0 = the block size of the draft) */
    int spec_max;       /* most draft tokens to keep undo snapshots for (0 = 4) */
    const char *control_vector; /* control vector file (GGUF, llama.cpp format: direction.N = one vector per layer) */
    float cvec_scale;   /* how strongly it is applied (1 = fully) */
    int cvec_mode;      /* CVEC_PROJECT: remove the direction from the layer output; CVEC_ADD: add it */
    int cvec_first, cvec_last;  /* only layers first..last (0, 0 = every layer the file has) */
    int kv_type;        /* key/value cache of the full-attention layers: -1 = auto (the best that fits), 0 = f16, 1 = q8, 2 = q4 */
    int kv_sparse_pages; /* Quest sparse decode attention (Task 4.6.1): attend to the first 64 tokens, the last 64 and the top
                           kv_sparse_pages 16-token pages between them, chosen with the max(q.kmin, q.kmax) envelope bound;
                           0 = full attention over the whole conversation (unchanged) */
    const char *kv_ssd; /* temporary spill file for cold 16-token KV pages ("" = off: the whole cache stays in RAM) */
    int ink_passes;     /* Inkling-2: run the loop core this many times (0 = the model file's own value, e.g. 4 for Inkblot-2-mini) */
    const char *solospec; /* SoloSpec draft sidecar (tools/convert.py --solospec-adapter): the base model drafts through its
                             own dense layers with this LoRA applied on the fly, then verifies the guesses in one batch */
    int gpu_head;       /* output head (final norm + lm_head) and word picking on the GPU: -1 = when all layers are there and
                           it fits in the GPU memory left over (never at the cost of layers or the hot-expert cache), 0 = never */
    int gpu_replay;     /* record a decode step on the GPU once and submit it again for the next tokens (0 = record every step) */
    int auto_gpu_limit; /* managed advisory cap on -1 (not an explicit count) */
    uint64_t auto_cache_base; /* protected bytes for live Auto cache sizing */
    int loopres;        /* explicit raw CPU target only, requires a validated repeated-layer graph */
    int evidence_role;  /* opt-in GPU diagnostics, 0 off, 1 target, 2 external draft */
} ModelOptions;

/* Directory-only. Both views are borrowed. Does not map weights or create
   a device. gpu_layers is the selected positive layer count (0 means CPU). */
int model_memory_estimate(const struct ModelMeta *meta, const ModelOptions *opt,
                          int threads, int gpu_layers, int slots, int prefix,
                          int vision, ModelMemory *out);
/* Bounded fixed-header sizing for DFlash. Return 0 for a compatible shape,
   1 for absent/unsupported evidence, -1 for a known incompatible header.
   No payload, allocator, or device validation. */
int model_memory_dflash(const struct ModelMeta *target, const char *path,
                        ModelOptions *opt, int threads, ModelMemory *out);
int model_memory_plain_draft(const struct ModelMeta *meta);
