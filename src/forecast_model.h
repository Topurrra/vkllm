/* Metadata-only adapter to forecast.h. No I/O, calibration or model loading.
   meta is borrowed for the call; all output fields are values, never borrowed.
   Ordinary target only (not MTP, draft, vision, snapshot or host peak bytes). */
#ifndef VKLLM_FORECAST_MODEL_H
#define VKLLM_FORECAST_MODEL_H
#include "forecast.h"
#include "model_meta.h"

typedef struct {
    uint32_t rows, scored_rows; /* actual target rows in ONE pass; ordinary prefill scores 1 */
    uint32_t context;           /* visible positions including the last row; >= rows */
    FcKvFormat kv;             /* explicitly chosen format; no guessed Auto policy */
    uint32_t shortlist;         /* 0=full; otherwise caller has resolved target eligibility */
    uint32_t selected_kv;       /* 0=dense; actual selected positions for eligible single-row non-indexed layers */
    FcBytes routed_actual;      /* optional measured/supplied expert-union bytes, not acceptance */
    FcBandwidth local_bw, pcie_bw, storage_bw; /* supplied evidence, B/s */
    int include_pcie, include_storage;
    FcRate expert_miss_fraction;
    FcBytes storage_bytes;
} FcModelPass;

enum {
    FC_MODEL_BODY_GAP=1u, FC_MODEL_HEAD_GAP=2u, FC_MODEL_EXPERT_GAP=4u,
    FC_MODEL_STATE_GAP=8u, FC_MODEL_ENGRAM_GAP=16u, FC_MODEL_UNCLASSIFIED=32u,
    FC_MODEL_FINAL_GAP=64u
};
typedef enum {
    FC_MODEL_OK, FC_MODEL_PARTIAL, FC_MODEL_UNSUPPORTED,
    FC_MODEL_BAD_INPUT, FC_MODEL_OVERFLOW
} FcModelStatus;
typedef struct {
    FcResult traffic;
    unsigned gaps;             /* incomplete components on FC_MODEL_PARTIAL */
    FcKvFormat effective_kv;
    int kv_fallback, shortlist_fallback;
    char reason[160];          /* first concrete gap or hard-error reason */
} FcModelResult;

/* Supports Qwen3.5/3.6 dense and Qwen4 MoE. Up to 256 layers and 65,536
   contiguous rows per single pass, context <= INT_MAX. O(directory + layer
   lookups + rows), fixed scratch, no dynamic allocations. Bounds use one
   traversal of dense weights per batch, expert union over target rows, and
   one logical head scan/final mix per scored row; they are not cache counters
   or committed tok/s. Matches ceiling.py's ordinary target byte components,
   not its residency or prefill-FLOP estimates. Unlike its broad body prefix
   matching, only loader-recognized roles count, and missing required roles
   withhold the total. Identical native-head/embedding views are tied even
   when named separately. Each batched context is summed explicitly; indexed
   attention uses its selected groups only above budget, otherwise its normal
   window. No speculative acceptance, physical cache reuse or transfer
   fraction is inferred. PARTIAL preserves individually known terms; other
   unsuccessful statuses return no usable forecast. No metadata retained. */
FcModelStatus fc_forecast_model(const ModelMeta *meta, const FcModelPass *pass,
                                FcModelResult *out);
#endif
