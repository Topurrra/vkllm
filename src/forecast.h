/* Pure, allocation-free model of logical target-pass traffic. No discovery,
   loading, calibration, inference or configuration reads. vkllm.ceiling/v1
   input normalization belongs to 4.10.2; all sizes are bytes, rates are B/s
   (multiply decimal GB/s by 1e9 in the caller). Public structs may be zeroed. */
#ifndef VKLLM_FORECAST_H
#define VKLLM_FORECAST_H
#include <stddef.h>
#include <stdint.h>

typedef enum { FC_MISSING, FC_KNOWN, FC_NO_BANDWIDTH, FC_NO_TRAFFIC,
               FC_NOT_MODELED, FC_NEEDS_OBSERVATION } FcAvailability;
typedef struct { uint64_t value; FcAvailability why; } FcBytes;
typedef struct { double value; FcAvailability why; } FcRate;
#define FC_BYTES(n) ((FcBytes){(n), FC_KNOWN})
/* Input byte/count fields: FC_MISSING (zero-initialized) or FC_KNOWN only.
   FC_BYTES(0) means a known zero, NOT missing. Inactive inputs should be zeroed. */
typedef enum { FC_OK, FC_INVALID, FC_OVERFLOW } FcStatus;
typedef enum { FC_BW_NONE, FC_BW_ASSUMED, FC_BW_MEASURED } FcEvidence;
typedef struct { double bytes_s; FcEvidence source; } FcBandwidth;
typedef enum { FC_HEAD_UNKNOWN, FC_FULL, FC_TIED_FULL, FC_SHORTLIST,
               FC_TIED_SHORTLIST } FcHead;
typedef enum { FC_KV_F16, FC_KV_Q8, FC_KV_Q4, FC_KV_BIPHASIC } FcKvFormat;

/* One physical attention consumer/group; visits includes repeats. positions
   is the SUM of actual positions read across target rows, after causal/window/
   page/index selection. owner_rows is writes across rows (0 for a KV sharer).
   One packed row is for ONE head and ONE of K,V; consumers do not multiply by
   query head count. Missing group geometry may be canonical FC_MISSING.
   fc_kv_row_bytes expects effective format AFTER runtime F16 fallback. */
typedef struct {
    uint32_t visits, kv_heads;
    FcBytes packed_row, positions, owner_rows;
} FcKvGroup;
/* Index/recurrent terms: unit_bytes * read/write units. Include all visits.
   E.g. DeltaNet: one S unit of 4*nv*dk*dv per read/write per visit; one
   channel unit of 4*(2*nk*dk+nv*dv), read min(ctx-1,kernel-1) times,
   written once. Repeat per row for verification. Represent index compression,
   Inkling convolution and Engram rings the same way; NOT resident state size. */
typedef struct { FcBytes unit_bytes, read_units, write_units; } FcStateTerm;
/* complete=1,n=0 denotes a known absent component. An incomplete inventory
   with n=0 is unknown, not zero. The same rule applies to kv_complete. */
typedef struct { const FcStateTerm *items; size_t n; int complete; } FcStateList;
typedef struct {
    uint32_t rows, scored_rows;                  /* rows>=1, 0<=scored<=rows */
    FcBytes body;                               /* packed shared/dense bytes per pass including layer visits, EXCLUDING final mixer */
    FcBytes final_mix_norm, final_mix_down, final_mix_up; /* per scored row; all zero for no final HC */
    FcBytes per_layer_embedding, engram, unresolved; /* per-pass ancillary bytes. unresolved=FC_BYTES(0) only for a complete inventory */
    FcHead head; uint32_t vocab, shortlist, hidden; /* shortlisted path must already be eligible */
    FcBytes embedding_row, head_row;            /* packed native bytes per row */
    /* Uniform-sized routed experts. All visits/repeats already included in
       routed_all. Dense model: e=k=0 and routed_all=FC_BYTES(0). If metadata
       is incomplete set routing_known=0; do not treat as dense. Optional
       routed_actual is an externally supplied exact union in BYTES for THIS
       verification pass, summed per visit (not a global set of expert IDs). */
    int routing_known; uint32_t experts, top_k;
    FcBytes routed_all, routed_actual;
    const FcKvGroup *kv; size_t n_kv; int kv_complete;
    FcStateList recurrent, index;
    FcBandwidth local_bw, pcie_bw, storage_bw;
    int include_pcie, include_storage;           /* no implicit SSD/PCIe demand */
    FcRate expert_miss_fraction;                /* FC_KNOWN in [0,1] or FC_MISSING */
    FcBytes storage_bytes;                      /* per pass; not deducted from local */
} FcWorkload;
typedef struct {
    FcBytes experts, total;                    /* logical B/pass */
    FcRate local_s, pcie_bytes, pcie_s, storage_s; /* PCIe scenario bytes may be fractional; stage times in seconds/pass */
    FcRate memory_passes_s, serialized_passes_s, overlap_passes_s;
} FcBound;
typedef struct {
    FcBytes body, final_mixer, input_embedding, native_head, q2_screen;
    FcBytes per_layer_embedding, engram, unresolved;
    FcBytes kv_read, kv_write, recurrent_read, recurrent_write, index_read, index_write;
    FcBytes expert_union_min, expert_union_max; /* possible union, independent of whether observed */
    FcBound minimum_traffic, maximum_traffic;   /* identical for known union/ordinary pass */
    FcRate committed_tokens_s;                 /* never deduced from rows or target passes/s */
} FcResult;

/* Q8: D+2*(D/32), Q4: D/2+4*(D/32), F16: 2*D. Reject non-block shapes
   rather than guessing runtime fallback (effective format is caller-owned). */
FcStatus fc_kv_row_bytes(FcKvFormat fmt, uint32_t head_dim, FcBytes *out);
/* Construct the two ordinary DeltaNet recurrent terms for one context row,
   including physical layer/loop visits. ctx counts the current row. Append
   terms for additional rows if the workload explicitly models verification;
   do not infer acceptance or add snapshot traffic to ordinary decoding. */
FcStatus fc_delta_terms(uint32_t visits, uint64_t ctx, uint32_t key_heads,
                        uint32_t value_heads, uint32_t dk, uint32_t dv,
                        uint32_t conv_kernel, FcStateTerm out[2]);
/* Return FC_OK for a coherent partial forecast (inspect each 'why'). Reject
   inconsistent dimensions, invalid evidence, nonfinite arithmetic or overflow;
   on hard error out is cleared, never a partial previous result.
   No CPU/GPU/PCIe/SSD rates or acceptance assumed. Scored-row head sweeps and
   final mixes are logical per-row reads (no speculative cross-row reuse
   claimed); the caller supplies other per-pass visits and state schedules.
   For ordinary prefill score only its final row; this is NOT a prefill FLOP
   predictor. Exclude MTP, draft, vision, idle experts, process peaks and
   inactive payloads. Tied FULL counts looked-up rows inside the scored head
   table (if scored_rows>0); tied shortlist counts the lookup separately, as
   the selected IDs/intersection are unknown. min/max are routing bounds, not
   confidence intervals or observations. */
FcStatus fc_forecast(const FcWorkload *in, FcResult *out);
#endif
