#pragma once
#include "layer_graph.h"

/* One ordinary committed token. A run can join adjacent recurrent and gated attention blocks
   only when no intermediate value needs publication to another consumer.
   Implementations must validate matrix geometry, resource limits and storage.
   State, history and residual must either all advance or all remain intact. */
typedef struct {
    Layer *layers;
    float *hidden;
    int count, position, ring_slots, hidden_size, intermediate;
    int key_heads, value_heads, key_width, value_width, taps;
    int sigmoid_output, offset_gamma;
    float epsilon;
    int heads;
    float attention_multiplier;
    const float *frequencies;
} DeltaDecodeRun;

enum { DENSE_RUN_MAX=32 };

static inline int dense_run_common(const Layer *l) {
    return !l->gpu && !l->short_conv && !l->moe && !l->cvec &&
        !l->pa_norm && !l->pf_norm && !l->ple_gate.data && !l->scalar &&
        !l->gate_b && !l->up_b && !l->down_b && l->in_norm && l->post_norm;
}

static inline int gated_attention_block(const Layer *l) {
    return l->full && dense_run_common(l) && !l->has_idx && l->kv_src<0 &&
        !l->qpb && !l->vnorm && !l->k_eq_v && !l->attn_gate.data &&
        !l->q_b && !l->k_b && !l->v_b && !l->o_b && !l->window &&
        l->q_norm && l->k_norm && l->rp && l->kc && l->vc;
}

static inline int delta_dense_block(const Layer *l) {
    return !l->full && dense_run_common(l) &&
        l->S && l->conv_ring && l->conv_w && l->A_log && l->dt_bias && l->gnorm;
}

/* An ordinary append can fill an inactive slot without touching any
   readable tap or the entire speculative rollback window. Position is
   published by the caller only after successful completion. */
static inline int delta_inactive_slot(const DeltaDecodeRun *r) {
    return r->taps==4 && r->position>=0 && r->ring_slots>=3+RING_EXTRA;
}
