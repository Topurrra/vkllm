/* Isolated Nemotron 3.5 Lightning reference. No model or file-format ABI. */
#ifndef VKLLM_NEMOTRON_LIGHTNING_H
#define VKLLM_NEMOTRON_LIGHTNING_H

#include <stddef.h>

enum {
    NL_HIDDEN = 2688, NL_HEADS = 64, NL_LANES = 64, NL_GROUPS = 8,
    NL_STATE_WIDTH = 128, NL_INNER = NL_HEADS * NL_LANES,
    NL_CHANNELS = NL_INNER + 2 * NL_GROUPS * NL_STATE_WIDTH,
    NL_PROJECTED = NL_INNER + NL_CHANNELS + NL_HEADS,
    NL_HISTORY = NL_CHANNELS * 3,
    NL_STATE = NL_INNER * NL_STATE_WIDTH,
    NL_MAMBA_SCRATCH = NL_STATE + NL_CHANNELS + NL_INNER,
    NL_EXPERTS = 128, NL_TOP_K = 6
};

typedef enum { NL_OK, NL_INVALID, NL_NONFINITE } nl_status;

typedef struct { const float *data; size_t count; } nl_view;
typedef struct { float *data; size_t count; } nl_buffer;

typedef struct {
    nl_view taps;      /* [NL_CHANNELS,4], oldest first */
    nl_view bias;      /* [NL_CHANNELS] */
    nl_view a_log, d, dt_bias; /* each [NL_HEADS] */
    nl_view gamma;     /* [NL_INNER] */
} nl_mamba_weights;

typedef struct {
    nl_buffer history; /* [NL_CHANNELS,3] raw xBC, oldest first */
    nl_buffer ssm;     /* [NL_HEADS,NL_LANES,NL_STATE_WIDTH] */
} nl_mamba_state;

typedef struct {
    unsigned id[NL_TOP_K];
    float weight[NL_TOP_K];
} nl_route;

/* All counts are float capacities. Use disjoint contiguous caller-owned objects.
 * Zero history and ssm at sequence start. Scratch is disposable even on error.
 * State and outputs are unchanged on error. Use IEEE binary32 without fast math. */

/* One unpadded token. projected[NL_PROJECTED] = gate | x | B | C | dt.
 * Return gated grouped RMS output[NL_INNER] before out_proj.
 * Requires scratch[NL_MAMBA_SCRATCH]. */
nl_status nl_mamba_step(nl_mamba_state state, nl_mamba_weights weights,
                        nl_view projected, nl_buffer scratch, nl_buffer output);

/* Gate logits and additive choice correction each have NL_EXPERTS entries.
 * Requires scratch[NL_EXPERTS]. Returns descending rank, lower ID first on ties. */
nl_status nl_select_experts(nl_view logits, nl_view correction, nl_buffer scratch,
                            nl_route *route);

/* Supply the unmodified selector result and unweighted outputs in route order
 * [NL_TOP_K,NL_HIDDEN].
 * shared, scratch and output each require NL_HIDDEN floats. */
nl_status nl_merge_experts(const nl_route *route, nl_view routed, nl_view shared,
                           nl_buffer scratch, nl_buffer output);

#endif
