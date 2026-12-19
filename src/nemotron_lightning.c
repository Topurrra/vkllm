/* Single-token F32 equation reference for the pinned Lightning checkpoint. */
#include "nemotron_lightning.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "Lightning requires binary32 floats");
_Static_assert(NL_HEADS % NL_GROUPS == 0, "whole heads per SSM group");

static int readable(nl_view view, size_t need)
{
    return view.data != NULL && view.count >= need;
}

static int writable(nl_buffer buffer, size_t need)
{
    return buffer.data != NULL && buffer.count >= need;
}

static int all_finite(const float *v, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static float sigmoid(float x)
{
    float e = expf(-fabsf(x));
    return x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
}

static float silu(float x)
{
    return x * sigmoid(x);
}

static float softplus(float x)
{
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

/* Preserve raw history until all downstream arithmetic succeeds. */
static int causal_conv(nl_mamba_weights w, const float *history, const float *xbc,
                       float *conv)
{
    for (size_t c = 0; c < NL_CHANNELS; ++c) {
        const float *tap = w.taps.data + 4 * c;
        const float *prev = history + 3 * c;
        float sum = prev[0] * tap[0] + prev[1] * tap[1] +
                    prev[2] * tap[2] + xbc[c] * tap[3];
        sum += w.bias.data[c];
        if (!isfinite(sum)) return 0;
        conv[c] = silu(sum);
    }
    return 1;
}

static int selective_update(nl_mamba_weights w, const float *old, const float *conv,
                            const float *dt, const float *gate, float *next, float *out)
{
    const float *b = conv + NL_INNER;
    const float *c = b + NL_GROUPS * NL_STATE_WIDTH;
    for (size_t h = 0; h < NL_HEADS; ++h) {
        size_t offset = (h / (NL_HEADS / NL_GROUPS)) * NL_STATE_WIDTH;
        float raw = dt[h] + w.dt_bias.data[h];
        float rate = expf(w.a_log.data[h]);
        if (!isfinite(raw) || !isfinite(rate)) return 0;
        /* Match the eager torch_forward lower bound, with no upper clamp. */
        float step = fmaxf(0.001f, softplus(raw));
        float exponent = -rate * step;
        if (!isfinite(exponent)) return 0;
        float decay = expf(exponent);
        for (size_t lane = 0; lane < NL_LANES; ++lane) {
            size_t i = h * NL_LANES + lane;
            size_t row = i * NL_STATE_WIDTH;
            float y = 0.0f;
            for (size_t j = 0; j < NL_STATE_WIDTH; ++j) {
                float updated = old[row + j] * decay + (step * b[offset + j]) * conv[i];
                if (!isfinite(updated)) return 0;
                next[row + j] = updated;
                y += updated * c[offset + j];
            }
            out[i] = (y + w.d.data[h] * conv[i]) * silu(gate[i]);
            if (!isfinite(out[i])) return 0;
        }
    }
    return 1;
}

static int grouped_norm(float *out, const float *gamma)
{
    const size_t width = NL_INNER / NL_GROUPS;
    for (size_t start = 0; start < NL_INNER; start += width) {
        float sum = 0.0f;
        for (size_t i = start; i < start + width; ++i)
            sum += out[i] * out[i];
        if (!isfinite(sum)) return 0;
        float inv = 1.0f / sqrtf(sum / (float)width + 1e-5f);
        for (size_t i = start; i < start + width; ++i) {
            out[i] = (out[i] * inv) * gamma[i];
            if (!isfinite(out[i])) return 0;
        }
    }
    return 1;
}

nl_status nl_mamba_step(nl_mamba_state state, nl_mamba_weights w, nl_view projected,
                        nl_buffer scratch, nl_buffer output)
{
    if (!writable(state.history, NL_HISTORY) || !writable(state.ssm, NL_STATE) ||
        !readable(w.taps, NL_CHANNELS * 4) || !readable(w.bias, NL_CHANNELS) ||
        !readable(w.a_log, NL_HEADS) || !readable(w.d, NL_HEADS) ||
        !readable(w.dt_bias, NL_HEADS) || !readable(w.gamma, NL_INNER) ||
        !readable(projected, NL_PROJECTED) || !writable(scratch, NL_MAMBA_SCRATCH) ||
        !writable(output, NL_INNER))
        return NL_INVALID;
    if (!all_finite(projected.data, NL_PROJECTED) || !all_finite(w.a_log.data, NL_HEADS))
        return NL_NONFINITE;

    const float *xbc = projected.data + NL_INNER;
    const float *dt = xbc + NL_CHANNELS;
    float *next = scratch.data;
    float *conv = next + NL_STATE;
    float *out = conv + NL_CHANNELS;

    /* Other nonfinite operands propagate through the checked arithmetic. */
    if (!causal_conv(w, state.history.data, xbc, conv) ||
        !selective_update(w, state.ssm.data, conv, dt, projected.data, next, out) ||
        !grouped_norm(out, w.gamma.data))
        return NL_NONFINITE;

    for (size_t i = 0; i < NL_CHANNELS; ++i) {
        float *history = state.history.data + 3 * i;
        history[0] = history[1];
        history[1] = history[2];
        history[2] = xbc[i];
    }
    memcpy(state.ssm.data, next, NL_STATE * sizeof(float));
    memcpy(output.data, out, NL_INNER * sizeof(float));
    return NL_OK;
}

nl_status nl_select_experts(nl_view logits, nl_view correction, nl_buffer scratch,
                            nl_route *route)
{
    if (!readable(logits, NL_EXPERTS) || !readable(correction, NL_EXPERTS) ||
        !writable(scratch, NL_EXPERTS) || route == NULL)
        return NL_INVALID;
    float *choice = scratch.data;
    for (unsigned i = 0; i < NL_EXPERTS; ++i) {
        if (!isfinite(logits.data[i])) return NL_NONFINITE;
        choice[i] = sigmoid(logits.data[i]) + correction.data[i];
        if (!isfinite(choice[i])) return NL_NONFINITE;
    }

    nl_route selected;
    float sum = 0.0f;
    for (size_t k = 0; k < NL_TOP_K; ++k) {
        unsigned best = 0;
        for (unsigned i = 1; i < NL_EXPERTS; ++i)
            if (choice[i] > choice[best]) best = i;
        choice[best] = -INFINITY;
        selected.id[k] = best;
        selected.weight[k] = sigmoid(logits.data[best]);
        sum += selected.weight[k];
    }
    for (size_t k = 0; k < NL_TOP_K; ++k)
        selected.weight[k] = (selected.weight[k] / (sum + 1e-20f)) * 2.5f;
    *route = selected;
    return NL_OK;
}

nl_status nl_merge_experts(const nl_route *route, nl_view routed, nl_view shared,
                           nl_buffer scratch, nl_buffer output)
{
    if (route == NULL || !readable(routed, NL_TOP_K * NL_HIDDEN) ||
        !readable(shared, NL_HIDDEN) || !writable(scratch, NL_HIDDEN) ||
        !writable(output, NL_HIDDEN))
        return NL_INVALID;
    float total = 0.0f;
    for (size_t k = 0; k < NL_TOP_K; ++k) {
        if (!isfinite(route->weight[k])) return NL_NONFINITE;
        if (route->id[k] >= NL_EXPERTS || route->weight[k] < 0.0f ||
            route->weight[k] > 2.5f)
            return NL_INVALID;
        for (size_t j = 0; j < k; ++j)
            if (route->id[j] == route->id[k]) return NL_INVALID;
        total += route->weight[k];
    }
    /* Near-zero sigmoid sums may yield less than 2.5 due to the epsilon. */
    if (total > 2.5f + 32.0f * FLT_EPSILON) return NL_INVALID;
    for (size_t i = 0; i < NL_HIDDEN; ++i) {
        float sum = 0.0f;
        for (size_t k = 0; k < NL_TOP_K; ++k)
            sum += route->weight[k] * routed.data[k * NL_HIDDEN + i];
        scratch.data[i] = sum + shared.data[i];
        if (!isfinite(scratch.data[i])) return NL_NONFINITE;
    }
    memcpy(output.data, scratch.data, NL_HIDDEN * sizeof(float));
    return NL_OK;
}
