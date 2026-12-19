/* Entropy-bound DiffusionGemma sampler. See docs/DIFFUSIONGEMMA.md for
 * the pinned model, generation loop and numerical comparison contract. */
#include "diffusiongemma.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "requires binary32");
_Static_assert(SIZE_MAX / DG_CANVAS / DG_VOCAB >= sizeof(float) + sizeof(uint16_t),
               "canvas matrices exceed size_t");

static const size_t elements = (size_t)DG_CANVAS * DG_VOCAB;

size_t dg_canvas_workspace_bytes(void) {
    return elements * (sizeof(float) + sizeof(uint16_t));
}

typedef struct {
    uint32_t draft[DG_CANVAS];
    uint32_t argmax[DG_CANVAS];
    uint32_t sampled[DG_CANVAS];
    double uniforms[DG_CANVAS];
    double entropy[DG_CANVAS];
} Canvas;

static int cancelled(const DGCallbacks *cb) {
    return cb->cancelled && cb->cancelled(cb->user);
}

static DGStatus producer_status(const DGCallbacks *cb, int rc, DGStatus failure) {
    if (rc > 0 || cancelled(cb)) return DG_CANCELLED;
    return rc < 0 ? failure : DG_OK;
}

static DGStatus draw_ids(const DGCallbacks *cb, uint32_t *ids) {
    memset(ids, 0xff, DG_CANVAS * sizeof(*ids));
    DGStatus status = producer_status(cb, cb->random_ids(cb->user, ids), DG_RANDOM_ERROR);
    if (status != DG_OK) return status;
    for (unsigned i = 0; i < DG_CANVAS; ++i)
        if (ids[i] >= DG_VOCAB) return DG_RANDOM_ERROR;
    return DG_OK;
}

static DGStatus draw_uniforms(const DGCallbacks *cb, double *values) {
    for (unsigned i = 0; i < DG_CANVAS; ++i) values[i] = -1.0;
    DGStatus status = producer_status(cb, cb->uniforms(cb->user, values), DG_RANDOM_ERROR);
    if (status != DG_OK) return status;
    for (unsigned i = 0; i < DG_CANVAS; ++i)
        if (!(values[i] >= 0.0 && values[i] < 1.0)) return DG_RANDOM_ERROR;
    return DG_OK;
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/* Finite bounded scores only. Round ties to an even BF16 significand. */
static uint16_t to_bf16(float value) {
    uint32_t bits = float_bits(value);
    return (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1u)) >> 16);
}

/* Keep scaled logits in FP32. Accumulate the softmax normalizer and entropy
 * in double to avoid a large-vocabulary sequential FP32 reduction. Revisit
 * the row for the draw instead of allocating a probability matrix. */
static DGStatus sample_row(Canvas *c, unsigned i, float *row, uint16_t *previous,
                           float temperature, int *stable) {
    unsigned best = 0;
    for (unsigned j = 0; j < DG_VOCAB; ++j) {
        if ((float_bits(row[j]) & UINT32_C(0x7fffffff)) > float_bits(30.0f))
            return DG_INVALID_LOGITS;
        row[j] /= temperature;
        previous[j] = to_bf16(row[j]);
        if (row[j] > row[best]) best = j;
    }
    if (*stable && best != c->argmax[i]) *stable = 0;
    c->argmax[i] = best;

    const double peak = row[best];
    double mass = 0.0, weighted_gap = 0.0;
    for (unsigned j = 0; j < DG_VOCAB; ++j) {
        double gap = peak - row[j];
        double weight = exp(-gap);
        mass += weight;
        weighted_gap += gap * weight;
    }
    c->entropy[i] = log(mass) + weighted_gap / mass;

    double threshold = c->uniforms[i] * mass;
    double cumulative = 0.0;
    unsigned token = 0;
    for (; token + 1 < DG_VOCAB; ++token) {
        cumulative += exp((double)row[token] - peak);
        if (cumulative > threshold) break;
    }
    c->sampled[i] = token;
    return DG_OK;
}

/* draft already holds a complete fresh noise draw. Only accepted positions
 * survive this step. Equal entropies retain ascending position order. */
static void accept_samples(Canvas *c) {
    unsigned order[DG_CANVAS];
    for (unsigned i = 0; i < DG_CANVAS; ++i) {
        unsigned k = i;
        while (k > 0 && c->entropy[order[k - 1]] > c->entropy[i]) {
            order[k] = order[k - 1];
            --k;
        }
        order[k] = i;
    }
    double prior = 0.0;
    for (unsigned k = 0; k < DG_CANVAS && prior <= 0.1; ++k) {
        unsigned i = order[k];
        c->draft[i] = c->sampled[i];
        prior += c->entropy[i];
    }
}

static DGStatus denoise(const DGCallbacks *cb, uint32_t prefix_length,
                        size_t budget, float *scores, uint16_t *previous, DGResult *result) {
    Canvas c;
    DGStatus status = draw_ids(cb, c.draft);
    if (status != DG_OK) return status;

    for (unsigned remaining = DG_MAX_STEPS; remaining > 0; --remaining) {
        if (cancelled(cb)) return DG_CANCELLED;
        /* A short decoder write must fail even when a prior row was valid. */
        memset(scores, 0xff, elements * sizeof(*scores));
        if (cancelled(cb)) return DG_CANCELLED;
        int first = remaining == DG_MAX_STEPS;
        int rc = cb->decode(cb->user, prefix_length, remaining, c.draft,
                            first ? NULL : previous, scores);
        status = producer_status(cb, rc, DG_DECODER_ERROR);
        if (status != DG_OK) return status;
        status = draw_uniforms(cb, c.uniforms);
        if (status != DG_OK) return status;

        int stable = !first;
        double entropy_sum = 0.0;
        float temperature = 0.4f + 0.4f * ((float)remaining / DG_MAX_STEPS);
        for (unsigned i = 0; i < DG_CANVAS; ++i) {
            if (cancelled(cb)) return DG_CANCELLED;
            size_t offset = (size_t)i * DG_VOCAB;
            status = sample_row(&c, i, scores + offset, previous + offset, temperature, &stable);
            if (status != DG_OK) return status;
            entropy_sum += c.entropy[i];
        }
        if (cancelled(cb)) return DG_CANCELLED;
        status = draw_ids(cb, c.draft);
        if (status != DG_OK) return status;
        accept_samples(&c);
        int converged = stable && entropy_sum / DG_CANVAS < 0.005;
        if (!converged && remaining > 1) continue;

        DGResult final = {0};
        final.steps = DG_MAX_STEPS - remaining + 1;
        final.converged = converged;
        while (final.count < DG_CANVAS && final.count < budget) {
            uint32_t id = c.argmax[final.count];
            final.ids[final.count++] = id;
            if (id == 1 || id == 106 || id == 50) {
                final.eos = 1;
                break;
            }
        }
        if (cancelled(cb)) return DG_CANCELLED;
        *result = final;
        return DG_OK;
    }
    return DG_DECODER_ERROR;  /* remaining == 1 always finalizes */
}

DGStatus dg_generate_canvas(const DGCallbacks *cb, uint32_t prefix_length,
                            size_t budget, DGResult *result) {
    if (!result) return DG_INVALID_ARGUMENT;
    *result = (DGResult){0};
    if (!budget) return DG_OK;
    if (!cb || !cb->decode || !cb->random_ids || !cb->uniforms ||
        !prefix_length || prefix_length > DG_CONTEXT - DG_CANVAS)
        return DG_INVALID_ARGUMENT;
    if (cancelled(cb)) return DG_CANCELLED;

    float *scores = malloc(elements * sizeof(*scores));
    if (!scores) return DG_NO_MEMORY;
    uint16_t *previous = malloc(elements * sizeof(*previous));
    DGStatus status = DG_NO_MEMORY;
    if (previous) {
        status = denoise(cb, prefix_length, budget, scores, previous, result);
        free(previous);
    }
    free(scores);
    return status;
}
