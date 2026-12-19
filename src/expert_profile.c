#include "expert_profile.h"

#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROFILE_PHASES = 3, GAP_BUCKETS = 7 };

typedef struct {
    uint64_t rows, assignments, grouped_sets, cold, adjacent_pairs;
    uint64_t overlap_sum, gap[GAP_BUCKETS];
    uint64_t known_grouped_bytes, unknown_byte_sets;
    uint64_t row_position;
} LayerPhase;

/* Only active for explicitly requested CLI traces. The two forecasts spend
   the same top-k budget, and both are fixed before the next row is seen. */
enum { PREDICT_MAX_K = 32 };
typedef struct {
    int valid, previous[PREDICT_MAX_K], popular[PREDICT_MAX_K], n;
    uint64_t rows, observations, reuse_hits, history_hits;
    uint64_t reuse_bytes, history_bytes, unknown_rows;
    uint64_t resident_predictions, missing_predictions, unknown_predictions;
    uint64_t correct_missing, unused_missing, resident_bytes, missing_bytes;
    uint64_t useful_missing_bytes, unused_missing_bytes;
} Prediction;

struct ExpertProfile {
    int layers, experts, topk;
    LayerPhase *stats;
    uint64_t *last_row;
    uint64_t *seen_stamp;
    uint64_t stamp;
    Prediction *predict;
    uint64_t *frequency;
};

static int mul_size(size_t a, size_t b, size_t *out) {
    if (a && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static void add_sat(uint64_t *value, uint64_t amount) {
    *value = amount > UINT64_MAX - *value ? UINT64_MAX : *value + amount;
}

static size_t cell_index(const ExpertProfile *p, int phase, int layer) {
    return (size_t)phase * (size_t)p->layers + (size_t)layer;
}

ExpertProfile *expert_profile_open(int layers, int experts, int topk) {
    if (layers <= 0 || experts <= 0 || topk <= 0 || topk > experts) return NULL;
    size_t cells, history, last_count;
    if (!mul_size((size_t)PROFILE_PHASES, (size_t)layers, &cells) ||
        !mul_size(cells, (size_t)experts, &history) ||
        !mul_size(history, sizeof(uint64_t), &last_count)) return NULL;
    if (layers > 256 || last_count > 8u*1024*1024) return NULL;
    ExpertProfile *p = (ExpertProfile *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->layers = layers; p->experts = experts; p->topk = topk;
    p->stats = (LayerPhase *)calloc(cells, sizeof(*p->stats));
    p->last_row = (uint64_t *)calloc(history, sizeof(*p->last_row));
    p->seen_stamp = (uint64_t *)calloc((size_t)experts, sizeof(*p->seen_stamp));
    if (!p->stats || !p->last_row || !p->seen_stamp) {
        expert_profile_close(p);
        return NULL;
    }
    return p;
}

int expert_profile_prediction_enable(ExpertProfile *p) {
    if (!p || p->topk > PREDICT_MAX_K) return 0;
    if (p->predict) return 1;
    /* expert_profile_open bounded the larger three-phase history. */
    Prediction *layers = calloc((size_t)p->layers, sizeof(*layers));
    uint64_t *frequency = calloc((size_t)p->layers * p->experts, sizeof(*frequency));
    if (!layers || !frequency) { free(layers); free(frequency); return 0; }
    p->predict = layers;
    p->frequency = frequency;
    return 1;
}

/* Only an incremented ID can move up the list. Resolve equal counts by ID. */
static void prediction_increment(Prediction *d, uint64_t *freq, int e, int k) {
    add_sat(&freq[e], 1);
    int i = 0;
    while (i < d->n && d->popular[i] != e) i++;
    if (i == d->n && d->n < k) d->n++;
    while (i) {
        int prev = d->popular[i-1];
        if (freq[prev] > freq[e] || (freq[prev] == freq[e] && prev < e)) break;
        if (i < k) d->popular[i] = prev;
        i--;
    }
    if (i < k) d->popular[i] = e;
}

static void prediction_record(ExpertProfile *p, enum ModelProfPhase phase,
                              int layer, int rows, const int *ids, uint64_t pair_bytes,
                              ExpertProfileResidencyFn residency, void *residency_ctx) {
    Prediction *d = p->predict + layer;
    /* Never train on verification candidates. Break adjacency across gaps. */
    if (phase != MP_DECODE || rows != 1) { d->valid = 0; return; }
    for (int i = 0; i < p->topk; i++) {
        if (ids[i] < 0 || ids[i] >= p->experts) { d->valid = 0; return; }
        for (int j = 0; j < i; j++)
            if (ids[j] == ids[i]) { d->valid = 0; return; }
    }
    if (d->valid) {
        add_sat(&d->observations, 1);
        if (!pair_bytes) add_sat(&d->unknown_rows, 1);
        for (int i = 0; i < p->topk; i++)
            for (int j = 0; j < p->topk; j++) {
                if (ids[i] == d->previous[j]) {
                    add_sat(&d->reuse_hits, 1);
                    add_sat(&d->reuse_bytes, pair_bytes);
                }
                if (ids[i] == d->popular[j]) {
                    add_sat(&d->history_hits, 1);
                    add_sat(&d->history_bytes, pair_bytes);
                }
            }
        for (int j = 0; j < p->topk; j++) {
            int state = residency ? residency(residency_ctx, layer, d->previous[j]) : -1;
            if (state == 1) { add_sat(&d->resident_predictions, 1); add_sat(&d->resident_bytes, pair_bytes); }
            else if (state == 0) {
                add_sat(&d->missing_predictions, 1); add_sat(&d->missing_bytes, pair_bytes);
                int used = 0;
                for (int i = 0; i < p->topk; i++) if (ids[i] == d->previous[j]) { used = 1; break; }
                if (used) {
                    add_sat(&d->correct_missing, 1);
                    add_sat(&d->useful_missing_bytes, pair_bytes);
                } else {
                    add_sat(&d->unused_missing, 1);
                    add_sat(&d->unused_missing_bytes, pair_bytes);
                }
            } else add_sat(&d->unknown_predictions, 1);
        }
    }
    uint64_t *freq = p->frequency + (size_t)layer * p->experts;
    for (int i = 0; i < p->topk; i++) {
        d->previous[i] = ids[i];
        prediction_increment(d, freq, ids[i], p->topk);
    }
    add_sat(&d->rows, 1);
    d->valid = 1;
}

void expert_profile_record(ExpertProfile *p, enum ModelProfPhase phase,
                           int layer, int rows, const int *topi,
                           uint64_t pair_bytes,
                           ExpertProfileResidencyFn residency, void *residency_ctx) {
    if (!p || !topi || rows <= 0 || layer < 0 || layer >= p->layers ||
        phase < MP_PROMPT || phase > MP_VERIFY) return;
    size_t ci = cell_index(p, (int)phase, layer);
    LayerPhase *s = &p->stats[ci];
    size_t base = ci * (size_t)p->experts;
    uint64_t *last = p->last_row + base;
    uint64_t grouped = 0;
    if (++p->stamp == 0) {
        memset(p->seen_stamp, 0, (size_t)p->experts * sizeof(*p->seen_stamp));
        p->stamp = 1;
    }
    if (p->predict) prediction_record(p, phase, layer, rows, topi, pair_bytes, residency, residency_ctx);
    for (int r = 0; r < rows; ++r) {
        uint64_t overlap = 0;
        for (int k = 0; k < p->topk; ++k) {
            int e = topi[(size_t)r * (size_t)p->topk + (size_t)k];
            if (e < 0 || e >= p->experts) continue;
            ++s->assignments;
            /* One-based row stamps deduplicate without scanning a bitmap per row. */
            if (last[e] == s->row_position + 1) continue;
            if (last[e] && last[e] == s->row_position) ++overlap;
            if (p->seen_stamp[e] != p->stamp) {
                p->seen_stamp[e] = p->stamp;
                ++grouped;
            }
            if (last[e]) {
                uint64_t gap = s->row_position >= last[e] ? s->row_position - last[e] : 0;
                unsigned bucket = gap == 0 ? 0 : gap == 1 ? 1 : gap <= 3 ? 2 :
                                  gap <= 7 ? 3 : gap <= 15 ? 4 : gap <= 31 ? 5 : 6;
                ++s->gap[bucket];
            } else ++s->cold;
            last[e] = s->row_position + 1;
        }
        if (s->row_position) {
            ++s->adjacent_pairs;
            s->overlap_sum += overlap;
        }
        add_sat(&s->row_position, 1);
        add_sat(&s->rows, 1);
    }
    /* Count unique experts in this invocation; byte accounting is logical. */
    add_sat(&s->grouped_sets, grouped);
    if (pair_bytes) {
        uint64_t bytes = grouped * pair_bytes;
        if (grouped && bytes / grouped != pair_bytes) add_sat(&s->unknown_byte_sets, grouped);
        else add_sat(&s->known_grouped_bytes, bytes);
    } else if (grouped) add_sat(&s->unknown_byte_sets, grouped);
}

void expert_profile_print(const ExpertProfile *p) {
    if (!p) return;
    if (p->predict) for (int l = 0; l < p->layers; l++) {
        const Prediction *d = p->predict + l;
        if (!d->rows) continue;
        const uint64_t *freq = p->frequency + (size_t)l * p->experts;
        fprintf(stderr, "PROFILE expert_prediction layer=%d topk=%d decode_rows=%" PRIu64
                " scored_rows=%" PRIu64 " previous_hits=%" PRIu64 " frequency_hits=%" PRIu64
                " previous_known_bytes=%" PRIu64 " frequency_known_bytes=%" PRIu64
                " unknown_byte_rows=%" PRIu64 " observed_id_counts=", l, p->topk, d->rows, d->observations,
                d->reuse_hits, d->history_hits, d->reuse_bytes, d->history_bytes, d->unknown_rows);
        int first = 1;
        for (int e = 0; e < p->experts; e++) if (freq[e]) {
            fprintf(stderr, "%s%d:%" PRIu64, first ? "" : ",", e, freq[e]);
            first = 0;
        }
        fputc('\n', stderr);
        fprintf(stderr, "PROFILE expert_prefetch layer=%d policy=previous boundary=before_demand"
                " resident=%" PRIu64 " absent=%" PRIu64 " unknown=%" PRIu64
                " useful_absent=%" PRIu64 " unused_absent=%" PRIu64
                " resident_known_bytes=%" PRIu64 " absent_known_bytes=%" PRIu64
                " useful_known_bytes=%" PRIu64 " unused_known_bytes=%" PRIu64
                " unpriced_rows=%" PRIu64 "\n", l, d->resident_predictions, d->missing_predictions,
                d->unknown_predictions, d->correct_missing, d->unused_missing, d->resident_bytes,
                d->missing_bytes, d->useful_missing_bytes, d->unused_missing_bytes, d->unknown_rows);
    }
    static const char *phase_name[PROFILE_PHASES] = { "prompt", "decode", "verify" };
    for (int ph = 0; ph < PROFILE_PHASES; ++ph) {
        LayerPhase total = {0};
        int any = 0;
        for (int l = 0; l < p->layers; ++l) {
            const LayerPhase *s = &p->stats[cell_index(p, ph, l)];
            if (!s->rows) continue;
            any = 1;
            total.rows += s->rows; total.assignments += s->assignments;
            total.grouped_sets += s->grouped_sets; total.cold += s->cold;
            total.adjacent_pairs += s->adjacent_pairs; total.overlap_sum += s->overlap_sum;
            total.known_grouped_bytes += s->known_grouped_bytes;
            total.unknown_byte_sets += s->unknown_byte_sets;
            for (int b = 0; b < GAP_BUCKETS; ++b) total.gap[b] += s->gap[b];
        }
        if (!any) continue;
        fprintf(stderr, "expert_profile scope=overall phase=%s rows=%" PRIu64
                " assignments=%" PRIu64 " grouped_expert_sets=%" PRIu64
                " cold=%" PRIu64 " adjacent_pairs=%" PRIu64
                " adjacent_overlap_sum=%" PRIu64 " grouped_weight_bytes=%" PRIu64
                " unknown_byte_sets=%" PRIu64 " gap0=%" PRIu64 " gap1=%" PRIu64
                " gap2_3=%" PRIu64 " gap4_7=%" PRIu64 " gap8_15=%" PRIu64
                " gap16_31=%" PRIu64 " gap32p=%" PRIu64 " verify_rejected_rows_included=%d\n",
                phase_name[ph], total.rows, total.assignments, total.grouped_sets,
                total.cold, total.adjacent_pairs, total.overlap_sum,
                total.known_grouped_bytes, total.unknown_byte_sets,
                total.gap[0], total.gap[1], total.gap[2], total.gap[3],
                total.gap[4], total.gap[5], total.gap[6], ph == MP_VERIFY);
        for (int l = 0; l < p->layers; ++l) {
            const LayerPhase *s = &p->stats[cell_index(p, ph, l)];
            if (!s->rows) continue;
            fprintf(stderr, "expert_profile scope=layer phase=%s layer=%d rows=%" PRIu64
                    " assignments=%" PRIu64 " grouped_expert_sets=%" PRIu64
                    " cold=%" PRIu64 " adjacent_pairs=%" PRIu64
                    " adjacent_overlap_sum=%" PRIu64 " grouped_weight_bytes=%" PRIu64
                    " unknown_byte_sets=%" PRIu64 " gap0=%" PRIu64 " gap1=%" PRIu64
                    " gap2_3=%" PRIu64 " gap4_7=%" PRIu64 " gap8_15=%" PRIu64
                    " gap16_31=%" PRIu64 " gap32p=%" PRIu64 " verify_rejected_rows_included=%d\n",
                    phase_name[ph], l, s->rows, s->assignments, s->grouped_sets,
                    s->cold, s->adjacent_pairs, s->overlap_sum,
                    s->known_grouped_bytes, s->unknown_byte_sets,
                    s->gap[0], s->gap[1], s->gap[2], s->gap[3], s->gap[4],
                    s->gap[5], s->gap[6], ph == MP_VERIFY);
        }
    }
}

void expert_profile_close(ExpertProfile *p) {
    if (!p) return;
    free(p->stats); free(p->last_row);
    free(p->seen_stamp); free(p->predict); free(p->frequency); free(p);
}
