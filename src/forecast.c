/* See forecast.h for the workload/evidence contract. */
#include "forecast.h"
#include <math.h>
#include <string.h>

static FcBytes missing(void) { FcBytes z = {0, FC_MISSING}; return z; }
static FcRate rate(double v, FcAvailability why) { FcRate r = {v, why}; return r; }
static int flag(int f) { return f == 0 || f == 1; }
static int valid_u(FcBytes x) { return x.why == FC_KNOWN || x.why == FC_MISSING; }
static int zero(FcBytes x) { return x.why == FC_KNOWN && x.value == 0; }
static int bandwidth(FcBandwidth x) {
    if (!isfinite(x.bytes_s)) return 0;
    return x.source == FC_BW_NONE ? x.bytes_s == 0 :
           (x.source == FC_BW_ASSUMED || x.source == FC_BW_MEASURED) && x.bytes_s > 0;
}

static FcBytes add(FcBytes a, FcBytes b, FcStatus *s) {
    if (a.why != FC_KNOWN || b.why != FC_KNOWN) return missing();
    if (UINT64_MAX - a.value < b.value) { *s = FC_OVERFLOW; return missing(); }
    return FC_BYTES(a.value + b.value);
}
static FcBytes mul(FcBytes a, FcBytes b, FcStatus *s) {
    if (zero(a) || zero(b)) return FC_BYTES(0);
    if (a.why != FC_KNOWN || b.why != FC_KNOWN) return missing();
    if (UINT64_MAX / a.value < b.value) { *s = FC_OVERFLOW; return missing(); }
    return FC_BYTES(a.value * b.value);
}
/* Exact floor(n*k/e) without a wide product. k,e are 32-bit and k<=e. */
static FcBytes share(FcBytes n, uint32_t k, uint32_t e) {
    if (n.why != FC_KNOWN) return missing();
    return FC_BYTES((n.value / e) * k + (n.value % e) * k / e);
}
static FcRate arithmetic(double v, int positive, FcStatus *s) {
    if (!isfinite(v) || (positive && v == 0)) { *s = FC_OVERFLOW; return rate(0, FC_MISSING); }
    return rate(v, FC_KNOWN);
}
static FcRate seconds(FcRate bytes, FcBandwidth bw, FcStatus *s) {
    if (bytes.why != FC_KNOWN) return bytes;
    if (bytes.value == 0) return rate(0, FC_KNOWN);
    if (bw.source == FC_BW_NONE) return rate(0, FC_NO_BANDWIDTH);
    return arithmetic(bytes.value / bw.bytes_s, 1, s);
}
static FcRate as_real(FcBytes n) {
    return rate(n.why == FC_KNOWN ? (double)n.value : 0, n.why);
}
static FcRate inverse(FcRate t, FcStatus *s) {
    if (t.why != FC_KNOWN) return t;
    if (t.value == 0) return rate(0, FC_NO_TRAFFIC);
    return arithmetic(1.0 / t.value, 1, s);
}
static FcRate combine(FcRate a, FcRate b, int overlap, FcStatus *s) {
    if (a.why != FC_KNOWN) return a;
    if (b.why != FC_KNOWN) return b;
    return arithmetic(overlap ? (a.value > b.value ? a.value : b.value) : a.value + b.value, 0, s);
}

FcStatus fc_kv_row_bytes(FcKvFormat fmt, uint32_t d, FcBytes *out) {
    if (!out) return FC_INVALID;
    *out = missing();
    if (!d) return FC_INVALID;
    if (fmt == FC_KV_F16) *out = FC_BYTES((uint64_t)2 * d);
    else if (d % 32) return FC_INVALID;
    else if (fmt == FC_KV_Q8) *out = FC_BYTES((uint64_t)d + 2 * (d / 32));
    else if (fmt == FC_KV_Q4) *out = FC_BYTES((uint64_t)d / 2 + 4 * (d / 32));
    else if (fmt == FC_KV_BIPHASIC) { if (d % 64) return FC_INVALID; *out = FC_BYTES((uint64_t)(d / 32) * 10); }
    else return FC_INVALID;
    return FC_OK;
}

FcStatus fc_delta_terms(uint32_t visits, uint64_t ctx, uint32_t nk,
                        uint32_t nv, uint32_t dk, uint32_t dv, uint32_t k,
                        FcStateTerm out[2]) {
    if (!out) return FC_INVALID;
    memset(out, 0, 2 * sizeof(*out));
    if (!visits || !ctx || !nk || !nv || !dk || !dv || !k) return FC_INVALID;
    FcStatus s = FC_OK;
    FcBytes state = mul(FC_BYTES((uint64_t)nv * dk), FC_BYTES((uint64_t)4 * dv), &s);
    FcBytes chan = add(mul(FC_BYTES((uint64_t)nk * dk), FC_BYTES(2), &s),
                       FC_BYTES((uint64_t)nv * dv), &s);
    chan = mul(chan, FC_BYTES(4), &s);
    uint64_t history = ctx < k ? ctx - 1 : (uint64_t)k - 1;
    FcBytes read = mul(FC_BYTES(history), FC_BYTES(visits), &s);
    if (s != FC_OK) return s;
    out[0] = (FcStateTerm){state, FC_BYTES(visits), FC_BYTES(visits)};
    out[1] = (FcStateTerm){chan, read, FC_BYTES(visits)};
    return FC_OK;
}

static FcStatus weights(const FcWorkload *p, FcResult *r, FcStatus *s) {
    FcBytes f = FC_BYTES(p->scored_rows), rows = FC_BYTES(p->rows);
    int short_head = p->head == FC_SHORTLIST || p->head == FC_TIED_SHORTLIST;
    int tied = p->head == FC_TIED_FULL || p->head == FC_TIED_SHORTLIST;
    if (p->head < FC_HEAD_UNKNOWN || p->head > FC_TIED_SHORTLIST ||
        (tied && p->embedding_row.why == FC_KNOWN && p->head_row.why == FC_KNOWN &&
         p->embedding_row.value != p->head_row.value) ||
        (!short_head && p->shortlist) ||
        (short_head && (!p->shortlist || p->shortlist > p->vocab || !p->hidden || p->hidden % 32)) ||
        (p->head != FC_HEAD_UNKNOWN && !p->vocab) ||
        zero(p->embedding_row) || zero(p->head_row)) return FC_INVALID;

    r->body = p->body;
    /* Keep HC separate from body: no double-counting a root tensor for each layer. */
    if (p->scored_rows) {
        FcBytes mix = add(add(p->final_mix_norm, p->final_mix_down, s), p->final_mix_up, s);
        r->final_mixer = mul(mix, f, s);
    } else r->final_mixer = FC_BYTES(0);
    r->per_layer_embedding = p->per_layer_embedding;
    r->engram = p->engram;
    r->unresolved = p->unresolved;
    r->input_embedding = (p->head == FC_TIED_FULL && p->scored_rows) ? FC_BYTES(0) :
                         (p->head == FC_HEAD_UNKNOWN && p->scored_rows) ? missing() :
                         mul(p->embedding_row, rows, s);
    if (!p->scored_rows) {
        r->native_head = r->q2_screen = FC_BYTES(0);
    } else if (p->head == FC_HEAD_UNKNOWN) {
        r->native_head = r->q2_screen = missing();
    } else {
        r->native_head = mul(mul(p->head_row, FC_BYTES(short_head ? p->shortlist : p->vocab), s), f, s);
        r->q2_screen = FC_BYTES(0);
        if (short_head) {
            uint64_t nb = p->hidden / 32;
            FcBytes sweep = mul(FC_BYTES(2 * nb + ((nb + 3) / 4) * 32), FC_BYTES(p->vocab), s);
            r->q2_screen = mul(sweep, f, s);
        }
    }
    return FC_OK;
}
static FcStatus experts(const FcWorkload *p, FcResult *r) {
    FcBytes lo = missing(), hi = missing();
    if (!flag(p->routing_known)) return FC_INVALID;
    if (!p->routing_known) {
        if (p->experts || p->top_k) return FC_INVALID;
    } else if (!p->experts) {
        if (p->top_k || (p->routed_all.why == FC_KNOWN && !zero(p->routed_all))) return FC_INVALID;
        lo = hi = FC_BYTES(0);
    } else {
        uint64_t cap = (uint64_t)p->top_k * p->rows;
        if (!p->top_k || p->top_k > p->experts || zero(p->routed_all)) return FC_INVALID;
        lo = share(p->routed_all, p->top_k, p->experts);
        hi = share(p->routed_all, cap < p->experts ? (uint32_t)cap : p->experts, p->experts);
    }
    r->expert_union_min = lo;
    r->expert_union_max = hi;
    if (p->routed_actual.why == FC_KNOWN) {
        if ((lo.why == FC_KNOWN && p->routed_actual.value < lo.value) ||
            (hi.why == FC_KNOWN && p->routed_actual.value > hi.value) ||
            (p->routed_all.why == FC_KNOWN && p->routed_actual.value > p->routed_all.value))
            return FC_INVALID;
        lo = hi = p->routed_actual;
    }
    r->minimum_traffic.experts = lo;
    r->maximum_traffic.experts = hi;
    return FC_OK;
}
static FcStatus kv_state(const FcWorkload *p, FcResult *r, FcStatus *s) {
    FcBytes rd = FC_BYTES(0), wr = FC_BYTES(0);
    if (!flag(p->kv_complete) || (p->n_kv && !p->kv) ||
        p->n_kv > SIZE_MAX / sizeof(*p->kv)) return FC_INVALID;
    for (size_t i = 0; i < p->n_kv; ++i) {
        const FcKvGroup *g = &p->kv[i];
        if (!g->visits || !g->kv_heads || !valid_u(g->packed_row) || zero(g->packed_row) ||
            !valid_u(g->positions) || !valid_u(g->owner_rows) ||
            (g->owner_rows.why == FC_KNOWN && g->owner_rows.value > p->rows)) return FC_INVALID;
        /* packed_row=one head of K or V; reads per consumer, writes per owner. */
        FcBytes pair = mul(mul(g->packed_row, FC_BYTES((uint64_t)2 * g->kv_heads), s), FC_BYTES(g->visits), s);
        rd = add(rd, mul(pair, g->positions, s), s);
        wr = add(wr, mul(pair, g->owner_rows, s), s);
    }
    r->kv_read = p->kv_complete ? rd : missing();
    r->kv_write = p->kv_complete ? wr : missing();
    return FC_OK;
}
static FcStatus terms(FcStateList l, FcBytes *rd, FcBytes *wr, FcStatus *s) {
    *rd = *wr = FC_BYTES(0);
    if (!flag(l.complete) || (l.n && !l.items) || l.n > SIZE_MAX / sizeof(*l.items)) return FC_INVALID;
    for (size_t i = 0; i < l.n; ++i) {
        const FcStateTerm *t = &l.items[i];
        if (!valid_u(t->unit_bytes) || !valid_u(t->read_units) || !valid_u(t->write_units))
            return FC_INVALID;
        *rd = add(*rd, mul(t->unit_bytes, t->read_units, s), s);
        *wr = add(*wr, mul(t->unit_bytes, t->write_units, s), s);
    }
    if (!l.complete) *rd = *wr = missing();
    return FC_OK;
}
static void bound(const FcWorkload *p, FcBound *b, FcBytes other, FcStatus *s) {
    b->total = add(other, b->experts, s);
    b->local_s = seconds(as_real(b->total), p->local_bw, s);
    b->memory_passes_s = inverse(b->local_s, s);
    FcRate serial = b->local_s, overlap = b->local_s;
    b->pcie_s = b->pcie_bytes = b->storage_s = rate(0, FC_NOT_MODELED);
    if (p->include_pcie) {
        FcRate bytes = as_real(b->experts), frac = p->expert_miss_fraction;
        if (zero(b->experts) || (frac.why == FC_KNOWN && frac.value == 0)) b->pcie_bytes = rate(0, FC_KNOWN);
        else if (frac.why == FC_KNOWN && bytes.why == FC_KNOWN)
            b->pcie_bytes = arithmetic(bytes.value * frac.value, 1, s);
        else b->pcie_bytes = rate(0, FC_MISSING);
        b->pcie_s = seconds(b->pcie_bytes, p->pcie_bw, s);
        serial = combine(serial, b->pcie_s, 0, s);
        overlap = combine(overlap, b->pcie_s, 1, s);
    }
    if (p->include_storage) {
        b->storage_s = seconds(as_real(p->storage_bytes), p->storage_bw, s);
        serial = combine(serial, b->storage_s, 0, s);
        overlap = combine(overlap, b->storage_s, 1, s);
    }
    b->serialized_passes_s = inverse(serial, s);
    b->overlap_passes_s = inverse(overlap, s);
}

FcStatus fc_forecast(const FcWorkload *p, FcResult *out) {
    if (!out) return FC_INVALID;
    memset(out, 0, sizeof(*out));
    if (!p || !p->rows || p->scored_rows > p->rows ||
        !flag(p->include_storage) || !flag(p->include_pcie) ||
        !bandwidth(p->local_bw) || !bandwidth(p->pcie_bw) || !bandwidth(p->storage_bw) ||
        (p->expert_miss_fraction.why != FC_KNOWN && p->expert_miss_fraction.why != FC_MISSING) ||
        !isfinite(p->expert_miss_fraction.value) ||
        (p->expert_miss_fraction.why == FC_KNOWN &&
         (p->expert_miss_fraction.value < 0 || p->expert_miss_fraction.value > 1)))
        return FC_INVALID;
    const FcBytes inputs[] = {p->body, p->final_mix_norm, p->final_mix_down, p->final_mix_up,
        p->per_layer_embedding,p->engram,p->unresolved,p->embedding_row,p->head_row,
        p->routed_all,p->routed_actual,p->storage_bytes};
    for (size_t i = 0; i < sizeof(inputs)/sizeof(*inputs); ++i)
        if (!valid_u(inputs[i])) return FC_INVALID;
    FcStatus s = FC_OK;
    FcResult r = {0};
    if (weights(p, &r, &s) != FC_OK || experts(p, &r) != FC_OK || kv_state(p, &r, &s) != FC_OK ||
        terms(p->recurrent, &r.recurrent_read, &r.recurrent_write, &s) != FC_OK ||
        terms(p->index, &r.index_read, &r.index_write, &s) != FC_OK) return FC_INVALID;
    const FcBytes parts[] = {r.body,r.final_mixer,r.input_embedding,r.native_head,r.q2_screen,
        r.per_layer_embedding,r.engram,r.unresolved,r.kv_read,r.kv_write,
        r.recurrent_read,r.recurrent_write,r.index_read,r.index_write};
    /* Sum known components even when another component is missing, so an
       already overflowing known subtotal is not misreported as simply unknown. */
    FcBytes other = FC_BYTES(0);
    int complete = 1;
    for (size_t i = 0; i < sizeof(parts)/sizeof(*parts); ++i) {
        if (parts[i].why == FC_KNOWN) other = add(other, parts[i], &s);
        else complete = 0;
    }
    if (!complete) {
        (void)add(other, r.maximum_traffic.experts, &s);
        other = missing();
    }
    bound(p, &r.minimum_traffic, other, &s);
    bound(p, &r.maximum_traffic, other, &s);
    if (s != FC_OK) return s;
    r.committed_tokens_s = rate(0, FC_NEEDS_OBSERVATION);
    *out = r;
    return FC_OK;
}
