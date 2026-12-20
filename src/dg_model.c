/* Pinned DiffusionGemma text graph. The encoder owns committed KV. The
 * bidirectional decoder only reads that prefix and its current, private block. */
#include "dg_model.h"
#include "dg_math.h"
#include "diffusiongemma.h"
#include "operations/public/vector_math.h"
#include "platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    C = DG_CANVAS, H = 2816, M = 2112, F = 704, EXPERTS = 128, TOP = 8,
    LAYERS = 30, HEADS = 16, LOCAL_DIM = 256, GLOBAL_DIM = 512,
    LOCAL_KV = 8 * LOCAL_DIM, GLOBAL_KV = 2 * GLOBAL_DIM, HISTORY = 1023,
    GLOBAL_LAYERS = LAYERS / 6, LOCAL_LAYERS = LAYERS - GLOBAL_LAYERS,
    GLOBAL_PAIRS = 64, LOCAL_PAIRS = LOCAL_DIM / 2, SCORE_ROWS = 32
};

typedef struct { const uint16_t *gate, *up, *down; } MLP;
typedef struct {
    int dim, width, slots;
    uint16_t *cache; /* [slots, 2, width] in BF16, local layers are circular */
    const uint16_t *q, *k, *v, *o, *q_norm, *k_norm;
    const uint16_t *input, *post_attn, *pre_dense, *pre_expert;
    const uint16_t *post_dense, *post_expert, *post_ff;
    const uint16_t *router, *channel_scale, *expert_scale, *gate_up, *down;
    MLP dense;
    float scalar[2];
} Layer;

typedef struct { float cos, sin; } Rotation;
typedef struct { int index; float weight; } Assignment;
struct DGModel {
    int context, committed;
    int (*cancel)(void *);
    void *cancel_ctx;
    const uint16_t *table, *final_norm, *sc_norm;
    MLP conditioning;
    Layer layers[LAYERS];
    uint16_t *kv;
    float *score;

    /* All activation rows represent BF16 except explicit FP32 reductions.
     * Reuse the same projections and expert dispatch buffers for every layer. */
    float hidden[C * H], x[C * H], dense[C * H], routed[C * H];
    float gather[C * H], down[C * H], gate[C * M], up[C * M];
    float logits[C * EXPERTS];
    Assignment group[EXPERTS][C];
    int count[EXPERTS];
    float query[C * HEADS * GLOBAL_DIM], output[C * HEADS * GLOBAL_DIM];
    float key[C * LOCAL_KV], value[C * LOCAL_KV];
    Rotation local[C * LOCAL_PAIRS], global[C * GLOBAL_PAIRS];
};

static float expand(uint16_t x)
{
    uint32_t bits = (uint32_t)x << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t pack(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) return 0x7fc0u;
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static float bf(float x) { return expand(pack(x)); }

static int local_slots(int context)
{
    /* Reserve one additional canvas for atomic continuation. During initial
     * prompt encoding no prior committed prefix needs rollback protection. */
    return context < HISTORY + C ? context : HISTORY + C;
}

static uint64_t cache_elements(int context)
{
    return 2u * ((uint64_t)GLOBAL_LAYERS * GLOBAL_KV * (unsigned)context +
                 (uint64_t)LOCAL_LAYERS * LOCAL_KV * (unsigned)local_slots(context));
}

uint64_t dg_memory(int context)
{
    if (context < 1 || context > DG_CONTEXT) return 0;
    uint64_t bytes = sizeof(DGModel) + cache_elements(context) * sizeof(uint16_t)
                   + (uint64_t)SCORE_ROWS * (unsigned)context * sizeof(float);
    return bytes <= SIZE_MAX ? bytes : 0;
}

typedef struct { TextPack *p; char name[160]; } Bind;

static const uint16_t *tensor(Bind *b, const char *base, const char *leaf,
                              uint32_t a, uint32_t d, uint32_t e)
{
    int len = snprintf(b->name, sizeof(b->name), "%s%s", base, leaf);
    if (len < 0 || (size_t)len >= sizeof(b->name) || ctrlc_pressed()) return NULL;
    unsigned rank = e ? 3u : d ? 2u : 1u;
    const TextTensor *t = tp_take(b->p, b->name, TP_BF16, rank, a, d, e, 0);
    uint64_t elements = (uint64_t)a * (d ? d : 1u) * (e ? e : 1u);
    if (!t || !t->data || (uintptr_t)t->data % _Alignof(uint16_t) ||
        t->bytes != elements * sizeof(uint16_t)) return NULL;
    const uint16_t *data = (const uint16_t *)t->data;
    /* Check constants here. Large matrices are mapped and checked at use
     * through the finite-output contract of the projection kernels. */
    if (rank == 1)
        for (uint32_t i = 0; i < a; ++i)
            if (!isfinite(expand(data[i]))) return NULL;
    return data;
}

static int bind_mlp(Bind *b, const char *prefix, MLP *mlp)
{
    return (mlp->gate = tensor(b, prefix, "gate_proj.weight", M, H, 0)) &&
           (mlp->up = tensor(b, prefix, "up_proj.weight", M, H, 0)) &&
           (mlp->down = tensor(b, prefix, "down_proj.weight", H, M, 0));
}

static int bind_layer(Bind *b, int i, Layer *l)
{
    char prefix[80];
    snprintf(prefix, sizeof(prefix), "model.decoder.layers.%d.", i);
    uint32_t d = (uint32_t)l->dim, width = (uint32_t)l->width;
    /* All parameters except the two scalar buffers are shared across sides. */
#define CLAIM(field, name, a, bdim, cdim) \
    do { l->field = tensor(b, prefix, name, a, bdim, cdim); if (!l->field) return 0; } while (0)
    CLAIM(q, "self_attn.q_proj.weight", HEADS * d, H, 0);
    CLAIM(k, "self_attn.k_proj.weight", width, H, 0);
    if (d == LOCAL_DIM) CLAIM(v, "self_attn.v_proj.weight", width, H, 0);
    CLAIM(o, "self_attn.o_proj.weight", H, HEADS * d, 0);
    CLAIM(q_norm, "self_attn.q_norm.weight", d, 0, 0);
    CLAIM(k_norm, "self_attn.k_norm.weight", d, 0, 0);
    CLAIM(input, "input_layernorm.weight", H, 0, 0);
    CLAIM(post_attn, "post_attention_layernorm.weight", H, 0, 0);
    CLAIM(pre_dense, "pre_feedforward_layernorm.weight", H, 0, 0);
    CLAIM(pre_expert, "pre_feedforward_layernorm_2.weight", H, 0, 0);
    CLAIM(post_dense, "post_feedforward_layernorm_1.weight", H, 0, 0);
    CLAIM(post_expert, "post_feedforward_layernorm_2.weight", H, 0, 0);
    CLAIM(post_ff, "post_feedforward_layernorm.weight", H, 0, 0);
    CLAIM(router, "router.proj.weight", EXPERTS, H, 0);
    CLAIM(channel_scale, "router.scale", H, 0, 0);
    CLAIM(expert_scale, "router.per_expert_scale", EXPERTS, 0, 0);
    CLAIM(gate_up, "experts.gate_up_proj", EXPERTS, 2 * F, H);
    CLAIM(down, "experts.down_proj", EXPERTS, H, F);
#undef CLAIM
    const uint16_t *dec = tensor(b, prefix, "layer_scalar", 1, 0, 0);
    if (!dec) return 0;
    snprintf(prefix, sizeof(prefix), "model.encoder.language_model.layers.%d.", i);
    const uint16_t *enc = tensor(b, prefix, "layer_scalar", 1, 0, 0);
    if (!enc) return 0;
    l->scalar[0] = expand(*enc);
    l->scalar[1] = expand(*dec);
    snprintf(prefix, sizeof(prefix), "model.decoder.layers.%d.mlp.", i);
    return bind_mlp(b, prefix, &l->dense);
}

static int bind_model(Bind *b, DGModel *m)
{
    const char *sc = "model.decoder.self_conditioning.";
    if (!(m->table = tensor(b, "model.decoder.", "embed_tokens.weight", DG_VOCAB, H, 0)) ||
        !(m->final_norm = tensor(b, "model.decoder.", "norm.weight", H, 0, 0)) ||
        !(m->sc_norm = tensor(b, sc, "pre_norm.weight", H, 0, 0)) ||
        !bind_mlp(b, sc, &m->conditioning)) return 0;
    uint16_t *cache = m->kv;
    for (int i = 0; i < LAYERS; ++i) {
        Layer *l = &m->layers[i];
        int global = i % 6 == 5;
        l->dim = global ? GLOBAL_DIM : LOCAL_DIM;
        l->width = global ? GLOBAL_KV : LOCAL_KV;
        l->slots = global ? m->context : local_slots(m->context);
        l->cache = cache;
        cache += (size_t)l->slots * 2 * (size_t)l->width;
        if (!bind_layer(b, i, l)) return 0;
    }
    return tp_complete(b->p) && !ctrlc_pressed();
}

void dg_close(DGModel *m)
{
    if (!m) return;
    free(m->kv);
    free(m->score);
    free(m);
}

void dg_reset(DGModel *m)
{
    /* The next encoder block starts at zero. Later blocks can see only
       preceding positions written by that same request. */
    m->committed = 0;
}

void dg_set_cancel(DGModel *m, int (*cancel)(void *), void *ctx)
{
    m->cancel = cancel;
    m->cancel_ctx = ctx;
}

static int cancelled(const DGModel *m)
{
    return ctrlc_pressed() || (m->cancel && m->cancel(m->cancel_ctx));
}

DGModel *dg_open(TextPack *p, int context, char *err, size_t cap)
{
    if (!p || tp_family(p) != TP_DIFFUSION_GEMMA || !dg_memory(context)) {
        if (err && cap) snprintf(err, cap, "Invalid DiffusionGemma pack or context");
        return NULL;
    }
    DGModel *m = calloc(1, sizeof(*m));
    if (m) {
        m->context = context;
        m->kv = malloc((size_t)cache_elements(context) * sizeof(uint16_t));
        m->score = malloc((size_t)context * SCORE_ROWS * sizeof(float));
    }
    if (!m || !m->kv || !m->score) {
        if (err && cap) snprintf(err, cap, "Cannot allocate DiffusionGemma decoder state");
        dg_close(m);
        return NULL;
    }
    Bind b = {p, {0}};
    if (!bind_model(&b, m)) {
        if (err && cap) snprintf(err, cap, "%s near %s", ctrlc_pressed() ? "Cancelled" :
                                 "Invalid or incomplete DiffusionGemma pack", b.name);
        dg_close(m);
        return NULL;
    }
    return m;
}

static int normalize(float *out, const float *src, const uint16_t *gamma, int rows, int n)
{
    for (int r = 0; r < rows; ++r, out += n, src += n) {
        if (ctrlc_pressed()) return 0;
        float sum = sum_sq(src, n);
        if (!isfinite(sum)) return 0;
        /* The pinned RMS module explicitly uses pow(mean_square, -0.5). */
        float inv = powf(sum / (float)n + 1e-6f, -0.5f);
        for (int j = 0; j < n; ++j) {
            float x = src[j] * inv;
            if (gamma) x *= expand(gamma[j]);
            out[j] = bf(x);
            if (!isfinite(out[j])) return 0;
        }
    }
    return 1;
}

static int add(float *out, const float *in, int rows, float scalar)
{
    for (int i = 0; i < rows * H; ++i) {
        out[i] = bf(bf(out[i] + in[i]) * scalar);
        if (!isfinite(out[i])) return 0;
    }
    return !ctrlc_pressed();
}

/* tanh-approximate GELU. The activation and elementwise multiply each
 * produce a separate BF16 tensor in the reference. */
static int activate(float *out, const float *gate, const float *up, int n)
{
    for (int i = 0; i < n; ++i) {
        float x = gate[i];
        float t = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
        if (!isfinite(t)) return 0;
        float gelu = bf(0.5f * x * (1.0f + tanhf(t)));
        out[i] = bf(gelu * up[i]);
        if (!isfinite(out[i])) return 0;
    }
    return !ctrlc_pressed();
}

static int gated_mlp(DGModel *m, const MLP *mlp, int rows, const float *x, float *out)
{
    return !dg_linear(mlp->gate, x, m->gate, rows, M, H) &&
           !dg_linear(mlp->up, x, m->up, rows, M, H) &&
           activate(m->gate, m->gate, m->up, rows * M) &&
           !dg_linear(mlp->down, m->gate, out, rows, H, M);
}

static int dispatch(DGModel *m, const Layer *l, int rows)
{
    if (!normalize(m->x, m->hidden, NULL, rows, H)) return 0;
    float root = (float)(1.0 / sqrt((double)H));
    for (int i = 0; i < rows * H; ++i) {
        m->x[i] = bf(bf(m->x[i] * expand(l->channel_scale[i % H])) * root);
        if (!isfinite(m->x[i])) return 0;
    }
    if (dg_linear(l->router, m->x, m->logits, rows, EXPERTS, H)) return 0;
    memset(m->count, 0, sizeof(m->count));
    for (int r = 0; r < rows; ++r) {
        float *p = m->logits + r * EXPERTS, peak = p[0], mass = 0;
        for (int i = 1; i < EXPERTS; ++i)
            if (p[i] > peak) peak = p[i];
        for (int i = 0; i < EXPERTS; ++i) {
            p[i] = expf(p[i] - peak);
            mass += p[i];
        }
        for (int i = 0; i < EXPERTS; ++i) p[i] /= mass;
        /* Local tie rule: prefer the lower ID. Never select one expert
         * twice, even if non-maximum probabilities underflow to zero. */
        int ids[TOP];
        float selected[TOP], sum = 0;
        for (int k = 0; k < TOP; ++k) {
            int id = 0;
            for (int i = 1; i < EXPERTS; ++i)
                if (p[i] > p[id]) id = i;
            ids[k] = id;
            selected[k] = p[id];
            sum += p[id];
            p[id] = -1;
        }
        for (int k = 0; k < TOP; ++k) {
            int e = ids[k];
            float w = (selected[k] / sum) * expand(l->expert_scale[e]);
            if (!isfinite(w)) return 0;
            m->group[e][m->count[e]++] = (Assignment){r, w};
        }
    }
    return !ctrlc_pressed();
}

static int feedforward(DGModel *m, const Layer *l, int rows, int decoder)
{
    if (!normalize(m->x, m->hidden, l->pre_dense, rows, H) ||
        !gated_mlp(m, &l->dense, rows, m->x, m->dense) ||
        !normalize(m->dense, m->dense, l->post_dense, rows, H) ||
        !dispatch(m, l, rows) ||
        !normalize(m->x, m->hidden, l->pre_expert, rows, H)) return 0;

    /* Gather at most one row per token for each expert, then scatter in
     * ascending expert order, matching the eager index_add_ loop. */
    memset(m->routed, 0, (size_t)rows * H * sizeof(float));
    for (int e = 0; e < EXPERTS; ++e) {
        int n = m->count[e];
        if (!n) continue;
        const Assignment *batch = m->group[e];
        for (int i = 0; i < n; ++i)
            memcpy(m->gather + i * H, m->x + batch[i].index * H, H * sizeof(float));
        const uint16_t *gu = l->gate_up + e * 2 * F * H;
        const uint16_t *down = l->down + e * H * F;
        if (dg_linear(gu, m->gather, m->gate, n, 2 * F, H)) return 0;
        for (int i = 0; i < n; ++i) {
            const float *gate = m->gate + i * 2 * F;
            if (!activate(m->up + i * F, gate, gate + F, F)) return 0;
        }
        if (dg_linear(down, m->up, m->down, n, H, F)) return 0;
        for (int i = 0; i < n; ++i) {
            float *out = m->routed + batch[i].index * H;
            for (int j = 0; j < H; ++j) {
                float value = bf(m->down[i * H + j] * batch[i].weight);
                out[j] = bf(out[j] + value);
                if (!isfinite(out[j])) return 0;
            }
        }
    }
    return normalize(m->routed, m->routed, l->post_expert, rows, H) &&
           add(m->dense, m->routed, rows, 1.0f) &&
           normalize(m->x, m->dense, l->post_ff, rows, H) &&
           add(m->hidden, m->x, rows, l->scalar[decoder]);
}

static void rotations(Rotation *dest, int start, int rows, int global)
{
    int pairs = global ? GLOBAL_PAIRS : LOCAL_PAIRS;
    int dim = global ? GLOBAL_DIM : LOCAL_DIM;
    float theta = global ? 1000000.0f : 10000.0f;
    for (int i = 0; i < pairs; ++i) {
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)dim);
        for (int r = 0; r < rows; ++r) {
            float angle = (float)(start + r) * inv;
            dest[r * pairs + i] = (Rotation){bf(cosf(angle)), bf(sinf(angle))};
        }
    }
}

static int rotate(float *data, const Rotation *table, int dim, int heads, int rows)
{
    /* Global proportional RoPE leaves the remaining 192 pairs untouched. */
    int pairs = dim == GLOBAL_DIM ? GLOBAL_PAIRS : LOCAL_PAIRS;
    for (int r = 0; r < rows; ++r, table += pairs) {
        for (int h = 0; h < heads; ++h, data += dim) {
            for (int i = 0; i < pairs; ++i) {
                int j = i + dim / 2;
                float a = data[i], b = data[j];
                data[i] = bf(bf(a * table[i].cos) - bf(b * table[i].sin));
                data[j] = bf(bf(b * table[i].cos) + bf(a * table[i].sin));
                if (!isfinite(data[i]) || !isfinite(data[j])) return 0;
            }
        }
    }
    return !ctrlc_pressed();
}

typedef struct {
    DGModel *m;
    const Layer *l;
    int pos, rows, decoder, done[SCORE_ROWS];
} Attention;

/* The block is still private. Older positions are read from the layer's
 * BF16 cache. Never consult unused slots or previous decoder scratch. */
static const float *kv_head(const Attention *a, int t, int offset, int value, float *tmp)
{
    const Layer *l = a->l;
    if (t >= a->pos)
        return (value ? a->m->value : a->m->key) + (t - a->pos) * l->width + offset;
    const uint16_t *src = l->cache + ((t % l->slots) * 2 + value) * l->width + offset;
    for (int j = 0; j < l->dim; ++j) tmp[j] = expand(src[j]);
    return tmp;
}

static void attend(void *ctx, int task, int thread)
{
    Attention *a = ctx;
    DGModel *m = a->m;
    int d = a->l->dim, heads = a->l->width / d;
    float *score = m->score + task * m->context;
    float tmp[GLOBAL_DIM];
    (void)thread;
    for (int i = task; i < a->rows * HEADS; i += SCORE_ROWS) {
        int r = i / HEADS, offset = (i % HEADS) / (HEADS / heads) * d;
        int end = a->pos + (a->decoder ? a->rows : r + 1);
        int begin = 0;
        if (d == LOCAL_DIM) {
            begin = a->pos + (a->decoder ? 0 : r) - HISTORY;
            if (begin < 0) begin = 0;
        }
        if (ctrlc_pressed()) return;
        const float *q = m->query + i * d;
        float peak = -INFINITY;
        for (int t = begin; t < end; ++t) {
            if (!(t & 1023) && ctrlc_pressed()) return;
            const float *key = kv_head(a, t, offset, 0, tmp);
            float s = bf(dot_f32(q, key, d)); /* unit score scale */
            if (!isfinite(s)) return;
            score[t] = s;
            if (s > peak) peak = s;
        }
        /* FP32 softmax, then BF16 probabilities, as in eager attention.
         * Partial sums reduce the error on long global prefixes. */
        float mass[8] = {0};
        for (int t = begin; t < end; ++t) {
            score[t] = expf(score[t] - peak);
            mass[t & 7] += score[t];
        }
        float total = 0;
        for (int k = 0; k < 8; ++k) total += mass[k];
        float *out = m->output + i * d;
        memset(out, 0, (size_t)d * sizeof(float));
        for (int t = begin; t < end; ++t) {
            if (!(t & 1023) && ctrlc_pressed()) return;
            const float *v = kv_head(a, t, offset, 1, tmp);
            axpy_f32(out, bf(score[t] / total), v, d);
        }
        for (int j = 0; j < d; ++j) {
            out[j] = bf(out[j]);
            if (!isfinite(out[j])) return;
        }
    }
    a->done[task] = 1;
}

static int attention(DGModel *m, const Layer *l, int pos, int rows, int decoder)
{
    int d = l->dim, width = l->width, heads = width / d;
    const Rotation *table = d == GLOBAL_DIM ? m->global : m->local;
    if (!normalize(m->x, m->hidden, l->input, rows, H) ||
        dg_linear(l->q, m->x, m->query, rows, HEADS * d, H) ||
        dg_linear(l->k, m->x, m->key, rows, width, H)) return 0;
    if (l->v) {
        if (dg_linear(l->v, m->x, m->value, rows, width, H)) return 0;
    } else {
        /* Global values are normalized from raw projected keys, before K norm or RoPE. */
        memcpy(m->value, m->key, (size_t)rows * (size_t)width * sizeof(float));
    }
    if (!normalize(m->query, m->query, l->q_norm, rows * HEADS, d) ||
        !normalize(m->key, m->key, l->k_norm, rows * heads, d) ||
        !normalize(m->value, m->value, NULL, rows * heads, d) ||
        !rotate(m->query, table, d, HEADS, rows) ||
        !rotate(m->key, table, d, heads, rows)) return 0;

    Attention a = {m, l, pos, rows, decoder, {0}};
    int tasks = rows * HEADS < SCORE_ROWS ? rows * HEADS : SCORE_ROWS;
    pool_run(attend, &a, tasks);
    for (int i = 0; i < tasks; ++i)
        if (!a.done[i]) return 0;
    if (!decoder) {
        for (int r = 0; r < rows; ++r) {
            uint16_t *dst = l->cache + ((pos + r) % l->slots) * 2 * width;
            for (int j = 0; j < width; ++j) {
                dst[j] = pack(m->key[r * width + j]);
                dst[width + j] = pack(m->value[r * width + j]);
            }
        }
    }
    return !dg_linear(l->o, m->output, m->x, rows, H, HEADS * d) &&
           normalize(m->x, m->x, l->post_attn, rows, H) &&
           add(m->hidden, m->x, rows, 1.0f);
}

static int forward(DGModel *m, const uint32_t *ids, int pos, int rows,
                   int decoder, const uint16_t *previous)
{
    if (cancelled(m)) return 0;
    float scale = bf(sqrtf((float)H));
    for (int r = 0; r < rows; ++r) {
        if (ctrlc_pressed() || ids[r] >= DG_VOCAB) return 0;
        const uint16_t *row = m->table + (size_t)ids[r] * H;
        for (int j = 0; j < H; ++j) {
            float v = bf(expand(row[j]) * scale);
            if (!isfinite(v)) return 0;
            m->hidden[r * H + j] = v;
        }
    }
    if (decoder) {
        if (dg_soft_embed(m->table, previous, m->x) ||
            !normalize(m->x, m->x, m->sc_norm, rows, H) ||
            !gated_mlp(m, &m->conditioning, rows, m->x, m->dense) ||
            !add(m->hidden, m->dense, rows, 1.0f) ||
            !normalize(m->hidden, m->hidden, NULL, rows, H)) return 0;
    }
    rotations(m->local, pos, rows, 0);
    rotations(m->global, pos, rows, 1);
    for (int i = 0; i < LAYERS; ++i) {
        const Layer *l = &m->layers[i];
        if (cancelled(m) || !attention(m, l, pos, rows, decoder) ||
            !feedforward(m, l, rows, decoder)) return 0;
    }
    return normalize(m->x, m->hidden, m->final_norm, rows, H);
}

int dg_append(DGModel *m, const uint32_t *ids, size_t count)
{
    if (!m || !ids || !count || count > (size_t)(m->context - m->committed) ||
        (m->committed && count != C)) return -1;
    int pos = m->committed;
    while (count) {
        int rows = count > C ? C : (int)count;
        if (!forward(m, ids, pos, rows, 0, NULL)) return cancelled(m) ? 1 : -1;
        pos += rows;
        ids += rows;
        count -= (size_t)rows;
    }
    if (cancelled(m)) return 1;
    m->committed = pos;
    return 0;
}

static void softcap(void *ctx, int task, int thread)
{
    (void)thread;
    float *row = (float *)ctx + task * DG_VOCAB;
    if (ctrlc_pressed()) return;
    for (int i = 0; i < DG_VOCAB; ++i) row[i] = 30.0f * tanhf(row[i] / 30.0f);
}

int dg_decode(DGModel *m, uint32_t prefix_length, unsigned remaining,
              const uint32_t *draft, const uint16_t *previous, float *scores)
{
    if (!m || !draft || !scores || !prefix_length || prefix_length != (uint32_t)m->committed ||
        m->committed > m->context - C || !remaining || remaining > DG_MAX_STEPS ||
        (previous == NULL) != (remaining == DG_MAX_STEPS)) return -1;
    if (!forward(m, draft, m->committed, C, 1, previous) ||
        dg_linear(m->table, m->x, scores, C, DG_VOCAB, H)) return cancelled(m) ? 1 : -1;
    pool_run(softcap, scores, C);
    return cancelled(m) ? 1 : 0;
}
