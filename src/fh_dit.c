#include "flashhead.h"
#include "operations/public/vector_math.h"
#include "platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    DIT_LAYERS = 30,
    DIT_MAX_FRAMES = 9,
    DIT_MAX_SIDE = 32,
    DIT_MAX_TOKENS = DIT_MAX_FRAMES * DIT_MAX_SIDE * DIT_MAX_SIDE,
    DIT_HEADS = 12,
    DIT_HEAD_DIM = 128,
    DIT_DIM = DIT_HEADS * DIT_HEAD_DIM,
    DIT_FF = 8960,
    DIT_FREQ = 256,
    DIT_CONTEXT = 32,
    DIT_AUDIO_HIDDEN = 512,
    DIT_WINDOW = 5,
    DIT_CACHE_FRAMES = FH_AUDIO_SAMPLES * FH_FPS / FH_RATE,
    DIT_TASK_ROWS = 16
};

typedef struct {
    double cosine[DIT_MAX_SIDE][DIT_HEAD_DIM / 2];
    double sine[DIT_MAX_SIDE][DIT_HEAD_DIM / 2];
    int side;
} DitRope;

typedef struct {
    float *x, *norm, *q, *k, *v, *scratch, *context, *flow;
    DitRope rope;
    int tokens, pixels, frames;
} DitWorkspace;

static int dit_linear(FH *f, float *y, const float *x, const char *prefix,
                      const char *layer, int rows, int in, int out) {
    char weight[96], bias[96];
    snprintf(weight, sizeof weight, "%s%s.weight", prefix, layer);
    snprintf(bias, sizeof bias, "%s%s.bias", prefix, layer);
    return fh_linear(f, y, x, weight, bias, rows, in, out);
}

static int dit_read_vector(FH *f, const char *prefix, const char *key, float *out, size_t n) {
    char name[96];
    snprintf(name, sizeof name, "%s%s", prefix, key);
    return fh_read(f, name, out, n);
}

typedef struct {
    float *out;
    const float *in, *weight, *bias, *scale, *shift;
    int rows;
    float eps;
} DitNorm;

static void dit_norm_rows(void *arg, int task, int thread) {
    const DitNorm *norm = arg;
    (void)thread;
    for (int row = task * DIT_TASK_ROWS; row < norm->rows && row < (task + 1) * DIT_TASK_ROWS; ++row) {
        const float *x = norm->in + (size_t)row * DIT_DIM;
        float *y = norm->out + (size_t)row * DIT_DIM;
        double mean = 0.0, sq = 0.0;
        for (int j = 0; j < DIT_DIM; ++j) mean += x[j];
        mean /= DIT_DIM;
        for (int j = 0; j < DIT_DIM; ++j) {
            double delta = x[j] - mean;
            sq += delta * delta;
        }
        float center = (float)mean;
        float inv = (float)(1.0 / sqrt(sq / DIT_DIM + norm->eps));
        if (norm->weight) {
            for (int j = 0; j < DIT_DIM; ++j)
                y[j] = ((x[j] - center) * inv) * norm->weight[j] + norm->bias[j];
        } else {
            for (int j = 0; j < DIT_DIM; ++j)
                y[j] = ((x[j] - center) * inv) * (1.0f + norm->scale[j]) + norm->shift[j];
        }
    }
}

static int dit_affine_norm(FH *f, float *out, const float *in, const char *prefix,
                           const char *weight_name, const char *bias_name, int rows, float eps) {
    float weight[DIT_DIM], bias[DIT_DIM];
    if (dit_read_vector(f, prefix, weight_name, weight, DIT_DIM) ||
        dit_read_vector(f, prefix, bias_name, bias, DIT_DIM))
        return -1;
    DitNorm norm = {out, in, weight, bias, NULL, NULL, rows, eps};
    pool_run(dit_norm_rows, &norm, (rows + DIT_TASK_ROWS - 1) / DIT_TASK_ROWS);
    return 0;
}

static void dit_modulated_norm(float *out, const float *in, const float *shift, const float *scale, int tokens) {
    DitNorm norm = {out, in, NULL, NULL, scale, shift, tokens, 1e-6f};
    pool_run(dit_norm_rows, &norm, tokens / DIT_TASK_ROWS);
}

static void dit_audio_feature(float *out, const float *features, int index) {
    if (index < 0) index = 0;
    if (index >= DIT_CACHE_FRAMES) index = DIT_CACHE_FRAMES - 1;
    memcpy(out, features + (size_t)index * FH_EMBED, (size_t)FH_EMBED * sizeof(float));
}

static int dit_project_audio(FH *f, DitWorkspace *ws, const float *features) {
    const int stride = fh_graph(f)->stride, group = DIT_WINDOW + stride - 1;
    const int first = DIT_CACHE_FRAMES - FH_FRAMES;
    float *windows = ws->scratch;
    float projected[DIT_MAX_FRAMES * DIT_AUDIO_HIDDEN], hidden[DIT_MAX_FRAMES * DIT_AUDIO_HIDDEN];

    for (int j = 0; j < DIT_WINDOW; ++j)
        dit_audio_feature(windows + (size_t)j * FH_EMBED, features, first + j - DIT_WINDOW / 2);

    /* Each subsequent latent uses one temporal stride and the two neighboring frames
       at each end, in the same order as the first/middle/last window slices. */
    float *groups = windows + DIT_WINDOW * FH_EMBED;
    for (int frame = 1; frame < ws->frames; ++frame) {
        int center = first + 1 + (frame - 1) * stride;
        for (int j = 0; j < group; ++j) {
            size_t position = (size_t)(frame - 1) * group + j;
            dit_audio_feature(groups + position * FH_EMBED, features, center + j - DIT_WINDOW / 2);
        }
    }

    if (dit_linear(f, projected, windows, "dit.audio_proj.", "proj1",
                   1, DIT_WINDOW * FH_EMBED, DIT_AUDIO_HIDDEN) ||
        dit_linear(f, projected + DIT_AUDIO_HIDDEN, groups, "dit.audio_proj.", "proj1_vf",
                   ws->frames - 1, group * FH_EMBED, DIT_AUDIO_HIDDEN))
        return -1;
    for (int i = 0; i < ws->frames * DIT_AUDIO_HIDDEN; ++i)
        projected[i] = projected[i] > 0.0f ? projected[i] : 0.0f;
    if (dit_linear(f, hidden, projected, "dit.audio_proj.", "proj2",
                   ws->frames, DIT_AUDIO_HIDDEN, DIT_AUDIO_HIDDEN))
        return -1;
    for (int i = 0; i < ws->frames * DIT_AUDIO_HIDDEN; ++i)
        hidden[i] = hidden[i] > 0.0f ? hidden[i] : 0.0f;
    if (dit_linear(f, ws->context, hidden, "dit.audio_proj.", "proj3",
                   ws->frames, DIT_AUDIO_HIDDEN, DIT_CONTEXT * DIT_DIM))
        return -1;
    return dit_affine_norm(f, ws->context, ws->context, "dit.audio_proj.", "norm.weight",
                           "norm.bias", ws->frames * DIT_CONTEXT, 1e-5f);
}

static int dit_time_embedding(FH *f, float *t, float *mod, float step) {
    float wave[DIT_FREQ], hidden[DIT_DIM];
    for (int j = 0; j < DIT_FREQ / 2; ++j) {
        double angle = step * pow(10000.0, -(double)j / (DIT_FREQ / 2));
        wave[j] = (float)cos(angle);
        wave[j + DIT_FREQ / 2] = (float)sin(angle);
    }
    if (dit_linear(f, hidden, wave, "dit.", "time_embedding.0", 1, DIT_FREQ, DIT_DIM))
        return -1;
    for (int j = 0; j < DIT_DIM; ++j)
        hidden[j] = hidden[j] / (1.0f + expf(-hidden[j]));
    if (dit_linear(f, t, hidden, "dit.", "time_embedding.2", 1, DIT_DIM, DIT_DIM))
        return -1;
    for (int j = 0; j < DIT_DIM; ++j)
        hidden[j] = t[j] / (1.0f + expf(-t[j]));
    return dit_linear(f, mod, hidden, "dit.", "time_projection.1", 1, DIT_DIM, 6 * DIT_DIM);
}

static void dit_rope_prepare(DitRope *rope) {
    /* The complex coordinate groups have 22 time, 21 height, and 21 width pairs. */
    const int count[3] = {22, 21, 21};
    int first = 0;
    for (int axis = 0; axis < 3; ++axis) {
        for (int j = 0; j < count[axis]; ++j) {
            double rate = pow(10000.0, -(double)j / count[axis]);
            for (int pos = 0; pos < rope->side; ++pos) {
                rope->cosine[pos][first + j] = cos(pos * rate);
                rope->sine[pos][first + j] = sin(pos * rate);
            }
        }
        first += count[axis];
    }
}

static void dit_rope_apply(const DitRope *rope, float *row, int token) {
    const int position[3] = {token / (rope->side * rope->side), token / rope->side % rope->side, token % rope->side};
    const int end[3] = {22, 43, 64};
    for (int head = 0; head < DIT_HEADS; ++head) {
        float *x = row + head * DIT_HEAD_DIM;
        int j = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const double *c = rope->cosine[position[axis]];
            const double *s = rope->sine[position[axis]];
            for (; j < end[axis]; ++j) {
                double a = x[2 * j], b = x[2 * j + 1];
                x[2 * j] = (float)(a * c[j] - b * s[j]);
                x[2 * j + 1] = (float)(a * s[j] + b * c[j]);
            }
        }
    }
}

typedef struct {
    float *data;
    const float *weight;
    const DitRope *rope;
    int rows;
} DitRms;

static void dit_rms_rows(void *arg, int task, int thread) {
    const DitRms *norm = arg;
    (void)thread;
    for (int row = task * DIT_TASK_ROWS; row < norm->rows && row < (task + 1) * DIT_TASK_ROWS; ++row) {
        float *x = norm->data + (size_t)row * DIT_DIM;
        rmsnorm(x, x, norm->weight, DIT_DIM, 1e-6f, 0);
        if (norm->rope) dit_rope_apply(norm->rope, x, row);
    }
}

typedef struct {
    const DitWorkspace *ws;
    float *keys, *values;
    int rows, per_frame;
} DitAttention;

static void dit_pack_heads(void *arg, int head, int thread) {
    const DitAttention *a = arg;
    const size_t head_stride = (size_t)a->rows * DIT_HEAD_DIM;
    float *keys = a->keys + head * head_stride;
    float *values = a->values + head * head_stride;
    (void)thread;
    for (int row = 0; row < a->rows; ++row) {
        size_t src = (size_t)row * DIT_DIM + head * DIT_HEAD_DIM;
        size_t dst = (size_t)row * DIT_HEAD_DIM;
        memcpy(keys + dst, a->ws->k + src, DIT_HEAD_DIM * sizeof(float));
        memcpy(values + dst, a->ws->v + src, DIT_HEAD_DIM * sizeof(float));
    }
}

static void dit_attention_rows(void *arg, int task, int thread) {
    const DitAttention *a = arg;
    const int tasks_per_head = a->ws->tokens / DIT_TASK_ROWS;
    const int head = task / tasks_per_head;
    const int start = task % tasks_per_head * DIT_TASK_ROWS;
    const int keys_per_query = a->per_frame ? DIT_CONTEXT : a->ws->tokens;
    const float scale = 1.0f / sqrtf((float)DIT_HEAD_DIM);
    float scores[DIT_MAX_TOKENS];
    (void)thread;

    for (int row = start; row < start + DIT_TASK_ROWS; ++row) {
        const int key_offset = a->per_frame ? (row / a->ws->pixels) * DIT_CONTEXT : 0;
        size_t key_position = ((size_t)head * a->rows + key_offset) * DIT_HEAD_DIM;
        size_t query_position = (size_t)row * DIT_DIM + head * DIT_HEAD_DIM;
        const float *q = a->ws->q + query_position;
        const float *k = a->keys + key_position;
        const float *v = a->values + key_position;
        float *out = a->ws->norm + query_position;

        for (int j = 0; j < keys_per_query; j += 4)
            dot4_f32(k + (size_t)j * DIT_HEAD_DIM, DIT_HEAD_DIM, q, DIT_HEAD_DIM, scores + j);
        float max_score = -INFINITY;
        for (int j = 0; j < keys_per_query; ++j) {
            scores[j] *= scale;
            if (scores[j] > max_score) max_score = scores[j];
        }
        float total = 0.0f;
        for (int j = 0; j < keys_per_query; ++j) {
            scores[j] = expf(scores[j] - max_score);
            total += scores[j];
        }
        float inv = 1.0f / total;
        memset(out, 0, DIT_HEAD_DIM * sizeof(float));
        for (int j = 0; j < keys_per_query; ++j)
            axpy_f32(out, scores[j] * inv, v + (size_t)j * DIT_HEAD_DIM, DIT_HEAD_DIM);
    }
}

static int dit_attend(FH *f, DitWorkspace *ws, const char *prefix, int per_frame) {
    const int rows = per_frame ? ws->frames * DIT_CONTEXT : ws->tokens;
    const float *context = per_frame ? ws->context : ws->norm;
    const DitRope *rope = per_frame ? NULL : &ws->rope;
    float qweight[DIT_DIM], kweight[DIT_DIM];
    if (dit_linear(f, ws->q, ws->norm, prefix, "q", ws->tokens, DIT_DIM, DIT_DIM) ||
        dit_linear(f, ws->k, context, prefix, "k", rows, DIT_DIM, DIT_DIM) ||
        dit_linear(f, ws->v, context, prefix, "v", rows, DIT_DIM, DIT_DIM) ||
        dit_read_vector(f, prefix, "norm_q.weight", qweight, DIT_DIM) ||
        dit_read_vector(f, prefix, "norm_k.weight", kweight, DIT_DIM))
        return -1;
    DitRms qnorm = {ws->q, qweight, rope, ws->tokens};
    DitRms knorm = {ws->k, kweight, rope, rows};
    pool_run(dit_rms_rows, &qnorm, ws->tokens / DIT_TASK_ROWS);
    pool_run(dit_rms_rows, &knorm, (rows + DIT_TASK_ROWS - 1) / DIT_TASK_ROWS);

    char weight[96], bias[96];
    snprintf(weight, sizeof weight, "%so.weight", prefix);
    snprintf(bias, sizeof bias, "%so.bias", prefix);
    int projected = fh_attention_project(f, ws->q, ws->q, ws->k, ws->v,
                                         per_frame ? ws->frames : 1,
                                         per_frame ? ws->pixels : ws->tokens,
                                         per_frame ? DIT_CONTEXT : ws->tokens,
                                         DIT_HEADS, DIT_HEAD_DIM, weight, bias);
    if (projected <= 0) return projected;

    DitAttention attention = {ws, ws->scratch, ws->scratch + (size_t)rows * DIT_DIM, rows, per_frame};
    pool_run(dit_pack_heads, &attention, DIT_HEADS);
    pool_run(dit_attention_rows, &attention, DIT_HEADS * (ws->tokens / DIT_TASK_ROWS));
    return dit_linear(f, ws->q, ws->norm, prefix, "o", ws->tokens, DIT_DIM, DIT_DIM);
}

typedef struct {
    float *dst;
    const float *add, *gate;
} DitResidual;

static void dit_residual_rows(void *arg, int task, int thread) {
    const DitResidual *res = arg;
    (void)thread;
    for (int row = task * DIT_TASK_ROWS; row < (task + 1) * DIT_TASK_ROWS; ++row) {
        float *dst = res->dst + (size_t)row * DIT_DIM;
        const float *add = res->add + (size_t)row * DIT_DIM;
        if (res->gate) {
            for (int j = 0; j < DIT_DIM; ++j) dst[j] += add[j] * res->gate[j];
        } else {
            for (int j = 0; j < DIT_DIM; ++j) dst[j] += add[j];
        }
    }
}

static void dit_residual(float *dst, const float *add, const float *gate, int tokens) {
    DitResidual res = {dst, add, gate};
    pool_run(dit_residual_rows, &res, tokens / DIT_TASK_ROWS);
}

static void dit_gelu_rows(void *arg, int task, int thread) {
    float *data = (float *)arg + (size_t)task * DIT_TASK_ROWS * DIT_FF;
    (void)thread;
    for (int j = 0; j < DIT_TASK_ROWS * DIT_FF; ++j) {
        float x = data[j];
        data[j] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}

static int dit_block(FH *f, DitWorkspace *ws, const float *time_mod, int layer) {
    float e[6 * DIT_DIM];
    char block[32], self[48], cross[48];
    snprintf(block, sizeof block, "dit.blocks.%d.", layer);
    snprintf(self, sizeof self, "%sself_attn.", block);
    snprintf(cross, sizeof cross, "%scross_attn.", block);
    if (dit_read_vector(f, block, "modulation", e, 6 * DIT_DIM)) return -1;
    for (int j = 0; j < 6 * DIT_DIM; ++j) e[j] += time_mod[j];

    dit_modulated_norm(ws->norm, ws->x, e, e + DIT_DIM, ws->tokens);
    if (dit_attend(f, ws, self, 0)) return -1;
    dit_residual(ws->x, ws->q, e + 2 * DIT_DIM, ws->tokens);

    if (dit_affine_norm(f, ws->norm, ws->x, block, "norm3.weight", "norm3.bias", ws->tokens, 1e-6f) ||
        dit_attend(f, ws, cross, 1))
        return -1;
    dit_residual(ws->x, ws->q, NULL, ws->tokens);

    dit_modulated_norm(ws->norm, ws->x, e + 3 * DIT_DIM, e + 4 * DIT_DIM, ws->tokens);
    char up[96], ub[96], down[96], db[96];
    snprintf(up,sizeof up,"%sffn.0.weight",block);
    snprintf(ub,sizeof ub,"%sffn.0.bias",block);
    snprintf(down,sizeof down,"%sffn.2.weight",block);
    snprintf(db,sizeof db,"%sffn.2.bias",block);
    int fused=fh_gelu_ffn(f,ws->q,ws->norm,ws->tokens,DIT_DIM,DIT_FF,up,ub,down,db);
    if (fused<0) return -1;
    if (fused>0) {
        if (dit_linear(f, ws->scratch, ws->norm, block, "ffn.0", ws->tokens, DIT_DIM, DIT_FF))
            return -1;
        pool_run(dit_gelu_rows, ws->scratch, ws->tokens / DIT_TASK_ROWS);
        if (dit_linear(f, ws->q, ws->scratch, block, "ffn.2", ws->tokens, DIT_FF, DIT_DIM))
            return -1;
    }
    dit_residual(ws->x, ws->q, e + 5 * DIT_DIM, ws->tokens);
    return 0;
}

static int dit_forward(FH *f, DitWorkspace *ws, const float *noise, const float *reference,
                       float timestep, int step) {
    float t[DIT_DIM], time_mod[6 * DIT_DIM], head_mod[2 * DIT_DIM];
    const FHGraph *g = fh_graph(f);
    const int patch = g->patch, width = g->channels * patch * patch;
    /* Conv3d flattens [input-channel,dy,dx]. The linear head emits
       [dy,dx,channel] instead. Both use the same patch grid. */
    for (int row = 0; row < ws->tokens; ++row) {
        int y = row / ws->rope.side, x = row % ws->rope.side;
        float *out = ws->norm + (size_t)row * 2 * width;
        if (patch == 1) {
            size_t i = (size_t)row * width;
            memcpy(out, noise + i, width * sizeof(float));
            memcpy(out + width, reference + i, width * sizeof(float));
            continue;
        }
        for (int dy=0; dy<patch; ++dy) for (int dx=0; dx<patch; ++dx) {
            int i = ((y*patch+dy)*g->side + x*patch+dx)*g->channels;
            for (int c=0; c<g->channels; ++c) {
                int j = (c*patch+dy)*patch+dx;
                out[j] = noise[i+c];
                out[j+width] = reference[i+c];
            }
        }
    }
    if (dit_linear(f, ws->x, ws->norm, "dit.", "patch_embedding",
                   ws->tokens, 2 * width, DIT_DIM) ||
        dit_time_embedding(f, t, time_mod, timestep))
        return -1;
    for (int layer = 0; layer < DIT_LAYERS; ++layer) {
        if (fh_cancelled(f)) return fh_fail(f, "FlashHead DiT cancelled");
        if (dit_block(f, ws, time_mod, layer)) return -1;
        fh_progress(f, "Denoising", step * DIT_LAYERS + layer + 1, 4 * DIT_LAYERS);
    }

    if (dit_read_vector(f, "dit.head.", "modulation", head_mod, 2 * DIT_DIM)) return -1;
    for (int j = 0; j < DIT_DIM; ++j) {
        head_mod[j] += t[j];
        head_mod[DIT_DIM + j] += t[j];
    }
    dit_modulated_norm(ws->norm, ws->x, head_mod, head_mod + DIT_DIM, ws->tokens);
    if (dit_linear(f, patch == 1 ? ws->flow : ws->scratch, ws->norm,
                   "dit.head.", "head", ws->tokens, DIT_DIM, width)) return -1;
    if (patch > 1) {
        const float *src = ws->scratch;
        for (int row=0; row<ws->tokens; ++row) {
            int y = row / ws->rope.side, x = row % ws->rope.side;
            for (int dy=0; dy<patch; ++dy) {
                float *dst = ws->flow + ((y*patch+dy)*g->side+x*patch)*g->channels;
                memcpy(dst, src, patch*g->channels*sizeof(float));
                src += patch*g->channels;
            }
        }
    }
    return 0;
}

static int dit_sample(FH *f, DitWorkspace *ws, const float *reference, const float *motion,
                      int motion_count, float *latent) {
    const float raw_steps[] = {1.0f, 0.75f, 0.5f, 0.25f, 0.0f};
    float schedule[5];
    for (int i = 0; i < 5; ++i)
        schedule[i] = 5.0f * raw_steps[i] / (1.0f + 4.0f * raw_steps[i]);

    const FHGraph *g = fh_graph(f);
    const int rows = ws->frames * g->side * g->side;
    /* Traverse the upstream [C,T,H,W] random tensor into channels-last rows. */
    for (int channel = 0; channel < g->channels; ++channel)
        for (int row = 0; row < rows; ++row)
            latent[(size_t)row * g->channels + channel] = fh_randn(f);

    size_t motion_bytes = (size_t)motion_count * fh_latent_size(g) * sizeof(float);
    for (int step = 0; step < 4; ++step) {
        if (fh_cancelled(f)) return fh_fail(f, "FlashHead DiT cancelled");
        memcpy(latent, motion, motion_bytes);
        if (dit_forward(f, ws, latent, reference, 1000.0f * schedule[step], step)) return -1;
        for (int channel = 0; channel < g->channels; ++channel) {
            for (int row = 0; row < rows; ++row) {
                size_t i = (size_t)row * g->channels + channel;
                float clean = latent[i] - ws->flow[i] * schedule[step];
                latent[i] = (1.0f - schedule[step + 1]) * clean + schedule[step + 1] * fh_randn(f);
            }
        }
    }
    memcpy(latent, motion, motion_bytes);
    return 0;
}

FHDiTCost fh_dit_cost(const FHGraph *g) {
    uint64_t frames = fh_latent_frames(g), side = g->side / g->patch;
    uint64_t rows = frames*side*side, hidden = rows*DIT_DIM;
    uint64_t context = frames*DIT_CONTEXT*DIT_DIM;
    uint64_t flow = frames*fh_latent_size(g);
    /* Host scratch doubles as packed K/V and the intermediate FFN.
       Device estimates cover F32 working data before driver/staging slack. */
    FHDiTCost cost = {
        (5*hidden + rows*DIT_FF + context + flow)*sizeof(float),
        (5*hidden + DIT_DIM*DIT_DIM)*sizeof(float),
        (2*hidden + rows*DIT_FF + 2*DIT_DIM*DIT_FF)*sizeof(float)
    };
    return cost;
}

int fh_denoise(FH *f, const float *features, const float *reference, const float *motion,
               int motion_count, float *latent) {
    if (!features || !reference || !motion || !latent || motion_count < 1 || motion_count > 2)
        return fh_fail(f, "invalid FlashHead denoiser inputs");

    const FHGraph *g = fh_graph(f);
    DitWorkspace layout = {0};
    DitWorkspace *ws = &layout;
    ws->rope.side = g->side / g->patch;
    ws->pixels = ws->rope.side * ws->rope.side;
    ws->frames = fh_latent_frames(g);
    ws->tokens = ws->pixels * ws->frames;
    if (ws->tokens > DIT_MAX_TOKENS || ws->tokens % DIT_TASK_ROWS ||
        ws->frames > DIT_MAX_FRAMES || ws->rope.side > DIT_MAX_SIDE ||
        ws->frames > ws->rope.side)
        return fh_fail(f, "unsupported denoiser layout");
    const size_t tokens = (size_t)ws->tokens * DIT_DIM;
    const size_t wide = (size_t)ws->tokens * DIT_FF;
    const size_t context = (size_t)ws->frames * DIT_CONTEXT * DIT_DIM;
    float *memory = fh_alloc(f, (size_t)fh_dit_cost(g).host);
    if (!memory) return fh_fail(f, "could not allocate FlashHead DiT workspace");

    ws->x = memory;
    ws->norm = ws->x + tokens;
    ws->q = ws->norm + tokens;
    ws->k = ws->q + tokens;
    ws->v = ws->k + tokens;
    ws->scratch = ws->v + tokens;
    ws->context = ws->scratch + wide;
    ws->flow = ws->context + context;
    dit_rope_prepare(&ws->rope);

    fh_progress(f, "Denoising", 0, 4 * DIT_LAYERS);
    int status = dit_project_audio(f, ws, features);
    if (status == 0) status = dit_sample(f, ws, reference, motion, motion_count, latent);
    fh_free(memory);
    return status;
}
