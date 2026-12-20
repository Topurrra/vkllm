/* Native full-context graph for the pinned GigaAM Multilingual v2 release.
   Tensor names and layouts follow modeling_gigaam.py and the checkpoint. */
#include "gigaam.h"
#include "speech_graph.h"
#include "speech_rnnt.h"
#include "operations/public/vector_math.h"
#include "platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    WINDOW = 320, HOP = 160, BINS = WINDOW / 2 + 1, MEL = 64,
    ENCODER_DIM = 1024, HEAD_DIM = 64, LANGUAGE_DIM = 128, FUSION_DIM = 2048,
    MAX_SAMPLES = 30 * 16000, MAX_MEL_FRAMES = (MAX_SAMPLES - WINDOW) / HOP + 1,
    MAX_FRAMES = (MAX_MEL_FRAMES + 3) / 4,
    PREDICTOR_DIM = 320, CLASSES = 4027, BLANK = CLASSES - 1, MAX_SYMBOLS = 3
};

#define FRONTEND "model.encoder.encoder_embed."
#define ENCODER "model.encoder.encoder."
#define E2E "model.heads.e2e."

static const float *weight(SpeechGraph *g, const char *prefix, const char *suffix) {
    char name[192];
    snprintf(name, sizeof name, "%s%s", prefix, suffix);
    return sg_weight(g, name);
}

static int affine(SpeechGraph *g, const char *prefix, const float *x, float *y,
                  int rows, int in, int out) {
    const float *w = weight(g, prefix, "weight");
    const float *b = weight(g, prefix, "bias");
    return w && b ? sg_project(g, x, y, rows, in, out, w, b) : -1;
}

static float silu(float x) { return x * speech_sigmoid(x); }
static float swish_right(float x) {
    return silu(0.683202862739563f * x - 0.31602001190185547f)
           - 0.012898006476461887f * x + 0.133248575988922f;
}
static float swish_left(float x) {
    return silu(0.639521598815918f * x - 2.087040662765503f)
           - 0.021007252857089043f * x + 0.2303316444158554f;
}

typedef struct {
    const float *pcm, *window, *real, *imag, *filters;
    float *out;
    int first;
} Spectrum;

static void spectrum_row(void *ctx, int index, int thread) {
    (void)thread;
    const Spectrum *s = ctx;
    int frame = s->first + index;
    const float *pcm = s->pcm + frame * HOP;
    float signal[WINDOW], power[BINS];
    for (int i = 0; i < WINDOW; ++i) signal[i] = pcm[i] * s->window[i];
    for (int k = 0; k < BINS; ++k) {
        float real = dot_f32(signal, s->real + k * WINDOW, WINDOW);
        float imag = dot_f32(signal, s->imag + k * WINDOW, WINDOW);
        power[k] = real * real + imag * imag;
    }
    for (int i = 0; i < MEL; ++i) {
        float sum = dot_f32(power, s->filters + i * BINS, BINS);
        s->out[frame * MEL + i] = logf(fmaxf(1e-9f, fminf(1e9f, sum)));
    }
}

static int features(SpeechGraph *g, const float *pcm, int frames, float *out) {
    const char *prefix = "model.preprocessor.featurizer.0.";
    const float *window = weight(g, prefix, "spectrogram.window");
    const float *fb = weight(g, prefix, "mel_scale.fb");
    if (!window || !fb) return -1;
    size_t table = (size_t)BINS * WINDOW;
    float *basis = malloc((2 * table + BINS * MEL) * sizeof *basis);
    if (!basis) return sg_fail(g, "cannot allocate GigaAM spectrum basis");
    float *real = basis, *imag = real + table, *filters = imag + table;
    /* One-sided, unnormalized, non-centered 320-point power STFT. */
    for (int k = 0; k < BINS; ++k)
        for (int i = 0; i < WINDOW; ++i) {
            double angle = -6.2831853071795864769 * k * i / WINDOW;
            real[k * WINDOW + i] = (float)cos(angle);
            imag[k * WINDOW + i] = (float)sin(angle);
        }
    for (int i = 0; i < MEL; ++i)
        for (int k = 0; k < BINS; ++k) filters[i * BINS + k] = fb[k * MEL + i];
    Spectrum spectrum = {pcm, window, real, imag, filters, out, 0};
    enum { FRAME_BATCH = 32 };
    for (; spectrum.first < frames && !sg_stop(g); spectrum.first += FRAME_BATCH) {
        int remaining = frames - spectrum.first;
        pool_run(spectrum_row, &spectrum, remaining < FRAME_BATCH ? remaining : FRAME_BATCH);
    }
    free(basis);
    return sg_stop(g) ? -1 : 0;
}

typedef struct { float *data; int time, freq, channels; } Grid;

static int spatial(SpeechGraph *g, const char *prefix, Grid *grid, int channels,
                   int step, int pad_time, int pad_freq) {
    enum { KERNEL = 3, PATCH_BATCH = 2048 };
    const float *w = weight(g, prefix, "weight");
    const float *b = weight(g, prefix, "bias");
    if (!w || !b) return -1;
    /* Conv1 is 2/0 time-padded. Conv2 and conv3 are 1/1 time-padded.
       All rows computed here are valid because this is a single utterance. */
    Grid out = {NULL, (grid->time + step - 1) / step,
                (grid->freq + 2 * pad_freq - KERNEL) / step + 1, channels};
    int count = out.time * out.freq, in = grid->channels * KERNEL * KERNEL;
    out.data = malloc((size_t)count * channels * sizeof *out.data);
    float *patches = malloc((size_t)PATCH_BATCH * in * sizeof *patches);
    if (!out.data || !patches) {
        sg_fail(g, "cannot allocate GigaAM frontend convolution");
        goto fail;
    }
    for (int start = 0; start < count; start += PATCH_BATCH) {
        if (sg_stop(g)) goto fail;
        int rows = count - start < PATCH_BATCH ? count - start : PATCH_BATCH;
        for (int r = 0; r < rows; ++r) {
            int t = (start + r) / out.freq * step - pad_time;
            int f = (start + r) % out.freq * step - pad_freq;
            float *patch = patches + (size_t)r * in;
            for (int c = 0; c < grid->channels; ++c)
                for (int dt = 0; dt < KERNEL; ++dt)
                    for (int df = 0; df < KERNEL; ++df) {
                        int ti = t + dt, fi = f + df;
                        *patch++ = ti >= 0 && ti < grid->time && fi >= 0 && fi < grid->freq
                            ? grid->data[((size_t)ti * grid->freq + fi) * grid->channels + c]
                            : 0.0f;
                    }
        }
        if (sg_project(g, patches, out.data + (size_t)start * channels,
                       rows, in, channels, w, b)) goto fail;
    }
    for (int i = 0; i < count * channels; ++i) out.data[i] = swish_right(out.data[i]);
    free(patches);
    free(grid->data);
    *grid = out;
    return 0;
fail:
    free(patches);
    free(out.data);
    return -1;
}

static int convnext(SpeechGraph *g, const Grid *grid) {
    const char *prefix = FRONTEND "convnext.depthwise_conv.";
    const float *w = weight(g, prefix, "weight");
    const float *b = weight(g, prefix, "bias");
    if (!w || !b) return -1;
    int channels = grid->channels, rows = grid->time * grid->freq;
    size_t cells = (size_t)rows * channels;
    float *storage = malloc(4 * cells * sizeof *storage);
    if (!storage) return sg_fail(g, "cannot allocate GigaAM ConvNeXt workspace");
    float *depth = storage, *point = storage + cells;
    int status = -1;
    for (int t = 0; t < grid->time; ++t) {
        if (sg_stop(g)) goto done;
        for (int f = 0; f < grid->freq; ++f) {
            float *out = depth + ((size_t)t * grid->freq + f) * channels;
            memcpy(out, b, (size_t)channels * sizeof *out);
            for (int dt = 0; dt < 3; ++dt)
                for (int df = 0; df < 3; ++df) {
                    int ti = t + dt - 2, fi = f + df - 1;
                    if (ti < 0 || fi < 0 || fi >= grid->freq) continue;
                    const float *x = grid->data + ((size_t)ti * grid->freq + fi) * channels;
                    for (int c = 0; c < channels; ++c) out[c] += x[c] * w[c * 9 + dt * 3 + df];
                }
        }
    }
    if (affine(g, FRONTEND "convnext.pointwise_conv1.", depth, point,
               rows, channels, 3 * channels)) goto done;
    for (size_t i = 0; i < 3 * cells; ++i) point[i] = swish_left(point[i]);
    if (affine(g, FRONTEND "convnext.pointwise_conv2.", point, depth,
               rows, 3 * channels, channels)) goto done;
    axpy_f32(grid->data, 1.0f, depth, (int)cells);
    status = 0;
done:
    free(storage);
    return status;
}

static int frontend(SpeechGraph *g, const float *pcm, int frames, float *out) {
    Grid grid = {malloc((size_t)frames * MEL * sizeof(float)), frames, MEL, 1};
    if (!grid.data) return sg_fail(g, "cannot allocate GigaAM mel features");
    int status = -1;
    float *flat = NULL;
    if (features(g, pcm, frames, grid.data) ||
        spatial(g, FRONTEND "conv1.", &grid, 16, 1, 2, 1) ||
        spatial(g, FRONTEND "conv2.", &grid, 64, 2, 1, 0) ||
        spatial(g, FRONTEND "conv3.", &grid, 128, 2, 1, 0) ||
        convnext(g, &grid)) goto done;
    int width = grid.channels * grid.freq;
    flat = malloc((size_t)grid.time * width * sizeof *flat);
    if (!flat) {
        sg_fail(g, "cannot allocate GigaAM frontend projection");
        goto done;
    }
    for (int t = 0; t < grid.time; ++t)
        for (int c = 0; c < grid.channels; ++c)
            for (int f = 0; f < grid.freq; ++f)
                flat[(size_t)t * width + c * grid.freq + f] =
                    grid.data[((size_t)t * grid.freq + f) * grid.channels + c];
    status = affine(g, FRONTEND "out.", flat, out, grid.time, width, ENCODER_DIM);
done:
    free(flat);
    free(grid.data);
    return status;
}

typedef struct { int layers, width, multiple, kernel, grouping; } Stack;
static const Stack stacks[] = {{7, 1024, 4, 5, 1}, {12, 1280, 3, 3, 2}, {6, 1024, 4, 5, 1}};

typedef struct { float *x, *residual, *bypass, *out, *wide, *gates; } EncoderWork;

static int feedforward(SpeechGraph *g, EncoderWork *work, const char *layer, int which,
                       int rows, int width, int hidden) {
    char prefix[160];
    snprintf(prefix, sizeof prefix, "%sfeed_forward%d.in_proj.", layer, which);
    if (affine(g, prefix, work->x, work->wide, rows, width, hidden)) return -1;
    for (int i = 0; i < rows * hidden; ++i) work->wide[i] = swish_right(work->wide[i]);
    snprintf(prefix, sizeof prefix, "%sfeed_forward%d.out_proj.", layer, which);
    if (affine(g, prefix, work->wide, work->out, rows, hidden, width)) return -1;
    axpy_f32(work->x, 1.0f, work->out, rows * width);
    return 0;
}

typedef struct { float *qk, *vg, *out; const float *cos, *sin; int rows, width; } Attention;

static void rotate(float *x, const float *cos, const float *sin) {
    for (int i = 0; i < HEAD_DIM / 2; ++i) {
        float even = x[2 * i], odd = x[2 * i + 1];
        x[2 * i] = even * cos[i] - odd * sin[i];
        x[2 * i + 1] = even * sin[i] + odd * cos[i];
    }
}

static void attention_head(void *context, int head, int thread) {
    (void)thread;
    const Attention *attn = context;
    int rows = attn->rows, width = attn->width, base = head * HEAD_DIM;
    for (int t = 0; t < rows; ++t) {
        float *q = attn->qk + (size_t)t * 2 * width + base, *k = q + width;
        float *v = attn->vg + (size_t)t * 3 * width + base;
        const float *cos = attn->cos + t * (HEAD_DIM / 2);
        const float *sin = attn->sin + t * (HEAD_DIM / 2);
        rotate(q, cos, sin);
        rotate(k, cos, sin);
        for (int i = 0; i < HEAD_DIM; ++i) v[i] *= speech_sigmoid(v[i + width]);
    }
    float scores[MAX_FRAMES];
    for (int t = 0; t < rows; ++t) {
        const float *q = attn->qk + (size_t)t * 2 * width + base;
        float peak = -INFINITY;
        for (int s = 0; s < rows; ++s) {
            const float *k = attn->qk + (size_t)s * 2 * width + width + base;
            scores[s] = dot_f32(q, k, HEAD_DIM) * 0.125f;
            if (scores[s] > peak) peak = scores[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < rows; ++s) {
            scores[s] = expf(scores[s] - peak);
            sum += scores[s];
        }
        float *out = attn->out + (size_t)t * width + base;
        memset(out, 0, HEAD_DIM * sizeof *out);
        for (int s = 0; s < rows; ++s) {
            const float *v = attn->vg + (size_t)s * 3 * width + base;
            axpy_f32(out, scores[s] / sum, v, HEAD_DIM);
        }
        const float *gate = attn->vg + (size_t)t * 3 * width + 2 * width + base;
        for (int i = 0; i < HEAD_DIM; ++i) out[i] *= speech_sigmoid(gate[i]);
    }
}

static int attention(SpeechGraph *g, EncoderWork *work, const char *layer,
                     int rows, int width, const float *cos, const float *sin) {
    const float *norm = weight(g, layer, "self_attn.in_norm.weight");
    if (!norm) return -1;
    for (int t = 0; t < rows; ++t)
        rmsnorm(work->out + t * width, work->residual + t * width, norm, width, 1e-6f, 0);
    char prefix[160];
    snprintf(prefix, sizeof prefix, "%sself_attn.qk_in_proj.", layer);
    if (affine(g, prefix, work->out, work->wide, rows, width, 2 * width)) return -1;
    snprintf(prefix, sizeof prefix, "%sself_attn.vg_in_proj.", layer);
    if (affine(g, prefix, work->x, work->gates, rows, width, 3 * width)) return -1;
    Attention context = {work->wide, work->gates, work->out, cos, sin, rows, width};
    pool_run(attention_head, &context, width / HEAD_DIM);
    snprintf(prefix, sizeof prefix, "%sself_attn.out_proj.", layer);
    if (affine(g, prefix, work->out, work->wide, rows, width, width)) return -1;
    axpy_f32(work->x, 1.0f, work->wide, rows * width);
    return 0;
}

static int convolution(SpeechGraph *g, EncoderWork *work, const char *layer,
                       int rows, int width, int kernel) {
    const float *w = weight(g, layer, "conv_module.depthwise_conv.weight");
    const float *b = weight(g, layer, "conv_module.depthwise_conv.bias");
    const float *weighted_mean = weight(g, layer, "conv_module.weighted_mean.weights");
    if (!w || !b || !weighted_mean) return -1;
    char prefix[160];
    snprintf(prefix, sizeof prefix, "%sconv_module.in_proj.", layer);
    if (affine(g, prefix, work->x, work->gates, rows, width, 2 * width)) return -1;
    float *mean = work->wide;
    memset(mean, 0, (size_t)width * sizeof *mean);
    for (int t = 0; t < rows; ++t) axpy_f32(mean, 1.0f, work->gates + t * 2 * width, width);
    for (int c = 0; c < width; ++c) mean[c] = (mean[c] / rows) * weighted_mean[c];
    for (int t = 0; t < rows; ++t) {
        const float *gate = work->gates + t * 2 * width + width;
        for (int c = 0; c < width; ++c) {
            float value = b[c];
            for (int j = 0; j < kernel; ++j) {
                int s = t + j - kernel / 2;
                if (s >= 0 && s < rows) value += work->gates[s * 2 * width + c] * w[c * kernel + j];
            }
            work->out[t * width + c] = swish_right((value + mean[c]) * speech_sigmoid(gate[c]));
        }
    }
    snprintf(prefix, sizeof prefix, "%sconv_module.out_proj.", layer);
    if (affine(g, prefix, work->out, work->wide, rows, width, width)) return -1;
    axpy_f32(work->x, 1.0f, work->wide, rows * width);
    return 0;
}

static int film(SpeechGraph *g, float *x, int rows, int width, int layer, const float *language) {
    char prefix[96];
    snprintf(prefix, sizeof prefix, "model.encoder.language_film.projections.%d.", layer);
    float modulation[2 * 1280];
    if (affine(g, prefix, language, modulation, 1, LANGUAGE_DIM, 2 * width)) return -1;
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < width; ++c)
            x[t * width + c] = x[t * width + c] * (1.0f + modulation[c]) + modulation[width + c];
    return 0;
}

typedef struct {
    const float *w, *bypass;
    float *out;
    int width, in;
    float scale;
} StackTranspose;

static void stack_transpose_row(void *ctx, int row, int thread) {
    (void)thread;
    const StackTranspose *proj = ctx;
    const float *bypass = proj->bypass + row * proj->width;
    float *out = proj->out + row * proj->in;
    /* Orthogonal projection transpose with the same learned checkpoint matrix. */
    for (int j = 0; j < proj->width; ++j)
        axpy_f32(out, proj->scale * bypass[j], proj->w + j * proj->in, proj->in);
}

static int encode_stack(SpeechGraph *g, EncoderWork *work, float *input, int frames,
                        int index, int layer_offset, const float *language) {
    const Stack *stack = &stacks[index];
    int width = stack->width, in = ENCODER_DIM * stack->grouping;
    int rows = (frames + stack->grouping - 1) / stack->grouping;
    int count = rows * width;
    char prefix[96];
    snprintf(prefix, sizeof prefix, ENCODER "encoders.%d.", index);
    const float *w = weight(g, prefix, "proj.weight");
    const float *input_scale = weight(g, prefix, "input_scale");
    const float *scales = weight(g, prefix, "residual_scales");
    const float *cos = weight(g, prefix, "rope_bank.tables.ed64_S10000_b10000.cos");
    const float *sin = weight(g, prefix, "rope_bank.tables.ed64_S10000_b10000.sin");
    if (!w || !input_scale || !scales || !cos || !sin) return -1;
    if (stack->grouping == 2 && (frames & 1))
        memset(input + frames * ENCODER_DIM, 0, ENCODER_DIM * sizeof *input);
    if (sg_project(g, input, work->x, rows, in, width, w, NULL)) return -1;
    float scale = 1.0f / (sqrtf((float)in) * 0.3f);
    for (int i = 0; i < count; ++i) {
        float projected = scale * work->x[i];
        work->bypass[i] = scales[0] * projected;
        work->x[i] = *input_scale * projected;
    }
    for (int j = 0; j < stack->layers; ++j) {
        char layer[128];
        snprintf(layer, sizeof layer, "%slayers.%d.", prefix, j);
        const float *norm = weight(g, layer, "norm.weight");
        if (!norm) return -1;
        memcpy(work->residual, work->x, (size_t)count * sizeof *work->x);
        int hidden = width * stack->multiple;
        if (feedforward(g, work, layer, 1, rows, width, hidden) ||
            attention(g, work, layer, rows, width, cos, sin) ||
            convolution(g, work, layer, rows, width, stack->kernel) ||
            feedforward(g, work, layer, 2, rows, width, hidden)) return -1;
        for (int i = 0; i < count; ++i)
            work->x[i] = work->residual[i] + 0.25f * (work->x[i] - work->residual[i]);
        for (int t = 0; t < rows; ++t)
            rmsnorm(work->x + t * width, work->x + t * width, norm, width, 1e-6f, 0);
        if ((layer_offset + j + 1) % 4 == 0 &&
            film(g, work->x, rows, width, layer_offset + j, language)) return -1;
        axpy_f32(work->bypass, scales[j + 1], work->x, count);
    }
    StackTranspose transpose = {w, work->bypass, input, width, in, scale};
    pool_run(stack_transpose_row, &transpose, rows);
    return sg_stop(g) ? -1 : 0;
}

static int encode(SpeechGraph *g, float *x, int frames, const float *language) {
    const float *eps = weight(g, ENCODER, "out_norm.eps");
    const float *scale = weight(g, ENCODER, "out_norm.scale");
    if (!eps || !scale) return -1;
    /* For one utterance no invalid key participates in attention or the context
       mean. Only stack 1 needs the zero-padded half of the last frame pair. */
    size_t stride = (size_t)frames * ENCODER_DIM;
    size_t grouped = (size_t)((frames + 1) / 2) * stacks[1].width;
    if (grouped > stride) stride = grouped;
    float *storage = malloc(11 * stride * sizeof *storage);
    if (!storage) return sg_fail(g, "cannot allocate GigaAM encoder workspace");
    EncoderWork work = {storage, storage + stride, storage + 2 * stride,
                        storage + 3 * stride, storage + 4 * stride, storage + 8 * stride};
    int status = 0;
    int layer_offset = 0;
    for (int i = 0; i < (int)(sizeof stacks / sizeof stacks[0]) && !status; ++i) {
        status = encode_stack(g, &work, x, frames, i, layer_offset, language);
        layer_offset += stacks[i].layers;
    }
    free(storage);
    if (status) return status;
    for (int t = 0; t < frames; ++t) {
        float *row = x + t * ENCODER_DIM;
        float factor = *scale / sqrtf(sum_sq(row, ENCODER_DIM) / ENCODER_DIM + *eps * *eps);
        for (int c = 0; c < ENCODER_DIM; ++c) row[c] *= factor;
    }
    return 0;
}

static int fuse_language(SpeechGraph *g, float *x, int rows, const float *language) {
    const int in = ENCODER_DIM + LANGUAGE_DIM;
    float *joined = malloc((size_t)rows * (in + FUSION_DIM) * sizeof *joined);
    if (!joined) return sg_fail(g, "cannot allocate GigaAM language fusion workspace");
    float *hidden = joined + rows * in;
    for (int t = 0; t < rows; ++t) {
        memcpy(joined + t * in, x + t * ENCODER_DIM, ENCODER_DIM * sizeof *x);
        memcpy(joined + t * in + ENCODER_DIM, language, LANGUAGE_DIM * sizeof *language);
    }
    int status = affine(g, "model.language_fusion.kernel.0.", joined, hidden, rows, in, FUSION_DIM);
    if (!status) {
        for (int i = 0; i < rows * FUSION_DIM; ++i) hidden[i] = fmaxf(0.0f, hidden[i]);
        status = affine(g, "model.language_fusion.kernel.3.", hidden, joined, rows, FUSION_DIM, ENCODER_DIM);
        if (!status) axpy_f32(x, 1.0f, joined, rows * ENCODER_DIM);
    }
    free(joined);
    return status;
}

typedef struct {
    SpeechGraph *graph;
    const char *pieces[MAX_FRAMES * MAX_SYMBOLS];
    int count;
    size_t bytes;
} GigaamText;

static int decoder_project(void *ctx, const float *x, float *y, int rows, int in, int out,
                           const float *w, const float *bias) {
    return sg_project(ctx, x, y, rows, in, out, w, bias);
}

static int collect_piece(void *ctx, int token) {
    GigaamText *output = ctx;
    /* The pinned model has an empty unknown surface, no byte fallback,
       and no dummy-space removal. The converter maps U+2581 to space. */
    if (token == 0) return 0;
    const char *piece = sg_piece(output->graph, token);
    if (!piece) return sg_fail(output->graph, "missing GigaAM token %d", token);
    output->pieces[output->count++] = piece;
    output->bytes += strlen(piece);
    return 0;
}

static int render_tokens(const GigaamText *output, char **text) {
    char *out = malloc(output->bytes + 1);
    if (!out) return sg_fail(output->graph, "cannot allocate GigaAM transcript");
    char *cursor = out;
    for (int i = 0; i < output->count; ++i) {
        size_t length = strlen(output->pieces[i]);
        memcpy(cursor, output->pieces[i], length);
        cursor += length;
    }
    *cursor = '\0';
    *text = out;
    return 0;
}

static int decode(SpeechGraph *g, const float *x, int rows, char **text) {
    enum { D = PREDICTOR_DIM };
    const char *lstm = E2E "decoder.lstm.";
    SpeechRnnt model = {
        .hidden = D, .joint = D, .classes = CLASSES, .blank = BLANK, .max_symbols = MAX_SYMBOLS,
        .embedding = weight(g, E2E "decoder.embed.", "weight"),
        .input_gates = {weight(g, lstm, "weight_ih_l0"), weight(g, lstm, "bias_ih_l0")},
        .recurrent_gates = {weight(g, lstm, "weight_hh_l0"), weight(g, lstm, "bias_hh_l0")},
        .prediction = {weight(g, E2E "joint.pred.", "weight"), weight(g, E2E "joint.pred.", "bias")},
        .logits = {weight(g, E2E "joint.joint_net.1.", "weight"), weight(g, E2E "joint.joint_net.1.", "bias")}
    };
    if (sg_stop(g)) return -1;
    float *encoded = malloc((size_t)rows * D * sizeof *encoded);
    if (!encoded) return sg_fail(g, "cannot allocate GigaAM decoder workspace");
    int status = affine(g, E2E "joint.enc.", x, encoded, rows, ENCODER_DIM, D);
    if (!status) {
        float workspace[SPEECH_RNNT_FLOATS(D, D, CLASSES)];
        GigaamText output = {.graph = g};
        status = speech_rnnt_decode(&model, decoder_project, g, collect_piece, &output, encoded, rows, workspace);
        if (!status) status = sg_stop(g) ? -1 : render_tokens(&output, text);
    }
    free(encoded);
    return status;
}

int gigaam_transcribe(SpeechGraph *g, const float *pcm, int samples,
                      const char *language, char **text) {
    if (text) *text = NULL;
    if (!g) return -1;
    if (!text || !pcm || samples < WINDOW || samples > MAX_SAMPLES)
        return sg_fail(g, "expected 16 kHz mono audio of 320 samples to 30 seconds");
    int slot;
    if (language && !strcmp(language, "ru")) slot = 1;
    else if (language && !strcmp(language, "en")) slot = 2;
    else if (language && !strcmp(language, "ka")) slot = 10;
    else return sg_fail(g, "GigaAM requires explicit language ka, en, or ru");
    for (int i = 0; i < samples; ++i)
        if (!isfinite(pcm[i])) return sg_fail(g, "non-finite audio");
    const float *language_table = weight(g, "model.language_embedding.", "weight");
    if (!language_table) return -1;
    const float *embedding = language_table + slot * LANGUAGE_DIM;
    int frames = (samples - WINDOW) / HOP + 1;
    int rows = (frames + 3) / 4;
    float *x = malloc((size_t)(rows + (rows & 1)) * ENCODER_DIM * sizeof *x);
    if (!x) return sg_fail(g, "cannot allocate GigaAM encoder features");
    int status = -1;
    if (!frontend(g, pcm, frames, x) && !encode(g, x, rows, embedding) &&
        !fuse_language(g, x, rows, embedding)) status = decode(g, x, rows, text);
    free(x);
    return status;
}
