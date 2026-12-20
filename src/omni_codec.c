#include "omni_codec.h"
#include "operations/public/vector_math.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* OmniVoice's pinned HiggsAudioV2 tokenizer. DAC hidden widths and hop
   length are fixed by the checkpoint's configuration and tensor schema. */
enum {
    CODEBOOKS = 8, CODE_VALUES = 1024, CODE_WIDTH = 64, QUANTIZED_WIDTH = 1024,
    LATENT_WIDTH = 256, DECODER_WIDTH = 1024, HOP = 960,
    BLOCKS = 5, RESIDUALS = 3, KERNEL = 7, TILE_ROWS = 256
};

static const int strides[BLOCKS] = {8, 5, 4, 2, 3};
static const int dilations[RESIDUALS] = {1, 3, 9};

typedef struct {
    const float *weight, *bias;
} Affine;

typedef struct {
    const float *codebook;
    Affine project;
} Quantizer;

typedef struct {
    const float *alpha1, *alpha2;
    Affine filter, pointwise;
} DacResidual;

typedef struct {
    const float *alpha;
    Affine upsample;
    DacResidual residuals[RESIDUALS];
} DacBlock;

typedef struct {
    Quantizer quantizers[CODEBOOKS];
    Affine fc2, first, last;
    DacBlock blocks[BLOCKS];
    const float *last_alpha;
} Codec;

typedef struct {
    SpeechGraph *graph;
    float *scratch;
    size_t capacity;
} Decode;

static const float *tensor(SpeechGraph *g, const char *base, const char *suffix,
                           int ndim, int d0, int d1, int d2) {
    char name[96];
    snprintf(name, sizeof name, "%s%s", base, suffix);
    const V5Tensor *t = sg_tensor(g, name);
    if (!t || t->ndim != ndim || t->half || !t->data) goto invalid;
    int dims[] = {d0, d1, d2};
    size_t elements = 1;
    for (int i = 0; i < ndim; ++i) {
        if (t->shape[i] != dims[i]) goto invalid;
        elements *= dims[i];
    }
    if (t->n == elements) return t->data;
invalid:
    sg_fail(g, "invalid OmniVoice codec tensor %s", name);
    return NULL;
}

static int bind_affine(SpeechGraph *g, Affine *op, const char *name, int outputs,
                       int ndim, int d0, int d1, int d2) {
    op->weight = tensor(g, name, ".weight", ndim, d0, d1, d2);
    op->bias = tensor(g, name, ".bias", 1, outputs, 0, 0);
    return op->weight && op->bias ? 0 : -1;
}

static int bind_codec(SpeechGraph *g, Codec *codec) {
    for (int i = 0; i < CODEBOOKS; ++i) {
        Quantizer *q = &codec->quantizers[i];
        char name[84];
        snprintf(name, sizeof name, "codec.quantizer.quantizers.%d", i);
        q->codebook = tensor(g, name, ".codebook.embed", 2, CODE_VALUES, CODE_WIDTH, 0);
        if (!q->codebook) return -1;
        snprintf(name, sizeof name, "codec.quantizer.quantizers.%d.project_out", i);
        if (bind_affine(g, &q->project, name, QUANTIZED_WIDTH, 2,
                        QUANTIZED_WIDTH, CODE_WIDTH, 0)) return -1;
    }
    if (bind_affine(g, &codec->fc2, "codec.fc2", LATENT_WIDTH, 2,
                    LATENT_WIDTH, QUANTIZED_WIDTH, 0) ||
        bind_affine(g, &codec->first, "codec.acoustic_decoder.conv1", DECODER_WIDTH, 3,
                    DECODER_WIDTH, LATENT_WIDTH, KERNEL)) return -1;

    for (int i = 0; i < BLOCKS; ++i) {
        DacBlock *block = &codec->blocks[i];
        int inputs = DECODER_WIDTH >> i, outputs = inputs / 2;
        char name[84];
        snprintf(name, sizeof name, "codec.acoustic_decoder.block.%d", i);
        block->alpha = tensor(g, name, ".snake1.alpha", 3, 1, inputs, 1);
        if (!block->alpha) return -1;
        snprintf(name, sizeof name, "codec.acoustic_decoder.block.%d.conv_t1", i);
        /* The package stores transpose convolution weights as [tap, out, in]. */
        if (bind_affine(g, &block->upsample, name, outputs, 3,
                        2 * strides[i], outputs, inputs)) return -1;
        for (int j = 0; j < RESIDUALS; ++j) {
            DacResidual *res = &block->residuals[j];
            snprintf(name, sizeof name, "codec.acoustic_decoder.block.%d.res_unit%d", i, j + 1);
            res->alpha1 = tensor(g, name, ".snake1.alpha", 3, 1, outputs, 1);
            res->alpha2 = tensor(g, name, ".snake2.alpha", 3, 1, outputs, 1);
            if (!res->alpha1 || !res->alpha2) return -1;
            snprintf(name, sizeof name, "codec.acoustic_decoder.block.%d.res_unit%d.conv1", i, j + 1);
            if (bind_affine(g, &res->filter, name, outputs, 3,
                            outputs, outputs, KERNEL)) return -1;
            snprintf(name, sizeof name, "codec.acoustic_decoder.block.%d.res_unit%d.conv2", i, j + 1);
            if (bind_affine(g, &res->pointwise, name, outputs, 3,
                            outputs, outputs, 1)) return -1;
        }
    }
    int channels = DECODER_WIDTH >> BLOCKS;
    codec->last_alpha = tensor(g, "codec.acoustic_decoder", ".snake1.alpha", 3, 1, channels, 1);
    if (!codec->last_alpha) return -1;
    return bind_affine(g, &codec->last, "codec.acoustic_decoder.conv2", 1, 3,
                       1, channels, KERNEL);
}

static int tile_rows(int rows) {
    return rows < TILE_ROWS ? rows : TILE_ROWS;
}

static float *reserve(Decode *d, size_t count) {
    if (count <= d->capacity) return d->scratch;
    float *tmp = realloc(d->scratch, count * sizeof *tmp);
    if (!tmp) {
        sg_fail(d->graph, "cannot allocate OmniVoice codec scratch");
        return NULL;
    }
    d->scratch = tmp;
    d->capacity = count;
    return tmp;
}

static float *audio_buffer(Decode *d, int frames, int channels, int zero) {
    if ((size_t)frames > SIZE_MAX / sizeof(float) / (size_t)channels) {
        sg_fail(d->graph, "OmniVoice codec buffer exceeds the address space");
        return NULL;
    }
    size_t n = (size_t)frames * channels;
    float *p = zero ? calloc(n, sizeof *p) : malloc(n * sizeof *p);
    if (!p) sg_fail(d->graph, "cannot allocate OmniVoice codec activations");
    return p;
}

static int decode_quantizers(Decode *d, const Codec *codec, const int *codes,
                             int frames, float *latent) {
    int tile = tile_rows(frames);
    float *embedded = reserve(d, (size_t)tile * (CODE_WIDTH + 2 * QUANTIZED_WIDTH));
    if (!embedded) return -1;
    float *partial = embedded + (size_t)tile * CODE_WIDTH;
    float *sum = partial + (size_t)tile * QUANTIZED_WIDTH;
    for (int first = 0; first < frames;) {
        int rows = tile_rows(frames - first);
        size_t count = (size_t)rows * QUANTIZED_WIDTH;
        memset(sum, 0, count * sizeof *sum);
        for (int i = 0; i < CODEBOOKS; ++i) {
            const Quantizer *q = &codec->quantizers[i];
            for (int t = 0; t < rows; ++t) {
                int code = codes[(size_t)(first + t) * CODEBOOKS + i];
                memcpy(embedded + (size_t)t * CODE_WIDTH,
                       q->codebook + (size_t)code * CODE_WIDTH,
                       CODE_WIDTH * sizeof *embedded);
            }
            if (sg_project(d->graph, embedded, partial, rows, CODE_WIDTH, QUANTIZED_WIDTH,
                           q->project.weight, q->project.bias)) return -1;
            axpy_f32(sum, 1.0f, partial, (int)count);
        }
        if (sg_project(d->graph, sum, latent + (size_t)first * LATENT_WIDTH,
                       rows, QUANTIZED_WIDTH, LATENT_WIDTH,
                       codec->fc2.weight, codec->fc2.bias)) return -1;
        first += rows;
    }
    return 0;
}

/* Same-length, zero-padded Conv1d with stride 1. The columns follow the
   checkpoint's [out, in, tap] layout so the shared projection can borrow it. */
static int conv_rows(Decode *d, const float *src, int frames, int inputs,
                     const Affine *op, int outputs, int dilation,
                     int first, int rows, float *dst, float *columns) {
    if (sg_stop(d->graph)) return -1;
    int width = inputs * KERNEL;
    for (int t = 0; t < rows; ++t) {
        const float *tap[KERNEL];
        for (int k = 0; k < KERNEL; ++k) {
            int64_t p = (int64_t)first + t + (k - KERNEL / 2) * dilation;
            tap[k] = p >= 0 && p < frames ? src + (size_t)p * inputs : NULL;
        }
        float *row = columns + (size_t)t * width;
        for (int c = 0; c < inputs; ++c)
            for (int k = 0; k < KERNEL; ++k)
                row[c * KERNEL + k] = tap[k] ? tap[k][c] : 0.0f;
    }
    return sg_project(d->graph, columns, dst, rows, width, outputs, op->weight, op->bias);
}

static int conv(Decode *d, const float *src, int frames, int inputs,
                const Affine *op, int outputs, float *dst) {
    float *columns = reserve(d, (size_t)tile_rows(frames) * inputs * KERNEL);
    if (!columns) return -1;
    for (int first = 0; first < frames;) {
        int rows = tile_rows(frames - first);
        if (conv_rows(d, src, frames, inputs, op, outputs, 1, first, rows,
                      dst + (size_t)first * outputs, columns)) return -1;
        first += rows;
    }
    return 0;
}

static int snake(Decode *d, const float *src, int frames, int channels,
                 const float *alpha, float *dst) {
    float scale[DECODER_WIDTH];
    for (int c = 0; c < channels; ++c) scale[c] = 1.0f / (alpha[c] + 1e-9f);
    for (int t = 0; t < frames; ++t) {
        if (t % TILE_ROWS == 0 && sg_stop(d->graph)) return -1;
        size_t start = (size_t)t * channels;
        for (int c = 0; c < channels; ++c) {
            float val = src[start + c];
            float s = sinf(alpha[c] * val);
            dst[start + c] = val + scale[c] * (s * s);
        }
    }
    return 0;
}

/* The reference uses kernel = 2*stride, padding = ceil(stride/2), and
   output_padding = stride%2. Project to tap contributions and overlap-add
   within the resulting frames*stride samples. dst starts at zero. */
static int upsample(Decode *d, const float *src, int frames, int inputs,
                    const Affine *op, int stride, float *dst) {
    int outputs = inputs / 2, kernel = 2 * stride, columns = outputs * kernel;
    int padding = (stride + 1) / 2, length = frames * stride;
    float *projected = reserve(d, (size_t)tile_rows(frames) * columns);
    if (!projected) return -1;
    for (int first = 0; first < frames;) {
        int rows = tile_rows(frames - first);
        if (sg_project(d->graph, src + (size_t)first * inputs, projected,
                       rows, inputs, columns, op->weight, NULL)) return -1;
        for (int t = 0; t < rows; ++t) {
            const float *row = projected + (size_t)t * columns;
            int64_t start = (int64_t)(first + t) * stride - padding;
            for (int k = 0; k < kernel; ++k) {
                int64_t p = start + k;
                if (p >= 0 && p < length)
                    axpy_f32(dst + (size_t)p * outputs, 1.0f, row + k * outputs, outputs);
            }
        }
        first += rows;
    }
    for (int t = 0; t < length; ++t) {
        if (t % TILE_ROWS == 0 && sg_stop(d->graph)) return -1;
        axpy_f32(dst + (size_t)t * outputs, 1.0f, op->bias, outputs);
    }
    return 0;
}

static int residuals(Decode *d, const DacBlock *block, int frames,
                     int channels, float *signal) {
    float *activated = audio_buffer(d, frames, channels, 0);
    if (!activated) return -1;
    size_t tile = (size_t)tile_rows(frames) * channels;
    float *columns = reserve(d, tile * (KERNEL + 2));
    int rc = -1;
    if (!columns) goto done;
    float *filtered = columns + tile * KERNEL;
    float *projected = filtered + tile;
    for (int i = 0; i < RESIDUALS; ++i) {
        const DacResidual *res = &block->residuals[i];
        if (snake(d, signal, frames, channels, res->alpha1, activated)) goto done;
        for (int first = 0; first < frames;) {
            int rows = tile_rows(frames - first);
            if (conv_rows(d, activated, frames, channels, &res->filter, channels,
                          dilations[i], first, rows, filtered, columns) ||
                snake(d, filtered, rows, channels, res->alpha2, filtered) ||
                sg_project(d->graph, filtered, projected, rows, channels, channels,
                           res->pointwise.weight, res->pointwise.bias)) goto done;
            axpy_f32(signal + (size_t)first * channels, 1.0f, projected, rows * channels);
            first += rows;
        }
    }
    rc = 0;
done:
    free(activated);
    return rc;
}

int omni_codec_decode(SpeechGraph *g, const int *codes, int frames, float **pcm, int *samples) {
    if (pcm) *pcm = NULL;
    if (samples) *samples = 0;
    if (!g) return -1;
    if (!codes || !pcm || !samples || frames <= 0 || frames > INT_MAX / HOP)
        return sg_fail(g, "invalid OmniVoice codec input");
    for (size_t i = 0; i < (size_t)frames * CODEBOOKS; ++i)
        if ((unsigned)codes[i] >= CODE_VALUES)
            return sg_fail(g, "OmniVoice codec token out of range");

    Codec codec;
    if (bind_codec(g, &codec)) return -1;
    Decode d = {.graph = g};
    int rc = -1, channels = DECODER_WIDTH;
    float *current = audio_buffer(&d, frames, LATENT_WIDTH, 0);
    float *next = NULL;
    if (!current || decode_quantizers(&d, &codec, codes, frames, current)) goto done;
    next = audio_buffer(&d, frames, channels, 0);
    if (!next || conv(&d, current, frames, LATENT_WIDTH, &codec.first, channels, next)) goto done;
    free(current);
    current = next;
    next = NULL;

    for (int i = 0; i < BLOCKS; ++i) {
        const DacBlock *block = &codec.blocks[i];
        int stride = strides[i];
        if (snake(&d, current, frames, channels, block->alpha, current)) goto done;
        next = audio_buffer(&d, frames * stride, channels / 2, 1);
        if (!next || upsample(&d, current, frames, channels, &block->upsample, stride, next)) goto done;
        free(current);
        current = next;
        next = NULL;
        frames *= stride;
        channels /= 2;
        if (residuals(&d, block, frames, channels, current)) goto done;
    }

    if (snake(&d, current, frames, channels, codec.last_alpha, current)) goto done;
    next = audio_buffer(&d, frames, 1, 0);
    if (!next || conv(&d, current, frames, channels, &codec.last, 1, next)) goto done;
    /* Higgs uses raw DAC output without the standalone model's final tanh. */
    *pcm = next;
    *samples = frames;
    rc = 0;
    next = NULL;
done:
    free(next);
    free(current);
    free(d.scratch);
    return rc;
}
