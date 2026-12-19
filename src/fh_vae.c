#include "flashhead.h"
#include "conv3d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    VAE_PATCH = 4,
    VAE_PATCH_CHANNELS = 3 * VAE_PATCH * VAE_PATCH,
    VAE_PATCH_SIDE = FH_SIDE / VAE_PATCH,
    VAE_LATENT_SIDE = VAE_PATCH_SIDE / 8,
    VAE_LATENT_CHANNELS = 128,
    VAE_MAX_INPUT_CHANNELS = 512,
    VAE_MAX_OUTPUT_CHANNELS = 8 * VAE_MAX_INPUT_CHANNELS,
    VAE_TILE_ROWS = 512,
    VAE_DECODE_STEPS = 46, /* 45 convolutions followed by unpatchifying */
    VAE_MAX_ELEMENTS = (FH_FRAMES + 1) * VAE_PATCH_SIDE * VAE_PATCH_SIDE * 128,
};

typedef struct {
    float *data;
    int frames, side, channels;
} VaeVolume;

typedef struct {
    FH *f;
    float *columns, *tile;
    size_t columns_cap, tile_cap;
    int decode_progress;
} VaeWork;

static void vae_conv_done(VaeWork *work)
{
    if (work->decode_progress)
        fh_progress(work->f, "VAE decode", work->decode_progress++, VAE_DECODE_STEPS);
}

static int vae_rows(const VaeVolume *v)
{
    return v->frames * v->side * v->side;
}

static size_t vae_offset(const VaeVolume *v, int t, int y, int x)
{
    return (((size_t)t * v->side + y) * v->side + x) * v->channels;
}

static void vae_free(VaeVolume *v)
{
    fh_free(v->data);
    *v = (VaeVolume){0};
}

static int vae_alloc(FH *f, VaeVolume *v, int frames, int side, int channels)
{
    if (frames <= 0 || frames > FH_FRAMES || side <= 0 || side > VAE_PATCH_SIDE ||
        channels <= 0 || channels > VAE_MAX_OUTPUT_CHANNELS)
        return fh_fail(f, "invalid FlashHead VAE volume %dx%dx%dx%d",
                       frames, side, side, channels);
    size_t n = (size_t)frames * side * side * channels;
    if (n > VAE_MAX_ELEMENTS || n > SIZE_MAX / sizeof(float))
        return fh_fail(f, "FlashHead VAE volume exceeds the activation limit");
    float *data = fh_alloc(f, n * sizeof(float));
    if (!data)
        return fh_fail(f, "could not allocate FlashHead VAE activation");
    *v = (VaeVolume){data, frames, side, channels};
    return 0;
}

static int vae_reserve(FH *f, float **buffer, size_t *capacity, size_t n)
{
    if (*capacity >= n)
        return 0;
    float *data = fh_resize(f, *buffer, n * sizeof(float));
    if (!data)
        return fh_fail(f, "could not allocate FlashHead VAE convolution tile");
    *buffer = data;
    *capacity = n;
    return 0;
}

static int vae_cancel(FH *f)
{
    return fh_cancelled(f) ? fh_fail(f, "FlashHead VAE cancelled") : 0;
}

static int vae_shape(FH *f, const char *name, const int *shape, int ndim)
{
    const FHTensor *tensor = fh_tensor(f, name);
    if (!tensor)
        return fh_fail(f, "missing FlashHead VAE tensor %s", name);
    if (tensor->ndim != ndim)
        return fh_fail(f, "incorrect FlashHead VAE tensor rank for %s", name);
    size_t n = 1;
    for (int i = 0; i < ndim; ++i) {
        if (tensor->shape[i] != shape[i])
            return fh_fail(f, "incorrect FlashHead VAE tensor shape for %s", name);
        n *= (size_t)shape[i];
    }
    if (tensor->n != n || !tensor->data)
        return fh_fail(f, "incorrect FlashHead VAE tensor size for %s", name);
    return 0;
}

static void vae_columns(float *columns, const VaeVolume *src, int output_side,
                        int first, int rows, int stride, int causal)
{
    static const float zero[VAE_MAX_INPUT_CHANNELS] = {0};
    const int plane = output_side * output_side;
    for (int row = first; row < first + rows; ++row) {
        const int t0 = (row / plane) * stride - (causal ? 2 : 1);
        const int y0 = ((row % plane) / output_side) * stride - 1;
        const int x0 = (row % output_side) * stride - 1;
        const float *neighbors[27];
        int i = 0;
        for (int dt = 0; dt < 3; ++dt) {
            int t = t0 + dt;
            if (t < 0)
                t = 0;
            if (t >= src->frames)
                t = src->frames - 1;
            for (int dy = 0; dy < 3; ++dy) {
                const int y = y0 + dy;
                for (int dx = 0; dx < 3; ++dx) {
                    const int x = x0 + dx;
                    neighbors[i++] = y < 0 || y >= src->side || x < 0 || x >= src->side
                        ? zero : src->data + vae_offset(src, t, y, x);
                }
            }
        }
        /* The checkpoint stores [out, in, time, y, x]. Time uses edge
           replication, while the spatial border is zero-padded. */
        for (int c = 0; c < src->channels; ++c)
            for (int k = 0; k < 27; ++k)
                *columns++ = neighbors[k][c];
    }
}

/* With add set, the destination holds a residual of the same dimensions.
   Source and destination refer to different activation buffers. */
static int vae_conv(VaeWork *work, const VaeVolume *src, VaeVolume *dst,
                    const char *base, int channels, int kernel, int stride,
                    int causal, int add)
{
    FH *f = work->f;
    char weight[160], bias[160];
    snprintf(weight, sizeof(weight), "%s.weight", base);
    snprintf(bias, sizeof(bias), "%s.bias", base);
    const int shape[] = {channels, src->channels, kernel, kernel, kernel};
    if (src->channels > VAE_MAX_INPUT_CHANNELS)
        return fh_fail(f, "invalid FlashHead VAE convolution input for %s", base);
    if (vae_shape(f, weight, shape, 5) || vae_shape(f, bias, shape, 1))
        return -1;
    const int frames = (src->frames - 1) / stride + 1;
    const int side = (src->side - 1) / stride + 1;
    const int in = src->channels * kernel * kernel * kernel;
    if (add) {
        if (dst->frames != frames || dst->side != side || dst->channels != channels)
            return fh_fail(f, "invalid FlashHead VAE residual dimensions for %s", base);
    } else if (vae_alloc(f, dst, frames, side, channels)) {
        return -1;
    }
    const Conv3D shape3d = {
        .frames = src->frames, .height = src->side, .width = src->side,
        .in_channels = src->channels, .out_channels = channels,
        .kernel = kernel, .stride = stride, .pad_front = causal ? kernel - 1 : kernel / 2,
        .pad_top = kernel / 2, .pad_left = kernel / 2,
        .out_frames = frames, .out_height = side, .out_width = side, .add = add
    };
    int accelerated = fh_conv3d(f, dst->data, src->data, weight, bias, &shape3d);
    if (accelerated <= 0) {
        if (!accelerated) vae_conv_done(work);
        return accelerated;
    }
    if (add && vae_reserve(f, &work->tile, &work->tile_cap, (size_t)VAE_TILE_ROWS * channels))
        return -1;
    if (kernel == 3 &&
        vae_reserve(f, &work->columns, &work->columns_cap, (size_t)VAE_TILE_ROWS * in))
        return -1;
    const int total = vae_rows(dst);
    for (int first = 0; first < total; first += VAE_TILE_ROWS) {
        if (vae_cancel(f))
            return -1;
        const int rows = total - first < VAE_TILE_ROWS ? total - first : VAE_TILE_ROWS;
        const float *input;
        if (kernel == 3) {
            vae_columns(work->columns, src, side, first, rows, stride, causal);
            input = work->columns;
        } else {
            input = src->data + (size_t)first * in;
        }
        float *out = dst->data + (size_t)first * channels;
        if (fh_linear(f, add ? work->tile : out, input, weight, bias, rows, in, channels))
            return -1;
        if (add)
            for (size_t i = 0; i < (size_t)rows * channels; ++i)
                out[i] += work->tile[i];
    }
    vae_conv_done(work);
    return 0;
}

static int vae_next_conv(VaeWork *work, VaeVolume *x, const char *base, int channels,
                         int stride, int causal)
{
    VaeVolume next = {0};
    if (vae_conv(work, x, &next, base, channels, 3, stride, causal, 0)) {
        vae_free(&next);
        return -1;
    }
    vae_free(x);
    *x = next;
    return 0;
}

static int vae_pixel_silu(FH *f, const VaeVolume *src, VaeVolume *dst)
{
    const int n = vae_rows(src);
    const int c = src->channels;
    for (int row = 0; row < n; ++row) {
        if ((row % 1024) == 0 && vae_cancel(f))
            return -1;
        const float *input = src->data + (size_t)row * c;
        float *output = dst->data + (size_t)row * c;
        float sum_sq = 0.0f;
        for (int j = 0; j < c; ++j)
            sum_sq += input[j] * input[j];
        const float inv_rms = 1.0f / sqrtf(sum_sq / c + 1e-8f);
        for (int j = 0; j < c; ++j) {
            const float x = input[j] * inv_rms;
            output[j] = x / (1.0f + expf(-x));
        }
    }
    return 0;
}

static int vae_shortcut_norm(FH *f, VaeVolume *v, const char *base)
{
    float weight[VAE_MAX_INPUT_CHANNELS], bias[VAE_MAX_INPUT_CHANNELS];
    char key[160];
    const int c = v->channels;
    snprintf(key, sizeof(key), "%s.norm3.weight", base);
    if (vae_shape(f, key, &c, 1) || fh_read(f, key, weight, c))
        return -1;
    snprintf(key, sizeof(key), "%s.norm3.bias", base);
    if (vae_shape(f, key, &c, 1) || fh_read(f, key, bias, c))
        return -1;
    const int n = vae_rows(v);
    for (int row = 0; row < n; ++row) {
        if ((row % 1024) == 0 && vae_cancel(f))
            return -1;
        float *x = v->data + (size_t)row * c;
        float mean = 0.0f, variance = 0.0f;
        for (int j = 0; j < c; ++j)
            mean += x[j];
        mean /= c;
        for (int j = 0; j < c; ++j) {
            const float centered = x[j] - mean;
            variance += centered * centered;
        }
        const float inv_std = 1.0f / sqrtf(variance / c + 1e-6f);
        for (int j = 0; j < c; ++j)
            x[j] = (x[j] - mean) * inv_std * weight[j] + bias[j];
    }
    return 0;
}

static int vae_resnet(VaeWork *work, VaeVolume *x, const char *base, int channels, int causal)
{
    FH *f = work->f;
    VaeVolume norm = {0}, hidden = {0}, shortcut = {0};
    int rc = -1;
    char conv[128];

    snprintf(conv, sizeof(conv), "%s.conv1.conv", base);
    if (vae_alloc(f, &norm, x->frames, x->side, x->channels) ||
        vae_pixel_silu(f, x, &norm) ||
        vae_conv(work, &norm, &hidden, conv, channels, 3, 1, causal, 0))
        goto done;
    vae_free(&norm);
    if (vae_pixel_silu(f, &hidden, &hidden))
        goto done;

    if (x->channels != channels) {
        snprintf(conv, sizeof(conv), "%s.conv_shortcut.conv", base);
        if (vae_shortcut_norm(f, x, base) ||
            vae_conv(work, x, &shortcut, conv, channels, 1, 1, causal, 0))
            goto done;
        vae_free(x);
        *x = shortcut;
        shortcut = (VaeVolume){0};
    }
    snprintf(conv, sizeof(conv), "%s.conv2.conv", base);
    rc = vae_conv(work, &hidden, x, conv, channels, 3, 1, causal, 1);

done:
    vae_free(&norm);
    vae_free(&hidden);
    vae_free(&shortcut);
    return rc;
}

static int vae_resnets(VaeWork *work, VaeVolume *x, const char *base, int count, int causal)
{
    for (int i = 0; i < count; ++i) {
        char block[96];
        snprintf(block, sizeof(block), "%s.resnets.%d", base, i);
        if (vae_resnet(work, x, block, x->channels, causal))
            return -1;
    }
    return 0;
}

static int vae_upsample(VaeWork *work, VaeVolume *x, const char *base)
{
    FH *f = work->f;
    VaeVolume packed = {0}, next = {0};
    const int channels = x->channels;
    if (vae_conv(work, x, &packed, base, 8 * channels, 3, 1, 0, 0))
        goto fail;
    vae_free(x);
    if (vae_alloc(f, &next, packed.frames * 2 - 1, packed.side * 2, channels))
        goto fail;
    for (int t = 0; t < next.frames; ++t) {
        if (vae_cancel(f))
            goto fail;
        /* Depth-to-space packs [channel, dt, dy, dx] and drops frame 0. */
        const int source_t = (t + 1) / 2;
        const int sub_t = (t + 1) % 2;
        for (int y = 0; y < next.side; ++y) {
            for (int col = 0; col < next.side; ++col) {
                const float *src = packed.data + vae_offset(&packed, source_t, y / 2, col / 2);
                float *dst = next.data + vae_offset(&next, t, y, col);
                const int sub = sub_t * 4 + (y % 2) * 2 + col % 2;
                for (int c = 0; c < channels; ++c)
                    dst[c] = src[c * 8 + sub];
            }
        }
    }
    vae_free(&packed);
    *x = next;
    return 0;

fail:
    vae_free(&packed);
    vae_free(&next);
    return -1;
}

static int vae_stats(FH *f, float *mean, float *std)
{
    const int channels = VAE_LATENT_CHANNELS;
    if (vae_shape(f, "vae.latents_mean", &channels, 1) ||
        vae_shape(f, "vae.latents_std", &channels, 1) ||
        fh_read(f, "vae.latents_mean", mean, channels) ||
        fh_read(f, "vae.latents_std", std, channels))
        return -1;
    for (int c = 0; c < channels; ++c)
        if (!isfinite(mean[c]) || !isfinite(std[c]) || std[c] <= 0.0f)
            return fh_fail(f, "invalid FlashHead VAE latent statistics at channel %d", c);
    return 0;
}

static int vae_patchify(FH *f, const float *rgb, VaeVolume *x)
{
    for (int t = 0; t < x->frames; ++t) {
        if (vae_cancel(f))
            return -1;
        for (int y = 0; y < x->side; ++y)
            for (int col = 0; col < x->side; ++col) {
                float *dst = x->data + vae_offset(x, t, y, col);
                for (int dx = 0; dx < VAE_PATCH; ++dx)
                    for (int dy = 0; dy < VAE_PATCH; ++dy) {
                        const size_t pixel = ((size_t)t * FH_SIDE + y * VAE_PATCH + dy) *
                            FH_SIDE + col * VAE_PATCH + dx;
                        /* The pinned model uses [channel, dx, dy]. */
                        for (int c = 0; c < 3; ++c)
                            dst[(c * VAE_PATCH + dx) * VAE_PATCH + dy] = rgb[pixel * 3 + c];
                    }
            }
    }
    return 0;
}

static int vae_unpatchify(FH *f, const VaeVolume *x, float *rgb)
{
    for (int t = 0; t < x->frames; ++t) {
        if (vae_cancel(f))
            return -1;
        for (int y = 0; y < x->side; ++y)
            for (int col = 0; col < x->side; ++col) {
                const float *src = x->data + vae_offset(x, t, y, col);
                for (int dx = 0; dx < VAE_PATCH; ++dx)
                    for (int dy = 0; dy < VAE_PATCH; ++dy) {
                        const size_t pixel = ((size_t)t * FH_SIDE + y * VAE_PATCH + dy) *
                            FH_SIDE + col * VAE_PATCH + dx;
                        for (int c = 0; c < 3; ++c)
                            rgb[pixel * 3 + c] = src[(c * VAE_PATCH + dx) * VAE_PATCH + dy];
                    }
            }
    }
    return 0;
}

static int encode(FH *f, const float *rgb, int frames, int repeats, float *latent)
{
    if (!rgb || !latent)
        return fh_fail(f, "invalid FlashHead VAE encoder input");

    VaeVolume x = {0};
    VaeWork work = {.f = f};
    float mean[VAE_LATENT_CHANNELS], std[VAE_LATENT_CHANNELS];
    int rc = -1;
    if (vae_stats(f, mean, std) ||
        vae_alloc(f, &x, frames, VAE_PATCH_SIDE, VAE_PATCH_CHANNELS) ||
        vae_patchify(f, rgb, &x) ||
        vae_next_conv(&work, &x, "vae.encoder.conv_in.conv", 128, 1, 1))
        goto done;

    for (int i = 0; i < 4; ++i) {
        char base[80], op[112];
        snprintf(base, sizeof(base), "vae.encoder.down_blocks.%d", i);
        if (vae_resnets(&work, &x, base, i == 0 ? 4 : 3, 1))
            goto done;
        if (i < 3) {
            snprintf(op, sizeof(op), "%s.downsamplers.0.conv", base);
            if (vae_next_conv(&work, &x, op, x.channels, 2, 1))
                goto done;
        }
        if (i < 2) {
            snprintf(op, sizeof(op), "%s.conv_out", base);
            if (vae_resnet(&work, &x, op, x.channels * 2, 1))
                goto done;
        }
    }
    if (vae_resnets(&work, &x, "vae.encoder.mid_block", 4, 1) ||
        vae_pixel_silu(f, &x, &x) ||
        vae_next_conv(&work, &x, "vae.encoder.conv_out.conv", VAE_LATENT_CHANNELS + 1, 1, 1))
        goto done;
    if (x.frames != (frames - 1) / 8 + 1 || x.side != VAE_LATENT_SIDE) {
        fh_fail(f, "incorrect FlashHead VAE encoder output dimensions");
        goto done;
    }

    const int rows = vae_rows(&x);
    /* The last channel supplies one log variance for all 128 means. */
    for (int row = 0; row < rows; ++row) {
        float *v = x.data + (size_t)row * x.channels + VAE_LATENT_CHANNELS;
        if (!isfinite(*v)) { fh_fail(f, "invalid VAE posterior variance"); goto done; }
        *v = expf(0.5f * fmaxf(-30.0f, fminf(20.0f, *v)));
    }
    /* Draw in upstream channel-first order, storing channels last. */
    for (int c = 0; c < VAE_LATENT_CHANNELS; ++c) {
        if (vae_cancel(f)) goto done;
        for (int t = 0; t < repeats; ++t) {
            for (int row = 0; row < rows; ++row) {
                const float *moments = x.data + (size_t)row * x.channels;
                float value = moments[c] + moments[VAE_LATENT_CHANNELS] * fh_posterior_noise(f);
                latent[((size_t)t * rows + row) * VAE_LATENT_CHANNELS + c] = (value - mean[c]) / std[c];
            }
        }
    }
    rc = 0;

done:
    vae_free(&x);
    fh_free(work.columns);
    fh_free(work.tile);
    return rc;
}

int fh_vae_encode(FH *f, const float *rgb, int frames, float *latent)
{
    if (frames != FH_FRAMES && frames != FH_HISTORY)
        return fh_fail(f, "invalid VAE frame count");
    return encode(f, rgb, frames, 1, latent);
}

int fh_vae_reference(FH *f, const float *portrait, float *latent)
{
    /* Every causal convolution replicates the initial frame at its left
       boundary. Identical inputs stay identical through all strides and
       per-voxel norms. Share moments only, never the posterior samples. */
    return encode(f, portrait, 1, (FH_FRAMES - 1) / 8 + 1, latent);
}

int fh_vae_decode(FH *f, const float *latent, float *rgb)
{
    if (!latent || !rgb)
        return fh_fail(f, "invalid FlashHead VAE decoder input");

    VaeVolume x = {0};
    VaeWork work = {.f = f, .decode_progress = 1};
    fh_progress(f, "VAE decode", 0, VAE_DECODE_STEPS);
    float mean[VAE_LATENT_CHANNELS], std[VAE_LATENT_CHANNELS];
    int rc = -1;
    if (vae_stats(f, mean, std) ||
        vae_alloc(f, &x, (FH_FRAMES - 1) / 8 + 1, VAE_LATENT_SIDE, VAE_LATENT_CHANNELS))
        goto done;
    const int rows = vae_rows(&x);
    for (int row = 0; row < rows; ++row) {
        const size_t offset = (size_t)row * VAE_LATENT_CHANNELS;
        for (int c = 0; c < VAE_LATENT_CHANNELS; ++c)
            x.data[offset + c] = latent[offset + c] * std[c] + mean[c];
    }
    if (vae_next_conv(&work, &x, "vae.decoder.conv_in.conv", 512, 1, 0) ||
        vae_resnets(&work, &x, "vae.decoder.mid_block", 4, 0))
        goto done;

    for (int i = 0; i < 4; ++i) {
        char base[80], op[112];
        snprintf(base, sizeof(base), "vae.decoder.up_blocks.%d", i);
        if (i >= 2) {
            snprintf(op, sizeof(op), "%s.conv_in", base);
            if (vae_resnet(&work, &x, op, x.channels / 2, 0))
                goto done;
        }
        if (i >= 1) {
            snprintf(op, sizeof(op), "%s.upsamplers.0.conv.conv", base);
            if (vae_upsample(&work, &x, op))
                goto done;
        }
        if (vae_resnets(&work, &x, base, i == 3 ? 4 : 3, 0))
            goto done;
    }
    if (vae_pixel_silu(f, &x, &x) ||
        vae_next_conv(&work, &x, "vae.decoder.conv_out.conv", VAE_PATCH_CHANNELS, 1, 0))
        goto done;
    if (x.frames != FH_FRAMES || x.side != VAE_PATCH_SIDE) {
        fh_fail(f, "incorrect FlashHead VAE decoder output dimensions");
        goto done;
    }
    rc = vae_unpatchify(f, &x, rgb);
    if (!rc) fh_progress(f, "VAE decode", VAE_DECODE_STEPS, VAE_DECODE_STEPS);

done:
    vae_free(&x);
    fh_free(work.columns);
    fh_free(work.tile);
    return rc;
}
