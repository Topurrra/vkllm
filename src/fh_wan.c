#include "fh_wan.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    WAN_SIDE = 512,
    WAN_LATENT_SIDE = 64,
    WAN_RGB = 3,
    WAN_Z = 16,
    WAN_DIM = 96,
    WAN_CACHE_MAX = 64,
    WAN_TILE_ROWS = 128,
};

typedef struct {
    float *data;
    size_t frame_stride;
    int frames, height, width, channels;
    int owned;
} WanVolume;

typedef struct {
    float *data;
    size_t capacity;
    int frames, height, width, channels;
    int seen, count;
} WanHistory;

typedef struct {
    FH *f;
    float *columns;
    size_t columns_capacity;
    WanHistory cache[WAN_CACHE_MAX];
    int cache_cursor;
} WanWork;

static const float wan_mean[WAN_Z] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f,
    -0.1745f, 0.9653f, -0.1517f, 1.5508f,
    0.4134f, -0.0715f, 0.5517f, -0.3632f,
    -0.1922f, -0.9497f, 0.2503f, -0.2921f,
};

static const float wan_std[WAN_Z] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f,
    1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

static size_t wan_voxels(const WanVolume *v)
{
    return (size_t)v->frames * v->height * v->width;
}

static size_t wan_frame_values(const WanVolume *v)
{
    return (size_t)v->height * v->width * v->channels;
}

static float *wan_frame(WanVolume *v, int t)
{
    return v->data + (size_t)t * v->frame_stride;
}

static const float *wan_frame_const(const WanVolume *v, int t)
{
    return v->data + (size_t)t * v->frame_stride;
}

static void wan_free_volume(WanVolume *v)
{
    if (v->owned)
        fh_free(v->data);
    *v = (WanVolume){0};
}

static int wan_alloc_volume(WanWork *w, WanVolume *v, int frames, int height,
                            int width, int channels)
{
    if (frames <= 0 || height <= 0 || width <= 0 || channels <= 0 ||
        (size_t)frames > SIZE_MAX / (size_t)height ||
        (size_t)frames * (size_t)height > SIZE_MAX / (size_t)width ||
        (size_t)frames * (size_t)height * (size_t)width > SIZE_MAX / (size_t)channels ||
        (size_t)frames * (size_t)height * (size_t)width * (size_t)channels > SIZE_MAX / sizeof(float))
        return fh_fail(w->f, "invalid Wan VAE activation dimensions");
    size_t n = (size_t)frames * height * width * channels;
    float *data = (float *)fh_alloc(w->f, n * sizeof(float));
    if (!data)
        return fh_fail(w->f, "could not allocate Wan VAE activation");
    *v = (WanVolume){data, (size_t)height * width * channels,
                     frames, height, width, channels, 1};
    return 0;
}

static WanVolume wan_view(const float *data, int frames, int height, int width,
                          int channels, size_t frame_stride)
{
    WanVolume v = {(float *)data, frame_stride, frames, height, width, channels, 0};
    return v;
}

static WanVolume wan_frame_view(WanVolume *v, int t)
{
    return wan_view(wan_frame(v, t), 1, v->height, v->width, v->channels, 0);
}

static int wan_replace(WanVolume *dst, WanVolume *src)
{
    wan_free_volume(dst);
    *dst = *src;
    *src = (WanVolume){0};
    return 0;
}

static int wan_copy_volume(WanWork *w, const WanVolume *src, WanVolume *dst)
{
    if (wan_alloc_volume(w, dst, src->frames, src->height, src->width, src->channels))
        return -1;
    size_t bytes = wan_frame_values(src) * sizeof(float);
    for (int t = 0; t < src->frames; ++t)
        memcpy(wan_frame(dst, t), wan_frame_const(src, t), bytes);
    return 0;
}

static int wan_reserve(WanWork *w, float **ptr, size_t *capacity, size_t count)
{
    if (count <= *capacity)
        return 0;
    if (count > SIZE_MAX / sizeof(float))
        return fh_fail(w->f, "Wan VAE scratch size overflow");
    float *next = (float *)fh_resize(w->f, *ptr, count * sizeof(float));
    if (!next)
        return fh_fail(w->f, "could not allocate Wan VAE convolution scratch");
    *ptr = next;
    *capacity = count;
    return 0;
}

static const FHTensor *wan_tensor(WanWork *w, const char *name, int ndim,
                                  const int *shape)
{
    const FHTensor *t = fh_tensor(w->f, name);
    if (!t || !t->data || t->ndim != ndim)
        return NULL;
    size_t n = 1;
    for (int i = 0; i < ndim; ++i) {
        if (t->shape[i] != shape[i] || n > SIZE_MAX / (size_t)shape[i])
            return NULL;
        n *= (size_t)shape[i];
    }
    return t->n == n ? t : NULL;
}

static int wan_conv_keys(WanWork *w, const char *base, char weight[192],
                         char bias[192], const int *shape, int rank)
{
    if (strlen(base) >= 96)
        return fh_fail(w->f, "Wan VAE convolution name too long");
    snprintf(weight, 192, "vae.%s.weight", base);
    snprintf(bias, 192, "vae.%s.bias", base);
    if (!wan_tensor(w, weight, rank, shape) || !wan_tensor(w, bias, 1, shape))
        return fh_fail(w->f, "invalid Wan VAE convolution %s", base);
    return 0;
}

static int wan_reserve_history(WanWork *w, WanHistory *h, int frames,
                               int height, int width, int channels)
{
    if (frames <= 0 || height <= 0 || width <= 0 || channels <= 0)
        return fh_fail(w->f, "invalid Wan VAE cache dimensions");
    size_t n = (size_t)frames * height * width * channels;
    if (n > SIZE_MAX / sizeof(float))
        return fh_fail(w->f, "Wan VAE cache size overflow");
    if (n > h->capacity) {
        float *next = (float *)fh_resize(w->f, h->data, n * sizeof(float));
        if (!next)
            return fh_fail(w->f, "could not allocate Wan VAE causal cache");
        h->data = next;
        h->capacity = n;
    }
    h->height = height;
    h->width = width;
    h->channels = channels;
    return 0;
}

static int wan_history_store(WanWork *w, WanHistory *h, const WanVolume *src)
{
    int keep = src->frames < 2 ? src->frames : 2;
    int prepend = src->frames < 2 && h->frames > 0;
    if (wan_reserve_history(w, h, keep + prepend, src->height, src->width, src->channels))
        return -1;
    size_t frame_bytes = wan_frame_values(src) * sizeof(float);
    if (prepend && h->frames > 1) {
        const float *last = h->data + (size_t)(h->frames - 1) * frame_bytes / sizeof(float);
        memcpy(h->data, last, frame_bytes);
    }
    int start = src->frames - keep;
    for (int i = 0; i < keep; ++i)
        memcpy(h->data + (size_t)(prepend + i) * frame_bytes / sizeof(float),
               wan_frame_const(src, start + i), frame_bytes);
    h->frames = keep + prepend;
    h->seen = 1;
    return 0;
}

static WanHistory *wan_next_cache(WanWork *w)
{
    if (w->cache_cursor >= WAN_CACHE_MAX) {
        fh_fail(w->f, "Wan VAE graph exceeded its causal cache limit");
        return NULL;
    }
    return &w->cache[w->cache_cursor++];
}

static int wan_conv3d_causal(WanWork *w, const WanVolume *src, WanVolume *dst,
                             const char *base, int out_channels, int kt, int kh,
                             int kw, WanHistory *history, int update_history)
{
    int shape[] = {out_channels,src->channels,kt,kh,kw};
    char weight[192], bias[192];
    if (wan_conv_keys(w,base,weight,bias,shape,5))
        return -1;
    int oh = src->height;
    int ow = src->width;
    int ot = src->frames;
    if (wan_alloc_volume(w, dst, ot, oh, ow, out_channels))
        return -1;
    int in = src->channels * kt * kh * kw;
    size_t total = (size_t)ot * oh * ow;
    /* No virtual frames are materialized on the host. The shared Vulkan
       staging path adds the history and leading zeros per temporal slab. */
    if ((kt != 1 && kt != 3) || (kh != 1 && kh != 3) || kw != kh ||
        src->channels > 384 || (ot > 1 && src->frame_stride != wan_frame_values(src)))
        return fh_fail(w->f, "unsupported Wan convolution layout");
    const Conv3D d = {
            .frames=ot, .height=oh, .width=ow, .in_channels=src->channels,
            .out_channels=out_channels, .kernel=kt, .stride=1,
            .pad_front=kt-1, .pad_top=kh/2, .pad_left=kw/2,
            .out_frames=ot, .out_height=oh, .out_width=ow, .zero_time=1,
            .history_frames=history ? history->frames : 0,
            .history=history ? history->data : NULL
    };
    if (kt == kh) {
        int rc = fh_conv3d(w->f, dst->data, src->data, weight, bias, &d);
        if (rc < 0) return -1;
        if (!rc)
            return update_history && history ? wan_history_store(w, history, src) : 0;
        if (kt == 1 && !history)
            return fh_linear(w->f, dst->data, src->data, weight, bias,
                             (int)total, src->channels, out_channels);
    }
    for (size_t first = 0; first < total; first += WAN_TILE_ROWS) {
        if (fh_cancelled(w->f))
            return fh_fail(w->f, "Wan VAE cancelled during convolution");
        int rows = (int)((total - first) < WAN_TILE_ROWS ? total - first : WAN_TILE_ROWS);
        if (wan_reserve(w, &w->columns, &w->columns_capacity, (size_t)rows * in))
            return -1;
        float *col = w->columns;
        for (int r = 0; r < rows; ++r) {
            size_t pos = first + (size_t)r;
            int t = (int)(pos / ((size_t)oh * ow));
            int rem = (int)(pos % ((size_t)oh * ow));
            int y = rem / ow, x = rem % ow;
            static const float zeros[384] = {0};
            const float *neighbors[27];
            int n = 0;
            for (int dt = 0; dt < kt; ++dt) {
                const float *plane = conv3d_plane(&d, src->data, t + dt - (kt - 1));
                for (int dy = 0; dy < kh; ++dy) {
                    int yy = y + dy - kh / 2;
                    for (int dx = 0; dx < kw; ++dx) {
                        int xx = x + dx - kw / 2;
                        neighbors[n++] = !plane || yy<0 || yy>=oh || xx<0 || xx>=ow ?
                            zeros : plane + ((size_t)yy*ow + xx)*src->channels;
                    }
                }
            }
            for (int c = 0; c < src->channels; ++c)
                for (int k = 0; k < n; ++k) *col++ = neighbors[k][c];
        }
        if (fh_linear(w->f, dst->data + first * out_channels, w->columns,
                      weight, bias, rows, in, out_channels))
            return -1;
    }
    if (update_history && history && wan_history_store(w, history, src))
        return -1;
    return 0;
}

static int wan_run_causal_conv(WanWork *w, WanVolume *x, const char *base,
                               int out_channels, int kernel, int cached)
{
    WanHistory *history = cached ? wan_next_cache(w) : NULL;
    if (cached && !history)
        return -1;
    WanVolume next = {0};
    if (wan_conv3d_causal(w, x, &next, base, out_channels,
                          kernel, kernel, kernel, history, cached)) {
        wan_free_volume(&next);
        return -1;
    }
    wan_replace(x, &next);
    return 0;
}

static float wan_spatial_value(const WanVolume *src, int t, int y, int x, int c)
{
    if (y < 0 || y >= src->height || x < 0 || x >= src->width)
        return 0.0f;
    return wan_frame_const(src, t)[((size_t)y * src->width + x) * src->channels + c];
}

static int wan_conv2d(WanWork *w, const WanVolume *src, WanVolume *dst,
                      const char *base, int out_channels, int kernel,
                      int stride, int pad_top, int pad_left,
                      int pad_bottom, int pad_right)
{
    int oh_n = src->height + pad_top + pad_bottom - kernel;
    int ow_n = src->width + pad_left + pad_right - kernel;
    if (oh_n < 0 || ow_n < 0 || stride <= 0)
        return fh_fail(w->f, "invalid Wan VAE 2D convolution geometry");
    int oh = oh_n / stride + 1;
    int ow = ow_n / stride + 1;
    int shape[] = {out_channels,src->channels,kernel,kernel};
    char weight[192], bias[192];
    if (wan_conv_keys(w,base,weight,bias,shape,4))
        return -1;
    if (wan_alloc_volume(w, dst, src->frames, oh, ow, out_channels))
        return -1;
    int in = src->channels * kernel * kernel;
    size_t total = (size_t)src->frames * oh * ow;
    for (size_t first = 0; first < total; first += WAN_TILE_ROWS) {
        if (fh_cancelled(w->f))
            return fh_fail(w->f, "Wan VAE cancelled during 2D convolution");
        int rows = (int)((total - first) < WAN_TILE_ROWS ? total - first : WAN_TILE_ROWS);
        if (wan_reserve(w, &w->columns, &w->columns_capacity, (size_t)rows * in))
            return -1;
        float *col = w->columns;
        for (int r = 0; r < rows; ++r) {
            size_t pos = first + (size_t)r;
            int t = (int)(pos / ((size_t)oh * ow));
            int rem = (int)(pos % ((size_t)oh * ow));
            int y0 = (rem / ow) * stride - pad_top;
            int x0 = (rem % ow) * stride - pad_left;
            for (int c = 0; c < src->channels; ++c)
                for (int dy = 0; dy < kernel; ++dy)
                    for (int dx = 0; dx < kernel; ++dx)
                        *col++ = wan_spatial_value(src, t, y0 + dy, x0 + dx, c);
        }
        if (fh_linear(w->f, dst->data + first * out_channels, w->columns,
                      weight, bias, rows, in, out_channels))
            return -1;
    }
    return 0;
}

static int wan_spatial_upsample(WanWork *w, WanVolume *x, const char *base,
                                int out_channels)
{
    WanVolume up = {0}, conv = {0};
    if (wan_alloc_volume(w, &up, x->frames, x->height * 2, x->width * 2, x->channels))
        return -1;
    for (int t = 0; t < x->frames; ++t) {
        const float *in = wan_frame_const(x, t);
        float *out = wan_frame(&up, t);
        for (int y = 0; y < up.height; ++y)
            for (int xx = 0; xx < up.width; ++xx) {
                const float *pixel = in + ((size_t)(y / 2) * x->width + xx / 2) * x->channels;
                memcpy(out + ((size_t)y * up.width + xx) * x->channels,
                       pixel, (size_t)x->channels * sizeof(float));
            }
    }
    if (wan_conv2d(w, &up, &conv, base, out_channels, 3, 1, 1, 1, 1, 1)) {
        wan_free_volume(&up);
        wan_free_volume(&conv);
        return -1;
    }
    wan_free_volume(&up);
    wan_replace(x, &conv);
    return 0;
}

static int wan_spatial_downsample(WanWork *w, WanVolume *x, const char *base,
                                  int channels)
{
    WanVolume next = {0};
    /* Upstream ZeroPad2d((0, 1, 0, 1)) pads only the right and bottom edges. */
    if (wan_conv2d(w, x, &next, base, channels, 3, 2, 0, 0, 1, 1)) {
        wan_free_volume(&next);
        return -1;
    }
    wan_replace(x, &next);
    return 0;
}

static int wan_norm(WanWork *w, WanVolume *x, const char *base,
                    const char *suffix, int expected_ndim, int apply_silu)
{
    char name[192];
    snprintf(name, sizeof(name), "vae.%s.%s", base, suffix);
    return fh_wan_normalize(w->f, x->data, wan_voxels(x), x->channels,
                            name, expected_ndim, apply_silu);
}

static int wan_add_skip(WanWork *w, WanVolume *x, const WanVolume *skip)
{
    if (x->frames != skip->frames || x->height != skip->height ||
        x->width != skip->width || x->channels != skip->channels)
        return fh_fail(w->f, "Wan VAE residual dimensions do not match");
    size_t n = wan_voxels(x) * x->channels;
    for (size_t i = 0; i < n; ++i)
        x->data[i] += skip->data[i];
    return 0;
}

static int wan_resnet(WanWork *w, WanVolume *x, const char *base,
                      int in_channels, int out_channels)
{
    WanVolume skip = {0};
    if (in_channels != out_channels) {
        char name[96];
        snprintf(name, sizeof(name), "%s.shortcut", base);
        if (wan_conv3d_causal(w, x, &skip, name, out_channels, 1, 1, 1, NULL, 0)) {
            wan_free_volume(&skip);
            return -1;
        }
    } else if (wan_copy_volume(w, x, &skip)) {
        return -1;
    }

    char name[96];
    snprintf(name, sizeof(name), "%s.residual.0", base);
    if (wan_norm(w, x, name, "gamma", 4, 1))
        goto error;
    snprintf(name, sizeof(name), "%s.residual.2", base);
    if (wan_run_causal_conv(w, x, name, out_channels, 3, 1))
        goto error;
    snprintf(name, sizeof(name), "%s.residual.3", base);
    if (wan_norm(w, x, name, "gamma", 4, 1))
        goto error;
    snprintf(name, sizeof(name), "%s.residual.6", base);
    if (wan_run_causal_conv(w, x, name, out_channels, 3, 1))
        goto error;
    if (wan_add_skip(w, x, &skip))
        goto error;
    wan_free_volume(&skip);
    return 0;

error:
    wan_free_volume(&skip);
    return -1;
}

static int wan_temporal_downsample_step(WanWork *w, WanVolume *x,
                                        const char *base, int channels,
                                        int *emitted)
{
    WanHistory *history = wan_next_cache(w);
    if (!history)
        return -1;
    *emitted = 0;
    if (history->count == 0) {
        if (wan_history_store(w, history, x))
            return -1;
        history->count = 1;
        *emitted = 1;
        return 0;
    }

    int produce = (history->count % 2) == 0;
    WanVolume next = {0};
    if (produce) {
        if (history->frames != 2 || history->height != x->height ||
            history->width != x->width || history->channels != channels)
            return fh_fail(w->f, "invalid Wan temporal downsample cache");
        /* With two valid history frames this is the same 3x1x1 causal
           convolution. Stride controls which frames reach it. */
        if (wan_conv3d_causal(w, x, &next, base, channels, 3, 1, 1, history, 0)) {
            wan_free_volume(&next);
            return -1;
        }
    }

    if (wan_history_store(w, history, x)) {
        wan_free_volume(&next);
        return -1;
    }
    ++history->count;
    if (produce) {
        wan_replace(x, &next);
        *emitted = 1;
    } else {
        wan_free_volume(x);
    }
    return 0;
}

static int wan_attention(WanWork *w, WanVolume *x, const char *base)
{
    char name[192];
    snprintf(name, sizeof(name), "vae.%s", base);
    if (fh_wan_attention(w->f, x->data, x->frames, x->height,
                         x->channels, name))
        return -1;
    return 0;
}

static int wan_encoder_frame(WanWork *w, WanVolume *x, float *latent,
                             int *latent_frame)
{
    int emitted = 0;
    w->cache_cursor = 0;
    if (wan_run_causal_conv(w, x, "encoder.conv1", WAN_DIM, 3, 1))
        goto error;

    if (wan_resnet(w, x, "encoder.downsamples.0", WAN_DIM, WAN_DIM) ||
        wan_resnet(w, x, "encoder.downsamples.1", WAN_DIM, WAN_DIM) ||
        wan_spatial_downsample(w, x, "encoder.downsamples.2.resample.1", WAN_DIM))
        goto error;

    if (wan_resnet(w, x, "encoder.downsamples.3", WAN_DIM, 2 * WAN_DIM) ||
        wan_resnet(w, x, "encoder.downsamples.4", 2 * WAN_DIM, 2 * WAN_DIM) ||
        wan_spatial_downsample(w, x, "encoder.downsamples.5.resample.1", 2 * WAN_DIM) ||
        wan_temporal_downsample_step(w, x, "encoder.downsamples.5.time_conv",
                                     2 * WAN_DIM, &emitted))
        goto error;
    if (!emitted)
        return 0;

    if (wan_resnet(w, x, "encoder.downsamples.6", 2 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, x, "encoder.downsamples.7", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_spatial_downsample(w, x, "encoder.downsamples.8.resample.1", 4 * WAN_DIM) ||
        wan_temporal_downsample_step(w, x, "encoder.downsamples.8.time_conv",
                                     4 * WAN_DIM, &emitted))
        goto error;
    if (!emitted)
        return 0;

    if (wan_resnet(w, x, "encoder.downsamples.9", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, x, "encoder.downsamples.10", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, x, "encoder.middle.0", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_attention(w, x, "encoder.middle.1") ||
        wan_resnet(w, x, "encoder.middle.2", 4 * WAN_DIM, 4 * WAN_DIM))
        goto error;

    if (wan_norm(w, x, "encoder.head.0", "gamma", 4, 1) ||
        wan_run_causal_conv(w, x, "encoder.head.2", 2 * WAN_Z, 3, 1) ||
        wan_run_causal_conv(w, x, "conv1", 2 * WAN_Z, 1, 0))
        goto error;

    if (x->frames != 1 || x->height != WAN_LATENT_SIDE ||
        x->width != WAN_LATENT_SIDE || x->channels != 2 * WAN_Z) {
        fh_fail(w->f, "Wan encoder produced unexpected latent dimensions");
        goto error;
    }
    for (int p = 0; p < WAN_LATENT_SIDE * WAN_LATENT_SIDE; ++p) {
        const float *moments = x->data + (size_t)p * 2 * WAN_Z;
        float *dst = latent + ((size_t)(*latent_frame) * WAN_LATENT_SIDE * WAN_LATENT_SIDE + p) * WAN_Z;
        for (int c = 0; c < WAN_Z; ++c) {
            float inv_std = 1.0f / wan_std[c];
            dst[c] = (moments[c] - wan_mean[c]) * inv_std;
        }
    }
    ++*latent_frame;
    wan_free_volume(x);
    return 1;

error:
    wan_free_volume(x);
    return -1;
}

static void wan_work_free(WanWork *w)
{
    for (int i = 0; i < WAN_CACHE_MAX; ++i)
        fh_free(w->cache[i].data);
    fh_free(w->columns);
    w->columns = NULL;
}

static int wan_encode_impl(FH *f, const float *rgb, int frames, int repeated,
                           float *latent)
{
    if (!rgb || !latent || frames < 1 || frames > FH_FRAMES ||
        ((frames - 1) % 4) != 0)
        return fh_fail(f, "invalid Wan VAE encoder input");
    WanWork work = {.f = f};
    int latent_frame = 0;
    int rc = -1;
    size_t one_frame = (size_t)WAN_SIDE * WAN_SIDE * WAN_RGB;
    fh_progress(f, "Wan VAE encode", 0, frames);
    for (int frame = 0; frame < frames; ++frame) {
        if (fh_cancelled(f)) {
            fh_fail(f, "Wan VAE encode cancelled");
            goto done;
        }
        const float *source = repeated ? rgb : rgb + (size_t)frame * one_frame;
        WanVolume x = wan_view(source, 1, WAN_SIDE, WAN_SIDE, WAN_RGB, 0);
        int emitted = wan_encoder_frame(&work, &x, latent, &latent_frame);
        if (emitted < 0)
            goto done;
        fh_progress(f, "Wan VAE encode", frame + 1, frames);
    }
    if (latent_frame != (frames - 1) / 4 + 1) {
        fh_fail(f, "Wan encoder emitted an unexpected latent frame count");
        goto done;
    }
    rc = 0;

done:
    wan_work_free(&work);
    return rc;
}

int fh_wan_encode(FH *f, const float *rgb, int frames, float *latent)
{
    return wan_encode_impl(f, rgb, frames, 0, latent);
}

int fh_wan_reference(FH *f, const float *portrait, float *latent)
{
    return wan_encode_impl(f, portrait, FH_FRAMES, 1, latent);
}

static int wan_upsample3d(WanWork *w, WanVolume *x, const char *base,
                          int channels)
{
    WanHistory *history = wan_next_cache(w);
    if (!history)
        return -1;
    int bypass = !history->seen;
    if (bypass) {
        history->seen = 1;
    } else {
        char time_conv[96];
        snprintf(time_conv, sizeof(time_conv), "%s.time_conv", base);
        WanVolume projected = {0};
        /* The first frame bypassed time_conv entirely. The first computed
           frame therefore sees two zeros. Every later step retains both
           preceding inputs even when visiting one frame at a time. */
        if (wan_conv3d_causal(w, x, &projected, time_conv, 2 * channels,
                              3, 1, 1, history, 1)) {
            wan_free_volume(&projected);
            return -1;
        }
        WanVolume interleaved = {0};
        if (wan_alloc_volume(w, &interleaved, 2 * projected.frames,
                             projected.height, projected.width, channels)) {
            wan_free_volume(&projected);
            return -1;
        }
        size_t pixels = (size_t)projected.height * projected.width;
        for (int t = 0; t < projected.frames; ++t) {
            const float *from = wan_frame_const(&projected, t);
            float *first = wan_frame(&interleaved, 2 * t);
            float *second = wan_frame(&interleaved, 2 * t + 1);
            for (size_t p = 0; p < pixels; ++p) {
                memcpy(first + p * channels, from + p * (2 * channels),
                       (size_t)channels * sizeof(float));
                memcpy(second + p * channels, from + p * (2 * channels) + channels,
                       (size_t)channels * sizeof(float));
            }
        }
        wan_free_volume(&projected);
        wan_replace(x, &interleaved);
    }

    char spatial_conv[96];
    snprintf(spatial_conv, sizeof(spatial_conv), "%s.resample.1", base);
    return wan_spatial_upsample(w, x, spatial_conv, channels / 2);
}

static int wan_upsample2d(WanWork *w, WanVolume *x, const char *base,
                          int channels)
{
    char spatial_conv[96];
    snprintf(spatial_conv, sizeof(spatial_conv), "%s.resample.1", base);
    return wan_spatial_upsample(w, x, spatial_conv, channels / 2);
}

static int wan_decoder_frame(WanWork *w, const float *latent, float *rgb,
                             int *output_frame)
{
    WanVolume x = {0};
    if (wan_alloc_volume(w, &x, 1, WAN_LATENT_SIDE, WAN_LATENT_SIDE, WAN_Z))
        return -1;
    for (int p = 0; p < WAN_LATENT_SIDE * WAN_LATENT_SIDE; ++p)
        for (int c = 0; c < WAN_Z; ++c) {
            float inv_std = 1.0f / wan_std[c];
            x.data[(size_t)p * WAN_Z + c] =
                latent[(size_t)p * WAN_Z + c] / inv_std + wan_mean[c];
        }

    w->cache_cursor = 0;
    if (wan_run_causal_conv(w, &x, "conv2", WAN_Z, 1, 0) ||
        wan_run_causal_conv(w, &x, "decoder.conv1", 4 * WAN_DIM, 3, 1) ||
        wan_resnet(w, &x, "decoder.middle.0", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_attention(w, &x, "decoder.middle.1") ||
        wan_resnet(w, &x, "decoder.middle.2", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, &x, "decoder.upsamples.0", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, &x, "decoder.upsamples.1", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_resnet(w, &x, "decoder.upsamples.2", 4 * WAN_DIM, 4 * WAN_DIM) ||
        wan_upsample3d(w, &x, "decoder.upsamples.3", 4 * WAN_DIM))
        goto error;

    int group1_cursor = w->cache_cursor;
    int group1_count = x.frames;
    for (int i = 0; i < group1_count; ++i) {
        WanVolume a = wan_frame_view(&x, i);
        w->cache_cursor = group1_cursor;
        if (wan_resnet(w, &a, "decoder.upsamples.4", 2 * WAN_DIM, 4 * WAN_DIM) ||
            wan_resnet(w, &a, "decoder.upsamples.5", 4 * WAN_DIM, 4 * WAN_DIM) ||
            wan_resnet(w, &a, "decoder.upsamples.6", 4 * WAN_DIM, 4 * WAN_DIM) ||
            wan_upsample3d(w, &a, "decoder.upsamples.7", 4 * WAN_DIM)) {
            wan_free_volume(&a);
            goto error;
        }
        int group2_cursor = w->cache_cursor;
        int group2_count = a.frames;
        for (int j = 0; j < group2_count; ++j) {
            WanVolume b = wan_frame_view(&a, j);
            w->cache_cursor = group2_cursor;
            if (wan_resnet(w, &b, "decoder.upsamples.8", 2 * WAN_DIM, 2 * WAN_DIM) ||
                wan_resnet(w, &b, "decoder.upsamples.9", 2 * WAN_DIM, 2 * WAN_DIM) ||
                wan_resnet(w, &b, "decoder.upsamples.10", 2 * WAN_DIM, 2 * WAN_DIM) ||
                wan_upsample2d(w, &b, "decoder.upsamples.11", 2 * WAN_DIM) ||
                wan_resnet(w, &b, "decoder.upsamples.12", WAN_DIM, WAN_DIM) ||
                wan_resnet(w, &b, "decoder.upsamples.13", WAN_DIM, WAN_DIM) ||
                wan_resnet(w, &b, "decoder.upsamples.14", WAN_DIM, WAN_DIM) ||
                wan_norm(w, &b, "decoder.head.0", "gamma", 4, 1) ||
                wan_run_causal_conv(w, &b, "decoder.head.2", WAN_RGB, 3, 1)) {
                wan_free_volume(&b);
                wan_free_volume(&a);
                goto error;
            }
            if (b.frames != 1 || b.height != WAN_SIDE || b.width != WAN_SIDE ||
                b.channels != WAN_RGB || *output_frame >= FH_FRAMES) {
                fh_fail(w->f, "Wan decoder produced unexpected RGB dimensions");
                wan_free_volume(&b);
                wan_free_volume(&a);
                goto error;
            }
            float *out = rgb + (size_t)(*output_frame) * WAN_SIDE * WAN_SIDE * WAN_RGB;
            size_t n = (size_t)WAN_SIDE * WAN_SIDE * WAN_RGB;
            for (size_t q = 0; q < n; ++q) {
                if (!isfinite(b.data[q])) {
                    fh_fail(w->f, "nonfinite Wan decoder output");
                    wan_free_volume(&b);
                    wan_free_volume(&a);
                    goto error;
                }
                out[q] = fmaxf(-1.0f, fminf(1.0f, b.data[q]));
            }
            ++*output_frame;
            wan_free_volume(&b);
        }
        wan_free_volume(&a);
    }
    wan_free_volume(&x);
    return 0;

error:
    wan_free_volume(&x);
    return -1;
}

int fh_wan_decode(FH *f, const float *latent, float *rgb)
{
    if (!latent || !rgb)
        return fh_fail(f, "invalid Wan VAE decoder input");
    WanWork work = {.f = f};
    int latent_frames = (FH_FRAMES - 1) / 4 + 1;
    int output_frame = 0;
    int rc = -1;
    const size_t frame_values = (size_t)WAN_LATENT_SIDE * WAN_LATENT_SIDE * WAN_Z;
    fh_progress(f, "Wan VAE decode", 0, latent_frames);
    for (int t = 0; t < latent_frames; ++t) {
        if (fh_cancelled(f)) {
            fh_fail(f, "Wan VAE decode cancelled");
            goto done;
        }
        if (wan_decoder_frame(&work, latent + (size_t)t * frame_values,
                              rgb, &output_frame))
            goto done;
        fh_progress(f, "Wan VAE decode", t + 1, latent_frames);
    }
    if (output_frame != FH_FRAMES) {
        fh_fail(f, "Wan decoder emitted an unexpected frame count");
        goto done;
    }
    rc = 0;

done:
    wan_work_free(&work);
    return rc;
}
