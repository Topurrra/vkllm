#include "flashhead.h"
#include "platform.h"

#include <math.h>

enum { COLOR_PIXELS = FH_SIDE * FH_SIDE };

static const float lab_epsilon = 0.008856f;
static const float lab_kappa = 903.3f;

typedef struct {
    float mean[3], deviation[3];
} ColorStats;

typedef enum {
    COLOR_OK,
    COLOR_NONFINITE_INPUT,
    COLOR_NONFINITE_OUTPUT,
} ColorStatus;

typedef struct {
    float *rgb;
    ColorStats portrait;
    ColorStatus status[FH_FRAMES];
} ColorJob;

static float color_linearize(float normalized)
{
    const float srgb = (normalized + 1.0f) * 0.5f;
    if (srgb > 0.04045f)
        return powf((srgb + 0.055f) / 1.055f, 2.4f);
    return srgb / 12.92f;
}

static float color_lab_curve(float xyz)
{
    xyz = fminf(1.0f, fmaxf(1e-8f, xyz));
    if (xyz > lab_epsilon)
        return powf(xyz, 1.0f / 3.0f);
    return (lab_kappa * xyz + 16.0f) / 116.0f;
}

static void color_rgb_to_lab(const float rgb[3], float lab[3])
{
    const float r = color_linearize(rgb[0]);
    const float g = color_linearize(rgb[1]);
    const float b = color_linearize(rgb[2]);
    const float x = color_lab_curve((0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f);
    const float y = color_lab_curve(0.2126729f * r + 0.7151522f * g + 0.0721750f * b);
    const float z = color_lab_curve((0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f);
    lab[0] = 116.0f * y - 16.0f;
    lab[1] = 500.0f * (x - y);
    lab[2] = 200.0f * (y - z);
}

static float color_xyz_curve(float component)
{
    const float cube = component * component * component;
    if (cube > lab_epsilon)
        return cube;
    return (116.0f * component - 16.0f) / lab_kappa;
}

static int color_lab_to_rgb(const float lab[3], float rgb[3])
{
    const float fy = (lab[0] + 16.0f) / 116.0f;
    const float fx = lab[1] / 500.0f + fy;
    const float fz = fy - lab[2] / 200.0f;
    const float x = 0.95047f * color_xyz_curve(fx);
    const float y = lab[0] > lab_kappa * lab_epsilon
        ? fy * fy * fy : lab[0] / lab_kappa;
    const float z = 1.08883f * color_xyz_curve(fz);
    const float linear[3] = {
        3.2404542f * x - 1.5371385f * y - 0.4985314f * z,
        -0.9692660f * x + 1.8760108f * y + 0.0415560f * z,
        0.0556434f * x - 0.2040259f * y + 1.0572252f * z,
    };
    for (int c = 0; c < 3; ++c) {
        const float srgb = linear[c] > 0.0031308f
            ? 1.055f * powf(linear[c], 1.0f / 2.4f) - 0.055f
            : 12.92f * linear[c];
        if (!isfinite(srgb))
            return -1;
        rgb[c] = 2.0f * fminf(1.0f, fmaxf(0.0f, srgb)) - 1.0f;
    }
    return 0;
}

/* When lab is supplied, retain the converted pixels in the caller's frame.
   The online population variance remains well conditioned for flat colors. */
static int color_measure(const float *rgb, float *lab, ColorStats *stats)
{
    double mean[3] = {0}, m2[3] = {0};
    for (int i = 0; i < COLOR_PIXELS; ++i) {
        const float *pixel = rgb + (size_t)i * 3;
        if (!isfinite(pixel[0]) || !isfinite(pixel[1]) || !isfinite(pixel[2]))
            return -1;
        float sample[3];
        color_rgb_to_lab(pixel, sample);
        const double inv_count = 1.0 / (i + 1);
        for (int c = 0; c < 3; ++c) {
            const double delta = sample[c] - mean[c];
            mean[c] += delta * inv_count;
            m2[c] += delta * (sample[c] - mean[c]);
            if (lab)
                lab[(size_t)i * 3 + c] = sample[c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        stats->mean[c] = (float)mean[c];
        stats->deviation[c] = (float)sqrt(m2[c] / COLOR_PIXELS);
    }
    return 0;
}

static void color_frame(void *context, int task, int thread)
{
    (void)thread;
    ColorJob *job = context;
    float *frame = job->rgb + (size_t)task * COLOR_PIXELS * 3;
    ColorStats source;
    if (color_measure(frame, frame, &source)) {
        job->status[task] = COLOR_NONFINITE_INPUT;
        return;
    }
    float scale[3];
    for (int c = 0; c < 3; ++c) {
        const float deviation = source.deviation[c] < 1e-8f ? 1.0f : source.deviation[c];
        scale[c] = job->portrait.deviation[c] / deviation;
    }
    for (int i = 0; i < COLOR_PIXELS; ++i) {
        float *pixel = frame + (size_t)i * 3;
        float lab[3];
        for (int c = 0; c < 3; ++c)
            lab[c] = (pixel[c] - source.mean[c]) * scale[c] + job->portrait.mean[c];
        if (color_lab_to_rgb(lab, pixel)) {
            job->status[task] = COLOR_NONFINITE_OUTPUT;
            return;
        }
    }
}

int fh_color(FH *f, float *rgb, const float *portrait)
{
    if (!rgb || !portrait)
        return fh_fail(f, "missing FlashHead color transfer input");
    if (fh_cancelled(f))
        return fh_fail(f, "FlashHead color transfer cancelled");

    ColorJob job = {.rgb = rgb};
    if (color_measure(portrait, NULL, &job.portrait))
        return fh_fail(f, "non-finite FlashHead color transfer reference");
    pool_run(color_frame, &job, FH_FRAMES);
    if (fh_cancelled(f))
        return fh_fail(f, "FlashHead color transfer cancelled");
    for (int i = 0; i < FH_FRAMES; ++i) {
        if (job.status[i] == COLOR_NONFINITE_INPUT)
            return fh_fail(f, "non-finite FlashHead color transfer input in frame %d", i);
        if (job.status[i] == COLOR_NONFINITE_OUTPUT)
            return fh_fail(f, "non-finite FlashHead color transfer output in frame %d", i);
    }
    return 0;
}
