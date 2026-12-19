#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "fh_media.h"
#include "media_pcm.h"
#include "platform.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#define STBI_NO_STDIO
#include "third_party/stb_image.h"

enum {
    AUDIO_SECONDS = 35,
    SAMPLES_PER_FRAME = FH_RATE / FH_FPS,
    FILTER_RADIUS = 32,
    FILTER_TAPS = 2 * FILTER_RADIUS,
    PORTRAIT_BYTES = 12 * 1024 * 1024,
    PORTRAIT_PIXELS = 16 * 1000 * 1000,
    AVI_VIDEO_BYTES = FH_SIDE * FH_SIDE * 3,
    AVI_AUDIO_BYTES = SAMPLES_PER_FRAME * 2,
    AVI_FRAME_BYTES = 8 + AVI_VIDEO_BYTES + 8 + AVI_AUDIO_BYTES
};

static long long media_tell(FILE *file) {
#ifdef _WIN32
    return _ftelli64(file);
#else
    return (long long)ftello(file);
#endif
}

int fh_pcm_info(const unsigned char *data,size_t length,int *rate,int *channels,int *samples,size_t *offset) {
    MediaPcmWave wav;
    if (!rate || !channels || !samples || !offset ||
        media_pcm_wave_info(data, length, 48000, AUDIO_SECONDS, &wav)) return -1;
    *rate=wav.rate; *channels=wav.channels; *samples=wav.samples; *offset=(size_t)wav.data_offset;
    return 0;
}

static int media_wave_read(FILE *file, const MediaPcmWave *wav, float *samples) {
    uint8_t packed[4096];
    const int align = 2 * wav->channels;
    const int step = (int)sizeof packed / align;
    for (int start = 0; start < wav->samples; start += step) {
        int count = wav->samples - start;
        if (count > step) count = step;
        if (fread(packed, (size_t)align, (size_t)count, file) != (size_t)count) return -1;
        media_pcm_mono(packed, wav->channels, count, samples + start);
    }
    return 0;
}

static int media_resample(FH *f, float *out, int count, const float *in, const MediaPcmWave *wav) {
    /* Rational polyphase sinc with a Blackman window and anti-alias cutoff. */
    const double pi = 3.14159265358979323846;
    const double cutoff = 0.94 * fmin(1.0, (double)FH_RATE / wav->rate);
    const int gcd = media_pcm_rate_gcd(FH_RATE, wav->rate);
    const int phases = FH_RATE / gcd;
    float *table = malloc((size_t)phases * FILTER_TAPS * sizeof(float));
    if (!table) return fh_fail(f, "could not allocate the FlashHead WAV resampler");

    for (int i = 0; i < phases; ++i) {
        float *filter = table + (size_t)i * FILTER_TAPS;
        double fraction = (double)i / phases, gain = 0.0;
        for (int j = 0; j < FILTER_TAPS; ++j) {
            double x = j - FILTER_RADIUS + 1 - fraction;
            double a = pi * x / FILTER_RADIUS;
            double window = 0.42 + 0.5 * cos(a) + 0.08 * cos(2.0 * a);
            double sinc = x == 0.0 ? cutoff : sin(pi * x * cutoff) / (pi * x);
            filter[j] = (float)(window * sinc);
            gain += filter[j];
        }
        for (int j = 0; j < FILTER_TAPS; ++j) filter[j] = (float)(filter[j] / gain);
    }

    for (int i = 0; i < count; ++i) {
        int64_t position = (int64_t)i * wav->rate;
        int start = (int)(position / FH_RATE) - FILTER_RADIUS + 1;
        size_t phase = (size_t)(position % FH_RATE) / (size_t)gcd;
        const float *filter = table + phase * FILTER_TAPS;
        float sample = 0.0f;
        if (start >= 0 && start + FILTER_TAPS <= wav->samples) {
            for (int j = 0; j < FILTER_TAPS; ++j) sample += in[start + j] * filter[j];
        } else {
            for (int j = 0; j < FILTER_TAPS; ++j) {
                int tap = start + j;
                if (tap < 0) tap = 0;
                if (tap >= wav->samples) tap = wav->samples - 1;
                sample += in[tap] * filter[j];
            }
        }
        out[i] = sample;
    }
    free(table);
    return 0;
}

int fh_audio(FH *f, const char *path, float **pcm, int *samples, int *frames) {
    if (!path || !pcm || !samples || !frames) return fh_fail(f, "invalid FlashHead WAV arguments");
    *pcm = NULL;
    *samples = *frames = 0;
    FILE *file = fopen_utf8(path, "rb");
    if (!file) return fh_fail(f, "could not open FlashHead WAV input %s", path);
    MediaPcmWave wav = {0};
    if (media_pcm_wave_header(file, 48000, AUDIO_SECONDS, &wav)) {
        fclose(file);
        return fh_fail(f, "FlashHead requires a nonempty mono or stereo PCM16 WAV at 8 to 48 kHz, up to 35 seconds");
    }
    int count = (int)(((int64_t)wav.samples * FH_RATE + wav.rate - 1) / wav.rate);
    int alignment = fh_step(fh_graph(f)) * SAMPLES_PER_FRAME;
    int padded = (count + alignment - 1) / alignment * alignment;
    float *out = fh_zero(f, (size_t)padded, sizeof(float));
    float *input = out;
    if (wav.rate != FH_RATE) input = fh_alloc(f, (size_t)wav.samples * sizeof(float));
    int status = 0;
    if (!input || !out) status = fh_fail(f, "could not allocate FlashHead WAV samples");
    else if (media_wave_read(file, &wav, input)) status = fh_fail(f, "could not read FlashHead WAV sample data");
    else if (wav.rate != FH_RATE) status = media_resample(f, out, count, input, &wav);
    fclose(file);
    if (input != out) fh_free(input);
    if (status) {
        fh_free(out);
        return -1;
    }

    *pcm = out;
    *samples = count;
    *frames = (count + SAMPLES_PER_FRAME - 1) / SAMPLES_PER_FRAME;
    return 0;
}

typedef struct {
    double center, radius, inv_gain;
    int first, end;
} PortraitFilter;

static double portrait_weight(const PortraitFilter *filter, int pixel) {
    return fmax(0.0, 1.0 - fabs(pixel + 0.5 - filter->center) / filter->radius);
}

static void portrait_filter(PortraitFilter *filters, int input, int64_t resized) {
    int64_t difference = resized - FH_SIDE;
    /* torchvision center_crop rounds a half-pixel crop offset to even. */
    int64_t crop = difference / 2;
    if ((difference & 1) && (crop & 1)) ++crop;
    double scale = (double)input / (double)resized;
    for (int i = 0; i < FH_SIDE; ++i) {
        PortraitFilter filter;
        filter.center = (crop + i + 0.5) * scale;
        filter.radius = fmax(1.0, scale);
        filter.first = (int)fmax(0.0, floor(filter.center - filter.radius + 0.5));
        filter.end = (int)fmin(input, floor(filter.center + filter.radius + 0.5));
        double gain = 0.0;
        for (int j = filter.first; j < filter.end; ++j) gain += portrait_weight(&filter, j);
        filter.inv_gain = 1.0 / gain;
        filters[i] = filter;
    }
}

static void portrait_resize(float *rgb, const uint8_t *pixels, int w, int h) {
    const int short_side = w < h ? w : h;
    const int64_t width = ((int64_t)w * FH_SIDE + short_side - 1) / short_side;
    const int64_t height = ((int64_t)h * FH_SIDE + short_side - 1) / short_side;
    PortraitFilter horizontal[FH_SIDE], vertical[FH_SIDE];
    portrait_filter(horizontal, w, width);
    portrait_filter(vertical, h, height);

    for (int y = 0; y < FH_SIDE; ++y) {
        const PortraitFilter *yf = vertical + y;
        for (int x = 0; x < FH_SIDE; ++x) {
            const PortraitFilter *xf = horizontal + x;
            double result[3] = {0.0, 0.0, 0.0};
            for (int py = yf->first; py < yf->end; ++py) {
                const uint8_t *row = pixels + (size_t)py * w * 3;
                double line[3] = {0.0, 0.0, 0.0};
                for (int px = xf->first; px < xf->end; ++px) {
                    double weight = portrait_weight(xf, px) * xf->inv_gain;
                    for (int c = 0; c < 3; ++c) line[c] += weight * row[3 * px + c];
                }
                double weight = portrait_weight(yf, py) * yf->inv_gain;
                for (int c = 0; c < 3; ++c) result[c] += weight * floor(line[c] + 0.5);
            }
            float *out = rgb + ((size_t)y * FH_SIDE + x) * 3;
            for (int c = 0; c < 3; ++c) out[c] = (float)(floor(result[c] + 0.5) * (2.0 / 255.0) - 1.0);
        }
    }
}

int fh_portrait(FH *f, const char *path, float *rgb) {
    if (!path || !rgb) return fh_fail(f, "invalid FlashHead portrait arguments");
    FILE *file = fopen_utf8(path, "rb");
    if (!file) return fh_fail(f, "could not open FlashHead portrait %s", path);
    long long bytes = fseek64(file, 0, SEEK_END) ? -1 : media_tell(file);
    if (bytes < 8 || bytes > PORTRAIT_BYTES || fseek64(file, 0, SEEK_SET)) {
        fclose(file);
        return fh_fail(f, "FlashHead requires a JPEG or PNG portrait up to 12 MiB");
    }
    uint8_t *data = malloc((size_t)bytes);
    int read_ok = data && fread(data, 1, (size_t)bytes, file) == (size_t)bytes;
    fclose(file);
    if (!read_ok) {
        free(data);
        return fh_fail(f, "could not read FlashHead portrait %s", path);
    }

    int w, h, channels;
    static const uint8_t png[8] = {137, 'P', 'N', 'G', 13, 10, 26, 10};
    int jpeg = data[0] == 0xff && data[1] == 0xd8;
    if ((!jpeg && memcmp(data, png, sizeof png)) ||
        !stbi_info_from_memory(data, (int)bytes, &w, &h, &channels) ||
        w <= 0 || h <= 0 || (int64_t)w * h > PORTRAIT_PIXELS) {
        free(data);
        return fh_fail(f, "FlashHead requires a valid JPEG or PNG portrait up to 16 megapixels");
    }

    uint8_t *pixels = stbi_load_from_memory(data, (int)bytes, &w, &h, &channels, 3);
    free(data);
    if (!pixels) return fh_fail(f, "could not decode FlashHead portrait %s", path);
    portrait_resize(rgb, pixels, w, h);
    stbi_image_free(pixels);
    return 0;
}

struct FHAvi {
    FH *f;
    FILE *file;
    const float *pcm;
    int samples, frames, written, failed;
    char *publish;
#ifdef _WIN32
    HANDLE cleanup;
#else
    char *path;
#endif
    uint8_t bgr[AVI_VIDEO_BYTES];
};

static void avi_write(FHAvi *a, const void *data, size_t count) {
    if (!a->failed && fwrite(data, 1, count, a->file) != count) a->failed = 1;
}

static void avi_u32(FHAvi *a, uint32_t value) {
    uint8_t bytes[] = {(uint8_t)value, (uint8_t)(value >> 8), (uint8_t)(value >> 16), (uint8_t)(value >> 24)};
    avi_write(a, bytes, sizeof bytes);
}

static void avi_words(FHAvi *a, const uint32_t *words, int count) {
    for (int i = 0; i < count; ++i) avi_u32(a, words[i]);
}

static void avi_header(FHAvi *a) {
    const uint32_t frames = (uint32_t)a->frames;
    const uint32_t movi = 4 + frames * AVI_FRAME_BYTES;
    const uint32_t index = frames * 32;
    const uint32_t hdrl = 4 + (8 + 56) + (8 + 116) + (8 + 92);
    avi_write(a, "RIFF", 4);
    avi_u32(a, 4 + (8 + hdrl) + (8 + movi) + (8 + index));
    avi_write(a, "AVI LIST", 8);
    avi_u32(a, hdrl);
    avi_write(a, "hdrlavih", 8);
    avi_u32(a, 56);
    const uint32_t main_header[] = {
        1000000 / FH_FPS, AVI_FRAME_BYTES * FH_FPS, 0, 0x110, frames, 0,
        2, AVI_VIDEO_BYTES, FH_SIDE, FH_SIDE, 0, 0, 0, 0
    };
    avi_words(a, main_header, 14);

    avi_write(a, "LIST", 4);
    avi_u32(a, 116);
    avi_write(a, "strlstrh", 8);
    avi_u32(a, 56);
    avi_write(a, "vidsDIB ", 8);
    const uint32_t video_stream[] = {0, 0, 0, 1, FH_FPS, 0, frames, AVI_VIDEO_BYTES, UINT32_MAX,
                                     0, 0, FH_SIDE | (FH_SIDE << 16)};
    avi_words(a, video_stream, 12);
    avi_write(a, "strf", 4);
    avi_u32(a, 40);
    const uint32_t video_format[] = {40, FH_SIDE, FH_SIDE, 1 | (24 << 16), 0, AVI_VIDEO_BYTES, 0, 0, 0, 0};
    avi_words(a, video_format, 10);

    avi_write(a, "LIST", 4);
    avi_u32(a, 92);
    avi_write(a, "strlstrh", 8);
    avi_u32(a, 56);
    avi_write(a, "auds", 4);
    const uint32_t audio_stream[] = {
        0, 0, 0, 0, 2, FH_RATE * 2, 0, frames * SAMPLES_PER_FRAME, AVI_AUDIO_BYTES, UINT32_MAX, 2, 0, 0
    };
    avi_words(a, audio_stream, 13);
    avi_write(a, "strf", 4);
    avi_u32(a, 16);
    const uint32_t audio_format[] = {1 | (1 << 16), FH_RATE, 2 * FH_RATE, 2 | (16 << 16)};
    avi_words(a, audio_format, 4);
    avi_write(a, "LIST", 4);
    avi_u32(a, movi);
    avi_write(a, "movi", 4);
}

static int avi_create(FHAvi *a, const char *path) {
#ifdef _WIN32
    a->cleanup = INVALID_HANDLE_VALUE;
    int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!length) return -1;
    wchar_t *wide = malloc((size_t)length * sizeof(wchar_t));
    if (!wide) return -1;
    HANDLE file = INVALID_HANDLE_VALUE;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, length))
        file = CreateFileW(wide, GENERIC_WRITE | DELETE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        free(wide);
        return -1;
    }
    HANDLE process = GetCurrentProcess();
    if (!DuplicateHandle(process, file, process, &a->cleanup, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        CloseHandle(file);
        DeleteFileW(wide);
        free(wide);
        return -1;
    }
    free(wide);
    int fd = _open_osfhandle((intptr_t)file, _O_WRONLY | _O_BINARY);
    if (fd < 0) CloseHandle(file);
    else {
        a->file = _fdopen(fd, "wb");
        if (!a->file) _close(fd);
    }
#else
    a->path = strdup(path);
    if (a->path) a->file = fopen_utf8(path, "wbx");
#endif
    return a->file ? 0 : -1;
}

FHAvi *fh_avi_open(FH *f, const char *path, const float *pcm, int samples, int frames) {
    if (!path || !*path) {
        fh_fail(f, "invalid FlashHead AVI path");
        return NULL;
    }
    if (!pcm || frames < 1 || frames > AUDIO_SECONDS * FH_FPS ||
        samples <= (frames - 1) * SAMPLES_PER_FRAME || samples > frames * SAMPLES_PER_FRAME) {
        fh_fail(f, "invalid FlashHead AVI duration");
        return NULL;
    }
    FHAvi *a = calloc(1, sizeof *a);
    if (!a) {
        fh_fail(f, "could not allocate the FlashHead AVI writer");
        return NULL;
    }
    a->f = f;
    a->pcm = pcm;
    a->samples = samples;
    a->frames = frames;
    if (avi_create(a, path)) {
        fh_fail(f, "could not exclusively create FlashHead AVI %s", path);
        fh_avi_close(a, 0);
        return NULL;
    }
    avi_header(a);
    if (a->failed) {
        fh_fail(f, "could not write the FlashHead AVI header");
        fh_avi_close(a, 0);
        return NULL;
    }
    return a;
}

FHAvi *fh_avi_segment(FH *f, const char *path, int sequence, const float *pcm, int samples, int frames) {
    size_t n = strlen(path);
    if (n > SIZE_MAX - 32 || sequence < 0 || sequence > 999999) {
        fh_fail(f, "invalid segment name");
        return NULL;
    }
    char *name = malloc(n + 32);
    if (!name) { fh_fail(f, "segment name allocation failed"); return NULL; }
    snprintf(name, n + 32, "%s.%06d.avi.part", path, sequence);
    FHAvi *a = fh_avi_open(f, name, pcm, samples, frames);
    if (!a) { free(name); return NULL; }
    a->publish = name;
    return a;
}

/* Same-directory, no-clobber publish. Never use rename() on POSIX here,
   since another job or an earlier CLI invocation may own the final name. */
static int avi_publish(char *name) {
#ifdef _WIN32
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, NULL, 0);
    if (n < 6) return -1;
    wchar_t *src = malloc(2 * (size_t)n * sizeof(*src));
    if (!src) return -1;
    int ok = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, src, n);
    if (ok) {
        wchar_t *dst = src + n;
        memcpy(dst, src, n * sizeof(*src));
        dst[n - 6] = 0; /* strip .part */
        ok = MoveFileW(src, dst);
        if (!ok) DeleteFileW(src);
    }
    free(src);
    return ok ? 0 : -1;
#else
    char *end = name + strlen(name) - 5;
    *end = 0;
    char *dst = strdup(name);
    *end = '.';
    int ok = dst && !link(name, dst);
    free(dst);
    if (unlink(name)) ok = 0;
    return ok ? 0 : -1;
#endif
}

int fh_avi_frame(FHAvi *a, const uint8_t *rgb) {
    if (!rgb || a->failed || a->written >= a->frames) {
        a->failed = 1;
        return fh_fail(a->f, "invalid FlashHead AVI frame");
    }
    for (int y = 0; y < FH_SIDE; ++y) {
        const uint8_t *src = rgb + (size_t)(FH_SIDE - 1 - y) * FH_SIDE * 3;
        uint8_t *dst = a->bgr + (size_t)y * FH_SIDE * 3;
        for (int x = 0; x < FH_SIDE; ++x) {
            dst[3 * x] = src[3 * x + 2];
            dst[3 * x + 1] = src[3 * x + 1];
            dst[3 * x + 2] = src[3 * x];
        }
    }

    uint8_t audio[AVI_AUDIO_BYTES] = {0};
    int start = a->written * SAMPLES_PER_FRAME;
    for (int j = 0; j < SAMPLES_PER_FRAME && start + j < a->samples; ++j) {
        float sample = a->pcm[start + j] * 32768.0f;
        sample = fmaxf(-32768.0f, fminf(sample, 32767.0f));
        uint16_t value = (uint16_t)(int)lrintf(sample);
        audio[2 * j] = (uint8_t)value;
        audio[2 * j + 1] = (uint8_t)(value >> 8);
    }
    avi_write(a, "00db", 4);
    avi_u32(a, AVI_VIDEO_BYTES);
    avi_write(a, a->bgr, sizeof a->bgr);
    avi_write(a, "01wb", 4);
    avi_u32(a, AVI_AUDIO_BYTES);
    avi_write(a, audio, sizeof audio);
    if (a->failed) return fh_fail(a->f, "could not write the FlashHead AVI frame and audio");
    ++a->written;
    return 0;
}

static void avi_index(FHAvi *a) {
    /* idx1 offsets start at the movi list type FourCC. */
    avi_write(a, "idx1", 4);
    avi_u32(a, (uint32_t)a->frames * 32);
    for (int i = 0; i < a->frames; ++i) {
        uint32_t start = 4 + (uint32_t)i * AVI_FRAME_BYTES;
        avi_write(a, "00db", 4);
        avi_u32(a, 0x10);
        avi_u32(a, start);
        avi_u32(a, AVI_VIDEO_BYTES);
        avi_write(a, "01wb", 4);
        avi_u32(a, 0x10);
        avi_u32(a, start + 8 + AVI_VIDEO_BYTES);
        avi_u32(a, AVI_AUDIO_BYTES);
    }
}

int fh_avi_close(FHAvi *a, int success) {
    if (!a) return 0;
    int ok = success && !a->failed && a->written == a->frames;
    if (ok) {
        avi_index(a);
        if (a->failed || fflush(a->file)) ok = 0;
    }
#ifndef _WIN32
    struct stat owned, current;
    int created = a->file != NULL;
    int owned_stat = created ? fstat(fileno(a->file), &owned) : -1;
#endif
    if (a->file && fclose(a->file)) ok = 0;
    int cleanup_failed = 0;
#ifdef _WIN32
    if (a->cleanup != INVALID_HANDLE_VALUE) {
        FILE_DISPOSITION_INFO disposition = {TRUE};
        if (!ok && !SetFileInformationByHandle(a->cleanup, FileDispositionInfo, &disposition, sizeof disposition))
            cleanup_failed = 1;
        CloseHandle(a->cleanup);
    }
#else
    if (!ok && created) {
        if (owned_stat) cleanup_failed = 1;
        else if (lstat(a->path, &current)) cleanup_failed = errno != ENOENT;
        else if (owned.st_dev == current.st_dev && owned.st_ino == current.st_ino)
            cleanup_failed = unlink(a->path) && errno != ENOENT;
    }
    free(a->path);
#endif
    FH *f = a->f;
    if (ok && a->publish && avi_publish(a->publish)) ok = 0;
    free(a->publish);
    free(a);
    if (cleanup_failed) return fh_fail(f, "could not remove incomplete FlashHead AVI");
    if (success && !ok) return fh_fail(f, "could not finalize the FlashHead AVI");
    return 0;
}
