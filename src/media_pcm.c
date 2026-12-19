#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "media_pcm.h"
#include "platform.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint16_t media_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)p[1] << 8);
}

static uint32_t media_u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* Shared header validation for the stream reader and bounded HTTP buffers.
   Every access is preceded by a range check against the enclosing RIFF. */
static int wave_bytes(FILE *file,const unsigned char *data,long long pos,void *out,size_t n) {
    if (file) return fseek64(file,pos,SEEK_SET) || fread(out,1,n,file)!=n;
    memcpy(out,data+(size_t)pos,n);
    return 0;
}

static int wave_info(FILE *file, const unsigned char *data, long long length,
                     int max_rate, int max_seconds, MediaPcmWave *wav) {
    uint8_t chunk[40];
    if (length < 12 || wave_bytes(file,data,0,chunk,12) ||
        memcmp(chunk, "RIFF", 4) || memcmp(chunk + 8, "WAVE", 4))
        return -1;
    const long long end = 8LL + media_u32(chunk + 4);
    if (end < 12 || end > length) return -1;

    long long position = 12;
    uint32_t data_size = 0;
    while (position + 8 <= end && (!wav->rate || !wav->data_offset)) {
        if (wave_bytes(file,data,position,chunk,8)) return -1;
        uint32_t bytes = media_u32(chunk + 4);
        long long next = position + 8 + bytes + (bytes & 1u);
        if (next > end) return -1;
        if (!memcmp(chunk, "fmt ", 4)) {
            size_t format_size = bytes < sizeof chunk ? bytes : sizeof chunk;
            if (wav->rate || format_size < 16 || wave_bytes(file,data,position+8,chunk,format_size))
                return -1;
            int format = media_u16(chunk);
            if (format == 0xfffe) {
                static const uint8_t pcm_guid[16] = {
                    1,0,0,0, 0,0, 16,0, 128,0, 0,170,0,56,155,113
                };
                if (format_size < 40 || media_u16(chunk + 16) < 22 ||
                    media_u16(chunk + 18) != 16 || memcmp(chunk + 24, pcm_guid, sizeof pcm_guid))
                    return -1;
            } else if (format != 1) {
                return -1;
            }
            uint32_t rate = media_u32(chunk + 4);
            int channels = media_u16(chunk + 2);
            if (rate < 8000 || rate > (uint32_t)max_rate || channels < 1 || channels > 2 ||
                media_u16(chunk + 14) != 16 || media_u16(chunk + 12) != 2 * channels ||
                media_u32(chunk + 8) != (uint64_t)rate * (2 * channels))
                return -1;
            wav->rate = (int)rate;
            wav->channels = channels;
        } else if (!memcmp(chunk, "data", 4)) {
            if (wav->data_offset) return -1;
            wav->data_offset = position + 8;
            data_size = bytes;
        }
        position = next;
    }

    if (!wav->rate || !wav->data_offset) return -1;
    uint32_t alignment = (uint32_t)(2 * wav->channels);
    if (!data_size || data_size % alignment || data_size / alignment > INT32_MAX ||
        data_size / alignment > (uint64_t)wav->rate * max_seconds)
        return -1;
    wav->samples = (int)(data_size / alignment);
    return file ? fseek64(file, wav->data_offset, SEEK_SET) : 0;
}

int media_pcm_wave_header(FILE *file, int max_rate, int max_seconds, MediaPcmWave *wav) {
    if (!file || !wav || max_rate < 8000 || max_seconds <= 0 || fseek64(file, 0, SEEK_END))
        return -1;
#ifdef _WIN32
    long long length = _ftelli64(file);
#else
    long long length = (long long)ftello(file);
#endif
    *wav = (MediaPcmWave){0};
    return wave_info(file, NULL, length, max_rate, max_seconds, wav);
}

int media_pcm_wave_info(const unsigned char *data, size_t length, int max_rate,
                        int max_seconds, MediaPcmWave *wave) {
    if (!data || length > INT64_MAX || !wave || max_rate < 8000 || max_seconds <= 0)
        return -1;
    *wave = (MediaPcmWave){0};
    return wave_info(NULL, data, (long long)length, max_rate, max_seconds, wave);
}

static int media_pcm16(const uint8_t *p) {
    int value = media_u16(p);
    return value < 32768 ? value : value - 65536;
}

void media_pcm_mono(const unsigned char *data, int channels, int samples, float *output) {
    const int alignment = 2 * channels;
    for (int i = 0; i < samples; ++i, data += alignment) {
        int left = media_pcm16(data);
        output[i] = channels == 1 ? left / 32768.0f :
                    (left + media_pcm16(data + 2)) / 65536.0f;
    }
}

int media_pcm_rate_gcd(int input_rate, int output_rate) {
    while (output_rate) {
        int remainder = input_rate % output_rate;
        input_rate = output_rate;
        output_rate = remainder;
    }
    return input_rate;
}

static double kaiser_i0(double x) {
    /* At beta <= 5 this converges rapidly in double precision. */
    double argument = x * x * 0.25;
    double term = 1.0, sum = term;
    for (int order = 1; order <= 16; ++order) {
        term *= argument / (order * order);
        sum += term;
    }
    return sum;
}

static int resample_speech(const float *input, int input_count, int input_rate,
                           float *output, int output_count) {
    /* scipy.signal.resample_poly defaults: centered Kaiser(5) FIR, zero
       extension, and decimation at input phase zero. FlashHead uses a
       different filter and holds the edges of each clip. */
    const double pi = 3.14159265358979323846;
    const int divisor = media_pcm_rate_gcd(input_rate, 16000);
    const int up = 16000 / divisor, down = input_rate / divisor;
    const int max_factor = up > down ? up : down;
    const int radius = 10 * max_factor;
    const double cutoff = 1.0 / max_factor, normalizer = kaiser_i0(5.0);
    double *window = malloc((size_t)(radius + 1) * sizeof *window);
    if (!window) return -1;
    double sum = 0.0;
    for (int x = 0; x <= radius; ++x) {
        double unit = (double)x / radius;
        double sinc = x ? sin(pi * x * cutoff) / (pi * x) : cutoff;
        window[x] = sinc * kaiser_i0(5.0 * sqrt(1.0 - unit * unit)) / normalizer;
        sum += (x ? 2.0 : 1.0) * window[x];
    }
    float *kernel = malloc((size_t)(2 * radius + 1) * sizeof *kernel);
    if (!kernel) {
        free(window);
        return -1;
    }
    for (int x = -radius; x <= radius; ++x)
        kernel[radius + x] = (float)(window[abs(x)] / sum) * (float)up;
    free(window);

    for (int i = 0; i < output_count; ++i) {
        int64_t position = (int64_t)i * down;
        int first = position <= radius ? 0 : (int)((position - radius + up - 1) / up);
        int64_t last = (position + radius) / up;
        if (last >= input_count) last = input_count - 1;
        int coefficient = (int)(radius + position - (int64_t)first * up);
        float sample = 0.0f;
        for (int j = first; j <= last; ++j, coefficient -= up)
            sample += input[j] * kernel[coefficient];
        output[i] = sample;
    }
    free(kernel);
    return 0;
}

MediaPcmStatus media_pcm_wav_16k(const void *wav, size_t bytes, int max_seconds,
                                float **out, int *samples) {
    if (!out || !samples) return MEDIA_PCM_FAILURE;
    *out = NULL;
    *samples = 0;
    MediaPcmWave wave;
    if (media_pcm_wave_info(wav, bytes, 96000, max_seconds, &wave))
        return MEDIA_PCM_INVALID;
    int64_t count = ((int64_t)wave.samples * 16000 + wave.rate - 1) / wave.rate;
    if (count > INT32_MAX || (uint64_t)count > SIZE_MAX / sizeof(float) ||
        (size_t)wave.samples > SIZE_MAX / sizeof(float))
        return MEDIA_PCM_INVALID;
    float *input = malloc((size_t)wave.samples * sizeof *input);
    if (!input) return MEDIA_PCM_FAILURE;
    media_pcm_mono((const unsigned char *)wav + (size_t)wave.data_offset,
                   wave.channels, wave.samples, input);
    float *output = input;
    if (wave.rate != 16000) {
        output = malloc((size_t)count * sizeof *output);
        int failed = !output || resample_speech(input, wave.samples, wave.rate, output, (int)count);
        free(input);
        if (failed) {
            free(output);
            return MEDIA_PCM_FAILURE;
        }
    }
    *out = output;
    *samples = (int)count;
    return MEDIA_PCM_OK;
}

MediaPcmStatus media_pcm_raw_16k(const void *pcm, size_t bytes, int max_seconds,
                                  float **out, int *samples) {
    if (!out || !samples) return MEDIA_PCM_FAILURE;
    *out = NULL;
    *samples = 0;
    size_t count = bytes / 2;
    if (!pcm || !count || bytes % 2 || max_seconds <= 0 ||
        count > (uint64_t)max_seconds * 16000 || count > INT32_MAX ||
        count > SIZE_MAX / sizeof(float))
        return MEDIA_PCM_INVALID;
    float *mono = malloc(count * sizeof *mono);
    if (!mono) return MEDIA_PCM_FAILURE;
    media_pcm_mono(pcm, 1, (int)count, mono);
    *out = mono;
    *samples = (int)count;
    return MEDIA_PCM_OK;
}

int media_pcm_speech_gain(float *samples, int count) {
    if (count < 2400) return 0;
    float peak = 0.0f;
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        float magnitude = fabsf(samples[i]);
        if (magnitude > peak) peak = magnitude;
        sum += (double)magnitude * magnitude;
    }
    if (peak < 0.0005) return 0;
    double rms = sqrt(sum / count);
    float gain = (float)fmax(1.0, fmin(80.0, fmin(0.076 / rms, 0.946 / peak)));
    for (int i = 0; i < count; ++i) samples[i] *= gain;
    return 1;
}
