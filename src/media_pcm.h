#ifndef VKLLM_MEDIA_PCM_H
#define VKLLM_MEDIA_PCM_H

#include <stddef.h>
#include <stdio.h>

typedef struct {
    int rate, channels, samples;
    long long data_offset;
} MediaPcmWave;

/* Validate little-endian mono/stereo PCM16 WAVE within caller-supplied limits. */
int media_pcm_wave_info(const unsigned char *data, size_t length, int max_rate,
                        int max_seconds, MediaPcmWave *wave);
/* On success the file is positioned at the first PCM frame. */
int media_pcm_wave_header(FILE *file, int max_rate, int max_seconds, MediaPcmWave *wave);
/* Convert validated PCM16 frames into normalized mono samples. */
void media_pcm_mono(const unsigned char *data, int channels, int samples, float *output);
int media_pcm_rate_gcd(int input_rate, int output_rate);

typedef enum { MEDIA_PCM_OK = 0, MEDIA_PCM_INVALID = -1, MEDIA_PCM_FAILURE = -2 } MediaPcmStatus;
/* AI-Guide waveform preprocessing. On success free the returned samples. */
MediaPcmStatus media_pcm_wav_16k(const void *wav, size_t bytes, int max_seconds,
                                float **out, int *samples);
/* Decode raw little-endian mono 16 kHz PCM16. */
MediaPcmStatus media_pcm_raw_16k(const void *pcm, size_t bytes, int max_seconds,
                                  float **out, int *samples);
int media_pcm_speech_gain(float *samples, int count); /* 0 for short or quiet clips */

#endif
