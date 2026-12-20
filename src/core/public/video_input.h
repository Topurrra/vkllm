#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int rate;
    int channels;
    int samples;
    uint64_t data_offset;
} VideoInputPcm;

/* Validate a bounded PCM16 WAV header for the video request protocol. */
int video_input_pcm_info(const unsigned char *data, size_t length, VideoInputPcm *out);
