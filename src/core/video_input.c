#include "public/video_input.h"
#include "media_pcm.h"

int video_input_pcm_info(const unsigned char *data, size_t length, VideoInputPcm *out) {
    MediaPcmWave wav;
    if (!out || media_pcm_wave_info(data, length, 48000, 35, &wav)) return -1;
    out->rate = wav.rate;
    out->channels = wav.channels;
    out->samples = wav.samples;
    out->data_offset = wav.data_offset;
    return 0;
}
