#pragma once

#include "flashhead.h"

typedef struct FHAvi FHAvi;
int fh_pcm_info(const unsigned char *data, size_t length, int *rate, int *channels,
                int *samples, size_t *offset);

/* Returns unpadded sample and video frame counts. The caller frees pcm.
   Audio storage is zero-padded to a multiple of the graph step. */
int fh_audio(FH *f, const char *path, float **pcm, int *samples, int *frames);

/* Writes FH_SIDE by FH_SIDE RGB in [-1, 1], with channels last. */
int fh_portrait(FH *f, const char *path, float *rgb);

/* The audio buffer must remain live through fh_avi_close. */
FHAvi *fh_avi_open(FH *f, const char *path, const float *pcm, int samples, int frames);
/* Publish only a complete indexed clip, never overwrite a prior sequence. */
FHAvi *fh_avi_segment(FH *f, const char *path, int sequence, const float *pcm, int samples, int frames);
int fh_avi_frame(FHAvi *a, const uint8_t *rgb);
/* Consumes a. An incomplete file is removed when success is false. */
int fh_avi_close(FHAvi *a, int success);
