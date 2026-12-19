#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *portrait;
    uint8_t *audio;
    size_t portrait_len, audio_len;
    unsigned seed, frames;
    int fallback_audio;
} FHMediaRequest;

typedef struct {
    int status;
    char message[192];
} FHMediaError;

/* Decode the JSON request accepted by tools/flashhead_server.py. On failure,
 * err contains the HTTP status and a short response message. */
int fh_media_request_parse(const char *json, size_t len,
                           FHMediaRequest *out, FHMediaError *err);
void fh_media_request_free(FHMediaRequest *request);

/* Validate a finalized AVI and its indexed raw-video segment chunks. */
int fh_media_avi_validate(const char *path, uint32_t max_frames,
                          uint32_t *actual_frames, FHMediaError *err);
