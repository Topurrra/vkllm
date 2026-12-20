#pragma once

#include <stddef.h>

enum { VIDEO_RATE = 16000, VIDEO_FPS = 25, VIDEO_SIDE = 512 };
#include "core/public/compute_options.h"
enum { VIDEO_NO_PROGRESS=256 };

typedef struct VideoRuntime VideoRuntime;

typedef struct {
    int threads;
    int device;
    int gpu;                  /* 1 automatic, 0 CPU pinned, -1 required */
    unsigned operations;
    int segments;
    int persistent;
    int automatic;
    int limit_mib;
    int diagnostics;
} VideoRuntimeOptions;

typedef struct {
    const char *portrait;
    const char *audio;
    const char *video;
    int seed;
} VideoRuntimeRequest;

enum { VIDEO_RUNTIME_OK, VIDEO_RUNTIME_ERROR, VIDEO_RUNTIME_CANCELLED, VIDEO_RUNTIME_INVALID };

VideoRuntime *video_runtime_open(const char *model, const VideoRuntimeOptions *options,
                                 char *error, size_t error_capacity);
int video_runtime_validate_model(const char *model, char *error, size_t error_capacity);
int video_runtime_render(VideoRuntime *runtime, const VideoRuntimeRequest *request,
                         char *error, size_t error_capacity);
int video_runtime_diagnostics(VideoRuntime *runtime, int output_fd,
                              char *error, size_t error_capacity);
void video_runtime_close(VideoRuntime *runtime);
