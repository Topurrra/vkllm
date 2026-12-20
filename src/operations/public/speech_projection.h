#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct Gpu Gpu;

/* Speech model projection contract. Device ownership and fallback policy stay
   with the runtime; the graph only asks to project, query failure, or abandon. */
typedef struct SpeechProjectionOps {
    int (*project)(Gpu *gpu, const float *weights, const float *bias,
                   int immutable, const float *input, float *output,
                   int rows, int in, int out,
                   int (*cancel)(void *), void *ctx,
                   char *error, int error_capacity);
    int (*failed)(Gpu *gpu);
    void (*abandon)(Gpu **gpu, const char *reason);
} SpeechProjectionOps;
