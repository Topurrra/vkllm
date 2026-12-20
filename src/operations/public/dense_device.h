#pragma once
#include "conv3d.h"
#include "core/public/compute_options.h"

/* Private operation queue. Zero means success, positive means unsupported,
   negative means failure. Unknown completion forbids retry or reuse. */
typedef struct Gpu ComputeDevice;
typedef int (*ComputeCancel)(void *);
typedef struct {
    void (*close)(ComputeDevice *);
    const char *(*name)(const ComputeDevice *);
    int (*failed)(const ComputeDevice *);
    int (*project)(ComputeDevice *device, const void *weights, int half, int immutable,
                   const float *input, float *output, int rows, int in, int out, int packed,
                   ComputeCancel cancel, void *cancel_context, char *error, int error_capacity);
    int (*conv3d)(ComputeDevice *device, float *dst, const float *src,
                  const void *weight, int half, const float *bias, const Conv3D *shape,
                  ComputeCancel cancel, void *cancel_context, char *error, int error_capacity);
    int (*attention_project)(ComputeDevice *device, float *dst, const float *q,
                             const float *k, const float *v, int groups, int queries,
                             int keys, int heads, int dim, const void *weight, int half,
                             const float *bias, ComputeCancel cancel, void *cancel_context,
                             char *error, int error_capacity);
    int (*gelu_ffn)(ComputeDevice *device, const float *x, float *y, int rows,
                    int width, int hidden, const void *up, int up_half, const float *up_bias,
                    const void *down, int down_half, const float *down_bias,
                    ComputeCancel cancel, void *cancel_context, char *error, int error_capacity);
} DenseDeviceOps;
