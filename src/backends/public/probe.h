#pragma once
#include "gpu.h"
#include "platform.h"

typedef enum {
    GPU_RESULT_UNSET, GPU_RESULT_LISTED, GPU_RESULT_Q4_OK, GPU_RESULT_NO_DEVICE,
    GPU_RESULT_NO_BACKEND, GPU_RESULT_DRIVER_ERROR, GPU_RESULT_Q4_FAILED, GPU_RESULT_LIMIT
} GpuResultKind;
#define GPU_HELPER_Q4_NOT_RUN 1
#define GPU_HELPER_Q4_MATRICES 4
typedef struct {
    GpuResultKind kind;
    int selected;
    int q4_rc;
    double q4_gbs;
    char reason[192];
    GpuCatalog devices;
} GpuHelperResult;

/* Decode a validated backend probe payload. Device text remains untrusted and
   must be escaped by any presentation layer. */
int backend_probe_decode(GpuHelperMode mode, int device, const char *payload,
                         size_t len, GpuHelperResult *out);
