/* GPU helper payload v1. 4.8.7 must dispatch the child BEFORE normal startup,
   and check transport success AND decoder success AND the semantic result. */
#pragma once
#include "gpu.h"
#include "platform.h"

typedef enum {
    GPU_RESULT_UNSET, GPU_RESULT_LISTED, GPU_RESULT_Q4_OK, GPU_RESULT_NO_DEVICE,
    GPU_RESULT_NO_BACKEND, GPU_RESULT_DRIVER_ERROR, GPU_RESULT_Q4_FAILED, GPU_RESULT_LIMIT
} GpuResultKind;
#define GPU_HELPER_Q4_NOT_RUN 1
#define GPU_HELPER_Q4_MATRICES 4 /* fixed small working set, not a general speed forecast */
typedef struct {
    GpuResultKind kind;
    int selected; /* raw Vulkan index, -1 unless a Q4 check was attempted */
    int q4_rc;    /* exact GPU_PROBE_* for an attempted check; otherwise NOT_RUN */
    double q4_gbs; /* decimal GB/s; positive only for Q4_OK */
    char reason[192]; /* empty on success, plain diagnostic on normal failure */
    GpuCatalog devices; /* complete bounded inventory, not a list of validated devices */
} GpuHelperResult;

/* Call only for argv[1] == GPU_HELPER_ARG. Validate all four argv entries.
   Returns process exit code: 0 for a framed result (including GPU failures).
   No caller, launch, config loading, or fallback inside either entry. */
int gpu_helper_child(int argc, char *const argv[]);
/* Input is exactly the payload bytes returned by gpu_helper_run with OK.
   0 = decoded, -1 = invalid; out is untouched on failure. Expected request
   is part of validation. Strings are bounded device-supplied bytes, not HTML,
   JSON or format strings: escape them for the destination before display. */
int gpu_helper_decode(GpuHelperMode mode, int device, const char *payload, size_t len,
                      GpuHelperResult *out);
