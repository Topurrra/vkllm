#include "runtime/nl_gpu_head.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct { Gpu *gpu; } NLGpuHead;

static int project_head(void *ctx, const float *input, float *output,
                        char *err, size_t cap) {
    NLGpuHead *head = ctx;
    return !head || gpu_projection_run(head->gpu, input, output, err, (int)cap);
}

static void destroy_head(void *ctx) {
    NLGpuHead *head = ctx;
    if (!head) return;
    gpu_close(head->gpu);
    free(head);
}

int runtime_nl_gpu_head_enable(NLModel *model, const GpuCatalogDevice *device,
                               char *err, size_t cap) {
    if (!model || !device) return -1;
    NLHeadView view;
    if (nl_head_view(model, &view)) return -1;
    NLGpuHead *head = calloc(1, sizeof *head);
    if (!head) return -1;
    if (gpu_projection_open_checked(device->raw_index, device, &head->gpu, err, (int)cap)) {
        free(head);
        return -1;
    }
    GpuNvfp4Matrix matrix = {
        view.rows, view.cols, view.data, view.blocks,
        view.packed_bytes, view.scale_bytes, view.scales
    };
    int rc = gpu_projection_setup_nvfp4(head->gpu, &matrix, err, (int)cap);
    if (rc == GPU_PROBE_UNSUPPORTED) {
        fprintf(stderr, "Lightning: packed Vulkan projection unavailable, using expanded FP32 Vulkan head\n");
        rc = gpu_nl_head_setup(head->gpu, view.rows, view.cols, nl_head_rows,
                               model, err, (int)cap);
    }
    if (rc || nl_head_bind_backend(model, head, project_head, destroy_head)) {
        destroy_head(head);
        return -1;
    }
    return 0;
}
