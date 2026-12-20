#pragma once
#include "models/public/nl_text.h"
#include "gpu.h"

int runtime_nl_gpu_head_enable(NLModel *model, const GpuCatalogDevice *device,
                               char *err, size_t cap);
