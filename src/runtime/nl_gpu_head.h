#pragma once
#include "models/public/nl_text.h"
#include "gpu.h"

int runtime_nl_gpu_head_enable(NLModel *model, const GpuCatalogDevice *device,
                               char *err, size_t cap);
int runtime_nl_gpu_full_enable(NLModel *model, const GpuCatalogDevice *device,
                               int context, int cache_mib, char *err, size_t cap);
void runtime_nl_gpu_evidence(const NLModel *model, const char *boundary);
