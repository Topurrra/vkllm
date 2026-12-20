#pragma once
#include "model_meta.h"

/* CPU-only planning. No device discovery or allocation of model state. */
typedef struct {
    uint64_t total, available, budget;
    int total_known, available_known, threads;
    const char *cpu_error;
} OfflineHost;
typedef struct { uint64_t host_peak, kv; int kv_format; } OfflineCost;

OfflineHost auto_offline_host(void);
/* Returns one only for a complete estimate. The metadata stays borrowed. */
int auto_offline_cost(const ModelMeta *meta,int threads,int context,OfflineCost *out);
