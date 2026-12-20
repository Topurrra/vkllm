#pragma once

#include "backends/public/snapshot_format.h"
/* Compact, read-only request-boundary evidence. gpu_snapshot is deliberately
   called exactly once: callers must serialize this with all GPU operations. */
static inline void gpu_evidence_print(FILE *f,const char *role,const char *boundary,const Gpu *g) {
    if (!f) return;
    const char *r=role?role:"gpu";
    const char *b=boundary?boundary:"unspecified";
    if (!g) {
        fprintf(f,"GPU_EVIDENCE role=%s boundary=%s status=no_handle\n",r,b);
        return;
    }

    GpuSnapshot s;
    int status=gpu_snapshot(g,&s);
    if (status!=GPU_SNAPSHOT_OK) {
        const char *name=status==GPU_SNAPSHOT_NO_CONTEXT?"no_context":
                         status==GPU_SNAPSHOT_NO_BACKEND?"no_backend":
                         status==GPU_SNAPSHOT_ARGUMENT?"argument":"snapshot_error";
        fprintf(f,"GPU_EVIDENCE role=%s boundary=%s status=%s\n",r,b,name);
        return;
    }

    gpu_evidence_sample(f,r,b,&s);
}
