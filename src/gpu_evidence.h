#pragma once

#include "gpu.h"
#include <inttypes.h>
#include <stdio.h>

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

    fprintf(f,"GPU_EVIDENCE role=%s boundary=%s device=\"%s\" index=%d accounting=%s"
              " device_lost=%d completion_unknown=%d driver=%" PRIu32 " uuid=",
            r,b,s.name,s.raw_index,s.accounting_valid?"valid":"unknown",
            s.device_lost,s.completion_unknown,s.driver_version);
    for (size_t i=0;i<sizeof s.uuid;i++) fprintf(f,"%02x",(unsigned)s.uuid[i]);
    fputc('\n',f);
    if (s.accounting_valid) {
        static const char *const names[GPU_MEM_ROLE_COUNT]={
            "weights","state","kv","expert_cache","staging","io","workspace",
            "temporary","head","head_work","draft_weights","draft_work","op_weights"
        };
        fprintf(f,"GPU_EVIDENCE_TOTAL role=%s boundary=%s requested=%" PRIu64
                  " buffer=%" PRIu64 " reserved=%" PRIu64 " peak=%" PRIu64
                  " count=%" PRIu64 " device_local=%" PRIu64 " host_visible=%" PRIu64
                  " buffer_failures=%" PRIu64 "\n",
                r,b,s.total.requested,s.total.buffer,s.total.reserved,s.total.peak_reserved,
                s.total.count,s.total.device_local,s.total.host_visible,s.buffer_failures);
        for (int i=0;i<GPU_MEM_ROLE_COUNT;i++) {
            const GpuAllocation *a=&s.role[i];
            if (!a->requested && !a->buffer && !a->reserved && !a->peak_reserved && !a->count) continue;
            fprintf(f,"GPU_EVIDENCE_ROLE role=%s boundary=%s name=%s requested=%" PRIu64
                      " buffer=%" PRIu64 " reserved=%" PRIu64 " peak=%" PRIu64
                      " at_peak=%" PRIu64 " count=%" PRIu64 " device_local=%" PRIu64
                      " host_visible=%" PRIu64 "\n",
                    r,b,names[i],a->requested,a->buffer,a->reserved,a->peak_reserved,
                    s.at_peak[i],a->count,a->device_local,a->host_visible);
        }
    } else {
        fprintf(f,"GPU_EVIDENCE_TOTAL role=%s boundary=%s allocation_metrics=unknown\n",r,b);
    }

    for (uint32_t i=0;i<s.heap_count && i<GPU_MAX_HEAPS;i++) {
        const GpuHeapSnapshot *h=&s.heaps[i];
        fprintf(f,"GPU_EVIDENCE_HEAP role=%s boundary=%s index=%" PRIu32
                  " class=%" PRIu32 " size=%" PRIu64,r,b,i,h->classification,h->size);
        if (s.budget_known) fprintf(f," budget=%" PRIu64 " usage=%" PRIu64,h->budget,h->usage);
        else fputs(" budget=unknown usage=unknown",f);
        if (s.accounting_valid) fprintf(f," owned=%" PRIu64 "\n",h->owned.reserved);
        else fputs(" owned=unknown\n",f);
    }

    if (s.plan_known) {
        fprintf(f,"GPU_EVIDENCE_PLAN role=%s boundary=%s requested_layers=%d"
                  " requested_expert_layers=%d requested_cache_mib=%d planned_layers=%d"
                  " planned_slots=%d planned_bytes=%" PRIu64 " plan_limit=%" PRIu64 "\n",
                r,b,s.requested_layers,s.requested_expert_layers,s.requested_cache_mib,
                s.planned_layers,s.planned_slots,s.planned_bytes,s.plan_limit);
    } else {
        fprintf(f,"GPU_EVIDENCE_PLAN role=%s boundary=%s status=unknown\n",r,b);
    }
    if (s.layers_ready) {
        fprintf(f,"GPU_EVIDENCE_PLACEMENT role=%s boundary=%s layers=[%d,%d)/%d"
                  " whole_expert_layers=%d prefill_only=%d\n",
                r,b,s.first_layer,s.end_layer,s.model_layers,s.whole_expert_layers,s.prefill_only);
    } else {
        fprintf(f,"GPU_EVIDENCE_PLACEMENT role=%s boundary=%s status=not_ready\n",r,b);
    }
    fprintf(f,"GPU_EVIDENCE_ROUTE role=%s boundary=%s head_attempted=%d head_ready=%d"
              " head_served=%d draft_ready=%d layer_calls=%" PRId64 " kv_positions=%d\n",
            r,b,s.head_attempted,s.head_ready,s.head_served,s.draft_ready,s.layer_calls,s.kv_positions);
    fprintf(f,"GPU_EVIDENCE_CACHE role=%s boundary=%s slots=%d used=%d mapped=%d"
              " pending=%d submitted=%d lent=%d\n",
            r,b,s.cache_slots,s.cache_used,s.cache_mapped,s.cache_pending,s.cache_submitted,s.cache_lent);
    if (s.traffic_known) {
        fprintf(f,"GPU_EVIDENCE_TRAFFIC role=%s boundary=%s upload_requested=%" PRIu64
                  " recorded_in=%" PRIu64 " recorded_out=%" PRIu64 " submits=%" PRIu64
                  " side_submits=%" PRIu64 " submit_fail=%" PRIu64 " waits=%" PRIu64
                  " wait_fail=%" PRIu64 " submit_seconds=%.6f wait_seconds=%.6f\n",
                r,b,s.upload_requested,s.recorded_in,s.recorded_out,s.submits,s.side_submits,
                s.submit_fail,s.waits,s.wait_fail,s.submit_seconds,s.wait_seconds);
    } else {
        fprintf(f,"GPU_EVIDENCE_TRAFFIC role=%s boundary=%s status=unknown\n",r,b);
    }
}
