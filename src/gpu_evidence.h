#pragma once

#include "gpu.h"
#include <inttypes.h>
#include <stdio.h>

/* Compact, read-only request-boundary evidence. gpu_snapshot is deliberately
   called exactly once: callers must serialize this with all GPU operations. */
static inline void gpu_evidence_sample(FILE *f,const char *r,const char *b,const GpuSnapshot *sample) {
    fprintf(f,"GPU_EVIDENCE role=%s boundary=%s device=\"%s\" index=%d accounting=%s"
              " device_lost=%d completion_unknown=%d driver=%" PRIu32 " uuid=",
            r,b,sample->name,sample->raw_index,sample->accounting_valid?"valid":"unknown",
            sample->device_lost,sample->completion_unknown,sample->driver_version);
    for (size_t i=0;i<sizeof sample->uuid;i++) fprintf(f,"%02x",(unsigned)sample->uuid[i]);
    fputc('\n',f);
    if (sample->accounting_valid) {
        static const char *const names[GPU_MEM_ROLE_COUNT]={
            "weights","state","kv","expert_cache","staging","io","workspace",
            "temporary","head","head_work","draft_weights","draft_work","op_weights"
        };
        fprintf(f,"GPU_EVIDENCE_TOTAL role=%s boundary=%s requested=%" PRIu64
                  " buffer=%" PRIu64 " reserved=%" PRIu64 " peak=%" PRIu64
                  " count=%" PRIu64 " device_local=%" PRIu64 " host_visible=%" PRIu64
                  " buffer_failures=%" PRIu64 "\n",
                r,b,sample->total.requested,sample->total.buffer,sample->total.reserved,sample->total.peak_reserved,
                sample->total.count,sample->total.device_local,sample->total.host_visible,sample->buffer_failures);
        for (int i=0;i<GPU_MEM_ROLE_COUNT;i++) {
            const GpuAllocation *a=&sample->role[i];
            if (!a->requested && !a->buffer && !a->reserved && !a->peak_reserved && !a->count) continue;
            fprintf(f,"GPU_EVIDENCE_ROLE role=%s boundary=%s name=%s requested=%" PRIu64
                      " buffer=%" PRIu64 " reserved=%" PRIu64 " peak=%" PRIu64
                      " at_peak=%" PRIu64 " count=%" PRIu64 " device_local=%" PRIu64
                      " host_visible=%" PRIu64 "\n",
                    r,b,names[i],a->requested,a->buffer,a->reserved,a->peak_reserved,
                    sample->at_peak[i],a->count,a->device_local,a->host_visible);
        }
    } else {
        fprintf(f,"GPU_EVIDENCE_TOTAL role=%s boundary=%s allocation_metrics=unknown\n",r,b);
    }

    for (uint32_t i=0;i<sample->heap_count && i<GPU_MAX_HEAPS;i++) {
        const GpuHeapSnapshot *h=&sample->heaps[i];
        fprintf(f,"GPU_EVIDENCE_HEAP role=%s boundary=%s index=%" PRIu32
                  " class=%" PRIu32 " size=%" PRIu64,r,b,i,h->classification,h->size);
        if (sample->budget_known) fprintf(f," budget=%" PRIu64 " usage=%" PRIu64,h->budget,h->usage);
        else fputs(" budget=unknown usage=unknown",f);
        if (sample->accounting_valid)
            fprintf(f," owned=%" PRIu64 " owned_peak=%" PRIu64 "\n",h->owned.reserved,h->owned.peak_reserved);
        else fputs(" owned=unknown owned_peak=unknown\n",f);
    }

    if (sample->plan_known) {
        fprintf(f,"GPU_EVIDENCE_PLAN role=%s boundary=%s requested_layers=%d"
                  " requested_expert_layers=%d requested_cache_mib=%d planned_layers=%d"
                  " planned_slots=%d planned_bytes=%" PRIu64 " plan_limit=%" PRIu64 "\n",
                r,b,sample->requested_layers,sample->requested_expert_layers,sample->requested_cache_mib,
                sample->planned_layers,sample->planned_slots,sample->planned_bytes,sample->plan_limit);
    } else {
        fprintf(f,"GPU_EVIDENCE_PLAN role=%s boundary=%s status=unknown\n",r,b);
    }
    if (sample->layers_ready) {
        fprintf(f,"GPU_EVIDENCE_PLACEMENT role=%s boundary=%s layers=[%d,%d)/%d"
                  " whole_expert_layers=%d prefill_only=%d\n",
                r,b,sample->first_layer,sample->end_layer,sample->model_layers,sample->whole_expert_layers,sample->prefill_only);
    } else {
        fprintf(f,"GPU_EVIDENCE_PLACEMENT role=%s boundary=%s status=not_ready\n",r,b);
    }
    fprintf(f,"GPU_EVIDENCE_ROUTE role=%s boundary=%s head_attempted=%d head_ready=%d"
              " head_served=%d draft_ready=%d layer_calls=%" PRId64 " kv_positions=%d\n",
            r,b,sample->head_attempted,sample->head_ready,sample->head_served,sample->draft_ready,sample->layer_calls,sample->kv_positions);
    fprintf(f,"GPU_EVIDENCE_CACHE role=%s boundary=%s slots=%d used=%d mapped=%d"
              " pending=%d submitted=%d lent=%d\n",
            r,b,sample->cache_slots,sample->cache_used,sample->cache_mapped,sample->cache_pending,sample->cache_submitted,sample->cache_lent);
    fprintf(f,"GPU_EVIDENCE_OPS role=%s boundary=%s failed=%d result=%" PRId32
              " projections=%" PRIu64 " conv=%" PRIu64 " attention=%" PRIu64 " ffn=%" PRIu64 "\n",
            r,b,sample->operation_failed,sample->failure_result,sample->projections,sample->convolutions,sample->attention_projections,sample->feed_forwards);
    fprintf(f,"GPU_EVIDENCE_EXECUTION role=%s boundary=%s replay_calls=%" PRId64
              " grouped_gpu=%" PRId64 " grouped_cpu=%" PRId64 " kv_format=%d head_format=%d"
              " op_storage=%d layer_formats=0x%" PRIx64 " draft_formats=0x%" PRIx64 "\n",
            r,b,sample->replay_calls,sample->grouped_gpu_uses,sample->grouped_cpu_uses,sample->kv_format,
            sample->head_format,sample->op_storage_format,sample->layer_formats,sample->draft_formats);
    if (sample->traffic_known) {
        fprintf(f,"GPU_EVIDENCE_COPIES role=%s boundary=%s staged_recorded=%" PRIu64
                  " local_recorded=%" PRIu64 " physical_bytes=unknown\n",r,b,sample->staged_recorded,sample->local_recorded);
        fprintf(f,"GPU_EVIDENCE_TRAFFIC role=%s boundary=%s upload_requested=%" PRIu64
                  " recorded_in=%" PRIu64 " recorded_out=%" PRIu64 " submits=%" PRIu64
                  " side_submits=%" PRIu64 " submit_fail=%" PRIu64 " waits=%" PRIu64
                  " wait_fail=%" PRIu64 " submit_seconds=%.6f wait_seconds=%.6f\n",
                r,b,sample->upload_requested,sample->recorded_in,sample->recorded_out,sample->submits,sample->side_submits,
                sample->submit_fail,sample->waits,sample->wait_fail,sample->submit_seconds,sample->wait_seconds);
    } else {
        fprintf(f,"GPU_EVIDENCE_TRAFFIC role=%s boundary=%s status=unknown\n",r,b);
    }
}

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
