#include "auto_candidates.h"
#include "platform.h"
#include <string.h>

typedef struct {
    const Hardware *hw;
    const ModelMeta *meta;
    const AutoInputs *in;
    TuneSet *set;
    FILE *log;
} Search;

/* GPU totals are lower bounds even on devices exposing a budget. Leave
   driver headroom and require exact placement when the trial actually loads. */
static const char *price(Search *s, TunePlan p, AutoCosts *c) {
    AutoFit f=auto_tune_price(s->hw,s->meta,s->in,p,c);
    if (f==AUTO_FIT_UNSUPPORTED) return "pin, admission or unsupported layout";
    if (f==AUTO_FIT_INFEASIBLE) return "memory limit";
    if (!c->capacity_known || !c->available_known ||
        (c->bytes.unknown & ~(unsigned)MODEL_MEM_DEVICE)) return "unpriced allocation";
    if (c->shared_peak > c->host_available-c->host_available/10) return "host reserve";
    if (p.layers) {
        if (!s->in->device || !s->in->device->budget || !c->device_ceiling)
            return "missing GPU budget";
        if (c->bytes.device+c->bytes.device_growth > c->device_ceiling/5*4)
            return "GPU reserve including driver overhead";
        if (c->decode_gpu_layers!=p.layers) return "different layer placement";
    }
    if (s->set->count && s->set->items[0].cost.bytes.kv_format!=c->bytes.kv_format)
        return "changes KV precision";
    if (p.repack && !s->in->model.repack && !c->bytes.kernel_repack) return "no eligible repack";
    return NULL;
}

static int offer(Search *s,TunePlan p) {
    TuneSet *v=s->set;
    for (int i=0;i<v->count;i++) if (auto_tune_equal(p,v->items[i].plan)) return i;
    if (v->count==TUNE_MAX) return -1;
    AutoCosts cost;
    const char *reason=price(s,p,&cost);
    if (!reason) for (int i=0;i<v->count;++i) {
        TunePlan equivalent=v->items[i].plan;
        equivalent.batch=p.batch;
        if (auto_tune_equal(p,equivalent) &&
            cost.bytes.batch_rows==v->items[i].cost.bytes.batch_rows) return i;
    }
    if (s->log) fprintf(s->log,"tune: %s threads=%d batch=%d repack=%d layers=%d experts=%d cache_MiB=%d%s%s\n",
            reason?"reject":"candidate",p.threads,p.batch,p.repack,p.layers,p.experts,p.cache_mb,
            reason?" reason=":"",reason?reason:"");
    if (reason) { ++v->rejected; return -1; }
    v->items[v->count]=(TuneCandidate){p,cost};
    return v->count++;
}

void auto_candidates(const Hardware *hw,const ModelMeta *meta,const AutoInputs *in,
                     TuneSet *set,FILE *log) {
    memset(set,0,sizeof *set);
    if (!hw || !meta || !in || !in->admission) return;
    const ModelFileInfo *fi=model_meta_info(meta);
    const ModelOptions *o=&in->model;
    TunePlan base={in->threads,o->batch,o->repack,in->layers.value,o->gpu_experts,o->gpu_expert_cache};
    Search s={hw,meta,in,set,log};
    if (offer(&s,base)<0) return;
    TunePlan cpu=base;
    cpu.layers=cpu.experts=cpu.cache_mb=0;
    int control=offer(&s,cpu);
    int gpu=base.layers?0:-1;
    if ((in->admission->allowed&AUTO_GPU_DECODE) && in->layers.origin<AUTO_SRC_PROFILE &&
        hw->has_gpu && hw->gpu.budget && in->device) {
        TunePlan q=base;
        if (in->experts_origin<AUTO_SRC_PROFILE || in->model.gpu_experts<0) q.experts=0;
        if (in->expert_cache_origin<AUTO_SRC_PROFILE || in->model.gpu_expert_cache<0) q.cache_mb=0;
        int lo=q.experts>0?q.experts-1:0,hi=fi->layers;
        /* Locate a useful boundary, not an assumption of optimality. */
        for (int k=0;k<12 && lo<hi;k++) {
            int mid=lo+(hi-lo+1)/2;
            AutoCosts c;
            q.layers=mid;
            if (price(&s,q,&c)) hi=mid-1; else lo=mid;
        }
        if (lo>0 && lo>=q.experts) {
            q.layers=lo;
            int edge=offer(&s,q);
            if (edge>=0) gpu=edge;
            q.layers=(lo+1)/2;
            offer(&s,q);
            if (lo>1) { q.layers=lo-1; offer(&s,q); }
        } else {
            q.layers=1; offer(&s,q);
        }
    }
    /* Compare placement at the same layer split and budget. The price delta
       of a complete final expert layer bounds the hot-cache alternative. */
    if (gpu>=0 && fi->experts && (in->experts_origin<AUTO_SRC_PROFILE || in->model.gpu_experts<0) &&
        (in->expert_cache_origin<AUTO_SRC_PROFILE || in->model.gpu_expert_cache<0)) {
        TunePlan none=set->items[gpu].plan;
        none.experts=none.cache_mb=0;
        int z=offer(&s,none);
        if (z>=0) {
            TunePlan resident=none; resident.experts=1;
            int r=offer(&s,resident);
            if (r>=0) {
                uint64_t a=set->items[z].cost.bytes.device,b=set->items[r].cost.bytes.device;
                uint64_t mb=b>a?(b-a)>>20:0;
                if (mb && mb<=32768) {
                    TunePlan hot=none; hot.cache_mb=(int)mb;
                    offer(&s,hot);
                }
            }
        }
    }
    /* A pool created for the isolated-device comparison is already fixed. */
    TunePlan p=control>=0?cpu:base;
    if (!in->pool_fixed && in->threads_origin<AUTO_SRC_PROFILE) {
        TuneTopology t; tune_topology(&t);
        int widths[]={t.physical,base.threads-1,(base.threads+1)/2,t.logical};
        for (int i=0;i<4;i++) if (widths[i]>0 && widths[i]<=256) {
            TunePlan q=p; q.threads=widths[i]; offer(&s,q);
        }
    }
    if (control>=0 && in->repack_origin<AUTO_SRC_PROFILE) {
        TunePlan q=cpu; q.repack=!q.repack; offer(&s,q);
    }
    if (in->batch.origin<AUTO_SRC_PROFILE) {
        TunePlan q=base;
        q.batch=base.batch>64?64:128; offer(&s,q);
        q.batch=32; offer(&s,q);
    }
    if(log) fprintf(log,"tune: %d legal plans, %d rejected, %d boundary probes maximum\n",
                    set->count,set->rejected,12);
}
