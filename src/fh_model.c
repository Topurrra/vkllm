/* Private FlashHead execution context. One immutable map, one worker pool,
   one optional private Vulkan device. No dependency on text-model state. */
#include "fh_model.h"
#include "tensor_projection.h"
#include "fh_wan.h"
#include "fh_pro_schema.h"
#include "vk_alloc.h"
#include "operations/public/cpu_caps.h"
#include "operations/public/quant_math.h"
#include "operations/public/vector_math.h"
#include "platform.h"
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const FHGraph graphs[] = {
    {"Lite","FH01",1245,UINT64_C(0x18222bc7a15dd380),8,16,128,1,1280,
     fh_vae_reference,fh_vae_encode,fh_vae_decode},
    {"Pro","FH02",FH_PRO_COUNT,FH_PRO_SCHEMA,4,64,16,2,3072,
     fh_wan_reference,fh_wan_encode,fh_wan_decode}
};
typedef struct { uint64_t seed; float spare; int paired; } Noise;
struct FH {
    MappedFile map;
    const FHGraph *graph;
    FHTensor *tensors;
    VkWorkBudget work;
    int segments, automatic, threads;
    SysMemorySnapshot host;
    uint64_t host_limit, workspace_estimate, gpu_budget;
    int gpu_index, integrated;
    char gpu_status[256];
    ComputeDevice *gpu;
    int required;
    Noise diffusion, posterior;
    char error[256];
    unsigned gpu_calls, cpu_calls;
    int persistent, cached_gpu;
    float *cached_rgb, *cached_reference;
    Noise cached_posterior;
    unsigned flags, cached_flags;
    unsigned long long attention_ops, conv_ops, ffn_ops, half_ops, skipped_ops;
    double start_time, stage_time, last_progress, chunk_time;
    int cache_hit;
    FHModelRuntimeHooks hooks;
};

const FHGraph *fh_graph(const FH *f) { return f->graph; }
int fh_segmented(const FH *f) { return f->segments; }
void *fh_resize(FH *f, void *ptr, size_t bytes) { return vk_work_resize(&f->work,ptr,bytes); }
void *fh_alloc(FH *f, size_t bytes) { return fh_resize(f,NULL,bytes); }
void *fh_zero(FH *f, size_t count, size_t bytes) {
    if (!bytes || count>SIZE_MAX/bytes) return NULL;
    void *p=fh_alloc(f,count*bytes);
    if (p) memset(p,0,count*bytes);
    return p;
}
void fh_free(void *ptr) { vk_work_free(ptr); }

static volatile sig_atomic_t interrupted;
static void stop_render(int sig) { (void)sig; interrupted = 1; }
int fh_cancelled(FH *f) { return interrupted || f->error[0]; }

static void fh_gpu_evidence(FH *f,const char *phase) {
    if (f->hooks.evidence) f->hooks.evidence(phase,f->gpu);
}

const char *fh_model_error(const FH *f) { return f->error; }

enum { FH_NO_PROGRESS=256 };

void fh_progress_reset(FH *f) {
    f->start_time=f->stage_time=f->last_progress=f->chunk_time=now_sec();
    f->attention_ops=f->conv_ops=f->ffn_ops=f->half_ops=f->skipped_ops=0;
    f->cache_hit=0;
}

void fh_chunk(FH *f,FHEvent event,int chunk,int total) {
    if (f->flags & FH_NO_PROGRESS) return;
    double now=now_sec(), elapsed=now-f->start_time;
    switch (event) {
        case FH_CHUNK_START:
            f->chunk_time=now;
            fprintf(stderr,"FlashHead: chunk %d/%d, audio and denoising (%.1fs elapsed)\n",
                    chunk,total,elapsed);
            break;
        case FH_DECODE_START:
            fprintf(stderr,"FlashHead: chunk %d, decoding (%.1fs elapsed)\n",chunk,elapsed);
            break;
        case FH_DECODE_DONE:
            fprintf(stderr,"FlashHead: chunk %d, decoded (%.1fs elapsed)\n",chunk,elapsed);
            break;
        case FH_CHUNK_DONE:
            fprintf(stderr,"FlashHead: finished chunk %d/%d in %.1fs\n",chunk,total,now-f->chunk_time);
            break;
    }
}

void fh_progress(FH *f,const char *stage,int completed,int total) {
    if ((f->flags & FH_NO_PROGRESS) || total<1 || completed<0 || completed>total) return;
    double now=now_sec();
    if (!completed) f->stage_time=now;
    if (completed && completed<total && now-f->last_progress<3.0) return;
    fprintf(stderr,"FlashHead: %s %d/%d (%.0f%%), %.1fs elapsed",stage,completed,total,
            100.0*completed/total,now-f->start_time);
    /* This is a stage estimate. VAE layers operate at different resolutions. */
    if (completed==total)
        fprintf(stderr,", stage %.2fs",now-f->stage_time);
    else if (completed>=2 && now>f->stage_time)
        fprintf(stderr,", stage ETA ~%.0fs",(now-f->stage_time)*(total-completed)/completed);
    fputc('\n',stderr);
    f->last_progress=now;
}

static void fh_report_ops(FH *f) {
    fprintf(stderr,"FlashHead: accelerated attention+projection %llu, convolution %llu, "
            "resident FFN %llu, FP16 projections %llu, reference fallbacks %llu\n",
            f->attention_ops,f->conv_ops,f->ffn_ops,f->half_ops,f->skipped_ops);
    if (f->persistent) fprintf(stderr,"FlashHead: portrait cache %s\n",f->cache_hit ? "hit" : "miss");
}

int fh_fail(FH *f, const char *fmt, ...) {
    if (!f->error[0]) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(f->error, sizeof f->error, fmt, args);
        va_end(args);
    }
    return -1;
}

static int read_directory(FH *f) {
    if (f->map.size<64) return -1;
    for (size_t i=0; i<sizeof graphs/sizeof graphs[0]; ++i)
        if (!memcmp(f->map.base+12,graphs[i].family,4)) f->graph=graphs+i;
    const FHGraph *g=f->graph;
    if (!g || !(f->tensors=calloc(g->count,sizeof *f->tensors))) return -1;
    return v5_directory(f->map.base,f->map.size,g->family,g->count,g->schema,1,f->tensors);
}

const FHTensor *fh_tensor(FH *f, const char *name) {
    const FHTensor *t=v5_lookup(f->map.base,f->tensors,f->graph->count,name);
    if (!t) fh_fail(f,"missing tensor %s",name);
    return t;
}

float fh_value(const FHTensor *t, size_t i) {
    return t->half ? f16_to_f32(((const uint16_t *)t->data)[i]) : ((const float *)t->data)[i];
}
int fh_read(FH *f, const char *name, float *dst, size_t n) {
    const FHTensor *t = fh_tensor(f,name);
    if (!t || !dst || t->n!=n) return fh_fail(f,"incorrect size for %s",name);
    if (!t->half) memcpy(dst,t->data,n*sizeof(float));
    else for (size_t i=0; i<n; i++) dst[i]=fh_value(t,i);
    return 0;
}

static double uniform(Noise *f) {
    uint64_t z = (f->seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z = (z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return ((double)((z^(z>>31))>>12)+0.5)*0x1p-52;
}
static float normal(Noise *f) {
    if (f->paired) { f->paired=0; return f->spare; }
    double radius=sqrt(-2*log(uniform(f)));
    double angle=6.283185307179586*uniform(f);
    f->spare=(float)(radius*sin(angle));
    f->paired=1;
    return (float)(radius*cos(angle));
}

static int fh_op_cancel(void *ctx) { return fh_cancelled((FH *)ctx); }

static int multiply(FH *f, Projection m, const float *b, int immutable) {
    if (fh_cancelled(f)) return fh_fail(f,"render interrupted");
    int done=0;
    if (f->gpu && !(m.in%4) && (uint64_t)m.rows*m.out*m.in >= 262144) {
        char err[200]={0};
        if (immutable && m.w.half && (f->flags & GPU_OP_FP16)) {
            int half_rc=f->hooks.ops->project(f->gpu,m.w.data,1,1,m.x,m.y,m.rows,m.in,m.out,
                                    1,fh_op_cancel,f,err,sizeof err);
            if (fh_cancelled(f)) return fh_fail(f,"render interrupted");
            if (f->hooks.ops->failed(f->gpu)) return fh_fail(f,"Vulkan failed: %s",err);
            if (!half_rc && !projection_check(&m)) {
                ++f->half_ops; ++f->gpu_calls; done=1;
            } else {
                ++f->skipped_ops;
                if (half_rc<=0) {
                    f->flags &= ~GPU_OP_FP16;
                    fprintf(stderr,"FlashHead: disabling FP16 (%s), retrying in F32.\n",
                            *err ? err : "projection check failed");
                }
                err[0]=0;
            }
        }
        if (!done) {
            int rc=f->hooks.ops->project(f->gpu,m.w.data,m.w.half,immutable,m.x,m.y,m.rows,m.in,m.out,
                               0,fh_op_cancel,f,err,sizeof err);
            if (fh_cancelled(f)) return fh_fail(f,"render interrupted");
            if (!rc && !projection_check(&m)) { done=1; f->gpu_calls++; }
            else if (rc>0 && !f->required) {
                /* A workspace limit on this shape does not invalidate the device. */
                ++f->skipped_ops;
            } else {
                ++f->skipped_ops;
                if (f->hooks.ops->failed(f->gpu)) return fh_fail(f,"Vulkan failed: %s",err);
                fh_gpu_evidence(f,"abandon");
                f->hooks.ops->close(f->gpu);
                f->gpu=NULL;
                const char *reason=err[0] ? err : "projection disagrees with CPU or is non-finite";
                if (f->required) return fh_fail(f,"Vulkan failed: %s",reason);
                fprintf(stderr,"FlashHead Vulkan: %s. Recomputing on CPU.\n",reason);
            }
        }
    }
    if (!done) {
        ProjectionStatus status=projection_cpu(&m,&interrupted);
        if (status!=PROJECTION_OK)
            return fh_fail(f,status==PROJECTION_CANCELLED?"render interrupted":"invalid CPU projection");
        f->cpu_calls++;
    }
    if (interrupted) return fh_fail(f,"render interrupted");
    return projection_finish(&m,b) ? fh_fail(f,"non-finite projection result") : 0;
}
int fh_linear(FH *f, float *y, const float *x, const char *weight, const char *bias,
              int rows, int in, int out) {
    const FHTensor *w=fh_tensor(f,weight), *b=bias ? fh_tensor(f,bias) : NULL;
    if (!w || rows<=0 || in<=0 || out<=0 || w->ndim<2 || w->shape[0]!=out || w->n!=(size_t)in*out)
        return fh_fail(f,"invalid projection shape for %s",weight);
    if (bias && (!b || b->half || b->ndim!=1 || b->n!=(size_t)out))
        return fh_fail(f,"invalid bias shape for %s",bias);
    const size_t element=w->half ? sizeof(uint16_t) : sizeof(float);
    Projection m;
    if (w->n>SIZE_MAX/element ||
        projection_bind(&m,w->data,w->n*element,w->half,x,y,rows,in,out)!=PROJECTION_OK)
        return fh_fail(f,"invalid or overflowing projection shape");
    return multiply(f,m,b ? b->data : NULL,1);
}
int fh_matmul(FH *f, float *y, const float *x, const float *w, const float *b,
              int rows, int in, int out) {
    Projection m;
    if (projection_bind_f32(&m,w,x,y,rows,in,out)!=PROJECTION_OK) return fh_fail(f,"invalid projection");
    return multiply(f,m,b,0);
}

static int op_result(FH *f,int rc,const char *name,const char *err,unsigned long long *counter) {
    if (fh_cancelled(f)) return fh_fail(f,"render interrupted during %s",name);
    if (!rc) { ++*counter; return 0; }
    ++f->skipped_ops;
    if (rc>0) return 1;  /* Unsupported shape or workspace. Keep the previous implementation. */
    if (f->hooks.ops->failed(f->gpu)) return fh_fail(f,"Vulkan %s failed: %s",name,err);
    fh_gpu_evidence(f,"abandon");
    f->hooks.ops->close(f->gpu);
    f->gpu=NULL;
    if (f->required) return fh_fail(f,"Vulkan %s: %s",name,*err ? err : "validation failed");
    fprintf(stderr,"FlashHead: Vulkan %s failed (%s). Recomputing on CPU.\n",
            name,*err ? err : "validation failed");
    return 1;
}

int fh_conv3d(FH *f,float *dst,const float *src,const char *weight,const char *bias,const Conv3D *shape) {
    if (!f->gpu || !(f->flags & GPU_OP_CONV)) return 1;
    if (!shape || !weight || !bias || !dst || !src || dst==src) return fh_fail(f,"invalid convolution arguments");
    const FHTensor *w=fh_tensor(f,weight), *b=fh_tensor(f,bias);
    if (!w || !b || b->half || b->ndim!=1 || b->shape[0]!=shape->out_channels ||
        w->ndim!=5 || w->shape[0]!=shape->out_channels || w->shape[1]!=shape->in_channels ||
        w->shape[2]!=shape->kernel || w->shape[3]!=shape->kernel || w->shape[4]!=shape->kernel)
        return fh_fail(f,"invalid convolution tensors for %s",weight);
    char err[192]={0};
    Conv3D op=*shape;
    op.host_work=&f->work;
    int rc=f->hooks.ops->conv3d(f->gpu,dst,src,w->data,w->half,b->data,&op,fh_op_cancel,f,err,sizeof err);
    return op_result(f,rc,"convolution",err,&f->conv_ops);
}

/* A single shared CPU path covers separate Wav2Vec2 projections and the
   interleaved 384-wide spatial head. The Vulkan tile supports <=128 lanes.
   The denoiser keeps its separately packed, long-sequence implementation. */
enum { ATTENTION_MAX_KEYS=4096, ATTENTION_TILE=8 };
typedef struct {
    FH *f;
    const float *q, *k, *v;
    float *out;
    int rows, stride, heads, dim;
    float scale;
} FHAttention;

static void attention_tile(void *ctx,int task,int thread) {
    (void)thread;
    FHAttention *a=ctx;
    int off=(task%a->heads)*a->dim;
    int first=(task/a->heads)*ATTENTION_TILE;
    float scores[ATTENTION_MAX_KEYS];
    for (int i=first; i<first+ATTENTION_TILE && i<a->rows; ++i) {
        if (fh_cancelled(a->f)) return;
        const float *q=a->q+(size_t)i*a->stride+off;
        for (int j=0; j<a->rows; j+=4)
            dot4_f32(a->k+(size_t)j*a->stride+off,a->stride,q,a->dim,scores+j);
        float peak=-INFINITY, den=0;
        for (int j=0; j<a->rows; ++j) peak=fmaxf(peak,scores[j]);
        for (int j=0; j<a->rows; ++j) {
            scores[j]=expf((scores[j]-peak)*a->scale);
            den+=scores[j];
        }
        float *dst=a->out+(size_t)i*a->heads*a->dim+off;
        memset(dst,0,a->dim*sizeof(float));
        for (int j=0; j<a->rows; ++j)
            axpy_f32(dst,scores[j]/den,a->v+(size_t)j*a->stride+off,a->dim);
    }
}

int fh_attention_cpu(FH *f,float *out,const float *q,const float *k,const float *v,
                     int rows,int stride,int heads,int dim) {
    if (!out || !q || !k || !v || rows<1 || rows>ATTENTION_MAX_KEYS || rows%4 ||
        heads<1 || heads>1024 || dim<1 || dim>INT32_MAX/heads || stride<heads*dim)
        return fh_fail(f,"unsupported CPU attention shape");
    FHAttention args={f,q,k,v,out,rows,stride,heads,dim,1.f/sqrtf((float)dim)};
    pool_run(attention_tile,&args,heads*((rows+ATTENTION_TILE-1)/ATTENTION_TILE));
    return fh_cancelled(f) ? fh_fail(f,"CPU attention interrupted") : 0;
}

static int projection_pair(FH *f,const char *weight,const char *bias,int in,int out,
                           const FHTensor **w,const float **b) {
    const FHTensor *a=fh_tensor(f,weight), *v=fh_tensor(f,bias);
    if (!a || !v || v->half || v->ndim!=1 || v->shape[0]!=out || a->ndim!=2 ||
        a->shape[0]!=out || a->shape[1]!=in) return fh_fail(f,"invalid projection tensors for %s",weight);
    *w=a; *b=v->data;
    return 0;
}

int fh_attention_project(FH *f,float *dst,const float *q,const float *k,const float *v,
                         int groups,int queries,int keys,int heads,int dim,const char *weight,const char *bias) {
    if (!f->gpu || !(f->flags & GPU_OP_ATTENTION)) return 1;
    const FHTensor *w;
    const float *b;
    if (dim<1 || heads<1 || heads>INT32_MAX/dim || !weight || !bias)
        return fh_fail(f,"invalid attention shape");
    if (projection_pair(f,weight,bias,dim*heads,dim*heads,&w,&b)) return -1;
    char err[192]={0};
    int rc=f->hooks.ops->attention_project(f->gpu,dst,q,k,v,groups,queries,keys,heads,dim,
                                 w->data,w->half,b,fh_op_cancel,f,err,sizeof err);
    return op_result(f,rc,"attention",err,&f->attention_ops);
}

int fh_gelu_ffn(FH *f,float *dst,const float *src,int rows,int width,int hidden,
                const char *up,const char *up_bias,const char *down,const char *down_bias) {
    if (!f->gpu || !(f->flags & GPU_OP_FFN)) return 1;
    const FHTensor *u,*d;
    const float *ub,*db;
    if (projection_pair(f,up,up_bias,width,hidden,&u,&ub) ||
        projection_pair(f,down,down_bias,hidden,width,&d,&db)) return -1;
    char err[192]={0};
    int rc=f->hooks.ops->gelu_ffn(f->gpu,src,dst,rows,width,hidden,u->data,u->half,ub,
                        d->data,d->half,db,fh_op_cancel,f,err,sizeof err);
    return op_result(f,rc,"GELU feed-forward",err,&f->ffn_ops);
}

/* The package is mapped, not committed. Charge it once at full size for
   admission. This is a working-set policy, not a predicted process RSS. */
static int plan_host(FH *f, int limit_mib, int threads) {
    sys_memory_snapshot(&f->host);
    const FHGraph *g=f->graph;
    uint64_t limit=(uint64_t)limit_mib<<20;
    int available=(f->host.valid & SYS_MEM_HOST_AVAILABLE)!=0;
    if (f->automatic && available) {
        uint64_t allowed=f->host.host_available_bytes-f->host.host_available_bytes/5;
        if (!limit || allowed<limit) limit=allowed;
        if (!limit) return fh_fail(f,"no available host memory");
    }
    f->host_limit=limit;
    /* A window retains RGB, overlap, latents, audio and the optional cache.
       Allow for the largest graph stage. Estimates guide Auto only. The
       allocator enforces actual live tensor bytes even on unmeasured devices. */
    uint64_t frame=(uint64_t)FH_SIDE*FH_SIDE*3*sizeof(float);
    uint64_t fixed=frame*(FH_FRAMES+5+2+f->persistent)
        +(uint64_t)fh_latent_size(g)*(fh_latent_frames(g)*(2+f->persistent)+2)*sizeof(float)
        +(32ull<<20);
    uint64_t dit=fh_dit_cost(g).host, vae=(uint64_t)g->vae_reserve_mib<<20;
    f->workspace_estimate=fixed+(dit>vae ? dit : vae);
    if (limit) {
        if (limit<=f->map.size || limit-f->map.size>SIZE_MAX)
            return fh_fail(f,"model exceeds host memory budget");
        f->work.limit=(size_t)(limit-f->map.size);
        if (f->work.limit<fixed || f->work.limit<dit+frame*FH_FRAMES)
            return fh_fail(f,"insufficient memory for video window and denoiser");
    }
    f->threads=threads ? threads : cpu_count();
    if (f->threads<1) f->threads=1;
    if (f->automatic && !threads && f->threads>2) --f->threads; /* leave room for the client */
    if (f->automatic || limit_mib) {
        fprintf(stderr,"FlashHead: mapped %llu MiB, estimated tensor workspace %llu MiB, ",
                (unsigned long long)(f->map.size>>20),(unsigned long long)(f->workspace_estimate>>20));
        if (limit) fprintf(stderr,"combined budget %llu MiB.\n",(unsigned long long)(limit>>20));
        else fputs("host headroom unknown.\n",stderr);
        if (limit && f->work.limit<f->workspace_estimate)
            fputs("FlashHead: tight workspace, render can stop at the allocation limit.\n",stderr);
    }
    return 0;
}

static int open_device(FH *f,int index) {
    FHModelDeviceRequest request={
        .device=index, .required=f->required, .automatic=f->automatic,
        .mixed_f16=f->map.base[20]!=0, .flags=f->flags, .host_limit=f->host_limit,
        .work_limit=f->work.limit, .workspace_estimate=f->workspace_estimate,
        .cost=fh_dit_cost(f->graph)
    };
    FHModelDeviceResult r={0};
    if (!f->hooks.open || !f->hooks.ops) return fh_fail(f,"missing device provider");
    if (f->hooks.open(&request,&r)) return fh_fail(f,"Vulkan unavailable: %s",r.status);
    f->gpu=r.handle;
    f->gpu_index=r.index;
    f->gpu_budget=r.budget;
    f->integrated=r.integrated;
    f->flags=r.enabled;
    snprintf(f->gpu_status,sizeof f->gpu_status,"%s",r.status);
    return 0;
}

int fh_reference_cached(FH *f, const float *rgb, float *reference) {
    size_t pixels=(size_t)FH_SIDE*FH_SIDE*3*sizeof(float);
    size_t latents=(size_t)fh_latent_frames(f->graph)*fh_latent_size(f->graph)*sizeof(float);
    int backend=f->gpu!=NULL;
    unsigned flags=f->flags;
    unsigned long long skipped=f->skipped_ops;
    if (f->cached_reference && f->cached_gpu==backend && f->cached_flags==flags &&
        !memcmp(rgb,f->cached_rgb,pixels)) {
        memcpy(reference,f->cached_reference,latents);
        f->posterior=f->cached_posterior;
        f->cache_hit=1;
        return 0;
    }
    if (f->graph->reference(f,rgb,reference)) return -1;
    if (f->persistent && (!f->work.limit || f->work.limit>=f->workspace_estimate) &&
        (f->gpu!=NULL)==backend && f->flags==flags && f->skipped_ops==skipped) {
        if (!f->cached_rgb) f->cached_rgb=fh_alloc(f,pixels);
        if (!f->cached_reference && f->cached_rgb) f->cached_reference=fh_alloc(f,latents);
        if (!f->cached_reference) { fh_free(f->cached_rgb); f->cached_rgb=NULL; }
        if (f->cached_reference) {
            memcpy(f->cached_rgb,rgb,pixels);
            memcpy(f->cached_reference,reference,latents);
            f->cached_posterior=f->posterior;
            f->cached_gpu=backend;
            f->cached_flags=flags;
        }
    }
    return 0;
}

int fh_model_render(FH *f, const char *portrait, const char *audio, const char *video, int seed) {
    signal(SIGINT,stop_render);
    f->posterior=(Noise){.seed=UINT64_C(0x534f554c0000002a)};
    f->gpu_calls=f->cpu_calls=0;
    fh_progress_reset(f);
    int rc=fh_render(f,portrait,audio,video,seed);
    if (sys_memory_reporting())
        fprintf(stderr,"MEMORY_VIDEO units=bytes mapped=%llu workspace_estimate=%llu"
                " tracked_tensor_peak=%llu tracked_tensor_live=%llu\n",
                (unsigned long long)f->map.size,(unsigned long long)f->workspace_estimate,
                (unsigned long long)f->work.peak,(unsigned long long)f->work.live);
    if (sys_memory_reporting()) fh_gpu_evidence(f,"turn-end");
    sys_memory_report("video","turn-end");
    fprintf(stderr,"FlashHead: %u Vulkan projections, %u CPU projections\n",f->gpu_calls,f->cpu_calls);
    fh_report_ops(f);
    fprintf(stderr,"FlashHead: peak tracked tensor bytes %llu, retained %llu (mapping separate)\n",
            (unsigned long long)f->work.peak,(unsigned long long)f->work.live);
    return rc;
}

int fh_model_validate(const char *path, char *error, size_t error_capacity) {
    if (error && error_capacity) error[0] = 0;
    if (!path || !*path) {
        if (error && error_capacity) snprintf(error,error_capacity,"missing model path");
        return -1;
    }
    FH check={0};
    if (map_file(path,&check.map)) {
        if (error && error_capacity) snprintf(error,error_capacity,"cannot open model");
        return -1;
    }
    int bad=read_directory(&check);
    free(check.tensors);
    unmap_file(&check.map);
    if (bad && error && error_capacity)
        snprintf(error,error_capacity,"unsupported or incomplete model directory");
    return bad ? -1 : 0;
}

FH *fh_model_open(const char *path, const FHModelOptions *options,
                  char *error, size_t error_capacity) {
    if (error && error_capacity) error[0] = 0;
    if (!path || !*path || !options) {
        if (error && error_capacity) snprintf(error,error_capacity,"invalid model options");
        return NULL;
    }
    FH *f = calloc(1,sizeof *f);
    if (!f) {
        if (error && error_capacity) snprintf(error,error_capacity,"model allocation failed");
        return NULL;
    }
    f->required=options->gpu<0 || options->device>=0;
    f->flags=options->operations;
    f->persistent=options->persistent;
    f->segments=options->segments;
    f->automatic=options->automatic;
    f->hooks=options->hooks;
    f->gpu_index=-1;
    if (map_file(path,&f->map)) {
        snprintf(f->error,sizeof f->error,"cannot open %s",path);
        goto failed;
    }
    if (read_directory(f)) {
        fh_fail(f,"expected a complete supported FlashHead VKLLM001 v5 file");
        goto failed;
    }
    signal(SIGINT,stop_render);
    if (plan_host(f,options->limit_mib,options->threads)) goto failed;
    if (options->gpu && open_device(f,options->device)) goto failed;
    if (!options->gpu) strcpy(f->gpu_status,"CPU pinned");
    if (!f->gpu) f->flags &= ~GPU_OP_ALL;
    kernels_init();
    pool_init(f->threads);
    sys_memory_report("video","load");
    if (!options->diagnostics) fprintf(stderr,"FlashHead %s: %s, %d CPU threads, %s weights\n",f->graph->name,
            f->gpu ? f->hooks.ops->name(f->gpu) : "CPU",pool_size(),f->map.base[20] ? "mixed F16" : "F32");
    return f;
failed:
    if (error && error_capacity)
        snprintf(error,error_capacity,"%s",f->error[0] ? f->error : "model load failed");
    fh_model_close(f);
    return NULL;
}

int fh_model_info(const FH *f, FHModelInfo *info) {
    if (!f || !info) return -1;
    memset(info,0,sizeof *info);
    snprintf(info->family,sizeof info->family,"%s",f->graph->family);
    snprintf(info->variant,sizeof info->variant,"%s",f->graph->name);
    snprintf(info->gpu_status,sizeof info->gpu_status,"%s",f->gpu ? "opened" : f->gpu_status);
    if (f->gpu) snprintf(info->gpu_name,sizeof info->gpu_name,"%s",f->hooks.ops->name(f->gpu));
    info->cpu_isa=cpu_isa_name();
    info->threads=pool_size();
    info->automatic=f->automatic;
    info->mixed_f16=f->map.base[20]!=0;
    info->gpu_present=f->gpu!=NULL;
    info->gpu_index=f->gpu_index;
    info->integrated=f->integrated;
    info->host_available_known=(f->host.valid & SYS_MEM_HOST_AVAILABLE)!=0;
    info->mapped_bytes=f->map.size;
    info->workspace_estimate_bytes=f->workspace_estimate;
    info->denoiser_workspace_bytes=fh_dit_cost(f->graph).host;
    info->gpu_budget_bytes=f->gpu_budget;
    info->host_available_bytes=f->host.host_available_bytes;
    info->host_limit_bytes=f->host_limit;
    info->operations=f->flags;
    info->stride_frames=fh_step(f->graph);
    return 0;
}

void fh_model_close(FH *f) {
    if (!f) return;
    if (f->gpu) f->hooks.ops->close(f->gpu);
    fh_free(f->cached_rgb);
    fh_free(f->cached_reference);
    free(f->tensors);
    unmap_file(&f->map);
    free(f);
}

/* The kiosk reseeds diffusion for each request. VAE posterior draws must
   neither repeat the diffusion sequence nor advance it between chunks. */
void fh_seed(FH *f, int seed) { f->diffusion=(Noise){.seed=(uint64_t)seed}; }
float fh_randn(FH *f) { return normal(&f->diffusion); }
float fh_posterior_noise(FH *f) { return normal(&f->posterior); }
