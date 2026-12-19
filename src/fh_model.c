/* Private FlashHead execution context. One immutable map, one worker pool,
   one optional private Vulkan device. No dependency on text-model state. */
#include "flashhead.h"
#include "setup.h"
#include "tensor_projection.h"
#include "media_server.h"
#include "auto.h"
#include "fh_wan.h"
#include "fh_pro_schema.h"
#include "vk_alloc.h"
#include "gpu_evidence.h"
#include "cJSON.h"
#include "kernels.h"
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
    Gpu *gpu;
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

enum { FH_NO_PROGRESS=256 };

static int fh_parse_compute_option(unsigned *flags,const char *arg) {
    if (!strcmp(arg,"--fast")) *flags |= GPU_OP_ATTENTION | GPU_OP_CONV | GPU_OP_FFN;
    else if (!strcmp(arg,"--gpu-attention")) *flags |= GPU_OP_ATTENTION;
    else if (!strcmp(arg,"--gpu-conv")) *flags |= GPU_OP_CONV;
    else if (!strcmp(arg,"--gpu-ffn")) *flags |= GPU_OP_FFN;
    else if (!strcmp(arg,"--fp16")) *flags |= GPU_OP_FP16;
    else if (!strcmp(arg,"--no-progress")) *flags |= FH_NO_PROGRESS;
    else if (!strcmp(arg,"--progress")) *flags &= ~FH_NO_PROGRESS;
    else return 0;
    return 1;
}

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
    size_t weight_bytes,output_bytes;
    if (!m.w || !m.x || !m.y || projection_f32_bytes(m.rows,m.in,m.out,&weight_bytes,&output_bytes)!=PROJECTION_OK)
        return fh_fail(f,"invalid or overflowing projection shape");
    (void)weight_bytes; (void)output_bytes;
    int done=0;
    if (f->gpu && !(m.in%4) && (uint64_t)m.rows*m.out*m.in >= 262144) {
        char err[200]={0};
        if (immutable && m.w->half && (f->flags & GPU_OP_FP16)) {
            int half_rc=gpu_project(f->gpu,m.w->data,1,1,m.x,m.y,m.rows,m.in,m.out,
                                    1,fh_op_cancel,f,err,sizeof err);
            if (fh_cancelled(f)) return fh_fail(f,"render interrupted");
            if (gpu_failed(f->gpu)) return fh_fail(f,"Vulkan failed: %s",err);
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
            int rc=gpu_project(f->gpu,m.w->data,m.w->half,immutable,m.x,m.y,m.rows,m.in,m.out,
                               0,fh_op_cancel,f,err,sizeof err);
            if (fh_cancelled(f)) return fh_fail(f,"render interrupted");
            if (!rc && !projection_check(&m)) { done=1; f->gpu_calls++; }
            else if (rc>0 && !f->required) {
                /* A workspace limit on this shape does not invalidate the device. */
                ++f->skipped_ops;
            } else {
                ++f->skipped_ops;
                if (gpu_failed(f->gpu)) return fh_fail(f,"Vulkan failed: %s",err);
                if (sys_memory_reporting()) gpu_evidence_print(stderr,"flashhead","abandon",f->gpu);
                gpu_close(f->gpu);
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
    return multiply(f,(Projection){w,x,y,rows,in,out},b ? b->data : NULL,1);
}
int fh_matmul(FH *f, float *y, const float *x, const float *w, const float *b,
              int rows, int in, int out) {
    FHTensor t={.data=w};
    if (!x || !y || !w || rows<=0 || in<=0 || out<=0) return fh_fail(f,"invalid projection");
    return multiply(f,(Projection){&t,x,y,rows,in,out},b,0);
}

static int op_result(FH *f,int rc,const char *name,const char *err,unsigned long long *counter) {
    if (fh_cancelled(f)) return fh_fail(f,"render interrupted during %s",name);
    if (!rc) { ++*counter; return 0; }
    ++f->skipped_ops;
    if (rc>0) return 1;  /* Unsupported shape or workspace. Keep the previous implementation. */
    if (gpu_failed(f->gpu)) return fh_fail(f,"Vulkan %s failed: %s",name,err);
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"flashhead","abandon",f->gpu);
    gpu_close(f->gpu);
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
    int rc=gpu_conv3d(f->gpu,dst,src,w->data,w->half,b->data,&op,fh_op_cancel,f,err,sizeof err);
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
    int rc=gpu_attention_project(f->gpu,dst,q,k,v,groups,queries,keys,heads,dim,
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
    int rc=gpu_gelu_ffn(f->gpu,src,dst,rows,width,hidden,u->data,u->half,ub,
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

/* Only opt into F32 fusion with measured budget evidence. Q4 discovery
   admits a device, it cannot establish video throughput or FP16 quality. */
static unsigned auto_ops(FH *f, const GpuCatalogDevice *d) {
    if (!f->automatic || (f->flags & GPU_OP_ALL) || !d->budget ||
        !f->host_limit || f->work.limit<f->workspace_estimate) return 0;
    uint64_t spare=f->work.limit-f->workspace_estimate;
    uint64_t budget=d->budget;
    if (d->kind!=2 && spare<budget) budget=spare; /* possible shared pool */
    FHDiTCost cost=fh_dit_cost(f->graph);
    unsigned flags=0;
    if (cost.attention<=budget/3) flags|=GPU_OP_ATTENTION;
    if (cost.ffn<=budget/3) flags|=GPU_OP_FFN;
    if (budget>=(512ull<<20)) flags|=GPU_OP_CONV;
    return flags;
}

static int open_gpu(FH *f, int device) {
    AutoGpuCollection gpu={0};
    int i=auto_ops_candidate(device,&gpu);
    char err[256]={0};
    if (i>=0) {
        const GpuCatalogDevice *d=&gpu.result.devices.dev[i];
        f->gpu_budget=d->budget;
        f->integrated=d->kind==1;
        f->flags |= auto_ops(f,d);
    }
    if (i<0 || gpu_ops_open_checked(i,&gpu.result.devices.dev[i],&f->gpu,f->flags & GPU_OP_ALL,err,sizeof err)) {
        const char *reason=err[0] ? err : gpu.diagnostic;
        snprintf(f->gpu_status,sizeof f->gpu_status,"%.250s",reason);
        if (f->required) return fh_fail(f,"Vulkan unavailable: %s",reason);
        fprintf(stderr,"FlashHead: using CPU. %s\n",reason);
    }
    if (f->gpu) f->gpu_index=i;
    if (f->flags & GPU_OP_ALL) {
        unsigned requested=f->flags & GPU_OP_ALL;
        unsigned enabled=f->gpu ? gpu_ops_enabled(f->gpu) : 0;
        if (!f->map.base[20]) enabled &= ~GPU_OP_FP16;
        f->flags=(f->flags & ~GPU_OP_ALL) | (requested & enabled);
        fprintf(stderr,"FlashHead: available fast paths for this request: attention=%d convolution=%d "
                "resident_ffn=%d fp16=%d (shape and memory checks still apply)\n",
                !!(f->flags & GPU_OP_ATTENTION),!!(f->flags & GPU_OP_CONV),
                !!(f->flags & GPU_OP_FFN),!!(f->flags & GPU_OP_FP16));
    }
    return 0;
}

static int number(const char *value, int min, int *dst) {
    unsigned n=0;
    if (!*value) return -1;
    for (; *value; value++) {
        unsigned d=(unsigned)(*value-'0');
        if (d>9 || n>(INT32_MAX-d)/10) return -1;
        n=n*10+d;
    }
    if ((int)n<min) return -1;
    *dst=(int)n;
    return 0;
}

static int help(FILE *stream) {
    fputs("vkllm --animate -m MODEL.vklm --portrait IMAGE --audio SPEECH.wav --video NEW.avi\n"
          "vkllm --animate --serve -m MODEL.vklm [--host 127.0.0.1] [--port 8091]\n"
          "  [--persistent] [--timeout 600] [--first-clip-timeout SEC] [--ffmpeg ABSOLUTE_PATH]\n"
          "  POST /v1/animate or /v1/animate/stream. Bearer token via VKLLM_FLASHHEAD_TOKEN.\n"
          "  [--gpu auto|0|-1] [--gpu-device INDEX] [-t N] [--seed N]\n"
          "  [--fast] [--fp16] [--progress|--no-progress] [--worker]\n"
          "  [--auto] [--ram-limit-mib N] [--segments]\n"
          "  --diagnostics with -m MODEL reports the device and plan as JSON without a render.\n"
          "  --segments emits indexed VIDEO.000000.avi clips instead of a complete file.\n"
          "  --fast selects --gpu-attention, --gpu-conv and --gpu-ffn together.\n"
          "  --worker reads RUN <seed> lines on stdin using the supplied paths.\n"
          "  Remove each completed AVI before requesting the next one.\n"
          "  FlashHead Lite or Pro. GPU 0 selects CPU, -1 requires Vulkan projections.\n"
          "  JPEG/PNG, PCM16 WAV up to 35 seconds. Does not read or write the chat INI.\n",stream);
    return stream==stderr;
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

static int render_request(FH *f, const char *portrait, const char *audio, const char *video, int seed) {
    f->posterior=(Noise){.seed=UINT64_C(0x534f554c0000002a)};
    f->gpu_calls=f->cpu_calls=0;
    fh_progress_reset(f);
    int rc=fh_render(f,portrait,audio,video,seed);
    if (sys_memory_reporting())
        fprintf(stderr,"MEMORY_VIDEO units=bytes mapped=%llu workspace_estimate=%llu"
                " tracked_tensor_peak=%llu tracked_tensor_live=%llu\n",
                (unsigned long long)f->map.size,(unsigned long long)f->workspace_estimate,
                (unsigned long long)f->work.peak,(unsigned long long)f->work.live);
    if (sys_memory_reporting())
        gpu_evidence_print(stderr,"flashhead","turn-end",f->gpu);
    sys_memory_report("video","turn-end");
    fprintf(stderr,"FlashHead: %u Vulkan projections, %u CPU projections\n",f->gpu_calls,f->cpu_calls);
    fh_report_ops(f);
    fprintf(stderr,"FlashHead: peak tracked tensor bytes %llu, retained %llu (mapping separate)\n",
            (unsigned long long)f->work.peak,(unsigned long long)f->work.live);
    return rc;
}

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#define fh_dup _dup
#define fh_dup2 _dup2
#define fh_close _close
#define fh_write _write
#else
#include <unistd.h>
#include <fcntl.h>
#define fh_dup dup
#define fh_dup2 dup2
#define fh_close close
#define fh_write write
#endif

/* Reserve the original stdout for protocol replies before opening any backend.
   Libraries and child helpers can continue to log to the usual streams. */
static int worker_replies(void) {
    int fd=fh_dup(1);
    if (fd<0) return -1;
#ifdef _WIN32
    if (SetHandleInformation((HANDLE)_get_osfhandle(fd),HANDLE_FLAG_INHERIT,0) &&
        _setmode(fd,_O_BINARY)>=0 && fh_dup2(2,1)>=0 &&
        SetStdHandle(STD_OUTPUT_HANDLE,(HANDLE)_get_osfhandle(1))) return fd;
#else
    if (fcntl(fd,F_SETFD,FD_CLOEXEC)>=0 && fh_dup2(2,1)>=0) return fd;
#endif
    fh_close(fd);
    return -1;
}

static int serve_worker(FH *f, int replies, const char *portrait, const char *audio, const char *video) {
    /* While waiting on the pipe no render owns an output file. Use the
       normal interrupt action so a restarted stdin read cannot hang. */
    signal(SIGINT,SIG_DFL);
    while (!fh_cancelled(f)) {
        char command[20];
        int c, seed;
        size_t n=0;
        while ((c=fgetc(stdin))!=EOF && c!='\n') {
            if (!c || n==sizeof command-1) return fh_fail(f,"invalid worker command");
            command[n++]=(char)c;
        }
        if (c==EOF && !n && feof(stdin) && !fh_cancelled(f)) return 0;
        command[n]=0;
        if (c!='\n' || strncmp(command,"RUN ",4) || number(command+4,0,&seed))
            return fh_fail(f,"invalid worker command");
        signal(SIGINT,stop_render);
        if (render_request(f,portrait,audio,video,seed)) return -1;
        signal(SIGINT,SIG_DFL);
        if (fh_write(replies,"OK\n",3)!=3) return fh_fail(f,"worker reply failed");
    }
    return fh_fail(f,"worker interrupted");
}

static int report_device(FH *f, int fd) {
    cJSON *o=cJSON_CreateObject();
    if (!o) return fh_fail(f,"cannot allocate diagnostic response");
    int ok=cJSON_AddNumberToObject(o,"version",1) &&
        cJSON_AddStringToObject(o,"family",f->graph->family) &&
        cJSON_AddStringToObject(o,"variant",f->graph->name) &&
        cJSON_AddStringToObject(o,"backend",f->gpu ? "vulkan" : "cpu") &&
        cJSON_AddStringToObject(o,"gpu_status",f->gpu ? "opened" : f->gpu_status) &&
        cJSON_AddStringToObject(o,"cpu_isa",cpu_isa_name()) &&
        cJSON_AddNumberToObject(o,"threads",pool_size()) &&
        cJSON_AddBoolToObject(o,"auto",f->automatic) &&
        cJSON_AddBoolToObject(o,"mixed_f16",f->map.base[20]) &&
        cJSON_AddNumberToObject(o,"mapped_bytes",(double)f->map.size) &&
        cJSON_AddNumberToObject(o,"workspace_estimate_bytes",(double)f->workspace_estimate) &&
        cJSON_AddNumberToObject(o,"denoiser_workspace_bytes",(double)fh_dit_cost(f->graph).host) &&
        cJSON_AddNumberToObject(o,"window_frames",FH_FRAMES) &&
        cJSON_AddNumberToObject(o,"stride_frames",fh_step(f->graph)) &&
        cJSON_AddNumberToObject(o,"fps",FH_FPS) &&
        cJSON_AddBoolToObject(o,"attention",f->flags&GPU_OP_ATTENTION) &&
        cJSON_AddBoolToObject(o,"ffn",f->flags&GPU_OP_FFN) &&
        cJSON_AddBoolToObject(o,"conv",f->flags&GPU_OP_CONV) &&
        cJSON_AddBoolToObject(o,"fp16",f->flags&GPU_OP_FP16) &&
        cJSON_AddNullToObject(o,"measured_fps");
    if (ok && f->gpu) ok=cJSON_AddNumberToObject(o,"gpu_index",f->gpu_index) &&
        cJSON_AddStringToObject(o,"gpu_name",gpu_name(f->gpu)) &&
        cJSON_AddBoolToObject(o,"integrated",f->integrated);
    ok=ok && (f->gpu && f->gpu_budget ? cJSON_AddNumberToObject(o,"gpu_budget_bytes",(double)f->gpu_budget)
                                     : cJSON_AddNullToObject(o,"gpu_budget_bytes")) &&
        (f->host.valid & SYS_MEM_HOST_AVAILABLE ?
            cJSON_AddNumberToObject(o,"host_available_bytes",(double)f->host.host_available_bytes)
            : cJSON_AddNullToObject(o,"host_available_bytes")) &&
        (f->host_limit ? cJSON_AddNumberToObject(o,"host_limit_bytes",(double)f->host_limit)
                       : cJSON_AddNullToObject(o,"host_limit_bytes"));
    char *line=ok ? cJSON_PrintUnformatted(o) : NULL;
    cJSON_Delete(o);
    if (!line) return fh_fail(f,"could not format diagnostics");
    int n=(int)strlen(line);
    line[n++]='\n';
    int wrote=fh_write(fd,line,n);
    cJSON_free(line);
    return wrote==n ? 0 : fh_fail(f,"could not write diagnostics");
}

int fh_cli(int argc, char **argv) {
    const char *root=NULL;
    char resolved[4096];
    int model_arg=-1;
    MediaServerConfig cfg={.host="127.0.0.1",.port=8091,.timeout=600};
    int serve=0,service_opts=0,seed_pin=0;
    const char *model=NULL, *portrait=NULL, *audio=NULL, *video=NULL;
    int threads=0, device=-1, gpu=1, seed=42, worker=0;
    unsigned flags=0;
    int segments=0, automatic=0, diagnostics=0, limit_mib=0;
    if (argc==3 && !strcmp(argv[2],"--help")) return help(stdout);
    for (int i=2; i<argc; i++) {
        const char *arg=argv[i];
        if (!strcmp(arg,"--serve")) { serve=1; continue; }
        if (!strcmp(arg,"--persistent")) { cfg.persistent=service_opts=1; continue; }
        if (!strcmp(arg,"--host") || !strcmp(arg,"--port") || !strcmp(arg,"--ffmpeg") ||
            !strcmp(arg,"--timeout") || !strcmp(arg,"--first-clip-timeout")) {
            const char *v=argv[++i];
            if (!v || !*v) return help(stderr);
            service_opts=1;
            if (!strcmp(arg,"--host")) cfg.host=v;
            else if (!strcmp(arg,"--ffmpeg")) cfg.ffmpeg=v;
            else if (!strcmp(arg,"--port")) {
                if (number(v,1,&cfg.port) || cfg.port>65535) return help(stderr);
            } else {
                char *end=NULL;
                double seconds=strtod(v,&end);
                if (*end || !isfinite(seconds) || seconds<=0) return help(stderr);
                if (!strcmp(arg,"--timeout")) cfg.timeout=seconds;
                else cfg.first_clip=seconds;
            }
            continue;
        }
        if (cfg.count>=(int)(sizeof cfg.forward/sizeof cfg.forward[0])-1) return help(stderr);
        cfg.forward[cfg.count++]=arg;
        if (fh_parse_compute_option(&flags,arg)) continue;
        if (!strcmp(arg,"--segments")) { segments=1; continue; }
        if (!strcmp(arg,"--auto")) { automatic=1; continue; }
        if (!strcmp(arg,"--diagnostics")) { diagnostics=1; continue; }
        if (!strcmp(arg,"--worker")) { worker=1; continue; }
        const char *v=argv[++i];
        if (!v || !*v) return help(stderr);
        cfg.forward[cfg.count++]=v;
        if (!strcmp(arg,"-m") || !strcmp(arg,"--model")) {
            model=v;
            model_arg=cfg.count-1;
        } else if (!strcmp(arg,"--models-dir")) {
            root=v;
            cfg.count-=2; /* Workers receive the resolved file. */
        }
        else if (!strcmp(arg,"--portrait")) portrait=v;
        else if (!strcmp(arg,"--audio")) audio=v;
        else if (!strcmp(arg,"--video")) video=v;
        else if (!strcmp(arg,"--gpu")) {
            if (!strcmp(v,"auto")) gpu=1;
            else if (!strcmp(v,"0")) gpu=0;
            else if (!strcmp(v,"-1")) gpu=-1;
            else return help(stderr);
        } else if (!strcmp(arg,"--gpu-device")) {
            if (number(v,0,&device)) return help(stderr);
        } else if (!strcmp(arg,"-t") || !strcmp(arg,"--threads")) {
            if (number(v,1,&threads)) return help(stderr);
        } else if (!strcmp(arg,"--ram-limit-mib")) {
            if (number(v,1,&limit_mib)) return help(stderr);
        } else if (!strcmp(arg,"--seed")) {
            seed_pin=1;
            if (number(v,0,&seed)) return help(stderr);
        } else return help(stderr);
    }
    if (library_file(root,&model,resolved,sizeof resolved)) return 1;
    if (model_arg>=0) cfg.forward[model_arg]=model;
    if (serve) {
        if (!model || (!gpu && device>=0) || worker || diagnostics || audio || portrait ||
            video || segments || seed_pin) return help(stderr);
        FH check={0};
        if (map_file(model,&check.map)) { fputs("FlashHead: cannot open model\n",stderr); return 1; }
        int bad=read_directory(&check);
        free(check.tensors);
        unmap_file(&check.map);
        if (bad) { fputs("FlashHead: unsupported or incomplete model directory\n",stderr); return 1; }
        cfg.model=model;
        return media_server_run(&cfg);
    }
    if (service_opts || !model || (!gpu && device>=0) || (diagnostics && (worker || audio || portrait || video)) ||
        (!diagnostics && (!portrait || !audio || !video))) return help(stderr);
    const char *ext=video ? strrchr(video,'.') : NULL;
    if (!diagnostics && (!ext || strlen(ext)!=4 || (ext[1]!='a' && ext[1]!='A') ||
        (ext[2]!='v' && ext[2]!='V') || (ext[3]!='i' && ext[3]!='I'))) {
        fputs("FlashHead: choose a new .avi output file\n",stderr);
        return 1;
    }
    FH f={.required=gpu<0 || device>=0,.flags=flags,.persistent=worker,
          .segments=segments,.automatic=automatic,.gpu_index=-1};
    int replies=(worker || diagnostics) ? worker_replies() : -1;
    if ((worker || diagnostics) && replies<0) { fputs("FlashHead: worker pipe unavailable\n",stderr); return 1; }
    if (map_file(model,&f.map)) {
        fprintf(stderr,"FlashHead: cannot open %s\n",model);
        if (replies>=0) fh_close(replies);
        return 1;
    }
    int rc=-1;
    if (read_directory(&f)) { fh_fail(&f,"expected a complete supported FlashHead VKLLM001 v5 file"); goto done; }
    signal(SIGINT,stop_render);
    if (plan_host(&f,limit_mib,threads)) goto done;
    if (gpu && open_gpu(&f,device)) goto done;
    if (!gpu) strcpy(f.gpu_status,"CPU pinned");
    if (!f.gpu) f.flags &= ~GPU_OP_ALL;
    kernels_init();
    pool_init(f.threads);
    sys_memory_report("video","load");
    if (diagnostics) { rc=report_device(&f,replies); goto done; }
    fprintf(stderr,"FlashHead %s: %s, %d CPU threads, %s weights\n",f.graph->name,
            f.gpu ? gpu_name(f.gpu) : "CPU",pool_size(),f.map.base[20] ? "mixed F16" : "F32");
    rc=worker ? serve_worker(&f,replies,portrait,audio,video) : render_request(&f,portrait,audio,video,seed);
done:
    if (rc) fprintf(stderr,"FlashHead: %s\n",f.error[0] ? f.error : "render failed");
    if (f.gpu) gpu_close(f.gpu);
    if (replies>=0) fh_close(replies);
    fh_free(f.cached_rgb);
    fh_free(f.cached_reference);
    free(f.tensors);
    unmap_file(&f.map);
    return rc ? 1 : 0;
}

/* The kiosk reseeds diffusion for each request. VAE posterior draws must
   neither repeat the diffusion sequence nor advance it between chunks. */
void fh_seed(FH *f, int seed) { f->diffusion=(Noise){.seed=(uint64_t)seed}; }
float fh_randn(FH *f) { return normal(&f->diffusion); }
float fh_posterior_noise(FH *f) { return normal(&f->posterior); }
