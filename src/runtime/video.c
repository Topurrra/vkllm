/* Video request lifecycle adapter. CLI and HTTP transport live outside. */
#include "runtime/public/video.h"
#include "fh_model.h"
#include "cJSON.h"
#include "auto.h"
#include "gpu_evidence.h"
#include "platform.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define video_write _write
#else
#include <unistd.h>
#define video_write write
#endif

struct VideoRuntime {
    FH *model;
};

/* Only opt into F32 fusion with measured budget evidence. Q4 discovery
   admits a device, it cannot establish video throughput or FP16 quality. */
static unsigned auto_ops(const FHModelDeviceRequest *f, const GpuCatalogDevice *d) {
    if (!f->automatic || (f->flags & GPU_OP_ALL) || !d->budget ||
        !f->host_limit || f->work_limit<f->workspace_estimate) return 0;
    uint64_t spare=f->work_limit-f->workspace_estimate;
    uint64_t budget=d->budget;
    if (d->kind!=2 && spare<budget) budget=spare; /* possible shared pool */
    FHDiTCost cost=f->cost;
    unsigned flags=0;
    if (cost.attention<=budget/3) flags|=GPU_OP_ATTENTION;
    if (cost.ffn<=budget/3) flags|=GPU_OP_FFN;
    if (budget>=(512ull<<20)) flags|=GPU_OP_CONV;
    return flags;
}

static int open_device(const FHModelDeviceRequest *request, FHModelDeviceResult *result) {
    int device=request->device;
    result->index=-1;
    unsigned flags=request->flags;
    AutoGpuCollection gpu={0};
    int i=auto_ops_candidate(device,&gpu);
    char err[256]={0};
    if (i>=0) {
        const GpuCatalogDevice *d=&gpu.result.devices.dev[i];
        result->budget=d->budget;
        result->integrated=d->kind==1;
        flags |= auto_ops(request,d);
    }
    if (i<0 || gpu_ops_open_checked(i,&gpu.result.devices.dev[i],&result->handle,flags & GPU_OP_ALL,err,sizeof err)) {
        const char *reason=err[0] ? err : gpu.diagnostic;
        snprintf(result->status,sizeof result->status,"%.250s",reason);
        if (request->required) return -1;
        fprintf(stderr,"FlashHead: using CPU. %s\n",reason);
    }
    if (result->handle) result->index=i;
    if (flags & GPU_OP_ALL) {
        unsigned requested=flags & GPU_OP_ALL;
        unsigned enabled=result->handle ? gpu_ops_enabled(result->handle) : 0;
        if (!request->mixed_f16) enabled &= ~GPU_OP_FP16;
        flags=(flags & ~GPU_OP_ALL) | (requested & enabled);
        fprintf(stderr,"FlashHead: available fast paths for this request: attention=%d convolution=%d "
                "resident_ffn=%d fp16=%d (shape and memory checks still apply)\n",
                !!(flags & GPU_OP_ATTENTION),!!(flags & GPU_OP_CONV),
                !!(flags & GPU_OP_FFN),!!(flags & GPU_OP_FP16));
    }
    result->enabled=flags;
    return 0;
}

static const DenseDeviceOps device_ops={
    .close=gpu_close, .name=gpu_name, .failed=gpu_failed, .project=gpu_project,
    .conv3d=gpu_conv3d, .attention_project=gpu_attention_project, .gelu_ffn=gpu_gelu_ffn
};
static void device_evidence(const char *phase, ComputeDevice *device) {
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"flashhead",phase,device);
}

int video_runtime_validate_model(const char *path, char *error, size_t cap) {
    return fh_model_validate(path,error,cap);
}

VideoRuntime *video_runtime_open(const char *path, const VideoRuntimeOptions *options,
                                 char *error, size_t cap) {
    if (!options) {
        if (error && cap) snprintf(error,cap,"missing runtime options");
        return NULL;
    }
    FHModelOptions model_options={
        .threads=options->threads,
        .device=options->device,
        .gpu=options->gpu,
        .segments=options->segments,
        .automatic=options->automatic,
        .persistent=options->persistent,
        .limit_mib=options->limit_mib,
        .operations=options->operations,
        .diagnostics=options->diagnostics,
        .hooks={open_device,&device_ops,device_evidence}
    };
    VideoRuntime *runtime=calloc(1,sizeof *runtime);
    if (!runtime) {
        if (error && cap) snprintf(error,cap,"runtime allocation failed");
        return NULL;
    }
    runtime->model=fh_model_open(path,&model_options,error,cap);
    if (!runtime->model) {
        free(runtime);
        return NULL;
    }
    return runtime;
}

int video_runtime_render(VideoRuntime *runtime, const VideoRuntimeRequest *request,
                         char *error, size_t cap) {
    if (!runtime || !runtime->model || !request || !request->portrait ||
        !request->audio || !request->video) {
        if (error && cap) snprintf(error,cap,"invalid video request");
        return VIDEO_RUNTIME_INVALID;
    }
    int rc=fh_model_render(runtime->model,request->portrait,request->audio,
                           request->video,request->seed);
    if (rc && error && cap) {
        const char *reason=fh_model_error(runtime->model);
        snprintf(error,cap,"%s",*reason ? reason : "render failed");
    }
    return rc ? VIDEO_RUNTIME_ERROR : VIDEO_RUNTIME_OK;
}

int video_runtime_diagnostics(VideoRuntime *runtime, int output_fd,
                              char *error, size_t cap) {
    if (!runtime || !runtime->model || output_fd<0) {
        if (error && cap) snprintf(error,cap,"invalid diagnostic request");
        return VIDEO_RUNTIME_INVALID;
    }
    FHModelInfo info;
    if (fh_model_info(runtime->model,&info)) {
        if (error && cap) snprintf(error,cap,"diagnostic output failed");
        return VIDEO_RUNTIME_ERROR;
    }
    cJSON *o=cJSON_CreateObject();
    if (!o) {
        if (error && cap) snprintf(error,cap,"cannot allocate diagnostic response");
        return VIDEO_RUNTIME_ERROR;
    }
    int ok=cJSON_AddNumberToObject(o,"version",1) &&
        cJSON_AddStringToObject(o,"family",info.family) &&
        cJSON_AddStringToObject(o,"variant",info.variant) &&
        cJSON_AddStringToObject(o,"backend",info.gpu_present ? "vulkan" : "cpu") &&
        cJSON_AddStringToObject(o,"gpu_status",info.gpu_status) &&
        cJSON_AddStringToObject(o,"cpu_isa",info.cpu_isa) &&
        cJSON_AddNumberToObject(o,"threads",info.threads) &&
        cJSON_AddBoolToObject(o,"auto",info.automatic) &&
        cJSON_AddBoolToObject(o,"mixed_f16",info.mixed_f16) &&
        cJSON_AddNumberToObject(o,"mapped_bytes",(double)info.mapped_bytes) &&
        cJSON_AddNumberToObject(o,"workspace_estimate_bytes",(double)info.workspace_estimate_bytes) &&
        cJSON_AddNumberToObject(o,"denoiser_workspace_bytes",(double)info.denoiser_workspace_bytes) &&
        cJSON_AddNumberToObject(o,"window_frames",FH_FRAMES) &&
        cJSON_AddNumberToObject(o,"stride_frames",info.stride_frames) &&
        cJSON_AddNumberToObject(o,"fps",VIDEO_FPS) &&
        cJSON_AddBoolToObject(o,"attention",info.operations&GPU_OP_ATTENTION) &&
        cJSON_AddBoolToObject(o,"ffn",info.operations&GPU_OP_FFN) &&
        cJSON_AddBoolToObject(o,"conv",info.operations&GPU_OP_CONV) &&
        cJSON_AddBoolToObject(o,"fp16",info.operations&GPU_OP_FP16) &&
        cJSON_AddNullToObject(o,"measured_fps");
    if (ok && info.gpu_present) ok=cJSON_AddNumberToObject(o,"gpu_index",info.gpu_index) &&
        cJSON_AddStringToObject(o,"gpu_name",info.gpu_name) &&
        cJSON_AddBoolToObject(o,"integrated",info.integrated);
    ok=ok && (info.gpu_present && info.gpu_budget_bytes ?
            cJSON_AddNumberToObject(o,"gpu_budget_bytes",(double)info.gpu_budget_bytes) :
            cJSON_AddNullToObject(o,"gpu_budget_bytes")) &&
        (info.host_available_known ?
            cJSON_AddNumberToObject(o,"host_available_bytes",(double)info.host_available_bytes) :
            cJSON_AddNullToObject(o,"host_available_bytes")) &&
        (info.host_limit_bytes ?
            cJSON_AddNumberToObject(o,"host_limit_bytes",(double)info.host_limit_bytes) :
            cJSON_AddNullToObject(o,"host_limit_bytes"));
    char *line=ok ? cJSON_PrintUnformatted(o) : NULL;
    cJSON_Delete(o);
    if (!line) {
        if (error && cap) snprintf(error,cap,"cannot format diagnostic response");
        return VIDEO_RUNTIME_ERROR;
    }
    int n=(int)strlen(line);
    line[n++]='\n';
    int wrote=video_write(output_fd,line,(unsigned)n);
    cJSON_free(line);
    if (wrote!=n) {
        if (error && cap) snprintf(error,cap,"diagnostic output failed");
        return VIDEO_RUNTIME_ERROR;
    }
    return VIDEO_RUNTIME_OK;
}

void video_runtime_close(VideoRuntime *runtime) {
    if (!runtime) return;
    fh_model_close(runtime->model);
    free(runtime);
}
