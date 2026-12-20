#include "speech_gpu.h"
#include "gpu.h"
#include "gpu_evidence.h"
#include "platform.h"
#include <stdio.h>

static int runtime_project(Gpu *gpu,const float *weights,const float *bias,int immutable,
                           const float *input,float *output,int rows,int in,int out,
                           int (*cancel)(void *),void *ctx,char *error,int error_capacity) {
    (void)bias; /* The model applies bias on both CPU and Vulkan. */
    return gpu_project(gpu,weights,0,immutable,input,output,rows,in,out,0,
                       cancel,ctx,error,error_capacity);
}

static int runtime_failed(Gpu *gpu) {
    return gpu_failed(gpu);
}

static void runtime_abandon(Gpu **gpu,const char *reason) {
    if (!gpu || !*gpu) return;
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","abandon",*gpu);
    fprintf(stderr,"speech: Vulkan projection failed, reverting to CPU. %s\n",reason?reason:"");
    gpu_close(*gpu);
    *gpu=NULL;
}

const SpeechProjectionOps *speech_runtime_projection_ops(void) {
    static const SpeechProjectionOps ops={runtime_project,runtime_failed,runtime_abandon};
    return &ops;
}
