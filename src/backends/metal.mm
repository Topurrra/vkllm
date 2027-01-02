/* Metal is confined to this translation unit. Compile the embedded shader
   with the device driver so the distributed executable needs no shader files. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "backends/public/apple_compute.h"
#include "operations/public/q8_projection.h"
#define VKLLM_METAL_EMBED_EXP
#include "operations/public/attention_exp.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <new>
#include <unistd.h>

extern "C" {
#include "operations/public/quant_math.h"
}

struct SharedRegion {
    void *base;
    float **slot;
    id<MTLBuffer> primary, alternate;
};

struct AppleCompute {
    SharedRegion regions[2*MAX_LAYERS];
    unsigned region_count;
    uint64_t room, bound, extra, resident_scans, direct_history, runs, steps, chained, rejects, tiled, row_pairs;
    Q8ProjectionCaps caps;
    id<MTLComputePipelineState> simdQ8,matrixQ8,deltaSimd;
    bool v7,floatInput,fuseHead;
    bool reuseInputs,parallelScores,affine64,twinRows,foldPrompt,shareScales;
    bool fastInput,fastGate,fastHead;
    uint64_t fastInputJobs,fastGateJobs,fastHeadJobs;
    uint64_t twinJobs,foldPromptJobs,sharedScaleJobs;
    id<MTLComputePipelineState> paddedPrompt,promptNorm,scaleTop;
    uint64_t paddedJobs,normJobs,scoreJobs,reuseJobs,scaleTopJobs;
    bool v14,promptTail,auditHead,lazyPrompt;
    uint64_t directOnlyJobs;
    uint64_t headChecks,headDifferences;
    id<MTLComputePipelineState> panelInputs,gateRegisters,finishBest,windowScan;
    uint64_t panelJobs,registerJobs,finalGroups,windowJobs,tailJobs;
    bool v13,overlapPrompt,stageTiming;
    id<MTLComputePipelineState> scaleRows,shortScan,promptPack;
    uint64_t scaleJobs,shortJobs,mlpChains,overlapJobs,modelBytes,stateBytes,kvBytes,measuredSteps;
    double decodeGpuMs,promptWaitMs,overlapMs;
    bool v12,directRing,packedPrompt;
    id<MTLComputePipelineState> rateBatch,triple,streamRows,widePrompt;
    uint64_t rateJobs,tripleJobs,streamJobs,wideJobs,ringWrites,ringSaved;
    bool v11,batchRows,narrowRows,profileBatch;
    id<MTLComputePipelineState> batchPipeline,groupGate;
    uint64_t batches,savedDispatch,narrowJobs,groupJobs;
    double encodeMs;
    bool v10,foldResidual,compactNorm,splitRequested,headTimer;
    id<MTLComputePipelineState> gateFour,vocabTop;
    id<MTLBuffer> splitValues,splitScales;
    const void *splitSource;
    int splitRows,splitCols;
    uint64_t gateTiles,folds,compactRows,topJobs,splitJobs,headBytes,headTimed;
    double splitMs,headMs;
    bool v9,bf16;
    id<MTLComputePipelineState> directRows,longRows;
    uint64_t directJobs,longJobs,bf16Jobs,bytesSaved,vectorBytes,longBytes;
    bool v8,mlp8,layout8,state8,overlap8,extendFloat;
    id<MTLComputePipelineState> stripe,mma;
    uint64_t mlpJobs,stripes,wideState,overlaps,promptTiles,directFeatures;
    uint64_t simdJobs,floatJobs,matrixJobs,simdSteps,finalPicks;
    bool stack,chain,tile4,wide4,profileFirst;
    id<MTLComputePipelineState> four,best,prepare,gatePack;
    id<MTLBuffer> seen;
    uint64_t picks,wide,prompt4,joined,timed;
    double gpuMs[6],waitMs;
    id<MTLComputePipelineState> normPack, rates, delta, pack, residual, tile;

    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline, attention, gate, q8;
    id<MTLBuffer> arena, weights;
    uintptr_t base;
    size_t length;
    uint64_t submissions, q8_jobs, q8_batches, streamed_weights, replayHits;
    bool q8_only, legacy, gpu_gate, gpu_scan, gpu_float;
    uint64_t pairs, borrowed, fused_silu;
    uint64_t completed, fallback, uploads, downloads, scans, gates;
    bool failed;
    /* Wave C4.3: Single-buffer decode replay cache (skips per-token O(L*regions) re-planning). */
    const Layer *replayLayers;
    int replayCount, replayD, replayRingSlots, replayHeads;
    int replayMaxWidth, replayAttWidth, replayFull;
    const QMat *replayHeadWeight;
    size_t replayOffBad, replayOffHidden, replayOffY, replayOffX;
    size_t replayOffQ, replayOffScales, replayOffZ, replayOffBa, replayOffMid;
    size_t replayOffQp, replayOffKp, replayOffVp, replayOffQh, replayOffAo, replayOffScores;
    uint32_t replayHeadGamma;
    void *replayPlans; /* DeltaPlan[128] heap buffer, owned by AppleCompute */
};

// The input layout below is the ARM quantize_row_q8 layout. Keep the ABI
// independent of runtime wire IDs by translating them on the host.
enum Format { DenseF32, Signed8, Signed4, Signed2, Asym3, Asym2, Lookup4, Block4K, Block6K, DenseF16 };
struct Shape { uint32_t cols, rowBytes, rows, format; };
static NSString *source() {
    return [NSString stringWithUTF8String:R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Shape { uint cols, rowBytes, rows, format; };
// Four adjacent lanes reproduce the four SDOT sums. Keep the block order
// and the pairwise (0+1)+(2+3) reduction used by vaddvq_f32 on Apple CPUs.
struct Q8Shape { uint cols, rowBytes, rows, prefix, secondPrefix, paired; };
// 2^(k/64) split into the nearest float and its residual, k=0..63.
// Reduce exp to |r| <= ln(2)/128. Preserve the low term until the
// final FMA so small rounding errors do not move SiLU quantization bins.
)MSL" VK_EXP_SHADER R"MSL(
inline float normalized_ratio(float x,float denom) {
    float q=x/denom;
    if (!isfinite(denom)) return q;
    return fma(fma(-q,denom,x),1.0f/denom,q);
}
inline float gate_silu(float x) {
    return normalized_ratio(x,1.0f+activation_exp(-x));
}
#ifdef VK_AFFINE64
// Each little-endian BF16 pair is (scale, bias) for 64 unsigned codes.
inline float2 affine_params(device const uchar *row,uint group) {
    return as_type<float2>(uint2(((device const ushort2 *)row)[group])<<16u);
}
#endif
inline float q8_step(device const uchar *row, uint n, uint lane, uint b,
                     int4 lo, int4 hi, float scale, float acc) {
#ifdef VK_AFFINE64
    device const uchar4 *w=(device const uchar4 *)(row+2*n)+lane;
    int4 products=int4(w[8*b])*lo+int4(w[8*b+4])*hi;
    int4 sum=lo+hi;
    float2 ab=affine_params(row,b/2);
    float dotValue=float(products.x+products.y+products.z+products.w);
    float total=float(sum.x+sum.y+sum.z+sum.w);
    return fma(fma(dotValue,ab.x,total*ab.y),scale,acc);
#else
    device const char4 *w=(device const char4 *)(row+2*n)+lane;
    int4 products=int4(w[8*b])*lo+int4(w[8*b+4])*hi;
    int dotValue=(products.x+products.y)+(products.z+products.w);
    ushort bits=((device const ushort *)row)[b];
    // Preserve small block scales even on devices flushing half subnormals.
    float dw=(bits&0x7c00)==0 ? float(bits&1023)*(bits&0x8000 ? -0x1p-24f : 0x1p-24f)
                               : float(as_type<half>(bits));
    return fma(float(dotValue),dw*scale,acc);
#endif
}
inline float reduce_q8(float acc) {
    acc+=simd_shuffle_xor(acc,1);
    return acc+simd_shuffle_xor(acc,2);
}
kernel void project_q8(device const uchar *weights [[buffer(0)]],
                       device const char *input [[buffer(1)]],
                       device const float *scales [[buffer(2)]],
                       device float *result [[buffer(3)]],
                       constant Q8Shape &p [[buffer(4)]],
                       device const uchar *second [[buffer(5)]],
                       uint2 pos [[thread_position_in_grid]]) {
    uint r=pos.x/4, lane=pos.x&3, n=p.cols/32;
    device const uchar *row=weights+p.prefix+r*p.rowBytes;
    device const char4 *x=(device const char4 *)(input+pos.y*p.cols)+lane;
    float gate=0.0f,up=0.0f;
    for (uint b=0;b<n;b++) {
        int4 lo=int4(x[8*b]), hi=int4(x[8*b+4]);
        float scale=scales[pos.y*2*n+b];
        gate=q8_step(row,n,lane,b,lo,hi,scale,gate);
        if (p.paired)
            up=q8_step(second+p.secondPrefix+r*p.rowBytes,n,lane,b,lo,hi,scale,up);
    }
    uint dst=pos.y*p.rows*(p.paired==1 ? 2u : 1u)+r;
    gate=reduce_q8(gate);
    if (p.paired) up=reduce_q8(up);
    if (lane==0) {
        result[dst]=p.paired==2 ? gate_silu(gate)*up : gate;
        if (p.paired==1) result[dst+p.rows]=up;
    }
}
kernel void project_rows(device const uchar *weights [[buffer(0)]],
                         device const char *input [[buffer(1)]],
                         device const float *scales [[buffer(2)]],
                         device float *result [[buffer(3)]],
                         constant Shape &p [[buffer(4)]],
                         constant char *levels [[buffer(5)]],
                         uint2 pos [[thread_position_in_grid]]) {
    device const uchar *row = weights + pos.x * p.rowBytes;
    uint n = p.cols / 32;
    float sum = 0;
    if (p.format == 0) {
        device const float *w = (device const float *)row;
        device const float *x = (device const float *)input + pos.y*p.cols;
        // Same four accumulators and horizontal pairs as ARM dot_f32.
        float4 a=0,b=0,c=0,d=0;
        uint i=0;
        for (;i+16<=p.cols;i+=16) {
            for (uint k=0;k<4;k++) {
                a[k]=fma(w[i+k],x[i+k],a[k]);
                b[k]=fma(w[i+4+k],x[i+4+k],b[k]);
                c[k]=fma(w[i+8+k],x[i+8+k],c[k]);
                d[k]=fma(w[i+12+k],x[i+12+k],d[k]);
            }
        }
        for (;i+4<=p.cols;i+=4)
            for (uint k=0;k<4;k++) a[k]=fma(w[i+k],x[i+k],a[k]);
        float4 v=(a+b)+(c+d);
        sum=(v.x+v.y)+(v.z+v.w);
        for (;i<p.cols;i++) sum=fma(w[i],x[i],sum);
    } else if (p.format==9) {
        device const half *w = (device const half *)row;
        device const float *x = (device const float *)input + pos.y*p.cols;
        for (uint i=0;i<p.cols;i++) sum = fma(float(w[i]),x[i],sum);
    } else if (p.format==7 || p.format==8) {
        bool q4=p.format==7;
        device const float *x=(device const float *)input+pos.y*p.cols;
        for (uint b=0;b<p.cols/256;b++) {
            device const uchar *block=row+b*(q4 ? 144 : 210);
            device const half *hf=(device const half *)block;
            float d=float(hf[q4 ? 0 : 104]);
            for (uint g=0;g<8;g++) {
                device const uchar *sc=block+4;
                uint gain=g<4 ? (sc[g]&63) : ((sc[g+4]&15)|((sc[g-4]>>6)<<4));
                uint bias=g<4 ? (sc[g+4]&63) : ((sc[g+4]>>4)|((sc[g]>>6)<<4));
                for (uint j=0;j<32;j++) {
                    float v;
                    if (q4) {
                        int code=(block[16+32*(g/2)+j]>>(4*(g&1)))&15;
                        v=d*float(gain)*float(code)-float(hf[1])*float(bias);
                    } else {
                        int lo=(block[64*(g/4)+32*(g&1)+j]>>(4*((g>>1)&1)))&15;
                        int hi=(block[128+32*(g/4)+j]>>(2*(g&3)))&3;
                        int scale=int(as_type<char>(block[192+2*g+j/16]));
                        v=d*float(scale)*float(lo+16*hi-32);
                    }
                    sum+=x[b*256+32*g+j]*v;
                }
            }
        }
    } else {
        device const char *x = input + pos.y*p.cols;
        device const float *d = scales + pos.y*2*n;
        device const half *h = (device const half *)row;
        bool asym = p.format==4 || p.format==5;
        device const uchar *q = row + 2*n + (asym ? 4 : 0);
        float4 lanes = 0;
        for (uint b=0;b<n;b++) {
            int4 dots = 0;
            for (uint j=0;j<32;j++) {
                int a;
                if (asym) {
                    uint v=2*((j>>2)&3)+(j>>4), k=4*(b&7)+(j&3);
                    device const uchar *g=q+(b>>3)*(p.format==4 ? 96 : 64);
                    a=(g[(v&1)*32+k]>>(2*(v>>1)))&3;
                    if (p.format==4) a |= ((g[64+k]>>v)&1)<<2;
                } else if (p.format==1) a=int(as_type<char>(q[b*32+j]));
                else if (p.format==3) a=int((q[(b>>2)*32+j]>>(2*(b&3)))&3)-2;
                else {
                    uint code=(q[16*b+(j&15)]>>(4*(j>>4)))&15;
                    a=p.format==6 ? int(levels[code]) : int(code)-8;
                }
                dots[(j>>2)&3] += a * int(x[32*b+j]);
            }
            int total = (dots.x+dots.y)+(dots.z+dots.w);
            if (asym) sum += d[b]*(float(h[0])*float(row[4+b])*float(total)
                                  - float(h[1])*float(row[4+n+b])*d[n+b]);
            else if (p.format==6) sum += float(h[b])*d[b]*float(total);
            else lanes=fma(float4(dots),float4(float(h[b])*d[b]),lanes);
        }
        sum += (lanes.x+lanes.y)+(lanes.z+lanes.w);
    }
    result[pos.y*p.rows+pos.x] = sum;
}
struct Scan { uint start, heads, kvHeads, width, type, rowBytes, window; float scale; uint staged; };
inline float kv_value(device const uchar *r, uint type, uint width, uint j) {
    device const half *f=(device const half *)r;
    if (!type) {
        ushort h=((device const ushort *)r)[j];
        return (h&0x7c00)==0 ? float(h&1023)*(h&0x8000 ? -0x1p-24f : 0x1p-24f)
                             : float(as_type<half>(h));
    }
    uint b=j/32, n=width/32;
    if (type==1) return float(f[b])*float(as_type<char>(r[2*n+j]));
    uint packedValue=r[4*n+b*16+(j&15)];
    uint nibble=(packedValue>>(4*((j>>4)&1)))&15;
    return float(f[2*b])*float(nibble)+float(f[2*b+1]);
}
kernel void causal_scan(device const float *query [[buffer(0)]],
                        device const uchar *keys [[buffer(1)]],
                        device const uchar *values [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        device float *scratch [[buffer(4)]],
                        constant Scan &p [[buffer(5)]],
                        device const uchar *tailKV [[buffer(6)]],
                        uint2 pos [[thread_position_in_grid]],
                        uint2 grid [[threads_per_grid]]) {
    // One complete SIMD group per query head. Share scores across all
    // output channels, retaining the reference order for both reductions.
    uint lane=pos.x%32, h=pos.x/32;
    uint slot=pos.y*p.heads+h;
    uint head=h/(p.heads/p.kvHeads);
    uint n=p.start+pos.y+1;
    uint first=p.window && n>p.window ? n-p.window : 0;
    device float *scores=scratch+slot*(p.start+grid.y);
    uint span=grid.y*p.heads*(p.start+grid.y);
    bool trace=p.staged==2;
    float peak=-1.0e30f;
    for (uint i=first+lane;i<n;i+=32) {
        device const uchar *k=p.staged==1 && i==p.start ? tailKV+head*p.rowBytes : keys+(i*p.kvHeads+head)*p.rowBytes;
        float dotValue=0;
        uint j=0;
        if (p.type==0) {
            // Match dot_f32_f16: two NEON accumulators, then pairwise add.
            float4 a=0,b=0;
            for (;j+8<=p.width;j+=8) {
                for (uint t=0;t<4;t++) {
                    a[t]=fma(query[slot*p.width+j+t],kv_value(k,0,p.width,j+t),a[t]);
                    b[t]=fma(query[slot*p.width+j+4+t],kv_value(k,0,p.width,j+4+t),b[t]);
                }
            }
            float4 v=a+b;
            dotValue=(v.x+v.y)+(v.z+v.w);
        }
        for (;j<p.width;j++)
            dotValue=fma(query[slot*p.width+j],kv_value(k,p.type,p.width,j),dotValue);
        scores[i]=dotValue*p.scale;
        if (trace) { scores[span+i]=dotValue; scores[2*span+i]=scores[i]; }
        peak=max(peak,scores[i]);
    }
    peak=simd_max(peak);
    for (uint i=first+lane;i<n;i+=32) {
        scores[i]=activation_exp(scores[i]-peak);
        if (trace) scores[3*span+i]=scores[i];
    }
    simdgroup_barrier(mem_flags::mem_device);
    float total=0;
    if (lane==0) for (uint i=first;i<n;i++) total+=scores[i];
    total=simd_broadcast(total,ushort(0));
    if (trace && !lane) { scores[4*span]=peak; scores[5*span]=total; }
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i=first+lane;i<n;i+=32) scores[i]=normalized_ratio(scores[i],total);
    simdgroup_barrier(mem_flags::mem_device);
    for (uint j=lane;j<p.width;j+=32) {
        float acc=0;
        for (uint i=first;i<n;i++) {
            device const uchar *v=p.staged==1 && i==p.start ? tailKV+(head+p.kvHeads)*p.rowBytes : values+(i*p.kvHeads+head)*p.rowBytes;
            acc=fma(scores[i],kv_value(v,p.type,p.width,j),acc);
        }
        out[slot*p.width+j]=acc;
    }
}
kernel void gated_product(device const float *pair [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint2 &shape [[buffer(2)]],
                          uint2 pos [[thread_position_in_grid]]) {
    uint i=pos.y*2*shape.x+pos.x;
    float x=pair[i];
    float a=shape.y ? 0.5f*x*(1.0f+tanh(0.7978845608028654f*(x+0.044715f*x*x*x))) :
                      gate_silu(x);
    out[pos.y*shape.x+pos.x]=a*pair[i+shape.x];
}
)MSL"];
}

void apple_compute_list(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device && device.hasUnifiedMemory)
            fprintf(stderr,"Metal: %s registry=%llu unified=yes recommended_working_set=%llu bytes (partial text offload)\n",
                    device.name.UTF8String,(unsigned long long)device.registryID,
                    (unsigned long long)device.recommendedMaxWorkingSetSize);
        else fputs("Metal: no compatible unified-memory device\n",stderr);
    }
}

AppleCompute *apple_compute_create(uint64_t limit,const uint8_t *mapping,size_t length,
                                   uint64_t shared_limit,int q8_only,int affine64) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory || !device.registryID) return nullptr;
        uint64_t target = device.recommendedMaxWorkingSetSize;
        if (!target || device.currentAllocatedSize >= target) return nullptr;
        uint64_t room = target - device.currentAllocatedSize;
        if (limit > room) limit = room;
        if (limit > device.maxBufferLength) limit = device.maxBufferLength;
        limit &= ~uint64_t(255);
        if (limit < 4096) return nullptr;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO; // macOS 11–14
#pragma clang diagnostic pop
        }
        const char *mode=getenv("VKLLM_METAL_COMPARE");
        if (!mode || q8_only) mode="";
        // Isolate each V14 arithmetic change against V13. Retain the
        // independent long scan and final reduction in the reference route.
        bool panelOnly=!strcmp(mode,"panel-only"), registersOnly=!strcmp(mode,"registers-only");
        bool tailOnly=!strcmp(mode,"tail-only"), eager=!strcmp(mode,"eager");
        bool legacy14=!strcmp(mode,"v14") || !strcmp(mode,"no-panel") ||
            !strcmp(mode,"no-registers") || !strcmp(mode,"no-tail");
        bool v18=!q8_only && (!*mode || !strcmp(mode,"no-input18") || !strcmp(mode,"no-gate18") ||
            !strcmp(mode,"no-head18") || !strcmp(mode,"timeline") || !strcmp(mode,"audit-head") ||
            !strcmp(mode,"head-time") || !strcmp(mode,"profile-batch"));
        bool v17=!q8_only && (v18 || !strcmp(mode,"v17") || !strcmp(mode,"no-twin") || !strcmp(mode,"no-fold-prompt") ||
            !strcmp(mode,"no-share") || !strcmp(mode,"parallel-scores") || !strcmp(mode,"timeline") ||
            !strcmp(mode,"profile-batch") || !strcmp(mode,"audit-head") || !strcmp(mode,"head-time"));
        bool v16=v17 || !strcmp(mode,"v16") || (!q8_only && (!*mode || !strcmp(mode,"no-padding") || !strcmp(mode,"no-join") ||
            !strcmp(mode,"no-scores") || !strcmp(mode,"no-reuse") || !strcmp(mode,"no-scale-top") ||
            !strcmp(mode,"timeline") || !strcmp(mode,"audit-head") || !strcmp(mode,"head-time") ||
            !strcmp(mode,"no-window") || !strcmp(mode,"profile-batch")));
        bool v14=v16 || !strcmp(mode,"v15") || legacy14 || panelOnly || registersOnly || tailOnly || eager || !*mode || !strcmp(mode,"audit-head") || !strcmp(mode,"no-panel") || !strcmp(mode,"no-registers") ||
            !strcmp(mode,"no-final") || !strcmp(mode,"no-window") || !strcmp(mode,"no-tail") ||
            !strcmp(mode,"timeline") || !strcmp(mode,"head-time") || !strcmp(mode,"profile-batch");
        bool v13=v14 || !strcmp(mode,"v13") || !strcmp(mode,"timeline13") || !strcmp(mode,"no-scales") || !strcmp(mode,"no-short") ||
            !strcmp(mode,"no-chain-prompt") || !strcmp(mode,"no-async") || !strcmp(mode,"baseline13") ||
            !strcmp(mode,"timeline") || !strcmp(mode,"head-time") || !strcmp(mode,"profile-batch");
        bool v12=v13 || !strcmp(mode,"v12") || !strcmp(mode,"timeline12") || !strcmp(mode,"no-rates") || !strcmp(mode,"no-triple") ||
            !strcmp(mode,"no-stream") || !strcmp(mode,"no-ring") || !strcmp(mode,"no-wide") ||
            !strcmp(mode,"packed-prompt") || !strcmp(mode,"profile-batch") ||
            !strcmp(mode,"head-time") || !strcmp(mode,"profile");
        bool v11=v12 || !strcmp(mode,"v11") || !strcmp(mode,"profile-v11") || !strcmp(mode,"profile") || !strcmp(mode,"head-time") ||
            !strcmp(mode,"no-batch") || !strcmp(mode,"no-small") || !strcmp(mode,"no-groups") ||
            !strcmp(mode,"batch-only") || !strcmp(mode,"groups-only") || !strcmp(mode,"profile-old") || !strcmp(mode,"profile-batch");
        bool v10=v11 || !strcmp(mode,"split") ||
            !strcmp(mode,"no-gate4") || !strcmp(mode,"no-fold") || !strcmp(mode,"no-top") ||
            !strcmp(mode,"compact") || !strcmp(mode,"head-time") || !strcmp(mode,"split-time");
        bool v9=v10 || !strcmp(mode,"v9") || !strcmp(mode,"bf16") ||
            !strcmp(mode,"no-direct") || !strcmp(mode,"no-long") || !strcmp(mode,"base9");
        bool v8=v9 || !strcmp(mode,"v8") || !strcmp(mode,"packed") ||
            !strcmp(mode,"no-mlp") || !strcmp(mode,"no-prefill") || !strcmp(mode,"no-layout") ||
            !strcmp(mode,"no-state") || !strcmp(mode,"no-overlap") || !strcmp(mode,"no-float");
        bool v7=v8 || !strcmp(mode,"v7") || !strcmp(mode,"float-q8") ||
            !strcmp(mode,"no-simd") || !strcmp(mode,"no-delta") || !strcmp(mode,"no-matrix") || !strcmp(mode,"no-fusion");
        bool control=!strcmp(mode,"control");
        bool v6=v7 || control || !strcmp(mode,"v6") || !strcmp(mode,"no-chain") || !strcmp(mode,"no-pick") || !strcmp(mode,"no-tile") || !strcmp(mode,"no-four");
        bool v5=v6 || !strcmp(mode,"v5");
        if (affine64) options.preprocessorMacros=@{@"VK_AFFINE64": @1};
        NSString *program=source();
        if (v5) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_decode.inc"
        ]];
        NSString *previous=program;
        if (v6) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v6.inc"
        ]];
        NSString *six=program;
        if (v7) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v7.inc"
#include "metal_delta7.inc"
        ]];
        NSString *seven=program;
        if (v8) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v8.inc"
"\n#define VKLLM_GROUP_STATE 1\n"
#include "metal_delta7.inc"
"\n#undef VKLLM_GROUP_STATE\n"
        ]];
        NSString *eight=program;
        if (v9) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v9.inc"
        ]];
        NSString *withoutMma=program;
        bool mma=v8 && strcmp(mode,"no-prefill") && [device supportsFamily:MTLGPUFamilyApple7];
        if (mma) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_prefill8.inc"
        ]];
        NSString *nine=program;
        if (v10) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v10.inc"
        ]];
        NSString *ten=program;
        if (v11) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v11.inc"
        ]];
        NSString *eleven=program;
        if (v12) {
            program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v12.inc"
            ]];
            if (mma) program=[program stringByAppendingString:[NSString stringWithUTF8String:
"\n#define VKLLM_PROMPT32 1\n"
#include "metal_prefill8.inc"
"\n#undef VKLLM_PROMPT32\n"
            ]];
        }
        NSString *twelve=program;
        if (v13) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v13.inc"
        ]];
        NSString *thirteen=program;
        if (v14) program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v14.inc"
        ]];
        NSString *fifteen=program;
        // Keep the prior shader source available if a device rejects the
        // optional shuffle path, including during library compilation.
        if (v16) program=[@"#define VKLLM_SCORE8 1\n" stringByAppendingString:program];
        if (v16) {
            program=[program stringByAppendingString:[NSString stringWithUTF8String:
#include "metal_v16.inc"
            ]];
            if (mma) program=[program stringByAppendingString:[NSString stringWithUTF8String:
"\n#define VKLLM_PADDED 1\n"
#include "metal_prefill8.inc"
"\n#undef VKLLM_PADDED\n"
            ]];
        }
        // Compile only the selected loops. Retry the unmodified library on older drivers.
        NSString *reference17=program;
        bool fastInput=v18 && strcmp(mode,"no-input18");
        bool fastGate=v18 && strcmp(mode,"no-gate18");
        bool fastHead=v18 && strcmp(mode,"no-head18");
        if (fastInput) program=[@"#define VK_INPUT18 1\n" stringByAppendingString:program];
        if (fastGate) program=[@"#define VK_GATE18 1\n" stringByAppendingString:program];
        if (fastHead) program=[@"#define VK_HEAD18 1\n" stringByAppendingString:program];
        id<MTLLibrary> library = [device newLibraryWithSource:program options:options error:&error];
        if (!library && v18) {
            fprintf(stderr,"Metal V18 library unavailable: %s. Retrying without fast loops.\n",error.localizedDescription.UTF8String);
            fastInput=fastGate=fastHead=false;
            library=[device newLibraryWithSource:reference17 options:options error:&error];
        }
        if (!library && v16) {
            fprintf(stderr,"Metal V16 library unavailable: %s. Retrying V15.\n",error.localizedDescription.UTF8String);
            v16=false;
            library=[device newLibraryWithSource:fifteen options:options error:&error];
        }
        if (!library && v14) {
            fprintf(stderr,"Metal V14 library unavailable: %s. Retrying V13.\n",error.localizedDescription.UTF8String);
            v14=false;
            library=[device newLibraryWithSource:thirteen options:options error:&error];
        }
        if (!library && v13) {
            fprintf(stderr,"Metal V13 library unavailable: %s. Retrying V12.\n",error.localizedDescription.UTF8String);
            v13=false;
            library=[device newLibraryWithSource:twelve options:options error:&error];
        }
        if (!library && v12) {
            fprintf(stderr,"Metal V12 library unavailable: %s. Retrying V11.\n",error.localizedDescription.UTF8String);
            v12=false;
            library=[device newLibraryWithSource:eleven options:options error:&error];
        }
        if (!library && v11) {
            fprintf(stderr,"Metal V11 library unavailable: %s. Retrying V10.\n",error.localizedDescription.UTF8String);
            v11=false;
            library=[device newLibraryWithSource:ten options:options error:&error];
        }
        if (!library && v10) {
            fprintf(stderr,"Metal V10 library unavailable: %s. Retrying V9.\n",error.localizedDescription.UTF8String);
            v10=false;
            library=[device newLibraryWithSource:nine options:options error:&error];
        }
        if (!library && mma) {
            fprintf(stderr,"Metal matrix shader unavailable: %s. Using prior prompt route.\n",error.localizedDescription.UTF8String);
            mma=false;
            library=[device newLibraryWithSource:withoutMma options:options error:&error];
        }
        if (!library && v9) {
            fprintf(stderr,"Metal V9 shader unavailable: %s. Trying V8.\n",error.localizedDescription.UTF8String);
            v9=false;
            library=[device newLibraryWithSource:eight options:options error:&error];
        }
        if (!library && v8) {
            fprintf(stderr,"Metal V8 shader unavailable: %s. Trying V7.\n",error.localizedDescription.UTF8String);
            v8=false;
            library=[device newLibraryWithSource:seven options:options error:&error];
        }
        if (!library && v7) {
            fprintf(stderr,"Metal V7 shader unavailable: %s. Trying V6.\n",error.localizedDescription.UTF8String);
            v7=false;
            library=[device newLibraryWithSource:six options:options error:&error];
        }
        if (!library && v6) {
            fprintf(stderr,"Metal V6 shader unavailable: %s. Trying V5.\n",error.localizedDescription.UTF8String);
            v6=false;
            library=[device newLibraryWithSource:previous options:options error:&error];
        }
        if (!library && v5) {
            fprintf(stderr,"Metal decode shader unavailable: %s. Using previous operations.\n",
                    error ? error.localizedDescription.UTF8String : "no library");
            library=[device newLibraryWithSource:source() options:options error:&error];
        }
        id<MTLFunction> fn = [library newFunctionWithName:@"project_rows"];
        id<MTLComputePipelineState> pipeline = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!pipeline) {
            fprintf(stderr,"Metal shader creation failed: %s\n",error ? error.localizedDescription.UTF8String : "no function");
            return nullptr;
        }
        AppleCompute *s = new (std::nothrow) AppleCompute{};
        if (!s) return nullptr;
        s->affine64=affine64!=0;
        s->twinRows=v17 && v16 && strcmp(mode,"no-twin");
        s->foldPrompt=v17 && v16 && strcmp(mode,"no-fold-prompt");
        s->shareScales=v16 && !strcmp(mode,"v17");
        s->fastInput=fastInput; s->fastGate=fastGate; s->fastHead=fastHead;
        s->pipeline = pipeline;
        s->q8_only=q8_only!=0;
        if (v5) {
            auto load=[&](NSString *name) -> id<MTLComputePipelineState> {
                id<MTLFunction> f=[library newFunctionWithName:name];
                if (!f) return nil;
                NSError *failure=nil;
                id<MTLComputePipelineState> ps=[device newComputePipelineStateWithFunction:f error:&failure];
                if (!ps) fprintf(stderr,"Metal %s unavailable: %s\n",name.UTF8String,
                                 failure ? failure.localizedDescription.UTF8String : "missing pipeline");
                return ps;
            };
            s->normPack=load(@"residual_pack");
            s->rates=load(@"delta_rates");
            s->delta=load(@"delta_step");
            s->pack=load(@"block_pack");
            s->residual=load(@"add_residual");
            s->tile=load(@"project_q8_tile");
            if (v6) {
                s->four=load(@"project_four");
                s->wide4=!v7 && !control && strcmp(mode,"no-four")!=0;
                s->profileFirst=!strcmp(mode,"profile-v11") || !strcmp(mode,"profile") || !strcmp(mode,"profile-old") || !strcmp(mode,"profile-batch");
                s->tile4=!v7 && !control && strcmp(mode,"no-tile")!=0;
                if (!q8_only && strcmp(mode,"no-pick")) s->best=load(@"best_token");
                s->prepare=load(@"prepare_heads");
                s->gatePack=load(@"gate_pack");
                s->chain=strcmp(mode,"no-chain") && s->prepare && s->gatePack.threadExecutionWidth==32;
            }
        }
        if (v7) {
            s->v7=true;
            auto pipeline7=[&](NSString *name) -> id<MTLComputePipelineState> {
                id<MTLFunction> f=[library newFunctionWithName:name];
                return f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
            };
            s->simdQ8=pipeline7(@"project_simd");
            s->matrixQ8=pipeline7(@"project_matrix");
            if (strcmp(mode,"no-delta")) s->deltaSimd=pipeline7(@"delta_step_simd");
            if (s->deltaSimd.threadExecutionWidth!=32 || s->deltaSimd.maxTotalThreadsPerThreadgroup<128)
                s->deltaSimd=nil;
            s->v14=v14;
            s->v13=v13;
            s->stageTiming=!strcmp(mode,"timeline13") || !strcmp(mode,"timeline") || !strcmp(mode,"timeline12");
            s->v12=v12;
            if (v12) {
                auto tile=[&](NSString *name,unsigned threads) -> id<MTLComputePipelineState> {
                    id<MTLComputePipelineState> ps=pipeline7(name);
                    return ps.threadExecutionWidth==32 && ps.maxTotalThreadsPerThreadgroup>=threads &&
                        ps.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength ? ps : nil;
                };
                if (v14) {
                    if (panelOnly || (legacy14 && strcmp(mode,"no-panel"))) s->panelInputs=tile(@"panel_inputs",64);
                    if (registersOnly || (legacy14 && strcmp(mode,"no-registers"))) s->gateRegisters=tile(@"gate_registers",64);
                    if (strcmp(mode,"no-final")) s->finishBest=tile(@"finish_best",256);
                    if (strcmp(mode,"no-window")) s->windowScan=tile(@"window_scan",256);
                    if (v16) {
                        if (mma && strcmp(mode,"no-padding")) s->paddedPrompt=tile(@"prompt_padded",256);
                        if (mma && strcmp(mode,"no-join")) s->promptNorm=tile(@"prompt_norm",128);
                        if (strcmp(mode,"no-scale-top")) s->scaleTop=tile(@"scale_top",64);
                        s->parallelScores=v17 ? !strcmp(mode,"parallel-scores") : strcmp(mode,"no-scores");
                        s->reuseInputs=strcmp(mode,"no-reuse");
                    }
                    s->promptTail=s->promptNorm || tailOnly || (legacy14 && strcmp(mode,"no-tail"));
                    s->lazyPrompt=!legacy14 && !eager && !q8_only;
                    s->auditHead=!strcmp(mode,"audit-head");
                }
                if (strcmp(mode,"no-rates")) s->rateBatch=tile(@"batch_rates",64);
                if (strcmp(mode,"no-triple")) s->triple=tile(@"triple_rows",64);
                if (v13 && strcmp(mode,"baseline13")) {
                    if (strcmp(mode,"no-scales")) s->scaleRows=tile(@"scale_rows",64);
                    if (strcmp(mode,"no-short")) s->shortScan=tile(@"short_scan",256);
                    if (mma && strcmp(mode,"no-chain-prompt")) s->promptPack=tile(@"pack_prompt",32);
                    s->overlapPrompt=strcmp(mode,"no-async");
                }
                if (!v13 && strcmp(mode,"no-stream")) s->streamRows=tile(@"long_stream",64);
                if (!v13 && mma && strcmp(mode,"no-wide")) s->widePrompt=tile(@"prompt_wide",256);
                s->directRing=strcmp(mode,"no-ring");
                s->packedPrompt=!strcmp(mode,"packed-prompt");
            }
            s->v11=v11;
            if (v11 && strcmp(mode,"profile-old")) {
                s->profileBatch=!strcmp(mode,"profile-batch") || !strcmp(mode,"profile-v11");
                s->batchRows=strcmp(mode,"no-batch") && strcmp(mode,"groups-only");
                s->narrowRows=strcmp(mode,"no-small") && strcmp(mode,"batch-only") && strcmp(mode,"groups-only");
                s->batchPipeline=pipeline7(@"batch_rows");
                if (strcmp(mode,"no-groups") && strcmp(mode,"batch-only")) s->groupGate=pipeline7(@"gate_groups");
                if (s->batchPipeline.threadExecutionWidth!=32 || s->batchPipeline.maxTotalThreadsPerThreadgroup<64)
                    s->batchPipeline=nil;
                if (s->groupGate.threadExecutionWidth!=32 || s->groupGate.maxTotalThreadsPerThreadgroup<64)
                    s->groupGate=nil;
            }
            s->v10=v10;
            if (v10) {
                if (strcmp(mode,"no-gate4")) s->gateFour=pipeline7(@"gate_four");
                if (!v11 && strcmp(mode,"no-top")) s->vocabTop=pipeline7(@"vocab_top");
                if (s->gateFour.threadExecutionWidth!=32 || s->gateFour.maxTotalThreadsPerThreadgroup<64) s->gateFour=nil;
                if (s->vocabTop.threadExecutionWidth!=32 || s->vocabTop.maxTotalThreadsPerThreadgroup<64) s->vocabTop=nil;
                s->foldResidual=strcmp(mode,"no-fold") && !s->profileFirst;
                s->compactNorm=!strcmp(mode,"compact");
                s->splitRequested=!affine64 && (!strcmp(mode,"split") || !strcmp(mode,"split-time"));
                s->headTimer=!strcmp(mode,"head-time") || !strcmp(mode,"split-time");
            }
            s->v9=v9;
            if (v9 && strcmp(mode,"base9")) {
                if (strcmp(mode,"no-direct")) s->directRows=pipeline7(@"direct_rows");
                if (strcmp(mode,"no-long")) s->longRows=pipeline7(@"long_rows");
                if (s->directRows.threadExecutionWidth!=32 || s->directRows.maxTotalThreadsPerThreadgroup<64)
                    s->directRows=nil;
                if (s->longRows.threadExecutionWidth!=32 || s->longRows.maxTotalThreadsPerThreadgroup<64)
                    s->longRows=nil;
                s->bf16=(!strcmp(mode,"bf16") || s->compactNorm) && s->longRows;
            }
            s->v8=v8;
            s->floatInput=!strcmp(mode,"float-q8") || (v8 && strcmp(mode,"packed"));
            if (v8) {
                if (!affine64) s->stripe=pipeline7(@"project_stripe");
                if (s->stripe.threadExecutionWidth!=32 || s->stripe.maxTotalThreadsPerThreadgroup<32) s->stripe=nil;
                if (mma) s->mma=pipeline7(@"prompt_mma");
                if (s->mma.threadExecutionWidth!=32 || s->mma.maxTotalThreadsPerThreadgroup<128 ||
                    s->mma.staticThreadgroupMemoryLength>device.maxThreadgroupMemoryLength) s->mma=nil;
                s->mlp8=strcmp(mode,"no-mlp")!=0;
                s->layout8=!v9 && strcmp(mode,"no-layout")!=0;
                if (strcmp(mode,"no-state")) {
                    id<MTLComputePipelineState> grouped=pipeline7(@"delta_step_grouped");
                    if (grouped.threadExecutionWidth==32 && grouped.maxTotalThreadsPerThreadgroup>=128) {
                        s->deltaSimd=grouped;
                        s->state8=true;
                    }
                }
                const char *splitEnv=getenv("VKLLM_METAL_SPLIT_SUBMIT");
                s->overlap8=(!strcmp(mode,"overlap8") || (splitEnv && atoi(splitEnv)!=0)) && !s->profileFirst;
                s->extendFloat=s->floatInput && strcmp(mode,"no-float");
            }
            s->fuseHead=strcmp(mode,"no-fusion") && !s->profileFirst;
            s->caps={(int)s->simdQ8.threadExecutionWidth,(int)device.maxThreadsPerThreadgroup.width,
                     (int)device.maxThreadgroupMemoryLength,
                     s->simdQ8.maxTotalThreadsPerThreadgroup>=32 && strcmp(mode,"no-simd"),
                     !affine64 && !v8 && s->matrixQ8.maxTotalThreadsPerThreadgroup>=64 && strcmp(mode,"no-matrix"),
                     !strcmp(mode,"packed") || s->floatInput ? 4 : 1024};
        }
        bool v4=!strcmp(mode,"v4");
        s->legacy=!strcmp(mode,"legacy");
        s->gpu_gate=(!q8_only && (v5 || v4)) || s->legacy || !strcmp(mode,"gate");
        s->gpu_scan=(!q8_only && (v5 || v4)) || s->legacy || !strcmp(mode,"attention");
        s->gpu_float=s->legacy || !strcmp(mode,"float");
        if (*mode && strcmp(mode,"v3") && !s->gpu_gate && !s->gpu_scan && !s->gpu_float) {
            fputs("Invalid VKLLM_METAL_COMPARE (v17, no-input18, no-gate18, no-head18, v16, no-twin, no-fold-prompt, no-share, parallel-scores, v15, no-padding, no-join, no-scores, no-reuse, no-scale-top, v14, eager, panel-only, registers-only, tail-only, audit-head, v13, timeline13, no-panel, no-registers, no-final, no-window, no-tail, v12, no-scales, no-short, no-chain-prompt, no-async, baseline13, timeline, timeline12, v11, profile-v11, no-rates, no-triple, no-stream, no-ring, no-wide, packed-prompt, no-batch, no-small, no-groups, batch-only, groups-only, profile-batch, profile-old, v9, split, no-gate4, no-fold, no-top, compact, head-time, split-time, v8, base9, bf16, no-direct, no-long, v7, no-mlp, no-prefill, no-layout, no-state, no-overlap, no-float, control, v6, packed, float-q8, no-simd, no-delta, no-matrix, no-fusion, profile, no-pick, no-chain, no-four, no-tile, v5, v4, v3, legacy, gate, attention or float)\n",stderr);
            delete s;
            return nullptr;
        }
        id<MTLFunction> q8=[library newFunctionWithName:@"project_q8"];
        if (q8) s->q8=[device newComputePipelineStateWithFunction:q8 error:&error];
        id<MTLFunction> scan = [library newFunctionWithName:@"causal_scan"];
        id<MTLFunction> gate = [library newFunctionWithName:@"gated_product"];
        if (scan) s->attention=[device newComputePipelineStateWithFunction:scan error:&error];
        if (gate) s->gate=[device newComputePipelineStateWithFunction:gate error:&error];
        if (!s->attention || !s->gate) {
            fprintf(stderr,"Metal pipeline creation failed: %s\n",error ? error.localizedDescription.UTF8String : "missing kernel");
            delete s;
            return nullptr;
        }
        s->queue = [device newCommandQueue];
        s->arena = [device newBufferWithLength:limit options:MTLResourceStorageModeShared];
        if (!s->queue || !s->arena || !s->arena.contents) { delete s; return nullptr; }
        // map_file owns one file-backed VM region. Never wrap heap, draft,
        // repacked or arbitrary tensor pointers. No GPU writes target it.
        size_t page=(size_t)getpagesize();
        if (mapping && length && !(uintptr_t(mapping)%page) && length<=SIZE_MAX-page &&
            s->q8 && !(s->q8.threadExecutionWidth%4)) {
            size_t extent=((length+page-1)/page)*page;
            if (extent<=device.maxBufferLength && extent<=room-limit &&
                shared_limit>=limit && extent<=shared_limit-limit) {
                s->weights=[device newBufferWithBytesNoCopy:(void *)mapping length:extent
                                  options:MTLResourceStorageModeShared deallocator:nil];
                if (s->weights) {
                    s->base=uintptr_t(mapping);
                    s->length=length;
                }
            }
        }
        s->stack=v5 && !s->q8_only && s->weights && s->q8.threadExecutionWidth==32 &&
            s->normPack.threadExecutionWidth==32 && s->normPack.maxTotalThreadsPerThreadgroup>=128 &&
            s->delta.threadExecutionWidth==32 && s->delta.maxTotalThreadsPerThreadgroup>=128 &&
            s->rates.threadExecutionWidth==32 && s->pack.threadExecutionWidth==32 && s->residual;
        if (s->stack) {
            uint64_t budget=room<shared_limit ? room : shared_limit;
            s->room=budget-limit-s->weights.length;
        }
        fprintf(stderr,"METAL_WEIGHTS mapped=%zu mode=%s\n",s->length,
                s->q8_only?"q8-only":"mixed");
        if (s->q8_only && !s->weights) {
            fputs("Metal Q8 requires a compatible mapped weight buffer and sufficient shared memory.\n",stderr);
            delete s;
            return nullptr;
        }
        fprintf(stderr,"METAL_OPEN device=%s registry=%llu workspace=%llu placement=partial-operations state=%s\n",
            device.name.UTF8String,(unsigned long long)device.registryID,(unsigned long long)limit,s->stack?"shared-eligible":"cpu");
        return s;
    }
}

void apple_compute_report(const AppleCompute *s, const char *boundary) {
    if (!s) return;
    fprintf(stderr,"METAL_V18 boundary=%s input4=%llu gate4=%llu head4=%llu\n",
        boundary,s->fastInputJobs,s->fastGateJobs,s->fastHeadJobs);
    fprintf(stderr,"METAL_V17 boundary=%s affine64=%d twin=%llu folded_prompt=%llu shared_scales=%llu\n",
        boundary,s->affine64,s->twinJobs,s->foldPromptJobs,s->sharedScaleJobs);
    fprintf(stderr,"METAL_V16 boundary=%s padded=%llu joined_norm=%llu parallel_scores=%llu reused_inputs=%llu scale_top=%llu\n",
        boundary,s->paddedJobs,s->normJobs,s->scoreJobs,s->reuseJobs,s->scaleTopJobs);
    fprintf(stderr,"METAL_V15 boundary=%s deferred_pack=%d direct_only_jobs=%llu\n",
        boundary,s->lazyPrompt,s->directOnlyJobs);
    fprintf(stderr,"METAL_V14 boundary=%s enabled=%d panels=%llu register_pairs=%llu parallel_final=%llu extended_scans=%llu prompt_tails=%llu head_checks=%llu head_differences=%llu\n",
        boundary,s->v14,s->panelJobs,s->registerJobs,s->finalGroups,s->windowJobs,s->tailJobs,s->headChecks,s->headDifferences);
    fprintf(stderr,"METAL_V13 boundary=%s enabled=%d scale_rows=%llu short_scans=%llu prompt_chains=%llu async_pairs=%llu cpu_overlap_window_ms=%.4f prompt_wait_ms=%.4f\n",
        boundary,s->v13,s->scaleJobs,s->shortJobs,s->mlpChains,s->overlapJobs,s->overlapMs,s->promptWaitMs);
    fprintf(stderr,"METAL_TRAFFIC boundary=%s steps=%llu projection_bytes=%llu recurrent_rw=%llu kv_payload=%llu stack_gpu_ms=%.4f logical_GB_s=%.3f\n",
        boundary,s->measuredSteps,s->modelBytes,s->stateBytes,s->kvBytes,s->decodeGpuMs,
        s->decodeGpuMs>0?(s->modelBytes+s->stateBytes+s->kvBytes)/(1e6*s->decodeGpuMs):0.);
    fprintf(stderr,"METAL_V12 boundary=%s enabled=%d rates=%llu triple=%llu stream=%llu wide=%llu ring_writes=%llu ring_bytes_avoided=%llu packed_prompt=%d\n",
        boundary,s->v12,s->rateJobs,s->tripleJobs,s->streamJobs,s->wideJobs,s->ringWrites,s->ringSaved,s->packedPrompt);
    fprintf(stderr,"METAL_V11 boundary=%s enabled=%d batches=%llu saved_dispatch=%llu small=%llu gate_groups=%llu encode_ms=%.4f\n",
        boundary,s->v11,s->batches,s->savedDispatch,s->narrowJobs,s->groupJobs,s->encodeMs);
    fprintf(stderr,"METAL_V10 boundary=%s enabled=%d gate4=%llu folded=%llu compact_norm=%llu top=%llu split=%llu split_bytes=%llu split_ms=%.3f timed_heads=%llu head_gpu_ms=%.4f weight_GB_s=%.3f\n",
        boundary,s->v10,s->gateTiles,s->folds,s->compactRows,s->topJobs,s->splitJobs,
        (unsigned long long)(s->splitValues.length+s->splitScales.length),s->splitMs,s->headTimed,s->headMs,
        s->headMs>0?s->headBytes/(1e6*s->headMs):0.0);
    fprintf(stderr,"METAL_V9 boundary=%s enabled=%d direct_rows=%llu long_rows=%llu bf16_pairs=%llu activation_bytes_avoided=%llu direct_weight_bytes=%llu long_weight_bytes=%llu\n",
        boundary,s->v9,s->directJobs,s->longJobs,s->bf16Jobs,s->bytesSaved,s->vectorBytes,s->longBytes);
    fprintf(stderr,"METAL_V8 boundary=%s enabled=%d mlp=%llu prompt_mma=%llu stripes=%llu grouped_state=%llu overlapped=%llu direct_features=%llu\n",
        boundary,s->v8,s->mlpJobs,s->promptTiles,s->stripes,s->wideState,s->overlaps,s->directFeatures);
    fprintf(stderr,"METAL_V7 boundary=%s enabled=%d lanes=%d min_rows=%d simd_q8=%llu float_q8=%llu matrix_q8=%llu simd_delta=%llu fused_head=%llu\n",
        boundary,s->v7,s->caps.lanes,s->caps.min_rows,s->simdJobs,s->floatJobs,s->matrixJobs,s->simdSteps,s->finalPicks);
    fprintf(stderr,"METAL_TIME boundary=%s timed=%llu wait_ms=%.3f gpu_ms_by_command projection=%.3f scan=%.3f gate=%.3f prefill=%.3f stack=%.3f pick=%.3f joined_attention=%llu picks=%llu four_rows=%llu four_tokens=%llu\n",
        boundary,s->timed,s->waitMs,s->gpuMs[0],s->gpuMs[1],s->gpuMs[2],s->gpuMs[3],s->gpuMs[4],s->gpuMs[5],s->joined,s->picks,s->wide,s->prompt4);
    fprintf(stderr,"METAL_DECODE boundary=%s enabled=%d delta_layers=%llu runs=%llu dispatches=%llu rejected=%llu kv_direct=%llu ring_direct=%llu shared_bytes=%llu state_extra=%llu tiled_jobs=%llu paired_rows=%llu replay_hits=%llu submits_per_run=%.2f\n",
        boundary,s->stack,s->steps,s->runs,s->chained,s->rejects,s->resident_scans,s->direct_history,s->bound,s->extra,s->tiled,s->row_pairs,
        (unsigned long long)s->replayHits, s->runs ? (double)s->submissions/(double)s->runs : 0.0);
    fprintf(stderr,"METAL_PAIR boundary=%s fused=%llu fused_silu=%llu borrowed_bytes=%llu legacy=%d gpu_gate=%d gpu_attention=%d gpu_float=%d\n",
        boundary,(unsigned long long)s->pairs,(unsigned long long)s->fused_silu,(unsigned long long)s->borrowed,
        s->legacy,s->gpu_gate,s->gpu_scan,s->gpu_float);
    fprintf(stderr,"METAL_WORK boundary=%s submissions=%llu mapped_q8_jobs=%llu q8_batches=%llu streamed_weight_bytes=%llu\n",
            boundary,(unsigned long long)s->submissions,(unsigned long long)s->q8_jobs,
            (unsigned long long)s->q8_batches,(unsigned long long)s->streamed_weights);
    fprintf(stderr,"METAL_ROUTE boundary=%s attention=%llu gates=%llu workspace=%llu completed_tiles=%llu cpu_fallback_jobs=%llu copied_in=%llu copied_out=%llu failed=%d\n",
        boundary,(unsigned long long)s->scans,(unsigned long long)s->gates,(unsigned long long)s->arena.length,
        (unsigned long long)s->completed,(unsigned long long)s->fallback,
        (unsigned long long)s->uploads,(unsigned long long)s->downloads,(int)s->failed);
}
void apple_compute_destroy(AppleCompute *s) {
    if (!s) return;
    apple_compute_report(s,"close");
    for (unsigned i=0;i<s->region_count;i++) {
        SharedRegion &r=s->regions[i];
        if (r.slot && *r.slot==r.alternate.contents) {
            memcpy(r.base,*r.slot,r.primary.length);
            *r.slot=(float *)r.base;
        }
    }
    if (s->replayPlans) { free(s->replayPlans); s->replayPlans=nullptr; }
    delete s;
}

int apple_compute_stack_enabled(const AppleCompute *s) {
    return s && s->stack && !s->failed;
}

void apple_compute_bind(AppleCompute *s,void *base,size_t bytes,float **slot) {
    if (!apple_compute_stack_enabled(s) || !base || !bytes || s->region_count>=2*MAX_LAYERS ||
        (slot && *slot!=base) || uintptr_t(base)%getpagesize() || bytes%getpagesize() ||
        bytes>s->room/(slot?2:1) || bytes>s->queue.device.maxBufferLength) return;
    @autoreleasepool {
        id<MTLDevice> device=s->queue.device;
        id<MTLBuffer> primary=[device newBufferWithBytesNoCopy:base length:bytes
                                      options:MTLResourceStorageModeShared deallocator:nil];
        if (!primary) return;
        id<MTLBuffer> alternate=nil;
        if (slot) {
            alternate=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!alternate) return;
            s->extra+=bytes;
            s->room-=bytes;
        }
        s->regions[s->region_count++]={base,slot,primary,alternate};
        s->bound+=bytes;
        s->room-=bytes;
    }
}

static id<MTLBuffer> shared_view(AppleCompute *s,const void *ptr,size_t bytes,size_t &offset) {
    for (unsigned i=0;i<s->region_count;i++) {
        const SharedRegion &r=s->regions[i];
        size_t at=uintptr_t(ptr)-uintptr_t(r.base);
        if (!r.slot && !(at%256) && at<r.primary.length && bytes<=r.primary.length-at) {
            offset=at;
            return r.primary;
        }
    }
    return nil;
}

static size_t aligned(size_t n) { return (n+255)&~size_t(255); }

static void finish(AppleCompute *s,id<MTLCommandBuffer> cmd,int kind) {
    uint64_t start=clock_gettime_nsec_np(CLOCK_MONOTONIC);
    [cmd waitUntilCompleted];
    double waited=(clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)*1e-6;
    s->waitMs+=waited;
    if (kind==3) s->promptWaitMs+=waited;
    if (cmd.GPUStartTime>0 && cmd.GPUEndTime>=cmd.GPUStartTime) {
        s->gpuMs[kind]+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
        ++s->timed;
    }
}

static int submit(AppleCompute *s, id<MTLComputePipelineState> pipeline,
                  unsigned columns, unsigned tokens, const size_t *offsets, unsigned count,
                  const void *params, size_t bytes, const int8_t *levels,
                  id<MTLBuffer> keys=nil,id<MTLBuffer> values=nil) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;
        [enc setComputePipelineState:pipeline];
        for (unsigned i=0;i<count;i++)
            [enc setBuffer:(i==1 && keys ? keys : i==2 && values ? values : s->arena) offset:offsets[i] atIndex:i];
        [enc setBytes:params length:bytes atIndex:count];
        if (pipeline==s->attention) [enc setBuffer:s->arena offset:0 atIndex:6];
        if (levels) [enc setBytes:levels length:16 atIndex:count+1];
        [enc dispatchThreads:MTLSizeMake(columns,tokens,1)
              threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        [enc endEncoding];
        ++s->submissions;
        [cmd commit];
        finish(s,cmd,pipeline==s->attention?1:pipeline==s->gate?2:0);
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr,"Metal submission failed: %s\n",
                    cmd.error ? cmd.error.localizedDescription.UTF8String : "no completion");
            return -1;
        }

        return 0;
    }
}

int apple_compute_project(AppleCompute *s, int q8_group, const QMat *w, int tokens, const float *x, int stride,
                          const int8_t *q, const float *scales, float *dst, int dst_stride) {
    if (!s || s->q8_only) return 1;
    if (s->weights && !s->legacy && w && (weight_is_q8(w->type) ||
        (q8_group && w->type==WT_F32 && !s->gpu_float))) return 1;
    ++s->fallback;
    if (s->failed || !w || !w->data || !dst || tokens<=0 || w->cols<=0 || w->cols>INT32_MAX/4 ||
        w->rows<=0 || w->rows>dst_stride || w->row_bytes!=weight_row_bytes(w->type,w->cols)) return 1;
    unsigned fmt;
    switch (w->type) {
        case WT_F32: fmt=DenseF32; break;
        case WT_F16: fmt=DenseF16; break;
        case WT_GG_Q4_K: fmt=Block4K; break;
        case WT_GG_Q6_K: fmt=Block6K; break;
        case WT_Q8: fmt=Signed8; break;
        case WT_Q4: fmt=Signed4; break;
        case WT_Q2: fmt=Signed2; break;
        case WT_Q3: fmt=Asym3; break;
        case WT_Q2A: fmt=Asym2; break;
        case WT_IQ4NL: case WT_KF4: fmt=Lookup4; break;
        default: return 1;
    }
    const bool block=fmt==Block4K || fmt==Block6K;
    const bool fp=fmt==DenseF32 || fmt==DenseF16 || block;
    const size_t cols=w->cols, cap=s->arena.length;
    if (fp ? (!x || stride<w->cols) : (!q || !scales || cols%32)) return 1;
    if ((block || fmt==Asym3 || fmt==Asym2) && cols%256) return 1;
    if (!w->row_bytes || w->row_bytes>cap || cols>cap || (uint64_t)w->rows>SIZE_MAX/w->row_bytes) return 1;
    const size_t xb=cols*(fp?4:1), db=fp?0:XD_ROW(cols/32)*sizeof(float);
    if ((size_t)tokens>cap/xb) return 1;
    // Bind a separate aligned dummy scale region for full-precision jobs.
    // The shader must never see overlapping writable and read-only bindings.
    size_t scale_region=fp ? 256 : aligned(tokens*db);
    size_t input=aligned(tokens*xb)+scale_region;
    if (input+512>=cap) return 1;
    size_t batch=(cap-input-512)/(w->row_bytes+sizeof(float)*tokens);
    if (!batch) return 1;
    uint8_t *base=(uint8_t *)s->arena.contents;
    const size_t wx=aligned(batch*w->row_bytes), wd=wx+aligned(tokens*xb), wy=wd+scale_region;
    if (wy+batch*tokens*4>cap) return 1;
    if (fp) {
        memset(base+wd,0,scale_region);
        for (int t=0;t<tokens;t++) memcpy(base+wx+t*xb,x+(size_t)t*stride,xb);
    } else {
        memcpy(base+wx,q,tokens*xb);
        memcpy(base+wd,scales,tokens*db);
    }
    s->uploads+=tokens*(xb+db);
    for (size_t start=0;start<(size_t)w->rows;start+=batch) {
        size_t rows=(size_t)w->rows-start;
        if (rows>batch) rows=batch;
        Shape p={(uint32_t)cols,(uint32_t)w->row_bytes,(uint32_t)rows,fmt};
        memcpy(base,w->data+start*w->row_bytes,rows*w->row_bytes);
        s->uploads+=rows*w->row_bytes;
        s->streamed_weights+=rows*w->row_bytes;
        const int8_t *levels=w->type==WT_KF4?KF4_VALUES:IQ4NL_VALUES;
        const size_t offsets[]={0,wx,wd,wy};
        if (submit(s,s->pipeline,p.rows,tokens,offsets,4,&p,sizeof p,levels)) {
            s->failed=true;
            fputs("Metal command failed. Disabling partial text offload and recomputing on CPU.\n",stderr);
            return -1;
        }
        const float *out=(const float *)(base+wy);
        for (size_t i=0;i<rows*tokens;i++) if (!isfinite(out[i])) {
            s->failed=true;
            fputs("Metal returned nonfinite output. Recomputing on CPU.\n",stderr);
            return -1;
        }
        for (int t=0;t<tokens;t++) memcpy(dst+(size_t)t*dst_stride+start,out+t*rows,rows*4);
        s->downloads+=rows*tokens*4;
        ++s->completed;
    }
    --s->fallback;
    return 0;
}

static int publish(AppleCompute *s, int status, float *out, size_t offset, size_t bytes) {
    const float *data=(const float *)((const uint8_t *)s->arena.contents+offset);
    if (!status) for (size_t i=0;i<bytes/4;i++) if (!isfinite(data[i])) { status=-1; break; }
    if (status) {
        s->failed=true;
        fputs("Metal operation failed. Recomputing on CPU for this session.\n",stderr);
        return -1;
    }
    memcpy(out,data,bytes);
    s->downloads+=bytes;
    --s->fallback;
    return 0;
}

int apple_compute_gate(AppleCompute *s, int q8_group,const float *pair,float *out,int tokens,int width,int gelu) {
    if (!s || s->q8_only || (q8_group && s->weights && !s->gpu_gate)) return 1;
    ++s->fallback;
    if (s->failed || !pair || !out || tokens<=0 || width<=0) return 1;
    size_t count=(size_t)tokens*width;
    if (count>s->arena.length/12) return 1;
    // A projection pair may be borrowed from the same arena. Keep it
    // untouched for CPU recovery even if the GPU gate fails.
    size_t offset=uintptr_t(pair)-uintptr_t(s->arena.contents);
    bool borrowed=offset<s->arena.length;
    if (!borrowed) offset=0;
    size_t offsets[]={offset,offset+aligned(count*8)};
    if (offsets[1]+count*4>s->arena.length) return 1;
    if (!borrowed) {
        memcpy(s->arena.contents,pair,count*8);
        s->uploads+=count*8;
    }
    uint32_t shape[]={(uint32_t)width,(uint32_t)!!gelu};
    int rc=submit(s,s->gate,width,tokens,offsets,2,shape,sizeof shape,nullptr);
    rc=publish(s,rc,out,offsets[1],count*4);
    if (!rc) ++s->gates;
    return rc;
}

int apple_compute_attention(AppleCompute *s, int q8_group,const float *query,const uint8_t *keys,
                            const uint8_t *values,float *out,int start,int tokens,
                            int heads,int kv_heads,int width,int type,int row_bytes,
                            int window,float scale,AppleScanTrace *trace) {
    if (!s || s->q8_only || (q8_group && s->weights && !s->gpu_scan)) return 1;
    ++s->fallback;
    if (s->failed || !query || !keys || !values || !out || start<0 || tokens<=0 ||
        s->attention.threadExecutionWidth!=32 || heads<=0 || heads>INT32_MAX/32 || kv_heads<=0 || heads%kv_heads || width<=0 || width>512 ||
        type<KV_F16 || type>KV_Q4 || (type!=KV_F16 && width%64) ||
        row_bytes<=0 || row_bytes!=kv_row_bytes(type,width) || window<0 || !isfinite(scale)) return 1;
    // The earliest query determines the immutable KV suffix for this batch.
    if (window && start>=window) {
        int omit=start-window+1;
        if ((size_t)omit>SIZE_MAX/kv_heads/row_bytes) return 1;
        size_t skip=(size_t)omit*kv_heads*row_bytes;
        keys+=skip;
        values+=skip;
        start-=omit;
    }
    size_t cap=s->arena.length, n=(size_t)start+tokens, slots=(size_t)tokens*heads;
    if (slots>cap/4/width || n>cap/row_bytes/kv_heads || n>cap/4/slots) return 1;
    size_t qb=slots*width*4, kb=n*kv_heads*row_bytes, scratch=slots*n*4;
    size_t offsets[]={0,aligned(qb),aligned(qb)+aligned(kb),aligned(qb)+2*aligned(kb),
                      2*aligned(qb)+2*aligned(kb)};
    size_t ko=0,vo=0;
    id<MTLBuffer> keyBuffer=shared_view(s,keys,kb,ko), valueBuffer=shared_view(s,values,kb,vo);
    bool direct=keyBuffer && valueBuffer;
    if (direct) {
        offsets[1]=ko; offsets[2]=vo;
        offsets[3]=aligned(qb); offsets[4]=2*aligned(qb);
    }
    if (offsets[4]+scratch>cap) return 1;
    bool capture=trace && !window && type==KV_F16 && n<=256 && scratch<=(cap-offsets[4])/6;
    uint8_t *base=(uint8_t *)s->arena.contents;
    memcpy(base,query,qb);
    if (!direct) {
        memcpy(base+offsets[1],keys,kb);
        memcpy(base+offsets[2],values,kb);
        s->uploads+=2*kb;
    }
    s->uploads+=qb;
    struct Scan { uint32_t start,heads,kvHeads,width,type,rowBytes,window; float scale; uint32_t staged; };
    Scan p={(uint32_t)start,(uint32_t)heads,(uint32_t)kv_heads,(uint32_t)width,
            (uint32_t)type,(uint32_t)row_bytes,(uint32_t)window,scale,capture?2u:0u};
    int rc=submit(s,s->attention,heads*32,tokens,offsets,5,&p,sizeof p,nullptr,
                  direct?keyBuffer:nil,direct?valueBuffer:nil);
    rc=publish(s,rc,out,offsets[3],qb);
    if (!rc) {
        ++s->scans;
        if (direct) ++s->resident_scans;
        if (capture) *trace={(const float *)(base+offsets[4]),slots*n};
    }
    return rc;
}

// Callers validate the complete weight ranges and non-overlapping arena slices.
static bool encode_q8(AppleCompute *s,id<MTLComputeCommandEncoder> enc,const QMat &w,
                      size_t offset,size_t second,unsigned paired,size_t x,size_t d,size_t y,int tokens,
                      size_t floating=SIZE_MAX,bool compact=false,bool residual=false) {
    Q8Projection route=q8_projection_route(s->caps,tokens,w.rows,w.cols,paired);
    if (s->mma && q8_prompt_tile_supported(s->caps,tokens,w.rows,w.cols,paired)) {
        uint32_t shape[]={(uint32_t)w.cols,(uint32_t)w.row_bytes,(uint32_t)w.rows,
                          (uint32_t)(offset%256),(uint32_t)(second%256),paired|unsigned(floating!=SIZE_MAX)};
        bool wide=s->widePrompt && q8_double_panel(tokens,(int)s->widePrompt.maxTotalThreadsPerThreadgroup,s->caps.shared_bytes);
        // Prefer a full 32-token panel. A remainder of 1..16 alone
        // would waste half the tile on short prompts.
        bool padded=s->paddedPrompt && tokens>=17;
        // Use the existing second accumulator for adjacent output rows
        // when there is no gate/up pair. The activation tile is shared.
        bool twin=padded && !paired && s->twinRows && w.rows%32==0;
        if (twin) { shape[5]|=8u; ++s->twinJobs; }
        if (residual) { shape[5]|=4u; ++s->foldPromptJobs; }
        if (padded) ++s->paddedJobs;
        int panel=(wide || padded)?32:16;
        if (wide) ++s->wideJobs;
        [enc setComputePipelineState:(padded?s->paddedPrompt:wide?s->widePrompt:s->mma)];
        [enc setBuffer:s->weights offset:offset-offset%256 atIndex:0];
        [enc setBuffer:s->arena offset:(floating==SIZE_MAX?x:floating) atIndex:1];
        [enc setBuffer:s->arena offset:d atIndex:2];
        [enc setBuffer:s->arena offset:y atIndex:3];
        [enc setBytes:shape length:sizeof shape atIndex:4];
        [enc setBuffer:s->weights offset:second-second%256 atIndex:5];
        [enc setBytes:&tokens length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(twin?w.rows/32:(w.rows+15)/16,(tokens+panel-1)/panel,1) threadsPerThreadgroup:MTLSizeMake(panel*8,1,1)];
        ++s->promptTiles;
        return true;
    }
    if (route!=Q8_BASE) {
        bool matrix=route==Q8_MATRIX;
        bool fp=!matrix && s->floatInput && floating!=SIZE_MAX;
        uint32_t shape[]={(uint32_t)w.cols,(uint32_t)w.row_bytes,(uint32_t)w.rows,
                          (uint32_t)(offset%256),(uint32_t)(second%256),matrix?(uint32_t)tokens:(paired|unsigned(fp))};
        bool longShape=q8_long_contraction(w.rows,w.cols);
        bool contraction=fp && !paired && s->longRows && longShape;
        bool vectorRows=fp && !paired && !longShape && s->directRows &&
            q8_aligned_vector_tile(w.rows,w.cols,offset,w.row_bytes);
        if (compact) shape[5]|=8u;
        if (contraction || vectorRows) {
            bool stream=contraction && s->streamRows && !compact &&
                q8_paired_stripes(w.rows,w.cols,offset,w.row_bytes);
            if (stream) ++s->streamJobs;
            bool scales=vectorRows && s->scaleRows && !compact && q8_scale_panel(w.rows,w.cols,offset,w.row_bytes);
            if (scales) ++s->scaleJobs;
            [enc setComputePipelineState:(scales?s->scaleRows:stream?s->streamRows:contraction?s->longRows:s->directRows)];
            [enc setBuffer:s->weights offset:offset-offset%256 atIndex:0];
            [enc setBuffer:s->arena offset:floating atIndex:1];
            [enc setBuffer:s->arena offset:y atIndex:3];
            [enc setBytes:shape length:sizeof shape atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(w.rows/(stream?2:contraction?4:8),1,1)
                  threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            ++s->simdJobs; ++s->floatJobs;
            uint64_t bytes=(uint64_t)w.rows*w.row_bytes;
            if (contraction) { ++s->longJobs; s->longBytes+=bytes; }
            else { ++s->directJobs; s->vectorBytes+=bytes; }
            return false;
        }
        bool alignedStripe=s->layout8 && !((offset|second|w.row_bytes)&7);
        bool stripe=!matrix && s->stripe && !(w.cols%256) && (paired==2?s->mlp8:alignedStripe);
        if (stripe && alignedStripe) { shape[5]|=4u; ++s->stripes; }
        if (stripe && paired==2) ++s->mlpJobs;
        [enc setComputePipelineState:(matrix?s->matrixQ8:stripe?s->stripe:s->simdQ8)];
        [enc setBuffer:s->weights offset:offset-offset%256 atIndex:0];
        [enc setBuffer:s->arena offset:(fp?floating:x) atIndex:1];
        [enc setBuffer:s->arena offset:d atIndex:2];
        [enc setBuffer:s->arena offset:y atIndex:3];
        [enc setBytes:shape length:sizeof shape atIndex:4];
        if (matrix) {
            [enc dispatchThreadgroups:MTLSizeMake((w.rows+7)/8,(tokens+7)/8,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            ++s->matrixJobs;
        } else {
            [enc setBuffer:s->weights offset:second-second%256 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(w.rows/(stripe && paired==2?2:4),1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            ++s->simdJobs;
            if (fp) ++s->floatJobs;
        }
        return matrix;
    }
    // Large decode matrices have enough rows to pair their two halves
    // without starving the device. Each input block is fetched only once.
    uint32_t rows=(uint32_t)w.rows;
    bool wide=s->wide4 && !paired && s->four.threadExecutionWidth==32 && tokens==1 && rows>=4096 && rows%4==0;
    bool prompt=!paired && s->tile4 && s->four.threadExecutionWidth==32 && tokens%4==0;
    if (wide) { s->wide+=rows; rows/=4; paired=1; }
    if (!paired && tokens==1 && s->tile && rows>=8192 && !(rows%2)) {
        rows/=2;
        second=offset+(size_t)rows*w.row_bytes;
        paired=1;
        s->row_pairs+=rows;
    }
    bool tile=!paired && tokens%2==0 && s->tile && s->tile.threadExecutionWidth%4==0;
    id<MTLComputePipelineState> ps=(wide||prompt)?s->four:tile?s->tile:s->q8;
    if (prompt) ++s->prompt4;
    struct { uint32_t cols,rowBytes,rows,prefix,secondPrefix,paired; }
        p={(uint32_t)w.cols,(uint32_t)w.row_bytes,rows,
           (uint32_t)(offset%256),(uint32_t)(second%256),paired};
    [enc setComputePipelineState:ps];
    if (!tile && !wide && !prompt) [enc setBuffer:s->weights offset:second-second%256 atIndex:5];
    [enc setBuffer:s->weights offset:offset-offset%256 atIndex:0];
    [enc setBuffer:s->arena offset:x atIndex:1];
    [enc setBuffer:s->arena offset:d atIndex:2];
    [enc setBuffer:s->arena offset:y atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreads:MTLSizeMake(p.rows*4,prompt?tokens/4:tile?tokens/2:tokens,1)
          threadsPerThreadgroup:MTLSizeMake(ps.threadExecutionWidth,1,1)];
    return tile || prompt;
}

static unsigned mapped_batch(AppleCompute *s,const AppleQ8Job *jobs,int count,
                             const QMat *up,const float **borrow,bool silu=false,
                             AppleIndependentWork work=nullptr,void *context=nullptr) {
    if (!s || s->failed || !s->weights || !jobs || count<1 || count>APPLE_BATCH_MAX) return 0;
    @autoreleasepool {
        struct Slot { size_t x,d,y,bytes; bool direct; } slots[APPLE_BATCH_MAX]={};
        uint8_t *base=(uint8_t *)s->arena.contents;
        size_t used=0, cap=s->arena.length;
        unsigned mask=0;
        id<MTLCommandBuffer> cmd=nil;
        id<MTLComputeCommandEncoder> enc=nil;
        for (int i=0;i<count;i++) {
            const AppleQ8Job &j=jobs[i];
            const QMat *w=j.weight;
            if (!w || w->type!=(s->affine64?WT_Q8A64:WT_Q8) || !w->data || w->cols<=0 || w->cols%64 ||
                w->rows<=0 || w->rows>j.stride || w->rows>UINT32_MAX/4 ||
                (!j.dst && !borrow) || j.tokens<=0 ||
                w->row_bytes!=weight_row_bytes(WT_Q8,w->cols)) continue;
            uintptr_t offset=uintptr_t(w->data)-s->base;
            if (offset>=s->length || offset%4 || (uint64_t)w->rows>(s->length-offset)/w->row_bytes ||
                (uint64_t)w->rows>(UINT32_MAX-255)/w->row_bytes) continue;
            size_t xb=(size_t)j.tokens*w->cols, db=(size_t)j.tokens*XD_ROW(w->cols/32)*4;
            size_t yb=(size_t)j.tokens*w->rows*4;
            if (xb>cap || db>cap || yb>cap) continue;
            uintptr_t second=offset;
            if (up) {
                if (!up->data || up->type!=w->type || up->cols!=w->cols ||
                    up->rows!=w->rows || up->row_bytes!=w->row_bytes ||
                    (!silu && yb>cap/2)) return 0;
                second=uintptr_t(up->data)-s->base;
                if (second>=s->length || second%4 ||
                    (uint64_t)up->rows>(s->length-second)/up->row_bytes) return 0;
                if (!silu) yb*=2;
            }
            unsigned pairing=silu?2u:up?1u:0u;
            bool direct=s->extendFloat && !(s->packedPrompt && j.tokens>1) && j.features && j.feature_stride==w->cols &&
                ((s->mma && q8_prompt_tile_supported(s->caps,j.tokens,w->rows,w->cols,pairing)) ||
                 q8_projection_route(s->caps,j.tokens,w->rows,w->cols,pairing)==Q8_COOPERATIVE);
            if (direct && (xb>cap/4 || used+aligned(4*xb)+aligned(yb)>cap)) direct=false;
            // A direct-only request has no packed fallback in this batch.
            // Decide only after checking feature layout AND available arena.
            if ((!j.input || !j.scales) && (!direct || j.input || j.scales || !s->lazyPrompt || j.tokens<2)) continue;
            if (direct) { xb*=4; db=0; }
            int same=-1;
            for (int k=0;k<i;k++) if ((mask&(1u<<k)) && slots[k].direct==direct && (!direct || jobs[k].features==j.features) && jobs[k].input==j.input &&
                jobs[k].scales==j.scales && jobs[k].tokens==j.tokens && jobs[k].weight->cols==w->cols) {
                same=k;
                break;
            }
            Slot &v=slots[i];
            v.direct=direct;
            v.x=same<0 ? used : slots[same].x;
            v.d=same<0 ? used+aligned(xb) : slots[same].d;
            v.y=same<0 ? v.d+aligned(db) : used;
            v.bytes=yb;
            if (v.y+aligned(yb)>cap) continue;
            if (!enc) {
                cmd=[s->queue commandBuffer];
                enc=[cmd computeCommandEncoder];
                if (!enc) { s->failed=true; return 0; }
                [enc setComputePipelineState:s->q8];
            }
            if (same<0) {
                if (direct) memcpy(base+v.x,j.features,xb);
                else {
                    memcpy(base+v.x,j.input,xb);
                    memcpy(base+v.d,j.scales,db);
                }
                s->uploads+=xb+db;
            }
            used=v.y+aligned(yb);
            if (direct) ++s->directFeatures;
            if (encode_q8(s,enc,*w,offset,second,pairing,v.x,direct?v.x:v.d,v.y,j.tokens,direct?v.x:SIZE_MAX))
                ++s->tiled;
            mask|=1u<<i;
        }
        if (!mask) return 0;
        [enc endEncoding];
        ++s->submissions;
        [cmd commit];
        if (work && mask==((1u<<count)-1)) {
            uint64_t begin=clock_gettime_nsec_np(CLOCK_MONOTONIC);
            work(context);
            s->overlapMs+=(clock_gettime_nsec_np(CLOCK_MONOTONIC)-begin)*1e-6;
            ++s->overlapJobs;
        }
        finish(s,cmd,jobs[0].tokens>1?3:0);
        if (cmd.status!=MTLCommandBufferStatusCompleted) {
            fprintf(stderr,"Metal Q8 batch failed: %s. Recomputing on CPU.\n",
                    cmd.error ? cmd.error.localizedDescription.UTF8String : "no completion");
            s->failed=true;
            return 0;
        }
        // Validate every result before publishing even the first sibling.
        for (int i=0;i<count;i++) if (mask&(1u<<i)) {
            const float *y=(const float *)(base+slots[i].y);
            for (size_t k=0;k<slots[i].bytes/4;k++) if (!isfinite(y[k])) {
                fputs("Metal Q8 nonfinite result. Recomputing on CPU.\n",stderr);
                s->failed=true;
                return 0;
            }
        }
        for (int i=0;i<count;i++) if (mask&(1u<<i)) {
            const AppleQ8Job &j=jobs[i];
            const float *y=(const float *)(base+slots[i].y);
            if (borrow) {
                *borrow=y;
                s->borrowed+=slots[i].bytes;
                ++s->pairs;
                if (silu) { ++s->gates; ++s->fused_silu; }
                s->completed+=2;
                s->q8_jobs+=2;
                continue;
            }
            if (!j.input) ++s->directOnlyJobs;
            size_t rows=j.weight->rows;
            if ((size_t)j.stride==rows) memcpy(j.dst,y,slots[i].bytes);
            else for (int t=0;t<j.tokens;t++)
                memcpy(j.dst+(size_t)t*j.stride,y+t*rows,rows*4);
            s->downloads+=slots[i].bytes;
            ++s->completed;
            ++s->q8_jobs;
        }
        ++s->q8_batches;
        return mask;
    }
}

int apple_compute_overlap(AppleCompute *s,const AppleQ8Job *jobs,int count,AppleIndependentWork work,void *context) {
    if (!s || !s->overlapPrompt || !jobs || !work || count<1 || count>APPLE_BATCH_MAX ||
        jobs[0].tokens<2 || !apple_compute_cpu_decode(s)) return 0;
    return mapped_batch(s,jobs,count,nullptr,nullptr,false,work,context)==((1u<<count)-1);
}

int apple_compute_defer_pack(const AppleCompute *s) {
    return s && s->lazyPrompt && !s->failed && s->extendFloat && !s->packedPrompt;
}

unsigned apple_compute_q8(AppleCompute *s,const AppleQ8Job *jobs,int count) {
    return mapped_batch(s,jobs,count,nullptr,nullptr);
}

int apple_compute_cpu_decode(const AppleCompute *s) {
    return s && s->weights && !s->q8_only && !s->legacy;
}

const float *apple_compute_pair(AppleCompute *s,const QMat *gate,const QMat *up,
                                const int8_t *input,const float *scales,const float *features,int tokens,int cols,int width,int *silu) {
    if (!apple_compute_cpu_decode(s) || !gate || !up || !silu ||
        gate->cols!=cols || gate->rows!=width) return nullptr;
    AppleQ8Job job={gate,input,scales,nullptr,tokens,width,features,cols};
    const float *result=nullptr;
    bool fuse=*silu && s->gpu_gate;
    mapped_batch(s,&job,1,up,&result,fuse);
    *silu=result && fuse;
    return result;
}

// Decode scratch is private until every layer in the run has succeeded.
// The only retained pointers are the session registrations made at load time.
struct DeltaShape {
    uint32_t d,nk,nv,conv,norm,a,b,logA,bias,valid,sigmoidGate;
    float eps;
    uint32_t past[3];
};
static_assert(sizeof(DeltaShape)==60,"DeltaShape MSL layout");
struct DeltaPlan {
    DeltaShape shape;
    SharedRegion *state;
    id<MTLBuffer> ring;
    uint32_t before,after;
    size_t history,raw,ringOffset;
    bool inRing,ratesJoined;
    int inter;
    id<MTLBuffer> keys,values;
    size_t ko,vo,tail,rotary;
    struct { uint32_t heads,kv,width,rot,qnorm,knorm; float eps; } head;
};

static bool file_slice(const AppleCompute *s,const void *p,size_t bytes,uint32_t &index) {
    size_t off=uintptr_t(p)-s->base;
    if (!p || off%4 || off>=s->length || bytes>s->length-off ||
        off/4>UINT32_MAX || bytes/4>UINT32_MAX-off/4) return false;
    index=(uint32_t)(off/4);
    return true;
}

static bool delta_matrix(const AppleCompute *s,const QMat &w,int rows,int cols,int type) {
    uint32_t unused;
    if (type==WT_Q8 && s->affine64) type=WT_Q8A64;
    return w.type==type && w.rows==rows && w.cols==cols &&
        w.row_bytes==weight_row_bytes(type,cols) && w.row_bytes<=(UINT32_MAX-255u)/(unsigned)rows &&
        file_slice(s,w.data,w.row_bytes*rows,unused);
}

int apple_compute_prompt_mlp(AppleCompute *s,const QMat *gate,const QMat *up,const QMat *down,
                             const float *input,float *output,int tokens,int d,int width,const ApplePromptTail *tail) {
    if (!s || !s->promptPack || !s->mma || !s->gpu_gate || !s->extendFloat || s->failed ||
        !s->weights || !input || !output || !gate || !up || !down ||
        tokens<8 || tokens>65536 || d<=0 || d>131072 || width<=0 || width>131072 ||
        !q8_prompt_tile_supported(s->caps,tokens,width,d,2) ||
        !q8_prompt_tile_supported(s->caps,tokens,d,width,0) ||
        !delta_matrix(s,*gate,width,d,WT_Q8) || !delta_matrix(s,*up,width,d,WT_Q8) ||
        !delta_matrix(s,*down,d,width,WT_Q8)) return 0;
    size_t n=(size_t)tokens*width, bytes=(size_t)tokens*d*sizeof(float);
    size_t mid=aligned(bytes),packed=mid+aligned(n*4),scale=packed+aligned(n);
    size_t bad=scale+aligned(n/4);
    uint32_t norm=0;
    size_t hidden=bad+aligned(4),proj=hidden+aligned(bytes),source=proj+aligned(bytes);
    if (bad+4>s->arena.length || bad>UINT32_MAX) return 0;
    if (tail && (!s->promptTail || !s->stack || !tail->projection || tail->cols<=0 || tail->cols>131072 ||
        !isfinite(tail->epsilon) || tail->epsilon<=0 ||
        !q8_prompt_tile_supported(s->caps,tokens,d,tail->cols,0) ||
        !delta_matrix(s,*tail->projection,d,tail->cols,WT_Q8) ||
        !file_slice(s,tail->gamma,d*4,norm) ||
        source+(size_t)tokens*tail->cols*4>s->arena.length ||
        source+(size_t)tokens*tail->cols*4>UINT32_MAX)) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd=[s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!enc) return 0;
        uint8_t *base=(uint8_t *)s->arena.contents;
        memset(base+bad,0,4);
        if (tail) {
            size_t inBytes=(size_t)tokens*tail->cols*4;
            memcpy(base+source,input,inBytes);
            memcpy(base+hidden,output,bytes);
            s->uploads+=inBytes;
            size_t off=uintptr_t(tail->projection->data)-s->base;
            encode_q8(s,enc,*tail->projection,off,off,0,source,source,proj,tokens,source);
            uint32_t params[]={(uint32_t)d,norm,1u,2u|unsigned(!!tail->offset_gamma)};
            if (s->promptNorm) ++s->normJobs;
            [enc setComputePipelineState:(s->promptNorm?s->promptNorm:s->normPack)];
            [enc setBuffer:s->arena offset:hidden atIndex:0];
            [enc setBuffer:s->arena offset:proj atIndex:1];
            [enc setBuffer:s->weights offset:0 atIndex:2];
            [enc setBuffer:s->arena offset:0 atIndex:3];
            [enc setBuffer:s->arena offset:packed atIndex:4];
            [enc setBuffer:s->arena offset:scale atIndex:5];
            [enc setBuffer:s->arena offset:bad atIndex:6];
            [enc setBytes:params length:sizeof params atIndex:7];
            [enc setBytes:&tail->epsilon length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1,tokens,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else memcpy(base,input,bytes);
        s->uploads+=bytes;
        size_t go=uintptr_t(gate->data)-s->base,uo=uintptr_t(up->data)-s->base;
        size_t wo=uintptr_t(down->data)-s->base;
        encode_q8(s,enc,*gate,go,uo,2,0,0,mid,tokens,0);
        [enc setComputePipelineState:s->promptPack];
        [enc setBuffer:s->arena offset:mid atIndex:0];
        [enc setBuffer:s->arena offset:packed atIndex:1];
        [enc setBuffer:s->arena offset:scale atIndex:2];
        [enc setBuffer:s->arena offset:bad atIndex:3];
        [enc setBytes:&width length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(width,tokens,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        // The normalized input is dead. Reuse its storage for the result.
        // Each MMA output owns one destination. The publication scan
        // below still rejects every nonfinite final value before copying.
        bool fold=tail && s->foldPrompt;
        encode_q8(s,enc,*down,wo,wo,0,packed,scale,fold?hidden:0,tokens,SIZE_MAX,false,fold);
        if (tail && !fold) {
            [enc setComputePipelineState:s->residual];
            [enc setBuffer:s->arena offset:hidden atIndex:0];
            [enc setBuffer:s->arena offset:0 atIndex:1];
            [enc setBuffer:s->arena offset:bad atIndex:2];
            [enc dispatchThreads:MTLSizeMake(bytes/4,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc endEncoding];
        ++s->submissions;
        [cmd commit];
        finish(s,cmd,3);
        uint32_t invalid=0;
        memcpy(&invalid,base+bad,4);
        if (cmd.status!=MTLCommandBufferStatusCompleted || invalid) {
            ++s->fallback; s->failed=true;
            fputs("Metal prompt chain discarded before publication.\n",stderr);
            return 0;
        }
        const float *result=(const float *)(base+(tail?hidden:0));
        for (size_t i=0;i<bytes/4;i++) if (!isfinite(result[i])) {
            ++s->fallback; s->failed=true;
            return 0;
        }
        if (tail) {
            if (tail->projection_trace) {
                memcpy(tail->projection_trace,base+proj,bytes);
                s->downloads+=bytes;
            }
            ++s->tailJobs; ++s->directFeatures; ++s->completed; ++s->q8_jobs; ++s->tiled;
        }
        memcpy(output,result,bytes);
        s->downloads+=bytes;
        ++s->mlpChains; ++s->directFeatures; ++s->pairs; ++s->gates; ++s->fused_silu;
        s->completed+=3; s->q8_jobs+=3; ++s->q8_batches; s->tiled+=2;
        return 1;
    }
}

static bool plan_delta(AppleCompute *s,const DeltaDecodeRun &r,Layer &l,DeltaPlan &p) {
    int d=r.hidden_size, v=r.value_heads*128, c=2*r.key_heads*128+v;
    int i=l.inter?l.inter:r.intermediate;
    if (!delta_dense_block(&l) || i<64 || i>131072 || i%64 ||
        !delta_matrix(s,l.qkv,c,d,WT_Q8) || !delta_matrix(s,l.z,v,d,WT_Q8) ||
        !delta_matrix(s,l.a,r.value_heads,d,WT_F32) || !delta_matrix(s,l.b,r.value_heads,d,WT_F32) ||
        !delta_matrix(s,l.out,d,v,WT_Q8) || !delta_matrix(s,l.mlp_gate,i,d,WT_Q8) ||
        !delta_matrix(s,l.mlp_up,i,d,WT_Q8) || !delta_matrix(s,l.mlp_down,d,i,WT_Q8)) return false;
    p.inter=i;
    DeltaShape &a=p.shape;
    a.d=d; a.nk=r.key_heads; a.nv=r.value_heads; a.valid=r.position<3?r.position:3;
    a.sigmoidGate=!!r.sigmoid_output; a.eps=r.epsilon;
    if (!file_slice(s,l.in_norm,d*4,p.before) || !file_slice(s,l.post_norm,d*4,p.after) ||
        !file_slice(s,l.conv_w,c*4*4,a.conv) || !file_slice(s,l.gnorm,128*4,a.norm) ||
        !file_slice(s,l.A_log,a.nv*4,a.logA) || !file_slice(s,l.dt_bias,a.nv*4,a.bias) ||
        !file_slice(s,l.a.data,a.nv*d*4,a.a) || !file_slice(s,l.b.data,a.nv*d*4,a.b)) return false;
    for (unsigned n=0;n<s->region_count;n++) {
        SharedRegion &b=s->regions[n];
        if (b.slot==&l.S && b.primary.length==(size_t)v*128*4 &&
            (l.S==b.base || l.S==b.alternate.contents)) {
            p.state=&b;
            return true;
        }
    }
    return false;
}

int apple_compute_chain_enabled(const AppleCompute *s) {
    return apple_compute_stack_enabled(s) && s->chain && s->attention.threadExecutionWidth==32;
}

static bool plan_attention(AppleCompute *s,const DeltaDecodeRun &r,Layer &l,DeltaPlan &p) {
    int d=r.hidden_size,i=l.inter?l.inter:r.intermediate,h=l.hd;
    if (!apple_compute_chain_enabled(s) || !gated_attention_block(&l) ||
        r.heads<1 || r.heads>256 || l.nkv<1 || r.heads%l.nkv ||
        h<64 || h>512 || h%64 || h>(int)s->prepare.maxTotalThreadsPerThreadgroup ||
        l.kv_row!=2*h || l.rot<2 || l.rot>h || l.rot%2 || (!l.inv && !r.frequencies) ||
        i<64 || i>131072 || i%64) return false;
    int a=r.heads*h,k=l.nkv*h;
    size_t bytes=((size_t)r.position+1)*k*2;
    if (bytes>UINT32_MAX || !delta_matrix(s,l.q,2*a,d,WT_Q8) ||
        !delta_matrix(s,l.k,k,d,WT_Q8) || !delta_matrix(s,l.v,k,d,WT_Q8) ||
        !delta_matrix(s,l.o,d,a,WT_Q8) || !delta_matrix(s,l.mlp_gate,i,d,WT_Q8) ||
        !delta_matrix(s,l.mlp_up,i,d,WT_Q8) || !delta_matrix(s,l.mlp_down,d,i,WT_Q8)) return false;
    p.keys=shared_view(s,l.kc,bytes,p.ko);
    p.values=shared_view(s,l.vc,bytes,p.vo);
    p.inter=i;
    p.head={(uint32_t)r.heads,(uint32_t)l.nkv,(uint32_t)h,(uint32_t)l.rot,0,0,r.epsilon};
    const int *pos=l.rp+3*(size_t)r.position;
    return p.keys && p.values && pos[0]==pos[1] && pos[0]==pos[2] &&
        file_slice(s,l.in_norm,d*4,p.before) && file_slice(s,l.post_norm,d*4,p.after) &&
        file_slice(s,l.q_norm,h*4,p.head.qnorm) && file_slice(s,l.k_norm,h*4,p.head.knorm);
}

// Optional hot weight copy. A failed or over-budget split keeps the mmap.
void apple_compute_split_head(AppleCompute *s,const QMat *w) {
    if (!s || !s->splitRequested || !s->vocabTop || !s->stack || !w || s->splitValues ||
        w->rows<8 || w->cols<256 || w->rows%8 || w->cols%256 ||
        !delta_matrix(s,*w,w->rows,w->cols,WT_Q8)) return;
    size_t values=(size_t)w->rows*w->cols,scales=values/16;
    if (values+scales>s->room/2 || values+scales>(512ull<<20) || values>s->queue.device.maxBufferLength) return;
    @autoreleasepool {
        uint64_t start=clock_gettime_nsec_np(CLOCK_MONOTONIC);
        id<MTLBuffer> v=[s->queue.device newBufferWithLength:values options:MTLResourceStorageModeShared];
        id<MTLBuffer> d=[s->queue.device newBufferWithLength:scales options:MTLResourceStorageModeShared];
        if (!v || !d) return;
        size_t stride=w->cols/16;
        uint8_t *vp=(uint8_t *)v.contents,*dp=(uint8_t *)d.contents;
        for (int i=0;i<w->rows;i++) {
            const uint8_t *row=(const uint8_t *)w->data+(size_t)i*w->row_bytes;
            memcpy(dp+(size_t)i*stride,row,stride);
            memcpy(vp+(size_t)i*w->cols,row+stride,w->cols);
        }
        s->splitValues=v; s->splitScales=d; s->splitSource=w->data;
        s->splitRows=w->rows; s->splitCols=w->cols;
        s->room-=values+scales;
        s->splitMs=(clock_gettime_nsec_np(CLOCK_MONOTONIC)-start)*1e-6;
    }
}

static void encode_best(AppleCompute *s,id<MTLComputeCommandEncoder> enc,uint32_t rows,
                        float penalty,size_t y,size_t partial,size_t winner,bool candidates=false,bool reference=false) {
    uint32_t groups=(rows+255)/256;
    [enc setComputePipelineState:s->best];
    [enc setBuffer:s->seen offset:0 atIndex:1];
    [enc setBytes:&penalty length:4 atIndex:4];
    for (uint32_t pass=0;pass<2;pass++) {
        // Every one of the eight SIMD groups needs at least one candidate.
        // The last starts at lane 224. Inactive lanes contribute -infinity.
        bool parallel=pass && !reference && s->finishBest &&
            (groups>=256 || (candidates && groups>224));
        if (parallel) { [enc setComputePipelineState:s->finishBest]; ++s->finalGroups; }
        uint32_t params[]={pass?groups:rows,pass?1u:candidates?2u:0u};
        [enc setBuffer:s->arena offset:(pass?partial:y) atIndex:0];
        [enc setBuffer:s->arena offset:(pass?winner:partial) atIndex:2];
        [enc setBytes:params length:sizeof params atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(pass?1:groups,1,1) threadsPerThreadgroup:MTLSizeMake(parallel?256:32,1,1)];
    }
}

// Diagnostic only. Separate sampled compute passes on one ordered command
// buffer. No CPU fence between stages. Use relative GPU ticks, not CPU ns.
enum { METAL_DECODE_LAYERS_MAX = 128 };
struct DecodeTimeline {
    enum { Input, Attention, Recurrent, Gate, Down, Head, Kinds, Capacity=4*METAL_DECODE_LAYERS_MAX+1 };
    id<MTLCounterSampleBuffer> buffer;
    unsigned count,kind[Capacity];

    void prepare(id<MTLDevice> device) {
        if (@available(macOS 11.0,*)) {
            if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                for (id<MTLCounterSet> set in device.counterSets) {
                    if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
                    MTLCounterSampleBufferDescriptor *d=[MTLCounterSampleBufferDescriptor new];
                    d.counterSet=set;
                    d.sampleCount=2*Capacity;
                    d.storageMode=MTLStorageModeShared;
                    buffer=[device newCounterSampleBufferWithDescriptor:d error:nullptr];
                    break;
                }
            }
        }
        if (!buffer) fputs("METAL_TIMELINE status=unavailable\n",stderr);
    }
    id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> cmd,unsigned k) {
        if (@available(macOS 11.0,*)) {
            if (buffer && count<Capacity) {
                MTLComputePassDescriptor *pass=[MTLComputePassDescriptor computePassDescriptor];
                MTLComputePassSampleBufferAttachmentDescriptor *a=pass.sampleBufferAttachments[0];
                a.sampleBuffer=buffer;
                a.startOfEncoderSampleIndex=2*count;
                a.endOfEncoderSampleIndex=2*count+1;
                kind[count++]=k;
                return [cmd computeCommandEncoderWithDescriptor:pass];
            }
        }
        return [cmd computeCommandEncoder];
    }
    void report(int pos) {
        if (!buffer || !count) return;
        NSData *data=[buffer resolveCounterRange:NSMakeRange(0,2*count)];
        const MTLCounterResultTimestamp *t=(const MTLCounterResultTimestamp *)data.bytes;
        if (data.length!=2*count*sizeof(*t)) {
            fputs("METAL_TIMELINE status=unresolved\n",stderr);
            return;
        }
        uint64_t ticks[Kinds]={},sum=0;
        for (unsigned i=0;i<count;i++) {
            uint64_t a=t[2*i].timestamp,b=t[2*i+1].timestamp;
            if (a==MTLCounterErrorValue || b==MTLCounterErrorValue || b<a) {
                fputs("METAL_TIMELINE status=invalid\n",stderr);
                return;
            }
            ticks[kind[i]]+=b-a;
            sum+=b-a;
        }
        if (!sum) { fputs("METAL_TIMELINE status=empty\n",stderr); return; }
        fprintf(stderr,"METAL_TIMELINE status=ok pos=%d passes=%u ticks=%llu input_pct=%.2f attention_pct=%.2f recurrent_pct=%.2f gate_pct=%.2f down_pct=%.2f head_pct=%.2f\n",
            pos,count,sum,100.*ticks[Input]/sum,100.*ticks[Attention]/sum,100.*ticks[Recurrent]/sum,
            100.*ticks[Gate]/sum,100.*ticks[Down]/sum,100.*ticks[Head]/sum);
    }
};

int apple_compute_delta(AppleCompute *s,const DeltaDecodeRun *run,AppleFinalPick *last) {
    if (!apple_compute_stack_enabled(s) || !run || !run->layers || !run->hidden ||
        run->count<1 || run->count>METAL_DECODE_LAYERS_MAX || run->position<0 || run->hidden_size<64 || run->hidden_size>32768 ||
        run->hidden_size%64 || !(run->epsilon>0) || !isfinite(run->epsilon)) return 0;
    const DeltaDecodeRun &r=*run;
    DeltaPlan plans[METAL_DECODE_LAYERS_MAX]={};
    bool recurrent=r.ring_slots>=3 && r.ring_slots<=65535 && r.taps==4 &&
        r.key_width==128 && r.value_width==128 && r.key_heads>0 && r.value_heads>0 &&
        r.value_heads<=256 && !(r.value_heads%r.key_heads);
    int count=0,d=r.hidden_size,v=recurrent?r.value_heads*128:0,c=recurrent?2*r.key_heads*128+v:0;
    if ((uint64_t)c*r.ring_slots>UINT32_MAX) recurrent=false;
    int maxWidth=d>v?d:v;
    int attWidth=0,full=0;
    size_t used=0;
    auto reserve=[&](size_t bytes) { size_t off=used; used+=aligned(bytes); return off; };
    size_t bad=0, hidden=0, y=0, x=0, q=0, scales=0, z=0, ba=0, mid=0;
    size_t qp=0, kp=0, vp=0, qh=0, ao=0;
    bool cacheHit=s->replayPlans && s->replayLayers==r.layers && s->replayCount==r.count &&
        s->replayD==d && s->replayRingSlots==r.ring_slots && s->replayHeads==r.heads;
    if (cacheHit) {
        const DeltaPlan *cached=(const DeltaPlan *)s->replayPlans;
        count=s->replayCount;
        maxWidth=s->replayMaxWidth; attWidth=s->replayAttWidth; full=s->replayFull;
        for (int l=0;l<count;l++) {
            plans[l]=cached[l];
            if (r.layers[l].full) {
                const int *pos=r.layers[l].rp+3*(size_t)r.position;
                size_t bytes=((size_t)r.position+1)*(size_t)r.layers[l].nkv*(size_t)r.layers[l].hd*2u;
                if (pos[0]!=pos[1] || pos[0]!=pos[2] || bytes>UINT32_MAX ||
                    !plans[l].keys || !plans[l].values ||
                    plans[l].ko+bytes>plans[l].keys.length || plans[l].vo+bytes>plans[l].values.length) {
                    cacheHit=false; break;
                }
            } else {
                plans[l].shape.valid=r.position<3?r.position:3;
                plans[l].inRing=false;
                plans[l].ratesJoined=false;
            }
        }
    }
    if (cacheHit) {
        bad=s->replayOffBad; hidden=s->replayOffHidden; y=s->replayOffY; x=s->replayOffX;
        q=s->replayOffQ; scales=s->replayOffScales; z=s->replayOffZ; ba=s->replayOffBa; mid=s->replayOffMid;
        qp=s->replayOffQp; kp=s->replayOffKp; vp=s->replayOffVp; qh=s->replayOffQh; ao=s->replayOffAo;
        used=s->replayOffScores;
        ++s->replayHits;
    } else {
        count=0; maxWidth=d>v?d:v; attWidth=0; full=0;
        for (;count<r.count;count++) {
            if (r.layers[count].full) {
                if (!plan_attention(s,r,r.layers[count],plans[count])) break;
                ++full;
                int width=r.heads*r.layers[count].hd;
                if (width>attWidth) attWidth=width;
                if (width>maxWidth) maxWidth=width;
            } else if (!recurrent || !plan_delta(s,r,r.layers[count],plans[count])) break;
            if (plans[count].inter>maxWidth) maxWidth=plans[count].inter;
        }
        if (!count) { ++s->rejects; return 0; }
        bad=reserve(4); hidden=reserve(d*4); y=reserve(d*4); x=reserve(d*4);
        q=reserve(maxWidth*(s->floatInput?4:1)); scales=reserve(maxWidth/32*4); z=reserve(v*4);
        ba=reserve(recurrent?r.value_heads*8:0); mid=reserve(maxWidth*4);
        for (int l=0;l<count;l++) {
            if (r.layers[l].full) {
                plans[l].tail=reserve(4*r.layers[l].nkv*r.layers[l].hd);
                plans[l].rotary=reserve(4*r.layers[l].rot);
                continue;
            }
            plans[l].ring=shared_view(s,r.layers[l].conv_ring,(size_t)r.ring_slots*c*4,plans[l].history);
            if (!plans[l].ring) plans[l].history=reserve(3*c*4);
            plans[l].raw=reserve(c*4);
        }
        qp=reserve(8*attWidth); kp=reserve(4*attWidth); vp=reserve(4*attWidth);
        qh=reserve(4*attWidth); ao=reserve(4*attWidth);
        if (count==r.count) {
            if (!s->replayPlans) s->replayPlans=malloc(sizeof(DeltaPlan)*METAL_DECODE_LAYERS_MAX);
            if (s->replayPlans) {
                memcpy(s->replayPlans,plans,sizeof(DeltaPlan)*(size_t)count);
                s->replayLayers=r.layers; s->replayCount=count; s->replayD=d;
                s->replayRingSlots=r.ring_slots; s->replayHeads=r.heads;
                s->replayMaxWidth=maxWidth; s->replayAttWidth=attWidth; s->replayFull=full;
                s->replayOffBad=bad; s->replayOffHidden=hidden; s->replayOffY=y; s->replayOffX=x;
                s->replayOffQ=q; s->replayOffScales=scales; s->replayOffZ=z; s->replayOffBa=ba; s->replayOffMid=mid;
                s->replayOffQp=qp; s->replayOffKp=kp; s->replayOffVp=vp; s->replayOffQh=qh; s->replayOffAo=ao;
                s->replayOffScores=used;
            }
        }
    }
    size_t scores=reserve(full?4ull*r.heads*((size_t)r.position+1):0);
    uint32_t gamma=0;
    size_t logits=0,partial=0,winner=0,referenceWinner=0;
    bool terminal=s->fuseHead && last && count==r.count && last->weight && last->normalized &&
        last->token && last->score && isfinite(last->penalty) && file_slice(s,last->gamma,d*4,gamma) &&
        apple_compute_pick_ready(s,last->weight,d,last->weight->rows);
    if (terminal) {
        size_t before=used,rows=last->weight->rows;
        logits=reserve(rows*4);
        partial=reserve(((rows+255)/256)*8);
        winner=reserve(8);
        if (s->auditHead && s->finishBest && rows>255*256) referenceWinner=reserve(8);
        if (used>s->arena.length) { terminal=false; used=before; }
    }
    if (used>s->arena.length) { ++s->rejects; return 0; }
    @autoreleasepool {
        uint8_t *base=(uint8_t *)s->arena.contents;
        memset(base+bad,0,4);
        memcpy(base+hidden,r.hidden,d*4);
        s->uploads+=d*4;
        id<MTLCommandBuffer> cmd=[s->queue commandBuffer];
        DecodeTimeline timeline{};
        if (s->stageTiming && terminal && s->runs%16==4) timeline.prepare(s->queue.device);
        id<MTLComputeCommandEncoder> enc=timeline.begin(cmd,DecodeTimeline::Input);
        auto marker=[&](unsigned kind) {
            if (!timeline.buffer) return true;
            [enc endEncoding];
            enc=timeline.begin(cmd,kind);
            return enc!=nil;
        };
        if (!enc) { ++s->rejects; return 0; }
        auto arena=[&](int index,size_t offset) { [enc setBuffer:s->arena offset:offset atIndex:index]; };
        auto weights=[&](int index) { [enc setBuffer:s->weights offset:0 atIndex:index]; };
        auto launch=[&](int threads,int width) {
            [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        };
        auto direct=[&](const QMat &w,int paired=0) {
            return s->floatInput && q8_projection_route(s->caps,1,w.rows,w.cols,paired)==Q8_COOPERATIVE;
        };
        auto normalize=[&](uint32_t gamma,uint32_t add,bool skipPacking,bool narrow=false) {
            uint32_t params[]={(uint32_t)d,gamma,add,(uint32_t)!!r.offset_gamma | (skipPacking?2u:0u) | (narrow?4u:0u)};
            [enc setComputePipelineState:s->normPack];
            arena(0,hidden); arena(1,y); weights(2); arena(3,x); arena(4,q); arena(5,scales); arena(6,bad);
            [enc setBytes:params length:sizeof params atIndex:7];
            [enc setBytes:&r.epsilon length:sizeof(float) atIndex:8];
            launch(128,128);
        };
        uint64_t encodeStart=clock_gettime_nsec_np(CLOCK_MONOTONIC);
        int saved=0;
        // A batch has a common FP32 activation and disjoint reserved outputs.
        // Only profile-batch combines projections during isolated measurements.
        auto batch=[&](const QMat &a,size_t da,const QMat *b,size_t db,const QMat *c,size_t dc,DeltaPlan *plan=nullptr) {
            if (!s->batchPipeline || (b && !s->batchRows)) return false;
            const QMat *ws[]={&a,b,c};
            size_t dst[]={da,db,dc},off[3]={};
            uint32_t params[8]={(uint32_t)a.cols,(uint32_t)a.row_bytes};
            int count=c?3:b?2:1,small=0;
            bool panel=s->panelInputs && (c || (plan && s->rateBatch)) &&
                q8_scale_panel(a.rows,a.cols,uintptr_t(a.data)-s->base,a.row_bytes);
            // Reuse four rows without scale shuffles or changing the
            // per-lane stripe sequence. One-row fallback batches are unchanged.
            bool reuse=s->reuseInputs && b && a.cols<=2048;
            bool triple=!reuse && !panel && c && s->triple && a.cols<=2048;
            uint64_t groups=0;
            for (int i=0;i<count;i++) {
                const QMat &w=*ws[i];
                off[i]=uintptr_t(w.data)-s->base;
                if (!direct(w) || !q8_batch_member(w.rows,w.cols,off[i],w.row_bytes,a.cols,a.row_bytes) ||
                    q8_long_contraction(w.rows,w.cols)) return false;
                bool narrow=!reuse && !panel && (triple || (s->narrowRows && w.rows<=2048 && w.cols<=2048));
                if (!b && !narrow) return false;
                groups+=w.rows/(narrow?2:4);
                if (groups>INT32_MAX/32) return false;
                if (i<2) params[2+i]=(uint32_t)groups;
                params[4+i]=(uint32_t)(off[i]%256);
                if (narrow) { params[7]|=1u<<i; ++small; }
            }
            if (!b) params[3]=params[2];
            bool rates=plan && s->rateBatch && groups+plan->shape.nv+1<=INT32_MAX/32;
            if (rates) {
                plan->ratesJoined=true;
                groups+=(plan->shape.nv+1u)&~1u;
                ++s->rateJobs;
                ++saved;
            }
            if (s->fastInput && !panel && !triple && !params[7]) ++s->fastInputJobs;
            if (reuse && (c || rates)) ++s->reuseJobs;
            if (reuse && s->shareScales && !s->affine64 && a.cols%1024==0) {
                params[7]|=8u;
                ++s->sharedScaleJobs;
            }
            if (triple) ++s->tripleJobs;
            if (plan && plan->ring && s->directRing && delta_inactive_slot(&r)) {
                plan->ringOffset=plan->history+(size_t)(r.position%r.ring_slots)*a.rows*4;
                plan->inRing=true;
            }
            if (panel) { params[7]=rates; ++s->panelJobs; }
            [enc setComputePipelineState:(panel?s->panelInputs:rates?s->rateBatch:triple?s->triple:s->batchPipeline)];
            if (rates || panel) {
                DeltaShape unused={};
                [enc setBytes:(rates?&plan->shape:&unused) length:sizeof unused atIndex:8];
                weights(9); arena(10,ba);
            }
            for (int i=0;i<3;i++) {
                int k=i<count?i:0;
                [enc setBuffer:s->weights offset:off[k]-off[k]%256 atIndex:i];
                if (!i && plan && plan->inRing)
                    [enc setBuffer:plan->ring offset:plan->ringOffset atIndex:4];
                else arena(4+i,dst[k]);
            }
            arena(3,x);
            [enc setBytes:params length:sizeof params atIndex:7];
            launch((int)groups*32,64);
            saved+=count-1;
            s->batches+=count>1;
            s->narrowJobs+=small;
            s->simdJobs+=count; s->floatJobs+=count;
            return true;
        };
        auto project=[&](const QMat &w,size_t dst,const QMat *up=nullptr,size_t floating=SIZE_MAX,bool compact=false) {
            if (!up && floating==x && !compact && batch(w,dst,nullptr,0,nullptr,0)) return;
            size_t off=uintptr_t(w.data)-s->base;
            size_t other=up ? uintptr_t(up->data)-s->base : off;
            encode_q8(s,enc,w,off,other,up?2:0,q,scales,dst,1,floating,compact);
        };
        // Diagnostic only. Isolate dispatches for the first token. These
        // timings include command overhead and are excluded from speed runs.
        bool isolate=s->profileFirst;
        s->profileFirst=false;
        auto sample=[&](int layer,const char *name,bool last=false,uint64_t bytes=0) {
            if (!isolate) return true;
            [enc endEncoding];
            ++s->submissions;
            [cmd commit];
            finish(s,cmd,4);
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                s->failed=true; ++s->fallback; return false;
            }
            double ms=cmd.GPUStartTime>0?1000*(cmd.GPUEndTime-cmd.GPUStartTime):-1;
            fprintf(stderr,"METAL_KERNEL layer=%d operation=%s gpu_ms=%.6f weight_bytes=%llu\n",layer,name,ms,bytes);
            if (last) return true;
            cmd=[s->queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            if (!enc) { ++s->rejects; return false; }
            return true;
        };
        // Serial dispatch ordering tracks the arena and state hazards. No
        // intermediate readback or completion wait between dependent kernels.
        // Stage all CPU writes before submitting any work on the shared arena.
        for (int l=0;l<count;l++) {
            Layer &layer=r.layers[l];
            DeltaPlan &p=plans[l];
            if (layer.full) {
                const float *inv=layer.inv?layer.inv:r.frequencies;
                float *cs=(float *)(base+p.rotary);
                for (int j=0;j<layer.rot/2;j++) {
                    float angle=layer.rp[3*r.position]*inv[j];
                    cs[2*j]=cosf(angle);
                    cs[2*j+1]=sinf(angle);
                }
                s->uploads+=4*layer.rot;
            } else {
                for (int j=3-(int)p.shape.valid;j<3;j++) {
                    int pos=r.position-(3-j);
                    p.shape.past[j]=p.ring ? pos%r.ring_slots : j;
                    if (p.ring) continue;
                    memcpy(base+p.history+(size_t)j*c*4,layer.conv_ring+(size_t)(pos%r.ring_slots)*c,c*4);
                    s->uploads+=c*4;
                }
            }
        }
        id<MTLCommandBuffer> prefix=nil;
        int skippedPacks=0,folded=0;
        for (int l=0;l<count;l++) {
            Layer &layer=r.layers[l];
            DeltaPlan &p=plans[l];
            if (l && !marker(DecodeTimeline::Input)) return 0;
            bool allDirect=layer.full ? direct(layer.q) && direct(layer.k) && direct(layer.v)
                                      : direct(layer.qkv) && direct(layer.z);
            normalize(p.before,s->foldResidual && l>0,allDirect);
            if (isolate && !sample(l,"input_norm")) return 0;
            if (layer.full) {
                if ((isolate && !s->profileBatch) || !batch(layer.q,qp,&layer.k,kp,&layer.v,vp)) {
                    project(layer.q,qp,nullptr,x);
                    if (isolate && !sample(l,"q",false,(uint64_t)layer.q.rows*layer.q.row_bytes)) return 0;
                    project(layer.k,kp,nullptr,x);
                    if (isolate && !sample(l,"k",false,(uint64_t)layer.k.rows*layer.k.row_bytes)) return 0;
                    project(layer.v,vp,nullptr,x);
                    if (isolate && !sample(l,"v",false,(uint64_t)layer.v.rows*layer.v.row_bytes)) return 0;
                } else if (isolate && !sample(l,"q_k_v",false,
                    (uint64_t)(layer.q.rows+layer.k.rows+layer.v.rows)*layer.q.row_bytes)) return 0;
                if (!marker(DecodeTimeline::Attention)) return 0;
                [enc setComputePipelineState:s->prepare];
                arena(0,qp); arena(1,kp); arena(2,vp); weights(3); arena(4,p.rotary);
                arena(5,qh); arena(6,p.tail); arena(8,bad);
                [enc setBytes:&p.head length:sizeof p.head atIndex:7];
                launch((r.heads+layer.nkv)*layer.hd,layer.hd);
                if (isolate && !sample(l,"prepare_heads")) return 0;
                struct { uint32_t start,heads,kv,width,type,rowBytes,window; float scale; uint32_t staged; }
                    scan={(uint32_t)r.position,p.head.heads,p.head.kv,p.head.width,0,(uint32_t)layer.kv_row,0,
                          layer.scale>0?layer.scale:r.attention_multiplier/sqrtf(layer.hd),1};
                bool shortRow=s->shortScan && r.position<256 && layer.hd<=256;
                size_t scoreBytes=aligned(((size_t)r.position+1)*4);
                bool extended=s->windowScan && r.position>=256 && r.position<4096 && layer.hd<=256 &&
                    scoreBytes+s->windowScan.staticThreadgroupMemoryLength<=s->queue.device.maxThreadgroupMemoryLength;
                if (extended && s->parallelScores && !(layer.hd%8)) {
                    scan.staged|=2u;
                    ++s->scoreJobs;
                }
                [enc setComputePipelineState:(extended?s->windowScan:shortRow?s->shortScan:s->attention)];
                arena(0,qh);
                [enc setBuffer:p.keys offset:p.ko atIndex:1];
                [enc setBuffer:p.values offset:p.vo atIndex:2];
                arena(3,ao); arena(4,scores);
                [enc setBytes:&scan length:sizeof scan atIndex:5];
                arena(6,p.tail);
                if (extended) {
                    [enc setThreadgroupMemoryLength:scoreBytes atIndex:0];
                    launch(r.heads*256,256);
                    ++s->windowJobs;
                } else if (shortRow) {
                    int width=layer.hd>r.position?layer.hd:((r.position+32)/32)*32;
                    launch(r.heads*width,width);
                    ++s->shortJobs;
                } else launch(r.heads*32,32);
                if (isolate && !sample(l,"scan")) return 0;
                [enc setComputePipelineState:s->gatePack];
                arena(0,ao); arena(1,qp); arena(2,q); arena(3,scales); arena(4,bad);
                uint32_t gateShape[]={p.head.width,(uint32_t)direct(layer.o)};
                [enc setBytes:gateShape length:sizeof gateShape atIndex:5];
                launch(r.heads*layer.hd,32);
                if (isolate && !sample(l,"gate_pack")) return 0;
                project(layer.o,y,nullptr,q);
                if (isolate && !sample(l,"attention_out",false,(uint64_t)layer.o.rows*layer.o.row_bytes)) return 0;
            } else {
                SharedRegion &bank=*p.state;
                bool original=layer.S==bank.base;
                if ((isolate && !s->profileBatch) || !batch(layer.qkv,p.raw,&layer.z,z,nullptr,0,&p)) {
                    project(layer.qkv,p.raw,nullptr,x);
                    if (isolate && !sample(l,"qkv",false,(uint64_t)layer.qkv.rows*layer.qkv.row_bytes)) return 0;
                    project(layer.z,z,nullptr,x);
                    if (isolate && !sample(l,"z",false,(uint64_t)layer.z.rows*layer.z.row_bytes)) return 0;
                } else if (isolate && !sample(l,p.ratesJoined?"qkv_z_rates":"qkv_z",false,
                    (uint64_t)(layer.qkv.rows+layer.z.rows)*layer.qkv.row_bytes+
                    (p.ratesJoined?(uint64_t)r.value_heads*d*8:0))) return 0;
                if (!p.ratesJoined) {
                    [enc setComputePipelineState:s->rates];
                    arena(0,x); weights(1); arena(2,ba);
                    [enc setBytes:&p.shape length:sizeof p.shape atIndex:3];
                    launch(r.value_heads*32,32);
                    if (isolate && !sample(l,"rates",false,(uint64_t)r.value_heads*d*8)) return 0;
                }
                if (!marker(DecodeTimeline::Recurrent)) return 0;
                [enc setComputePipelineState:(s->deltaSimd?s->deltaSimd:s->delta)];
                if (p.inRing) [enc setBuffer:p.ring offset:p.ringOffset atIndex:0];
                else arena(0,p.raw);
                [enc setBuffer:(p.ring?p.ring:s->arena) offset:p.history atIndex:1];
                arena(2,z); arena(3,ba); weights(4);
                [enc setBuffer:(original?bank.primary:bank.alternate) offset:0 atIndex:5];
                [enc setBuffer:(original?bank.alternate:bank.primary) offset:0 atIndex:6];
                arena(7,q); arena(8,scales); arena(9,bad);
                bool directState=s->deltaSimd && direct(layer.out);
                if (directState) p.shape.sigmoidGate|=2u;
                [enc setBytes:&p.shape length:sizeof p.shape atIndex:10];
                launch(v,128);
                if (isolate && !sample(l,"delta")) return 0;
                project(layer.out,y,nullptr,directState?q:SIZE_MAX);
                if (isolate && !sample(l,"delta_out",false,(uint64_t)layer.out.rows*layer.out.row_bytes)) return 0;
            }
            if (!marker(DecodeTimeline::Gate)) return 0;
            const QMat &gate=layer.mlp_gate;
            size_t go=uintptr_t(gate.data)-s->base,uo=uintptr_t(layer.mlp_up.data)-s->base;
            bool four=s->gateFour && direct(gate,2) &&
                q8_aligned_vector_tile(gate.rows,gate.cols,go|uo,gate.row_bytes);
            bool narrow=four && s->compactNorm;
            normalize(p.after,1,direct(gate,2),narrow);
            if (isolate && !sample(l,"post_norm")) return 0;
            // Compact storage is internal to this producer/consumer pair.
            // Never pass a compact row to the packed or FP32 fallback.
            bool compact=s->bf16 && s->stripe && s->mlp8 && d%256==0 &&
                direct(layer.mlp_gate,2) && direct(layer.mlp_down) &&
                q8_long_contraction(layer.mlp_down.rows,layer.mlp_down.cols);
            if (compact) {
                ++s->bf16Jobs;
                s->bytesSaved+=(uint64_t)p.inter*4; // two bytes each on write and read
            }
            if (four) {
                uint32_t shape[]={(uint32_t)d,(uint32_t)gate.row_bytes,(uint32_t)gate.rows,
                     (uint32_t)(go%256),(uint32_t)(uo%256),(compact?8u:0u)|(narrow?16u:0u)};
                bool groups=s->groupGate && !compact && !narrow && gate.rows<=INT32_MAX/16;
                bool registers=groups && s->gateRegisters;
                [enc setComputePipelineState:(registers?s->gateRegisters:groups?s->groupGate:s->gateFour)];
                [enc setBuffer:s->weights offset:go-go%256 atIndex:0];
                arena(1,x);
                [enc setBuffer:s->weights offset:uo-uo%256 atIndex:2];
                arena(3,mid);
                [enc setBytes:shape length:sizeof shape atIndex:4];
                launch(gate.rows*(groups?16:8),64);
                if (registers) ++s->registerJobs;
                else if (groups) { ++s->groupJobs; if (s->fastGate) ++s->fastGateJobs; }
                else ++s->gateTiles;
                ++s->simdJobs; ++s->floatJobs;
                if (narrow) { ++s->compactRows; s->bytesSaved+=4*d; }
            } else project(gate,mid,&layer.mlp_up,x,compact);
            if (isolate && !sample(l,"gate_up",false,(uint64_t)layer.mlp_gate.rows*layer.mlp_gate.row_bytes*2)) return 0;
            if (!marker(DecodeTimeline::Down)) return 0;
            if (direct(layer.mlp_down)) ++skippedPacks;
            else {
                [enc setComputePipelineState:s->pack];
                arena(0,mid); arena(1,q); arena(2,scales); arena(3,bad);
                launch(p.inter,32);
                if (isolate && !sample(l,"pack")) return 0;
            }
            project(layer.mlp_down,y,nullptr,mid,compact);
            if (isolate && !sample(l,"down",false,(uint64_t)layer.mlp_down.rows*layer.mlp_down.row_bytes)) return 0;
            // The next RMS operation owns the pending add. A run ending
            // without a terminal head must still publish the complete row.
            if (s->foldResidual && (l+1<count || terminal)) ++folded;
            else {
                [enc setComputePipelineState:s->residual];
                arena(0,hidden); arena(1,y); arena(2,bad);
                launch(d,32);
                if (isolate && !sample(l,"residual",l+1==count)) return 0;
            }
            // The in-order queue and tracked buffers serialize the GPU work.
            // Only command encoding overlaps. No cache state is published here.
            if (s->overlap8 && !isolate && count>=8 && l==3) {
                id<MTLCommandBuffer> rest=[s->queue commandBuffer];
                id<MTLComputeCommandEncoder> nextEncoder=[rest computeCommandEncoder];
                if (nextEncoder) {
                    [enc endEncoding];
                    prefix=cmd;
                    [prefix commit];
                    ++s->submissions;
                    ++s->overlaps;
                    cmd=rest;
                    enc=nextEncoder;
                }
            }
        }
        bool timeHead=false;
        if (terminal) {
            if (!marker(DecodeTimeline::Head)) return 0;
            const QMat &w=*last->weight;
            normalize(gamma,s->foldResidual,direct(w));
            size_t off=uintptr_t(w.data)-s->base;
            bool split=s->splitValues && s->splitSource==w.data &&
                       s->splitRows==w.rows && s->splitCols==w.cols;
            bool scaleTop=!split && s->scaleTop && s->scaleRows && s->directRows && direct(w) &&
                !q8_long_contraction(w.rows,w.cols) && q8_scale_panel(w.rows,w.cols,off,w.row_bytes);
            bool top=scaleTop || (s->vocabTop && direct(w) && q8_aligned_vector_tile(w.rows,w.cols,off,w.row_bytes));
            if (s->headTimer && !prefix && !isolate) {
                id<MTLCommandBuffer> rest=[s->queue commandBuffer];
                id<MTLComputeCommandEncoder> nextEncoder=[rest computeCommandEncoder];
                if (nextEncoder) {
                    [enc endEncoding];
                    prefix=cmd;
                    [prefix commit];
                    ++s->submissions;
                    cmd=rest; enc=nextEncoder; timeHead=true;
                }
            }
            if (top) {
                uint32_t shape[]={(uint32_t)w.cols,(uint32_t)w.row_bytes,(uint32_t)w.rows,
                                  (uint32_t)(off%256),0,(uint32_t)split};
                if (scaleTop) { ++s->scaleTopJobs; if (s->fastHead) ++s->fastHeadJobs; }
                [enc setComputePipelineState:(scaleTop?s->scaleTop:s->vocabTop)];
                [enc setBuffer:(split?s->splitValues:s->weights) offset:(split?0:off-off%256) atIndex:0];
                arena(1,x); [enc setBuffer:s->seen offset:0 atIndex:2]; arena(3,logits);
                [enc setBytes:shape length:sizeof shape atIndex:4];
                [enc setBuffer:(split?s->splitScales:s->weights) offset:0 atIndex:5];
                [enc setBytes:&last->penalty length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(w.rows/8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                ++s->topJobs; ++s->simdJobs; ++s->floatJobs;
                if (split) ++s->splitJobs;
            } else project(w,logits,nullptr,x);
            encode_best(s,enc,top?w.rows/4:w.rows,last->penalty,logits,partial,winner,top);
            if (referenceWinner) {
                // Fused candidates occupy the logits scratch. Recreate every
                // raw score before comparing with the unfused selection.
                if (top) project(w,logits,nullptr,x);
                encode_best(s,enc,w.rows,last->penalty,logits,partial,referenceWinner,false,true);
            }
        }
        if (!isolate) {
            if (!prefix) s->encodeMs+=(clock_gettime_nsec_np(CLOCK_MONOTONIC)-encodeStart)*1e-6;
            [enc endEncoding];
            ++s->submissions;
            [cmd commit];
        }
        // Resolve commit destinations while the command buffer is executing.
        float *history[METAL_DECODE_LAYERS_MAX], *next[METAL_DECODE_LAYERS_MAX];
        for (int l=0;l<count;l++) {
            if (r.layers[l].full) continue;
            SharedRegion &bank=*plans[l].state;
            history[l]=r.layers[l].conv_ring+(size_t)(r.position%r.ring_slots)*c;
            next[l]=(float *)(r.layers[l].S==bank.base ? bank.alternate.contents : bank.base);
        }
        if (prefix) finish(s,prefix,4);
        if (!isolate) finish(s,cmd,timeHead?5:4);
        uint32_t invalid=0;
        memcpy(&invalid,base+bad,4);
        if ((prefix && prefix.status!=MTLCommandBufferStatusCompleted) ||
            cmd.status!=MTLCommandBufferStatusCompleted || invalid) {
            fprintf(stderr,"Metal decode discarded before publication: %s\n",
                    prefix.error?prefix.error.localizedDescription.UTF8String:
                    cmd.error?cmd.error.localizedDescription.UTF8String:"invalid result");
            ++s->fallback;
            s->failed=true;
            return 0;
        }
        if (terminal && referenceWinner) {
            ++s->headChecks;
            s->downloads+=8;
            if (memcmp(base+winner,base+referenceWinner,8)) {
                ++s->headDifferences;
                fprintf(stderr,"METAL_HEAD_DIFFERENCE pos=%d using reference winner\n",r.position);
                winner=referenceWinner;
            }
        }
        if (timeline.buffer) timeline.report(r.position);
        // Count logical matrix reads and minimum state payload, excluding
        // cache effects, norm vectors, activation traffic and padding transfers.
        if (!prefix && !isolate && terminal && cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime) {
            auto bytes=[](const QMat &w) { return (uint64_t)w.rows*w.row_bytes; };
            s->modelBytes+=bytes(*last->weight);
            for (int l=0;l<count;l++) {
                const Layer &layer=r.layers[l];
                s->modelBytes+=bytes(layer.mlp_gate)+bytes(layer.mlp_up)+bytes(layer.mlp_down);
                if (layer.full) {
                    s->modelBytes+=bytes(layer.q)+bytes(layer.k)+bytes(layer.v)+bytes(layer.o);
                    s->kvBytes+=2ull*layer.nkv*layer.kv_row*((uint64_t)r.position+1);
                } else {
                    s->modelBytes+=bytes(layer.qkv)+bytes(layer.z)+bytes(layer.a)+bytes(layer.b)+bytes(layer.out);
                    s->stateBytes+=2ull*v*128*sizeof(float);
                }
            }
            ++s->measuredSteps;
            s->decodeGpuMs+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
        }
        if (timeHead && cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime) {
            ++s->headTimed;
            s->headMs+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            s->headBytes+=(uint64_t)last->weight->rows*last->weight->row_bytes;
        }
        if (terminal) {
            int id;
            float score;
            memcpy(&score,base+winner,4);
            memcpy(&id,base+winner+4,4);
            s->downloads+=8;
            ++s->q8_jobs; ++s->completed; s->chained+=4;
            if (id>=0 && id<last->weight->rows && isfinite(score)) {
                memcpy(last->normalized,base+x,d*4);
                s->downloads+=d*4;
                *last->token=id;
                *last->score=score;
                last->served=1;
                ++s->picks; ++s->finalPicks;
            } else ++s->fallback; // Recompute the head from the committed hidden row.
        }
        for (int l=0;l<count;l++) {
            Layer &layer=r.layers[l];
            if (layer.full) {
                size_t bytes=layer.nkv*layer.kv_row,off=bytes*r.position;
                memcpy(layer.kc+off,base+plans[l].tail,bytes);
                memcpy(layer.vc+off,base+plans[l].tail+bytes,bytes);
                s->downloads+=2*bytes;
                continue;
            }
            if (plans[l].ring) ++s->direct_history;
            if (plans[l].inRing) {
                ++s->ringWrites;
                s->ringSaved+=(uint64_t)c*4;
            } else {
                memcpy(history[l],base+plans[l].raw,c*4);
                s->downloads+=(uint64_t)c*4;
            }
            r.layers[l].S=next[l];
        }
        memcpy(r.hidden,base+hidden,d*4);
        s->downloads+=(uint64_t)d*4;
        if (s->deltaSimd) s->simdSteps+=count-full;
        if (s->state8 && s->deltaSimd) s->wideState+=count-full;
        s->steps+=count-full; ++s->runs; s->chained+=11*count+2*full-skippedPacks-folded-saved; s->savedDispatch+=saved; s->folds+=folded;
        s->scans+=full; s->resident_scans+=full; s->joined+=full;
        s->pairs+=count; s->gates+=count; s->fused_silu+=count;
        s->q8_jobs+=6*count+full; s->completed+=6*count+full; ++s->q8_batches;
        return count;
    }
}

void apple_compute_seen(AppleCompute *s,int id,int vocab) {
    if (!s || !s->best || s->failed || vocab<1) return;
    if (id==-1) {
        if (s->seen.length!=(size_t)vocab)
            s->seen=[s->queue.device newBufferWithLength:vocab options:MTLResourceStorageModeShared];
        if (s->seen) memset(s->seen.contents,0,vocab);
    } else if (id>=0 && (size_t)id<s->seen.length) ((uint8_t *)s->seen.contents)[id]=1;
}

int apple_compute_pick_ready(const AppleCompute *s,const QMat *w,int d,int vocab) {
    return s && !s->failed && s->weights && s->q8 && s->best.threadExecutionWidth==32 &&
        d>0 && d<=131072 && !(d%64) && vocab>0 && vocab<=16777216 &&
        s->seen.length==(size_t)vocab && delta_matrix(s,*w,vocab,d,WT_Q8);
}

int apple_compute_pick(AppleCompute *s,const QMat *w,const int8_t *x,const float *scales,
                       float penalty,int *token,float *score) {
    if (!apple_compute_pick_ready(s,w,w->cols,w->rows) || !isfinite(penalty)) return 0;
    uint32_t groups=(w->rows+255)/256;
    size_t d=aligned(w->cols),y=d+aligned(w->cols/8),partial=y+aligned(w->rows*4);
    size_t winner=partial+aligned(groups*8);
    if (winner+8>s->arena.length) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd=[s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!enc) return 0;
        uint8_t *base=(uint8_t *)s->arena.contents;
        memcpy(base,x,w->cols);
        memcpy(base+d,scales,w->cols/8);
        s->uploads+=w->cols+w->cols/8;
        size_t off=uintptr_t(w->data)-s->base;
        encode_q8(s,enc,*w,off,off,0,0,d,y,1);
        encode_best(s,enc,w->rows,penalty,y,partial,winner);
        [enc endEncoding];
        ++s->submissions;
        [cmd commit];
        finish(s,cmd,5);
        if (cmd.status!=MTLCommandBufferStatusCompleted) { s->failed=true; ++s->fallback; return 0; }
        memcpy(score,base+winner,4);
        memcpy(token,base+winner+4,4);
        s->downloads+=8;
        if (*token<0 || *token>=w->rows || !isfinite(*score)) { ++s->fallback; return 0; }
        ++s->picks; ++s->q8_jobs; ++s->q8_batches; ++s->completed;
        return 1;
    }
}
