R"MSL(
// One native scale per lane per 1024 columns. Broadcast within each
// four-lane block instead of repeatedly converting the same half.
inline float4 scale_panel4(device const uchar *base,device const float4 *x,
                           uint cols,uint stride,uint lane) {
    float4 sums=0;
#ifdef VK_AFFINE64
    for (uint i=8*lane;i<cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        for (uint r=0;r<4;r++) sums[r]+=dot_eight(base+r*stride,cols/32,i,a,b);
    }
#else
    for (uint k=0;k<cols;k+=1024) {
        float4 scales;
        #pragma unroll
        for (uint r=0;r<4;r++) scales[r]=native_scale(base+r*stride,k/32+lane);
        #pragma unroll
        for (uint stripe=0;stripe<4;stripe++) {
            uint i=k+stripe*256+lane*8;
            float4 a=x[i/4],b=x[i/4+1];
            ushort sourceLane=ushort(stripe*8+lane/4);
            #pragma unroll
            for (uint r=0;r<4;r++)
                sums[r]+=q8_dot8(base+r*stride,cols/32,i,a,b)*simd_shuffle(scales[r],sourceLane);
        }
    }
#endif
    return sums;
}
kernel void scale_rows(device const uchar *weights [[buffer(0)]],
                       device const float4 *x [[buffer(1)]],
                       device float *out [[buffer(3)]],
                       constant Q8Shape &p [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32, first=(gid/32)*4;
    device const uchar *base=weights+p.prefix+first*p.rowBytes;
    float4 sums=scale_panel4(base,x,p.cols,p.rowBytes,lane);
    for (uint r=0;r<4;r++) {
        float v=simd_sum(sums[r]);
        if (!lane) out[first+r]=v;
    }
}

inline float scan_score(device const float *query,device const uchar *k,uint h,constant Scan &p) {
    float4 a=0,b=0;
    for (uint j=0;j<p.width;j+=8) {
        #pragma unroll
        for (uint r=0;r<4;r++) {
            a[r]=fma(query[h*p.width+j+r],kv_value(k,0,p.width,j+r),a[r]);
            b[r]=fma(query[h*p.width+j+4+r],kv_value(k,0,p.width,j+4+r),b[r]);
        }
    }
    float4 v=a+b;
    return ((v.x+v.y)+(v.z+v.w))*p.scale;
}
// Dense F16 single-query attention. Only the current row is staged.
// One thread per score and per output channel, no intermediate device
// scratch. Retain the ordered denominator and value accumulation.
kernel void short_scan(device const float *query [[buffer(0)]],
                       device const uchar *keys [[buffer(1)]],
                       device const uchar *values [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant Scan &p [[buffer(5)]],
                       device const uchar *tailKV [[buffer(6)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]]) {
    threadgroup float scores[256], maxima[8], peak, total;
    uint head=h/(p.heads/p.kvHeads),n=p.start+1;
    float score=-1.0e30f;
    if (t<n) {
        device const uchar *k=t==p.start ? tailKV+head*p.rowBytes : keys+(t*p.kvHeads+head)*p.rowBytes;
        score=scan_score(query,k,h,p);
    }
    float m=simd_max(score);
    if (!(t%32)) maxima[t/32]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float top=-1.0e30f;
        for (uint j=0;j<threads/32;j++) top=max(top,maxima[j]);
        peak=top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<n) scores[t]=activation_exp(score-peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float sum=0;
        for (uint i=0;i<n;i++) sum+=scores[i];
        total=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<n) scores[t]=normalized_ratio(scores[t],total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<p.width) {
        float acc=0;
        for (uint i=0;i<n;i++) {
            device const uchar *v=i==p.start ? tailKV+(head+p.kvHeads)*p.rowBytes : values+(i*p.kvHeads+head)*p.rowBytes;
            acc=fma(scores[i],kv_value(v,0,p.width,t),acc);
        }
        out[h*p.width+t]=acc;
    }
}

// Q8 prompt down projections read only the first of two scale planes.
kernel void pack_prompt(device const float *x [[buffer(0)]],
                        device char *q [[buffer(1)]],
                        device float *scales [[buffer(2)]],
                        device atomic_uint *bad [[buffer(3)]],
                        constant uint &width [[buffer(4)]],
                        uint2 pos [[thread_position_in_grid]]) {
    uint off=pos.y*width;
    pack_block(x[off+pos.x],pos.x,q+off,scales+off/16,bad);
}
)MSL"
