R"MSL(
// Native symmetric Q8 rows store all FP16 scales before signed bytes.
// Preserve subnormal scales even when hardware half arithmetic flushes them.
inline float native_scale(device const uchar *row,uint block) {
    ushort u=((device const ushort *)row)[block];
    return (u&0x7c00)==0 ? float(u&1023)*(u&0x8000 ? -0x1p-24f : 0x1p-24f)
                          : float(as_type<half>(u));
}
inline float dot_eight(device const uchar *row,uint blocks,uint i,float4 a,float4 b) {
#ifdef VK_AFFINE64
    float2 ab=affine_params(row,i/64);
    device const uchar4 *w=(device const uchar4 *)(row+2*blocks+i);
    return fma(dot(a,float4(w[0]))+dot(b,float4(w[1])),ab.x,dot(a+b,float4(ab.y)));
#else
    device const char4 *w=(device const char4 *)(row+2*blocks+i);
    return (dot(a,float4(w[0]))+dot(b,float4(w[1])))*native_scale(row,i/32);
#endif
}
inline float4 unpack_four(device const uchar *row,uint blocks,uint col) {
#ifdef VK_AFFINE64
    float2 ab=affine_params(row,col/64);
    return fma(float4(*(device const uchar4 *)(row+2*blocks+col)),float4(ab.x),float4(ab.y));
#else
    return float4(*(device const char4 *)(row+2*blocks+col))*native_scale(row,col/32);
#endif
}
// A SIMD group spans 256 columns per iteration. Keep the final reduction
// uniform even for a short K tail. Host requires complete 64-column pairs.
kernel void project_simd(device const uchar *weights [[buffer(0)]],
                         device const uchar *input [[buffer(1)]],
                         device const float *scales [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant Q8Shape &p [[buffer(4)]],
                         device const uchar *second [[buffer(5)]],
                         uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32,first=(gid/32)*4,n=p.cols/32;
    bool fp=(p.paired&1u)!=0, fused=(p.paired&2u)!=0;
    float4 acc=0,up=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a,b;
        if (fp) {
            device const float4 *x=(device const float4 *)input+i/4;
            a=x[0]; b=x[1];
        } else {
            device const char4 *x=(device const char4 *)(input+i);
            a=float4(x[0]); b=float4(x[1]);
        }
        float scale=fp?1.0f:scales[i/32];
        #pragma unroll
        for (uint k=0;k<4;k++) {
            uint off=(first+k)*p.rowBytes;
            acc[k]=fma(dot_eight(weights+p.prefix+off,n,i,a,b),scale,acc[k]);
            if (fused) up[k]=fma(dot_eight(second+p.secondPrefix+off,n,i,a,b),scale,up[k]);
        }
    }
    for (uint k=0;k<4;k++) {
        float v=simd_sum(acc[k]);
        if (fused) v=gate_silu(v)*simd_sum(up[k]);
        if (!lane) out[first+k]=v;
    }
}

// Each of 64 threads owns one (row, token). Cooperatively stage one
// signed block per row and token. Reproduce the V5 four-lane sum order.
kernel void project_matrix(device const uchar *weights [[buffer(0)]],
                           device const char4 *input [[buffer(1)]],
                           device const float *scales [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant Q8Shape &p [[buffer(4)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup char4 xs[64],ws[64];
    threadgroup float xd[8],wd[8];
    uint r=tid/8,t=tid%8,row=tile.x*8+r,token=tile.y*8+t,loadToken=tile.y*8+r;
    uint n=p.cols/32;
    device const uchar *w=weights+p.prefix+min(row,p.rows-1)*p.rowBytes;
    float4 acc=0;
    for (uint i=0;i<n;i++) {
        xs[tid]=loadToken<p.paired?input[(loadToken*n+i)*8+t]:char4(0);
        ws[tid]=((device const char4 *)(w+2*n))[i*8+t];
        if (!t) {
            xd[r]=loadToken<p.paired?scales[loadToken*2*n+i]:0.0f;
            wd[r]=native_scale(w,i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale=wd[r]*xd[t];
        for (uint j=0;j<4;j++) {
            int4 v=int4(xs[t*8+j])*int4(ws[r*8+j])+int4(xs[t*8+j+4])*int4(ws[r*8+j+4]);
            acc[j]=fma(float((v.x+v.y)+(v.z+v.w)),scale,acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row<p.rows && token<p.paired) out[token*p.rows+row]=(acc.x+acc.y)+(acc.z+acc.w);
}
)MSL"
