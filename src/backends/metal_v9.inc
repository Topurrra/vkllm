R"MSL(
// Load eight consecutive signed weights. Each lane reads its own block scale.
// The native mapping and scale order remain unchanged.
inline float q8_dot8(device const uchar *row,uint n,uint i,float4 a,float4 b) {
    uint2 pair=((device const uint2 *)(row+2*n))[i/8];
    float v=dot(a,float4(as_type<char4>(pair.x)))+dot(b,float4(as_type<char4>(pair.y)));
    return v;
}
inline float q8_direct8(device const uchar *row,uint n,uint i,float4 a,float4 b) {
#ifdef VK_AFFINE64
    return dot_eight(row,n,i,a,b);
#else
    return q8_dot8(row,n,i,a,b)*native_scale(row,i/32);
#endif
}
#if defined(VK_INPUT18) || defined(VK_GATE18) || defined(VK_HEAD18)
// Four complete rows, 256-column stripes. Share input loads, never scales.
// Expose two successive stripes to the scheduler without splitting sums.
inline float4 project_four_direct(device const uchar *w, device const float4 *x,
                                  uint cols, uint stride, uint lane) {
    float4 sum=0;
    #pragma unroll 2
    for (uint i=8*lane;i<cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        #pragma unroll
        for (uint j=0;j<4;j++) sum[j]+=q8_direct8(w+j*stride,cols/32,i,a,b);
    }
    return sum;
}
#endif
// Two independent SIMD groups per threadgroup, each sharing the same
// activation slice across four neighboring rows. K is a multiple of 256.
kernel void direct_rows(device const uchar *weights [[buffer(0)]],
                        device const float4 *x [[buffer(1)]],
                        device float *out [[buffer(3)]],
                        constant Q8Shape &p [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32,first=(gid/32)*4,n=p.cols/32;
    device const uchar *base=weights+p.prefix+first*p.rowBytes;
    float4 sums=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        #pragma unroll
        for (uint r=0;r<4;r++)
            sums[r]+=q8_direct8(base+r*p.rowBytes,n,i,a,b);
    }
    for (uint r=0;r<4;r++) {
        float value=simd_sum(sums[r]);
        if (!lane) out[first+r]=value;
    }
}

// Long reductions with relatively few output rows: use twice as many
// groups and alternate accumulator pairs to shorten the dependency chain.
kernel void long_rows(device const uchar *weights [[buffer(0)]],
                      device const uchar *input [[buffer(1)]],
                      device float *out [[buffer(3)]],
                      constant Q8Shape &p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32,first=(gid/32)*2,n=p.cols/32;
    device const uchar *base=weights+p.prefix+first*p.rowBytes;
    float2 even=0,odd=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a,b;
        if (p.paired&8u) {
            device const ushort4 *x=(device const ushort4 *)input;
            a=as_type<float4>(uint4(x[i/4])<<16u);
            b=as_type<float4>(uint4(x[i/4+1])<<16u);
        } else {
            device const float4 *x=(device const float4 *)input;
            a=x[i/4]; b=x[i/4+1];
        }
        float2 term=float2(dot_eight(base,n,i,a,b),dot_eight(base+p.rowBytes,n,i,a,b));
        if (i&256u) odd+=term;
        else even+=term;
    }
    float2 sums=even+odd;
    float v0=simd_sum(sums.x),v1=simd_sum(sums.y);
    if (!lane) { out[first]=v0; out[first+1]=v1; }
}
)MSL"
