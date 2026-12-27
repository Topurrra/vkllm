R"MSL(
// Keep the same lane traversal as scale_rows. Only the output
// changes: write one checked winner for every four vocabulary rows.
kernel void scale_top(device const uchar *w [[buffer(0)]],
                      device const float4 *x [[buffer(1)]],
                      device const uchar *seen [[buffer(2)]],
                      device uint2 *out [[buffer(3)]],
                      constant Q8Shape &p [[buffer(4)]],
                      device const uchar *scales [[buffer(5)]],
                      constant float &penalty [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32, first=4*(gid/32);
    float4 sums=0;
    if (p.paired) {
        uint n=p.cols/32;
        for (uint i=lane*8;i<p.cols;i+=256) {
            float4 a=x[i/4],b=x[i/4+1];
            #pragma unroll
            for (uint j=0;j<4;j++) {
                uint r=first+j;
                if (r<p.rows) {
                    uint2 v=((device const uint2 *)(w+r*p.cols))[i/8];
                    float dot8=dot(a,float4(as_type<char4>(v.x)))+dot(b,float4(as_type<char4>(v.y)));
                    sums[j]+=dot8*native_scale(scales+2*n*r,i/32);
                }
            }
        }
    } else {
#ifdef VK_HEAD18
        sums=project_four_direct(w+p.prefix+first*p.rowBytes,x,p.cols,p.rowBytes,lane);
#else
        sums=scale_panel4(w+p.prefix+first*p.rowBytes,x,p.cols,p.rowBytes,lane);
#endif
    }
    float best=-INFINITY;
    uint token=0xffffffffu;
    bool bad=false;
    for (uint j=0;j<4;j++) {
        float raw=simd_sum(sums[j]);
        if (!lane && first+j<p.rows) {
            float v=raw-(seen[first+j]?penalty:0.0f);
            bad=bad || !isfinite(v);
            if (v>best) { best=v; token=first+j; }
        }
    }
    if (!lane) out[gid/32]=uint2(as_type<uint>(best),bad?0xffffffffu:token);
}

// Restoring square root for positive normal FP32. Consume the 24 pairs
// of mantissa bits (including zero padding) without 64-bit shader support.
// The remainder exceeds floor(root) exactly when rounding upward is nearer.
inline float prompt_root(float a) {
    uint bits=as_type<uint>(a), exponent=bits>>23;
    if (!exponent || exponent>=255) return sqrt(a);
    int e=int(exponent)-127;
    uint mant=(bits&0x7fffffu)|0x800000u;
    uint digits=mant<<((e&1)?8:7), rem=0, root=0;
    for (uint i=0;i<24;i++) {
        rem=(rem<<2)|(digits>>30);
        digits<<=2;
        root<<=1;
        uint trial=2*root+1;
        if (rem>=trial) { rem-=trial; ++root; }
    }
    root+=uint(rem>root);
    return as_type<float>((uint((e>>1)+126)<<23)+root);
}

// Match ARM's four independent float4 FMA streams and pairwise reduction.
// The prompt always emits FP32, so it needs neither packing nor scale planes.
kernel void prompt_norm(device float *h [[buffer(0)]],
                        device const float *add [[buffer(1)]],
                        device const float *w [[buffer(2)]],
                        device float *x [[buffer(3)]],
                        device atomic_uint *bad [[buffer(6)]],
                        constant uint4 &p [[buffer(7)]],
                        constant float &eps [[buffer(8)]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint2 group [[threadgroup_position_in_grid]]) {
    uint row=group.y*p.x;
    threadgroup float part[16],inv;
    if (lane<16) {
        float acc=0;
        for (uint i=lane;i<p.x;i+=16) {
            float v=h[row+i]+add[row+i];
            h[row+i]=v;
            acc=fma(v,v,acc);
        }
        part[lane]=acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    if (!lane) {
        float mean=normalized_ratio(sum16(part),float(p.x));
        inv=normalized_ratio(1.0f,prompt_root(mean+eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<p.x;i+=128) {
        float v=(h[row+i]*inv)*(w[p.y+i]+float(p.w&1u));
        x[row+i]=v;
        flag_bad(bad,v);
    }
}
)MSL"
