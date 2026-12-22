R"MSL(
// Four independent output pairs share the same activation slice. Compact
// intermediates are confined to the immediate normalized MLP consumers.
kernel void gate_four(device const uchar *gate [[buffer(0)]],
                      device const uchar *input [[buffer(1)]],
                      device const uchar *up [[buffer(2)]],
                      device uchar *out [[buffer(3)]],
                      constant Q8Shape &p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    uint first=(gid/32)*4,lane=gid%32,n=p.cols/32;
    float4 g=0,u=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a,b;
        if (p.paired&16u) {
            device const ushort4 *x=(device const ushort4 *)input;
            a=as_type<float4>(uint4(x[i/4])<<16u);
            b=as_type<float4>(uint4(x[i/4+1])<<16u);
        } else {
            device const float4 *x=(device const float4 *)input;
            a=x[i/4]; b=x[i/4+1];
        }
        #pragma unroll
        for (uint j=0;j<4;j++) {
            uint off=(first+j)*p.rowBytes;
            g[j]+=q8_direct8(gate+p.prefix+off,n,i,a,b);
            u[j]+=q8_direct8(up+p.secondPrefix+off,n,i,a,b);
        }
    }
    for (uint j=0;j<4;j++) {
        float gv=simd_sum(g[j]),uv=simd_sum(u[j]);
        if (!lane) {
            float result=gate_silu(gv)*uv;
            if (p.paired&8u) ((device ushort *)out)[first+j]=compact_bf16(result);
            else ((device float *)out)[first+j]=result;
        }
    }
}

// Reduce four vocabulary rows to one penalized candidate without a full
// logit write. The optional dense value and scale planes are immutable.
kernel void vocab_top(device const uchar *w [[buffer(0)]],
                      device const float4 *x [[buffer(1)]],
                      device const uchar *seen [[buffer(2)]],
                      device uint2 *out [[buffer(3)]],
                      constant Q8Shape &p [[buffer(4)]],
                      device const uchar *scales [[buffer(5)]],
                      constant float &penalty [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint first=(gid/32)*4,lane=gid%32,n=p.cols/32;
    float4 acc=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        #pragma unroll
        for (uint j=0;j<4;j++) {
            uint r=first+j;
            if (p.paired) {
                uint2 v=((device const uint2 *)(w+r*p.cols))[i/8];
                float dot8=dot(a,float4(as_type<char4>(v.x)))+dot(b,float4(as_type<char4>(v.y)));
                acc[j]+=dot8*native_scale(scales+2*n*r,i/32);
            } else acc[j]+=q8_direct8(w+p.prefix+r*p.rowBytes,n,i,a,b);
        }
    }
    float best=-INFINITY;
    uint token=0xffffffffu;
    bool invalid=false;
    for (uint j=0;j<4;j++) {
        float score=simd_sum(acc[j]);
        if (!lane) {
            score-=seen[first+j]?penalty:0.0f;
            invalid=invalid || !isfinite(score);
            if (score>best) { best=score; token=first+j; }
        }
    }
    if (!lane) out[gid/32]=uint2(as_type<uint>(best),invalid?0xffffffffu:token);
}
)MSL"
