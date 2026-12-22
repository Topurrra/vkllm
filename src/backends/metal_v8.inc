R"MSL(
// Decode directly from the native scale plane and aligned 8-byte words.
// Eight lanes fetch the scales for one 256-column stripe. The other lanes
// consume the appropriate scale via a SIMD shuffle, without a model copy.
inline float stripe_dot(device const uchar *row,uint n,uint base,uint lane,float4 a,float4 b) {
    float scale=lane<8 ? native_scale(row,base/32+lane) : 0.0f;
    scale=simd_shuffle(scale,ushort(lane/4));
    uint2 word=((device const uint2 *)(row+2*n+base))[lane];
    return (dot(a,float4(as_type<char4>(word.x)))+dot(b,float4(as_type<char4>(word.y))))*scale;
}
// Two gate/up pairs per SIMD group to limit concurrent accumulators.
// Single projections keep four adjacent rows per group.
kernel void project_stripe(device const uchar *weights [[buffer(0)]],
                           device const uchar *input [[buffer(1)]],
                           device const float *scales [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant Q8Shape &p [[buffer(4)]],
                           device const uchar *second [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    bool fp=(p.paired&1u)!=0, fused=(p.paired&2u)!=0, striped=(p.paired&4u)!=0;
    uint lane=gid%32, first=(gid/32)*(fused?2:4), n=p.cols/32;
    float4 acc=0;
    for (uint base=0;base<p.cols;base+=256) {
        uint i=base+lane*8;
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
        for (uint j=0;j<4;j++) {
            bool up=fused && j>=2;
            device const uchar *row=(up?second+p.secondPrefix:weights+p.prefix)
                                  +(first+(up?j-2:j))*p.rowBytes;
            float z=striped?stripe_dot(row,n,base,lane,a,b):dot_eight(row,n,i,a,b);
            acc[j]=fma(z,scale,acc[j]);
        }
    }
    for (uint j=0;j<4;j++) acc[j]=simd_sum(acc[j]);
    if (!lane) {
        if (fused) {
            float2 product=float2(gate_silu(acc.x)*acc.z,gate_silu(acc.y)*acc.w);
            if (p.paired&8u) {
                // Store a single-use BF16 activation with ties to even. The
                // consumer expands it before accumulating in FP32.
                ((device ushort2 *)out)[first/2]=ushort2(compact_bf16(product.x),compact_bf16(product.y));
            } else {
                out[first]=product.x;
                out[first+1]=product.y;
            }
        } else for (uint j=0;j<4;j++) out[first+j]=acc[j];
    }
}
)MSL"
