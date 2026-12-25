R"MSL(
// Four independent rows for decode or four prompt tokens per weight row.
// Preserve the block traversal and the four-lane reduction in both cases.
kernel void project_four(device const uchar *weights [[buffer(0)]],
                         device const char *input [[buffer(1)]],
                         device const float *scales [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant Q8Shape &p [[buffer(4)]],
                         uint2 pos [[thread_position_in_grid]]) {
    uint r=pos.x/4,lane=pos.x%4,n=p.cols/32,t=4*pos.y;
    uint dr=p.paired?p.rows:0,dt=p.paired?0:1;
    device const char4 *x=(device const char4 *)input+lane;
    float4 a=0;
    for (uint i=0;i<n;i++) {
        #pragma unroll
        for (uint k=0;k<4;k++) {
            uint u=t+k*dt,b=u*p.cols/4+8*i;
            a[k]=q8_step(weights+p.prefix+(r+k*dr)*p.rowBytes,n,lane,i,
                         int4(x[b]),int4(x[b+4]),scales[u*2*n+i],a[k]);
        }
    }
    for (uint k=0;k<4;k++) {
        float z=reduce_q8(a[k]);
        if (!lane) out[(t+k)*p.rows+r]=z;
    }
}
// Each first-pass group selects one of 256 tokens. Reduce those winners
// with the same ordering and propagate invalid scores to the host.
kernel void best_token(device const float *scores [[buffer(0)]],
                       device const uchar *seen [[buffer(1)]],
                       device uint2 *out [[buffer(2)]],
                       constant uint2 &p [[buffer(3)]],
                       constant float &penalty [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    uint id=0xffffffffu;
    float best=-INFINITY;
    bool bad=false;
    for (uint j=p.y==1?i:(i/32)*256+i%32;j<(p.y==1?p.x:min(p.x,(i/32+1)*256));j+=32) {
        uint token=p.y?as_type<uint>(scores[2*j+1]):j;
        float v=p.y?scores[2*j]:scores[j]-(seen[j]?penalty:0.0f);
        bad=bad || !isfinite(v) || token==0xffffffffu;
        if (v>best || (v==best && token<id)) { best=v; id=token; }
    }
    float peak=simd_max(best);
    uint winner=simd_min(best==peak?id:0xffffffffu);
    bool invalid=simd_any(bad);
    if (!(i%32)) out[i/32]=uint2(as_type<uint>(peak),invalid?0xffffffffu:winner);
}
struct HeadShape { uint heads,kv,width,rot,qnorm,knorm; float eps; };
kernel void prepare_heads(device const float *qp [[buffer(0)]],device const float *kp [[buffer(1)]],
                          device const float *vp [[buffer(2)]],device const float *w [[buffer(3)]],
                          device const float2 *cs [[buffer(4)]],device float *qh [[buffer(5)]],
                          device half *kv [[buffer(6)]],constant HeadShape &p [[buffer(7)]],
                          device atomic_uint *bad [[buffer(8)]],
                          uint h [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]) {
    bool key=h>=p.heads;
    uint base=(key?h-p.heads:h)*p.width;
    device const float *x=key?kp+base:qp+2*base;
    threadgroup float part[16],row[512];
    if (i<16) {
        float acc=0;
        for (uint j=i;j<p.width;j+=16) acc=fma(x[j],x[j],acc);
        part[i]=acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=normalized_ratio(1.0f,sqrt(normalized_ratio(sum16(part),float(p.width))+p.eps));
    float a=x[i]*inv*(1.0f+w[(key?p.knorm:p.qnorm)+i]);
    row[i]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i<p.rot) {
        uint n=p.rot/2,j=i%n;
        float2 f=cs[j];
        a=i<n?row[j]*f.x-row[j+n]*f.y:row[j+n]*f.x+row[j]*f.y;
    }
    if (key) {
        flag_bad(bad,float(half(a)));
        flag_bad(bad,float(half(vp[base+i])));
        kv[base+i]=half(a);
        kv[p.kv*p.width+base+i]=half(vp[base+i]);
    } else qh[base+i]=a;
}
kernel void gate_pack(device const float *ao [[buffer(0)]], device const float *qp [[buffer(1)]],
                      device char *q [[buffer(2)]],device float *scales [[buffer(3)]],
                      device atomic_uint *bad [[buffer(4)]],constant uint2 &shape [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    uint width=shape.x;
    float g=qp[i+(i/width+1)*width];
    float result=ao[i]*normalized_ratio(1.0f,1.0f+activation_exp(-g));
    if (shape.y) {
        flag_bad(bad,result);
        ((device float *)q)[i]=result;
    } else pack_block(result,i,q,scales,bad);
}
)MSL"
