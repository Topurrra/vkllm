/* Embedded MSL continuation of metal.mm. The scalar offsets are in floats
   from the start of the validated file mapping. */
R"MSL(
struct DeltaShape {
    uint d,nk,nv,conv,norm,a,b,logA,bias,valid,sigmoidGate;
    float eps;
    uint past[3];
};
inline ushort compact_bf16(float value) {
    uint bits=as_type<uint>(value);
    return isfinite(value)?ushort((bits+0x7fffu+((bits>>16u)&1u))>>16u):ushort(0x7fc0);
}
inline void flag_bad(device atomic_uint *bad, float value) {
    if (!isfinite(value)) atomic_store_explicit(bad,1u,memory_order_relaxed);
}
// This packed input is consumed exclusively by project_q8. Its second scale
// plane (block sums for asymmetric codecs) is deliberately not required.
inline void pack_block(float value, uint i, device char *q, device float *s,
                       device atomic_uint *bad) {
    flag_bad(bad,value);
    float scale=normalized_ratio(simd_max(abs(value)),127.0f);
    float inv=scale>0 ? normalized_ratio(1.0f,scale) : 0.0f;
    if ((i&31)==0) s[i/32]=scale;
    q[i]=char(clamp(rint(isfinite(value*inv) ? value*inv : 0.0f),-127.0f,127.0f));
}
// Preserve dot_f32's four independent float4 accumulators and pair grouping.
inline float sum16(threadgroup float *part) {
    float4 v;
    for (uint j=0;j<4;j++) v[j]=(part[j]+part[j+4])+(part[j+8]+part[j+12]);
    return (v.x+v.y)+(v.z+v.w);
}
kernel void residual_pack(device float *h [[buffer(0)]],
                          device const float *add [[buffer(1)]],
                          device const float *w [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device char *q [[buffer(4)]],
                          device float *s [[buffer(5)]],
                          device atomic_uint *bad [[buffer(6)]],
                          constant uint4 &p [[buffer(7)]],
                          constant float &eps [[buffer(8)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    // Multi-row launches always emit FP32 with packing disabled.
    uint row=group.y*p.x;
    h+=row; add+=row; x+=row;
    threadgroup float part[16],inv;
    if (lane<16) {
        float acc=0;
        for (uint i=lane;i<p.x;i+=16) {
            float t=h[i]+(p.z ? add[i] : 0.0f);
            h[i]=t;
            acc=fma(t,t,acc);
        }
        part[lane]=acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (!lane) inv=normalized_ratio(1.0f,sqrt(normalized_ratio(sum16(part),float(p.x))+eps));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<p.x;i+=128) {
        float t=h[i]*inv*(w[p.y+i]+float(p.w&1u));
        if (p.w&4u) ((device ushort *)x)[i]=compact_bf16(t);
        else x[i]=t;
        if (p.w&2u) flag_bad(bad,t);
        else pack_block(t,i,q,s,bad);
    }
}
// Each half of a SIMD group projects one of the two F32 gate rows.
inline void compute_rates(device const float *x, device const float *w,
                          device float2 *rates, constant DeltaShape &p, uint id) {
    uint h=id/32, lane=id%32;
    uint row=(lane<16 ? p.b : p.a)+h*p.d;
    float a=0;
    for (uint j=lane%16;j<p.d;j+=16) a=fma(x[j],w[row+j],a);
    a+=simd_shuffle_xor(a,4);
    a+=simd_shuffle_xor(a,8);
    a+=simd_shuffle_xor(a,1);
    a+=simd_shuffle_xor(a,2);
    float z=simd_shuffle(a,ushort(16))+w[p.bias+h];
    if (!lane) {
        float u=activation_exp(min(z,20.0f)), v=1.0f+u;
        float soft=z>20 ? z : (v==1 ? u : log(v)*(u/(v-1.0f)));
        rates[h]=float2(activation_exp(-activation_exp(w[p.logA+h])*soft),
                        normalized_ratio(1.0f,1.0f+activation_exp(-a)));
    }
}
kernel void delta_rates(device const float *x [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device float2 *rates [[buffer(2)]],
                        constant DeltaShape &p [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    compute_rates(x,w,rates,p,id);
}
inline float delta_conv(device const float *raw, device const float *past,
                        device const float *weights, constant DeltaShape &p, uint i) {
    uint c=(2*p.nk+p.nv)*128;
    device const float *t=weights+p.conv+4*i;
    float y=t[3]*raw[i];
    for (uint j=3-p.valid;j<3;j++) y=fma(t[j],past[p.past[j]*c+i],y);
    return gate_silu(y);
}
// One workgroup owns one value head. State is [head][key][value].
// The input bank remains immutable until the host commits the complete run.
kernel void delta_step(device const float *raw [[buffer(0)]],
                       device const float *history [[buffer(1)]],
                       device const float *z [[buffer(2)]],
                       device const float2 *rates [[buffer(3)]],
                       device const float *weights [[buffer(4)]],
                       device const float *oldState [[buffer(5)]],
                       device float *newState [[buffer(6)]],
                       device char *packedX [[buffer(7)]],
                       device float *scales [[buffer(8)]],
                       device atomic_uint *bad [[buffer(9)]],
                       constant DeltaShape &p [[buffer(10)]],
                       uint j [[thread_index_in_threadgroup]],
                       uint h [[threadgroup_position_in_grid]]) {
    threadgroup float q[128],k[128],o[128],qa[16],ka[16],nq,nk,inv;
    uint key=(h/(p.nv/p.nk))*128+j, v=h*128+j;
    q[j]=delta_conv(raw,history,weights,p,key);
    k[j]=delta_conv(raw,history,weights,p,p.nk*128+key);
    float value=delta_conv(raw,history,weights,p,2*p.nk*128+v);
    flag_bad(bad,raw[key]);
    flag_bad(bad,raw[p.nk*128+key]);
    flag_bad(bad,raw[2*p.nk*128+v]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j<16) {
        float a=0,b=0;
        for (uint i=j;i<128;i+=16) { a=fma(q[i],q[i],a); b=fma(k[i],k[i],b); }
        qa[j]=a; ka[j]=b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!j) {
        nq=normalized_ratio(1.0f,sqrt(sum16(qa)+1e-6f))*0.08838834764831844f;
        nk=normalized_ratio(1.0f,sqrt(sum16(ka)+1e-6f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q[j]*=nq; k[j]*=nk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col=h*128*128+j;
    float pred=0;
    for (uint i=0;i<128;i++) pred=fma(oldState[col+128*i],k[i],pred);
    float2 rate=rates[h];
    float delta=(value-pred*rate.x)*rate.y;
    float out=0;
    bool valid=true;
    for (uint i=0;i<128;i++) {
        float t=fma(delta,k[i],oldState[col+128*i]*rate.x);
        valid=valid && isfinite(t);
        newState[col+128*i]=t;
        out=fma(t,q[i],out);
    }
    if (!valid) atomic_store_explicit(bad,1u,memory_order_relaxed);
    o[j]=out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j<16) {
        float a=0;
        for (uint i=j;i<128;i+=16) a=fma(o[i],o[i],a);
        qa[j]=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!j) inv=normalized_ratio(1.0f,sqrt(sum16(qa)/128.0f+p.eps));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate=p.sigmoidGate ? normalized_ratio(1.0f,1.0f+activation_exp(-z[v])) : gate_silu(z[v]);
    pack_block(out*inv*weights[p.norm+j]*gate,v,packedX,scales,bad);
}
kernel void block_pack(device const float *x [[buffer(0)]],device char *q [[buffer(1)]],
                       device float *s [[buffer(2)]],device atomic_uint *bad [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    pack_block(x[i],i,q,s,bad);
}
kernel void add_residual(device float *h [[buffer(0)]],device const float *y [[buffer(1)]],
                         device atomic_uint *bad [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    float t=h[i]+y[i];
    flag_bad(bad,t);
    h[i]=t;
}
// Two prompt rows share each weight load and half-scale conversion.
// Each token keeps the same four dot lanes and block order as project_q8.
kernel void project_q8_tile(device const uchar *weights [[buffer(0)]],
                            device const char *input [[buffer(1)]],
                            device const float *scales [[buffer(2)]],
                            device float *result [[buffer(3)]],
                            constant Q8Shape &p [[buffer(4)]],
                            uint2 pos [[thread_position_in_grid]]) {
    uint r=pos.x/4, lane=pos.x%4, n=p.cols/32, t=2*pos.y;
    device const uchar *row=weights+p.prefix+r*p.rowBytes;
    device const char4 *x=(device const char4 *)(input+t*p.cols)+lane;
    device const char4 *y=x+p.cols/4;
    float a=0,b=0;
    for (uint i=0;i<n;i++) {
        a=q8_step(row,n,lane,i,int4(x[8*i]),int4(x[8*i+4]),scales[t*2*n+i],a);
        b=q8_step(row,n,lane,i,int4(y[8*i]),int4(y[8*i+4]),scales[(t+1)*2*n+i],b);
    }
    a=reduce_q8(a); b=reduce_q8(b);
    if (!lane) { result[t*p.rows+r]=a; result[(t+1)*p.rows+r]=b; }
}
)MSL"
