R"MSL(
#ifdef VKLLM_GROUP_STATE
kernel void delta_step_grouped(
#else
kernel void delta_step_simd(
#endif
                       device const float *raw [[buffer(0)]],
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
    threadgroup float values[128],q[128],k[128],o[128],qa[16],ka[16],nq,nk,inv;
    uint key=(h/(p.nv/p.nk))*128+j, v=h*128+j;
    q[j]=delta_conv(raw,history,weights,p,key);
    k[j]=delta_conv(raw,history,weights,p,p.nk*128+key);
    values[j]=delta_conv(raw,history,weights,p,2*p.nk*128+v);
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
    // Each threadgroup owns one complete value head.
    uint lane=j%32;
    float2 rate=rates[h];
#ifdef VKLLM_GROUP_STATE
    // Eight neighboring value columns per SIMD group, four lanes per
    // column. Keep the CPU-visible [key][value] state layout unchanged.
    uint keyBase=(lane/8)*32;
    for (uint column=(j/32)*8+lane%8;column<128;column+=32) {
        uint at=h*16384+column+128*keyBase;
        float localState[32];
        float pred=0;
        #pragma unroll
        for (uint i=0;i<32;i++) {
            localState[i]=oldState[at+128*i];
            pred=fma(localState[i],k[keyBase+i],pred);
        }
        pred+=simd_shuffle_xor(pred,8);
        pred+=simd_shuffle_xor(pred,16);
        float change=(values[column]-pred*rate.x)*rate.y;
        float partial=0;
        bool valid=true;
        #pragma unroll
        for (uint i=0;i<32;i++) {
            float next=fma(change,k[keyBase+i],localState[i]*rate.x);
            newState[at+128*i]=next;
            valid=valid && isfinite(next);
            partial=fma(next,q[keyBase+i],partial);
        }
        if (!valid) atomic_store_explicit(bad,1u,memory_order_relaxed);
        partial+=simd_shuffle_xor(partial,8);
        partial+=simd_shuffle_xor(partial,16);
        if (lane<8) o[column]=partial;
    }
#else
    float4 keys=float4(k[lane],k[lane+32],k[lane+64],k[lane+96]);
    float4 queries=float4(q[lane],q[lane+32],q[lane+64],q[lane+96]);
    for (uint column=j/32;column<128;column+=4) {
        uint at=h*16384+column+128*lane;
        float4 state=float4(oldState[at],oldState[at+4096],oldState[at+8192],oldState[at+12288]);
        float pred=simd_sum(dot(state,keys));
        float change=(values[column]-pred*rate.x)*rate.y;
        state=fma(float4(change),keys,state*rate.x);
        if (!all(isfinite(state))) atomic_store_explicit(bad,1u,memory_order_relaxed);
        newState[at]=state.x;
        newState[at+4096]=state.y;
        newState[at+8192]=state.z;
        newState[at+12288]=state.w;
        float partial=simd_sum(dot(state,queries));
        if (!lane) o[column]=partial;
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j<16) {
        float a=0;
        for (uint i=j;i<128;i+=16) a=fma(o[i],o[i],a);
        qa[j]=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!j) inv=normalized_ratio(1.0f,sqrt(sum16(qa)/128.0f+p.eps));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate=(p.sigmoidGate&1u) ? normalized_ratio(1.0f,1.0f+activation_exp(-z[v])) : gate_silu(z[v]);
    float result=o[j]*inv*weights[p.norm+j]*gate;
    if (p.sigmoidGate&2u) {
        flag_bad(bad,result);
        ((device float *)packedX)[v]=result;
    } else pack_block(result,v,packedX,scales,bad);
}
)MSL"
