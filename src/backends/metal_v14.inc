R"MSL(
// Four rows per SIMD group for each sibling. Read each stripe's scale
// once and share it across the four lanes using that 32-weight block.
kernel void panel_inputs(device const uchar *w0 [[buffer(0)]],
                         device const uchar *w1 [[buffer(1)]],
                         device const uchar *w2 [[buffer(2)]],
                         device const float4 *x [[buffer(3)]],
                         device float *y0 [[buffer(4)]],
                         device float *y1 [[buffer(5)]],
                         device float *y2 [[buffer(6)]],
                         constant RowBatch &p [[buffer(7)]],
                         constant DeltaShape &shape [[buffer(8)]],
                         device const float *weights [[buffer(9)]],
                         device float2 *rates [[buffer(10)]],
                         uint gid [[thread_position_in_grid]]) {
    uint g=gid/32,lane=gid%32;
    bool recurrent=p.narrow!=0;
    if (recurrent && g>=p.end1) {
        if (g-p.end1<shape.nv)
            compute_rates((device const float *)x,weights,rates,shape,gid-32*p.end1);
        return;
    }
    device const uchar *w=w0+p.a;
    device float *y=y0;
    if (g>=p.end1) { g-=p.end1; w=w2+p.c; y=y2; }
    else if (g>=p.end0) { g-=p.end0; w=w1+p.b; y=y1; }
    float4 sum=scale_panel4(w+4*g*p.stride,x,p.cols,p.stride,lane);
    for (uint j=0;j<4;j++) {
        float v=simd_sum(sum[j]);
        if (!lane) y[4*g+j]=v;
    }
}

// Two complete pairs per SIMD group. Each lane loads the normalized
// activation once and accumulates both operands without a group barrier.
kernel void gate_registers(device const uchar *gate [[buffer(0)]],
                           device const float4 *x [[buffer(1)]],
                           device const uchar *up [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant Q8Shape &p [[buffer(4)]],
                           uint gid [[thread_position_in_grid]]) {
    uint lane=gid%32, first=2*(gid/32),n=p.cols/32;
    gate+=p.prefix+first*p.rowBytes;
    up+=p.secondPrefix+first*p.rowBytes;
    float4 sum=0;
    for (uint i=8*lane;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        sum.x+=q8_direct8(gate,n,i,a,b);
        sum.y+=q8_direct8(gate+p.rowBytes,n,i,a,b);
        sum.z+=q8_direct8(up,n,i,a,b);
        sum.w+=q8_direct8(up+p.rowBytes,n,i,a,b);
    }
    for (uint j=0;j<4;j++) sum[j]=simd_sum(sum[j]);
    if (lane<2) out[first+lane]=gate_silu(sum[lane])*sum[lane+2];
}

// Reduce ALL first-pass winners with the existing lowest-ID tie rule.
// A bad candidate in any group invalidates the result for the caller.
kernel void finish_best(device const uint2 *pairs [[buffer(0)]],
                        device uint2 *out [[buffer(2)]],
                        constant uint2 &p [[buffer(3)]],
                        uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint2 partial[8];
    float best=-INFINITY;
    uint id=0xffffffffu;
    bool bad=false;
    for (uint j=t;j<p.x;j+=256) {
        uint2 pair=pairs[j];
        float score=as_type<float>(pair.x);
        bad=bad || pair.y==0xffffffffu || !isfinite(score);
        if (score>best || (score==best && pair.y<id)) { best=score; id=pair.y; }
    }
    float peak=simd_max(best);
    uint winner=simd_min(best==peak?id:0xffffffffu);
    bool invalid=simd_any(bad);
    if (!(t%32)) partial[t/32]=uint2(as_type<uint>(peak),invalid?0xffffffffu:winner);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<32) {
        uint2 pair=partial[t%8];
        best=as_type<float>(pair.x);
        peak=simd_max(best);
        winner=simd_min(best==peak?pair.y:0xffffffffu);
        invalid=simd_any(pair.y==0xffffffffu);
        if (!t) out[0]=uint2(as_type<uint>(peak),invalid?0xffffffffu:winner);
    }
}

// Tile scores across a fixed-size group. Store only one head's scores
// in dynamic threadgroup memory. Keep the ordered denominator and values.
kernel void window_scan(device const float *query [[buffer(0)]],
                       device const uchar *keys [[buffer(1)]],
                       device const uchar *values [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant Scan &p [[buffer(5)]],
                       device const uchar *tailKV [[buffer(6)]],
                       threadgroup float *scores [[threadgroup(0)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]]) {
    threadgroup float maxima[8],peak,total;
    uint head=h/(p.heads/p.kvHeads),n=p.start+1;
    // Eight lanes per key. Each lane retains one of the original eight
    // FP32 FMA streams. All lanes participate in every shuffle, including
    // the inactive keys at the end of a tile.
    float top=-1.0e30f;
#ifdef VKLLM_SCORE8
    if (p.staged&2u) {
        uint lane=t%8;
        for (uint base=0;base<n;base+=32) {
            uint i=base+t/8;
            float acc=0;
            if (i<n) {
                device const uchar *k=i==p.start ? tailKV+head*p.rowBytes : keys+(i*p.kvHeads+head)*p.rowBytes;
                for (uint j=lane;j<p.width;j+=8)
                    acc=fma(query[h*p.width+j],kv_value(k,0,p.width,j),acc);
            }
            acc+=simd_shuffle_xor(acc,ushort(4));
            acc+=simd_shuffle_xor(acc,ushort(1));
            acc+=simd_shuffle_xor(acc,ushort(2));
            if (!lane && i<n) {
                float score=acc*p.scale;
                scores[i]=score;
                top=max(top,score);
            }
        }
    } else
#endif
    for (uint i=t;i<n;i+=threads) {
        device const uchar *k=i==p.start ? tailKV+head*p.rowBytes : keys+(i*p.kvHeads+head)*p.rowBytes;
        float score=scan_score(query,k,h,p);
        scores[i]=score;
        top=max(top,score);
    }
    float m=simd_max(top);
    if (!(t%32)) maxima[t/32]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float high=maxima[0];
        for (uint j=1;j<threads/32;j++) high=max(high,maxima[j]);
        peak=high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<n;i+=threads) scores[i]=activation_exp(scores[i]-peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float sum=0;
        for (uint i=0;i<n;i++) sum+=scores[i];
        total=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<n;i+=threads) scores[i]=normalized_ratio(scores[i],total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t<p.width) {
        // Load independent rows ahead of the ordered FMA chain. The staged
        // current value never aliases the committed prefix, even at a tile edge.
        float acc=0;
        uint i=0, stride=p.kvHeads*p.rowBytes;
        device const uchar *base=values+head*p.rowBytes;
        for (;i+4<=p.start;i+=4) {
            float4 v;
            #pragma unroll
            for (uint j=0;j<4;j++) v[j]=kv_value(base+(i+j)*stride,0,p.width,t);
            #pragma unroll
            for (uint j=0;j<4;j++) acc=fma(scores[i+j],v[j],acc);
        }
        for (;i<p.start;i++) acc=fma(scores[i],kv_value(base+i*stride,0,p.width,t),acc);
        device const uchar *tail=tailKV+(head+p.kvHeads)*p.rowBytes;
        acc=fma(scores[p.start],kv_value(tail,0,p.width,t),acc);
        out[h*p.width+t]=acc;
    }
}

)MSL"
