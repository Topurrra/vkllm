R"MSL(
// Flatten independent projections into one grid. Boundaries are in SIMD groups,
// aligned to whole threadgroups. All inputs share a single normalized row.
struct RowBatch { uint cols, stride, end0, end1, a, b, c, narrow; };
inline void project_batch(device const uchar *w0,
                       device const uchar *w1,
                       device const uchar *w2,
                       device const float4 *x,
                       device float *y0,
                       device float *y1,
                       device float *y2,
                       constant RowBatch &p,
                       uint gid) {
    uint lane=gid%32, first=gid/32, mask=1;
    device const uchar *w=w0+p.a;
    device float *y=y0;
    if (first>=p.end1) { first-=p.end1; mask=4; w=w2+p.c; y=y2; }
    else if (first>=p.end0) { first-=p.end0; mask=2; w=w1+p.b; y=y1; }
    uint rows=(p.narrow&mask)?2u:4u;
    first*=rows;
    w+=first*p.stride;
#ifdef VK_INPUT18
    if (rows==4) {
        float4 values=project_four_direct(w,x,p.cols,p.stride,lane);
        #pragma unroll
        for (uint j=0;j<4;j++) {
            float v=simd_sum(values[j]);
            if (!lane) y[first+j]=v;
        }
        return;
    }
#endif
    float4 sum=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
#ifndef VK_INPUT18
        if (p.narrow&8u) {
            // Broadcast the per-block scale from one of four adjacent
            // lanes. Do not change the ascending per-lane K traversal.
            for (uint j=0;j<4;j++) {
                device const uchar *row=w+j*p.stride;
                float scale=(lane%4)==0 ? native_scale(row,i/32) : 0.0f;
                sum[j]+=q8_dot8(row,p.cols/32,i,a,b)*simd_shuffle(scale,ushort(lane&~3u));
            }
            continue;
        }
#endif
        sum.x+=q8_direct8(w,p.cols/32,i,a,b);
        sum.y+=q8_direct8(w+p.stride,p.cols/32,i,a,b);
        if (rows==4) {
            sum.z+=q8_direct8(w+2*p.stride,p.cols/32,i,a,b);
            sum.w+=q8_direct8(w+3*p.stride,p.cols/32,i,a,b);
        }
    }
    for (uint j=0;j<rows;j++) {
        float v=simd_sum(sum[j]);
        if (!lane) y[first+j]=v;
    }
}

kernel void batch_rows(device const uchar *w0 [[buffer(0)]],
                       device const uchar *w1 [[buffer(1)]],
                       device const uchar *w2 [[buffer(2)]],
                       device const float4 *x [[buffer(3)]],
                       device float *y0 [[buffer(4)]],
                       device float *y1 [[buffer(5)]],
                       device float *y2 [[buffer(6)]],
                       constant RowBatch &p [[buffer(7)]],
                       uint gid [[thread_position_in_grid]]) {
    project_batch(w0,w1,w2,x,y0,y1,y2,p,gid);
}

// One SIMD group per operand. Exchange four up values locally, without
// materializing a second intermediate row or serializing two dispatches.
kernel void gate_groups(device const uchar *gate [[buffer(0)]],
                        device const float4 *x [[buffer(1)]],
                        device const uchar *up [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant Q8Shape &p [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    threadgroup float other[4];
    uint first=(gid/64)*4,lane=gid%32;
    bool second=gid%64>=32;
    device const uchar *w=(second?up+p.secondPrefix:gate+p.prefix)+first*p.rowBytes;
#ifdef VK_GATE18
    float4 sum=project_four_direct(w,x,p.cols,p.rowBytes,lane);
#else
    float4 sum=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        #pragma unroll
        for (uint j=0;j<4;j++) sum[j]+=q8_direct8(w+j*p.rowBytes,p.cols/32,i,a,b);
    }
#endif
    for (uint j=0;j<4;j++) {
        sum[j]=simd_sum(sum[j]);
        if (second && lane==j) other[j]=sum[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!second && lane<4) out[first+lane]=gate_silu(sum[lane])*other[lane];
}
)MSL"
