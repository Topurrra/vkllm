R"MSL(
// Schedule the independent F32 gate rows alongside Q8, one SIMD group
// per head. A whole threadgroup takes the same branch at the boundary.
kernel void batch_rates(device const uchar *w0 [[buffer(0)]],
                        device const uchar *w1 [[buffer(1)]],
                        device const float4 *x [[buffer(3)]],
                        device float *y0 [[buffer(4)]],
                        device float *y1 [[buffer(5)]],
                        constant RowBatch &p [[buffer(7)]],
                        constant DeltaShape &shape [[buffer(8)]],
                        device const float *weights [[buffer(9)]],
                        device float2 *rates [[buffer(10)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid/32<p.end1) project_batch(w0,w1,w1,x,y0,y1,y1,p,gid);
    else if (gid/32-p.end1<shape.nv)
        compute_rates((device const float *)x,weights,rates,shape,gid-p.end1*32);
}

// Uniform two-row tile for independent Q/K/V-sized projections. Avoid the
// variable tile loop and keep the reduction order of each output unchanged.
kernel void triple_rows(device const uchar *w0 [[buffer(0)]],
                        device const uchar *w1 [[buffer(1)]],
                        device const uchar *w2 [[buffer(2)]],
                        device const float4 *x [[buffer(3)]],
                        device float *y0 [[buffer(4)]],
                        device float *y1 [[buffer(5)]],
                        device float *y2 [[buffer(6)]],
                        constant RowBatch &p [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    uint g=gid/32,lane=gid%32;
    device const uchar *w=w0+p.a;
    device float *y=y0;
    if (g>=p.end1) { g-=p.end1; w=w2+p.c; y=y2; }
    else if (g>=p.end0) { g-=p.end0; w=w1+p.b; y=y1; }
    w+=2*g*p.stride;
    float2 sum=0;
    for (uint i=lane*8;i<p.cols;i+=256) {
        float4 a=x[i/4],b=x[i/4+1];
        sum.x+=q8_direct8(w,p.cols/32,i,a,b);
        sum.y+=q8_direct8(w+p.stride,p.cols/32,i,a,b);
    }
    float lo=simd_sum(sum.x),hi=simd_sum(sum.y);
    if (!lane) { y[2*g]=lo; y[2*g+1]=hi; }
}

// One row per SIMD group. Two independent, aligned K streams preserve
// the even/odd reduction used by long_rows without a per-stripe branch.
kernel void long_stream(device const uchar *weights [[buffer(0)]],
                        device const float4 *x [[buffer(1)]],
                        device float *y [[buffer(3)]],
                        constant Q8Shape &p [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    uint r=gid/32,lane=gid%32;
    device const uchar *w=weights+p.prefix+r*p.rowBytes;
    float a=0,b=0;
    for (uint i=lane*8;i<p.cols;i+=512) {
        a+=q8_direct8(w,p.cols/32,i,x[i/4],x[i/4+1]);
        b+=q8_direct8(w,p.cols/32,i+256,x[i/4+64],x[i/4+65]);
    }
    float sum=simd_sum(a+b);
    if (!lane) y[r]=sum;
}
)MSL"
