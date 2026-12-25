R"MSL(
#include <metal_simdgroup_matrix>
// Four SIMD groups share a 16-token by 16-row tile. Dequantize a stripe
// once, transpose weights into shared storage, then reuse for every token.
#ifdef VKLLM_PADDED
#define VK_ROWS 32
#define VK_XP 36
#define VK_WP 20
kernel void prompt_padded(
#elif defined(VKLLM_PROMPT32)
#define VK_ROWS 32
kernel void prompt_wide(
#else
#define VK_ROWS 16
kernel void prompt_mma(
#endif
                       device const uchar *weights [[buffer(0)]],
                       device const uchar *input [[buffer(1)]],
                       device const float *scales [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant Q8Shape &p [[buffer(4)]],
                       device const uchar *second [[buffer(5)]],
                       constant uint &tokens [[buffer(6)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
#ifndef VK_XP
#define VK_XP 32
#define VK_WP 16
#endif
    threadgroup float xs[VK_ROWS*VK_XP],ws[32*VK_WP],us[32*VK_WP];
    uint i=tid/8,j=(tid%8)*4,t=tile.y*VK_ROWS+i,n=p.cols/32;
    bool twin=(p.paired&8u)!=0,residual=(p.paired&4u)!=0;
    uint first=tile.x*(twin?32:16);
    uint row=min(first+i%16,p.rows-1)*p.rowBytes;
    device const uchar *w=weights+p.prefix+row;
    device const uchar *u=twin?w+16*p.rowBytes:second+p.secondPrefix+row;
    bool fused=(p.paired&2u)!=0,fp=(p.paired&1u)!=0;
    bool both=twin || fused;
    simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 up=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k=0;k<n;k++) {
        uint col=k*32+j;
        float4 xv=0;
        if (t<tokens) {
            uint at=t*p.cols+col;
            if (fp) xv=((device const float4 *)input)[at/4];
            else xv=float4(((device const char4 *)input)[at/4])*scales[t*2*n+k];
        }
        for (uint z=0;z<4;z++) xs[i*VK_XP+j+z]=xv[z];
        if (i<16) {
            float4 wv=unpack_four(w,n,col);
            float4 uv=0;
            if (both) uv=unpack_four(u,n,col);
            for (uint z=0;z<4;z++) {
                ws[(j+z)*VK_WP+i]=wv[z];
                if (both) us[(j+z)*VK_WP+i]=uv[z];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l=0;l<32;l+=8) {
            simdgroup_float8x8 a,b;
            simdgroup_load(a,xs+(sg/2)*8*VK_XP+l,VK_XP);
            simdgroup_load(b,ws+l*VK_WP+(sg%2)*8,VK_WP);
            simdgroup_multiply_accumulate(acc,a,b,acc);
            if (both) {
                simdgroup_load(b,us+l*VK_WP+(sg%2)*8,VK_WP);
                simdgroup_multiply_accumulate(up,a,b,up);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint off=(sg/2)*128+(sg%2)*8;
    simdgroup_store(acc,xs+off,16);
    if (both) simdgroup_store(up,us+off,16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint z=tid;z<VK_ROWS*16;z+=VK_ROWS*8) {
        uint token=tile.y*VK_ROWS+z/16,dst=first+z%16;
        if (token<tokens && dst<p.rows) {
            uint at=token*p.rows+dst;
            float v=fused?gate_silu(xs[z])*us[z]:xs[z];
            out[at]=residual?out[at]+v:v;
            if (twin) out[at+16]=residual?out[at+16]+us[z]:us[z];
        }
    }
}
#undef VK_XP
#undef VK_WP
#undef VK_ROWS
)MSL"
