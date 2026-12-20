#if KDECODE_SUBGROUP32
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#include "common.glsl"
#include "mm_gguf.glsl"

#ifndef KDECODE_GATE
// Dense single-token projection. Four logical 32-lane groups each compute
// two output rows and reuse the input loads. Keep the GGUF byte layout.
// Dispatch ceil(rows / 8) groups with T=1 and idx=0.
layout(local_size_x = 128) in;
layout(push_constant) uniform P {
    uvec2 w, sc, x, y, idx, m;
    int type, rows, cols, T, xs, ys, xdiv, quant;
} p;

#if !KDECODE_SUBGROUP32
shared vec2 partial[128];
#endif
#endif

struct Activation {
    vec4 x;
    ivec4 q;
    float d;
};

Activation activation(vec4 x, bool quantize) {
    Activation a = Activation(x, ivec4(0), 0.0);
    if (quantize && !any(isnan(x)) && !any(isinf(x))) {
        vec4 ax = abs(x);
        float mx = max(max(ax.x, ax.y), max(ax.z, ax.w));
        float d = mx / 127.0;
        if (d > 0.0) {
            a.q = ivec4(clamp(roundEven((x / mx) * 127.0), -127.0, 127.0));
            a.d = d;
        }
    }
    return a;
}

float eval4(vec4 codes, float scale, float bias, Activation a) {
    if (a.d == 0.0) return dot(scale * codes - bias, a.x);
    ivec4 products = ivec4(codes) * a.q;
    int dotq = products.x + products.y + products.z + products.w;
    int sumq = a.q.x + a.q.y + a.q.z + a.q.w;
    return a.d * (scale * float(dotq) - bias * float(sumq));
}

vec2 q4_scales(U32 w, uint block, uint group) {
    uint s = block + 4u;
    uint scale = k_byte(w, s + group);
    uint min_scale = k_byte(w, s + group + 4u);
    if (group >= 4u) {
        uint packed = min_scale;
        min_scale = (packed >> 4u) | ((scale >> 6u) << 4u);
        scale = (packed & 15u) | ((k_byte(w, s + group - 4u) >> 6u) << 4u);
    }
    vec2 dm = unpackHalf2x16(w.v[block >> 2u]);
    return dm * vec2(scale & 63u, min_scale & 63u);
}

float q4_pair(U32 w, uint block, uint lane, Activation a, Activation b) {
    uint pair = lane >> 3u;
    uint word = w.v[(block + 16u) / 4u + lane];
    vec2 lo = q4_scales(w, block, 2u * pair);
    vec2 hi = q4_scales(w, block, 2u * pair + 1u);
    return eval4(k_codes(word, 0u, 15u), lo.x, lo.y, a)
         + eval4(k_codes(word, 4u, 15u), hi.x, hi.y, b);
}

#ifndef KDECODE_GATE
float q6_pair(U32 w, uint block, uint lane, Activation a, Activation b) {
    uint group = lane / 4u, within = (lane & 3u) * 8u;
    uint half_off = 32u * (group / 4u);
    uint low_off = block + 2u * half_off + 32u * (group & 1u) + within;
    uint high_off = block + 128u + half_off + within;
    uint si = block + 192u + 2u * group + within / 16u;
    int scale = bitfieldExtract(int(w.v[si >> 2u]), int(si & 3u) * 8, 8);
    float d = f16_at(w, (block + 208u) / 2u) * float(scale);
    uint ls = 4u * ((group / 2u) & 1u), hs = 2u * (group & 3u);
    vec4 lo0 = k_codes(k_word(w, low_off), ls, 15u);
    vec4 hi0 = k_codes(k_word(w, high_off), hs, 3u);
    vec4 lo1 = k_codes(k_word(w, low_off + 4u), ls, 15u);
    vec4 hi1 = k_codes(k_word(w, high_off + 4u), hs, 3u);
    return eval4(lo0 + 16.0 * hi0 - 32.0, d, 0.0, a)
         + eval4(lo1 + 16.0 * hi1 - 32.0, d, 0.0, b);
}
void main() {
    uint local = gl_LocalInvocationIndex;
#if KDECODE_SUBGROUP32
    uint lane = gl_SubgroupInvocationID, row_group = gl_SubgroupID;
#else
    uint lane = local & 31u, row_group = local >> 5u;
#endif
    uint row = gl_WorkGroupID.x * 8u + row_group * 2u;
    uint rows = uint(p.rows);
    vec2 sum = vec2(0.0);
    if (row < rows) {
        U32 w = U32(p.w);
        V4 x = V4(p.x);
        bool q4 = p.type == 50;
        uint bytes = q4 ? 144u : 210u;
        uint blocks = uint(p.cols) / 256u;
        uint aidx = q4 ? (lane / 8u) * 16u + (lane & 7u) : lane * 2u;
        uint bidx = aidx + (q4 ? 8u : 1u);
        uint block = row * blocks * bytes;
        uint stride = blocks * bytes;
        bool second = row + 1u < rows;
        for (uint i = 0u; i < blocks; ++i) {
            Activation a = activation(x.v[i * 64u + aidx], p.quant != 0);
            Activation b = activation(x.v[i * 64u + bidx], p.quant != 0);
            if (q4) {
                sum.x += q4_pair(w, block, lane, a, b);
                if (second) sum.y += q4_pair(w, block + stride, lane, a, b);
            } else {
                sum.x += q6_pair(w, block, lane, a, b);
                if (second) sum.y += q6_pair(w, block + stride, lane, a, b);
            }
            block += bytes;
        }
    }

#if KDECODE_SUBGROUP32
    sum = subgroupAdd(sum);
#else
    partial[local] = sum;
    barrier();
    for (uint k = 16u; k > 0u; k >>= 1u) {
        if (lane < k) partial[local] += partial[local + k];
        barrier();
    }
    sum = partial[local];
#endif
    if (lane == 0u && row < rows) {
        F32(p.y).v[row] = sum.x;
        if (row + 1u < rows) F32(p.y).v[row + 1u] = sum.y;
    }
}
#endif
