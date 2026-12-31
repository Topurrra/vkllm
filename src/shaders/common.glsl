// Shared definitions for the vkllm compute shaders. Buffers are reached through
// 64-bit GPU addresses (passed as uvec2 in push constants), so no descriptor sets are needed.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x / (1.0 + exp(-x)); }
float softplus(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }

// one value of a weight matrix row as stored on the GPU:
// type 0 = f32 (data = floats), 1 = q8 (data = int8 rows, scales = f16 per 32),
// 2 = q4 (data = 16 bytes per 32 weights: low nibble = j, high nibble = j+16, value+8)
float f16_at(U32 s, uint i) { vec2 v = unpackHalf2x16(s.v[i >> 1]); return (i & 1u) != 0u ? v.y : v.x; }

// IQ4_NL (type 8, laid out like q4): a nibble n is an index into 16 signed int8 values (llama.cpp's kvalues_iq4nl), weight = scale * value
const uint IQ4W[4] = uint[4](0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
float iq4nl(uint n) { return float(bitfieldExtract(int(IQ4W[n >> 2]), int(n & 3u) * 8, 8)); }
vec4 iq4_lo(uint wd) { return vec4(iq4nl(wd & 15u), iq4nl((wd >> 8) & 15u), iq4nl((wd >> 16) & 15u), iq4nl((wd >> 24) & 15u)); }
vec4 iq4_hi(uint wd) { return vec4(iq4nl((wd >> 4) & 15u), iq4nl((wd >> 12) & 15u), iq4nl((wd >> 20) & 15u), iq4nl((wd >> 28) & 15u)); }

// KF4 (type 9, laid out like q4): 16 signed int8 levels {-127,-96,-75,-58,-43,-30,-18,-6,6,18,30,43,58,75,96,127}
const uint KF4W[4] = uint[4](0xC6B5A081u, 0xFAEEE2D5u, 0x2B1E1206u, 0x7F604B3Au);
float kf4(uint n) { return float(bitfieldExtract(int(KF4W[n >> 2]), int(n & 3u) * 8, 8)); }
vec4 kf4_lo(uint wd) { return vec4(kf4(wd & 15u), kf4((wd >> 8) & 15u), kf4((wd >> 16) & 15u), kf4((wd >> 24) & 15u)); }
vec4 kf4_hi(uint wd) { return vec4(kf4((wd >> 4) & 15u), kf4((wd >> 12) & 15u), kf4((wd >> 20) & 15u), kf4((wd >> 28) & 15u)); }

// MXFP4 (type 13, P3.2): 1-byte UE8M0 scale + 16-byte E2M1 nibbles per 32 weights
const float E2M1_W[16] = float[16](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0);
float ue8m0_at(U32 s, uint i) {
    uint u = bitfieldExtract(s.v[i >> 2], int(i & 3u) * 8, 8);
    if (u == 255u) return 0.0;
    if (u == 0u) return exp2(-127.0);
    return uintBitsToFloat(u << 23);
}
vec4 mxfp4_lo(uint wd) { return vec4(E2M1_W[wd & 15u], E2M1_W[(wd >> 8) & 15u], E2M1_W[(wd >> 16) & 15u], E2M1_W[(wd >> 24) & 15u]); }
vec4 mxfp4_hi(uint wd) { return vec4(E2M1_W[(wd >> 4) & 15u], E2M1_W[(wd >> 12) & 15u], E2M1_W[(wd >> 20) & 15u], E2M1_W[(wd >> 28) & 15u]); }
float q4_scale_at(U32 s, uint i, int t) { return t == 13 ? ue8m0_at(s, i) : f16_at(s, i); }

// RoPE angle for frequency i at multimodal position p3 (interleaved sections)
int rope_pos(ivec3 p3, int i, int sh, int sw) {
    if (i % 3 == 1 && i < 3 * sh) return p3.y;
    if (i % 3 == 2 && i < 3 * sw) return p3.z;
    return p3.x;
}
