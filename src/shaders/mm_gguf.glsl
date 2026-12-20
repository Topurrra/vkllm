// GGUF K-quant blocks in the checkpoint byte layout. No expanded weight rows.
// WT_GG_Q4_K = 50 (144 bytes) and WT_GG_Q6_K = 51 (210 bytes) in kernels.h.
uint k_byte(U32 w, uint off) {
    return (w.v[off >> 2u] >> (8u * (off & 3u))) & 255u;
}

uint k_word(U32 w, uint off) {
    uint shift = 8u * (off & 3u), pos = off >> 2u;
    uint lo = w.v[pos];
    if (shift == 0u) return lo;
    return (lo >> shift) | (w.v[pos + 1u] << (32u - shift));
}

vec4 k_codes(uint word, uint shift, uint mask) {
    uvec4 shifts = uvec4(0, 8, 16, 24) + shift;
    return vec4((uvec4(word) >> shifts) & mask);
}

vec4 k_weights(U32 w, uint block, uint col, bool q4) {
    uint group = col / 32u, lane = col % 32u;
    if (q4) {
        uint s = block + 4u;
        uint scale = k_byte(w, s + group), min_scale = k_byte(w, s + group + 4u);
        if (group < 4u) {
            scale &= 63u;
            min_scale &= 63u;
        } else {
            uint high = min_scale;
            min_scale = (high >> 4u) | ((scale >> 6u) << 4u);
            scale = (high & 15u) | ((k_byte(w, s + group - 4u) >> 6u) << 4u);
        }
        vec2 dm = unpackHalf2x16(w.v[block >> 2u]);
        uint q = w.v[(block + 16u + 32u * (group / 2u) + lane) >> 2u];
        return (dm.x * float(scale)) * k_codes(q, 4u * (group & 1u), 15u) - dm.y * float(min_scale);
    }
    uint half_off = 32u * (group / 4u);
    uint ql = k_word(w, block + 2u * half_off + 32u * (group & 1u) + lane);
    uint qh = k_word(w, block + 128u + half_off + lane);
    uint si = block + 192u + 2u * group + lane / 16u;
    int scale = bitfieldExtract(int(w.v[si >> 2u]), int(si & 3u) * 8, 8);
    float d = f16_at(w, (block + 208u) / 2u);
    vec4 lo = k_codes(ql, 4u * ((group / 2u) & 1u), 15u);
    vec4 hi = k_codes(qh, 2u * (group & 3u), 3u);
    return (d * float(scale)) * (lo + 16.0 * hi - 32.0);
}
