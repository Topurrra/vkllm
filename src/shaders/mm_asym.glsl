// Q3 / Q2A rows (type 6 / 7 = WT_Q3 / WT_Q2A), included inside main() of mm.comp and mm4.comp. Needs: NR, wr[NR] (rows' numbers), nt, xrow0, lane,
// g0, gs, nb, XV, p, and ADDACC(r, k, v) (acc[r][k] += v). Layout (see src/kernels.h): per row [f16 dsc, f16 dmn][u8 sc8 x nb] in
// the sc buffer, [u8 mn8 x nb] in the m buffer, groups of 8 blocks (24 / 16 uints) in the w buffer. A lane takes one block: uint k of
// the group's two low planes (+ the high plane for Q3) holds, for byte s, the weights 16h + 4i + s of block k (i = 0..3, bits 2i..).
{
    U32 SC = U32(p.sc), MN = U32(p.m), DT = U32(p.w);
    const bool q3 = p.type == 6;
    const uint G = q3 ? 24u : 16u, ng = nb / 8u;
    for (int b = lane + 32 * g0; b < int(nb); b += 32 * gs) {
        uint gk = uint(b) >> 3, k = uint(b) & 7u;
        float dd[NR], mm_[NR]; uint lo0[NR], lo1[NR], hi[NR];
        for (int r = 0; r < NR; r++) {
            uint rec = wr[r] * (4u + nb);
            vec2 hd = unpackHalf2x16(SC.v[rec >> 2]);
            uint sb = rec + 4u + uint(b);
            float s8 = float((SC.v[sb >> 2] >> ((sb & 3u) * 8u)) & 255u);
            uint mb = wr[r] * nb + uint(b);
            float m8 = float((MN.v[mb >> 2] >> ((mb & 3u) * 8u)) & 255u);
            dd[r] = hd.x * s8; mm_[r] = hd.y * m8;
            uint base = wr[r] * ng * G + gk * G;
            lo0[r] = DT.v[base + k]; lo1[r] = DT.v[base + 8u + k]; hi[r] = q3 ? DT.v[base + 16u + k] : 0u;
        }
        for (int t = 0; t < nt; t++) {
            uint xo = (uint((xrow0 + t) * p.xs) >> 2) + uint(b) * 8u;
            float sq[NR], sx = 0.0;
            for (int r = 0; r < NR; r++) sq[r] = 0.0;
            for (int h = 0; h < 2; h++) {
                for (int i = 0; i < 4; i++) {
                    vec4 x = XV.v[xo + uint(4 * h + i)];
                    sx += x.x + x.y + x.z + x.w;
                    for (int r = 0; r < NR; r++) {
                        uint cd = (((h == 0 ? lo0[r] : lo1[r]) >> uint(2 * i)) & 0x03030303u) | (((hi[r] >> uint(2 * i + h)) & 0x01010101u) << 2);
                        sq[r] += dot(vec4(float(cd & 255u), float((cd >> 8) & 255u), float((cd >> 16) & 255u), float(cd >> 24)), x);
                    }
                }
            }
            for (int r = 0; r < NR; r++) ADDACC(r, t, dd[r] * sq[r] - mm_[r] * sx);
        }
    }
}
