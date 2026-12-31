// Y[t][r] = sum_c W[r][c] * X[t][c]. One workgroup = 4 groups of 32 lanes; a group takes NR output rows, so the
// activation vectors a lane reads serve NR rows. The lanes read the quantized weights 16 bytes at a time (what keeps the
// memory system busy) and the activations as vec4 (xs and the buffer start must be multiples of 4 floats). Up to 8
// input rows (tokens) per workgroup.
// Expert mode (idx != 0): output row s uses expert idx[s] (rows offset by e*rows) and input row s/xdiv.
// Few rows (ks = 1): a workgroup takes NR rows and its four groups split the columns between them, so small matrices
// (router, hyper-connection mixers) still use many lanes.
// Dispatch: x = ceil(rows / (ks ? NR : 4 * NR)), y = ceil(T / 8) (expert mode: T slots).
layout(local_size_x = 128) in;
layout(push_constant) uniform P {
    uvec2 w, sc, x, y, idx, m;
    int type, rows, cols, T, xs, ys, xdiv, ks;
} p;
shared float red[4][NR][8][32];
vec4 i8x4(uint u) {
    int a = int(u);
    return vec4(bitfieldExtract(a, 0, 8), bitfieldExtract(a, 8, 8), bitfieldExtract(a, 16, 8), bitfieldExtract(a, 24, 8));
}
void main() {
    bool ex = p.idx != uvec2(0);
    int lane = int(gl_LocalInvocationID.x) & 31, rg = int(gl_LocalInvocationID.x) >> 5;
    int ks = p.ks, r0 = ks != 0 ? int(gl_WorkGroupID.x) * NR : int(gl_WorkGroupID.x) * (4 * NR) + rg * NR, t0 = int(gl_WorkGroupID.y) * (ex ? 1 : 8);
    int nt = min(ex ? 1 : 8, p.T - t0);
    if (nt <= 0) return;
    bool v0 = r0 < p.rows;
    bool go = v0 && !(ex && I32(p.idx).v[t0] < 0);   // a negative expert number = not here (cache miss): nothing is read, zeros come out
    float acc[NR][8];
    for (int r = 0; r < NR; r++) for (int k = 0; k < 8; k++) acc[r][k] = 0.0;
    F32 X = F32(p.x);
    V4 XV = V4(p.x);
    uint wr[NR];
    for (int r = 0; r < NR; r++) wr[r] = 0u;
    if (go) {
        uint base = ex ? uint(I32(p.idx).v[t0] * p.rows) : 0u;
        for (int r = 0; r < NR; r++) wr[r] = base + uint(min(r0 + r, p.rows - 1));
    }
    int xrow0 = ex ? t0 / p.xdiv : t0;
    uint nb = uint(p.cols) / 32u;
    int g0 = ks != 0 ? rg : 0, gs = ks != 0 ? 4 : 1;   // first lane group / how many groups share a row
    if (go && p.type == 0) {
        F32 W = F32(p.w);
        for (int c = (lane + 32 * g0) * 4; c < p.cols; c += 128 * gs) {
            vec4 wv[NR];
            for (int r = 0; r < NR; r++) {
                uint o = wr[r] * uint(p.cols) + uint(c);
                wv[r] = vec4(W.v[o], W.v[o + 1u], W.v[o + 2u], W.v[o + 3u]);
            }
            for (int i = 0; i < nt; i++) {
                uint xo = uint((xrow0 + i) * p.xs + c);
                vec4 xv = vec4(X.v[xo], X.v[xo + 1u], X.v[xo + 2u], X.v[xo + 3u]);
                for (int r = 0; r < NR; r++) acc[r][i] += dot(wv[r], xv);
            }
        }
    } else if (go && p.type == 1) {
        UV4 W = UV4(p.w); U32 S = U32(p.sc);
        uint rv[NR];
        for (int r = 0; r < NR; r++) rv[r] = wr[r] * uint(p.cols) / 16u;
        for (int i = lane + 32 * g0; i * 16 < p.cols; i += 32 * gs) {
            vec4 w[NR][4]; float d[NR];
            for (int r = 0; r < NR; r++) {
                uvec4 q = W.v[rv[r] + uint(i)];
                d[r] = f16_at(S, wr[r] * nb + uint(i) / 2u);
                w[r][0] = i8x4(q.x); w[r][1] = i8x4(q.y); w[r][2] = i8x4(q.z); w[r][3] = i8x4(q.w);
            }
            for (int k = 0; k < nt; k++) {
                uint xo = (uint((xrow0 + k) * p.xs) >> 2) + uint(i) * 4u;
                vec4 x0 = XV.v[xo], x1 = XV.v[xo + 1u], x2 = XV.v[xo + 2u], x3 = XV.v[xo + 3u];
                for (int r = 0; r < NR; r++) acc[r][k] += d[r] * (dot(w[r][0], x0) + dot(w[r][1], x1) + dot(w[r][2], x2) + dot(w[r][3], x3));
            }
        }
    } else if (go && (p.type == 6 || p.type == 7)) {
#define ADDACC(r, k, v) acc[r][k] += (v)
#include "mm_asym.glsl"
#undef ADDACC
    } else if (go && (p.type == 50 || p.type == 51)) {
#define ADDACC(r, k, v) acc[r][k] += (v)
#include "mm_gguf_body.glsl"
#undef ADDACC
    } else if (go) {
        UV4 W = UV4(p.w); U32 S = U32(p.sc);
        for (int b = lane + 32 * g0; b < int(nb); b += 32 * gs) {   // one 32-weight block = 16 bytes per lane
            vec4 lo[NR][4], hi[NR][4]; float d[NR];   // bytes 4j..4j+3: low nibbles = weights 4j.., high nibbles = weights 16 + 4j..
            for (int r = 0; r < NR; r++) {
                uvec4 q = W.v[wr[r] * nb + uint(b)];
                d[r] = q4_scale_at(S, wr[r] * nb + uint(b), p.type);
                for (int j = 0; j < 4; j++) {
                    uint wd = q[j];
                    if (p.type == 8) { lo[r][j] = iq4_lo(wd); hi[r][j] = iq4_hi(wd); continue; }
                    if (p.type == 9) { lo[r][j] = kf4_lo(wd); hi[r][j] = kf4_hi(wd); continue; }
                    if (p.type == 13) { lo[r][j] = mxfp4_lo(wd); hi[r][j] = mxfp4_hi(wd); continue; }
                    lo[r][j] = vec4(float(wd & 15u), float((wd >> 8) & 15u), float((wd >> 16) & 15u), float((wd >> 24) & 15u)) - 8.0;
                    hi[r][j] = vec4(float((wd >> 4) & 15u), float((wd >> 12) & 15u), float((wd >> 20) & 15u), float((wd >> 28) & 15u)) - 8.0;
                }
            }
            for (int k = 0; k < nt; k++) {
                uint xo = (uint((xrow0 + k) * p.xs) >> 2) + uint(b) * 8u;
                float sa[NR];
                for (int r = 0; r < NR; r++) sa[r] = 0.0;
                for (int j = 0; j < 4; j++) {
                    vec4 xl = XV.v[xo + uint(j)], xh = XV.v[xo + 4u + uint(j)];
                    for (int r = 0; r < NR; r++) sa[r] += dot(lo[r][j], xl) + dot(hi[r][j], xh);
                }
                for (int r = 0; r < NR; r++) acc[r][k] += d[r] * sa[r];
            }
        }
    }
    for (int r = 0; r < NR; r++) for (int i = 0; i < nt; i++) red[rg][r][i][lane] = acc[r][i];
    barrier();
    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) for (int r = 0; r < NR; r++) for (int i = 0; i < nt; i++) red[rg][r][i][lane] += red[rg][r][i][lane + s];
        barrier();
    }
    if (lane < nt && (ks == 0 || rg == 0)) {
        for (int r = 0; r < NR; r++) {
            float y = red[rg][r][lane][0];
            if (ks != 0) for (int g = 1; g < 4; g++) y += red[g][r][lane][0];
            if (r0 + r < p.rows) F32(p.y).v[(t0 + lane) * p.ys + r0 + r] = y;
        }
    }
}
