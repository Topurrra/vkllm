/* Unit tests for the CPU kernels: compares them against plain scalar C.
   x86-64: gcc -O2 -mavx2 -mfma -mf16c -Isrc tests/test_kernels.c src/kernels.c src/kernels_x86.c src/platform.c -lm -lpthread
   ARM64:  aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+dotprod -static -Isrc tests/test_kernels.c src/kernels.c
           src/kernels_arm.c src/platform.c -lm -lpthread   (run with qemu-aarch64 on a PC) */
#include "kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }
static int fails = 0;
static void check(const char *what, double got, double want, double tol) {
    double err = fabs(got - want) / (fabs(want) + 1e-3);
    if (err > tol) { printf("FAIL %s: got %.6f want %.6f\n", what, got, want); fails++; }
}

/* error from rounding to 8 bits: RMS error < 1% of the RMS value, no single error > 4% */
static void check_rms(const char *what, const float *got, const float *want, int n) {
    double r = 0, e = 0, mx = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)got[i] - want[i]);
        r += (double)want[i] * want[i]; e += d * d; if (d > mx) mx = d;
    }
    r = sqrt(r / n); e = sqrt(e / n);
    if (e > 1e-2 * r || mx > 4e-2 * r) { printf("FAIL %s: rms error %.2e, max %.2e, rms value %.2e\n", what, e, mx, r); fails++; }
}

int main(void) {
    kernels_init();
    srand(42);
    /* 67 blocks: 8 whole groups of 8 (stored in the CPU's own order) and 3 after them */
    enum { COLS = 2144, NB = COLS / 32 };
    int cols = COLS, nb = NB;
    /* activation quantization round trip, and the block sums */
    static float x[4][COLS]; static int8_t xq[4 * COLS]; static float xd[4 * 2 * NB];
    for (int t = 0; t < 4; t++) for (int i = 0; i < cols; i++) x[t][i] = frand() * (i % 97 == 0 ? 20 : 1);
    for (int t = 0; t < 4; t++) quantize_row_q8(x[t], xq + t * cols, xd + t * XD_ROW(nb), cols);
    double maxerr = 0;
    int bad_sum = 0;
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < cols; i++) {
            double e = fabs(x[t][i] - xd[t * XD_ROW(nb) + i / 32] * xq[t * cols + xq_pos(cols, i)]); if (e > maxerr) maxerr = e;
        }
        for (int b = 0; b < nb; b++) {
            int sum = 0; for (int j = 0; j < 32; j++) sum += xq[t * cols + xq_pos(cols, b * 32 + j)];
            if (xd[t * XD_ROW(nb) + nb + b] != (float)sum) bad_sum++;
        }
    }
    check("quantize_row_q8 error bound", maxerr < 20.0 / 127 ? 0 : maxerr, 0, 1e-9);
    check("quantize_row_q8 block sums", bad_sum, 0, 1e-9);
    /* Q8 / Q4 / Q2 / IQ4_NL dot products vs scalar on the same quantized numbers */
    static const int types[4] = {WT_Q8, WT_Q4, WT_Q2, WT_IQ4NL};
    for (int ti = 0; ti < 4; ti++) {
        int type = types[ti];
        size_t rb = qmat_row_bytes(type, cols);
        uint8_t *row = malloc(rb);
        uint16_t *sc = (uint16_t *)row;
        for (int b = 0; b < nb; b++) sc[b] = f32_to_f16(frand() * 0.05f);
        for (size_t i = nb * 2; i < rb; i++) row[i] = (uint8_t)(rand() & (type == WT_Q8 ? 0xFF : 0xFF));
        if (type == WT_Q8) for (size_t i = nb * 2; i < rb; i++) if ((int8_t)row[i] == -128) row[i] = 0x81;
        QMat W = {row, type, 1, cols, rb};
        static float w[COLS]; float res[4];
        dequant_row(&W, 0, w);
        for (int nt = 1; nt <= 4; nt++) {
            dot_rows(&W, 0, nt, NULL, 0, xq, xd, cols, res);
            for (int t = 0; t < nt; t++) {
                double ref = 0;
                for (int i = 0; i < cols; i++) ref += (double)w[i] * xd[t * XD_ROW(nb) + i / 32] * xq[t * cols + xq_pos(cols, i)];
                check(type == WT_Q8 ? "dot q8" : type == WT_Q4 ? "dot q4" : type == WT_IQ4NL ? "dot iq4_nl" : "dot q2", res[t], ref, 1e-4);
            }
            if (type == WT_IQ4NL) {   /* and the plain C kernel (what ARM uses) agrees with the vector one */
                float r2[4];
                dot_iq4nl_reference(row, cols, nt, xq, xd, r2);
                for (int t = 0; t < nt; t++) check("dot iq4_nl vs C reference", res[t], r2[t], 1e-4);
            }
        }
        free(row);
    }
    /* Q2 quantization: values -2..1 times the block scale; the largest value is kept */
    {
        float xr[64], back[64]; uint8_t buf[64];
        for (int i = 0; i < 64; i++) xr[i] = frand();
        quantize_row_q2(xr, 64, buf);
        QMat W2 = {buf, WT_Q2, 1, 64, qmat_row_bytes(WT_Q2, 64)};
        dequant_row(&W2, 0, back);
        double e = 0, n2 = 0;
        for (int i = 0; i < 64; i++) { e += (back[i] - xr[i]) * (back[i] - xr[i]); n2 += xr[i] * xr[i]; }
        check("quantize_row_q2 relative error", sqrt(e / n2) < 0.5 ? 0 : sqrt(e / n2), 0, 1e-9);
    }
    /* q2_dot (rough word scores) vs scalar on the same numbers; 64-67 blocks: 0-3 blocks
       after the last whole group of 8 */
    for (int cc = 2048; cc <= 2144; cc += 32) {
        int nbc = cc / 32;
        float *wr = malloc(sizeof(float) * cc), *wd = malloc(sizeof(float) * cc), *xs = malloc(sizeof(float) * 5 * cc);
        int8_t *yq = malloc(5 * cc); float *yd = malloc(sizeof(float) * 5 * XD_ROW(nbc));
        uint8_t *buf = malloc(qmat_row_bytes(WT_Q2, cc));
        for (int i = 0; i < cc; i++) wr[i] = frand() * (i % 41 == 0 ? 5 : 1);
        quantize_row_q2(wr, cc, buf);
        QMat W2 = {buf, WT_Q2, 1, cc, qmat_row_bytes(WT_Q2, cc)};
        dequant_row(&W2, 0, wd);
        for (int t = 0; t < 5; t++) {
            for (int i = 0; i < cc; i++) xs[t * cc + i] = frand();
            quantize_row_q8(xs + t * cc, yq + t * cc, yd + t * XD_ROW(nbc), cc);
        }
        float res[5];
        q2_dot(buf, nbc, 5, yq, yd, cc, res);   /* 5 rows: more than one pass of 4 */
        for (int t = 0; t < 5; t++) {
            double ref = 0;
            for (int i = 0; i < cc; i++) ref += (double)wd[i] * yd[t * XD_ROW(nbc) + i / 32] * yq[t * cc + xq_pos(cc, i)];
            check("q2_dot", res[t], ref, 1e-4);
        }
        float r1;
        dot_rows(&W2, 0, 1, xs, cc, yq, yd, cc, &r1);
        check("dot q2 vs q2_dot", r1, res[0], 1e-4);
        free(wr); free(wd); free(xs); free(yq); free(yd); free(buf);
    }
    /* cols_accum (input skipping) vs scalar: 7 of 40 columns, 1-3 rows, Q8 / Q4 / F32 */
    for (int type = WT_Q8; type <= WT_Q4 + 1; type++) {
        int wt = type == WT_Q4 + 1 ? WT_F32 : type, O = 96, I = 40, n = 7, idx[7] = {1, 4, 5, 13, 22, 30, 39};
        size_t rb = wt == WT_F32 ? sizeof(float) * O : qmat_row_bytes(wt, O);
        uint8_t *buf = malloc(rb * I);
        float *wf = malloc(sizeof(float) * O * I), ref[3 * 96], yv[3 * 96], cc[3 * 7];
        for (int j = 0; j < I; j++) {
            float tmp[96];
            for (int o = 0; o < O; o++) tmp[o] = frand();
            if (wt == WT_F32) memcpy(buf + rb * j, tmp, rb);
            else if (wt == WT_Q8) { int8_t q8[96]; float d8[6]; quantize_row_q8(tmp, q8, d8, O);   /* 3 blocks: plain order */
                for (int b = 0; b < 3; b++) { ((uint16_t *)(buf + rb * j))[b] = f32_to_f16(d8[b]); memcpy(buf + rb * j + 6 + 32 * b, q8 + 32 * b, 32); } }
            else for (int b = 0; b < 3; b++) {   /* Q4: values -8..7 */
                ((uint16_t *)(buf + rb * j))[b] = f32_to_f16(0.1f);
                for (int i = 0; i < 16; i++) buf[rb * j + 6 + 16 * b + i] = (uint8_t)(rand() & 0xFF);
            }
            QMat R = {buf + rb * j, wt, 1, O, rb};
            dequant_row(&R, 0, wf + O * j);
        }
        QMat W = {buf, wt, I, O, rb};
        for (int nt = 1; nt <= 3; nt++) {
            for (int i = 0; i < nt * n; i++) cc[i] = i % 5 == 3 ? 0 : frand();
            for (int i = 0; i < nt * O; i++) yv[i] = ref[i] = frand();
            for (int t = 0; t < nt; t++) for (int i = 0; i < n; i++) for (int o = 0; o < O; o++) ref[t * O + o] += cc[t * n + i] * wf[O * idx[i] + o];
            cols_accum(&W, idx, n, cc, n, nt, yv, O, 0, 1);
            cols_accum(&W, idx, n, cc, n, nt, yv, O, 1, 3);
            if (wt == WT_Q4) check_rms("cols q4", yv, ref, nt * O);   /* x86 rounds the coefficients to 8 bits */
            else
                for (int i = 0; i < nt * O; i++) check(wt == WT_F32 ? "cols f32" : "cols q8", yv[i], ref[i], 1e-4);
        }
        free(buf); free(wf);
    }
    /* cols_accum, a big case: 300 of 700 columns, 2080 outputs (more than one chunk), 1-5 rows */
    for (int wt = WT_Q8; wt <= WT_Q4; wt++) {
        int O = 2080, I = 700, n = 0, nb = O / 32;
        size_t rb = qmat_row_bytes(wt, O);
        uint8_t *buf = malloc(rb * I);
        int *idx = malloc(sizeof(int) * I);
        float *cc = malloc(sizeof(float) * 5 * I), *yv = malloc(sizeof(float) * 5 * O), *ref = malloc(sizeof(float) * 5 * O), *wf = malloc(sizeof(float) * O);
        for (int j = 0; j < I; j++) {
            for (int b = 0; b < nb; b++) ((uint16_t *)(buf + rb * j))[b] = f32_to_f16(0.02f + 0.1f * (float)(rand() % 100) / 100);
            for (size_t i = 0; i < (size_t)nb * (wt == WT_Q4 ? 16 : 32); i++) buf[rb * j + nb * 2 + i] = (uint8_t)(rand() & 0xFF);
            if (rand() % 7 < 3) idx[n++] = j;
        }
        QMat W = {buf, wt, I, O, rb};
        for (int nt = 1; nt <= 5; nt++) {
            for (int i = 0; i < nt * I; i++) cc[i] = frand();
            for (int i = 0; i < nt * O; i++) yv[i] = ref[i] = frand();
            for (int i = 0; i < n; i++) {
                dequant_row(&W, idx[i], wf);
                for (int t = 0; t < nt; t++) for (int o = 0; o < O; o++) ref[t * O + o] += cc[t * I + i] * wf[o];
            }
            cols_accum(&W, idx, n, cc, I, nt, yv, O, 0, nb);
            if (wt == WT_Q4) check_rms("cols q4 big", yv, ref, nt * O);
            else {
                double r = 0, e = 0;
                for (int i = 0; i < nt * O; i++) { r += (double)ref[i] * ref[i]; e += ((double)yv[i] - ref[i]) * (yv[i] - ref[i]); }
                if (e > 1e-10 * r) { printf("FAIL cols q8 big: rms error %.2e of %.2e\n", sqrt(e / (nt * O)), sqrt(r / (nt * O))); fails++; }
            }
        }
        free(buf); free(idx); free(cc); free(yv); free(ref); free(wf);
    }
    /* gated delta rule step vs scalar */
    int dk = 128, dv = 128;
    float *S = malloc(4 * dk * dv), *S2 = malloc(4 * dk * dv), q[128], k[128], v[128], o[128], o2[128];
    for (int i = 0; i < dk * dv; i++) S[i] = S2[i] = frand();
    for (int i = 0; i < 128; i++) { q[i] = frand(); k[i] = frand() * 0.1f; v[i] = frand(); }
    float decay = 0.9f, beta = 0.7f;
    gated_delta_step(S, q, k, v, decay, beta, o, dk, dv);
    for (int j = 0; j < dv; j++) {
        double kv = 0; for (int i = 0; i < dk; i++) kv += decay * S2[i * dv + j] * k[i];
        double delta = beta * (v[j] - kv), out = 0;
        for (int i = 0; i < dk; i++) { S2[i * dv + j] = decay * S2[i * dv + j] + k[i] * delta; out += S2[i * dv + j] * q[i]; }
        o2[j] = (float)out;
    }
    for (int j = 0; j < dv; j++) check("gated_delta_step out", o[j], o2[j], 1e-4);
    for (int i = 0; i < dk * dv; i++) check("gated_delta_step state", S[i], S2[i], 1e-4);
    /* fp16 helpers */
    uint16_t h[128]; float y[128] = {0}, y2[128] = {0};
    store_f16(h, v, 128);
    { double r = 0; for (int i = 0; i < 128; i++) r += (double)q[i] * f16_to_f32(h[i]);   /* vs the fp16 values */
      check("dot_f32_f16", dot_f32_f16(q, h, 128), r, 1e-4); }
    float vh[128]; for (int i = 0; i < 128; i++) vh[i] = f16_to_f32(h[i]);
    axpy_f16(y, 0.5f, h, 128); axpy_f32(y2, 0.5f, vh, 128);
    for (int i = 0; i < 128; i++) check("axpy_f16", y[i], y2[i], 1e-5);
    /* blocked float dot products (vision encoder) */
    {
        static float A[4][203], X[3][203], out4[4], out43[3 * 5];
        for (int r = 0; r < 4; r++) for (int i = 0; i < 203; i++) A[r][i] = frand();
        for (int t = 0; t < 3; t++) for (int i = 0; i < 203; i++) X[t][i] = frand();
        dot4_f32(A[0], 203, X[0], 203, out4);
        dot4x3_f32(A[0], 203, X[0], 203, 203, out43, 5);
        for (int r = 0; r < 4; r++) {
            double ref0 = 0;
            for (int i = 0; i < 203; i++) ref0 += (double)A[r][i] * X[0][i];
            check("dot4_f32", out4[r], ref0, 1e-4);
            for (int t = 0; t < 3; t++) {
                double ref = 0;
                for (int i = 0; i < 203; i++) ref += (double)A[r][i] * X[t][i];
                check("dot4x3_f32", out43[t * 5 + r], ref, 1e-4);
            }
        }
    }
    /* key / value cache rows: round trip, and dot / axpy against the exact result on the rounded row */
    for (int type = KV_Q8; type <= KV_Q4; type++)
        for (int hd = 64; hd <= 512; hd *= 2) {
            uint8_t row[2048] __attribute__((aligned(16)));
            float v[512], q[512], rt[512], y[512], y2[512];
            for (int i = 0; i < hd; i++) { v[i] = frand() * (1.0f + 4.0f * (i / 32 % 3)) + (type == KV_Q4 ? 0.7f : 0.0f); q[i] = frand(); }
            kv_store(type, row, v, hd);
            if (kv_row_bytes(type, hd) != (type == KV_Q8 ? hd / 32 * 2 + hd : hd / 32 * 4 + hd / 2)) { printf("FAIL kv_row_bytes\n"); fails++; }
            float zero[512] = {0}; memcpy(y, zero, sizeof y);
            kv_axpy(type, y, 1.0f, row, hd);          /* y = the row as read back */
            memcpy(rt, y, sizeof rt);
            double e = 0, r = 0, ex = 0;
            for (int i = 0; i < hd; i++) { e += (double)(rt[i] - v[i]) * (rt[i] - v[i]); r += (double)v[i] * v[i]; ex += q[i] * rt[i]; }
            double rel = sqrt(e / r), lim = type == KV_Q8 ? 0.01 : 0.12;
            if (rel > lim) { printf("FAIL kv round trip type %d hd %d: relative error %.4f\n", type, hd, rel); fails++; }
            check(type == KV_Q8 ? "kv_dot q8" : "kv_dot q4", kv_dot(type, q, row, hd), ex, 1e-4);
            for (int i = 0; i < hd; i++) y2[i] = 0.5f * rt[i] + 0.25f;
            for (int i = 0; i < hd; i++) y[i] = 0.25f;
            kv_axpy(type, y, 0.5f, row, hd);
            for (int i = 0; i < hd; i++) check("kv_axpy", y[i], y2[i], 1e-4);
        }
    if (fails) printf("%d kernel checks FAILED (%s)\n", fails, kernels_isa());
    else printf("all kernel checks passed (%s)\n", kernels_isa());
    return fails != 0;
}
