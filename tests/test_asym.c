/* Test driver for the Q3 / Q2A row kernels (tests/test_asym.py): reads a matrix in the engine's format and some
   activation rows, writes the dequantized rows and the dot products (SIMD kernel and plain C reference). */
#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    int hdr[4];   /* type, rows, cols, nt */
    if (!f || fread(hdr, 4, 4, f) != 4) return 2;
    int type = hdr[0], rows = hdr[1], cols = hdr[2], nt = hdr[3], nb = cols / QBLOCK;
    kernels_init();
    size_t rb = qmat_row_bytes(type, cols);
    uint8_t *w = (uint8_t *)malloc(rb * rows);
    float *x = (float *)malloc(sizeof(float) * nt * cols);
    if (fread(w, 1, rb * rows, f) != rb * rows || fread(x, 4, (size_t)nt * cols, f) != (size_t)nt * cols) return 2;
    fclose(f);
    int8_t *xq = (int8_t *)calloc(1, (size_t)nt * cols + 64);
    float *xd = (float *)malloc(sizeof(float) * nt * XD_ROW(nb));
    for (int t = 0; t < nt; t++) quantize_row_q8(x + (size_t)t * cols, xq + (size_t)t * cols, xd + (size_t)t * XD_ROW(nb), cols);
    QMat W = {w, type, rows, cols, rb};
    float *deq = (float *)malloc(sizeof(float) * rows * cols), *a = (float *)malloc(sizeof(float) * rows * nt), *r = (float *)malloc(sizeof(float) * rows * nt);
    for (int i = 0; i < rows; i++) {
        dequant_row(&W, i, deq + (size_t)i * cols);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            int n = nt - t0 < 4 ? nt - t0 : 4;
            float res[4];
            dot_rows(&W, i, n, NULL, 0, xq + (size_t)t0 * cols, xd + (size_t)t0 * XD_ROW(nb), cols, res);
            for (int t = 0; t < n; t++) a[(size_t)i * nt + t0 + t] = res[t];
            dot_asym_reference(w + rb * i, type, cols, n, xq + (size_t)t0 * cols, xd + (size_t)t0 * XD_ROW(nb), res);
            for (int t = 0; t < n; t++) r[(size_t)i * nt + t0 + t] = res[t];
        }
    }
    FILE *o = fopen(argv[2], "wb");
    fwrite(deq, 4, (size_t)rows * cols, o); fwrite(a, 4, (size_t)rows * nt, o); fwrite(r, 4, (size_t)rows * nt, o);
    fprintf(stderr, "kernel: %s\n", kernels_isa());
    fclose(o);
    return 0;
}
