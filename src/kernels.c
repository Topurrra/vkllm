/* Kernels shared by all CPUs. The speed-critical ones are in kernels_x86.c (AVX2)
   and kernels_arm.c (NEON, for ARM64 / Snapdragon). */
#include "kernels.h"
#include "core/public/exl3_trellis.h"
#include "core/public/hadamard.h"
#include "platform.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__) && !defined(_M_ARM64)
#error "vkllm supports x86-64 (AVX2) and ARM64 CPUs"
#endif

/* The repacked layouts in weight_layout.h store one 8-block group for
   four rows per cell. kq_dot_rp4 streams these cells without transposing. */

/* implemented per CPU type */
/* mode: 0 = Q8, 1 = Q4, 2 = Q2 */
void kq_dot_quant(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode);
/* x86 and ARM64 SDOT decode: four weight rows row, row + row_bytes... at once. mode: 0 = Q8, 1 = Q4, 5 = IQ4_NL, 6 = KF4;
   res[i * nt + t] = dot(weight row i, activation row t). */
void kq_dot_quant4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode);
/* x86 only: the 4-row version of the Q3 / Q2A row kernel, same shapes as kq_dot_quant4 (mode 3 = Q3, 4 = Q2A). */
void kq_dot_asym4(const uint8_t *row, size_t row_bytes, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode);
/* x86 only: the repacked 4-row blocks (Task 4.7.1): one contiguous pointer, no row stride.
   mode: 7 = RP_Q8, 8 = RP_Q4, 9 = RP_KF4; res[i * nt + t] = dot(row i, x_t). */
void kq_dot_rp4(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res, int mode);
void kq_cols_accum(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1, int mode);

float g_f16_table[65536];

static float half_to_float_slow(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else { /* subnormal */
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400));
            man &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4);
    return f;
}

void kernels_init_isa(void);   /* per CPU type: picks the kernel version */
void kernels_init(void) {
    for (int i = 0; i < 65536; i++) g_f16_table[i] = half_to_float_slow((uint16_t)i);
    kernels_init_isa();
}

const int8_t IQ4NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
/* KF4: QEngine's 16 levels (fp16(8 x m) / 8 of magnitudes 0.046, 0.1396, 0.2374, 0.3423, 0.458, 0.5914, 0.7577, 1.0,
   mirrored), x 127 like IQ4_NL's table: value = scale * KF4_VALUES[idx]. */
const int8_t KF4_VALUES[16] = {-127, -96, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 96, 127};

size_t qmat_row_bytes(int type, int cols) {
    return weight_row_bytes(type,cols);
}

/* weight code (0..7 / 0..3) j of block b of a Q3 / Q2A row */
static int asym_code(const uint8_t *q, int type, int b, int j) {
    int G = type == WT_Q3 ? 96 : 64, v = 2 * ((j >> 2) & 3) + (j >> 4), pos = 4 * (b & 7) + (j & 3);
    const uint8_t *g = q + (size_t)(b >> 3) * G;
    int c = (g[(v & 1) * 32 + pos] >> (2 * (v >> 1))) & 3;
    if (type == WT_Q3) c |= ((g[64 + pos] >> v) & 1) << 2;
    return c;
}
/* plain C version of the Q3 / Q2A row kernel: the reference for the tests, and the ARM version */
static void dot_asym_ref(const uint8_t *row, int type, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    float dsc = f16_to_f32(((const uint16_t *)row)[0]), dmn = f16_to_f32(((const uint16_t *)row)[1]);
    const uint8_t *sc8 = row + 4, *mn8 = row + 4 + nb, *q = row + 4 + 2 * nb;
    for (int t = 0; t < nt; t++) {
        float acc = 0;
        for (int b = 0; b < nb; b++) {
            int s = 0;
            for (int j = 0; j < QBLOCK; j++) s += asym_code(q, type, b, j) * (int)xq[(size_t)t * cols + xq_pos(cols, b * QBLOCK + j)];
            float xs = xd[(size_t)t * XD_ROW(nb) + nb + b], xdb = xd[(size_t)t * XD_ROW(nb) + b];
            acc += xdb * (dsc * sc8[b] * (float)s - dmn * mn8[b] * xs);
        }
        res[t] = acc;
    }
}

void dot_asym_reference(const uint8_t *row, int type, int cols, int nt, const int8_t *xq, const float *xd, float *res) {
    dot_asym_ref(row, type, cols / QBLOCK, nt, xq, xd, cols, res);
}

/* plain C version of the IQ4_NL row kernel: the reference for the tests, and the ARM version */
static void dot_iq4nl_ref(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    for (int t = 0; t < nt; t++) {
        float acc = 0;
        for (int b = 0; b < nb; b++) {
            int s = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t v = q[b * 16 + j];
                s += IQ4NL_VALUES[v & 15] * (int)xq[(size_t)t * cols + xq_pos(cols, b * QBLOCK + j)];
                s += IQ4NL_VALUES[v >> 4] * (int)xq[(size_t)t * cols + xq_pos(cols, b * QBLOCK + j + 16)];
            }
            acc += f16_to_f32(sc[b]) * xd[(size_t)t * XD_ROW(nb) + b] * (float)s;
        }
        res[t] = acc;
    }
}
void dot_iq4nl_reference(const uint8_t *row, int cols, int nt, const int8_t *xq, const float *xd, float *res) {
    dot_iq4nl_ref(row, cols / QBLOCK, nt, xq, xd, cols, res);
}

/* plain C version of the KF4 row kernel: dot_iq4nl_ref with the KF4 levels (the reference for the tests, and the ARM version) */
static void dot_kf4_ref(const uint8_t *row, int nb, int nt, const int8_t *xq, const float *xd, int cols, float *res) {
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    for (int t = 0; t < nt; t++) {
        float acc = 0;
        for (int b = 0; b < nb; b++) {
            int s = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t v = q[b * 16 + j];
                s += KF4_VALUES[v & 15] * (int)xq[(size_t)t * cols + xq_pos(cols, b * QBLOCK + j)];
                s += KF4_VALUES[v >> 4] * (int)xq[(size_t)t * cols + xq_pos(cols, b * QBLOCK + j + 16)];
            }
            acc += f16_to_f32(sc[b]) * xd[(size_t)t * XD_ROW(nb) + b] * (float)s;
        }
        res[t] = acc;
    }
}
void dot_kf4_reference(const uint8_t *row, int cols, int nt, const int8_t *xq, const float *xd, float *res) {
    dot_kf4_ref(row, cols / QBLOCK, nt, xq, xd, cols, res);
}

/* Direct GGUF only. Each little-endian superblock stays in its original
   mapping. Decode groups of eight in logical column order. For projections
   the decoded vector feeds every token immediately, with no expanded row. */
static float k_half(const uint8_t *p) {
    uint16_t bits;
    memcpy(&bits,p,sizeof bits);
    return f16_to_f32(bits);
}
static void k_row(int type, const uint8_t *p, int cols, const float *x, int stride,
                  int nt, float *res, float *out) {
    const int q4=type==WT_GG_Q4_K;
#if defined(__x86_64__) || defined(_M_X64)
    __m256 acc[4];
    for (int t=0;t<nt;t++) acc[t]=_mm256_setzero_ps();
#else
    for (int t=0;t<nt;t++) res[t]=0;
#endif
    for (int b=0;b<cols;b+=256,p+=q4?144:210) {
        float d=k_half(p+(q4?0:208)), dm=q4?k_half(p+2):0;
        for (int g=0;g<8;g++) {
            const uint8_t *lo, *hi=NULL;
            float gain[2],bias=0;
            int shift;
            if (q4) {
                const uint8_t *sc=p+4;
                int s=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
                int m=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
                gain[0]=gain[1]=d*s;
                bias=dm*m;
                lo=p+16+32*(g/2);
                shift=4*(g&1);
            } else {
                lo=p+64*(g/4)+32*(g&1);
                hi=p+128+32*(g/4);
                shift=4*((g>>1)&1);
                for (int i=0;i<2;i++) {
                    int s=p[192+2*g+i];
                    gain[i]=d*(s>=128?s-256:s);
                }
            }
            for (int j=0;j<32;j+=8) {
                int at=b+32*g+j;
#if defined(__x86_64__) || defined(_M_X64)
                __m128i a=_mm_loadl_epi64((const __m128i *)(lo+j));
                __m128i code=_mm_and_si128(shift?_mm_srli_epi16(a,4):a,_mm_set1_epi8(15));
                if (!q4) {
                    __m128i h=_mm_loadl_epi64((const __m128i *)(hi+j));
                    h=_mm_srl_epi16(h,_mm_cvtsi32_si128(2*(g&3)));
                    h=_mm_slli_epi16(_mm_and_si128(h,_mm_set1_epi8(3)),4);
                    code=_mm_sub_epi8(_mm_or_si128(code,h),_mm_set1_epi8(32));
                }
                __m256 v=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(code));
                v=_mm256_mul_ps(v,_mm256_set1_ps(gain[j/16]));
                if (q4) v=_mm256_sub_ps(v,_mm256_set1_ps(bias));
                if (out) _mm256_storeu_ps(out+at,v);
                for (int t=0;t<nt;t++) {
                    const float *a0=x+(size_t)t*stride+at;
                    acc[t]=_mm256_fmadd_ps(v,_mm256_loadu_ps(a0),acc[t]);
                }
#else
                for (int i=0;i<8;i++) {
                    int code=(lo[j+i]>>shift)&15;
                    if (!q4) code+=(((hi[j+i]>>(2*(g&3)))&3)<<4)-32;
                    float v=gain[j/16]*code-bias;
                    if (out) out[at+i]=v;
                    for (int t=0;t<nt;t++) res[t]+=x[(size_t)t*stride+at+i]*v;
                }
#endif
            }
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    for (int t=0;t<nt;t++) {
        __m128 a=_mm_add_ps(_mm256_castps256_ps128(acc[t]),_mm256_extractf128_ps(acc[t],1));
        a=_mm_add_ps(a,_mm_movehl_ps(a,a));
        res[t]=_mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
    }
#endif
}

static float q8a64_bf16(const uint8_t *p) {
    uint32_t bits = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 24);
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static void q8a64_row(const uint8_t *row, int cols, const float *x, int stride,
                      int count, float *result, float *dequantized) {
    const uint8_t *codes = row + (size_t)(cols / Q8A64_BLOCK) * 4;
    for (int t = 0; t < count; t++) result[t] = 0;
    for (int i = 0; i < cols; i += Q8A64_BLOCK, row += 4) {
        float scale = q8a64_bf16(row), bias = q8a64_bf16(row + 2);
        for (int j = i; j < i + Q8A64_BLOCK; j++) {
            float weight = scale * codes[j] + bias;
            if (dequantized) dequantized[j] = weight;
            else for (int t = 0; t < count; t++)
                result[t] += weight * x[(size_t)t * stride + j];
        }
    }
}

#if defined(__AVX2__)
static inline float mxfp4_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
#endif

static void mxfp4_dot_rows(const uint8_t *row, int cols, int nt, const float *xf, int xf_stride, float *res) {
    int nb = cols / QBLOCK;
#if defined(__AVX2__)
    static const int8_t MXFP4_2X[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    const __m128i lut = _mm_loadu_si128((const __m128i *)MXFP4_2X);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    if (nt == 1) {
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row + (size_t)b * 17u;
            float sc = mxfp4_ue8m0_to_f32(bp[0]) * 0.5f;
            if (sc == 0.0f) continue;
            __m128i raw = _mm_loadu_si128((const __m128i *)(bp + 1));
            __m128i lo8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
            __m128i hi8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8)));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8)));
            const float *xt = xf + b * 32;
            __m256 acc = _mm256_mul_ps(w0, _mm256_loadu_ps(xt));
            acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), acc);
            acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), acc);
            acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), acc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(sc), acc, vacc);
        }
        res[0] = mxfp4_hsum256(vacc);
        return;
    }
    for (int t = 0; t < nt; t++) res[t] = 0.0f;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        int tn = (nt - t0 < 4) ? (nt - t0) : 4;
        __m256 va[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row + (size_t)b * 17u;
            float sc = mxfp4_ue8m0_to_f32(bp[0]) * 0.5f;
            if (sc == 0.0f) continue;
            __m128i raw = _mm_loadu_si128((const __m128i *)(bp + 1));
            __m128i lo8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
            __m128i hi8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8)));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8)));
            __m256 vsc = _mm256_set1_ps(sc);
            int base = b * 32;
            for (int k = 0; k < tn; k++) {
                const float *xt = xf + (size_t)(t0 + k) * (size_t)xf_stride + base;
                __m256 acc = _mm256_mul_ps(w0, _mm256_loadu_ps(xt));
                acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt + 8), acc);
                acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xt + 16), acc);
                acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xt + 24), acc);
                va[k] = _mm256_fmadd_ps(vsc, acc, va[k]);
            }
        }
        for (int k = 0; k < tn; k++) res[t0 + k] = mxfp4_hsum256(va[k]);
    }
#else
    for (int t = 0; t < nt; t++) res[t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = row + (size_t)b * 17u;
        float sc = mxfp4_ue8m0_to_f32(bp[0]);
        if (sc == 0.0f) continue;
        float w[32];
        for (int j = 0; j < 16; j++) {
            uint8_t byte = bp[1 + j];
            w[j]      = MXFP4_E2M1[byte & 15u];
            w[16 + j] = MXFP4_E2M1[byte >> 4];
        }
        int base = b * 32;
        for (int t = 0; t < nt; t++) {
            const float *xt = xf + (size_t)t * (size_t)xf_stride + base;
            float acc = 0.0f;
            for (int j = 0; j < 32; j++) acc += w[j] * xt[j];
            res[t] += sc * acc;
        }
    }
#endif
}

void dot_rows(const QMat *W, int64_t r, int nt, const float *xf, int xf_stride,
              const int8_t *xq, const float *xd, int x_cols, float *res) {
    if (weight_is_rp(W->type)) {
        uint8_t stack_raw[18432];
        uint8_t *raw = W->row_bytes <= sizeof(stack_raw) ? stack_raw : (uint8_t *)malloc(W->row_bytes);
        if (!raw) {
            for (int t = 0; t < nt; t++) res[t] = 0.0f;
            return;
        }
        const uint8_t *tile = W->data + (size_t)(r & ~(int64_t)3) * W->row_bytes;
        weight_unrepack_row(W->type, tile, (int)(r & 3), W->cols, raw);
        QMat tmp = *W;
        tmp.type = weight_rp_base(W->type);
        tmp.data = raw;
        tmp.rows = 1;
        dot_rows(&tmp, 0, nt, xf, xf_stride, xq, xd, x_cols, res);
        if (raw != stack_raw) free(raw);
        return;
    }
    const uint8_t *row = W->data + (size_t)r * W->row_bytes;
    switch (W->type) {
    case WT_Q8A64: q8a64_row(row, W->cols, xf, xf_stride, nt, res, NULL); break;
    case WT_GG_Q4_K: case WT_GG_Q6_K:
        k_row(W->type,row,W->cols,xf,xf_stride,nt,res,NULL); break;
#if defined(__x86_64__) || defined(_M_X64)
    case WT_Q3: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 3); break;
    case WT_Q2A: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 4); break;
    case WT_IQ4NL: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 5); break;
    case WT_KF4: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 6); break;
#else
    case WT_IQ4NL: dot_iq4nl_ref(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res); break;
    case WT_KF4: dot_kf4_ref(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res); break;
    case WT_Q3: case WT_Q2A: dot_asym_ref(row, W->type, W->cols / QBLOCK, nt, xq, xd, x_cols, res); break;
#endif
    case WT_Q8: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 0); break;
    case WT_Q4: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 1); break;
    case WT_Q2: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 2); break;
    case WT_TQ2: kq_dot_quant(row, W->cols / QBLOCK, nt, xq, xd, x_cols, res, 10); break;
    case WT_MXFP4: mxfp4_dot_rows(row, W->cols, nt, xf, xf_stride, res); break;
    case WT_EXL3: {
        int k2 = exl3_k2_from_row_bytes(W->row_bytes, W->cols);
        if (k2 <= 0 || !xf) { for (int t = 0; t < nt; t++) res[t] = 0.0f; break; }
        int64_t s = r / 128;
        int lr = (int)(r & 127);
        const uint8_t *strip = W->data + (size_t)s * 128u * W->row_bytes;
        float *xh = (float *)malloc((size_t)nt * (size_t)W->cols * sizeof(float));
        float *ys = (float *)malloc((size_t)nt * 128u * sizeof(float));
        if (xh && ys) {
            for (int t = 0; t < nt; t++) {
                const float *xt = xf + (size_t)t * (size_t)xf_stride;
                float *dst = xh + (size_t)t * (size_t)W->cols;
                if (W->aux_f16) for (int c = 0; c < W->cols; c++) dst[c] = xt[c] * exl3_f16_to_f32(W->aux_f16[c]);
                else memcpy(dst, xt, (size_t)W->cols * sizeof(float));
                for (int c = 0; c < W->cols; c += 128) exl3_fwht128(dst + c);
            }
            exl3_strip_gemv_xh(strip, W->cols, k2, nt, xh, W->cols, ys, 128);
            for (int t = 0; t < nt; t++) res[t] = ys[t * 128 + lr];
        } else {
            for (int t = 0; t < nt; t++) res[t] = 0.0f;
        }
        free(xh); free(ys);
        break;
    }
    default:
        for (int t = 0; t < nt; t++) res[t] = dot_f32((const float *)row, xf + (size_t)t * xf_stride, W->cols);
    }
}

/* Four weight rows r..r+3 at once: out[i * nt + t] = dot(W row r+i, x_t). The x86 fast path
   covers Q8 / Q4 / IQ4_NL / KF4 and Q3 / Q2A (with kq_dot_asym4). Apple SDOT handles Q8 decode. Other paths
   fall back to dot_rows, so the fallback results stay bit-identical to dot_rows. */
void dot_rows4(const QMat *W, int64_t r, int nt, const float *xf, int xf_stride,
               const int8_t *xq, const float *xd, int x_cols, float *res) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(VKLLM_ARM_Q8_REFERENCE)
    if (nt == 1 && W->type == WT_Q8 && xq && xd) {
        kq_dot_quant4(W->data+(size_t)r*W->row_bytes,W->row_bytes,W->cols/QBLOCK,
                      nt,xq,xd,x_cols,res,0);
        return;
    }
#elif defined(__x86_64__) || defined(_M_X64)
    const uint8_t *row = W->data + (size_t)r * W->row_bytes;
    int nb = W->cols / QBLOCK;
    switch (W->type) {
    case WT_Q8: kq_dot_quant4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 0); return;
    case WT_Q4: kq_dot_quant4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 1); return;
    case WT_IQ4NL: kq_dot_quant4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 5); return;
    case WT_KF4: kq_dot_quant4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 6); return;
    case WT_RP_Q8: kq_dot_rp4(row, nb, nt, xq, xd, x_cols, res, 7); return;    /* Task 4.7.1: contiguous 4-row blocks, one pointer */
    case WT_RP_Q4: kq_dot_rp4(row, nb, nt, xq, xd, x_cols, res, 8); return;
    case WT_RP_KF4: kq_dot_rp4(row, nb, nt, xq, xd, x_cols, res, 9); return;
    case WT_Q3: kq_dot_asym4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 3); return;
    case WT_Q2A: kq_dot_asym4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 4); return;
    case WT_TQ2: kq_dot_quant4(row, W->row_bytes, nb, nt, xq, xd, x_cols, res, 10); return;
    default: break;
    }
#endif
    for (int i = 0; i < 4; i++)
        dot_rows(W, r + i, nt, xf, xf_stride, xq, xd, x_cols, res + (size_t)i * nt);
}

#if KERNEL_RP4_Q4_PREFILL8
void kq_dot_rp4_q4_prefill8(const uint8_t *row, int nb, const int8_t *xq, const float *xd, int cols, float *out);
void dot_rows4_q4_prefill8(const QMat *W, int64_t r, const int8_t *xq, const float *xd, float *out) {
    /* Only called for a complete, four-aligned RP-Q4 block (cols % 256 == 0). */
    kq_dot_rp4_q4_prefill8(W->data + (size_t)r * W->row_bytes, W->cols / QBLOCK, xq, xd, W->cols, out);
}
#endif

void cols_accum(const QMat *W, const int *idx, int n, const float *c, int cs, int nt, float *y, int ys, int b0, int b1) {
    if (W->type == WT_Q8 || W->type == WT_Q4) { kq_cols_accum(W, idx, n, c, cs, nt, y, ys, b0, b1, W->type == WT_Q4); return; }
    int o0 = b0 * QBLOCK, o1 = b1 * QBLOCK < W->cols ? b1 * QBLOCK : W->cols;
    for (int i = 0; i < n; i++) {
        const float *row = (const float *)(W->data + (size_t)idx[i] * W->row_bytes);
        for (int t = 0; t < nt; t++)
            if (c[t * cs + i] != 0) axpy_f32(y + (size_t)t * ys + o0, c[t * cs + i], row + o0, o1 - o0);
    }
}

/* code (0..3) of value j of block b in a Q2 row. On x86 whole groups of 8 blocks are stored in
   the order the AVX2 kernel reads (see group_q2 in kernels_x86.c); the rest in groups of 4
   blocks: bits 2k..2k+1 of the group's 32 bytes, k = b%4. */
static int q2_code(const uint8_t *q, int nb, int b, int j) {
#if defined(__x86_64__) || defined(_M_X64)
    if (b < (nb & ~7))
        return (q[(b >> 3) * 64 + (j >> 4) * 32 + 4 * (b & 7) + (j & 3)] >> (2 * ((j >> 2) & 3))) & 3;
#else
    (void)nb;
#endif
    return (q[(b >> 2) * 32 + j] >> (2 * (b & 3))) & 3;
}

size_t xq_pos(int n, int i) {
#if defined(__x86_64__) || defined(_M_X64)   /* whole groups of 8 blocks: see kernels_x86.c */
    if (i < ((n / QBLOCK) & ~7) * QBLOCK) {
        int j = i & 31;
        return (size_t)(i >> 8) * 256 + (size_t)(2 * ((j >> 2) & 3) + (j >> 4)) * 32 + 4 * ((i >> 5) & 7) + (j & 3);
    }
#else
    (void)n;
#endif
    return (size_t)i;
}

#if !defined(__x86_64__) && !defined(_M_X64)
void swiglu_quant_q8_rows(const float *gu, int rows, int inter, int gu_stride,
                          float *hs, int hs_stride, int8_t *q, float *d) {
    if (rows <= 0 || inter <= 0) return;
    const int do_q = (q != NULL && d != NULL && (inter % QBLOCK) == 0);
    if (!hs && !do_q) return;
    const int nb = inter / QBLOCK;
    const size_t d_stride = XD_ROW(nb);
    for (int r = 0; r < rows; r++) {
        const float *g = gu + (size_t)r * (size_t)gu_stride;
        const float *u = g + inter;
        float *hr = hs ? hs + (size_t)r * (size_t)hs_stride : NULL;
        if (!do_q) {
            if (hr) {
                for (int i = 0; i < inter; i++) {
                    float gi = g[i];
                    hr[i] = (gi / (1.0f + expf(-gi))) * u[i];
                }
            }
            continue;
        }
        int8_t *qr = q + (size_t)r * (size_t)inter;
        float *dr = d + (size_t)r * d_stride;
        for (int b = 0; b < nb; b++) {
            float hb[QBLOCK], amax = 0.0f;
            int base = b * QBLOCK;
            for (int j = 0; j < QBLOCK; j++) {
                int i = base + j;
                float gi = g[i];
                float v = (gi / (1.0f + expf(-gi))) * u[i];
                hb[j] = v;
                if (hr) hr[i] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float scale = amax / 127.0f;
            float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            dr[b] = scale;
            int sum = 0;
            for (int j = 0; j < QBLOCK; j++) {
                int qv = (int)lrintf(hb[j] * inv);
                if (qv > 127) qv = 127;
                else if (qv < -127) qv = -127;
                qr[xq_pos(inter, base + j)] = (int8_t)qv;
                sum += qv;
            }
            dr[nb + b] = (float)sum;
        }
    }
}
#endif

void dequant_row_raw(int type, const uint8_t *row, int cols, float *out) {
    int nb = cols / QBLOCK;
    if (type == WT_Q8A64) { q8a64_row(row, cols, NULL, 0, 0, NULL, out); return; }
    if (type == WT_F32) { memcpy(out, row, sizeof(float) * cols); return; }
    if (type==WT_GG_Q4_K || type==WT_GG_Q6_K) {
        k_row(type,row,cols,NULL,0,0,NULL,out);
        return;
    }
    if (type == WT_F16) { for (int i = 0; i < cols; i++) out[i] = f16_to_f32(((const uint16_t *)row)[i]); return; }
    if (type == WT_TQ2) {
        float row_d;
        memcpy(&row_d, row, 4u);
        const uint16_t *sc = (const uint16_t *)(row + 4u);
        const uint8_t *q = row + 4u + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            float d = row_d * f16_to_f32(sc[b]);
            const uint8_t *qb = q + (size_t)b * 8u;
            for (int j = 0; j < QBLOCK; j++) {
                int c = (qb[j >> 2] >> (2 * (j & 3))) & 3;
                if (c > 2) c = 1;
                out[b * QBLOCK + j] = d * (float)(c - 1);
            }
        }
        return;
    }
    if (type == WT_MXFP4) {
        mxfp4_dequant_row_f32(row, cols, out);
        return;
    }
    if (type == WT_Q3 || type == WT_Q2A) {
        float dsc = f16_to_f32(((const uint16_t *)row)[0]), dmn = f16_to_f32(((const uint16_t *)row)[1]);
        for (int b = 0; b < nb; b++) {
            float d = dsc * row[4 + b], m = dmn * row[4 + nb + b];
            for (int j = 0; j < QBLOCK; j++) out[b * QBLOCK + j] = d * (float)asym_code(row + 4 + 2 * nb, type, b, j) - m;
        }
        return;
    }
    const uint16_t *sc = (const uint16_t *)row;
    const uint8_t *q = row + (size_t)nb * 2;
    for (int b = 0; b < nb; b++) {
        float d = f16_to_f32(sc[b]);
        if (type == WT_Q8) {
            for (int j = 0; j < QBLOCK; j++) out[b * QBLOCK + j] = d * (float)((const int8_t *)q)[b * QBLOCK + j];
        } else if (type == WT_Q2) {
            for (int j = 0; j < QBLOCK; j++) out[b * QBLOCK + j] = d * (float)(q2_code(q, nb, b, j) - 2);
        } else if (type == WT_IQ4NL || type == WT_KF4) {
            for (int j = 0; j < 16; j++) {
                uint8_t v = q[b * 16 + j];
                const int8_t *tbl = type == WT_IQ4NL ? IQ4NL_VALUES : KF4_VALUES;
                out[b * QBLOCK + j] = d * (float)tbl[v & 0xF];
                out[b * QBLOCK + j + 16] = d * (float)tbl[v >> 4];
            }
        } else {
            for (int j = 0; j < 16; j++) {
                uint8_t v = q[b * 16 + j];
                out[b * QBLOCK + j] = d * (float)((int)(v & 0xF) - 8);
                out[b * QBLOCK + j + 16] = d * (float)((int)(v >> 4) - 8);
            }
        }
    }
}
void dequant_row(const QMat *W, int64_t r, float *out) {
    if (weight_is_rp(W->type)) {
        uint8_t stack_raw[18432];
        uint8_t *raw = W->row_bytes <= sizeof(stack_raw) ? stack_raw : (uint8_t *)malloc(W->row_bytes);
        if (!raw) return;
        const uint8_t *tile = W->data + (size_t)(r & ~(int64_t)3) * W->row_bytes;
        weight_unrepack_row(W->type, tile, (int)(r & 3), W->cols, raw);
        dequant_row_raw(weight_rp_base(W->type), raw, W->cols, out);
        if (raw != stack_raw) free(raw);
        return;
    }
    dequant_row_raw(W->type, W->data + (size_t)r * W->row_bytes, W->cols, out);
}

float sum_sq(const float *x, int n) { return dot_f32(x, x, n); }

void rmsnorm(float *out, const float *x, const float *w, int n, float eps, int one_plus_w) {
    float ss = sum_sq(x, n) / (float)n;
    float inv = 1.0f / sqrtf(ss + eps);
    if (!w) { for (int i = 0; i < n; i++) out[i] = x[i] * inv; return; }
    if (one_plus_w) for (int i = 0; i < n; i++) out[i] = x[i] * inv * (1.0f + w[i]);
    else for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* ------------------------------------------------------------------ key / value cache rows (see kernels.h) */
#ifndef KV_Q8_HAD
#define KV_Q8_HAD 4
#endif
static const float KV_BIPH_C[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };

int kv_row_bytes(int type, int hd) {
    int nb = hd / QBLOCK;
    if (type == KV_Q8 || type == KV_Q8_HAD) return nb * 2 + hd;
    if (type == KV_Q4) return nb * 4 + hd / 2;
    if (type == KV_BIPHASIC) return nb * 10;
    return hd * 2;
}
void kv_store_q8_had(uint8_t *row, const float *src, int hd, int kvh) {
    float rot[1024];
    float *buf = (hd <= 1024) ? rot : (float *)malloc(sizeof(float) * (size_t)hd);
    if (!buf) return;
    memcpy(buf, src, sizeof(float) * (size_t)hd);
    had_transform_row(buf, hd, 64, kv_biphasic_seed(kvh));
    kv_store(KV_Q8, row, buf, hd);
    if (buf != rot) free(buf);
}
void kv_store_biphasic(uint8_t *row, const float *src, int hd, int kvh, int is_key) {
    int nb = hd / QBLOCK;
    float rot[1024];
    float *buf = (hd <= 1024) ? rot : (float *)malloc(sizeof(float) * (size_t)hd);
    if (!buf) return;
    memcpy(buf, src, sizeof(float) * (size_t)hd);
    had_transform_row(buf, hd, 64, kv_biphasic_seed(kvh));
    uint16_t *sc = (uint16_t *)row;
    uint32_t *qs = (uint32_t *)(row + (size_t)nb * 2);
    for (int b = 0; b < nb; b++) {
        const float *x = buf + b * QBLOCK;
        float ss = 0.0f;
        for (int i = 0; i < QBLOCK; i++) ss += x[i] * x[i];
        float rms = sqrtf(ss * (1.0f / 32.0f));
        if (rms < 1e-12f) {
            sc[b] = 0;
            qs[2 * b + 0] = 0;
            qs[2 * b + 1] = 0;
            continue;
        }
        float inv_rms = 1.0f / rms;
        float xc = 0.0f, cc = 0.0f;
        uint32_t w0 = 0, w1 = 0;
        for (int i = 0; i < QBLOCK; i++) {
            float u = x[i] * inv_rms;
            uint32_t code = (u < -0.9815988f) ? 0u : (u < 0.0f) ? 1u : (u < 0.9815988f) ? 2u : 3u;
            float ci = KV_BIPH_C[code];
            xc += x[i] * ci;
            cc += ci * ci;
            if (i < 16) w0 |= code << (2 * i);
            else        w1 |= code << (2 * (i - 16));
        }
        float raw_d;
        if (is_key) {
            /* Temperature equalization 1/(1 - NMSE_K) folded into f16 block scale */
            raw_d = (xc > 1e-12f) ? (ss / xc) : rms;
            if (raw_d < rms) raw_d = rms;
            if (raw_d > 1.35f * rms) raw_d = 1.35f * rms;
        } else {
            raw_d = (cc > 1e-12f && xc > 0.0f) ? (xc / cc) : 0.0f;
        }
        sc[b] = f32_to_f16(raw_d);
        qs[2 * b + 0] = w0;
        qs[2 * b + 1] = w1;
    }
    if (buf != rot) free(buf);
}
void kv_store(int type, uint8_t *row, const float *src, int hd) {
    int nb = hd / QBLOCK;
    if (type == KV_F16) { store_f16((uint16_t *)row, src, hd); return; }
    if (type == KV_BIPHASIC) { kv_store_biphasic(row, src, hd, 0, 1); return; }
    if (type == KV_Q8_HAD) { kv_store_q8_had(row, src, hd, 0); return; }
    if (type == KV_Q8) {
        uint16_t *sc = (uint16_t *)row; int8_t *q = (int8_t *)(row + nb * 2);
        for (int b = 0; b < nb; b++) {
            const float *x = src + b * QBLOCK;
            float amax = 0;
            for (int i = 0; i < QBLOCK; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
            uint16_t d16 = f32_to_f16(amax / 127.0f);
            float d = f16_to_f32(d16), inv = d > 0 ? 1.0f / d : 0.0f;   /* quantize with the scale as it will be read back */
            sc[b] = d16;
            for (int i = 0; i < QBLOCK; i++) { int v = (int)lrintf(x[i] * inv); q[b * QBLOCK + i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v); }
        }
        return;
    }
    uint16_t *sm = (uint16_t *)row; uint8_t *q = row + nb * 4;
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * QBLOCK;
        float mn = x[0], mx = x[0];
        for (int i = 1; i < QBLOCK; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        uint16_t m16 = f32_to_f16(mn);
        float m = f16_to_f32(m16), r = (mx - m) / 15.0f;
        uint16_t d16 = f32_to_f16(r > 0 ? r : 0.0f);
        float d = f16_to_f32(d16), inv = d > 0 ? 1.0f / d : 0.0f;
        sm[2 * b] = d16; sm[2 * b + 1] = m16;
        for (int j = 0; j < 16; j++) {
            int lo = (int)lrintf((x[j] - m) * inv), hi = (int)lrintf((x[j + 16] - m) * inv);
            lo = lo < 0 ? 0 : lo > 15 ? 15 : lo; hi = hi < 0 ? 0 : hi > 15 ? 15 : hi;
            q[b * 16 + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}
/* Reference path. Decode a bounded slice of the row; first and count are
   measured in whole blocks, and nb describes the *whole* scale prefix. */
static void kv_dequant(int type, const uint8_t *row, int nb, int first, int count, float *out) {
    if (type == KV_Q8 || type == KV_Q8_HAD) {
        const uint8_t *sc = row + (size_t)first * 2;
        const int8_t *q = (const int8_t *)(row + (size_t)nb * 2 + (size_t)first * QBLOCK);
        for (int b = 0; b < count; b++) {
            uint16_t bits; memcpy(&bits, sc + 2*b, sizeof(bits));
            float d = f16_to_f32(bits);
            for (int i = 0; i < QBLOCK; i++) out[b * QBLOCK + i] = d * (float)q[b * QBLOCK + i];
        }
        return;
    }
    if (type == KV_BIPHASIC) {
        const uint8_t *sc = row + (size_t)first * 2;
        const uint8_t *qs = row + (size_t)nb * 2 + (size_t)first * 8;
        for (int b = 0; b < count; b++) {
            uint16_t bits; memcpy(&bits, sc + 2 * b, sizeof(bits));
            float d = f16_to_f32(bits);
            uint32_t w0, w1;
            memcpy(&w0, qs + 8 * b + 0, 4);
            memcpy(&w1, qs + 8 * b + 4, 4);
            for (int i = 0; i < 16; i++) out[b * QBLOCK + i] = d * KV_BIPH_C[(w0 >> (2 * i)) & 3u];
            for (int i = 0; i < 16; i++) out[b * QBLOCK + 16 + i] = d * KV_BIPH_C[(w1 >> (2 * i)) & 3u];
        }
        return;
    }
    const uint8_t *sm = row + (size_t)first * 4;
    const uint8_t *q = row + (size_t)nb * 4 + (size_t)first * (QBLOCK / 2);
    for (int b = 0; b < count; b++) {
        uint16_t bits[2]; memcpy(bits, sm + 4*b, sizeof(bits));
        float d = f16_to_f32(bits[0]), m = f16_to_f32(bits[1]);
        for (int j = 0; j < 16; j++) { out[b * QBLOCK + j] = d * (float)(q[b * 16 + j] & 15) + m; out[b * QBLOCK + 16 + j] = d * (float)(q[b * 16 + j] >> 4) + m; }
    }
}
/* The normal reference width still uses a single dot_f32 reduction. Chunk
   wider rows rather than writing beyond the fixed scratch. kv_store encodes
   full blocks only; a non-block-sized tail cannot be read from a packed row.
   The model selects F16 for non-64-multiple dimensions before storing KV. */
enum { KV_REF_BLOCKS = 1024 / QBLOCK };
static float kv_dot_ref(int type, const float *q, const uint8_t *row, int nb) {
    float tmp[KV_REF_BLOCKS * QBLOCK], sum = 0.0f;
    for (int b = 0; b < nb; ) {
        int n = nb - b < KV_REF_BLOCKS ? nb - b : KV_REF_BLOCKS;
        kv_dequant(type, row, nb, b, n, tmp);
        float part = dot_f32(q + (size_t)b * QBLOCK, tmp, n * QBLOCK);
        sum = b ? sum + part : part;
        b += n;
    }
    return sum;
}
static void kv_axpy_ref(int type, float *y, float a, const uint8_t *row, int nb) {
    float tmp[KV_REF_BLOCKS * QBLOCK];
    for (int b = 0; b < nb; ) {
        int n = nb - b < KV_REF_BLOCKS ? nb - b : KV_REF_BLOCKS;
        kv_dequant(type, row, nb, b, n, tmp);
        axpy_f32(y + (size_t)b * QBLOCK, a, tmp, n * QBLOCK);
        b += n;
    }
}
float kv_dot(int type, const float *q, const uint8_t *row, int hd) {
    if (type == KV_F16) return dot_f32_f16(q, (const uint16_t *)row, hd);
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
    if ((type == KV_Q8 || type == KV_Q8_HAD) && hd > 0 && hd % 64 == 0) return kv_q8_dot_x86(q, row, hd / QBLOCK);
#endif
    return kv_dot_ref(type, q, row, hd / QBLOCK);
}
void kv_axpy(int type, float *y, float a, const uint8_t *row, int hd) {
    if (type == KV_F16) { axpy_f16(y, a, (const uint16_t *)row, hd); return; }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
    if ((type == KV_Q8 || type == KV_Q8_HAD) && hd > 0 && hd % 64 == 0) { kv_q8_axpy_x86(y, a, row, hd / QBLOCK); return; }
#endif
    kv_axpy_ref(type, y, a, row, hd / QBLOCK);
}

void kv_q8_dot2(const float *q0, const float *q1, const uint8_t *row, int hd, float out[2]) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
    if (hd > 0 && hd % 64 == 0) { kv_q8_dot2_x86(q0, q1, row, hd / QBLOCK, out); return; }
#endif
    out[0] = kv_dot(KV_Q8, q0, row, hd);
    out[1] = kv_dot(KV_Q8, q1, row, hd);
}

void kv_q8_axpy2(float *y0, float a0, float *y1, float a1, const uint8_t *row, int hd) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
    if (hd > 0 && hd % 64 == 0) { kv_q8_axpy2_x86(y0, a0, y1, a1, row, hd / QBLOCK); return; }
#endif
    kv_axpy(KV_Q8, y0, a0, row, hd);
    kv_axpy(KV_Q8, y1, a1, row, hd);
}
