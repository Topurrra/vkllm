/* Native C23 port of tinylid (78-language Whisper-tiny encoder + attention pooling + Silero VAD speech extractor).
 * Reference: tinyasr/src/lid/mod.rs and tinyasr/src/lid/ffi.rs. */

#include "models/tinyasr_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TLID_PI              3.14159265358979323846
#define TLID_LOG10_E         0.43429448190325182765f
#define TLID_SAMPLE_RATE     16000u
#define TLID_N_FFT           400u
#define TLID_HOP             160u
#define TLID_N_BINS          (TLID_N_FFT / 2u + 1u) /* 201 */
#define TLID_MAX_SAMPLES     (30u * TLID_SAMPLE_RATE) /* 480000 */
#define TLID_MAX_POS         (TLID_MAX_SAMPLES / TLID_HOP / 2u) /* 1500 */

#define TLID_VAD_ON          0.5f
#define TLID_VAD_OFF         0.35f
#define TLID_VAD_MIN_SPEECH  (TLID_SAMPLE_RATE / 4u)  /* 250 ms = 4000 */
#define TLID_VAD_MIN_SILENCE (TLID_SAMPLE_RATE / 10u) /* 100 ms = 1600 */
#define TLID_VAD_PAD         (TLID_SAMPLE_RATE / 5u)  /* 200 ms = 3200 */

#define TLID_MIN_RATE        1000u
#define TLID_MAX_RATE        768000u

typedef struct {
    float hann[TLID_N_FFT];
    float tw16_r[8], tw16_i[8];
    float tw25_r[25], tw25_i[25];
    float tw400_r[TLID_N_FFT], tw400_i[TLID_N_FFT];
} LidFft400;

typedef struct {
    float     *ln1_w;
    float     *ln1_b;
    TasrLinear qkv; /* fused [q * (1/sqrt(dh)); k; v] (3d x d) */
    TasrLinear o;
    float     *ln2_w;
    float     *ln2_b;
    TasrLinear fc1;
    TasrLinear fc2;
} LidLayer;

typedef struct {
    size_t *ids;
    size_t  n;
} LidSisters;

struct TasrLid {
    size_t      n_mels;
    size_t      d;
    size_t      heads;
    size_t      n_layers;
    size_t      n_langs;
    char      **langs;
    LidSisters *sisters;
    TasrPacked  mel_filters; /* n_mels x 201 */
    LidFft400   fft;
    float      *pos;         /* MAX_POS x d */
    TasrLinear  conv1;
    TasrLinear  conv2;
    LidLayer   *layers;
    float      *ln_out_w;
    float      *ln_out_b;
    float      *pool;        /* d */
    float       pool_b;
    float      *norm_w;
    float      *norm_b;
    TasrLinear  head;
    TasrVad    *vad;
    TasrExec    exec;
};

/* -------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */
static void lid_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "error");
}

static char *lid_strndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *lid_strdup(const char *s) {
    return lid_strndup(s ? s : "", s ? strlen(s) : 0u);
}

static int lid_ascii_ieq_n(const char *a, size_t alen, const char *b, size_t blen) {
    if (alen != blen) return 0;
    for (size_t i = 0; i < alen; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + 32u);
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + 32u);
        if (ca != cb) return 0;
    }
    return 1;
}

static int lid_ascii_ieq(const char *a, const char *b) {
    return lid_ascii_ieq_n(a, strlen(a), b, strlen(b));
}

static uint16_t lid_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float lid_dot(const float *a, const float *b, size_t k) {
    size_t k8 = (k / 8u) * 8u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t c = 0; c < k8; c += 8u) {
        for (size_t l = 0; l < 8u; l++) acc[l] += a[c + l] * b[c + l];
    }
    float s = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
    for (size_t i = k8; i < k; i++) s += a[i] * b[i];
    return s;
}

/* -------------------------------------------------------------------------
 * 400-point Hann-windowed FFT (16 x 25 Cooley-Tukey, 25 = 5 x 5)
 * ------------------------------------------------------------------------- */
static void fft400_init(LidFft400 *f) {
    for (size_t n = 0; n < TLID_N_FFT; n++) {
        f->hann[n] = (float)(0.5 - 0.5 * cos(2.0 * TLID_PI * (double)n / (double)TLID_N_FFT));
    }
    for (size_t k = 0; k < 8u; k++) {
        double a = -2.0 * TLID_PI * (double)k / 16.0;
        f->tw16_r[k] = (float)cos(a);
        f->tw16_i[k] = (float)sin(a);
    }
    for (size_t k = 0; k < 25u; k++) {
        double a = -2.0 * TLID_PI * (double)k / 25.0;
        f->tw25_r[k] = (float)cos(a);
        f->tw25_i[k] = (float)sin(a);
    }
    for (size_t k = 0; k < TLID_N_FFT; k++) {
        double a = -2.0 * TLID_PI * (double)k / (double)TLID_N_FFT;
        f->tw400_r[k] = (float)cos(a);
        f->tw400_i[k] = (float)sin(a);
    }
}

static void fft5(float r[5], float im[5]) {
    const float C1 = 0.309017f;
    const float S1 = 0.9510565f;
    const float C2 = -0.809017f;
    const float S2 = 0.58778524f;
    float t1r = r[1] + r[4], t1i = im[1] + im[4];
    float t2r = r[2] + r[3], t2i = im[2] + im[3];
    float t3r = r[1] - r[4], t3i = im[1] - im[4];
    float t4r = r[2] - r[3], t4i = im[2] - im[3];
    float r0 = r[0], i0 = im[0];
    r[0] = r0 + t1r + t2r;
    im[0] = i0 + t1i + t2i;
    float m1r = r0 + C1 * t1r + C2 * t2r;
    float m1i = i0 + C1 * t1i + C2 * t2i;
    float m2r = r0 + C2 * t1r + C1 * t2r;
    float m2i = i0 + C2 * t1i + C1 * t2i;
    float s1r = S1 * t3i + S2 * t4i;
    float s1i = -(S1 * t3r + S2 * t4r);
    float s2r = S2 * t3i - S1 * t4i;
    float s2i = -(S2 * t3r - S1 * t4r);
    r[1] = m1r + s1r; im[1] = m1i + s1i;
    r[4] = m1r - s1r; im[4] = m1i - s1i;
    r[2] = m2r + s2r; im[2] = m2i + s2i;
    r[3] = m2r - s2r; im[3] = m2i - s2i;
}

static void fft400_power(const LidFft400 *f, const float x[TLID_N_FFT], float out[TLID_N_BINS]) {
    static const size_t bitrev16[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    float gr[16][25];
    float gi[16][25];

    for (size_t n2 = 0; n2 < 25u; n2++) {
        float rr[16], ii[16];
        memset(ii, 0, sizeof(ii));
        for (size_t n1 = 0; n1 < 16u; n1++) {
            size_t idx = 25u * n1 + n2;
            rr[bitrev16[n1]] = x[idx] * f->hann[idx];
        }
        for (size_t s = 0; s < 16u; s += 2u) {
            float a = rr[s], b = rr[s + 1u];
            rr[s] = a + b;
            rr[s + 1u] = a - b;
        }
        for (size_t len = 4u; len <= 16u; len <<= 1u) {
            size_t half = len / 2u;
            size_t step = 16u / len;
            for (size_t s = 0; s < 16u; s += len) {
                for (size_t k = 0; k < half; k++) {
                    float c = f->tw16_r[k * step], d = f->tw16_i[k * step];
                    size_t a = s + k, b = s + k + half;
                    float xr = rr[b] * c - ii[b] * d;
                    float xi = rr[b] * d + ii[b] * c;
                    rr[b] = rr[a] - xr;
                    ii[b] = ii[a] - xi;
                    rr[a] += xr;
                    ii[a] += xi;
                }
            }
        }
        for (size_t k1 = 0; k1 < 16u; k1++) {
            size_t tw_i = (k1 * n2) % TLID_N_FFT;
            float c = f->tw400_r[tw_i], d = f->tw400_i[tw_i];
            gr[k1][n2] = rr[k1] * c - ii[k1] * d;
            gi[k1][n2] = rr[k1] * d + ii[k1] * c;
        }
    }

    for (size_t k1 = 0; k1 < 16u; k1++) {
        const float *ar = gr[k1];
        const float *ai = gi[k1];
        float tr[5][5], ti[5][5];
        for (size_t m2 = 0; m2 < 5u; m2++) {
            float r[5] = {ar[m2], ar[5u + m2], ar[10u + m2], ar[15u + m2], ar[20u + m2]};
            float im[5] = {ai[m2], ai[5u + m2], ai[10u + m2], ai[15u + m2], ai[20u + m2]};
            fft5(r, im);
            for (size_t q1 = 0; q1 < 5u; q1++) {
                size_t tw_i = (q1 * m2) % 25u;
                float c = f->tw25_r[tw_i], d = f->tw25_i[tw_i];
                tr[q1][m2] = r[q1] * c - im[q1] * d;
                ti[q1][m2] = r[q1] * d + im[q1] * c;
            }
        }
        for (size_t q1 = 0; q1 < 5u; q1++) {
            fft5(tr[q1], ti[q1]);
            for (size_t q2 = 0; q2 < 5u; q2++) {
                size_t k2 = 5u * q2 + q1;
                size_t k = 16u * k2 + k1;
                if (k < TLID_N_BINS) {
                    out[k] = tr[q1][q2] * tr[q1][q2] + ti[q1][q2] * ti[q1][q2];
                }
            }
        }
    }
}

static float *build_sinusoids(size_t len, size_t d) {
    float *p = (float *)calloc(len * d, sizeof(float));
    if (!p) return NULL;
    size_t half = d / 2u;
    double inc = log(10000.0) / (double)(half - 1u);
    for (size_t t = 0; t < len; t++) {
        for (size_t i = 0; i < half; i++) {
            double a = (double)t * exp(-inc * (double)i);
            p[t * d + i] = (float)sin(a);
            p[t * d + half + i] = (float)cos(a);
        }
    }
    return p;
}

/* -------------------------------------------------------------------------
 * TLID v1 Binary Deserializer
 * ------------------------------------------------------------------------- */
static int br_mat(TasrBinReader *r, size_t rows, size_t cols, float **out, char *err, size_t cap) {
    *out = NULL;
    uint8_t kind = 0;
    uint32_t rr = 0, cc = 0;
    if (tasr_br_u8(r, &kind) != 0 || tasr_br_u32(r, &rr) != 0 || tasr_br_u32(r, &cc) != 0) {
        lid_set_err(err, cap, "tinylid model truncated");
        return -1;
    }
    if ((size_t)rr != rows || (size_t)cc != cols) {
        lid_set_err(err, cap, "unexpected tinylid tensor shape");
        return -1;
    }
    if (rows > 0 && cols > SIZE_MAX / rows) {
        lid_set_err(err, cap, "tinylid tensor size overflow");
        return -1;
    }
    size_t n = rows * cols;
    float *data = (float *)malloc((n ? n : 1u) * sizeof(float));
    if (!data) {
        lid_set_err(err, cap, "out of memory");
        return -1;
    }
    if (kind == 0) {
        if (tasr_br_f32s(r, data, n) != 0) {
            free(data);
            lid_set_err(err, cap, "tinylid model truncated");
            return -1;
        }
    } else if (kind == 1) {
        uint32_t group32 = 0;
        if (tasr_br_u32(r, &group32) != 0) {
            free(data);
            lid_set_err(err, cap, "tinylid model truncated");
            return -1;
        }
        size_t group = group32;
        if (group == 0 || (n % group) != 0 || (n % 2u) != 0) {
            free(data);
            lid_set_err(err, cap, "bad quantization group");
            return -1;
        }
        size_t ng = n / group;
        const uint8_t *sc_raw = tasr_br_take(r, ng * 2u);
        const uint8_t *packed = tasr_br_take(r, n / 2u);
        if (!sc_raw || !packed) {
            free(data);
            lid_set_err(err, cap, "tinylid model truncated");
            return -1;
        }
        float *scales = (float *)malloc(ng * sizeof(float));
        if (!scales) {
            free(data);
            lid_set_err(err, cap, "out of memory");
            return -1;
        }
        for (size_t g = 0; g < ng; g++) scales[g] = tasr_f16_to_f32(lid_u16_le(sc_raw + g * 2u));
        for (size_t i = 0; i < n; i++) {
            uint8_t b = packed[i / 2u];
            int q = (int)((b >> (4u * (i & 1u))) & 15u) - 8;
            data[i] = (float)q * scales[i / group];
        }
        free(scales);
    } else {
        free(data);
        lid_set_err(err, cap, "unknown tinylid tensor kind");
        return -1;
    }
    *out = data;
    return 0;
}

static int br_vec(TasrBinReader *r, size_t n, float **out, char *err, size_t cap) {
    return br_mat(r, n, 1u, out, err, cap);
}

static int br_weight(TasrBinReader *r, size_t rows, size_t cols, TasrLinear *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    uint8_t kind = 0;
    uint32_t rr = 0, cc = 0;
    if (tasr_br_u8(r, &kind) != 0 || tasr_br_u32(r, &rr) != 0 || tasr_br_u32(r, &cc) != 0) {
        lid_set_err(err, cap, "tinylid model truncated");
        return -1;
    }
    if ((size_t)rr != rows || (size_t)cc != cols) {
        lid_set_err(err, cap, "unexpected tinylid tensor shape");
        return -1;
    }
    size_t n = rows * cols;
    out->n = rows;
    out->k = cols;

    if (kind == 0) {
        float *data = (float *)malloc(n * sizeof(float));
        if (!data) { lid_set_err(err, cap, "out of memory"); return -1; }
        if (tasr_br_f32s(r, data, n) != 0) {
            free(data);
            lid_set_err(err, cap, "tinylid model truncated");
            return -1;
        }
        int rc = tasr_packed_from_rows(&out->f32, data, rows, cols);
        free(data);
        if (rc != 0) { lid_set_err(err, cap, "out of memory"); return -1; }
        out->kind = TASR_LIN_F32;
        return 0;
    }
    if (kind == 1) {
        uint32_t group32 = 0;
        if (tasr_br_u32(r, &group32) != 0) { lid_set_err(err, cap, "tinylid model truncated"); return -1; }
        size_t group = group32;
        if (group == 0 || (n % group) != 0 || (n % 2u) != 0) {
            lid_set_err(err, cap, "bad quantization group");
            return -1;
        }
        size_t ng = n / group;
        const uint8_t *sc_raw = tasr_br_take(r, ng * 2u);
        const uint8_t *packed = tasr_br_take(r, n / 2u);
        if (!sc_raw || !packed) { lid_set_err(err, cap, "tinylid model truncated"); return -1; }
        float *scales = (float *)malloc(ng * sizeof(float));
        if (!scales) { lid_set_err(err, cap, "out of memory"); return -1; }
        for (size_t g = 0; g < ng; g++) scales[g] = tasr_f16_to_f32(lid_u16_le(sc_raw + g * 2u));

        if ((cols % group) == 0 && (group % 16u) == 0) {
            int8_t *w_rows = (int8_t *)malloc(n);
            if (!w_rows) { free(scales); lid_set_err(err, cap, "out of memory"); return -1; }
            for (size_t i = 0; i < n; i++) {
                uint8_t b = packed[i / 2u];
                w_rows[i] = (int8_t)((int)((b >> (4u * (i & 1u))) & 15u) - 8);
            }
            int rc = tasr_quant_build(&out->q, rows, cols, group, 1, w_rows, scales);
            free(w_rows);
            free(scales);
            if (rc != 0) { lid_set_err(err, cap, "out of memory"); return -1; }
            out->kind = TASR_LIN_QUANT;
            return 0;
        } else {
            float *data = (float *)malloc(n * sizeof(float));
            if (!data) { free(scales); lid_set_err(err, cap, "out of memory"); return -1; }
            for (size_t i = 0; i < n; i++) {
                uint8_t b = packed[i / 2u];
                int q = (int)((b >> (4u * (i & 1u))) & 15u) - 8;
                data[i] = (float)q * scales[i / group];
            }
            free(scales);
            int rc = tasr_packed_from_rows(&out->f32, data, rows, cols);
            free(data);
            if (rc != 0) { lid_set_err(err, cap, "out of memory"); return -1; }
            out->kind = TASR_LIN_F32;
            return 0;
        }
    }
    lid_set_err(err, cap, "unknown tinylid tensor kind");
    return -1;
}

static int br_linear(TasrBinReader *r, size_t rows, size_t cols, int has_bias,
                     TasrLinear *out, char *err, size_t cap) {
    if (br_weight(r, rows, cols, out, err, cap) != 0) return -1;
    if (has_bias) {
        if (br_vec(r, rows, &out->bias, err, cap) != 0) {
            tasr_linear_free(out);
            return -1;
        }
    }
    return 0;
}

typedef struct {
    uint8_t        kind;
    size_t         group;
    float         *scales;
    size_t         n_scales;
    const uint8_t *packed;
    float         *f32;
} RawSquareMat;

static void raw_sq_free(RawSquareMat *m) {
    free(m->scales);
    free(m->f32);
    memset(m, 0, sizeof(*m));
}

static int br_raw_sq(TasrBinReader *r, size_t d, RawSquareMat *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    uint32_t rr = 0, cc = 0;
    if (tasr_br_u8(r, &out->kind) != 0 || tasr_br_u32(r, &rr) != 0 || tasr_br_u32(r, &cc) != 0) {
        lid_set_err(err, cap, "tinylid model truncated");
        return -1;
    }
    if ((size_t)rr != d || (size_t)cc != d) {
        lid_set_err(err, cap, "unexpected tinylid qkv shape");
        return -1;
    }
    size_t n = d * d;
    if (out->kind == 0) {
        out->f32 = (float *)malloc(n * sizeof(float));
        if (!out->f32) { lid_set_err(err, cap, "out of memory"); return -1; }
        if (tasr_br_f32s(r, out->f32, n) != 0) {
            raw_sq_free(out);
            lid_set_err(err, cap, "tinylid model truncated");
            return -1;
        }
        return 0;
    }
    if (out->kind == 1) {
        uint32_t g32 = 0;
        if (tasr_br_u32(r, &g32) != 0) { lid_set_err(err, cap, "tinylid model truncated"); return -1; }
        out->group = g32;
        if (out->group == 0 || (n % out->group) != 0 || (n % 2u) != 0) {
            lid_set_err(err, cap, "bad quantization group");
            return -1;
        }
        size_t ng = n / out->group;
        const uint8_t *sc_raw = tasr_br_take(r, ng * 2u);
        out->packed = tasr_br_take(r, n / 2u);
        if (!sc_raw || !out->packed) { lid_set_err(err, cap, "tinylid model truncated"); return -1; }
        out->scales = (float *)malloc(ng * sizeof(float));
        if (!out->scales) { lid_set_err(err, cap, "out of memory"); return -1; }
        out->n_scales = ng;
        for (size_t g = 0; g < ng; g++) out->scales[g] = tasr_f16_to_f32(lid_u16_le(sc_raw + g * 2u));
        return 0;
    }
    lid_set_err(err, cap, "unknown tinylid tensor kind");
    return -1;
}

static int br_linear_qkv(TasrBinReader *r, size_t d, float q_scale, TasrLinear *out, char *err, size_t cap) {
    memset(out, 0, sizeof(*out));
    RawSquareMat m0 = {0}, m1 = {0}, m2 = {0};
    float *q_b = NULL, *v_b = NULL;
    int rc = -1;

    if (br_raw_sq(r, d, &m0, err, cap) != 0) goto cleanup;
    if (br_vec(r, d, &q_b, err, cap) != 0) goto cleanup;
    if (br_raw_sq(r, d, &m1, err, cap) != 0) goto cleanup;
    if (br_raw_sq(r, d, &m2, err, cap) != 0) goto cleanup;
    if (br_vec(r, d, &v_b, err, cap) != 0) goto cleanup;

    /* Bake q_scale into q weights and q_b */
    for (size_t i = 0; i < m0.n_scales; i++) m0.scales[i] *= q_scale;
    if (m0.f32) {
        for (size_t i = 0; i < d * d; i++) m0.f32[i] *= q_scale;
    }

    float *bias = (float *)calloc(3u * d, sizeof(float));
    if (!bias) { lid_set_err(err, cap, "out of memory"); goto cleanup; }
    for (size_t i = 0; i < d; i++) bias[i] = q_b[i] * q_scale;
    memcpy(bias + 2u * d, v_b, d * sizeof(float));

    out->n = 3u * d;
    out->k = d;
    out->bias = bias;

    size_t n = d * d;
    if (m0.kind == 1 && m1.kind == 1 && m2.kind == 1 &&
        m0.group == m1.group && m0.group == m2.group &&
        (d % m0.group) == 0 && (m0.group % 16u) == 0) {
        size_t g = m0.group;
        size_t ng = n / g;
        int8_t *w_rows = (int8_t *)malloc(3u * n);
        float *scales = (float *)malloc(3u * ng * sizeof(float));
        if (!w_rows || !scales) {
            free(w_rows);
            free(scales);
            tasr_linear_free(out);
            lid_set_err(err, cap, "out of memory");
            goto cleanup;
        }
        const uint8_t *pks[3] = {m0.packed, m1.packed, m2.packed};
        const float *scs[3] = {m0.scales, m1.scales, m2.scales};
        for (size_t part = 0; part < 3u; part++) {
            for (size_t i = 0; i < n; i++) {
                uint8_t b = pks[part][i / 2u];
                w_rows[part * n + i] = (int8_t)((int)((b >> (4u * (i & 1u))) & 15u) - 8);
            }
            memcpy(scales + part * ng, scs[part], ng * sizeof(float));
        }
        int qrc = tasr_quant_build(&out->q, 3u * d, d, g, 1, w_rows, scales);
        free(w_rows);
        free(scales);
        if (qrc != 0) {
            tasr_linear_free(out);
            lid_set_err(err, cap, "out of memory");
            goto cleanup;
        }
        out->kind = TASR_LIN_QUANT;
    } else {
        float *data = (float *)malloc(3u * n * sizeof(float));
        if (!data) {
            tasr_linear_free(out);
            lid_set_err(err, cap, "out of memory");
            goto cleanup;
        }
        const RawSquareMat *ms[3] = {&m0, &m1, &m2};
        for (size_t part = 0; part < 3u; part++) {
            float *dst = data + part * n;
            if (ms[part]->kind == 0) {
                memcpy(dst, ms[part]->f32, n * sizeof(float));
            } else {
                for (size_t i = 0; i < n; i++) {
                    uint8_t b = ms[part]->packed[i / 2u];
                    int q = (int)((b >> (4u * (i & 1u))) & 15u) - 8;
                    dst[i] = (float)q * ms[part]->scales[i / ms[part]->group];
                }
            }
        }
        int prc = tasr_packed_from_rows(&out->f32, data, 3u * d, d);
        free(data);
        if (prc != 0) {
            tasr_linear_free(out);
            lid_set_err(err, cap, "out of memory");
            goto cleanup;
        }
        out->kind = TASR_LIN_F32;
    }
    rc = 0;

cleanup:
    raw_sq_free(&m0);
    raw_sq_free(&m1);
    raw_sq_free(&m2);
    free(q_b);
    free(v_b);
    return rc;
}

/* -------------------------------------------------------------------------
 * Language Names & Sister Resolution
 * ------------------------------------------------------------------------- */
static const char *lid_renamed(const char *code, size_t len) {
    if (len == 3u && memcmp(code, "ckb", 3u) == 0) return "ku-Sorani";
    if (len == 3u && memcmp(code, "kmr", 3u) == 0) return "ku-Kurmanji";
    return NULL;
}

static size_t find_lang_idx(char *const *langs, size_t n_langs, const char *code) {
    for (size_t i = 0; i < n_langs; i++) {
        if (lid_ascii_ieq(langs[i], code)) return i;
    }
    return SIZE_MAX;
}

static int resolve_sisters(char *const *langs, size_t n_langs,
                           char ***sister_names, const size_t *n_snames,
                           LidSisters *out) {
    int any_embedded = 0;
    for (size_t i = 0; i < n_langs; i++) {
        if (n_snames[i] > 0) {
            any_embedded = 1;
            break;
        }
    }
    if (any_embedded) {
        for (size_t i = 0; i < n_langs; i++) {
            if (n_snames[i] == 0) continue;
            out[i].ids = (size_t *)malloc(n_snames[i] * sizeof(size_t));
            if (!out[i].ids) return -1;
            size_t cnt = 0;
            for (size_t k = 0; k < n_snames[i]; k++) {
                size_t idx = find_lang_idx(langs, n_langs, sister_names[i][k]);
                if (idx != SIZE_MAX && idx != i) out[i].ids[cnt++] = idx;
            }
            out[i].n = cnt;
        }
        return 0;
    }

    static const char *const grp0[] = {"uk", "ru", "be", NULL};
    static const char *const grp1[] = {"id", "ms", NULL};
    static const char *const grp2[] = {"bs", "hr", "sr", NULL};
    static const char *const grp3[] = {"cs", "sk", NULL};
    static const char *const grp4[] = {"da", "no", "nb", "nn", NULL};
    static const char *const grp5[] = {"hi", "ur", "mr", NULL};
    static const char *const grp6[] = {"bg", "mk", NULL};
    static const char *const grp7[] = {"zh", "yue", NULL};
    static const char *const grp8[] = {"th", "lo", NULL};
    static const char *const *const default_groups[] = {grp0, grp1, grp2, grp3, grp4, grp5, grp6, grp7, grp8};

    for (size_t g = 0; g < sizeof(default_groups) / sizeof(default_groups[0]); g++) {
        size_t members[8];
        size_t nm = 0;
        for (size_t m = 0; default_groups[g][m] != NULL && nm < 8u; m++) {
            size_t idx = find_lang_idx(langs, n_langs, default_groups[g][m]);
            if (idx != SIZE_MAX) members[nm++] = idx;
        }
        for (size_t a = 0; a < nm; a++) {
            size_t i = members[a];
            size_t add = nm > 1u ? (nm - 1u) : 0u;
            if (add == 0) continue;
            size_t *ni = (size_t *)realloc(out[i].ids, (out[i].n + add) * sizeof(size_t));
            if (!ni) return -1;
            out[i].ids = ni;
            for (size_t b = 0; b < nm; b++) {
                if (members[b] != i) out[i].ids[out[i].n++] = members[b];
            }
        }
    }
    return 0;
}

static TasrLid *lid_from_bytes(const uint8_t *buf, size_t len, char *err, size_t cap) {
    TasrBinReader r = { .buf = buf, .len = len, .pos = 0 };
    const uint8_t *magic = tasr_br_take(&r, 4u);
    uint32_t ver = 0;
    if (!magic || memcmp(magic, "TLID", 4u) != 0 || tasr_br_u32(&r, &ver) != 0 || ver != 1u) {
        lid_set_err(err, cap, "not a tinylid v1 model file");
        return NULL;
    }

    uint32_t n_mels32 = 0, d32 = 0, heads32 = 0, n_layers32 = 0, n_langs32 = 0;
    if (tasr_br_u32(&r, &n_mels32) != 0 || tasr_br_u32(&r, &d32) != 0 ||
        tasr_br_u32(&r, &heads32) != 0 || tasr_br_u32(&r, &n_layers32) != 0 ||
        tasr_br_u32(&r, &n_langs32) != 0) {
        lid_set_err(err, cap, "tinylid header truncated");
        return NULL;
    }
    size_t n_mels = n_mels32, d = d32, heads = heads32, n_layers = n_layers32, n_langs = n_langs32;
    if (heads == 0 || (d % heads) != 0 || (d % 2u) != 0 || n_layers > 64u ||
        n_mels < 1u || n_mels > 1024u || d > 8192u || n_langs == 0 || n_langs > 4096u) {
        lid_set_err(err, cap, "bad tinylid model header");
        return NULL;
    }

    size_t ffn[64];
    for (size_t l = 0; l < n_layers; l++) {
        uint32_t f32 = 0;
        if (tasr_br_u32(&r, &f32) != 0 || f32 > 65536u) {
            lid_set_err(err, cap, "bad tinylid ffn header");
            return NULL;
        }
        ffn[l] = f32;
    }

    TasrLid *m = (TasrLid *)calloc(1u, sizeof(TasrLid));
    char ***sister_names = (char ***)calloc(n_langs, sizeof(char **));
    size_t *n_snames = (size_t *)calloc(n_langs, sizeof(size_t));
    if (!m || !sister_names || !n_snames) {
        free(m);
        free(sister_names);
        free(n_snames);
        lid_set_err(err, cap, "out of memory");
        return NULL;
    }
    m->n_mels = n_mels;
    m->d = d;
    m->heads = heads;
    m->n_layers = n_layers;
    m->n_langs = n_langs;
    m->langs = (char **)calloc(n_langs, sizeof(char *));
    m->sisters = (LidSisters *)calloc(n_langs, sizeof(LidSisters));
    m->layers = (LidLayer *)calloc(n_layers ? n_layers : 1u, sizeof(LidLayer));
    if (!m->langs || !m->sisters || !m->layers) {
        lid_set_err(err, cap, "out of memory");
        goto fail;
    }

    for (size_t i = 0; i < n_langs; i++) {
        uint8_t slen = 0;
        if (tasr_br_u8(&r, &slen) != 0) { lid_set_err(err, cap, "tinylid langs truncated"); goto fail; }
        const uint8_t *raw = tasr_br_take(&r, slen);
        if (!raw) { lid_set_err(err, cap, "tinylid langs truncated"); goto fail; }

        /* Split on first NUL: code\0sister1,sister2 */
        size_t nul_pos = slen;
        for (size_t k = 0; k < slen; k++) {
            if (raw[k] == 0) { nul_pos = k; break; }
        }
        const char *ren = lid_renamed((const char *)raw, nul_pos);
        m->langs[i] = ren ? lid_strdup(ren) : lid_strndup((const char *)raw, nul_pos);
        if (!m->langs[i]) { lid_set_err(err, cap, "out of memory"); goto fail; }

        if (nul_pos + 1u < slen) {
            const char *rest = (const char *)(raw + nul_pos + 1u);
            size_t rlen = slen - nul_pos - 1u;
            size_t pos = 0;
            while (pos < rlen) {
                size_t comma = pos;
                while (comma < rlen && rest[comma] != ',') comma++;
                size_t clen = comma - pos;
                if (clen > 0) {
                    char **ns = (char **)realloc(sister_names[i], (n_snames[i] + 1u) * sizeof(char *));
                    if (!ns) { lid_set_err(err, cap, "out of memory"); goto fail; }
                    sister_names[i] = ns;
                    const char *sren = lid_renamed(rest + pos, clen);
                    sister_names[i][n_snames[i]] = sren ? lid_strdup(sren) : lid_strndup(rest + pos, clen);
                    if (!sister_names[i][n_snames[i]]) { lid_set_err(err, cap, "out of memory"); goto fail; }
                    n_snames[i]++;
                }
                pos = (comma < rlen) ? (comma + 1u) : rlen;
            }
        }
    }

    if (resolve_sisters(m->langs, n_langs, sister_names, n_snames, m->sisters) != 0) {
        lid_set_err(err, cap, "out of memory");
        goto fail;
    }

    /* Mel filterbank: n_mels x 201 f32 */
    float *mel_f = (float *)malloc(n_mels * TLID_N_BINS * sizeof(float));
    if (!mel_f) { lid_set_err(err, cap, "out of memory"); goto fail; }
    if (tasr_br_f32s(&r, mel_f, n_mels * TLID_N_BINS) != 0) {
        free(mel_f);
        lid_set_err(err, cap, "tinylid mel_filters truncated");
        goto fail;
    }
    int mrc = tasr_packed_from_rows(&m->mel_filters, mel_f, n_mels, TLID_N_BINS);
    free(mel_f);
    if (mrc != 0) { lid_set_err(err, cap, "out of memory"); goto fail; }

    if (br_linear(&r, d, n_mels * 3u, 1, &m->conv1, err, cap) != 0) goto fail;
    if (br_linear(&r, d, d * 3u, 1, &m->conv2, err, cap) != 0) goto fail;

    float q_scale = 1.0f / sqrtf((float)(d / heads));
    for (size_t l = 0; l < n_layers; l++) {
        LidLayer *ly = &m->layers[l];
        if (br_vec(&r, d, &ly->ln1_w, err, cap) != 0) goto fail;
        if (br_vec(&r, d, &ly->ln1_b, err, cap) != 0) goto fail;
        if (br_linear_qkv(&r, d, q_scale, &ly->qkv, err, cap) != 0) goto fail;
        if (br_linear(&r, d, d, 1, &ly->o, err, cap) != 0) goto fail;
        if (br_vec(&r, d, &ly->ln2_w, err, cap) != 0) goto fail;
        if (br_vec(&r, d, &ly->ln2_b, err, cap) != 0) goto fail;
        if (br_linear(&r, ffn[l], d, 1, &ly->fc1, err, cap) != 0) goto fail;
        if (br_linear(&r, d, ffn[l], 1, &ly->fc2, err, cap) != 0) goto fail;
    }

    if (br_vec(&r, d, &m->ln_out_w, err, cap) != 0) goto fail;
    if (br_vec(&r, d, &m->ln_out_b, err, cap) != 0) goto fail;
    if (br_mat(&r, 1u, d, &m->pool, err, cap) != 0) goto fail;
    float *pb = NULL;
    if (br_vec(&r, 1u, &pb, err, cap) != 0) goto fail;
    m->pool_b = pb[0];
    free(pb);
    if (br_vec(&r, d, &m->norm_w, err, cap) != 0) goto fail;
    if (br_vec(&r, d, &m->norm_b, err, cap) != 0) goto fail;
    if (br_linear(&r, n_langs, d, 1, &m->head, err, cap) != 0) goto fail;

    if (r.pos != r.len) {
        lid_set_err(err, cap, "trailing bytes in tinylid model file");
        goto fail;
    }

    fft400_init(&m->fft);
    m->pos = build_sinusoids(TLID_MAX_POS, d);
    if (!m->pos) { lid_set_err(err, cap, "out of memory"); goto fail; }

    for (size_t i = 0; i < n_langs; i++) {
        for (size_t k = 0; k < n_snames[i]; k++) free(sister_names[i][k]);
        free(sister_names[i]);
    }
    free(sister_names);
    free(n_snames);
    return m;

fail:
    for (size_t i = 0; i < n_langs; i++) {
        for (size_t k = 0; k < n_snames[i]; k++) free(sister_names[i][k]);
        free(sister_names[i]);
    }
    free(sister_names);
    free(n_snames);
    tasr_lid_close(m);
    return NULL;
}

TasrLid *tasr_lid_open(const char *lid_path, const char *vad_path,
                       TasrParallelFn par, void *par_user, int threads,
                       char *err, size_t cap) {
    if (!lid_path || !lid_path[0]) {
        lid_set_err(err, cap, "missing tinylid path");
        return NULL;
    }
    TasrBlob blob;
    memset(&blob, 0, sizeof(blob));
    if (tasr_blob_open(lid_path, 4u * 1024u * 1024u, &blob, err, cap) != 0) return NULL;

    TasrLid *lid = lid_from_bytes(blob.data, blob.size, err, cap);
    tasr_blob_close(&blob);
    if (!lid) return NULL;

    lid->exec.par = par;
    lid->exec.user = par_user;
    lid->exec.threads = threads > 0 ? threads : 1;
    lid->exec.serial = 0;

    if (vad_path && vad_path[0]) {
        TasrBlob vblob;
        memset(&vblob, 0, sizeof(vblob));
        if (tasr_blob_open(vad_path, 4u * 1024u * 1024u, &vblob, err, cap) != 0) {
            tasr_lid_close(lid);
            return NULL;
        }
        lid->vad = tasr_vad_open_bytes(vblob.data, vblob.size, err, cap);
        tasr_blob_close(&vblob);
        if (!lid->vad) {
            tasr_lid_close(lid);
            return NULL;
        }
    }
    return lid;
}

void tasr_lid_close(TasrLid *lid) {
    if (!lid) return;
    if (lid->langs) {
        for (size_t i = 0; i < lid->n_langs; i++) free(lid->langs[i]);
        free(lid->langs);
    }
    if (lid->sisters) {
        for (size_t i = 0; i < lid->n_langs; i++) free(lid->sisters[i].ids);
        free(lid->sisters);
    }
    tasr_packed_free(&lid->mel_filters);
    free(lid->pos);
    tasr_linear_free(&lid->conv1);
    tasr_linear_free(&lid->conv2);
    if (lid->layers) {
        for (size_t l = 0; l < lid->n_layers; l++) {
            LidLayer *ly = &lid->layers[l];
            free(ly->ln1_w);
            free(ly->ln1_b);
            tasr_linear_free(&ly->qkv);
            tasr_linear_free(&ly->o);
            free(ly->ln2_w);
            free(ly->ln2_b);
            tasr_linear_free(&ly->fc1);
            tasr_linear_free(&ly->fc2);
        }
        free(lid->layers);
    }
    free(lid->ln_out_w);
    free(lid->ln_out_b);
    free(lid->pool);
    free(lid->norm_w);
    free(lid->norm_b);
    tasr_linear_free(&lid->head);
    tasr_vad_free(lid->vad);
    free(lid);
}

uint32_t tasr_lid_num_langs(const TasrLid *lid) {
    return lid ? (uint32_t)lid->n_langs : 0u;
}

const char *tasr_lid_lang(const TasrLid *lid, uint32_t idx) {
    if (!lid || idx >= lid->n_langs) return NULL;
    return lid->langs[idx];
}

/* -------------------------------------------------------------------------
 * Windowed-Sinc Resampler (1 kHz .. 768 kHz -> 16 kHz)
 * ------------------------------------------------------------------------- */
static uint64_t u64_gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static size_t first_30s_len(size_t n, uint32_t rate) {
    uint64_t lim = (uint64_t)TLID_MAX_SAMPLES * (uint64_t)rate / (uint64_t)TLID_SAMPLE_RATE + 1024u;
    return (uint64_t)n < lim ? n : (size_t)lim;
}

static float *lid_resample(const float *input, size_t n_in, uint32_t from, uint32_t to, size_t *n_out) {
    *n_out = 0;
    if (n_in == 0 || !input) return NULL;
    if (from == to) {
        float *cp = (float *)malloc(n_in * sizeof(float));
        if (!cp) return NULL;
        memcpy(cp, input, n_in * sizeof(float));
        *n_out = n_in;
        return cp;
    }
    if (from < TLID_MIN_RATE || from > TLID_MAX_RATE || to < TLID_MIN_RATE || to > TLID_MAX_RATE) {
        return NULL;
    }
    uint64_t g = u64_gcd(from, to);
    size_t up = (size_t)(to / g);
    size_t down = (size_t)(from / g);
    double cutoff = (double)to / (double)from;
    if (cutoff > 1.0) cutoff = 1.0;
    size_t half = (size_t)ceil(16.0 / cutoff);
    size_t taps = 2u * half;
    size_t phases = up < 4096u ? up : 4096u;

    float *table = (float *)malloc(phases * taps * sizeof(float));
    double *w = (double *)malloc(taps * sizeof(double));
    if (!table || !w) {
        free(table);
        free(w);
        return NULL;
    }
    for (size_t ph = 0; ph < phases; ph++) {
        double frac = (double)ph / (double)phases;
        double norm = 0.0;
        for (size_t j = 0; j < taps; j++) {
            double dist = ((double)j - (double)half + 1.0) - frac;
            double x = dist * cutoff;
            double sinc = fabs(x) < 1e-9 ? 1.0 : sin(TLID_PI * x) / (TLID_PI * x);
            double win = 0.5 + 0.5 * cos(TLID_PI * dist / (double)half);
            if (win < 0.0) win = 0.0;
            w[j] = sinc * win;
            norm += w[j];
        }
        float *row = table + ph * taps;
        for (size_t j = 0; j < taps; j++) row[j] = (float)(w[j] / norm);
    }
    free(w);

    size_t out_len = (size_t)(((uint64_t)n_in * (uint64_t)up) / (uint64_t)down);
    float *out = (float *)malloc((out_len ? out_len : 1u) * sizeof(float));
    if (!out) {
        free(table);
        return NULL;
    }
    for (size_t o = 0; o < out_len; o++) {
        uint64_t pos = (uint64_t)o * (uint64_t)down;
        int64_t c = (int64_t)(pos / (uint64_t)up);
        size_t ph = (size_t)(((pos % (uint64_t)up) * (uint64_t)phases) / (uint64_t)up);
        const float *row = table + ph * taps;
        int64_t start = c - (int64_t)half + 1;
        float acc = 0.0f;
        if (start >= 0 && (size_t)start + taps <= n_in) {
            acc = lid_dot(input + (size_t)start, row, taps);
        } else {
            float norm = 0.0f;
            for (size_t j = 0; j < taps; j++) {
                int64_t idx = start + (int64_t)j;
                if (idx >= 0 && (size_t)idx < n_in) {
                    acc += row[j] * input[(size_t)idx];
                    norm += row[j];
                }
            }
            acc = fabsf(norm) > 1e-9f ? (acc / norm) : 0.0f;
        }
        out[o] = acc;
    }
    free(table);
    *n_out = out_len;
    return out;
}

/* -------------------------------------------------------------------------
 * Log-Mel & Transformer Forward Pass
 * ------------------------------------------------------------------------- */
typedef struct {
    const LidFft400 *fft;
    const float     *audio;
    size_t           audio_len;
    size_t           frames;
    float           *power;
} MelFftCtx;

static void mel_fft_task(void *vctx, size_t blk) {
    const MelFftCtx *ctx = (const MelFftCtx *)vctx;
    size_t t0 = blk * 64u;
    size_t t1 = t0 + 64u;
    if (t1 > ctx->frames) t1 = ctx->frames;
    int64_t last = (int64_t)ctx->audio_len - 1;
    float win[TLID_N_FFT];

    for (size_t t = t0; t < t1; t++) {
        int64_t start = (int64_t)(t * TLID_HOP) - (int64_t)(TLID_N_FFT / 2u);
        if (start >= 0 && (size_t)start + TLID_N_FFT <= ctx->audio_len) {
            memcpy(win, ctx->audio + (size_t)start, TLID_N_FFT * sizeof(float));
        } else {
            for (size_t k = 0; k < TLID_N_FFT; k++) {
                int64_t idx = start + (int64_t)k;
                if (idx < 0) idx = -idx;
                if (idx > last) idx = 2 * last - idx;
                if (idx < 0) idx = 0;
                if (idx > last) idx = last;
                win[k] = ctx->audio[(size_t)idx];
            }
        }
        fft400_power(ctx->fft, win, ctx->power + t * TLID_N_BINS);
    }
}

static float *lid_log_mel(const TasrLid *m, const float *audio, size_t audio_len, size_t *out_frames) {
    size_t frames = audio_len / TLID_HOP;
    *out_frames = frames;
    float *power = (float *)malloc(frames * TLID_N_BINS * sizeof(float));
    float *mel = (float *)malloc(frames * m->n_mels * sizeof(float));
    if (!power || !mel) {
        free(power);
        free(mel);
        return NULL;
    }
    MelFftCtx ctx = { .fft = &m->fft, .audio = audio, .audio_len = audio_len, .frames = frames, .power = power };
    size_t n_blks = (frames + 63u) / 64u;
    tasr_exec_run(&m->exec, n_blks, frames * 8000u, mel_fft_task, &ctx);

    tasr_gemm_into(&m->exec, power, frames, &m->mel_filters, NULL, mel);
    free(power);

    float mx = -1e30f;
    size_t total = frames * m->n_mels;
    for (size_t i = 0; i < total; i++) {
        float v = mel[i] > 1e-10f ? mel[i] : 1e-10f;
        float lv = tasr_ln(v) * TLID_LOG10_E;
        mel[i] = lv;
        if (lv > mx) mx = lv;
    }
    float floor_v = mx - 8.0f;
    for (size_t i = 0; i < total; i++) {
        float v = mel[i] > floor_v ? mel[i] : floor_v;
        mel[i] = (v + 4.0f) * 0.25f;
    }
    return mel;
}

static float *lid_im2col(const float *x, size_t frames, size_t ch, size_t out_frames, size_t stride) {
    float *col = (float *)calloc(out_frames * ch * 3u, sizeof(float));
    if (!col) return NULL;
    for (size_t t = 0; t < out_frames; t++) {
        float *row = col + t * ch * 3u;
        for (size_t j = 0; j < 3u; j++) {
            int64_t src = (int64_t)(t * stride + j) - 1;
            if (src < 0 || (size_t)src >= frames) continue;
            const float *s = x + (size_t)src * ch;
            for (size_t i = 0; i < ch; i++) row[i * 3u + j] = s[i];
        }
    }
    return col;
}

typedef struct {
    const float *qkv;
    float       *ctx_out;
    size_t       d;
    size_t       dh;
    size_t       rows;
    size_t       t;
} LidHeadCtx;

static void lid_head_task(void *vctx, size_t hd) {
    const LidHeadCtx *c = (const LidHeadCtx *)vctx;
    size_t col0 = hd * c->dh;
    size_t qkv_stride = 3u * c->d;
    float *att = (float *)malloc(c->rows * c->t * sizeof(float));
    if (!att) return;
    /* q_scale is already baked into Q in br_linear_qkv, so scale = 1.0f */
    tasr_gemm_attn_qk(c->qkv + col0, qkv_stride,
                      c->qkv + c->d + col0, qkv_stride,
                      c->rows, c->t, c->dh, 1.0f, att);
    for (size_t i = 0; i < c->rows; i++) {
        tasr_softmax_inplace(att + i * c->t, c->t);
    }
    tasr_gemm_attn_wv(att, c->qkv + 2u * c->d + col0, qkv_stride,
                      c->rows, c->t, c->dh, c->ctx_out + col0, c->d);
    free(att);
}

static float *lid_layer(const TasrLid *m, const float *x, size_t t, size_t rows, const LidLayer *ly) {
    size_t d = m->d;
    size_t dh = d / m->heads;

    float *h = (float *)malloc(t * d * sizeof(float));
    float *qkv = (float *)malloc(t * 3u * d * sizeof(float));
    float *ctx = (float *)malloc(rows * d * sizeof(float));
    if (!h || !qkv || !ctx) {
        free(h);
        free(qkv);
        free(ctx);
        return NULL;
    }
    memcpy(h, x, t * d * sizeof(float));
    for (size_t i = 0; i < t; i++) {
        tasr_layer_norm_inplace(h + i * d, d, ly->ln1_w, ly->ln1_b, 1e-5f);
    }
    tasr_linear_apply_into(&m->exec, &ly->qkv, h, t, qkv);
    free(h);

    LidHeadCtx hctx = { .qkv = qkv, .ctx_out = ctx, .d = d, .dh = dh, .rows = rows, .t = t };
    tasr_exec_run(&m->exec, m->heads, 2u * rows * t * dh * m->heads, lid_head_task, &hctx);
    free(qkv);

    float *out_x = (float *)malloc(rows * d * sizeof(float));
    float *proj = (float *)malloc(rows * d * sizeof(float));
    if (!out_x || !proj) {
        free(ctx);
        free(out_x);
        free(proj);
        return NULL;
    }
    memcpy(out_x, x, rows * d * sizeof(float));
    tasr_linear_apply_into(&m->exec, &ly->o, ctx, rows, proj);
    free(ctx);
    for (size_t i = 0; i < rows * d; i++) out_x[i] += proj[i];

    float *h2 = (float *)malloc(rows * d * sizeof(float));
    float *ff = (float *)malloc(rows * ly->fc1.n * sizeof(float));
    if (!h2 || !ff) {
        free(out_x);
        free(proj);
        free(h2);
        free(ff);
        return NULL;
    }
    memcpy(h2, out_x, rows * d * sizeof(float));
    for (size_t i = 0; i < rows; i++) {
        tasr_layer_norm_inplace(h2 + i * d, d, ly->ln2_w, ly->ln2_b, 1e-5f);
    }
    tasr_linear_apply_into(&m->exec, &ly->fc1, h2, rows, ff);
    free(h2);
    tasr_gelu_inplace(ff, rows * ly->fc1.n);
    tasr_linear_apply_into(&m->exec, &ly->fc2, ff, rows, proj);
    free(ff);
    for (size_t i = 0; i < rows * d; i++) out_x[i] += proj[i];
    free(proj);
    return out_x;
}

static int lid_classify(const TasrLid *m, const float *mel, size_t frames, size_t valid, float *probs_out) {
    size_t d = m->d;
    float *col1 = lid_im2col(mel, frames, m->n_mels, frames, 1u);
    float *h = (float *)malloc(frames * d * sizeof(float));
    if (!col1 || !h) {
        free(col1);
        free(h);
        return -1;
    }
    tasr_linear_apply_into(&m->exec, &m->conv1, col1, frames, h);
    free(col1);
    tasr_gelu_inplace(h, frames * d);

    size_t t = frames / 2u;
    float *col2 = lid_im2col(h, frames, d, t, 2u);
    free(h);
    float *x = (float *)malloc(t * d * sizeof(float));
    if (!col2 || !x) {
        free(col2);
        free(x);
        return -1;
    }
    tasr_linear_apply_into(&m->exec, &m->conv2, col2, t, x);
    free(col2);
    tasr_gelu_inplace(x, t * d);
    for (size_t i = 0; i < t * d; i++) x[i] += m->pos[i];

    size_t cur_rows = t;
    for (size_t l = 0; l < m->n_layers; l++) {
        size_t rows = (l + 1u == m->n_layers) ? valid : t;
        float *next = lid_layer(m, x, t, rows, &m->layers[l]);
        free(x);
        if (!next) return -1;
        x = next;
        cur_rows = rows;
    }

    for (size_t i = 0; i < cur_rows; i++) {
        tasr_layer_norm_inplace(x + i * d, d, m->ln_out_w, m->ln_out_b, 1e-5f);
    }

    float *score = (float *)malloc(valid * sizeof(float));
    float *pooled = (float *)calloc(d, sizeof(float));
    if (!score || !pooled) {
        free(x);
        free(score);
        free(pooled);
        return -1;
    }
    for (size_t i = 0; i < valid; i++) {
        score[i] = lid_dot(x + i * d, m->pool, d) + m->pool_b;
    }
    tasr_softmax_inplace(score, valid);
    for (size_t i = 0; i < valid; i++) {
        const float *row = x + i * d;
        float w = score[i];
        for (size_t j = 0; j < d; j++) pooled[j] += w * row[j];
    }
    free(x);
    free(score);

    tasr_layer_norm_inplace(pooled, d, m->norm_w, m->norm_b, 1e-5f);
    tasr_linear_apply_into(&m->exec, &m->head, pooled, 1u, probs_out);
    free(pooled);
    tasr_softmax_inplace(probs_out, m->n_langs);
    return 0;
}

static int lid_predict_16k(const TasrLid *lid, const float *pcm16k, size_t n_in, int exact_30s, float *probs_out) {
    size_t n = n_in < TLID_MAX_SAMPLES ? n_in : TLID_MAX_SAMPLES;
    size_t step = 2u * TLID_HOP; /* 320 samples = 20 ms */
    size_t padded = exact_30s ? TLID_MAX_SAMPLES : (((n + step - 1u) / step) ? ((n + step - 1u) / step) * step : step);

    float *x = (float *)calloc(padded, sizeof(float));
    if (!x) return -1;
    if (n > 0 && pcm16k) memcpy(x, pcm16k, n * sizeof(float));

    size_t frames = 0;
    float *mel = lid_log_mel(lid, x, padded, &frames);
    free(x);
    if (!mel) return -1;

    size_t valid = n / step;
    if (valid < 1u) valid = 1u;
    if (valid > padded / step) valid = padded / step;

    int rc = lid_classify(lid, mel, frames, valid, probs_out);
    free(mel);
    return rc;
}

int tasr_lid_predict(const TasrLid *lid, const float *pcm, size_t n, uint32_t sample_rate,
                     int exact_30s, float *probs_out) {
    if (!lid || !probs_out || (!pcm && n > 0)) return -1;
    if (sample_rate == TLID_SAMPLE_RATE) {
        return lid_predict_16k(lid, pcm, n, exact_30s, probs_out);
    }
    if (sample_rate < TLID_MIN_RATE || sample_rate > TLID_MAX_RATE) return -1;

    size_t sub_n = first_30s_len(n, sample_rate);
    size_t res_n = 0;
    float *res = lid_resample(pcm, sub_n, sample_rate, TLID_SAMPLE_RATE, &res_n);
    if (!res && sub_n > 0) return -1;
    int rc = lid_predict_16k(lid, res, res_n, exact_30s, probs_out);
    free(res);
    return rc;
}

/* -------------------------------------------------------------------------
 * Silero VAD Speech Extractor & Sister-Language Restrict / Detect
 * ------------------------------------------------------------------------- */
typedef struct {
    size_t s;
    size_t e;
} SpeechRange;

static float *lid_extract_speech(const TasrLid *lid, const float *audio, size_t n, size_t *out_n) {
    *out_n = 0;
    if (!lid->vad || !audio || n == 0) return NULL;

    TasrVadState vst;
    tasr_vad_state_init(&vst);

    SpeechRange *raw = NULL;
    size_t n_raw = 0, cap_raw = 0;
    int has_start = 0, has_quiet = 0;
    size_t start = 0, quiet = 0, end = 0;
    size_t n_chunks = n / TASR_VAD_CHUNK;

    for (size_t ci = 0; ci < n_chunks; ci++) {
        size_t at = ci * TASR_VAD_CHUNK;
        float p = tasr_vad_chunk(lid->vad, &vst, audio + at);
        end = at + TASR_VAD_CHUNK;
        if (!has_start) {
            if (p > TLID_VAD_ON) {
                has_start = 1;
                start = at;
                has_quiet = 0;
            }
        } else if (p > TLID_VAD_OFF) {
            has_quiet = 0;
        } else {
            if (!has_quiet) {
                has_quiet = 1;
                quiet = at;
            }
            if (end - quiet >= TLID_VAD_MIN_SILENCE) {
                if (quiet - start >= TLID_VAD_MIN_SPEECH) {
                    if (n_raw == cap_raw) {
                        size_t ncap = cap_raw ? (cap_raw * 2u) : 16u;
                        SpeechRange *nr = (SpeechRange *)realloc(raw, ncap * sizeof(SpeechRange));
                        if (!nr) { free(raw); return NULL; }
                        raw = nr;
                        cap_raw = ncap;
                    }
                    raw[n_raw].s = start;
                    raw[n_raw].e = quiet;
                    n_raw++;
                }
                has_start = 0;
                has_quiet = 0;
            }
        }
    }
    if (has_start) {
        size_t e = has_quiet ? quiet : end;
        if (e - start >= TLID_VAD_MIN_SPEECH) {
            if (n_raw == cap_raw) {
                size_t ncap = cap_raw ? (cap_raw * 2u) : 16u;
                SpeechRange *nr = (SpeechRange *)realloc(raw, ncap * sizeof(SpeechRange));
                if (!nr) { free(raw); return NULL; }
                raw = nr;
                cap_raw = ncap;
            }
            raw[n_raw].s = start;
            raw[n_raw].e = e;
            n_raw++;
        }
    }

    if (n_raw == 0) {
        free(raw);
        return NULL;
    }

    /* Pad and merge overlapping ranges */
    SpeechRange *merged = (SpeechRange *)malloc(n_raw * sizeof(SpeechRange));
    if (!merged) { free(raw); return NULL; }
    size_t n_merged = 0;
    size_t total = 0;
    for (size_t i = 0; i < n_raw; i++) {
        size_t s = raw[i].s > TLID_VAD_PAD ? (raw[i].s - TLID_VAD_PAD) : 0u;
        size_t e = raw[i].e + TLID_VAD_PAD;
        if (e > n) e = n;
        if (n_merged > 0 && s <= merged[n_merged - 1u].e) {
            if (e > merged[n_merged - 1u].e) merged[n_merged - 1u].e = e;
        } else {
            merged[n_merged].s = s;
            merged[n_merged].e = e;
            n_merged++;
        }
    }
    free(raw);
    for (size_t i = 0; i < n_merged; i++) total += merged[i].e - merged[i].s;
    float *out = (float *)malloc((total ? total : 1u) * sizeof(float));
    if (!out) { free(merged); return NULL; }
    size_t pos = 0;
    for (size_t i = 0; i < n_merged; i++) {
        size_t len = merged[i].e - merged[i].s;
        memcpy(out + pos, audio + merged[i].s, len * sizeof(float));
        pos += len;
    }
    free(merged);
    *out_n = total;
    return out;
}

static size_t code_base_len(const char *code, size_t len) {
    size_t i = 0;
    while (i < len && code[i] != '-' && code[i] != '_') i++;
    return i;
}

static int lid_allows(const char *allowed, size_t alen, const char *lang) {
    size_t llen = strlen(lang);
    if (lid_ascii_ieq_n(allowed, alen, lang, llen)) return 1;
    size_t abase = code_base_len(allowed, alen);
    if (lid_ascii_ieq_n(allowed, abase, lang, llen)) return 1;
    size_t lbase = code_base_len(lang, llen);
    if (abase == alen && lid_ascii_ieq_n(allowed, alen, lang, lbase)) return 1;
    return 0;
}

typedef struct {
    const char *ptr;
    size_t      len;
} CandSpan;

static CandSpan *parse_candidates(const char *candidates, size_t *n_out) {
    *n_out = 0;
    if (!candidates || !candidates[0]) return NULL;
    size_t cap = 16u;
    CandSpan *arr = (CandSpan *)malloc(cap * sizeof(CandSpan));
    if (!arr) return NULL;
    const char *p = candidates;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ',') p++;
        const char *end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) end--;
        if (end > start) {
            if (*n_out == cap) {
                size_t ncap = cap * 2u;
                CandSpan *na = (CandSpan *)realloc(arr, ncap * sizeof(CandSpan));
                if (!na) { free(arr); *n_out = 0; return NULL; }
                arr = na;
                cap = ncap;
            }
            arr[*n_out].ptr = start;
            arr[*n_out].len = (size_t)(end - start);
            (*n_out)++;
        }
        if (*p == ',') p++;
    }
    return arr;
}

static void lid_restrict_probs(const TasrLid *lid, const float *probs,
                               const CandSpan *cands, size_t n_cands, float *out) {
    size_t n = lid->n_langs;
    uint8_t *ok = (uint8_t *)calloc(n, 1u);
    if (!ok) {
        memcpy(out, probs, n * sizeof(float));
        return;
    }
    int any_ok = 0;
    for (size_t i = 0; i < n; i++) {
        for (size_t c = 0; c < n_cands; c++) {
            if (lid_allows(cands[c].ptr, cands[c].len, lid->langs[i])) {
                ok[i] = 1u;
                any_ok = 1;
                break;
            }
        }
    }
    if (!any_ok) {
        free(ok);
        memcpy(out, probs, n * sizeof(float));
        return;
    }

    size_t other = SIZE_MAX;
    for (size_t i = 0; i < n; i++) {
        if (strcmp(lid->langs[i], "other") == 0) {
            other = i;
            break;
        }
    }

    memset(out, 0, n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        if (ok[i] || i == other) {
            out[i] += probs[i];
            continue;
        }
        size_t best = SIZE_MAX;
        for (size_t s = 0; s < lid->sisters[i].n; s++) {
            size_t j = lid->sisters[i].ids[s];
            if (j < n && ok[j]) {
                if (best == SIZE_MAX || probs[j] > probs[best]) best = j;
            }
        }
        if (best != SIZE_MAX) out[best] += probs[i];
        else if (other != SIZE_MAX) out[other] += probs[i];
    }
    free(ok);

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) sum += out[i];
    if (sum > 0.0f) {
        for (size_t i = 0; i < n; i++) out[i] /= sum;
    }
}

int tasr_lid_detect(const TasrLid *lid, const float *pcm16k, size_t n,
                    const char *candidates, char *lang_out, size_t lang_cap, float *prob_out) {
    if (!lang_out || lang_cap == 0) return -1;
    lang_out[0] = '\0';
    if (!lid || (!pcm16k && n > 0)) return -1;
    if (n == 0) return 0;

    float *speech_buf = NULL;
    const float *x = pcm16k;
    size_t xn = n;
    if (lid->vad) {
        size_t sn = 0;
        speech_buf = lid_extract_speech(lid, pcm16k, n, &sn);
        if (!speech_buf || sn == 0) {
            free(speech_buf);
            return 0;
        }
        x = speech_buf;
        xn = sn;
    }

    float *probs = (float *)malloc(lid->n_langs * sizeof(float));
    float *rprobs = (float *)malloc(lid->n_langs * sizeof(float));
    if (!probs || !rprobs) {
        free(speech_buf);
        free(probs);
        free(rprobs);
        return -1;
    }

    if (lid_predict_16k(lid, x, xn, 0, probs) != 0) {
        free(speech_buf);
        free(probs);
        free(rprobs);
        return -1;
    }
    free(speech_buf);

    size_t n_cands = 0;
    CandSpan *cands = parse_candidates(candidates, &n_cands);
    lid_restrict_probs(lid, probs, cands, n_cands, rprobs);

    size_t best = SIZE_MAX;
    for (size_t i = 0; i < lid->n_langs; i++) {
        int eligible = 0;
        if (n_cands == 0) {
            eligible = (strcmp(lid->langs[i], "other") != 0 && strcmp(lid->langs[i], "nospeech") != 0);
        } else {
            for (size_t c = 0; c < n_cands; c++) {
                if (lid_allows(cands[c].ptr, cands[c].len, lid->langs[i])) {
                    eligible = 1;
                    break;
                }
            }
        }
        if (eligible) {
            if (best == SIZE_MAX || rprobs[i] > rprobs[best]) best = i;
        }
    }

    if (best == SIZE_MAX) {
        free(cands);
        free(probs);
        free(rprobs);
        return 0;
    }

    const char *lang = lid->langs[best];
    size_t llen = strlen(lang);
    const char *out_ptr = lang;
    size_t out_len = llen;
    for (size_t c = 0; c < n_cands; c++) {
        if (lid_allows(cands[c].ptr, cands[c].len, lang)) {
            if (cands[c].len >= llen) {
                out_ptr = cands[c].ptr;
                out_len = cands[c].len;
            }
            break;
        }
    }

    if (out_len >= lang_cap) {
        free(cands);
        free(probs);
        free(rprobs);
        return -1;
    }
    memcpy(lang_out, out_ptr, out_len);
    lang_out[out_len] = '\0';
    if (prob_out) *prob_out = rprobs[best];

    free(cands);
    free(probs);
    free(rprobs);
    return 1;
}
