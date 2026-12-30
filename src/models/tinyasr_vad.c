/* Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx) and RMS energy fallback.
 * Ported line-by-line from tinyasr/src/vad.rs. */

#include "models/tinyasr_internal.h"
#include "formats/public/tinyasr_io.h"
#include "operations/public/tinyasr_kernels.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    VAD_CHUNK = 512,
    VAD_CTX   = 64,
    VAD_H     = 128
};

typedef struct {
    TasrPacked w;     /* cout x (cin * 3), [in channel][tap] */
    float     *b;     /* cout */
    size_t     stride;
    size_t     cin;
    size_t     cout;
} VadConv;

struct TasrVad {
    TasrPacked basis;    /* 258 x 256: rows 0..129 real, 129..258 imaginary */
    VadConv    convs[4];
    TasrPacked w_ih;     /* 4*H x H */
    TasrPacked w_hh;     /* 4*H x H */
    float      b[4 * VAD_H]; /* b_ih + b_hh */
    float      out_w[VAD_H];
    float      out_b;
};

static void vad_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) {
        snprintf(err, cap, "%s", msg);
    }
}

static const float *vad_find_f32(const TasrOnnxGraph *g, const char *pfx,
                                 const char *name, size_t expected_n,
                                 char *err, size_t cap) {
    char key[160];
    int n = snprintf(key, sizeof(key), "%s%s", pfx, name);
    if (n < 0 || (size_t)n >= sizeof(key)) {
        vad_set_err(err, cap, "silero_vad.onnx: tensor name too long");
        return NULL;
    }
    const TasrOnnxTensor *t = tasr_onnx_find(g, key);
    if (!t || !t->data) {
        vad_set_err(err, cap, "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)");
        return NULL;
    }
    if (t->count != expected_n) {
        vad_set_err(err, cap, "silero_vad.onnx: a weight has an unexpected size (Silero VAD v5 or v6 expected)");
        return NULL;
    }
    return t->data;
}

void tasr_vad_free(TasrVad *v) {
    if (!v) {
        return;
    }
    tasr_packed_free(&v->basis);
    for (size_t i = 0; i < 4; ++i) {
        tasr_packed_free(&v->convs[i].w);
        free(v->convs[i].b);
    }
    tasr_packed_free(&v->w_ih);
    tasr_packed_free(&v->w_hh);
    free(v);
}

TasrVad *tasr_vad_open_bytes(const uint8_t *onnx_bytes, size_t len, char *err, size_t cap) {
    if (!onnx_bytes || len == 0) {
        vad_set_err(err, cap, "silero_vad.onnx: empty input");
        return NULL;
    }
    TasrOnnxGraph g;
    memset(&g, 0, sizeof(g));
    if (tasr_onnx_parse(onnx_bytes, len, &g, err, cap) != 0) {
        return NULL;
    }

    const char *pfx = tasr_onnx_find(&g, "16k/stft.forward_basis_buffer")
                          ? "16k/"
                          : "If_0_then_branch__Inline_0__";

    TasrVad *v = (TasrVad *)calloc(1, sizeof(*v));
    if (!v) {
        tasr_onnx_free(&g);
        vad_set_err(err, cap, "silero_vad.onnx: out of memory");
        return NULL;
    }

    const float *basis = vad_find_f32(&g, pfx, "stft.forward_basis_buffer", 258u * 256u, err, cap);
    if (!basis || tasr_packed_from_rows(&v->basis, basis, 258u, 256u) != 0) {
        if (basis) {
            vad_set_err(err, cap, "silero_vad.onnx: out of memory");
        }
        goto fail;
    }

    static const size_t conv_cfg[4][3] = {
        {129u, 128u, 1u},
        {128u,  64u, 2u},
        { 64u,  64u, 2u},
        { 64u, 128u, 1u},
    };
    for (size_t i = 0; i < 4; ++i) {
        size_t cin    = conv_cfg[i][0];
        size_t cout   = conv_cfg[i][1];
        size_t stride = conv_cfg[i][2];
        char wname[64];
        char bname[64];
        snprintf(wname, sizeof(wname), "encoder.%zu.reparam_conv.weight", i);
        snprintf(bname, sizeof(bname), "encoder.%zu.reparam_conv.bias", i);
        const float *wt = vad_find_f32(&g, pfx, wname, cout * cin * 3u, err, cap);
        const float *bt = vad_find_f32(&g, pfx, bname, cout, err, cap);
        if (!wt || !bt) {
            goto fail;
        }
        if (tasr_packed_from_rows(&v->convs[i].w, wt, cout, cin * 3u) != 0) {
            vad_set_err(err, cap, "silero_vad.onnx: out of memory");
            goto fail;
        }
        v->convs[i].b = (float *)malloc(cout * sizeof(float));
        if (!v->convs[i].b) {
            vad_set_err(err, cap, "silero_vad.onnx: out of memory");
            goto fail;
        }
        memcpy(v->convs[i].b, bt, cout * sizeof(float));
        v->convs[i].stride = stride;
        v->convs[i].cin    = cin;
        v->convs[i].cout   = cout;
    }

    const float *bi    = vad_find_f32(&g, pfx, "decoder.rnn.bias_ih", 4u * VAD_H, err, cap);
    const float *bh    = vad_find_f32(&g, pfx, "decoder.rnn.bias_hh", 4u * VAD_H, err, cap);
    const float *w_ih  = vad_find_f32(&g, pfx, "decoder.rnn.weight_ih", 4u * VAD_H * VAD_H, err, cap);
    const float *w_hh  = vad_find_f32(&g, pfx, "decoder.rnn.weight_hh", 4u * VAD_H * VAD_H, err, cap);
    const float *out_w = vad_find_f32(&g, pfx, "decoder.decoder.2.weight", VAD_H, err, cap);
    const float *out_b = vad_find_f32(&g, pfx, "decoder.decoder.2.bias", 1u, err, cap);
    if (!bi || !bh || !w_ih || !w_hh || !out_w || !out_b) {
        goto fail;
    }

    if (tasr_packed_from_rows(&v->w_ih, w_ih, 4u * VAD_H, VAD_H) != 0 ||
        tasr_packed_from_rows(&v->w_hh, w_hh, 4u * VAD_H, VAD_H) != 0) {
        vad_set_err(err, cap, "silero_vad.onnx: out of memory");
        goto fail;
    }
    for (size_t j = 0; j < 4u * VAD_H; ++j) {
        v->b[j] = bi[j] + bh[j];
    }
    memcpy(v->out_w, out_w, VAD_H * sizeof(float));
    v->out_b = out_b[0];

    tasr_onnx_free(&g);
    return v;

fail:
    tasr_onnx_free(&g);
    tasr_vad_free(v);
    return NULL;
}

void tasr_vad_state_init(TasrVadState *st) {
    if (st) {
        memset(st, 0, sizeof(*st));
    }
}

/* Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch). */
static void vad_im2col(const float *x, size_t frames, size_t ch,
                       size_t out_frames, size_t stride, float *col) {
    size_t row_w = ch * 3u;
    memset(col, 0, out_frames * row_w * sizeof(float));
    for (size_t t = 0; t < out_frames; ++t) {
        float *row = col + t * row_w;
        for (size_t j = 0; j < 3u; ++j) {
            ptrdiff_t src = (ptrdiff_t)(t * stride + j) - 1;
            if (src < 0 || (size_t)src >= frames) {
                continue;
            }
            const float *s = x + (size_t)src * ch;
            for (size_t i = 0; i < ch; ++i) {
                row[i * 3u + j] = s[i];
            }
        }
    }
}

float tasr_vad_energy_chunk(const float *x512) {
    if (!x512) {
        return 0.0f;
    }
    float rms = sqrtf(tasr_sum_sq(x512, VAD_CHUNK) * (1.0f / (float)VAD_CHUNK));
    float db  = 20.0f * log10f(rms + 1e-7f);
    return tasr_sigmoid((db + 38.0f) * 0.25f);
}

float tasr_vad_chunk(const TasrVad *v, TasrVadState *st, const float *x512) {
    if (!x512) {
        return 0.0f;
    }
    if (!v || !st) {
        return tasr_vad_energy_chunk(x512);
    }

    /* Context (64) + chunk (512), reflect-padded by 64 on the right -> 640 samples. */
    float a[VAD_CTX + VAD_CHUNK + 64];
    const size_t n = VAD_CTX + VAD_CHUNK;
    memcpy(a, st->ctx, VAD_CTX * sizeof(float));
    memcpy(a + VAD_CTX, x512, VAD_CHUNK * sizeof(float));
    for (size_t i = 0; i < 64u; ++i) {
        a[n + i] = a[n - 2u - i];
    }
    memcpy(st->ctx, x512 + (VAD_CHUNK - VAD_CTX), VAD_CTX * sizeof(float));

    /* STFT magnitudes: 4 frames x 129 bins (time-major). */
    const size_t t_stft = (sizeof(a) / sizeof(a[0]) - 256u) / 128u + 1u; /* 4 */
    float frames_buf[4 * 256];
    for (size_t i = 0; i < t_stft; ++i) {
        memcpy(frames_buf + i * 256u, a + i * 128u, 256u * sizeof(float));
    }

    TasrExec serial;
    memset(&serial, 0, sizeof(serial));
    serial.serial = 1;

    float spec[4 * 258];
    tasr_gemm_into(&serial, frames_buf, t_stft, &v->basis, NULL, spec);

    float h_buf0[4 * 129];
    float h_buf1[4 * 129];
    float col_buf[4 * 129 * 3];

    for (size_t i = 0; i < t_stft; ++i) {
        const float *r = spec + i * 258u;
        float *dst = h_buf0 + i * 129u;
        for (size_t k = 0; k < 129u; ++k) {
            float re = r[k];
            float im = r[129u + k];
            dst[k] = sqrtf(re * re + im * im);
        }
    }

    float *h_cur  = h_buf0;
    float *h_next = h_buf1;
    size_t cur_frames = t_stft;
    size_t cur_ch     = 129u;

    for (size_t ci = 0; ci < 4u; ++ci) {
        const VadConv *c = &v->convs[ci];
        size_t out_t = (cur_frames - 1u) / c->stride + 1u;
        vad_im2col(h_cur, cur_frames, cur_ch, out_t, c->stride, col_buf);
        tasr_gemm_into(&serial, col_buf, out_t, &c->w, c->b, h_next);
        size_t total = out_t * c->cout;
        for (size_t k = 0; k < total; ++k) {
            if (h_next[k] < 0.0f) {
                h_next[k] = 0.0f;
            }
        }
        float *tmp = h_cur;
        h_cur  = h_next;
        h_next = tmp;
        cur_frames = out_t;
        cur_ch     = c->cout;
    }

    /* One frame of 128 left: LSTM cell (gates i, f, g, o). */
    float gi[4 * VAD_H];
    float gh[4 * VAD_H];
    tasr_gemm_into(&serial, h_cur, 1u, &v->w_ih, v->b, gi);
    tasr_gemm_into(&serial, st->h, 1u, &v->w_hh, NULL, gh);

    for (size_t j = 0; j < VAD_H; ++j) {
        float g_i = tasr_sigmoid(gi[j] + gh[j]);
        float g_f = tasr_sigmoid(gi[VAD_H + j] + gh[VAD_H + j]);
        float g_c = tasr_tanh(gi[2u * VAD_H + j] + gh[2u * VAD_H + j]);
        float g_o = tasr_sigmoid(gi[3u * VAD_H + j] + gh[3u * VAD_H + j]);
        st->c[j] = g_f * st->c[j] + g_i * g_c;
        st->h[j] = g_o * tasr_tanh(st->c[j]);
    }

    float z = v->out_b;
    for (size_t j = 0; j < VAD_H; ++j) {
        float hv = st->h[j] > 0.0f ? st->h[j] : 0.0f;
        z += hv * v->out_w[j];
    }
    return tasr_sigmoid(z);
}
