#pragma once
/* Pure operations module for native C23 TinyASR math, SIMD GEMM (FP32 / INT4 / INT8),
 * 80-bin Kaldi log-mel Fbank, and 400-pt Whisper log-mel spectrogram.
 * Depends only on core + memory + operations/public/cpu_caps.h. */

#include <stddef.h>
#include <stdint.h>

#define TASR_FBANK_BINS  80
#define TASR_FBANK_LEN   400
#define TASR_FBANK_SHIFT 160
#define TASR_FBANK_FFT   512
#define TASR_PANEL_NR    16

/* Parallel-for hook (compatible with vkllm's pool_run without circular module deps). */
typedef void (*TasrTaskFn)(void *ctx, size_t i);
typedef void (*TasrParallelFn)(void *user, size_t count, TasrTaskFn fn, void *ctx);

typedef struct {
    TasrParallelFn par;
    void          *user;
    int            threads;
    int            serial; /* nonzero forces single-threaded execution (e.g., beam search) */
} TasrExec;

void tasr_exec_run(const TasrExec *ex, size_t count, size_t work, TasrTaskFn fn, void *ctx);

/* -------------------------------------------------------------------------
 * Packed FP32 and Quantized INT4/INT8 Matrix Structures
 * ------------------------------------------------------------------------- */
typedef struct {
    size_t n;     /* output columns */
    size_t k;     /* input cols */
    float *data;  /* ceil(n / 16) * k * 16 */
} TasrPacked;

typedef struct {
    size_t   n;       /* output columns */
    size_t   k;       /* input cols */
    size_t   group;   /* weights per scale group (divides k, multiple of 16) */
    int      is_int4; /* 1 = signed int4 (-8..7), 0 = signed int8 (-128..127) */
    int      k_pad;   /* k rounded up to multiple of 16 (equals k when k % group == 0) */
    int8_t  *w_i8;    /* row-major [n * k] unpacked signed weights for fast AVX2/AVX-VNNI/NEON/ref */
    uint8_t *w_u8;    /* optional [n * k] (w_i8 + 128) or panel-packed layout for VNNI/sdot */
    float   *scales;  /* [n * (k / group)] per-group f32 scales */
    int32_t *w_sum;   /* [n * (k / group)] per-group sum of signed weights for unsigned-bias compensation */
} TasrQuant;

typedef struct {
    size_t  n;
    size_t  k;
    int8_t *w;      /* [n * k] */
    float  *scales; /* [n] */
} TasrQuantF;

enum {
    TASR_LIN_NONE   = 0,
    TASR_LIN_F32    = 1,
    TASR_LIN_QUANT  = 2,
    TASR_LIN_QUANTF = 3
};

typedef struct {
    int        kind;
    size_t     n;
    size_t     k;
    TasrPacked f32;
    TasrQuant  q;
    TasrQuantF qf;
    float     *bias; /* optional [n] */
} TasrLinear;

int tasr_packed_from_rows(TasrPacked *p, const float *b, size_t n, size_t k);
int tasr_packed_from_strided_rows(TasrPacked *p, const float *b, size_t n, size_t k, size_t stride, size_t col0);
int tasr_packed_from_cols(TasrPacked *p, const float *b, size_t k, size_t n);
int tasr_packed_from_strided_cols(TasrPacked *p, const float *b, size_t k, size_t n, size_t stride, size_t col0);
void tasr_packed_free(TasrPacked *p);

/* Build TasrQuant from a row-major signed i8 callback or dense i8 array + per-group f32 scales.
 * w_rows[r * k + c] in -8..7 (if is_int4) or -128..127; scales[r * (k/group) + g]. */
int tasr_quant_build(TasrQuant *q, size_t n, size_t k, size_t group, int is_int4,
                     const int8_t *w_rows, const float *scales);
void tasr_quant_free(TasrQuant *q);

int tasr_quantf_build(TasrQuantF *qf, size_t n, size_t k, const int8_t *w_rows, const float *scales);
void tasr_quantf_free(TasrQuantF *qf);

void tasr_linear_free(TasrLinear *l);

/* Matrix multiply: out[m * b->n] = a[m * b->k] * B (+ bias). */
void tasr_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrPacked *b,
                    const float *bias, float *out);
void tasr_quant_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrQuant *b,
                          const float *bias, float *out);
void tasr_quantf_gemm_into(const TasrExec *ex, const float *a, size_t m, const TasrQuantF *b,
                           const float *bias, float *out);
void tasr_linear_apply_into(const TasrExec *ex, const TasrLinear *l, const float *a, size_t m, float *out);

/* Attention matmuls:
 * qk: out[m * n] = q[m * k] * k_mat[n * k]^T * scale (q stride = q_stride, k stride = k_stride)
 * wv: out[m * d] = w[m * n] * v[n * d] (v stride = v_stride, out stride = out_stride) */
void tasr_gemm_attn_qk(const float *q, size_t q_stride, const float *k_mat, size_t k_stride,
                       size_t m, size_t n, size_t k, float scale, float *out);
void tasr_gemm_attn_wv(const float *w, const float *v, size_t v_stride,
                       size_t m, size_t n, size_t d, float *out, size_t out_stride);

/* -------------------------------------------------------------------------
 * Math, Activations, Norms, Convs
 * ------------------------------------------------------------------------- */
float tasr_exp(float x);
float tasr_ln(float x);
float tasr_sigmoid(float x);
float tasr_tanh(float x);
void  tasr_sigmoid_inplace(float *x, size_t n);
void  tasr_gelu_inplace(float *x, size_t n);
void  tasr_swash_inplace(float *x, size_t n);
void  tasr_swoosh_l_inplace(float *x, size_t n);
void  tasr_swoosh_r_inplace(float *x, size_t n);
void  tasr_silu_inplace(float *x, size_t n);
void  tasr_softmax_inplace(float *x, size_t n);
float tasr_log_sum_exp(const float *x, size_t n, float max_val);
float tasr_sum_sq(const float *x, size_t n);
float tasr_sum_diff_sq(const float *x, const float *b, size_t n);
void  tasr_layer_norm_inplace(float *x, size_t n, const float *w, const float *b, float eps);

/* Depthwise 1D tap accumulation: out[c] = (bias ? bias[c] : 0) + sum_{k=0..ntaps-1} w_ptrs[k][c] * x_ptrs[k][c]. */
void tasr_taps(float *out, size_t d, const float *bias, const float *const *w_ptrs,
               const float *const *x_ptrs, size_t ntaps);

/* Stateless decoder grouped-4 Conv1d + ReLU (model.rs dec_conv_g4). */
void tasr_dec_conv_g4(const float *conv_w, const float *rows, size_t d, size_t ctx, float *out);

/* -------------------------------------------------------------------------
 * Audio Front-Ends (80-bin Kaldi Fbank + 400-pt Whisper log-mel)
 * ------------------------------------------------------------------------- */
typedef struct {
    float  window[TASR_FBANK_LEN];
    size_t mel_first[TASR_FBANK_BINS];
    size_t mel_len[TASR_FBANK_BINS];
    float *mel_w[TASR_FBANK_BINS];
    float  tw_re[TASR_FBANK_FFT / 2];
    float  tw_im[TASR_FBANK_FFT / 2];
} TasrFbank;

int    tasr_fbank_init(TasrFbank *fb);
void   tasr_fbank_free(TasrFbank *fb);
size_t tasr_fbank_num_frames(size_t n_samples);
size_t tasr_fbank_num_ready(size_t n_samples);
void   tasr_fbank_frame(const TasrFbank *fb, const float *x, size_t x_len, size_t off,
                        size_t frame_idx, float *out80);
void   tasr_fbank_frames_at(const TasrExec *ex, const TasrFbank *fb, const float *x, size_t x_len,
                            size_t off, size_t lo, size_t hi, float *out);

/* Whisper 400-pt Hann-windowed log-mel spectrogram:
 * mel_filters: packed (n_mels x 201), audio: 16 kHz mono float, n_frames = exact ? 3000 : ((n_pad) / 160).
 * Writes [n_mels * n_frames] (mel-major) into out. Returns 0 on success. */
int tasr_whisper_log_mel(const TasrExec *ex, const TasrPacked *mel_filters, size_t n_mels,
                         const float *audio, size_t n_samples, int exact_30s,
                         float **out_mel, size_t *out_frames);

/* Kernel self-test: verifies AVX2/AVX-VNNI/NEON vs portable reference on FP32, INT4, INT8, Fbank. */
int tasr_kernels_selftest(char *err, size_t cap);
