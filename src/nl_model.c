/* Manual, single-sequence Lightning decoder. Only the pinned physical layout
 * is accepted. Keep the large matrices compressed and decode as rows are used. */
#include "nl_model.h"
#include "tensor_projection.h"
#include "nemotron_lightning.h"
#include "operations/public/vector_math.h"
#include "model_hash.h"
#include "platform.h"
#include "third_party/cJSON.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

enum {
    VOCAB = 131072, MAX_CONTEXT = 1048576,
    LAYERS = 52, MAMBAS = 23, MOES = 23, ATTNS = 6,
    EXPAND = 1856, SHARED = 3712,
    Q_HEADS = 32, KV_HEADS = 2, HD = 128,
    Q_WIDTH = Q_HEADS * HD, KV_WIDTH = KV_HEADS * HD,
    KV_BYTES = 2 * KV_WIDTH * ATTNS,
    SCAN_CHUNK = 1 << 20
};

static const char schedule[] = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME";
_Static_assert(sizeof(schedule) == LAYERS + 1, "Lightning layer schedule");

typedef struct {
    const uint8_t *data, *blocks;
    int rows, cols, type;
    float input_scale;
    /* Per-matrix E4M3FN times the scalar, for FP8 weights or NVFP4 block scales. */
    float value[256];
} Matrix;

typedef struct {
    Matrix in, out;
    float taps[NL_CHANNELS * 4], bias[NL_CHANNELS];
    float a_log[NL_HEADS], d[NL_HEADS], dt_bias[NL_HEADS], gamma[NL_INNER];
} Mamba;

typedef struct { Matrix up, down; } Expert;
typedef struct {
    const float *gate, *correction;
    Expert expert[NL_EXPERTS + 1]; /* shared expert last */
} Moe;

typedef struct {
    Matrix q, k, v, o;
    float k_scale, v_scale;
    float key[256], value[256];
} Attention;

typedef struct { float history[NL_HISTORY], ssm[NL_STATE]; } Recurrence;

enum { SS_RANK = 512 };
typedef struct { const float *a, *b; int cols, rows; } NLLora;
typedef struct {
    MappedFile map;
    NLLora mamba[MAMBAS][2], attention[ATTNS][4];
} NLAdapter;
typedef struct NLSoloSpec {
    NLAdapter adapter;
    int verify_start, verify_count, failed;
    int verify_rows[NL_SOLOSPEC_WIDTH];
    Recurrence verify_anchor[MAMBAS], draft_state;
    float residual[NL_SOLOSPEC_WIDTH][NL_HIDDEN];
    float normalized[NL_SOLOSPEC_WIDTH][NL_HIDDEN];
    float draft_q[NL_SOLOSPEC_WIDTH][Q_WIDTH];
    uint8_t draft_kv[NL_SOLOSPEC_WIDTH * 2 * KV_WIDTH];
} NLSoloSpec;

struct NLModel {
    void *head_ctx;
    NLHeadProjectFn head_project;
    NLHeadDestroyFn head_destroy;
    const TextPack *pack;
    NLSoloSpec *ss;
    int head_checked, head_failed;
    int context, pos;
    uint8_t *kv;
    float *scores;
    const uint8_t *embedding;
    float e4[256], gamma[LAYERS][NL_HIDDEN], final_gamma[NL_HIDDEN];
    Mamba mamba[MAMBAS];
    Moe moe[MOES];
    Attention attention[ATTNS];
    Matrix head;

    /* Ping-pong at token boundaries. The NL2 helper itself updates in place. */
    Recurrence bank[2][MAMBAS];
    float residual[NL_HIDDEN], x[NL_HIDDEN], y[NL_HIDDEN], logits[VOCAB];
    float projected[NL_PROJECTED], inner[NL_INNER], scratch[NL_MAMBA_SCRATCH];
    float gate[NL_EXPERTS], choice[NL_EXPERTS], up[SHARED];
    float routed[NL_TOP_K * NL_HIDDEN], shared[NL_HIDDEN], merge[NL_HIDDEN];
    float q[Q_WIDTH], k[KV_WIDTH], v[KV_WIDTH], attended[Q_WIDTH];
};

_Static_assert(sizeof(NLModel) <= 112u * 1024 * 1024, "update admission bound");
_Static_assert(KV_BYTES + Q_HEADS * sizeof(float) == 3200, "update per-token budget");

static float bf16(const uint8_t *p)
{
    uint32_t bits = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 24);
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static void e4_table(float *table, float scale)
{
    for (int i = 0; i < 127; ++i) {
        float value = i < 8 ? ldexpf((float)i, -9) :
                              ldexpf((float)(8 + i % 8), i / 8 - 10);
        table[i] = value * scale;
        table[i + 128] = -table[i];
    }
    table[127] = table[255] = NAN;
}

/* Search positive E4M3 codes. Adjacent midpoints are exact in binary32.
 * Clamp before rounding. Preserve signed zero on quantization to zero. */
static int quantize(const NLModel *m, float *x, int n, float scale,
                    const float *decoded, uint8_t *codes)
{
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
        float a = fminf(fabsf(x[i]) / scale, 448.0f);
        int lo = 0, hi = 126;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            float border = (m->e4[mid] + m->e4[mid + 1]) * 0.5f;
            if (a > border || (a == border && (mid & 1))) lo = mid + 1;
            else hi = mid;
        }
        int code = lo + (signbit(x[i]) ? 128 : 0);
        float v = decoded ? decoded[code] : m->e4[code] * scale;
        if (!isfinite(v)) return 0;
        if (codes) codes[i] = (uint8_t)code;
        else x[i] = v;
    }
    return 1;
}

static int finite_vector(const float *p, int n)
{
    for (int i = 0; i < n; ++i)
        if (!isfinite(p[i])) return 0;
    return 1;
}

/* Names and extents are all generated from the pinned schema. tp_take checks
 * the pack directory, extent, physical dtype and uniqueness of consumption. */
typedef struct { TextPack *pack; char name[160]; } Binder;

static const uint8_t *take(Binder *b, const char *prefix, const char *field,
                           uint32_t type, uint32_t a, uint32_t d, uint32_t c)
{
    if (ctrlc_pressed()) return NULL;
    int len = snprintf(b->name, sizeof(b->name), "%s%s", prefix, field);
    if (len < 0 || (size_t)len >= sizeof(b->name)) return NULL;
    unsigned rank = c ? 3u : d ? 2u : a ? 1u : 0u;
    const TextTensor *t = tp_take(b->pack, b->name, type, rank, a, d, c, 0);
    uint64_t bytes = type == TP_F32 ? 4u : type == TP_BF16 ? 2u : 1u;
    bytes *= (uint64_t)(a ? a : 1u) * (d ? d : 1u) * (c ? c : 1u);
    if (!t || !t->data || t->bytes != bytes) return NULL;
    if (type == TP_F32 && (uintptr_t)t->data % _Alignof(float)) return NULL;
    return t->data;
}

static int scalar(Binder *b, const char *prefix, const char *field, uint32_t dim, float *out)
{
    const uint8_t *p = take(b, prefix, field, TP_F32, dim, 0, 0);
    if (!p) return 0;
    memcpy(out, p, sizeof(*out));
    return isfinite(*out) && *out > 0.0f;
}

static int vector(Binder *b, const char *prefix, const char *field, int n, float *out)
{
    const uint8_t *p = take(b, prefix, field, TP_BF16, (uint32_t)n, 0, 0);
    if (!p) return 0;
    for (int i = 0; i < n; ++i) out[i] = bf16(p + 2 * i);
    return finite_vector(out, n);
}

static const uint8_t *bf_matrix(Binder *b, const char *prefix, const char *field,
                                int rows, int cols)
{
    const uint8_t *p = take(b, prefix, field, TP_BF16, (uint32_t)rows, (uint32_t)cols, 0);
    if (!p) return NULL;
    for (int start = 0; start < rows * cols; start += SCAN_CHUNK) {
        if (ctrlc_pressed()) return NULL;
        int end = start + SCAN_CHUNK;
        if (end > rows * cols) end = rows * cols;
        unsigned bad = 0;
        for (int i = start; i < end; ++i) {
            unsigned bits = (unsigned)p[2 * i] | ((unsigned)p[2 * i + 1] << 8);
            bad |= (bits & 0x7f80u) == 0x7f80u;
        }
        if (bad) return NULL;
    }
    return p;
}

static const float fp4[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -.5f, -1, -1.5f, -2, -3, -4, -6
};

static int bind_matrix(Binder *b, Matrix *w, const char *prefix,
                       int type, int rows, int cols)
{
    w->type = type;
    w->rows = rows;
    w->cols = cols;
    if (type == TP_BF16) {
        w->data = bf_matrix(b, prefix, "weight", rows, cols);
        return w->data != NULL;
    }
    uint32_t r = (uint32_t)rows, k = (uint32_t)cols;
    float scale;
    if (type == TP_F8) {
        w->data = take(b, prefix, "weight", TP_F8, r, k, 0);
        if (!w->data || !scalar(b, prefix, "weight_scale", 0, &scale) ||
            !scalar(b, prefix, "input_scale", 1, &w->input_scale)) return 0;
        e4_table(w->value, scale);
        unsigned max_code = 0;
        for (int start = 0; start < rows * cols; start += SCAN_CHUNK) {
            if (ctrlc_pressed()) return 0;
            int end = start + SCAN_CHUNK;
            if (end > rows * cols) end = rows * cols;
            for (int i = start; i < end; ++i) {
                unsigned code = w->data[i] & 127u;
                if (code > max_code) max_code = code;
            }
        }
        return isfinite(w->value[max_code]);
    }

    w->data = take(b, prefix, "weight", TP_U8, r, k / 2, 0);
    if (!w->data) return 0;
    w->blocks = take(b, prefix, "weight_scale", TP_F8, r, k / 16, 0);
    if (!w->blocks || !scalar(b, prefix, "weight_scale_2", 0, &scale)) return 0;
    e4_table(w->value, scale);
    /* Normally only the scale stream needs a scan. Every nibble is valid.
     * Unusually large scales require checking the actual E2M1 products. */
    int groups = rows * (cols / 16);
    unsigned low = 255, high = 0;
    for (int start = 0; start < groups; start += SCAN_CHUNK) {
        if (ctrlc_pressed()) return 0;
        int end = start + SCAN_CHUNK;
        if (end > groups) end = groups;
        for (int i = start; i < end; ++i) {
            unsigned code = w->blocks[i];
            if (code < low) low = code;
            if (code > high) high = code;
        }
    }
    if (high >= 127 || !(w->value[low] > 0) || !isfinite(w->value[high])) return 0;
    if (!isfinite(w->value[high] * 6.0f)) {
        for (int i = 0; i < groups; ++i) {
            if (!(i & 65535) && ctrlc_pressed()) return 0;
            float s = w->value[w->blocks[i]];
            if (isfinite(s * 6.0f)) continue;
            for (int j = 0; j < 8; ++j) {
                int byte = w->data[8 * i + j];
                if (!isfinite(s * fp4[byte & 15]) || !isfinite(s * fp4[byte >> 4])) return 0;
            }
        }
    }
    return 1;
}

static int projection(Binder *b, Matrix *w, const char *prefix, const char *name,
                      int type, int rows, int cols)
{
    char base[128];
    int len = snprintf(base, sizeof(base), "%s%s.", prefix, name);
    return len > 0 && (size_t)len < sizeof(base) && bind_matrix(b, w, base, type, rows, cols);
}

static int bind_mamba(Binder *b, Mamba *w, const char *base)
{
    const uint8_t *taps = take(b, base, "conv1d.weight", TP_BF16, NL_CHANNELS, 1, 4);
    if (!taps) return 0;
    for (int i = 0; i < NL_CHANNELS * 4; ++i) w->taps[i] = bf16(taps + 2 * i);
    return finite_vector(w->taps, NL_CHANNELS * 4) &&
           vector(b, base, "conv1d.bias", NL_CHANNELS, w->bias) &&
           vector(b, base, "A_log", NL_HEADS, w->a_log) &&
           vector(b, base, "D", NL_HEADS, w->d) &&
           vector(b, base, "dt_bias", NL_HEADS, w->dt_bias) &&
           vector(b, base, "norm.weight", NL_INNER, w->gamma) &&
           projection(b, &w->in, base, "in_proj", TP_F8, NL_PROJECTED, NL_HIDDEN) &&
           projection(b, &w->out, base, "out_proj", TP_F8, NL_HIDDEN, NL_INNER);
}

static int bind_moe(Binder *b, Moe *w, const char *base)
{
    w->gate = (const float *)take(b, base, "gate.weight", TP_F32, NL_EXPERTS, NL_HIDDEN, 0);
    if (!w->gate || !finite_vector(w->gate, NL_EXPERTS * NL_HIDDEN)) return 0;
    w->correction = (const float *)take(b, base, "gate.e_score_correction_bias",
                                        TP_F32, NL_EXPERTS, 0, 0);
    if (!w->correction || !finite_vector(w->correction, NL_EXPERTS)) return 0;
    for (int i = 0; i <= NL_EXPERTS; ++i) {
        char prefix[96];
        int width = i == NL_EXPERTS ? SHARED : EXPAND;
        int len = i == NL_EXPERTS ? snprintf(prefix, sizeof(prefix), "%sshared_experts.", base) :
                                    snprintf(prefix, sizeof(prefix), "%sexperts.%d.", base, i);
        if (len <= 0 || (size_t)len >= sizeof(prefix) ||
            !projection(b, &w->expert[i].up, prefix, "up_proj", TP_U8, width, NL_HIDDEN) ||
            !projection(b, &w->expert[i].down, prefix, "down_proj", TP_U8, NL_HIDDEN, width))
            return 0;
    }
    return 1;
}

static int bind_attention(Binder *b, Attention *w, const char *base)
{
    if (!projection(b, &w->q, base, "q_proj", TP_BF16, Q_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->k, base, "k_proj", TP_BF16, KV_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->v, base, "v_proj", TP_BF16, KV_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->o, base, "o_proj", TP_BF16, NL_HIDDEN, Q_WIDTH) ||
        !scalar(b, base, "k_proj.k_scale", 1, &w->k_scale) ||
        !scalar(b, base, "v_proj.v_scale", 1, &w->v_scale)) return 0;
    e4_table(w->key, w->k_scale);
    e4_table(w->value, w->v_scale);
    return 1;
}

static int bind_model(Binder *b, NLModel *m)
{
    m->embedding = bf_matrix(b, "backbone.", "embeddings.weight", VOCAB, NL_HIDDEN);
    if (!m->embedding) return 0;
    int nm = 0, ne = 0, na = 0;
    for (int i = 0; i < LAYERS; ++i) {
        char base[48];
        snprintf(base, sizeof(base), "backbone.layers.%d.", i);
        if (!vector(b, base, "norm.weight", NL_HIDDEN, m->gamma[i])) return 0;
        snprintf(base, sizeof(base), "backbone.layers.%d.mixer.", i);
        switch (schedule[i]) {
        case 'M':
            if (nm >= MAMBAS || !bind_mamba(b, &m->mamba[nm++], base)) return 0;
            break;
        case 'E':
            if (ne >= MOES || !bind_moe(b, &m->moe[ne++], base)) return 0;
            break;
        case 'A':
            if (na >= ATTNS || !bind_attention(b, &m->attention[na++], base)) return 0;
            break;
        default: return 0;
        }
    }
    return nm == MAMBAS && ne == MOES && na == ATTNS &&
           vector(b, "backbone.", "norm_f.weight", NL_HIDDEN, m->final_gamma) &&
           bind_matrix(b, &m->head, "lm_head.", TP_U8, VOCAB, NL_HIDDEN);
}

uint64_t nl_memory_for_context(int context)
{
    return context > 0 && context <= MAX_CONTEXT ?
        sizeof(NLModel) + (uint64_t)context * (KV_BYTES + Q_HEADS * sizeof(float)) : 0;
}

uint64_t nl_memory(const NLModel *m)
{
    return m ? nl_memory_for_context(m->context) + (m->ss ? sizeof(*m->ss) : 0) : 0;
}

void nl_close(NLModel *m)
{
    if (m) {
        if (m->ss) {
            unmap_file(&m->ss->adapter.map);
            free(m->ss);
        }
        free(m->kv);
        if (m->head_destroy) m->head_destroy(m->head_ctx);
        free(m->scores);
        free(m);
    }
}

NLModel *nl_open(TextPack *pack, int context, char *err, size_t cap)
{
    if (!pack || tp_family(pack) != TP_LIGHTNING || context < 1 || context > MAX_CONTEXT ||
        (uint64_t)context * (KV_BYTES + Q_HEADS * sizeof(float)) > SIZE_MAX - sizeof(NLModel)) {
        if (err && cap) snprintf(err, cap, "Invalid Lightning pack or context");
        return NULL;
    }
    NLModel *m = calloc(1, sizeof(*m));
    if (m) {
        m->pack = pack;
        m->context = context;
        m->kv = calloc((size_t)context, KV_BYTES);
        m->scores = malloc((size_t)context * Q_HEADS * sizeof(float));
    }
    if (!m || !m->kv || !m->scores) {
        if (err && cap) snprintf(err, cap, "Cannot allocate Lightning sequence state");
        nl_close(m);
        return NULL;
    }
    e4_table(m->e4, 1.0f);
    Binder b = {pack, {0}};
    if (!bind_model(&b, m) || !tp_complete(pack) || ctrlc_pressed()) {
        if (err && cap) snprintf(err, cap, "%s near %s", ctrlc_pressed() ? "Cancelled" :
                                 "Missing, extra or invalid Lightning tensor", b.name);
        nl_close(m);
        return NULL;
    }
    return m;
}

void nl_reset(NLModel *m)
{
    if (!m) return;
    memset(m->bank, 0, sizeof(m->bank));
    /* Clear only the live prefix and possibly a partially written next token. */
    size_t used = (size_t)m->pos + (m->pos < m->context ? 1u : 0u);
    for (int i = 0; i < ATTNS; ++i)
        memset(m->kv + (size_t)i * (size_t)m->context * 2 * KV_WIDTH, 0, used * 2 * KV_WIDTH);
    m->pos = 0;
    if (m->ss) {
        m->ss->verify_count = 0;
        m->ss->failed = 0;
    }
}

int nl_position(const NLModel *m)
{
    return m->ss && m->ss->verify_count ? m->ss->verify_start : m->pos;
}

/* All widths are multiples of 16. Decode the two adjacent halves of a block
 * before the dot product, including the distinct binary32 weight rounding. */
#if defined(__AVX2__) || defined(_M_AVX2)
static inline __m256 fp8x8(const uint8_t *p, const float *table)
{
    __m128i bytes = _mm_loadl_epi64((const __m128i *)p);
    return _mm256_i32gather_ps(table, _mm256_cvtepu8_epi32(bytes), 4);
}

static inline __m256 bf16x8(const uint8_t *p)
{
    __m128i words = _mm_loadu_si128((const __m128i *)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

static inline __m256 fp4x8(__m128i twice, __m256 scale)
{
    __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(twice));
    return _mm256_mul_ps(_mm256_mul_ps(f, _mm256_set1_ps(0.5f)), scale);
}

static float row_dot(const Matrix *w, int row, const float *x)
{
    int n = w->cols, offset = row * n;
    __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
    if (w->type == TP_U8) {
        const uint8_t *p = w->data + offset / 2;
        const uint8_t *s = w->blocks + offset / 16;
        const __m128i twice = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
        const __m128i mask = _mm_set1_epi8(15);
        for (int i = 0; i < n; i += 16) {
            __m128i pairs = _mm_loadl_epi64((const __m128i *)(p + i / 2));
            __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4));
            __m128i vals = _mm_shuffle_epi8(twice, _mm_and_si128(codes, mask));
            __m256 scale = _mm256_set1_ps(w->value[s[i / 16]]);
            __m256 lo = fp4x8(vals, scale);
            __m256 hi = fp4x8(_mm_srli_si128(vals, 8), scale);
            a = _mm256_add_ps(a, _mm256_mul_ps(lo, _mm256_loadu_ps(x + i)));
            b = _mm256_add_ps(b, _mm256_mul_ps(hi, _mm256_loadu_ps(x + i + 8)));
        }
    } else if (w->type == TP_F8) {
        const uint8_t *p = w->data + offset;
        for (int i = 0; i < n; i += 16) {
            __m256 lo = fp8x8(p + i, w->value), hi = fp8x8(p + i + 8, w->value);
            a = _mm256_add_ps(a, _mm256_mul_ps(lo, _mm256_loadu_ps(x + i)));
            b = _mm256_add_ps(b, _mm256_mul_ps(hi, _mm256_loadu_ps(x + i + 8)));
        }
    } else {
        const uint8_t *p = w->data + 2 * offset;
        for (int i = 0; i < n; i += 16) {
            __m256 lo = bf16x8(p + 2 * i), hi = bf16x8(p + 2 * i + 16);
            a = _mm256_add_ps(a, _mm256_mul_ps(lo, _mm256_loadu_ps(x + i)));
            b = _mm256_add_ps(b, _mm256_mul_ps(hi, _mm256_loadu_ps(x + i + 8)));
        }
    }
    __m256 sum = _mm256_add_ps(a, b);
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55)));
}
#else
static float row_dot(const Matrix *w, int row, const float *x)
{
    float values[NL_INNER]; /* maximum input width of any projection */
    int n = w->cols, offset = row * n;
    if (w->type == TP_U8) {
        for (int i = 0; i < n; i += 16) {
            float scale = w->value[w->blocks[(offset + i) / 16]];
            for (int j = 0; j < 16; j += 2) {
                int byte = w->data[(offset + i + j) / 2];
                values[i + j] = fp4[byte & 15] * scale;
                values[i + j + 1] = fp4[byte >> 4] * scale;
            }
        }
    } else if (w->type == TP_F8) {
        for (int i = 0; i < n; ++i) values[i] = w->value[w->data[offset + i]];
    } else {
        for (int i = 0; i < n; ++i) values[i] = bf16(w->data + 2 * (offset + i));
    }
    return dot_f32(values, x, n);
}
#endif

typedef struct {
    const Matrix *w;
    const float *x;
    float *out;
    int chunk;
} MatJob;

static void project_rows(void *ctx, int task, int thread)
{
    const MatJob *job = ctx;
    (void)thread;
    int first = task * job->chunk, end = first + job->chunk;
    if (end > job->w->rows) end = job->w->rows;
    if (ctrlc_pressed()) return;
    if (job->w->type == TP_F32) {
        const float *weights = (const float *)job->w->data;
        for (int i = first; i < end; ++i)
            job->out[i] = dot_f32(weights + i * job->w->cols, job->x, job->w->cols);
    } else {
        for (int i = first; i < end; ++i) job->out[i] = row_dot(job->w, i, job->x);
    }
}

static int project(const Matrix *w, const float *x, float *out)
{
    int chunk = w->rows < 1024 ? 8 : 32;
    MatJob job = {w, x, out, chunk};
    if (ctrlc_pressed()) return 0;
    pool_run(project_rows, &job, (w->rows + chunk - 1) / chunk);
    return !ctrlc_pressed() && finite_vector(out, w->rows);
}

/* The additive branch sees the original input, even when the base
 * projection has FP8 activation quantization. Base storage stays frozen. */
static int project_input(NLModel *m, const Matrix *w, const NLLora *lora, float *x, float *out)
{
    float low[SS_RANK];
    if (lora) {
        Matrix a = {.data = (const uint8_t *)lora->a, .type = TP_F32,
                    .rows = SS_RANK, .cols = lora->cols};
        if (!project(&a, x, low)) return 0;
    }
    if ((w->type == TP_F8 && !quantize(m, x, w->cols, w->input_scale, NULL, NULL)) ||
        !project(w, x, out)) return 0;
    if (lora) {
        float delta[NL_PROJECTED];
        Matrix b = {.data = (const uint8_t *)lora->b, .type = TP_F32,
                    .rows = lora->rows, .cols = SS_RANK};
        if (!project(&b, low, delta)) return 0;
        axpy_f32(out, 2.0f, delta, b.rows); /* pinned alpha/rank = 1024/512 */
    }
    return !lora || finite_vector(out, w->rows);
}

/* Compatibility path for devices without the packed projection pipeline. */
int nl_head_rows(void *ctx, size_t first, size_t count, float *dst)
{
    NLModel *m = ctx;
    const Matrix *w = m ? &m->head : NULL;
    if (!w || w->type != TP_U8 || w->cols != NL_HIDDEN || w->rows != VOCAB ||
        !dst || first > VOCAB || count > VOCAB - first) return -1;
    for (size_t r = first; r < first + count; ++r) {
        if (ctrlc_pressed()) return -1;
        size_t end = (r + 1) * NL_HIDDEN;
        for (size_t i = r * NL_HIDDEN; i < end; i += 16) {
            float scale = w->value[w->blocks[i / 16]];
            for (int j = 0; j < 8; ++j) {
                int b = w->data[i / 2 + j];
                *dst++ = fp4[b & 15] * scale;
                *dst++ = fp4[b >> 4] * scale;
            }
        }
    }
    return 0;
}

int nl_head_view(const NLModel *m, NLHeadView *out) {
    if (!m || !out || m->head.type != TP_U8 || m->head.rows != VOCAB ||
        m->head.cols != NL_HIDDEN) return -1;
    const size_t elements = (size_t)m->head.rows * (size_t)m->head.cols;
    *out = (NLHeadView){m->head.data, m->head.blocks, m->head.rows, m->head.cols,
                        m->head.type, elements / 2, elements / 16, {0}};
    memcpy(out->scales, m->head.value, sizeof out->scales);
    return 0;
}

int nl_head_bind_backend(NLModel *m, void *ctx, NLHeadProjectFn project_head,
                         NLHeadDestroyFn destroy) {
    if (!m || !ctx || !project_head || m->head_project || m->pos || m->ss) return -1;
    m->head_ctx = ctx;
    m->head_project = project_head;
    m->head_destroy = destroy;
    return 0;
}
static int output_head(NLModel *m)
{
    if (!m->head_project) return project(&m->head, m->x, m->logits);
    if (m->head_failed) return 0;
    char err[192] = "";
    if (m->head_project(m->head_ctx, m->x, m->logits, err, sizeof err) ||
        projection_f32_result(m->logits,1,VOCAB,NULL)!=PROJECTION_OK) {
        fprintf(stderr, "Lightning Vulkan output failed: %s\n", *err ? err : "nonfinite logits");
        m->head_failed = 1;
        return 0;
    }
    if (!m->head_checked) {
        float *reference = malloc(sizeof(m->logits));
        int ok = reference && project(&m->head, m->x, reference);
        if (ok) ok=projection_f32_compare(reference,m->logits,VOCAB,0.001f,0.0001f)==PROJECTION_OK;
        /* Keep the verified Vulkan row for sampling, including a one-token turn. */
        free(reference);
        if (!ok) {
            fprintf(stderr, "Lightning Vulkan head failed first-row CPU verification\n");
            m->head_failed = 1;
            return 0;
        }
        m->head_checked = 1;
    }
    return 1;
}

static int mamba_mix(NLModel *m, const Mamba *w, Recurrence *next, const NLLora *lora)
{
    if (!project_input(m, &w->in, lora, m->x, m->projected)) return 0;
    nl_mamba_state state = {{next->history, NL_HISTORY}, {next->ssm, NL_STATE}};
    nl_mamba_weights weights = {
        {w->taps, NL_CHANNELS * 4}, {w->bias, NL_CHANNELS}, {w->a_log, NL_HEADS},
        {w->d, NL_HEADS}, {w->dt_bias, NL_HEADS}, {w->gamma, NL_INNER}
    };
    if (nl_mamba_step(state, weights, (nl_view){m->projected, NL_PROJECTED},
                      (nl_buffer){m->scratch, NL_MAMBA_SCRATCH},
                      (nl_buffer){m->inner, NL_INNER}) != NL_OK) return 0;
    return project_input(m, &w->out, lora ? lora + 1 : NULL, m->inner, m->y);
}

static int mamba_step(NLModel *m, int layer)
{
    Recurrence *next = &m->bank[(m->pos + 1) & 1][layer];
    memcpy(next, &m->bank[m->pos & 1][layer], sizeof(*next));
    return mamba_mix(m, &m->mamba[layer], next, NULL);
}

static void moe_logits(const Moe *w, const float *x, float *logits)
{
    for (int i = 0; i < NL_EXPERTS; i += 4)
        dot4_f32(w->gate + i * NL_HIDDEN, NL_HIDDEN, x, NL_HIDDEN, logits + i);
}

static int moe_mix(NLModel *m, const Moe *w, const float *x, const nl_route *route)
{
    for (int k = 0; k <= NL_TOP_K; ++k) {
        const Expert *expert = &w->expert[k == NL_TOP_K ? NL_EXPERTS : route->id[k]];
        float *out = k == NL_TOP_K ? m->shared : m->routed + k * NL_HIDDEN;
        if (!project(&expert->up, x, m->up)) return 0;
        for (int i = 0; i < expert->up.rows; ++i) {
            float v = m->up[i] > 0 ? m->up[i] : 0;
            m->up[i] = v * v;
            if (!isfinite(m->up[i])) return 0;
        }
        if (!project(&expert->down, m->up, out)) return 0;
    }
    return nl_merge_experts(route, (nl_view){m->routed, NL_TOP_K * NL_HIDDEN},
                            (nl_view){m->shared, NL_HIDDEN}, (nl_buffer){m->merge, NL_HIDDEN},
                            (nl_buffer){m->y, NL_HIDDEN}) == NL_OK;
}

static int moe_step(NLModel *m, const Moe *w)
{
    nl_route route;
    moe_logits(w, m->x, m->gate);
    return nl_select_experts((nl_view){m->gate, NL_EXPERTS}, (nl_view){w->correction, NL_EXPERTS},
                             (nl_buffer){m->choice, NL_EXPERTS}, &route) == NL_OK &&
           moe_mix(m, w, m->x, &route);
}

/* Each job handles two adjacent queries that share a KV head. The cache
 * contains [layer][time][K or V][head][lane], with no rotary embedding. */
enum { PAIRS = Q_HEADS / 2 };
typedef struct {
    NLModel *m;
    const Attention *w;
    const uint8_t *prefix, *suffix;
    const float *query;
    int prefix_n, end;
    int done[PAIRS];
} AttentionJob;

static void decode_head(float *dest, const uint8_t *src, const float *table)
{
#if defined(__AVX2__) || defined(_M_AVX2)
    for (int i = 0; i < HD; i += 8) _mm256_storeu_ps(dest + i, fp8x8(src + i, table));
#else
    for (int i = 0; i < HD; ++i) dest[i] = table[src[i]];
#endif
}

static void attention_pair(void *ctx, int task, int thread)
{
    AttentionJob *job = ctx;
    NLModel *m = job->m;
    (void)thread;
    int head = 2 * task;
    int offset = (head / (Q_HEADS / KV_HEADS)) * HD;
    float *score = m->scores + (size_t)head * (size_t)m->context;
    float *out = m->attended + head * HD;
    const float *q = job->query + head * HD;
    float lanes[HD], peak[2] = {-INFINITY, -INFINITY};
    float scale = 1.0f / sqrtf((float)HD);
    for (int t = 0; t < job->end; ++t) {
        if (!(t & 1023) && ctrlc_pressed()) return;
        const uint8_t *kv = t < job->prefix_n ? job->prefix + t * 2 * KV_WIDTH :
                            job->suffix + (t - job->prefix_n) * 2 * KV_WIDTH;
        decode_head(lanes, kv + offset, job->w->key);
        for (int i = 0; i < 2; ++i) {
            float s = dot_f32(q + i * HD, lanes, HD) * scale;
            if (!isfinite(s)) return;
            score[2 * t + i] = s;
            if (s > peak[i]) peak[i] = s;
        }
    }
    float sum[2] = {0, 0};
    for (int t = 0; t < job->end; ++t) {
        if (!(t & 1023) && ctrlc_pressed()) return;
        for (int i = 0; i < 2; ++i) {
            float delta = score[2 * t + i] - peak[i];
            if (!isfinite(delta)) return;
            score[2 * t + i] = expf(delta);
            sum[i] += score[2 * t + i];
        }
    }
    memset(out, 0, 2 * HD * sizeof(float));
    for (int t = 0; t < job->end; ++t) {
        if (!(t & 1023) && ctrlc_pressed()) return;
        const uint8_t *kv = t < job->prefix_n ? job->prefix + t * 2 * KV_WIDTH :
                            job->suffix + (t - job->prefix_n) * 2 * KV_WIDTH;
        decode_head(lanes, kv + offset + KV_WIDTH, job->w->value);
        for (int i = 0; i < 2; ++i)
            axpy_f32(out + i * HD, score[2 * t + i] / sum[i], lanes, HD);
    }
    job->done[task] = finite_vector(out, 2 * HD);
}

static int attention_qkv(NLModel *m, const Attention *w, const NLLora *lora,
                         float *q, uint8_t *slot)
{
    return project_input(m, &w->q, lora, m->x, q) &&
           project_input(m, &w->k, lora ? lora + 1 : NULL, m->x, m->k) &&
           project_input(m, &w->v, lora ? lora + 2 : NULL, m->x, m->v) &&
           quantize(m, m->k, KV_WIDTH, w->k_scale, w->key, slot) &&
           quantize(m, m->v, KV_WIDTH, w->v_scale, w->value, slot + KV_WIDTH);
}

static int attention_mix(NLModel *m, const Attention *w, const NLLora *lora,
                         const uint8_t *prefix, const uint8_t *suffix, int end,
                         const float *query)
{
    AttentionJob job = {m, w, prefix, suffix, query, suffix ? m->pos : end, end, {0}};
    pool_run(attention_pair, &job, PAIRS);
    for (int i = 0; i < PAIRS; ++i)
        if (!job.done[i]) return 0;
    return project_input(m, &w->o, lora, m->attended, m->y);
}

static uint8_t *layer_kv(NLModel *m, int layer)
{
    return m->kv + (size_t)layer * (size_t)m->context * 2 * KV_WIDTH;
}

static int attention_step(NLModel *m, int layer)
{
    const Attention *w = &m->attention[layer];
    uint8_t *kv = layer_kv(m, layer);
    return attention_qkv(m, w, NULL, m->q, kv + m->pos * 2 * KV_WIDTH) &&
           attention_mix(m, w, NULL, kv, NULL, m->pos + 1, m->q);
}

static int normalize_row(const float *residual, const float *gamma, float *normalized)
{
    /* Detect a squared-norm overflow before an inverse of zero can hide it. */
    float sum = sum_sq(residual, NL_HIDDEN);
    if (!isfinite(sum)) return 0;
    float inv = 1.0f / sqrtf(sum / (float)NL_HIDDEN + 1e-5f);
    for (int i = 0; i < NL_HIDDEN; ++i) normalized[i] = (residual[i] * inv) * gamma[i];
    return finite_vector(normalized, NL_HIDDEN);
}

static void load_embedding(const NLModel *m, int id, float *out)
{
    const uint8_t *row = m->embedding + 2 * id * NL_HIDDEN;
    for (int i = 0; i < NL_HIDDEN; ++i) out[i] = bf16(row + 2 * i);
}

static int add_residual(float *residual, const float *mixed)
{
    for (int i = 0; i < NL_HIDDEN; ++i) residual[i] += mixed[i];
    return finite_vector(residual, NL_HIDDEN);
}

static int step(NLModel *m, int id, float *logits)
{
    if (!m || id < 0 || id >= VOCAB || m->pos >= m->context || ctrlc_pressed()) return -1;
    load_embedding(m, id, m->residual);

    int nm = 0, ne = 0, na = 0;
    for (int i = 0; i < LAYERS; ++i) {
        if (ctrlc_pressed() || !normalize_row(m->residual, m->gamma[i], m->x)) return -1;
        switch (schedule[i]) {
        case 'M': if (!mamba_step(m, nm++)) return -1; break;
        case 'E': if (!moe_step(m, &m->moe[ne++])) return -1; break;
        case 'A': if (!attention_step(m, na++)) return -1; break;
        default: return -1;
        }
        if (!add_residual(m->residual, m->y)) return -1;
    }
    if (logits && (!normalize_row(m->residual, m->final_gamma, m->x) ||
                   !output_head(m))) return -1;
    if (ctrlc_pressed()) return -1;
    if (logits) memcpy(logits, m->logits, sizeof(m->logits));
    ++m->pos;
    return 0;
}

int nl_step(NLModel *m, int id, float *logits)
{
    if (m && m->ss && (m->ss->verify_count || m->ss->failed)) return -1;
    return step(m, id, logits);
}

#include "nl_solospec.inc"
