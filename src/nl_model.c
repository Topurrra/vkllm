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
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

#if (defined(__AVX2__) || defined(_M_AVX2)) && ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define NL_HAS_VNNI 1
#else
#define NL_HAS_VNNI 0
#endif

#if NL_HAS_VNNI
static int nl_vnni_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        if (!cpu_x86_vnni()) {
            cached = 0;
        } else {
            const char *e = getenv("VKLLM_NL_VNNI");
            if (!e || !*e) cached = 1;           /* Smart Auto: VNNI for decode/verify/SoloSpec (n_tokens <= 16) */
            else if (!strcmp(e, "0")) cached = 0;
            else cached = 2;                     /* Explicit =1: force VNNI for all batch sizes */
        }
    }
    return cached;
}

static int nl_vnni_for_tokens(int n_tokens) {
    int m = nl_vnni_mode();
    return m == 2 || (m == 1 && n_tokens <= 16);
}

static int nl_vnni_enabled(void) {
    return nl_vnni_for_tokens(1);
}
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
    const float *M, *T, *Wh, *Wm, *Wu, *Wv;
    const float *alpha, *bn, *eq, *g, *gh, *log_a;
    const float *mk_in, *mlp0_b, *mlp0_w, *mlp2_b, *mlp2_w, *q, *w;
} NLScorer;
typedef struct {
    MappedFile map, scorer_map;
    NLLora mamba[MAMBAS][2], attention[ATTNS][4];
    NLScorer scorer;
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
    /* Pre-rounded BF16-in-FP32 scorer weights and reusable LiteTree scratch. */
    float wh_bf16[512 * NL_HIDDEN];
    float wu_bf16[512 * NL_HIDDEN];
    float wv_bf16[512 * NL_HIDDEN];
    float w_bf16[NL_HIDDEN];
    NLSoloSpecCarry carry[NL_SOLOSPEC_WIDTH - 1];
    int ncarry;
    float draft_hidden[NL_SOLOSPEC_WIDTH - 1][NL_HIDDEN];
    float tree_u_uniq[141][512];
    float tree_v_uniq[141][512];
    float tree_w_uniq[141];
    float tree_h[NL_SOLOSPEC_WIDTH - 1][512];
    float tree_scores[NL_SOLOSPEC_WIDTH - 1][21][20];
} NLSoloSpec;

struct NLModel {
    void *head_ctx;
    NLHeadProjectFn head_project;
    NLHeadDestroyFn head_destroy;
    void *step_ctx;
    NLStepBackendFn step_backend;
    NLPrefillBackendFn prefill_backend;
    NLSpecCapBackendFn spec_cap_backend;
    NLVerifyBackendFn verify_backend;
    NLCommitBackendFn commit_backend;
    NLStepPickBackendFn step_pick_backend;
    NLPrefillPickBackendFn prefill_pick_backend;
    NLVerifyPickBackendFn verify_pick_backend;
    NLSoloSpecDraftBackendFn ss_draft_backend;
    NLSoloSpecVerifyTreeBackendFn ss_verify_tree_backend;
    NLSoloSpecCommitTreeBackendFn ss_commit_tree_backend;
    NLStateSaveBackendFn state_save_backend;
    NLStateLoadBackendFn state_load_backend;
    NLResetBackendFn step_reset;
    NLHeadDestroyFn step_destroy;
    int verify_active, verify_start, verify_count;
    float *batch_up, *batch_down;
    int batch_cap;
    float *cvec_buf;
    const float *cvec_layer[LAYERS];
    int cvec_k[LAYERS];
    int cvec_mode, cvec_n;
    float cvec_scale;
    uint64_t cvec_bytes;
    float *hid_dump;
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
    float gate[NL_EXPERTS], choice[NL_EXPERTS], up[SHARED], cold_up[NL_TOP_K * EXPAND];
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

static float cascade_kv_scale(const uint8_t *bf16_w, const float *gamma)
{
    double max_l2 = 0.0;
    for (int r = 0; r < KV_WIDTH; ++r) {
        const uint8_t *row = bf16_w + (size_t)r * NL_HIDDEN * 2u;
        double s2 = 0.0;
        for (int c = 0; c < NL_HIDDEN; ++c) {
            uint32_t bits = ((uint32_t)row[2 * c] << 16) | ((uint32_t)row[2 * c + 1] << 24);
            float wv;
            memcpy(&wv, &bits, sizeof wv);
            double wg = (double)wv * (double)gamma[c];
            s2 += wg * wg;
        }
        double l2 = sqrt(s2);
        if (l2 > max_l2) max_l2 = l2;
    }
    double sc = (max_l2 * 12.0) / 448.0;
    return (sc > 1e-6 && isfinite(sc)) ? (float)sc : 1e-6f;
}

static int bind_attention(Binder *b, Attention *w, const char *base, const float *gamma)
{
    if (!projection(b, &w->q, base, "q_proj", TP_BF16, Q_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->k, base, "k_proj", TP_BF16, KV_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->v, base, "v_proj", TP_BF16, KV_WIDTH, NL_HIDDEN) ||
        !projection(b, &w->o, base, "o_proj", TP_BF16, NL_HIDDEN, Q_WIDTH) ||
        !scalar(b, base, "k_proj.k_scale", 1, &w->k_scale) ||
        !scalar(b, base, "v_proj.v_scale", 1, &w->v_scale)) return 0;
    if (tp_is_cascade(b->pack)) {
        float ks = cascade_kv_scale(w->k.data, gamma);
        float vs = cascade_kv_scale(w->v.data, gamma);
        if (ks > w->k_scale) w->k_scale = ks;
        if (vs > w->v_scale) w->v_scale = vs;
    }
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
            if (na >= ATTNS || !bind_attention(b, &m->attention[na++], base, m->gamma[i])) return 0;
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
    return m ? nl_memory_for_context(m->context) + (m->ss ? sizeof(*m->ss) : 0) + m->cvec_bytes : 0;
}

uint64_t nl_model_cvec_bytes(const NLModel *m)
{
    return m ? m->cvec_bytes : 0;
}

int nl_model_cvec_layers(const NLModel *m)
{
    return m ? m->cvec_n : 0;
}

void nl_model_set_hidden_dump(NLModel *m, float *buf)
{
    if (m) m->hid_dump = buf;
}

static uint64_t nl_gg_u(const uint8_t **p, const uint8_t *end, int sz, int *bad) {
    if (*bad || (size_t)(end - *p) < (size_t)sz) { *bad = 1; return 0; }
    uint64_t v = 0;
    for (int i = 0; i < sz; ++i) v |= (uint64_t)(*p)[i] << (8 * i);
    *p += sz;
    return v;
}
static const uint8_t *nl_gg_str(const uint8_t **p, const uint8_t *end, uint64_t *len, int *bad) {
    uint64_t n = nl_gg_u(p, end, 8, bad);
    if (*bad || (uint64_t)(end - *p) < n) { *bad = 1; *len = 0; return NULL; }
    const uint8_t *s = *p;
    *p += n;
    *len = n;
    return s;
}
static void nl_gg_skip(const uint8_t **p, const uint8_t *end, uint32_t t, int *bad) {
    static const uint8_t sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (*bad) return;
    if (t == 8) { uint64_t l; nl_gg_str(p, end, &l, bad); return; }
    if (t == 9) {
        uint32_t et = (uint32_t)nl_gg_u(p, end, 4, bad);
        uint64_t n = nl_gg_u(p, end, 8, bad);
        for (uint64_t i = 0; i < n && !*bad; ++i) nl_gg_skip(p, end, et, bad);
        return;
    }
    if (t >= sizeof(sz) || !sz[t]) { *bad = 1; return; }
    (void)nl_gg_u(p, end, sz[t], bad);
}

int nl_model_load_cvec(NLModel *m, const char *path, float scale, int mode,
                       int first, int last, char *err, size_t cap)
{
    if (!m || !path || !*path) return -1;
    MappedFile f;
    if (map_file(path, &f) != 0) {
        if (err && cap) snprintf(err, cap, "cannot open control vector %s", path);
        return -1;
    }
    const uint8_t *p = f.base, *end = f.base + f.size;
    int bad = 0;
    if (f.size < 24 || memcmp(f.base, "GGUF", 4) != 0) {
        unmap_file(&f);
        if (err && cap) snprintf(err, cap, "%s is not a GGUF file", path);
        return -1;
    }
    p += 4;
    uint32_t ver = (uint32_t)nl_gg_u(&p, end, 4, &bad);
    uint64_t nt = nl_gg_u(&p, end, 8, &bad);
    uint64_t nkv = nl_gg_u(&p, end, 8, &bad);
    uint64_t align = 32;
    if (bad || ver < 2) {
        unmap_file(&f);
        if (err && cap) snprintf(err, cap, "%s: unsupported GGUF version", path);
        return -1;
    }
    for (uint64_t i = 0; i < nkv && !bad; ++i) {
        uint64_t kl = 0;
        const uint8_t *k = nl_gg_str(&p, end, &kl, &bad);
        uint32_t type = (uint32_t)nl_gg_u(&p, end, 4, &bad);
        if (k && kl == 17 && memcmp(k, "general.alignment", 17) == 0 && type == 4)
            align = nl_gg_u(&p, end, 4, &bad);
        else
            nl_gg_skip(&p, end, type, &bad);
    }
    typedef struct { int layer, k; uint64_t off; } NLTi;
    NLTi *ti = (NLTi *)calloc(nt ? (size_t)nt : 1u, sizeof(NLTi));
    if (!ti) { unmap_file(&f); return -1; }
    int n = 0;
    for (uint64_t i = 0; i < nt && !bad; ++i) {
        uint64_t nl = 0;
        const uint8_t *name = nl_gg_str(&p, end, &nl, &bad);
        uint32_t nd = (uint32_t)nl_gg_u(&p, end, 4, &bad);
        uint64_t cnt = 1;
        for (uint32_t d = 0; d < nd && d < 4; ++d) cnt *= nl_gg_u(&p, end, 8, &bad);
        uint32_t type = (uint32_t)nl_gg_u(&p, end, 4, &bad);
        uint64_t off = nl_gg_u(&p, end, 8, &bad);
        char nm[64] = {0};
        if (!name || nl >= sizeof(nm) || nd > 4) { bad = 1; break; }
        memcpy(nm, name, (size_t)nl);
        int k = 0;
        const char *num = NULL;
        if (strncmp(nm, "direction.", 10) == 0) num = nm + 10;
        else if (strncmp(nm, "direction_", 10) == 0 && nm[10] >= '1' && nm[10] < '4' && nm[11] == '.') {
            k = nm[10] - '0'; num = nm + 12;
        } else continue;
        int layer = atoi(num);
        if (type != 0 || cnt != (uint64_t)NL_HIDDEN || layer < 0 || layer >= LAYERS) {
            free(ti); unmap_file(&f);
            if (err && cap) snprintf(err, cap, "%s: %s shape/layer incompatible with Nemotron Lightning (52 x %d f32)",
                                     path, nm, NL_HIDDEN);
            return -1;
        }
        ti[n].layer = layer; ti[n].k = k; ti[n].off = off; ++n;
    }
    if (!align) align = 32;
    uint64_t data = ((uint64_t)(p - f.base) + align - 1) / align * align;
    if (bad) {
        free(ti); unmap_file(&f);
        if (err && cap) snprintf(err, cap, "%s: damaged GGUF control vector", path);
        return -1;
    }
    size_t buf_elems = (size_t)LAYERS * 4u * (size_t)NL_HIDDEN;
    float *cb = (float *)calloc(buf_elems, sizeof(float));
    float *raw = (float *)calloc(buf_elems, sizeof(float));
    double *q = (double *)malloc(sizeof(double) * NL_HIDDEN);
    if (!cb || !raw || !q) {
        free(cb); free(raw); free(q); free(ti); unmap_file(&f);
        if (err && cap) snprintf(err, cap, "out of memory loading control vector");
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (data + ti[i].off + (uint64_t)NL_HIDDEN * 4 > f.size) {
            free(cb); free(raw); free(q); free(ti); unmap_file(&f);
            if (err && cap) snprintf(err, cap, "%s: file truncated", path);
            return -1;
        }
        memcpy(raw + ((size_t)ti[i].layer * 4u + (size_t)ti[i].k) * NL_HIDDEN,
               f.base + data + ti[i].off, sizeof(float) * NL_HIDDEN);
    }
    free(m->cvec_buf);
    m->cvec_buf = cb;
    m->cvec_bytes = (uint64_t)(buf_elems * sizeof(float));
    m->cvec_scale = scale;
    m->cvec_mode = mode;
    m->cvec_n = 0;
    memset(m->cvec_layer, 0, sizeof(m->cvec_layer));
    memset(m->cvec_k, 0, sizeof(m->cvec_k));
    if (first == 0 && last == 0) last = LAYERS - 1;
    for (int l = first < 0 ? 0 : first; l <= last && l < LAYERS; ++l) {
        int K = 0;
        float *dst = m->cvec_buf + (size_t)l * 4u * NL_HIDDEN;
        for (int k = 0; k < 4; ++k) {
            const float *src = raw + ((size_t)l * 4u + (size_t)k) * NL_HIDDEN;
            double nn = 0.0;
            for (int j = 0; j < NL_HIDDEN; ++j) { q[j] = src[j]; nn += q[j] * q[j]; }
            if (nn == 0.0) continue;
            if (mode == 0) {
                double n0 = sqrt(nn);
                for (int e = 0; e < K; ++e) {
                    double dot = 0.0;
                    for (int j = 0; j < NL_HIDDEN; ++j) dot += q[j] * dst[(size_t)e * NL_HIDDEN + j];
                    for (int j = 0; j < NL_HIDDEN; ++j) q[j] -= dot * dst[(size_t)e * NL_HIDDEN + j];
                }
                nn = 0.0;
                for (int j = 0; j < NL_HIDDEN; ++j) nn += q[j] * q[j];
                if (sqrt(nn) < 1e-3 * n0) continue;
                for (int j = 0; j < NL_HIDDEN; ++j) q[j] /= sqrt(nn);
            }
            for (int j = 0; j < NL_HIDDEN; ++j) dst[(size_t)K * NL_HIDDEN + j] = (float)q[j];
            ++K;
        }
        if (K > 0) {
            m->cvec_layer[l] = dst;
            m->cvec_k[l] = K;
            m->cvec_n++;
        }
    }
    free(q); free(raw); free(ti); unmap_file(&f);
    return 0;
}

static void nl_cvec_apply_row(const NLModel *m, int layer, float *x)
{
    if (!m || layer < 0 || layer >= LAYERS || !m->cvec_layer[layer] || m->cvec_k[layer] <= 0) return;
    float sc = m->cvec_scale;
    for (int k = 0; k < m->cvec_k[layer]; ++k) {
        const float *d = m->cvec_layer[layer] + (size_t)k * NL_HIDDEN;
        if (m->cvec_mode != 0) {
            for (int j = 0; j < NL_HIDDEN; ++j) x[j] += sc * d[j];
        } else {
            double dot = 0.0;
            for (int j = 0; j < NL_HIDDEN; ++j) dot += (double)x[j] * (double)d[j];
            float f = (float)(dot * (double)sc);
            for (int j = 0; j < NL_HIDDEN; ++j) x[j] -= f * d[j];
        }
    }
}

void nl_close(NLModel *m)
{
    if (m) {
        if (m->ss) {
            unmap_file(&m->ss->adapter.map);
            unmap_file(&m->ss->adapter.scorer_map);
            free(m->ss);
        }
        free(m->cvec_buf);
        free(m->kv);
        if (m->step_destroy) m->step_destroy(m->step_ctx);
        if (m->head_destroy) m->head_destroy(m->head_ctx);
        free(m->batch_up);
        free(m->batch_down);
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
    m->verify_active = 0;
    m->verify_start = 0;
    m->verify_count = 0;
    if (m->step_reset) m->step_reset(m->step_ctx);
    if (m->ss) {
        m->ss->verify_count = 0;
        m->ss->failed = 0;
        m->ss->ncarry = 0;
    }
}

int nl_position(const NLModel *m)
{
    if (m->verify_active) return m->verify_start;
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

static inline float hsum256_one(__m256 sum)
{
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55)));
}

static inline float hsum256_pair(__m256 a, __m256 b)
{
    return hsum256_one(_mm256_add_ps(a, b));
}

static void row_dot2_nvfp4_multi(const Matrix *w, int row0,
                                 const float *const *xs, int m,
                                 float out_m[4][2])
{
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const uint8_t *p0 = w->data + (size_t)row0 * half_n;
    const uint8_t *p1 = p0 + half_n;
    const uint8_t *s0 = w->blocks + (size_t)row0 * blk_n;
    const uint8_t *s1 = s0 + blk_n;
    const __m128i twice = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 r0_0 = _mm256_setzero_ps(), r0_1 = _mm256_setzero_ps();
    __m256 r0_2 = _mm256_setzero_ps(), r0_3 = _mm256_setzero_ps();
    __m256 r1_0 = _mm256_setzero_ps(), r1_1 = _mm256_setzero_ps();
    __m256 r1_2 = _mm256_setzero_ps(), r1_3 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        int bi = i >> 4, pi = i >> 1;
        __m128i pairs0 = _mm_loadl_epi64((const __m128i *)(p0 + pi));
        __m128i codes0 = _mm_unpacklo_epi8(pairs0, _mm_srli_epi16(pairs0, 4));
        __m128i vals0 = _mm_shuffle_epi8(twice, _mm_and_si128(codes0, mask));
        __m256 hsc0 = _mm256_set1_ps(w->value[s0[bi]] * 0.5f);
        __m256 lo0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals0)), hsc0);
        __m256 hi0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals0, 8))), hsc0);

        __m128i pairs1 = _mm_loadl_epi64((const __m128i *)(p1 + pi));
        __m128i codes1 = _mm_unpacklo_epi8(pairs1, _mm_srli_epi16(pairs1, 4));
        __m128i vals1 = _mm_shuffle_epi8(twice, _mm_and_si128(codes1, mask));
        __m256 hsc1 = _mm256_set1_ps(w->value[s1[bi]] * 0.5f);
        __m256 lo1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals1)), hsc1);
        __m256 hi1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals1, 8))), hsc1);

#if defined(__FMA__)
#define NL_FMA256(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define NL_FMA256(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#endif
        __m256 x0l = _mm256_loadu_ps(xs[0] + i), x0h = _mm256_loadu_ps(xs[0] + i + 8);
        r0_0 = NL_FMA256(hi0, x0h, NL_FMA256(lo0, x0l, r0_0));
        r1_0 = NL_FMA256(hi1, x0h, NL_FMA256(lo1, x0l, r1_0));

        __m256 x1l = _mm256_loadu_ps(xs[1] + i), x1h = _mm256_loadu_ps(xs[1] + i + 8);
        r0_1 = NL_FMA256(hi0, x1h, NL_FMA256(lo0, x1l, r0_1));
        r1_1 = NL_FMA256(hi1, x1h, NL_FMA256(lo1, x1l, r1_1));

        if (m > 2) {
            __m256 x2l = _mm256_loadu_ps(xs[2] + i), x2h = _mm256_loadu_ps(xs[2] + i + 8);
            r0_2 = NL_FMA256(hi0, x2h, NL_FMA256(lo0, x2l, r0_2));
            r1_2 = NL_FMA256(hi1, x2h, NL_FMA256(lo1, x2l, r1_2));
        }
        if (m > 3) {
            __m256 x3l = _mm256_loadu_ps(xs[3] + i), x3h = _mm256_loadu_ps(xs[3] + i + 8);
            r0_3 = NL_FMA256(hi0, x3h, NL_FMA256(lo0, x3l, r0_3));
            r1_3 = NL_FMA256(hi1, x3h, NL_FMA256(lo1, x3l, r1_3));
        }
#undef NL_FMA256
    }
    out_m[0][0] = hsum256_one(r0_0); out_m[0][1] = hsum256_one(r1_0);
    out_m[1][0] = hsum256_one(r0_1); out_m[1][1] = hsum256_one(r1_1);
    if (m > 2) { out_m[2][0] = hsum256_one(r0_2); out_m[2][1] = hsum256_one(r1_2); }
    if (m > 3) { out_m[3][0] = hsum256_one(r0_3); out_m[3][1] = hsum256_one(r1_3); }
}

static void row_dot1_nvfp4_multi8(const Matrix *w, int row,
                                  const float *const xs[8], float out8[8])
{
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const uint8_t *p = w->data + (size_t)row * half_n;
    const uint8_t *s = w->blocks + (size_t)row * blk_n;
    const __m128i twice = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
    __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
    __m256 r4 = _mm256_setzero_ps(), r5 = _mm256_setzero_ps();
    __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        int bi = i >> 4, pi = i >> 1;
        __m128i pairs = _mm_loadl_epi64((const __m128i *)(p + pi));
        __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4));
        __m128i vals = _mm_shuffle_epi8(twice, _mm_and_si128(codes, mask));
        __m256 hsc = _mm256_set1_ps(w->value[s[bi]] * 0.5f);
        __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), hsc);
        __m256 hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), hsc);
#if defined(__FMA__)
#define NL_FMA256(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define NL_FMA256(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#endif
        r0 = NL_FMA256(hi, _mm256_loadu_ps(xs[0] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[0] + i), r0));
        r1 = NL_FMA256(hi, _mm256_loadu_ps(xs[1] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[1] + i), r1));
        r2 = NL_FMA256(hi, _mm256_loadu_ps(xs[2] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[2] + i), r2));
        r3 = NL_FMA256(hi, _mm256_loadu_ps(xs[3] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[3] + i), r3));
        r4 = NL_FMA256(hi, _mm256_loadu_ps(xs[4] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[4] + i), r4));
        r5 = NL_FMA256(hi, _mm256_loadu_ps(xs[5] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[5] + i), r5));
        r6 = NL_FMA256(hi, _mm256_loadu_ps(xs[6] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[6] + i), r6));
        r7 = NL_FMA256(hi, _mm256_loadu_ps(xs[7] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[7] + i), r7));
#undef NL_FMA256
    }
    out8[0] = hsum256_one(r0); out8[1] = hsum256_one(r1);
    out8[2] = hsum256_one(r2); out8[3] = hsum256_one(r3);
    out8[4] = hsum256_one(r4); out8[5] = hsum256_one(r5);
    out8[6] = hsum256_one(r6); out8[7] = hsum256_one(r7);
}

static void row_dot4_nvfp4_multi8(const Matrix *w, int row0,
                                  const float *const xs[8], float out4x8[4][8])
{
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const __m128i twice = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    float acc_tot[4][8] = {{0}};
    /* 256-float K tile keeps all 8 activation slices (8 KB) L1D-resident across all 4 rows
       while unpacking each weight row once across all 8 tokens with zero YMM register spills. */
    for (int k0 = 0; k0 < n; k0 += 256) {
        int kend = k0 + 256;
        if (kend > n) kend = n;
        for (int r = 0; r < 4; ++r) {
            const uint8_t *p = w->data + (size_t)(row0 + r) * half_n;
            const uint8_t *s = w->blocks + (size_t)(row0 + r) * blk_n;
            __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
            __m256 r2 = _mm256_setzero_ps(), r3 = _mm256_setzero_ps();
            __m256 r4 = _mm256_setzero_ps(), r5 = _mm256_setzero_ps();
            __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
            for (int i = k0; i < kend; i += 16) {
                int bi = i >> 4, pi = i >> 1;
                __m128i pairs = _mm_loadl_epi64((const __m128i *)(p + pi));
                __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4));
                __m128i vals = _mm_shuffle_epi8(twice, _mm_and_si128(codes, mask));
                __m256 hsc = _mm256_set1_ps(w->value[s[bi]] * 0.5f);
                __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), hsc);
                __m256 hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), hsc);
#if defined(__FMA__)
#define NL_FMA256(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define NL_FMA256(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#endif
                r0 = NL_FMA256(hi, _mm256_loadu_ps(xs[0] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[0] + i), r0));
                r1 = NL_FMA256(hi, _mm256_loadu_ps(xs[1] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[1] + i), r1));
                r2 = NL_FMA256(hi, _mm256_loadu_ps(xs[2] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[2] + i), r2));
                r3 = NL_FMA256(hi, _mm256_loadu_ps(xs[3] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[3] + i), r3));
                r4 = NL_FMA256(hi, _mm256_loadu_ps(xs[4] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[4] + i), r4));
                r5 = NL_FMA256(hi, _mm256_loadu_ps(xs[5] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[5] + i), r5));
                r6 = NL_FMA256(hi, _mm256_loadu_ps(xs[6] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[6] + i), r6));
                r7 = NL_FMA256(hi, _mm256_loadu_ps(xs[7] + i + 8), NL_FMA256(lo, _mm256_loadu_ps(xs[7] + i), r7));
#undef NL_FMA256
            }
            acc_tot[r][0] += hsum256_one(r0); acc_tot[r][1] += hsum256_one(r1);
            acc_tot[r][2] += hsum256_one(r2); acc_tot[r][3] += hsum256_one(r3);
            acc_tot[r][4] += hsum256_one(r4); acc_tot[r][5] += hsum256_one(r5);
            acc_tot[r][6] += hsum256_one(r6); acc_tot[r][7] += hsum256_one(r7);
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 8; ++t) out4x8[r][t] = acc_tot[r][t];
}

#if NL_HAS_VNNI
/* Opt-in W4A8 AVX-VNNI NVFP4 path (VKLLM_NL_VNNI=1): every E2M1 level * 2 + 12 is an exact
   unsigned byte in [0..24], so _mm256_dpbusd_avx_epi32 evaluates 32 weight*act products per
   instruction against per-16 Q8 activation blocks with zero weight quantization error.
   Callers hoist nl_quant_q8_blocks once per vector / 8-token group onto stack buffers, and the
   inner loop accumulates directly in 256-bit float vectors with zero per-block horizontal shuffles. */
typedef struct {
    int8_t q[NL_INNER];
    int32_t sub8[NL_INNER / 4];
    float sx[NL_INNER / 16];
} NLQ8Vec;

typedef struct {
    int8_t q[NL_HIDDEN];
    int32_t sub8[NL_HIDDEN / 4];
    float sx[NL_HIDDEN / 16];
} NLQ8ExVec;

__attribute__((target("avx2,fma,avxvnni")))
static void nl_quant_q8_blocks(const float *x, int n, int8_t *qx, float *sx, int32_t *sub8) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128i twelve = _mm_set1_epi8(12);
    const __m128i z128 = _mm_setzero_si128();
    for (int i = 0; i < n; i += 16) {
        int b = i >> 4;
        __m256 v0 = _mm256_loadu_ps(x + i), v1 = _mm256_loadu_ps(x + i + 8);
        __m256 am = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        if (amax <= 0.0f) {
            memset(qx + i, 0, 16);
            sx[b] = 0.0f;
            memset(sub8 + (i >> 2), 0, 16);
            continue;
        }
        float inv = 127.0f / amax;
        sx[b] = amax * (0.5f / 127.0f);
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i qb = _mm_packs_epi16(p0, p1);
        _mm_storeu_si128((__m128i *)(qx + i), qb);
        __m128i s4 = _mm_dpbusd_avx_epi32(z128, twelve, qb);
        _mm_storeu_si128((__m128i *)(sub8 + (i >> 2)), s4);
    }
}

__attribute__((target("avx2,fma,avxvnni")))
static void row_dot4_nvfp4_vnni_q8(const Matrix *w, int row0,
                                   const int8_t *qx, const float *sx, const int32_t *sub8,
                                   float out4[4]) {
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const uint8_t *p0 = w->data + (size_t)row0 * half_n;
    const uint8_t *p1 = p0 + half_n, *p2 = p1 + half_n, *p3 = p2 + half_n;
    const uint8_t *s0 = w->blocks + (size_t)row0 * blk_n;
    const uint8_t *s1 = s0 + blk_n, *s2 = s1 + blk_n, *s3 = s2 + blk_n;
    const __m256i lut_u = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0));
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i zero = _mm256_setzero_si256();
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        int bi = i >> 4, pi = i >> 1;
        __m256i xv = _mm256_loadu_si256((const __m256i *)(qx + i));
        __m256i sv = _mm256_loadu_si256((const __m256i *)(sub8 + (i >> 2)));
        float sx0 = sx[bi], sx1 = sx[bi + 1];
#define NL_VNNI_ROW(px, sb, acc) do { \
            __m128i p16 = _mm_loadu_si128((const __m128i *)((px) + pi)); \
            __m128i lo_b = _mm_unpacklo_epi8(p16, _mm_srli_epi16(p16, 4)); \
            __m128i hi_b = _mm_unpackhi_epi8(p16, _mm_srli_epi16(p16, 4)); \
            __m256i codes = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_b), hi_b, 1); \
            __m256i u = _mm256_shuffle_epi8(lut_u, _mm256_and_si256(codes, m4)); \
            __m256i d = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, u, xv), sv); \
            __m256 sc = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(w->value[(sb)[bi]] * sx0)), \
                                             _mm_set1_ps(w->value[(sb)[bi + 1]] * sx1), 1); \
            (acc) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, (acc)); \
        } while (0)
        NL_VNNI_ROW(p0, s0, a0);
        NL_VNNI_ROW(p1, s1, a1);
        NL_VNNI_ROW(p2, s2, a2);
        NL_VNNI_ROW(p3, s3, a3);
#undef NL_VNNI_ROW
    }
    float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (; i < n; i += 16) {
        int bi = i >> 4, pi = i >> 1;
        __m128i x128 = _mm_loadu_si128((const __m128i *)(qx + i));
        __m128i sv128 = _mm_loadu_si128((const __m128i *)(sub8 + (i >> 2)));
        const __m128i lut128 = _mm256_castsi256_si128(lut_u);
        const __m128i m128 = _mm_set1_epi8(15);
        const uint8_t *ps[4] = {p0, p1, p2, p3};
        const uint8_t *ss[4] = {s0, s1, s2, s3};
        for (int r = 0; r < 4; ++r) {
            __m128i pairs = _mm_loadl_epi64((const __m128i *)(ps[r] + pi));
            __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4));
            __m128i u128 = _mm_shuffle_epi8(lut128, _mm_and_si128(codes, m128));
            __m128i d0 = _mm_sub_epi32(_mm_dpbusd_avx_epi32(_mm_setzero_si128(), u128, x128), sv128);
            d0 = _mm_add_epi32(d0, _mm_shuffle_epi32(d0, 0x4E));
            d0 = _mm_add_epi32(d0, _mm_shuffle_epi32(d0, 0xB1));
            tail[r] += (float)_mm_cvtsi128_si32(d0) * (w->value[ss[r][bi]] * sx[bi]);
        }
    }
    out4[0] = hsum256_one(a0) + tail[0];
    out4[1] = hsum256_one(a1) + tail[1];
    out4[2] = hsum256_one(a2) + tail[2];
    out4[3] = hsum256_one(a3) + tail[3];
}

__attribute__((target("avx2,fma,avxvnni")))
static void row_dot4_nvfp4_vnni(const Matrix *w, int row0, const float *x, float out4[4]) {
    NLQ8Vec qv;
    nl_quant_q8_blocks(x, w->cols, qv.q, qv.sx, qv.sub8);
    row_dot4_nvfp4_vnni_q8(w, row0, qv.q, qv.sx, qv.sub8, out4);
}

__attribute__((target("avx2,fma,avxvnni")))
static void row_dot4_nvfp4_vnni_q8_multi8(const Matrix *w, int row0,
                                          const NLQ8ExVec qv[8], float out4x8[4][8]) {
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const __m256i lut_u = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0));
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i zero = _mm256_setzero_si256();
    for (int r = 0; r < 4; ++r) {
        const uint8_t *p = w->data + (size_t)(row0 + r) * half_n;
        const uint8_t *s = w->blocks + (size_t)(row0 + r) * blk_n;
        __m256 acc[8];
        for (int t = 0; t < 8; ++t) acc[t] = _mm256_setzero_ps();
        int i = 0;
        for (; i + 32 <= n; i += 32) {
            int bi = i >> 4, pi = i >> 1;
            __m128i p16 = _mm_loadu_si128((const __m128i *)(p + pi));
            __m128i lo_b = _mm_unpacklo_epi8(p16, _mm_srli_epi16(p16, 4));
            __m128i hi_b = _mm_unpackhi_epi8(p16, _mm_srli_epi16(p16, 4));
            __m256i codes = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_b), hi_b, 1);
            __m256i u = _mm256_shuffle_epi8(lut_u, _mm256_and_si256(codes, m4));
            float w0 = w->value[s[bi]], w1 = w->value[s[bi + 1]];
            for (int t = 0; t < 8; ++t) {
                __m256i xv = _mm256_loadu_si256((const __m256i *)(qv[t].q + i));
                __m256i d = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, u, xv),
                                             _mm256_loadu_si256((const __m256i *)(qv[t].sub8 + (i >> 2))));
                __m256 sc = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(w0 * qv[t].sx[bi])),
                                                 _mm_set1_ps(w1 * qv[t].sx[bi + 1]), 1);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, acc[t]);
            }
        }
        float tail[8] = {0};
        for (; i < n; i += 16) {
            int bi = i >> 4, pi = i >> 1;
            __m128i pairs = _mm_loadl_epi64((const __m128i *)(p + pi));
            __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4));
            __m128i u128 = _mm_shuffle_epi8(_mm256_castsi256_si128(lut_u), _mm_and_si128(codes, _mm_set1_epi8(15)));
            float w0 = w->value[s[bi]];
            for (int t = 0; t < 8; ++t) {
                __m128i x128 = _mm_loadu_si128((const __m128i *)(qv[t].q + i));
                __m128i d0 = _mm_sub_epi32(_mm_dpbusd_avx_epi32(_mm_setzero_si128(), u128, x128),
                                           _mm_loadu_si128((const __m128i *)(qv[t].sub8 + (i >> 2))));
                d0 = _mm_add_epi32(d0, _mm_shuffle_epi32(d0, 0x4E));
                d0 = _mm_add_epi32(d0, _mm_shuffle_epi32(d0, 0xB1));
                tail[t] += (float)_mm_cvtsi128_si32(d0) * (w0 * qv[t].sx[bi]);
            }
        }
        for (int t = 0; t < 8; ++t) out4x8[r][t] = hsum256_one(acc[t]) + tail[t];
    }
}
#endif

static void row_dot4_nvfp4(const Matrix *w, int row0, const float *x, float out4[4])
{
#if NL_HAS_VNNI
    if (nl_vnni_enabled()) { row_dot4_nvfp4_vnni(w, row0, x, out4); return; }
#endif
    int n = w->cols;
    size_t half_n = (size_t)(n / 2), blk_n = (size_t)(n / 16);
    const uint8_t *p0 = w->data + (size_t)row0 * half_n;
    const uint8_t *p1 = p0 + half_n, *p2 = p1 + half_n, *p3 = p2 + half_n;
    const uint8_t *s0 = w->blocks + (size_t)row0 * blk_n;
    const uint8_t *s1 = s0 + blk_n, *s2 = s1 + blk_n, *s3 = s2 + blk_n;
    const __m128i twice = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8);
        int bi = i >> 4, pi = i >> 1;
#if defined(__FMA__)
#define NL_FMA256(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define NL_FMA256(a, b, c) _mm256_add_ps((c), _mm256_mul_ps((a), (b)))
#endif
#define NL_ACC_ROW(px, sx, ax, bx) do { \
            __m128i pairs = _mm_loadl_epi64((const __m128i *)((px) + pi)); \
            __m128i codes = _mm_unpacklo_epi8(pairs, _mm_srli_epi16(pairs, 4)); \
            __m128i vals = _mm_shuffle_epi8(twice, _mm_and_si128(codes, mask)); \
            __m256 hsc = _mm256_set1_ps(w->value[(sx)[bi]] * 0.5f); \
            __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), hsc); \
            __m256 hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), hsc); \
            (ax) = NL_FMA256(lo, x0, (ax)); \
            (bx) = NL_FMA256(hi, x1, (bx)); \
        } while (0)
        NL_ACC_ROW(p0, s0, a0, b0);
        NL_ACC_ROW(p1, s1, a1, b1);
        NL_ACC_ROW(p2, s2, a2, b2);
        NL_ACC_ROW(p3, s3, a3, b3);
#undef NL_ACC_ROW
#undef NL_FMA256
    }
    out4[0] = hsum256_pair(a0, b0);
    out4[1] = hsum256_pair(a1, b1);
    out4[2] = hsum256_pair(a2, b2);
    out4[3] = hsum256_pair(a3, b3);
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

static void row_dot4_nvfp4(const Matrix *w, int row0, const float *x, float out4[4])
{
    for (int j = 0; j < 4; ++j) out4[j] = row_dot(w, row0 + j, x);
}

static void row_dot2_nvfp4_multi(const Matrix *w, int row0,
                                 const float *const *xs, int m,
                                 float out_m[4][2])
{
    for (int t = 0; t < m; ++t) {
        out_m[t][0] = row_dot(w, row0, xs[t]);
        out_m[t][1] = row_dot(w, row0 + 1, xs[t]);
    }
}

static void row_dot1_nvfp4_multi8(const Matrix *w, int row,
                                  const float *const xs[8], float out8[8])
{
    for (int t = 0; t < 8; ++t) out8[t] = row_dot(w, row, xs[t]);
}

static void row_dot4_nvfp4_multi8(const Matrix *w, int row0,
                                  const float *const xs[8], float out4x8[4][8])
{
    for (int r = 0; r < 4; ++r) row_dot1_nvfp4_multi8(w, row0 + r, xs, out4x8[r]);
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
    } else if (job->w->type == TP_U8) {
        int i = first;
        for (; i + 4 <= end; i += 4) row_dot4_nvfp4(job->w, i, job->x, job->out + i);
        for (; i < end; ++i) job->out[i] = row_dot(job->w, i, job->x);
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
    if (!m || !ctx || !project_head || m->head_project || m->step_backend || m->pos || m->ss) return -1;
    m->head_ctx = ctx;
    m->head_project = project_head;
    m->head_destroy = destroy;
    return 0;
}

int nl_model_view(const NLModel *m, NLModelView *out) {
    if (!m || !out) return -1;
    memset(out, 0, sizeof *out);
    out->schedule = schedule;
    out->e4 = m->e4;
    out->final_gamma = m->final_gamma;
    for (int i = 0; i < LAYERS; ++i) out->gamma[i] = m->gamma[i];
    for (int i = 0; i < MAMBAS; ++i) {
        const Mamba *mb = &m->mamba[i];
        out->mamba[i].in  = (NLFp8View){mb->in.data,  mb->in.rows,  mb->in.cols,  mb->in.input_scale,  mb->in.value};
        out->mamba[i].out = (NLFp8View){mb->out.data, mb->out.rows, mb->out.cols, mb->out.input_scale, mb->out.value};
        out->mamba[i].taps = mb->taps;
        out->mamba[i].bias = mb->bias;
        out->mamba[i].a_log = mb->a_log;
        out->mamba[i].d = mb->d;
        out->mamba[i].dt_bias = mb->dt_bias;
        out->mamba[i].gamma = mb->gamma;
    }
    for (int i = 0; i < MOES; ++i) {
        const Moe *me = &m->moe[i];
        out->moe[i].gate = me->gate;
        out->moe[i].correction = me->correction;
        for (int e = 0; e <= NL_EXPERTS; ++e) {
            out->moe[i].up[e]   = (NLNvfp4View){me->expert[e].up.data,   me->expert[e].up.blocks,   me->expert[e].up.rows,   me->expert[e].up.cols,   me->expert[e].up.value};
            out->moe[i].down[e] = (NLNvfp4View){me->expert[e].down.data, me->expert[e].down.blocks, me->expert[e].down.rows, me->expert[e].down.cols, me->expert[e].down.value};
        }
    }
    for (int i = 0; i < ATTNS; ++i) {
        const Attention *at = &m->attention[i];
        out->attn[i].q = (NLBf16View){at->q.data, at->q.rows, at->q.cols};
        out->attn[i].k = (NLBf16View){at->k.data, at->k.rows, at->k.cols};
        out->attn[i].v = (NLBf16View){at->v.data, at->v.rows, at->v.cols};
        out->attn[i].o = (NLBf16View){at->o.data, at->o.rows, at->o.cols};
        out->attn[i].k_scale = at->k_scale;
        out->attn[i].v_scale = at->v_scale;
        out->attn[i].k_lut = at->key;
        out->attn[i].v_lut = at->value;
    }
    out->head = (NLNvfp4View){m->head.data, m->head.blocks, m->head.rows, m->head.cols, m->head.value};
    for (int i = 0; i < LAYERS; ++i) {
        out->cvec[i] = m->cvec_layer[i];
        out->cvec_k[i] = m->cvec_k[i];
    }
    out->cvec_mode = m->cvec_mode;
    out->cvec_scale = m->cvec_scale;
    return 0;
}

void nl_embed_token(const NLModel *m, int id, float *out_hidden) {
    if (!m || !out_hidden || id < 0 || id >= VOCAB) return;
    const uint8_t *row = m->embedding + (size_t)2 * (size_t)id * NL_HIDDEN;
    for (int i = 0; i < NL_HIDDEN; ++i) out_hidden[i] = bf16(row + 2 * i);
}

void nl_embed_tokens(const NLModel *m, const int *ids, int count, float *out_hidden) {
    if (!m || !ids || !out_hidden || count <= 0) return;
    for (int t = 0; t < count; ++t)
        nl_embed_token(m, ids[t], out_hidden + (size_t)t * NL_HIDDEN);
}

typedef struct {
    const Moe *w;
    const float *x;
    const int *ids;
    const float *weights;
    float *up_buf;
    float *accum_out;
    _Atomic int *bad;
#if NL_HAS_VNNI
    const NLQ8ExVec *qx;
#endif
    int count;
    int chunks;
    int stage;
} NLColdJob;

static void cold_expert_worker(void *ctx, int task, int thread) {
    const NLColdJob *j = (const NLColdJob *)ctx;
    (void)thread;
    if (ctrlc_pressed()) return;
    if (j->stage == 0) {
        int k = task / j->chunks;
        int c = task % j->chunks;
        int first = c * 32;
        int end = first + 32;
        if (end > EXPAND) end = EXPAND;
        const Expert *ex = &j->w->expert[j->ids[k]];
        float *dst = j->up_buf + (size_t)k * EXPAND;
        int r = first;
        if (ex->up.type == TP_U8) {
            for (; r + 4 <= end; r += 4) {
                float tmp4[4];
#if NL_HAS_VNNI
                if (j->qx) row_dot4_nvfp4_vnni_q8(&ex->up, r, j->qx->q, j->qx->sx, j->qx->sub8, tmp4);
                else
#endif
                row_dot4_nvfp4(&ex->up, r, j->x, tmp4);
                for (int q = 0; q < 4; ++q) {
                    float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                    dst[r + q] = v * v;
                }
            }
        }
        for (; r < end; ++r) {
            float v = row_dot(&ex->up, r, j->x);
            if (v < 0.0f) v = 0.0f;
            dst[r] = v * v;
        }
    } else {
        int first = task * 32;
        int end = first + 32;
        if (end > NL_HIDDEN) end = NL_HIDDEN;
        int nb = 0;
        int r = first;
        for (; r + 4 <= end; r += 4) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < j->count; ++k) {
                const Expert *ex = &j->w->expert[j->ids[k]];
                const float *src = j->up_buf + (size_t)k * EXPAND;
                float tmp4[4];
                if (ex->down.type == TP_U8) {
#if NL_HAS_VNNI
                    if (j->qx) row_dot4_nvfp4_vnni_q8(&ex->down, r, j->qx[k].q, j->qx[k].sx, j->qx[k].sub8, tmp4);
                    else
#endif
                    row_dot4_nvfp4(&ex->down, r, src, tmp4);
                } else for (int q = 0; q < 4; ++q) tmp4[q] = row_dot(&ex->down, r + q, src);
                float wk = j->weights[k];
                for (int q = 0; q < 4; ++q) acc[q] += wk * tmp4[q];
            }
            for (int q = 0; q < 4; ++q) {
                j->accum_out[r + q] = acc[q];
                if (!isfinite(acc[q])) nb = 1;
            }
        }
        for (; r < end; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < j->count; ++k) {
                const Expert *ex = &j->w->expert[j->ids[k]];
                const float *src = j->up_buf + (size_t)k * EXPAND;
                sum += j->weights[k] * row_dot(&ex->down, r, src);
            }
            j->accum_out[r] = sum;
            if (!isfinite(sum)) nb = 1;
        }
        if (nb) atomic_store_explicit(j->bad, 1, memory_order_relaxed);
    }
}

int nl_eval_experts_cpu(NLModel *m, int moe_idx, const float *x,
                        const int *ids, const float *weights, int count,
                        float *accum_out) {
    if (!m || moe_idx < 0 || moe_idx >= MOES || !x || !ids || !weights || !accum_out ||
        count < 1 || count > NL_TOP_K) return -1;
    const Moe *w = &m->moe[moe_idx];
    for (int k = 0; k < count; ++k)
        if (ids[k] < 0 || ids[k] >= NL_EXPERTS || !isfinite(weights[k])) return -1;
    _Atomic int bad = 0;
    int up_chunks = (EXPAND + 31) / 32;
#if NL_HAS_VNNI
    int use_vnni = nl_vnni_enabled();
    NLQ8ExVec qx0;
    if (use_vnni) nl_quant_q8_blocks(x, NL_HIDDEN, qx0.q, qx0.sx, qx0.sub8);
    NLColdJob j0 = {w, x, ids, weights, m->cold_up, accum_out, &bad, use_vnni ? &qx0 : NULL, count, up_chunks, 0};
#else
    NLColdJob j0 = {w, x, ids, weights, m->cold_up, accum_out, &bad, count, up_chunks, 0};
#endif
    pool_run(cold_expert_worker, &j0, count * up_chunks);
    if (ctrlc_pressed()) return -1;
    int dn_chunks = (NL_HIDDEN + 31) / 32;
#if NL_HAS_VNNI
    NLQ8ExVec qx_up[NL_TOP_K];
    if (use_vnni) {
        for (int k = 0; k < count; ++k)
            nl_quant_q8_blocks(m->cold_up + (size_t)k * EXPAND, EXPAND, qx_up[k].q, qx_up[k].sx, qx_up[k].sub8);
    }
    NLColdJob j1 = {w, x, ids, weights, m->cold_up, accum_out, &bad, use_vnni ? qx_up : NULL, count, dn_chunks, 1};
#else
    NLColdJob j1 = {w, x, ids, weights, m->cold_up, accum_out, &bad, count, dn_chunks, 1};
#endif
    pool_run(cold_expert_worker, &j1, dn_chunks);
    if (ctrlc_pressed()) return -1;
    return atomic_load_explicit(&bad, memory_order_relaxed) ? -1 : 0;
}

enum { NL_MAX_PREFILL_BATCH = 512 };

typedef struct {
    const Moe *w;
    const float *x;
    const int *tok_ids;
    const int *u_ex;
    const int *u_start;
    const int *u_cnt;
    const int *perm;
    const int *ord;
    float *up_buf;
    float *down_buf;
    int chunks;
    int stage;
    int use_vnni;
} NLColdBatchJob;

static void cold_eval_expert_rows(const Expert *ex, const float *x, const int *tok_ids,
                                  const int *perm, int s0, int s1, float *up_buf,
                                  float *down_buf, int stage, int first, int end, int use_vnni) {
    (void)use_vnni;
    int m_tok = s1 - s0;
    if (stage == 0) {
        int r = first;
        if (ex->up.type == TP_U8) {
            if (m_tok == 1) {
                const float *xt = x + (size_t)tok_ids[perm[s0]] * NL_HIDDEN;
                float *dst = up_buf + (size_t)s0 * EXPAND;
#if NL_HAS_VNNI
                if (use_vnni) {
                    NLQ8ExVec qv1;
                    nl_quant_q8_blocks(xt, NL_HIDDEN, qv1.q, qv1.sx, qv1.sub8);
                    for (; r + 4 <= end; r += 4) {
                        float tmp4[4];
                        row_dot4_nvfp4_vnni_q8(&ex->up, r, qv1.q, qv1.sx, qv1.sub8, tmp4);
                        for (int q = 0; q < 4; ++q) {
                            float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                            dst[r + q] = v * v;
                        }
                    }
                } else
#endif
                for (; r + 4 <= end; r += 4) {
                    float tmp4[4];
                    row_dot4_nvfp4(&ex->up, r, xt, tmp4);
                    for (int q = 0; q < 4; ++q) {
                        float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                        dst[r + q] = v * v;
                    }
                }
            } else {
                int s_rem = s0 + (m_tok & ~7);
                if (s_rem > s0) {
                    int r8 = first;
#if NL_HAS_VNNI
                    if (use_vnni) {
                        for (int s = s0; s < s_rem; s += 8) {
                            NLQ8ExVec qv[8];
                            for (int t = 0; t < 8; ++t) {
                                const float *xt = x + (size_t)tok_ids[perm[s + t]] * NL_HIDDEN;
                                nl_quant_q8_blocks(xt, NL_HIDDEN, qv[t].q, qv[t].sx, qv[t].sub8);
                            }
                            for (int rr = first; rr + 4 <= end; rr += 4) {
                                float out4x8[4][8];
                                row_dot4_nvfp4_vnni_q8_multi8(&ex->up, rr, qv, out4x8);
                                for (int t = 0; t < 8; ++t) {
                                    float *dst = up_buf + (size_t)(s + t) * EXPAND + rr;
                                    for (int q = 0; q < 4; ++q) {
                                        float v = out4x8[q][t] < 0.0f ? 0.0f : out4x8[q][t];
                                        dst[q] = v * v;
                                    }
                                }
                            }
                        }
                        r8 = first + ((end - first) & ~3);
                    } else
#endif
                    for (; r8 + 4 <= end; r8 += 4) {
                        for (int s = s0; s < s_rem; s += 8) {
                            const float *xs[8];
                            for (int t = 0; t < 8; ++t)
                                xs[t] = x + (size_t)tok_ids[perm[s + t]] * NL_HIDDEN;
                            float out4x8[4][8];
                            row_dot4_nvfp4_multi8(&ex->up, r8, xs, out4x8);
                            for (int t = 0; t < 8; ++t) {
                                float *dst = up_buf + (size_t)(s + t) * EXPAND + r8;
                                for (int q = 0; q < 4; ++q) {
                                    float v = out4x8[q][t] < 0.0f ? 0.0f : out4x8[q][t];
                                    dst[q] = v * v;
                                }
                            }
                        }
                    }
                    for (; r8 < end; ++r8) {
                        for (int s = s0; s < s_rem; s += 8) {
                            const float *xs[8];
                            for (int t = 0; t < 8; ++t)
                                xs[t] = x + (size_t)tok_ids[perm[s + t]] * NL_HIDDEN;
                            float out8[8];
                            row_dot1_nvfp4_multi8(&ex->up, r8, xs, out8);
                            for (int t = 0; t < 8; ++t) {
                                float v = out8[t] < 0.0f ? 0.0f : out8[t];
                                up_buf[(size_t)(s + t) * EXPAND + r8] = v * v;
                            }
                        }
                    }
                }
                if (s_rem < s1) {
                    int r2 = first;
                    if (s1 - s_rem == 1) {
                        const float *xt = x + (size_t)tok_ids[perm[s_rem]] * NL_HIDDEN;
                        float *dst = up_buf + (size_t)s_rem * EXPAND;
#if NL_HAS_VNNI
                        if (use_vnni) {
                            NLQ8ExVec qv1;
                            nl_quant_q8_blocks(xt, NL_HIDDEN, qv1.q, qv1.sx, qv1.sub8);
                            for (; r2 + 4 <= end; r2 += 4) {
                                float tmp4[4];
                                row_dot4_nvfp4_vnni_q8(&ex->up, r2, qv1.q, qv1.sx, qv1.sub8, tmp4);
                                for (int q = 0; q < 4; ++q) {
                                    float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                                    dst[r2 + q] = v * v;
                                }
                            }
                        } else
#endif
                        for (; r2 + 4 <= end; r2 += 4) {
                            float tmp4[4];
                            row_dot4_nvfp4(&ex->up, r2, xt, tmp4);
                            for (int q = 0; q < 4; ++q) {
                                float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                                dst[r2 + q] = v * v;
                            }
                        }
                    } else {
                        for (; r2 + 2 <= end; r2 += 2) {
                            for (int s = s_rem; s < s1; ) {
                                int sm = s1 - s;
                                if (sm > 4) sm = 4;
                                if (sm >= 2) {
                                    const float *xs[4];
                                    for (int t = 0; t < sm; ++t)
                                        xs[t] = x + (size_t)tok_ids[perm[s + t]] * NL_HIDDEN;
                                    float out_m[4][2];
                                    row_dot2_nvfp4_multi(&ex->up, r2, xs, sm, out_m);
                                    for (int t = 0; t < sm; ++t) {
                                        float v0 = out_m[t][0] < 0.0f ? 0.0f : out_m[t][0];
                                        float v1 = out_m[t][1] < 0.0f ? 0.0f : out_m[t][1];
                                        float *dst = up_buf + (size_t)(s + t) * EXPAND + r2;
                                        dst[0] = v0 * v0;
                                        dst[1] = v1 * v1;
                                    }
                                    s += sm;
                                } else {
                                    const float *xt = x + (size_t)tok_ids[perm[s]] * NL_HIDDEN;
                                    float v0 = row_dot(&ex->up, r2, xt);
                                    float v1 = row_dot(&ex->up, r2 + 1, xt);
                                    if (v0 < 0.0f) v0 = 0.0f;
                                    if (v1 < 0.0f) v1 = 0.0f;
                                    float *dst = up_buf + (size_t)s * EXPAND + r2;
                                    dst[0] = v0 * v0;
                                    dst[1] = v1 * v1;
                                    s++;
                                }
                            }
                        }
                    }
                    for (; r2 < end; ++r2) {
                        for (int s = s_rem; s < s1; ++s) {
                            const float *xt = x + (size_t)tok_ids[perm[s]] * NL_HIDDEN;
                            float v = row_dot(&ex->up, r2, xt);
                            if (v < 0.0f) v = 0.0f;
                            up_buf[(size_t)s * EXPAND + r2] = v * v;
                        }
                    }
                }
                r = end;
            }
        }
        for (; r < end; ++r) {
            for (int s = s0; s < s1; ++s) {
                const float *xt = x + (size_t)tok_ids[perm[s]] * NL_HIDDEN;
                float v = row_dot(&ex->up, r, xt);
                if (v < 0.0f) v = 0.0f;
                up_buf[(size_t)s * EXPAND + r] = v * v;
            }
        }
    } else {
        int r = first;
        if (ex->down.type == TP_U8) {
            if (m_tok == 1) {
                const float *src = up_buf + (size_t)s0 * EXPAND;
                float *dst = down_buf + (size_t)s0 * NL_HIDDEN;
#if NL_HAS_VNNI
                if (use_vnni) {
                    NLQ8ExVec qv1;
                    nl_quant_q8_blocks(src, EXPAND, qv1.q, qv1.sx, qv1.sub8);
                    for (; r + 4 <= end; r += 4)
                        row_dot4_nvfp4_vnni_q8(&ex->down, r, qv1.q, qv1.sx, qv1.sub8, dst + r);
                } else
#endif
                for (; r + 4 <= end; r += 4)
                    row_dot4_nvfp4(&ex->down, r, src, dst + r);
            } else {
                int s_rem = s0 + (m_tok & ~7);
                if (s_rem > s0) {
                    int r8 = first;
#if NL_HAS_VNNI
                    if (use_vnni) {
                        for (int s = s0; s < s_rem; s += 8) {
                            NLQ8ExVec qv[8];
                            for (int t = 0; t < 8; ++t) {
                                const float *src = up_buf + (size_t)(s + t) * EXPAND;
                                nl_quant_q8_blocks(src, EXPAND, qv[t].q, qv[t].sx, qv[t].sub8);
                            }
                            for (int rr = first; rr + 4 <= end; rr += 4) {
                                float out4x8[4][8];
                                row_dot4_nvfp4_vnni_q8_multi8(&ex->down, rr, qv, out4x8);
                                for (int t = 0; t < 8; ++t) {
                                    float *dst = down_buf + (size_t)(s + t) * NL_HIDDEN + rr;
                                    for (int q = 0; q < 4; ++q) dst[q] = out4x8[q][t];
                                }
                            }
                        }
                        r8 = first + ((end - first) & ~3);
                    } else
#endif
                    for (; r8 + 4 <= end; r8 += 4) {
                        for (int s = s0; s < s_rem; s += 8) {
                            const float *xs[8];
                            for (int t = 0; t < 8; ++t)
                                xs[t] = up_buf + (size_t)(s + t) * EXPAND;
                            float out4x8[4][8];
                            row_dot4_nvfp4_multi8(&ex->down, r8, xs, out4x8);
                            for (int t = 0; t < 8; ++t) {
                                float *dst = down_buf + (size_t)(s + t) * NL_HIDDEN + r8;
                                for (int q = 0; q < 4; ++q) dst[q] = out4x8[q][t];
                            }
                        }
                    }
                    for (; r8 < end; ++r8) {
                        for (int s = s0; s < s_rem; s += 8) {
                            const float *xs[8];
                            for (int t = 0; t < 8; ++t)
                                xs[t] = up_buf + (size_t)(s + t) * EXPAND;
                            float out8[8];
                            row_dot1_nvfp4_multi8(&ex->down, r8, xs, out8);
                            for (int t = 0; t < 8; ++t)
                                down_buf[(size_t)(s + t) * NL_HIDDEN + r8] = out8[t];
                        }
                    }
                }
                if (s_rem < s1) {
                    int r2 = first;
                    if (s1 - s_rem == 1) {
                        const float *src = up_buf + (size_t)s_rem * EXPAND;
                        float *dst = down_buf + (size_t)s_rem * NL_HIDDEN;
#if NL_HAS_VNNI
                        if (use_vnni) {
                            NLQ8ExVec qv1;
                            nl_quant_q8_blocks(src, EXPAND, qv1.q, qv1.sx, qv1.sub8);
                            for (; r2 + 4 <= end; r2 += 4)
                                row_dot4_nvfp4_vnni_q8(&ex->down, r2, qv1.q, qv1.sx, qv1.sub8, dst + r2);
                        } else
#endif
                        for (; r2 + 4 <= end; r2 += 4)
                            row_dot4_nvfp4(&ex->down, r2, src, dst + r2);
                    } else {
                        for (; r2 + 2 <= end; r2 += 2) {
                            for (int s = s_rem; s < s1; ) {
                                int sm = s1 - s;
                                if (sm > 4) sm = 4;
                                if (sm >= 2) {
                                    const float *xs[4];
                                    for (int t = 0; t < sm; ++t)
                                        xs[t] = up_buf + (size_t)(s + t) * EXPAND;
                                    float out_m[4][2];
                                    row_dot2_nvfp4_multi(&ex->down, r2, xs, sm, out_m);
                                    for (int t = 0; t < sm; ++t) {
                                        float *dst = down_buf + (size_t)(s + t) * NL_HIDDEN + r2;
                                        dst[0] = out_m[t][0];
                                        dst[1] = out_m[t][1];
                                    }
                                    s += sm;
                                } else {
                                    const float *src = up_buf + (size_t)s * EXPAND;
                                    float *dst = down_buf + (size_t)s * NL_HIDDEN + r2;
                                    dst[0] = row_dot(&ex->down, r2, src);
                                    dst[1] = row_dot(&ex->down, r2 + 1, src);
                                    s++;
                                }
                            }
                        }
                    }
                    for (; r2 < end; ++r2) {
                        for (int s = s_rem; s < s1; ++s) {
                            const float *src = up_buf + (size_t)s * EXPAND;
                            down_buf[(size_t)s * NL_HIDDEN + r2] = row_dot(&ex->down, r2, src);
                        }
                    }
                }
                r = end;
            }
        }
        for (; r < end; ++r) {
            for (int s = s0; s < s1; ++s) {
                const float *src = up_buf + (size_t)s * EXPAND;
                down_buf[(size_t)s * NL_HIDDEN + r] = row_dot(&ex->down, r, src);
            }
        }
    }
}

static void cold_expert_batch_worker(void *ctx, int task, int thread) {
    const NLColdBatchJob *j = (const NLColdBatchJob *)ctx;
    (void)thread;
    if (ctrlc_pressed()) return;
    int g = task / j->chunks;
    int c = task % j->chunks;
    int first = c * 32;
    int limit = j->stage == 0 ? EXPAND : NL_HIDDEN;
    int end = first + 32;
    if (end > limit) end = limit;
    const Expert *ex = &j->w->expert[j->u_ex[g]];
    int s0 = j->u_start[g], s1 = s0 + j->u_cnt[g];
    cold_eval_expert_rows(ex, j->x, j->tok_ids, j->perm, s0, s1,
                          j->up_buf, j->down_buf, j->stage, first, end, j->use_vnni);
}

static void cold_expert_fused_worker(void *ctx, int task, int thread) {
    const NLColdBatchJob *j = (const NLColdBatchJob *)ctx;
    (void)thread;
    if (ctrlc_pressed()) return;
    int g = j->ord[task];
    const Expert *ex = &j->w->expert[j->u_ex[g]];
    int s0 = j->u_start[g], s1 = s0 + j->u_cnt[g];
#if NL_HAS_VNNI
    if (j->use_vnni && ex->up.type == TP_U8 && ex->down.type == TP_U8) {
        int m_tok = s1 - s0;
        int s_rem = s0 + (m_tok & ~7);
        for (int s = s0; s < s_rem; s += 8) {
            NLQ8ExVec qv[8];
            for (int t = 0; t < 8; ++t) {
                const float *xt = j->x + (size_t)j->tok_ids[j->perm[s + t]] * NL_HIDDEN;
                nl_quant_q8_blocks(xt, NL_HIDDEN, qv[t].q, qv[t].sx, qv[t].sub8);
            }
            for (int r = 0; r < EXPAND; r += 4) {
                float out4x8[4][8];
                row_dot4_nvfp4_vnni_q8_multi8(&ex->up, r, qv, out4x8);
                for (int t = 0; t < 8; ++t) {
                    float *dst = j->up_buf + (size_t)(s + t) * EXPAND + r;
                    for (int q = 0; q < 4; ++q) {
                        float v = out4x8[q][t] < 0.0f ? 0.0f : out4x8[q][t];
                        dst[q] = v * v;
                    }
                }
            }
        }
        if (s_rem < s1) {
            if (s1 - s_rem == 1) {
                const float *xt = j->x + (size_t)j->tok_ids[j->perm[s_rem]] * NL_HIDDEN;
                float *dst = j->up_buf + (size_t)s_rem * EXPAND;
                NLQ8ExVec qv1;
                nl_quant_q8_blocks(xt, NL_HIDDEN, qv1.q, qv1.sx, qv1.sub8);
                for (int r = 0; r < EXPAND; r += 4) {
                    float tmp4[4];
                    row_dot4_nvfp4_vnni_q8(&ex->up, r, qv1.q, qv1.sx, qv1.sub8, tmp4);
                    for (int q = 0; q < 4; ++q) {
                        float v = tmp4[q] < 0.0f ? 0.0f : tmp4[q];
                        dst[r + q] = v * v;
                    }
                }
            } else {
                for (int first = 0; first < EXPAND; first += 32) {
                    int end = first + 32;
                    if (end > EXPAND) end = EXPAND;
                    cold_eval_expert_rows(ex, j->x, j->tok_ids, j->perm, s_rem, s1,
                                          j->up_buf, j->down_buf, 0, first, end, j->use_vnni);
                }
            }
        }
        if (ctrlc_pressed()) return;
        for (int s = s0; s < s_rem; s += 8) {
            NLQ8ExVec qv[8];
            for (int t = 0; t < 8; ++t) {
                const float *src = j->up_buf + (size_t)(s + t) * EXPAND;
                nl_quant_q8_blocks(src, EXPAND, qv[t].q, qv[t].sx, qv[t].sub8);
            }
            for (int r = 0; r < NL_HIDDEN; r += 4) {
                float out4x8[4][8];
                row_dot4_nvfp4_vnni_q8_multi8(&ex->down, r, qv, out4x8);
                for (int t = 0; t < 8; ++t) {
                    float *dst = j->down_buf + (size_t)(s + t) * NL_HIDDEN + r;
                    for (int q = 0; q < 4; ++q) dst[q] = out4x8[q][t];
                }
            }
        }
        if (s_rem < s1) {
            if (s1 - s_rem == 1) {
                const float *src = j->up_buf + (size_t)s_rem * EXPAND;
                float *dst = j->down_buf + (size_t)s_rem * NL_HIDDEN;
                NLQ8ExVec qv1;
                nl_quant_q8_blocks(src, EXPAND, qv1.q, qv1.sx, qv1.sub8);
                for (int r = 0; r < NL_HIDDEN; r += 4)
                    row_dot4_nvfp4_vnni_q8(&ex->down, r, qv1.q, qv1.sx, qv1.sub8, dst + r);
            } else {
                for (int first = 0; first < NL_HIDDEN; first += 32) {
                    int end = first + 32;
                    if (end > NL_HIDDEN) end = NL_HIDDEN;
                    cold_eval_expert_rows(ex, j->x, j->tok_ids, j->perm, s_rem, s1,
                                          j->up_buf, j->down_buf, 1, first, end, j->use_vnni);
                }
            }
        }
        return;
    }
#endif
    for (int first = 0; first < EXPAND; first += 32) {
        int end = first + 32;
        if (end > EXPAND) end = EXPAND;
        cold_eval_expert_rows(ex, j->x, j->tok_ids, j->perm, s0, s1,
                              j->up_buf, j->down_buf, 0, first, end, j->use_vnni);
    }
    if (ctrlc_pressed()) return;
    for (int first = 0; first < NL_HIDDEN; first += 32) {
        int end = first + 32;
        if (end > NL_HIDDEN) end = NL_HIDDEN;
        cold_eval_expert_rows(ex, j->x, j->tok_ids, j->perm, s0, s1,
                              j->up_buf, j->down_buf, 1, first, end, j->use_vnni);
    }
}

typedef struct {
    const float *down_buf;
    const int *tok_ids;
    const int *inv_perm;
    const float *weights;
    float *accum_out;
    _Atomic int *bad;
    int n_tokens;
    int count;
} NLColdBatchAccumJob;

static void cold_expert_batch_accum_worker(void *ctx, int task, int thread) {
    const NLColdBatchAccumJob *j = (const NLColdBatchAccumJob *)ctx;
    (void)thread;
    int first = task * 32;
    int end = first + 32;
    if (end > NL_HIDDEN) end = NL_HIDDEN;
    int len = end - first;
    for (int t = 0; t < j->n_tokens; ++t)
        memset(j->accum_out + (size_t)t * NL_HIDDEN + first, 0, (size_t)len * sizeof(float));
    for (int u = 0; u < j->count; ++u) {
        float w = j->weights[u];
        const float *src = j->down_buf + (size_t)j->inv_perm[u] * NL_HIDDEN + first;
        float *dst = j->accum_out + (size_t)j->tok_ids[u] * NL_HIDDEN + first;
        for (int i = 0; i < len; ++i) dst[i] += w * src[i];
    }
    int nb = 0;
    for (int t = 0; t < j->n_tokens && !nb; ++t) {
        const float *dst = j->accum_out + (size_t)t * NL_HIDDEN + first;
        for (int i = 0; i < len; ++i)
            if (!isfinite(dst[i])) { nb = 1; break; }
    }
    if (nb) atomic_store_explicit(j->bad, 1, memory_order_relaxed);
}

int nl_eval_experts_cpu_batch(NLModel *m, int moe_idx, const float *x,
                              int n_tokens, const int *tok_ids, const int *ex_ids,
                              const float *weights, int count, float *accum_out) {
    if (!m || moe_idx < 0 || moe_idx >= MOES || !x || !tok_ids || !ex_ids || !weights || !accum_out ||
        n_tokens < 1 || n_tokens > NL_MAX_PREFILL_BATCH || count < 1 || count > n_tokens * NL_TOP_K) return -1;
    const Moe *w = &m->moe[moe_idx];
    int cnt[NL_EXPERTS] = {0};
    for (int u = 0; u < count; ++u) {
        if (tok_ids[u] < 0 || tok_ids[u] >= n_tokens ||
            ex_ids[u] < 0 || ex_ids[u] >= NL_EXPERTS || !isfinite(weights[u])) return -1;
        cnt[ex_ids[u]]++;
    }
    if (count > m->batch_cap) {
        int new_cap = count < 64 * NL_TOP_K ? 64 * NL_TOP_K : count;
        float *nu = (float *)malloc((size_t)new_cap * EXPAND * sizeof(float));
        float *nd = (float *)malloc((size_t)new_cap * NL_HIDDEN * sizeof(float));
        if (!nu || !nd) {
            free(nu); free(nd);
            return -1;
        }
        free(m->batch_up); free(m->batch_down);
        m->batch_up = nu; m->batch_down = nd; m->batch_cap = new_cap;
    }
    int u_ex[NL_EXPERTS], u_start[NL_EXPERTS], u_cnt[NL_EXPERTS], off[NL_EXPERTS];
    int n_uniq = 0, cur = 0;
    for (int e = 0; e < NL_EXPERTS; ++e) {
        if (cnt[e] > 0) {
            u_ex[n_uniq] = e;
            u_start[n_uniq] = cur;
            u_cnt[n_uniq] = cnt[e];
            off[e] = cur;
            cur += cnt[e];
            n_uniq++;
        }
    }
    int perm[NL_MAX_PREFILL_BATCH * NL_TOP_K], inv_perm[NL_MAX_PREFILL_BATCH * NL_TOP_K];
    for (int u = 0; u < count; ++u) {
        int s = off[ex_ids[u]]++;
        perm[s] = u;
        inv_perm[u] = s;
    }
    int dn_chunks = (NL_HIDDEN + 31) / 32;
#if NL_HAS_VNNI
    int use_vnni = nl_vnni_for_tokens(n_tokens);
#else
    int use_vnni = 0;
#endif
    const char *cf = getenv("VKLLM_NL_COLD_FUSED");
    int fused_on = (!cf || strcmp(cf, "0") != 0);
    if (fused_on && n_uniq >= 32) {
        int ord[NL_EXPERTS];
        for (int g = 0; g < n_uniq; ++g) {
            int k = g;
            while (k > 0 && u_cnt[ord[k - 1]] < u_cnt[g]) {
                ord[k] = ord[k - 1];
                k--;
            }
            ord[k] = g;
        }
        NLColdBatchJob fj = {w, x, tok_ids, u_ex, u_start, u_cnt, perm, ord, m->batch_up, m->batch_down, 0, 0, use_vnni};
        pool_run(cold_expert_fused_worker, &fj, n_uniq);
        if (ctrlc_pressed()) return -1;
    } else {
        int up_chunks = (EXPAND + 31) / 32;
        NLColdBatchJob j0 = {w, x, tok_ids, u_ex, u_start, u_cnt, perm, NULL, m->batch_up, m->batch_down, up_chunks, 0, use_vnni};
        pool_run(cold_expert_batch_worker, &j0, n_uniq * up_chunks);
        if (ctrlc_pressed()) return -1;
        NLColdBatchJob j1 = {w, x, tok_ids, u_ex, u_start, u_cnt, perm, NULL, m->batch_up, m->batch_down, dn_chunks, 1, use_vnni};
        pool_run(cold_expert_batch_worker, &j1, n_uniq * dn_chunks);
        if (ctrlc_pressed()) return -1;
    }
    _Atomic int bad = 0;
    NLColdBatchAccumJob aj = {m->batch_down, tok_ids, inv_perm, weights, accum_out, &bad, n_tokens, count};
    pool_run(cold_expert_batch_accum_worker, &aj, dn_chunks);
    return (!ctrlc_pressed() && !atomic_load_explicit(&bad, memory_order_relaxed)) ? 0 : -1;
}

int nl_step_bind_backend(NLModel *m, void *ctx, NLStepBackendFn step_fn,
                         NLResetBackendFn reset_fn, NLHeadDestroyFn destroy_fn) {
    if (!m || !ctx || !step_fn || m->step_backend || m->head_project || m->pos) return -1;
    m->step_ctx = ctx;
    m->step_backend = step_fn;
    m->step_reset = reset_fn;
    m->step_destroy = destroy_fn;
    return 0;
}

int nl_prefill_bind_backend(NLModel *m, NLPrefillBackendFn prefill_fn) {
    if (!m || !m->step_backend || !prefill_fn || m->pos) return -1;
    m->prefill_backend = prefill_fn;
    return 0;
}

int nl_verify_bind_backend(NLModel *m, NLSpecCapBackendFn cap_fn,
                           NLVerifyBackendFn verify_fn, NLCommitBackendFn commit_fn) {
    if (!m || !m->step_backend || !cap_fn || !verify_fn || !commit_fn || m->pos) return -1;
    m->spec_cap_backend = cap_fn;
    m->verify_backend = verify_fn;
    m->commit_backend = commit_fn;
    return 0;
}

int nl_pick_bind_backend(NLModel *m, NLStepPickBackendFn step_pick,
                         NLPrefillPickBackendFn prefill_pick,
                         NLVerifyPickBackendFn verify_pick) {
    if (!m || !m->step_backend || !step_pick || m->pos) return -1;
    m->step_pick_backend = step_pick;
    m->prefill_pick_backend = prefill_pick;
    m->verify_pick_backend = verify_pick;
    return 0;
}

int nl_state_bind_backend(NLModel *m, NLStateSaveBackendFn save_fn,
                          NLStateLoadBackendFn load_fn) {
    if (!m || !m->step_backend || !save_fn || !load_fn || m->pos) return -1;
    m->state_save_backend = save_fn;
    m->state_load_backend = load_fn;
    return 0;
}

void nl_state_sizes(const NLModel *m, int pos, size_t *out_mamba_bytes, size_t *out_kv_bytes) {
    (void)m;
    if (out_mamba_bytes) *out_mamba_bytes = sizeof(((const NLModel *)0)->bank[0]);
    if (out_kv_bytes) *out_kv_bytes = pos > 0 ? (size_t)pos * KV_BYTES : 0u;
}

int nl_state_save(NLModel *m, void *mamba_dst, void *kv_dst, int *out_pos) {
    if (!m || m->verify_active || m->pos <= 0 || m->pos > m->context || !mamba_dst || !kv_dst)
        return -1;
    if (m->step_backend) {
        if (!m->state_save_backend) return -1;
        char err[256] = "";
        if (m->state_save_backend(m->step_ctx, m->pos, mamba_dst, kv_dst, err, sizeof err) != 0)
            return -1;
    } else {
        const size_t kv_row = (size_t)m->pos * 2u * KV_WIDTH;
        const size_t stride = (size_t)m->context * 2u * KV_WIDTH;
        memcpy(mamba_dst, m->bank[m->pos & 1], sizeof(m->bank[0]));
        for (int a = 0; a < ATTNS; ++a)
            memcpy((uint8_t *)kv_dst + (size_t)a * kv_row, m->kv + (size_t)a * stride, kv_row);
    }
    if (out_pos) *out_pos = m->pos;
    return 0;
}

int nl_state_load(NLModel *m, int pos, const void *mamba_src, const void *kv_src) {
    if (!m || pos < 0 || pos > m->context || (pos > 0 && (!mamba_src || !kv_src)))
        return -1;
    if (m->step_backend) {
        if (!m->state_load_backend) return -1;
        char err[256] = "";
        if (m->state_load_backend(m->step_ctx, pos, mamba_src, kv_src, err, sizeof err) != 0)
            return -1;
    } else if (pos == 0) {
        memset(m->bank, 0, sizeof(m->bank));
    } else {
        const size_t kv_row = (size_t)pos * 2u * KV_WIDTH;
        const size_t stride = (size_t)m->context * 2u * KV_WIDTH;
        memcpy(m->bank[pos & 1], mamba_src, sizeof(m->bank[0]));
        for (int a = 0; a < ATTNS; ++a)
            memcpy(m->kv + (size_t)a * stride, (const uint8_t *)kv_src + (size_t)a * kv_row, kv_row);
    }
    m->pos = pos;
    m->verify_active = 0;
    m->verify_start = 0;
    m->verify_count = 0;
    nl_solospec_reset_carry(m);
    return 0;
}

int nl_has_gpu_pick(const NLModel *m) {
    return m && m->step_pick_backend;
}

void *nl_backend_handle(const NLModel *m, int *out_is_full) {
    if (out_is_full) *out_is_full = 0;
    if (!m) return NULL;
    if (m->step_backend && m->step_ctx) {
        if (out_is_full) *out_is_full = 1;
        return m->step_ctx;
    }
    return m->head_project ? m->head_ctx : NULL;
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
        if (m->cvec_k[i] > 0) nl_cvec_apply_row(m, i, m->residual);
        if (m->hid_dump) memcpy(m->hid_dump + (size_t)i * NL_HIDDEN, m->residual, sizeof(float) * NL_HIDDEN);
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
    if (m && (m->verify_active || (m->ss && (m->ss->verify_count || m->ss->failed)))) return -1;
    if (m && m->step_backend && !m->hid_dump) {
        if (id < 0 || id >= VOCAB || m->pos >= m->context || ctrlc_pressed()) return -1;
        char err[192] = "";
        if (m->step_backend(m->step_ctx, id, m->pos, logits, err, sizeof err) != 0) {
            fprintf(stderr, "Lightning Vulkan step failed: %s\n", *err ? err : "runtime error");
            return -1;
        }
        if (logits && projection_f32_result(logits, 1, VOCAB, NULL) != PROJECTION_OK) {
            fprintf(stderr, "Lightning Vulkan step returned nonfinite logits\n");
            return -1;
        }
        ++m->pos;
        return 0;
    }
    return step(m, id, logits);
}

static int nl_prefill_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VKLLM_NL_PREFILL");
        v = (!e || strcmp(e, "0") != 0);
    }
    return v;
}

static int nl_spec_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VKLLM_NL_SPEC");
        v = (!e || strcmp(e, "0") != 0);
    }
    return v;
}

int nl_prefill(NLModel *m, const int *ids, int count, float *logits) {
    if (!m || !ids || count < 1 || m->pos + count > m->context || ctrlc_pressed()) return -1;
    if (m->verify_active || (m->ss && (m->ss->verify_count || m->ss->failed))) return -1;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= VOCAB) return -1;
    if (count > 1 && m->prefill_backend && nl_prefill_enabled() && !m->hid_dump) {
        char err[192] = "";
        if (m->prefill_backend(m->step_ctx, ids, m->pos, count, logits, err, sizeof err) != 0) {
            fprintf(stderr, "Lightning Vulkan prefill failed: %s\n", *err ? err : "runtime error");
            return -1;
        }
        if (logits && projection_f32_result(logits, 1, VOCAB, NULL) != PROJECTION_OK) {
            fprintf(stderr, "Lightning Vulkan prefill returned nonfinite logits\n");
            return -1;
        }
        m->pos += count;
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        if (nl_step(m, ids[i], i + 1 == count ? logits : NULL) != 0) return -1;
    }
    return 0;
}

int nl_verify_limit(const NLModel *m) {
    if (!m || m->verify_active || !m->verify_backend || !m->spec_cap_backend ||
        !nl_spec_enabled())
        return 0;
    int cap = m->spec_cap_backend(m->step_ctx);
    return cap > 0 ? cap : 0;
}

int nl_verify(NLModel *m, const int *ids, int count, float *logits) {
    int cap = nl_verify_limit(m);
    if (!m || !ids || !logits || cap < 1 || count < 2 || count > cap + 1 ||
        m->pos + count > m->context || ctrlc_pressed())
        return -1;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= VOCAB) return -1;
    char err[192] = "";
    if (m->verify_backend(m->step_ctx, ids, m->pos, count, logits, err, sizeof err) != 0) {
        fprintf(stderr, "Lightning Vulkan verify failed: %s\n", *err ? err : "runtime error");
        nl_reset(m);
        return -1;
    }
    if (projection_f32_result(logits, (size_t)count, VOCAB, NULL) != PROJECTION_OK) {
        fprintf(stderr, "Lightning Vulkan verify returned nonfinite logits\n");
        nl_reset(m);
        return -1;
    }
    m->verify_active = 1;
    m->verify_start = m->pos;
    m->verify_count = count;
    return 0;
}

int nl_step_pick(NLModel *m, int id, int mask_chat, int *out_id)
{
    if (!m || !out_id || !m->step_pick_backend || m->verify_active ||
        (m->ss && (m->ss->verify_count || m->ss->failed)) ||
        id < 0 || id >= VOCAB || m->pos >= m->context || ctrlc_pressed())
        return -1;
    char err[192] = "";
    int picked = -1;
    if (m->step_pick_backend(m->step_ctx, id, m->pos, mask_chat, &picked, err, sizeof err) != 0) {
        fprintf(stderr, "Lightning Vulkan step pick failed: %s\n", *err ? err : "runtime error");
        return -1;
    }
    *out_id = picked;
    if (picked >= 0 && picked < VOCAB) ++m->pos;
    return 0;
}

int nl_prefill_pick(NLModel *m, const int *ids, int count, int mask_chat, int *out_id) {
    if (!m || !ids || !out_id || !m->step_pick_backend || count < 1 ||
        m->pos + count > m->context || ctrlc_pressed())
        return -1;
    if (m->verify_active || (m->ss && (m->ss->verify_count || m->ss->failed))) return -1;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= VOCAB) return -1;
    if (count > 1 && m->prefill_pick_backend && nl_prefill_enabled()) {
        char err[192] = "";
        int picked = -1;
        if (m->prefill_pick_backend(m->step_ctx, ids, m->pos, count, mask_chat,
                                    &picked, err, sizeof err) != 0) {
            fprintf(stderr, "Lightning Vulkan prefill pick failed: %s\n", *err ? err : "runtime error");
            return -1;
        }
        *out_id = picked;
        if (picked >= 0 && picked < VOCAB) m->pos += count;
        return 0;
    }
    for (int i = 0; i + 1 < count; ++i) {
        if (nl_step(m, ids[i], NULL) != 0) return -1;
    }
    return nl_step_pick(m, ids[count - 1], mask_chat, out_id);
}

int nl_verify_pick(NLModel *m, const int *ids, int count, int mask_chat, int *out_ids) {
    int cap = nl_verify_limit(m);
    if (!m || !ids || !out_ids || !m->verify_pick_backend || cap < 1 ||
        count < 2 || count > cap + 1 || m->pos + count > m->context || ctrlc_pressed())
        return -1;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= VOCAB) return -1;
    char err[192] = "";
    if (m->verify_pick_backend(m->step_ctx, ids, m->pos, count, mask_chat,
                               out_ids, err, sizeof err) != 0) {
        fprintf(stderr, "Lightning Vulkan verify pick failed: %s\n", *err ? err : "runtime error");
        nl_reset(m);
        return -1;
    }
    m->verify_active = 1;
    m->verify_start = m->pos;
    m->verify_count = count;
    return 0;
}

int nl_verify_commit(NLModel *m, int accepted) {
    if (!m || !m->verify_active || !m->commit_backend ||
        accepted < 0 || accepted >= m->verify_count)
        return -1;
    char err[192] = "";
    if (m->commit_backend(m->step_ctx, accepted, err, sizeof err) != 0) {
        fprintf(stderr, "Lightning Vulkan verify commit failed: %s\n", *err ? err : "runtime error");
        nl_reset(m);
        return -1;
    }
    m->pos = m->verify_start + accepted + 1;
    m->verify_active = 0;
    m->verify_start = 0;
    m->verify_count = 0;
    return 0;
}

void nl_verify_abort(NLModel *m) {
    if (m && m->verify_active) nl_reset(m);
}

#include "nl_solospec.inc"
