/* Native C23 port of tinypar (TPAR4) 4-layer d=160 bidirectional transformer paragraph & line-break model.
 * Reference: tinyasr/src/tinypar.rs. */

#include "models/tinyasr_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TPAR_NUM_BUCKETS     8192u
#define TPAR_EMB_DIM         64u
#define TPAR_LANG_EMB_DIM    16u
#define TPAR_N_SCALARS       15u
#define TPAR_IN_DIM          (TPAR_EMB_DIM * 3u + TPAR_N_SCALARS + TPAR_LANG_EMB_DIM) /* 223 */
#define TPAR_D_MODEL         160u
#define TPAR_N_HEADS         4u
#define TPAR_HEAD_DIM        (TPAR_D_MODEL / TPAR_N_HEADS) /* 40 */
#define TPAR_FFN_DIM         320u
#define TPAR_N_LAYERS        4u
#define TPAR_MAX_POS         64u

#define TPAR_MIN_PARA_CHARS  300u
#define TPAR_MIN_BLOCK_SENTS 2u
#define TPAR_MIN_BLOCK_CHARS 180u
#define TPAR_BALANCED_TAU_PP 0.50f

typedef struct {
    TasrPacked qkv_w; /* [480, 160] */
    float     *qkv_b; /* [480] */
    TasrPacked out_w; /* [160, 160] */
    float     *out_b; /* [160] */
    TasrPacked ff1_w; /* [320, 160] */
    float     *ff1_b; /* [320] */
    TasrPacked ff2_w; /* [160, 320] */
    float     *ff2_b; /* [160] */
    float     *n1_w;  /* [160] */
    float     *n1_b;  /* [160] */
    float     *n2_w;  /* [160] */
    float     *n2_b;  /* [160] */
} TparLayer;

struct TasrPara {
    char     **langs;
    size_t     n_langs;
    float      tau_pp;
    float      tau_nl;
    uint8_t   *emb_q4;   /* [8192 * 32] */
    float     *emb_sc;   /* [8192] */
    float     *lang_emb; /* [n_langs * 16] */
    TasrPacked in_w;     /* [160, 223] */
    float     *in_b;     /* [160] */
    float     *in_nw;    /* [160] */
    float     *in_nb;    /* [160] */
    float     *pos_emb;  /* [64 * 160] */
    TparLayer  layers[TPAR_N_LAYERS];
    float     *h_nw;     /* [320] */
    float     *h_nb;     /* [320] */
    TasrPacked h1_w;     /* [160, 320] */
    float     *h1_b;     /* [160] */
    TasrPacked h3_w;     /* [3, 160] */
    float     *h3_b;     /* [3] */
};

struct TasrParaState {
    char  **hist_sents;
    size_t  n_hist;
    size_t  cap_hist;
    size_t  para_sents;
    size_t  para_chars;
    size_t  total_chars;
    int     prev_ended;
};

/* -------------------------------------------------------------------------
 * Small String & Error Helpers
 * ------------------------------------------------------------------------- */
static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "error");
}

static char *para_strndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *para_strdup(const char *s) {
    return para_strndup(s ? s : "", s ? strlen(s) : 0u);
}

static int ascii_icmp_n(const char *a, size_t alen, const char *b, size_t blen) {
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

/* -------------------------------------------------------------------------
 * Unicode Helpers (matching tinypar.rs)
 * ------------------------------------------------------------------------- */
static int p_is_ws(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return 1;
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return 1;
    return (cp >= 0x2000u && cp <= 0x200Au);
}

static int p_is_cjk(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x30FFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0xAC00u && cp <= 0xD7AFu);
}

static int p_is_digit(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return 1;
    if (cp >= 0x0660u && cp <= 0x0669u) return 1;
    if (cp >= 0x06F0u && cp <= 0x06F9u) return 1;
    if (cp >= 0x0966u && cp <= 0x096Fu) return 1;
    if (cp >= 0x17E0u && cp <= 0x17E9u) return 1;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return 1;
    return 0;
}

static int p_is_alpha(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp < 0x80u) return 0;
    if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return 1;
    if (cp >= 0x0370u && cp <= 0x052Fu) return 1;
    if ((cp >= 0x0531u && cp <= 0x0556u) || (cp >= 0x0560u && cp <= 0x0588u)) return 1;
    if (cp >= 0x05D0u && cp <= 0x05F2u) return 1;
    if ((cp >= 0x0620u && cp <= 0x064Au) || (cp >= 0x0671u && cp <= 0x06D5u)) return 1;
    if (cp >= 0x0904u && cp <= 0x0DC6u) return 1;
    if (cp >= 0x0E01u && cp <= 0x0EC6u) return 1;
    if (cp >= 0x0F40u && cp <= 0x102Au) return 1;
    if ((cp >= 0x10A0u && cp <= 0x10FFu) || (cp >= 0x1C90u && cp <= 0x1CBAu)) return 1;
    if (cp >= 0x1100u && cp <= 0x135Au) return 1;
    if ((cp >= 0x1780u && cp <= 0x17B3u) || cp == 0x17D7u || cp == 0x17DCu) return 1;
    if (cp >= 0x1E00u && cp <= 0x1FFCu) return 1;
    if (cp >= 0x3041u && cp <= 0x318Eu) return 1;
    if (cp >= 0x3400u && cp <= 0x4DBFu) return 1;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return 1;
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return 1;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return 1;
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return 1;
    return 0;
}

static uint32_t p_to_lower(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32u;
    if (cp < 0x80u) return cp;
    if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) return cp + 32u;
    if (cp >= 0x0100u && cp <= 0x0136u && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x0130u) return 'i';
    if (cp >= 0x0139u && cp <= 0x0147u && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x014Au && cp <= 0x0176u && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x0178u) return 0x00FFu;
    if (cp >= 0x0179u && cp <= 0x017Du && (cp & 1u) == 1u) return cp + 1u;
    if (cp == 0x018Fu) return 0x0259u;
    if (cp == 0x01A0u || cp == 0x01AFu) return cp + 1u;
    if (cp >= 0x01CDu && cp <= 0x01DBu && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x01DEu && cp <= 0x01EEu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x01F8u && cp <= 0x021Eu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x0222u && cp <= 0x0232u && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x0386u) return 0x03ACu;
    if (cp >= 0x0388u && cp <= 0x038Au) return cp + 0x25u;
    if (cp == 0x038Cu) return 0x03CCu;
    if (cp == 0x038Eu) return 0x03CDu;
    if (cp == 0x038Fu) return 0x03CEu;
    if (cp >= 0x0391u && cp <= 0x03A1u) return cp + 0x20u;
    if (cp >= 0x03A3u && cp <= 0x03ABu) return cp + 0x20u;
    if (cp >= 0x0400u && cp <= 0x040Fu) return cp + 0x50u;
    if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 0x20u;
    if (cp >= 0x0460u && cp <= 0x0480u && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x048Au && cp <= 0x04BEu && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x04C0u) return 0x04CFu;
    if (cp >= 0x04C1u && cp <= 0x04CDu && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x04D0u && cp <= 0x052Eu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x0531u && cp <= 0x0556u) return cp + 0x30u;
    if (cp >= 0x1C90u && cp <= 0x1CBAu) return cp - 0x0BC0u;
    if (cp >= 0x1E00u && cp <= 0x1E94u && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x1EA0u && cp <= 0x1EFEu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return cp + 32u;
    return cp;
}

static int p_is_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return 1;
    if (cp < 0x80u) return 0;
    if (cp >= 0x00E0u && cp <= 0x00FFu && cp != 0x00F7u) return 1;
    if (cp >= 0x0101u && cp <= 0x0137u && (cp & 1u) == 1u) return 1;
    if (cp == 0x0131u || cp == 0x017Fu || cp == 0x01A1u || cp == 0x01B0u || cp == 0x0259u) return 1;
    if (cp >= 0x013Au && cp <= 0x0148u && (cp & 1u) == 0u) return 1;
    if (cp >= 0x014Bu && cp <= 0x0177u && (cp & 1u) == 1u) return 1;
    if (cp >= 0x017Au && cp <= 0x017Eu && (cp & 1u) == 0u) return 1;
    if (cp >= 0x01CEu && cp <= 0x01DCu && (cp & 1u) == 0u) return 1;
    if (cp >= 0x01DFu && cp <= 0x01EFu && (cp & 1u) == 1u) return 1;
    if (cp >= 0x01F9u && cp <= 0x021Fu && (cp & 1u) == 1u) return 1;
    if (cp >= 0x0223u && cp <= 0x0233u && (cp & 1u) == 1u) return 1;
    if (cp >= 0x03ACu && cp <= 0x03CEu) return 1;
    if (cp >= 0x0430u && cp <= 0x045Fu) return 1;
    if (cp >= 0x0461u && cp <= 0x0481u && (cp & 1u) == 1u) return 1;
    if (cp >= 0x048Bu && cp <= 0x04BFu && (cp & 1u) == 1u) return 1;
    if (cp >= 0x04C2u && cp <= 0x04CEu && (cp & 1u) == 0u) return 1;
    if (cp == 0x04CFu) return 1;
    if (cp >= 0x04D1u && cp <= 0x052Fu && (cp & 1u) == 1u) return 1;
    if (cp >= 0x0561u && cp <= 0x0586u) return 1;
    if (cp >= 0x1E01u && cp <= 0x1E95u && (cp & 1u) == 1u) return 1;
    if (cp >= 0x1EA1u && cp <= 0x1EFFu && (cp & 1u) == 1u) return 1;
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return 1;
    return 0;
}

static uint32_t *decode_all_cps(const char *s, size_t *n_out) {
    *n_out = 0;
    if (!s) return NULL;
    size_t len = strlen(s);
    if (len == 0) return NULL;
    uint32_t *cps = (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!cps) return NULL;
    size_t off = 0, cnt = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        cps[cnt++] = cp;
        off += (size_t)n;
    }
    *n_out = cnt;
    return cps;
}

static uint32_t fnv1a_32(const uint8_t *bytes, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint32_t)bytes[i];
        h *= 16777619u;
    }
    return h;
}

static float para_gelu(float x) {
    return 0.5f * x * (1.0f + tasr_tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static void para_layer_norm(const float *x, size_t d, const float *w, const float *b, float *out) {
    float inv_d = 1.0f / (float)d;
    float mean = 0.0f;
    for (size_t i = 0; i < d; i++) mean += x[i];
    mean *= inv_d;
    float var = 0.0f;
    for (size_t i = 0; i < d; i++) {
        float t = x[i] - mean;
        var += t * t;
    }
    var *= inv_d;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (size_t i = 0; i < d; i++) {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

/* -------------------------------------------------------------------------
 * TPAR4 Loading (using formats/public/tinyasr_io.h)
 * ------------------------------------------------------------------------- */
static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int load_tpar_f32(const TasrTparFile *tf, const char *name, size_t expect,
                         float **out, char *err, size_t cap) {
    *out = NULL;
    const TasrTparTensor *t = tasr_tpar_find(tf, name);
    if (!t) {
        set_err(err, cap, "missing TPAR4 tensor");
        return -1;
    }
    if (t->numel != expect || expect == 0 || expect > 2000000u) {
        set_err(err, cap, "unexpected TPAR4 tensor size");
        return -1;
    }
    float *vals = (float *)malloc(expect * sizeof(float));
    if (!vals) {
        set_err(err, cap, "out of memory loading TPAR4");
        return -1;
    }
    if (t->is_q4) {
        size_t need_groups = (expect + 63u) / 64u;
        size_t need_packed = (expect + 1u) / 2u;
        if (t->data_off > tf->size ||
            t->n_packed > tf->size - t->data_off ||
            t->n_scales > tf->size - t->data_off - t->n_packed ||
            t->n_packed < need_packed ||
            (t->n_scales & 1u) != 0 ||
            t->n_scales / 2u < need_groups) {
            free(vals);
            set_err(err, cap, "truncated TPAR4 q4 tensor");
            return -1;
        }
        const uint8_t *packed = tf->base + t->data_off;
        const uint8_t *sc_bytes = packed + t->n_packed;
        size_t n_groups = t->n_scales / 2u;
        float *scales = (float *)malloc(n_groups * sizeof(float));
        if (!scales) {
            free(vals);
            set_err(err, cap, "out of memory loading TPAR4 scales");
            return -1;
        }
        for (size_t g = 0; g < n_groups; g++) {
            float v = tasr_f16_to_f32(read_u16_le(sc_bytes + 2u * g));
            if (!isfinite(v)) {
                free(scales);
                free(vals);
                set_err(err, cap, "non-finite TPAR4 scale");
                return -1;
            }
            scales[g] = v;
        }
        size_t idx = 0;
        for (size_t bi = 0; bi < t->n_packed && idx < expect; bi++) {
            uint8_t byte = packed[bi];
            int q0 = (int)(byte & 0x0Fu) - 8;
            vals[idx] = (float)q0 * scales[idx / 64u];
            idx++;
            if (idx >= expect) break;
            int q1 = (int)(byte >> 4) - 8;
            vals[idx] = (float)q1 * scales[idx / 64u];
            idx++;
        }
        free(scales);
    } else {
        size_t expect_bytes = expect * 2u;
        if (t->data_off > tf->size || t->n_bytes > tf->size - t->data_off || t->n_bytes != expect_bytes) {
            free(vals);
            set_err(err, cap, "truncated TPAR4 f16 tensor");
            return -1;
        }
        const uint8_t *raw = tf->base + t->data_off;
        for (size_t i = 0; i < expect; i++) {
            float v = tasr_f16_to_f32(read_u16_le(raw + 2u * i));
            if (!isfinite(v)) {
                free(vals);
                set_err(err, cap, "non-finite TPAR4 f16 weight");
                return -1;
            }
            vals[i] = v;
        }
    }
    *out = vals;
    return 0;
}

static int load_tpar_packed(const TasrTparFile *tf, const char *name, size_t rows, size_t cols,
                            TasrPacked *out, char *err, size_t cap) {
    float *tmp = NULL;
    if (load_tpar_f32(tf, name, rows * cols, &tmp, err, cap) != 0) return -1;
    int rc = tasr_packed_from_rows(out, tmp, rows, cols);
    free(tmp);
    if (rc != 0) {
        set_err(err, cap, "out of memory packing TPAR4 weight");
        return -1;
    }
    return 0;
}

TasrPara *tasr_para_open_bytes(const uint8_t *tpar_bytes, size_t len, char *err, size_t cap) {
    TasrTparFile tf;
    memset(&tf, 0, sizeof(tf));
    if (tasr_tpar_parse(tpar_bytes, len, &tf, err, cap) != 0) return NULL;

    if (tf.n_langs == 0 || tf.n_langs > 512u || !isfinite(tf.tau_pp) || !isfinite(tf.tau_nl)) {
        tasr_tpar_free(&tf);
        set_err(err, cap, "invalid TPAR4 header");
        return NULL;
    }

    TasrPara *p = (TasrPara *)calloc(1u, sizeof(TasrPara));
    if (!p) {
        tasr_tpar_free(&tf);
        set_err(err, cap, "out of memory");
        return NULL;
    }

    p->tau_pp = tf.tau_pp < 0.05f ? 0.05f : (tf.tau_pp > 0.95f ? 0.95f : tf.tau_pp);
    p->tau_nl = tf.tau_nl < 0.05f ? 0.05f : (tf.tau_nl > 0.95f ? 0.95f : tf.tau_nl);
    p->n_langs = tf.n_langs;
    p->langs = (char **)calloc(tf.n_langs, sizeof(char *));
    if (!p->langs) {
        set_err(err, cap, "out of memory");
        goto fail;
    }
    for (size_t i = 0; i < tf.n_langs; i++) {
        p->langs[i] = para_strdup(tf.langs[i]);
        if (!p->langs[i]) {
            set_err(err, cap, "out of memory");
            goto fail;
        }
    }

    /* Embedding kept packed in q4g64 */
    const TasrTparTensor *emb = tasr_tpar_find(&tf, "emb.weight");
    if (!emb || !emb->is_q4 || emb->numel != TPAR_NUM_BUCKETS * TPAR_EMB_DIM ||
        emb->n_packed != TPAR_NUM_BUCKETS * 32u || emb->n_scales != TPAR_NUM_BUCKETS * 2u ||
        emb->data_off > tf.size || emb->n_packed > tf.size - emb->data_off ||
        emb->n_scales > tf.size - emb->data_off - emb->n_packed) {
        set_err(err, cap, "missing or invalid TPAR4 emb.weight");
        goto fail;
    }
    p->emb_q4 = (uint8_t *)malloc(emb->n_packed);
    p->emb_sc = (float *)malloc(TPAR_NUM_BUCKETS * sizeof(float));
    if (!p->emb_q4 || !p->emb_sc) {
        set_err(err, cap, "out of memory");
        goto fail;
    }
    memcpy(p->emb_q4, tf.base + emb->data_off, emb->n_packed);
    const uint8_t *sc_bytes = tf.base + emb->data_off + emb->n_packed;
    for (size_t g = 0; g < TPAR_NUM_BUCKETS; g++) {
        float v = tasr_f16_to_f32(read_u16_le(sc_bytes + 2u * g));
        if (!isfinite(v)) {
            set_err(err, cap, "non-finite TPAR4 emb scale");
            goto fail;
        }
        p->emb_sc[g] = v;
    }

    if (load_tpar_f32(&tf, "lang_emb.weight", tf.n_langs * TPAR_LANG_EMB_DIM, &p->lang_emb, err, cap) != 0) goto fail;
    if (load_tpar_packed(&tf, "in_proj.0.weight", TPAR_D_MODEL, TPAR_IN_DIM, &p->in_w, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "in_proj.0.bias", TPAR_D_MODEL, &p->in_b, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "in_proj.1.weight", TPAR_D_MODEL, &p->in_nw, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "in_proj.1.bias", TPAR_D_MODEL, &p->in_nb, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "pos_emb.weight", TPAR_MAX_POS * TPAR_D_MODEL, &p->pos_emb, err, cap) != 0) goto fail;

    for (size_t l = 0; l < TPAR_N_LAYERS; l++) {
        char k[96];
        TparLayer *ly = &p->layers[l];
        snprintf(k, sizeof(k), "encoder.layers.%zu.self_attn.in_proj_weight", l);
        if (load_tpar_packed(&tf, k, 3u * TPAR_D_MODEL, TPAR_D_MODEL, &ly->qkv_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.self_attn.in_proj_bias", l);
        if (load_tpar_f32(&tf, k, 3u * TPAR_D_MODEL, &ly->qkv_b, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.self_attn.out_proj.weight", l);
        if (load_tpar_packed(&tf, k, TPAR_D_MODEL, TPAR_D_MODEL, &ly->out_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.self_attn.out_proj.bias", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->out_b, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.linear1.weight", l);
        if (load_tpar_packed(&tf, k, TPAR_FFN_DIM, TPAR_D_MODEL, &ly->ff1_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.linear1.bias", l);
        if (load_tpar_f32(&tf, k, TPAR_FFN_DIM, &ly->ff1_b, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.linear2.weight", l);
        if (load_tpar_packed(&tf, k, TPAR_D_MODEL, TPAR_FFN_DIM, &ly->ff2_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.linear2.bias", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->ff2_b, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.norm1.weight", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->n1_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.norm1.bias", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->n1_b, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.norm2.weight", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->n2_w, err, cap) != 0) goto fail;
        snprintf(k, sizeof(k), "encoder.layers.%zu.norm2.bias", l);
        if (load_tpar_f32(&tf, k, TPAR_D_MODEL, &ly->n2_b, err, cap) != 0) goto fail;
    }

    if (load_tpar_f32(&tf, "head.0.weight", 2u * TPAR_D_MODEL, &p->h_nw, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "head.0.bias", 2u * TPAR_D_MODEL, &p->h_nb, err, cap) != 0) goto fail;
    if (load_tpar_packed(&tf, "head.1.weight", TPAR_D_MODEL, 2u * TPAR_D_MODEL, &p->h1_w, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "head.1.bias", TPAR_D_MODEL, &p->h1_b, err, cap) != 0) goto fail;
    if (load_tpar_packed(&tf, "head.3.weight", 3u, TPAR_D_MODEL, &p->h3_w, err, cap) != 0) goto fail;
    if (load_tpar_f32(&tf, "head.3.bias", 3u, &p->h3_b, err, cap) != 0) goto fail;

    tasr_tpar_free(&tf);
    return p;

fail:
    tasr_tpar_free(&tf);
    tasr_para_free(p);
    return NULL;
}

void tasr_para_free(TasrPara *p) {
    if (!p) return;
    if (p->langs) {
        for (size_t i = 0; i < p->n_langs; i++) free(p->langs[i]);
        free(p->langs);
    }
    free(p->emb_q4);
    free(p->emb_sc);
    free(p->lang_emb);
    tasr_packed_free(&p->in_w);
    free(p->in_b);
    free(p->in_nw);
    free(p->in_nb);
    free(p->pos_emb);
    for (size_t l = 0; l < TPAR_N_LAYERS; l++) {
        TparLayer *ly = &p->layers[l];
        tasr_packed_free(&ly->qkv_w);
        free(ly->qkv_b);
        tasr_packed_free(&ly->out_w);
        free(ly->out_b);
        tasr_packed_free(&ly->ff1_w);
        free(ly->ff1_b);
        tasr_packed_free(&ly->ff2_w);
        free(ly->ff2_b);
        free(ly->n1_w);
        free(ly->n1_b);
        free(ly->n2_w);
        free(ly->n2_b);
    }
    free(p->h_nw);
    free(p->h_nb);
    tasr_packed_free(&p->h1_w);
    free(p->h1_b);
    tasr_packed_free(&p->h3_w);
    free(p->h3_b);
    free(p);
}

/* -------------------------------------------------------------------------
 * Feature Extraction: Char n-gram Bag Embedding + Lexical/Word Jaccard Sets
 * ------------------------------------------------------------------------- */
typedef struct {
    char  **items;
    size_t  n;
} StrSet;

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void strset_free(StrSet *s) {
    if (!s) return;
    for (size_t i = 0; i < s->n; i++) free(s->items[i]);
    free(s->items);
    s->items = NULL;
    s->n = 0;
}

static void strset_sort_dedup(char **arr, size_t *n, int free_dups) {
    if (*n <= 1u) return;
    qsort(arr, *n, sizeof(char *), cmp_str_ptr);
    size_t w = 1u;
    for (size_t i = 1u; i < *n; i++) {
        if (strcmp(arr[i], arr[w - 1u]) == 0) {
            if (free_dups) free(arr[i]);
        } else {
            arr[w++] = arr[i];
        }
    }
    *n = w;
}

static float jaccard_sorted(const char *const *a, size_t na, const char *const *b, size_t nb) {
    if (na == 0 || nb == 0) return 0.0f;
    size_t i = 0, j = 0, inter = 0;
    while (i < na && j < nb) {
        int c = strcmp(a[i], b[j]);
        if (c == 0) {
            inter++;
            i++;
            j++;
        } else if (c < 0) {
            i++;
        } else {
            j++;
        }
    }
    return (float)inter / (float)(na + nb - inter);
}

static void trim_lower_cps(const char *s, uint32_t **out_cps, size_t *out_n, size_t max_chars) {
    *out_cps = NULL;
    *out_n = 0;
    size_t n = 0;
    uint32_t *cps = decode_all_cps(s, &n);
    if (!cps || n == 0) {
        free(cps);
        return;
    }
    size_t lo = 0, hi = n;
    while (lo < hi && p_is_ws(cps[lo])) lo++;
    while (hi > lo && p_is_ws(cps[hi - 1u])) hi--;
    size_t m = hi - lo;
    if (max_chars > 0 && m > max_chars) m = max_chars;
    uint32_t *res = (uint32_t *)malloc((m ? m : 1u) * sizeof(uint32_t));
    if (!res) {
        free(cps);
        return;
    }
    for (size_t i = 0; i < m; i++) res[i] = p_to_lower(cps[lo + i]);
    free(cps);
    *out_cps = res;
    *out_n = m;
}

static char *encode_cps_slice(const uint32_t *cps, size_t n) {
    char *buf = (char *)malloc(n * 4u + 1u);
    if (!buf) return NULL;
    size_t off = 0;
    for (size_t i = 0; i < n; i++) {
        int k = tasr_utf8_encode(cps[i], buf + off);
        off += (size_t)k;
    }
    buf[off] = '\0';
    return buf;
}

static StrSet build_lexical_set(const char *s) {
    StrSet out = {0};
    uint32_t *cps = NULL;
    size_t len = 0;
    trim_lower_cps(s, &cps, &len, 220u);
    if (len == 0) {
        free(cps);
        return out;
    }
    int cjk = 0;
    for (size_t i = 0; i < len; i++) {
        if (p_is_cjk(cps[i])) {
            cjk = 1;
            break;
        }
    }
    size_t n = cjk ? 2u : 4u;
    if (len < n) {
        char *whole = encode_cps_slice(cps, len);
        free(cps);
        if (whole) {
            out.items = (char **)malloc(sizeof(char *));
            if (out.items) {
                out.items[0] = whole;
                out.n = 1u;
            } else {
                free(whole);
            }
        }
        return out;
    }
    size_t count = len - n + 1u;
    out.items = (char **)malloc(count * sizeof(char *));
    if (!out.items) {
        free(cps);
        return out;
    }
    size_t k = 0;
    for (size_t i = 0; i < count; i++) {
        char *g = encode_cps_slice(cps + i, n);
        if (g) out.items[k++] = g;
    }
    free(cps);
    out.n = k;
    strset_sort_dedup(out.items, &out.n, 1);
    return out;
}

static StrSet build_word_set(const char *s) {
    StrSet out = {0};
    size_t n = 0;
    uint32_t *cps = decode_all_cps(s, &n);
    if (!cps || n == 0) {
        free(cps);
        return out;
    }
    size_t cap = 16u;
    out.items = (char **)malloc(cap * sizeof(char *));
    if (!out.items) {
        free(cps);
        return out;
    }
    size_t start = 0;
    int in_word = 0;
    for (size_t i = 0; i <= n; i++) {
        uint32_t c = (i < n) ? p_to_lower(cps[i]) : 0u;
        if (i < n) cps[i] = c;
        int ok = (i < n) && (p_is_alpha(c) || p_is_digit(c) || c == '_');
        if (ok) {
            if (!in_word) {
                start = i;
                in_word = 1;
            }
        } else if (in_word) {
            size_t wlen = i - start;
            if (wlen >= 3u) {
                if (out.n == cap) {
                    size_t ncap = cap * 2u;
                    char **ni = (char **)realloc(out.items, ncap * sizeof(char *));
                    if (ni) {
                        out.items = ni;
                        cap = ncap;
                    }
                }
                if (out.n < cap) {
                    char *w = encode_cps_slice(cps + start, wlen);
                    if (w) out.items[out.n++] = w;
                }
            }
            in_word = 0;
        }
    }
    free(cps);
    strset_sort_dedup(out.items, &out.n, 1);
    return out;
}

static void accum_emb_row(const TasrPara *p, size_t bucket, float *out64) {
    float sc = p->emb_sc[bucket];
    const uint8_t *row = p->emb_q4 + bucket * 32u;
    for (size_t j = 0; j < 32u; j++) {
        uint8_t byte = row[j];
        out64[2u * j] += (float)((int)(byte & 0x0Fu) - 8) * sc;
        out64[2u * j + 1u] += (float)((int)(byte >> 4) - 8) * sc;
    }
}

static void embed_bag_cps(const TasrPara *p, const uint32_t *raw_cps, size_t raw_n, float *out64) {
    memset(out64, 0, TPAR_EMB_DIM * sizeof(float));
    /* Trim whitespace and lowercase */
    size_t lo = 0, hi = raw_n;
    while (lo < hi && p_is_ws(raw_cps[lo])) lo++;
    while (hi > lo && p_is_ws(raw_cps[hi - 1u])) hi--;
    size_t m = hi - lo;

    uint32_t *pad = (uint32_t *)malloc((m + 2u) * sizeof(uint32_t));
    if (!pad) return;
    pad[0] = ' ';
    int cjk = 0;
    for (size_t i = 0; i < m; i++) {
        uint32_t c = p_to_lower(raw_cps[lo + i]);
        pad[i + 1u] = c;
        if (p_is_cjk(c)) cjk = 1;
    }
    pad[m + 1u] = ' ';
    size_t plen = m + 2u;

    size_t n = cjk ? 2u : 3u;
    if (plen < n) {
        char buf[16];
        size_t boff = 0;
        for (size_t i = 0; i < plen && boff + 4u <= sizeof(buf); i++) {
            boff += (size_t)tasr_utf8_encode(pad[i], buf + boff);
        }
        size_t b = (size_t)(fnv1a_32((const uint8_t *)buf, boff) % TPAR_NUM_BUCKETS);
        accum_emb_row(p, b, out64);
        free(pad);
        return;
    }

    size_t count = 0;
    char buf[16];
    for (size_t i = 0; i + n <= plen; i++) {
        size_t boff = 0;
        for (size_t k = 0; k < n; k++) {
            boff += (size_t)tasr_utf8_encode(pad[i + k], buf + boff);
        }
        size_t b = (size_t)(fnv1a_32((const uint8_t *)buf, boff) % TPAR_NUM_BUCKETS);
        accum_emb_row(p, b, out64);
        count++;
    }
    free(pad);

    if (count > 0) {
        float inv = 1.0f / (float)count;
        for (size_t j = 0; j < TPAR_EMB_DIM; j++) out64[j] *= inv;
    }
}

static size_t para_lang_id(const TasrPara *p, const char *code) {
    if (!code || !code[0]) return 0;
    size_t blen = 0;
    while (code[blen] && code[blen] != '-' && code[blen] != '_') blen++;
    for (size_t i = 0; i < p->n_langs; i++) {
        if (ascii_icmp_n(p->langs[i], strlen(p->langs[i]), code, blen)) return i;
    }
    return 0;
}

static size_t count_ws_words(const uint32_t *cps, size_t n) {
    size_t cnt = 0;
    int in_w = 0;
    for (size_t i = 0; i < n; i++) {
        if (p_is_ws(cps[i])) {
            in_w = 0;
        } else if (!in_w) {
            cnt++;
            in_w = 1;
        }
    }
    return cnt;
}

static float jaccard_union_range(const StrSet *sets, size_t lo, size_t hi, const StrSet *target) {
    size_t total = 0;
    for (size_t k = lo; k < hi; k++) total += sets[k].n;
    if (total == 0 || target->n == 0) return 0.0f;
    char **u = (char **)malloc(total * sizeof(char *));
    if (!u) return 0.0f;
    size_t pos = 0;
    for (size_t k = lo; k < hi; k++) {
        if (sets[k].n > 0) {
            memcpy(u + pos, sets[k].items, sets[k].n * sizeof(char *));
            pos += sets[k].n;
        }
    }
    strset_sort_dedup(u, &pos, 0);
    float sim = jaccard_sorted((const char *const *)u, pos, (const char *const *)target->items, target->n);
    free(u);
    return sim;
}

/* -------------------------------------------------------------------------
 * Forward Pass (predict_probs)
 * ------------------------------------------------------------------------- */
static int para_predict_probs(const TasrPara *p, const TasrExec *ex,
                              const char *const *sents, size_t n, const char *lang_code,
                              float (*probs_out)[3]) {
    if (n == 0) return 0;

    size_t lid = para_lang_id(p, lang_code);
    const float *l_emb = p->lang_emb + lid * TPAR_LANG_EMB_DIM;

    StrSet *c_sets = (StrSet *)calloc(n, sizeof(StrSet));
    StrSet *w_sets = (StrSet *)calloc(n, sizeof(StrSet));
    float *feats = (float *)calloc(n * TPAR_IN_DIM, sizeof(float));
    if (!c_sets || !w_sets || !feats) {
        free(c_sets);
        free(w_sets);
        free(feats);
        return -1;
    }

    for (size_t i = 0; i < n; i++) {
        c_sets[i] = build_lexical_set(sents[i]);
        w_sets[i] = build_word_set(sents[i]);
    }

    for (size_t i = 0; i < n; i++) {
        const char *s = sents[i] ? sents[i] : "";
        size_t slen = strlen(s);
        size_t nch = 0;
        uint32_t *cps = decode_all_cps(s, &nch);

        float *feat = feats + i * TPAR_IN_DIM;
        size_t head_n = nch < 24u ? nch : 24u;
        size_t body_n = nch < 220u ? nch : 220u;
        size_t tail_off = nch > 20u ? (nch - 20u) : 0u;
        size_t tail_n = nch - tail_off;

        embed_bag_cps(p, cps, head_n, feat);
        embed_bag_cps(p, cps, body_n, feat + TPAR_EMB_DIM);
        embed_bag_cps(p, cps ? (cps + tail_off) : NULL, tail_n, feat + 2u * TPAR_EMB_DIM);

        float clen = (float)nch;
        float wlen = (float)count_ws_words(cps, nch);
        uint32_t last_ch = nch > 0 ? cps[nch - 1u] : ' ';
        uint32_t first_ch = nch > 0 ? cps[0] : ' ';
        int any_ascii_digit = 0;
        for (size_t k = 0; k < nch; k++) {
            if (cps[k] >= '0' && cps[k] <= '9') {
                any_ascii_digit = 1;
                break;
            }
        }
        int ends_ellipsis = (slen >= 3u && memcmp(s + slen - 3u, "...", 3u) == 0) || (last_ch == 0x2026u);

        float sim_prev1 = (i > 0) ? jaccard_sorted((const char *const *)c_sets[i - 1u].items, c_sets[i - 1u].n,
                                                   (const char *const *)c_sets[i].items, c_sets[i].n) : 0.0f;
        float sim_prev2 = (i >= 2u) ? jaccard_union_range(c_sets, i - 2u, i, &c_sets[i])
                                    : ((i == 1u) ? sim_prev1 : 0.0f);
        float sim_prev3 = (i > 0) ? jaccard_union_range(c_sets, i > 3u ? i - 3u : 0u, i, &c_sets[i]) : 0.0f;
        float sim_next1 = (i + 1u < n) ? jaccard_sorted((const char *const *)c_sets[i].items, c_sets[i].n,
                                                        (const char *const *)c_sets[i + 1u].items, c_sets[i + 1u].n) : 0.0f;
        float wsim_prev = (i > 0) ? jaccard_sorted((const char *const *)w_sets[i - 1u].items, w_sets[i - 1u].n,
                                                   (const char *const *)w_sets[i].items, w_sets[i].n) : 0.0f;

        float *sc = feat + 3u * TPAR_EMB_DIM;
        sc[0] = logf(1.0f + clen) / 5.0f;
        sc[1] = logf(1.0f + wlen) / 4.0f;
        sc[2] = (last_ch == '?' || last_ch == 0x061Fu || last_ch == 0xFF1Fu) ? 1.0f : 0.0f;
        sc[3] = (last_ch == '!' || last_ch == 0xFF01u) ? 1.0f : 0.0f;
        sc[4] = (last_ch == ':') ? 1.0f : 0.0f;
        sc[5] = ends_ellipsis ? 1.0f : 0.0f;
        sc[6] = any_ascii_digit ? 1.0f : 0.0f;
        sc[7] = (first_ch == '"' || first_ch == '\'' || first_ch == 0x00ABu ||
                 first_ch == 0x201Cu || first_ch == 0x2014u || first_ch == '-') ? 1.0f : 0.0f;
        sc[8] = sim_prev1;
        sc[9] = sim_prev2;
        sc[10] = sim_prev3;
        sc[11] = sim_next1;
        sc[12] = wsim_prev;
        sc[13] = 0.0f;
        sc[14] = 0.0f;

        memcpy(feat + 3u * TPAR_EMB_DIM + TPAR_N_SCALARS, l_emb, TPAR_LANG_EMB_DIM * sizeof(float));
        free(cps);
    }

    for (size_t i = 0; i < n; i++) {
        strset_free(&c_sets[i]);
        strset_free(&w_sets[i]);
    }
    free(c_sets);
    free(w_sets);

    /* Allocate transformer working buffers */
    float *lin_in = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *h = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *norm_buf = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *qkv = (float *)malloc(n * 3u * TPAR_D_MODEL * sizeof(float));
    float *attn_out = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *proj_buf = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *ff_mid = (float *)malloc(n * TPAR_FFN_DIM * sizeof(float));
    float *scores = (float *)malloc(n * sizeof(float));
    float *pairs_n = (float *)malloc(n * 2u * TPAR_D_MODEL * sizeof(float));
    float *h1 = (float *)malloc(n * TPAR_D_MODEL * sizeof(float));
    float *logits = (float *)malloc(n * 3u * sizeof(float));
    if (!lin_in || !h || !norm_buf || !qkv || !attn_out || !proj_buf ||
        !ff_mid || !scores || !pairs_n || !h1 || !logits) {
        free(feats);
        free(lin_in);
        free(h);
        free(norm_buf);
        free(qkv);
        free(attn_out);
        free(proj_buf);
        free(ff_mid);
        free(scores);
        free(pairs_n);
        free(h1);
        free(logits);
        return -1;
    }

    tasr_gemm_into(ex, feats, n, &p->in_w, p->in_b, lin_in);
    free(feats);

    for (size_t i = 0; i < n; i++) {
        float *dst = h + i * TPAR_D_MODEL;
        para_layer_norm(lin_in + i * TPAR_D_MODEL, TPAR_D_MODEL, p->in_nw, p->in_nb, dst);
        size_t pos = i < (TPAR_MAX_POS - 1u) ? i : (TPAR_MAX_POS - 1u);
        const float *pe = p->pos_emb + pos * TPAR_D_MODEL;
        for (size_t d = 0; d < TPAR_D_MODEL; d++) {
            dst[d] = para_gelu(dst[d]) + pe[d];
        }
    }
    free(lin_in);

    float inv_sqrt_hd = 1.0f / sqrtf((float)TPAR_HEAD_DIM);
    for (size_t l = 0; l < TPAR_N_LAYERS; l++) {
        const TparLayer *ly = &p->layers[l];
        for (size_t i = 0; i < n; i++) {
            para_layer_norm(h + i * TPAR_D_MODEL, TPAR_D_MODEL, ly->n1_w, ly->n1_b, norm_buf + i * TPAR_D_MODEL);
        }
        tasr_gemm_into(ex, norm_buf, n, &ly->qkv_w, ly->qkv_b, qkv);

        memset(attn_out, 0, n * TPAR_D_MODEL * sizeof(float));
        for (size_t head = 0; head < TPAR_N_HEADS; head++) {
            size_t ho = head * TPAR_HEAD_DIM;
            for (size_t i = 0; i < n; i++) {
                const float *qi = qkv + i * 3u * TPAR_D_MODEL + ho;
                float mx = -INFINITY;
                for (size_t j = 0; j < n; j++) {
                    const float *kj = qkv + j * 3u * TPAR_D_MODEL + TPAR_D_MODEL + ho;
                    float dot = 0.0f;
                    for (size_t d = 0; d < TPAR_HEAD_DIM; d++) dot += qi[d] * kj[d];
                    float sc = dot * inv_sqrt_hd;
                    scores[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (size_t j = 0; j < n; j++) {
                    float w = tasr_exp(scores[j] - mx);
                    scores[j] = w;
                    sum += w;
                }
                float inv_sum = 1.0f / sum;
                float *dst = attn_out + i * TPAR_D_MODEL + ho;
                for (size_t j = 0; j < n; j++) {
                    float w = scores[j] * inv_sum;
                    const float *vj = qkv + j * 3u * TPAR_D_MODEL + 2u * TPAR_D_MODEL + ho;
                    for (size_t d = 0; d < TPAR_HEAD_DIM; d++) dst[d] += w * vj[d];
                }
            }
        }
        tasr_gemm_into(ex, attn_out, n, &ly->out_w, ly->out_b, proj_buf);
        for (size_t k = 0; k < n * TPAR_D_MODEL; k++) h[k] += proj_buf[k];

        for (size_t i = 0; i < n; i++) {
            para_layer_norm(h + i * TPAR_D_MODEL, TPAR_D_MODEL, ly->n2_w, ly->n2_b, norm_buf + i * TPAR_D_MODEL);
        }
        tasr_gemm_into(ex, norm_buf, n, &ly->ff1_w, ly->ff1_b, ff_mid);
        for (size_t k = 0; k < n * TPAR_FFN_DIM; k++) ff_mid[k] = para_gelu(ff_mid[k]);
        tasr_gemm_into(ex, ff_mid, n, &ly->ff2_w, ly->ff2_b, proj_buf);
        for (size_t k = 0; k < n * TPAR_D_MODEL; k++) h[k] += proj_buf[k];
    }

    float pair_tmp[2u * TPAR_D_MODEL];
    for (size_t i = 0; i < n; i++) {
        size_t prev = i > 0 ? (i - 1u) : 0u;
        memcpy(pair_tmp, h + prev * TPAR_D_MODEL, TPAR_D_MODEL * sizeof(float));
        memcpy(pair_tmp + TPAR_D_MODEL, h + i * TPAR_D_MODEL, TPAR_D_MODEL * sizeof(float));
        para_layer_norm(pair_tmp, 2u * TPAR_D_MODEL, p->h_nw, p->h_nb, pairs_n + i * 2u * TPAR_D_MODEL);
    }
    tasr_gemm_into(ex, pairs_n, n, &p->h1_w, p->h1_b, h1);
    for (size_t k = 0; k < n * TPAR_D_MODEL; k++) h1[k] = para_gelu(h1[k]);
    tasr_gemm_into(ex, h1, n, &p->h3_w, p->h3_b, logits);

    for (size_t i = 0; i < n; i++) {
        const float *l = logits + i * 3u;
        float mx = l[0];
        if (l[1] > mx) mx = l[1];
        if (l[2] > mx) mx = l[2];
        float e0 = tasr_exp(l[0] - mx);
        float e1 = tasr_exp(l[1] - mx);
        float e2 = tasr_exp(l[2] - mx);
        float inv = 1.0f / (e0 + e1 + e2);
        probs_out[i][0] = e0 * inv;
        probs_out[i][1] = e1 * inv;
        probs_out[i][2] = e2 * inv;
    }

    free(h);
    free(norm_buf);
    free(qkv);
    free(attn_out);
    free(proj_buf);
    free(ff_mid);
    free(scores);
    free(pairs_n);
    free(h1);
    free(logits);
    return 0;
}

/* -------------------------------------------------------------------------
 * Sentence Splitting & Joining Helpers
 * ------------------------------------------------------------------------- */
static int starts_lowercase(const char *s) {
    if (!s) return 0;
    size_t len = strlen(s), off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        if (p_is_alpha(cp)) return p_is_lower(cp);
        off += (size_t)n;
    }
    return 0;
}

static int is_closing_wrap(uint32_t cp) {
    return cp == '"' || cp == '\'' || cp == 0x00BBu || cp == 0x201Du || cp == ')' || cp == ']';
}

static int is_sent_end(const char *s) {
    if (!s || !s[0]) return 0;
    size_t n = 0;
    uint32_t *cps = decode_all_cps(s, &n);
    if (!cps || n == 0) {
        free(cps);
        return 0;
    }
    while (n > 0 && is_closing_wrap(cps[n - 1u])) n--;
    if (n == 0) {
        free(cps);
        return 0;
    }
    if (cps[n - 1u] == 0x2026u) {
        free(cps);
        return 0;
    }
    if (n >= 3u && cps[n - 1u] == '.' && cps[n - 2u] == '.' && cps[n - 3u] == '.') {
        free(cps);
        return 0;
    }
    uint32_t c = cps[n - 1u];
    free(cps);
    return c == '.' || c == '!' || c == '?' || c == 0x3002u || c == 0xFF1Fu || c == 0xFF01u ||
           c == 0x061Fu || c == 0x0964u || c == 0x0965u || c == 0x17D4u || c == 0x17D5u ||
           c == 0x104Bu || c == 0x1362u || c == 0x0589u || c == 0x06D4u || c == 0x0F0Du;
}

typedef struct {
    TasrWord *words;
    size_t    n;
} SentPiece;

static int is_break_tok(const char *t) {
    if (!t) return 0;
    return (strcmp(t, "\n") == 0 || strcmp(t, "\n\n") == 0);
}

static int clone_word(TasrWord *dst, const TasrWord *src) {
    dst->text = para_strdup(src->text ? src->text : "");
    if (!dst->text) return -1;
    dst->start = src->start;
    dst->end = src->end;
    dst->join = src->join;
    return 0;
}

static void free_sent_pieces(SentPiece *sp, size_t n) {
    if (!sp) return;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < sp[i].n; j++) free(sp[i].words[j].text);
        free(sp[i].words);
    }
    free(sp);
}

static int split_into_sentences(const TasrWord *ws, size_t n_ws, SentPiece **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!ws || n_ws == 0) return 0;

    /* Filter out existing \n and \n\n tokens */
    const TasrWord **filt = (const TasrWord **)malloc(n_ws * sizeof(const TasrWord *));
    if (!filt) return -1;
    size_t nf = 0;
    for (size_t i = 0; i < n_ws; i++) {
        if (!is_break_tok(ws[i].text)) filt[nf++] = &ws[i];
    }
    if (nf == 0) {
        free(filt);
        return 0;
    }

    SentPiece *res = NULL;
    size_t nres = 0, cap_res = 0;
    size_t start = 0;
    for (size_t i = 0; i < nf; i++) {
        int ends = is_sent_end(filt[i]->text);
        int next_lower = (i + 1u < nf) && starts_lowercase(filt[i + 1u]->text);
        if ((ends && !next_lower) || i + 1u == nf) {
            size_t cnt = i - start + 1u;
            if (nres == cap_res) {
                size_t ncap = cap_res ? (cap_res * 2u) : 8u;
                SentPiece *nr = (SentPiece *)realloc(res, ncap * sizeof(SentPiece));
                if (!nr) {
                    free(filt);
                    free_sent_pieces(res, nres);
                    return -1;
                }
                res = nr;
                cap_res = ncap;
            }
            TasrWord *pw = (TasrWord *)calloc(cnt, sizeof(TasrWord));
            if (!pw) {
                free(filt);
                free_sent_pieces(res, nres);
                return -1;
            }
            for (size_t k = 0; k < cnt; k++) {
                if (clone_word(&pw[k], filt[start + k]) != 0) {
                    for (size_t j = 0; j < k; j++) free(pw[j].text);
                    free(pw);
                    free(filt);
                    free_sent_pieces(res, nres);
                    return -1;
                }
            }
            res[nres].words = pw;
            res[nres].n = cnt;
            nres++;
            start = i + 1u;
        }
    }
    free(filt);
    *out = res;
    *n_out = nres;
    return 0;
}

static char *join_piece_words(const TasrWord *ws, size_t n) {
    size_t total = 1u;
    for (size_t i = 0; i < n; i++) {
        if (is_break_tok(ws[i].text)) continue;
        total += (ws[i].text ? strlen(ws[i].text) : 0u) + 1u;
    }
    char *out = (char *)malloc(total);
    if (!out) return NULL;
    size_t len = 0;
    for (size_t i = 0; i < n; i++) {
        if (is_break_tok(ws[i].text)) continue;
        if (i > 0 && !ws[i].join && len > 0) out[len++] = ' ';
        const char *t = ws[i].text ? ws[i].text : "";
        size_t tl = strlen(t);
        if (tl > 0) {
            memcpy(out + len, t, tl);
            len += tl;
        }
    }
    out[len] = '\0';
    return out;
}

static int push_out_word(TasrWord **vec, size_t *cnt, size_t *cap, const TasrWord *w, int force_join) {
    if (*cnt == *cap) {
        size_t ncap = *cap ? (*cap * 2u) : 16u;
        TasrWord *nv = (TasrWord *)realloc(*vec, ncap * sizeof(TasrWord));
        if (!nv) return -1;
        *vec = nv;
        *cap = ncap;
    }
    if (clone_word(&(*vec)[*cnt], w) != 0) return -1;
    if (force_join >= 0) (*vec)[*cnt].join = force_join;
    (*cnt)++;
    return 0;
}

/* -------------------------------------------------------------------------
 * Streaming ParaState API
 * ------------------------------------------------------------------------- */
TasrParaState *tasr_para_state_new(void) {
    TasrParaState *st = (TasrParaState *)calloc(1u, sizeof(TasrParaState));
    if (st) st->prev_ended = 1;
    return st;
}

void tasr_para_state_free(TasrParaState *st) {
    if (!st) return;
    for (size_t i = 0; i < st->n_hist; i++) free(st->hist_sents[i]);
    free(st->hist_sents);
    free(st);
}

int tasr_para_reads_lookahead(const TasrParaState *st, const TasrWord *words, size_t n_words) {
    if (!st || !words || n_words == 0) return 0;
    SentPiece *sp = NULL;
    size_t n_sp = 0;
    if (split_into_sentences(words, n_words, &sp, &n_sp) != 0) return 0;

    int first = (st->n_hist == 0);
    int prev_ended = st->prev_ended;
    size_t total = st->total_chars;
    int reads = 0;

    for (size_t i = 0; i < n_sp; i++) {
        char *text = join_piece_words(sp[i].words, sp[i].n);
        if (!text || !text[0]) {
            free(text);
            continue;
        }
        int ends_here = (sp[i].n > 0) && is_sent_end(sp[i].words[sp[i].n - 1u].text);
        total += tasr_utf8_char_count(text);
        int merged = !first && (!prev_ended || starts_lowercase(text));
        first = 0;
        prev_ended = ends_here;
        free(text);
        if (merged || total < TPAR_MIN_PARA_CHARS) continue;
        reads = 1;
        break;
    }
    free_sent_pieces(sp, n_sp);
    return reads;
}

static int hist_push(TasrParaState *st, char *sent) {
    if (st->n_hist == st->cap_hist) {
        size_t ncap = st->cap_hist ? (st->cap_hist * 2u) : 64u;
        char **nh = (char **)realloc(st->hist_sents, ncap * sizeof(char *));
        if (!nh) {
            free(sent);
            return -1;
        }
        st->hist_sents = nh;
        st->cap_hist = ncap;
    }
    st->hist_sents[st->n_hist++] = sent;
    return 0;
}

int tasr_para_format_piece(const TasrPara *p, const TasrExec *ex, TasrParaState *st,
                           const char *lang_code, const TasrWord *cur, size_t n_cur,
                           const TasrWord *lookahead, size_t n_look,
                           TasrWord **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!p || !st || !cur || n_cur == 0) return 0;

    SentPiece *sent_pieces = NULL;
    size_t n_sp = 0;
    if (split_into_sentences(cur, n_cur, &sent_pieces, &n_sp) != 0) return -1;
    if (n_sp == 0) return 0;

    char **sent_texts = (char **)calloc(n_sp, sizeof(char *));
    if (!sent_texts) {
        free_sent_pieces(sent_pieces, n_sp);
        return -1;
    }
    for (size_t i = 0; i < n_sp; i++) {
        sent_texts[i] = join_piece_words(sent_pieces[i].words, sent_pieces[i].n);
        if (!sent_texts[i]) {
            for (size_t j = 0; j < i; j++) free(sent_texts[j]);
            free(sent_texts);
            free_sent_pieces(sent_pieces, n_sp);
            return -1;
        }
    }

    /* Split lookahead into non-empty sentence strings */
    SentPiece *la_pieces = NULL;
    size_t n_la_sp = 0;
    char **la_texts = NULL;
    size_t n_la_texts = 0;
    if (lookahead && n_look > 0) {
        if (split_into_sentences(lookahead, n_look, &la_pieces, &n_la_sp) == 0 && n_la_sp > 0) {
            la_texts = (char **)calloc(n_la_sp, sizeof(char *));
            if (la_texts) {
                for (size_t i = 0; i < n_la_sp; i++) {
                    char *t = join_piece_words(la_pieces[i].words, la_pieces[i].n);
                    if (t && t[0]) la_texts[n_la_texts++] = t;
                    else free(t);
                }
            }
            free_sent_pieces(la_pieces, n_la_sp);
        }
    }

    float tau_pp = p->tau_pp > TPAR_BALANCED_TAU_PP ? p->tau_pp : TPAR_BALANCED_TAU_PP;
    TasrWord *res = NULL;
    size_t n_res = 0, cap_res = 0;
    int rc = 0;

    for (size_t si = 0; si < n_sp; si++) {
        const SentPiece *sp = &sent_pieces[si];
        const char *stext = sent_texts[si];
        if (!stext[0]) {
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], -1) != 0) { rc = -1; goto done; }
            }
            continue;
        }
        int ends_here = (sp->n > 0) && is_sent_end(sp->words[sp->n - 1u].text);
        float start_t = sp->words[0].start;
        size_t sent_chars = tasr_utf8_char_count(stext);
        st->total_chars += sent_chars;

        if (st->n_hist == 0) {
            char *dup = para_strdup(stext);
            if (!dup || hist_push(st, dup) != 0) { rc = -1; goto done; }
            st->para_sents = 1u;
            st->para_chars = sent_chars;
            st->prev_ended = ends_here;
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], -1) != 0) { rc = -1; goto done; }
            }
            continue;
        }

        if (!st->prev_ended || starts_lowercase(stext)) {
            char **lastp = &st->hist_sents[st->n_hist - 1u];
            size_t llen = strlen(*lastp);
            size_t slen = strlen(stext);
            int add_sp = (!sp->words[0].join && llen > 0) ? 1 : 0;
            char *joined = (char *)realloc(*lastp, llen + (size_t)add_sp + slen + 1u);
            if (!joined) { rc = -1; goto done; }
            if (add_sp) joined[llen] = ' ';
            memcpy(joined + llen + (size_t)add_sp, stext, slen + 1u);
            *lastp = joined;
            st->para_chars += sent_chars;
            st->prev_ended = ends_here;
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], -1) != 0) { rc = -1; goto done; }
            }
            continue;
        }

        while (st->n_hist >= 44u) {
            free(st->hist_sents[0]);
            memmove(st->hist_sents, st->hist_sents + 1u, (st->n_hist - 1u) * sizeof(char *));
            st->n_hist--;
        }
        size_t cur_idx = st->n_hist;
        char *dup = para_strdup(stext);
        if (!dup || hist_push(st, dup) != 0) { rc = -1; goto done; }
        st->prev_ended = ends_here;

        if (st->total_chars < TPAR_MIN_PARA_CHARS) {
            st->para_sents++;
            st->para_chars += sent_chars;
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], -1) != 0) { rc = -1; goto done; }
            }
            continue;
        }

        const char *s_refs[TPAR_MAX_POS];
        size_t n_refs = 0;
        for (size_t k = 0; k < st->n_hist && n_refs < TPAR_MAX_POS; k++) {
            s_refs[n_refs++] = st->hist_sents[k];
        }
        for (size_t k = si + 1u; k < n_sp && n_refs < TPAR_MAX_POS; k++) {
            if (sent_texts[k][0]) s_refs[n_refs++] = sent_texts[k];
        }
        for (size_t k = 0; k < n_la_texts && n_refs < TPAR_MAX_POS; k++) {
            if (la_texts[k][0]) s_refs[n_refs++] = la_texts[k];
        }

        float probs[TPAR_MAX_POS][3];
        if (para_predict_probs(p, ex, s_refs, n_refs, lang_code, probs) != 0) {
            rc = -1;
            goto done;
        }
        float p1 = probs[cur_idx][1];
        float p2 = probs[cur_idx][2];

        uint8_t brk = 0;
        if (p1 >= p->tau_nl && p1 >= p2) brk = 1u;
        else if (p2 >= tau_pp) brk = 2u;

        if (brk == 2u && (st->para_sents < TPAR_MIN_BLOCK_SENTS || st->para_chars < TPAR_MIN_BLOCK_CHARS)) {
            brk = 0u;
        }
        if (brk == 0u && st->para_sents >= 8u && p2 >= 0.22f) {
            brk = 2u;
        }

        if (brk == 0u) {
            st->para_sents++;
            st->para_chars += sent_chars;
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], -1) != 0) { rc = -1; goto done; }
            }
        } else {
            st->para_sents = 1u;
            st->para_chars = sent_chars;
            TasrWord bw;
            bw.text = (char *)(brk == 2u ? "\n\n" : "\n");
            bw.start = start_t;
            bw.end = start_t;
            bw.join = 1;
            if (push_out_word(&res, &n_res, &cap_res, &bw, 1) != 0) { rc = -1; goto done; }
            for (size_t wi = 0; wi < sp->n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &sp->words[wi], wi == 0 ? 1 : -1) != 0) {
                    rc = -1;
                    goto done;
                }
            }
        }
    }

done:
    for (size_t i = 0; i < n_sp; i++) free(sent_texts[i]);
    free(sent_texts);
    free_sent_pieces(sent_pieces, n_sp);
    for (size_t i = 0; i < n_la_texts; i++) free(la_texts[i]);
    free(la_texts);
    if (rc != 0) {
        tasr_words_free(res, n_res);
        return -1;
    }
    *out = res;
    *n_out = n_res;
    return 0;
}

/* -------------------------------------------------------------------------
 * Full-Session Formatting (format_all)
 * ------------------------------------------------------------------------- */
int tasr_para_format_all(const TasrPara *p, const TasrExec *ex, const char *lang_code,
                         const TasrWord *words, size_t n_words,
                         TasrWord **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!p || !words || n_words == 0) return 0;

    SentPiece *non_empty = NULL;
    size_t n = 0;
    if (split_into_sentences(words, n_words, &non_empty, &n) != 0) return -1;
    if (n == 0) return 0;

    if (n == 1u) {
        *out = non_empty[0].words;
        *n_out = non_empty[0].n;
        free(non_empty);
        return 0;
    }

    char **sents = (char **)calloc(n, sizeof(char *));
    size_t *sent_chars = (size_t *)calloc(n, sizeof(size_t));
    if (!sents || !sent_chars) {
        free(sents);
        free(sent_chars);
        free_sent_pieces(non_empty, n);
        return -1;
    }
    size_t total_chars = 0;
    for (size_t i = 0; i < n; i++) {
        sents[i] = join_piece_words(non_empty[i].words, non_empty[i].n);
        if (!sents[i]) {
            for (size_t j = 0; j < i; j++) free(sents[j]);
            free(sents);
            free(sent_chars);
            free_sent_pieces(non_empty, n);
            return -1;
        }
        sent_chars[i] = tasr_utf8_char_count(sents[i]);
        total_chars += sent_chars[i];
    }

    if (total_chars < TPAR_MIN_PARA_CHARS) {
        TasrWord *flat = NULL;
        size_t n_flat = 0, cap_flat = 0;
        int rc = 0;
        for (size_t i = 0; i < n && rc == 0; i++) {
            for (size_t j = 0; j < non_empty[i].n; j++) {
                if (push_out_word(&flat, &n_flat, &cap_flat, &non_empty[i].words[j], -1) != 0) {
                    rc = -1;
                    break;
                }
            }
        }
        for (size_t i = 0; i < n; i++) free(sents[i]);
        free(sents);
        free(sent_chars);
        free_sent_pieces(non_empty, n);
        if (rc != 0) {
            tasr_words_free(flat, n_flat);
            return -1;
        }
        *out = flat;
        *n_out = n_flat;
        return 0;
    }

    float (*all_probs)[3] = (float (*)[3])malloc(n * sizeof(*all_probs));
    uint8_t *preds = (uint8_t *)calloc(n, 1u);
    if (!all_probs || !preds) {
        free(all_probs);
        free(preds);
        for (size_t i = 0; i < n; i++) free(sents[i]);
        free(sents);
        free(sent_chars);
        free_sent_pieces(non_empty, n);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        all_probs[i][0] = 1.0f;
        all_probs[i][1] = 0.0f;
        all_probs[i][2] = 0.0f;
    }

    size_t start = 0;
    while (start < n) {
        size_t end = start + 60u;
        if (end > n) end = n;
        size_t wlen = end - start;
        float win_probs[60][3];
        if (para_predict_probs(p, ex, (const char *const *)(sents + start), wlen, lang_code, win_probs) != 0) {
            free(all_probs);
            free(preds);
            for (size_t i = 0; i < n; i++) free(sents[i]);
            free(sents);
            free(sent_chars);
            free_sent_pieces(non_empty, n);
            return -1;
        }
        size_t write_from = (start == 0) ? 1u : (wlen < 4u ? wlen : 4u);
        for (size_t k = write_from; k < wlen; k++) {
            all_probs[start + k][0] = win_probs[k][0];
            all_probs[start + k][1] = win_probs[k][1];
            all_probs[start + k][2] = win_probs[k][2];
        }
        if (end >= n) break;
        start += 56u;
    }

    float tau_pp = p->tau_pp > TPAR_BALANCED_TAU_PP ? p->tau_pp : TPAR_BALANCED_TAU_PP;
    for (size_t i = 1u; i < n; i++) {
        float p1 = all_probs[i][1];
        float p2 = all_probs[i][2];
        if (p1 >= p->tau_nl && p1 >= p2) preds[i] = 1u;
        else if (p2 >= tau_pp) preds[i] = 2u;
    }

    /* Min-paragraph guard */
    size_t last_brk = 0;
    for (size_t i = 1u; i < n; i++) {
        if (preds[i] == 2u) {
            size_t pchars = 0;
            for (size_t k = last_brk; k < i; k++) pchars += sent_chars[k];
            if (i - last_brk < TPAR_MIN_BLOCK_SENTS || pchars < TPAR_MIN_BLOCK_CHARS) {
                preds[i] = 0u;
            } else {
                last_brk = i;
            }
        } else if (preds[i] == 1u) {
            last_brk = i;
        }
    }

    /* Soft max-paragraph guard */
    last_brk = 0;
    size_t i = 1u;
    while (i < n) {
        if (preds[i] != 0u) {
            last_brk = i;
            i++;
            continue;
        }
        if (i - last_brk >= 8u) {
            size_t lo = last_brk + 3u;
            size_t hi = i < (n - 1u) ? i : (n - 1u);
            size_t best_j = lo;
            for (size_t j = lo; j <= hi; j++) {
                if (all_probs[j][2] > all_probs[best_j][2]) best_j = j;
            }
            if (all_probs[best_j][2] >= 0.22f) {
                preds[best_j] = 2u;
                last_brk = best_j;
                i = best_j + 1u;
                continue;
            }
        }
        i++;
    }

    TasrWord *res = NULL;
    size_t n_res = 0, cap_res = 0;
    int rc = 0;
    for (size_t idx = 0; idx < n && rc == 0; idx++) {
        if (idx > 0 && preds[idx] != 0u) {
            float st_t = non_empty[idx].words[0].start;
            TasrWord bw;
            bw.text = (char *)(preds[idx] == 2u ? "\n\n" : "\n");
            bw.start = st_t;
            bw.end = st_t;
            bw.join = 1;
            if (push_out_word(&res, &n_res, &cap_res, &bw, 1) != 0) { rc = -1; break; }
            for (size_t wi = 0; wi < non_empty[idx].n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &non_empty[idx].words[wi], wi == 0 ? 1 : -1) != 0) {
                    rc = -1;
                    break;
                }
            }
        } else {
            for (size_t wi = 0; wi < non_empty[idx].n; wi++) {
                if (push_out_word(&res, &n_res, &cap_res, &non_empty[idx].words[wi], -1) != 0) {
                    rc = -1;
                    break;
                }
            }
        }
    }

    free(all_probs);
    free(preds);
    for (size_t k = 0; k < n; k++) free(sents[k]);
    free(sents);
    free(sent_chars);
    free_sent_pieces(non_empty, n);
    if (rc != 0) {
        tasr_words_free(res, n_res);
        return -1;
    }
    *out = res;
    *n_out = n_res;
    return 0;
}
