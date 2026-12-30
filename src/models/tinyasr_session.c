/* Native C23 port of tinyasr Models container, constant-RAM sliding-window File transcriber,
 * live 320 ms dual-pass Session, convenience PCM wrapper, and offline/online selftest.
 * Reference: tinyasr/src/lib.rs, tinyasr/src/file.rs, tinyasr/src/session.rs. */

#include "models/tinyasr_internal.h"
#include "platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SESS_SR          ((int64_t)TASR_SR)
#define SESS_FR          ((int64_t)TASR_FR)
#define SESS_CTX         (4 * SESS_SR)
#define SESS_PAUSE       8
#define SESS_PAD         6
#define SESS_REFRESH     5120
#define SESS_ONSET       5u
#define SESS_HEARD       10u
#define SESS_SURE        1.5
#define SESS_CAP         (20 * SESS_SR)
#define SESS_TAIL        12800u
#define FILE_LONG        75u
#define FILE_MAX_CTX     ((size_t)(4 * SESS_SR / SESS_FR)) /* 100 frames = 4 s */
#define PARA_MIN_CHARS   300u
#define DEFAULT_BEAM     4

/* -------------------------------------------------------------------------
 * Common Helpers
 * ------------------------------------------------------------------------- */
static void sess_set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "error");
}

static char *sess_strndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

static char *sess_strdup(const char *s) {
    return sess_strndup(s ? s : "", s ? strlen(s) : 0u);
}

static uint32_t lang_end_mark(const TasrLangInfo *lang) {
    return (lang && lang->full_stop != 0) ? lang->full_stop : (uint32_t)'.';
}

static int str_ends_with_cp(const char *s, uint32_t cp) {
    if (!s) return 0;
    char enc[4];
    int elen = tasr_utf8_encode(cp, enc);
    size_t slen = strlen(s);
    if (slen < (size_t)elen) return 0;
    return memcmp(s + slen - (size_t)elen, enc, (size_t)elen) == 0;
}

static int str_ends_with_ellipsis(const char *s) {
    if (!s) return 0;
    size_t slen = strlen(s);
    return slen >= 3u && memcmp(s + slen - 3u, "...", 3u) == 0;
}

/* session.rs::open_end */
static int sess_open_end(const char *w, const TasrLangInfo *lang) {
    if (!w) return 0;
    if (lang && lang->code && strcmp(lang->code, "km") == 0) return 0;
    if (!tasr_text_is_end(w, lang)) return 1;
    uint32_t em = lang_end_mark(lang);
    return str_ends_with_cp(w, em) && !str_ends_with_ellipsis(w);
}

/* session.rs::close */
static char *sess_close_word(const char *w, int finished, const TasrLangInfo *lang) {
    if (!w) w = "";
    uint32_t em = lang_end_mark(lang);
    char em_buf[4];
    int em_len = tasr_utf8_encode(em, em_buf);
    size_t len = strlen(w);
    while (len >= (size_t)em_len && memcmp(w + len - (size_t)em_len, em_buf, (size_t)em_len) == 0) {
        len -= (size_t)em_len;
    }
    char *stripped = sess_strndup(w, len);
    if (!stripped) return NULL;
    char *base = tasr_text_trim_trail(stripped, lang);
    free(stripped);
    if (!base) return NULL;
    if (finished) {
        tasr_text_append_codepoint(&base, em);
        return base;
    }
    size_t blen = strlen(base);
    char *out = (char *)realloc(base, blen + 4u);
    if (!out) {
        free(base);
        return NULL;
    }
    memcpy(out + blen, "...", 4u);
    return out;
}

static void compact_empty_w(TasrW *ws, size_t *n_ws) {
    size_t w = 0;
    for (size_t i = 0; i < *n_ws; i++) {
        if (!ws[i].w || ws[i].w_len == 0) {
            tasr_w_free(&ws[i]);
        } else {
            if (w != i) ws[w] = ws[i];
            w++;
        }
    }
    *n_ws = w;
}

/* session.rs::compress */
static int sess_compress(const float *fr, size_t n_frames, const uint8_t *v, size_t n_v, int64_t a,
                         float **x_out, size_t *nx_out, int64_t **map_out, size_t *nmap_out) {
    *x_out = NULL;
    *nx_out = 0;
    *map_out = NULL;
    *nmap_out = 0;

    size_t first = SIZE_MAX;
    for (size_t i = 0; i < n_frames; i++) {
        if (i < n_v && v[i] != 0) {
            first = i;
            break;
        }
    }

    size_t *keep = (size_t *)malloc((n_frames ? n_frames : 1u) * sizeof(size_t));
    if (!keep) return -1;
    size_t n_keep = 0;

    size_t i = 0;
    while (i < n_frames) {
        if (i < n_v && v[i] != 0) {
            keep[n_keep++] = i;
            i++;
            continue;
        }
        size_t j = i;
        while (j < n_frames && !(j < n_v && v[j] != 0)) j++;
        int lead = (first == SIZE_MAX || i < first);
        for (size_t k = i; k < j; k++) {
            int ok = lead ? ((j - k) <= 25u)
                          : ((j - i) <= 40u || (k - i) < 20u || (j - k) <= 20u);
            if (ok || (j == n_frames && (k - i) < 20u)) {
                keep[n_keep++] = k;
            }
        }
        i = j;
    }

    size_t xlen = n_keep * (size_t)SESS_FR + SESS_TAIL;
    float *x = (float *)calloc(xlen, sizeof(float));
    int64_t *map = (int64_t *)malloc((n_keep ? n_keep : 1u) * sizeof(int64_t));
    if (!x || !map) {
        free(keep);
        free(x);
        free(map);
        return -1;
    }
    for (size_t k = 0; k < n_keep; k++) {
        size_t src_f = keep[k];
        memcpy(x + k * (size_t)SESS_FR, fr + src_f * (size_t)SESS_FR, (size_t)SESS_FR * sizeof(float));
        map[k] = a + (int64_t)src_f;
    }
    free(keep);
    *x_out = x;
    *nx_out = xlen;
    *map_out = map;
    *nmap_out = n_keep;
    return 0;
}

/* session.rs::longest_pause */
static int sess_longest_pause(const TasrW *ws, size_t n_ws, size_t *best_out) {
    if (!ws || n_ws < 2u) return 0;
    int found = 0;
    size_t best = 0;
    double g = 0.0;
    for (size_t j = 0; j + 1u < n_ws; j++) {
        double d = ws[j + 1u].t - ws[j].te;
        if (d > g) {
            g = d;
            best = j;
            found = 1;
        }
    }
    if (found && best_out) *best_out = best;
    return found;
}

/* file.rs::cut */
static size_t file_cut_frame(const TasrW *ws, size_t j) {
    double v = (ws[j].te + ws[j + 1u].t) / 2.0 / 0.04 + 0.5;
    if (v <= 0.0) return 0u;
    return (size_t)v;
}

static float models_vad_chunk(const TasrModels *m, TasrVadState *st, const float *x512) {
    if (m->vad) return tasr_vad_chunk(m->vad, st, x512);
    return tasr_vad_energy_chunk(x512);
}

static int models_eou(const TasrModels *m, const float *turn, size_t n_turn, size_t lang_idx,
                      int *has_p_out, float *p_out) {
    *has_p_out = 0;
    *p_out = 0.0f;
    if (!tasr_core_has_head(m->asr)) return 0;
    float *enc = NULL;
    size_t te = 0;
    if (tasr_core_encode_audio(m->asr, &m->exec, turn, n_turn, lang_idx, &enc, &te) != 0) return -1;
    if (!enc || te == 0) {
        free(enc);
        return 0;
    }
    TasrToken *toks = NULL;
    size_t n_toks = 0;
    int rc = tasr_core_head_on(m->asr, &m->exec, enc, te, lang_idx, &toks, &n_toks, has_p_out, p_out);
    free(toks);
    free(enc);
    return rc;
}

static int models_full(const TasrModels *m, const float *x, size_t n_x, size_t lang_idx,
                       int beam, int serial_dec, const TasrCtxGraph *ctx,
                       TasrToken **toks_out, size_t *n_toks_out) {
    *toks_out = NULL;
    *n_toks_out = 0;
    float *enc = NULL;
    size_t te = 0;
    if (tasr_core_encode_audio(m->asr, &m->exec, x, n_x, lang_idx, &enc, &te) != 0) return -1;
    if (!enc || te == 0) {
        free(enc);
        return 0;
    }
    int rc = tasr_core_search(m->asr, &m->exec, enc, te, lang_idx, beam, serial_dec, ctx, toks_out, n_toks_out);
    free(enc);
    return rc;
}

static TasrCtxGraph *models_build_context(const TasrModels *m, size_t lang_idx,
                                          const char *title, const char *desc, const char *caption,
                                          float score) {
    const char *texts[3] = {
        title ? title : "",
        caption ? caption : "",
        desc ? desc : ""
    };
    const float weights[3] = { 2.0f, 1.3f, 1.0f };
    int any = 0;
    for (int i = 0; i < 3; i++) {
        const char *p = texts[i];
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != '\0') { any = 1; break; }
    }
    if (!any) return NULL;
    size_t n_pieces = 0, n_allowed = 0;
    char *const *pieces = tasr_core_pieces(m->asr, &n_pieces);
    const uint32_t *allowed = tasr_core_lang_ids(m->asr, lang_idx, &n_allowed);
    return tasr_ctx_from_sources(pieces, n_pieces, allowed, n_allowed, texts, weights, 3u, score);
}

/* -------------------------------------------------------------------------
 * Public Word / Event Cleanup & Join
 * ------------------------------------------------------------------------- */
void tasr_words_free(TasrWord *words, size_t n) {
    if (!words) return;
    for (size_t i = 0; i < n; i++) free(words[i].text);
    free(words);
}

void tasr_events_free(TasrEvent *ev, size_t n) {
    if (!ev) return;
    for (size_t i = 0; i < n; i++) {
        tasr_words_free(ev[i].words, ev[i].n_words);
        tasr_words_free(ev[i].tail, ev[i].n_tail);
    }
    free(ev);
}

static TasrWord *words_clone(const TasrWord *src, size_t n) {
    if (!src || n == 0) return NULL;
    TasrWord *dst = (TasrWord *)calloc(n, sizeof(TasrWord));
    if (!dst) return NULL;
    for (size_t i = 0; i < n; i++) {
        dst[i].text = sess_strdup(src[i].text ? src[i].text : "");
        if (!dst[i].text) {
            tasr_words_free(dst, i);
            return NULL;
        }
        dst[i].start = src[i].start;
        dst[i].end = src[i].end;
        dst[i].join = src[i].join;
    }
    return dst;
}

char *tasr_words_join(const TasrWord *words, size_t n) {
    if (!words || n == 0) return sess_strdup("");
    size_t total = 1u;
    for (size_t i = 0; i < n; i++) {
        total += (words[i].text ? strlen(words[i].text) : 0u) + 1u;
    }
    char *out = (char *)malloc(total);
    if (!out) return NULL;
    size_t len = 0;
    for (size_t i = 0; i < n; i++) {
        const char *t = words[i].text ? words[i].text : "";
        size_t tlen = strlen(t);
        if (tlen == 0) continue;
        if (len > 0 && !words[i].join && out[len - 1u] != '\n') {
            out[len++] = ' ';
        }
        memcpy(out + len, t, tlen);
        len += tlen;
    }
    out[len] = '\0';
    return out;
}

/* -------------------------------------------------------------------------
 * TasrModels Public API
 * ------------------------------------------------------------------------- */
TasrModels *tasr_models_open(const char *asr_path, const char *vad_path, const char *para_path,
                             TasrParallelFn par, void *par_user, int threads,
                             char *err, size_t cap) {
    if (!asr_path || !asr_path[0]) {
        sess_set_err(err, cap, "missing ASR model path");
        return NULL;
    }
    TasrModels *m = (TasrModels *)calloc(1u, sizeof(TasrModels));
    if (!m) {
        sess_set_err(err, cap, "out of memory");
        return NULL;
    }
    m->exec.par = par;
    m->exec.user = par_user;
    m->exec.threads = threads > 0 ? threads : 1;
    m->exec.serial = 0;

    TasrBlob blob;
    memset(&blob, 0, sizeof(blob));
    if (tasr_blob_open(asr_path, 4u * 1024u * 1024u, &blob, err, cap) != 0) {
        tasr_models_close(m);
        return NULL;
    }
    m->asr = tasr_core_load(blob.data, blob.size, err, cap);
    tasr_blob_close(&blob);
    if (!m->asr) {
        tasr_models_close(m);
        return NULL;
    }

    if (vad_path && vad_path[0]) {
        memset(&blob, 0, sizeof(blob));
        if (tasr_blob_open(vad_path, 4u * 1024u * 1024u, &blob, err, cap) != 0) {
            tasr_models_close(m);
            return NULL;
        }
        m->vad = tasr_vad_open_bytes(blob.data, blob.size, err, cap);
        tasr_blob_close(&blob);
        if (!m->vad) {
            tasr_models_close(m);
            return NULL;
        }
    }

    if (para_path && para_path[0]) {
        memset(&blob, 0, sizeof(blob));
        if (tasr_blob_open(para_path, 4u * 1024u * 1024u, &blob, err, cap) != 0) {
            tasr_models_close(m);
            return NULL;
        }
        m->para = tasr_para_open_bytes(blob.data, blob.size, err, cap);
        tasr_blob_close(&blob);
        if (!m->para) {
            tasr_models_close(m);
            return NULL;
        }
    }

    return m;
}

void tasr_models_close(TasrModels *m) {
    if (!m) return;
    tasr_core_free(m->asr);
    tasr_vad_free(m->vad);
    tasr_para_free(m->para);
    free(m);
}

uint32_t tasr_models_lang_count(const TasrModels *m) {
    if (!m || !m->asr) return 0u;
    return (uint32_t)tasr_core_lang_count(m->asr);
}

const char *tasr_models_lang(const TasrModels *m, uint32_t idx) {
    if (!m || !m->asr) return NULL;
    const TasrLangInfo *li = tasr_core_lang_info(m->asr, idx);
    return li ? li->code : NULL;
}

int tasr_models_has_lang(const TasrModels *m, const char *lang) {
    if (!m || !m->asr || !lang) return 0;
    return tasr_core_find_lang(m->asr, lang, NULL, 0) >= 0;
}

int tasr_models_has_vad(const TasrModels *m) {
    return (m && m->vad != NULL) ? 1 : 0;
}

int tasr_models_has_para(const TasrModels *m) {
    return (m && m->para != NULL) ? 1 : 0;
}

uint32_t tasr_models_chunk_ms(const TasrModels *m) {
    if (!m || !m->asr) return 0u;
    return (uint32_t)(tasr_core_chunk_frames(m->asr) * 20u);
}

/* -------------------------------------------------------------------------
 * TasrFile: Constant-RAM Sliding-Window Full-Context Transcriber (file.rs)
 * ------------------------------------------------------------------------- */
typedef struct {
    TasrWord *words;
    size_t    n;
} WordPiece;

struct TasrFile {
    const TasrModels *m;
    float            *audio;
    size_t            n_audio;
    size_t            cap_audio;
    uint8_t          *vf;
    size_t            n_vf;
    size_t            cap_vf;
    size_t            base_frame;
    size_t            total_samples;
    int               audio_eof;
    TasrVadState      vad;
    int               vad_in;
    size_t            vad_done;
    size_t            lang;
    int               beam;
    size_t            open0;
    size_t            ctx;
    size_t            eou_tried_to;
    int               ended;
    double            last_end;
    TasrParaState    *para;
    WordPiece        *pending;
    size_t            n_pending;
    size_t            cap_pending;
    TasrCtxGraph     *ctx_graph;
    int               eof;
};

TasrFile *tasr_file_new(const TasrModels *m, const char *lang, int beam, char *err, size_t cap) {
    if (!m || !m->asr) {
        sess_set_err(err, cap, "null models");
        return NULL;
    }
    int lang_idx = tasr_core_find_lang(m->asr, lang ? lang : "", err, cap);
    if (lang_idx < 0) return NULL;

    TasrFile *f = (TasrFile *)calloc(1u, sizeof(TasrFile));
    if (!f) {
        sess_set_err(err, cap, "out of memory");
        return NULL;
    }
    f->m = m;
    tasr_vad_state_init(&f->vad);
    f->lang = (size_t)lang_idx;
    f->beam = beam > 0 ? beam : DEFAULT_BEAM;
    f->ended = 1;
    f->para = tasr_para_state_new();
    if (!f->para) {
        free(f);
        sess_set_err(err, cap, "out of memory");
        return NULL;
    }
    return f;
}

void tasr_file_set_context(TasrFile *f, const char *title, const char *desc,
                           const char *caption, float score) {
    if (!f) return;
    tasr_ctx_free(f->ctx_graph);
    f->ctx_graph = models_build_context(f->m, f->lang, title, desc, caption, score);
}

void tasr_file_push(TasrFile *f, const float *pcm, size_t n) {
    if (!f || f->audio_eof || !pcm || n == 0) return;
    if (f->n_audio + n > f->cap_audio) {
        size_t ncap = f->cap_audio ? (f->cap_audio * 2u) : 16384u;
        while (ncap < f->n_audio + n) ncap *= 2u;
        float *na = (float *)realloc(f->audio, ncap * sizeof(float));
        if (!na) return;
        f->audio = na;
        f->cap_audio = ncap;
    }
    memcpy(f->audio + f->n_audio, pcm, n * sizeof(float));
    f->n_audio += n;
    f->total_samples += n;
}

void tasr_file_finish(TasrFile *f) {
    if (!f || f->audio_eof) return;
    f->audio_eof = 1;
    size_t rem = f->n_audio % (size_t)SESS_FR;
    if (rem != 0) {
        size_t pad = (size_t)SESS_FR - rem;
        if (f->n_audio + pad > f->cap_audio) {
            size_t ncap = f->n_audio + pad;
            float *na = (float *)realloc(f->audio, ncap * sizeof(float));
            if (!na) return;
            f->audio = na;
            f->cap_audio = ncap;
        }
        memset(f->audio + f->n_audio, 0, pad * sizeof(float));
        f->n_audio += pad;
    }
}

static size_t file_total_frames(const TasrFile *f) {
    return f->base_frame + f->n_audio / (size_t)SESS_FR;
}

static const float *file_audio_slice(const TasrFile *f, size_t f0, size_t f1, size_t *out_len) {
    size_t s = (f0 > f->base_frame ? (f0 - f->base_frame) : 0u) * (size_t)SESS_FR;
    size_t e = (f1 > f->base_frame ? (f1 - f->base_frame) : 0u) * (size_t)SESS_FR;
    if (e > f->n_audio) e = f->n_audio;
    if (s > e) s = e;
    *out_len = e - s;
    return f->audio ? (f->audio + s) : NULL;
}

static const uint8_t *file_vf_slice(const TasrFile *f, size_t f0, size_t f1, size_t *out_len) {
    size_t s = f0 > f->base_frame ? (f0 - f->base_frame) : 0u;
    size_t e = f1 > f->base_frame ? (f1 - f->base_frame) : 0u;
    if (e > f->n_vf) e = f->n_vf;
    if (s > e) s = e;
    *out_len = e - s;
    return f->vf ? (f->vf + s) : NULL;
}

static int file_vf_at(const TasrFile *f, size_t frame) {
    if (frame < f->base_frame) return 0;
    size_t idx = frame - f->base_frame;
    if (idx >= f->n_vf) return 0;
    return f->vf[idx] != 0;
}

static void file_drain_old(TasrFile *f) {
    size_t back = f->ctx > FILE_MAX_CTX ? f->ctx : FILE_MAX_CTX;
    size_t keep_a = f->open0 > back ? (f->open0 - back) : 0u;
    size_t keep_b = f->vad_done / (size_t)SESS_FR;
    size_t keep = keep_a < keep_b ? keep_a : keep_b;
    if (keep > f->base_frame) {
        size_t drop_f = keep - f->base_frame;
        if (drop_f > f->n_vf) drop_f = f->n_vf;
        size_t max_aud_f = f->n_audio / (size_t)SESS_FR;
        if (drop_f > max_aud_f) drop_f = max_aud_f;
        if (drop_f > 0) {
            size_t drop_s = drop_f * (size_t)SESS_FR;
            memmove(f->audio, f->audio + drop_s, (f->n_audio - drop_s) * sizeof(float));
            f->n_audio -= drop_s;
            memmove(f->vf, f->vf + drop_f, f->n_vf - drop_f);
            f->n_vf -= drop_f;
            f->base_frame += drop_f;
        }
    }
}

static void file_heard_to(TasrFile *f, size_t to) {
    size_t tf = file_total_frames(f);
    if (to > tf) to = tf;
    float vad_on = tasr_core_vad_on(f->m->asr);
    float vad_off = tasr_core_vad_off(f->m->asr);
    size_t base_samp = f->base_frame * (size_t)SESS_FR;

    for (size_t fr = f->base_frame + f->n_vf; fr < to; fr++) {
        size_t end = (fr + 1u) * (size_t)SESS_FR;
        while (f->vad_done + TASR_VAD_CHUNK <= end) {
            size_t off = f->vad_done > base_samp ? (f->vad_done - base_samp) : 0u;
            if (off + TASR_VAD_CHUNK > f->n_audio) break;
            float p = models_vad_chunk(f->m, &f->vad, f->audio + off);
            f->vad_in = (p > vad_on) || (f->vad_in && p > vad_off);
            f->vad_done += TASR_VAD_CHUNK;
        }
        if (f->n_vf == f->cap_vf) {
            size_t ncap = f->cap_vf ? (f->cap_vf * 2u) : 256u;
            uint8_t *nv = (uint8_t *)realloc(f->vf, ncap);
            if (!nv) break;
            f->vf = nv;
            f->cap_vf = ncap;
        }
        f->vf[f->n_vf++] = (uint8_t)(f->vad_in ? 1u : 0u);
    }
}

static int file_speech_from(TasrFile *f, size_t from, size_t *first_out) {
    const size_t STEP = 250u;
    size_t n = file_total_frames(f);
    size_t i = from;
    while (i < n) {
        file_heard_to(f, i + STEP);
        size_t end = f->base_frame + f->n_vf;
        for (size_t fr = i; fr < end; fr++) {
            if (file_vf_at(f, fr)) {
                *first_out = fr;
                return 1;
            }
        }
        if (end <= i) break;
        i = end;
    }
    return 0;
}

typedef struct {
    const uint8_t *vf;
    size_t         n_vf;
    int64_t        base;
} VfLookupCtx;

static int vf_lookup_cb(void *vctx, int64_t frame) {
    const VfLookupCtx *c = (const VfLookupCtx *)vctx;
    if (frame < c->base) return -1;
    size_t idx = (size_t)(frame - c->base);
    if (idx >= c->n_vf) return -1;
    return c->vf[idx] ? 1 : 0;
}

static int file_emit_words(TasrFile *f, const TasrW *ws, size_t n_ws, TasrWord **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (n_ws == 0) return 0;
    const TasrLangInfo *li = tasr_core_lang_info(f->m->asr, f->lang);
    TasrW *u = NULL;
    size_t nu = 0;
    if (tasr_text_units(ws, n_ws, li ? li->units : TASR_UNITS_WORD, &u, &nu) != 0) return -1;
    if (nu == 0) {
        tasr_w_vec_free(u, nu);
        return 0;
    }
    float *st = (float *)malloc(nu * sizeof(float));
    float *en = (float *)malloc(nu * sizeof(float));
    TasrWord *res = (TasrWord *)calloc(nu, sizeof(TasrWord));
    if (!st || !en || !res) {
        free(st);
        free(en);
        free(res);
        tasr_w_vec_free(u, nu);
        return -1;
    }
    VfLookupCtx vctx = { .vf = f->vf, .n_vf = f->n_vf, .base = (int64_t)f->base_frame };
    if (tasr_text_spans(u, nu, f->last_end, vf_lookup_cb, &vctx, st, en) != 0) {
        free(st);
        free(en);
        free(res);
        tasr_w_vec_free(u, nu);
        return -1;
    }
    f->last_end = (double)en[nu - 1u];
    for (size_t i = 0; i < nu; i++) {
        res[i].text = tasr_text_show_quotes(u[i].w, li);
        if (!res[i].text) {
            tasr_words_free(res, i);
            free(st);
            free(en);
            tasr_w_vec_free(u, nu);
            return -1;
        }
        res[i].start = st[i];
        res[i].end = en[i];
        res[i].join = u[i].join;
    }
    free(st);
    free(en);
    tasr_w_vec_free(u, nu);
    *out = res;
    *n_out = nu;
    return 0;
}

static int file_next_here(TasrFile *f, TasrWord **words_out, size_t *n_words_out) {
    *words_out = NULL;
    *n_words_out = 0;
    size_t n = file_total_frames(f);
    size_t tail_pad = (size_t)(SESS_SR / SESS_FR); /* 25 frames = 1 s */
    int share = tasr_core_has_head(f->m->asr);
    const TasrLangInfo *li = tasr_core_lang_info(f->m->asr, f->lang);
    size_t n_pieces = 0;
    char *const *pieces = tasr_core_pieces(f->m->asr, &n_pieces);

    for (;;) {
        size_t first = 0;
        if (!file_speech_from(f, f->open0, &first)) {
            if (!f->audio_eof && f->ctx == 0) {
                f->open0 = n;
                f->eou_tried_to = 0;
                file_drain_old(f);
            }
            return 0;
        }

        size_t cap_end = first + (size_t)(SESS_CAP / SESS_FR);
        file_heard_to(f, cap_end + 6u + tail_pad);

        size_t b = first;
        size_t quiet = 0;
        int eou = 0;
        float *pre_enc = NULL;
        size_t pre_te = 0;
        int64_t *pre_map = NULL;
        size_t pre_nmap = 0;
        int has_heard = 0;
        double heard_t = 0.0;

        while (b < n && b < cap_end && quiet < FILE_LONG) {
            quiet = file_vf_at(f, b) ? 0u : (quiet + 1u);
            b++;
            if (quiet == 6u && share) {
                if (!f->audio_eof && b + 6u + tail_pad > n) {
                    free(pre_enc);
                    free(pre_map);
                    return 0;
                }
                size_t vf_len = 0;
                size_t b6 = (b + 6u < n) ? (b + 6u) : n;
                const uint8_t *vf_ahead = file_vf_slice(f, b, b6, &vf_len);
                int all_quiet = 1;
                for (size_t k = 0; k < vf_len; k++) {
                    if (vf_ahead[k]) { all_quiet = 0; break; }
                }
                if (b > f->eou_tried_to && all_quiet) {
                    f->eou_tried_to = b;
                    int has_p = 0;
                    float p = 0.0f;
                    if (share && f->ctx == 0) {
                        size_t alen = 0, vlen = 0;
                        const float *as = file_audio_slice(f, f->open0, b, &alen);
                        const uint8_t *vs = file_vf_slice(f, f->open0, b, &vlen);
                        float *cx = NULL;
                        size_t ncx = 0;
                        int64_t *cmap = NULL;
                        size_t ncmap = 0;
                        if (sess_compress(as, alen / (size_t)SESS_FR, vs, vlen, (int64_t)f->open0,
                                          &cx, &ncx, &cmap, &ncmap) != 0) {
                            return -1;
                        }
                        /* Truncate trailing silence for EOU head */
                        size_t eou_samples = ncmap * (size_t)SESS_FR;
                        float *enc = NULL;
                        size_t te = 0;
                        if (tasr_core_encode_audio(f->m->asr, &f->m->exec, cx, eou_samples, f->lang, &enc, &te) == 0 &&
                            enc && te > 0) {
                            TasrToken *htoks = NULL;
                            size_t n_htoks = 0;
                            (void)tasr_core_head_on(f->m->asr, &f->m->exec, enc, te, f->lang,
                                                    &htoks, &n_htoks, &has_p, &p);
                            free(htoks);
                            if (has_p && p > 0.5f) {
                                pre_enc = enc;
                                pre_te = te;
                                pre_map = cmap;
                                pre_nmap = ncmap;
                                has_heard = 1;
                                heard_t = (double)((int64_t)b * SESS_FR) / (double)SESS_SR;
                                enc = NULL;
                                cmap = NULL;
                            }
                        }
                        free(cx);
                        free(enc);
                        free(cmap);
                    } else {
                        size_t from = b > 750u ? (b - 750u) : 0u;
                        if (from < f->open0) from = f->open0;
                        size_t alen = 0;
                        const float *as = file_audio_slice(f, from, b, &alen);
                        (void)models_eou(f->m, as, alen, f->lang, &has_p, &p);
                    }
                    if (has_p && p > 0.5f) {
                        b = b6;
                        eou = 1;
                        break;
                    }
                }
            }
        }

        int end = eou || quiet >= FILE_LONG;
        if (!f->audio_eof) {
            if ((!end && b < cap_end) || b + tail_pad > n) {
                free(pre_enc);
                free(pre_map);
                return 0;
            }
        }

        int full = !end && b >= cap_end && (b < n || !f->audio_eof);
        int last = !end && f->audio_eof && b >= n;
        size_t a = f->open0 > f->ctx ? (f->open0 - f->ctx) : 0u;
        if (a < f->base_frame) a = f->base_frame;

        TasrToken *tk = NULL;
        size_t n_tk = 0;
        int64_t *map = NULL;
        size_t n_map = 0;
        int dec_rc = 0;

        if (pre_enc) {
            dec_rc = tasr_core_search(f->m->asr, &f->m->exec, pre_enc, pre_te, f->lang,
                                      f->beam, 0, f->ctx_graph, &tk, &n_tk);
            free(pre_enc);
            map = pre_map;
            n_map = pre_nmap;
        } else {
            size_t alen = 0, vlen = 0;
            const float *as = file_audio_slice(f, a, b, &alen);
            const uint8_t *vs = file_vf_slice(f, a, b, &vlen);
            float *cx = NULL;
            size_t ncx = 0;
            if (sess_compress(as, alen / (size_t)SESS_FR, vs, vlen, (int64_t)a,
                              &cx, &ncx, &map, &n_map) != 0) {
                return -1;
            }
            dec_rc = models_full(f->m, cx, ncx, f->lang, f->beam, 0, f->ctx_graph, &tk, &n_tk);
            free(cx);
        }
        if (dec_rc != 0) {
            free(tk);
            free(map);
            return -1;
        }

        if (n_map == 0) {
            free(tk);
            tk = NULL;
            n_tk = 0;
        } else {
            for (size_t i = 0; i < n_tk; i++) {
                size_t idx = tk[i].frame < n_map ? tk[i].frame : (n_map - 1u);
                tk[i].frame = (uint32_t)map[idx];
            }
        }
        free(map);

        TasrW *all_ws = NULL;
        size_t n_all = 0;
        if (tasr_text_words(pieces, n_pieces, tk, n_tk, 0.0, &all_ws, &n_all) != 0) {
            free(tk);
            return -1;
        }
        free(tk);

        double o0 = (double)((int64_t)f->open0 * SESS_FR) / (double)SESS_SR - 0.02;
        size_t n_ws = 0;
        for (size_t i = 0; i < n_all; i++) {
            if (all_ws[i].t >= o0) {
                if (n_ws != i) all_ws[n_ws] = all_ws[i];
                n_ws++;
            } else {
                tasr_w_free(&all_ws[i]);
            }
        }
        TasrW *ws = all_ws;
        if (has_heard && n_ws > 0) {
            tasr_text_heard_until(&ws[n_ws - 1u], heard_t);
        }

        size_t keep = n_ws;
        size_t next = b;
        size_t next_ctx = 0;

        if (!full || n_ws < 2u) {
            if (end) {
                if (n_ws > 0 && !tasr_text_is_end(ws[n_ws - 1u].w, li)) {
                    char *tr = tasr_text_trim_trail(ws[n_ws - 1u].w, li);
                    if (tr) {
                        tasr_text_append_codepoint(&tr, lang_end_mark(li));
                        free(ws[n_ws - 1u].w);
                        ws[n_ws - 1u].w = tr;
                        ws[n_ws - 1u].w_len = strlen(tr);
                    }
                }
            } else if (last && n_ws > 0 && sess_open_end(ws[n_ws - 1u].w, li)) {
                size_t from = b > 750u ? (b - 750u) : 0u;
                if (from < f->open0) from = f->open0;
                size_t alen = 0;
                const float *as = file_audio_slice(f, from, b, &alen);
                size_t q_clamped = quiet < (size_t)SESS_PAD ? quiet : (size_t)SESS_PAD;
                size_t pad_s = ((size_t)SESS_PAD - q_clamped) * (size_t)SESS_FR;
                float *turn = (float *)calloc(alen + pad_s ? (alen + pad_s) : 1u, sizeof(float));
                if (turn) {
                    if (alen > 0) memcpy(turn, as, alen * sizeof(float));
                    int has_p = 0;
                    float p = 0.0f;
                    if (models_eou(f->m, turn, alen + pad_s, f->lang, &has_p, &p) == 0 && has_p) {
                        char *cl = sess_close_word(ws[n_ws - 1u].w, p > 0.5f, li);
                        if (cl) {
                            free(ws[n_ws - 1u].w);
                            ws[n_ws - 1u].w = cl;
                            ws[n_ws - 1u].w_len = strlen(cl);
                        }
                    }
                    free(turn);
                }
            }
            keep = n_ws;
            next = b;
            next_ctx = 0;
        } else {
            size_t found_j = SIZE_MAX;
            for (size_t j = n_ws - 1u; j > 0; j--) {
                if (tasr_text_is_end(ws[j - 1u].w, li)) {
                    found_j = j - 1u;
                    break;
                }
            }
            if (found_j != SIZE_MAX) {
                keep = found_j + 1u;
                next = file_cut_frame(ws, found_j);
                next_ctx = (size_t)(SESS_SR / SESS_FR);
            } else {
                size_t lp_j = n_ws - 2u;
                (void)sess_longest_pause(ws, n_ws, &lp_j);
                keep = lp_j + 1u;
                next = file_cut_frame(ws, lp_j);
                next_ctx = (size_t)(4 * SESS_SR / SESS_FR);
            }
        }

        if (next < f->open0 + 1u) next = f->open0 + 1u;
        for (size_t i = keep; i < n_ws; i++) tasr_w_free(&ws[i]);
        n_ws = keep;

        if (n_ws == 0) {
            free(ws);
            f->open0 = next;
            f->ctx = next_ctx;
            f->eou_tried_to = 0;
            file_drain_old(f);
            continue;
        }

        int ended = tasr_text_is_end(ws[n_ws - 1u].w, li);
        if (f->ended) {
            char *cw = tasr_text_cap(ws[0].w);
            if (cw) {
                free(ws[0].w);
                ws[0].w = cw;
                ws[0].w_len = strlen(cw);
            }
        }
        tasr_text_balance_quotes(ws, n_ws);
        compact_empty_w(ws, &n_ws);

        int erc = file_emit_words(f, ws, n_ws, words_out, n_words_out);
        tasr_w_vec_free(ws, n_ws);
        if (erc != 0) return -1;

        f->open0 = next;
        f->ctx = next_ctx;
        f->eou_tried_to = 0;
        file_drain_old(f);
        f->ended = ended;
        return 1;
    }
}

static int file_push_pending(TasrFile *f, TasrWord *w, size_t n) {
    if (f->n_pending == f->cap_pending) {
        size_t ncap = f->cap_pending ? (f->cap_pending * 2u) : 8u;
        WordPiece *np = (WordPiece *)realloc(f->pending, ncap * sizeof(WordPiece));
        if (!np) return -1;
        f->pending = np;
        f->cap_pending = ncap;
    }
    f->pending[f->n_pending].words = w;
    f->pending[f->n_pending].n = n;
    f->n_pending++;
    return 0;
}

int tasr_file_next(TasrFile *f, TasrWord **words_out, size_t *n_words_out) {
    if (!f || !words_out || !n_words_out) return -1;
    *words_out = NULL;
    *n_words_out = 0;

    if (f->m->para) {
        if (f->n_pending == 0 && !f->eof) {
            TasrWord *w = NULL;
            size_t nw = 0;
            int rc = file_next_here(f, &w, &nw);
            if (rc < 0) return -1;
            if (rc == 1) {
                if (file_push_pending(f, w, nw) != 0) {
                    tasr_words_free(w, nw);
                    return -1;
                }
            } else {
                if (f->audio_eof) f->eof = 1;
                else return 0;
            }
        }
        int ready = (f->n_pending > 0) &&
                    !tasr_para_reads_lookahead(f->para, f->pending[0].words, f->pending[0].n);
        while (!ready && !f->eof && f->n_pending < 5u) {
            TasrWord *w = NULL;
            size_t nw = 0;
            int rc = file_next_here(f, &w, &nw);
            if (rc < 0) return -1;
            if (rc == 1) {
                if (file_push_pending(f, w, nw) != 0) {
                    tasr_words_free(w, nw);
                    return -1;
                }
            } else {
                if (f->audio_eof) f->eof = 1;
                else return 0;
            }
        }
        if (f->n_pending == 0) return 0;

        WordPiece cur = f->pending[0];
        memmove(f->pending, f->pending + 1u, (f->n_pending - 1u) * sizeof(WordPiece));
        f->n_pending--;

        /* Concatenate lookahead words */
        size_t n_la = 0;
        for (size_t i = 0; i < f->n_pending; i++) n_la += f->pending[i].n;
        TasrWord *la = NULL;
        if (n_la > 0) {
            la = (TasrWord *)malloc(n_la * sizeof(TasrWord));
            if (!la) {
                tasr_words_free(cur.words, cur.n);
                return -1;
            }
            size_t off = 0;
            for (size_t i = 0; i < f->n_pending; i++) {
                memcpy(la + off, f->pending[i].words, f->pending[i].n * sizeof(TasrWord));
                off += f->pending[i].n;
            }
        }

        const TasrLangInfo *li = tasr_core_lang_info(f->m->asr, f->lang);
        int frc = tasr_para_format_piece(f->m->para, &f->m->exec, f->para,
                                         li ? li->code : "", cur.words, cur.n,
                                         la, n_la, words_out, n_words_out);
        free(la);
        tasr_words_free(cur.words, cur.n);
        return frc == 0 ? 1 : -1;
    }

    return file_next_here(f, words_out, n_words_out);
}

float tasr_file_position(const TasrFile *f) {
    if (!f) return -1.0f;
    return (float)((double)((int64_t)f->open0 * SESS_FR) / (double)SESS_SR);
}

float tasr_file_progress(const TasrFile *f) {
    if (!f) return -1.0f;
    size_t padded = ((f->total_samples + (size_t)SESS_FR - 1u) / (size_t)SESS_FR) * (size_t)SESS_FR;
    float dur = (float)((double)padded / (double)SESS_SR);
    if (dur <= 0.0f) return 1.0f;
    float p = tasr_file_position(f) / dur;
    return p > 1.0f ? 1.0f : p;
}

void tasr_file_free(TasrFile *f) {
    if (!f) return;
    free(f->audio);
    free(f->vf);
    tasr_para_state_free(f->para);
    for (size_t i = 0; i < f->n_pending; i++) {
        tasr_words_free(f->pending[i].words, f->pending[i].n);
    }
    free(f->pending);
    tasr_ctx_free(f->ctx_graph);
    free(f);
}

/* -------------------------------------------------------------------------
 * TasrSession: Live 320 ms Dual-Pass Streaming Session (session.rs)
 * ------------------------------------------------------------------------- */
typedef struct {
    double te;
    char  *word;
} TimeWord;

static void timeword_vec_free(TimeWord *v, size_t n) {
    if (!v) return;
    for (size_t i = 0; i < n; i++) free(v[i].word);
    free(v);
}

struct TasrSession {
    const TasrModels *m;
    int               beam;
    int               low_cpu;
    double            t_start;
    size_t            lang;
    TasrCoreStream   *stream;

    TasrToken        *stoks;
    size_t            n_stoks;
    size_t            cap_stoks;

    float            *pending;
    size_t            n_pending;
    size_t            cap_pending;

    float            *aud;
    size_t            n_aud;
    size_t            cap_aud;

    uint8_t          *vf;
    size_t            n_vf;
    size_t            cap_vf;

    double            last_end;
    int64_t           aud0;
    int64_t           pos;
    int64_t           open0;

    TasrW            *open;
    size_t            n_open;
    TasrW            *sure;
    size_t            n_sure;

    size_t            heard;
    int64_t           full_at;
    int               full_dirty;
    int64_t           quiet;

    float            *vbuf;
    size_t            n_vbuf;
    size_t            cap_vbuf;
    TasrVadState      vst;
    int               v_on;
    int               spoke;
    int               eou;
    int64_t           turn0;
    double            gap;
    int64_t           ctx_len;
    int               ended;
    size_t            ntok;
    int64_t           dec_len;

    char             *last_shown;
    size_t            last_shown_len;
    int               finished;

    TasrEvent        *ev;
    size_t            n_ev;
    size_t            cap_ev;

    int               unfinished;
    int               skip_stream;
    double            stream_secs;
    int64_t           stream_aud;

    TimeWord         *open_ends;
    size_t            n_open_ends;
    TimeWord         *prev_ends;
    size_t            n_prev_ends;
    TimeWord         *last_frozen;
    size_t            n_last_frozen;

    TasrWord         *committed;
    size_t            n_committed;
    size_t            cap_committed;
    size_t            n_committed_pieces;

    TasrCtxGraph     *ctx_graph;
};

static double sess_now(const TasrSession *s) {
    return now_sec() - s->t_start;
}

static int sess_push_event(TasrSession *s, TasrEvent e) {
    if (s->n_ev == s->cap_ev) {
        size_t ncap = s->cap_ev ? (s->cap_ev * 2u) : 8u;
        TasrEvent *ne = (TasrEvent *)realloc(s->ev, ncap * sizeof(TasrEvent));
        if (!ne) {
            tasr_words_free(e.words, e.n_words);
            tasr_words_free(e.tail, e.n_tail);
            return -1;
        }
        s->ev = ne;
        s->cap_ev = ncap;
    }
    s->ev[s->n_ev++] = e;
    return 0;
}

static int sess_out_words(const TasrSession *s, const TasrW *ws, size_t n_ws,
                          int cap_first_if_ended, double from,
                          TasrWord **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!ws || n_ws == 0) return 0;

    TasrW *tmp = tasr_w_clone_vec(ws, n_ws);
    if (!tmp) return -1;
    if (cap_first_if_ended && s->ended) {
        char *cw = tasr_text_cap(tmp[0].w);
        if (cw) {
            free(tmp[0].w);
            tmp[0].w = cw;
            tmp[0].w_len = strlen(cw);
        }
    }

    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    TasrW *u = NULL;
    size_t nu = 0;
    int urc = tasr_text_units(tmp, n_ws, li ? li->units : TASR_UNITS_WORD, &u, &nu);
    tasr_w_vec_free(tmp, n_ws);
    if (urc != 0) return -1;
    if (nu == 0) {
        tasr_w_vec_free(u, nu);
        return 0;
    }

    float *st = (float *)malloc(nu * sizeof(float));
    float *en = (float *)malloc(nu * sizeof(float));
    TasrWord *res = (TasrWord *)calloc(nu, sizeof(TasrWord));
    if (!st || !en || !res) {
        free(st);
        free(en);
        free(res);
        tasr_w_vec_free(u, nu);
        return -1;
    }
    VfLookupCtx vctx = { .vf = s->vf, .n_vf = s->n_vf, .base = s->aud0 / SESS_FR };
    if (tasr_text_spans(u, nu, from, vf_lookup_cb, &vctx, st, en) != 0) {
        free(st);
        free(en);
        free(res);
        tasr_w_vec_free(u, nu);
        return -1;
    }
    for (size_t i = 0; i < nu; i++) {
        res[i].text = tasr_text_show_quotes(u[i].w, li);
        if (!res[i].text) {
            tasr_words_free(res, i);
            free(st);
            free(en);
            tasr_w_vec_free(u, nu);
            return -1;
        }
        res[i].start = st[i];
        res[i].end = en[i];
        res[i].join = u[i].join;
    }
    free(st);
    free(en);
    tasr_w_vec_free(u, nu);
    *out = res;
    *n_out = nu;
    return 0;
}

static void sess_frames(const TasrSession *s, int64_t a, int64_t b,
                        const float **fr_out, size_t *n_fr_out,
                        const uint8_t **vf_out, size_t *n_vf_out) {
    int64_t f0 = s->aud0 / SESS_FR;
    size_t na = s->n_aud / (size_t)SESS_FR;
    size_t nv = s->n_vf;
    size_t i = a > f0 ? (size_t)(a - f0) : 0u;
    size_t j = b > f0 ? (size_t)(b - f0) : 0u;
    if (i > na) i = na;
    if (j > na) j = na;
    if (j < i) j = i;
    *fr_out = s->aud ? (s->aud + i * (size_t)SESS_FR) : NULL;
    *n_fr_out = j - i;
    size_t vi = i < nv ? i : nv;
    size_t vj = j < nv ? j : nv;
    *vf_out = s->vf ? (s->vf + vi) : NULL;
    *n_vf_out = vj >= vi ? (vj - vi) : 0u;
}

static const float *sess_audio_slice(const TasrSession *s, int64_t a, int64_t b, size_t *out_len) {
    int64_t lo = a - s->aud0;
    if (lo < 0) lo = 0;
    if ((size_t)lo > s->n_aud) lo = (int64_t)s->n_aud;
    int64_t hi = b - s->aud0;
    if (hi < lo) hi = lo;
    if ((size_t)hi > s->n_aud) hi = (int64_t)s->n_aud;
    *out_len = (size_t)(hi - lo);
    return s->aud ? (s->aud + lo) : NULL;
}

static void sess_trim(TasrSession *s) {
    int64_t keep = s->open0 - SESS_CTX;
    if (keep < 0) keep = 0;
    int64_t kf = (keep - s->aud0) / SESS_FR;
    if (kf < 0) kf = 0;
    size_t k = (size_t)kf;
    size_t max_f = s->n_aud / (size_t)SESS_FR;
    if (k > max_f) k = max_f;
    if (k > 0) {
        size_t ks = k * (size_t)SESS_FR;
        memmove(s->aud, s->aud + ks, (s->n_aud - ks) * sizeof(float));
        s->n_aud -= ks;
        size_t kv = k < s->n_vf ? k : s->n_vf;
        if (kv > 0) {
            memmove(s->vf, s->vf + kv, s->n_vf - kv);
            s->n_vf -= kv;
        }
        s->aud0 += (int64_t)k * SESS_FR;
    }

    size_t n_pieces = 0;
    char *const *pieces = tasr_core_pieces(s->m->asr, &n_pieces);
    size_t first_i = SIZE_MAX;
    for (size_t i = 0; i < s->n_stoks; i++) {
        if ((int64_t)s->stoks[i].frame * SESS_FR >= keep) {
            first_i = i;
            break;
        }
    }
    if (first_i != SIZE_MAX && first_i > 0) {
        size_t cut_j = 0;
        for (size_t j = first_i; j >= 1u; j--) {
            uint32_t id = s->stoks[j].id;
            if (id < n_pieces && pieces[id]) {
                const uint8_t *u = (const uint8_t *)pieces[id];
                if (u[0] == 0xE2u && u[1] == 0x96u && u[2] == 0x81u) {
                    cut_j = j;
                    break;
                }
            }
        }
        if (cut_j > 0) {
            memmove(s->stoks, s->stoks + cut_j, (s->n_stoks - cut_j) * sizeof(TasrToken));
            s->n_stoks -= cut_j;
            s->ntok = s->ntok > cut_j ? (s->ntok - cut_j) : 0u;
        }
    }
}

static void sess_freeze(TasrSession *s, size_t n, int64_t cut, int64_t ctx) {
    if (n == 0 || n > s->n_open) return;
    TasrW *ws = tasr_w_clone_vec(s->open, n);
    if (!ws) return;
    size_t n_ws = n;
    if (s->ended) {
        char *cw = tasr_text_cap(ws[0].w);
        if (cw) {
            free(ws[0].w);
            ws[0].w = cw;
            ws[0].w_len = strlen(cw);
        }
    }
    tasr_text_balance_quotes(ws, n_ws);
    compact_empty_w(ws, &n_ws);

    TasrWord *words = NULL;
    size_t n_words = 0;
    if (sess_out_words(s, ws, n_ws, 0, s->last_end, &words, &n_words) == 0) {
        if (n_words > 0) s->last_end = (double)words[n_words - 1u].end;
        if (s->m->para && n_words > 0) {
            if (s->n_committed + n_words > s->cap_committed) {
                size_t ncap = s->cap_committed ? (s->cap_committed * 2u) : 64u;
                while (ncap < s->n_committed + n_words) ncap *= 2u;
                TasrWord *nc = (TasrWord *)realloc(s->committed, ncap * sizeof(TasrWord));
                if (nc) {
                    s->committed = nc;
                    s->cap_committed = ncap;
                }
            }
            if (s->n_committed + n_words <= s->cap_committed) {
                TasrWord *cp = words_clone(words, n_words);
                if (cp) {
                    memcpy(s->committed + s->n_committed, cp, n_words * sizeof(TasrWord));
                    s->n_committed += n_words;
                    free(cp);
                }
            }
            s->n_committed_pieces++;
        }
        TasrEvent ev = {0};
        ev.type = TASR_EV_COMMIT;
        ev.words = words;
        ev.n_words = n_words;
        (void)sess_push_event(s, ev);
    }
    tasr_w_vec_free(ws, n_ws);

    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    s->ended = tasr_text_is_end(s->open[n - 1u].w, li);

    size_t start = n > 3u ? (n - 3u) : 0u;
    size_t lf_n = n - start;
    timeword_vec_free(s->last_frozen, s->n_last_frozen);
    s->last_frozen = (TimeWord *)calloc(lf_n, sizeof(TimeWord));
    s->n_last_frozen = 0;
    if (s->last_frozen) {
        for (size_t i = 0; i < lf_n; i++) {
            s->last_frozen[i].te = s->open[start + i].te;
            s->last_frozen[i].word = tasr_text_norm(s->open[start + i].w);
            s->n_last_frozen++;
        }
    }

    int64_t b = (int64_t)llround((double)cut / (double)SESS_FR) * SESS_FR;
    for (size_t i = 0; i < n; i++) tasr_w_free(&s->open[i]);
    if (n < s->n_open) {
        memmove(s->open, s->open + n, (s->n_open - n) * sizeof(TasrW));
    }
    s->n_open -= n;
    if (s->n_open == 0) {
        free(s->open);
        s->open = NULL;
    }
    s->open0 = b;
    s->ctx_len = ctx;
    sess_trim(s);
}

static void sess_commit(TasrSession *s, int all) {
    if (all) {
        sess_freeze(s, s->n_open, s->pos, 0);
        return;
    }
    if (s->n_open < 2u) return;
    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);

    size_t found_j = SIZE_MAX;
    for (size_t j = s->n_open - 1u; j > 0; j--) {
        if (tasr_text_is_end(s->open[j - 1u].w, li)) {
            found_j = j - 1u;
            break;
        }
    }
    if (found_j != SIZE_MAX) {
        double heard = (double)s->full_at / (double)SESS_SR - s->open[found_j].te;
        if (heard < SESS_SURE) return;
        char *nw = tasr_text_norm(s->open[found_j].w);
        int matched = 0;
        if (nw) {
            for (size_t k = 0; k < s->n_prev_ends; k++) {
                if (fabs(s->prev_ends[k].te - s->open[found_j].te) < 0.12 &&
                    s->prev_ends[k].word && strcmp(s->prev_ends[k].word, nw) == 0) {
                    matched = 1;
                    break;
                }
            }
            free(nw);
        }
        if (!matched) return;
        int64_t cut = (int64_t)llround(((s->open[found_j].te + s->open[found_j + 1u].t) / 2.0) * (double)SESS_SR);
        sess_freeze(s, found_j + 1u, cut, SESS_SR);
        return;
    }

    if (s->dec_len > SESS_CAP && s->n_open > 1u) {
        size_t j = 0;
        if (sess_longest_pause(s->open, s->n_open, &j)) {
            int64_t cut = (int64_t)llround(((s->open[j].te + s->open[j + 1u].t) / 2.0) * (double)SESS_SR);
            sess_freeze(s, j + 1u, cut, SESS_CTX);
        }
    }
}

static int w_near_list(const TasrW *w, const TasrW *list, size_t n_list) {
    char *nw = tasr_text_norm(w->w);
    if (!nw) return 0;
    int found = 0;
    for (size_t i = 0; i < n_list; i++) {
        if (fabs(list[i].te - w->te) < 0.5) {
            char *no = tasr_text_norm(list[i].w);
            if (no && strcmp(no, nw) == 0) {
                free(no);
                found = 1;
                break;
            }
            free(no);
        }
    }
    free(nw);
    return found;
}

static void sess_redecode(TasrSession *s, int final_pass) {
    int64_t a_s = s->open0 - s->ctx_len;
    if (a_s < s->aud0) a_s = s->aud0;
    int64_t a = a_s / SESS_FR;
    int64_t b = s->pos / SESS_FR;
    if (b * SESS_FR - s->open0 < SESS_SR / 5) return;

    const float *fr = NULL;
    size_t n_fr = 0;
    const uint8_t *vf = NULL;
    size_t n_vf = 0;
    sess_frames(s, a, b, &fr, &n_fr, &vf, &n_vf);

    float *x = NULL;
    size_t nx = 0;
    int64_t *map = NULL;
    size_t nmap = 0;
    if (sess_compress(fr, n_fr, vf, n_vf, a, &x, &nx, &map, &nmap) != 0) return;

    s->dec_len = (int64_t)nmap * SESS_FR;
    if (nmap == 0) {
        free(x);
        free(map);
        return;
    }

    double t0 = sess_now(s);
    int beam = (s->low_cpu && !final_pass) ? 1 : s->beam;
    TasrToken *tk = NULL;
    size_t n_tk = 0;
    int drc = models_full(s->m, x, nx, s->lang, beam, 1, s->ctx_graph, &tk, &n_tk);
    double secs = sess_now(s) - t0;
    if (secs < 0.0) secs = 0.0;

    if (!s->skip_stream && nx >= (size_t)SESS_SR) {
        double rtf = secs / ((double)nx / (double)SESS_SR);
        if (rtf > 0.45) {
            s->skip_stream = 1;
            s->n_stoks = 0;
        }
    }
    free(x);

    double mult = s->skip_stream ? 1.5 : (s->low_cpu ? 3.0 : 2.0);
    s->gap = mult * secs * (double)SESS_SR;

    if (drc != 0) {
        free(tk);
        free(map);
        return;
    }
    for (size_t i = 0; i < n_tk; i++) {
        size_t idx = tk[i].frame < nmap ? tk[i].frame : (nmap - 1u);
        tk[i].frame = (uint32_t)map[idx];
    }
    free(map);

    size_t n_pieces = 0;
    char *const *pieces = tasr_core_pieces(s->m->asr, &n_pieces);
    TasrW *all = NULL;
    size_t n_all = 0;
    if (tasr_text_words(pieces, n_pieces, tk, n_tk, 0.0, &all, &n_all) != 0) {
        free(tk);
        return;
    }
    free(tk);

    TasrW *prev = s->open;
    size_t n_prev = s->n_open;
    s->open = NULL;
    s->n_open = 0;

    double o0 = (double)s->open0 / (double)SESS_SR - 0.02;
    size_t n_open = 0;
    for (size_t i = 0; i < n_all; i++) {
        if (all[i].t >= o0) {
            if (n_open != i) all[n_open] = all[i];
            n_open++;
        } else {
            tasr_w_free(&all[i]);
        }
    }
    TasrW *open = all;
    int wrote = (n_open > 0);

    if (n_open < n_prev) {
        double t1 = (n_open > 0) ? (open[0].t - 0.1) : HUGE_VAL;
        TasrW *keep = (TasrW *)calloc(n_prev + n_open, sizeof(TasrW));
        if (keep) {
            size_t nk = 0;
            for (size_t i = 0; i < n_prev; i++) {
                if (prev[i].te < t1 &&
                    (w_near_list(&prev[i], s->sure, s->n_sure) || (n_open == 0 && s->heard >= SESS_HEARD))) {
                    TasrW *cl = tasr_w_clone_vec(&prev[i], 1u);
                    if (cl) {
                        keep[nk++] = cl[0];
                        free(cl);
                    }
                }
            }
            for (size_t i = 0; i < n_open; i++) keep[nk++] = open[i];
            free(open);
            open = keep;
            n_open = nk;
        }
    }

    if (wrote) {
        size_t voiced_cnt = 0;
        for (size_t i = 0; i < n_vf; i++) {
            if (vf[i]) voiced_cnt++;
        }
        s->heard = voiced_cnt;
    }

    /* Update sure */
    TasrW *new_sure = n_open ? (TasrW *)calloc(n_open, sizeof(TasrW)) : NULL;
    size_t n_new_sure = 0;
    if (new_sure) {
        for (size_t i = 0; i < n_open; i++) {
            if (w_near_list(&open[i], prev, n_prev)) {
                TasrW *cl = tasr_w_clone_vec(&open[i], 1u);
                if (cl) {
                    new_sure[n_new_sure++] = cl[0];
                    free(cl);
                }
            }
        }
    }
    tasr_w_vec_free(s->sure, s->n_sure);
    s->sure = new_sure;
    s->n_sure = n_new_sure;
    tasr_w_vec_free(prev, n_prev);

    /* Update prev_ends / open_ends */
    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    TimeWord *ends = n_open ? (TimeWord *)calloc(n_open, sizeof(TimeWord)) : NULL;
    size_t n_ends = 0;
    if (ends) {
        for (size_t i = 0; i < n_open; i++) {
            if (tasr_text_is_end(open[i].w, li)) {
                ends[n_ends].te = open[i].te;
                ends[n_ends].word = tasr_text_norm(open[i].w);
                n_ends++;
            }
        }
    }
    timeword_vec_free(s->prev_ends, s->n_prev_ends);
    s->prev_ends = s->open_ends;
    s->n_prev_ends = s->n_open_ends;
    s->open_ends = ends;
    s->n_open_ends = n_ends;

    s->open = open;
    s->n_open = n_open;
    s->full_at = b * SESS_FR;
    s->full_dirty = 0;
    s->ntok = s->n_stoks;
    sess_commit(s, 0);
}

static int str_starts_with(const char *s, const char *prefix) {
    size_t plen = strlen(prefix);
    return strlen(s) >= plen && memcmp(s, prefix, plen) == 0;
}

static int word_has_alnum(const char *s) {
    char *n = tasr_text_norm(s);
    int ok = (n && n[0] != '\0');
    free(n);
    return ok;
}

static void sess_display(TasrSession *s) {
    double o0 = (double)s->open0 / (double)SESS_SR;
    double after = (s->n_open > 0) ? (s->open[s->n_open - 1u].te + 0.04) : o0;

    size_t n_pieces = 0;
    char *const *pieces = tasr_core_pieces(s->m->asr, &n_pieces);
    TasrW *sw = NULL;
    size_t n_sw = 0;
    (void)tasr_text_words(pieces, n_pieces, s->stoks, s->n_stoks, 0.0, &sw, &n_sw);

    size_t n_tw = 0;
    for (size_t i = 0; i < n_sw; i++) {
        if (sw[i].t >= after && sw[i].t >= o0) {
            if (n_tw != i) sw[n_tw] = sw[i];
            n_tw++;
        } else {
            tasr_w_free(&sw[i]);
        }
    }
    TasrW *tw = sw;

    /* Dedup stream tail against last 3 open or frozen words */
    int has_lw = 0;
    double lw_te = 0.0;
    char *last_norms[3] = {NULL, NULL, NULL};
    size_t n_last = 0;
    if (s->n_open > 0) {
        has_lw = 1;
        lw_te = s->open[s->n_open - 1u].te;
        size_t lo = s->n_open > 3u ? (s->n_open - 3u) : 0u;
        for (size_t i = lo; i < s->n_open && n_last < 3u; i++) {
            last_norms[n_last++] = tasr_text_norm(s->open[i].w);
        }
    } else if (s->n_last_frozen > 0) {
        has_lw = 1;
        lw_te = s->last_frozen[s->n_last_frozen - 1u].te;
        for (size_t i = 0; i < s->n_last_frozen && n_last < 3u; i++) {
            last_norms[n_last++] = sess_strdup(s->last_frozen[i].word ? s->last_frozen[i].word : "");
        }
    }

    size_t drop_k = 0;
    if (has_lw && n_tw > 0) {
        size_t j = 0;
        while (drop_k < n_tw && tw[drop_k].t < lw_te + 0.8) {
            char *nt = tasr_text_norm(tw[drop_k].w);
            if (!nt) break;
            size_t nt_chars = tasr_utf8_char_count(nt);
            size_t match_i = SIZE_MAX;
            for (size_t i = j; i < n_last; i++) {
                const char *w = last_norms[i] ? last_norms[i] : "";
                if (strcmp(w, nt) == 0 ||
                    (w[0] != '\0' && nt_chars >= 2u && (str_starts_with(w, nt) || str_starts_with(nt, w)))) {
                    match_i = i - j;
                    break;
                }
            }
            free(nt);
            if (match_i == SIZE_MAX) break;
            j += match_i + 1u;
            drop_k++;
        }
    }
    for (size_t i = 0; i < n_last; i++) free(last_norms[i]);
    if (drop_k > 0) {
        for (size_t i = 0; i < drop_k; i++) tasr_w_free(&tw[i]);
        memmove(tw, tw + drop_k, (n_tw - drop_k) * sizeof(TasrW));
        n_tw -= drop_k;
    }

    TasrWord *open_w = NULL;
    size_t n_open_w = 0;
    (void)sess_out_words(s, s->open, s->n_open, 1, s->last_end, &open_w, &n_open_w);

    double from = (n_open_w > 0) ? (double)open_w[n_open_w - 1u].end : s->last_end;
    TasrWord *tail_w = NULL;
    size_t n_tail_w = 0;
    (void)sess_out_words(s, tw, n_tw, 0, from, &tail_w, &n_tail_w);
    tasr_w_vec_free(tw, n_tw);

    if (s->n_open == 0 && s->ended) {
        for (size_t i = 0; i < n_tail_w; i++) {
            if (word_has_alnum(tail_w[i].text)) {
                char *cw = tasr_text_cap(tail_w[i].text);
                if (cw) {
                    free(tail_w[i].text);
                    tail_w[i].text = cw;
                }
                break;
            }
        }
    }

    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    TasrWord *last_shown_w = n_tail_w > 0 ? &tail_w[n_tail_w - 1u]
                                          : (n_open_w > 0 ? &open_w[n_open_w - 1u] : NULL);
    if (last_shown_w && s->unfinished && sess_open_end(last_shown_w->text, li)) {
        char *cl = sess_close_word(last_shown_w->text, 0, li);
        if (cl) {
            free(last_shown_w->text);
            last_shown_w->text = cl;
        }
    }

    /* Deduplicate unchanged Partial events */
    size_t key_len = 2u; /* '\0' + ' ' sentinel */
    for (size_t i = 0; i < n_open_w; i++) key_len += strlen(open_w[i].text) + 1u;
    for (size_t i = 0; i < n_tail_w; i++) key_len += strlen(tail_w[i].text) + 1u;
    char *key = (char *)malloc(key_len + 1u);
    if (!key) {
        tasr_words_free(open_w, n_open_w);
        tasr_words_free(tail_w, n_tail_w);
        return;
    }
    size_t pos = 0;
    for (size_t i = 0; i < n_open_w; i++) {
        size_t l = strlen(open_w[i].text);
        memcpy(key + pos, open_w[i].text, l);
        pos += l;
        key[pos++] = ' ';
    }
    key[pos++] = '\0';
    key[pos++] = ' ';
    for (size_t i = 0; i < n_tail_w; i++) {
        size_t l = strlen(tail_w[i].text);
        memcpy(key + pos, tail_w[i].text, l);
        pos += l;
        key[pos++] = ' ';
    }

    if (s->last_shown && s->last_shown_len == pos && memcmp(s->last_shown, key, pos) == 0) {
        free(key);
        tasr_words_free(open_w, n_open_w);
        tasr_words_free(tail_w, n_tail_w);
        return;
    }

    free(s->last_shown);
    s->last_shown = key;
    s->last_shown_len = pos;

    TasrEvent ev = {0};
    ev.type = TASR_EV_PARTIAL;
    ev.words = open_w;
    ev.n_words = n_open_w;
    ev.tail = tail_w;
    ev.n_tail = n_tail_w;
    (void)sess_push_event(s, ev);
}

static void sess_end_sentence(TasrSession *s) {
    int64_t p0 = s->pos - s->quiet * SESS_FR;
    if (s->full_dirty || s->full_at < s->pos - SESS_FR) {
        sess_redecode(s, 1);
    }
    double o0 = (double)s->open0 / (double)SESS_SR;
    double after = (s->n_open > 0) ? (s->open[s->n_open - 1u].te + 0.04) : o0;
    double lim = (double)p0 / (double)SESS_SR + 0.5;

    size_t n_pieces = 0;
    char *const *pieces = tasr_core_pieces(s->m->asr, &n_pieces);
    TasrW *sw = NULL;
    size_t n_sw = 0;
    (void)tasr_text_words(pieces, n_pieces, s->stoks, s->n_stoks, 0.0, &sw, &n_sw);
    size_t n_ex = 0;
    for (size_t i = 0; i < n_sw; i++) {
        if (sw[i].t >= after && sw[i].t >= o0 && sw[i].t < lim) {
            if (n_ex != i) sw[n_ex] = sw[i];
            n_ex++;
        } else {
            tasr_w_free(&sw[i]);
        }
    }
    if (n_ex > 0) {
        TasrW *no = (TasrW *)realloc(s->open, (s->n_open + n_ex) * sizeof(TasrW));
        if (no) {
            memcpy(no + s->n_open, sw, n_ex * sizeof(TasrW));
            s->open = no;
            s->n_open += n_ex;
            free(sw);
        } else {
            tasr_w_vec_free(sw, n_ex);
        }
    } else {
        free(sw);
    }

    s->spoke = 0;
    s->unfinished = 0;
    s->turn0 = s->pos;
    if (s->n_open == 0) {
        s->open0 = s->pos - SESS_FR;
        s->ctx_len = 0;
        sess_trim(s);
        return;
    }
    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    TasrW *last = &s->open[s->n_open - 1u];
    if (!tasr_text_is_end(last->w, li)) {
        char *tr = tasr_text_trim_trail(last->w, li);
        if (tr) {
            tasr_text_append_codepoint(&tr, lang_end_mark(li));
            free(last->w);
            last->w = tr;
            last->w_len = strlen(tr);
        }
    }
    sess_freeze(s, s->n_open, s->pos - SESS_FR, 0);
}

static void sess_close_last(TasrSession *s) {
    const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
    if (s->n_open == 0 || !sess_open_end(s->open[s->n_open - 1u].w, li)) return;
    int64_t eou_win = s->low_cpu ? (10 * SESS_SR) : (30 * SESS_SR);
    int64_t from = s->aud0;
    if (s->turn0 > from) from = s->turn0;
    if (s->pos - eou_win > from) from = s->pos - eou_win;

    size_t alen = 0;
    const float *as = sess_audio_slice(s, from, s->pos, &alen);
    int64_t q_clamped = s->quiet < SESS_PAD ? s->quiet : SESS_PAD;
    size_t pad_s = (size_t)(SESS_PAD - q_clamped) * (size_t)SESS_FR;
    float *turn = (float *)calloc((alen + pad_s) ? (alen + pad_s) : 1u, sizeof(float));
    if (!turn) return;
    if (alen > 0) memcpy(turn, as, alen * sizeof(float));

    int has_p = 0;
    float p = 0.0f;
    if (models_eou(s->m, turn, alen + pad_s, s->lang, &has_p, &p) == 0 && has_p) {
        TasrEvent ev = {0};
        ev.type = TASR_EV_EOU;
        ev.eou_at = (float)((double)s->pos / (double)SESS_SR);
        ev.eou_p = p;
        (void)sess_push_event(s, ev);
        char *cl = sess_close_word(s->open[s->n_open - 1u].w, p > 0.5f, li);
        if (cl) {
            free(s->open[s->n_open - 1u].w);
            s->open[s->n_open - 1u].w = cl;
            s->open[s->n_open - 1u].w_len = strlen(cl);
        }
    }
    free(turn);
}

static void sess_frame(TasrSession *s, const float *fr, size_t fr_len) {
    float fbuf[TASR_FR];
    memset(fbuf, 0, sizeof(fbuf));
    if (fr_len > (size_t)TASR_FR) fr_len = (size_t)TASR_FR;
    if (fr_len > 0) memcpy(fbuf, fr, fr_len * sizeof(float));

    if (s->n_aud + (size_t)TASR_FR > s->cap_aud) {
        size_t ncap = s->cap_aud ? (s->cap_aud * 2u) : 16384u;
        while (ncap < s->n_aud + (size_t)TASR_FR) ncap *= 2u;
        float *na = (float *)realloc(s->aud, ncap * sizeof(float));
        if (!na) return;
        s->aud = na;
        s->cap_aud = ncap;
    }
    memcpy(s->aud + s->n_aud, fbuf, (size_t)TASR_FR * sizeof(float));
    s->n_aud += (size_t)TASR_FR;
    s->pos += SESS_FR;

    if (!s->skip_stream) {
        double t0 = sess_now(s);
        TasrToken *new_t = NULL;
        size_t n_new = 0;
        if (tasr_core_stream_accept(s->stream, &s->m->exec, fr, fr_len, &new_t, &n_new) == 0 && n_new > 0) {
            if (s->n_stoks + n_new > s->cap_stoks) {
                size_t ncap = s->cap_stoks ? (s->cap_stoks * 2u) : 64u;
                while (ncap < s->n_stoks + n_new) ncap *= 2u;
                TasrToken *nt = (TasrToken *)realloc(s->stoks, ncap * sizeof(TasrToken));
                if (nt) {
                    s->stoks = nt;
                    s->cap_stoks = ncap;
                }
            }
            if (s->n_stoks + n_new <= s->cap_stoks) {
                memcpy(s->stoks + s->n_stoks, new_t, n_new * sizeof(TasrToken));
                s->n_stoks += n_new;
            }
        }
        free(new_t);
        double dt = sess_now(s) - t0;
        if (dt > 0.0) s->stream_secs += dt;
        s->stream_aud += SESS_FR;
        if (s->stream_aud >= SESS_SR && s->stream_secs / ((double)s->stream_aud / (double)SESS_SR) > 0.55) {
            s->skip_stream = 1;
            s->n_stoks = 0;
        }
    }

    /* Silero VAD in 512-sample (32 ms) chunks */
    float vad_on = tasr_core_vad_on(s->m->asr);
    float vad_off = tasr_core_vad_off(s->m->asr);
    if (s->n_vbuf + (size_t)TASR_FR > s->cap_vbuf) {
        size_t ncap = s->cap_vbuf ? (s->cap_vbuf * 2u) : 2048u;
        while (ncap < s->n_vbuf + (size_t)TASR_FR) ncap *= 2u;
        float *nv = (float *)realloc(s->vbuf, ncap * sizeof(float));
        if (nv) {
            s->vbuf = nv;
            s->cap_vbuf = ncap;
        }
    }
    if (s->n_vbuf + (size_t)TASR_FR <= s->cap_vbuf) {
        memcpy(s->vbuf + s->n_vbuf, fbuf, (size_t)TASR_FR * sizeof(float));
        s->n_vbuf += (size_t)TASR_FR;
        while (s->n_vbuf >= TASR_VAD_CHUNK) {
            float p = models_vad_chunk(s->m, &s->vst, s->vbuf);
            memmove(s->vbuf, s->vbuf + TASR_VAD_CHUNK, (s->n_vbuf - TASR_VAD_CHUNK) * sizeof(float));
            s->n_vbuf -= TASR_VAD_CHUNK;
            s->v_on = (p > vad_on) || (s->v_on && p > vad_off);
        }
    }

    int voiced = s->v_on;
    if (voiced) {
        s->spoke = 1;
        s->eou = 0;
        s->unfinished = 0;
    } else if (s->spoke) {
        int64_t q = s->quiet + 1;
        s->quiet = q;
        int head = tasr_core_has_head(s->m->asr);
        int64_t eou_win = s->low_cpu ? (10 * SESS_SR) : (30 * SESS_SR);
        if (head && !s->low_cpu && q == 6) {
            int64_t from = s->aud0;
            if (s->turn0 > from) from = s->turn0;
            if (s->pos - eou_win > from) from = s->pos - eou_win;
            size_t alen = 0;
            const float *as = sess_audio_slice(s, from, s->pos, &alen);
            int has_p = 0;
            float p = 0.0f;
            if (models_eou(s->m, as, alen, s->lang, &has_p, &p) == 0 && has_p) {
                TasrEvent ev = {0};
                ev.type = TASR_EV_EOU;
                ev.eou_at = (float)((double)s->pos / (double)SESS_SR);
                ev.eou_p = p;
                (void)sess_push_event(s, ev);
                if (p > 0.5f) s->eou = 1;
                else s->unfinished = 1;
            }
        } else if (head && q == 12) {
            int end = s->eou;
            if (!end) {
                int64_t from = s->aud0;
                if (s->turn0 > from) from = s->turn0;
                if (s->pos - eou_win > from) from = s->pos - eou_win;
                double t0 = s->low_cpu ? sess_now(s) : 0.0;
                size_t alen = 0;
                const float *as = sess_audio_slice(s, from, s->pos, &alen);
                int has_p = 0;
                float p = 0.0f;
                if (models_eou(s->m, as, alen, s->lang, &has_p, &p) == 0 && has_p) {
                    if (s->low_cpu) {
                        double secs = sess_now(s) - t0;
                        if (secs < 0.0) secs = 0.0;
                        s->gap += 3.0 * secs * (double)SESS_SR;
                    }
                    TasrEvent ev = {0};
                    ev.type = TASR_EV_EOU;
                    ev.eou_at = (float)((double)s->pos / (double)SESS_SR);
                    ev.eou_p = p;
                    (void)sess_push_event(s, ev);
                    end = (p > 0.5f);
                    s->unfinished = !end;
                }
            }
            s->eou = 0;
            if (end) sess_end_sentence(s);
        } else if (q == (head ? 75 : 40)) {
            sess_end_sentence(s);
        }
        s->quiet = q - 1;
    }

    s->quiet = voiced ? 0 : (s->quiet + 1);

    if (s->n_vf == s->cap_vf) {
        size_t ncap = s->cap_vf ? (s->cap_vf * 2u) : 256u;
        uint8_t *nv = (uint8_t *)realloc(s->vf, ncap);
        if (nv) {
            s->vf = nv;
            s->cap_vf = ncap;
        }
    }
    if (s->n_vf < s->cap_vf) s->vf[s->n_vf++] = (uint8_t)(voiced ? 1u : 0u);

    if (voiced) s->full_dirty = 1;
    if (s->n_stoks > s->ntok) s->full_dirty = 1;

    int64_t refresh = s->low_cpu ? (SESS_REFRESH * 2) : SESS_REFRESH;
    int onset = 0;
    if (voiced) {
        size_t check = s->n_vf < SESS_ONSET ? s->n_vf : SESS_ONSET;
        for (size_t i = 0; i < check; i++) {
            if (!s->vf[s->n_vf - 1u - i]) {
                onset = 1;
                break;
            }
        }
    }
    if (s->full_dirty && !onset &&
        (double)(s->pos - s->full_at) >= s->gap &&
        (s->quiet >= SESS_PAUSE || (s->pos - s->full_at) >= refresh)) {
        sess_redecode(s, 0);
    }
    sess_display(s);
}

TasrSession *tasr_session_new(const TasrModels *m, const char *lang, int beam, int low_cpu,
                              char *err, size_t cap) {
    if (!m || !m->asr) {
        sess_set_err(err, cap, "null models");
        return NULL;
    }
    int lang_idx = tasr_core_find_lang(m->asr, lang ? lang : "", err, cap);
    if (lang_idx < 0) return NULL;

    TasrSession *s = (TasrSession *)calloc(1u, sizeof(TasrSession));
    if (!s) {
        sess_set_err(err, cap, "out of memory");
        return NULL;
    }
    s->m = m;
    s->beam = beam > 0 ? beam : DEFAULT_BEAM;
    s->low_cpu = low_cpu != 0;
    s->t_start = now_sec();
    s->lang = (size_t)lang_idx;
    s->ended = 1;
    tasr_vad_state_init(&s->vst);
    s->stream = tasr_core_stream_new(m->asr, s->lang);
    if (!s->stream) {
        free(s);
        sess_set_err(err, cap, "failed to create streaming state");
        return NULL;
    }
    return s;
}

void tasr_session_set_context(TasrSession *s, const char *title, const char *desc,
                              const char *caption, float score) {
    if (!s) return;
    tasr_ctx_free(s->ctx_graph);
    s->ctx_graph = models_build_context(s->m, s->lang, title, desc, caption, score);
}

int tasr_session_push(TasrSession *s, const float *pcm, size_t n,
                      TasrEvent **ev_out, size_t *n_ev_out) {
    if (!ev_out || !n_ev_out) return -1;
    *ev_out = NULL;
    *n_ev_out = 0;
    if (!s) return -1;
    if (s->finished) return 0;

    if (pcm && n > 0) {
        if (s->n_pending + n > s->cap_pending) {
            size_t ncap = s->cap_pending ? (s->cap_pending * 2u) : 4096u;
            while (ncap < s->n_pending + n) ncap *= 2u;
            float *np = (float *)realloc(s->pending, ncap * sizeof(float));
            if (!np) return -1;
            s->pending = np;
            s->cap_pending = ncap;
        }
        memcpy(s->pending + s->n_pending, pcm, n * sizeof(float));
        s->n_pending += n;
    }

    size_t whole = (s->n_pending / (size_t)TASR_FR) * (size_t)TASR_FR;
    if (whole > 0) {
        float *frames = (float *)malloc(whole * sizeof(float));
        if (!frames) return -1;
        memcpy(frames, s->pending, whole * sizeof(float));
        memmove(s->pending, s->pending + whole, (s->n_pending - whole) * sizeof(float));
        s->n_pending -= whole;
        for (size_t off = 0; off < whole; off += (size_t)TASR_FR) {
            sess_frame(s, frames + off, (size_t)TASR_FR);
        }
        free(frames);
    }

    *ev_out = s->ev;
    *n_ev_out = s->n_ev;
    s->ev = NULL;
    s->n_ev = 0;
    s->cap_ev = 0;
    return 0;
}

int tasr_session_finish(TasrSession *s, TasrEvent **ev_out, size_t *n_ev_out) {
    if (!ev_out || !n_ev_out) return -1;
    *ev_out = NULL;
    *n_ev_out = 0;
    if (!s) return -1;
    if (s->finished) return 0;

    if (s->n_pending > 0) {
        float *rest = (float *)malloc(s->n_pending * sizeof(float));
        size_t nr = s->n_pending;
        s->n_pending = 0;
        if (rest) {
            memcpy(rest, s->pending, nr * sizeof(float));
            sess_frame(s, rest, nr);
            free(rest);
        }
    }
    s->finished = 1;

    if (!s->skip_stream) {
        TasrToken *ft = NULL;
        size_t nft = 0;
        (void)tasr_core_stream_finish(s->stream, &s->m->exec, &ft, &nft);
        free(ft);
    }

    sess_redecode(s, 1);
    sess_close_last(s);
    sess_commit(s, 1);
    s->n_stoks = 0;
    sess_display(s);

    if (s->m->para && s->n_committed_pieces >= 2u && s->n_committed > 0) {
        char *joined = tasr_words_join(s->committed, s->n_committed);
        size_t total_chars = joined ? tasr_utf8_char_count(joined) : 0u;
        free(joined);
        if (total_chars >= PARA_MIN_CHARS) {
            const TasrLangInfo *li = tasr_core_lang_info(s->m->asr, s->lang);
            TasrWord *fmt = NULL;
            size_t n_fmt = 0;
            if (tasr_para_format_all(s->m->para, &s->m->exec, li ? li->code : "",
                                     s->committed, s->n_committed, &fmt, &n_fmt) == 0) {
                TasrEvent ev = {0};
                ev.type = TASR_EV_REPLACE;
                ev.words = fmt;
                ev.n_words = n_fmt;
                (void)sess_push_event(s, ev);
            }
        }
    }

    *ev_out = s->ev;
    *n_ev_out = s->n_ev;
    s->ev = NULL;
    s->n_ev = 0;
    s->cap_ev = 0;
    return 0;
}

void tasr_session_free(TasrSession *s) {
    if (!s) return;
    tasr_core_stream_free(s->stream);
    free(s->stoks);
    free(s->pending);
    free(s->aud);
    free(s->vf);
    tasr_w_vec_free(s->open, s->n_open);
    tasr_w_vec_free(s->sure, s->n_sure);
    free(s->vbuf);
    free(s->last_shown);
    tasr_events_free(s->ev, s->n_ev);
    timeword_vec_free(s->open_ends, s->n_open_ends);
    timeword_vec_free(s->prev_ends, s->n_prev_ends);
    timeword_vec_free(s->last_frozen, s->n_last_frozen);
    tasr_words_free(s->committed, s->n_committed);
    tasr_ctx_free(s->ctx_graph);
    free(s);
}

/* -------------------------------------------------------------------------
 * Whole-Buffer Convenience Helper (tasr_transcribe_pcm)
 * ------------------------------------------------------------------------- */
static int append_words(TasrWord **dst, size_t *n_dst, size_t *cap_dst,
                        const TasrWord *src, size_t n_src) {
    if (!src || n_src == 0) return 0;
    if (*n_dst + n_src > *cap_dst) {
        size_t ncap = *cap_dst ? (*cap_dst * 2u) : 64u;
        while (ncap < *n_dst + n_src) ncap *= 2u;
        TasrWord *nd = (TasrWord *)realloc(*dst, ncap * sizeof(TasrWord));
        if (!nd) return -1;
        *dst = nd;
        *cap_dst = ncap;
    }
    TasrWord *cl = words_clone(src, n_src);
    if (!cl) return -1;
    memcpy(*dst + *n_dst, cl, n_src * sizeof(TasrWord));
    *n_dst += n_src;
    free(cl);
    return 0;
}

int tasr_transcribe_pcm(const TasrModels *m, const char *lang, int beam, const char *ctx_bias,
                        int partial_mode, const float *pcm16k, size_t n,
                        TasrWord **words_out, size_t *n_words_out, float *eou_prob_out,
                        int (*cancel)(void *), void *cancel_ctx, char *err, size_t cap) {
    if (!words_out || !n_words_out) return -1;
    *words_out = NULL;
    *n_words_out = 0;
    if (eou_prob_out) *eou_prob_out = 0.0f;
    if (!m || (!pcm16k && n > 0)) {
        sess_set_err(err, cap, "invalid arguments");
        return -1;
    }

    TasrWord *all = NULL;
    size_t n_all = 0, cap_all = 0;

    if (!partial_mode) {
        TasrFile *f = tasr_file_new(m, lang, beam, err, cap);
        if (!f) return -1;
        if (ctx_bias && ctx_bias[0]) tasr_file_set_context(f, ctx_bias, NULL, NULL, 0.0f);

        const size_t chunk = (size_t)TASR_SR;
        for (size_t off = 0; off < n; off += chunk) {
            if (cancel && cancel(cancel_ctx)) {
                tasr_file_free(f);
                tasr_words_free(all, n_all);
                sess_set_err(err, cap, "cancelled");
                return -1;
            }
            size_t cnt = (n - off < chunk) ? (n - off) : chunk;
            tasr_file_push(f, pcm16k + off, cnt);
            for (;;) {
                TasrWord *pw = NULL;
                size_t npw = 0;
                int rc = tasr_file_next(f, &pw, &npw);
                if (rc < 0) {
                    tasr_file_free(f);
                    tasr_words_free(all, n_all);
                    sess_set_err(err, cap, "transcription failed");
                    return -1;
                }
                if (rc == 0) break;
                int arc = append_words(&all, &n_all, &cap_all, pw, npw);
                tasr_words_free(pw, npw);
                if (arc != 0) {
                    tasr_file_free(f);
                    tasr_words_free(all, n_all);
                    sess_set_err(err, cap, "out of memory");
                    return -1;
                }
            }
        }
        tasr_file_finish(f);
        for (;;) {
            if (cancel && cancel(cancel_ctx)) {
                tasr_file_free(f);
                tasr_words_free(all, n_all);
                sess_set_err(err, cap, "cancelled");
                return -1;
            }
            TasrWord *pw = NULL;
            size_t npw = 0;
            int rc = tasr_file_next(f, &pw, &npw);
            if (rc < 0) {
                tasr_file_free(f);
                tasr_words_free(all, n_all);
                sess_set_err(err, cap, "transcription failed");
                return -1;
            }
            if (rc == 0) break;
            int arc = append_words(&all, &n_all, &cap_all, pw, npw);
            tasr_words_free(pw, npw);
            if (arc != 0) {
                tasr_file_free(f);
                tasr_words_free(all, n_all);
                sess_set_err(err, cap, "out of memory");
                return -1;
            }
        }
        tasr_file_free(f);
        *words_out = all;
        *n_words_out = n_all;
        return 0;
    }

    /* Live streaming partial_mode */
    TasrSession *s = tasr_session_new(m, lang, beam, 0, err, cap);
    if (!s) return -1;
    if (ctx_bias && ctx_bias[0]) tasr_session_set_context(s, ctx_bias, NULL, NULL, 0.0f);

    TasrWord *part_open = NULL, *part_tail = NULL;
    size_t n_part_open = 0, n_part_tail = 0;
    float last_eou = 0.0f;
    const size_t chunk = 5120u; /* 320 ms */

    for (size_t off = 0; off < n; off += chunk) {
        if (cancel && cancel(cancel_ctx)) {
            tasr_session_free(s);
            tasr_words_free(all, n_all);
            tasr_words_free(part_open, n_part_open);
            tasr_words_free(part_tail, n_part_tail);
            sess_set_err(err, cap, "cancelled");
            return -1;
        }
        size_t cnt = (n - off < chunk) ? (n - off) : chunk;
        TasrEvent *evs = NULL;
        size_t n_evs = 0;
        if (tasr_session_push(s, pcm16k + off, cnt, &evs, &n_evs) != 0) {
            tasr_session_free(s);
            tasr_words_free(all, n_all);
            tasr_words_free(part_open, n_part_open);
            tasr_words_free(part_tail, n_part_tail);
            sess_set_err(err, cap, "session push failed");
            return -1;
        }
        for (size_t i = 0; i < n_evs; i++) {
            if (evs[i].type == TASR_EV_COMMIT) {
                (void)append_words(&all, &n_all, &cap_all, evs[i].words, evs[i].n_words);
            } else if (evs[i].type == TASR_EV_REPLACE) {
                tasr_words_free(all, n_all);
                all = NULL;
                n_all = 0;
                cap_all = 0;
                (void)append_words(&all, &n_all, &cap_all, evs[i].words, evs[i].n_words);
            } else if (evs[i].type == TASR_EV_PARTIAL) {
                tasr_words_free(part_open, n_part_open);
                tasr_words_free(part_tail, n_part_tail);
                part_open = words_clone(evs[i].words, evs[i].n_words);
                n_part_open = part_open ? evs[i].n_words : 0u;
                part_tail = words_clone(evs[i].tail, evs[i].n_tail);
                n_part_tail = part_tail ? evs[i].n_tail : 0u;
            } else if (evs[i].type == TASR_EV_EOU) {
                last_eou = evs[i].eou_p;
            }
        }
        tasr_events_free(evs, n_evs);
    }

    TasrEvent *fevs = NULL;
    size_t n_fevs = 0;
    if (tasr_session_finish(s, &fevs, &n_fevs) == 0) {
        for (size_t i = 0; i < n_fevs; i++) {
            if (fevs[i].type == TASR_EV_COMMIT) {
                (void)append_words(&all, &n_all, &cap_all, fevs[i].words, fevs[i].n_words);
            } else if (fevs[i].type == TASR_EV_REPLACE) {
                tasr_words_free(all, n_all);
                all = NULL;
                n_all = 0;
                cap_all = 0;
                (void)append_words(&all, &n_all, &cap_all, fevs[i].words, fevs[i].n_words);
            } else if (fevs[i].type == TASR_EV_PARTIAL) {
                tasr_words_free(part_open, n_part_open);
                tasr_words_free(part_tail, n_part_tail);
                part_open = words_clone(fevs[i].words, fevs[i].n_words);
                n_part_open = part_open ? fevs[i].n_words : 0u;
                part_tail = words_clone(fevs[i].tail, fevs[i].n_tail);
                n_part_tail = part_tail ? fevs[i].n_tail : 0u;
            } else if (fevs[i].type == TASR_EV_EOU) {
                last_eou = fevs[i].eou_p;
            }
        }
        tasr_events_free(fevs, n_fevs);
    }
    if (n_part_open > 0) (void)append_words(&all, &n_all, &cap_all, part_open, n_part_open);
    if (n_part_tail > 0) (void)append_words(&all, &n_all, &cap_all, part_tail, n_part_tail);

    tasr_words_free(part_open, n_part_open);
    tasr_words_free(part_tail, n_part_tail);
    tasr_session_free(s);

    if (eou_prob_out) *eou_prob_out = last_eou;
    *words_out = all;
    *n_words_out = n_all;
    return 0;
}

/* -------------------------------------------------------------------------
 * Self-Test Suite (tasr_selftest)
 * ------------------------------------------------------------------------- */
static int find_model_file(const char *dir, const char *base, char *out, size_t out_cap) {
    size_t dlen = strlen(dir);
    int has_sep = (dlen > 0 && (dir[dlen - 1u] == '/' || dir[dlen - 1u] == '\\'));
    const char *sep = has_sep ? "" : "/";
    snprintf(out, out_cap, "%s%s%s.gz", dir, sep, base);
    if (file_size_utf8(out) > 0) return 1;
    snprintf(out, out_cap, "%s%s%s", dir, sep, base);
    if (file_size_utf8(out) > 0) return 1;
    out[0] = '\0';
    return 0;
}

static int selftest_voiced_cb(void *ctx, int64_t frame) {
    const uint8_t *vf = (const uint8_t *)ctx;
    if (frame < 0 || frame >= 30) return -1;
    return vf[frame] ? 1 : 0;
}

int tasr_selftest(const char *models_dir, TasrParallelFn par, void *par_user, int threads,
                  char *err, size_t cap) {
    /* 1. SIMD & Fbank kernel selftest */
    if (tasr_kernels_selftest(err, cap) != 0) return -1;

    /* 2. Gzip inflate test ("hello tinyasr") */
    static const uint8_t gz_hello[33] = {
        0x1fu, 0x8bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x0au, 0xcbu,
        0x48u, 0xcdu, 0xc9u, 0xc9u, 0x57u, 0x28u, 0xc9u, 0xccu, 0xabu, 0x4cu, 0x2cu,
        0x2eu, 0x02u, 0x00u, 0x29u, 0x8fu, 0x29u, 0xf4u, 0x0du, 0x00u, 0x00u, 0x00u
    };
    uint8_t *inf = NULL;
    size_t inf_len = 0;
    if (tasr_gzip_inflate(gz_hello, sizeof(gz_hello), &inf, &inf_len, 1024u, err, cap) != 0) return -1;
    if (inf_len != 13u || memcmp(inf, "hello tinyasr", 13u) != 0) {
        free(inf);
        sess_set_err(err, cap, "selftest: gzip payload mismatch");
        return -1;
    }
    free(inf);

    /* 3. Parser rejection of corrupt/empty buffers */
    {
        TasrOnnxGraph og;
        memset(&og, 0, sizeof(og));
        uint8_t bad[8] = {0xFFu, 0xFFu, 0xFFu, 0xFFu, 0, 0, 0, 0};
        if (tasr_onnx_parse(bad, sizeof(bad), &og, NULL, 0) == 0) {
            tasr_onnx_free(&og);
            sess_set_err(err, cap, "selftest: onnx accepted garbage");
            return -1;
        }
        TasrTzfFile tf;
        memset(&tf, 0, sizeof(tf));
        if (tasr_tzf_parse(bad, sizeof(bad), &tf, NULL, 0) == 0) {
            tasr_tzf_free(&tf);
            sess_set_err(err, cap, "selftest: tzf accepted garbage");
            return -1;
        }
        TasrTparFile pf;
        memset(&pf, 0, sizeof(pf));
        if (tasr_tpar_parse(bad, sizeof(bad), &pf, NULL, 0) == 0) {
            tasr_tpar_free(&pf);
            sess_set_err(err, cap, "selftest: tpar accepted garbage");
            return -1;
        }
    }

    /* 4. Text / UTF-8 / quotes / cap / spans / units checks */
    {
        char *c1 = tasr_text_cap("20th");
        char *c2 = tasr_text_cap("\xC2\xAB\xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82\xC2\xBB"); /* «привет» */
        int ok = c1 && strcmp(c1, "20th") == 0 &&
                 c2 && strcmp(c2, "\xC2\xAB\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82\xC2\xBB") == 0;
        free(c1);
        free(c2);
        if (!ok) {
            sess_set_err(err, cap, "selftest: tasr_text_cap failed");
            return -1;
        }

        TasrLangInfo ru;
        memset(&ru, 0, sizeof(ru));
        ru.code = (char *)"ru";
        ru.full_stop = '.';
        if (!tasr_text_is_end("end.\xC2\xBB", &ru) || !tasr_text_is_end("ok?", &ru) || tasr_text_is_end("so,", &ru)) {
            sess_set_err(err, cap, "selftest: tasr_text_is_end failed");
            return -1;
        }

        /* Quote balancing: "»Word«" -> "«Word»" and unmatched dropped */
        char *const qpieces[] = { "<blk>", "\xE2\x96\x81" "\xC2\xBB" "Word" "\xC2\xAB", "\xE2\x96\x81" "\xC2\xAB" "unmatched" };
        TasrToken qtk[2] = { {1u, 10u, 0.0f}, {2u, 15u, 0.0f} };
        TasrW *qws = NULL;
        size_t n_qws = 0;
        if (tasr_text_words(qpieces, 3u, qtk, 2u, 0.0, &qws, &n_qws) != 0 || n_qws != 2u) {
            tasr_w_vec_free(qws, n_qws);
            sess_set_err(err, cap, "selftest: tasr_text_words failed");
            return -1;
        }
        tasr_text_balance_quotes(qws, n_qws);
        int qok = strcmp(qws[0].w, "\xC2\xAB" "Word" "\xC2\xBB") == 0 && strcmp(qws[1].w, "unmatched") == 0;
        float s_out[2], e_out[2];
        uint8_t vf[30];
        memset(vf, 1, sizeof(vf));
        vf[0] = 0;
        int spok = (tasr_text_spans(qws, n_qws, 0.0, selftest_voiced_cb, vf, s_out, e_out) == 0) &&
                   (e_out[0] > s_out[0]) && (e_out[1] > s_out[1]);
        tasr_w_vec_free(qws, n_qws);
        if (!qok || !spok) {
            sess_set_err(err, cap, "selftest: quotes/spans failed");
            return -1;
        }
    }

    /* 5. Context biasing Aho-Corasick complete bonus + 100% partial-match refund */
    {
        char *const cp[] = {
            "<blk>", "\xE2\x96\x81" "the", "\xE2\x96\x81" "channel",
            "\xE2\x96\x81" "t", "iny", "as", "r"
        };
        uint32_t allowed[6] = {1u, 2u, 3u, 4u, 5u, 6u};
        const char *phrases[1] = { "tinyasr" };
        TasrCtxGraph *cg = tasr_ctx_from_phrases(cp, 7u, allowed, 6u, phrases, 1u, 1.5f);
        if (!cg) {
            sess_set_err(err, cap, "selftest: context graph build failed");
            return -1;
        }
        float d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
        uint16_t s1 = tasr_ctx_step(cg, 0, 3u, &d1);
        uint16_t s2 = tasr_ctx_step(cg, s1, 4u, &d2);
        uint16_t s3 = tasr_ctx_step(cg, s2, 5u, &d3);
        uint16_t s4 = tasr_ctx_step(cg, s3, 6u, &d4);
        uint16_t s5 = tasr_ctx_step(cg, s4, 1u, &d5);
        float complete = d1 + d2 + d3 + d4 + d5 + tasr_ctx_finalize(cg, s5);

        float p1 = 0, p2 = 0, p3 = 0;
        uint16_t q1 = tasr_ctx_step(cg, 0, 3u, &p1);
        uint16_t q2 = tasr_ctx_step(cg, q1, 4u, &p2);
        uint16_t q3 = tasr_ctx_step(cg, q2, 2u, &p3);
        float refunded = p1 + p2 + p3 + tasr_ctx_finalize(cg, q3);
        float eof_refund = p1 + p2 + tasr_ctx_finalize(cg, q2);
        tasr_ctx_free(cg);

        if (fabsf(complete - 6.0f) > 1e-4f || fabsf(refunded) > 1e-4f || fabsf(eof_refund) > 1e-4f) {
            sess_set_err(err, cap, "selftest: context biasing refund check failed");
            return -1;
        }
    }

    if (!models_dir || !models_dir[0]) return 0;

    /* 6. Real model load + inference checks in models_dir */
    char vad_path[1024], lid_path[1024], para_path[1024], enru_path[1024], kahy_path[1024];
    int has_vad  = find_model_file(models_dir, "silero_vad.onnx", vad_path, sizeof(vad_path));
    int has_lid  = find_model_file(models_dir, "tinylid.bin", lid_path, sizeof(lid_path));
    int has_para = find_model_file(models_dir, "tinypar.tpar", para_path, sizeof(para_path));
    int has_enru = find_model_file(models_dir, "en-ru-uk.tzf", enru_path, sizeof(enru_path));
    int has_kahy = find_model_file(models_dir, "ka-hy.tzf", kahy_path, sizeof(kahy_path));

    if (!has_vad && !has_lid && !has_para && !has_enru && !has_kahy) {
        sess_set_err(err, cap, "selftest: no TinyASR model files found in models_dir");
        return -1;
    }

    /* 1.5 s synthetic test signal (0.3 s silence + 0.7 s multi-tone + 0.5 s silence) */
    const size_t n_sig = 24000u;
    float *sig = (float *)calloc(n_sig, sizeof(float));
    if (!sig) {
        sess_set_err(err, cap, "out of memory");
        return -1;
    }
    for (size_t i = 4800u; i < 16000u; i++) {
        double t = (double)i / 16000.0;
        sig[i] = (float)(0.25 * sin(2.0 * 3.141592653589793 * 440.0 * t) +
                         0.15 * sin(2.0 * 3.141592653589793 * 880.0 * t));
    }

    /* 6a. Silero VAD */
    if (has_vad) {
        TasrBlob vb;
        memset(&vb, 0, sizeof(vb));
        if (tasr_blob_open(vad_path, 4u * 1024u * 1024u, &vb, err, cap) != 0) { free(sig); return -1; }
        TasrVad *vad = tasr_vad_open_bytes(vb.data, vb.size, err, cap);
        tasr_blob_close(&vb);
        if (!vad) { free(sig); return -1; }
        TasrVadState vst;
        tasr_vad_state_init(&vst);
        float p0 = tasr_vad_chunk(vad, &vst, sig);
        float p1 = tasr_vad_chunk(vad, &vst, sig + 5120u);
        tasr_vad_free(vad);
        if (!isfinite(p0) || !isfinite(p1) || p0 < 0.0f || p0 > 1.0f || p1 < 0.0f || p1 > 1.0f) {
            free(sig);
            sess_set_err(err, cap, "selftest: silero_vad out-of-range probability");
            return -1;
        }
    }

    /* 6b. tinylid */
    if (has_lid) {
        TasrLid *lid = tasr_lid_open(lid_path, has_vad ? vad_path : NULL, par, par_user, threads, err, cap);
        if (!lid) { free(sig); return -1; }
        uint32_t nl = tasr_lid_num_langs(lid);
        if (nl == 0) {
            tasr_lid_close(lid);
            free(sig);
            sess_set_err(err, cap, "selftest: tinylid has 0 languages");
            return -1;
        }
        float *probs = (float *)calloc(nl, sizeof(float));
        if (!probs || tasr_lid_predict(lid, sig, n_sig, 16000u, 0, probs) != 0) {
            free(probs);
            tasr_lid_close(lid);
            free(sig);
            sess_set_err(err, cap, "selftest: tinylid predict failed");
            return -1;
        }
        float sum = 0.0f;
        for (uint32_t i = 0; i < nl; i++) {
            if (!isfinite(probs[i]) || probs[i] < 0.0f) {
                free(probs);
                tasr_lid_close(lid);
                free(sig);
                sess_set_err(err, cap, "selftest: tinylid non-finite prob");
                return -1;
            }
            sum += probs[i];
        }
        free(probs);
        char det_lang[32];
        float det_p = 0.0f;
        int drc = tasr_lid_detect(lid, sig, n_sig, "en,ru,uk", det_lang, sizeof(det_lang), &det_p);
        tasr_lid_close(lid);
        if (fabsf(sum - 1.0f) > 1e-2f || drc < 0) {
            free(sig);
            sess_set_err(err, cap, "selftest: tinylid softmax/detect failed");
            return -1;
        }
    }

    /* 6c. tinypar TPAR4 */
    if (has_para) {
        TasrBlob pb;
        memset(&pb, 0, sizeof(pb));
        if (tasr_blob_open(para_path, 4u * 1024u * 1024u, &pb, err, cap) != 0) { free(sig); return -1; }
        TasrPara *para = tasr_para_open_bytes(pb.data, pb.size, err, cap);
        tasr_blob_close(&pb);
        if (!para) { free(sig); return -1; }

        const char *sample_words[] = {
            "Hey", "guys,", "welcome", "back", "to", "the", "channel", "for", "another", "deep", "dive.",
            "Today", "we", "are", "talking", "about", "modern", "speech", "recognition", "systems", "on", "device.",
            "They", "run", "completely", "offline", "with", "low", "latency", "and", "minimal", "memory", "footprint.",
            "Now", "let", "us", "switch", "to", "a", "completely", "different", "topic", "about", "hardware", "design.",
            "Vector", "units", "and", "quantized", "matrix", "multiplies", "make", "local", "inference", "super", "fast.",
            "That", "wraps", "up", "everything", "we", "wanted", "to", "cover", "in", "today's", "episode."
        };
        size_t nw = sizeof(sample_words) / sizeof(sample_words[0]);
        TasrWord *ws = (TasrWord *)calloc(nw, sizeof(TasrWord));
        for (size_t i = 0; i < nw; i++) {
            ws[i].text = (char *)sample_words[i];
            ws[i].start = (float)i * 0.2f;
            ws[i].end = (float)i * 0.2f + 0.18f;
            ws[i].join = 0;
        }
        TasrExec ex = { .par = par, .user = par_user, .threads = threads > 0 ? threads : 1, .serial = 0 };
        TasrWord *fmt = NULL;
        size_t n_fmt = 0;
        int prc = tasr_para_format_all(para, &ex, "en", ws, nw, &fmt, &n_fmt);
        free(ws);
        tasr_para_free(para);
        if (prc != 0 || n_fmt < nw) {
            tasr_words_free(fmt, n_fmt);
            free(sig);
            sess_set_err(err, cap, "selftest: tinypar format_all failed");
            return -1;
        }
        tasr_words_free(fmt, n_fmt);
    }

    /* 6d. en-ru-uk.tzf (Zipformer2 + VAD + Para, File + Session) */
    if (has_enru) {
        TasrModels *m = tasr_models_open(enru_path, has_vad ? vad_path : NULL,
                                         has_para ? para_path : NULL,
                                         par, par_user, threads, err, cap);
        if (!m) { free(sig); return -1; }
        if (!tasr_models_has_lang(m, "en") || !tasr_models_has_lang(m, "ru") || !tasr_models_has_lang(m, "uk")) {
            tasr_models_close(m);
            free(sig);
            sess_set_err(err, cap, "selftest: en-ru-uk missing expected languages");
            return -1;
        }
        TasrWord *w1 = NULL, *w2 = NULL;
        size_t nw1 = 0, nw2 = 0;
        float eou_p = 0.0f;
        int r1 = tasr_transcribe_pcm(m, "en", 1, "TinyASR", 0, sig, n_sig, &w1, &nw1, NULL, NULL, NULL, err, cap);
        int r2 = (r1 == 0) ? tasr_transcribe_pcm(m, "en", 1, NULL, 1, sig, n_sig, &w2, &nw2, &eou_p, NULL, NULL, err, cap) : -1;
        tasr_words_free(w1, nw1);
        tasr_words_free(w2, nw2);
        tasr_models_close(m);
        if (r1 != 0 || r2 != 0) {
            free(sig);
            return -1;
        }
    }

    /* 6e. ka-hy.tzf (Zapformer v10) */
    if (has_kahy) {
        TasrModels *m = tasr_models_open(kahy_path, has_vad ? vad_path : NULL, NULL,
                                         par, par_user, threads, err, cap);
        if (!m) { free(sig); return -1; }
        const char *l0 = tasr_models_lang(m, 0u);
        if (!l0) {
            tasr_models_close(m);
            free(sig);
            sess_set_err(err, cap, "selftest: ka-hy has no languages");
            return -1;
        }
        TasrWord *w = NULL;
        size_t nw = 0;
        int r = tasr_transcribe_pcm(m, l0, 1, NULL, 0, sig, n_sig, &w, &nw, NULL, NULL, NULL, err, cap);
        tasr_words_free(w, nw);
        tasr_models_close(m);
        if (r != 0) {
            free(sig);
            return -1;
        }
    }

    free(sig);
    return 0;
}
