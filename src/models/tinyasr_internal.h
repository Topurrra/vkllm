#pragma once
/* Internal shared declarations for src/models/tinyasr_*.c (all within the 'models' module). */

#include "models/public/tinyasr.h"
#include "formats/public/tinyasr_io.h"
#include "operations/public/tinyasr_kernels.h"
#include <stddef.h>
#include <stdint.h>

#define TASR_EOU_TOKEN 12u
#define TASR_VAD_CHUNK 512u
#define TASR_SR        16000
#define TASR_FR        640    /* 40 ms frame */

typedef struct {
    uint32_t id;
    uint32_t frame;
    float    logp;
} TasrToken;

typedef enum {
    TASR_UNITS_WORD  = 0,
    TASR_UNITS_CHAR  = 1,
    TASR_UNITS_KHMER = 2
} TasrUnits;

typedef struct {
    char     *code;
    uint32_t  full_stop;  /* Unicode codepoint (default '.') */
    int       has_quotes;
    uint32_t  q_open;
    uint32_t  q_close;
    TasrUnits units;
    uint32_t *ends;       /* extra sentence-ending codepoints */
    size_t    n_ends;
    uint32_t *trim;       /* extra trailing punctuation codepoints to trim */
    size_t    n_trim;
    uint32_t *own_chars;  /* optional own-script codepoints */
    size_t    n_own;
} TasrLangInfo;

typedef struct {
    size_t off;
    double time;
} TasrTokTime;

typedef struct {
    char        *w;
    size_t       w_len;
    double       t;
    double       te;
    double       tw;
    float        lp;
    TasrTokTime *ts;
    size_t       n_ts;
    int          join;
} TasrW;

/* -------------------------------------------------------------------------
 * Silero VAD v5 / v6 (tinyasr_vad.c)
 * ------------------------------------------------------------------------- */
typedef struct TasrVad TasrVad;

typedef struct {
    float h[128];
    float c[128];
    float ctx[64];
} TasrVadState;

TasrVad *tasr_vad_open_bytes(const uint8_t *onnx_bytes, size_t len, char *err, size_t cap);
void     tasr_vad_free(TasrVad *v);
void     tasr_vad_state_init(TasrVadState *st);
float    tasr_vad_chunk(const TasrVad *v, TasrVadState *st, const float *x512);
/* Energy fallback when silero_vad.onnx is not present. */
float    tasr_vad_energy_chunk(const float *x512);

/* -------------------------------------------------------------------------
 * Context Biasing Graph (tinyasr_text.c)
 * ------------------------------------------------------------------------- */
typedef struct TasrCtxGraph TasrCtxGraph;

TasrCtxGraph *tasr_ctx_from_sources(char *const *pieces, size_t n_pieces,
                                    const uint32_t *allowed_ids, size_t n_allowed,
                                    const char *const *texts, const float *weights, size_t n_sources,
                                    float score);
TasrCtxGraph *tasr_ctx_from_phrases(char *const *pieces, size_t n_pieces,
                                    const uint32_t *allowed_ids, size_t n_allowed,
                                    const char *const *phrases, size_t n_phrases, float score);
void          tasr_ctx_free(TasrCtxGraph *g);
uint16_t      tasr_ctx_step(const TasrCtxGraph *g, uint16_t state, uint32_t token_id, float *delta_out);
float         tasr_ctx_delta(const TasrCtxGraph *g, uint16_t state, uint32_t token_id);
float         tasr_ctx_finalize(const TasrCtxGraph *g, uint16_t state);

/* -------------------------------------------------------------------------
 * Text & Timestamp Helpers (tinyasr_text.c)
 * ------------------------------------------------------------------------- */
void   tasr_w_free(TasrW *w);
void   tasr_w_vec_free(TasrW *ws, size_t n);
TasrW *tasr_w_clone_vec(const TasrW *src, size_t n);
int    tasr_text_words(char *const *pieces, size_t n_pieces, const TasrToken *tk, size_t n_tk,
                       double t0, TasrW **out, size_t *n_out);
int    tasr_text_units(const TasrW *in, size_t n_in, TasrUnits mode, TasrW **out, size_t *n_out);
int    tasr_text_spans(const TasrW *ws, size_t n_ws, double from,
                       int (*voiced_fn)(void *ctx, int64_t frame), void *voiced_ctx,
                       float *starts_out, float *ends_out);
void   tasr_text_heard_until(TasrW *w, double t);
int    tasr_text_is_end(const char *w, const TasrLangInfo *lang);
char  *tasr_text_show_quotes(const char *w, const TasrLangInfo *lang);
char  *tasr_text_trim_trail(const char *w, const TasrLangInfo *lang);
char  *tasr_text_cap(const char *w);
char  *tasr_text_norm(const char *w);
void   tasr_text_balance_quotes(TasrW *ws, size_t n_ws);
void   tasr_text_append_codepoint(char **str, uint32_t cp);
/* UTF-8 helpers shared across text / para / session */
int    tasr_utf8_decode(const char *s, size_t len, uint32_t *cp);
int    tasr_utf8_encode(uint32_t cp, char out[4]);
size_t tasr_utf8_char_count(const char *s);

/* -------------------------------------------------------------------------
 * TPAR4 Paragraph Formatter (tinyasr_para.c)
 * ------------------------------------------------------------------------- */
typedef struct TasrPara      TasrPara;
typedef struct TasrParaState TasrParaState;

TasrPara      *tasr_para_open_bytes(const uint8_t *tpar_bytes, size_t len, char *err, size_t cap);
void           tasr_para_free(TasrPara *p);
TasrParaState *tasr_para_state_new(void);
void           tasr_para_state_free(TasrParaState *st);
int            tasr_para_reads_lookahead(const TasrParaState *st, const TasrWord *words, size_t n_words);
/* Format one piece (using optional lookahead words) and emit newly formatted words. */
int            tasr_para_format_piece(const TasrPara *p, const TasrExec *ex, TasrParaState *st,
                                      const char *lang_code, const TasrWord *cur, size_t n_cur,
                                      const TasrWord *lookahead, size_t n_look,
                                      TasrWord **out, size_t *n_out);
/* Format a complete list of session words (for live Session finish Replace event). */
int            tasr_para_format_all(const TasrPara *p, const TasrExec *ex, const char *lang_code,
                                    const TasrWord *words, size_t n_words,
                                    TasrWord **out, size_t *n_out);

/* -------------------------------------------------------------------------
 * Zapformer v10 Encoder (tinyasr_zapformer.c)
 * ------------------------------------------------------------------------- */
typedef struct TasrZap TasrZap;

TasrZap *tasr_zap_load(const TasrTzfFile *tf, char *err, size_t cap);
void     tasr_zap_free(TasrZap *z);
size_t   tasr_zap_enc_dim(const TasrZap *z);
/* Encode 80-bin fbank feats [n_frames * 80] with language vector -> enc [out_te * enc_dim]. */
int      tasr_zap_encode(const TasrZap *z, const TasrExec *ex, const float *feats, size_t n_frames,
                         const float *lang_vec, size_t lang_vec_len, size_t chunk, size_t left,
                         float **enc_out, size_t *te_out);

/* -------------------------------------------------------------------------
 * Core ASR Model (Zipformer2 + Zapformer dispatch, Decoder, Joiner, EOU) (tinyasr_zipformer.c)
 * ------------------------------------------------------------------------- */
typedef struct TasrCoreModel  TasrCoreModel;
typedef struct TasrCoreStream TasrCoreStream;

/* Helper shared between zipformer & zapformer for loading Linear layers from TZF tensors. */
int tasr_tzf_load_linear(const TasrTzfFile *tf, const char *w_name, const char *b_name,
                         int transpose, TasrLinear *out, char *err, size_t cap);

TasrCoreModel *tasr_core_load(const uint8_t *tzf_bytes, size_t len, char *err, size_t cap);
void           tasr_core_free(TasrCoreModel *m);
size_t         tasr_core_lang_count(const TasrCoreModel *m);
const TasrLangInfo *tasr_core_lang_info(const TasrCoreModel *m, size_t idx);
int            tasr_core_find_lang(const TasrCoreModel *m, const char *lang, char *err, size_t cap);
char *const   *tasr_core_pieces(const TasrCoreModel *m, size_t *n_out);
const uint32_t *tasr_core_lang_ids(const TasrCoreModel *m, size_t lang_idx, size_t *n_out);
float          tasr_core_vad_on(const TasrCoreModel *m);
float          tasr_core_vad_off(const TasrCoreModel *m);
size_t         tasr_core_chunk_frames(const TasrCoreModel *m);
int            tasr_core_has_head(const TasrCoreModel *m);

/* Full-context encoder on 16 kHz audio -> enc [te * enc_dim]. Returns 0 on success (te==0 if too short). */
int tasr_core_encode_audio(const TasrCoreModel *m, const TasrExec *ex, const float *audio, size_t n_samples,
                           size_t lang_idx, float **enc_out, size_t *te_out);
/* Decode encoder output (beam > 1 beam search, beam <= 1 greedy). */
int tasr_core_search(const TasrCoreModel *m, const TasrExec *ex, const float *enc, size_t te,
                     size_t lang_idx, int beam, int serial_dec, const TasrCtxGraph *ctx,
                     TasrToken **toks_out, size_t *n_toks_out);
/* Greedy decode + optional EOU probability on encoder output. */
int tasr_core_head_on(const TasrCoreModel *m, const TasrExec *ex, const float *enc, size_t te,
                      size_t lang_idx, TasrToken **toks_out, size_t *n_toks_out,
                      int *has_p_out, float *p_out);

/* Streaming encoder + greedy decoder. */
TasrCoreStream *tasr_core_stream_new(const TasrCoreModel *m, size_t lang_idx);
void            tasr_core_stream_free(TasrCoreStream *st);
int             tasr_core_stream_accept(TasrCoreStream *st, const TasrExec *ex, const float *pcm, size_t n,
                                        TasrToken **toks_out, size_t *n_toks_out);
int             tasr_core_stream_finish(TasrCoreStream *st, const TasrExec *ex,
                                        TasrToken **toks_out, size_t *n_toks_out);

/* Top-level TasrModels container shared between tinyasr_session.c & public API. */
struct TasrModels {
    TasrCoreModel *asr;
    TasrVad       *vad;
    TasrPara      *para;
    TasrExec       exec;
};
