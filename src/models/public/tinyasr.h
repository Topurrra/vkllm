#pragma once
/* Public native C23 TinyASR model interface for runtime/speech.c and CLI --asr-check.
 * Supports all 38 TZF1..TZF7 bundles (75 languages: Zipformer2 + Zapformer v10),
 * Silero VAD v5/v6, 78-language tinylid, TPAR4 paragraphing, hotword context biasing,
 * constant-RAM sliding-window file transcription, and live 320 ms dual-pass streaming. */

#include "operations/public/tinyasr_kernels.h"
#include <stddef.h>
#include <stdint.h>

typedef struct TasrModels  TasrModels;
typedef struct TasrFile    TasrFile;
typedef struct TasrSession TasrSession;
typedef struct TasrLid     TasrLid;

typedef struct {
    char *text;
    float start;
    float end;
    int   join;
} TasrWord;

enum {
    TASR_EV_COMMIT  = 0,
    TASR_EV_REPLACE = 1,
    TASR_EV_PARTIAL = 2,
    TASR_EV_EOU     = 3
};

typedef struct {
    int       type;
    TasrWord *words;      /* COMMIT / REPLACE, or open[] for PARTIAL */
    size_t    n_words;
    TasrWord *tail;       /* tail[] for PARTIAL */
    size_t    n_tail;
    float     eou_at;     /* EOU timestamp (s) */
    float     eou_p;      /* EOU probability */
} TasrEvent;

/* Load .tzf[.gz] + optional silero_vad.onnx[.gz] + optional tinypar.tpar[.gz].
 * If vad_path is NULL, built-in RMS energy VAD fallback is used (Silero VAD is strongly recommended). */
TasrModels *tasr_models_open(const char *asr_path, const char *vad_path, const char *para_path,
                             TasrParallelFn par, void *par_user, int threads,
                             char *err, size_t cap);
void        tasr_models_close(TasrModels *m);
uint32_t    tasr_models_lang_count(const TasrModels *m);
const char *tasr_models_lang(const TasrModels *m, uint32_t idx);
int         tasr_models_has_lang(const TasrModels *m, const char *lang);
int         tasr_models_has_vad(const TasrModels *m);
int         tasr_models_has_para(const TasrModels *m);
uint32_t    tasr_models_chunk_ms(const TasrModels *m);

/* Spoken language identification (tinylid.bin[.gz] + optional silero_vad.onnx[.gz]). */
TasrLid    *tasr_lid_open(const char *lid_path, const char *vad_path,
                          TasrParallelFn par, void *par_user, int threads,
                          char *err, size_t cap);
void        tasr_lid_close(TasrLid *lid);
uint32_t    tasr_lid_num_langs(const TasrLid *lid);
const char *tasr_lid_lang(const TasrLid *lid, uint32_t idx);
int         tasr_lid_predict(const TasrLid *lid, const float *pcm, size_t n, uint32_t sample_rate,
                             int exact_30s, float *probs_out);
/* Returns 1 if speech detected (writes best candidate into lang_out), 0 if no speech, -1 on error. */
int         tasr_lid_detect(const TasrLid *lid, const float *pcm16k, size_t n,
                            const char *candidates, char *lang_out, size_t lang_cap, float *prob_out);

/* Chunked constant-RAM full-context file transcriber. */
TasrFile   *tasr_file_new(const TasrModels *m, const char *lang, int beam, char *err, size_t cap);
void        tasr_file_set_context(TasrFile *f, const char *title, const char *desc,
                                  const char *caption, float score);
void        tasr_file_push(TasrFile *f, const float *pcm, size_t n);
void        tasr_file_finish(TasrFile *f);
/* Yields next piece of words. Returns 1 if piece returned, 0 if need more audio / EOF, -1 on error. */
int         tasr_file_next(TasrFile *f, TasrWord **words_out, size_t *n_words_out);
float       tasr_file_progress(const TasrFile *f);
float       tasr_file_position(const TasrFile *f);
void        tasr_file_free(TasrFile *f);

/* Live dual-pass streaming session (320 ms streaming + pause re-decode + neural EOU). */
TasrSession *tasr_session_new(const TasrModels *m, const char *lang, int beam, int low_cpu,
                              char *err, size_t cap);
void         tasr_session_set_context(TasrSession *s, const char *title, const char *desc,
                                      const char *caption, float score);
int          tasr_session_push(TasrSession *s, const float *pcm, size_t n,
                               TasrEvent **ev_out, size_t *n_ev_out);
int          tasr_session_finish(TasrSession *s, TasrEvent **ev_out, size_t *n_ev_out);
void         tasr_session_free(TasrSession *s);

void         tasr_words_free(TasrWord *words, size_t n);
void         tasr_events_free(TasrEvent *ev, size_t n);

/* Convenience whole-buffer helper (used by runtime/speech.c for WAV/PCM requests).
 * partial_mode == 0: full-context chunked Transcription (beam=4 default);
 * partial_mode != 0: live Session streaming pass returning final+open text and last EOU prob. */
int tasr_transcribe_pcm(const TasrModels *m, const char *lang, int beam, const char *ctx_bias,
                        int partial_mode, const float *pcm16k, size_t n,
                        TasrWord **words_out, size_t *n_words_out, float *eou_prob_out,
                        int (*cancel)(void *), void *cancel_ctx, char *err, size_t cap);

/* Join TasrWord[] into a single UTF-8 string (respecting word.join and \n / \n\n paragraph breaks). */
char *tasr_words_join(const TasrWord *words, size_t n);

/* Offline self-test (--asr-check [models_dir]). Returns 0 on pass, nonzero on fail. */
int tasr_selftest(const char *models_dir, TasrParallelFn par, void *par_user, int threads,
                  char *err, size_t cap);
