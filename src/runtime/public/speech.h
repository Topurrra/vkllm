#pragma once

#include <stddef.h>

typedef struct SpeechSession SpeechSession;
typedef int (*SpeechCancel)(void *ctx);

typedef struct {
    const char *model, *language;
    const char *context_bias;
    unsigned seed;
    int beam; /* 0 = default (4), 1 = greedy, 2..16 = beam width */
    int synthesis;
    int gpu; /* 0 CPU, 1 Auto, -1 require Vulkan */
    int device, threads; /* -1 unpinned device, 0 automatic threads */
} SpeechOptions;

typedef struct {
    const char *model, *language;
    int synthesis, full_context, auto_language, partial, is_tinyasr;
} SpeechSessionInfo;

typedef enum {
    SPEECH_OK,
    SPEECH_INVALID_AUDIO,
    SPEECH_INVALID_TEXT,
    SPEECH_CANCELLED,
    SPEECH_INFERENCE_FAILED
} SpeechResult;

/* Options are validated by the caller. The session borrows the language for
   its lifetime and owns loaded models and its optional GPU. Serialize calls.
   Error buffers are writable with a positive capacity. */
SpeechSession *speech_session_open(const SpeechOptions *options,char *err,int cap);
void speech_session_close(SpeechSession *session);
const SpeechSessionInfo *speech_session_info(const SpeechSession *session);

/* Use with a recognition session. Successful transcripts use the same JSON
   format for the CLI and HTTP API. A failed call leaves *json NULL. */
SpeechResult speech_session_transcribe(SpeechSession *session,const void *audio,size_t bytes,
                                       int partial,int wav,char **json,char *err,int cap,
                                       SpeechCancel cancel,void *ctx);
void speech_transcript_free(char *json);
int speech_synthesis_input_valid(const char *text);
/* Use with a synthesis session. The caller frees the WAV, including on
   cancellation after synthesis. */
SpeechResult speech_session_synthesize(SpeechSession *session,const char *text,unsigned char **wav,size_t *bytes,
                                       char *err,int cap,SpeechCancel cancel,void *ctx);
void speech_session_report_turn_end(const SpeechSession *session);

/* Offline TinyASR self-test (--asr-check [MODELS_DIR]). Returns 0 on pass. */
int speech_asr_selftest(const char *models_dir,char *err,int cap);
