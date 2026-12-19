#ifndef VKLLM_SPEECH_SHERPA_H
#define VKLLM_SPEECH_SHERPA_H

#include <stddef.h>

typedef struct speech_sherpa speech_sherpa;
typedef enum { SPEECH_SHERPA_OK = 0, SPEECH_SHERPA_INVALID_AUDIO = -1,
               SPEECH_SHERPA_FAILURE = -2 } SpeechSherpaStatus;

/* Load the exact supported CPU runtime from a trusted absolute path and open
   the pinned Nemotron bundle for language en or ru. */
speech_sherpa *speech_sherpa_open(const char *library_path, const char *model_dir,
                                 const char *language, char *error, size_t error_size);
/* Borrow prepared 16 kHz mono samples. Caller serializes operations on
   a recognizer and frees the returned text. A partial uses up to the last 4 s. */
SpeechSherpaStatus speech_sherpa_transcribe(speech_sherpa *recognizer, const float *audio,
                                           int samples, int partial, char **text,
                                           char *error, size_t error_size,
                                           int (*cancel)(void *),void *ctx);
void speech_sherpa_close(speech_sherpa *recognizer);

#endif
