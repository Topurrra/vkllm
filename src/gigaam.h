#pragma once

typedef struct SpeechGraph SpeechGraph;

/* Formatted full-context GigaAM Multilingual v2 on 16 kHz mono PCM.
   Supported language tags are ka, en, and ru. The caller frees successful *text. */
int gigaam_transcribe(SpeechGraph *g, const float *pcm, int samples,
                      const char *language, char **text);
