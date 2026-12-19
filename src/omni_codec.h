#pragma once
#include "speech_graph.h"

/* Decode frame-major [frames][8] codes to mono, 24 kHz F32 PCM.
   Returns 0 on success. The caller frees *pcm. */
int omni_codec_decode(SpeechGraph *g, const int *codes, int frames,
                      float **pcm, int *samples);
