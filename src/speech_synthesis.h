#pragma once
#include "speech_graph.h"

int speech_synth_text_valid(const char *text);
int speech_synthesize(SpeechGraph *g,const char *text,unsigned seed,unsigned char **wav,size_t *length);
