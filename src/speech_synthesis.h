#pragma once
#include "speech_graph.h"
#include "http_service.h"

int speech_synthesize(SpeechGraph *g,const char *text,unsigned seed,unsigned char **wav,size_t *length);
void speech_synthesis_http(SpeechGraph *g,HttpExchange *x,unsigned seed,const char *body,size_t n);
int speech_write_wav(const char *path,const unsigned char *wav,size_t bytes);
