#pragma once
#include "speech_graph.h"

enum { OMNIVOICE_CODEBOOKS = 8, OMNIVOICE_MAX_FRAMES = 750 };

/* Georgian voice design. Returns caller-owned [frames][8] codes in [0, 1023].
   A successful call returns 0. A failure leaves the output empty.
   -2 signals unsupported text or estimated duration, -1 a graph error. */
int omnivoice_generate(SpeechGraph *g,const char *text,unsigned seed,int **codes,int *frames);
