#pragma once
#include "operations/public/layer_graph.h"
#include "formats/public/vklm_format.h"

/* The graph declares tensor names and math. The loader retains the mapping,
   resolves aliases and validates every required matrix before use. */
typedef struct {
    void *source;
    const int *c;
    int HCn, gemma, short_conv, scalar_gate, muse, nemochonk;
    QMat (*matrix)(void *, const char *, int);
    const float *(*vector)(void *, const char *);
    int (*has)(void *, const char *);
} DecoderWeights;

void decoder_hc(const DecoderWeights *, HyperConn *, const char *, int);
void decoder_layer(const DecoderWeights *, Layer *, const char *, int);
