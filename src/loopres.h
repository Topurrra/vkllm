/* A required graph is admitted only after its complete record is recognized.
   Physical layer numbers select weights. Visit indices select mutable state. */
#pragma once
#include "formats/public/vklm_format.h"
#include "platform.h"

typedef struct LoopRes LoopRes;
int loopres_header(const MappedFile *file, VkllmHeader *header);
LoopRes *loopres_open(const VkllmHeader *header, const MappedFile *file, int rows);
int loopres_validate(const LoopRes *graph, int stored_layers);
int loopres_visits(const LoopRes *graph);
int loopres_layer(const LoopRes *graph, int visit);
int loopres_before(LoopRes *graph, int visit, float *hidden, int rows);
void loopres_close(LoopRes *graph);
