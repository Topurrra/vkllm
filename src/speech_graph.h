#pragma once
#include "v5_tensors.h"
#include "operations/public/speech_projection.h"
typedef struct Gpu Gpu;
typedef struct SpeechGraph SpeechGraph;
typedef enum { SG_UNKNOWN, SG_FASTCONFORMER, SG_GIGAAM, SG_OMNIVOICE } SpeechFamily;
/* Peeks at identity only. Every family validates again on the live mapping. */
SpeechFamily sg_identify(const char *path);
SpeechGraph *sg_open(const char *path,SpeechFamily family,char *err,int errn);
void sg_close(SpeechGraph *g);
void sg_begin(SpeechGraph *g,Gpu **gpu,const SpeechProjectionOps *ops,int fallback,
              int (*cancel)(void *),void *ctx,char *err,int errn);
int sg_end(SpeechGraph *g);
int sg_utf8_next(const char **p);
int sg_has_control(SpeechGraph *g,const char *text);
int sg_read_pieces(const float *src,unsigned char *dst,int count,int width);
const V5Tensor *sg_tensor(SpeechGraph *g,const char *name);
const float *sg_weight(SpeechGraph *g,const char *name); /* F32 or NULL, package directory validated */
int sg_project(SpeechGraph *g,const float *x,float *y,int rows,int in,int out,
               const float *w,const float *bias); /* immutable row-major w[out,in], optional bias, 0 success */
int sg_stop(SpeechGraph *g); /* nonzero if cancelled or failed */
int sg_fail(SpeechGraph *g,const char *format,...); /* first error wins, returns -1 */
const char *sg_piece(SpeechGraph *g,int id); /* GigaAM, leading U+2581 already replaced with space */
int sg_tokenize(SpeechGraph *g,const char *utf8,int **ids,int *count); /* OmniVoice, caller frees, exact special tokens, no automatic BOS/EOS */
