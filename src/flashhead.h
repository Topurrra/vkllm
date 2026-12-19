/* FlashHead, one request at a time. All tensors are row-major.
   Video/latent buffers use channels last [time, height, width, channels].
   Tensor names are wav./dit./vae. followed by the original checkpoint key. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "conv3d.h"
typedef struct FH FH;
enum { FH_FRAMES=33, FH_HISTORY=9, FH_SIDE=512, FH_RATE=16000, FH_FPS=25,
       FH_AUDIO_SAMPLES=128000, FH_EMBED=12*768 };
/* Pinned source conversion and matching full directory schema are required.
   The directory fingerprint does not authenticate the weight payloads. */
typedef struct {
    const char *name, *family;
    int count;
    uint64_t schema;
    int stride, side, channels, patch, vae_reserve_mib;
    int (*reference)(FH *, const float *, float *);
    int (*encode)(FH *, const float *, int, float *);
    int (*decode)(FH *, const float *, float *);
} FHGraph;
const FHGraph *fh_graph(const FH *f);
static inline int fh_latent_size(const FHGraph *g) { return g->side*g->side*g->channels; }
static inline int fh_latent_frames(const FHGraph *g) { return 1+(FH_FRAMES-1)/g->stride; }
static inline int fh_step(const FHGraph *g) { return FH_FRAMES-g->stride-1; }
typedef struct { uint64_t host, attention, ffn; } FHDiTCost;
FHDiTCost fh_dit_cost(const FHGraph *g);
int fh_segmented(const FH *f);
void *fh_alloc(FH *f, size_t bytes);
void *fh_zero(FH *f, size_t count, size_t bytes);
void *fh_resize(FH *f, void *ptr, size_t bytes);
void fh_free(void *ptr);
#include "v5_tensors.h"
typedef V5Tensor FHTensor;
/* Every fallible op returns 0 on success, -1 on error. First error persists. */
int fh_fail(FH *f, const char *fmt, ...);
int fh_cancelled(FH *f);
void fh_progress_reset(FH *f);
typedef enum { FH_CHUNK_START, FH_DECODE_START, FH_DECODE_DONE, FH_CHUNK_DONE } FHEvent;
void fh_chunk(FH *f,FHEvent event,int chunk,int total);
void fh_progress(FH *f,const char *stage,int completed,int total);
int fh_reference_cached(FH *f,const float *rgb,float *reference);
/* Optional accelerators return 1 to use the existing path. */
int fh_conv3d(FH *f,float *dst,const float *src,const char *weight,const char *bias,const Conv3D *shape);
int fh_attention_project(FH *f,float *dst,const float *q,const float *k,const float *v,
                         int groups,int queries,int keys,int heads,int dim,const char *weight,const char *bias);
/* Noncausal self attention. q/k/v can be separate or three slices of the
   same interleaved row. Destination is dense and independent. */
int fh_attention_cpu(FH *f,float *out,const float *q,const float *k,const float *v,
                     int rows,int stride,int heads,int dim);
int fh_gelu_ffn(FH *f,float *dst,const float *src,int rows,int width,int hidden,
                const char *up,const char *up_bias,const char *down,const char *down_bias);
const FHTensor *fh_tensor(FH *f,const char *name);
float fh_value(const FHTensor *t, size_t i);
/* Exactly n weights. Destination is caller-owned. */
int fh_read(FH *f,const char *name,float *dst,size_t n);
/* y[rows,out] = x[rows,in] @ w[out,in]^T + optional bias[out].
   Weight rank >=2 allowed, contiguous dimensions after output flatten to in.
   Names have full suffix including .weight or .bias. No aliasing. */
int fh_linear(FH *f,float *y,const float *x,const char *weight,const char *bias,
              int rows,int in,int out);
/* Same layout with caller-supplied F32 weights. */
int fh_matmul(FH *f,float *y,const float *x,const float *w,const float *b,
              int rows,int in,int out);
float fh_randn(FH *f);
float fh_posterior_noise(FH *f);
/* Audio features [200,12,768], frame-major. */
int fh_wav2vec(FH *f,const float *pcm,float *features);
/* Latents use graph-specific [time,height,width,channels]. Motion has one
   or two latent frames. Input features are the entire [200,12,768] cache. */
int fh_denoise(FH *f,const float *features,const float *reference,const float *motion,
               int motion_count,float *latent);
/* Lite VAE. Input frames in [-1,1], count 33 or 9. Decode returns 33 raw RGB frames. */
int fh_vae_encode(FH *f,const float *rgb,int frames,float *latent);
/* Encode the repeated portrait once, then sample five distinct latent frames. */
int fh_vae_reference(FH *f,const float *portrait,float *latent);
int fh_vae_decode(FH *f,const float *latent,float *rgb);
int fh_color(FH *f,float *rgb,const float *portrait);
void fh_seed(FH *f,int seed);
int fh_render(FH *f,const char *portrait,const char *audio,const char *video,int seed);

int fh_cli(int argc,char **argv);
