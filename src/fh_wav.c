/* Wav2Vec2 base-960h with FlashHead's interpolation before projection.
   Time-major activations throughout. The CTC head is intentionally unused. */
#include "flashhead.h"
#include "platform.h"
#include "kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { T=200, D=768, CHANNELS=512, HEADS=12, HD=64, FF=3072, GROUP=48, K=128 };

static float gelu(float x) { return 0.5f*x*(1+erff(x*0.7071067811865475f)); }

static int affine(FH *f, float *out, const float *x, const char *prefix, int in, int width) {
    char w[160], b[160];
    snprintf(w,sizeof w,"wav.wav2vec2.%s.weight",prefix);
    snprintf(b,sizeof b,"wav.wav2vec2.%s.bias",prefix);
    return fh_linear(f,out,x,w,b,T,in,width);
}

static int normalize(FH *f, float *x, int rows, int width, const char *prefix, int group) {
    char name[160];
    float w[D], b[D];
    snprintf(name,sizeof name,"wav.wav2vec2.%s.weight",prefix);
    if (fh_read(f,name,w,width)) return -1;
    snprintf(name,sizeof name,"wav.wav2vec2.%s.bias",prefix);
    if (fh_read(f,name,b,width)) return -1;
    /* First convolution uses GroupNorm with one group per channel, over
       the time axis. LayerNorm elsewhere reduces each time row instead. */
    int n=group ? rows : width;
    for (int i=0; i<(group ? width : rows); ++i) {
        float *base=x+(group ? i : i*width);
        int stride=group ? width : 1;
        double mean=0, var=0;
        for (int j=0; j<n; ++j) mean+=base[j*stride];
        mean/=n;
        for (int j=0; j<n; ++j) {
            double diff=base[j*stride]-mean;
            var+=diff*diff;
        }
        float scale=1/sqrtf((float)(var/n)+1e-5f);
        for (int j=0; j<n; ++j) {
            int c=group ? i : j;
            base[j*stride]=(base[j*stride]-(float)mean)*scale*w[c]+b[c];
        }
    }
    return 0;
}

static int frontend(FH *f, const float *pcm, float *hidden) {
    static const int kernels[]={10,3,3,3,3,2,2}, strides[]={5,2,2,2,2,2,2};
    int t=FH_AUDIO_SAMPLES, channels=1;
    double mean=0, var=0;
    for (int i=0; i<t; ++i) mean+=pcm[i];
    mean/=t;
    for (int i=0; i<t; ++i) {
        double d=pcm[i]-mean;
        var+=d*d;
    }
    float inv=1/sqrtf((float)(var/t)+1e-7f);
    float *x=fh_alloc(f, t*sizeof(float)), *y=NULL, *col=NULL;
    if (!x) goto oom;
    for (int i=0; i<t; ++i) x[i]=(pcm[i]-(float)mean)*inv;
    for (int l=0; l<7; ++l) {
        char name[96];
        snprintf(name,sizeof name,"wav.wav2vec2.feature_extractor.conv_layers.%d.conv.weight",l);
        int k=kernels[l], stride=strides[l], nt=(t-k)/stride+1;
        int tile=nt<1024 ? nt : 1024;
        y=fh_alloc(f, (size_t)nt*CHANNELS*sizeof(float));
        col=fh_alloc(f, (size_t)tile*channels*k*sizeof(float));
        if (!y || !col) goto oom;
        for (int first=0; first<nt; first+=tile) {
            int count=nt-first<tile ? nt-first : tile;
            for (int q=0; q<count; ++q)
                for (int c=0; c<channels; ++c)
                    for (int z=0; z<k; ++z)
                        col[(q*channels+c)*k+z]=x[((first+q)*stride+z)*channels+c];
            if (fh_linear(f,y+first*CHANNELS,col,name,NULL,count,channels*k,CHANNELS)) goto fail;
        }
        fh_free(col); col=NULL;
        fh_free(x); x=y; y=NULL;
        t=nt; channels=CHANNELS;
        if (!l && normalize(f,x,t,channels,"feature_extractor.conv_layers.0.layer_norm",1)) goto fail;
        for (int i=0; i<t*channels; ++i) x[i]=gelu(x[i]);
        fh_progress(f,"Audio features",l+1,20);
    }
    /* The pinned audio_analysis/torch_utils.py sets align_corners=True.
       For this exact input length, 399 -> 200 selects every second row. */
    if (t!=2*T-1) { fh_fail(f,"unexpected Wav2Vec2 convolution length"); goto fail; }
    for (int i=1; i<T; ++i) memcpy(x+i*CHANNELS,x+2*i*CHANNELS,CHANNELS*sizeof(float));
    if (normalize(f,x,T,CHANNELS,"feature_projection.layer_norm",0) ||
        affine(f,hidden,x,"feature_projection.projection",CHANNELS,D)) goto fail;
    fh_free(x);
    return 0;
oom:
    fh_fail(f,"Wav2Vec2 feature allocation failed");
fail:
    fh_free(col); fh_free(y); fh_free(x);
    return -1;
}

static int positional(FH *f, float *h) {
    /* Weight normalization leaves the kernel axis independent. Each of the
       16 channel groups sees 48 inputs, with the final padding row cropped. */
    float gain[K], bias[D];
    double squares[K]={0};
    float *weights=fh_alloc(f, D*GROUP*K*sizeof(float));
    float *input=fh_zero(f, T*GROUP*K,sizeof(float)), *output=fh_alloc(f, T*GROUP*sizeof(float));
    if (!weights || !input || !output) { fh_fail(f,"Wav2Vec2 position allocation failed"); goto fail; }
    if (fh_read(f,"wav.wav2vec2.encoder.pos_conv_embed.conv.weight_v",weights,D*GROUP*K) ||
        fh_read(f,"wav.wav2vec2.encoder.pos_conv_embed.conv.weight_g",gain,K) ||
        fh_read(f,"wav.wav2vec2.encoder.pos_conv_embed.conv.bias",bias,D)) goto fail;
    for (int i=0; i<D*GROUP*K; ++i) squares[i%K]+=(double)weights[i]*weights[i];
    for (int k=0; k<K; k++) {
        if (!(squares[k]>0)) { fh_fail(f,"invalid Wav2Vec2 positional weights"); goto fail; }
        gain[k]/=sqrtf((float)squares[k]);
    }
    for (int i=0; i<D*GROUP*K; ++i) weights[i]*=gain[i%K];
    for (int g=0; g<D; g+=GROUP) {
        for (int q=0; q<T; q++)
            for (int c=0; c<GROUP; c++)
                for (int k=0; k<K; k++) {
                    int ti=q+k-K/2;
                    if (ti>=0 && ti<T) input[(q*GROUP+c)*K+k]=h[ti*D+g+c];
                }
        if (fh_matmul(f,output,input,weights+g*GROUP*K,bias+g,T,GROUP*K,GROUP)) goto fail;
        for (int i=0; i<T; ++i)
            for (int c=0; c<GROUP; ++c) h[i*D+g+c]+=gelu(output[i*GROUP+c]);
    }
    fh_free(input); fh_free(output); fh_free(weights);
    return normalize(f,h,T,D,"encoder.layer_norm",0);
fail:
    fh_free(input); fh_free(output); fh_free(weights);
    return -1;
}

int fh_wav2vec(FH *f, const float *pcm, float *features) {
    if (!pcm || !features) return fh_fail(f,"invalid Wav2Vec2 inputs");
    float *h=fh_alloc(f, T*D*sizeof(float));
    if (!h) return fh_fail(f,"Wav2Vec2 allocation failed");
    fh_progress(f,"Audio features",0,20);
    if (frontend(f,pcm,h) || positional(f,h)) { fh_free(h); return -1; }
    fh_progress(f,"Audio features",8,20);
    float *qkv=fh_alloc(f, 3*T*D*sizeof(float)), *att=fh_alloc(f, T*D*sizeof(float)), *ff=fh_alloc(f, T*FF*sizeof(float));
    if (!qkv || !att || !ff) { fh_fail(f,"Wav2Vec2 encoder allocation failed"); goto fail; }
    for (int l=0; l<12; ++l) {
        char p[96];
        for (int z=0; z<3; z++) {
            snprintf(p,sizeof p,"encoder.layers.%d.attention.%c_proj",l,"qkv"[z]);
            if (affine(f,qkv+z*T*D,h,p,D,D)) goto fail;
        }
        snprintf(p,sizeof p,"encoder.layers.%d.attention.out_proj",l);
        char weight[160], bias[160];
        snprintf(weight,sizeof weight,"wav.wav2vec2.%s.weight",p);
        snprintf(bias,sizeof bias,"wav.wav2vec2.%s.bias",p);
        int projected=fh_attention_project(f,qkv,qkv,qkv+T*D,qkv+2*T*D,
                                           1,T,T,HEADS,HD,weight,bias);
        if (projected<0) goto fail;
        if (projected>0) {
            if (fh_attention_cpu(f,att,qkv,qkv+T*D,qkv+2*T*D,T,D,HEADS,HD)) goto fail;
            if (affine(f,qkv,att,p,D,D)) goto fail;
        }
        for (int i=0; i<T*D; i++) h[i]+=qkv[i];
        snprintf(p,sizeof p,"encoder.layers.%d.layer_norm",l);
        if (normalize(f,h,T,D,p,0)) goto fail;
        snprintf(p,sizeof p,"encoder.layers.%d.feed_forward.intermediate_dense",l);
        if (affine(f,ff,h,p,D,FF)) goto fail;
        for (int i=0; i<T*FF; i++) ff[i]=gelu(ff[i]);
        snprintf(p,sizeof p,"encoder.layers.%d.feed_forward.output_dense",l);
        if (affine(f,att,ff,p,FF,D)) goto fail;
        for (int i=0; i<T*D; i++) h[i]+=att[i];
        snprintf(p,sizeof p,"encoder.layers.%d.final_layer_norm",l);
        if (normalize(f,h,T,D,p,0)) goto fail;
        for (int i=0; i<T; i++) memcpy(features+i*FH_EMBED+l*D,h+i*D,D*sizeof(float));
        fh_progress(f,"Audio features",9+l,20);
    }
    fh_free(h); fh_free(qkv); fh_free(att); fh_free(ff);
    return 0;
fail:
    fh_free(h); fh_free(qkv); fh_free(att); fh_free(ff);
    return -1;
}
