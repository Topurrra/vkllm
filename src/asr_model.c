/* Full-context inference for the pinned Georgian NeMo FastConformer RNN-T.
   Activations are time-major except the temporary spatial convolution grid. */
#include "asr_model.h"
#include "speech_graph.h"
#include "speech_rnnt.h"
#include "v5_tensors.h"
#include "tensor_projection.h"
#include "gpu.h"
#include "kernels.h"
#include "platform.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MEL=80, WINDOW=400, FFT=512, HOP=160, DIM=512, HEADS=8, HD=64,
       CONV=256, FF=2048, BLOCKS=17, PRED=640, VOCAB=1024, TOK_BYTES=64,
       SYMBOLS=10, TENSORS=689, MAX_SAMPLES=30*16000 };
#define SCHEMA UINT64_C(0x05aab59c2aa3217ae)

struct AsrFastConformer {
    MappedFile map;
    V5Tensor weights[TENSORS];
    unsigned char pieces[VOCAB][TOK_BYTES];
};

static int fail(char *err, int errn, const char *message) {
    if (err && errn>0) snprintf(err,(size_t)errn,"%s",message);
    return -1;
}

static int directory(AsrFastConformer *m) {
    if (m->map.size<64) return -1;
    const char *family=!memcmp(m->map.base+12,"AS02",4) ? "AS02" : "AS01";
    return v5_directory(m->map.base,m->map.size,family,TENSORS,SCHEMA,0,m->weights);
}

int asr_fastconformer_conversational(const AsrFastConformer *model) {
    return !memcmp(model->map.base+12,"AS01",4);
}

static const float *tensor(const AsrFastConformer *m,const char *name) {
    const V5Tensor *t=v5_lookup(m->map.base,m->weights,TENSORS,name);
    return t ? (const float *)t->data : NULL;
}


static int validate_weights(const AsrFastConformer *m);

AsrFastConformer *asr_fastconformer_open(const char *path, char *err, int errn) {
    AsrFastConformer *m=calloc(1,sizeof *m);
    if (!m) {
        fail(err,errn,"cannot allocate FastConformer model");
        return NULL;
    }
    if (!path || map_file(path,&m->map)) {
        fail(err,errn,"cannot map FastConformer model");
        free(m);
        return NULL;
    }
    if (directory(m) || validate_weights(m)) goto invalid;
    const float *pieces=tensor(m,"tokenizer.utf8");
    if (sg_read_pieces(pieces,&m->pieces[0][0],VOCAB,TOK_BYTES)) goto invalid;
    return m;
invalid:
    fail(err,errn,"invalid Georgian FastConformer AS01 or AS02 package");
    asr_fastconformer_close(m);
    return NULL;
}

void asr_fastconformer_close(AsrFastConformer *m) {
    if (!m) return;
    unmap_file(&m->map);
    free(m);
}

typedef struct { const char *name; size_t count; } WeightSpec;

#define AFFINE_SPEC(name, in, out) {name ".weight",(size_t)(in)*(out)}, {name ".bias",out}
#define VECTOR_SPEC(name) AFFINE_SPEC(name,1,DIM)
static const WeightSpec global_weights[]={
    {"preprocessor.featurizer.window",WINDOW},
    {"preprocessor.featurizer.fb",MEL*(FFT/2+1)},
    AFFINE_SPEC("encoder.pre_encode.conv.0",9,CONV),
    AFFINE_SPEC("encoder.pre_encode.conv.2",9,CONV),
    AFFINE_SPEC("encoder.pre_encode.conv.3",CONV,CONV),
    AFFINE_SPEC("encoder.pre_encode.conv.5",9,CONV),
    AFFINE_SPEC("encoder.pre_encode.conv.6",CONV,CONV),
    AFFINE_SPEC("encoder.pre_encode.out",CONV*(MEL/8),DIM),
    {"decoder.prediction.embed.weight",(VOCAB+1)*PRED},
    {"decoder.prediction.dec_rnn.lstm.weight_ih_l0",4*PRED*PRED},
    {"decoder.prediction.dec_rnn.lstm.weight_hh_l0",4*PRED*PRED},
    {"decoder.prediction.dec_rnn.lstm.bias_ih_l0",4*PRED},
    {"decoder.prediction.dec_rnn.lstm.bias_hh_l0",4*PRED},
    AFFINE_SPEC("joint.enc",DIM,PRED),
    AFFINE_SPEC("joint.pred",PRED,PRED),
    AFFINE_SPEC("joint.joint_net.2",PRED,VOCAB+1),
    {"tokenizer.utf8",VOCAB*TOK_BYTES}
};
static const WeightSpec layer_weights[]={
    VECTOR_SPEC("norm_feed_forward1"),
    AFFINE_SPEC("feed_forward1.linear1",DIM,FF),
    AFFINE_SPEC("feed_forward1.linear2",FF,DIM),
    VECTOR_SPEC("norm_self_att"),
    {"self_attn.pos_bias_u",DIM}, {"self_attn.pos_bias_v",DIM},
    AFFINE_SPEC("self_attn.linear_q",DIM,DIM),
    AFFINE_SPEC("self_attn.linear_k",DIM,DIM),
    AFFINE_SPEC("self_attn.linear_v",DIM,DIM),
    AFFINE_SPEC("self_attn.linear_out",DIM,DIM),
    {"self_attn.linear_pos.weight",DIM*DIM},
    VECTOR_SPEC("norm_conv"),
    AFFINE_SPEC("conv.pointwise_conv1",DIM,2*DIM),
    AFFINE_SPEC("conv.depthwise_conv",9,DIM),
    AFFINE_SPEC("conv.pointwise_conv2",DIM,DIM),
    VECTOR_SPEC("conv.batch_norm"),
    {"conv.batch_norm.running_mean",DIM},
    {"conv.batch_norm.running_var",DIM},
    VECTOR_SPEC("norm_feed_forward2"),
    AFFINE_SPEC("feed_forward2.linear1",DIM,FF),
    AFFINE_SPEC("feed_forward2.linear2",FF,DIM),
    VECTOR_SPEC("norm_out")
};
#undef VECTOR_SPEC
#undef AFFINE_SPEC
#define SPEC_COUNT(table) (sizeof(table)/sizeof((table)[0]))
_Static_assert(SPEC_COUNT(global_weights)+BLOCKS*SPEC_COUNT(layer_weights)==TENSORS,
               "AS01 tensor contract must cover the full package");

static int validate_weights(const AsrFastConformer *m) {
    for (size_t i=0; i<SPEC_COUNT(global_weights); ++i) {
        const V5Tensor *t=v5_lookup(m->map.base,m->weights,TENSORS,global_weights[i].name);
        if (!t || t->half || t->n!=global_weights[i].count) return -1;
    }
    for (int layer=0; layer<BLOCKS; ++layer)
        for (size_t i=0; i<SPEC_COUNT(layer_weights); ++i) {
            char name[96];
            snprintf(name,sizeof name,"encoder.layers.%d.%s",layer,layer_weights[i].name);
            const V5Tensor *t=v5_lookup(m->map.base,m->weights,TENSORS,name);
            if (!t || t->half || t->n!=layer_weights[i].count) return -1;
        }
    return 0;
}
#undef SPEC_COUNT

typedef struct {
    AsrFastConformer *model;
    Gpu *gpu;
    char *err;
    int errn;
    GpuOpCancel cancel;
    void *ctx;
    int device_failed, accelerated, reference;
} Run;

static int project(void *ctx, const float *x, float *y, int rows, int in, int out,
                   const float *w, const float *bias) {
    Run *r=ctx;
    if (!w) return fail(r->err,r->errn,"missing FastConformer projection weights");
    if (r->cancel && r->cancel(r->ctx)) return fail(r->err,r->errn,"transcription cancelled");
    size_t weight_bytes,output_bytes;
    if (!x || !y || projection_f32_bytes(rows,in,out,&weight_bytes,&output_bytes)!=PROJECTION_OK ||
        (uint64_t)rows*out>INT_MAX || (uint64_t)rows*in>INT_MAX || (uint64_t)in*out>INT_MAX)
        return fail(r->err,r->errn,"invalid or overflowing FastConformer projection");
    (void)weight_bytes; (void)output_bytes;
    V5Tensor weight={.data=w};
    Projection p={&weight,x,y,rows,in,out};
    int status=1;
    if (r->gpu && rows>=8 && !(in%4)) {
        status=gpu_project(r->gpu,w,0,1,x,y,rows,in,out,0,r->cancel,r->ctx,r->err,r->errn);
        if (status<0 || (!status && projection_check(&p))) {
            if (r->cancel && r->cancel(r->ctx)) return fail(r->err,r->errn,"transcription cancelled");
            r->device_failed=1;
            if (status<0) return -1;
            return fail(r->err,r->errn,"FastConformer Vulkan projection disagrees with CPU");
        }
    }
    if (status>0) {
        ProjectionStatus cpu_status=projection_cpu_cancel(&p,r->cancel,r->ctx);
        if (cpu_status==PROJECTION_CANCELLED)
            return fail(r->err,r->errn,"transcription cancelled");
        if (cpu_status!=PROJECTION_OK)
            return fail(r->err,r->errn,"invalid FastConformer CPU projection shape");
        ++r->reference;
    }
    else ++r->accelerated;
    return projection_finish(&p,bias) ? fail(r->err,r->errn,"non-finite FastConformer projection") : 0;
}

static const float *layer_tensor(const Run *r, const char *prefix, const char *suffix) {
    char name[96];
    snprintf(name,sizeof name,"%s%s",prefix,suffix);
    return tensor(r->model,name);
}

static int affine(Run *r, const float *x, float *y, int rows, int in, int out,
                  const char *prefix, const char *name, int use_bias) {
    char base[85];
    snprintf(base,sizeof base,"%s%s",prefix,name);
    return project(r,x,y,rows,in,out,layer_tensor(r,base,".weight"),
                   use_bias ? layer_tensor(r,base,".bias") : NULL);
}

static void power_spectrum(const float *signal, int samples, int frame, const float *window,
                           const float *tw_r, const float *tw_i, float *power) {
    float real[FFT]={0}, imag[FFT]={0};
    for (int i=0, reverse=0; i<FFT; ++i) {
        if (i>=(FFT-WINDOW)/2 && i<(FFT+WINDOW)/2) {
            int p=frame*HOP+i-FFT/2;
            if (p>=0 && p<samples) real[reverse]=signal[p]*window[i-(FFT-WINDOW)/2];
        }
        int bit=FFT/2;
        for (; bit && (reverse&bit); bit>>=1) reverse^=bit;
        reverse^=bit;
    }
    for (int length=2; length<=FFT; length*=2) {
        int half=length/2, step=FFT/length;
        for (int start=0; start<FFT; start+=length)
            for (int j=0; j<half; ++j) {
                int a=start+j, b=a+half;
                float rr=tw_r[j*step]*real[b]-tw_i[j*step]*imag[b];
                float ii=tw_r[j*step]*imag[b]+tw_i[j*step]*real[b];
                real[b]=real[a]-rr; imag[b]=imag[a]-ii;
                real[a]+=rr; imag[a]+=ii;
            }
    }
    for (int k=0; k<=FFT/2; ++k) power[k]=real[k]*real[k]+imag[k]*imag[k];
}

static float *features(Run *r, const float *pcm, int samples, int rows) {
    float *x=malloc((size_t)rows*MEL*sizeof *x), *signal=malloc((size_t)samples*sizeof *signal);
    if (!x || !signal) {
        free(x); free(signal);
        return NULL;
    }
    signal[0]=pcm[0];
    for (int i=1; i<samples; ++i) signal[i]=pcm[i]-0.97f*pcm[i-1];
    float wreal[FFT/2], wimag[FFT/2], power[FFT/2+1];
    for (int i=0; i<FFT/2; ++i) {
        double angle=-6.2831853071795864769*i/FFT;
        wreal[i]=(float)cos(angle); wimag[i]=(float)sin(angle);
    }
    const float *window=tensor(r->model,"preprocessor.featurizer.window");
    const float *mel=tensor(r->model,"preprocessor.featurizer.fb");
    for (int t=0; t<rows; ++t) {
        power_spectrum(signal,samples,t,window,wreal,wimag,power);
        for (int j=0; j<MEL; ++j)
            x[(size_t)t*MEL+j]=logf(dot_f32(mel+(size_t)j*(FFT/2+1),power,FFT/2+1)+0x1p-24f);
    }
    free(signal);
    for (int j=0; j<MEL; ++j) {
        double mean=0, variance=0;
        for (int t=0; t<rows; ++t) mean+=x[(size_t)t*MEL+j];
        mean/=rows;
        for (int t=0; t<rows; ++t) {
            double delta=x[(size_t)t*MEL+j]-mean;
            variance+=delta*delta;
        }
        float inv=1/(sqrtf((float)(variance/(rows-1)))+1e-5f);
        for (int t=0; t<rows; ++t) x[(size_t)t*MEL+j]=(x[(size_t)t*MEL+j]-(float)mean)*inv;
    }
    return x;
}

typedef struct {
    const float *x,*w,*b;
    float *y;
    int time,freq,out_freq,depthwise;
} SpatialConv;

static void spatial_row(void *arg, int t, int thread) {
    (void)thread;
    const SpatialConv *layer=arg;
    int channels=layer->depthwise ? CONV : 1;
    for (int f=0; f<layer->out_freq; ++f) {
        const float *neighbors[9]={0};
        for (int dh=0; dh<3; ++dh)
            for (int dw=0; dw<3; ++dw) {
                int h=2*t+dh-1, w=2*f+dw-1;
                if (h>=0 && h<layer->time && w>=0 && w<layer->freq)
                    neighbors[dh*3+dw]=layer->x+((size_t)h*layer->freq+w)*channels;
            }
        float *out=layer->y+((size_t)t*layer->out_freq+f)*CONV;
        for (int c=0; c<CONV; ++c) {
            const float *w=layer->w+9*c;
            float acc=layer->b[c];
            int k=layer->depthwise ? c : 0;
            for (int j=0; j<9; ++j) if (neighbors[j]) acc+=neighbors[j][k]*w[j];
            out[c]=acc;
        }
    }
}

static void relu(float *x, size_t n) {
    for (size_t i=0; i<n; ++i) if (x[i]<0) x[i]=0;
}

static int subsample(Run *r, float *input, int time, float *residual, int rows) {
    const char *prefix="encoder.pre_encode.";
    const char *spatial[]={"conv.0","conv.2","conv.5"};
    const char *pointwise[]={"conv.3","conv.6"};
    float *a=input, *b=NULL;
    int status=-1, freq=MEL;
    for (int i=0; i<3; ++i) {
        int next_time=(time+1)/2, next_freq=(freq+1)/2;
        size_t sites=(size_t)next_time*next_freq;
        b=malloc(sites*CONV*sizeof *b);
        if (!b) goto oom;
        char base[64];
        snprintf(base,sizeof base,"%s%s",prefix,spatial[i]);
        SpatialConv layer={a,layer_tensor(r,base,".weight"),layer_tensor(r,base,".bias"),
                           b,time,freq,next_freq,i!=0};
        pool_run(spatial_row,&layer,next_time);
        free(a);
        a=b; b=NULL;
        if (i) {
            b=malloc(sites*CONV*sizeof *b);
            if (!b) goto oom;
            if (affine(r,a,b,(int)sites,CONV,CONV,prefix,pointwise[i-1],1)) goto done;
            free(a);
            a=b; b=NULL;
        }
        relu(a,sites*CONV);
        time=next_time; freq=next_freq;
    }
    /* NeMo flattens [channel,frequency], whereas the spatial kernels use
       contiguous channels for treating each pointwise operation as GEMM. */
    b=malloc((size_t)rows*freq*CONV*sizeof *b);
    if (!b) goto oom;
    for (int i=0; i<rows; ++i)
        for (int c=0; c<CONV; ++c)
            for (int f=0; f<freq; ++f)
                b[((size_t)i*CONV+c)*freq+f]=a[((size_t)i*freq+f)*CONV+c];
    status=affine(r,b,residual,rows,freq*CONV,DIM,prefix,"out",1);
    goto done;
oom:
    fail(r->err,r->errn,"cannot allocate FastConformer subsampling");
done:
    free(a); free(b);
    return status;
}

typedef struct {
    float *residual,*norm,*out,*q,*k,*v,*pos,*relative,*ff;
    int rows,positions;
} Encoder;

static void layer_norm(const Run *r, const char *prefix, const char *name, float *dst,
                       const float *src, int rows) {
    char base[80];
    snprintf(base,sizeof base,"%s%s",prefix,name);
    const float *w=layer_tensor(r,base,".weight"), *b=layer_tensor(r,base,".bias");
    for (int t=0; t<rows; ++t) {
        const float *x=src+(size_t)t*DIM;
        float *y=dst+(size_t)t*DIM;
        double mean=0, variance=0;
        for (int j=0; j<DIM; ++j) mean+=x[j];
        mean/=DIM;
        for (int j=0; j<DIM; ++j) {
            double dist=x[j]-mean;
            variance+=dist*dist;
        }
        float inv=1/sqrtf((float)(variance/DIM)+1e-5f);
        for (int j=0; j<DIM; ++j) y[j]=(x[j]-(float)mean)*inv*w[j]+b[j];
    }
}

static int feed_forward(Run *r, Encoder *e, const char *prefix, int second) {
    const char *norm=second ? "norm_feed_forward2" : "norm_feed_forward1";
    const char *up=second ? "feed_forward2.linear1" : "feed_forward1.linear1";
    const char *down=second ? "feed_forward2.linear2" : "feed_forward1.linear2";
    layer_norm(r,prefix,norm,e->norm,e->residual,e->rows);
    if (affine(r,e->norm,e->ff,e->rows,DIM,FF,prefix,up,1)) return -1;
    for (size_t i=0; i<(size_t)e->rows*FF; ++i) e->ff[i]*=speech_sigmoid(e->ff[i]);
    if (affine(r,e->ff,e->out,e->rows,FF,DIM,prefix,down,1)) return -1;
    axpy_f32(e->residual,0.5f,e->out,e->rows*DIM);
    return 0;
}

typedef struct {
    Encoder *e;
    const float *u,*v;
} Attention;

static void attention_head(void *arg, int head, int thread) {
    (void)thread;
    const Attention *att=arg;
    Encoder *e=att->e;
    size_t h=(size_t)head*HD;
    float content[HD], position[HD], score[MAX_SAMPLES/HOP/8+2];
    for (int t=0; t<e->rows; ++t) {
        const float *q=e->q+(size_t)t*DIM+h;
        for (int j=0; j<HD; ++j) {
            content[j]=q[j]+att->u[h+j];
            position[j]=q[j]+att->v[h+j];
        }
        float max=-FLT_MAX;
        for (int s=0; s<e->rows; ++s) {
            const float *k=e->k+(size_t)s*DIM+h;
            const float *pos=e->relative+(size_t)(e->rows-1-t+s)*DIM+h;
            score[s]=(dot_f32(content,k,HD)+dot_f32(position,pos,HD))*0.125f;
            if (score[s]>max) max=score[s];
        }
        float sum=0;
        for (int s=0; s<e->rows; ++s) {
            score[s]=expf(score[s]-max);
            sum+=score[s];
        }
        float *dst=e->norm+(size_t)t*DIM+h;
        memset(dst,0,HD*sizeof *dst);
        float inv=1/sum;
        for (int s=0; s<e->rows; ++s)
            axpy_f32(dst,score[s]*inv,e->v+(size_t)s*DIM+h,HD);
    }
}

static int attention(Run *r, Encoder *e, const char *prefix) {
    const int rows=e->rows;
    layer_norm(r,prefix,"norm_self_att",e->norm,e->residual,rows);
    if (affine(r,e->norm,e->q,rows,DIM,DIM,prefix,"self_attn.linear_q",1) ||
        affine(r,e->norm,e->k,rows,DIM,DIM,prefix,"self_attn.linear_k",1) ||
        affine(r,e->norm,e->v,rows,DIM,DIM,prefix,"self_attn.linear_v",1) ||
        affine(r,e->pos,e->relative,e->positions,DIM,DIM,prefix,"self_attn.linear_pos",0)) return -1;
    Attention att={e,layer_tensor(r,prefix,"self_attn.pos_bias_u"),layer_tensor(r,prefix,"self_attn.pos_bias_v")};
    pool_run(attention_head,&att,HEADS);
    if (affine(r,e->norm,e->out,rows,DIM,DIM,prefix,"self_attn.linear_out",1)) return -1;
    axpy_f32(e->residual,1,e->out,rows*DIM);
    return 0;
}

static int convolution(Run *r, Encoder *e, const char *prefix) {
    const int rows=e->rows;
    layer_norm(r,prefix,"norm_conv",e->norm,e->residual,rows);
    if (affine(r,e->norm,e->ff,rows,DIM,2*DIM,prefix,"conv.pointwise_conv1",1)) return -1;
    for (int t=0; t<rows; ++t)
        for (int c=0; c<DIM; ++c) {
            const float *g=e->ff+(size_t)t*2*DIM;
            e->norm[(size_t)t*DIM+c]=g[c]*speech_sigmoid(g[DIM+c]);
        }
    const float *w=layer_tensor(r,prefix,"conv.depthwise_conv.weight");
    const float *b=layer_tensor(r,prefix,"conv.depthwise_conv.bias");
    const float *gamma=layer_tensor(r,prefix,"conv.batch_norm.weight");
    const float *beta=layer_tensor(r,prefix,"conv.batch_norm.bias");
    const float *mean=layer_tensor(r,prefix,"conv.batch_norm.running_mean");
    const float *variance=layer_tensor(r,prefix,"conv.batch_norm.running_var");
    float scale[DIM];
    for (int c=0; c<DIM; ++c) scale[c]=gamma[c]/sqrtf(variance[c]+1e-5f);
    for (int t=0; t<rows; ++t)
        for (int c=0; c<DIM; ++c) {
            float x=b[c];
            for (int j=0; j<9; ++j) {
                int s=t+j-4;
                if (s>=0 && s<rows) x+=e->norm[(size_t)s*DIM+c]*w[9*c+j];
            }
            x=(x-mean[c])*scale[c]+beta[c];
            e->q[(size_t)t*DIM+c]=x*speech_sigmoid(x);
        }
    if (affine(r,e->q,e->out,rows,DIM,DIM,prefix,"conv.pointwise_conv2",1)) return -1;
    axpy_f32(e->residual,1,e->out,rows*DIM);
    return 0;
}

static int encode(Run *r, const float *pcm, int samples, Encoder *e) {
    /* NeMo 2.5 masks the extra centered STFT frame and the padded time
       rows of every subsampling convolution. Compute only valid rows. */
    int frames=samples/HOP;
    float *input=features(r,pcm,samples,frames);
    if (!input) return fail(r->err,r->errn,"cannot allocate FastConformer features");
    if (subsample(r,input,frames,e->residual,e->rows)) return -1;
    float frequencies[DIM/2];
    for (int i=0; i<DIM/2; ++i) frequencies[i]=expf(-logf(10000)*2*i/DIM);
    for (int i=0; i<e->positions; ++i)
        for (int j=0; j<DIM/2; ++j) {
            float angle=(e->rows-1-i)*frequencies[j];
            e->pos[(size_t)i*DIM+2*j]=sinf(angle);
            e->pos[(size_t)i*DIM+2*j+1]=cosf(angle);
        }
    float scale=sqrtf(DIM);
    for (int i=0; i<e->rows*DIM; ++i) e->residual[i]*=scale;
    for (int i=0; i<BLOCKS; ++i) {
        char prefix[32];
        snprintf(prefix,sizeof prefix,"encoder.layers.%d.",i);
        if (feed_forward(r,e,prefix,0) || attention(r,e,prefix) ||
            convolution(r,e,prefix) || feed_forward(r,e,prefix,1)) return -1;
        layer_norm(r,prefix,"norm_out",e->residual,e->residual,e->rows);
    }
    return 0;
}

typedef struct {
    const AsrFastConformer *model;
    char *data;
    size_t used;
} GeorgianText;

static int append_piece(void *ctx, int token) {
    GeorgianText *text=ctx;
    const char *piece=(const char *)text->model->pieces[token];
    if (!text->used) while (*piece==' ') ++piece;
    size_t count=strlen(piece);
    memcpy(text->data+text->used,piece,count);
    text->used+=count;
    return 0;
}

static int decode(Run *r, const Encoder *e, char **text) {
    float *encoded=malloc((size_t)e->rows*PRED*sizeof *encoded);
    char *result=malloc((size_t)e->rows*SYMBOLS*(TOK_BYTES-1)+1);
    int status=-1;
    if (!encoded || !result) {
        fail(r->err,r->errn,"cannot allocate FastConformer decoder");
        goto done;
    }
    if (affine(r,e->residual,encoded,e->rows,DIM,PRED,"joint.","enc",1)) goto done;
    const char *lstm="decoder.prediction.dec_rnn.lstm.";
    SpeechRnnt model={
        .hidden=PRED,.joint=PRED,.classes=VOCAB+1,.blank=VOCAB,.max_symbols=SYMBOLS,
        .embedding=tensor(r->model,"decoder.prediction.embed.weight"),
        .input_gates={layer_tensor(r,lstm,"weight_ih_l0"),layer_tensor(r,lstm,"bias_ih_l0")},
        .recurrent_gates={layer_tensor(r,lstm,"weight_hh_l0"),layer_tensor(r,lstm,"bias_hh_l0")},
        .prediction={tensor(r->model,"joint.pred.weight"),tensor(r->model,"joint.pred.bias")},
        .logits={tensor(r->model,"joint.joint_net.2.weight"),tensor(r->model,"joint.joint_net.2.bias")}
    };
    float workspace[SPEECH_RNNT_FLOATS(PRED,PRED,VOCAB+1)];
    GeorgianText output={r->model,result,0};
    if (speech_rnnt_decode(&model,project,r,append_piece,&output,encoded,e->rows,workspace)) goto done;
    while (output.used && result[output.used-1]==' ') --output.used;
    result[output.used]=0;
    *text=result;
    result=NULL;
    status=0;
done:
    free(encoded); free(result);
    return status;
}

int asr_fastconformer_transcribe(AsrFastConformer *model, const float *pcm, int samples,
                                Gpu *gpu, char **text, char *err, int errn,
                                int (*cancel)(void *),void *ctx) {
    if (text) *text=NULL;
    if (err && errn>0) *err=0;
    if (!model || !pcm || !text || samples<2*HOP || samples>MAX_SAMPLES)
        return fail(err,errn,"expected 16 kHz mono audio of 320 samples to 30 seconds");
    for (int i=0; i<samples; ++i) if (!isfinite(pcm[i]))
        return fail(err,errn,"non-finite audio");
    Run r={.model=model,.gpu=gpu,.err=err,.errn=errn,.cancel=cancel,.ctx=ctx};
    int rows=(samples/HOP+7)/8, positions=2*rows-1;
    size_t stride=(size_t)rows*DIM, pos_stride=(size_t)positions*DIM;
    float *data=malloc((6*stride+2*pos_stride+(size_t)rows*FF)*sizeof *data);
    if (!data) return fail(err,errn,"cannot allocate FastConformer encoder");
    Encoder e={data,data+stride,data+2*stride,data+3*stride,data+4*stride,data+5*stride,
               data+6*stride,data+6*stride+pos_stride,data+6*stride+2*pos_stride,rows,positions};
    int status=encode(&r,pcm,samples,&e);
    if (!status) status=decode(&r,&e,text);
    free(data);
    if (!status && err && errn>0) *err=0;
    if (!status) fprintf(stderr,"speech: %d Vulkan projections, %d CPU projections\n",r.accelerated,r.reference);
    return r.device_failed ? ASR_DEVICE_FAILED : status;
}
