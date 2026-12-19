/* Shared checked v5 packages and execution for native speech graphs. */
#include "speech_graph.h"
#include "gpu_evidence.h"
#include "platform.h"
#include "package_identity.h"
#include "model_hash.h"
#include "tensor_projection.h"
#include "tokenizer.h"
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    SpeechFamily family;
    const char *tag;
    int count;
    uint64_t schema;
    size_t max_elements;
    const char *directory_sha;
} GraphSpec;

/* Hash the entire header and canonical directory, including all shapes and
   storage tags. This binds the graph roles before the first tensor access.
   The converter checks the source payloads separately. */
static const GraphSpec specs[]={
    {SG_GIGAAM,"GA01",639,UINT64_C(0x8382437c175dad83),4915200,
     "ab0bbc275117f3a7a5fe9da9b497e589bfefef079d1db2e7b0e9ca36c41604b4"},
    {SG_OMNIVOICE,"OV01",449,UINT64_C(0x2cbb403bc2888abe),155316224,
     "5a6d8c525f80308d4af9fb3a05f5badf776be0e9d81282b419174742fef804ed"}
};

struct SpeechGraph {
    MappedFile map;
    const GraphSpec *spec;
    V5Tensor *tensors;
    unsigned char *pieces;
    uint8_t *bpe;
    Tokenizer tokenizer;
    Gpu **gpu;
    int allow_fallback,failed,accelerated,reference;
    int (*cancel)(void *);
    void *ctx;
    char *err;
    int errn;
};

SpeechFamily sg_identify(const char *path) {
    PackageIdentity id=package_identify(path);
    if (id.status!=PKG_RECOGNIZED || (id.kind!=PKG_TRANSCRIPTION && id.kind!=PKG_SYNTHESIS))
        return SG_UNKNOWN;
    if (!strcmp(id.family,"AS01") || !strcmp(id.family,"AS02")) return SG_FASTCONFORMER;
    for (size_t i=0;i<sizeof specs/sizeof specs[0];i++)
        if (!strcmp(id.family,specs[i].tag)) return specs[i].family;
    return SG_UNKNOWN;
}

static int digest_matches(const uint8_t *data,size_t size,const char *hex) {
    MappedFile view={.base=data,.size=size};
    unsigned char hash[32];
    const char *digits="0123456789abcdef";
    if (model_sha256(&view,hash,NULL,NULL)) return 0;
    for (int i=0;i<32;i++)
        if (digits[hash[i]>>4]!=hex[2*i] || digits[hash[i]&15]!=hex[2*i+1]) return 0;
    return 1;
}

int sg_utf8_next(const char **p) {
    const unsigned char *q=(const unsigned char *)*p;
    unsigned first=*q++;
    if (!first) return 0;
    if (first<128) { *p=(const char *)q; return (int)first; }
    if (first<0xc2 || first>0xf4) return -1;
    int extra=first<0xe0 ? 1 : first<0xf0 ? 2 : 3;
    unsigned cp=first & ((1u<<(6-extra))-1u);
    for (int i=0;i<extra;i++) {
        if ((*q&0xc0)!=0x80) return -1;
        cp=(cp<<6)|(*q++&63);
    }
    if ((extra==2 && cp<0x800) || (extra==3 && cp<0x10000) ||
        (cp>=0xd800 && cp<=0xdfff) || cp>0x10ffff) return -1;
    *p=(const char *)q;
    return (int)cp;
}

/* The v5 converters serialize small byte tables as exact integer-valued F32. */
static int unpack_bytes(const float *src,unsigned char *dst,size_t n) {
    for (size_t i=0;i<n;i++) {
        float x=src[i];
        if (!(x>=0 && x<=255) || x!=(int)x) return -1;
        dst[i]=(unsigned char)x;
    }
    return 0;
}

int sg_read_pieces(const float *src,unsigned char *dst,int count,int width) {
    if (!src || !dst || count<1 || width<1 || (size_t)count>SIZE_MAX/(size_t)width ||
        unpack_bytes(src,dst,(size_t)count*width)) return -1;
    for (int i=0;i<count;i++) {
        const char *p=(const char *)dst+(size_t)i*width,*end=p+width;
        if (end[-1]) return -1;
        while (*p) {
            int cp=sg_utf8_next(&p);
            if (cp<32 || cp==127) return -1;
        }
        while (p<end) if (*p++) return -1;
    }
    return 0;
}

const V5Tensor *sg_tensor(SpeechGraph *g,const char *name) {
    return v5_lookup(g->map.base,g->tensors,g->spec->count,name);
}
const float *sg_weight(SpeechGraph *g,const char *name) {
    const V5Tensor *t=sg_tensor(g,name);
    if (!t || t->half) { sg_fail(g,"missing float tensor %.95s",name); return NULL; }
    return (const float *)t->data;
}
const char *sg_piece(SpeechGraph *g,int id) {
    return g->pieces && id>=0 && id<4026 ? (const char *)g->pieces+128*id : NULL;
}

static int tokenizer_open(SpeechGraph *g) {
    if (g->spec->family==SG_GIGAAM) {
        const float *src=sg_weight(g,"tokenizer.utf8");
        g->pieces=malloc(4026*128);
        return sg_read_pieces(src,g->pieces,4026,128);
    }
    const V5Tensor *t=sg_tensor(g,"tokenizer.bpe");
    if (!t || t->half || t->n!=2490954 || !(g->bpe=malloc(t->n)) ||
        unpack_bytes(t->data,g->bpe,t->n) ||
        !digest_matches(g->bpe,t->n,"2227f1f5b7678319bea9f0c2a9364c67099b650029e0fb6482349e6c6169b916") ||
        tok_load(&g->tokenizer,g->bpe,t->n) || g->tokenizer.n_vocab!=151676) return -1;
    /* This pinned regex matches Unicode letters without combining marks
       and splits every digit. Tokenization itself shares the Qwen3 BPE. */
    g->tokenizer.gg_qwen3=1;
    return 0;
}

SpeechGraph *sg_open(const char *path,SpeechFamily family,char *err,int errn) {
    SpeechGraph *g=calloc(1,sizeof *g);
    if (!g || map_file(path,&g->map)) {
        free(g);
        if (err && errn>0) snprintf(err,(size_t)errn,"cannot open speech model");
        return NULL;
    }
    g->err=err; g->errn=errn;
    for (size_t i=0;i<sizeof specs/sizeof specs[0];i++)
        if (specs[i].family==family) g->spec=&specs[i];
    const GraphSpec *s=g->spec;
    if (!s || g->map.size<64+(size_t)s->count*128 ||
        !digest_matches(g->map.base,64+(size_t)s->count*128,s->directory_sha) ||
        !(g->tensors=calloc(s->count,sizeof *g->tensors)) ||
        v5_directory_limit(g->map.base,g->map.size,s->tag,s->count,s->schema,0,g->tensors,s->max_elements) ||
        tokenizer_open(g)) {
        sg_fail(g,"invalid or incompatible speech package, tensor directory or tokenizer");
        sg_close(g);
        return NULL;
    }
    return g;
}
void sg_close(SpeechGraph *g) {
    if (!g) return;
    tok_free(&g->tokenizer);
    free(g->bpe); free(g->pieces); free(g->tensors);
    unmap_file(&g->map);
    free(g);
}
void sg_begin(SpeechGraph *g,Gpu **gpu,int fallback,int (*cancel)(void *),void *ctx,char *err,int errn) {
    g->gpu=gpu; g->allow_fallback=fallback; g->cancel=cancel; g->ctx=ctx;
    g->err=err; g->errn=errn;
    g->failed=g->accelerated=g->reference=0;
    if (err && errn>0) *err=0;
}
int sg_end(SpeechGraph *g) {
    int status=sg_stop(g);
    if (!status) fprintf(stderr,"speech: %d Vulkan projections, %d CPU projections\n",g->accelerated,g->reference);
    g->gpu=NULL; g->err=NULL; g->errn=0; g->cancel=NULL; g->ctx=NULL;
    return status ? -1 : 0;
}
int sg_fail(SpeechGraph *g,const char *format,...) {
    if (!g->failed && g->err && g->errn>0) {
        va_list ap;
        va_start(ap,format);
        vsnprintf(g->err,(size_t)g->errn,format,ap);
        va_end(ap);
    }
    g->failed=1;
    return -1;
}
int sg_stop(SpeechGraph *g) {
    if (!g->failed && g->cancel && g->cancel(g->ctx)) sg_fail(g,"speech request cancelled");
    return g->failed;
}

int sg_project(SpeechGraph *g,const float *x,float *y,int rows,int in,int out,const float *w,const float *bias) {
    if (sg_stop(g)) return -1;
    size_t weight_bytes,output_bytes;
    if (!x || !y || !w || projection_f32_bytes(rows,in,out,&weight_bytes,&output_bytes)!=PROJECTION_OK ||
        (uint64_t)rows*out>INT_MAX || (uint64_t)rows*in>INT_MAX || (uint64_t)in*out>INT_MAX)
        return sg_fail(g,"invalid speech projection");
    (void)weight_bytes; (void)output_bytes;
    V5Tensor weight={.data=w};
    Projection p={&weight,x,y,rows,in,out};
    int status=1;
    if (g->gpu && *g->gpu && rows>=4 && !(in%4) && (uint64_t)rows*in*out>=262144) {
        char reason[200]={0};
        uintptr_t delta=(uintptr_t)w-(uintptr_t)g->map.base;
        int immutable=delta<g->map.size && (uint64_t)in*out*sizeof(float)<=g->map.size-delta;
        status=gpu_project(*g->gpu,w,0,immutable,x,y,rows,in,out,0,g->cancel,g->ctx,reason,sizeof reason);
        if (sg_stop(g)) return -1;
        if (status<0 || (!status && projection_check(&p))) {
            if (!g->allow_fallback || gpu_failed(*g->gpu)) return sg_fail(g,"Vulkan projection failed. %s",reason);
            if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","abandon",*g->gpu);
            fprintf(stderr,"speech: Vulkan projection failed, reverting to CPU. %s\n",reason);
            gpu_close(*g->gpu);
            *g->gpu=NULL;
            status=1;
        }
    }
    if (status>0) {
        ProjectionStatus cpu_status=projection_cpu_cancel(&p,g->cancel,g->ctx);
        if (cpu_status==PROJECTION_CANCELLED)
            return sg_fail(g,"speech request cancelled");
        if (cpu_status!=PROJECTION_OK) return sg_fail(g,"invalid speech CPU projection shape");
        ++g->reference;
    }
    else ++g->accelerated;
    if (projection_finish(&p,bias)) return sg_fail(g,"non-finite projection");
    return 0;
}

static int added_token(const Tokenizer *t,const char *s,size_t n) {
    if (n && *s=='<') {
        for (int k=151643;k<t->n_vocab;k++) {
            size_t len=t->tok_len[k];
            if (len && len<=n && !memcmp(s,t->tok[k],len)) return k;
        }
    }
    return -1;
}
int sg_has_control(SpeechGraph *g,const char *text) {
    size_t n=strlen(text);
    for (size_t i=0;i<n;i++) if (added_token(&g->tokenizer,text+i,n-i)>=0) return 1;
    return 0;
}

int sg_tokenize(SpeechGraph *g,const char *utf8,int **ids,int *count) {
    if (!ids || !count || !utf8 || !g->bpe) return sg_fail(g,"invalid tokenizer arguments");
    *ids=NULL; *count=0;
    size_t n=strlen(utf8);
    if (!n || n>16384) return sg_fail(g,"invalid speech prompt length");
    int cap=(int)(4*n+8),total=0;
    int *tokens=malloc((size_t)cap*sizeof *tokens);
    if (!tokens) return sg_fail(g,"cannot allocate prompt tokens");
    const Tokenizer *t=&g->tokenizer;
    size_t start=0,i=0;
    while (i<=n) {
        int id=added_token(t,utf8+i,n-i);
        if (i<n && id<0) { ++i; continue; }
        if (i>start) {
            int added=tok_encode(t,utf8+start,i-start,tokens+total,cap-total);
            if (added<0) goto failed;
            total+=added;
        }
        if (i==n) break;
        if (total>=cap) goto failed;
        tokens[total++]=id;
        i+=t->tok_len[id]; start=i;
    }
    *ids=tokens; *count=total;
    return 0;
failed:
    free(tokens);
    return sg_fail(g,"could not tokenize speech prompt");
}
