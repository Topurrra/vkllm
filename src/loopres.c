/* Required repeated-layer graphs. A binding owns the depth mixing semantics,
   never the underlying decoder, KV addressing, token history or sampler. */
#include "loopres.h"
#include "operations/public/vector_math.h"
#include "model_hash.h"
#include "package_identity.h"
#include "tensor_projection.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH=5120, HEADS=8, HD=WIDTH/HEADS, RANK=128, GROUPS=8, SITES=GROUPS+1,
       BANK=2*GROUPS+1, IDS=25, MAX_VISITS=256 };

typedef struct { int layer, capture, mix; } Visit;
struct LoopRes {
    Visit plan[MAX_VISITS];
    int visits, cap;
    const float *a[SITES], *b[SITES], *kn, *qn, *loop, *bias, *pseudo;
    float *values, *keys, *norm, *low, *query;
};

/* Same half-open spans as tools/loopres.py. Captures precede mixing, including
   the last superblock of pass one and the exit from the repeated region. */
static int schedule(LoopRes *g, int layers, int start, int end, int passes, int group) {
    if (start<0 || start>=end || end>=layers || layers>MAX_VISITS || group<1 ||
        (end-start)%group || passes<2 || passes>8) return -1;
    int groups=(end-start)/group, exit=start+passes*(end-start);
    g->visits=exit+layers-end;
    if (g->visits>MAX_VISITS || 1+groups*passes>BANK || 1+groups*(passes-1)>SITES) return -1;
    for (int v=0;v<g->visits;v++) {
        Visit *p=g->plan+v;
        p->layer=v<start ? v : v<exit ? start+(v-start)%(end-start) : end+v-exit;
        p->capture=p->mix=-1;
        if (v>=start && v<=exit && (v-start)%group==0) {
            p->capture=(v-start)/group;
            if (p->capture>=groups) p->mix=p->capture-groups;
        }
    }
    return 0;
}

int loopres_header(const MappedFile *f, VkllmHeader *h) {
    /* LR01 binds the complete canonical graph_record, including the revision,
       adapter, datatypes, all roles and every visit. A new binding needs its
       own review. The record digest does not authenticate the weight payload. */
    static const uint8_t binding[32]={
        0x9a,0x2e,0xd9,0x43,0x85,0xf0,0x55,0xb4,0xef,0x2c,0x2d,0x1f,0xf2,0x41,0x57,0x5d,
        0x43,0x53,0x87,0xa2,0xaa,0x25,0x9c,0xf1,0xfe,0x88,0x18,0x3f,0x87,0xc7,0xc5,0x64
    };
    if (!f || !h || f->size<4096 || package_header(f->base,16).kind!=PKG_LOOPRES) return -1;
    _Static_assert(sizeof(VkllmHeader)==560, "unexpected native header layout");
    memcpy(h,f->base,12);
    memcpy((uint8_t *)h+12,f->base+16,sizeof *h-12);
    uint32_t length;
    memcpy(&length,f->base+sizeof *h+4,4);
    if (length!=1927 || h->tok_offset<4096 || h->tok_offset%64 || h->dir_offset%64) return -1;
    MappedFile record={0};
    record.base=f->base+sizeof *h+8;
    record.size=length;
    uint8_t digest[32];
    if (model_sha256(&record,digest,NULL,NULL) || memcmp(digest,binding,32)) return -1;
    const int32_t *c=h->cfg;
    if (c[C_FAMILY]!=FAMILY_QWEN35 || c[C_HIDDEN]!=WIDTH || c[C_LAYERS]!=64 ||
        c[C_VOCAB]!=248320 || c[C_HEADS]!=24 || c[C_KV_HEADS]!=4 || c[C_HEAD_DIM]!=256 ||
        c[C_ROT_DIM]!=64 || c[C_LIN_NK]!=16 || c[C_LIN_NV]!=48 || c[C_LIN_DK]!=128 ||
        c[C_LIN_DV]!=128 || c[C_CONV_K]!=4 || c[C_INTER]!=17408 || c[C_HC]!=1 ||
        c[C_MROPE_T]!=11 || c[C_MROPE_H]!=11 || c[C_MROPE_W]!=10 ||
        c[C_OUT_GATE_SIGMOID] || c[C_MTP_LAYERS] || c[C_V_DEPTH] || c[C_EOS]!=248044 ||
        h->rms_eps!=1e-6f || h->rope_theta!=10000000.f) return -1;
    for (int i=0;i<64;i++) if (h->layer_types[i]!=(i%4==3)) return -1;
    return 0;
}

/* The common dense preflight has already bounded the directory, validated all
   extents, unique names and nonoverlap. Bind each required router tensor once. */
static const float *router_weight(const MappedFile *f,const VkllmHeader *h,
                                  const char *name,int a,int b,int c) {
    const VkllmTensor *t=(const VkllmTensor *)(f->base+h->dir_offset);
    for (uint32_t i=0;i<h->n_tensors;i++,t++) {
        if (strcmp(t->name,name)) continue;
        if (t->type!=WT_F32 || t->ndim!=(unsigned)(1+!!b+!!c) ||
            t->shape[0]!=(unsigned)a || t->shape[1]!=(unsigned)b || t->shape[2]!=(unsigned)c) return NULL;
        return (const float *)(f->base+t->offset);
    }
    return NULL;
}

LoopRes *loopres_open(const VkllmHeader *h,const MappedFile *f,int rows) {
    if (rows<1 || rows>128) return NULL;
    LoopRes *g=calloc(1,sizeof *g);
    if (!g) return NULL;
    if (schedule(g,h->cfg[C_LAYERS],16,48,2,4) ||
        loopres_validate(g,h->cfg[C_LAYERS])) goto fail;
    g->kn=router_weight(f,h,"loopres.norm_key.weight",WIDTH,0,0);
    g->qn=router_weight(f,h,"loopres.norm_query.weight",WIDTH,0,0);
    g->loop=router_weight(f,h,"loopres.k_loop",IDS,WIDTH,0);
    g->bias=router_weight(f,h,"loopres.rel_bias",SITES,HEADS,IDS);
    g->pseudo=router_weight(f,h,"loopres.w_pseudo",2,SITES,WIDTH);
    if (!g->kn || !g->qn || !g->loop || !g->bias || !g->pseudo) goto fail;
    for (int i=0;i<SITES;i++) {
        char name[48];
        snprintf(name,sizeof name,"loopres.A_q.%d",i);
        g->a[i]=router_weight(f,h,name,RANK,WIDTH,0);
        snprintf(name,sizeof name,"loopres.B_q.%d",i);
        g->b[i]=router_weight(f,h,name,WIDTH,RANK,0);
        if (!g->a[i] || !g->b[i]) goto fail;
    }
    g->cap=rows;
    const size_t n=(size_t)rows*WIDTH;
    g->values=malloc(sizeof(float)*((2*BANK+2)*n+(size_t)rows*RANK));
    if (!g->values) goto fail;
    g->keys=g->values+BANK*n;
    g->norm=g->keys+BANK*n;
    g->query=g->norm+n;
    g->low=g->query+n;
    return g;
fail:
    loopres_close(g);
    return NULL;
}

int loopres_validate(const LoopRes *g, int stored_layers) {
    if (!g || stored_layers!=64 || g->visits!=96) return -1;
    int seen[64]={0};
    int next_cap=0, next_mix=0;
    for (int v=0;v<g->visits;v++) {
        const Visit *p=g->plan+v;
        if (p->layer<0 || p->layer>=stored_layers) return -1;
        seen[p->layer]++;
        if (p->capture>=0) {
            if (p->capture!=next_cap || v<16 || v>80 || (v-16)%4!=0) return -1;
            next_cap++;
        } else if (v>=16 && v<=80 && (v-16)%4==0) {
            return -1;
        }
        if (p->mix>=0) {
            if (p->mix!=next_mix || p->capture<GROUPS || v<48 || v>80 || (v-48)%4!=0) return -1;
            next_mix++;
        } else if (v>=48 && v<=80 && (v-48)%4==0) {
            return -1;
        }
    }
    if (next_cap!=BANK || next_mix!=SITES) return -1;
    for (int l=0;l<stored_layers;l++) {
        int want=(l>=16 && l<48) ? 2 : 1;
        if (seen[l]!=want) return -1;
    }
    return 0;
}

int loopres_visits(const LoopRes *g) { return g->visits; }
int loopres_layer(const LoopRes *g,int v) { return g->plan[v].layer; }
void loopres_close(LoopRes *g) { if (g) { free(g->values); free(g); } }

static int projection_cancel(void *ctx) {
    (void)ctx;
    return ctrlc_pressed();
}

static int linear(const float *w,const float *x,float *y,int rows,int in,int out) {
    Projection p;
    if (projection_bind_f32(&p,w,x,y,rows,in,out)!=PROJECTION_OK) return -1;
    if (projection_cpu_cancel(&p,projection_cancel,NULL)!=PROJECTION_OK) return -1;
    return projection_f32_result(y,rows,out,NULL)==PROJECTION_OK ? 0 : -1;
}

int loopres_before(LoopRes *g,int v,float *x,int rows) {
    if (v<0 || v>=g->visits || rows<1 || rows>g->cap) return -1;
    const Visit *p=g->plan+v;
    int last=p->capture, site=p->mix;
    if (last<0) return 0;
    if (ctrlc_pressed()) return -1;
    const size_t stride=(size_t)g->cap*WIDTH;
    float *raw=g->values+last*stride;
    memcpy(raw,x,(size_t)rows*WIDTH*sizeof(float));
    for (int r=0;r<rows;r++) {
        float *key=g->keys+last*stride+r*WIDTH;
        rmsnorm(key,raw+r*WIDTH,g->kn,WIDTH,1e-6f,1);
        axpy_f32(key,1.f,g->loop+last*WIDTH,WIDTH);
        if (site>=0) rmsnorm(g->norm+r*WIDTH,raw+r*WIDTH,g->qn,WIDTH,1e-6f,1);
    }
    if (site<0) return 0;
    if (linear(g->a[site],g->norm,g->low,rows,WIDTH,RANK)) return -1;
    for (int i=0;i<rows*RANK;i++) g->low[i]/=1.f+expf(-g->low[i]);
    if (linear(g->b[site],g->low,g->query,rows,RANK,WIDTH)) return -1;
    for (int r=0;r<rows;r++) {
        axpy_f32(g->query+r*WIDTH,1.f,g->pseudo+site*WIDTH,WIDTH);
        for (int head=0;head<HEADS;head++) {
            size_t off=(size_t)r*WIDTH+head*HD;
            const float *bias=g->bias+(site*HEADS+head)*IDS;
            float scores[BANK], peak=-INFINITY, sum=0;
            for (int j=0;j<=last;j++) {
                int rel=j==0 ? 0 : j<=GROUPS ? j+GROUPS : j-GROUPS;
                scores[j]=dot_f32(g->query+off,g->keys+j*stride+off,HD)*(1.f/sqrtf(HD))+bias[rel];
                if (!isfinite(scores[j])) return -1;
                if (scores[j]>peak) peak=scores[j];
            }
            for (int j=0;j<=last;j++) sum+=(scores[j]=expf(scores[j]-peak));
            memset(x+off,0,HD*sizeof(float));
            for (int j=0;j<=last;j++) axpy_f32(x+off,scores[j]/sum,g->values+j*stride+off,HD);
        }
    }
    return projection_f32_result(x,rows,WIDTH,NULL)==PROJECTION_OK ? 0 : -1;
}
