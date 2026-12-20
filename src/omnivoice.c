#include "omnivoice.h"
#include "operations/public/vector_math.h"
#include "platform.h"
#include "unicode_tables.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Geometry of the pinned Georgian checkpoint. Both guidance branches use
   ordinary Qwen3 blocks with full attention within each branch. */
enum {
    WIDTH=1024, HEAD_DIM=128, Q_HEADS=16, KV_HEADS=8, LAYERS=28, MLP=3072,
    Q_WIDTH=Q_HEADS*HEAD_DIM, KV_WIDTH=KV_HEADS*HEAD_DIM,
    TEXT_VOCAB=151676, AUDIO_VOCAB=1025, MASK_ID=1024,
    BOOKS=OMNIVOICE_CODEBOOKS, AUDIO_WIDTH=BOOKS*AUDIO_VOCAB,
    STEPS=24, MAX_TEXT_BYTES=8192, MAX_PROMPT=2048,
    MAX_ROWS=MAX_PROMPT+OMNIVOICE_MAX_FRAMES, ATTN_TILE=8,
    ATTN_WORK=2*Q_WIDTH+2*KV_WIDTH, MLP_WORK=2*MLP,
    WORK_WIDTH=2*WIDTH+(ATTN_WORK>MLP_WORK ? ATTN_WORK : MLP_WORK)
};
static const float rms_eps=1e-6f;
static const float rope_theta=1000000.f;

typedef struct {
    const float *input_norm,*post_norm,*q_norm,*k_norm;
    const float *query,*key,*value,*out,*gate,*up,*down;
} VoiceLayer;

typedef struct {
    const float *text_embed,*audio_embed,*output,*norm;
    VoiceLayer layer[LAYERS];
} VoiceWeights;

typedef struct {
    const char *name;
    const float **dst;
    int rows,cols; /* cols=0 for a vector */
} WeightSpec;

static int bind_weights(SpeechGraph *g,const char *prefix,const WeightSpec *weights,size_t count) {
    char name[96];
    for (size_t i=0;i<count;++i) {
        const WeightSpec *w=weights+i;
        snprintf(name,sizeof name,"%s%s",prefix,w->name);
        const V5Tensor *t=sg_tensor(g,name);
        if (!t || !t->data || t->half || t->ndim!=(w->cols ? 2 : 1) ||
            t->shape[0]!=w->rows || (w->cols && t->shape[1]!=w->cols) ||
            t->n!=(size_t)w->rows*(w->cols ? w->cols : 1))
            return sg_fail(g,"invalid OmniVoice tensor %s",name);
        *w->dst=t->data;
    }
    return 0;
}

static int bind_voice(SpeechGraph *g,VoiceWeights *w) {
    const WeightSpec top[]={
        {"llm.embed_tokens.weight",&w->text_embed,TEXT_VOCAB,WIDTH},
        {"audio_embeddings.weight",&w->audio_embed,AUDIO_WIDTH,WIDTH},
        {"audio_heads.weight",&w->output,AUDIO_WIDTH,WIDTH},
        {"llm.norm.weight",&w->norm,WIDTH,0}
    };
    if (bind_weights(g,"",top,sizeof top/sizeof *top)) return -1;
    for (int i=0;i<LAYERS;++i) {
        char prefix[32];
        snprintf(prefix,sizeof prefix,"llm.layers.%d.",i);
        VoiceLayer *l=w->layer+i;
        const WeightSpec block[]={
            {"input_layernorm.weight",&l->input_norm,WIDTH,0},
            {"post_attention_layernorm.weight",&l->post_norm,WIDTH,0},
            {"self_attn.q_norm.weight",&l->q_norm,HEAD_DIM,0},
            {"self_attn.k_norm.weight",&l->k_norm,HEAD_DIM,0},
            {"self_attn.q_proj.weight",&l->query,Q_WIDTH,WIDTH},
            {"self_attn.k_proj.weight",&l->key,KV_WIDTH,WIDTH},
            {"self_attn.v_proj.weight",&l->value,KV_WIDTH,WIDTH},
            {"self_attn.o_proj.weight",&l->out,WIDTH,Q_WIDTH},
            {"mlp.gate_proj.weight",&l->gate,MLP,WIDTH},
            {"mlp.up_proj.weight",&l->up,MLP,WIDTH},
            {"mlp.down_proj.weight",&l->down,WIDTH,MLP}
        };
        if (bind_weights(g,prefix,block,sizeof block/sizeof *block)) return -1;
    }
    return 0;
}

static int contains(const uint32_t (*table)[2],int count,uint32_t c) {
    int lo=0,hi=count;
    while (lo<hi) {
        int mid=lo+(hi-lo)/2;
        if (c<table[mid][0]) hi=mid;
        else if (c>table[mid][1]) lo=mid+1;
        else return 1;
    }
    return 0;
}

static int is_separator(uint32_t c) {
    return c==0x20 || c==0xa0 || c==0x1680 ||
           (c>=0x2000 && c<=0x200a) || c==0x2028 || c==0x2029 ||
           c==0x202f || c==0x205f || c==0x3000;
}

static int strip_space(uint32_t c) {
    return is_separator(c) || (c>=0x09 && c<=0x0d) ||
           (c>=0x1c && c<=0x1f) || c==0x85;
}

/* OmniVoice's rule-based duration for Georgian. Latin, Greek and Cyrillic
   letters share its unit weight. Other scripts use the Georgian letter rate. */
static double letter_weight(uint32_t c) {
    if (is_separator(c)) return 0.2;
    if (contains(UNI_M,UNI_M_COUNT,c) || c==0x640) return 0.0;
    if (contains(UNI_N,UNI_N_COUNT,c)) return 3.5;
    if (contains(UNI_L,UNI_L_COUNT,c) || c<0x20 || (c>=0x7f && c<=0x9f)) return 1.0;
    return 0.5;
}

static int append_tokens(SpeechGraph *g,const char *str,int *prompt,int *len) {
    int *part=NULL,count=0;
    if (sg_tokenize(g,str,&part,&count)) {
        free(part);
        return -1;
    }
    if (count<=0 || count>MAX_PROMPT-*len || !part) {
        free(part);
        return sg_fail(g,"invalid or oversized OmniVoice prompt");
    }
    for (int i=0;i<count;++i) {
        if ((unsigned)part[i]>=TEXT_VOCAB) {
            free(part);
            return sg_fail(g,"OmniVoice prompt contains an out-of-range token");
        }
    }
    memcpy(prompt+*len,part,(size_t)count*sizeof(int));
    *len+=count;
    free(part);
    return 0;
}

/* The reference tokenizer isolates supported nonverbal tags from the text
   on either side, even when its vocabulary does not give a tag one ID. */
static int tokenize_text(SpeechGraph *g,char *text,int *prompt,int *len) {
    static const char *const tags[]={
        "[laughter]","[sigh]","[confirmation-en]","[question-en]",
        "[question-ah]","[question-oh]","[question-ei]","[question-yi]",
        "[surprise-ah]","[surprise-oh]","[surprise-wa]","[surprise-yo]",
        "[dissatisfaction-hnn]"
    };
    for (;;) {
        const char *tag=NULL;
        char *begin=NULL;
        for (size_t i=0;i<sizeof tags/sizeof *tags;++i) {
            char *candidate=strstr(text,tags[i]);
            if (candidate && (!begin || candidate<begin)) {
                begin=candidate;
                tag=tags[i];
            }
        }
        if (!tag) return *text ? append_tokens(g,text,prompt,len) : 0;
        if (begin!=text) {
            *begin=0;
            int status=append_tokens(g,text,prompt,len);
            *begin='[';
            if (status) return -1;
        }
        if (append_tokens(g,tag,prompt,len)) return -1;
        text=begin+strlen(tag);
    }
}

static int prepare_prompt(SpeechGraph *g,const char *text,int *prompt,int *len,int *frames) {
    static const char style[]="<|lang_start|>ka<|lang_end|>"
                              "<|instruct_start|>female, young adult<|instruct_end|>";
    static const char start[]="<|text_start|>",end[]="<|text_end|>";
    char wrapped[MAX_TEXT_BYTES+sizeof start+sizeof end];
    size_t bytes=0;
    while (bytes<=MAX_TEXT_BYTES && text[bytes]) ++bytes;
    if (bytes>MAX_TEXT_BYTES) return sg_fail(g,"OmniVoice text exceeds %d bytes",MAX_TEXT_BYTES);
    const size_t prefix=sizeof start-1;
    size_t used=prefix,last_text=prefix;
    double weight=0;
    memcpy(wrapped,start,prefix);
    while (*text) {
        const char *p=text;
        int cp=sg_utf8_next(&text);
        if (cp<=0) return sg_fail(g,"invalid UTF-8 in OmniVoice text");
        weight+=letter_weight((uint32_t)cp);
        int space=strip_space((uint32_t)cp);
        if (space && used==prefix) continue;
        if (cp=='\r' || cp=='\n') continue;
        if (cp==' ' || cp=='\t') {
            if (wrapped[used-1]!=' ') wrapped[used++]=' ';
        } else if (cp==0xff08 || cp==0xff09) {
            wrapped[used++]=cp==0xff08 ? '(' : ')';
        } else {
            size_t n=(size_t)(text-p);
            memcpy(wrapped+used,p,n);
            used+=n;
        }
        if (!space) last_text=used;
    }
    wrapped[last_text]=0;
    if (last_text==prefix || sg_has_control(g,wrapped+prefix)) {
        sg_fail(g,"OmniVoice requires spoken text without control tokens");
        return -2;
    }
    memcpy(wrapped+last_text,end,sizeof end);

    /* Upstream uses "Nice to meet you." (weight 14.1) for 25 frames and
       applies a cube-root boost for estimates shorter than 50 frames. */
    double duration=weight/(14.1/25.0);
    if (duration<50.0) duration=50.0*pow(duration/50.0,1.0/3.0);
    if (duration>=OMNIVOICE_MAX_FRAMES+1.0) {
        sg_fail(g,"OmniVoice utterance exceeds the 30 second single-utterance limit");
        return -2;
    }
    *frames=duration<1.0 ? 1 : (int)duration;
    *len=0;
    if (append_tokens(g,style,prompt,len)) return -1;
    return tokenize_text(g,wrapped,prompt,len);
}

static void make_rope(float *rope,int rows) {
    for (int lane=0;lane<HEAD_DIM/2;++lane) {
        float freq=1.f/powf(rope_theta,(2.f*lane)/HEAD_DIM);
        for (int row=0;row<rows;++row) {
            float angle=(float)row*freq;
            rope[(size_t)row*HEAD_DIM+lane]=cosf(angle);
            rope[(size_t)row*HEAD_DIM+HEAD_DIM/2+lane]=sinf(angle);
        }
    }
}

static void norm_and_rotate(float *v,const float *w,const float *rope,int rows,int heads) {
    for (int row=0;row<rows;++row) {
        const float *cs=rope+(size_t)row*HEAD_DIM;
        for (int head=0;head<heads;++head,v+=HEAD_DIM) {
            rmsnorm(v,v,w,HEAD_DIM,rms_eps,0);
            for (int i=0;i<HEAD_DIM/2;++i) {
                float a=v[i],b=v[i+HEAD_DIM/2];
                v[i]=a*cs[i]-b*cs[i+HEAD_DIM/2];
                v[i+HEAD_DIM/2]=b*cs[i]+a*cs[i+HEAD_DIM/2];
            }
        }
    }
}

typedef struct {
    const float *q,*k,*v;
    float *out;
    int rows;
    float scale;
} Attention;

static void attention_tile(void *ctx,int task,int thread) {
    (void)thread;
    const Attention *a=ctx;
    const int h=task%Q_HEADS;
    const int first=task/Q_HEADS*ATTN_TILE;
    const int kv_offset=h/(Q_HEADS/KV_HEADS)*HEAD_DIM;
    const float *k=a->k+kv_offset,*v=a->v+kv_offset;
    float scores[MAX_ROWS];
    for (int row=first;row<first+ATTN_TILE && row<a->rows;++row) {
        const size_t off=(size_t)row*Q_WIDTH+h*HEAD_DIM;
        const float *q=a->q+off;
        int j=0;
        for (;j+4<=a->rows;j+=4)
            dot4_f32(k+(size_t)j*KV_WIDTH,KV_WIDTH,q,HEAD_DIM,scores+j);
        for (;j<a->rows;++j)
            scores[j]=dot_f32(q,k+(size_t)j*KV_WIDTH,HEAD_DIM);
        float peak=-INFINITY,total=0;
        for (j=0;j<a->rows;++j) peak=fmaxf(peak,scores[j]);
        for (j=0;j<a->rows;++j) {
            scores[j]=expf((scores[j]-peak)*a->scale);
            total+=scores[j];
        }
        float *out=a->out+off;
        memset(out,0,HEAD_DIM*sizeof(float));
        float inverse=1.f/total;
        for (j=0;j<a->rows;++j)
            axpy_f32(out,scores[j]*inverse,v+(size_t)j*KV_WIDTH,HEAD_DIM);
    }
}

static void normalize_rows(float *out,const float *in,const float *w,int rows) {
    for (int row=0;row<rows;++row)
        rmsnorm(out+(size_t)row*WIDTH,in+(size_t)row*WIDTH,w,WIDTH,rms_eps,0);
}

static int voice_branch(SpeechGraph *g,const VoiceWeights *w,const float *rope,
                        float *state,const int *prompt,int prefix,const int *codes,
                        int frames,float *logits) {
    const int rows=prefix+frames;
    const int n=rows*WIDTH;
    float *x=state,*norm=x+n,*scratch=norm+n;
    float *q=scratch,*k=q+(size_t)rows*Q_WIDTH,*v=k+(size_t)rows*KV_WIDTH;
    float *attention=v+(size_t)rows*KV_WIDTH;
    float *gate=scratch,*up=gate+(size_t)rows*MLP;
    for (int i=0;i<prefix;++i)
        memcpy(x+(size_t)i*WIDTH,w->text_embed+(size_t)prompt[i]*WIDTH,WIDTH*sizeof(float));
    for (int i=0;i<frames;++i) {
        float *dst=x+(size_t)(prefix+i)*WIDTH;
        const int *ids=codes+(size_t)i*BOOKS;
        memcpy(dst,w->audio_embed+(size_t)ids[0]*WIDTH,WIDTH*sizeof(float));
        for (int b=1;b<BOOKS;++b)
            axpy_f32(dst,1.f,w->audio_embed+(size_t)(b*AUDIO_VOCAB+ids[b])*WIDTH,WIDTH);
    }

    for (int i=0;i<LAYERS;++i) {
        const VoiceLayer *l=w->layer+i;
        if (sg_stop(g)) return -1;
        normalize_rows(norm,x,l->input_norm,rows);
        if (sg_project(g,norm,q,rows,WIDTH,Q_WIDTH,l->query,NULL) ||
            sg_project(g,norm,k,rows,WIDTH,KV_WIDTH,l->key,NULL) ||
            sg_project(g,norm,v,rows,WIDTH,KV_WIDTH,l->value,NULL)) return -1;
        norm_and_rotate(q,l->q_norm,rope,rows,Q_HEADS);
        norm_and_rotate(k,l->k_norm,rope,rows,KV_HEADS);
        Attention a={q,k,v,attention,rows,1.f/sqrtf(HEAD_DIM)};
        pool_run(attention_tile,&a,Q_HEADS*((rows+ATTN_TILE-1)/ATTN_TILE));
        if (sg_stop(g) || sg_project(g,attention,norm,rows,Q_WIDTH,WIDTH,l->out,NULL))
            return -1;
        axpy_f32(x,1.f,norm,n);

        normalize_rows(norm,x,l->post_norm,rows);
        if (sg_project(g,norm,gate,rows,WIDTH,MLP,l->gate,NULL) ||
            sg_project(g,norm,up,rows,WIDTH,MLP,l->up,NULL)) return -1;
        for (int j=0;j<rows*MLP;++j) gate[j]=(gate[j]/(1.f+expf(-gate[j])))*up[j];
        if (sg_project(g,gate,norm,rows,MLP,WIDTH,l->down,NULL)) return -1;
        axpy_f32(x,1.f,norm,n);
    }
    normalize_rows(norm,x+(size_t)prefix*WIDTH,w->norm,frames);
    return sg_project(g,norm,logits,frames,WIDTH,AUDIO_WIDTH,w->output,NULL);
}

typedef struct {
    int pos,code;
    float score;
} Candidate;

/* Request-local random state so concurrent callers cannot alter the draw
   sequence. The Gumbel distribution is independent of PyTorch's RNG. */
static float gumbel(uint64_t *state) {
    uint64_t x=*state;
    x^=x>>12;
    x^=x<<25;
    x^=x>>27;
    *state=x;
    uint32_t bits=(uint32_t)((x*UINT64_C(2685821657736338717))>>32);
    double uniform=((double)bits+0.5)/4294967296.0;
    return (float)-log(-log(uniform));
}

static int by_confidence(const void *left,const void *right) {
    const Candidate *a=left,*b=right;
    if (a->score>b->score) return -1;
    if (a->score<b->score) return 1;
    return a->pos-b->pos;
}

static int reveal(SpeechGraph *g,const float *cond,const float *uncond,
                  int *codes,int frames,Candidate *ranks,int count,uint64_t *rng) {
    int unseen=0;
    for (int b=0;b<BOOKS;++b) {
        for (int row=0;row<frames;++row) {
            int pos=row*BOOKS+b;
            float noise=gumbel(rng);
            if (codes[pos]!=MASK_ID) continue;
            const float *c=cond+(size_t)pos*AUDIO_VOCAB,*u=uncond+(size_t)pos*AUDIO_VOCAB;
            float guided[AUDIO_VOCAB];
            /* Class-independent log-softmax terms cancel after guidance.
               The mask participates in normalization but cannot be sampled. */
            int best=0;
            for (int j=0;j<AUDIO_VOCAB;++j) {
                guided[j]=3.f*c[j]-2.f*u[j];
                if (j!=MASK_ID && guided[j]>guided[best]) best=j;
            }
            float peak=fmaxf(guided[best],guided[MASK_ID]),sum=0;
            for (int j=0;j<AUDIO_VOCAB;++j) sum+=expf(guided[j]-peak);
            float score=((guided[best]-peak)-logf(sum)-5.f*b)/5.f+noise;
            if (!isfinite(score)) return sg_fail(g,"nonfinite OmniVoice codebook score");
            ranks[unseen++]=(Candidate){pos,best,score};
        }
        if (sg_stop(g)) return -1;
    }
    if (count>unseen) return sg_fail(g,"invalid OmniVoice reveal schedule");
    qsort(ranks,(size_t)unseen,sizeof *ranks,by_confidence);
    for (int i=0;i<count;++i) codes[ranks[i].pos]=ranks[i].code;
    return 0;
}

static float shifted_time(int i) {
    float t=(float)i/STEPS;
    return 0.1f*t/(1.f-0.9f*t);
}

int omnivoice_generate(SpeechGraph *g,const char *text,unsigned seed,int **codes,int *frames) {
    if (!g || !codes || !frames) return -1;
    *codes=NULL;
    *frames=0;
    if (!text) return sg_fail(g,"OmniVoice requires text");
    int prompt[MAX_PROMPT],prefix=0,length=0;
    VoiceWeights w;
    int prepared=prepare_prompt(g,text,prompt,&prefix,&length);
    if (prepared) return prepared;
    if (bind_voice(g,&w)) return -1;
    const int rows=prefix+length,total=length*BOOKS;
    float *state=malloc((size_t)rows*WORK_WIDTH*sizeof(float));
    float *rope=malloc((size_t)rows*HEAD_DIM*sizeof(float));
    float *logits=malloc(2*(size_t)length*AUDIO_WIDTH*sizeof(float));
    int *result=malloc((size_t)total*sizeof(int));
    Candidate *ranks=malloc((size_t)total*sizeof *ranks);
    int status=-1;
    if (!state || !rope || !logits || !result || !ranks) {
        sg_fail(g,"unable to allocate OmniVoice generation workspace");
        goto cleanup;
    }
    float *uncond=logits+(size_t)length*AUDIO_WIDTH;
    uint64_t rng=(uint64_t)seed+UINT64_C(0x9e3779b97f4a7c15);
    make_rope(rope,rows);
    for (int j=0;j<total;++j) result[j]=MASK_ID;
    int remaining=total;
    for (int step=0;step<STEPS && remaining>0;++step) {
        int count=(int)ceil((double)total*((double)shifted_time(step+1)-shifted_time(step)));
        if (step==STEPS-1 || count>remaining) count=remaining;
        if (count==0) continue;
        if (voice_branch(g,&w,rope,state,prompt,prefix,result,length,logits) ||
            voice_branch(g,&w,rope,state,NULL,0,result,length,uncond) ||
            reveal(g,logits,uncond,result,length,ranks,count,&rng)) goto cleanup;
        remaining-=count;
    }
    if (sg_stop(g)) goto cleanup;
    *codes=result;
    *frames=length;
    result=NULL;
    status=0;
cleanup:
    free(ranks);
    free(result);
    free(logits);
    free(rope);
    free(state);
    return status;
}
