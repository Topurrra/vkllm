/* Map the target path in model_load/load_layer and ceiling.py to fc_forecast.
   The directory is already extent-, packing- and name-checked by model_meta.
   Look up only explicit runtime roles. A missing role, unexpected directory
   entry or unrepresentable schedule never becomes a plausible complete total. */
#include "forecast_model.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const ModelMeta *m;
    const VkllmHeader *h;
    const FcModelPass *p;
    FcModelResult *out;
    FcWorkload w;
    uint32_t used, deltas, kinds[4]; /* full, sliding, indexed full, indexed sliding */
    uint64_t body, experts;
    int overflow;
    FcKvGroup kv[4];
    FcStateTerm rec[3], idx[1];
} Map;

static uint64_t add(Map *m, uint64_t a, uint64_t b) {
    if (b > UINT64_MAX-a) { m->overflow=1; return 0; }
    return a+b;
}
static uint64_t times(Map *m, uint64_t a, uint64_t b) {
    if (a && b>UINT64_MAX/a) { m->overflow=1; return 0; }
    return a*b;
}
static uint64_t smaller(uint64_t a,uint64_t b) { return a<b?a:b; }
static void gap(Map *m, unsigned flag, const char *s) {
    m->out->gaps |= flag;
    if (!*m->out->reason) snprintf(m->out->reason,sizeof m->out->reason,"%s",s);
}
static int starts(const char *s,const char *p) { return strncmp(s,p,strlen(p))==0; }
static const VkllmTensor *lookup(Map *m,int l,const char *name,int needed,unsigned flag) {
    char key[120];
    if(l<0) snprintf(key,sizeof key,"%s",name);
    else snprintf(key,sizeof key,"layers.%d.%s",l,name);
    const VkllmTensor *t=model_meta_find(m->m,key);
    if(t) ++m->used;
    else if(needed) gap(m,flag,key);
    return t;
}
static void body_names(Map *m,int l,const char *const names[],int required) {
    for (;*names;names++) {
        const VkllmTensor *t=lookup(m,l,*names,required,FC_MODEL_BODY_GAP);
        if (t) m->body=add(m,m->body,t->nbytes);
    }
}
/* Norm vectors may be stored with leading singleton dimensions. Projection
   inputs flatten leading axes exactly as get_mat does. model_meta has already
   validated the packed extent, including per-row block scales and tails. */
static int shaped(const VkllmTensor *t,uint64_t rows,uint64_t cols,int norm) {
    if(!t || !t->ndim || !rows || !cols) return 0;
    if(norm) return t->type==WT_F32 && cols<=UINT64_MAX/4 && t->nbytes==cols*4;
    if(t->type==WT_I64 || t->shape[t->ndim-1]!=cols) return 0;
    for (unsigned j=0;j+1<t->ndim;j++) {
        if(rows%t->shape[j]) return 0;
        rows/=t->shape[j];
    }
    return rows==1;
}
static void mixer(Map *m,int l,const char *stem) {
    const int32_t *c=m->h->cfg;
    uint64_t width=(uint64_t)c[C_HC]*c[C_HIDDEN];
    static const char *const names[]={"hc_norm.weight","input_mix_weight_down.weight",
                                    "input_mix_weight_up.weight","block_inject_weight.weight"};
    uint64_t rank=c[C_HC_RANK]>0?(uint64_t)c[C_HC_RANK]:0;
    const uint64_t cols[]={width,width,rank,width}, rows[]={1,rank,width,(uint64_t)c[C_HC]};
    FcBytes *dst[]={&m->w.final_mix_norm,&m->w.final_mix_down,&m->w.final_mix_up};
    for (int j=0;j<(l<0?3:4);j++) {
        char key[96]; snprintf(key,sizeof key,"%s.%s",stem,names[j]);
        unsigned f=l<0?FC_MODEL_FINAL_GAP:FC_MODEL_BODY_GAP;
        const VkllmTensor *t=lookup(m,l,key,1,f);
        if(!shaped(t,rows[j],cols[j],j==0)) {
            gap(m,f,key); if(l<0) *dst[j]=(FcBytes){0,FC_MISSING};
        } else if(l<0) *dst[j]=FC_BYTES(t->nbytes);
        else m->body=add(m,m->body,t->nbytes);
    }
}
static int table(const VkllmTensor *t,uint32_t vocab,uint32_t hidden) {
    return t && t->type!=WT_I64 && t->ndim==2 && t->shape[0]>=vocab && t->shape[1]==hidden;
}
static void head(Map *m) {
    static const char *const names[]={"embed_tokens.weight","embed.weight","tok_embeddings.weight"};
    const VkllmTensor *e=NULL;
    for(size_t j=0;j<3;j++) {
        const VkllmTensor *v=lookup(m,-1,names[j],0,0);
        if(!e) e=v; /* first recognized alias is active; never charge both */
    }
    const VkllmTensor *h=lookup(m,-1,"lm_head.weight",0,0);
    if(!h) h=e;
    const uint32_t v=m->w.vocab, d=m->w.hidden;
    if(!table(e,v,d) || !table(h,v,d)) {gap(m,FC_MODEL_HEAD_GAP,"embedding/head geometry"); return;}
    int tied=e->offset==h->offset && e->nbytes==h->nbytes && e->type==h->type && e->shape[0]==h->shape[0];
    m->w.embedding_row=FC_BYTES(e->nbytes/e->shape[0]);
    m->w.head_row=FC_BYTES(h->nbytes/h->shape[0]);
    m->w.head=tied?FC_TIED_FULL:FC_FULL;
    if(!m->p->shortlist) return;
    int t=h->type;
    if(d%32 || !(t==WT_Q8||t==WT_Q4||t==WT_Q3||t==WT_IQ4NL||t==WT_KF4||t==WT_TQ2)) {
        m->out->shortlist_fallback=1; return;
    }
    m->w.shortlist=m->p->shortlist;
    m->w.head=tied?FC_TIED_SHORTLIST:FC_SHORTLIST;
}

static void layer(Map *m,int l) {
    const int32_t *c=m->h->cfg;
    static const char *const norms[]={"input_layernorm.weight","post_attention_layernorm.weight",NULL};
    static const char *const att[]={"self_attn.q_proj.weight","self_attn.k_proj.weight",
       "self_attn.v_proj.weight","self_attn.o_proj.weight",NULL};
    static const char *const att_opt[]={"self_attn.q_proj.bias","self_attn.k_proj.bias",
       "self_attn.v_proj.bias","self_attn.o_proj.bias","self_attn.q_norm.weight","self_attn.k_norm.weight",NULL};
    static const char *const lin[]={"linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight",
       "linear_attn.in_proj_b.weight","linear_attn.in_proj_a.weight","linear_attn.out_proj.weight",
       "linear_attn.conv1d.weight","linear_attn.A_log","linear_attn.dt_bias","linear_attn.norm.weight",NULL};
    static const char *const dense[]={"mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight",NULL};
    static const char *const dbias[]={"mlp.gate_proj.bias","mlp.up_proj.bias","mlp.down_proj.bias",NULL};
    static const char *const shared[]={"mlp.shared_expert.gate_proj.weight","mlp.shared_expert.up_proj.weight",
                                       "mlp.shared_expert.down_proj.weight",NULL};
    static const char *const sopt[]={"mlp.shared_expert_gate.weight","mlp.gate.e_score_correction_bias",NULL};
    static const char *const routed[]={"mlp.experts.gate_up_proj","mlp.experts.down_proj",NULL};
    static const char *const inorm[]={"self_attn.indexer.q_layernorm.weight","self_attn.indexer.k_layernorm.weight",NULL};
    if(c[C_HC]>1) {mixer(m,l,"attn_hyper_connection"); mixer(m,l,"mlp_hyper_connection");}
    else body_names(m,l,norms,1);
    unsigned kind=m->h->layer_types[l];
    if(!kind) {m->deltas++; body_names(m,l,lin,1);}
    else {
        body_names(m,l,att,1); body_names(m,l,att_opt,0);
        const VkllmTensor *ix=c[C_IDX_HEADS]>0?
            lookup(m,l,"self_attn.indexer.index_qk_proj.weight",0,0):NULL;
        if(ix) {m->body=add(m,m->body,ix->nbytes); body_names(m,l,inorm,1);}
        m->kinds[(kind==2)+(ix?2:0)]++;
    }
    const VkllmTensor *router=c[C_EXPERTS]>0?lookup(m,l,"mlp.gate.weight",0,0):NULL;
    if(!router) {body_names(m,l,dense,1); body_names(m,l,dbias,0);return;}
    m->body=add(m,m->body,router->nbytes); body_names(m,l,shared,1);body_names(m,l,sopt,0);
    const VkllmTensor *slim = model_meta_find(m->m, "moe.slim_map");
    for (const char *const *p=routed;*p;p++) {
        const VkllmTensor *t=lookup(m,l,*p,1,FC_MODEL_EXPERT_GAP);
        if(!t || t->ndim<2 || (!slim && (t->shape[0]!=(uint64_t)c[C_EXPERTS] || t->nbytes%(uint32_t)c[C_EXPERTS])) ||
           (slim && (t->shape[0]==0 || t->shape[0]>(uint64_t)c[C_EXPERTS] || t->nbytes%t->shape[0])))
            gap(m,FC_MODEL_EXPERT_GAP,*p);
        else m->experts=add(m,m->experts,t->nbytes);
    }
    if (slim) {
        static const char *const cold[]={"mlp.experts.cold_gate_up_proj","mlp.experts.cold_down_proj",NULL};
        for (const char *const *p=cold;*p;p++) {
            const VkllmTensor *t=lookup(m,l,*p,0,FC_MODEL_EXPERT_GAP);
            if (t) m->experts=add(m,m->experts,t->nbytes);
        }
    }
}
static int ple_weights(Map *m) {
    const int32_t *c=m->h->cfg; int l=c[C_PLE_LAYER];
    m->w.engram=FC_BYTES(0);
    if(l<0) return 0;
    if(l>=c[C_LAYERS]) {gap(m,FC_MODEL_ENGRAM_GAP,"invalid Engram layer");return 1;}
    static const char *const weights[]={"ple.key_proj.weight","ple.value_proj.weight","ple.norm_key.weight",
        "ple.norm_query.weight","ple.norm_conv.weight","ple.conv1d.weight",NULL};
    static const char *const setup[]={"ple.layer_multipliers","ple.head_vocab_sizes","ple.head_offsets",NULL};
    body_names(m,l,weights,1);
    for(const char *const *p=setup;*p;p++) (void)lookup(m,l,*p,1,FC_MODEL_ENGRAM_GAP);
    const VkllmTensor *t=lookup(m,l,"ple.engram.weight",1,FC_MODEL_ENGRAM_GAP);
    uint64_t heads=c[C_NGRAM]>1 && c[C_HEADS_PER_NGRAM]>0?
        (uint64_t)(c[C_NGRAM]-1)*c[C_HEADS_PER_NGRAM]:0;
    if(!t || t->ndim!=2 || !heads || heads>64 || c[C_NGRAM]>8 || c[C_PLE_DIM]<=0 ||
       (uint64_t)c[C_PLE_DIM]%heads || (uint64_t)c[C_PLE_DIM]/heads!=t->shape[1])
        gap(m,FC_MODEL_ENGRAM_GAP,"Engram lookup geometry");
    else m->w.engram=FC_BYTES(times(m,times(m,heads,t->nbytes/t->shape[0]),m->p->rows));
    return 1;
}
static int inactive(const char *s) {
    return starts(s,"visual.") || starts(s,"vision.") || starts(s,"mtp.") || starts(s,"dflash.")
        || starts(s,"draft.") || starts(s,"solospec.") || starts(s,"jev.") || starts(s,"chat.")
        || starts(s,"rope.") || starts(s,"hadamard.") || starts(s,"moe.") || starts(s,"mla.")
        || (starts(s,"layers.") && strstr(s,".cols.")!=NULL);
}
/* Group the at most 256 physical layers by shared geometry. Only the two
   supported families reach this point: unlike Gemma, each attention layer
   owns and writes its own KV rows. Positions are summed across consecutive
   rows, never multiplied by the number of query heads. */
static void state(Map *m,int ple) {
    const int32_t *c=m->h->cfg; const FcModelPass *p=m->p;
    uint64_t pos[4]={0}, idxrd=0, idxwr=0, history=0, ple_history=0;
    int nt=c[C_LAYERS]-(int)m->deltas, hd=c[C_HEAD_DIM];
    int idx=m->kinds[2]+m->kinds[3]>0;
    uint32_t ratio=c[C_IDX_RATIO]>0?(uint32_t)c[C_IDX_RATIO]:0;
    uint32_t budget=c[C_IDX_BUDGET]>0?(uint32_t)c[C_IDX_BUDGET]:0;
    uint32_t window=c[C_WINDOW]>0?(uint32_t)c[C_WINDOW]:0;
    uint32_t conv=c[C_CONV_K]>0?(uint32_t)c[C_CONV_K]:0;
    int good_idx=!idx || (ratio && budget>=ratio && c[C_IDX_DIM]>0);
    int good_window=!(m->kinds[1]+m->kinds[3]) || window>0;
    int good_delta=!m->deltas || (conv && c[C_LIN_NK]>0 && c[C_LIN_NV]>0 &&
                                  c[C_LIN_DK]>0 && c[C_LIN_DV]>0);
    int good_ple=!ple || (c[C_NGRAM]>1 && c[C_NGRAM]<=8 && c[C_PLE_CONV_K]>0);
    int good_heads=!nt || (c[C_KV_HEADS]>0 && c[C_HEADS]%c[C_KV_HEADS]==0);
    if(!good_idx||!good_window||!good_delta||!good_ple||!good_heads)
        gap(m,FC_MODEL_STATE_GAP,"incomplete attention/index/recurrent geometry");
    m->out->effective_kv=(nt && hd%64==0)?p->kv:FC_KV_F16;
    m->out->kv_fallback=p->kv!=m->out->effective_kv;
    for(uint32_t i=0;i<p->rows;i++) {
        uint64_t n=(uint64_t)p->context-p->rows+1+i;
        uint64_t sliding=smaller(n,window), dense=n;
        if(p->selected_kv) dense=smaller(n,p->selected_kv);
        pos[0]+=dense; pos[1]+=sliding;
        if(idx && good_idx) {
            uint64_t groups=n/ratio,tail=n%ratio,gb=budget/ratio;
            if(groups>gb) {pos[2]+=gb*ratio+tail;pos[3]+=gb*ratio+tail;idxrd+=groups;}
            else {pos[2]+=n;pos[3]+=sliding;}
            idxwr++;
            if(!tail) {idxrd+=ratio;idxwr++;}
        }
        if(m->deltas && good_delta) history+=smaller(n-1,conv-1);
        if(ple && good_ple) ple_history+=smaller((n-1)/(unsigned)c[C_NGRAM],
                                                   (unsigned)c[C_PLE_CONV_K]-1);
    }
    FcBytes rb={0,FC_MISSING};
    if(nt && fc_kv_row_bytes(m->out->effective_kv,(uint32_t)hd,&rb)!=FC_OK)
        gap(m,FC_MODEL_STATE_GAP,"KV row shape");
    m->w.kv=m->kv; m->w.kv_complete=good_heads;
    for (int j=0;j<4;j++) if(m->kinds[j]) {
        /* Unresolved read selection need not erase known owner writes. */
        FcBytes positions=((j&1)&&!good_window) || (j>=2&&!good_idx)?
                          (FcBytes){0,FC_MISSING}:FC_BYTES(pos[j]);
        m->kv[m->w.n_kv++]=(FcKvGroup){m->kinds[j],(uint32_t)c[C_KV_HEADS],rb,positions,FC_BYTES(p->rows)};
    }
    m->w.index=(FcStateList){m->idx,0,good_idx};
    if(idx && good_idx) {
        uint64_t visits=m->kinds[2]+m->kinds[3];
        m->idx[0]=(FcStateTerm){FC_BYTES((uint64_t)4*c[C_IDX_DIM]), FC_BYTES(times(m,idxrd,visits)),
                                FC_BYTES(times(m,idxwr,visits))};
        m->w.index.n=1;
    }
    m->w.recurrent=(FcStateList){m->rec,0,good_delta && good_ple};
    if(m->deltas && good_delta) {
        /* Same units as fc_delta_terms, summed over the actual contexts. */
        FcStatus s=fc_delta_terms(1,1,c[C_LIN_NK],c[C_LIN_NV],c[C_LIN_DK],c[C_LIN_DV],conv,m->rec);
        if(s!=FC_OK) {m->overflow=1;return;}
        FcBytes visits=FC_BYTES((uint64_t)m->deltas*p->rows);
        m->rec[0].read_units=m->rec[0].write_units=m->rec[1].write_units=visits;
        m->rec[1].read_units=FC_BYTES(times(m,history,m->deltas));
        m->w.recurrent.n=2;
    }
    if(ple && good_ple) {
        uint64_t width=(uint64_t)c[C_HIDDEN]*(c[C_HC]>1?c[C_HC]:1);
        m->rec[m->w.recurrent.n++]=(FcStateTerm){FC_BYTES(times(m,4,width)),
                                                  FC_BYTES(ple_history),FC_BYTES(p->rows)};
    }
}
static FcModelStatus failure(FcModelResult *r,FcModelStatus s,const char *msg) {
    *r=(FcModelResult){0};
    snprintf(r->reason,sizeof r->reason,"%s",msg);
    return s;
}
FcModelStatus fc_forecast_model(const ModelMeta *meta,const FcModelPass *p,FcModelResult *out) {
    if(!out) return FC_MODEL_BAD_INPUT;
    *out=(FcModelResult){0};
    const VkllmHeader *h=model_meta_header(meta);
    if(!h||!p||!p->rows||p->rows>65536||p->scored_rows>p->rows||
       p->context<p->rows||p->context>INT_MAX||p->kv<FC_KV_F16||p->kv>FC_KV_BIPHASIC||
       (p->selected_kv && p->rows!=1))
        return failure(out,FC_MODEL_BAD_INPUT,"invalid metadata or target pass geometry");
    const int32_t *c=h->cfg;
    if(!((c[C_FAMILY]==FAMILY_QWEN35 && !c[C_EXPERTS]) ||
         (c[C_FAMILY]==FAMILY_QWEN4 && c[C_EXPERTS]>0)))
        return failure(out,FC_MODEL_UNSUPPORTED,"only Qwen3.5/3.6 dense and Qwen4 MoE are mapped");
    if(c[C_LAYERS]<1 || (size_t)c[C_LAYERS]>sizeof h->layer_types || p->shortlist>(uint32_t)c[C_VOCAB])
        return failure(out,FC_MODEL_BAD_INPUT,"layer count or shortlist outside valid range");
    Map m={0}; m.m=meta;m.h=h;m.p=p;m.out=out;
    FcWorkload *w=&m.w;
    w->rows=p->rows;w->scored_rows=p->scored_rows;
    w->hidden=(uint32_t)c[C_HIDDEN];w->vocab=(uint32_t)c[C_VOCAB];
    w->include_pcie=p->include_pcie;w->include_storage=p->include_storage;
    w->storage_bytes=p->storage_bytes;w->expert_miss_fraction=p->expert_miss_fraction;
    w->local_bw=p->local_bw;w->pcie_bw=p->pcie_bw;w->storage_bw=p->storage_bw;
    w->routed_actual=p->routed_actual;
    w->final_mix_norm=w->final_mix_down=w->final_mix_up=w->per_layer_embedding=FC_BYTES(0);
    head(&m);
    if(c[C_HC]>1) {
        mixer(&m,-1,"hyper_connection_mixer");
        (void)lookup(&m,-1,"norm.weight",0,0); /* mutually exclusive loader path */
    } else {
        static const char *const norm[]={"norm.weight",NULL}; body_names(&m,-1,norm,1);
    }
    for(int l=0;l<c[C_LAYERS];l++) layer(&m,l);
    int ple=ple_weights(&m);
    for(uint32_t i=0;i<h->n_tensors;i++) {
        const VkllmTensor *t=model_meta_tensor(meta,i);
        if(inactive(t->name)) ++m.used;
    }
    if(m.used!=h->n_tensors) gap(&m,FC_MODEL_UNCLASSIFIED,"unclassified directory entries (not counted as body)");
    if(c[C_EXPERTS] && !m.experts) gap(&m,FC_MODEL_EXPERT_GAP,"missing routed experts");
    w->routing_known=1; w->experts=c[C_EXPERTS]; w->top_k=c[C_TOPK];
    if(!(out->gaps&FC_MODEL_EXPERT_GAP)) w->routed_all=FC_BYTES(m.experts);
    if(!(out->gaps&FC_MODEL_BODY_GAP)) w->body=FC_BYTES(m.body);
    if(out->gaps&FC_MODEL_ENGRAM_GAP) w->engram=(FcBytes){0,FC_MISSING};
    state(&m,ple);
    /* An unmatched directory entry might be active. Never return a complete
       bound just because one target path happens not to score the head. */
    if(!out->gaps) w->unresolved=FC_BYTES(0);
    if(m.overflow) return failure(out,FC_MODEL_OVERFLOW,"overflow mapping model traffic");
    FcStatus s=fc_forecast(w,&out->traffic);
    if(s!=FC_OK) return failure(out,s==FC_OVERFLOW?FC_MODEL_OVERFLOW:FC_MODEL_BAD_INPUT,
                                s==FC_OVERFLOW?"forecast arithmetic overflow":"invalid workload or transfer evidence");
    return out->gaps?FC_MODEL_PARTIAL:FC_MODEL_OK;
}
