/* Shared runtime for the pinned text families and their CLI adapter. */
#include "text_cli.h"
#include "setup.h"
#include "text_pack.h"
#include "nl_model.h"
#include "nl_token.h"
#include "diffusiongemma.h"
#include "dg_math.h"
#include "dg_model.h"
#include "dg_token.h"
#include "kernels.h"
#include "platform.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

enum {
    TEXT_MAX_CONTEXT=1048576, TEXT_MAX_PROMPT_BYTES=65536,
    CHAT_LINE_CAP=TEXT_MAX_PROMPT_BYTES+2, LIGHTNING_CLOSE_TOKENS=2
};

typedef struct {
    const char *model, *prompt, *prompt_ids, *root;
    int raw, ids, interactive, verify, threads, context, limit, seed, seed_set;
} Options;

static int parse_count(const char *s,int max) {
    int v=0;
    if (!s || !*s) return -1;
    for(;*s;s++) {
        int digit=*s-'0';
        if ((unsigned)digit>9 || v>(max-digit)/10) return -1;
        v=10*v+digit;
    }
    return v;
}

static int parse(int argc,char **argv,Options *o) {
    o->threads=cpu_count();
    if (o->threads<=0) o->threads=1;
    if (o->threads>256) o->threads=256;
    o->context=4096; o->limit=128;
    int c=0,n=0,t=0;
    for(int i=2;i<argc;i++) {
        const char *a=argv[i];
        if (!strcmp(a,"--raw")) o->raw=1;
        else if (!strcmp(a,"--ids")) o->ids=1;
        else if (!strcmp(a,"--interactive")) o->interactive=1;
        else if (!strcmp(a,"--verify-weights")) o->verify=1;
        else if (i+1==argc) return -1;
        else if (!strcmp(a,"-m") && !o->model) o->model=argv[++i];
        else if (!strcmp(a,"--models-dir") && !o->root) o->root=argv[++i];
        else if (!strcmp(a,"-p") && !o->prompt) o->prompt=argv[++i];
        else if (!strcmp(a,"--prompt-ids") && !o->prompt_ids) o->prompt_ids=argv[++i];
        else if (!strcmp(a,"-c") && !c++) o->context=parse_count(argv[++i],TEXT_MAX_CONTEXT);
        else if (!strcmp(a,"-n") && !n++) o->limit=parse_count(argv[++i],TEXT_MAX_CONTEXT);
        else if (!strcmp(a,"-t") && !t++) o->threads=parse_count(argv[++i],256);
        else if (!strcmp(a,"--seed") && !o->seed_set) {
            o->seed_set=1;
            o->seed=parse_count(argv[++i],2147483647);
            if (o->seed<0) return -1;
        }
        else if (!strcmp(a,"--gpu")) { if (strcmp(argv[++i],"0")) return -1; }
        else return -1;
    }
    if (o->interactive && (o->prompt || o->prompt_ids || o->raw)) return -1;
    if (!o->interactive && (!!o->prompt==!!o->prompt_ids || (o->raw && o->prompt_ids))) return -1;
    return !o->model || !*o->model ||
           (o->prompt && (!*o->prompt || strlen(o->prompt)>TEXT_MAX_PROMPT_BYTES)) ||
           o->context<=0 || o->threads<=0 || o->limit<=0 || o->limit>=o->context ? -1:0;
}

/* Already formatted token IDs for reference comparisons. Refuse trailing
   garbage, oversized inputs and out-of-vocabulary IDs. */
static int read_ids(const char *path,int *ids,int cap,int vocab) {
    FILE *f=fopen_utf8(path,"rb");
    if (!f) return -1;
    int n=0,id=-1,bytes=0,ok=0;
    for(;;) {
        int c=fgetc(f);
        if (++bytes>16*1024*1024 || ctrlc_pressed()) break;
        if (c>='0' && c<='9') {
            if (id<0) id=0;
            id=id*10+c-'0';
            if (id>=vocab) break;
        } else if (c==EOF || c==' ' || c=='\t' || c=='\r' || c=='\n') {
            if (id>=0) {
                if (n>=cap) break;
                ids[n++]=id;
                id=-1;
            }
            if (c==EOF) { ok=!ferror(f); break; }
        } else break;
    }
    fclose(f);
    return ok?n:-1;
}

enum { CHAT_EOF=-1, CHAT_INVALID=-2, CHAT_READ_ERROR=-3 };

/* Consume a whole line even on overflow. A rejected tail must never become
   a second user message. The spare byte permits a final CR before LF. */
static int read_chat_line(char line[CHAT_LINE_CAP]) {
    int n=0,invalid=0;
#ifdef _WIN32
    HANDLE in=GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(in,&mode)) {
        wchar_t wide[CHAT_LINE_CAP], chunk[512];
        for (;;) {
            DWORD got=0;
            if (!ReadConsoleW(in,chunk,512,&got,NULL)) return CHAT_READ_ERROR;
            if (!got || ctrlc_pressed()) return CHAT_EOF;
            if (!n && got==1 && chunk[0]==26) return CHAT_EOF;
            int ended=chunk[got-1]==L'\n';
            for (DWORD i=0;i<got-(DWORD)ended;++i) {
                if (!chunk[i] || n==CHAT_LINE_CAP-1) invalid=1;
                else wide[n++]=chunk[i];
            }
            if (ended) break;
        }
        if (n && wide[n-1]==L'\r') --n;
        if (invalid) return CHAT_INVALID;
        if (n==1 && wide[0]==26) return CHAT_EOF;
        int bytes=n?WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,wide,n,
                                      line,TEXT_MAX_PROMPT_BYTES,NULL,NULL):0;
        if (n && !bytes) return CHAT_INVALID;
        line[bytes]=0;
        return bytes;
    }
#endif
    for (;;) {
        if (ctrlc_pressed()) return CHAT_EOF;
        int c=fgetc(stdin);
        if (c==EOF) {
            if (ferror(stdin)) return CHAT_READ_ERROR;
            if (!invalid && !n) return CHAT_EOF;
            break;
        }
        if (c=='\n') break;
        if (!c || n==CHAT_LINE_CAP-1) invalid=1;
        else line[n++]=(char)c;
    }
    if (n && line[n-1]=='\r') --n;
    if (invalid || n>TEXT_MAX_PROMPT_BYTES) return CHAT_INVALID;
    line[n]=0;
    return n;
}

struct TextRuntime {
    TextPack *pack;
    NLModel *nl;
    NLToken *nl_token;
    DGModel *dg;
    DGToken *dg_token;
    int *ids;
    float *logits;
    uint32_t *dg_input;
    int context, quiet, family, ram_unknown;
    uint64_t workspace;
};

typedef struct {
    TextRuntime *rt;
    const TextRequest *request;
    TextOutputFn output;
    TextCancelFn cancel;
    void *ctx;
    TextResult result;
    char *err;
    size_t cap;
    const char *label;
    int cancelled;
    char pending[4];
    int pending_count, pending_size;
} Run;

static int run_cancelled(void *ctx) {
    Run *r=ctx;
    if (!r->cancelled)
        r->cancelled=ctrlc_pressed() || (r->cancel && r->cancel(r->ctx));
    return r->cancelled;
}

static int run_error(Run *r,const char *message) {
    if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
    snprintf(r->err,r->cap,"%s",message);
    return TEXT_RUN_ERROR;
}

static int write_text(Run *r,const char *text,size_t size) {
    if (!r->output || !size) return TEXT_RUN_OK;
    if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
    if (r->output(r->ctx,text,size)) return run_error(r,"output failed");
    return TEXT_RUN_OK;
}

/* Buffer an incomplete UTF-8 scalar across pieces. Replace invalid bytes
   and unsafe terminal controls before delivering complete UTF-8 spans. */
static int replace_pending(Run *r) {
    r->pending_count=0;
    return write_text(r,"\xef\xbf\xbd",3);
}

static int printable(unsigned byte) {
    return (byte>=32 && byte<127) || byte=='\n' || byte=='\t';
}

static int emit_piece(Run *r,const uint8_t *piece,int size) {
    int start=0;
    for (int i=0;i<size;i++) {
        unsigned byte=piece[i];
        if (!r->pending_count && printable(byte)) continue;
        int status=write_text(r,(const char *)piece+start,(size_t)(i-start));
        if (status) return status;
        start=i+1;
        if (r->pending_count && (byte&192)!=128) {
            status=replace_pending(r);
            if (status) return status;
            if (printable(byte)) {
                start=i;
                continue;
            }
        }
        if (!r->pending_count) {
            if (byte<194 || byte>244) {
                status=replace_pending(r);
                if (status) return status;
                continue;
            }
            r->pending_size=byte<224?2:byte<240?3:4;
        }
        r->pending[r->pending_count++]=(char)byte;
        if (r->pending_count==r->pending_size) {
            unsigned a=(uint8_t)r->pending[0], b=(uint8_t)r->pending[1];
            if ((a==194 && b<160) || (a==224 && b<160) || (a==237 && b>=160) ||
                (a==240 && b<144) || (a==244 && b>=144)) {
                status=replace_pending(r);
            } else {
                status=write_text(r,r->pending,(size_t)r->pending_count);
                r->pending_count=0;
            }
            if (status) return status;
        }
    }
    return write_text(r,(const char *)piece+start,(size_t)(size-start));
}

static int emit_token(Run *r,int id) {
    if (r->request->ids) {
        char line[24];
        int size=snprintf(line,sizeof line,"%d\n",id);
        return write_text(r,line,(size_t)size);
    }
    int size=0;
    const uint8_t *piece=r->rt->nl?nl_piece(r->rt->nl_token,id,&size):
                                   dg_piece(r->rt->dg_token,id,&size);
    if (!piece || size<0) return run_error(r,"invalid decoded piece");
    return emit_piece(r,piece,size);
}

static int prompt_room(const TextRuntime *rt,int limit) {
    if (limit<1 || limit>=rt->context) return 0;
    int reserve=rt->family==TP_DIFFUSION_GEMMA?
                ((limit+DG_CANVAS-1)/DG_CANVAS)*DG_CANVAS:limit;
    return rt->context-reserve;
}

static int valid_message(const char *message) {
    return message && *message && strlen(message)<=TEXT_MAX_PROMPT_BYTES;
}

static int encode_request(TextRuntime *rt,const TextRequest *q,int room,
                          char *err,size_t cap) {
    if (room<1) {
        snprintf(err,cap,"context must fit the prompt and output budget%s",
                 rt->family==TP_DIFFUSION_GEMMA?" rounded up to whole DiffusionGemma canvases":"");
        return -1;
    }
    if (!q || (!!q->prompt+!!q->prompt_ids+!!q->turns)!=1 ||
        (q->raw!=0 && q->raw!=1) || (q->turns && (q->turn_count<1 ||
        !(q->turn_count&1) || q->turn_count>room)) || (!q->turns && q->turn_count) ||
        ((q->system || q->prompt_ids || q->turns) && q->raw) ||
        (q->system && (q->prompt_ids || strlen(q->system)>TEXT_MAX_PROMPT_BYTES)) ||
        (q->prompt && !valid_message(q->prompt))) {
        snprintf(err,cap,"invalid text request");
        return -1;
    }
    if (q->turns) {
        for (int i=0;i<q->turn_count;i++) {
            /* Empty assistant responses can occur when the first ID is EOS. */
            if (!q->turns[i] || (!(i&1) && !*q->turns[i]) ||
                strlen(q->turns[i])>TEXT_MAX_PROMPT_BYTES) {
                snprintf(err,cap,"invalid chat message");
                return -1;
            }
        }
    }

    int n;
    if (rt->family==TP_LIGHTNING) {
        if (q->seed_set) {
            snprintf(err,cap,"--seed applies only to DiffusionGemma");
            return -1;
        }
        if (q->prompt_ids)
            n=read_ids(q->prompt_ids,rt->ids,room,NL_TOKEN_VOCAB);
        else if (q->turns)
            n=nl_encode_messages(rt->nl_token,q->system,q->turns,q->turn_count,rt->ids,room);
        else if (q->system)
            n=nl_encode_turn_system(rt->nl_token,q->system,q->prompt,1,rt->ids,room);
        else
            n=nl_encode(rt->nl_token,q->prompt,q->raw,rt->ids,room);
    } else {
        if (q->system || (q->turns && q->turn_count!=1)) {
            snprintf(err,cap,"DiffusionGemma chat accepts one user message");
            return -1;
        }
        if (q->sample || (q->seed_set && q->seed<0)) {
            snprintf(err,cap,"DiffusionGemma requires its canvas sampler and a nonnegative seed");
            return -1;
        }
        n=q->prompt_ids?read_ids(q->prompt_ids,rt->ids,room,DG_VOCAB):
                        dg_encode(rt->dg_token,q->turns?q->turns[0]:q->prompt,q->raw,rt->ids,room);
        for (int i=0;i<n;i++) {
            if (!dg_prompt_allowed(rt->ids[i])) {
                snprintf(err,cap,"unsupported tool or media prompt token %d",rt->ids[i]);
                return -1;
            }
            rt->dg_input[i]=(uint32_t)rt->ids[i];
        }
    }
    if (n<=0 || n>room) {
        snprintf(err,cap,"invalid prompt, unsupported marker or prompt exceeds %d tokens",room);
        return -1;
    }
    return n;
}

static int admit(TextRuntime *rt,uint64_t bytes,char *err,size_t cap) {
    SysMemorySnapshot memory;
    sys_memory_snapshot(&memory);
    rt->ram_unknown=!(memory.valid&SYS_MEM_HOST_AVAILABLE);
    if (rt->ram_unknown || bytes<=memory.host_available_bytes) return 1;
    snprintf(err,cap,"need at least %" PRIu64 " workspace bytes, only %" PRIu64 " available",
             bytes,memory.host_available_bytes);
    return 0;
}

void text_runtime_close(TextRuntime *rt) {
    if (!rt) return;
    nl_close(rt->nl);
    nl_token_close(rt->nl_token);
    dg_close(rt->dg);
    dg_token_close(rt->dg_token);
    free(rt->ids);
    free(rt->logits);
    free(rt->dg_input);
    tp_close(rt->pack);
    free(rt);
}

int text_runtime_family(const TextRuntime *rt) { return rt?rt->family:0; }

unsigned text_runtime_caps(const TextRuntime *rt) {
    if (!rt) return 0;
    /* Lightning owns a committed recurrent/KV prefix and supports clearing it
       and continuing a formatted user/assistant conversation. DiffusionGemma
       is a canvas denoiser: requests are independent and resettable, but its
       finalized canvases do not form a continuation history. Neither family
       currently exposes portable checkpoints or truncation. */
    return SESSION_RESET | (rt->family==TP_LIGHTNING?SESSION_CONTINUE:0);
}

static TextRuntime *runtime_prepare(const char *path,const TextRuntimeOptions *opts,
                                    char *err,size_t cap) {
    if (cap) *err=0;
    if (!path || !*path || !opts || opts->threads<0 || opts->threads>256 ||
        opts->context<1 || opts->context>TEXT_MAX_CONTEXT) {
        snprintf(err,cap,"invalid text runtime options");
        return NULL;
    }
    const char *cpu=kernels_cpu_check();
    if (cpu) {
        snprintf(err,cap,"%s",cpu);
        return NULL;
    }
    TextRuntime *rt=calloc(1,sizeof *rt);
    if (!rt) {
        snprintf(err,cap,"cannot allocate text runtime");
        return NULL;
    }
    rt->context=opts->context;
    rt->quiet=opts->quiet;
    rt->pack=tp_open(path,opts->verify_weights,err,cap);
    if (!rt->pack || ctrlc_pressed()) goto fail;
    rt->family=tp_family(rt->pack);
    if (opts->expected_family && rt->family!=opts->expected_family) {
        snprintf(err,cap,"model family changed while opening the text package");
        goto fail;
    }

    if (opts->head_device && rt->family!=TP_LIGHTNING) {
        snprintf(err,cap,"GPU head projection applies only to Nemotron Lightning");
        goto fail;
    }
    size_t size;
    const uint8_t *blob=tp_tokenizer(rt->pack,&size);
    uint64_t buffers=(uint64_t)rt->context*sizeof *rt->ids;
    if (rt->family==TP_LIGHTNING) {
        buffers+=NL_TOKEN_VOCAB*sizeof *rt->logits;
        if (!admit(rt,(128ull<<20)+3200ull*(uint64_t)rt->context+buffers,err,cap)) goto fail;
        rt->nl_token=nl_token_open(blob,size,err,cap);
        if (!rt->nl_token) goto fail;
        rt->logits=malloc(NL_TOKEN_VOCAB*sizeof *rt->logits);
        if (!rt->logits) goto no_memory;
        rt->workspace=buffers+tp_heap(rt->pack)+nl_token_memory(rt->nl_token);
    } else if (rt->family==TP_DIFFUSION_GEMMA) {
        uint64_t core=dg_memory(rt->context);
        if (!core || rt->context<=DG_CANVAS) {
            snprintf(err,cap,"DiffusionGemma context must exceed %d and be at most %d",
                     DG_CANVAS,DG_CONTEXT);
            goto fail;
        }
        buffers+=(uint64_t)rt->context*sizeof *rt->dg_input;
        rt->workspace=core+dg_canvas_workspace_bytes()+dg_math_workspace_bytes()+
                      buffers+tp_heap(rt->pack);
        if (!admit(rt,rt->workspace+(32ull<<20),err,cap)) goto fail;
        rt->dg_token=dg_token_open(blob,size,err,cap);
        if (!rt->dg_token) goto fail;
        rt->dg_input=malloc((size_t)rt->context*sizeof *rt->dg_input);
        if (!rt->dg_input) goto no_memory;
    } else {
        snprintf(err,cap,"unsupported text package family");
        goto fail;
    }
    rt->ids=malloc((size_t)rt->context*sizeof *rt->ids);
    if (rt->ids) return rt;
no_memory:
    snprintf(err,cap,"cannot allocate text request buffers");
fail:
    text_runtime_close(rt);
    return NULL;
}

static int runtime_bind(TextRuntime *rt,const TextRuntimeOptions *opts,char *err,size_t cap) {
    int threads=opts->threads;
    if (ctrlc_pressed()) return 0;
    if (!pool_size()) {
        if (!threads) {
            threads=cpu_count();
            if (threads>256) threads=256;
        }
        kernels_init();
        pool_init(threads);
    }
    if (rt->family==TP_LIGHTNING) {
        rt->nl=nl_open(rt->pack,rt->context,err,cap);
        if (!rt->nl) return 0;
        rt->workspace+=nl_memory(rt->nl);
    } else {
        rt->dg=dg_open(rt->pack,rt->context,err,cap);
        if (!rt->dg) return 0;
    }
    if (!tp_complete(rt->pack)) {
        snprintf(err,cap,"incomplete or unexpected text model tensors");
        return 0;
    }
    if (opts->head_device && nl_enable_gpu_head(rt->nl,opts->head_device,err,cap)) return 0;
    if (sys_memory_reporting()) {
        fprintf(stderr,"MEMORY_NATIVE family=%s mapped=%" PRIu64 " workspace=%" PRIu64
                " basis=%s units=bytes\n",rt->nl?"lightning":"diffusiongemma",
                tp_mapped(rt->pack),rt->workspace,rt->nl?"retained-subtotal":"workspace-estimate");
        sys_memory_report("native-text","load");
    }
    return 1;
}

TextRuntime *text_runtime_open(const char *path,const TextRuntimeOptions *opts,
                               char *err,size_t cap) {
    TextRuntime *rt=runtime_prepare(path,opts,err,cap);
    if (rt && !runtime_bind(rt,opts,err,cap)) {
        text_runtime_close(rt);
        return NULL;
    }
    return rt;
}

int text_runtime_count(TextRuntime *rt,const TextRequest *request,int *count) {
    if (!rt || !count) return TEXT_RUN_INVALID;
    *count=0;
    if (ctrlc_pressed()) return TEXT_RUN_CANCELLED;
    int n=encode_request(rt,request,rt->context,NULL,0);
    if (ctrlc_pressed()) return TEXT_RUN_CANCELLED;
    if (n<0) return TEXT_RUN_INVALID;
    *count=n;
    return TEXT_RUN_OK;
}

static int lightning_turn(Run *r,int n,const int *close_ids) {
    TextRuntime *rt=r->rt;
    const TextRequest *q=r->request;
    double begin=now_sec();
    for (int i=0;i<n;i++) {
        if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
        float *scores=i+1==n?rt->logits:NULL;
        if (nl_step(rt->nl,rt->ids[i],scores)) {
            if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
            snprintf(r->err,r->cap,"prefill failed at token %d",i);
            return TEXT_RUN_ERROR;
        }
    }
    double ready=now_sec();
    r->result.prefill_s=ready-begin;
    while (r->result.output_tokens<q->limit) {
        if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
        int best=-1;
        for (int j=0;j<NL_TOKEN_VOCAB;j++) {
            if (!isfinite(rt->logits[j])) return run_error(r,"nonfinite output scores");
            if (q->sample || (close_ids && j<NL_TOKEN_ADDED &&
                              j!=NL_TOKEN_EOS && j!=NL_TOKEN_IM_END)) continue;
            if (best<0 || rt->logits[j]>rt->logits[best]) best=j;
        }
        if (q->sample)
            best=q->sample(q->sample_ctx,rt->logits,NL_TOKEN_VOCAB,r->result.output_tokens);
        if (best<0 || best>=NL_TOKEN_VOCAB) return run_error(r,"sampler returned an invalid ID");
        if (best==NL_TOKEN_EOS || best==NL_TOKEN_IM_END) {
            r->result.stop_token=best;
            break;
        }
        if (!r->result.output_tokens) r->result.first_token_s=now_sec()-begin;
        /* Count a selected ID once even if a server stop sequence ends
           inside one of the token's UTF-8 spans. */
        r->result.output_tokens++;
        int status=emit_token(r,best);
        if (status) return status;

        /* For a live conversation, commit even the last ID at the budget. */
        int more=r->result.output_tokens<q->limit;
        if ((close_ids || more) && nl_step(rt->nl,best,more?rt->logits:NULL))
            return run_error(r,"could not advance text generation");
    }
    if (r->pending_count) {
        int status=replace_pending(r);
        if (status) return status;
    }
    if (close_ids) {
        /* EOS and a budget stop both close the same assistant template. */
        for (int i=0;i<LIGHTNING_CLOSE_TOKENS;i++)
            if (nl_step(rt->nl,close_ids[i],NULL))
                return run_error(r,"could not close the assistant turn");
    }
    r->result.generation_s=now_sec()-ready;
    return run_cancelled(r)?TEXT_RUN_CANCELLED:TEXT_RUN_OK;
}

typedef struct { Run *run; uint64_t rng; } Generation;

static uint64_t splitmix(Generation *g) {
    uint64_t z=(g->rng+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}

static int draw_ids(void *ctx,uint32_t *ids) {
    Generation *g=ctx;
    _Static_assert(DG_VOCAB==(1u<<18),"uniform 18-bit vocab");
    for (int i=0;i<DG_CANVAS;i++) ids[i]=(uint32_t)(splitmix(g)>>46);
    return run_cancelled(g->run);
}

static int uniforms(void *ctx,double *values) {
    Generation *g=ctx;
    for (int i=0;i<DG_CANVAS;i++) values[i]=(double)(splitmix(g)>>11)*0x1p-53;
    return run_cancelled(g->run);
}

static int canvas_cancelled(void *ctx) { return run_cancelled(((Generation *)ctx)->run); }

static int decode(void *ctx,uint32_t prefix,unsigned remaining,const uint32_t *draft,
                  const uint16_t *previous,float *scores) {
    Run *r=((Generation *)ctx)->run;
    if (run_cancelled(r)) return 1;
    if (r->label) fprintf(stderr,"%s: prefix=%u, denoising pass %u/%d\n",
                         r->label,(unsigned)prefix,DG_MAX_STEPS-remaining+1,DG_MAX_STEPS);
    return dg_decode(r->rt->dg,prefix,remaining,draft,previous,scores);
}

static int diffusion_turn(Run *r,int n) {
    const TextRequest *q=r->request;
    Generation g={r,q->seed_set?(uint64_t)q->seed:1};
    DGCallbacks cb={&g,decode,draw_ids,uniforms,canvas_cancelled};
    DGModel *model=r->rt->dg;
    double begin=now_sec();
    if (dg_append(model,r->rt->dg_input,(size_t)n))
        return run_error(r,"prompt encoding failed");

    double ready=now_sec();
    r->result.prefill_s=ready-begin;
    while (r->result.output_tokens<q->limit) {
        DGResult canvas;
        DGStatus status=dg_generate_canvas(&cb,(uint32_t)n,
                                            (size_t)(q->limit-r->result.output_tokens),&canvas);
        if (status==DG_CANCELLED || run_cancelled(r)) return TEXT_RUN_CANCELLED;
        if (status!=DG_OK || !canvas.count) {
            snprintf(r->err,r->cap,"canvas failed (status %d), %d earlier tokens emitted",
                     (int)status,r->result.output_tokens);
            return TEXT_RUN_ERROR;
        }
        r->result.passes+=(int)canvas.steps;
        if (canvas.eos) r->result.stop_token=(int)canvas.ids[canvas.count-1];
        unsigned usable=canvas.count-(unsigned)canvas.eos;
        for (unsigned i=0;i<usable;i++) {
            if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
            if (!r->result.output_tokens) r->result.first_token_s=now_sec()-begin;
            r->result.output_tokens++;
            int rc=emit_token(r,(int)canvas.ids[i]);
            if (rc) return rc;
        }
        if (r->label) fprintf(stderr,"%s: finalized %u tokens in %u passes (%s)\n",
                             r->label,usable,canvas.steps,canvas.converged?"converged":"step cap");
        if (canvas.eos || r->result.output_tokens==q->limit) break;
        if (canvas.count!=DG_CANVAS || dg_append(model,canvas.ids,DG_CANVAS))
            return run_error(r,"could not encode finalized canvas");
        n+=DG_CANVAS;
    }
    if (r->pending_count) {
        int status=replace_pending(r);
        if (status) return status;
    }
    r->result.generation_s=now_sec()-ready;
    return run_cancelled(r)?TEXT_RUN_CANCELLED:TEXT_RUN_OK;
}

static void reset_runtime(TextRuntime *rt) {
    if (rt->nl) nl_reset(rt->nl);
    if (rt->dg) dg_reset(rt->dg);
}

static int prepared_turn(Run *r,int n,const int *close_ids) {
    r->result.prompt_tokens=n;
    if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
    if (r->rt->nl) {
        if (!close_ids) nl_reset(r->rt->nl);
        return lightning_turn(r,n,close_ids);
    }
    dg_reset(r->rt->dg);
    dg_set_cancel(r->rt->dg,run_cancelled,r);
    int status=diffusion_turn(r,n);
    dg_set_cancel(r->rt->dg,NULL,NULL);
    return status;
}

int text_runtime_run(TextRuntime *rt,const TextRequest *request,TextOutputFn output,
                     TextCancelFn cancel,void *ctx,TextResult *result,
                     char *err,size_t cap) {
    Run run={.rt=rt,.request=request,.output=output,.cancel=cancel,.ctx=ctx,
             .result={.first_token_s=-1},.err=err,.cap=cap};
    if (cap) *err=0;
    int status=TEXT_RUN_INVALID;
    if (rt && request) {
        if (run_cancelled(&run)) status=TEXT_RUN_CANCELLED;
        else {
            int room=prompt_room(rt,request->limit);
            int n=encode_request(rt,request,room,err,cap);
            if (run_cancelled(&run)) status=TEXT_RUN_CANCELLED;
            else if (n>0) status=prepared_turn(&run,n,NULL);
        }
    } else {
        snprintf(err,cap,"invalid text runtime request");
    }
    /* A failed or cancelled run may have committed earlier prompt/output
       tokens. Discard that partial prefix before this runtime is reused. */
    if (rt && status!=TEXT_RUN_OK) reset_runtime(rt);
    sys_memory_report("native-http","turn-end");
    if (result) *result=run.result;
    return status;
}

static int console_output(void *ctx,const char *bytes,size_t count) {
    (void)ctx;
    out_write(bytes,count);
    return ferror(stdout)!=0;
}

static void cli_start(const TextRuntime *rt,const char *label,int interactive) {
    if (rt->quiet) return;
    fprintf(stderr,"%s: mapped %" PRIu64 " bytes, physical residency unknown\n",
            label,tp_mapped(rt->pack));
    if (rt->ram_unknown) fprintf(stderr,"%s: available RAM unknown, no fit guarantee\n",label);
    fprintf(stderr,"%s: %s, %d workers, %s%" PRIu64 " %s\n",label,
            rt->nl?"Nemotron Lightning":"DiffusionGemma",pool_size(),interactive?"interactive, ":"",
            rt->workspace,rt->nl?"retained bytes plus mapped file and thread overhead":
                                  "workspace bytes plus tokenizer, mapping and threads");
}

static int cli_turn(TextRuntime *rt,const TextRequest *q,int n,const int *close_ids,
                    const char *label,char *err,size_t cap) {
    if (!rt->quiet) {
        fprintf(stderr,"%s: %d prompt tokens",label,n);
        if (rt->dg) fprintf(stderr,", seed=%d",q->seed_set?q->seed:1);
        fputc('\n',stderr);
    }
    Run run={.rt=rt,.request=q,.output=console_output,.result={.first_token_s=-1},
             .err=err,.cap=cap,.label=rt->quiet?NULL:label};
    int status=prepared_turn(&run,n,close_ids);
    sys_memory_report("native-text","turn-end");
    if (status) { reset_runtime(rt); return status; }
    if (!q->ids) out_write("\n",1);
    if (fflush(stdout) || ferror(stdout)) return run_error(&run,"output failed");
    if (!rt->quiet) {
        TextResult *r=&run.result;
        fprintf(stderr,"%s: prefill %.3fs, first %s %.3fs (-1 absent), %d output tokens, ",
                label,r->prefill_s,rt->nl?"output token":"finalized output",
                r->first_token_s,r->output_tokens);
        if (rt->dg) fprintf(stderr,"%d passes, ",r->passes);
        fprintf(stderr,"%.3fs after prefill, stop=%d (0 budget)\n",r->generation_s,r->stop_token);
        if (strcmp(label,"text-cpu") && r->prefill_s>0 && r->generation_s>0)
            fprintf(stderr,"[prompt: %d tokens, %.1f tok/s | answer: %d tokens, %.1f tok/s]\n",
                    r->prompt_tokens,r->prompt_tokens/r->prefill_s,
                    r->output_tokens,r->output_tokens/r->generation_s);
    }
    return TEXT_RUN_OK;
}

static int cli_chat(TextRuntime *rt,const TextRequest *q,const char *label,
                    const int *close_ids,char *err,size_t cap) {
    char line[CHAT_LINE_CAP];
    const char *initial=q->prompt;
    if (!rt->quiet) {
        if (text_runtime_caps(rt)&SESSION_CONTINUE)
            fprintf(stderr,"%s: one message per line. Use /reset to clear history or /exit to quit.\n",label);
        else
            fprintf(stderr,"%s: each line starts a separate request. Use /exit to quit.\n",label);
    }
    while (!ctrlc_pressed()) {
        const char *message=initial;
        if (initial) {
            initial=NULL;
        } else {
            fputs("You> ",stderr);
            fflush(stderr);
            int got=read_chat_line(line);
            if (ctrlc_pressed() || got==CHAT_EOF) return TEXT_RUN_OK;
            if (got==CHAT_READ_ERROR) {
                snprintf(err,cap,"could not read conversation input");
                return TEXT_RUN_ERROR;
            }
            if (got==CHAT_INVALID) {
                fprintf(stderr,"%s: input must be UTF-8 text within %d bytes\n",label,TEXT_MAX_PROMPT_BYTES);
                continue;
            }
            if (!got) continue;
            if (!strcmp(line,"/exit")) return TEXT_RUN_OK;
            if (!strcmp(line,"/reset") && (text_runtime_caps(rt)&SESSION_RESET)) {
                reset_runtime(rt);
                fprintf(stderr,"%s: conversation reset\n",label);
                continue;
            }
            message=line;
        }

        int n;
        TextRequest turn=*q;
        turn.prompt=message;
        if (rt->nl) {
            int used=nl_position(rt->nl);
            int room=rt->context-used-q->limit-LIGHTNING_CLOSE_TOKENS;
            if (room<=0) {
                fprintf(stderr,"%s: conversation context is full for this output budget. Use /reset.\n",label);
                continue;
            }
            n=nl_encode_turn_system(rt->nl_token,q->system,message,used==0,rt->ids,room);
            if (n<=0 || n>room) {
                fprintf(stderr,"%s: input is invalid, contains a reserved marker, or exceeds "
                        "%d prompt tokens. Shorten the message or use /reset.\n",label,room);
                continue;
            }
            if (!rt->quiet) fprintf(stderr,"%s: %d cached tokens\n",label,used);
        } else {
            n=encode_request(rt,&turn,prompt_room(rt,q->limit),err,cap);
            if (n<=0) {
                fprintf(stderr,"%s: %s\n",label,err);
                if (cap) *err=0;
                continue;
            }
        }
        int status=cli_turn(rt,&turn,n,close_ids,label,err,cap);
        if (status) return status;
    }
    return TEXT_RUN_CANCELLED;
}

int text_cli_run(const char *path,const TextRuntimeOptions *opts,const TextRequest *q,
                 int interactive,int legacy) {
    const char *label=legacy?"text-cpu":"text";
    console_init();
    ctrlc_set_writing(1);
    double start=now_sec();
    char err[320]="";
    int status=TEXT_RUN_ERROR;
    TextRuntime *rt=runtime_prepare(path,opts,err,sizeof err);
    if (!rt) goto done;

    int n=0,close_ids[LIGHTNING_CLOSE_TOKENS];
    if (!q) {
        snprintf(err,sizeof err,"missing text request");
        goto done;
    }
    if (interactive) {
        if (q->raw || q->prompt_ids || q->turns || q->turn_count ||
            (q->prompt && !valid_message(q->prompt))) {
            snprintf(err,sizeof err,"interactive text requires chat formatting");
            goto done;
        }
        if (rt->family==TP_LIGHTNING) {
            if (q->seed_set) {
                snprintf(err,sizeof err,"--seed applies only to DiffusionGemma");
                goto done;
            }
            if (nl_encode(rt->nl_token,"<|im_end|>\n",1,close_ids,LIGHTNING_CLOSE_TOKENS)
                !=LIGHTNING_CLOSE_TOKENS || close_ids[0]!=NL_TOKEN_IM_END) {
                snprintf(err,sizeof err,"invalid Lightning turn terminator");
                goto done;
            }
            int room=prompt_room(rt,q->limit)-LIGHTNING_CLOSE_TOKENS;
            if (room<=0 || nl_encode_turn_system(rt->nl_token,q->system,
                                                  q->prompt?q->prompt:"x",1,rt->ids,room)<=0) {
                snprintf(err,sizeof err,"invalid first chat turn or insufficient context with this output budget");
                goto done;
            }
        } else {
            if (legacy) {
                snprintf(err,sizeof err,"--interactive applies only to Nemotron Lightning");
                goto done;
            }
            TextRequest first=*q;
            if (!first.prompt) first.prompt="x";
            if (encode_request(rt,&first,prompt_room(rt,q->limit),err,sizeof err)<=0) goto done;
        }
    } else {
        n=encode_request(rt,q,prompt_room(rt,q->limit),err,sizeof err);
        if (n<=0) goto done;
    }
    if (!runtime_bind(rt,opts,err,sizeof err)) goto done;
    cli_start(rt,label,interactive);
    status=interactive?cli_chat(rt,q,label,rt->nl?close_ids:NULL,err,sizeof err):
                       cli_turn(rt,q,n,NULL,label,err,sizeof err);
done:
    if (ctrlc_pressed()) status=TEXT_RUN_CANCELLED;
    ctrlc_set_writing(0);
    out_flush();
    if ((fflush(stdout) || ferror(stdout)) && !status) {
        snprintf(err,sizeof err,"output failed");
        status=TEXT_RUN_ERROR;
    }
    text_runtime_close(rt);
    if (status)
        fprintf(stderr,"%s: %s\n",label,status==TEXT_RUN_CANCELLED?"cancelled":
                *err?err:"could not complete model request");
    else if (!opts->quiet) fprintf(stderr,"%s: total %.3fs including startup\n",label,now_sec()-start);
    return status==TEXT_RUN_CANCELLED?130:status!=TEXT_RUN_OK;
}

int text_cli(int argc,char **argv) {
    Options o={0};
    if (parse(argc,argv,&o)) {
        fputs("usage: vkllm --text-cpu -m FILE (-p TEXT | --prompt-ids FILE | --interactive) "
              "[--ids] [-t THREADS] [-c CONTEXT] [-n OUTPUT] [--verify-weights] [--gpu 0]\n"
              "Lightning accepts --interactive. Use --raw only with -p.\n"
              "DiffusionGemma also accepts --seed N (0 to 2147483647, default 1).\n"
              "Default: one user turn with thinking disabled. Raw text skips the chat template.\n"
              "Optional --models-dir DIR. No generation INI, Auto, serving, GPU or tools.\n",stderr);
        return 1;
    }
    char resolved[4096];
    if (library_file(o.root,&o.model,resolved,sizeof resolved)) return 1;
    TextRuntimeOptions opts={.threads=o.threads,.context=o.context,.verify_weights=o.verify};
    TextRequest request={.prompt=o.prompt,.prompt_ids=o.prompt_ids,.limit=o.limit,
                         .raw=o.raw,.ids=o.ids,.seed=o.seed,.seed_set=o.seed_set};
    return text_cli_run(o.model,&opts,&request,o.interactive,1);
}
