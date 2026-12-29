/* Shared text inference runtime. */
#include "runtime/public/text_runtime.h"
#include "text_pack.h"
#include "text_plan.h"
#include "models/public/nl_text.h"
#include "runtime/nl_gpu_head.h"
#include "nl_token.h"
#include "speculative/public/token_draft.h"
#include "diffusiongemma.h"
#include "dg_math.h"
#include "dg_model.h"
#include "dg_token.h"
#include "operations/public/cpu_caps.h"
#include "platform.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { TEXT_MAX_CONTEXT=1048576, TEXT_MAX_PROMPT_BYTES=65536,
       LIGHTNING_CLOSE_TOKENS=2, NL_VERIFY_MAX=4 };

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

struct TextRuntime {
    TextPack *pack;
    NLModel *nl;
    NLToken *nl_token;
    DGModel *dg;
    DGToken *dg_token;
    int *ids, *hist;
    int hist_len;
    TokenDraft *draft;
    float *logits;
    uint32_t *dg_input;
    int context, quiet, family, ram_unknown;
    int prepared_rows, interactive, close_ids[LIGHTNING_CLOSE_TOKENS];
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
    free(rt->hist);
    free(rt->draft);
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

static TextRuntime *text_runtime_prepare(const char *path,const TextRuntimeOptions *opts,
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
        buffers+=(uint64_t)NL_VERIFY_MAX*NL_TOKEN_VOCAB*sizeof *rt->logits +
                 (uint64_t)rt->context*sizeof *rt->hist + sizeof *rt->draft;
        uint64_t ss_extra = (opts->solospec && *opts->solospec) ? (72ull << 20) : 0ull;
        if (!admit(rt,(128ull<<20)+ss_extra+3200ull*(uint64_t)rt->context+buffers,err,cap)) goto fail;
        rt->nl_token=nl_token_open(blob,size,err,cap);
        if (!rt->nl_token) goto fail;
        rt->logits=malloc((size_t)NL_VERIFY_MAX*NL_TOKEN_VOCAB*sizeof *rt->logits);
        rt->hist=malloc((size_t)rt->context*sizeof *rt->hist);
        rt->draft=calloc(1,sizeof *rt->draft);
        if (!rt->logits || !rt->hist || !rt->draft) goto no_memory;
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

static int text_runtime_bind(TextRuntime *rt,const TextRuntimeOptions *opts,char *err,size_t cap) {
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
        if (opts->solospec && *opts->solospec) {
            if (opts->head_device && !opts->full_gpu) {
                snprintf(err,cap,"SoloSpec requires full Vulkan (--gpu 99) or CPU (--gpu 0); --gpu-head 1 is unsupported");
                return 0;
            }
            const char *h_env = getenv("VKLLM_SOLOSPEC_HASH");
            int full_hash = h_env && strcmp(h_env, "1") == 0;
            if (nl_solospec_enable(rt->nl, opts->solospec, full_hash, err, cap) != 0)
                return 0;
        }
        rt->workspace+=nl_memory(rt->nl);
    } else {
        rt->dg=dg_open(rt->pack,rt->context,err,cap);
        if (!rt->dg) return 0;
    }
    if (!tp_complete(rt->pack)) {
        snprintf(err,cap,"incomplete or unexpected text model tensors");
        return 0;
    }
    if (opts->head_device) {
        int grc = opts->full_gpu
            ? runtime_nl_gpu_full_enable(rt->nl, opts->head_device, rt->context, opts->gpu_cache_mib, err, cap)
            : runtime_nl_gpu_head_enable(rt->nl, opts->head_device, err, cap);
        if (grc) return 0;
    }
    if (sys_memory_reporting()) {
        TextPlanInfo planned = {0};
        uint64_t mapped_bytes = tp_mapped(rt->pack) + (rt->nl ? nl_solospec_mapped_bytes(rt->nl) : 0ull);
        uint64_t graph_bytes = rt->nl
            ? (nl_memory_for_context(rt->context) + nl_solospec_workspace_bytes(rt->nl))
            : dg_memory(rt->context);
        uint64_t token_bytes = rt->nl
            ? (2ull * (uint64_t)rt->context * sizeof(int) +
               (uint64_t)NL_VERIFY_MAX * NL_TOKEN_VOCAB * sizeof(float) +
               sizeof(TokenDraft) + nl_token_struct_bytes())
            : (dg_canvas_workspace_bytes() + dg_math_workspace_bytes() +
               (uint64_t)rt->context * (sizeof *rt->ids + sizeof *rt->dg_input));
        TextPlanInputs pin = {
            rt->family, mapped_bytes, tp_heap(rt->pack), graph_bytes, token_bytes
        };
        int have_plan = text_plan_compute(&pin, &planned) == 0;
        fprintf(stderr,"MEMORY_NATIVE family=%s mapped=%" PRIu64 " workspace=%" PRIu64
                " planned=%" PRIu64 " match=%d basis=%s units=bytes\n",
                rt->nl?"lightning":"diffusiongemma",
                mapped_bytes,rt->workspace,
                have_plan?planned.workspace:0ull,
                have_plan && planned.workspace==rt->workspace ? 1 : 0,
                rt->nl?"retained-subtotal":"workspace-estimate");
        if (rt->nl) runtime_nl_gpu_evidence(rt->nl,"load-complete");
        sys_memory_report("native-text","load");
    }
    return 1;
}

TextRuntime *text_runtime_open(const char *path,const TextRuntimeOptions *opts,
                               char *err,size_t cap) {
    TextRuntime *rt=text_runtime_prepare(path,opts,err,cap);
    if (rt && !text_runtime_bind(rt,opts,err,cap)) {
        text_runtime_close(rt);
        return NULL;
    }
    return rt;
}

int text_runtime_count(TextRuntime *rt,const TextRequest *request,int *count) {
    if (!rt || !count) return TEXT_RUN_INVALID;
    rt->prepared_rows=0;
    *count=0;
    if (ctrlc_pressed()) return TEXT_RUN_CANCELLED;
    int n=encode_request(rt,request,rt->context,NULL,0);
    if (ctrlc_pressed()) return TEXT_RUN_CANCELLED;
    if (n<0) return TEXT_RUN_INVALID;
    *count=n;
    return TEXT_RUN_OK;
}

static const uint8_t *nl_td_piece(const void *tok, int id, int *len) {
    return nl_piece((const NLToken *)tok, id, len);
}

static int nl_td_lookup(const void *tok, const uint8_t *bytes, int len) {
    return nl_piece_id((const NLToken *)tok, bytes, len);
}

static int nl_td_bad(const void *tok, int id) {
    (void)tok;
    return id < NL_TOKEN_ADDED || id >= NL_TOKEN_VOCAB;
}

static int nl_env_on(const char *name) {
    const char *e = getenv(name);
    return !e || strcmp(e, "0") != 0;
}

static int lightning_select(Run *r, float *scores, const int *close_ids,
                            int generated_count, int *out_id) {
    const TextRequest *q = r->request;
    int best = -1;
    for (int j = 0; j < NL_TOKEN_VOCAB; ++j) {
        if (!isfinite(scores[j])) return run_error(r, "nonfinite output scores");
        if (q->sample || (close_ids && j < NL_TOKEN_ADDED &&
                          j != NL_TOKEN_EOS && j != NL_TOKEN_IM_END)) continue;
        if (best < 0 || scores[j] > scores[best]) best = j;
    }
    if (q->sample)
        best = q->sample(q->sample_ctx, scores, NL_TOKEN_VOCAB, generated_count);
    if (best < 0 || best >= NL_TOKEN_VOCAB) return run_error(r, "sampler returned an invalid ID");
    *out_id = best;
    return TEXT_RUN_OK;
}

static int lightning_turn(Run *r,int n,const int *close_ids) {
    TextRuntime *rt=r->rt;
    const TextRequest *q=r->request;
    int pos0=nl_position(rt->nl);
    if (!close_ids || pos0==0 || rt->hist_len!=pos0) {
        rt->hist_len=0;
        token_draft_reset(rt->draft);
    }
    int pick_mode = q->sample ? q->greedy_pick : (close_ids ? 2 : 1);
    int gpu_pick = pick_mode != 0 && nl_env_on("VKLLM_NL_GPU_PICK") && nl_has_gpu_pick(rt->nl);
    int mask_chat = (pick_mode == 2);
    int prefill_pick = -1;
    double begin=now_sec();
    for (int i=0;i<n;) {
        if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
        int chunk=n-i;
        if (chunk>64) chunk=64;
        int is_last=(i+chunk==n);
        if (is_last && gpu_pick) {
            if (nl_prefill_pick(rt->nl,rt->ids+i,chunk,mask_chat,&prefill_pick)) {
                if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
                snprintf(r->err,r->cap,"prefill failed at token %d",i);
                return TEXT_RUN_ERROR;
            }
        } else {
            float *scores=is_last?rt->logits:NULL;
            if (nl_prefill(rt->nl,rt->ids+i,chunk,scores)) {
                if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
                snprintf(r->err,r->cap,"prefill failed at token %d",i);
                return TEXT_RUN_ERROR;
            }
        }
        i+=chunk;
    }
    if (rt->hist && rt->hist_len+n<=rt->context) {
        memcpy(rt->hist+rt->hist_len,rt->ids,(size_t)n*sizeof(int));
        rt->hist_len+=n;
    }
    double ready=now_sec();
    r->result.prefill_s=ready-begin;

    int cur=-1, need_feed_last=0;
    if (r->result.output_tokens<q->limit) {
        if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
        if (gpu_pick) {
            if (prefill_pick==-2) return run_error(r,"nonfinite output scores");
            if (prefill_pick<0 || prefill_pick>=NL_TOKEN_VOCAB)
                return run_error(r,"sampler returned an invalid ID");
            cur=prefill_pick;
        } else {
            int s_rc=lightning_select(r,rt->logits,close_ids,r->result.output_tokens,&cur);
            if (s_rc) return s_rc;
        }
        if (cur==NL_TOKEN_EOS || cur==NL_TOKEN_IM_END) {
            r->result.stop_token=cur;
            cur=-1;
        } else {
            r->result.first_token_s=now_sec()-begin;
            /* Count a selected ID once even if a server stop sequence ends
               inside one of the token's UTF-8 spans. */
            r->result.output_tokens++;
            int status=emit_token(r,cur);
            if (status) return status;
            need_feed_last=1;
        }
    }

    int copy_on=nl_env_on("VKLLM_AUTO_COPY");
    int syntax_on=nl_env_on("VKLLM_SYNTAX_SPEC");
    int ss_on = pick_mode != 0 && nl_solospec_ready(rt->nl) && nl_env_on("VKLLM_NL_SOLOSPEC");
    int ss_adapt = nl_env_on("VKLLM_NL_SS_ADAPT");
    int ss_low_streak = 0, ss_cooldown = 0;
    int copy_drafted = 0, copy_accepted = 0;
    nl_solospec_reset_carry(rt->nl);
    while (cur>=0 && r->result.output_tokens<q->limit) {
        if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
        int rem=q->limit-r->result.output_tokens;
        int room_avail=rt->context-nl_position(rt->nl)-(close_ids?LIGHTNING_CLOSE_TOKENS:0);
        if (ss_on && ss_cooldown<=0 && rem>=2 && room_avail>=8) {
            int max_acc = rem - 1;
            if (max_acc > 7) max_acc = 7;
            int ss_acc[7], n_acc = 0, next_tok = -1;
            if (nl_solospec_step_round(rt->nl, cur, max_acc, mask_chat, ss_acc, &n_acc, &next_tok) != 0)
                return run_error(r, "could not advance SoloSpec text generation");
            if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cur;
            need_feed_last=0;
            r->result.spec_solospec=1;
            r->result.spec_rounds++;
            r->result.spec_drafted+=7;
            r->result.spec_accepted+=n_acc;
            if (ss_adapt) {
                if (n_acc <= 1) {
                    if (++ss_low_streak >= 3) {
                        ss_cooldown = 16;
                        ss_low_streak = 0;
                        nl_solospec_reset_carry(rt->nl);
                    }
                } else {
                    ss_low_streak = 0;
                }
            }
            for (int a=0;a<n_acc;++a) {
                r->result.output_tokens++;
                int status=emit_token(r,ss_acc[a]);
                if (status) return status;
                if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=ss_acc[a];
            }
            if (next_tok==NL_TOKEN_EOS || next_tok==NL_TOKEN_IM_END) {
                r->result.stop_token=next_tok;
                cur=-1;
                break;
            }
            if (r->result.output_tokens<q->limit) {
                r->result.output_tokens++;
                int status=emit_token(r,next_tok);
                if (status) return status;
                cur=next_tok;
                need_feed_last=1;
            } else {
                cur=-1;
            }
            continue;
        }
        if (ss_on) nl_solospec_reset_carry(rt->nl);
        int k_cap=copy_on ? nl_verify_limit(rt->nl) : 0;
        int max_k=rem-1;
        int room_left=room_avail-1;
        if (max_k>room_left) max_k=room_left;
        if (max_k>k_cap) max_k=k_cap;
        if (max_k>NL_VERIFY_MAX-1) max_k=NL_VERIFY_MAX-1;

        int drafts[NL_VERIFY_MAX-1], nd=0;
        if (max_k>0 && rt->draft && rt->hist && rt->hist_len==nl_position(rt->nl)) {
            token_draft_tick(rt->draft);
            nd=token_draft_propose(rt->draft,rt->nl_token,
                                   nl_td_piece,nl_td_lookup,nl_td_bad,
                                   1,syntax_on,1,
                                   rt->hist,rt->hist_len,cur,max_k,drafts);
        }

        if (nd<=0) {
            int nxt=-1;
            if (gpu_pick) {
                if (nl_step_pick(rt->nl,cur,mask_chat,&nxt))
                    return run_error(r,"could not advance text generation");
                if (nxt==-2) return run_error(r,"nonfinite output scores");
                if (nxt<0 || nxt>=NL_TOKEN_VOCAB) return run_error(r,"sampler returned an invalid ID");
                if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cur;
                need_feed_last=0;
            } else {
                if (nl_step(rt->nl,cur,rt->logits))
                    return run_error(r,"could not advance text generation");
                if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cur;
                need_feed_last=0;
                int s_rc=lightning_select(r,rt->logits,close_ids,r->result.output_tokens,&nxt);
                if (s_rc) return s_rc;
            }
            if (nxt==NL_TOKEN_EOS || nxt==NL_TOKEN_IM_END) {
                r->result.stop_token=nxt;
                cur=-1;
                break;
            }
            r->result.output_tokens++;
            int status=emit_token(r,nxt);
            if (status) return status;
            cur=nxt;
            need_feed_last=1;
            if (ss_cooldown > 0) ss_cooldown--;
        } else {
            int v_ids[NL_VERIFY_MAX], v_picks[NL_VERIFY_MAX];
            v_ids[0]=cur;
            for (int k=0;k<nd;++k) v_ids[1+k]=drafts[k];
            if (gpu_pick) {
                if (nl_verify_pick(rt->nl,v_ids,1+nd,mask_chat,v_picks))
                    return run_error(r,"could not advance speculative text generation");
                for (int k=0;k<1+nd;++k) {
                    if (v_picks[k]==-2) {
                        nl_verify_abort(rt->nl);
                        return run_error(r,"nonfinite output scores");
                    }
                    if (v_picks[k]<0 || v_picks[k]>=NL_TOKEN_VOCAB) {
                        nl_verify_abort(rt->nl);
                        return run_error(r,"sampler returned an invalid ID");
                    }
                }
            } else {
                if (nl_verify(rt->nl,v_ids,1+nd,rt->logits))
                    return run_error(r,"could not advance speculative text generation");
            }
            if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cur;
            need_feed_last=0;

            int accepted=0, next_cur=-1, stop_tok=0;
            for (int a=0;a<nd;++a) {
                int cand=-1;
                if (gpu_pick) {
                    cand=v_picks[a];
                } else {
                    int s_rc=lightning_select(r,rt->logits+(size_t)a*NL_TOKEN_VOCAB,
                                              close_ids,r->result.output_tokens,&cand);
                    if (s_rc) { nl_verify_abort(rt->nl); return s_rc; }
                }
                if (cand==drafts[a]) {
                    r->result.output_tokens++;
                    int status=emit_token(r,cand);
                    if (status) { nl_verify_abort(rt->nl); return status; }
                    if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cand;
                    ++accepted;
                } else {
                    if (cand==NL_TOKEN_EOS || cand==NL_TOKEN_IM_END) stop_tok=cand;
                    else next_cur=cand;
                    break;
                }
            }
            if (nl_verify_commit(rt->nl,accepted))
                return run_error(r,"could not commit verified text generation");
            copy_drafted+=nd;
            copy_accepted+=accepted;
            token_draft_feedback(rt->draft,1,nd,accepted);

            if (stop_tok) {
                r->result.stop_token=stop_tok;
                cur=-1;
                break;
            }
            if (accepted==nd) {
                int bonus=-1;
                if (gpu_pick) {
                    bonus=v_picks[nd];
                } else {
                    int s_rc=lightning_select(r,rt->logits+(size_t)nd*NL_TOKEN_VOCAB,
                                              close_ids,r->result.output_tokens,&bonus);
                    if (s_rc) return s_rc;
                }
                if (bonus==NL_TOKEN_EOS || bonus==NL_TOKEN_IM_END) {
                    r->result.stop_token=bonus;
                    cur=-1;
                    break;
                }
                next_cur=bonus;
            }
            r->result.output_tokens++;
            int status=emit_token(r,next_cur);
            if (status) return status;
            cur=next_cur;
            need_feed_last=1;
            if (ss_cooldown > 0) {
                int step_emit = accepted + 1;
                ss_cooldown = ss_cooldown > step_emit ? ss_cooldown - step_emit : 0;
            }
        }
    }
    if (!r->result.spec_solospec) {
        r->result.spec_drafted = copy_drafted;
        r->result.spec_accepted = copy_accepted;
    }
    /* For a live conversation, commit even the last ID at the budget. */
    if (close_ids && need_feed_last && cur>=0) {
        if (nl_step(rt->nl,cur,NULL))
            return run_error(r,"could not advance text generation");
        if (rt->hist && rt->hist_len<rt->context) rt->hist[rt->hist_len++]=cur;
    }
    if (r->pending_count) {
        int status=replace_pending(r);
        if (status) return status;
    }
    if (close_ids) {
        /* EOS and a budget stop both close the same assistant template. */
        if (nl_prefill(rt->nl,close_ids,LIGHTNING_CLOSE_TOKENS,NULL))
            return run_error(r,"could not close the assistant turn");
        if (rt->hist && rt->hist_len+LIGHTNING_CLOSE_TOKENS<=rt->context) {
            memcpy(rt->hist+rt->hist_len,close_ids,LIGHTNING_CLOSE_TOKENS*sizeof(int));
            rt->hist_len+=LIGHTNING_CLOSE_TOKENS;
        }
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

void text_runtime_reset(TextRuntime *rt) {
    rt->prepared_rows=0;
    rt->hist_len=0;
    token_draft_reset(rt->draft);
    if (rt->nl) nl_reset(rt->nl);
    if (rt->dg) dg_reset(rt->dg);
}

static int prepared_turn(Run *r,int n,const int *close_ids) {
    r->result.prompt_tokens=n;
    if (run_cancelled(r)) return TEXT_RUN_CANCELLED;
    pool_active_begin();
    int status;
    if (r->rt->nl) {
        if (!close_ids) nl_reset(r->rt->nl);
        status=lightning_turn(r,n,close_ids);
    } else {
        dg_reset(r->rt->dg);
        dg_set_cancel(r->rt->dg,run_cancelled,r);
        status=diffusion_turn(r,n);
        dg_set_cancel(r->rt->dg,NULL,NULL);
    }
    pool_active_end();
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
        rt->prepared_rows=0;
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
    if (rt && status!=TEXT_RUN_OK) text_runtime_reset(rt);
    if (rt && rt->nl && sys_memory_reporting()) runtime_nl_gpu_evidence(rt->nl,"turn-end");
    sys_memory_report("native-http","turn-end");
    if (result) *result=run.result;
    return status;
}

int text_runtime_info(const TextRuntime *rt, TextRuntimeInfo *info) {
    if (!rt || !info) return -1;
    uint64_t mapped = tp_mapped(rt->pack) + (rt->nl ? nl_solospec_mapped_bytes(rt->nl) : 0ull);
    *info = (TextRuntimeInfo){rt->family, rt->quiet, pool_size(), rt->ram_unknown,
                              mapped, rt->workspace,
                              rt->nl ? "Nemotron Lightning" : "DiffusionGemma"};
    return 0;
}

TextRuntime *text_session_open(const char *path,const TextRuntimeOptions *opts,
                               const TextRequest *q,int interactive,int legacy,
                               char *err,size_t cap) {
    TextRuntime *rt=text_runtime_prepare(path,opts,err,cap);
    if (!rt) return NULL;
    int n=0;
    rt->interactive=interactive;
    if (!q) {
        snprintf(err,cap,"missing text request");
        goto done;
    }
    if (interactive) {
        if (q->raw || q->prompt_ids || q->turns || q->turn_count ||
            (q->prompt && !valid_message(q->prompt))) {
            snprintf(err,cap,"interactive text requires chat formatting");
            goto done;
        }
        if (rt->family==TP_LIGHTNING) {
            if (q->seed_set) {
                snprintf(err,cap,"--seed applies only to DiffusionGemma");
                goto done;
            }
            if (nl_encode(rt->nl_token,"<|im_end|>\n",1,rt->close_ids,LIGHTNING_CLOSE_TOKENS)
                !=LIGHTNING_CLOSE_TOKENS || rt->close_ids[0]!=NL_TOKEN_IM_END) {
                snprintf(err,cap,"invalid Lightning turn terminator");
                goto done;
            }
            int room=prompt_room(rt,q->limit)-LIGHTNING_CLOSE_TOKENS;
            if (room<=0 || nl_encode_turn_system(rt->nl_token,q->system,
                                                  q->prompt?q->prompt:"x",1,rt->ids,room)<=0) {
                snprintf(err,cap,"invalid first chat turn or insufficient context with this output budget");
                goto done;
            }
        } else {
            if (legacy) {
                snprintf(err,cap,"--interactive applies only to Nemotron Lightning");
                goto done;
            }
            TextRequest first=*q;
            if (!first.prompt) first.prompt="x";
            if (encode_request(rt,&first,prompt_room(rt,q->limit),err,cap)<=0) goto done;
        }
    } else {
        n=encode_request(rt,q,prompt_room(rt,q->limit),err,cap);
        if (n<=0) goto done;
    }
    if (!text_runtime_bind(rt,opts,err,cap)) goto done;
    rt->prepared_rows=n;
    return rt;
done:
    text_runtime_close(rt);
    return NULL;
}

int text_session_stage(TextRuntime *rt,const TextRequest *q,int *cached,char *err,size_t cap) {
    if (!rt || !rt->interactive || !q || !q->prompt || !cached) return -1;
    rt->prepared_rows=0;
    *cached=0;
    if (rt->nl) {
        *cached=nl_position(rt->nl);
        int room=rt->context-*cached-q->limit-LIGHTNING_CLOSE_TOKENS;
        if (room<=0) {
            snprintf(err,cap,"conversation context is full for this output budget. Use /reset.");
            return -1;
        }
        int n=nl_encode_turn_system(rt->nl_token,q->system,q->prompt,!*cached,rt->ids,room);
        if (n<=0 || n>room) {
            snprintf(err,cap,"input is invalid, contains a reserved marker, or exceeds "
                        "%d prompt tokens. Shorten the message or use /reset.",room);
            return -1;
        }
        rt->prepared_rows=n;
    } else {
        int n=encode_request(rt,q,prompt_room(rt,q->limit),err,cap);
        if (n<=0) return -1;
        rt->prepared_rows=n;
    }
    return 0;
}

int text_session_rows(const TextRuntime *rt) { return rt->prepared_rows; }

int text_session_execute(TextRuntime *rt,const TextRequest *q,TextOutputFn output,
                         const char *label,TextResult *result,char *err,size_t cap) {
    if (!rt || !q || !result || rt->prepared_rows<=0) return TEXT_RUN_INVALID;
    Run run={.rt=rt,.request=q,.output=output,.result={.first_token_s=-1},
             .err=err,.cap=cap,.label=rt->quiet?NULL:label};
    int n=rt->prepared_rows;
    rt->prepared_rows=0;
    int status=prepared_turn(&run,n,rt->interactive && rt->nl ? rt->close_ids : NULL);
    if (rt->nl && sys_memory_reporting()) runtime_nl_gpu_evidence(rt->nl,"turn-end");
    sys_memory_report("native-text","turn-end");
    if (status) text_runtime_reset(rt);
    *result=run.result;
    return status;
}
