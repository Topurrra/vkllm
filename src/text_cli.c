/* v4 command line and interactive adapter for the shared text runtime. */
#include "text_cli.h"
#include "setup.h"
#include "platform.h"
#include <stdio.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
enum {
    TEXT_MAX_CONTEXT=1048576, TEXT_MAX_PROMPT_BYTES=65536,
    CHAT_LINE_CAP=TEXT_MAX_PROMPT_BYTES+2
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

static int console_output(void *ctx,const char *bytes,size_t count) {
    (void)ctx;
    out_write(bytes,count);
    return ferror(stdout)!=0;
}

static void cli_start(TextRuntime *rt,const char *label,int interactive) {
    TextRuntimeInfo info;
    if (text_runtime_info(rt,&info) || info.quiet) return;
    fprintf(stderr,"%s: mapped %" PRIu64 " bytes, physical residency unknown\n",
            label,info.mapped_bytes);
    if (info.ram_unknown) fprintf(stderr,"%s: available RAM unknown, no fit guarantee\n",label);
    fprintf(stderr,"%s: %s, %d workers, %s%" PRIu64 " %s\n",label,
            info.family_name,info.workers,interactive?"interactive, ":"",
            info.workspace_bytes,
            text_runtime_caps(rt)&SESSION_CONTINUE?"retained bytes plus mapped file and thread overhead":
                                                   "workspace bytes plus tokenizer, mapping and threads");
}

static int cli_turn(TextRuntime *rt,const TextRequest *q,const char *label,char *err,size_t cap) {
    TextRuntimeInfo info;
    if (text_runtime_info(rt,&info)) return TEXT_RUN_ERROR;
    int n=text_session_rows(rt), continuation=!!(text_runtime_caps(rt)&SESSION_CONTINUE);
    if (!info.quiet) {
        fprintf(stderr,"%s: %d prompt tokens",label,n);
        if (!continuation) fprintf(stderr,", seed=%d",q->seed_set?q->seed:1);
        fputc('\n',stderr);
    }
    TextResult result;
    int status=text_session_execute(rt,q,console_output,label,&result,err,cap);
    if (status) return status;
    if (!q->ids) out_write("\n",1);
    if (fflush(stdout) || ferror(stdout)) {
        snprintf(err,cap,"output failed");
        return TEXT_RUN_ERROR;
    }
    if (!info.quiet) {
        TextResult *r=&result;
        fprintf(stderr,"%s: prefill %.3fs, first %s %.3fs (-1 absent), %d output tokens, ",
                label,r->prefill_s,continuation?"output token":"finalized output",
                r->first_token_s,r->output_tokens);
        if (!continuation) fprintf(stderr,"%d passes, ",r->passes);
        fprintf(stderr,"%.3fs after prefill, stop=%d (0 budget)\n",r->generation_s,r->stop_token);
        if (strcmp(label,"text-cpu") && r->prefill_s>0 && r->generation_s>0) {
            if (r->spec_solospec && r->spec_rounds>0)
                fprintf(stderr,"[prompt: %d tokens, %.1f tok/s | answer: %d tokens, %.1f tok/s | solospec: %d/%d accepted (%d rounds, %.2f tok/round)]\n",
                        r->prompt_tokens,r->prompt_tokens/r->prefill_s,
                        r->output_tokens,r->output_tokens/r->generation_s,
                        r->spec_accepted,r->spec_drafted,r->spec_rounds,
                        (double)(r->spec_accepted+r->spec_rounds)/(double)r->spec_rounds);
            else if (r->spec_drafted>0)
                fprintf(stderr,"[prompt: %d tokens, %.1f tok/s | answer: %d tokens, %.1f tok/s | copy draft: %d/%d accepted (%.0f%%)]\n",
                        r->prompt_tokens,r->prompt_tokens/r->prefill_s,
                        r->output_tokens,r->output_tokens/r->generation_s,
                        r->spec_accepted,r->spec_drafted,
                        100.0*(double)r->spec_accepted/(double)r->spec_drafted);
            else
                fprintf(stderr,"[prompt: %d tokens, %.1f tok/s | answer: %d tokens, %.1f tok/s]\n",
                        r->prompt_tokens,r->prompt_tokens/r->prefill_s,
                        r->output_tokens,r->output_tokens/r->generation_s);
        }
    }
    return TEXT_RUN_OK;
}

static int cli_chat(TextRuntime *rt,const TextRequest *q,const char *label,char *err,size_t cap) {
    TextRuntimeInfo info;
    if (text_runtime_info(rt,&info)) return TEXT_RUN_ERROR;
    char line[CHAT_LINE_CAP];
    const char *initial=q->prompt;
    if (!info.quiet) {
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
                text_runtime_reset(rt);
                fprintf(stderr,"%s: conversation reset\n",label);
                continue;
            }
            message=line;
        }

        int cached;
        TextRequest turn=*q;
        turn.prompt=message;
        if (text_session_stage(rt,&turn,&cached,err,cap)) {
            fprintf(stderr,"%s: %s\n",label,err);
            if (cap) *err=0;
            continue;
        }
        if (!info.quiet && (text_runtime_caps(rt)&SESSION_CONTINUE))
            fprintf(stderr,"%s: %d cached tokens\n",label,cached);
        int status=cli_turn(rt,&turn,label,err,cap);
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
    TextRuntime *rt=text_session_open(path,opts,q,interactive,legacy,err,sizeof err);
    if (!rt) goto done;
    cli_start(rt,label,interactive);
    status=interactive?cli_chat(rt,q,label,err,sizeof err):cli_turn(rt,q,label,err,sizeof err);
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
