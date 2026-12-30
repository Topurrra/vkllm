#include "cli/public/speech_cli.h"
#include "setup.h"
#include "runtime/public/speech.h"
#include "server/public/speech_http.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int speech_help(FILE *out) {
    fputs("vkllm --transcribe -m MODEL.tzf[.gz] [--language auto|CODE] [--beam 4] [--context-bias TEXT] [-t N]\n"
          "vkllm --transcribe -m ka.vklm --language ka [--gpu auto|0|-1] [--gpu-device N] [-t N]\n"
          "vkllm --transcribe -m gigaam.vklm --language ka|en|ru [--gpu auto|0|-1]\n"
          "  Add --audio FILE.wav [--partial] or --serve [--host 127.0.0.1] [--port 8092]\n"
          "  POST /v1/audio/transcriptions with PCM16 WAV, bearer via VKLLM_SPEECH_TOKEN.\n"
          "  TinyASR (.tzf/.tzf.gz) auto-loads sibling silero_vad.onnx[.gz], tinylid.bin[.gz], tinypar.tpar[.gz].\n"
          "  AS01 is conversational, AS02 is final utterance only.\n"
          "vkllm --synthesize -m omni-ka.vklm [--language ka] [--seed N] [--gpu auto|0|-1]\n"
          "  Add --text TEXT --output NEW.wav or --serve [--host 127.0.0.1] [--port 8093]\n"
          "  POST /v1/audio/speech with JSON input and language ka. Default voice, PCM16 WAV.\n",out);
    return out==stderr;
}
static int uint_option(const char *s,int max,int *out) {
    if (!*s) return -1;
    int v=0;
    for (;*s;s++) {
        int d=*s-'0';
        if (d<0 || d>9 || v>(max-d)/10) return -1;
        v=10*v+d;
    }
    *out=v;
    return 0;
}

int speech_cli(int argc,char **argv) {
    const char *root=NULL;
    char resolved[4096];
    const char *model=NULL,*audio=NULL,*host="127.0.0.1",*language=NULL,*ctx_bias=NULL;
    const char *input=NULL,*output=NULL;
    int tts=!strcmp(argv[1],"--synthesize"),seed=87021,beam=4;
    int serve=0,port=tts ? 8093 : 8092,partial=0,device=-1,gpu=1,threads=0,server_opt=0;
    for (int i=2;i<argc;i++) {
        const char *a=argv[i];
        if (!strcmp(a,"--help")) return speech_help(stdout);
        if (!strcmp(a,"--serve")) { serve=1; continue; }
        if (!strcmp(a,"--partial")) { partial=1; continue; }
        const char *v=argv[++i];
        if (!v || !*v) return speech_help(stderr);
        if (!strcmp(a,"-m") || !strcmp(a,"--model")) model=v;
        else if (!strcmp(a,"--models-dir")) root=v;
        else if (!strcmp(a,"--audio")) audio=v;
        else if (!tts && !strcmp(a,"--context-bias")) ctx_bias=v;
        else if (!tts && !strcmp(a,"--beam")) {
            if (uint_option(v,16,&beam) || !beam) return speech_help(stderr);
        }
        else if (tts && !strcmp(a,"--text")) input=v;
        else if (tts && !strcmp(a,"--output")) output=v;
        else if (tts && !strcmp(a,"--seed")) {
            if (uint_option(v,2147483647,&seed)) return speech_help(stderr);
        }
        else if (!strcmp(a,"--language")) language=v;
        else if (!strcmp(a,"--host")) { host=v; server_opt=1; }
        else if (!strcmp(a,"--port")) {
            server_opt=1;
            if (uint_option(v,65535,&port) || !port) return speech_help(stderr);
        } else if (!strcmp(a,"--gpu-device")) {
            if (uint_option(v,2147483647,&device)) return speech_help(stderr);
        } else if (!strcmp(a,"--gpu")) {
            if (!strcmp(v,"auto")) gpu=1;
            else if (!strcmp(v,"-1")) gpu=-1;
            else if (!strcmp(v,"0")) gpu=0;
            else return speech_help(stderr);
        } else if (!strcmp(a,"--threads") || !strcmp(a,"-t")) {
            if (uint_option(v,256,&threads) || !threads) return speech_help(stderr);
        } else return speech_help(stderr);
    }
    if (library_file(root,&model,resolved,sizeof resolved)) return 1;
    if (tts && !language) language="ka";
    if (!model || (!gpu && device>=0) || (!serve && server_opt) ||
        (serve && (audio || input || output || partial)) ||
        (tts ? audio || partial || !language || strcmp(language,"ka") || (!serve && (!input || !output))
             : (!serve && !audio))) return speech_help(stderr);
    SpeechOptions options={.model=model,.language=language,.context_bias=ctx_bias,
                           .seed=(unsigned)seed,.beam=beam,
                           .synthesis=tts,.gpu=gpu,.device=device,.threads=threads};
    char err[512]={0};
    SpeechSession *session=speech_session_open(&options,err,sizeof err);
    int rc=1;
    if (!session) goto done;

    const SpeechSessionInfo *info=speech_session_info(session);
    if (partial && !info->partial) {
        snprintf(err,sizeof err,"--partial is supported on TinyASR (.tzf/.tzf.gz) models only");
        goto done;
    }

    if (serve) {
        rc=speech_http_run(session,host,port);
    } else if (tts) {
        unsigned char *wav=NULL;
        size_t bytes=0;
        if (speech_session_synthesize(session,input,&wav,&bytes,err,sizeof err,NULL,NULL)==SPEECH_OK) {
            if (atomic_create_utf8(output,wav,bytes)) snprintf(err,sizeof err,"cannot write WAV. Use a new writable file");
            else rc=0;
        }
        free(wav);
        speech_session_report_turn_end(session);
    } else {
        MappedFile f;
        if (map_file(audio,&f)) { snprintf(err,sizeof err,"cannot open audio"); goto done; }
        char *json=NULL;
        double start=now_sec();
        size_t limit=info->is_tinyasr ? (128u << 20) : (info->full_context ? 12000000u : 7800000u);
        if (f.size>limit || f.size<4 || memcmp(f.base,"RIFF",4)) snprintf(err,sizeof err,"expected a bounded WAV file");
        else if (speech_session_transcribe(session,f.base,(size_t)f.size,partial,1,&json,err,sizeof err,NULL,NULL)==SPEECH_OK) {
            fprintf(stderr,"speech: transcribe %.3f s\n",now_sec()-start);
            puts(json);
            rc=0;
        }
        speech_transcript_free(json);
        unmap_file(&f);
    }
done:
    if (rc && *err) fprintf(stderr,"speech: %s\n",err);
    speech_session_close(session);
    return rc;
}
