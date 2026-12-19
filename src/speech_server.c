/* One explicitly selected speech graph per process. Both the CLI and HTTP
   adapter call the same input, inference and JSON result path. */
#include "speech_server.h"
#include "setup.h"
#include "asr_model.h"
#include "speech_graph.h"
#include "speech_synthesis.h"
#include "gigaam.h"
#include "speech_sherpa.h"
#include "http_service.h"
#include "media_pcm.h"
#include "auto.h"
#include "gpu_evidence.h"
#include "kernels.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *language,*model;
    AsrFastConformer *ka;
    speech_sherpa *sherpa;
    SpeechFamily family;
    SpeechGraph *graph;
    unsigned seed;
    Gpu *gpu;
    int full_context, allow_fallback;
} Speech;
static const char transcription[]="/v1/audio/transcriptions";

static int speech_help(FILE *out) {
    fputs("vkllm --transcribe -m ka.vklm --language ka [--gpu auto|0|-1] [--gpu-device N] [-t N]\n"
          "vkllm --transcribe -m gigaam.vklm --language ka|en|ru [--gpu auto|0|-1]\n"
          "vkllm --transcribe -m EN_RU_DIR --sherpa-library ABSOLUTE_PATH --language en|ru\n"
          "  Add --audio FILE.wav [--partial] or --serve [--host 127.0.0.1] [--port 8092]\n"
          "  POST /v1/audio/transcriptions with PCM16 WAV, bearer via VKLLM_SPEECH_TOKEN.\n"
          "  AS01 is conversational, AS02 is final utterance only. Sherpa is an optional CPU library.\n"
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
static int match_type(const char *s,const char *name) {
    if (!s) return 0;
    while (*name) if (tolower((unsigned char)*s++)!=*name++) return 0;
    while (*s==' ' || *s=='\t') ++s;
    return !*s || *s==';';
}
static int speech_accepts(const char *path,const char *type) {
    size_t n=sizeof transcription-1;
    if (strncmp(path,transcription,n) || (path[n] && path[n]!='?')) return 404;
    if (!match_type(type,"audio/wav") && !match_type(type,"audio/x-wav") &&
        !match_type(type,"audio/pcm") && !match_type(type,"application/octet-stream")) return 415;
    return 0;
}
/* The service is deliberately pinned. Never silently route a language,
   partial result or explicit model to an incompatible checkpoint. */
static int selection(const Speech *s,const char *path,int *partial) {
    const char *q=strchr(path,'?');
    if (!q) return 0;
    char fields[384];
    if (strlen(++q)>=sizeof fields) return -1;
    strcpy(fields,q);
    unsigned seen=0;
    for (char *p=fields;p;) {
        char *next=strchr(p,'&');
        if (next) *next++=0;
        char *v=strchr(p,'=');
        if (!v) return -1;
        *v++=0;
        unsigned bit;
        if (!strcmp(p,"model")) {
            bit=1;
            if (strcmp(v,s->model) && strcmp(v,"auto")) return -1;
        } else if (!strcmp(p,"language")) {
            bit=2;
            if (strcmp(v,s->language) && !(s->ka && !strcmp(v,"auto"))) return -1;
        } else if (!strcmp(p,"mode")) {
            bit=4;
            if (strcmp(v,s->full_context ? "full-context" : "realtime")) return -1;
        } else if (!strcmp(p,"partial")) {
            bit=8;
            if (!strcmp(v,"true") || !strcmp(v,"1")) *partial=1;
            else if (strcmp(v,"false") && strcmp(v,"0")) return -1;
        } else return -1;
        if (seen&bit) return -1;
        seen|=bit;
        p=next;
    }
    return !s->sherpa && *partial ? -1 : 0;
}
static int cancel_speech(void *ctx) { return http_cancelled(ctx); }
static int synthesis_accepts(const char *path,const char *type) {
    if (strcmp(path,"/v1/audio/speech")) return 404;
    return match_type(type,"application/json") ? 0 : 415;
}
static void synthesis_request(void *state,HttpExchange *x,const char *path,const char *type,const char *body,size_t n) {
    (void)path; (void)type;
    Speech *s=state;
    char err[256]={0};
    sg_begin(s->graph,&s->gpu,s->allow_fallback,cancel_speech,x,err,sizeof err);
    speech_synthesis_http(s->graph,x,s->seed,body,n);
    if (sg_end(s->graph) && *err) fprintf(stderr,"speech: %s\n",err);
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","turn-end",s->gpu);
    sys_memory_report("speech","turn-end");
}

/* AI-Guide orders script labels by frequency for formatted transcripts.
   These annotations do not identify the spoken language before inference. */
static int add_span(cJSON *o,const char *text,int count,const char *hint) {
    const char *labels[]={"ka","en","ru"};
    int hits[3]={0};
    for (const char *p=text;*p;) {
        int c=sg_utf8_next(&p);
        if (c<0) return -1;
        if ((c>=0x10d0 && c<=0x10f0) || (c>=0x1c90 && c<=0x1cbf)) hits[0]++;
        else if ((c>='A' && c<='Z') || (c>='a' && c<='z')) hits[1]++;
        else if ((c>=0x410 && c<=0x44f) || c==0x401 || c==0x451) hits[2]++;
    }
    cJSON *langs=cJSON_AddArrayToObject(o,"languages"),*spans=cJSON_AddArrayToObject(o,"segments");
    if (!langs || !spans) return -1;
    const char *primary=hint;
    for (int i=0;i<3;i++) {
        int k=0;
        for (int j=1;j<3;j++) if (hits[j]>hits[k]) k=j;
        if (!hits[k]) break;
        if (!i) primary=labels[k];
        cJSON *label=cJSON_CreateString(labels[k]);
        if (!label || !cJSON_AddItemToArray(langs,label)) { cJSON_Delete(label); return -1; }
        hits[k]=0;
    }
    if (!*text) return 0;
    cJSON *span=cJSON_CreateObject();
    if (!span || !cJSON_AddItemToArray(spans,span)) { cJSON_Delete(span); return -1; }
    return cJSON_AddNumberToObject(span,"start",0) && cJSON_AddNumberToObject(span,"end",count/16000.0) &&
           cJSON_AddStringToObject(span,"text",text) && cJSON_AddStringToObject(span,"language",primary) ? 0 : -1;
}

static int recognize_impl(Speech *s,const void *audio,size_t n,int partial,int wav,char **json,char *err,int cap,HttpExchange *x) {
    char *text=NULL;
    *json=NULL;
    /* Avoid doing even bounded PCM conversion for an exchange which has
       already been cancelled. The inference backends also poll cancellation,
       but that is too late to protect request-side preprocessing. */
    if (x && http_cancelled(x)) {
        snprintf(err,cap,"request cancelled");
        return 499;
    }
    int count=0,seconds=s->full_context ? 30 : 20;
    float *samples=NULL;
    MediaPcmStatus st=(wav ? media_pcm_wav_16k : media_pcm_raw_16k)(audio,n,seconds,&samples,&count);
    if (st!=MEDIA_PCM_OK) {
        snprintf(err,cap,"could not prepare PCM16 audio (%d seconds maximum)",seconds);
        return st==MEDIA_PCM_INVALID ? 400 : 500;
    }
    if (x && http_cancelled(x)) {
        free(samples);
        snprintf(err,cap,"request cancelled");
        return 499;
    }
    if (s->family==SG_GIGAAM && count<320) {
        free(samples);
        snprintf(err,cap,"GigaAM requires at least 20 ms of audio");
        return 400;
    }
    int rc=0;
    if (!media_pcm_speech_gain(samples,count)) text=calloc(1,1);
    else if (s->family==SG_GIGAAM) {
        sg_begin(s->graph,&s->gpu,s->allow_fallback,x ? cancel_speech : NULL,x,err,cap);
        rc=gigaam_transcribe(s->graph,samples,count,s->language,&text);
        if (sg_end(s->graph)) rc=-1;
        if (!rc && text) {
            size_t first=0,last=strlen(text);
            while (first<last && isspace((unsigned char)text[first])) ++first;
            while (last>first && isspace((unsigned char)text[last-1])) --last;
            memmove(text,text+first,last-first);
            text[last-first]=0;
        }
    } else if (s->ka) {
        rc=asr_fastconformer_transcribe(s->ka,samples,count,s->gpu,&text,err,cap,x ? cancel_speech : NULL,x);
        if (rc==ASR_DEVICE_FAILED && s->allow_fallback && !gpu_failed(s->gpu) && (!x || !http_cancelled(x))) {
            if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","abandon",s->gpu);
            fprintf(stderr,"speech: Vulkan projection failed, retrying this utterance on CPU\n");
            gpu_close(s->gpu);
            s->gpu=NULL;
            rc=asr_fastconformer_transcribe(s->ka,samples,count,NULL,&text,err,cap,x ? cancel_speech : NULL,x);
        }
    } else
        rc=speech_sherpa_transcribe(s->sherpa,samples,count,partial,&text,err,(size_t)cap,x ? cancel_speech : NULL,x);
    free(samples);
    if (x && http_cancelled(x)) {
        free(text);
        snprintf(err,cap,"request cancelled");
        return 499;
    }
    if (rc) { free(text); return 500; }
    cJSON *o=cJSON_CreateObject();
    if (o && text && cJSON_AddStringToObject(o,"text",text) &&
        cJSON_AddStringToObject(o,"language",s->language) && cJSON_AddStringToObject(o,"model",s->model) &&
        (s->family!=SG_GIGAAM || !add_span(o,text,count,s->language)))
        *json=cJSON_PrintUnformatted(o);
    cJSON_Delete(o);
    free(text);
    if (!*json) { snprintf(err,cap,"could not serialize transcript"); return 500; }
    return 0;
}
static int recognize(Speech *s,const void *audio,size_t n,int partial,int wav,char **json,char *err,int cap,HttpExchange *x) {
    int status=recognize_impl(s,audio,n,partial,wav,json,err,cap,x);
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","turn-end",s->gpu);
    sys_memory_report("speech","turn-end");
    return status;
}
static void speech_request(void *state,HttpExchange *x,const char *path,const char *type,const char *body,size_t n) {
    Speech *s=state;
    int partial=0;
    if (selection(s,path,&partial)) {
        http_error(x,400,"unsupported model, language, mode or partial request for this listener");
        return;
    }
    int wav=match_type(type,"audio/wav") || match_type(type,"audio/x-wav");
    if ((n&1) || (wav && (n<4 || memcmp(body,"RIFF",4)))) {
        http_error(x,400,"invalid PCM16 audio"); return;
    }
    if (!wav && n>(s->full_context ? 960000u : 640000u)) { http_error(x,413,"audio too large"); return; }
    char err[256]={0},*json=NULL;
    if (match_type(type,"application/octet-stream") && n>=4 && !memcmp(body,"RIFF",4)) wav=1;
    double start=now_sec();
    int status=recognize(s,body,n,partial,wav,&json,err,sizeof err,x);
    if (http_cancelled(x)) http_error(x,499,"request cancelled");
    else if (status) {
        if (status==500) fprintf(stderr,"speech: %s\n",err);
        http_error(x,status,status==500 ? "transcription failed" : err);
    } else {
        fprintf(stderr,"speech: transcribe %.3f s\n",now_sec()-start);
        http_json(x,200,json);
    }
    cJSON_free(json);
}

int speech_cli(int argc,char **argv) {
    const char *root=NULL;
    char resolved[4096];
    const char *model=NULL,*library=NULL,*audio=NULL,*host="127.0.0.1",*language=NULL;
    const char *input=NULL,*output=NULL;
    int tts=!strcmp(argv[1],"--synthesize"),seed=87021;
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
        else if (tts && !strcmp(a,"--text")) input=v;
        else if (tts && !strcmp(a,"--output")) output=v;
        else if (tts && !strcmp(a,"--seed")) {
            if (uint_option(v,2147483647,&seed)) return speech_help(stderr);
        }
        else if (!strcmp(a,"--sherpa-library")) library=v;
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
    if (!library && library_file(root,&model,resolved,sizeof resolved)) return 1;
    if (tts && !language) language="ka";
    if (!model || !language || (!gpu && device>=0) || (!serve && server_opt) ||
        (serve && (audio || input || output || partial)) ||
        (tts ? audio || library || partial || strcmp(language,"ka") || (!serve && (!input || !output))
             : (!serve && !audio) || (partial && !library)) ||
        (library && (device>=0 || gpu<0 || threads))) return speech_help(stderr);
    Speech s={.language=language,.model=library ? "nemotron" : "ka-fastconformer",.seed=(unsigned)seed};
    char err[512]={0};
    int rc=1;
    double start=now_sec();
    if (library) {
        s.sherpa=speech_sherpa_open(library,model,language,err,sizeof err);
        if (!s.sherpa) goto done;
    } else {
        s.family=sg_identify(model);
        if (s.family==SG_UNKNOWN || tts!=(s.family==SG_OMNIVOICE)) {
            snprintf(err,sizeof err,"cannot open a supported %s .vklm package",tts ? "synthesis" : "recognition");
            goto done;
        }
        if (strcmp(language,"ka") && (s.family!=SG_GIGAAM || (strcmp(language,"en") && strcmp(language,"ru")))) {
            snprintf(err,sizeof err,"unsupported language for this package. Select ka, or en or ru for GigaAM");
            goto done;
        }
        if (s.family==SG_FASTCONFORMER) {
            s.ka=asr_fastconformer_open(model,err,sizeof err);
            if (!s.ka) goto done;
            s.full_context=asr_fastconformer_conversational(s.ka);
            if (!s.full_context) s.model="nvidia-fastconformer";
        } else {
            s.graph=sg_open(model,s.family,err,sizeof err);
            if (!s.graph) goto done;
            s.full_context=s.family==SG_GIGAAM;
            s.model=tts ? "omnivoice" : "gigaam";
        }
        s.allow_fallback=gpu==1 && device<0;
        if (gpu) {
            AutoGpuCollection evidence={0};
            int i=auto_ops_candidate(device,&evidence);
            if (i<0 || gpu_ops_open_checked(i,&evidence.result.devices.dev[i],&s.gpu,0,err,sizeof err)) {
                if (!*err) snprintf(err,sizeof err,"Vulkan unavailable. %.420s",evidence.diagnostic);
                if (gpu<0 || device>=0) goto done;
                fprintf(stderr,"speech: CPU fallback (%s)\n",err);
                err[0]=0;
            }
        }
        kernels_init();
        pool_init(threads ? threads : cpu_count());
    }
    fprintf(stderr,"speech: %s (%s), %s, load %.3f s\n",s.model,language,
            s.gpu ? gpu_name(s.gpu) : "CPU",now_sec()-start);
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","load",s.gpu);
    sys_memory_report("speech","load");
    size_t limit=tts ? 65536u : s.full_context ? 12000000u : serve ? 3900000u : 7800000u;
    if (serve) {
        HttpService api={"speech",host,getenv("VKLLM_SPEECH_TOKEN"),port,limit,&s,NULL,
                         tts ? synthesis_accepts : speech_accepts,tts ? synthesis_request : speech_request,
                         tts ? "/v1/audio/speech/cancel" : "/v1/audio/transcriptions/cancel"};
        rc=http_service_run(&api);
    } else if (tts) {
        size_t bytes=0;
        unsigned char *wav=NULL;
        sg_begin(s.graph,&s.gpu,s.allow_fallback,NULL,NULL,err,sizeof err);
        int status=speech_synthesize(s.graph,input,s.seed,&wav,&bytes);
        if (!sg_end(s.graph) && !status) {
            if (speech_write_wav(output,wav,bytes)) snprintf(err,sizeof err,"cannot write WAV. Use a new writable file");
            else rc=0;
        }
        free(wav);
        if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","turn-end",s.gpu);
        sys_memory_report("speech","turn-end");
    } else {
        MappedFile f;
        if (map_file(audio,&f)) { snprintf(err,sizeof err,"cannot open audio"); goto done; }
        char *json=NULL;
        start=now_sec();
        if (f.size>limit || f.size<4 || memcmp(f.base,"RIFF",4)) snprintf(err,sizeof err,"expected a bounded WAV file");
        else if (!recognize(&s,f.base,(size_t)f.size,partial,1,&json,err,sizeof err,NULL)) {
            fprintf(stderr,"speech: transcribe %.3f s\n",now_sec()-start);
            puts(json);
            rc=0;
        }
        cJSON_free(json);
        unmap_file(&f);
    }
done:
    if (rc && *err) fprintf(stderr,"speech: %s\n",err);
    if (s.gpu) gpu_close(s.gpu);
    sg_close(s.graph);
    if (s.ka) asr_fastconformer_close(s.ka);
    if (s.sherpa) speech_sherpa_close(s.sherpa);
    return rc;
}
