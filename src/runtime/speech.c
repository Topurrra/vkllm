/* One explicitly selected model and optional private GPU context per session. */
#include "runtime/public/speech.h"
#include "speech_gpu.h"
#include "asr_model.h"
#include "speech_graph.h"
#include "speech_synthesis.h"
#include "gigaam.h"
#include "speech_sherpa.h"
#include "media_pcm.h"
#include "auto.h"
#include "gpu.h"
#include "gpu_evidence.h"
#include "operations/public/cpu_caps.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct SpeechSession {
    SpeechSessionInfo info;
    AsrFastConformer *ka;
    speech_sherpa *sherpa;
    SpeechFamily family;
    SpeechGraph *graph;
    unsigned seed;
    Gpu *gpu;
    int allow_fallback;
};

SpeechSession *speech_session_open(const SpeechOptions *options,char *err,int cap) {
    double start=now_sec();
    *err=0;
    SpeechSession *s=calloc(1,sizeof *s);
    if (!s) {
        snprintf(err,cap,"cannot allocate speech session");
        return NULL;
    }
    const char *model=options->model,*library=options->library,*language=options->language;
    int tts=options->synthesis,gpu=options->gpu,device=options->device,threads=options->threads;
    s->info=(SpeechSessionInfo){.language=language,.model=library ? "nemotron" : "ka-fastconformer",
                               .synthesis=tts};
    s->seed=options->seed;
    if (library) {
        s->sherpa=speech_sherpa_open(library,model,language,err,cap);
        if (!s->sherpa) goto failed;
        s->info.partial=1;
    } else {
        s->family=sg_identify(model);
        if (s->family==SG_UNKNOWN || tts!=(s->family==SG_OMNIVOICE)) {
            snprintf(err,cap,"cannot open a supported %s .vklm package",tts ? "synthesis" : "recognition");
            goto failed;
        }
        if (strcmp(language,"ka") && (s->family!=SG_GIGAAM || (strcmp(language,"en") && strcmp(language,"ru")))) {
            snprintf(err,cap,"unsupported language for this package. Select ka, or en or ru for GigaAM");
            goto failed;
        }
        if (s->family==SG_FASTCONFORMER) {
            s->ka=asr_fastconformer_open(model,err,cap);
            if (!s->ka) goto failed;
            s->info.auto_language=1;
            s->info.full_context=asr_fastconformer_conversational(s->ka);
            if (!s->info.full_context) s->info.model="nvidia-fastconformer";
        } else {
            s->graph=sg_open(model,s->family,err,cap);
            if (!s->graph) goto failed;
            s->info.full_context=s->family==SG_GIGAAM;
            s->info.model=tts ? "omnivoice" : "gigaam";
        }
        s->allow_fallback=gpu==1 && device<0;
        if (gpu) {
            AutoGpuCollection evidence={0};
            int i=auto_ops_candidate(device,&evidence);
            if (i<0 || gpu_ops_open_checked(i,&evidence.result.devices.dev[i],&s->gpu,0,err,cap)) {
                if (!*err) snprintf(err,cap,"Vulkan unavailable. %.420s",evidence.diagnostic);
                if (gpu<0 || device>=0) goto failed;
                fprintf(stderr,"speech: CPU fallback (%s)\n",err);
                err[0]=0;
            }
        }
        kernels_init();
        pool_init(threads ? threads : cpu_count());
    }
    fprintf(stderr,"speech: %s (%s), %s, load %.3f s\n",s->info.model,language,
            s->gpu ? gpu_name(s->gpu) : "CPU",now_sec()-start);
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","load",s->gpu);
    sys_memory_report("speech","load");
    return s;

failed:
    speech_session_close(s);
    return NULL;
}

void speech_session_close(SpeechSession *s) {
    if (!s) return;
    if (s->gpu) gpu_close(s->gpu);
    sg_close(s->graph);
    if (s->ka) asr_fastconformer_close(s->ka);
    if (s->sherpa) speech_sherpa_close(s->sherpa);
    free(s);
}

const SpeechSessionInfo *speech_session_info(const SpeechSession *s) {
    return &s->info;
}

void speech_session_report_turn_end(const SpeechSession *s) {
    if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","turn-end",s->gpu);
    sys_memory_report("speech","turn-end");
}

int speech_synthesis_input_valid(const char *text) {
    return speech_synth_text_valid(text);
}

SpeechResult speech_session_synthesize(SpeechSession *s,const char *text,unsigned char **wav,size_t *bytes,
                                       char *err,int cap,SpeechCancel cancel,void *ctx) {
    sg_begin(s->graph,&s->gpu,speech_runtime_projection_ops(),s->allow_fallback,cancel,ctx,err,cap);
    int status=speech_synthesize(s->graph,text,s->seed,wav,bytes);
    int failed=sg_end(s->graph);
    if (cancel && cancel(ctx)) return SPEECH_CANCELLED;
    if (status==-2) return SPEECH_INVALID_TEXT;
    return (failed || status) ? SPEECH_INFERENCE_FAILED : SPEECH_OK;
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

static SpeechResult transcribe(SpeechSession *s,const void *audio,size_t n,int partial,int wav,
                               char **json,char *err,int cap,SpeechCancel cancel,void *ctx) {
    char *text=NULL;
    *json=NULL;
    /* Check before preprocessing as well as during model execution. */
    if (cancel && cancel(ctx)) {
        snprintf(err,cap,"request cancelled");
        return SPEECH_CANCELLED;
    }
    int count=0,seconds=s->info.full_context ? 30 : 20;
    float *samples=NULL;
    MediaPcmStatus st=(wav ? media_pcm_wav_16k : media_pcm_raw_16k)(audio,n,seconds,&samples,&count);
    if (st!=MEDIA_PCM_OK) {
        snprintf(err,cap,"could not prepare PCM16 audio (%d seconds maximum)",seconds);
        return st==MEDIA_PCM_INVALID ? SPEECH_INVALID_AUDIO : SPEECH_INFERENCE_FAILED;
    }
    if (cancel && cancel(ctx)) {
        free(samples);
        snprintf(err,cap,"request cancelled");
        return SPEECH_CANCELLED;
    }
    if (s->family==SG_GIGAAM && count<320) {
        free(samples);
        snprintf(err,cap,"GigaAM requires at least 20 ms of audio");
        return SPEECH_INVALID_AUDIO;
    }
    int rc=0;
    if (!media_pcm_speech_gain(samples,count)) text=calloc(1,1);
    else if (s->family==SG_GIGAAM) {
        sg_begin(s->graph,&s->gpu,speech_runtime_projection_ops(),s->allow_fallback,cancel,ctx,err,cap);
        rc=gigaam_transcribe(s->graph,samples,count,s->info.language,&text);
        if (sg_end(s->graph)) rc=-1;
        if (!rc && text) {
            size_t first=0,last=strlen(text);
            while (first<last && isspace((unsigned char)text[first])) ++first;
            while (last>first && isspace((unsigned char)text[last-1])) --last;
            memmove(text,text+first,last-first);
            text[last-first]=0;
        }
    } else if (s->ka) {
        rc=asr_fastconformer_transcribe(s->ka,samples,count,s->gpu,speech_runtime_projection_ops(),&text,err,cap,cancel,ctx);
        if (rc==ASR_DEVICE_FAILED && s->allow_fallback && !gpu_failed(s->gpu) && (!cancel || !cancel(ctx))) {
            if (sys_memory_reporting()) gpu_evidence_print(stderr,"speech","abandon",s->gpu);
            fprintf(stderr,"speech: Vulkan projection failed, retrying this utterance on CPU\n");
            gpu_close(s->gpu);
            s->gpu=NULL;
            rc=asr_fastconformer_transcribe(s->ka,samples,count,NULL,speech_runtime_projection_ops(),&text,err,cap,cancel,ctx);
        }
    } else
        rc=speech_sherpa_transcribe(s->sherpa,samples,count,partial,&text,err,(size_t)cap,cancel,ctx);
    free(samples);
    if (cancel && cancel(ctx)) {
        free(text);
        snprintf(err,cap,"request cancelled");
        return SPEECH_CANCELLED;
    }
    if (rc) { free(text); return SPEECH_INFERENCE_FAILED; }
    cJSON *o=cJSON_CreateObject();
    if (o && text && cJSON_AddStringToObject(o,"text",text) &&
        cJSON_AddStringToObject(o,"language",s->info.language) && cJSON_AddStringToObject(o,"model",s->info.model) &&
        (s->family!=SG_GIGAAM || !add_span(o,text,count,s->info.language)))
        *json=cJSON_PrintUnformatted(o);
    cJSON_Delete(o);
    free(text);
    if (!*json) { snprintf(err,cap,"could not serialize transcript"); return SPEECH_INFERENCE_FAILED; }
    return SPEECH_OK;
}

SpeechResult speech_session_transcribe(SpeechSession *s,const void *audio,size_t n,int partial,int wav,
                                       char **json,char *err,int cap,SpeechCancel cancel,void *ctx) {
    SpeechResult result=transcribe(s,audio,n,partial,wav,json,err,cap,cancel,ctx);
    speech_session_report_turn_end(s);
    return result;
}

void speech_transcript_free(char *json) {
    cJSON_free(json);
}
