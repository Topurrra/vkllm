#include "server/public/speech_http.h"
#include "http_service.h"
#include "cJSON.h"
#include "platform.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char transcription[]="/v1/audio/transcriptions";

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
static int selection(const SpeechSessionInfo *s,const char *path,int *partial) {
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
            if (!s->is_tinyasr && strcmp(v,s->language) && !(s->auto_language && !strcmp(v,"auto"))) return -1;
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
    return !s->partial && *partial ? -1 : 0;
}
static int cancel_speech(void *ctx) { return http_cancelled(ctx); }

static void speech_request(void *state,HttpExchange *x,const char *path,const char *type,const char *body,size_t n) {
    SpeechSession *session=state;
    const SpeechSessionInfo *info=speech_session_info(session);
    int partial=0;
    if (selection(info,path,&partial)) {
        http_error(x,400,"unsupported model, language, mode or partial request for this listener");
        return;
    }
    int wav=match_type(type,"audio/wav") || match_type(type,"audio/x-wav");
    if ((n&1) || (wav && (n<4 || memcmp(body,"RIFF",4)))) {
        http_error(x,400,"invalid PCM16 audio"); return;
    }
    if (!wav && n>(info->is_tinyasr ? 67108864u : info->full_context ? 960000u : 640000u)) { http_error(x,413,"audio too large"); return; }
    char err[256]={0},*json=NULL;
    if (match_type(type,"application/octet-stream") && n>=4 && !memcmp(body,"RIFF",4)) wav=1;
    double start=now_sec();
    SpeechResult status=speech_session_transcribe(session,body,n,partial,wav,&json,err,sizeof err,cancel_speech,x);
    if (http_cancelled(x) || status==SPEECH_CANCELLED) http_error(x,499,"request cancelled");
    else if (status==SPEECH_INVALID_AUDIO) http_error(x,400,err);
    else if (status!=SPEECH_OK) {
        fprintf(stderr,"speech: %s\n",err);
        http_error(x,500,"transcription failed");
    } else {
        fprintf(stderr,"speech: transcribe %.3f s\n",now_sec()-start);
        http_json(x,200,json);
    }
    speech_transcript_free(json);
}

/* Flat JSON only. Reject embedded NUL escapes before a value reaches
   a NUL-terminated C interface, including inside a member name. */
static cJSON *parse_tts(const char *body,size_t n) {
    int quoted=0,depth=0;
    for (size_t i=0;i<n;i++) {
        unsigned c=(unsigned char)body[i];
        if (c==0 || (c<32 && (quoted || (c!='\r' && c!='\n' && c!='\t')))) return NULL;
        if (quoted && c=='\\') {
            if (++i>=n || (n-i>=5 && !memcmp(body+i,"u0000",5))) return NULL;
        } else if (c=='"') quoted=!quoted;
        else if (!quoted && (c=='[' || c==']' || (c=='{' && ++depth>1) || (c=='}' && --depth<0)))
            return NULL;
    }
    if (depth || quoted) return NULL;
    cJSON *o=cJSON_ParseWithLengthOpts(body,n+1,NULL,1);
    if (!cJSON_IsObject(o)) goto bad;
    unsigned seen=0;
    for (cJSON *v=o->child;v;v=v->next) {
        const char *key=v->string;
        unsigned bit=!strcmp(key,"input") ? 1 : !strcmp(key,"language") ? 2 : !strcmp(key,"model") ? 4 :
                     !strcmp(key,"voice") ? 8 : !strcmp(key,"response_format") ? 16 : 0;
        if (!bit || (seen&bit)) goto bad;
        seen|=bit;
        if (bit==4 && cJSON_IsNull(v)) continue;
        if (!cJSON_IsString(v)) goto bad;
        const char *s=v->valuestring;
        if ((bit==1 && !speech_synthesis_input_valid(s)) || (bit==2 && strcmp(s,"ka")) ||
            (bit==4 && strcmp(s,"omnivoice")) || (bit==8 && strcmp(s,"default")) ||
            (bit==16 && strcmp(s,"wav"))) goto bad;
    }
    if ((seen&3)==3) return o;
bad:
    cJSON_Delete(o);
    return NULL;
}

static int synthesis_accepts(const char *path,const char *type) {
    if (strcmp(path,"/v1/audio/speech")) return 404;
    return match_type(type,"application/json") ? 0 : 415;
}
static void synthesis_request(void *state,HttpExchange *x,const char *path,const char *type,const char *body,size_t n) {
    (void)path;
    (void)type;
    SpeechSession *session=state;
    cJSON *o=parse_tts(body,n);
    if (!o) {
        http_error(x,422,"expected input, language ka, model omnivoice, default voice and WAV format");
        speech_session_report_turn_end(session);
        return;
    }

    const char *text=cJSON_GetObjectItemCaseSensitive(o,"input")->valuestring;
    unsigned char *wav=NULL;
    size_t bytes=0;
    char err[256]={0};
    SpeechResult status=speech_session_synthesize(session,text,&wav,&bytes,err,sizeof err,cancel_speech,x);
    cJSON_Delete(o);
    if (http_cancelled(x) || status==SPEECH_CANCELLED) http_error(x,499,"request cancelled");
    else if (status==SPEECH_INVALID_TEXT) http_error(x,422,"use plain spoken text with estimated audio at most 30 seconds");
    else if (status!=SPEECH_OK) http_error(x,500,"speech synthesis failed");
    else {
        double until=now_sec()+30;
        if (!http_begin(x,200,"audio/wav",bytes,"X-Voice-Engine: omnivoice-voice-ka\r\n",until))
            http_write(x,wav,bytes,until);
    }
    free(wav);
    if (status!=SPEECH_OK && *err) fprintf(stderr,"speech: %s\n",err);
    speech_session_report_turn_end(session);
}

int speech_http_run(SpeechSession *session,const char *host,int port) {
    const SpeechSessionInfo *info=speech_session_info(session);
    int tts=info->synthesis;
    size_t limit=tts ? 65536u : info->is_tinyasr ? 67108864u : info->full_context ? 12000000u : 3900000u;
    HttpService api={"speech",host,getenv("VKLLM_SPEECH_TOKEN"),port,limit,session,NULL,
                     tts ? synthesis_accepts : speech_accepts,tts ? synthesis_request : speech_request,
                     tts ? "/v1/audio/speech/cancel" : "/v1/audio/transcriptions/cancel"};
    return http_service_run(&api);
}
