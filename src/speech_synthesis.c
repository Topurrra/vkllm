/* AI-Guide's Georgian voice-design request contract. Synthesis is a separate
   speech graph. All utterance buffers and RNG state expire with the call. */
#include "speech_synthesis.h"
#include "omnivoice.h"
#include "omni_codec.h"
#include "platform.h"
#include "cJSON.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { RATE=24000, HOP=RATE/100, KEEP=10, PAUSE=50, EDGE=RATE/10 };

static void put16(unsigned char *dst,unsigned value) {
    dst[0]=(unsigned char)value; dst[1]=(unsigned char)(value>>8);
}
static void put32(unsigned char *dst,unsigned value) {
    put16(dst,value); put16(dst+2,value>>16);
}

/* Upstream operates on PCM16 in 10 ms steps. A 500 ms moving RMS
   window identifies long internal pauses. Keep 500 ms at either side of
   a split and 100 ms at each end, joining overlapping margins once. */
static int compact_voice(SpeechGraph *g,float *pcm,int samples) {
    if (samples<=0 || samples%HOP || samples>RATE*30) return sg_fail(g,"invalid decoder duration");
    int blocks=samples/HOP;
    uint64_t energy[3001]={0};
    for (int i=0;i<blocks;i++) {
        uint64_t sum=0;
        for (int j=0;j<HOP;j++) {
            int k=i*HOP+j;
            if (!isfinite(pcm[k])) return sg_fail(g,"non-finite decoded audio");
            int v=(int)fmaxf(-32768.f,fminf(32767.f,pcm[k]*32768.f));
            sum+=(uint64_t)(v*v);
            pcm[k]=(float)v;
        }
        energy[i+1]=energy[i]+sum;
    }
    /* floor(RMS) <= 32768 * 10^(-50/20) */
    const uint64_t limit=(uint64_t)104*104*HOP;
    unsigned char silent[3000]={0};
    for (int i=0;i+PAUSE<=blocks;i++)
        if (energy[i+PAUSE]-energy[i]<PAUSE*limit) memset(silent+i,1,PAUSE);
    /* Union overlapping quiet windows first. Keep the expanded margins of
       each non-silent region once, including at the original clip edges. */
    int dst=0,first=-1,last=-1;
    for (int i=0;i<blocks;) {
        int stop=i+1;
        if (silent[i]) {
            while (stop<blocks && silent[stop]) ++stop;
            if (!i && stop==blocks) return sg_fail(g,"decoder produced silence");
        }
        for (int j=i;j<stop;j++) {
            if (silent[i] && !(i>0 && j-i<PAUSE) && !(stop<blocks && stop-j<=PAUSE)) continue;
            if (energy[j+1]-energy[j]>=limit) {
                if (first<0) first=dst;
                last=dst;
            }
            if (dst!=j) memmove(pcm+dst*HOP,pcm+j*HOP,HOP*sizeof *pcm);
            ++dst;
        }
        i=stop;
    }
    if (first<0) return sg_fail(g,"decoder produced silence");
    int left=first>KEEP ? first-KEEP : 0;
    int right=last+1+KEEP<dst ? last+1+KEEP : dst;
    if (left) memmove(pcm,pcm+left*HOP,(size_t)(right-left)*HOP*sizeof *pcm);
    return (right-left)*HOP;
}

static int pack_voice(SpeechGraph *g,float *pcm,int samples,unsigned char **wav,size_t *length) {
    int n=compact_voice(g,pcm,samples);
    if (n<=0) return -1;
    float peak=0;
    for (int i=0;i<n;i++) peak=fmaxf(peak,fabsf(pcm[i]));
    if (!(peak>0)) return sg_fail(g,"empty waveform");
    int fade=n<2*EDGE ? n/2 : EDGE;
    unsigned bytes=(unsigned)(n+2*EDGE)*2;
    unsigned char *p=calloc(1,44+bytes);
    if (!p) return sg_fail(g,"cannot allocate WAV");
    memcpy(p,"RIFF",4); put32(p+4,36+bytes);
    memcpy(p+8,"WAVEfmt ",8); put32(p+16,16); put16(p+20,1); put16(p+22,1);
    put32(p+24,RATE); put32(p+28,RATE*2); put16(p+32,2); put16(p+34,16);
    memcpy(p+36,"data",4); put32(p+40,bytes);
    float final_peak=0;
    for (int i=0;i<n;i++) {
        float value=pcm[i]/peak*0.5f;
        int distance=i<n-1-i ? i : n-1-i;
        if (distance<fade && fade>1) value*=(float)distance/(fade-1);
        final_peak=fmaxf(final_peak,fabsf(value));
        put16(p+44+2*(EDGE+i),(unsigned)(int)(value*32767.f));
    }
    if (final_peak<0.001f) { free(p); return sg_fail(g,"synthesized speech is too quiet"); }
    *wav=p;
    *length=44+bytes;
    return 0;
}

static int valid_input(const char *text) {
    int count=0,spoken=0;
    if (!text || strstr(text,"<|") || strstr(text,"|>")) return 0;
    for (const char *p=text;*p;) {
        int c=sg_utf8_next(&p);
        if (c<0 || (c<32 && c!='\n' && c!='\r' && c!='\t') || ++count>500) return 0;
        if (c>32) spoken=1;
    }
    return spoken;
}

int speech_synthesize(SpeechGraph *g,const char *text,unsigned seed,unsigned char **wav,size_t *length) {
    int *codes=NULL,frames=0,samples=0;
    float *pcm=NULL;
    *wav=NULL; *length=0;
    if (!valid_input(text)) return sg_fail(g,"expected 1 to 500 UTF-8 characters without control tokens");
    double begin=now_sec();
    int rc=omnivoice_generate(g,text,seed,&codes,&frames);
    if (rc==-2) { free(codes); return -2; }
    double generated=now_sec();
    if (!rc && !sg_stop(g)) rc=omni_codec_decode(g,codes,frames,&pcm,&samples);
    free(codes);
    if (!rc && !sg_stop(g)) rc=pack_voice(g,pcm,samples,wav,length);
    free(pcm);
    if (rc || sg_stop(g) || !*wav) { free(*wav); *wav=NULL; *length=0; return -1; }
    double end=now_sec(),duration=(double)(*length-44)/(2*RATE);
    fprintf(stderr,"speech: generation %.3f s, codec and WAV %.3f s, audio %.3f s, RTF %.3f\n",
            generated-begin,end-generated,duration,(end-begin)/duration);
    return 0;
}

int speech_write_wav(const char *path,const unsigned char *wav,size_t bytes) {
    return atomic_create_utf8(path,wav,bytes);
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
        if ((bit==1 && !valid_input(s)) || (bit==2 && strcmp(s,"ka")) ||
            (bit==4 && strcmp(s,"omnivoice")) || (bit==8 && strcmp(s,"default")) ||
            (bit==16 && strcmp(s,"wav"))) goto bad;
    }
    if ((seen&3)==3) return o;
bad:
    cJSON_Delete(o);
    return NULL;
}

void speech_synthesis_http(SpeechGraph *g,HttpExchange *x,unsigned seed,const char *body,size_t n) {
    cJSON *o=parse_tts(body,n);
    if (!o) {
        http_error(x,422,"expected input, language ka, model omnivoice, default voice and WAV format");
        return;
    }
    const char *text=cJSON_GetObjectItemCaseSensitive(o,"input")->valuestring;
    unsigned char *wav=NULL;
    size_t bytes=0;
    int rc=speech_synthesize(g,text,seed,&wav,&bytes);
    cJSON_Delete(o);
    if (http_cancelled(x)) http_error(x,499,"request cancelled");
    else if (rc==-2) http_error(x,422,"use plain spoken text with estimated audio at most 30 seconds");
    else if (rc) http_error(x,500,"speech synthesis failed");
    else {
        double until=now_sec()+30;
        if (!http_begin(x,200,"audio/wav",bytes,"X-Voice-Engine: omnivoice-voice-ka\r\n",until))
            http_write(x,wav,bytes,until);
    }
    free(wav);
}
