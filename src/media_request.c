#include "media_request.h"
#include "core/public/video_input.h"
#include "runtime/public/video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "cJSON.h"
#include "platform.h"

#define REQ_LIMIT (32u * 1024u * 1024u)
#define PORTRAIT_LIMIT (12u * 1024u * 1024u)
#define AUDIO_LIMIT (8u * 1024u * 1024u)

static int fail(FHMediaError *e, int status, const char *msg) {
    if (e) { e->status=status; snprintf(e->message,sizeof(e->message),"%s",msg); }
    return -1;
}
static int decode64(const char *s, size_t n, uint8_t **out, size_t *outn) {
    static const signed char bad=-1;
    signed char tab[256]; size_t i, raw, pad=0, j=0; uint8_t *p;
    memset(tab,bad,sizeof(tab));
    for (i=0;i<26;i++){tab['A'+i]=(signed char)i;tab['a'+i]=(signed char)(26+i);}
    for(i=0;i<10;i++)tab['0'+i]=(signed char)(52+i);
    tab[(unsigned char)'+']=62;tab[(unsigned char)'/']=63;
    if (!n || n%4) return 0;
    if(s[n-1]=='=')pad++;
    if(n>1&&s[n-2]=='=')pad++;
    raw=n/4*3-pad; p=(uint8_t*)malloc(raw?raw:1); if(!p)return 0;
    for(i=0;i<n;i+=4){ unsigned v[4],k;
        for(k=0;k<4;k++){
            unsigned char c=(unsigned char)s[i+k];
            if(c=='=' ){ if(i+4!=n||k<2||(k==2&&pad!=2)||(k==3&&pad==0)){free(p);return 0;} v[k]=0; }
            else {if(tab[c]<0 || (i+4==n&&((k>=4-pad)))){free(p);return 0;}v[k]=(unsigned)tab[c];}
        }
        if(i+4==n && ((pad==2&&(v[1]&15))||(pad==1&&(v[2]&3)))){free(p);return 0;}
        { unsigned x=(v[0]<<18)|(v[1]<<12)|(v[2]<<6)|v[3];
          if(j<raw)p[j++]=(uint8_t)(x>>16);
          if(j<raw)p[j++]=(uint8_t)(x>>8);
          if(j<raw)p[j++]=(uint8_t)x; }
    }
    *out=p;*outn=raw;return 1;
}

void fh_media_request_free(FHMediaRequest *r) {
    if (r) { free(r->portrait); free(r->audio); memset(r,0,sizeof(*r)); }
}

/* Accept exactly a flat object of strings and an optional decimal seed.
   Parse strings with cJSON for escape handling. Do not build a generic
   object tree or coerce a float/exponent, even for a large hostile body. */
static const char *blank(const char *p,const char *end) {
    while (p<end && (*p==' ' || *p=='\t' || *p=='\r' || *p=='\n')) p++;
    return p;
}
static cJSON *quoted(const char **pos,const char *end) {
    const char *q=*pos;
    if (q==end || *q++!='"') return NULL;
    for (;q<end && *q!='"';q++) {
        if ((unsigned char)*q<32) return NULL;
        if (*q=='\\') {
            if (++q==end || (end-q>=5 && !memcmp(q,"u0000",5))) return NULL;
        }
    }
    if (q==end) return NULL;
    const char *stop=NULL;
    cJSON *v=cJSON_ParseWithLengthOpts(*pos,(size_t)(q+1-*pos),&stop,0);
    if (!cJSON_IsString(v) || stop!=q+1) { cJSON_Delete(v); return NULL; }
    *pos=stop;
    return v;
}
static int decimal_seed(const char *s,size_t n,unsigned *seed) {
    if (!n || n>10) return -1;
    uint64_t v=0;
    for (size_t i=0;i<n;i++) {
        if (s[i]<'0' || s[i]>'9') return -1;
        v=v*10+s[i]-'0';
    }
    if (v>INT32_MAX) return -1;
    *seed=(unsigned)v;
    return 0;
}
int fh_media_request_parse(const char *json,size_t len,FHMediaRequest *out,FHMediaError *err) {
    if (!out) return fail(err,400,"missing request output");
    memset(out,0,sizeof *out);
    if (err) memset(err,0,sizeof *err);
    if (!json || !len || len>REQ_LIMIT) return fail(err,len>REQ_LIMIT ? 413 : 400,"invalid request size");
    const char *end=json+len,*p=blank(json,end),*message="invalid JSON request";
    unsigned seen=0;
    out->seed=42;
    if (p==end || *p++!='{') goto bad;
    for (;;) {
        p=blank(p,end);
        cJSON *key=quoted(&p,end);
        if (!key) goto bad;
        const char *name=key->valuestring;
        unsigned id=!strcmp(name,"portrait") ? 1 : !strcmp(name,"wav") ? 2 :
                    !strcmp(name,"seed") ? 4 : !strcmp(name,"fallback") ? 8 : 0;
        cJSON_Delete(key);
        if (!id || (seen&id)) goto bad;
        seen|=id;
        p=blank(p,end);
        if (p==end || *p++!=':') goto bad;
        p=blank(p,end);
        if (p==end) goto bad;
        if (id==4 && *p!='"') {
            const char *start=p;
            while (p<end && *p>='0' && *p<='9') p++;
            if ((p-start>1 && *start=='0') || decimal_seed(start,(size_t)(p-start),&out->seed)) goto bad;
        } else {
            cJSON *v=quoted(&p,end);
            if (!v) goto bad;
            const char *s=v->valuestring;
            size_t n=strlen(s);
            int ok=0;
            if (id==4) ok=!decimal_seed(s,n,&out->seed);
            else if (id==8) ok=out->fallback_audio=!strcmp(s,"audio");
            else if (id==1) ok=n<=4*((PORTRAIT_LIMIT+2)/3) && decode64(s,n,&out->portrait,&out->portrait_len)
                                  && out->portrait_len<=PORTRAIT_LIMIT;
            else ok=n<=4*((AUDIO_LIMIT+2)/3) && decode64(s,n,&out->audio,&out->audio_len)
                      && out->audio_len<=AUDIO_LIMIT;
            cJSON_Delete(v);
            if (!ok) goto bad;
        }
        p=blank(p,end);
        if (p==end) goto bad;
        if (*p=='}') { p++; break; }
        if (*p++!=',') goto bad;
    }
    if (blank(p,end)!=end || (seen&3)!=3) goto bad;
    message="portrait must be PNG or JPEG";
    if (!((out->portrait_len>=3 && !memcmp(out->portrait,"\xff\xd8\xff",3)) ||
          (out->portrait_len>=8 && !memcmp(out->portrait,"\x89PNG\r\n\x1a\n",8)))) goto bad;
    message="expected PCM16 WAV, 1-2 channels, 8-48 kHz, up to 35 seconds";
    VideoInputPcm wav;
    if (video_input_pcm_info(out->audio,out->audio_len,&wav) ||
        wav.rate<8000 || wav.rate>48000 || wav.samples<=0 || wav.samples>35*wav.rate) goto bad;
    out->frames=(unsigned)(((uint64_t)wav.samples*VIDEO_FPS+wav.rate-1)/wav.rate);
    return 0;
bad:
    fh_media_request_free(out);
    return fail(err,400,message);
}

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
/* This validates only our own raw BGR24/PCM16 writer's output, never
   arbitrary input supplied by a caller. Check the finished index as well
   as the declared duration before announcing a part. */
int fh_media_avi_validate(const char *path,uint32_t max_frames,uint32_t *actual,FHMediaError *err) {
    uint64_t size=file_size_utf8(path);
    FILE *fp=fopen_utf8(path,"rb");
    unsigned char h[88],m[12],e[32];
    if (!fp) return fail(err,500,"cannot open AVI");
    if (size>INT32_MAX || fread(h,1,sizeof h,fp)!=sizeof h ||
        memcmp(h,"RIFF",4) || le32(h+4)+8ULL!=size || memcmp(h+8,"AVI LIST",8) ||
        memcmp(h+20,"hdrlavih",8) || le32(h+28)!=56 || le32(h+32)!=1000000/VIDEO_FPS ||
        le32(h+56)!=2 || le32(h+64)!=VIDEO_SIDE || le32(h+68)!=VIDEO_SIDE) goto bad_avi;
    uint32_t frames=le32(h+48);
    uint64_t movie=20ULL+le32(h+16);
    const uint32_t image=3*VIDEO_SIDE*VIDEO_SIDE,
                   audio=2*VIDEO_RATE/VIDEO_FPS,stride=16+image+audio;
    if (!frames || frames>max_frames || movie<sizeof h || movie+12>size ||
        fseek(fp,(long)movie,SEEK_SET) || fread(m,1,12,fp)!=12 || memcmp(m,"LIST",4) ||
        memcmp(m+8,"movi",4) || le32(m+4)!=4+(uint64_t)stride*frames) goto bad_avi;
    uint64_t index=movie+8+le32(m+4);
    if (index+8+32ULL*frames!=size || fseek(fp,(long)index,SEEK_SET) ||
        fread(e,1,8,fp)!=8 || memcmp(e,"idx1",4) || le32(e+4)!=frames*32) goto bad_avi;
    for (uint32_t i=0;i<frames;i++) {
        uint32_t offset=4+i*stride;
        if (fread(e,1,32,fp)!=32 || memcmp(e,"00db",4) || memcmp(e+16,"01wb",4) ||
            le32(e+8)!=offset || le32(e+12)!=image || le32(e+24)!=offset+8+image ||
            le32(e+28)!=audio) goto bad_avi;
    }
    fclose(fp);
    *actual=frames;
    return 0;
bad_avi:
    fclose(fp);
    return fail(err,500,"invalid or incomplete AVI");
}
