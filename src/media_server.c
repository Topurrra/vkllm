/* The controller owns the listener and a single private render workspace.
   Keep drivers in the same executable's worker mode so a stuck dispatch can
   be cancelled without ending the listener or replaying a request. */
#include "media_server.h"
#include "media_worker.h"
#include "media_request.h"
#include "http_service.h"
#include "runtime/public/video.h"
#include "platform.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <wincrypt.h>
#endif

typedef struct {
    const MediaServerConfig *config;
    media_worker *worker;
} Renderer;
typedef struct {
    Renderer *server;
    HttpExchange *x;
    int streaming, failure;
    unsigned next, sent, expected;
    double deadline, first, check_at;
    char boundary[56];
} VideoResponse;

static int make_boundary(char *id) {
    unsigned char bytes[24];
#ifdef _WIN32
    HCRYPTPROV h;
    if (!CryptAcquireContextW(&h,NULL,NULL,PROV_RSA_FULL,CRYPT_VERIFYCONTEXT|CRYPT_SILENT)) return -1;
    int ok=CryptGenRandom(h,sizeof bytes,bytes);
    CryptReleaseContext(h,0);
#else
    FILE *fp=fopen("/dev/urandom","rb");
    if (!fp) return -1;
    int ok=fread(bytes,1,sizeof bytes,fp)==sizeof bytes;
    fclose(fp);
#endif
    if (!ok) return -1;
    strcpy(id,"vkfh_");
    for (size_t i=0;i<sizeof bytes;i++) snprintf(id+5+2*i,3,"%02x",bytes[i]);
    return 0;
}

static int video_ready(void *state) {
    Renderer *r=state;
    return file_size_utf8(r->config->model) && file_size_utf8(media_worker_exe_path(r->worker)) &&
           (!r->config->ffmpeg || file_size_utf8(r->config->ffmpeg));
}
static int video_accepts(const char *path,const char *type) {
    if (strcmp(path,"/v1/animate") && strcmp(path,"/v1/animate/stream")) return 404;
    const char *mime="application/json";
    if (!type) return 415;
    while (*mime) if (tolower((unsigned char)*type++)!=*mime++) return 415;
    while (*type==' ' || *type=='\t') type++;
    return !*type || *type==';' ? 0 : 415;
}
static int write_input(const char *path,const void *data,size_t n) {
    FILE *fp=fopen_utf8(path,"wb");
    if (!fp) return -1;
    int ok=fwrite(data,1,n,fp)==n;
    return fclose(fp) || !ok ? -1 : 0;
}
static int abort_video(void *arg) {
    VideoResponse *v=arg;
    return http_cancelled(v->x);
}
static int worker_status(media_worker_result rc) {
    return rc==MEDIA_WORKER_OK ? 0 : rc==MEDIA_WORKER_TIMEOUT ? 504 : rc==MEDIA_WORKER_CANCELLED ? 499 : 500;
}
static double clip_limit(const VideoResponse *v) {
    return v->streaming && !v->sent ? v->first : v->deadline;
}
static int write_video(VideoResponse *v,const char *avi) {
    media_worker *worker=v->server->worker;
    const char *ffmpeg=v->server->config->ffmpeg;
    const char *type=ffmpeg ? "video/mp4" : "video/x-msvideo";
    const char *path=ffmpeg ? media_worker_mp4_path(worker) : avi;
    uint32_t frames=0;
    if (fh_media_avi_validate(avi,v->streaming ? 24 : v->expected,&frames,NULL) ||
        frames>v->expected-v->sent || (!v->streaming && frames!=v->expected)) return 500;
    if (ffmpeg) {
        int status=worker_status(media_worker_encode(worker,ffmpeg,avi,clip_limit(v),abort_video,v));
        if (status) return status;
    }
    uint64_t size=file_size_utf8(path);
    if (!size || (v->streaming && size>64ULL*1024*1024)) return 500;
    if (http_cancelled(v->x)) return 499;
    if (now_sec()>=clip_limit(v)) return 504;
    FILE *fp=fopen_utf8(path,"rb");
    if (!fp) return 500;
    double until=now_sec()+30;
    int failed=0;
    if (v->streaming) {
        until=fmin(until,v->deadline);
        char mime[128],part[640];
        snprintf(mime,sizeof mime,"multipart/mixed; boundary=%s",v->boundary);
        unsigned spf=VIDEO_RATE/VIDEO_FPS;
        int n=snprintf(part,sizeof part,
            "--%s\r\nContent-Type: %s\r\nContent-Length: %llu\r\n"
            "Content-Disposition: inline; filename=segment-%06u.%s\r\n"
            "X-Sequence: %u\r\nX-Frame-Offset: %u\r\nX-Frame-Count: %u\r\n"
            "X-Frame-Rate: %u\r\nX-Sample-Offset: %u\r\nX-Sample-Count: %u\r\nX-Sample-Rate: %u\r\n\r\n",
            v->boundary,type,(unsigned long long)size,v->next,ffmpeg ? "mp4" : "avi",v->next,
            v->sent,frames,VIDEO_FPS,v->sent*spf,frames*spf,VIDEO_RATE);
        failed=n<0 || (size_t)n>=sizeof part ||
            (!v->sent && http_begin(v->x,200,mime,UINT64_MAX,NULL,until)) ||
            http_write(v->x,part,(size_t)n,until);
    } else failed=http_begin(v->x,200,type,size,NULL,until);
    char buf[65536];
    while (size && !failed) {
        size_t n=size>sizeof buf ? sizeof buf : (size_t)size;
        failed=http_cancelled(v->x) || fread(buf,1,n,fp)!=n || http_write(v->x,buf,n,until);
        size-=n;
    }
    fclose(fp);
    if (failed || (v->streaming && http_write(v->x,"\r\n",2,until))) return 500;
    v->next++;
    v->sent+=frames;
    if (media_worker_remove(avi) || (ffmpeg && media_worker_remove(path))) return 500;
    return 0;
}
static int drain_segments(VideoResponse *v) {
    const char *base=media_worker_avi_path(v->server->worker);
    size_t cap=strlen(base)+16;
    char *path=malloc(cap);
    if (!path) return 500;
    int status=0;
    while (v->sent<v->expected) {
        if (now_sec()>=clip_limit(v)) { status=504; break; }
        snprintf(path,cap,"%s.%06u.avi",base,v->next);
        if (!file_size_utf8(path)) break;
        status=write_video(v,path);
        if (status) break;
    }
    free(path);
    return status;
}
static int render_progress(void *arg) {
    VideoResponse *v=arg;
    if (http_cancelled(v->x)) v->failure=499;
    else if (now_sec()>=clip_limit(v)) v->failure=504;
    else if (v->streaming && now_sec()>=v->check_at) {
        v->failure=drain_segments(v);
        v->check_at=now_sec()+0.075;
    }
    return v->failure!=0;
}

static int render(VideoResponse *v,const FHMediaRequest *r) {
    const MediaServerConfig *cfg=v->server->config;
    media_worker *w=v->server->worker;
    const char *portrait=media_worker_input_path(w), *audio=media_worker_audio_path(w), *avi=media_worker_avi_path(w);
    if (media_worker_clear_files(w) || write_input(portrait,r->portrait,r->portrait_len) ||
        write_input(audio,r->audio,r->audio_len) || (v->streaming && make_boundary(v->boundary))) return 500;
    const char *argv[112]={media_worker_exe_path(w),"--animate","--worker","--portrait",portrait,
                           "--audio",audio,"--video",avi};
    int n=9;
    if (sys_memory_reporting()) {
        memmove(argv+2,argv+1,(size_t)(n-1)*sizeof *argv);
        argv[1]="--memory-report";
        ++n;
    }
    if (v->streaming) argv[n++]="--segments";
    for (int i=0;i<cfg->count;i++) argv[n++]=cfg->forward[i];
    argv[n]=NULL;
    double now=now_sec();
    v->deadline=now+cfg->timeout;
    v->first=cfg->first_clip>0 ? fmin(v->deadline,now+cfg->first_clip) : v->deadline;
    int status=worker_status(media_worker_render(w,argv,r->seed,cfg->persistent,v->deadline,render_progress,v));
    if (v->failure) return v->failure;
    if (status) return status;
    if (!v->streaming) return write_video(v,avi);
    status=drain_segments(v);
    if (status) return status;
    if (v->sent!=v->expected || media_worker_segments_left(w)!=0 || http_cancelled(v->x)) return 500;
    char end[72];
    int len=snprintf(end,sizeof end,"--%s--\r\n",v->boundary);
    return http_write(v->x,end,(size_t)len,fmin(v->deadline,now_sec()+30)) ? 500 : 0;
}
static void video_request(void *state,HttpExchange *x,const char *path,const char *type,const char *body,size_t n) {
    (void)type;
    Renderer *r=state;
    FHMediaRequest request;
    FHMediaError err;
    if (fh_media_request_parse(body,n,&request,&err)) {
        http_error(x,err.status,err.message);
        return;
    }
    VideoResponse v={.server=r,.x=x,.streaming=!strcmp(path,"/v1/animate/stream"),.expected=request.frames};
    int status=render(&v,&request);
    sys_memory_report("video-controller","turn-end");
    if (media_worker_clear_files(r->worker)) fputs("media: cleanup pending worker retirement\n",stderr);
    if (status && !http_started(x)) {
        if (http_cancelled(x)) status=499;
        if (status!=499 && request.fallback_audio) {
            double until=now_sec()+30;
            if (!http_begin(x,200,"audio/wav",request.audio_len,"X-FlashHead-Fallback: audio\r\n",until))
                http_write(x,request.audio,request.audio_len,until);
        } else http_error(x,status,status==504 ? "generation timed out" :
                                status==499 ? "request cancelled" : "generation failed");
    }
    fh_media_request_free(&request);
}

int media_server_run(const MediaServerConfig *cfg) {
    Renderer r={cfg,media_worker_create()};
    if (!r.worker || !video_ready(&r)) {
        fputs("media: cannot prepare worker, model, or FFmpeg path\n",stderr);
        media_worker_destroy(r.worker);
        return 1;
    }
    HttpService s={"FlashHead",cfg->host,getenv("VKLLM_FLASHHEAD_TOKEN"),cfg->port,
                   32u<<20,&r,video_ready,video_accepts,video_request,"/v1/animate/cancel"};
    int rc=http_service_run(&s);
    media_worker_destroy(r.worker);
    return rc;
}
