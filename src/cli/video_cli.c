#define _POSIX_C_SOURCE 200809L
#include "cli/public/video.h"
#include "runtime/public/video.h"
#include "setup.h"
#include "media_server.h"
#include <stdint.h>

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#define video_dup _dup
#define video_dup2 _dup2
#define video_close _close
#define video_write _write
#else
#include <unistd.h>
#define video_dup dup
#define video_dup2 dup2
#define video_close close
#define video_write write
#endif

static int number(const char *value, int min, int *dst) {
    unsigned n=0;
    if (!*value) return -1;
    for (; *value; value++) {
        unsigned d=(unsigned)(*value-'0');
        if (d>9 || n>(INT32_MAX-d)/10) return -1;
        n=n*10+d;
    }
    if ((int)n<min) return -1;
    *dst=(int)n;
    return 0;
}

static int help(FILE *stream) {
    fputs("vkllm --animate -m MODEL.vklm --portrait IMAGE --audio SPEECH.wav --video NEW.avi\n"
          "vkllm --animate --serve -m MODEL.vklm [--host 127.0.0.1] [--port 8091]\n"
          "  [--persistent] [--timeout 600] [--first-clip-timeout SEC] [--ffmpeg ABSOLUTE_PATH]\n"
          "  POST /v1/animate or /v1/animate/stream. Bearer token via VKLLM_FLASHHEAD_TOKEN.\n"
          "  [--gpu auto|0|-1] [--gpu-device INDEX] [-t N] [--seed N]\n"
          "  [--fast] [--fp16] [--progress|--no-progress] [--worker]\n"
          "  [--auto] [--ram-limit-mib N] [--segments]\n"
          "  --diagnostics with -m MODEL reports the device and plan as JSON without a render.\n"
          "  --segments emits indexed VIDEO.000000.avi clips instead of a complete file.\n"
          "  --fast selects --gpu-attention, --gpu-conv and --gpu-ffn together.\n"
          "  --worker reads RUN <seed> lines on stdin using the supplied paths.\n"
          "  Remove each completed AVI before requesting the next one.\n"
          "  FlashHead Lite or Pro. GPU 0 selects CPU, -1 requires Vulkan projections.\n"
          "  JPEG/PNG, PCM16 WAV up to 35 seconds. Does not read or write the chat INI.\n",stream);
    return stream==stderr;
}

static int worker_replies(void) {
    int fd=video_dup(1);
    if (fd<0) return -1;
#ifdef _WIN32
    if (SetHandleInformation((HANDLE)_get_osfhandle(fd),HANDLE_FLAG_INHERIT,0) &&
        _setmode(fd,_O_BINARY)>=0 && video_dup2(2,1)>=0 &&
        SetStdHandle(STD_OUTPUT_HANDLE,(HANDLE)_get_osfhandle(1))) return fd;
#else
    if (fcntl(fd,F_SETFD,FD_CLOEXEC)>=0 && video_dup2(2,1)>=0) return fd;
#endif
    video_close(fd);
    return -1;
}

static int worker_seed(const char *value, int *seed) {
    return number(value,0,seed);
}

int fh_cli(int argc, char **argv) {
    const char *root=NULL;
    char resolved[4096], error[256];
    int model_arg=-1;
    MediaServerConfig server={.host="127.0.0.1",.port=8091,.timeout=600};
    int serve=0,service_opts=0,seed_pin=0;
    const char *model=NULL,*portrait=NULL,*audio=NULL,*video=NULL;
    int threads=0,device=-1,gpu=1,seed=42,worker=0;
    unsigned operations=0;
    int segments=0,automatic=0,diagnostics=0,limit_mib=0;
    if (argc==3 && !strcmp(argv[2],"--help")) return help(stdout);
    for (int i=2;i<argc;i++) {
        const char *arg=argv[i];
        if (!strcmp(arg,"--serve")) { serve=1; continue; }
        if (!strcmp(arg,"--persistent")) { server.persistent=service_opts=1; continue; }
        if (!strcmp(arg,"--host") || !strcmp(arg,"--port") || !strcmp(arg,"--ffmpeg") ||
            !strcmp(arg,"--timeout") || !strcmp(arg,"--first-clip-timeout")) {
            const char *v=argv[++i];
            if (!v || !*v) return help(stderr);
            service_opts=1;
            if (!strcmp(arg,"--host")) server.host=v;
            else if (!strcmp(arg,"--ffmpeg")) server.ffmpeg=v;
            else if (!strcmp(arg,"--port")) {
                if (number(v,1,&server.port) || server.port>65535) return help(stderr);
            } else {
                char *end=NULL;
                double seconds=strtod(v,&end);
                if (*end || !isfinite(seconds) || seconds<=0) return help(stderr);
                if (!strcmp(arg,"--timeout")) server.timeout=seconds;
                else server.first_clip=seconds;
            }
            continue;
        }
        if (server.count>=(int)(sizeof server.forward/sizeof server.forward[0])-1) return help(stderr);
        server.forward[server.count++]=arg;
        if (!strcmp(arg,"--fast")) operations|=GPU_OP_ATTENTION|GPU_OP_CONV|GPU_OP_FFN;
        else if (!strcmp(arg,"--gpu-attention")) operations|=GPU_OP_ATTENTION;
        else if (!strcmp(arg,"--gpu-conv")) operations|=GPU_OP_CONV;
        else if (!strcmp(arg,"--gpu-ffn")) operations|=GPU_OP_FFN;
        else if (!strcmp(arg,"--fp16")) operations|=GPU_OP_FP16;
        else if (!strcmp(arg,"--no-progress")) operations|=VIDEO_NO_PROGRESS;
        else if (!strcmp(arg,"--progress")) operations&=~VIDEO_NO_PROGRESS;
        else if (!strcmp(arg,"--segments")) { segments=1; continue; }
        else if (!strcmp(arg,"--auto")) { automatic=1; continue; }
        else if (!strcmp(arg,"--diagnostics")) { diagnostics=1; continue; }
        else if (!strcmp(arg,"--worker")) { worker=1; continue; }
        else {
            const char *v=argv[++i];
            if (!v || !*v) return help(stderr);
            server.forward[server.count++]=v;
            if (!strcmp(arg,"-m") || !strcmp(arg,"--model")) {
                model=v; model_arg=server.count-1;
            } else if (!strcmp(arg,"--models-dir")) {
                root=v; server.count-=2;
            } else if (!strcmp(arg,"--portrait")) portrait=v;
            else if (!strcmp(arg,"--audio")) audio=v;
            else if (!strcmp(arg,"--video")) video=v;
            else if (!strcmp(arg,"--gpu")) {
                if (!strcmp(v,"auto")) gpu=1;
                else if (!strcmp(v,"0")) gpu=0;
                else if (!strcmp(v,"-1")) gpu=-1;
                else return help(stderr);
            } else if (!strcmp(arg,"--gpu-device")) {
                if (number(v,0,&device)) return help(stderr);
            } else if (!strcmp(arg,"-t") || !strcmp(arg,"--threads")) {
                if (number(v,1,&threads)) return help(stderr);
            } else if (!strcmp(arg,"--ram-limit-mib")) {
                if (number(v,1,&limit_mib)) return help(stderr);
            } else if (!strcmp(arg,"--seed")) {
                seed_pin=1;
                if (number(v,0,&seed)) return help(stderr);
            } else return help(stderr);
        }
    }
    if (library_file(root,&model,resolved,sizeof resolved)) return 1;
    if (model_arg>=0) server.forward[model_arg]=model;
    if (serve) {
        if (!model || (!gpu && device>=0) || worker || diagnostics || audio || portrait ||
            video || segments || seed_pin) return help(stderr);
        if (video_runtime_validate_model(model,error,sizeof error)) {
            fprintf(stderr,"FlashHead: %s\n",error[0] ? error : "unsupported or incomplete model directory");
            return 1;
        }
        server.model=model;
        return media_server_run(&server);
    }
    if (service_opts || !model || (!gpu && device>=0) ||
        (diagnostics && (worker || audio || portrait || video)) ||
        (!diagnostics && (!portrait || !audio || !video))) return help(stderr);
    const char *ext=video ? strrchr(video,'.') : NULL;
    if (!diagnostics && (!ext || strlen(ext)!=4 || (ext[1]!='a' && ext[1]!='A') ||
        (ext[2]!='v' && ext[2]!='V') || (ext[3]!='i' && ext[3]!='I'))) {
        fputs("FlashHead: choose a new .avi output file\n",stderr);
        return 1;
    }
    int replies=(worker || diagnostics) ? worker_replies() : -1;
    if ((worker || diagnostics) && replies<0) {
        fputs("FlashHead: worker pipe unavailable\n",stderr);
        return 1;
    }
    VideoRuntimeOptions options={threads,device,gpu,operations,segments,worker,automatic,limit_mib,diagnostics};
    VideoRuntime *runtime=video_runtime_open(model,&options,error,sizeof error);
    if (!runtime) {
        fprintf(stderr,"FlashHead: %s\n",error[0] ? error : "model load failed");
        if (replies>=0) video_close(replies);
        return 1;
    }
    int rc=0;
    if (diagnostics) {
        rc=video_runtime_diagnostics(runtime,replies,error,sizeof error);
    } else if (worker) {
        /* While blocked on stdin there is no output to unwind. */
        signal(SIGINT,SIG_DFL);
        for (;;) {
            char command[20];
            size_t n=0;
            int ch;
            while ((ch=fgetc(stdin))!=EOF && ch!='\n') {
                if (!ch || n==sizeof command-1) { snprintf(error,sizeof error,"invalid worker command"); rc=VIDEO_RUNTIME_ERROR; break; }
                command[n++]=(char)ch;
            }
            if (rc) break;
            if (ch==EOF && !n && feof(stdin)) break;
            command[n]=0;
            int next_seed;
            if (ch!='\n' || strncmp(command,"RUN ",4) || worker_seed(command+4,&next_seed)) {
                snprintf(error,sizeof error,"invalid worker command");
                rc=VIDEO_RUNTIME_ERROR;
                break;
            }
            VideoRuntimeRequest request={portrait,audio,video,next_seed};
            rc=video_runtime_render(runtime,&request,error,sizeof error);
            signal(SIGINT,SIG_DFL);
            if (rc || video_write(replies,"OK\n",3)!=3) {
                if (!rc) { snprintf(error,sizeof error,"worker reply failed"); rc=VIDEO_RUNTIME_ERROR; }
                break;
            }
        }
    } else {
        VideoRuntimeRequest request={portrait,audio,video,seed};
        rc=video_runtime_render(runtime,&request,error,sizeof error);
    }
    if (rc) fprintf(stderr,"FlashHead: %s\n",error[0] ? error : "render failed");
    video_runtime_close(runtime);
    if (replies>=0) video_close(replies);
    return rc ? 1 : 0;
}
