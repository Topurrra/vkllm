/* FlashHead renderer. History frames are context only.
   The last five new frames are held until the next overlap is available. */
#include "flashhead.h"
#include "fh_media.h"
#include "platform.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    PIXELS=FH_SIDE*FH_SIDE, RGB=PIXELS*3,
    SAMPLES=FH_RATE/FH_FPS, OVERLAP=5, LIMIT=35*FH_FPS
};

static float smooth(float x) {
    return x<=0 ? 0 : x>=1 ? 1 : x*x*(3-2*x);
}
static void quiet_frames(float *quiet, const float *pcm, int count) {
    float level[LIMIT], peak=0;
    for (int i=0; i<count; i++) {
        double power=0;
        for (int k=0; k<SAMPLES; k++) {
            float x=pcm[i*SAMPLES+k];
            power+=(double)x*x;
        }
        level[i]=sqrtf((float)(power/SAMPLES));
        if (level[i]>peak) peak=level[i];
    }
    /* A fully silent standby take keeps model-generated movement. */
    if (peak<0.002f) { memset(quiet,0,count*sizeof(float)); return; }
    float threshold=fmaxf(0.002f,0.015f*peak);
    int previous=-count, following=2*count;
    for (int i=0; i<count; i++) {
        if (level[i]>=threshold) previous=i;
        quiet[i]=(float)(i-previous);
    }
    for (int i=count-1; i>=0; i--) {
        if (level[i]>=threshold) following=i;
        quiet[i]=smooth((fminf(quiet[i],(float)(following-i))-5)/9);
    }
}

typedef struct {
    FH *f;
    FHAvi *avi;
    float *portrait, *backdrop;
    float quiet[LIMIT];
    int written, segment, end, batch_end, samples;
    const char *path;
    const float *pcm;
    uint8_t *bytes;
} Output;

static int emit(Output *o, const float *frame, const float *next, float blend) {
    if (fh_cancelled(o->f)) return fh_fail(o->f,"render interrupted");
    float quiet=o->quiet[o->written];
    for (int i=0; i<PIXELS; i++) {
        float weight=o->backdrop[i]+(1-o->backdrop[i])*quiet;
        for (int c=3*i; c<3*i+3; c++) {
            float v=frame[c];
            if (next) v+=blend*(next[c]-v);
            v+=weight*(o->portrait[c]-v);
            o->bytes[c]=(uint8_t)fminf(255,fmaxf(0,(v+1)*127.5f));
        }
    }
    if (!o->avi) {
        /* Release the safe prefix of each denoising window straight away.
           Keep a bounded segment size even on the last blended window. */
        int n=o->batch_end-o->written;
        if (n>24) n=(n+1)/2;
        int start=o->written*SAMPLES, samples=o->samples-start;
        o->avi=fh_avi_segment(o->f,o->path,o->segment++,o->pcm+start,
                              samples<n*SAMPLES ? samples : n*SAMPLES,n);
        if (!o->avi) return -1;
        o->end=o->written+n;
    }
    if (fh_avi_frame(o->avi,o->bytes)) return -1;
    o->written++;
    if (o->written==o->end) {
        FHAvi *a=o->avi;
        o->avi=NULL;
        if (fh_avi_close(a,1)) return -1;
    }
    return 0;
}

int fh_render(FH *f, const char *portrait, const char *audio, const char *video, int seed) {
    double started=now_sec();
    int samples=0, count=0, rc=-1;
    float *pcm=NULL, *rgb=NULL, *tail=NULL, *window=NULL, *features=NULL;
    float *reference=NULL, *motion=NULL, *latent=NULL;
    Output o={.f=f,.path=video};
    const FHGraph *g=fh_graph(f);
    const int step=fh_step(g), history=FH_FRAMES-step, chunk_samples=step*SAMPLES;
    const int latent_size=fh_latent_size(g), volume=fh_latent_frames(g)*latent_size;
    if (fh_audio(f,audio,&pcm,&samples,&count)) goto done;
    if (count<1 || count>LIMIT) { fh_fail(f,"invalid audio duration"); goto done; }
    o.portrait=fh_alloc(f, RGB*sizeof(float));
    if (!o.portrait) { fh_fail(f,"portrait allocation failed"); goto done; }
    if (fh_portrait(f,portrait,o.portrait)) goto done;
    o.pcm=pcm;
    o.samples=samples;
    if (!fh_segmented(f)) {
        o.avi=fh_avi_open(f,video,pcm,samples,count);
        if (!o.avi) goto done;
    }
    o.backdrop=fh_alloc(f, PIXELS*sizeof(float));
    o.bytes=fh_alloc(f, RGB);
    rgb=fh_alloc(f, (size_t)FH_FRAMES*RGB*sizeof(float));
    tail=fh_alloc(f, OVERLAP*RGB*sizeof(float));
    window=fh_zero(f, FH_AUDIO_SAMPLES,sizeof(float));
    features=fh_alloc(f, 200*FH_EMBED*sizeof(float));
    reference=fh_alloc(f, volume*sizeof(float));
    motion=fh_alloc(f, 2*latent_size*sizeof(float));
    latent=fh_alloc(f, volume*sizeof(float));
    if (!o.backdrop || !o.bytes || !rgb || !tail || !window || !features ||
        !reference || !motion || !latent) { fh_fail(f,"render allocation failed"); goto done; }
    quiet_frames(o.quiet,pcm,count);
    for (int i=0; i<PIXELS; i++) {
        float x=((i%FH_SIDE)/(FH_SIDE-1.f)-.50f)/.27f;
        float y=((i/FH_SIDE)/(FH_SIDE-1.f)-.44f)/.35f;
        o.backdrop[i]=smooth((sqrtf(x*x+y*y)-.91f)/.63f);
    }
    fh_progress(f,"portrait",0,1);
    if (fh_reference_cached(f,o.portrait,reference)) goto done;
    fh_progress(f,"portrait",1,1);
    memcpy(motion,reference,latent_size*sizeof(float));
    fh_seed(f,seed);
    for (int base=0; base<count; base+=step) {
        int n=count-base<step ? count-base : step;
        int more=base+n<count;
        int chunk=base/step+1;
        int chunks=(count+step-1)/step;
        fh_chunk(f,FH_CHUNK_START,chunk,chunks);
        memmove(window,window+chunk_samples,(FH_AUDIO_SAMPLES-chunk_samples)*sizeof(float));
        memcpy(window+FH_AUDIO_SAMPLES-chunk_samples,pcm+base*SAMPLES,chunk_samples*sizeof(float));
        if (fh_wav2vec(f,window,features) ||
            fh_denoise(f,features,reference,motion,base ? 2 : 1,latent)) goto done;
        fh_chunk(f,FH_DECODE_START,chunk,chunks);
        if (g->decode(f,latent,rgb)) goto done;
        fh_chunk(f,FH_DECODE_DONE,chunk,chunks);
        if (fh_color(f,rgb,o.portrait)) goto done;
        o.batch_end=base+n-(more ? OVERLAP : 0);
        if (base) for (int i=0; i<OVERLAP; i++)
            if (emit(&o,tail+i*RGB,rgb+(history-OVERLAP+i)*RGB,.85f*smooth((float)i/(OVERLAP-1))))
                goto done;
        int send=n-(more ? OVERLAP : 0);
        for (int i=0; i<send; i++) if (emit(&o,rgb+(history+i)*RGB,NULL,0)) goto done;
        if (more) memcpy(tail,rgb+(history+send)*RGB,OVERLAP*RGB*sizeof(float));
        /* Commit playable frames before computing context for the next window. */
        if (more) {
            if (g->encode(f,rgb+step*RGB,history,motion)) goto done;
            for (int i=0; i<2*latent_size; i++) motion[i]+=.12f*(reference[i]-motion[i]);
        }
        fh_chunk(f,FH_CHUNK_DONE,chunk,chunks);
    }
    if (o.written!=count || fh_cancelled(f)) { fh_fail(f,"incomplete video"); goto done; }
    rc=0;
done:
    if (o.avi && fh_avi_close(o.avi,!rc)) rc=-1;
    if (!rc) fprintf(stderr,"FlashHead: %d frames in %.2fs\n",count,now_sec()-started);
    fh_free(o.portrait); fh_free(o.backdrop); fh_free(o.bytes);
    fh_free(pcm); fh_free(rgb); fh_free(tail); fh_free(window); fh_free(features);
    fh_free(reference); fh_free(motion); fh_free(latent);
    return rc;
}
