#include "tensor_projection.h"
#include "operations/public/vector_math.h"
#include "platform.h"
#include <math.h>
#include <limits.h>
#include <stdint.h>

ProjectionStatus projection_f32_bytes(int rows,int in,int out,size_t *weight_bytes,size_t *output_bytes) {
    if (weight_bytes) *weight_bytes=0;
    if (output_bytes) *output_bytes=0;
    if (rows<=0 || in<=0 || out<=0 || !weight_bytes || !output_bytes) return PROJECTION_INVALID;
    if ((size_t)rows>SIZE_MAX/sizeof(float)/(size_t)in ||
        (size_t)in>SIZE_MAX/(size_t)out || (size_t)rows>SIZE_MAX/(size_t)out ||
        (size_t)in*(size_t)out>SIZE_MAX/sizeof(float) ||
        (size_t)rows*(size_t)out>SIZE_MAX/sizeof(float)) return PROJECTION_INVALID;
    *weight_bytes=(size_t)in*(size_t)out*sizeof(float);
    *output_bytes=(size_t)rows*(size_t)out*sizeof(float);
    return PROJECTION_OK;
}

/* All extent and pointer arithmetic is checked before any dereference.
   Read-only X and W may alias. Writable Y must be disjoint from both. */
static int span_ok(const void *p,size_t bytes,size_t alignment) {
    return p && bytes && !((uintptr_t)p%alignment) && bytes<=UINTPTR_MAX-(uintptr_t)p;
}

static int overlaps(const void *a,size_t na,const void *b,size_t nb) {
    return (uintptr_t)a<(uintptr_t)b+nb && (uintptr_t)b<(uintptr_t)a+na;
}

static ProjectionStatus projection_validate(const Projection *p) {
    size_t wb,yb;
    if (!p || (p->w.half!=0 && p->w.half!=1) ||
        projection_f32_bytes(p->rows,p->in,p->out,&wb,&yb)!=PROJECTION_OK)
        return PROJECTION_INVALID;
    const size_t xb=(size_t)p->rows*p->in*sizeof(float);
    const size_t row=(size_t)p->in*(p->w.half?sizeof(uint16_t):sizeof(float));
    wb=row*(size_t)p->out;
    if (p->w.row_bytes!=row || p->w.bytes<wb ||
        !span_ok(p->w.data,p->w.bytes,p->w.half?_Alignof(uint16_t):_Alignof(float)) ||
        !span_ok(p->x,xb,_Alignof(float)) || !span_ok(p->y,yb,_Alignof(float)) ||
        overlaps(p->y,yb,p->x,xb) || overlaps(p->y,yb,p->w.data,wb))
        return PROJECTION_INVALID;
    return PROJECTION_OK;
}

ProjectionStatus projection_bind(Projection *p,const void *w,size_t weight_bytes,int half,
                                 const float *x,float *y,int rows,int in,int out) {
    if (!p) return PROJECTION_INVALID;
    *p=(Projection){0};
    if (in<=0 || (size_t)in>SIZE_MAX/sizeof(float)) return PROJECTION_INVALID;
    size_t stride=(size_t)in*(half?sizeof(uint16_t):sizeof(float));
    Projection candidate={{w,weight_bytes,stride,half},x,y,rows,in,out};
    if (projection_validate(&candidate)!=PROJECTION_OK) return PROJECTION_INVALID;
    *p=candidate;
    return PROJECTION_OK;
}

ProjectionStatus projection_bind_f32(Projection *p,const float *w,const float *x,float *y,
                                     int rows,int in,int out) {
    size_t bytes,output;
    if (projection_f32_bytes(rows,in,out,&bytes,&output)!=PROJECTION_OK) {
        if (p) *p=(Projection){0};
        return PROJECTION_INVALID;
    }
    return projection_bind(p,w,bytes,0,x,y,rows,in,out);
}

ProjectionStatus projection_f32_result(const float *y,int rows,int out,const volatile sig_atomic_t *stop) {
    size_t wb,ob;
    if (!y || projection_f32_bytes(rows,1,out,&wb,&ob)!=PROJECTION_OK) return PROJECTION_INVALID;
    for (size_t i=0;i<ob/sizeof(float);i++) {
        if (stop && *stop) return PROJECTION_CANCELLED;
        if (!isfinite(y[i])) return PROJECTION_NONFINITE;
    }
    return PROJECTION_OK;
}

ProjectionStatus projection_f32_compare(const float *reference,const float *actual,size_t count,float atol,float rtol) {
    if (!reference || !actual || !count || !isfinite(atol) || !isfinite(rtol) || atol<0 || rtol<0)
        return PROJECTION_INVALID;
    for (size_t i=0;i<count;i++) {
        if (!isfinite(reference[i]) || !isfinite(actual[i])) return PROJECTION_NONFINITE;
        if (fabs((double)reference[i]-actual[i])>(double)atol+(double)rtol*fabs(reference[i])) return PROJECTION_MISMATCH;
    }
    return PROJECTION_OK;
}

typedef struct {
    const Projection *p;
    const volatile sig_atomic_t *stop;
    int offset;
} TileJob;

static float product(const Projection *m, int r, int j) {
    const float *x = m->x + (size_t)r*m->in;
    const uint8_t *w=(const uint8_t *)m->w.data+(size_t)j*m->w.row_bytes;
    return m->w.half ? dot_f32_f16(x,(const uint16_t *)w,m->in)
                     : dot_f32(x,(const float *)w,m->in);
}

static void cpu_tile(void *arg, int task, int thread) {
    (void)thread;
    const TileJob *job=arg;
    const Projection *m=job->p;
    task+=job->offset;
    int blocks=(m->out-1)/32+1;
    int first=(task/blocks)*12, left=task%blocks*32;
    int end=m->rows-first>12 ? first+12 : m->rows;
    int right=m->out-left>32 ? left+32 : m->out;
    for (int j=left; j<right && (!job->stop || !*job->stop);) {
        if (right-j>=4 && !m->w.half) {
            const float *w=(const float *)m->w.data+(size_t)j*m->in;
            int r=first;
            for (; end-r>=3; r+=3)
                dot4x3_f32(w,m->in,m->x+(size_t)r*m->in,m->in,m->in,
                           m->y+(size_t)r*m->out+j,m->out);
            for (; r<end; r++)
                dot4_f32(w,m->in,m->x+(size_t)r*m->in,m->in,m->y+(size_t)r*m->out+j);
            j+=4;
        } else {
            for (int r=first; r<end; r++) m->y[(size_t)r*m->out+j]=product(m,r,j);
            j++;
        }
    }
}

/* The Q4 helper only admits the device. Sample actual F32 results on every
   projection and check all elements before allowing the next layer to run. */
int projection_check(const Projection *m) {
    if (projection_validate(m)!=PROJECTION_OK) return -1;
    for (int i=0; i<3; i++) {
        int r=(int)((int64_t)(m->rows-1)*i/2), j=(int)((int64_t)(m->out-1)*i/2);
        float expected=product(m,r,j), got=m->y[(size_t)r*m->out+j];
        if (projection_f32_compare(&expected,&got,1,0.002f,0.002f)!=PROJECTION_OK) return -1;
    }
    return projection_f32_result(m->y,m->rows,m->out,NULL)==PROJECTION_OK ? 0 : -1;
}

static ProjectionStatus projection_run(const Projection *p,const volatile sig_atomic_t *stop,
                                       int (*cancel)(void *),void *ctx) {
    if (projection_validate(p)!=PROJECTION_OK) return PROJECTION_INVALID;
    int row_tiles=(p->rows-1)/12+1,blocks=(p->out-1)/32+1;
    if (row_tiles>INT_MAX/blocks) return PROJECTION_INVALID;
    TileJob job={p,stop,0};
    int count=row_tiles*blocks;
    /* Only the owner may poll a socket or mutate a cancellation context.
       Join each bounded group before polling again or changing its offset. */
    while (job.offset<count) {
        if ((stop && *stop) || (cancel && cancel(ctx))) return PROJECTION_CANCELLED;
        int n=count-job.offset;
        if (cancel && n>256) n=256;
        if (p->rows==1) {
            for (int i=0;i<n;i++) cpu_tile(&job,i,0);
        } else pool_run(cpu_tile,&job,n);
        job.offset+=n;
    }
    return (stop && *stop) || (cancel && cancel(ctx)) ? PROJECTION_CANCELLED : PROJECTION_OK;
}

ProjectionStatus projection_cpu_cancel(const Projection *p,int (*cancel)(void *),void *ctx) {
    return projection_run(p,NULL,cancel,ctx);
}

ProjectionStatus projection_cpu(const Projection *p,const volatile sig_atomic_t *stop) {
    return projection_run(p,stop,NULL,NULL);
}

int projection_finish(const Projection *p,const float *bias) {
    if (projection_validate(p)!=PROJECTION_OK) return -1;
    if (bias) {
        size_t bytes=(size_t)p->out*sizeof(float);
        if (!span_ok(bias,bytes,_Alignof(float)) ||
            overlaps(bias,bytes,p->y,(size_t)p->rows*bytes)) return -1;
    }
    if (bias) for (int i=0;i<p->rows;i++) {
        float *row=p->y+(size_t)i*p->out;
        for (int j=0;j<p->out;j++) {
            row[j]+=bias[j];
        }
    }
    return projection_f32_result(p->y,p->rows,p->out,NULL)==PROJECTION_OK ? 0 : -1;
}
