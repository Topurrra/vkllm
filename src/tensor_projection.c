#include "tensor_projection.h"
#include "kernels.h"
#include "platform.h"
#include <math.h>
#include <stdint.h>

ProjectionStatus projection_f32_bytes(int rows,int in,int out,size_t *weight_bytes,size_t *output_bytes) {
    if (weight_bytes) *weight_bytes=0;
    if (output_bytes) *output_bytes=0;
    if (rows<=0 || in<=0 || out<=0 || !weight_bytes || !output_bytes) return PROJECTION_INVALID;
    if ((size_t)in>SIZE_MAX/(size_t)out || (size_t)rows>SIZE_MAX/(size_t)out ||
        (size_t)in*(size_t)out>SIZE_MAX/sizeof(float) ||
        (size_t)rows*(size_t)out>SIZE_MAX/sizeof(float)) return PROJECTION_INVALID;
    *weight_bytes=(size_t)in*(size_t)out*sizeof(float);
    *output_bytes=(size_t)rows*(size_t)out*sizeof(float);
    return PROJECTION_OK;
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
        if (fabsf(reference[i]-actual[i])>atol+rtol*fabsf(reference[i])) return PROJECTION_MISMATCH;
    }
    return PROJECTION_OK;
}

typedef struct {
    const Projection *p;
    const volatile sig_atomic_t *stop;
} TileJob;

static float product(const Projection *m, int r, int j) {
    const float *x = m->x + (size_t)r*m->in;
    size_t start = (size_t)j*m->in;
    return m->w->half ? dot_f32_f16(x,(const uint16_t *)m->w->data+start,m->in)
                      : dot_f32(x,(const float *)m->w->data+start,m->in);
}

static void cpu_tile(void *arg, int task, int thread) {
    (void)thread;
    const TileJob *job=arg;
    const Projection *m=job->p;
    int blocks=(m->out+31)/32;
    int first=(task/blocks)*12, left=task%blocks*32;
    int end=first+12<m->rows ? first+12 : m->rows;
    int right=left+32<m->out ? left+32 : m->out;
    for (int j=left; j<right && (!job->stop || !*job->stop);) {
        if (j+4<=right && !m->w->half) {
            const float *w=(const float *)m->w->data+(size_t)j*m->in;
            int r=first;
            for (; r+3<=end; r+=3)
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
    for (int i=0; i<3; i++) {
        int r=(m->rows-1)*i/2, j=(m->out-1)*i/2;
        float expected=product(m,r,j), got=m->y[(size_t)r*m->out+j];
        if (!isfinite(expected) || fabsf(expected-got)>0.002f*(1+fabsf(expected))) return -1;
    }
    for (size_t i=0; i<(size_t)m->out*m->rows; i++) if (!isfinite(m->y[i])) return -1;
    return 0;
}

void projection_cpu(const Projection *p,const volatile sig_atomic_t *stop) {
    TileJob job={p,stop};
    int count=((p->rows+11)/12)*((p->out+31)/32);
    if (p->rows==1) {
        for (int i=0;i<count;i++) cpu_tile(&job,i,0);
    } else pool_run(cpu_tile,&job,count);
}

int projection_finish(const Projection *p,const float *bias) {
    for (int i=0;i<p->rows;i++) {
        float *row=p->y+(size_t)i*p->out;
        for (int j=0;j<p->out;j++) {
            if (bias) row[j]+=bias[j];
            if (!isfinite(row[j])) return -1;
        }
    }
    return 0;
}
