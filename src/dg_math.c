/* BF16 weights stay mapped. Block the output columns so a packed weight
   tile serves the entire canvas without expanding a layer to FP32. */
#include "dg_math.h"
#include "diffusiongemma.h"
#include "platform.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

enum { HIDDEN=2816, COLS=16, DEPTH=128 };

static float expand16(uint16_t x) {
    uint32_t u=(uint32_t)x<<16;
    float f;
    memcpy(&f,&u,sizeof f);
    return f;
}
static uint16_t round16(float f) {
    uint32_t u;
    memcpy(&u,&f,sizeof u);
    /* Round to nearest, ties to even. Nonfinite results fail the final scan. */
    if ((u&0x7f800000u)!=0x7f800000u) u+=0x7fffu+((u>>16)&1u);
    return (uint16_t)(u>>16);
}

typedef struct {
    const uint16_t *weights, *prob;
    const float *input;
    float *output;
    int rows, out, in;
} Product;

/* Each job owns its output columns. For conditioning the untransposed
   embedding is [vocab,hidden] and the input is rounded probabilities. */
static void multiply(void *ctx,int job,int thread) {
    (void)thread;
    const Product *m=ctx;
    const int col=job*COLS, width=m->out-col<COLS?m->out-col:COLS;
    float sums[DG_CANVAS][COLS], block[DEPTH][COLS];
    memset(sums,0,sizeof(sums[0])*m->rows);
    for (int k=0;k<m->in;k+=DEPTH) {
        if (ctrlc_pressed()) return;
        const int n=m->in-k<DEPTH?m->in-k:DEPTH;
        if (m->prob) {
            for (int t=0;t<n;t++) {
                const uint16_t *w=m->weights+(size_t)(k+t)*m->out+col;
                for (int j=0;j<width;j++) block[t][j]=expand16(w[j]);
            }
        } else {
            for (int j=0;j<width;j++) {
                const uint16_t *w=m->weights+(size_t)(col+j)*m->in+k;
                for (int t=0;t<n;t++) block[t][j]=expand16(w[t]);
            }
        }
        int r=0;
#if defined(__AVX2__)
        if (width==COLS) {
            for (;r+4<=m->rows;r+=4) {
                __m256 lo[4],hi[4];
                for (int i=0;i<4;i++) {
                    lo[i]=_mm256_loadu_ps(sums[r+i]);
                    hi[i]=_mm256_loadu_ps(sums[r+i]+8);
                }
                for (int t=0;t<n;t++) {
                    __m256 a=_mm256_loadu_ps(block[t]), b=_mm256_loadu_ps(block[t]+8);
                    for (int i=0;i<4;i++) {
                        size_t pos=(size_t)(r+i)*m->in+k+t;
                        __m256 x=_mm256_set1_ps(m->prob?expand16(m->prob[pos]):m->input[pos]);
#if defined(__FMA__)
                        lo[i]=_mm256_fmadd_ps(x,a,lo[i]);
                        hi[i]=_mm256_fmadd_ps(x,b,hi[i]);
#else
                        lo[i]=_mm256_add_ps(lo[i],_mm256_mul_ps(x,a));
                        hi[i]=_mm256_add_ps(hi[i],_mm256_mul_ps(x,b));
#endif
                    }
                }
                for (int i=0;i<4;i++) {
                    _mm256_storeu_ps(sums[r+i],lo[i]);
                    _mm256_storeu_ps(sums[r+i]+8,hi[i]);
                }
            }
        }
#endif
        for (;r<m->rows;r++) {
            for (int t=0;t<n;t++) {
                size_t pos=(size_t)r*m->in+k+t;
                float x=m->prob?expand16(m->prob[pos]):m->input[pos];
                for (int j=0;j<width;j++) sums[r][j]+=x*block[t][j];
            }
        }
    }
    float scale=m->prob?expand16(round16(sqrtf(HIDDEN))):1.0f;
    for (int r=0;r<m->rows;r++) {
        float *dest=m->output+(size_t)r*m->out+col;
        for (int j=0;j<width;j++) {
            float v=expand16(round16(sums[r][j]));
            dest[j]=m->prob?expand16(round16(v*scale)):v;
        }
    }
}

static int product(Product m) {
    pool_run(multiply,&m,(m.out+COLS-1)/COLS);
    if (ctrlc_pressed()) return -1;
    for (int i=0;i<m.rows*m.out;i++) {
        uint32_t u;
        memcpy(&u,m.output+i,sizeof u);
        if ((u&0x7f800000u)==0x7f800000u) return -1;
    }
    return ctrlc_pressed()?-1:0;
}

int dg_linear(const uint16_t *w,const float *x,float *y,int rows,int out,int in) {
    if (!w || !x || !y || rows<1 || rows>DG_CANVAS || out<1 || out>DG_VOCAB ||
        in<1 || in>8192) return -1;
    return product((Product){w,NULL,x,y,rows,out,in});
}

typedef struct {
    const uint16_t *previous;
    uint16_t *p;
    unsigned char ok[DG_CANVAS];
} Softmax;

static void normalize(void *ctx,int r,int thread) {
    (void)thread;
    if (ctrlc_pressed()) return;
    Softmax *m=ctx;
    const uint16_t *x=m->previous+r*DG_VOCAB;
    uint16_t *p=m->p+r*DG_VOCAB;
    float peak=expand16(x[0]);
    for (int i=0;i<DG_VOCAB;i++) {
        if ((x[i]&0x7f80u)==0x7f80u) return;
        float v=expand16(x[i]);
        if (v>peak) peak=v;
    }
    /* Partial sums limit rounding loss over the large vocabulary. */
    float sum=0;
    for (int i=0;i<DG_VOCAB;i+=256) {
        float part=0;
        for (int j=0;j<256;j++) part+=expf(expand16(x[i+j])-peak);
        sum+=part;
    }
    if (!(sum>0)) return;
    for (int i=0;i<DG_VOCAB;i++) p[i]=round16(expf(expand16(x[i])-peak)/sum);
    m->ok[r]=1;
}

size_t dg_math_workspace_bytes(void) {
    return (size_t)DG_CANVAS*DG_VOCAB*sizeof(uint16_t);
}

int dg_soft_embed(const uint16_t *table,const uint16_t *previous,float *out) {
    if (!table || !out || ctrlc_pressed()) return -1;
    if (!previous) {
        memset(out,0,(size_t)DG_CANVAS*HIDDEN*sizeof(float));
        return 0;
    }
    Softmax sm={previous,malloc(dg_math_workspace_bytes()),{0}};
    if (!sm.p) return -1;
    pool_run(normalize,&sm,DG_CANVAS);
    int rc=-1;
    for (int i=0;i<DG_CANVAS;i++) if (!sm.ok[i]) goto done;
    rc=product((Product){table,sm.p,NULL,out,DG_CANVAS,HIDDEN,DG_VOCAB});
done:
    free(sm.p);
    return rc;
}
