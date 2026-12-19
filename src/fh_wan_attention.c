#include "fh_wan.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Wan uses F.normalize with a floor on the L2 length, unlike the text
   RMSNorm epsilon inside the square root. Gamma can be stored in F16. */
int fh_wan_normalize(FH *f,float *data,size_t rows,int channels,
                     const char *name,int ndim,int silu) {
    float scale[384];
    const FHTensor *g=fh_tensor(f,name);
    if (!g || !data || channels<1 || channels>384 || g->ndim!=ndim ||
        g->shape[0]!=channels || g->n!=(size_t)channels)
        return fh_fail(f,"invalid Wan normalization tensor %s",name);
    for (int j=0; j<channels; ++j) scale[j]=fh_value(g,j);
    const float root=sqrtf((float)channels);
    for (size_t row=0; row<rows; ++row) {
        if (!(row%2048) && fh_cancelled(f)) return fh_fail(f,"Wan normalization interrupted");
        float *x=data+row*channels;
        float sum=0;
        for (int j=0; j<channels; ++j) sum+=x[j]*x[j];
        if (!isfinite(sum)) return fh_fail(f,"nonfinite Wan normalization input");
        float length=fmaxf(1e-12f,sqrtf(sum));
        for (int j=0; j<channels; ++j) {
            float y=x[j]/length*root*scale[j];
            x[j]=silu ? y/(1.f+expf(-y)) : y;
        }
    }
    return 0;
}

int fh_wan_attention(FH *f,float *data,int frames,int side,int channels,const char *base) {
    if (!data || !base || frames<1 || frames>FH_FRAMES || side!=64 || channels!=384)
        return fh_fail(f,"unsupported Wan spatial attention shape");
    const int rows=side*side;
    const size_t n=(size_t)rows*channels;
    char gamma[128], qkv_w[128], qkv_b[128], out_w[128], out_b[128];
    snprintf(gamma,sizeof gamma,"%s.norm.gamma",base);
    snprintf(qkv_w,sizeof qkv_w,"%s.to_qkv.weight",base);
    snprintf(qkv_b,sizeof qkv_b,"%s.to_qkv.bias",base);
    snprintf(out_w,sizeof out_w,"%s.proj.weight",base);
    snprintf(out_b,sizeof out_b,"%s.proj.bias",base);
    float *buf=fh_alloc(f,4*n*sizeof(float));
    if (!buf) return fh_fail(f,"could not allocate Wan spatial attention workspace");
    float *qkv=buf+n;
    int status=-1;
    for (int t=0; t<frames; ++t) {
        float *x=data+t*n;
        memcpy(buf,x,n*sizeof(float));
        if (fh_wan_normalize(f,buf,rows,channels,gamma,3,0) ||
            fh_linear(f,qkv,buf,qkv_w,qkv_b,rows,channels,3*channels) ||
            fh_attention_cpu(f,buf,qkv,qkv+channels,qkv+2*channels,rows,3*channels,1,channels) ||
            fh_linear(f,qkv,buf,out_w,out_b,rows,channels,channels)) goto done;
        for (size_t i=0; i<n; ++i) x[i]+=qkv[i];
    }
    status=0;
done:
    fh_free(buf);
    return status;
}
