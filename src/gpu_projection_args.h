/* Shared dense projection admission. The CPU-only stub checks the same
   address ranges and cancellation before returning reference fallback. */
#pragma once
#include "tensor_projection.h"
#include <stdint.h>
#include <stdio.h>

static int projection_arguments(const void *w,int half,int immutable,const float *x,float *y,
                                int rows,int in,int out,int packed,GpuOpCancel cancel,void *ctx,
                                char *err,int errn) {
    size_t wb,yb_total;
    if (!x || !w || !y || (half!=0 && half!=1) || (packed!=0 && packed!=1) ||
        (immutable!=0 && immutable!=1) || (packed && !half) ||
        projection_f32_bytes(rows,in,out,&wb,&yb_total)!=PROJECTION_OK)
        { if (err && errn>0) snprintf(err,(size_t)errn,"invalid projection operands"); return -1; }
    Projection view;
    if (half) wb/=2;
    if (projection_bind(&view,w,wb,half,x,y,rows,in,out)!=PROJECTION_OK)
        { if (err && errn>0) snprintf(err,(size_t)errn,"misaligned or overlapping projection storage"); return -1; }
    if (cancel && cancel(ctx)) { if (err && errn>0) snprintf(err,(size_t)errn,"projection cancelled"); return -1; }
    return 0;
}
