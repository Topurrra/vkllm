#pragma once
#include <stddef.h>
#include "vk_alloc.h"

/* Same-size padded cross-correlation with ceil(input / stride) output extents.
   Activations are dense [time,height,width,channels], weights [out,in,t,y,x].
   Time defaults to edge replication and space uses zero extension. Input and
   output must be disjoint. With add set the destination supplies the residual. */
typedef struct {
    int frames, height, width, in_channels, out_channels;
    int kernel, stride, pad_front, pad_top, pad_left;
    int out_frames, out_height, out_width, add;
    /* Optional causal mode. Borrow history ordered oldest to newest. Missing
       planes before the beginning of the sequence read as zero. */
    int zero_time, history_frames;
    const float *history;
    VkWorkBudget *host_work; /* optional budget for rollback scratch */
} Conv3D;

static inline const float *conv3d_plane(const Conv3D *d, const float *src, int t) {
    size_t plane = (size_t)d->height*d->width*d->in_channels;
    if (d->zero_time) {
        if (t < 0) {
            if (!d->history || t < -d->history_frames) return NULL;
            return d->history + (size_t)(t+d->history_frames)*plane;
        }
        if (t >= d->frames) return NULL;
    }
    return src + (size_t)(t<0 ? 0 : t>=d->frames ? d->frames-1 : t)*plane;
}
