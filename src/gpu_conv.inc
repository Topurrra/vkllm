/* Included by gpu_vk.c. Buffer addresses followed by 32-bit scalar fields
   match the conv3d push-constant block. */
typedef struct {
    Addr input, weight, bias, output;
    int height, width, channels, outputs, kernel, stride, pad_top, pad_left;
    int time_origin, input_planes, output_width, first_pixel, pixel_count, add;
} PcConv3D;

static int conv_edge(int index, int length)
{
    return index < 0 ? 0 : index >= length ? length - 1 : index;
}

/* Independent scalar evaluation in original volume/weight coordinates. Check
   the edge and interior of each tile against the original host operands. */
static int conv_sample(const Conv3D *d, const float *src, const void *weight, int half,
                       const float *bias, const float *residual, int t, int pixel, int oc,
                       float got)
{
    const int k = d->kernel, y = pixel / d->out_width, x = pixel % d->out_width;
    double sum = bias ? bias[oc] : 0.0;
    if (d->add) sum += residual[(size_t)pixel*d->out_channels + oc];
    double magnitude = fabs(sum);
    for (int c = 0; c < d->in_channels; ++c) {
        size_t wi = ((size_t)oc*d->in_channels+c)*k*k*k;
        for (int kt = 0; kt < k; ++kt) {
            const float *plane = conv3d_plane(d,src,t*d->stride - d->pad_front + kt);
            for (int ky = 0; ky < k; ++ky) {
                int iy = y*d->stride - d->pad_top + ky;
                for (int kx = 0; kx < k; ++kx, ++wi) {
                    int ix = x*d->stride - d->pad_left + kx;
                    if (!plane || iy < 0 || iy >= d->height || ix < 0 || ix >= d->width) continue;
                    size_t idx = ((size_t)iy*d->width+ix)*d->in_channels+c;
                    float coeff = half ? f16_to_f32(((const uint16_t *)weight)[wi])
                                       : ((const float *)weight)[wi];
                    double term = (double)plane[idx]*coeff;
                    sum += term;
                    magnitude += fabs(term);
                }
            }
        }
    }
    return isfinite(got) && isfinite(sum) &&
           fabs(got - sum) <= 2e-4 + 3e-4*fabs(sum) + 4e-6*magnitude;
}

int gpu_conv3d(Gpu *g, float *dst, const float *src, const void *weight, int weight_half,
               const float *bias, const Conv3D *d, int (*cancel)(void *), void *cancel_ctx,
               char *err, int errn)
{
    if (!d || !src || !dst || dst == src || !weight || (weight_half != 0 && weight_half != 1) ||
        d->frames <= 0 || d->height <= 0 || d->width <= 0 || d->in_channels <= 0 ||
        d->out_channels <= 0 || d->kernel <= 0 || d->stride <= 0 ||
        d->history_frames < 0 || d->history_frames > d->pad_front ||
        (d->history_frames && (!d->history || !d->zero_time)) ||
        d->pad_front < 0 || d->pad_front >= d->kernel ||
        d->pad_top < 0 || d->pad_top >= d->kernel || d->pad_left < 0 || d->pad_left >= d->kernel ||
        d->out_frames != (d->frames-1)/d->stride+1 || d->out_height != (d->height-1)/d->stride+1 ||
        d->out_width != (d->width-1)/d->stride+1 || (d->add != 0 && d->add != 1)) {
        if (err && errn > 0) snprintf(err, errn, "invalid convolution shape or storage");
        return -1;
    }
    if (gpu_failed(g)) return op_error(err,errn,-1,"failed convolution context");
    if (!g || !g->op_private || g->nl_rows || !g->pipe[PL_CONV3D] ||
        (d->kernel != 1 && d->kernel != 3) || d->frames > 32768 || d->width > 32768 ||
        d->height > 32768 || d->stride > 32768 || d->in_channels > 4096 || d->out_channels > 4096)
        return 1;

    const uint64_t in_plane = (uint64_t)d->width*d->height*d->in_channels;
    const uint64_t pixels = (uint64_t)d->out_width*d->out_height;
    const uint64_t out_plane = pixels*d->out_channels;
    const int k3 = d->kernel*d->kernel*d->kernel;
    const uint64_t weights = (uint64_t)d->out_channels*d->in_channels*k3;
    if (in_plane*d->frames > (128u<<20) || out_plane*d->out_frames > (128u<<20) ||
        weights > (64u<<20))
        return 1;
    if (cancel && cancel(cancel_ctx)) return op_error(err,errn,-1,"convolution cancelled");

    int max_planes = !d->zero_time && d->frames < d->kernel ? d->frames : d->kernel;
    /* Put only initialized operands before the upload cutoff. The residual
       doubles as the output on the device. All F32 addresses need alignment 4. */
    const VkDeviceSize bias_bytes = (VkDeviceSize)d->out_channels*sizeof(float);
    const VkDeviceSize plane_bytes = out_plane*sizeof(float);
    const VkDeviceSize slab_bytes = in_plane*max_planes*sizeof(float);
    const VkDeviceSize input_offset = bias_bytes + (d->add ? plane_bytes : 0);
    const VkDeviceSize output_offset = bias_bytes + (d->add ? 0 : slab_bytes);
    const VkDeviceSize io_size = bias_bytes + slab_bytes + plane_bytes;
    const VkPhysicalDeviceLimits *lim = &g->props.limits;
    const int groups_x = (d->out_channels+15)/16;
    const uint64_t tile_macs = (uint64_t)16 * (groups_x*16) * ((d->in_channels+15)/16*16) * k3;
    uint64_t groups_y = (UINT64_C(1)<<30)/tile_macs;
    if (groups_y > lim->maxComputeWorkGroupCount[1]) groups_y = lim->maxComputeWorkGroupCount[1];
    if (groups_y > (pixels+15)/16) groups_y = (pixels+15)/16;
    if (!groups_y || lim->maxComputeWorkGroupSize[0] < 8 || lim->maxComputeWorkGroupSize[1] < 8 ||
        lim->maxComputeWorkGroupInvocations < 64 || lim->maxComputeSharedMemorySize < 2048 ||
        (uint32_t)groups_x > lim->maxComputeWorkGroupCount[0])
        return 1;
    const int tile = (int)(groups_y*16);
    int rc = op_prepare(g, PL_CONV3D, io_size, weight, (size_t)weights, weight_half, 1, cancel,cancel_ctx,err,errn);
    if (rc) return rc;
    /* Stage the result separately only when retrying on CPU needs the entire
       original residual. All allocation and capability failures precede dispatch. */
    size_t dst_bytes = (size_t)(out_plane*d->out_frames)*sizeof(float);
    VkWorkBudget local = {0};
    float *result = d->add ? vk_work_resize(d->host_work ? d->host_work : &local, NULL, dst_bytes) : dst;
    if (!result) return 1;
    Buf *work = op_work(g);
    PcConv3D p = {work->addr+input_offset, g->op_weights.addr, work->addr, work->addr+output_offset,
                  d->height, d->width, d->in_channels, d->out_channels, d->kernel, d->stride,
                  d->pad_top, d->pad_left, 0, 0, d->out_width, 0, 0, d->add};
    uint8_t *host = g->op_io.map;
    if (bias) memcpy(host, bias, (size_t)bias_bytes);
    else memset(host, 0, (size_t)bias_bytes);
    for (int t = 0; t < d->out_frames; ++t) {
        int t0 = t*d->stride - d->pad_front;
        int start = conv_edge(t0, d->frames);
        int end = conv_edge(t0+d->kernel-1, d->frames);
        p.input_planes = d->zero_time ? d->kernel : end-start+1;
        p.time_origin = d->zero_time ? 0 : t0-start;
        const size_t slab_used = (size_t)in_plane*p.input_planes*sizeof(float);
        if (d->zero_time) {
            /* Present an ordinary full slab to the existing shader. History
               stays host-owned until the whole operation has succeeded. */
            const size_t bytes = (size_t)in_plane*sizeof(float);
            for (int k=0; k<d->kernel; ++k) {
                const float *plane=conv3d_plane(d,src,t0+k);
                if (plane) memcpy(host+input_offset+k*bytes,plane,bytes);
                else memset(host+input_offset+k*bytes,0,bytes);
            }
        } else memcpy(host+input_offset, src+(size_t)start*in_plane, slab_used);
        const float *previous = dst+(size_t)t*out_plane;
        if (d->add) memcpy(host+output_offset, previous, (size_t)out_plane*sizeof(float));
        for (int first = 0; first < (int)pixels; first += tile) {
            if (cancel && cancel(cancel_ctx)) {
                if (err && errn > 0) snprintf(err, errn, "convolution cancelled");
                rc = -1;
                goto done;
            }
            p.first_pixel = first;
            p.pixel_count = (int)pixels-first < tile ? (int)pixels-first : tile;
            VkDeviceSize upload = first ? 0 : input_offset + slab_used;
            VkDeviceSize offset = output_offset+(VkDeviceSize)first*d->out_channels*sizeof(float);
            size_t n = (size_t)p.pixel_count*d->out_channels;
            rc = op_begin(g, upload, err, errn);
            if (rc) goto done;
            dispatch(g, PL_CONV3D, &p, sizeof p, groups_x, (p.pixel_count+15)/16);
            rc = op_end(g, offset, n*sizeof(float), err, errn);
            if (rc) goto done;
            const float *got = (const float *)(host+offset);
            for (size_t j = 0; j < n; ++j) {
                if (!isfinite(got[j])) {
                    if (err && errn > 0) snprintf(err, errn, "convolution produced a nonfinite output");
                    rc = -1;
                    goto done;
                }
            }
            for (int i = 0; i < 3; ++i) {
                int row = i*(p.pixel_count-1)/2;
                int channel = i*(d->out_channels-1)/2;
                if (!conv_sample(d, src, weight, weight_half, bias, previous, t, first+row, channel,
                                 got[(size_t)row*d->out_channels+channel])) {
                    if (err && errn > 0) snprintf(err, errn, "convolution mismatch at frame %d pixel %d channel %d",
                                                  t, first+row, channel);
                    rc = -1;
                    goto done;
                }
            }
            memcpy(result+(size_t)t*out_plane+(size_t)first*d->out_channels, got, n*sizeof(float));
        }
    }
    if (cancel && cancel(cancel_ctx)) rc=op_error(err,errn,-1,"convolution cancelled");
    else if (d->add) memcpy(dst, result, dst_bytes);
done:
    if (d->add) vk_work_free(result);
    if (!rc) ++g->evidence.convolutions;
    return rc;
}
