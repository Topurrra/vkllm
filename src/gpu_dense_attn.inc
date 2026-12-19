/* Included by gpu_vk.c. The causal decoder shaders use packed KV caches and
   position-dependent masks. Here each group is an independent, bidirectional
   sequence with contiguous F32 K/V and possibly a different query length. */
typedef struct {
    Addr q, k, v, out;
    int32_t queries, keys, heads, dim;
} PcDenseAttention;

/* Check a component of the final query in each end head with an independent
   double-precision online softmax. This samples the final group's K/V offset
   as well as an interior value channel. Temporary storage is constant. */
static int dense_attention_check(const float *attention, const float *projected,
                                 const float *q, const float *k, const float *v,
                                 int keys, int heads, int dim, const void *weight, int half) {
    int width = heads * dim;
    for (int sample = 0; sample < 2; ++sample) {
        int off = sample ? width - dim : 0;
        int channel = sample ? dim - 1 : dim / 2;
        double peak = -INFINITY, sum = 0.0, den = 0.0;
        for (int j = 0; j < keys; ++j) {
            size_t base = (size_t)j * width + off;
            double score = 0.0;
            for (int d = 0; d < dim; ++d) score += (double)q[off+d] * k[base+d];
            score /= sqrt((double)dim);
            double next = fmax(peak, score);
            double prior = exp(peak-next), prob = exp(score-next);
            sum = sum * prior + prob * v[base+channel];
            den = den * prior + prob;
            peak = next;
        }
        double ref = sum / den;
        double got = attention[off+channel];
        if (!isfinite(ref) || !isfinite(got) || fabs(ref-got) > 0.002 * (1.0+fabs(ref))) return -1;

        int out = sample ? width - 1 : width / 2;
        ref = 0.0;
        for (int d = 0; d < width; ++d) {
            size_t i = (size_t)out * width + d;
            float w = half ? f16_to_f32(((const uint16_t *)weight)[i]) : ((const float *)weight)[i];
            ref += (double)attention[d] * w;
        }
        got = projected[out];
        if (!isfinite(ref) || !isfinite(got) || fabs(ref-got) > 0.002 * (1.0+fabs(ref))) return -1;
    }
    return 0;
}

int gpu_attention_project(Gpu *g, float *dst, const float *q, const float *k, const float *v,
                          int groups, int queries, int keys, int heads, int dim,
                          const void *weight, int weight_half, const float *bias,
                          int (*cancel)(void *), void *cancel_ctx, char *err, int errn) {
    if (!g || !q || !k || !v || !dst || !weight || groups < 1 || queries < 1 ||
        keys < 1 || heads < 1 || dim < 1 || (weight_half != 0 && weight_half != 1))
        return op_error(err, errn, -1, "invalid dense attention arguments");
    if (dim > 128 || dim % 4 || heads > INT32_MAX / dim)
        return op_error(err, errn, 1, "unsupported dense attention head layout");
    if (cancel && cancel(cancel_ctx)) return op_error(err,errn,-1,"attention cancelled");
    int width = heads * dim;
    const VkPhysicalDeviceLimits *lim = &g->props.limits;
    if (width > INT32_MAX / width || queries > INT32_MAX / groups / width ||
        keys > INT32_MAX / groups / width || (uint32_t)heads > lim->maxComputeWorkGroupCount[0] ||
        (uint32_t)((width+7)/8) > lim->maxComputeWorkGroupCount[0])
        return op_error(err, errn, 1, "dense attention exceeds device dimensions");

    VkDeviceSize row_bytes = (VkDeviceSize)width * sizeof(float);
    VkDeviceSize qb = row_bytes * groups * queries, kb = row_bytes * groups * keys;
    /* Bound both the attention and projection work between cancellation polls. */
    uint64_t row_cost = (2ull*keys + width) * width;
    uint64_t tile_limit = (256ull << 20) / row_cost;
    if (!tile_limit) return op_error(err, errn, 1, "dense attention row exceeds tile limit");
    int tile = tile_limit < 64 ? (int)tile_limit : 64;
    if (tile > queries) tile = queries;
    VkDeviceSize inputs = qb + 2*kb, output = inputs + row_bytes * tile;
    if (output + qb > SIZE_MAX)
        return op_error(err, errn, 1, "dense attention exceeds host address space");
    int rc = op_prepare(g, PL_DENSE_ATTN, output+qb, weight, (size_t)width*width,
                        weight_half, 1, cancel,cancel_ctx,err,errn);
    if (rc) return rc;
    uint8_t *host = g->op_io.map;
    Addr work = op_work(g)->addr;
    memcpy(host, q, (size_t)qb);
    memcpy(host+qb, k, (size_t)kb);
    memcpy(host+qb+kb, v, (size_t)kb);
    for (int group_id = 0; group_id < groups; ++group_id) {
        VkDeviceSize kv = (VkDeviceSize)group_id * keys * row_bytes;
        for (int first = 0; first < queries;) {
            if (cancel && cancel(cancel_ctx))
                return op_error(err, errn, -1, "dense attention cancelled");
            int n = queries-first < tile ? queries-first : tile;
            VkDeviceSize row = ((VkDeviceSize)group_id * queries + first) * row_bytes;
            VkDeviceSize scratch = output - row_bytes*n;
            if (op_begin(g, row ? 0 : inputs, err, errn)) return -1;
            PcDenseAttention pc = {work+row, work+qb+kv, work+qb+kb+kv, work+scratch,
                                   n, keys, heads, dim};
            dispatch(g, PL_DENSE_ATTN, &pc, sizeof pc, (uint32_t)heads, (uint32_t)((n+3)/4));
            op_mm(g, work+scratch, work+output+row, n, width, width);
            first += n;
            int last = first == queries && group_id == groups-1;
            if (op_end(g, last ? output-row_bytes : 0, last ? qb+row_bytes : 0, err, errn))
                return -1;
        }
    }
    float *result = (float *)(host+output);
    size_t last_query = (size_t)(groups*queries-1) * width;
    size_t last_keys = (size_t)(groups-1) * keys * width;
    if (dense_attention_check(result-width, result+last_query, q+last_query, k+last_keys,
                              v+last_keys, keys, heads, dim, weight, weight_half))
        return op_error(err, errn, -1, "dense attention or projection accuracy check failed");
    for (int row = 0; row < groups*queries; ++row) {
        float *y = result + (size_t)row * width;
        for (int c = 0; c < width; ++c) {
            if (bias) y[c] += bias[c];
            if (!isfinite(y[c]))
                return op_error(err, errn, -1, "dense attention projection returned nonfinite output");
        }
    }
    /* dst may alias q. Only commit after every check, so fallback can replay. */
    if (cancel && cancel(cancel_ctx)) return op_error(err,errn,-1,"attention cancelled");
    memcpy(dst, result, (size_t)qb);
    ++g->evidence.attention_projections;
    return 0;
}
