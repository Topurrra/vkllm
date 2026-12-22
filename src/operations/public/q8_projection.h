#pragma once
#include <stdint.h>

/* Capabilities describe the available implementations, independent of model,
   OS and device names. Keep the established route for unsupported geometry. */
typedef enum { Q8_BASE, Q8_COOPERATIVE, Q8_MATRIX } Q8Projection;
typedef struct {
    int lanes, group_threads, shared_bytes;
    int cooperative, matrix, min_rows;
} Q8ProjectionCaps;

static inline Q8Projection q8_projection_route(Q8ProjectionCaps c,int tokens,
                                               int rows,int cols,int paired) {
    if (cols<256 || cols%64 || rows<=0 || tokens<1) return Q8_BASE;
    if (tokens==1 && paired!=1 && c.cooperative && c.lanes==32 &&
        c.group_threads>=32 && rows>=c.min_rows && rows%4==0) return Q8_COOPERATIVE;
    if (tokens>=8 && !paired && c.matrix && c.group_threads>=64 &&
        c.shared_bytes>=576 && rows>=8) return Q8_MATRIX;
    return Q8_BASE;
}

/* A bounded 16x16 output tile uses three 16x32 float planes. Only
   independent or fused SwiGLU outputs fit this operation contract. */
static inline int q8_prompt_tile_supported(Q8ProjectionCaps c,int tokens,
                                           int rows,int cols,int paired) {
    return c.lanes==32 && c.group_threads>=128 && c.shared_bytes>=6144 &&
        tokens>=8 && rows>=16 && cols>=256 && cols%64==0 && (paired==0 || paired==2);
}

/* Contractions such as dense MLP down projections expose fewer independent
   rows. Require full stripes and a complete pair of SIMD groups. */
static inline int q8_long_contraction(int rows,int cols) {
    return rows>=64 && rows%4==0 && cols>=2048 && cols%256==0 && rows<=cols/2;
}

/* Native FP32-input vector loads, shared by single, paired and terminal
   projections. Four rows per SIMD group and two groups per dispatch tile. */
static inline int q8_aligned_vector_tile(int rows,int cols,uint64_t offset,uint64_t stride) {
    return rows>=8 && !(rows%8) && cols>=256 && !(cols%256) && !((offset|stride)&7);
}

/* Independent projections with a shared input and identical native row layout.
   The caller validates storage, nonoverlapping destinations and device limits. */
static inline int q8_batch_member(int rows,int cols,uint64_t offset,uint64_t stride,
                                  int input_cols,uint64_t input_stride) {
    return cols==input_cols && stride==input_stride &&
        q8_aligned_vector_tile(rows,cols,offset,stride) &&
        (uint64_t)rows*stride<=UINT32_MAX;
}

/* A paired stripe reads two complete 256-column chunks per iteration. */
static inline int q8_paired_stripes(int rows,int cols,uint64_t offset,uint64_t stride) {
    return q8_long_contraction(rows,cols) && cols%512==0 &&
        q8_batch_member(rows,cols,offset,stride,cols,stride);
}

/* Reuse one weight tile across two token panels only when the wider
   dispatch removes a partial tile. Each thread stages four inputs. */
static inline int q8_double_panel(int tokens,int threads,int shared_bytes) {
    return tokens>=17 && tokens%32>=17 && threads>=256 && shared_bytes>=8192;
}

/* One complete set of 32 native scales per SIMD group, no padded reads. */
static inline int q8_scale_panel(int rows,int cols,uint64_t offset,uint64_t stride) {
    return cols%1024==0 && q8_batch_member(rows,cols,offset,stride,cols,stride);
}
