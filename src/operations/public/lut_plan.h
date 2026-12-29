/* Shared CPU activation-LUT & codebook-LUT execution interface (Phase L0-L1). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/lut_layout.h"

typedef struct {
    uint8_t *lo;    /* [nt][nb * 8][16] unsigned low bytes (LUT_PREC_INT16) */
    int8_t  *hi;    /* [nt][nb * 8][16] signed high bytes in [-16, +15] (LUT_PREC_INT16) */
    float   *f32;   /* [nt][nb * 8][16] exact FP32 subset sums (LUT_PREC_FP32) */
    float   *scale; /* [nt][nb] per-block LUT scale s_b = A_b / 4095.0f */
    float   *bsum;  /* [nt][nb] per-block exact activation sum sum_{j=0..31} x_j */
    int      cols;  /* logical column count */
    int      nb;    /* ceil(cols / 32) */
    int      nt;    /* token count (1..4) */
    int      prec;  /* LutPrecision */
} LutActTable;

/* Resolve effective LutMode / LutPrecision honoring VKLLM_LUT and VKLLM_LUT_PREC env overrides. */
int         lut_resolve_mode(int cli_mode);
int         lut_resolve_prec(int cli_prec);
const char *lut_mode_name(int mode);
const char *lut_isa_name(void);

/* Returns CPU LUT routing kind for (mode, wire_type, cols, nt):
   - 1 when an activation LutActTable (`xf`) is required;
   - 2 on ARM64 for weight-codebook LUT types (WT_IQ4NL, WT_KF4) that consume (xq, xd) directly;
   - 0 when baseline kernel should run. */
int lut_cpu_route(int mode, int wire_type, int cols, int nt);

/* Bind a LutActTable over caller-provided scratch buffer of at least lut_act_scratch_bytes(cols, nt, prec). */
int lut_act_init(LutActTable *dst, void *scratch, size_t scratch_cap, int cols, int nt, int prec);

/* Build centered {-1, +1} g=4 subset-sum tables for [nt] activation rows (x_t at x + t * x_stride). */
void lut_act_build_cpu(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst);

/* Portable C23 reference for single weight row (WT_Q2A, WT_Q3, WT_Q4) against a built LutActTable. */
void lut_dot_asym_ref(const uint8_t *row, int wire_type, int cols, const LutActTable *act, float *res);

/* Portable C23 reference for compiled .vklut BP4 tiles (tile_rows 4 or 16), with W0 fallback on tails. */
void lut_dot_bp4_tile_ref(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                          const LutActTable *act, float *out, int out_stride);

/* Evaluate rows [r0, r0 + nrows) using optional compiled .vklut view [compiled] (may be NULL). */
void lut_dot_rows_compiled_cpu(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const int8_t *xq, const float *xd, int x_cols,
                               const LutActTable *act, float *out, int out_stride);

/* Backwards-compatible L0 wrapper (compiled == NULL). */
void lut_dot_rows_cpu(const QMat *W0, int64_t r0, int nrows,
                      const int8_t *xq, const float *xd, int x_cols,
                      const LutActTable *act, float *out, int out_stride);
