/* Shared CPU/GPU roofline LUT execution plan & activation-LUT interface (Phase L0-L5). */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/lut_layout.h"

enum { LUT_MAX_KERNEL_T = 4 };

typedef struct LutPlan {
    int      mode;                 /* LutMode: OFF / AUTO / ON */
    int      prec;                 /* LutPrecision: INT16 / FP32 */
    int      cpu_isa;              /* LutIsaTag */
    int      cpu_has_vnni;         /* 1 on AVX-VNNI / AVX512-VNNI / ARM SDOT */
    int      vk_flute_enabled;     /* 1 when Vulkan PL_LUT_GEMV is available */
    int      vk_has_dp4a;          /* 1 when Vulkan INT8 DP4A is available */
    int      vk_has_coop;          /* 1 when VK_KHR_cooperative_matrix is available */
    int      vk_uma;               /* 1 on shared-memory iGPU */
    int      vk_igpu_lut_gemm;     /* 1 when opt-in VKLLM_VK_LUT_GEMM=1 SLM mode is requested */
    int      vk_coop_min;          /* minimum T for cooperative matrix prefill (default 16) */
    int      max_cpu_batch_t;      /* CPU activation-LUT batch crossover (default 4 on AVX2, 8 on AVX-512) */
    int      max_vk_batch_t;       /* Vulkan FLUTE batch crossover (default 8) */
    double   cpu_bw_gbs;           /* effective host DRAM bandwidth (GB/s) */
    double   vk_bw_gbs;            /* effective GPU memory bandwidth (GB/s) */
    size_t   scratch_budget_bytes; /* RM_SCRATCH budget cap for hoisted LUTs (0 = default) */
} LutPlan;

/* Initialize a roofline LutPlan from host ISA and observed/estimated bandwidths. */
void   lut_plan_init_host(int mode, int prec, int vk_has_flute, int vk_has_dp4a, int vk_has_coop,
                          int vk_uma, int vk_igpu_gemm, int vk_coop_min,
                          double cpu_bw_gbs, double vk_bw_gbs, size_t scratch_budget, LutPlan *out);

/* Analytical roofline execution time estimate (nanoseconds) for CPU baseline vs LUT kernel. */
double lut_roofline_cpu_cost_ns(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                                int nt, int reuse_rows, int use_lut);

/* Roofline-calibrated CPU LUT routing (returns 0=baseline, 1=activation LUT, 2=ARM64 codebook LUT).
   Applies 5% hysteresis (t_lut < 0.95 * t_baseline) and scratch budget checks under LUT_MODE_AUTO. */
int    lut_plan_should_use_cpu(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                               int nt, int reuse_rows, int sensitive);

/* Roofline-calibrated Vulkan FLUTE routing (returns 1 when PL_LUT_GEMV should handle the projection).
   Always preserves mm_coopw/mm_coop for T >= vk_coop_min and uniform WT_Q4/WT_Q8 on mm_dp4a/mm32. */
int    lut_plan_should_use_vk(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                              int nt, int is_expert);

typedef struct {
    uint8_t *lo;      /* [nt][nb * G][16] unsigned low bytes (LUT_PREC_INT16) */
    int8_t  *hi;      /* [nt][nb * G][16] signed high bytes (LUT_PREC_INT16) */
    float   *f32;     /* [nt][nb * G][16] exact FP32 subset sums (LUT_PREC_FP32) */
    float   *scale;   /* [nt][nb] per-block LUT scale (A_b/4095 for BP4; A_b/2047 for TL1/TL2) */
    float   *bsum;    /* [nt][nb] per-block exact activation sum sum_{j=0..31} x_j */
    int      cols;    /* logical column count */
    int      nb;      /* ceil(cols / 32) */
    int      nt;      /* token count (1..4) */
    int      prec;    /* LutPrecision */
    int      act_kind;/* LutActKind (LUT_ACT_BP4 / LUT_ACT_TL1 / LUT_ACT_TL2) */
} LutActTable;

/* Resolve effective LutMode / LutPrecision honoring VKLLM_LUT and VKLLM_LUT_PREC env overrides. */
int         lut_resolve_mode(int cli_mode);
int         lut_resolve_prec(int cli_prec);
const char *lut_mode_name(int mode);
const char *lut_isa_name(void);

/* Extended CPU LUT router supporting G3 sensitive projections (hyper-connections, Gemma 4 FP32 mode)
   and arbitrary-T 4-token chunking when mode == LUT_MODE_ON, sensitive != 0, or on ARM64 NEON. */
int lut_cpu_route_ex(int mode, int prec, int wire_type, int cols, int nt, int sensitive);

/* Returns CPU LUT routing kind for (mode, wire_type, cols, nt):
   - 1 when an activation LutActTable (`xf`) is required;
   - 2 on ARM64 for weight-codebook LUT types (WT_IQ4NL, WT_KF4) that consume (xq, xd) directly;
   - 0 when baseline kernel should run. */
int lut_cpu_route(int mode, int wire_type, int cols, int nt);

/* Bind a LutActTable over caller-provided scratch buffer of at least
   lut_act_scratch_bytes_ex(cols, nt, prec, act_kind). */
int lut_act_init_ex(LutActTable *dst, void *scratch, size_t scratch_cap,
                    int cols, int nt, int prec, int act_kind);

/* Bind a BP4 LutActTable over caller-provided scratch buffer of at least lut_act_scratch_bytes(cols, nt, prec). */
int lut_act_init(LutActTable *dst, void *scratch, size_t scratch_cap, int cols, int nt, int prec);

/* Zero-copy contiguous token sub-slice [t0, t0 + sub_nt) over an already-built LutActTable. */
static inline LutActTable lut_act_slice(const LutActTable *src, int t0, int sub_nt) {
    LutActTable s = *src;
    size_t blk_off = (size_t)t0 * (size_t)src->nb;
    size_t grp_stride = lut_act_groups_per_block(src->act_kind) * 16u;
    if (s.lo)    s.lo    += blk_off * grp_stride;
    if (s.hi)    s.hi    += blk_off * grp_stride;
    if (s.f32)   s.f32   += blk_off * grp_stride;
    if (s.scale) s.scale += blk_off;
    if (s.bsum)  s.bsum  += blk_off;
    s.nt = sub_nt;
    return s;
}

/* Assemble a [sub_nt]-row LutActTable over [scratch] by copying pre-built rows tok_ids[0..sub_nt-1]
   from [src] (avoids float gather + subset-sum rebuild for multi-token MoE experts). Returns 0 on success. */
int lut_act_gather_rows(LutActTable *dst, void *scratch, size_t scratch_cap,
                        const LutActTable *src, const int *tok_ids, int sub_nt);

/* Build activation LUTs for [act_kind] (LUT_ACT_BP4, LUT_ACT_TL1, or LUT_ACT_TL2). */
void lut_act_build_cpu_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst);

/* Build centered {-1, +1} g=4 subset-sum tables for [nt] activation rows (x_t at x + t * x_stride). */
void lut_act_build_cpu(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst);

/* Portable C23 reference for single weight row (WT_Q2A, WT_Q3, WT_Q4, WT_Q8) against a built BP4 LutActTable. */
void lut_dot_asym_ref(const uint8_t *row, int wire_type, int cols, const LutActTable *act, float *res);

/* Portable C23 reference for single WT_TQ2 row against a built TL1 or TL2 LutActTable. */
void lut_dot_tq2_ref(const uint8_t *row, int cols, const LutActTable *act, float *res);

/* Portable C23 reference for compiled .vklut BP4 tiles (tile_rows 4 or 16), with W0 fallback on tails. */
void lut_dot_bp4_tile_ref(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                          const LutActTable *act, float *out, int out_stride);

/* Portable C23 reference for compiled .vklut TL1/TL2 ternary tiles (tile_rows 4 or 16), with W0 fallback on tails. */
void lut_dot_tl_tile_ref(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                         const LutActTable *act, float *out, int out_stride);

/* Evaluate rows [r0, r0 + nrows) using optional compiled .vklut view [compiled] (may be NULL). */
void lut_dot_rows_compiled_cpu(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const int8_t *xq, const float *xd, int x_cols,
                               const LutActTable *act, float *out, int out_stride);

/* Backwards-compatible L0 wrapper (compiled == NULL). */
void lut_dot_rows_cpu(const QMat *W0, int64_t r0, int nrows,
                      const int8_t *xq, const float *xd, int x_cols,
                      const LutActTable *act, float *out, int out_stride);
