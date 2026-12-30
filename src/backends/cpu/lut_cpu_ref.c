/* Portable C23 reference LUT activation builder, router, and row dot kernels (Phase L0). */
#include "backends/cpu/lut_cpu_internal.h"
#include "core/public/weight_layout.h"
#include "operations/public/cpu_caps.h"
#include "operations/public/quant_math.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int lut_streq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return 0;
    }
    return *a == '\0' && *b == '\0';
}

int lut_resolve_mode(int cli_mode) {
    const char *env = getenv("VKLLM_LUT");
    if (env && env[0] != '\0') {
        if (lut_streq_ci(env, "0") || lut_streq_ci(env, "off"))  return LUT_MODE_OFF;
        if (lut_streq_ci(env, "1") || lut_streq_ci(env, "on"))   return LUT_MODE_ON;
        if (lut_streq_ci(env, "2") || lut_streq_ci(env, "auto")) return LUT_MODE_AUTO;
    }
    if (cli_mode < LUT_MODE_OFF) return LUT_MODE_OFF;
    if (cli_mode > LUT_MODE_ON)  return LUT_MODE_ON;
    return cli_mode;
}

int lut_resolve_prec(int cli_prec) {
    const char *env = getenv("VKLLM_LUT_PREC");
    if (env && env[0] != '\0') {
        if (lut_streq_ci(env, "32") || lut_streq_ci(env, "fp32"))  return LUT_PREC_FP32;
        if (lut_streq_ci(env, "16") || lut_streq_ci(env, "int16")) return LUT_PREC_INT16;
    }
    return (cli_prec == LUT_PREC_FP32 || cli_prec == 32) ? LUT_PREC_FP32 : LUT_PREC_INT16;
}

const char *lut_mode_name(int mode) {
    switch (mode) {
    case LUT_MODE_OFF:  return "off";
    case LUT_MODE_AUTO: return "auto";
    case LUT_MODE_ON:   return "on";
    default:            return "off";
    }
}

const char *lut_isa_name(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    return "AVX2 vpshufb";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "ARM64 NEON vqtbl1q";
#else
    return "C23 reference";
#endif
}

int lut_cpu_route_ex(int mode, int prec, int wire_type, int cols, int nt, int sensitive) {
    (void)prec;
    if (mode == LUT_MODE_OFF || nt < 1 || cols <= 0) return 0;

    if (wire_type == WT_TQ2 && (cols % QBLOCK) == 0) {
        if (mode == LUT_MODE_ON || sensitive != 0 || nt < 8) return 1;
        return 0; /* nt >= 8 under LUT_MODE_AUTO -> I2_S VNNI/SDOT prefill */
    }

    int allow_any_t = (mode == LUT_MODE_ON) || (sensitive != 0);
#if defined(__aarch64__) || defined(_M_ARM64)
    allow_any_t = 1; /* ARM64 baseline lacks SIMD for Q2A/Q3/IQ4NL/KF4 at all T */
#endif
    if (!allow_any_t && nt > LUT_MAX_KERNEL_T) return 0;

    if ((wire_type == WT_Q2A || wire_type == WT_Q3) && cols >= 256 && (cols % 256) == 0) return 1;

    if (mode == LUT_MODE_ON || sensitive != 0) {
        if ((wire_type == WT_Q4 || wire_type == WT_Q8) && (cols % QBLOCK) == 0) return 1;
        if ((wire_type == WT_RP_Q4 || wire_type == WT_RP_Q8) && cols >= 256 && (cols % 256) == 0) return 1;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    if ((wire_type == WT_IQ4NL || wire_type == WT_KF4) && (cols % QBLOCK) == 0) return 2;
#endif
    return 0;
}

int lut_cpu_route(int mode, int wire_type, int cols, int nt) {
    return lut_cpu_route_ex(mode, LUT_PREC_INT16, wire_type, cols, nt, 0);
}

void lut_plan_init_host(int mode, int prec, int vk_has_flute, int vk_has_dp4a, int vk_has_coop,
                        int vk_uma, int vk_igpu_gemm, int vk_coop_min,
                        double cpu_bw_gbs, double vk_bw_gbs, size_t scratch_budget, LutPlan *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->mode = lut_resolve_mode(mode);
    out->prec = lut_resolve_prec(prec);

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512BW__)
    out->cpu_isa = LUT_ISA_X86_AVX512;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    out->cpu_isa = LUT_ISA_X86_AVX2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    out->cpu_isa = LUT_ISA_ARM_NEON;
#else
    out->cpu_isa = LUT_ISA_REF;
#endif

    const char *kisa = kernels_isa();
    if (kisa && (strstr(kisa, "VNNI") != NULL || strstr(kisa, "dotprod") != NULL || strstr(kisa, "SDOT") != NULL)) {
        out->cpu_has_vnni = 1;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
#ifdef __ARM_FEATURE_DOTPROD
    out->cpu_has_vnni = 1;
#endif
#endif

    out->vk_flute_enabled     = vk_has_flute ? 1 : 0;
    out->vk_has_dp4a          = vk_has_dp4a ? 1 : 0;
    out->vk_has_coop          = vk_has_coop ? 1 : 0;
    out->vk_uma               = vk_uma ? 1 : 0;
    out->vk_igpu_lut_gemm     = vk_igpu_gemm ? 1 : 0;
    out->vk_coop_min          = vk_coop_min > 0 ? vk_coop_min : 16;
    out->max_cpu_batch_t      = (out->cpu_isa == LUT_ISA_X86_AVX512) ? 8 : 4;
    out->max_vk_batch_t       = 8;
    out->cpu_bw_gbs           = (cpu_bw_gbs > 1.0) ? cpu_bw_gbs : 75.0;
    out->vk_bw_gbs            = (vk_bw_gbs > 1.0) ? vk_bw_gbs : (vk_uma ? out->cpu_bw_gbs : 256.0);
    out->scratch_budget_bytes = scratch_budget;
}

double lut_roofline_cpu_cost_ns(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                                int nt, int reuse_rows, int use_lut) {
    if (!plan || rows <= 0 || cols <= 0 || nt <= 0) return 0.0;
    size_t rb = weight_row_bytes(wire_type, cols);
    if (!rb) return 1e18;

    double bw = (plan->cpu_bw_gbs > 1.0) ? plan->cpu_bw_gbs : 75.0;
    int passes;
    if (use_lut == 1) {
        passes = (nt + 3) / 4;
    } else if (nt >= 8 && (wire_type == WT_Q4 || wire_type == WT_RP_Q4 ||
                           wire_type == WT_Q8 || wire_type == WT_RP_Q8 ||
                           wire_type == WT_TQ2)) {
        passes = (nt + 7) / 8;
    } else {
        passes = (nt + 3) / 4;
    }

    double w_bytes = (double)rows * (double)rb * (double)passes;
    double io_bytes = (double)nt * ((double)cols + (double)rows) * 4.0;
    double mem_ns = (w_bytes + io_bytes) / bw;

    double gmac = 1.5;
    if (plan->cpu_isa == LUT_ISA_ARM_NEON || plan->cpu_isa == LUT_ISA_ARM_SVE2) {
        if (!use_lut) {
            if (wire_type == WT_IQ4NL || wire_type == WT_KF4 ||
                wire_type == WT_Q2A || wire_type == WT_Q3) {
                gmac = 1.5;
            } else if (wire_type == WT_TQ2) {
                gmac = plan->cpu_has_vnni ? 34.0 : 20.0;
            } else {
                gmac = plan->cpu_has_vnni ? 42.0 : 24.0;
            }
        } else {
            if (wire_type == WT_IQ4NL || wire_type == WT_KF4) {
                gmac = plan->cpu_has_vnni ? 38.0 : 24.0;
            } else if (wire_type == WT_Q2A || wire_type == WT_Q3) {
                gmac = 28.0;
            } else if (wire_type == WT_TQ2) {
                gmac = 36.0;
            } else if (wire_type == WT_Q4 || wire_type == WT_RP_Q4) {
                gmac = 16.0;
            } else {
                gmac = 8.0;
            }
        }
    } else if (plan->cpu_isa == LUT_ISA_X86_AVX2 || plan->cpu_isa == LUT_ISA_X86_AVX512) {
        double w512 = (plan->cpu_isa == LUT_ISA_X86_AVX512) ? 1.75 : 1.0;
        if (!use_lut) {
            if (wire_type == WT_Q2A || wire_type == WT_Q3) {
                gmac = (plan->cpu_has_vnni ? 17.5 : 13.5) * w512;
            } else if (wire_type == WT_TQ2) {
                gmac = (plan->cpu_has_vnni ? 26.0 : 20.0) * w512;
            } else {
                gmac = (plan->cpu_has_vnni ? 52.0 : 40.0) * w512;
            }
        } else {
            if (wire_type == WT_Q2A) {
                gmac = 36.0 * w512;
            } else if (wire_type == WT_Q3) {
                gmac = 31.0 * w512;
            } else if (wire_type == WT_TQ2) {
                gmac = 40.0 * w512;
            } else if (wire_type == WT_Q4 || wire_type == WT_RP_Q4) {
                gmac = 20.0 * w512;
            } else {
                gmac = 10.0 * w512;
            }
        }
    } else {
        if (!use_lut) gmac = 1.5;
        else gmac = (wire_type == WT_Q2A || wire_type == WT_Q3 || wire_type == WT_TQ2) ? 1.8 : 0.9;
    }

    double macs = (double)rows * (double)cols * (double)nt;
    double alu_ns = macs / gmac;
    double core_ns = (mem_ns > alu_ns) ? mem_ns : alu_ns;

    double build_ns = 0.0;
    if (use_lut == 1) {
        double eff_rows = (reuse_rows > rows) ? (double)reuse_rows : (double)rows;
        double nb = (double)((cols + QBLOCK - 1) / QBLOCK);
        double per_blk = (plan->prec == LUT_PREC_FP32) ? 2.2 : 1.4;
        if (plan->cpu_isa == LUT_ISA_X86_AVX512) per_blk *= 0.7;
        else if (plan->cpu_isa == LUT_ISA_REF) per_blk *= 2.5;
        build_ns = nb * (double)nt * per_blk * ((double)rows / eff_rows);
    }
    return core_ns + build_ns;
}

int lut_plan_should_use_cpu(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                            int nt, int reuse_rows, int sensitive) {
    if (!plan || plan->mode == LUT_MODE_OFF || nt < 1 || cols <= 0 || rows <= 0) return 0;

    int is_arm = (plan->cpu_isa == LUT_ISA_ARM_NEON || plan->cpu_isa == LUT_ISA_ARM_SVE2);
    int geom_ok = 0;
    int cand_route = 0;
    if (wire_type == WT_TQ2) {
        geom_ok = (cols % QBLOCK) == 0;
        cand_route = 1;
    } else if (wire_type == WT_Q2A || wire_type == WT_Q3) {
        geom_ok = (cols >= 256 && (cols % 256) == 0);
        cand_route = 1;
    } else if (wire_type == WT_Q4 || wire_type == WT_Q8) {
        geom_ok = (cols % QBLOCK) == 0;
        cand_route = 1;
    } else if (wire_type == WT_RP_Q4 || wire_type == WT_RP_Q8) {
        geom_ok = (cols >= 256 && (cols % 256) == 0);
        cand_route = 1;
    } else if ((wire_type == WT_IQ4NL || wire_type == WT_KF4) && is_arm) {
        geom_ok = (cols % QBLOCK) == 0;
        cand_route = 2;
    }
    if (!geom_ok || !cand_route) return 0;

    if (cand_route == 1 && plan->scratch_budget_bytes > 0u) {
        int chunk_t = (nt <= LUT_MAX_KERNEL_T) ? nt : LUT_MAX_KERNEL_T;
        int ak = (wire_type == WT_TQ2) ? LUT_ACT_TL1 : LUT_ACT_BP4;
        size_t need = lut_act_scratch_bytes_ex(cols, chunk_t, plan->prec, ak);
        if (!need || need > plan->scratch_budget_bytes) return 0;
    }

    if (plan->mode == LUT_MODE_ON || sensitive != 0) {
        return cand_route;
    }

    /* LUT_MODE_AUTO: roofline cost check with 5% hysteresis. */
    if (cand_route == 2) {
        double t_base = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 0);
        double t_lut  = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 2);
        return (t_lut < 0.95 * t_base) ? 2 : 0;
    }
    if (wire_type == WT_TQ2) {
        if (nt >= 8) return 0; /* I2_S prefill wins at T >= 8 */
        double t_base = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 0);
        double t_lut  = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 1);
        return (t_lut < 0.95 * t_base) ? 1 : 0;
    }
    if (wire_type == WT_Q2A || wire_type == WT_Q3) {
        int max_t = (plan->max_cpu_batch_t > 0) ? plan->max_cpu_batch_t : 4;
        if (!is_arm && nt > max_t) return 0;
        double t_base = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 0);
        double t_lut  = lut_roofline_cpu_cost_ns(plan, wire_type, rows, cols, nt, reuse_rows, 1);
        return (t_lut < 0.95 * t_base) ? 1 : 0;
    }
    return 0; /* uniform WT_Q4/WT_RP_Q4/WT_Q8/WT_RP_Q8 stay on native SIMD baseline under auto */
}

int lut_plan_should_use_vk(const LutPlan *plan, int wire_type, int64_t rows, int cols,
                           int nt, int is_expert) {
    if (!plan || !plan->vk_flute_enabled || plan->mode == LUT_MODE_OFF ||
        rows <= 0 || cols < QBLOCK || (cols & 31) != 0 || nt < 1) {
        return 0;
    }
    int eff_t = is_expert ? 1 : nt;
    int coop_min = (plan->vk_coop_min > 0) ? plan->vk_coop_min : 16;
    int max_vk_t = (plan->max_vk_batch_t > 0) ? plan->max_vk_batch_t : 8;

    if (wire_type == WT_TQ2) return 1;
    if (plan->vk_has_coop && !is_expert && nt >= coop_min) return 0;

    if (wire_type == WT_Q3 || wire_type == WT_Q2A) {
        if ((cols & 255) != 0) return 0;
        return (plan->mode == LUT_MODE_ON || eff_t <= max_vk_t) ? 1 : 0;
    }
    if (wire_type == WT_IQ4NL || wire_type == WT_KF4) {
        if (eff_t > max_vk_t) return 0;
        /* Calibrated by RTX 4060 Phase L4 A/B (+23.1% WT_KF4, +5.9% WT_IQ4NL over DP4A)
           and even larger gains on non-DP4A GPUs. */
        return 1;
    }
    return 0;
}

int lut_act_init_ex(LutActTable *dst, void *scratch, size_t scratch_cap,
                    int cols, int nt, int prec, int act_kind) {
    size_t need = lut_act_scratch_bytes_ex(cols, nt, prec, act_kind);
    if (!dst || !scratch || !need || scratch_cap < need) return -1;

    uintptr_t p = ((uintptr_t)scratch + 31u) & ~(uintptr_t)31u;
    size_t nb = (size_t)((cols + QBLOCK - 1) / QBLOCK);
    size_t ng = nb * lut_act_groups_per_block(act_kind);
    size_t T  = (size_t)nt;
    size_t align_mask = 31u;
    size_t meta_sz = (T * nb * sizeof(float) + align_mask) & ~align_mask;

    memset(dst, 0, sizeof(*dst));
    if (prec == LUT_PREC_FP32) {
        size_t tbl_sz = (T * ng * 16u * sizeof(float) + align_mask) & ~align_mask;
        dst->f32   = (float *)p;       p += tbl_sz;
        dst->scale = (float *)p;       p += meta_sz;
        dst->bsum  = (float *)p;       p += meta_sz;
        dst->prec  = LUT_PREC_FP32;
    } else {
        size_t tbl_sz = (T * ng * 16u + align_mask) & ~align_mask;
        dst->lo    = (uint8_t *)p;     p += tbl_sz;
        dst->hi    = (int8_t *)p;      p += tbl_sz;
        dst->scale = (float *)p;       p += meta_sz;
        dst->bsum  = (float *)p;       p += meta_sz;
        dst->prec  = LUT_PREC_INT16;
    }
    dst->cols     = cols;
    dst->nb       = (int)nb;
    dst->nt       = nt;
    dst->act_kind = act_kind;
    return 0;
}

int lut_act_init(LutActTable *dst, void *scratch, size_t scratch_cap, int cols, int nt, int prec) {
    return lut_act_init_ex(dst, scratch, scratch_cap, cols, nt, prec, LUT_ACT_BP4);
}

int lut_act_gather_rows(LutActTable *dst, void *scratch, size_t scratch_cap,
                        const LutActTable *src, const int *tok_ids, int sub_nt) {
    if (!dst || !scratch || !src || !tok_ids || sub_nt < 1 || sub_nt > LUT_MAX_KERNEL_T || src->nb <= 0) {
        return -1;
    }
    if (lut_act_init_ex(dst, scratch, scratch_cap, src->cols, sub_nt, src->prec, src->act_kind) != 0) {
        return -1;
    }
    size_t nb = (size_t)src->nb;
    size_t grp_stride = lut_act_groups_per_block(src->act_kind) * 16u;
    for (int r = 0; r < sub_nt; r++) {
        int tok = tok_ids[r];
        if (tok < 0 || tok >= src->nt) return -1;
        size_t s_off = (size_t)tok * nb;
        size_t d_off = (size_t)r * nb;
        if (src->prec == LUT_PREC_FP32) {
            memcpy(dst->f32 + d_off * grp_stride, src->f32 + s_off * grp_stride, nb * grp_stride * sizeof(float));
        } else {
            memcpy(dst->lo + d_off * grp_stride, src->lo + s_off * grp_stride, nb * grp_stride);
            memcpy(dst->hi + d_off * grp_stride, src->hi + s_off * grp_stride, nb * grp_stride);
        }
        memcpy(dst->scale + d_off, src->scale + s_off, nb * sizeof(float));
        memcpy(dst->bsum  + d_off, src->bsum  + s_off, nb * sizeof(float));
    }
    return 0;
}

void lut_act_build_ref_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst) {
    if (!x || !dst || cols <= 0 || nt <= 0) return;
    int nb = (cols + QBLOCK - 1) / QBLOCK;
    dst->act_kind = act_kind;

    if (act_kind == LUT_ACT_TL1) {
        for (int t = 0; t < nt; t++) {
            const float *xt = x + (size_t)t * (size_t)x_stride;
            for (int b = 0; b < nb; b++) {
                float xv[QBLOCK];
                float S_b = 0.0f;
                int base = b * QBLOCK;
                for (int j = 0; j < QBLOCK; j++) {
                    float v = (base + j < cols) ? xt[base + j] : 0.0f;
                    xv[j] = v;
                    S_b += v;
                }
                float L[16][16];
                float A_b = 0.0f;
                for (int p = 0; p < 16; p++) {
                    float a = xv[2 * p + 0];
                    float c = xv[2 * p + 1];
                    L[p][0]  = -a - c;
                    L[p][1]  = -c;
                    L[p][2]  =  a - c;
                    L[p][3]  =  0.0f;
                    L[p][4]  = -a;
                    L[p][5]  =  0.0f;
                    L[p][6]  =  a;
                    L[p][7]  =  0.0f;
                    L[p][8]  = -a + c;
                    L[p][9]  =  c;
                    L[p][10] =  a + c;
                    L[p][11] =  0.0f;
                    L[p][12] =  0.0f;
                    L[p][13] =  0.0f;
                    L[p][14] =  0.0f;
                    L[p][15] =  0.0f;
                    float av = fabsf(a) + fabsf(c);
                    if (av > A_b) A_b = av;
                }
                size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
                dst->bsum[tb] = S_b;
                if (prec == LUT_PREC_FP32) {
                    dst->scale[tb] = 1.0f;
                    memcpy(dst->f32 + tb * 256u, L, sizeof(L));
                } else {
                    float sb  = A_b / 2047.0f;
                    float inv = (A_b > 0.0f) ? (2047.0f / A_b) : 0.0f;
                    dst->scale[tb] = sb;
                    uint8_t *dlo = dst->lo + tb * 256u;
                    int8_t  *dhi = dst->hi + tb * 256u;
                    for (int p = 0; p < 16; p++) {
                        for (int k = 0; k < 16; k++) {
                            long ql = lrintf(L[p][k] * inv);
                            if (ql < -2047L) ql = -2047L;
                            if (ql >  2047L) ql =  2047L;
                            uint16_t u16 = (uint16_t)(int16_t)ql;
                            dlo[p * 16 + k] = (uint8_t)(u16 & 0xFFu);
                            dhi[p * 16 + k] = (int8_t)(u16 >> 8);
                        }
                    }
                }
            }
        }
        return;
    }

    if (act_kind == LUT_ACT_TL2) {
        for (int t = 0; t < nt; t++) {
            const float *xt = x + (size_t)t * (size_t)x_stride;
            for (int b = 0; b < nb; b++) {
                float xv[QBLOCK];
                float S_b = 0.0f;
                int base = b * QBLOCK;
                for (int j = 0; j < QBLOCK; j++) {
                    float v = (base + j < cols) ? xt[base + j] : 0.0f;
                    xv[j] = v;
                    S_b += v;
                }
                float L[11][16];
                float A_b = 0.0f;
                for (int g = 0; g < 11; g++) {
                    float x0 = xv[3 * g + 0];
                    float x1 = xv[3 * g + 1];
                    float x2 = (g < 10) ? xv[3 * g + 2] : 0.0f;
                    L[g][0]  = 0.0f;
                    L[g][1]  = x2;
                    L[g][2]  = x1 - x2;
                    L[g][3]  = x1;
                    L[g][4]  = x1 + x2;
                    L[g][5]  = x0 - x1 - x2;
                    L[g][6]  = x0 - x1;
                    L[g][7]  = x0 - x1 + x2;
                    L[g][8]  = x0 - x2;
                    L[g][9]  = x0;
                    L[g][10] = x0 + x2;
                    L[g][11] = x0 + x1 - x2;
                    L[g][12] = x0 + x1;
                    L[g][13] = x0 + x1 + x2;
                    L[g][14] = 0.0f;
                    L[g][15] = 0.0f;
                    float av = fabsf(x0) + fabsf(x1) + fabsf(x2);
                    if (av > A_b) A_b = av;
                }
                size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
                dst->bsum[tb] = S_b;
                if (prec == LUT_PREC_FP32) {
                    dst->scale[tb] = 1.0f;
                    memcpy(dst->f32 + tb * 176u, L, sizeof(L));
                } else {
                    float sb  = A_b / 2047.0f;
                    float inv = (A_b > 0.0f) ? (2047.0f / A_b) : 0.0f;
                    dst->scale[tb] = sb;
                    uint8_t *dlo = dst->lo + tb * 176u;
                    int8_t  *dhi = dst->hi + tb * 176u;
                    for (int g = 0; g < 11; g++) {
                        for (int k = 0; k < 16; k++) {
                            long ql = lrintf(L[g][k] * inv);
                            if (ql < -2047L) ql = -2047L;
                            if (ql >  2047L) ql =  2047L;
                            uint16_t u16 = (uint16_t)(int16_t)ql;
                            dlo[g * 16 + k] = (uint8_t)(u16 & 0xFFu);
                            dhi[g * 16 + k] = (int8_t)(u16 >> 8);
                        }
                    }
                }
            }
        }
        return;
    }

    for (int t = 0; t < nt; t++) {
        const float *xt = x + (size_t)t * (size_t)x_stride;
        for (int b = 0; b < nb; b++) {
            float xv[QBLOCK];
            float S_b = 0.0f;
            int base = b * QBLOCK;
            for (int j = 0; j < QBLOCK; j++) {
                float v = (base + j < cols) ? xt[base + j] : 0.0f;
                xv[j] = v;
                S_b += v;
            }

            float L[8][16];
            float A_b = 0.0f;
            for (int m = 0; m < 8; m++) {
                float x0 = xv[4 * m + 0];
                float x1 = xv[4 * m + 1];
                float x2 = xv[4 * m + 2];
                float x3 = xv[4 * m + 3];
                float a  = x0 + x1;
                float d0 = x0 - x1;
                float c  = x2 + x3;
                float d2 = x2 - x3;

                /* Upper half k = 8..15 (bit 3 = 1 -> +x3); lower half L[15 - k] = -L[k]. */
                L[m][8]  = -a  - d2;
                L[m][9]  =  d0 - d2;
                L[m][10] = -d0 - d2;
                L[m][11] =  a  - d2;
                L[m][12] = -a  + c;
                L[m][13] =  d0 + c;
                L[m][14] = -d0 + c;
                L[m][15] =  a  + c;

                for (int k = 8; k < 16; k++) {
                    float v = L[m][k];
                    L[m][15 - k] = -v;
                    float av = fabsf(v);
                    if (av > A_b) A_b = av;
                }
            }

            size_t tb = (size_t)t * (size_t)dst->nb + (size_t)b;
            dst->bsum[tb] = S_b;
            if (prec == LUT_PREC_FP32) {
                dst->scale[tb] = 1.0f;
                memcpy(dst->f32 + tb * 128u, L, sizeof(L));
            } else {
                float sb  = A_b / 4095.0f;
                float inv = (A_b > 0.0f) ? (4095.0f / A_b) : 0.0f;
                dst->scale[tb] = sb;
                uint8_t *dlo = dst->lo + tb * 128u;
                int8_t  *dhi = dst->hi + tb * 128u;
                for (int m = 0; m < 8; m++) {
                    for (int k = 0; k < 16; k++) {
                        long ql = lrintf(L[m][k] * inv);
                        if (ql < -4095L) ql = -4095L;
                        if (ql >  4095L) ql =  4095L;
                        uint16_t u16 = (uint16_t)(int16_t)ql;
                        dlo[m * 16 + k] = (uint8_t)(u16 & 0xFFu);
                        dhi[m * 16 + k] = (int8_t)(u16 >> 8);
                    }
                }
            }
        }
    }
}

void lut_act_build_ref(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst) {
    lut_act_build_ref_ex(x, x_stride, cols, nt, prec, LUT_ACT_BP4, dst);
}

void lut_act_build_cpu_ex(const float *x, int x_stride, int cols, int nt, int prec, int act_kind, LutActTable *dst) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    lut_act_build_x86_ex(x, x_stride, cols, nt, prec, act_kind, dst);
#elif defined(__aarch64__) || defined(_M_ARM64)
    lut_act_build_arm_ex(x, x_stride, cols, nt, prec, act_kind, dst);
#else
    lut_act_build_ref_ex(x, x_stride, cols, nt, prec, act_kind, dst);
#endif
}

void lut_act_build_cpu(const float *x, int x_stride, int cols, int nt, int prec, LutActTable *dst) {
    lut_act_build_cpu_ex(x, x_stride, cols, nt, prec, LUT_ACT_BP4, dst);
}

/* Exact weight code (0..7 for WT_Q3, 0..3 for WT_Q2A) matching asym_code in src/kernels.c. */
static inline int lut_asym_code(const uint8_t *q, int type, int b, int j) {
    int G   = (type == WT_Q3) ? 96 : 64;
    int v   = 2 * ((j >> 2) & 3) + (j >> 4);
    int pos = 4 * (b & 7) + (j & 3);
    const uint8_t *g = q + (size_t)(b >> 3) * (size_t)G;
    int c = (g[(v & 1) * 32 + pos] >> (2 * (v >> 1))) & 3;
    if (type == WT_Q3) c |= ((g[64 + pos] >> v) & 1) << 2;
    return c;
}

static inline void lut_accum_block_ref(int B, float d_b, float m_b, int b,
                                       const uint8_t (*idx)[8],
                                       const LutActTable *act, float acc[4]) {
    int nt = act->nt;
    float half_d = 0.5f * d_b;
    float bias   = 0.5f * (float)((1 << B) - 1) * d_b - m_b;

    if (act->prec == LUT_PREC_FP32) {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf = act->f32 + tb * 128u;
            float blk_sum = 0.0f;
            for (int p = 0; p < B; p++) {
                float psum = 0.0f;
                for (int m = 0; m < 8; m++) {
                    psum += tf[m * 16 + idx[p][m]];
                }
                blk_sum += (float)(1 << p) * psum;
            }
            acc[t] += half_d * act->scale[tb] * blk_sum + bias * act->bsum[tb];
        }
    } else {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo = act->lo + tb * 128u;
            const int8_t  *thi = act->hi + tb * 128u;
            int32_t blk_i32 = 0;
            for (int p = 0; p < B; p++) {
                int32_t  s_hi = 0;
                uint32_t s_lo = 0;
                for (int m = 0; m < 8; m++) {
                    uint8_t id = idx[p][m];
                    s_hi += (int32_t)thi[m * 16 + id];
                    s_lo += (uint32_t)tlo[m * 16 + id];
                }
                int32_t psum = s_hi * 256 + (int32_t)s_lo;
                blk_i32 += psum * (1 << p);
            }
            acc[t] += half_d * act->scale[tb] * (float)blk_i32 + bias * act->bsum[tb];
        }
    }
}

void lut_dot_asym_ref(const uint8_t *row, int wire_type, int cols, const LutActTable *act, float *res) {
    if (!row || !act || !res || cols <= 0 || act->nt < 1 || act->nt > 4) return;
    int nt = act->nt;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int nb = cols / QBLOCK;

    if (wire_type == WT_Q2A || wire_type == WT_Q3) {
        if ((cols % 256) != 0) {
            for (int t = 0; t < nt; t++) res[t] = 0.0f;
            return;
        }
        int B = (wire_type == WT_Q3) ? 3 : 2;
        uint16_t h0, h1;
        memcpy(&h0, row, 2);
        memcpy(&h1, row + 2, 2);
        float dsc = f16_to_f32(h0);
        float dmn = f16_to_f32(h1);
        const uint8_t *sc8 = row + 4;
        const uint8_t *mn8 = row + 4 + nb;
        const uint8_t *q   = row + 4 + 2 * nb;

        for (int b = 0; b < nb; b++) {
            uint8_t idx[4][8];
            for (int m = 0; m < 8; m++) {
                uint8_t i0 = 0, i1 = 0, i2 = 0;
                for (int s = 0; s < 4; s++) {
                    int c = lut_asym_code(q, wire_type, b, 4 * m + s);
                    i0 |= (uint8_t)((c & 1) << s);
                    i1 |= (uint8_t)(((c >> 1) & 1) << s);
                    if (B == 3) i2 |= (uint8_t)(((c >> 2) & 1) << s);
                }
                idx[0][m] = i0;
                idx[1][m] = i1;
                idx[2][m] = i2;
                idx[3][m] = 0;
            }
            float d_b = dsc * (float)sc8[b];
            float m_b = dmn * (float)mn8[b];
            lut_accum_block_ref(B, d_b, m_b, b, idx, act, acc);
        }
    } else if (wire_type == WT_Q4) {
        if ((cols % QBLOCK) != 0) {
            for (int t = 0; t < nt; t++) res[t] = 0.0f;
            return;
        }
        const uint8_t *q = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, row + (size_t)b * 2u, 2);
            float d_b = f16_to_f32(h);
            float m_b = 8.0f * d_b;
            const uint8_t *qb = q + (size_t)b * 16u;
            uint8_t idx[4][8];

            for (int m = 0; m < 4; m++) {
                uint8_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                uint8_t j0 = 0, j1 = 0, j2 = 0, j3 = 0;
                for (int s = 0; s < 4; s++) {
                    uint8_t byte = qb[4 * m + s];
                    uint8_t lo_n = byte & 0x0Fu;
                    uint8_t hi_n = (uint8_t)(byte >> 4);
                    i0 |= (uint8_t)((lo_n & 1u) << s);
                    i1 |= (uint8_t)(((lo_n >> 1) & 1u) << s);
                    i2 |= (uint8_t)(((lo_n >> 2) & 1u) << s);
                    i3 |= (uint8_t)(((lo_n >> 3) & 1u) << s);
                    j0 |= (uint8_t)((hi_n & 1u) << s);
                    j1 |= (uint8_t)(((hi_n >> 1) & 1u) << s);
                    j2 |= (uint8_t)(((hi_n >> 2) & 1u) << s);
                    j3 |= (uint8_t)(((hi_n >> 3) & 1u) << s);
                }
                idx[0][m]     = i0; idx[1][m]     = i1; idx[2][m]     = i2; idx[3][m]     = i3;
                idx[0][m + 4] = j0; idx[1][m + 4] = j1; idx[2][m + 4] = j2; idx[3][m + 4] = j3;
            }
            lut_accum_block_ref(4, d_b, m_b, b, idx, act, acc);
        }
    } else if (wire_type == WT_Q8) {
        if ((cols % QBLOCK) != 0) {
            for (int t = 0; t < nt; t++) res[t] = 0.0f;
            return;
        }
        const uint8_t *q = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, row + (size_t)b * 2u, 2);
            float d_b = f16_to_f32(h);
            float m_b = 128.0f * d_b;
            const uint8_t *qb = q + (size_t)b * 32u;
            uint8_t idx[8][8];

            for (int m = 0; m < 8; m++) {
                uint8_t u0 = qb[4 * m + 0] ^ 0x80u;
                uint8_t u1 = qb[4 * m + 1] ^ 0x80u;
                uint8_t u2 = qb[4 * m + 2] ^ 0x80u;
                uint8_t u3 = qb[4 * m + 3] ^ 0x80u;
                for (int p = 0; p < 8; p++) {
                    idx[p][m] = (uint8_t)(((u0 >> p) & 1u) |
                                          (((u1 >> p) & 1u) << 1) |
                                          (((u2 >> p) & 1u) << 2) |
                                          (((u3 >> p) & 1u) << 3));
                }
            }
            lut_accum_block_ref(8, d_b, m_b, b, idx, act, acc);
        }
    }

    for (int t = 0; t < nt; t++) res[t] = acc[t];
}

static inline uint16_t lut_ref_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2u);
    return v;
}

static void lut_dot_w0_row_ref(const QMat *W0, int64_t r, const LutActTable *act, float *res) {
    if (W0->type == WT_RP_Q4 || W0->type == WT_RP_Q8) {
        uint8_t stack_row[18432];
        uint8_t *heap_row = NULL;
        uint8_t *buf = stack_row;
        if (W0->row_bytes > sizeof(stack_row)) {
            heap_row = (uint8_t *)malloc(W0->row_bytes);
            if (!heap_row) {
                for (int t = 0; t < act->nt; t++) res[t] = 0.0f;
                return;
            }
            buf = heap_row;
        }
        const uint8_t *tile4 = W0->data + (size_t)(r & ~(int64_t)3) * W0->row_bytes;
        weight_unrepack_row(W0->type, tile4, (int)(r & 3), W0->cols, buf);
        lut_dot_asym_ref(buf, weight_rp_base(W0->type), W0->cols, act, res);
        free(heap_row);
        return;
    }
    lut_dot_asym_ref(W0->data + (size_t)r * W0->row_bytes, W0->type, W0->cols, act, res);
}

void lut_dot_bp4_tile_ref(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                          const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || !act || !out || nrows <= 0 || act->nt < 1 || act->nt > 4) return;
    int nt = act->nt;
    int64_t r = r0;
    int64_t r_end = r0 + nrows;
    float res[4];

    if (!compiled || !compiled->data ||
        (compiled->tile_rows != 4u && compiled->tile_rows != 16u) ||
        compiled->cols != W0->cols || compiled->src_type != (uint32_t)W0->type) {
        for (; r < r_end; r++) {
            lut_dot_w0_row_ref(W0, r, act, res);
            for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
        return;
    }

    const int64_t tr = (int64_t)compiled->tile_rows;
    const size_t  utr = (size_t)compiled->tile_rows;
    const size_t  rb = lut_bp4_row_bytes((int)compiled->kind, compiled->cols);
    const size_t  tile_stride = utr * rb;
    const int     nb = compiled->cols / QBLOCK;

    /* Leading unaligned rows before a tile boundary fall back to W0. */
    while (r < r_end && (r % tr) != 0) {
        lut_dot_w0_row_ref(W0, r, act, res);
        for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        r++;
    }

    /* Full aligned compiled BP4 tiles. */
    while (r + tr <= r_end && r + tr <= compiled->rows_tiled && rb > 0u) {
        const uint8_t *tile = compiled->data + (size_t)(r / tr) * tile_stride;
        float acc[16][4];
        memset(acc, 0, sizeof(acc));

        if (compiled->kind == LUT_KIND_BP4_Q2A || compiled->kind == LUT_KIND_BP4_Q3) {
            const int B = (compiled->kind == LUT_KIND_BP4_Q3) ? 3 : 2;
            const int ngrp = nb / 8;
            const size_t cell_stride = utr * (16u + (size_t)B * 32u);
            const uint8_t *nz_grp = ((compiled->flags & LUT_F_ZERO_BITMAP) && compiled->nz_tile_map)
                                  ? (compiled->nz_tile_map + (size_t)(r / tr) * (size_t)ngrp)
                                  : NULL;
            float dsc[16], dmn[16];
            for (size_t i = 0; i < utr; i++) {
                dsc[i] = f16_to_f32(lut_ref_u16(tile + 2u * i));
                dmn[i] = f16_to_f32(lut_ref_u16(tile + 2u * utr + 2u * i));
            }
            for (int g = 0; g < ngrp; g++) {
                uint8_t gmask = nz_grp ? nz_grp[g] : 0xFFu;
                if (!gmask) continue;
                const uint8_t *cell  = tile + 4u * utr + (size_t)g * cell_stride;
                const uint8_t *sc8   = cell;
                const uint8_t *mn8   = cell + 8u * utr;
                const uint8_t *idx_p = cell + 16u * utr;

                for (size_t i = 0; i < utr; i++) {
                    for (int u = 0; u < 4; u++) {
                        if (!((gmask >> (2 * u)) & 3u)) continue;
                        uint8_t idx0[4][8], idx1[4][8];
                        memset(idx0, 0, sizeof(idx0));
                        memset(idx1, 0, sizeof(idx1));
                        for (int p = 0; p < B; p++) {
                            for (int m = 0; m < 8; m++) {
                                size_t off = ((((size_t)p * 8u + (size_t)m) * 4u + (size_t)u) * utr) + i;
                                uint8_t packed = idx_p[off];
                                idx0[p][m] = packed & 0x0Fu;
                                idx1[p][m] = (uint8_t)(packed >> 4);
                            }
                        }
                        int b0 = 8 * g + 2 * u;
                        int b1 = b0 + 1;
                        float d0 = dsc[i] * (float)sc8[(size_t)(2 * u) * utr + i];
                        float m0 = dmn[i] * (float)mn8[(size_t)(2 * u) * utr + i];
                        float d1 = dsc[i] * (float)sc8[(size_t)(2 * u + 1) * utr + i];
                        float m1 = dmn[i] * (float)mn8[(size_t)(2 * u + 1) * utr + i];
                        lut_accum_block_ref(B, d0, m0, b0, idx0, act, acc[i]);
                        lut_accum_block_ref(B, d1, m1, b1, idx1, act, acc[i]);
                    }
                }
            }
        } else if (compiled->kind == LUT_KIND_BP4_Q4) {
            const size_t blk_stride = 18u * utr;
            for (int b = 0; b < nb; b++) {
                const uint8_t *cell  = tile + (size_t)b * blk_stride;
                const uint8_t *d_p   = cell;
                const uint8_t *idx_p = cell + 2u * utr;
                for (size_t i = 0; i < utr; i++) {
                    float d_b = f16_to_f32(lut_ref_u16(d_p + 2u * i));
                    float m_b = 8.0f * d_b;
                    uint8_t idx[4][8];
                    for (int p = 0; p < 4; p++) {
                        for (int u = 0; u < 4; u++) {
                            size_t off = (((size_t)p * 4u + (size_t)u) * utr) + i;
                            uint8_t packed = idx_p[off];
                            idx[p][2 * u]     = packed & 0x0Fu;
                            idx[p][2 * u + 1] = (uint8_t)(packed >> 4);
                        }
                    }
                    lut_accum_block_ref(4, d_b, m_b, b, idx, act, acc[i]);
                }
            }
        }

        for (size_t i = 0; i < utr; i++) {
            for (int t = 0; t < nt; t++) {
                out[(size_t)t * (size_t)out_stride + (size_t)(r + (int64_t)i)] = acc[i][t];
            }
        }
        r += tr;
    }

    /* Trailing rows beyond tiled range fall back to W0. */
    for (; r < r_end; r++) {
        lut_dot_w0_row_ref(W0, r, act, res);
        for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
    }
}

static inline uint8_t lut_ref_tq2_code(const uint8_t *qb, int j) {
    uint8_t c = (uint8_t)((qb[j >> 2] >> (2 * (j & 3))) & 3u);
    return (c > 2u) ? 1u : c;
}

static inline void lut_accum_tl1_block_ref(float d_b, int b, const uint8_t idx16[16],
                                           const LutActTable *act, float acc[4]) {
    int nt = act->nt;
    if (act->prec == LUT_PREC_FP32) {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf = act->f32 + tb * 256u;
            float sum = 0.0f;
            for (int p = 0; p < 16; p++) sum += tf[(size_t)p * 16u + idx16[p]];
            acc[t] += d_b * act->scale[tb] * sum;
        }
    } else {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo = act->lo + tb * 256u;
            const int8_t  *thi = act->hi + tb * 256u;
            int32_t s_hi = 0;
            uint32_t s_lo = 0;
            for (int p = 0; p < 16; p++) {
                uint8_t id = idx16[p];
                s_hi += (int32_t)thi[(size_t)p * 16u + id];
                s_lo += (uint32_t)tlo[(size_t)p * 16u + id];
            }
            int32_t sum = s_hi * 256 + (int32_t)s_lo;
            acc[t] += d_b * act->scale[tb] * (float)sum;
        }
    }
}

static inline void lut_accum_tl2_block_ref(float d_b, int b, const uint8_t idx11[11],
                                           const uint8_t sgn11[11],
                                           const LutActTable *act, float acc[4]) {
    int nt = act->nt;
    if (act->prec == LUT_PREC_FP32) {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const float *tf = act->f32 + tb * 176u;
            float sum = 0.0f;
            for (int g = 0; g < 11; g++) {
                float v = tf[(size_t)g * 16u + idx11[g]];
                sum += sgn11[g] ? -v : v;
            }
            acc[t] += d_b * act->scale[tb] * sum;
        }
    } else {
        for (int t = 0; t < nt; t++) {
            size_t tb = (size_t)t * (size_t)act->nb + (size_t)b;
            const uint8_t *tlo = act->lo + tb * 176u;
            const int8_t  *thi = act->hi + tb * 176u;
            int32_t sum = 0;
            for (int g = 0; g < 11; g++) {
                uint8_t id = idx11[g];
                int32_t v = (int32_t)thi[(size_t)g * 16u + id] * 256 + (int32_t)tlo[(size_t)g * 16u + id];
                sum += sgn11[g] ? -v : v;
            }
            acc[t] += d_b * act->scale[tb] * (float)sum;
        }
    }
}

void lut_dot_tq2_ref(const uint8_t *row, int cols, const LutActTable *act, float *res) {
    if (!row || !act || !res || cols <= 0 || (cols % QBLOCK) != 0 || act->nt < 1 || act->nt > 4) return;
    int nt = act->nt;
    int nb = cols / QBLOCK;
    float row_d;
    memcpy(&row_d, row, 4u);
    const uint8_t *sc_p = row + 4u;
    const uint8_t *q_p  = row + 4u + 2u * (size_t)nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (act->act_kind == LUT_ACT_TL2) {
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, sc_p + 2u * (size_t)b, 2u);
            float d_b = f16_to_f32(h);
            const uint8_t *qb = q_p + (size_t)b * 8u;
            uint8_t idx11[11], sgn11[11];
            for (int g = 0; g < 11; g++) {
                uint8_t c0 = lut_ref_tq2_code(qb, 3 * g + 0);
                uint8_t c1 = lut_ref_tq2_code(qb, 3 * g + 1);
                uint8_t c2 = (g < 10) ? lut_ref_tq2_code(qb, 3 * g + 2) : 1u;
                int raw = 9 * (int)c0 + 3 * (int)c1 + (int)c2;
                if (raw >= 13) { idx11[g] = (uint8_t)(raw - 13); sgn11[g] = 0u; }
                else           { idx11[g] = (uint8_t)(13 - raw); sgn11[g] = 1u; }
            }
            lut_accum_tl2_block_ref(d_b, b, idx11, sgn11, act, acc);
        }
    } else {
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, sc_p + 2u * (size_t)b, 2u);
            float d_b = f16_to_f32(h);
            const uint8_t *qb = q_p + (size_t)b * 8u;
            uint8_t idx16[16];
            for (int k = 0; k < 8; k++) {
                uint8_t c0 = lut_ref_tq2_code(qb, 4 * k + 0);
                uint8_t c1 = lut_ref_tq2_code(qb, 4 * k + 1);
                uint8_t c2 = lut_ref_tq2_code(qb, 4 * k + 2);
                uint8_t c3 = lut_ref_tq2_code(qb, 4 * k + 3);
                idx16[2 * k + 0] = (uint8_t)(c0 | (c1 << 2));
                idx16[2 * k + 1] = (uint8_t)(c2 | (c3 << 2));
            }
            lut_accum_tl1_block_ref(d_b, b, idx16, act, acc);
        }
    }
    for (int t = 0; t < nt; t++) res[t] = row_d * acc[t];
}

void lut_dot_tl_tile_ref(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                         const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || !act || !out || nrows <= 0 || act->nt < 1 || act->nt > 4) return;
    int nt = act->nt;
    int64_t r = r0;
    int64_t r_end = r0 + nrows;
    float res[4];

    if (!compiled || !compiled->data ||
        (compiled->tile_rows != 4u && compiled->tile_rows != 16u) ||
        compiled->cols != W0->cols || compiled->src_type != WT_TQ2 ||
        (compiled->kind != LUT_KIND_TL1 && compiled->kind != LUT_KIND_TL2)) {
        for (; r < r_end; r++) {
            lut_dot_tq2_ref(W0->data + (size_t)r * W0->row_bytes, W0->cols, act, res);
            for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        }
        return;
    }

    const int64_t tr = (int64_t)compiled->tile_rows;
    const size_t  utr = (size_t)compiled->tile_rows;
    const size_t  rb = lut_bp4_row_bytes((int)compiled->kind, compiled->cols);
    const size_t  tile_stride = utr * rb;
    const int     nb = compiled->cols / QBLOCK;

    while (r < r_end && (r % tr) != 0) {
        lut_dot_tq2_ref(W0->data + (size_t)r * W0->row_bytes, W0->cols, act, res);
        for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
        r++;
    }

    while (r + tr <= r_end && r + tr <= compiled->rows_tiled && rb > 0u) {
        const uint8_t *tile = compiled->data + (size_t)(r / tr) * tile_stride;
        float row_d[16];
        memcpy(row_d, tile, 4u * utr);
        float acc[16][4];
        memset(acc, 0, sizeof(acc));

        if (compiled->kind == LUT_KIND_TL1) {
            const size_t blk_stride = 10u * utr;
            for (int b = 0; b < nb; b++) {
                const uint8_t *cell  = tile + 4u * utr + (size_t)b * blk_stride;
                const uint8_t *sc_p  = cell;
                const uint8_t *idx_p = cell + 2u * utr;
                for (size_t i = 0; i < utr; i++) {
                    float d_b = f16_to_f32(lut_ref_u16(sc_p + 2u * i));
                    uint8_t idx16[16];
                    for (int k = 0; k < 8; k++) {
                        uint8_t packed = idx_p[(size_t)k * utr + i];
                        idx16[2 * k + 0] = packed & 0x0Fu;
                        idx16[2 * k + 1] = (uint8_t)(packed >> 4);
                    }
                    lut_accum_tl1_block_ref(d_b, b, idx16, act, acc[i]);
                }
            }
        } else {
            const uint8_t *cur = tile + 4u * utr;
            const int npairs = nb / 2;
            for (int p = 0; p < npairs; p++) {
                const int b0 = 2 * p;
                const int b1 = b0 + 1;
                const uint8_t *sc0_p = cur;
                const uint8_t *sc1_p = cur + 2u * utr;
                const uint8_t *idx_p = cur + 4u * utr;
                const uint8_t *sgn_p = cur + 15u * utr;

                uint16_t sgn0_16[11] = {0}, sgn1_16[11] = {0};
                if (utr == 16u) {
                    memcpy(sgn0_16, sgn_p, 22u);
                    memcpy(sgn1_16, sgn_p + 22u, 22u);
                } else {
                    for (int g = 0; g < 11; g++) {
                        sgn0_16[g] = (uint16_t)(sgn_p[g] & 0x0Fu);
                        sgn1_16[g] = (uint16_t)(sgn_p[g] >> 4);
                    }
                }
                for (size_t i = 0; i < utr; i++) {
                    float d0 = f16_to_f32(lut_ref_u16(sc0_p + 2u * i));
                    float d1 = f16_to_f32(lut_ref_u16(sc1_p + 2u * i));
                    uint8_t idx0[11], s0[11], idx1[11], s1[11];
                    for (int g = 0; g < 11; g++) {
                        uint8_t packed = idx_p[(size_t)g * utr + i];
                        idx0[g] = packed & 0x0Fu;
                        idx1[g] = (uint8_t)(packed >> 4);
                        s0[g]   = (uint8_t)((sgn0_16[g] >> i) & 1u);
                        s1[g]   = (uint8_t)((sgn1_16[g] >> i) & 1u);
                    }
                    lut_accum_tl2_block_ref(d0, b0, idx0, s0, act, acc[i]);
                    lut_accum_tl2_block_ref(d1, b1, idx1, s1, act, acc[i]);
                }
                cur += 18u * utr;
            }
            if (nb & 1) {
                const int b = nb - 1;
                const uint8_t *sc_p  = cur;
                const uint8_t *idx_p = cur + 2u * utr;
                const uint8_t *sgn_p = cur + 8u * utr;
                uint16_t sgn_16[11] = {0};
                if (utr == 16u) {
                    memcpy(sgn_16, sgn_p, 22u);
                } else {
                    for (int u = 0; u < 5; u++) {
                        sgn_16[2 * u]     = (uint16_t)(sgn_p[u] & 0x0Fu);
                        sgn_16[2 * u + 1] = (uint16_t)(sgn_p[u] >> 4);
                    }
                    sgn_16[10] = (uint16_t)(sgn_p[5] & 0x0Fu);
                }
                for (size_t i = 0; i < utr; i++) {
                    float d_b = f16_to_f32(lut_ref_u16(sc_p + 2u * i));
                    uint8_t idx11[11], s11[11];
                    for (int u = 0; u < 6; u++) {
                        uint8_t packed = idx_p[(size_t)u * utr + i];
                        idx11[2 * u] = packed & 0x0Fu;
                        if (2 * u + 1 < 11) idx11[2 * u + 1] = (uint8_t)(packed >> 4);
                    }
                    for (int g = 0; g < 11; g++) s11[g] = (uint8_t)((sgn_16[g] >> i) & 1u);
                    lut_accum_tl2_block_ref(d_b, b, idx11, s11, act, acc[i]);
                }
            }
        }

        for (size_t i = 0; i < utr; i++) {
            for (int t = 0; t < nt; t++) {
                out[(size_t)t * (size_t)out_stride + (size_t)(r + (int64_t)i)] = row_d[i] * acc[i][t];
            }
        }
        r += tr;
    }

    for (; r < r_end; r++) {
        lut_dot_tq2_ref(W0->data + (size_t)r * W0->row_bytes, W0->cols, act, res);
        for (int t = 0; t < nt; t++) out[(size_t)t * (size_t)out_stride + (size_t)r] = res[t];
    }
}

void lut_dot_rows_compiled_cpu(const QMat *W0, const LutTensorView *compiled, int64_t r0, int nrows,
                               const int8_t *xq, const float *xd, int x_cols,
                               const LutActTable *act, float *out, int out_stride) {
    if (!W0 || !W0->data || !out || nrows <= 0) return;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    (void)xq;
    (void)xd;
    (void)x_cols;
    if (!act) return;
    lut_dot_rows_compiled_x86(W0, compiled, r0, nrows, act, out, out_stride);
#elif defined(__aarch64__) || defined(_M_ARM64)
    lut_dot_rows_compiled_arm(W0, compiled, r0, nrows, xq, xd, x_cols, act, out, out_stride);
#else
    (void)xq;
    (void)xd;
    (void)x_cols;
    if (!act || act->nt < 1 || act->nt > 4) return;
    if (W0->type == WT_TQ2) {
        lut_dot_tl_tile_ref(W0, compiled, r0, nrows, act, out, out_stride);
    } else {
        lut_dot_bp4_tile_ref(W0, compiled, r0, nrows, act, out, out_stride);
    }
#endif
}

void lut_dot_rows_cpu(const QMat *W0, int64_t r0, int nrows,
                      const int8_t *xq, const float *xd, int x_cols,
                      const LutActTable *act, float *out, int out_stride) {
    lut_dot_rows_compiled_cpu(W0, NULL, r0, nrows, xq, xd, x_cols, act, out, out_stride);
}
