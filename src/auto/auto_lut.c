/* Roofline-calibrated Smart Auto LUT advisor & --auto-explain reporter (Phase L5). */
#include "auto/public/auto_lut.h"
#include "core/public/weight_layout.h"
#include "formats/public/vklm_format.h"
#include <string.h>

static int al_has_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            unsigned char ca = (unsigned char)p[i];
            unsigned char cb = (unsigned char)needle[i];
            if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
            if (ca != cb) break;
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static const char *al_isa_label(int cpu_isa) {
    switch (cpu_isa) {
    case LUT_ISA_X86_AVX512: return "x86 AVX-512";
    case LUT_ISA_X86_AVX2:   return "x86 AVX2";
    case LUT_ISA_ARM_NEON:   return "ARM64 NEON";
    case LUT_ISA_ARM_SVE2:   return "ARM64 SVE2";
    default:                 return "C23 reference";
    }
}

uint64_t auto_lut_meta_wires(const ModelMeta *meta) {
    if (!meta) return 0u;
    const VkllmHeader *hdr = model_meta_header(meta);
    if (!hdr || hdr->n_tensors == 0u) return 0u;
    uint64_t mask = 0u;
    for (uint32_t i = 0; i < hdr->n_tensors; i++) {
        const VkllmTensor *t = model_meta_tensor(meta, i);
        if (!t || t->ndim < 2u || t->type >= 64u) continue;
        mask |= (UINT64_C(1) << t->type);
    }
    return mask;
}

void auto_lut_from_hardware(const Hardware *hw, const AutoCalRecord *cal,
                            const ModelMeta *meta, int mode, int prec,
                            size_t scratch_budget, LutPlan *out) {
    (void)meta;
    if (!out) return;

    int has_gpu = (hw && hw->has_gpu) ? 1 : 0;
    int vk_uma  = (has_gpu && hw->gpu.integrated) ? 1 : 0;
    int vk_coop = (has_gpu && hw->gpu.coop) ? 1 : 0;
    int vk_dp4a = (has_gpu && (hw->gpu.discrete || hw->gpu.coop)) ? 1 : 0;

    double cpu_bw = 0.0;
    double vk_bw  = 0.0;
    if (cal && cal->nrows > 0) {
        for (int i = 0; i < cal->nrows && i < 48; i++) {
            const AutoCalRow *r = &cal->rows[i];
            if (r->mean_Bps == 0u) continue;
            double gbs = (double)r->mean_Bps / 1e9;
            if (r->kind == CAL_STREAM && gbs > cpu_bw) cpu_bw = gbs;
            if (r->kind == CAL_GPU_Q4 && gbs > vk_bw)  vk_bw  = gbs;
        }
    }

    int isa_override = -1;
    int vnni_override = -1;
    if (hw && hw->isa && hw->isa[0]) {
        if (al_has_ci(hw->isa, "avx-512") || al_has_ci(hw->isa, "avx512")) {
            isa_override = LUT_ISA_X86_AVX512;
        } else if (al_has_ci(hw->isa, "avx2")) {
            isa_override = LUT_ISA_X86_AVX2;
        } else if (al_has_ci(hw->isa, "sve2")) {
            isa_override = LUT_ISA_ARM_SVE2;
        } else if (al_has_ci(hw->isa, "neon") || al_has_ci(hw->isa, "arm64") || al_has_ci(hw->isa, "aarch64")) {
            isa_override = LUT_ISA_ARM_NEON;
        } else if (al_has_ci(hw->isa, "ref") || al_has_ci(hw->isa, "scalar")) {
            isa_override = LUT_ISA_REF;
        }
        vnni_override = (al_has_ci(hw->isa, "vnni") || al_has_ci(hw->isa, "dotprod") || al_has_ci(hw->isa, "sdot")) ? 1 : 0;
    }

    if (cpu_bw <= 1.0) {
        if (isa_override == LUT_ISA_ARM_NEON || isa_override == LUT_ISA_ARM_SVE2) {
            cpu_bw = 120.0;
        } else if (hw && (hw->cores >= 32 || hw->ram_total >= (UINT64_C(128) << 30) ||
                          (isa_override == LUT_ISA_X86_AVX512 && hw->cores >= 16))) {
            cpu_bw = 240.0;
        } else if (hw && ((hw->cores > 0 && hw->cores <= 8) || vk_uma) && !(has_gpu && hw->gpu.discrete)) {
            cpu_bw = 30.0;
        } else {
            cpu_bw = 75.0;
        }
    }

    if (has_gpu && vk_bw <= 1.0) {
        if (hw->st.ran && hw->st.gpu_gbs > 1.0) vk_bw = hw->st.gpu_gbs;
        else if (vk_uma) vk_bw = cpu_bw;
        else vk_bw = (hw->gpu.vram >= (UINT64_C(12) << 30)) ? 450.0 : 256.0;
    }

    lut_plan_init_host(mode, prec, has_gpu, vk_dp4a, vk_coop, vk_uma, 0, 16,
                       cpu_bw, vk_bw, scratch_budget, out);

    if (isa_override >= 0) {
        out->cpu_isa = isa_override;
        out->max_cpu_batch_t = (isa_override == LUT_ISA_X86_AVX512) ? 8 : 4;
    }
    if (vnni_override >= 0) {
        out->cpu_has_vnni = vnni_override;
    }
    if (!has_gpu) {
        out->vk_flute_enabled = 0;
        out->vk_bw_gbs = 0.0;
    }
}

static void al_print_wire_list(uint64_t mask, FILE *out) {
    static const struct { int wt; const char *name; } types[] = {
        { WT_Q2A,    "q2a" },
        { WT_Q3,     "q3" },
        { WT_Q4,     "q4" },
        { WT_RP_Q4,  "rp_q4" },
        { WT_Q8,     "q8" },
        { WT_RP_Q8,  "rp_q8" },
        { WT_IQ4NL,  "iq4_nl" },
        { WT_KF4,    "kf4" },
        { WT_RP_KF4, "rp_kf4" },
        { WT_TQ2,    "tq2" }
    };
    int first = 1;
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        if (!(mask & (UINT64_C(1) << types[i].wt))) continue;
        fprintf(out, "%s%s", first ? "" : ",", types[i].name);
        first = 0;
    }
    if (first) fputs("generic", out);
}

void auto_lut_explain_wires(const Hardware *hw, const AutoCalRecord *cal,
                            uint64_t wire_mask, int mode, int prec, FILE *out) {
    if (!out) return;
    LutPlan eff, preview;
    auto_lut_from_hardware(hw, cal, NULL, mode, prec, 0u, &eff);
    auto_lut_from_hardware(hw, cal, NULL, LUT_MODE_AUTO, prec, 0u, &preview);

    fprintf(out, "  lut plan: mode=%s (prec=%s), host=%s%s (%.0f GB/s CPU",
            lut_mode_name(eff.mode),
            eff.prec == LUT_PREC_FP32 ? "fp32" : "int16",
            al_isa_label(eff.cpu_isa),
            eff.cpu_has_vnni ? "+VNNI/SDOT" : "",
            eff.cpu_bw_gbs);
    if (eff.vk_flute_enabled) {
        fprintf(out, ", %.0f GB/s Vulkan %s%s",
                eff.vk_bw_gbs,
                eff.vk_uma ? "UMA" : "discrete",
                eff.vk_has_coop ? " + coop" : "");
    }
    fputs("), wires=", out);
    al_print_wire_list(wire_mask, out);
    fputc('\n', out);

    int cpu_q3  = lut_plan_should_use_cpu(&preview, WT_Q3,    2048, 2048, 1, 4096, 0);
    int cpu_tq2 = lut_plan_should_use_cpu(&preview, WT_TQ2,   2048, 2048, 1, 4096, 0);
    int cpu_q4  = lut_plan_should_use_cpu(&preview, WT_Q4,    2048, 2048, 1, 4096, 0);
    int cpu_nl  = lut_plan_should_use_cpu(&preview, WT_IQ4NL, 2048, 2048, 1, 4096, 0);
    int vk_kf4  = lut_plan_should_use_vk(&preview, WT_KF4,    2048, 2048, 1, 0);
    int vk_nl   = lut_plan_should_use_vk(&preview, WT_IQ4NL,  2048, 2048, 1, 0);
    int vk_q4   = lut_plan_should_use_vk(&preview, WT_Q4,     2048, 2048, 1, 0);

    fprintf(out, "  lut auto-route: CPU q2a/q3=%s(T<=%d) tq2=%s(T<8->I2_S) iq4_nl/kf4=%s q4/q8=%s",
            cpu_q3 ? "LUT" : "base", preview.max_cpu_batch_t,
            cpu_tq2 ? "LUT" : "base",
            cpu_nl == 2 ? "NEON-cb" : "base",
            cpu_q4 ? "LUT" : "base");
    if (preview.vk_flute_enabled) {
        fprintf(out, " | Vulkan iq4_nl/kf4=%s(T<=%d) q4/q8=%s(T>=%d coop)",
                (vk_kf4 || vk_nl) ? "FLUTE" : "base",
                preview.max_vk_batch_t,
                vk_q4 ? "FLUTE" : "dp4a/base",
                preview.vk_coop_min);
    }
    if (eff.mode == LUT_MODE_OFF) {
        fputs(" [disabled: pass --lut auto|on]", out);
    }
    fputc('\n', out);
}

void auto_lut_explain(const Hardware *hw, const AutoCalRecord *cal,
                      const ModelMeta *meta, int mode, int prec, FILE *out) {
    auto_lut_explain_wires(hw, cal, auto_lut_meta_wires(meta), mode, prec, out);
}
