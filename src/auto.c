/* Model autopilot (--auto): hardware probe, tiers, recommended settings and models. See auto.h. */
#include "auto.h"
#include "platform.h"
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#define GIB 1073741824.0
static double gib(uint64_t b) { return (double)b / GIB; }

void hw_probe(Hardware *h, int gpu_device) {
    memset(h, 0, sizeof *h);
    h->ram_total = sys_ram_total(); h->ram_avail = sys_ram_avail();
    h->cores = cpu_count(); h->threads = cpu_threads();
    cpu_brand(h->cpu, sizeof h->cpu);
    h->isa = cpu_isa_name();
    h->has_gpu = gpu_probe(gpu_device, &h->gpu);
    const char *fake = getenv("VKLLM_AUTO_FAKE");   /* test hook: "VRAM_GB,RAM_GB" (VRAM 0 = no GPU) pretends to be another PC */
    if (fake) {
        double v = 0, r = 0;
        if (sscanf(fake, "%lf,%lf", &v, &r) == 2) {
            h->ram_total = (uint64_t)(r * GIB); h->ram_avail = (uint64_t)(r * GIB * 0.8);
            h->has_gpu = v > 0;
            if (h->has_gpu) { memset(&h->gpu, 0, sizeof h->gpu); snprintf(h->gpu.name, sizeof h->gpu.name, "pretend GPU"); h->gpu.discrete = 1; h->gpu.vram = (uint64_t)(v * GIB); h->gpu.budget = (uint64_t)(v * GIB * 0.92); h->gpu.coop = 1; h->gpu.count = 1; }
        }
    }
}

void hw_print(const Hardware *h, FILE *f) {
    fprintf(f, "  CPU   %s%s%d cores / %d threads, %s\n", h->cpu, h->cpu[0] ? ", " : "", h->cores, h->threads, h->isa);
    if (h->ram_total) {
        fprintf(f, "  RAM   %.1f GB", gib(h->ram_total));
        if (h->ram_avail) fprintf(f, " (%.1f GB free)", gib(h->ram_avail));
        fprintf(f, "\n");
    } else fprintf(f, "  RAM   unknown\n");
    if (!h->has_gpu) { fprintf(f, "  GPU   none found (no Vulkan 1.2 driver or GPU): the CPU does everything\n"); return; }
    fprintf(f, "  GPU   %s, %.1f GB %s", h->gpu.name, gib(h->gpu.vram), h->gpu.integrated ? "shared with the system RAM" : "VRAM");
    if (h->gpu.budget) fprintf(f, " (%.1f GB usable now)", gib(h->gpu.budget));
    fprintf(f, "%s", h->gpu.coop ? ", tensor cores" : "");
    if (h->gpu.count > 1) fprintf(f, "  [%d GPUs: --list-gpus, gpu_device]", h->gpu.count);
    fprintf(f, "\n");
}

enum { TIER_CPU, TIER_SMALL, TIER_MID, TIER_HIGH, TIER_HUGE };
static int tier_of(const Hardware *h) {
    if (!h->has_gpu) return TIER_CPU;
    double v = gib(h->gpu.vram);
    if (h->gpu.integrated) return TIER_SMALL;
    return v < 6 ? TIER_SMALL : v < 14 ? TIER_MID : v < 22 ? TIER_HIGH : TIER_HUGE;
}
static const char *tier_name(int t) {
    static const char *n[] = {"no GPU", "small GPU (under 6 GB)", "8-12 GB VRAM", "16 GB VRAM", "24 GB+ VRAM"};
    return n[t];
}

static void add(AutoPlan *p, const char *key, const char *val, int is_str, const char *why) {
    if (p->n >= 10) return;
    AutoItem *it = &p->item[p->n++];
    snprintf(it->key, sizeof it->key, "%s", key); snprintf(it->val, sizeof it->val, "%s", val); snprintf(it->why, sizeof it->why, "%s", why);
    it->is_str = is_str;
}
static void addi(AutoPlan *p, const char *key, int v, const char *why) { char b[24]; snprintf(b, sizeof b, "%d", v); add(p, key, b, 0, why); }
static void addb(AutoPlan *p, const char *key, int v, const char *why) { add(p, key, v ? "on" : "off", 0, why); }
static void note(AutoPlan *p, const char *fmt, ...) {
    if (p->nnotes >= 8) return;
    va_list ap; va_start(ap, fmt);
    vsnprintf(p->notes[p->nnotes++], sizeof p->notes[0], fmt, ap);
    va_end(ap);
}

void auto_plan(const Hardware *h, const ModelFileInfo *fi, const char *model_path, AutoPlan *p) {
    memset(p, 0, sizeof *p);
    int t = tier_of(h);
    p->tier = tier_name(t);
    double ram = gib(h->ram_total), avail = h->ram_avail ? gib(h->ram_avail) : ram * 0.7;
    int moe = !fi || fi->experts > 0;
    int is_q4 = !fi || fi->family == FAMILY_QWEN4;

    /* GPU layers and experts */
    addi(p, "gpu_layers", t == TIER_CPU ? 0 : -1, t == TIER_CPU ? "no usable GPU" : "as many layers as fit in VRAM");
    if (moe) {
        int fits = 0;
        if (fi && t != TIER_CPU) {   /* the same arithmetic as the GPU planner: 85% of the card (or what the OS allows, minus 384 MB) */
            double usable = gib(h->gpu.vram) * 0.85;
            if (h->gpu.budget && gib(h->gpu.budget) - 0.375 < usable) usable = gib(h->gpu.budget) - 0.375;
            fits = gib(fi->gpu_dense_bytes) * 1.08 + 1.0 + gib(fi->expert_bytes) * 1.03 <= usable;
        } else if (!fi) fits = t >= TIER_HIGH;
        if (t == TIER_CPU) { addi(p, "gpu_experts", -1, "no GPU"); }
        else if (fits) addi(p, "gpu_experts", 99, "all experts fit in VRAM: no CPU round trips");
        else if (t == TIER_SMALL) addi(p, "gpu_experts", 0, "VRAM is small: dense part + a hot-expert cache, the rest of the experts on the CPU");
        else addi(p, "gpu_experts", -1, "automatic: the hot-expert cache takes the free VRAM");
        if (t != TIER_CPU) addi(p, "gpu_expert_cache", -1, "automatic: up to 60% of the card");
    }

    /* system RAM */
    addb(p, "mtp", 1, fi && !fi->has_mtp ? "this file has no draft layer (nothing to turn on)" : "the model's own draft layer writes faster");
    int preload;
    if (fi) { double read = gib(fi->file_bytes > fi->engram_bytes ? fi->file_bytes - fi->engram_bytes : fi->file_bytes); preload = read < 0.75 * avail; }
    else preload = ram >= 30;
    if (fi) addb(p, "preload", preload, preload ? "the weights fit in free RAM: read them at start" : "the file is bigger than the free RAM: read it on demand (memory-mapped)");
    else addb(p, "preload", preload, preload ? "plenty of RAM: read the weights at start" : "little RAM: read the model on demand (memory-mapped)");
    if (!fi || fi->engram_bytes) {
        int eng = ram >= 60 || (t == TIER_HUGE && ram >= 30);
        if (fi && eng && gib(fi->engram_bytes) * 1.2 + (preload ? gib(fi->file_bytes - fi->engram_bytes) : 0) > ram * 0.9) eng = 0;
        addb(p, "engram_cache", eng, eng ? "enough RAM to keep the 11 GB Engram table in the OS file cache" : "not enough spare RAM: the Engram table is read from the SSD");
    }

    /* draft model */
    if (is_q4 && auto_wants_draft(h)) {
        char dm[1100] = "";
        if (model_path && model_path[0]) {
            const char *sl = strrchr(model_path, '/'), *bs = strrchr(model_path, '\\');
            if (bs > sl) sl = bs;
            snprintf(dm, sizeof dm, "%.*sQwen4-35B-A3B.dflash2", sl ? (int)(sl - model_path + 1) : 0, model_path);
            if (!file_size_utf8(dm)) dm[0] = 0;
        }
        if (dm[0]) add(p, "draft_model", dm, 1, "DFlash2 drafts several words per step (this GPU has the speed to check them)");
        else note(p, "DFlash2 draft model (faster writing on this class of GPU): vkllm --pull %s --auto  fetches Qwen4-35B-A3B.dflash2 and sets draft_model", "Topurrra/Qwen4-35B-A3B-VKLM");
    } else if (t == TIER_MID && is_q4) add(p, "draft_model", "", 1, "no draft model: on a smaller GPU the MTP draft layer is the better choice");
    if (t != TIER_CPU) addi(p, "draft_gpu_layers", -1, "a draft model goes in GPU memory when it fits after the model's layers (else it runs on the CPU)");

    if (ram > 0 && ram < 24 && (!fi || fi->file_bytes > (uint64_t)(0.8 * h->ram_total)))
        note(p, "The %.0f GB of RAM is small for a 27-33 GB model: it would be read from the SSD all the time. Qwen3.5-4B (3.1 GB) runs well here.", ram);
    if (t == TIER_SMALL && h->gpu.integrated) note(p, "The GPU is built into the processor and uses system RAM (%.0f GB total): gains are small.", ram);
}

void auto_print_plan(const AutoPlan *p, FILE *f, const char *ind) {
    for (int i = 0; i < p->n; i++) {
        const AutoItem *it = &p->item[i];
        fprintf(f, "%s%-17s = %-9s # %s\n", ind, it->key, it->is_str ? (it->val[0] ? "(file)" : "(none)") : it->val, it->why);
        if (it->is_str && it->val[0]) fprintf(f, "%s%-17s   %s\n", ind, "", it->val);
    }
    for (int i = 0; i < p->nnotes; i++) fprintf(f, "%s* %s\n", ind, p->notes[i]);
}

int auto_wants_draft(const Hardware *h) { return tier_of(h) >= TIER_HIGH; }

void auto_print_models(const Hardware *h, FILE *f) {
    int t = tier_of(h);
    double ram = gib(h->ram_total);
    const char *r4 = "Topurrra/Qwen4-35B-A3B-VKLM", *r35 = "Topurrra/Qwen3.5-4B-VKLM";
    fprintf(f, "Models for this PC (vkllm --pull REPO[:FILE] --auto downloads and runs one):\n");
    if (ram > 0 && ram < 24) {
        fprintf(f, "  1. Qwen3.5-4B Q4 (3.1 GB)       --pull %s\n", r35);
        fprintf(f, "     (the Qwen4-35B-A3B files are 27-33 GB: too big for %.0f GB of RAM)\n", ram);
        return;
    }
    switch (t) {
    case TIER_CPU: case TIER_SMALL:
        fprintf(f, "  1. Qwen3.5-4B Q4 (3.1 GB)       --pull %s   (fits the GPU entirely)\n", r35);
        if (ram >= 32) fprintf(f, "  2. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm   (gpu_experts = 0; slower, needs the RAM)\n", r4);
        break;
    case TIER_MID:
        if (ram >= 32) fprintf(f, "  1. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm   (hot-expert cache%s)\n", r4, ram >= 60 ? ", Engram in RAM" : "");
        fprintf(f, "  %d. Qwen3.5-4B Q4 (3.1 GB)       --pull %s   (fastest; fits the GPU entirely)\n", ram >= 32 ? 2 : 1, r35);
        if (ram >= 32) fprintf(f, "  3. Qwen4-35B-A3B Q3 (29 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q3.vklm   (smaller, perplexity +3%%)\n", r4);
        break;
    case TIER_HIGH:
        fprintf(f, "  1. Qwen4-35B-A3B IQ2mix (27 GB) --pull %s:Qwen4-35B-A3B-Heretic-IQ2mix.vklm --auto   (all experts in VRAM, + DFlash2)\n", r4);
        fprintf(f, "  2. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm --auto   (hot-expert cache, best quality)\n", r4);
        break;
    default:
        fprintf(f, "  1. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm --auto   (all experts in VRAM, + DFlash2)\n", r4);
        break;
    }
    fprintf(f, "  decisions (JEV): JEV-9B Q4 (5.1 GB)  --pull Topurrra/JEV-9B-VKLM --serve\n");
}

int auto_pick_variant(const Hardware *h, const char *const *names, int n) {
    int t = tier_of(h);
    double ram = gib(h->ram_total);
    static const char *big[] = {"q4", "q3", "iq2mix", 0}, *small[] = {"iq2mix", "q3", "q4", 0};
    /* 24 GB+ cards take the best quality, 16 GB cards the file that fits in VRAM; below that RAM decides */
    const char *const *order = t == TIER_HUGE ? big : t == TIER_HIGH ? small : (ram > 0 && ram < 40) ? small : big;
    for (int k = 0; order[k]; k++)
        for (int i = 0; i < n; i++) {
            const char *s = names[i], *w = order[k];
            size_t wl = strlen(w);
            for (; *s; s++) {
                size_t j = 0;
                while (j < wl && s[j] && ((s[j] | 32) == w[j])) j++;
                if (j == wl) return i;
            }
        }
    return 0;
}
