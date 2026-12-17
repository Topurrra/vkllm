/* Model autopilot (--auto): hardware probe, tiers, recommended settings and models. See auto.h. */
#include "auto.h"
#include "platform.h"
#include "kernels.h"
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

/* Task 4.6.3 (gpu_vk.c): the chosen GPU's vendor / driver / subgroup-size line. Prints nothing
   when the hardware was pretended (VKLLM_AUTO_HW / VKLLM_AUTO_FAKE) or no GPU was found. */
extern void gpu_print_caps(FILE *f);

#define GIB 1073741824.0
static double gib(uint64_t b) { return (double)b / GIB; }

/* VKLLM_AUTO_HW: see auto.h. Returns 1 if the description was applied. */
static int hw_from_env(Hardware *h, const char *spec) {
    char buf[256]; snprintf(buf, sizeof buf, "%s", spec);
    double ram = 0, freeg = -1, vram = 0; int cores = 0, threads = 0, coop = -1, kind = 0;   /* kind: 0 none, 1 integrated, 2 discrete */
    for (char *tok = strtok(buf, ", "); tok; tok = strtok(NULL, ", ")) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = 0; const char *k = tok, *v = eq + 1;
        if (!strcmp(k, "ram")) ram = atof(v);
        else if (!strcmp(k, "free")) freeg = atof(v);
        else if (!strcmp(k, "vram")) vram = atof(v);
        else if (!strcmp(k, "cores")) cores = atoi(v);
        else if (!strcmp(k, "threads")) threads = atoi(v);
        else if (!strcmp(k, "coop")) coop = atoi(v);
        else if (!strcmp(k, "gpu")) kind = !strcmp(v, "integrated") ? 1 : !strcmp(v, "discrete") ? 2 : 0;
    }
    if (ram <= 0) return 0;
    h->fake = 1;
    h->ram_total = (uint64_t)(ram * GIB); h->ram_avail = (uint64_t)((freeg >= 0 ? freeg : ram) * GIB);
    if (cores > 0) { h->cores = cores; h->threads = threads > 0 ? threads : 2 * cores; }
    snprintf(h->cpu, sizeof h->cpu, "pretend CPU");
    h->has_gpu = kind != 0;
    memset(&h->gpu, 0, sizeof h->gpu);
    if (h->has_gpu) {
        if (kind == 1 && vram <= 0) vram = ram / 2;
        snprintf(h->gpu.name, sizeof h->gpu.name, kind == 1 ? "pretend built-in GPU" : "pretend GPU");
        h->gpu.integrated = kind == 1; h->gpu.discrete = kind == 2;
        h->gpu.vram = (uint64_t)(vram * GIB); h->gpu.budget = (uint64_t)(vram * GIB * 0.92);
        h->gpu.coop = coop >= 0 ? coop : kind == 2; h->gpu.count = 1;
    }
    return 1;
}

void hw_probe(Hardware *h, int gpu_device) {
    memset(h, 0, sizeof *h);
    h->ram_total = sys_ram_total(); h->ram_avail = sys_ram_avail();
    h->cores = cpu_count(); h->threads = cpu_threads();
    cpu_brand(h->cpu, sizeof h->cpu);
    h->isa = cpu_isa_name();
    h->has_gpu = gpu_probe(gpu_device, &h->gpu);
    const char *hwenv = getenv("VKLLM_AUTO_HW");
    if (hwenv && hw_from_env(h, hwenv)) return;
    const char *fake = getenv("VKLLM_AUTO_FAKE");   /* older test hook: "VRAM_GB,RAM_GB" (VRAM 0 = no GPU) pretends to be another PC */
    if (fake) {
        double v = 0, r = 0;
        if (sscanf(fake, "%lf,%lf", &v, &r) == 2) {
            h->fake = 1;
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
    if (!h->fake && !getenv("VKLLM_AUTO_HW")) gpu_print_caps(f);   /* Task 4.6.3: vendor, driver and subgroup size */
}

/* ---- GPU self-test. Decode speed is how fast the weights are read, so: does the GPU's one-token q4 matrix-vector kernel (the one
   gpu_run_layers uses) read the same bytes faster than the CPU's (dot_rows on pool_size() threads, as the model runs it)? Both read
   NMATS matrices of 4096 x 4096 in turn (~9.4 MB each, past every cache), a warm-up quarter and 3 timed passes, the median. */
#define ST_ROWS GST_ROWS
#define ST_COLS GST_COLS
#define ST_CHUNK 16   /* rows per task, as model.c's ROW_CHUNK */
typedef struct { QMat m; const int8_t *xq; const float *xd; const float *xf; volatile float sink[64]; } StCtx;
static void st_task(void *vc, int task, int thread) {
    StCtx *c = (StCtx *)vc;
    int per = ST_ROWS / ST_CHUNK, mat = task / per, r0 = (task % per) * ST_CHUNK;
    QMat w = c->m; w.data += (size_t)mat * ST_ROWS * w.row_bytes;
    float res[4], acc = 0;
    for (int r = r0; r < r0 + ST_CHUNK; r++) {
        if (r + 1 < r0 + ST_CHUNK) prefetch_lines(w.data + (size_t)(r + 1) * w.row_bytes, w.row_bytes);
        dot_rows(&w, r, 1, c->xf, ST_COLS, c->xq, c->xd, ST_COLS, res);
        acc += res[0];
    }
    c->sink[thread & 63] = acc;
}
static int st_cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* the CPU's weight bytes per second in GB/s, or 0 if there was no memory for the test */
static double st_cpu(int nmats) {
    size_t row_bytes = qmat_row_bytes(WT_Q4, ST_COLS), bytes = (size_t)nmats * ST_ROWS * row_bytes;
    uint8_t *buf = (uint8_t *)aligned_alloc64(bytes);
    float *x = (float *)aligned_alloc64(sizeof(float) * ST_COLS);
    int8_t *xq = (int8_t *)aligned_alloc64(ST_COLS);
    float *xd = (float *)aligned_alloc64(sizeof(float) * XD_ROW(ST_COLS / QBLOCK));
    StCtx *c = (StCtx *)aligned_alloc64(sizeof *c);
    if (!buf || !x || !xq || !xd || !c) { aligned_free(buf); aligned_free(x); aligned_free(xq); aligned_free(xd); aligned_free(c); return 0; }
    memset(buf, 0x38, bytes);   /* touches every page: scales about 0.5, nibbles 8 and 3 */
    for (int i = 0; i < ST_COLS; i++) x[i] = 1.0f;
    quantize_row_q8(x, xq, xd, ST_COLS);
    c->m.data = buf; c->m.type = WT_Q4; c->m.rows = ST_ROWS; c->m.cols = ST_COLS; c->m.row_bytes = row_bytes;
    c->xq = xq; c->xd = xd; c->xf = x;
    double t[3]; int n = 0, slow = 0;
    int per = ST_ROWS / ST_CHUNK;
    for (int pass = 0; pass < 4; pass++) {
        int k = pass == 0 ? (nmats + 3) / 4 : nmats;
        double t0 = now_sec();
        pool_run(st_task, c, k * per);
        double dt = now_sec() - t0;
        if (pass == 0) { slow = dt * 4 > 0.08; continue; }
        t[n++] = dt;
        if (slow) break;
    }
    qsort(t, (size_t)n, sizeof t[0], st_cmp);
    double r = (double)bytes / t[n / 2] / 1e9;
    aligned_free(buf); aligned_free(x); aligned_free(xq); aligned_free(xd); aligned_free(c);
    return r;
}
int auto_selftest_wanted(const Hardware *h) {
    const char *e = getenv("VKLLM_AUTO_SELFTEST");
    if (h->fake || !h->has_gpu || (e && e[0] == '0')) return 0;
    if (e && e[0] == '2') return 1;
    return h->gpu.integrated && !h->gpu.coop;
}
void auto_selftest(Hardware *h) {
    AutoSelfTest *st = &h->st;
    memset(st, 0, sizeof *st);
    double t0 = now_sec(), avail = h->ram_avail ? (double)h->ram_avail : 4e9;
    size_t one = (size_t)ST_ROWS * qmat_row_bytes(WT_Q4, ST_COLS);
    int nmats = (int)(avail / 16 / (double)one);   /* two copies of the weights are never over an eighth of the free RAM */
    nmats = nmats > 13 ? 13 : nmats < 4 ? 4 : nmats;
    double g = 0;
    if (gpu_selftest(h->gpu.index >= 0 ? h->gpu.index : -1, nmats, &g, st->err, (int)sizeof st->err)) return;
    double c = st_cpu(nmats);
    if (c <= 0) { snprintf(st->err, sizeof st->err, "not enough memory for the CPU side"); return; }
    st->gpu_gbs = g; st->cpu_gbs = c; st->ran = 1; st->ms = (now_sec() - t0) * 1e3;
}
#define ST_WIN 1.2   /* the GPU must read at least this much faster than the CPU to be taken */

enum { TIER_CPU, TIER_IGPU, TIER_SMALL, TIER_MID, TIER_HIGH, TIER_HUGE };
static int tier_of(const Hardware *h) {
    if (!h->has_gpu) return TIER_CPU;
    double v = gib(h->gpu.vram);
    if (h->gpu.integrated) return TIER_IGPU;
    return v < 6 ? TIER_SMALL : v < 14 ? TIER_MID : v < 22 ? TIER_HIGH : TIER_HUGE;
}
static const char *tier_name(int t) {
    static const char *n[] = {"no GPU", "built-in GPU (shares the RAM)", "small GPU (under 6 GB)", "8-12 GB VRAM", "16 GB VRAM", "24 GB+ VRAM"};
    return n[t];
}

static void add(AutoPlan *p, const char *key, const char *val, int is_str, const char *why) {
    if (p->n >= AUTO_MAX_ITEMS) return;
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

/* Memory accounting. RAM needed = preloaded weights + (built-in GPU: its copy of the weights; its cache is always 0 here) + the Engram
   table kept in the OS file cache + the key/value cache + OS_GB for Windows and the other programs. It must fit in the smaller of
   (total RAM - OS_GB) and the free RAM now (the free RAM is already net of what the OS uses, so OS_GB is not subtracted twice).
   When it does not fit, things are turned off in this order, the cheapest loss first, until it does:
   Engram cache, the built-in GPU's weight copy (the GPU is not used), f16 key/value cache (q8), context (8192, then 4096), preload. */
#define OS_GB 4.0
#define CTX_DEFAULT 16384
#define Q8_KV_RATIO 0.53   /* a q8 row is 34 bytes for every 64 f16 bytes */

/* Bytes of f16 key/value cache per context position, from the file's header. An upper bound: sliding-window layers and layers that
   share a cache are counted as full. A file with no attention layers gives 0; a file that cannot be read, -1. */
static double kv_f16_per_pos(const char *path) {
    FILE *f = path && path[0] ? fopen_utf8(path, "rb") : NULL;
    if (!f) return -1;
    VkllmHeader hd; double r = -1;
    if (fread(&hd, sizeof hd, 1, f) == 1 && (!memcmp(hd.magic, VKLLM_MAGIC, 8) || !memcmp(hd.magic, Q4PC_MAGIC, 8))) {
        int nl = hd.cfg[C_LAYERS] < 256 ? hd.cfg[C_LAYERS] : 256, n = 0;
        for (int l = 0; l < nl; l++) if (hd.layer_types[l] == 1 || hd.layer_types[l] == 2) n++;
        r = (double)n * 2.0 * hd.cfg[C_KV_HEADS] * hd.cfg[C_HEAD_DIM] * 2.0;
    }
    fclose(f);
    return r;
}

/* Is the file at path a DFlash / DFlash2 draft (the "DFLASH1" magic, as model.c checks), not a small .vklm draft model? */
static int is_dflash_draft(const char *path) {
    char mg[8];
    FILE *f = path && path[0] ? fopen_utf8(path, "rb") : NULL;
    if (!f) return 0;
    int ok = fread(mg, 1, 8, f) == 8 && !memcmp(mg, "DFLASH1\0", 8);
    fclose(f);
    return ok;
}

/* Are the model's dense weights 8-bit? Same test as the "weights: ... dense q8" line a run prints: the type of lm_head.weight, or of
   embed_tokens.weight when the two are tied. Reads the header and the tensor directory only. */
static int dense_is_q8(const char *path) {
    FILE *f = path && path[0] ? fopen_utf8(path, "rb") : NULL;
    if (!f) return 0;
    VkllmHeader hd; int head = -1, emb = -1;
    if (fread(&hd, sizeof hd, 1, f) == 1 && (!memcmp(hd.magic, VKLLM_MAGIC, 8) || !memcmp(hd.magic, Q4PC_MAGIC, 8)) && hd.n_tensors < 100000 &&
        fseek64(f, (long long)hd.dir_offset, SEEK_SET) == 0) {
        for (uint32_t i = 0; i < hd.n_tensors; i++) {
            VkllmTensor t;
            if (fread(&t, sizeof t, 1, f) != 1) break;
            t.name[sizeof t.name - 1] = 0;
            if (!strcmp(t.name, "lm_head.weight")) head = (int)t.type;
            else if (!strcmp(t.name, "embed_tokens.weight")) emb = (int)t.type;
        }
    }
    fclose(f);
    return (head >= 0 ? head : emb) == WT_Q8;
}

typedef struct { double W, E, copy, kv_pos; int preload, eng, gpu_on, q8, ctx, kv_in_ram; } MemPlan;
static double kv_gb(const MemPlan *m) { return m->kv_in_ram ? m->kv_pos * m->ctx * (m->q8 ? Q8_KV_RATIO : 1.0) / GIB : 0; }
static double need_gb(const MemPlan *m) { return (m->preload ? m->W : 0) + (m->eng ? m->E : 0) + (m->gpu_on ? m->copy : 0) + kv_gb(m); }

void auto_plan(const Hardware *h, const ModelFileInfo *fi0, const char *model_path, const char *draft_path, AutoPlan *p) {
    memset(p, 0, sizeof *p);
    int t = tier_of(h);
    p->tier = tier_name(t);
    int gpu = t != TIER_CPU, igpu = t == TIER_IGPU, known = fi0 != NULL;
    double ram = gib(h->ram_total), avail = h->ram_avail ? gib(h->ram_avail) : ram * 0.7;
    ModelFileInfo nominal;   /* no model file given: plan for the biggest one, Qwen4-35B-A3B Q4 */
    memset(&nominal, 0, sizeof nominal);
    nominal.family = FAMILY_QWEN4; nominal.experts = 256; nominal.has_mtp = 1;
    nominal.file_bytes = 32700000000ull; nominal.engram_bytes = 11000000000ull; nominal.expert_bytes = 19000000000ull;
    nominal.dense_bytes = nominal.gpu_dense_bytes = 2700000000ull;
    const ModelFileInfo *fi = known ? fi0 : &nominal;
    int moe = fi->experts > 0;
    int is_q4 = fi->family == FAMILY_QWEN4;

    /* what fits in the GPU's own memory (the same arithmetic as the GPU planner: 85% of the card, or what the OS allows minus 384 MB) */
    double usable = 0;
    int experts_fit = 0, dense_fits = 0;
    if (gpu && !igpu) {
        usable = gib(h->gpu.vram) * 0.85;
        if (h->gpu.budget && gib(h->gpu.budget) - 0.375 < usable) usable = gib(h->gpu.budget) - 0.375;
        dense_fits = gib(moe ? fi->gpu_dense_bytes : fi->dense_bytes) * 1.08 + 1.0 <= usable;
        experts_fit = known ? gib(fi->gpu_dense_bytes) * 1.08 + 1.0 + gib(fi->expert_bytes) * 1.03 <= usable : t >= TIER_HIGH;
    }

    /* memory plan: the wishes first, then what has to go */
    MemPlan m;
    m.W = gib(fi->file_bytes > fi->engram_bytes ? fi->file_bytes - fi->engram_bytes : fi->file_bytes);
    m.E = gib(fi->engram_bytes);
    m.copy = igpu ? gib(moe ? fi->gpu_dense_bytes : fi->dense_bytes) * 1.08 : 0;
    double kvp = known ? kv_f16_per_pos(model_path) : -1;
    m.kv_pos = kvp >= 0 ? kvp : 20480;
    m.preload = 1; m.eng = fi->engram_bytes > 0 || !known; m.q8 = 0; m.ctx = CTX_DEFAULT;
    m.kv_in_ram = !(gpu && !igpu && dense_fits);   /* the key/value cache of layers on a graphics card is in its memory */
    /* a built-in GPU without matrix units (no cooperative matrix: older Intel and AMD parts) is a guess, not a measurement: it
       is taken to be no faster than the CPU, and its weight copy would take shared RAM. Newer ones help the prompt (compute bound). */
    /* ... unless the self-test ran (auto_selftest): then it is measured, and the GPU is taken when it reads the weights clearly faster */
    int st_decides = igpu && !h->gpu.coop && h->st.ran;
    double st_ratio = h->st.ran && h->st.cpu_gbs > 0 ? h->st.gpu_gbs / h->st.cpu_gbs : 0;
    m.gpu_on = igpu && (h->gpu.coop || (st_decides && st_ratio > ST_WIN));
    double room = ram > 0 ? (ram - OS_GB < avail ? ram - OS_GB : avail) : 1e9;
    int shed_eng = 0, shed_gpu = 0, shed_kv = 0, shed_ctx = 0, shed_pre = 0;
    while (need_gb(&m) > room) {
        if (m.eng) { m.eng = 0; shed_eng = 1; }
        else if (m.gpu_on) { m.gpu_on = 0; shed_gpu = 1; }
        else if (!m.q8 && kv_gb(&m) > 0.2) { m.q8 = 1; shed_kv = 1; }
        else if (m.ctx > 4096) { m.ctx = m.ctx > 8192 ? 8192 : 4096; shed_ctx = 1; }
        else if (m.preload) { m.preload = 0; shed_pre = 1; }
        else break;
    }
    if (shed_pre) {   /* the weights were what did not fit: a smaller key/value cache or context would not have helped, so give them back */
        m.q8 = 0; m.ctx = CTX_DEFAULT; shed_kv = shed_ctx = 0;
        while (need_gb(&m) > room) {
            if (!m.q8 && kv_gb(&m) > 0.2) { m.q8 = 1; shed_kv = 1; }
            else if (m.ctx > 4096) { m.ctx = m.ctx > 8192 ? 8192 : 4096; shed_ctx = 1; }
            else break;
        }
    }
    int gpu_used = gpu && (!igpu || m.gpu_on);
    char why[240];

    /* GPU layers and experts */
    if (!gpu) addi(p, "gpu_layers", 0, "no usable GPU");
    else if (!igpu) addi(p, "gpu_layers", -1, "as many layers as fit in VRAM");
    else if (m.gpu_on && st_decides) {
        snprintf(why, sizeof why, "built-in GPU without matrix units, measured: it reads weights at %.1f GB/s, the CPU at %.1f GB/s (%.2fx); its %.1f GB weight copy fits in the shared RAM", h->st.gpu_gbs, h->st.cpu_gbs, st_ratio, m.copy);
        addi(p, "gpu_layers", -1, why);
    } else if (m.gpu_on) {
        snprintf(why, sizeof why, "built-in GPU with matrix units: its %.1f GB weight copy fits in the shared RAM; decode is no faster (same RAM bandwidth), prompts gain", m.copy);
        addi(p, "gpu_layers", -1, why);
    } else if (!h->gpu.coop && !shed_gpu && st_decides) {
        snprintf(why, sizeof why, "built-in GPU without matrix units, measured: it reads weights at %.1f GB/s, the CPU at %.1f GB/s (%.2fx, it needs over %.1fx); a %.1f GB weight copy would also take shared RAM", h->st.gpu_gbs, h->st.cpu_gbs, st_ratio, ST_WIN, m.copy);
        addi(p, "gpu_layers", 0, why);
    } else if (!h->gpu.coop && !shed_gpu) {
        snprintf(why, sizeof why, "built-in GPU without matrix units: guessed no faster than the CPU, and a %.1f GB weight copy would take shared RAM", m.copy);
        addi(p, "gpu_layers", 0, why);
    } else {
        snprintf(why, sizeof why, "RAM is short: the built-in GPU's %.1f GB weight copy (shared RAM) would not fit", m.copy);
        addi(p, "gpu_layers", 0, why);
    }
    /* With the layers staying on the CPU (gpu_layers = 0 above), the built-in GPU's compute units can still prefill: prompt
       chunks (16+ tokens) are compute-bound on the CPU, while decode is RAM-bound and stays there (gpu_prefill_only). */
    if (igpu && !m.gpu_on && !shed_gpu && !h->gpu.coop)
        addb(p, "gpu_prefill_only", 1, "prompt chunks are compute-bound on the CPU; the built-in GPU prefills them, decode stays on the CPU");
    else if (igpu && m.gpu_on)
        addb(p, "gpu_prefill_only", 0, "every layer already runs on the built-in GPU (gpu_layers = -1)");
    if (h->st.ran) note(p, "self-test: GPU %.1f GB/s, CPU %.1f GB/s -> %s (%.0f ms%s)", h->st.gpu_gbs, h->st.cpu_gbs, st_ratio > ST_WIN ? "GPU" : "CPU", h->st.ms,
                        st_decides ? "" : "; shown only, this GPU's plan does not use it");
    else if (h->st.err[0]) note(p, "self-test could not run (%s): the guess stays", h->st.err);
    if (moe && gpu_used) {
        if (igpu) {
            addi(p, "gpu_experts", 0, "the experts stay in RAM for the CPU: a copy in the built-in GPU's memory is the same RAM twice");
            addi(p, "gpu_expert_cache", 0, "a cache in shared memory would only take RAM from the weights and the file cache");
        } else {
            if (experts_fit) addi(p, "gpu_experts", 99, "all experts fit in VRAM: no CPU round trips");
            else if (t == TIER_SMALL) addi(p, "gpu_experts", 0, "VRAM is small: dense part + a hot-expert cache, the rest of the experts on the CPU");
            else addi(p, "gpu_experts", -1, "automatic: the hot-expert cache takes the free VRAM");
            addi(p, "gpu_expert_cache", -1, "automatic: up to 60% of the card");
        }
    }

    /* system RAM */
    addb(p, "mtp", 1, known && !fi->has_mtp ? "this file has no draft layer (nothing to turn on)" : "the model's own draft layer writes faster");
    if (moe && is_q4 && gpu && !igpu && fi->has_mtp && !auto_wants_draft(h))
        addi(p, "draft_tokens", 4, "4 was the fastest with Qwen4-35B on an RTX 4060 (tuned by hand); not measured on other cards");
    if (m.preload) {
        snprintf(why, sizeof why, "the %.1f GB of weights fit in RAM with the rest (see the memory line): read them at start", m.W);
        addb(p, "preload", 1, why);
    } else if (shed_pre) {   /* the RAM tier: preload what fits instead of leaving everything to the page cache */
        double wspace = room - ((m.eng ? m.E : 0) + (m.gpu_on ? m.copy : 0) + kv_gb(&m));
        if (fi && wspace >= gib(fi->dense_bytes)) {
            snprintf(why, sizeof why, "RAM is short: preload what fits (ram_budget %.1f GB): the dense weights and a tier of experts in RAM, the rest of the experts read from the SSD on demand", wspace);
            addb(p, "preload", 1, why);
            char b[64]; snprintf(b, sizeof b, "%.1f", wspace);
            add(p, "ram_budget", b, 0, why);
        } else {
            snprintf(why, sizeof why, "the %.1f GB of weights do not fit in the %.1f GB of RAM left after the OS: read on demand (memory-mapped)", m.W, room);
            addb(p, "preload", 0, why);
        }
    }
    if (m.eng) {
        snprintf(why, sizeof why, "enough RAM to keep the %.0f GB Engram table in the OS file cache", m.E);
        addb(p, "engram_cache", 1, why);
    } else if (fi->engram_bytes > 0 || !known) {
        snprintf(why, sizeof why, "RAM is short: the %.0f GB Engram table is read from the SSD (a few rows per word)", m.E);
        addb(p, "engram_cache", 0, why);
    }
    if (m.q8) { snprintf(why, sizeof why, "RAM is short: half-size key/value cache (f16 would take %.1f GB)", m.kv_pos * m.ctx / GIB); add(p, "kv_type", "q8", 0, why); }
    if (m.ctx != CTX_DEFAULT) { snprintf(why, sizeof why, "RAM is short: a shorter conversation limit (default %d)", CTX_DEFAULT); addi(p, "context", m.ctx, why); }
    {   /* the sum, so that every choice above can be checked by hand */
        char b[300]; int n = 0;
        n += snprintf(b + n, sizeof b - n, "RAM plan: %s%.1f GB weights", m.preload ? "" : "(on demand, not counted) ", m.W);
        if (m.eng) n += snprintf(b + n, sizeof b - n, " + %.1f Engram", m.E);
        if (m.gpu_on) n += snprintf(b + n, sizeof b - n, " + %.1f built-in GPU copy", m.copy);
        n += snprintf(b + n, sizeof b - n, " + %.1f key/value cache (%d tokens%s) + %.0f OS = %.1f of %.1f GB usable",
                      kv_gb(&m), m.ctx, m.q8 ? ", q8" : "", OS_GB, (m.preload ? m.W : 0) + (m.eng ? m.E : 0) + (m.gpu_on ? m.copy : 0) + kv_gb(&m) + OS_GB, room + OS_GB);
        (void)n;
        note(p, "%s", b);
        if (shed_eng || shed_gpu || shed_kv || shed_ctx || shed_pre) {
            char l[160] = ""; int k = 0;
            if (shed_eng) k += snprintf(l + k, sizeof l - k, "%sEngram cache", k ? ", " : "");
            if (shed_gpu) k += snprintf(l + k, sizeof l - k, "%sbuilt-in GPU copy", k ? ", " : "");
            if (shed_kv) k += snprintf(l + k, sizeof l - k, "%sf16 key/value cache", k ? ", " : "");
            if (shed_ctx) k += snprintf(l + k, sizeof l - k, "%sshorter context", k ? ", " : "");
            if (shed_pre) k += snprintf(l + k, sizeof l - k, "%spreload", k ? ", " : "");
            note(p, "It did not all fit, so these went off, in this order: %s", l);
        }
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
    if (gpu && !igpu) addi(p, "draft_gpu_layers", -1, "a draft model goes in GPU memory when it fits after the model's layers (else it runs on the CPU)");

    /* everything on the CPU: two things that cost speed there (notes only: the user's settings are not changed) */
    if (!gpu_used) {
        if (is_dflash_draft(draft_path))
            note(p, "A DFlash draft is set (draft_model). On this PC it runs on the CPU, and in our test on a 4-core laptop it was slower than the built-in draft layer (4-bit Qwen3.5-4B: 8-9 against 10-11 words a second). To turn it off, comment out draft_model.");
        if (known && !moe && dense_is_q8(model_path)) {
            int is4b = fi->hidden == 2560 && fi->layers == 32 && fi->has_mtp;   /* Qwen3.5-4B */
            note(p, "This file has 8-bit weights. A 4-bit file reads about half as much per word, and the CPU is limited by what it reads. On our laptop, 8-bit + DFlash gave 4.7-5.8 words a second and 4-bit + built-in draft 10-11, but both were changed together.%s",
                 is4b ? " A 4-bit Qwen3.5-4B: Topurrra/Qwen3.5-4B-VKLM." : "");
        }
    }

    if (ram > 0 && ram < 24 && (!known || fi->file_bytes > (uint64_t)(0.8 * h->ram_total)))
        note(p, "The %.0f GB of RAM is small for a 27-33 GB model: it would be read from the SSD all the time. Qwen3.5-4B (3.1 GB) runs well here.", ram);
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
    case TIER_CPU: case TIER_IGPU: case TIER_SMALL:
        fprintf(f, "  1. Qwen3.5-4B Q4 (3.1 GB)       --pull %s%s\n", r35, t == TIER_SMALL ? "   (fits the GPU entirely)" : "");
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
