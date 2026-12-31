/* Model autopilot (--auto): hardware probe, tiers, recommended settings and models. See auto.h. */
#include "auto.h"
#include "auto/public/offline.h"
#include "platform.h"
#include "operations/public/cpu_caps.h"
#include "operations/public/quant_math.h"
#include "memory/public/prefetch.h"
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

/* Task 4.6.3 (gpu_vk.c): the chosen GPU's vendor / driver / subgroup-size line. Prints nothing
   when the hardware was pretended (VKLLM_AUTO_HW / VKLLM_AUTO_FAKE) or no GPU was found. */
extern void gpu_print_caps(FILE *f);

#define GIB 1073741824.0
static double gib(uint64_t b) { return (double)b / GIB; }

OfflineHost auto_offline_host(void) {
    SysMemorySnapshot ram={0};
    sys_memory_snapshot(&ram);
    OfflineHost h={0};
    h.threads=cpu_count();
    if (h.threads<1) h.threads=1;
    if (h.threads>256) h.threads=256;
    h.total_known=!!(ram.valid&SYS_MEM_HOST_TOTAL);
    h.available_known=!!(ram.valid&SYS_MEM_HOST_AVAILABLE);
    h.total=ram.host_total_bytes;
    h.available=ram.host_available_bytes;
    if (h.total_known && h.available>h.total) h.available=h.total;
    h.budget=h.available/4*3;
    h.cpu_error=kernels_cpu_check();
    return h;
}

int auto_offline_cost(const ModelMeta *meta,int threads,int context,OfflineCost *out) {
    if (!out) return 0;
    *out=(OfflineCost){0};
    ModelMemory m;
    ModelOptions o={0};
    o.gpu_device=-1; o.ctx_len=context; o.batch=64; o.preload=1; o.kv_type=KV_Q8;
    if (!meta || model_memory_estimate(meta,&o,threads,0,1,0,0,&m) || m.unknown || !m.host_peak)
        return 0;
    *out=(OfflineCost){m.host_peak,m.kv,m.kv_format};
    return 1;
}

/* Policy only. No access to hw_probe, driver state, environment or I/O.
   The caller validates the framing and device identity before normalization;
   still reject mismatched indices, contradictory success and unknown states. */
static const char *gpu_transport_error(AutoGpuTransport t) {
    switch (t) {
    case AUTO_GPU_NOT_RUN: case AUTO_GPU_REPLY: return NULL;
    case AUTO_GPU_TIMEOUT:     return "GPU helper timed out";
    case AUTO_GPU_CRASH:       return "GPU helper crashed or exited unsuccessfully";
    case AUTO_GPU_BAD_REPLY:   return "invalid GPU helper reply";
    case AUTO_GPU_IO_FAILURE:  return "GPU helper launch or I/O failed";
    case AUTO_GPU_UNAVAILABLE: return "GPU backend or helper transport unavailable";
    default:                   return "unknown GPU helper status";
    }
}

AutoGpuDecision auto_gpu_resolve(const AutoGpuPins *p, int list_gpus, const AutoGpuEvidence *e) {
    AutoGpuDecision d = {0};
    const char *why;
    d.device = -1;
    if (!p || p->layers.value < -1 || p->device.value < -1 || p->draft_layers.value < -1 ||
        (p->prefill_only.value != 0 && p->prefill_only.value != 1)) {
        d.conflict = 1; d.reason = "invalid GPU setting (layers/device must be >= -1; prefill-only must be off/on)";
        return d;
    }
    d.device = p->device.value;
    /* A listing is observational: it overrides CPU-only's discovery skip, not
       the CPU execution pin. Never authorize a plan from the list result. */
    if (list_gpus) {
        d.action = AUTO_GPU_LIST;
        d.device = -1;  /* list the whole inventory regardless of a runtime selector */
        d.reason = "explicit GPU listing; no execution paths authorized";
        if (e) {
            why = gpu_transport_error(e->transport);
            if (why || e->transport != AUTO_GPU_REPLY) {
                d.conflict = 1; d.reason = why ? why : "explicit GPU listing was not performed";
            } else if (e->q4 == AUTO_Q4_NO_DEVICE) {
                d.reason = "GPU enumeration completed; no usable device";
            } else if (e->q4 != AUTO_Q4_UNPROBED) {
                d.conflict = 1; d.reason = "GPU enumeration failed or returned non-list evidence";
            }
        }
        return d;
    }

    const int no_target = p->layers.pinned && p->layers.value == 0;
    const int prompt_only = p->prefill_only.pinned && p->prefill_only.value;
    const int draft_request = p->draft_layers.pinned && p->draft_layers.value != 0;
    if (!no_target && !prompt_only) d.candidates |= AUTO_GPU_DECODE;
    if (prompt_only || (!no_target && !p->prefill_only.pinned)) d.candidates |= AUTO_GPU_PREFILL_ONLY;
    if (draft_request || (!no_target && !prompt_only && !p->draft_layers.pinned)) d.candidates |= AUTO_GPU_DRAFT;
    if (!no_target && !prompt_only && p->layers.pinned) d.required |= AUTO_GPU_DECODE;
    if (prompt_only)   d.required |= AUTO_GPU_PREFILL_ONLY;
    if (draft_request) d.required |= AUTO_GPU_DRAFT;
    if (!d.candidates) {
        d.reason = "CPU target pinned; no explicit GPU prefill-only or draft request";
        return d;
    }
    d.action = AUTO_GPU_INSPECT;
    if (!e) { d.reason = "inspect selected GPU before choosing target, draft or memory budgets"; return d; }
    if (e->transport == AUTO_GPU_NOT_RUN) d.action = AUTO_GPU_SKIP;

    why = gpu_transport_error(e->transport);
    if (!why) {
        switch (e->q4) {
        case AUTO_Q4_UNPROBED:  why = "selected device has no Q4 result"; break;
        case AUTO_Q4_DISABLED:  why = "GPU measurement explicitly disabled; no validated device"; break;
        case AUTO_Q4_SYNTHETIC: why = "synthetic hardware is for planning only, not live execution"; break;
        case AUTO_Q4_NO_DEVICE: why = "no usable GPU found"; break;
        case AUTO_Q4_FAILED:    why = "selected GPU failed its Q4 probe; all offload barred"; break;
        case AUTO_Q4_PASSED:
            if (e->transport != AUTO_GPU_REPLY) why = "Q4 success lacks a completed helper reply";
            else if (e->device < 0 || (d.device >= 0 && d.device != e->device))
                why = "validated result does not identify the requested GPU";
            else if ((e->prefill_validated != 0 && e->prefill_validated != 1) ||
                     (unsigned)e->comparison > AUTO_GPU_FAST) why = "invalid normalized GPU evidence";
            break;
        default: why = "unknown GPU probe state"; break;
        }
    }
    if (why) {
        d.unsatisfied = d.required;
        d.conflict = d.required != 0 || (p->device.pinned && d.device >= 0);
        d.reason = why;
        return d;  /* no GPU headroom and no permitted paths, even for pinned values */
    }

    d.device = e->device;
    d.allowed = d.candidates;
    if (!e->prefill_validated) d.allowed &= ~(unsigned)AUTO_GPU_PREFILL_ONLY;
    d.unsatisfied = d.required & ~d.allowed;
    if (d.unsatisfied) {
        d.allowed = 0; d.conflict = 1;
        d.reason = "explicit prefill-only request lacks independent prefill validation";
    } else if (e->comparison == AUTO_GPU_CPU_TIMING_FAILED) {
        d.reason = "Q4 passed; CPU timing failed, so relative speed is unknown";
    } else if (e->comparison == AUTO_GPU_SLOW) {
        d.reason = "Q4 passed; GPU was slow relative to CPU, not incorrect";
    } else if (e->comparison == AUTO_GPU_FAST) {
        d.reason = "Q4 passed with a favorable CPU comparison";
    } else {
        d.reason = "Q4 passed without a CPU speed comparison";
    }
    return d;
}

/* Legacy, zero-initialized callers expressed 'unknown' as zero. A modern
   collector may explicitly report a known zero. Never cross-fill one metric
   from another (in particular RSS, private commit or iGPU heap bytes). */
static int have_ram_total(const Hardware *h) { return h->ram_total_valid || h->ram_total != 0; }
static int have_ram_avail(const Hardware *h) { return h->ram_avail_valid || h->ram_avail != 0; }
static int representable_gib(double n) { return isfinite(n) && n >= 0.0 && n < 0x1p34; }

/* The literal 'unknown' is separate from an explicit numeric zero in a
   synthetic profile. Malformed numbers are never converted into observations. */
static int profile_gib(const char *s, double *value) {
    if (!strcmp(s, "unknown")) { *value = -1; return 1; }
    char *end;
    double v = strtod(s, &end);
    if (!*s || *end || !representable_gib(v)) return 0;
    *value = v; return 1;
}

/* VKLLM_AUTO_HW: see auto.h. Returns 1 if the description was applied. */
static int hw_from_env(Hardware *h, const char *spec) {
    char buf[256]; if (strlen(spec) >= sizeof buf) return 0;
    memcpy(buf, spec, strlen(spec) + 1);
    int got_ram = 0, got_free = 0;
    double ram = -1, freeg = -1, vram = 0; int cores = 0, threads = 0, coop = -1, kind = 0;   /* kind: 0 none, 1 integrated, 2 discrete */
    for (char *tok = strtok(buf, ", "); tok; tok = strtok(NULL, ", ")) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = 0; const char *k = tok, *v = eq + 1;
        if (!strcmp(k, "ram")) { if (!profile_gib(v, &ram)) return 0; got_ram = 1; }
        else if (!strcmp(k, "free")) { if (!profile_gib(v, &freeg)) return 0; got_free = 1; }
        else if (!strcmp(k, "vram")) { if (!profile_gib(v, &vram) || vram < 0) return 0; }
        else if (!strcmp(k, "cores")) cores = atoi(v);
        else if (!strcmp(k, "threads")) threads = atoi(v);
        else if (!strcmp(k, "coop")) coop = atoi(v);
        else if (!strcmp(k, "gpu")) kind = !strcmp(v, "integrated") ? 1 : !strcmp(v, "discrete") ? 2 : 0;
    }
    if (!got_ram) return 0;
    if (!got_free) freeg = ram; /* compatibility: synthetic default, not a real observation */
    h->fake = 1;
    h->ram_total_valid = ram >= 0; h->ram_avail_valid = freeg >= 0;
    h->ram_total = h->ram_total_valid ? (uint64_t)(ram * GIB) : 0;
    h->ram_avail = h->ram_avail_valid ? (uint64_t)(freeg * GIB) : 0;
    if (cores > 0) { h->cores = cores; h->threads = threads > 0 ? threads : 2 * cores; }
    snprintf(h->cpu, sizeof h->cpu, "pretend CPU");
    h->has_gpu = kind != 0;
    memset(&h->gpu, 0, sizeof h->gpu);
    if (h->has_gpu) {
        if (kind == 1 && vram <= 0 && ram > 0) vram = ram / 2;
        snprintf(h->gpu.name, sizeof h->gpu.name, kind == 1 ? "pretend built-in GPU" : "pretend GPU");
        h->gpu.integrated = kind == 1; h->gpu.discrete = kind == 2;
        h->gpu.vram = (uint64_t)(vram * GIB); h->gpu.budget = (uint64_t)(vram * GIB * 0.92);
        h->gpu.coop = coop >= 0 ? coop : kind == 2; h->gpu.count = 1;
    }
    return 1;
}

/* Reasons for not attempting the Q4 dispatch must not look like driver failures. */
static AutoQ4State q4_initial_state(const Hardware *h) {
    const char *mode = getenv("VKLLM_AUTO_SELFTEST");
    if (h->fake) return AUTO_Q4_SYNTHETIC;
    if (!h->has_gpu) return AUTO_Q4_NO_DEVICE;
    if (mode && mode[0] == '0') return AUTO_Q4_DISABLED;
    return AUTO_Q4_UNPROBED;
}

/* Host facts and the two existing hypothetical profiles only. Must not enter Vulkan. */
static void hw_host(Hardware *h) {
    memset(h, 0, sizeof *h);
    SysMemorySnapshot mem;
    sys_memory_snapshot(&mem);
    h->ram_total_valid = !!(mem.valid & SYS_MEM_HOST_TOTAL);
    h->ram_avail_valid = !!(mem.valid & SYS_MEM_HOST_AVAILABLE);
    h->ram_total = h->ram_total_valid ? mem.host_total_bytes : 0;
    h->ram_avail = h->ram_avail_valid ? mem.host_available_bytes : 0;
    h->cores = cpu_count(); h->threads = cpu_threads();
    cpu_brand(h->cpu, sizeof h->cpu);
    h->isa = cpu_isa_name();
    const char *hwenv = getenv("VKLLM_AUTO_HW");
    if (hwenv && hw_from_env(h, hwenv)) { h->st.q4_state = AUTO_Q4_SYNTHETIC; return; }
    const char *fake = getenv("VKLLM_AUTO_FAKE");   /* older test hook: "VRAM_GB,RAM_GB" (VRAM 0 = no GPU) pretends to be another PC */
    if (fake) {
        double v = 0, r = 0;
        if (sscanf(fake, "%lf,%lf", &v, &r) == 2 && representable_gib(r) && representable_gib(v)) {
            h->ram_total_valid = h->ram_avail_valid = 1;
            h->fake = 1;
            h->ram_total = (uint64_t)(r * GIB); h->ram_avail = (uint64_t)(r * GIB * 0.8);
            h->has_gpu = v > 0;
            if (h->has_gpu) { memset(&h->gpu, 0, sizeof h->gpu); snprintf(h->gpu.name, sizeof h->gpu.name, "pretend GPU"); h->gpu.discrete = 1; h->gpu.vram = (uint64_t)(v * GIB); h->gpu.budget = (uint64_t)(v * GIB * 0.92); h->gpu.coop = 1; h->gpu.count = 1; }
        }
    }
}

int auto_forecast_host(const AutoGpuPins *pins, AutoGpuCollection *out) {
    if (!out || !pins) return -1;
    memset(out, 0, sizeof *out);
    hw_host(&out->hw);
    out->hw.has_gpu = 0;
    memset(&out->hw.gpu, 0, sizeof out->hw.gpu);
    out->hw.gpu.index = out->evidence.device = out->result.selected = -1;
    AutoGpuDecision initial=auto_gpu_resolve(pins,0,NULL);
    out->evidence.q4 = out->hw.fake ? AUTO_Q4_SYNTHETIC :
        initial.action==AUTO_GPU_SKIP ? AUTO_Q4_UNPROBED : AUTO_Q4_DISABLED;
    out->hw.st.q4_state = out->evidence.q4;
    out->hw.forbid_auto_draft = 1;
    out->decision = auto_gpu_resolve(pins, 0, &out->evidence);
    if (out->decision.candidates)
        out->decision.reason = out->decision.conflict ?
            "offline forecast cannot validate the explicitly requested GPU route or device" :
            "offline forecast uses a CPU scenario; GPU routes not inspected";
    return 0;
}

void hw_probe(Hardware *h, int gpu_device) {
    hw_host(h);
    if (!h->fake) h->has_gpu = gpu_probe(gpu_device, &h->gpu);
    h->st.q4_state = q4_initial_state(h);
}

void hw_print(const Hardware *h, FILE *f) {
    fprintf(f, "  CPU   %s%s%d cores / %d threads, %s\n", h->cpu, h->cpu[0] ? ", " : "", h->cores, h->threads, h->isa);
    fprintf(f, "  RAM   ");
    if (have_ram_total(h)) fprintf(f, "%.1f GiB total", gib(h->ram_total));
    else fprintf(f, "total unknown");
    if (have_ram_avail(h)) fprintf(f, ", %.1f GiB available", gib(h->ram_avail));
    else fprintf(f, ", available unknown");
#ifdef __APPLE__
    if (!h->fake && have_ram_avail(h)) fprintf(f, " (Mach estimate)");
#endif
    fprintf(f, "%s\n", h->fake ? " (simulated)" : "");
#ifdef __APPLE__
    if (!h->fake && !h->has_gpu) {
        fprintf(f, "  GPU   CPU execution only (no active GPU backend)\n");
        return;
    }
#endif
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
/* CPU weight bytes per second in GB/s; zero if allocation or the clock made measurement unavailable. */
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
        if (!isfinite(dt) || dt <= 0) { n = 0; break; }
        if (pass == 0) { slow = dt * 4 > 0.08; continue; }
        t[n++] = dt;
        if (slow) break;
    }
    qsort(t, (size_t)n, sizeof t[0], st_cmp);
    double r = n > 0 ? (double)bytes / t[n / 2] / 1e9 : 0;
    aligned_free(buf); aligned_free(x); aligned_free(xq); aligned_free(xd); aligned_free(c);
    return r;
}
int auto_selftest_wanted(const Hardware *h) {
    const char *e = getenv("VKLLM_AUTO_SELFTEST");
    if (q4_initial_state(h) != AUTO_Q4_UNPROBED) return 0;
    if (e && e[0] == '2') return 1;
    return h->gpu.integrated && !h->gpu.coop;
}
void auto_selftest(Hardware *h) {
    AutoSelfTest *st = &h->st;
    memset(st, 0, sizeof *st);
    st->q4_state = q4_initial_state(h);
    if (st->q4_state != AUTO_Q4_UNPROBED) return;
    double t0 = now_sec();
    size_t one = (size_t)ST_ROWS * qmat_row_bytes(WT_Q4, ST_COLS);
    /* Legacy in-process measurement, removed from startup in 4.8.7. A zero
       or unavailable reading cannot justify its temporary weight allocations. */
    uint64_t capacity = one ? h->ram_avail / 16u / one : 0;
    if (!have_ram_avail(h) || capacity < 4) {
        snprintf(st->err, sizeof st->err, "insufficient or unknown available RAM for measurement");
        return; /* not attempted; not a Q4 correctness failure */
    }
    int nmats = capacity > 13 ? 13 : (int)capacity;
    double g = 0;
    st->gpu_rc = gpu_selftest(h->gpu.index >= 0 ? h->gpu.index : -1, nmats, &g, st->err, (int)sizeof st->err);
    if (st->gpu_rc != GPU_PROBE_OK) {
        st->q4_state = AUTO_Q4_FAILED;
        if (!st->err[0]) snprintf(st->err, sizeof st->err, "GPU probe returned %d", st->gpu_rc);
        return;  /* retain the GPU reason and exact code; no speed, no CPU comparison */
    }
    if (!isfinite(g) || g <= 0) {
        st->q4_state = AUTO_Q4_FAILED; st->gpu_rc = GPU_PROBE_TIMING;
        snprintf(st->err, sizeof st->err, "GPU probe returned no finite positive rate"); return;
    }
    st->q4_state = AUTO_Q4_PASSED; st->gpu_gbs = g;
    double c = st_cpu(nmats);
    st->ms = (now_sec() - t0) * 1e3;
    if (!isfinite(c) || c <= 0) {
        snprintf(st->err, sizeof st->err, "CPU allocation or timing unavailable"); return;
    }
    st->cpu_gbs = c; st->ran = 1;
}
#define ST_WIN 1.2   /* the GPU must read at least this much faster than the CPU to be taken */

/* Parent-side collection only; never call the legacy hw_probe/auto_selftest here.
   PROBE includes its own complete catalog and verifies identity on reopen in the
   child. Thus no list-then-probe race, repeated budget, or cross-child index join. */
static AutoGpuTransport helper_transport(GpuHelperStatus s) {
    switch (s) {
    case GPU_HELPER_OK: return AUTO_GPU_REPLY;
    case GPU_HELPER_TIMEOUT: return AUTO_GPU_TIMEOUT;
    case GPU_HELPER_CRASH: case GPU_HELPER_BAD_EXIT: return AUTO_GPU_CRASH;
    case GPU_HELPER_LIMIT: case GPU_HELPER_PROTOCOL: return AUTO_GPU_BAD_REPLY;
    case GPU_HELPER_UNAVAILABLE: return AUTO_GPU_UNAVAILABLE;
    default: return AUTO_GPU_IO_FAILURE;
    }
}

static const char *result_label(GpuResultKind k) {
    switch (k) {
    case GPU_RESULT_LISTED: return "catalog";
    case GPU_RESULT_Q4_OK: return "Q4 passed";
    case GPU_RESULT_NO_DEVICE: return "no matching device";
    case GPU_RESULT_NO_BACKEND: return "no backend";
    case GPU_RESULT_DRIVER_ERROR: return "driver error";
    case GPU_RESULT_Q4_FAILED: return "Q4 failed";
    case GPU_RESULT_LIMIT: return "catalog exceeded limit";
    default: return "no semantic result";
    }
}

/* Matched CPU sample is optional. In particular the early startup caller must
   not time the legacy CPU kernel before pool_init, or compare its usual 13
   matrices with the helper's fixed four. Slow is not a correctness failure. */
static void compare_sample(const AutoGpuCpuSample *cpu, AutoGpuCollection *o) {
    if (!cpu || cpu->state == AUTO_CPU_UNMEASURED || cpu->pool_threads <= 0 ||
        cpu->matrices != GPU_HELPER_Q4_MATRICES) return;
    if (cpu->state != AUTO_CPU_MEASURED || !isfinite(cpu->gbs) || cpu->gbs <= 0) {
        o->evidence.comparison = AUTO_GPU_CPU_TIMING_FAILED;
        return;
    }
    o->hw.st.cpu_gbs = cpu->gbs;
    o->hw.st.ran = 1;
    o->evidence.comparison = o->result.q4_gbs / cpu->gbs > ST_WIN ? AUTO_GPU_FAST : AUTO_GPU_SLOW;
}

static void publish_target_gpu(AutoGpuCollection *o) {
    const GpuHelperResult *r = &o->result;
    const GpuCatalogDevice *dev = &r->devices.dev[r->selected]; /* strictly decoded raw index */
    GpuInfo *g = &o->hw.gpu;
    g->index = dev->raw_index;
    g->discrete = dev->kind == 2;
    g->integrated = dev->kind == 1;
    g->coop = (int)dev->coop;
    g->vram = dev->vram; g->budget = dev->budget;
    for (int i = 0; i < r->devices.count; ++i)
        g->count += r->devices.dev[i].usable_index >= 0;
    memcpy(g->name, dev->name, sizeof g->name);
    o->hw.has_gpu = 1;
}

int auto_ops_candidate(int device, AutoGpuCollection *gpu) {
    AutoGpuPins pins={{1,1},{device,device>=0},{0,1},{0,1}};
    if (auto_gpu_collect(&pins,0,now_sec()+10,NULL,gpu)) return -1;
    int i=gpu->result.selected;
    if (gpu->decision.conflict || !(gpu->decision.allowed&AUTO_GPU_DECODE) ||
        gpu->evidence.transport!=AUTO_GPU_REPLY || gpu->payload!=AUTO_PAYLOAD_VALID ||
        gpu->result.kind!=GPU_RESULT_Q4_OK || i<0 || i>=gpu->result.devices.count ||
        !gpu_open_identity_valid(i,&gpu->result.devices.dev[i])) return -1;
    return i;
}

int auto_gpu_collect(const AutoGpuPins *pins, int list_gpus, double deadline_s,
                     const AutoGpuCpuSample *cpu, AutoGpuCollection *o) {
    if (!o) return -1;
    memset(o, 0, sizeof *o);
    o->evidence.device = o->result.selected = o->hw.gpu.index = -1;
    o->result.q4_rc = GPU_HELPER_Q4_NOT_RUN;
    o->decision = auto_gpu_resolve(pins, list_gpus, NULL);
    if (!pins || !isfinite(deadline_s) || (list_gpus != 0 && list_gpus != 1)) {
        o->decision.conflict = 1; o->decision.reason = "invalid Auto GPU collector arguments";
        snprintf(o->diagnostic, sizeof o->diagnostic, "%s", o->decision.reason);
        return -1;
    }
    hw_host(&o->hw);
    if (o->hw.fake) {
        o->simulated_gpu = o->hw.gpu;
        /* Even a hypothetical GPU must never reach a real pull/load budget. */
        o->hw.has_gpu = 0;
        memset(&o->hw.gpu, 0, sizeof o->hw.gpu);
        o->evidence.q4 = AUTO_Q4_SYNTHETIC;
    }
    o->hw.gpu.index = -1;
    if (!o->decision.conflict && o->decision.action != AUTO_GPU_SKIP && !o->hw.fake) {
        const char *setting = getenv("VKLLM_AUTO_SELFTEST");
        if (o->decision.action != AUTO_GPU_LIST && setting && setting[0] == '0') {
            /* LIST is observational and does not require or perform Q4 timing. */
            o->evidence.q4 = AUTO_Q4_DISABLED;
        } else {
            double start = now_sec(), left_ms = (deadline_s - start) * 1000.0;
            if (!isfinite(start) || !(left_ms >= 1.0)) {
                o->deadline_expired = 1; o->evidence.transport = AUTO_GPU_TIMEOUT;
            } else {
                int ms = left_ms >= INT_MAX ? INT_MAX : (int)left_ms; /* floor, never extend */
                GpuHelperReply wire = {0};
                o->mode = list_gpus ? GPU_HELPER_LIST : GPU_HELPER_PROBE;
                o->helper_attempted = 1;
                o->helper_status = gpu_helper_run(o->mode, o->decision.device, ms, &wire);
                o->child_code = wire.child_code;
                o->evidence.transport = helper_transport(o->helper_status);
                if (o->helper_status == GPU_HELPER_OK) {
                    if (backend_probe_decode(o->mode, o->decision.device, wire.payload, wire.len, &o->result)) {
                        o->payload = AUTO_PAYLOAD_INVALID;
                        o->evidence.transport = AUTO_GPU_BAD_REPLY;
                    } else {
                        const GpuHelperResult *r = &o->result;
                        o->payload = AUTO_PAYLOAD_VALID;
                        o->evidence.device = r->selected;
                        switch (r->kind) {
                        case GPU_RESULT_LISTED: o->evidence.q4 = AUTO_Q4_UNPROBED; break;
                        case GPU_RESULT_NO_DEVICE: o->evidence.q4 = AUTO_Q4_NO_DEVICE; break;
                        case GPU_RESULT_Q4_OK:
                            if (r->selected >= 0 && r->selected < r->devices.count &&
                                gpu_open_identity_valid(r->selected, &r->devices.dev[r->selected]))
                                o->evidence.q4 = AUTO_Q4_PASSED;
                            else o->evidence.transport = AUTO_GPU_BAD_REPLY;
                            break;
                        default: o->evidence.q4 = AUTO_Q4_FAILED; break;
                        }
                    }
                }
                double end = now_sec();
                if (!isfinite(end) || end < start || end >= deadline_s || o->helper_status == GPU_HELPER_TIMEOUT) {
                    o->deadline_expired = 1;
                    /* Preserve raw transport, payload and semantic result for diagnosis;
                       do not replace a known crash/malformed reply by generic timeout. */
                    if (o->evidence.transport == AUTO_GPU_REPLY) o->evidence.transport = AUTO_GPU_TIMEOUT;
                }
                if (isfinite(end) && end >= start) o->hw.st.ms = (end - start) * 1000.0;
            }
        }
    }
    if (gpu_transport_error(o->evidence.transport)) o->evidence.q4 = AUTO_Q4_FAILED;
    o->hw.st.q4_state = o->evidence.q4;
    o->hw.st.gpu_rc = o->result.q4_rc; /* NOT_RUN when no attempted Q4 result */
    if (o->evidence.q4 == AUTO_Q4_PASSED) {
        o->hw.st.gpu_gbs = o->result.q4_gbs;
        compare_sample(cpu, o);
    }
    o->decision = auto_gpu_resolve(pins, list_gpus, &o->evidence);
    if (!o->decision.conflict && (o->decision.allowed & AUTO_GPU_DECODE))
        publish_target_gpu(o);
    if (!o->helper_attempted && o->decision.action==AUTO_GPU_SKIP &&
        pins->layers.pinned && pins->layers.value==0 && !o->decision.conflict)
        snprintf(o->diagnostic,sizeof o->diagnostic,"CPU-only configuration selected. GPU probe skipped.");
    else if (!o->helper_attempted)
        snprintf(o->diagnostic,sizeof o->diagnostic,"%s; GPU probe not attempted",o->decision.reason);
    else snprintf(o->diagnostic, sizeof o->diagnostic,
                  "%s; %s; requested_raw=%d, selected_raw=%d, catalog=%d, Q4 rc=%d",
                  o->decision.reason, result_label(o->result.kind), list_gpus ? -1 : pins->device.value,
                  o->result.selected, o->result.devices.count, o->result.q4_rc);
    if (o->evidence.q4 == AUTO_Q4_FAILED || o->evidence.comparison == AUTO_GPU_CPU_TIMING_FAILED)
        snprintf(o->hw.st.err, sizeof o->hw.st.err, "%s: %s", o->decision.reason, result_label(o->result.kind));
    return 0;
}

void auto_gpu_compare_cpu(const AutoGpuPins *pins, AutoGpuCollection *o, int initialized_threads) {
    if (!pins || !o || initialized_threads <= 0 || o->decision.conflict ||
        o->evidence.transport != AUTO_GPU_REPLY || o->evidence.q4 != AUTO_Q4_PASSED) return;
    size_t one = (size_t)ST_ROWS * qmat_row_bytes(WT_Q4, ST_COLS);
    if (!one || !have_ram_avail(&o->hw) || o->hw.ram_avail / 16u / one < GPU_HELPER_Q4_MATRICES) {
        snprintf(o->hw.st.err, sizeof o->hw.st.err, "insufficient or unknown host headroom for matched sample");
        return;
    }
    AutoGpuCpuSample cpu = {AUTO_CPU_MEASURED, GPU_HELPER_Q4_MATRICES, initialized_threads, st_cpu(GPU_HELPER_Q4_MATRICES)};
    compare_sample(&cpu, o);
    o->decision = auto_gpu_resolve(pins, 0, &o->evidence);
    snprintf(o->diagnostic, sizeof o->diagnostic, "%s; selected_raw=%d; Q4 rc=%d", o->decision.reason,
             o->result.selected, o->result.q4_rc);
    if (o->evidence.comparison == AUTO_GPU_CPU_TIMING_FAILED)
        snprintf(o->hw.st.err, sizeof o->hw.st.err, "matched CPU sample unavailable");
}

enum { TIER_CPU, TIER_IGPU, TIER_SMALL, TIER_MID, TIER_HIGH, TIER_HUGE };
static int tier_of(const Hardware *h) {
    /* All capacity, model selection and draft recommendations share this admission gate. */
    if (!h->has_gpu || h->st.q4_state == AUTO_Q4_FAILED) return TIER_CPU;
    double v = gib(h->gpu.vram);
    if (h->gpu.integrated) return TIER_IGPU;
    return v < 6 ? TIER_SMALL : v < 14 ? TIER_MID : v < 22 ? TIER_HIGH : TIER_HUGE;
}
static const char *tier_name(int t) {
    static const char *n[] = {"no GPU", "built-in GPU (shares the RAM)", "small GPU (under 6 GB)", "8-12 GB VRAM", "16 GB VRAM", "24 GB+ VRAM"};
    return n[t];
}

_Static_assert(sizeof(AutoPlan) <= 40 * 1024, "keep stack-allocated AutoPlan within its budget");

/* The first failure invalidates the entire plan; later additions cannot revive a prefix. Keep
   both counts safe even for legacy readers that only iterate them (write_ini also indexes by n). */
static void plan_fail(AutoPlan *p, const char *diagnostic) {
    if (p->error) return;
    p->error = p->tier = diagnostic;
    p->n = p->nnotes = 0;
}

/* Return bytes actually stored, never snprintf's would-have-written length: callers that
   append with this count always leave a valid buffer and at least one byte for the NUL. */
static size_t plan_fmt(AutoPlan *p, char *dst, size_t cap, const char *fmt, ...) {
    if (p->error) { dst[0] = 0; return 0; }
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(dst, cap, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap) {
        dst[0] = 0;
        plan_fail(p, "incomplete Auto plan: formatted setting or explanation did not fit");
        return 0;
    }
    return (size_t)n;
}

static void add(AutoPlan *p, const char *key, const char *val, int is_str, const char *why) {
    if (p->error) return;
    /* Require registry spelling, so write_ini and auto_apply agree about uniqueness
       (the CLI accepts aliases, but the planner must not emit them as independent keys). */
    if (!*key || strspn(key, "abcdefghijklmnopqrstuvwxyz0123456789_") != strlen(key)) {
        plan_fail(p, "incomplete Auto plan: noncanonical setting key"); return;
    }
    for (int i = 0; i < p->n; ++i) if (!strcmp(key, p->item[i].key)) {
        plan_fail(p, "incomplete Auto plan: duplicate setting key"); return;
    }
    if (p->n >= AUTO_MAX_ITEMS) { plan_fail(p, "incomplete Auto plan: item capacity exceeded"); return; }
    AutoItem *it = &p->item[p->n];
    size_t k = strlen(key), v = strlen(val), w = strlen(why);
    if (k >= sizeof it->key || v >= sizeof it->val || w >= sizeof it->why) {
        plan_fail(p, "incomplete Auto plan: setting key, value or explanation is too long"); return;
    }
    memcpy(it->key, key, k + 1); memcpy(it->val, val, v + 1); memcpy(it->why, why, w + 1);
    it->is_str = is_str; it->origin = AUTO_SRC_RULE;
    ++p->n;
}
static void addi(AutoPlan *p, const char *key, int v, const char *why) { char b[24]; plan_fmt(p, b, sizeof b, "%d", v); add(p, key, b, 0, why); }
static void addb(AutoPlan *p, const char *key, int v, const char *why) { add(p, key, v ? "on" : "off", 0, why); }
static void note(AutoPlan *p, const char *fmt, ...) {
    if (p->error) return;
    if (p->nnotes >= AUTO_MAX_NOTES) { plan_fail(p, "incomplete Auto plan: note capacity exceeded"); return; }
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(p->notes[p->nnotes], sizeof p->notes[0], fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof p->notes[0]) { plan_fail(p, "incomplete Auto plan: note did not fit"); return; }
    ++p->nnotes;
}

/* Memory accounting. RAM needed = preloaded weights + (built-in GPU: its copy of the weights; its cache is always 0 here) + the Engram
   table kept in the OS file cache + the key/value cache + OS_GB for Windows and the other programs. It must fit in the smaller of
   (total RAM - OS_GB) and the free RAM now (the free RAM is already net of what the OS uses, so OS_GB is not subtracted twice).
   When it does not fit, things are turned off in this order, the cheapest loss first, until it does:
   Engram cache, the built-in GPU's weight copy (the GPU is not used), f16 key/value cache (q8), context (8192, then 4096), preload. */
#define OS_GB 4.0
#define CTX_DEFAULT 16384
#define Q8_KV_RATIO 0.53   /* a q8 row is 34 bytes for every 64 f16 bytes */

/* Existing coarse KV estimate from one validated view. Counts every attention
   layer at nominal geometry/full context; sliding, shared or tensor-specific
   geometry and other allocations need the later per-model budget. */
static double kv_f16_per_pos(const ModelMeta *meta) {
    const VkllmHeader *hd = model_meta_header(meta);
    int n = 0;
    for (int l = 0; l < hd->cfg[C_LAYERS]; ++l)
        n += hd->layer_types[l] == 1 || hd->layer_types[l] == 2;
    return (double)n * 4.0 * hd->cfg[C_KV_HEADS] * hd->cfg[C_HEAD_DIM];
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

/* The loader uses the embedding as lm_head when its distinct matrix is absent. */
static int dense_is_q8(const ModelMeta *meta) {
    const VkllmTensor *t = model_meta_find(meta, "lm_head.weight");
    if (!t) t = model_meta_find(meta, "embed_tokens.weight");
    return t && t->type == WT_Q8;
}

typedef struct {
    ModelOptions o;
    int threads, slots, prefix, gpu_layers;
} AutoCandidate;

static int auto_sum(uint64_t *dst, uint64_t n) {
    if (n > UINT64_MAX - *dst) return -1;
    *dst += n;
    return 0;
}
static int auto_fixed(AutoOrigin a) { return a >= AUTO_SRC_PROFILE; }

static const char *fit_name(AutoFit f) {
    switch (f) {
    case AUTO_FIT_FEASIBLE: return "feasible from planned bytes and current host availability";
    case AUTO_FIT_INFEASIBLE: return "infeasible under the reported capacity";
    case AUTO_FIT_UNSUPPORTED: return "unsupported options or model geometry";
    default: return "unverified (one or more costs or budgets are unknown)";
    }
}

static AutoFit price_plan(const Hardware *h, const ModelMeta *meta, const ModelMeta *external,
                          const AutoInputs *in, const AutoCandidate *v, AutoCosts *c) {
    memset(c,0,sizeof *c);
    c->available_known = have_ram_avail(h);
    c->capacity_known = have_ram_total(h);
    c->host_available = h->ram_avail;
    c->host_capacity = h->ram_total;
    c->threads = v->threads;
    c->context = v->o.ctx_len;
    c->measured_threads = in->calibration_threads>0 && v->threads==in->calibration_threads &&
        !v->gpu_layers && !v->o.draft_gpu_layers;
    c->drop_repack_experts = in->model.repack_experts && !v->o.repack_experts;
    c->prompt_gpu_layers = v->gpu_layers;
    c->decode_gpu_layers = v->o.gpu_prefill_only ? 0 : v->gpu_layers;
    c->requested_gpu = v->gpu_layers > 0 || v->o.draft_gpu_layers != 0;
    const VkllmHeader *hdr = model_meta_header(meta);
    const int32_t *cfg = hdr->cfg;
    const GpuCatalogDevice *dev = in->device;
    c->shared_pool = c->requested_gpu && ((dev ? dev->kind != 2 : !h->gpu.discrete));
    uint64_t vram = dev ? dev->vram : h->gpu.vram;
    uint64_t budget = dev ? dev->budget : h->gpu.budget;
    if (c->requested_gpu) c->device_ceiling = vram && budget ? (vram<budget?vram:budget) : (vram?vram:budget);
    if (c->requested_gpu && (cfg[C_HEAD_DIM]>512 || cfg[C_LIN_DK]>512 || cfg[C_LIN_DV]>256 ||
        cfg[C_IDX_DIM]>512 || cfg[C_EXPERTS]>1024 || cfg[C_HC]>8)) return c->fit=AUTO_FIT_UNSUPPORTED;
    if (c->requested_gpu && (v->o.kv_sparse_pages>0 || (v->o.kv_ssd && v->o.kv_ssd[0])))
        return c->fit=AUTO_FIT_UNSUPPORTED;
    if (v->o.gpu_prefill_only && (v->gpu_layers!=cfg[C_LAYERS] || cfg[C_IDX_DIM]>0 ||
            cfg[C_FAMILY]==FAMILY_INKLING2 || (auto_fixed(in->kv.origin) && in->kv.value>0)))
        return c->fit=AUTO_FIT_UNSUPPORTED;
    ModelOptions o=v->o;
    const int solo=o.solospec && o.solospec[0];
    if ((solo && (cfg[C_FAMILY]==FAMILY_INKLING2 || o.kv_sparse_pages>0 ||
          (o.kv_ssd&&o.kv_ssd[0]) || (o.draft_model&&o.draft_model[0]) ||
          (v->gpu_layers>0 && !o.gpu_prefill_only))) ||
        (cfg[C_FAMILY]==FAMILY_INKLING2 && (o.kv_sparse_pages>0 || (o.kv_ssd&&o.kv_ssd[0]))))
        return c->fit=AUTO_FIT_UNSUPPORTED;
    if (external) { o.mtp=0; o.draft_model=NULL; }
    else if (o.draft_model && o.draft_model[0]) o.mtp=0; /* DFlash replaces it */
    ModelMemory *m=&c->bytes;
    if (model_memory_estimate(meta,&o,v->threads,v->gpu_layers,v->slots,in->server_snapshots&&v->prefix,in->vision,m))
        return c->fit=AUTO_FIT_UNSUPPORTED;
    c->prompt_gpu_layers=m->gpu_layers;
    c->decode_gpu_layers=v->o.gpu_prefill_only?0:m->gpu_layers;
    if (auto_fixed(in->kv.origin) && in->kv.value>0 && m->kv_format != in->kv.value && m->kv_attention)
        return c->fit=AUTO_FIT_UNSUPPORTED;
    if (external) {
        ModelOptions draft=o;
        draft.gpu_layers=o.draft_gpu_layers;
        draft.gpu_prefill_only=0; draft.mtp=0; draft.gpu_head=0; draft.draft_model=NULL;
        draft.dflash_block=0; draft.control_vector=NULL; draft.kv_sparse_pages=0; draft.kv_ssd=NULL;
        int layers = model_meta_header(external)->cfg[C_LAYERS];
        int dgpu = draft.gpu_layers < 0 ? layers : draft.gpu_layers;
        ModelMemory dm={0};
        if (dgpu>layers || model_memory_estimate(external,&draft,v->threads,dgpu,1,0,0,&dm))
            return c->fit=AUTO_FIT_UNSUPPORTED;
        m->draft=dm.host_peak;
        m->draft_mapped=dm.mapped;
        m->draft_gpu_layers=dgpu;
        m->unknown |= dm.unknown;
        /* CPU draft load overlaps the entire live target. Charge target
           verification scratch and the draft logit buffer as runtime storage. */
        int dv = model_meta_header(external)->cfg[C_VOCAB], tv = cfg[C_VOCAB];
        uint64_t logits=(uint64_t)(dv > tv ? dv : tv)*(SPEC_MAX+2)*4;
        if (auto_sum(&m->host_peak,dm.host_peak) || auto_sum(&m->host_peak,logits) ||
            auto_sum(&m->device,dm.device) || auto_sum(&m->device_growth,dm.device_growth) ||
            auto_sum(&m->staging,dm.staging) || auto_sum(&m->device_kv_initial,dm.device_kv_initial)) return c->fit=AUTO_FIT_UNSUPPORTED;
    } else if (o.draft_model && o.draft_model[0]) {
        int ds = model_memory_dflash(meta,o.draft_model,&o,v->threads,m);
        if (ds!=0) return c->fit=AUTO_FIT_UNSUPPORTED;
        if (o.draft_gpu_layers) m->unknown |= MODEL_MEM_DEVICE;
    }
    if (c->requested_gpu) {
        m->unknown |= MODEL_MEM_DEVICE;
        /* Each separately opened discrete target or external draft can have
           upload staging. A DFlash sidecar shares the target's device. Reserve
           default grouped-expert staging where the pool may be constructed. */
        if (!c->shared_pool) {
            unsigned copies=(unsigned)(v->gpu_layers>0)+(unsigned)(m->draft_gpu_layers>0);
            if (!copies) copies=1;
            uint64_t stage=(uint64_t)copies*(64u<<20);
            if (v->gpu_layers && o.gpu_expert_cache!=0 && cfg[C_EXPERTS]>0)
                stage+=(256u<<20)+6u*255u;
            if (m->draft_gpu_layers && o.gpu_expert_cache!=0 && external &&
                model_meta_header(external)->cfg[C_EXPERTS]>0) stage+=(256u<<20)+6u*255u;
            if (auto_sum(&m->host_peak,stage) || auto_sum(&m->staging,stage))
                return c->fit=AUTO_FIT_UNSUPPORTED;
        }
    }
    unsigned required=in->admission?in->admission->required:0;
    if (c->requested_gpu && !(required&(AUTO_GPU_DECODE|AUTO_GPU_PREFILL_ONLY|AUTO_GPU_DRAFT))) {
        ModelOptions cpu=o; cpu.gpu_layers=0; cpu.gpu_prefill_only=0; cpu.draft_gpu_layers=0;
        /* The same Model may recover after CPU arenas and DFlash scratch
           were allocated at the larger GPU-grouped batch. */
        if (m->batch_rows-1>cpu.batch) cpu.batch=m->batch_rows-1;
        ModelMemory fb;
        if (model_memory_estimate(meta,&cpu,v->threads,0,v->slots,in->server_snapshots&&v->prefix,in->vision,&fb))
            return c->fit=AUTO_FIT_UNSUPPORTED;
        if (external) {
            ModelMemory fd; ModelOptions cd=cpu;
            cd.batch=o.batch; cd.gpu_head=0; cd.kv_sparse_pages=0; cd.kv_ssd=NULL;
            cd.control_vector=NULL;
            if (model_memory_estimate(external,&cd,v->threads,0,1,0,0,&fd) ||
                auto_sum(&fb.host_peak,fd.host_peak) ||
                auto_sum(&fb.host_peak,(uint64_t)model_meta_header(external)->cfg[C_VOCAB]*(SPEC_MAX+2)*4))
                return c->fit=AUTO_FIT_UNSUPPORTED;
        } else if (o.draft_model && o.draft_model[0] && model_memory_dflash(meta,o.draft_model,&cpu,v->threads,&fb))
            return c->fit=AUTO_FIT_UNSUPPORTED;
        m->host_fallback_peak=fb.host_peak;
    }
    uint64_t device_peak=m->device;
    if (auto_sum(&device_peak,m->device_growth)) return c->fit=AUTO_FIT_UNSUPPORTED;
    c->device_peak=device_peak;
    c->primary_pool=m->host_peak;
    if (c->shared_pool && auto_sum(&c->primary_pool,device_peak)) return c->fit=AUTO_FIT_UNSUPPORTED;
    /* On optional upload failure CPU allocations may overlap the partial
       device allocations. Do not assume they disappeared. */
    c->fallback_pool=m->host_fallback_peak;
    if (c->requested_gpu && m->host_fallback_peak) {
        if (auto_sum(&c->fallback_pool,m->staging) || (c->shared_pool && auto_sum(&c->fallback_pool,device_peak)))
            return c->fit=AUTO_FIT_UNSUPPORTED;
    }
    uint64_t check=c->primary_pool>c->fallback_pool?c->primary_pool:c->fallback_pool;
    c->shared_peak=check;
    uint64_t room = c->available_known ? c->host_available : c->host_capacity;
    if (c->capacity_known && c->host_capacity<room) room=c->host_capacity;
    if ((c->available_known || c->capacity_known) && check>room) return c->fit=AUTO_FIT_INFEASIBLE;
    if (c->device_ceiling && device_peak>c->device_ceiling) return c->fit=AUTO_FIT_INFEASIBLE;
    if (!c->available_known || !c->capacity_known ||
        (m->unknown & ~(unsigned)MODEL_MEM_DISK)) return c->fit=AUTO_FIT_UNKNOWN;
    return c->fit=AUTO_FIT_FEASIBLE;
}
static int experts_explicit(const AutoInputs *in) {
    return auto_fixed(in->experts_origin) && in->model.gpu_experts >= 0;
}
static int expert_cache_explicit(const AutoInputs *in) {
    return auto_fixed(in->expert_cache_origin) && in->model.gpu_expert_cache >= 0;
}
static AutoFit shrink_plan(const Hardware *h,const ModelMeta *meta,const ModelMeta *draft,
                           const AutoInputs *in, AutoCandidate *v, AutoCosts *cost) {
    /* Required capacity and explicit quality choices survive until a concrete
       conflict. Cheap optional residency and copies go before context. */
    for (int step=0; step<40; ++step) {
        AutoFit f=price_plan(h,meta,draft,in,v,cost);
        if (f==AUTO_FIT_FEASIBLE || f==AUTO_FIT_UNSUPPORTED) return f;
        int pressure=f==AUTO_FIT_INFEASIBLE;
        int missing=!cost->available_known;
        if (!pressure && !missing) return f;  /* e.g. independently admitted device, unknown incremental heap */
        if (v->o.preload && !auto_fixed(in->preload.origin)) v->o.preload=0;
        else if (!v->o.engram_direct && !auto_fixed(in->engram.origin)) v->o.engram_direct=1;
        else if (v->o.repack_experts && in->repack_experts_origin < AUTO_SRC_CLI) v->o.repack_experts=0;
        else if (v->o.gpu_expert_cache && !expert_cache_explicit(in)) v->o.gpu_expert_cache=0;
        else if (v->o.gpu_experts && !experts_explicit(in)) v->o.gpu_experts=0;
        else if (v->o.repack && !auto_fixed(in->repack_origin)) v->o.repack=0;
        else if (v->o.fast_scores && !auto_fixed(in->fast_origin)) v->o.fast_scores=0;
        else if (v->slots>1 && !auto_fixed(in->slots.origin)) v->slots=1;
        else if (in->server_snapshots && v->prefix && !auto_fixed(in->prefix_origin) &&
                 !(v->slots>1 && auto_fixed(in->slots.origin))) v->prefix=0;
        else if (v->o.mtp && !auto_fixed(in->mtp_origin)) v->o.mtp=0;
        else if (pressure && v->o.batch>SPEC_MAX+1 && v->o.batch>in->decision_min_batch &&
                 !auto_fixed(in->batch.origin)) {
            int k=v->o.batch/2, min=in->decision_min_batch>SPEC_MAX+1?in->decision_min_batch:SPEC_MAX+1;
            v->o.batch=k>min?k:min;
        } else if (pressure && v->threads>1 && !in->pool_fixed && !auto_fixed(in->threads_origin)) v->threads=(v->threads+1)/2;
        else if (pressure && !v->o.gpu_prefill_only && v->o.kv_type == -1 && !auto_fixed(in->kv.origin)) {
            AutoCandidate q8=*v; AutoCosts oct;
            q8.o.kv_type=KV_Q8;
            if (price_plan(h,meta,draft,in,&q8,&oct)!=AUTO_FIT_UNSUPPORTED && oct.bytes.kv_format==KV_Q8)
                v->o.kv_type=KV_Q8;
            else if (v->o.ctx_len>4096 && !auto_fixed(in->context.origin))
                v->o.ctx_len=v->o.ctx_len>8192?8192:4096;
            else return f;
        } else if (pressure && v->o.ctx_len>4096 && !auto_fixed(in->context.origin))
            v->o.ctx_len=v->o.ctx_len>8192?8192:4096;
        else return f;
    }
    return cost->fit=AUTO_FIT_UNSUPPORTED;
}

/* Price optional MoE residency only after choosing the route. Never shrink
   context, reduce dense offload or discard a host allocation to buy a cache. */
static void plan_hot_cache(const Hardware *h,const ModelMeta *meta,const ModelMeta *draft,
                           const AutoInputs *in,AutoCandidate *best,AutoCosts *cost) {
    const ModelFileInfo *info=model_meta_info(meta);
    uint64_t vram=in->device?in->device->vram:h->gpu.vram;
    uint64_t budget=in->device?in->device->budget:h->gpu.budget;
    if (!info->experts || !info->expert_bytes || !cost->decode_gpu_layers ||
        h->fake || cost->shared_pool || !cost->available_known || !cost->capacity_known ||
        !vram || !budget || best->o.gpu_experts || expert_cache_explicit(in) ||
        (!draft && best->o.draft_model && best->o.draft_model[0]) ||
        (cost->bytes.unknown & (MODEL_MEM_INK|MODEL_MEM_SIDECAR))) return;

    /* Match Vulkan's card and driver reserves. A one-MiB probe includes
       cache-dependent grouped rows and pinned host staging in the estimate. */
    const uint64_t mib=1ull<<20;
    AutoCandidate trial=*best;
    AutoCosts priced;
    trial.o.gpu_expert_cache=1;
    AutoFit fit=price_plan(h,meta,draft,in,&trial,&priced);
    if (fit!=AUTO_FIT_FEASIBLE && fit!=AUTO_FIT_UNKNOWN) return;
    uint64_t peak=priced.bytes.device+priced.bytes.device_growth;
    if (peak<mib) return;
    uint64_t base=peak-mib, cap=gpu_auto_cache_room(vram,budget,0,base);
    if (cap>info->expert_bytes) cap=info->expert_bytes;
    if (cap<mib || cap/mib>INT_MAX) return;
    trial.o.gpu_expert_cache=(int)(cap/mib);
    fit=price_plan(h,meta,draft,in,&trial,&priced);
    if (fit!=AUTO_FIT_FEASIBLE && fit!=AUTO_FIT_UNKNOWN) return;
    priced.auto_cache_base=base;
    *best=trial;
    *cost=priced;
}

static void plan_checked(const Hardware *h,const ModelMeta *meta,const char *draft_path,
                         const AutoInputs *in,AutoPlan *p) {
    memset(p,0,sizeof *p);
    const ModelFileInfo *info=model_meta_info(meta);
    p->tier=tier_name(tier_of(h));
    AutoCandidate initial={0};
    initial.o=in->model;
    initial.o.ctx_len=in->context.value;
    initial.o.batch=in->batch.value;
    const ModelGgufInfo *gg=model_meta_gguf_info(meta);
    if (gg && initial.o.ctx_len>(int)gg->context) {
        if (auto_fixed(in->context.origin)) { plan_fail(p,"no Auto plan: context exceeds the GGUF model limit");return; }
        initial.o.ctx_len=(int)gg->context;
    }
    initial.o.ram_budget=in->ram_budget;
    initial.o.kv_type=in->kv.value;
    int host_observed=have_ram_total(h)&&have_ram_avail(h)&&h->ram_avail;
    initial.o.preload=auto_fixed(in->preload.origin) ? in->preload.value : host_observed && !h->fake;
    initial.o.engram_direct=auto_fixed(in->engram.origin) ? !in->engram.value :
                             !(info->engram_bytes && host_observed && !h->fake);
    initial.o.draft_model=draft_path;
    initial.threads=in->threads;
    initial.slots=in->slots.value<1?1:in->slots.value>16?16:in->slots.value;
    initial.prefix=in->prefix;
    const AutoGpuDecision *gate=in->admission;
    unsigned allowed=gate?gate->allowed:0, required=gate?gate->required:0;
    if ((gate && gate->conflict) || (required & ~allowed) || !isfinite(in->ram_budget) || in->ram_budget<0) {
        plan_fail(p,"no Auto plan: conflicting GPU intent or invalid host cap"); return;
    }
    if (gg && !gg->lfm2) {
        if (required || (auto_fixed(in->layers.origin) && in->layers.value!=0) ||
            (auto_fixed(in->prefill.origin) && in->prefill.value!=0) ||
            (auto_fixed(in->draft_gpu_origin) && initial.o.draft_gpu_layers) ||
            (draft_path && *draft_path)) {
            plan_fail(p,"no Auto plan: direct GGUF has no device or external draft route");return;
        }
        allowed=0;
        initial.o.gpu_device=-1;initial.o.gpu_layers=0;initial.o.gpu_prefill_only=0;
        initial.o.fast_scores=0;initial.o.mtp=0;initial.prefix=0;
    }
    if (!(allowed&AUTO_GPU_DRAFT)) initial.o.draft_gpu_layers=0;
    if (initial.o.draft_gpu_layers && (!draft_path || !*draft_path)) {
        if (required&AUTO_GPU_DRAFT) { plan_fail(p,"no Auto plan: GPU draft requested without a draft file"); return; }
        initial.o.draft_gpu_layers=0;
    }
    ModelMeta *draft=NULL;
    int dropped_draft=0;
    if (draft_path && *draft_path) {
        ModelMetaStatus s=model_meta_open(draft_path,&draft,NULL,0);
        int bad=0;
        if (s==MODEL_META_OK) {
            const VkllmHeader *d=model_meta_header(draft), *t=model_meta_header(meta);
            int dv=d->cfg[C_VOCAB], tv=t->cfg[C_VOCAB];
            int vdiff=dv>tv ? dv-tv : tv-dv;
            int vocab_bad=dv!=tv && (d->cfg[C_FAMILY]!=t->cfg[C_FAMILY] || dv<=256 || tv<=256 || vdiff>1024);
            bad=vocab_bad || !model_memory_plain_draft(draft) ||
                !model_memory_plain_draft(meta) || (initial.o.kv_ssd&&initial.o.kv_ssd[0]) ||
                (initial.o.solospec&&initial.o.solospec[0]);
        } else {
            ModelMemory probe={0};
            probe.batch_rows=initial.o.batch>SPEC_MAX+1 && initial.o.batch<INT_MAX-1 ? initial.o.batch+1 : SPEC_MAX+2;
            bad=initial.o.ctx_len<1 ||
                model_memory_dflash(meta,draft_path,&initial.o,initial.threads,&probe)!=0;
        }
        if (bad) {
            model_meta_free(draft); draft=NULL;
            if (auto_fixed(in->draft_origin) || (required&AUTO_GPU_DRAFT)) {
                plan_fail(p,"no Auto plan: requested draft is missing, unsupported or incompatible with the target"); return;
            }
            initial.o.draft_model="";
            initial.o.draft_gpu_layers=0;
            dropped_draft=1;
        }
    }
    AutoCandidate cpu=initial, best={0};
    AutoCosts c_cpu={0}, c_best={0};
    cpu.gpu_layers=0; cpu.o.gpu_layers=0; cpu.o.gpu_prefill_only=0;
    cpu.o.draft_gpu_layers=(required&AUTO_GPU_DRAFT)?initial.o.draft_gpu_layers:0;
    AutoFit f_cpu=(!((required&(AUTO_GPU_DECODE|AUTO_GPU_PREFILL_ONLY)))) ?
        shrink_plan(h,meta,draft,in,&cpu,&c_cpu):AUTO_FIT_UNSUPPORTED;
    if (f_cpu==AUTO_FIT_FEASIBLE || f_cpu==AUTO_FIT_UNKNOWN) { best=cpu; c_best=c_cpu; }
    int have=f_cpu==AUTO_FIT_FEASIBLE || f_cpu==AUTO_FIT_UNKNOWN;

    int ask_target=in->layers.value, prompt_only=(required&AUTO_GPU_PREFILL_ONLY)!=0;
    int explicit_gpu=(required&(AUTO_GPU_DECODE|AUTO_GPU_PREFILL_ONLY))!=0;
    int optional_gpu=(allowed&AUTO_GPU_DECODE) && !(required&AUTO_GPU_DRAFT) &&
        !auto_fixed(in->layers.origin) && h->has_gpu &&
        host_observed && h->gpu.budget &&
        (!h->gpu.integrated || (h->st.ran && h->st.cpu_gbs>0 &&
                                  h->st.gpu_gbs/h->st.cpu_gbs>ST_WIN));
    /* A Q4 decode sample never turns into prompt-only permission. Ordinary
       offload runs prompt and decode on the same selected layer suffix. */
    if (explicit_gpu || optional_gpu) {
        int n=prompt_only || ask_target<0 || !auto_fixed(in->layers.origin) ? info->layers : ask_target;
        if (n<=0 || n>info->layers) {
            model_meta_free(draft); plan_fail(p,"no Auto plan: requested GPU layer count does not match the model"); return;
        }
        for (int trial=0; trial<9 && n>0; ++trial) {
            AutoCandidate gpu=initial; AutoCosts cost;
            gpu.gpu_layers=n; gpu.o.gpu_layers=n; gpu.o.gpu_prefill_only=prompt_only;
            /* Price explicit residency here. Optional cache is priced last. */
            if (!experts_explicit(in)) gpu.o.gpu_experts=0;
            if (!expert_cache_explicit(in)) gpu.o.gpu_expert_cache=0;
            AutoFit f=shrink_plan(h,meta,draft,in,&gpu,&cost);
            int acceptable=f==AUTO_FIT_FEASIBLE || f==AUTO_FIT_UNKNOWN;
            if (acceptable && (explicit_gpu || !(cost.bytes.unknown&(MODEL_MEM_INK|MODEL_MEM_SIDECAR))) &&
                (explicit_gpu || (!h->gpu.integrated && cost.device_ceiling) ||
                               (cost.shared_pool && cost.available_known && cost.shared_peak<=cost.host_available)) &&
                (!have || explicit_gpu || gpu.o.ctx_len>=best.o.ctx_len)) {
                best=gpu; c_best=cost; have=1; break;
            }
            if (prompt_only || (explicit_gpu && ask_target>0)) break;
            n=n>1?(n+1)/2:0;
        }
    }
    if (!have) {
        model_meta_free(draft);
        /* An explicitly infeasible CPU cost is still useful for read-only
           forecasts. It is never an actionable plan (error and n=0). */
        if (!explicit_gpu && !(required & AUTO_GPU_DRAFT) && f_cpu==AUTO_FIT_INFEASIBLE) {
            p->costs=c_cpu;
            p->costs.context=cpu.o.ctx_len;
        }
        plan_fail(p,explicit_gpu?"no Auto plan: required GPU route is unsupported or exceeds its device/host budget":
                  f_cpu==AUTO_FIT_UNSUPPORTED?"no Auto plan: requested configuration is unsupported or exceeds addressable sizes":
                  "no Auto plan: runtime and retained allocations exceed available host memory with these pins");
        return;
    }
    if (allowed&AUTO_GPU_DECODE) plan_hot_cache(h,meta,draft,in,&best,&c_best);
    model_meta_free(draft);
    p->costs=c_best;
    p->tier=best.gpu_layers?(c_best.shared_pool?"shared-memory Vulkan":"discrete Vulkan"):"CPU";
    const char *chosen="selected by checked memory feasibility";
    const char *removed="optional allocation removed to fit or because host availability is unknown";
    /* These options are emitted from the chosen C values, never from a
       second heuristic 'fit' loop. The caller binds manual values unchanged. */
    addi(p,"context",best.o.ctx_len,chosen);
    addi(p,"batch",best.o.batch,chosen);
    addi(p,"threads",auto_fixed(in->threads_origin)?in->threads:best.threads,chosen);
    addi(p,"max_slots",best.slots,chosen);
    addb(p,"prefix_cache",best.prefix,best.prefix?chosen:removed);
    addb(p,"preload",best.o.preload,best.o.preload?chosen:removed);
    addb(p,"engram_cache",!best.o.engram_direct,best.o.engram_direct?removed:chosen);
    addb(p,"repack",best.o.repack,best.o.repack?chosen:removed);
    addb(p,"fast_scores",best.o.fast_scores,best.o.fast_scores?chosen:removed);
    addb(p,"mtp",best.o.mtp,best.o.mtp?chosen:removed);
    static const char *const fmt[]={"f16","q8","q4","biphasic"};
    add(p,"kv_type",best.o.kv_type<0?"auto":(best.o.kv_type<4?fmt[best.o.kv_type]:"f16"),1,chosen);
    addi(p,"gpu_layers",best.o.gpu_prefill_only?0:best.gpu_layers,chosen);
    addb(p,"gpu_prefill_only",best.o.gpu_prefill_only,chosen);
    addi(p,"draft_gpu_layers",best.o.draft_gpu_layers,chosen);
    if (best.gpu_layers || info->experts) {
        addi(p,"gpu_experts",best.o.gpu_experts,"whole expert layers are opt-in; hot experts can be cached independently");
        addi(p,"gpu_expert_cache",best.o.gpu_expert_cache,c_best.auto_cache_base ?
             "spare discrete VRAM after full context and driver reserve; live budget and expert format determine slots" :
             "explicit choice or no eligible spare capacity");
    }
    if (dropped_draft) add(p,"draft_model","",1,"unpriced or incompatible optional draft not selected");
    ModelMemory *m=&p->costs.bytes;
    if (c_best.available_known)
        note(p,"Fit: %s. Host peak estimate %.2f GiB; %s available %.2f GiB.",
             fit_name(c_best.fit),gib(m->host_peak),h->fake?"simulated":"observed",gib(c_best.host_available));
    else note(p,"Fit: %s. Host peak estimate %.2f GiB; actual availability unknown.",
              fit_name(c_best.fit),gib(m->host_peak));
    note(p,"Mapped target %.2f GiB, planned file-cache residence %.2f GiB (not extra private memory); repack %.2f, vocabulary index %.2f, KV %.2f, recurrent %.2f, undo %.2f GiB.",
         gib(m->mapped),gib(m->cache),gib(m->repack),gib(m->head_index),gib(m->kv),gib(m->recurrent),gib(m->undo));
    if (gg && gg->lfm2)
        note(p,gg->lfm3 ? "Direct LFM3 GGUF: short convolution, gated local/global attention, no draft." :
             "Direct LFM2 GGUF: hybrid short convolution and attention, mapped K blocks, no draft.");
    else if (gg)
        note(p,"Direct GGUF raw CPU: converted %.3f GiB, metadata/tokenizer %.3f, parser workspace %.3f (separate peak), row staging 0. Mapped source charged once at overlap with CPU repack.",
             gib(m->converted_weights),gib(m->format_metadata),gib(m->format_parse_workspace));
    note(p,"Retained scratch %.2f GiB, snapshots %.2f, peak workspace %.2f, draft %.2f (mapped %.2f); CPU batch workspace %d rows; repack kernel %s.",
         gib(m->scratch),gib(m->snapshots),gib(m->temporary),gib(m->draft),gib(m->draft_mapped),
         m->batch_rows,m->kernel_repack?"eligible":"not selected");
    if (m->unknown || !c_best.available_known || !c_best.capacity_known)
        note(p,"Unknown inputs:%s%s%s%s%s%s%s. Byte estimates are not measured residency or throughput.",
             !c_best.available_known?" host availability":"",
             !c_best.capacity_known?" host capacity":"",
             m->unknown&MODEL_MEM_DEVICE?" Vulkan allocation/headroom":"",
             m->unknown&MODEL_MEM_INK?" Inkling workspace":"",
             m->unknown&MODEL_MEM_SIDECAR?" sidecar payload/workspace":"",
             m->unknown&MODEL_MEM_MEDIA?" image workspace":"",
             m->unknown&MODEL_MEM_DISK?" spill eligibility/performance (full CPU KV retained at start)":"");
    if (m->kv_auto_bound)
        note(p,"KV auto is priced at the F16 upper bound; the live allocator may select a smaller supported format.");
    else if (!m->kv_attention)
        note(p,"No ordinary attention KV allocation for the target; its requested KV format is inactive.");
    if (c_best.measured_threads)
        note(p,"CPU thread selection uses a matched synthetic Q4 kernel sample, not a model throughput estimate.");
    if (c_best.requested_gpu)
        note(p,"Conditional GPU candidate %s: prompt %d and decode %d GPU layers; modeled device %.2f GiB + growth %.2f; staging %.2f; %s %.2f; CPU fallback %.2f GiB. Catalog cap is not remaining heap headroom.",
             c_best.shared_pool?"shares system memory":"uses a separate device allowance",
             c_best.prompt_gpu_layers,c_best.decode_gpu_layers,gib(m->device),gib(m->device_growth),gib(m->staging),
             c_best.shared_pool?"shared physical peak":"host peak including fallback",gib(c_best.shared_peak),gib(m->host_fallback_peak));
    else if (gate && gate->action==AUTO_GPU_SKIP && auto_fixed(in->layers.origin) && !in->layers.value)
        note(p,"GPU: CPU-only configuration selected. GPU probe skipped.");
    else note(p,"GPU not selected: %s",gate&&gate->reason?gate->reason:"no admitted GPU route");
    if (c_best.drop_repack_experts && p->nnotes + 3 <= AUTO_MAX_NOTES)
        note(p,"Opportunistic repack_experts skipped for this session to fit current available host RAM.");
}
typedef struct { double W, E, copy, kv_pos, batch_min, kv_copies; int preload, eng, gpu_on, q8, ctx, kv_in_ram; } MemPlan;
static double kv_gb(const MemPlan *m) { return m->kv_in_ram ? m->kv_pos * m->ctx * m->kv_copies * (m->q8 == 2 ? 0.32 : m->q8 == 1 ? Q8_KV_RATIO : 1.0) / GIB : 0; }
static double need_gb(const MemPlan *m) { return (m->preload ? m->W : 0) + (m->eng ? m->E : 0) + (m->gpu_on ? m->copy : 0) + kv_gb(m) + m->batch_min; }

/* Reserve 4 GiB of total capacity for the OS and leave 10% of observed
   availability unallocated. Missing metrics never create evidence for optional
   residency. A bounded fallback only sizes the baseline working context. */
static double host_room_gib(const Hardware *h) {
    int t = have_ram_total(h), a = have_ram_avail(h);
    double total_room = fmax(0.0, gib(h->ram_total) - OS_GB);
    if (t && a) return fmin(total_room, gib(h->ram_avail) * 0.90);
    if (a) return gib(h->ram_avail) * 0.5;
    if (t) return fmin(total_room, fmin(4.0, gib(h->ram_total) * 0.25));
    return 0.0;
}

static void plan_from_view(const Hardware *h, const ModelFileInfo *fi0, const ModelMeta *meta,
                           const char *model_path, const char *draft_path, const AutoInputs *in, AutoPlan *p) {
    memset(p, 0, sizeof *p);
    int t = tier_of(h);
    const int gpu_failed = h->st.q4_state == AUTO_Q4_FAILED;
    p->tier = gpu_failed ? "CPU (GPU excluded by Q4 probe)" : tier_name(t);
    int gpu = t != TIER_CPU, igpu = t == TIER_IGPU, known = fi0 != NULL;
    double ram = gib(h->ram_total), room = host_room_gib(h);
    int measured_room = have_ram_total(h) && have_ram_avail(h);
    int optional_ram = measured_room && room > 0 && meta != NULL;
    if (!measured_room)
        note(p, "Host memory %s%s unavailable; %.2f GiB is a conservative fallback budget, not observed headroom. No automatic host preload or cache.",
             !have_ram_total(h) ? "total" : "", !have_ram_avail(h) ? (!have_ram_total(h) ? " and available" : "available") : "", room);
    else
        note(p, "%s host memory: %.2f GiB total, %.2f GiB available; budget %.2f GiB after capacity reserve and availability margin.",
             h->fake ? "Simulated" : "Reported", ram, gib(h->ram_avail), room);
    if (!meta) note(p, "%s: KV geometry and resident working set are estimates only; no automatic host preload or Engram cache.",
                    known ? "Summary only, no validated directory" : "No model supplied; nominal Qwen4 model");
    ModelFileInfo nominal;   /* no model file given: plan for the biggest one, Qwen4-35B-A3B Q4 */
    memset(&nominal, 0, sizeof nominal);
    nominal.family = FAMILY_QWEN4; nominal.experts = 256; nominal.has_mtp = 1;
    nominal.file_bytes = 32700000000ull; nominal.engram_bytes = 11000000000ull; nominal.expert_bytes = 19000000000ull;
    nominal.dense_bytes = nominal.gpu_dense_bytes = 2700000000ull;
    const ModelFileInfo *fi = known ? fi0 : &nominal;
    if (in && (in->context.value < 1 || in->context.value > INT_MAX - 4096 ||
               in->kv.value < -1 || in->kv.value > 2 || in->batch.value < 0 ||
               in->ram_budget < 0 || !isfinite(in->ram_budget) ||
               (in->admission && in->admission->conflict))) {
        plan_fail(p, "no Auto plan: invalid context, batch, KV, host budget or GPU intent"); return;
    }
    int fixed_ctx = in && in->context.origin >= AUTO_SRC_PROFILE;
    int fixed_kv = in && in->kv.origin >= AUTO_SRC_PROFILE;
    int fixed_pre = in && in->preload.origin >= AUTO_SRC_PROFILE;
    int fixed_eng = in && in->engram.origin >= AUTO_SRC_PROFILE;
    int fixed_gpu = in && ((in->layers.origin >= AUTO_SRC_PROFILE && in->layers.value != 0) ||
                           (in->prefill.origin >= AUTO_SRC_PROFILE && in->prefill.value));
    int moe = fi->experts > 0;
    int is_q4 = fi->family == FAMILY_QWEN4;

    /* what fits in the GPU's own memory (the same arithmetic as the GPU planner: 85% of the card, or what the OS allows minus 384 MB) */
    double usable = 0;
    int experts_fit = 0, dense_fits = 0;
    if (gpu && !igpu) {
        usable = gib(h->gpu.vram) * 0.85;
        if (h->gpu.budget && gib(h->gpu.budget) - 0.375 < usable) usable = gib(h->gpu.budget) - 0.375;
        dense_fits = gib(moe ? fi->gpu_dense_bytes : fi->dense_bytes) * 1.08 + 1.0 <= usable;
        experts_fit = meta && fi->expert_bytes && gib(fi->gpu_dense_bytes) * 1.08 + 1.0 + gib(fi->expert_bytes) * 1.03 <= usable;
    }

    /* memory plan: the wishes first, then what has to go */
    MemPlan m;
    m.W = gib(fi->file_bytes > fi->engram_bytes ? fi->file_bytes - fi->engram_bytes : fi->file_bytes);
    m.E = gib(fi->engram_bytes);
    m.copy = igpu ? gib(moe ? fi->gpu_dense_bytes : fi->dense_bytes) * 1.08 : 0;
    if (in && in->ram_budget > 0) m.W = fmin(m.W, in->ram_budget);
    int slots = in && in->server_snapshots ? in->slots.value : 1;
    slots = slots < 1 ? 1 : slots > 16 ? 16 : slots;
    /* Snapshots coexist with the live state. Charge full host KV for each saved
       conversation; hybrid and non-attention state still require a peak forecast. */
    m.kv_copies = slots > 1 ? slots + 1 : 1;
    int batch = in ? in->batch.value : 128;
    if (batch < SPEC_MAX + 1) batch = SPEC_MAX + 1;
    if (moe && gpu && batch < 512) batch = 512; /* conservative GPU grouped scratch */
    m.batch_min = fi->hidden > 0 ? (double)batch * fi->hidden * sizeof(float) / GIB : 0;
    double kvp = meta ? kv_f16_per_pos(meta) : -1;
    m.kv_pos = kvp >= 0 ? kvp : 20480;
    m.preload = optional_ram; m.eng = optional_ram && fi->engram_bytes > 0; m.q8 = 0; m.ctx = CTX_DEFAULT;
    if (fixed_pre) m.preload = !!in->preload.value;
    if (fixed_eng) m.eng = !!in->engram.value && fi->engram_bytes > 0;
    if (in) { m.ctx = in->context.value; m.q8 = in->kv.value > 0 ? in->kv.value : 0; }
    /* A partial decode or prompt-only route leaves live CPU state. Do not
       grant any VRAM discount to pinned constraints without a per-layer fit. */
    m.kv_in_ram = in ? 1 : !(gpu && !igpu && dense_fits);   /* the key/value cache of layers on a graphics card is in its memory */
    /* a built-in GPU without matrix units (no cooperative matrix: older Intel and AMD parts) is a guess, not a measurement: it
       is taken to be no faster than the CPU, and its weight copy would take shared RAM. Newer ones help the prompt (compute bound). */
    /* ... unless the self-test ran (auto_selftest): then it is measured, and the GPU is taken when it reads the weights clearly faster */
    int compared = !gpu_failed && h->st.ran && isfinite(h->st.cpu_gbs) && h->st.cpu_gbs > 0 &&
                   isfinite(h->st.gpu_gbs) && h->st.gpu_gbs > 0;
    int st_decides = igpu && !h->gpu.coop && compared;
    double st_ratio = compared ? h->st.gpu_gbs / h->st.cpu_gbs : 0;
    m.gpu_on = measured_room && room > 0 && igpu && (h->gpu.coop || (st_decides && st_ratio > ST_WIN));
    if (in && igpu && fixed_gpu) m.gpu_on = 1;
    if (in && igpu && in->layers.origin >= AUTO_SRC_PROFILE && !in->layers.value &&
        !(in->prefill.origin >= AUTO_SRC_PROFILE && in->prefill.value)) m.gpu_on = 0;
    int shed_eng = 0, shed_gpu = 0, shed_kv = 0, shed_ctx = 0, shed_pre = 0;
    while (need_gb(&m) > room) {
        if (m.eng && !fixed_eng) { m.eng = 0; shed_eng = 1; }
        else if (m.gpu_on && !fixed_gpu) { m.gpu_on = 0; shed_gpu = 1; }
        else if (!fixed_kv && !m.q8 && kv_gb(&m) > 0.2) { m.q8 = 1; shed_kv = 1; }
        else if (!fixed_ctx && m.ctx > 4096) { m.ctx = m.ctx > 8192 ? 8192 : 4096; shed_ctx = 1; }
        else if (m.preload && !fixed_pre) { m.preload = 0; shed_pre = 1; }
        else break;
    }
    if (shed_pre) {   /* the weights were what did not fit: a smaller key/value cache or context would not have helped, so give them back */
        m.q8 = fixed_kv && in->kv.value > 0 ? in->kv.value : 0;
        m.ctx = in ? in->context.value : CTX_DEFAULT; shed_kv = shed_ctx = 0;
        while (need_gb(&m) > room) {
            if (!fixed_kv && !m.q8 && kv_gb(&m) > 0.2) { m.q8 = 1; shed_kv = 1; }
            else if (!fixed_ctx && m.ctx > 4096) { m.ctx = m.ctx > 8192 ? 8192 : 4096; shed_ctx = 1; }
            else break;
        }
    }
    if (in && meta && measured_room && need_gb(&m) > room) {
        plan_fail(p, "no Auto plan: selected constraints exceed the conservative host memory budget"); return;
    }
    if (in) note(p, "Constraints: %d context, %d active slot(s), batch %d (budgeted rows %d), KV %s; batch workspace lower bound %.3f GiB. No peak fit guarantee.",
                 m.ctx, slots, in->batch.value, batch, m.q8 == 2 ? "q4" : m.q8 ? "q8" : "f16 budget", m.batch_min);
    int gpu_used = gpu && (!igpu || m.gpu_on);
    char why[240];

    /* GPU layers and experts */
    if (!gpu) addi(p, "gpu_layers", 0, gpu_failed ? "failed GPU Q4 probe: plan using CPU and system RAM only" : "no usable GPU");
    else if (!igpu) addi(p, "gpu_layers", -1, "as many layers as fit in VRAM");
    else if (m.gpu_on && st_decides) {
        plan_fmt(p, why, sizeof why, "built-in GPU without matrix units, measured: it reads weights at %.1f GB/s, the CPU at %.1f GB/s (%.2fx); its %.1f GB weight copy fits in the shared RAM", h->st.gpu_gbs, h->st.cpu_gbs, st_ratio, m.copy);
        addi(p, "gpu_layers", -1, why);
    } else if (m.gpu_on) {
        plan_fmt(p, why, sizeof why, "built-in GPU with matrix units: its %.1f GB weight copy fits in the shared RAM; decode is no faster (same RAM bandwidth), prompts gain", m.copy);
        addi(p, "gpu_layers", -1, why);
    } else if (!h->gpu.coop && !shed_gpu && st_decides) {
        plan_fmt(p, why, sizeof why, "built-in GPU without matrix units, measured: it reads weights at %.1f GB/s, the CPU at %.1f GB/s (%.2fx, it needs over %.1fx); a %.1f GB weight copy would also take shared RAM", h->st.gpu_gbs, h->st.cpu_gbs, st_ratio, ST_WIN, m.copy);
        addi(p, "gpu_layers", 0, why);
    } else if (!h->gpu.coop && !shed_gpu) {
        plan_fmt(p, why, sizeof why, "built-in GPU without matrix units: guessed no faster than the CPU, and a %.1f GB weight copy would take shared RAM", m.copy);
        addi(p, "gpu_layers", 0, why);
    } else {
        plan_fmt(p, why, sizeof why, "RAM is short: the built-in GPU's %.1f GB weight copy (shared RAM) would not fit", m.copy);
        addi(p, "gpu_layers", 0, why);
    }
    /* A one-token Q4 dispatch neither proves prompt kernels correct nor measures their speed. */
    if (gpu_failed) addb(p, "gpu_prefill_only", 0, "failed GPU candidate cannot prefill");
    else if (igpu && !m.gpu_on && !shed_gpu && !h->gpu.coop)
        addb(p, "gpu_prefill_only", 0, "prefill-only is not auto-enabled without independent prompt-kernel validation");
    else if (igpu && m.gpu_on)
        addb(p, "gpu_prefill_only", 0, "every layer already runs on the built-in GPU (gpu_layers = -1)");
    if (gpu_failed) note(p, "Q4 GPU probe failed (code %d: %s); no automatic GPU decode, prefill or draft", h->st.gpu_rc, h->st.err);
    else if (compared) note(p, "Q4 decode probe passed: GPU %.1f GB/s, CPU %.1f GB/s (%s the %.1fx decode threshold; %.0f ms%s); prefill not measured",
                           h->st.gpu_gbs, h->st.cpu_gbs, st_ratio > ST_WIN ? "above" : "at or below", ST_WIN, h->st.ms,
                           st_decides ? "" : "; comparison not used for this GPU class");
    else if (h->st.q4_state == AUTO_Q4_PASSED)
        note(p, "Q4 GPU probe passed (%.1f GB/s); CPU comparison unavailable (%s); no measured CPU/GPU ratio", h->st.gpu_gbs, *h->st.err ? h->st.err : "not measured");
    else if (h->fake) note(p, "synthetic hardware: no GPU discovery or Q4 measurement");
    else if (h->st.q4_state == AUTO_Q4_DISABLED) note(p, "Q4 probe disabled by VKLLM_AUTO_SELFTEST; GPU policy is unmeasured");
    else if (h->has_gpu) note(p, "Q4 probe not attempted; GPU policy is unmeasured");
    if (moe && gpu_used) {
        if (igpu) {
            addi(p, "gpu_experts", 0, "the experts stay in RAM for the CPU: a copy in the built-in GPU's memory is the same RAM twice");
            addi(p, "gpu_expert_cache", 0, "a cache in shared memory would only take RAM from the weights and the file cache");
        } else {
            if (experts_fit) addi(p, "gpu_experts", 99, "estimated dense and expert bytes within VRAM planning allowance (not a peak guarantee)");
            else if (t == TIER_SMALL) addi(p, "gpu_experts", 0, "VRAM is small: dense part + a hot-expert cache, the rest of the experts on the CPU");
            else addi(p, "gpu_experts", -1, "automatic: the hot-expert cache takes the free VRAM");
            addi(p, "gpu_expert_cache", -1, "automatic: up to 60% of the card");
        }
    }

    /* system RAM */
    addb(p, "mtp", 1, known && !fi->has_mtp ? "this file has no draft layer (nothing to turn on)" : "the model's own draft layer writes faster");
    double partial_preload = 0;
    if (m.preload) {
        plan_fmt(p, why, sizeof why, "estimated %.1f GiB of weights within the modeled host budget: read them at start (not a residency guarantee)", m.W);
        addb(p, "preload", 1, why);
    } else if (shed_pre) {   /* the RAM tier: preload what fits instead of leaving everything to the page cache */
        double wspace = room - ((m.eng ? m.E : 0) + (m.gpu_on ? m.copy : 0) + kv_gb(&m) + m.batch_min);
        /* ram_budget=0 means automatic/unbounded by this recommendation. Round
           DOWN to its emitted precision and never round a positive cap to zero. */
        wspace = floor(wspace * 10.0) / 10.0;
        if ((!in || in->budget_origin < AUTO_SRC_PROFILE) && optional_ram && wspace > 0 && fi->dense_bytes && wspace >= gib(fi->dense_bytes)) {
            plan_fmt(p, why, sizeof why, "RAM is short: preload what fits (ram_budget %.1f GB): the dense weights and a tier of experts in RAM, the rest of the experts read from the SSD on demand", wspace);
            addb(p, "preload", 1, why);
            partial_preload = wspace;
            char b[64]; plan_fmt(p, b, sizeof b, "%.1f", wspace);
            add(p, "ram_budget", b, 0, why);
        } else {
            plan_fmt(p, why, sizeof why, "the %.1f GB of weights do not fit in the %.1f GB of RAM left after the OS: read on demand (memory-mapped)", m.W, room);
            addb(p, "preload", 0, why);
        }
    } else {
        addb(p, "preload", 0, "no positive, supported host budget for automatic preload; leave weights demand-mapped");
    }
    if (m.eng) {
        plan_fmt(p, why, sizeof why, "enough RAM to keep the %.0f GB Engram table in the OS file cache", m.E);
        addb(p, "engram_cache", 1, why);
    } else if (fi->engram_bytes > 0 || !known) {
        plan_fmt(p, why, sizeof why, "RAM is short: the %.0f GB Engram table is read from the SSD (a few rows per word)", m.E);
        addb(p, "engram_cache", 0, why);
    }
    if (m.q8 && !fixed_kv) { plan_fmt(p, why, sizeof why, "RAM is short: half-size key/value cache (f16 would take %.1f GB)", m.kv_pos * m.ctx / GIB); add(p, "kv_type", "q8", 0, why); }
    if (!fixed_ctx && m.ctx != CTX_DEFAULT) { plan_fmt(p, why, sizeof why, "RAM is short: a shorter conversation limit (default %d)", CTX_DEFAULT); addi(p, "context", m.ctx, why); }
    {   /* the sum, so that every choice above can be checked by hand */
        char b[300]; size_t n = 0;
        n += plan_fmt(p, b + n, sizeof b - n, "RAM estimate: %.1f GiB for preloading (%.1f GiB eligible weights)",
                      m.preload ? m.W : partial_preload, m.W);
        if (m.eng) n += plan_fmt(p, b + n, sizeof b - n, " + %.1f Engram", m.E);
        if (m.gpu_on) n += plan_fmt(p, b + n, sizeof b - n, " + %.1f built-in GPU copy", m.copy);
        n += plan_fmt(p, b + n, sizeof b - n, " + %.2f KV (%d tokens%s); %.2f GiB host budget. Not a peak or fit guarantee.",
                      kv_gb(&m), m.ctx, m.q8 == 2 ? ", q4" : m.q8 ? ", q8" : "", room);
        note(p, "%s", b);
        if (need_gb(&m) > room)
            note(p, "Even the minimum modeled working set exceeds the host budget. Demand mapping is not a fit guarantee; review model and context or available RAM.");
        if (shed_eng || shed_gpu || shed_kv || shed_ctx || shed_pre) {
            char l[160] = ""; size_t k = 0;
            if (shed_eng) k += plan_fmt(p, l + k, sizeof l - k, "%sEngram cache", k ? ", " : "");
            if (shed_gpu) k += plan_fmt(p, l + k, sizeof l - k, "%sbuilt-in GPU copy", k ? ", " : "");
            if (shed_kv) k += plan_fmt(p, l + k, sizeof l - k, "%sf16 key/value cache", k ? ", " : "");
            if (shed_ctx) k += plan_fmt(p, l + k, sizeof l - k, "%sshorter context", k ? ", " : "");
            if (shed_pre) k += plan_fmt(p, l + k, sizeof l - k, "%spreload", k ? ", " : "");
            note(p, "It did not all fit, so these went off, in this order: %s", l);
        }
    }

    /* draft model */
    if (is_q4 && auto_wants_draft(h)) {
        char dm[1100] = "";
        if (model_path && model_path[0]) {
            const char *sl = strrchr(model_path, '/'), *bs = strrchr(model_path, '\\');
            if (bs && (!sl || bs > sl)) sl = bs;
            static const char name[] = "Qwen4-35B-A3B.dflash2";
            size_t dir = sl ? (size_t)(sl - model_path) + 1 : 0;
            if (dir > sizeof dm - sizeof name) {
                plan_fail(p, "incomplete Auto plan: draft path is too long");
                return;
            }
            memcpy(dm, model_path, dir); memcpy(dm + dir, name, sizeof name);
            if (!file_size_utf8(dm)) dm[0] = 0;
        }
        if (dm[0]) add(p, "draft_model", dm, 1, "DFlash2 drafts several words per step (this GPU has the speed to check them)");
        else note(p, "A DFlash2 sidecar can be selected explicitly after target compatibility and memory are checked; Auto does not fetch it.");
    } else if (!h->forbid_auto_draft && t == TIER_MID && is_q4) add(p, "draft_model", "", 1, "no draft model: on a smaller GPU the MTP draft layer is the better choice");
    if (gpu_failed) addi(p, "draft_gpu_layers", 0, "failed GPU candidate cannot offload a draft model");
    else if (gpu && !igpu) addi(p, "draft_gpu_layers", -1, "a draft model goes in GPU memory when it fits after the model's layers (else it runs on the CPU)");

    /* everything on the CPU: two things that cost speed there (notes only: the user's settings are not changed) */
    if (!gpu_used) {
        if (is_dflash_draft(draft_path))
            note(p, "DFlash draft selected. Compare full request time against plain decoding and native MTP where available. Gains depend on the prompt, draft and verification cost.");
        if (meta && !moe && dense_is_q8(meta)) {
            int is4b = fi->hidden == 2560 && fi->layers == 32 && fi->has_mtp;   /* Qwen3.5-4B */
            note(p, "This file has 8-bit weights. A 4-bit file reads about half as much per word, and the CPU is limited by what it reads. On our laptop, 8-bit + DFlash gave 4.7-5.8 words a second and 4-bit + built-in draft 10-11, but both were changed together.%s",
                 is4b ? " A 4-bit Qwen3.5-4B: Topurrra/Qwen3.5-4B-VKLM." : "");
        }
    }

    if (ram > 0 && ram < 24 && (!known || fi->file_bytes > (uint64_t)(0.8 * h->ram_total)))
        note(p, "The %.0f GB of RAM is small for a 27-33 GB model: it would be read from the SSD all the time. Qwen3.5-4B (3.1 GB) runs well here.", ram);
}

void auto_plan_effective(const Hardware *h, const ModelMeta *meta, const char *model_path,
                         const char *draft_path, const AutoInputs *in, AutoPlan *p) {
    if (!meta && (!model_path || !*model_path)) {
        plan_from_view(h, NULL, NULL, NULL, draft_path, in, p); return;
    }
    if (!meta || !model_meta_info(meta) || !model_meta_find(meta, "embed_tokens.weight")) {
        memset(p, 0, sizeof *p);
        plan_fail(p, "no Auto plan: missing validated model metadata or required embedding descriptor");
        return;
    }
    if (in && in->typed) { plan_checked(h,meta,draft_path,in,p); return; }
    /* Legacy library callers without effective runtime knobs get a conservative
       advisory CPU plan, not a second feasibility verdict for the managed path. */
    AutoInputs defaults={0};
    defaults.context.value=16384; defaults.batch.value=128; defaults.threads=h->cores>0?h->cores:1;
    if (defaults.threads>256) defaults.threads=256;
    defaults.slots.value=1; defaults.kv.value=-1;
    defaults.model.mtp=1; defaults.model.engram_direct=1;
    plan_checked(h,meta,draft_path,&defaults,p);
}

void auto_plan_meta(const Hardware *h, const ModelMeta *meta, const char *model_path,
                    const char *draft_path, AutoPlan *p) {
    if (!meta) { memset(p, 0, sizeof *p); plan_fail(p, "no Auto plan: missing validated metadata"); return; }
    auto_plan_effective(h, meta, model_path, draft_path, NULL, p);
}

void auto_plan(const Hardware *h, const ModelFileInfo *fi, const char *model_path,
               const char *draft_path, AutoPlan *p) {
    if (!model_path || !*model_path) {
        plan_from_view(h, fi, NULL, NULL, draft_path, NULL, p);  /* no local model was supplied */
        return;
    }
    ModelMeta *meta = NULL;
    ModelMetaStatus rc = model_meta_open(model_path, &meta, NULL, 0);
    if (rc != MODEL_META_OK) {
        memset(p, 0, sizeof *p);
        const char *msg = rc == MODEL_META_ABSENT ? "no Auto plan: supplied model file not found" :
                          rc == MODEL_META_UNSUPPORTED ? "no Auto plan: unsupported model metadata" :
                          rc == MODEL_META_MALFORMED ? "no Auto plan: malformed or incomplete model metadata" :
                          rc == MODEL_META_NOMEM ? "no Auto plan: model directory allocation failed" :
                          "no Auto plan: cannot read supplied model directory";
        plan_fail(p, msg); return;
    }
    auto_plan_meta(h, meta, model_path, draft_path, p);
    model_meta_free(meta);
}

const char *auto_origin_name(AutoOrigin origin) {
    switch (origin) {
        case AUTO_SRC_CLI: return "CLI pin";
        case AUTO_SRC_INI: return "manual INI pin";
        case AUTO_SRC_PROFILE: return "compatible profile";
        case AUTO_SRC_RULE: return "hardware rule";
        case AUTO_SRC_SAVED: return "saved generated value";
        default: return "built-in default";
    }
}
/* Keep diagnosis separate from actionable plan items. An infeasible plan
   can retain the ledger but must never publish any settings. */
void auto_print_pressure(const AutoPlan *p, const AutoInputs *in,
                         const ModelFileInfo *fi, FILE *f) {
    if (!p || !f || !p->error || p->costs.fit!=AUTO_FIT_INFEASIBLE) return;
    const AutoCosts *c=&p->costs;
    const ModelMemory *m=&c->bytes;
    fprintf(f,"  Estimated CPU peak %.2f GiB",gib(c->shared_peak));
    if (c->available_known) fprintf(f,", available %.2f GiB",gib(c->host_available));
    else fputs(", available unknown",f);
    if (c->capacity_known) fprintf(f,", installed %.2f GiB",gib(c->host_capacity));
    if (c->available_known && c->shared_peak>c->host_available)
        fprintf(f,", short by %.2f GiB",gib(c->shared_peak-c->host_available));
    fputs(".\n",f);
    uint64_t engram=fi && in && in->engram.value && fi->engram_bytes<=m->cache ? fi->engram_bytes : 0;
    fprintf(f,"  Planned weight cache %.2f GiB (includes %.2f GiB Engram), repack %.2f, KV %.2f, index %.2f GiB.\n"
              "  Recurrent %.2f, undo %.2f, scratch %.2f, snapshots %.2f, temporary %.2f, draft %.2f GiB.\n",
            gib(m->cache),gib(engram),gib(m->repack),gib(m->kv),gib(m->head_index),
            gib(m->recurrent),gib(m->undo),gib(m->scratch),gib(m->snapshots),gib(m->temporary),gib(m->draft));
    if (!in) return;
    const char *relax[]={
        auto_fixed(in->preload.origin) && in->preload.value && m->cache>engram ? "preload":NULL,
        auto_fixed(in->engram.origin) && engram ? "engram_cache":NULL,
        auto_fixed(in->repack_origin) && m->repack ? "repack":NULL,
        in->repack_experts_origin==AUTO_SRC_CLI && m->repack ? "repack_experts":NULL,
        auto_fixed(in->context.origin) && in->context.value>4096 ? "context":NULL,
        auto_fixed(in->batch.origin) && in->batch.value>SPEC_MAX+1 ? "batch":NULL
    };
    int any=0;
    for (size_t i=0;i<sizeof relax/sizeof *relax;++i) if (relax[i]) {
        if (!any++) fputs("  To relax these constraints append",f);
        fprintf(f," --auto-unpin %s",relax[i]);
    }
    if (any) fputc('\n',f);
    fputs("  Try --auto --dry-run with the same model for a fresh CPU estimate, or free RAM and retry.\n",f);
}

void auto_print_plan(const AutoPlan *p, FILE *f, const char *ind) {
    if (p->error) { fprintf(f, "%s%s; no recommendations were retained\n", ind, p->error); return; }
    for (int i = 0; i < p->n; i++) {
        const AutoItem *it = &p->item[i];
        fprintf(f, "%s%-17s = %s%s%s  [%s] %s\n", ind, it->key, it->is_str ? "\"" : "",
                it->val, it->is_str ? "\"" : "", auto_origin_name(it->origin), it->why);
    }
    for (int i = 0; i < p->nnotes; i++) fprintf(f, "%s* %s\n", ind, p->notes[i]);
}

int auto_wants_draft(const Hardware *h) { return !h->forbid_auto_draft && tier_of(h) >= TIER_HIGH; }

void auto_print_models(const Hardware *h, FILE *f) {
    int t = tier_of(h);
    double ram = gib(h->ram_total);
    const char *r4 = "Topurrra/Qwen4-35B-A3B-VKLM", *r35 = "Topurrra/Qwen3.5-4B-VKLM";
    fprintf(f, "Models for this PC (vkllm --pull REPO[:FILE] --auto downloads and runs one):\n");
    if (!have_ram_total(h) || !have_ram_avail(h) || host_room_gib(h) <= 0) {
        fprintf(f, "  Host headroom unavailable or zero: no model fit established. Inspect local metadata and available RAM before selecting.\n");
        return;
    }
    if (ram < 24) {
        fprintf(f, "  1. Qwen3.5-4B Q4 (3.1 GB)       --pull %s\n", r35);
        fprintf(f, "     (the Qwen4-35B-A3B files are 27-33 GB: too big for %.0f GB of RAM)\n", ram);
        return;
    }
    switch (t) {
    case TIER_CPU: case TIER_IGPU: case TIER_SMALL:
        fprintf(f, "  1. Qwen3.5-4B Q4 (3.1 GB)       --pull %s%s\n", r35, t == TIER_SMALL ? "   (check actual GPU budget)" : "");
        if (ram >= 32) fprintf(f, "  2. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm   (gpu_experts = 0; slower, needs the RAM)\n", r4);
        break;
    case TIER_MID:
        if (ram >= 32) fprintf(f, "  1. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm   (hot-expert cache%s)\n", r4, ram >= 60 ? ", Engram in RAM" : "");
        fprintf(f, "  %d. Qwen3.5-4B Q4 (3.1 GB)       --pull %s   (smaller GPU candidate; verify budget)\n", ram >= 32 ? 2 : 1, r35);
        if (ram >= 32) fprintf(f, "  3. Qwen4-35B-A3B Q3 (29 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q3.vklm   (smaller, perplexity +3%%)\n", r4);
        break;
    case TIER_HIGH:
        fprintf(f, "  1. Qwen4-35B-A3B IQ2mix (27 GB) --pull %s:Qwen4-35B-A3B-Heretic-IQ2mix.vklm --auto   (check expert fit%s)\n", r4, auto_wants_draft(h) ? ", DFlash2 candidate" : "");
        fprintf(f, "  2. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm --auto   (hot-expert cache, best quality)\n", r4);
        break;
    default:
        fprintf(f, "  1. Qwen4-35B-A3B Q4 (33 GB)     --pull %s:Qwen4-35B-A3B-Heretic-Q4.vklm --auto   (check expert fit%s)\n", r4, auto_wants_draft(h) ? ", DFlash2 candidate" : "");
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

/* Opt-in, bounded synthetic calibration. Never load a model, enter Vulkan,
   download anything or turn this slice of CPU throughput into model tok/s. */
#include <time.h>
#include <errno.h>
#include <inttypes.h>
#define CAL_TEXT_MAX 8192
#define CAL_MAX_RATE UINT64_C(100000000000000)
#define CAL_COLS 512
#define CAL_BATCH_ROWS 512
#define CAL_DECODE_ROWS 8192
static const char *const profile_names[]={"balanced","speed","battery","quality"};
const char *auto_profile_name(AutoProfile p) {return (unsigned)p<4?profile_names[p]:"invalid";}
int auto_profile_parse(const char *s,AutoProfile *p) {
    for(int i=0;i<4;++i) if(!strcmp(s,profile_names[i])) {*p=(AutoProfile)i;return 0;}
    return -1;
}
const char *auto_cal_status(AutoCalStatus s) {
    static const char *const names[]={"matched","missing; hardware rules","stale or incompatible; hardware rules",
                                     "invalid; hardware rules","unavailable; hardware rules"};
    return (unsigned)s<5?names[s]:"unknown";
}
static uint64_t cal_hash(uint64_t h,const void *data,size_t n) {
    const unsigned char *p=data; while(n--) {h^=*p++;h*=UINT64_C(1099511628211);}return h;
}
static uint64_t cal_key(const AutoGpuCollection *g,AutoProfile profile) {
    const Hardware *h=&g->hw;
    if(h->fake || h->cores<=0 || h->threads<=0 || !h->isa || !h->ram_total_valid) return 0;
    const char rev[]="vkllm.cal/1 cpuq4-512-8192-512-raw64 v1 " __DATE__ " " __TIME__;
    uint64_t x=cal_hash(UINT64_C(14695981039346656037),rev,sizeof rev);
    x=cal_hash(x,h->cpu,strlen(h->cpu));x=cal_hash(x,h->isa,strlen(h->isa));
    const uint64_t scope[]={h->ram_total,(unsigned)h->cores,(unsigned)h->threads,(unsigned)history_power(),
         (unsigned)profile,g->decision.allowed,(unsigned)g->evidence.q4,history_build_stamp()};
    if(!scope[7]) return 0;
    x=cal_hash(x,scope,sizeof scope);
    if(g->decision.allowed) {
        int i=g->result.selected;
        if(g->payload!=AUTO_PAYLOAD_VALID || g->result.kind!=GPU_RESULT_Q4_OK || i<0 || i>=g->result.devices.count) return 0;
        const GpuCatalogDevice *d=&g->result.devices.dev[i];
        const uint32_t id[]={d->vendor,d->product,d->kind,d->driver_version,d->driver_id,d->api_version,d->subgroup};
        x=cal_hash(x,id,sizeof id);x=cal_hash(x,d->uuid,sizeof d->uuid);
    }
    /* ISA dispatch can be tuned without changing the nominal hardware. */
    const char *const vars[]={"VKLLM_POOL_SPIN","VKLLM_POOL_WAIT","VKLLM_POOL_PRIO"};
    for(size_t i=0;i<sizeof vars/sizeof *vars;++i) {
        const char *v=getenv(vars[i]);x=cal_hash(x,v?v:"",v?strlen(v)+1:1);
    }
    return x?x:1;
}
int auto_tune_equal(TunePlan a,TunePlan b) {
    return a.threads==b.threads && a.batch==b.batch && a.repack==b.repack &&
           a.layers==b.layers && a.experts==b.experts && a.cache_mb==b.cache_mb;
}

AutoFit auto_tune_price(const Hardware *hw,const ModelMeta *meta,const AutoInputs *in,
                        TunePlan p,AutoCosts *cost) {
    memset(cost,0,sizeof *cost);
    cost->fit=AUTO_FIT_UNSUPPORTED;
    if (!hw || hw->fake || !meta || !in || !in->typed || in->server_snapshots ||
        model_meta_gguf_info(meta) || !in->admission || in->admission->conflict ||
        p.threads<1 || p.threads>256 || p.layers<0 || p.layers>model_meta_info(meta)->layers ||
        p.batch<1 || (unsigned)p.repack>1 || p.cache_mb<0 || p.experts<0 ||
        p.experts>p.layers || (p.layers && !(in->admission->allowed&AUTO_GPU_DECODE)) ||
        (!p.layers && ((in->admission->required&AUTO_GPU_DECODE) || p.experts || p.cache_mb)) ||
        (in->admission->required&(AUTO_GPU_PREFILL_ONLY|AUTO_GPU_DRAFT))) return cost->fit;
    ModelOptions o=in->model;
    if (o.gpu_prefill_only || o.draft_gpu_layers || (o.draft_model && *o.draft_model) ||
        (o.solospec && *o.solospec) || (o.kv_ssd && *o.kv_ssd) || o.control_vector ||
        (p.threads!=in->threads && (in->pool_fixed || auto_fixed(in->threads_origin))) ||
        (p.batch!=o.batch && auto_fixed(in->batch.origin)) ||
        (p.layers!=in->layers.value && auto_fixed(in->layers.origin)) ||
        (p.experts!=o.gpu_experts && experts_explicit(in)) ||
        (p.cache_mb!=o.gpu_expert_cache && expert_cache_explicit(in)) ||
        (p.repack!=o.repack && auto_fixed(in->repack_origin))) return cost->fit;
    o.gpu_layers=p.layers; o.gpu_experts=p.experts; o.gpu_expert_cache=p.cache_mb;
    o.batch=p.batch; o.repack=p.repack;
    AutoCandidate v={.o=o,.threads=p.threads,.slots=1,.gpu_layers=p.layers};
    return price_plan(hw,meta,NULL,in,&v,cost);
}

uint64_t auto_tune_machine(const AutoGpuCollection *g,AutoProfile profile) {
    uint64_t k=cal_key(g,profile);
    if (!k) return 0;
    TuneTopology t;
    tune_topology(&t);
    uint64_t data[]={t.physical,t.logical,t.classes,t.l2_bytes,t.l3_bytes,t.power,
                     g->decision.required,g->hw.has_gpu?g->hw.gpu.vram:0};
    return cal_hash(k,data,sizeof data);
}

static int cal_path(char *dst,size_t cap,const char *dir,AutoProfile p) {
    if((unsigned)p>3) return -1;
    int n=snprintf(dst,cap,"%s/cal-v1-%s.txt",dir,profile_names[p]); return n>=0 && (size_t)n<cap?0:-1;
}
/* Strict integers, fixed ASCII grammar, no unbounded sscanf conversions. */
static int cal_uint(const char **pp,uint64_t *v,char delim) {
    const char *p=*pp; uint64_t x=0;
    if(*p<'0'||*p>'9') return -1;
    do {unsigned d=(unsigned)(*p++-'0');if(x>(UINT64_MAX-d)/10) return -1;x=x*10+d;} while(*p>='0'&&*p<='9');
    if(*p!=delim) return -1;
    *pp=p+1;*v=x;return 0;
}
static int cal_decode(const char *p,AutoCalRecord *r) {
    uint64_t h[6];
    if(strncmp(p,"VKCAL1 ",7)) return -1;
    p+=7;
    for(int i=0;i<6;++i) if(cal_uint(&p,h+i,i==5?'\n':' ')) return -1;
    if(!h[0]||h[1]>3||!h[2]||h[3]>(UINT64_C(64)<<20)||h[3]<(UINT64_C(4)<<20)||
       h[3]%(UINT64_C(1)<<20)||h[5]<1 || h[5]>48) return -1;
    r->key=h[0];r->profile=(int)h[1];r->utc=h[2];r->raw_bytes=h[3];r->elapsed_ms=h[4];r->nrows=(int)h[5];
    for(int i=0;i<r->nrows;++i) {
        uint64_t v[6];
        for(int j=0;j<6;++j) if(cal_uint(&p,v+j,j==5?'\n':' ')) return -1;
        if(v[0]<CAL_STREAM||v[0]>CAL_DOWNLOAD||v[1]>256||v[2]>256||!v[3]||v[3]>3||
           !v[4]||v[4]>CAL_MAX_RATE||v[5]>CAL_MAX_RATE||(v[3]==1&&v[5]))return -1;
        if(v[0]<=CAL_Q4_PACKED) {
            if(!v[1] || (v[0]==CAL_STREAM?v[2]!=0:
                !(v[2]==1||v[2]==32||v[2]==64||v[2]==128||v[2]==256)))return -1;
        } else if(v[1] || (v[0]==CAL_GPU_Q4?v[2]!=1:v[2]!=0)) return -1;
        for(int k=0;k<i;++k) if(r->rows[k].kind==(int)v[0]&&r->rows[k].width==(int)v[1]&&r->rows[k].batch==(int)v[2])return -1;
        r->rows[i]=(AutoCalRow){(int)v[0],(int)v[1],(int)v[2],(int)v[3],v[4],v[5]};
    }
    return *p?-1:0;
}
AutoCalStatus auto_cal_read(const AutoGpuCollection *g,AutoProfile profile,AutoCalRecord *out) {
    if(!out || !g || (unsigned)profile>3) return CAL_UNAVAILABLE;
    memset(out,0,sizeof *out);
    uint64_t key=cal_key(g,profile); if(!key) return CAL_UNAVAILABLE;
    char dir[4096],path[4352],buf[CAL_TEXT_MAX+1];int d=history_dir(dir,sizeof dir,0);
    if(d || cal_path(path,sizeof path,dir,profile))return d==1?CAL_MISSING:CAL_UNAVAILABLE;
    size_t n=0;int io=history_read_bytes(path,buf,sizeof buf,&n);
    if(io)return io==1?CAL_MISSING:io==-2?CAL_INVALID:CAL_UNAVAILABLE;
    if(!n||n>CAL_TEXT_MAX||memchr(buf,0,n))return CAL_INVALID;
    buf[n]=0;AutoCalRecord tmp={0};if(cal_decode(buf,&tmp))return CAL_INVALID;
    time_t t=time(NULL);if(t==(time_t)-1 || tmp.utc>(uint64_t)t || (uint64_t)t-tmp.utc>14*86400 ||
       tmp.key!=key || tmp.profile!=(int)profile)return CAL_STALE;
    *out=tmp;return CAL_MATCH;
}
static int cal_write(const char *path,const AutoCalRecord *r) {
    char buf[CAL_TEXT_MAX];int n=snprintf(buf,sizeof buf,"VKCAL1 %"PRIu64" %d %"PRIu64" %"PRIu64" %"PRIu64" %d\n",
        r->key,r->profile,r->utc,r->raw_bytes,r->elapsed_ms,r->nrows);
    if(n<0||(size_t)n>=sizeof buf)return -1;
    for(int i=0;i<r->nrows;++i) {
        const AutoCalRow *v=r->rows+i;
        int k=snprintf(buf+n,sizeof buf-(size_t)n,"%d %d %d %d %"PRIu64" %"PRIu64"\n",v->kind,v->width,v->batch,v->n,v->mean_Bps,v->sd_Bps);
        if(k<0 || (size_t)k>=sizeof buf-(size_t)n)return -1;
        n+=k;
    }
    return atomic_write_utf8(path,buf,(size_t)n);
}
static int obs_path(char *path, size_t cap, const char *dir);
int auto_cal_reset(void) {
    char dir[4096],path[4352];int d=history_dir(dir,sizeof dir,0);
    if(d==1)return 0;
    HistoryLock l;if(d || history_lock(dir,&l)) return -1;
    int rc=0;for(int p=0;p<4;++p) if(cal_path(path,sizeof path,dir,(AutoProfile)p)||history_unlink(path))rc=-1;
    /* Register exact filenames only; never remove the directory or user content. */
    if (obs_path(path, sizeof path, dir) || history_unlink(path)) rc = -1;
    int n=snprintf(path,sizeof path,"%s/" TUNE_HISTORY_FILE,dir);
    if (n<0 || (size_t)n>=sizeof path || history_unlink(path)) rc=-1;
    history_unlock(&l);return rc;
}
int auto_cal_threads(const AutoCalRecord *r,AutoProfile p,int cap) {
    if(!r || r->profile!=(int)p || r->nrows<1 || r->nrows>48 || cap<=0) return 0;
    uint64_t best=0;int count=0;
    for(int i=0;i<r->nrows;++i) {
        const AutoCalRow *v=r->rows+i;
        if(v->kind==CAL_Q4_FOUR && v->batch==1 && v->width<=cap &&
           v->n==3 && v->sd_Bps<=v->mean_Bps/8) {++count;if(v->mean_Bps>best)best=v->mean_Bps;}
    }
    if(count<2) return 0;
    int pick=0;
    for(int i=0;i<r->nrows;++i) {
        const AutoCalRow *v=r->rows+i;
        if(v->kind==CAL_Q4_FOUR&&v->batch==1&&v->width<=cap&&v->n==3&&v->sd_Bps<=v->mean_Bps/8&&
           (double)v->mean_Bps>=(double)best*(p==CAL_SPEED?0.97:p==CAL_BATTERY?0.85:0.92)&&(!pick||v->width<pick))pick=v->width;
    }
    return pick;
}
uint64_t auto_stream_sum(const uint64_t *p,size_t n) {
    uint64_t a=0,b=0,c=0,d=0;
    for(size_t i=0;i<n;i+=4){a+=p[i];b+=p[i+1];c+=p[i+2];d+=p[i+3];}return a+b+c+d;
}

typedef struct {
    QMat w; uint8_t *mem; size_t bytes; float *xf,*xd; int8_t *xq;
    int kind,batch; volatile double sink[256];
} CalWork;
static void cal_job(void *arg,int task,int tid) {
    CalWork *c=arg;
    if(c->kind==CAL_STREAM) {
        size_t n=c->bytes/(256*sizeof(uint64_t));
        c->sink[tid]=(double)auto_stream_sum((const uint64_t *)c->mem+(size_t)task*n,n);
        return;
    }
    /* Tasks have 16 weight rows like the engine; no model buffers, weights
       from disk, or synthetic generation. Batches really visit each activation. */
    double sum=0;
    for(int r=task*16;r<task*16+16;r+=4) {
        for(int t=0;t<c->batch;t+=4) {
            int nt=c->batch==1?1:4;
            const float *xf=c->xf+(size_t)t*CAL_COLS,*xd=c->xd+t*XD_ROW(CAL_COLS/QBLOCK);
            const int8_t *xq=c->xq+(size_t)t*CAL_COLS;
            float res[16];
            if(c->kind==CAL_Q4_ROW)
                for(int k=0;k<4;++k)dot_rows(&c->w,r+k,nt,xf,CAL_COLS,xq,xd,CAL_COLS,res+k*nt);
            else dot_rows4(&c->w,r,nt,xf,CAL_COLS,xq,xd,CAL_COLS,res);
            sum+=res[0]+res[4*nt-1];
        }
    }
    c->sink[tid]=sum;
}
static int cal_sample(CalWork *c,AutoCalRecord *r,int kind,int width,int batch,double deadline) {
    if(r->nrows>=48)return -1;
    c->kind=kind;c->batch=batch;
    int rows=batch>1?CAL_BATCH_ROWS:CAL_DECODE_ROWS;
    c->w.rows=rows;c->w.type=WT_Q4;
#if defined(__x86_64__) || defined(_M_X64)
    /* Same private tag as model.c/kernels.c. All fixture bytes are 0x33:
       transposing the groups/nibbles leaves the Q4 matrix unchanged. */
    if(kind==CAL_Q4_PACKED)c->w.type=41;
#else
    if(kind==CAL_Q4_PACKED)return 0;
#endif
    int tasks=kind==CAL_STREAM?256:rows/16;
    double bytes=kind==CAL_STREAM?(double)c->bytes:(double)c->w.row_bytes*rows*batch;
    double mean=0,m2=0;
    for(int i=0;i<=3;++i) {
        if(ctrlc_pressed() || now_sec()>=deadline)return -1;
        double t=now_sec();pool_run(cal_job,c,tasks);double dt=now_sec()-t;
        if(!(dt>0) || !isfinite(dt) || !(bytes/dt>=1) || bytes/dt>CAL_MAX_RATE)return 0;
        if(i) {double value=bytes/dt,d=value-mean;mean+=d/i;m2+=d*(value-mean);}
    }
    r->rows[r->nrows++]=(AutoCalRow){kind,width,batch,3,(uint64_t)(mean+0.5),(uint64_t)(sqrt(fmax(0,m2/2))+0.5)};
    return 1;
}
static const char *cal_kind(int k) {
    static const char *const s[]={"?","stream-read","Q4 row","Q4 four-row","Q4 packed-four","GPU Q4","upload","download"};
    return k>=1&&k<=7?s[k]:"?";
}
int auto_calibrate(const AutoGpuCollection *g,AutoProfile p,int pin,FILE *f) {
    if(!g || !f || (unsigned)p>3)return 1;
    const Hardware *h=&g->hw; uint64_t key=cal_key(g,p);
    if(!key || !h->ram_avail_valid || h->ram_avail<(UINT64_C(128)<<20) || kernels_cpu_check()) {
        fputs("calibration unavailable: real compatible CPU, known memory headroom and engine identity required; existing history retained\n",f);return 1;
    }
    int limit=h->threads<64?h->threads:64;
    uint64_t memlimit=h->ram_avail/(UINT64_C(32)<<20);
    if((uint64_t)limit>memlimit)limit=(int)memlimit;
    if(pin<0 || pin>limit){fputs("calibration: pinned threads outside bounded calibration capacity; unchanged\n",f);return 1;}
    if(pin)limit=pin;
    char dir[4096],path[4352];HistoryLock l;
    if(history_dir(dir,sizeof dir,1)||cal_path(path,sizeof path,dir,p)||history_lock(dir,&l)) {
        fputs("calibration unavailable: local history busy or inaccessible; unchanged\n",f);return 1;
    }
    double start=now_sec(),deadline=start+30;int rc=1;
    AutoCalRecord r={0};r.key=key;r.profile=p;
    uint64_t mib=h->ram_avail/(UINT64_C(32)<<20);if(mib>64)mib=64;
    CalWork c={0};c.bytes=(size_t)mib<<20;r.raw_bytes=c.bytes;
    c.mem=calibration_alloc64(c.bytes);c.xf=calibration_alloc64(256*CAL_COLS*sizeof(float));
    c.xq=calibration_alloc64(256*CAL_COLS);c.xd=calibration_alloc64(256*XD_ROW(CAL_COLS/QBLOCK)*sizeof(float));
    if(!c.mem||!c.xf||!c.xq||!c.xd)goto done;
    kernels_init();c.w=(QMat){c.mem,WT_Q4,CAL_DECODE_ROWS,CAL_COLS,qmat_row_bytes(WT_Q4,CAL_COLS)};
    if(c.w.row_bytes*CAL_DECODE_ROWS>c.bytes)goto done;
    for(size_t at=0;at<c.bytes;at+=(size_t)1<<20){
        if(ctrlc_pressed())goto done;
        memset(c.mem+at,0x33,(size_t)1<<20);
    }
    for(int t=0;t<256;++t) {
        float *x=c.xf+t*CAL_COLS;
        for(int j=0;j<CAL_COLS;++j)x[j]=(float)(((t+j)%31)-15)*0.0625f;
        quantize_row_q8(x,c.xq+t*CAL_COLS,c.xd+t*XD_ROW(CAL_COLS/QBLOCK),CAL_COLS);
    }
    limit=calibration_pool_init(limit);
    if(pin>limit)goto done;
    int widths[]={1,h->cores/2,h->cores,limit};
    for(int i=0;i<4;++i) {
        int w=pin?pin:widths[i];
        if(w<=0||w>limit || (pin&&i))continue;
        int dup=0;for(int j=0;!pin&&j<i;++j)if(widths[j]==w)dup=1;
        if(dup)continue;
        calibration_pool_width(w);
        int ks[]={CAL_STREAM,CAL_Q4_ROW,CAL_Q4_FOUR,CAL_Q4_PACKED,CAL_Q4_FOUR,CAL_Q4_FOUR,CAL_Q4_FOUR,CAL_Q4_FOUR};
        int bs[]={0,1,1,1,32,64,128,256};
        for(int j=0;j<8;++j)if(cal_sample(&c,&r,ks[j],w,bs[j],deadline)<0) goto done;
    }
    if(!r.nrows || ctrlc_pressed() || now_sec()>=deadline) goto done;
    if(g->decision.allowed && g->payload==AUTO_PAYLOAD_VALID && g->result.kind==GPU_RESULT_Q4_OK &&
       g->result.q4_gbs*1e9>=1 && g->result.q4_gbs*1e9<=CAL_MAX_RATE)
        r.rows[r.nrows++]=(AutoCalRow){CAL_GPU_Q4,0,1,1,(uint64_t)(g->result.q4_gbs*1e9+0.5),0};
    time_t utc=time(NULL); if(utc==(time_t)-1 || cal_key(g,p)!=key)goto done;
    r.utc=(uint64_t)utc;r.elapsed_ms=(uint64_t)((now_sec()-start)*1000+0.5);
    if(ctrlc_pressed() || cal_write(path,&r))goto done;
    fprintf(f,"calibration %s: %"PRIu64" ms CPU phase, raw streaming set %"PRIu64" MiB (may fit cache); effective Q4 rates are logical bytes, not physical DRAM or model tokens/s\n",
            auto_profile_name(p),r.elapsed_ms,r.raw_bytes>>20);
    for(int i=0;i<r.nrows;++i) {
        const AutoCalRow *v=r.rows+i;
        fprintf(f,"  %s width=%d batch=%d n=%d mean=%.3f GB/s sample-sd=%.3f GB/s variance=",
            cal_kind(v->kind),v->width,v->batch,v->n,(double)v->mean_Bps/1e9,(double)v->sd_Bps/1e9);
        if(v->n>1)fprintf(f,"%.6g (GB/s)^2%s\n",pow((double)v->sd_Bps/1e9,2),v->sd_Bps>v->mean_Bps/8?" (noisy)":"");
        else fputs("unknown (single observation)\n",f);
    }
    if(!g->decision.allowed)fputs("  GPU Q4: unknown (no approved route)\n",f);
    fputs("  GPU prefill and H2D/D2H: unknown (no isolated timing contract); no model-specific or energy evidence\n",f);
    rc=0;
done:
    aligned_free(c.mem);aligned_free(c.xf);aligned_free(c.xq);aligned_free(c.xd);
    if(rc){if(ctrlc_pressed()){rc=130;fputs("calibration cancelled; previous history retained\n",f);}
        else fputs("calibration incomplete, expired or not persisted; previous history retained\n",f);}
    history_unlock(&l);return rc;
}

/* Aggregate real-session latency. Store only numbers in a strict ASCII grammar.
   This cache does not feed GPU admission, hardware calibration or runtime tuning. */
#define OBS_RECORDS 96
#define OBS_TEXT_MAX 32768
#define OBS_TTL (UINT64_C(14) * 86400)
#define OBS_MAX_N UINT64_C(1000000)
#define OBS_MAX_US UINT64_C(3600000000)
#define OBS_MAX_UNITS ((uint64_t)INT_MAX)
static const char obs_leaf[] = "latency-v1.txt";

typedef struct {
    AutoLatencyStage agg;
    uint64_t utc;
    int metric;
} AutoLatencyRow;
struct AutoLatencyBook {
    uint64_t generation;
    int n;
    AutoLatencyRow row[OBS_RECORDS];
};
const char *auto_latency_metric_name(AutoLatencyMetric m) {
    static const char *const names[] = {
        "process_model_load", "fresh_prefill", "warm_prefix_restore", "short_decode",
        "sustained_decode", "first_model_answer_ready", "first_valid_tool_ready"
    };
    return (unsigned)m < OBS_METRICS ? names[m] : "unknown";
}
const char *auto_latency_status_name(AutoLatencyStatus s) {
    static const char *const names[] = {
        "disabled", "snapshot_available", "no_prior_history", "invalid_or_unsupported_history",
        "history_inaccessible", "unknown_match_scope", "failed", "cancelled",
        "not_useful", "unsuitable_partial", "invalid_or_anomalous_timing", "eligible"
    };
    return (unsigned)s < sizeof names / sizeof *names ? names[s] : "unknown";
}
/* A cooldown is time, not request count. The next trial requires two repeated
   matched baseline observations; even a win is limited to one confirmation. */
static int sustain_matches(const AutoSustainEvidence *a, const AutoSustainEvidence *b) {
    return a->key == b->key && a->work == b->work && a->committed == b->committed &&
           a->band == b->band && abs(a->early_pos - b->early_pos) <= 4 &&
           abs(a->late_pos - b->late_pos) <= 4;
}

int auto_sustain_choose(AutoSustainPilot *p, uint64_t key, double now) {
    if (!key || now < p->cooldown) return 0;
    if (p->baseline.key != key || now - p->last > 900.0) {
        p->baseline.key=0; p->matched=p->accepted=0;
        return 0;
    }
    return p->matched >= 2;
}

const char *auto_sustain_observe(AutoSustainPilot *p, const AutoSustainEvidence *e,
                                 AutoProfile profile, int reduced, double now) {
    if (reduced) {
        const AutoSustainEvidence *b = &p->baseline;
        /* Match the same sustained phase and work, not reduced late vs baseline
           early. Never interpret a timing improvement as an energy estimate. */
        if (e && sustain_matches(b,e) && e->late <= b->late * .97 &&
            e->late_max <= b->late_max * 1.05 && e->early <= b->early * 1.05 &&
            !p->accepted) {
            p->accepted=1; p->last=now;
            return "reduced-confirmation-armed";
        }
        const char *out = !e || !sustain_matches(b,e) ? "incomparable-restored" :
            p->accepted && e->late <= b->late * .97 &&
            e->late_max <= b->late_max * 1.05 && e->early <= b->early * 1.05 ?
            "confirmation-complete-restored" : "no-clear-win-restored";
        p->baseline.key=0; p->matched=p->accepted=0;
        p->cooldown=now+120.0;
        return out;
    }
    if (now < p->cooldown) return "cooldown";
    if (!e) {
        p->baseline.key=0; p->matched=p->accepted=0;
        return "insufficient-matched-evidence";
    }
    if (e->late < e->early * (profile == CAL_BATTERY ? 1.15 : 1.20)) {
        p->baseline.key=0; p->matched=p->accepted=0;
        return "no-matched-slowdown";
    }
    if (p->matched && now - p->last <= 900.0 && sustain_matches(&p->baseline,e) &&
        e->late <= p->baseline.late * 1.15 && p->baseline.late <= e->late * 1.15 &&
        e->early <= p->baseline.early * 1.15 && p->baseline.early <= e->early * 1.15) {
        if (p->matched < 2) p->matched++;
        /* Use the faster baseline, not whichever baseline makes a trial win. */
        if (e->late < p->baseline.late) p->baseline=*e;
    } else {
        p->baseline=*e; p->matched=1;
    }
    p->accepted=0; p->last=now;
    return p->matched >= 2 ? "reduced-trial-armed" : "collecting-baseline";
}

uint64_t auto_latency_hash(uint64_t key, const void *bytes, size_t n) {
    uint64_t h = cal_hash(key ? key : UINT64_C(14695981039346656037), bytes, n);
    return h ? h : UINT64_C(1);
}
static int obs_path(char *path, size_t cap, const char *dir) {
    int n = snprintf(path, cap, "%s/%s", dir, obs_leaf);
    return n >= 0 && (size_t)n < cap ? 0 : -1;
}
static int obs_valid(uint64_t now, uint64_t utc) {
    return utc && utc <= now && now - utc <= OBS_TTL;
}
static int obs_read(const char *path, AutoLatencyBook *b, char *text) {
    memset(b, 0, sizeof *b);
    size_t n = 0;
    int rc = history_read_bytes(path, text, OBS_TEXT_MAX + 1, &n);
    if (rc) return rc;
    if (!n || n > OBS_TEXT_MAX || memchr(text, 0, n)) return -2;
    text[n] = 0;
    const char *p = text;
    uint64_t count;
    if (strncmp(p, "VKOBS1 ", 7)) return -2;
    p += 7;
    if (cal_uint(&p, &b->generation, ' ') || !b->generation ||
        cal_uint(&p, &count, '\n') || count > OBS_RECORDS) return -2;
    b->n = (int)count;
    for (int i = 0; i < b->n; ++i) {
        uint64_t v[11];
        for (int j = 0; j < 11; ++j)
            if (cal_uint(&p, v + j, j == 10 ? '\n' : ' ')) return -2;
        /* key metric utc count sum min max compared positive negative units */
        if (!v[0] || v[1] >= OBS_METRICS || !v[2] || !v[3] || v[3] > OBS_MAX_N ||
            !v[5] || v[5] > v[6] || v[6] > OBS_MAX_US ||
            v[4] < v[3] * v[5] || v[4] > v[3] * v[6] || v[7] > v[3] ||
            v[8] > v[7] * OBS_MAX_US || v[9] > v[7] * OBS_MAX_US ||
            v[10] > v[3] * OBS_MAX_UNITS) return -2;
        for (int j = 0; j < i; ++j)
            if (b->row[j].metric == (int)v[1] && b->row[j].agg.key == v[0]) return -2;
        b->row[i] = (AutoLatencyRow){
            {v[0], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], 0}, v[2], (int)v[1]
        };
    }
    return *p ? -2 : 0;
}
static int obs_write(const char *path, const AutoLatencyBook *b, char *text);
static uint64_t obs_generation(const AutoLatencyBook *b, time_t now) {
    /* Epoch only, not a persisted process address, model identity or user string. */
    const uint64_t data[] = {(uint64_t)now, history_build_stamp(), (uintptr_t)b};
    double tick = now_sec();
    return auto_latency_hash(auto_latency_hash(0, data, sizeof data), &tick, sizeof tick);
}
AutoLatencyBook *auto_latency_begin(AutoLatencyTurn *t) {
    memset(t, 0, sizeof *t);
    t->lookup = OBS_NO_ACCESS;
    char dir[4096], path[4352];
    int d = history_dir(dir, sizeof dir, 0);
    if (d < 0) return NULL;
    AutoLatencyBook *b = malloc(sizeof *b);
    char *text = malloc(OBS_TEXT_MAX + 1);
    int r = !b || !text ? -1 : d == 1 ? 1 : obs_path(path, sizeof path, dir) ? -1 : obs_read(path, b, text);
    if (r == 1) {
        /* Initialize an EMPTY epoch before a live timed sample, so a reset
           during its lifetime defeats even a never-before-recorded run. */
        HistoryLock lock;
        r = -1;
        if (!history_dir(dir, sizeof dir, 1) && !obs_path(path, sizeof path, dir) && !history_lock(dir, &lock)) {
            r = obs_read(path, b, text);
            if (r == 1) {
                time_t now = time(NULL);
                if (now > 0) {
                    b->generation = obs_generation(b, now);
                    r = obs_write(path, b, text);
                } else r = -1;
            }
            history_unlock(&lock);
        }
    }
    free(text);
    if (r) {
        free(b);
        t->lookup = r == 1 ? OBS_NO_HISTORY : r == -2 ? OBS_BAD_HISTORY : OBS_NO_ACCESS;
        return NULL;
    }
    time_t now = time(NULL);
    if (now <= 0) { free(b); return NULL; }
    int n = 0;
    for (int i = 0; i < b->n; ++i)
        if (obs_valid((uint64_t)now, b->row[i].utc)) b->row[n++] = b->row[i];
    b->n = n;
    t->generation = b->generation;
    t->lookup = n ? OBS_READY : OBS_NO_HISTORY;
    return b;
}
void auto_latency_release(AutoLatencyBook *b) { free(b); }
void auto_latency_prior(AutoLatencyTurn *t, const AutoLatencyBook *b, AutoLatencyMetric m, uint64_t scope) {
    if ((unsigned)m >= OBS_METRICS) return;
    AutoLatencyStage *s = &t->stage[m];
    memset(s, 0, sizeof *s);
    if (!scope) return;
    s->key = scope;
    if (!b) return;
    for (int i = 0; i < b->n; ++i) {
        const AutoLatencyRow *r = &b->row[i];
        if (r->metric == (int)m && r->agg.key == scope) { *s = r->agg; return; }
    }
}
int auto_latency_sample(AutoLatencyTurn *t, AutoLatencyMetric m, double seconds, int units) {
    if ((unsigned)m >= OBS_METRICS || units < 0 || !isfinite(seconds) ||
        seconds <= 0 || seconds > OBS_MAX_US / 1e6) return 0;
    AutoLatencyStage *s = &t->stage[m];
    if (!s->key) return 0;
    uint64_t us = (uint64_t)(seconds * 1e6 + 0.5);
    if (!us) return 0;
    /* Conservative anomaly filter against repeated matched samples. Retain the
       whole-turn boundary: never make an outlier look fast by removing only its
       rejected decode work. Short and sustained rates have separate windows. */
    if (s->n >= 4) {
        uint64_t mean = s->sum_us / s->n;
        if (us * 16 < mean || us > mean * 16) return -1;
    }
    s->observed_us = us;
    return 1;
}
static int obs_write(const char *path, const AutoLatencyBook *b, char *text) {
    int n = snprintf(text, OBS_TEXT_MAX + 1, "VKOBS1 %" PRIu64 " %d\n", b->generation, b->n);
    if (n <= 0 || n > OBS_TEXT_MAX) return -1;
    for (int i = 0; i < b->n; ++i) {
        const AutoLatencyRow *r = b->row + i;
        const AutoLatencyStage *a = &r->agg;
        int k = snprintf(text + n, (size_t)OBS_TEXT_MAX + 1 - (size_t)n,
                         "%" PRIu64 " %d %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                         " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                         a->key, r->metric, r->utc, a->n, a->sum_us, a->min_us, a->max_us,
                         a->compared, a->error_hi_us, a->error_lo_us, a->units);
        if (k <= 0 || k > OBS_TEXT_MAX - n) return -1;
        n += k;
    }
    return atomic_write_utf8(path, text, (size_t)n);
}
int auto_latency_commit(const AutoLatencyTurn *t) {
    if (t->outcome != OBS_ELIGIBLE || !t->generation || t->power != history_power() ||
        (t->lookup != OBS_READY && t->lookup != OBS_NO_HISTORY)) return 1;
    int have = 0;
    for (int i = 0; i < OBS_METRICS; ++i) have |= t->stage[i].observed_us != 0;
    if (!have) return 1;
    char dir[4096], path[4352];
    int d = history_dir(dir, sizeof dir, 0);
    if (d || obs_path(path, sizeof path, dir)) return d == 1 ? 1 : -1;
    AutoLatencyBook *b = malloc(sizeof *b);
    char *text = malloc(OBS_TEXT_MAX + 1);
    int rc = -1;
    if (!b || !text) goto done;
    HistoryLock lock;
    if (history_lock(dir, &lock)) { rc = 1; goto done; }
    rc = obs_read(path, b, text);
    if (rc < 0) { rc = -1; goto unlock; }  /* preserve malformed, unknown schemas and IO failures */
    if (!b->generation || t->generation != b->generation) { rc = 1; goto unlock; }
    time_t now = time(NULL);      /* after lock/read: never prune a concurrent newer write */
    if (now <= 0) { rc = -1; goto unlock; }
    int n = 0;
    for (int i = 0; i < b->n; ++i) {
        if (b->row[i].utc > (uint64_t)now) { rc = 1; goto unlock; } /* clock moved backwards */
        if (obs_valid((uint64_t)now, b->row[i].utc)) b->row[n++] = b->row[i];
    }
    b->n = n;
    for (int i = 0; i < OBS_METRICS; ++i) {
        const AutoLatencyStage *x = &t->stage[i];
        if (!x->key || !x->observed_us) continue;
        int j, old = -1;
        for (j = 0; j < b->n; ++j) {
            const AutoLatencyRow *r = b->row + j;
            if (r->metric == i && r->agg.key == x->key) break;
            const AutoLatencyStage *incoming = &t->stage[r->metric];
            if (incoming->key == r->agg.key && incoming->observed_us) continue;
            if (old < 0 || r->utc < b->row[old].utc) old = j;
        }
        if (j == b->n) {
            j = b->n < OBS_RECORDS ? b->n++ : old;
            if (j < 0) { rc = 1; goto unlock; }
            b->row[j] = (AutoLatencyRow){0};
        }
        AutoLatencyRow *row = &b->row[j];
        AutoLatencyStage *a = &row->agg;
        if (a->n >= OBS_MAX_N) memset(a, 0, sizeof *a);
        uint64_t us = x->observed_us;
        row->metric = i;
        row->utc = (uint64_t)now;
        a->key = x->key;
        a->sum_us += us;
        if (!a->n || us < a->min_us) a->min_us = us;
        if (us > a->max_us) a->max_us = us;
        ++a->n;
        int units = i == OBS_FRESH ? t->processed : i == OBS_RESTORE ? t->restored :
                    i == OBS_SHORT_DECODE || i == OBS_SUSTAINED_DECODE ? t->committed : 0;
        if (units > 0) a->units += (uint64_t)units;
        /* Score the exact pre-observation prior, not the value after this write
           or a later concurrent sample. One or two runs do not establish bias. */
        if (x->n >= 3) {
            uint64_t predicted = x->sum_us / x->n;
            ++a->compared;
            if (us >= predicted) a->error_hi_us += us - predicted;
            else a->error_lo_us += predicted - us;
        }
    }
    rc = obs_write(path, b, text);
unlock:
    history_unlock(&lock);
done:
    free(text);
    free(b);
    return rc;
}
