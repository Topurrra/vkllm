/* Model autopilot (--auto): what this PC has, and the settings and models that suit it. */
#pragma once
#include <stdint.h>
#include <stdio.h>
#include "gpu.h"
#include "gpu_helper.h"
#include "model.h"
#include "model_meta.h"

/* Self-test evidence for this device only. Zero initialization means not attempted, NOT GPU_PROBE_OK.
   A validated one-token Q4 result is not evidence about any prefill pipeline. */
typedef enum {
    AUTO_Q4_UNPROBED, AUTO_Q4_DISABLED, AUTO_Q4_SYNTHETIC, AUTO_Q4_NO_DEVICE,
    AUTO_Q4_PASSED, AUTO_Q4_FAILED
} AutoQ4State;
typedef struct {
    int ran;                    /* both rates are valid and comparable (legacy meaning) */
    double gpu_gbs, cpu_gbs, ms;
    char err[120];              /* reason for failure; on PASSED without ran, CPU diagnostic */
    AutoQ4State q4_state;
    int gpu_rc;                 /* exact gpu_selftest code; meaningful only for PASSED/FAILED */
} AutoSelfTest;

/* Pure GPU policy for the isolated-discovery caller. Supply the effective option
   values AND their CLI/INI pin bits, before applying any generated settings. */
typedef struct { int value, pinned; } AutoGpuOption;
typedef struct { AutoGpuOption layers, device, prefill_only, draft_layers; } AutoGpuPins;
typedef enum { AUTO_GPU_SKIP, AUTO_GPU_LIST, AUTO_GPU_INSPECT } AutoGpuAction;
enum { AUTO_GPU_DECODE = 1, AUTO_GPU_PREFILL_ONLY = 2, AUTO_GPU_DRAFT = 4 };
/* PREFILL_ONLY denotes the independent prompt-only route, not prompt processing
   inherently performed by an ordinary GPU target. Paths are eligibility ceilings,
   not a simultaneous configuration or a promise about model fit. */
typedef enum {
    AUTO_GPU_NOT_RUN, AUTO_GPU_REPLY, AUTO_GPU_TIMEOUT, AUTO_GPU_CRASH,
    AUTO_GPU_BAD_REPLY, AUTO_GPU_IO_FAILURE, AUTO_GPU_UNAVAILABLE
} AutoGpuTransport;
typedef enum {
    AUTO_GPU_NO_COMPARISON, AUTO_GPU_CPU_TIMING_FAILED, AUTO_GPU_SLOW, AUTO_GPU_FAST
} AutoGpuComparison;  /* CPU comparison is advisory, never a Q4 correctness check. */
typedef struct {
    AutoGpuTransport transport;
    AutoQ4State q4;            /* typed result; LIST success: UNPROBED or NO_DEVICE */
    int device;                /* selected raw Vulkan index, not a usable-device ordinal */
    int prefill_validated;     /* independent positive evidence for this device, not Q4 */
    AutoGpuComparison comparison;
} AutoGpuEvidence;
typedef struct {
    AutoGpuAction action;      /* planned discovery; LIST is display-only, even with pins */
    int device;                /* selector: -1 = automatic, otherwise an exact raw index */
    unsigned candidates, required, allowed, unsatisfied; /* AUTO_GPU_* path masks */
    int conflict;              /* stop BEFORE pull/load/apply/write; allowed = 0 */
    const char *reason;        /* static; no allocations, I/O, process, env or GPU access */
} AutoGpuDecision;
/* Call with e == NULL BEFORE discovery: check conflict, then obey action.
   Call again with the SAME pins and normalized evidence BEFORE planning or any
   side effect. For SKIP/LIST use no runtime GPU resources; for INSPECT, allowed
   bounds ALL subsequent recommendations AND pins (including draft/VRAM budgets).
   Explicit nonzero layer counts, including -1 (fit), request a GPU route, not an
   exact layer count. A concrete device pins identity; -1 selects automatically.
   With target layers pinned to zero a device selector alone does not turn on the
   GPU; only explicitly enabled prefill-only or draft may inspect it. An explicit
   prefill-only mode requests CPU decode and bars implicit draft offload. A
   positive layer-count constraint must still be checked against model capacity.
   Unpinned values are preferences, not
   execution permissions; the planner still checks budgets and model/backend fit.
   For a known disabled/synthetic run, supply NOT_RUN with DISABLED/SYNTHETIC
   without launching a probe. Such evidence never authorizes live device use. */
AutoGpuDecision auto_gpu_resolve(const AutoGpuPins *pins, int list_gpus, const AutoGpuEvidence *e);

typedef struct {
    uint64_t ram_total, ram_avail;
    int cores, threads;
    char cpu[96]; const char *isa;
    int has_gpu; GpuInfo gpu;
    int fake;            /* the PC was pretended (VKLLM_AUTO_HW / VKLLM_AUTO_FAKE) */
    AutoSelfTest st;     /* inspect q4_state, not ran, to decide device eligibility */
    /* Independent host-memory observations, or values from the synthetic profile.
       Existing callers may still supply nonzero legacy ram_* values without flags;
       a measured zero must set its valid bit. No process metric is a host budget. */
    int ram_total_valid, ram_avail_valid;
    int forbid_auto_draft; /* managed startup: DRAFT not permitted or draft already pinned */
} Hardware;
/* Optional, already collected host evidence. Supply only the same CPU Q4 shape/work
   as the helper (GST_ROWS x GST_COLS, GPU_HELPER_Q4_MATRICES); pool_threads is
   zero unless kernels and the worker pool were initialized for that measurement.
   Failed timing with the right setup is distinct from not measuring. This API
   never starts a CPU benchmark or makes assumptions from pool_size(). */
typedef enum { AUTO_CPU_UNMEASURED, AUTO_CPU_MEASURED, AUTO_CPU_TIMING_ERROR } AutoCpuSampleState;
typedef struct {
    AutoCpuSampleState state;
    int matrices, pool_threads;
    double gbs;
} AutoGpuCpuSample;

typedef enum { AUTO_PAYLOAD_NONE, AUTO_PAYLOAD_INVALID, AUTO_PAYLOAD_VALID } AutoPayloadState;
typedef struct {
    Hardware hw;               /* host facts + approved TARGET GPU capacity only; no VRAM for draft-only */
    AutoGpuDecision decision;  /* authoritative permission ceiling, including separate DRAFT bit */
    AutoGpuEvidence evidence;  /* normalized result supplied to the second resolution */
    int helper_attempted, deadline_expired;
    GpuHelperMode mode;        /* meaningful only when helper_attempted */
    GpuHelperStatus helper_status;  /* raw transport status only when helper_attempted */
    uint32_t child_code;       /* same validity rules as GpuHelperReply */
    AutoPayloadState payload;
    GpuHelperResult result;    /* only VALID: custom diagnostics, catalog, identity and exact Q4 rc */
    GpuInfo simulated_gpu;     /* optional hypothetical device, never live permission or measured VRAM */
    char diagnostic[320];      /* printable summary, including selected RAW index (-1 = none) */
} AutoGpuCollection;
/* Managed startup dispatches gpu_helper_child before config. Use BEFORE pull/load/write.
   deadline_s is an absolute finite deadline in now_sec() units, shared with setup, launch,
   collection and decoding. Nothing retries Vulkan in the parent. A slow OS syscall can
   return late; late evidence cannot authorize offload. LIST never authorizes a device.
   Returns 0 if a decision was produced (including CPU fallback OR conflict), -1 for
   invalid API arguments. Stop on conflict. Never merge pins back over decision.allowed.
   Check its DRAFT bit before selecting an automatic GPU draft, even if hw.has_gpu.
   For explicit draft-only use result.devices, not target headroom. For presentation
   use the decoded catalog (escape device-supplied text), NOT hw_print's legacy
   in-process caps. Synthetic fixtures live in simulated_gpu for hypothetical planning
   only. Caller owns all storage; no cleanup. cpu may be NULL (no comparison). */
int auto_gpu_collect(const AutoGpuPins *pins, int list_gpus, double deadline_s,
                     const AutoGpuCpuSample *cpu, AutoGpuCollection *out);
/* Shared admission for stand-alone tensor operations. A nonnegative raw
   index must still be opened with the corresponding checked identity. */
int auto_ops_candidate(int device, AutoGpuCollection *gpu);
/* Compare the already accepted sample; caller must initialize kernels and pool first. */
void auto_gpu_compare_cpu(const AutoGpuPins *pins, AutoGpuCollection *out, int initialized_threads);
/* Probes this PC. Test hook, read only here (so only by --auto and --pull): VKLLM_AUTO_HW="ram=40,free=30,gpu=integrated,vram=4,cores=8,coop=0"
   pretends to be another PC (ram, free and vram in GB; gpu = none | integrated | discrete; free defaults to ram, coop to 0 for
   integrated and 1 for discrete GPUs, threads to 2 x cores). ram/free accept explicit zero or "unknown";
   an omitted free follows the synthetic ram (not the host's observed availability). An integrated GPU with vram=0 gets half the RAM as its memory. */
void hw_probe(Hardware *h, int gpu_device);
/* Offline forecast evidence. Reads host facts only; never enters Vulkan,
   discovers a driver, runs a kernel or authorizes a GPU route. */
int auto_forecast_host(const AutoGpuPins *pins, AutoGpuCollection *out);
void hw_print(const Hardware *h, FILE *f);
/* GPU self-test, only for --auto and --dry-run. Wanted when the GPU is built-in without matrix units (what auto_plan would
   otherwise only guess about). VKLLM_AUTO_SELFTEST=0 disables measurement, not the GPU; =2 requests it on any real GPU.
   A failed Q4 result excludes ANY candidate. Only a non-cooperative integrated GPU uses a successful comparison to choose decode. */
int  auto_selftest_wanted(const Hardware *h);
/* Reads about 120 MB of q4 weights per kernel, a warm-up and 3 timed passes each, medians, the CPU with pool_size() threads
   (so kernels_init and pool_init come first). About 100 ms. Fills h->st; auto_plan reads it. */
void auto_selftest(Hardware *h);

/* Inline, caller-owned storage bounded by the stack budget in auto.c.
   The planner and GPU binding emit only keys in main.c's 24-key tracked union.
   AUTO_MAX_ITEMS also bounds the INI writer's parallel arrays. Never use n as an error sentinel. */
#define AUTO_MAX_ITEMS 24
#define AUTO_MAX_NOTES 12
/* Ordered provenance. Generated INI entries are useful in manual mode, but are
   recomputed by Smart Auto. PROFILE is a compatible caller-selected preference;
   it never grants GPU admission or overrides a manual INI/CLI pin. */
typedef enum { AUTO_SRC_BUILTIN, AUTO_SRC_SAVED, AUTO_SRC_RULE, AUTO_SRC_PROFILE,
               AUTO_SRC_INI, AUTO_SRC_CLI } AutoOrigin;
const char *auto_origin_name(AutoOrigin origin);
typedef struct { int value; AutoOrigin origin; } AutoInputInt;
typedef struct {
    AutoInputInt context, slots, batch, preload, engram, kv, layers, prefill;
    /* kv: -1 automatic, 0 f16, 1 q8, 2 q4. slots is modeled only for server snapshots. */
    int server_snapshots;
    double ram_budget; AutoOrigin budget_origin;
    const AutoGpuDecision *admission;
    /* Managed path: the concrete loader options, plus provenance for knobs
       the planner may change. Paths/views are borrowed during construction. */
    ModelOptions model;
    AutoOrigin repack_origin, fast_origin, prefix_origin, mtp_origin;
    AutoOrigin experts_origin, expert_cache_origin, draft_gpu_origin, draft_origin;
    AutoOrigin threads_origin, gpu_head_origin;
    int typed, threads, pool_fixed, prefix, vision, decision_min_batch, calibration_threads;
    const GpuCatalogDevice *device;
} AutoInputs;
typedef struct { AutoOrigin origin; char key[24]; char val[1100]; char why[240]; int is_str; } AutoItem;
typedef enum {
    AUTO_FIT_UNKNOWN, AUTO_FIT_FEASIBLE, AUTO_FIT_INFEASIBLE, AUTO_FIT_UNSUPPORTED
} AutoFit;
typedef struct {
    ModelMemory bytes;
    uint64_t host_available, host_capacity, device_ceiling, shared_peak;
    /* Alternative lifetimes. shared_peak is the larger host-pool requirement. */
    uint64_t primary_pool, fallback_pool, device_peak;
    uint64_t auto_cache_base; /* device peak excluding optional cache, zero if inactive */
    int available_known, capacity_known, shared_pool, threads;
    int prompt_gpu_layers, decode_gpu_layers, requested_gpu, measured_threads;
    int context;  /* priced capacity; can be present when a CPU candidate is infeasible */
    AutoFit fit;
} AutoCosts;
typedef struct {
    const char *tier;
    AutoItem item[AUTO_MAX_ITEMS]; int n;
    char notes[AUTO_MAX_NOTES][420]; int nnotes;
    const char *error;   /* NULL on success; otherwise a static diagnostic, n == nnotes == 0 */
    AutoCosts costs;     /* value-only, no borrowed model or settings pointers */
} AutoPlan;
/* Settings for this PC. fi (may be NULL) tunes them to that model file; model_path tells where a draft model might lie beside it.
   draft_path (may be NULL or "") is the draft_model the user set: it is only read, for notes (it is never changed).
   Check p->error before applying recommendations, opening an INI for writing, or reporting success. On a builder
   error all items and notes are discarded; tier also advertises the error to existing display-only callers.
   Returned strings require no allocation or cleanup. */
void auto_plan(const Hardware *h, const ModelFileInfo *fi, const char *model_path, const char *draft_path, AutoPlan *p);
/* A nonempty model_path passed to auto_plan is reopened for a complete validated
   directory: fi is never trusted in preference to that view. Without a path,
   a legacy fi is summary-only; absent fi and path means a nominal estimate.
   Reuse an existing immutable validated directory with auto_plan_meta. meta must
   be non-NULL and belongs to the caller for the duration of the call. model_path
   is optional and used only for locating a possible sibling draft, not reopened. */
void auto_plan_meta(const Hardware *h, const ModelMeta *meta, const char *model_path,
                    const char *draft_path, AutoPlan *p);
/* NULL meta is a nominal estimate ONLY if no model path was supplied. No I/O
   on the model path; the supplied view must be the caller's validated directory. */
void auto_plan_effective(const Hardware *h, const ModelMeta *meta, const char *model_path,
                         const char *draft_path, const AutoInputs *inputs, AutoPlan *p);
void auto_print_plan(const AutoPlan *p, FILE *f, const char *indent);
void auto_print_models(const Hardware *h, FILE *f);
/* The index of the .vklm file (of the names of one repo) that suits this PC. */
int  auto_pick_variant(const Hardware *h, const char *const *names, int n);
/* Does this PC's class of hardware gain from a DFlash2 draft model with the Qwen4 file? */
int  auto_wants_draft(const Hardware *h);

/* Hardware-kernel observations only: NOT model history, tok/s, physical DRAM
   counters, GPU admission or energy measurements. Stable vkllm.cal/1 cache:
   ASCII header "VKCAL1 key profile utc raw_bytes elapsed_ms nrows\n";
   nrows lines "kind width batch n mean_Bps sample_sd_Bps\n", all unsigned
   decimal integers. No private strings; order immaterial; missing = unknown,
   never zero. At most 48 rows, 8192 bytes, one file per profile, 14 days max.
   Raw=stream bytes; CPU Q4=logical weight bytes * activation rows; helpers
   report effective Q4 bytes. Do not infer transfer/DRAM bandwidth from Q4.
   Enum numbers are wire values; change schema ID for incompatible changes. */
typedef enum { CAL_BALANCED, CAL_SPEED, CAL_BATTERY, CAL_QUALITY } AutoProfile;
typedef enum { CAL_STREAM=1,CAL_Q4_ROW,CAL_Q4_FOUR,CAL_Q4_PACKED,CAL_GPU_Q4,
               CAL_UPLOAD,CAL_DOWNLOAD } AutoMetric;
typedef struct { int kind,width,batch,n; uint64_t mean_Bps,sd_Bps; } AutoCalRow;
typedef struct { uint64_t key,utc,raw_bytes,elapsed_ms; int profile,nrows; AutoCalRow rows[48]; } AutoCalRecord;
typedef enum { CAL_MATCH, CAL_MISSING, CAL_STALE, CAL_INVALID, CAL_UNAVAILABLE } AutoCalStatus;
const char *auto_profile_name(AutoProfile profile);
int auto_profile_parse(const char *name,AutoProfile *out);
const char *auto_cal_status(AutoCalStatus status);
AutoCalStatus auto_cal_read(const AutoGpuCollection *gpu,AutoProfile profile,AutoCalRecord *out);
int auto_cal_threads(const AutoCalRecord *r,AutoProfile profile,int max_threads);
int auto_cal_reset(void);
int auto_calibrate(const AutoGpuCollection *gpu,AutoProfile profile,int pinned_threads,FILE *out);
uint64_t auto_stream_sum(const uint64_t *p,size_t n); /* n divisible by four */

/* Opt-in process-local idle-spin pilot. One exact workload at a time; distinct
   from AutoPlan, forecasts, calibration and disk observations. A paired window
   contains ordinary token-ready gaps around the 60-second decode boundary. */
#define AUTO_SUSTAIN_PAIRS 8
typedef struct {
    uint64_t key, work;
    int committed, band, early_pos, late_pos;
    double early, late, late_max;
} AutoSustainEvidence;
typedef struct {
    AutoSustainEvidence baseline;
    double last, cooldown;
    int matched, accepted;
} AutoSustainPilot;
int auto_sustain_choose(AutoSustainPilot *p, uint64_t key, double now);
const char *auto_sustain_observe(AutoSustainPilot *p, const AutoSustainEvidence *e,
                                 AutoProfile profile, int reduced, double now);

/* Session observations, separate from the kernel calibration and AutoPlan.
   Keys are opaque fingerprints of verified local identity and workload shape.
   A frozen, request-owned read snapshot never sees the sample it predicts. */
typedef enum {
    OBS_LOAD, OBS_FRESH, OBS_RESTORE, OBS_SHORT_DECODE, OBS_SUSTAINED_DECODE,
    OBS_ANSWER, OBS_TOOL, OBS_METRICS
} AutoLatencyMetric;
typedef enum {
    OBS_OFF, OBS_READY, OBS_NO_HISTORY, OBS_BAD_HISTORY, OBS_NO_ACCESS,
    OBS_UNKNOWN_SCOPE, OBS_FAILED, OBS_CANCELLED, OBS_NOT_USEFUL,
    OBS_PARTIAL, OBS_BAD_SAMPLE, OBS_ELIGIBLE
} AutoLatencyStatus;
typedef struct {
    uint64_t key, n, sum_us, min_us, max_us, compared, error_hi_us, error_lo_us;
    uint64_t units;           /* aggregate length only: processed/cached/committed counts */
    uint64_t observed_us;     /* zero = absent or excluded; actual seconds are reported separately */
} AutoLatencyStage;
typedef struct {
    AutoLatencyStatus lookup, outcome;
    uint64_t generation;
    AutoLatencyStage stage[OBS_METRICS];
    int cached, processed, committed, restored, power;
} AutoLatencyTurn;
typedef struct AutoLatencyBook AutoLatencyBook;
AutoLatencyBook *auto_latency_begin(AutoLatencyTurn *turn);
void auto_latency_release(AutoLatencyBook *book);
void auto_latency_prior(AutoLatencyTurn *turn, const AutoLatencyBook *book,
                        AutoLatencyMetric metric, uint64_t scope);
int auto_latency_sample(AutoLatencyTurn *turn, AutoLatencyMetric metric, double seconds, int units);
int auto_latency_commit(const AutoLatencyTurn *turn); /* 0 wrote, 1 skipped/busy, -1 storage failure */
const char *auto_latency_metric_name(AutoLatencyMetric metric);
const char *auto_latency_status_name(AutoLatencyStatus status);
uint64_t auto_latency_hash(uint64_t key, const void *data, size_t n);

/* Model trials are independent of the hardware calibration format. All values
   below are owned, pointer-free. Durations are elapsed seconds. */
#define TUNE_HISTORY_FILE "placements-v1.bin"
enum { TUNE_MAX = 8, TUNE_REPEATS = 3, TUNE_TOKEN_LIMIT = 64 };
typedef struct {
    int threads, batch, repack, layers, experts, cache_mb;
} TunePlan;
typedef struct {
    TunePlan plan;
    AutoCosts cost;
} TuneCandidate;
typedef struct {
    TuneCandidate items[TUNE_MAX];
    int count, rejected;
} TuneSet;
typedef struct {
    int valid, prompt_tokens, output_tokens, end, kv, gpu_head, mtp;
    int repack_active, batch_rows, cache_slots; /* realized allocation, distinct from configuration */
    TunePlan actual;
    uint64_t output_hash; /* ephemeral, never written to history */
    double elapsed, first, prefill, decode; /* first < 0 if no useful output */
} TuneSample;
typedef struct {
    TuneSample sample[TUNE_REPEATS];
} TuneSeries;
typedef struct {
    double median, spread;
    const char *reason; /* static */
} TuneScore;
int auto_tune_equal(TunePlan a, TunePlan b);
/* Price an exact local text configuration, with no optional shrinking. Caller
   supplies an already resolved stock plan, provenance and admission evidence. */
AutoFit auto_tune_price(const Hardware *hw,const ModelMeta *meta,
                        const AutoInputs *in,TunePlan plan,AutoCosts *out);
uint64_t auto_tune_machine(const AutoGpuCollection *g,AutoProfile profile);
