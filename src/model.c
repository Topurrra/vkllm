/* The forward pass of the Qwen "DeltaNet hybrid" family, hand-written.
 *
 * Shape of the model (per token):
 *   embedding -> residual stream(s): 4 parallel streams with hyper-connections (Qwen4) or 1 (Qwen3.5)
 *   N layers, each:  [Qwen4 layer 2 only: Engram n-gram memory]
 *                    norm/mix -> token mixer (Gated DeltaNet, or gated attention every 4th layer) -> add back
 *                    norm/mix -> MLP (dense SwiGLU, or 8 of 256 experts + 1 shared expert)       -> add back
 *   final norm/mix -> output head -> 248,320 next-token scores
 * Optional: one extra "multi-token prediction" layer that guesses the token after next,
 * used to verify several tokens per step (speculative decoding).
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "model_internal.h"
#include "ink.h"
#ifdef VKLLM_METAL
#include "backends/public/apple_compute.h"
#endif
#include "models/public/decoder_layers.h"
#include "gpu_evidence.h"
#include "solospec_round.h"
#include "model_hash.h"
#include "loopres.h"
#include "expert_profile.h"
#include "model_meta.h"
#include <limits.h>
#include <inttypes.h>
#include <math.h>
#include "operations/public/attention_exp.h"
#include "operations/public/lut_plan.h"
#include "core/public/exl3_trellis.h"
#include "core/public/hadamard.h"
#include "formats/public/lut_cache.h"
#include "auto/public/auto_lut.h"
#include "tensor_projection.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <wchar.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Private allocation wrapper: Model stays the first member so all existing
   owners/free paths are unchanged; no global lifetime table or lock. */
/* Shared snapshot-page counts belong to one model load, never the live KV.
   The model and each scoped snapshot own one lease. This identity remains
   unique while any old snapshot exists, even if a Model address is reused. */
typedef struct { size_t refs; uint64_t bytes, payload, referenced; } SnapPool;
static void snap_pool_release(SnapPool *p) { if (p && !--p->refs) free(p); }

enum { RM_KV, RM_CONV, RM_STATE, RM_UNDO, RM_SCRATCH, RM_MOE, RM_DFLASH, RM_HEAD, RM_WEIGHT_IO, RM_GGUF, RM_COUNT };
typedef struct DenseImatrix DenseImatrix;
#ifndef KV_Q8_HAD
#define KV_Q8_HAD 4
#endif
extern void kv_store_q8_had(uint8_t *row, const float *src, int hd, int kvh);
extern void gpu_expert_stats(const Gpu *g, uint64_t *hits, uint64_t *uses, uint64_t *promos, int *used_slots, int *cap_slots);
extern void gpu_set_fmoe(Gpu *g, int on);
extern void gpu_vkv_set_tier_config(Gpu *g, int ram_mb, const char *nvme_dir, int async_nvme);
extern void gpu_vkv_stats(const Gpu *g, uint64_t *spills, uint64_t *ram_hits, uint64_t *nvme_hits, uint64_t *async_writes, uint64_t *ram_bytes);
extern int  gpu_vkv_truncate(Gpu *g, GpuGraph *m, int pos);
extern int  gpu_copy_kv_prefix(Gpu *g, const GpuGraph *m, int src_base, int dst_base, int n_tokens);
extern int  gpu_plan_range(Gpu *g, GpuGraph *m, int range_end, int want, int want_ex, int want_cache_mb, uint64_t auto_cache_base);
extern int  gg_transcode_row(uint32_t ggml_type, int dst_wt, const uint8_t *src, int cols, uint8_t *dst, float *tmp_f32);
static int g_fmoe_enabled = 1;
static int g_kv_ram_mb = 1024;
static char g_gpu_split_spec[64] = "";
void model_set_kv_ram_mb(int ram_mb) { g_kv_ram_mb = ram_mb < 0 ? 0 : ram_mb; }
void model_set_gpu_split(const char *spec) {
    const char *e = getenv("VKLLM_GPU_SPLIT");
    const char *src = (spec && *spec) ? spec : (e && *e ? e : "");
    snprintf(g_gpu_split_spec, sizeof g_gpu_split_spec, "%s", src);
}
void model_vkv_stats(const Model *m, uint64_t *spills, uint64_t *ram_hits, uint64_t *nvme_hits, uint64_t *async_writes, uint64_t *ram_bytes) {
    if (!m || !m->gpu) {
        if (spills) *spills = 0;
        if (ram_hits) *ram_hits = 0;
        if (nvme_hits) *nvme_hits = 0;
        if (async_writes) *async_writes = 0;
        if (ram_bytes) *ram_bytes = 0;
        return;
    }
    gpu_vkv_stats(m->gpu, spills, ram_hits, nvme_hits, async_writes, ram_bytes);
}
void model_set_fmoe(int on) {
    const char *e = getenv("VKLLM_FMOE");
    if (e && *e) g_fmoe_enabled = atoi(e) != 0;
    else g_fmoe_enabled = on ? 1 : 0;
}
void model_expert_stats(const Model *m, uint64_t *hits, uint64_t *uses, uint64_t *promos, int *used_slots, int *cap_slots) {
    if (!m || !m->gpu) {
        if (hits) *hits = 0;
        if (uses) *uses = 0;
        if (promos) *promos = 0;
        if (used_slots) *used_slots = 0;
        if (cap_slots) *cap_slots = 0;
        return;
    }
    gpu_expert_stats(m->gpu, hits, uses, promos, used_slots, cap_slots);
}
typedef struct {
    Model model;
    uint64_t load[RM_COUNT], prefetch, generation, io_peak, snap_peak;
    uint64_t quest_rewind_epoch;  /* only Quest lineage; not the public memory ledger generation */
    uint64_t request[4], request_peak, overlap_peak;
    SnapPool *snap_pool;
    DenseImatrix *dense_imatrix;   /* owner-run CPU collection only; not model state or a snapshot */
    ModelMeta *gguf_meta;
    void *gguf_allocation;
    uint8_t *gguf_weights;
    MappedFile rp_mf;
    LutCache lut_cache;
    LutPlan lut_plan;
    uint8_t *lut_scratch;
    size_t lut_hoist_cap, lut_batch_cap;
    LutActTable lut_hoist_tab;
    const float *lut_hoist_xf;
    int lut_hoist_stride, lut_hoist_cols, lut_hoist_nt, lut_hoist_kind;
    int lut_hoist_built, lut_hoist_active, lut_sensitive;
    const float **attn_sub_norm;
    const float **ffn_sub_norm;
    unsigned overflow, watch;
    int evidence_role;
    const char *route_reason;
    float *qscore_mid;
    int qcache_age[MAX_LAYERS];
    int qcache_hi[MAX_LAYERS];
    int qcache_n[MAX_LAYERS];
    int *qcache_pages;
    Gpu *gpu_aux;
    int gpu_split_mid;
    int gpu_aux_dev, gpu_main_dev;
} ModelStorage;

static ModelStorage *rm_store(Model *m) { return (ModelStorage *)m; }
static const ModelStorage *rm_view(const Model *m) { return (const ModelStorage *)m; }
Gpu *model_gpu_aux(const Model *m, int *mid_out) {
    if (!m) { if (mid_out) *mid_out = 0; return NULL; }
    const ModelStorage *r = rm_view(m);
    if (mid_out) *mid_out = r->gpu_split_mid;
    return r->gpu_aux;
}
const struct LutPlan *model_lut_plan(const Model *m) { return m ? &rm_view(m)->lut_plan : NULL; }
int model_is_gguf(const Model *m) { return m && rm_view(m)->gguf_meta!=NULL; }
static uint64_t rm_add(uint64_t a, uint64_t b, unsigned *overflow) {
    if (b > UINT64_MAX-a) { if (overflow) *overflow=1; return UINT64_MAX; }
    return a+b;
}
static uint64_t rm_bookkeeping(const ModelStorage *r) {
    return sizeof *r + (r->snap_pool ? sizeof *r->snap_pool : 0);
}
static uint64_t rm_owned(const ModelStorage *r, unsigned *overflow) {
    uint64_t b=rm_bookkeeping(r);
    for (int i=0;i<RM_COUNT;i++) b=rm_add(b,r->load[i],overflow);
    return b;
}
static void rm_recount(ModelStorage *r) {
    unsigned *o=&r->overflow;
    uint64_t b=rm_add(r->request[MODEL_RT_SCORING],r->request[MODEL_RT_COPY_LOGITS],o);
    const Model *m=&r->model;
    b=rm_add(b,model_copy_index_bytes(m),o);
    if (b>r->request_peak) r->request_peak=b;
    b=rm_add(b,r->request[MODEL_RT_CANDIDATE],o);
    b=rm_add(b,r->request[MODEL_RT_PARKED],o);
    if (r->snap_pool) b=rm_add(b,r->snap_pool->bytes,o);
    b=rm_add(b,rm_owned(r,o),o);
    if (b>r->overlap_peak) r->overlap_peak=b;
}
static void rm_count(Model *m, int kind, uint64_t n) {
    ModelStorage *r=rm_store(m);
    r->load[kind]=rm_add(r->load[kind],n,&r->overflow);
}
#ifdef VKLLM_METAL
static size_t metal_ring_extent(size_t n) {
    long page=sysconf(_SC_PAGESIZE);
    if (page<=0 || n>SIZE_MAX-(size_t)page) return n;
    return ((n+(size_t)page-1)/(size_t)page)*(size_t)page;
}
#endif
static void *rm_aligned(Model *m, int kind, size_t n) {
    void *p=NULL;
#ifdef VKLLM_METAL
    /* Only whole, independently owned VM pages may become Metal buffers.
       A CPU-only or unaligned allocation remains valid through aligned_free. */
    if (kind==RM_CONV) n=metal_ring_extent(n);
    if (n && (kind==RM_KV || kind==RM_STATE || kind==RM_CONV)) {
        long page=sysconf(_SC_PAGESIZE);
        if (page>0 && !(n%(size_t)page) && !posix_memalign(&p,(size_t)page,n)) memset(p,0,n);
    }
#endif
    if (!p) p=aligned_alloc64(n);
    if (p) rm_count(m,kind,n);
    return p;
}
static void weight_io_boundary(Model *m);
void model_runtime_begin(Model *m) {
    weight_io_boundary(m);
    ModelStorage *r=rm_store(m);
    memset(r->request,0,sizeof r->request);
    r->request_peak=r->overlap_peak=r->io_peak=r->snap_peak=0;
    r->watch=1;
    rm_recount(r);
}
void model_runtime_end(Model *m) {
    ModelStorage *r=rm_store(m);
    r->watch=0;
    memset(r->request,0,sizeof r->request);
}
void model_runtime_set(Model *m, int part, uint64_t bytes) {
    ModelStorage *r=rm_store(m);
    if (r->watch && (unsigned)part<4) { r->request[part]=bytes; rm_recount(r); }
}
static void rm_prefetch(Model *m, const void *p, size_t n) {
    ModelStorage *r=rm_store(m);
    r->prefetch=rm_add(r->prefetch,n,&r->overflow);
    prefetch_range(p,n); /* advisory requested span; no residency acknowledgement */
}

/* Keep instrumentation on the serialized initiating thread, never on pool workers.
   TLS permits independent serial engines on separate threads without shared counters. */
#if defined(_MSC_VER)
static __declspec(thread) ModelProfile *profile;
static __declspec(thread) ModelSpecMeter *spec_meter;
#else
static _Thread_local ModelProfile *profile;
static _Thread_local ModelSpecMeter *spec_meter;
#endif
/* CPU projection coverage lives on the initiator. The public profile and Model
   layouts remain unchanged; allocation is only for an outer profiled request. */
enum { PC_PHASES = MP_PHASES, PC_ORIGINS = 3, PC_BATCHES = 7, PC_WIDTHS = 5 };
enum { PC_RPQ4, PC_RPKF4, PC_RPQ8, PC_Q4, PC_KF4, PC_Q8, PC_Q3, PC_Q2A,
       PC_IQ4, PC_ROW4_FALLBACK, PC_TAIL, PC_ROUTES };
/* CPU target work on the serial CLI dispatch thread only. A row here is
   evaluated work, including any later rejected verification candidates. */
typedef struct {
    uint64_t mix_calls, mix_rows, attention_rows, visible, causal;
    uint64_t q8_row_tiles, q8_head_tiles, q8_single, q8_fallback;
    double mix_s, update_norm_s, scan_s;
    uint64_t hits, misses, admissions, copied, used, evicted, aborted;
    double stall_s;
} LocalPhase;
typedef struct {
    const ModelProfile *owner;
    int local, prompt_end, entry_pos;
    ExpertProfile *experts;
    LocalPhase work[MP_PHASES], *mix_active;
    double mix_start;
    uint64_t rows[PC_PHASES][PC_ORIGINS][PC_BATCHES][PC_ROUTES][PC_WIDTHS];
    uint64_t lists[PC_PHASES][2], jobs[PC_PHASES][2];
    uint64_t column_calls[PC_PHASES], grouped_pack_rows[PC_PHASES], shared_pack_borrowed_rows[PC_PHASES];
} ProjectionCoverage;
#if defined(_MSC_VER)
static __declspec(thread) ProjectionCoverage *projection_coverage;
#else
static _Thread_local ProjectionCoverage *projection_coverage;
#endif

static unsigned weight_env_uint(const char *name, unsigned max);
ModelProfile *model_profile_bind(ModelProfile *p) {
    ModelProfile *prev = profile;
    if (!prev && p) {
        projection_coverage = calloc(1, sizeof(*projection_coverage));
        if (projection_coverage) {
            ProjectionCoverage *c = projection_coverage;
            c->owner = p;
            const Model *m = p->target;
            if (m && p->scope && !strcmp(p->scope, "cli_generation") && !m->gpu && !m->ink &&
                (m->c[C_FAMILY] == FAMILY_QWEN35 || m->c[C_FAMILY] == FAMILY_QWEN4 ||
                 m->c[C_FAMILY] == FAMILY_MINICPM5)) {
                c->local = 1;
                c->entry_pos = m->pos;
                c->prompt_end = -1;
                if (m->c[C_EXPERTS] > 0)
                    c->experts = expert_profile_open(m->c[C_LAYERS],m->c[C_EXPERTS],m->c[C_TOPK]);
                if (c->experts && weight_env_uint("VKLLM_EXPERT_PREDICT", 1) &&
                    !expert_profile_prediction_enable(c->experts))
                    fputs("PROFILE expert_prediction unavailable=allocation-or-topk\n", stderr);
            }
        }
    } else if (prev && !p) {
        if (projection_coverage) expert_profile_close(projection_coverage->experts);
        free(projection_coverage);
        projection_coverage = NULL;
    }
    profile = p;
    return prev;
}
static ProjectionCoverage *active_projection_coverage(void) {
    ProjectionCoverage *p = projection_coverage;
    return p && p->owner == profile ? p : NULL;
}
static void coverage_add(uint64_t *v, uint64_t n) {
    *v = UINT64_MAX - *v < n ? UINT64_MAX : *v + n;
}
static void local_profile_print(const char *const *phase) {
    const ProjectionCoverage *c = active_projection_coverage();
    if (!c || !c->local) return;
    const Model *m = c->owner->target;
    const char *fmt = m->kvt == KV_Q8 ? "q8" : m->kvt == KV_Q4 ? "q4" : m->kvt == KV_BIPHASIC ? "biphasic" : m->kvt == KV_Q8_HAD ? "q8_had" : "f16";
    uint64_t per = 0;
    int owners = 0;
    for (int i = 0; i < m->c[C_LAYERS]; i++) {
        const Layer *l = &m->layers[i];
        if (!l->full || l->kv_src >= 0) continue;
        ++owners;
        coverage_add(&per, 2ull * l->nkv * l->kv_row);
    }
    fprintf(stderr, "PROFILE local_cpu family=%d streams=%d experts=%d topk=%d kv=%s owners=%d"
            " capacity_rows=%d entry_rows=%d prompt_end_rows=%d end_rows=%d sparse_pages=%d spill=%d"
            " bytes_per_kv_position=%" PRIu64, m->c[C_FAMILY],m->HCn,m->c[C_EXPERTS],
            m->c[C_TOPK],fmt,owners,m->ctx,c->entry_pos,c->prompt_end,m->pos,m->qsp,!!m->qssd,per);
    if (!profile->status && !profile->cancelled && m->pos>=0 && m->pos<=m->ctx &&
        (!m->pos || per <= UINT64_MAX / (unsigned)m->pos))
        fprintf(stderr," logical_end_kv_bytes=%" PRIu64,per*(unsigned)m->pos);
    else fputs(" logical_end_kv_bytes=unknown",stderr);
    fputs(" scope=target_KV_only_excludes_index_state_drafts_and_residency\n",stderr);
    if (m->df.on) {
        fprintf(stderr,"PROFILE local_draft version=%d block=%d undo=%d feature=%s captures=",
                m->df.v2 ? 2 : 1,m->df.block,m->spec_cap,
                m->HCn>1 ? "next_input_or_final_mix" : "post_layer_residual");
        for (int i=0;i<m->df.ncap;i++) fprintf(stderr,"%s%d",i?",":"",m->df.ids[i]);
        fputs(" revision=unknown tokenizer_identity=unknown\n",stderr);
    }
    for (int i=MP_PROMPT;i<=MP_VERIFY;i++) {
        const LocalPhase *w = &c->work[i];
        if (!w->mix_calls && !w->attention_rows) continue;
        fprintf(stderr,"PROFILE local_cpu phase=%s layer_rows=%" PRIu64 " mix_calls=%" PRIu64
                " mix_boundary_ms=%.4f update_rms_subset_ms=%.4f attention_layer_rows=%" PRIu64
                " attention_scan_ms=%.4f attended_positions=%" PRIu64 " causal_positions=%" PRIu64
                " unit=positions_per_query_before_head_expansion\n",
                phase[i],w->mix_rows,w->mix_calls,1000*w->mix_s,1000*w->update_norm_s,
                w->attention_rows,1000*w->scan_s,w->visible,w->causal);
        if (w->q8_row_tiles || w->q8_head_tiles || w->q8_single || w->q8_fallback)
            fprintf(stderr,"PROFILE q8_schedule phase=%s row_pair_tiles=%" PRIu64
                    " head_pair_tiles=%" PRIu64 " single_heads=%" PRIu64 " fallback_heads=%" PRIu64 "\n",
                    phase[i],w->q8_row_tiles,w->q8_head_tiles,w->q8_single,w->q8_fallback);
        if (w->hits || w->misses)
            fprintf(stderr,"PROFILE local_cache phase=%s hits=%" PRIu64 " misses=%" PRIu64
                    " admissions=%" PRIu64 " copied=%" PRIu64 " served=%" PRIu64
                    " unused_evicted=%" PRIu64 " canceled=%" PRIu64 " fill_ms=%.4f\n",
                    phase[i],w->hits,w->misses,w->admissions,w->copied,w->used,
                    w->evicted,w->aborted,w->stall_s*1000);
    }
    if (m->c[C_EXPERTS]>0 && !c->experts)
        fputs("PROFILE expert_profile=unavailable\n",stderr);
    expert_profile_print(c->experts);
}
static void projection_coverage_print(const char *const *phase) {
    const ProjectionCoverage *p = active_projection_coverage();
    if (!p) {
        fputs("PROFILE cpu_projection coverage=unavailable\n", stderr);
        return;
    }
    static const char *const origins[] = {"ordinary", "routed", "shared"};
    static const char *const batches[] = {"1", "2", "3", "4", "5-16", "17-64", "65+"};
    static const char *const routes[] = {"rp_q4", "rp_kf4", "rp_q8", "q4", "kf4", "q8", "q3",
                                  "q2a", "iq4_nl", "row4_fallback", "tail"};
    int pair2 = 0, pair3 = 0, pair4 = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT1
    fprintf(stderr,"PROFILE rp_q4_nt1 eligible=%d\n", !strcmp(kernels_isa(), "AVX2"));
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT2
    pair2 = !strcmp(kernels_isa(), "AVX2");
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT3
    pair3 = !strcmp(kernels_isa(), "AVX2");
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT4
    pair4 = !strcmp(kernels_isa(), "AVX2");
#endif
    fprintf(stderr, "PROFILE cpu_projection isa=\"%s\" rp_q4_pair_nt2=%d rp_q4_pair_nt3=%d rp_q4_pair_nt4=%d scratch_bytes=%zu"
                    " unit=weight_rows_per_activation_tile widths=1/2/3/4/8 (not elapsed time or bytes)\n",
            kernels_isa(), pair2, pair3, pair4, sizeof *p);
    for (int ph = 0; ph < PC_PHASES; ph++) {
        if (p->lists[ph][0] || p->lists[ph][1] || p->column_calls[ph]
            || p->grouped_pack_rows[ph] || p->shared_pack_borrowed_rows[ph])
            fprintf(stderr, "PROFILE %s cpu_projection single_lists=%" PRIu64 " grouped_lists=%" PRIu64
                    " single_list_jobs=%" PRIu64 " grouped_list_jobs=%" PRIu64 " column_calls=%" PRIu64
                    " grouped_pack_rows=%" PRIu64 " shared_pack_borrowed_rows=%" PRIu64 "\n",
                    phase[ph], p->lists[ph][0], p->lists[ph][1], p->jobs[ph][0], p->jobs[ph][1],
                    p->column_calls[ph], p->grouped_pack_rows[ph], p->shared_pack_borrowed_rows[ph]);
        for (int o = 0; o < PC_ORIGINS; o++) for (int b = 0; b < PC_BATCHES; b++) {
            int any = 0;
            for (int c = 0; c < PC_ROUTES; c++) {
                const uint64_t *v = p->rows[ph][o][b][c];
                if (!(v[0] || v[1] || v[2] || v[3] || v[4])) continue;
                if (!any++) fprintf(stderr, "PROFILE %s cpu_projection origin=%s job_batch=%s",
                                    phase[ph], origins[o], batches[b]);
                fprintf(stderr, " %s=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                        routes[c], v[0], v[1], v[2], v[3], v[4]);
            }
            if (any) fputc('\n', stderr);
        }
    }
}
ModelProfile *model_profile_current(void) { return profile; }
void model_profile_timing(ModelProfile *p, enum ModelProfStage stage, double seconds) {
    ModelProfTime *t = &p->time[p->phase][stage];
    t->seconds += seconds;
    ++t->n;
}
#define MP_BEGIN double mp_t0 = profile ? now_sec() : 0.0
#define MP_END(i) do { if (profile) model_profile_timing(profile, (i), now_sec() - mp_t0); } while (0)
static enum ModelProfPhase profile_forward_phase(const Model *m, int flags) {
    if (m != profile->target) return MP_DRAFT;
    return (flags & FWD_SPEC) ? MP_VERIFY : profile->phase;
}
static void model_profile_forward(const Model *m, int flags, int rows, int finished) {
    if (!profile) return;
    enum ModelProfPhase ph = profile_forward_phase(m, flags);
    if (finished) {
        profile->completed_rows[ph] += (uint64_t)rows;
        if (ph == MP_PROMPT) {
            ProjectionCoverage *c = active_projection_coverage();
            if (c && c->local) c->prompt_end = m->pos;
        }
        return;
    }
    ++profile->forward_chunks[ph]; profile->attempted_rows[ph] += (uint64_t)rows;
    if (ph == MP_VERIFY) ++profile->widths[rows > 4 ? 4 : rows - 1];
}
ModelSpecMeter *model_spec_meter_bind(ModelSpecMeter *meter) {
    ModelSpecMeter *old = spec_meter; spec_meter = meter; return old;
}
static void mp_copy_selected(int n, int without_forward) {
    if (spec_meter) ++spec_meter->copy_selected;
    if (profile) {
        ++profile->copy_selected; profile->copy_words += (uint64_t)n;
        if (without_forward) ++profile->copy_without_forward;
    }
}
static void mp_print_ms(const char *key, double seconds) {
    if (seconds >= 0.0) fprintf(stderr, " %s=%.3f", key, seconds * 1000.0);
    else fprintf(stderr, " %s=n/a", key);
}
void model_profile_print(void) {
    const ModelProfile *p = profile;
    if (!p) return;
    static const char *const phase[MP_PHASES] = {"prompt", "decode", "verify", "draft", "cache"};
    static const char *const source[MP_SOURCES] = {"none", "mtp", "external", "dflash", "solospec", "copy"};
    static const char *const stage[MP_STAGES] = {
        "layers", "activation_pack", "projection_dispatch", "attention_inclusive", "mlp_inclusive",
        "deltanet_inclusive", "conv_pool", "update_plus_snapshot_pool", "target_head_inclusive",
        "draft_layer_inclusive", "draft_head_inclusive", "shortlist_screen", "shortlist_merge",
        "exact_rescore", "native_full_head", "verify_call_inclusive", "commit_inclusive", "recurrent_restore",
        "snapshot_capture", "snapshot_restore", "distribution_cpu_inclusive", "cpu_draw", "gpu_host_range_inclusive"
    };
    const char *status = p->cancelled ? "cancelled" : p->status ? "failed" : "ok";
    fprintf(stderr, "PROFILE %s status=%s code=%d prompt_tokens=%d cached_tokens=%d routed_tokens=%" PRIu64,
            p->scope, status, p->status, p->prompt_tokens, p->cached_tokens, p->routed_tokens);
    if (!p->status) fprintf(stderr, " committed_output_tokens=%" PRIu64, p->routed_tokens);
    else fputs(" committed_output_tokens=n/a", stderr);
    mp_print_ms("prompt_ms", p->prompt_s);
    mp_print_ms("decode_ms", p->decode_started ? p->decode_s : -1.0);
    mp_print_ms("first_sample_ms", p->first_sample_s);
    mp_print_ms("first_visible_router_ms", p->first_visible_s);
    mp_print_ms("total_ms", p->total_s);
    mp_print_ms("ms_per_committed", !p->status && p->decode_started && p->routed_tokens ?
                p->decode_s / (double)p->routed_tokens : -1.0);
    fputc('\n', stderr);
    fputs("PROFILE verification width (attempted chunks/committed rounds/accepted guesses)", stderr);
    static const char *const width_name[5] = {"1", "2", "3", "4", "wider"};
    for (int i = 0; i < 5; ++i)
        fprintf(stderr, " %s=%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                width_name[i], p->widths[i], p->width_commits[i], p->width_accepted[i]);
    fputc('\n', stderr);
    for (int i = 0; i < MP_PHASES; ++i) {
        fprintf(stderr, "PROFILE %s forward_calls=%" PRIu64 " forward_chunks=%" PRIu64 " rows_attempted=%" PRIu64
                        " rows_completed=%" PRIu64 " screen_rows=%" PRIu64 " screened_candidates=%" PRIu64
                        " exact_rescored=%" PRIu64 " full_rows=%" PRIu64 "\n", phase[i],
                p->forward_calls[i], p->forward_chunks[i], p->attempted_rows[i], p->completed_rows[i], p->screen_rows[i],
                p->screen_candidates[i], p->rescored[i], p->full_rows[i]);
        int any = 0;
        for (int j = 0; j < MP_STAGES; ++j) if (p->time[i][j].n) {
            if (!any++) fprintf(stderr, "PROFILE %s stage_ms (nested; do not sum, absent=not measured)", phase[i]);
            fprintf(stderr, " %s=%.3f/%" PRIu64, stage[j], p->time[i][j].seconds * 1000, p->time[i][j].n);
        }
        if (any) fputc('\n', stderr);
    }
    for (int i = 1; i < MP_SOURCES; ++i) {
        const ModelProfDraft *d = &p->draft[i];
        if (!d->attempts && !d->rounds && !d->proposed) continue;
        fprintf(stderr, "PROFILE proposal %s attempts=%" PRIu64 " produced=%" PRIu64 " sent_to_verify=%" PRIu64
                " accepted_routed=%" PRIu64 " not_routed=%" PRIu64 " rejected_at_boundary=%" PRIu64
                " rounds=%" PRIu64 " completed_rounds=%" PRIu64 " routed_attributed=%" PRIu64,
                source[i], d->attempts, d->proposed, d->offered, d->accepted, d->offered - d->accepted,
                d->policy_reject, d->rounds, d->completed, d->outputs);
        /* Copy may be selected by a neural producer; the producer, not the chosen source, owns wall time. */
        if (d->attempts) mp_print_ms("producer_ms", d->producer_s);
        if (d->rounds) {
            mp_print_ms("producer_ms_bound_to_verify", d->bound_producer_s);
            fprintf(stderr, " routed_per_attempted_round=%.3f", (double)d->outputs / (double)d->rounds);
        }
        fputs(" accepted_prefix_hist=", stderr);
        for (int j = 0; j <= SPEC_MAX; ++j) if (d->accepted_len[j])
            fprintf(stderr, " %d:%" PRIu64, j, d->accepted_len[j]);
        fputc('\n', stderr);
    }
    fprintf(stderr, "PROFILE draft_vocab restricted=%" PRIu64 " full=%" PRIu64
                    " no_index=%" PRIu64 " shortlist_disabled=%" PRIu64 " full_limit=%" PRIu64 " rare_ratio=%" PRIu64 "\n",
            p->draft_restricted, p->draft_full, p->draft_widen[MP_WIDE_INDEX], p->draft_widen[MP_WIDE_DISABLED],
            p->draft_widen[MP_WIDE_LIMIT], p->draft_widen[MP_WIDE_RARE]);
    if (p->words_reason) {
        fprintf(stderr, "PROFILE draft_words_adapt reason=%s baseline=%d alternate=%d current=%d effective=%d transitions=%d skipped=%" PRIu64 " switch_ms=%.3f",
                p->words_reason, p->words_base, p->words_alt, p->words_current, p->words_effective,
                p->words_transitions, p->words_skipped, p->words_switch_s * 1000.0);
        for (int i=0; i<2; ++i) fprintf(stderr," %s_rounds=%" PRIu64 " tokens=%" PRIu64 " ms_per_committed=%.3f",
            i ? "alt" : "base", p->words_samples[i], p->words_tokens[i],
            p->words_tokens[i] ? 1000.0 * p->words_elapsed[i] / (double)p->words_tokens[i] : 0.0);
        fputc('\n',stderr);
    }
    fprintf(stderr, "PROFILE copy attempts=%" PRIu64 " selected=%" PRIu64 " produced=%" PRIu64
                    " without_neural_forward=%" PRIu64 "\n", p->copy_attempts, p->copy_selected,
            p->copy_words, p->copy_without_forward);
    fprintf(stderr, "PROFILE logical payload bytes (not DRAM) cpu_saved=%" PRIu64
                    " restored=%" PRIu64 " (each CPU recurrent copy reads and writes its payload); gpu_restore_requests=%" PRIu64
                    " serialized_snapshot_write=%" PRIu64 " serialized_snapshot_read=%" PRIu64 "\n", p->recur_saves,
            p->recur_restore, p->gpu_restore_requests, p->snap_written, p->snap_read);
    fprintf(stderr, "PROFILE selected capacity bytes scoring_per_request=%" PRIu64 " cpu_verify_undo=%" PRIu64
                    " cpu_moe_dispatch=%" PRIu64 " (capacity, not resident memory)\n",
            p->request_scratch, p->cpu_undo_capacity, p->moe_job_capacity);
    local_profile_print(phase);
    projection_coverage_print(phase);
}

static void df_capture(Model *m, int slot, int T, const float *src);

/* gpu_prefill_only (gpu_vk.c): the prefill / CPU handoff. The CPU owns every layer's conversation state;
   gpu_po_sync moves it across the boundary (the key/value rows written since the last handoff, and each
   layer's convolution ring / DeltaNet memory in full). */


#define ROW_CHUNK 16
#define PREFETCH_ROWS 1

/* ------------------------------------------------------------------ Task 4.6.3 / 4.7.1 repack (x86)
   Load-time 4-row weight repacking: with `repack = on`, the dense Q4 / KF4 / Q8 matrices the CPU
   multiplies (attention / DeltaNet / MLP projections, hyper-connections, routers, the MTP layer)
   get a second RAM copy whose rows are pre-transposed into exactly the group order dot_rows4
   streams (each whole 8-block group: vector 2i+h holds, in bytes 4k..4k+3, the weights
   16h+4i..16h+4i+3 of block b+k). Q4/KF4 stay 4-bit compact (KF4 pre-mapped through KF4_VALUES
   in the kernel), so the kernel loads 32-byte vectors instead of running tr8x4 + shifts for
   every decode/verify token. Task 4.7.1 interleaves the rows in memory: whole 4-row blocks x
   8-block groups sit contiguously, one cell per (row group, block group) = [4 rows x 8 f16
   block scales (64 B)][row0..row3 weights (128 B Q4/KF4, 256 B Q8)], so the 4-row kernel walks
   ONE sequential pointer (no power-of-2 cache-set aliasing between 4 row pointers); the packed
   footprint per row is nb*2 + cols/2 (Q4/KF4) or nb*2 + cols (Q8), the source row size. The
   byte values are what the kernel's shuffles produce, the arithmetic is unchanged, so the
   answers stay bit-for-bit `repack = off`. Matrices with < 4 rows keep W0 / dot_rows. The
   original file-backed block stays the source of truth (dequant, state, GPU uploads and every
   single-row path still read it). Excluded by design: the routed experts (too big to duplicate),
   the lm_head (scored row by row), the c_* column copies of input skipping, matrices of layers
   fully on the GPU, and the Inkling-2 / vision / DFlash paths. */
static int rp_local_cache_dir(char *out, size_t cap) {
    if (!out || cap < 16) return -1;
    const char *env = getenv("VKLLM_CACHE_DIR");
    int n = -1;
    if (env && env[0]) {
        n = snprintf(out, cap, "%s", env);
    } else {
#ifdef _WIN32
        const char *la = getenv("LOCALAPPDATA");
        const char *tmp = getenv("TEMP");
        if (la && la[0]) n = snprintf(out, cap, "%s\\vkllm\\cache", la);
        else if (tmp && tmp[0]) n = snprintf(out, cap, "%s\\vkllm-cache", tmp);
        else return -1;
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && xdg[0]) n = snprintf(out, cap, "%s/vkllm", xdg);
        else if (home && home[0]) n = snprintf(out, cap, "%s/.cache/vkllm", home);
        else n = snprintf(out, cap, "/tmp/vkllm-cache");
#endif
    }
    if (n <= 0 || (size_t)n >= cap) return -1;
    if (make_dirs(out) != 0) return -1;
    return 0;
}

static int g_gpu_kv_max = 0;
void model_set_gpu_kv_max(int max_tokens) { g_gpu_kv_max = max_tokens; }
static int g_multi_slot = 1;
void model_set_multi_slot(int slots) { g_multi_slot = slots > 1 ? slots : 1; }

static int g_lut_mode = LUT_MODE_AUTO, g_lut_prec = 0;
static int g_lut_compile = 0;
static uint64_t g_lut_cache_max_bytes = UINT64_C(16384) << 20;
void model_set_lut_config(int mode, int prec) { g_lut_mode = mode; g_lut_prec = prec; }
void model_set_lut_cache_config(int compile_on_load, uint64_t max_cache_bytes) {
    g_lut_compile = compile_on_load ? 1 : 0;
    g_lut_cache_max_bytes = max_cache_bytes;
}

static int lut_model_ctrlc_stop(void *user) {
    (void)user;
    return ctrlc_pressed();
}

static void lut_cache_setup_model(Model *m, int want_compile, uint64_t cache_cap) {
    if (!m || !m->mf.base || !m->dir || m->ndir <= 0) return;
    char cache_dir[1024];
    if (lut_default_cache_dir(cache_dir, sizeof(cache_dir)) != 0) return;

    uint32_t isa_tag = lut_host_cpu_isa_tag();
    uint32_t tile_rows = lut_isa_tile_rows((int)isa_tag);
    if (!tile_rows) return;

    int primary_q4 = (m->lut_mode == LUT_MODE_ON || want_compile) ? 1 : 0;
    LutCache *lc = &rm_store(m)->lut_cache;
    char why[192] = {0};

    /* Probe primary tensor set first, then alternate (so a superset --lut-compile-only cache also hits under --lut auto). */
    for (int pass = 0; pass < 2 && !lc->active; pass++) {
        int inc_q4 = (pass == 0) ? primary_q4 : (1 - primary_q4);
        LutSourceTensor *list = NULL;
        size_t n_list = 0u;
        if (lut_collect_vklm_tensors(m->dir, (uint32_t)m->ndir, m->mf.size, tile_rows, inc_q4, &list, &n_list) != 0)
            continue;
        if (!n_list) { free(list); continue; }

        LutCacheSpec spec;
        memset(&spec, 0, sizeof(spec));
        spec.cache_dir       = cache_dir;
        spec.src_mf          = &m->mf;
        spec.tensors         = list;
        spec.n_tensors       = n_list;
        spec.isa_tag         = isa_tag;
        spec.max_cache_bytes = cache_cap ? cache_cap : (UINT64_C(16384) << 20);
        spec.verify_pkg_sha  = 0;
        spec.force_allow_cap = want_compile;

        int rc = lut_cache_open(&spec, lc, why, sizeof(why));
        if (rc < 0) {
            fprintf(stderr, "note: lut_cache: %s; falling back to on-the-fly LUT\n",
                    why[0] ? why : "invalid or stale sidecar");
        }
        if (!lc->active && pass == 0 && want_compile) {
            double t0 = now_sec();
            fprintf(stderr, "lut_cache: building one-time bit-plane cache (%zu tensors)...\n", n_list);
            char out_path[1152] = {0};
            if (lut_cache_compile_and_commit(&spec, lut_model_ctrlc_stop, NULL, out_path, sizeof(out_path)) == 0) {
                fprintf(stderr, "lut_cache: compiled %zu tensors into %s in %.1f s\n",
                        n_list, out_path, now_sec() - t0);
                if (lut_cache_open(&spec, lc, why, sizeof(why)) != 0) {
                    fprintf(stderr, "note: lut_cache: compiled sidecar failed re-open (%s); falling back to on-the-fly LUT\n",
                            why[0] ? why : "validation error");
                }
            } else {
                fprintf(stderr, "note: lut_cache: compilation %s; falling back to on-the-fly LUT\n",
                        ctrlc_pressed() ? "cancelled" : "failed");
            }
        }
        free(list);
    }

    if (lc->active) {
        fprintf(stderr, "lut_cache: mapped %u bit-plane tensors (%.2f GB mapped, +0.00 GB private RAM)\n",
                lut_cache_entry_count(lc), (double)lut_cache_mapped_bytes(lc) / 1e9);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
extern const int8_t KF4_VALUES[16];   /* in kernels.c */
typedef struct { Model *m; const uint8_t *src; int type, cols; int64_t rows4; QMat rp; size_t nbytes; uint8_t *buf; int mapped; } RpMat;
static RpMat *g_rp; static int g_rp_n, g_rp_cap;
#define RP_ROWS 512   /* rows one repack task handles */

static RpMat *rp_find(const uint8_t *data, int type, int cols) {
    for (int i = 0; i < g_rp_n; i++)
        if (g_rp[i].src == data && g_rp[i].type == type && g_rp[i].cols == cols) return &g_rp[i];
    return NULL;
}
static int rp_find_slice(const QMat *W, QMat *out) {
    if (weight_is_rp(W->type)) return 0;
    for (int i = 0; i < g_rp_n; i++) {
        const RpMat *e = &g_rp[i];
        if (e->type != W->type || e->cols != W->cols) continue;
        if (W->data == e->src && W->rows == e->rp.rows) { *out = e->rp; return 1; }
        if (W->data >= e->src && (size_t)(W->data - e->src) < e->nbytes) {
            size_t off = (size_t)(W->data - e->src), rb = e->rp.row_bytes;
            if (rb > 0 && (off % (4 * rb)) == 0) {
                int64_t r0 = (int64_t)(off / rb);
                if (W->rows >= 4 && (W->rows & 3) == 0 && r0 + W->rows <= e->rows4) {
                    *out = e->rp;
                    out->data = e->rp.data + off;
                    out->rows = W->rows;
                    return 1;
                }
            }
        }
    }
    return 0;
}
static double rp_bytes(const Model *m) {
    uint64_t b = 0;
    for (int i = 0; i < g_rp_n; i++) if (g_rp[i].m == m && !g_rp[i].mapped) b += g_rp[i].nbytes;
    return (double)b;
}
static void rp_free_model(const Model *m) {
    for (int i = 0; i < g_rp_n; i++)
        if (g_rp[i].m == m) {
            if (!g_rp[i].mapped) free_huge((void *)g_rp[i].buf, g_rp[i].nbytes);
            g_rp[i] = g_rp[--g_rp_n];
            i--;
        }
}
static void rp_task(void *vctx, int task, int thread) {
    (void)thread;
    const RpMat *e = (const RpMat *)vctx;
    int nb = e->cols / QBLOCK, ngrp = nb / 8, t = e->type;
    size_t srb = qmat_row_bytes(t, e->cols);
    /* Task 4.7.1: rows come as contiguous blocks of 4 rows x (ngrp cells of 8 blocks): one cell =
       [row0..row3 f16 scales of blocks 8g..8g+7 (4 x 16 B)][row0..row3 weight bytes (wb per row:
       256 B Q8 / 128 B compact Q4-KF4)]. The byte transposition inside a row is the Task 4.6.3 one
       (vector 2j+h byte 4k+s4 = weight 16h+4j+s4 of block k; the Q4/KF4 loop writes the same
       bytes, two weights per byte), only the cell placement changed, so the kernel walks one pointer. */
    size_t wb = t == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb, srcg = t == WT_Q8 ? 256 : 128;
    int64_t r0 = (int64_t)task * RP_ROWS, r1 = r0 + RP_ROWS;
    if (r1 > e->rows4) r1 = e->rows4;   /* whole 4-row blocks only (the < 4 tail rows keep W0 / dot_rows) */
    for (int64_t r = r0; r < r1; r += 4) {
        uint8_t *base = e->buf + (size_t)(r / 4) * (size_t)ngrp * gsz;
        for (int g = 0; g < ngrp; g++) {
            uint8_t *cell = base + (size_t)g * gsz;
            for (int i = 0; i < 4; i++) {
                const uint8_t *s = e->src + (size_t)(r + i) * srb;
                memcpy(cell + (size_t)16 * i, s + (size_t)16 * g, 16);   /* the f16 scales of row r+i, blocks 8g..8g+7 */
                const uint8_t *sq = s + (size_t)nb * 2 + (size_t)g * srcg;
                uint8_t *dq = cell + 64 + (size_t)i * wb;
                if (t == WT_Q8) {
                    for (int h = 0; h < 2; h++)
                        for (int j = 0; j < 4; j++)
                            for (int k = 0; k < 8; k++)
                                for (int s4 = 0; s4 < 4; s4++)
                                    dq[(size_t)(2 * j + h) * 32 + 4 * k + s4] = sq[16 * h + 32 * k + 4 * j + s4];
                } else {   /* WT_Q4 / WT_KF4: stay 4-bit compact (128 B/group), pre-transposed for shift-free loads */
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 8; k++)
                            for (int s4 = 0; s4 < 4; s4++)
                                dq[(size_t)j * 32 + 4 * k + s4] = sq[16 * k + 4 * j + s4];
                }
            }
        }
    }
}
static void rp_mat(Model *m, const QMat *w) {
    if (!w->data || w->rows < 1) return;
    if (w->type != WT_Q8 && w->type != WT_Q4 && w->type != WT_KF4) return;
    if (w->cols < 256 || w->cols % 256 != 0) return;   /* the repacked rows need whole 8-block groups */
    if (w->rows < 4) return;   /* Task 4.7.1: only whole 4-row blocks are packed; smaller matrices keep W0 / dot_rows */
    if (rp_find(w->data, w->type, w->cols)) return;
    if (g_rp_n == g_rp_cap) {
        int cap = g_rp_cap ? 2 * g_rp_cap : 64;
        RpMat *n = (RpMat *)realloc(g_rp, sizeof(RpMat) * cap);
        if (!n) { fprintf(stderr, "note: repack: out of memory for the registry\n"); return; }
        g_rp = n; g_rp_cap = cap;
    }
    RpMat e; memset(&e, 0, sizeof e);
    e.m = m; e.src = w->data; e.type = w->type; e.cols = w->cols;
    int nb = w->cols / QBLOCK, ngrp = nb / 8;
    size_t wb = w->type == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb;   /* one cell: 64 B scales + 4 rows of weights */
    e.rp = *w;
    e.rp.type = w->type == WT_Q8 ? WT_RP_Q8 : w->type == WT_Q4 ? WT_RP_Q4 : WT_RP_KF4;
    /* Task 4.7.1: row_bytes = ngrp * gsz / 4, the bytes one row takes on average in its 4-row block
       = nb*2 + (Q8 ? 32*nb : 16*nb) = qmat_row_bytes(w->type, w->cols), so the packed footprint is
       exactly the source size times (rows & ~3) - same as Task 4.6.3's compact repack (asserted by
       construction: nbytes = rows4 * row_bytes below). rp.rows stays w->rows (mm_run keeps chunk
       starts 4-row aligned, so mm_task's r * row_bytes lands on block bases with r % 4 == 0, and
       the < 4 tail rows read W0 through dot_rows, unchanged). */
    e.rp.row_bytes = (size_t)ngrp * (gsz / 4);
    e.rp.data = NULL;
    e.rows4 = w->rows & ~(int64_t)3;
    e.nbytes = (size_t)e.rows4 * e.rp.row_bytes;
    e.buf = (uint8_t *)alloc_huge_try(e.nbytes);   /* Task 4.7.4: 2 MB pages preferred; rp_task overwrites every byte */
    if (!e.buf) { fprintf(stderr, "note: repack: out of memory for a %.2f GB matrix; keeping the untransposed one\n", (double)e.nbytes / 1e9); return; }
    e.rp.data = e.buf;
    g_rp[g_rp_n++] = e;
    pool_run(rp_task, &g_rp[g_rp_n - 1], (int)((e.rows4 + RP_ROWS - 1) / RP_ROWS));
}
static void rp_layer(Model *m, const Layer *L) {   /* the dense matrices mm_run multiplies (never the c_* column copies or the routed experts) */
    rp_mat(m, &L->qkv); rp_mat(m, &L->z); rp_mat(m, &L->b); rp_mat(m, &L->a); rp_mat(m, &L->out);
    rp_mat(m, &L->q); rp_mat(m, &L->k); rp_mat(m, &L->v); rp_mat(m, &L->o); rp_mat(m, &L->idx_qk);
    rp_mat(m, &L->router); rp_mat(m, &L->shared_gate); rp_mat(m, &L->sh_gate); rp_mat(m, &L->sh_up); rp_mat(m, &L->sh_down);
    rp_mat(m, &L->mlp_gate); rp_mat(m, &L->mlp_up); rp_mat(m, &L->mlp_down);
    rp_mat(m, &L->ple_gate); rp_mat(m, &L->ple_proj);
    rp_mat(m, &L->attn_hc.down); rp_mat(m, &L->attn_hc.up); rp_mat(m, &L->attn_hc.inj);
    rp_mat(m, &L->mlp_hc.down); rp_mat(m, &L->mlp_hc.up); rp_mat(m, &L->mlp_hc.inj);
}

/* Disk-backed .rp4 zero-copy repack cache (<model>.rp4): stores pre-transposed 4-row
   tensors on disk so subsequent launches mmap them directly with 0 private RAM. */
#define RP_CACHE_MAGIC "VKRPK001"
#define RP_CACHE_VERSION 1u
typedef struct {
    char magic[8];          /* "VKRPK001" */
    uint32_t version;       /* 1 */
    uint32_t n_entries;
    uint64_t src_size;      /* m->mf.size */
    uint64_t src_fp;        /* 64-bit FNV-1a over m->mf.size, first 4096 B, and m->dir[0..ndir) */
    uint64_t dir_offset;    /* byte offset of RpCacheEnt[n_entries] */
    uint64_t total_size;    /* exact file byte length */
    uint64_t reserved[2];
} RpCacheHdr;
typedef struct {
    uint64_t src_off;       /* (uint64_t)(w->data - m->mf.base) */
    uint64_t rp_off;        /* 64-byte aligned offset in .rp4 */
    uint64_t nbytes;        /* rows4 * rp.row_bytes */
    int64_t rows;           /* w->rows */
    int64_t rows4;          /* w->rows & ~3 */
    int32_t type;           /* w->type */
    int32_t cols;           /* w->cols */
} RpCacheEnt;

static void rp_fnv_bytes(uint64_t *h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t v = *h;
    for (size_t i = 0; i < n; i++) v = (v ^ b[i]) * UINT64_C(1099511628211);
    *h = v;
}
static void rp_fnv_u64(uint64_t *h, uint64_t x) {
    uint64_t v = *h;
    for (int s = 0; s < 64; s += 8) v = (v ^ ((x >> s) & 255u)) * UINT64_C(1099511628211);
    *h = v;
}
static uint64_t rp_src_fingerprint(const Model *m) {
    uint64_t h = UINT64_C(14695981039346656037);
    rp_fnv_u64(&h, m->mf.size);
    size_t head = m->mf.size < 4096u ? (size_t)m->mf.size : 4096u;
    if (m->mf.base && head) rp_fnv_bytes(&h, m->mf.base, head);
    rp_fnv_u64(&h, (uint64_t)(m->ndir > 0 ? m->ndir : 0));
    if (m->dir) {
        for (int i = 0; i < m->ndir; i++) {
            const VkllmTensor *t = &m->dir[i];
            rp_fnv_bytes(&h, t->name, sizeof t->name);
            rp_fnv_u64(&h, (uint64_t)t->type);
            rp_fnv_u64(&h, (uint64_t)t->ndim);
            for (int d = 0; d < 4; d++) rp_fnv_u64(&h, t->shape[d]);
            rp_fnv_u64(&h, t->offset);
            rp_fnv_u64(&h, t->nbytes);
        }
    }
    return h;
}
static int rp_mat_eligible(const Model *m, const QMat *w, uint64_t *out_src_off,
                           int64_t *out_rows4, size_t *out_row_bytes, uint64_t *out_nbytes) {
    if (!m || !m->mf.base || !w || !w->data || w->rows < 4) return 0;
    if (w->type != WT_Q8 && w->type != WT_Q4 && w->type != WT_KF4) return 0;
    if (w->cols < 256 || w->cols % 256 != 0) return 0;
    uintptr_t base = (uintptr_t)m->mf.base, a = (uintptr_t)w->data;
    if (a < base || (uint64_t)(a - base) >= m->mf.size) return 0;
    uint64_t src_off = (uint64_t)(a - base);
    int nb = w->cols / QBLOCK, ngrp = nb / 8;
    size_t wb = w->type == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb;
    size_t rb = (size_t)ngrp * (gsz / 4);
    int64_t rows4 = w->rows & ~(int64_t)3;
    if (rb == 0 || (uint64_t)rows4 > UINT64_MAX / (uint64_t)rb) return 0;
    uint64_t nbytes = (uint64_t)rows4 * (uint64_t)rb;
    if (nbytes > m->mf.size - src_off) return 0;
    if (out_src_off) *out_src_off = src_off;
    if (out_rows4) *out_rows4 = rows4;
    if (out_row_bytes) *out_row_bytes = rb;
    if (out_nbytes) *out_nbytes = nbytes;
    return 1;
}

typedef struct { const QMat **items; int n, cap; } RpMatList;
static int rp_list_push(RpMatList *list, const Model *m, const QMat *w) {
    if (!rp_mat_eligible(m, w, NULL, NULL, NULL, NULL)) return 0;
    for (int i = 0; i < list->n; i++) {
        const QMat *p = list->items[i];
        if (p->data == w->data && p->type == w->type && p->cols == w->cols) return 0;
    }
    if (list->n == list->cap) {
        int cap = list->cap ? 2 * list->cap : 64;
        const QMat **n = (const QMat **)realloc(list->items, sizeof(*n) * (size_t)cap);
        if (!n) return -1;
        list->items = n; list->cap = cap;
    }
    list->items[list->n++] = w;
    return 0;
}
static int rp_collect_layer_dense(RpMatList *list, const Model *m, const Layer *L) {
    const QMat *mats[] = {
        &L->qkv, &L->z, &L->b, &L->a, &L->out,
        &L->q, &L->k, &L->v, &L->o, &L->idx_qk,
        &L->router, &L->shared_gate, &L->sh_gate, &L->sh_up, &L->sh_down,
        &L->mlp_gate, &L->mlp_up, &L->mlp_down,
        &L->ple_gate, &L->ple_proj,
        &L->attn_hc.down, &L->attn_hc.up, &L->attn_hc.inj,
        &L->mlp_hc.down, &L->mlp_hc.up, &L->mlp_hc.inj
    };
    for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++)
        if (rp_list_push(list, m, mats[i]) != 0) return -1;
    return 0;
}
static int rp_collect_model(RpMatList *list, const Model *m, int do_dense, int do_experts, int all_layers) {
    int NL = m->c[C_LAYERS];
    const Mtp *P = &m->mtp;
    if (do_dense) {
        for (int l = 0; l < NL; l++)
            if (all_layers || !m->layers[l].gpu)
                if (rp_collect_layer_dense(list, m, &m->layers[l]) != 0) return -1;
        if (P->on)
            if (rp_collect_layer_dense(list, m, &P->L) != 0) return -1;
        if (m->HCn > 1) {
            if (rp_list_push(list, m, &m->final_hc.down) != 0 ||
                rp_list_push(list, m, &m->final_hc.up) != 0 ||
                rp_list_push(list, m, &m->final_hc.inj) != 0) return -1;
        }
        if (rp_list_push(list, m, &m->gple_proj) != 0) return -1;
        if (!rm_view(m)->evidence_role) {
            if (rp_list_push(list, m, &m->ple.key) != 0 ||
                rp_list_push(list, m, &m->ple.value) != 0) return -1;
        }
    }
    if (do_experts) {
        if (P->on && P->L.moe && (all_layers || !P->L.gpu_experts)) {
            if (rp_list_push(list, m, &P->L.ex_gate_up) != 0 ||
                rp_list_push(list, m, &P->L.ex_down) != 0) return -1;
        }
        for (int l = 0; l < NL; l++) {
            if (!m->layers[l].moe) continue;
            if (!all_layers && m->layers[l].gpu_experts) continue;
            if (rp_list_push(list, m, &m->layers[l].ex_gate_up) != 0 ||
                rp_list_push(list, m, &m->layers[l].ex_down) != 0) return -1;
        }
    }
    return 0;
}

static int rp_cache_validate(const MappedFile *rp_mf, const Model *m, uint64_t src_fp) {
    if (!rp_mf || !rp_mf->base || rp_mf->size < sizeof(RpCacheHdr)) return 0;
    RpCacheHdr hdr;
    memcpy(&hdr, rp_mf->base, sizeof hdr);
    if (memcmp(hdr.magic, RP_CACHE_MAGIC, 8) != 0 || hdr.version != RP_CACHE_VERSION) return 0;
    if (hdr.src_size != m->mf.size || hdr.src_fp != src_fp) return 0;
    if (hdr.total_size != rp_mf->size || hdr.n_entries == 0) return 0;
    if (hdr.dir_offset < sizeof(RpCacheHdr) || hdr.dir_offset > hdr.total_size || (hdr.dir_offset & 7u) != 0) return 0;
    uint64_t dir_avail = hdr.total_size - hdr.dir_offset;
    if ((uint64_t)hdr.n_entries > dir_avail / sizeof(RpCacheEnt)) return 0;
    if ((uint64_t)hdr.n_entries * sizeof(RpCacheEnt) != dir_avail) return 0;
    for (uint32_t i = 0; i < hdr.n_entries; i++) {
        RpCacheEnt ent;
        memcpy(&ent, rp_mf->base + hdr.dir_offset + (uint64_t)i * sizeof(RpCacheEnt), sizeof ent);
        if ((ent.rp_off & 63u) != 0 || ent.rp_off < sizeof(RpCacheHdr) || ent.rp_off > hdr.dir_offset) return 0;
        if (ent.nbytes > hdr.dir_offset - ent.rp_off) return 0;
        if (ent.type != WT_Q8 && ent.type != WT_Q4 && ent.type != WT_KF4) return 0;
        if (ent.cols < 256 || ent.cols % 256 != 0) return 0;
        if (ent.rows < 4 || ent.rows4 != (ent.rows & ~(int64_t)3)) return 0;
        int nb = ent.cols / QBLOCK, ngrp = nb / 8;
        size_t wb = ent.type == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb;
        size_t rb = (size_t)ngrp * (gsz / 4);
        if (rb == 0 || (uint64_t)ent.rows4 > UINT64_MAX / (uint64_t)rb) return 0;
        if (ent.nbytes != (uint64_t)ent.rows4 * (uint64_t)rb) return 0;
        if (ent.src_off >= m->mf.size || ent.nbytes > m->mf.size - ent.src_off) return 0;
    }
    return 1;
}
static int rp_cache_find_ent(const MappedFile *rp_mf, const Model *m, const QMat *w, RpCacheEnt *out) {
    uint64_t src_off = 0, nbytes = 0;
    int64_t rows4 = 0;
    if (!rp_mat_eligible(m, w, &src_off, &rows4, NULL, &nbytes)) return 0;
    RpCacheHdr hdr;
    memcpy(&hdr, rp_mf->base, sizeof hdr);
    for (uint32_t i = 0; i < hdr.n_entries; i++) {
        RpCacheEnt ent;
        memcpy(&ent, rp_mf->base + hdr.dir_offset + (uint64_t)i * sizeof(RpCacheEnt), sizeof ent);
        if (ent.src_off == src_off && ent.type == w->type && ent.cols == w->cols &&
            ent.rows == w->rows && ent.rows4 == rows4 && ent.nbytes == nbytes) {
            if (out) *out = ent;
            return 1;
        }
    }
    return 0;
}
static int rp_cache_covers(const MappedFile *rp_mf, const Model *m, const RpMatList *need) {
    for (int i = 0; i < need->n; i++)
        if (!rp_cache_find_ent(rp_mf, m, need->items[i], NULL)) return 0;
    return 1;
}
static int rp_bind_mapped(Model *m, const QMat *w, const MappedFile *rp_mf, const RpCacheEnt *ent) {
    if (rp_find(w->data, w->type, w->cols)) return 0;
    if (g_rp_n == g_rp_cap) {
        int cap = g_rp_cap ? 2 * g_rp_cap : 64;
        RpMat *n = (RpMat *)realloc(g_rp, sizeof(RpMat) * (size_t)cap);
        if (!n) return -1;
        g_rp = n; g_rp_cap = cap;
    }
    RpMat e; memset(&e, 0, sizeof e);
    e.m = m; e.src = w->data; e.type = w->type; e.cols = w->cols;
    int nb = w->cols / QBLOCK, ngrp = nb / 8;
    size_t wb = w->type == WT_Q8 ? 256 : 128, gsz = 64 + 4 * wb;
    e.rp = *w;
    e.rp.type = w->type == WT_Q8 ? WT_RP_Q8 : w->type == WT_Q4 ? WT_RP_Q4 : WT_RP_KF4;
    e.rp.row_bytes = (size_t)ngrp * (gsz / 4);
    e.rp.data = rp_mf->base + ent->rp_off;
    e.rows4 = ent->rows4;
    e.nbytes = (size_t)ent->nbytes;
    e.buf = NULL;
    e.mapped = 1;
    g_rp[g_rp_n++] = e;
    return 0;
}

typedef struct {
    const Model *m;
    const RpMatList *build;
    uint64_t src_fp;
    RpCacheEnt *ents;
    uint64_t dir_offset;
    uint64_t total_size;
    size_t max_nbytes;
} RpCacheWriteCtx;

static int rp_cache_write_cb(FILE *f, void *vctx) {
    const RpCacheWriteCtx *ctx = (const RpCacheWriteCtx *)vctx;
    uint8_t *scratch = (uint8_t *)alloc_huge_try(ctx->max_nbytes);
    if (!scratch) return -1;
    RpCacheHdr hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, RP_CACHE_MAGIC, 8);
    hdr.version = RP_CACHE_VERSION;
    hdr.n_entries = (uint32_t)ctx->build->n;
    hdr.src_size = ctx->m->mf.size;
    hdr.src_fp = ctx->src_fp;
    hdr.dir_offset = ctx->dir_offset;
    hdr.total_size = ctx->total_size;
    if (fwrite(&hdr, sizeof hdr, 1, f) != 1) { free_huge(scratch, ctx->max_nbytes); return -1; }
    static const uint8_t zpad[64] = {0};
    for (int i = 0; i < ctx->build->n; i++) {
        const QMat *w = ctx->build->items[i];
        const RpCacheEnt *ent = &ctx->ents[i];
        RpMat tmp;
        memset(&tmp, 0, sizeof tmp);
        tmp.src = w->data;
        tmp.type = w->type;
        tmp.cols = w->cols;
        tmp.rows4 = ent->rows4;
        tmp.nbytes = (size_t)ent->nbytes;
        tmp.buf = scratch;
        pool_run(rp_task, &tmp, (int)((tmp.rows4 + RP_ROWS - 1) / RP_ROWS));
        size_t pos = 0;
        while (pos < tmp.nbytes) {
            size_t chunk = tmp.nbytes - pos;
            if (chunk > (64u << 20)) chunk = (64u << 20);
            if (fwrite(scratch + pos, 1, chunk, f) != chunk) { free_huge(scratch, ctx->max_nbytes); return -1; }
            pos += chunk;
        }
        size_t pad = (size_t)((64u - (ent->nbytes & 63u)) & 63u);
        if (pad && fwrite(zpad, 1, pad, f) != pad) { free_huge(scratch, ctx->max_nbytes); return -1; }
    }
    if (fwrite(ctx->ents, sizeof(RpCacheEnt), (size_t)ctx->build->n, f) != (size_t)ctx->build->n) {
        free_huge(scratch, ctx->max_nbytes);
        return -1;
    }
    free_huge(scratch, ctx->max_nbytes);
    return 0;
}

static int rp_journal_path(char *out, size_t cap) {
    char dir[1024];
    if (rp_local_cache_dir(dir, sizeof dir) != 0) return -1;
#ifdef _WIN32
    int n = snprintf(out, cap, "%s\\repack_journal.bin", dir);
#else
    int n = snprintf(out, cap, "%s/repack_journal.bin", dir);
#endif
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

#define RP_JRN_MAGIC "VKRJRN01"
#define RP_JRN_END   "VKRJEND1"
typedef struct {
    char magic[8];
    uint64_t path_len;
    uint64_t t_off;
    uint64_t nbytes;
    uint64_t dir_entry_off;
    VkllmTensor orig_dir;
} RpJrnHdr;

static int rp_write_chunks(FILE *f, const uint8_t *buf, uint64_t nbytes) {
    uint64_t pos = 0;
    while (pos < nbytes) {
        size_t chunk = (nbytes - pos) > (64u << 20) ? (64u << 20) : (size_t)(nbytes - pos);
        if (fwrite(buf + pos, 1, chunk, f) != chunk) return -1;
        pos += chunk;
    }
    return 0;
}

static int rp_read_chunks(FILE *f, uint8_t *buf, uint64_t nbytes) {
    uint64_t pos = 0;
    while (pos < nbytes) {
        size_t chunk = (nbytes - pos) > (64u << 20) ? (64u << 20) : (size_t)(nbytes - pos);
        if (fread(buf + pos, 1, chunk, f) != chunk) return -1;
        pos += chunk;
    }
    return 0;
}

static int rp_journal_replay(const char *path) {
    if (!path || !path[0] || path[0] == '<') return 0;
    char jpath[1200];
    if (rp_journal_path(jpath, sizeof jpath) != 0) return 0;
    FILE *jf = fopen_utf8(jpath, "rb");
    if (!jf) return 0;
    RpJrnHdr jh;
    if (fread(&jh, sizeof jh, 1, jf) != 1 || memcmp(jh.magic, RP_JRN_MAGIC, 8) != 0) {
        fclose(jf);
        history_unlink(jpath);
        return 0;
    }
    size_t plen = strlen(path);
    if (jh.path_len == 0 || jh.path_len > 4096 || jh.nbytes == 0 || jh.nbytes > (UINT64_C(2) << 30)) {
        fclose(jf);
        history_unlink(jpath);
        return 0;
    }
    char *stored_path = (char *)malloc((size_t)jh.path_len + 1);
    if (!stored_path) { fclose(jf); return -1; }
    if (fread(stored_path, 1, (size_t)jh.path_len, jf) != (size_t)jh.path_len) {
        free(stored_path);
        fclose(jf);
        history_unlink(jpath);
        return 0;
    }
    stored_path[jh.path_len] = 0;
    if (jh.path_len != (uint64_t)plen || memcmp(stored_path, path, plen) != 0) {
        free(stored_path);
        fclose(jf);
        return 0; /* journal belongs to another model */
    }
    free(stored_path);
    char footer[8];
    uint64_t footer_off = (uint64_t)sizeof(RpJrnHdr) + jh.path_len + jh.nbytes;
    if (fseek64(jf, (long long)footer_off, SEEK_SET) != 0 ||
        fread(footer, 1, 8, jf) != 8 || memcmp(footer, RP_JRN_END, 8) != 0) {
        /* Journal itself was incomplete: target file was not touched yet. */
        fclose(jf);
        history_unlink(jpath);
        return 0;
    }
    FILE *tf = fopen_utf8(path, "r+b");
    if (!tf) {
        fprintf(stderr, "error: repack journal recovery could not open '%s' for writing\n", path);
        fclose(jf);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc(4u << 20);
    if (!buf) { fclose(tf); fclose(jf); return -1; }
    int ok = fseek64(jf, (long long)((uint64_t)sizeof(RpJrnHdr) + jh.path_len), SEEK_SET) == 0 &&
             fseek64(tf, (long long)jh.t_off, SEEK_SET) == 0;
    uint64_t rem = jh.nbytes;
    while (ok && rem > 0) {
        size_t chunk = rem > (4u << 20) ? (4u << 20) : (size_t)rem;
        if (fread(buf, 1, chunk, jf) != chunk || fwrite(buf, 1, chunk, tf) != chunk) { ok = 0; break; }
        rem -= chunk;
    }
    if (ok) {
        if (fseek64(tf, (long long)jh.dir_entry_off, SEEK_SET) != 0 ||
            fwrite(&jh.orig_dir, sizeof(VkllmTensor), 1, tf) != 1 ||
            fflush(tf) != 0)
            ok = 0;
    }
    free(buf);
    fclose(tf);
    fclose(jf);
    if (!ok) {
        fprintf(stderr, "error: repack journal recovery failed while restoring '%s'\n", path);
        return -1;
    }
    history_unlink(jpath);
    fprintf(stderr, "repack: recovered interrupted in-place upgrade for %s from local journal\n", path);
    return 1;
}

static int mem_repack_match(const char *s);
static int mem_layer_name(const char *s, const char **tail);

static int rp_inplace_tensor_eligible(const VkllmTensor *t, uint64_t mf_size, int do_dense, int do_experts) {
    if (!t || (t->type != WT_Q8 && t->type != WT_Q4 && t->type != WT_KF4)) return 0;
    if (t->ndim < 2 || t->ndim > 4) return 0;
    uint64_t cols_u = t->shape[t->ndim - 1];
    if (cols_u < 256 || cols_u > INT_MAX || (cols_u % 256) != 0) return 0;
    int cols = (int)cols_u;
    size_t rb = qmat_row_bytes((int)t->type, cols);
    if (rb == 0 || t->nbytes == 0 || (t->nbytes % rb) != 0) return 0;
    uint64_t rows = t->nbytes / rb;
    if (rows < 4 || (rows % 4) != 0) return 0;
    if (t->offset >= mf_size || t->nbytes > mf_size - t->offset) return 0;
    char nm[97];
    memcpy(nm, t->name, 96);
    nm[96] = 0;
    const char *tail = nm;
    int l = mem_layer_name(nm, &tail);
    if (l >= -1) {
        if (!strcmp(tail, "mlp.experts.gate_up_proj") ||
            !strcmp(tail, "mlp.experts.down_proj") ||
            !strcmp(tail, "mlp.experts.gate_up_proj.weight") ||
            !strcmp(tail, "mlp.experts.down_proj.weight"))
            return do_experts != 0;
        if (mem_repack_match(tail) ||
            !strcmp(tail, "ple.key_proj.weight") ||
            !strcmp(tail, "ple.value_proj.weight"))
            return do_dense != 0;
        return 0;
    }
    if (!strcmp(nm, "hyper_connection_mixer.input_mix_weight_down.weight") ||
        !strcmp(nm, "hyper_connection_mixer.input_mix_weight_up.weight") ||
        !strcmp(nm, "hyper_connection_mixer.block_inject_weight.weight") ||
        !strcmp(nm, "per_layer_model_projection.weight"))
        return do_dense != 0;
    return 0;
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int base_type, cols;
    int64_t rows;
    size_t rb;
} RpInplaceTaskCtx;

static void rp_inplace_task(void *vctx, int task, int thread) {
    (void)thread;
    const RpInplaceTaskCtx *c = (const RpInplaceTaskCtx *)vctx;
    int64_t r0 = (int64_t)task * RP_ROWS;
    int64_t r1 = r0 + RP_ROWS;
    if (r1 > c->rows) r1 = c->rows;
    for (int64_t r = r0; r < r1; r += 4) {
        weight_repack_tile(c->base_type,
                           c->src + (size_t)r * c->rb,
                           c->cols,
                           c->dst + (size_t)r * c->rb);
    }
}

typedef struct {
    uint64_t offset;
    uint64_t nbytes;
    uint64_t dir_entry_off;
    int64_t rows;
    int cols;
    int old_type;
    int new_type;
    size_t rb;
    VkllmTensor orig_dir;
} RpInplaceItem;

/* Returns 1 if native WT_RP_* tensors are active in-place, 0 to fall back, -1 on fatal remap error. */
static int rp_inplace_upgrade(Model *m, const char *path, int do_dense, int do_experts) {
    const VkllmHeader *hdr = (const VkllmHeader *)m->mf.base;
    const VkllmTensor *dir = (const VkllmTensor *)(m->mf.base + hdr->dir_offset);
    uint32_t nt = hdr->n_tensors;
    int n_need = 0, n_already_rp = 0;
    for (uint32_t i = 0; i < nt; i++) {
        if (weight_is_rp((int)dir[i].type)) n_already_rp++;
        else if (rp_inplace_tensor_eligible(&dir[i], m->mf.size, do_dense, do_experts)) n_need++;
    }
    if (n_need == 0) {
        if (n_already_rp > 0) {
            fprintf(stderr, "repack: native pre-transposed tensors active in model file (+0.00 GB RAM, 0 extra disk bytes)\n");
            return 1;
        }
        return 0;
    }
    char jpath[1200];
    if (rp_journal_path(jpath, sizeof jpath) != 0) return 0;

    RpInplaceItem *items = (RpInplaceItem *)calloc((size_t)n_need, sizeof *items);
    if (!items) return 0;
    int idx = 0;
    size_t max_nbytes = 0;
    for (uint32_t i = 0; i < nt && idx < n_need; i++) {
        if (!rp_inplace_tensor_eligible(&dir[i], m->mf.size, do_dense, do_experts)) continue;
        RpInplaceItem *it = &items[idx++];
        it->offset = dir[i].offset;
        it->nbytes = dir[i].nbytes;
        it->dir_entry_off = hdr->dir_offset + (uint64_t)i * sizeof(VkllmTensor);
        it->cols = (int)dir[i].shape[dir[i].ndim - 1];
        it->old_type = (int)dir[i].type;
        it->new_type = weight_to_rp(it->old_type);
        it->rb = qmat_row_bytes(it->old_type, it->cols);
        it->rows = (int64_t)(it->nbytes / it->rb);
        it->orig_dir = dir[i];
        if (it->nbytes > (uint64_t)SIZE_MAX) { free(items); return 0; }
        if ((size_t)it->nbytes > max_nbytes) max_nbytes = (size_t)it->nbytes;
    }

    /* Windows forbids opening a file r+b while a read-only mapping is open. */
    unmap_file(&m->mf);
    FILE *fp = fopen_utf8(path, "r+b");
    if (!fp) {
        free(items);
        if (map_file(path, &m->mf) != 0) {
            fprintf(stderr, "error: failed to re-map model file '%s'\n", path);
            return -1;
        }
        return 0; /* read-only model file: fall back to C: .rp4 cache */
    }

    uint8_t *orig_buf = (uint8_t *)alloc_huge_try(max_nbytes);
    uint8_t *rp_buf = orig_buf ? (uint8_t *)alloc_huge_try(max_nbytes) : NULL;
    if (!orig_buf || !rp_buf) {
        if (orig_buf) free_huge(orig_buf, max_nbytes);
        if (rp_buf) free_huge(rp_buf, max_nbytes);
        fclose(fp);
        free(items);
        if (map_file(path, &m->mf) != 0) return -1;
        return 0;
    }

    fprintf(stderr, "repack: upgrading %d tensors in-place inside %s (one-time; journal on C:, 0 extra disk bytes)...\n",
            idx, path);
    size_t plen = strlen(path);
    int upgraded = 0, failed = 0;
    for (int i = 0; i < idx; i++) {
        const RpInplaceItem *it = &items[i];
        if (fseek64(fp, (long long)it->offset, SEEK_SET) != 0 ||
            rp_read_chunks(fp, orig_buf, it->nbytes) != 0) {
            failed = 1;
            break;
        }
        /* Write crash-safe undo journal on local C: cache drive before modifying model file. */
        FILE *jf = fopen_utf8(jpath, "wb");
        if (!jf) { failed = 1; break; }
        RpJrnHdr jh;
        memset(&jh, 0, sizeof jh);
        memcpy(jh.magic, RP_JRN_MAGIC, 8);
        jh.path_len = (uint64_t)plen;
        jh.t_off = it->offset;
        jh.nbytes = it->nbytes;
        jh.dir_entry_off = it->dir_entry_off;
        jh.orig_dir = it->orig_dir;
        int jok = fwrite(&jh, sizeof jh, 1, jf) == 1 &&
                  fwrite(path, 1, plen, jf) == plen &&
                  rp_write_chunks(jf, orig_buf, it->nbytes) == 0 &&
                  fwrite(RP_JRN_END, 1, 8, jf) == 8 &&
                  fflush(jf) == 0;
        if (fclose(jf) != 0) jok = 0;
        if (!jok) {
            history_unlink(jpath);
            failed = 1;
            break;
        }

        RpInplaceTaskCtx tctx = { orig_buf, rp_buf, it->old_type, it->cols, it->rows, it->rb };
        pool_run(rp_inplace_task, &tctx, (int)((it->rows + RP_ROWS - 1) / RP_ROWS));

        uint32_t new_type_u32 = (uint32_t)it->new_type;
        if (fseek64(fp, (long long)it->offset, SEEK_SET) != 0 ||
            rp_write_chunks(fp, rp_buf, it->nbytes) != 0 ||
            fseek64(fp, (long long)(it->dir_entry_off + offsetof(VkllmTensor, type)), SEEK_SET) != 0 ||
            fwrite(&new_type_u32, sizeof new_type_u32, 1, fp) != 1 ||
            fflush(fp) != 0) {
            /* Leave journal intact so next launch replays and restores this tensor cleanly. */
            failed = 1;
            break;
        }

        /* Clear journal magic so completed tensor will not replay. */
        jf = fopen_utf8(jpath, "r+b");
        if (jf) {
            static const uint8_t z8[8] = {0};
            if (fwrite(z8, 1, 8, jf) == 8) fflush(jf);
            fclose(jf);
        }
        upgraded++;
    }

    free_huge(rp_buf, max_nbytes);
    free_huge(orig_buf, max_nbytes);
    fclose(fp);
    free(items);
    if (!failed) history_unlink(jpath);

    if (map_file(path, &m->mf) != 0) {
        fprintf(stderr, "error: failed to re-map model file '%s' after in-place upgrade\n", path);
        return -1;
    }
    if (!failed && upgraded > 0) {
        fprintf(stderr, "repack: native pre-transposed tensors active in model file (+0.00 GB RAM, 0 extra disk bytes)\n");
        return 1;
    }
    if (failed) {
        fprintf(stderr, "note: repack: in-place upgrade stopped after %d/%d tensors; remaining tensors use fallback\n",
                upgraded, idx);
    }
    return 0;
}

static int rp_cache_setup(Model *m, const char *path, int do_dense, int do_experts) {
    RpMatList need = {0};
    if (rp_collect_model(&need, m, do_dense, do_experts, 0) != 0 || need.n == 0) {
        free(need.items);
        return 0;
    }
    char cache_dir[1024];
    if (rp_local_cache_dir(cache_dir, sizeof cache_dir) != 0) {
        free(need.items);
        return 0;
    }

    ModelStorage *st = rm_store(m);
    uint64_t src_fp = rp_src_fingerprint(m);
    uint64_t name_h = UINT64_C(14695981039346656037);
    rp_fnv_bytes(&name_h, path, strlen(path));
    rp_fnv_u64(&name_h, src_fp);

    size_t rp_cap = strlen(cache_dir) + 32;
    char *rp_path = (char *)malloc(rp_cap);
    if (!rp_path) { free(need.items); return 0; }
#ifdef _WIN32
    snprintf(rp_path, rp_cap, "%s\\%016" PRIx64 ".rp4", cache_dir, name_h);
#else
    snprintf(rp_path, rp_cap, "%s/%016" PRIx64 ".rp4", cache_dir, name_h);
#endif
    int ready = 0;
    if (map_file(rp_path, &st->rp_mf) == 0) {
        if (rp_cache_validate(&st->rp_mf, m, src_fp) && rp_cache_covers(&st->rp_mf, m, &need))
            ready = 1;
        else
            unmap_file(&st->rp_mf);
    }

    if (!ready) {
        RpMatList build = {0};
        if (rp_collect_model(&build, m, do_dense, do_experts, 1) == 0 && build.n > 0) {
            RpCacheEnt *ents = (RpCacheEnt *)calloc((size_t)build.n, sizeof(RpCacheEnt));
            int ok = ents != NULL;
            uint64_t off = sizeof(RpCacheHdr);
            size_t max_nbytes = 0;
            for (int i = 0; ok && i < build.n; i++) {
                const QMat *w = build.items[i];
                uint64_t src_off = 0, nbytes = 0;
                int64_t rows4 = 0;
                if (!rp_mat_eligible(m, w, &src_off, &rows4, NULL, &nbytes) || nbytes > (uint64_t)SIZE_MAX) { ok = 0; break; }
                if (nbytes > UINT64_MAX - off) { ok = 0; break; }
                ents[i].src_off = src_off;
                ents[i].rp_off = off;
                ents[i].nbytes = nbytes;
                ents[i].rows = w->rows;
                ents[i].rows4 = rows4;
                ents[i].type = w->type;
                ents[i].cols = w->cols;
                if ((size_t)nbytes > max_nbytes) max_nbytes = (size_t)nbytes;
                off += nbytes;
                if (off > UINT64_MAX - 63u) { ok = 0; break; }
                off = (off + 63u) & ~(uint64_t)63u;
            }
            uint64_t dir_bytes = (uint64_t)build.n * sizeof(RpCacheEnt);
            if (ok && dir_bytes > UINT64_MAX - off) ok = 0;
            if (ok && max_nbytes > 0) {
                RpCacheWriteCtx wctx = { m, &build, src_fp, ents, off, off + dir_bytes, max_nbytes };
                fprintf(stderr, "repack_cache: building one-time disk cache %s (%.2f GB; next launches will map instantly in <1 s)...\n",
                        rp_path, (double)wctx.total_size / 1e9);
                if (atomic_stream_utf8(rp_path, rp_cache_write_cb, &wctx) == 0) {
                    if (map_file(rp_path, &st->rp_mf) == 0) {
                        if (rp_cache_validate(&st->rp_mf, m, src_fp) && rp_cache_covers(&st->rp_mf, m, &need))
                            ready = 1;
                        else
                            unmap_file(&st->rp_mf);
                    }
                } else {
                    fprintf(stderr, "note: repack_cache: could not write %s; falling back to in-RAM repack\n", rp_path);
                }
            }
            free(ents);
        }
        free(build.items);
    }

    int active = 0;
    if (ready) {
        int n0 = g_rp_n, ok = 1;
        for (int i = 0; i < need.n; i++) {
            RpCacheEnt ent;
            if (!rp_cache_find_ent(&st->rp_mf, m, need.items[i], &ent) ||
                rp_bind_mapped(m, need.items[i], &st->rp_mf, &ent) != 0) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            fprintf(stderr, "repack_cache: mapped %d pre-transposed tensors from disk (%.2f GB mapped, +0.00 GB private RAM)\n",
                    g_rp_n - n0, (double)st->rp_mf.size / 1e9);
            active = 1;
        } else {
            rp_free_model(m);
            unmap_file(&st->rp_mf);
        }
    }

    free(rp_path);
    free(need.items);
    return active;
}
#endif /* x86 */

/* Internal latency-history accessor. Call with the already-loaded model under
   normal engine ownership; the repack registry changes only on load/free.
   Commutative mix avoids registry reordering when another model is freed.
   Hash metadata relative to this file mapping, never pointer values or paths. */
uint64_t model_repack_tag(const Model *m) {
    if (!m || !m->mf.base || !m->mf.size) return 0;
#if defined(__x86_64__) || defined(_M_X64)
    uint64_t sum = 0, folds = 0, count = 0;
    uintptr_t base = (uintptr_t)m->mf.base;
    for (int i = 0; i < g_rp_n; i++) {
        const RpMat *e = &g_rp[i];
        if (e->m != m) continue;
        uintptr_t a = (uintptr_t)e->src;
        if (a < base || (uint64_t)(a - base) >= m->mf.size ||
            e->nbytes > m->mf.size - (uint64_t)(a - base)) return 0;
        uint64_t v = UINT64_C(14695981039346656037);
        const uint64_t fields[] = {(uint64_t)(a - base), (uint64_t)e->type, (uint64_t)e->cols,
                                  (uint64_t)e->rp.rows, (uint64_t)e->rows4, (uint64_t)e->nbytes};
        for (size_t f = 0; f < sizeof(fields) / sizeof(*fields); f++)
            for (int s = 0; s < 64; s += 8) v = (v ^ ((fields[f] >> s) & 255)) * UINT64_C(1099511628211);
        v ^= v >> 32; v *= UINT64_C(0xd6e8feb86659fd93); v ^= v >> 32;
        sum += v; folds ^= v; ++count;
    }
    if (count) {
        uint64_t tag = (sum * UINT64_C(0x9e3779b97f4a7c15)) ^ folds ^ (count * UINT64_C(0xd6e8feb86659fd93));
        return tag | UINT64_C(0x8000000000000000); /* reserve a distinct no-repack key */
    }
#endif
    return 1;
}

/* ------------------------------------------------------------------ tensor lookup */
static const VkllmTensor *find_tensor(const Model *m, const char *name) {
    for (int i = 0; i < m->ndir; i++) if (strncmp(m->dir[i].name, name, 96) == 0) return &m->dir[i];
    return NULL;
}
static QMat get_mat(Model *m, const char *name, int required) {
    QMat q; memset(&q, 0, sizeof q);
    const VkllmTensor *t = find_tensor(m, name);
    if (!t) {
        if (required) { fprintf(stderr, "error: tensor '%s' missing from model file\n", name); exit(1); }
        return q;
    }
    q.data = m->mf.base + t->offset;
    if (model_is_gguf(m)) {
        const ModelStorage *r=rm_view(m);
        const ModelGgufTensor *g=model_meta_gguf_tensor(r->gguf_meta,(uint32_t)(t-m->dir));
        if (g->converted_offset!=UINT64_MAX) q.data=r->gguf_weights+g->converted_offset;
    }
    q.type = (int)t->type;
    q.cols = (int)t->shape[t->ndim - 1];
    q.rows = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) q.rows *= (int64_t)t->shape[d];
    q.row_bytes = (q.type == WT_EXL3 && q.rows > 0) ? (size_t)(t->nbytes / (uint64_t)q.rows) : qmat_row_bytes(q.type, q.cols);
    if (q.type == WT_EXL3) {
        if ((q.rows % 128) != 0 || exl3_k2_from_row_bytes(q.row_bytes, q.cols) <= 0 ||
            q.row_bytes * (uint64_t)q.rows != t->nbytes) {
            fprintf(stderr, "error: EXL3 tensor '%s' has invalid strip geometry\n", name); exit(1);
        }
        char su_name[120];
        snprintf(su_name, sizeof su_name, "%s.su", name);
        const VkllmTensor *tsu = find_tensor(m, su_name);
        if (tsu && tsu->type == WT_F16 && tsu->nbytes == (uint64_t)q.cols * 2u)
            q.aux_f16 = (const uint16_t *)(m->mf.base + tsu->offset);
    } else if (q.type != WT_I64 && q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: tensor '%s' has unexpected size\n", name); exit(1);
    }
    return q;
}
static const float *get_f32(Model *m, const char *name) {
    QMat q = get_mat(m, name, 1);
    if (q.type != WT_F32) { fprintf(stderr, "error: tensor '%s' must be f32\n", name); exit(1); }
    return (const float *)q.data;
}

/* LFM3 GGUF represents half-rotary global attention with an inactive
   trailing half of the frequency pairs. Keep the full split-half stride.
   Accept the large divisor only as a complete suffix, never piecemeal. */
static int gg_partial_rope(const ModelGgufInfo *gg, const float *f, uint64_t n) {
    if (!gg->lfm3 || !n || n%2) return 0;
    for (uint64_t j=n/2;j<n;++j)
        if (f[j]!=1.0e30f) return 0;
    return 1;
}

static int gg_ends_with(const char *s, const char *suf) {
    size_t n=strlen(s), m=strlen(suf);
    return n>=m && !memcmp(s+n-m,suf,m);
}
static int gg_is_qk_name(const char *name) {
    return gg_ends_with(name,".self_attn.q_proj.weight") || gg_ends_with(name,".self_attn.k_proj.weight") ||
           gg_ends_with(name,".self_attn.q_proj.bias") || gg_ends_with(name,".self_attn.k_proj.bias");
}
static uint64_t gg_unperm_index(uint64_t dst_r, int hd, int rot) {
    int h=(int)(dst_r/(uint64_t)hd), j=(int)(dst_r%(uint64_t)hd), half=rot/2;
    int src_j=j<half ? 2*j : j<rot ? 2*(j-half)+1 : j;
    return (uint64_t)h*(uint64_t)hd+(uint64_t)src_j;
}
/* GGML packs each block as fp16 scale plus payload, while native rows
   collect all scales first. Q4_0 nibbles are j/j+16 exactly like WT_Q4,
   with the same biased codes and signed scale. Q8_0 bytes stay signed.
   For interleaved-RoPE GGUF (llama/mistral), Q/K rows are un-permuted to
   split-half order once here so CPU and Vulkan share exact split-half RoPE.
   This rearrangement does not dequantize or reround any low-bit weights. */
/* Lossless GGUF ternary (TQ1_0 / TQ2_0 / I2_S) -> canonical WT_TQ2 row transcoders (Phase L3). */
static inline void tq2_pack_row_codes(const uint8_t *codes, int n, uint8_t *dst_q) {
    for (int k = 0; k < n / 4; k++) {
        uint8_t c0 = codes[4 * k + 0]; if (c0 > 2u) c0 = 1u;
        uint8_t c1 = codes[4 * k + 1]; if (c1 > 2u) c1 = 1u;
        uint8_t c2 = codes[4 * k + 2]; if (c2 > 2u) c2 = 1u;
        uint8_t c3 = codes[4 * k + 3]; if (c3 > 2u) c3 = 1u;
        dst_q[k] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
}

static int tq1_0_row_to_tq2(const uint8_t *src, int cols, uint8_t *dst) {
    static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    int nb = cols / QBLOCK;
    int nb256 = cols / 256;
    float row_d = 1.0f;
    memcpy(dst, &row_d, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int sb = 0; sb < nb256; sb++) {
        const uint8_t *b = src + (size_t)sb * 54u;
        const uint8_t *qs = b;
        const uint8_t *qh = b + 48u;
        uint16_t d16;
        memcpy(&d16, b + 52u, 2u);
        if ((d16 & 0x7c00u) == 0x7c00u) return -1;
        for (int k = 0; k < 8; k++) memcpy(sc_dst + (size_t)(8 * sb + k) * 2u, &d16, 2u);
        uint8_t codes[256];
        for (int n = 0; n < 5; n++) {
            for (int m = 0; m < 32; m++) {
                uint8_t q = (uint8_t)(qs[m] * pow3[n]);
                codes[32 * n + m] = (uint8_t)(((uint16_t)q * 3u) >> 8);
            }
        }
        for (int n = 0; n < 5; n++) {
            for (int m = 0; m < 16; m++) {
                uint8_t q = (uint8_t)(qs[32 + m] * pow3[n]);
                codes[160 + 16 * n + m] = (uint8_t)(((uint16_t)q * 3u) >> 8);
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int m = 0; m < 4; m++) {
                uint8_t q = (uint8_t)(qh[m] * pow3[n]);
                codes[240 + 4 * n + m] = (uint8_t)(((uint16_t)q * 3u) >> 8);
            }
        }
        tq2_pack_row_codes(codes, 256, q_dst + (size_t)sb * 64u);
    }
    return 0;
}

static int tq2_0_row_to_tq2(const uint8_t *src, int cols, uint8_t *dst) {
    int nb = cols / QBLOCK;
    int nb256 = cols / 256;
    float row_d = 1.0f;
    memcpy(dst, &row_d, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int sb = 0; sb < nb256; sb++) {
        const uint8_t *b = src + (size_t)sb * 66u;
        const uint8_t *qs = b;
        uint16_t d16;
        memcpy(&d16, b + 64u, 2u);
        if ((d16 & 0x7c00u) == 0x7c00u) return -1;
        for (int k = 0; k < 8; k++) memcpy(sc_dst + (size_t)(8 * sb + k) * 2u, &d16, 2u);
        uint8_t codes[256];
        for (int jj = 0; jj < 2; jj++) {
            int j_off = jj * 32;
            for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 32; m++) {
                    uint8_t v = (uint8_t)((qs[j_off + m] >> (2 * l)) & 3u);
                    codes[j_off * 4 + l * 32 + m] = (v > 2u) ? 1u : v;
                }
            }
        }
        tq2_pack_row_codes(codes, 256, q_dst + (size_t)sb * 64u);
    }
    return 0;
}

static void i2_s_row_to_tq2(const uint8_t *src, int cols, float i2_scale, uint8_t *dst) {
    int nb = cols / QBLOCK;
    int nblk128 = cols / 128;
    uint16_t one16 = 0x3C00u;
    memcpy(dst, &i2_scale, 4u);
    uint8_t *sc_dst = dst + 4u;
    uint8_t *q_dst  = dst + 4u + (size_t)nb * 2u;
    for (int b = 0; b < nb; b++) memcpy(sc_dst + (size_t)b * 2u, &one16, 2u);
    for (int blk = 0; blk < nblk128; blk++) {
        const uint8_t *bp = src + (size_t)blk * 32u;
        uint8_t codes[128];
        for (int gp = 0; gp < 32; gp++) {
            uint8_t byte = bp[gp];
            codes[0  + gp] = (uint8_t)((byte >> 6) & 3u);
            codes[32 + gp] = (uint8_t)((byte >> 4) & 3u);
            codes[64 + gp] = (uint8_t)((byte >> 2) & 3u);
            codes[96 + gp] = (uint8_t)(byte & 3u);
        }
        tq2_pack_row_codes(codes, 128, q_dst + (size_t)blk * 32u);
    }
}

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    uint64_t rows;
    uint64_t cols;
    size_t src_rb, dst_rb;
    uint32_t ggml_type;
    int dst_wt;
    int unperm, hd, rot;
    int paired_mode; /* 0 = linear, 1 = gate_exps half [0..MI), 2 = up_exps half [MI..2*MI) */
    uint64_t mi;
    volatile int err;
} GgTranscodeJob;

static void gg_transcode_worker(void *arg, int tid, int nth) {
    GgTranscodeJob *job = (GgTranscodeJob *)arg;
    uint64_t total = job->rows;
    uint64_t r0 = (total * (uint64_t)tid) / (uint64_t)nth;
    uint64_t r1 = (total * (uint64_t)(tid + 1)) / (uint64_t)nth;
    if (r0 >= r1) return;
    float *tmp = (float *)malloc((size_t)job->cols * sizeof(float));
    if (!tmp) { job->err = 1; return; }
    for (uint64_t row = r0; row < r1; ++row) {
        if (job->err) break;
        uint64_t srow = job->unperm ? gg_unperm_index(row, job->hd, job->rot) : row;
        uint64_t drow = row;
        if (job->paired_mode == 1) {
            uint64_t e = row / job->mi, r = row % job->mi;
            drow = e * (2u * job->mi) + r;
        } else if (job->paired_mode == 2) {
            uint64_t e = row / job->mi, r = row % job->mi;
            drow = e * (2u * job->mi) + job->mi + r;
        }
        if (gg_transcode_row(job->ggml_type, job->dst_wt,
                             job->src + (size_t)srow * job->src_rb,
                             (int)job->cols,
                             job->dst + (size_t)drow * job->dst_rb, tmp) != 0) {
            job->err = 1;
            break;
        }
    }
    free(tmp);
}

static size_t gg_src_row_bytes(uint32_t ggml_type, uint64_t cols) {
    switch (ggml_type) {
    case 0:  return (size_t)cols * 4u;
    case 1: case 30: return (size_t)cols * 2u;
    case 2: case 20: return (size_t)(cols / 32u) * 18u;
    case 3:  return (size_t)(cols / 32u) * 20u;
    case 6:  return (size_t)(cols / 32u) * 22u;
    case 7:  return (size_t)(cols / 32u) * 24u;
    case 8:  return (size_t)(cols / 32u) * 34u;
    case 10: return (size_t)(cols / 256u) * 84u;
    case 11: return (size_t)(cols / 256u) * 110u;
    case 12: return (size_t)(cols / 256u) * 144u;
    case 13: return (size_t)(cols / 256u) * 176u;
    case 14: return (size_t)(cols / 256u) * 210u;
    case 16: return (size_t)(cols / 256u) * 66u;
    case 17: return (size_t)(cols / 256u) * 74u;
    case 18: return (size_t)(cols / 256u) * 98u;
    case 19: return (size_t)(cols / 256u) * 50u;
    case 21: return (size_t)(cols / 256u) * 110u;
    case 22: return (size_t)(cols / 256u) * 82u;
    case 23: return (size_t)(cols / 256u) * 136u;
    case 29: return (size_t)(cols / 256u) * 56u;
    case 39: return (size_t)(cols / 32u) * 17u;
    case 40: return (size_t)(cols / 32u) * 18u;
    default: return 0;
    }
}

static int gg_load_weights(Model *m) {
    ModelStorage *r=rm_store(m);
    const ModelMeta *meta=r->gguf_meta;
    const ModelGgufInfo *gg=model_meta_gguf_info(meta);
    if (!gg || gg->converted_bytes>SIZE_MAX-63) {
        fputs("error: invalid GGUF conversion storage size\n",stderr);
        return -1;
    }
    if (gg->converted_bytes) {
        r->gguf_allocation=malloc((size_t)gguf_arena_bytes(gg));
        if (!r->gguf_allocation) {
            fprintf(stderr,"error: cannot allocate %zu bytes for GGUF rows\n",(size_t)gguf_arena_bytes(gg));
            return -1;
        }
        r->gguf_weights=(uint8_t *)(((uintptr_t)r->gguf_allocation+63u)&~(uintptr_t)63u);
    }
    rm_count(m,RM_GGUF,gguf_arena_bytes(gg)+gg->tokenizer_bytes+gg->metadata_bytes);
    int hd=m->c[C_HEAD_DIM], rot=m->c[C_ROT_DIM];
    for (int i=0;i<m->ndir;++i) {
        const VkllmTensor *a=&m->dir[i];
        const ModelGgufTensor *g=model_meta_gguf_tensor(meta,(uint32_t)i);
        if (!g) {
            fprintf(stderr,"error: missing GGUF descriptor for %s\n",a->name);
            return -1;
        }
        const uint8_t *src=m->mf.base+a->offset;
        const uint64_t cols=a->shape[a->ndim-1];
        uint64_t rows=1;
        for (uint32_t d=0;d+1<a->ndim;++d) rows*=a->shape[d];
        int unperm=!gg->rope_neox && gg_is_qk_name(a->name);
        if (a->type==WT_GG_Q4_K || a->type==WT_GG_Q6_K) {
            int four=a->type==WT_GG_Q4_K;
            size_t step=four?144:210;
            if (!rows || !cols || cols%256 || (!unperm && g->converted_offset!=UINT64_MAX) ||
                g->ggml_type!=(four?12u:14u) || g->source_bytes!=rows*(cols/256)*step) {
                fprintf(stderr,"error: invalid GGUF K-block layout in %s\n",a->name);
                return -1;
            }
            /* Keep the finite-value admission check even for mapped rows. */
            for (size_t off=0;off<g->source_bytes;off+=step) {
                const uint8_t *b=src+off;
                if (four ? ((b[1]&0x7c)==0x7c || (b[3]&0x7c)==0x7c) :
                           (b[209]&0x7c)==0x7c) {
                    fprintf(stderr,"error: nonfinite GGUF scale in %s block %zu\n",a->name,off/step);
                    return -1;
                }
            }
            if (g->converted_offset!=UINT64_MAX) {
                size_t rb=(size_t)(cols/256)*step;
                uint8_t *dst=r->gguf_weights+g->converted_offset;
                for (uint64_t row=0;row<rows;++row) {
                    uint64_t srow=unperm?gg_unperm_index(row,hd,rot):row;
                    memcpy(dst+(size_t)row*rb,src+(size_t)srow*rb,rb);
                }
            }
            continue;
        }
        if (g->converted_offset==UINT64_MAX) {
            if (a->type==WT_MXFP4) {
                size_t nblk = (size_t)(rows * (cols / 32u));
                for (size_t b = 0; b < nblk; ++b) {
                    if (src[b * 17u] == 0xFFu) {
                        fprintf(stderr,"error: nonfinite GGUF MXFP4 scale in %s block %zu\n",a->name,b);
                        return -1;
                    }
                }
                continue;
            }
            const float *p=(const float *)src;
            for (uint64_t j=0;j<a->nbytes/4;++j) if (!isfinite(p[j])) {
                fprintf(stderr,"error: nonfinite GGUF value in %s at %zu\n",a->name,(size_t)j);
                return -1;
            }
            continue;
        }
        uint8_t *dst=r->gguf_weights+g->converted_offset;
        int is_up_exps = !strncmp(a->name, "gguf.up_exps.", 13);
        int paired_mode = 0;
        uint64_t src_rows = rows, pair_mi = 0;
        size_t srb_chk = gg_src_row_bytes(g->ggml_type, cols);
        if (is_up_exps && a->ndim == 3) {
            paired_mode = 2;
            pair_mi = a->shape[1];
            src_rows = a->shape[0] * a->shape[1];
        } else if (a->ndim == 3 && strstr(a->name, ".gate_up_proj") &&
                   srb_chk > 0 && (a->shape[1] & 1u) == 0 &&
                   g->source_bytes == a->shape[0] * (a->shape[1] / 2u) * (uint64_t)srb_chk) {
            paired_mode = 1;
            pair_mi = a->shape[1] / 2u;
            src_rows = a->shape[0] * pair_mi;
        }
        if (paired_mode ||
            (g->ggml_type!=0 && g->ggml_type!=1 && g->ggml_type!=2 && g->ggml_type!=8 &&
             g->ggml_type!=20 && g->ggml_type!=30 && g->ggml_type!=34 && g->ggml_type!=35 && g->ggml_type!=36)) {
            if (!srb_chk) {
                fprintf(stderr,"error: unsupported GGUF row stride for %s (type %u)\n",a->name,g->ggml_type);
                return -1;
            }
            GgTranscodeJob job = {
                .src = src, .dst = dst, .rows = src_rows, .cols = cols,
                .src_rb = srb_chk, .dst_rb = (size_t)weight_row_bytes((int)a->type, (int)cols),
                .ggml_type = g->ggml_type, .dst_wt = (int)a->type,
                .unperm = unperm, .hd = hd, .rot = rot,
                .paired_mode = paired_mode, .mi = pair_mi, .err = 0
            };
            int nth = m->nthreads > 1 && src_rows >= 64 ? m->nthreads : 1;
            if (nth > 1) pool_run(gg_transcode_worker, &job, nth);
            else gg_transcode_worker(&job, 0, 1);
            if (job.err) {
                fprintf(stderr,"error: nonfinite GGUF value while transcoding %s (type %u)\n",a->name,g->ggml_type);
                return -1;
            }
            continue;
        }
        if (g->ggml_type==0) {
            for (uint64_t row=0;row<rows;++row) {
                uint64_t srow=(unperm && a->ndim==2)?gg_unperm_index(row,hd,rot):row;
                const uint8_t *x=src+(size_t)srow*(size_t)cols*4u;
                uint8_t *y=dst+(size_t)row*(size_t)cols*4u;
                for (uint64_t j=0;j<cols;++j) {
                    uint64_t sj=(unperm && a->ndim==1)?gg_unperm_index(j,hd,rot):j;
                    float v;
                    memcpy(&v,x+4*sj,4);
                    if (!isfinite(v)) {
                        fprintf(stderr,"error: nonfinite GGUF value in %s row %zu column %zu\n",a->name,(size_t)row,(size_t)j);
                        return -1;
                    }
                    memcpy(y+4*j,&v,4);
                }
            }
        } else if (g->ggml_type==1 || g->ggml_type==30) {
            int is_bf16=g->ggml_type==30;
            for (uint64_t row=0;row<rows;++row) {
                uint64_t srow=(unperm && a->ndim==2)?gg_unperm_index(row,hd,rot):row;
                const uint8_t *x=src+(size_t)srow*(size_t)cols*2u;
                uint8_t *y=dst+(size_t)row*(size_t)cols*4u;
                for (uint64_t j=0;j<cols;++j) {
                    uint64_t sj=(unperm && a->ndim==1)?gg_unperm_index(j,hd,rot):j;
                    uint16_t raw;
                    memcpy(&raw,x+2*sj,2);
                    float v;
                    if (is_bf16) { uint32_t u=(uint32_t)raw<<16; memcpy(&v,&u,4); }
                    else v=f16_to_f32(raw);
                    if (!isfinite(v)) {
                        fprintf(stderr,"error: nonfinite GGUF value in %s row %zu column %zu\n",a->name,(size_t)row,(size_t)j);
                        return -1;
                    }
                    memcpy(y+4*j,&v,4);
                }
            }
        } else if (g->ggml_type==34 || g->ggml_type==35 || g->ggml_type==36) {
            size_t dst_rb = weight_row_bytes(WT_TQ2, (int)cols);
            float i2_scale = 1.0f;
            if (g->ggml_type == 36) {
                memcpy(&i2_scale, src + (size_t)(rows * cols) / 4u, 4u);
                if (!isfinite(i2_scale)) {
                    fprintf(stderr, "error: nonfinite GGUF I2_S scale in %s\n", a->name);
                    return -1;
                }
            }
            size_t src_rb = g->ggml_type == 34 ? (size_t)(cols / 256) * 54u
                          : g->ggml_type == 35 ? (size_t)(cols / 256) * 66u
                                               : (size_t)(cols / 4);
            for (uint64_t row = 0; row < rows; ++row) {
                uint64_t srow = unperm ? gg_unperm_index(row, hd, rot) : row;
                const uint8_t *x = src + (size_t)srow * src_rb;
                uint8_t *y = dst + (size_t)row * dst_rb;
                if (g->ggml_type == 34) {
                    if (tq1_0_row_to_tq2(x, (int)cols, y) != 0) {
                        fprintf(stderr, "error: nonfinite GGUF TQ1_0 scale in %s row %zu\n", a->name, (size_t)row);
                        return -1;
                    }
                } else if (g->ggml_type == 35) {
                    if (tq2_0_row_to_tq2(x, (int)cols, y) != 0) {
                        fprintf(stderr, "error: nonfinite GGUF TQ2_0 scale in %s row %zu\n", a->name, (size_t)row);
                        return -1;
                    }
                } else {
                    i2_s_row_to_tq2(x, (int)cols, i2_scale, y);
                }
            }
        } else {
            size_t nb=(size_t)cols/QBLOCK, payload=(g->ggml_type==2 || g->ggml_type==20)?16u:32u;
            size_t rb=nb*(payload+2u);
            for (uint64_t row=0;row<rows;++row) {
                uint64_t srow=unperm?gg_unperm_index(row,hd,rot):row;
                const uint8_t *x=src+(size_t)srow*rb;
                uint8_t *y=dst+(size_t)row*rb;
                for (size_t j=0;j<nb;++j) {
                    const uint8_t *b=x+j*(payload+2u);
                    uint16_t raw;
                    memcpy(&raw,b,2);
                    if ((raw&0x7c00u)==0x7c00u) {
                        fprintf(stderr,"error: nonfinite GGUF scale in %s row %zu block %zu\n",a->name,(size_t)row,j);
                        return -1;
                    }
                    memcpy(y+2*j,b,2);
                    memcpy(y+2*nb+payload*j,b+2,payload);
                }
            }
        }
    }
    const VkllmTensor *t=find_tensor(m,"gguf.rope_factors");
    if (t) {
        const float *f=get_f32(m,"gguf.rope_factors");
        uint64_t active=t->shape[0];
        if (gg_partial_rope(gg,f,active)) active/=2;
        for (uint64_t j=0;j<active;++j)
            if (!isfinite(f[j]) || f[j]<0.0625f || f[j]>1048576.0f) {
                fprintf(stderr,"error: unsupported GGUF rope_freqs.weight[%zu] = %.9g\n",(size_t)j,(double)f[j]);
                return -1;
            }
    }
    return 0;
}

static QMat sub_rows(const QMat *W, int64_t r0, int64_t n) {
    QMat s = *W; s.data = W->data + (size_t)r0 * W->row_bytes; s.rows = n; return s;
}
int model_tensor(const Model *m, const char *name, QMat *out) {
    *out = get_mat((Model *)m, name, 0);
    return out->data ? 0 : -1;
}


/* Owned immutable copies, not a "resident" OS page estimate. Runtime preparation
   happens on the calling thread before any MMJob captures a view. The worker
   pool joins both projections before the next layer may recycle a slot. */
enum { EX_SLOT_CAP = 128, ENG_JOBS = 32, ENG_STAGING = 65536 };
typedef struct { QMat gate, down; size_t down_at, pair; } ExpertLayout;
typedef struct { uint64_t seen; unsigned heat; int slot; } ExpertUse;
typedef struct { uint8_t *data; size_t payload; int key, ready, reused; } ExpertSlot;
typedef struct WeightIO {
    ExpertUse *use; ExpertLayout *layout; ExpertSlot *slots;
    uint8_t *arena, *spare;
    size_t arena_bytes, owned, initial_owned, stride;
    int mode, E, N, nslot, trained, train_visits, population, engram, raw_ok, eng_suspended;
    uint64_t tick, routed, hits, misses, useful, copied, ex_wasted, ex_unused_evicted, promotions, ex_backoffs;
    uint64_t guarded_skips;
    MappedHints *hints;
    size_t hint_limit;
    uint64_t hint_batches, hint_spans, hint_bytes, hint_busy, hint_resident;
    uint64_t eng_windows, eng_rows, eng_misses, eng_reads, eng_bytes, eng_useful, eng_wasted, eng_backoffs;
    double ex_until, eng_until, ex_stall, eng_stall;
    SysMemoryPressure pressure;
} WeightIO;

static int weight_cancelled(const Model *m) {
    return ctrlc_pressed() || (m->weight_stop && m->weight_stop(m->weight_stop_user));
}
static unsigned weight_env_uint(const char *name, unsigned max) {
    const char *p=getenv(name);
    if (!p || !*p) return 0;
    unsigned n=0;
    for (;*p;++p) {
        unsigned d=(unsigned)(*p-'0');
        if (d>9 || d>max || n>(max-d)/10) return 0;
        n=n*10+d;
    }
    return n;
}
static int env_bool_default(const char *name, int def) {
    const char *p = getenv(name);
    if (!p || !*p) return def;
    return strcmp(p, "0") != 0;
}
static float env_float_default(const char *name, float def) {
    const char *p = getenv(name);
    if (!p || !*p) return def;
    char *end = NULL;
    float v = strtof(p, &end);
    if (end == p || !isfinite(v) || v < 0.0f) return def;
    return v;
}
static int mapped_extent(const Model *m, const QMat *w, uint64_t *off) {
    if (!m->mf.base || !w->data || w->rows<=0 || w->cols<=0 || !w->row_bytes ||
        w->type==WT_I64 || w->row_bytes!=qmat_row_bytes(w->type,w->cols) ||
        (uint64_t)w->rows>SIZE_MAX/w->row_bytes) return 0;
    uintptr_t a=(uintptr_t)w->data, b=(uintptr_t)m->mf.base;
    if (a<b || a-b>m->mf.size || (uint64_t)w->rows*w->row_bytes>m->mf.size-(a-b)) return 0;
    *off=(uint64_t)(a-b);
    return 1;
}
static int expert_format(const QMat *a) {
    switch (weight_rp_base(a->type)) {
    case WT_F32: return 1;
    case WT_Q8: case WT_Q4: case WT_Q2: case WT_IQ4NL: case WT_KF4: case WT_TQ2:
        return a->cols%QBLOCK==0;
    case WT_Q3: case WT_Q2A: return a->cols%256==0;
    default: return 0;
    }
}
static int expert_layout(const Model *m, const Layer *L, int E, ExpertLayout *out) {
    const QMat *g=&L->ex_gate_up, *d=&L->ex_down;
    int D=m->c[C_HIDDEN], I=m->c[C_MOE_INTER];
    uint64_t go, dy;
    if (!L->moe || I<=0 || D<=0 || g->cols!=D || d->cols!=I ||
        g->rows!=(int64_t)E*2*I || d->rows!=(int64_t)E*D ||
        !expert_format(g) || !expert_format(d) ||
        !mapped_extent(m,g,&go) || !mapped_extent(m,d,&dy)) return 0;
    size_t x=(size_t)2*I*g->row_bytes, y=(size_t)D*d->row_bytes;
    /* Bound each individual fill, independent of the number of experts or file format. */
    const size_t cap=(size_t)32*1024*1024;
    if (x>cap || y>cap || ((x+63)&~(size_t)63)>cap-y) return 0;
    size_t at=(x+63)&~(size_t)63;
    *out=(ExpertLayout){*g,*d,at,at+y};
    out->gate.rows=(int64_t)2*I; out->down.rows=D;
    return 1;
}
static int weight_ex_init(Model *m, WeightIO *w, size_t cap, int mode) {
    int N=m->c[C_LAYERS], E=m->c[C_EXPERTS], eligible=0;
    if (!cap || !mode || !E || E<0 || N<=0 || N>MAX_LAYERS || m->ink || m->gpu ||
        (size_t)E>(size_t)INT_MAX/(unsigned)N) return 0;
    size_t ranks=(size_t)N*E, stride=0;
    for (int l=0;l<N;++l) {
        ExpertLayout a;
        if (expert_layout(m,&m->layers[l],E,&a)) {
            size_t s=(a.pair+63)&~(size_t)63;
            if (s>stride) stride=s;
            ++eligible;
        }
    }
    size_t meta=sizeof *w+(size_t)N*sizeof(ExpertLayout)+63;
    if (!stride || cap<=meta || ranks>(cap-meta)/sizeof(ExpertUse)) return 0;
    meta+=ranks*sizeof(ExpertUse);
    if (cap-meta<=stride) return 0;
    /* Reserve one spare pair first. Admission publishes by swapping ready
       backing with this spare, so aborting an admission never damages a hit. */
    size_t n=(cap-meta-stride)/(stride+sizeof(ExpertSlot));
    if (n>ranks) n=ranks;
    if (n>EX_SLOT_CAP) n=EX_SLOT_CAP;
    if (!n) return 0;
    size_t arena=(n+1)*stride+63, total=meta-63+n*sizeof(ExpertSlot)+arena;
    SysMemorySnapshot mem;
    sys_memory_snapshot(&mem);
    if (!(mem.valid&SYS_MEM_HOST_AVAILABLE) || mem.host_available_bytes<total ||
        mem.host_available_bytes-total<UINT64_C(512)*1024*1024) return 0;
    ExpertUse *a=calloc(ranks,sizeof *a);
    ExpertLayout *b=calloc((size_t)N,sizeof *b);
    ExpertSlot *s=calloc(n,sizeof *s);
    uint8_t *u=malloc(arena);   /* do not explicitly initialize the cold payload */
    if (!a || !b || !s || !u) { free(a);free(b);free(s);free(u);return 0; }
    for (size_t i=0;i<ranks;i++) a[i].slot=-1;
    for (int l=0;l<N;l++) expert_layout(m,&m->layers[l],E,&b[l]);
    uint8_t *base=u+((64-((uintptr_t)u&63))&63);
    for (size_t i=0;i<n;i++) { s[i].key=-1; s[i].data=base+i*stride; }
    w->use=a; w->layout=b; w->slots=s; w->arena=u; w->arena_bytes=arena;
    w->spare=base+n*stride; w->stride=stride; w->mode=mode; w->E=E; w->N=N;
    w->nslot=(int)n; w->population=eligible*4; w->owned=total;
    return 1;
}
static void weight_report(const Model *m, const char *where) {
    const WeightIO *w=m->weight_io;
    if (!w) return;
    uint64_t pending=0;
    if (w->arena) for (int i=0;i<w->nslot;i++)
        if (w->slots[i].ready && !w->slots[i].reused)
            pending=rm_add(pending,w->slots[i].payload,NULL);
    if (w->nslot) fprintf(stderr,"CPU_EXPERT %s policy=%s owned=%zu initial_owned=%zu slots=%d gate_down_stride=%zu spare=%zu trained=%d"
            " routed_pairs=%" PRIu64 " hits=%" PRIu64 " misses=%" PRIu64 " used_cache_bytes=%" PRIu64
            " mapped_copy_bytes=%" PRIu64 " canceled_copy_bytes=%" PRIu64 " admissions=%" PRIu64
            " unused_evicted_bytes=%" PRIu64 " not_yet_reused_bytes=%" PRIu64
            " stalls_s=%.6f backoffs=%" PRIu64 " physical_reads=unknown\n",where,
            w->mode==4 ? "reuse" : w->mode==3 ? "guarded" : w->mode==2 ? "adaptive" : w->mode==1 ? "popular" : "pressure-disabled",
            w->owned,w->initial_owned,w->nslot,w->stride,w->arena?w->stride:0,w->trained,w->routed,w->hits,w->misses,
            w->useful,w->copied,w->ex_wasted,w->promotions,w->ex_unused_evicted,pending,w->ex_stall,w->ex_backoffs);
    if (w->hints)
        fprintf(stderr,"EXPERT_DEMAND %s max_bytes_per_layer=%zu batches=%" PRIu64 " spans=%" PRIu64
                " requested_bytes=%" PRIu64 " busy_skips=%" PRIu64 " resident_skips=%" PRIu64
                " physical_reads=unknown\n",where,w->hint_limit,w->hint_batches,w->hint_spans,
                w->hint_bytes,w->hint_busy,w->hint_resident);
    if (w->mode>=3 || w->guarded_skips)
        fprintf(stderr,"CPU_EXPERT_GUARD %s cold_skips=%" PRIu64 "\n",where,w->guarded_skips);
    if (w->engram) fprintf(stderr,"ENGRAM_COALESCE %s raw=%s windows=%" PRIu64 " row_hits=%" PRIu64
            " mapped_fallback_rows=%" PRIu64 " raw_read_requests=%" PRIu64 " file_bytes=%" PRIu64
            " useful_unique_bytes=%" PRIu64 " wasted_bytes=%" PRIu64 " stalls_s=%.6f backoffs=%" PRIu64
            " borrowed_staging=%d\n",where,w->raw_ok ? (m->raw.direct?"direct":"buffered") : "unavailable",
            w->eng_windows,w->eng_rows,w->eng_misses,w->eng_reads,w->eng_bytes,w->eng_useful,w->eng_wasted,
            w->eng_stall,w->eng_backoffs,m->iobuf?ENG_STAGING:0);
}
static void weight_io_init(Model *m,double preload_budget_gb) {
    unsigned mib=weight_env_uint("VKLLM_CPU_EXPERT_MIB",1024);
    int eng=weight_env_uint("VKLLM_ENGRAM_COALESCE",1)!=0 && m->ple.table.data!=NULL;
    unsigned hint_mib=weight_env_uint("VKLLM_EXPERT_DEMAND_MIB",16);
    if (m->gpu || m->ink || m->c[C_EXPERTS]<=0 || m->ss || m->qssd || m->qsp) hint_mib=0;
    if (!mib && !eng && !hint_mib) return;
    const char *policy=getenv("VKLLM_CPU_EXPERT_POLICY");
    int mode=!policy || !strcmp(policy,"popular")?1:!strcmp(policy,"adaptive")?2:
             !strcmp(policy,"guarded")?3:!strcmp(policy,"reuse")?4:0;
    WeightIO *w=calloc(1,sizeof *w);
    if (!w) { fputs("weight_io: allocation refused; using canonical mapping\n",stderr);return; }
    w->engram=eng; w->owned=sizeof *w;
    w->raw_ok=eng && m->iobuf && m->engram_direct && raw_matches_map(&m->raw,&m->mf);
    size_t bytes=(size_t)mib*1024*1024;
    if (preload_budget_gb>0 && preload_budget_gb<(double)bytes/1e9)
        bytes=(size_t)(preload_budget_gb*1e9);
    if (mib && !weight_ex_init(m,w,bytes,mode))
        fputs("CPU_EXPERT: insufficient budget/headroom or unsupported route; using canonical mapping\n",stderr);
    if (hint_mib) {
        size_t bytes_owned=0;
        w->hints=mapped_hints_open(&bytes_owned);
        if (w->hints) {
            w->hint_limit=(size_t)hint_mib*1024*1024;
            w->owned+=bytes_owned;
        } else fputs("EXPERT_DEMAND inactive: advisory worker unavailable\n",stderr);
    }
    if (!w->mode && !eng && !w->hints) { free(w);return; }
    m->weight_io=w;
    w->initial_owned=w->owned;
    rm_count(m,RM_WEIGHT_IO,w->owned);
    weight_report(m,"load");
}
static void weight_io_free(Model *m) {
    WeightIO *w=m->weight_io;
    if (!w) return;
    weight_report(m,"close");
    mapped_hints_close(w->hints);
    free(w->arena);free(w->slots);free(w->layout);free(w->use);free(w);
}
static void weight_io_boundary(Model *m) {
    WeightIO *w=m->weight_io;
    if (!w || (!w->mode && !w->raw_ok && !w->hints)) return;
    int p=sys_memory_pressure_sample(&w->pressure,now_sec());
    if (p==SYS_PRESSURE_LOW) w->eng_suspended=1;
    if (p==SYS_PRESSURE_NORMAL) w->eng_suspended=0;
    if (!w->mode || p!=SYS_PRESSURE_LOW) return;
    /* Only at serialized boundaries; no projection worker can hold a slot. */
    for (int i=0;i<w->nslot;i++)
        if (w->slots[i].ready && !w->slots[i].reused)
            w->ex_unused_evicted=rm_add(w->ex_unused_evicted,w->slots[i].payload,NULL);
    free(w->arena);w->arena=w->spare=NULL;w->mode=0;
    w->owned-=w->arena_bytes;
    rm_store(m)->load[RM_WEIGHT_IO]-=w->arena_bytes;
    weight_report(m,"pressure-release");
}
static int expert_layer_id(const Model *m, const Layer *L) {
    uintptr_t b=(uintptr_t)m->layers, a=(uintptr_t)L;
    if (a<b || (a-b)%sizeof *L || (a-b)/sizeof *L>=(unsigned)m->c[C_LAYERS]) return -1;
    return (int)((a-b)/sizeof *L);
}
/* Filter draft/MTP layers even when they run on the same Model object. */
static ProjectionCoverage *local_target(const Model *m, const Layer *layer) {
    ProjectionCoverage *c = active_projection_coverage();
    return c && c->local && profile->target == m && profile->phase <= MP_VERIFY &&
           expert_layer_id(m,layer) >= 0 ? c : NULL;
}
static unsigned expert_heat(const WeightIO *w, const ExpertUse *x) {
    uint64_t decay=(w->tick-x->seen)/(unsigned)(w->N*4);
    return decay>15 ? 0 : x->heat>>(unsigned)decay;
}
static void expert_seed(WeightIO *w) {
    /* One metadata pass, bounded top-list inserts; equal popularity keeps
       canonical layer/expert order. No unrequested tensor bytes are touched. */
    int keys[EX_SLOT_CAP], count=0;
    unsigned heat[EX_SLOT_CAP];
    int n=w->N*w->E;
    for (int k=0;k<n;k++) {
        unsigned a=expert_heat(w,&w->use[k]);
        if (!a || (count==w->nslot && a<=heat[count-1])) continue;
        int i=count<w->nslot?count++:count-1;
        while (i>0 && heat[i-1]<a) {
            keys[i]=keys[i-1];heat[i]=heat[i-1];--i;
        }
        keys[i]=k;heat[i]=a;
    }
    for (int i=0;i<count;i++) {
        w->use[keys[i]].slot=i;w->slots[i].key=keys[i];
    }
}
static size_t expert_copy(Model *m, const ExpertLayout *p, int e, uint8_t *dst) {
    size_t copied=0, a=(size_t)p->gate.rows*p->gate.row_bytes;
    size_t b=(size_t)p->down.rows*p->down.row_bytes;
    const uint8_t *src[2]={p->gate.data+(size_t)e*a,p->down.data+(size_t)e*b};
    size_t n[2]={a,b}, at[2]={0,p->down_at};
    for (int i=0;i<2;i++) for (size_t k=0;k<n[i];) {
        if (weight_cancelled(m)) return copied;
        size_t d=n[i]-k;
        if (d>256*1024) d=256*1024;
        memcpy(dst+at[i]+k,src[i]+k,d);k+=d;copied+=d;
    }
    return copied;
}
static int expert_ready(const WeightIO *w,int l,int e) {
    int i=w->use[l*w->E+e].slot;
    return i>=0 && w->slots[i].ready ? i : -1;
}
/* A mapped weight can be hot in the OS cache even when it has no copied
   slot. Inspect only the explicit cache, without touching mapped payloads. */
static int expert_profile_residency(void *ctx, int l, int e) {
    const Model *m = ctx;
    const WeightIO *w = m->weight_io;
    if (!w || !w->mode || m->ss_on || !w->use || !w->slots || !w->layout ||
        l < 0 || l >= w->N || e < 0 || e >= w->E || !w->layout[l].pair) return -1;
    int key = l * w->E + e, slot = w->use[key].slot;
    if (slot < 0) return 0;
    if (slot >= w->nslot || w->slots[slot].key != key) return -1;
    return w->slots[slot].ready != 0;
}
/* Routing has already fixed the experts. Their down projections will be
   needed after gate/up, SwiGLU and quantization. The worker sees only stable
   mapped payloads, never evictable cache slots or the live routing arrays. */
static void expert_hint_down(Model *m,const Layer *L,int E) {
    WeightIO *w=m->weight_io;
    if (!w || !w->hints || w->eng_suspended || m->ss_on || weight_cancelled(m)) return;
    int l=expert_layer_id(m,L);
    ExpertLayout local;
    if (l<0 || E<=0) return;
    const ExpertLayout *layout;
    if (w->mode) {
        if (E!=w->E || l>=w->N || !w->layout[l].pair) return;
        layout=&w->layout[l];
    } else {
        if (!expert_layout(m,L,E,&local)) return;
        layout=&local;
    }
    size_t span=(size_t)layout->down.rows*layout->down.row_bytes;
    if (!span || span>w->hint_limit) return;
    MappedSpan req[MAPPED_HINT_MAX];
    int count=0;
    for (int e=0;e<E && count<MAPPED_HINT_MAX && (size_t)count<w->hint_limit/span;++e) {
        if (!m->ex_count[e]) continue;
        if (w->mode && expert_ready(w,l,e)>=0) { ++w->hint_resident; continue; }
        req[count++]=(MappedSpan){layout->down.data+(size_t)e*span,span};
    }
    if (!count) return;
    if (!mapped_hints_try(w->hints,req,count)) { ++w->hint_busy; return; }
    ++w->hint_batches;
    w->hint_spans=rm_add(w->hint_spans,(unsigned)count,NULL);
    w->hint_bytes=rm_add(w->hint_bytes,span*(size_t)count,NULL);
}

static void expert_prepare(Model *m,const Layer *L) {
    WeightIO *w=m->weight_io;
    if (!w || !w->mode || m->ss_on) return;
    int l=expert_layer_id(m,L);
    if (l<0 || !w->layout[l].pair) return;
    ProjectionCoverage *trace = profile ? local_target(m,L) : NULL;
    LocalPhase before = {0};
    if (trace) {
        before.hits=w->hits; before.misses=w->misses; before.admissions=w->promotions;
        before.copied=w->copied; before.used=w->useful; before.stall_s=w->ex_stall;
        before.evicted=w->ex_unused_evicted; before.aborted=w->ex_wasted;
    }
    if (w->tick<UINT64_MAX) ++w->tick;
    int efill=-1; unsigned hot=0;
    ExpertUse *own=w->use+l*w->E;
    for (int e=0;e<w->E;e++) if (m->ex_count[e]>0) {
        /* Reuse policy counts independent visits, not the number of tokens
           sent to an expert in one prefill or verification batch. */
        unsigned h=expert_heat(w,&own[e]), a=w->mode==4 ? 1u : (unsigned)m->ex_count[e];
        own[e].heat=h>=65535 || a>=65535-h ? 65535 : h+a;
        own[e].seen=w->tick;
    }
    if (!w->trained && ++w->train_visits>=w->population) { expert_seed(w);w->trained=1; }
    if (w->trained) for (int e=0;e<w->E;e++) {
        if (!m->ex_count[e] || expert_ready(w,l,e)>=0) continue;
        /* A large prompt batch can inflate heat on a single visit. Require
           prior decayed demand before copying, even for a seeded slot. */
        if ((w->mode==3 && own[e].heat <= (unsigned)m->ex_count[e]) ||
            (w->mode==4 && own[e].heat < 3)) {
            ++w->guarded_skips;
            continue;
        }
        if ((own[e].slot>=0 || (w->mode>=2 && own[e].heat>=2)) && own[e].heat>hot) {
            efill=e;hot=own[e].heat;
        }
    }
    /* Both projections have already joined. Count only prior-ready hits;
       the admission below cannot help the current request's expert math. */
    for (int e=0;e<w->E;e++) if (m->ex_count[e]>0) {
        ++w->routed;
        int slot=expert_ready(w,l,e);
        if (slot<0) ++w->misses;
        else {
            const ExpertLayout *p=&w->layout[l];
            w->slots[slot].reused=1;
            ++w->hits;
            w->useful=rm_add(w->useful,(size_t)p->gate.rows*p->gate.row_bytes+(size_t)p->down.rows*p->down.row_bytes,NULL);
        }
    }
    if (efill>=0 && !weight_cancelled(m)) {
        double start=now_sec();
        int slot=own[efill].slot;
        if (slot<0 && w->mode>=2) {
            /* Guarded replacement must beat the incumbent by at least two
               heat units. Empty slots remain immediately available. */
            unsigned least=w->mode>=3 ? hot-1 : hot;
            for (int s=w->nslot/2;s<w->nslot;s++) {
                int key=w->slots[s].key;
                if (key<0) { slot=s;break; }
                if (key/w->E==l && m->ex_count[key%w->E]) continue;
                unsigned h=expert_heat(w,&w->use[key]);
                if (h<least) { slot=s;least=h; }
            }
        }
        if (slot>=0 && start>=w->ex_until) {
            const ExpertLayout *p=&w->layout[l];
            ExpertSlot *s=&w->slots[slot];
            size_t copied=expert_copy(m,p,efill,w->spare);
            size_t wanted=(size_t)p->gate.rows*p->gate.row_bytes+(size_t)p->down.rows*p->down.row_bytes;
            w->copied=rm_add(w->copied,copied,NULL);
            if (copied==wanted && !weight_cancelled(m)) {
                if (s->key>=0) w->use[s->key].slot=-1;
                if (s->ready && !s->reused)
                    w->ex_unused_evicted=rm_add(w->ex_unused_evicted,s->payload,NULL);
                uint8_t *old=s->data;s->data=w->spare;w->spare=old;
                s->key=l*w->E+efill;s->ready=1;s->reused=0;s->payload=copied;
                own[efill].slot=slot;
                ++w->promotions;
            } else w->ex_wasted=rm_add(w->ex_wasted,copied,NULL);
            double end=now_sec(), elapsed=end-start;
            if (elapsed>=0) {
                w->ex_stall+=elapsed;
                if (elapsed>0.008) { w->ex_until=end+2.0;++w->ex_backoffs; }
            }
        }
    }
    if (trace) {
        LocalPhase *v = &trace->work[profile->phase];
        v->hits+=w->hits-before.hits; v->misses+=w->misses-before.misses;
        v->admissions+=w->promotions-before.admissions;
        v->copied+=w->copied-before.copied; v->used+=w->useful-before.used;
        v->evicted+=w->ex_unused_evicted-before.evicted; v->aborted+=w->ex_wasted-before.aborted;
        v->stall_s+=w->ex_stall-before.stall_s;
    }
    if (w->tick%(unsigned)(w->N*128)==0) weight_report(m,"sample");
}
static QMat expert_rows(Model *m, const Layer *L, int e, int down, int64_t rows) {
    if (L->ex_tier) {
        int64_t tier = L->ex_tier[e];
        if (tier >= 0) return sub_rows(down ? &L->ex_down : &L->ex_gate_up, tier * rows, rows);
        return sub_rows(down ? &L->ex_cold_dn : &L->ex_cold_gu, (-1 - tier) * rows, rows);
    }
    WeightIO *w=m->weight_io;
    if (w && w->mode && !m->ss_on && (unsigned)e<(unsigned)w->E) {
        int l=expert_layer_id(m,L);
        if (l>=0 && w->layout[l].pair) {
            int id=expert_ready(w,l,e);
            if (id>=0) {
                QMat q=down?w->layout[l].down:w->layout[l].gate;
                q.data=w->slots[id].data+(down?w->layout[l].down_at:0);
                return q;
            }
        }
    }
    return sub_rows(down?&L->ex_down:&L->ex_gate_up,(int64_t)e*rows,rows);
}

/* ------------------------------------------------------------------ batched matmul */
typedef struct MMJob {
    QMat W, W0;   /* Task 4.6.3: W = the repacked view when `repack = on`, W0 = the original file-backed matrix (the tails and dot_rows read W0) */
    uint64_t dispatch_first;  /* inline spill for large lists; dense/small jobs use the stack */
    const float *xf; const int8_t *xq; const float *xd; float *out;
    const LutActTable *lut_act;
    const int *lut_tok_ids;   /* Phase L2: optional token indices into active lut_hoist scope (for gathered MoE jobs) */
    LutTensorView lut_view;
    int T, xf_stride, out_stride, dispatch_chunk, lut_route;
} MMJob;
typedef struct {
    MMJob *jobs; int njobs; const uint64_t *first; const int *chunk; uint64_t base;
#if KERNEL_RP4_Q4_PREFILL8
    int prefill8;
#endif
} MMCtx;

#if KERNEL_RP4_Q4_PREFILL8
static int mm_prefill8(const MMJob *j, int avail) {
    return avail && j->W.type == WT_RP_Q4 && j->T >= 8 && j->xq && j->xd;
}
#endif

static int projection_batch(int t) { return t <= 4 ? t - 1 : t <= 16 ? 4 : t <= 64 ? 5 : 6; }
static int projection_route(int type) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (type) {
    case WT_RP_Q4: return PC_RPQ4;
    case WT_RP_KF4: return PC_RPKF4;
    case WT_RP_Q8: return PC_RPQ8;
    case WT_Q4: return PC_Q4;
    case WT_KF4: return PC_KF4;
    case WT_Q8: return PC_Q8;
    case WT_Q3: return PC_Q3;
    case WT_Q2A: return PC_Q2A;
    case WT_IQ4NL: return PC_IQ4;
    }
#else
    (void)type; /* portable dot_rows4 delegates to four single-row calls */
#endif
    return PC_ROW4_FALLBACK;
}
/* Once per scheduled job, before workers start. Chunk size/start are always
   four-aligned: floor(rows/4) cells take dot_rows4, then the original tails.
   This predicts exact dispatched CPU work, not wall time, residency or
   retired work; independently bypassed GPU/vision/head kernels are absent. */
static void mp_projection_job(ProjectionCoverage *p, const MMJob *j, int origin, int exact_nt1) {
    int ph = profile->phase, b = projection_batch(j->T);
    uint64_t nr = (uint64_t)j->W.rows, full = nr & ~(uint64_t)3, tail = nr & 3;
    int t = j->T, route = projection_route(j->W.type);
    uint64_t *cells = p->rows[ph][origin][b][route];
    uint64_t *rows = p->rows[ph][origin][b][PC_TAIL];
    if (exact_nt1) {
        coverage_add(&cells[0], full > UINT64_MAX/(unsigned)t ? UINT64_MAX : full*(unsigned)t);
        coverage_add(&rows[0], tail*(unsigned)t);
        return;
    }
#if KERNEL_RP4_Q4_PREFILL8
    if (full && mm_prefill8(j, kernels_rp4_q4_prefill8_available())) {
        unsigned n8 = (unsigned)(t / 8);
        coverage_add(&cells[4], full > UINT64_MAX / n8 ? UINT64_MAX : full * n8);
        t %= 8;
    }
#endif
    /* Saturate pathological counts before multiplication. */
    unsigned n4 = (unsigned)(t / 4);
    coverage_add(&cells[3], n4 && full > UINT64_MAX / n4 ? UINT64_MAX : full * n4);
    if (t % 4) coverage_add(&cells[t % 4 - 1], full);
    coverage_add(&rows[3], tail * (unsigned)(j->T / 4));
    if (j->T % 4) coverage_add(&rows[j->T % 4 - 1], tail);
}


/* Compile separate callbacks, so disabled pilots do not put a dynamic
   token width or mode check into the ordinary hot dot-product loop. */
#if defined(_MSC_VER)
#define MM_INLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define MM_INLINE static inline __attribute__((always_inline))
#else
#define MM_INLINE static inline
#endif
MM_INLINE void mm_task_impl(void *vctx, int task, int thread, int exact_nt1) {
    (void)thread;
    MMCtx *c = (MMCtx *)vctx;
    int lo = 0, hi = c->njobs - 1;
    uint64_t ticket = c->base + (unsigned)task;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if ((c->first ? c->first[mid] : c->jobs[mid].dispatch_first) <= ticket) lo = mid; else hi = mid - 1;
    }
    const MMJob *j = &c->jobs[lo];
    int ch = c->chunk ? c->chunk[lo] : j->dispatch_chunk;
    int64_t r0 = (int64_t)((ticket - (c->first ? c->first[lo] : j->dispatch_first)) * (unsigned)ch);
    int64_t r1 = j->W.rows - r0 < ch ? j->W.rows : r0 + ch;
    int cols = j->W.cols, nb = cols / QBLOCK;
    if (!exact_nt1 && j->lut_route > 0) {
        LutActTable cb_meta = {.nt = j->T};
        lut_dot_rows_compiled_cpu(&j->W0, j->lut_view.data ? &j->lut_view : NULL, r0, (int)(r1 - r0),
                                  j->xq, j->xd, cols, j->lut_act ? j->lut_act : &cb_meta,
                                  j->out, j->out_stride);
        return;
    }
    if (j->W0.type == WT_EXL3) {
        int k2 = exl3_k2_from_row_bytes(j->W0.row_bytes, cols);
        if (k2 <= 0 || !j->xf) return;
        float *xh = (float *)malloc((size_t)j->T * (size_t)cols * sizeof(float));
        if (!xh) return;
        for (int t = 0; t < j->T; t++) {
            const float *xt = j->xf + (size_t)t * (size_t)j->xf_stride;
            float *dst = xh + (size_t)t * (size_t)cols;
            if (j->W0.aux_f16) for (int ci = 0; ci < cols; ci++) dst[ci] = xt[ci] * exl3_f16_to_f32(j->W0.aux_f16[ci]);
            else memcpy(dst, xt, (size_t)cols * sizeof(float));
            for (int ci = 0; ci < cols; ci += 128) exl3_fwht128(dst + ci);
        }
        size_t strip_bytes = 128u * j->W0.row_bytes;
        int64_t out_limit = (j->out_stride > 0 && j->out_stride < j->W.rows) ? j->out_stride : j->W.rows;
        for (int64_t r = r0; r < r1 && r < out_limit; r += 128) {
            const uint8_t *strip = j->W0.data + (size_t)(r / 128) * strip_bytes;
            if (r + 128 <= out_limit) {
                exl3_strip_gemv_xh(strip, cols, k2, j->T, xh, cols, j->out + r, j->out_stride);
            } else {
                float tmp_y[128];
                int keep = (int)(out_limit - r);
                for (int t = 0; t < j->T; t++) {
                    exl3_strip_gemv_xh(strip, cols, k2, 1, xh + (size_t)t * (size_t)cols, cols, tmp_y, 128);
                    memcpy(j->out + (size_t)t * (size_t)j->out_stride + r, tmp_y, (size_t)keep * sizeof(float));
                }
            }
        }
        free(xh);
        return;
    }
    if (!j->xq && j->W0.type != WT_F32 && j->W0.type != WT_GG_Q4_K && j->W0.type != WT_GG_Q6_K && j->W0.type != WT_MXFP4) return;
    float res[4];
    size_t rb = j->W.row_bytes;
#if KERNEL_RP4_Q4_PREFILL8
    int t8 = !exact_nt1 && mm_prefill8(j, c->prefill8) ? j->T & ~7 : 0;
#endif
    for (int64_t r = r0; r < r1;) {
        if (r1 - r >= 4) {   /* four contiguous rows at once: one xq load per (block, token) serves all four */
            if (r + PREFETCH_ROWS < r1) prefetch_lines((const char *)j->W.data + (size_t)(r + PREFETCH_ROWS) * rb, 4 * rb);
            int t0 = 0;
#if KERNEL_RP4_Q4_PREFILL8
            for (; t0 < t8; t0 += 8) {
                float res32[32];
                dot_rows4_q4_prefill8(&j->W, r, j->xq + (size_t)t0 * cols,
                                      j->xd + (size_t)t0 * XD_ROW(nb), res32);
                for (int t = 0; t < 8; t++)
                    for (int i = 0; i < 4; i++)
                        j->out[(size_t)(t0 + t) * j->out_stride + r + i] = res32[8 * i + t];
            }
#endif
            int width = exact_nt1 ? 1 : 4;
            for (; t0 < j->T; t0 += width) {
                int nt = j->T - t0 < width ? j->T - t0 : width;
                float res16[16];   /* res16[i * nt + t] = dot(row r+i, x_t) */
                /* A single token already has destination order. For wider
                   batches retain the row-to-token transpose below. */
                float *dst=res16;
#ifndef VKLLM_DECODE_SCRATCH
                if (j->T==1 && !exact_nt1) dst=j->out+r;
#endif
                dot_rows4(&j->W, r, nt, j->xf ? j->xf + (size_t)t0 * j->xf_stride : NULL, j->xf_stride,
                          j->xq ? j->xq + (size_t)t0 * cols : NULL, j->xd ? j->xd + t0 * XD_ROW(nb) : NULL, cols, dst);
                if (dst!=res16) continue;
                for (int t = 0; t < nt; t++)
                    for (int i = 0; i < 4; i++)
                        j->out[(size_t)(t0 + t) * j->out_stride + r + i] = res16[i * nt + t];
            }
            r += 4;
        } else {   /* tail rows: the plain per-row path, exactly as before (repack = on: from the original matrix, W0) */
            if (r + PREFETCH_ROWS < r1) prefetch_lines((const char *)j->W0.data + (size_t)(r + PREFETCH_ROWS) * j->W0.row_bytes, j->W0.row_bytes);
            int width = exact_nt1 ? 1 : 4;
            for (int t0 = 0; t0 < j->T; t0 += width) {
                int nt = j->T - t0 < width ? j->T - t0 : width;
                dot_rows(&j->W0, r, nt, j->xf ? j->xf + (size_t)t0 * j->xf_stride : NULL, j->xf_stride,
                         j->xq ? j->xq + (size_t)t0 * cols : NULL, j->xd ? j->xd + t0 * XD_ROW(nb) : NULL, cols, res);
                for (int i = 0; i < nt; i++) j->out[(size_t)(t0 + i) * j->out_stride + r] = res[i];
            }
            r += 1;
        }
    }
}
#undef MM_INLINE
static void mm_task(void *vctx, int task, int thread) { mm_task_impl(vctx,task,thread,0); }
static void mm_task_exact(void *vctx, int task, int thread) { mm_task_impl(vctx,task,thread,1); }

/* Every pool callback completes before return. GPU commands never retain these
   host descriptors. The existing single-owner model/engine lock also protects
   routed scratch; nested MTP starts only after target layers have joined. */
static void mm_dispatch(MMJob *jobs, int n, const uint64_t *first, const int *chunk, uint64_t total, int exact_nt1) {
    MMCtx c = {.jobs = jobs, .njobs = n, .first = first, .chunk = chunk, .base = 0};
#if KERNEL_RP4_Q4_PREFILL8
    c.prefill8 = kernels_rp4_q4_prefill8_available();
#endif
    while (total) {
        int part = total > INT_MAX ? INT_MAX : (int)total;
        pool_run(exact_nt1 ? mm_task_exact : mm_task, &c, part);
        total -= (unsigned)part;
        c.base += (unsigned)part;
    }
}

enum { LUT_JOB_WIN = 36, LUT_HOIST_MAX_T = 8 };
#define LUT_BATCH_MAX_TABS LUT_JOB_WIN
typedef struct {
    LutActTable tabs[LUT_BATCH_MAX_TABS];
    const float *key_xf[LUT_BATCH_MAX_TABS];
    int key_stride[LUT_BATCH_MAX_TABS];
    int key_cols[LUT_BATCH_MAX_TABS];
    int key_nt[LUT_BATCH_MAX_TABS];
    int key_kind[LUT_BATCH_MAX_TABS];
    void *heap[LUT_BATCH_MAX_TABS];
    int n_tabs;
} MMLutState;

/* Direct GGUF K blocks multiply the original activation. A shared group
   still needs packing if any one of its matrices consumes Q8 inputs. */
static int needs_packed_input(const QMat *w) {
    int bt = weight_rp_base(w->type);
    return bt != WT_F32 && bt != WT_GG_Q4_K && bt != WT_GG_Q6_K;
}

static inline int lut_is_sensitive(const Model *m) {
    return m && (rm_view(m)->lut_sensitive || (m->gemma && m->lut_prec == LUT_PREC_FP32));
}
static inline void lut_sensitive_begin(Model *m) {
    if (m) rm_store(m)->lut_sensitive = 1;
}
static inline void lut_sensitive_end(Model *m) {
    if (m) rm_store(m)->lut_sensitive = 0;
}

static inline int model_lut_cpu_route(const Model *m, int wire_type, int64_t rows, int cols, int nt, int sens) {
    if (!m || m->lut_mode == LUT_MODE_OFF) return 0;
    int64_t r = rows > 0 ? rows : 256;
    int reuse = rm_view(m)->lut_hoist_active ? 4096 : (int)(r > 65536 ? 65536 : r);
    return lut_plan_should_use_cpu(&rm_view(m)->lut_plan, wire_type, r, cols, nt, reuse, sens);
}

static int mm_needs_q8_input(const Model *m, const QMat *w, int T, int exact_nt1, int sensitive) {
    if (!w || !w->data || !needs_packed_input(w)) return 0;
#ifdef VKLLM_METAL
    if (m && m->apple) return 1;
#endif
    if (m && !exact_nt1 && m->lut_mode != LUT_MODE_OFF && rm_view(m)->lut_scratch &&
        model_lut_cpu_route(m, w->type, w->rows, w->cols, T, sensitive) == 1) {
        return 0;
    }
    return 1;
}

static inline int lut_act_kind_for_job(const QMat *W0, const LutTensorView *view) {
    if (!W0 || W0->type != WT_TQ2) return LUT_ACT_BP4;
    if (view && view->data && view->kind == LUT_KIND_TL2) return LUT_ACT_TL2;
    return LUT_ACT_TL1;
}

/* Lexical graph-level hoisting scope (Phase L2): pins one read-only activation vector [xf]
   across back-to-back mm_run calls and MoE expert jobs, lazy-building one L1D-resident
   LutActTable in RM_SCRATCH on first rt==1 use and invalidating immediately at lut_hoist_end. */
static inline void lut_hoist_end(Model *m) {
    if (!m) return;
    ModelStorage *r = rm_store(m);
    r->lut_hoist_active = 0;
    r->lut_hoist_built  = 0;
    r->lut_hoist_kind   = -1;
    r->lut_hoist_xf     = NULL;
}

static inline void lut_hoist_begin(Model *m, const float *xf, int stride, int cols, int nt) {
    if (!m) return;
    lut_hoist_end(m);
    if (m->lut_mode == LUT_MODE_OFF || !xf || cols <= 0 || stride < cols ||
        nt < 1 || nt > LUT_HOIST_MAX_T) return;
    ModelStorage *r = rm_store(m);
    if (!r->lut_scratch || !r->lut_hoist_cap) return;
    size_t need = lut_act_scratch_bytes_ex(cols, nt, m->lut_prec, LUT_ACT_BP4);
    if (!need || need > r->lut_hoist_cap) return;
    r->lut_hoist_xf     = xf;
    r->lut_hoist_stride = stride;
    r->lut_hoist_cols   = cols;
    r->lut_hoist_nt     = nt;
    r->lut_hoist_kind   = -1;
    r->lut_hoist_built  = 0;
    r->lut_hoist_active = 1;
}

static const LutActTable *lut_hoist_ensure(Model *m, int want_kind) {
    ModelStorage *r = rm_store(m);
    if (!r->lut_hoist_active || !r->lut_scratch) return NULL;
    if (!r->lut_hoist_built) {
        size_t need = lut_act_scratch_bytes_ex(r->lut_hoist_cols, r->lut_hoist_nt, m->lut_prec, want_kind);
        if (!need || need > r->lut_hoist_cap) return NULL;
        if (lut_act_init_ex(&r->lut_hoist_tab, r->lut_scratch, r->lut_hoist_cap,
                            r->lut_hoist_cols, r->lut_hoist_nt, m->lut_prec, want_kind) != 0) {
            return NULL;
        }
        lut_act_build_cpu_ex(r->lut_hoist_xf, r->lut_hoist_stride, r->lut_hoist_cols,
                             r->lut_hoist_nt, m->lut_prec, want_kind, &r->lut_hoist_tab);
        r->lut_hoist_kind  = want_kind;
        r->lut_hoist_built = 1;
    } else if (r->lut_hoist_kind != want_kind) {
        return NULL;
    }
    return &r->lut_hoist_tab;
}

static void mm_lut_prepare(Model *m, MMJob *packed, int n, MMLutState *st,
                           uint8_t *arena_buf, size_t arena_cap) {
    ModelStorage *r = rm_store(m);
    int sens = lut_is_sensitive(m);
    st->n_tabs = 0;
    size_t arena_off = arena_buf ? ((32u - ((uintptr_t)arena_buf & 31u)) & 31u) : 0u;
    for (int k = 0; k < n; k++) {
        packed[k].lut_act = NULL;
        packed[k].lut_route = 0;
        memset(&packed[k].lut_view, 0, sizeof(packed[k].lut_view));
        int cols = packed[k].W0.cols;
        int nt = packed[k].T;
        if (nt < 1 || nt > LUT_MAX_KERNEL_T) continue;
        int rt = model_lut_cpu_route(m, packed[k].W0.type, packed[k].W0.rows, cols, nt, sens);
        if (rt == 2) {
            if (packed[k].xq && packed[k].xd) {
                packed[k].lut_route = 2;
                packed[k].lut_act = NULL;
            }
            continue;
        }
        if (rt != 1) continue;
        if (!packed[k].xf && !(r->lut_hoist_active && packed[k].lut_tok_ids)) continue;

        if (r->lut_cache.active && !model_is_gguf(m) && m->mf.base && packed[k].W0.data) {
            uintptr_t base = (uintptr_t)m->mf.base;
            uintptr_t ptr  = (uintptr_t)packed[k].W0.data;
            if (ptr >= base && (uint64_t)(ptr - base) < m->mf.size) {
                (void)lut_cache_lookup(&r->lut_cache,
                                       (uint64_t)(ptr - base), packed[k].W0.rows,
                                       cols, (uint32_t)packed[k].W0.type, &packed[k].lut_view);
            }
        }

        int want_kind = lut_act_kind_for_job(&packed[k].W0, &packed[k].lut_view);

        /* 1. Check graph-level hoisted scope first (0 rebuilds; 0 arena bytes for full/slice hits). */
        if (r->lut_hoist_active && cols == r->lut_hoist_cols) {
            if (!packed[k].lut_tok_ids &&
                packed[k].xf == r->lut_hoist_xf &&
                (nt == 1 || packed[k].xf_stride == r->lut_hoist_stride) &&
                nt == r->lut_hoist_nt) {
                const LutActTable *ht = lut_hoist_ensure(m, want_kind);
                if (ht) {
                    packed[k].lut_route = 1;
                    packed[k].lut_act = ht;
                    continue;
                }
            }
            if (!packed[k].lut_tok_ids && packed[k].xf &&
                (nt == 1 || packed[k].xf_stride == r->lut_hoist_stride) &&
                packed[k].xf >= r->lut_hoist_xf) {
                ptrdiff_t df = packed[k].xf - r->lut_hoist_xf;
                if (df >= 0 && (df % r->lut_hoist_stride) == 0) {
                    int t0 = (int)(df / r->lut_hoist_stride);
                    if (t0 >= 0 && t0 + nt <= r->lut_hoist_nt) {
                        /* Deduplicate identical slices within this batch. */
                        int found = -1;
                        for (int t = 0; t < st->n_tabs; t++) {
                            if (st->key_xf[t] == packed[k].xf &&
                                st->key_cols[t] == cols &&
                                st->key_nt[t] == nt &&
                                st->key_kind[t] == want_kind &&
                                (nt == 1 || st->key_stride[t] == packed[k].xf_stride)) {
                                found = t;
                                break;
                            }
                        }
                        if (found >= 0) {
                            packed[k].lut_route = 1;
                            packed[k].lut_act = &st->tabs[found];
                            continue;
                        }
                        if (st->n_tabs < LUT_BATCH_MAX_TABS) {
                            const LutActTable *ht = lut_hoist_ensure(m, want_kind);
                            if (ht) {
                                int idx = st->n_tabs++;
                                st->tabs[idx]       = lut_act_slice(ht, t0, nt);
                                st->key_xf[idx]     = packed[k].xf;
                                st->key_stride[idx] = packed[k].xf_stride;
                                st->key_cols[idx]   = cols;
                                st->key_nt[idx]     = nt;
                                st->key_kind[idx]   = want_kind;
                                st->heap[idx]       = NULL;
                                packed[k].lut_route = 1;
                                packed[k].lut_act   = &st->tabs[idx];
                                continue;
                            }
                        }
                    }
                }
            }
            if (packed[k].lut_tok_ids && st->n_tabs < LUT_BATCH_MAX_TABS) {
                const LutActTable *ht = lut_hoist_ensure(m, want_kind);
                size_t need = lut_act_scratch_bytes_ex(cols, nt, m->lut_prec, want_kind);
                if (ht && need) {
                    void *mem = NULL, *hmem = NULL;
                    if (arena_buf && arena_off <= arena_cap && need <= arena_cap - arena_off) {
                        mem = arena_buf + arena_off;
                        size_t adv = (need + 31u) & ~(size_t)31u;
                        arena_off = (adv <= arena_cap - arena_off) ? (arena_off + adv) : arena_cap;
                    } else {
                        hmem = malloc(need);
                        mem = hmem;
                    }
                    if (mem) {
                        int idx = st->n_tabs;
                        if (lut_act_gather_rows(&st->tabs[idx], mem, need, ht,
                                                packed[k].lut_tok_ids, nt) == 0) {
                            st->key_xf[idx]     = NULL;
                            st->key_stride[idx] = 0;
                            st->key_cols[idx]   = cols;
                            st->key_nt[idx]     = nt;
                            st->key_kind[idx]   = want_kind;
                            st->heap[idx]       = hmem;
                            st->n_tabs          = idx + 1;
                            packed[k].lut_route = 1;
                            packed[k].lut_act   = &st->tabs[idx];
                            continue;
                        }
                        free(hmem);
                    }
                }
            }
        }

        if (!packed[k].xf) continue;

        /* 2. Batch-local deduplication across projections sharing identical (xf, stride, cols, nt, act_kind). */
        int found = -1;
        if (!packed[k].lut_tok_ids) {
            for (int t = 0; t < st->n_tabs; t++) {
                if (st->key_xf[t] == packed[k].xf &&
                    st->key_stride[t] == packed[k].xf_stride &&
                    st->key_cols[t] == cols &&
                    st->key_nt[t] == nt &&
                    st->key_kind[t] == want_kind) {
                    found = t;
                    break;
                }
            }
        }
        if (found >= 0) {
            packed[k].lut_route = 1;
            packed[k].lut_act = &st->tabs[found];
            continue;
        }
        if (st->n_tabs >= LUT_BATCH_MAX_TABS) continue;
        size_t need = lut_act_scratch_bytes_ex(cols, nt, m->lut_prec, want_kind);
        if (!need) continue;
        int idx = st->n_tabs;
        void *mem = NULL;
        void *hmem = NULL;
        if (arena_buf && arena_off <= arena_cap && need <= arena_cap - arena_off) {
            mem = arena_buf + arena_off;
            size_t adv = (need + 31u) & ~(size_t)31u;
            arena_off = (adv <= arena_cap - arena_off) ? (arena_off + adv) : arena_cap;
        } else {
            hmem = malloc(need);
            if (!hmem) continue;
            mem = hmem;
        }
        if (lut_act_init_ex(&st->tabs[idx], mem, need, cols, nt, m->lut_prec, want_kind) != 0) {
            free(hmem);
            continue;
        }
        lut_act_build_cpu_ex(packed[k].xf, packed[k].xf_stride, cols, nt, m->lut_prec, want_kind, &st->tabs[idx]);
        st->key_xf[idx]     = packed[k].lut_tok_ids ? NULL : packed[k].xf;
        st->key_stride[idx] = packed[k].xf_stride;
        st->key_cols[idx]   = cols;
        st->key_nt[idx]     = nt;
        st->key_kind[idx]   = want_kind;
        st->heap[idx]       = hmem;
        st->n_tabs          = idx + 1;
        packed[k].lut_route = 1;
        packed[k].lut_act   = &st->tabs[idx];
    }
}

static void mm_lut_cleanup(MMJob *packed, int n, MMLutState *st) {
    for (int k = 0; k < n; k++) {
        packed[k].lut_act = NULL;
        packed[k].lut_route = 0;
        packed[k].lut_view.data = NULL;
    }
    for (int t = 0; t < st->n_tabs; t++) {
        free(st->heap[t]);
        st->heap[t] = NULL;
    }
    st->n_tabs = 0;
}

#if defined(_MSC_VER)
#define MM_NOINLINE static __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define MM_NOINLINE static __attribute__((noinline))
#else
#define MM_NOINLINE static
#endif
MM_NOINLINE void mm_dispatch_lut_active(Model *m, MMJob *packed, int n,
                                        const uint64_t *first, const int *chunk, uint64_t total) {
    ModelStorage *r = rm_store(m);
    uint8_t *arena = r->lut_scratch ? (r->lut_scratch + r->lut_hoist_cap) : NULL;
    size_t arena_cap = r->lut_scratch ? r->lut_batch_cap : 0u;
    int sens = lut_is_sensitive(m);

    int need_window = (n > LUT_JOB_WIN);
    if (!need_window) {
        for (int k = 0; k < n; k++) {
            if (packed[k].T > LUT_MAX_KERNEL_T &&
                model_lut_cpu_route(m, packed[k].W0.type, packed[k].W0.rows,
                                    packed[k].W0.cols, packed[k].T, sens) > 0) {
                need_window = 1;
                break;
            }
        }
    }

    if (!need_window) {
        MMLutState st;
        mm_lut_prepare(m, packed, n, &st, arena, arena_cap);
        mm_dispatch(packed, n, first, chunk, total, 0);
        mm_lut_cleanup(packed, n, &st);
        return;
    }

    /* Windowed + chunked path (e.g., T > 4 prefill or MoE batches with n > LUT_JOB_WIN):
       Step through fixed windows of at most LUT_JOB_WIN == LUT_BATCH_MAX_TABS jobs on the
       stack so st.n_tabs can never overflow and no heap allocation is needed.
       Within each window:
       1. Run non-LUT jobs (rt == 0) at full T so prefill8/dot_rows4 stay intact.
       2. Step LUT jobs (rt > 0) in 4-token slices inside the pre-allocated RM_SCRATCH arena. */
    MMJob sub_jobs[LUT_JOB_WIN];
    uint64_t sub_first[LUT_JOB_WIN];
    int sub_chunk[LUT_JOB_WIN];

    for (int j0 = 0; j0 < n; j0 += LUT_JOB_WIN) {
        int wn = n - j0;
        if (wn > LUT_JOB_WIN) wn = LUT_JOB_WIN;

        int n_nonlut = 0, max_lut_t = 0;
        uint64_t tot_nonlut = 0;
        for (int k = 0; k < wn; k++) {
            const MMJob *src_j = &packed[j0 + k];
            int rt = model_lut_cpu_route(m, src_j->W0.type, src_j->W0.rows,
                                         src_j->W0.cols, src_j->T, sens);
            if (rt > 0) {
                if (src_j->T > max_lut_t) max_lut_t = src_j->T;
            } else {
                int ch = chunk ? chunk[j0 + k] : src_j->dispatch_chunk;
                sub_jobs[n_nonlut] = *src_j;
                sub_jobs[n_nonlut].lut_act = NULL;
                sub_jobs[n_nonlut].lut_route = 0;
                sub_chunk[n_nonlut] = ch;
                sub_first[n_nonlut] = tot_nonlut;
                tot_nonlut += 1u + (uint64_t)(src_j->W.rows - 1) / (unsigned)ch;
                n_nonlut++;
            }
        }
        if (n_nonlut > 0) {
            mm_dispatch(sub_jobs, n_nonlut, sub_first, sub_chunk, tot_nonlut, 0);
        }

        for (int t0 = 0; t0 < max_lut_t; t0 += LUT_MAX_KERNEL_T) {
            int ns = 0;
            uint64_t sub_tot = 0;
            for (int k = 0; k < wn; k++) {
                const MMJob *src_j = &packed[j0 + k];
                int rt = model_lut_cpu_route(m, src_j->W0.type, src_j->W0.rows,
                                             src_j->W0.cols, src_j->T, sens);
                if (rt <= 0 || t0 >= src_j->T) continue;
                int sub_t = src_j->T - t0;
                if (sub_t > LUT_MAX_KERNEL_T) sub_t = LUT_MAX_KERNEL_T;
                int ch = chunk ? chunk[j0 + k] : src_j->dispatch_chunk;
                int cols = src_j->W0.cols;
                int nb = cols / QBLOCK;
                MMJob sj = *src_j;
                sj.T = sub_t;
                if (sj.xf) sj.xf += (size_t)t0 * (size_t)sj.xf_stride;
                if (sj.xq) sj.xq += (size_t)t0 * (size_t)cols;
                if (sj.xd) sj.xd += (size_t)t0 * (size_t)XD_ROW(nb);
                sj.out += (size_t)t0 * (size_t)sj.out_stride;
                if (sj.lut_tok_ids) sj.lut_tok_ids += t0;
                sub_jobs[ns]  = sj;
                sub_chunk[ns] = ch;
                sub_first[ns] = sub_tot;
                sub_tot += 1u + (uint64_t)(sj.W.rows - 1) / (unsigned)ch;
                ns++;
            }
            if (ns > 0) {
                MMLutState st;
                mm_lut_prepare(m, sub_jobs, ns, &st, arena, arena_cap);
                mm_dispatch(sub_jobs, ns, sub_first, sub_chunk, sub_tot, 0);
                mm_lut_cleanup(sub_jobs, ns, &st);
            }
        }
    }
}
#undef MM_NOINLINE

static void mm_dispatch_lut(Model *m, MMJob *packed, int n,
                            const uint64_t *first, const int *chunk, uint64_t total, int exact_nt1) {
    if (!m || m->lut_mode == LUT_MODE_OFF || exact_nt1) {
        mm_dispatch(packed, n, first, chunk, total, exact_nt1);
        return;
    }
    mm_dispatch_lut_active(m, packed, n, first, chunk, total);
}
/* nrouted < 0 is an ordinary list; otherwise expert jobs precede shared jobs.
   Keep descriptors in their checked existing model or caller scratch. */
static void mm_run_mode(Model *m, MMJob *jobs, int njobs, int nrouted, int exact_nt1) {
    MP_BEGIN;
    ProjectionCoverage *cov = profile ? active_projection_coverage() : NULL;
    unsigned prof_jobs = 0;
    uint64_t stack_first[64]; int stack_chunk[64];
    uint64_t *first = njobs <= 64 ? stack_first : NULL;
    int *chunk = njobs <= 64 ? stack_chunk : NULL;
    uint64_t total = 0; int n = 0;
    MMJob *packed = jobs;
    int64_t all_rows = 0;
    for (int i = 0; i < njobs; i++) if (jobs[i].T > 0 && jobs[i].W.rows > 0) {
        int64_t rows = jobs[i].W.rows;
        all_rows = INT64_MAX - all_rows < rows ? INT64_MAX : all_rows + rows;
    }
    /* Each task streams a contiguous run of rows (long runs keep the hardware prefetcher
       busy), while leaving ~6 tasks per thread for load balancing. */
    int64_t target = all_rows / ((int64_t)pool_size() * 6);
#ifdef VKLLM_METAL
    unsigned metal_done=0;
    int mixed_q8=0;
    if (m && m->apple && apple_compute_cpu_decode(m->apple))
        for (int i=0;i<njobs;i++) mixed_q8 |= weight_is_q8(jobs[i].W0.type);
#endif
    for (int i = 0; i < njobs; i++) {
#ifdef VKLLM_METAL
        if (m && m->apple && !exact_nt1 &&
            (!m->apple_head_only || (njobs==1 && jobs[i].W0.data==m->lm_head.data))) {
            if (i%APPLE_BATCH_MAX==0) {
                AppleQ8Job group[APPLE_BATCH_MAX];
                int count=njobs-i < APPLE_BATCH_MAX ? njobs-i : APPLE_BATCH_MAX;
                for (int k=0;k<count;k++) {
                    const MMJob *j=&jobs[i+k];
                    /* Keep standalone decode work on the CPU when we cannot
                       share its output. The vocabulary projection is terminal. */
                    int local=j->T==1 && j->W0.data!=m->lm_head.data &&
                              apple_compute_cpu_decode(m->apple);
                    group[k]=(AppleQ8Job){local ? NULL : &j->W0,j->xq,j->xd,j->out,j->T,j->out_stride,j->xf,j->xf_stride};
                }
                metal_done=apple_compute_q8(m->apple,group,count);
            }
            if (metal_done & (1u<<(i%APPLE_BATCH_MAX))) continue;
        }
#endif
        if (jobs[i].T <= 0 || jobs[i].W.rows <= 0) continue;
#ifdef VKLLM_METAL
        /* Verification uses the original singleton arithmetic. No GPU
           writes become visible to a dependent operation until completion. */
        const MMJob *j = &jobs[i];
        if (m && m->apple && !m->apple_head_only && !exact_nt1 &&
            !apple_compute_project(m->apple,mixed_q8,&j->W0,j->T,j->xf,j->xf_stride,
                                   j->xq,j->xd,j->out,j->out_stride)) continue;
#endif
        if (cov) {
            mp_projection_job(cov, &jobs[i], nrouted < 0 ? 0 : i < nrouted ? 1 : 2, exact_nt1);
            ++prof_jobs;
        }
        /* Match singleton row-group boundaries, including the original tail. */
        int64_t ch = exact_nt1 ? target : target / (jobs[i].T > 4 ? 4 : jobs[i].T);
        ch = ch < ROW_CHUNK ? ROW_CHUNK : ch > 1024 ? 1024 : ch;
        ch &= ~(int64_t)3;   /* Task 4.7.1: repacked views hold contiguous 4-row blocks - keep chunk starts 4-row aligned */
        if (m && m->lut_mode != LUT_MODE_OFF && !exact_nt1 && ch >= 16) ch &= ~(int64_t)15;
        if (jobs[i].W0.type == WT_EXL3) ch = ch < 128 ? 128 : (ch & ~(int64_t)127);
        uint64_t tasks = 1 + (uint64_t)(jobs[i].W.rows - 1) / (unsigned)ch;
        if (UINT64_MAX - total < tasks) {
            mm_dispatch_lut(m, packed, n, first, chunk, total, exact_nt1); n = 0; total = 0;
        }
        packed[n] = jobs[i];
        if (first) { chunk[n] = (int)ch; first[n] = total; }
        else { packed[n].dispatch_chunk = (int)ch; packed[n].dispatch_first = total; }
        ++n; total += tasks;
    }
    if (n) mm_dispatch_lut(m, packed, n, first, chunk, total, exact_nt1);
    if (cov && prof_jobs) {
        int group = prof_jobs > 1;
        coverage_add(&cov->lists[profile->phase][group], 1);
        coverage_add(&cov->jobs[profile->phase][group], prof_jobs);
    }
    MP_END(MP_PROJECT);
}
static void mm_run_ex(Model *m, MMJob *jobs, int njobs, int nrouted) { mm_run_mode(m, jobs, njobs, nrouted, 0); }
static void mm_run(Model *m, MMJob *jobs, int njobs) { mm_run_ex(m, jobs, njobs, -1); }
static MMJob job(const QMat *W, int T, const float *xf, int xf_stride, const int8_t *xq, const float *xd,
                 float *out, int out_stride) {
    MMJob j = {0};
    j.W = *W; j.W0 = *W; j.T = T; j.xf = xf; j.xf_stride = xf_stride; j.xq = xq; j.xd = xd;
    j.out = out; j.out_stride = out_stride;
#if defined(__x86_64__) || defined(_M_X64)
    rp_find_slice(W, &j.W);   /* Task 4.6.3: switch the 4-row path to the pre-transposed copy */
#endif
    return j;
}

/* A rejected block always keeps row zero. Store its full FP32 checkpoint,
   then the exact inputs of each subsequent restorable step, per head.
   The last row is never needed: full acceptance keeps the live state. */
enum { REPLAY_DIM = 128, REPLAY_FLOATS = 3 * REPLAY_DIM + 2 };
static size_t undo_elements(const Model *m, int depth) {
    if (depth <= 0) return 0;
    size_t full = (size_t)m->c[C_LIN_DK] * m->c[C_LIN_DV];
    return (size_t)m->c[C_LIN_NV] * (m->df_replay ?
        full + (size_t)(depth - 1) * REPLAY_FLOATS : full * depth);
}
static float *replay_record(const Model *m, Layer *L, int t, int h) {
    size_t nv = m->c[C_LIN_NV];
    return L->S_snap + nv * REPLAY_DIM * REPLAY_DIM + ((size_t)(t - 1) * nv + h) * REPLAY_FLOATS;
}

void model_profile_capacity(ModelProfile *p, const Model *draft) {
    const Model *models[2] = {p->target, draft != p->target ? draft : NULL};
    for (int i = 0; i < 2; ++i) {
        const Model *m = models[i];
        if (!m) continue;
        if (m->moe_jobs) {
            uint64_t routed = ((uint64_t)m->B + 1) * m->c[C_TOPK];
            uint64_t expert = (uint64_t)m->c[C_EXPERTS];
            p->moe_job_capacity += ((routed < expert ? routed : expert) + 2) * sizeof(MMJob);
        }
        for (int l = 0; l < m->c[C_LAYERS]; ++l) if (m->layers[l].S_snap)
            p->cpu_undo_capacity += undo_elements(m, m->spec_cap) * sizeof(float);
    }
}

/* quantize T rows (row stride `stride`) of width cols into q (stride cols) */
typedef struct { const float *x; int stride, cols; int8_t *q; float *d; } QCtx;
static void q_task(void *v, int t, int th) {
    (void)th; QCtx *c = (QCtx *)v;
    quantize_row_q8(c->x + (size_t)t * c->stride, c->q + (size_t)t * c->cols, c->d + t * XD_ROW(c->cols / QBLOCK), c->cols);
}
#if KERNEL_Q8_PACK_GROUP
static void q_group_task(void *v, int t, int th) {
    (void)th; QCtx *c = (QCtx *)v;
    quantize_row_q8_grouped(c->x + (size_t)t * c->stride, c->q + (size_t)t * c->cols,
                            c->d + (size_t)t * XD_ROW(c->cols / QBLOCK), c->cols);
}
#endif
static void quant_rows(const float *x, int T, int cols, int stride, int8_t *q, float *d) {
    MP_BEGIN;
    QCtx c = {x, stride, cols, q, d};
#if KERNEL_Q8_PACK_GROUP
    /* Narrow packing is independent of the existing prompt-only switch. */
    int pack = 0;
#if VKLLM_EXPERIMENT_Q8_PACK_GROUP
    pack = T >= 17 && T <= 64;
#endif
#if VKLLM_EXPERIMENT_Q8_PACK_DECODE
    if (T >= 1 && T <= 4) pack = 1;
#endif
    if (pack && cols >= 256) {
        ProjectionCoverage *cov = profile ? active_projection_coverage() : NULL;
        if (cov) coverage_add(&cov->grouped_pack_rows[profile->phase], (unsigned)T);
        if ((size_t)T * cols < 65536) { for (int t = 0; t < T; t++) q_group_task(&c, t, 0); }
        else pool_run(q_group_task, &c, T);
        MP_END(MP_PACK);
        return;
    }
#endif
    if ((size_t)T * cols < 65536) { for (int t = 0; t < T; t++) q_task(&c, t, 0); }
    else pool_run(q_task, &c, T);
    MP_END(MP_PACK);
}
/* ------------------------------------------------------------------ input skipping
   While writing (1-5 tokens at a time), the inputs of a projection that are close to zero
   barely change its output, so their columns of weights are not read at all ("TEAL"). Per
   token, the `frac` smallest |x| are dropped (a k-th-smallest search, no calibration); the
   weights come from a copy stored column by column, so a dropped input skips one
   contiguous run of memory. With several tokens (checking guesses), a column is read if any
   token needs it. Prompts use the normal path. */
static float kth_smallest(float *a, int n, int k) {   /* k: 0-based; reorders a */
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float x = a[(lo + hi) >> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < x) i++;
            while (a[j] > x) j--;
            if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return a[k];
}
/* the k-th smallest (0-based) of |a[0..n)|, exactly: a count of the values by their top bits
   finds the narrow range that holds it, then only the values in that range are searched.
   tmp: room for n floats */
static float kth_abs(const float *a, int n, int k, float *tmp) {
    uint32_t h[2][2048];   /* two counts (even/odd values), so equal neighbours don't wait for each other */
    memset(h, 0, sizeof h);
    int j = 0;
    for (; j + 2 <= n; j += 2) {
        uint32_t u0, u1;
        memcpy(&u0, a + j, 4); memcpy(&u1, a + j + 1, 4);
        h[0][(u0 & 0x7FFFFFFFu) >> 20]++; h[1][(u1 & 0x7FFFFFFFu) >> 20]++;
    }
    if (j < n) { uint32_t u; memcpy(&u, a + j, 4); h[0][(u & 0x7FFFFFFFu) >> 20]++; }
    uint32_t bin = 0, below = 0;
    while (below + h[0][bin] + h[1][bin] <= (uint32_t)k) { below += h[0][bin] + h[1][bin]; bin++; }
    int m = 0;
    for (j = 0; j < n; j++) {
        uint32_t u;
        memcpy(&u, a + j, 4); u &= 0x7FFFFFFFu;
        memcpy(tmp + m, &u, 4);
        m += (u >> 20) == bin;
    }
    return kth_smallest(tmp, m, k - (int)below);
}
/* The inputs are split into one share per thread; each share's sums (whole columns: long reads
   from RAM) go to its own buffer, and the buffers are added up in order, so the result does not
   depend on which thread did what. */
typedef struct { Model *m; const QMat *W; int n, T, per, nt; float *y; int ys; } SkCtx;
static void skip_task(void *v, int task, int th) {
    (void)th;
    SkCtx *c = (SkCtx *)v;
    Model *m = c->m;
    int i0 = task * c->per, i1 = i0 + c->per < c->n ? i0 + c->per : c->n, cols = c->W->cols;
    float *p = m->sk_part + (size_t)task * m->sk_ps;
    memset(p, 0, sizeof(float) * (size_t)c->T * cols);
    if (i1 > i0) cols_accum(c->W, m->sk_idx + i0, i1 - i0, m->sk_c + i0, m->sk_cs, c->T, p, cols, 0, cols / QBLOCK);
}
static void skip_sum_task(void *v, int task, int th) {
    (void)th;
    SkCtx *c = (SkCtx *)v;
    Model *m = c->m;
    int cols = c->W->cols, per = ((cols + m->nthreads - 1) / m->nthreads + 63) & ~63;
    int o0 = task * per, o1 = o0 + per < cols ? o0 + per : cols;
    if (o1 <= o0) return;
    for (int t = 0; t < c->T; t++) {
        float *y = c->y + (size_t)t * c->ys;
        if (!c->nt) { memset(y + o0, 0, sizeof(float) * (o1 - o0)); continue; }
        memcpy(y + o0, m->sk_part + (size_t)t * cols + o0, sizeof(float) * (o1 - o0));
        for (int h = 1; h < c->nt; h++) axpy_f32(y + o0, 1.0f, m->sk_part + (size_t)h * m->sk_ps + (size_t)t * cols + o0, o1 - o0);
    }
}
/* A projection is skipped from its column copy when writing (a few words at a time) and when at
   least m->skip_min (20%) of its inputs would be left out: below that the column pass costs more than it
   saves, so it is computed the normal way. */
static int skip_on(const Model *m, const QMat *WT, int T, float frac) {
    return m->skip > 0 && WT->data && T <= SPEC_MAX + 1 && frac >= m->skip_min;
}
/* y (T rows, stride ys) = W x, from W's column copy WT, leaving out the inputs of each row
   whose |x| is among the `frac` smallest */
static void skip_mm(Model *m, const QMat *WT, float frac, const float *x, int xs, int T, float *y, int ys) {
    ProjectionCoverage *cov = profile ? active_projection_coverage() : NULL;
    if (cov) coverage_add(&cov->column_calls[profile->phase], 1);
    int I = (int)WT->rows, k = (int)(frac * (float)I), cs = m->sk_cs;
    float thr[SPEC_MAX + 1];
    for (int t = 0; t < T; t++) {
        thr[t] = -1.0f;
        if (k < 1) continue;
        thr[t] = kth_abs(x + (size_t)t * xs, I, k - 1, m->sk_abs);   /* like torch.kthvalue(k): keep |x| > thr */
    }
    int n = 0;   /* the list of inputs kept by at least one row (written without branches) */
    if (T == 1) {
        float th = thr[0];
        for (int j = 0; j < I; j++) { float v = x[j]; m->sk_idx[n] = j; m->sk_c[n] = v; n += fabsf(v) > th; }
    } else
        for (int j = 0; j < I; j++) {
            int any = 0;
            for (int t = 0; t < T; t++) {
                float v = x[(size_t)t * xs + j];
                int keep = fabsf(v) > thr[t];
                m->sk_c[t * cs + n] = keep ? v : 0.0f;
                any |= keep;
            }
            m->sk_idx[n] = j;
            n += any;
        }
    /* one share of the inputs per thread (at least 32 each), then the outputs split to add up */
    int nth = m->nthreads, per = ((n + nth - 1) / nth + 7) & ~7;
    if (per < 32) per = 32;
    SkCtx c = {m, WT, n, T, per, n > 0 ? (n + per - 1) / per : 0, y, ys};
    pool_run(skip_task, &c, c.nt);
    pool_run(skip_sum_task, &c, nth);
}

/* Full-activation projection shared by vision and CPU hyperconnections.
   HC reuses a four-row tile per worker across all prompt and decode calls. */
typedef struct { const QMat *W; const float *X; int T; float *Y; float *work; } FMCtx;
static void fm_task(void *vc, int task, int th) {
    const FMCtx *c = (const FMCtx *)vc;
    int cols = c->W->cols;
    int tile = c->work ? 4 : 16;
    int64_t r0 = (int64_t)task * tile, r1 = r0 + tile < c->W->rows ? r0 + tile : c->W->rows;
    float *w = c->work ? c->work + (size_t)th * tile * cols :
               (float *)malloc(sizeof(float) * (size_t)tile * cols);
    for (int64_t r = r0; r < r1; r++) dequant_row(c->W, r, w + (size_t)(r - r0) * cols);
    int64_t rows = c->W->rows, nr = r1 - r0;
    int t = 0;
    for (; t + 3 <= c->T; t += 3) {
        const float *x = c->X + (size_t)t * cols;
        float *y = c->Y + (size_t)t * rows;
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) dot4x3_f32(w + (size_t)(r - r0) * cols, cols, x, cols, cols, y + r, (int)rows);
        for (; r < r1; r++)
            for (int k = 0; k < 3; k++) y[k * rows + r] = dot_f32(w + (size_t)(r - r0) * cols, x + (size_t)k * cols, cols);
    }
    for (; t < c->T; t++) {
        const float *x = c->X + (size_t)t * cols;
        float *y = c->Y + (size_t)t * rows;
        for (int64_t r = r0; r < r1; r++) y[r] = dot_f32(w + (size_t)(r - r0) * cols, x, cols);
    }
    (void)nr;
    if (!c->work) free(w);
}
void model_matmul(const QMat *W, const float *X, int T, float *Y) {
    FMCtx c = {W, X, T, Y, NULL};
    pool_run(fm_task, &c, (int)((W->rows + 15) / 16));
}
void model_tensor_project(Model *m, const QMat *w, const float *x, int tokens, float *out) {
#ifdef VKLLM_METAL
    /* Preserve full activation precision for vision. Quantized vision
       matrices need the dequantizing reference, not text Q8 activations. */
    if (m && m->apple && (w->type==WT_F32 || w->type==WT_F16) && w->rows<=INT_MAX &&
        !apple_compute_project(m->apple,0,w,tokens,x,w->cols,NULL,NULL,out,(int)w->rows)) return;
#else
    (void)m;
#endif
    model_matmul(w,x,tokens,out);
}
static int hc_precision_pair(const HyperConn *a,int w,int r) {
    const QMat *pair[]={&a->down,&a->up};
    for (int i=0;i<2;i++) {
        const QMat *v=pair[i];
        int bt=weight_rp_base(v->type);
        if (!v->data || v->cols!=(i?r:w) || v->rows!=(i?w:r)) return 0;
        if (bt==WT_F32) continue;
        if (v->cols%QBLOCK || (bt!=WT_Q4 && bt!=WT_Q8 &&
            bt!=WT_IQ4NL && bt!=WT_KF4)) return 0;
    }
    return 1;
}
int model_hc_precision(Model *m,int full) {
    int rank=m->c[C_HC_RANK], n=pool_size();
    if (m->HCn<2 || rank<1 || m->W<1 || n<1 || m->gpu || m->pos || m->hc_measured) return -1;
    if (!hc_precision_pair(&m->final_hc,m->W,rank)) return -1;
    for (int l=0;l<m->c[C_LAYERS];l++)
        if (!hc_precision_pair(&m->layers[l].attn_hc,m->W,rank) ||
            !hc_precision_pair(&m->layers[l].mlp_hc,m->W,rank)) return -1;
    int width=m->W>rank ? m->W : rank;
    if ((size_t)width>SIZE_MAX/sizeof(float)/4/(size_t)n) return -1;
    size_t bytes=full ? (size_t)width*4*n*sizeof(float) : 0;
    if (full && !(m->hc_work=malloc(bytes))) return -1;
    m->hc_measured=1;
    fprintf(stderr,"HC_PRECISION policy=%s device=cpu scratch_bytes=%zu\n",full?"full":"default",bytes);
    return 0;
}
static void hc_project(Model *m,const QMat *a,const float *x,int t,float *out) {
    FMCtx c={a,x,t,out,m->hc_work};
    MP_BEGIN;
    pool_run(fm_task,&c,(int)((a->rows+3)/4));
    MP_END(MP_PROJECT);
}
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
/* y[t][0..n) += b for T rows of stride `stride` (Llama attention_bias / mlp_bias) */
static void bias_rows(float *y, int stride, const float *b, int n, int T) {
    if (!b) return;
    for (int t = 0; t < T; t++) { float *r = y + (size_t)t * stride; for (int i = 0; i < n; i++) r[i] += b[i]; }
}
static inline float siluf(float x) { return x / (1.0f + expf(-x)); }
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/* RoPE on the first `rot` dims (rotate-half layout). With multimodal positions, frequency
   i uses the height (i%3==1) or width (i%3==2) coordinate, interleaved, as in Qwen3.5/Qwen4. */
static void rope3(const Model *m, float *x, const int *p3) {
    int rot = m->c[C_ROT_DIM], half = rot / 2;
    int sh = m->c[C_MROPE_H], sw = m->c[C_MROPE_W];
    for (int i = 0; i < half; i++) {
        int p = p3[0];
        if (i % 3 == 1 && i < 3 * sh) p = p3[1];
        else if (i % 3 == 2 && i < 3 * sw) p = p3[2];
        float f = (float)p * m->inv_freq[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

/* RoPE of one head with this layer's table and size (the model's own for most models; Gemma 4's global layers have another table) */
static void rope_l(const Model *m, const Layer *L, float *x, const int *p3) {
    int half = L->rot / 2, sh = m->c[C_MROPE_H], sw = m->c[C_MROPE_W];
    const float *inv = L->inv ? L->inv : m->inv_freq;
    for (int i = 0; i < half; i++) {
        int p = p3[0];
        if (i % 3 == 1 && i < 3 * sh) p = p3[1];
        else if (i % 3 == 2 && i < 3 * sw) p = p3[2];
        float f = (float)p * inv[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}
/* RMS normalisation without a weight (Gemma 4's value norm); out may be x */
static void rms_plain(float *out, const float *x, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r;
}
static inline float gelu_tanhf(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

/* ------------------------------------------------------------------ residual stream(s)
   Qwen4: the hidden state is 4 parallel streams. Before each block, a small learned
   network decides how to blend the 4 streams into one input; after the block, its output
   is added back into every stream with a learned strength (hyper-connections).
   Qwen3.5: one stream, RMS-normalised before each block, block output added back. */
static void hyper_in(Model *m, const HyperConn *hc, int T, float *X, float *inj) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D, R = m->c[C_HC_RANK];
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++)
            rmsnorm(m->normed + (size_t)t * W + s * D, m->H + (size_t)t * W + s * D, hc->norm + s * D, D, m->eps, 1);
    if (profile) {
        ProjectionCoverage *c = active_projection_coverage();
        if (c && c->mix_active)
            c->mix_active->update_norm_s += now_sec() - c->mix_start;
    }
    MMJob j[2]; int nj = 0;
    int full_down=m->hc_work && hc->down.type!=WT_F32;
    int full_up=m->hc_work && hc->up.type!=WT_F32;
    lut_sensitive_begin(m);
    if ((!full_down && mm_needs_q8_input(m, &hc->down, T, 0, 1)) ||
        (inj && (m->hc_work ? hc->inj.type != WT_F32 : mm_needs_q8_input(m, &hc->inj, T, 0, 1))))
        quant_rows(m->normed, T, W, W, m->qa, m->qad);
    if (full_down) hc_project(m,&hc->down,m->normed,T,m->mid);
    else j[nj++] = job(&hc->down, T, m->normed, W, m->qa, m->qad, m->mid, R);
    if (inj) j[nj++] = job(&hc->inj, T, m->normed, W, m->qa, m->qad, m->injraw, HC);
    if (nj) mm_run(m, j, nj);
    int tap=m->moe_hc && !m->slot0 && hc==&m->layers[0].attn_hc;
    if (tap) {
        moe_stage(m,"hc_norm",T,W,m->normed);
        moe_stage(m,"hc_down",T,R,m->mid);
        moe_stage(m,"hc_injraw",T,HC,m->injraw);
    }
    for (int i = 0; i < T * R; i++) m->mid[i] = siluf(m->mid[i] / (float)HC);
    if (full_up) hc_project(m,&hc->up,m->mid,T,m->upb);
    else {
        if (mm_needs_q8_input(m, &hc->up, T, 0, 1)) quant_rows(m->mid, T, R, R, m->qb, m->qbd);
        j[0] = job(&hc->up, T, m->mid, R, m->qb, m->qbd, m->upb, W);
        mm_run(m, j, 1);
    }
    lut_sensitive_end(m);
    if (m->hc_measured) m->hc_projections+=full_down+full_up;
    if (tap) {
        moe_stage(m,"hc_mid",T,R,m->mid);
        moe_stage(m,"hc_up",T,W,m->upb);
    }
    for (int t = 0; t < T; t++) {
        const float *nr = m->normed + (size_t)t * W, *u = m->upb + (size_t)t * W;
        float *x = X + (size_t)t * D;
        for (int i = 0; i < D; i++) {
            float acc = 0;
            for (int s = 0; s < HC; s++) acc += sigmoidf(u[s * D + i]) * nr[s * D + i];
            x[i] = acc / (float)HC;
        }
        if (inj) for (int s = 0; s < HC; s++) inj[t * HC + s] = 2.0f * sigmoidf(m->injraw[t * HC + s] / (float)HC);
    }
}
static void mix_in(Model *m, const HyperConn *hc, const float *norm, int T) {
    int D = m->c[C_HIDDEN];
    if (m->HCn > 1) { hyper_in(m, hc, T, m->X, m->inj); return; }
    /* Native converters store weight-1 for Llama; GGUF stores the original gamma. */
    int offset_gamma=!model_is_gguf(m);
    for (int t = 0; t < T; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)t * D, norm, D, m->eps, offset_gamma);
}
static void mix_out(Model *m, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D;
    if (HC > 1) {
        for (int t = 0; t < T; t++)
            for (int s = 0; s < HC; s++) axpy_f32(m->H + (size_t)t * W + s * D, m->inj[t * HC + s], m->Y + (size_t)t * D, D);
    } else {
        for (int t = 0; t < T; t++) axpy_f32(m->H + (size_t)t * D, 1.0f, m->Y + (size_t)t * D, D);
    }
}

/* ------------------------------------------------------------------ Engram (PLE)
   A 160-million-row table of n-gram embeddings. For each token we hash the last 2 and 3
   tokens 8 ways each, fetch 16 rows (only ~1 KB), and mix them into the residual streams. */
static int ngram_tok(const Model *m, int p, int shift) {
    int eos = m->c[C_EOS];
    if (shift == 0) return m->hist[p];
    if (p - shift < 0) return eos;
    for (int q = p - shift; q < p; q++) if (m->hist[q] == eos) return eos;
    return m->hist[p - shift];
}
typedef struct { Model *m; int64_t *ids; int allow_raw; } PleCtx;
static int ple_i64(Model *m,const char *name,int64_t *out,size_t n) {
    const VkllmTensor *t=find_tensor(m,name);
    if (!t || t->type!=WT_I64 || t->offset>m->mf.size ||
        t->nbytes>m->mf.size-t->offset || t->nbytes<n*sizeof *out) return -1;
    memcpy(out,m->mf.base+t->offset,n*sizeof *out);
    return 0;
}
static int ple_cancelled(const Model *m) {
    /* Plain decode owns its usual interrupt check; only a cancellable
       prefill call may return MODEL_PREFILL_CANCELLED here. */
    return m->weight_stop && m->weight_stop(m->weight_stop_user);
}
static void ple_fetch_task(void *v, int task, int thread) {
    PleCtx *c = (PleCtx *)v; Model *m = c->m; Ple *P = &m->ple;
    int t = task / P->n_heads, h = task % P->n_heads;
    int64_t row = c->ids[task];
    float *dst = m->E + (size_t)t * m->c[C_PLE_DIM] + (size_t)h * P->head_dim;
    size_t rb = P->table.row_bytes;
    if (c->allow_raw && m->engram_direct && m->iobuf) {
        uint64_t off = P->table_file_off + (uint64_t)row * rb;
        uint64_t a = off & ~(uint64_t)4095;
        uint64_t need=off-a+rb;
        uint8_t *buf = m->iobuf + (size_t)thread * 65536;
        if (need && need<=65536 &&
            raw_read(&m->raw,buf,a,(uint32_t)((need+4095)&~UINT64_C(4095))) >= (int)need) {
            dequant_row_raw(P->table.type, buf + (off - a), P->head_dim, dst);
            return;
        }
    }
    dequant_row(&P->table, row, dst);
}

typedef struct { uint64_t off, first, end; int task; } EngSpan;
static int eng_offset_compare(const void *a, const void *b) {
    uint64_t x=((const EngSpan*)a)->off,y=((const EngSpan*)b)->off;
    return x<y?-1:x>y;
}
static void ple_fetch_row(PleCtx *c,int task,const uint8_t *raw) {
    Model *m=c->m;Ple *P=&m->ple;
    int t=task/P->n_heads,h=task%P->n_heads;
    float *dst=m->E+(size_t)t*m->c[C_PLE_DIM]+(size_t)h*P->head_dim;
    if (raw) dequant_row_raw(P->table.type,raw,P->head_dim,dst);
    else dequant_row(&P->table,c->ids[task],dst);
}
/* Only the already-derived demand window is eligible. No prepared row or
   read result survives this function. The initiating thread owns iobuf[0:64K]
   until it returns, and no Engram worker has yet borrowed the per-thread arena.
   Return a cancellation error through the normal model_forward reset path. */
static int ple_fetch_coalesced(PleCtx *c,int count) {
    Model *m=c->m;Ple *P=&m->ple;WeightIO *w=m->weight_io;
    uint64_t table_off;
    int usable=w->raw_ok && !w->eng_suspended && !ctrlc_pressed() &&
               now_sec()>=w->eng_until && mapped_extent(m,&P->table,&table_off);
    if (ple_cancelled(m)) return MODEL_PREFILL_CANCELLED;
    if (!usable) {
        c->allow_raw=0;
        ++w->eng_windows;
        pool_run(ple_fetch_task,c,count);
        w->eng_misses=rm_add(w->eng_misses,(unsigned)count,NULL);
        return ple_cancelled(m)?MODEL_PREFILL_CANCELLED:0;
    }
    uint64_t generation=rm_store(m)->generation;
    int pos=m->pos;
    const uint64_t rb=P->table.row_bytes;
    for (int start=0;start<count;) {
        if (ple_cancelled(m)) return MODEL_PREFILL_CANCELLED;
        EngSpan spans[ENG_JOBS];
        int n=0, end=count-start>ENG_JOBS?start+ENG_JOBS:count;
        double window=now_sec();
        int direct=!ctrlc_pressed() && window>=w->eng_until;
        ++w->eng_windows;
        for (int i=start;i<end;i++) {
            uint64_t off=direct?table_off+(uint64_t)c->ids[i]*rb:0;
            uint64_t first=off&~UINT64_C(4095);
            if (direct && off<=UINT64_MAX-rb && off+rb<=UINT64_MAX-4095) {
                uint64_t last=(off+rb+4095)&~UINT64_C(4095);
                if (last<=m->mf.size && last>=first && last-first<=ENG_STAGING) {
                    spans[n++]=(EngSpan){off,first,last,i};continue;
                }
            }
            ple_fetch_row(c,i,NULL);++w->eng_misses;
        }
        qsort(spans,(size_t)n,sizeof *spans,eng_offset_compare);
        for (int i=0;i<n;) {
            if (ple_cancelled(m) || generation!=rm_store(m)->generation || m->pos!=pos)
                return MODEL_PREFILL_CANCELLED;
            int j=i+1;
            uint64_t a=spans[i].first,b=spans[i].end;
            while (j<n && spans[j].first<=b && spans[j].end-a<=ENG_STAGING) {
                if (spans[j].end>b) b=spans[j].end;
                ++j;
            }
            int got=-1, attempted=direct && !ctrlc_pressed();
            if (attempted) {
                ++w->eng_reads;
                double read_start=now_sec();
                got=raw_read(&m->raw,m->iobuf,a,(uint32_t)(b-a));
                double t=now_sec(), elapsed=t-read_start;
                if (elapsed>=0) w->eng_stall+=elapsed;
                if (got!=(int)(b-a) || elapsed>0.008) {
                    w->eng_until=t+2.0;++w->eng_backoffs;direct=0;
                }
                if (got>0) w->eng_bytes=rm_add(w->eng_bytes,(unsigned)got,NULL);
            }
            if (ple_cancelled(m) || generation!=rm_store(m)->generation || m->pos!=pos) {
                if (got>0) w->eng_wasted=rm_add(w->eng_wasted,(unsigned)got,NULL);
                return MODEL_PREFILL_CANCELLED;
            }
            uint64_t useful=0,last=a;
            for (int k=i;k<j;k++) {
                /* Short reads don't publish any of the merged span. Scatter
                   by the original task, never by reordered I/O position. */
                uint64_t off=spans[k].off;
                if (attempted && got==(int)(b-a)) {
                    ple_fetch_row(c,spans[k].task,m->iobuf+(off-a));++w->eng_rows;
                    uint64_t from=off>last?off:last, to=off+rb;
                    if (to>from) useful+=to-from;
                    if (to>last) last=to;
                } else {
                    ple_fetch_row(c,spans[k].task,NULL);++w->eng_misses;
                }
            }
            w->eng_useful=rm_add(w->eng_useful,useful,NULL);
            if (got>0) w->eng_wasted=rm_add(w->eng_wasted,(unsigned)got-useful,NULL);
            i=j;
        }
        start=end;
    }
    if ((w->eng_windows&127)==0) weight_report(m,"sample");
    return ple_cancelled(m)?MODEL_PREFILL_CANCELLED:0;
}
static int ple_forward(Model *m, int T) {
    Ple *P = &m->ple;
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D, PD = m->c[C_PLE_DIM];
    int ng = m->c[C_NGRAM], hpn = m->c[C_HEADS_PER_NGRAM], K = m->c[C_PLE_CONV_K], dil = ng;
    int NS = P->nslot;
    if (T<=0 || P->n_heads<=0 || T>INT_MAX/P->n_heads ||
        (size_t)T>SIZE_MAX/sizeof(int64_t)/(unsigned)P->n_heads) return -1;
    int count=T*P->n_heads;
    int64_t *ids=malloc(sizeof *ids*(size_t)count);
    if (!ids) return -1;
    for (int t = 0; t < T; t++) {
        int p = m->pos + t;
        uint64_t tk[8];
        for (int s = 0; s < ng; s++) tk[s] = (uint64_t)ngram_tok(m, p, s);
        for (int n = 2; n <= ng; n++) {
            uint64_t mixed = tk[0] * (uint64_t)P->mult[0];
            for (int s = 1; s < n; s++) mixed ^= tk[s] * (uint64_t)P->mult[s];
            for (int h = (n - 2) * hpn; h < (n - 1) * hpn; h++)
                ids[t * P->n_heads + h] = (int64_t)(mixed % (uint64_t)P->head_size[h]) + P->head_off[h];
        }
    }
    PleCtx pc = {m, ids, 1};
    int rc=0;
    if (m->weight_io && m->weight_io->engram) rc=ple_fetch_coalesced(&pc,count);
    else pool_run(ple_fetch_task,&pc,count);
    free(ids);
    if (rc) return rc;

    if (mm_needs_q8_input(m, &P->key, T, 0, lut_is_sensitive(m)) ||
        mm_needs_q8_input(m, &P->value, T, 0, lut_is_sensitive(m)))
        quant_rows(m->E, T, PD, PD, m->qa, m->qad);
    MMJob j[2];
    j[0] = job(&P->key, T, m->E, PD, m->qa, m->qad, m->KB, W);
    j[1] = job(&P->value, T, m->E, PD, m->qa, m->qad, m->VB, D);
    mm_run(m, j, 2);

    float *kn = m->tmp, *qn = m->tmp + D, *gvn = m->tmp + 2 * D;
    for (int t = 0; t < T; t++) {
        int p = m->pos + t;
        float *h = m->H + (size_t)t * W, *gv = m->GV;
        for (int s = 0; s < HC; s++) {
            rmsnorm(kn, m->KB + (size_t)t * W + s * D, P->norm_key + s * D, D, m->eps, 1);
            rmsnorm(qn, h + s * D, P->norm_query + s * D, D, m->eps, 1);
            float g = dot_f32(kn, qn, D) / sqrtf((float)D);
            float a = fabsf(g); if (a < 1e-6f) a = 1e-6f;
            g = sqrtf(a) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
            float sg = sigmoidf(g);
            for (int i = 0; i < D; i++) gv[s * D + i] = sg * m->VB[(size_t)t * D + i];
        }
        for (int s = 0; s < HC; s++) rmsnorm(gvn + s * D, gv + s * D, P->norm_conv + s * D, D, m->eps, 1);
        for (int c = 0; c < W; c++) {
            const float *w = P->conv_w + (size_t)c * K;
            float y = w[K - 1] * gvn[c];
            for (int jj = 0; jj < K - 1; jj++) {
                int pp = p - dil * (K - 1 - jj);
                if (pp >= 0) y += w[jj] * P->ring[(size_t)(pp % NS) * W + c];
            }
            h[c] += gv[c] + siluf(y);
        }
        memcpy(P->ring + (size_t)(p % NS) * W, gvn, sizeof(float) * W);
    }
    return 0;
}

/* ------------------------------------------------------------------ Gated DeltaNet
   A "linear attention" layer: instead of looking back at every past token, each head
   keeps a fixed 128x128 memory matrix that is updated with the delta rule every token. */
typedef struct { Model *m; Layer *L; int T; } LinCtx;

static void lin_replay_task(void *v, int h, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v;
    float *S = c->L->S + (size_t)h * REPLAY_DIM * REPLAY_DIM;
    float out[REPLAY_DIM];
    for (int t = 1; t <= c->T; ++t) {
        const float *r = replay_record(c->m, c->L, t, h);
        deltanet_step_f32(S, REPLAY_DIM, REPLAY_DIM, r[3*REPLAY_DIM], r[3*REPLAY_DIM+1],
                          r, r + REPLAY_DIM, r + 2*REPLAY_DIM, out);
    }
}
static int conv_slots(const Model *m) { int K = m->c[C_CONV_K]; return (K > 1 ? K - 1 : 1) + RING_EXTRA; }
static void lin_conv_task(void *v, int task, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v; Model *m = c->m; Layer *L = c->L;
    int K = m->c[C_CONV_K], CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    int NS = conv_slots(m);
    int gated = L->short_conv!=NULL;
    if (gated) CD=m->c[C_HIDDEN];
    int c0 = task * 256, c1 = c0 + 256 < CD ? c0 + 256 : CD;
    for (int t = 0; t < c->T; t++) {
        int p = m->slot0 + t;
        float *x = m->QKV + (size_t)t * CD * (gated ? 3 : 1);
        float *keep = L->conv_ring + (size_t)(p % NS) * CD;
        for (int ch = c0; ch < c1; ch++) {
            const float *w = (gated ? L->short_conv : L->conv_w) + (size_t)ch * K;
            float in = gated ? x[ch]*x[2*CD+ch] : x[ch], y = w[K - 1] * in;
            for (int j = 0; j < K - 1; j++) {
                int pp = p - (K - 1) + j;
                if (pp >= 0) y += w[j] * L->conv_ring[(size_t)(pp % NS) * CD + ch];
            }
            keep[ch] = in;
            if (gated) m->CORE[(size_t)t*CD+ch]=x[CD+ch]*y;
            else x[ch] = siluf(y);
        }
    }
}
static void lin_head_task(void *v, int h, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v; Model *m = c->m; Layer *L = c->L;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int KD = nk * dk, VD = nv * dv, CD = 2 * KD + VD;
    int kh = h / (nv / nk);
    float q[512], k[512], o[512];
    size_t ssz = (size_t)dk * dv;
    float *S = L->S + (size_t)h * ssz;
    float A = expf(L->A_log[h]), qs = 1.0f / sqrtf((float)dk);
    for (int t = 0; t < c->T; t++) {
        const float *row = m->QKV + (size_t)t * CD;
        memcpy(q, row + kh * dk, sizeof(float) * dk);
        memcpy(k, row + KD + kh * dk, sizeof(float) * dk);
        const float *vv = row + 2 * KD + h * dv;
        float nq = 1.0f / sqrtf(sum_sq(q, dk) + 1e-6f), nkk = 1.0f / sqrtf(sum_sq(k, dk) + 1e-6f);
        for (int i = 0; i < dk; i++) { q[i] *= nq * qs; k[i] *= nkk; }
        float g = -A * softplusf(m->BA[(size_t)t * 2 * nv + nv + h] + L->dt_bias[h]);
        float beta = sigmoidf(m->BA[(size_t)t * 2 * nv + h]);
        float decay = expf(g);
        if (dk == 128 && dv == 128) deltanet_step_f32(S, dk, dv, decay, beta, k, vv, q, o);
        else gated_delta_step(S, q, k, vv, decay, beta, o, dk, dv);
        if (t < m->snap_n) {
            if (m->df_replay && t > 0) {
                float *r = replay_record(m, L, t, h);
                memcpy(r, k, REPLAY_DIM * sizeof(float));
                memcpy(r + REPLAY_DIM, vv, REPLAY_DIM * sizeof(float));
                memcpy(r + 2*REPLAY_DIM, q, REPLAY_DIM * sizeof(float));
                r[3*REPLAY_DIM] = decay;
                r[3*REPLAY_DIM+1] = beta;
            } else memcpy(L->S_snap + ((size_t)t * nv + h) * ssz, S, sizeof(float) * ssz);
        }
        /* gated RMSNorm: norm(o) * w * gate(z) */
        float inv = 1.0f / sqrtf(sum_sq(o, dv) / (float)dv + m->eps);
        const float *z = m->Z + (size_t)t * VD + h * dv;
        float *dst = m->CORE + (size_t)t * VD + h * dv;
        for (int i = 0; i < dv; i++) {
            float gate = m->c[C_OUT_GATE_SIGMOID] ? sigmoidf(z[i]) : siluf(z[i]);
            dst[i] = o[i] * inv * L->gnorm[i] * gate;
        }
    }
}
/* Bounded first-block diagnostics. Fingerprint the whole prompt because
   the last recurrent output depends on all preceding rows. */
static void prompt_stage(const char *name,const float *x,int rows,int width) {
    double square=0,peak=0;
    uint32_t hash=2166136261u;
    size_t count=(size_t)rows*width;
    for (size_t i=0;i<count;i++) {
        uint32_t bits;
        memcpy(&bits,x+i,sizeof bits);
        hash=(hash^bits)*16777619u;
        square+=(double)x[i]*x[i];
        if (fabs(x[i])>peak) peak=fabs(x[i]);
    }
    fprintf(stderr,"PROMPT_STAGE name=%s fingerprint=%08x rows=%d width=%d rms=%.9g peak=%.9g\n",
            name,hash,rows,width,sqrt(square/count),peak);
}

#ifdef VKLLM_METAL
/* A dense block with a single residual stream can publish the whole
   output projection and MLP together. The mixer has already advanced
   state, so failure resumes at its projection, never at the recurrence. */
static int prompt_tail(Model *m,Layer *l,int tokens,const float *input,int cols,float *trace) {
    if (!m->apple || m->apple_head_only || tokens<8 || profile || m->HCn!=1 ||
        !dense_run_common(l) || l->o_b || m->gelu || m->ss_on || m->lora_active || m->skip || m->moe_stages ||
        m->df.on || m->snap_n || m->spec_rows || rm_store(m)->dense_imatrix) return 0;
    ApplePromptTail tail={l->full?&l->o:&l->out,l->post_norm,trace,cols,!model_is_gguf(m),m->eps};
    return apple_compute_prompt_mlp(m->apple,&l->mlp_gate,&l->mlp_up,&l->mlp_down,
        input,m->H,tokens,m->c[C_HIDDEN],l->inter?l->inter:m->c[C_INTER],&tail);
}
/* Only independent projections with disjoint destinations can retry the
   whole batch. Do not advance recurrent state or add bias until it succeeds. */
static int direct_prompt_jobs(Model *m,const MMJob *jobs,int n) {
    if (n<1 || n>APPLE_BATCH_MAX || jobs[0].T<2 || profile || m->apple_head_only ||
        !apple_compute_defer_pack(m->apple)) return 0;
    AppleQ8Job batch[APPLE_BATCH_MAX];
    for (int i=0;i<n;i++) {
        const MMJob *j=jobs+i;
        if (!weight_is_q8(j->W0.type) || j->T!=jobs[0].T || j->xf_stride!=j->W0.cols) return 0;
        batch[i]=(AppleQ8Job){&j->W0,NULL,NULL,j->out,j->T,j->out_stride,j->xf,j->xf_stride};
    }
    return apple_compute_q8(m->apple,batch,n)==((1u<<n)-1);
}
static void independent_rates(void *ctx) {
    /* mm_run compacts its job list. Preserve the original fallback jobs. */
    MMJob jobs[2];
    memcpy(jobs,ctx,sizeof jobs);
    mm_run(NULL,jobs,2);
}
#endif
static void lora_apply_cpu(Model *m, int layer, int role, const float *x, int xs, float *y, int ys, int nout, int T);
static void deltanet(Model *m, Layer *L, int T, int *finished) {
    (void)finished;
    int D = m->c[C_HIDDEN], nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv;
    MMJob j[4];
    if (skip_on(m, &L->c_in, T, 0.5f * m->skip)) {   /* fused columns: qkv | z | b | a */
        int O = CD + VD + 2 * nv;
        skip_mm(m, &L->c_in, 0.5f * m->skip, m->X, D, T, m->sk_y, O);
        for (int t = 0; t < T; t++) {
            const float *r = m->sk_y + (size_t)t * O;
            memcpy(m->QKV + (size_t)t * CD, r, sizeof(float) * CD);
            memcpy(m->Z + (size_t)t * VD, r + CD, sizeof(float) * VD);
            memcpy(m->BA + (size_t)t * 2 * nv, r + CD + VD, sizeof(float) * 2 * nv);
        }
    } else {
        j[0] = job(&L->qkv, T, m->X, D, m->qa, m->qad, m->QKV, CD);
        j[1] = job(&L->z, T, m->X, D, m->qa, m->qad, m->Z, VD);
        j[2] = job(&L->b, T, m->X, D, m->qa, m->qad, m->BA, 2 * nv);
        j[3] = job(&L->a, T, m->X, D, m->qa, m->qad, m->BA + nv, 2 * nv);
#ifdef VKLLM_METAL
        int submitted=0, deferred=T>1 && apple_compute_defer_pack(m->apple);
        if (!deferred) quant_rows(m->X, T, D, D, m->qa, m->qad);
        if (m->apple && !m->apple_head_only && !profile && T>1 &&
            weight_is_q8(L->qkv.type) && weight_is_q8(L->z.type) && L->a.type==WT_F32 && L->b.type==WT_F32) {
            AppleQ8Job inputs[2]={
                {&L->qkv,deferred?NULL:m->qa,deferred?NULL:m->qad,m->QKV,T,CD,m->X,D},
                {&L->z,deferred?NULL:m->qa,deferred?NULL:m->qad,m->Z,T,VD,m->X,D}
            };
            submitted=apple_compute_overlap(m->apple,inputs,2,independent_rates,j+2);
        }
        if (!submitted) {
            if (deferred) quant_rows(m->X, T, D, D, m->qa, m->qad);
            mm_run(m, j, 4);
        }
#else
        if (mm_needs_q8_input(m, &L->qkv, T, 0, lut_is_sensitive(m)) ||
            mm_needs_q8_input(m, &L->z, T, 0, lut_is_sensitive(m)) ||
            mm_needs_q8_input(m, &L->b, T, 0, lut_is_sensitive(m)) ||
            mm_needs_q8_input(m, &L->a, T, 0, lut_is_sensitive(m)))
            quant_rows(m->X, T, D, D, m->qa, m->qad);
        mm_run(m, j, 4);
#endif
    }
    if (m->lora_active && L->idx >= 0) {
        lora_apply_cpu(m, L->idx, LORA_ROLE_LIN_IN, m->X, D, m->QKV, CD, CD, T);
        lora_apply_cpu(m, L->idx, LORA_ROLE_LIN_Z,  m->X, D, m->Z,   VD, VD, T);
    }
    const char *inspect=(!m->slot0 && L==m->layers && T>1 && T<=256)?getenv("VKLLM_RESIDUAL_TRACE"):NULL;
    int stages=inspect && !strcmp(inspect,"1");
    if (stages) {
        prompt_stage("normalized",m->X,T,D);
        prompt_stage("qkv",m->QKV,T,CD);
        prompt_stage("z",m->Z,T,VD);
        prompt_stage("ba",m->BA,T,2*nv);
    }
    int tap=m->moe_stages && !m->slot0 && L==m->layers;
    if (tap) {
        moe_stage(m,"qkv",T,CD,m->QKV);
        moe_stage(m,"z",T,VD,m->Z);
        moe_stage(m,"ba",T,2*nv,m->BA);
    }
    LinCtx c = {m, L, T};
    { MP_BEGIN; pool_run(lin_conv_task, &c, (CD + 255) / 256); MP_END(MP_CONV); }
    if (tap) moe_stage(m,"conv",T,CD,m->QKV);
    if (stages) prompt_stage("conv",m->QKV,T,CD);
    { MP_BEGIN; pool_run(lin_head_task, &c, nv); MP_END(MP_UPDATE); }
    if (tap) moe_stage(m,"core",T,VD,m->CORE);
    if (stages) prompt_stage("core",m->CORE,T,VD);
    if (profile && m->snap_n > 0)
        profile->recur_saves += undo_elements(m, m->snap_n) * sizeof(float);
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->CORE, VD, T, m->Y, D); return; }
#ifdef VKLLM_METAL
    if (finished && prompt_tail(m,L,T,m->CORE,VD,stages?m->Y:NULL)) {
        *finished=1;
        if (stages) prompt_stage("delta_out",m->Y,T,D);
        return;
    }
#endif
    if ((L->had_mask & HAD_BIT_ATTN_OUT) && L->had_block && (VD % (int)L->had_block) == 0)
        had_transform_rows(m->CORE, T, VD, VD, (int)L->had_block, had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_ATTN_OUT));
    j[0] = job(&L->out, T, m->CORE, VD, m->qa, m->qad, m->Y, D);
#ifdef VKLLM_METAL
    if (!direct_prompt_jobs(m,j,1))
#endif
    {
        if (mm_needs_q8_input(m, &L->out, T, 0, lut_is_sensitive(m)))
            quant_rows(m->CORE, T, VD, VD, m->qa, m->qad);
        mm_run(m, j, 1);
    }
    if (m->lora_active && L->idx >= 0) lora_apply_cpu(m, L->idx, LORA_ROLE_LIN_OUT, m->CORE, VD, m->Y, D, D, T);
    if (stages) prompt_stage("delta_out",m->Y,T,D);
}

/* ------------------------------------------------------------------ gated attention (+ QSA indexer)
   Classic attention over the key/value cache. In Qwen4, for long chats the indexer picks
   the most relevant 2,048 earlier tokens (in blocks of 4) so the cost stays bounded. */
typedef struct {
    Model *m; Layer *L; int T, quest, shared_exp;
    const uint8_t *fork_k, *fork_v;   /* absolute slots >= slot0 map to private tail rows */
    const int *fork_sel; int fork_n;
} AttCtx;
static int cmp_desc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y);
}
#if VKLLM_EXPERIMENT_INDEX_PARTIAL
/* Finite scores only. Bounded partition selects the same kth value and
   puts the k better (including tied) scores in the original sort's prefix.
   Caller still scans the original array in token order for tie selection. */
static int index_partition_top(float *a, int n, int k) {
    int lo = 0, hi = n - 1, fuel = 1;
    for (unsigned q = (unsigned)n; q > 1; q >>= 1) fuel += 2;
    while (lo < hi && fuel--) {
        float x = a[lo], y = a[lo + (hi - lo) / 2], z = a[hi];
        float pivot = x > y ? (y > z ? y : x > z ? z : x) : (x > z ? x : y > z ? z : y);
        int i = lo, j = hi;
        while (i <= j) {
            while (i <= hi && a[i] > pivot) ++i;
            while (j >= lo && a[j] < pivot) --j;
            if (i <= j) { float v = a[i]; a[i++] = a[j]; a[j--] = v; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return 1;
    }
    return lo >= hi;
}
#endif
static void att_select_task(void *v, int t, int th) {
    AttCtx *c = (AttCtx *)v; Model *m = c->m; Layer *L = c->L;
    if (!L->has_idx) { m->nsel[t] = -1; return; }
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO], budget = m->c[C_IDX_BUDGET];
    int p = m->slot0 + t, qc = p + 1, cg = qc / ratio, gb = budget / ratio;
    int *sel = m->sel + (size_t)t * (budget + ratio);
    if (gb <= 0 || cg <= gb) { m->nsel[t] = -1; return; }  /* invalid/empty budget or everything fits: plain causal attention */
    float *sc = m->tscore + (size_t)th * m->ctx * 2, *tmp = sc + m->ctx;
    const float *iq = m->IQ + (size_t)t * ih * id;
    float norm = 1.0f / sqrtf((float)id);
#if VKLLM_EXPERIMENT_INDEX_PARTIAL
    int finite = 1;
#endif
    for (int g = 0; g < cg; g++) {
        const float *kg = L->idx_comp + (size_t)g * id;
        float s = 0;
        for (int h = 0; h < ih; h++) { float d = dot_f32(iq + h * id, kg, id); s += d > 0 ? d : 0; }
        sc[g] = s * norm; tmp[g] = sc[g];
#if VKLLM_EXPERIMENT_INDEX_PARTIAL
        finite &= isfinite(sc[g]) != 0;
#endif
    }
#if VKLLM_EXPERIMENT_INDEX_PARTIAL
    if (cg < 128 || !finite || !index_partition_top(tmp, cg, gb - 1))
#endif
        qsort(tmp, cg, sizeof(float), cmp_desc);
    float thr = tmp[gb - 1];
    int above = 0; for (int g = 0; g < gb; g++) if (tmp[g] > thr) above++;
    int need_eq = gb - above, n = 0;
    for (int g = 0; g < cg; g++) {
        int take = sc[g] > thr || (sc[g] == thr && need_eq-- > 0);
        if (take) for (int r = 0; r < ratio; r++) sel[n++] = g * ratio + r;
    }
    for (int q = cg * ratio; q <= p; q++) sel[n++] = q;   /* the unfinished block */
    m->nsel[t] = n;
}
static const uint8_t *att_fork_row(const AttCtx *c, const uint8_t *live, const uint8_t *tail, int slot, int kvh) {
    int base=c->m->slot0;
    const Layer *l=c->L;
    int pslot = (l->kv_ring > 0) ? (slot % l->kv_ring) : slot;
    return tail && slot>=base ? tail+((size_t)(slot-base)*l->nkv+kvh)*l->kv_row :
                                live+((size_t)pslot*l->nkv+kvh)*l->kv_row;
}
static void att_head_task(void *v, int task, int th) {
    AttCtx *c = (AttCtx *)v; Model *m = c->m; Layer *L = c->L;
    int nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd, ring = L->kv_ring;
    int t = task / nh, h = task % nh, kvh = h / (nh / nkv), p = m->slot0 + t;
    int budget = m->c[C_IDX_BUDGET], ratio = m->c[C_IDX_RATIO];
    const float *q = m->QH + (size_t)t * nh * hd + h * hd;
    float *sc = m->tscore + (size_t)th * m->ctx * 2;
    int n = c->fork_k ? (c->fork_sel ? c->fork_n : p+1) : m->nsel[t] < 0 ? p + 1 : m->nsel[t];
    const int *sel = c->fork_k ? c->fork_sel : m->nsel[t] < 0 ? NULL : m->sel + (size_t)t * (budget + ratio);
    if (c->quest) {   /* Task 4.6.1: the layer-wide Quest page selection covers every head of the decode row */
        n = m->qnsel[0] < 0 ? p + 1 : m->qnsel[0];
        sel = m->qnsel[0] < 0 ? NULL : m->qsel;
    }
    float scale = L->scale > 0 ? L->scale : m->attn_mul / sqrtf((float)hd), mx = -1e30f;
    int i0 = L->window && !sel && n > L->window ? n - L->window : 0;   /* sliding window: the last `window` positions */
    if (m->batch_decode) {
        int kv_base = m->batch_meta[4 * t + 1];
        n = m->batch_meta[4 * t + 2] + 1;
        i0 = (L->window && n - kv_base > L->window) ? (n - L->window) : kv_base;
    } else if (m->kv_base_lo > 0 && !sel && i0 < m->kv_base_lo) {
        i0 = m->kv_base_lo;
    }
    if (m->kvt == KV_BIPHASIC && !c->fork_k && !sel) {
        int w_front = m->kv_frontier > 0 ? m->kv_frontier : KV_BIPHASIC_DEFAULT_FRONTIER;
        int sink_n = 4, ring_n = w_front > sink_n ? w_front - sink_n : 1;
        int max_pos = m->slot0 + c->T - 1;
        int arch_hi = max_pos - ring_n;
        int s_hi = n < sink_n ? n : sink_n;
        int f_lo = i0 > sink_n ? i0 : sink_n;
        if (arch_hi + 1 > f_lo) f_lo = arch_hi + 1;
        size_t front_off = (size_t)m->ctx * (size_t)nkv * (size_t)L->kv_row;
        float m_f = -1e30f, l_f = 0.0f;
        float *o = m->AO + (size_t)t * nh * hd + h * hd;
        memset(o, 0, sizeof(float) * (size_t)hd);
        /* Phase B: lossless FP16 sinks [i0..s_hi-1] + live frontier [f_lo..n-1] */
        for (int i = i0; i < s_hi; i++) {
            const uint8_t *kr = L->kc + front_off + ((size_t)i * nkv + kvh) * (size_t)(hd * 2);
            sc[i] = dot_f32_f16(q, (const uint16_t *)kr, hd) * scale;
            if (sc[i] > m_f) m_f = sc[i];
        }
        for (int i = f_lo; i < n; i++) {
            int fslot = sink_n + ((i - sink_n) % ring_n);
            const uint8_t *kr = L->kc + front_off + ((size_t)fslot * nkv + kvh) * (size_t)(hd * 2);
            sc[i] = dot_f32_f16(q, (const uint16_t *)kr, hd) * scale;
            if (sc[i] > m_f) m_f = sc[i];
        }
        if (i0 < s_hi || f_lo < n) {
            for (int i = i0; i < s_hi; i++) {
                float w = expf(sc[i] - m_f);
                l_f += w;
                const uint8_t *vr = L->vc + front_off + ((size_t)i * nkv + kvh) * (size_t)(hd * 2);
                axpy_f16(o, w, (const uint16_t *)vr, hd);
            }
            for (int i = f_lo; i < n; i++) {
                float w = expf(sc[i] - m_f);
                l_f += w;
                int fslot = sink_n + ((i - sink_n) % ring_n);
                const uint8_t *vr = L->vc + front_off + ((size_t)fslot * nkv + kvh) * (size_t)(hd * 2);
                axpy_f16(o, w, (const uint16_t *)vr, hd);
            }
        }
        /* Phase A: HAD64 2-bit temp-equalized archive [max(i0, sink_n) .. min(n - 1, arch_hi)] */
        int a_lo = i0 > sink_n ? i0 : sink_n;
        int a_hi = (n - 1) < arch_hi ? (n - 1) : arch_hi;
        if (a_lo <= a_hi) {
            float q_had[1024], acc_a[1024];
            float *qh = (hd <= 1024) ? q_had : (float *)malloc(sizeof(float) * (size_t)hd);
            float *aa = (hd <= 1024) ? acc_a : (float *)malloc(sizeof(float) * (size_t)hd);
            if (qh && aa) {
                memcpy(qh, q, sizeof(float) * (size_t)hd);
                uint32_t rseed = kv_biphasic_seed(kvh);
                had_transform_row(qh, hd, 64, rseed);
                float m_a = -1e30f, l_a = 0.0f;
                for (int i = a_lo; i <= a_hi; i++) {
                    sc[i] = kv_dot(KV_BIPHASIC, qh, L->kc + ((size_t)i * nkv + kvh) * L->kv_row, hd) * scale;
                    if (sc[i] > m_a) m_a = sc[i];
                }
                memset(aa, 0, sizeof(float) * (size_t)hd);
                for (int i = a_lo; i <= a_hi; i++) {
                    float w = expf(sc[i] - m_a);
                    l_a += w;
                    kv_axpy(KV_BIPHASIC, aa, w, L->vc + ((size_t)i * nkv + kvh) * L->kv_row, hd);
                }
                had_inverse_row(aa, hd, 64, rseed);
                /* Exact split-KV LSE merge of Archive (Phase A) + Frontier (Phase B) */
                float m_all = m_a > m_f ? m_a : m_f;
                float ea = l_a > 0.0f ? expf(m_a - m_all) : 0.0f;
                float ef = l_f > 0.0f ? expf(m_f - m_all) : 0.0f;
                float inv_l = (l_a * ea + l_f * ef) > 0.0f ? (1.0f / (l_a * ea + l_f * ef)) : 0.0f;
                for (int d = 0; d < hd; d++) o[d] = (aa[d] * ea + o[d] * ef) * inv_l;
            }
            if (qh != q_had) free(qh);
            if (aa != acc_a) free(aa);
        } else if (l_f > 0.0f) {
            float inv_l = 1.0f / l_f;
            for (int d = 0; d < hd; d++) o[d] *= inv_l;
        }
        if (m->qgate) {
            const float *gate = m->QP + (size_t)t * nh * hd * 2 + h * hd * 2 + hd;
            for (int i = 0; i < hd; i++) o[i] *= sigmoidf(gate[i]);
        }
        return;
    }
    if (m->kvt == KV_Q8_HAD) {
        float q_had[1024];
        float *qh = (hd <= 1024) ? q_had : (float *)malloc(sizeof(float) * (size_t)hd);
        if (qh) {
            memcpy(qh, q, sizeof(float) * (size_t)hd);
            uint32_t rseed = kv_biphasic_seed(kvh);
            had_transform_row(qh, hd, 64, rseed);
            if (c->fork_k) {
                for (int i = i0; i < n; ++i) {
                    int j = sel ? sel[i] : i;
                    sc[i] = kv_dot(KV_Q8, qh, att_fork_row(c, L->kc, c->fork_k, j, kvh), hd) * scale;
                    if (sc[i] > mx) mx = sc[i];
                }
            } else for (int i = i0; i < n; i++) {
                int j = sel ? sel[i] : i;
                int jp = ring > 0 ? (j % ring) : j;
                sc[i] = kv_dot(KV_Q8, qh, L->kc + ((size_t)jp * nkv + kvh) * L->kv_row, hd) * scale;
                if (sc[i] > mx) mx = sc[i];
            }
            float sum = 0;
            for (int i = i0; i < n; i++) { sc[i] = c->shared_exp ? attention_exp_shared(sc[i] - mx) : expf(sc[i] - mx); sum += sc[i]; }
            float *o = m->AO + (size_t)t * nh * hd + h * hd;
            memset(o, 0, sizeof(float) * (size_t)hd);
            if (c->fork_v) {
                for (int i = i0; i < n; ++i) {
                    int j = sel ? sel[i] : i;
                    kv_axpy(KV_Q8, o, sc[i] / sum, att_fork_row(c, L->vc, c->fork_v, j, kvh), hd);
                }
            } else for (int i = i0; i < n; i++) {
                int j = sel ? sel[i] : i;
                int jp = ring > 0 ? (j % ring) : j;
                kv_axpy(KV_Q8, o, sc[i] / sum, L->vc + ((size_t)jp * nkv + kvh) * L->kv_row, hd);
            }
            had_inverse_row(o, hd, 64, rseed);
            if (m->qgate) {
                const float *gate = m->QP + (size_t)t * nh * hd * 2 + h * hd * 2 + hd;
                for (int i = 0; i < hd; i++) o[i] *= sigmoidf(gate[i]);
            }
            if (qh != q_had) free(qh);
            return;
        }
    }
    if (c->fork_k) {
        for (int i=i0;i<n;++i) {
            int j=sel ? sel[i] : i;
            sc[i]=kv_dot(m->kvt,q,att_fork_row(c,L->kc,c->fork_k,j,kvh),hd)*scale;
            if (sc[i]>mx) mx=sc[i];
        }
    } else for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        int jp = ring > 0 ? (j % ring) : j;
        sc[i] = kv_dot(m->kvt, q, L->kc + ((size_t)jp * nkv + kvh) * L->kv_row, hd) * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    float sum = 0;
    for (int i = i0; i < n; i++) { sc[i] = c->shared_exp ? attention_exp_shared(sc[i]-mx) : expf(sc[i] - mx); sum += sc[i]; }
    float *o = m->AO + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    if (c->fork_v) {
        for (int i=i0;i<n;++i) {
            int j=sel ? sel[i] : i;
            kv_axpy(m->kvt,o,sc[i]/sum,att_fork_row(c,L->vc,c->fork_v,j,kvh),hd);
        }
    } else for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        int jp = ring > 0 ? (j % ring) : j;
        kv_axpy(m->kvt, o, sc[i] / sum, L->vc + ((size_t)jp * nkv + kvh) * L->kv_row, hd);
    }
    if (m->qgate) {
        const float *gate = m->QP + (size_t)t * nh * hd * 2 + h * hd * 2 + hd;
        for (int i = 0; i < hd; i++) o[i] *= sigmoidf(gate[i]);
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
#define GROUPED_Q8_ATTENTION 1

/* One tile holds two queries of the same KV head. Keep two ordinary softmax
   reductions; this is shared dequantization, not an online/reordered softmax. */
typedef struct {
    const float *q, *gate;
    float *sc, *out;
    const int *sel;
    int begin, end;
    float mx, sum;
} AttQ8Query;

static AttQ8Query att_q8_query(const AttCtx *c, int t, int h, int nh, int hd, float *sc) {
    Model *m = c->m; const Layer *L = c->L;
    size_t q0 = ((size_t)t * nh + h) * hd;
    AttQ8Query a = {0};
    a.q = m->QH + q0;
    a.gate = m->qgate ? m->QP + 2 * q0 + hd : NULL;
    a.sc = sc;
    a.out = m->AO + q0;
    int nsel = c->quest ? m->qnsel[0] : m->nsel[t];
    a.end = nsel < 0 ? m->slot0 + t + 1 : nsel;
    if (nsel >= 0)
        a.sel = c->quest ? m->qsel : m->sel + (size_t)t * (m->c[C_IDX_BUDGET] + m->c[C_IDX_RATIO]);
    a.begin = L->window && !a.sel && a.end > L->window ? a.end - L->window : 0;
    a.mx = -1e30f;
    return a;
}

static const uint8_t *att_q8_row(const Layer *L, const uint8_t *base, const int *sel, int i, int kvh) {
    int slot = sel ? sel[i] : i;
    if (L->kv_ring > 0) slot %= L->kv_ring;
    return base + ((size_t)slot * L->nkv + kvh) * L->kv_row;
}

static void att_q8_put_score(AttQ8Query *a, int i, float dot, float scale) {
    a->sc[i] = dot * scale;
    if (a->sc[i] > a->mx) a->mx = a->sc[i];
}

static void att_q8_score_edge(const Layer *L, AttQ8Query *a, int lo, int hi, int kvh, float scale) {
    for (int i = lo; i < hi; i++)
        att_q8_put_score(a, i, kv_dot(KV_Q8, a->q, att_q8_row(L, L->kc, a->sel, i, kvh), L->hd), scale);
}

static void att_q8_value_edge(const Layer *L, const AttQ8Query *a, int lo, int hi, int kvh) {
    for (int i = lo; i < hi; i++)
        kv_axpy(KV_Q8, a->out, a->sc[i] / a->sum, att_q8_row(L, L->vc, a->sel, i, kvh), L->hd);
}

static void att_q8_softmax(AttQ8Query *a, int hd) {
    for (int i = a->begin; i < a->end; i++) { a->sc[i] = expf(a->sc[i] - a->mx); a->sum += a->sc[i]; }
    memset(a->out, 0, sizeof(float) * hd);
}

typedef struct {
    AttCtx att;
    int rep, tiles_per_group, head_tiles, row_pair_tiles;
} AttQ8Tiles;

static void att_q8_tile_task(void *v, int task, int th) {
    AttQ8Tiles *tiles = (AttQ8Tiles *)v; AttCtx *c = &tiles->att; Model *m = c->m; Layer *L = c->L;
    int nh = m->c[C_HEADS], hd = L->hd, t0, t1, h0, h1, kvh;
    if (task < tiles->row_pair_tiles) {
        /* Same head in adjacent verification rows; paired only over the causal intersection. */
        t0 = 2 * (task / nh); t1 = t0 + 1; h0 = h1 = task % nh; kvh = h0 / tiles->rep;
    } else {
        /* A lone row or a selected/long batch: pair adjacent heads within each KV group. */
        int local = task - tiles->row_pair_tiles, tile = local % tiles->head_tiles;
        t0 = t1 = 2 * (tiles->row_pair_tiles / nh) + local / tiles->head_tiles;
        kvh = tile / tiles->tiles_per_group;
        int within = 2 * (tile % tiles->tiles_per_group);
        h0 = kvh * tiles->rep + within;
        if (within + 1 == tiles->rep) { att_head_task(c, t0 * nh + h0, th); return; }
        h1 = h0 + 1;
    }
    float *score0 = m->tscore + (size_t)th * m->ctx * 2; /* existing two independent worker lanes */
    AttQ8Query a = att_q8_query(c, t0, h0, nh, hd, score0);
    AttQ8Query b = att_q8_query(c, t1, h1, nh, hd, score0 + m->ctx);
    int lo = a.begin > b.begin ? a.begin : b.begin;
    int hi = a.end < b.end ? a.end : b.end;
    if (a.sel != b.sel || lo >= hi) {
        att_head_task(c, t0 * nh + h0, th);
        att_head_task(c, t1 * nh + h1, th);
        return;
    }
    /* Distinct (token row, head) pairs own distinct hd-float AO slices. A
       shared K/V address below can never imply overlapping AXPY outputs. */
    float scale = L->scale > 0 ? L->scale : m->attn_mul / sqrtf((float)hd);
    att_q8_score_edge(L, &a, a.begin, lo, kvh, scale);
    att_q8_score_edge(L, &b, b.begin, lo, kvh, scale);
    for (int i = lo; i < hi; i++) {
        float dots[2];
        kv_q8_dot2(a.q, b.q, att_q8_row(L, L->kc, a.sel, i, kvh), hd, dots);
        att_q8_put_score(&a, i, dots[0], scale);
        att_q8_put_score(&b, i, dots[1], scale);
    }
    att_q8_score_edge(L, &a, hi, a.end, kvh, scale);
    att_q8_score_edge(L, &b, hi, b.end, kvh, scale);
    att_q8_softmax(&a, hd);
    att_q8_softmax(&b, hd);
    att_q8_value_edge(L, &a, a.begin, lo, kvh);
    att_q8_value_edge(L, &b, b.begin, lo, kvh);
    for (int i = lo; i < hi; i++)
        kv_q8_axpy2(a.out, a.sc[i] / a.sum, b.out, b.sc[i] / b.sum,
                    att_q8_row(L, L->vc, a.sel, i, kvh), hd);
    att_q8_value_edge(L, &a, hi, a.end, kvh);
    att_q8_value_edge(L, &b, hi, b.end, kvh);
    if (m->qgate) for (int i = 0; i < hd; i++) {
        a.out[i] *= sigmoidf(a.gate[i]);
        b.out[i] *= sigmoidf(b.gate[i]);
    }
}

static int att_q8_tiles(const AttCtx *c, int nh, LocalPhase *counts) {
    Model *m = c->m; const Layer *L = c->L;
    int T = c->T, nkv = L->nkv, hd = L->hd;
    /* Positive thresholds use the first causal row, never allocated context.
       -1 retains the original always-grouped experimental build. */
    int min_ctx = m->q8_min_context;
    if (!min_ctx || (min_ctx > 0 && (m->slot0 + 1 < min_ctx || L->has_idx || c->quest ||
        (L->window > 0 && L->window < min_ctx)))) return 0;
    if (m->kvt != KV_Q8 || T <= 0 || nh <= 0 || nkv <= 0 || nh % nkv ||
        hd <= 0 || hd % 64 || L->kv_row != kv_row_bytes(KV_Q8, hd) || !L->kc || !L->vc)
        return 0;
    int rep = nh / nkv, per_group = rep / 2 + rep % 2;
    /* Focus cross-row reuse on short, contiguous batches. Sparse/indexed masks
       are paired within one row only, where the selection array is identical. */
#if VKLLM_EXPERIMENT_Q8_PREFILL_PAIRS
    /* Adjacent prompt rows reuse the causal prefix even in large batches.
       Odd tails keep the per-head path. No extra per-thread score storage. */
    const int pair_rows = T >= 2;
#else
    const int pair_rows = T >= 2 && T <= 4;
#endif
    int row_pairs = pair_rows && !L->has_idx && !c->quest && L->window != 1 ? T / 2 : 0;
    if (row_pairs == 0 && rep < 2) return 0;
    AttQ8Tiles tiles = {*c, rep, per_group, nkv * per_group, row_pairs * nh};
    int tasks = tiles.row_pair_tiles + (T - 2 * row_pairs) * tiles.head_tiles;
    /* Count scheduled work on the dispatch thread, never from workers.
       An empty shared interval can still split one tile into two scalars. */
    if (counts) {
        uint64_t groups = (uint64_t)(T - 2 * row_pairs) * nkv;
        coverage_add(&counts->q8_row_tiles, (uint64_t)tiles.row_pair_tiles);
        coverage_add(&counts->q8_head_tiles, groups * (rep / 2));
        coverage_add(&counts->q8_single, groups * (rep % 2));
    }
    pool_run(att_q8_tile_task, &tiles, tasks);
    return 1;
}
#endif

static int idx_slots(const Model *m) { return m->c[C_IDX_RATIO] + RING_EXTRA; }
/* ========================================================== Task 4.6.1
   Quest sparse KV page selection + SSD-backed paged KV cache (kv_sparse_pages, kv_ssd).

   Pages hold 16 consecutive token positions (the reference block size). While a page is written,
   its keys (after k_norm and RoPE - exactly what kv_store writes) update a per-KV-head min/max
   envelope kept in RAM. During decode (T == 1) a full-attention layer without the reference
   family indexer and without a sliding window attends to:
     - the first 64 tokens (4 sink pages, pinned: never scored or spilled),
     - the last 64 tokens plus the unfinished page (always),
     - the top kv_sparse_pages pages in between, scored by
         max over heads of sum_d relu(q).kmax + min(q, 0).kmin   (the Quest bound).
   The selected positions are listed in ascending order, so selecting every candidate page
   reproduces full attention exactly; attention itself always runs the ordinary kv_dot on the
   stored rows (the bound only picks which pages). With q8/q4 caches the envelope comes from the
   pre-quantisation keys, so the bound is approximate there (selection quality only).

   kv_ssd pages those caches: page records (the K rows then the V rows) of KV_PAGE_HOT-limited
   resident sets spill to one temporary file; any page the attention touches is loaded back first,
   synchronously. Conservative undo/snapshot gates (below): while kv_ssd is active the model is
   CPU-only and snapshots / prefix-cache / state-save / truncation / the SoloSpec sidecar are off,
   so file pages always match one monotonic generation of writes. ================================== */
#define KV_PAGE_TOKENS   16   /* tokens per page (the reference block size) */
#define KV_PAGE_SINK     4    /* the first pages are pinned: never scored or spilled */
#define KV_PAGE_LOCAL    4    /* the last full pages (plus the unfinished one) are always attended */
#define KV_PAGE_PROTECT  16   /* the newest pages are never evicted (MTP/DFlash undo space) */

static int quest_on(const Model *m, const Layer *L) {
    return m->qsp > 0 && (L->qpb > 0 || L->kv_src >= 0) && L->full && !L->has_idx && !L->window;
}
/* the layer whose cache (and paging bookkeeping) a layer reads */
static Layer *kv_owner(Model *m, const Layer *L) { return L->kv_src >= 0 ? &m->layers[L->kv_src] : (Layer *)L; }
static uint8_t *kv_page_k(const Layer *L, int pg) { return L->kc + (size_t)pg * KV_PAGE_TOKENS * L->nkv * L->kv_row; }
static uint8_t *kv_page_v(const Layer *L, int pg) { return L->vc + (size_t)pg * KV_PAGE_TOKENS * L->nkv * L->kv_row; }

static int ssd_page_load(Model *m, Layer *L, int pg) {
    int layer = (int)(L - m->layers);
    uint64_t off = m->qoff[layer] + (uint64_t)pg * (uint64_t)L->qpb;
    uint32_t half = (uint32_t)(L->qpb / 2);
    const char *part = "KV";
    ModelStorage *obs=rm_store(m);
    if (obs->watch && (uint64_t)L->qpb>obs->io_peak) obs->io_peak=L->qpb;
    /* Read the full [K_pg][V_pg] page in one syscall when it fits on the stack,
       cutting NVMe pread/ReadFile syscalls by 2x. No attention jobs run until
       both halves are complete, including short-read checks in kv_file_read. */
    uint8_t stack_pg[65536];
    if ((size_t)L->qpb <= sizeof stack_pg) {
        if (kv_file_read(&m->kfile, stack_pg, off, (size_t)L->qpb) == 0) {
            memcpy(kv_page_k(L, pg), stack_pg, half);
            memcpy(kv_page_v(L, pg), stack_pg + half, half);
            L->res[pg] = 2; /* both halves published; clean disk image, still resident */
            return 0;
        }
    } else {
        part = "K";
        if (kv_file_read(&m->kfile, kv_page_k(L, pg), off, half) == 0) {
            part = "V";
            if (kv_file_read(&m->kfile, kv_page_v(L, pg), off + half, half) == 0) {
                L->res[pg] = 2; /* both halves published; clean disk image, still resident */
                return 0;
            }
        }
    }
    fprintf(stderr, "kv_ssd: layer %d page %d %s read failed; discarding turn\n", layer, pg, part);
    return MODEL_KV_IO_ERROR;
}
/* make the pages the T rows will touch resident (dense range, sliding window or the quest list) */
static int ssd_ensure(Model *m, Layer *L, int T) {
    Layer *O = kv_owner(m, L);
    if (!O->qpb) return 0;
    const int *sel = (T == 1 && quest_on(m, L) && m->qnsel[0] >= 0) ? m->qsel : NULL;
    int qn = sel ? m->qnsel[0] : 0;
    for (int t = 0; t < T; t++) {
        int p = m->slot0 + t, last = -1;
        if (sel) {
            for (int i = 0; i < qn; i++) {   /* ascending list: touch each page once */
                int pg = sel[i] / KV_PAGE_TOKENS;
                if (pg != last && !O->res[pg] && ssd_page_load(m, O, pg)) return MODEL_KV_IO_ERROR;
                last = pg;
            }
        } else if (L->window) {
            int i0 = p + 1 > L->window ? p + 1 - L->window : 0;
            for (int pg = i0 / KV_PAGE_TOKENS; pg <= p / KV_PAGE_TOKENS; pg++)
                if (!O->res[pg] && ssd_page_load(m, O, pg)) return MODEL_KV_IO_ERROR;
        } else {
            for (int pg = 0; pg <= p / KV_PAGE_TOKENS; pg++)
                if (!O->res[pg] && ssd_page_load(m, O, pg)) return MODEL_KV_IO_ERROR;
        }
    }
    return 0;
}
/* after a prefill / page writes: full pages beyond the hot budget spill to the file. The victim is
   the oldest resident full page; sink and the newest pages are pinned, so undos and the local
   window never miss their page. */
static void ssd_evict(Model *m, Layer *L) {
    if (!m->qssd || !L->qpb) return;
    int front = -1;
    for (int pg = 0; pg < m->qnbl; pg++) if (L->pfill[pg] == KV_PAGE_TOKENS) front = pg;
    if (front < KV_PAGE_SINK + KV_PAGE_PROTECT + 2) return;
    int count = 0;
    for (int pg = 0; pg < m->qnbl; pg++) count += L->res[pg] != 0;
    if (count <= m->qhot) return;
    uint64_t off = m->qoff[(int)(L - m->layers)];
    uint32_t half = (uint32_t)(L->qpb / 2);
    while (count > m->qhot) {
        int victim = -1;
        for (int pg = KV_PAGE_SINK; pg <= front - KV_PAGE_PROTECT; pg++)
            if (L->pfill[pg] == KV_PAGE_TOKENS && L->res[pg]) { victim = pg; break; }   /* the oldest first */
        if (victim < 0) break;
        uint64_t po = off + (uint64_t)victim * (uint64_t)L->qpb;
        ModelStorage *obs=rm_store(m);
        if (obs->watch && (uint64_t)L->qpb>obs->io_peak) obs->io_peak=L->qpb;
        if (kv_file_write(&m->kfile, kv_page_k(L, victim), po, half) ||
            kv_file_write(&m->kfile, kv_page_v(L, victim), po + half, half)) {
            fprintf(stderr, "kv_ssd: page %d write failed - keeping it in RAM (retried on a later spill)\n", victim);
            break;
        }
        L->res[victim] = 0;
        count--;
    }
}

typedef struct { Model *m; Layer *L; int lo, hi; } QSCtx;   /* the candidate page range [lo, hi) */
static void quest_score_task(void *v, int i, int th) {
    (void)th;
    QSCtx *c = (QSCtx *)v; Model *m = c->m; Layer *L = c->L;
    Layer *O = kv_owner(m, L);
    float *qscore_mid = rm_store(m)->qscore_mid;
    int nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd, rep = nh / nkv;
    const float *q = m->QH;   /* row 0: quest selection only runs for T == 1 */
    int c0 = c->lo + i * 64, c1 = c->hi < c->lo + (i + 1) * 64 ? c->hi : c->lo + (i + 1) * 64;
    for (int b = c0; b < c1; b++) {
        float best_ub = -1e30f, best_mid = -1e30f;
        for (int g = 0; g < nkv; g++) {
            const float *mn = O->kmin + ((size_t)g * m->qnbl + b) * hd;
            const float *mx = O->kmax + ((size_t)g * m->qnbl + b) * hd;
            for (int h = 0; h < rep; h++) {
                const float *qh = q + (size_t)(g * rep + h) * hd;
                float s_ub = 0.0f, s_mid = 0.0f;
                for (int d = 0; d < hd; d++) {
                    float qv = qh[d];
                    s_ub += qv > 0.0f ? qv * mx[d] : qv * mn[d];
                    s_mid += qv * (mn[d] + mx[d]);
                }
                s_mid *= 0.5f;
                if (s_ub > best_ub) best_ub = s_ub;
                if (s_mid > best_mid) best_mid = s_mid;
            }
        }
        m->qscore[b] = best_ub;
        if (qscore_mid) qscore_mid[b] = best_mid;
    }
}
static int env_int_default(const char *name, int def, int maxv) {
    const char *p = getenv(name);
    if (!p || !*p) return def;
    int n = 0;
    for (; *p; ++p) {
        unsigned d = (unsigned)(*p - '0');
        if (d > 9 || n > (maxv - (int)d) / 10) return def;
        n = n * 10 + (int)d;
    }
    return n;
}
static int hid_has_sorted(const int *a, int n, int x) {
    int l = 0, r = n - 1;
    while (l <= r) {
        int mid = l + ((r - l) >> 1);
        if (a[mid] == x) return 1;
        if (a[mid] < x) l = mid + 1; else r = mid - 1;
    }
    return 0;
}
static int hid_has_linear(const int *a, int n, int x) {
    for (int i = 0; i < n; i++) if (a[i] == x) return 1;
    return 0;
}
/* the decode selection of a layer: an ascending list of token positions in m->qsel. Returns the
   list length, or -1 when every candidate page is attended anyway (the dense path has identical
   math). Candidates are the full pages between the pinned sink and local ones. */
static int quest_select(Model *m, Layer *L) {
    int n = m->slot0 + 1, nb = n / KV_PAGE_TOKENS;
    int lo = KV_PAGE_SINK, hi = nb - KV_PAGE_LOCAL, k = m->qsp;
    if (hi <= lo || hi - lo <= k) return -1;
    static int hid[260]; static float hs[260];   /* a min-heap of the k best ids (ties keep the lowest); attention runs serialized */
    ModelStorage *st = rm_store(m);
    int layer = (int)(L - m->layers);
    int ref_int = m->qssd ? env_int_default("VKLLM_KV_REFRESH", 8, 1024) : 0;
    int nk = 0;
    if (ref_int > 1 && st->qcache_pages && layer >= 0 && layer < MAX_LAYERS &&
        st->qcache_n[layer] > 0 && st->qcache_age[layer] < ref_int &&
        hi >= st->qcache_hi[layer] && hi - st->qcache_hi[layer] < 2) {
        const int *cp = st->qcache_pages + (size_t)layer * (size_t)m->qsp;
        nk = st->qcache_n[layer];
        if (nk > k) nk = k;
        for (int i = 0; i < nk; i++) hid[i] = cp[i];
        if (hi > st->qcache_hi[layer]) {
            int pg_new = st->qcache_hi[layer];
            if (!hid_has_linear(hid, nk, pg_new)) hid[nk++] = pg_new;
        }
        st->qcache_age[layer]++;
        goto emit_sel;
    }
    QSCtx c = {m, L, lo, hi};
    pool_run(quest_score_task, &c, (hi - lo + 63) / 64);
    int dcbox = env_bool_default("VKLLM_KV_DCBOX", 1);
    if (!dcbox || !st->qscore_mid) {
        for (int b = lo; b < hi; b++) {
            float s = m->qscore[b];
            if (nk < k) {
                int i = nk++; hid[i] = b; hs[i] = s;
                while (i > 0 && hs[i] < hs[(i - 1) / 2]) {
                    int t = hid[i]; hid[i] = hid[(i - 1) / 2]; hid[(i - 1) / 2] = t;
                    float u = hs[i]; hs[i] = hs[(i - 1) / 2]; hs[(i - 1) / 2] = u; i = (i - 1) / 2;
                }
            } else if (s > hs[0]) {
                int i = 0; hid[0] = b; hs[0] = s;
                for (;;) {
                    int ch = i * 2 + 1, rr = ch + 1;
                    if (rr < nk && hs[rr] < hs[ch]) ch = rr;
                    if (ch >= nk || hs[i] <= hs[ch]) break;
                    int t = hid[i]; hid[i] = hid[ch]; hid[ch] = t;
                    float u = hs[i]; hs[i] = hs[ch]; hs[ch] = u; i = ch;
                }
            }
        }
    } else {
        /* HorizonKV DC-Box: Channel A (UB) + Channel B (Midpoint) + right-neighbor span completion. */
        int k_ub = (k + 1) / 2;
        int k_exp = k >= 8 ? (k / 8 > 4 ? 4 : k / 8) : 0;
        int k_mid_first = k - k_ub - k_exp;
        for (int b = lo; b < hi; b++) {
            float s = m->qscore[b];
            if (nk < k_ub) {
                int i = nk++; hid[i] = b; hs[i] = s;
                while (i > 0 && hs[i] < hs[(i - 1) / 2]) {
                    int t = hid[i]; hid[i] = hid[(i - 1) / 2]; hid[(i - 1) / 2] = t;
                    float u = hs[i]; hs[i] = hs[(i - 1) / 2]; hs[(i - 1) / 2] = u; i = (i - 1) / 2;
                }
            } else if (s > hs[0]) {
                int i = 0; hid[0] = b; hs[0] = s;
                for (;;) {
                    int ch = i * 2 + 1, rr = ch + 1;
                    if (rr < nk && hs[rr] < hs[ch]) ch = rr;
                    if (ch >= nk || hs[i] <= hs[ch]) break;
                    int t = hid[i]; hid[i] = hid[ch]; hid[ch] = t;
                    float u = hs[i]; hs[i] = hs[ch]; hs[ch] = u; i = ch;
                }
            }
        }
        int top_ub[4], n_top_ub = 0;
        if (k_exp > 0) {
            uint8_t used_ub[256];
            memset(used_ub, 0, (size_t)nk);
            for (int e = 0; e < k_exp && e < nk; e++) {
                int best_j = -1;
                float best_s = -1e30f;
                for (int j = 0; j < nk; j++) {
                    if (!used_ub[j] && (best_j < 0 || hs[j] > best_s || (hs[j] == best_s && hid[j] < hid[best_j]))) {
                        best_j = j; best_s = hs[j];
                    }
                }
                if (best_j >= 0) { used_ub[best_j] = 1; top_ub[n_top_ub++] = hid[best_j]; }
            }
        }
        for (int i = 1; i < nk; i++)
            for (int j = i; j > 0 && hid[j] < hid[j - 1]; j--) { int t = hid[j]; hid[j] = hid[j - 1]; hid[j - 1] = t; }
        int k_mid_need = k - nk;
        if (k_mid_need > 0) {
            int mid_id[256]; float mid_s[256];
            int nm = 0;
            const float *qmid = st->qscore_mid;
            for (int b = lo; b < hi; b++) {
                if (hid_has_sorted(hid, nk, b)) continue;
                float s = qmid[b];
                if (nm < k_mid_need) {
                    int i = nm++; mid_id[i] = b; mid_s[i] = s;
                    while (i > 0 && mid_s[i] < mid_s[(i - 1) / 2]) {
                        int t = mid_id[i]; mid_id[i] = mid_id[(i - 1) / 2]; mid_id[(i - 1) / 2] = t;
                        float u = mid_s[i]; mid_s[i] = mid_s[(i - 1) / 2]; mid_s[(i - 1) / 2] = u; i = (i - 1) / 2;
                    }
                } else if (s > mid_s[0]) {
                    int i = 0; mid_id[0] = b; mid_s[0] = s;
                    for (;;) {
                        int ch = i * 2 + 1, rr = ch + 1;
                        if (rr < nm && mid_s[rr] < mid_s[ch]) ch = rr;
                        if (ch >= nm || mid_s[i] <= mid_s[ch]) break;
                        int t = mid_id[i]; mid_id[i] = mid_id[ch]; mid_id[ch] = t;
                        float u = mid_s[i]; mid_s[i] = mid_s[ch]; mid_s[ch] = u; i = ch;
                    }
                }
            }
            for (int i = 1; i < nm; i++)
                for (int j = i; j > 0 && (mid_s[j] > mid_s[j - 1] || (mid_s[j] == mid_s[j - 1] && mid_id[j] < mid_id[j - 1])); j--) {
                    int t = mid_id[j]; mid_id[j] = mid_id[j - 1]; mid_id[j - 1] = t;
                    float u = mid_s[j]; mid_s[j] = mid_s[j - 1]; mid_s[j - 1] = u;
                }
            int take = k_mid_first < nm ? k_mid_first : nm;
            for (int i = 0; i < take && nk < k; i++) hid[nk++] = mid_id[i];
            for (int e = 0; e < n_top_ub && nk < k; e++) {
                int nb_pg = top_ub[e] + 1;
                if (nb_pg < hi && !hid_has_linear(hid, nk, nb_pg)) hid[nk++] = nb_pg;
            }
            for (int i = take; i < nm && nk < k; i++)
                if (!hid_has_linear(hid, nk, mid_id[i])) hid[nk++] = mid_id[i];
        }
    }
    for (int i = 1; i < nk; i++)   /* ascending block order (the reference token order) */
        for (int j = i; j > 0 && hid[j] < hid[j - 1]; j--) { int t = hid[j]; hid[j] = hid[j - 1]; hid[j - 1] = t; }
    if (ref_int > 1 && st->qcache_pages && layer >= 0 && layer < MAX_LAYERS) {
        int *cp = st->qcache_pages + (size_t)layer * (size_t)m->qsp;
        for (int i = 0; i < nk && i < m->qsp; i++) cp[i] = hid[i];
        st->qcache_n[layer] = nk < m->qsp ? nk : m->qsp;
        st->qcache_hi[layer] = hi;
        st->qcache_age[layer] = 1;
    }
emit_sel:;
    int sink_end = lo * KV_PAGE_TOKENS < n ? lo * KV_PAGE_TOKENS : n;
    int local_start = hi * KV_PAGE_TOKENS;
    if (local_start < sink_end) local_start = sink_end;
    if (local_start > n) local_start = n;
    int *sel = m->qsel, nn = 0;
    for (int j = 0; j < sink_end; j++) sel[nn++] = j;                                   /* sink tokens */
    for (int i = 0; i < nk; i++) for (int j = hid[i] * KV_PAGE_TOKENS; j < (hid[i] + 1) * KV_PAGE_TOKENS; j++) sel[nn++] = j;   /* the chosen pages */
    for (int j = local_start; j < n; j++) sel[nn++] = j;                                /* the recent window */
    return nn;
}
/* Wave 13 isolation: a proposal has one private slot; a full target pair
   overwrites that buffer with two private rows. Old K/V rows are immutable.
   Only complete, committed middle pages get envelopes owned by this turn. */
enum { QVA_LEGACY, QVA_PROPOSE, QVA_VERIFY, QVA_FULL };
enum { QV_SKIP = 1, QV_CAP = 128 * 1024 * 1024, QV_MAX_CTX = 262144 };
typedef struct { float score; int page; } QVRank;
struct QuestVerify {
    Model *model;
    uint64_t epoch, rewind_epoch;
    size_t stride, channels;
    int pos, limit, nlayer, npage, pages, recent, running, pending, invalid;
    int written[MAX_LAYERS];
    int seq[2], p3[2][3], draft, selected_n;
    int selected[KV_PAGE_TOKENS * (KV_PAGE_SINK + MODEL_QUEST_MAX_RECENT + MODEL_QUEST_MAX_PAGES + 1)];
    uint8_t *tail;
    uint16_t *envelopes;
    QVRank *rank;
    float *scores;
    ModelStopFn stop;
    void *stop_user;
    QuestVerifyStats statistics;
};
static uint8_t *qv_tail(QuestVerify *q, int layer, int value) {
    return q->tail + ((size_t)layer * 4u + 2u * (unsigned)value) * q->stride;
}
static uint16_t *qv_env(QuestVerify *q, int layer, int page) {
    return q->envelopes + ((size_t)layer * q->npage + (page - KV_PAGE_SINK)) * 2u * q->channels;
}
typedef struct { QuestVerify *q; const Model *m; const Layer *l; int hi; } QVScoreCtx;
static void qv_score_pages(void *user, int task, int th) {
    (void)th;
    QVScoreCtx *s=user;
    QuestVerify *q=s->q;
    const Layer *l=s->l;
    int nh=s->m->c[C_HEADS], hd=l->hd, rep=nh/l->nkv;
    int first=KV_PAGE_SINK+task*32, last=s->hi-first<32?s->hi:first+32;
    int qv_dcbox = env_bool_default("VKLLM_QV_DCBOX", 0);
    for (int b=first;b<last;++b) {
        const uint16_t *mn=qv_env(q,l->idx,b), *mx=mn+q->channels;
        float best=-INFINITY;
        for (int h=0;h<nh;++h) {
            size_t k=(size_t)(h/rep)*hd;
            const float *x=s->m->QH+(size_t)h*hd;
            float sum=0;
            if (!qv_dcbox) {
                for (int d=0;d<hd;++d)
                    sum+=x[d]*f16_to_f32(x[d]>0 ? mx[k+d] : mn[k+d]);
            } else {
                float smid=0;
                for (int d=0;d<hd;++d) {
                    float vlo=f16_to_f32(mn[k+d]), vhi=f16_to_f32(mx[k+d]);
                    sum+=x[d]*(x[d]>0 ? vhi : vlo);
                    smid+=x[d]*(vlo+vhi);
                }
                sum=0.5f*(sum+0.5f*smid);
            }
            if (isfinite(sum) && sum>best) best=sum;
        }
        q->rank[b-KV_PAGE_SINK]=(QVRank){best,b};
    }
}
static int qv_rank_order(const void *a, const void *b) {
    const QVRank *x=a,*y=b;
    if (x->score>y->score) return -1;
    if (x->score<y->score) return 1;
    return (x->page>y->page)-(x->page<y->page);
}
static int qv_select(QuestVerify *q, const Model *m, const Layer *l) {
    int hi=q->pos/KV_PAGE_TOKENS-q->recent, count=hi-KV_PAGE_SINK;
    if (count<=q->pages || count>q->npage) return QV_SKIP;
    double start=now_sec();
    int rc=0;
    for (int b=q->written[l->idx];b<hi;++b) {
        if (!(b & 31) && q->stop && q->stop(q->stop_user)) { rc=MODEL_PREFILL_CANCELLED; goto done; }
        uint16_t *mn=qv_env(q,l->idx,b),*mx=mn+q->channels;
        const uint16_t *row=(const uint16_t *)(l->kc+(size_t)b*KV_PAGE_TOKENS*q->stride);
        for (size_t i=0;i<q->channels;++i) {
            uint16_t lo=row[i], hi16=lo;
            float lov=f16_to_f32(lo), hiv=lov;
            if (!isfinite(lov)) { rc=QV_SKIP; goto done; }
            for (int t=1;t<KV_PAGE_TOKENS;++t) {
                uint16_t v=row[(size_t)t*q->channels+i];
                float a=f16_to_f32(v);
                if (!isfinite(a)) { rc=QV_SKIP; goto done; }
                if (a<lov) { lov=a;lo=v; }
                if (a>hiv) { hiv=a;hi16=v; }
            }
            mn[i]=lo;mx[i]=hi16;
        }
        q->written[l->idx]=b+1;
        ++q->statistics.envelope_pages;
    }
    QVScoreCtx c={q,m,l,hi};
    pool_run(qv_score_pages,&c,(count+31)/32);
    qsort(q->rank,(size_t)count,sizeof *q->rank,qv_rank_order);
    if (!isfinite(q->rank[q->pages-1].score)) { rc=QV_SKIP; goto done; }
    int n=0,pages[MODEL_QUEST_MAX_PAGES];
    for (int i=0;i<q->pages;++i) {
        int k=i,b=q->rank[i].page;
        while (k>0 && pages[k-1]>b) { pages[k]=pages[k-1];--k; }
        pages[k]=b;
    }
    for (int p=0;p<KV_PAGE_SINK*KV_PAGE_TOKENS;++p) q->selected[n++]=p;
    for (int i=0;i<q->pages;++i)
        for (int t=0;t<KV_PAGE_TOKENS;++t) q->selected[n++]=pages[i]*KV_PAGE_TOKENS+t;
    /* Pin every recent full page, every unfinished committed row and the
       private query's own key/value. Emitted positions are sorted and unique. */
    for (int p=hi*KV_PAGE_TOKENS;p<=q->pos;++p) q->selected[n++]=p;
    q->selected_n=n;
    q->statistics.selected_rows+=(unsigned)n;
    q->statistics.dense_rows+=(unsigned)(q->pos+1);
done:
    q->statistics.selection_s+=now_sec()-start;
    return rc;
}

static void ss_apply(Model *m, int mod, const float *x, int xs, float *y, int ys, int nout, int T);

/* LFM2 projects [B,C,X], filters B*X causally, then gates by C.
   The same absolute-position ring is used across prompt chunks and decode. */
static void shortconv(Model *m,Layer *l,int t) {
    int d=m->c[C_HIDDEN], sens=lut_is_sensitive(m);
    if (mm_needs_q8_input(m,&l->short_in,t,0,sens)) quant_rows(m->X,t,d,d,m->qa,m->qad);
    MMJob j=job(&l->short_in,t,m->X,d,m->qa,m->qad,m->QKV,3*d);
    mm_run(m, &j,1);
    LinCtx c={m,l,t};
    pool_run(lin_conv_task,&c,(d+255)/256);
    if (mm_needs_q8_input(m,&l->short_out,t,0,sens)) quant_rows(m->CORE,t,d,d,m->qa,m->qad);
    j=job(&l->short_out,t,m->CORE,d,m->qa,m->qad,m->Y,d);
    mm_run(m, &j,1);
}

#ifdef VKLLM_METAL
/* Measure each stage against the same upstream values used on the device.
   No result from this diagnostic is fed back into the model. */
static void attention_trace(const Model *m,const Layer *l,int tokens,int heads,
                            float scale,const AppleScanTrace *view) {
    if (!view->planes) return;
    int hd=l->hd, length=m->slot0+tokens;
    size_t span=view->span;
    float errors[7]={0},shared_error=0;
    int cpu_round=0,gpu_round=0,different=0;
    int at[7]={0};
    for (int t=0;t<tokens;t++) for (int h=0;h<heads;h++) {
        int slot=t*heads+h,kv=h/(heads/l->nkv),n=m->slot0+t+1;
        const float *s=view->planes+(size_t)slot*length;
        const float *query=m->QH+(size_t)slot*hd;
        const float *out=m->AO+(size_t)slot*hd;
        float peak=-1.0e30f,sum=0,acc[512]={0};
        float actualPeak=s[4*span],total=s[5*span];
        for (int j=0;j<n;j++) {
            size_t off=((size_t)j*l->nkv+kv)*l->kv_row;
            float raw=s[span+j],score=s[2*span+j],num=s[3*span+j];
            float arg=score-actualPeak;
            shared_error=fmaxf(shared_error,fabsf(attention_exp_shared(arg)-num));
            if (expf(arg)!=num) {
                float ref=(float)exp((double)arg);
                ++different;
                cpu_round+=ref==expf(arg);
                gpu_round+=ref==num;
            }
            float delta[4]={fabsf(kv_dot(KV_F16,query,l->kc+off,hd)-raw),
                fabsf(raw*scale-score),fabsf(expf(score-actualPeak)-num),fabsf(num/total-s[j])};
            for (int k=0;k<4;k++) if (delta[k]>errors[k]) {
                errors[k]=delta[k]; at[k]=slot*length+j;
            }
            if (score>peak) peak=score;
            sum+=num;
            kv_axpy(KV_F16,acc,s[j],l->vc+off,hd);
        }
        float delta[2]={fabsf(peak-actualPeak),fabsf(sum-total)};
        for (int k=0;k<2;k++) if (delta[k]>errors[4+k]) {
            errors[4+k]=delta[k]; at[4+k]=slot;
        }
        for (int j=0;j<hd;j++) if (fabsf(acc[j]-out[j])>errors[6]) {
            errors[6]=fabsf(acc[j]-out[j]); at[6]=slot*hd+j;
        }
    }
    fprintf(stderr,"EXP_ROUND differing=%d cpu_nearest=%d gpu_nearest=%d shared_error=%.9g\n",
            different,cpu_round,gpu_round,shared_error);
    fprintf(stderr,"ATTENTION_TRACE layer=%d start=%d tokens=%d heads=%d width=%d dot=%.9g scale=%.9g peak=%.9g exp=%.9g sum=%.9g normalize=%.9g value=%.9g max_indices=%d,%d,%d,%d,%d,%d,%d\n",
        l->idx,m->slot0,tokens,heads,hd,errors[0],errors[1],errors[4],errors[2],errors[5],errors[3],errors[6],
        at[0],at[1],at[4],at[2],at[5],at[3],at[6]);
}
#endif

static QMat mla_qmat_slice(const QMat *W, int64_t row0, int64_t nrows) {
    QMat out = *W;
    out.rows = nrows;
    if (W->data && row0 > 0) out.data = W->data + (size_t)row0 * W->row_bytes;
    return out;
}
static int mla_attention(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS];
    int qr = m->mla_q_rank, kvr = m->mla_kv_rank, dn = m->mla_nope, dr = m->mla_rope, vd = m->mla_v_dim;
    int lat = kvr + dr, plus1 = !model_is_gguf(m);
    const float *invf = m->inv_freq;
    if (L->mla_qa.data && qr > 0) {
        if (mm_needs_q8_input(m, &L->mla_qa, T, 0, lut_is_sensitive(m))) quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob jq = job(&L->mla_qa, T, m->X, D, m->qa, m->qad, m->mla_qa, qr);
        mm_run(m, &jq, 1);
        for (int t = 0; t < T; t++)
            rmsnorm(m->mla_qa + (size_t)t * qr, m->mla_qa + (size_t)t * qr, L->mla_qa_norm, qr, m->eps, plus1);
        if (mm_needs_q8_input(m, &L->mla_qb, T, 0, lut_is_sensitive(m))) quant_rows(m->mla_qa, T, qr, qr, m->qa, m->qad);
        MMJob jqb = job(&L->mla_qb, T, m->mla_qa, qr, m->qa, m->qad, m->mla_q, nh * (dn + dr));
        mm_run(m, &jqb, 1);
    } else {
        if (mm_needs_q8_input(m, &L->q, T, 0, lut_is_sensitive(m))) quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob jq = job(&L->q, T, m->X, D, m->qa, m->qad, m->mla_q, nh * (dn + dr));
        mm_run(m, &jq, 1);
    }
    if (mm_needs_q8_input(m, &L->mla_kva, T, 0, lut_is_sensitive(m))) quant_rows(m->X, T, D, D, m->qa, m->qad);
    MMJob jkv = job(&L->mla_kva, T, m->X, D, m->qa, m->qad, m->mla_kva, lat);
    mm_run(m, &jkv, 1);
    /* Prep latent KV cache [c_kv (normed), k_pe (interleaved RoPE)] -> FP16 L->kc */
    for (int t = 0; t < T; t++) {
        int pos = m->slot0 + t;
        int rpos = L->rp[3 * pos];
        float *row = m->mla_kva + (size_t)t * lat;
        if (L->mla_kva_norm) rmsnorm(m->tmp, row, L->mla_kva_norm, kvr, m->eps, plus1);
        else memcpy(m->tmp, row, sizeof(float) * (size_t)kvr);
        for (int i = 0; i < dr / 2; i++) {
            float f = (float)rpos * invf[i], cs = cosf(f), sn = sinf(f);
            float x0 = row[kvr + 2 * i], x1 = row[kvr + 2 * i + 1];
            m->tmp[kvr + 2 * i]     = x0 * cs - x1 * sn;
            m->tmp[kvr + 2 * i + 1] = x0 * sn + x1 * cs;
        }
        kv_store(KV_F16, L->kc + (size_t)pos * L->kv_row, m->tmp, lat);
    }
    /* Split Q into q_nope_ht[h, t, dn] and interleaved-RoPE q_pe_th[t, h, dr] */
    for (int t = 0; t < T; t++) {
        int pos = m->slot0 + t;
        int rpos = L->rp[3 * pos];
        for (int h = 0; h < nh; h++) {
            const float *src = m->mla_q + ((size_t)t * nh + h) * (dn + dr);
            memcpy(m->mla_qnope + ((size_t)h * T + t) * dn, src, sizeof(float) * dn);
            float *qr_dst = m->mla_qpe + ((size_t)t * nh + h) * dr;
            for (int i = 0; i < dr / 2; i++) {
                float f = (float)rpos * invf[i], cs = cosf(f), sn = sinf(f);
                float x0 = src[dn + 2 * i], x1 = src[dn + 2 * i + 1];
                qr_dst[2 * i]     = x0 * cs - x1 * sn;
                qr_dst[2 * i + 1] = x0 * sn + x1 * cs;
            }
        }
    }
    /* Absorb k_b per head: q_abs[h, t, kvr] = q_nope[h, t, dn] @ k_b[h]^T */
    for (int h = 0; h < nh; h++) {
        QMat kb_h = mla_qmat_slice(&L->mla_kb, (int64_t)h * kvr, kvr);
        const float *xin = m->mla_qnope + (size_t)h * T * dn;
        float *yout = m->mla_qabs + (size_t)h * T * kvr;
        if (mm_needs_q8_input(m, &kb_h, T, 0, lut_is_sensitive(m))) quant_rows(xin, T, dn, dn, m->qa, m->qad);
        MMJob jh = job(&kb_h, T, xin, dn, m->qa, m->qad, yout, kvr);
        mm_run(m, &jh, 1);
    }
    /* Causal softmax attention over FP16 latent cache */
    float scale = m->mla_scale;
    for (int t = 0; t < T; t++) {
        int pos = m->slot0 + t;
        for (int h = 0; h < nh; h++) {
            const float *qa = m->mla_qabs + ((size_t)h * T + t) * kvr;
            const float *qp = m->mla_qpe + ((size_t)t * nh + h) * dr;
            float *sc = m->tscore;
            float mx = -1e30f;
            for (int j = 0; j <= pos; j++) {
                const uint16_t *krow = (const uint16_t *)(L->kc + (size_t)j * L->kv_row);
                float dot = 0.0f;
                for (int i = 0; i < kvr; i++) dot += qa[i] * f16_to_f32(krow[i]);
                for (int i = 0; i < dr; i++) dot += qp[i] * f16_to_f32(krow[kvr + i]);
                sc[j] = dot * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            float sum = 0.0f;
            for (int j = 0; j <= pos; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            float inv_s = sum > 0.0f ? (1.0f / sum) : 0.0f;
            float *ol = m->mla_olat + ((size_t)h * T + t) * kvr;
            memset(ol, 0, sizeof(float) * kvr);
            for (int j = 0; j <= pos; j++) {
                float w = sc[j] * inv_s;
                const uint16_t *vrow = (const uint16_t *)(L->kc + (size_t)j * L->kv_row);
                for (int i = 0; i < kvr; i++) ol[i] += w * f16_to_f32(vrow[i]);
            }
        }
    }
    /* Project v_b per head and pack -> AO[t, h, vd] -> o_proj -> Y */
    for (int h = 0; h < nh; h++) {
        QMat vb_h = mla_qmat_slice(&L->mla_vb, (int64_t)h * vd, vd);
        const float *xin = m->mla_olat + (size_t)h * T * kvr;
        float *yout = m->mla_vout + (size_t)h * T * vd;
        if (mm_needs_q8_input(m, &vb_h, T, 0, lut_is_sensitive(m))) quant_rows(xin, T, kvr, kvr, m->qa, m->qad);
        MMJob jv = job(&vb_h, T, xin, kvr, m->qa, m->qad, yout, vd);
        mm_run(m, &jv, 1);
        for (int t = 0; t < T; t++)
            memcpy(m->AO + ((size_t)t * nh + h) * vd, yout + (size_t)t * vd, sizeof(float) * vd);
    }
    if (mm_needs_q8_input(m, &L->o, T, 0, lut_is_sensitive(m))) quant_rows(m->AO, T, nh * vd, nh * vd, m->qa, m->qad);
    MMJob jo = job(&L->o, T, m->AO, nh * vd, m->qa, m->qad, m->Y, D);
    mm_run(m, &jo, 1);
    return 0;
}
static int attention(Model *m, Layer *L, int T, int spill, QuestVerify *qv, int phase, int *finished) {
    if (m->mla) return mla_attention(m, L, T);
    (void)finished;
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    int IW = (ih + 1) * id, NSI = L->has_idx ? idx_slots(m) : 1;
    int qm = 1 + m->qgate;   /* q_proj rows per head: hd (Llama) or 2*hd (with the output gate) */
    int own = L->kv_src < 0;   /* Gemma 4: a layer that shares the cache of an earlier one has only q and o */
    uint8_t *fork_k=qv ? qv_tail(qv,L->idx,0) : NULL;
    uint8_t *fork_v=qv ? qv_tail(qv,L->idx,1) : NULL;
    if ((L->had_mask & HAD_BIT_ATTN_IN) && L->had_block && (D % (int)L->had_block) == 0)
        had_transform_rows(m->X, T, D, D, (int)L->had_block, had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_ATTN_IN));
    MMJob j[5]; int nj = 0;
    if (own && !L->has_idx && skip_on(m, &L->c_in, T, 0.5f * m->skip)) {   /* fused columns: q (with gate) | k | v */
        int QW = nh * hd * qm, KW = nkv * hd, O = QW + 2 * KW;
        skip_mm(m, &L->c_in, 0.5f * m->skip, m->X, D, T, m->sk_y, O);
        for (int t = 0; t < T; t++) {
            const float *r = m->sk_y + (size_t)t * O;
            memcpy(m->QP + (size_t)t * QW, r, sizeof(float) * QW);
            memcpy(m->KP + (size_t)t * KW, r + QW, sizeof(float) * KW);
            memcpy(m->VP + (size_t)t * KW, r + QW + KW, sizeof(float) * KW);
        }
    } else {
        j[nj++] = job(&L->q, T, m->X, D, m->qa, m->qad, m->QP, nh * hd * qm);
        if (own) {
            j[nj++] = job(&L->k, T, m->X, D, m->qa, m->qad, m->KP, nkv * hd);
            if (L->v.data) j[nj++] = job(&L->v, T, m->X, D, m->qa, m->qad, m->VP, nkv * hd);
        }
        if (L->has_idx) j[nj++] = job(&L->idx_qk, T, m->X, D, m->qa, m->qad, m->IDX, IW);
        if (L->attn_gate.data) j[nj++] = job(&L->attn_gate,T,m->X,D,m->qa,m->qad,m->Z,(int)L->attn_gate.rows);
#ifdef VKLLM_METAL
        if (phase==QVA_VERIFY || !direct_prompt_jobs(m,j,nj))
#endif
        {
            int ex1 = phase == QVA_VERIFY, sens = lut_is_sensitive(m);
            if (mm_needs_q8_input(m, &L->q, T, ex1, sens) ||
                (own && (mm_needs_q8_input(m, &L->k, T, ex1, sens) || mm_needs_q8_input(m, &L->v, T, ex1, sens))) ||
                (L->has_idx && mm_needs_q8_input(m, &L->idx_qk, T, ex1, sens)) ||
                (L->attn_gate.data && mm_needs_q8_input(m, &L->attn_gate, T, ex1, sens)))
                quant_rows(m->X, T, D, D, m->qa, m->qad);
            mm_run_mode(m, j,nj,-1,ex1);
        }
        if (m->ss_on && m->ss && L->idx >= 0) {   /* SoloSpec: adapter deltas on the fly (draft pass, CPU layers) */
            int *sl = m->ss->slot + L->idx * 7;
            ss_apply(m, sl[0], m->X, D, m->QP, nh * hd * qm, nh * hd * qm, T);
            if (own) {
                ss_apply(m, sl[1], m->X, D, m->KP, nkv * hd, nkv * hd, T);
                if (L->v.data) ss_apply(m, sl[2], m->X, D, m->VP, nkv * hd, nkv * hd, T);
            }
        }
        if (m->lora_active && L->idx >= 0) {
            lora_apply_cpu(m, L->idx, LORA_ROLE_ATTN_Q, m->X, D, m->QP, nh * hd * qm, nh * hd * qm, T);
            if (own) {
                lora_apply_cpu(m, L->idx, LORA_ROLE_ATTN_K, m->X, D, m->KP, nkv * hd, nkv * hd, T);
                if (L->v.data) lora_apply_cpu(m, L->idx, LORA_ROLE_ATTN_V, m->X, D, m->VP, nkv * hd, nkv * hd, T);
            }
        }
    }
    if (m->moe_stages && !m->slot0 && L==m->layers) {
        moe_stage(m,"q",T,nh*hd*qm,m->QP);
        if (own) moe_stage(m,"k",T,nkv*hd,m->KP);
        if (own && L->v.data) moe_stage(m,"v",T,nkv*hd,m->VP);
    }
    if (L->q_b) bias_rows(m->QP, nh * hd * qm, L->q_b, nh * hd * qm, T);
    if (own && L->k_b) bias_rows(m->KP, nkv * hd, L->k_b, nkv * hd, T);
    if (own && L->v_b) bias_rows(m->VP, nkv * hd, L->v_b, nkv * hd, T);
    if (m->vres && own && L->v.data) {
        size_t nv0 = (size_t)T * nkv * hd;
        if (L->idx == 0) memcpy(m->V0, m->VP, sizeof(float) * nv0);
        else if (L->has_vres) {
            float lam = L->vres_lam, c0 = 1.0f - lam;
            for (size_t i = 0; i < nv0; i++) m->VP[i] = c0 * m->VP[i] + lam * m->V0[i];
        }
    }
    float *tmp = m->tmp;
    for (int t = 0; t < T; t++) {
        int p = m->batch_decode ? m->batch_meta[4 * t + 2] : (m->slot0 + t);
        int brp[3] = {m->batch_decode ? m->batch_meta[4 * t] : 0, m->batch_decode ? m->batch_meta[4 * t] : 0, m->batch_decode ? m->batch_meta[4 * t] : 0};
        const int *p3 = m->batch_decode ? brp : (qv ? qv->p3[t] : L->rp + 3 * p);
        int kp = (L->kv_ring > 0 && !m->batch_decode) ? (p % L->kv_ring) : p;
        size_t kv_off=(size_t)(qv?t:kp)*nkv*L->kv_row;
        uint8_t *write_k=own ? (qv ? fork_k : L->kc)+kv_off : NULL;
        uint8_t *write_v=own ? (qv ? fork_v : L->vc)+kv_off : NULL;
        for (int g = 0; own && g < nkv; g++) {
            const float *kr = m->KP + (size_t)t * nkv * hd + g * hd;
            if (L->k_norm) rmsnorm(tmp, kr, L->k_norm, hd, m->eps, !model_is_gguf(m)); else memcpy(tmp, kr, sizeof(float) * hd);
            rope_l(m, L, tmp, p3);
            if (m->kvt == KV_BIPHASIC) {
                kv_store_biphasic(write_k + (size_t)g * L->kv_row, tmp, hd, g, 1);
                if (!qv) {
                    int wf = m->kv_frontier > 0 ? m->kv_frontier : KV_BIPHASIC_DEFAULT_FRONTIER;
                    int sink_n = 4, ring_n = wf > sink_n ? wf - sink_n : 1;
                    int max_p = m->batch_decode ? p : (m->slot0 + T - 1);
                    if (p < sink_n || p > max_p - ring_n) {
                        int fslot = p < sink_n ? p : (sink_n + ((p - sink_n) % ring_n));
                        size_t foff = (size_t)m->ctx * (size_t)nkv * (size_t)L->kv_row + ((size_t)fslot * (size_t)nkv + (size_t)g) * (size_t)(hd * 2);
                        store_f16((uint16_t *)(L->kc + foff), tmp, hd);
                    }
                }
            } else if (m->kvt == KV_Q8_HAD) {
                kv_store_q8_had(write_k + (size_t)g * L->kv_row, tmp, hd, g);
            } else {
                kv_store(m->kvt,write_k+(size_t)g*L->kv_row,tmp,hd);
            }
            if (!qv && L->qpb) {   /* Task 4.6.1: page envelope (before vnorm reuses tmp) and residency */
                int pg = p / KV_PAGE_TOKENS, r = p - pg * KV_PAGE_TOKENS;
                if (m->qsp > 0) {
                    float *mn = L->kmin + ((size_t)g * m->qnbl + pg) * hd;
                    float *mx = L->kmax + ((size_t)g * m->qnbl + pg) * hd;
                    if (r == 0 || L->pfill[pg] != r) { for (int i = 0; i < hd; i++) mn[i] = mx[i] = tmp[i]; }   /* the first token seeds the envelope; a mismatch means this run restarted the page */
                    else { for (int i = 0; i < hd; i++) { if (tmp[i] < mn[i]) mn[i] = tmp[i]; if (tmp[i] > mx[i]) mx[i] = tmp[i]; } }
                }
                L->pfill[pg] = r + 1;
                L->res[pg] = 1;
            }
            const float *vr = L->v.data ? m->VP + (size_t)t * nkv * hd + g * hd : kr;   /* Gemma 4 without v_proj: the value is the (un-normalised) key */
            if (L->vnorm) { rms_plain(tmp, vr, hd, m->eps); vr = tmp; }
            if (m->kvt == KV_BIPHASIC) {
                kv_store_biphasic(write_v + (size_t)g * L->kv_row, vr, hd, g, 0);
                if (!qv) {
                    int wf = m->kv_frontier > 0 ? m->kv_frontier : KV_BIPHASIC_DEFAULT_FRONTIER;
                    int sink_n = 4, ring_n = wf > sink_n ? wf - sink_n : 1;
                    int max_p = m->batch_decode ? p : (m->slot0 + T - 1);
                    if (p < sink_n || p > max_p - ring_n) {
                        int fslot = p < sink_n ? p : (sink_n + ((p - sink_n) % ring_n));
                        size_t foff = (size_t)m->ctx * (size_t)nkv * (size_t)L->kv_row + ((size_t)fslot * (size_t)nkv + (size_t)g) * (size_t)(hd * 2);
                        store_f16((uint16_t *)(L->vc + foff), vr, hd);
                    }
                }
            } else if (m->kvt == KV_Q8_HAD) {
                kv_store_q8_had(write_v + (size_t)g * L->kv_row, vr, hd, g);
            } else {
                kv_store(m->kvt,write_v+(size_t)g*L->kv_row,vr,hd);
            }
        }
        for (int h = 0; h < nh; h++) {
            float *qh = m->QH + (size_t)t * nh * hd + h * hd;
            const float *qr = m->QP + (size_t)t * nh * hd * qm + h * hd * qm;
            if (L->q_norm) rmsnorm(qh, qr, L->q_norm, hd, m->eps, !model_is_gguf(m)); else memcpy(qh, qr, sizeof(float) * hd);
            rope_l(m, L, qh, p3);
        }
        if (!L->has_idx) continue;
        /* indexer: queries, and compressed keys (mean of 4 raw keys -> norm -> RoPE at block start) */
        const float *irow = m->IDX + (size_t)t * IW;
        for (int h = 0; h < ih; h++) {
            float *iq = m->IQ + (size_t)t * ih * id + h * id;
            rmsnorm(iq, irow + h * id, L->idx_qn, id, m->eps, 1);
            rope3(m, iq, p3);
        }
        memcpy(L->idx_raw + (size_t)(p % NSI) * id, irow + ih * id, sizeof(float) * id);
        if ((p + 1) % ratio == 0) {
            int g = p / ratio;
            for (int i = 0; i < id; i++) {
                float s = 0;
                for (int r = 0; r < ratio; r++) s += L->idx_raw[(size_t)((g * ratio + r) % NSI) * id + i];
                tmp[i] = s / (float)ratio;
            }
            float *kg = L->idx_comp + (size_t)g * id;
            rmsnorm(kg, tmp, L->idx_kn, id, m->eps, 1);
            rope3(m, kg, L->rp + 3 * (g * ratio));
        }
    }
    /* Task 4.6.1: Quest selection (one decode row only), then the page spill / readback */
    /* Full target mode never selects sparse pages, even on a singleton. */
    int ql = phase==QVA_LEGACY && quest_on(m, L), QL = ql && T == 1;
    if (QL) m->qnsel[0] = quest_select(m, L);
    if (spill) {
        if (L->qpb) ssd_evict(m, L);   /* full cold pages spill; failed writes keep them resident */
        int rc = ssd_ensure(m, L, T);   /* resolve the shared owner before any attention reads */
        if (rc) return rc;
    }
    const char *shared_exp=getenv("VKLLM_SHARED_ATTENTION_EXP");
    int use_shared=shared_exp && !strcmp(shared_exp,"1");
#if defined(__APPLE__) && defined(__aarch64__)
    /* Use the Metal exponential for matching native dense Q8 attention.
       An explicit zero keeps the platform libm route for comparison. */
    if (!shared_exp || !*shared_exp)
        use_shared=weight_is_q8(L->q.type) && !model_is_gguf(m) && !qv && !QL &&
                   !L->has_idx && !L->qpb && !spill && !m->qssd && !m->qsp && phase!=QVA_VERIFY;
#endif
    AttCtx c = {.shared_exp=use_shared && m->kvt==KV_F16,.m=m,.L=L,.T=T,.quest=QL,.fork_k=fork_k,.fork_v=fork_v};
    if (phase==QVA_PROPOSE) {
        int rc=qv_select(qv,m,L);
        if (rc) return rc;
        c.fork_sel=qv->selected;c.fork_n=qv->selected_n;
    }
    if (!qv) pool_run(att_select_task, &c, T);
    ProjectionCoverage *trace = profile ? local_target(m,L) : NULL;
    double scan_start = trace ? now_sec() : 0;
#ifdef VKLLM_METAL
    /* Only initialized contiguous rows are eligible. Selection, paging,
       forks and exact verification retain the CPU reference implementation. */
    AppleScanTrace scan_trace={0};
    const char *inspect=m->apple?getenv("VKLLM_ATTENTION_TRACE"):NULL;
    float scan_scale=L->scale>0 ? L->scale : m->attn_mul/sqrtf((float)hd);
    int scanned = m->apple && !qv && !QL && !L->has_idx && !L->qpb && !spill && !L->kv_ring &&
        !m->qssd && !m->qsp && phase!=QVA_VERIFY &&
        !apple_compute_attention(m->apple,weight_is_q8(L->q.type),m->QH,L->kc,L->vc,m->AO,m->slot0,T,nh,nkv,
                                hd,m->kvt,L->kv_row,L->window,
                                scan_scale,inspect && !strcmp(inspect,"1")?&scan_trace:NULL);
    if (scanned && scan_trace.planes) attention_trace(m,L,T,nh,scan_scale,&scan_trace);
    if (scanned && m->qgate) {
        for (size_t h=0;h<(size_t)T*nh;h++)
            for (int i=0;i<hd;i++) m->AO[h*hd+i]*=sigmoidf(m->QP[h*hd*2+hd+i]);
    }
    if (!scanned)
#endif
#ifdef GROUPED_Q8_ATTENTION
    if (qv || m->batch_decode || m->kv_base_lo > 0 || !att_q8_tiles(&c, nh, trace ? &trace->work[profile->phase] : NULL))
#endif
    {
        if (trace && m->kvt == KV_Q8)
            coverage_add(&trace->work[profile->phase].q8_fallback, (uint64_t)T * nh);
        pool_run(att_head_task, &c, T * nh);
    }
    if (trace) {
        LocalPhase *w = &trace->work[profile->phase];
        w->scan_s += now_sec() - scan_start;
        coverage_add(&w->attention_rows,(unsigned)T);
        /* Match att_head_task's post-selection extent once per query,
           independent of head count and grouped vs scalar dispatch. */
        for (int t=0;t<T;t++) {
            int all = m->slot0+t+1;
            int picked = c.fork_k ? (c.fork_sel ? c.fork_n : -1) :
                         c.quest ? m->qnsel[0] : m->nsel[t];
            int actual = picked>=0 ? picked : L->window && L->window<all ? L->window : all;
            coverage_add(&w->causal,(unsigned)all);
            coverage_add(&w->visible,(unsigned)actual);
        }
    }
    if (L->attn_gate.data) {
        int gw = (int)L->attn_gate.rows;
        if (gw == nh * hd) {
            size_t tot = (size_t)T * (size_t)nh * (size_t)hd;
            for (size_t i = 0; i < tot; ++i)
                m->AO[i] *= 1.0f / (1.0f + expf(-m->Z[i]));
        } else {
            for (size_t h=0; h<(size_t)T*nh; ++h) {
                float gate=1.0f/(1.0f+expf(-m->Z[h]));
                for (int d=0; d<hd; ++d) m->AO[h*hd+d]*=gate;
            }
        }
    }
    if (L->idx >= 0 && rm_view(m)->attn_sub_norm && rm_view(m)->attn_sub_norm[L->idx]) {
        const float *sn = rm_view(m)->attn_sub_norm[L->idx];
        for (int t = 0; t < T; t++)
            rmsnorm(m->AO + (size_t)t * nh * hd, m->AO + (size_t)t * nh * hd, sn, nh * hd, m->eps, 0);
    }
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->AO, nh * hd, T, m->Y, D); bias_rows(m->Y, D, L->o_b, D, T); return 0; }
    if (m->moe_stages && !m->slot0 && L==m->layers) moe_stage(m,"attention",T,nh*hd,m->AO);
#ifdef VKLLM_METAL
    if (finished && prompt_tail(m,L,T,m->AO,nh*hd,NULL)) {
        *finished=1;
        return 0;
    }
#endif
    if ((L->had_mask & HAD_BIT_ATTN_OUT) && L->had_block && ((nh * hd) % (int)L->had_block) == 0)
        had_transform_rows(m->AO, T, nh * hd, nh * hd, (int)L->had_block, had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_ATTN_OUT));
    j[0] = job(&L->o, T, m->AO, nh * hd, m->qa, m->qad, m->Y, D);
#ifdef VKLLM_METAL
    if (phase==QVA_VERIFY || !direct_prompt_jobs(m,j,1))
#endif
    {
        if (mm_needs_q8_input(m, &L->o, T, phase == QVA_VERIFY, lut_is_sensitive(m)))
            quant_rows(m->AO, T, nh * hd, nh * hd, m->qa, m->qad);
        mm_run_mode(m, j,1,-1,phase==QVA_VERIFY);
    }
    if (m->ss_on && m->ss && L->idx >= 0) ss_apply(m, m->ss->slot[L->idx * 7 + 3], m->AO, nh * hd, m->Y, D, D, T);
    if (m->lora_active && L->idx >= 0) lora_apply_cpu(m, L->idx, LORA_ROLE_ATTN_O, m->AO, nh * hd, m->Y, D, D, T);
    bias_rows(m->Y, D, L->o_b, D, T);
    return 0;
}

/* ------------------------------------------------------------------ MLP
   Mixture of experts: a router scores 256 experts per token and keeps the best 8; only
   those 8 small networks (plus one always-on shared expert) run. All selected experts
   of the layer are computed in one parallel step: first every expert's gate/up rows,
   then every expert's down rows, then a weighted sum.
   Dense (smaller models): one SwiGLU MLP. */
/* ---- Dense input importance (QDIMAT01, independent of expert QIMAT01).
   Method 1: native CPU text prefill, raw windows reset to position zero; each
   real projection input contributes x^2 along input columns before quantizing.
   Gate/up use the same physical input. Store one shared accumulator but write
   two records for the two exact directory names, even if their bytes alias.
   Transposed column-skip copies, MTP, shared/routed experts and other tensors
   are not covered; the dense collector does not populate inferred records. */
enum { DIM_MAX_WINDOWS = 512, DIM_MIN_WINDOW = 16, DIM_MAX_WINDOW = 2048,
       DIM_MAX_COLS = 65536, DIM_MAX_BYTES = 32*1024*1024 };
typedef struct {
    const VkllmTensor *tensor[3];
    double *sums;
    uint64_t count;
} DenseImatrixLayer;
struct DenseImatrix {
    uint8_t sha256[32];
    uint64_t file_size, expected;
    unsigned window, windows, done, records;
    int invalid;
#ifndef _WIN32
    struct stat mapped_stamp;
#endif
    DenseImatrixLayer layer[MAX_LAYERS];
};

static int dim_stable(const Model *m, const DenseImatrix *s) {
#ifdef _WIN32
    /* map_file's FILE_SHARE_READ keeps writers out for this live file handle. */
    return m->mf.size==s->file_size;
#else
    struct stat now;
    if (fstat(m->mf.fd,&now) || !S_ISREG(now.st_mode) || now.st_size<0 ||
        (uint64_t)now.st_size!=s->file_size || now.st_dev!=s->mapped_stamp.st_dev ||
        now.st_ino!=s->mapped_stamp.st_ino) return 0;
#ifdef __APPLE__
#define DIM_MTIME st_mtimespec
#define DIM_CTIME st_ctimespec
#else
#define DIM_MTIME st_mtim
#define DIM_CTIME st_ctim
#endif
    return now.DIM_MTIME.tv_sec==s->mapped_stamp.DIM_MTIME.tv_sec &&
           now.DIM_MTIME.tv_nsec==s->mapped_stamp.DIM_MTIME.tv_nsec &&
           now.DIM_CTIME.tv_sec==s->mapped_stamp.DIM_CTIME.tv_sec &&
           now.DIM_CTIME.tv_nsec==s->mapped_stamp.DIM_CTIME.tv_nsec;
#undef DIM_MTIME
#undef DIM_CTIME
#endif
}

/* Standard SHA-256 over the exact bytes of the file used by model_load.
   No pointer, path, model name or truncated fingerprint stands for identity.
   This extra full scan is calibration-only. */
static uint32_t dim_rotr(uint32_t x, unsigned b) { return (x >> b) | (x << (32-b)); }
static void dim_sha_block(uint32_t h[8], const uint8_t p[64]) {
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t w[64], a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], z=h[7];
    for (unsigned i=0;i<16;i++) {
        const uint8_t *v=p+4*i;
        w[i]=(uint32_t)v[0]<<24|(uint32_t)v[1]<<16|(uint32_t)v[2]<<8|v[3];
    }
    for (unsigned i=16;i<64;i++) {
        uint32_t x=w[i-15], y=w[i-2];
        w[i]=w[i-16]+(dim_rotr(x,7)^dim_rotr(x,18)^(x>>3))+w[i-7]+(dim_rotr(y,17)^dim_rotr(y,19)^(y>>10));
    }
    for (unsigned i=0;i<64;i++) {
        uint32_t t=z+(dim_rotr(e,6)^dim_rotr(e,11)^dim_rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
        uint32_t v=(dim_rotr(a,2)^dim_rotr(a,13)^dim_rotr(a,22))+((a&b)^(a&c)^(b&c));
        z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+v;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;
}
int model_sha256(const MappedFile *mf, uint8_t out[32], ModelStopFn stop, void *user) {
    if (!mf->base || !mf->size || mf->size > SIZE_MAX || mf->size > UINT64_MAX/8) return -1;
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    size_t n=(size_t)mf->size, i=0;
    for (; n-i>=64; i+=64) {
        if (!(i&((1u<<20)-1)) && stop && stop(user)) return MODEL_PREFILL_CANCELLED;
        dim_sha_block(h,mf->base+i);
    }
    uint8_t pad[128]={0};
    size_t r=n-i, last=r<56?64:128;
    memcpy(pad,mf->base+i,r);pad[r]=0x80;
    for (unsigned j=0;j<8;j++) pad[last-1-j]=(uint8_t)((mf->size*8)>>(8*j));
    dim_sha_block(h,pad);
    if (last==128) dim_sha_block(h,pad+64);
    for (unsigned j=0;j<32;j++) out[j]=(uint8_t)(h[j/4]>>(24-8*(j%4)));
    return stop && stop(user) ? MODEL_PREFILL_CANCELLED : 0;
}
static const VkllmTensor *dim_find(const Model *m, int layer, const char *suffix,
                                  const QMat *q, int rows, int cols) {
    char name[96];
    snprintf(name,sizeof name,"layers.%d.mlp.%s_proj.weight",layer,suffix);
    const VkllmTensor *found=NULL;
    for (int i=0;i<m->ndir;i++) {
        const VkllmTensor *t=&m->dir[i];
        if (strncmp(t->name,name,sizeof name)) continue;
        if (found) return NULL;
        found=t;
    }
    if (!found || found->ndim!=2 || rows<1 || cols<1 || cols>DIM_MAX_COLS ||
        found->shape[0]!=(uint64_t)rows || found->shape[1]!=(uint64_t)cols ||
        q->rows!=rows || q->cols!=cols || found->type!=(unsigned)q->type ||
        !q->row_bytes || found->nbytes/q->row_bytes!=(uint64_t)rows ||
        found->nbytes%q->row_bytes || found->offset>m->mf.size ||
        found->nbytes>m->mf.size-found->offset || q->data!=m->mf.base+found->offset) return NULL;
    switch (weight_rp_base(q->type)) {
    case WT_F32: break;
    case WT_Q3: case WT_Q2A: if (cols%256) return NULL; break;
    case WT_Q4: case WT_Q8: case WT_IQ4NL: case WT_KF4: case WT_TQ2: if (cols%QBLOCK) return NULL; break;
    default: return NULL; /* vision F16 is not a native dense forward type */
    }
    return found;
}
void model_dense_imatrix_end(Model *m) {
    DenseImatrix *s=rm_store(m)->dense_imatrix;
    if (!s) return;
    rm_store(m)->dense_imatrix=NULL;
    for (int l=0;l<MAX_LAYERS;l++) free(s->layer[l].sums);
    free(s);
}
int model_dense_imatrix_begin(Model *m, int window, int windows, ModelStopFn stop, void *user) {
    if (stop && stop(user)) return MODEL_PREFILL_CANCELLED;
    int family=m->c[C_FAMILY];
    if (rm_store(m)->dense_imatrix || model_is_gguf(m) || model_is_dense_pilot(m) || m->ink || m->gpu || m->qsp || m->qssd || m->skip ||
        m->ss || m->mtp.on || m->df.present || m->cvec_buf || m->kvt!=KV_F16 ||
        window<DIM_MIN_WINDOW || window>DIM_MAX_WINDOW || window>m->ctx ||
        windows<1 || windows>DIM_MAX_WINDOWS || m->pos || m->ndir<1 || m->ndir>65536 ||
        (family!=FAMILY_QWEN4 && family!=FAMILY_QWEN35 && family!=FAMILY_MINICPM5 && family!=FAMILY_LLAMA) ||
        m->c[C_LAYERS]<1 || m->c[C_LAYERS]>MAX_LAYERS || sizeof(double)!=8 ||
        DBL_MANT_DIG!=53 || DBL_MAX_EXP!=1024)
        return -1;
    DenseImatrix *s=calloc(1,sizeof *s);
    if (!s) return -1;
    rm_store(m)->dense_imatrix=s;
    s->window=(unsigned)window;s->windows=(unsigned)windows;
    s->expected=(uint64_t)window*(unsigned)windows;
    s->file_size=m->mf.size;
#ifndef _WIN32
    if (fstat(m->mf.fd,&s->mapped_stamp) || !dim_stable(m,s)) goto fail;
#endif
    size_t bytes=64;
    for (int l=0;l<m->c[C_LAYERS];l++) {
        const Layer *L=&m->layers[l];
        if (L->moe) continue;
        DenseImatrixLayer *dl=&s->layer[l];
        int d=m->c[C_HIDDEN], i=L->inter;
        dl->tensor[0]=dim_find(m,l,"gate",&L->mlp_gate,i,d);
        dl->tensor[1]=dim_find(m,l,"up",&L->mlp_up,i,d);
        dl->tensor[2]=dim_find(m,l,"down",&L->mlp_down,d,i);
        if (!dl->tensor[0] || !dl->tensor[1] || !dl->tensor[2]) goto fail;
        size_t nw=(size_t)d*2+(size_t)i, span=3*120+nw*8;
        if (span>DIM_MAX_BYTES-bytes) goto fail;
        bytes+=span;
        dl->sums=calloc((size_t)d+i,sizeof *dl->sums);
        if (!dl->sums) goto fail;
        s->records+=3;
    }
    if (!s->records) goto fail;
    int rc=model_sha256(&m->mf,s->sha256,stop,user);
    if (!rc && dim_stable(m,s)) return 0;
    model_dense_imatrix_end(m);
    return rc ? rc : -1;
fail:
    model_dense_imatrix_end(m);
    return -1;
}
static void dim_collect(DenseImatrix *s, const Model *m, const Layer *L, int T, int d, int i) {
    if (s->invalid) return;
    int l=L->idx;
    if (l<0 || l>=m->c[C_LAYERS] || L!=&m->layers[l]) { s->invalid=1;return; }
    DenseImatrixLayer *dl=&s->layer[l];
    if (!dl->sums || (uint64_t)d!=dl->tensor[0]->shape[1] || (uint64_t)i!=dl->tensor[2]->shape[1] ||
        T<1 || dl->count>s->expected || (uint64_t)T>s->expected-dl->count) { s->invalid=1;return; }
    for (int t=0;t<T;t++) {
        const float *x=m->X+(size_t)t*d, *a=m->Hs+(size_t)t*i;
        for (int j=0;j<d;j++) { double v=x[j]; dl->sums[j]+=v*v; }
        for (int j=0;j<i;j++) { double v=a[j]; dl->sums[d+j]+=v*v; }
    }
    dl->count+=(unsigned)T;
}
int model_dense_imatrix_feed(Model *m, const int *tokens, ModelStopFn stop, void *user) {
    DenseImatrix *s=rm_store(m)->dense_imatrix;
    if (!s || s->invalid || s->done>=s->windows || !tokens) return -1;
    model_reset(m);
    int rc=model_prefill_mm(m,tokens,(int)s->window,NULL,NULL,NULL,NULL,stop,user);
    if (rc || !dim_stable(m,s)) { s->invalid=1;return rc ? rc : -1; }
    ++s->done;
    uint64_t want=(uint64_t)s->done*s->window;
    for (int l=0;l<m->c[C_LAYERS];l++) {
        DenseImatrixLayer *dl=&s->layer[l];
        if (dl->sums && dl->count!=want) s->invalid=1;
    }
    if (s->invalid) return -1;
    return 0;
}
static void dim_le(uint8_t *p, uint64_t v, unsigned n) {
    for (unsigned i=0;i<n;i++,v>>=8) p[i]=(uint8_t)v;
}
static int dim_write(FILE *f, const Model *m, const DenseImatrix *s, ModelStopFn stop, void *user) {
    uint8_t h[64]={0};
    memcpy(h,"QDIMAT01",8);dim_le(h+8,1,4);dim_le(h+12,s->records,4);
    dim_le(h+16,s->file_size,8);memcpy(h+24,s->sha256,32);
    dim_le(h+56,s->window,4);dim_le(h+60,s->windows,4);
    if (fwrite(h,1,sizeof h,f)!=sizeof h) return -1;
    for (int l=0;l<m->c[C_LAYERS];l++) {
        const DenseImatrixLayer *dl=&s->layer[l];
        if (!dl->sums) continue;
        if (dl->count!=s->expected) return -1;
        for (int j=0;j<3;j++) {
            if (stop && stop(user)) return MODEL_PREFILL_CANCELLED;
            const VkllmTensor *t=dl->tensor[j];
            uint8_t r[120]={0};
            memcpy(r,t->name,strlen(t->name));dim_le(r+96,t->shape[0],4);dim_le(r+100,t->shape[1],4);
            dim_le(r+104,1,4);  /* axis 1 = columns; 108..111 reserved zero */
            dim_le(r+112,dl->count,8);
            if (fwrite(r,1,sizeof r,f)!=sizeof r) return -1;
            const double *v=dl->sums+(j==2 ? dl->tensor[0]->shape[1] : 0);
            for (size_t c=0;c<t->shape[1];) {
                uint8_t block[4096];size_t count=(size_t)t->shape[1]-c;
                if (count>sizeof block/8) count=sizeof block/8;
                for (size_t i=0;i<count;i++) {
                    double a=v[c+i];uint64_t bits;
                    if (!isfinite(a) || a<0) return -1;
                    memcpy(&bits,&a,8);dim_le(block+i*8,bits,8);
                }
                if (fwrite(block,8,count,f)!=count) return -1;
                c+=count;
            }
        }
    }
    return 0;
}

int model_dense_imatrix_write(Model *m, const char *path, ModelStopFn stop, void *user) {
    const DenseImatrix *s=rm_store(m)->dense_imatrix;
    if (!s || s->invalid || s->done!=s->windows || !path || !*path || !dim_stable(m,s)) return -1;
    if (stop && stop(user)) return MODEL_PREFILL_CANCELLED;
    int rc=-1;
#ifdef _WIN32
    /* Do not let an alternate data stream modify an existing file. */
    const char *colon=strchr(path,':');
    if (colon && (colon!=path+1 || strchr(colon+1,':') || (colon[1]!='\\' && colon[1]!='/'))) return -1;
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,NULL,0);
    if (n<1 || n>32700) return -1;
    wchar_t *dst=calloc((size_t)n+64,sizeof *dst);
    wchar_t *tmp=calloc((size_t)n+64,sizeof *tmp);
    if (dst && tmp && MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,dst,n)) {
        static volatile LONG seq;
        HANDLE h=INVALID_HANDLE_VALUE;
        for (int attempt=0;attempt<32 && h==INVALID_HANDLE_VALUE;attempt++) {
            if (swprintf(tmp,(size_t)n+64,L"%ls.dim-%lu-%lu.tmp",dst,(unsigned long)GetCurrentProcessId(),
                         (unsigned long)InterlockedIncrement(&seq))<0) break;
            h=CreateFileW(tmp,GENERIC_WRITE,0,NULL,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
            if (h==INVALID_HANDLE_VALUE && GetLastError()!=ERROR_FILE_EXISTS) break;
        }
        if (h!=INVALID_HANDLE_VALUE) {
            int fd=_open_osfhandle((intptr_t)h,_O_BINARY|_O_WRONLY);
            if (fd<0) CloseHandle(h);
            else {
                FILE *f=_fdopen(fd,"wb");
                if (!f) _close(fd);
                else {
                    rc=dim_write(f,m,s,stop,user);
                    if (!rc && (fflush(f) || _commit(fd))) rc=-1;
                    if (fclose(f) && !rc) rc=-1;
                }
            }
            if (!rc && stop && stop(user)) rc=MODEL_PREFILL_CANCELLED;
            /* Publish by one no-replace rename. Stops observed before this
               boundary abort; after publication the artifact is complete. */
            if (!rc && !MoveFileExW(tmp,dst,MOVEFILE_WRITE_THROUGH)) rc=-1;
            if (rc) DeleteFileW(tmp);
        }
    }
    free(tmp);free(dst);
#else
    size_t n=strlen(path);
    if (n>SIZE_MAX-20) return -1;
    char *tmp=malloc(n+20);
    if (!tmp) return -1;
    snprintf(tmp,n+20,"%s.dim-XXXXXX",path);
    int fd=mkstemp(tmp);
    if (fd>=0) {
        FILE *f=fdopen(fd,"wb");
        if (!f) close(fd);
        else {
            rc=dim_write(f,m,s,stop,user);
            if (!rc && (fflush(f) || fsync(fd))) rc=-1;
            if (fclose(f) && !rc) rc=-1;
        }
        if (!rc && !dim_stable(m,s)) rc=-1;
        if (!rc && stop && stop(user)) rc=MODEL_PREFILL_CANCELLED;
        /* Hard-link within the same directory, never replace a destination.
           If the filesystem cannot link, fail closed rather than overwrite. */
        if (!rc && link(tmp,path)) rc=-1;
        unlink(tmp);
    }
    free(tmp);
#endif
    return rc;
}

static void dense_mlp(Model *m, Layer *L, int T, int exact_nt1) {
    int D = m->c[C_HIDDEN], I = L->inter ? L->inter : m->c[C_INTER];
    int relu2 = (m->c[C_FAMILY] == FAMILY_LLAMA) && ((m->c[C_G_FLAGS] & 16) != 0);
    const float *ffn_sn = (L->idx >= 0 && rm_view(m)->ffn_sub_norm) ? rm_view(m)->ffn_sub_norm[L->idx] : NULL;
    MMJob j[2];
    const float *pair=m->GU, *down_input=m->Hs;
#ifdef VKLLM_METAL
    if (m->apple && !m->apple_head_only && T>=8 && !exact_nt1 && !profile && !m->ss_on && !m->lora_active &&
        !m->gelu && !relu2 && !ffn_sn && !L->gate_b && !L->up_b && !L->down_b && !rm_store(m)->dense_imatrix &&
        !skip_on(m,&L->c_gu,T,0.5f*m->skip) && !skip_on(m,&L->c_down,T,m->skip) &&
        apple_compute_prompt_mlp(m->apple,&L->mlp_gate,&L->mlp_up,&L->mlp_down,m->X,m->Y,T,D,I,NULL)) return;
    int activated=0;
#endif
    if ((L->had_mask & HAD_BIT_MLP_IN) && L->had_block && (D % (int)L->had_block) == 0)
        had_transform_rows(m->X, T, D, D, (int)L->had_block, had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_MLP_IN));
    if (skip_on(m, &L->c_gu, T, 0.5f * m->skip)) skip_mm(m, &L->c_gu, 0.5f * m->skip, m->X, D, T, m->GU, 2 * I);
    else {
        if (mm_needs_q8_input(m, &L->mlp_gate, T, exact_nt1, lut_is_sensitive(m)) ||
            mm_needs_q8_input(m, &L->mlp_up, T, exact_nt1, lut_is_sensitive(m)))
            quant_rows(m->X, T, D, D, m->qa, m->qad);
#ifdef VKLLM_METAL
        /* Consume borrowed outputs before the next Metal dispatch. Bypass
           consumers that require writable, persistent or instrumented GU. */
        if (m->apple && !exact_nt1 && !m->ss_on && !m->lora_active && !relu2 && !ffn_sn && !L->gate_b && !L->up_b &&
            !rm_store(m)->dense_imatrix && weight_is_q8(L->mlp_gate.type) && weight_is_q8(L->mlp_up.type)) {
            int silu=!m->gelu;
            const float *shared=apple_compute_pair(m->apple,&L->mlp_gate,&L->mlp_up,
                                                   m->qa,m->qad,m->X,T,D,I,&silu);
            if (shared) { pair=shared; activated=silu; }
        }
        if (pair==m->GU)
#endif
        {
            j[0] = job(&L->mlp_gate, T, m->X, D, m->qa, m->qad, m->GU, 2 * I);
            j[1] = job(&L->mlp_up, T, m->X, D, m->qa, m->qad, m->GU + I, 2 * I);
            mm_run_mode(m, j,2,-1,exact_nt1);
            if (m->ss_on && m->ss && L->idx >= 0) {   /* SoloSpec: adapter deltas on the fly (draft pass, CPU layers) */
                int *sl = m->ss->slot + L->idx * 7;
                ss_apply(m, sl[4], m->X, D, m->GU, 2 * I, I, T);
                ss_apply(m, sl[5], m->X, D, m->GU + I, 2 * I, I, T);
            }
            if (m->lora_active && L->idx >= 0) {
                lora_apply_cpu(m, L->idx, LORA_ROLE_MLP_GATE, m->X, D, m->GU, 2 * I, I, T);
                lora_apply_cpu(m, L->idx, LORA_ROLE_MLP_UP, m->X, D, m->GU + I, 2 * I, I, T);
            }
        }
    }
    bias_rows(m->GU, 2 * I, L->gate_b, I, T);
    bias_rows(m->GU + I, 2 * I, L->up_b, I, T);
#ifdef VKLLM_METAL
    if (activated) {
        /* Native Q8 down uses only the packed activation after quant_rows.
           Other formats can still need floats during the next dispatch. */
        if (L->mlp_down.type==WT_Q8 && !skip_on(m,&L->c_down,T,m->skip))
            down_input=pair;
        else memcpy(m->Hs,pair,(size_t)T*I*sizeof(float));
    } else if (!m->apple || exact_nt1 || relu2 || ffn_sn ||
        apple_compute_gate(m->apple,weight_is_q8(L->mlp_gate.type),pair,m->Hs,T,I,m->gelu))
#endif
    for (int t = 0; t < T; t++) {
        const float *g = pair + (size_t)t * 2 * I;
        float *h = m->Hs + (size_t)t * I;
        if (relu2) {
            for (int i = 0; i < I; i++) {
                float gi = g[i] > 0.0f ? g[i] : 0.0f;
                h[i] = (gi * gi) * g[I + i];
            }
        } else if (m->gelu) {
            for (int i = 0; i < I; i++) h[i] = gelu_tanhf(g[i]) * g[I + i];
        } else {
            for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
        }
    }
    if (ffn_sn) {
        for (int t = 0; t < T; t++)
            rmsnorm(m->Hs + (size_t)t * I, m->Hs + (size_t)t * I, ffn_sn, I, m->eps, 0);
    }
    DenseImatrix *di=rm_store(m)->dense_imatrix;
    if (di) dim_collect(di,m,L,T,D,I);
    if ((L->had_mask & HAD_BIT_MLP_DOWN) && L->had_block && (I % (int)L->had_block) == 0) {
        had_transform_rows(m->Hs, T, I, I, (int)L->had_block, had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_MLP_DOWN));
        down_input = m->Hs;
    }
    if (skip_on(m, &L->c_down, T, m->skip)) { skip_mm(m, &L->c_down, m->skip, m->Hs, I, T, m->Y, D); bias_rows(m->Y, D, L->down_b, D, T); return; }
    if (mm_needs_q8_input(m, &L->mlp_down, T, exact_nt1, lut_is_sensitive(m)))
        quant_rows(down_input, T, I, I, m->qb, m->qbd);
    j[0] = job(&L->mlp_down, T, down_input==m->Hs ? m->Hs : NULL, I, m->qb, m->qbd, m->Y, D);
    mm_run_mode(m, j,1,-1,exact_nt1);
    if (m->ss_on && m->ss && L->idx >= 0) ss_apply(m, m->ss->slot[L->idx * 7 + 6], m->Hs, I, m->Y, D, D, T);
    if (m->lora_active && L->idx >= 0) lora_apply_cpu(m, L->idx, LORA_ROLE_MLP_DOWN, m->Hs, I, m->Y, D, D, T);
    bias_rows(m->Y, D, L->down_b, D, T);
}
/* ---- imatrix: squared expert inputs, per layer and expert */
static struct { int on, NL, E, D, MI; float *gu, *dn; int64_t *cnt; } g_im;
void model_imatrix_begin(Model *m) {
    g_im.NL = m->c[C_LAYERS]; g_im.E = m->c[C_EXPERTS]; g_im.D = m->c[C_HIDDEN]; g_im.MI = m->c[C_MOE_INTER];
    size_t ne = (size_t)g_im.NL * g_im.E;
    g_im.gu = (float *)calloc(ne * g_im.D, sizeof(float)); g_im.dn = (float *)calloc(ne * g_im.MI, sizeof(float));
    g_im.cnt = (int64_t *)calloc(ne, sizeof(int64_t));
    g_im.on = g_im.gu && g_im.dn && g_im.cnt;
}
int model_imatrix_write(const Model *m, const char *path) {
    (void)m;
    FILE *f = fopen(path, "wb");
    if (!f || !g_im.on) return -1;
    int hdr[4] = {g_im.NL, g_im.E, g_im.D, g_im.MI};
    fwrite("QIMAT01\0", 1, 8, f); fwrite(hdr, 4, 4, f);
    for (int l = 0; l < g_im.NL; l++)
        for (int e = 0; e < g_im.E; e++) {
            size_t i = (size_t)l * g_im.E + e;
            fwrite(&g_im.cnt[i], 8, 1, f); fwrite(g_im.gu + i * g_im.D, 4, g_im.D, f); fwrite(g_im.dn + i * g_im.MI, 4, g_im.MI, f);
        }
    return fclose(f);
}
static void imatrix_add(Model *m, const Layer *L, int NA, int IM) {
    int D = g_im.D, MI = g_im.MI, layer = (int)(L - m->layers);
    for (int e = 0; e < g_im.E; e++) {
        size_t i = (size_t)layer * g_im.E + e;
        for (int s = m->ex_start[e]; s < m->ex_start[e] + m->ex_count[e] && s < NA; s++) {
            const float *x = m->X + (size_t)m->slot_tok[s] * D, *h = m->Hs + (size_t)s * IM;
            float *a = g_im.gu + i * D, *b = g_im.dn + i * MI;
            for (int c = 0; c < D; c++) a[c] += x[c] * x[c];
            for (int c = 0; c < MI; c++) b[c] += h[c] * h[c];
            g_im.cnt[i]++;
        }
    }
}
#if VKLLM_EXPERIMENT_MOE_INPUT_REUSE
static int mm_uses_quantized_input(int type) {
    switch (weight_rp_base(type)) {
    case WT_Q8: case WT_Q4: case WT_Q2: case WT_Q3: case WT_Q2A: case WT_IQ4NL: case WT_KF4: case WT_TQ2:
        return 1;
    default: return 0;
    }
}
#endif
/* Private, same-build comparison stream. Kept out of the service and normal
   forwards. Capture at the router boundary, before any expert reordering. */
typedef struct MoeTrace {
    FILE *f;
    int record, fixed, failed, stopped, calls;
    size_t bytes;
    float *ref;
    float *input;
    int input_width;
    double *hc;
    size_t hc_stride;
} MoeTrace;

int moe_trace_begin(Model *m, const char *mode, const char *path) {
    int record=!strcmp(mode,"record"), fixed=!strcmp(mode,"fixed") ? 1 : !strcmp(mode,"ids") ? 2 : 0;
    const char *v=getenv("VKLLM_MOE_STAGES");
    int stages=v && !strcmp(v,"1");
    const char *h=getenv("VKLLM_MOE_HC");
    int hc=stages && h && !strcmp(h,"1");
    int rank=m->c[C_HC_RANK];
    if (hc && (m->HCn<2 || rank<1 || rank>MOE_STAGE_WIDTH ||
               (int64_t)m->HCn*m->c[C_HIDDEN]!=m->W)) return -1;
    if ((fixed==2 && !stages) || (stages && (!m->layers[0].moe || m->skip ||
        m->c[C_ROUTER] || m->c[C_EXPERTS]<=m->c[C_TOPK] ||
        m->c[C_EXPERTS]>MOE_STAGE_WIDTH || (!record && !m->hc_work && (m->gpu_first!=0 || m->gpu_last!=m->c[C_LAYERS]))))) return -1;
    if (!path || !*path || (!record && !fixed && strcmp(mode,"compare")) ||
        m->moe_trace || m->c[C_EXPERTS]<=0 || m->c[C_TOPK]<1 || m->c[C_TOPK]>64 ||
        m->W<=0 || m->W>65536 || m->c[C_HIDDEN]<1 || m->c[C_HIDDEN]>m->W ||
        m->loopres || m->ink || (record && m->gpu) ||
        (!record && !m->gpu && !(hc && m->hc_work && !fixed))) return -1;
    for (int l=0;l<m->c[C_LAYERS];l++)
        if (m->layers[l].moe && m->layers[l].gpu_experts) return -1;
    MoeTrace *p=calloc(1,sizeof *p);
    if (!p) return -1;
    p->record=record; p->fixed=fixed;
    p->ref=malloc((stages ? 2u*MOE_STAGE_WIDTH : (size_t)m->W)*sizeof(float));
    if (hc) {
        p->hc_stride=2u*(m->W+rank+m->HCn)+m->c[C_HIDDEN];
        p->hc=calloc(MOE_STAGE_ROWS*p->hc_stride,sizeof(double));
    }
    if (!p->ref || (hc && !p->hc) || !(p->f=fopen_utf8(path,record?"wbx":"rb"))) {
        free(p->hc); free(p->ref); free(p); return -1;
    }
    m->moe_trace=p;
    m->moe_stages=stages;
    m->moe_hc=hc;
    if (hc) {
        const HyperConn *a=&m->layers[0].attn_hc;
        fprintf(stderr,"MOE_HC_INFO reference=fp64_stored_weights rank=%d down=%d up=%d inj=%d\n",
                rank,a->down.type,a->up.type,a->inj.type);
    }
    if (stages) {
        p->input=p->ref+MOE_STAGE_WIDTH;
        fprintf(stderr,"MOE_STAGE layer=0 kind=%s hidden=%d streams=%d nk=%d nv=%d dk=%d dv=%d conv=%d ple=%d\n",
            m->layers[0].full?"attention":"deltanet",m->c[C_HIDDEN],m->HCn,m->c[C_LIN_NK],m->c[C_LIN_NV],
            m->c[C_LIN_DK],m->c[C_LIN_DV],m->c[C_CONV_K],m->c[C_PLE_LAYER]);
    }
    fprintf(stderr,"MOE_TRACE mode=%s boundary=post-attention-before-experts\n",mode);
    return 0;
}
int moe_trace_end(Model *m) {
    MoeTrace *p=m->moe_trace;
    int bad=fclose(p->f)!=0 || p->failed || !p->calls;
    fprintf(stderr,"MOE_TRACE end=%s calls=%d bytes=%zu prefix_ended=%d\n",
            bad?"failed":"ok",p->calls,p->bytes,p->stopped);
    m->moe_trace=NULL; m->moe_stages=0; m->moe_hc=0;
    free(p->hc);
    free(p->ref); free(p);
    return bad ? -1 : 0;
}
static int trace_block(MoeTrace *p, const void *src, void *dst, size_t bytes) {
    if (bytes>256u*1024*1024-p->bytes) return -1;
    p->bytes+=bytes;
    if (p->record) return fwrite(src,1,bytes,p->f)==bytes ? 0 : -1;
    return fread(dst,1,bytes,p->f)==bytes ? 0 : -1;
}
typedef struct { double err, ref, peak; } TraceError;
static int trace_vector(MoeTrace *p,const float *x,int n,TraceError *e) {
    if (trace_block(p,x,p->ref,(size_t)n*sizeof(float))) return -1;
    for (int i=0;i<n;i++) {
        if (!isfinite(x[i])) return -1;
        if (p->record) continue;
        double y=p->ref[i], d=x[i]-y;
        if (!isfinite(y)) return -1;
        e->err+=d*d; e->ref+=y*y;
        if (fabs(d)>e->peak) e->peak=fabs(d);
    }
    return 0;
}
static void trace_pairs(const char *name,const int *ids,const float *w,int k) {
    fprintf(stderr," %s=",name);
    for (int j=0;j<k;j++) fprintf(stderr,"%s%d:%.8g",j?",":"",ids[j],w[j]);
}
/* Evaluate the entire first mixer without feeding backend intermediates back
   into the reference. Weights are decoded from the loaded model. */
static int hc_ref_mm(const QMat *a,int n,int rows,const double *x,double *y,float *w) {
    int bt = weight_rp_base(a->type);
    if (!a->data || a->cols!=n || a->rows!=rows ||
        (bt!=WT_F32 && bt!=WT_F16 && bt!=WT_Q4 &&
         bt!=WT_Q8 && bt!=WT_IQ4NL && bt!=WT_KF4)) return -1;
    for (int j=0;j<rows;j++) {
        dequant_row(a,j,w);
        double sum=0;
        for (int i=0;i<n;i++) sum+=(double)w[i]*x[i];
        if (!isfinite(sum)) return -1;
        y[j]=sum;
    }
    return 0;
}
static double hc_ref_sigmoid(double x) {
    double e=exp(-fabs(x));
    return (x>=0 ? 1.0 : e)/(1.0+e);
}
static int hc_evidence(Model *m,const char *name,int t,int width,const float *v) {
    MoeTrace *p=m->moe_trace;
    const HyperConn *a=&m->layers[0].attn_hc;
    int d=m->c[C_HIDDEN], h=m->HCn, w=m->W, r=m->c[C_HC_RANK];
    double *norm=p->hc+t*p->hc_stride, *down=norm+w, *raw=down+r;
    double *mid=raw+h, *up=mid+r, *mixed=up+w, *inj=mixed+d;
    if (!strcmp(name,"input")) {
        if (width!=w || !a->norm || (!p->record && memcmp(v,p->ref,(size_t)w*sizeof(float)))) return -1;
        for (int s=0;s<h;s++) {
            double ss=0;
            for (int j=s*d;j<(s+1)*d;j++) ss+=(double)v[j]*v[j];
            double inv=1.0/sqrt(ss/d+(double)m->eps);
            for (int j=s*d;j<(s+1)*d;j++) norm[j]=v[j]*inv*(1.0+a->norm[j]);
        }
        /* The projection probe's input scratch is idle until hc_norm. */
        if (hc_ref_mm(&a->down,w,r,norm,down,p->input) ||
            hc_ref_mm(&a->inj,w,h,norm,raw,p->input)) return -1;
        for (int j=0;j<r;j++) mid[j]=(down[j]/h)*hc_ref_sigmoid(down[j]/h);
        if (hc_ref_mm(&a->up,r,w,mid,up,p->input)) return -1;
        for (int s=0;s<h;s++) inj[s]=2*hc_ref_sigmoid(raw[s]/h);
        for (int i=0;i<d;i++) {
            double sum=0;
            for (int j=i;j<w;j+=d) sum+=hc_ref_sigmoid(up[j])*norm[j];
            mixed[i]=sum/h;
        }
        return 0;
    }
    const struct { const char *key; const double *value; int n; } stages[]={
        {"hc_norm",norm,w},{"hc_down",down,r},{"hc_injraw",raw,h},{"hc_mid",mid,r},
        {"hc_up",up,w},{"mixed",mixed,d},{"injection",inj,h}
    };
    for (size_t j=0;j<sizeof stages/sizeof stages[0];j++) {
        if (strcmp(name,stages[j].key)) continue;
        if (width!=stages[j].n) return -1;
        double err=0, ref=0, peak=0;
        for (int i=0;i<width;i++) {
            double y=stages[j].value[i], delta=v[i]-y;
            err+=delta*delta; ref+=y*y; peak=fmax(peak,fabs(delta));
        }
        if (!isfinite(err+ref)) return -1;
        fprintf(stderr,"MOE_HC stage=%s slot=%d rel=%.6e max=%.6e\n",
                name,t,sqrt(err/fmax(ref,1e-30)),peak);
        break;
    }
    return 0;
}
/* Independent dot reductions on one early row, using each backend's own
   input. Compare both full activations and reconstructed Q8 activations. */
static void projection_probe(Model *m,const char *name,const float *out,int width,int row) {
    MoeTrace *p=m->moe_trace;
    Layer *l=m->layers;
    const QMat *a=!strcmp(name,"hc_down") ? &l->attn_hc.down :
        !strcmp(name,"hc_injraw") ? &l->attn_hc.inj : !strcmp(name,"hc_up") ? &l->attn_hc.up :
        !strcmp(name,"qkv") ? &l->qkv : !strcmp(name,"q") ? &l->q :
        !strcmp(name,"z") ? &l->z : !strcmp(name,"output") && !l->o_b ? (l->full ? &l->o : &l->out) : NULL;
    int n=p->input_width;
    int bt = a ? weight_rp_base(a->type) : -1;
    if (!a || !a->data || !n || n%QBLOCK || a->cols!=n || a->rows!=width ||
        (bt!=WT_Q4 && bt!=WT_Q8 && bt!=WT_F32)) return;
    float *w=malloc((size_t)n*sizeof(float)), *d=malloc(XD_ROW(n/QBLOCK)*sizeof(float));
    int8_t *q=malloc((size_t)n);
    if (!w || !d || !q) { p->failed=1; goto done; }
    quantize_row_q8(p->input,q,d,n);
    double norm=0, full=0, rounded=0;
    for (int j=0;j<width;j++) {
        dequant_row(a,j,w);
        double f=0,b=0;
        for (int i=0;i<n;i++) {
            f+=(double)w[i]*p->input[i];
            b+=(double)w[i]*q[xq_pos(n,i)]*d[i/QBLOCK];
        }
        norm+=f*f; full+=(out[j]-f)*(out[j]-f); rounded+=(out[j]-b)*(out[j]-b);
    }
    if (!isfinite(norm+full+rounded)) p->failed=1;
    fprintf(stderr,m->moe_hc ?
        "MOE_DOT stage=%s slot=%d type=%d rows=%d full_rel=%.6e q8_rel=%.6e\n" :
        "MOE_DOT stage=%s slot=%d type=%d rows=%d full_rel=%.9g q8_rel=%.9g\n",
        name,row,a->type,width,sqrt(full/fmax(norm,1e-30)),sqrt(rounded/fmax(norm,1e-30)));
done:
    free(w); free(d); free(q);
}
static void router_cut(const float *r,int e,int k,int slot) {
    int ids[65], n=0;
    for (int i=0;i<e;i++) {
        int j=n;
        while (j && r[i]>r[ids[j-1]]) {
            if (j<=k) ids[j]=ids[j-1];
            j--;
        }
        if (j<=k) ids[j]=i;
        if (n<=k) n++;
    }
    fprintf(stderr,"MOE_CUTOFF slot=%d k=%d kept=%d score=%.9g excluded=%d next=%.9g gap=%.9g\n",
        slot,k,ids[k-1],r[ids[k-1]],ids[k],r[ids[k]],(double)r[ids[k-1]]-r[ids[k]]);
}
void moe_stage(Model *m,const char *name,int rows,int width,const float *values) {
    MoeTrace *p=m->moe_trace;
    if (p->failed) return;
    if (!values || width<=0 || width>MOE_STAGE_WIDTH || rows<1 || rows>128) goto bad;
    if (!strcmp(name,"input")) {
        int tokens[128], header[]={0x53544701,rows}, other[2];
        if (trace_block(p,header,other,sizeof header) || (!p->record && memcmp(header,other,sizeof header)) ||
            trace_block(p,m->hist,tokens,rows*sizeof(int)) || (!p->record && memcmp(m->hist,tokens,rows*sizeof(int)))) goto bad;
    }
    char key[24]={0}, refkey[24];
    snprintf(key,sizeof key,"%s/%d",name,width);
    if (trace_block(p,key,refkey,sizeof key) || (!p->record && memcmp(key,refkey,sizeof key))) goto bad;
    int count=rows<MOE_STAGE_ROWS ? rows : MOE_STAGE_ROWS;
    for (int t=0;t<count;t++) {
        TraceError err={0};
        const float *v=values+(size_t)t*width;
        if (trace_vector(p,v,width,&err)) goto bad;
        if (p->hc && hc_evidence(m,name,t,width,v)) goto bad;
        if (!p->record) fprintf(stderr,"MOE_STAGE name=%s slot=%d rel=%.9g max=%.9g\n",
            name,t,sqrt(err.err/fmax(err.ref,1e-30)),err.peak);
        if (!strcmp(name,"router")) router_cut(v,width,m->c[C_TOPK],t);
        if (t==(count>3 ? 3 : count-1)) {
            if (!strcmp(name,"mixed") || !strcmp(name,"core") || !strcmp(name,"attention") ||
                !strcmp(name,"hc_norm") || !strcmp(name,"hc_mid")) {
                memcpy(p->input,v,(size_t)width*sizeof(float)); p->input_width=width;
            } else projection_probe(m,name,v,width,t);
        }
    }
    return;
bad:
    p->failed=1;
    fprintf(stderr,"MOE_STAGE unavailable or mismatched stage=%s\n",name);
}
void moe_trace_rows(Model *m,int layer,int rows,const float *residual,int allow_fixed,const float *router) {
    MoeTrace *p=m->moe_trace;
    if (p->failed || p->stopped) return;
    const int k=m->c[C_TOPK], d=m->c[C_HIDDEN], e=m->c[C_EXPERTS];
    int hdr[]={0x4d4f4501,m->slot0,layer,rows,m->W,d,e,k}, refhdr[8], tokens[128];
    if (rows<1 || rows>128 || layer<0 || (p->fixed && !allow_fixed) || (p->fixed==2 && !router) ||
        trace_block(p,hdr,refhdr,sizeof hdr) || (!p->record && memcmp(hdr,refhdr,sizeof hdr)) ||
        trace_block(p,m->hist+m->slot0,tokens,(size_t)rows*sizeof(int))) goto bad;
    if (!p->record && memcmp(tokens,m->hist+m->slot0,(size_t)rows*sizeof(int))) {
        fprintf(stderr,"MOE_TRACE prefix_stop=%d reason=input-changed\n",m->slot0);
        p->stopped=1;
        return;
    }
    TraceError h={0}, x={0};
    int changed=0, reordered=0;
    double max_delta=0;
    for (int t=0;t<rows;t++) {
        int ids[64], *actual=m->topi+t*k;
        float weights[64], *aw=m->topw+t*k;
        if (trace_vector(p,residual+(size_t)t*m->W,m->W,&h) ||
            trace_vector(p,m->X+(size_t)t*d,d,&x) ||
            trace_block(p,actual,ids,k*sizeof(int)) ||
            trace_block(p,aw,weights,k*sizeof(float))) goto bad;
        if (p->record) continue;
        int missing=0;
        for (int i=0;i<k;i++) {
            if (ids[i]<0 || ids[i]>=e || !isfinite(weights[i]) || weights[i]<0 ||
                actual[i]<0 || actual[i]>=e || !isfinite(aw[i])) goto bad;
            for (int j=0;j<i;j++) if (ids[j]==ids[i] || actual[j]==actual[i]) goto bad;
            int j=0;
            while (j<k && ids[i]!=actual[j]) j++;
            if (j==k) missing++;
            else max_delta=fmax(max_delta,fabs((double)weights[i]-aw[j]));
        }
        if ((missing && !changed) || t==rows-1) {
            fprintf(stderr,"MOE_ROUTE layer=%d slot=%d missing=%d",layer,m->slot0+t,missing);
            trace_pairs("cpu",ids,weights,k);
            trace_pairs("observed",actual,aw,k);
            fputc('\n',stderr);
        }
        if (missing) changed++;
        else if (memcmp(actual,ids,k*sizeof(int))) reordered++;
        if (p->fixed==2) {
            /* Same ordered expert IDs as CPU, but use this run's logits on
               those IDs. Normalized softmax cancels the full-vocabulary sum. */
            const float *r=router+(size_t)t*e;
            float mx=-INFINITY,sum=0;
            int norm=m->c[C_NORM_TOPK]!=0;
            for (int j=0;j<(norm?k:e);j++) {
                float v=r[norm?ids[j]:j];
                if (!isfinite(v)) goto bad;
                mx=fmaxf(mx,v);
            }
            for (int j=0;j<(norm?k:e);j++) sum+=expf(r[norm?ids[j]:j]-mx);
            float scale=m->c[C_ROUTE_SCALE]>0 ? (float)m->c[C_ROUTE_SCALE]/10000.0f : 1.0f;
            for (int j=0;j<k;j++) weights[j]=expf(r[ids[j]]-mx)/sum*scale;
        }
        if (p->fixed) {
            memcpy(actual,ids,k*sizeof(int)); memcpy(aw,weights,k*sizeof(float));
        }
    }
    p->calls++;
    if (!p->record)
        fprintf(stderr,"MOE_DIFF start=%d rows=%d layer=%d h_rel=%.8g h_max=%.8g x_rel=%.8g x_max=%.8g set_changes=%d order_only=%d matched_weight_max=%.8g fixed=%d\n",
                m->slot0,rows,layer,sqrt(h.err/fmax(h.ref,1e-30)),h.peak,
                sqrt(x.err/fmax(x.ref,1e-30)),x.peak,changed,reordered,max_delta,p->fixed);
    return;
bad:
    fprintf(stderr,"MOE_TRACE invalid reference, unsupported placement, data or I/O failure at slot=%d layer=%d\n",m->slot0,layer);
    p->failed=1;
}

typedef struct {
    const float *gu;
    float *hs;
    int8_t *q;
    float *d;
    int rows, inter, gu_stride, hs_stride, chunk;
} SwiGluQuantCtx;

static void moe_swiglu_quant_task(void *vctx, int task, int thread) {
    (void)thread;
    const SwiGluQuantCtx *c = (const SwiGluQuantCtx *)vctx;
    int r0 = task * c->chunk;
    int r1 = r0 + c->chunk;
    if (r1 > c->rows) r1 = c->rows;
    int nr = r1 - r0;
    if (nr <= 0) return;
    int nb = c->inter / QBLOCK;
    swiglu_quant_q8_rows(c->gu + (size_t)r0 * c->gu_stride, nr, c->inter, c->gu_stride,
                         c->hs ? c->hs + (size_t)r0 * c->hs_stride : NULL, c->hs_stride,
                         c->q ? c->q + (size_t)r0 * c->inter : NULL,
                         c->d ? c->d + (size_t)r0 * XD_ROW(nb) : NULL);
}

static int fused_swiglu_enabled(void) {
    static int cached = -1;
    if (cached < 0) cached = env_bool_default("VKLLM_FUSED_SWIGLU", 1);
    return cached;
}

static void moe_swiglu_quant(const float *gu, int rows, int inter, int gu_stride,
                             float *hs, int hs_stride, int8_t *q, float *d) {
    if (rows <= 0 || inter <= 0) return;
    if ((int64_t)rows * inter >= 65536 && pool_size() > 1) {
        int nt = pool_size();
        int chunk = (rows + nt * 2 - 1) / (nt * 2);
        if (chunk < 2) chunk = 2;
        if (chunk > 4) chunk = 4;
        int ntasks = (rows + chunk - 1) / chunk;
        if (ntasks > 1) {
            SwiGluQuantCtx ctx = { gu, hs, q, d, rows, inter, gu_stride, hs_stride, chunk };
            pool_run(moe_swiglu_quant_task, &ctx, ntasks);
            return;
        }
    }
    swiglu_quant_q8_rows(gu, rows, inter, gu_stride, hs, hs_stride, q, d);
}

static void moe(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int has_sh = SI > 0 && L->sh_gate.data && L->sh_up.data && L->sh_down.data;
    int gemma_moe = m->gemma && L->pre_ffn_norm2 != NULL;
    int IM = MI > SI ? MI : SI, nb = D / QBLOCK;
    int sens = lut_is_sensitive(m);
    int NA = T * K;
    if (gemma_moe) {
        /* Gemma 4 MoE Step A: parallel dense branch h1 = pf_norm1(sh_down(gelu(sh_gate(x1)) * sh_up(x1)))
           where m->X currently holds x1 = rms(H, post_norm). Output lands in m->DS + NA*D. */
        if (has_sh) {
            int sh_need_q = mm_needs_q8_input(m, &L->sh_gate, T, 0, sens) ||
                            mm_needs_q8_input(m, &L->sh_up, T, 0, sens);
            if (sh_need_q) quant_rows(m->X, T, D, D, m->qb, m->qbd);
            MMJob js[2];
            js[0] = job(&L->sh_gate, T, m->X, D, sh_need_q ? m->qb : NULL, sh_need_q ? m->qbd : NULL, m->GU + (size_t)NA * 2 * IM, 2 * IM);
            js[1] = job(&L->sh_up,   T, m->X, D, sh_need_q ? m->qb : NULL, sh_need_q ? m->qbd : NULL, m->GU + (size_t)NA * 2 * IM + SI, 2 * IM);
            mm_run(m, js, 2);
            if (m->lora_active && L->idx >= 0) {
                lora_apply_cpu(m, L->idx, LORA_ROLE_SH_GATE, m->X, D, m->GU + (size_t)NA * 2 * IM, 2 * IM, SI, T);
                lora_apply_cpu(m, L->idx, LORA_ROLE_SH_UP,   m->X, D, m->GU + (size_t)NA * 2 * IM + SI, 2 * IM, SI, T);
            }
            for (int t = 0; t < T; t++) {
                const float *g = m->GU + (size_t)(NA + t) * 2 * IM;
                float *h = m->Hs + (size_t)(NA + t) * IM;
                for (int i = 0; i < SI; i++) h[i] = gelu_tanhf(g[i]) * g[SI + i];
            }
            int dn_q = mm_needs_q8_input(m, &L->sh_down, T, 0, sens);
            if (dn_q) quant_rows(m->Hs + (size_t)NA * IM, T, SI, IM, m->qb, m->qbd);
            MMJob jd = job(&L->sh_down, T, m->Hs + (size_t)NA * IM, IM, dn_q ? m->qb : NULL, dn_q ? m->qbd : NULL, m->DS + (size_t)NA * D, D);
            mm_run(m, &jd, 1);
            if (m->lora_active && L->idx >= 0)
                lora_apply_cpu(m, L->idx, LORA_ROLE_SH_DOWN, m->Hs + (size_t)NA * IM, IM, m->DS + (size_t)NA * D, D, D, T);
            if (L->pf_norm1) {
                for (int t = 0; t < T; t++) {
                    float *y = m->DS + (size_t)(NA + t) * D;
                    rmsnorm(m->tmp, y, L->pf_norm1, D, m->eps, !model_is_gguf(m));
                    memcpy(y, m->tmp, sizeof(float) * (size_t)D);
                }
            }
        }
        /* Gemma 4 MoE Step B: router input xr = rms(H, router_scale_eff) */
        for (int t = 0; t < T; t++)
            rmsnorm(m->X + (size_t)t * D, m->H + (size_t)t * D, L->router_scale_eff, D, m->eps, !model_is_gguf(m));
    } else {
        lut_hoist_begin(m, m->X, D, D, T);
    }
    MMJob j[2];
    int nj0 = 0, sig = m->c[C_ROUTER] == 1;
    j[nj0++] = job(&L->router, T, m->X, D, NULL, NULL, m->RL, E);
    if (!gemma_moe && has_sh && L->shared_gate.data) j[nj0++] = job(&L->shared_gate, T, m->X, D, NULL, NULL, m->SG, 1);
    mm_run(m, j, nj0);
    if (m->moe_stages && !m->slot0 && L==m->layers) moe_stage(m,"router",T,E,m->RL);
    /* routing. Qwen: softmax over experts, keep top-K. MiniCPM5: sigmoid scores; the top-K are
       chosen by score + bias, but weighted by the score alone. Then renormalise and scale. */
    float scale = m->c[C_ROUTE_SCALE] > 0 ? (float)m->c[C_ROUTE_SCALE] / 10000.0f : 1.0f;
    float *pick = m->tmp;
    for (int t = 0; t < T; t++) {
        float *r = m->RL + (size_t)t * E, mx = -1e30f, sum = 0;
        if (sig) {
            for (int e = 0; e < E; e++) { r[e] = 1.0f / (1.0f + expf(-r[e])); pick[e] = r[e] + (L->router_bias ? L->router_bias[e] : 0); }
        } else {
            for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
            for (int e = 0; e < E; e++) { r[e] = expf(r[e] - mx); sum += r[e]; }
            for (int e = 0; e < E; e++) pick[e] = r[e] /= sum;
        }
        if (m->mla_n_group > 1 && m->mla_topk_group > 0 && m->mla_topk_group < m->mla_n_group && (E % m->mla_n_group) == 0) {
            int ng = m->mla_n_group, kg = m->mla_topk_group, gsz = E / ng;
            float gs[64]; uint8_t keep[64];
            for (int g = 0; g < ng && g < 64; g++) {
                keep[g] = 0;
                float m1 = -2e30f, m2 = -2e30f;
                for (int j = 0; j < gsz; j++) {
                    float v = pick[g * gsz + j];
                    if (v > m1) { m2 = m1; m1 = v; }
                    else if (v > m2) m2 = v;
                }
                gs[g] = (sig && gsz >= 2) ? (m1 + m2) : m1;
            }
            for (int k = 0; k < kg; k++) {
                int bg = -1; float bv0 = -2e30f;
                for (int g = 0; g < ng && g < 64; g++)
                    if (!keep[g] && (bg < 0 || gs[g] > bv0)) { bg = g; bv0 = gs[g]; }
                if (bg >= 0) keep[bg] = 1;
            }
            for (int g = 0; g < ng && g < 64; g++)
                if (!keep[g]) for (int j = 0; j < gsz; j++) pick[g * gsz + j] = -1e30f;
        }
        int *ti = m->topi + t * K; float *tw = m->topw + t * K;
        for (int k = 0; k < K; k++) {
            int best = -1;
            for (int e = 0; e < E; e++) {
                int used = 0;
                for (int q = 0; q < k; q++) if (ti[q] == e) { used = 1; break; }
                if (!used && (best < 0 || pick[e] > pick[best])) best = e;
            }
            ti[k] = best; tw[k] = r[best];
        }
        if (m->c[C_NORM_TOPK]) { float s = sig ? 1e-20f : 0; for (int k = 0; k < K; k++) s += tw[k]; for (int k = 0; k < K; k++) tw[k] /= s; }
        for (int k = 0; k < K; k++) {
            tw[k] *= scale;
            if (gemma_moe && L->per_expert_scale) tw[k] *= L->per_expert_scale[ti[k]];
        }
    }
    if (gemma_moe) {
        /* Gemma 4 MoE Step C: routed expert input x2 = rms(H, pre_ffn_norm2) */
        for (int t = 0; t < T; t++)
            rmsnorm(m->X + (size_t)t * D, m->H + (size_t)t * D, L->pre_ffn_norm2, D, m->eps, !model_is_gguf(m));
        lut_hoist_begin(m, m->X, D, D, T);
    }
    int run_sh = has_sh && !gemma_moe;
    if (m->moe_trace) moe_trace_rows(m,expert_layer_id(m,L),T,m->H,0,NULL);
    if (profile) {
        ProjectionCoverage *c = local_target(m,L);
        if (c && c->experts) {
            uint64_t pair = 0;
            if (L->ex_gate_up.rows == (int64_t)E*2*MI && L->ex_down.rows == (int64_t)E*D)
                pair = 2ull*MI*L->ex_gate_up.row_bytes + (uint64_t)D*L->ex_down.row_bytes;
            expert_profile_record(c->experts,profile->phase,expert_layer_id(m,L),T,m->topi,pair,
                                  expert_profile_residency,m);
        }
    }
    int layer_id = L->idx >= 0 ? L->idx : (int)(L - m->layers);
    int slim = (L->ex_tier != NULL && L->ex_cold_gu.data != NULL && L->ex_cold_dn.data != NULL);
    int had_hot_gu = !slim && (L->had_mask & HAD_BIT_EX_HOT_GU) && L->had_block && (D % (int)L->had_block) == 0;
    int had_hot_dn = !slim && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0;
    int had_cold_gu = slim && (L->had_mask & HAD_BIT_EX_COLD_GU) && L->had_block && (D % (int)L->had_block) == 0;
    int had_cold_dn = slim && (L->had_mask & HAD_BIT_EX_COLD_DN) && L->had_block && (MI % (int)L->had_block) == 0;
    if (had_hot_gu) {
        lut_hoist_end(m);
        had_transform_rows(m->X, T, D, D, (int)L->had_block, had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_HOT_GU));
        lut_hoist_begin(m, m->X, D, D, T);
    }
    /* slots: expert assignments grouped by expert, then one shared-expert slot per token */
    memset(m->ex_count, 0, sizeof(int) * E);
    for (int i = 0; i < T * K; i++) m->ex_count[m->topi[i]]++;
    if (m->weight_io && !slim) expert_hint_down(m,L,E);
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int all_lut_ex = (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, T, sens) == 1);
    int ex_need_q = !all_lut_ex && needs_packed_input(&L->ex_gate_up);
    int sh_need_q = run_sh && (mm_needs_q8_input(m, &L->sh_gate, T, 0, sens) ||
                               mm_needs_q8_input(m, &L->sh_up, T, 0, sens));
    if (ex_need_q || sh_need_q)
        quant_rows(m->X, T, D, D, m->qb, m->qbd);  /* quantize each token once, then copy into its slots */
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            int e = m->topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = m->topw[t * K + k];
        }
    const int8_t *qsh = NULL;
    const float *dsh = NULL;
    if (run_sh && sh_need_q) {
        qsh = m->qa + (size_t)NA * D;
        dsh = m->qad + (size_t)NA * XD_ROW(nb);
#if VKLLM_EXPERIMENT_MOE_INPUT_REUSE
        /* Shared gate/up see every current token once, in original order. Reuse
           the still-live read-only quantized input, with routed gathers retained.
           Keep the legacy copy path for F32, missing or unsupported weights. */
        if (mm_uses_quantized_input(L->sh_gate.type) && mm_uses_quantized_input(L->sh_up.type)) {
            qsh = m->qb;
            dsh = m->qbd;
            ProjectionCoverage *cov = profile ? active_projection_coverage() : NULL;
            if (cov) coverage_add(&cov->shared_pack_borrowed_rows[profile->phase], (unsigned)T);
        } else
#endif
        {
            for (int t = 0; t < T; t++) {
                memcpy(m->qa + (size_t)(NA + t) * D, m->qb + (size_t)t * D, D);
                memcpy(m->qad + (NA + t) * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
            }
        }
    }
    int hoist_on = rm_view(m)->lut_hoist_active;
    /* phase 1: gate+up projections of every active expert (hot + shared first, then cold-tier if --slim-moe) */
    MMJob *jobs = m->moe_jobs;
    int nj = 0, has_cold_act = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        if (slim && L->ex_tier[e] < 0) { has_cold_act = 1; continue; }
        const float *xf_e;
        const int8_t *xq_e;
        const float *xd_e;
        const int *tok_ids = NULL;
        if (n == 1) {
            int t = m->slot_tok[s0];
            xf_e = m->X + (size_t)t * D;
            xq_e = ex_need_q ? (m->qb + (size_t)t * D) : NULL;
            xd_e = ex_need_q ? (m->qbd + t * XD_ROW(nb)) : NULL;
        } else {
            int lut_e = (m->lut_mode != LUT_MODE_OFF) &&
                        (model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, n, sens) == 1);
            int use_hoist_gather = lut_e && hoist_on && (n <= LUT_MAX_KERNEL_T);
            int need_xs = (L->ex_gate_up.type == WT_F32 || L->ex_gate_up.type == WT_MXFP4) || (lut_e && !use_hoist_gather);
            if (ex_need_q || need_xs) {
                for (int s = s0; s < s0 + n; s++) {
                    int t = m->slot_tok[s];
                    if (ex_need_q) {
                        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
                        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
                    }
                    if (need_xs) memcpy(m->Xs + (size_t)s * D, m->X + (size_t)t * D, sizeof(float) * D);
                }
            }
            xf_e = need_xs ? (m->Xs + (size_t)s0 * D) : NULL;
            xq_e = ex_need_q ? (m->qa + (size_t)s0 * D) : NULL;
            xd_e = ex_need_q ? (m->qad + s0 * XD_ROW(nb)) : NULL;
            if (use_hoist_gather) tok_ids = m->slot_tok + s0;
        }
        QMat w = expert_rows(m,L,e,0,(int64_t)2*MI);
        jobs[nj] = job(&w, n, xf_e, D, xq_e, xd_e, m->GU + (size_t)s0 * 2 * IM, 2 * IM);
        jobs[nj].lut_tok_ids = tok_ids;
        nj++;
    }
    int nrouted = nj;
    if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)nj;
    if (run_sh) {
        jobs[nj++] = job(&L->sh_gate, T, m->X, D, qsh, dsh, m->GU + (size_t)NA * 2 * IM, 2 * IM);
        jobs[nj++] = job(&L->sh_up, T, m->X, D, qsh, dsh, m->GU + (size_t)NA * 2 * IM + SI, 2 * IM);
    }
    if (nj) mm_run_ex(m, jobs, nj, nrouted);
    lut_hoist_end(m);
    if (has_cold_act) {
        uint32_t rseed_cgu = had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_COLD_GU);
        int cold_need_q = needs_packed_input(&L->ex_cold_gu);
        int njc = 0;
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (!n || L->ex_tier[e] >= 0) continue;
            for (int s = s0; s < s0 + n; s++)
                memcpy(m->Xs + (size_t)s * D, m->X + (size_t)m->slot_tok[s] * D, sizeof(float) * (size_t)D);
            if (had_cold_gu) had_transform_rows(m->Xs + (size_t)s0 * D, n, D, D, (int)L->had_block, rseed_cgu);
            int lut_c = (m->lut_mode != LUT_MODE_OFF) &&
                        (model_lut_cpu_route(m, L->ex_cold_gu.type, (int64_t)2 * MI, D, n, sens) == 1);
            int q_c = !lut_c && cold_need_q;
            if (q_c) quant_rows(m->Xs + (size_t)s0 * D, n, D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb));
            QMat w = expert_rows(m, L, e, 0, (int64_t)2 * MI);
            jobs[njc] = job(&w, n, m->Xs + (size_t)s0 * D, D,
                            q_c ? (m->qa + (size_t)s0 * D) : NULL,
                            q_c ? (m->qad + s0 * XD_ROW(nb)) : NULL,
                            m->GU + (size_t)s0 * 2 * IM, 2 * IM);
            jobs[njc].lut_tok_ids = NULL;
            njc++;
        }
        if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)njc;
        if (njc) mm_run_ex(m, jobs, njc, njc);
    }
    /* SwiGLU / GeGLU */
    int8_t *qe = m->qb, *qs = m->qb + (size_t)NA * MI;
    float *de = m->qbd, *ds = m->qbd + NA * XD_ROW(MI / QBLOCK);
    int all_lut_dn_ex = !slim && !had_hot_dn && (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                        (model_lut_cpu_route(m, L->ex_down.type, D, MI, 1, sens) == 1) &&
                        (T <= LUT_MAX_KERNEL_T || model_lut_cpu_route(m, L->ex_down.type, D, MI, T, sens) == 1);
    int need_q_ex = !all_lut_dn_ex && needs_packed_input(&L->ex_down);
    int need_q_sh = run_sh && mm_needs_q8_input(m, &L->sh_down, T, 0, sens);
    if (fused_swiglu_enabled() && !m->gelu && !had_hot_dn && !slim) {
        int lut_dn_ex = (m->lut_mode != LUT_MODE_OFF) &&
                        (model_lut_cpu_route(m, L->ex_down.type, D, MI, T, sens) == 1 ||
                         (T > 1 && model_lut_cpu_route(m, L->ex_down.type, D, MI, 1, sens) == 1));
        int need_hs_ex = (L->ex_down.type == WT_F32 || L->ex_down.type == WT_MXFP4 || lut_dn_ex || (g_im.on && m->HCn >= 1 && L->ex_gate_up.type != WT_F32));
        moe_swiglu_quant(m->GU, NA, MI, 2 * IM, need_hs_ex ? m->Hs : NULL, IM,
                         need_q_ex ? qe : NULL, need_q_ex ? de : NULL);
        if (run_sh) {
            if (m->lora_active && L->idx >= 0) {
                lora_apply_cpu(m, L->idx, LORA_ROLE_SH_GATE, m->X, D, m->GU + (size_t)NA * 2 * IM, 2 * IM, SI, T);
                lora_apply_cpu(m, L->idx, LORA_ROLE_SH_UP,   m->X, D, m->GU + (size_t)NA * 2 * IM + SI, 2 * IM, SI, T);
            }
            int lut_dn_sh = (m->lut_mode != LUT_MODE_OFF) &&
                            model_lut_cpu_route(m, L->sh_down.type, D, SI, T, sens) == 1;
            moe_swiglu_quant(m->GU + (size_t)NA * 2 * IM, T, SI, 2 * IM,
                             (L->sh_down.type == WT_F32 || L->sh_down.type == WT_MXFP4 || lut_dn_sh || m->lora_active) ? m->Hs + (size_t)NA * IM : NULL, IM,
                             need_q_sh ? qs : NULL, need_q_sh ? ds : NULL);
        }
        if (g_im.on && m->HCn >= 1 && L->ex_gate_up.type != WT_F32) imatrix_add(m, L, NA, IM);
    } else {
        int total_sw = run_sh ? NA + T : NA;
        for (int s = 0; s < total_sw; s++) {
            int I = s < NA ? MI : SI;
            const float *g = m->GU + (size_t)s * 2 * IM;
            float *h = m->Hs + (size_t)s * IM;
            if (m->gelu) {
                for (int i = 0; i < I; i++) h[i] = gelu_tanhf(g[i]) * g[I + i];
            } else {
                for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
            }
        }
        if (g_im.on && m->HCn >= 1 && L->ex_gate_up.type != WT_F32) imatrix_add(m, L, NA, IM);
        if (had_hot_dn) had_transform_rows(m->Hs, NA, MI, IM, (int)L->had_block, had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_HOT_DN));
        if (had_cold_dn) {
            uint32_t rseed_cdn = had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_COLD_DN);
            for (int e = 0; e < E; e++) {
                int n = m->ex_count[e], s0 = m->ex_start[e];
                if (n && L->ex_tier[e] < 0)
                    had_transform_rows(m->Hs + (size_t)s0 * IM, n, MI, IM, (int)L->had_block, rseed_cdn);
            }
        }
        if (!slim && need_q_ex) quant_rows(m->Hs, NA, MI, IM, qe, de);
        if (slim) {
            int hot_q = needs_packed_input(&L->ex_down), cold_q = needs_packed_input(&L->ex_cold_dn);
            for (int e = 0; e < E; e++) {
                int n = m->ex_count[e], s0 = m->ex_start[e];
                if (!n) continue;
                int is_c = L->ex_tier[e] < 0;
                int qt = is_c ? L->ex_cold_dn.type : L->ex_down.type;
                int lut_d = (m->lut_mode != LUT_MODE_OFF) && (model_lut_cpu_route(m, qt, D, MI, n, sens) == 1);
                if (!lut_d && (is_c ? cold_q : hot_q))
                    quant_rows(m->Hs + (size_t)s0 * IM, n, MI, IM, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK));
            }
        }
        if (run_sh && need_q_sh) quant_rows(m->Hs + (size_t)NA * IM, T, SI, IM, qs, ds);
    }
    /* phase 2: down projections */
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = expert_rows(m,L,e,1,D);
        int use_q = slim ? (needs_packed_input(&w) && !((m->lut_mode != LUT_MODE_OFF) && (model_lut_cpu_route(m, w.type, D, MI, n, sens) == 1))) : need_q_ex;
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * IM, IM,
                         use_q ? (qe + (size_t)s0 * MI) : NULL,
                         use_q ? (de + s0 * XD_ROW(MI / QBLOCK)) : NULL,
                         m->DS + (size_t)s0 * D, D);
    }
    nrouted = nj;
    if (run_sh) jobs[nj++] = job(&L->sh_down, T, m->Hs + (size_t)NA * IM, IM,
                                 need_q_sh ? qs : NULL, need_q_sh ? ds : NULL,
                                 m->DS + (size_t)NA * D, D);
    mm_run_ex(m, jobs, nj, nrouted);
    if (run_sh && m->lora_active && L->idx >= 0)
        lora_apply_cpu(m, L->idx, LORA_ROLE_SH_DOWN, m->Hs + (size_t)NA * IM, IM, m->DS + (size_t)NA * D, D, D, T);
    /* combine */
    memset(m->Y, 0, sizeof(float) * T * D);
    for (int s = 0; s < NA; s++) axpy_f32(m->Y + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
    if (gemma_moe && L->pf_norm2) {
        for (int t = 0; t < T; t++) {
            float *y = m->Y + (size_t)t * D;
            rmsnorm(m->tmp, y, L->pf_norm2, D, m->eps, !model_is_gguf(m));
            memcpy(y, m->tmp, sizeof(float) * (size_t)D);
        }
    }
    if (has_sh) {
        for (int t = 0; t < T; t++)   /* shared expert: gated (Qwen) or always fully on (MiniCPM5 / Gemma 4 MoE) */
            axpy_f32(m->Y + (size_t)t * D, (!gemma_moe && L->shared_gate.data) ? sigmoidf(m->SG[t]) : 1.0f, m->DS + (size_t)(NA + t) * D, D);
    }
    expert_prepare(m,L);
}

/* Hybrid GPU path: the GPU did everything up to the router; the routed experts that are not in GPU
   memory run here. X = the T rows the experts read, topi / topw = their T x top-k expert ids and
   weights, cpu[i] != 0 (NULL = all) selects the assignments computed here. out = T x D: the
   weighted sum of those experts' outputs (the shared expert is added by the GPU). Same steps as
   moe() above, without the shared expert. */
static inline float nc_clamped_sqrelu(float x, float cap) {
    float inv = cap > 0.0f ? (1.0f / cap) : 0.0625f;
    float t = cap * tanhf(x * inv);
    if (t <= 0.0f) return 0.0f;
    return t * t;
}
static void nc_wide_read(const float *H, const float *w, int ns, int D, int T, float *out) {
    for (int t = 0; t < T; t++) {
        float *dst = out + (size_t)t * D;
        memset(dst, 0, sizeof(float) * (size_t)D);
        for (int s = 0; s < ns; s++) {
            float ws = w[s];
            const float *src = H + ((size_t)t * ns + s) * D;
            for (int i = 0; i < D; i++) dst[i] += ws * src[i];
        }
    }
}
static void nc_wide_update(float *H, const float *Y, const float *wm, const float *ww, int ns, int D, int T) {
    for (int t = 0; t < T; t++) {
        const float *y = Y + (size_t)t * D;
        for (int s = 0; s < ns; s++) {
            float ms = wm[s], ws = ww[s];
            float *dst = H + ((size_t)t * ns + s) * D;
            for (int i = 0; i < D; i++) dst[i] = ms * dst[i] + ws * y[i];
        }
    }
}
static void nc_moe_cpu(Model *m, const Layer *L, int T, const float *X_lat, const int *topi, const float *topw, const uint8_t *cpu, float *out_lat) {
    int lat = m->nc_latent, E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER];
    float cap = m->nc_sqrelu_cap > 0.0f ? m->nc_sqrelu_cap : 16.0f;
    memset(out_lat, 0, sizeof(float) * (size_t)T * lat);
    memset(m->ex_count, 0, sizeof(int) * E);
    int NA = 0;
    for (int i = 0; i < T * K; i++) if (!cpu || cpu[i]) { m->ex_count[topi[i]]++; NA++; }
    if (!NA) return;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K; k++) {
            if (cpu && !cpu[t * K + k]) continue;
            int e = topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = topw[t * K + k];
        }
    }
    int sens = lut_is_sensitive(m);
    int need_q1 = mm_needs_q8_input(m, &L->ex_gate_up, T, 0, sens);
    MMJob *jobs = m->moe_jobs;
    int nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        const float *xe;
        if (n == 1 && !need_q1) {
            xe = X_lat + (size_t)m->slot_tok[s0] * lat;
        } else {
            float *xdst = m->Xs + (size_t)s0 * lat;
            for (int j = 0; j < n; j++) memcpy(xdst + (size_t)j * lat, X_lat + (size_t)m->slot_tok[s0 + j] * lat, sizeof(float) * lat);
            xe = xdst;
        }
        QMat w1 = L->ex_gate_up;
        w1.data += (size_t)((int64_t)e * MI) * w1.row_bytes;
        w1.rows = MI;
        jobs[nj++] = job(&w1, n, xe, lat, NULL, NULL, m->GU + (size_t)s0 * MI, MI);
    }
    if (need_q1) {
        quant_rows(m->Xs, NA, lat, lat, m->qb, m->qbd);
        for (int j = 0; j < nj; j++) {
            int s0 = (int)((jobs[j].out - m->GU) / MI);
            jobs[j].xq = m->qb + (size_t)s0 * lat;
            jobs[j].xd = m->qbd + (size_t)s0 * XD_ROW(lat / QBLOCK);
        }
    }
    mm_run_ex(m, jobs, nj, nj);
    for (size_t i = 0; i < (size_t)NA * MI; i++) m->Hs[i] = nc_clamped_sqrelu(m->GU[i], cap);
    int need_q2 = mm_needs_q8_input(m, &L->ex_down, NA, 0, sens);
    if (need_q2) quant_rows(m->Hs, NA, MI, MI, m->qa, m->qad);
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w2 = L->ex_down;
        w2.data += (size_t)((int64_t)e * lat) * w2.row_bytes;
        w2.rows = lat;
        jobs[nj++] = job(&w2, n, m->Hs + (size_t)s0 * MI, MI,
                         need_q2 ? (m->qa + (size_t)s0 * MI) : NULL,
                         need_q2 ? (m->qad + (size_t)s0 * XD_ROW(MI / QBLOCK)) : NULL,
                         m->DS + (size_t)s0 * lat, lat);
    }
    mm_run_ex(m, jobs, nj, nj);
    for (int s = 0; s < NA; s++) {
        int t = m->slot_tok[s];
        float wt = m->slot_w[s];
        float *dst = out_lat + (size_t)t * lat;
        const float *src = m->DS + (size_t)s * lat;
        for (int i = 0; i < lat; i++) dst[i] += wt * src[i];
    }
}
typedef struct {
    Model *m;
    const Layer *L;
    const float *X;
    const int *act_e;
    int D, MI, nb, ex_need_q, dn_need_q, prefill8;
} FmoeCpuCtx;

static void fmoe_expert_task(void *vctx, int task, int thread) {
    FmoeCpuCtx *fc = (FmoeCpuCtx *)vctx;
    Model *m = fc->m;
    const Layer *L = fc->L;
    int e = fc->act_e[task];
    int n = m->ex_count[e], s0 = m->ex_start[e];
    int D = fc->D, MI = fc->MI, nb = fc->nb;
    const float *xf_e = NULL;
    const int8_t *xq_e = NULL;
    const float *xd_e = NULL;
    if (n == 1) {
        int t = m->slot_tok[s0];
        xf_e = fc->X + (size_t)t * D;
        xq_e = fc->ex_need_q ? (m->qb + (size_t)t * D) : NULL;
        xd_e = fc->ex_need_q ? (m->qbd + t * XD_ROW(nb)) : NULL;
    } else {
        int need_xs = (L->ex_gate_up.type == WT_F32);
        if (fc->ex_need_q || need_xs) {
            for (int s = s0; s < s0 + n; s++) {
                int t = m->slot_tok[s];
                if (fc->ex_need_q) {
                    memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, (size_t)D);
                    memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * (size_t)XD_ROW(nb));
                }
                if (need_xs) memcpy(m->Xs + (size_t)s * D, fc->X + (size_t)t * D, sizeof(float) * (size_t)D);
            }
        }
        xf_e = need_xs ? (m->Xs + (size_t)s0 * D) : NULL;
        xq_e = fc->ex_need_q ? (m->qa + (size_t)s0 * D) : NULL;
        xd_e = fc->ex_need_q ? (m->qad + s0 * XD_ROW(nb)) : NULL;
    }
    QMat w_gu = expert_rows(m, L, e, 0, (int64_t)2 * MI);
    MMJob j_gu = job(&w_gu, n, xf_e, D, xq_e, xd_e, m->GU + (size_t)s0 * 2 * MI, 2 * MI);
    uint64_t f0 = 0;
    int ch_gu = (int)w_gu.rows;
    MMCtx c_gu = { .jobs = &j_gu, .njobs = 1, .first = &f0, .chunk = &ch_gu, .base = 0 };
#if KERNEL_RP4_Q4_PREFILL8
    c_gu.prefill8 = fc->prefill8;
#endif
    mm_task_impl(&c_gu, 0, thread, 0);

    int8_t qe_loc[8 * 2048];
    float de_loc[8 * 128];
    int need_hs = (L->ex_down.type == WT_F32);
    swiglu_quant_q8_rows(m->GU + (size_t)s0 * 2 * MI, n, MI, 2 * MI,
                         need_hs ? (m->Hs + (size_t)s0 * MI) : NULL, MI,
                         fc->dn_need_q ? qe_loc : NULL,
                         fc->dn_need_q ? de_loc : NULL);

    QMat w_dn = expert_rows(m, L, e, 1, D);
    MMJob j_dn = job(&w_dn, n, need_hs ? (m->Hs + (size_t)s0 * MI) : NULL, MI,
                     fc->dn_need_q ? qe_loc : NULL, fc->dn_need_q ? de_loc : NULL,
                     m->DS + (size_t)s0 * D, D);
    int ch_dn = (int)w_dn.rows;
    MMCtx c_dn = { .jobs = &j_dn, .njobs = 1, .first = &f0, .chunk = &ch_dn, .base = 0 };
#if KERNEL_RP4_Q4_PREFILL8
    c_dn.prefill8 = fc->prefill8;
#endif
    mm_task_impl(&c_dn, 0, thread, 0);
}

void model_moe_cpu(Model *m, const Layer *L, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out) {
    if (m->nemochonk) { nc_moe_cpu(m, L, T, X, topi, topw, cpu, out); return; }
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], nb = D / QBLOCK;
    int sens = lut_is_sensitive(m);
    memset(out, 0, sizeof(float) * (size_t)T * D);
    memset(m->ex_count, 0, sizeof(int) * E);
    int NA = 0;
    for (int i = 0; i < T * K; i++) if (!cpu || cpu[i]) { m->ex_count[topi[i]]++; NA++; }
    if (!NA) return;
    int layer = (int)(L - m->layers);
    int layer_id = L->idx >= 0 ? L->idx : layer;
    int slim = (L->ex_tier != NULL && L->ex_cold_gu.data != NULL && L->ex_cold_dn.data != NULL);
    int had_hot_dn = !slim && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0;
    int had_cold_gu = slim && (L->had_mask & HAD_BIT_EX_COLD_GU) && L->had_block && (D % (int)L->had_block) == 0;
    int had_cold_dn = slim && (L->had_mask & HAD_BIT_EX_COLD_DN) && L->had_block && (MI % (int)L->had_block) == 0;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int all_lut_ex = (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, T, sens) == 1);
    int ex_need_q = !all_lut_ex && needs_packed_input(&L->ex_gate_up);
    if (ex_need_q) quant_rows(X, T, D, D, m->qb, m->qbd);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            if (cpu && !cpu[t * K + k]) continue;
            int e = topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = topw[t * K + k];
        }
    /* C2.2 (-fmoe): single-barrier L1-fused CPU MoE (Gate+Up -> SwiGLU+Q8 -> Down per expert)
       when active experts saturate all threads (typically T = 2..8 verify / batching). */
    if (g_fmoe_enabled && T >= 2 && T <= 8 && !slim && !had_hot_dn && !m->gelu &&
        !all_lut_ex && !m->lora_active && fused_swiglu_enabled() && MI <= 2048 &&
        (L->ex_gate_up.type != WT_EXL3) && (L->ex_down.type != WT_EXL3) &&
        !(m->lut_mode != LUT_MODE_OFF &&
          (model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, 1, sens) == 1 ||
           model_lut_cpu_route(m, L->ex_down.type, D, MI, 1, sens) == 1))) {
        int act_e[512], n_act = 0, max_n = 0;
        for (int e = 0; e < E && n_act < 512; e++) {
            int n = m->ex_count[e];
            if (n > 0) { act_e[n_act++] = e; if (n > max_n) max_n = n; }
        }
        if (n_act >= pool_size() && n_act <= 512 && max_n <= 8 && XD_ROW(MI / QBLOCK) <= 128) {
            if (layer >= 0 && layer < MAX_LAYERS) {
                int cn = n_act < 8 ? n_act : 8;
                for (int i = 0; i < cn; i++) m->last_cpu_ex[layer][i] = (uint16_t)act_e[i];
                m->last_cpu_ex_n[layer] = (uint8_t)cn;
            }
            if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)n_act;
            FmoeCpuCtx fc = {
                .m = m, .L = L, .X = X, .act_e = act_e,
                .D = D, .MI = MI, .nb = nb,
                .ex_need_q = ex_need_q,
                .dn_need_q = needs_packed_input(&L->ex_down),
                .prefill8 = 0
            };
#if KERNEL_RP4_Q4_PREFILL8
            fc.prefill8 = kernels_rp4_q4_prefill8_available();
#endif
            pool_run(fmoe_expert_task, &fc, n_act);
            for (int s = 0; s < NA; s++) axpy_f32(out + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
            expert_prepare(m, L);
            return;
        }
    }
    lut_hoist_begin(m, X, D, D, T);
    int hoist_on = rm_view(m)->lut_hoist_active;
    MMJob *jobs = m->moe_jobs;
    int nj = 0, has_cold_act = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        if (slim && L->ex_tier[e] < 0) { has_cold_act = 1; continue; }
        const float *xf_e;
        const int8_t *xq_e;
        const float *xd_e;
        const int *tok_ids = NULL;
        if (n == 1) {
            int t = m->slot_tok[s0];
            xf_e = X + (size_t)t * D;
            xq_e = ex_need_q ? (m->qb + (size_t)t * D) : NULL;
            xd_e = ex_need_q ? (m->qbd + t * XD_ROW(nb)) : NULL;
        } else {
            int lut_e = (m->lut_mode != LUT_MODE_OFF) &&
                        (model_lut_cpu_route(m, L->ex_gate_up.type, (int64_t)2 * MI, D, n, sens) == 1);
            int use_hoist_gather = lut_e && hoist_on && (n <= LUT_MAX_KERNEL_T);
            int need_xs = (L->ex_gate_up.type == WT_F32 || L->ex_gate_up.type == WT_MXFP4) || (lut_e && !use_hoist_gather);
            if (ex_need_q || need_xs) {
                for (int s = s0; s < s0 + n; s++) {
                    int t = m->slot_tok[s];
                    if (ex_need_q) {
                        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
                        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
                    }
                    if (need_xs) memcpy(m->Xs + (size_t)s * D, X + (size_t)t * D, sizeof(float) * D);
                }
            }
            xf_e = need_xs ? (m->Xs + (size_t)s0 * D) : NULL;
            xq_e = ex_need_q ? (m->qa + (size_t)s0 * D) : NULL;
            xd_e = ex_need_q ? (m->qad + s0 * XD_ROW(nb)) : NULL;
            if (use_hoist_gather) tok_ids = m->slot_tok + s0;
        }
        QMat w = expert_rows(m,L,e,0,(int64_t)2*MI);
        jobs[nj] = job(&w, n, xf_e, D, xq_e, xd_e, m->GU + (size_t)s0 * 2 * MI, 2 * MI);
        jobs[nj].lut_tok_ids = tok_ids;
        nj++;
    }
    if (layer >= 0 && layer < MAX_LAYERS && T <= 8) {
        int cn = 0;
        for (int e = 0; e < E && cn < 8; e++) {
            if (m->ex_count[e] > 0) m->last_cpu_ex[layer][cn++] = (uint16_t)e;
        }
        m->last_cpu_ex_n[layer] = (uint8_t)cn;
    }
    if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)nj;
    if (nj) mm_run_ex(m, jobs, nj, nj);
    lut_hoist_end(m);
    if (has_cold_act) {
        uint32_t rseed_cgu = had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_COLD_GU);
        int cold_need_q = needs_packed_input(&L->ex_cold_gu);
        int njc = 0;
        for (int e = 0; e < E; e++) {
            int n = m->ex_count[e], s0 = m->ex_start[e];
            if (!n || L->ex_tier[e] >= 0) continue;
            for (int s = s0; s < s0 + n; s++)
                memcpy(m->Xs + (size_t)s * D, X + (size_t)m->slot_tok[s] * D, sizeof(float) * (size_t)D);
            if (had_cold_gu) had_transform_rows(m->Xs + (size_t)s0 * D, n, D, D, (int)L->had_block, rseed_cgu);
            int lut_c = (m->lut_mode != LUT_MODE_OFF) &&
                        (model_lut_cpu_route(m, L->ex_cold_gu.type, (int64_t)2 * MI, D, n, sens) == 1);
            int q_c = !lut_c && cold_need_q;
            if (q_c) quant_rows(m->Xs + (size_t)s0 * D, n, D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb));
            QMat w = expert_rows(m, L, e, 0, (int64_t)2 * MI);
            jobs[njc] = job(&w, n, m->Xs + (size_t)s0 * D, D,
                            q_c ? (m->qa + (size_t)s0 * D) : NULL,
                            q_c ? (m->qad + s0 * XD_ROW(nb)) : NULL,
                            m->GU + (size_t)s0 * 2 * MI, 2 * MI);
            jobs[njc].lut_tok_ids = NULL;
            njc++;
        }
        if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)njc;
        if (njc) mm_run_ex(m, jobs, njc, njc);
    }
    int8_t *qe = m->qb; float *de = m->qbd;
    int all_lut_dn = !slim && !had_hot_dn && (m->lut_mode != LUT_MODE_OFF) && rm_view(m)->lut_scratch && (K <= 16) &&
                     (model_lut_cpu_route(m, L->ex_down.type, D, MI, 1, sens) == 1) &&
                     (T <= LUT_MAX_KERNEL_T || model_lut_cpu_route(m, L->ex_down.type, D, MI, T, sens) == 1);
    int need_q = !all_lut_dn && needs_packed_input(&L->ex_down);
    if (fused_swiglu_enabled() && !m->gelu && !had_hot_dn && !slim) {
        int lut_dn = (m->lut_mode != LUT_MODE_OFF) &&
                     (model_lut_cpu_route(m, L->ex_down.type, D, MI, T, sens) == 1 ||
                      (T > 1 && model_lut_cpu_route(m, L->ex_down.type, D, MI, 1, sens) == 1));
        int need_hs = (L->ex_down.type == WT_F32 || lut_dn);
        moe_swiglu_quant(m->GU, NA, MI, 2 * MI, need_hs ? m->Hs : NULL, MI,
                         need_q ? qe : NULL, need_q ? de : NULL);
    } else {
        for (int s = 0; s < NA; s++) {
            const float *g = m->GU + (size_t)s * 2 * MI;
            float *h = m->Hs + (size_t)s * MI;
            if (m->gelu) {
                for (int i = 0; i < MI; i++) h[i] = gelu_tanhf(g[i]) * g[MI + i];
            } else {
                for (int i = 0; i < MI; i++) h[i] = siluf(g[i]) * g[MI + i];
            }
        }
        if (had_hot_dn) had_transform_rows(m->Hs, NA, MI, MI, (int)L->had_block, had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_HOT_DN));
        if (had_cold_dn) {
            uint32_t rseed_cdn = had_role_seed(L->had_seed, layer_id, HAD_BIT_EX_COLD_DN);
            for (int e = 0; e < E; e++) {
                int n = m->ex_count[e], s0 = m->ex_start[e];
                if (n && L->ex_tier[e] < 0)
                    had_transform_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, (int)L->had_block, rseed_cdn);
            }
        }
        if (!slim && need_q) quant_rows(m->Hs, NA, MI, MI, qe, de);
        if (slim) {
            int hot_q = needs_packed_input(&L->ex_down), cold_q = needs_packed_input(&L->ex_cold_dn);
            for (int e = 0; e < E; e++) {
                int n = m->ex_count[e], s0 = m->ex_start[e];
                if (!n) continue;
                int is_c = L->ex_tier[e] < 0;
                int qt = is_c ? L->ex_cold_dn.type : L->ex_down.type;
                int lut_d = (m->lut_mode != LUT_MODE_OFF) && (model_lut_cpu_route(m, qt, D, MI, n, sens) == 1);
                if (!lut_d && (is_c ? cold_q : hot_q))
                    quant_rows(m->Hs + (size_t)s0 * MI, n, MI, MI, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK));
            }
        }
    }
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = expert_rows(m,L,e,1,D);
        int use_q = slim ? (needs_packed_input(&w) && !((m->lut_mode != LUT_MODE_OFF) && (model_lut_cpu_route(m, w.type, D, MI, n, sens) == 1))) : need_q;
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * MI, MI,
                         use_q ? (qe + (size_t)s0 * MI) : NULL,
                         use_q ? (de + s0 * XD_ROW(MI / QBLOCK)) : NULL,
                         m->DS + (size_t)s0 * D, D);
    }
    mm_run_ex(m, jobs, nj, nj);
    for (int s = 0; s < NA; s++) axpy_f32(out + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
    expert_prepare(m,L);
}

void model_prefetch_layer_experts(Model *m, int layer, int rows) {
    if (!m || !m->ex_prefetch || rows > 8 || layer < 0 || layer >= m->c[C_LAYERS] || layer >= MAX_LAYERS) return;
    const Layer *L = &m->layers[layer];
    if (!L->moe) return;
    int n = m->last_cpu_ex_n[layer];
    if (n <= 0) return;
    if (n > 4) n = 4;
    int D = m->c[C_HIDDEN], MI = m->c[C_MOE_INTER];
    for (int i = 0; i < n; i++) {
        int e = m->last_cpu_ex[layer][i];
        if (e < 0 || e >= m->c[C_EXPERTS]) continue;
        QMat gu = expert_rows(m, L, e, 0, (int64_t)2 * MI);
        QMat dn = expert_rows(m, L, e, 1, D);
#if defined(__x86_64__) || defined(_M_X64)
        QMat rp;
        if (rp_find_slice(&gu, &rp)) gu = rp;
        if (rp_find_slice(&dn, &rp)) dn = rp;
#endif
        if (gu.data) {
            size_t bytes = (size_t)gu.rows * gu.row_bytes;
            prefetch_lines(gu.data, bytes < 65536 ? bytes : 65536);
        }
        if (dn.data) {
            size_t bytes = (size_t)dn.rows * dn.row_bytes;
            prefetch_lines(dn.data, bytes < 65536 ? bytes : 65536);
        }
    }
}

/* one decoder layer on the T rows in m->H (cache slots m->slot0 ...) */
/* Gemma 4: the output of a block is normalised (post norm) before it joins the residual stream */
static void post_norm_rows_eps(Model *m, const float *w, int T, float eps) {
    int D = m->c[C_HIDDEN];
    for (int t = 0; t < T; t++) {
        float *y = m->Y + (size_t)t * D;
        rmsnorm(m->tmp, y, w, D, eps, !model_is_gguf(m));
        memcpy(y, m->tmp, sizeof(float) * D);
    }
}
static void post_norm_rows(Model *m, const float *w, int T) {
    post_norm_rows_eps(m, w, T, m->eps);
}
/* Gemma 4 E-models: the per-layer inputs of the T new rows, (norm(proj(embedding) / sqrt(D)) + table row * sqrt(width)) / sqrt(2), for every layer */
static void gple_prepare(Model *m, const int *tokens, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim, PW = NL * pd;
    if (mm_needs_q8_input(m, &m->gple_proj, T, 0, lut_is_sensitive(m)))
        quant_rows(m->X, T, D, D, m->qa, m->qad);
    MMJob j = job(&m->gple_proj, T, m->X, D, m->qa, m->qad, m->PLP, PW);
    mm_run(m, &j, 1);
    float *tab = m->PG;   /* scratch: one table row */
    for (int t = 0; t < T; t++) {
        dequant_row(&m->gple_embed, tokens[t], tab);
        float *pe = m->PLI + (size_t)t * PW, *pp = m->PLP + (size_t)t * PW;
        for (int l = 0; l < NL; l++) {
            float *a = pp + (size_t)l * pd;
            for (int i = 0; i < pd; i++) a[i] *= 1.0f / sqrtf((float)D);
            rmsnorm(a, a, m->gple_norm, pd, m->eps, !model_is_gguf(m));
            for (int i = 0; i < pd; i++) pe[(size_t)l * pd + i] = (a[i] + tab[(size_t)l * pd + i] * sqrtf((float)pd)) * 0.70710678118654752f;
        }
    }
}
void model_gple_prepare_one(Model *m, int token) {
    if (!m || !m->gple_dim) return;
    int D = m->c[C_HIDDEN];
    dequant_row(&m->embed, token, m->X);
    if (m->embed_scale > 0) for (int i = 0; i < D; i++) m->X[i] *= m->embed_scale;
    gple_prepare(m, &token, 1);
}
static void ple_block(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim;
    int sens = lut_is_sensitive(m);
    if (mm_needs_q8_input(m, &L->ple_gate, T, 0, sens))
        quant_rows(m->H, T, D, D, m->qa, m->qad);
    MMJob j = job(&L->ple_gate, T, m->H, D, m->qa, m->qad, m->PG, pd);
    mm_run(m, &j, 1);
    for (int t = 0; t < T; t++) {
        float *g = m->PG + (size_t)t * pd;
        const float *pli = m->PLI + ((size_t)t * NL + L->idx) * pd;
        for (int i = 0; i < pd; i++) g[i] = gelu_tanhf(g[i]) * pli[i];
    }
    if (mm_needs_q8_input(m, &L->ple_proj, T, 0, sens))
        quant_rows(m->PG, T, pd, pd, m->qb, m->qbd);
    j = job(&L->ple_proj, T, m->PG, pd, m->qb, m->qbd, m->Y, D);
    mm_run(m, &j, 1);
    post_norm_rows(m, L->ple_norm, T);
    mix_out(m, T);
}
static void nc_layer_forward(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], ns = m->nc_streams, sens = lut_is_sensitive(m);
    if (L->nc_has_ffn == 2 && m->nc_shortcut_pos1)
        memcpy(m->NC_PRE, m->NC_H, sizeof(float) * (size_t)T * (size_t)ns * (size_t)D);
    nc_wide_read(m->NC_H, L->nc_ar, ns, D, T, m->Y);
    for (int t = 0; t < T; t++)
        rmsnorm(m->X + (size_t)t * D, m->Y + (size_t)t * D, L->in_norm, D, m->eps, 1);

    if (!L->full) {
        /* 3-Householder Gated Delta Product (GDP) */
        int nh = m->c[C_LIN_NK], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV], nupd = m->nc_gdp_nupd;
        int CD = nh * (dk + nupd * dk + nupd * dv), VD = nh * dv, K = m->c[C_CONV_K];
        int ba_stride = nh * (nupd + 1);
        if (mm_needs_q8_input(m, &L->qkv, T, 0, sens) || mm_needs_q8_input(m, &L->z, T, 0, sens) ||
            mm_needs_q8_input(m, &L->b, T, 0, sens) || mm_needs_q8_input(m, &L->a, T, 0, sens))
            quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob jj[4] = {
            job(&L->qkv, T, m->X, D, m->qa, m->qad, m->QKV, CD),
            job(&L->z,   T, m->X, D, m->qa, m->qad, m->Z,   VD),
            job(&L->b,   T, m->X, D, m->qa, m->qad, m->BA,  ba_stride),
            job(&L->a,   T, m->X, D, m->qa, m->qad, m->BA + nh * nupd, ba_stride)
        };
        mm_run(m, jj, 4);
        /* Depthwise causal conv1d (K) + SiLU on QKV */
        int nslots = conv_slots(m);
        for (int t = 0; t < T; t++) {
            int pos = m->slot0 + t;
            float *row = m->QKV + (size_t)t * CD;
            memcpy(L->conv_ring + (size_t)(pos % nslots) * CD, row, sizeof(float) * (size_t)CD);
            for (int c = 0; c < CD; c++) {
                float acc = 0.0f;
                const float *cw = L->conv_w + (size_t)c * K;
                for (int k = 0; k < K; k++) {
                    int p = pos - (K - 1 - k);
                    if (p >= 0) acc += cw[k] * L->conv_ring[(size_t)(p % nslots) * CD + c];
                }
                row[c] = acc / (1.0f + expf(-acc));
            }
        }
        /* 3-Householder state recurrence per head */
        float qn[128], kn[128], oh[64];
        float inv_sqdk = 1.0f / sqrtf((float)dk);
        for (int h = 0; h < nh; h++) {
            float *S = L->S + (size_t)h * (size_t)dk * (size_t)dv;
            float a_neg = L->A_log[h], dtb = L->dt_bias[h];
            int q_off = h * dk;
            int k_base = nh * dk + h * nupd * dk;
            int v_base = nh * dk + nh * nupd * dk + h * nupd * dv;
            for (int t = 0; t < T; t++) {
                const float *r = m->QKV + (size_t)t * CD;
                const float *ba = m->BA + (size_t)t * ba_stride;
                double sq = 0.0;
                for (int i = 0; i < dk; i++) { qn[i] = r[q_off + i]; sq += (double)qn[i] * (double)qn[i]; }
                float nq = (1.0f / sqrtf((float)sq + 1e-6f)) * inv_sqdk;
                for (int i = 0; i < dk; i++) qn[i] *= nq;
                float av = ba[nh * nupd + h] + dtb;
                float sp = av > 20.0f ? av : log1pf(expf(av));
                float decay = expf(a_neg * sp);
                for (int u = 0; u < nupd; u++) {
                    double sk = 0.0;
                    const float *ku = r + k_base + u * dk;
                    const float *vu = r + v_base + u * dv;
                    for (int i = 0; i < dk; i++) { kn[i] = ku[i]; sk += (double)kn[i] * (double)kn[i]; }
                    float nk = 1.0f / sqrtf((float)sk + 1e-6f);
                    for (int i = 0; i < dk; i++) kn[i] *= nk;
                    float beta = m->nc_beta_scale / (1.0f + expf(-ba[h * nupd + u]));
                    if (u == 0) {
                        for (int i = 0; i < dk * dv; i++) S[i] *= decay;
                    }
                    for (int j = 0; j < dv; j++) {
                        float proj = 0.0f;
                        for (int i = 0; i < dk; i++) proj += S[i * dv + j] * kn[i];
                        float delta = beta * (vu[j] - proj);
                        for (int i = 0; i < dk; i++) S[i * dv + j] += kn[i] * delta;
                    }
                }
                for (int j = 0; j < dv; j++) {
                    float acc = 0.0f;
                    for (int i = 0; i < dk; i++) acc += S[i * dv + j] * qn[i];
                    oh[j] = acc;
                }
                const float *zh = m->Z + (size_t)t * VD + h * dv;
                for (int j = 0; j < dv; j++) oh[j] *= (zh[j] / (1.0f + expf(-zh[j])));
                float *dst = m->CORE + (size_t)t * VD + h * dv;
                rmsnorm(dst, oh, L->gnorm + (size_t)h * (size_t)dv, dv, m->eps, 1);
            }
        }
        if (mm_needs_q8_input(m, &L->out, T, 0, sens)) quant_rows(m->CORE, T, VD, VD, m->qa, m->qad);
        MMJob jo = job(&L->out, T, m->CORE, VD, m->qa, m->qad, m->Y, D);
        mm_run(m, &jo, 1);
    } else {
        /* DSA Sparse MQA (nkv = 1, hd = 256, NoPE, top-k lightning indexer + dsa.sharing) */
        int nh = m->c[C_HEADS], hd = L->hd, ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM];
        int split_idx = (L->has_idx && L->nc_idx_wk.data != NULL);
        int IW = (ih + 1) * id, topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        if (mm_needs_q8_input(m, &L->q, T, 0, sens) || mm_needs_q8_input(m, &L->k, T, 0, sens) ||
            mm_needs_q8_input(m, &L->v, T, 0, sens) ||
            (L->has_idx && (mm_needs_q8_input(m, &L->nc_idx_head, T, 0, sens) ||
                            (split_idx ? mm_needs_q8_input(m, &L->nc_idx_wk, T, 0, sens) : mm_needs_q8_input(m, &L->idx_qk, T, 0, sens)))))
            quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob jj[5]; int nj = 0;
        jj[nj++] = job(&L->q, T, m->X, D, m->qa, m->qad, m->QP, nh * hd);
        jj[nj++] = job(&L->k, T, m->X, D, m->qa, m->qad, m->KP, hd);
        jj[nj++] = job(&L->v, T, m->X, D, m->qa, m->qad, m->VP, hd);
        if (L->has_idx) {
            if (split_idx) jj[nj++] = job(&L->nc_idx_wk, T, m->X, D, m->qa, m->qad, m->IDX, id);
            else jj[nj++] = job(&L->idx_qk, T, m->X, D, m->qa, m->qad, m->IDX, IW);
            jj[nj++] = job(&L->nc_idx_head, T, m->X, D, m->qa, m->qad, m->NC_IDX_W, ih);
        }
        mm_run(m, jj, nj);
        if (split_idx) {
            const float *qin = m->X;
            if (L->nc_idx_qin_w) {
                for (int t = 0; t < T; t++) {
                    const float *src = m->X + (size_t)t * D;
                    float *dst = m->normed + (size_t)t * D;
                    double mean = 0.0;
                    for (int i = 0; i < D; i++) mean += src[i];
                    mean /= (double)D;
                    double var = 0.0;
                    for (int i = 0; i < D; i++) { double df = src[i] - mean; var += df * df; }
                    float inv = (float)(1.0 / sqrt(var / (double)D + 1e-6));
                    for (int i = 0; i < D; i++) {
                        float v = (float)(src[i] - mean) * inv * L->nc_idx_qin_w[i];
                        if (L->nc_idx_qin_b) v += L->nc_idx_qin_b[i];
                        dst[i] = v;
                    }
                }
                qin = m->normed;
            }
            if (mm_needs_q8_input(m, &L->idx_qk, T, 0, sens)) quant_rows(qin, T, D, D, m->qb, m->qbd);
            MMJob jq = job(&L->idx_qk, T, qin, D, m->qb, m->qbd, m->IQ, ih * id);
            mm_run(m, &jq, 1);
        }
        /* Q/K norm (NoPE) and KV store */
        for (int t = 0; t < T; t++) {
            int pos = m->slot0 + t;
            for (int h = 0; h < nh; h++) {
                float *qh = m->QH + ((size_t)t * nh + h) * hd;
                const float *qp = m->QP + ((size_t)t * nh + h) * hd;
                if (L->q_norm) rmsnorm(qh, qp, L->q_norm, hd, m->eps, 1);
                else memcpy(qh, qp, sizeof(float) * (size_t)hd);
            }
            float kh[512];
            if (L->k_norm) rmsnorm(kh, m->KP + (size_t)t * hd, L->k_norm, hd, m->eps, 1);
            else memcpy(kh, m->KP + (size_t)t * hd, sizeof(float) * (size_t)hd);
            kv_store(m->kvt, L->kc + (size_t)pos * (size_t)L->kv_row, kh, hd);
            kv_store(m->kvt, L->vc + (size_t)pos * (size_t)L->kv_row, m->VP + (size_t)t * hd, hd);
        }
        /* Lightning Indexer (skipped when L->nc_dsa_reuse is set: reuses previous DSA block's NC_DSA_SEL/NSEL!) */
        if (L->has_idx) {
            const float *q_base = split_idx ? m->IQ : m->IDX;
            int q_stride = split_idx ? (ih * id) : IW;
            for (int t = 0; t < T; t++) {
                int pos = m->slot0 + t;
                const float *kr = split_idx ? (m->IDX + (size_t)t * id) : (m->IDX + (size_t)t * IW + (size_t)ih * id);
                float *kd = L->idx_comp + (size_t)pos * id;
                double mean = 0.0;
                for (int i = 0; i < id; i++) mean += kr[i];
                mean /= (double)id;
                double var = 0.0;
                for (int i = 0; i < id; i++) { double d = kr[i] - mean; var += d * d; }
                float inv = (float)(1.0 / sqrt(var / (double)id + 1e-6));
                for (int i = 0; i < id; i++) {
                    float v = (float)(kr[i] - mean) * inv;
                    if (L->idx_kn) v *= L->idx_kn[i];
                    if (L->idx_qn) v += L->idx_qn[i];
                    kd[i] = v;
                }
            }
            for (int t = 0; t < T; t++) {
                int lim = m->slot0 + t + 1;
                int *sel = m->NC_DSA_SEL + (size_t)t * topk;
                if (lim <= topk) {
                    for (int p = 0; p < lim; p++) sel[p] = p;
                    m->NC_DSA_NSEL[t] = lim;
                } else {
                    float *sc = m->NC_DSA_SC + (size_t)t * m->ctx;
                    const float *wh = m->NC_IDX_W + (size_t)t * ih;
                    for (int p = 0; p < lim; p++) {
                        const float *kp = L->idx_comp + (size_t)p * id;
                        float total = 0.0f;
                        for (int h = 0; h < ih; h++) {
                            const float *qh = q_base + (size_t)t * q_stride + (size_t)h * id;
                            float dp = 0.0f;
                            for (int i = 0; i < id; i++) dp += qh[i] * kp[i];
                            if (dp > 0.0f) total += wh[h] * dp;
                        }
                        sc[p] = total;
                    }
                    m->NC_DSA_NSEL[t] = topk;
                    for (int k = 0; k < topk; k++) {
                        float bv = -3.4e38f; int bi = -1;
                        for (int p = 0; p < lim; p++) {
                            if (sc[p] > bv || (sc[p] == bv && (bi < 0 || p < bi))) { bv = sc[p]; bi = p; }
                        }
                        sel[k] = bi;
                        sc[bi] = -3.4e38f;
                    }
                }
            }
        }
        /* Sparse MQA attention over NC_DSA_SEL */
        float ascale = 1.0f / sqrtf((float)hd);
        for (int t = 0; t < T; t++) {
            int nsel = m->NC_DSA_NSEL[t];
            const int *sel = m->NC_DSA_SEL + (size_t)t * topk;
            for (int h = 0; h < nh; h++) {
                const float *qh = m->QH + ((size_t)t * nh + h) * hd;
                float *ao = m->AO + ((size_t)t * nh + h) * hd;
                memset(ao, 0, sizeof(float) * (size_t)hd);
                float m_run = -3.4e38f, l_run = 0.0f;
                for (int k = 0; k < nsel; k++) {
                    int pos = sel[k];
                    float sc = kv_dot(m->kvt, qh, L->kc + (size_t)pos * (size_t)L->kv_row, hd) * ascale;
                    float m_new = sc > m_run ? sc : m_run;
                    float alpha = (k == 0) ? 0.0f : expf(m_run - m_new);
                    float w = expf(sc - m_new);
                    if (k > 0) for (int d = 0; d < hd; d++) ao[d] *= alpha;
                    kv_axpy(m->kvt, ao, w, L->vc + (size_t)pos * (size_t)L->kv_row, hd);
                    l_run = l_run * alpha + w;
                    m_run = m_new;
                }
                float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
                for (int d = 0; d < hd; d++) ao[d] *= inv_l;
            }
        }
        if (mm_needs_q8_input(m, &L->o, T, 0, sens)) quant_rows(m->AO, T, nh * hd, nh * hd, m->qa, m->qad);
        MMJob jo = job(&L->o, T, m->AO, nh * hd, m->qa, m->qad, m->Y, D);
        mm_run(m, &jo, 1);
    }

    nc_wide_update(m->NC_H, m->Y, L->nc_am, L->nc_aw, ns, D, T);

    if (L->nc_has_ffn == 1) {
        int I = L->inter;
        float cap = m->nc_sqrelu_cap > 0.0f ? m->nc_sqrelu_cap : 16.0f;
        nc_wide_read(m->NC_H, L->nc_fr, ns, D, T, m->Y);
        for (int t = 0; t < T; t++)
            rmsnorm(m->X + (size_t)t * D, m->Y + (size_t)t * D, L->post_norm, D, m->eps, 1);
        if (mm_needs_q8_input(m, &L->mlp_up, T, 0, sens)) quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob j1 = job(&L->mlp_up, T, m->X, D, m->qa, m->qad, m->GU, I);
        mm_run(m, &j1, 1);
        for (size_t i = 0; i < (size_t)T * I; i++) m->Hs[i] = nc_clamped_sqrelu(m->GU[i], cap);
        if (mm_needs_q8_input(m, &L->mlp_down, T, 0, sens)) quant_rows(m->Hs, T, I, I, m->qa, m->qad);
        MMJob j2 = job(&L->mlp_down, T, m->Hs, I, m->qa, m->qad, m->Y, D);
        mm_run(m, &j2, 1);
        nc_wide_update(m->NC_H, m->Y, L->nc_fm, L->nc_fw, ns, D, T);
    } else if (L->nc_has_ffn == 2) {
        int E = m->c[C_EXPERTS], K = m->c[C_TOPK], lat = m->nc_latent;
        float cap = m->nc_sqrelu_cap > 0.0f ? m->nc_sqrelu_cap : 16.0f;
        const float *src_h = m->nc_shortcut_pos1 ? m->NC_PRE : m->NC_H;
        nc_wide_read(src_h, L->nc_fr, ns, D, T, m->Y);
        for (int t = 0; t < T; t++)
            rmsnorm(m->X + (size_t)t * D, m->Y + (size_t)t * D, L->post_norm, D, m->eps, 1);
        if (mm_needs_q8_input(m, &L->router, T, 0, sens) || mm_needs_q8_input(m, &L->nc_lat_in, T, 0, sens))
            quant_rows(m->X, T, D, D, m->qa, m->qad);
        MMJob jr[2] = {
            job(&L->router, T, m->X, D, m->qa, m->qad, m->RL, E),
            job(&L->nc_lat_in, T, m->X, D, m->qa, m->qad, m->NC_LAT, lat)
        };
        mm_run(m, jr, 2);
        /* NORMALIZED_SIGMOID top-K router with score-space router_bias + routed_scale */
        for (int t = 0; t < T; t++) {
            const float *rl = m->RL + (size_t)t * E;
            int *ti = m->topi + (size_t)t * K;
            float *tw = m->topw + (size_t)t * K;
            float sig[1024], sc[1024];
            for (int e = 0; e < E; e++) {
                float s = 1.0f / (1.0f + expf(-rl[e]));
                sig[e] = s;
                sc[e] = s + (L->router_bias ? L->router_bias[e] : 0.0f);
            }
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                float bv = -3.4e38f; int bi = 0;
                for (int e = 0; e < E; e++) {
                    if (sc[e] > bv) { bv = sc[e]; bi = e; }
                }
                ti[k] = bi; tw[k] = sig[bi]; sum += sig[bi]; sc[bi] = -3.4e38f;
            }
            float mult = sum > 0.0f ? (m->nc_routed_scale / sum) : 0.0f;
            for (int k = 0; k < K; k++) tw[k] *= mult;
        }
        float *lat_out = m->NC_LAT + (size_t)T * lat;
        nc_moe_cpu(m, L, T, m->NC_LAT, m->topi, m->topw, NULL, lat_out);
        for (int t = 0; t < T; t++)
            rmsnorm(lat_out + (size_t)t * lat, lat_out + (size_t)t * lat, L->nc_lat_norm, lat, m->eps, 1);
        if (mm_needs_q8_input(m, &L->nc_lat_out, T, 0, sens)) quant_rows(lat_out, T, lat, lat, m->qa, m->qad);
        MMJob jlo = job(&L->nc_lat_out, T, lat_out, lat, m->qa, m->qad, m->Y, D);
        mm_run(m, &jlo, 1);
        if (L->sh_up.data) {
            int SI = (int)L->sh_up.rows;
            nc_wide_read(m->NC_H, L->nc_sr ? L->nc_sr : L->nc_fr, ns, D, T, m->Xs);
            for (int t = 0; t < T; t++)
                rmsnorm(m->X + (size_t)t * D, m->Xs + (size_t)t * D, L->nc_sh_norm ? L->nc_sh_norm : L->post_norm, D, m->eps, 1);
            if (mm_needs_q8_input(m, &L->sh_up, T, 0, sens)) quant_rows(m->X, T, D, D, m->qa, m->qad);
            MMJob js1 = job(&L->sh_up, T, m->X, D, m->qa, m->qad, m->GU, SI);
            mm_run(m, &js1, 1);
            for (size_t i = 0; i < (size_t)T * SI; i++) m->Hs[i] = nc_clamped_sqrelu(m->GU[i], cap);
            if (mm_needs_q8_input(m, &L->sh_down, T, 0, sens)) quant_rows(m->Hs, T, SI, SI, m->qa, m->qad);
            MMJob js2 = job(&L->sh_down, T, m->Hs, SI, m->qa, m->qad, m->Xs, D);
            mm_run(m, &js2, 1);
            for (size_t i = 0; i < (size_t)T * D; i++) m->Y[i] += m->Xs[i];
        }
        nc_wide_update(m->NC_H, m->Y, L->nc_fm, L->nc_fw, ns, D, T);
    }
}
static int layer_forward_mode(Model *m, Layer *L, int T, int spill, QuestVerify *qv, int phase) {
    if (m->nemochonk) { nc_layer_forward(m, L, T); return 0; }
    const char *timing=T>1?getenv("VKLLM_PROMPT_TIMING"):NULL;
    int measure=timing && !strcmp(timing,"1");
    double start=measure?now_sec():0;
    int tap=m->moe_stages && !m->slot0 && L==m->layers;
    if (tap) moe_stage(m,"input",T,m->W,m->H);
    mix_in(m, &L->attn_hc, L->in_norm, T);
    if (tap) {
        moe_stage(m,"mixed",T,m->c[C_HIDDEN],m->X);
        if (m->HCn>1) moe_stage(m,"injection",T,m->HCn,m->inj);
    }
    if (m->df.on && m->cap_slot >= 0) { df_capture(m, m->cap_slot, T, m->X); m->cap_slot = -1; }
    int finished=0;
    int *tail=phase==QVA_LEGACY && !spill && !qv && T>=8 ? &finished : NULL;
    double before=measure?now_sec():0;
    if (L->full) {
        MP_BEGIN;
        int rc = attention(m,L,T,spill,qv,phase,tail);
        MP_END(MP_ATTN);
        if (rc) return rc;
    } else if (L->short_conv) { MP_BEGIN; shortconv(m,L,T); MP_END(MP_CONV); }
    else { MP_BEGIN; deltanet(m, L, T,tail); MP_END(MP_DELTA); }
    double mixer=measure?now_sec():0;
    if (finished) {
        if (measure) fprintf(stderr,"PROMPT_TIMING layer=%d tokens=%d mixer=joined mixer_ms=%.6f mlp_ms=0 other_ms=%.6f total_ms=%.6f\n",
            L->idx,T,1000*(mixer-before),1000*(before-start),1000*(mixer-start));
        return 0;
    }
    if (tap) moe_stage(m,"output",T,m->c[C_HIDDEN],m->Y);
    if (L->pa_norm) post_norm_rows_eps(m, L->pa_norm, T, m->post_norm_eps);
    ProjectionCoverage *trace = profile ? local_target(m,L) : NULL;
    if (trace) {
        trace->mix_active = &trace->work[profile->phase];
        trace->mix_start = now_sec();
    }
    mix_out(m, T);
    mix_in(m, &L->mlp_hc, L->post_norm, T);
    if (trace) {
        double elapsed = now_sec() - trace->mix_start;
        LocalPhase *w = trace->mix_active;
        trace->mix_active = NULL;
        w->mix_s += elapsed;
        if (m->HCn == 1) w->update_norm_s += elapsed;
        ++w->mix_calls;
        coverage_add(&w->mix_rows,(unsigned)T);
    }
    double premlp=measure?now_sec():0;
    { MP_BEGIN; if (L->moe) moe(m, L, T); else dense_mlp(m,L,T,phase==QVA_VERIFY); MP_END(MP_MLP); }
    double postmlp=measure?now_sec():0;
    if (L->pf_norm) post_norm_rows_eps(m, L->pf_norm, T, m->post_norm_eps);
    mix_out(m, T);
    if (L->ple_gate.data) ple_block(m, L, T);
    if (L->scalar != 0.0f) {
        int D = m->c[C_HIDDEN];
        for (size_t i = 0; i < (size_t)T * D; i++) m->H[i] *= L->scalar;
    }
    if (measure) {
        double end=now_sec();
        fprintf(stderr,"PROMPT_TIMING layer=%d tokens=%d mixer=%s mixer_ms=%.6f mlp_ms=%.6f other_ms=%.6f total_ms=%.6f\n",
            L->idx,T,L->full?"attention":L->short_conv?"conv":"delta",1000*(mixer-before),
            1000*(postmlp-premlp),1000*((before-start)+(premlp-mixer)+(end-postmlp)),1000*(end-start));
    }
    return 0;
}

static int layer_forward(Model *m, Layer *L, int T, int spill) {
    return layer_forward_mode(m,L,T,spill,NULL,QVA_LEGACY);
}

/* final mix/norm of n rows of m->H (starting at row r0) into m->X */
static void final_mix(Model *m, int r0, int n) {
    int D = m->c[C_HIDDEN], W = m->W;
    if (m->HCn > 1) {
        if (r0) memmove(m->H, m->H + (size_t)r0 * W, sizeof(float) * (size_t)n * W);
        hyper_in(m, &m->final_hc, n, m->X, NULL);
    } else {
        int offset_gamma=!model_is_gguf(m);
        for (int t = 0; t < n; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)(r0 + t) * D, m->final_norm, D, m->eps, offset_gamma);
    }
}
static void lm_head_mode(Model *m, const float *x, int n, float *logits, int exact_nt1) {
    int D = m->c[C_HIDDEN];
    MP_BEGIN;
    if (profile) profile->full_rows[profile->phase] += (uint64_t)n;
    if (mm_needs_q8_input(m, &m->lm_head, n, exact_nt1, lut_is_sensitive(m)))
        quant_rows(x, n, D, D, m->qa, m->qad);
    MMJob j = job(&m->lm_head, n, x, D, m->qa, m->qad, logits, m->c[C_VOCAB]);
    mm_run_mode(m, &j,1,-1,exact_nt1);
    MP_END(MP_FULL_HEAD);
}
static void lm_head(Model *m, const float *x, int n, float *logits) {
    lm_head_mode(m,x,n,logits,0);
}

/* ------------------------------------------------------------------ two-step word scoring
   Scoring every word of a 248,000-word vocabulary reads the whole output table (hundreds of
   MB) for each token. Instead a 2-bit copy of the table (built at load) scores all words
   roughly, the C best are kept, and only those are scored with the real table. Every other
   word gets -infinity. Measured on Qwen3.5-4B: the true top-20 words were always among the
   256 candidates, so sampling with top-k <= 64 (or greedy) gives the same answers. */
typedef struct { const QMat *src; QMat *dst; float *tmp; } H2Ctx;
#define H2_ROWS 2048                /* rows per task, for building the table and for scoring */
#define HEAD_NT (SPEC_MAX + 1)      /* token rows scored together */
#define DX_MAX H2_ROWS              /* rarer words remembered for the draft layer */
static void head2_task(void *v, int task, int th) {
    H2Ctx *c = (H2Ctx *)v;
    int D = c->src->cols;
    float *t = c->tmp + (size_t)th * D;
    int64_t r1 = (int64_t)(task + 1) * H2_ROWS;
    if (r1 > c->src->rows) r1 = c->src->rows;
    for (int64_t r = (int64_t)task * H2_ROWS; r < r1; r++) {
        dequant_row(c->src, r, t);
        quantize_row_q2(t, D, (uint8_t *)c->dst->data + (size_t)r * c->dst->row_bytes);
    }
}
static void build_head2(Model *m, int force) {
    int V = m->c[C_VOCAB], D = m->c[C_HIDDEN];
    int bt = weight_rp_base(m->lm_head.type);
    if ((V < 32768 && !force) || (D % QBLOCK) != 0 || (bt != WT_F32 && bt != WT_Q8 && bt != WT_Q4 && bt != WT_Q3 && bt != WT_IQ4NL && bt != WT_KF4 && bt != WT_TQ2 && bt != WT_GG_Q4_K && bt != WT_GG_Q6_K) || m->lm_head.rows < V) return;
    QMat *h = &m->head2;
    h->type = WT_Q2; h->rows = V; h->cols = D; h->row_bytes = qmat_row_bytes(WT_Q2, D);
    int ntask = (V + H2_ROWS - 1) / H2_ROWS;
    /* Measured on Qwen3.5-0.8B and -4B: with 1024 candidates the true top-40 words were
       always among them (top-64: 99.8%); with 256 the 0.8B missed one of its top 20 words at
       0.4% of positions. Drafts only need the best word. */
    m->head_c = V >= 4096 ? 1024 : V / 8;
    m->draft_c = V >= 4096 ? 32 : V / 16;
    uint8_t *buf = (uint8_t *)alloc_huge(h->row_bytes * (size_t)V);   /* Task 4.7.4: the +199 MB head2 table with 2 MB pages */
    float *tmp = (float *)malloc(sizeof(float) * (size_t)D * pool_size());
    int nt1 = ntask + 1;   /* + the task scoring the draft layer's rarer words */
    m->cand = (int *)malloc(sizeof(int) * (size_t)nt1 * HEAD_NT * m->head_c);
    m->candv = (float *)malloc(sizeof(float) * (size_t)nt1 * HEAD_NT * m->head_c);
    m->ncand = (int *)malloc(sizeof(int) * (size_t)nt1 * HEAD_NT);
    m->mcand = (int *)malloc(sizeof(int) * (size_t)nt1 * m->head_c);
    m->mcandv = (float *)malloc(sizeof(float) * (size_t)nt1 * m->head_c);
    m->hsel = (int *)malloc(sizeof(int) * (size_t)HEAD_NT * m->head_c);
    m->cthr = (float *)malloc(sizeof(float) * (size_t)nt1 * HEAD_NT);
    m->dseen = (uint8_t *)calloc((size_t)V / 8 + 1, 1);
    m->dx = (int *)malloc(sizeof(int) * DX_MAX);
    if (!m->dseen || !m->dx) { free(m->dseen); free(m->dx); m->dseen = NULL; m->dx = NULL; m->draft_v = V; }
    if (!buf || !tmp || !m->cand || !m->candv || !m->ncand || !m->mcand || !m->mcandv || !m->hsel || !m->cthr) { free(tmp); free_huge(buf, h->row_bytes * (size_t)V); m->head_c = 0; return; }
    m->head_capacity = m->head_c;
    h->data = buf;
    rm_count(m,RM_HEAD,h->row_bytes * (size_t)V);
    rm_count(m,RM_SCRATCH,(uint64_t)nt1 * HEAD_NT * m->head_c * (sizeof *m->cand + sizeof *m->candv));
    rm_count(m,RM_SCRATCH,(uint64_t)nt1 * HEAD_NT * (sizeof *m->ncand + sizeof *m->cthr));
    rm_count(m,RM_SCRATCH,(uint64_t)nt1 * m->head_c * (sizeof *m->mcand + sizeof *m->mcandv));
    rm_count(m,RM_SCRATCH,(uint64_t)HEAD_NT * m->head_c * sizeof *m->hsel);
    if (m->dseen && m->dx) rm_count(m,RM_SCRATCH,(uint64_t)V/8 + 1 + sizeof *m->dx * DX_MAX);
    H2Ctx c = {&m->lm_head, h, tmp};
    pool_run(head2_task, &c, ntask);
    free(tmp);
}
/* Moves the C largest of val[0..n) (and their idx) to the front, in any order (quickselect). */
static void select_top(float *val, int *idx, int n, int C) {
    int lo = 0, hi = n - 1;
    if (C <= 0 || C >= n) return;
    while (lo < hi) {
        float a = val[lo], b = val[(lo + hi) >> 1], c = val[hi];
        float pivot = a > b ? (b > c ? b : a > c ? c : a) : (a > c ? a : b > c ? c : b);   /* median of 3 */
        int i = lo, j = hi;
        while (i <= j) {
            while (val[i] > pivot) i++;
            while (val[j] < pivot) j--;
            if (i <= j) {
                float tv = val[i]; val[i] = val[j]; val[j] = tv;
                int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                i++; j--;
            }
        }
        if (C - 1 <= j) hi = j;
        else if (C - 1 >= i) lo = i;
        else break;
    }
}
/* rough pass: each task scores H2_ROWS words for all n rows, keeps its C best per row and
   sets the rest to -infinity */
typedef struct { Model *m; int n, C; float *logits; int vlim, nmain; const int *list; int nlist; } HSCtx;
static void head_task(void *v, int task, int th) {
    (void)th;
    HSCtx *c = (HSCtx *)v;
    Model *m = c->m;
    const QMat *W = &m->head2;
    int V = m->c[C_VOCAB], D = m->c[C_HIDDEN], nb = D / QBLOCK, C = c->C;
    /* tasks below nmain: H2_ROWS consecutive words (up to vlim); the last one: the word list */
    const int *list = task < c->nmain ? NULL : c->list;
    int64_t r0 = list ? 0 : (int64_t)task * H2_ROWS;
    int nr = list ? c->nlist : (int)((r0 + H2_ROWS < c->vlim ? r0 + H2_ROWS : c->vlim) - r0);
    size_t rb = W->row_bytes;
    float res[4 * HEAD_NT];   /* Task 4.7.3: 4 Q2 rows per q2_dot4 call, res[j * c->n + t] */
    for (int i = 0; i < nr; ) {
        int64_t r = list ? list[i] : r0 + i;
        if (!list && i + 4 <= nr) {   /* Task 4.7.3: 4 contiguous rows at once; tails and lists stay single-row */
            if (i + 6 < nr) prefetch_lines(W->data + (size_t)(r + 6) * rb, 2 * rb);   /* 2 short rows ahead */
            q2_dot4(W->data + (size_t)r * rb, rb, nb, c->n, m->qa, m->qad, D, res);
            for (int j = 0; j < 4; j++)
                for (int t = 0; t < c->n; t++) c->logits[(size_t)t * V + r + j] = res[j * c->n + t];
            i += 4;
        } else {
            if (!list && i + 2 < nr) prefetch_lines(W->data + (size_t)(r + 2) * rb, rb);   /* 2 short rows ahead */
            q2_dot(W->data + (size_t)r * rb, nb, c->n, m->qa, m->qad, D, res);
            for (int t = 0; t < c->n; t++) c->logits[(size_t)t * V + r] = res[t];
            i++;
        }
    }
    int k = nr < C ? nr : C;
    for (int t = 0; t < c->n; t++) {
        float *lg = c->logits + (size_t)t * V;
        size_t o = ((size_t)task * HEAD_NT + t) * C;
        float tv[H2_ROWS]; int ti[H2_ROWS];
        for (int i = 0; i < nr; i++) { int r = list ? list[i] : (int)r0 + i; tv[i] = lg[r]; ti[i] = r; lg[r] = -INFINITY; }
        select_top(tv, ti, nr, k);
        float lo = INFINITY;
        for (int i = 0; i < k; i++) lo = tv[i] < lo ? tv[i] : lo;
        memcpy(m->cand + o, ti, sizeof(int) * k);
        memcpy(m->candv + o, tv, sizeof(float) * k);
        m->ncand[task * HEAD_NT + t] = k;
        /* this chunk alone has C scores >= lo, so the overall C best are all >= lo */
        m->cthr[task * HEAD_NT + t] = nr > C ? lo : -INFINITY;
    }
}
/* exact scores of the chosen candidates: EXACT_ROWS of them per task */
#define EXACT_ROWS 64
typedef struct { Model *m; const float *x; float *logits; int C; int k[HEAD_NT]; } EXCtx;
static void exact_task(void *v, int task, int th) {
    (void)th;
    EXCtx *c = (EXCtx *)v;
    Model *m = c->m;
    int D = m->c[C_HIDDEN], V = m->c[C_VOCAB], nb = D / QBLOCK, per = (c->C + EXACT_ROWS - 1) / EXACT_ROWS;
    int t = task / per, i1 = (task % per + 1) * EXACT_ROWS;
    if (i1 > c->k[t]) i1 = c->k[t];
    const int *sel = m->hsel + (size_t)t * c->C;
    for (int i = (task % per) * EXACT_ROWS; i < i1; i++) {
        float r;
        dot_rows(&m->lm_head, sel[i], 1, c->x + (size_t)t * D, D, m->qa + (size_t)t * D, m->qad + t * XD_ROW(nb), D, &r);
        c->logits[(size_t)t * V + sel[i]] = r;
    }
}
/* logits of n rows: all words (C == 0 or no 2-bit table) or the C best candidates (the
   others get -infinity). With vlim < the vocabulary only the words < vlim and those in
   list are looked at (the rest of logits is left as it was). Returns how many candidates
   the first row has (they are in m->hsel when n == 1), or 0 when all words were scored. */
static int head_scores_part(Model *m, const float *x, int n, float *logits, int C, int vlim, const int *list, int nlist) {
    if (!m->head2.data || C <= 0) { lm_head(m, x, n, logits); return 0; }
    int k0 = 0;
    int D = m->c[C_HIDDEN], V = m->c[C_VOCAB], nmain = (vlim + H2_ROWS - 1) / H2_ROWS;
    int ntask = nmain + (vlim < V && nlist > 0);
    for (int g = 0; g < n; g += HEAD_NT) {
        int ng = n - g < HEAD_NT ? n - g : HEAD_NT;
        const float *xg = x + (size_t)g * D;
        float *lg0 = logits + (size_t)g * V;
        quant_rows(xg, ng, D, D, m->qa, m->qad);
        HSCtx c = {m, ng, C, lg0, vlim, nmain, list, nlist};
        { MP_BEGIN; pool_run(head_task, &c, ntask); MP_END(MP_SCREEN); }
        if (profile) {
            profile->screen_rows[profile->phase] += (uint64_t)ng;
            profile->screen_candidates[profile->phase] += (uint64_t)ng * (vlim + (vlim < V ? nlist : 0));
        }
        MP_BEGIN;
        /* the C best of all tasks' candidates, then those scored exactly (on all threads) */
        EXCtx e = {m, xg, lg0, C, {0}};
        for (int t = 0; t < ng; t++) {
            float thr = -INFINITY;
            for (int k = 0; k < ntask; k++) thr = m->cthr[k * HEAD_NT + t] > thr ? m->cthr[k * HEAD_NT + t] : thr;
            int tot = 0;
            for (int k = 0; k < ntask; k++) {
                size_t o = ((size_t)k * HEAD_NT + t) * C;
                int nk = m->ncand[k * HEAD_NT + t];
                for (int i = 0; i < nk; i++)
                    if (m->candv[o + i] >= thr) { m->mcand[tot] = m->cand[o + i]; m->mcandv[tot] = m->candv[o + i]; tot++; }
            }
            select_top(m->mcandv, m->mcand, tot, C);
            e.k[t] = tot < C ? tot : C;
            if (g + t == 0) k0 = e.k[0];
            memcpy(m->hsel + (size_t)t * C, m->mcand, sizeof(int) * e.k[t]);
        }
        int per = (C + EXACT_ROWS - 1) / EXACT_ROWS;
        MP_END(MP_SELECT);
        if (profile) for (int t = 0; t < ng; ++t) profile->rescored[profile->phase] += (uint64_t)e.k[t];
        { MP_BEGIN; pool_run(exact_task, &e, ng * per); MP_END(MP_RESCORE); }
    }
    return k0;
}
static void head_scores(Model *m, const float *x, int n, float *logits, int C) {
    head_scores_part(m, x, n, logits, C, m->c[C_VOCAB], NULL, 0);
}
static int argmax(const float *x, int n);
/* Committed-history-only shortlist trial. The on-disk and bookmark ABI always
   sees the original ledger. No token history is copied or retained by the pilot
   beyond the same bounded rare-ID/seen representation as the baseline. */
typedef struct DraftWordsPilot {
    int alt, active, winner, depth, phase, bucket, complete, next_phase, room;
    int rounds[2], outputs[2], hold, offered, native, trial_left;
    double elapsed[2], start, last_switch, owed[2];
    uint8_t *seen; int *dx, ndx, total, novel;
} DraftWordsPilot;
enum { DW_MIN = 8, DW_HOLD = 32, DW_CONTEXT = 512 };
static void words_note_one(int t, int cutoff, uint8_t *seen, int *dx, int *ndx, int *total, int *novel) {
    ++*total;
    if (t < cutoff || ((seen[t >> 3] >> (t & 7)) & 1)) return;
    ++*novel;  /* once saturated, untracked IDs still count, even on a repeat */
    if (*ndx >= DX_MAX) return;
    seen[t >> 3] |= (uint8_t)(1u << (t & 7)); dx[(*ndx)++] = t;
}
void model_draft_words_end(Model *m) {
    DraftWordsPilot *w = m->words_pilot;
    if (!w) return;
    free(w->seen); free(w->dx); free(w); m->words_pilot = NULL;
}
static void words_reason(const char *why) { if (profile) profile->words_reason = why; }
static int words_effective(Model *m) {
    DraftWordsPilot *w = m->words_pilot;
    int alt = w && w->active;
    int cutoff = alt ? w->alt : m->draft_v, novel = alt ? w->novel : m->dn_new;
    int total = alt ? w->total : m->dn_tot, V = m->c[C_VOCAB];
    return !m->head2.data || m->draft_c <= 0 || cutoff >= V ||
           (!m->d_strict && (int64_t)novel * 16 > total) ? V : cutoff;
}
void model_draft_words_begin(Model *m, const char *inactive, int depth, int phase) {
    model_draft_words_end(m);
    if (profile) {
        profile->words_base = profile->words_current = m->draft_v;
        profile->words_effective = words_effective(m);
    }
    /* Only admit a freshly prefilled CPU-only, contiguous text history.
       The caller excludes cache/continuation, tool policies and sampling. */
    if (!inactive && (!m->mtp.on || m->gpu || m->ss || m->df.on || m->qsp || m->qssd || m->skip))
        inactive = "unsupported-backend-or-path";
    if (!inactive && (!m->head2.data || !m->dx || !m->dseen || !m->hist || m->draft_c <= 0 ||
        m->draft_c > m->head_capacity || m->head2.rows < m->c[C_VOCAB])) inactive = "no-shortlist-capacity";
    if (!inactive && (m->dn_tot != m->pos || m->spec_rows || !m->mtp.have_pend)) inactive = "ambiguous-history";
    int alt = (m->draft_v / 3 / H2_ROWS) * H2_ROWS;
    if (!inactive && (alt < H2_ROWS || alt < m->draft_c || alt >= m->draft_v)) inactive = "no-distinct-candidate";
    if (inactive) { words_reason(inactive); return; }
    DraftWordsPilot *w = calloc(1, sizeof *w);
    if (!w) { words_reason("pilot-allocation"); return; }
    w->alt = alt; w->depth = depth; w->phase = phase; w->bucket = m->pos / DW_CONTEXT;
    m->words_pilot = w;
    if (profile) { profile->request_scratch += sizeof *w; profile->words_alt = alt; }
    words_reason("baseline-warmup");
}
void model_draft_words_round(Model *m, int complete, int phase, int remaining) {
    DraftWordsPilot *w = m->words_pilot;
    if (w) { w->complete = complete; w->next_phase = phase; w->room = remaining; }
}
static int words_switch(Model *m, DraftWordsPilot *w, int alt) {
    if (alt == w->active) return 1;
    double start = now_sec();
    if (alt) {
        int V = m->c[C_VOCAB];
        if (m->dn_tot != m->pos || m->spec_rows) goto unsafe;
        size_t bytes = (size_t)V / 8 + 1;
        if (!w->seen) {
            w->seen = malloc(bytes); w->dx = malloc(DX_MAX * sizeof *w->dx);
            if (!w->seen || !w->dx) { words_reason("ledger-allocation"); goto fail; }
            if (profile) profile->request_scratch += bytes + DX_MAX * sizeof *w->dx;
        }
        memset(w->seen, 0, bytes); w->ndx = w->total = w->novel = 0;
        for (int i = 0; i < m->pos; ++i) {
            int t = m->hist[i];
            if ((unsigned)t >= (unsigned)V) goto unsafe;
            words_note_one(t, w->alt, w->seen, w->dx, &w->ndx, &w->total, &w->novel);
        }
    }
    w->active = alt;
    w->last_switch = now_sec() - start;
    if (profile) { ++profile->words_transitions; profile->words_current = alt ? w->alt : m->draft_v;
                   profile->words_switch_s += w->last_switch; }
    return 1;
unsafe:
    words_reason("ambiguous-history");
fail:
    if (profile) { profile->words_current = m->draft_v; profile->words_switch_s += now_sec() - start; }
    model_draft_words_end(m); return 0;
}
/* Called only after canonical commit/recovery, before producing the next
   proposal. The preceding producer and all rejected verification rows belong
   to the just-finished round; bookkeeping/rebuild here is charged to the next.
   Never compare different depth, output phase or 512-position context band. */
static void words_boundary(Model *m, int committed, int next_depth) {
    DraftWordsPilot *w = m->words_pilot;
    if (!w) return;
    double end = now_sec(), cost = end - w->start;
    if (w->next_phase < 0) {
        /* A guard can substitute output based on the speculative row grouping.
           Stop the pilot at this commit seam, before generating another guess. */
        if (profile) { profile->words_current = m->draft_v; ++profile->words_skipped; }
        words_reason("guarded-thinking"); model_draft_words_end(m); return;
    }
    int bucket = m->pos / DW_CONTEXT, a = w->active, choice = a;
    int same = next_depth == w->depth && w->next_phase == w->phase && bucket == w->bucket;
    /* HC MTP without chaining has one native proposal; with confidence-gated
       chaining, offered width varies cleanly in 1..max_w. */
    int max_w = (m->mtp.hc && !m->mtp.hc_chain) ? 1 : w->depth;
    int next_width = (m->mtp.hc && !m->mtp.hc_chain) ? 1 : next_depth;
    int valid = w->complete && w->native && w->offered >= 1 && w->offered <= max_w && same &&
                w->start > 0 && isfinite(cost) && cost > 0;
    if (!valid) {
        if (profile) ++profile->words_skipped;
        /* A copied/truncated round is not a neural timing sample. Carry only
           its attributable switch tax to the next eligible sample of this arm. */
        if (same) w->owed[a] += w->last_switch;
        if (!same && next_depth > 0) {
            /* No evidence transfers to another stratum. */
            w->winner = w->hold = w->trial_left = choice = 0;
            w->owed[0] = w->owed[1] = 0;
            memset(w->rounds, 0, sizeof w->rounds); memset(w->outputs, 0, sizeof w->outputs);
            memset(w->elapsed, 0, sizeof w->elapsed); words_reason("stratum-reset");
        }
    } else {
        cost += w->owed[a]; w->owed[a] = 0;
        if (profile) { ++profile->words_samples[a]; profile->words_tokens[a] += committed; profile->words_elapsed[a] += cost; }
        if (w->hold > 0) --w->hold;
        else {
            ++w->rounds[a]; w->outputs[a] += committed; w->elapsed[a] += cost;
            if (w->rounds[a] >= DW_MIN) {
                int other = 1 - a;
                if (w->rounds[other] >= DW_MIN) {
                    int incumbent = w->winner, challenger = 1 - incumbent;
                    double old = w->elapsed[incumbent] / w->outputs[incumbent];
                    double trial = w->elapsed[challenger] / w->outputs[challenger];
                    if (trial < old * 0.93) w->winner = challenger;
                    choice = w->winner; w->hold = DW_HOLD; w->trial_left = 0;
                    memset(w->rounds, 0, sizeof w->rounds); memset(w->outputs, 0, sizeof w->outputs);
                    memset(w->elapsed, 0, sizeof w->elapsed); words_reason(choice ? "alternate-cooldown" : "baseline-cooldown");
                } else if (w->room >= DW_MIN * (next_width + 1) + 2 &&
                           DW_CONTEXT - m->pos % DW_CONTEXT >= DW_MIN * (next_width + 1) + 2) {
                    choice = other; w->trial_left = 2 * DW_MIN; words_reason(other ? "alternate-trial" : "baseline-recheck");
                } else words_reason("insufficient-window");
            }
        }
    }
    if (next_depth > 0 && w->trial_left && choice == a && a != w->winner) {
        /* Bounded depth (SPEC_MAX) and minimum count (DW_MIN). Reserve enough
           output, context and same-band room even if every next guess is accepted. */
        int need = (DW_MIN - w->rounds[a]) * (next_width + 1) + 2;
        int short_window = w->room < need || DW_CONTEXT - m->pos % DW_CONTEXT < need;
        if (--w->trial_left == 0 || short_window) {
            /* A copy-heavy or shortened trial must not silently become policy. */
            choice = w->winner; w->hold = DW_HOLD;
            memset(w->rounds, 0, sizeof w->rounds); memset(w->outputs, 0, sizeof w->outputs);
            memset(w->elapsed, 0, sizeof w->elapsed);
            words_reason(short_window ? "shortened-trial-revert" : "inconclusive-cooldown");
        }
    }
    w->last_switch = 0;
    w->start = end;  /* includes the next switch/rebuild; never times a producer twice */
    if (!words_switch(m, w, choice)) return;
    w->phase = w->next_phase; w->depth = next_depth; w->bucket = bucket;
    w->native = w->offered = w->complete = 0;
}

/* the draft layer's guess for one row: its best word among the draft words */
static int draft_best(Model *m, const float *x, float *logits) {
    int V = m->c[C_VOCAB];
    DraftWordsPilot *w = m->words_pilot;
    int alt = w && w->active, cutoff = alt ? w->alt : m->draft_v;
    /* all words when the chat keeps bringing new rare ones (e.g. a language written with them) */
    int effective = words_effective(m);
    if (profile && profile->words_reason) profile->words_effective = effective;
    if (effective == V) {
        if (profile) {
            ++profile->draft_full;
            ++profile->draft_widen[!m->head2.data ? MP_WIDE_INDEX : m->draft_c <= 0 ? MP_WIDE_DISABLED :
                                    cutoff >= V ? MP_WIDE_LIMIT : MP_WIDE_RARE];
        }
        int k = head_scores_part(m, x, 1, logits, m->draft_c, V, NULL, 0);
        int best = 0;
        float b1 = -INFINITY, b2 = -INFINITY;
        if (k > 0) {
            best = m->hsel[0];
            b1 = logits[best];
            for (int i = 1; i < k; i++) {
                int id = m->hsel[i];
                float v = logits[id];
                if (v > b1) { b2 = b1; b1 = v; best = id; }
                else if (v > b2) b2 = v;
            }
        } else {
            best = 0;
            b1 = logits[0];
            for (int i = 1; i < V; i++) {
                float v = logits[i];
                if (v > b1) { b2 = b1; b1 = v; best = i; }
                else if (v > b2) b2 = v;
            }
        }
        m->mtp.best_margin = (isfinite(b1) && isfinite(b2) && b1 > b2) ? (b1 - b2) : 0.0f;
        return best;
    }
    if (profile) ++profile->draft_restricted;
    int k = head_scores_part(m, x, 1, logits, m->draft_c, cutoff, alt ? w->dx : m->dx, alt ? w->ndx : m->ndx);
    int best = m->hsel[0];
    float b1 = logits[best], b2 = -INFINITY;
    for (int i = 1; i < k; i++) {
        int id = m->hsel[i];
        float v = logits[id];
        if (v > b1) { b2 = b1; b1 = v; best = id; }
        else if (v > b2) b2 = v;
    }
    m->mtp.best_margin = (isfinite(b1) && isfinite(b2) && b1 > b2) ? (b1 - b2) : 0.0f;
    return best;
}
/* remember the rarer words (ids >= draft_v) that come up, so the draft layer can guess them */
static void draft_note(Model *m, int base, const int *tok, const uint8_t *is_embed, int n) {
    if (!m->dseen || n <= 0) return;
    /* One small bookmark per call, not per input row. Sequential draft lookahead
       calls have width one, so rejection need not rescan a long prompt. */
    int b = base % (SPEC_MAX + 1);
    m->draft_mark[b].pos1 = base + 1;
    m->draft_mark[b].ndx = m->ndx; m->draft_mark[b].total = m->dn_tot;
    m->draft_mark[b].novel = m->dn_new;
    for (int i = 0; i < n; i++) {
        int t = tok[i];
        if (is_embed && is_embed[i]) {
            if (m->words_pilot) { model_draft_words_end(m); words_reason("mixed-history"); }
            continue;
        }
        words_note_one(t, m->draft_v, m->dseen, m->dx, &m->ndx, &m->dn_tot, &m->dn_new);
        DraftWordsPilot *w = m->words_pilot;
        if (w && w->active) words_note_one(t, w->alt, w->seen, w->dx, &w->ndx, &w->total, &w->novel);
    }
}
void model_draft_note_one(Model *m, int pos, int token) {
    draft_note(m, pos, &token, NULL, 1);
}
static int argmax(const float *x, int n) {
    int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b;
}



/* ------------------------------------------------------------------ multi-token prediction
   One extra decoder layer that sees the main model's hidden state for position p and the
   embedding of token p+1, and guesses token p+2. Its guesses are checked by the main model
   in one batched step; whatever is wrong is undone, so the output is exactly the same as
   without it - only faster when the guesses are right. */
static void mtp_rows(Model *m, const float *hid, const int *next, int slot0, int R, int want_logits) {
    Mtp *P = &m->mtp;
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    for (int r = 0; r < R; r++) {
        int s = slot0 + r, q = s + 1;   /* the input token sits at main position s+1 */
        int *p3 = P->rp + 3 * s;
        if (q < m->pos) memcpy(p3, m->rp + 3 * q, sizeof(int) * 3);
        else { int tp = m->nrp[m->pos - 1] + (q - m->pos); p3[0] = p3[1] = p3[2] = tp; }
    }
    /* input: projected token embedding + projected (normalised) main hidden state */
    float *e = m->X;
    for (int r = 0; r < R; r++) {
        dequant_row(&m->embed, next[r], m->tmp);
        rmsnorm(e + (size_t)r * D, m->tmp, P->enorm, D, m->eps, 1);
    }
    if (!P->hc) {
        for (int r = 0; r < R; r++) {
            memcpy(m->cat2 + (size_t)r * 2 * D, e + (size_t)r * D, sizeof(float) * D);
            rmsnorm(m->cat2 + (size_t)r * 2 * D + D, hid + (size_t)r * D, P->hnorm, D, m->eps, 1);
        }
        if (mm_needs_q8_input(m, &P->fc, R, 0, lut_is_sensitive(m)))
            quant_rows(m->cat2, R, 2 * D, 2 * D, m->qa, m->qad);
        MMJob j = job(&P->fc, R, m->cat2, 2 * D, m->qa, m->qad, m->H, D);
        mm_run(m, &j, 1);
    } else {
        int sens = lut_is_sensitive(m);
        if (mm_needs_q8_input(m, &P->e_proj, R, 0, sens))
            quant_rows(e, R, D, D, m->qa, m->qad);
        MMJob j = job(&P->e_proj, R, e, D, m->qa, m->qad, m->Y, D);
        mm_run(m, &j, 1);
        for (int r = 0; r < R; r++)
            for (int s = 0; s < HC; s++)
                rmsnorm(m->cat2 + (size_t)r * W + s * D, hid + (size_t)r * W + s * D, P->hnorm + s * D, D, m->eps, 1);
        if (mm_needs_q8_input(m, &P->h_proj, R * HC, 0, sens))
            quant_rows(m->cat2, R * HC, D, D, m->qa, m->qad);
        j = job(&P->h_proj, R * HC, m->cat2, D, m->qa, m->qad, m->H, D);
        mm_run(m, &j, 1);
        for (int r = 0; r < R; r++)
            for (int s = 0; s < HC; s++) axpy_f32(m->H + (size_t)r * W + s * D, 1.0f, m->Y + (size_t)r * D, D);
    }
    int save = m->slot0;
    m->slot0 = slot0;
    /* The MTP layer is never paged, even when target KV uses a spill file. */
    { MP_BEGIN; (void)layer_forward(m, &P->L, R, 0); MP_END(MP_DRAFT_LAYER); }
    m->slot0 = save;
    if (m->mtp_dump) {   /* test hook: logits of every row */
        if (!P->hc) for (int r = 0; r < R; r++) rmsnorm(m->X + (size_t)r * D, m->H + (size_t)r * D, P->norm, D, m->eps, 1);
        else hyper_in(m, &P->mixer, R, m->X, NULL);
        lm_head(m, m->X, R, m->mtp_dump + (size_t)slot0 * m->c[C_VOCAB]);
    }
    /* output: norm (Qwen3.5) or hyper-connection mixer (Qwen4) of the last row */
    float *out = m->X;
    if (!P->hc) {
        rmsnorm(out, m->H + (size_t)(R - 1) * D, P->norm, D, m->eps, 1);
        memcpy(P->chain, out, sizeof(float) * D);
    } else {
        if (R > 1) memmove(m->H, m->H + (size_t)(R - 1) * W, sizeof(float) * W);
        memcpy(P->chain, m->H, sizeof(float) * W);
        hyper_in(m, &P->mixer, 1, out, NULL);
    }
    if (want_logits) { MP_BEGIN; P->best = draft_best(m, out, P->logits); MP_END(MP_DRAFT_HEAD); }
}
/* draft k tokens starting from MTP slot `slot` whose row was just computed into logits */
static int mtp_chain(Model *m, int slot, int k, int *drafts) {
    Mtp *P = &m->mtp;
    int n = 0;
    drafts[n++] = P->best;
    int allow_chain = !P->hc || P->hc_chain;
    float min_margin = P->hc ? P->hc_margin : P->moe_margin;
    /* further drafts reuse the MTP layer on its own output (confidence-gated when min_margin > 0) */
    while (n < k && allow_chain && slot + n < m->ctx - 1) {
        if (min_margin > 0.0f && P->best_margin < min_margin) break;
        memcpy(P->spec_hid, P->chain, sizeof(float) * (size_t)P->HW);
        mtp_rows(m, P->spec_hid, &drafts[n - 1], slot + n, 1, 1);
        drafts[n++] = P->best;
    }
    return n;
}
/* An active request owns one transient table of positions, never token contents.
   Direct-mapped replacement can lose a hit; no hash can certify one. The virtual
   query ends at current (not yet forwarded). Neither it nor the latest row
   lacking a committed continuation is inserted. */
enum { CI_LEVELS=3, CI_BUCKETS=1024, CI_SPAN=4096, CI_MIN=24 };
typedef struct CopyIndex {
    int end1[CI_LEVELS][CI_BUCKETS], cursor;
    int count, match, proposal[SPEC_MAX];
} CopyIndex;
static const int ci_width[CI_LEVELS] = {3, 6, 12};
static unsigned ci_key(const int *p, int n, int last) {
    uint32_t x=2166136261u;
    for (int i=0;i<n-1;i++) x=(x ^ (uint32_t)p[i])*16777619u;
    x=(x ^ (uint32_t)last)*16777619u;
    return (x ^ (x>>16)) & (CI_BUCKETS-1);
}
void model_copy_index_end(Model *m) {
    if (!m || !m->ci_active) return;
    free(m->ci); m->ci=NULL; m->ci_active=0; m->ci_floor=0;
    /* Indexed confidence is local to the turn, not a legacy DFlash observation. */
    m->ci_last=m->ci_full=0;
}
void model_copy_index_begin(Model *m, int floor) {
    model_copy_index_end(m);
    if (m && floor>=0 && floor<=m->pos) {
        m->ci_active=1; m->ci_floor=floor; m->ci_last=m->ci_full=0;
    }
}
size_t model_copy_index_bytes(const Model *m) { return m && m->ci ? sizeof(CopyIndex) : 0; }
int model_copy_index_limit(const Model *m, int independent) {
    int cap=model_spec_limit(m);
    if (!cap || !m->copy_on || m->qsp || m->qssd || m->skip || m->ple.ring || m->ss ||
        (independent && m->gpu)) return 0;
    for (int l=0;l<m->c[C_LAYERS];l++) if (m->layers[l].has_idx) return 0;
    return cap<m->copy_max ? cap : m->copy_max;
}
/* Returns -1 on resource/invalidation failure (use ordinary for the turn),
   zero on miss, otherwise a bounded proposal. All writes are derived from the
   post-commit history, never the temporary FWD_SPEC extent or snapshot data. */
int model_copy_index_probe(Model *m, int current, int cap, int periodic, int *out) {
    if (!m || !m->ci_active || m->spec_rows || !out || cap<1 ||
        (unsigned)current>=(unsigned)model_vocab(m)) return -1;
    if (profile) ++profile->copy_attempts;
    int n=m->pos, floor=m->ci_floor;
    if (cap>SPEC_MAX) cap=SPEC_MAX;
    if (floor<0 || floor>n) return -1;
    if (n-floor<CI_MIN) return 0;
    if (floor<n-CI_SPAN) floor=n-CI_SPAN;
    if (!m->ci) {
        m->ci=(CopyIndex*)calloc(1,sizeof *m->ci);
        if (!m->ci) return -1;
        if (rm_store(m)->watch) rm_recount(rm_store(m));
    }
    CopyIndex *ix=m->ci;
    ix->count=ix->match=0;
    const int *h=m->hist;
    if (ix->cursor<floor) ix->cursor=floor;
    if (ix->cursor>n-1) return -1;
    for (int e=ix->cursor;e<n-1;e++) {
        for (int t=0;t<CI_LEVELS;t++) {
            int w=ci_width[t]; if (e-floor<w-1) break;
            ix->end1[t][ci_key(h+(e-(w-1)),w,h[e])]=e+1;
        }
    }
    ix->cursor=n-1;
    int end=-1, best=0;
    for (int t=CI_LEVELS-1;t>=0;t--) {
        int w=ci_width[t];
        int e=ix->end1[t][ci_key(h+(n-(w-1)),w,current)]-1;
        if (e<floor || e>=n-1 || e-floor<w-1 || h[e]!=current ||
            memcmp(h+(e-(w-1)),h+(n-(w-1)),(size_t)(w-1)*sizeof *h)) continue;
        while (w<64 && w<=e-floor && h[e-w]==h[n-w]) ++w;
        if (w>best || (w==best && e>end)) { end=e; best=w; }
    }
    if (end<0) return 0;
    int have=n-1-end;
    if (!periodic && cap>have) cap=have;
    for (int k=0;k<cap;k++) {
        /* Periodic DFlash continuation can only refer backwards. For native
           or standalone proposals never copy beyond earlier committed rows. */
        int v=k<have ? h[end+1+k] : k==have ? current : out[k-have-1];
        if ((unsigned)v>=(unsigned)model_vocab(m)) return -1;
        ix->proposal[k]=out[k]=v;
    }
    ix->count=cap; ix->match=best;
    return cap;
}
static int indexed_block(const Model *m, int cap, int *out, int *len) {
    int n=m->ci ? m->ci->count : 0;
    if (n>cap) n=cap;
    if (n>0) memcpy(out,m->ci->proposal,(size_t)n*sizeof *out);
    if (len) *len=n>0 ? m->ci->match : 0;
    return n;
}
void model_copy_index_selected(int n) { if (n>0) mp_copy_selected(n,1); }

/* Universal request-local O(1) 4-way 3-gram + syntax-indentation speculative drafter
   for pure-attention dense and MoE models without a neural MTP/DFlash drafter. */
#define AC_BUCKETS 4096
typedef struct AutoCopy {
    int32_t tri[AC_BUCKETS][4];
    int32_t bi[AC_BUCKETS][4];
    int32_t stem[AC_BUCKETS][2];
    int cursor, streak, consec_zero, cooldown;
} AutoCopy;

static uint32_t ac_hash3(int a, int b, int c) {
    uint32_t x = 2166136261u;
    x = (x ^ (uint32_t)a) * 16777619u;
    x = (x ^ (uint32_t)b) * 16777619u;
    x = (x ^ (uint32_t)c) * 16777619u;
    return (x ^ (x >> 16)) & (AC_BUCKETS - 1);
}

static uint32_t ac_hash2(int a, int b) {
    uint32_t x = 2166136261u;
    x = (x ^ (uint32_t)a) * 16777619u;
    x = (x ^ (uint32_t)b) * 16777619u;
    return (x ^ (x >> 16)) & (AC_BUCKETS - 1);
}

static uint32_t ac_hash_bytes(const uint8_t *p, int n) {
    uint32_t x = 2166136261u;
    for (int i = 0; i < n; i++) x = (x ^ (uint32_t)p[i]) * 16777619u;
    return (x ^ (x >> 16)) & (AC_BUCKETS - 1);
}

static int ac_bad_tok(const Model *m, int id) {
    return id < 0 || id >= m->c[C_VOCAB] || id >= m->tok.n_vocab ||
           (m->tok.is_special && m->tok.is_special[id]);
}

static int ac_ident_start(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static int ac_ident_char(uint8_t c) {
    return ac_ident_start(c) || (c >= '0' && c <= '9');
}

/* Optional leading space + [A-Za-z_][A-Za-z0-9_]{2,} identifier stem (bridges BPE leading-space/backtick splits). */
static int ac_ident_stem(const Tokenizer *tok, int id, const uint8_t **out_p, int *out_n) {
    int len = 0;
    const uint8_t *b = tok_bytes(tok, id, &len);
    if (!b || len <= 0) return 0;
    if (b[0] == ' ') { b++; len--; }
    if (len < 3 || len > 32 || !ac_ident_start(b[0])) return 0;
    for (int i = 1; i < len; i++) if (!ac_ident_char(b[i])) return 0;
    *out_p = b;
    *out_n = len;
    return 1;
}

/* Pure in-word BPE sub-token continuation (no leading whitespace, strictly identifier chars). */
static int ac_is_subword_cont(const Tokenizer *tok, int id) {
    int len = 0;
    const uint8_t *b = tok_bytes(tok, id, &len);
    if (!b || len < 1 || len > 24) return 0;
    for (int i = 0; i < len; i++) if (!ac_ident_char(b[i])) return 0;
    return 1;
}

/* True for code operators/delimiters, numbers, uppercase/underscore symbols, or long identifiers (>= 5 chars). */
static int ac_is_code_anchor(const Tokenizer *tok, int id) {
    int len = 0;
    const uint8_t *b = tok_bytes(tok, id, &len);
    if (!b || len <= 0) return 0;
    while (len > 0 && (b[0] == ' ' || b[0] == '\t')) { b++; len--; }
    if (len <= 0) return 0;
    int all_id = 1;
    for (int i = 0; i < len; i++) {
        uint8_t c = b[i];
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || c == '_' ||
            c == '{' || c == '}' || c == '(' || c == ')' || c == '[' || c == ']' ||
            c == ';' || c == '=' || c == '<' || c == '>' || c == '/' || c == '*' ||
            c == '&' || c == '|' || c == '+' || c == '!' || c == '~' || c == '^' ||
            c == '%' || c == '#' || c == '@' || c == '$' || c == '\\' || c == ':')
            return 1;
        if (!ac_ident_char(c)) all_id = 0;
    }
    return all_id && len >= 5;
}

static int ac_starts_with_kw(const uint8_t *s, int n, const char *kw) {
    int klen = (int)strlen(kw);
    return n >= klen && memcmp(s, kw, (size_t)klen) == 0;
}

static int ac_is_py_block_start(const uint8_t *s, int n) {
    return ac_starts_with_kw(s, n, "def ") || ac_starts_with_kw(s, n, "class ") ||
           ac_starts_with_kw(s, n, "if ") || ac_starts_with_kw(s, n, "elif ") ||
           ac_starts_with_kw(s, n, "else:") || ac_starts_with_kw(s, n, "for ") ||
           ac_starts_with_kw(s, n, "while ") || ac_starts_with_kw(s, n, "try:") ||
           ac_starts_with_kw(s, n, "except") || ac_starts_with_kw(s, n, "finally:") ||
           ac_starts_with_kw(s, n, "with ") || ac_starts_with_kw(s, n, "async ") ||
           ac_starts_with_kw(s, n, "match ") || ac_starts_with_kw(s, n, "case ");
}

static int ac_is_block_exit_stmt(const uint8_t *s, int n) {
    return ac_starts_with_kw(s, n, "return;") || ac_starts_with_kw(s, n, "return ") ||
           ac_starts_with_kw(s, n, "break;") || ac_starts_with_kw(s, n, "continue;") ||
           ac_starts_with_kw(s, n, "goto ");
}

static int ac_seq_at(const int *hist, int nhist, const int *tail, int i) {
    return i < nhist ? hist[i] : tail[i - nhist];
}

/* Tokenizer-exact (\s+(?!\S) aware) block-delta indentation predictor for a token stream ending in '\n'. */
static int ac_predict_indent(const Model *m, const int *hist, int nhist, const int *tail, int ntail) {
    int total = nhist + ntail;
    if (total < 1) return -1;
    int last_id = ac_seq_at(hist, nhist, tail, total - 1);
    if (ac_bad_tok(m, last_id)) return -1;
    int llen = 0;
    const uint8_t *lb = tok_bytes(&m->tok, last_id, &llen);
    if (!lb || llen <= 0 || lb[llen - 1] != '\n') return -1;

    /* Strip trailing CR/LF from last_id (handles merged tokens like " }\n\n" or " {\n"). */
    int end_len = llen;
    while (end_len > 0 && (lb[end_len - 1] == '\n' || lb[end_len - 1] == '\r')) end_len--;
    int nl_count = llen - end_len;

    /* Reconstruct the just-finished line's bytes (up to 256 bytes) walking backward up to 32 tokens. */
    uint8_t rev[256];
    int rlen = 0, first_tok_idx = total - 1, found_prev_nl = 0;
    int scan_idx = total - 1;
    if (end_len == 0) {
        /* Pure newline token ("\n" or "\n\n"): step back to preceding token; blank line ("\n\n") keeps indent only if indented. */
        scan_idx = total - 2;
        if (scan_idx < 0) return -1;
    } else {
        for (int p = end_len - 1; p >= 0; p--) {
            if (lb[p] == '\n') { found_prev_nl = 1; break; }
            if (rlen < (int)sizeof rev) rev[rlen++] = lb[p];
        }
        scan_idx = total - 2;
    }
    int min_idx = scan_idx - 31;
    if (min_idx < 0) min_idx = 0;
    for (int i = scan_idx; !found_prev_nl && i >= min_idx; i--) {
        int id = ac_seq_at(hist, nhist, tail, i);
        if (ac_bad_tok(m, id)) break;
        int bl = 0;
        const uint8_t *bb = tok_bytes(&m->tok, id, &bl);
        if (!bb || bl <= 0) continue;
        int hit = -1;
        for (int p = bl - 1; p >= 0; p--) {
            if (bb[p] == '\n') { hit = p; break; }
        }
        int start_p = hit >= 0 ? hit + 1 : 0;
        for (int p = bl - 1; p >= start_p; p--) {
            if (rlen < (int)sizeof rev) rev[rlen++] = bb[p];
        }
        if (start_p < bl) first_tok_idx = i;
        if (hit >= 0) { found_prev_nl = 1; break; }
    }
    if (rlen <= 0) return -1;

    uint8_t line[256];
    for (int i = 0; i < rlen; i++) line[i] = rev[rlen - 1 - i];
    int cur_spaces = 0, cur_tabs = 0;
    while (cur_spaces < rlen && line[cur_spaces] == ' ') cur_spaces++;
    if (cur_spaces == 0) {
        while (cur_tabs < rlen && line[cur_tabs] == '\t') cur_tabs++;
    }
    if (nl_count >= 2 && end_len == 0 && cur_spaces == 0 && cur_tabs == 0) return -1;

    /* Strip trailing // single-line comments (outside quotes) to inspect effective code start & end. */
    int code_start = cur_spaces > 0 ? cur_spaces : cur_tabs;
    int code_end = rlen;
    {
        int in_sq = 0, in_dq = 0;
        for (int i = code_start; i < rlen; i++) {
            uint8_t c = line[i];
            if (c == '\\' && (in_sq || in_dq) && i + 1 < rlen) { i++; continue; }
            if (c == '\'' && !in_dq) in_sq = !in_sq;
            else if (c == '"' && !in_sq) in_dq = !in_dq;
            else if (!in_sq && !in_dq && c == '/' && i + 1 < rlen && line[i + 1] == '/') { code_end = i; break; }
        }
    }
    while (code_end > code_start && (line[code_end - 1] == ' ' || line[code_end - 1] == '\t' || line[code_end - 1] == '\r'))
        code_end--;
    int code_len = code_end - code_start;
    uint8_t last_ch = code_len > 0 ? line[code_end - 1] : 0;

    int block_open = (last_ch == '{') ||
        (last_ch == ':' && ((cur_spaces > 0 || cur_tabs > 0) || ac_is_py_block_start(line + code_start, code_len)));
    int block_exit = (last_ch == ';') && ac_is_block_exit_stmt(line + code_start, code_len);

    if (cur_tabs > 0) {
        int target_tabs = cur_tabs;
        if (block_open) target_tabs = cur_tabs + 1;
        else if (block_exit && cur_tabs >= 2) target_tabs = cur_tabs - 1;
        if (target_tabs < 1 || target_tabs > 16) return -1;
        static const uint8_t TABS[17] = "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t";
        int tid = tok_piece_id(&m->tok, TABS, target_tabs);
        return (tid >= 0 && !ac_bad_tok(m, tid)) ? tid : -1;
    }

    /* Measure whether this tokenizer uses \s+(?!\S) (leaves 1 leading space for the next word/punct). */
    int first_ws_len = 0;
    if (cur_spaces > 0 && first_tok_idx >= 0 && first_tok_idx < total) {
        int fid = ac_seq_at(hist, nhist, tail, first_tok_idx);
        int flen = 0;
        const uint8_t *fb = tok_bytes(&m->tok, fid, &flen);
        if (fb && flen >= 1 && flen <= 32) {
            int all_sp = 1;
            for (int j = 0; j < flen; j++) if (fb[j] != ' ') { all_sp = 0; break; }
            if (all_sp) first_ws_len = flen;
        }
    }
    int leave_one = (cur_spaces > 0 && first_ws_len > 0 && cur_spaces > first_ws_len) ? 1
                  : (cur_spaces > 0 && first_ws_len == cur_spaces) ? 0
                  : (m->tok.spm ? 0 : 1);

    /* Detect 2-space vs 4-space indentation unit from recent lines (default 4). */
    int unit = 4;
    {
        int lim = total - 1, stop = lim - 96;
        if (stop < 0) stop = 0;
        for (int i = lim - 1; i >= stop; i--) {
            int id = ac_seq_at(hist, nhist, tail, i);
            if (ac_bad_tok(m, id)) continue;
            int bl = 0;
            const uint8_t *bb = tok_bytes(&m->tok, id, &bl);
            if (!bb || bl <= 0 || bb[bl - 1] != '\n' || i + 1 >= total) continue;
            int nid = ac_seq_at(hist, nhist, tail, i + 1);
            if (ac_bad_tok(m, nid)) continue;
            int nl = 0;
            const uint8_t *nb = tok_bytes(&m->tok, nid, &nl);
            if (!nb || nl < 1 || nl > 8) continue;
            int all_sp = 1;
            for (int j = 0; j < nl; j++) if (nb[j] != ' ') { all_sp = 0; break; }
            if (!all_sp) continue;
            int col = nl + leave_one;
            if (col == 2) { unit = 2; break; }
            if (col == 4) { unit = 4; break; }
        }
    }

    int target_col = cur_spaces;
    if (block_open) target_col = cur_spaces + unit;
    else if (block_exit && cur_spaces >= 2 * unit) target_col = cur_spaces - unit;
    if (target_col <= 0) return -1;

    int want_ws = target_col - leave_one;
    if (want_ws < 1 || want_ws > 32) return -1;
    static const uint8_t SPACES[33] = "                                ";
    int id = tok_piece_id(&m->tok, SPACES, want_ws);
    return (id >= 0 && !ac_bad_tok(m, id)) ? id : -1;
}

/* Markdown code-fence header: "```" followed by language tag ("c", "python", "json", ...) -> "\n". */
static int ac_code_fence_nl(const Model *m, int prev_tok, int current_tok) {
    if (ac_bad_tok(m, prev_tok) || ac_bad_tok(m, current_tok)) return -1;
    int plen = 0, clen = 0;
    const uint8_t *pb = tok_bytes(&m->tok, prev_tok, &plen);
    const uint8_t *cb = tok_bytes(&m->tok, current_tok, &clen);
    if (!pb || plen < 3 || memcmp(pb + plen - 3, "```", 3) != 0) return -1;
    if (!cb || clen < 1 || clen > 12) return -1;
    for (int i = 0; i < clen; i++) {
        uint8_t c = cb[i];
        int ok = ac_ident_char(c) || c == '+' || c == '#' || c == '-';
        if (!ok) return -1;
    }
    static const uint8_t NL[1] = { '\n' };
    int id = tok_piece_id(&m->tok, NL, 1);
    return (id >= 0 && !ac_bad_tok(m, id)) ? id : -1;
}

void model_auto_copy_reset(Model *m) {
    if (!m || !m->ac) return;
    memset(m->ac, 0, sizeof *m->ac);
}

void model_auto_copy_tick(Model *m) {
    if (m && m->ac && m->ac->cooldown > 0) m->ac->cooldown--;
}

void model_auto_copy_feedback(Model *m, int drafted, int accepted) {
    if (!m || !m->ac || drafted <= 0) return;
    if (accepted >= drafted) {
        m->ac->streak++;
        m->ac->consec_zero = 0;
        m->ac->cooldown = 0;
    } else if (accepted > 0) {
        m->ac->streak = 0;
        m->ac->consec_zero = 0;
        m->ac->cooldown = 0;
    } else {
        m->ac->streak = 0;
        m->ac->consec_zero++;
        if (m->c[C_EXPERTS] > 0 && m->ac->consec_zero >= 2) m->ac->cooldown = 6;
    }
}

int model_auto_copy_draft(Model *m, int current_tok, int max_k, int *out) {
    if (!m || !m->copy_on || m->spec_rows || !out || max_k < 1 || ac_bad_tok(m, current_tok)) return 0;
    int n = m->pos;
    if (n < 3) return 0;
    if (!m->ac) {
        m->ac = (AutoCopy *)calloc(1, sizeof *m->ac);
        if (!m->ac) return 0;
    }
    AutoCopy *ac = m->ac;
    if (ac->cursor > n - 1) memset(ac, 0, sizeof *ac);
    const int *h = m->hist;
    for (int e = ac->cursor; e < n - 1; e++) {
        if (e >= 2 && !ac_bad_tok(m, h[e - 2]) && !ac_bad_tok(m, h[e - 1]) && !ac_bad_tok(m, h[e])) {
            uint32_t b = ac_hash3(h[e - 2], h[e - 1], h[e]);
            ac->tri[b][3] = ac->tri[b][2];
            ac->tri[b][2] = ac->tri[b][1];
            ac->tri[b][1] = ac->tri[b][0];
            ac->tri[b][0] = e + 1;
        }
        if (m->syntax_spec) {
            if (e >= 1 && !ac_bad_tok(m, h[e - 1]) && !ac_bad_tok(m, h[e])) {
                uint32_t b2 = ac_hash2(h[e - 1], h[e]);
                ac->bi[b2][3] = ac->bi[b2][2];
                ac->bi[b2][2] = ac->bi[b2][1];
                ac->bi[b2][1] = ac->bi[b2][0];
                ac->bi[b2][0] = e + 1;
            }
            if (!ac_bad_tok(m, h[e]) && !ac_bad_tok(m, h[e + 1])) {
                const uint8_t *st = NULL;
                int slen = 0;
                if (ac_ident_stem(&m->tok, h[e], &st, &slen) && ac_is_subword_cont(&m->tok, h[e + 1])) {
                    uint32_t bs = ac_hash_bytes(st, slen);
                    ac->stem[bs][1] = ac->stem[bs][0];
                    ac->stem[bs][0] = e + 1;
                }
            }
        }
    }
    ac->cursor = n - 1;

    int best_e = -1, best_L = 0;
    if (!ac_bad_tok(m, h[n - 2]) && !ac_bad_tok(m, h[n - 1])) {
        uint32_t b = ac_hash3(h[n - 2], h[n - 1], current_tok);
        for (int s = 0; s < 4; s++) {
            int end1 = ac->tri[b][s];
            if (end1 <= 0) break;
            int e = end1 - 1;
            if (e < 2 || e >= n - 1) continue;
            if (h[e] != current_tok || h[e - 1] != h[n - 1] || h[e - 2] != h[n - 2]) continue;
            int w = 3;
            while (w < 64 && e - w >= 0 && n - w >= 0 && h[e - w] == h[n - w]) w++;
            if (w > best_L || (w == best_L && e > best_e)) {
                best_L = w;
                best_e = e;
            }
        }
    }

    int is_moe = m->c[C_EXPERTS] > 0;
    int min_L = (is_moe && ac->cooldown > 0) ? 4 : 3;
    if (best_L >= min_L && best_e >= 0) {
        int want = !is_moe ? (best_L >= 4 ? 7 : 4)
                           : ((best_L >= 7 || ac->streak >= 1) ? 7 : (best_L >= 4 ? 5 : 3));
        if (want > max_k) want = max_k;
        if (want > 7) want = 7;
        int have = n - 1 - best_e, cnt = 0;
        for (int k = 0; k < want; k++) {
            int v = k < have ? h[best_e + 1 + k] : k == have ? current_tok : out[k - have - 1];
            if (ac_bad_tok(m, v)) break;
            out[cnt++] = v;
        }
        if (cnt > 0) {
            if (m->syntax_spec && cnt < max_k && cnt < 7) {
                int ext[8];
                ext[0] = current_tok;
                for (int k = 0; k < cnt; k++) ext[1 + k] = out[k];
                int ind = ac_predict_indent(m, h, n, ext, 1 + cnt);
                if (ind >= 0) out[cnt++] = ind;
            }
            return cnt;
        }
    }

    /* M6.1 Priority 2: Unanimous code/technical 2-gram lookahead. */
    if (m->syntax_spec && ac->cooldown == 0 && !ac_bad_tok(m, h[n - 1]) &&
        (ac_is_code_anchor(&m->tok, h[n - 1]) || ac_is_code_anchor(&m->tok, current_tok))) {
        uint32_t b2 = ac_hash2(h[n - 1], current_tok);
        int match_e = -1, first_next = -1, second_next = -1, conflict = 0, agree2 = 1, nmatch = 0;
        for (int s = 0; s < 4; s++) {
            int end1 = ac->bi[b2][s];
            if (end1 <= 0) break;
            int e = end1 - 1;
            if (e < 1 || e >= n - 1) continue;
            if (h[e] != current_tok || h[e - 1] != h[n - 1]) continue;
            int nxt = h[e + 1];
            if (ac_bad_tok(m, nxt)) { conflict = 1; break; }
            if (nmatch == 0) {
                match_e = e;
                first_next = nxt;
                second_next = (e + 2 < n && !ac_bad_tok(m, h[e + 2])) ? h[e + 2] : -1;
            } else {
                if (nxt != first_next) { conflict = 1; break; }
                int nxt2 = (e + 2 < n && !ac_bad_tok(m, h[e + 2])) ? h[e + 2] : -1;
                if (nxt2 != second_next) agree2 = 0;
            }
            nmatch++;
        }
        if (nmatch > 0 && !conflict && match_e >= 0) {
            int want = (agree2 && second_next >= 0) ? (is_moe ? 3 : 4) : 2;
            if (want > max_k) want = max_k;
            int have = n - 1 - match_e, cnt = 0;
            for (int k = 0; k < want; k++) {
                int v = k < have ? h[match_e + 1 + k] : k == have ? current_tok : out[k - have - 1];
                if (ac_bad_tok(m, v)) break;
                out[cnt++] = v;
            }
            if (cnt > 0) {
                if (cnt < max_k && cnt < 7) {
                    int ext[8];
                    ext[0] = current_tok;
                    for (int k = 0; k < cnt; k++) ext[1 + k] = out[k];
                    int ind = ac_predict_indent(m, h, n, ext, 1 + cnt);
                    if (ind >= 0) out[cnt++] = ind;
                }
                return cnt;
            }
        }
    }

    /* M6.1 Priority 3: BPE token-boundary identifier stem completion (" copy" + "_vals" -> "`copy" + "_vals"). */
    if (m->syntax_spec && ac->cooldown == 0) {
        const uint8_t *st = NULL;
        int slen = 0;
        if (ac_ident_stem(&m->tok, current_tok, &st, &slen)) {
            uint32_t bs = ac_hash_bytes(st, slen);
            int match_e = -1, first_next = -1, conflict = 0;
            for (int s = 0; s < 2; s++) {
                int end1 = ac->stem[bs][s];
                if (end1 <= 0) break;
                int e = end1 - 1;
                if (e < 0 || e >= n - 1) continue;
                const uint8_t *est = NULL;
                int eslen = 0;
                if (!ac_ident_stem(&m->tok, h[e], &est, &eslen) || eslen != slen || memcmp(est, st, (size_t)slen) != 0)
                    continue;
                int nxt = h[e + 1];
                if (ac_bad_tok(m, nxt) || !ac_is_subword_cont(&m->tok, nxt)) continue;
                if (match_e < 0) { match_e = e; first_next = nxt; }
                else if (nxt != first_next) { conflict = 1; break; }
            }
            if (match_e >= 0 && !conflict) {
                int want = max_k < 3 ? max_k : 3, cnt = 0;
                for (int k = 0; k < want && match_e + 1 + k < n; k++) {
                    int v = h[match_e + 1 + k];
                    if (ac_bad_tok(m, v) || !ac_is_subword_cont(&m->tok, v)) break;
                    out[cnt++] = v;
                }
                if (cnt > 0) return cnt;
            }
        }
    }

    /* M6.1 Priority 4: Code-fence language header newline & block-delta indentation. */
    if (ac->cooldown == 0 && m->syntax_spec) {
        int fnl = ac_code_fence_nl(m, h[n - 1], current_tok);
        if (fnl >= 0) { out[0] = fnl; return 1; }
        int ind = ac_predict_indent(m, h, n, &current_tok, 1);
        if (ind >= 0) { out[0] = ind; return 1; }
    }
    return 0;
}
/* Copy-ahead guesses: when the answer repeats earlier text (code being edited, a name, a
   quote), the words that followed the last earlier occurrence of the latest 3 words are good
   guesses, and cost nothing to make. They are used only when their first word is also the
   draft layer's guess, which filters out most chance matches. */
static int copy_ahead(const Model *m, int next_tok, int kmax, int *out) {
    if (m->ci_active) return indexed_block(m,kmax,out,NULL);
    const int *h = m->hist;
    int n = m->pos;
    if (n < 3) return 0;
    int a = h[n - 2], b = h[n - 1];
    for (int i = n - 1; i >= 2; i--) {   /* h[i-2..i] == a b next_tok, the latest first */
        if (h[i] != next_tok || h[i - 1] != b || h[i - 2] != a) continue;
        int k = 0;
        while (k < kmax && i + 1 + k < n) { out[k] = h[i + 1 + k]; k++; }
        if (k > 0) return k;
    }
    return 0;
}
/* For DFlash: the earlier occurrence that matches the most of the latest words (at least 3, up to 64; the latest one
   on a tie). *len gets the match length; returns how many of the words that followed it were copied to out. The copy
   may run into the words it copies, as in LZ77, so a repeating pattern continues past the end of the text. */
static int copy_match(const Model *m, int next_tok, int kmax, int *out, int *len) {
    if (m->ci_active) return indexed_block(m,kmax,out,len);
    const int *h = m->hist;
    int n = m->pos, best = -1, bl = 0;
    *len = 0;
    if (n < 3) return 0;
    for (int i = n - 1; i >= 2; i--) {   /* h[i-2..i] == h[n-2] h[n-1] next_tok */
        if (h[i] != next_tok || h[i - 1] != h[n - 1] || h[i - 2] != h[n - 2]) continue;
        int L = 3;
        while (L < 64 && i - L >= 0 && h[i - L] == h[n - L]) L++;
        if (L > bl) { bl = L; best = i; if (L == 64) break; }
    }
    if (best < 0) return 0;
    for (int k = 0; k < kmax; k++) {
        int j = best + 1 + k;
        out[k] = j < n ? h[j] : j == n ? next_tok : out[j - n - 1];
    }
    *len = bl;
    return kmax;
}
static int syntax_extend_drafts(Model *m, int next_tok, int n, int k, int *drafts) {
    if (!m->copy_on || !m->syntax_spec || n < 1 || n >= k || n >= m->spec_cap) return n;
    int ext[SPEC_MAX + 1];
    ext[0] = next_tok;
    for (int i = 0; i < n; i++) ext[1 + i] = drafts[i];
    int ind = ac_predict_indent(m, m->hist, m->pos, ext, 1 + n);
    if (ind >= 0) drafts[n++] = ind;
    return n;
}
static int copy_or_chain(Model *m, int slot, int next_tok, int k, int *drafts) {
    int c[SPEC_MAX];
    if (profile && m->copy_on && !m->ci_active) ++profile->copy_attempts;
    int nc = m->copy_on ? copy_ahead(m, next_tok, m->spec_cap, c) : 0;
    if (nc > k && c[0] == m->mtp.best) {
        memcpy(drafts, c, sizeof(int) * nc);
        if (m->words_pilot) { m->words_pilot->native = 0; m->words_pilot->offered = nc; }
        mp_copy_selected(nc, 0);
        return nc;
    }
    int n = mtp_chain(m, slot, k, drafts);
    if (nc > n && memcmp(c, drafts, sizeof(int) * (size_t)n) == 0) {
        memcpy(drafts, c, sizeof(int) * (size_t)nc);
        if (m->words_pilot) { m->words_pilot->native = 0; m->words_pilot->offered = nc; }
        mp_copy_selected(nc, 0);
        return nc;
    }
    int n_before = n;
    n = syntax_extend_drafts(m, next_tok, n, k, drafts);
    if (m->words_pilot) { m->words_pilot->native = (n == n_before); m->words_pilot->offered = n; }
    return n;
}
int model_mtp_available(const Model *m) { return m->mtp.on; }
void model_print_columns(const Model *m) {
    static const char *nm[4] = {"attn_in", "attn_out", "gate_up", "down"};
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const QMat *cm[4] = {&m->layers[l].c_in, &m->layers[l].c_out, &m->layers[l].c_gu, &m->layers[l].c_down};
        for (int i = 0; i < 4; i++) if (cm[i]->data) printf("layers.%d.cols.%s\n", l, nm[i]);
    }
}
int model_has_columns(const Model *m) {
    for (int l = 0; l < m->c[C_LAYERS]; l++) if (m->layers[l].c_gu.data || m->layers[l].c_down.data) return 1;
    return 0;
}
void model_set_mtp_dump(Model *m, float *buf) { m->mtp_dump = buf; }
int model_mtp_draft(Model *m, int next_tok, int k, int *drafts) {
    Mtp *P = &m->mtp;
    if (!P->on || !P->have_pend || k < 1) return 0;
    if (k > SPEC_MAX) k = SPEC_MAX;
    if (m->words_pilot) m->words_pilot->start = now_sec();
    int slot = m->pos - 1;
    mtp_rows(m, P->pend, &next_tok, slot, 1, 1);
    P->have_pend = 0;
    P->pos = slot + 1;
    return copy_or_chain(m, slot, next_tok, k, drafts);
}
static void ink_restore_state(Model *m, int row);
/* Finalize the last successful FWD_SPEC, including width one and full acceptance.
   All target verification modes publish history here, once, before redrafting. */
static int commit_verified(Model *m, int accepted) {
    if (gpu_failed(m->gpu) || accepted < 0 || accepted >= m->spec_rows || m->pos - m->spec_base != m->spec_rows) return -1;
    int keep = accepted + 1;
    int nv = m->c[C_LIN_NV];
    size_t sz = (size_t)nv * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    int n_rows = m->pos - m->spec_base;
    if (keep < n_rows) {
        MP_BEGIN;
        if (m->ink) {
            ink_restore_state(m, keep - 1);
        } else {
            for (int l = 0; l < m->c[C_LAYERS]; l++) {
                Layer *L = &m->layers[l];
                if (L->full) continue;
                if (L->gpu) {
                    Gpu *tg = (rm_store(m)->gpu_aux && l < rm_store(m)->gpu_split_mid) ? rm_store(m)->gpu_aux : m->gpu;
                    gpu_restore_state(tg, l, keep - 1);
                    if (profile) ++profile->gpu_restore_requests;
                } else {
                    size_t row = m->df_replay ? 0 : (size_t)(keep - 1);
                    memcpy(L->S, L->S_snap + row * sz, sizeof(float) * sz);
                    if (m->df_replay && accepted) {
                        LinCtx replay = {m, L, accepted};
                        pool_run(lin_replay_task, &replay, nv);
                    }
                    if (profile) profile->recur_restore += (uint64_t)sizeof(float) * sz;
                }
            }
        }
        MP_END(MP_RESTORE);
        if (gpu_failed(m->gpu)) { model_reset(m); return -1; }
        m->pos = m->spec_base + keep;
    }
    draft_note(m, m->spec_base, m->hist + m->spec_base, m->spec_embed, keep);
    m->snap_n = m->spec_rows = 0;
    return 0;
}
static int spec_redraft(Model *m, int accepted, int next_tok, int k, int *drafts) {
    Mtp *P = &m->mtp;
    int keep = accepted + 1;
    if (!P->on) return 0;
    if (k > SPEC_MAX) k = SPEC_MAX;
    int slot = m->spec_base;
    /* MTP rows for the kept positions: hidden of row j with the token that followed it */
    int next[SPEC_MAX + 2];
    for (int j = 0; j < accepted; j++) next[j] = m->hist[slot + j + 1];
    next[accepted] = next_tok;
    mtp_rows(m, P->spec_hid, next, slot, keep, 1);
    P->pos = slot + keep;
    P->have_pend = 0;
    if (k < 1) return 0;
    return copy_or_chain(m, slot + accepted, next_tok, k, drafts);
}

/* ------------------------------------------------------------------ SoloSpec
   Two-pass LoRA speculative decoding: the base model drafts through its own dense layers with
   the adapter deltas applied on the fly (m->ss_on), then the frozen model checks the guesses in
   one batched forward - whatever the adapter got wrong is undone, so the greedy output is
   identical. The sidecar is written by tools/convert.py --solospec-adapter (layout in the
   comment at its writer). Only the CPU dense projections apply deltas; GPU-uploaded layers
   draft weaker but stay correct because the verify pass is adapter-free. */
static const int ss_fp[16] = {C_HIDDEN, C_LAYERS, C_VOCAB, C_HEADS, C_KV_HEADS, C_HEAD_DIM, C_INTER, C_EXPERTS, C_TOPK,
                              C_MOE_INTER, C_SHARED_INTER, C_NORM_TOPK, C_ROUTER, C_OUT_GATE_SIGMOID, C_FAMILY, C_INK_PASSES};
static void ss_expand(const uint8_t *src, float *dst, int n) {
    const uint16_t *h = (const uint16_t *)src;
    for (int i = 0; i < n; i++) dst[i] = f16_to_f32(h[i]);
}
/* The first member is the existing shared CPU/GPU layout. Everything here is owned by
   the optional CPU SoloSpec adapter, not by unrelated models or the public ABI. */
typedef struct { Solospec base; float *undo; int broken, drafting, verifying; } SSRuntime;
static SSRuntime *ss_runtime(const Model *m) { return (SSRuntime *)m->ss; }
static void ss_free(Solospec *s) {
    if (!s) return;
    free(((SSRuntime *)s)->undo);
    free(s->slot); free(s->ao); free(s->bo); free(s->mc); free(s->mr); free(s->Ab); free(s->Bb);
    free(s->t0); free(s->lg); free(s);
}
static uint32_t ss_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, sizeof v); return v; }

/* Only after final GPU placement (including upload fallback) and sidecar validation:
   reuse MTP-owned undo, otherwise allocate the missing DeltaNet rows transactionally.
   Attention KV unwinds by position; raw convolution/index/PLE rings already have RING_EXTRA. */
static int ss_prepare_undo(Model *m, SSRuntime *ss) {
    int n = 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (!L->full && !L->S_snap) n++;
    }
    if (!n) return 0;
    size_t bytes = sizeof(float);
    int dims[] = {m->spec_cap, m->c[C_LIN_NV], m->c[C_LIN_DK], m->c[C_LIN_DV]};
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        if (dims[i] <= 0 || bytes > SIZE_MAX / (size_t)dims[i]) return -1;
        bytes *= (size_t)dims[i];
    }
    if (bytes > SIZE_MAX / (size_t)n || !(ss->undo = (float *)malloc(bytes * (size_t)n))) return -1;
    rm_count(m,RM_UNDO,bytes * (size_t)n);
    /* Written by memcpy before read; no SIMD alignment or zero-fill required. */
    float *next = ss->undo;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (!L->full && !L->S_snap) { L->S_snap = next; next += bytes / sizeof(float); }
    }
    return 0;
}
static int solospec_load(Model *m, const char *path) {
    uint64_t size = file_size_utf8(path);
    if (!size || size > (64u << 20)) { fprintf(stderr, "solospec: cannot use %s (empty or implausibly large)\n", path); return -1; }
    FILE *f = fopen_utf8(path, "rb");
    if (!f) { fprintf(stderr, "solospec: cannot read %s\n", path); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)size);
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) { free(buf); fclose(f); fprintf(stderr, "solospec: cannot read %s\n", path); return -1; }
    fclose(f);
    /* Converter emits 7 letters + NUL, then a 96-byte header and 108-byte directory entries. */
    Solospec *ss = NULL;
    const char *why = "invalid v1 header or module directory";
    if (size < 96 || memcmp(buf, "SLSPEC1", 8) || ss_u32(buf + 8) != 1) goto fail;
    uint32_t flags = ss_u32(buf + 12), rank = ss_u32(buf + 16), nmods = ss_u32(buf + 20);
    if (flags & ~2u) { why = "unsupported flags/quantized A; use the fp16 sidecar"; goto fail; }
    if (rank == 0 || rank > size / 2 || nmods == 0 || nmods > (size - 96) / 108) goto fail;
    for (int i = 0; i < 16; i++) {
        if ((int32_t)ss_u32(buf + 32 + 4*i) != m->c[ss_fp[i]]) { why = "different model fingerprint"; goto fail; }
    }
    ss = (Solospec *)calloc(1, sizeof(SSRuntime));
    if (!ss) goto oom;
    ss->ln = m->c[C_LAYERS]; ss->rank = (int)rank; ss->nmods = (int)nmods; ss->has_head = (flags >> 1) & 1;
    memcpy(&ss->scale, buf + 28, sizeof(float));
    ss->slot = (int *)malloc(sizeof(int) * 7 * (size_t)ss->ln);
    ss->ao = (uint32_t *)malloc(sizeof(uint32_t) * nmods); ss->bo = (uint32_t *)malloc(sizeof(uint32_t) * nmods);
    ss->mc = (int *)malloc(sizeof(int) * nmods); ss->mr = (int *)malloc(sizeof(int) * nmods);
    if (!ss->slot || !ss->ao || !ss->bo || !ss->mc || !ss->mr) goto oom;
    for (int i = 0; i < 7 * ss->ln; i++) ss->slot[i] = -1;
    const uint8_t *data = buf + 96 + (size_t)nmods * 108;
    size_t avail = (size_t)size - (size_t)(data - buf), used = 0;
    uint32_t aoff = 0, boff = 0;
    int mapped = 0;
    const char *names[] = {"self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight",
        "self_attn.o_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"};
    for (uint32_t i = 0; i < nmods; i++) {
        const uint8_t *p = buf + 96 + (size_t)i * 108;
        uint32_t rows = ss_u32(p + 96), cols = ss_u32(p + 100), off = ss_u32(p + 104);
        /* V1 stores each A then its B, NOT a section of all As followed by all Bs. */
        uint64_t na = (uint64_t)rank * cols, nb = (uint64_t)rank * rows;
        if (!rows || !cols || off != used || na > (avail-used)/2 || nb > (avail-used)/2 - na) goto fail;
        used += (size_t)(na + nb) * 2;
        ss->ao[i] = aoff; ss->bo[i] = boff; aoff += (uint32_t)na; boff += (uint32_t)nb;
        ss->mc[i] = (int)cols; ss->mr[i] = (int)rows;
        char name[97], *end; memcpy(name, p, 96); name[96] = 0;
        if (strncmp(name, "layers.", 7) || name[7] < '0' || name[7] > '9') continue;
        long l = strtol(name + 7, &end, 10);
        if (*end != '.' || l < 0 || l >= ss->ln) continue;
        Layer *L = &m->layers[l];
        const QMat *w[] = {&L->q,&L->k,&L->v,&L->o,&L->mlp_gate,&L->mlp_up,&L->mlp_down};
        for (int j = 0; j < 7; j++) if (!strcmp(end+1, names[j])) {
            if (!w[j]->data) break; /* optional/absent projection */
            if (w[j]->cols != (int)cols || w[j]->rows != rows || ss->slot[l*7+j] >= 0) {
                why = "duplicate or incompatible target projection"; goto fail;
            }
            ss->slot[l*7+j] = (int)i; mapped++; break;
        }
    }
    if (!mapped) { why = "no supported CPU projection"; goto fail; }
    ss->Ab = (float *)malloc(sizeof(float) * aoff); ss->Bb = (float *)malloc(sizeof(float) * boff);
    if ((size_t)pool_size() > SIZE_MAX / sizeof(float) / rank) goto oom;
    ss->t0 = (float *)malloc(sizeof(float) * rank * (size_t)pool_size());
    ss->lg = (float *)malloc(sizeof(float) * (size_t)m->c[C_VOCAB]);
    if (!ss->Ab || !ss->Bb || !ss->t0 || !ss->lg) goto oom;
    for (uint32_t i = 0; i < nmods; i++) {
        size_t n = rank * (size_t)ss->mc[i];
        const uint8_t *a = data + ss_u32(buf + 96 + (size_t)i * 108 + 104);
        ss_expand(a, ss->Ab + ss->ao[i], (int)n);
        ss_expand(a + n*2, ss->Bb + ss->bo[i], (int)(rank * (size_t)ss->mr[i]));
    }
    if (ss_prepare_undo(m, (SSRuntime *)ss)) goto oom;
    free(buf); m->ss = ss; m->ss_on = 0;
    fprintf(stderr, "solospec: %s (%d CPU projections, rank %d, undo depth %d)\n", path, mapped, ss->rank, m->spec_cap);
    return 0;
oom:
    why = "insufficient memory for adapter or recurrent undo";
fail:
    fprintf(stderr, "solospec: %s: %s (adapter disabled)\n", path, why);
    ss_free(ss); free(buf); return -1;
}

/* y += scale * B (A x): one task per token row; mod < 0: this layer has no adapter there */
typedef struct { Model *m; int mod; const float *x; int xs; float *y; int ys, nout; } SSCtx;
static void ss_task(void *v, int t, int th) {
    SSCtx *c = (SSCtx *)v; Model *m = c->m; Solospec *ss = m->ss;
    const float *A = ss->Ab + ss->ao[c->mod], *B = ss->Bb + ss->bo[c->mod];
    float *t0 = ss->t0 + (size_t)th * ss->rank;
    const float *x = c->x + (size_t)t * c->xs;
    int rank = ss->rank, cols = ss->mc[c->mod];
    for (int i = 0; i < rank; i++) t0[i] = dot_f32(A + (size_t)i * cols, x, cols) * ss->scale;
    float *y = c->y + (size_t)t * c->ys;
    for (int i = 0; i < c->nout; i++) y[i] += dot_f32(B + (size_t)i * rank, t0, rank);
}
static void ss_apply(Model *m, int mod, const float *x, int xs, float *y, int ys, int nout, int T) {
    if (!m->ss_on || !m->ss || mod < 0) return;
    SSCtx c = {m, mod, x, xs, y, ys, nout};
    pool_run(ss_task, &c, T);
}

/* ------------------------------------------------------------------ Wave ML2: Universal Runtime LoRA */
typedef struct {
    int r_pad, rows, cols;
    float *A_pad;   /* [r_pad * cols] FP32 (alpha_scale & optional Hadamard already folded) */
    float *B_pad;   /* [rows * r_pad] FP32 */
} LoraCpuMod;

typedef struct {
    char path[1024];
    float scale;
    int max_rank;
    int matched;
    LoraCpuMod *mods;          /* [n_mods] */
    int n_mods;
    int *slot;                 /* [NL * LORA_ROLE_COUNT] index into mods, or -1 */
    GpuLoraModDesc *gpu_desc;  /* [n_mods] descriptors for gpu_lora_upload */
} LoraRuntimeAdapter;

struct LoraRuntime {
    int n_adapters;
    int nl;
    int max_r_pad;
    LoraRuntimeAdapter ad[VKLLM_LORA_MAX_ADAPTERS];
    float *scratch;            /* [pool_size() * max_r_pad] */
};

static void lora_runtime_free(struct LoraRuntime *lr) {
    if (!lr) return;
    for (int a = 0; a < lr->n_adapters; a++) {
        for (int i = 0; i < lr->ad[a].n_mods; i++) {
            free(lr->ad[a].mods[i].A_pad);
            free(lr->ad[a].mods[i].B_pad);
        }
        free(lr->ad[a].mods);
        free(lr->ad[a].slot);
        free(lr->ad[a].gpu_desc);
    }
    free(lr->scratch);
    free(lr);
}

static const QMat *lora_layer_qmat(const Model *m, int layer, int role) {
    if (layer < 0 || layer >= m->c[C_LAYERS]) return NULL;
    const Layer *L = &m->layers[layer];
    switch (role) {
    case LORA_ROLE_ATTN_Q:   return L->full ? &L->q : NULL;
    case LORA_ROLE_ATTN_K:   return L->full ? &L->k : NULL;
    case LORA_ROLE_ATTN_V:   return L->full ? &L->v : NULL;
    case LORA_ROLE_ATTN_O:   return L->full ? &L->o : NULL;
    case LORA_ROLE_MLP_GATE: return !L->moe ? &L->mlp_gate : NULL;
    case LORA_ROLE_MLP_UP:   return !L->moe ? &L->mlp_up : NULL;
    case LORA_ROLE_MLP_DOWN: return !L->moe ? &L->mlp_down : NULL;
    case LORA_ROLE_SH_GATE:  return L->moe ? &L->sh_gate : NULL;
    case LORA_ROLE_SH_UP:    return L->moe ? &L->sh_up : NULL;
    case LORA_ROLE_SH_DOWN:  return L->moe ? &L->sh_down : NULL;
    case LORA_ROLE_LIN_IN:   return !L->full ? (m->lfm2 ? &L->short_in : &L->qkv) : NULL;
    case LORA_ROLE_LIN_OUT:  return !L->full ? (m->lfm2 ? &L->short_out : &L->out) : NULL;
    case LORA_ROLE_LIN_Z:    return (!L->full && !m->lfm2) ? &L->z : NULL;
    default: return NULL;
    }
}

static uint32_t lora_role_had_bit(int role) {
    switch (role) {
    case LORA_ROLE_ATTN_Q: case LORA_ROLE_ATTN_K: case LORA_ROLE_ATTN_V: return HAD_BIT_ATTN_IN;
    case LORA_ROLE_ATTN_O: case LORA_ROLE_LIN_OUT: return HAD_BIT_ATTN_OUT;
    case LORA_ROLE_MLP_GATE: case LORA_ROLE_MLP_UP: return HAD_BIT_MLP_IN;
    case LORA_ROLE_MLP_DOWN: return HAD_BIT_MLP_DOWN;
    default: return 0u;
    }
}

typedef struct {
    const LoraCpuMod *mod;
    const float *x;
    float *y;
    float *t0;
    int xs, ys, nout, r_pad;
    float scale;
    int rows_per_task;
} LoraCpuCtx;

static void lora_cpu_t1_b_task(void *v, int task, int th) {
    (void)th;
    const LoraCpuCtx *c = (const LoraCpuCtx *)v;
    int r0 = task * c->rows_per_task;
    int r1 = r0 + c->rows_per_task;
    if (r1 > c->nout) r1 = c->nout;
    const float *B = c->mod->B_pad;
    const float *t0 = c->t0;
    int rp = c->r_pad;
    for (int r = r0; r < r1; r++)
        c->y[r] += dot_f32(B + (size_t)r * (size_t)rp, t0, rp);
}

static void lora_cpu_batch_task(void *v, int t, int th) {
    const LoraCpuCtx *c = (const LoraCpuCtx *)v;
    const LoraCpuMod *mod = c->mod;
    int rp = c->r_pad, cols = mod->cols, nout = c->nout;
    float *t0 = c->t0 + (size_t)th * (size_t)rp;
    const float *x = c->x + (size_t)t * (size_t)c->xs;
    for (int i = 0; i < rp; i++)
        t0[i] = dot_f32(mod->A_pad + (size_t)i * (size_t)cols, x, cols) * c->scale;
    float *y = c->y + (size_t)t * (size_t)c->ys;
    for (int r = 0; r < nout; r++)
        y[r] += dot_f32(mod->B_pad + (size_t)r * (size_t)rp, t0, rp);
}

static void lora_apply_cpu(Model *m, int layer, int role, const float *x, int xs, float *y, int ys, int nout, int T) {
    if (!m->lora_active || !m->lora || layer < 0 || layer >= m->lora->nl || role < 0 || role >= LORA_ROLE_COUNT) return;
    struct LoraRuntime *lr = m->lora;
    for (int a = 0; a < lr->n_adapters; a++) {
        const LoraRuntimeAdapter *ad = &lr->ad[a];
        if (fabsf(ad->scale) <= 1e-8f) continue;
        int idx = ad->slot[layer * LORA_ROLE_COUNT + role];
        if (idx < 0) continue;
        const LoraCpuMod *mod = &ad->mods[idx];
        if (mod->rows != nout || mod->cols != xs) continue;
        if (T == 1) {
            float *t0 = lr->scratch;
            int rp = mod->r_pad;
            for (int i = 0; i < rp; i++)
                t0[i] = dot_f32(mod->A_pad + (size_t)i * (size_t)xs, x, xs) * ad->scale;
            if (nout <= 256 || pool_size() <= 1) {
                for (int r = 0; r < nout; r++)
                    y[r] += dot_f32(mod->B_pad + (size_t)r * (size_t)rp, t0, rp);
            } else {
                LoraCpuCtx ctx = { mod, x, y, t0, xs, ys, nout, rp, ad->scale, 128 };
                pool_run(lora_cpu_t1_b_task, &ctx, (nout + 127) / 128);
            }
        } else {
            LoraCpuCtx ctx = { mod, x, y, lr->scratch, xs, ys, nout, mod->r_pad, ad->scale, 0 };
            pool_run(lora_cpu_batch_task, &ctx, T);
        }
    }
}

void model_lora_clear(Model *m) {
    if (!m) return;
    if (m->gpu) gpu_lora_clear(m->gpu);
    if (rm_store(m)->gpu_aux) gpu_lora_clear(rm_store(m)->gpu_aux);
    lora_runtime_free(m->lora);
    m->lora = NULL;
    m->lora_active = 0;
}

int model_lora_count(const Model *m) {
    return (m && m->lora) ? m->lora->n_adapters : 0;
}

int model_lora_info(const Model *m, int idx, ModelLoraInfo *out) {
    if (!m || !m->lora || idx < 0 || idx >= m->lora->n_adapters || !out) return -1;
    const LoraRuntimeAdapter *ad = &m->lora->ad[idx];
    snprintf(out->path, sizeof out->path, "%s", ad->path);
    out->scale = ad->scale;
    out->max_rank = ad->max_rank;
    out->matched_modules = ad->matched;
    return 0;
}

int model_lora_set_scales(Model *m, int n_scales, const float *scales) {
    if (!m || !m->lora || !scales || n_scales <= 0) return -1;
    struct LoraRuntime *lr = m->lora;
    int n = n_scales < lr->n_adapters ? n_scales : lr->n_adapters;
    float all_sc[VKLLM_LORA_MAX_ADAPTERS] = {0};
    int any = 0;
    for (int a = 0; a < lr->n_adapters; a++) {
        if (a < n) lr->ad[a].scale = scales[a];
        all_sc[a] = lr->ad[a].scale;
        if (fabsf(all_sc[a]) > 1e-8f) any = 1;
    }
    m->lora_active = any;
    if (m->gpu) gpu_lora_set_scales(m->gpu, lr->n_adapters, all_sc);
    if (rm_store(m)->gpu_aux) gpu_lora_set_scales(rm_store(m)->gpu_aux, lr->n_adapters, all_sc);
    return 0;
}

int model_lora_set(Model *m, int n_specs, const char *const *specs, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!m) { if (err && err_cap) snprintf(err, err_cap, "No active model loaded."); return -1; }
    if (n_specs <= 0 || !specs) { model_lora_clear(m); return 0; }
    if (n_specs > VKLLM_LORA_MAX_ADAPTERS) {
        if (err && err_cap) snprintf(err, err_cap, "At most %d simultaneous LoRA adapters are supported.", VKLLM_LORA_MAX_ADAPTERS);
        return -1;
    }
    if (m->ink || m->nemochonk) {
        if (err && err_cap) snprintf(err, err_cap, "Runtime --lora is not yet wired for Inkling-2 or NemoChonk; use --merge-lora instead.");
        return -1;
    }
    int NL = m->c[C_LAYERS];
    struct LoraRuntime *lr = (struct LoraRuntime *)calloc(1, sizeof *lr);
    if (!lr) { if (err && err_cap) snprintf(err, err_cap, "Out of memory allocating LoRA runtime."); return -1; }
    lr->nl = NL;

    const GpuLoraModDesc *gpu_lists[VKLLM_LORA_MAX_ADAPTERS] = {0};
    int gpu_counts[VKLLM_LORA_MAX_ADAPTERS] = {0};
    float scales[VKLLM_LORA_MAX_ADAPTERS] = {0};

    for (int a = 0; a < n_specs; a++) {
        char path[1024];
        float usc = 1.0f;
        vkllm_lora_parse_spec(specs[a], path, sizeof path, &usc, 1.0f);
        VkllmLoraAdapter raw;
        if (vkllm_lora_load(path, usc, &raw, err, err_cap) != 0) {
            lora_runtime_free(lr);
            return -1;
        }
        LoraRuntimeAdapter *dst = &lr->ad[lr->n_adapters++];
        snprintf(dst->path, sizeof dst->path, "%s", raw.path);
        dst->scale = usc;
        dst->max_rank = raw.max_rank;
        dst->slot = (int *)malloc((size_t)NL * LORA_ROLE_COUNT * sizeof(int));
        dst->mods = (LoraCpuMod *)calloc((size_t)raw.n_mods, sizeof(LoraCpuMod));
        dst->gpu_desc = (GpuLoraModDesc *)calloc((size_t)raw.n_mods, sizeof(GpuLoraModDesc));
        if (!dst->slot || !dst->mods || !dst->gpu_desc) {
            vkllm_lora_free(&raw); lora_runtime_free(lr);
            if (err && err_cap) snprintf(err, err_cap, "Out of memory preparing LoRA runtime tensors.");
            return -1;
        }
        for (int i = 0; i < NL * LORA_ROLE_COUNT; i++) dst->slot[i] = -1;

        for (int i = 0; i < raw.n_mods; i++) {
            const VkllmLoraModule *rm = &raw.mods[i];
            if (rm->layer < 0 || rm->layer >= NL || rm->role < 0 || rm->role >= LORA_ROLE_COUNT || rm->expert >= 0)
                continue;
            const QMat *target = lora_layer_qmat(m, rm->layer, rm->role);
            if (!target || !target->data || (int)target->rows != rm->rows || target->cols != rm->cols)
                continue;
            int r_pad = (rm->rank + 3) & ~3;
            if (r_pad > lr->max_r_pad) lr->max_r_pad = r_pad;
            float *Ap = (float *)calloc((size_t)r_pad * (size_t)rm->cols, sizeof(float));
            float *Bp = (float *)calloc((size_t)rm->rows * (size_t)r_pad, sizeof(float));
            if (!Ap || !Bp) {
                free(Ap); free(Bp); vkllm_lora_free(&raw); lora_runtime_free(lr);
                if (err && err_cap) snprintf(err, err_cap, "Out of memory padding LoRA tensors.");
                return -1;
            }
            memcpy(Ap, rm->A, (size_t)rm->rank * (size_t)rm->cols * sizeof(float));
            for (int r = 0; r < rm->rows; r++)
                memcpy(Bp + (size_t)r * (size_t)r_pad, rm->B + (size_t)r * (size_t)rm->rank, (size_t)rm->rank * sizeof(float));

            const Layer *L = &m->layers[rm->layer];
            uint32_t hbit = lora_role_had_bit(rm->role);
            if (hbit && (L->had_mask & hbit) && L->had_block && (rm->cols % (int)L->had_block) == 0) {
                uint32_t rseed = had_role_seed(L->had_seed, rm->layer, hbit);
                for (int k = 0; k < rm->rank; k++)
                    had_transform_row(Ap + (size_t)k * (size_t)rm->cols, rm->cols, (int)L->had_block, rseed);
            }

            int mi = dst->n_mods++;
            dst->mods[mi] = (LoraCpuMod){ r_pad, rm->rows, rm->cols, Ap, Bp };
            dst->slot[rm->layer * LORA_ROLE_COUNT + rm->role] = mi;
            dst->gpu_desc[mi] = (GpuLoraModDesc){ rm->layer, rm->role, r_pad, rm->rows, rm->cols, Ap, Bp };
            dst->matched++;
        }
        vkllm_lora_free(&raw);
        if (dst->matched == 0) {
            if (err && err_cap) snprintf(err, err_cap, "LoRA adapter '%s' has no projections matching this model's layer dimensions.", path);
            lora_runtime_free(lr);
            return -1;
        }
        gpu_lists[a] = dst->gpu_desc;
        gpu_counts[a] = dst->n_mods;
        scales[a] = usc;
    }

    int nt = pool_size() > 0 ? pool_size() : 1;
    lr->scratch = (float *)calloc((size_t)nt * (size_t)(lr->max_r_pad > 0 ? lr->max_r_pad : 4), sizeof(float));
    if (!lr->scratch) {
        lora_runtime_free(lr);
        if (err && err_cap) snprintf(err, err_cap, "Out of memory allocating LoRA thread scratch.");
        return -1;
    }

    if (m->gpu && m->gpu_last > m->gpu_first) {
        if (gpu_lora_upload(m->gpu, lr->n_adapters, scales, gpu_lists, gpu_counts) != 0 ||
            (rm_store(m)->gpu_aux && gpu_lora_upload(rm_store(m)->gpu_aux, lr->n_adapters, scales, gpu_lists, gpu_counts) != 0)) {
            lora_runtime_free(lr);
            if (err && err_cap) snprintf(err, err_cap, "Failed to upload LoRA adapter weights to GPU VRAM.");
            return -1;
        }
    }

    lora_runtime_free(m->lora);
    m->lora = lr;
    int any = 0;
    for (int a = 0; a < lr->n_adapters; a++) if (fabsf(lr->ad[a].scale) > 1e-8f) any = 1;
    m->lora_active = any;
    return 0;
}
int model_ss_ok(const Model *m) { return m && m->ss && !ss_runtime(m)->broken; }
static int ss_cpu_draft(void *ctx,int token,int limit,int *drafts,int *count) {
    return model_ss_draft_checked(ctx,token,limit,drafts,count);
}
static int ss_cpu_verify(void *ctx,const int *seq,int n,float *logits) {
    return model_ss_verify(ctx,seq,n,logits);
}
static int ss_cpu_commit(void *ctx,int accepted) { return model_ss_commit(ctx,accepted); }
static void ss_cpu_abort(void *ctx) {
    Model *m=ctx;
    /* Abandoned target rows may include partially advanced MTP and recurrent
       state. Block forwards and snapshots until the normal turn reset. */
    m->ss_on=0;
    if (m->ss) ss_runtime(m)->broken=1;
}
const SoloSpecOps *model_ss_ops(void) {
    static const SoloSpecOps ops={ss_cpu_draft,ss_cpu_verify,ss_cpu_commit,ss_cpu_abort};
    return &ops;
}
void model_ss_on(Model *m, int on) { if (model_ss_ok(m)) m->ss_on = on != 0; }
int model_ss_draft_checked(Model *m, int next_tok, int k, int *drafts, int *count) {
    if (!count) return -1;
    *count = 0;
    if (!m || (m->ss && (ss_runtime(m)->broken || ss_runtime(m)->verifying))) return -1;
    if (!m->ss || k <= 0) return 0;
    if (!drafts || next_tok < 0 || next_tok >= model_vocab(m)) return -1;
    /* Leave a position for the known token in the eventual verify batch, and never
       ask for more undo rows than were allocated (including when using MTP's undo). */
    if (k > m->spec_cap) k = m->spec_cap;
    int room = m->ctx - m->pos - 1;
    if (k > room) k = room;
    if (m->pos <= 0 || k <= 0) return 0;   /* no restorable nonempty prefix */
    ModelSnap *snap = model_snap_take(m);
    if (!snap) return 0;   /* snapshot allocation failed before mutation: plain decode is safe */
    int t = next_tok, nd = 0;
    SSRuntime *ss = ss_runtime(m);
    ss->drafting = 1; m->ss_on = 1;
    while (nd < k) {
        if (model_forward(m, &t, 1, m->ss->lg, 0)) { nd = 0; break; }
        t = argmax(m->ss->lg, model_vocab(m));
        drafts[nd++] = t;
    }
    m->ss_on = 0; ss->drafting = 0;
    int bad = model_snap_restore(m, snap);
    model_snap_free(snap);
    if (bad) {
        /* Never let a count-only caller continue decoding or save a partial restore.
           Recovery requires an explicit reset/new prompt or a trusted snapshot. */
        ss->broken = 1;
        return -1;
    }
    *count = nd;
    return 0;
}
int model_ss_draft(Model *m, int next_tok, int k, int *drafts) {
    int nd = 0;
    if (model_ss_draft_checked(m, next_tok, k, drafts, &nd))
        fprintf(stderr, "solospec: draft failed; do not continue this generation\n");
    return nd;   /* legacy callers use this as an unchecked memcpy count */
}

/* One adapter-free verify batch, never split (B >= SPEC_MAX+1). The MTP prompt
   or cached prefix can have a hidden row whose successor was not yet known.
   Bind it to the actual current token, not to the first adapter guess. */
int model_ss_verify(Model *m, const int *seq, int n, float *logits) {
    if (!model_ss_ok(m) || !seq || !logits || m->ss_on || ss_runtime(m)->verifying ||
        n < 2 || n-1 > m->spec_cap || n > m->B || n > m->ctx-m->pos || m->pos < 1) return -1;
    for (int i = 0; i < n; ++i) if (seq[i] < 0 || seq[i] >= model_vocab(m)) return -1;
    Mtp *p = &m->mtp;
    if (p->on && p->have_pend) {
        mtp_rows(m, p->pend, seq, m->pos-1, 1, 0);
        p->pos = m->pos;
        p->have_pend = 0;
    }
    ss_runtime(m)->verifying = 1;
    if (model_forward(m, seq, n, logits, FWD_SPEC | FWD_ALL_LOGITS)) {
        ss_runtime(m)->verifying = 0;
        ss_runtime(m)->broken = 1;  /* do not reuse a possibly advanced MTP or target */
        return -1;
    }
    return 0;
}

int model_ss_commit(Model *m, int accepted) {
    if (!model_ss_ok(m) || !ss_runtime(m)->verifying || accepted < 0 ||
        accepted > m->snap_n || m->pos-m->spec_base != m->snap_n+1) return -1;
    int base = m->spec_base;
    if (commit_verified(m, accepted)) return -1;
    Mtp *p = &m->mtp;
    if (p->on) {
        if (accepted) mtp_rows(m, p->spec_hid, m->hist + base+1, base, accepted, 0);
        /* Don't bake a correction, EOS, stop string or interrupted guess into MTP.
           The next verify/ordinary forward (also after caching) supplies the real successor. */
        memcpy(p->pend, p->spec_hid + (size_t)accepted * p->HW, sizeof(float) * p->HW);
        p->pos = base + accepted;
        p->have_pend = 1;
    }
    ss_runtime(m)->verifying = 0;
    return 0;
}

/* ------------------------------------------------------------------ DFlash draft
   A small separate draft model ("block diffusion") that guesses a whole block of tokens in
   one forward pass, conditioned on hidden states of the target model at a few layers. The
   target then checks the block in one batched step, exactly like the MTP path: whatever is
   wrong is undone, so the output is the same as without it. Two versions:
   v1 (Qwen3.5-4B-DFlash): plain Qwen3-style layers; the context feature is the target's
   residual stream after each named layer.
   v2 (Qwen4-35B-A3B-Dflash2): adds a grouped dynamic causal conv around attention and MLP,
   and a candidate selector (rank-256 codebooks, top-16) that walks the block token by token.
   For Qwen4 the captured feature is the mixed hyper-connection input of the layer AFTER the
   named one; the last named layer (the final one) means the final mix. Reference: z-lab/dflash
   (PyTorch), SGLang's dflash, and justrach/nanoattention (MIT). */
#define DF_MAX_LAYERS 16
#define DF_MAX_CAP 8

static const VkllmTensor *df_find(const DFlash *df, const char *name) {
    for (int i = 0; i < df->ndir; i++) if (strncmp(df->dir[i].name, name, 96) == 0) return &df->dir[i];
    return NULL;
}
static int df_mat(DFlash *df, const char *name, int required, QMat *out) {
    QMat q; memset(&q, 0, sizeof q);
    if (out) *out = q;
    const VkllmTensor *t = df_find(df, name);
    if (!t) {
        if (required) { fprintf(stderr, "error: tensor '%s' missing from draft file\n", name); return -1; }
        return 0;
    }
    if ((t->type!=WT_F32 && t->type!=WT_Q8 && t->type!=WT_Q4) || t->ndim<1 || t->ndim>4 || t->offset > df->mf.size ||
        t->nbytes > df->mf.size - t->offset || !t->nbytes) {
        fprintf(stderr, "error: invalid draft tensor extent or rank for '%s'\n", name); return -1;
    }
    q.data = df->mf.base + t->offset;
    q.type = (int)t->type;
    q.rows = 1;
    for (uint32_t d=0; d<t->ndim; d++) {
        uint64_t n=t->shape[d];
        if (!n || n>INT_MAX || (d+1<t->ndim && q.rows>INT_MAX/(int64_t)n)) {
            fprintf(stderr,"error: invalid draft tensor shape for '%s'\n",name); return -1;
        }
        if (d+1<t->ndim) q.rows *= (int64_t)n;
        else q.cols = (int)n;
    }
    if (q.type!=WT_F32 && q.cols%QBLOCK) {
        fprintf(stderr,"error: unaligned draft tensor width for '%s'\n",name); return -1;
    }
    q.row_bytes = qmat_row_bytes(q.type, q.cols);
    if (!q.row_bytes || q.row_bytes>UINT64_MAX/(uint64_t)q.rows ||
        q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: draft tensor '%s' has unexpected size\n", name); return -1;
    }
    if (out) *out = q;
    return 0;
}
static int df_f32(DFlash *df, const char *name, const float **out) {
    if (out) *out = NULL;
    QMat q;
    if (df_mat(df, name, 1, &q) != 0) return -1;
    if (q.type != WT_F32) { fprintf(stderr, "error: draft tensor '%s' must be f32\n", name); return -1; }
    if (out) *out = (const float *)q.data;
    return 0;
}

/* RoPE of the draft: rotate-half over the first rot dims, one text position (no multimodal). */
static void df_rope(const DFlash *df, float *x, int pos) {
    int half = df->rot / 2;
    for (int i = 0; i < half; i++) {
        float f = (float)pos * df->inv_freq[i];
        float c = cosf(f), s = sinf(f);
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

/* Only accepted target features reach this cache. Speculative noise rows live
   separately in df->k/v, so they can never overwrite committed ring entries. */
static inline size_t df_slot(const DLayer *L, int absolute) {
    return (size_t)(L->ring_rows ? absolute % L->ring_rows : absolute);
}

/* Append T context rows (target features captured at slots slot0..) to the draft KV cache. */
static void df_commit(Model *m, int slot0, int T) {
    DFlash *df = &m->df;
    int H = df->H, nkv = df->nkv, hd = df->hd, fw = df->feat_w;
    for (int c0 = 0; c0 < T; c0 += 16) {
        int Tc = T - c0 < 16 ? T - c0 : 16;
        const float *feat = df->feat + (size_t)c0 * fw;
        if (df->fc.type != WT_F32) quant_rows(feat, Tc, fw, fw, df->qa, df->qad);
        MMJob j = job(&df->fc, Tc, feat, fw, df->qa, df->qad, df->ctxproj, H);
        mm_run(m, &j, 1);
        for (int t = 0; t < Tc; t++)
            rmsnorm(df->ctxproj + (size_t)t * H, df->ctxproj + (size_t)t * H, df->hidden_norm, H, df->eps, 0);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            if (L->k.type != WT_F32) quant_rows(df->ctxproj, Tc, H, H, df->qa, df->qad);
            MMJob jj[2];
            jj[0] = job(&L->k, Tc, df->ctxproj, H, df->qa, df->qad, df->k, nkv * hd);
            jj[1] = job(&L->v, Tc, df->ctxproj, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(m, jj, 2);
            for (int t = 0; t < Tc; t++) {
                int p = slot0 + c0 + t;
                size_t slot = df_slot(L, df->pos + c0 + t);
                int pos = m->rp[3 * p];
                for (int g = 0; g < nkv; g++) {
                    float *kr = df->k + (size_t)t * nkv * hd + g * hd;
                    rmsnorm(df->convx, kr, L->k_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, pos);
                    store_f16(L->kc + slot * nkv * hd + g * hd, df->convx, hd);
                    store_f16(L->vc + slot * nkv * hd + g * hd,
                              df->v + (size_t)t * nkv * hd + g * hd, hd);
                }
            }
        }
    }
    df->pos += T;
}

/* Capture one slot of the target features for the T rows just computed (src: T x D, contiguous). */
static void df_capture(Model *m, int slot, int T, const float *src) {
    DFlash *df = &m->df;
    int D = m->c[C_HIDDEN];
    for (int t = 0; t < T; t++)
        memcpy(df->feat + (size_t)t * df->feat_w + (size_t)slot * D, src + (size_t)t * D, sizeof(float) * D);
}

/* Both planning and loading must reject invalid widths before division,
   tensor-directory access or feature slot assignment. Legacy drafts carry
   no target weight revision or tokenizer digest. */
static int df_header_check(const int32_t *target, const VkllmHeader *h, uint64_t extent) {
    if (extent < sizeof *h || h->dir_offset < sizeof *h || h->dir_offset > extent ||
        !h->n_tensors || h->n_tensors > INT_MAX ||
        h->n_tensors > (extent-h->dir_offset)/sizeof(VkllmTensor)) return -1;
    const int32_t *c=h->cfg;
    if (c[0] != target[C_HIDDEN] || c[23] != target[C_VOCAB] || c[7] < 0 || c[7]>=c[23] ||
        c[1]<1 || c[1]>DF_MAX_LAYERS || c[2]<1 || c[3]<1 || c[2]%c[3] ||
        c[4]<1 || c[4]%2 || c[4]>512 || c[5]<1 || c[5]>INT_MAX/2 ||
        c[6]<2 || c[6]>SPEC_MAX+1 || c[8]<1 || c[8]>DF_MAX_CAP ||
        c[17]<0 || c[19]<0 || c[20]<0 || c[25]<0 || (c[25] && (c[25]>c[4] || c[25]%2)) ||
        (c[22] && (c[17]<1 || c[18]<1 || c[18]>64 || c[19]<1 || !c[20] || c[0]%c[20]))) return -1;
    if ((c[22]!=0 && c[22]!=1) || c[19]>INT_MAX/2 ||
        (int64_t)c[2]*c[4]>INT_MAX || (int64_t)c[3]*c[4]>INT_MAX ||
        (int64_t)c[8]*c[0]>INT_MAX || (int64_t)c[19]*(c[0]/(c[20]?c[20]:1))>INT_MAX/2)
        return -1;
    for (int i=0;i<c[8];++i) {
        if (c[9+i]<0 || c[9+i]>=target[C_LAYERS]) return -1;
        for (int j=0;j<i;j++) if (c[9+i]==c[9+j]) return -1;
    }
    return 0;
}

static int df_load(Model *m, const char *path, int cpu_ring) {
    DFlash *df = &m->df;
    if (map_file(path, &df->mf)) { fprintf(stderr, "error: cannot open draft file '%s'\n", path); goto fail; }
    const VkllmHeader *h = (const VkllmHeader *)df->mf.base;
    if (df->mf.size < sizeof(VkllmHeader) || memcmp(h->magic, "DFLASH1\0", 8) != 0 || h->version < 1 || h->version > VKLLM_VERSION) {
        fprintf(stderr, "error: '%s' is not a DFlash draft file (run tools/convert.py --draft-model ...)\n", path); goto fail;
    }
    if (df_header_check(m->c,h,df->mf.size)) {
        fprintf(stderr,"error: incompatible DFlash dimensions, capture slots or directory for '%s'\n",path);
        goto fail;
    }
    const int32_t *c = h->cfg;
    df->H = c[0]; df->NL = c[1]; df->nh = c[2]; df->nkv = c[3]; df->hd = c[4]; df->I = c[5];
    df->block = c[6]; df->mask = c[7]; df->ncap = c[8];
    for (int i = 0; i < df->ncap && i < DF_MAX_CAP; i++) df->ids[i] = c[9 + i];
    df->sel_rank = c[17]; df->sel_topk = c[18]; df->conv_k = c[19]; df->conv_group = c[20];
    df->window = c[21]; df->v2 = c[22]; df->rot = c[25] > 0 ? c[25] : df->hd;
    df->eps = h->rms_eps; df->theta = h->rope_theta;
    df->dir = (const VkllmTensor *)(df->mf.base + h->dir_offset); df->ndir = (int)h->n_tensors;
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], V = m->c[C_VOCAB];
    if (df_mat(df, "fc.weight", 1, &df->fc) != 0) goto fail;
    if (df->fc.cols != df->ncap * D || df->fc.rows != df->H) { fprintf(stderr, "error: draft fc has the wrong shape\n"); goto fail; }
    if (df_f32(df, "hidden_norm.weight", &df->hidden_norm) != 0) goto fail;
    if (df_f32(df, "norm.weight", &df->norm) != 0) goto fail;
    char n[200];
    for (int l = 0; l < df->NL; l++) {
        DLayer *L = &df->L[l];
        L->full = h->layer_types[l] == 1;
#define DM(f, nm) do { snprintf(n, sizeof n, "layers.%d.%s", l, nm); if (df_mat(df, n, 1, &L->f) != 0) goto fail; } while (0)
#define DF(f, nm) do { snprintf(n, sizeof n, "layers.%d.%s", l, nm); if (df_f32(df, n, &L->f) != 0) goto fail; } while (0)
        DF(in_norm, "input_layernorm.weight"); DF(post_norm, "post_attention_layernorm.weight");
        DM(q, "self_attn.q_proj.weight"); DM(k, "self_attn.k_proj.weight"); DM(v, "self_attn.v_proj.weight");
        DM(o, "self_attn.o_proj.weight");
        DF(q_norm, "self_attn.q_norm.weight"); DF(k_norm, "self_attn.k_norm.weight");
        DM(gate, "mlp.gate_proj.weight"); DM(up, "mlp.up_proj.weight"); DM(down, "mlp.down_proj.weight");
        if (df->v2) {
            DM(ac_proj, "attention_conv.kernel_projection.weight"); DM(mc_proj, "mlp_conv.kernel_projection.weight");
            DF(ac_base, "attention_conv.base_kernel"); DF(mc_base, "mlp_conv.base_kernel");
        }
#undef DM
#undef DF
    }
    if (df->v2) {
        if (df_mat(df, "candidate_selector.hidden_projection.weight", 1, &df->sel_proj) != 0) goto fail;
        if (df_mat(df, "candidate_selector.predecessor_codebook.weight", 1, &df->pred_cb) != 0) goto fail;
        if (df_mat(df, "candidate_selector.successor_codebook.weight", 1, &df->succ_cb) != 0) goto fail;
        if (df->sel_rank < 1 || df->sel_topk < 1 || df->sel_topk > 64 || df->conv_k < 1 ||
            df->H % df->conv_group || df->pred_cb.rows < V || df->succ_cb.rows < V) {
            fprintf(stderr, "error: bad DFlash2 selector/conv config\n"); goto fail;
        }
    }
    /* which target layer feeds which capture slot */
    for (int l = 0; l < MAX_LAYERS; l++) { df->cap_after[l] = -1; df->cap_attn[l] = -1; }
    df->cap_final = -1;
    for (int s = 0; s < df->ncap; s++) {
        int id = df->ids[s];
        if (m->HCn > 1) {
            if (id == NL - 1) df->cap_final = s;   /* the final mix */
            else df->cap_attn[id + 1] = s;         /* mixed attention input of the next layer */
        } else df->cap_after[id] = s;              /* residual stream after the layer */
    }
    /* buffers (row scratch must also hold the 16-row chunks of df_commit) */
    int ctx = m->ctx, B = m->Bcap, R = df->block < 16 ? 16 : df->block;
    size_t kv = (size_t)df->nkv * df->hd;
    for (int l = 0; l < df->NL; l++) {
        DLayer *L = &df->L[l];
        if (cpu_ring && df->v2 && h->layer_types[l]==0 && df->window>0 && df->window<ctx) {
            L->ring_rows = df->window;
            ++df->ring_layers;
        }
        size_t rows = L->ring_rows ? L->ring_rows : ctx;
        L->kc = (uint16_t *)rm_aligned(m,RM_DFLASH,sizeof(uint16_t) * rows * kv);
        L->vc = (uint16_t *)rm_aligned(m,RM_DFLASH,sizeof(uint16_t) * rows * kv);
    }
    if (cpu_ring) {
        uint64_t saved = df->ring_layers ? 4ull*kv*df->ring_layers*(ctx-df->window) : 0;
        fprintf(stderr,"DFLASH_RING layers=%d window=%d capacity_bytes_saved=%" PRIu64
                " text_only=%d disk_state=%s\n",df->ring_layers,df->window,saved,
                !!df->ring_layers,df->ring_layers?"disabled":"unchanged");
    }
    df->feat_w = df->ncap * D;
    df->feat = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (size_t)B * df->feat_w);
    df->captmp = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (size_t)B * D);
    size_t qmax = (size_t)df->feat_w;
    size_t cand[] = {(size_t)df->H, (size_t)df->nh * df->hd, (size_t)2 * df->I, (size_t)df->sel_rank};
    for (int i = 0; i < 4; i++) if (cand[i] > qmax) qmax = cand[i];
    df->qmax = qmax;
    df->qa = (int8_t *)rm_aligned(m,RM_DFLASH,(size_t)B * qmax);
    df->qad = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (XD_ROW(B * qmax / QBLOCK) + 64));
    df->ctxproj = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * 16 * df->H);
    df->x = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->H);
    df->xn = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->H);
    df->convx = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->H);
    df->dyn = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * 2 * df->conv_k * (df->H / (df->conv_group ? df->conv_group : 1)));
    df->q = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->nh * df->hd);
    df->k = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * kv);
    df->v = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * kv);
    df->o = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->nh * df->hd);
    df->gu = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * 2 * df->I);
    df->hs = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * df->I);
    df->logits = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (size_t)(R - 1) * V);
    df->hproj = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * R * (df->sel_rank ? df->sel_rank : 1));
    df->cb_a = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    df->cb_b = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    int scw = ctx + R + 1;   /* the full-attention layer sees the whole context */
    df->scw = scw;
    df->scores = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (size_t)m->nthreads * scw);
    df->inv_freq = (float *)rm_aligned(m,RM_DFLASH,sizeof(float) * (df->rot / 2 + 1));
    for (int i = 0; i < df->rot / 2; i++)
        df->inv_freq[i] = (float)(1.0 / pow((double)df->theta, (2.0 * i) / (double)df->rot));
    if (m->spec_cap < df->block - 1) m->spec_cap = df->block - 1;   /* undo snapshots for the whole block */
    df->present = df->on = 1;
    m->mtp.on = 0;   /* the DFlash draft replaces MTP drafting */
    return 0;
fail:
    if (df->mf.base) unmap_file(&df->mf);
    memset(df, 0, sizeof *df);
    return -1;
}
/* v2 grouped dynamic causal conv. prepare: y = conv(x) with base[0] + dynamic[0], and keeps
   dynamic[1] for finish (applied to the block output before the residual add). The conv sees
   only the noise block, zero-padded on the left, exactly as in the reference. */
static void df_conv_prepare(Model *m, DFlash *df, const QMat *proj, const float *base, const float *x, float *y, float *dyn, int R) {
    int H = df->H, K = df->conv_k, groups = H / df->conv_group, dw = 2 * K * groups;
    if (proj->type != WT_F32) quant_rows(x, R, H, H, df->qa, df->qad);
    MMJob j = job(proj, R, x, H, df->qa, df->qad, dyn, dw);
    mm_run(m, &j, 1);
    for (int t = 0; t < R; t++) {
        for (int c = 0; c < H; c++) {
            int g = c / df->conv_group;
            float acc = 0;
            for (int o = 0; o < K && o <= t; o++) {
                float w = base[(size_t)o * H + c] + dyn[(size_t)t * dw + o * groups + g];
                acc += w * x[(size_t)(t - o) * H + c];
            }
            y[(size_t)t * H + c] = acc;
        }
    }
}
static void df_conv_finish(DFlash *df, const float *base, const float *x, float *y, const float *dyn, int R) {
    int H = df->H, K = df->conv_k, groups = H / df->conv_group, dw = 2 * K * groups;
    for (int t = 0; t < R; t++) {
        for (int c = 0; c < H; c++) {
            int g = c / df->conv_group;
            float acc = 0;
            for (int o = 0; o < K && o <= t; o++) {
                float w = base[(size_t)(K + o) * H + c] + dyn[(size_t)t * dw + (K + o) * groups + g];
                acc += w * x[(size_t)(t - o) * H + c];
            }
            y[(size_t)t * H + c] = acc;
        }
    }
}

/* one query row/head of the noise block: attends to the cached context (sliding window or
   full) and to the earlier noise rows (causal). Keys/values of the context are fp16. */
typedef struct { Model *m; DLayer *L; int R, p0; } DFACtx;
static void df_att_task(void *v, int task, int th) {
    DFACtx *c = (DFACtx *)v;
    Model *m = c->m; DFlash *df = &m->df; DLayer *L = c->L;
    int nh = df->nh, nkv = df->nkv, hd = df->hd;
    int t = task / nh, h = task % nh, kvh = h / (nh / nkv);
    const float *q = df->q + (size_t)t * nh * hd + h * hd;
    int pos = c->p0 + t;
    int lo = L->full ? 0 : pos - df->window + 1;
    if (lo < 0) lo = 0;
    if (lo > df->pos) lo = df->pos;
    int nctx = df->pos - lo, n = nctx + t + 1;
    float *sc = df->scores + (size_t)th * df->scw;
    float scale = 1.0f / sqrtf((float)hd);
    size_t kv = (size_t)nkv * hd;
    for (int j = 0; j < nctx; j++)
        sc[j] = dot_f32_f16(q, L->kc + df_slot(L, lo + j) * kv + kvh * hd, hd) * scale;
    for (int j = 0; j <= t; j++)
        sc[nctx + j] = dot_f32(q, df->k + (size_t)j * kv + kvh * hd, hd) * scale;
    float mx = sc[0];
    for (int j = 1; j < n; j++) if (sc[j] > mx) mx = sc[j];
    float sum = 0;
    for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
    float inv = 1.0f / sum;
    float *o = df->o + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int j = 0; j < nctx; j++) axpy_f16(o, sc[j] * inv, L->vc + df_slot(L, lo + j) * kv + kvh * hd, hd);
    for (int j = 0; j <= t; j++) axpy_f32(o, sc[nctx + j] * inv, df->v + (size_t)j * kv + kvh * hd, hd);
}

/* v2 candidate selector: top-k words per slot, then a walk scored with the codebooks:
   score = logit + <pred_codebook[prev] * hidden_proj, succ_codebook[cand]>. Greedy walk;
   the target's acceptance rule keeps the output distribution exact either way. */
static void df_selector(Model *m, int anchor, int k, int *drafts) {
    DFlash *df = &m->df;
    int V = m->c[C_VOCAB], rank = df->sel_rank, K = df->sel_topk;
    if (df->sel_proj.type != WT_F32) quant_rows(df->xn + df->H, k, df->H, df->H, df->qa, df->qad);
    MMJob j = job(&df->sel_proj, k, df->xn + df->H, df->H, df->qa, df->qad, df->hproj, rank);
    mm_run(m, &j, 1);
    int prev = anchor;
    for (int i = 0; i < k; i++) {
        const float *lg = df->logits + (size_t)i * V;
        int cid[64] = {0}; float cv[64] = {0}; int nc = 0;
        /* the K best logits (same result as replacing the smallest kept one whenever a larger one comes along, but the
           smallest is only searched for after a replacement: one compare per word instead of K) */
        int mi = 0; float thr = -INFINITY;
        for (int v = 0; v < V; v++) {
            float s = lg[v];
            if (nc < K) {
                cid[nc] = v; cv[nc] = s; nc++;
                if (nc == K) { mi = 0; for (int u = 1; u < K; u++) if (cv[u] < cv[mi]) mi = u; thr = cv[mi]; }
            } else if (s > thr) {
                cid[mi] = v; cv[mi] = s;
                mi = 0; for (int u = 1; u < K; u++) if (cv[u] < cv[mi]) mi = u;
                thr = cv[mi];
            }
        }
        dequant_row(&df->pred_cb, prev, df->cb_a);
        const float *hp = df->hproj + (size_t)i * rank;
        for (int r = 0; r < rank; r++) df->cb_a[r] *= hp[r];
        int best = 0; float bs = -INFINITY;
        for (int u = 0; u < nc; u++) {
            dequant_row(&df->succ_cb, cid[u], df->cb_b);
            float sc = cv[u] + dot_f32(df->cb_a, df->cb_b, rank);
            if (sc > bs) { bs = sc; best = u; }
        }
        prev = cid[best];
        drafts[i] = prev;
    }
}

static void df_selector_picks(Model *m, int anchor, int k, const Pick *picks, int *drafts) {
    DFlash *df = &m->df;
    int rank = df->sel_rank, K = df->sel_topk;
    if (K > PICK_MAX) K = PICK_MAX;
    if (df->sel_proj.type != WT_F32) quant_rows(df->xn + df->H, k, df->H, df->H, df->qa, df->qad);
    MMJob j = job(&df->sel_proj, k, df->xn + df->H, df->H, df->qa, df->qad, df->hproj, rank);
    mm_run(m, &j, 1);
    int prev = anchor;
    for (int i = 0; i < k; i++) {
        int nc = picks[i].n;
        if (nc > K) nc = K;
        if (nc <= 0) {
            prev = 0;
            drafts[i] = 0;
            continue;
        }
        int cid[PICK_MAX];
        float cv[PICK_MAX];
        for (int u = 0; u < nc; u++) {
            cid[u] = picks[i].id[u];
            cv[u] = picks[i].v[u];
        }
        dequant_row(&df->pred_cb, prev, df->cb_a);
        const float *hp = df->hproj + (size_t)i * rank;
        for (int r = 0; r < rank; r++) df->cb_a[r] *= hp[r];
        int best = 0; float bs = -INFINITY;
        for (int u = 0; u < nc; u++) {
            dequant_row(&df->succ_cb, cid[u], df->cb_b);
            float sc = cv[u] + dot_f32(df->cb_a, df->cb_b, rank);
            if (sc > bs) { bs = sc; best = u; }
        }
        prev = cid[best];
        drafts[i] = prev;
    }
}

/* Draft up to k guesses after the known next token: one forward of the whole noise block [next_tok, MASK x k]. First the
   draft cache gets the cT context rows of target positions cs0.. (what the last verification kept). Returns the number of
   guesses written.
   Two drafters: copy-ahead looks for the earlier text that matches the most of the latest words. Its block (at most
   copy_cap words) replaces the draft's guesses when it is longer and agrees with ALL of the draft's guesses, or when the
   match is long (copy_strong words), the last copy was accepted whole and the block is at least as long as the draft's.
   After a copy block was accepted whole, a long match skips the draft forward altogether. (v1.6.0 took the copy when it
   agreed with the draft's first guess only, or on a long match alone: in a code edit with renames the copy then
   overrode a draft that was right 96% of the time, at the renamed words.) Every choice here depends only on the text,
   never on timings, and only decides which words are guessed: the target checks them all, so the output is the same
   as without any draft. */
static int df_draft(Model *m, int next_tok, int k, int *drafts, int cs0, int cT) {
    DFlash *df = &m->df;
    int *last=m->ci_active ? &m->ci_last : &m->copy_last;
    int full=m->ci_active ? m->ci_full : m->copy_full;
    int c[SPEC_MAX], len = 0, cmax = m->copy_max < m->spec_cap ? m->copy_max : m->spec_cap;
    if (!m->ci_active && m->copy_cap > 0 && cmax > m->copy_cap) cmax = m->copy_cap;
    if (profile && m->copy_on && !m->ci_active && k > 0) ++profile->copy_attempts;
    int nc = m->copy_on && k > 0 ? copy_match(m, next_tok, cmax, c, &len) : 0;
    int strong = m->copy_strong > 0 && len >= m->copy_strong;
    if (k < 1 || (nc > k && strong && full)) {   /* no draft forward: only the cache rows */
        if (cT > 0) {
            MP_BEGIN;
            if (m->df_gpu) { gpu_df_run(m->gpu, session_graph(m), df->pos, cs0, cT, 0, 0, 0, NULL, NULL); if (gpu_failed(m->gpu)) return 0; df->pos += cT; }
            else df_commit(m, cs0, cT);
            MP_END(MP_DRAFT_LAYER);
        }
        *last = 0;
        if (k < 1) return 0;
        memcpy(drafts, c, sizeof(int) * nc);
        mp_copy_selected(nc, 1);
        *last = nc;
        return nc;
    }
    if (k > df->block - 1) k = df->block - 1;
    if (k > SPEC_MAX) k = SPEC_MAX;
    int R = k + 1, H = df->H, nh = df->nh, nkv = df->nkv, hd = df->hd, V = m->c[C_VOCAB];
    int p0 = m->pos ? m->nrp[m->pos - 1] : 0;
    dequant_row(&m->embed, next_tok, df->x);
    for (int t = 1; t < R; t++) dequant_row(&m->embed, df->mask, df->x + (size_t)t * H);
    MP_BEGIN;
    int gpick = m->df_gpu && m->head_gpu && !df->v2 && !m->df_dump;   /* v1 drafts: the best word per row, picked on the GPU */
    int gpick2 = m->df_gpu && m->head_gpu && df->v2 && df->sel_topk >= 1 && df->sel_topk <= PICK_MAX && !m->df_dump && env_bool_default("VKLLM_GPU_DF_HEAD", 1);
    Pick df_picks[SPEC_MAX];
    if (m->df_gpu) {
        if (gpick) gpu_df_pick(m->gpu, drafts);
        else if (gpick2) gpu_df_pick_topk(m->gpu, df->sel_topk, df_picks);
        gpu_df_run(m->gpu, session_graph(m), df->pos, cs0, cT, df->pos + cT, R, p0, df->x, gpick ? NULL : df->xn + H);
        if (gpu_failed(m->gpu)) { MP_END(MP_GPU_HOST); return 0; }
        df->pos += cT;
    } else {
        if (cT > 0) df_commit(m, cs0, cT);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->in_norm, H, df->eps, 0);
            const float *ain = df->xn;
            if (df->v2) { df_conv_prepare(m, df, &L->ac_proj, L->ac_base, df->xn, df->convx, df->dyn, R); ain = df->convx; }
            if (L->q.type != WT_F32) quant_rows(ain, R, H, H, df->qa, df->qad);
            MMJob j[3];
            j[0] = job(&L->q, R, ain, H, df->qa, df->qad, df->q, nh * hd);
            j[1] = job(&L->k, R, ain, H, df->qa, df->qad, df->k, nkv * hd);
            j[2] = job(&L->v, R, ain, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(m, j, 3);
            for (int t = 0; t < R; t++) {
                for (int h = 0; h < nh; h++) {
                    float *qh = df->q + (size_t)t * nh * hd + h * hd;
                    rmsnorm(df->convx, qh, L->q_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, p0 + t);
                    memcpy(qh, df->convx, sizeof(float) * hd);
                }
                for (int g = 0; g < nkv; g++) {
                    float *kh = df->k + (size_t)t * nkv * hd + g * hd;
                    rmsnorm(df->convx, kh, L->k_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, p0 + t);
                    memcpy(kh, df->convx, sizeof(float) * hd);
                }
            }
            DFACtx ac = {m, L, R, p0};
            pool_run(df_att_task, &ac, R * nh);
            if (L->o.type != WT_F32) quant_rows(df->o, R, nh * hd, nh * hd, df->qa, df->qad);
            MMJob jo = job(&L->o, R, df->o, nh * hd, df->qa, df->qad, df->xn, H);
            mm_run(m, &jo, 1);
            if (df->v2) {
                df_conv_finish(df, L->ac_base, df->xn, df->convx, df->dyn, R);
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->convx + (size_t)t * H, H);
            } else {
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->xn + (size_t)t * H, H);
            }
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->post_norm, H, df->eps, 0);
            const float *min = df->xn;
            if (df->v2) { df_conv_prepare(m, df, &L->mc_proj, L->mc_base, df->xn, df->convx, df->dyn, R); min = df->convx; }
            if (L->gate.type != WT_F32) quant_rows(min, R, H, H, df->qa, df->qad);
            MMJob jm[2];
            jm[0] = job(&L->gate, R, min, H, df->qa, df->qad, df->gu, 2 * df->I);
            jm[1] = job(&L->up, R, min, H, df->qa, df->qad, df->gu + df->I, 2 * df->I);
            mm_run(m, jm, 2);
            for (int t = 0; t < R; t++) {
                const float *g = df->gu + (size_t)t * 2 * df->I;
                float *h = df->hs + (size_t)t * df->I;
                for (int i = 0; i < df->I; i++) h[i] = siluf(g[i]) * g[df->I + i];
            }
            if (L->down.type != WT_F32) quant_rows(df->hs, R, df->I, df->I, df->qa, df->qad);
            MMJob jd = job(&L->down, R, df->hs, df->I, df->qa, df->qad, df->xn, H);
            mm_run(m, &jd, 1);
            if (df->v2) {
                df_conv_finish(df, L->mc_base, df->xn, df->convx, df->dyn, R);
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->convx + (size_t)t * H, H);
            } else {
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->xn + (size_t)t * H, H);
            }
        }
        for (int t = 1; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, df->norm, H, df->eps, 0);
    }
    MP_END(MP_DRAFT_LAYER);
    { MP_BEGIN;
    if (gpick2) {
        df_selector_picks(m, next_tok, k, df_picks, drafts);
    } else if (!gpick) {
        head_scores(m, df->xn + H, k, df->logits, m->head_capacity);   /* rows 1..k: the MASK slots */
        if (df->v2) df_selector(m, next_tok, k, drafts);
        else for (int i = 0; i < k; i++) drafts[i] = argmax(df->logits + (size_t)i * V, V);
    }
    MP_END(MP_DRAFT_HEAD); }
    if (m->df_dump) memcpy(m->df_dump, df->logits, sizeof(float) * (size_t)k * V);
    *last = 0;
    int agree = 0;   /* how many of the draft's guesses the copy repeats */
    while (agree < k && agree < nc && c[agree] == drafts[agree]) agree++;
    if ((nc > k && agree == k) || (strong && full && nc >= k)) {
        memcpy(drafts, c, sizeof(int) * nc);
        mp_copy_selected(nc, 0);
        *last = nc;
        return nc;
    }
    return k;
}
int model_dflash_draft(Model *m, int next_tok, int k, int *drafts) {
    if (!m->df.on) return 0;
    return df_draft(m, next_tok, k, drafts, 0, 0);
}

int model_dflash_available(const Model *m) { return m->df.on; }
int model_dflash_block(const Model *m) { return m->df.block; }
void model_set_dflash_dump(Model *m, float *buf) { m->df_dump = buf; }
/* Keep the accepted rows of the last verification (target state and draft KV), then draft again. */
static int dflash_redraft(Model *m, int accepted, int next_tok, int k, int *drafts) {
    if (m->ci_active) m->ci_full=m->ci_last>0 && accepted>=m->ci_last;
    else m->copy_full = m->copy_last > 0 && accepted >= m->copy_last;
    if (!m->ci_active && m->copy_last > 0) {   /* the copy length follows how well copies are doing: every checked row costs (MoE: experts) */
        int lo = m->df.block > 2 ? m->df.block : 2;
        m->copy_cap = m->copy_full ? 2 * m->copy_cap : m->copy_cap / 2;
        if (m->copy_cap > m->copy_max) m->copy_cap = m->copy_max;
        if (m->copy_cap < lo) m->copy_cap = lo;
    }
    return df_draft(m, next_tok, k, drafts, m->spec_base, accepted + 1);
}
int model_accept_checked(Model *m, int dflash, int accepted, int next_tok, int k, int *drafts, int *count) {
    if (!count) return -1;
    *count = 0;
    if (!m || (k > 0 && !drafts) || (dflash && !m->df.on) ||
        ((m->mtp.on || (dflash && k > 0)) && (unsigned)next_tok >= (unsigned)model_vocab(m)) ||
        (m->ss && ss_runtime(m)->verifying)) return -1;
    enum ModelProfPhase prev = profile ? profile->phase : MP_DECODE;
    if (profile) profile->phase = MP_VERIFY;
    MP_BEGIN;
    int rc = commit_verified(m, accepted);
    MP_END(MP_COMMIT);
    if (profile) profile->phase = prev;
    if (rc) return -1;
    if (m->words_pilot) words_boundary(m, accepted + 1, k);
    *count = dflash ? dflash_redraft(m, accepted, next_tok, k, drafts)
                    : spec_redraft(m, accepted, next_tok, k, drafts);
    if (gpu_failed(m->gpu)) { *count = 0; model_reset(m); return -1; }
    return 0;
}
int model_spec_limit(const Model *m) {
    if (!m || m->B < 2 || m->verify_cap < 1) return 0;
    int n = m->B - 1;
    if (n > m->verify_cap) n = m->verify_cap;
    return n < SPEC_MAX ? n : SPEC_MAX;
}
int model_spec_prepare(Model *m, int current) {
    if (!m || gpu_failed(m->gpu) || m->spec_rows || m->pos < 1 ||
        (m->ss && ss_runtime(m)->verifying) || (unsigned)current >= (unsigned)model_vocab(m)) return -1;
    Mtp *p = &m->mtp;
    if (p->on && p->have_pend) {
        mtp_rows(m, p->pend, &current, m->pos-1, 1, 0);
        p->pos = m->pos; p->have_pend = 0;
    }
    return 0;
}
int model_spec_commit_deferred(Model *m, int accepted) {
    if (!m || (m->ss && ss_runtime(m)->verifying)) return -1;
    int base = m->spec_base;
    enum ModelProfPhase prev = profile ? profile->phase : MP_DECODE;
    if (profile) profile->phase = MP_VERIFY;
    MP_BEGIN;
    int rc = commit_verified(m, accepted);
    if (!rc) {
        Mtp *p = &m->mtp;
        if (p->on) {
            if (accepted) mtp_rows(m, p->spec_hid, m->hist + base + 1, base, accepted, 0);
            memcpy(p->pend, p->spec_hid + (size_t)accepted * p->HW, (size_t)p->HW * sizeof(float));
            p->pos = base + accepted; p->have_pend = 1;
        }
        /* Commit the retained target features once; defer proposal to the next
           viable iteration. k==0 requires neither next-token ID nor output. */
        if (m->df.on) dflash_redraft(m, accepted, 0, 0, NULL);
        if (gpu_failed(m->gpu)) { model_reset(m); rc = -1; }
    }
    MP_END(MP_COMMIT);
    if (profile) profile->phase = prev;
    return rc;
}
/* Source-compatible count-only APIs: an invalid or repeated accept produces no guesses. */
int model_spec_accept(Model *m, int accepted, int next_tok, int k, int *drafts) {
    int count; model_accept_checked(m, 0, accepted, next_tok, k, drafts, &count); return count;
}
int model_dflash_accept(Model *m, int accepted, int next_tok, int k, int *drafts) {
    int count; model_accept_checked(m, 1, accepted, next_tok, k, drafts, &count); return count;
}
/* ------------------------------------------------------------------ control vectors
   A control vector file (GGUF, the llama.cpp format) holds one direction per layer, named
   direction.N: it acts on the output of layer N (counting from 0). "project" removes the part of
   the hidden state that points along the (unit-length) direction, x -= scale * (x.d) d, which is
   how refusal directions are removed ("abliteration" without changing the weights); "add" adds
   scale * d. Qwen4 keeps 4 streams of the hidden state: each stream is changed the same way, so
   any mix of them has the direction removed too. */
typedef struct { const uint8_t *p, *end; int bad; } GgufRd;
static uint64_t gg_u(GgufRd *r, int n) {
    uint64_t v = 0;
    if (r->p + n > r->end) { r->bad = 1; return 0; }
    for (int i = 0; i < n; i++) v |= (uint64_t)r->p[i] << (8 * i);
    r->p += n;
    return v;
}
static const uint8_t *gg_str(GgufRd *r, uint64_t *len) {
    *len = gg_u(r, 8);
    if (r->bad || *len > (uint64_t)(r->end - r->p)) { r->bad = 1; return NULL; }
    const uint8_t *s = r->p; r->p += *len;
    return s;
}
static void gg_skip(GgufRd *r, uint32_t type) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { uint64_t n; gg_str(r, &n); return; }
    if (type == 9) {
        uint32_t et = (uint32_t)gg_u(r, 4); uint64_t n = gg_u(r, 8);
        for (uint64_t i = 0; i < n && !r->bad; i++) gg_skip(r, et);
        return;
    }
    if (type > 12) { r->bad = 1; return; }
    gg_u(r, sz[type]);
}
void model_cvec_clear(Model *m) {
    if (!m) return;
    int NL = m->c[C_LAYERS];
    for (int l = 0; l < NL && l < MAX_LAYERS; l++) {
        m->layers[l].cvec = NULL;
        m->layers[l].cvec_k = 0;
    }
    if (m->ink) {
        for (int l = 0; l < m->ink->nvis; l++) {
            m->ink->visit_cvec[l] = NULL;
            m->ink->visit_cvec_k[l] = 0;
        }
    }
    free(m->cvec_dyn);
    m->cvec_dyn = NULL;
    m->cvec_buf = NULL;
    m->cvec_n = 0;
    if (m->gpu) gpu_cvec_clear(m->gpu);
    if (rm_store(m)->gpu_aux) gpu_cvec_clear(rm_store(m)->gpu_aux);
}

static int cvec_load_checked(Model *m, const char *path, float scale, int mode, int first, int last,
                             int runtime_dyn, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS];
    int max_nl = m->ink ? m->ink->nvis : NL;
    MappedFile f;
    if (map_file(path, &f)) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open control vector '%s'", path);
        return -1;
    }
    GgufRd r = {f.base, f.base + f.size, 0};
    if (f.size < 24 || memcmp(f.base, "GGUF", 4)) {
        unmap_file(&f);
        if (err && err_cap) snprintf(err, err_cap, "'%s' is not a valid GGUF control vector file", path);
        return -1;
    }
    r.p += 4;
    uint32_t ver = (uint32_t)gg_u(&r, 4);
    uint64_t nt = gg_u(&r, 8), nkv = gg_u(&r, 8), align = 32;
    if (ver < 2) {
        unmap_file(&f);
        if (err && err_cap) snprintf(err, err_cap, "'%s': GGUF version %u is too old", path, ver);
        return -1;
    }
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
        uint64_t kl; const uint8_t *k = gg_str(&r, &kl);
        uint32_t type = (uint32_t)gg_u(&r, 4);
        if (k && kl == 17 && !memcmp(k, "general.alignment", 17) && type == 4) align = gg_u(&r, 4);
        else gg_skip(&r, type);
    }
    typedef struct { int layer, k; uint64_t off; } TI;
    TI *ti = (TI *)calloc(nt ? nt : 1, sizeof(TI));
    if (!ti) { unmap_file(&f); if (err && err_cap) snprintf(err, err_cap, "out of memory"); return -1; }
    int n = 0, per_visit = 0;
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        uint64_t nl; const uint8_t *name = gg_str(&r, &nl);
        uint32_t nd = (uint32_t)gg_u(&r, 4); uint64_t cnt = 1;
        for (uint32_t d = 0; d < nd && d < 4; d++) cnt *= gg_u(&r, 8);
        uint32_t type = (uint32_t)gg_u(&r, 4); uint64_t off = gg_u(&r, 8);
        char nm[64] = {0};
        if (!name || nl >= sizeof nm || nd > 4) { r.bad = 1; break; }
        memcpy(nm, name, nl);
        int k = 0;
        const char *num;
        if (!strncmp(nm, "direction.", 10)) num = nm + 10;
        else if (!strncmp(nm, "direction_", 10) && nm[10] >= '1' && nm[10] < '0' + CVEC_MAXK && nm[11] == '.') { k = nm[10] - '0'; num = nm + 12; }
        else continue;
        int layer = atoi(num);
        if (type != 0 || cnt != (uint64_t)D) {
            if (err && err_cap) snprintf(err, err_cap, "%s has %llu values; this model needs %d float32 values per layer (vector was made for another model)", nm, (unsigned long long)cnt, D);
            free(ti); unmap_file(&f); return -1;
        }
        if (layer < 0 || layer >= max_nl) {
            if (err && err_cap) snprintf(err, err_cap, "%s targets layer %d but this model has %d layers", nm, layer, max_nl);
            free(ti); unmap_file(&f); return -1;
        }
        if (m->ink && layer >= NL) per_visit = 1;
        ti[n].layer = layer; ti[n].k = k; ti[n].off = off; n++;
    }
    uint64_t data = ((uint64_t)(r.p - f.base) + align - 1) / align * align;
    if (r.bad) {
        free(ti); unmap_file(&f);
        if (err && err_cap) snprintf(err, err_cap, "'%s': damaged GGUF file", path);
        return -1;
    }
    int slots = (m->ink && per_visit) ? max_nl : NL;
    float *buf = NULL;
    if (runtime_dyn) {
        buf = (float *)calloc((size_t)slots * CVEC_MAXK * (size_t)D, sizeof(float));
        if (!buf) { free(ti); unmap_file(&f); if (err && err_cap) snprintf(err, err_cap, "out of memory"); return -1; }
    } else {
        buf = (float *)rm_aligned(m, RM_SCRATCH, sizeof(float) * (size_t)slots * CVEC_MAXK * (size_t)D);
    }
    float *raw = (float *)calloc((size_t)slots * CVEC_MAXK * (size_t)D, sizeof(float));
    double *q = (double *)malloc(sizeof(double) * (size_t)D);
    if (!raw || !q) {
        if (runtime_dyn) free(buf);
        free(raw); free(q); free(ti); unmap_file(&f);
        if (err && err_cap) snprintf(err, err_cap, "out of memory");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (data + ti[i].off + (uint64_t)D * 4 > f.size) {
            if (runtime_dyn) free(buf);
            free(raw); free(q); free(ti); unmap_file(&f);
            if (err && err_cap) snprintf(err, err_cap, "'%s': file is cut short", path);
            return -1;
        }
        memcpy(raw + ((size_t)ti[i].layer * CVEC_MAXK + (size_t)ti[i].k) * (size_t)D, f.base + data + ti[i].off, sizeof(float) * (size_t)D);
    }
    if (runtime_dyn) model_cvec_clear(m);
    if (runtime_dyn) m->cvec_dyn = buf;
    m->cvec_buf = buf;
    m->cvec_scale = scale;
    m->cvec_mode = mode;
    m->cvec_n = 0;
    if (first == 0 && last == 0) last = slots - 1;
    for (int l = first < 0 ? 0 : first; l <= last && l < slots; l++) {
        int K = 0;
        float *dst = buf + (size_t)l * CVEC_MAXK * (size_t)D;
        for (int k = 0; k < CVEC_MAXK; k++) {
            const float *src = raw + ((size_t)l * CVEC_MAXK + (size_t)k) * (size_t)D;
            double nn = 0;
            for (int j = 0; j < D; j++) { q[j] = src[j]; nn += q[j] * q[j]; }
            if (nn == 0) continue;
            if (m->cvec_mode == CVEC_PROJECT) {
                double n0 = sqrt(nn);
                for (int e = 0; e < K; e++) {
                    double dot = 0;
                    for (int j = 0; j < D; j++) dot += q[j] * dst[(size_t)e * D + j];
                    for (int j = 0; j < D; j++) q[j] -= dot * dst[(size_t)e * D + j];
                }
                nn = 0;
                for (int j = 0; j < D; j++) nn += q[j] * q[j];
                if (sqrt(nn) < 1e-3 * n0) continue;
                for (int j = 0; j < D; j++) q[j] /= sqrt(nn);
            }
            for (int j = 0; j < D; j++) dst[(size_t)K * D + j] = (float)q[j];
            K++;
        }
        if (!K) continue;
        if (m->ink && per_visit) { m->ink->visit_cvec[l] = dst; m->ink->visit_cvec_k[l] = K; }
        else { m->layers[l].cvec = dst; m->layers[l].cvec_k = K; }
        m->cvec_n++;
    }
    free(q); free(raw); free(ti);
    unmap_file(&f);
    if (runtime_dyn && m->gpu && !m->ink) {
        const float *lvecs[MAX_LAYERS] = {0};
        int lks[MAX_LAYERS] = {0};
        for (int l = 0; l < NL && l < MAX_LAYERS; l++) {
            lvecs[l] = m->layers[l].cvec;
            lks[l] = m->layers[l].cvec_k;
        }
        if (gpu_cvec_upload(m->gpu, NL, D, lvecs, lks) != 0 ||
            (rm_store(m)->gpu_aux && gpu_cvec_upload(rm_store(m)->gpu_aux, NL, D, lvecs, lks) != 0)) {
            model_cvec_clear(m);
            if (err && err_cap) snprintf(err, err_cap, "failed to upload control vector to Vulkan GPU");
            return -1;
        }
    }
    return 0;
}

int model_cvec_set(Model *m, const char *path, float scale, int mode, int first, int last, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!m) { if (err && err_cap) snprintf(err, err_cap, "no active model"); return -1; }
    if (!path || !*path) { model_cvec_clear(m); return 0; }
    return cvec_load_checked(m, path, scale, mode, first, last, 1, err, err_cap);
}

int model_cvec_set_params(Model *m, float scale, int mode) {
    if (!m) return -1;
    m->cvec_scale = scale;
    m->cvec_mode = (mode == CVEC_ADD) ? CVEC_ADD : CVEC_PROJECT;
    return 0;
}

static void cvec_load(Model *m, const ModelOptions *opt) {
    char err[512] = "";
    if (cvec_load_checked(m, opt->control_vector, opt->cvec_scale, opt->cvec_mode,
                          opt->cvec_first, opt->cvec_last, 0, err, sizeof err) != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "failed to load control vector");
        exit(1);
    }
    if (!m->cvec_n) fprintf(stderr, "warning: the control vector has no directions for layers %d-%d\n",
                            opt->cvec_first, opt->cvec_last);
}
static void cvec_apply(Model *m, const Layer *L, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    float sc = m->cvec_scale;
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++)
            for (int k = 0; k < L->cvec_k; k++) {
                float *x = m->H + (size_t)t * W + (size_t)s * D;
                const float *d = L->cvec + (size_t)k * D;
                if (m->cvec_mode == CVEC_ADD) { for (int j = 0; j < D; j++) x[j] += sc * d[j]; continue; }
                float dot = 0;
                for (int j = 0; j < D; j++) dot += x[j] * d[j];
                dot *= sc;
                for (int j = 0; j < D; j++) x[j] -= dot * d[j];
            }
}
static void hid_capture(Model *m, int l, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn;
    const float *x = m->H + (size_t)(T - 1) * m->W;
    float *o = m->hid_dump + (size_t)l * D;
    for (int j = 0; j < D; j++) { float a = 0; for (int s = 0; s < HC; s++) a += x[(size_t)s * D + j]; o[j] = a / HC; }
}
void model_set_hidden_dump(Model *m, float *buf) { m->hid_dump = buf; }
int model_cvec_layers(const Model *m) { return m->cvec_n; }

/* ------------------------------------------------------------------ forward */
/* Gemma 4: logits = cap * tanh(logits / cap) (words the two-step scoring left out stay -infinity) */
static void softcap_rows(const Model *m, float *x, int n) {
    int V = m->c[C_VOCAB]; float cap = m->softcap;
    for (int r = 0; r < n; r++) {
        float *l = x + (size_t)r * V;
        for (int i = 0; i < V; i++) if (l[i] > -1e30f) l[i] = cap * tanhf(l[i] / cap);
    }
}
/* model_rescore uses independent single-row dots. That is not necessarily
   the native full head's arithmetic: preserve its job-selected matrix,
   aligned four-row kernel (including repack), and real tail rows. */
static void lm_head_grammar(Model *m, const float *x, float *logits, const int *ids, int n) {
    int D = m->c[C_HIDDEN];
    MP_BEGIN;
    if (needs_packed_input(&m->lm_head)) quant_rows(x, 1, D, D, m->qa, m->qad);
    MMJob j = job(&m->lm_head, 1, x, D, m->qa, m->qad, logits, m->c[C_VOCAB]);
    int64_t last_group = -1;
    float group[4];
    for (int i = 0; i < n; ++i) {
        int row = ids[i];
        int64_t base = row & ~3;
        float v;
        if (j.W.rows - base >= 4) {
            if (base != last_group) {
                dot_rows4(&j.W, base, 1, j.xf, j.xf_stride, j.xq, j.xd, D, group);
                last_group = base;
            }
            v = group[row - base];
        } else {
            dot_rows(&j.W0, row, 1, j.xf, j.xf_stride, j.xq, j.xd, D, &v);
        }
        if (m->muse_out_mul > 0.0f && m->muse_out_mul != 1.0f && v > -1e30f) v *= m->muse_out_mul;
        if (m->softcap > 0 && v > -1e30f) v = m->softcap * tanhf(v / m->softcap);
        logits[row] = v;
    }
    if (profile) profile->rescored[profile->phase] += (uint64_t)n;
    MP_END(MP_RESCORE);
}

#define FWD_QUEST_FULL 16  /* private; checked CPU full-target singleton */
/* Optional numerical evidence from published residuals. Only summarize
   the last prompt row or the final decode layer. Never dump model data. */
static void trace_residual(const float *x,int d,int pos,int layer) {
    double square=0,peak=0;
    uint32_t hash=2166136261u;
    for (int i=0;i<d;i++) {
        uint32_t bits;
        memcpy(&bits,x+i,sizeof bits);
        hash=(hash^bits)*16777619u;
        square+=(double)x[i]*x[i];
        if (fabs(x[i])>peak) peak=fabs(x[i]);
    }
    fprintf(stderr,"RESIDUAL_TRACE pos=%d layer=%d fingerprint=%08x rms=%.9g peak=%.9g\n",
            pos,layer,hash,sqrt(square/d),peak);
}

static int forward_chunk(Model *m, const int *tokens, const float *embeds, const uint8_t *is_embed, int T,
                          float *logits, int flags, int has_following, const int *score_ids, int score_n) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    m->slot0 = m->pos;
    for (int t = 0; t < T; t++) {
        int hslot = m->batch_decode ? m->batch_meta[4 * t + 2] : (m->pos + t);
        if (hslot >= 0 && hslot < m->ctx) m->hist[hslot] = tokens[t];
        if (embeds && is_embed && is_embed[t]) memcpy(m->X + (size_t)t * D, embeds + (size_t)t * D, sizeof(float) * D);
        else {
            dequant_row(&m->embed, tokens[t], m->X + (size_t)t * D);
            if (m->embed_rms_norm) {
                float *xr = m->X + (size_t)t * D;
                double ss = 0.0;
                for (int i = 0; i < D; i++) ss += (double)xr[i] * (double)xr[i];
                float inv = (float)(1.0 / sqrt(ss / (double)D + (double)m->eps));
                for (int i = 0; i < D; i++) xr[i] *= inv;
            }
            if (m->embed_scale > 0) for (int i = 0; i < D; i++) m->X[(size_t)t * D + i] *= m->embed_scale;   /* Gemma 4: embeddings times sqrt(hidden) */
        }
        for (int s = 0; s < HC; s++) memcpy(m->H + (size_t)t * W + s * D, m->X + (size_t)t * D, sizeof(float) * D);
        if (m->nemochonk) {
            for (int s = 0; s < m->nc_streams; s++)
                memcpy(m->NC_H + ((size_t)t * m->nc_streams + s) * D, m->X + (size_t)t * D, sizeof(float) * D);
        }
    }
    if (m->gple_dim) gple_prepare(m, tokens, T);
    /* the output head on the GPU: requested before the layers run, done in the same submit as the last one */
    int t0 = (flags & FWD_ALL_LOGITS) ? 0 : T - 1, ghead = logits && !(flags & FWD_HIDDEN) && !m->hid_dump && m->head_gpu && T - t0 <= SPEC_MAX + 1;
    m->picked = m->drew = 0;
    if (ghead) {
        GpuHeadReq r = {0};
        r.mode = (flags & FWD_PICK) ? 2 : 1; r.t0 = t0; r.K = m->pick_K; r.spec = (flags & FWD_SPEC) != 0;
        r.nban = m->pick_nban; memcpy(r.ban, m->pick_ban, sizeof r.ban); r.pen = m->pick_pen;
        r.tok = tokens; r.logits = logits; r.x = m->X; r.pick = m->picks;
        if (flags & FWD_PICK) { r.temp = m->samp_temp; r.topp = m->samp_topp; r.u = m->samp_u; r.draw = m->draws; }
        gpu_head_request(m->gpu, &r);
    }
    m->snap_n = (flags & FWD_SPEC) ? T - 1 : 0;
    if (flags & FWD_SPEC) m->spec_base = m->pos;
    /* gpu_prefill_only: a prefill-sized chunk (not a verify batch) runs the whole stack on the GPU; single-token
       decode and small verify batches run on the CPU. The per-layer state crosses the boundary both ways below. */
    int gpo = gpu_po(m->gpu) && T >= 16 && !(flags & FWD_SPEC);
    if (gpo) { MP_BEGIN; gpu_po_sync(m->gpu, session_graph(m), 0, T); MP_END(MP_GPU_HOST); }  /* CPU rows -> GPU */
    if (gpu_failed(m->gpu)) return -1;
    int gpo_gate = !gpu_po(m->gpu) || gpo;   /* in prefill-only mode the GPU serves prefill-sized chunks only */
    const char *trace_env=getenv("VKLLM_RESIDUAL_TRACE");
    int trace_rows=trace_env && !strcmp(trace_env,"1") && m->HCn==1 && !ghead && logits;
    MP_BEGIN;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (m->loopres && loopres_before(m->loopres,l,m->H,T)) {
            MP_END(MP_LAYERS);
            return -1;
        }
        if (l == m->gpu_first && m->gpu_last > m->gpu_first && gpo_gate) {
            Gpu *aux = rm_store(m)->gpu_aux;
            int mid = aux ? rm_store(m)->gpu_split_mid : m->gpu_first;
            if (m->hid_dump) {
                for (int gl = l; gl < m->gpu_last; gl++) {
                    if (gl == m->c[C_PLE_LAYER]) {
                        int rc = ple_forward(m, T);
                        if (rc) { MP_END(MP_LAYERS); return rc; }
                    }
                    Gpu *tg = (aux && gl < mid) ? aux : m->gpu;
                    { MP_BEGIN; gpu_run_layers(tg, session_graph(m), gl, gl + 1, T, (flags & FWD_SPEC) != 0); MP_END(MP_GPU_HOST); }
                    if (gpu_failed(tg)) { MP_END(MP_LAYERS); return -1; }
                    hid_capture(m, gl, T);
                }
                l = m->gpu_last - 1;
                continue;
            }
            /* Run up to 2 GPU stages: [gpu_first, mid) on gpu_aux, then [mid, gpu_last) on m->gpu. */
            int stages[2][2] = { {l, mid}, {mid, m->gpu_last} };
            Gpu *handles[2] = { aux, m->gpu };
            int ple = m->c[C_PLE_LAYER];
            for (int st = 0; st < 2; st++) {
                int a = stages[st][0], b = stages[st][1];
                Gpu *tg = handles[st];
                if (!tg || b <= a) continue;
                if (ple >= a && ple < b) {
                    if (ple > a) { MP_BEGIN; gpu_run_layers(tg, session_graph(m), a, ple, T, (flags & FWD_SPEC) != 0); MP_END(MP_GPU_HOST); }
                    if (gpu_failed(tg)) { MP_END(MP_LAYERS); return -1; }
                    int rc = ple_forward(m, T);
                    if (rc) { MP_END(MP_LAYERS); return rc; }
                    a = ple;
                }
                { MP_BEGIN; gpu_run_layers(tg, session_graph(m), a, b, T, (flags & FWD_SPEC) != 0); MP_END(MP_GPU_HOST); }
                if (gpu_failed(tg)) { MP_END(MP_LAYERS); return -1; }
            }
            l = m->gpu_last - 1;
            continue;
        }
#ifdef VKLLM_METAL
        if (T==1 && apple_compute_stack_enabled(m->apple) && !profile &&
            !(flags & (FWD_SPEC|FWD_QUEST_FULL)) && !m->snap_n && !m->spec_rows &&
            m->HCn==1 && !m->loopres && !m->df.on && !m->ss_on && !m->lora_active && !m->gelu &&
            !m->hid_dump && !m->moe_stages && !m->skip && !rm_store(m)->dense_imatrix) {
            int count=0;
            int join=apple_compute_chain_enabled(m->apple) && m->qgate==1 && !model_is_gguf(m) &&
                m->kvt==KV_F16 && !m->qssd && !m->qsp && !m->ci_active;
            while (count<(join?128:APPLE_BATCH_MAX) && l+count<m->c[C_LAYERS] &&
                   l+count!=m->c[C_PLE_LAYER] && (delta_dense_block(L+count) ||
                   (join && gated_attention_block(L+count)))) ++count;
            if (count) {
                DeltaDecodeRun run={L,m->H,count,m->slot0,conv_slots(m),D,m->c[C_INTER],
                    m->c[C_LIN_NK],m->c[C_LIN_NV],m->c[C_LIN_DK],m->c[C_LIN_DV],
                    m->c[C_CONV_K],m->c[C_OUT_GATE_SIGMOID],!model_is_gguf(m),m->eps,
                    join?m->c[C_HEADS]:0,m->attn_mul,m->inv_freq};
                AppleFinalPick last={&m->lm_head,m->final_norm,m->X,m->pick_pen,
                                     m->picks[0].id,m->picks[0].v,0};
                int terminal=l+count==m->c[C_LAYERS] && flags==FWD_PICK && logits && !ghead &&
                    !m->mtp.on && !m->ss && !score_n && !m->head_c && !m->pick_nban &&
                    m->pick_K==1 && m->softcap<=0 &&
                    apple_compute_pick_ready(m->apple,&m->lm_head,D,m->c[C_VOCAB]);
                int done=apple_compute_delta(m->apple,&run,terminal?&last:NULL);
                if (last.served) m->picked=m->picks[0].n=1;
                if (done>0) { l+=done-1; continue; }
            }
        }
#endif
        if (l == m->c[C_PLE_LAYER]) {
            int rc=ple_forward(m,T);
            if (rc) { MP_END(MP_LAYERS); return rc; }
        }
        m->cap_slot = m->df.on ? m->df.cap_attn[l] : -1;
        int rc = layer_forward_mode(m,L,T,m->qssd,NULL,flags&FWD_QUEST_FULL ? QVA_FULL : QVA_LEGACY);
        if (rc) { m->cap_slot = -1; MP_END(MP_LAYERS); return rc; }
        if (L->cvec) cvec_apply(m, L, T);
        if (trace_rows && T>1) trace_residual(m->H+(size_t)(T-1)*W,D,m->pos+T-1,l);
        if (m->hid_dump) hid_capture(m, l, T);
        if (m->df.on && m->df.cap_after[l] >= 0) df_capture(m, m->df.cap_after[l], T, m->H);
    }
    if (m->nemochonk && m->gpu_last < m->c[C_LAYERS])
        nc_wide_read(m->NC_H, m->nc_head_read, m->nc_streams, D, T, m->H);
    if (trace_rows && T==1) trace_residual(m->H,D,m->pos,m->c[C_LAYERS]-1);
    m->cap_slot = -1;
    if (m->df.on && m->df.cap_final >= 0) {   /* the final mix/norm is the last capture slot */
        if (m->HCn > 1) {
            hyper_in(m, &m->final_hc, T, m->df.captmp, NULL);
            df_capture(m, m->df.cap_final, T, m->df.captmp);
        } else {
            for (int t = 0; t < T; t++)
                rmsnorm(m->df.feat + (size_t)t * m->df.feat_w + (size_t)m->df.cap_final * D,
                        m->H + (size_t)t * D, m->final_norm, D, m->eps, 1);
        }
    }
    MP_END(MP_LAYERS);
    if (gpo) { MP_BEGIN; gpu_po_sync(m->gpu, session_graph(m), 1, T); MP_END(MP_GPU_HOST); }  /* GPU chunk -> CPU caches */
    if (gpu_failed(m->gpu)) return -1;
    /* hidden states the MTP layer reads: final-normed (Qwen3.5) or the 4 streams (Qwen4) */
    Mtp *P = &m->mtp;
    int drafting = m->ss && ss_runtime(m)->drafting;
    int need_hid = P->on && !drafting;   /* the adapter proposes for the main model, not the MTP layer */
    /* hidrows is (B+1) x W. Reserve row zero only when the previous
       chunk left an MTP row pending; no overlapping copy or extra buffer. */
    int prepend = need_hid && !(flags & FWD_SPEC) && P->have_pend;
    float *hid = prepend ? m->hidrows + P->HW : m->hidrows;
    if (need_hid) {
        if (P->hc) memcpy(hid, m->H, sizeof(float) * (size_t)T * W);
        else for (int t = 0; t < T; t++) rmsnorm(hid + (size_t)t * D, m->H + (size_t)t * D, m->final_norm, D, m->eps, 1);
    }
    if (logits) {
        int n = T - t0, served = ghead ? gpu_head_served(m->gpu) : 0;
        if (ghead && !served) { GpuHeadReq r0 = {0}; gpu_head_request(m->gpu, &r0); }
        if (served) {   /* m->X has the final-normed rows; logits (mode 1) or m->picks (mode 2) the result */
            if (served == 1 && m->softcap > 0) softcap_rows(m, logits, n);
            m->drew = served == 2 && (flags & FWD_PICK) && m->samp_temp != 0;
            m->picked = served == 2 && !m->drew;
        } else if (!m->picked) {
            if (need_hid && !P->hc) memcpy(m->X, hid + (size_t)t0 * D, sizeof(float) * (size_t)n * D);
            else final_mix(m, t0, n);
            if (flags & FWD_HIDDEN) memcpy(logits, m->X, sizeof(float) * (size_t)n * D);
            else if (score_n) {
                MP_BEGIN; lm_head_grammar(m, m->X, logits, score_ids, score_n); MP_END(MP_TARGET_HEAD);
            } else {
                MP_BEGIN;
#ifdef VKLLM_METAL
                if (flags==FWD_PICK && T==1 && n==1 && !drafting && !m->head_c && !m->pick_nban &&
                    m->pick_K==1 && m->softcap<=0 && apple_compute_pick_ready(m->apple,&m->lm_head,D,m->c[C_VOCAB])) {
                    quant_rows(m->X,1,D,D,m->qa,m->qad);
                    m->picked=apple_compute_pick(m->apple,&m->lm_head,m->qa,m->qad,m->pick_pen,
                                                 m->picks[0].id,m->picks[0].v);
                    m->picks[0].n=m->picked;
                }
#endif
                if (!m->picked) head_scores(m, m->X, n, logits, drafting ? m->head_capacity : m->head_c);
                MP_END(MP_TARGET_HEAD);
                if (!m->picked && m->muse_out_mul > 0.0f && m->muse_out_mul != 1.0f) {
                    int Vm = m->c[C_VOCAB];
                    for (int ri = 0; ri < n; ri++) {
                        float *lr = logits + (size_t)ri * Vm;
                        for (int vi = 0; vi < Vm; vi++) if (lr[vi] > -1e30f) lr[vi] *= m->muse_out_mul;
                    }
                }
                if (m->softcap > 0) softcap_rows(m, logits, n);
            }
        }
        if (!drafting) {   /* retain the committed rows for model_rescore/model_row_logits */
            m->nlastx = n < SPEC_MAX + 1 ? n : SPEC_MAX + 1;
            memcpy(m->lastx, m->X, sizeof(float) * (size_t)m->nlastx * D);
        }
    }
    if (m->df.on) {
        if (flags & FWD_SPEC) m->df.feat_n = T;   /* kept until model_dflash_accept */
        else if (m->df_gpu) { gpu_df_run(m->gpu, session_graph(m), m->df.pos, m->pos, T, 0, 0, 0, NULL, NULL); if (gpu_failed(m->gpu)) return -1; m->df.pos += T; }
        else df_commit(m, m->pos, T);
    }
    if (!m->batch_decode) m->pos += T;
    if (!need_hid) return 0;
    if (flags & FWD_SPEC) { memcpy(P->spec_hid, m->hidrows, sizeof(float) * (size_t)T * P->HW); return 0; }
    /* run the MTP layer on every row whose next token is already known; the last row waits */
    int HW = P->HW, s0 = m->pos - T - prepend, R = T - !has_following + prepend;
    if (prepend) memcpy(m->hidrows, P->pend, sizeof(float) * HW);
    P->have_pend = !has_following;
    if (P->have_pend) memcpy(P->pend, hid + (size_t)(T - 1) * HW, sizeof(float) * HW);
    /* Borrow the validated contiguous input: a pending row consumes tokens[0],
       otherwise row zero consumes tokens[1]. Only non-final chunks read tokens[T].
       mtp_rows completes before this call returns, including any nested MoE run. */
    if (R > 0) { mtp_rows(m, m->hidrows, tokens + !prepend, s0, R, 0); P->pos = s0 + R; }
    return 0;
}

/* Included production backend still uses the two legacy timing labels. */
#define PROF_START MP_BEGIN
#define PROF_END(i) MP_END((i) == 0 ? MP_LAYERS : MP_TARGET_HEAD)
#include "model_inkling2.inc"
#undef PROF_END
#undef PROF_START

static int prefill_chunk_cap(const Model *m, int rem) {
    int T = rem < m->B ? rem : m->B;
    if (m->kvt == KV_BIPHASIC) {
        /* Keep each prefill wave strictly inside half the circular FP16 live frontier
           so qkprep.comp never wraps and overwrites in-flight rows of the same chunk,
           and cap PL_ATTN + HAD64 per-submit work on deep full-attention Vulkan models
           well below Windows WDDM TDR timeouts. */
        int ring_cap = m->kv_frontier > 16 ? (m->kv_frontier - 4) / 2 : 128;
        if (ring_cap < 32) ring_cap = 32;
        if (T > ring_cap) T = ring_cap;
        if (m->gpu_last > m->gpu_first) {
            int n_full = 0;
            for (int l = m->gpu_first; l < m->gpu_last; ++l) n_full += m->layers[l].full;
            if (n_full >= 24) {
                if (m->pos >= 16384 && T > 64) T = 64;
                else if (m->pos >= 8192 && T > 128) T = 128;
                else if (T > 256) T = 256;
            } else if (m->pos >= 16384 && T > 256) {
                T = 256;
            }
        }
    }
    return T;
}
static int forward_mm_body(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                           const int *pos3, float *logits, int flags, ModelStopFn stop, void *user,
                           const int *score_ids, int score_n) {
    if (m->ss && ss_runtime(m)->broken) return -5;
    if (gpu_failed(m->gpu)) return -1;
    if (n <= 0) return 0;
    if (m->spec_rows) return -3;   /* accept the outstanding verification (or abandon via reset/restore) */
    if (m->loopres && (((flags & FWD_SPEC) && m->verify_cap <= 0) || embeds || is_embed || pos3)) return -4;
    if (m->ci_active && (embeds || is_embed || pos3)) model_copy_index_end(m);
    /* Persisted history knows token IDs, not embedding provenance. A mixed
       append inside an active scope is untrusted even at equal token IDs. */
    if ((flags & FWD_SPEC) && (n > m->B || n - 1 > m->verify_cap)) return -3;
    if (m->ink && embeds) return -4;   /* no pictures */
    /* With compressed image coordinates the RoPE-based lower bound can
       reach behind the oldest physical row. Refuse before appending. */
    if (m->df.ring_layers && (embeds || is_embed || pos3)) {
        fputs("DFLASH_RING requires ordinary text positions; unset VKLLM_DFLASH_RING for multimodal input\n",stderr);
        return -4;
    }
    if (n > m->ctx - m->pos) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= m->c[C_VOCAB]) return -2;
    if (stop && stop(user)) goto cancelled;
    if (profile) ++profile->forward_calls[profile_forward_phase(m, flags)];
    /* Keep ordinary prompt bookkeeping (including embedded-row exclusions).
       Verification inputs are proposals until accept chooses the consumed prefix.
       Copy only the small mask; validated IDs are already retained in hist. */
    if (flags & FWD_SPEC) {
        m->spec_rows = n;
        if (is_embed) memcpy(m->spec_embed, is_embed, (size_t)n);
        else memset(m->spec_embed, 0, (size_t)n);
    } else draft_note(m, m->pos, tokens, is_embed, n);
    /* RoPE positions of the new slots; text continues after the largest position so far */
    int tp = m->pos ? m->nrp[m->pos - 1] : 0;
    for (int i = 0; i < n; i++) {
        int *p3 = m->rp + 3 * (m->pos + i);
        if (pos3) memcpy(p3, pos3 + 3 * i, sizeof(int) * 3);
        else p3[0] = p3[1] = p3[2] = tp;
        for (int d = 0; d < 3; d++) if (p3[d] + 1 > tp) tp = p3[d] + 1;
        m->nrp[m->pos + i] = tp;
    }
    int prev_bms = m->batch_max_slot;
    if (!m->batch_decode) m->batch_max_slot = m->pos + n <= m->ctx ? m->pos + n : m->ctx;
    for (int i = 0; i < n;) {
        if (stop && stop(user)) { m->batch_max_slot = prev_bms; goto cancelled; }
        int T = prefill_chunk_cap(m, n - i);
        int last = i + T == n;
        float *lg = NULL;
        if (logits && (flags & FWD_ALL_LOGITS)) lg = logits + (size_t)i * m->c[C_VOCAB];
        else if (logits && last) lg = logits;
        /* Model calls (and chunks) are serialized; no worker holds a cache
           slot here. The pressure sampler itself rate-limits OS observations. */
        if (m->weight_io) weight_io_boundary(m);
        model_profile_forward(m, flags, T, 0);
        if (m->ink) {
            ink_forward(m, tokens + i, T, lg, flags);
            if (gpu_failed(m->gpu)) { m->batch_max_slot = prev_bms; model_reset(m); return -1; }
        }
        else {
            if (m->weight_io) { m->weight_stop=stop;m->weight_stop_user=user; }
            int rc = forward_chunk(m, tokens + i, embeds ? embeds + (size_t)i * m->c[C_HIDDEN] : NULL,
                                   is_embed ? is_embed + i : NULL, T, lg, flags, !last, score_ids, score_n);
            if (m->weight_io) { m->weight_stop=NULL;m->weight_stop_user=NULL; }
            if (rc) {
                /* Earlier layers and prompt batches already changed state. Reset
                   everything; old logit/hidden results must not be consumed. */
                m->batch_max_slot = prev_bms;
                if (m->gpu) { GpuHeadReq disabled={0};gpu_head_request(m->gpu,&disabled); }
                m->cap_slot=-1;
                model_reset(m);
                m->nlastx = m->picked = m->drew = 0;
                return rc;
            }
        }
        model_profile_forward(m, flags, T, 1);
        i += T;
    }
    m->batch_max_slot = prev_bms;
    if (stop && stop(user)) goto cancelled;
    return 0;
cancelled:
    model_reset(m);   /* includes full-input draft_note, pending rows and recurrent state */
    return MODEL_PREFILL_CANCELLED;
}
static int forward_mm_impl(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                           const int *pos3, float *logits, int flags, ModelStopFn stop, void *user,
                           const int *score_ids, int score_n) {
    pool_active_begin();
    int rc = forward_mm_body(m, tokens, n, embeds, is_embed, pos3, logits, flags, stop, user, score_ids, score_n);
    pool_active_end();
    return rc;
}
int model_forward_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                     const int *pos3, float *logits, int flags) {
    return forward_mm_impl(m, tokens, n, embeds, is_embed, pos3, logits, flags, NULL, NULL, NULL, 0);
}
int model_prefill_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                     const int *pos3, float *logits, ModelStopFn stop, void *user) {
    return forward_mm_impl(m, tokens, n, embeds, is_embed, pos3, logits, 0, stop, user, NULL, 0);
}
/* Quest-Verify uses the already allocated F16 CPU target cache (no SSD,
   remapping, shared KV layers or recurrence). No proposal touches that cache.
   The session is private to one exclusive fresh CLI generation. */
static int qv_lineage(const Model *m, const QuestVerify *q) {
    return q && q->model==m && !q->running && q->pos==m->pos &&
           q->epoch==rm_view(m)->generation && q->rewind_epoch==rm_view(m)->quest_rewind_epoch &&
           !m->spec_rows && !m->qsp && !m->qssd;
}
static int qv_add(size_t *total, size_t n, size_t each) {
    if (each && n>(QV_CAP-*total)/each) return 0;
    *total+=n*each;
    return 1;
}
QuestVerify *model_quest_begin(Model *m, int pages, int recent, int max_append, const char **reason) {
    double start=now_sec();
    int nl=m->c[C_LAYERS], nkv=m->c[C_KV_HEADS], hd=m->c[C_HEAD_DIM], nh=m->c[C_HEADS];
    int v=m->c[C_VOCAB], d=m->c[C_HIDDEN];
    *reason="requires-plain-llama-cpu-f16";
    if (m->c[C_FAMILY]!=FAMILY_LLAMA || model_is_gguf(m) || model_is_dense_pilot(m) || m->gemma || m->ink ||
        m->HCn!=1 || m->W!=d || m->c[C_EXPERTS] || m->qgate || m->gple_dim || m->gelu ||
        m->softcap!=0 || m->embed_scale!=0 || m->c[C_PLE_LAYER]>=0 || m->c[C_IDX_HEADS] || m->c[C_WINDOW] ||
        m->c[C_MROPE_H] || m->c[C_MROPE_W] || m->c[C_MROPE_T] || m->gpu || m->head_gpu ||
        m->kvt!=KV_F16 || m->qsp || m->qssd || m->skip || m->ci_active ||
        m->mtp.on || m->df.present || m->ss || m->ss_on || m->cvec_buf || m->weight_io ||
        m->words_pilot || m->head_c || m->spec_rows || m->hid_dump || m->mtp_dump || m->df_dump ||
        rm_view(m)->dense_imatrix || rm_view(m)->quest_rewind_epoch==UINT64_MAX ||
        m->B<2 || m->ctx<1 || m->ctx>QV_MAX_CTX ||
        m->pos<1 || m->pos>=m->ctx || nl<1 || nl>MAX_LAYERS ||
        nh<1 || nh>256 || nkv<1 || nkv>nh || nh%nkv || hd<1 || hd>1024 ||
        d<32 || d%32 || (nh*hd)%32 || v<1 || v>1048576 || !m->rp || !m->nrp)
        return NULL;
    size_t cell=(size_t)hd*sizeof(uint16_t), channels=(size_t)nkv*hd, stride=channels*sizeof(uint16_t);
    for (int l=0;l<nl;++l) {
        const Layer *L=&m->layers[l];
        if (!L->full || L->idx!=l || L->window || L->has_idx || L->kv_src>=0 || L->gpu ||
            L->qpb || L->conv_ring || L->S || L->cvec || L->ple_gate.data || L->moe ||
            L->rp!=m->rp || !L->kc || !L->vc || !L->v.data || L->hd!=hd || L->nkv!=nkv ||
            L->kv_row!=(int)cell || L->inter<32 || L->inter%32)
            return NULL;
    }
    *reason="requires-fresh-text-positions";
    for (int i=0;i<m->pos;++i) {
        const int *rp=m->rp+3*i;
        if (rp[0]!=i || rp[1]!=i || rp[2]!=i || m->nrp[i]!=i+1) return NULL;
    }
    *reason="no-prunable-pages-within-turn-budget";
    if (pages<1 || pages>MODEL_QUEST_MAX_PAGES || recent<1 || recent>MODEL_QUEST_MAX_RECENT || max_append<3) return NULL;
    int limit=max_append<m->ctx-m->pos ? m->pos+max_append : m->ctx;
    int npage=(limit-2)/KV_PAGE_TOKENS-recent-KV_PAGE_SINK;
    if (npage<=pages) return NULL;
    *reason="private-fork-cap-or-allocation";
    size_t ntail=(size_t)nl*4u, nenv=(size_t)nl*(unsigned)npage, bytes=sizeof(QuestVerify);
    if (!qv_add(&bytes,ntail,stride) || !qv_add(&bytes,nenv,2u*stride) ||
        !qv_add(&bytes,(size_t)npage,sizeof(QVRank)) || !qv_add(&bytes,(size_t)v,2u*sizeof(float))) return NULL;
    QuestVerify *q=calloc(1,sizeof *q);
    if (!q) return NULL;
    q->tail=malloc(ntail*stride);
    q->envelopes=malloc(nenv*2u*stride);
    q->rank=malloc((size_t)npage*sizeof *q->rank);
    q->scores=malloc((size_t)v*2u*sizeof *q->scores);
    if (!q->tail || !q->envelopes || !q->rank || !q->scores) { model_quest_end(q,NULL);return NULL; }
    q->model=m;q->epoch=rm_view(m)->generation;q->rewind_epoch=rm_view(m)->quest_rewind_epoch;q->pos=m->pos;
    q->stride=stride;q->channels=channels;
    q->nlayer=nl;q->npage=npage;q->pages=pages;q->recent=recent;q->limit=limit;
    q->draft=-1;
    for (int l=0;l<nl;++l) q->written[l]=KV_PAGE_SINK;
    q->statistics.private_bytes=bytes;
    q->statistics.prepare_s=now_sec()-start;
    *reason=NULL;
    return q;
}
static int qv_run(Model *m, QuestVerify *q, const int *tokens, int phase, ModelStopFn stop, void *user) {
    int t=phase==QVA_VERIFY ? 2 : 1, d=m->c[C_HIDDEN], v=m->c[C_VOCAB];
    if (!qv_lineage(m,q) || t>q->limit-q->pos || q->pending) return -1;
    for (int r=0;r<t;++r) if (tokens[r]<0 || tokens[r]>=v) return -1;
    int slot=m->slot0, tp=m->nrp[q->pos-1], rc=0;
    if (tp!=q->pos) return -1;
    q->running=1;q->stop=stop;q->stop_user=user;
    m->slot0=q->pos;
    /* Shared projection scratch is serial and has no published token state;
       the current hidden/score view belongs to ordinary decode until commit. */
    ModelProfile *old=profile;
    if (phase==QVA_PROPOSE) profile=NULL;  /* do not merge draft into target counters */
    else if (profile) {
        ++profile->forward_calls[MP_VERIFY];
        model_profile_forward(m,FWD_SPEC,t,0);
    }
    if (stop && stop(user)) { rc=MODEL_PREFILL_CANCELLED; goto done; }
    for (int r=0;r<t;++r) {
        q->p3[r][0]=q->p3[r][1]=q->p3[r][2]=tp+r;
        dequant_row(&m->embed,tokens[r],m->H+(size_t)r*d);
    }
    for (int l=0;l<q->nlayer;++l) {
        if (stop && stop(user)) { rc=MODEL_PREFILL_CANCELLED; goto done; }
        rc=layer_forward_mode(m,&m->layers[l],t,0,q,phase);
        if (rc) goto done;
    }
    if (stop && stop(user)) { rc=MODEL_PREFILL_CANCELLED; goto done; }
    final_mix(m,0,t);
    lm_head_mode(m,m->X,t,q->scores,phase==QVA_VERIFY);
    if (stop && stop(user)) rc=MODEL_PREFILL_CANCELLED;
    if (!rc && phase==QVA_VERIFY && profile) model_profile_forward(m,FWD_SPEC,t,1);
done:
    profile=old;
    m->slot0=slot;
    q->running=0;q->stop=NULL;q->stop_user=NULL;
    return rc;
}
int model_quest_propose(Model *m, QuestVerify *q, int known, int *guess, ModelStopFn stop, void *user) {
    if (!guess || !qv_lineage(m,q) || q->pending) return -1;
    *guess=-1;q->draft=-1;
    if (q->invalid || q->limit-q->pos<2 || q->pos/KV_PAGE_TOKENS-q->recent-KV_PAGE_SINK<=q->pages) {
        ++q->statistics.skipped;
        return 0;
    }
    ++q->statistics.attempts;
    double t=now_sec();
    int rc=qv_run(m,q,&known,QVA_PROPOSE,stop,user);
    if (!rc) {
        int best=-1;
        for (int i=0;i<m->c[C_VOCAB];++i)
            if (isfinite(q->scores[i]) && (best<0 || q->scores[i]>q->scores[best])) best=i;
        if (best>=0) {
            q->seq[0]=known;q->draft=best;*guess=best;++q->statistics.proposed;
        } else rc=QV_SKIP;
    }
    q->statistics.propose_s+=now_sec()-t;
    if (rc==QV_SKIP) { q->invalid=1;++q->statistics.skipped;return 0; }
    return rc ? rc : 1;
}
int model_quest_verify(Model *m, QuestVerify *q, int known, int guess, float **scores, ModelStopFn stop, void *user) {
    if (!scores || !qv_lineage(m,q) || q->pending || known!=q->seq[0] || guess<0 || guess!=q->draft) return -1;
    *scores=NULL;
    q->seq[1]=guess;q->draft=-1;
    double t=now_sec();
    ModelProfile *p=profile;
    int old_phase=p ? p->phase : 0;
    if (p) p->phase=MP_VERIFY;
    int rc=qv_run(m,q,q->seq,QVA_VERIFY,stop,user);
    double elapsed=now_sec()-t;
    if (p) { model_profile_timing(p,MP_VERIFY_CALL,elapsed);p->phase=old_phase; }
    q->statistics.verify_s+=elapsed;
    if (rc) { ++q->statistics.failed_verify;return rc<0 ? rc : -1; }
    q->pending=2;
    ++q->statistics.verified;
    *scores=q->scores;
    return 1;
}
int model_quest_commit(Model *m, QuestVerify *q, int keep) {
    if (!qv_lineage(m,q) || q->pending!=2 || keep<1 || keep>2 || q->pos>q->limit-keep ||
        m->nrp[q->pos-1]!=q->pos) return -1;
    int d=m->c[C_HIDDEN];
    double t=now_sec();
    /* Preconditions above and fixed native geometry at admission make this a
       non-fallible commit. A rejected/abandoned private tail is not rolled back
       in live memory: its bytes never became visible there. */
    size_t size=(size_t)keep*q->stride, off=(size_t)q->pos*q->stride;
    for (int l=0;l<q->nlayer;++l) {
        memcpy(m->layers[l].kc+off,qv_tail(q,l,0),size);
        memcpy(m->layers[l].vc+off,qv_tail(q,l,1),size);
    }
    for (int i=0;i<keep;++i) {
        int slot=q->pos+i;
        draft_note(m,slot,q->seq+i,NULL,1);
        m->hist[slot]=q->seq[i];
        memcpy(m->rp+3u*(unsigned)slot,q->p3[i],sizeof q->p3[i]);
        m->nrp[slot]=q->p3[i][0]+1;
    }
    memcpy(m->lastx,m->X+(size_t)(keep-1)*d,(size_t)d*sizeof(float));
    m->nlastx=1;m->picked=m->drew=m->snap_n=0;
    m->slot0=q->pos+keep-1;
    q->pos+=keep;m->pos=q->pos;q->pending=0;
    q->statistics.copy_bytes+=2u*(size_t)q->nlayer*size;
    if (keep==2) ++q->statistics.accepted;
    else { ++q->statistics.rejected;++q->statistics.dropped; }
    double elapsed=now_sec()-t;
    q->statistics.commit_s+=elapsed;
    if (profile) {
        int phase=profile->phase;
        profile->phase=MP_VERIFY;
        ++profile->width_commits[1];profile->width_accepted[1]+=(unsigned)(keep-1);
        model_profile_timing(profile,MP_COMMIT,elapsed);
        profile->phase=phase;
    }
    return 0;
}
int model_quest_abandon(Model *m, QuestVerify *q) {
    if (!qv_lineage(m,q) || q->pending!=2) return -1;
    q->statistics.dropped+=(unsigned)q->pending;++q->statistics.abandoned;
    q->pending=0;q->invalid=1;  /* do not retry the private runner for this turn */
    return 0;
}
int model_quest_full_one(Model *m, QuestVerify *q, int tok, float *logits) {
    if (!qv_lineage(m,q) || q->pending || q->pos>=q->limit) return -1;
    q->draft=-1;
    double t=now_sec();
    int rc=forward_mm_impl(m,&tok,1,NULL,NULL,NULL,logits,FWD_QUEST_FULL,NULL,NULL,NULL,0);
    q->statistics.fallback_s+=now_sec()-t;
    if (!rc) q->pos=m->pos;
    return rc;
}
void model_quest_end(QuestVerify *q, QuestVerifyStats *stats) {
    if (!q) return;
    double t=stats ? now_sec() : 0.0;
    if (stats) { *stats=q->statistics;stats->dropped+=(unsigned)q->pending; }
    free(q->scores);free(q->rank);free(q->envelopes);free(q->tail);free(q);
    if (stats) stats->release_s=now_sec()-t;
}

int model_gpu_head(const Model *m) { return m->head_gpu; }
void model_pick_config(Model *m, int K, float pen, const int *ban, int nban) {
    m->pick_K = K <= 0 ? 0 : (K > PICK_MAX ? PICK_MAX : K);
    m->pick_pen = pen;
    m->pick_nban = nban < 0 ? 0 : nban > 4 ? 4 : nban;
    for (int i = 0; i < 4; i++) m->pick_ban[i] = i < m->pick_nban ? ban[i] : -1;
}
#ifdef VKLLM_METAL
int model_apple_greedy(Model *m,float pen) {
    if (m->head_c || m->softcap>0 || !apple_compute_pick_ready(m->apple,&m->lm_head,m->c[C_HIDDEN],m->c[C_VOCAB])) return 0;
    model_pick_config(m,1,pen,NULL,0);
    model_sample_config(m,0,1,NULL,0);
    return 1;
}
#endif
void model_pick_seen(Model *m, int id) {
    if (m->head_gpu) gpu_head_seen(m->gpu, id);
#ifdef VKLLM_METAL
    apple_compute_seen(m->apple,id,m->c[C_VOCAB]);
#endif
}
const Pick *model_picks(const Model *m) { return m->picked ? m->picks : NULL; }
void model_sample_config(Model *m, float temp, float top_p, const float *u, int n) {
    m->samp_temp = temp; m->samp_topp = top_p;
    if (n > SPEC_MAX + 1) n = SPEC_MAX + 1;
    for (int i = 0; i < n; i++) m->samp_u[i] = u ? u[i] : 0.0f;
}
const int *model_draws(const Model *m) { return m->drew ? m->draws : NULL; }
int model_target_shortlist(Model *m, int enable) {
    int prev = m->head_c != 0;
    m->head_c = enable ? m->head_capacity : 0;
    return prev;
}

void model_row_logits(Model *m, int row, float *logits) {
    if (row < 0 || row >= m->nlastx) return;
    lm_head(m, m->lastx + (size_t)row * m->c[C_HIDDEN], 1, logits);  /* CPU fallback must never return another shortlist */
    if (m->ink && m->ink->softcap > 0) {
        float cap = m->ink->softcap;
        for (int i = 0; i < m->c[C_VOCAB]; ++i)
            if (isfinite(logits[i])) logits[i] = cap * tanhf(logits[i] / cap);
    } else if (m->softcap > 0) softcap_rows(m, logits, 1);
}
int model_rope_next(const Model *m) { return m->pos ? m->nrp[m->pos - 1] : 0; }
int model_forward(Model *m, const int *tokens, int n, float *logits, int flags) {
    if ((flags & FWD_SPEC) && n > SPEC_MAX + 1) return -3;
    return model_forward_mm(m, tokens, n, NULL, NULL, NULL, logits, flags);
}

int model_grammar_head_available(const Model *m) {
    int family = m->c[C_FAMILY];
    return (family == FAMILY_QWEN35 || family == FAMILY_QWEN4) &&
           !m->ink && !m->gpu && !m->head_gpu && !m->head_c &&
           m->lm_head.data && m->lm_head.rows == m->c[C_VOCAB];
}
int model_forward_grammar(Model *m, int token, float *logits, const int *ids, int n, int *used) {
    *used = 0;
    if (logits && ids && n > 0 && n <= MODEL_GRAMMAR_HEAD_MAX && model_grammar_head_available(m)) {
        int i = 0, prev = -1;
        for (; i < n; ++i) {
            if (ids[i] <= prev || ids[i] >= m->c[C_VOCAB]) break;
            prev = ids[i];
        }
        if (i == n) {
            int rc = forward_mm_impl(m, &token, 1, NULL, NULL, NULL, logits, 0, NULL, NULL, ids, n);
            if (!rc) *used = 1;
            return rc;
        }
    }
    return model_forward(m, &token, 1, logits, 0);
}

void model_reset(Model *m) {
    ModelStorage *observation=rm_store(m);
    observation->generation=rm_add(observation->generation,1,&observation->overflow);
    model_copy_index_end(m);
    model_auto_copy_reset(m);
    model_draft_words_end(m);
    if (m->ss) { ss_runtime(m)->broken = ss_runtime(m)->drafting = ss_runtime(m)->verifying = 0; m->ss_on = 0; }
    m->pos = 0; m->snap_n = m->spec_rows = 0;
    memset(m->draft_mark, 0, sizeof m->draft_mark);
    int CD = m->nemochonk ? (m->c[C_LIN_NK] * (m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DV]))
                          : (2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV]);
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (L->full || L->gpu) continue;
        memset(L->conv_ring, 0, sizeof(float) * conv_slots(m) * (L->short_conv?m->c[C_HIDDEN]:CD));
        if (L->S) memset(L->S, 0, sizeof(float) * m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV]);
    }
    if (m->ple.ring) memset(m->ple.ring, 0, sizeof(float) * m->ple.nslot * m->W);
    if (m->qsp > 0 || m->qssd) {   /* Task 4.6.1: the new conversation starts with empty pages */
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            Layer *L = &m->layers[l];
            if (L->qpb) { memset(L->pfill, 0, (size_t)m->qnbl); memset(L->res, 0, (size_t)m->qnbl); }
        }
        memset(observation->qcache_age, 0, sizeof observation->qcache_age);
        memset(observation->qcache_hi, 0, sizeof observation->qcache_hi);
        memset(observation->qcache_n, 0, sizeof observation->qcache_n);
        if (m->qssd) kv_file_reset(&m->kfile);
    }
    m->mtp.pos = 0; m->mtp.have_pend = 0;
    m->df.pos = 0; m->copy_last = m->copy_full = 0; m->copy_cap = m->copy_max;
    memset(m->last_cpu_ex_n, 0, sizeof m->last_cpu_ex_n);
    if (m->dseen) { memset(m->dseen, 0, (size_t)m->c[C_VOCAB] / 8 + 1); m->ndx = m->dn_tot = m->dn_new = 0; }
    if (m->ink) ink_reset(m);
    if (m->gpu) gpu_reset(m->gpu);
    if (rm_store(m)->gpu_aux) gpu_reset(rm_store(m)->gpu_aux);
}

/* ------------------------------------------------------------------ JEV decisions */
int model_jev_available(const Model *m) { return m->jev_n > 0; }
int model_jev_nslots(const Model *m) { return m->jev_n; }
int model_jev_slots(Model *m, const int *tokens, int n, float *slots, float *hidden) {
    if (m->jev_n <= 0) return -10;
    int D = m->c[C_HIDDEN];
    float *h = hidden ? hidden : (float *)malloc(sizeof(float) * D);
    model_reset(m);
    int bad = model_forward(m, tokens, n, h, FWD_HIDDEN);
    if (!bad)
        for (int i = 0; i < m->jev_n; i++) {
            const float *w = m->jev_W + (size_t)i * D;
            double a = m->jev_b[i];
            for (int j = 0; j < D; j++) a += (double)w[j] * h[j];
            slots[i] = (float)a;
        }
    if (!hidden) free(h);
    return bad;
}
int model_jev_probs(const Model *m, int kind, int nopt, const float *slots, float *probs) {
    if (m->jev_n <= 0 || kind < 0 || kind >= JEV_KINDS) return -1;
    int s = (int)m->jev_rg[2 * kind], width = (int)m->jev_rg[2 * kind + 1] - s;
    if (nopt < 2 || nopt > width || (kind == JEV_NOUL && nopt != 2) || (kind == JEV_SCORE && nopt != width)) return -2;
    float T = m->jev_T[kind] > 0 ? m->jev_T[kind] : 1.0f, mx = -INFINITY;
    for (int i = 0; i < nopt; i++) {
        float z = slots[s + i];
        if (m->jev_cap > 0) z = m->jev_cap * tanhf(z / m->jev_cap);
        probs[i] = z / T;
        if (probs[i] > mx) mx = probs[i];
    }
    double sum = 0;
    for (int i = 0; i < nopt; i++) { probs[i] = expf(probs[i] - mx); sum += probs[i]; }
    for (int i = 0; i < nopt; i++) probs[i] = (float)(probs[i] / sum);
    return 0;
}

void model_rescore(Model *m, int row, const int *ids, int n, float *logits_row) {
    int D = m->c[C_HIDDEN];
    if (row < 0 || row >= m->nlastx || n <= 0) return;
    const float *x = m->lastx + (size_t)row * D;
    quant_rows(x, 1, D, D, m->qa, m->qad);
    for (int i = 0; i < n; i++) {
        float r;
        dot_rows(&m->lm_head, ids[i], 1, x, D, m->qa, m->qad, D, &r);
        if (m->muse_out_mul > 0.0f && m->muse_out_mul != 1.0f) r *= m->muse_out_mul;
        logits_row[ids[i]] = m->softcap > 0 ? m->softcap * tanhf(r / m->softcap) : r;
    }
}

/* ------------------------------------------------------------------ saved state */
/* The file holds a header with the model's sizes, then every buffer that makes up the
   conversation so far. Writing and reading go through the same function. */
/* a file, or a growing / replayed memory block (snapshots) */
typedef struct { size_t refs, n; uint8_t data[]; } SnapPage;
typedef struct {
    SnapPool *pool;
    SnapPage **v, *const *parent;
    size_t streams, blocks, parent_blocks, stream, prefix, left, logical;
    int *limited; /* optional indication for post-success budget eviction only */
} SnapPagesIO;
typedef struct { FILE *f; uint8_t *buf; size_t n, cap, rd; SnapPagesIO *pages; int count; } SIO;
static int sio_rw(SIO *s, void *p, size_t nb, int wr) {
    if (!nb) return 0;
    if (s->f) return (wr ? fwrite(p, 1, nb, s->f) : fread(p, 1, nb, s->f)) == nb ? 0 : -1;
    if (wr) {
        if (nb > SIZE_MAX - s->n) return -1;
        size_t need = s->n + nb;
        if (s->count) { s->n = need; return 0; }
        if (need > s->cap) {
            if (s->pages) return -1; /* scoped capture was pre-sized once, no realloc overlap */
            size_t c = need;
            if (need <= SIZE_MAX - 65536 - need / 2) c += need / 2 + 65536;
            uint8_t *b = (uint8_t *)realloc(s->buf, c);
            if (!b) return -1;
            s->buf = b; s->cap = c;
        }
        memcpy(s->buf + s->n, p, nb); s->n += nb;
        return 0;
    }
    if (s->rd > s->n || nb > s->n - s->rd) return -1;
    memcpy(p, s->buf + s->rd, nb); s->rd += nb;
    return 0;
}
/* CPU KV slots are [absolute token][head][row bytes]. Streams never cross
   layer or K/V boundaries. Equal complete pages can share one immutable
   allocation; the partial and differing tails always get their own. */
static int sio_cpu_kv(SIO *s, uint8_t *data, int pos, size_t row, int wr) {
    SnapPagesIO *p = s->pages;
    if (pos < 0 || (row && (size_t)pos > SIZE_MAX / row)) return -1;
    if (!p || !p->blocks) return sio_rw(s, data, row * (size_t)pos, wr);
    if (s->count) return 0;
    if (!row || p->stream >= p->streams) return -1;
    size_t stream = p->stream++, off = stream * p->blocks;
    for (size_t b = 0, t = 0; t < (size_t)pos; ++b, t += KV_PAGE_TOKENS) {
        size_t rows = (size_t)pos - t;
        if (rows > KV_PAGE_TOKENS) rows = KV_PAGE_TOKENS;
        size_t nb = rows * row;
        if (!wr) {
            const SnapPage *q = p->v[off + b];
            if (!q || q->n != nb) return -1;
            memcpy(data + t * row, q->data, nb); /* live is always private */
        } else {
            SnapPage *q = NULL;
            if (p->parent && b < p->parent_blocks && rows == KV_PAGE_TOKENS &&
                t + rows <= p->prefix) {
                SnapPage *a = p->parent[stream * p->parent_blocks + b];
                if (a && a->refs < SIZE_MAX && a->n == nb &&
                    !memcmp(a->data, data + t * row, nb)) { q = a; ++q->refs; }
            }
            if (!q) {
                if (nb > SIZE_MAX - sizeof *q || sizeof *q + nb > p->left) {
                    if (p->limited) *p->limited = 1;
                    return -1;
                }
                q = (SnapPage *)malloc(sizeof *q + nb);
                if (!q) return -1;
                q->refs = 1; q->n = nb;
                memcpy(q->data, data + t * row, nb);
                p->left -= sizeof *q + nb;
                p->pool->bytes += sizeof *q + nb; p->pool->payload += nb;
            }
            p->pool->referenced += nb;
            p->v[off + b] = q;
        }
        p->logical += nb;
    }
    return 0;
}
static int sio_gpu(void *ud, void *p, size_t nb, int wr) { return sio_rw((SIO *)ud, p, nb, wr); }
typedef struct {
    char magic[8];
    int32_t version, layers, vocab, hidden, width, nv, dk, dv, nkv, hd, conv_k, idx_dim, idx_ratio, ple_slots;
    int32_t mtp, df_on, kvt;
    uint64_t key;
    int32_t pos, mtp_pos, have_pend, ndx, dn_tot, dn_new, df_pos;
} StateHdr;
static int state_io(Model *m, SIO *f, int wr, const StateHdr *h) {
#define IO(ptr, bytes) do { if (sio_rw(f, (void *)(ptr), (size_t)(bytes), wr)) return -1; } while (0)
    int pos = h->pos, D = m->c[C_HIDDEN];
    int CD = m->nemochonk ? (m->c[C_LIN_NK] * (m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DV]))
                          : (2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV]);
    size_t ssz = (size_t)m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    IO(m->hist, sizeof(int) * pos);
    IO(m->rp, sizeof(int) * 3 * pos);
    IO(m->nrp, sizeof(int) * pos);
    Mtp *P = &m->mtp;
    int nl = m->c[C_LAYERS];
    if (m->ink) {
        Ink *k = m->ink;
        if (k->gpu_on) {
            if (gpu_ink_state(m->gpu, session_graph(m), wr, pos, sio_gpu, f)) return -1;
        } else {
            size_t kv_n = (size_t)pos * (size_t)k->nkv * (size_t)k->hd * sizeof(uint16_t);
            size_t conv_n = sizeof(float) * (size_t)k->nch * (INK_NCV - 1);
            for (int v = 0; v < k->nvis; v++) {
                if (kv_n) {
                    IO(k->V[v].kc, kv_n);
                    IO(k->V[v].vc, kv_n);
                }
                if (conv_n) IO(k->V[v].conv, conv_n);
            }
        }
    } else for (int l = 0; l <= nl; l++) {
        Layer *L = l < nl ? &m->layers[l] : (P->on ? &P->L : NULL);
        if (!L) break;
        if (l < nl && L->gpu) {
            Gpu *tg = (rm_store(m)->gpu_aux && l < rm_store(m)->gpu_split_mid) ? rm_store(m)->gpu_aux : m->gpu;
            if (gpu_state_layer(tg, session_graph(m), l, wr, pos, sio_gpu, f)) return -1;
            continue;
        }
        if (L->full) {
            if (L->kv_src < 0) {
                size_t row = (size_t)L->nkv * L->kv_row;
                int kv_rows = (L->kv_ring > 0 && L->kv_ring < pos) ? L->kv_ring : pos;
                if (sio_cpu_kv(f,L->kc,kv_rows,row,wr) || sio_cpu_kv(f,L->vc,kv_rows,row,wr)) return -1;
                if (m->kvt == KV_BIPHASIC && m->kv_frontier > 0) {
                    size_t foff = (size_t)m->ctx * row;
                    size_t fbytes = kv_biphasic_front_bytes(L->nkv, L->hd, m->kv_frontier);
                    IO(L->kc + foff, fbytes);
                    IO(L->vc + foff, fbytes);
                }
                /* Sparse selection uses extrema from the original projection.
                   Dequantizing the stored keys would change the ranking. */
                if (m->qsp && L->qpb) {
                    int pages=(pos-1)/KV_PAGE_TOKENS+1;
                    if (pos<1 || pages>m->qnbl || !L->kmin || !L->kmax || !L->pfill || !L->res) return -1;
                    for (int g=0;g<L->nkv;g++) {
                        size_t off=(size_t)g*m->qnbl*L->hd;
                        IO(L->kmin+off,(size_t)pages*L->hd*sizeof(float));
                        IO(L->kmax+off,(size_t)pages*L->hd*sizeof(float));
                    }
                    if (!wr) {
                        memset(L->res,1,(size_t)pages);
                        memset(L->pfill,KV_PAGE_TOKENS,(size_t)pages);
                        L->pfill[pages-1]=(uint8_t)(pos-(pages-1)*KV_PAGE_TOKENS);
                    }
                }
            }
            if (L->has_idx) {
                IO(L->idx_raw, sizeof(float) * idx_slots(m) * m->c[C_IDX_DIM]);
                IO(L->idx_comp, sizeof(float) * (size_t)(pos / m->c[C_IDX_RATIO] + 1) * m->c[C_IDX_DIM]);
            }
        } else {
            IO(L->conv_ring, sizeof(float) * (size_t)conv_slots(m) * (L->short_conv?D:CD));
            if (ssz) IO(L->S, sizeof(float) * ssz);
        }
    }
    if (m->ple.ring) IO(m->ple.ring, sizeof(float) * (size_t)m->ple.nslot * m->W);
    if (P->on) {
        IO(P->rp, sizeof(int) * 3 * (pos + 1));
        IO(P->pend, sizeof(float) * P->HW);
    }
    if (m->df.on && m->df_gpu) { if (gpu_df_state(m->gpu, session_graph(m), wr, pos, sio_gpu, f)) return -1; }
    else if (m->df.on) {
        size_t kvd = (size_t)m->df.nkv * m->df.hd;
        for (int l = 0; l < m->df.NL; l++) {
            const DLayer *dl = &m->df.L[l];
            int rows = dl->ring_rows && dl->ring_rows < pos ? dl->ring_rows : pos;
            IO(dl->kc, sizeof(uint16_t) * kvd * rows);
            IO(dl->vc, sizeof(uint16_t) * kvd * rows);
        }
    }
    if (m->dseen) {
        IO(m->dx, sizeof(int) * h->ndx);
        IO(m->dseen, (size_t)m->c[C_VOCAB] / 8 + 1);
    }
    (void)D;
    return 0;
#undef IO
}
static void state_hdr(const Model *m, StateHdr *h, uint64_t key) {
    memset(h, 0, sizeof *h);
    memcpy(h->magic, "Q4STATE1", 8);
    h->version = m->qsp ? 3 : 2; /* v3 also carries sparse page extrema */
    h->layers = m->c[C_LAYERS]; h->vocab = m->c[C_VOCAB]; h->hidden = m->c[C_HIDDEN]; h->width = m->W;
    h->nv = m->c[C_LIN_NV]; h->dk = m->c[C_LIN_DK]; h->dv = m->c[C_LIN_DV]; h->nkv = m->c[C_KV_HEADS]; h->hd = m->c[C_HEAD_DIM];
    h->conv_k = m->c[C_CONV_K]; h->idx_dim = m->c[C_IDX_DIM]; h->idx_ratio = m->c[C_IDX_RATIO];
    h->ple_slots = m->ink ? -(m->ink->nvis * 2 + (m->ink->gpu_on ? 1 : 0)) : (m->ple.ring ? m->ple.nslot : 0);
    h->mtp = m->mtp.on; h->df_on = m->df.on; h->kvt = m->kvt; h->key = key;
    h->pos = m->pos; h->mtp_pos = m->mtp.pos; h->have_pend = m->mtp.have_pend;
    h->ndx = m->dseen ? m->ndx : 0; h->dn_tot = m->dn_tot; h->dn_new = m->dn_new;
    h->df_pos = m->df.pos;
}
/* File and memory restoration share counter bounds. Validate before invoking
   the serializer, since its spans are sized by the stored position and ndx. */
static int state_compatible(const Model *m,const StateHdr *h,uint64_t key) {
    StateHdr want;
    state_hdr(m,&want,key);
    return !memcmp(h,&want,offsetof(StateHdr,pos)) && h->pos>0 && h->pos<m->ctx &&
           h->ndx>=0 && h->ndx<=DX_MAX && h->dn_tot>=0 && h->dn_new>=0 &&
           h->dn_new<=h->dn_tot && h->mtp_pos>=0 && h->mtp_pos<=h->pos &&
           (h->have_pend==0 || h->have_pend==1) && h->df_pos>=0 && h->df_pos<=h->pos;
}
static void publish_state(Model *m,const StateHdr *h) {
    m->pos=h->pos; m->snap_n=0;
    m->mtp.pos=h->mtp_pos; m->mtp.have_pend=h->have_pend; m->df.pos=h->df_pos;
    if (m->dseen) { m->ndx=h->ndx; m->dn_tot=h->dn_tot; m->dn_new=h->dn_new; }
    if (m->gpu) gpu_state_done(m->gpu);
    if (rm_store(m)->gpu_aux) gpu_state_done(rm_store(m)->gpu_aux);
}
typedef struct {
    const Model *model;
    StateHdr header;
} ModelStateWrite;

static int model_state_write_stream(FILE *f, void *opaque) {
    ModelStateWrite *ctx = (ModelStateWrite *)opaque;
    if (!f || !ctx || !ctx->model) return -1;
    SIO io = {.f=f};
    return fwrite(&ctx->header, sizeof ctx->header, 1, f) != 1 ||
           state_io((Model *)ctx->model, &io, 1, &ctx->header) ? -1 : 0;
}

int model_state_save(const Model *m, const char *path, uint64_t key) {
    if (!(model_session_caps(m)&SESSION_DISK)) return -1;
    if (m->spec_rows || (m->ss && ss_runtime(m)->broken)) return -1;
    if (m->snap_n) return -1;
    StateHdr h; state_hdr(m, &h, key);
    if (!state_compatible(m,&h,key)) return -1;
    ModelStateWrite ctx = {.model=m, .header=h};
    return atomic_stream_utf8(path, model_state_write_stream, &ctx);
}
int model_state_load(Model *m, const char *path, uint64_t key) {
    if (!(model_session_caps(m)&SESSION_DISK)) return -1;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    StateHdr h;
    int ok = fread(&h, sizeof h, 1, f) == 1;
    /* the same model and settings: everything but the counters must match */
    ok = ok && state_compatible(m,&h,key);
    if (ok) {
        model_reset(m);
        SIO io = {.f=f};
        ok = !state_io(m, &io, 0, &h) && fgetc(f)==EOF && !ferror(f);
        if (ok) publish_state(m,&h);
        else model_reset(m);
    }
    fclose(f);
    return ok ? 0 : -1;
}
int model_session_disk_ok(const Model *m) {
    return m && !gpu_failed(m->gpu) && !m->loopres && !m->qssd &&
           !m->df.ring_layers && !model_is_dense_pilot(m);
}
int model_session_save(const Model *m, const char *path, uint64_t key) {
    if (!model_session_disk_ok(m) || !path || !path[0]) return -1;
    if (m->spec_rows || (m->ss && ss_runtime(m)->broken) || m->snap_n) return -1;
    if (m->pos <= 0 || m->pos >= m->ctx) return -1;
    StateHdr h; state_hdr(m, &h, key);
    if (!state_compatible(m, &h, key)) return -1;
    ModelStateWrite ctx = {.model=m, .header=h};
    return atomic_stream_utf8(path, model_state_write_stream, &ctx);
}
int model_session_load(Model *m, const char *path, uint64_t key) {
    if (!model_session_disk_ok(m) || !path || !path[0]) return -1;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    StateHdr h;
    int ok = fread(&h, sizeof h, 1, f) == 1;
    ok = ok && state_compatible(m, &h, key);
    if (ok) {
        model_reset(m);
        SIO io = {.f=f};
        ok = !state_io(m, &io, 0, &h) && fgetc(f) == EOF && !ferror(f);
        if (ok) {
            publish_state(m, &h);
            if (m->head_gpu) {
                gpu_head_seen(m->gpu, -1);
                for (int i = 0; i < h.pos; i++)
                    if (m->hist[i] >= 0 && m->hist[i] < m->c[C_VOCAB])
                        gpu_head_seen(m->gpu, m->hist[i]);
            }
#ifdef VKLLM_METAL
            if (m->apple) {
                apple_compute_seen(m->apple, -1, m->c[C_VOCAB]);
                for (int i = 0; i < h.pos; i++)
                    if (m->hist[i] >= 0 && m->hist[i] < m->c[C_VOCAB])
                        apple_compute_seen(m->apple, m->hist[i], m->c[C_VOCAB]);
            }
#endif
        } else model_reset(m);
    }
    fclose(f);
    return ok ? 0 : -1;
}

/* ---- snapshots in memory (the server's prefix cache) */
struct ModelSnap {
    StateHdr h; SIO s;
    SnapPool *owner; /* one lease per snapshot, even for an unpaged checkpoint */
    const Model *ring_owner;  /* physical slot order is private to the loaded draft */
    SnapPool *pool;       /* null for legacy snapshots; disk I/O never uses this object */
    SnapPage **pages;
    size_t streams, blocks, kv_bytes;
};

/* Private full checkpoints may cover hybrid CPU state only through the
   ordinary serializer; never splice its state or infer a legal rewind. */
int model_snap_scoped_supported(const Model *m) {
    /* GPU layers have an explicit state serializer, but snapshotting a live
       Vulkan placement is only safe when every participating path can prove
       completion and restore its complete state. Keep scoped prefix caching
       CPU-only until that contract is validated end to end. */
    if (!m || m->loopres || m->ink || m->gpu || m->qssd || m->qsp || m->ss || m->cvec_buf ||
        m->df.on || m->spec_rows || m->snap_n) return 0;
    for (int l = 0; l < m->c[C_LAYERS]; ++l)
        if (m->layers[l].gpu || m->layers[l].qpb) return 0;
    return 1;
}
static int model_snap_plain(const Model *m) {
    if (m->ple.ring || m->mtp.on || !m->c[C_LAYERS]) return 0;
    for (int l = 0; l < m->c[C_LAYERS]; ++l) {
        const Layer *L = &m->layers[l];
        if (!L->full || L->has_idx || L->window || L->kv_src >= 0 || !L->kc ||
            !L->vc || L->nkv <= 0 || L->kv_row <= 0 ||
            (size_t)L->nkv > SIZE_MAX / (size_t)L->kv_row ||
            (size_t)m->ctx > SIZE_MAX / ((size_t)L->nkv * L->kv_row)) return 0;
    }
    return 1;
}
static int snap_text_positions(const Model *m, const int *tokens, int n) {
    if (!tokens || m->pos != n || n <= 0 || n >= m->ctx) return 0;
    for (int i = 0; i < n; ++i)
        if (tokens[i] != m->hist[i] || m->nrp[i] != i + 1 ||
            m->rp[3*(size_t)i] != i || m->rp[3*(size_t)i+1] != i || m->rp[3*(size_t)i+2] != i) return 0;
    return 1;
}
static ModelSnap *snap_capture(Model *m, SnapPool *pool, const ModelSnap *parent,
                               int prefix, size_t budget, int paged, int *limited) {
    if (!(model_session_caps(m)&SESSION_SNAPSHOT)) return NULL;
    ModelStorage *storage=rm_store(m);
    if (!storage->snap_pool) {
        storage->snap_pool=calloc(1,sizeof *storage->snap_pool);
        if (!storage->snap_pool) return NULL;
        storage->snap_pool->refs=1;
    }
    if (storage->snap_pool->refs==SIZE_MAX) return NULL;
    if (pool && budget < sizeof(ModelSnap)) { if (limited) *limited = 1; return NULL; }
    ModelSnap *p = (ModelSnap *)calloc(1, sizeof *p);
    if (!p) return NULL;
    SnapPagesIO page_io = {0};
    state_hdr(m, &p->h, 0);
    if (!state_compatible(m,&p->h,0)) { free(p); return NULL; }
    if (m->df.ring_layers) {
        if (m->df.pos != m->pos) { free(p); return NULL; }
        p->ring_owner = m;
    }
    if (pool) {
        p->pool = pool;
        page_io.pool = pool; page_io.left = budget - sizeof *p; page_io.limited = limited;
        p->s.pages = &page_io;
    }
    p->owner=storage->snap_pool;
    ++p->owner->refs;
    if (pool) {
        if (paged) {
            size_t streams = 2u * (size_t)m->c[C_LAYERS];
            size_t blocks = ((size_t)m->pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
            if (!streams || !blocks) { model_snap_free(p); return NULL; }
            if (streams > page_io.left / sizeof *p->pages / blocks) {
                if (limited) *limited = 1;
                model_snap_free(p); return NULL;
            }
            p->pages = (SnapPage **)calloc(streams * blocks, sizeof *p->pages);
            if (!p->pages) { model_snap_free(p); return NULL; }
            page_io.left -= streams * blocks * sizeof *p->pages;
            page_io.v = p->pages; page_io.streams = p->streams = streams;
            page_io.blocks = p->blocks = blocks;
            if (parent && parent->pool == pool && parent->pages && parent->streams == streams &&
                prefix >= KV_PAGE_TOKENS && prefix <= parent->h.pos && prefix <= m->pos) {
                page_io.parent = parent->pages; page_io.parent_blocks = parent->blocks;
                page_io.prefix = (size_t)prefix;
            }
        }
        /* Count through the ordinary serializer before allocating its private
           payload. The page table and page acquisitions consume the same cap. */
        SIO count = {.pages = &page_io, .count = 1};
        if (state_io(m, &count, 1, &p->h)) { model_snap_free(p); return NULL; }
        if (count.n > page_io.left) {
            if (limited) *limited = 1;
            model_snap_free(p); return NULL;
        }
        p->s.buf = (uint8_t *)malloc(count.n);
        if (!p->s.buf) { model_snap_free(p); return NULL; }
        page_io.left -= count.n;
        p->s.cap = count.n;
    }
    MP_BEGIN;
    int rc = state_io(m, &p->s, 1, &p->h);
    p->s.pages = NULL;
    p->kv_bytes = page_io.logical;
    ModelStorage *obs=rm_store(m);
    if (obs->watch) {
        if (model_snap_bytes(p)>obs->snap_peak) obs->snap_peak=model_snap_bytes(p);
        /* Serializer output is live alongside earlier snapshots and request
           scoring; its transient realloc overlap is not observable here. */
        uint64_t prior=obs->request[MODEL_RT_CANDIDATE];
        obs->request[MODEL_RT_CANDIDATE]=rm_add(prior,model_snap_capacity(p),&obs->overflow);
        rm_recount(obs);
        obs->request[MODEL_RT_CANDIDATE]=prior;
    }
    if (profile) profile->snap_written += model_snap_bytes(p);
    MP_END(MP_SNAP_TAKE);
    if (rc || page_io.stream != p->streams || (pool && p->s.n != p->s.cap)) {
        model_snap_free(p); return NULL;
    }
    return p;
}
ModelSnap *model_snap_take(Model *m) {
    return snap_capture(m, NULL, NULL, 0, 0, 0, NULL);
}
/* The actual serialized history is the first private SIO span. Don't
   trust only the owner's side index (or a hash) for token identity. */
static int snap_text_matches(const ModelSnap *p,const int *tokens,int n) {
    return p && tokens && n > 0 && n <= p->h.pos && (size_t)n <= p->s.n / sizeof *tokens &&
        !memcmp(p->s.buf,tokens,(size_t)n*sizeof *tokens);
}
ModelSnap *model_snap_take_scoped(Model *m, const int *tokens, int n,
                                 const ModelSnap *parent, int prefix, size_t budget, int *limited) {
    if (limited) *limited = 0;
    if (!model_snap_scoped_supported(m) || !snap_text_positions(m, tokens, n)) return NULL;
    /* A non-pending MTP row can depend on a sampled next token not in the
       committed history. Only the complete pending anchor is resumable. */
    if (m->mtp.on && (!m->mtp.have_pend || m->mtp.pos != n - 1)) return NULL;
    ModelStorage *o = rm_store(m);
    if (!o->snap_pool) {
        if (budget < sizeof *o->snap_pool) { if (limited) *limited = 1; return NULL; }
        o->snap_pool = (SnapPool *)calloc(1, sizeof *o->snap_pool);
        if (!o->snap_pool) return NULL;
        o->snap_pool->refs = 1;
        budget -= sizeof *o->snap_pool;
    }
    if (n >= KV_PAGE_TOKENS && model_snap_plain(m)) {
        if (!parent || parent->pool != o->snap_pool || prefix > n || !snap_text_matches(parent,tokens,prefix)) {
            parent = NULL; prefix = 0;
        }
        ModelSnap *p = snap_capture(m, o->snap_pool, parent, prefix, budget, 1, limited);
        if (p) return p;
    }
    ModelSnap *p = snap_capture(m, o->snap_pool, NULL, 0, budget, 0, limited);
    if (p && limited) *limited = 0;
    return p;
}
static int snap_restore(Model *m, const ModelSnap *p) {
    if (!m || !p || p->owner!=rm_view(m)->snap_pool || !(model_session_caps(m)&SESSION_RESTORE)) return -1;
    /* SESSION_RESTORE excludes failed devices even after a logical reset. */
    if (p->ring_owner != (m->df.ring_layers ? m : NULL)) return -1;
    if (p->ring_owner && p->h.df_pos != p->h.pos) return -1;
    if (!state_compatible(m,&p->h,0)) return -1;
    if (p->pool && (p->pool != rm_view(m)->snap_pool || !model_snap_scoped_supported(m) ||
        (m->mtp.on && (p->h.have_pend != 1 || p->h.mtp_pos != p->h.pos - 1)))) return -1;
    if (p->pages && !model_snap_plain(m)) return -1;
    model_reset(m);
    SIO io = p->s; io.rd = 0;
    SnapPagesIO page_io = {.v = p->pages, .streams = p->streams, .blocks = p->blocks};
    if (p->pages) io.pages = &page_io;
    MP_BEGIN;
    int rc = state_io(m, &io, 0, &p->h);
    if (io.rd != io.n || page_io.stream != p->streams || page_io.logical != p->kv_bytes) rc = -1;
    if (m->gpu && gpu_failed(m->gpu)) rc = -1;
    size_t read = io.rd + page_io.logical;
    ModelStorage *obs=rm_store(m);
    if (obs->watch && read>obs->snap_peak) obs->snap_peak=read;
    if (profile) profile->snap_read += read;
    MP_END(MP_SNAP_RESTORE);
    if (rc) { model_reset(m); return -1; }
    publish_state(m,&p->h);
    return 0;
}
int model_snap_restore(Model *m, const ModelSnap *p) {
    /* A caller cannot accidentally bypass scoped exact-text admission by
       routing a scoped checkpoint through the legacy restore API. */
    return !p || p->pool ? -1 : snap_restore(m,p);
}
int model_snap_restore_scoped(Model *m, const ModelSnap *p, const int *tokens, int n) {
    if (!m || !p || !p->pool || p->pool != rm_view(m)->snap_pool ||
        n != p->h.pos || !snap_text_matches(p,tokens,n)) return -1;
    return snap_restore(m,p);
}
int model_snap_pos(const ModelSnap *p) { return p->h.pos; }
size_t model_snap_bytes(const ModelSnap *p) { return p->s.n + p->kv_bytes; }
uint64_t model_snap_capacity(const ModelSnap *p) {
    return p ? rm_add(rm_add(sizeof *p,p->s.cap,NULL),p->streams*p->blocks*sizeof *p->pages,NULL) : 0;
}
uint64_t model_snap_reclaimable(const ModelSnap *p) {
    uint64_t n = model_snap_capacity(p);
    if (p) for (size_t i = 0; i < p->streams*p->blocks; ++i)
        if (p->pages[i] && p->pages[i]->refs == 1) n += sizeof(SnapPage) + p->pages[i]->n;
    return n;
}
uint64_t model_snap_page_bytes(const Model *m) {
    const SnapPool *p = rm_view(m)->snap_pool;
    return p ? p->bytes : 0;
}
uint64_t model_snap_page_savings(const Model *m) {
    const SnapPool *p = rm_view(m)->snap_pool;
    return p ? p->referenced - p->payload : 0;
}
uint64_t model_snap_pool_bytes(const Model *m) {
    return rm_view(m)->snap_pool ? sizeof(SnapPool) : 0;
}
void model_runtime_memory(const Model *m, ModelRuntimeMemory *o) {
    if (!o) return;
    memset(o,0,sizeof *o);
    if (!m) return;
    const ModelStorage *r=rm_view(m);
    unsigned *bad=&o->overflow;
    *bad=r->overflow;
    o->mapped=rm_add(rm_add(m->mf.size,r->rp_mf.size,bad),lut_cache_mapped_bytes(&r->lut_cache),bad); o->dflash_mapped=m->df.mf.size;
    o->prefetched_requests=r->prefetch;
#if defined(__x86_64__) || defined(_M_X64)
    for (int i=0;i<g_rp_n;i++) if (g_rp[i].m==m && !g_rp[i].mapped)
        o->repack=rm_add(o->repack,g_rp[i].nbytes,bad);
#endif
    o->score_index=r->load[RM_HEAD];
    o->kv=r->load[RM_KV]; o->convolution=r->load[RM_CONV]; o->recurrent=r->load[RM_STATE]; o->undo=r->load[RM_UNDO];
    o->scratch=r->load[RM_SCRATCH]; o->moe_jobs=r->load[RM_MOE]; o->dflash=r->load[RM_DFLASH];
    o->weight_io=r->load[RM_WEIGHT_IO]; o->gguf=r->load[RM_GGUF];
    o->bookkeeping=rm_bookkeeping(r);
    o->owned=rm_add(rm_owned(r,bad),o->repack,bad);
    /* Pages are counted once, including an in-flight candidate when observed
       during capture. The tiny pool lease itself is model-owned, not parked. */
    o->retained_snapshots=rm_add(r->request[MODEL_RT_PARKED],model_snap_page_bytes(m),bad);
    o->request_live=rm_add(rm_add(r->request[MODEL_RT_SCORING],r->request[MODEL_RT_COPY_LOGITS],bad),model_copy_index_bytes(m),bad);
    o->request_peak=r->request_peak;
    o->overlap_peak=rm_add(o->repack,r->overlap_peak,bad);
    if (o->overlap_peak<o->owned) o->overlap_peak=o->owned;
    o->kv_transfer_peak=r->io_peak; o->snapshot_transfer_peak=r->snap_peak;
    o->device_unknown=m->gpu!=NULL; o->occupied_rows=m->pos; o->kv_generation=r->generation;
    /* KV aliases never count twice. Logical live prefix is distinct from the
       backing allocation, which is retained even for disk-only slots. */
    for (int l=0;l<=m->c[C_LAYERS];l++) {
        const Layer *L=l==m->c[C_LAYERS] ? &m->mtp.L : &m->layers[l];
        int n=l==m->c[C_LAYERS] ? m->mtp.pos : m->pos;
        if (!L->full || L->kv_src>=0 || L->gpu || !L->kc || !L->vc || n<=0 || n>m->ctx) continue;
        uint64_t row=2*(uint64_t)L->nkv*L->kv_row;
        if (row && (uint64_t)n>UINT64_MAX/row) { *bad=1; continue; }
        o->kv_logical=rm_add(o->kv_logical,row*(uint64_t)n,bad);
        if (!m->qssd || !L->qpb) { o->kv_published=rm_add(o->kv_published,row*(uint64_t)n,bad); continue; }
        /* Page number is the physical slot in this implementation. pfill
           validates the prefix in that slot; res=0 means disk-only iff full. */
        for (int pg=0, left=n;pg<m->qnbl && left>0;pg++,left-=KV_PAGE_TOKENS) {
            int rows=left<KV_PAGE_TOKENS?left:KV_PAGE_TOKENS;
            if (rows>L->pfill[pg]) rows=L->pfill[pg];
            uint64_t bytes=row*(uint64_t)rows;
            if (L->res[pg]) {
                o->kv_published=rm_add(o->kv_published,bytes,bad);
                if (L->res[pg]==1) o->kv_dirty=rm_add(o->kv_dirty,bytes,bad);
            } else if (L->pfill[pg]==KV_PAGE_TOKENS) o->kv_disk=rm_add(o->kv_disk,bytes,bad);
        }
    }
}
void model_snap_free(ModelSnap *p) {
    if (!p) return;
    for (size_t i = 0; i < p->streams*p->blocks; ++i) {
        SnapPage *q = p->pages[i];
        if (!q) continue;
        p->pool->referenced -= q->n;
        if (!--q->refs) {
            p->pool->bytes -= sizeof *q + q->n; p->pool->payload -= q->n;
            free(q);
        }
    }
    free(p->pages); free(p->s.buf);
    snap_pool_release(p->owner);
    free(p);
}
unsigned model_session_caps(const Model *m) {
    if (!m) return 0;
    unsigned caps=SESSION_RESET;
    if (gpu_failed(m->gpu)) return caps;
    if (m->loopres) return m->verify_cap > 0 ? (caps | SESSION_COMMIT) : caps;
    caps|=SESSION_CONTINUE;
    if (model_spec_limit(m)>0) caps|=SESSION_COMMIT;
    if (m->qssd) return caps;
    caps|=SESSION_RESTORE;
    if (!m->df.ring_layers && !model_is_dense_pilot(m) &&
        (!model_gpu_layers(m) || model_gpu_prefill_only(m))) caps|=SESSION_DISK;
    if (m->spec_rows || m->snap_n || (m->ss && ss_runtime(m)->broken)) return caps;
    caps|=SESSION_SNAPSHOT|SESSION_PREFIX;
    if (model_truncatable(m)) caps|=SESSION_TRUNCATE;
    if (model_snap_scoped_supported(m)) caps|=SESSION_SCOPED;
    return caps;
}
int model_truncatable(const Model *m) {
    if (!m || gpu_failed(m->gpu) || m->loopres || m->qsp) return 0; /* partial pages cannot rewind extrema */
    if (m->ink || m->ple.ring || m->mtp.on || m->df.on || m->qssd) return 0;   /* kv_ssd: truncation cannot reload spilled pages (Task 4.6.1) */
    for (int l = 0; l < m->c[C_LAYERS]; l++) if (!m->layers[l].full || m->layers[l].has_idx) return 0;
    return 1;
}
int model_history(const Model *m, int *out, int cap) {
    int n = m->pos < cap ? m->pos : cap;
    if (n > 0) memcpy(out, m->hist, sizeof(int) * (size_t)n);
    return n;
}
int model_truncate(Model *m, int pos) {
    if (!model_truncatable(m) || m->spec_rows || pos < 0 || pos > m->pos) return -1;
    model_copy_index_end(m); /* also invalidate an equal-length edit/rebind */
    if (m->ac && pos < m->ac->cursor) model_auto_copy_reset(m);
    if (m->dseen && pos < m->pos) {
        int b = pos % (SPEC_MAX + 1), V = model_vocab(m);
        if (m->pos - pos <= SPEC_MAX + 1 && m->draft_mark[b].pos1 == pos + 1) {
            /* Validate the whole delta before changing any bit (restored state is an input). */
            int cut = m->draft_mark[b].ndx;
            if (cut < 0 || cut > m->ndx || m->ndx > DX_MAX) return -1;
            for (int i = cut; i < m->ndx; ++i) if ((unsigned)m->dx[i] >= (unsigned)V) return -1;
            /* Only words appended after the bookmark can lose their seen bit. */
            while (m->ndx > m->draft_mark[b].ndx) {
                int t = m->dx[--m->ndx]; m->dseen[t >> 3] &= (uint8_t)~(1u << (t & 7));
            }
            m->dn_tot = m->draft_mark[b].total; m->dn_new = m->draft_mark[b].novel;
        } else {
            /* Snapshots keep logical history but not a per-token embedding mask.
               If this is not known text-only, use reset or a trusted exact checkpoint
               rather than accidentally treating image placeholders as words. */
            if (pos && m->dn_tot != m->pos) return -1;
            for (int i = 0; i < pos; ++i) if ((unsigned)m->hist[i] >= (unsigned)V) return -1;
            memset(m->dseen, 0, (size_t)V / 8 + 1); m->ndx = m->dn_tot = m->dn_new = 0;
            draft_note(m, 0, m->hist, NULL, pos);
        }
        memset(m->draft_mark, 0, sizeof m->draft_mark);   /* discard bookmarks from the abandoned branch */
    }
    if (pos!=m->pos && rm_store(m)->quest_rewind_epoch!=UINT64_MAX) ++rm_store(m)->quest_rewind_epoch;
    memset(rm_store(m)->qcache_age, 0, sizeof rm_store(m)->qcache_age);
    memset(rm_store(m)->qcache_hi, 0, sizeof rm_store(m)->qcache_hi);
    memset(rm_store(m)->qcache_n, 0, sizeof rm_store(m)->qcache_n);
    m->pos = pos; m->snap_n = 0;
    if (m->gpu && gpu_vkv_enabled(m->gpu)) {
        if (gpu_vkv_truncate(m->gpu, session_graph(m), pos) != 0) return -1;
        if (rm_store(m)->gpu_aux && gpu_vkv_truncate(rm_store(m)->gpu_aux, session_graph(m), pos) != 0) return -1;
    }
    if (m->gpu && gpu_po(m->gpu)) gpu_po_set(m->gpu, 1);   /* invalidate GPU watermark so next prefill re-syncs from CPU */
    return 0;
}

int model_self_spec_ok(const Model *m) {
    const char *env = getenv("VKLLM_SELF_SPEC");
    if (env && !strcmp(env, "0")) return 0;
    if (!m || !m->gpu || gpu_failed(m->gpu) || !m->head_gpu) return 0;
    if (m->verify_cap < 1) return 0;
    if (m->qsp || m->qssd || m->loopres) return 0;
    if (m->ink) {
        const Ink *k = m->ink;
        if (!k->gpu_on || k->NP <= 0 || k->E <= 0 || (k->E & 1) != 0) return 0;
        return 1;
    }
    if (m->c[C_EXPERTS] <= 0) return 0;
    if (!model_truncatable(m)) return 0;
    if (m->gpu_first != 0 || m->gpu_last != m->c[C_LAYERS]) return 0;
    if ((m->c[C_EXPERTS] & 1) != 0) return 0;
    int has_cached_moe = 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const Layer *L = &m->layers[l];
        if (L->kv_ring > 0 && L->kv_ring < L->window + SPEC_MAX + 1) return 0;
        if (L->moe && !L->gpu_experts) has_cached_moe = 1;
    }
    return has_cached_moe;
}

int model_self_spec_draft(Model *m, int current_tok, int max_k, float *logits_scratch, int *out) {
    if (!m || !out || max_k < 1 || !model_self_spec_ok(m)) return 0;
    if (max_k > m->verify_cap) max_k = m->verify_cap;
    if (m->pos + max_k + 1 >= m->ctx) max_k = m->ctx - m->pos - 1;
    if (max_k < 1) return 0;
    int K = m->ink ? m->ink->K : m->c[C_TOPK];
    int d_topk = K >= 8 ? 4 : (K >= 4 ? 2 : K);
    const char *tk_env = getenv("VKLLM_SELF_SPEC_TOPK");
    if (tk_env && *tk_env) {
        int v = atoi(tk_env);
        if (v >= 1 && v <= K) d_topk = v;
    }
    int ink_passes = 1;
    if (m->ink) {
        const char *ip_env = getenv("VKLLM_SELF_SPEC_PASSES");
        if (ip_env && *ip_env) {
            int v = atoi(ip_env);
            if (v >= 1 && v <= m->ink->passes) ink_passes = v;
        }
    }
    if (gpu_self_draft_begin(m->gpu, session_graph(m), d_topk, ink_passes) != 0) return 0;
    int saved_pos = m->pos, saved_slot0 = m->slot0, saved_nlastx = m->nlastx;
    int saved_pick_K = m->pick_K, saved_pick_nban = m->pick_nban;
    float saved_pick_pen = m->pick_pen, saved_samp_temp = m->samp_temp, saved_samp_topp = m->samp_topp;
    int saved_picked = m->picked, saved_drew = m->drew;
    Pick saved_pick0 = m->picks[0];
    int V = m->c[C_VOCAB];
    int tp0 = saved_pos ? m->nrp[saved_pos - 1] : 0;
    m->pick_K = 1; m->pick_nban = 0; m->pick_pen = saved_pick_pen; m->samp_temp = 0.0f; m->samp_topp = 1.0f;
    int nd = 0;
    for (int d = 0; d < max_k; d++) {
        int in_tok = (d == 0) ? current_tok : out[d - 1];
        int *p3 = m->rp + 3 * m->pos;
        p3[0] = p3[1] = p3[2] = tp0 + d;
        if (m->ink) {
            ink_forward(m, &in_tok, 1, logits_scratch, FWD_PICK);
        } else {
            if (forward_chunk(m, &in_tok, NULL, NULL, 1, logits_scratch, FWD_PICK, 0, NULL, 0) != 0) {
                nd = 0; break;
            }
        }
        if (gpu_failed(m->gpu)) { nd = 0; break; }
        int next_tok = -1;
        if (m->picked && m->picks[0].n > 0) {
            next_tok = m->picks[0].id[0];
        } else if (logits_scratch) {
            int best = 0; float bv = logits_scratch[0];
            for (int v = 1; v < V; v++) if (logits_scratch[v] > bv) { bv = logits_scratch[v]; best = v; }
            next_tok = best;
        }
        if (next_tok < 0 || next_tok >= V) break;
        out[nd++] = next_tok;
    }
    gpu_self_draft_end(m->gpu, session_graph(m));
    m->pos = saved_pos; m->slot0 = saved_slot0; m->nlastx = saved_nlastx;
    m->pick_K = saved_pick_K; m->pick_nban = saved_pick_nban; m->pick_pen = saved_pick_pen;
    m->samp_temp = saved_samp_temp; m->samp_topp = saved_samp_topp;
    m->picked = saved_picked; m->drew = saved_drew; m->picks[0] = saved_pick0;
    return nd;
}
int model_file_has_tensor(const char *path, const char *name) {
    ModelMeta *m = NULL;
    if (!name || model_meta_open(path, &m, NULL, 0) != MODEL_META_OK) return 0;
    int found = model_meta_find(m, name) != NULL;
    model_meta_free(m);
    return found;
}

int model_file_info(const char *path, ModelFileInfo *fi) {
    ModelMeta *m = NULL;
    if (!fi) return 0;
    memset(fi, 0, sizeof *fi);
    if (model_meta_open(path, &m, NULL, 0) != MODEL_META_OK) return 0;
    *fi = *model_meta_info(m);
    model_meta_free(m);
    return 1;
}

/* ------------------------------------------------------------------ loading */
static QMat layer_matrix(void *m, const char *name, int required) {
    return get_mat(m, name, required);
}
static const float *layer_vector(void *m, const char *name) { return get_f32(m, name); }
static int layer_has(void *m, const char *name) { return find_tensor(m, name) != NULL; }
/* Keep these calculations next to alloc_layer_state and the model allocator.
   Use requested bytes until an actual platform allocation is observed. */
static int mem_add(uint64_t *dst, uint64_t a, uint64_t b, uint64_t c) {
    if (a && b > UINT64_MAX / a) return -1;
    a *= b;
    if (a && c > UINT64_MAX / a) return -1;
    a *= c;
    if (a > UINT64_MAX - *dst) return -1;
    *dst += a;
    return 0;
}
static uint64_t mem_max(uint64_t a, uint64_t b) { return a > b ? a : b; }
static uint64_t mem_align(uint64_t n, uint64_t q) {
    return n <= UINT64_MAX - (q - 1) ? (n + q - 1) / q * q : UINT64_MAX;
}
static uint64_t mem_pow2(uint64_t n) {
    uint64_t p = 1;
    while (p < n && p <= UINT64_MAX / 2) p *= 2;
    return p >= n ? p : UINT64_MAX;
}
static const VkllmTensor *mem_layer(const ModelMeta *meta, int l, const char *suffix) {
    char key[150];
    if (l < 0) snprintf(key, sizeof key, "mtp.layers.0.%s", suffix);
    else snprintf(key, sizeof key, "layers.%d.%s", l, suffix);
    return model_meta_find(meta, key);
}
static int mem_repack_match(const char *s) {
    static const char *const keys[] = {
        "linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight",
        "linear_attn.in_proj_b.weight","linear_attn.in_proj_a.weight","linear_attn.out_proj.weight",
        "self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight",
        "self_attn.o_proj.weight","self_attn.indexer.index_qk_proj.weight",
        "mlp.gate.weight","mlp.shared_expert_gate.weight",
        "mlp.shared_expert.gate_proj.weight","mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight","mlp.gate_proj.weight","mlp.up_proj.weight",
        "mlp.down_proj.weight","per_layer_input_gate.weight","per_layer_projection.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight","attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight","mlp_hyper_connection.block_inject_weight.weight"
    };
    for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i)
        if (!strcmp(s, keys[i])) return 1;
    return 0;
}
static int mem_layer_name(const char *s, const char **tail) {
    if (!strncmp(s, "mtp.layers.0.", 13)) { *tail = s + 13; return -1; }
    if (strncmp(s, "layers.", 7)) { *tail = s; return -2; }
    const char *p = s + 7;
    unsigned i = 0, digits = 0;
    while (*p >= '0' && *p <= '9') {
        if (i >= MAX_LAYERS || ++digits > 3) return -2;
        i = i * 10 + (unsigned)(*p++ - '0');
    }
    if (*p != '.' || !digits || i >= MAX_LAYERS) return -2;
    *tail = p + 1;
    return (int)i;
}
int model_memory_plain_draft(const ModelMeta *meta) {
    const VkllmHeader *h = model_meta_header(meta);
    if (!h || h->cfg[C_FAMILY] == FAMILY_INKLING2 || h->cfg[C_PLE_LAYER] >= 0) return 0;
    for (int l = 0; l < h->cfg[C_LAYERS]; ++l)
        if (!h->layer_types[l] || mem_layer(meta, l, "self_attn.indexer.index_qk_proj.weight"))
            return 0;
    return 1;
}
#define MADD(dst,a,b,c) do { if (mem_add(&(dst),(a),(b),(c))) return -1; } while (0)
static int mem_head_type(const VkllmTensor *t) {
    if (!t || t->ndim!=2 || (t->shape[1]%4)) return 0;
    int bt = weight_rp_base((int)t->type);
    return bt==WT_F32 || bt==WT_Q8 || bt==WT_Q4 ||
           bt==WT_IQ4NL || bt==WT_KF4 || bt==WT_Q3 || bt==WT_Q2A || bt==WT_MXFP4 ||
           (bt==WT_EXL3 && !(t->shape[0]%128) && !(t->shape[1]%256)) ||
           ((bt==WT_GG_Q4_K || bt==WT_GG_Q6_K) && !(t->shape[1]%256));
}
static int mem_head_matrix(uint64_t *dst,const VkllmTensor *t,uint64_t rows) {
    uint64_t cols=t->shape[1], blocks=cols/QBLOCK, n=0;
    int bt = weight_rp_base((int)t->type);
    if (bt==WT_F32) {
        MADD(n,rows,cols,4); MADD(*dst,mem_align(n,256),1,1);
    } else if (bt==WT_EXL3) {
        uint64_t rb = t->shape[0] ? (t->nbytes / t->shape[0]) : 0;
        MADD(n,rows,rb,1); MADD(*dst,mem_align(n,256),1,1);
    } else if (bt==WT_MXFP4) {
        MADD(n,rows,cols/2,1); MADD(*dst,mem_align(n,256),1,1);
        n=4; MADD(n,rows,blocks,1); MADD(*dst,mem_align(n,256),1,1);
    } else if (bt==WT_GG_Q4_K || bt==WT_GG_Q6_K) {
        MADD(n,rows,qmat_row_bytes(bt,(int)cols),1);
        MADD(*dst,mem_align(n,256),1,1);
    } else if (bt==WT_Q3 || bt==WT_Q2A) {
        MADD(n,rows,blocks/8,bt==WT_Q3?96:64); MADD(*dst,mem_align(n,256),1,1);
        n=0; MADD(n,rows,4+blocks,1); MADD(*dst,mem_align(n,256),1,1);
        n=0; MADD(n,rows,blocks,1); MADD(*dst,mem_align(n,256),1,1);
    } else {
        MADD(n,rows,bt==WT_Q8?cols:cols/2,1); MADD(*dst,mem_align(n,256),1,1);
        n=2; MADD(n,rows,blocks,2); MADD(*dst,mem_align(n,256),1,1);
    }
    return 0;
}
static int mem_device_head(const ModelMeta *meta, const VkllmTensor *head,
                           uint64_t V, uint64_t D, uint64_t HC, uint64_t W,
                           uint64_t *device, uint64_t *io) {
    /* Vulkan head_bytes/gpu_head_setup: a head is eligible for any nonempty
       suffix ending at NL. The readback slab is separate from device logits. */
    if (!mem_head_type(head) || head->shape[0]<V) return 0;
    const VkllmTensor *down=NULL,*up=NULL;
    if (HC>1) {
        down=model_meta_find(meta,"hyper_connection_mixer.input_mix_weight_down.weight");
        up=model_meta_find(meta,"hyper_connection_mixer.input_mix_weight_up.weight");
        if (!mem_head_type(down) || !mem_head_type(up)) return 0;
    }
    uint64_t nc=(V+4095)/4096, n=SPEC_MAX+1;
    if (nc*PICK_MAX>8192) nc=(V+8191)/8192;
    if (nc*PICK_MAX>8192) return 0;
    if (mem_head_matrix(device,head,V) ||
        (HC>1 && (mem_head_matrix(device,down,down->shape[0]) ||
                  mem_head_matrix(device,up,up->shape[0])))) return -1;
    uint64_t sz[]={mem_align(n*V*4,256),mem_align(n*nc*PICK_MAX*8,256),
                   mem_align((V/32+1)*4,256),mem_align(n*4,256),
                   mem_align(n*(2*PICK_MAX+1)*4,256),mem_align((64+4*n)*4,256)};
    MADD(*device,mem_align(W*4,256),1,1);
    for (size_t j=0;j<sizeof sz/sizeof *sz;++j) MADD(*device,sz[j],1,1);
    MADD(*io,mem_align(n*D*4,256),1,1);
    for (size_t j=0;j<sizeof sz/sizeof *sz;++j) if (j!=1) MADD(*io,sz[j],1,1);
    return 0;
}
static size_t lut_compute_scratch_bytes(const ModelMeta *meta, const VkllmTensor *dir, int ndir,
                                        const int32_t *c, int hdm, int imax, int gple_dim,
                                        int df_on, int df_feat_w, int df_H, int df_nh_hd, int df_I,
                                        int lut_mode, int lut_prec,
                                        size_t *out_h_cap, size_t *out_b_cap) {
    if (out_h_cap) *out_h_cap = 0u;
    if (out_b_cap) *out_b_cap = 0u;
    if (lut_mode == LUT_MODE_OFF || !c) return 0u;
    int D = c[C_HIDDEN], HC = c[C_HC] > 1 ? c[C_HC] : 1, W = D * HC;
    int R = c[C_HC_RANK] > 0 ? c[C_HC_RANK] : 1;
    int nh = c[C_HEADS], VD = c[C_LIN_NV] * c[C_LIN_DV];
    int MI = c[C_MOE_INTER], SI = c[C_SHARED_INTER], PD = c[C_PLE_DIM];
    int K = c[C_EXPERTS] > 0 ? c[C_TOPK] : 0;
    int max_lut_cols = D;
    int lut_cands[] = {
        2 * D, W, R, nh * hdm, VD, imax, MI, SI, PD, gple_dim,
        df_on ? df_feat_w : 0, df_on ? df_H : 0,
        df_on ? df_nh_hd : 0, df_on ? df_I : 0
    };
    for (size_t ci = 0; ci < sizeof(lut_cands) / sizeof(lut_cands[0]); ci++) {
        if (lut_cands[ci] > max_lut_cols) max_lut_cols = lut_cands[ci];
    }
    int has_tq2 = 0;
    const VkllmHeader *mh = meta ? model_meta_header(meta) : NULL;
    uint32_t tn = mh ? mh->n_tensors : (dir && ndir > 0 ? (uint32_t)ndir : 0u);
    for (uint32_t di = 0; di < tn; di++) {
        const VkllmTensor *t = mh ? model_meta_tensor(meta, di) : &dir[di];
        if (!t) continue;
        if (t->type == WT_TQ2) has_tq2 = 1;
        if (t->ndim >= 2 && t->ndim <= 4) {
            uint64_t tc = t->shape[t->ndim - 1];
            if (tc <= (1u << 20) && (int)tc > max_lut_cols &&
                lut_cpu_route_ex(LUT_MODE_ON, lut_prec, (int)t->type, (int)tc, 1, 1) == 1) {
                max_lut_cols = (int)tc;
            }
        }
    }
    int scratch_act_kind = has_tq2 ? LUT_ACT_TL1 : LUT_ACT_BP4;
    int hoist_cols = W > D ? W : D;
    size_t align32 = 31u;
    size_t h_cap = (lut_act_scratch_bytes_ex(hoist_cols, LUT_HOIST_MAX_T, lut_prec, scratch_act_kind) + 63u) & ~(size_t)63u;
    size_t wide_one = (lut_act_scratch_bytes_ex(max_lut_cols, LUT_MAX_KERNEL_T, lut_prec, scratch_act_kind) + align32) & ~align32;
    size_t b_cap = 2u * wide_one;
    if (K > 0) {
        size_t moe1 = (size_t)(LUT_MAX_KERNEL_T * K + LUT_MAX_KERNEL_T) *
                      ((lut_act_scratch_bytes_ex(D, 1, lut_prec, scratch_act_kind) + align32) & ~align32);
        int dn_w = MI > 0 ? MI : D;
        size_t moe2 = (size_t)(LUT_MAX_KERNEL_T * K) *
                      ((lut_act_scratch_bytes_ex(dn_w, 1, lut_prec, scratch_act_kind) + align32) & ~align32);
        if (SI > 0) moe2 += (lut_act_scratch_bytes_ex(SI, LUT_MAX_KERNEL_T, lut_prec, scratch_act_kind) + align32) & ~align32;
        if (moe1 > b_cap) b_cap = moe1;
        if (moe2 > b_cap) b_cap = moe2;
    }
    b_cap = (b_cap + 63u) & ~(size_t)63u;
    if (out_h_cap) *out_h_cap = h_cap;
    if (out_b_cap) *out_b_cap = b_cap;
    return h_cap + b_cap;
}

static int swa_ring_slots(int window, int has_idx, int qsp, int has_qssd, int loopres, int bcap, int ctx) {
    if (window <= 0 || has_idx || qsp > 0 || has_qssd || loopres || !env_bool_default("VKLLM_SWA_RING", 1))
        return 0;
    int64_t r = ((int64_t)window + (int64_t)bcap + RING_EXTRA + 63) & ~63LL;
    return (r > 0 && r < ctx) ? (int)r : 0;
}

static int kv_frontier_env(int ctx) {
    const char *e = getenv("VKLLM_KV_FRONTIER");
    return kv_biphasic_clamp_frontier(e && *e ? atoi(e) : 0, ctx);
}

int model_memory_estimate(const ModelMeta *meta, const ModelOptions *o,
                          int threads, int gpu_layers, int slots, int prefix,
                          int vision, ModelMemory *m) {
    const VkllmHeader *h = model_meta_header(meta);
    const ModelFileInfo *info = model_meta_info(meta);
    if (!h || !info || !o || !m || o->ctx_len < 1 || o->ctx_len >= INT_MAX/3 ||
        o->batch < 0 || o->batch >= INT_MAX - 1 || threads < 1 || threads > 256 ||
        slots < 1 || slots > 16 || o->kv_type < -1 || o->kv_type > KV_BIPHASIC) return -1;
    memset(m, 0, sizeof *m);
    const int32_t *c = h->cfg;
    const int nl = c[C_LAYERS];
    if (gpu_layers < 0 || gpu_layers > nl) return -1;
    const ModelGgufInfo *gg=model_meta_gguf_info(meta);
    if (gg && (o->draft_gpu_layers || o->batch>1024 || (unsigned)o->ctx_len>gg->context ||
        o->skip_inputs || o->skip_all || o->kv_sparse_pages ||
        (o->kv_ssd && o->kv_ssd[0]) || (o->draft_model && o->draft_model[0]) ||
        (o->control_vector && o->control_vector[0]) || (o->solospec && o->solospec[0]) ||
        !isfinite(o->ram_budget) || o->ram_budget<0)) return -1;
    const int ink = c[C_FAMILY] == FAMILY_INKLING2;
    int gemma = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & 2);
    const int si = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & 8) != 0;
    const int mla = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & 32) != 0;
    const int muse = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & GFLAG_MUSE) != 0;
    const int nemochonk = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & GFLAG_NEMOCHONK) != 0;
    const int scalar_gate = (gg && gg->lfm3) || si;
    if (c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & (8 | GFLAG_NEMOCHONK)) && gpu_layers > 0 && gpu_layers < nl) return -1;
    if (c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & 16) && gpu_layers > 0) return -1;
    int first_share = gemma && c[C_G_KVSHARE] > 0 ? nl - c[C_G_KVSHARE] : nl;
    if (first_share < 1) return -1;
    const int mtp = o->mtp && c[C_MTP_LAYERS] > 0 &&
        model_meta_find(meta, "mtp.pre_fc_norm_embedding.weight") != NULL;
    const int df = o->draft_model && o->draft_model[0];
    const int solo = o->solospec && o->solospec[0];
    const int qssd = o->kv_ssd && o->kv_ssd[0];
    const int qsp = o->kv_sparse_pages < 0 ? 0 : o->kv_sparse_pages > 256 ? 256 : o->kv_sparse_pages;
    int first_gpu = nl - gpu_layers;
    /* gpu_upload expands a shared Gemma suffix to include the earlier owners
       of any KV aliases, even if the selector named fewer layers. */
    if (gpu_layers && first_gpu >= first_share && first_share < nl) {
        for (int l=first_gpu;l<nl;++l) {
            int p=first_share-1;
            while (p>=0 && (h->layer_types[p]==2)!=(h->layer_types[l]==2)) --p;
            if (p<0) return -1;
            if (p<first_gpu) first_gpu=p;
        }
    } else if (gpu_layers && first_share<nl) {
        for (int l=first_share;l<nl;++l) {
            int p=first_share-1;
            while (p>=0 && (h->layer_types[p]==2)!=(h->layer_types[l]==2)) --p;
            if (p<0) return -1;
            if (p<first_gpu) first_gpu=p;
        }
    }
    gpu_layers=nl-first_gpu;
    const int cpu_last = o->gpu_prefill_only ? nl : first_gpu;
    m->mapped = info->file_bytes;
    m->kv_format = o->kv_type < 0 ? KV_F16 : o->kv_type;
    m->kv_auto_bound = o->kv_type < 0 && !o->gpu_prefill_only && !ink;
    m->gpu_layers = gpu_layers; m->prefill_only = o->gpu_prefill_only;
    if (ink) { m->unknown |= MODEL_MEM_INK; m->kv_format = KV_F16; }
    if (df || solo || (o->control_vector && o->control_vector[0])) m->unknown |= MODEL_MEM_SIDECAR;
    if (vision && info->has_vision) m->unknown |= MODEL_MEM_MEDIA;
    if (qssd) m->unknown |= MODEL_MEM_DISK; /* initial full CPU allocation still counted */
    if (gpu_layers) m->unknown |= MODEL_MEM_DEVICE;
    /* Validate dimensions used outside the bounded directory reader. The loader
       forms these products in signed int before promotion in several places. */
    static const int dim[] = {C_ROT_DIM,C_LIN_NK,C_LIN_NV,C_LIN_DK,C_LIN_DV,C_CONV_K,
        C_MOE_INTER,C_SHARED_INTER,C_HC,C_HC_RANK,C_PLE_DIM,C_IDX_HEADS,C_IDX_DIM,
        C_IDX_BUDGET,C_IDX_RATIO,C_INTER};
    for (size_t i = 0; i < sizeof dim / sizeof *dim; ++i)
        if (c[dim[i]] < 0 || c[dim[i]] > INT_MAX / 4) return -1;
    uint64_t D = c[C_HIDDEN], V = c[C_VOCAB], nh = c[C_HEADS], hd = c[C_HEAD_DIM], nkv = c[C_KV_HEADS];
    uint64_t HC = c[C_HC] > 1 ? (uint64_t)c[C_HC] : 1, W = 0;
    MADD(W,D,HC,1);
    uint64_t nk = c[C_LIN_NK], nv = c[C_LIN_NV], dk = c[C_LIN_DK], dv = c[C_LIN_DV], VD = 0, CD = 0;
    MADD(VD,nv,dv,1); MADD(CD,nk,dk,2); MADD(CD,VD,1,1);
    if (gg && gg->lfm2) { CD=3*D; VD=D; }
    if (nemochonk) {
        uint64_t nupd = c[C_HC_RANK] > 0 ? (uint64_t)c[C_HC_RANK] : 3;
        CD = nk * (dk + nupd * dk + nupd * dv);
    }
    uint64_t ZD = (scalar_gate && nh > VD) ? nh : VD;
    if (muse && nh * hd > ZD) ZD = nh * hd;
    int has_vres = 0, gemma_moe_layers = 0;
    uint64_t kvh[MAX_LAYERS], head[MAX_LAYERS], idx[MAX_LAYERS], DI = c[C_INTER];
    for (int l = 0; l < nl; ++l) {
        head[l] = c[C_HEAD_DIM]; kvh[l] = c[C_KV_HEADS];
        const VkllmTensor *t = mem_layer(meta,l,"mlp.gate_proj.weight");
        if (t && t->ndim == 2) DI = mem_max(DI,t->shape[0]);
        if (gemma && c[C_EXPERTS] > 0 && mem_layer(meta,l,"mlp.gate.weight")) gemma_moe_layers++;
        if (mem_layer(meta,l,"self_attn.v_proj.vres_lambda")) has_vres = 1;
        idx[l] = c[C_IDX_HEADS] > 0 &&
            mem_layer(meta,l,"self_attn.indexer.index_qk_proj.weight") != NULL;
        if (idx[l] && (!c[C_IDX_DIM] || !c[C_IDX_RATIO])) return -1;
        if (gemma) {
            t = mem_layer(meta,l,"self_attn.q_proj.weight");
            if (!t || t->ndim != 2 || t->shape[0] % nh || !t->shape[0]) return -1;
            head[l] = t->shape[0] / nh;
            if (l < first_share) {
                t = mem_layer(meta,l,"self_attn.k_proj.weight");
                if (!t || t->ndim != 2 || t->shape[0] % head[l] || !t->shape[0]) return -1;
                kvh[l] = t->shape[0] / head[l];
            } else {
                int p = first_share - 1;
                while (p >= 0 && (h->layer_types[p] == 2) != (h->layer_types[l] == 2)) --p;
                if (p < 0) return -1;
                kvh[l] = kvh[p];
            }
        }
        if (h->layer_types[l]) {
            m->kv_attention=1;
            if (head[l]%64) { m->kv_format=KV_F16; m->kv_auto_bound=0; }
        }
        hd = mem_max(hd,head[l]); nkv = mem_max(nkv,kvh[l]);
    }
    if (!m->kv_attention || o->gpu_prefill_only || mla) {
        m->kv_format=KV_F16; m->kv_auto_bound=0;
    }
    uint64_t B = (uint64_t)(o->batch > SPEC_MAX + 1 ? o->batch : SPEC_MAX + 1);
    if (dk>512 || dv>512 || (gpu_layers && hd>(mla ? 1024 : 512))) return -1;
    if (gpu_layers && !o->gpu_prefill_only && (ink || (c[C_EXPERTS] > 0 && o->moe_prefill_gpu)) && B < 512) B = 512;
    ++B; m->batch_rows = (int)B;
    uint64_t ctx = (uint64_t)o->ctx_len, E = c[C_EXPERTS] > 0 ? (uint64_t)c[C_EXPERTS] : 1;
    uint64_t K = c[C_EXPERTS] > 0 ? (uint64_t)c[C_TOPK] : 0;
    uint64_t IM = mem_max(c[C_MOE_INTER],c[C_SHARED_INTER]), PD = c[C_PLE_DIM];
    uint64_t ih = c[C_IDX_HEADS], id = c[C_IDX_DIM], R = c[C_HC_RANK] > 0 ? (uint64_t)c[C_HC_RANK] : 1;
    uint64_t rat = c[C_IDX_RATIO] > 0 ? (uint64_t)c[C_IDX_RATIO] : 1;
    /* The largest operands below remain within a signed int product at the
       loader sites that do not promote before multiplying. */
    if (hd > INT_MAX / 2 || !nh || nh > INT_MAX / hd / 2 || W > INT_MAX / 4 ||
        CD > INT_MAX || VD > INT_MAX || ZD > INT_MAX || (K + 1) * D > INT_MAX ||
        (K + 1) * IM > INT_MAX / 2 || DI > INT_MAX / 2 || B * (K+1) > INT_MAX ||
        B * E > INT_MAX || B * mem_max(ZD, mem_max(CD, mem_max(R, mem_max(PD, W)))) > INT_MAX ||
        B > INT_MAX/2 || (nv && B>INT_MAX/nv/2) ||
        B * nkv > INT_MAX / hd || B * nh > INT_MAX / hd / 2 ||
        (ih+1) * (id ? id : 1) > (uint64_t)INT_MAX / B) return -1;
    uint64_t qmax = mem_max(2*W,mem_max((K+1)*D,mem_max(PD,mem_max(ZD,
                    mem_max(nh*hd,mem_max(CD,mem_max((K+1)*IM,DI)))))));
    uint64_t wide = 2 * mem_max(DI,(K+1)*IM), qa = 0;
    MADD(qa,B,qmax,1);
    m->scratch = sizeof(Model);
    if (gg) {
        m->converted_weights=gguf_arena_bytes(gg);
        m->format_metadata=gg->metadata_bytes+gg->tokenizer_bytes;
        m->format_parse_workspace=gg->parse_workspace;
    } else {
        MADD(m->scratch,V,sizeof(void *)+sizeof(uint16_t)+1,1);
        MADD(m->scratch,mem_pow2(2*V),sizeof(int32_t),1);
        /* tokenizer header does not expose n_merges; bound from the
           validated native tokenizer extent without reading it. */
        if (h->tok_size > UINT64_MAX - 8) return -1;
        MADD(m->scratch,mem_pow2((h->tok_size/8)*2+2),16,1);
        MADD(m->scratch,V,sizeof(int16_t),1); /* optional SentencePiece table */
        m->temporary = 1u << 16;
    }
    MADD(m->scratch,B,3*W+R+2*D+2*HC,4);
    MADD(m->scratch,mem_max(W,4096),16,1);
    MADD(m->scratch,qa,2,1);
    MADD(m->scratch,XD_ROW(qa/QBLOCK)+64,8,1);
    MADD(m->scratch,B,CD+ZD+VD+(nemochonk ? ((c[C_HC_RANK]>0?(uint64_t)c[C_HC_RANK]:3)+1)*nv : 2*nv)+4*nh*hd+(has_vres?3:2)*nkv*hd,4);
    MADD(m->scratch,B,((ih+1)+(ih?ih:1))*(id?id:1),4);
    MADD(m->scratch,B,(uint64_t)c[C_IDX_BUDGET]+rat+2,4);
    MADD(m->scratch,threads,ctx,8);
    MADD(m->scratch,B,E+1+mem_max((K+1)*D,W)+wide+wide/2+(K+1)*D,4);
    MADD(m->scratch,B,4*(K+1)+(PD?PD:1)+2*W+D+mem_max(2*D,W),4);
    MADD(m->scratch,E,8,1);
    MADD(m->scratch,W,4,1);
    MADD(m->scratch,threads,65536,1);
    MADD(m->scratch,ctx+1,20,1);
    MADD(m->scratch,c[C_ROT_DIM]/2+1,4,1);
    if (gg && gg->lfm3) MADD(m->scratch,c[C_ROT_DIM]/2+1,4,1);
    if (gg && gg->gemma4) MADD(m->scratch,(gg->hd_global>0?gg->hd_global:c[C_HEAD_DIM])/2,4,1);
    MADD(m->scratch,D,SPEC_MAX+1,4);
    if (c[C_EXPERTS] > 0 && !ink) {
        uint64_t jobs = B*K < E ? B*K : E;
        MADD(m->scratch,jobs+2,sizeof(MMJob),1);
    }
    if (gemma && c[C_G_PLE] > 0) {
        uint64_t PW = (uint64_t)nl * c[C_G_PLE];
        MADD(m->scratch,B,PW,8);
        MADD(m->scratch,mem_max(PW,B*c[C_G_PLE]),4,1);
    }
    if (gemma_moe_layers > 0) {
        MADD(m->scratch,(uint64_t)gemma_moe_layers*D,4,1);
    }
    if (mla) {
        const VkllmTensor *tqa = mem_layer(meta, 0, "self_attn.q_a_proj.weight");
        const VkllmTensor *tkb = mem_layer(meta, 0, "self_attn.k_b_proj.weight");
        const VkllmTensor *tvb = mem_layer(meta, 0, "self_attn.v_b_proj.weight");
        uint64_t qr = (tqa && tqa->ndim == 2) ? tqa->shape[0] : 0;
        uint64_t kvr = (tkb && tkb->ndim == 2 && nh > 0) ? (tkb->shape[0] / nh) : 0;
        uint64_t dn = (tkb && tkb->ndim == 2) ? tkb->shape[1] : 0;
        uint64_t vd = (tvb && tvb->ndim == 2 && nh > 0) ? (tvb->shape[0] / nh) : 0;
        uint64_t dr = hd > kvr ? (hd - kvr) : 0;
        MADD(m->scratch, B * nh, dn + dr, 4);
        MADD(m->scratch, B, qr > 0 ? qr : 1, 4);
        MADD(m->scratch, B, kvr + dr, 4);
        MADD(m->scratch, B * nh, dn, 4);
        MADD(m->scratch, B * nh, kvr, 4);
        MADD(m->scratch, B * nh, dr, 4);
        MADD(m->scratch, B * nh, kvr, 4);
        MADD(m->scratch, B * nh, vd, 4);
    }
    if (nemochonk) {
        const VkllmTensor *thr = model_meta_find(meta, "nc.head_read");
        uint64_t ns = (thr && thr->ndim == 1 && thr->shape[0] > 0) ? thr->shape[0] : 3;
        uint64_t lat = c[C_G_PLE] > 0 ? (uint64_t)c[C_G_PLE] : 768;
        uint64_t topk = c[C_IDX_BUDGET] > 0 ? (uint64_t)c[C_IDX_BUDGET] : 2048;
        MADD(m->scratch, B, 2 * ns * D, 4);
        MADD(m->scratch, B, (K + 1) * lat, 4);
        MADD(m->scratch, B, ih ? ih : 1, 4);
        MADD(m->scratch, B, ctx, 4);
        MADD(m->scratch, B, topk + 1, 4);
    }
    {
        int eff_lut_mode = lut_resolve_mode(g_lut_mode);
        int eff_lut_prec = lut_resolve_prec(g_lut_prec);
        size_t lut_bytes = lut_compute_scratch_bytes(
            meta, NULL, 0, c, (int)hd, (int)DI, gemma ? c[C_G_PLE] : 0,
            0, 0, 0, 0, 0, eff_lut_mode, eff_lut_prec, NULL, NULL);
        if (lut_bytes) MADD(m->scratch, lut_bytes, 1, 1);
    }
    const VkllmTensor *cs = model_meta_find(meta,"chat.default_system");
    if (cs && cs->nbytes >= 8 && cs->nbytes < (1u<<20)) MADD(m->scratch,cs->nbytes/8+1,1,1);
    uint64_t snap = 0, spec = o->spec_max > 0 ? (uint64_t)o->spec_max : 4, S = 0, conv = 0, upload_old = 0;
    if (spec > SPEC_MAX) spec = SPEC_MAX;
    if (df) spec = SPEC_MAX; /* block depth and copy-ahead may exceed the CLI proposal depth */
    MADD(S,nv,dk,dv*4);
    MADD(conv,((c[C_CONV_K]>1?(uint64_t)c[C_CONV_K]-1:1)+RING_EXTRA),(gg && gg->lfm2 ? D : CD),4);
    if (ink) {
        int start = c[C_INK_LOOP_START], end = c[C_INK_LOOP_END];
        int np = o->ink_passes > 0 ? o->ink_passes : c[C_INK_PASSES];
        if (start < 0 || end <= start || end > nl || np < 1 || np > INT_MAX/nl) return -1;
        uint64_t visits = (uint64_t)nl + (uint64_t)(np-1)*(end-start);
        if (gpu_layers) MADD(m->device,visits,ctx,4*nkv*hd);
        else MADD(m->kv,visits,ctx,4*nkv*hd);
        /* ink.params contains additional convolution and message-bank shapes. */
    }
    for (int l = 0; !ink && l <= nl; ++l) {
        if (l == nl && !mtp) break;
        if (l == nl && (c[C_HEAD_DIM] % 64) && m->kv_format != KV_F16) return -1;
        const int full = l == nl || h->layer_types[l], owned = l >= nl || l < first_share;
        const int cpu = l < cpu_last || l == nl, dev = l >= first_gpu && l < nl;
        if (full) {
            uint64_t dim = l < nl ? head[l] : (uint64_t)c[C_HEAD_DIM];
            uint64_t heads = l < nl ? kvh[l] : (uint64_t)c[C_KV_HEADS];
            if (dim > INT_MAX/2) return -1;
            uint64_t row = kv_row_bytes(m->kv_format,(int)dim);
            if (owned) {
                int lwin = (l < nl && h->layer_types[l] == 2) ? c[C_WINDOW] : 0;
                int lring = (m->kv_format != KV_BIPHASIC && l < nl && slots <= 1 && g_multi_slot <= 1) ? swa_ring_slots(lwin, (int)idx[l], qsp, qssd, o->loopres, (int)B, (int)ctx) : 0;
                uint64_t lctx = lring > 0 ? (uint64_t)lring : ctx;
                uint64_t fbytes = (m->kv_format == KV_BIPHASIC && l < nl) ? (uint64_t)kv_biphasic_front_bytes((int)heads, (int)dim, kv_frontier_env((int)ctx)) : 0;
                if (cpu) {
                    MADD(m->kv,lctx,heads,2*row);
                    if (fbytes) MADD(m->kv,fbytes,2,1);
                }
                if (dev) {
                    uint64_t full_buf = mem_align(lctx*heads*row + fbytes,256);
                    uint64_t initial = o->kv_initial > 0 && o->kv_initial < (int)lctx ? (uint64_t)o->kv_initial : lctx;
                    MADD(m->device,full_buf,2,1);
                    MADD(m->device_kv_initial,mem_align(initial*heads*row + fbytes,256),2,1);
                    if (initial < lctx) upload_old = mem_max(upload_old,2*full_buf);
                }
                MADD(snap,lctx,heads,2*row); /* host snapshot owns a copy even for GPU layers */
                if (fbytes) MADD(snap,fbytes,2,1);
            }
            if (l < nl && idx[l]) {
                uint64_t elems = rat+RING_EXTRA+ctx/rat+1;
                if (cpu) MADD(m->kv,elems,id,4);
                if (dev) MADD(m->device,elems+B,id,4);
                MADD(snap,elems+(dev?B:0),id,4);
            }
            if (l < nl && cpu && owned && (qsp || qssd)) {
                if (heads > (uint64_t)INT_MAX/row/(2u*KV_PAGE_TOKENS)) return -1;
                uint64_t pages=(ctx+15)/16;
                MADD(m->kv,pages,2,1);
                if (qsp) {
                    MADD(m->kv,heads,pages,8*dim);
                    MADD(snap,heads,pages,8*dim);
                }
            }
        } else {
            if (cpu) { MADD(m->recurrent,S,1,1); MADD(m->recurrent,conv,1,1); }
            if (cpu && (mtp || df || solo)) MADD(m->undo,S,spec,1);
            if (dev) {
                MADD(m->device,mem_align(S,256),1+(info->has_mtp||df?SPEC_MAX:0),1);
                MADD(m->device,mem_align(conv,256),1,1);
            }
            MADD(snap,S,1,1); MADD(snap,conv,1,1);
        }
    }
    if (qsp && !ink) {
        MADD(m->scratch,16u*(9u+qsp)+1,4,1);
        MADD(m->scratch,(ctx+15)/16,4,1);
    }
    if (mtp) {
        MADD(m->scratch,ctx+1,12,1);
        MADD(m->scratch,W,SPEC_MAX+2,4);
        MADD(m->scratch,V+W,4,1);
        MADD(snap,ctx+1,12,1); MADD(snap,W,4,1);
    }
    uint64_t engram = 0;
    if (c[C_PLE_LAYER] >= 0) {
        if (c[C_PLE_LAYER]>=nl || c[C_PLE_CONV_K]<1 || c[C_NGRAM]<2 ||
            c[C_NGRAM]>8 || c[C_HEADS_PER_NGRAM]<1) return -1;
        uint64_t nheads=(uint64_t)(c[C_NGRAM]-1)*c[C_HEADS_PER_NGRAM];
        uint64_t nslot=(uint64_t)(c[C_PLE_CONV_K]-1)*c[C_NGRAM]+RING_EXTRA;
        if (nheads>64 || (uint64_t)c[C_PLE_DIM]<nheads || nslot>INT_MAX) return -1;
        const VkllmTensor *et = mem_layer(meta,c[C_PLE_LAYER],"ple.engram.weight");
        if (et) engram = et->nbytes;
        uint64_t ring=0;
        MADD(ring,nslot,W,4);
        MADD(m->recurrent,ring,1,1); MADD(snap,ring,1,1);
    }
    /* Prefetch warms the original mapping; never add a second 'weight malloc'.
       Charge the complete eligible mapping or the loader's explicit decimal cap
       plus conservative per-descriptor page boundary slack below that cap. */
    if (engram > m->mapped) return -1;
    if (!o->engram_direct) MADD(m->cache,engram,1,1);
    if (o->preload) {
        uint64_t pre = m->mapped - engram;
        if (o->ram_budget > 0 && o->ram_budget < (double)pre/1e9) {
            uint64_t bounded = (uint64_t)(o->ram_budget*1e9);
            MADD(bounded,h->n_tensors,8192,1);
            if (bounded < pre) pre = bounded;
        }
        MADD(m->cache,pre,1,1);
    }
    /* Lossless GGUF conversion/validation actually walks source weights
       even without requested prefetch. Charge the mapped source once as a
       conservative overlap bound with conversion and optional CPU repack;
       this is not RSS and the OS can reclaim those file-backed pages. */
    if (gg && m->cache<m->mapped) m->cache=m->mapped;
    /* Screening tables plus the per-row candidate workspace. */
    const VkllmTensor *head_t = model_meta_find(meta,"lm_head.weight");
    if (!head_t) head_t = model_meta_find(meta,"embed_tokens.weight");
    if (!head_t) return -1;
    int head_bt = weight_rp_base((int)head_t->type);
    if (o->fast_scores && (V >= 32768 || o->fast_scores == 2) && (D % QBLOCK) == 0 && head_t->shape[0] >= V &&
        (head_bt == WT_F32 || head_bt == WT_Q8 || head_bt == WT_Q4 || head_bt == WT_Q3 ||
         head_bt == WT_IQ4NL || head_bt == WT_KF4 || head_bt == WT_TQ2 ||
         head_bt == WT_GG_Q4_K || head_bt == WT_GG_Q6_K)) {
        uint64_t nt = (V+H2_ROWS-1)/H2_ROWS+1, C = V>=4096 ? 1024 : V/8;
        MADD(m->head_index,V,qmat_row_bytes(WT_Q2,(int)D),1);
        m->head_index = mem_align(m->head_index,2u<<20);
        MADD(m->head_index,nt,HEAD_NT,8*(C+1));
        MADD(m->head_index,nt,C,8);
        MADD(m->head_index,HEAD_NT,C,4);
        MADD(m->head_index,V/8+1+4*DX_MAX,1,1);
        uint64_t build = 0; MADD(build,threads,D,4);
        m->temporary = mem_max(m->temporary,build);
        MADD(snap,V/8+1+4*DX_MAX,1,1);
    }
#if defined(__x86_64__) || defined(_M_X64)
    const VkllmTensor *packed[8192] = {0};
    m->kernel_repack = o->repack && !ink;
#endif
    uint64_t skip_rows=0,skip_cols=0;
    for (uint32_t i=0; i<h->n_tensors; ++i) {
        const VkllmTensor *t = model_meta_tensor(meta,i);
        const char *tail = t->name;
        if (t->type==WT_Q8A64 && (gpu_layers || o->gpu_prefill_only || o->draft_gpu_layers>0)) return -1;
        int l = mem_layer_name(t->name,&tail);
        if (o->skip_inputs>0 && l>=0 && l<nl && t->ndim==2 &&
            (!strcmp(tail,"cols.attn_in") || !strcmp(tail,"cols.attn_out") ||
             !strcmp(tail,"cols.gate_up") || !strcmp(tail,"cols.down"))) {
            if (t->shape[1]%QBLOCK) return -1;
            skip_rows=mem_max(skip_rows,t->shape[0]); skip_cols=mem_max(skip_cols,t->shape[1]);
        }
        if (gpu_layers && l >= first_gpu && l < nl &&
            !strstr(tail,".ple.") && strncmp(tail,"ple.",4) && strncmp(tail,"cols.",5) &&
            !(gemma && l >= first_share &&
              (!strcmp(tail,"self_attn.k_proj.weight") || !strcmp(tail,"self_attn.v_proj.weight") ||
               !strcmp(tail,"self_attn.k_norm.weight"))) &&
            (strncmp(tail,"mlp.experts.",12) ||
             (o->gpu_experts != 0 && (o->gpu_experts < 0 || l >= nl-o->gpu_experts)))) {
            /* File-backed packed bytes are an estimate for a GPU upload, not
               Vulkan's assigned size: repartition, scales and alignment differ. */
            MADD(m->device,mem_align(t->nbytes,256),1,1);
        }
#if defined(__x86_64__) || defined(_M_X64)
        int rp_dense = m->kernel_repack && !((l >= 0 && (l >= cpu_last || l >= nl)) || (l == -1 && !mtp));
        int ex_tail = !strcmp(tail,"mlp.experts.gate_up_proj") ||
                      !strcmp(tail,"mlp.experts.down_proj") ||
                      !strcmp(tail,"mlp.experts.gate_up_proj.weight") ||
                      !strcmp(tail,"mlp.experts.down_proj.weight");
        int ex_whole_gpu = gpu_layers && l >= first_gpu && o->gpu_experts != 0 &&
                           (o->gpu_experts > 0 ? l >= nl-o->gpu_experts : o->gpu_expert_cache == 0);
        int rp_ex = o->repack_experts && !ink && ex_tail &&
                    ((l >= 0 && l < nl && !ex_whole_gpu) || (l == -1 && mtp));
        if ((!rp_dense && !rp_ex) ||
            (rp_ex ? (t->ndim < 2 || t->ndim > 4) : (t->ndim != 2)) ||
            (t->type != WT_Q8 && t->type != WT_Q4 && t->type != WT_KF4)) continue;
        uint64_t cols = t->shape[t->ndim - 1];
        uint64_t rows = 1;
        for (uint32_t d = 0; d + 1 < t->ndim; d++) {
            if (!t->shape[d] || rows > UINT64_MAX / t->shape[d]) { rows = 0; break; }
            rows *= t->shape[d];
        }
        if (cols < 256 || cols > INT_MAX || (cols % 256) != 0 || rows < 4) continue;
        if (!rp_ex) {
            if (l >= -1) {
                if (!mem_repack_match(tail) ||
                    (gemma && l >= first_share && (!strcmp(tail,"self_attn.k_proj.weight") ||
                                                   !strcmp(tail,"self_attn.v_proj.weight")))) continue;
            } else if (!(HC > 1 && (!strcmp(tail,"hyper_connection_mixer.input_mix_weight_down.weight") ||
                      !strcmp(tail,"hyper_connection_mixer.input_mix_weight_up.weight"))) &&
                      !(gemma && !strcmp(tail,"per_layer_model_projection.weight"))) continue;
        }
        size_t j = (size_t)((t->offset>>6) ^ cols ^ t->type) & 8191;
        unsigned steps=0;
        while (packed[j] && (packed[j]->offset != t->offset || packed[j]->type != t->type ||
                             packed[j]->shape[packed[j]->ndim - 1] != cols)) {
            if (++steps>=8192) return -1;
            j=(j+1)&8191;
        }
        if (packed[j]) continue;
        packed[j] = t;
        uint64_t bytes=0;
        MADD(bytes,rows&~UINT64_C(3),qmat_row_bytes(t->type,(int)cols),1);
        MADD(m->repack_payload,bytes,1,1);
        MADD(m->repack,bytes >= (2u<<20) ? mem_align(bytes,2u<<20) : bytes,1,1);
#endif
    }
    if (skip_rows>INT_MAX || skip_cols>INT_MAX) return -1;
    MADD(m->scratch,skip_rows,SPEC_MAX+3,4);
    MADD(m->scratch,skip_cols,SPEC_MAX+1,4u*(1u+threads));
    if (!m->repack) m->kernel_repack = 0;
    if (gpu_layers) {
        /* Device scratch mostly overlaps the CPU batch layout in purpose, not
           storage. Count aligned upload/state and a conservative separate arena.
           Exact driver requirements and device-local versus host-visible heap
           choice stay unknown; this is not an incremental heap fit verdict. */
        uint64_t general = 0, io=0;
        MADD(general,B,3*W+R+2*D+2*HC+CD+2*VD+2*nv+4*nh*hd+2*nkv*hd,4);
        MADD(general,B,4*(K+1)*D+2*wide+E+2*(ctx/rat+1),4);
        MADD(general,ctx+1,12,1);
        MADD(m->device,mem_align(general,256),1,1);
        if (o->gpu_head!=0 && !ink && !o->gpu_prefill_only &&
            mem_device_head(meta,head_t,V,D,HC,W,&m->device,&io)) return -1;
        if (o->gpu_expert_cache!=0 && c[C_EXPERTS]>0 && o->moe_prefill_gpu)
            MADD(m->device,B,K*D,4); /* xg rows, independent of shared Vulkan arena */
        if (o->gpu_expert_cache > 0) MADD(m->device,(uint64_t)o->gpu_expert_cache,1u<<20,1);
        if (o->gpu_expert_cache < 0 && c[C_EXPERTS] > 0) m->unknown |= MODEL_MEM_DEVICE;
        MADD(io,B,W+2*D+2*mem_max(K,1)*(nl+1),4);
        MADD(io,B+1,12,1);
        MADD(m->staging,mem_align(io,256),1,1);
        m->device_growth = upload_old;
        /* All state is counted once at full context. initial_KV is only its
           otherwise identical lower-capacity subset (not a second allocation). */
    }
    if (!ink && !qssd && (prefix || solo)) {
        MADD(snap,ctx,20,1);
        m->snapshot_payload = snap;
        uint64_t cap = snap;
        MADD(cap,snap/2+65536+sizeof(ModelSnap),1,1);
        /* old+new prefix snapshots coexist even for one slot; a proposal
           snapshot can coexist with both. Preserve a realloc overlap. */
        m->snapshot_copies=(prefix?(2+(slots>1?slots:0)):0)+(solo?1:0);
        MADD(m->snapshots,cap,m->snapshot_copies,1);
        if (prefix) MADD(m->snapshots,ctx,4u*(2u+(slots>1?slots:0)),1);
        m->temporary = mem_max(m->temporary,cap);
    }
    /* Upper bound for exact-prefix replay, including one staged replacement.
       A scoped server may use none of this optional capacity. */
    if (prefix) MADD(m->snapshots,SRV_SPANS+1,SRV_SPAN_BYTES,1);
    uint64_t req=0;
    MADD(req,V,4+1+8,1); /* target logits, per-request seen, worst ordinary Cand storage */
    if (mtp || df || solo) MADD(req,V,SPEC_MAX+1,4);
    if (solo) {
        uint64_t simultaneous=req;
        MADD(simultaneous,m->temporary,1,1);
        m->temporary=simultaneous;
    } else m->temporary = mem_max(m->temporary,req);
    MADD(m->host_peak,m->cache,1,1); MADD(m->host_peak,m->repack,1,1);
    MADD(m->host_peak,m->head_index,1,1); MADD(m->host_peak,m->kv,1,1);
    MADD(m->host_peak,m->recurrent,1,1); MADD(m->host_peak,m->undo,1,1);
    MADD(m->host_peak,m->scratch,1,1); MADD(m->host_peak,m->snapshots,1,1);
    MADD(m->host_peak,m->temporary,1,1); MADD(m->host_peak,m->staging,1,1);
    if (gg) {
        MADD(m->host_peak,m->converted_weights,1,1);
        MADD(m->host_peak,m->format_metadata,1,1);
        uint64_t parse_peak=m->mapped;
        MADD(parse_peak,m->format_metadata,1,1);
        MADD(parse_peak,m->format_parse_workspace,1,1);
        m->host_peak=mem_max(m->host_peak,parse_peak);
    }
    if (m->host_peak > SIZE_MAX || m->device > SIZE_MAX) return -1;
    return 0;
}

int model_memory_dflash(const ModelMeta *target, const char *path,
                        ModelOptions *o, int threads, ModelMemory *m) {
    const VkllmHeader *th = model_meta_header(target);
    if (!th || !path || !*path || !o || !m || threads < 1 || threads > 256) return 1;
    if (o->ctx_len<1 || o->ctx_len>=INT_MAX/3 || o->batch<0 ||
        o->batch>=INT_MAX-1 || m->batch_rows<SPEC_MAX+2) return -1;
    FILE *f = fopen_utf8(path,"rb");
    if (!f) return 1;
    VkllmHeader h;
    size_t n = fread(&h,1,sizeof h,f);
    fclose(f);
    if (n < 8 || memcmp(h.magic,"DFLASH1\0",8)) return 1;
    if (n < sizeof h || h.version < 1 || h.version > VKLLM_VERSION) return -1;
    uint64_t extent = file_size_utf8(path);
    if (df_header_check(th->cfg,&h,extent)) return -1;
    const int32_t *c=h.cfg;
    uint64_t H=c[0], R=c[6]<16?16:(uint64_t)c[6], V=c[23], ctx=o->ctx_len;
    uint64_t B=m->batch_rows, kv=(uint64_t)c[3]*c[4], D=H;
    uint64_t fq=(uint64_t)c[8]*D, qr=(uint64_t)c[2]*c[4];
    uint64_t conv=(uint64_t)c[19]*(H/(c[20]?c[20]:1));
    /* df_load and df_conv_prepare use the signed forms of these widths. */
    if (fq>INT_MAX || qr>INT_MAX || kv>INT_MAX || c[19]>INT_MAX/2 || conv>INT_MAX/2)
        return -1;
    uint64_t Q=mem_max(fq,mem_max(H,mem_max(qr,mem_max(2ull*c[5],c[17]))));
    uint64_t bytes=0, P=0, qa=0;
    MADD(qa,B,Q,1);
    if (qa>SIZE_MAX || qa/32 > (SIZE_MAX-64)/2) return -1;
    MADD(P,c[1],ctx,4*kv); MADD(bytes,P,1,1);
    MADD(bytes,B,fq+D,4); MADD(bytes,qa,1,1);
    /* XD_ROW is measured in floats. Keep the full K/V reservation above
       conservative for optional CPU draft rings and their snapshots. */
    MADD(bytes,XD_ROW((size_t)qa/QBLOCK)+64,4,1);
    MADD(bytes,16,H,4); MADD(bytes,R,3*H+2ull*c[2]*c[4]+2*kv+3ull*c[5]+mem_max(c[17],1),4);
    MADD(bytes,R,2*conv,4);
    MADD(bytes,R-1,V,4); MADD(bytes,mem_max(c[17],1),8,1);
    MADD(bytes,threads,ctx+R+1,4); MADD(bytes,(c[25]?c[25]:c[4])/2+1,4,1);
    m->draft_mapped=extent; m->draft=bytes;
    MADD(m->host_peak,bytes,1,1);
    {
        int eff_lut_mode = lut_resolve_mode(g_lut_mode);
        int eff_lut_prec = lut_resolve_prec(g_lut_prec);
        if (eff_lut_mode != LUT_MODE_OFF) {
            const int32_t *tc = th->cfg;
            int gemma = tc[C_FAMILY] == FAMILY_LLAMA && (tc[C_G_FLAGS] & 2);
            int thdm = tc[C_HEAD_DIM], timax = tc[C_INTER];
            for (int l = 0; l < tc[C_LAYERS]; ++l) {
                const VkllmTensor *t = mem_layer(target, l, "mlp.gate_proj.weight");
                if (t && t->ndim == 2 && (int)t->shape[0] > timax) timax = (int)t->shape[0];
                if (gemma) {
                    t = mem_layer(target, l, "self_attn.q_proj.weight");
                    if (t && t->ndim == 2 && tc[C_HEADS] > 0) {
                        int lhd = (int)(t->shape[0] / (uint64_t)tc[C_HEADS]);
                        if (lhd > thdm) thdm = lhd;
                    }
                }
            }
            size_t base_lut = lut_compute_scratch_bytes(
                target, NULL, 0, tc, thdm, timax, gemma ? tc[C_G_PLE] : 0,
                0, 0, 0, 0, 0, eff_lut_mode, eff_lut_prec, NULL, NULL);
            size_t df_lut = lut_compute_scratch_bytes(
                target, NULL, 0, tc, thdm, timax, gemma ? tc[C_G_PLE] : 0,
                1, (int)fq, (int)H, (int)qr, c[5], eff_lut_mode, eff_lut_prec, NULL, NULL);
            if (df_lut > base_lut) {
                size_t delta_lut = df_lut - base_lut;
                MADD(m->scratch, delta_lut, 1, 1);
                MADD(m->host_peak, delta_lut, 1, 1);
            }
        }
    }
    /* DFlash state can be serialized into each live retained prefix copy. */
    if (m->snapshot_copies) {
        uint64_t copies=(uint64_t)m->snapshot_copies, dp=P;
        MADD(dp,P/2+1,1,1);
        MADD(m->snapshot_payload,P,1,1);
        MADD(m->snapshots,dp,copies,1);
        MADD(m->host_peak,dp,copies+1,1);
    }
    /* This estimate covers CPU retained buffers; metadata-only directory
       validation of a DFlash sidecar is unavailable here. */
    return m->host_peak>SIZE_MAX?-1:0;
}
#undef MADD
#define AF(n) (float *)rm_aligned(m,RM_SCRATCH,sizeof(float) * (size_t)(n))
static void alloc_layer_state(Model *m, Layer *L, int spec) {
    int ctx = m->ctx, nkv = L->nkv;
    L->kv_row = kv_row_bytes(m->kvt, L->hd);
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = m->nemochonk ? (nk * (dk + m->nc_gdp_nupd * dk + m->nc_gdp_nupd * dv)) : (2 * nk * dk + nv * dv);
    int id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    if (L->gpu) return;   /* lives in GPU memory */
    if (L->full && L->kv_src >= 0) {   /* Gemma 4: the cache of an earlier layer */
        L->kc = m->layers[L->kv_src].kc; L->vc = m->layers[L->kv_src].vc;
    } else if (L->full) {
        int lctx = L->kv_ring > 0 ? L->kv_ring : ctx;
        size_t half_b = (size_t)lctx * nkv * L->kv_row +
                        (m->kvt == KV_BIPHASIC && m->kv_frontier > 0 ? kv_biphasic_front_bytes(nkv, L->hd, m->kv_frontier) : 0);
        L->kc = (uint8_t *)rm_aligned(m,RM_KV,half_b);
        L->vc = (uint8_t *)rm_aligned(m,RM_KV,half_b);
        if (L->has_idx) {
            /* Retained index and page envelopes follow the same KV ownership
               as model_memory_estimate. They are not reusable scratch. */
            L->idx_raw = rm_aligned(m,RM_KV,sizeof(float) * (size_t)idx_slots(m) * id);
            L->idx_comp = rm_aligned(m,RM_KV,sizeof(float) * (size_t)(ctx / ratio + 1) * id);
        }
        {   /* Task 4.6.1: page envelopes and paging bookkeeping (main layers only: the MTP
               layer keeps its dense cache in RAM) */
            int lr = (int)(L - m->layers);
            if (lr >= 0 && lr < m->c[C_LAYERS] && (m->qsp > 0 || m->qssd)) {
                L->qpb = 2 * KV_PAGE_TOKENS * nkv * L->kv_row;
                L->pfill = (uint8_t *)calloc(1, (size_t)m->qnbl);
                L->res = (uint8_t *)calloc(1, (size_t)m->qnbl);
                if (L->pfill) rm_count(m,RM_KV,(size_t)m->qnbl);
                if (L->res) rm_count(m,RM_KV,(size_t)m->qnbl);
                if (m->qsp > 0) {
                    size_t envelope=sizeof(float) * (size_t)nkv * m->qnbl * L->hd;
                    L->kmin = rm_aligned(m,RM_KV,envelope);
                    L->kmax = rm_aligned(m,RM_KV,envelope);
                }
            }
        }
    } else {
        if (L->short_conv) CD=m->c[C_HIDDEN];
        L->conv_ring = (float *)rm_aligned(m,RM_CONV,sizeof(float) * (size_t)conv_slots(m) * CD);
        if (L->short_conv) return;
        L->S = (float *)rm_aligned(m,RM_STATE,sizeof(float) * (size_t)nv * dk * dv);
        if (spec) L->S_snap = (float *)rm_aligned(m,RM_UNDO,sizeof(float) * undo_elements(m, m->spec_cap));
    }
}

/* The key/value cache format. Auto: the most precise one whose cache stays under 30% of the GPU memory the planner may use (25% of the
   free RAM without a GPU), so a long context does not push the dense weights and the hot-expert cache out of VRAM. gpu: the opened GPU or NULL. */
static void kv_pick(Model *m, const ModelOptions *opt, const Gpu *gpu) {
    int nfull = 0, hd = m->c[C_HEAD_DIM], bad = 0;
    int wf = kv_frontier_env(m->ctx);
    double elems[4] = {0, 0, 0, 0};   /* bytes of the cache at full context for f16 / q8 / q4 / biphasic */
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const Layer *L = &m->layers[l];
        if (!L->full) continue;
        nfull++;
        if (L->hd % 64) bad = 1;
        if (L->kv_src >= 0) continue;   /* shares the cache of an earlier layer */
        int lctx = L->kv_ring > 0 ? L->kv_ring : m->ctx;
        for (int t = 0; t < 3; t++) elems[t] += 2.0 * L->nkv * (double)lctx * kv_row_bytes(t, L->hd);
        elems[3] += 2.0 * ((double)m->ctx * L->nkv * kv_row_bytes(KV_BIPHASIC, L->hd) +
                           (double)kv_biphasic_front_bytes(L->nkv, L->hd, wf));
    }
    m->kvt = KV_F16; m->kv_auto = 0; m->kv_frontier = 0;
    int biph_ok = !m->ink && !m->mla && !m->qsp && !m->qssd && !opt->gpu_prefill_only && nfull > 0 && !bad;
    if (m->ink || !nfull || bad) {
        m->kv_row = kv_row_bytes(KV_F16, hd);
        for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(KV_F16, m->layers[l].hd);
        m->kv_gb = m->ink ? 0 : elems[0] / 1e9; m->kv_f16_gb = m->kv_gb;
        if (opt->kv_type > 0) fprintf(stderr, "note: kv_type %s is not available for this model (%s); using f16\n",
                                      opt->kv_type == 1 ? "q8" : opt->kv_type == 2 ? "q4" : opt->kv_type == KV_Q8_HAD ? "q8_had" : "biphasic",
                                      m->ink ? "Inkling-2" : bad ? "head size not a multiple of 64" : "no attention layers");
        return;
    }
    double gb[5];
    for (int t = 0; t < 4; t++) gb[t] = elems[t] / 1e9;
    gb[KV_Q8_HAD] = gb[KV_Q8];
    if (opt->kv_type >= 0) {
        int want = opt->kv_type > KV_Q8_HAD ? KV_Q8_HAD : opt->kv_type;
        if (want == KV_BIPHASIC && !biph_ok) {
            fprintf(stderr, "note: kv_type biphasic is not available for this model/mode; using f16\n");
            want = KV_F16;
        }
        if (want == KV_Q8_HAD && (m->ink || m->mla || opt->gpu_prefill_only || bad)) {
            fprintf(stderr, "note: kv_type q8_had is not available for this model/mode; using f16\n");
            want = KV_F16;
        }
        m->kvt = want;
    } else {
        uint64_t usable = gpu ? gpu_usable_bytes(gpu) : 0;
        double limit = usable ? 0.30 * (double)usable : 0.25 * (double)(sys_ram_avail() ? sys_ram_avail() : sys_ram_total() / 2);
        m->kv_auto = 1;
        m->kvt = limit <= 0 || gb[0] * 1e9 <= limit ? KV_F16 : gb[1] * 1e9 <= limit ? KV_Q8 : KV_Q4;
        if (m->kvt == KV_F16 && usable > 0 && usable <= (12ull << 30) &&
            !opt->gpu_prefill_only && !m->qsp && !m->qssd && env_bool_default("VKLLM_KV_AUTO_Q8", 1)) {
            int gqa_f16 = env_bool_default("VKLLM_GQA_DECODE", 0);
            double kv_saved = elems[0] - elems[1];
            double min_save = (m->c[C_EXPERTS] > 0 ? 256.0 : 128.0) * 1024.0 * 1024.0;
            double total_need = (double)m->mf.size + elems[0] + 512.0 * 1024.0 * 1024.0;
            if (!gqa_f16 && kv_saved >= min_save && total_need > 0.70 * (double)usable &&
                (limit <= 0 || elems[1] <= limit)) {
                m->kvt = KV_Q8;
            }
        }
        if (biph_ok && env_bool_default("VKLLM_KV_BIPHASIC", 1) &&
            (m->ctx >= 65536 || (limit > 0 && elems[1] > limit && elems[3] <= limit))) {
            m->kvt = KV_BIPHASIC;
        }
    }
    if (m->kvt == KV_BIPHASIC) {
        m->kv_frontier = wf;
        for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_ring = 0;
    }
    m->kv_row = kv_row_bytes(m->kvt, hd); m->kv_gb = gb[m->kvt]; m->kv_f16_gb = gb[0];
    for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(m->kvt, m->layers[l].hd);
}

/* Native v3 is an explicit CPU artifact, not a metadata/Auto format upgrade.
   Bounded directory checks run on the actual mapping before tokenizer, tensor
   pointers, GPU/device discovery, or other runtime buffers are initialized.
   JSON is inspection-only; no backend or byte extent comes from its claims. */
enum { DP_MAX_TENSORS = 8192, DP_MAX_JSON = 4 << 20, DP_MARK_BYTES = 24 };

static uint64_t dp_le(const uint8_t *p, unsigned n) {
    uint64_t v = 0;
    for (unsigned i=0;i<n;i++) v |= (uint64_t)p[i] << (8*i);
    return v;
}
static int dp_by_name(const void *a, const void *b) {
    const VkllmTensor *ta=*(const VkllmTensor *const *)a, *tb=*(const VkllmTensor *const *)b;
    return strcmp(ta->name,tb->name);
}
static int dp_by_offset(const void *a, const void *b) {
    const VkllmTensor *ta=*(const VkllmTensor *const *)a, *tb=*(const VkllmTensor *const *)b;
    return (ta->offset>tb->offset)-(ta->offset<tb->offset);
}
static int dp_row_extent(const VkllmTensor *t) {
    if (t->ndim>4 || t->type>WT_MXFP4 || t->type==WT_Q2) return 0;
    if (t->type==WT_Q8A64 && t->ndim!=2) return 0;
    for (unsigned j=t->ndim;j<4;j++) if (t->shape[j]) return 0;
    uint64_t rows=1, cols=t->ndim ? t->shape[t->ndim-1] : 1;
    if (!cols || cols>INT_MAX || cols>SIZE_MAX/8) return 0;
    if (t->type!=WT_F32 && t->type!=WT_F16 && t->type!=WT_I64) {
        if (!t->ndim || cols%QBLOCK) return 0;
        if ((t->type==WT_Q3 || t->type==WT_Q2A || t->type==WT_EXL3) && cols%(8*QBLOCK)) return 0;
    }
    for (unsigned j=0;j+1<t->ndim;j++) {
        if (!t->shape[j] || t->shape[j]>(uint64_t)INT_MAX || t->shape[j]>(uint64_t)INT64_MAX/rows) return 0;
        rows*=t->shape[j];
    }
    if (t->type==WT_EXL3) {
        if (!rows || (rows % 128) != 0 || (t->nbytes % rows) != 0) return 0;
        return exl3_k2_from_row_bytes((size_t)(t->nbytes / rows), (int)cols) > 0;
    }
    uint64_t rb=qmat_row_bytes((int)t->type,(int)cols);
    return rb && rows<=UINT64_MAX/rb && rows*rb==t->nbytes;
}
static int dp_name(const char *s) {
    const char *e=memchr(s,0,96);
    if (!e || e==s) return 0;
    for (const char *p=s;p<e;p++) if ((unsigned char)*p<32 || (unsigned char)*p>126) return 0;
    for (const char *p=e+1;p<s+96;p++) if (*p) return 0;
    return 1;
}
static int dp_q2a_role(const char *n, int layers) {
    if (strncmp(n,"layers.",7)) return 0;
    const char *p=n+7;
    int l=0, digits=0;
    if (*p<'1' || *p>'9') return 0;
    while (*p>='0' && *p<='9' && digits<3) { l=l*10+*p++-'0';digits++; }
    return l>=2 && l<layers-2 &&
        (!strcmp(p,".mlp.gate_proj.weight") || !strcmp(p,".mlp.up_proj.weight"));
}
static int dp_matrix(const Model *m, const char *name, int rows, int cols, int optional) {
    const VkllmTensor *t=find_tensor(m,name);
    return t ? t->ndim==2 && t->shape[0]==(uint64_t)rows && t->shape[1]==(uint64_t)cols &&
               t->type!=WT_F16 && t->type!=WT_I64 : optional;
}
static int dp_float(const Model *m, const char *name, uint64_t count, int optional) {
    const VkllmTensor *t=find_tensor(m,name);
    return t ? t->type==WT_F32 && t->nbytes==count*sizeof(float) : optional;
}
static int dp_layer(const Model *m, const char *pre, int full, int qrows) {
    char n[96];
    const int32_t *c=m->c;
    int d=c[C_HIDDEN], i=c[C_INTER], hd=c[C_HEAD_DIM], nkv=c[C_KV_HEADS], nh=c[C_HEADS];
#define DP_M(s,r,w) do { snprintf(n,sizeof n,"%s%s",pre,s); if(!dp_matrix(m,n,r,w,0)) return 0; } while(0)
#define DP_F(s,e,o) do { snprintf(n,sizeof n,"%s%s",pre,s); if(!dp_float(m,n,e,o)) return 0; } while(0)
    DP_F("input_layernorm.weight",d,0); DP_F("post_attention_layernorm.weight",d,0);
    DP_M("mlp.gate_proj.weight",i,d); DP_M("mlp.up_proj.weight",i,d); DP_M("mlp.down_proj.weight",d,i);
    DP_F("mlp.gate_proj.bias",i,1); DP_F("mlp.up_proj.bias",i,1); DP_F("mlp.down_proj.bias",d,1);
    if (full) {
        int kv=nkv*hd;
        DP_M("self_attn.q_proj.weight",qrows,d); DP_M("self_attn.k_proj.weight",kv,d);
        DP_M("self_attn.v_proj.weight",kv,d); DP_M("self_attn.o_proj.weight",d,nh*hd);
        DP_F("self_attn.q_proj.bias",qrows,1); DP_F("self_attn.k_proj.bias",kv,1);
        DP_F("self_attn.v_proj.bias",kv,1); DP_F("self_attn.o_proj.bias",d,1);
        DP_F("self_attn.q_norm.weight",hd,1); DP_F("self_attn.k_norm.weight",hd,1);
    } else {
        int nk=c[C_LIN_NK], nv=c[C_LIN_NV], dk=c[C_LIN_DK], dv=c[C_LIN_DV], k=c[C_CONV_K];
        if (nk<1 || nk>256 || nv<nk || nv>256 || nv%nk || dk<1 || dk>512 || dv<1 || dv>512 || k<1 || k>64) return 0;
        int vd=nv*dv, cd=2*nk*dk+vd;
        DP_M("linear_attn.in_proj_qkv.weight",cd,d); DP_M("linear_attn.in_proj_z.weight",vd,d);
        DP_M("linear_attn.in_proj_b.weight",nv,d); DP_M("linear_attn.in_proj_a.weight",nv,d);
        DP_M("linear_attn.out_proj.weight",d,vd); DP_F("linear_attn.conv1d.weight",(uint64_t)cd*k,0);
        DP_F("linear_attn.A_log",nv,0); DP_F("linear_attn.dt_bias",nv,0); DP_F("linear_attn.norm.weight",dv,0);
    }
#undef DP_M
#undef DP_F
    return 1;
}
/* The native tokenizer itself is legacy. Validate the embedded wire before
   it allocates or advances pointers, without changing v1/v2 parsing behavior. */
static int dp_tokenizer(const uint8_t *b, size_t n, unsigned vocab) {
    if (n<12) return 0;
    uint32_t nv=(uint32_t)dp_le(b,4);
    if (!nv || nv>vocab) return 0;   /* padded decoder vocab is legal */
    b+=4;n-=4;
    for (uint32_t j=0;j<nv;j++) {
        if (n<2) return 0;
        size_t piece=(size_t)dp_le(b,2);
        b+=2;n-=2;
        if (piece>n) return 0;
        b+=piece;n-=piece;
    }
    if (n<4) return 0;
    uint32_t merges=(uint32_t)dp_le(b,4);
    b+=4;n-=4;
    if (merges>(1u<<20) || merges>n/8) return 0;
    for (uint32_t j=0;j<merges;j++,b+=8,n-=8)
        if (dp_le(b,4)>=nv || dp_le(b+4,4)>=nv) return 0;
    if (n<4) return 0;
    uint32_t specials=(uint32_t)dp_le(b,4);
    b+=4;n-=4;
    if (specials>nv || specials>n/4) return 0;
    for (uint32_t j=0;j<specials;j++,b+=4,n-=4)
        if (dp_le(b,4)>=nv) return 0;
    if (!n) return 1;   /* older v2 tokenizer section, default flags */
    if (n!=4) return 0;
    uint64_t flags=dp_le(b,4);
    return !(flags&~UINT64_C(0x3ff)) &&
        ((flags&0x80) ? !(flags&0x7f) : !(flags&0x300));
}
static int dp_positive_float_table(const Model *m, const char *name, int count, int allowed) {
    const VkllmTensor *t=find_tensor(m,name);
    if (!t) return 1;
    if (!allowed || !dp_float(m,name,(uint64_t)count,0)) return 0;
    const uint8_t *b=m->mf.base+t->offset;
    for (int i=0;i<count;i++) {
        float v;memcpy(&v,b+(size_t)i*sizeof v,sizeof v);
        if (!isfinite(v) || v<=0) return 0;
    }
    return 1;
}

static const char *dense_text_preflight(Model *m, const VkllmHeader *h, int affine64) {
    const int required_graph=h->version==6;
    const int32_t *c=h->cfg;
    uint64_t size=m->mf.size, tok=h->tok_offset, nt=h->tok_size, dir=h->dir_offset;
    uint64_t ds=(uint64_t)h->n_tensors*sizeof(VkllmTensor);
    int nl=c[C_LAYERS], hd=c[C_HEAD_DIM], nh=c[C_HEADS], nkv=c[C_KV_HEADS], rd=c[C_ROT_DIM], family=c[C_FAMILY];
    if (!h->n_tensors || h->n_tensors>DP_MAX_TENSORS || tok<sizeof *h || dir<tok || dir>size ||
        nt<12 || nt>64u*1024u*1024u || nt>dir-tok || dir%8 || ds!=size-dir)
        return "invalid bounded tokenizer/directory extent";
    if ((family!=FAMILY_QWEN35 && family!=FAMILY_LLAMA) ||
        (family==FAMILY_LLAMA && (c[C_G_FLAGS]&(2|8))) || c[C_EXPERTS] || c[C_TOPK] ||
        c[C_PLE_LAYER]!=-1 || c[C_IDX_HEADS] || c[C_JEV_SLOTS] || c[C_V_DEPTH] ||
        c[C_MROPE_T]<0 || c[C_MROPE_T]>rd/2 || c[C_MROPE_H]<0 || c[C_MROPE_H]>rd/2 ||
        c[C_MROPE_W]<0 || c[C_MROPE_W]>rd/2 ||
        c[C_HC]<0 || c[C_HC]>1 || c[C_MTP_LAYERS]<0 || c[C_MTP_LAYERS]>1 ||
        nl<5 || nl>MAX_LAYERS || c[C_HIDDEN]<1 || c[C_HIDDEN]>65536 ||
        c[C_INTER]<1 || c[C_INTER]>65536 || c[C_VOCAB]<1 || c[C_VOCAB]>1048576 ||
        nkv<1 || nh<nkv || nh>256 || nh%nkv || hd<1 || hd>1024 || rd<0 || rd>hd || rd%2 ||
        !isfinite(h->rms_eps) || h->rms_eps<=0 || !isfinite(h->rope_theta) || h->rope_theta<=0 ||
        c[C_LIN_NK]<0 || c[C_LIN_NK]>256 || c[C_LIN_NV]<0 || c[C_LIN_NV]>256 ||
        c[C_LIN_DK]<0 || c[C_LIN_DK]>512 || c[C_LIN_DV]<0 || c[C_LIN_DV]>512 ||
        c[C_MOE_INTER] || c[C_SHARED_INTER] || c[C_PLE_DIM] ||
        c[C_IDX_DIM]<0 || c[C_IDX_DIM]>1024 || c[C_IDX_BUDGET]<0 || c[C_IDX_BUDGET]>16384 ||
        c[C_IDX_RATIO]<0 || c[C_IDX_RATIO]>256 || c[C_HC_RANK]<0 || c[C_HC_RANK]>65536)
        return "unsupported native dimensions or non-dense/text-only model";
    if (!dp_tokenizer(m->mf.base+tok,(size_t)nt,(unsigned)c[C_VOCAB]))
        return "incompatible native tokenizer stream";

    const VkllmTensor *table=(const VkllmTensor *)(m->mf.base+dir);
    const VkllmTensor **order=malloc((size_t)h->n_tensors*sizeof *order);
    if (!order) return "cannot allocate bounded directory index";
    const char *err="invalid tensor name, encoding, shape, range or stale column alias";
    const VkllmTensor *mark=NULL;
    unsigned n_q2a=0;
    for (uint32_t i=0;i<h->n_tensors;i++) {
        const VkllmTensor *t=&table[i];
        order[i]=t;
        if (!dp_name(t->name) || !dp_row_extent(t) || !t->nbytes || t->offset<sizeof *h ||
            t->offset>tok || t->nbytes>tok-t->offset || t->offset%8 ||
            strstr(t->name,".cols.") || strstr(t->name,".mlp.experts.") ||
            strstr(t->name,".mlp.shared_expert") || strstr(t->name,".ple.engram")) goto done;
        if (affine64 && t->type!=WT_Q8A64 && t->type!=WT_F32 && t->type!=WT_I64) {
            err="affine64 cannot share a package with another quantized encoding";
            goto done;
        }
        if (!affine64 && t->type==WT_Q8A64) goto done;
        if (required_graph && (t->offset<4096 || t->offset%64 || t->type==WT_IQ4NL)) goto done;
        if (!strcmp(t->name,"vkllm.dense_layout")) mark=t;
        if (t->type==WT_Q2A) {
            if (!dp_q2a_role(t->name,nl) || t->ndim!=2) goto done;
            n_q2a++;
        }
    }
    err="overlapping tensor payloads";
    qsort(order,h->n_tensors,sizeof *order,dp_by_offset);
    for (uint32_t j=1;j<h->n_tensors;j++) if (order[j]->offset<order[j-1]->offset+order[j-1]->nbytes) goto done;
    err="duplicate tensor names";
    qsort(order,h->n_tensors,sizeof *order,dp_by_name);
    for (uint32_t j=1;j<h->n_tensors;j++) if (!strcmp(order[j]->name,order[j-1]->name)) goto done;
    if (affine64) {
        if (mark || n_q2a) goto done;
    } else if (required_graph) {
        err="unsupported dense layout in required graph";
        if (mark || n_q2a) goto done;
    } else {
        err="missing or invalid dense layout marker";
        if (!mark || mark->type!=WT_I64 || mark->ndim!=1 || mark->nbytes<=DP_MARK_BYTES ||
            mark->nbytes>DP_MARK_BYTES+DP_MAX_JSON+7) goto done;
        const uint8_t *b=m->mf.base+mark->offset;
        uint64_t mode=dp_le(b+12,4), report=dp_le(b+16,8);
        if (memcmp(b,"VDENSE01",8) || dp_le(b+8,4)!=1 || mode<1 || mode>4 ||
            (n_q2a && mode!=3 && mode!=4) || !report || report>DP_MAX_JSON ||
            mark->nbytes!=DP_MARK_BYTES+((report+7)&~UINT64_C(7))) goto done;
    }

    m->dir=table; m->ndir=(int)h->n_tensors;
    memcpy(m->c,c,sizeof(int)*C_COUNT);
    err="unsupported dense pilot text tensor shapes";
    int d=c[C_HIDDEN], v=c[C_VOCAB], qrows=0, full_rows=nh*hd;
    if (!dp_matrix(m,"embed_tokens.weight",v,d,0) || !dp_matrix(m,"lm_head.weight",v,d,1) ||
        !dp_float(m,"norm.weight",d,0)) goto done;
    err="invalid optional native RoPE or chat metadata";
    if (!dp_positive_float_table(m,"rope.inv_freq",rd/2+1,rd>0) ||
        !dp_positive_float_table(m,"rope.dyn",2,rd>2) ||
        !dp_positive_float_table(m,"rope.long",2+rd,rd>0) ||
        c[C_EOS]<0 || c[C_EOS]>=v || (family==FAMILY_LLAMA && (c[C_BOS]<-1 || c[C_BOS]>=v))) goto done;
    const VkllmTensor *chat=find_tensor(m,"chat.default_system");
    if (chat && (chat->type!=WT_I64 || chat->ndim!=1 || chat->nbytes>=(1u<<20))) goto done;
    err="unsupported dense pilot text tensor shapes";
    for (int l=0;l<nl;l++) {
        int full=h->layer_types[l];
        if ((family==FAMILY_QWEN35 && full>1) || (family==FAMILY_LLAMA && (full<1 || full>2)) ||
            (full==2 && c[C_WINDOW]<1)) goto done;
        if (!full || qrows) continue;
        char n[96];
        snprintf(n,sizeof n,"layers.%d.self_attn.q_proj.weight",l);
        if (dp_matrix(m,n,full_rows,d,0)) qrows=full_rows;
        else if (dp_matrix(m,n,2*full_rows,d,0)) qrows=2*full_rows;
        else goto done;
    }
    if ((!qrows && !affine64) || (required_graph && qrows!=2*full_rows)) goto done;
    if (required_graph) {
        /* Three global weights, five common per layer, nine linear or six
           attention roles, 23 router weights. Only chat metadata is optional. */
        err="unexpected LR01 text or router tensor inventory";
        if (!find_tensor(m,"lm_head.weight") ||
            h->n_tensors!=3+64*5+48*9+16*6+23+(unsigned)!!chat) goto done;
    }
    for (int l=0;l<nl;l++) {
        char pre[48];
        snprintf(pre,sizeof pre,"layers.%d.",l);
        if (!dp_layer(m,pre,h->layer_types[l],qrows)) goto done;
        if (required_graph && h->layer_types[l]) {
            char name[96];
            snprintf(name,sizeof name,"%sself_attn.q_norm.weight",pre);
            if (!find_tensor(m,name)) goto done;
            snprintf(name,sizeof name,"%sself_attn.k_norm.weight",pre);
            if (!find_tensor(m,name)) goto done;
        }
    }
    if (c[C_MTP_LAYERS] &&
        (!dp_float(m,"mtp.pre_fc_norm_embedding.weight",d,0) ||
         !dp_float(m,"mtp.pre_fc_norm_hidden.weight",d,0) || !dp_float(m,"mtp.norm.weight",d,0) ||
         !dp_matrix(m,"mtp.fc.weight",d,2*d,0) || !dp_layer(m,"mtp.layers.0.",1,qrows))) goto done;
    err=NULL;
done:
    free(order);
    return err;
}

int model_is_dense_pilot(const Model *m) {
    return m && !model_is_gguf(m) && m->mf.base && m->mf.size>=sizeof(VkllmHeader) &&
           ((const VkllmHeader *)m->mf.base)->version==VKLLM_DENSE_PILOT_VERSION;
}

#ifdef VKLLM_METAL
void model_list_apple_device(void) { apple_compute_list(); }
void model_release_apple_workspace(Model *m) {
    if (!m || !m->apple) return;
    apple_compute_destroy(m->apple);
    m->apple=NULL;
    fputs("METAL_ROUTE reason=host-pressure fallback=cpu\n",stderr);
}
int model_enable_apple_compute(Model *m, int q8_only, int head_only) {
    if (!m || m->gpu || m->apple) return -1;
    if (head_only && (!weight_is_q8(m->lm_head.type) || !m->lm_head.data ||
                      m->lm_head.cols%64 || m->lm_head.rows!=m->c[C_VOCAB])) return -1;
    int affine64=0;
    for (int i=0;i<m->ndir;i++) affine64 |= m->dir[i].type==WT_Q8A64;
    m->apple_head_only=head_only;
    SysMemorySnapshot ram;
    sys_memory_snapshot(&ram);
    if (!(ram.valid & SYS_MEM_HOST_AVAILABLE)) return -1;
    uint64_t cap=ram.host_available_bytes/16;
    if (cap > (64u<<20)) cap=64u<<20;
    m->apple=apple_compute_create(cap,m->mf.base,m->mf.size,ram.host_available_bytes/2,q8_only || head_only,affine64);
    if (apple_compute_stack_enabled(m->apple)) {
        for (int i=0;i<m->c[C_LAYERS];i++) {
            Layer *l=&m->layers[i];
            if (l->full && l->kv_src<0 && !l->qpb && !l->has_idx) {
                size_t bytes=(size_t)m->ctx*l->nkv*l->kv_row;
                apple_compute_bind(m->apple,l->kc,bytes,NULL);
                apple_compute_bind(m->apple,l->vc,bytes,NULL);
            } else if (delta_dense_block(l)) {
                size_t bytes=sizeof(float)*(size_t)m->c[C_LIN_NV]*m->c[C_LIN_DK]*m->c[C_LIN_DV];
                apple_compute_bind(m->apple,l->S,bytes,&l->S);
                size_t cd=2*(size_t)m->c[C_LIN_NK]*m->c[C_LIN_DK]+(size_t)m->c[C_LIN_NV]*m->c[C_LIN_DV];
                apple_compute_bind(m->apple,l->conv_ring,metal_ring_extent(cd*conv_slots(m)*sizeof(float)),NULL);
            }
        }
    }
    apple_compute_split_head(m->apple,&m->lm_head);
    if (m->apple && head_only) fputs("METAL_SCOPE full-q8-output-only\n",stderr);
    return m->apple ? 0 : -1;
}
#endif

static void report_device(const Model *m,const char *boundary) {
    if (!m || !rm_view(m)->evidence_role) return;
#ifdef VKLLM_METAL
    if (m->apple) { apple_compute_report(m->apple,boundary); return; }
#endif
    const char *role=rm_view(m)->evidence_role==2?"draft":"target";
    fprintf(stderr,"GPU_ROUTE role=%s boundary=%s reason=%s\n",role,boundary,
            rm_view(m)->route_reason?rm_view(m)->route_reason:"no-device-request");
    if (m->gpu) gpu_evidence_print(stderr,role,boundary,m->gpu);
}
void model_gpu_evidence(const Model *target,const Model *draft,const char *boundary) {
    report_device(target,boundary);
    if (draft && (!target || !target->gpu || draft->gpu!=target->gpu)) report_device(draft,boundary);
}
static void abandon_gpu(Model *m,const char *reason) {
    rm_store(m)->route_reason=reason;
    report_device(m,"abandon");
    if (rm_store(m)->gpu_aux) {
        gpu_close(rm_store(m)->gpu_aux);
        rm_store(m)->gpu_aux = NULL;
        rm_store(m)->gpu_split_mid = 0;
    }
    gpu_close(m->gpu);
    m->gpu=NULL;
}
Model *model_load(const char *path, const ModelOptions *opt) {
    return model_load_admitted(path, opt, NULL, 0, 0); /* manual compatibility */
}
static Model *model_load_impl(const char *path, const ModelOptions *opt, ModelGpuAdmission *gate,
                              int require_target, int require_draft, ModelMeta *gg_meta) {
    Model *m = (Model *)calloc(1, sizeof(ModelStorage));
    if (!m) { model_meta_free(gg_meta); fprintf(stderr, "error: cannot allocate model\n"); return NULL; }
    rm_store(m)->evidence_role=opt->evidence_role;
    const ModelGgufInfo *gg=model_meta_gguf_info(gg_meta);
    m->lfm2=gg && gg->lfm2;
    m->lfm3=gg && gg->lfm3;
    if (gg) {
        /* This is the exact mapping checked and retained by planning. Never
           reopen the path, even if an unrelated file replaced that name. */
        rm_store(m)->gguf_meta=gg_meta;
        m->mf=*model_meta_gguf_mapping(gg_meta);
    } else {
#if defined(__x86_64__) || defined(_M_X64)
        if (!opt->loopres && path && path[0] && path[0] != '<')
            rp_journal_replay(path);
#endif
        if (map_file(path, &m->mf)) {
            fprintf(stderr, "error: cannot open model file '%s'\n", path); free(m); return NULL;
        }
    }
    const VkllmHeader *hdr = gg ? model_meta_header(gg_meta) : (const VkllmHeader *)m->mf.base;
    VkllmHeader graph_header;
    if (opt->loopres) {
        if (gg || loopres_header(&m->mf,&graph_header)) {
            fputs("error: --loopres requires a canonical v6 LR01 graph and its complete router\n",stderr);
            if (gg) model_meta_free(gg_meta); else unmap_file(&m->mf);
            free(m);
            return NULL;
        }
        hdr=&graph_header;
    }
    int dense_pilot=model_is_dense_pilot(m);
    if (!gg && (m->mf.size < sizeof(VkllmHeader) || (memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) ||
        hdr->version < 1 || (hdr->version > VKLLM_VERSION && !dense_pilot && !opt->loopres))) {
        if (m->mf.size>=8 && !memcmp(hdr->magic,"VKTXT001",8))
            fputs("error: use vkllm -m FILE for this text model, which cannot serve as a sidecar\n",stderr);
        else
            fprintf(stderr, "error: '%s' is not a classic vkllm model file\n", path);
        unmap_file(&m->mf); free(m); return NULL;
    }
    int affine64=0;
    if (!gg && !opt->loopres) {
        if (hdr->dir_offset > m->mf.size || hdr->n_tensors > INT_MAX ||
            hdr->n_tensors > (m->mf.size-hdr->dir_offset)/sizeof(VkllmTensor)) {
            fputs("error: native tensor directory exceeds the model file\n",stderr);
            unmap_file(&m->mf); free(m); return NULL;
        }
        const uint8_t *dir=m->mf.base+hdr->dir_offset;
        for (uint32_t i=0;i<hdr->n_tensors;i++,dir+=sizeof(VkllmTensor)) {
            uint32_t type;
            memcpy(&type,dir+offsetof(VkllmTensor,type),sizeof type);
            affine64 |= type==WT_Q8A64;
        }
    }
    int lr_spec = opt->loopres && env_bool_default("VKLLM_LOOPRES_SPEC", 0);
    if (dense_pilot || opt->loopres || affine64) {
        const char *err=NULL;
        if (memcmp(hdr->magic,VKLLM_MAGIC,8)) err="legacy magic is not legal for native v3";
        else if (affine64 && (dense_pilot || hdr->cfg[C_FAMILY]!=FAMILY_QWEN35))
            err="affine64 requires a native dense Qwen3.5 package";
        else if (affine64 && (opt->gpu_layers || opt->gpu_prefill_only || opt->draft_gpu_layers ||
                 opt->skip_inputs || opt->skip_all || (opt->draft_model && *opt->draft_model) ||
                 (opt->solospec && *opt->solospec)))
            err="affine64 requires Vulkan offload, input skipping and external draft/adapters to be disabled";
        else if (!affine64 && (gate || require_target || require_draft || opt->gpu_layers || opt->gpu_prefill_only || opt->draft_gpu_layers))
            err="manual CPU only; select -m with --gpu 0 --gpu-prefill-only off --draft-gpu-layers 0";
        else if (opt->skip_inputs!=0 || opt->skip_all || (opt->draft_model && opt->draft_model[0]) ||
                 (opt->solospec && opt->solospec[0])) err="input skipping and external draft/adapter paths are not supported";
        else if (opt->ctx_len<1 || opt->ctx_len>262144 || opt->batch>1024) err="pilot needs context 1..262144 and batch <=1024";
        else if (opt->loopres && (opt->ctx_len>8192 || opt->batch<1 || opt->batch>128 ||
                 opt->repack || opt->mtp || (!lr_spec && opt->copy_ahead) || opt->fast_scores || opt->kv_type ||
                 opt->kv_sparse_pages || (opt->kv_ssd && *opt->kv_ssd) ||
                 (opt->control_vector && *opt->control_vector)))
            err="LR01 requires raw CPU text, full scores, f16 KV, context <=8192, batch 1..128, no extras";
        else err=dense_text_preflight(m,hdr,affine64);
        if (err) {
            fprintf(stderr,"error: %s: %s\n",opt->loopres?"LoopRes":affine64?"affine64":"dense layout pilot",err);
            unmap_file(&m->mf); free(m); return NULL;
        }
        if (dense_pilot) fputs("dense layout pilot: native v3, manual CPU only (quality/throughput unverified)\n",stderr);
    }
#if defined(__x86_64__) || defined(_M_X64)
    int rp_inplace_active = 0;
    if ((opt->repack || opt->repack_experts) && opt->repack_cache &&
        env_bool_default("VKLLM_REPACK_CACHE", 1) &&
        env_bool_default("VKLLM_REPACK_INPLACE", 1) &&
        !gg && !opt->loopres && !dense_pilot && !affine64 &&
        hdr->cfg[C_FAMILY] != FAMILY_INKLING2 &&
        !rm_store(m)->evidence_role && path && path[0] && path[0] != '<') {
        int urc = rp_inplace_upgrade(m, path, opt->repack, opt->repack_experts);
        if (urc < 0) { free(m); return NULL; }
        hdr = (const VkllmHeader *)m->mf.base;
        if (urc > 0) rp_inplace_active = 1;
    }
#endif
    memcpy(m->c, hdr->cfg, sizeof(int) * C_COUNT);
    /* Preflight before loading the tokenizer, layers or any other owned buffers. */
    const int is_ink = m->c[C_FAMILY] == FAMILY_INKLING2;
    m->B = opt->batch > 0 ? opt->batch : 1;
    if (m->B < SPEC_MAX + 1) m->B = SPEC_MAX + 1;
    if (is_ink && opt->gpu_layers != 0 && m->B < 512) m->B = 512;   /* Inkling-2 on the GPU: the experts of a chunk run on the CPU in one pass per expert, so bigger chunks are faster (128: 43 tok/s, 512: 54, 1024: 62) */
    if (!is_ink && m->c[C_EXPERTS] > 0 && opt->gpu_layers != 0 && opt->moe_prefill_gpu) {
        /* 512 is the old floor. VKLLM_XP_WAVE uses a larger chunk so each expert
           is chosen by more rows and the prompt pays fewer layer syncs. The
           8-row cutoff stays off: those small GPU products were slower and
           changed greedy text. VKLLM_XP_WAVE_CHUNK overrides the wave size. */
        int floor = 512;
        const char *wave = getenv("VKLLM_XP_WAVE");
        if (!wave || atoi(wave) != 0) {
            const char *chunk = getenv("VKLLM_XP_WAVE_CHUNK");
            int def_want = (m->c[C_EXPERTS] >= 256 && sys_ram_avail() >= (16ull << 30)) ? 2048 : 1024;
            int want = chunk && atoi(chunk) > 0 ? atoi(chunk) : def_want;
            if (want < 512) want = 512;
            if (want > 2048) want = 2048;
            floor = want;
        }
        if (m->B < floor) m->B = floor;
        if (sys_memory_reporting() || getenv("VKLLM_XP_PROF"))
            fprintf(stderr, "prefill chunk: %d\n", m->B);
    }
    /* The largest nested MTP pass can prepend a pending row: T <= B+1.
       One job per touched expert plus at most two shared projections. Inkling
       has independent job constructors; no unused retained workspace for it. */
    int experts = m->c[C_EXPERTS], topk = m->c[C_TOPK];
    if (m->B == INT_MAX || (experts > 0 &&
        (topk < 1 || topk > experts || topk == INT_MAX || (m->B + 1) > INT_MAX / (topk + 1)))) {
        fprintf(stderr, "error: batch/expert scratch dimensions out of range\n"); unmap_file(&m->mf); free(m); return NULL;
    }
    if (!is_ink && experts > 0) {
        int routes = (m->B + 1) * topk; /* guarded above, including shared slots */
        size_t active = (size_t)(routes < experts ? routes : experts);
        if (active > INT_MAX - 2 || active + 2 > SIZE_MAX / sizeof(MMJob) ||
            !(m->moe_jobs = malloc((active + 2) * sizeof(MMJob)))) {
            fprintf(stderr, "error: cannot allocate bounded CPU expert scratch\n"); unmap_file(&m->mf); free(m); return NULL;
        }
    }
    if (m->moe_jobs) rm_count(m,RM_MOE,((size_t)(((m->B+1)*topk < experts) ? (m->B+1)*topk : experts)+2)*sizeof(MMJob));
    if (opt->loopres) {
        m->loopres=loopres_open(hdr,&m->mf,m->B);
        if (!m->loopres) {
            fputs("error: invalid LoopRes router tensors or insufficient scratch memory\n",stderr);
            unmap_file(&m->mf); free(m); return NULL;
        }
        m->c[C_LAYERS]=loopres_visits(m->loopres);
        fprintf(stderr,"LoopRes LR01: %d stored layers, %d independent visits, raw CPU (parity unverified)\n",
                hdr->cfg[C_LAYERS],m->c[C_LAYERS]);
    }
    m->eps = hdr->rms_eps; m->post_norm_eps = hdr->rms_eps; m->theta = hdr->rope_theta;
    m->gemma = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 2) != 0;   /* Gemma 4 (text) */
    m->si = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 8) != 0;      /* Superintelligence / reasoning_lm */
    m->mla = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 32) != 0;    /* DeepSeek-V2/V3/R1 MLA */
    m->muse = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & GFLAG_MUSE) != 0; /* Muse-Glimmer-1.5-30B */
    m->nemochonk = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & GFLAG_NEMOCHONK) != 0; /* Mistral-5 NemoChonk */
    m->ndir = (int)hdr->n_tensors;
    if (gg) {
        m->dir=model_meta_tensor(gg_meta,0);
        m->tok=*model_meta_gguf_tokenizer(gg_meta); /* borrowed from owned metadata */
        if (gg_load_weights(m)) {
            free(rm_store(m)->gguf_allocation);model_meta_free(gg_meta);free(m);return NULL;
        }
        if (gg->tq2_tensors) {
            fprintf(stderr,"direct GGUF v3 %s (%s): %u TQ2 + %u Q4_0 + %u Q8_0 tensors, %u Q4_K + %u Q6_K in place; mapped %" PRIu64
                    " B, converted arena + alignment %" PRIu64 " B, tokenizer %" PRIu64 " B\n",
                    gg->arch[0]?gg->arch:(gg->lfm3?"lfm3":gg->lfm2?"lfm2":gg->qwen3?"qwen3":"llama"),
                    gg->chat_ok?"chat":"raw",
                    gg->tq2_tensors,gg->q4_tensors,gg->q8_tensors,gg->q4_k_tensors,gg->q6_k_tensors,
                    m->mf.size,gguf_arena_bytes(gg),gg->tokenizer_bytes);
        } else {
            fprintf(stderr,"direct GGUF v3 %s (%s): %u Q4_0 + %u Q8_0 tensors, %u Q4_K + %u Q6_K in place; mapped %" PRIu64
                    " B, converted arena + alignment %" PRIu64 " B, tokenizer %" PRIu64 " B\n",
                    gg->arch[0]?gg->arch:(gg->lfm3?"lfm3":gg->lfm2?"lfm2":gg->qwen3?"qwen3":"llama"),
                    gg->chat_ok?"chat":"raw",
                    gg->q4_tensors,gg->q8_tensors,gg->q4_k_tensors,gg->q6_k_tensors,m->mf.size,gguf_arena_bytes(gg),gg->tokenizer_bytes);
        }
    } else {
        m->dir = (const VkllmTensor *)(m->mf.base + hdr->dir_offset);
        if (tok_load(&m->tok, m->mf.base + hdr->tok_offset, hdr->tok_size)) { fprintf(stderr, "error: bad tokenizer\n"); exit(1); }
    }

    m->HCn = m->c[C_HC] > 1 ? m->c[C_HC] : 1;
    int D = m->c[C_HIDDEN], HC = m->HCn, NL = m->c[C_LAYERS];
    m->W = HC * D;
    int W = m->W;
    if (NL > MAX_LAYERS) { fprintf(stderr, "error: too many layers\n"); exit(1); }
    m->embed = get_mat(m, "embed_tokens.weight", 1);
    m->lm_head = get_mat(m, "lm_head.weight", 0);
    if (!m->lm_head.data) m->lm_head = m->embed;   /* tied embeddings (small models) */
    DecoderWeights weights = {m, m->c, HC, m->gemma, m->lfm2, m->lfm3 || m->si, m->muse, m->nemochonk, layer_matrix, layer_vector, layer_has};
    if (HC > 1) decoder_hc(&weights, &m->final_hc, "hyper_connection_mixer", 0);
    else m->final_norm = get_f32(m, "norm.weight");
    char n[200];
    m->jev_n = m->c[C_JEV_SLOTS];
    if (m->jev_n > 0) {   /* JEV decision head (see model_jev_slots) */
        QMat w = get_mat(m, "jev.proj.weight", 1), r = get_mat(m, "jev.slot_ranges", 1);
        if (m->jev_n > JEV_MAX_SLOTS || w.type != WT_F32 || w.rows != m->jev_n || w.cols != D || r.rows != JEV_KINDS) {
            fprintf(stderr, "error: bad JEV decision head in the model file\n"); exit(1);
        }
        m->jev_W = (const float *)w.data; m->jev_b = get_f32(m, "jev.proj.bias"); m->jev_T = get_f32(m, "jev.temperature");
        m->jev_rg = (const int64_t *)r.data;
        for (int k = 0; k < JEV_KINDS; k++)
            if (m->jev_rg[2 * k] < 0 || m->jev_rg[2 * k] >= m->jev_rg[2 * k + 1] || m->jev_rg[2 * k + 1] > m->jev_n) { fprintf(stderr, "error: bad JEV slot ranges\n"); exit(1); }
        m->jev_cap = m->c[C_JEV_SOFTCAP] / 10000.0f;
    }
    if (m->c[C_FAMILY] == FAMILY_INKLING2) {
        m->ink = calloc(1, sizeof *m->ink);
        if (!m->ink) { model_free(m); return NULL; }
        decoder_loop_weights(&weights, hdr, m->ink, m->layers);
        ink_passes_set(m, opt->ink_passes);
    }
    else
    for (int l = 0; l < NL; l++) {
        int physical=m->loopres ? loopres_layer(m->loopres,l) : l;
        snprintf(n, sizeof n, "layers.%d.", physical);
        decoder_layer(&weights, &m->layers[l], n, hdr->layer_types[physical]);
        m->layers[l].idx = l;
        char sn_name[128];
        snprintf(sn_name, sizeof sn_name, "layers.%d.self_attn.attn_sub_norm.weight", physical);
        if (find_tensor(m, sn_name)) {
            if (!rm_store(m)->attn_sub_norm)
                rm_store(m)->attn_sub_norm = (const float **)calloc((size_t)NL, sizeof(const float *));
            if (rm_store(m)->attn_sub_norm) rm_store(m)->attn_sub_norm[l] = get_f32(m, sn_name);
        }
        snprintf(sn_name, sizeof sn_name, "layers.%d.mlp.ffn_sub_norm.weight", physical);
        if (find_tensor(m, sn_name)) {
            if (!rm_store(m)->ffn_sub_norm)
                rm_store(m)->ffn_sub_norm = (const float **)calloc((size_t)NL, sizeof(const float *));
            if (rm_store(m)->ffn_sub_norm) rm_store(m)->ffn_sub_norm[l] = get_f32(m, sn_name);
        }
    }
    m->qgate = 1; m->attn_mul = 1.0f;
    {   /* P2.2/P2.3: optional mmap-backed Hadamard rotation map ("hadamard.map": [NL, 3] I64) */
        const VkllmTensor *hm = find_tensor(m, "hadamard.map");
        if (hm && hm->type == WT_I64 && hm->nbytes == (uint64_t)NL * 3u * 8u) {
            const int64_t *hv = (const int64_t *)(m->mf.base + hm->offset);
            for (int l = 0; l < NL; l++) {
                uint32_t mask = (uint32_t)hv[l * 3 + 0];
                int blk = (int)hv[l * 3 + 1];
                uint32_t seed = (uint32_t)hv[l * 3 + 2];
                if (mask && had_valid_block(blk)) {
                    m->layers[l].had_mask = mask;
                    m->layers[l].had_block = (uint32_t)blk;
                    m->layers[l].had_seed = seed;
                    if (m->ink && l < m->ink->NP) {
                        m->ink->L[l].had_mask = mask;
                        m->ink->L[l].had_block = (uint32_t)blk;
                        m->ink->L[l].had_seed = seed;
                    }
                }
            }
        }
        /* P2.3: optional mmap-backed split-tier MoE map ("moe.slim_map": [NL, E] I64) */
        const VkllmTensor *sm = find_tensor(m, "moe.slim_map");
        int E_all = m->c[C_EXPERTS], MI_all = m->c[C_MOE_INTER];
        if (sm && E_all > 0 && sm->type == WT_I64 && sm->nbytes == (uint64_t)NL * (uint64_t)E_all * 8u) {
            const int64_t *sv = (const int64_t *)(m->mf.base + sm->offset);
            for (int l = 0; l < NL; l++) {
                Layer *L = &m->layers[l];
                if (!L->moe) continue;
                const int64_t *tier = sv + (size_t)l * (size_t)E_all;
                int64_t e_hot = 0, e_cold = 0;
                for (int e = 0; e < E_all; e++) {
                    if (tier[e] >= 0) { if (tier[e] + 1 > e_hot) e_hot = tier[e] + 1; }
                    else { int64_t ci = -1 - tier[e]; if (ci + 1 > e_cold) e_cold = ci + 1; }
                }
                if (e_hot + e_cold != E_all ||
                    L->ex_gate_up.rows != e_hot * 2 * MI_all || L->ex_down.rows != e_hot * D ||
                    (e_cold > 0 && (!L->ex_cold_gu.data || !L->ex_cold_dn.data ||
                                    L->ex_cold_gu.rows != e_cold * 2 * MI_all || L->ex_cold_dn.rows != e_cold * D))) {
                    fprintf(stderr, "error: invalid moe.slim_map layout at layer %d\n", l);
                    exit(1);
                }
                L->ex_tier = tier;
                if (m->ink && l < m->ink->NP) m->ink->L[l].ex_tier = tier;
            }
        }
    }
    {   /* the chat template's default system prompt, one byte per element of an i64 tensor */
        const VkllmTensor *cs = find_tensor(m, "chat.default_system");
        if (cs && cs->nbytes >= 8 && cs->nbytes < (1u << 20)) {
            const int64_t *v = (const int64_t *)(m->mf.base + cs->offset);
            size_t n = (size_t)(cs->nbytes / 8);
            m->chat_system = (char *)malloc(n + 1);
            for (size_t i = 0; i < n; i++) m->chat_system[i] = (char)v[i];
            m->chat_system[n] = 0;
        }
    }
    /* largest sizes of any layer (buffers); Gemma 4: every layer's own head size, KV heads and the layers that share a cache */
    m->hdm = m->c[C_HEAD_DIM]; m->nkvm = m->c[C_KV_HEADS]; m->imax = m->c[C_INTER];
    if (m->gemma) {
        int nh = m->c[C_HEADS], first_shared = NL - m->c[C_G_KVSHARE];
        m->qgate = 0; m->embed_scale = sqrtf((float)D); m->gelu = 1;
        m->softcap = m->c[C_G_SOFTCAP] / 1000.0f;
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (!L->full) { fprintf(stderr, "error: bad layer types in the Gemma 4 file\n"); exit(1); }
            if (l >= first_shared && m->c[C_G_KVSHARE] > 0) {   /* the checkpoints still carry k / v weights for the layers that share (transformers ignores them) */
                memset(&L->k, 0, sizeof L->k); memset(&L->v, 0, sizeof L->v); L->k_norm = NULL;
            }
            L->hd = (int)(L->q.rows / nh); L->rot = L->hd; L->scale = 1.0f; L->vnorm = 1;
            L->k_eq_v = L->k.data && !L->v.data;
            if (L->k.data) L->nkv = (int)(L->k.rows / L->hd);
            else if (l >= first_shared) {   /* shares the cache of the last earlier layer of its kind that has one */
                for (int p = first_shared - 1; p >= 0; p--)
                    if ((m->layers[p].window > 0) == (L->window > 0) && m->layers[p].k.data) { L->kv_src = p; L->nkv = m->layers[p].nkv; break; }
                if (L->kv_src < 0) { fprintf(stderr, "error: Gemma 4 layer %d has no key projection and nothing to share\n", l); exit(1); }
            } else { fprintf(stderr, "error: Gemma 4 layer %d has no key projection\n", l); exit(1); }
        }
        m->gple_dim = m->c[C_G_PLE];
        if (m->gple_dim) {
            m->gple_embed = get_mat(m, "embed_tokens_per_layer.weight", 1);
            m->gple_proj = get_mat(m, "per_layer_model_projection.weight", 1);
            m->gple_norm = get_f32(m, "per_layer_projection_norm.weight");
            if (m->gple_embed.cols != (int64_t)NL * m->gple_dim || m->gple_proj.rows != (int64_t)NL * m->gple_dim) { fprintf(stderr, "error: bad per-layer embeddings in the model file\n"); exit(1); }
        }
    } else if (m->si) {
        m->softcap = m->c[C_G_SOFTCAP] / 1000.0f;
    } else if (m->muse) {
        m->qgate = 0;
        m->softcap = m->c[C_G_SOFTCAP] / 1000.0f;
        m->post_norm_eps = 1e-8f;
        m->muse_out_mul = 0.19611613513818404f;
        m->embed_rms_norm = 1;
        if (find_tensor(m, "muse.params")) {
            const float *mp = get_f32(m, "muse.params");
            if (mp[0] > 0.0f) m->post_norm_eps = mp[0];
            if (mp[1] > 0.0f) m->muse_out_mul = mp[1];
            m->embed_rms_norm = mp[2] > 0.5f ? 1 : 0;
        }
        if (find_tensor(m, "muse.layer_rope")) {
            const float *lr = get_f32(m, "muse.layer_rope");
            for (int l = 0; l < NL; l++)
                if (lr[l] == 0.0f) m->layers[l].rot = 0;
        }
    } else if (m->nemochonk) {
        m->qgate = 0;
        m->nc_streams = 3;
        m->nc_gdp_nupd = m->c[C_HC_RANK] > 0 ? m->c[C_HC_RANK] : 3;
        m->nc_dsa_topk = m->c[C_IDX_BUDGET] > 0 ? m->c[C_IDX_BUDGET] : 2048;
        m->nc_latent = m->c[C_G_PLE] > 0 ? m->c[C_G_PLE] : 768;
        m->nc_routed_scale = 3.16f;
        m->nc_shortcut_pos1 = 1;
        m->nc_sqrelu_cap = 16.0f;
        m->nc_beta_scale = 1.0f;
        if (find_tensor(m, "nemochonk.params")) {
            const float *np = get_f32(m, "nemochonk.params");
            if (np[0] >= 1.0f) m->nc_streams = (int)np[0];
            if (np[4] >= 1.0f) m->nc_gdp_nupd = (int)np[4];
            if (np[10] >= 1.0f) m->nc_dsa_topk = (int)np[10];
            if (np[11] >= 1.0f) m->nc_latent = (int)np[11];
            if (np[12] > 0.0f) m->nc_routed_scale = np[12];
            m->nc_shortcut_pos1 = np[13] > 0.5f ? 1 : 0;
            if (np[15] > 0.0f) m->nc_sqrelu_cap = np[15];
            if (np[14] > 0.0f) m->nc_beta_scale = np[14];
        }
        m->nc_head_read = get_f32(m, "nc.head_read");
        for (int l = 0; l < NL; l++) {
            if (m->layers[l].full) m->layers[l].rot = 0;
        }
    } else if (m->mla) {
        const float *mp = get_f32(m, "mla.params");
        m->mla_q_rank = (int)mp[0];
        m->mla_kv_rank = (int)mp[1];
        m->mla_nope = (int)mp[2];
        m->mla_rope = (int)mp[3];
        m->mla_v_dim = (int)mp[4];
        m->mla_scale = mp[5] > 0.0f ? mp[5] : (1.0f / sqrtf((float)(m->mla_nope + m->mla_rope)));
        m->mla_n_group = (int)mp[6];
        m->mla_topk_group = (int)mp[7];
        m->kvt = KV_F16;
        m->qgate = 0;
    }
    for (int l = 0; l < NL && !m->ink; l++) {
        const Layer *L = &m->layers[l];
        if (L->full && L->hd > m->hdm) m->hdm = L->hd;
        if (L->full && L->nkv > m->nkvm) m->nkvm = L->nkv;
        if (!L->moe && L->inter > m->imax) m->imax = L->inter;
        if (L->has_vres) m->vres = 1;
    }
    if (!m->ink && !m->gemma && !m->mla)   /* is there an output gate in q_proj? (Qwen3.5 / Qwen4 / MiniCPM5-MoE yes; Llama no) */
        for (int l = 0; l < NL; l++) {
            const Layer *L0 = &m->layers[l];
            if (!L0->full) continue;
            int64_t qr = L0->q.rows, per = (int64_t)m->c[C_HEADS] * m->c[C_HEAD_DIM];
            if (qr == per) m->qgate = 0;
            else if (qr != 2 * per) { fprintf(stderr, "error: q_proj has %lld rows; expected %lld or %lld\n", (long long)qr, (long long)per, (long long)(2 * per)); exit(1); }
            break;
        }
    int pl = m->c[C_PLE_LAYER];
    if (pl >= 0) {
        Ple *P = &m->ple;
        snprintf(n, sizeof n, "layers.%d.ple.key_proj.weight", pl); P->key = get_mat(m, n, 1);
        snprintf(n, sizeof n, "layers.%d.ple.value_proj.weight", pl); P->value = get_mat(m, n, 1);
        snprintf(n, sizeof n, "layers.%d.ple.norm_key.weight", pl); P->norm_key = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.norm_query.weight", pl); P->norm_query = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.norm_conv.weight", pl); P->norm_conv = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.conv1d.weight", pl); P->conv_w = get_f32(m, n);
        snprintf(n, sizeof n, "layers.%d.ple.engram.weight", pl); P->table = get_mat(m, n, 1);
        if (!mapped_extent(m,&P->table,&P->table_file_off) ||
            (P->table.type!=WT_F16 && !expert_format(&P->table))) {
            fputs("error: invalid n-gram table extent or format\n",stderr);exit(1);
        }
        int ng=m->c[C_NGRAM], hpn=m->c[C_HEADS_PER_NGRAM], pd=m->c[C_PLE_DIM], k=m->c[C_PLE_CONV_K];
        if (ng<2 || ng>8 || hpn<=0 || hpn>64/(ng-1) || pd<=0 ||
            k<=0 || k-1>(INT_MAX-RING_EXTRA)/ng) {
            fputs("error: bad n-gram config\n",stderr);exit(1);
        }
        P->n_heads=(ng-1)*hpn; P->head_dim=pd/P->n_heads;
        if (pd%P->n_heads || P->table.cols!=P->head_dim || P->table.rows<=0 || !P->table.row_bytes) {
            fputs("error: bad n-gram table shape\n",stderr);exit(1);
        }
        snprintf(n,sizeof n,"layers.%d.ple.layer_multipliers",pl);
        if (ple_i64(m,n,P->mult,(size_t)ng)) { fprintf(stderr,"error: invalid tensor '%s'\n",n);exit(1); }
        snprintf(n,sizeof n,"layers.%d.ple.head_vocab_sizes",pl);
        if (ple_i64(m,n,P->head_size,(size_t)P->n_heads)) { fprintf(stderr,"error: invalid tensor '%s'\n",n);exit(1); }
        snprintf(n,sizeof n,"layers.%d.ple.head_offsets",pl);
        if (ple_i64(m,n,P->head_off,(size_t)P->n_heads)) { fprintf(stderr,"error: invalid tensor '%s'\n",n);exit(1); }
        for (int h=0;h<P->n_heads;h++) {
            if (P->head_off[h]<0 || P->head_off[h]>P->table.rows || P->head_size[h]<=0 ||
                P->head_size[h]>P->table.rows-P->head_off[h]) {
                fprintf(stderr,"error: invalid n-gram head %d span\n",h);exit(1);
            }
        }
        P->nslot=(k-1)*ng+RING_EXTRA;
        P->ring=AF((size_t)P->nslot*W);
        if (opt->engram_direct && !raw_open(&m->raw,path,1)) {
            if (raw_matches_map(&m->raw,&m->mf)) m->engram_direct=1;
            else raw_close(&m->raw);
        }
    }
    /* multi-token prediction layer */
    Mtp *P = &m->mtp;
    P->present = m->c[C_MTP_LAYERS] > 0 && find_tensor(m, "mtp.pre_fc_norm_embedding.weight") != NULL;
    P->on = P->present && opt->mtp;
    if (P->on) {
        P->hc = HC > 1;
        P->HW = P->hc ? W : D;
        P->enorm = get_f32(m, "mtp.pre_fc_norm_embedding.weight");
        P->hnorm = get_f32(m, "mtp.pre_fc_norm_hidden.weight");
        if (P->hc) {
            P->e_proj = get_mat(m, "mtp.fc_embedding.weight", 1);
            P->h_proj = get_mat(m, "mtp.fc_hidden.weight", 1);
            decoder_hc(&weights, &P->mixer, "mtp.hyper_connection_mixer", 0);
        } else {
            P->fc = get_mat(m, "mtp.fc.weight", 1);
            P->norm = get_f32(m, "mtp.norm.weight");
        }
        decoder_layer(&weights, &P->L, "mtp.layers.0.", 1);
    }

    /* runtime buffers */
    m->ctx = opt->ctx_len; m->nthreads = pool_size();
    m->spec_cap = opt->spec_max > 0 ? opt->spec_max : 4;
    if (m->spec_cap > SPEC_MAX) m->spec_cap = SPEC_MAX;
    /* Task 4.6.1: Quest / kv_ssd page geometry (everything off with the defaults) */
    m->qnbl = (m->ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;   /* pages per layer, 16 tokens each */
    m->qsp = opt->kv_sparse_pages > 0 ? opt->kv_sparse_pages : 0;
    if (m->qsp > 256) m->qsp = 256;   /* qsel width and the score heap are sized for this */
    m->qhot = m->qnbl / 8;   /* hot page budget: the newest eighth of the context, at least 64 pages (1024 tokens) */
    if (m->qhot < 64) m->qhot = m->qnbl < 64 ? m->qnbl : 64;
    int gpu_tiered_ssd = (opt->kv_ssd && opt->kv_ssd[0]) && !m->ink && !m->qsp &&
                         (opt->gpu_layers != 0 && !opt->gpu_prefill_only);
    if (m->ink) {
        if (m->qsp > 0 || (opt->kv_ssd && opt->kv_ssd[0]))
            fprintf(stderr, "note: kv_sparse_pages / kv_ssd are not available for Inkling-2; ignored\n");
        m->qsp = 0;
    } else if (opt->kv_ssd && opt->kv_ssd[0] && !gpu_tiered_ssd) {
        m->qssd = 1;
        m->qpath = (char *)malloc(strlen(opt->kv_ssd) + 1);
        if (m->qpath) strcpy(m->qpath, opt->kv_ssd); else { m->qssd = 0; fprintf(stderr, "note: kv_ssd could not be kept in memory; ignored\n"); }
    }
    m->Bcap = m->B + 1;
    int B = m->Bcap, ctx = m->ctx;
    if (!m->ink) {
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (L->full && L->kv_src < 0)
                L->kv_ring = (g_multi_slot <= 1) ? swa_ring_slots(L->window, L->has_idx, m->qsp, m->qssd, m->loopres != NULL, B, ctx) : 0;
        }
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (L->full && L->kv_src >= 0) {
                Layer *S = &m->layers[L->kv_src];
                if (!L->window || L->window > S->window) S->kv_ring = 0;
            }
        }
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (L->full && L->kv_src >= 0) L->kv_ring = m->layers[L->kv_src].kv_ring;
        }
    }
    if (m->gemma && m->c[C_EXPERTS] > 0) {
        float inv_sq = 1.0f / sqrtf((float)D);
        float shift = model_is_gguf(m) ? 0.0f : 1.0f;
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (!L->moe) continue;
            float *rs = AF(D);
            for (int i = 0; i < D; i++)
                rs[i] = (L->router_scale ? L->router_scale[i] : 1.0f) * inv_sq - shift;
            L->router_scale_eff = rs;
        }
    }
    int nh = m->c[C_HEADS], nkv = m->nkvm, hd = m->hdm;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv, E = m->c[C_EXPERTS] > 0 ? m->c[C_EXPERTS] : 1, K = m->c[C_TOPK];
    if (m->lfm2) { CD=3*D; VD=D; }
    if (m->nemochonk) { CD = nk * (dk + m->nc_gdp_nupd * dk + m->nc_gdp_nupd * dv); }
    int ZD = ((m->lfm3 || m->si) && nh > VD) ? nh : VD;
    if (m->muse && nh * hd > ZD) ZD = nh * hd;
    int MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER], IM = MI > SI ? MI : SI, DI = m->imax;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO] > 0 ? m->c[C_IDX_RATIO] : 1, budget = m->c[C_IDX_BUDGET];
    int PD = m->c[C_PLE_DIM], R = m->c[C_HC_RANK] > 0 ? m->c[C_HC_RANK] : 1;
    if (dk > 512 || dv > 512) { fprintf(stderr, "error: head too large\n"); exit(1); }
    if (m->c[C_EXPERTS] <= 0) K = 0;
    size_t qmax = (size_t)W * 2;
    size_t cand[] = {(size_t)(K + 1) * D, (size_t)PD, (size_t)ZD, (size_t)nh * hd, (size_t)CD, (size_t)(K + 1) * IM, (size_t)DI};
    for (int i = 0; i < 7; i++) if (cand[i] > qmax) qmax = cand[i];
    size_t wide = (size_t)(2 * DI > 2 * (K + 1) * IM ? 2 * DI : 2 * (K + 1) * IM);
    m->H = AF(B * W); m->normed = AF(B * W); m->mid = AF(B * R); m->upb = AF(B * W);
    m->X = AF(B * D); m->Y = AF(B * D); m->inj = AF(B * HC); m->injraw = AF(B * HC);
    m->tmp = AF(4 * (W > 4096 ? W : 4096));
    m->qa = (int8_t *)rm_aligned(m,RM_SCRATCH,(size_t)B * qmax); m->qad = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->qb = (int8_t *)rm_aligned(m,RM_SCRATCH,(size_t)B * qmax); m->qbd = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->QKV = AF(B * CD); m->Z = AF((size_t)B * ZD); m->BA = AF(B * (m->nemochonk ? (m->nc_gdp_nupd + 1) * nv : 2 * nv)); m->CORE = AF(B * VD);
    m->QP = AF(B * nh * hd * 2); m->KP = AF(B * nkv * hd); m->VP = AF(B * nkv * hd);
    if (m->vres) m->V0 = AF((size_t)B * nkv * hd);
    m->IDX = AF(B * (ih + 1) * (id > 0 ? id : 1)); m->QH = AF(B * nh * hd); m->IQ = AF(B * (ih > 0 ? ih : 1) * (id > 0 ? id : 1)); m->AO = AF(B * nh * hd);
    m->sel = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * (size_t)B * (budget + ratio + 1)); m->nsel = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * B);
    m->tscore = AF((size_t)m->nthreads * ctx * 2);
    m->RL = AF(B * E); m->SG = AF(B); m->Xs = AF((size_t)B * ((K + 1) * D > W ? (K + 1) * D : W));
    m->GU = AF((size_t)B * wide); m->Hs = AF((size_t)B * (wide / 2)); m->DS = AF((size_t)B * (K + 1) * D);
    m->slot_tok = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * B * (K + 1)); m->slot_w = AF(B * (K + 1));
    m->ex_count = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * E); m->ex_start = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * E);
    m->topi = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * B * (K + 1)); m->topw = AF(B * (K + 1));
    m->E = AF(B * (PD > 0 ? PD : 1)); m->KB = AF(B * W); m->VB = AF(B * D); m->GV = AF(W);
    m->hidrows = AF((size_t)B * W); m->cat2 = AF((size_t)B * (2 * D > W ? 2 * D : W));
    if (m->engram_direct)
        m->iobuf = (uint8_t *)aligned_alloc4k((size_t)m->nthreads * 65536);
    if (m->iobuf) rm_count(m,RM_SCRATCH,(size_t)m->nthreads * 65536);
    m->hist = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * (ctx + 1));
    if (m->nemochonk) {
        int ns = m->nc_streams, lat = m->nc_latent, topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        m->NC_H = AF((size_t)B * ns * D);
        m->NC_PRE = AF((size_t)B * ns * D);
        m->NC_LAT = AF((size_t)B * (K + 1) * lat);
        m->NC_IDX_W = AF((size_t)B * (ih > 0 ? ih : 1));
        m->NC_DSA_SC = AF((size_t)B * ctx);
        m->NC_DSA_SEL = (int *)rm_aligned(m, RM_SCRATCH, sizeof(int) * (size_t)B * topk);
        m->NC_DSA_NSEL = (int *)rm_aligned(m, RM_SCRATCH, sizeof(int) * B);
    }
    if (m->gple_dim) {   /* Gemma 4 E-models: per-layer inputs of a chunk, their projection, and a scratch row */
        size_t PW = (size_t)NL * m->gple_dim;
        m->PLI = AF((size_t)B * PW); m->PLP = AF((size_t)B * PW); m->PG = AF(PW > (size_t)B * m->gple_dim ? PW : (size_t)B * m->gple_dim);
    }
    if (m->mla) {
        m->mla_q     = AF((size_t)B * nh * (size_t)(m->mla_nope + m->mla_rope));
        m->mla_qa    = AF((size_t)B * (size_t)(m->mla_q_rank > 0 ? m->mla_q_rank : 1));
        m->mla_kva   = AF((size_t)B * (size_t)(m->mla_kv_rank + m->mla_rope));
        m->mla_qnope = AF((size_t)B * nh * (size_t)m->mla_nope);
        m->mla_qabs  = AF((size_t)B * nh * (size_t)m->mla_kv_rank);
        m->mla_qpe   = AF((size_t)B * nh * (size_t)m->mla_rope);
        m->mla_olat  = AF((size_t)B * nh * (size_t)m->mla_kv_rank);
        m->mla_vout  = AF((size_t)B * nh * (size_t)m->mla_v_dim);
    }
    m->lastx = AF((size_t)(SPEC_MAX + 1) * D);
    if (opt->skip_inputs > 0 && model_has_columns(m)) {   /* input skipping buffers */
        int64_t imax = 0, omax = 0;
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            const QMat *cm[4] = {&m->layers[l].c_in, &m->layers[l].c_out, &m->layers[l].c_gu, &m->layers[l].c_down};
            for (int i = 0; i < 4; i++) if (cm[i]->data) {
                if (cm[i]->rows > imax) imax = cm[i]->rows;
                if (cm[i]->cols > omax) omax = cm[i]->cols;
                if (cm[i]->cols % QBLOCK) { fprintf(stderr, "error: bad column copy in the model file\n"); exit(1); }
            }
        }
        m->skip = opt->skip_inputs > 1 ? 1 : opt->skip_inputs;
        m->skip_min = opt->skip_all ? 0.0f : 0.2f;
        m->sk_cs = (int)imax;
        m->sk_idx = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * (size_t)imax);
        m->sk_c = AF((size_t)(SPEC_MAX + 1) * imax); m->sk_abs = AF(imax);
        m->sk_y = AF((size_t)(SPEC_MAX + 1) * omax);
        m->sk_ps = (size_t)(SPEC_MAX + 1) * omax;
        m->sk_part = AF(m->sk_ps * m->nthreads);
    }
    m->rp = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * 3 * (ctx + 1));
    m->nrp = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * (ctx + 1));
    m->inv_freq = AF(m->c[C_ROT_DIM] / 2 + 1);
    for (int i = 0; i < m->c[C_ROT_DIM] / 2; i++)
        m->inv_freq[i] = (float)(1.0 / pow((double)m->theta, (2.0 * i) / (double)m->c[C_ROT_DIM]));
    if (gg) {
        const VkllmTensor *factors=find_tensor(m,"gguf.rope_factors");
        const float *f=factors?get_f32(m,"gguf.rope_factors"):NULL;
        for (int i=0;i<m->c[C_ROT_DIM]/2;++i)
            m->inv_freq[i]=m->inv_freq[i]*gg->rope_multiplier/(f?f[i]:1.0f);
    }
    {   /* "rope.inv_freq": the converter's own table (Llama-3 / linear / YaRN scaling); its last value is the attention-score multiplier */
        const VkllmTensor *rt = find_tensor(m, "rope.inv_freq");
        int half = m->c[C_ROT_DIM] / 2;
        if (rt) {
            if (rt->nbytes != sizeof(float) * (size_t)(half + 1)) { fprintf(stderr, "error: bad rope.inv_freq in the model file\n"); exit(1); }
            const float *f = get_f32(m, "rope.inv_freq");
            memcpy(m->inv_freq, f, sizeof(float) * (size_t)half);
            m->attn_mul = f[half] > 0 ? f[half] : 1.0f;
        }
        /* length-dependent types: the table for the configured context (transformers recomputes it from the length of each forward pass) */
        const VkllmTensor *dyn = find_tensor(m, "rope.dyn"), *lng = find_tensor(m, "rope.long");
        int rot = m->c[C_ROT_DIM];
        if (dyn && dyn->nbytes == 8) {   /* NTK-aware: base * (factor * len / max - (factor - 1)) ^ (dim / (dim - 2)) once len > max */
            const float *f = get_f32(m, "rope.dyn");
            if ((float)m->ctx > f[1]) {
                double base = m->theta * pow((double)f[0] * m->ctx / f[1] - (f[0] - 1.0), (double)rot / (rot - 2.0));
                for (int i = 0; i < half; i++) m->inv_freq[i] = (float)(1.0 / pow(base, (2.0 * i) / rot));
            }
        }
        if (lng && lng->nbytes == sizeof(float) * (size_t)(2 + 2 * half)) {   /* longrope: the long factors past the original window */
            const float *f = get_f32(m, "rope.long");
            const float *ext = (float)m->ctx > f[0] ? f + 2 + half : f + 2;
            for (int i = 0; i < half; i++) m->inv_freq[i] = (float)(1.0 / ((double)ext[i] * pow((double)m->theta, (2.0 * i) / rot)));
            m->attn_mul = f[1] > 0 ? f[1] : 1.0f;
        }
    }
    if (m->lfm3) {
        /* Only the global layers use the checkpoint's scaling factors. */
        int rot=m->c[C_ROT_DIM];
        m->inv_freq_g=m->inv_freq;
        m->inv_freq=AF(rot/2+1);
        for (int i=0;i<rot/2;++i)
            m->inv_freq[i]=(float)(1.0/pow((double)gg->swa_theta,2.0*i/rot));
        for (int l=0;l<NL;++l)
            if (m->layers[l].full && !m->layers[l].window) m->layers[l].inv=m->inv_freq_g;
    }
    if (m->gemma) {   /* the global layers' RoPE table */
        const VkllmTensor *rg = find_tensor(m, "rope.inv_freq_g");
        if (rg) {
            m->inv_freq_g = get_f32(m, "rope.inv_freq_g");
            for (int l = 0; l < NL; l++) {
                Layer *L = &m->layers[l];
                if (!L->window && rg->nbytes != sizeof(float) * (size_t)(L->hd / 2)) { fprintf(stderr, "error: bad rope.inv_freq_g in the model file\n"); exit(1); }
                L->inv = L->window ? NULL : m->inv_freq_g;
            }
        } else if (gg && gg->gemma4) {
            int g_hd = gg->hd_global > 0 ? gg->hd_global : m->c[C_HEAD_DIM];
            int g_rot = gg->rot_global > 0 ? gg->rot_global : g_hd;
            int g_half = g_hd / 2, g_rot_half = g_rot / 2;
            float g_theta = gg->rope_theta_global > 0.0f ? gg->rope_theta_global : m->theta;
            float *ig = AF(g_half);
            const float *rf = NULL;
            uint64_t rf_n = 0;
            for (int l = 0; l < NL; l++) {
                if (m->layers[l].window) continue;
                char rn[96];
                snprintf(rn, sizeof rn, "layers.%d.rope_freqs.weight", l);
                const VkllmTensor *rt_l = find_tensor(m, rn);
                if (rt_l) { rf = get_f32(m, rn); rf_n = rt_l->shape[0]; break; }
            }
            for (int i = 0; i < g_rot_half && i < g_half; i++) {
                double inv = (1.0 / pow((double)g_theta, (2.0 * i) / (double)g_hd)) * (double)gg->rope_multiplier;
                if (rf && (uint64_t)i < rf_n && isfinite(rf[i]) && rf[i] > 0.0f) {
                    inv = (rf[i] >= 1e20f) ? 0.0 : (inv / (double)rf[i]);
                }
                ig[i] = (float)inv;
            }
            m->inv_freq_g = ig;
            for (int l = 0; l < NL; l++) {
                Layer *L = &m->layers[l];
                L->inv = L->window ? NULL : m->inv_freq_g;
            }
        } else {
            fprintf(stderr, "error: rope.inv_freq_g is missing in the Gemma 4 file\n"); exit(1);
        }
    } else if (m->si) {
        const VkllmTensor *rg = find_tensor(m, "rope.inv_freq_g");
        if (rg) {
            if (rg->nbytes != sizeof(float) * (size_t)(m->c[C_ROT_DIM] / 2)) {
                fprintf(stderr, "error: bad rope.inv_freq_g in the model file\n"); exit(1);
            }
            m->inv_freq_g = get_f32(m, "rope.inv_freq_g");
            for (int l = 0; l < NL; l++)
                if (m->layers[l].full && !m->layers[l].window) m->layers[l].inv = m->inv_freq_g;
        }
    }
    /* GPU offload */
    m->gpu_first = m->gpu_last = 0;
    if (opt->draft_model && opt->draft_model[0]) {
        int ring = weight_env_uint("VKLLM_DFLASH_RING", 1);
        if (ring && (opt->draft_gpu_layers || opt->gpu_layers || opt->gpu_prefill_only)) {
            fputs("DFLASH_RING inactive: pin CPU target and draft, disable GPU prefill\n",stderr);
            ring = 0;
        }
        if (df_load(m, opt->draft_model, ring) != 0) { model_free(m); return NULL; }   /* before the GPU plan: undo snapshots */
    }
    m->copy_max = opt->copy_max > 0 ? opt->copy_max : 16;
    if (m->copy_max > SPEC_MAX) m->copy_max = SPEC_MAX;
    m->copy_strong = opt->copy_strong ? opt->copy_strong : 8;
    m->copy_cap = m->copy_max;
    if (m->df.present && opt->copy_ahead && m->spec_cap < m->copy_max) m->spec_cap = m->copy_max;   /* room for a copy block */
    int cpu_only = !opt->gpu_layers && !opt->draft_gpu_layers && !opt->gpu_prefill_only &&
                   !m->ink && !m->qsp && !m->qssd;
    (void)cpu_only;
    if (env_bool_default("VKLLM_DFLASH_REPLAY", 1)) {
        m->df_replay = !m->lfm2 && !m->ink && !m->qsp && !m->qssd && (P->on || m->df.on) &&
            m->spec_cap >= 2 && !(opt->solospec && *opt->solospec) &&
            (m->c[C_FAMILY] == FAMILY_QWEN35 || m->c[C_FAMILY] == FAMILY_QWEN4) &&
            m->c[C_LIN_DK] == REPLAY_DIM && m->c[C_LIN_DV] == REPLAY_DIM && m->c[C_LIN_NV] > 0 &&
            !rm_store(m)->evidence_role;
        if ((m->df.on && !m->df.v2) || profile)
            fprintf(stderr, "DFLASH_REPLAY active=%d depth=%d undo_bytes_per_linear_layer=%zu\n",
                    m->df_replay, m->spec_cap, sizeof(float) * undo_elements(m, m->spec_cap));
    }
#ifdef GROUPED_Q8_ATTENTION
    if (getenv("VKLLM_Q8_MIN_CONTEXT")) {
        if (cpu_only) m->q8_min_context = (int)weight_env_uint("VKLLM_Q8_MIN_CONTEXT", INT_MAX);
        fprintf(stderr, "Q8_GROUPING min_context=%d (eligible dense CPU Q8 rows only)\n", m->q8_min_context);
    }
#if defined(VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION) && VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION
    else m->q8_min_context = -1;
#endif
#endif
    int df_gpu_want = m->df.present && opt->draft_gpu_layers != 0 && !m->ink;
    int gpo = 0;   /* gpu_prefill_only took over: prefill-sized chunks run on the GPU, decode on the CPU (decided below) */
    m->lut_mode = lut_resolve_mode(g_lut_mode);
    m->lut_prec = lut_resolve_prec(g_lut_prec);
    lut_plan_init_host(m->lut_mode, m->lut_prec, 0, 1, 1, 0, 0, 16, 0.0, 0.0, 0u, &rm_store(m)->lut_plan);
    if ((m->qsp > 0 || m->qssd) && (opt->gpu_layers != 0 || opt->gpu_prefill_only))
        fprintf(stderr, "note: kv_sparse_pages / kv_ssd keep the attention on the CPU (the GPU attention path is not paged)\n");
    int is_bitnet_cpu = (m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 16)) ||
                        rm_view(m)->attn_sub_norm != NULL || rm_view(m)->ffn_sub_norm != NULL;
    if (is_bitnet_cpu && (opt->gpu_layers != 0 || opt->gpu_prefill_only))
        fprintf(stderr, "gpu: native ternary / BitNet layers run on the CPU LUT engine; using the CPU\n");
    const int ink_open = opt->gpu_layers != 0 && m->ink;
    const int route_open = !is_bitnet_cpu && !(m->qsp > 0 || m->qssd) && (opt->gpu_layers != 0 || opt->gpu_prefill_only || df_gpu_want);
    if (!route_open && (opt->gpu_layers || opt->gpu_prefill_only || df_gpu_want))
        rm_store(m)->route_reason="paged-cpu";
    if (ink_open || route_open) {
        if (!gate) m->gpu = gpu_open(opt->gpu_device);
        else if (!gate->failed) {
            char why[192] = "";
            if (gpu_open_checked(opt->gpu_device, gate->expected, &m->gpu, why, sizeof why) != 0) {
                gate->failed = 1;
                fprintf(stderr, "gpu: checked open failed (%s); no retry or device substitution\n", why);
            }
        }
        rm_store(m)->route_reason=m->gpu?"opened":gate && gate->failed?"admission-failed":"open-failed";
        if (m->gpu) gpu_set_fmoe(m->gpu, g_fmoe_enabled);
        if (gate && gate->failed && (require_target || require_draft || gate->explicit_device)) { model_free(m); return NULL; }
    }
    if (ink_open) {
        if (m->gpu) {
            if (gpu_ink_setup(m->gpu, session_graph(m), opt->gpu_expert_cache) == 0) {
                m->ink->gpu_on = 1; m->gpu_first = 0; m->gpu_last = NL;
                for (int l = 0; l < NL; l++) m->layers[l].gpu = 1;
            } else if (gpu_failed(m->gpu)) { model_free(m); return NULL; }
            else { abandon_gpu(m,"ink-setup-failed"); }
        }
    } else if (route_open) {
        if (m->gpu && df_gpu_want) gpu_df_want(m->gpu, session_graph(m), opt->draft_gpu_layers > 0);
        gpo = m->gpu && opt->gpu_prefill_only && !m->ink;
        if (gpo && m->c[C_IDX_DIM] > 0) {   /* the indexer's GPU ring is not the CPU's: its layer state could not cross the boundary */
            gpo = 0;
            rm_store(m)->route_reason="indexed-prefill-unsupported";
            fprintf(stderr, "gpu: gpu_prefill_only does not work with this model's sparse indexer; routing by gpu_layers\n");
        }
        if (m->gpu && (opt->gpu_layers != 0 || gpo)) {
            gpu_moe_options(m->gpu, opt->moe_prefill_gpu, opt->prompt_refill, opt->kv_initial);
            gpu_moe_min(m->gpu, opt->moe_prefill_min);
            {
                char vkv_dir[1024] = "";
                if (gpu_tiered_ssd && opt->kv_ssd && opt->kv_ssd[0]) {
                    /* Strip filename if user passed a .bin file path, keep directory for per-layer NVMe spill */
                    snprintf(vkv_dir, sizeof vkv_dir, "%s", opt->kv_ssd);
                    size_t slen = strlen(vkv_dir);
                    if (slen > 4 && !strcmp(vkv_dir + slen - 4, ".bin")) {
                        char *sep = strrchr(vkv_dir, '/'), *bs = strrchr(vkv_dir, '\\');
                        if (bs && (!sep || bs > sep)) sep = bs;
                        if (sep) *sep = 0;
                    }
                } else if (rp_local_cache_dir(vkv_dir, sizeof vkv_dir) != 0) {
                    vkv_dir[0] = 0;
                }
                int vkv_tok = g_gpu_kv_max < 0 ? (m->ctx > 8192 ? 4096 : 0) : g_gpu_kv_max;
                if (gpu_tiered_ssd && vkv_tok <= 0 && m->ctx > 512) vkv_tok = m->ctx > 4096 ? 4096 : 256;
                gpu_vkv_set_tier_config(m->gpu, g_kv_ram_mb, vkv_dir, 1);
                gpu_kv_virtual(m->gpu, vkv_tok, vkv_dir);
                if (vkv_tok > 0 && m->ctx > vkv_tok) {
                    fprintf(stderr, "gpu: 3-tier composable block KV: VRAM %d tok -> RAM %d MB -> async NVMe (%s)\n",
                            vkv_tok, g_kv_ram_mb, vkv_dir[0] ? vkv_dir : "temp");
                }
            }
            kv_pick(m, opt, m->gpu);   /* before the plan: the caches of the full-attention layers are part of what it fits into VRAM */
            if (gpo && m->kvt != KV_F16) {   /* both sides share the cache bytes, so both must store them the same: exact f16 only */
                if (opt->kv_type > 0) fprintf(stderr, "note: gpu_prefill_only keeps the key/value cache in f16 (kv_type %s would not round-trip)\n",
                                              opt->kv_type == 1 ? "q8" : "q4");
                m->kvt = KV_F16; m->kv_row = kv_row_bytes(KV_F16, m->c[C_HEAD_DIM]); m->kv_gb = m->kv_f16_gb;
                for (int l = 0; l < NL; l++) m->layers[l].kv_row = kv_row_bytes(KV_F16, m->layers[l].hd);
            }
            int layers_wanted = opt->gpu_layers < 0 && opt->auto_gpu_limit > 0 ? opt->auto_gpu_limit : opt->gpu_layers;
            int split_ok = 0, split_dev0 = -1, split_dev1 = -1;
            double split_r0 = 0.0, split_r1 = 0.0;
            if (g_gpu_split_spec[0] && !gpo && !m->ink && NL >= 2) {
                int d0 = -1, d1 = -1;
                double r0 = 0.0, r1 = 0.0;
                if (sscanf(g_gpu_split_spec, "%d:%lf,%d:%lf", &d0, &r0, &d1, &r1) == 4 && d0 >= 0 && d1 >= 0 && r0 > 0 && r1 > 0) {
                    split_dev0 = d0; split_dev1 = d1; split_r0 = r0; split_r1 = r1; split_ok = 1;
                } else if (sscanf(g_gpu_split_spec, "%lf,%lf", &r0, &r1) == 2 && r0 > 0 && r1 > 0) {
                    GpuCatalog cat;
                    if (gpu_catalog(&cat) == GPU_CATALOG_OK) {
                        int found[2] = {-1, -1}, nf = 0;
                        for (int ci = 0; ci < cat.count && nf < 2; ci++) {
                            if (cat.dev[ci].usable_index >= 0 && cat.dev[ci].kind != 4)
                                found[nf++] = cat.dev[ci].raw_index;
                        }
                        if (nf == 2) { split_dev0 = found[0]; split_dev1 = found[1]; split_r0 = r0; split_r1 = r1; split_ok = 1; }
                        else fprintf(stderr, "note: --gpu-split %s needs 2 Vulkan GPUs (found %d); using single GPU (pass DEV0:R0,DEV1:R1 to split across explicit indices)\n", g_gpu_split_spec, nf);
                    }
                } else {
                    fprintf(stderr, "note: ignoring invalid --gpu-split '%s' (expected R0,R1 or DEV0:R0,DEV1:R1)\n", g_gpu_split_spec);
                }
            }
            int n_gpu = 0;
            if (split_ok) {
                int tot_want = layers_wanted > 0 && layers_wanted < NL ? layers_wanted : NL;
                int want0 = (int)llround((double)tot_want * split_r0 / (split_r0 + split_r1));
                if (want0 < 1) want0 = 1;
                if (want0 >= tot_want) want0 = tot_want - 1;
                int want1 = tot_want - want0;
                if (!gate && split_dev1 != opt->gpu_device) {
                    gpu_close(m->gpu);
                    m->gpu = gpu_open(split_dev1);
                    if (m->gpu) {
                        gpu_set_fmoe(m->gpu, g_fmoe_enabled);
                        gpu_moe_options(m->gpu, opt->moe_prefill_gpu, opt->prompt_refill, opt->kv_initial);
                        gpu_moe_min(m->gpu, opt->moe_prefill_min);
                    }
                }
                int n1 = m->gpu ? gpu_plan_range(m->gpu, session_graph(m), NL, want1, opt->gpu_experts, opt->gpu_expert_cache, opt->auto_cache_base) : 0;
                int mid = NL - n1;
                for (int l = mid; m->gemma && l < NL; l++)
                    if (m->layers[l].kv_src >= 0 && m->layers[l].kv_src < mid) { mid = m->layers[l].kv_src; l = mid; }
                n1 = NL - mid;
                int n0 = 0;
                if (n1 > 0 && mid > 0) {
                    Gpu *aux = gpu_open(split_dev0);
                    if (aux) {
                        gpu_set_fmoe(aux, g_fmoe_enabled);
                        gpu_moe_options(aux, opt->moe_prefill_gpu, opt->prompt_refill, opt->kv_initial);
                        gpu_moe_min(aux, opt->moe_prefill_min);
                        n0 = gpu_plan_range(aux, session_graph(m), mid, want0, opt->gpu_experts, opt->gpu_expert_cache, opt->auto_cache_base);
                        if (n0 > 0) {
                            rm_store(m)->gpu_aux = aux;
                            rm_store(m)->gpu_split_mid = mid;
                            rm_store(m)->gpu_aux_dev = split_dev0;
                            rm_store(m)->gpu_main_dev = split_dev1;
                            fprintf(stderr, "gpu: split [dev %d: layers %d-%d (%s)] -> [dev %d: layers %d-%d (%s)]\n",
                                    split_dev0, mid - n0, mid - 1, gpu_name(aux),
                                    split_dev1, mid, NL - 1, gpu_name(m->gpu));
                        } else {
                            gpu_close(aux);
                        }
                    }
                }
                n_gpu = n0 + n1;
            } else {
                n_gpu = gpu_plan(m->gpu, session_graph(m), gpo ? -1 : layers_wanted, opt->gpu_experts, opt->gpu_expert_cache, opt->auto_cache_base);
            }
            if (n_gpu<=0) rm_store(m)->route_reason="no-layers-fit";
            if (gpo && n_gpu != NL) {   /* a chunk rests whole on the GPU or whole on the CPU: a partial fit cannot hand the state over */
                fprintf(stderr, "gpu: gpu_prefill_only needs every layer in GPU memory (%d of %d fit); prefill stays on the CPU\n", n_gpu, NL);
                gpo = 0; n_gpu = 0;
                rm_store(m)->route_reason="prefill-incomplete-fit";
            }
            if (n_gpu > 0) { m->gpu_first = NL - n_gpu; m->gpu_last = NL; }
            for (int l = m->gpu_first; m->gemma && l < m->gpu_last; l++)   /* a layer on the GPU shares the cache of a layer on the GPU */
                if (m->layers[l].kv_src >= 0 && m->layers[l].kv_src < m->gpu_first) { m->gpu_first = m->layers[l].kv_src; l = m->gpu_first; }
            if (gpo) gpu_po_set(m->gpu, 1);   /* the CPU keeps every layer's state below: the layers' `gpu` flags stay 0 */
            else for (int l = m->gpu_first; l < m->gpu_last; l++) m->layers[l].gpu = 1;
        }
    }
    if (!m->kv_row) kv_pick(m, opt, NULL);   /* no GPU (or Inkling-2): the cache lives in RAM */
    if (opt->control_vector && opt->control_vector[0]) cvec_load(m, opt);
    for (int l = 0; l < NL; l++) {
        m->layers[l].rp = m->rp;
        if (!m->ink) alloc_layer_state(m, &m->layers[l], P->on || m->df.on || lr_spec);
        if (m->df_replay && !m->layers[l].gpu && !m->layers[l].full && !m->layers[l].short_conv && !m->layers[l].S_snap) {
            fputs("error: could not allocate DFlash replay storage\n", stderr);
            model_free(m);
            return NULL;
        }
    }
    if (m->ink) { ink_alloc(m); m->softcap = m->ink->softcap; }
    /* Task 4.6.1: the Quest selection buffers and the kv_ssd spill file layout (one record per
       page = the K rows then the V rows, layer by layer in layer order) */
    if (m->qsp > 0) {
        m->qsel_w = (KV_PAGE_SINK + KV_PAGE_LOCAL) * KV_PAGE_TOKENS + (m->qsp + 2) * KV_PAGE_TOKENS;
        m->qsel = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * (size_t)m->qsel_w);   /* one decode row: quest only runs for T == 1 */
        m->qnsel = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int));
        m->qscore = AF((size_t)m->qnbl);
        rm_store(m)->qscore_mid = AF((size_t)m->qnbl);
        rm_store(m)->qcache_pages = (int *)calloc((size_t)NL * (size_t)m->qsp, sizeof(int));
    }
    if (m->qssd) {
        uint64_t off = 0; int any = 0;
        for (int l = 0; l < NL; l++)
            if (m->layers[l].qpb) { m->qoff[l] = off; off += (uint64_t)m->layers[l].qpb * (uint64_t)m->qnbl; any = 1; }
        if (!any || kv_file_open(&m->kfile, m->qpath)) {
            if (!any) fprintf(stderr, "note: this model has no paged attention cache (kv_ssd ignored)\n");
            else fprintf(stderr, "note: cannot create the kv_ssd spill file \"%s\" - keeping the whole cache in RAM\n", m->qpath);
            m->qssd = 0;
        } else
            fprintf(stderr, "kv_ssd: cold pages spill to \"%s\" (%.1f GB at full context, %d hot pages a layer)\n",
                    m->qpath, off / 1e9, m->qhot);
    }
    if (m->gpu && !m->ink && m->gpu_last > m->gpu_first && session_upload(m)) {
        rm_store(m)->route_reason="upload-failed";
        /* Managed plans also materialize optional GPU placement as a positive
           count. Only the admission decision knows whether it was pinned. */
        int manual_required = !gate && (opt->gpu_layers > 0 || opt->gpu_prefill_only);
        if (gpu_failed(m->gpu) || require_target || require_draft || manual_required) {
            report_device(m,"abandon");
            fprintf(stderr, "gpu: GPU setup failed for the required target route\n");
            model_free(m); return NULL;
        }
        fprintf(stderr, "warning: GPU setup failed, running on the CPU only\n");
        /* Release partial device allocations before creating CPU state. */
        abandon_gpu(m,"upload-failed");
        for (int l = m->gpu_first; l < m->gpu_last; l++) {
            Layer *L = &m->layers[l]; int need_cpu = L->gpu;
            L->gpu = L->gpu_experts = 0;
            if (need_cpu) alloc_layer_state(m, L, P->on || m->df.on);  /* prefill-only already owns CPU state */
            if (m->df_replay && !L->full && !L->short_conv && !L->S_snap) {
                fputs("error: could not allocate DFlash replay storage\n", stderr);
                model_free(m); return NULL;
            }
        }
        m->gpu_first = m->gpu_last = 0;
        gpo = 0; if (m->gpu) gpu_po_set(m->gpu, 0);
    }
    if (m->gpu && df_gpu_want && gpu_df_setup(m->gpu, session_graph(m)) == 0) m->df_gpu = 1;
    if (gpu_failed(m->gpu)) { model_free(m); return NULL; }
    if (m->gpu && opt->gpu_head != 0 && (!m->ink || env_bool_default("VKLLM_INK_GPU_HEAD", 1)) && !gpo && m->gpu_last == NL && m->gpu_first < NL && gpu_head_setup(m->gpu, session_graph(m), 1) == 0) m->head_gpu = 1;
    if (gpu_failed(m->gpu)) { model_free(m); return NULL; }
    if (m->gpu) gpu_set_replay(m->gpu, opt->gpu_replay);
    if (m->gpu && !m->df_gpu && opt->gpu_layers == 0 && !m->ink && !gpo)
        abandon_gpu(m,df_gpu_want?"draft-setup-failed":rm_view(m)->route_reason);
    if (gate && ((require_target && (m->gpu_last <= m->gpu_first ||
                                       (opt->gpu_layers > 0 && m->gpu_last - m->gpu_first < opt->gpu_layers))) ||
                  (require_draft && opt->draft_model && *opt->draft_model && !m->df_gpu))) {
        fprintf(stderr, "gpu: the model cannot satisfy the explicit GPU route or layer count\n");
        if (m->gpu) report_device(m,"abandon");
        model_free(m); return NULL;
    }
    if (P->on) {
        P->rp = (int *)rm_aligned(m,RM_SCRATCH,sizeof(int) * 3 * (ctx + 1));
        P->L.rp = P->rp;
        alloc_layer_state(m, &P->L, 0);
        P->pend = AF(W); P->spec_hid = AF((size_t)(SPEC_MAX + 1) * W); P->chain = AF(W);
        P->logits = AF(m->c[C_VOCAB]);
        P->hc_chain = env_bool_default("VKLLM_MTP_HC_CHAIN", 0);
        P->hc_margin = env_float_default("VKLLM_MTP_HC_MARGIN", 5.5f);
        P->moe_margin = env_float_default("VKLLM_MTP_MOE_MARGIN", m->c[C_EXPERTS] > 0 ? 2.0f : 0.0f);
    }
    if (opt->solospec && opt->solospec[0]) {
        /* Restoring a completed sparse prefix does not validate speculative rollback.
           Inkling, DFlash and device-owned state also need separate undo coverage. */
        if (m->ink || m->qsp || m->qssd || m->df.on || m->head_gpu ||
            (m->gpu_last > m->gpu_first && !model_gpu_prefill_only(m)))
            fprintf(stderr, "note: solospec requires CPU-owned target state, without Inkling, paged KV or DFlash; adapter disabled\n");
        else solospec_load(m, opt->solospec);
    }
    m->draft_v = opt->draft_words > 0 && opt->draft_words < m->c[C_VOCAB] ? opt->draft_words : m->c[C_VOCAB];
    m->d_strict = opt->draft_strict;
    m->copy_on = opt->copy_ahead || (lr_spec && env_bool_default("VKLLM_AUTO_COPY", 1));
    m->syntax_spec = env_bool_default("VKLLM_SYNTAX_SPEC", 1);
    m->ex_prefetch = env_bool_default("VKLLM_CPU_EX_PREFETCH", 1);
    if (m->lut_mode != LUT_MODE_OFF) {
        size_t h_cap = 0u, b_cap = 0u;
        size_t tot_lut = lut_compute_scratch_bytes(
            NULL, m->dir, m->ndir, m->c, m->hdm, m->imax, m->gple_dim,
            m->df.on, m->df.on ? m->df.feat_w : 0, m->df.on ? m->df.H : 0,
            m->df.on ? m->df.nh * m->df.hd : 0, m->df.on ? m->df.I : 0,
            m->lut_mode, m->lut_prec, &h_cap, &b_cap);
        uint8_t *lbuf = tot_lut ? (uint8_t *)rm_aligned(m, RM_SCRATCH, tot_lut) : NULL;
        if (lbuf) {
            rm_store(m)->lut_scratch   = lbuf;
            rm_store(m)->lut_hoist_cap = h_cap;
            rm_store(m)->lut_batch_cap = b_cap;
        }
        lut_plan_init_host(m->lut_mode, m->lut_prec, m->gpu != NULL, 1, 1, 0, 0, 16,
                           0.0, 0.0, lbuf ? tot_lut : 0u, &rm_store(m)->lut_plan);
        fprintf(stderr, "lut: %s (%s, %s activation tables, %.1f KB scratch)\n",
                lut_mode_name(m->lut_mode), lut_isa_name(),
                m->lut_prec == LUT_PREC_FP32 ? "fp32" : "int16",
                (double)(lbuf ? tot_lut : 0u) / 1024.0);
    } else {
        lut_plan_init_host(m->lut_mode, m->lut_prec, m->gpu != NULL, 1, 1, 0, 0, 16,
                           0.0, 0.0, 0u, &rm_store(m)->lut_plan);
    }
    {
        int want_lut_compile = g_lut_compile || env_bool_default("VKLLM_LUT_COMPILE", 0);
        uint64_t lut_cap = g_lut_cache_max_bytes;
        if (((m->lut_mode != LUT_MODE_OFF && lut_cap > 0u) || want_lut_compile) &&
            !gg && !opt->loopres && !dense_pilot &&
            m->mf.base && m->ndir > 0) {
            lut_cache_setup_model(m, want_lut_compile, lut_cap);
        }
    }
    if (opt->fast_scores) build_head2(m, opt->fast_scores == 2);
    weight_io_init(m,opt->preload?opt->ram_budget:0.0);
#if defined(__x86_64__) || defined(_M_X64)
    int rp_cache_active = rp_inplace_active;
    if (!rp_cache_active && (opt->repack || opt->repack_experts) && opt->repack_cache &&
        env_bool_default("VKLLM_REPACK_CACHE", 1) &&
        !gg && !m->ink && !opt->loopres && !dense_pilot &&
        !rm_store(m)->evidence_role && path && path[0] && path[0] != '<') {
        rp_cache_active = rp_cache_setup(m, path, opt->repack, opt->repack_experts);
    }
#endif
    if (opt->preload) {   /* host RAM pressure guard (ram_budget): preload dense weights and as many routed
                             experts as the budget holds; the rest of the experts stay disk-backed (NVMe reads per miss) */
        uint64_t eoff = m->ple.table.data ? m->ple.table_file_off : 0, esz = m->ple.table.data ? m->ple.table.row_bytes * m->ple.table.rows : 0;
        double budget = opt->ram_budget;
        if (budget <= 0) {
            uint64_t total = sys_ram_total();
            if (total) {
                double gb = total / 1e9, reserve = gb * 0.12;
                if (reserve < 2.5) reserve = 2.5;
                if (reserve > 8.0) reserve = 8.0;
                budget = gb - reserve - 1.0;
                if (budget < 2.0) budget = 2.0;
            } else budget = (double)(m->mf.size / 1e9);   /* the RAM size is unknown: preload everything, as before */
            uint64_t avail = sys_ram_avail();
            if (avail > 0) {
                double agb = (double)avail / 1e9;
                double ahead = total ? ((double)total / 1e9) * 0.06 : 3.0;
                if (ahead < 3.0) ahead = 3.0;
                if (ahead > 6.0) ahead = 6.0;
                double abudget = agb - ahead;
                if (abudget < 1.0) abudget = 1.0;
                if (abudget < budget) budget = abudget;
            }
        }
        uint64_t cap = budget >= (double)UINT64_MAX/1e9 ? UINT64_MAX : (uint64_t)(budget * 1e9);
        int ex_policy=m->weight_io && m->weight_io->mode;
        if (ex_policy) {   /* common dense preload; routed pairs are admitted by observed reuse */
            uint64_t owned=m->weight_io->owned;
            cap=cap>owned ? cap-owned : 0;
        }
        int demand_routed = ex_policy || (opt->ram_budget <= 0 && m->c[C_EXPERTS] > 0 && (m->mf.size - esz) > cap);
        int has_rp_cache = rm_store(m)->rp_mf.base != NULL;
        if (!demand_routed && !has_rp_cache && (cap >= m->mf.size - esz || m->ndir < 1)) {   /* unchanged directory control */
            if (esz) { rm_prefetch(m,m->mf.base, eoff); rm_prefetch(m,m->mf.base + eoff + esz, m->mf.size - eoff - esz); }
            else rm_prefetch(m,m->mf.base, m->mf.size);
        } else {
            uint64_t tier = 0, disk = 0, dense_all = 0, dense_in = 0; long ram_x = 0, disk_x = 0; int pass;
            for (pass = 0; pass < 2; pass++)   /* dense first, then the routed experts, until the budget is spent */
                for (int i = 0; i < m->ndir; i++) {
                    const VkllmTensor *t = &m->dir[i];
                    uint64_t extent=gg?model_meta_gguf_tensor(gg_meta,(uint32_t)i)->source_bytes:t->nbytes;
                    int is_x = strstr(t->name, ".mlp.experts.") != NULL;
                    if (is_x != pass) continue;
                    if (esz && t->offset >= eoff && t->offset < eoff + esz) continue;   /* the Engram table has its own plan */
                    if (is_x && demand_routed) { disk+=extent;disk_x++;continue; }
                    const void *p_addr = m->mf.base + t->offset;
                    uint64_t p_ext = extent;
#if defined(__x86_64__) || defined(_M_X64)
                    if (has_rp_cache && t->ndim >= 2 && t->ndim <= 4) {
                        const RpMat *e = rp_find(m->mf.base + t->offset, (int)t->type, (int)t->shape[t->ndim - 1]);
                        if (e && e->mapped) { p_addr = e->rp.data; p_ext = (uint64_t)e->nbytes; }
                    }
#endif
                    if (!is_x) dense_all += p_ext;
                    if (p_ext > cap - tier) { if (is_x) { disk += p_ext; disk_x++; } continue; }
                    rm_prefetch(m, p_addr, (size_t)p_ext);
                    tier += p_ext;
                    if (is_x) ram_x++; else dense_in += p_ext;
                }
            if (dense_in < dense_all)
                fprintf(stderr, "host RAM pressure guard: the dense weights (%.1f GB) also do not fit the %.2f GB ram_budget behind the OS/desktop headroom (%.1f preloaded); raise ram_budget if you have the memory\n",
                        dense_all / 1e9, budget, dense_in / 1e9);
            else if (demand_routed)
                fprintf(stderr,"host RAM plan: %.2f GB budget, %.2f GB dense prefetch requested, %.1f GB routed tensors left to demand policy\n",
                        budget,tier/1e9,disk/1e9);
            else
                fprintf(stderr, "host RAM plan: %.2f GB budget, %.2f GB prefetch requested (%ld of %ld routed tensors requested; %.1f GB left to demand)\n",
                        budget, tier / 1e9, ram_x, ram_x + disk_x, disk / 1e9);
        }
    }
    /* Task 4.6.3: repack = on: the dense matrices the CPU multiplies get their pre-transposed
       RAM copies (the original file-backed blocks stay the source of truth). Layers whose dense
       weights live on the GPU are not duplicated (their CPU path is never taken); with
       gpu_prefill_only the decode rows run on the CPU, so every layer is repacked there. */
#if defined(__x86_64__) || defined(_M_X64)
    if (opt->repack && !rp_cache_active) {
        int n0 = g_rp_n;
        if (!m->ink) {
            for (int l = 0; l < NL; l++)
                if (!m->layers[l].gpu) rp_layer(m, &m->layers[l]);
            if (P->on) rp_layer(m, &P->L);
            if (m->HCn > 1) { rp_mat(m, &m->final_hc.down); rp_mat(m, &m->final_hc.up); rp_mat(m, &m->final_hc.inj); }
            rp_mat(m, &m->gple_proj);
            if (!rm_store(m)->evidence_role) { rp_mat(m, &m->ple.key); rp_mat(m, &m->ple.value); }
        }
        fprintf(stderr, "repack: %d dense matrices pre-transposed at load time (+%.2f GB RAM; the 4-row kernel streams groups instead of transposing per token)%s\n",
                g_rp_n - n0, rp_bytes(m) / 1e9,
                g_rp_n - n0 ? "" : "  [note: nothing matched - the weights run on the GPU or are not Q8/Q4/KF4]" );
    }
    if (opt->repack_experts && !m->ink && !rp_cache_active) {
        int n0 = g_rp_n;
        double b0 = rp_bytes(m);
        if (P->on && P->L.moe && !P->L.gpu_experts) {
            SysMemorySnapshot ms;
            sys_memory_snapshot(&ms);
            uint64_t need = (uint64_t)P->L.ex_gate_up.rows * P->L.ex_gate_up.row_bytes +
                            (uint64_t)P->L.ex_down.rows * P->L.ex_down.row_bytes;
            uint64_t floor_bytes = need + (4096ull << 20);
            if (((ms.valid & SYS_MEM_HOST_AVAILABLE) && ms.host_available_bytes < floor_bytes) ||
                ((ms.valid & SYS_MEM_COMMIT_ROOM) && ms.commit_room_bytes < floor_bytes)) {
                fprintf(stderr, "note: repack_experts: skipping MTP draft layer to preserve >= 4.0 GiB host RAM/commit headroom\n");
            } else {
                rp_mat(m, &P->L.ex_gate_up);
                rp_mat(m, &P->L.ex_down);
            }
        }
        for (int l = 0; l < NL; l++) {
            if (!m->layers[l].moe || m->layers[l].gpu_experts) continue;
            SysMemorySnapshot ms;
            sys_memory_snapshot(&ms);
            uint64_t need = (uint64_t)m->layers[l].ex_gate_up.rows * m->layers[l].ex_gate_up.row_bytes +
                            (uint64_t)m->layers[l].ex_down.rows * m->layers[l].ex_down.row_bytes;
            uint64_t floor_bytes = need + (4096ull << 20);
            if (((ms.valid & SYS_MEM_HOST_AVAILABLE) && ms.host_available_bytes < floor_bytes) ||
                ((ms.valid & SYS_MEM_COMMIT_ROOM) && ms.commit_room_bytes < floor_bytes)) {
                fprintf(stderr, "note: repack_experts: stopping before layer %d to preserve >= 4.0 GiB host RAM/commit headroom\n", l);
                break;
            }
            rp_mat(m, &m->layers[l].ex_gate_up);
            rp_mat(m, &m->layers[l].ex_down);
        }
        fprintf(stderr, "repack_experts: %d routed expert tensors pre-transposed into 2 MB huge pages (+%.2f GB RAM)\n",
                g_rp_n - n0, (rp_bytes(m) - b0) / 1e9);
    }
#else
    if (opt->repack) fprintf(stderr, "note: repack is x86-only (the AVX2 4-row kernel); loading untransposed\n");
    if (opt->repack_experts) fprintf(stderr, "note: repack_experts is x86-only (the AVX2 4-row kernel); loading untransposed\n");
#endif
    /* Freeze the real undo capacity only after GPU upload/fallback and SoloSpec
       setup. A direct FWD_SPEC caller must not access absent CPU or GPU snapshots.
       Plain attention undoes by position alone. GPU recurrent state_bytes() reserves
       SPEC_MAX copies only when MTP or DFlash tensors were present at upload. */
    m->verify_cap = m->ink ? (env_bool_default("VKLLM_INK_SPEC", 1) ? SPEC_MAX : -1)
                  : (m->loopres && !lr_spec) ? -1
                  : (m->mtp.on || m->df.on || m->ss || lr_spec ? m->spec_cap : SPEC_MAX);
    if (!m->ink) {
        for (int l = 0; l < NL; ++l) if (!m->layers[l].full) {
            const Layer *L = &m->layers[l];
            int cap = L->gpu ? (m->mtp.present || m->df.present ? SPEC_MAX : 0) : (L->S_snap ? m->spec_cap : 0);
            if (m->verify_cap > cap) m->verify_cap = cap;
        }
    }
    model_reset(m);
    return m;
}
#undef AF

Model *model_load_admitted(const char *path, const ModelOptions *opt, ModelGpuAdmission *gate,
                           int require_target, int require_draft) {
    return model_load_impl(path,opt,gate,require_target,require_draft,NULL);
}
Model *model_load_gguf_admitted(ModelMeta *meta, const ModelOptions *opt,
                                ModelGpuAdmission *gate,int require_target) {
    const ModelGgufInfo *gg=model_meta_gguf_info(meta);
    ModelMemory ledger;
    if (!gg || !opt || model_memory_estimate(meta,opt,pool_size(),0,1,0,0,&ledger)) {
        fputs("error: GGUF needs supported placement and context within its declared limit\n",stderr);
        model_meta_free(meta);return NULL;
    }
    SysMemorySnapshot mem;
    sys_memory_snapshot(&mem);
    if (!(mem.valid&SYS_MEM_HOST_AVAILABLE)) {
        fputs("error: GGUF live loading requires known available host RAM before allocating converted weights\n",stderr);
        model_meta_free(meta);return NULL;
    }
    if (ledger.host_peak>mem.host_available_bytes) {
        fprintf(stderr,"error: GGUF conservative host plan %" PRIu64 " B exceeds %" PRIu64
                " B currently available; lower context/batch or turn repack off\n",ledger.host_peak,mem.host_available_bytes);
        model_meta_free(meta);return NULL;
    }
    return model_load_impl("<validated local GGUF>",opt,gate,require_target,0,meta);
}
Model *model_load_gguf(ModelMeta *meta,const ModelOptions *opt) {
    return model_load_gguf_admitted(meta,opt,NULL,0);
}

void model_free(Model *m) {
    if (!m) return;
    free(m->hc_work);
    loopres_close(m->loopres);
    model_dense_imatrix_end(m);
    model_copy_index_end(m);
    free(m->ac); m->ac = NULL;
    model_draft_words_end(m);
    if (m->qssd) kv_file_close(&m->kfile);   /* Task 4.6.1: also removes the temporary spill file */
    free(m->qpath);
    aligned_free(rm_store(m)->qscore_mid);
    free(rm_store(m)->qcache_pages);
    free(m->moe_jobs);
    weight_io_free(m);
    snap_pool_release(rm_store(m)->snap_pool);
#ifdef VKLLM_METAL
    apple_compute_destroy(m->apple);
#endif
    if (rm_store(m)->gpu_aux) { gpu_close(rm_store(m)->gpu_aux); rm_store(m)->gpu_aux = NULL; }
    if (m->gpu) gpu_close(m->gpu);
    if (m->ink) ink_free_cpu(m);
    raw_close(&m->raw);
    aligned_free(m->iobuf);
    if (!model_is_gguf(m)) {
        tok_free(&m->tok);
        unmap_file(&m->mf);
    }
    if (m->df.present) unmap_file(&m->df.mf);
    free_huge((void *)m->head2.data, m->head2.row_bytes * (size_t)m->head2.rows); free(m->cand); free(m->candv); free(m->ncand); free(m->mcand); free(m->mcandv); free(m->hsel); free(m->cthr); free(m->dseen); free(m->dx);
#if defined(__x86_64__) || defined(_M_X64)
    rp_free_model(m);   /* Task 4.6.3: the pre-transposed weight copies of this model */
#endif
    unmap_file(&rm_store(m)->rp_mf);
    lut_cache_close(&rm_store(m)->lut_cache);
    aligned_free(rm_store(m)->lut_scratch);
    free(rm_store(m)->attn_sub_norm);
    free(rm_store(m)->ffn_sub_norm);
    ss_free(m->ss);
    free(m->cvec_dyn);
    m->cvec_dyn = NULL;
    lora_runtime_free(m->lora);
    m->lora = NULL;
    m->lora_active = 0;
    if (model_is_gguf(m)) {
        ModelStorage *r=rm_store(m);
        free(r->gguf_allocation);
        model_meta_free(r->gguf_meta);
    }
    /* other buffers are released by the OS at exit */
    free(m);
}

int model_pos(const Model *m) { return m->pos; }
int model_copy_seq_prefix(Model *m, int src_kv_base, int dst_kv_base, int n_tokens) {
    if (!m || n_tokens <= 0 || src_kv_base < 0 || dst_kv_base < 0 || src_kv_base == dst_kv_base) return -1;
    if (src_kv_base + n_tokens > m->ctx || dst_kv_base + n_tokens > m->ctx) return -1;
    if (gpu_failed(m->gpu) || (rm_store(m)->gpu_aux && gpu_failed(rm_store(m)->gpu_aux))) return -1;
    if (m->gpu && m->gpu_last > m->gpu_first) {
        if (rm_store(m)->gpu_aux && gpu_copy_kv_prefix(rm_store(m)->gpu_aux, session_graph(m), src_kv_base, dst_kv_base, n_tokens) != 0) return -1;
        if (gpu_copy_kv_prefix(m->gpu, session_graph(m), src_kv_base, dst_kv_base, n_tokens) != 0) return -1;
    }
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (!L->full || L->kv_src >= 0 || L->gpu || !L->kc || !L->vc) continue;
        size_t row = (size_t)L->nkv * (size_t)L->kv_row;
        size_t nbytes = (size_t)n_tokens * row;
        memcpy(L->kc + (size_t)dst_kv_base * row, L->kc + (size_t)src_kv_base * row, nbytes);
        memcpy(L->vc + (size_t)dst_kv_base * row, L->vc + (size_t)src_kv_base * row, nbytes);
    }
    if (m->rp) memcpy(m->rp + 3 * dst_kv_base, m->rp + 3 * src_kv_base, sizeof(int) * 3u * (size_t)n_tokens);
    if (m->nrp) memcpy(m->nrp + dst_kv_base, m->nrp + src_kv_base, sizeof(int) * (size_t)n_tokens);
    return 0;
}
int model_cont_batch_ok(const Model *m) {
    if (!m || m->ink || m->mla || m->loopres || m->qsp || m->qssd || m->gple_dim || m->ple.ring ||
        m->vres || m->HCn != 1 || m->df.on || m->mtp.on || m->ss || m->ctx < 64)
        return 0;
    if (m->gpu && gpu_vkv_enabled(m->gpu)) return 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const Layer *L = &m->layers[l];
        if (!L->full || L->has_idx || L->kv_ring > 0 || L->kv_src >= 0) return 0;
    }
    return 1;
}
int model_prefill_seq(Model *m, int kv_base, int seq_pos, const int *tokens, int n, float *last_logits) {
    if (!m || !tokens || n <= 0 || kv_base < 0 || seq_pos < 0) return -1;
    if (kv_base + seq_pos + n > m->ctx) return -1;
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= m->c[C_VOCAB]) return -2;
    if (gpu_failed(m->gpu)) return -1;
    pool_active_begin();
    m->kv_base_lo = kv_base;
    m->batch_decode = 0;
    m->batch_max_slot = kv_base + seq_pos + n;
    int rc = 0;
    for (int i = 0; i < n;) {
        int base = kv_base + seq_pos + i;
        m->pos = base;
        int T = prefill_chunk_cap(m, n - i);
        for (int t = 0; t < T; t++) {
            int *p3 = m->rp + 3 * (base + t);
            p3[0] = p3[1] = p3[2] = seq_pos + i + t;
            m->nrp[base + t] = seq_pos + i + t + 1;
        }
        float *lg = (i + T == n) ? last_logits : NULL;
        rc = forward_chunk(m, tokens + i, NULL, NULL, T, lg, 0, i + T < n, NULL, 0);
        if (rc != 0) break;
        i += T;
    }
    m->kv_base_lo = 0;
    m->batch_max_slot = 0;
    pool_active_end();
    return rc;
}
int model_decode_batch(Model *m, int T, const int *tokens, const int *kv_bases, const int *seq_positions, float *logits_out) {
    if (!m || !tokens || !kv_bases || !seq_positions || !logits_out || T < 1 || T > 8 || T > m->Bcap) return -1;
    if (gpu_failed(m->gpu)) return -1;
    int max_slot = 0;
    for (int t = 0; t < T; t++) {
        if (tokens[t] < 0 || tokens[t] >= m->c[C_VOCAB]) return -2;
        int slot = kv_bases[t] + seq_positions[t];
        if (kv_bases[t] < 0 || seq_positions[t] < 0 || slot >= m->ctx) return -1;
        m->batch_meta[4 * t + 0] = seq_positions[t];
        m->batch_meta[4 * t + 1] = kv_bases[t];
        m->batch_meta[4 * t + 2] = slot;
        m->batch_meta[4 * t + 3] = kv_bases[t];
        if (slot + 1 > max_slot) max_slot = slot + 1;
    }
    pool_active_begin();
    m->batch_decode = 1;
    m->kv_base_lo = 0;
    m->batch_max_slot = max_slot;
    m->pos = 0;
    int rc = forward_chunk(m, tokens, NULL, NULL, T, logits_out, FWD_ALL_LOGITS, 0, NULL, 0);
    m->batch_decode = 0;
    m->batch_max_slot = 0;
    pool_active_end();
    return rc;
}
int model_gpu_layers(const Model *m) { return m->gpu_last - m->gpu_first; }
int model_gpu_prefill_only(const Model *m) { return m->gpu ? gpu_po(m->gpu) : 0; }
int model_kv_type(const Model *m) { return m->kvt; }
const char *model_chat_system(const Model *m) { return m->chat_system; }
int model_ctx(const Model *m) { return m->ctx; }
int model_vocab(const Model *m) { return m->c[C_VOCAB]; }
int model_cfg(const Model *m, int key) { return key >= 0 && key < C_COUNT ? m->c[key] : 0; }
const Tokenizer *model_tokenizer(const Model *m) { return &m->tok; }
const uint8_t *model_file_base(const Model *m) { return m->mf.base; }

static const char *tname(int t) { t = weight_rp_base(t); return t == WT_GG_Q4_K ? "q4_k" : t == WT_GG_Q6_K ? "q6_k" : t == WT_F32 ? "f32" : t == WT_Q8 ? "q8" : t == WT_Q8A64 ? "q8a64" : t == WT_Q4 ? "q4" : t == WT_IQ4NL ? "iq4_nl" : t == WT_KF4 ? "kf4" : t == WT_Q3 ? "q3" : t == WT_Q2A ? "q2" : t == WT_TQ2 ? "tq2" : t == WT_EXL3 ? "exl3" : t == WT_MXFP4 ? "mxfp4" : "?"; }
void model_print_info(const Model *m) {
    int nfull = 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) nfull += m->layers[l].full;
    if (m->ink) ink_print_info(m);
    else {
    fprintf(stderr, "model: %d layers (%d %s + %d attention), hidden %d", m->c[C_LAYERS], m->c[C_LAYERS] - nfull, m->lfm2?"short convolution":"DeltaNet", nfull, m->c[C_HIDDEN]);
    if (m->HCn > 1) fprintf(stderr, " x %d streams", m->HCn);
    if (m->c[C_EXPERTS] > 0) fprintf(stderr, ", %d experts (top %d)", m->c[C_EXPERTS], m->c[C_TOPK]);
    else fprintf(stderr, ", dense MLP %d", m->c[C_INTER]);
    fprintf(stderr, ", vocab %d\n", m->c[C_VOCAB]);
    }
    const Layer *L0 = &m->layers[m->c[C_LAYERS] - 1];   /* the last: MiniCPM5's first layer is dense */
    {   /* experts: the types of the middle layer (a mixed file has other ones at its ends) */
        const Layer *Lm = &m->layers[m->c[C_LAYERS] / 2];
        for (int l = m->c[C_LAYERS] / 2; !Lm->moe && l < m->c[C_LAYERS]; l++) if (m->layers[l].moe) Lm = &m->layers[l];
        for (int l = 0; !Lm->moe && l < m->c[C_LAYERS]; l++) if (m->layers[l].moe) Lm = &m->layers[l];
        int dense_mlp_t = L0->mlp_gate.data ? L0->mlp_gate.type : L0->mlp_up.type;
        if (Lm->moe && Lm->ex_gate_up.type != Lm->ex_down.type)
            fprintf(stderr, "weights: experts gate/up %s + down %s, dense %s", tname(Lm->ex_gate_up.type), tname(Lm->ex_down.type), tname(m->lm_head.type));
        else if (Lm->moe)
            fprintf(stderr, "weights: experts %s, dense %s", tname(Lm->ex_gate_up.type), tname(m->lm_head.type));
        else
            fprintf(stderr, "weights: mlp %s, dense %s", tname(dense_mlp_t), tname(m->lm_head.type));
    }
    if (m->ple.table.data)
        fprintf(stderr, ", engram %s (%.1f GB, %s)", tname(m->ple.table.type),
                m->ple.table.row_bytes * (double)m->ple.table.rows / 1e9,
                m->engram_direct ? (m->raw.direct ? "direct file reads" : "buffered file reads") : "read through OS cache");
    fprintf(stderr, "\nfile: %.1f GB memory-mapped, context %d tokens", m->mf.size / 1e9, m->ctx);
    if (m->kv_gb > 0) {
        static const char *kn[5] = {"f16", "q8", "q4", "biphasic", "q8_had"};
        fprintf(stderr, ", kv: %s %.2f GB", kn[m->kvt >= 0 && m->kvt < 5 ? m->kvt : 0], m->kv_gb);
        if (m->kv_auto && m->kvt) fprintf(stderr, " (auto: f16 would take %.2f GB)", m->kv_f16_gb);
    }
    fprintf(stderr, ", %d CPU threads (%s)", m->nthreads, kernels_isa());
    if (m->mtp.on) fprintf(stderr, ", multi-token prediction on");
    if (m->qsp > 0) fprintf(stderr, ", sparse decode pages %d (16 tokens each)", m->qsp);
    if (m->qssd) fprintf(stderr, ", paged KV: %d hot pages a layer, spill \"%s\"", m->qhot, m->qpath);
    if (m->df.on) fprintf(stderr, ", DFlash draft (block %d)", m->df.block);
    if (m->head2.data) fprintf(stderr, ", two-step word scoring on (+%.0f MB)", m->head2.row_bytes * (double)m->head2.rows / 1e6);
#if defined(__x86_64__) || defined(_M_X64)
    if (rm_view(m)->rp_mf.size > 0)
        fprintf(stderr, ", repack cache mapped (%.2f GB)", (double)rm_view(m)->rp_mf.size / 1e9);
    else if (rp_bytes(m) > 0)
        fprintf(stderr, ", repack on (+%.2f GB RAM)", rp_bytes(m) / 1e9);
    else {
        int native_rp = 0;
        for (int i = 0; i < m->ndir; i++)
            if (weight_is_rp((int)m->dir[i].type)) { native_rp = 1; break; }
        if (native_rp) fprintf(stderr, ", native repack active");
    }
#endif
    if (rm_view(m)->lut_cache.active)
        fprintf(stderr, ", lut cache mapped (%.2f GB)", (double)lut_cache_mapped_bytes(&rm_view(m)->lut_cache) / 1e9);
    if (m->skip > 0) fprintf(stderr, ", input skipping %.2f", m->skip);
    if (m->cvec_n) fprintf(stderr, ", control vector on %d layers (%s, %.2f)", m->cvec_n, m->cvec_mode == CVEC_ADD ? "add" : "project", m->cvec_scale);
    if (m->gpu_last > m->gpu_first) {
        fprintf(stderr, "\ngpu: %s, layers %d-%d", gpu_name(m->gpu), m->gpu_first, m->gpu_last - 1);
        if (gpu_po(m->gpu)) fprintf(stderr, " (prompt chunks only: gpu_prefill_only)");
    }
    fprintf(stderr, "\n");
}

static uint32_t lut_test_lcg(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static float lut_test_u(uint32_t *st, float lo, float hi) {
    float u = (float)(lut_test_lcg(st) >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

int model_lut_selftest(void) {
    kernels_init();
    static const int cols_list[3] = { 96, 256, 288 };
    static const int nt_list[3]   = { 1, 3, 4 };
    const int rows = 19; /* covers TR=16 tile + TR=4 tiles + unaligned tail rows */
    uint32_t rng = 0x51A7B3E9u;

    for (int ci = 0; ci < 3; ci++) {
        int cols = cols_list[ci];
        int nb = cols / QBLOCK;
        size_t rb = weight_row_bytes(WT_TQ2, cols);
        uint8_t *wbuf = (uint8_t *)calloc((size_t)rows, rb);
        float *w_f32  = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
        if (!wbuf || !w_f32) { free(wbuf); free(w_f32); return 1; }

        /* Populate deterministic WT_TQ2 rows (all codes {0,1,2} plus illegal code 3 to test clamp). */
        for (int r = 0; r < rows; r++) {
            uint8_t *rp = wbuf + (size_t)r * rb;
            float row_d = (r == 0) ? 1.0f : lut_test_u(&rng, 0.25f, 1.75f);
            memcpy(rp, &row_d, 4u);
            uint16_t *sc = (uint16_t *)(rp + 4u);
            uint8_t *qp  = rp + 4u + (size_t)nb * 2u;
            for (int b = 0; b < nb; b++) {
                sc[b] = f32_to_f16(lut_test_u(&rng, 0.1f, 0.9f));
                for (int k = 0; k < 8; k++) {
                    uint8_t byte = 0u;
                    for (int s = 0; s < 4; s++) {
                        uint8_t c = (uint8_t)(lut_test_lcg(&rng) % 3u);
                        if (r == 17 && b == nb - 1 && k == 7 && s == 3) c = 3u; /* illegal code -> clamp to 1 (0) */
                        byte |= (uint8_t)(c << (2 * s));
                    }
                    qp[(size_t)b * 8u + (size_t)k] = byte;
                }
            }
            dequant_row_raw(WT_TQ2, rp, cols, w_f32 + (size_t)r * (size_t)cols);
        }

        QMat W0 = { .data = wbuf, .type = WT_TQ2, .rows = rows, .cols = cols, .row_bytes = rb };

        /* Compile TL1 (TR=4, TR=16) and TL2 (TR=16, TR=4) in-memory tiles. */
        uint64_t sz_tl1_4  = lut_tile_bytes(LUT_KIND_TL1, 4u,  rows, cols);
        uint64_t sz_tl1_16 = lut_tile_bytes(LUT_KIND_TL1, 16u, rows, cols);
        uint64_t sz_tl2_4  = lut_tile_bytes(LUT_KIND_TL2, 4u,  rows, cols);
        uint64_t sz_tl2_16 = lut_tile_bytes(LUT_KIND_TL2, 16u, rows, cols);
        uint8_t *b_tl1_4  = (uint8_t *)aligned_alloc64((size_t)sz_tl1_4);
        uint8_t *b_tl1_16 = (uint8_t *)aligned_alloc64((size_t)sz_tl1_16);
        uint8_t *b_tl2_4  = (uint8_t *)aligned_alloc64((size_t)sz_tl2_4);
        uint8_t *b_tl2_16 = (uint8_t *)aligned_alloc64((size_t)sz_tl2_16);
        if (!b_tl1_4 || !b_tl1_16 || !b_tl2_4 || !b_tl2_16 ||
            lut_compile_tensor_kind(wbuf, rows, cols, WT_TQ2, LUT_KIND_TL1, 4u,  b_tl1_4,  (size_t)sz_tl1_4,  0) != 0 ||
            lut_compile_tensor_kind(wbuf, rows, cols, WT_TQ2, LUT_KIND_TL1, 16u, b_tl1_16, (size_t)sz_tl1_16, 0) != 0 ||
            lut_compile_tensor_kind(wbuf, rows, cols, WT_TQ2, LUT_KIND_TL2, 4u,  b_tl2_4,  (size_t)sz_tl2_4,  0) != 0 ||
            lut_compile_tensor_kind(wbuf, rows, cols, WT_TQ2, LUT_KIND_TL2, 16u, b_tl2_16, (size_t)sz_tl2_16, 0) != 0) {
            fprintf(stderr, "error: lut-check: tile compilation failed (cols=%d)\n", cols);
            free(wbuf); free(w_f32);
            aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
            return 1;
        }

        LutTensorView views[4] = {
            { b_tl1_4,  (size_t)sz_tl1_4,  rows, rows & ~3,  cols, WT_TQ2, LUT_KIND_TL1, 4u,  0u },
            { b_tl1_16, (size_t)sz_tl1_16, rows, rows & ~15, cols, WT_TQ2, LUT_KIND_TL1, 16u, 0u },
            { b_tl2_4,  (size_t)sz_tl2_4,  rows, rows & ~3,  cols, WT_TQ2, LUT_KIND_TL2, 4u,  0u },
            { b_tl2_16, (size_t)sz_tl2_16, rows, rows & ~15, cols, WT_TQ2, LUT_KIND_TL2, 16u, 0u }
        };

        for (int ni = 0; ni < 3; ni++) {
            int nt = nt_list[ni];
            for (int reg = 0; reg < 3; reg++) {
                float *xf    = (float *)calloc((size_t)nt * (size_t)cols, sizeof(float));
                float *y_ref = (float *)calloc((size_t)nt * (size_t)rows, sizeof(float));
                float *y_got = (float *)calloc((size_t)nt * (size_t)rows, sizeof(float));
                int8_t *xq   = (int8_t *)calloc((size_t)nt * (size_t)cols, 1u);
                float  *xd   = (float *)calloc((size_t)nt * XD_ROW(nb), sizeof(float));
                size_t sc_cap = lut_act_scratch_bytes_ex(cols, nt, LUT_PREC_FP32, LUT_ACT_TL1);
                void *scratch = aligned_alloc64(sc_cap);
                if (!xf || !y_ref || !y_got || !xq || !xd || !scratch) {
                    free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
                    free(wbuf); free(w_f32);
                    aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
                    return 1;
                }

                float max_x = 1.0f;
                if (reg == 0) {
                    for (int i = 0; i < nt * cols; i++) xf[i] = lut_test_u(&rng, -2.5f, 2.5f);
                    max_x = 2.5f;
                } else if (reg == 1) {
                    for (int i = 0; i < nt * cols; i++) xf[i] = lut_test_u(&rng, -1.0f, 1.0f);
                    for (int t = 0; t < nt; t++) xf[t * cols] = 100.0f;
                    max_x = 100.0f;
                } else {
                    max_x = 0.0f;
                }

                /* FP64 ground-truth oracle. */
                for (int t = 0; t < nt; t++) {
                    for (int r = 0; r < rows; r++) {
                        double acc = 0.0;
                        for (int j = 0; j < cols; j++)
                            acc += (double)w_f32[(size_t)r * (size_t)cols + (size_t)j] *
                                   (double)xf[(size_t)t * (size_t)cols + (size_t)j];
                        y_ref[(size_t)t * (size_t)rows + (size_t)r] = (float)acc;
                    }
                }

                /* 1. I2_S-style SIMD baseline (dot_rows + dot_rows4). */
                for (int t = 0; t < nt; t++)
                    quantize_row_q8(xf + (size_t)t * (size_t)cols,
                                    xq + (size_t)t * (size_t)cols,
                                    xd + (size_t)t * XD_ROW(nb), cols);
                {
                    float res16[16];
                    int r = 0;
                    for (; r + 4 <= rows; r += 4) {
                        dot_rows4(&W0, r, nt, xf, cols, xq, xd, cols, res16);
                        for (int i = 0; i < 4; i++)
                            for (int t = 0; t < nt; t++)
                                y_got[(size_t)t * (size_t)rows + (size_t)(r + i)] = res16[i * nt + t];
                    }
                    for (; r < rows; r++) {
                        dot_rows(&W0, r, nt, xf, cols, xq, xd, cols, res16);
                        for (int t = 0; t < nt; t++)
                            y_got[(size_t)t * (size_t)rows + (size_t)r] = res16[t];
                    }
                    float atol_i2 = (reg == 2) ? 0.0f : (0.35f * max_x);
                    if (projection_f32_compare(y_ref, y_got, (size_t)nt * (size_t)rows, atol_i2, 3e-2f) != PROJECTION_OK) {
                        fprintf(stderr, "error: lut-check: WT_TQ2 I2_S SIMD mismatch (cols=%d nt=%d reg=%d)\n", cols, nt, reg);
                        free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
                        free(wbuf); free(w_f32);
                        aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
                        return 1;
                    }
                }

                /* 2-4. Raw TL1 + compiled TL1 (TR=4/16) + compiled TL2 (TR=4/16) in both int16 & fp32. */
                for (int prec = 0; prec < 2; prec++) {
                    float atol = (reg == 2) ? 0.0f : (prec == LUT_PREC_FP32 ? 1e-4f : 2.5e-2f * max_x);
                    float rtol = (reg == 2) ? 0.0f : (prec == LUT_PREC_FP32 ? 1e-4f : 1.5e-2f);

                    LutActTable act;
                    /* Raw WT_TQ2 + LUT_ACT_TL1 */
                    if (lut_act_init_ex(&act, scratch, sc_cap, cols, nt, prec, LUT_ACT_TL1) != 0) return 1;
                    lut_act_build_cpu_ex(xf, cols, cols, nt, prec, LUT_ACT_TL1, &act);
                    memset(y_got, 0, (size_t)nt * (size_t)rows * sizeof(float));
                    lut_dot_rows_compiled_cpu(&W0, NULL, 0, rows, xq, xd, cols, &act, y_got, rows);
                    if (projection_f32_compare(y_ref, y_got, (size_t)nt * (size_t)rows, atol, rtol) != PROJECTION_OK) {
                        fprintf(stderr, "error: lut-check: raw WT_TQ2 TL1 mismatch (cols=%d nt=%d reg=%d prec=%d)\n", cols, nt, reg, prec);
                        free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
                        free(wbuf); free(w_f32);
                        aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
                        return 1;
                    }

                    /* Compiled TL1 (TR=4, TR=16) and TL2 (TR=4, TR=16): both ref tile and CPU dispatch. */
                    for (int vi = 0; vi < 4; vi++) {
                        int ak = (views[vi].kind == LUT_KIND_TL2) ? LUT_ACT_TL2 : LUT_ACT_TL1;
                        if (lut_act_init_ex(&act, scratch, sc_cap, cols, nt, prec, ak) != 0) return 1;
                        lut_act_build_cpu_ex(xf, cols, cols, nt, prec, ak, &act);

                        memset(y_got, 0, (size_t)nt * (size_t)rows * sizeof(float));
                        lut_dot_tl_tile_ref(&W0, &views[vi], 0, rows, &act, y_got, rows);
                        if (projection_f32_compare(y_ref, y_got, (size_t)nt * (size_t)rows, atol, rtol) != PROJECTION_OK) {
                            fprintf(stderr, "error: lut-check: ref tile mismatch (kind=%u tr=%u cols=%d nt=%d reg=%d prec=%d)\n",
                                    views[vi].kind, views[vi].tile_rows, cols, nt, reg, prec);
                            free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
                            free(wbuf); free(w_f32);
                            aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
                            return 1;
                        }

                        memset(y_got, 0, (size_t)nt * (size_t)rows * sizeof(float));
                        lut_dot_rows_compiled_cpu(&W0, &views[vi], 0, rows, xq, xd, cols, &act, y_got, rows);
                        if (projection_f32_compare(y_ref, y_got, (size_t)nt * (size_t)rows, atol, rtol) != PROJECTION_OK) {
                            fprintf(stderr, "error: lut-check: cpu tile mismatch (kind=%u tr=%u cols=%d nt=%d reg=%d prec=%d)\n",
                                    views[vi].kind, views[vi].tile_rows, cols, nt, reg, prec);
                            free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
                            free(wbuf); free(w_f32);
                            aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
                            return 1;
                        }
                    }
                }

                free(xf); free(y_ref); free(y_got); free(xq); free(xd); aligned_free(scratch);
            }
        }

        free(wbuf); free(w_f32);
        aligned_free(b_tl1_4); aligned_free(b_tl1_16); aligned_free(b_tl2_4); aligned_free(b_tl2_16);
    }

    /* 5. Lossless GGUF ternary transcode round-trip (TQ1_0 / TQ2_0 / I2_S -> WT_TQ2 -> exact 0.0f error). */
    {
        uint8_t trits[256];
        float exact_f32[256], got_f32[256];
        const float scale_val = 0.125f;
        const uint16_t scale_f16 = f32_to_f16(scale_val);
        for (int i = 0; i < 256; i++) {
            trits[i] = (uint8_t)((i * 7 + 1) % 3);
            exact_f32[i] = scale_val * (float)((int)trits[i] - 1);
        }

        uint8_t raw_tq1[54], raw_tq2[66], raw_i2s[64], tq2_row[84];
        memset(raw_tq1, 0, sizeof(raw_tq1));
        memset(raw_tq2, 0, sizeof(raw_tq2));
        memset(raw_i2s, 0, sizeof(raw_i2s));

        /* Encode TQ1_0 (54 B) */
        for (int m = 0; m < 32; m++) {
            uint16_t xi = (uint16_t)(trits[m] * 81u + trits[32 + m] * 27u + trits[64 + m] * 9u +
                                     trits[96 + m] * 3u + trits[128 + m]);
            raw_tq1[m] = (uint8_t)((xi * 256u + 242u) / 243u);
        }
        for (int m = 0; m < 16; m++) {
            uint16_t xi = (uint16_t)(trits[160 + m] * 81u + trits[176 + m] * 27u + trits[192 + m] * 9u +
                                     trits[208 + m] * 3u + trits[224 + m]);
            raw_tq1[32 + m] = (uint8_t)((xi * 256u + 242u) / 243u);
        }
        for (int m = 0; m < 4; m++) {
            uint16_t xi = (uint16_t)(trits[240 + m] * 27u + trits[244 + m] * 9u +
                                     trits[248 + m] * 3u + trits[252 + m]);
            raw_tq1[48 + m] = (uint8_t)((xi * 256u + 80u) / 81u);
        }
        memcpy(raw_tq1 + 52u, &scale_f16, 2u);

        /* Encode TQ2_0 (66 B) */
        for (int jj = 0; jj < 2; jj++) {
            int j_off = jj * 32;
            for (int m = 0; m < 32; m++) {
                uint8_t b = 0u;
                for (int l = 0; l < 4; l++)
                    b |= (uint8_t)(trits[j_off * 4 + l * 32 + m] << (2 * l));
                raw_tq2[j_off + m] = b;
            }
        }
        memcpy(raw_tq2 + 64u, &scale_f16, 2u);

        /* Encode I2_S (64 B = 2 x 128-weight blocks) */
        for (int blk = 0; blk < 2; blk++) {
            for (int gp = 0; gp < 32; gp++) {
                raw_i2s[blk * 32 + gp] = (uint8_t)(
                    (trits[blk * 128 + 0  + gp] << 6) |
                    (trits[blk * 128 + 32 + gp] << 4) |
                    (trits[blk * 128 + 64 + gp] << 2) |
                    (trits[blk * 128 + 96 + gp]));
            }
        }

        if (tq1_0_row_to_tq2(raw_tq1, 256, tq2_row) != 0) {
            fputs("error: lut-check: TQ1_0 transcode failed\n", stderr);
            return 1;
        }
        dequant_row_raw(WT_TQ2, tq2_row, 256, got_f32);
        if (projection_f32_compare(exact_f32, got_f32, 256u, 0.0f, 0.0f) != PROJECTION_OK) {
            fputs("error: lut-check: TQ1_0 lossless round-trip mismatch\n", stderr);
            return 1;
        }

        if (tq2_0_row_to_tq2(raw_tq2, 256, tq2_row) != 0) {
            fputs("error: lut-check: TQ2_0 transcode failed\n", stderr);
            return 1;
        }
        dequant_row_raw(WT_TQ2, tq2_row, 256, got_f32);
        if (projection_f32_compare(exact_f32, got_f32, 256u, 0.0f, 0.0f) != PROJECTION_OK) {
            fputs("error: lut-check: TQ2_0 lossless round-trip mismatch\n", stderr);
            return 1;
        }

        i2_s_row_to_tq2(raw_i2s, 256, scale_val, tq2_row);
        dequant_row_raw(WT_TQ2, tq2_row, 256, got_f32);
        if (projection_f32_compare(exact_f32, got_f32, 256u, 0.0f, 0.0f) != PROJECTION_OK) {
            fputs("error: lut-check: I2_S lossless round-trip mismatch\n", stderr);
            return 1;
        }
    }

    puts("LUT Phase L3 self-test passed (WT_TQ2 I2_S, TL1 TR=4/16, TL2 TR=4/16, int16/fp32, outlier/zero, lossless TQ1_0/TQ2_0/I2_S).");
    if (gpu_lut_selftest() != 0) return 1;

    /* 6. Phase L5 self-test A: LUT_F_ZERO_BITMAP sparse (>15%) & dense (<=15%) + sub-slice bit-exact parity. */
    {
        static const int wtypes[2] = { WT_Q2A, WT_Q3 };
        const int zrows = 35, zcols = 512;
        const int znb = zcols / QBLOCK, zngrp = znb / 8;
        uint32_t zrng = 0xC0DEC515u;

        for (int wi = 0; wi < 2; wi++) {
            int wt = wtypes[wi];
            int kind = (wt == WT_Q3) ? LUT_KIND_BP4_Q3 : LUT_KIND_BP4_Q2A;
            size_t rb = weight_row_bytes(wt, zcols);
            uint8_t *wbuf = (uint8_t *)calloc((size_t)zrows, rb);
            float *w_f32  = (float *)malloc((size_t)zrows * (size_t)zcols * sizeof(float));
            if (!wbuf || !w_f32) { free(wbuf); free(w_f32); return 1; }

            /* Populate sparse tensor:
               - tile 0 (rows 0..15), group 0 (blocks 0..7): ALL zero (tests whole-supergroup skip)
               - tile 1 (rows 16..31), group 1 pair u=1 (blocks 10..11): ALL zero (tests block-pair skip)
               - remaining blocks: ~35% zero blocks so total zero density > 15%. */
            for (int r = 0; r < zrows; r++) {
                uint8_t *rp = wbuf + (size_t)r * rb;
                uint16_t h_dsc = f32_to_f16(lut_test_u(&zrng, 0.02f, 0.08f));
                uint16_t h_dmn = f32_to_f16(lut_test_u(&zrng, 0.01f, 0.05f));
                memcpy(rp, &h_dsc, 2u);
                memcpy(rp + 2u, &h_dmn, 2u);
                uint8_t *sc8 = rp + 4u;
                uint8_t *mn8 = sc8 + znb;
                uint8_t *q   = mn8 + znb;
                size_t qbytes = rb - (4u + 2u * (size_t)znb);
                for (size_t qb = 0; qb < qbytes; qb++) q[qb] = (uint8_t)(lut_test_lcg(&zrng) & 0xFFu);
                for (int b = 0; b < znb; b++) {
                    int force_zero = (r < 16 && b < 8) || (r >= 16 && r < 32 && (b == 10 || b == 11));
                    int rand_zero  = (lut_test_lcg(&zrng) % 100u) < 35u;
                    if (force_zero || rand_zero) {
                        sc8[b] = 0u;
                        mn8[b] = 0u;
                    } else {
                        sc8[b] = (uint8_t)(1u + (lut_test_lcg(&zrng) % 200u));
                        mn8[b] = (uint8_t)(1u + (lut_test_lcg(&zrng) % 120u));
                    }
                }
                dequant_row_raw(wt, rp, zcols, w_f32 + (size_t)r * (size_t)zcols);
            }

            uint64_t zb = 0u, tb = 0u;
            if (lut_audit_zero_blocks(wbuf, zrows, zcols, (uint32_t)wt, &zb, &tb) != 0 ||
                tb != (uint64_t)zrows * (uint64_t)znb || zb * 100u <= tb * LUT_ZERO_SKIP_MIN_PCT) {
                fprintf(stderr, "error: lut-check: L5 sparse zero-block audit failed (wt=%d z=%" PRIu64 "/%" PRIu64 ")\n", wt, zb, tb);
                free(wbuf); free(w_f32);
                return 1;
            }

            QMat W0 = { .data = wbuf, .type = wt, .rows = zrows, .cols = zcols, .row_bytes = rb };
            static const uint32_t trs[2] = { 4u, 16u };
            for (int ti = 0; ti < 2; ti++) {
                uint32_t tr = trs[ti];
                uint64_t tbytes = lut_tile_bytes(kind, tr, zrows, zcols);
                uint64_t bmbytes = lut_zero_bitmap_bytes(kind, tr, zrows, zcols);
                uint8_t *tbuf = (uint8_t *)aligned_alloc64((size_t)tbytes);
                uint8_t *bmbuf = (uint8_t *)malloc((size_t)bmbytes);
                if (!tbuf || !bmbuf ||
                    lut_compile_tensor_kind(wbuf, zrows, zcols, (uint32_t)wt, (uint32_t)kind, tr, tbuf, (size_t)tbytes, 0) != 0 ||
                    lut_build_zero_bitmap(wbuf, zrows, zcols, (uint32_t)wt, tr, bmbuf, (size_t)bmbytes) != 0) {
                    fprintf(stderr, "error: lut-check: L5 zero-bitmap build failed (wt=%d tr=%u)\n", wt, tr);
                    aligned_free(tbuf); free(bmbuf); free(wbuf); free(w_f32);
                    return 1;
                }

                LutTensorView v_plain = { tbuf, (size_t)tbytes, zrows, zrows & ~(int64_t)(tr - 1u),
                                          zcols, (uint32_t)wt, (uint32_t)kind, tr, 0u, NULL };
                LutTensorView v_bm    = v_plain;
                v_bm.flags            = LUT_F_ZERO_BITMAP;
                v_bm.nz_tile_map      = bmbuf;

                static const int znt[3] = { 1, 3, 4 };
                for (int ni = 0; ni < 3; ni++) {
                    int nt = znt[ni];
                    float *xf    = (float *)malloc((size_t)nt * (size_t)zcols * sizeof(float));
                    float *y_ref = (float *)calloc((size_t)nt * (size_t)zrows, sizeof(float));
                    float *y_pl  = (float *)calloc((size_t)nt * (size_t)zrows, sizeof(float));
                    float *y_bm  = (float *)calloc((size_t)nt * (size_t)zrows, sizeof(float));
                    size_t sc_cap = lut_act_scratch_bytes(zcols, nt, LUT_PREC_FP32);
                    void *scratch = aligned_alloc64(sc_cap);
                    if (!xf || !y_ref || !y_pl || !y_bm || !scratch) {
                        free(xf); free(y_ref); free(y_pl); free(y_bm); aligned_free(scratch);
                        aligned_free(tbuf); free(bmbuf); free(wbuf); free(w_f32);
                        return 1;
                    }
                    for (int i = 0; i < nt * zcols; i++) xf[i] = lut_test_u(&zrng, -2.0f, 2.0f);
                    for (int t = 0; t < nt; t++) {
                        for (int r = 0; r < zrows; r++) {
                            double acc = 0.0;
                            for (int j = 0; j < zcols; j++)
                                acc += (double)w_f32[(size_t)r * (size_t)zcols + (size_t)j] *
                                       (double)xf[(size_t)t * (size_t)zcols + (size_t)j];
                            y_ref[(size_t)t * (size_t)zrows + (size_t)r] = (float)acc;
                        }
                    }

                    for (int prec = 0; prec < 2; prec++) {
                        LutActTable act;
                        if (lut_act_init(&act, scratch, sc_cap, zcols, nt, prec) != 0) return 1;
                        lut_act_build_cpu(xf, zcols, zcols, nt, prec, &act);

                        /* Reference tile kernel: bit-exact 0.0f parity between plain and bitmap views. */
                        memset(y_pl, 0, (size_t)nt * (size_t)zrows * sizeof(float));
                        memset(y_bm, 0, (size_t)nt * (size_t)zrows * sizeof(float));
                        lut_dot_bp4_tile_ref(&W0, &v_plain, 0, zrows, &act, y_pl, zrows);
                        lut_dot_bp4_tile_ref(&W0, &v_bm,    0, zrows, &act, y_bm, zrows);
                        if (projection_f32_compare(y_pl, y_bm, (size_t)nt * (size_t)zrows, 0.0f, 0.0f) != PROJECTION_OK) {
                            fprintf(stderr, "error: lut-check: L5 ref zero-bitmap parity mismatch (wt=%d tr=%u nt=%d prec=%d)\n", wt, tr, nt, prec);
                            free(xf); free(y_ref); free(y_pl); free(y_bm); aligned_free(scratch);
                            aligned_free(tbuf); free(bmbuf); free(wbuf); free(w_f32);
                            return 1;
                        }

                        /* CPU SIMD compiled dispatch: bit-exact 0.0f parity + FP64 oracle check. */
                        memset(y_pl, 0, (size_t)nt * (size_t)zrows * sizeof(float));
                        memset(y_bm, 0, (size_t)nt * (size_t)zrows * sizeof(float));
                        lut_dot_rows_compiled_cpu(&W0, &v_plain, 0, zrows, NULL, NULL, zcols, &act, y_pl, zrows);
                        lut_dot_rows_compiled_cpu(&W0, &v_bm,    0, zrows, NULL, NULL, zcols, &act, y_bm, zrows);
                        float atol = (prec == LUT_PREC_FP32) ? 2e-4f : 0.15f;
                        float rtol = (prec == LUT_PREC_FP32) ? 2e-4f : 2e-2f;
                        if (projection_f32_compare(y_pl, y_bm, (size_t)nt * (size_t)zrows, 0.0f, 0.0f) != PROJECTION_OK ||
                            projection_f32_compare(y_ref, y_bm, (size_t)nt * (size_t)zrows, atol, rtol) != PROJECTION_OK) {
                            fprintf(stderr, "error: lut-check: L5 cpu zero-bitmap parity mismatch (wt=%d tr=%u nt=%d prec=%d)\n", wt, tr, nt, prec);
                            free(xf); free(y_ref); free(y_pl); free(y_bm); aligned_free(scratch);
                            aligned_free(tbuf); free(bmbuf); free(wbuf); free(w_f32);
                            return 1;
                        }

                        /* Tile-aligned MoE sub-slice test at r_sub = 16 (16 rows). */
                        QMat Wsub = W0;
                        Wsub.data = wbuf + 16u * rb;
                        Wsub.rows = 16;
                        LutTensorView vs_pl = v_plain;
                        vs_pl.data       = tbuf + 16u * lut_bp4_row_bytes(kind, zcols);
                        vs_pl.rows       = 16;
                        vs_pl.rows_tiled = 16;
                        LutTensorView vs_bm = vs_pl;
                        vs_bm.flags       = LUT_F_ZERO_BITMAP;
                        vs_bm.nz_tile_map = bmbuf + (size_t)(16u / tr) * (size_t)zngrp;
                        memset(y_pl, 0, (size_t)nt * 16u * sizeof(float));
                        memset(y_bm, 0, (size_t)nt * 16u * sizeof(float));
                        lut_dot_rows_compiled_cpu(&Wsub, &vs_pl, 0, 16, NULL, NULL, zcols, &act, y_pl, 16);
                        lut_dot_rows_compiled_cpu(&Wsub, &vs_bm, 0, 16, NULL, NULL, zcols, &act, y_bm, 16);
                        if (projection_f32_compare(y_pl, y_bm, (size_t)nt * 16u, 0.0f, 0.0f) != PROJECTION_OK) {
                            fprintf(stderr, "error: lut-check: L5 sub-slice zero-bitmap mismatch (wt=%d tr=%u nt=%d prec=%d)\n", wt, tr, nt, prec);
                            free(xf); free(y_ref); free(y_pl); free(y_bm); aligned_free(scratch);
                            aligned_free(tbuf); free(bmbuf); free(wbuf); free(w_f32);
                            return 1;
                        }
                    }

                    free(xf); free(y_ref); free(y_pl); free(y_bm); aligned_free(scratch);
                }
                aligned_free(tbuf);
                free(bmbuf);
            }
            free(wbuf);
            free(w_f32);
        }

        /* Dense control (~5% zero blocks <= 15% gate). */
        {
            size_t rb = weight_row_bytes(WT_Q3, zcols);
            uint8_t *dbuf = (uint8_t *)calloc((size_t)zrows, rb);
            if (!dbuf) return 1;
            for (int r = 0; r < zrows; r++) {
                uint8_t *rp = dbuf + (size_t)r * rb;
                uint16_t h1 = f32_to_f16(0.05f);
                memcpy(rp, &h1, 2u);
                memcpy(rp + 2u, &h1, 2u);
                uint8_t *sc8 = rp + 4u;
                uint8_t *mn8 = sc8 + znb;
                for (int b = 0; b < znb; b++) {
                    int is_z = ((r * znb + b) % 20 == 0); /* exact 5% */
                    sc8[b] = is_z ? 0u : 42u;
                    mn8[b] = is_z ? 0u : 17u;
                }
            }
            uint64_t dz = 0u, dt = 0u;
            int rc_d = lut_audit_zero_blocks(dbuf, zrows, zcols, WT_Q3, &dz, &dt);
            free(dbuf);
            if (rc_d != 0 || dt == 0u || dz * 100u > dt * LUT_ZERO_SKIP_MIN_PCT) {
                fprintf(stderr, "error: lut-check: L5 dense zero-block gate failed (z=%" PRIu64 "/%" PRIu64 ")\n", dz, dt);
                return 1;
            }
        }
    }

    /* 7. Phase L5 self-test B: 4-profile roofline LutPlan & auto_lut_from_hardware verification. */
    {
        Hardware hw_laptop = {0};
        hw_laptop.cores = 4; hw_laptop.threads = 8; hw_laptop.ram_total = UINT64_C(16) << 30;
        hw_laptop.isa = "AVX2"; hw_laptop.has_gpu = 1;
        hw_laptop.gpu.integrated = 1; hw_laptop.gpu.coop = 0; hw_laptop.gpu.vram = UINT64_C(8) << 30;

        Hardware hw_arm = {0};
        hw_arm.cores = 10; hw_arm.threads = 10; hw_arm.ram_total = UINT64_C(32) << 30;
        hw_arm.isa = "ARM64 NEON + dotprod"; hw_arm.has_gpu = 0;

        Hardware hw_desk = {0};
        hw_desk.cores = 16; hw_desk.threads = 24; hw_desk.ram_total = UINT64_C(64) << 30;
        hw_desk.isa = "AVX2 + AVX-VNNI"; hw_desk.has_gpu = 1;
        hw_desk.gpu.discrete = 1; hw_desk.gpu.coop = 1; hw_desk.gpu.vram = UINT64_C(8) << 30;

        Hardware hw_srv = {0};
        hw_srv.cores = 48; hw_srv.threads = 96; hw_srv.ram_total = UINT64_C(256) << 30;
        hw_srv.isa = "AVX-512 + VNNI"; hw_srv.has_gpu = 0;

        LutPlan p_lap, p_arm, p_desk, p_srv, p_off;
        auto_lut_from_hardware(&hw_laptop, NULL, NULL, LUT_MODE_AUTO, LUT_PREC_INT16, 0u, &p_lap);
        auto_lut_from_hardware(&hw_arm,    NULL, NULL, LUT_MODE_AUTO, LUT_PREC_INT16, 0u, &p_arm);
        auto_lut_from_hardware(&hw_desk,   NULL, NULL, LUT_MODE_AUTO, LUT_PREC_INT16, 0u, &p_desk);
        auto_lut_from_hardware(&hw_srv,    NULL, NULL, LUT_MODE_AUTO, LUT_PREC_INT16, 0u, &p_srv);
        auto_lut_from_hardware(&hw_desk,   NULL, NULL, LUT_MODE_OFF,  LUT_PREC_INT16, 0u, &p_off);

        int ok = 1;
        /* Off kill-switch disables everything. */
        ok &= (lut_plan_should_use_cpu(&p_off, WT_Q3, 2048, 2048, 1, 4096, 0) == 0);
        ok &= (lut_plan_should_use_vk(&p_off, WT_KF4, 2048, 2048, 1, 0) == 0);
        /* Uniform WT_Q4/WT_Q8 stay baseline under auto across all 4 tiers. */
        ok &= (lut_plan_should_use_cpu(&p_lap,  WT_Q4, 2048, 2048, 1, 4096, 0) == 0);
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_Q4, 2048, 2048, 1, 4096, 0) == 0);
        ok &= (lut_plan_should_use_cpu(&p_desk, WT_Q4, 2048, 2048, 1, 4096, 0) == 0);
        ok &= (lut_plan_should_use_cpu(&p_srv,  WT_Q8, 2048, 2048, 1, 4096, 0) == 0);
        ok &= (lut_plan_should_use_vk(&p_desk,  WT_Q4, 2048, 2048, 1, 0) == 0);
        /* WT_Q2A/WT_Q3 CPU crossovers: T<=4 on AVX2, T<=8 on AVX-512, all T on ARM64. */
        ok &= (lut_plan_should_use_cpu(&p_lap,  WT_Q3, 2048, 2048, 4, 4096, 0) == 1);
        ok &= (lut_plan_should_use_cpu(&p_lap,  WT_Q3, 2048, 2048, 8, 4096, 0) == 0);
        ok &= (lut_plan_should_use_cpu(&p_desk, WT_Q2A, 2048, 2048, 1, 4096, 0) == 1);
        ok &= (lut_plan_should_use_cpu(&p_srv,  WT_Q3, 2048, 2048, 8, 4096, 0) == 1);
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_Q3, 2048, 2048, 16, 4096, 0) == 1);
        /* ARM64 codebook LUT (route 2) for WT_IQ4NL/WT_KF4; x86 stays baseline. */
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_IQ4NL, 2048, 2048, 1, 4096, 0) == 2);
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_KF4,   2048, 2048, 8, 4096, 0) == 2);
        ok &= (lut_plan_should_use_cpu(&p_desk, WT_IQ4NL, 2048, 2048, 1, 4096, 0) == 0);
        /* WT_TQ2: LUT for T < 8, I2_S baseline (0) for T >= 8. */
        ok &= (lut_plan_should_use_cpu(&p_desk, WT_TQ2, 2048, 2048, 4, 4096, 0) == 1);
        ok &= (lut_plan_should_use_cpu(&p_desk, WT_TQ2, 2048, 2048, 8, 4096, 0) == 0);
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_TQ2, 2048, 2048, 1, 4096, 0) == 1);
        ok &= (lut_plan_should_use_cpu(&p_arm,  WT_TQ2, 2048, 2048, 8, 4096, 0) == 0);
        /* Vulkan FLUTE32 at T <= 8 for WT_IQ4NL/WT_KF4/WT_Q3/WT_Q2A; strict Tensor-Core coop preservation at T >= 16. */
        ok &= (lut_plan_should_use_vk(&p_desk, WT_KF4,   2048, 2048, 1, 0) == 1);
        ok &= (lut_plan_should_use_vk(&p_desk, WT_IQ4NL, 2048, 2048, 1, 1) == 1);
        ok &= (lut_plan_should_use_vk(&p_desk, WT_KF4,   2048, 2048, 16, 0) == 0);
        ok &= (lut_plan_should_use_vk(&p_desk, WT_IQ4NL, 2048, 2048, 16, 0) == 0);
        ok &= (lut_plan_should_use_vk(&p_lap,  WT_Q3,    2048, 2048, 4, 0) == 1);
        ok &= (lut_plan_should_use_vk(&p_srv,  WT_KF4,   2048, 2048, 1, 0) == 0);

        if (!ok) {
            fputs("error: lut-check: L5 4-profile roofline planner assertion failed\n", stderr);
            return 1;
        }
    }

    /* 7. Phase P2.2 self-test: CPU Hadamard+Rademacher orthogonality, inner-product invariance, and outlier Q2A MSE reduction. */
    {
        static const int b_list[2] = { 64, 128 };
        const int D_h = 256;
        uint32_t hrng = 0x564B4844u;
        float x0[256], w0[256], xr[256], wr[256], xinv[256];
        for (int bi = 0; bi < 2; bi++) {
            int blk = b_list[bi];
            uint32_t rseed = had_role_seed(HAD_DEFAULT_SEED, bi, HAD_BIT_ATTN_IN);
            double dot_orig = 0.0;
            for (int i = 0; i < D_h; i++) {
                x0[i] = lut_test_u(&hrng, -2.0f, 2.0f);
                w0[i] = lut_test_u(&hrng, -2.0f, 2.0f);
                dot_orig += (double)x0[i] * (double)w0[i];
            }
            memcpy(xr, x0, sizeof x0);
            memcpy(wr, w0, sizeof w0);
            had_transform_row(xr, D_h, blk, rseed);
            had_transform_row(wr, D_h, blk, rseed);
            double dot_rot = 0.0;
            for (int i = 0; i < D_h; i++) dot_rot += (double)xr[i] * (double)wr[i];
            if (fabs(dot_rot - dot_orig) > 1e-3) {
                fprintf(stderr, "error: lut-check: Hadamard inner-product invariance failed (blk=%d orig=%g rot=%g)\n",
                        blk, dot_orig, dot_rot);
                return 1;
            }
            memcpy(xinv, xr, sizeof xr);
            had_inverse_row(xinv, D_h, blk, rseed);
            float inv_err = 0.0f;
            for (int i = 0; i < D_h; i++) {
                float e = fabsf(xinv[i] - x0[i]);
                if (e > inv_err) inv_err = e;
            }
            if (!isfinite(inv_err) || inv_err > 1e-5f) {
                fprintf(stderr, "error: lut-check: Hadamard inverse orthogonality failed (blk=%d err=%g)\n", blk, inv_err);
                return 1;
            }
        }
        /* Outlier-spiked 256-dim weight (symmetric +/- spikes per block): verify HAD64 spreads spikes so 2-bit MSE drops > 3x. */
        float w_spike[256], w_rot[256], w_rec[256];
        for (int i = 0; i < D_h; i++) w_spike[i] = lut_test_u(&hrng, -0.5f, 0.5f);
        w_spike[3] = 24.0f;  w_spike[19] = -24.0f;
        w_spike[67] = 22.0f; w_spike[85] = -22.0f;
        w_spike[131] = 21.0f; w_spike[149] = -21.0f;
        w_spike[195] = 25.0f; w_spike[211] = -25.0f;
        uint32_t sseed = had_role_seed(HAD_DEFAULT_SEED, 0, HAD_BIT_MLP_DOWN);
        memcpy(w_rot, w_spike, sizeof w_spike);
        had_transform_row(w_rot, D_h, 64, sseed);
        double mse_raw = 0.0, mse_had = 0.0;
        for (int b = 0; b < D_h / QBLOCK; b++) {
            float lo_r = w_spike[b * QBLOCK], hi_r = lo_r;
            float lo_h = w_rot[b * QBLOCK],   hi_h = lo_h;
            for (int i = 1; i < QBLOCK; i++) {
                float vr = w_spike[b * QBLOCK + i], vh = w_rot[b * QBLOCK + i];
                if (vr < lo_r) lo_r = vr; if (vr > hi_r) hi_r = vr;
                if (vh < lo_h) lo_h = vh; if (vh > hi_h) hi_h = vh;
            }
            float sr = (hi_r - lo_r) / 3.0f, sh = (hi_h - lo_h) / 3.0f;
            for (int i = 0; i < QBLOCK; i++) {
                float vr = w_spike[b * QBLOCK + i];
                float qr = sr > 0 ? floorf((vr - lo_r) / sr + 0.5f) : 0.0f;
                if (qr < 0) qr = 0; if (qr > 3) qr = 3;
                float dr = (lo_r + qr * sr) - vr;
                mse_raw += (double)dr * (double)dr;

                float vh = w_rot[b * QBLOCK + i];
                float qh = sh > 0 ? floorf((vh - lo_h) / sh + 0.5f) : 0.0f;
                if (qh < 0) qh = 0; if (qh > 3) qh = 3;
                w_rec[b * QBLOCK + i] = lo_h + qh * sh;
            }
        }
        had_inverse_row(w_rec, D_h, 64, sseed);
        for (int i = 0; i < D_h; i++) {
            float dh = w_rec[i] - w_spike[i];
            mse_had += (double)dh * (double)dh;
        }
        if (!(mse_raw > 3.0 * mse_had)) {
            fprintf(stderr, "error: lut-check: HAD64 outlier 2-bit MSE reduction < 3x (raw=%g had=%g)\n", mse_raw, mse_had);
            return 1;
        }
    }

    /* 9. Phase P2.5 self-test: Biphasic Working-Memory KV (HAD64 2-bit Lloyd-Max + 1/(1-NMSE_K) temp equalization + split-KV LSE). */
    {
        uint32_t brng = 0xB1FA51C0u;
        const int hd = 128, n_tok = 48, wf = 16;
        const int rb = kv_row_bytes(KV_BIPHASIC, hd);
        if (rb != 40) { fputs("error: lut-check: KV_BIPHASIC row bytes != 40 at hd=128\n", stderr); return 1; }
        float q[128], qh[128];
        for (int d = 0; d < hd; d++) q[d] = lut_test_u(&brng, -1.5f, 1.5f);
        uint32_t rseed = kv_biphasic_seed(0);
        memcpy(qh, q, sizeof q);
        had_transform_row(qh, hd, 64, rseed);

        /* Verify Key temperature equalization: mean(<k_had, k_hat> / ||k||^2) ~ 1.00 +- 0.05 */
        double ratio_sum = 0.0;
        uint8_t k_arch[48 * 40], v_arch[48 * 40];
        uint16_t k_front[16 * 128], v_front[16 * 128];
        float k_raw[48][128], v_raw[48][128];
        for (int p = 0; p < n_tok; p++) {
            float k_had[128];
            double kn2 = 0.0;
            for (int d = 0; d < hd; d++) {
                k_raw[p][d] = lut_test_u(&brng, -1.2f, 1.2f);
                v_raw[p][d] = lut_test_u(&brng, -1.0f, 1.0f);
                kn2 += (double)k_raw[p][d] * (double)k_raw[p][d];
            }
            if (p == 5) { k_raw[p][17] = 18.0f; k_raw[p][91] = -16.0f; kn2 = 0; for (int d = 0; d < hd; d++) kn2 += (double)k_raw[p][d] * (double)k_raw[p][d]; }
            memcpy(k_had, k_raw[p], sizeof k_had);
            had_transform_row(k_had, hd, 64, rseed);
            kv_store_biphasic(k_arch + p * rb, k_raw[p], hd, 0, 1);
            kv_store_biphasic(v_arch + p * rb, v_raw[p], hd, 0, 0);
            store_f16(k_front + (p % wf) * hd, k_raw[p], hd);
            store_f16(v_front + (p % wf) * hd, v_raw[p], hd);
            double self_dot = (double)kv_dot(KV_BIPHASIC, k_had, k_arch + p * rb, hd);
            ratio_sum += self_dot / kn2;
        }
        double mean_ratio = ratio_sum / (double)n_tok;
        if (!(mean_ratio >= 0.95 && mean_ratio <= 1.05)) {
            fprintf(stderr, "error: lut-check: Biphasic KV temp-equalization ratio out of range (%.4f)\n", mean_ratio);
            return 1;
        }

        /* Compare split-KV LSE attention (archive [0..31] + FP16 frontier [32..47]) against exact FP32 attention */
        float scale = 1.0f / sqrtf((float)hd);
        float sc_ref[48], o_ref[128] = {0}, o_biph[128] = {0};
        float mx_r = -1e30f;
        for (int p = 0; p < n_tok; p++) {
            float s = 0; for (int d = 0; d < hd; d++) s += q[d] * k_raw[p][d];
            sc_ref[p] = s * scale; if (sc_ref[p] > mx_r) mx_r = sc_ref[p];
        }
        float l_r = 0;
        for (int p = 0; p < n_tok; p++) { float w = expf(sc_ref[p] - mx_r); l_r += w; for (int d = 0; d < hd; d++) o_ref[d] += w * v_raw[p][d]; }
        for (int d = 0; d < hd; d++) o_ref[d] /= l_r;

        float m_f = -1e30f, l_f = 0.0f, acc_f[128] = {0}, sc_f[48];
        for (int p = n_tok - wf; p < n_tok; p++) {
            sc_f[p] = dot_f32_f16(q, k_front + (p % wf) * hd, hd) * scale;
            if (sc_f[p] > m_f) m_f = sc_f[p];
        }
        for (int p = n_tok - wf; p < n_tok; p++) {
            float w = expf(sc_f[p] - m_f); l_f += w;
            axpy_f16(acc_f, w, v_front + (p % wf) * hd, hd);
        }
        float m_a = -1e30f, l_a = 0.0f, acc_a[128] = {0}, sc_a[48];
        for (int p = 0; p < n_tok - wf; p++) {
            sc_a[p] = kv_dot(KV_BIPHASIC, qh, k_arch + p * rb, hd) * scale;
            if (sc_a[p] > m_a) m_a = sc_a[p];
        }
        for (int p = 0; p < n_tok - wf; p++) {
            float w = expf(sc_a[p] - m_a); l_a += w;
            kv_axpy(KV_BIPHASIC, acc_a, w, v_arch + p * rb, hd);
        }
        had_inverse_row(acc_a, hd, 64, rseed);
        float m_all = m_a > m_f ? m_a : m_f;
        float ea = expf(m_a - m_all), ef = expf(m_f - m_all), inv_l = 1.0f / (l_a * ea + l_f * ef);
        double num = 0.0, na = 0.0, nb2 = 0.0;
        for (int d = 0; d < hd; d++) {
            o_biph[d] = (acc_a[d] * ea + acc_f[d] * ef) * inv_l;
            num += (double)o_biph[d] * (double)o_ref[d];
            na += (double)o_biph[d] * (double)o_biph[d];
            nb2 += (double)o_ref[d] * (double)o_ref[d];
        }
        double cos_sim = num / sqrt(na * nb2 + 1e-24);
        if (!(cos_sim > 0.94)) {
            fprintf(stderr, "error: lut-check: Biphasic KV attention cosine similarity too low (%.4f)\n", cos_sim);
            return 1;
        }
    }

    puts("LUT Phase L5 + P2.2 Hadamard + P2.5 Biphasic KV self-test passed.");
    return 0;
}
