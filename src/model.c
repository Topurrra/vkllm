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
#include "model_internal.h"
#include "model_meta.h"
#include <limits.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
typedef struct {
    const ModelProfile *owner;
    uint64_t rows[PC_PHASES][PC_ORIGINS][PC_BATCHES][PC_ROUTES][PC_WIDTHS];
    uint64_t lists[PC_PHASES][2], jobs[PC_PHASES][2];
    uint64_t column_calls[PC_PHASES], grouped_pack_rows[PC_PHASES], shared_pack_borrowed_rows[PC_PHASES];
} ProjectionCoverage;
#if defined(_MSC_VER)
static __declspec(thread) ProjectionCoverage *projection_coverage;
#else
static _Thread_local ProjectionCoverage *projection_coverage;
#endif

ModelProfile *model_profile_bind(ModelProfile *p) {
    ModelProfile *prev = profile;
    if (!prev && p) {
        projection_coverage = calloc(1, sizeof(*projection_coverage));
        if (projection_coverage) projection_coverage->owner = p;
    } else if (prev && !p) {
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
    int pair2 = 0, pair3 = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT2
    pair2 = !strcmp(kernels_isa(), "AVX2");
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && VKLLM_EXPERIMENT_RP4_Q4_NT3
    pair3 = !strcmp(kernels_isa(), "AVX2");
#endif
    fprintf(stderr, "PROFILE cpu_projection isa=\"%s\" rp_q4_pair_nt2=%d rp_q4_pair_nt3=%d scratch_bytes=%zu"
                    " unit=weight_rows_per_activation_tile widths=1/2/3/4/8 (not elapsed time or bytes)\n",
            kernels_isa(), pair2, pair3, sizeof *p);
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
    if (finished) { profile->completed_rows[ph] += (uint64_t)rows; return; }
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
    projection_coverage_print(phase);
}

static void df_capture(Model *m, int slot, int T, const float *src);

/* gpu_prefill_only (gpu_vk.c): the prefill / CPU handoff. The CPU owns every layer's conversation state;
   gpu_po_sync moves it across the boundary (the key/value rows written since the last handoff, and each
   layer's convolution ring / DeltaNet memory in full). */
extern int  gpu_po(const Gpu *g);
extern void gpu_po_set(Gpu *g, int on);
extern void gpu_po_sync(Gpu *g, Model *m, int wr, int T);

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
#if defined(__x86_64__) || defined(_M_X64)
/* repacked row types (kernels.h's WT_* enum cannot change): duplicated in kernels.c and
   kernels_x86.c - keep in sync */
enum { WT_RP_Q8 = 40, WT_RP_Q4 = 41, WT_RP_KF4 = 42 };
extern const int8_t KF4_VALUES[16];   /* in kernels.c */
typedef struct { Model *m; const uint8_t *src; int type, cols; int64_t rows4; QMat rp; size_t nbytes; uint8_t *buf; } RpMat;
static RpMat *g_rp; static int g_rp_n, g_rp_cap;
#define RP_ROWS 512   /* rows one repack task handles */

static RpMat *rp_find(const uint8_t *data, int type, int cols) {
    for (int i = 0; i < g_rp_n; i++)
        if (g_rp[i].src == data && g_rp[i].type == type && g_rp[i].cols == cols) return &g_rp[i];
    return NULL;
}
static double rp_bytes(const Model *m) {
    uint64_t b = 0;
    for (int i = 0; i < g_rp_n; i++) if (g_rp[i].m == m) b += g_rp[i].nbytes;
    return (double)b;
}
static void rp_free_model(const Model *m) {
    for (int i = 0; i < g_rp_n; i++)
        if (g_rp[i].m == m) { free_huge((void *)g_rp[i].buf, g_rp[i].nbytes); g_rp[i] = g_rp[--g_rp_n]; i--; }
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
    e.buf = (uint8_t *)alloc_huge(e.nbytes);   /* Task 4.7.4: 2 MB pages preferred for the biggest blocks */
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
    q.type = (int)t->type;
    q.cols = (int)t->shape[t->ndim - 1];
    q.rows = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) q.rows *= (int64_t)t->shape[d];
    q.row_bytes = qmat_row_bytes(q.type, q.cols);
    if (q.type != WT_I64 && q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: tensor '%s' has unexpected size\n", name); exit(1);
    }
    return q;
}
static const float *get_f32(Model *m, const char *name) {
    QMat q = get_mat(m, name, 1);
    if (q.type != WT_F32) { fprintf(stderr, "error: tensor '%s' must be f32\n", name); exit(1); }
    return (const float *)q.data;
}
static QMat sub_rows(const QMat *W, int64_t r0, int64_t n) {
    QMat s = *W; s.data = W->data + (size_t)r0 * W->row_bytes; s.rows = n; return s;
}
int model_tensor(const Model *m, const char *name, QMat *out) {
    *out = get_mat((Model *)m, name, 0);
    return out->data ? 0 : -1;
}

/* ------------------------------------------------------------------ batched matmul */
typedef struct MMJob {
    QMat W, W0;   /* Task 4.6.3: W = the repacked view when `repack = on`, W0 = the original file-backed matrix (the tails and dot_rows read W0) */
    uint64_t dispatch_first;  /* inline spill for large lists; dense/small jobs use the stack */
    const float *xf; const int8_t *xq; const float *xd; float *out;
    int T, xf_stride, out_stride, dispatch_chunk;
} MMJob;
typedef struct {
    MMJob *jobs; int njobs; const uint64_t *first; const int *chunk; uint64_t base;
#if KERNEL_RP4_Q4_PREFILL8
    int prefill8;
#endif
} MMCtx;

#if KERNEL_RP4_Q4_PREFILL8
static int mm_prefill8(const MMJob *j, int avx2) {
    return avx2 && j->W.type == WT_RP_Q4 && j->T >= 17 && j->T <= 64 && j->xq && j->xd;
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
static void mp_projection_job(ProjectionCoverage *p, const MMJob *j, int origin) {
    int ph = profile->phase, b = projection_batch(j->T);
    uint64_t nr = (uint64_t)j->W.rows, full = nr & ~(uint64_t)3, tail = nr & 3;
    int t = j->T, route = projection_route(j->W.type);
    uint64_t *cells = p->rows[ph][origin][b][route];
    uint64_t *rows = p->rows[ph][origin][b][PC_TAIL];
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


static void mm_task(void *vctx, int task, int thread) {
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
    float res[4];
    size_t rb = j->W.row_bytes;
#if KERNEL_RP4_Q4_PREFILL8
    int t8 = mm_prefill8(j, c->prefill8) ? j->T & ~7 : 0;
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
            for (; t0 < j->T; t0 += 4) {
                int nt = j->T - t0 < 4 ? j->T - t0 : 4;
                float res16[16];   /* res16[i * nt + t] = dot(row r+i, x_t) */
                dot_rows4(&j->W, r, nt, j->xf ? j->xf + (size_t)t0 * j->xf_stride : NULL, j->xf_stride,
                          j->xq ? j->xq + (size_t)t0 * cols : NULL, j->xd ? j->xd + t0 * XD_ROW(nb) : NULL, cols, res16);
                for (int t = 0; t < nt; t++)
                    for (int i = 0; i < 4; i++)
                        j->out[(size_t)(t0 + t) * j->out_stride + r + i] = res16[i * nt + t];
            }
            r += 4;
        } else {   /* tail rows: the plain per-row path, exactly as before (repack = on: from the original matrix, W0) */
            if (r + PREFETCH_ROWS < r1) prefetch_lines((const char *)j->W0.data + (size_t)(r + PREFETCH_ROWS) * j->W0.row_bytes, j->W0.row_bytes);
            for (int t0 = 0; t0 < j->T; t0 += 4) {
                int nt = j->T - t0 < 4 ? j->T - t0 : 4;
                dot_rows(&j->W0, r, nt, j->xf ? j->xf + (size_t)t0 * j->xf_stride : NULL, j->xf_stride,
                         j->xq ? j->xq + (size_t)t0 * cols : NULL, j->xd ? j->xd + t0 * XD_ROW(nb) : NULL, cols, res);
                for (int i = 0; i < nt; i++) j->out[(size_t)(t0 + i) * j->out_stride + r] = res[i];
            }
            r += 1;
        }
    }
}
/* Every pool callback completes before return. GPU commands never retain these
   host descriptors. The existing single-owner model/engine lock also protects
   routed scratch; nested MTP starts only after target layers have joined. */
static void mm_dispatch(MMJob *jobs, int n, const uint64_t *first, const int *chunk, uint64_t total) {
    MMCtx c = {.jobs = jobs, .njobs = n, .first = first, .chunk = chunk, .base = 0};
#if KERNEL_RP4_Q4_PREFILL8
    c.prefill8 = kernels_rp4_q4_prefill8_available();
#endif
    while (total) {
        int part = total > INT_MAX ? INT_MAX : (int)total;
        pool_run(mm_task, &c, part);
        total -= (unsigned)part;
        c.base += (unsigned)part;
    }
}
/* nrouted < 0 is an ordinary list; otherwise expert jobs precede shared jobs.
   Keep descriptors in their checked existing model or caller scratch. */
static void mm_run_ex(MMJob *jobs, int njobs, int nrouted) {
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
    for (int i = 0; i < njobs; i++) {
        if (jobs[i].T <= 0 || jobs[i].W.rows <= 0) continue;
        if (cov) {
            mp_projection_job(cov, &jobs[i], nrouted < 0 ? 0 : i < nrouted ? 1 : 2);
            ++prof_jobs;
        }
        int64_t ch = target / (jobs[i].T > 4 ? 4 : jobs[i].T);
        ch = ch < ROW_CHUNK ? ROW_CHUNK : ch > 1024 ? 1024 : ch;
        ch &= ~(int64_t)3;   /* Task 4.7.1: repacked views hold contiguous 4-row blocks - keep chunk starts 4-row aligned */
        uint64_t tasks = 1 + (uint64_t)(jobs[i].W.rows - 1) / (unsigned)ch;
        if (UINT64_MAX - total < tasks) {
            mm_dispatch(packed, n, first, chunk, total); n = 0; total = 0;
        }
        packed[n] = jobs[i];
        if (first) { chunk[n] = (int)ch; first[n] = total; }
        else { packed[n].dispatch_chunk = (int)ch; packed[n].dispatch_first = total; }
        ++n; total += tasks;
    }
    if (n) mm_dispatch(packed, n, first, chunk, total);
    if (cov && prof_jobs) {
        int group = prof_jobs > 1;
        coverage_add(&cov->lists[profile->phase][group], 1);
        coverage_add(&cov->jobs[profile->phase][group], prof_jobs);
    }
    MP_END(MP_PROJECT);
}
static void mm_run(MMJob *jobs, int njobs) { mm_run_ex(jobs, njobs, -1); }
static MMJob job(const QMat *W, int T, const float *xf, int xf_stride, const int8_t *xq, const float *xd,
                 float *out, int out_stride) {
    MMJob j; j.dispatch_chunk = 0; j.dispatch_first = 0; j.W = *W; j.W0 = *W; j.T = T; j.xf = xf; j.xf_stride = xf_stride; j.xq = xq; j.xd = xd;
    j.out = out; j.out_stride = out_stride;
#if defined(__x86_64__) || defined(_M_X64)
    const RpMat *e = rp_find(W->data, W->type, W->cols);   /* Task 4.6.3: switch the 4-row path to the pre-transposed copy */
    if (e) j.W = e->rp;
#endif
    return j;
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
            p->cpu_undo_capacity += (uint64_t)m->spec_cap * m->c[C_LIN_NV] *
                                    m->c[C_LIN_DK] * m->c[C_LIN_DV] * sizeof(float);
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
    if (T >= 17 && T <= 64 && cols >= 256) {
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

/* Full-precision activations (the vision encoder has a few tokens with huge values that
   8-bit activation rounding would damage): each task unpacks 16 weight rows to floats and
   multiplies them with all T rows. */
typedef struct { const QMat *W; const float *X; int T; float *Y; } FMCtx;
static void fm_task(void *vc, int task, int th) {
    (void)th; const FMCtx *c = (const FMCtx *)vc;
    int cols = c->W->cols;
    int64_t r0 = (int64_t)task * 16, r1 = r0 + 16 < c->W->rows ? r0 + 16 : c->W->rows;
    float *w = (float *)malloc(sizeof(float) * (size_t)16 * cols);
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
    free(w);
}
void model_matmul(const QMat *W, const float *X, int T, float *Y) {
    FMCtx c = {W, X, T, Y};
    pool_run(fm_task, &c, (int)((W->rows + 15) / 16));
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
    MMJob j[2]; int nj = 0;
    if (hc->down.type != WT_F32) quant_rows(m->normed, T, W, W, m->qa, m->qad);
    j[nj++] = job(&hc->down, T, m->normed, W, m->qa, m->qad, m->mid, R);
    if (inj) j[nj++] = job(&hc->inj, T, m->normed, W, m->qa, m->qad, m->injraw, HC);
    mm_run(j, nj);
    for (int i = 0; i < T * R; i++) m->mid[i] = siluf(m->mid[i] / (float)HC);
    if (hc->up.type != WT_F32) quant_rows(m->mid, T, R, R, m->qb, m->qbd);
    j[0] = job(&hc->up, T, m->mid, R, m->qb, m->qbd, m->upb, W);
    mm_run(j, 1);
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
    for (int t = 0; t < T; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)t * D, norm, D, m->eps, 1);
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
typedef struct { Model *m; int T; int64_t *ids; } PleCtx;
static void ple_fetch_task(void *v, int task, int thread) {
    PleCtx *c = (PleCtx *)v; Model *m = c->m; Ple *P = &m->ple;
    int t = task / P->n_heads, h = task % P->n_heads;
    int64_t row = c->ids[task];
    float *dst = m->E + (size_t)t * m->c[C_PLE_DIM] + (size_t)h * P->head_dim;
    size_t rb = P->table.row_bytes;
    if (m->engram_direct) {
        uint64_t off = P->table_file_off + (uint64_t)row * rb;
        uint64_t a = off & ~(uint64_t)4095;
        uint32_t len = (uint32_t)(((off + rb) - a + 4095) & ~(uint64_t)4095);
        uint8_t *buf = m->iobuf + (size_t)thread * 65536;
        if (len <= 65536 && raw_read(&m->raw, buf, a, len) >= (int)(off + rb - a)) {
            dequant_row_raw(P->table.type, buf + (off - a), P->head_dim, dst);
            return;
        }
    }
    dequant_row(&P->table, row, dst);
}
static void ple_forward(Model *m, int T) {
    Ple *P = &m->ple;
    int D = m->c[C_HIDDEN], HC = m->HCn, W = HC * D, PD = m->c[C_PLE_DIM];
    int ng = m->c[C_NGRAM], hpn = m->c[C_HEADS_PER_NGRAM], K = m->c[C_PLE_CONV_K], dil = ng;
    int NS = P->nslot;
    int64_t *ids = (int64_t *)malloc(sizeof(int64_t) * T * P->n_heads);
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
    PleCtx pc = {m, T, ids};
    pool_run(ple_fetch_task, &pc, T * P->n_heads);
    free(ids);

    if (P->key.type != WT_F32 || P->value.type != WT_F32) quant_rows(m->E, T, PD, PD, m->qa, m->qad);
    MMJob j[2];
    j[0] = job(&P->key, T, m->E, PD, m->qa, m->qad, m->KB, W);
    j[1] = job(&P->value, T, m->E, PD, m->qa, m->qad, m->VB, D);
    mm_run(j, 2);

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
}

/* ------------------------------------------------------------------ Gated DeltaNet
   A "linear attention" layer: instead of looking back at every past token, each head
   keeps a fixed 128x128 memory matrix that is updated with the delta rule every token. */
typedef struct { Model *m; Layer *L; int T; } LinCtx;
static int conv_slots(const Model *m) { int K = m->c[C_CONV_K]; return (K > 1 ? K - 1 : 1) + RING_EXTRA; }
static void lin_conv_task(void *v, int task, int th) {
    (void)th;
    LinCtx *c = (LinCtx *)v; Model *m = c->m; Layer *L = c->L;
    int K = m->c[C_CONV_K], CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    int NS = conv_slots(m);
    int c0 = task * 256, c1 = c0 + 256 < CD ? c0 + 256 : CD;
    for (int t = 0; t < c->T; t++) {
        int p = m->slot0 + t;
        float *x = m->QKV + (size_t)t * CD;
        float *keep = L->conv_ring + (size_t)(p % NS) * CD;
        for (int ch = c0; ch < c1; ch++) {
            const float *w = L->conv_w + (size_t)ch * K;
            float in = x[ch], y = w[K - 1] * in;
            for (int j = 0; j < K - 1; j++) {
                int pp = p - (K - 1) + j;
                if (pp >= 0) y += w[j] * L->conv_ring[(size_t)(pp % NS) * CD + ch];
            }
            keep[ch] = in;
            x[ch] = siluf(y);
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
        if (dk == 128 && dv == 128) deltanet_step_f32(S, dk, dv, expf(g), beta, k, vv, q, o);
        else gated_delta_step(S, q, k, vv, expf(g), beta, o, dk, dv);
        if (t < m->snap_n) memcpy(L->S_snap + ((size_t)t * nv + h) * ssz, S, sizeof(float) * ssz);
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
static void deltanet(Model *m, Layer *L, int T) {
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
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[0] = job(&L->qkv, T, m->X, D, m->qa, m->qad, m->QKV, CD);
        j[1] = job(&L->z, T, m->X, D, m->qa, m->qad, m->Z, VD);
        j[2] = job(&L->b, T, m->X, D, m->qa, m->qad, m->BA, 2 * nv);
        j[3] = job(&L->a, T, m->X, D, m->qa, m->qad, m->BA + nv, 2 * nv);
        mm_run(j, 4);
    }
    LinCtx c = {m, L, T};
    { MP_BEGIN; pool_run(lin_conv_task, &c, (CD + 255) / 256); MP_END(MP_CONV); }
    { MP_BEGIN; pool_run(lin_head_task, &c, nv); MP_END(MP_UPDATE); }
    if (profile && m->snap_n > 0)
        profile->recur_saves += (uint64_t)m->snap_n * nv * dk * dv * sizeof(float);
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->CORE, VD, T, m->Y, D); return; }
    quant_rows(m->CORE, T, VD, VD, m->qa, m->qad);
    j[0] = job(&L->out, T, m->CORE, VD, m->qa, m->qad, m->Y, D);
    mm_run(j, 1);
}

/* ------------------------------------------------------------------ gated attention (+ QSA indexer)
   Classic attention over the key/value cache. In Qwen4, for long chats the indexer picks
   the most relevant 2,048 earlier tokens (in blocks of 4) so the cost stays bounded. */
typedef struct { Model *m; Layer *L; int T, quest; } AttCtx;   /* quest: the layer-wide page selection is active (decode, Task 4.6.1) */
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
static void att_head_task(void *v, int task, int th) {
    AttCtx *c = (AttCtx *)v; Model *m = c->m; Layer *L = c->L;
    int nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int t = task / nh, h = task % nh, kvh = h / (nh / nkv), p = m->slot0 + t;
    int budget = m->c[C_IDX_BUDGET], ratio = m->c[C_IDX_RATIO];
    const float *q = m->QH + (size_t)t * nh * hd + h * hd;
    float *sc = m->tscore + (size_t)th * m->ctx * 2;
    int n = m->nsel[t] < 0 ? p + 1 : m->nsel[t];
    const int *sel = m->nsel[t] < 0 ? NULL : m->sel + (size_t)t * (budget + ratio);
    if (c->quest) {   /* Task 4.6.1: the layer-wide Quest page selection covers every head of the decode row */
        n = m->qnsel[0] < 0 ? p + 1 : m->qnsel[0];
        sel = m->qnsel[0] < 0 ? NULL : m->qsel;
    }
    float scale = L->scale > 0 ? L->scale : m->attn_mul / sqrtf((float)hd), mx = -1e30f;
    int i0 = L->window && !sel && n > L->window ? n - L->window : 0;   /* sliding window: the last `window` positions */
    for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        sc[i] = kv_dot(m->kvt, q, L->kc + ((size_t)j * nkv + kvh) * L->kv_row, hd) * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    float sum = 0;
    for (int i = i0; i < n; i++) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
    float *o = m->AO + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int i = i0; i < n; i++) {
        int j = sel ? sel[i] : i;
        kv_axpy(m->kvt, o, sc[i] / sum, L->vc + ((size_t)j * nkv + kvh) * L->kv_row, hd);
    }
    if (m->qgate) {
        const float *gate = m->QP + (size_t)t * nh * hd * 2 + h * hd * 2 + hd;
        for (int i = 0; i < hd; i++) o[i] *= sigmoidf(gate[i]);
    }
}

#if defined(VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION) && VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION && \
    (defined(__x86_64__) || defined(_M_X64)) && !defined(VKLLM_KV_Q8_REFERENCE)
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
    return base + ((size_t)(sel ? sel[i] : i) * L->nkv + kvh) * L->kv_row;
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

static int att_q8_tiles(const AttCtx *c, int nh) {
    Model *m = c->m; const Layer *L = c->L;
    int T = c->T, nkv = L->nkv, hd = L->hd;
    if (m->kvt != KV_Q8 || T <= 0 || nh <= 0 || nkv <= 0 || nh % nkv ||
        hd <= 0 || hd % 64 || L->kv_row != kv_row_bytes(KV_Q8, hd) || !L->kc || !L->vc)
        return 0;
    int rep = nh / nkv, per_group = rep / 2 + rep % 2;
    /* Focus cross-row reuse on short, contiguous batches. Sparse/indexed masks
       are paired within one row only, where the selection array is identical. */
    int row_pairs = T >= 2 && T <= 4 && !L->has_idx && !c->quest && L->window != 1 ? T / 2 : 0;
    if (row_pairs == 0 && rep < 2) return 0;
    AttQ8Tiles tiles = {*c, rep, per_group, nkv * per_group, row_pairs * nh};
    int tasks = tiles.row_pair_tiles + (T - 2 * row_pairs) * tiles.head_tiles;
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
    const char *part = "K";
    /* Read directly into the unpublished owner page. No attention jobs run until
       both halves are complete, including short-read checks in kv_file_read. */
    if (kv_file_read(&m->kfile, kv_page_k(L, pg), off, half) == 0) {
        part = "V";
        if (kv_file_read(&m->kfile, kv_page_v(L, pg), off + half, half) == 0) {
            L->res[pg] = 1;
            return 0;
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
    int nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd, rep = nh / nkv;
    const float *q = m->QH;   /* row 0: quest selection only runs for T == 1 */
    int c0 = c->lo + i * 64, c1 = c->hi < c->lo + (i + 1) * 64 ? c->hi : c->lo + (i + 1) * 64;
    for (int b = c0; b < c1; b++) {
        float best = -1e30f;
        for (int g = 0; g < nkv; g++) {
            const float *mn = O->kmin + ((size_t)g * m->qnbl + b) * hd;
            const float *mx = O->kmax + ((size_t)g * m->qnbl + b) * hd;
            for (int h = 0; h < rep; h++) {
                const float *qh = q + (size_t)(g * rep + h) * hd;
                float s = 0;
                for (int d = 0; d < hd; d++) s += qh[d] > 0 ? qh[d] * mx[d] : qh[d] * mn[d];
                if (s > best) best = s;
            }
        }
        m->qscore[b] = best;
    }
}
/* the decode selection of a layer: an ascending list of token positions in m->qsel. Returns the
   list length, or -1 when every candidate page is attended anyway (the dense path has identical
   math). Candidates are the full pages between the pinned sink and local ones. */
static int quest_select(Model *m, Layer *L) {
    int n = m->slot0 + 1, nb = n / KV_PAGE_TOKENS;
    int lo = KV_PAGE_SINK, hi = nb - KV_PAGE_LOCAL, k = m->qsp;
    if (hi <= lo || hi - lo <= k) return -1;
    static int hid[256]; static float hs[256];   /* a min-heap of the k best ids (ties keep the lowest); attention runs serialized */
    QSCtx c = {m, L, lo, hi};
    pool_run(quest_score_task, &c, (hi - lo + 63) / 64);
    int nk = 0;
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
    for (int i = 1; i < nk; i++)   /* ascending block order (the reference token order) */
        for (int j = i; j > 0 && hid[j] < hid[j - 1]; j--) { int t = hid[j]; hid[j] = hid[j - 1]; hid[j - 1] = t; }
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
static void ss_apply(Model *m, int mod, const float *x, int xs, float *y, int ys, int nout, int T);
static int attention(Model *m, Layer *L, int T, int spill) {
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    int IW = (ih + 1) * id, NSI = L->has_idx ? idx_slots(m) : 1;
    int qm = 1 + m->qgate;   /* q_proj rows per head: hd (Llama) or 2*hd (with the output gate) */
    int own = L->kv_src < 0;   /* Gemma 4: a layer that shares the cache of an earlier one has only q and o */
    MMJob j[4]; int nj = 0;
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
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[nj++] = job(&L->q, T, m->X, D, m->qa, m->qad, m->QP, nh * hd * qm);
        if (own) {
            j[nj++] = job(&L->k, T, m->X, D, m->qa, m->qad, m->KP, nkv * hd);
            if (L->v.data) j[nj++] = job(&L->v, T, m->X, D, m->qa, m->qad, m->VP, nkv * hd);
        }
        if (L->has_idx) j[nj++] = job(&L->idx_qk, T, m->X, D, m->qa, m->qad, m->IDX, IW);
        mm_run(j, nj);
        if (m->ss_on && m->ss && L->idx >= 0) {   /* SoloSpec: adapter deltas on the fly (draft pass, CPU layers) */
            int *sl = m->ss->slot + L->idx * 7;
            ss_apply(m, sl[0], m->X, D, m->QP, nh * hd * qm, nh * hd * qm, T);
            if (own) {
                ss_apply(m, sl[1], m->X, D, m->KP, nkv * hd, nkv * hd, T);
                if (L->v.data) ss_apply(m, sl[2], m->X, D, m->VP, nkv * hd, nkv * hd, T);
            }
        }
    }
    if (L->q_b) bias_rows(m->QP, nh * hd * qm, L->q_b, nh * hd * qm, T);
    if (own && L->k_b) bias_rows(m->KP, nkv * hd, L->k_b, nkv * hd, T);
    if (own && L->v_b) bias_rows(m->VP, nkv * hd, L->v_b, nkv * hd, T);
    float *tmp = m->tmp;
    for (int t = 0; t < T; t++) {
        int p = m->slot0 + t;
        const int *p3 = L->rp + 3 * p;
        for (int g = 0; own && g < nkv; g++) {
            const float *kr = m->KP + (size_t)t * nkv * hd + g * hd;
            if (L->k_norm) rmsnorm(tmp, kr, L->k_norm, hd, m->eps, 1); else memcpy(tmp, kr, sizeof(float) * hd);
            rope_l(m, L, tmp, p3);
            kv_store(m->kvt, L->kc + ((size_t)p * nkv + g) * L->kv_row, tmp, hd);
            if (L->qpb) {   /* Task 4.6.1: page envelope (before vnorm reuses tmp) and residency */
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
            kv_store(m->kvt, L->vc + ((size_t)p * nkv + g) * L->kv_row, vr, hd);
        }
        for (int h = 0; h < nh; h++) {
            float *qh = m->QH + (size_t)t * nh * hd + h * hd;
            const float *qr = m->QP + (size_t)t * nh * hd * qm + h * hd * qm;
            if (L->q_norm) rmsnorm(qh, qr, L->q_norm, hd, m->eps, 1); else memcpy(qh, qr, sizeof(float) * hd);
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
    int ql = quest_on(m, L), QL = ql && T == 1;
    if (QL) m->qnsel[0] = quest_select(m, L);
    if (spill) {
        if (L->qpb) ssd_evict(m, L);   /* full cold pages spill; failed writes keep them resident */
        int rc = ssd_ensure(m, L, T);   /* resolve the shared owner before any attention reads */
        if (rc) return rc;
    }
    AttCtx c = {m, L, T, QL};
    pool_run(att_select_task, &c, T);
#ifdef GROUPED_Q8_ATTENTION
    if (!att_q8_tiles(&c, nh))
#endif
        pool_run(att_head_task, &c, T * nh);
    if (skip_on(m, &L->c_out, T, m->skip)) { skip_mm(m, &L->c_out, m->skip, m->AO, nh * hd, T, m->Y, D); bias_rows(m->Y, D, L->o_b, D, T); return 0; }
    quant_rows(m->AO, T, nh * hd, nh * hd, m->qa, m->qad);
    j[0] = job(&L->o, T, m->AO, nh * hd, m->qa, m->qad, m->Y, D);
    mm_run(j, 1);
    if (m->ss_on && m->ss && L->idx >= 0) ss_apply(m, m->ss->slot[L->idx * 7 + 3], m->AO, nh * hd, m->Y, D, D, T);
    bias_rows(m->Y, D, L->o_b, D, T);
    return 0;
}

/* ------------------------------------------------------------------ MLP
   Mixture of experts: a router scores 256 experts per token and keeps the best 8; only
   those 8 small networks (plus one always-on shared expert) run. All selected experts
   of the layer are computed in one parallel step: first every expert's gate/up rows,
   then every expert's down rows, then a weighted sum.
   Dense (smaller models): one SwiGLU MLP. */
static void dense_mlp(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], I = L->inter ? L->inter : m->c[C_INTER];
    MMJob j[2];
    if (skip_on(m, &L->c_gu, T, 0.5f * m->skip)) skip_mm(m, &L->c_gu, 0.5f * m->skip, m->X, D, T, m->GU, 2 * I);
    else {
        quant_rows(m->X, T, D, D, m->qa, m->qad);
        j[0] = job(&L->mlp_gate, T, m->X, D, m->qa, m->qad, m->GU, 2 * I);
        j[1] = job(&L->mlp_up, T, m->X, D, m->qa, m->qad, m->GU + I, 2 * I);
        mm_run(j, 2);
        if (m->ss_on && m->ss && L->idx >= 0) {   /* SoloSpec: adapter deltas on the fly (draft pass, CPU layers) */
            int *sl = m->ss->slot + L->idx * 7;
            ss_apply(m, sl[4], m->X, D, m->GU, 2 * I, I, T);
            ss_apply(m, sl[5], m->X, D, m->GU + I, 2 * I, I, T);
        }
    }
    bias_rows(m->GU, 2 * I, L->gate_b, I, T);
    bias_rows(m->GU + I, 2 * I, L->up_b, I, T);
    for (int t = 0; t < T; t++) {
        const float *g = m->GU + (size_t)t * 2 * I;
        float *h = m->Hs + (size_t)t * I;
        if (m->gelu) for (int i = 0; i < I; i++) h[i] = gelu_tanhf(g[i]) * g[I + i];
        else for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
    }
    if (skip_on(m, &L->c_down, T, m->skip)) { skip_mm(m, &L->c_down, m->skip, m->Hs, I, T, m->Y, D); bias_rows(m->Y, D, L->down_b, D, T); return; }
    quant_rows(m->Hs, T, I, I, m->qb, m->qbd);
    j[0] = job(&L->mlp_down, T, m->Hs, I, m->qb, m->qbd, m->Y, D);
    mm_run(j, 1);
    if (m->ss_on && m->ss && L->idx >= 0) ss_apply(m, m->ss->slot[L->idx * 7 + 6], m->Hs, I, m->Y, D, D, T);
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
    switch (type) {
    case WT_Q8: case WT_Q4: case WT_Q2: case WT_Q3: case WT_Q2A: case WT_IQ4NL: case WT_KF4:
        return 1;
    default: return 0;
    }
}
#endif
static void moe(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int IM = MI > SI ? MI : SI, nb = D / QBLOCK;
    MMJob j[2];
    int nj0 = 0, sig = m->c[C_ROUTER] == 1;
    j[nj0++] = job(&L->router, T, m->X, D, NULL, NULL, m->RL, E);
    if (L->shared_gate.data) j[nj0++] = job(&L->shared_gate, T, m->X, D, NULL, NULL, m->SG, 1);
    mm_run(j, nj0);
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
        for (int k = 0; k < K; k++) tw[k] *= scale;
    }
    /* slots: expert assignments grouped by expert, then one shared-expert slot per token */
    memset(m->ex_count, 0, sizeof(int) * E);
    for (int i = 0; i < T * K; i++) m->ex_count[m->topi[i]]++;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    int NA = T * K;
    quant_rows(m->X, T, D, D, m->qb, m->qbd);  /* quantize each token once, then copy into its slots */
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            int e = m->topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = m->topw[t * K + k];
        }
    int copy_slots = NA + T;
    const int8_t *qsh = m->qa + (size_t)NA * D;
    const float *dsh = m->qad + (size_t)NA * XD_ROW(nb);
#if VKLLM_EXPERIMENT_MOE_INPUT_REUSE
    /* Shared gate/up see every current token once, in original order. Reuse
       the still-live read-only quantized input, with routed gathers retained.
       Keep the legacy copy path for F32, missing or unsupported weights. */
    if (L->sh_gate.data && L->sh_up.data &&
        mm_uses_quantized_input(L->sh_gate.type) && mm_uses_quantized_input(L->sh_up.type)) {
        qsh = m->qb;
        dsh = m->qbd;
        copy_slots = NA;
        ProjectionCoverage *cov = profile ? active_projection_coverage() : NULL;
        if (cov) coverage_add(&cov->shared_pack_borrowed_rows[profile->phase], (unsigned)T);
    }
#endif
    for (int s = 0; s < copy_slots; s++) {
        int t = s < NA ? m->slot_tok[s] : s - NA;
        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
        if (L->ex_gate_up.type == WT_F32 || L->sh_gate.type == WT_F32)
            memcpy(m->Xs + (size_t)s * D, m->X + (size_t)t * D, sizeof(float) * D);
    }
    /* phase 1: gate+up projections of every active expert */
    MMJob *jobs = m->moe_jobs;
    int nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_gate_up, (int64_t)e * 2 * MI, 2 * MI);
        jobs[nj++] = job(&w, n, m->Xs + (size_t)s0 * D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb),
                         m->GU + (size_t)s0 * 2 * IM, 2 * IM);
    }
    int nrouted = nj;
    if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)nj;
    jobs[nj++] = job(&L->sh_gate, T, m->Xs + (size_t)NA * D, D, qsh, dsh, m->GU + (size_t)NA * 2 * IM, 2 * IM);
    jobs[nj++] = job(&L->sh_up, T, m->Xs + (size_t)NA * D, D, qsh, dsh, m->GU + (size_t)NA * 2 * IM + SI, 2 * IM);
    mm_run_ex(jobs, nj, nrouted);
    /* SwiGLU */
    for (int s = 0; s < NA + T; s++) {
        int I = s < NA ? MI : SI;
        const float *g = m->GU + (size_t)s * 2 * IM;
        float *h = m->Hs + (size_t)s * IM;
        for (int i = 0; i < I; i++) h[i] = siluf(g[i]) * g[I + i];
    }
    if (g_im.on && m->HCn >= 1 && L->ex_gate_up.type != WT_F32) imatrix_add(m, L, NA, IM);
    int8_t *qe = m->qb, *qs = m->qb + (size_t)NA * MI;
    float *de = m->qbd, *ds = m->qbd + NA * XD_ROW(MI / QBLOCK);
    quant_rows(m->Hs, NA, MI, IM, qe, de);
    quant_rows(m->Hs + (size_t)NA * IM, T, SI, IM, qs, ds);
    /* phase 2: down projections */
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_down, (int64_t)e * D, D);
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * IM, IM, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK),
                         m->DS + (size_t)s0 * D, D);
    }
    nrouted = nj;
    jobs[nj++] = job(&L->sh_down, T, m->Hs + (size_t)NA * IM, IM, qs, ds, m->DS + (size_t)NA * D, D);
    mm_run_ex(jobs, nj, nrouted);
    /* combine */
    memset(m->Y, 0, sizeof(float) * T * D);
    for (int s = 0; s < NA; s++) axpy_f32(m->Y + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
    for (int t = 0; t < T; t++)   /* shared expert: gated (Qwen) or always fully on (MiniCPM5) */
        axpy_f32(m->Y + (size_t)t * D, L->shared_gate.data ? sigmoidf(m->SG[t]) : 1.0f, m->DS + (size_t)(NA + t) * D, D);
}

/* Hybrid GPU path: the GPU did everything up to the router; the routed experts that are not in GPU
   memory run here. X = the T rows the experts read, topi / topw = their T x top-k expert ids and
   weights, cpu[i] != 0 (NULL = all) selects the assignments computed here. out = T x D: the
   weighted sum of those experts' outputs (the shared expert is added by the GPU). Same steps as
   moe() above, without the shared expert. */
void model_moe_cpu(Model *m, const Layer *L, int T, const float *X, const int *topi, const float *topw, const uint8_t *cpu, float *out) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], nb = D / QBLOCK;
    memset(out, 0, sizeof(float) * (size_t)T * D);
    memset(m->ex_count, 0, sizeof(int) * E);
    int NA = 0;
    for (int i = 0; i < T * K; i++) if (!cpu || cpu[i]) { m->ex_count[topi[i]]++; NA++; }
    if (!NA) return;
    int acc = 0;
    for (int e = 0; e < E; e++) { m->ex_start[e] = acc; acc += m->ex_count[e]; m->ex_count[e] = 0; }
    quant_rows(X, T, D, D, m->qb, m->qbd);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            if (cpu && !cpu[t * K + k]) continue;
            int e = topi[t * K + k], s = m->ex_start[e] + m->ex_count[e]++;
            m->slot_tok[s] = t; m->slot_w[s] = topw[t * K + k];
        }
    for (int s = 0; s < NA; s++) {
        int t = m->slot_tok[s];
        memcpy(m->qa + (size_t)s * D, m->qb + (size_t)t * D, D);
        memcpy(m->qad + s * XD_ROW(nb), m->qbd + t * XD_ROW(nb), sizeof(float) * XD_ROW(nb));
        if (L->ex_gate_up.type == WT_F32) memcpy(m->Xs + (size_t)s * D, X + (size_t)t * D, sizeof(float) * D);
    }
    MMJob *jobs = m->moe_jobs;
    int nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_gate_up, (int64_t)e * 2 * MI, 2 * MI);
        jobs[nj++] = job(&w, n, m->Xs + (size_t)s0 * D, D, m->qa + (size_t)s0 * D, m->qad + s0 * XD_ROW(nb),
                         m->GU + (size_t)s0 * 2 * MI, 2 * MI);
    }
    if (spec_meter) spec_meter->cpu_expert_sets += (unsigned)nj;
    mm_run_ex(jobs, nj, nj);
    for (int s = 0; s < NA; s++) {
        const float *g = m->GU + (size_t)s * 2 * MI;
        float *h = m->Hs + (size_t)s * MI;
        for (int i = 0; i < MI; i++) h[i] = siluf(g[i]) * g[MI + i];
    }
    int8_t *qe = m->qb; float *de = m->qbd;
    quant_rows(m->Hs, NA, MI, MI, qe, de);
    nj = 0;
    for (int e = 0; e < E; e++) {
        int n = m->ex_count[e], s0 = m->ex_start[e];
        if (!n) continue;
        QMat w = sub_rows(&L->ex_down, (int64_t)e * D, D);
        jobs[nj++] = job(&w, n, m->Hs + (size_t)s0 * MI, MI, qe + (size_t)s0 * MI, de + s0 * XD_ROW(MI / QBLOCK),
                         m->DS + (size_t)s0 * D, D);
    }
    mm_run_ex(jobs, nj, nj);
    for (int s = 0; s < NA; s++) axpy_f32(out + (size_t)m->slot_tok[s] * D, m->slot_w[s], m->DS + (size_t)s * D, D);
}

/* one decoder layer on the T rows in m->H (cache slots m->slot0 ...) */
/* Gemma 4: the output of a block is normalised (post norm) before it joins the residual stream */
static void post_norm_rows(Model *m, const float *w, int T) {
    int D = m->c[C_HIDDEN];
    for (int t = 0; t < T; t++) {
        float *y = m->Y + (size_t)t * D;
        rmsnorm(m->tmp, y, w, D, m->eps, 1);
        memcpy(y, m->tmp, sizeof(float) * D);
    }
}
/* Gemma 4 E-models: the per-layer inputs of the T new rows, (norm(proj(embedding) / sqrt(D)) + table row * sqrt(width)) / sqrt(2), for every layer */
static void gple_prepare(Model *m, const int *tokens, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim, PW = NL * pd;
    quant_rows(m->X, T, D, D, m->qa, m->qad);
    MMJob j = job(&m->gple_proj, T, m->X, D, m->qa, m->qad, m->PLP, PW);
    mm_run(&j, 1);
    float *tab = m->PG;   /* scratch: one table row */
    for (int t = 0; t < T; t++) {
        dequant_row(&m->gple_embed, tokens[t], tab);
        float *pe = m->PLI + (size_t)t * PW, *pp = m->PLP + (size_t)t * PW;
        for (int l = 0; l < NL; l++) {
            float *a = pp + (size_t)l * pd;
            for (int i = 0; i < pd; i++) a[i] *= 1.0f / sqrtf((float)D);
            rmsnorm(a, a, m->gple_norm, pd, m->eps, 1);
            for (int i = 0; i < pd; i++) pe[(size_t)l * pd + i] = (a[i] + tab[(size_t)l * pd + i] * sqrtf((float)pd)) * 0.70710678118654752f;
        }
    }
}
static void ple_block(Model *m, Layer *L, int T) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS], pd = m->gple_dim;
    quant_rows(m->H, T, D, D, m->qa, m->qad);
    MMJob j = job(&L->ple_gate, T, m->H, D, m->qa, m->qad, m->PG, pd);
    mm_run(&j, 1);
    for (int t = 0; t < T; t++) {
        float *g = m->PG + (size_t)t * pd;
        const float *pli = m->PLI + ((size_t)t * NL + L->idx) * pd;
        for (int i = 0; i < pd; i++) g[i] = gelu_tanhf(g[i]) * pli[i];
    }
    quant_rows(m->PG, T, pd, pd, m->qb, m->qbd);
    j = job(&L->ple_proj, T, m->PG, pd, m->qb, m->qbd, m->Y, D);
    mm_run(&j, 1);
    post_norm_rows(m, L->ple_norm, T);
    mix_out(m, T);
}
static int layer_forward(Model *m, Layer *L, int T, int spill) {
    mix_in(m, &L->attn_hc, L->in_norm, T);
    if (m->df.on && m->cap_slot >= 0) { df_capture(m, m->cap_slot, T, m->X); m->cap_slot = -1; }
    if (L->full) {
        MP_BEGIN;
        int rc = attention(m, L, T, spill);
        MP_END(MP_ATTN);
        if (rc) return rc;
    } else { MP_BEGIN; deltanet(m, L, T); MP_END(MP_DELTA); }
    if (L->pa_norm) post_norm_rows(m, L->pa_norm, T);
    mix_out(m, T);
    mix_in(m, &L->mlp_hc, L->post_norm, T);
    { MP_BEGIN; if (L->moe) moe(m, L, T); else dense_mlp(m, L, T); MP_END(MP_MLP); }
    if (L->pf_norm) post_norm_rows(m, L->pf_norm, T);
    mix_out(m, T);
    if (L->ple_gate.data) ple_block(m, L, T);
    if (L->scalar != 0.0f) {
        int D = m->c[C_HIDDEN];
        for (size_t i = 0; i < (size_t)T * D; i++) m->H[i] *= L->scalar;
    }
    return 0;
}

/* final mix/norm of n rows of m->H (starting at row r0) into m->X */
static void final_mix(Model *m, int r0, int n) {
    int D = m->c[C_HIDDEN], W = m->W;
    if (m->HCn > 1) {
        if (r0) memmove(m->H, m->H + (size_t)r0 * W, sizeof(float) * (size_t)n * W);
        hyper_in(m, &m->final_hc, n, m->X, NULL);
    } else {
        for (int t = 0; t < n; t++) rmsnorm(m->X + (size_t)t * D, m->H + (size_t)(r0 + t) * D, m->final_norm, D, m->eps, 1);
    }
}
static void lm_head(Model *m, const float *x, int n, float *logits) {
    int D = m->c[C_HIDDEN];
    MP_BEGIN;
    if (profile) profile->full_rows[profile->phase] += (uint64_t)n;
    if (m->lm_head.type != WT_F32) quant_rows(x, n, D, D, m->qa, m->qad);
    MMJob j = job(&m->lm_head, n, x, D, m->qa, m->qad, logits, m->c[C_VOCAB]);
    mm_run(&j, 1);
    MP_END(MP_FULL_HEAD);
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
    if ((V < 32768 && !force) || (m->lm_head.type != WT_Q8 && m->lm_head.type != WT_Q4 && m->lm_head.type != WT_Q3 && m->lm_head.type != WT_IQ4NL && m->lm_head.type != WT_KF4) || m->lm_head.rows < V) return;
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
    /* HC MTP has one native proposal even when copy-ahead is allowed a
       requested width >1. Still partition by requested K for copy admission. */
    int width = m->mtp.hc ? 1 : w->depth, next_width = m->mtp.hc ? 1 : next_depth;
    int valid = w->complete && w->native && w->offered == width && same &&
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
        head_scores(m, x, 1, logits, m->draft_c);
        return argmax(logits, V);
    }
    if (profile) ++profile->draft_restricted;
    int k = head_scores_part(m, x, 1, logits, m->draft_c, cutoff, alt ? w->dx : m->dx, alt ? w->ndx : m->ndx);
    int best = m->hsel[0];
    for (int i = 1; i < k; i++) if (logits[m->hsel[i]] > logits[best]) best = m->hsel[i];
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
        if (P->fc.type != WT_F32) quant_rows(m->cat2, R, 2 * D, 2 * D, m->qa, m->qad);
        MMJob j = job(&P->fc, R, m->cat2, 2 * D, m->qa, m->qad, m->H, D);
        mm_run(&j, 1);
    } else {
        if (P->e_proj.type != WT_F32) quant_rows(e, R, D, D, m->qa, m->qad);
        MMJob j = job(&P->e_proj, R, e, D, m->qa, m->qad, m->Y, D);
        mm_run(&j, 1);
        for (int r = 0; r < R; r++)
            for (int s = 0; s < HC; s++)
                rmsnorm(m->cat2 + (size_t)r * W + s * D, hid + (size_t)r * W + s * D, P->hnorm + s * D, D, m->eps, 1);
        if (P->h_proj.type != WT_F32) quant_rows(m->cat2, R * HC, D, D, m->qa, m->qad);
        j = job(&P->h_proj, R * HC, m->cat2, D, m->qa, m->qad, m->H, D);
        mm_run(&j, 1);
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
    if (!P->hc) rmsnorm(out, m->H + (size_t)(R - 1) * D, P->norm, D, m->eps, 1);
    else {
        if (R > 1) memmove(m->H, m->H + (size_t)(R - 1) * W, sizeof(float) * W);
        hyper_in(m, &P->mixer, 1, out, NULL);
    }
    memcpy(P->chain, out, sizeof(float) * D);
    if (want_logits) { MP_BEGIN; P->best = draft_best(m, out, P->logits); MP_END(MP_DRAFT_HEAD); }
}
/* draft k tokens starting from MTP slot `slot` whose row was just computed into logits */
static int mtp_chain(Model *m, int slot, int k, int *drafts) {
    Mtp *P = &m->mtp;
    int n = 0;
    drafts[n++] = P->best;
    /* further drafts reuse the MTP layer on its own output (Qwen3.5 only: Qwen4's layer needs all 4 streams) */
    while (n < k && !P->hc && slot + n < m->ctx - 1) {
        memcpy(P->spec_hid, P->chain, sizeof(float) * m->c[C_HIDDEN]);
        mtp_rows(m, P->spec_hid, &drafts[n - 1], slot + n, 1, 1);
        drafts[n] = P->best;
        n++;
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
    if (m->words_pilot) { m->words_pilot->native = 1; m->words_pilot->offered = n; }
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
/* Finalize the last successful FWD_SPEC, including width one and full acceptance.
   All target verification modes publish history here, once, before redrafting. */
static int commit_verified(Model *m, int accepted) {
    if (accepted < 0 || accepted >= m->spec_rows || m->pos - m->spec_base != m->spec_rows) return -1;
    int keep = accepted + 1;
    int nv = m->c[C_LIN_NV];
    size_t sz = (size_t)nv * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    int n_rows = m->pos - m->spec_base;
    if (keep < n_rows) {
        MP_BEGIN;
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            Layer *L = &m->layers[l];
            if (L->full) continue;
            if (L->gpu) {
                gpu_restore_state(m->gpu, l, keep - 1);
                if (profile) ++profile->gpu_restore_requests;
            } else {
                memcpy(L->S, L->S_snap + (size_t)(keep - 1) * sz, sizeof(float) * sz);
                if (profile) profile->recur_restore += (uint64_t)sizeof(float) * sz;
            }
        }
        MP_END(MP_RESTORE);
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
int model_ss_ok(const Model *m) { return m && m->ss && !ss_runtime(m)->broken; }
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
static QMat df_mat(DFlash *df, const char *name, int required) {
    QMat q; memset(&q, 0, sizeof q);
    const VkllmTensor *t = df_find(df, name);
    if (!t) {
        if (required) { fprintf(stderr, "error: tensor '%s' missing from draft file\n", name); exit(1); }
        return q;
    }
    q.data = df->mf.base + t->offset;
    q.type = (int)t->type;
    q.cols = (int)t->shape[t->ndim - 1];
    q.rows = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) q.rows *= (int64_t)t->shape[d];
    q.row_bytes = qmat_row_bytes(q.type, q.cols);
    if (q.type != WT_I64 && q.row_bytes * (uint64_t)q.rows != t->nbytes) {
        fprintf(stderr, "error: draft tensor '%s' has unexpected size\n", name); exit(1);
    }
    return q;
}
static const float *df_f32(DFlash *df, const char *name) {
    QMat q = df_mat(df, name, 1);
    if (q.type != WT_F32) { fprintf(stderr, "error: draft tensor '%s' must be f32\n", name); exit(1); }
    return (const float *)q.data;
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

/* Append T context rows (target features captured at slots slot0..) to the draft KV cache. */
static void df_commit(Model *m, int slot0, int T) {
    DFlash *df = &m->df;
    int H = df->H, nkv = df->nkv, hd = df->hd, fw = df->feat_w;
    for (int c0 = 0; c0 < T; c0 += 16) {
        int Tc = T - c0 < 16 ? T - c0 : 16;
        const float *feat = df->feat + (size_t)c0 * fw;
        if (df->fc.type != WT_F32) quant_rows(feat, Tc, fw, fw, df->qa, df->qad);
        MMJob j = job(&df->fc, Tc, feat, fw, df->qa, df->qad, df->ctxproj, H);
        mm_run(&j, 1);
        for (int t = 0; t < Tc; t++)
            rmsnorm(df->ctxproj + (size_t)t * H, df->ctxproj + (size_t)t * H, df->hidden_norm, H, df->eps, 0);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            if (L->k.type != WT_F32) quant_rows(df->ctxproj, Tc, H, H, df->qa, df->qad);
            MMJob jj[2];
            jj[0] = job(&L->k, Tc, df->ctxproj, H, df->qa, df->qad, df->k, nkv * hd);
            jj[1] = job(&L->v, Tc, df->ctxproj, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(jj, 2);
            for (int t = 0; t < Tc; t++) {
                int p = slot0 + c0 + t;
                int pos = m->rp[3 * p];
                for (int g = 0; g < nkv; g++) {
                    float *kr = df->k + (size_t)t * nkv * hd + g * hd;
                    rmsnorm(df->convx, kr, L->k_norm, hd, df->eps, 0);
                    df_rope(df, df->convx, pos);
                    store_f16(L->kc + (size_t)(df->pos + c0 + t) * nkv * hd + g * hd, df->convx, hd);
                    store_f16(L->vc + (size_t)(df->pos + c0 + t) * nkv * hd + g * hd,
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

static void df_load(Model *m, const char *path) {
    DFlash *df = &m->df;
    if (map_file(path, &df->mf)) { fprintf(stderr, "error: cannot open draft file '%s'\n", path); exit(1); }
    const VkllmHeader *h = (const VkllmHeader *)df->mf.base;
    if (df->mf.size < sizeof(VkllmHeader) || memcmp(h->magic, "DFLASH1\0", 8) != 0 || h->version < 1 || h->version > VKLLM_VERSION) {
        fprintf(stderr, "error: '%s' is not a DFlash draft file (run tools/convert.py --draft-model ...)\n", path); exit(1);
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
    if (df->H != D || c[23] != V || df->mask >= V || df->NL < 1 || df->NL > DF_MAX_LAYERS ||
        df->ncap < 1 || df->ncap > DF_MAX_CAP || df->block < 2 || df->block > SPEC_MAX + 1 ||
        df->nh % df->nkv || df->hd % 2 || df->rot % 2 || df->rot > df->hd) {
        fprintf(stderr, "error: draft file '%s' does not fit this model (hidden/vocab/layers)\n", path); exit(1);
    }
    for (int i = 0; i < df->ncap; i++) if (df->ids[i] < 0 || df->ids[i] >= NL) {
        fprintf(stderr, "error: draft capture layer %d out of range (model has %d layers)\n", df->ids[i], NL); exit(1);
    }
    df->fc = df_mat(df, "fc.weight", 1);
    if (df->fc.cols != df->ncap * D || df->fc.rows != df->H) { fprintf(stderr, "error: draft fc has the wrong shape\n"); exit(1); }
    df->hidden_norm = df_f32(df, "hidden_norm.weight");
    df->norm = df_f32(df, "norm.weight");
    char n[200];
    for (int l = 0; l < df->NL; l++) {
        DLayer *L = &df->L[l];
        L->full = h->layer_types[l] == 1;
#define DM(f, nm) snprintf(n, sizeof n, "layers.%d.%s", l, nm); L->f = df_mat(df, n, 1)
#define DF(f, nm) snprintf(n, sizeof n, "layers.%d.%s", l, nm); L->f = df_f32(df, n)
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
        df->sel_proj = df_mat(df, "candidate_selector.hidden_projection.weight", 1);
        df->pred_cb = df_mat(df, "candidate_selector.predecessor_codebook.weight", 1);
        df->succ_cb = df_mat(df, "candidate_selector.successor_codebook.weight", 1);
        if (df->sel_rank < 1 || df->sel_topk < 1 || df->sel_topk > 64 || df->conv_k < 1 ||
            df->H % df->conv_group || df->pred_cb.rows < V || df->succ_cb.rows < V) {
            fprintf(stderr, "error: bad DFlash2 selector/conv config\n"); exit(1);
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
        df->L[l].kc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * kv);
        df->L[l].vc = (uint16_t *)aligned_alloc64(sizeof(uint16_t) * (size_t)ctx * kv);
    }
    df->feat_w = df->ncap * D;
    df->feat = (float *)aligned_alloc64(sizeof(float) * (size_t)B * df->feat_w);
    df->captmp = (float *)aligned_alloc64(sizeof(float) * (size_t)B * D);
    size_t qmax = (size_t)df->feat_w;
    size_t cand[] = {(size_t)df->H, (size_t)df->nh * df->hd, (size_t)2 * df->I, (size_t)df->sel_rank};
    for (int i = 0; i < 4; i++) if (cand[i] > qmax) qmax = cand[i];
    df->qmax = qmax;
    df->qa = (int8_t *)aligned_alloc64((size_t)B * qmax);
    df->qad = (float *)aligned_alloc64(XD_ROW(B * qmax / QBLOCK) + 64);
    df->ctxproj = (float *)aligned_alloc64(sizeof(float) * 16 * df->H);
    df->x = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->xn = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->convx = (float *)aligned_alloc64(sizeof(float) * R * df->H);
    df->dyn = (float *)aligned_alloc64(sizeof(float) * R * 2 * df->conv_k * (df->H / (df->conv_group ? df->conv_group : 1)));
    df->q = (float *)aligned_alloc64(sizeof(float) * R * df->nh * df->hd);
    df->k = (float *)aligned_alloc64(sizeof(float) * R * kv);
    df->v = (float *)aligned_alloc64(sizeof(float) * R * kv);
    df->o = (float *)aligned_alloc64(sizeof(float) * R * df->nh * df->hd);
    df->gu = (float *)aligned_alloc64(sizeof(float) * R * 2 * df->I);
    df->hs = (float *)aligned_alloc64(sizeof(float) * R * df->I);
    df->logits = (float *)aligned_alloc64(sizeof(float) * (size_t)(R - 1) * V);
    df->hproj = (float *)aligned_alloc64(sizeof(float) * R * (df->sel_rank ? df->sel_rank : 1));
    df->cb_a = (float *)aligned_alloc64(sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    df->cb_b = (float *)aligned_alloc64(sizeof(float) * (df->sel_rank ? df->sel_rank : 1));
    int scw = ctx + R + 1;   /* the full-attention layer sees the whole context */
    df->scw = scw;
    df->scores = (float *)aligned_alloc64(sizeof(float) * (size_t)m->nthreads * scw);
    df->inv_freq = (float *)aligned_alloc64(sizeof(float) * (df->rot / 2 + 1));
    for (int i = 0; i < df->rot / 2; i++)
        df->inv_freq[i] = (float)(1.0 / pow((double)df->theta, (2.0 * i) / (double)df->rot));
    if (m->spec_cap < df->block - 1) m->spec_cap = df->block - 1;   /* undo snapshots for the whole block */
    df->present = df->on = 1;
    m->mtp.on = 0;   /* the DFlash draft replaces MTP drafting */
}
/* v2 grouped dynamic causal conv. prepare: y = conv(x) with base[0] + dynamic[0], and keeps
   dynamic[1] for finish (applied to the block output before the residual add). The conv sees
   only the noise block, zero-padded on the left, exactly as in the reference. */
static void df_conv_prepare(DFlash *df, const QMat *proj, const float *base, const float *x, float *y, float *dyn, int R) {
    int H = df->H, K = df->conv_k, groups = H / df->conv_group, dw = 2 * K * groups;
    if (proj->type != WT_F32) quant_rows(x, R, H, H, df->qa, df->qad);
    MMJob j = job(proj, R, x, H, df->qa, df->qad, dyn, dw);
    mm_run(&j, 1);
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
        sc[j] = dot_f32_f16(q, L->kc + (size_t)(lo + j) * kv + kvh * hd, hd) * scale;
    for (int j = 0; j <= t; j++)
        sc[nctx + j] = dot_f32(q, df->k + (size_t)j * kv + kvh * hd, hd) * scale;
    float mx = sc[0];
    for (int j = 1; j < n; j++) if (sc[j] > mx) mx = sc[j];
    float sum = 0;
    for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
    float inv = 1.0f / sum;
    float *o = df->o + (size_t)t * nh * hd + h * hd;
    memset(o, 0, sizeof(float) * hd);
    for (int j = 0; j < nctx; j++) axpy_f16(o, sc[j] * inv, L->vc + (size_t)(lo + j) * kv + kvh * hd, hd);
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
    mm_run(&j, 1);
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
            if (m->df_gpu) { gpu_df_run(m->gpu, m, df->pos, cs0, cT, 0, 0, 0, NULL, NULL); df->pos += cT; }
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
    if (m->df_gpu) {
        if (gpick) gpu_df_pick(m->gpu, drafts);
        gpu_df_run(m->gpu, m, df->pos, cs0, cT, df->pos + cT, R, p0, df->x, df->xn + H);
        df->pos += cT;
    } else {
        if (cT > 0) df_commit(m, cs0, cT);
        for (int l = 0; l < df->NL; l++) {
            DLayer *L = &df->L[l];
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->in_norm, H, df->eps, 0);
            const float *ain = df->xn;
            if (df->v2) { df_conv_prepare(df, &L->ac_proj, L->ac_base, df->xn, df->convx, df->dyn, R); ain = df->convx; }
            if (L->q.type != WT_F32) quant_rows(ain, R, H, H, df->qa, df->qad);
            MMJob j[3];
            j[0] = job(&L->q, R, ain, H, df->qa, df->qad, df->q, nh * hd);
            j[1] = job(&L->k, R, ain, H, df->qa, df->qad, df->k, nkv * hd);
            j[2] = job(&L->v, R, ain, H, df->qa, df->qad, df->v, nkv * hd);
            mm_run(j, 3);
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
            mm_run(&jo, 1);
            if (df->v2) {
                df_conv_finish(df, L->ac_base, df->xn, df->convx, df->dyn, R);
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->convx + (size_t)t * H, H);
            } else {
                for (int t = 0; t < R; t++) axpy_f32(df->x + (size_t)t * H, 1.0f, df->xn + (size_t)t * H, H);
            }
            for (int t = 0; t < R; t++) rmsnorm(df->xn + (size_t)t * H, df->x + (size_t)t * H, L->post_norm, H, df->eps, 0);
            const float *min = df->xn;
            if (df->v2) { df_conv_prepare(df, &L->mc_proj, L->mc_base, df->xn, df->convx, df->dyn, R); min = df->convx; }
            if (L->gate.type != WT_F32) quant_rows(min, R, H, H, df->qa, df->qad);
            MMJob jm[2];
            jm[0] = job(&L->gate, R, min, H, df->qa, df->qad, df->gu, 2 * df->I);
            jm[1] = job(&L->up, R, min, H, df->qa, df->qad, df->gu + df->I, 2 * df->I);
            mm_run(jm, 2);
            for (int t = 0; t < R; t++) {
                const float *g = df->gu + (size_t)t * 2 * df->I;
                float *h = df->hs + (size_t)t * df->I;
                for (int i = 0; i < df->I; i++) h[i] = siluf(g[i]) * g[df->I + i];
            }
            if (L->down.type != WT_F32) quant_rows(df->hs, R, df->I, df->I, df->qa, df->qad);
            MMJob jd = job(&L->down, R, df->hs, df->I, df->qa, df->qad, df->xn, H);
            mm_run(&jd, 1);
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
    if (!gpick) {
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
    return 0;
}
int model_spec_limit(const Model *m) {
    if (!m || m->B < 2 || m->verify_cap < 1) return 0;
    int n = m->B - 1;
    if (n > m->verify_cap) n = m->verify_cap;
    return n < SPEC_MAX ? n : SPEC_MAX;
}
int model_spec_prepare(Model *m, int current) {
    if (!m || m->spec_rows || m->pos < 1 ||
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
static void cvec_load(Model *m, const ModelOptions *opt) {
    int D = m->c[C_HIDDEN], NL = m->c[C_LAYERS];
    MappedFile f;
    if (map_file(opt->control_vector, &f)) { fprintf(stderr, "error: cannot open control vector %s\n", opt->control_vector); exit(1); }
    GgufRd r = {f.base, f.base + f.size, 0};
    if (f.size < 24 || memcmp(f.base, "GGUF", 4)) { fprintf(stderr, "error: %s is not a GGUF file\n", opt->control_vector); exit(1); }
    r.p += 4;
    uint32_t ver = (uint32_t)gg_u(&r, 4);
    uint64_t nt = gg_u(&r, 8), nkv = gg_u(&r, 8), align = 32;
    if (ver < 2) { fprintf(stderr, "error: %s: GGUF version %u is too old\n", opt->control_vector, ver); exit(1); }
    for (uint64_t i = 0; i < nkv && !r.bad; i++) {
        uint64_t kl; const uint8_t *k = gg_str(&r, &kl);
        uint32_t type = (uint32_t)gg_u(&r, 4);
        if (k && kl == 17 && !memcmp(k, "general.alignment", 17) && type == 4) align = gg_u(&r, 4);
        else gg_skip(&r, type);
    }
    typedef struct { int layer, k; uint64_t off; } TI;
    TI *ti = (TI *)calloc(nt ? nt : 1, sizeof(TI));
    int n = 0;
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        uint64_t nl; const uint8_t *name = gg_str(&r, &nl);
        uint32_t nd = (uint32_t)gg_u(&r, 4); uint64_t cnt = 1;
        for (uint32_t d = 0; d < nd && d < 4; d++) cnt *= gg_u(&r, 8);
        uint32_t type = (uint32_t)gg_u(&r, 4); uint64_t off = gg_u(&r, 8);
        char nm[64] = {0};
        if (!name || nl >= sizeof nm || nd > 4) { r.bad = 1; break; }
        memcpy(nm, name, nl);
        /* direction.N (llama.cpp), and vkllm's extra directions for the same layer: direction_K.N (K = 1..3) */
        int k = 0;
        const char *num;
        if (!strncmp(nm, "direction.", 10)) num = nm + 10;
        else if (!strncmp(nm, "direction_", 10) && nm[10] >= '1' && nm[10] < '0' + CVEC_MAXK && nm[11] == '.') { k = nm[10] - '0'; num = nm + 12; }
        else continue;
        int layer = atoi(num);
        if (type != 0 || cnt != (uint64_t)D) {
            fprintf(stderr, "error: %s: %s has %llu values (type %u); this model needs %d float32 values per layer "
                    "(the vector was made for another model)\n", opt->control_vector, nm, (unsigned long long)cnt, type, D);
            exit(1);
        }
        if (layer < 0 || layer >= NL) {
            fprintf(stderr, "error: %s: %s is for a layer this model does not have (it has %d; the vector was made for "
                    "another model)\n", opt->control_vector, nm, NL);
            exit(1);
        }
        ti[n].layer = layer; ti[n].k = k; ti[n].off = off; n++;
    }
    uint64_t data = ((uint64_t)(r.p - f.base) + align - 1) / align * align;
    if (r.bad) { fprintf(stderr, "error: %s: damaged GGUF file\n", opt->control_vector); exit(1); }
    m->cvec_buf = (float *)aligned_alloc64(sizeof(float) * (size_t)NL * CVEC_MAXK * D);
    float *raw = (float *)calloc((size_t)NL * CVEC_MAXK * D, sizeof(float));
    m->cvec_scale = opt->cvec_scale; m->cvec_mode = opt->cvec_mode; m->cvec_n = 0;
    int first = opt->cvec_first, last = opt->cvec_last;
    if (first == 0 && last == 0) last = NL - 1;
    for (int i = 0; i < n; i++) {
        if (data + ti[i].off + (uint64_t)D * 4 > f.size) { fprintf(stderr, "error: %s: file is cut short\n", opt->control_vector); exit(1); }
        memcpy(raw + ((size_t)ti[i].layer * CVEC_MAXK + ti[i].k) * D, f.base + data + ti[i].off, sizeof(float) * D);
    }
    double *q = (double *)malloc(sizeof(double) * D);
    for (int l = first < 0 ? 0 : first; l <= last && l < NL; l++) {
        int K = 0;
        float *dst = m->cvec_buf + (size_t)l * CVEC_MAXK * D;
        for (int k = 0; k < CVEC_MAXK; k++) {
            const float *src = raw + ((size_t)l * CVEC_MAXK + k) * D;
            double nn = 0;
            for (int j = 0; j < D; j++) { q[j] = src[j]; nn += q[j] * q[j]; }
            if (nn == 0) continue;
            if (m->cvec_mode == CVEC_PROJECT) {   /* orthonormal set (Gram-Schmidt), so the directions are removed together */
                double n0 = sqrt(nn);
                for (int e = 0; e < K; e++) {
                    double dot = 0;
                    for (int j = 0; j < D; j++) dot += q[j] * dst[(size_t)e * D + j];
                    for (int j = 0; j < D; j++) q[j] -= dot * dst[(size_t)e * D + j];
                }
                nn = 0;
                for (int j = 0; j < D; j++) nn += q[j] * q[j];
                if (sqrt(nn) < 1e-3 * n0) continue;   /* (nearly) the same as an earlier one */
                for (int j = 0; j < D; j++) q[j] /= sqrt(nn);
            }
            for (int j = 0; j < D; j++) dst[(size_t)K * D + j] = (float)q[j];
            K++;
        }
        if (!K) continue;
        m->layers[l].cvec = dst; m->layers[l].cvec_k = K;
        m->cvec_n++;
    }
    free(q); free(raw); free(ti);
    unmap_file(&f);
    if (!m->cvec_n) fprintf(stderr, "warning: the control vector has no directions for layers %d-%d\n", first, last);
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
static int forward_chunk(Model *m, const int *tokens, const float *embeds, const uint8_t *is_embed, int T,
                          float *logits, int flags, int has_following) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    m->slot0 = m->pos;
    for (int t = 0; t < T; t++) {
        m->hist[m->pos + t] = tokens[t];
        if (embeds && is_embed && is_embed[t]) memcpy(m->X + (size_t)t * D, embeds + (size_t)t * D, sizeof(float) * D);
        else {
            dequant_row(&m->embed, tokens[t], m->X + (size_t)t * D);
            if (m->embed_scale > 0) for (int i = 0; i < D; i++) m->X[(size_t)t * D + i] *= m->embed_scale;   /* Gemma 4: embeddings times sqrt(hidden) */
        }
        for (int s = 0; s < HC; s++) memcpy(m->H + (size_t)t * W + s * D, m->X + (size_t)t * D, sizeof(float) * D);
    }
    if (m->gple_dim) gple_prepare(m, tokens, T);
    /* the output head on the GPU: requested before the layers run, done in the same submit as the last one */
    int t0 = (flags & FWD_ALL_LOGITS) ? 0 : T - 1, ghead = logits && !(flags & FWD_HIDDEN) && m->head_gpu && T - t0 <= SPEC_MAX + 1;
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
    if (gpo) { MP_BEGIN; gpu_po_sync(m->gpu, m, 0, T); MP_END(MP_GPU_HOST); }  /* CPU rows -> GPU */
    int gpo_gate = !gpu_po(m->gpu) || gpo;   /* in prefill-only mode the GPU serves prefill-sized chunks only */
    MP_BEGIN;
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (l == m->gpu_first && m->gpu_last > m->gpu_first && gpo_gate) {
            /* the Engram injection (CPU) sits before layer PLE: split the GPU run there */
            int a = l, b = m->gpu_last, ple = m->c[C_PLE_LAYER];
            if (ple >= a && ple < b) {
                if (ple > a) { MP_BEGIN; gpu_run_layers(m->gpu, m, a, ple, T, (flags & FWD_SPEC) != 0); MP_END(MP_GPU_HOST); }
                ple_forward(m, T);
                a = ple;
            }
            { MP_BEGIN; gpu_run_layers(m->gpu, m, a, b, T, (flags & FWD_SPEC) != 0); MP_END(MP_GPU_HOST); }
            l = b - 1;
            continue;
        }
        if (l == m->c[C_PLE_LAYER]) ple_forward(m, T);
        m->cap_slot = m->df.on ? m->df.cap_attn[l] : -1;
        int rc = layer_forward(m, L, T, m->qssd);
        if (rc) { m->cap_slot = -1; MP_END(MP_LAYERS); return rc; }
        if (L->cvec) cvec_apply(m, L, T);
        if (m->hid_dump) hid_capture(m, l, T);
        if (m->df.on && m->df.cap_after[l] >= 0) df_capture(m, m->df.cap_after[l], T, m->H);
    }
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
    if (gpo) { MP_BEGIN; gpu_po_sync(m->gpu, m, 1, T); MP_END(MP_GPU_HOST); }  /* GPU chunk -> CPU caches */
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
        } else {
            if (need_hid && !P->hc) memcpy(m->X, hid + (size_t)t0 * D, sizeof(float) * (size_t)n * D);
            else final_mix(m, t0, n);
            if (flags & FWD_HIDDEN) memcpy(logits, m->X + (size_t)(n - 1) * D, sizeof(float) * D);
            else {
                MP_BEGIN; head_scores(m, m->X, n, logits, drafting ? m->head_capacity : m->head_c); MP_END(MP_TARGET_HEAD);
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
        else if (m->df_gpu) { gpu_df_run(m->gpu, m, m->df.pos, m->pos, T, 0, 0, 0, NULL, NULL); m->df.pos += T; }
        else df_commit(m, m->pos, T);
    }
    m->pos += T;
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

static int forward_mm_impl(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                           const int *pos3, float *logits, int flags, ModelStopFn stop, void *user) {
    if (m->ss && ss_runtime(m)->broken) return -5;
    if (n <= 0) return 0;
    if (m->spec_rows) return -3;   /* accept the outstanding verification (or abandon via reset/restore) */
    if (m->ci_active && (embeds || is_embed || pos3)) model_copy_index_end(m);
    /* Persisted history knows token IDs, not embedding provenance. A mixed
       append inside an active scope is untrusted even at equal token IDs. */
    if ((flags & FWD_SPEC) && (n > m->B || n - 1 > m->verify_cap)) return -3;
    if (m->ink && embeds) return -4;   /* no pictures */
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
    for (int i = 0; i < n;) {
        if (stop && stop(user)) goto cancelled;
        int T = n - i < m->B ? n - i : m->B;
        int last = i + T == n;
        float *lg = NULL;
        if (logits && (flags & FWD_ALL_LOGITS)) lg = logits + (size_t)i * m->c[C_VOCAB];
        else if (logits && last) lg = logits;
        model_profile_forward(m, flags, T, 0);
        if (m->ink) ink_forward(m, tokens + i, T, lg, flags);
        else {
            int rc = forward_chunk(m, tokens + i, embeds ? embeds + (size_t)i * m->c[C_HIDDEN] : NULL,
                                   is_embed ? is_embed + i : NULL, T, lg, flags, !last);
            if (rc) {
                /* Earlier layers and prompt batches already changed state. Reset
                   everything; old logit/hidden results must not be consumed. */
                model_reset(m);
                m->nlastx = m->picked = m->drew = 0;
                return rc;
            }
        }
        model_profile_forward(m, flags, T, 1);
        i += T;
    }
    if (stop && stop(user)) goto cancelled;
    return 0;
cancelled:
    model_reset(m);   /* includes full-input draft_note, pending rows and recurrent state */
    return MODEL_PREFILL_CANCELLED;
}
int model_forward_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                     const int *pos3, float *logits, int flags) {
    return forward_mm_impl(m, tokens, n, embeds, is_embed, pos3, logits, flags, NULL, NULL);
}
int model_prefill_mm(Model *m, const int *tokens, int n, const float *embeds, const uint8_t *is_embed,
                     const int *pos3, float *logits, ModelStopFn stop, void *user) {
    return forward_mm_impl(m, tokens, n, embeds, is_embed, pos3, logits, 0, stop, user);
}
int model_gpu_head(const Model *m) { return m->head_gpu; }
void model_pick_config(Model *m, int K, float pen, const int *ban, int nban) {
    m->pick_K = K < 1 ? 1 : K > PICK_MAX ? PICK_MAX : K;
    m->pick_pen = pen;
    m->pick_nban = nban < 0 ? 0 : nban > 4 ? 4 : nban;
    for (int i = 0; i < 4; i++) m->pick_ban[i] = i < m->pick_nban ? ban[i] : -1;
}
void model_pick_seen(Model *m, int id) { if (m->head_gpu) gpu_head_seen(m->gpu, id); }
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

void model_reset(Model *m) {
    model_copy_index_end(m);
    model_draft_words_end(m);
    if (m->ss) { ss_runtime(m)->broken = ss_runtime(m)->drafting = ss_runtime(m)->verifying = 0; m->ss_on = 0; }
    m->pos = 0; m->snap_n = m->spec_rows = 0;
    memset(m->draft_mark, 0, sizeof m->draft_mark);
    int CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        Layer *L = &m->layers[l];
        if (L->full || L->gpu) continue;
        memset(L->conv_ring, 0, sizeof(float) * conv_slots(m) * CD);
        memset(L->S, 0, sizeof(float) * m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV]);
    }
    if (m->ple.ring) memset(m->ple.ring, 0, sizeof(float) * m->ple.nslot * m->W);
    if (m->qsp > 0 || m->qssd) {   /* Task 4.6.1: the new conversation starts with empty pages */
        for (int l = 0; l < m->c[C_LAYERS]; l++) {
            Layer *L = &m->layers[l];
            if (L->qpb) { memset(L->pfill, 0, (size_t)m->qnbl); memset(L->res, 0, (size_t)m->qnbl); }
        }
        if (m->qssd) kv_file_reset(&m->kfile);
    }
    m->mtp.pos = 0; m->mtp.have_pend = 0;
    m->df.pos = 0; m->copy_last = m->copy_full = 0; m->copy_cap = m->copy_max;
    if (m->dseen) { memset(m->dseen, 0, (size_t)m->c[C_VOCAB] / 8 + 1); m->ndx = m->dn_tot = m->dn_new = 0; }
    if (m->ink) ink_reset(m);
    if (m->gpu) gpu_reset(m->gpu);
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
        logits_row[ids[i]] = m->softcap > 0 ? m->softcap * tanhf(r / m->softcap) : r;
    }
}

/* ------------------------------------------------------------------ saved state */
/* The file holds a header with the model's sizes, then every buffer that makes up the
   conversation so far. Writing and reading go through the same function. */
/* a file, or a growing / replayed memory block (snapshots) */
typedef struct { FILE *f; uint8_t *buf; size_t n, cap, rd; } SIO;
static int sio_rw(SIO *s, void *p, size_t nb, int wr) {
    if (!nb) return 0;
    if (s->f) return (wr ? fwrite(p, 1, nb, s->f) : fread(p, 1, nb, s->f)) == nb ? 0 : -1;
    if (wr) {
        if (nb > SIZE_MAX - s->n) return -1;
        size_t need = s->n + nb;
        if (need > s->cap) {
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
    int CD = 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
    size_t ssz = (size_t)m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV];
    IO(m->hist, sizeof(int) * pos);
    IO(m->rp, sizeof(int) * 3 * pos);
    IO(m->nrp, sizeof(int) * pos);
    Mtp *P = &m->mtp;
    int nl = m->c[C_LAYERS];
    for (int l = 0; l <= nl; l++) {
        Layer *L = l < nl ? &m->layers[l] : (P->on ? &P->L : NULL);
        if (!L) break;
        if (l < nl && L->gpu) { if (gpu_state_layer(m->gpu, m, l, wr, pos, sio_gpu, f)) return -1; continue; }
        if (L->full) {
            if (L->kv_src < 0) {
                IO(L->kc, (size_t)L->nkv * L->kv_row * pos);
                IO(L->vc, (size_t)L->nkv * L->kv_row * pos);
            }
            if (L->has_idx) {
                IO(L->idx_raw, sizeof(float) * idx_slots(m) * m->c[C_IDX_DIM]);
                IO(L->idx_comp, sizeof(float) * (size_t)(pos / m->c[C_IDX_RATIO] + 1) * m->c[C_IDX_DIM]);
            }
        } else {
            IO(L->conv_ring, sizeof(float) * (size_t)conv_slots(m) * CD);
            IO(L->S, sizeof(float) * ssz);
        }
    }
    if (m->ple.ring) IO(m->ple.ring, sizeof(float) * (size_t)m->ple.nslot * m->W);
    if (P->on) {
        IO(P->rp, sizeof(int) * 3 * (pos + 1));
        IO(P->pend, sizeof(float) * P->HW);
    }
    if (m->df.on && m->df_gpu) { if (gpu_df_state(m->gpu, m, wr, pos, sio_gpu, f)) return -1; }
    else if (m->df.on) {
        size_t kvd = (size_t)m->df.nkv * m->df.hd;
        for (int l = 0; l < m->df.NL; l++) {
            IO(m->df.L[l].kc, sizeof(uint16_t) * kvd * pos);
            IO(m->df.L[l].vc, sizeof(uint16_t) * kvd * pos);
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
    h->version = 2; h->layers = m->c[C_LAYERS]; h->vocab = m->c[C_VOCAB]; h->hidden = m->c[C_HIDDEN]; h->width = m->W;
    h->nv = m->c[C_LIN_NV]; h->dk = m->c[C_LIN_DK]; h->dv = m->c[C_LIN_DV]; h->nkv = m->c[C_KV_HEADS]; h->hd = m->c[C_HEAD_DIM];
    h->conv_k = m->c[C_CONV_K]; h->idx_dim = m->c[C_IDX_DIM]; h->idx_ratio = m->c[C_IDX_RATIO];
    h->ple_slots = m->ple.ring ? m->ple.nslot : 0; h->mtp = m->mtp.on; h->df_on = m->df.on; h->kvt = m->kvt; h->key = key;
    h->pos = m->pos; h->mtp_pos = m->mtp.pos; h->have_pend = m->mtp.have_pend;
    h->ndx = m->dseen ? m->ndx : 0; h->dn_tot = m->dn_tot; h->dn_new = m->dn_new;
    h->df_pos = m->df.pos;
}
int model_state_save(const Model *m, const char *path, uint64_t key) {
    if (m->spec_rows || (m->ss && ss_runtime(m)->broken)) return -1;
    if ((m->gpu_last > m->gpu_first && !model_gpu_prefill_only(m)) || m->snap_n || m->qssd) return -1;   /* kv_ssd: not all pages live in RAM (Task 4.6.1) */
    StateHdr h; state_hdr(m, &h, key);
    FILE *f = fopen_utf8(path, "wb");
    if (!f) return -1;
    SIO io = {f};
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || state_io((Model *)m, &io, 1, &h);
    bad |= fclose(f) != 0;
    if (bad) remove(path);
    return bad ? -1 : 0;
}
int model_state_load(Model *m, const char *path, uint64_t key) {
    if ((m->gpu_last > m->gpu_first && !model_gpu_prefill_only(m)) || m->qssd) return -1;   /* kv_ssd: not all pages live in RAM (Task 4.6.1) */
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    StateHdr h, want;
    state_hdr(m, &want, key);
    int ok = fread(&h, sizeof h, 1, f) == 1;
    /* the same model and settings: everything but the counters must match */
    ok = ok && !memcmp(&h, &want, offsetof(StateHdr, pos)) && h.pos > 0 && h.pos < m->ctx && h.ndx >= 0 && h.ndx <= DX_MAX;
    if (ok) {
        model_reset(m);
        SIO io = {f};
        ok = !state_io(m, &io, 0, &h);
        if (ok) {
            m->pos = h.pos; m->snap_n = 0;
            m->mtp.pos = h.mtp_pos; m->mtp.have_pend = h.have_pend;
            m->df.pos = h.df_pos;
            if (m->dseen) { m->ndx = h.ndx; m->dn_tot = h.dn_tot; m->dn_new = h.dn_new; }
        } else model_reset(m);
    }
    fclose(f);
    return ok ? 0 : -1;
}

/* ---- snapshots in memory (the server's prefix cache) */
struct ModelSnap { StateHdr h; SIO s; };
ModelSnap *model_snap_take(Model *m) {
    if (!m || m->spec_rows || (m->ss && ss_runtime(m)->broken)) return NULL;
    if (m->ink || m->snap_n || m->qssd) return NULL;   /* gpu_prefill_only: the CPU state is authoritative, so snapshots work; kv_ssd pages cannot be captured whole (Task 4.6.1) */
    ModelSnap *p = (ModelSnap *)calloc(1, sizeof *p);
    if (!p) return NULL;
    state_hdr(m, &p->h, 0);
    MP_BEGIN;
    int rc = state_io(m, &p->s, 1, &p->h);
    if (profile) profile->snap_written += p->s.n;
    MP_END(MP_SNAP_TAKE);
    if (rc) { free(p->s.buf); free(p); return NULL; }
    return p;
}
int model_snap_restore(Model *m, const ModelSnap *p) {
    if (!m || !p) return -1;
    StateHdr want;
    state_hdr(m, &want, 0);
    if (m->ink || memcmp(&p->h, &want, offsetof(StateHdr, pos)) || p->h.pos <= 0 || p->h.pos >= m->ctx) return -1;
    model_reset(m);
    SIO io = p->s; io.rd = 0;
    MP_BEGIN;
    int rc = state_io(m, &io, 0, &p->h);
    if (profile) profile->snap_read += io.rd;
    MP_END(MP_SNAP_RESTORE);
    if (rc) { model_reset(m); return -1; }
    const StateHdr *h = &p->h;
    m->pos = h->pos; m->snap_n = 0;
    m->mtp.pos = h->mtp_pos; m->mtp.have_pend = h->have_pend;
    m->df.pos = h->df_pos;
    if (m->dseen) { m->ndx = h->ndx; m->dn_tot = h->dn_tot; m->dn_new = h->dn_new; }
    if (m->gpu) gpu_state_done(m->gpu);
    return 0;
}
int model_snap_pos(const ModelSnap *p) { return p->h.pos; }
size_t model_snap_bytes(const ModelSnap *p) { return p->s.n; }
void model_snap_free(ModelSnap *p) { if (p) { free(p->s.buf); free(p); } }
int model_truncatable(const Model *m) {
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
    m->pos = pos; m->snap_n = 0;
    if (m->gpu && gpu_po(m->gpu)) gpu_po_set(m->gpu, 1);   /* invalidate GPU watermark so next prefill re-syncs from CPU */
    return 0;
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
static void load_hc(Model *m, HyperConn *hc, const char *prefix, int with_inj) {
    char n[160];
    snprintf(n, sizeof n, "%s.hc_norm.weight", prefix); hc->norm = get_f32(m, n);
    snprintf(n, sizeof n, "%s.input_mix_weight_down.weight", prefix); hc->down = get_mat(m, n, 1);
    snprintf(n, sizeof n, "%s.input_mix_weight_up.weight", prefix); hc->up = get_mat(m, n, 1);
    if (with_inj) { snprintf(n, sizeof n, "%s.block_inject_weight.weight", prefix); hc->inj = get_mat(m, n, 1); }
}
static void load_layer(Model *m, Layer *L, const char *pre, int full) {
    char n[200];
    L->full = full != 0; L->window = full == 2 ? m->c[C_WINDOW] : 0;
    L->idx = -1; L->kv_src = -1; L->hd = m->c[C_HEAD_DIM]; L->nkv = m->c[C_KV_HEADS]; L->rot = m->c[C_ROT_DIM];
#define M(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_mat(m, n, 1)
#define F(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_f32(m, n)
#define FO(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = find_tensor(m, n) ? get_f32(m, n) : NULL   /* optional */
    if (m->HCn > 1) {
        snprintf(n, sizeof n, "%sattn_hyper_connection", pre); load_hc(m, &L->attn_hc, n, 1);
        snprintf(n, sizeof n, "%smlp_hyper_connection", pre); load_hc(m, &L->mlp_hc, n, 1);
    } else {
        F(in_norm, "input_layernorm.weight"); F(post_norm, "post_attention_layernorm.weight");
    }
    if (full) {
        M(q, "self_attn.q_proj.weight"); M(o, "self_attn.o_proj.weight");
        if (m->gemma) { snprintf(n, sizeof n, "%sself_attn.k_proj.weight", pre); L->k = get_mat(m, n, 0); snprintf(n, sizeof n, "%sself_attn.v_proj.weight", pre); L->v = get_mat(m, n, 0); }   /* none in layers that share KV; no v_proj with keys = values */
        else { M(k, "self_attn.k_proj.weight"); M(v, "self_attn.v_proj.weight"); }
        FO(q_b, "self_attn.q_proj.bias"); FO(k_b, "self_attn.k_proj.bias"); FO(v_b, "self_attn.v_proj.bias"); FO(o_b, "self_attn.o_proj.bias");
        snprintf(n, sizeof n, "%sself_attn.q_norm.weight", pre);
        if (find_tensor(m, n)) { F(q_norm, "self_attn.q_norm.weight"); FO(k_norm, "self_attn.k_norm.weight"); }   /* MiniCPM5 has none; Gemma 4's sharing layers have no k_norm */
        snprintf(n, sizeof n, "%sself_attn.indexer.index_qk_proj.weight", pre);
        L->has_idx = m->c[C_IDX_HEADS] > 0 && find_tensor(m, n) != NULL;
        if (L->has_idx) {
            M(idx_qk, "self_attn.indexer.index_qk_proj.weight");
            F(idx_qn, "self_attn.indexer.q_layernorm.weight"); F(idx_kn, "self_attn.indexer.k_layernorm.weight");
        }
    } else {
        M(qkv, "linear_attn.in_proj_qkv.weight"); M(z, "linear_attn.in_proj_z.weight");
        M(b, "linear_attn.in_proj_b.weight"); M(a, "linear_attn.in_proj_a.weight");
        M(out, "linear_attn.out_proj.weight");
        F(conv_w, "linear_attn.conv1d.weight"); F(A_log, "linear_attn.A_log");
        F(dt_bias, "linear_attn.dt_bias"); F(gnorm, "linear_attn.norm.weight");
    }
    snprintf(n, sizeof n, "%smlp.gate.weight", pre);
    L->moe = m->c[C_EXPERTS] > 0 && find_tensor(m, n) != NULL;   /* MiniCPM5: the first layer is dense */
    if (L->moe) {
        M(router, "mlp.gate.weight");
        snprintf(n, sizeof n, "%smlp.shared_expert_gate.weight", pre); L->shared_gate = get_mat(m, n, 0);
        snprintf(n, sizeof n, "%smlp.gate.e_score_correction_bias", pre);
        L->router_bias = find_tensor(m, n) ? get_f32(m, n) : NULL;
        M(sh_gate, "mlp.shared_expert.gate_proj.weight"); M(sh_up, "mlp.shared_expert.up_proj.weight");
        M(sh_down, "mlp.shared_expert.down_proj.weight");
        M(ex_gate_up, "mlp.experts.gate_up_proj"); M(ex_down, "mlp.experts.down_proj");
    } else {
        M(mlp_gate, "mlp.gate_proj.weight"); M(mlp_up, "mlp.up_proj.weight"); M(mlp_down, "mlp.down_proj.weight");
        FO(gate_b, "mlp.gate_proj.bias"); FO(up_b, "mlp.up_proj.bias"); FO(down_b, "mlp.down_proj.bias");
        L->inter = (int)L->mlp_gate.rows;
    }
    if (m->gemma) {
        FO(pa_norm, "post_attn_out_norm.weight"); FO(pf_norm, "post_ffn_out_norm.weight");
        snprintf(n, sizeof n, "%slayer_scalar", pre);
        L->scalar = find_tensor(m, n) ? get_f32(m, n)[0] : 0.0f;
        if (m->c[C_G_PLE]) { M(ple_gate, "per_layer_input_gate.weight"); M(ple_proj, "per_layer_projection.weight"); F(ple_norm, "post_per_layer_input_norm.weight"); }
    }
#define C(field, nm) snprintf(n, sizeof n, "%s%s", pre, nm); L->field = get_mat(m, n, 0)
    C(c_in, "cols.attn_in"); C(c_out, "cols.attn_out"); C(c_gu, "cols.gate_up"); C(c_down, "cols.down");
#undef C
#undef M
#undef F
#undef FO
}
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
    return t && t->ndim==2 && !(t->shape[1]%4) &&
        (t->type==WT_F32 || t->type==WT_Q8 || t->type==WT_Q4 ||
         t->type==WT_IQ4NL || t->type==WT_Q3 || t->type==WT_Q2A);
}
static int mem_head_matrix(uint64_t *dst,const VkllmTensor *t,uint64_t rows) {
    uint64_t cols=t->shape[1], blocks=cols/QBLOCK, n=0;
    if (t->type==WT_F32) {
        MADD(n,rows,cols,4); MADD(*dst,mem_align(n,256),1,1);
    } else if (t->type==WT_Q3 || t->type==WT_Q2A) {
        MADD(n,rows,blocks/8,t->type==WT_Q3?96:64); MADD(*dst,mem_align(n,256),1,1);
        n=0; MADD(n,rows,4+blocks,1); MADD(*dst,mem_align(n,256),1,1);
        n=0; MADD(n,rows,blocks,1); MADD(*dst,mem_align(n,256),1,1);
    } else {
        MADD(n,rows,t->type==WT_Q8?cols:cols/2,1); MADD(*dst,mem_align(n,256),1,1);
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
                   mem_align(n*(2*PICK_MAX+1)*4,256),mem_align((32+4*n)*4,256)};
    MADD(*device,mem_align(W*4,256),1,1);
    for (size_t j=0;j<sizeof sz/sizeof *sz;++j) MADD(*device,sz[j],1,1);
    MADD(*io,mem_align(n*D*4,256),1,1);
    for (size_t j=0;j<sizeof sz/sizeof *sz;++j) if (j!=1) MADD(*io,sz[j],1,1);
    return 0;
}
int model_memory_estimate(const ModelMeta *meta, const ModelOptions *o,
                          int threads, int gpu_layers, int slots, int prefix,
                          int vision, ModelMemory *m) {
    const VkllmHeader *h = model_meta_header(meta);
    const ModelFileInfo *info = model_meta_info(meta);
    if (!h || !info || !o || !m || o->ctx_len < 1 || o->ctx_len >= INT_MAX/3 ||
        o->batch < 0 || o->batch >= INT_MAX - 1 || threads < 1 || threads > 256 ||
        slots < 1 || slots > 16 || o->kv_type < -1 || o->kv_type > 2) return -1;
    memset(m, 0, sizeof *m);
    const int32_t *c = h->cfg;
    const int nl = c[C_LAYERS];
    if (gpu_layers < 0 || gpu_layers > nl) return -1;
    const int ink = c[C_FAMILY] == FAMILY_INKLING2;
    int gemma = c[C_FAMILY] == FAMILY_LLAMA && (c[C_G_FLAGS] & 2);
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
    uint64_t kvh[MAX_LAYERS], head[MAX_LAYERS], idx[MAX_LAYERS], DI = c[C_INTER];
    for (int l = 0; l < nl; ++l) {
        head[l] = c[C_HEAD_DIM]; kvh[l] = c[C_KV_HEADS];
        const VkllmTensor *t = mem_layer(meta,l,"mlp.gate_proj.weight");
        if (t && t->ndim == 2) DI = mem_max(DI,t->shape[0]);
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
    if (!m->kv_attention || o->gpu_prefill_only) {
        m->kv_format=KV_F16; m->kv_auto_bound=0;
    }
    uint64_t B = (uint64_t)(o->batch > SPEC_MAX + 1 ? o->batch : SPEC_MAX + 1);
    if (dk>512 || dv>512 || (gpu_layers && hd>512)) return -1;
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
        CD > INT_MAX || VD > INT_MAX || (K + 1) * D > INT_MAX ||
        (K + 1) * IM > INT_MAX / 2 || DI > INT_MAX / 2 || B * (K+1) > INT_MAX ||
        B * E > INT_MAX || B * mem_max(CD, mem_max(R, mem_max(PD, W))) > INT_MAX ||
        B > INT_MAX/2 || (nv && B>INT_MAX/nv/2) ||
        B * nkv > INT_MAX / hd || B * nh > INT_MAX / hd / 2 ||
        (ih+1) * (id ? id : 1) > (uint64_t)INT_MAX / B) return -1;
    uint64_t qmax = mem_max(2*W,mem_max((K+1)*D,mem_max(PD,mem_max(VD,
                    mem_max(nh*hd,mem_max(CD,mem_max((K+1)*IM,DI)))))));
    uint64_t wide = 2 * mem_max(DI,(K+1)*IM), qa = 0;
    MADD(qa,B,qmax,1);
    m->scratch = sizeof(Model);
    MADD(m->scratch,V,sizeof(void *)+sizeof(uint16_t)+1,1);
    MADD(m->scratch,mem_pow2(2*V),sizeof(int32_t),1);
    /* tokenizer header does not expose n_merges; bound from the validated
       complete tokenizer extent, no tokenizer/weights touched. */
    if (h->tok_size > UINT64_MAX - 8) return -1;
    MADD(m->scratch,mem_pow2((h->tok_size/8)*2+2),16,1);
    MADD(m->scratch,V,sizeof(int16_t),1); /* optional SentencePiece table */
    m->temporary = 1u << 16;
    MADD(m->scratch,B,3*W+R+2*D+2*HC,4);
    MADD(m->scratch,mem_max(W,4096),16,1);
    MADD(m->scratch,qa,2,1);
    MADD(m->scratch,XD_ROW(qa/QBLOCK)+64,8,1);
    MADD(m->scratch,B,CD+2*VD+2*nv+4*nh*hd+2*nkv*hd,4);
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
    const VkllmTensor *cs = model_meta_find(meta,"chat.default_system");
    if (cs && cs->nbytes >= 8 && cs->nbytes < (1u<<20)) MADD(m->scratch,cs->nbytes/8+1,1,1);
    uint64_t snap = 0, spec = o->spec_max > 0 ? (uint64_t)o->spec_max : 4, S = 0, conv = 0, upload_old = 0;
    if (spec > SPEC_MAX) spec = SPEC_MAX;
    if (df) spec = SPEC_MAX; /* block depth and copy-ahead may exceed the CLI proposal depth */
    MADD(S,nv,dk,dv*4);
    MADD(conv,((c[C_CONV_K]>1?(uint64_t)c[C_CONV_K]-1:1)+RING_EXTRA),CD,4);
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
                if (cpu) MADD(m->kv,ctx,heads,2*row);
                if (dev) {
                    uint64_t full_buf = mem_align(ctx*heads*row,256);
                    uint64_t initial = o->kv_initial > 0 && o->kv_initial < o->ctx_len ? (uint64_t)o->kv_initial : ctx;
                    MADD(m->device,full_buf,2,1);
                    MADD(m->device_kv_initial,mem_align(initial*heads*row,256),2,1);
                    if (initial < ctx) upload_old = mem_max(upload_old,2*full_buf);
                }
                MADD(snap,ctx,heads,2*row); /* host snapshot owns a copy even for GPU layers */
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
                if (qsp) MADD(m->kv,heads,pages,8*dim);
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
        MADD(m->scratch,V+D,4,1);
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
    /* Screening tables plus the per-row candidate workspace. */
    const VkllmTensor *head_t = model_meta_find(meta,"lm_head.weight");
    if (!head_t) head_t = model_meta_find(meta,"embed_tokens.weight");
    if (!head_t) return -1;
    if (o->fast_scores && (V >= 32768 || o->fast_scores == 2) && head_t->shape[0] >= V &&
        (head_t->type == WT_Q8 || head_t->type == WT_Q4 || head_t->type == WT_Q3 ||
         head_t->type == WT_IQ4NL || head_t->type == WT_KF4)) {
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
        if (!m->kernel_repack || t->ndim != 2 ||
            (t->type != WT_Q8 && t->type != WT_Q4 && t->type != WT_KF4) ||
            t->shape[1] < 256 || t->shape[1] % 256 || t->shape[0] < 4) continue;
        if ((l >= 0 && (l >= cpu_last || l >= nl)) || (l == -1 && !mtp)) continue;
        if (l >= -1) {
            if (!mem_repack_match(tail) ||
                (gemma && l >= first_share && (!strcmp(tail,"self_attn.k_proj.weight") ||
                                               !strcmp(tail,"self_attn.v_proj.weight")))) continue;
        } else if (!(HC > 1 && (!strcmp(tail,"hyper_connection_mixer.input_mix_weight_down.weight") ||
                  !strcmp(tail,"hyper_connection_mixer.input_mix_weight_up.weight"))) &&
                  !(gemma && !strcmp(tail,"per_layer_model_projection.weight"))) continue;
        size_t j = (size_t)((t->offset>>6) ^ t->shape[1] ^ t->type) & 8191;
        unsigned steps=0;
        while (packed[j] && (packed[j]->offset != t->offset || packed[j]->type != t->type ||
                             packed[j]->shape[1] != t->shape[1])) {
            if (++steps>=8192) return -1;
            j=(j+1)&8191;
        }
        if (packed[j]) continue;
        packed[j] = t;
        uint64_t bytes=0;
        MADD(bytes,t->shape[0]&~UINT64_C(3),qmat_row_bytes(t->type,(int)t->shape[1]),1);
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
    if (extent < sizeof h || h.dir_offset < sizeof h || h.dir_offset > extent ||
        !h.n_tensors || h.n_tensors > INT_MAX ||
        h.n_tensors > (extent-h.dir_offset)/sizeof(VkllmTensor)) return -1;
    const int32_t *c=h.cfg;
    if (c[0] != th->cfg[C_HIDDEN] || c[23] != th->cfg[C_VOCAB] || c[7] < 0 || c[7]>=c[23] ||
        c[1]<1 || c[1]>DF_MAX_LAYERS || c[2]<1 || c[3]<1 || c[2]%c[3] ||
        c[4]<1 || c[4]%2 || c[4]>512 || c[5]<1 || c[5]>INT_MAX/2 ||
        c[6]<2 || c[6]>SPEC_MAX+1 || c[8]<1 || c[8]>DF_MAX_CAP ||
        c[17]<0 || c[19]<0 || c[20]<0 || c[25]<0 || (c[25] && (c[25]>c[4] || c[25]%2)) ||
        (c[22] && (c[17]<1 || c[18]<1 || c[18]>64 || c[19]<1 || !c[20] || c[0]%c[20]))) return -1;
    for (int i=0;i<c[8];++i) if (c[9+i]<0 || c[9+i]>=th->cfg[C_LAYERS]) return -1;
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
    /* Charge the float-scale shape even if the current allocator's requested
       byte count on this buffer is smaller. */
    MADD(bytes,XD_ROW((size_t)qa/QBLOCK)+64,4,1);
    MADD(bytes,16,H,4); MADD(bytes,R,3*H+2ull*c[2]*c[4]+2*kv+3ull*c[5]+mem_max(c[17],1),4);
    MADD(bytes,R,2*conv,4);
    MADD(bytes,R-1,V,4); MADD(bytes,mem_max(c[17],1),8,1);
    MADD(bytes,threads,ctx+R+1,4); MADD(bytes,(c[25]?c[25]:c[4])/2+1,4,1);
    m->draft_mapped=extent; m->draft=bytes;
    MADD(m->host_peak,bytes,1,1);
    /* DFlash state can be serialized into each live retained prefix copy. */
    if (m->snapshots) {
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
#define AF(n) (float *)aligned_alloc64(sizeof(float) * (size_t)(n))
static void alloc_layer_state(Model *m, Layer *L, int spec) {
    int ctx = m->ctx, nkv = L->nkv;
    L->kv_row = kv_row_bytes(m->kvt, L->hd);
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO];
    if (L->gpu) return;   /* lives in GPU memory */
    if (L->full && L->kv_src >= 0) {   /* Gemma 4: the cache of an earlier layer */
        L->kc = m->layers[L->kv_src].kc; L->vc = m->layers[L->kv_src].vc;
    } else if (L->full) {
        L->kc = (uint8_t *)aligned_alloc64((size_t)ctx * nkv * L->kv_row);
        L->vc = (uint8_t *)aligned_alloc64((size_t)ctx * nkv * L->kv_row);
        if (L->has_idx) {
            L->idx_raw = AF((size_t)idx_slots(m) * id);
            L->idx_comp = AF((size_t)(ctx / ratio + 1) * id);
        }
        {   /* Task 4.6.1: page envelopes and paging bookkeeping (main layers only: the MTP
               layer keeps its dense cache in RAM) */
            int lr = (int)(L - m->layers);
            if (lr >= 0 && lr < m->c[C_LAYERS] && (m->qsp > 0 || m->qssd)) {
                L->qpb = 2 * KV_PAGE_TOKENS * nkv * L->kv_row;
                L->pfill = (uint8_t *)calloc(1, (size_t)m->qnbl);
                L->res = (uint8_t *)calloc(1, (size_t)m->qnbl);
                if (m->qsp > 0) {
                    L->kmin = AF((size_t)nkv * m->qnbl * L->hd);
                    L->kmax = AF((size_t)nkv * m->qnbl * L->hd);
                }
            }
        }
    } else {
        L->conv_ring = AF((size_t)conv_slots(m) * CD);
        L->S = AF((size_t)nv * dk * dv);
        if (spec) L->S_snap = AF((size_t)m->spec_cap * nv * dk * dv);
    }
}

/* The key/value cache format. Auto: the most precise one whose cache stays under 30% of the GPU memory the planner may use (25% of the
   free RAM without a GPU), so a long context does not push the dense weights and the hot-expert cache out of VRAM. gpu: the opened GPU or NULL. */
static void kv_pick(Model *m, const ModelOptions *opt, const Gpu *gpu) {
    int nfull = 0, hd = m->c[C_HEAD_DIM], bad = 0;
    double elems[3] = {0, 0, 0};   /* bytes of the cache at full context for f16 / q8 / q4 */
    for (int l = 0; l < m->c[C_LAYERS]; l++) {
        const Layer *L = &m->layers[l];
        if (!L->full) continue;
        nfull++;
        if (L->hd % 64) bad = 1;
        if (L->kv_src >= 0) continue;   /* shares the cache of an earlier layer */
        for (int t = 0; t < 3; t++) elems[t] += 2.0 * L->nkv * (double)m->ctx * kv_row_bytes(t, L->hd);
    }
    m->kvt = KV_F16; m->kv_auto = 0;
    if (m->ink || !nfull || bad) {
        m->kv_row = kv_row_bytes(KV_F16, hd);
        for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(KV_F16, m->layers[l].hd);
        m->kv_gb = m->ink ? 0 : elems[0] / 1e9; m->kv_f16_gb = m->kv_gb;
        if (opt->kv_type > 0) fprintf(stderr, "note: kv_type %s is not available for this model (%s); using f16\n", opt->kv_type == 1 ? "q8" : "q4",
                                      m->ink ? "Inkling-2" : bad ? "head size not a multiple of 64" : "no attention layers");
        return;
    }
    double gb[3];
    for (int t = 0; t < 3; t++) gb[t] = elems[t] / 1e9;
    if (opt->kv_type >= 0) m->kvt = opt->kv_type > 2 ? 2 : opt->kv_type;
    else {
        uint64_t usable = gpu ? gpu_usable_bytes(gpu) : 0;
        double limit = usable ? 0.30 * (double)usable : 0.25 * (double)(sys_ram_avail() ? sys_ram_avail() : sys_ram_total() / 2);
        m->kv_auto = 1;
        m->kvt = limit <= 0 || gb[0] * 1e9 <= limit ? KV_F16 : gb[1] * 1e9 <= limit ? KV_Q8 : KV_Q4;
    }
    m->kv_row = kv_row_bytes(m->kvt, hd); m->kv_gb = gb[m->kvt]; m->kv_f16_gb = gb[0];
    for (int l = 0; l < m->c[C_LAYERS]; l++) m->layers[l].kv_row = kv_row_bytes(m->kvt, m->layers[l].hd);
}

Model *model_load(const char *path, const ModelOptions *opt) {
    return model_load_admitted(path, opt, NULL, 0, 0); /* manual compatibility */
}
Model *model_load_admitted(const char *path, const ModelOptions *opt, ModelGpuAdmission *gate,
                           int require_target, int require_draft) {
    Model *m = (Model *)calloc(1, sizeof(Model));
    if (!m) { fprintf(stderr, "error: cannot allocate model\n"); return NULL; }
    if (map_file(path, &m->mf)) { fprintf(stderr, "error: cannot open model file '%s'\n", path); free(m); return NULL; }
    const VkllmHeader *hdr = (const VkllmHeader *)m->mf.base;
    if (m->mf.size < sizeof(VkllmHeader) || (memcmp(hdr->magic, VKLLM_MAGIC, 8) != 0 && memcmp(hdr->magic, Q4PC_MAGIC, 8) != 0) || hdr->version < 1 || hdr->version > VKLLM_VERSION) {
        fprintf(stderr, "error: '%s' is not a vkllm model file (run tools/convert.py first)\n", path); exit(1);
    }
    memcpy(m->c, hdr->cfg, sizeof(int) * C_COUNT);
    /* Preflight before loading the tokenizer, layers or any other owned buffers. */
    const int is_ink = m->c[C_FAMILY] == FAMILY_INKLING2;
    m->B = opt->batch > 0 ? opt->batch : 1;
    if (m->B < SPEC_MAX + 1) m->B = SPEC_MAX + 1;
    if (is_ink && opt->gpu_layers != 0 && m->B < 512) m->B = 512;   /* Inkling-2 on the GPU: the experts of a chunk run on the CPU in one pass per expert, so bigger chunks are faster (128: 43 tok/s, 512: 54, 1024: 62) */
    if (!is_ink && m->c[C_EXPERTS] > 0 && opt->gpu_layers != 0 && opt->moe_prefill_gpu && m->B < 512) m->B = 512;   /* grouped expert prefill: more rows per expert per chunk */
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
    m->eps = hdr->rms_eps; m->theta = hdr->rope_theta;
    m->gemma = m->c[C_FAMILY] == FAMILY_LLAMA && (m->c[C_G_FLAGS] & 2) != 0;   /* Gemma 4 (text) */
    m->dir = (const VkllmTensor *)(m->mf.base + hdr->dir_offset); m->ndir = (int)hdr->n_tensors;
    if (tok_load(&m->tok, m->mf.base + hdr->tok_offset, hdr->tok_size)) { fprintf(stderr, "error: bad tokenizer\n"); exit(1); }

    m->HCn = m->c[C_HC] > 1 ? m->c[C_HC] : 1;
    int D = m->c[C_HIDDEN], HC = m->HCn, NL = m->c[C_LAYERS];
    m->W = HC * D;
    int W = m->W;
    if (NL > MAX_LAYERS) { fprintf(stderr, "error: too many layers\n"); exit(1); }
    m->embed = get_mat(m, "embed_tokens.weight", 1);
    m->lm_head = get_mat(m, "lm_head.weight", 0);
    if (!m->lm_head.data) m->lm_head = m->embed;   /* tied embeddings (small models) */
    if (HC > 1) load_hc(m, &m->final_hc, "hyper_connection_mixer", 0);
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
    if (m->c[C_FAMILY] == FAMILY_INKLING2) { ink_load(m); ink_passes_set(m, opt->ink_passes); }
    else
    for (int l = 0; l < NL; l++) {
        snprintf(n, sizeof n, "layers.%d.", l);
        load_layer(m, &m->layers[l], n, hdr->layer_types[l]);
        m->layers[l].idx = l;
    }
    m->qgate = 1; m->attn_mul = 1.0f;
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
    }
    for (int l = 0; l < NL && !m->ink; l++) {
        const Layer *L = &m->layers[l];
        if (L->full && L->hd > m->hdm) m->hdm = L->hd;
        if (L->full && L->nkv > m->nkvm) m->nkvm = L->nkv;
        if (!L->moe && L->inter > m->imax) m->imax = L->inter;
    }
    if (!m->ink && !m->gemma)   /* is there an output gate in q_proj? (Qwen3.5 / Qwen4 / MiniCPM5-MoE yes; Llama no) */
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
        P->table_file_off = (uint64_t)(P->table.data - m->mf.base);
        P->n_heads = (m->c[C_NGRAM] - 1) * m->c[C_HEADS_PER_NGRAM];
        P->head_dim = m->c[C_PLE_DIM] / P->n_heads;
        if (P->n_heads > 64 || m->c[C_NGRAM] > 8 || P->table.cols != P->head_dim) { fprintf(stderr, "error: bad n-gram config\n"); exit(1); }
        QMat t;
        snprintf(n, sizeof n, "layers.%d.ple.layer_multipliers", pl); t = get_mat(m, n, 1);
        memcpy(P->mult, t.data, sizeof(int64_t) * m->c[C_NGRAM]);
        snprintf(n, sizeof n, "layers.%d.ple.head_vocab_sizes", pl); t = get_mat(m, n, 1);
        memcpy(P->head_size, t.data, sizeof(int64_t) * P->n_heads);
        snprintf(n, sizeof n, "layers.%d.ple.head_offsets", pl); t = get_mat(m, n, 1);
        memcpy(P->head_off, t.data, sizeof(int64_t) * P->n_heads);
        P->nslot = (m->c[C_PLE_CONV_K] - 1) * m->c[C_NGRAM] + RING_EXTRA;
        P->ring = AF((size_t)P->nslot * W);
        m->engram_direct = opt->engram_direct;
        if (raw_open(&m->raw, path, opt->engram_direct)) m->engram_direct = 0;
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
            load_hc(m, &P->mixer, "mtp.hyper_connection_mixer", 0);
        } else {
            P->fc = get_mat(m, "mtp.fc.weight", 1);
            P->norm = get_f32(m, "mtp.norm.weight");
        }
        load_layer(m, &P->L, "mtp.layers.0.", 1);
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
    if (m->ink) {
        if (m->qsp > 0 || (opt->kv_ssd && opt->kv_ssd[0]))
            fprintf(stderr, "note: kv_sparse_pages / kv_ssd are not available for Inkling-2; ignored\n");
        m->qsp = 0;
    } else if (opt->kv_ssd && opt->kv_ssd[0]) {
        m->qssd = 1;
        m->qpath = (char *)malloc(strlen(opt->kv_ssd) + 1);
        if (m->qpath) strcpy(m->qpath, opt->kv_ssd); else { m->qssd = 0; fprintf(stderr, "note: kv_ssd could not be kept in memory; ignored\n"); }
    }
    m->Bcap = m->B + 1;
    int B = m->Bcap, ctx = m->ctx;
    int nh = m->c[C_HEADS], nkv = m->nkvm, hd = m->hdm;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv, E = m->c[C_EXPERTS] > 0 ? m->c[C_EXPERTS] : 1, K = m->c[C_TOPK];
    int MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER], IM = MI > SI ? MI : SI, DI = m->imax;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO] > 0 ? m->c[C_IDX_RATIO] : 1, budget = m->c[C_IDX_BUDGET];
    int PD = m->c[C_PLE_DIM], R = m->c[C_HC_RANK] > 0 ? m->c[C_HC_RANK] : 1;
    if (dk > 512 || dv > 512) { fprintf(stderr, "error: head too large\n"); exit(1); }
    if (m->c[C_EXPERTS] <= 0) K = 0;
    size_t qmax = (size_t)W * 2;
    size_t cand[] = {(size_t)(K + 1) * D, (size_t)PD, (size_t)VD, (size_t)nh * hd, (size_t)CD, (size_t)(K + 1) * IM, (size_t)DI};
    for (int i = 0; i < 7; i++) if (cand[i] > qmax) qmax = cand[i];
    size_t wide = (size_t)(2 * DI > 2 * (K + 1) * IM ? 2 * DI : 2 * (K + 1) * IM);
    m->H = AF(B * W); m->normed = AF(B * W); m->mid = AF(B * R); m->upb = AF(B * W);
    m->X = AF(B * D); m->Y = AF(B * D); m->inj = AF(B * HC); m->injraw = AF(B * HC);
    m->tmp = AF(4 * (W > 4096 ? W : 4096));
    m->qa = (int8_t *)aligned_alloc64((size_t)B * qmax); m->qad = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->qb = (int8_t *)aligned_alloc64((size_t)B * qmax); m->qbd = AF(XD_ROW(B * qmax / QBLOCK) + 64);
    m->QKV = AF(B * CD); m->Z = AF(B * VD); m->BA = AF(B * 2 * nv); m->CORE = AF(B * VD);
    m->QP = AF(B * nh * hd * 2); m->KP = AF(B * nkv * hd); m->VP = AF(B * nkv * hd);
    m->IDX = AF(B * (ih + 1) * (id > 0 ? id : 1)); m->QH = AF(B * nh * hd); m->IQ = AF(B * (ih > 0 ? ih : 1) * (id > 0 ? id : 1)); m->AO = AF(B * nh * hd);
    m->sel = (int *)aligned_alloc64(sizeof(int) * (size_t)B * (budget + ratio + 1)); m->nsel = (int *)aligned_alloc64(sizeof(int) * B);
    m->tscore = AF((size_t)m->nthreads * ctx * 2);
    m->RL = AF(B * E); m->SG = AF(B); m->Xs = AF((size_t)B * ((K + 1) * D > W ? (K + 1) * D : W));
    m->GU = AF((size_t)B * wide); m->Hs = AF((size_t)B * (wide / 2)); m->DS = AF((size_t)B * (K + 1) * D);
    m->slot_tok = (int *)aligned_alloc64(sizeof(int) * B * (K + 1)); m->slot_w = AF(B * (K + 1));
    m->ex_count = (int *)aligned_alloc64(sizeof(int) * E); m->ex_start = (int *)aligned_alloc64(sizeof(int) * E);
    m->topi = (int *)aligned_alloc64(sizeof(int) * B * (K + 1)); m->topw = AF(B * (K + 1));
    m->E = AF(B * (PD > 0 ? PD : 1)); m->KB = AF(B * W); m->VB = AF(B * D); m->GV = AF(W);
    m->hidrows = AF((size_t)B * W); m->cat2 = AF((size_t)B * (2 * D > W ? 2 * D : W));
    m->iobuf = (uint8_t *)aligned_alloc4k((size_t)m->nthreads * 65536);
    m->hist = (int *)aligned_alloc64(sizeof(int) * (ctx + 1));
    if (m->gple_dim) {   /* Gemma 4 E-models: per-layer inputs of a chunk, their projection, and a scratch row */
        size_t PW = (size_t)NL * m->gple_dim;
        m->PLI = AF((size_t)B * PW); m->PLP = AF((size_t)B * PW); m->PG = AF(PW > (size_t)B * m->gple_dim ? PW : (size_t)B * m->gple_dim);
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
        m->sk_idx = (int *)aligned_alloc64(sizeof(int) * (size_t)imax);
        m->sk_c = AF((size_t)(SPEC_MAX + 1) * imax); m->sk_abs = AF(imax);
        m->sk_y = AF((size_t)(SPEC_MAX + 1) * omax);
        m->sk_ps = (size_t)(SPEC_MAX + 1) * omax;
        m->sk_part = AF(m->sk_ps * m->nthreads);
    }
    m->rp = (int *)aligned_alloc64(sizeof(int) * 3 * (ctx + 1));
    m->nrp = (int *)aligned_alloc64(sizeof(int) * (ctx + 1));
    m->inv_freq = AF(m->c[C_ROT_DIM] / 2 + 1);
    for (int i = 0; i < m->c[C_ROT_DIM] / 2; i++)
        m->inv_freq[i] = (float)(1.0 / pow((double)m->theta, (2.0 * i) / (double)m->c[C_ROT_DIM]));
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
    if (m->gemma) {   /* the global layers' RoPE table */
        const VkllmTensor *rg = find_tensor(m, "rope.inv_freq_g");
        if (!rg) { fprintf(stderr, "error: rope.inv_freq_g is missing in the Gemma 4 file\n"); exit(1); }
        m->inv_freq_g = get_f32(m, "rope.inv_freq_g");
        for (int l = 0; l < NL; l++) {
            Layer *L = &m->layers[l];
            if (!L->window && rg->nbytes != sizeof(float) * (size_t)(L->hd / 2)) { fprintf(stderr, "error: bad rope.inv_freq_g in the model file\n"); exit(1); }
            L->inv = L->window ? NULL : m->inv_freq_g;
        }
    }
    /* GPU offload */
    m->gpu_first = m->gpu_last = 0;
    if (opt->draft_model && opt->draft_model[0]) df_load(m, opt->draft_model);   /* before the GPU plan: undo snapshots */
    m->copy_max = opt->copy_max > 0 ? opt->copy_max : 16;
    if (m->copy_max > SPEC_MAX) m->copy_max = SPEC_MAX;
    m->copy_strong = opt->copy_strong ? opt->copy_strong : 8;
    m->copy_cap = m->copy_max;
    if (m->df.present && opt->copy_ahead && m->spec_cap < m->copy_max) m->spec_cap = m->copy_max;   /* room for a copy block */
    int df_gpu_want = m->df.present && opt->draft_gpu_layers != 0 && !m->ink;
    int gpo = 0;   /* gpu_prefill_only took over: prefill-sized chunks run on the GPU, decode on the CPU (decided below) */
    if ((m->qsp > 0 || m->qssd) && (opt->gpu_layers != 0 || opt->gpu_prefill_only))
        fprintf(stderr, "note: kv_sparse_pages / kv_ssd keep the attention on the CPU (the GPU attention path is not paged)\n");
    const int ink_open = opt->gpu_layers != 0 && m->ink;
    const int route_open = !(m->qsp > 0 || m->qssd) && (opt->gpu_layers != 0 || opt->gpu_prefill_only || df_gpu_want);
    if (ink_open || route_open) {
        if (!gate) m->gpu = gpu_open(opt->gpu_device);
        else if (!gate->failed) {
            char why[192] = "";
            if (gpu_open_checked(opt->gpu_device, gate->expected, &m->gpu, why, sizeof why) != 0) {
                gate->failed = 1;
                fprintf(stderr, "gpu: checked open failed (%s); no retry or device substitution\n", why);
            }
        }
        if (gate && gate->failed && (require_target || require_draft || gate->explicit_device)) { model_free(m); return NULL; }
    }
    if (ink_open) {
        if (m->gpu) {
            if (gpu_ink_setup(m->gpu, m, opt->gpu_expert_cache) == 0) {
                m->ink->gpu_on = 1; m->gpu_first = 0; m->gpu_last = NL;
                for (int l = 0; l < NL; l++) m->layers[l].gpu = 1;
            } else { gpu_close(m->gpu); m->gpu = NULL; }
        }
    } else if (route_open) {
        if (m->gpu && df_gpu_want) gpu_df_want(m->gpu, m, opt->draft_gpu_layers > 0);
        gpo = m->gpu && opt->gpu_prefill_only && !m->ink;
        if (gpo && m->c[C_IDX_DIM] > 0) {   /* the indexer's GPU ring is not the CPU's: its layer state could not cross the boundary */
            gpo = 0;
            fprintf(stderr, "gpu: gpu_prefill_only does not work with this model's sparse indexer; routing by gpu_layers\n");
        }
        if (m->gpu && (opt->gpu_layers != 0 || gpo)) {
            gpu_moe_options(m->gpu, opt->moe_prefill_gpu, opt->prompt_refill, opt->kv_initial);
            gpu_moe_min(m->gpu, opt->moe_prefill_min);
            kv_pick(m, opt, m->gpu);   /* before the plan: the caches of the full-attention layers are part of what it fits into VRAM */
            if (gpo && m->kvt != KV_F16) {   /* both sides share the cache bytes, so both must store them the same: exact f16 only */
                if (opt->kv_type > 0) fprintf(stderr, "note: gpu_prefill_only keeps the key/value cache in f16 (kv_type %s would not round-trip)\n",
                                              opt->kv_type == 1 ? "q8" : "q4");
                m->kvt = KV_F16; m->kv_row = kv_row_bytes(KV_F16, m->c[C_HEAD_DIM]); m->kv_gb = m->kv_f16_gb;
                for (int l = 0; l < NL; l++) m->layers[l].kv_row = kv_row_bytes(KV_F16, m->layers[l].hd);
            }
            int layers_wanted = opt->gpu_layers < 0 && opt->auto_gpu_limit > 0 ? opt->auto_gpu_limit : opt->gpu_layers;
            int n_gpu = gpu_plan(m->gpu, m, gpo ? -1 : layers_wanted, opt->gpu_experts, opt->gpu_expert_cache);
            if (gpo && n_gpu != NL) {   /* a chunk rests whole on the GPU or whole on the CPU: a partial fit cannot hand the state over */
                fprintf(stderr, "gpu: gpu_prefill_only needs every layer in GPU memory (%d of %d fit); prefill stays on the CPU\n", n_gpu, NL);
                gpo = 0; n_gpu = 0;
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
        if (!m->ink) alloc_layer_state(m, &m->layers[l], P->on || m->df.on);
    }
    if (m->ink) ink_alloc(m);
    /* Task 4.6.1: the Quest selection buffers and the kv_ssd spill file layout (one record per
       page = the K rows then the V rows, layer by layer in layer order) */
    if (m->qsp > 0) {
        m->qsel_w = (KV_PAGE_SINK + KV_PAGE_LOCAL) * KV_PAGE_TOKENS + m->qsp * KV_PAGE_TOKENS + KV_PAGE_TOKENS;
        m->qsel = (int *)aligned_alloc64(sizeof(int) * (size_t)m->qsel_w);   /* one decode row: quest only runs for T == 1 */
        m->qnsel = (int *)aligned_alloc64(sizeof(int));
        m->qscore = AF((size_t)m->qnbl);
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
    if (m->gpu && !m->ink && m->gpu_last > m->gpu_first && gpu_upload(m->gpu, m, m->gpu_first, m->gpu_last)) {
        if (gate && require_target) {
            fprintf(stderr, "gpu: GPU setup failed for the required target route\n");
            model_free(m); return NULL;
        }
        fprintf(stderr, "warning: GPU setup failed, running on the CPU only\n");
        if (gate && !require_draft) {
            /* Partial upload allocations must not remain resident while we
               instantiate CPU state. Do not reopen or substitute a device. */
            gpu_close(m->gpu); m->gpu=NULL;
        }
        for (int l = m->gpu_first; l < m->gpu_last; l++) {
            Layer *L = &m->layers[l]; int need_cpu = L->gpu;
            L->gpu = L->gpu_experts = 0;
            if (need_cpu) alloc_layer_state(m, L, P->on || m->df.on);  /* prefill-only already owns CPU state */
        }
        m->gpu_first = m->gpu_last = 0;
        gpo = 0; if (m->gpu) gpu_po_set(m->gpu, 0);
    }
    if (m->gpu && df_gpu_want && gpu_df_setup(m->gpu, m) == 0) m->df_gpu = 1;
    if (m->gpu && opt->gpu_head != 0 && !m->ink && !gpo && m->gpu_last == NL && m->gpu_first < NL && gpu_head_setup(m->gpu, m, 1) == 0) m->head_gpu = 1;
    if (m->gpu) gpu_set_replay(m->gpu, opt->gpu_replay);
    if (m->gpu && !m->df_gpu && opt->gpu_layers == 0 && !m->ink && !gpo) { gpu_close(m->gpu); m->gpu = NULL; }   /* opened only for the draft */
    if (gate && ((require_target && (m->gpu_last <= m->gpu_first ||
                                       (opt->gpu_layers > 0 && m->gpu_last - m->gpu_first < opt->gpu_layers))) ||
                  (require_draft && opt->draft_model && *opt->draft_model && !m->df_gpu))) {
        fprintf(stderr, "gpu: the model cannot satisfy the explicit GPU route or layer count\n");
        model_free(m); return NULL;
    }
    if (P->on) {
        P->rp = (int *)aligned_alloc64(sizeof(int) * 3 * (ctx + 1));
        P->L.rp = P->rp;
        alloc_layer_state(m, &P->L, 0);
        P->pend = AF(W); P->spec_hid = AF((size_t)(SPEC_MAX + 1) * W); P->chain = AF(D);
        P->logits = AF(m->c[C_VOCAB]);
    }
    if (opt->solospec && opt->solospec[0]) {
        /* Snapshot serializer does not cover Quest envelopes and residency, Inkling state,
           or all DFlash/GPU-side state. Never advertise undo on an unsupported placement. */
        if (m->ink || m->qsp || m->qssd || m->df.on || m->head_gpu ||
            (m->gpu_last > m->gpu_first && !model_gpu_prefill_only(m)))
            fprintf(stderr, "note: solospec requires CPU-owned target state, without Inkling, paged KV or DFlash; adapter disabled\n");
        else solospec_load(m, opt->solospec);
    }
    m->draft_v = opt->draft_words > 0 && opt->draft_words < m->c[C_VOCAB] ? opt->draft_words : m->c[C_VOCAB];
    m->d_strict = opt->draft_strict;
    m->copy_on = opt->copy_ahead;
    if (opt->fast_scores) build_head2(m, opt->fast_scores == 2);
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
        }
        uint64_t cap = (uint64_t)(budget * 1e9);
        if (cap >= m->mf.size - esz || m->ndir < 1) {   /* everything fits: the old behavior, unchanged */
            if (esz) { prefetch_range(m->mf.base, eoff); prefetch_range(m->mf.base + eoff + esz, m->mf.size - eoff - esz); }
            else prefetch_range(m->mf.base, m->mf.size);
        } else {
            uint64_t tier = 0, disk = 0, dense_all = 0, dense_in = 0; long ram_x = 0, disk_x = 0; int pass;
            for (pass = 0; pass < 2; pass++)   /* dense first, then the routed experts, until the budget is spent */
                for (int i = 0; i < m->ndir; i++) {
                    const VkllmTensor *t = &m->dir[i];
                    int is_x = strstr(t->name, ".mlp.experts.") != NULL;
                    if (is_x != pass) continue;
                    if (esz && t->offset >= eoff && t->offset < eoff + esz) continue;   /* the Engram table has its own plan */
                    if (!is_x) dense_all += t->nbytes;
                    if (t->nbytes > cap - tier) { if (is_x) { disk += t->nbytes; disk_x++; } continue; }
                    prefetch_range(m->mf.base + t->offset, t->nbytes);
                    tier += t->nbytes;
                    if (is_x) ram_x++; else dense_in += t->nbytes;
                }
            if (dense_in < dense_all)
                fprintf(stderr, "host RAM pressure guard: the dense weights (%.1f GB) also do not fit the %.2f GB ram_budget behind the OS/desktop headroom (%.1f preloaded); raise ram_budget if you have the memory\n",
                        dense_all / 1e9, budget, dense_in / 1e9);
            else
                fprintf(stderr, "host RAM plan: %.2f GB budget, %.2f GB preloaded (%ld of %ld routed experts in RAM; %.1f GB of experts read from the SSD on demand)\n",
                        budget, tier / 1e9, ram_x, ram_x + disk_x, disk / 1e9);
        }
    }
    /* Task 4.6.3: repack = on: the dense matrices the CPU multiplies get their pre-transposed
       RAM copies (the original file-backed blocks stay the source of truth). Layers whose dense
       weights live on the GPU are not duplicated (their CPU path is never taken); with
       gpu_prefill_only the decode rows run on the CPU, so every layer is repacked there. */
#if defined(__x86_64__) || defined(_M_X64)
    if (opt->repack) {
        int n0 = g_rp_n;
        if (!m->ink) {
            for (int l = 0; l < NL; l++)
                if (!m->layers[l].gpu) rp_layer(m, &m->layers[l]);
            if (P->on) rp_layer(m, &P->L);
            if (m->HCn > 1) { rp_mat(m, &m->final_hc.down); rp_mat(m, &m->final_hc.up); rp_mat(m, &m->final_hc.inj); }
            rp_mat(m, &m->gple_proj);
        }
        fprintf(stderr, "repack: %d dense matrices pre-transposed at load time (+%.2f GB RAM; the 4-row kernel streams groups instead of transposing per token)%s\n",
                g_rp_n - n0, rp_bytes(m) / 1e9,
                g_rp_n - n0 ? "" : "  [note: nothing matched - the weights run on the GPU or are not Q8/Q4/KF4]" );
    }
#else
    if (opt->repack) fprintf(stderr, "note: repack is x86-only (the AVX2 4-row kernel); loading untransposed\n");
#endif
    /* Freeze the real undo capacity only after GPU upload/fallback and SoloSpec
       setup. A direct FWD_SPEC caller must not access absent CPU or GPU snapshots.
       Plain attention undoes by position alone. GPU recurrent state_bytes() reserves
       SPEC_MAX copies only when MTP or DFlash tensors were present at upload. */
    m->verify_cap = m->ink ? -1 : (m->mtp.on || m->df.on || m->ss ? m->spec_cap : SPEC_MAX);
    for (int l = 0; l < NL; ++l) if (!m->layers[l].full) {
        const Layer *L = &m->layers[l];
        int cap = L->gpu ? (m->mtp.present || m->df.present ? SPEC_MAX : 0) : (L->S_snap ? m->spec_cap : 0);
        if (m->verify_cap > cap) m->verify_cap = cap;
    }
    model_reset(m);
    return m;
}
#undef AF

void model_free(Model *m) {
    if (!m) return;
    model_copy_index_end(m);
    model_draft_words_end(m);
    if (m->qssd) kv_file_close(&m->kfile);   /* Task 4.6.1: also removes the temporary spill file */
    free(m->qpath);
    free(m->moe_jobs);
    if (m->gpu) gpu_close(m->gpu);
    raw_close(&m->raw);
    tok_free(&m->tok);
    unmap_file(&m->mf);
    if (m->df.present) unmap_file(&m->df.mf);
    free_huge((void *)m->head2.data, m->head2.row_bytes * (size_t)m->head2.rows); free(m->cand); free(m->candv); free(m->ncand); free(m->mcand); free(m->mcandv); free(m->hsel); free(m->cthr); free(m->dseen); free(m->dx);
#if defined(__x86_64__) || defined(_M_X64)
    rp_free_model(m);   /* Task 4.6.3: the pre-transposed weight copies of this model */
#endif
    ss_free(m->ss);
    /* other buffers are released by the OS at exit */
    free(m);
}

int model_pos(const Model *m) { return m->pos; }
int model_gpu_layers(const Model *m) { return m->gpu_last - m->gpu_first; }
int model_gpu_prefill_only(const Model *m) { return m->gpu ? gpu_po(m->gpu) : 0; }
int model_kv_type(const Model *m) { return m->kvt; }
const char *model_chat_system(const Model *m) { return m->chat_system; }
int model_ctx(const Model *m) { return m->ctx; }
int model_vocab(const Model *m) { return m->c[C_VOCAB]; }
int model_cfg(const Model *m, int key) { return key >= 0 && key < C_COUNT ? m->c[key] : 0; }
const Tokenizer *model_tokenizer(const Model *m) { return &m->tok; }
const uint8_t *model_file_base(const Model *m) { return m->mf.base; }

static const char *tname(int t) { return t == WT_F32 ? "f32" : t == WT_Q8 ? "q8" : t == WT_Q4 ? "q4" : t == WT_IQ4NL ? "iq4_nl" : t == WT_KF4 ? "kf4" : t == WT_Q3 ? "q3" : t == WT_Q2A ? "q2" : "?"; }
void model_print_info(const Model *m) {
    int nfull = 0;
    for (int l = 0; l < m->c[C_LAYERS]; l++) nfull += m->layers[l].full;
    if (m->ink) ink_print_info(m);
    else {
    fprintf(stderr, "model: %d layers (%d DeltaNet + %d attention), hidden %d", m->c[C_LAYERS], m->c[C_LAYERS] - nfull, nfull, m->c[C_HIDDEN]);
    if (m->HCn > 1) fprintf(stderr, " x %d streams", m->HCn);
    if (m->c[C_EXPERTS] > 0) fprintf(stderr, ", %d experts (top %d)", m->c[C_EXPERTS], m->c[C_TOPK]);
    else fprintf(stderr, ", dense MLP %d", m->c[C_INTER]);
    fprintf(stderr, ", vocab %d\n", m->c[C_VOCAB]);
    }
    const Layer *L0 = &m->layers[m->c[C_LAYERS] - 1];   /* the last: MiniCPM5's first layer is dense */
    {   /* experts: the types of the middle layer (a mixed file has other ones at its ends) */
        const Layer *Lm = &m->layers[m->c[C_LAYERS] / 2];
        if (Lm->moe && Lm->ex_gate_up.type != Lm->ex_down.type)
            fprintf(stderr, "weights: experts gate/up %s + down %s, dense %s", tname(Lm->ex_gate_up.type), tname(Lm->ex_down.type), tname(m->lm_head.type));
        else
            fprintf(stderr, "weights: %s %s, dense %s", L0->moe ? "experts" : "mlp", tname(L0->moe ? L0->ex_gate_up.type : L0->mlp_gate.type), tname(m->lm_head.type));
    }
    if (m->ple.table.data)
        fprintf(stderr, ", engram %s (%.1f GB, %s)", tname(m->ple.table.type),
                m->ple.table.row_bytes * (double)m->ple.table.rows / 1e9,
                m->engram_direct ? "read directly from SSD" : "read through OS cache");
    fprintf(stderr, "\nfile: %.1f GB memory-mapped, context %d tokens", m->mf.size / 1e9, m->ctx);
    if (m->kv_gb > 0) {
        static const char *kn[3] = {"f16", "q8", "q4"};
        fprintf(stderr, ", kv: %s %.2f GB", kn[m->kvt], m->kv_gb);
        if (m->kv_auto && m->kvt) fprintf(stderr, " (auto: f16 would take %.2f GB)", m->kv_f16_gb);
    }
    fprintf(stderr, ", %d CPU threads (%s)", m->nthreads, kernels_isa());
    if (m->mtp.on) fprintf(stderr, ", multi-token prediction on");
    if (m->qsp > 0) fprintf(stderr, ", sparse decode pages %d (16 tokens each)", m->qsp);
    if (m->qssd) fprintf(stderr, ", paged KV: %d hot pages a layer, spill \"%s\"", m->qhot, m->qpath);
    if (m->df.on) fprintf(stderr, ", DFlash draft (block %d)", m->df.block);
    if (m->head2.data) fprintf(stderr, ", two-step word scoring on (+%.0f MB)", m->head2.row_bytes * (double)m->head2.rows / 1e6);
#if defined(__x86_64__) || defined(_M_X64)
    if (rp_bytes(m) > 0) fprintf(stderr, ", repack on (+%.2f GB RAM)", rp_bytes(m) / 1e9);
#endif
    if (m->skip > 0) fprintf(stderr, ", input skipping %.2f", m->skip);
    if (m->cvec_n) fprintf(stderr, ", control vector on %d layers (%s, %.2f)", m->cvec_n, m->cvec_mode == CVEC_ADD ? "add" : "project", m->cvec_scale);
    if (m->gpu_last > m->gpu_first) {
        fprintf(stderr, "\ngpu: %s, layers %d-%d", gpu_name(m->gpu), m->gpu_first, m->gpu_last - 1);
        if (gpu_po(m->gpu)) fprintf(stderr, " (prompt chunks only: gpu_prefill_only)");
    }
    fprintf(stderr, "\n");
}
