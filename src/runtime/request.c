#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "runtime/public/request.h"
#include "model_internal.h"
#include "vk_alloc.h"
#include "auto.h"
#include "nl_model.h"
#include "nl_token.h"
#include "diffusiongemma.h"
#include <math.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

uint64_t mapped_stamp(const MappedFile *f) {
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION st;
    if (!f->file_handle || !GetFileInformationByHandle((HANDLE)f->file_handle, &st) ||
        (st.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return 0;
    uint64_t size = ((uint64_t)st.nFileSizeHigh << 32) | st.nFileSizeLow;
    const uint64_t id[] = {st.dwVolumeSerialNumber, st.nFileIndexHigh, st.nFileIndexLow,
                           size, st.ftCreationTime.dwHighDateTime, st.ftCreationTime.dwLowDateTime,
                           st.ftLastWriteTime.dwHighDateTime, st.ftLastWriteTime.dwLowDateTime};
    if (!(st.nFileIndexHigh || st.nFileIndexLow)) return 0;
#else
    struct stat st;
    if (f->fd < 0 || fstat(f->fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || !st.st_ino) return 0;
    uint64_t size = (uint64_t)st.st_size;
#ifdef __APPLE__
    const uint64_t id[] = {(uint64_t)st.st_dev, (uint64_t)st.st_ino, size,
                           (uint64_t)st.st_mtimespec.tv_sec, (uint64_t)st.st_mtimespec.tv_nsec,
                           (uint64_t)st.st_ctimespec.tv_sec, (uint64_t)st.st_ctimespec.tv_nsec};
#else
    const uint64_t id[] = {(uint64_t)st.st_dev, (uint64_t)st.st_ino, size,
                           (uint64_t)st.st_mtim.tv_sec, (uint64_t)st.st_mtim.tv_nsec,
                           (uint64_t)st.st_ctim.tv_sec, (uint64_t)st.st_ctim.tv_nsec};
#endif
#endif
    return size == f->size ? auto_latency_hash(0, id, sizeof id) : 0;
}

uint64_t latency_file_stamp(const Model *m) { return mapped_stamp(&m->mf); }

SessionIdentity session_identity(const Model *m) {
    SessionIdentity s = {
        .B=m->B, .Bcap=m->Bcap, .nthreads=m->nthreads, .qsp=m->qsp, .qhot=m->qhot,
        .engram_direct=m->engram_direct, .gpu_first=m->gpu_first, .gpu_last=m->gpu_last,
        .mtp_hc=m->mtp.hc, .verify_cap=m->verify_cap, .head_c=m->head_c, .draft_c=m->draft_c,
        .draft_v=m->draft_v, .dflash=m->df.on, .solospec=!!m->ss, .looped=!!m->ink,
        .spill=m->qssd, .accelerated=!!m->gpu, .skip=m->skip, .skip_min=m->skip_min,
        .ndir=m->ndir, .dir=m->dir
    };
    memcpy(s.c,m->c,sizeof s.c);
    return s;
}
SessionFeatures session_features(const Model *m) {
    return (SessionFeatures){
        .accelerated=!!m->gpu, .draft_accelerated=m->df_gpu, .weight_io=!!m->weight_io,
        .copying=m->copy_on, .mtp_hc=m->mtp.hc, .short_conv=m->lfm2,
        .liquid_chat=m->lfm2, .liquid_thinking_template=m->lfm3,
        .thinking_chain=m->lfm3, .chain_limit=m->cli_chain,
        .paged_or_looped=m->qssd || m->qsp || m->ink, .has_table=!!m->ple.table.data
    };
}
int session_failed(const Model *m) { return gpu_failed(m->gpu); }
int session_batch(const Model *m) { return m->B; }
int session_resident_experts(const Model *m) {
    int n=0;
    for (int i=0;i<m->c[C_LAYERS];++i) n+=!!m->layers[i].gpu_experts;
    return n;
}
int session_expert_slots(const Model *m) { return gpu_expert_slots(m->gpu); }
int session_head_served(const Model *m) { return gpu_head_served(m->gpu); }
int session_history_id(const Model *m,int pos) {
    return pos>=0 && pos<m->pos ? m->hist[pos] : -1;
}
int session_chain_can_trim(const Model *m) {
    if (!m) return 0;
    if (m->lfm2 || model_truncatable(m)) return 1;
    if (m->gpu && gpu_chain_can_trim(m->gpu, &m->dispatch)) return 1;
    return 0;
}
int session_chain_trim(Model *m, int count) {
    if (count < 0 || count > SPEC_MAX || count > m->pos - m->slot0) return -1;
    if (m->lfm2) {
        if (m->gpu) (void)gpu_chain_trim(m->gpu, session_graph(m), 0, NULL);
        m->pos -= count;
        return 0;
    }
    if (model_truncatable(m)) {
        if (m->gpu) (void)gpu_chain_trim(m->gpu, session_graph(m), 0, NULL);
        return model_truncate(m, m->pos - count);
    }
    if (m->gpu) {
        int kept = (m->pos - m->slot0) - count;
        int kept_ids[SPEC_MAX + 1];
        for (int k = 1; k < kept; ++k) kept_ids[k - 1] = m->hist[m->slot0 + k];
        if (gpu_chain_trim(m->gpu, session_graph(m), kept, kept > 1 ? kept_ids : NULL) != 0) return -1;
        m->pos -= count;
        return 0;
    }
    return -1;
}
void session_chain_limit(Model *m,int limit) { if (m->lfm2) m->cli_chain=limit; }
uint64_t session_hc_projections(const Model *m) { return m->hc_projections; }
int session_finish_trace(Model *m) { return m->moe_trace && moe_trace_end(m); }

SoloSpecRound request_draft_begin(Model *m,int *rows,int capacity) {
    return (SoloSpecRound){.ops=model_ss_ops(), .ctx=m, .rows=rows, .capacity=capacity};
}
int request_draft_finish(SoloSpecRound *r) {
    if (r->phase!=SS_OFFERED && r->phase!=SS_VERIFYING) return 0;
    return ss_round_abort(r);
}

ScoreScratch request_scores(size_t bytes,int vocab,int speculative) {
    ScoreScratch s={0};
    if (vocab<=0 || !bytes || (speculative && (size_t)vocab>SIZE_MAX/sizeof(float)/(SPEC_MAX+1))) return s;
    s.candidates=vk_score_alloc(bytes);
    s.seen=vk_score_zero((size_t)vocab);
    if (speculative) s.verification=vk_score_alloc((size_t)vocab*(SPEC_MAX+1)*sizeof(float));
    return s;
}
void request_scores_release(ScoreScratch *s) {
    vk_score_free(s->verification);
    vk_score_free(s->seen);
    vk_score_free(s->candidates);
    *s=(ScoreScratch){0};
}
const char *request_allocator(void) { return vk_score_allocator(); }
int request_canvas_room(int room) { return room/DG_CANVAS*DG_CANVAS; }
int request_lightning_vocab(void) { return NL_TOKEN_VOCAB; }
int request_lightning_scores(float *scores, int count, int mode) {
    if (!scores || count!=NL_TOKEN_VOCAB) return -1;
    if (mode!=0 && mode!=1 && mode!=2 && mode!=4 && mode!=6) return -1;
    if (mode != 1) {
        int allow_think_end = (mode & 2) != 0;
        int allow_tools = (mode & 4) != 0;
        for (int j=0;j<NL_TOKEN_ADDED;++j)
            if (j!=NL_TOKEN_EOS && j!=NL_TOKEN_IM_END &&
                (!allow_think_end || j!=NL_TOKEN_THINK_END) &&
                (!allow_tools || (j!=NL_TOKEN_TOOL_CALL && j!=NL_TOKEN_TOOL_CALL_END)))
                scores[j]=-INFINITY;
    }
    return 0;
}
int request_adapter_check(const char *base,const char *dir,char *err,size_t cap) {
    return nl_solospec_check_file(base,dir,err,cap);
}

const char *session_cpu_check(void) { return kernels_cpu_check(); }
void session_cpu_init(void) { kernels_init(); }
const char *session_cpu_isa(void) { return kernels_isa(); }
int session_identity_valid(int raw, const struct GpuCatalogDevice *device) {
    return gpu_open_identity_valid(raw,device);
}
