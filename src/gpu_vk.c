/* GPU backend (Vulkan compute). The last N decoder layers run completely on the GPU:
 * their weights and their per-conversation memory (DeltaNet state, key/value cache) live in
 * GPU memory; each step uploads the hidden state (a few KB), runs every offloaded layer in
 * one command buffer and downloads the result.
 *
 * Works with any GPU whose driver supports Vulkan 1.2 (NVIDIA, AMD, Intel, Qualcomm Adreno
 * on Snapdragon X laptops). The Vulkan library is loaded at run time, so the program still
 * starts on PCs without it. Shaders: src/shaders/ (embedded by tools/build_shaders.py).
 */
#include "gpu.h"
#include "backends/public/graph.h"
#include "env.h"
#include "gpu_shaders.h"
#include "core/public/lut_layout.h"
#include "core/public/exl3_trellis.h"
#include "core/public/hadamard.h"
#ifndef KV_Q8_HAD
#define KV_Q8_HAD 4
#endif
#include "operations/public/lut_plan.h"
#include "operations/public/quant_math.h"
#include "tensor_projection.h"
#include "backends/public/snapshot_format.h"
#include "platform.h"
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan_core.h"
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
static inline void vk_cpu_pause(void) { _mm_pause(); }
#else
static inline void vk_cpu_pause(void) {}
#endif

/* ------------------------------------------------------------------ Vulkan entry points */
#define VK_GLOBAL(X) X(vkCreateInstance) X(vkEnumerateInstanceVersion)
#define VK_INSTANCE(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceMemoryProperties2) X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
#define VK_DEVICE(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) \
    X(vkGetBufferDeviceAddress) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateCommandPool) \
    X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) \
    X(vkResetCommandBuffer) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) \
    X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) X(vkQueueSubmit) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkGetFenceStatus) \
    X(vkResetFences) X(vkDeviceWaitIdle) X(vkCreateSemaphore) X(vkDestroySemaphore) \
    X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults)
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#define VKLLM_MAYBE_UNUSED [[maybe_unused]]
#elif defined(__GNUC__) || defined(__clang__)
#define VKLLM_MAYBE_UNUSED __attribute__((unused))
#else
#define VKLLM_MAYBE_UNUSED
#endif
#define DECL(f) VKLLM_MAYBE_UNUSED static PFN_##f f;
VK_GLOBAL(DECL) VK_INSTANCE(DECL) VK_DEVICE(DECL)
static PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_;

static int vk_load_library(void) {
    if (vkGetInstanceProcAddr_) return 0;
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) return -1;
    vkGetInstanceProcAddr_ = (PFN_vkGetInstanceProcAddr)(void (*)(void))GetProcAddress(lib, "vkGetInstanceProcAddr");
#else
    void *lib = NULL;
#ifdef __APPLE__
    /* MoltenVK is commonly installed with the Vulkan SDK in one of these
       standard locations. Avoid searching the current directory or PATH. */
    static const char *const paths[] = {
        "/Library/Frameworks/MoltenVK.framework/MoltenVK",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.dylib",
        "/opt/homebrew/lib/libvulkan.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib"
    };
    for (size_t i = 0; i < sizeof paths / sizeof paths[0] && !lib; i++)
        lib = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
#else
    lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW);
#endif
    if (!lib) return -1;
    vkGetInstanceProcAddr_ = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#endif
    if (!vkGetInstanceProcAddr_) return -1;
#define LOADG(f) f = (PFN_##f)vkGetInstanceProcAddr_(NULL, #f);
    VK_GLOBAL(LOADG)
    return vkCreateInstance ? 0 : -1;
}

/* ------------------------------------------------------------------ types */
#define ATT_SPLIT_T 8      /* attention over a long context is split over the positions for up to this many rows ... */
#define ATT_SPLIT_MAX 32   /* ... in at most this many parts (256+ positions each) */
enum { PL_ATTN, PL_CONV, PL_DELTA, PL_EW, PL_IDX, PL_MM, PL_MM4, PL_MMC, PL_NORM, PL_QKPREP, PL_ROUTE, PL_INKATTN, PL_INKCONV, PL_INKMIX, PL_INKVEC, PL_DFCONV, PL_PICK, PL_MMCW, PL_DELTAR, PL_ATTNT, PL_ATTNC, PL_DENSE_ATTN, PL_CONV3D, PL_BIAS_GELU, PL_HALF_MM, PL_NVFP4, PL_KDECODE, PL_GQADEC, PL_CHAIN, PL_KGATE, PL_KFAST, PL_RESNORM, PL_GQAFAST, PL_KPREFILL, PL_Q8ACT, PL_MMDP4A, PL_ATTNGQA, PL_NL_GEMV, PL_NL_OPS, PL_NL_COOP, PL_LUT_GEMV, PL_MLA, PL_EXL3, PL_GDP, PL_NC_OPS, PL_COUNT };
static const uint32_t *SPV[PL_COUNT] = {SPV_ATTN, SPV_CONV, SPV_DELTA, SPV_EW, SPV_IDX, SPV_MM, SPV_MM4, SPV_MM_COOP, SPV_NORM, SPV_QKPREP, SPV_ROUTE,
                                        SPV_INKATTN, SPV_INKCONV, SPV_INKMIX, SPV_INKVEC, SPV_DFCONV, SPV_PICK, SPV_MM_COOPW, SPV_DELTA_REG, SPV_ATTN_TILE, SPV_ATTN_COOP,
                                        SPV_DENSE_ATTN, SPV_CONV3D, SPV_BIAS_GELU, SPV_HALF_MM, SPV_NVFP4, SPV_KDECODE, SPV_GQADEC, SPV_CHAIN, SPV_KGATE, SPV_KFAST, SPV_RESNORM, SPV_GQAFAST, SPV_KPREFILL, SPV_Q8ACT, SPV_MM_DP4A, SPV_ATTN_GQA, SPV_NL_GEMV, SPV_NL_OPS, SPV_NL_COOP, SPV_LUT_GEMV, SPV_MLA_ATTN, SPV_EXL3_GEMV, SPV_GDP_STEP, SPV_NC_OPS};
static const size_t SPV_SIZE[PL_COUNT] = {sizeof SPV_ATTN, sizeof SPV_CONV, sizeof SPV_DELTA, sizeof SPV_EW, sizeof SPV_IDX,
                                          sizeof SPV_MM, sizeof SPV_MM4, sizeof SPV_MM_COOP, sizeof SPV_NORM, sizeof SPV_QKPREP, sizeof SPV_ROUTE,
                                          sizeof SPV_INKATTN, sizeof SPV_INKCONV, sizeof SPV_INKMIX, sizeof SPV_INKVEC, sizeof SPV_DFCONV, sizeof SPV_PICK, sizeof SPV_MM_COOPW, sizeof SPV_DELTA_REG, sizeof SPV_ATTN_TILE, sizeof SPV_ATTN_COOP,
                                          sizeof SPV_DENSE_ATTN, sizeof SPV_CONV3D, sizeof SPV_BIAS_GELU, sizeof SPV_HALF_MM, sizeof SPV_NVFP4,
                                          sizeof SPV_KDECODE, sizeof SPV_GQADEC, sizeof SPV_CHAIN, sizeof SPV_KGATE, sizeof SPV_KFAST, sizeof SPV_RESNORM, sizeof SPV_GQAFAST, sizeof SPV_KPREFILL, sizeof SPV_Q8ACT, sizeof SPV_MM_DP4A, sizeof SPV_ATTN_GQA, sizeof SPV_NL_GEMV, sizeof SPV_NL_OPS, sizeof SPV_NL_COOP, sizeof SPV_LUT_GEMV, sizeof SPV_MLA_ATTN, sizeof SPV_EXL3_GEMV, sizeof SPV_GDP_STEP, sizeof SPV_NC_OPS};
/* Optional compute kernels use the same checked identity and private queue
   as the output head. An operation request never enables text-model pipelines. */
static unsigned op_pipeline_bit(int pl) {
    switch (pl) {
        case PL_DENSE_ATTN: return GPU_OP_ATTENTION;
        case PL_CONV3D: return GPU_OP_CONV;
        case PL_BIAS_GELU: return GPU_OP_FFN;
        case PL_HALF_MM: return GPU_OP_FP16;
        default: return 0;
    }
}

typedef uint64_t Addr;
typedef struct {
    VkBuffer buf; VkDeviceMemory mem; Addr addr; uint8_t *map;
    VkDeviceSize size, dl, requested, reserved;
    uint32_t type_index;
    GpuMemoryRole role;
    uint64_t formats, matrix_bytes;
    int aliased;                  /* 1: aliases another Buf's VkDeviceMemory (never account or free mem) */
} Buf;
typedef struct { Addr d, s, m; int type, cols, rowb; int64_t rows; } GMat;   /* m: minimums of Q3 / Q2A; rowb: EXL3 row bytes */
#define GPU_LORA_ROLES 13
typedef struct { GMat A, B; int r_pad, rows, cols; } GLoraMod;
typedef struct { GMat down, up, inj; Addr norm; } GHc;
typedef struct {
    int cacheable;                /* its routed experts have the types of the hot-expert cache */
    int on, ex_res;               /* ex_res: the routed experts are in GPU memory too (else they run on the CPU) */
    GHc ahc, mhc;
    Addr in_norm, post_norm, cvec;
    GMat qkv, z, b, a, out; Addr conv_w, A_log, dt_bias, gnorm;
    GMat short_in, short_out; Addr short_conv;
    GMat q, k, v, o, attn_gate, idx_qk; Addr q_norm, k_norm, idx_qn, idx_kn;
    GMat mla_qa, mla_qb, mla_kva, mla_kb, mla_vb; Addr mla_qa_norm, mla_kva_norm;
    Addr q_b, k_b, v_b, o_b, gate_b, up_b, down_b;   /* biases (0 = none) */
    Addr pa_norm, pf_norm, ple_norm; GMat ple_gate, ple_proj;   /* block output norms and Gemma 4 per-layer embeddings */
    Addr rscale, ex_scale, pre_ffn_norm2, pf_norm1, pf_norm2;   /* Gemma 4 MoE router/expert scales and sandwich norms */
    GMat router, shared_gate, sh_gate, sh_up, sh_down, ex_gate_up, ex_down, mlp_gate, mlp_up, mlp_down;
    Addr router_bias;             /* MiniCPM5: e_score_correction_bias (0 = none) */
    /* P3.2 Mistral-5 NemoChonk layer tensors */
    Addr nc_ar, nc_aw, nc_am, nc_fr, nc_fw, nc_fm, nc_sr, nc_sh_norm, nc_lat_norm, nc_idx_qin_w, nc_idx_qin_b;
    GMat nc_idx_wk, nc_idx_head, nc_lat_in, nc_lat_out;
    Buf wbuf, sbuf;
    Addr ring, S, snap, kc, vc, iraw, icomp;
    Addr chain_ring_bak, chain_S_bak;
    VkDeviceSize ring_sz, S_sz, snap_stride;
    Buf kvbuf;                    /* attention: the key/value cache, kv_cap positions (grows with the conversation) */
    /* M1.1: O(1) 3-zone virtual / NVMe-paged KV cache state */
    int vkv_on, vkv_idx;          /* vkv_on: layer uses 3-zone virtual KV; vkv_idx: dense ordinal in io_vkv_* */
    int vkv_evicted_pg;           /* next 16-token page index to spill (starts at 4 = token 64) */
    int vkv_hot_start;            /* logical start token of hot ring (starts at 64, multiple of 16) */
    int vkv_ret_n;                /* retrieved cold tokens currently resident in [64 .. 64 + ret_n) */
    int vkv_ret_valid, vkv_ret_age, vkv_q_captured;
    int vkv_file_open;
    KVFile vkv_file;
    uint16_t *vkv_box;            /* DC-Box [pg_idx * 2 * nkv * hd]: kmin (f16), kmax (f16) */
    int vkv_box_cap;
    int *vkv_ram_idx;             /* Wave C3.1: Tier-2 RAM slot index for cold page (pg - 4), -1 = NVMe */
    int vkv_ram_idx_cap;
    int *vkv_ret_pgs, vkv_nret_pgs;
    VkDeviceSize vkv_stage_off;   /* byte offset in g->vkv_stage for pending cold upload */
    int vkv_upload_n;             /* tokens staged for upload into [64 .. 64 + vkv_upload_n) */
} GLayer;

enum { S_H, S_X, S_NRM, S_MID, S_UPB, S_INJR, S_INJ, S_Y, S_QKV, S_Z, S_BA, S_CORE, S_QP, S_KP, S_VP, S_QH, S_AO,
       S_IDX, S_IQ, S_ISC, S_IFL, S_RL, S_SG, S_TOPI, S_TOPW, S_GU, S_GUS, S_HS, S_HSS, S_DS, S_DSS, S_RP, S_INVF, S_CPUP, S_IDX2, S_W2, S_ATP, S_INVFG, S_PLI, S_PG, S_PG2, S_DYN, S_QX, S_QXD, S_V0,
       S_MLAQ, S_MLAQA, S_MLAKVA, S_MLAQN, S_MLAQABS, S_MLAQPE, S_MLAOLAT, S_MLAVOUT,
       S_NCH, S_NC_PRE, S_NCLAT, S_NC_IDXW, S_NC_SC, S_NC_SEL, S_NC_NSEL, S_NCHR, S_N };

#define EC_PER_LAYER 4   /* side queue of the hot-expert cache: the most experts one MoE layer step copies in */
#define TQ_N 64          /* its command buffers: the most layer steps of one decoding step that hand copies to the copy queue */
#define QX_SLOTS 4       /* bump-allocated quantized activation entries live across a group(g, 1) */
typedef struct { Addr src, qx, dx; int cols, T, xs; } QxEntry;
struct Gpu {
    GpuSnapshot evidence; /* allocation and setup events only, never sampled per token */
    size_t pool_keys;
    VkInstance inst; VkPhysicalDevice phys; VkDevice dev; VkQueue queue; uint32_t qfam;
    VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties mp;
    VkPipelineLayout layout; VkPipeline pipe[PL_COUNT];
    VkPipeline delta_wy;
    int kdecode, subgroup_k, chain_n;
    int chain_start_pos, chain_first_tok, skip_pli;
    long chain_batches, chain_steps;
    unsigned recorded_decode;
    long k_forwards, gqa_forwards;
    long k_prefills;
    long gate_forwards, q6_forwards, resnorm_forwards, paired_forwards;
    VkCommandPool pool; VkCommandBuffer cmd; VkFence fence;
    int uma;                     /* GPU memory is CPU-visible (integrated GPU): no staging copies */
    int has_budget;              /* VK_EXT_memory_budget is enabled */
    int has_coop, coop_min;      /* VK_KHR_cooperative_matrix (tensor cores) is enabled; the smallest token count that uses it */
    int has_dp4a;                /* VK_KHR_shader_integer_dot_product (hardware 4x8-bit INT8 dp4a) is enabled */
    size_t qx_cap, qx_used;      /* capacity & bump usage (in activation elements) of scratch S_QX / S_QXD */
    QxEntry qx_tab[QX_SLOTS];    /* activation quantization cache across a group(g, 1) */
    int qx_n, qx_keep, qx_no_mid;
    int coop_wide;               /* the smallest token count that uses the wide-tile tensor-core kernel (mm_coopw) */
    int ex_mm4, hc_fuse, res_fuse, spin_wait, mm_sub32, norm_sub32, route_sub32, nl_sub32, qkprep_sub32, delta_sub32, attngqa_sub32, inkattn_sub32, lut_sub32, vk_lut_gemm;   /* subgroup-32 + kernel toggles */
    uint32_t subgroup_size, subgroup_min, subgroup_max;   /* Task 4.6.3 audit: the subgroup size the shaders get, and the VK_EXT_subgroup_size_control range */
    int coop_rss, sub32_rss;     /* required 32-lane full subgroups (VK_EXT_subgroup_size_control) */
    uint16_t coop_m, coop_n, coop_k; /* Wave C2.1: dynamically queried VkCooperativeMatrixPropertiesKHR tile */
    int fmoe_on;                 /* Wave C2.2: fused SwiGLU/GeGLU + Q8Act MoE & MLP path */
    VkDeviceSize vram;
    GLayer L[MAX_LAYERS];
    struct { const char *name; int width; size_t off; } trace_taps[16];
    int stage_count;
    size_t stage_end;
    Buf scratch, io, stage;
    Addr s[S_N];
    /* Wave ML2: Hot-swappable runtime LoRA weights & scratch (independent of base weights/ws_lend) */
    Buf lora_wbuf, lora_sbuf;
    Addr lora_r, lora_y;
    int lora_n, lora_active;
    uint32_t lora_gen;
    float lora_scale[4];
    GLoraMod *lora_slot;         /* [4 * MAX_LAYERS * GPU_LORA_ROLES] when lora_n > 0 */
    /* Wave ML4: Hot-swappable runtime control vector buffer */
    Buf cvec_dyn;
    /* M1.2b: workspace-to-expert-cache lending (prefill scratch + xg aliased over top of pool_gu) */
    int ws_lend, ws_perm, ws_mode, ws_dirty;
    Buf scratch_dec, scratch_pre;
    Addr s_dec[S_N], s_pre[S_N];
    size_t qx_cap_dec, qx_cap_pre;
    VkDeviceSize pool_gu_bytes;   /* logical pool_gu bytes excluding aliased workspace tail */
    size_t io_pli_off, io_rp_off, io_x_off, io_topi_off, io_topw_off, io_cp_off, io_cap_off, io_idx_off, io_w2_off, io_layer_stride;
    /* M1.1 / C3.1: 3-tier composable virtual KV (VRAM -> Tier-2 RAM -> Tier-3 Async NVMe) */
    int vkv_max, vkv_on, vkv_active, vkv_ret_cap, vkv_hot_cap, vkv_hot_base, vkv_refresh, vkv_upload_pending;
    char vkv_dir[1024];
    size_t io_vkv_q_off, io_vkv_q_stride, io_vkv_fl_off, io_vkv_fl_stride;
    Buf vkv_stage;
    uint64_t vkv_ram_cap_bytes, vkv_ram_used_bytes, vkv_ram_clock;
    uint64_t vkv_spills, vkv_ram_hits, vkv_nvme_hits, vkv_async_writes;
    int vkv_async_on;
    void *vkv_ram_slots;          /* VkvRamSlot* */
    int vkv_ram_n, vkv_ram_cap;
    void *vkv_io_mgr;             /* VkvAsyncMgr* */
    /* hot-expert cache: a pool of expert slots (gate+up and down of one routed expert of any layer) in GPU memory.
       The matrix kernel finds an expert's rows by slot number, so a pool behaves like a "virtual layer" of experts. */
    int pool_n, pool_used;               /* slots (one more, zero-filled, absorbs the uses that miss), slots in use */
    Buf pool_gu, pool_dn; GMat pgu, pdn; int pool_tg, pool_td;   /* the types of the cached gate_up and down matrices */
    int16_t *pool_where; int32_t *pool_key; uint32_t *pool_heat; uint8_t *pool_seen;   /* (layer*E+e) -> slot; slot -> key; uses; seen */
    uint32_t *pool_last; uint8_t *pool_class; /* Wave C2.3: Class-LRU (0=probation, 1=protected) & last hit step */
    int *cand, ncand; long steps, hits, uses, promos; uint8_t *ptmp; uint8_t *cpuflag;
    uint64_t ec_hash; int ec_nl, ec_ne, ec_restored, ec_active;
    /* replacement policy of the decoding steps (VKLLM_EC_POLICY=0: the old one, ec_pol 0): a missed expert takes the
       coldest slot when its heat > ec_hmul x the coldest one's + ec_hadd (new 1x + 1, old 2x + 2), at most ec_bud per step
       when the cache is full (new 16, old 4), heats halve every ec_halve steps (new 64, old 256); the prompt refill adds
       ec_rw x its share of the prompt's choices (new 16, old 128).
       Chosen by replaying recorded router choices (VKLLM_EC_PROF=3). Measured, distinct missed experts per decoding
       layer step (RTX 4060, 400-token answers): Qwen4-35B 7.50 -> 5.98 and 6.47 -> 5.26, MiniCPM5-15B 3.55 -> 1.88.
       It needs the side queue: with synchronous copies its ~4x more copies cost about what the hits save. */
    int ec_pol, ec_hmul, ec_hadd, ec_bud, ec_halve; double ec_rw;
    /* side queue (needs a copy-only queue, tq; VKLLM_EC_ASYNC=0 or VKLLM_EC_DMA=0: off, the old synchronous copies
       after each step): pool_promote only picks the experts and their slots (pool_where -2 = on its way). In the next
       step each MoE layer lays out up to ec_pl of them into xstage while the GPU runs up to the router (the CPU is idle
       there) and hands their copies to tq, which runs them beside the computing. The step's end waits for tq (long done
       by then) and the experts are usable from the step after: which expert is where, when, depends only on the
       router's choices, never on timings. pq_sub: queue entries (from pq_head) whose copies were handed to tq;
       pq_xs / pq_tc: xstage slots / tcmd buffers used in this step; tsem_wait: the next compute submit waits on tsem. */
    int ec_async, ec_nb, ec_pl, *pq_key, *pq_slot, pq_n, pq_head, pq_cap, pq_sub, pq_xs, pq_tc, pq_fenced; long pq_done;   /* ec_pl: VKLLM_EC_PL */
    int tqfam, tsem_wait, buf_conc;   /* buf_conc: buf_create makes buffers both queues use (cache, xstage) */
    VkQueue tq; VkCommandPool tpool; VkCommandBuffer tcmd[TQ_N]; VkFence tfence; VkSemaphore tsem;
    int xp_async, xt_cur, xt_used;    /* grouped prefill: its xstage->cache copies run on the copy queue too (VKLLM_XP_ASYNC) */
    /* per-layer handoff: the copy queue signals xs[layer], the layer's split submit waits it; one semaphore per
       layer, because a binary semaphore cannot be re-signaled while its previous wait is still pending */
    VkSemaphore xs[TQ_N], xsem_wait; VkCommandBuffer xtcmd[2]; VkFence xfence[2];   /* transfer buffers are reused after their fence */
    /* VKLLM_EC_PROF=1: where a decoding step's MoE time goes (seconds) and the hits per layer (steps of up to 8 rows);
       2: also the hit rate of each layer; 3: also the router's choices to ec_trace.txt (for replaying policies) */
    int ec_prof; double ec_tw1, ec_tcpu, ec_tw2, ec_tpro; long ec_lay, ec_allhit, ec_dmiss, ec_dhit; long *ec_lhit, *ec_luse;
    int ec_cur; double ec_hc[2][48], ec_hw[2][48]; long ec_hn[2][48];   /* by copy in the step (0/1) and distinct missed experts: CPU time, wait after, count */
    /* prompt-informed refill: how often the prompt chose each (layer, expert). Before the first decoding step the
       experts it used most (and the ones the prefill lent out, see below) go into the cache, so decoding starts warm. */
    uint32_t *pc; long pc_tok; int pc_pending, refill_max; long refilled;
    /* grouped expert prefill: in prompt chunks of xp_T or more rows the routed experts run on the GPU, one matrix
       product per expert over all the rows that chose it. Experts the cache lacks are streamed into the top xp_n slots
       of the cache, which decoding lends to the prefill (xp_lent) and gets back, refilled, before the first decoding step,
       or, while the cache has free slots, into those (xp_keep, below). */
    int xp_on, xp_T, xp_lo, xp_n, xp_min, xp_fixed, xp_lent, xp_lent_lo, xp_prep;
    int xp_min_opt;                              /* gpu_moe_min: 0 = XP_MIN_DEFAULT, N = fixed cutoff, -1 = tuned from timings */
    int xp_bal;                                  /* VKLLM_XP_BAL=N (experiment): stream while fixed estimates balance; N = one copy's cost in CPU rows */
    Buf xstage, xg; int xcap;                    /* host-visible staging for xcap whole experts (non-UMA); xg: rows in expert order */
    VkDeviceSize xs_off[2][3];                   /* in xstage: data / scales / minimums parts of gate_up and down */
    int *xcnt, *xstart, *xfill, *xperm, *xslot, *xlist, *xkeys, *xslots; VkBufferCopy *xreg;
    long xp_layers, xp_streamed, xp_gpu_uses, xp_cpu_uses, xp_wave_layers; double xp_tsplit, xp_tuse;   /* seconds to stage one expert / to run one use on the CPU */
    /* xp_ahead: while the GPU runs a layer up to its router, the CPU lays out into xstage the experts the previous
       chunk streamed for that layer (xpred: per layer, by rows; xs_key: what staging slot p holds, xs_npre slots);
       xs_busy: copies out of xstage are recorded but not yet finished, so it must not be written */
    int xp_ahead, *xpred, *xpred_n, *xs_key, *xs_src, *xs_mk, *xs_ms, xs_npre, xs_busy; uint8_t *xs_used; long xp_pre, xp_prehit;
    /* xp_keep (VKLLM_XP_KEEP=0: off): a streamed expert goes into a free cache slot (below xp_lo) instead of a lent one,
       at most xp_kq per layer in one prompt (xp_kept), so the prompt's later chunks find it there (all its rows then run
       on the GPU, with no copy) and the refill before the answer has less to copy; xp_ncl: layers that use the cache.
       Qwen4-35B 2K prompt on an empty cache: 6005 -> 3625 experts copied, first answer step ~320 -> ~90 ms. */
    int xp_keep, xp_kq, xp_ncl, *xp_kept; long xp_kept_n;
    double xt_ahead, xt_w1, xt_lay, xt_cpu, xt_w2, xt_gcopy, xt_gexp;   /* VKLLM_XP_PROF: seconds in the parts of the grouped prefill layers */
    VkQueryPool xqp; int xprof2;
    /* elastic key/value cache: kv_cap positions are allocated (kv_start at first) and grow when the conversation does.
       vram_used / vram_limit: what the plan has in GPU memory now / may have; the cache gives memory back when needed. */
    int po, po_sync;              /* gpu_prefill_only: on, and the last position whose state the GPU holds (see gpu_po_sync) */
    int kv_start, kv_cap; VkDeviceSize vram_used, vram_limit;
    VkDeviceSize optional_pool_bytes;
    int bound, defer;            /* defer: no barrier after a dispatch (a group of independent dispatches; see group()) */
    double t_wait, t_cpu; long nsync;
    int traffic;
    int compute_pending, transfer_pending, joined_transfer;
    uint64_t upload_requested, io_in, io_out, submits, side_submits, submit_fail, waits, wait_fail;
    double submit_s, fence_s;
    uint32_t *heat; long heat_total;   /* VKLLM_GPU_PHASES: how often each (layer, expert) was chosen while decoding */
    int dbg; double pt[4], pk[PL_COUNT]; long pn, pkn[PL_COUNT];
    /* Modes 3 and 4 measure intervals between GPU dispatch boundaries. */
    VkQueryPool qp; double tsper; uint64_t tsmask;
    int nq, phase_record, phase_truncated, phase_active;
    uint8_t qpl[4096]; int64_t qsz[4096];
    long phase_forwards, phase_samples, phase_dropped, phase_eligible;
    double mmt[16]; long mmn[16];   /* mm time by matrix size class (log2 of KB) */      /* VKLLM_GPU_PHASES=1: GPU time by phase (DeltaNet, attention, router+experts, rest) */   /* --profile: GPU waits, CPU expert time, CPU round trips */
    /* staged uploads */
    VkDeviceSize stage_used; int ncopies; struct { VkBuffer dst; VkDeviceSize src, off, n; } copies[256];
    /* work to do before the next run */
    int reset_pending; int nrestore; struct { int layer, snap; } restore[MAX_LAYERS];
    GpuGraph *m; int first, last;
    struct GInk *ink;            /* Inkling-2 (see the end of this file) */
    struct GDf *dfg;             /* the DFlash draft in GPU memory (see the end of this file) */
    VkDeviceSize df_need; int df_force, df_fit;   /* what the draft needs, placed before the layers, it fits (gpu_df_want / gpu_plan) */
    VkDeviceSize dev_alloc;      /* device-local memory held by all buffers */
    struct GHead *hd;            /* the output head in GPU memory (see the end of this file) */
    struct GpuNLFull *nl;        /* full 52-layer Nemotron-3.5-Lightning Vulkan engine */
    int op_private, nl_rows, nl_cols, op_failed, op_in_flight;
    VkDeviceSize nv_scales, nv_lut; /* offsets in op_weights, zero for expanded F32 */
    Buf op_weights, op_upload, op_io, op_work_buf;
    int op_context;
    const void *op_weight_key;
    size_t op_weight_count;
    int op_weight_format;
    int replay; Addr dyn;        /* replay recorded decode steps (see run_replay); dyn: while one is recorded, where slot0 is read */
    struct GRep *rep; long rep_steps, rep_records;
    int self_draft, self_draft_k, self_draft_passes, self_pool_dirty;
    VkDeviceSize self_pool_bytes;
};

/* ------------------------------------------------------------------ helpers */
static int find_mem(Gpu *g, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < g->mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (g->mp.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}
_Static_assert(VK_MAX_MEMORY_HEAPS <= GPU_MAX_HEAPS && VK_MAX_MEMORY_TYPES <= GPU_MAX_TYPES,
               "GpuSnapshot must cover every Vulkan heap and memory type");
_Static_assert(MAX_LAYERS <= 256, "expand the snapshot expert mask");

/* Charge exactly one owner per VkDeviceMemory, including the transient overlap
   during KV replacement. Never count subranges, mapped views or aliases. */
static void account_buffer(Gpu *g, const Buf *b, int add) {
    GpuSnapshot *s = &g->evidence;
    if (!s->accounting_valid) return;
    uint32_t ti = b->type_index, heap = g->mp.memoryTypes[ti].heapIndex;
    VkMemoryPropertyFlags flags = g->mp.memoryTypes[ti].propertyFlags;
    uint64_t local = flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? b->reserved : 0;
    uint64_t visible = flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? b->reserved : 0;
    GpuAllocation *groups[] = { &s->total, &s->role[b->role], &s->heaps[heap].owned };
    uint64_t *typed = &s->types[ti].reserved;
    /* Each component is a subset of total and requested <= size <= reserved. */
    if (add && (b->requested > b->size || b->size > b->reserved ||
                UINT64_MAX - s->total.reserved < b->reserved || s->total.count == UINT64_MAX)) {
        s->accounting_valid = 0;
        return;
    }
    int peak = add && s->total.reserved + b->reserved > s->total.peak_reserved;
    for (unsigned i = 0; i < sizeof groups / sizeof groups[0]; i++) {
        GpuAllocation *a = groups[i];
        if (add) {
            a->requested += b->requested;
            a->buffer += b->size;
            a->reserved += b->reserved;
            a->device_local += local;
            a->host_visible += visible;
            a->count++;
            if (a->reserved > a->peak_reserved) a->peak_reserved = a->reserved;
        } else {
            if (!a->count || a->requested < b->requested || a->buffer < b->size ||
                a->reserved < b->reserved || *typed < b->reserved ||
                a->device_local < local || a->host_visible < visible) {
                s->accounting_valid = 0;
                return;
            }
            a->requested -= b->requested;
            a->buffer -= b->size;
            a->reserved -= b->reserved;
            a->device_local -= local;
            a->host_visible -= visible;
            a->count--;
        }
    }
    if (add) *typed += b->reserved;
    else *typed -= b->reserved;
    if (peak) for (int i = 0; i < GPU_MEM_ROLE_COUNT; i++) s->at_peak[i] = s->role[i].reserved;
}

static int gpu_fault(Gpu *g, VkResult r, const char *where);
static VkResult allocation_result(Gpu *g, VkResult r) {
    /* Ordinary allocation pressure may be recoverable by shrinking the pool. */
    if (r == VK_ERROR_DEVICE_LOST) gpu_fault(g, r, "buffer allocation");
    return r;
}
static uint64_t g_vk_live_allocs = 0;
static uint64_t g_vk_live_bytes  = 0;

int gpu_live_alloc_stats(uint64_t *live_allocs, uint64_t *live_bytes, uint64_t *driver_usage_bytes, int device_idx) {
    if (live_allocs) *live_allocs = __atomic_load_n(&g_vk_live_allocs, __ATOMIC_SEQ_CST);
    if (live_bytes)  *live_bytes  = __atomic_load_n(&g_vk_live_bytes,  __ATOMIC_SEQ_CST);
    if (driver_usage_bytes) {
        *driver_usage_bytes = 0;
        Gpu *tmp = gpu_open(device_idx);
        if (tmp) {
            GpuSnapshot sn;
            if (gpu_snapshot(tmp, &sn) == GPU_SNAPSHOT_OK) {
                uint64_t best = 0;
                for (uint32_t i = 0; i < sn.heap_count && i < GPU_MAX_HEAPS; i++) {
                    if (sn.heaps[i].classification == GPU_HEAP_DEDICATED && sn.heaps[i].usage > best)
                        best = sn.heaps[i].usage;
                }
                *driver_usage_bytes = best;
            }
            gpu_close(tmp);
        }
    }
    return 0;
}

static int buf_create_impl(Gpu *g, GpuMemoryRole role, Buf *b, VkDeviceSize size, int host) {
    if (gpu_failed(g)) return -1;
    memset(b, 0, sizeof *b);
    b->requested = size;
    b->role = role;
    if (size == 0) size = 256;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    uint32_t fams[2] = {g->qfam, (uint32_t)g->tqfam};
    if (g->buf_conc && g->tqfam >= 0) { bi.sharingMode = VK_SHARING_MODE_CONCURRENT; bi.queueFamilyIndexCount = 2; bi.pQueueFamilyIndices = fams; }
    if (allocation_result(g, vkCreateBuffer(g->dev, &bi, NULL, &b->buf)) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g->dev, b->buf, &req);
    int ti = -1;
    /* host 2: memory the CPU reads back (a discrete GPU's results); prefer the CPU-cached kind: plain reads from the
       uncached (write-combined) kind ran at ~0.3 GB/s on an RTX 4060 + i9-14900KF */
    if (host == 2 && !g->uma) ti = find_mem(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (host && ti < 0) ti = find_mem(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                       (g->uma ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0));
    if (host && ti < 0) ti = find_mem(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!host) ti = find_mem(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ti < 0) { vkDestroyBuffer(g->dev, b->buf, NULL); b->buf = VK_NULL_HANDLE; return -1; }
    VkMemoryAllocateFlagsInfo fi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
    ai.allocationSize = req.size; ai.memoryTypeIndex = (uint32_t)ti;
    if (allocation_result(g, vkAllocateMemory(g->dev, &ai, NULL, &b->mem)) != VK_SUCCESS) { vkDestroyBuffer(g->dev, b->buf, NULL); b->buf = VK_NULL_HANDLE; return -1; }
    __atomic_fetch_add(&g_vk_live_allocs, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_vk_live_bytes, (uint64_t)ai.allocationSize, __ATOMIC_RELAXED);
    b->size = size;
    b->reserved = ai.allocationSize;
    b->type_index = ai.memoryTypeIndex;
    account_buffer(g, b, 1);
    if (allocation_result(g, vkBindBufferMemory(g->dev, b->buf, b->mem, 0)) != VK_SUCCESS) goto fail;
    if (g->mp.memoryTypes[ti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { b->dl = req.size; g->dev_alloc += req.size; }
    if (g->mp.memoryTypes[ti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (allocation_result(g, vkMapMemory(g->dev, b->mem, 0, VK_WHOLE_SIZE, 0, (void **)&b->map)) != VK_SUCCESS) {
            b->map = NULL;
            if (host || gpu_failed(g)) goto fail;
        }
    }
    VkBufferDeviceAddressInfo dai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = b->buf;
    b->addr = vkGetBufferDeviceAddress(g->dev, &dai);
    if (!b->addr) goto fail;
    return 0;
fail:
    account_buffer(g, b, 0);
    g->dev_alloc -= b->dl;
    vkDestroyBuffer(g->dev, b->buf, NULL);
    vkFreeMemory(g->dev, b->mem, NULL);
    __atomic_fetch_sub(&g_vk_live_allocs, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_sub(&g_vk_live_bytes, (uint64_t)b->reserved, __ATOMIC_RELAXED);
    memset(b, 0, sizeof *b);
    return -1;
}
static int buf_create(Gpu *g, GpuMemoryRole role, Buf *b, VkDeviceSize size, int host) {
    if (!buf_create_impl(g, role, b, size, host)) return 0;
    if (g->evidence.buffer_failures != UINT64_MAX) g->evidence.buffer_failures++;
    memset(b, 0, sizeof *b);
    return -1;
}
static void buf_free(Gpu *g, Buf *b) {
    if (g->op_in_flight) return;
    if (b->mem && !b->aliased) account_buffer(g, b, 0);
    if (!b->aliased) g->dev_alloc -= b->dl;
    if (b->buf) vkDestroyBuffer(g->dev, b->buf, NULL);
    if (b->mem && !b->aliased) {
        vkFreeMemory(g->dev, b->mem, NULL);
        __atomic_fetch_sub(&g_vk_live_allocs, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_sub(&g_vk_live_bytes, (uint64_t)b->reserved, __ATOMIC_RELAXED);
    }
    memset(b, 0, sizeof *b);
}
static int buf_alias(Gpu *g, const Buf *owner, VkDeviceSize offset, VkDeviceSize size, Buf *out) {
    if (gpu_failed(g) || !owner || !owner->mem) return -1;
    memset(out, 0, sizeof *out);
    if (size == 0) size = 256;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (allocation_result(g, vkCreateBuffer(g->dev, &bi, NULL, &out->buf)) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g->dev, out->buf, &req);
    VkDeviceSize align = req.alignment > 256 ? req.alignment : 256;
    if ((offset & (align - 1)) != 0 || offset + req.size > owner->reserved || !(req.memoryTypeBits & (1u << owner->type_index))) {
        vkDestroyBuffer(g->dev, out->buf, NULL);
        memset(out, 0, sizeof *out);
        return -1;
    }
    if (allocation_result(g, vkBindBufferMemory(g->dev, out->buf, owner->mem, offset)) != VK_SUCCESS) {
        vkDestroyBuffer(g->dev, out->buf, NULL);
        memset(out, 0, sizeof *out);
        return -1;
    }
    VkBufferDeviceAddressInfo dai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = out->buf;
    out->addr = vkGetBufferDeviceAddress(g->dev, &dai);
    if (!out->addr) {
        vkDestroyBuffer(g->dev, out->buf, NULL);
        memset(out, 0, sizeof *out);
        return -1;
    }
    out->mem = owner->mem;
    out->size = size;
    out->type_index = owner->type_index;
    out->aliased = 1;
    return 0;
}
/* the io exchange area (hidden state, router choice, CPU experts' sums): the CPU reads megabytes of it back per prompt
   chunk and layer (16 ms per 512-row MoE layer from uncached memory, ~2.5 s of a 2K prompt on Qwen4-35B), so it goes into
   CPU-cached memory where there is some; VKLLM_IO_CACHED=0 keeps the old kind */
static int io_host(void) {
    const char *e = env_get("IO_CACHED");
    return e && atoi(e) == 0 ? 1 : 2;
}
/* Optional host timings. No new synchronization. A replay submits previously
   recorded copies, so count I/O command bytes at recording time separately. */
/* All queues have one serialized owner. A failed wait is not permission to
   free mapped buffers. Retain an ambiguous device and block repeated opens. */
static atomic_int op_quarantined;
#define GPU_WAIT_NS (UINT64_C(30) * 1000000000)
int gpu_failed(const Gpu *g) { return g && (g->op_failed || g->op_in_flight || g->evidence.device_lost); }
static int gpu_fault(Gpu *g, VkResult r, const char *where) {
    if (r == VK_SUCCESS) return 0;
    if (r == VK_ERROR_DEVICE_LOST) g->evidence.device_lost = 1;
    if (!g->op_failed) {
        g->evidence.failure_result = (int32_t)r;
        fprintf(stderr, "gpu: %s failed (%d). Discard this request and reload the model%s.\n",
                where, (int)r, g->evidence.device_lost ? " after restoring the device" : "");
    }
    g->op_failed = 1;
    if (!g->evidence.device_lost && (g->compute_pending || g->transfer_pending)) {
        g->op_in_flight = 1;
        atomic_store(&op_quarantined, 1);
        fprintf(stderr, "gpu: completion unknown. Restart the process before using Vulkan again.\n");
    }
    return -1;
}
static inline VkResult submit_one(Gpu *g, VkQueue q, const VkSubmitInfo *si, VkFence fence) {
    double t = g->traffic ? now_sec() : 0;
    VkResult r = vkQueueSubmit(q, 1, si, fence);
    if (g->traffic) {
        g->submit_s += now_sec() - t;
        ++g->submits;
        if (q != g->queue) ++g->side_submits;
    }
    if (r != VK_SUCCESS) { ++g->submit_fail; gpu_fault(g,r,"queue submission"); }
    else if (q == g->queue) {
        g->compute_pending = 1;
        g->joined_transfer = si->waitSemaphoreCount != 0;
    } else g->transfer_pending = 1;
    return r;
}
static inline VkResult wait_one(Gpu *g, VkFence fence) {
    double t = g->traffic ? now_sec() : 0;
    VkResult r = VK_NOT_READY;
    if (g->spin_wait > 0 && vkGetFenceStatus) {
        for (int i = 0; i < g->spin_wait; i++) {
            r = vkGetFenceStatus(g->dev, fence);
            if (r != VK_NOT_READY) break;
            vk_cpu_pause();
        }
    }
    if (r == VK_NOT_READY) r = vkWaitForFences(g->dev, 1, &fence, VK_TRUE, GPU_WAIT_NS);
    if (g->traffic) { g->fence_s += now_sec() - t; ++g->waits; }
    if (r != VK_SUCCESS) { ++g->wait_fail; gpu_fault(g,r,r == VK_TIMEOUT ? "30 s fence timeout" : "fence wait"); }
    else if (fence == g->fence) {
        g->compute_pending = 0;
        if (g->joined_transfer && !g->pq_tc) g->transfer_pending = 0;
    } else if (fence == g->tfence || fence == g->xfence[0] || fence == g->xfence[1]) g->transfer_pending = 0;
    return r;
}
static inline void record_buffer_copy(Gpu *g, uint64_t *bytes, VkBuffer src, VkBuffer dst,
                                  uint32_t count, const VkBufferCopy *region) {
    if (g->traffic) {
        for (uint32_t i = 0; i < count; ++i)
            *bytes = region[i].size > UINT64_MAX - *bytes ? UINT64_MAX : *bytes + region[i].size;
    }
    vkCmdCopyBuffer(g->cmd, src, dst, count, region);
}
static inline void record_io_copy(Gpu *g, int to_device, VkBuffer src, VkBuffer dst,
                                  uint32_t count, const VkBufferCopy *region) {
    record_buffer_copy(g, to_device ? &g->io_in : &g->io_out, src, dst, count, region);
}
static void phase_begin(Gpu *g) {
    vkCmdResetQueryPool(g->cmd, g->qp, 0, 4096);
    vkCmdWriteTimestamp(g->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->qp, 0);
    g->phase_truncated = 0;
    g->nq = 1;
}
static void phase_setup(Gpu *g) {
    g->dbg = env_get("GPU_PHASES") ? atoi(env_get("GPU_PHASES")) : 0;
    if (g->dbg != 3 && g->dbg != 4) return;
    VkQueueFamilyProperties qf[32];
    uint32_t n = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &n, qf);
    unsigned bits = g->qfam < n ? qf[g->qfam].timestampValidBits : 0;
    if (!bits || bits > 64 || !(g->props.limits.timestampPeriod > 0)) return;
    g->tsmask = UINT64_MAX >> (64 - bits);
    g->tsper = g->props.limits.timestampPeriod;
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 4096;
    VkResult r = vkCreateQueryPool(g->dev, &qi, NULL, &g->qp);
    if (r != VK_SUCCESS) g->qp = VK_NULL_HANDLE;
    if (r == VK_ERROR_DEVICE_LOST) gpu_fault(g, r, "timestamp pool");
}
static int cmd_begin(Gpu *g) {
    if (gpu_failed(g)) return -1;
    if (gpu_fault(g, vkResetCommandBuffer(g->cmd, 0), "vkResetCommandBuffer")) return -1;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (gpu_fault(g, vkBeginCommandBuffer(g->cmd, &bi), "vkBeginCommandBuffer")) return -1;
    g->bound = -1;
    g->qx_n = 0; g->qx_used = 0; g->qx_keep = 0; g->qx_no_mid = 0;
    if (g->dbg == 3 && g->qp && g->phase_active) phase_begin(g);
    return 0;
}
static int cmd_submit(Gpu *g) {   /* start the GPU on what was recorded; cmd_wait() finishes it */

    if (gpu_fault(g, vkEndCommandBuffer(g->cmd), "vkEndCommandBuffer")) return -1;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cmd;
    VkSemaphore wsems[2];
    VkPipelineStageFlags wst[2];
    int nws = 0;
    if (g->tsem_wait) { wsems[nws] = g->tsem; wst[nws++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; g->tsem_wait = 0; }
    if (g->xsem_wait) { wsems[nws] = g->xsem_wait; wst[nws++] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; g->xsem_wait = VK_NULL_HANDLE; }
    if (nws) { si.waitSemaphoreCount = (uint32_t)nws; si.pWaitSemaphores = wsems; si.pWaitDstStageMask = wst; }
    if (gpu_fault(g, vkResetFences(g->dev, 1, &g->fence), "vkResetFences")) return -1;
    int failed = submit_one(g, g->queue, &si, g->fence) != VK_SUCCESS;

    return failed ? -1 : 0;
}
static int phase_collect(Gpu *g) {
    if (g->nq > 1) {
        uint64_t ts[4096];
        VkResult qr = vkGetQueryPoolResults(g->dev, g->qp, 0, (uint32_t)g->nq, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT);
        if (qr != VK_SUCCESS || g->phase_truncated) {
            ++g->phase_dropped;
            return qr == VK_ERROR_DEVICE_LOST ? gpu_fault(g,qr,"timestamp query") : 1;
        }
        for (int i = 1; i < g->nq; i++) {
            double dt = (double)((ts[i] - ts[i - 1]) & g->tsmask) * g->tsper * 1e-9;
            g->pk[g->qpl[i]] += dt; g->pkn[g->qpl[i]]++;
            if (g->qpl[i] == PL_MM || g->qpl[i] == PL_MM4 || g->qpl[i] == PL_MMC || g->qpl[i] == PL_MMCW || g->qpl[i] == PL_KDECODE || g->qpl[i] == PL_KFAST || g->qpl[i] == PL_KPREFILL || g->qpl[i] == PL_MMDP4A || g->qpl[i] == PL_LUT_GEMV) {
                int c = 0; for (int64_t kb = g->qsz[i] / 1024; kb > 1 && c < 15; kb >>= 1) c++;
                g->mmt[c] += dt; g->mmn[c]++;
            }
        }
        ++g->phase_samples;
    }
    return g->nq > 1 ? 0 : 1;
}
static int cmd_wait(Gpu *g) {
    if (wait_one(g, g->fence) != VK_SUCCESS) return -1;
    g->xs_busy = 0;   /* everything recorded before the last submit is done, copies out of xstage included */
    if (g->dbg == 3 && g->qp && g->phase_active) {
        int r = phase_collect(g);
        g->nq = 0;
        return r < 0 ? -1 : 0;
    }
    return 0;
}
static int cmd_submit_wait(Gpu *g) { return cmd_submit(g) ? -1 : cmd_wait(g); }
static void barrier(Gpu *g) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(g->cmd, st, st, 0, 1, &mb, 0, NULL, 0, NULL);
    if (!g->defer && !g->qx_keep) { g->qx_n = 0; g->qx_used = 0; }
}
typedef struct { Addr w, sc, x, y, idx, m; int32_t type, rows, cols; } PcMMHead;   /* the start of PcMM (debug timing) */
static void dispatch(Gpu *g, int pl, const void *pc, uint32_t size, uint32_t x, uint32_t y) {
    if (x == 0 || y == 0) return;
    if (g->bound != pl) { vkCmdBindPipeline(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe[pl]); g->bound = pl; }
    vkCmdPushConstants(g->cmd, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, pc);
    vkCmdDispatch(g->cmd, x, y, 1);
    if (!g->defer) barrier(g);
    if (g->qp && ((g->dbg == 3 && g->phase_active) || g->phase_record)) {
        if (g->nq >= 4096) g->phase_truncated = 1;
        else {
            vkCmdWriteTimestamp(g->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->qp, (uint32_t)g->nq);
            g->qpl[g->nq] = (uint8_t)pl;
            g->qsz[g->nq] = (pl == PL_MM || pl == PL_MM4 || pl == PL_MMC || pl == PL_MMCW || pl == PL_KDECODE || pl == PL_KFAST || pl == PL_KPREFILL || pl == PL_MMDP4A || pl == PL_LUT_GEMV)
                ? ((const PcMMHead *)pc)->rows * (int64_t)((const PcMMHead *)pc)->cols / 2 : 0;
            g->nq++;
        }
    }
    if (g->dbg == 2 && (g->phase_active || g->ink)) {   /* time each dispatch's submit and fence wait */
        double t = now_sec();
        if (cmd_submit_wait(g)) return;
        g->pk[pl] += now_sec() - t; g->pkn[pl]++;
        if (cmd_begin(g)) return;
    }
}
/* Dispatches between group(g, 1) and group(g, 0) must not read each other's results: they run overlapped
   (the small kernels of one decode step cannot fill the GPU alone) and one barrier follows the group. */
static void group(Gpu *g, int begin) {
    g->defer = begin;
    if (!begin) barrier(g);
}

/* ------------------------------------------------------------------ device setup */
static int probe_setup_error(VkResult r) {
    if (r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY) return GPU_PROBE_ALLOCATION;
    if (r == VK_ERROR_INCOMPATIBLE_DRIVER || r == VK_ERROR_FEATURE_NOT_PRESENT || r == VK_ERROR_EXTENSION_NOT_PRESENT)
        return GPU_PROBE_UNSUPPORTED;
    return GPU_PROBE_SETUP;
}
#ifdef __APPLE__
/* The loader may hide portability devices until the instance opts in.
   A direct MoltenVK ICD need not expose the loader extension. */
static int apple_extension(VkPhysicalDevice pd, const char *name) {
    PFN_vkEnumerateInstanceExtensionProperties enumerate = NULL;
    if (!pd) {
        enumerate = (PFN_vkEnumerateInstanceExtensionProperties)
            vkGetInstanceProcAddr_(VK_NULL_HANDLE,"vkEnumerateInstanceExtensionProperties");
        if (!enumerate) return -1;
    } else if (!vkEnumerateDeviceExtensionProperties) return -1;
    uint32_t n = 0;
    VkResult r = pd ? vkEnumerateDeviceExtensionProperties(pd,NULL,&n,NULL) : enumerate(NULL,&n,NULL);
    if (r != VK_SUCCESS || n > 1024) return -1;
    if (!n) return 0;
    VkExtensionProperties *props = calloc(n,sizeof *props);
    if (!props) return -1;
    uint32_t cap=n;
    r = pd ? vkEnumerateDeviceExtensionProperties(pd,NULL,&n,props) : enumerate(NULL,&n,props);
    int found = r==VK_SUCCESS && n<=cap ? 0 : -1;
    for (uint32_t i=0; !found && i<n; i++)
        if (!strncmp(props[i].extensionName,name,VK_MAX_EXTENSION_NAME_SIZE)) found=1;
    free(props);
    return found;
}
#endif

static VkInstance make_instance(int *probe) {
    if (vk_load_library()) return VK_NULL_HANDLE;
    uint32_t ver = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) {
        VkResult r = vkEnumerateInstanceVersion(&ver);
        if (r != VK_SUCCESS) { if (probe) *probe = probe_setup_error(r); return VK_NULL_HANDLE; }
    }
    if (ver < VK_API_VERSION_1_2) return VK_NULL_HANDLE;
    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "vkllm"; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
#ifdef __APPLE__
    const char *port = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    int enumerate_portability = apple_extension(VK_NULL_HANDLE,port);
    if (enumerate_portability<0) { if (probe) *probe=GPU_PROBE_SETUP; return VK_NULL_HANDLE; }
    if (enumerate_portability) {
        ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ci.enabledExtensionCount=1;
        ci.ppEnabledExtensionNames=&port;
    }
#endif
    VkInstance inst;
    VkResult r = vkCreateInstance(&ci, NULL, &inst);
    if (r != VK_SUCCESS) { if (probe) *probe = probe_setup_error(r); return VK_NULL_HANDLE; }
#define LOADI(f) f = (PFN_##f)vkGetInstanceProcAddr_(inst, #f);
    VK_INSTANCE(LOADI)
    return inst;
}
/* usable = Vulkan 1.2 with buffer device addresses and a compute queue */
static int usable(VkPhysicalDevice pd, uint32_t *qfam) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pd, &pr);
    if (pr.apiVersion < VK_API_VERSION_1_2) return 0;
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!f12.bufferDeviceAddress) return 0;
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
    VkQueueFamilyProperties qf[32];
    if (n > 32) n = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qf);
    for (uint32_t i = 0; i < n; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { *qfam = i; return 1; }
    return 0;
}
static const char *dev_kind(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "graphics card";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "software (CPU) - slow";
    default: return "other";
    }
}
static VkDeviceSize vram_limit_bytes(void) {
    const char *e = env_get("VRAM_LIMIT_MIB");
    if (!e || !*e) return 0;
    long long mib = strtoll(e, NULL, 10);
    if (mib < 64) return 0;
    if (mib > 1048576LL) mib = 1048576LL;
    return (VkDeviceSize)((uint64_t)mib << 20);
}
static VkDeviceSize vram_of(VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    VkDeviceSize best = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mp.memoryHeaps[i].size > best) best = mp.memoryHeaps[i].size;
    VkDeviceSize lim = vram_limit_bytes();
    if (lim && best > lim) best = lim;
    return best;
}

/* ------------------------------------------------------------------ Task 4.6.3 subgroup / iGPU audit
   The non-tensor-core matrix kernels (mm.comp, mm4.comp, mm_body.glsl) and the attention kernels
   use plain 128-thread workgroups: their lane math is on gl_LocalInvocationID, they carry no
   subgroup operation, so they work unchanged on Intel iGPUs (8/16/32-lane subgroups) and AMD
   wave64 parts. The only 32-lane assumption is the tensor-core shaders (mm_coop / mm_coopw /
   attn_coop: "one workgroup = 4 subgroups of 32 lanes"), so the host gates has_coop on
   subgroup size 32 - or on VK_EXT_subgroup_size_control being able to make 32-lane waves
   (the pipeline then requires full 32-lane subgroups). Everything below reports these facts. */
static const char *vendor_name(uint32_t id) {
    switch (id) {
    case 0x10DE: return "NVIDIA";
    case 0x8086: return "Intel";
    case 0x1002: return "AMD";
    case 0x13B5: return "Arm";
    case 0x5143: return "Qualcomm";
    case 0x1010: return "Imagination";
    default: return "other";
    }
}
/* subgroup size of a physical device + the driver name. sgmin/sgmax stay 0 unless
   VK_EXT_subgroup_size_control can set the size on compute stages. 0 = the query did not run. */
static void sg_query(VkPhysicalDevice p, uint32_t *sg, uint32_t *sgmin, uint32_t *sgmax, char *driver, size_t drvn) {
    *sg = 0; *sgmin = *sgmax = 0;
    if (driver && drvn) driver[0] = 0;
    if (!vkGetPhysicalDeviceProperties2) return;
    VkPhysicalDeviceSubgroupProperties sp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    sp.pNext = &dp;
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sp};
    vkGetPhysicalDeviceProperties2(p, &p2);
    *sg = sp.subgroupSize;
    if (driver && drvn) snprintf(driver, drvn, "%s", dp.driverName);
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(p, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    vkEnumerateDeviceExtensionProperties(p, NULL, &ne, ep);
    int has = 0;
    for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) has = 1;
    free(ep);
    if (has) {
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sc = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceSubgroupProperties sq = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &sc};
        VkPhysicalDeviceProperties2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sq};
        vkGetPhysicalDeviceProperties2(p, &q);
        if (sc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) { *sgmin = sc.minSubgroupSize; *sgmax = sc.maxSubgroupSize; }
    }
}
/* the chosen GPU's capability line for --auto (cached by gpu_probe / gpu_open). */
static struct { int set; uint32_t vendor; char driver[VK_MAX_DRIVER_NAME_SIZE]; uint32_t sg, sgmin, sgmax; } g_caps;
void gpu_print_caps(FILE *f) {
    if (!g_caps.set) return;
    fprintf(f, "    [vendor: %s", vendor_name(g_caps.vendor));
    if (g_caps.driver[0]) fprintf(f, ", driver \"%s\"", g_caps.driver);
    if (g_caps.sg) {
        if (g_caps.sgmin && g_caps.sgmax && (g_caps.sgmin != g_caps.sg || g_caps.sgmax != g_caps.sg))
            fprintf(f, ", subgroup size: %u (controllable %u-%u, VK_EXT_subgroup_size_control)", g_caps.sg, g_caps.sgmin, g_caps.sgmax);
        else if (g_caps.sg != 32)
            fprintf(f, ", subgroup size: %u (not 32: the 32-lane tensor-core path stays off; plain mm.comp kernels are used)", g_caps.sg);
        else
            fprintf(f, ", subgroup size: 32");
    } else fprintf(f, ", subgroup size: unknown");
    fprintf(f, "]\n");
}

/* Enumeration for an isolated child: require a complete result or report a
   failure, never silently remap a physical index or return a partial catalog. */
static int cap_string(char *dst, size_t dn, const char *src, size_t sn) {
    const char *end = (const char *)memchr(src, 0, sn);
    if (!end || (size_t)(end - src) >= dn) return 0;
    memcpy(dst, src, (size_t)(end - src) + 1);
    return 1;
}
static int catalog_device(VkPhysicalDevice p, GpuCatalogDevice *d, int *ordinal) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(p, &pr);
    if (!cap_string(d->name, sizeof d->name, pr.deviceName, sizeof pr.deviceName) || !d->name[0])
        return GPU_CATALOG_DRIVER_ERROR;
    d->vendor = pr.vendorID; d->product = pr.deviceID;
    d->api_version = pr.apiVersion; d->driver_version = pr.driverVersion;
    d->kind = (unsigned)pr.deviceType <= VK_PHYSICAL_DEVICE_TYPE_CPU ? (uint32_t)pr.deviceType : 0;
    uint32_t qfam = 0, nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(p, &nq, NULL);
    if (nq > 32) return GPU_CATALOG_LIMIT; /* usable()/gpu_open inspect at most 32 */
    d->usable_index = usable(p, &qfam) ? (*ordinal)++ : -1;
    /* Legacy Vulkan 1.0 physical devices can still be listed, not selected. */
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(p, &mp);
    if (mp.memoryHeapCount > VK_MAX_MEMORY_HEAPS) return GPU_CATALOG_DRIVER_ERROR;
    for (uint32_t j = 0; j < mp.memoryHeapCount; ++j)
        if ((mp.memoryHeaps[j].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mp.memoryHeaps[j].size > d->vram)
            d->vram = mp.memoryHeaps[j].size;
    { VkDeviceSize lim = vram_limit_bytes(); if (lim && d->vram > lim) d->vram = lim; }
    if (pr.apiVersion < VK_API_VERSION_1_1) return GPU_CATALOG_OK;
    uint32_t n = 0;
    VkResult vr = vkEnumerateDeviceExtensionProperties(p, NULL, &n, NULL);
    if (vr != VK_SUCCESS) return GPU_CATALOG_DRIVER_ERROR;
    if (n > 1024) return GPU_CATALOG_LIMIT;
    int budget = 0, subgroup_control = 0, coop = 0;
    if (n) {
        VkExtensionProperties *ep = calloc(n, sizeof *ep);
        if (!ep) return GPU_CATALOG_DRIVER_ERROR;
        uint32_t cap = n;
        vr = vkEnumerateDeviceExtensionProperties(p, NULL, &n, ep);
        if (vr != VK_SUCCESS || n > cap) { free(ep); return GPU_CATALOG_DRIVER_ERROR; }
        for (uint32_t j = 0; j < n; ++j) {
            if (!memchr(ep[j].extensionName, 0, sizeof ep[j].extensionName)) { free(ep); return GPU_CATALOG_DRIVER_ERROR; }
            budget |= !strcmp(ep[j].extensionName, "VK_EXT_memory_budget");
            subgroup_control |= !strcmp(ep[j].extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            coop |= !strcmp(ep[j].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        free(ep);
    }
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sg = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &id};
    VkPhysicalDeviceDriverProperties drv = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sc = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
    if (subgroup_control) id.pNext = &sc;
    if (pr.apiVersion >= VK_API_VERSION_1_2) { drv.pNext = id.pNext; id.pNext = &drv; }
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
    vkGetPhysicalDeviceProperties2(p, &p2);
    memcpy(d->uuid, id.deviceUUID, sizeof d->uuid);
    d->subgroup = sg.subgroupSize;
    if (sc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) {
        d->subgroup_min = sc.minSubgroupSize; d->subgroup_max = sc.maxSubgroupSize;
    }
    d->driver_id = (uint32_t)drv.driverID;
    if (!cap_string(d->driver, sizeof d->driver, drv.driverName, sizeof drv.driverName)) return GPU_CATALOG_DRIVER_ERROR;
    if (budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(p, &mp2);
        if (mp2.memoryProperties.memoryHeapCount > VK_MAX_MEMORY_HEAPS) return GPU_CATALOG_DRIVER_ERROR;
        for (uint32_t j = 0; j < mp2.memoryProperties.memoryHeapCount; ++j)
            if ((mp2.memoryProperties.memoryHeaps[j].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[j] > d->budget)
                d->budget = mb.heapBudget[j];
        { VkDeviceSize lim = vram_limit_bytes(); if (lim && d->budget > lim) d->budget = lim; }
    }
    if (coop) {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &cm};
        vkGetPhysicalDeviceFeatures2(p, &f); d->coop = !!cm.cooperativeMatrix; /* advertised, not validated */
    }
    return GPU_CATALOG_OK;
}
int gpu_catalog(GpuCatalog *out) {
    if (!out) return GPU_CATALOG_DRIVER_ERROR;
    memset(out, 0, sizeof *out);
    int rc = GPU_PROBE_UNSUPPORTED;
    VkInstance inst = make_instance(&rc);
    if (!inst) return rc == GPU_PROBE_UNSUPPORTED ? GPU_CATALOG_NO_BACKEND : GPU_CATALOG_DRIVER_ERROR;
    int status = GPU_CATALOG_DRIVER_ERROR, ordinal = 0;
    if (!vkDestroyInstance || !vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceProperties ||
        !vkGetPhysicalDeviceFeatures2 || !vkGetPhysicalDeviceProperties2 || !vkGetPhysicalDeviceQueueFamilyProperties ||
        !vkEnumerateDeviceExtensionProperties || !vkGetPhysicalDeviceMemoryProperties || !vkGetPhysicalDeviceMemoryProperties2)
        goto done;
    VkPhysicalDevice pd[GPU_CATALOG_MAX];
    uint32_t count = GPU_CATALOG_MAX;
    VkResult vr = vkEnumeratePhysicalDevices(inst, &count, pd);
    if (vr == VK_INCOMPLETE || count > GPU_CATALOG_MAX) { status = GPU_CATALOG_LIMIT; goto done; }
    if (vr != VK_SUCCESS) goto done;
    for (uint32_t i = 0; i < count; ++i) {
        out->dev[i].raw_index = (int)i;
        status = catalog_device(pd[i], &out->dev[i], &ordinal);
        if (status != GPU_CATALOG_OK) goto done;
    }
    out->count = (int)count; status = GPU_CATALOG_OK;
done:
    if (vkDestroyInstance) vkDestroyInstance(inst, NULL);
    if (status != GPU_CATALOG_OK) memset(out, 0, sizeof *out);
    return status;
}

int gpu_list(void) {
    VkInstance inst = make_instance(NULL);
    if (!inst) { fprintf(stderr, "No Vulkan 1.2 driver found (install the latest graphics driver).\n"); return 0; }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice pd[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(inst, &n, pd);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(pd[i], &pr);
        uint32_t q;
        int ok = usable(pd[i], &q);
        uint32_t sg = 0, sgmin = 0, sgmax = 0; char drv[VK_MAX_DRIVER_NAME_SIZE];
        drv[0] = 0;
        sg_query(pd[i], &sg, &sgmin, &sgmax, drv, sizeof drv);
        char caps[300]; char s[220];
        snprintf(caps, sizeof caps, "%s%s%s", vendor_name(pr.vendorID), drv[0] ? ", driver \"" : "", drv);
        if (sgmin && sgmax && (sgmin != sg || sgmax != sg))
            snprintf(s, sizeof s, ", subgroup size %u (controllable %u-%u, VK_EXT_subgroup_size_control)", sg, sgmin, sgmax);
        else if (!sg)
            snprintf(s, sizeof s, ", subgroup size unknown");
        else
            snprintf(s, sizeof s, ", subgroup size %u%s", sg, sg == 32 ? "" : " (not 32: the 32-lane tensor-core path stays off; mm.comp reads the weights as usual)");
        size_t used = strlen(caps);
        snprintf(caps + used, sizeof caps - used, "%s", s);
        fprintf(stderr, "gpu_device = %u : %s (%s, %.1f GB)%s  [vendor %s%s]\n", i, pr.deviceName, dev_kind(pr.deviceType),
                vram_of(pd[i]) / 1e9, ok ? "" : "  [not usable: needs Vulkan 1.2]", caps, drv[0] ? "\"" : "");
        found += ok;
    }
    if (!n) fprintf(stderr, "No GPU found.\n");
    vkDestroyInstance(inst, NULL);
    return found;
}

int gpu_probe(int device, GpuInfo *out) {
    memset(out, 0, sizeof *out);
    VkInstance inst = make_instance(NULL);
    if (!inst) return 0;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice pd[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(inst, &n, pd);
    int best = -1, best_score = 0, count = 0;
    uint32_t qfam;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(pd[i], &pr);
        if (!usable(pd[i], &qfam) || pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        count++;
        int sc = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (device >= 0 ? (int)i == device : sc > best_score) { best = (int)i; best_score = sc; }
    }
    if (best < 0) { vkDestroyInstance(inst, NULL); return 0; }
    VkPhysicalDevice p = pd[best];
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(p, &pr);
    snprintf(out->name, sizeof out->name, "%s", pr.deviceName);
    out->index = best; out->count = count;
    out->discrete = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU; out->integrated = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    out->vram = vram_of(p);
    {   /* Task 4.6.3: cache the capability line --auto prints for the GPU it just chose */
        uint32_t sg = 0, sgmin = 0, sgmax = 0; char drv[VK_MAX_DRIVER_NAME_SIZE];
        drv[0] = 0;
        sg_query(p, &sg, &sgmin, &sgmax, drv, sizeof drv);
        g_caps.set = 1; g_caps.vendor = pr.vendorID; g_caps.sg = sg; g_caps.sgmin = sgmin; g_caps.sgmax = sgmax;
        snprintf(g_caps.driver, sizeof g_caps.driver, "%s", drv);
    }
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(p, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    vkEnumerateDeviceExtensionProperties(p, NULL, &ne, ep);
    int has_budget = 0, has_coop = 0;
    for (uint32_t i = 0; i < ne; i++) {
        if (!strcmp(ep[i].extensionName, "VK_EXT_memory_budget")) has_budget = 1;
        if (!strcmp(ep[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_coop = 1;
    }
    free(ep);
    if (has_budget && vkGetPhysicalDeviceMemoryProperties2) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(p, &mp2);
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
            if ((mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[i] > out->budget) out->budget = mb.heapBudget[i];
        { VkDeviceSize lim = vram_limit_bytes(); if (lim && out->budget > lim) out->budget = lim; }
    }
    if (has_coop && vkGetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 qf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &qcm};
        vkGetPhysicalDeviceFeatures2(p, &qf);
        out->coop = qcm.cooperativeMatrix != 0;
    }
    vkDestroyInstance(inst, NULL);
    return 1;
}

/* A probe uses only the compute queue and PL_MM; no optional discovery, extensions or pipelines. */
/* The selected VkPhysicalDevice is the very handle we later pass to vkCreateDevice.
   Names, memory budgets and dense usable ordinals are not identity. */
static int open_match(VkPhysicalDevice pd, const GpuCatalogDevice *d) {
    if (!vkGetPhysicalDeviceProperties2) return GPU_OPEN_UNVERIFIABLE;
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    static const uint8_t zero[VK_UUID_SIZE] = {0};
    vkGetPhysicalDeviceProperties2(pd, &p);
    if (!memcmp(id.deviceUUID, zero, sizeof zero)) return GPU_OPEN_UNVERIFIABLE;
    if (memcmp(id.deviceUUID, d->uuid, sizeof id.deviceUUID) || p.properties.vendorID != d->vendor ||
        p.properties.deviceID != d->product || p.properties.driverVersion != d->driver_version ||
        p.properties.apiVersion != d->api_version) return GPU_OPEN_CHANGED_IDENTITY;
    return 0;
}
static const char *open_failure(int rc) {
    switch (rc) {
    case GPU_OPEN_INVALID_IDENTITY: return "missing or invalid GPU identity for requested raw index";
    case GPU_OPEN_CHANGED_IDENTITY: return "GPU at authorized raw index disappeared or changed; obtain new isolated evidence";
    case GPU_OPEN_UNVERIFIABLE: return "cannot verify GPU identity or complete bounded enumeration; refusing to open";
    case GPU_PROBE_UNSUPPORTED: return "unsupported: no usable GPU at selected index";
    case GPU_PROBE_ALLOCATION: return "allocation failed opening GPU";
    default: return "GPU device/pipeline setup failed";
    }
}
enum { VK_OPEN_FULL, VK_OPEN_Q4, VK_OPEN_NL_HEAD, VK_OPEN_PROJECTION, VK_OPEN_OPS=4, VK_OPEN_NL_FULL=5 };
/* Opening and the backend function tables are serialized by the caller. */
/* Quarantine is shared with the full decoder submission path. */
static int vk_cache_dir_path(char *dir, size_t cap) {
    if (!dir || cap < 32) return -1;
    const char *env = getenv("VKLLM_CACHE_DIR");
    int n = -1;
    if (env && env[0]) n = snprintf(dir, cap, "%s", env);
    else {
#ifdef _WIN32
        const char *la = getenv("LOCALAPPDATA");
        const char *tmp = getenv("TEMP");
        if (la && la[0]) n = snprintf(dir, cap, "%s\\vkllm\\cache", la);
        else if (tmp && tmp[0]) n = snprintf(dir, cap, "%s\\vkllm-cache", tmp);
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && xdg[0]) n = snprintf(dir, cap, "%s/vkllm", xdg);
        else if (home && home[0]) n = snprintf(dir, cap, "%s/.cache/vkllm", home);
        else n = snprintf(dir, cap, "/tmp/vkllm-cache");
#endif
    }
    if (n <= 0 || (size_t)n >= cap || make_dirs(dir) != 0) return -1;
    return 0;
}

static int vk_pipeline_cache_path(const VkPhysicalDeviceProperties *pr, char *out, size_t cap) {
    if (!pr || !out || cap < 64) return -1;
    char dir[960] = "";
    if (vk_cache_dir_path(dir, sizeof dir) != 0) return -1;
#ifdef _WIN32
    int k = snprintf(out, cap, "%s\\vk_pipe_%04x_%04x_%08x.bin",
                     dir, (unsigned)pr->vendorID, (unsigned)pr->deviceID, (unsigned)pr->driverVersion);
#else
    int k = snprintf(out, cap, "%s/vk_pipe_%04x_%04x_%08x.bin",
                     dir, (unsigned)pr->vendorID, (unsigned)pr->deviceID, (unsigned)pr->driverVersion);
#endif
    return (k > 0 && (size_t)k < cap) ? 0 : -1;
}

static VkPipelineCache vk_pipeline_cache_load(Gpu *g, char *path_out, size_t path_cap, size_t *loaded_bytes) {
    if (loaded_bytes) *loaded_bytes = 0;
    if (path_out && path_cap) path_out[0] = 0;
    const char *pc_env = env_get("GPU_PIPE_CACHE");
    if ((pc_env && !strcmp(pc_env, "0")) || !vkCreatePipelineCache || !vkDestroyPipelineCache)
        return VK_NULL_HANDLE;
    char *blob = NULL;
    size_t blen = 0;
    if (vk_pipeline_cache_path(&g->props, path_out, path_cap) == 0) {
        uint64_t fsz = file_size_utf8(path_out);
        if (fsz >= 32 && fsz <= (64u << 20)) {
            FILE *fp = fopen_utf8(path_out, "rb");
            if (fp) {
                blob = (char *)malloc((size_t)fsz);
                if (blob && fread(blob, 1, (size_t)fsz, fp) == (size_t)fsz) blen = (size_t)fsz;
                else { free(blob); blob = NULL; }
                fclose(fp);
            }
        }
        if (blob) {
            /* Validate Vulkan 1.0+ 32-byte pipeline cache header + exact 16-byte pipelineCacheUUID. */
            uint32_t hdr_sz = 0, hdr_ver = 0, vid = 0, did = 0;
            memcpy(&hdr_sz, blob + 0, 4);
            memcpy(&hdr_ver, blob + 4, 4);
            memcpy(&vid, blob + 8, 4);
            memcpy(&did, blob + 12, 4);
            int valid = (hdr_sz == 32 && hdr_ver == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                         vid == g->props.vendorID && did == g->props.deviceID &&
                         memcmp(blob + 16, g->props.pipelineCacheUUID, VK_UUID_SIZE) == 0);
            if (!valid) { free(blob); blob = NULL; blen = 0; }
        }
    }
    VkPipelineCacheCreateInfo cci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    cci.initialDataSize = blen;
    cci.pInitialData = blob;
    VkPipelineCache pc = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(g->dev, &cci, NULL, &pc) != VK_SUCCESS) pc = VK_NULL_HANDLE;
    else if (loaded_bytes) *loaded_bytes = blen;
    free(blob);
    return pc;
}

static void vk_pipeline_cache_save_close(Gpu *g, VkPipelineCache pc, const char *path, size_t loaded_bytes) {
    if (!pc) return;
    if (path && path[0] && vkGetPipelineCacheData && !gpu_failed(g)) {
        size_t sz = 0;
        if (vkGetPipelineCacheData(g->dev, pc, &sz, NULL) == VK_SUCCESS &&
            sz >= 32 && sz <= (64u << 20) && sz != loaded_bytes) {
            char *buf = (char *)malloc(sz);
            if (buf) {
                if (vkGetPipelineCacheData(g->dev, pc, &sz, buf) == VK_SUCCESS && sz >= 32)
                    (void)atomic_write_utf8(path, buf, sz);
                free(buf);
            }
        }
    }
    if (vkDestroyPipelineCache) vkDestroyPipelineCache(g->dev, pc, NULL);
}

/* M5.1: Persistent warm hot-expert cache sidecar (.ecache) stored in the local vkllm cache dir. */
#define ECACHE_MAGIC 0x31434556u /* "VEC1" */
#define ECACHE_VERSION 1u
#define ECACHE_MAX_ENTRIES 4096

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t fingerprint;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t count;
    uint32_t reserved;
} EcFileHdr;

typedef struct {
    uint16_t layer;
    uint16_t expert;
    uint32_t heat;
} EcEntry;
_Static_assert(sizeof(EcFileHdr) == 32 && sizeof(EcEntry) == 8, "ecache binary layout");

static int ecache_enabled(void) {
    const char *e = env_get("GPU_ECACHE");
    return !(e && !strcmp(e, "0"));
}

static uint64_t ec_fnv1a_bytes(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t ec_fnv1a_u64(uint64_t h, uint64_t v) {
    return ec_fnv1a_bytes(h, &v, sizeof v);
}

static int cmp_ec_entry_desc(const void *a, const void *b) {
    const EcEntry *x = (const EcEntry *)a, *y = (const EcEntry *)b;
    if (x->heat != y->heat) return x->heat < y->heat ? 1 : -1;
    if (x->layer != y->layer) return x->layer < y->layer ? -1 : 1;
    if (x->expert != y->expert) return x->expert < y->expert ? -1 : 1;
    return 0;
}

static int ecache_file_path(const char *kind, uint64_t fp, char *out, size_t cap) {
    if (!kind || !out || cap < 64) return -1;
    char dir[960] = "";
    if (vk_cache_dir_path(dir, sizeof dir) != 0) return -1;
#ifdef _WIN32
    int k = snprintf(out, cap, "%s\\ec_%s_%016llx.bin", dir, kind, (unsigned long long)fp);
#else
    int k = snprintf(out, cap, "%s/ec_%s_%016llx.bin", dir, kind, (unsigned long long)fp);
#endif
    return (k > 0 && (size_t)k < cap) ? 0 : -1;
}

static int ecache_read_entries(const char *kind, uint64_t fp, int nl, int ne,
                               EcEntry **out_entries, int *out_count) {
    if (out_entries) *out_entries = NULL;
    if (out_count) *out_count = 0;
    if (!out_entries || !out_count || nl <= 0 || ne <= 0) return -1;
    char path[1024] = "";
    if (ecache_file_path(kind, fp, path, sizeof path) != 0) return -1;
    uint64_t fsz = file_size_utf8(path);
    if (fsz < sizeof(EcFileHdr) + sizeof(EcEntry) ||
        fsz > sizeof(EcFileHdr) + (uint64_t)ECACHE_MAX_ENTRIES * sizeof(EcEntry))
        return -1;
    FILE *fp_in = fopen_utf8(path, "rb");
    if (!fp_in) return -1;
    EcFileHdr hdr;
    if (fread(&hdr, 1, sizeof hdr, fp_in) != sizeof hdr ||
        hdr.magic != ECACHE_MAGIC || hdr.version != ECACHE_VERSION ||
        hdr.fingerprint != fp || hdr.n_layers != (uint32_t)nl || hdr.n_experts != (uint32_t)ne ||
        hdr.count < 1u || hdr.count > (uint32_t)ECACHE_MAX_ENTRIES ||
        fsz != sizeof(EcFileHdr) + (uint64_t)hdr.count * sizeof(EcEntry)) {
        fclose(fp_in);
        return -1;
    }
    EcEntry *arr = (EcEntry *)malloc((size_t)hdr.count * sizeof(EcEntry));
    if (!arr) { fclose(fp_in); return -1; }
    size_t want = (size_t)hdr.count * sizeof(EcEntry);
    if (fread(arr, 1, want, fp_in) != want) {
        free(arr);
        fclose(fp_in);
        return -1;
    }
    fclose(fp_in);
    *out_entries = arr;
    *out_count = (int)hdr.count;
    return 0;
}

static void ecache_write_entries(const char *kind, uint64_t fp, int nl, int ne,
                                 const EcEntry *entries, int count) {
    if (!entries || count <= 0 || nl <= 0 || ne <= 0) return;
    if (count > ECACHE_MAX_ENTRIES) count = ECACHE_MAX_ENTRIES;
    char path[1024] = "";
    if (ecache_file_path(kind, fp, path, sizeof path) != 0) return;
    size_t total = sizeof(EcFileHdr) + (size_t)count * sizeof(EcEntry);
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return;
    EcFileHdr hdr = {
        ECACHE_MAGIC, ECACHE_VERSION, fp,
        (uint32_t)nl, (uint32_t)ne, (uint32_t)count, 0u
    };
    memcpy(buf, &hdr, sizeof hdr);
    memcpy(buf + sizeof hdr, entries, (size_t)count * sizeof(EcEntry));
    (void)atomic_write_utf8(path, buf, total);
    free(buf);
}

static Gpu *gpu_open_impl(int device, int mode, const GpuCatalogDevice *expected, int *rc) {
    *rc = GPU_PROBE_UNSUPPORTED;
    if (atomic_load(&op_quarantined)) {
        fprintf(stderr,"gpu: pending work on quarantined device. Restart before reopening Vulkan.\n");
        return NULL;
    }
    if (expected && !gpu_open_identity_valid(device, expected)) { *rc = GPU_OPEN_INVALID_IDENTITY; return NULL; }
    VkInstance inst = make_instance(rc);
    if (!inst) { fprintf(stderr, "gpu: no Vulkan 1.2 driver found; using the CPU\n"); return NULL; }
    uint32_t n = 0;
    VkResult vr = vkEnumeratePhysicalDevices(inst, &n, NULL);
    if (vr != VK_SUCCESS) { *rc = probe_setup_error(vr); vkDestroyInstance(inst, NULL); return NULL; }
    VkPhysicalDevice pd[GPU_CATALOG_MAX];
    if (expected && n > GPU_CATALOG_MAX) { *rc = GPU_OPEN_UNVERIFIABLE; vkDestroyInstance(inst, NULL); return NULL; }
    if (n > GPU_CATALOG_MAX) n = GPU_CATALOG_MAX;
    vr = vkEnumeratePhysicalDevices(inst, &n, pd);
    if (vr != VK_SUCCESS && vr != VK_INCOMPLETE) { *rc = probe_setup_error(vr); vkDestroyInstance(inst, NULL); return NULL; }
    if (expected) {
        int match = vr == VK_INCOMPLETE || n > GPU_CATALOG_MAX ? GPU_OPEN_UNVERIFIABLE :
                    (uint32_t)device >= n ? GPU_OPEN_CHANGED_IDENTITY : open_match(pd[device], expected);
        if (match) { *rc = match; vkDestroyInstance(inst, NULL); return NULL; }
    }
    uint32_t qfam = 0;
    if (device < 0) {   /* auto: a graphics card first, then a built-in GPU (never a software driver unless VKLLM_ALLOW_SW_VULKAN=1 for CI) */
        const char *sw_env = env_get("ALLOW_SW_VULKAN");
        int sw_ok = sw_env && !strcmp(sw_env, "1");
        int best = -1, best_score = 0;
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties pr;
            vkGetPhysicalDeviceProperties(pd[i], &pr);
            int sc = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
                   : pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                   : pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? (sw_ok ? 1 : 0) : 1;
            if (sc > best_score && usable(pd[i], &qfam)) { best = (int)i; best_score = sc; }
        }
        if (best < 0) {
            fprintf(stderr, "gpu: no usable GPU found (see --list-gpus); using the CPU\n");
            vkDestroyInstance(inst, NULL);
            return NULL;
        }
        device = best;
    }
    if ((uint32_t)device >= n || !usable(pd[device], &qfam)) {
        fprintf(stderr, "gpu: device %d not found or not usable (see --list-gpus); using the CPU\n", device);
        vkDestroyInstance(inst, NULL);
        return NULL;
    }
    Gpu *g = (Gpu *)calloc(1, sizeof(Gpu));
    if (!g) { *rc = GPU_PROBE_ALLOCATION; vkDestroyInstance(inst, NULL); return NULL; }
    g->inst = inst; g->phys = pd[device]; g->qfam = qfam;
    g->evidence.raw_index = device;
    g->evidence.accounting_valid = 1;
    g->op_context = (mode & 7) == VK_OPEN_OPS;
    unsigned requested_ops = g->op_context ? (unsigned)mode>>3 : 0;
    g->op_private = mode == VK_OPEN_NL_HEAD || mode == VK_OPEN_PROJECTION || mode == VK_OPEN_NL_FULL || g->op_context;
    const char *traffic = env_get("GPU_TRAFFIC");
    g->traffic = traffic && !strcmp(traffic, "1");
    if (vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(g->phys, &p);
        g->props = p.properties;
        memcpy(g->evidence.uuid, id.deviceUUID, sizeof g->evidence.uuid);
    } else vkGetPhysicalDeviceProperties(g->phys, &g->props);
    vkGetPhysicalDeviceMemoryProperties(g->phys, &g->mp);
    g->uma = g->props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    g->vram = vram_of(g->phys);
    if (mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL || mode == VK_OPEN_PROJECTION) {
        char drv[VK_MAX_DRIVER_NAME_SIZE];
        drv[0] = 0;
        sg_query(g->phys, &g->subgroup_size, &g->subgroup_min, &g->subgroup_max, drv, sizeof drv);
        if (mode == VK_OPEN_FULL) {
            g_caps.set = 1; g_caps.vendor = g->props.vendorID; g_caps.sg = g->subgroup_size; g_caps.sgmin = g->subgroup_min; g_caps.sgmax = g->subgroup_max;
            snprintf(g_caps.driver, sizeof g_caps.driver, "%s", drv);
        }
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
    qi[0].queueFamilyIndex = qfam; qi[0].queueCount = 1; qi[0].pQueuePriorities = &prio;
    /* a copy-only queue (a discrete GPU's DMA engine), for the hot-expert cache's copies while the GPU computes */
    g->tqfam = -1;
    if (mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL) {
        const char *env = env_get("EC_DMA");
        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &nf, NULL);
        VkQueueFamilyProperties *qf = (VkQueueFamilyProperties *)calloc(nf ? nf : 1, sizeof *qf);
        vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &nf, qf);
        for (uint32_t i = 0; i < nf && g->tqfam < 0 && !g->uma && !(env && env[0] == '0'); i++)
            if (i != qfam && qf[i].queueCount && (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                !(qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) g->tqfam = (int)i;
        free(qf);
    }
    if (g->tqfam >= 0) { qi[1].queueFamilyIndex = (uint32_t)g->tqfam; qi[1].queueCount = 1; qi[1].pQueuePriorities = &prio; }
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    if (requested_ops & GPU_OP_FP16) {
        VkPhysicalDeviceVulkan12Features caps = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &caps};
        vkGetPhysicalDeviceFeatures2(g->phys, &q);
        if (caps.shaderFloat16) f12.shaderFloat16 = VK_TRUE;
        else requested_ops &= ~GPU_OP_FP16;
    }
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12};
    dci.queueCreateInfoCount = g->tqfam >= 0 ? 2 : 1; dci.pQueueCreateInfos = qi;
    /* VK_EXT_memory_budget tells how much GPU memory this program may use right now (other programs and the
       desktop already hold some; going over makes Windows move weights to system memory, which is slow) */
    static const char *budget_ext = "VK_EXT_memory_budget";
    if (mode != VK_OPEN_Q4) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, NULL);
        VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, ep);
        for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, budget_ext)) g->has_budget = 1;
        free(ep);
    }
    /* tensor cores: VK_KHR_cooperative_matrix with 16x16x16 fp16 x fp16 -> fp32 matrices at subgroup scope, and 32-lane subgroups */
    static const char *coop_ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    static const char *dp4a_ext = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    const char *exts[8]; uint32_t nexts = 0;
#ifdef __APPLE__
    const char *subset = "VK_KHR_portability_subset";
    int portability = apple_extension(g->phys,subset);
    if (portability < 0) {
        *rc = GPU_PROBE_SETUP;
        vkDestroyInstance(inst,NULL); free(g); return NULL;
    }
    if (portability) exts[nexts++] = subset;
#endif
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderIntegerDotProductFeatures dpf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sgcf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    int has_dp4a_ext = 0, has_sgc_ext = 0, can_rss32 = 0;
    if (mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL || mode == VK_OPEN_PROJECTION) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, NULL);
        VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, ep);
        for (uint32_t i = 0; i < ne; i++) {
            if (!strcmp(ep[i].extensionName, dp4a_ext)) has_dp4a_ext = 1;
            if (!strcmp(ep[i].extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) has_sgc_ext = 1;
        }
        free(ep);
        const char *sgc_env = env_get("SUBGROUP_CTRL");
        if (!(sgc_env && !strcmp(sgc_env, "0")) && g->subgroup_size != 32 &&
            g->subgroup_min && g->subgroup_min <= 32 && 32 <= g->subgroup_max &&
            (has_sgc_ext || g->props.apiVersion >= VK_API_VERSION_1_3) && vkGetPhysicalDeviceFeatures2) {
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT qsgc = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
            VkPhysicalDeviceFeatures2 qf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &qsgc};
            vkGetPhysicalDeviceFeatures2(g->phys, &qf);
            if (qsgc.subgroupSizeControl && qsgc.computeFullSubgroups) can_rss32 = 1;
        }
    }
    if (mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL) {
        const char *env = env_get("COOP");
        int want = !(env && env[0] == '0'), have_ext = 0;
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, NULL);
        VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
        vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, ep);
        for (uint32_t i = 0; i < ne; i++) {
            if (!strcmp(ep[i].extensionName, coop_ext)) have_ext = 1;
        }
        free(ep);
        if (want && have_ext && vkGetPhysicalDeviceProperties2 && vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
            VkPhysicalDeviceVulkan12Features q12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            q12.pNext = &qcm;
            VkPhysicalDeviceFeatures2 qf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q12};
            vkGetPhysicalDeviceFeatures2(g->phys, &qf);
            VkPhysicalDeviceSubgroupProperties sp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 qp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sp};
            vkGetPhysicalDeviceProperties2(g->phys, &qp);
            uint32_t np = 0;
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(g->phys, &np, NULL);
            VkCooperativeMatrixPropertiesKHR *cp = (VkCooperativeMatrixPropertiesKHR *)calloc(np ? np : 1, sizeof *cp);
            for (uint32_t i = 0; i < np; i++) cp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(g->phys, &np, cp);
            int want_m = 0, want_n = 0, want_k = 0;
            const char *ct_env = env_get("COOP_TILE");
            if (ct_env) (void)sscanf(ct_env, "%dx%dx%d", &want_m, &want_n, &want_k);
            int best_score = 0;
            uint16_t best_m = 0, best_n = 0, best_k = 0;
            for (uint32_t i = 0; i < np; i++) {
                if (cp[i].scope != VK_SCOPE_SUBGROUP_KHR ||
                    cp[i].AType != VK_COMPONENT_TYPE_FLOAT16_KHR || cp[i].BType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
                    cp[i].CType != VK_COMPONENT_TYPE_FLOAT32_KHR || cp[i].ResultType != VK_COMPONENT_TYPE_FLOAT32_KHR)
                    continue;
                uint32_t M = cp[i].MSize, N = cp[i].NSize, K = cp[i].KSize;
                if ((M != 16 && M != 8) || (N != 16 && N != 8) || (K != 16 && K != 8 && K != 32) || (32u % K) != 0u)
                    continue;
                if (want_m > 0 && ((int)M != want_m || (int)N != want_n || (int)K != want_k)) continue;
                int sc = (M == 16 && N == 16 && K == 16) ? 100 :
                         (M == 8  && N == 16 && K == 16) ? 90 :
                         (M == 16 && N == 8  && K == 16) ? 85 :
                         (M == 16 && N == 8  && K == 8)  ? 75 : 70;
                if (sc > best_score) { best_score = sc; best_m = (uint16_t)M; best_n = (uint16_t)N; best_k = (uint16_t)K; }
            }
            free(cp);
            if (qcm.cooperativeMatrix && q12.shaderFloat16 && best_score > 0) {
                int sg32 = (sp.subgroupSize == 32) || can_rss32;
                g->coop_rss = 0;
                if (sg32 && sp.subgroupSize != 32) {
                    g->coop_rss = 1; g->sub32_rss = 1;
                }
                if (sg32) {
                    g->has_coop = 1;
                    g->coop_m = best_m; g->coop_n = best_n; g->coop_k = best_k;
                    cmf.cooperativeMatrix = VK_TRUE; f12.shaderFloat16 = VK_TRUE; f12.vulkanMemoryModel = q12.vulkanMemoryModel;
                    f12.vulkanMemoryModelDeviceScope = q12.vulkanMemoryModelDeviceScope;
                    f12.pNext = &cmf;
                    if (g->coop_rss)
                        fprintf(stderr, "gpu: %s (%u-lane subgroups): tensor-core %ux%ux%u on with required 32-lane subgroups (VK_EXT_subgroup_size_control)\n",
                                g->props.deviceName, g->subgroup_size, (unsigned)best_m, (unsigned)best_n, (unsigned)best_k);
                } else
                    fprintf(stderr, "gpu: %s has cooperative matrix support (%ux%ux%u) but %u-lane subgroups and 32 cannot be required; the tensor-core path stays off\n",
                            g->props.deviceName, (unsigned)best_m, (unsigned)best_n, (unsigned)best_k, (unsigned)g->subgroup_size);
            }
        }
    }
    {
        const char *rf_env = env_get("GPU_RESFUSE");
        g->res_fuse = !(rf_env && !strcmp(rf_env, "0"));
        const char *fm_env = env_get("FMOE");
        g->fmoe_on = !(fm_env && !strcmp(fm_env, "0"));
    }
    g->mm_sub32 = 0; g->norm_sub32 = 0; g->route_sub32 = 0; g->nl_sub32 = 0;
    g->qkprep_sub32 = 0; g->delta_sub32 = 0; g->attngqa_sub32 = 0; g->inkattn_sub32 = 0;
    g->lut_sub32 = 0;
    {
        const char *lg_env = env_get("VK_LUT_GEMM");
        g->vk_lut_gemm = lg_env && atoi(lg_env) != 0;
    }
    if ((mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL || mode == VK_OPEN_PROJECTION) && vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupProperties sg = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
        vkGetPhysicalDeviceProperties2(g->phys, &props);
        unsigned need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        int ok_ops = (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && (sg.supportedOperations & need) == need;
        int ok32 = ok_ops && (sg.subgroupSize == 32 || can_rss32);
        if (mode == VK_OPEN_FULL && ok32) {
            const char *mm32_env = env_get("GPU_MM32");
            const char *n32_env = env_get("GPU_NORM32");
            const char *r32_env = env_get("GPU_ROUTE32");
            const char *qk32_env = env_get("GPU_QKPREP32");
            const char *dl32_env = env_get("GPU_DELTA32");
            const char *ag32_env = env_get("GPU_ATTNGQA32");
            const char *ia32_env = env_get("GPU_INKATTN32");
            if (!(mm32_env && !strcmp(mm32_env, "0"))) { g->mm_sub32 = 1; g->lut_sub32 = 1; }
            if (!(n32_env && !strcmp(n32_env, "0"))) g->norm_sub32 = 1;
            if (!(r32_env && !strcmp(r32_env, "0"))) g->route_sub32 = 1;
            if (!(qk32_env && !strcmp(qk32_env, "0"))) g->qkprep_sub32 = 1;
            if (!(dl32_env && !strcmp(dl32_env, "0"))) g->delta_sub32 = 1;
            if (!(ia32_env && !strcmp(ia32_env, "0"))) g->inkattn_sub32 = 1;
            if ((sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
                !(ag32_env && !strcmp(ag32_env, "0"))) g->attngqa_sub32 = 1;
            if (sg.subgroupSize != 32 && can_rss32) g->sub32_rss = 1;
        } else if ((mode == VK_OPEN_NL_FULL || mode == VK_OPEN_PROJECTION) && ok32) {
            const char *nl32_env = env_get("GPU_NL32");
            if (!(nl32_env && !strcmp(nl32_env, "0"))) {
                g->nl_sub32 = 1;
                if (sg.subgroupSize != 32 && can_rss32) g->sub32_rss = 1;
            }
        }
    }
    g->has_dp4a = 0;
    if (mode == VK_OPEN_FULL && (has_dp4a_ext || g->props.apiVersion >= VK_API_VERSION_1_3) &&
        vkGetPhysicalDeviceProperties2 && vkGetPhysicalDeviceFeatures2) {
        const char *dp4a_env = env_get("GPU_DP4A");
        if (!(dp4a_env && !strcmp(dp4a_env, "0"))) {
            VkPhysicalDeviceShaderIntegerDotProductFeatures qdp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
            VkPhysicalDeviceFeatures2 qf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &qdp};
            vkGetPhysicalDeviceFeatures2(g->phys, &qf);
            VkPhysicalDeviceShaderIntegerDotProductProperties qdpp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
            VkPhysicalDeviceSubgroupProperties sg = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &qdpp};
            VkPhysicalDeviceProperties2 qp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
            vkGetPhysicalDeviceProperties2(g->phys, &qp);
            unsigned need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            if (qdp.shaderIntegerDotProduct &&
                qdpp.integerDotProduct4x8BitPackedSignedAccelerated &&
                (sg.subgroupSize == 32 || can_rss32) &&
                (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                (sg.supportedOperations & need) == need) {
                g->has_dp4a = 1;
                if (sg.subgroupSize != 32 && can_rss32) g->sub32_rss = 1;
                dpf.shaderIntegerDotProduct = VK_TRUE;
                dpf.pNext = f12.pNext;
                f12.pNext = &dpf;
            }
        }
    }
    if (can_rss32) g->sub32_rss = 1;
    if (g->sub32_rss) {
        sgcf.subgroupSizeControl = VK_TRUE;
        sgcf.computeFullSubgroups = VK_TRUE;
        sgcf.pNext = f12.pNext;
        f12.pNext = &sgcf;
    }
    g->coop_min = env_get("COOP_MIN") ? atoi(env_get("COOP_MIN")) : 4;
    g->coop_wide = env_get("COOP_WIDE") ? atoi(env_get("COOP_WIDE")) : 32;   /* VKLLM_COOP_WIDE; 0 or less = never. RTX 4060: even at 16-31 tokens, 2.8x faster at 32-63 */
    g->ex_mm4 = env_get("GPU_EX_MM4") ? atoi(env_get("GPU_EX_MM4")) != 0 : g->mm_sub32;
    g->hc_fuse = env_get("GPU_HC_FUSE") ? atoi(env_get("GPU_HC_FUSE")) != 0 : 1;
    {
        const char *spin_env = env_get("GPU_SPIN");
        g->spin_wait = spin_env ? atoi(spin_env) : 30000;
        if (g->spin_wait < 0) g->spin_wait = 0;
    }
    if (g->has_budget) exts[nexts++] = budget_ext;
    if (g->has_coop) exts[nexts++] = coop_ext;
    if (g->sub32_rss && has_sgc_ext) exts[nexts++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    if (g->has_dp4a && has_dp4a_ext) exts[nexts++] = dp4a_ext;
    dci.enabledExtensionCount = nexts; dci.ppEnabledExtensionNames = exts;
    vr = vkCreateDevice(g->phys, &dci, NULL, &g->dev);
    if (vr != VK_SUCCESS) {
        *rc = probe_setup_error(vr);
        fprintf(stderr, "gpu: cannot open %s; using the CPU\n", g->props.deviceName);
        vkDestroyInstance(inst, NULL); free(g); return NULL;
    }
#define LOADD(f) f = (PFN_##f)vkGetDeviceProcAddr(g->dev, #f);
    VK_DEVICE(LOADD)
    vkGetDeviceQueue(g->dev, qfam, 0, &g->queue);
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1; lci.pPushConstantRanges = &pr;
    if ((vr = vkCreatePipelineLayout(g->dev, &lci, NULL, &g->layout)) != VK_SUCCESS) goto setup_failed;
    const char *fuse_env=env_get("GPU_FUSE");
    unsigned fuse=fuse_env?(unsigned)strtoul(fuse_env,NULL,10):0;
    int kdecode_no_sub32 = 0;
    char pcache_path[1024] = "";
    size_t pcache_loaded = 0;
    VkPipelineCache pcache = (mode == VK_OPEN_FULL || mode == VK_OPEN_NL_FULL) ?
        vk_pipeline_cache_load(g, pcache_path, sizeof pcache_path, &pcache_loaded) : VK_NULL_HANDLE;
    for (int i = 0; i < PL_COUNT; i++) {
        unsigned optional = op_pipeline_bit(i);
        if (i == PL_ATTNGQA) {
            const char *v = env_get("GPU_ATTN_GQA");
            if (mode != VK_OPEN_FULL || (v && !strcmp(v, "0"))) continue;
            optional = 1;
        } else if (i == PL_Q8ACT || i == PL_MMDP4A) {
            if (mode != VK_OPEN_FULL || !g->has_dp4a) continue;
            optional = 1;
        } else if (i == PL_LUT_GEMV || i == PL_MLA || i == PL_EXL3 || i == PL_GDP || i == PL_NC_OPS) {
            if (mode != VK_OPEN_FULL) continue;
            optional = 1;
        } else if (i == PL_NL_GEMV || i == PL_NL_OPS) {
            if (mode != VK_OPEN_NL_FULL) continue;
        } else if (i == PL_NL_COOP) {
            const char *v = env_get("NL_COOP");
            if (mode != VK_OPEN_NL_FULL || !g->has_coop || (v && !strcmp(v, "0")) ||
                g->props.limits.maxComputeSharedMemorySize < 16384u) continue;
            optional = 1;
        } else if (i >= PL_KGATE && i <= PL_KPREFILL) {
            if (mode!=VK_OPEN_FULL || !(fuse & (1u<<(i-PL_KGATE)))) continue;
            if (i==PL_KFAST || i==PL_GQAFAST || i==PL_KPREFILL) {
                VkPhysicalDeviceSubgroupProperties sg={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                VkPhysicalDeviceProperties2 props={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&sg};
                vkGetPhysicalDeviceProperties2(g->phys,&props);
                unsigned need=VK_SUBGROUP_FEATURE_BASIC_BIT|VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
                if (i==PL_GQAFAST) need|=VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
                if ((sg.subgroupSize!=32 && !g->sub32_rss) || !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
                    (sg.supportedOperations & need)!=need) continue;
            }
            optional=1;
        } else if (i == PL_CHAIN) {
            if (mode != VK_OPEN_FULL) continue;
            optional = 1;
        } else if (i >= PL_KDECODE) {
            if (mode != VK_OPEN_FULL) continue;
            const char *v=env_get(i==PL_KDECODE?"K_DECODE":"GQA_DECODE");
            if (i==PL_KDECODE) {
                if (v && !strcmp(v,"0")) continue;
                g->kdecode=(v && !strcmp(v,"q8"))?2:1;
                if (!kdecode_no_sub32) {
                    VkPhysicalDeviceSubgroupProperties sg={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                    VkPhysicalDeviceProperties2 props={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&sg};
                    vkGetPhysicalDeviceProperties2(g->phys,&props);
                    unsigned need=VK_SUBGROUP_FEATURE_BASIC_BIT|VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
                    g->subgroup_k=(!v || strcmp(v,"portable")) && (sg.subgroupSize==32 || g->sub32_rss) &&
                        (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && (sg.supportedOperations & need)==need;
                } else {
                    g->subgroup_k = 0;
                }
            } else if (!v || !*v || !strcmp(v,"0")) continue;
            optional=1;
        } else if (i == PL_NVFP4) {
            if (mode != VK_OPEN_PROJECTION && mode != VK_OPEN_NL_FULL) continue;
            optional = (mode == VK_OPEN_PROJECTION) ? 1 : 0;
        } else if (optional ? !(requested_ops & optional) : (mode != VK_OPEN_FULL && (mode == VK_OPEN_NL_FULL || i != PL_MM))) continue;
        if ((i == PL_MMC || i == PL_MMCW || i == PL_ATTNC || i == PL_NL_COOP) && !g->has_coop) continue;   /* their SPIR-V needs the tensor-core features */
        if ((i == PL_MMCW || i == PL_ATTNC || i == PL_NL_COOP) && (g->coop_m != 16 || g->coop_n != 16 || g->coop_k != 16)) continue;
        int use_mm32 = (i == PL_MM || i == PL_MM4) && g->mm_sub32;
        int use_norm32 = (i == PL_NORM) && g->norm_sub32;
        int use_route32 = (i == PL_ROUTE) && g->route_sub32;
        int use_nl32 = (i == PL_NVFP4 || i == PL_NL_GEMV || i == PL_NL_OPS) && g->nl_sub32;
        int use_qkprep32 = (i == PL_QKPREP) && g->qkprep_sub32;
        int use_delta32 = (i == PL_DELTA || i == PL_DELTAR) && g->delta_sub32;
        int use_attngqa32 = (i == PL_ATTNGQA) && g->attngqa_sub32;
        int use_inkattn32 = (i == PL_INKATTN) && g->inkattn_sub32;
        int use_lut32 = (i == PL_LUT_GEMV) && g->lut_sub32;
        int use_sub32 = use_mm32 || use_norm32 || use_route32 || use_nl32 || use_qkprep32 || use_delta32 || use_attngqa32 || use_inkattn32 || use_lut32;
        VkShaderModuleCreateInfo sci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci.codeSize = SPV_SIZE[i]; sci.pCode = SPV[i];
        if (i==PL_KDECODE && g->subgroup_k) { sci.codeSize=sizeof SPV_KDECODE32; sci.pCode=SPV_KDECODE32; }
        if (use_mm32) {
            sci.codeSize = i == PL_MM ? sizeof SPV_MM32 : sizeof SPV_MM4_32;
            sci.pCode = i == PL_MM ? SPV_MM32 : SPV_MM4_32;
        } else if (use_norm32) {
            sci.codeSize = sizeof SPV_NORM32; sci.pCode = SPV_NORM32;
        } else if (use_route32) {
            sci.codeSize = sizeof SPV_ROUTE32; sci.pCode = SPV_ROUTE32;
        } else if (use_nl32) {
            sci.codeSize = i == PL_NVFP4 ? sizeof SPV_NVFP4_32 : i == PL_NL_GEMV ? sizeof SPV_NL_GEMV32 : sizeof SPV_NL_OPS32;
            sci.pCode = i == PL_NVFP4 ? SPV_NVFP4_32 : i == PL_NL_GEMV ? SPV_NL_GEMV32 : SPV_NL_OPS32;
        } else if (use_qkprep32) {
            sci.codeSize = sizeof SPV_QKPREP32; sci.pCode = SPV_QKPREP32;
        } else if (use_delta32) {
            sci.codeSize = i == PL_DELTA ? sizeof SPV_DELTA32 : sizeof SPV_DELTA_REG32;
            sci.pCode = i == PL_DELTA ? SPV_DELTA32 : SPV_DELTA_REG32;
        } else if (use_attngqa32) {
            sci.codeSize = sizeof SPV_ATTN_GQA32; sci.pCode = SPV_ATTN_GQA32;
        } else if (use_inkattn32) {
            sci.codeSize = sizeof SPV_INKATTN32; sci.pCode = SPV_INKATTN32;
        } else if (use_lut32) {
            sci.codeSize = sizeof SPV_LUT_GEMV32; sci.pCode = SPV_LUT_GEMV32;
        }
        VkShaderModule sm;
        if ((vr = vkCreateShaderModule(g->dev, &sci, NULL, &sm)) != VK_SUCCESS) {
            if (use_sub32 && vr != VK_ERROR_DEVICE_LOST) {
                fprintf(stderr, "gpu: subgroup-32 shader %d unavailable (%d), falling back to portable shader\n", i, vr);
                if (use_mm32) { g->mm_sub32 = 0; if (!env_get("GPU_EX_MM4")) g->ex_mm4 = 0; }
                else if (use_norm32) g->norm_sub32 = 0;
                else if (use_route32) g->route_sub32 = 0;
                else if (use_nl32) g->nl_sub32 = 0;
                else if (use_qkprep32) g->qkprep_sub32 = 0;
                else if (use_delta32) g->delta_sub32 = 0;
                else if (use_attngqa32) g->attngqa_sub32 = 0;
                else if (use_inkattn32) g->inkattn_sub32 = 0;
                else if (use_lut32) g->lut_sub32 = 0;
                i--;
                continue;
            }
            if (i == PL_KDECODE && g->subgroup_k && vr != VK_ERROR_DEVICE_LOST) {
                g->subgroup_k = 0; kdecode_no_sub32 = 1; i--; continue;
            }
            if (optional && vr!=VK_ERROR_DEVICE_LOST) {
                if (i == PL_Q8ACT || i == PL_MMDP4A) g->has_dp4a = 0;
                continue;
            }
            if (pcache && vkDestroyPipelineCache) { vkDestroyPipelineCache(g->dev, pcache, NULL); pcache = VK_NULL_HANDLE; }
            goto setup_failed;
        }
        VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = sm; pci.stage.pName = "main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rssi = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
        int need_rss32 = (i == PL_MMC || i == PL_MMCW || i == PL_ATTNC || i == PL_NL_COOP || use_sub32 ||
                          i == PL_Q8ACT || i == PL_MMDP4A || (i == PL_KDECODE && g->subgroup_k) ||
                          i == PL_KFAST || i == PL_GQAFAST || i == PL_KPREFILL);
        if (need_rss32 && g->sub32_rss) {
            rssi.requiredSubgroupSize = 32;
            pci.stage.pNext = &rssi;
            pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
        }
        int32_t spec_vals[3] = { (int32_t)(g->coop_m ? g->coop_m : 16), (int32_t)(g->coop_n ? g->coop_n : 16), (int32_t)(g->coop_k ? g->coop_k : 16) };
        VkSpecializationMapEntry spec_map[3] = {
            {0, 0, sizeof(int32_t)},
            {1, sizeof(int32_t), sizeof(int32_t)},
            {2, 2 * sizeof(int32_t), sizeof(int32_t)}
        };
        VkSpecializationInfo spec_info = { 3, spec_map, sizeof(spec_vals), spec_vals };
        if (i == PL_MMC && g->has_coop) pci.stage.pSpecializationInfo = &spec_info;
        pci.layout = g->layout;
        VkResult r = vkCreateComputePipelines(g->dev, pcache, 1, &pci, NULL, &g->pipe[i]);
        vkDestroyShaderModule(g->dev, sm, NULL);
        if (r != VK_SUCCESS && use_sub32 && r != VK_ERROR_DEVICE_LOST) {
            fprintf(stderr, "gpu: subgroup-32 pipeline %d rejected (%d), falling back to portable shader\n", i, r);
            if (use_mm32) { g->mm_sub32 = 0; if (!env_get("GPU_EX_MM4")) g->ex_mm4 = 0; }
            else if (use_norm32) g->norm_sub32 = 0;
            else if (use_route32) g->route_sub32 = 0;
            else if (use_nl32) g->nl_sub32 = 0;
            else if (use_qkprep32) g->qkprep_sub32 = 0;
            else if (use_delta32) g->delta_sub32 = 0;
            else if (use_attngqa32) g->attngqa_sub32 = 0;
            else if (use_inkattn32) g->inkattn_sub32 = 0;
            else if (use_lut32) g->lut_sub32 = 0;
            i--;
            continue;
        }
        if (r != VK_SUCCESS && i == PL_KDECODE && g->subgroup_k && r != VK_ERROR_DEVICE_LOST) {
            g->subgroup_k = 0; kdecode_no_sub32 = 1; i--; continue;
        }
        if (r != VK_SUCCESS && optional && r!=VK_ERROR_DEVICE_LOST) {
            if (i == PL_Q8ACT || i == PL_MMDP4A) g->has_dp4a = 0;
            fprintf(stderr,"gpu: optional shader %d unavailable (%d), keeping reference path\n",i,r);
            continue;
        }
        if (r != VK_SUCCESS) {
            if ((i == PL_MMC || i == PL_MMCW || i == PL_ATTNC) && g->has_coop) {   /* keep running: the plain kernels take over */
                g->has_coop = 0; g->coop_rss = 0;
                fprintf(stderr, "gpu: %s rejected the tensor-core pipeline (%d); running the plain matrix/attention kernels\n", g->props.deviceName, r);
                continue;
            }
            fprintf(stderr, "gpu: shader %d failed to build\n", i);
            if (pcache && vkDestroyPipelineCache) { vkDestroyPipelineCache(g->dev, pcache, NULL); pcache = VK_NULL_HANDLE; }
            vr = r; goto setup_failed;
        }
    }
    if (pcache) { vk_pipeline_cache_save_close(g, pcache, pcache_path, pcache_loaded); pcache = VK_NULL_HANDLE; }
    if (mode == VK_OPEN_FULL) {
        const char *wy = env_get("DELTA_WY");
        /* 36,352 B: ks[64][32] vec4 + norms/gates + 4-lane reductions + kd[64]. */
        if (wy && atoi(wy) != 0 && g->delta_sub32 &&
            g->props.limits.maxComputeSharedMemorySize >= 36864u) {
            VkShaderModuleCreateInfo sci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sci.codeSize = sizeof SPV_DELTA_WY; sci.pCode = SPV_DELTA_WY;
            VkShaderModule sm = VK_NULL_HANDLE;
            if (vkCreateShaderModule(g->dev, &sci, NULL, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = sm; pci.stage.pName = "main";
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rssi = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
                if (g->sub32_rss) {
                    rssi.requiredSubgroupSize = 32;
                    pci.stage.pNext = &rssi;
                    pci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                }
                pci.layout = g->layout;
                if (vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &pci, NULL, &g->delta_wy) != VK_SUCCESS) {
                    g->delta_wy = VK_NULL_HANDLE;
                    fprintf(stderr, "gpu: delta_wy pipeline unavailable, keeping delta_reg32\n");
                } else fprintf(stderr, "gpu: delta_wy on\n");
                vkDestroyShaderModule(g->dev, sm, NULL);
            }
        }
    }
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpi.queueFamilyIndex = qfam;
    if ((vr = vkCreateCommandPool(g->dev, &cpi, NULL, &g->pool)) != VK_SUCCESS) goto setup_failed;
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = g->pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    if ((vr = vkAllocateCommandBuffers(g->dev, &cai, &g->cmd)) != VK_SUCCESS) goto setup_failed;
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if ((vr = vkCreateFence(g->dev, &fci, NULL, &g->fence)) != VK_SUCCESS) goto setup_failed;
    if (g->tqfam >= 0) {   /* the copy queue: a command pool, TQ_N command buffers, a fence and a semaphore */
        vkGetDeviceQueue(g->dev, (uint32_t)g->tqfam, 0, &g->tq);
        VkCommandPoolCreateInfo tpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        tpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; tpi.queueFamilyIndex = (uint32_t)g->tqfam;
        VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkCommandBufferAllocateInfo tai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        tai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; tai.commandBufferCount = TQ_N;
        VkCommandBufferAllocateInfo xai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        xai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; xai.commandBufferCount = 2;
        if (!g->tq || vkCreateCommandPool(g->dev, &tpi, NULL, &g->tpool) != VK_SUCCESS || (tai.commandPool = g->tpool,
            vkAllocateCommandBuffers(g->dev, &tai, g->tcmd) != VK_SUCCESS) || (xai.commandPool = g->tpool,
            vkAllocateCommandBuffers(g->dev, &xai, g->xtcmd) != VK_SUCCESS) || vkCreateFence(g->dev, &fci, NULL, &g->tfence) != VK_SUCCESS ||
            vkCreateSemaphore(g->dev, &sci, NULL, &g->tsem) != VK_SUCCESS) g->tqfam = -1;
        if (g->tqfam >= 0) {
            for (int i = 0; i < TQ_N; i++) if (vkCreateSemaphore(g->dev, &sci, NULL, &g->xs[i]) != VK_SUCCESS) { g->tqfam = -1; break; }
            for (int i = 0; i < 2; i++) if (g->tqfam >= 0 && vkCreateFence(g->dev, &fci, NULL, &g->xfence[i]) != VK_SUCCESS) g->tqfam = -1;
        }
    }
    *rc = GPU_PROBE_OK;
    return g;
setup_failed:
    *rc = probe_setup_error(vr);
    gpu_close(g);
    return NULL;
}
Gpu *gpu_open(int device) { int rc; return gpu_open_impl(device, VK_OPEN_FULL, NULL, &rc); }
static int open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn, int mode) {
    int rc = GPU_PROBE_ARGUMENT;
    if (out) {
        *out = NULL;
        if (!expected) rc = GPU_OPEN_INVALID_IDENTITY; /* NULL never selects the manual path */
        else *out = gpu_open_impl(raw_index, mode, expected, &rc);
    }
    if (err && errn > 0) snprintf(err, (size_t)errn, "%s", rc == 0 ? "" :
                                  rc == GPU_PROBE_ARGUMENT ? "missing output handle destination" : open_failure(rc));
    return rc;
}
int gpu_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return open_checked(raw_index, expected, out, err, errn, VK_OPEN_FULL);
}
static int projection_open(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn, int mode) {
    if (out && gpu_open_identity_valid(raw_index, expected) && op_quarantined) {
        *out = NULL;
        if (err && errn > 0) snprintf(err, (size_t)errn, "previous output projection work may still be in flight");
        return GPU_PROBE_SUBMISSION;
    }
    return open_checked(raw_index, expected, out, err, errn, mode);
}
int gpu_nl_head_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return projection_open(raw_index, expected, out, err, errn, VK_OPEN_NL_HEAD);
}
int gpu_projection_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return projection_open(raw_index, expected, out, err, errn, VK_OPEN_PROJECTION);
}
int gpu_nl_full_open_checked(int raw_index, const GpuCatalogDevice *expected, Gpu **out, char *err, int errn) {
    return projection_open(raw_index, expected, out, err, errn, VK_OPEN_NL_FULL);
}
int gpu_ops_open_checked(int raw_index,const GpuCatalogDevice *expected,Gpu **out,unsigned flags,char *err,int errn) {
    if (out) *out=NULL;
    if (flags & ~GPU_OP_ALL) return GPU_PROBE_ARGUMENT;
    if (op_quarantined) {
        if (err && errn>0) snprintf(err,(size_t)errn,"previous GPU work may still be in flight");
        return GPU_PROBE_SUBMISSION;
    }
    return open_checked(raw_index,expected,out,err,errn,VK_OPEN_OPS | ((int)flags<<3));
}
unsigned gpu_ops_enabled(const Gpu *g) {
    unsigned bits=0;
    if (g && g->op_context && !g->op_failed)
        for (int i=PL_DENSE_ATTN; i<PL_COUNT; ++i) if (g->pipe[i]) bits |= op_pipeline_bit(i);
    return bits;
}
const char *gpu_name(const Gpu *g) { return g ? g->props.deviceName : "none"; }

int cmp_desc_u32(const void *a, const void *b) { uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x < y) - (x > y); }
static void ink_free(Gpu *g);
static void df_free(Gpu *g);
static void rep_clear(Gpu *g);
static void nl_full_free(Gpu *g);
static void nl_xfer_retire(Gpu *g);
static void ecache_save_moe(const Gpu *g);
static void snapshot_report(const Gpu *g);
void gpu_close(Gpu *g) {
    if (g && g->m && g->m->short_conv && env_get("GPU_FUSE"))
        fprintf(stderr,"GPU_PREFILL subgroup_pipeline=%d packed_forwards=%ld\n",!!g->pipe[PL_KPREFILL],g->k_prefills);
    if (g && g->m && env_get("GPU_FUSE"))
        fprintf(stderr,"GPU_FUSE gate_forwards=%ld q6_forwards=%ld resnorm_forwards=%ld paired_forwards=%ld\n",
            g->gate_forwards,g->q6_forwards,g->resnorm_forwards,g->paired_forwards);
    if (g && g->m && ((g->pipe[PL_KDECODE] && (g->k_forwards || env_get("K_DECODE"))) || g->pipe[PL_GQADEC] || (g->pipe[PL_CHAIN] && (g->chain_batches || env_get("GPU_CHAIN")))))
        fprintf(stderr,"GPU_DECODE k_pipeline=%s activation=%s gqa_pipeline=%d chain_batches=%ld chain_steps=%ld k_forwards=%ld gqa_forwards=%ld\n",
            !g->pipe[PL_KDECODE]?"off":g->subgroup_k?"subgroup32":"portable",
            g->pipe[PL_KDECODE] && g->kdecode==2?"q8":"float",!!g->pipe[PL_GQADEC],
            g->chain_batches,g->chain_steps,g->k_forwards,g->gqa_forwards);
    if (g && g->dev && (g->m || g->op_private || g->dfg)) {
        if (g->traffic) snapshot_report(g);
        else if (g->op_private && !g->op_context && sys_memory_reporting()) {
            GpuSnapshot sample;
            if (gpu_snapshot(g,&sample)==GPU_SNAPSHOT_OK)
                gpu_evidence_sample(stderr, g->nl ? "target" : "projection", "close", &sample);
        }
    }
    if (g && g->traffic && (g->m || g->op_private || g->dfg)) {
        fprintf(stderr, "GPU_TRAFFIC lifetime submits=%llu side_submits=%llu submit_fail=%llu submit_ms=%.3f"
                " waits=%llu wait_fail=%llu fence_ms=%.3f upload_requested_bytes=%llu"
                " recorded_io_h2d_bytes=%llu recorded_io_d2h_bytes=%llu physical_bytes=unknown\n",
                (unsigned long long)g->submits, (unsigned long long)g->side_submits,
                (unsigned long long)g->submit_fail, 1e3*g->submit_s, (unsigned long long)g->waits,
                (unsigned long long)g->wait_fail, 1e3*g->fence_s, (unsigned long long)g->upload_requested,
                (unsigned long long)g->io_in, (unsigned long long)g->io_out);
    }
    if (!g) return;
    nl_xfer_retire(g);
    if (!g->op_in_flight && !g->evidence.device_lost && (g->compute_pending || g->transfer_pending))
        gpu_fault(g, VK_NOT_READY, "unretired submission at close");
    if (g->op_in_flight) {
        /* Keep the Vulkan resources alive until process exit. A failed fence wait
           does not authorize destroying potentially active resources. */
        free(g);
        return;
    }
    if (g->dbg && g->heat) {   /* what share of the expert uses the N hottest (layer, expert) pairs would have covered */
        size_t n = (size_t)g->m->c[C_LAYERS] * g->m->c[C_EXPERTS];
        uint32_t *h = (uint32_t *)malloc(n * 4); memcpy(h, g->heat, n * 4);
        for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n && j < i + 1; j++) {}
        int cmp_desc_u32(const void *a, const void *b);
        qsort(h, n, 4, cmp_desc_u32);
        for (size_t N = 500; N <= 4000; N *= 2) {
            double cov = 0; for (size_t i = 0; i < N && i < n; i++) cov += h[i];
            fprintf(stderr, "gpu experts: the %zu hottest (layer, expert) pairs of %zu cover %.0f%% of %ld expert uses while decoding\n", N, n, 100 * cov / g->heat_total, g->heat_total);
        }
        free(h);
    }
    if (g->dbg >= 2 && g->dbg <= 4) {
        const char *unit = g->dbg == 2 ? "host submit+wait" : "GPU dispatch intervals";
        fprintf(stderr, "gpu kernel timing mode=%d (%s): measured_forwards=%ld completed_forwards=%ld replay_calls=%ld replay_records=%ld eligible_single_row_replays=%ld sampled_buffers=%ld dropped_buffers=%ld timestamps=%s\n",
                g->dbg, unit, g->phase_forwards, g->pn, g->rep_steps, g->rep_records,
                g->phase_eligible, g->phase_samples, g->phase_dropped, g->dbg == 2 ? "unused" : g->qp ? "available" : "unavailable");
        if (g->dbg >= 3)
            fprintf(stderr, "gpu timestamp intervals can include dependencies and copies and omit work after the last dispatch.\n");
        static const char *nm[PL_COUNT] = {"attn", "conv", "delta", "ew", "idx", "mm", "mm4", "mmcoop", "norm", "qkprep", "route", "inkattn", "inkconv", "inkmix", "inkvec", "dfconv", "pick", "mmcoopw", "deltareg", "attntile", "attncoop", "dense_attn", "conv3d", "bias_gelu", "half_mm", "nvfp4", "kdecode", "gqadec", "chain", "kgate", "kfast", "resnorm", "gqafast", "kprefill", "q8act", "mmdp4a", "attngqa", "nl_gemv", "nl_ops", "nl_coop", "lut_gemv", "mla", "exl3", "gdp", "nc_ops"};
        if (g->phase_forwards) {
            for (int i = 0; i < 16; i++) if (g->mmn[i]) fprintf(stderr, "gpu mm size class (4-bit proxy) ~%d KiB: %6ld intervals, %6.1f us each, %.2f ms per measured forward\n",
                    1 << i, g->mmn[i], 1e6 * g->mmt[i] / g->mmn[i], 1e3 * g->mmt[i] / g->phase_forwards);
            for (int i = 0; i < PL_COUNT; i++) if (g->pkn[i]) fprintf(stderr, "gpu kernel %-10s: %6ld intervals, %7.1f us each, %.2f ms per measured forward\n",
                    nm[i], g->pkn[i], 1e6 * g->pk[i] / g->pkn[i], 1e3 * g->pk[i] / g->phase_forwards);
        }
    }
    if (env_get("MOE_STATS"))   /* test hook */
        fprintf(stderr, "gpu moe: %ld grouped layer chunks, %ld/%ld expert uses on the GPU, %ld experts streamed (min %d rows), %ld refilled, kv %d positions, cache %d slots (%d used)\n",
                g->xp_layers, g->xp_gpu_uses, g->xp_gpu_uses + g->xp_cpu_uses, g->xp_streamed, g->xp_min, g->refilled, g->kv_cap, g->pool_n, g->pool_used);
    if (g->ec_prof && g->ec_lay) {   /* VKLLM_EC_PROF: where a decoding step's MoE layers spend their time */
        fprintf(stderr, "gpu decoding MoE (ms in all, %ld layer steps): wait for router %.0f, CPU experts %.0f, wait after %.0f, promotions %.0f; "
                "%.1f%% of layer steps with no miss; distinct experts per layer step: %.2f hit, %.2f missed; %ld copied in by the side queue\n",
                g->ec_lay, 1e3 * g->ec_tw1, 1e3 * g->ec_tcpu, 1e3 * g->ec_tw2, 1e3 * g->ec_tpro, 100.0 * g->ec_allhit / g->ec_lay,
                (double)g->ec_dhit / g->ec_lay, (double)g->ec_dmiss / g->ec_lay, g->pq_done);
        if (g->ec_prof > 1 && g->ec_lhit)
            for (int l = 0; g->m && l < g->m->c[C_LAYERS]; l++) if (g->ec_luse[l]) fprintf(stderr, "ecl %d %.1f\n", l, 100.0 * g->ec_lhit[l] / g->ec_luse[l]);
        if (g->ec_prof > 1)
            for (int c = 0; c < 2; c++) for (int i = 0; i < 48; i++) if (g->ec_hn[c][i] > 20)
                fprintf(stderr, "ecm copy %d, %d missed: %ld layer steps, CPU %.0f us, wait after %.0f us\n", c, i, g->ec_hn[c][i], 1e6 * g->ec_hc[c][i] / g->ec_hn[c][i], 1e6 * g->ec_hw[c][i] / g->ec_hn[c][i]);
    }
    if (g->xp_on && env_get("XP_PROF"))   /* VKLLM_XP_PROF: where a grouped prefill layer's time goes */
        fprintf(stderr, "gpu grouped prefill (ms in all): ahead layout %.0f, wait for router %.0f, layout %.0f, CPU experts %.0f, wait after %.0f; GPU copies %.0f, "
                "GPU shared + grouped experts %.0f; min %d rows, %ld experts kept in free cache slots\n",
                1e3 * g->xt_ahead, 1e3 * g->xt_w1, 1e3 * g->xt_lay, 1e3 * g->xt_cpu, 1e3 * g->xt_w2, 1e3 * g->xt_gcopy, 1e3 * g->xt_gexp,
                g->xp_min, g->xp_kept_n);
    if (g->xp_wave_layers)
        fprintf(stderr, "gpu wave: overlapped CPU experts with GPU record on %ld layers\n", g->xp_wave_layers);
    if (g->dbg > 0 && g->dbg < 4 && g->pn)
        fprintf(stderr, "gpu phases (host submit+wait ms per forward, %ld forwards): %s %.2f, attention %.2f, MLP %.2f, mixing %.2f\n", g->pn,
                g->m && g->m->short_conv ? "short convolution" : "DeltaNet",
                1e3 * g->pt[0] / g->pn, 1e3 * g->pt[1] / g->pn, 1e3 * g->pt[2] / g->pn, 1e3 * g->pt[3] / g->pn);
    if (g->dev) {
        if (g->pq_fenced && g->tfence && !gpu_failed(g)) { wait_one(g, g->tfence); g->pq_fenced = 0; }
        ecache_save_moe(g);
        if (g->op_private) {
            buf_free(g, &g->op_work_buf);
            buf_free(g, &g->op_io);
            buf_free(g, &g->op_upload);
            buf_free(g, &g->op_weights);
        } /* All successful submissions have already retired at a fence. */
        nl_full_free(g);
        ink_free(g);
        df_free(g);
        gpu_head_free(g);
        gpu_lora_clear(g);
        gpu_cvec_clear(g);
        free(g->rep); g->rep = NULL;   /* (its command buffers go with the pool) */
        free(g->xpred); free(g->xs_used); g->xpred = NULL; g->xs_used = NULL;
        { extern void vkv_tier_free_impl(Gpu *g); vkv_tier_free_impl(g); }
        for (int l = 0; l < MAX_LAYERS; l++) {
            buf_free(g, &g->L[l].wbuf); buf_free(g, &g->L[l].sbuf); buf_free(g, &g->L[l].kvbuf);
            if (g->L[l].vkv_file_open) { kv_file_close(&g->L[l].vkv_file); g->L[l].vkv_file_open = 0; }
            free(g->L[l].vkv_box); g->L[l].vkv_box = NULL;
            free(g->L[l].vkv_ram_idx); g->L[l].vkv_ram_idx = NULL;
            free(g->L[l].vkv_ret_pgs); g->L[l].vkv_ret_pgs = NULL;
        }
        buf_free(g, &g->vkv_stage);
        if (g->ws_lend) {
            buf_free(g, &g->scratch_pre); buf_free(g, &g->scratch_dec);
            memset(&g->scratch, 0, sizeof g->scratch);
        } else {
            buf_free(g, &g->scratch);
        }
        buf_free(g, &g->io); buf_free(g, &g->stage); buf_free(g, &g->xstage); buf_free(g, &g->xg);
        buf_free(g, &g->pool_gu); buf_free(g, &g->pool_dn);
        for (int i = 0; i < PL_COUNT; i++) if (g->pipe[i]) vkDestroyPipeline(g->dev, g->pipe[i], NULL);
        if (g->delta_wy) vkDestroyPipeline(g->dev, g->delta_wy, NULL);
        if (g->layout) vkDestroyPipelineLayout(g->dev, g->layout, NULL);
        if (g->qp) vkDestroyQueryPool(g->dev, g->qp, NULL);
        if (g->xqp) vkDestroyQueryPool(g->dev, g->xqp, NULL);
        if (g->fence) vkDestroyFence(g->dev, g->fence, NULL);
        if (g->tfence) vkDestroyFence(g->dev, g->tfence, NULL);
        if (g->tsem) vkDestroySemaphore(g->dev, g->tsem, NULL);
        for (int i = 0; i < TQ_N; i++) if (g->xs[i]) vkDestroySemaphore(g->dev, g->xs[i], NULL);
        for (int i = 0; i < 2; i++) if (g->xfence[i]) vkDestroyFence(g->dev, g->xfence[i], NULL);
        if (g->tpool) vkDestroyCommandPool(g->dev, g->tpool, NULL);
        free(g->pq_key); g->pq_key = NULL;
        if (g->pool) vkDestroyCommandPool(g->dev, g->pool, NULL);
        vkDestroyDevice(g->dev, NULL);
        free(g->pool_where); free(g->pool_key); free(g->pool_heat); free(g->pool_seen);
        free(g->pool_last); free(g->pool_class);
        free(g->cand); free(g->cpuflag); free(g->ptmp); free(g->pc);
        free(g->xcnt); free(g->xperm); free(g->xkeys); free(g->xreg); free(g->xp_kept);
        free(g->heat); free(g->ec_lhit);
    }
    if (g->inst) vkDestroyInstance(g->inst, NULL);
    free(g);
}

/* ------------------------------------------------------------------ sizes */
#define ALIGN(x) (((x) + 255) & ~(VkDeviceSize)255)
#define ALIGN64K(x) (((x) + 65535) & ~(VkDeviceSize)65535)
_Static_assert(WT_GG_Q4_K == 50 && WT_GG_Q6_K == 51, "GGUF matrix types must match mm_gguf.glsl");
static int gguf_k_type(int type) { return type == WT_GG_Q4_K || type == WT_GG_Q6_K; }
/* Q3 / Q2A on the GPU: [groups as in the file][per row: dsc, dmn, sc8 x nb][per row: mn8 x nb] */
static VkDeviceSize asym_G(int type) { return type == WT_Q3 ? 96 : 64; }
static VkDeviceSize mat_bytes_asym(int type, int64_t rows, int cols) {
    VkDeviceSize nb = (VkDeviceSize)cols / QBLOCK;
    return ALIGN((VkDeviceSize)rows * (nb / 8) * asym_G(type)) + ALIGN((VkDeviceSize)rows * (4 + nb)) + ALIGN((VkDeviceSize)rows * nb);
}
static VkDeviceSize mat_bytes_tq2(int64_t rows, int cols) {
    VkDeviceSize nb = (VkDeviceSize)cols / QBLOCK;
    return ALIGN((VkDeviceSize)rows * ((VkDeviceSize)cols / 4)) + ALIGN((VkDeviceSize)rows * nb * 2 + 2) + ALIGN((VkDeviceSize)rows * 4);
}
static VkDeviceSize mat_bytes(const QMat *q) {
    if (!q->data) return 0;
    int nb = q->cols / QBLOCK;
    int bt = weight_rp_base(q->type);
    switch (bt) {
    case WT_F32: return ALIGN((VkDeviceSize)q->rows * q->cols * 4);
    case WT_GG_Q4_K: case WT_GG_Q6_K: return ALIGN((VkDeviceSize)q->rows * q->row_bytes);
    case WT_Q8: return ALIGN((VkDeviceSize)q->rows * q->cols) + ALIGN((VkDeviceSize)q->rows * nb * 2 + 2);
    case WT_Q4: case WT_IQ4NL: case WT_KF4: return ALIGN((VkDeviceSize)q->rows * q->cols / 2) + ALIGN((VkDeviceSize)q->rows * nb * 2 + 2);
    case WT_Q3: case WT_Q2A: return mat_bytes_asym(bt, q->rows, q->cols);
    case WT_TQ2: return mat_bytes_tq2(q->rows, q->cols);
    case WT_EXL3: return ALIGN((VkDeviceSize)q->rows * q->row_bytes) + (q->aux_f16 ? ALIGN((VkDeviceSize)q->cols * 2) : 0);
    case WT_MXFP4: return ALIGN((VkDeviceSize)q->rows * q->cols / 2) + ALIGN((VkDeviceSize)q->rows * nb + 4);
    }
    return 0;
}
#define VEC(n) ALIGN((VkDeviceSize)(n) * 4)
typedef struct { const QMat *m; GMat *g; } MatRef;
typedef struct { const float *p; size_t n; Addr *g; } VecRef;
/* every tensor of a layer, in upload order */
static int layer_refs(const GpuGraph *m, const Layer *L, GLayer *G, MatRef *mr, VecRef *vr, int *nv, int with_ex) {
    int D = m->c[C_HIDDEN], W = m->W, nm = 0, n = 0;
    int nvh = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV], hd = L->hd, id = m->c[C_IDX_DIM];
    int CD = m->nemochonk ? (m->c[C_LIN_NK] * (dk + m->nc_gdp_nupd * dk + m->nc_gdp_nupd * dv)) : (2 * m->c[C_LIN_NK] * dk + nvh * dv);
    int K = m->c[C_CONV_K];
#define MR(f) do { mr[nm].m = &L->f; mr[nm].g = &G->f; nm++; } while (0)
#define VR(ptr, cnt, dst) do { if (ptr) { vr[n].p = (ptr); vr[n].n = (size_t)(cnt); vr[n].g = &(dst); n++; } } while (0)
    if (m->nemochonk) {
        int ns = m->nc_streams > 0 ? m->nc_streams : 3;
        VR(L->in_norm, D, G->in_norm); VR(L->post_norm, D, G->post_norm);
        VR(L->nc_ar, ns, G->nc_ar); VR(L->nc_aw, ns, G->nc_aw); VR(L->nc_am, ns, G->nc_am);
        VR(L->nc_fr, ns, G->nc_fr); VR(L->nc_fw, ns, G->nc_fw); VR(L->nc_fm, ns, G->nc_fm);
        VR(L->nc_sr, ns, G->nc_sr); VR(L->nc_sh_norm, D, G->nc_sh_norm);
        VR(L->nc_lat_norm, m->nc_latent, G->nc_lat_norm);
        VR(L->cvec, (size_t)L->cvec_k * D, G->cvec);
        if (L->full) {
            MR(q); MR(k); MR(v); MR(o);
            VR(L->q_norm, hd, G->q_norm); VR(L->k_norm, hd, G->k_norm);
            if (L->has_idx) {
                MR(idx_qk); MR(nc_idx_head);
                if (L->nc_idx_wk.data) MR(nc_idx_wk);
                VR(L->nc_idx_qin_w, D, G->nc_idx_qin_w); VR(L->nc_idx_qin_b, D, G->nc_idx_qin_b);
                VR(L->idx_kn, id, G->idx_kn); VR(L->idx_qn, id, G->idx_qn);
            }
        } else {
            MR(qkv); MR(z); MR(b); MR(a); MR(out);
            VR(L->conv_w, (size_t)CD * K, G->conv_w); VR(L->A_log, nvh, G->A_log);
            VR(L->dt_bias, nvh, G->dt_bias); VR(L->gnorm, (size_t)nvh * (size_t)dv, G->gnorm);
        }
        if (L->nc_has_ffn == 2) {
            MR(router); MR(nc_lat_in); MR(nc_lat_out);
            if (L->sh_up.data) { MR(sh_up); MR(sh_down); }
            if (with_ex) { MR(ex_gate_up); MR(ex_down); }
            VR(L->router_bias, m->c[C_EXPERTS], G->router_bias);
        } else if (L->nc_has_ffn == 1) {
            MR(mlp_up); MR(mlp_down);
        }
        *nv = n;
        return nm;
    }
    if (m->HCn > 1) {
        mr[nm].m = &L->attn_hc.down; mr[nm++].g = &G->ahc.down; mr[nm].m = &L->attn_hc.up; mr[nm++].g = &G->ahc.up;
        mr[nm].m = &L->attn_hc.inj; mr[nm++].g = &G->ahc.inj; mr[nm].m = &L->mlp_hc.down; mr[nm++].g = &G->mhc.down;
        mr[nm].m = &L->mlp_hc.up; mr[nm++].g = &G->mhc.up; mr[nm].m = &L->mlp_hc.inj; mr[nm++].g = &G->mhc.inj;
        VR(L->attn_hc.norm, W, G->ahc.norm); VR(L->mlp_hc.norm, W, G->mhc.norm);
    } else {
        VR(L->in_norm, D, G->in_norm); VR(L->post_norm, D, G->post_norm);
    }
    VR(L->cvec, (size_t)L->cvec_k * D, G->cvec);
    VR(L->pa_norm, D, G->pa_norm); VR(L->pf_norm, D, G->pf_norm);
    if (L->full) {
        if (m->mla) {
            MR(o); MR(mla_kva); MR(mla_kb); MR(mla_vb);
            if (L->mla_qa.data) { MR(mla_qa); MR(mla_qb); VR(L->mla_qa_norm, m->mla_q_rank, G->mla_qa_norm); }
            else { MR(q); }
            if (L->mla_kva_norm) VR(L->mla_kva_norm, m->mla_kv_rank, G->mla_kva_norm);
        } else {
            MR(q); MR(k); MR(v); MR(o);
            if (L->attn_gate.data) MR(attn_gate);
            VR(L->q_b, L->q.rows, G->q_b); VR(L->k_b, L->k.rows, G->k_b); VR(L->v_b, L->v.rows, G->v_b); VR(L->o_b, L->o.rows, G->o_b);
            VR(L->q_norm, hd, G->q_norm); VR(L->k_norm, hd, G->k_norm);
            if (L->ple_gate.data) { MR(ple_gate); MR(ple_proj); VR(L->ple_norm, D, G->ple_norm); }
            if (L->has_idx) { MR(idx_qk); VR(L->idx_qn, id, G->idx_qn); VR(L->idx_kn, id, G->idx_kn); }
        }
    } else if (m->short_conv) {
        MR(short_in); MR(short_out);
        VR(L->short_conv, (size_t)D * K, G->short_conv);
    } else {
        MR(qkv); MR(z); MR(b); MR(a); MR(out);
        VR(L->conv_w, (size_t)CD * K, G->conv_w); VR(L->A_log, nvh, G->A_log); VR(L->dt_bias, nvh, G->dt_bias);
        VR(L->gnorm, dv, G->gnorm);
    }
    if (L->moe) {
        MR(router); MR(shared_gate); MR(sh_gate); MR(sh_up); MR(sh_down); if (with_ex) { MR(ex_gate_up); MR(ex_down); }
        VR(L->router_bias, m->c[C_EXPERTS], G->router_bias);
        VR(L->router_scale_eff, D, G->rscale);
        VR(L->per_expert_scale, m->c[C_EXPERTS], G->ex_scale);
        VR(L->pre_ffn_norm2, D, G->pre_ffn_norm2);
        VR(L->pf_norm1, D, G->pf_norm1);
        VR(L->pf_norm2, D, G->pf_norm2);
    }
    else {
        MR(mlp_gate); MR(mlp_up); MR(mlp_down);
        VR(L->gate_b, L->mlp_gate.rows, G->gate_b); VR(L->up_b, L->mlp_up.rows, G->up_b); VR(L->down_b, L->mlp_down.rows, G->down_b);
    }
#undef MR
#undef VR
    *nv = n;
    return nm;
}
static int conv_slots_g(const GpuGraph *m) { int K = m->c[C_CONV_K]; return (K > 1 ? K - 1 : 1) + RING_EXTRA; }
static int conv_channels_g(const GpuGraph *m) {
    if (m->short_conv) return m->c[C_HIDDEN];
    if (m->nemochonk) return m->c[C_LIN_NK] * (m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DK] + m->nc_gdp_nupd * m->c[C_LIN_DV]);
    return 2 * m->c[C_LIN_NK] * m->c[C_LIN_DK] + m->c[C_LIN_NV] * m->c[C_LIN_DV];
}
/* the raw indexer keys of a whole batch are written before any block is compressed */
static int idx_slots_g(const GpuGraph *m) { return m->c[C_IDX_RATIO] + m->Bcap + RING_EXTRA; }
static int maxg_of(const GpuGraph *m) { return m->nemochonk ? m->ctx : (m->c[C_IDX_RATIO] > 0 ? m->ctx / m->c[C_IDX_RATIO] + 1 : 1); }
static int layer_kv_slots(const Layer *L, int cap) {
    return (L->kv_ring > 0 && L->kv_ring < cap) ? L->kv_ring : cap;
}
static VkDeviceSize kv_half(const GpuGraph *m, const Layer *L, int cap) {
    VkDeviceSize arch = (VkDeviceSize)layer_kv_slots(L, cap) * L->nkv * L->kv_row;
    VkDeviceSize front = (m && m->kvt == KV_BIPHASIC && m->kv_frontier > 0) ? (VkDeviceSize)kv_biphasic_front_bytes(L->nkv, L->hd, m->kv_frontier) : 0;
    return ALIGN(arch + front);
}
static VkDeviceSize kv_bytes(const GpuGraph *m, const Layer *L, int cap) { return 2 * kv_half(m, L, cap); }
static VkDeviceSize state_bytes(const GpuGraph *m, const Layer *L, int spec) {
    int nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int id = m->c[C_IDX_DIM];
    if (L->full && L->kv_src >= 0) return 256;   /* Gemma 4: reads the cache of an earlier layer */
    if (L->full) {
        VkDeviceSize s = kv_bytes(m, L, m->ctx);   /* K and V (f16, q8, q4 or biphasic rows) */
        if (L->has_idx) s += VEC((size_t)idx_slots_g(m) * id) + VEC((size_t)maxg_of(m) * id);
        return s;
    }
    VkDeviceSize ring = VEC((size_t)conv_slots_g(m) * conv_channels_g(m));
    if (m->short_conv) return ring;
    VkDeviceSize S = VEC((size_t)nv * dk * dv);
    int chain_bak = !m->ink && m->HCn == 1 && m->c[C_EXPERTS] == 0;
    return ring + S + (spec ? SPEC_MAX * S : 0) + (chain_bak ? (ring + S) : 0);
}
static VkDeviceSize layer_bytes(const GpuGraph *m, const Layer *L, int with_ex) {
    MatRef mr[40]; VecRef vr[32]; int nv; GLayer tmp;
    int nm = layer_refs(m, L, &tmp, mr, vr, &nv, with_ex);
    VkDeviceSize s = 0;
    for (int i = 0; i < nm; i++) s += mat_bytes(mr[i].m);
    for (int i = 0; i < nv; i++) s += VEC(vr[i].n);
    return s;
}
static size_t scratch_qx_elems_n(const GpuGraph *m, int Bc) {
    int D = m->c[C_HIDDEN], W = m->W;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = m->nemochonk ? (nk * (dk + m->nc_gdp_nupd * dk + m->nc_gdp_nupd * dv)) : (2 * nk * dk + nv * dv);
    int VD = nv * dv, nh = m->c[C_HEADS], hd = m->hdm;
    int E = m->c[C_EXPERTS], K = m->c[C_TOPK] > 0 ? m->c[C_TOPK] : 1, MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int I = m->imax;
    size_t max_c = (size_t)D;
    if ((size_t)W > max_c) max_c = (size_t)W;
    if ((size_t)VD > max_c) max_c = (size_t)VD;
    if ((size_t)CD > max_c) max_c = (size_t)CD;
    if ((size_t)nh * (size_t)hd > max_c) max_c = (size_t)nh * (size_t)hd;
    if ((size_t)I > max_c) max_c = (size_t)I;
    if ((size_t)SI > max_c) max_c = (size_t)SI;
    if ((size_t)m->gple_dim > max_c) max_c = (size_t)m->gple_dim;
    if (m->ink && (size_t)3 * (size_t)m->ink->D > max_c) max_c = (size_t)3 * (size_t)m->ink->D;
    if (m->df.on) {
        if ((size_t)m->df.feat_w > max_c) max_c = (size_t)m->df.feat_w;
        if ((size_t)m->df.I > max_c) max_c = (size_t)m->df.I;
    }
    size_t qx = (size_t)Bc * max_c;
    if (E > 0) {
        size_t moe_dn = (size_t)Bc * ((size_t)K * (size_t)MI + (size_t)(SI > 0 ? SI : 0));
        if (moe_dn > qx) qx = moe_dn;
    }
    return (qx + 31u) & ~(size_t)31u;
}
static size_t scratch_qx_elems(const GpuGraph *m) { return scratch_qx_elems_n(m, m->Bcap); }
/* shared scratch (rows = Bc) */
static VkDeviceSize scratch_layout_n(const GpuGraph *m, int Bc, Addr base, Addr *s) {
    int D = m->c[C_HIDDEN], W = m->W, HC = m->HCn, R = m->c[C_HC_RANK] > 0 ? m->c[C_HC_RANK] : 1;
    int nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = m->nemochonk ? (nk * (dk + m->nc_gdp_nupd * dk + m->nc_gdp_nupd * dv)) : (2 * nk * dk + nv * dv);
    int VD = nv * dv, nh = m->c[C_HEADS], nkv = m->nkvm, hd = m->hdm;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], IW = (ih + 1) * id, maxg = maxg_of(m);
    int E = m->c[C_EXPERTS], K = m->c[C_TOPK] > 0 ? m->c[C_TOPK] : 1, MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int I = m->imax;
    /* MoE layers write K expert rows per token, a dense MLP (also MiniCPM5's first layer, in a MoE model) one row of 2*I / I */
    size_t gu = m->nemochonk
        ? (size_t)Bc * (E > 0 && (size_t)K * MI > (size_t)I ? (size_t)K * MI : (size_t)I)
        : (size_t)Bc * (E > 0 && (size_t)K * 2 * MI > (size_t)2 * I ? (size_t)K * 2 * MI : (size_t)2 * I);
    size_t hs = (size_t)Bc * (E > 0 && (size_t)K * MI > (size_t)I ? (size_t)K * MI : (size_t)I);
    size_t n[S_N] = {0};
    n[S_H] = (size_t)Bc * W; n[S_X] = (size_t)Bc * D; n[S_NRM] = (size_t)Bc * W; n[S_MID] = (size_t)Bc * R;
    n[S_UPB] = (size_t)Bc * W; n[S_INJR] = (size_t)Bc * HC; n[S_INJ] = (size_t)Bc * HC; n[S_Y] = (size_t)Bc * D;
    n[S_QKV] = (size_t)Bc * CD; n[S_Z] = (size_t)Bc * VD; n[S_BA] = (size_t)Bc * (m->nemochonk ? (m->nc_gdp_nupd + 1) * nv : 2 * nv); n[S_CORE] = (size_t)Bc * VD;
    if (m->short_conv) { n[S_QKV] = (size_t)Bc * 3 * D; n[S_CORE] = (size_t)Bc * D; }
    if (m->scalar_gate) n[S_Z] = (size_t)Bc * nh;   /* packed scalar gate logits, never concurrent with DeltaNet */
    if (m->muse && (size_t)Bc * nh * hd > n[S_Z]) n[S_Z] = (size_t)Bc * nh * hd;
    n[S_QP] = (size_t)Bc * nh * hd * 2; n[S_KP] = (size_t)Bc * nkv * hd; n[S_VP] = (size_t)Bc * nkv * hd;
    if (m->vres) n[S_V0] = (size_t)Bc * nkv * hd;
    n[S_QH] = (size_t)Bc * nh * hd; n[S_AO] = (size_t)Bc * nh * hd;
    n[S_IDX] = (size_t)Bc * IW; n[S_IQ] = (size_t)Bc * ih * id; n[S_ISC] = (size_t)Bc * maxg; n[S_IFL] = (size_t)Bc * maxg;
    n[S_RL] = (size_t)Bc * (E > 0 ? E : 1); n[S_SG] = Bc; n[S_TOPI] = (size_t)Bc * K; n[S_TOPW] = (size_t)Bc * K;
    n[S_GU] = gu; n[S_GUS] = (size_t)Bc * 2 * SI; n[S_HS] = hs; n[S_HSS] = (size_t)Bc * SI;
    n[S_DS] = (size_t)Bc * K * (m->nemochonk ? (size_t)(m->nc_latent > 0 ? m->nc_latent : 768) : (size_t)D); n[S_DSS] = (size_t)Bc * D; n[S_CPUP] = (size_t)Bc * D; n[S_IDX2] = (size_t)Bc * K; n[S_W2] = (size_t)Bc * K;
    n[S_ATP] = (size_t)ATT_SPLIT_T * nh * ATT_SPLIT_MAX * (hd + 2);   /* softmax state of the position splits of a decode step (see attention) */
    n[S_RP] = (size_t)(m->ctx + 1) * 3; n[S_INVF] = (size_t)m->c[C_ROT_DIM] / 2 + 1; n[S_DYN] = 4;
    if (m->separate_rope) {   /* separate global RoPE table */
        n[S_INVFG] = (size_t)hd / 2 + 1;
        if (m->gple_dim) {
            size_t pw = (size_t)m->c[C_LAYERS] * m->gple_dim;
            size_t pg = (size_t)Bc * m->gple_dim;
            n[S_PLI] = (size_t)Bc * pw;
            n[S_PG] = pw > pg ? pw : pg;
            n[S_PG2] = pg;
        }
    }
    {
        size_t qx_elems = scratch_qx_elems_n(m, Bc);
        n[S_QX] = (qx_elems + 3u) / 4u;
        n[S_QXD] = qx_elems / 32u;
    }
    if (m->mla) {
        n[S_MLAQ]    = (size_t)Bc * nh * (size_t)(m->mla_nope + m->mla_rope);
        n[S_MLAQA]   = (size_t)Bc * (size_t)(m->mla_q_rank > 0 ? m->mla_q_rank : 1);
        n[S_MLAKVA]  = (size_t)Bc * (size_t)(m->mla_kv_rank + m->mla_rope);
        n[S_MLAQN]   = (size_t)Bc * nh * (size_t)m->mla_nope;
        n[S_MLAQABS] = (size_t)Bc * nh * (size_t)m->mla_kv_rank;
        n[S_MLAQPE]  = (size_t)Bc * nh * (size_t)m->mla_rope;
        n[S_MLAOLAT] = (size_t)Bc * nh * (size_t)m->mla_kv_rank;
        n[S_MLAVOUT] = (size_t)Bc * nh * (size_t)m->mla_v_dim;
        if ((size_t)Bc * nh * (size_t)m->mla_v_dim > n[S_AO]) n[S_AO] = (size_t)Bc * nh * (size_t)m->mla_v_dim;
    }
    if (m->nemochonk) {
        int ns = m->nc_streams > 0 ? m->nc_streams : 3;
        int lat = m->nc_latent > 0 ? m->nc_latent : 768;
        int topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        n[S_NCH]     = (size_t)Bc * (size_t)ns * (size_t)D;
        n[S_NC_PRE]  = (size_t)Bc * (size_t)ns * (size_t)D;
        n[S_NCLAT]   = (size_t)Bc * (size_t)(K + 1) * (size_t)lat;
        n[S_NC_IDXW] = (size_t)Bc * (size_t)(ih > 0 ? ih : 1);
        n[S_NC_SC]   = (size_t)Bc * (size_t)m->ctx;
        n[S_NC_SEL]  = (size_t)Bc * (size_t)topk;
        n[S_NC_NSEL] = (size_t)Bc;
        n[S_NCHR]    = (size_t)ns;
    }
    VkDeviceSize off = 0;
    for (int i = 0; i < S_N; i++) { if (s) s[i] = base + off; off += VEC(n[i] ? n[i] : 1); }
    return off;
}
static VkDeviceSize scratch_layout(const GpuGraph *m, Addr base, Addr *s) { return scratch_layout_n(m, m->Bcap, base, s); }

static inline int pool_ex_d(const GpuGraph *m) { return (m->nemochonk && m->nc_latent > 0) ? m->nc_latent : m->c[C_HIDDEN]; }
static inline int pool_gu_rows(const GpuGraph *m) { return m->nemochonk ? m->c[C_MOE_INTER] : 2 * m->c[C_MOE_INTER]; }
static VkDeviceSize expert_bytes(const Layer *L) { return mat_bytes(&L->ex_gate_up) + mat_bytes(&L->ex_down); }
/* bytes per row of the GPU layout's parts: quantized data, scales, minimums (Q3 / Q2A only) */
typedef struct { VkDeviceSize d, s, m; } RowSz;
static RowSz row_sz(int type, int cols) {
    int nb = cols / QBLOCK;
    int bt = weight_rp_base(type);
    RowSz r = {0, 0, 0};
    if (bt == WT_Q3 || bt == WT_Q2A) { r.d = (VkDeviceSize)(nb / 8) * asym_G(bt); r.s = 4 + (VkDeviceSize)nb; r.m = (VkDeviceSize)nb; }
    else if (bt == WT_TQ2) { r.d = (VkDeviceSize)cols / 4; r.s = (VkDeviceSize)nb * 2; r.m = 4; }
    else if (bt == WT_MXFP4) { r.d = (VkDeviceSize)cols / 2; r.s = (VkDeviceSize)nb; }
    else { r.d = bt == WT_Q8 ? (VkDeviceSize)cols : (VkDeviceSize)cols / 2; r.s = (VkDeviceSize)nb * 2; }
    return r;
}
/* expert e (rows_e rows) of q, split into the parts of the GPU layout */
static void expert_split(const QMat *q, int e, int rows_e, uint8_t *d, uint8_t *s, uint8_t *mn) {
    RowSz z = row_sz(q->type, q->cols);
    if (weight_is_rp(q->type)) {
        uint8_t stack_buf[36864];
        uint8_t *raw_buf = q->row_bytes <= sizeof stack_buf ? stack_buf : (uint8_t *)malloc(q->row_bytes);
        if (!raw_buf) return;
        for (int r = 0; r < rows_e; r++) {
            int64_t gr = (int64_t)e * rows_e + r;
            weight_unrepack_row(q->type, q->data + (size_t)(gr & ~(int64_t)3) * q->row_bytes, (int)(gr & 3), q->cols, raw_buf);
            memcpy(s + r * z.s, raw_buf, (size_t)z.s);
            memcpy(d + r * z.d, raw_buf + z.s, (size_t)z.d);
        }
        if (raw_buf != stack_buf) free(raw_buf);
        return;
    }
    if (q->type == WT_TQ2) {
        for (int r = 0; r < rows_e; r++) {
            const uint8_t *row = q->data + (size_t)((int64_t)e * rows_e + r) * q->row_bytes;
            memcpy(mn + r * z.m, row, (size_t)z.m);
            memcpy(s + r * z.s, row + z.m, (size_t)z.s);
            memcpy(d + r * z.d, row + z.m + z.s, (size_t)z.d);
        }
        return;
    }
    if (q->type == WT_MXFP4) {
        int nb = q->cols / QBLOCK;
        for (int r = 0; r < rows_e; r++) {
            const uint8_t *row = q->data + (size_t)((int64_t)e * rows_e + r) * q->row_bytes;
            uint8_t *sd = s + r * z.s, *dd = d + r * z.d;
            for (int bi = 0; bi < nb; bi++) {
                sd[bi] = row[(size_t)bi * 17u];
                memcpy(dd + (size_t)bi * 16u, row + (size_t)bi * 17u + 1u, 16u);
            }
        }
        return;
    }
    for (int r = 0; r < rows_e; r++) {
        const uint8_t *row = q->data + (size_t)((int64_t)e * rows_e + r) * q->row_bytes;
        memcpy(s + r * z.s, row, (size_t)z.s);
        if (z.m) { memcpy(mn + r * z.m, row + z.s, (size_t)z.m); memcpy(d + r * z.d, row + z.s + z.m, (size_t)z.d); }
        else memcpy(d + r * z.d, row + z.s, (size_t)z.d);
    }
}
void gpu_stats(Gpu *g, double *wait_ms, double *cpu_ms, long *syncs, double *cache_hit_pct, long *promotions) {
    *wait_ms = g->t_wait * 1e3; *cpu_ms = g->t_cpu * 1e3; *syncs = g->nsync;
    *cache_hit_pct = g->pool_n && g->uses ? 100.0 * g->hits / g->uses : -1; *promotions = g->promos;
    g->t_wait = g->t_cpu = 0; g->nsync = 0; g->hits = g->uses = g->promos = 0;
}
void gpu_moe_stats(Gpu *g, long *xp_layers, long *streamed, long *gpu_uses, long *cpu_uses, long *refilled, int *kv_cap) {
    *xp_layers = g->xp_layers; *streamed = g->xp_streamed; *gpu_uses = g->xp_gpu_uses; *cpu_uses = g->xp_cpu_uses; *refilled = g->refilled; *kv_cap = g->kv_cap;
    g->xp_layers = g->xp_streamed = g->xp_gpu_uses = g->xp_cpu_uses = g->refilled = 0;
}

/* Decides what goes into GPU memory. Dense weights (attention / DeltaNet / hyper-connections / router /
   shared expert) of as many layers as fit come first - they are small (~24 MB a layer for Qwen4-35B-A3B)
   and every token reads all of them. What is left holds the routed experts (432 MB a layer): whole
   layers, the last ones first. The experts of the other layers stay in RAM and run on the CPU. */
/* Shared-RAM reserve. Discrete cards keep their own 60 percent expert cap.
   A missing host reading is unknown, not permission to use the shared heap. */
#define MEM_AUDIT_RESERVE (4096ull << 20)

static const char *memory_audit_class(const Gpu *g, int host_known, uint64_t host_total) {
    if (!g) return "unknown";
    if (!g->uma)
        return (g->vram >= (7ull << 30) && g->vram < (9ull << 30)) ? "discrete_8gb" : "discrete";
    if (!host_known) return "uma_host_unknown";
    return (host_total >= (14ull << 30) && host_total < (18ull << 30)) ? "uma_16gb" : "uma";
}

static void memory_audit(const Gpu *g, const char *path, uint64_t cap, uint64_t reserve,
                         int admitted, const char *reason) {
    if (!sys_memory_reporting()) return;
    SysMemorySnapshot mem;
    sys_memory_snapshot(&mem);
    int tot = (mem.valid & SYS_MEM_HOST_TOTAL) != 0;
    int av = (mem.valid & SYS_MEM_HOST_AVAILABLE) != 0;
    char total[24] = "unknown", avail[24] = "unknown";
    if (tot) snprintf(total, sizeof total, "%" PRIu64, mem.host_total_bytes);
    if (av) snprintf(avail, sizeof avail, "%" PRIu64, mem.host_available_bytes);
    fprintf(stderr, "MEMORY_AUDIT path=%s class=%s uma=%d vram=%" PRIu64
            " host_total=%s host_available=%s reserve=%" PRIu64
            " cap=%" PRIu64 " admitted=%d reason=%s units=bytes\n",
            path, memory_audit_class(g, tot, tot ? mem.host_total_bytes : 0),
            g && g->uma, g ? (uint64_t)g->vram : 0ull,
            total, avail, reserve, cap, admitted, reason ? reason : "none");
}

/* Shrink a shared-heap budget by the 4 GiB reserve. Discrete budgets are unchanged. */
static VkDeviceSize uma_budget(const Gpu *g, VkDeviceSize budget, int *unknown) {
    if (unknown) *unknown = 0;
    if (!g || !g->uma) return budget;
    uint64_t avail = sys_ram_avail();
    if (!avail) {
        if (unknown) *unknown = 1;
        return 0;
    }
    uint64_t room = avail > MEM_AUDIT_RESERVE ? avail - MEM_AUDIT_RESERVE : 0;
    return room < budget ? (VkDeviceSize)room : budget;
}

int gpu_layer_experts(const Gpu *g, int layer) {
    return g && layer >= g->first && layer < g->last && g->L[layer].on && g->L[layer].ex_res;
}
int gpu_expert_slots(const Gpu *g) { return g ? g->pool_n : 0; }

int gpu_plan_range(Gpu *g, GpuGraph *m, int range_end, int want, int want_ex, int want_cache_mb, uint64_t auto_cache_base) {
    g->evidence.plan_known = 0;
    g->evidence.requested_layers = want;
    g->evidence.requested_expert_layers = want_ex;
    g->evidence.requested_cache_mib = want_cache_mb;
    g->evidence.model_layers = m->c[C_LAYERS];
    int total_NL = m->c[C_LAYERS];
    int NL = (range_end > 0 && range_end <= total_NL) ? range_end : total_NL;
    int maxn = NL;
    if ((!m->mla && m->hdm > 512) || (m->mla && m->hdm > 1024) || m->c[C_LIN_DK] > 512 || m->c[C_LIN_DV] > 256 || m->c[C_IDX_DIM] > 512 ||
        m->c[C_EXPERTS] > 1024 || m->HCn > 8) {
        fprintf(stderr, "gpu: this model's layer sizes are not supported by the GPU code; using the CPU\n");
        return 0;
    }
    {
        int has_tq2 = 0;
        for (int l = 0; l < NL && !has_tq2; l++) {
            const Layer *L = &m->layers[l];
            if (L->q.type == WT_TQ2 || L->k.type == WT_TQ2 || L->v.type == WT_TQ2 || L->o.type == WT_TQ2 ||
                L->mlp_gate.type == WT_TQ2 || L->mlp_up.type == WT_TQ2 || L->mlp_down.type == WT_TQ2 ||
                L->ex_gate_up.type == WT_TQ2 || L->ex_down.type == WT_TQ2 ||
                L->ex_cold_gu.type == WT_TQ2 || L->ex_cold_dn.type == WT_TQ2)
                has_tq2 = 1;
        }
        if (has_tq2 && (!g->pipe[PL_LUT_GEMV] || m->lut_mode == LUT_MODE_OFF)) {
            fprintf(stderr, "gpu: native ternary / BitNet layers run on the CPU LUT engine (pass --lut auto or --lut on for Vulkan FLUTE); using the CPU\n");
            return 0;
        }
    }
    VkDeviceSize budget = (VkDeviceSize)(g->vram * 0.85);
    VkDeviceSize live_cache = 0;
    VkDeviceSize proc_usage = 0;
    if (g->has_budget) {   /* what the OS lets this program have now, minus some room for the driver */
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(g->phys, &mp2);
        VkDeviceSize best = 0;
        VkDeviceSize usage = 0;
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
            if ((mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[i] > best) {
                best = mb.heapBudget[i];
                usage = mb.heapUsage[i];
            }
        VkDeviceSize lim = vram_limit_bytes();
        if (lim && best > lim) best = lim;
        proc_usage = usage;
        VkDeviceSize reserve = 384ull << 20;
        VkDeviceSize avail = best > usage ? best - usage : 0;
        if (lim && avail > lim) avail = lim;
        if (avail > reserve && avail - reserve < budget) budget = avail - reserve;
        else if (best > 0 && avail <= reserve) budget = 0;
        if (auto_cache_base) live_cache = gpu_auto_cache_room(g->vram, best, usage, auto_cache_base);
        fprintf(stderr, "gpu: %.1f GB of GPU memory, the system lets this program use %.1f GB", g->vram / 1e9, best / 1e9);
        if (lim) fprintf(stderr, " [capped by --vram-limit %llu MiB]", (unsigned long long)(lim >> 20));
        fprintf(stderr, "\n");
    }
    int host_unknown = 0;
    budget = uma_budget(g, budget, &host_unknown);
    if (host_unknown)
        fprintf(stderr, "gpu: shared-memory GPU, host availability unknown; not placing layers\n");
    g->vkv_on = 0;
    g->vkv_active = 0;
    if (!(env_get("GPU_VIRTUAL_KV") && !strcmp(env_get("GPU_VIRTUAL_KV"), "0"))) {
        if (!g->vkv_max) {
            const char *ov = env_get("GPU_KV_MAX");
            if (ov && atoi(ov) > 0) gpu_kv_virtual(g, atoi(ov), NULL);
        }
        if (g->vkv_max >= 256 && m->ctx > g->vkv_max && !g->po && !m->ink && !m->gple_dim) {
            int any_vkv = 0;
            for (int l = 0; l < NL; l++)
                if (m->layers[l].full && m->layers[l].kv_src < 0 && !m->layers[l].window) any_vkv = 1;
            if (any_vkv) g->vkv_on = 1;
        }
    }
    VkDeviceSize pre_ssz = scratch_layout(m, 0, NULL);
    VkDeviceSize xg_sz = (!m->nemochonk && g->xp_on && m->c[C_EXPERTS] > 0) ? (VkDeviceSize)m->Bcap * m->c[C_TOPK] * m->c[C_HIDDEN] * 4 : 0;
    VkDeviceSize used0 = pre_ssz + 64 * 1024 * 1024 + xg_sz, used = used0;  /* + staging + grouped prefill rows (xp_setup) */
    int spec = m->mtp_present || m->df.present, n = 0;
    g->df_fit = 0;
    VkDeviceSize df0 = 0;
    if (g->df_need && g->df_force && used + g->df_need <= budget) { df0 = g->df_need; g->df_fit = 1; }   /* draft_gpu_layers > 0: the draft first */
    for (int pass = 0; pass < 2; pass++) {
        used = used0 + df0; n = 0;
        for (int l = NL - 1; l >= NL - maxn; l--) {
            const Layer *L = &m->layers[l];
            VkDeviceSize sb = state_bytes(m, L, spec);
            if (g->vkv_on && L->full && L->kv_src < 0 && !L->window && m->kvt != KV_BIPHASIC)
                sb = sb - kv_bytes(m, L, m->ctx) + kv_bytes(m, L, g->vkv_max);
            VkDeviceSize need = layer_bytes(m, L, 0) + sb;
            if (want > 0 && n >= want) break;
            if (used + need > budget) break;
            used += need; n++;
        }
        /* A model that does not fit whole shares the card with the CPU anyway: other programs (the desktop, a browser) keep part of the card, and
           once this program's memory reaches that, the driver spills layers into system memory over PCIe (Gemma 4 12B q4 on an 8 GB RTX 4060 with
           2.3 GB used by the desktop: 36 layers write 18 tok/s, 38 layers 10, 40 layers 4). So the last 15% are not used for it. */
        VkDeviceSize safe_tot = (VkDeviceSize)(g->vram * 0.70);
        VkDeviceSize safe = safe_tot > proc_usage ? safe_tot - proc_usage : 0;
        if (pass == 0 && want < 0 && n < maxn && safe < budget) budget = safe; else break;
    }
    if (want > 0 && n < want && n < maxn)
        fprintf(stderr, "gpu: only %d of the %d requested layers fit in %.1f GB of GPU memory\n", n, want, g->vram / 1e9);
    if (m->vres && n > 0 && n < total_NL) {
        if (want > 0) fprintf(stderr, "gpu: value-residual models require all %d layers in GPU memory; using the CPU\n", total_NL);
        n = 0;
    }
    /* automatic: the DFlash draft after the dense layers (it runs every step), before the routed experts and their cache */
    if (g->df_need && !g->df_force && used + g->df_need <= budget) { used += g->df_need; g->df_fit = 1; }
    int nex = 0, E = m->c[C_EXPERTS];
    const Layer *LM = NULL;
    for (int l = NL - 1; l >= NL - n && !LM; l--) if (m->layers[l].moe) LM = &m->layers[l];
    /* the cache holds one pair of types (gate_up, down): the one most layers have (a mixed file keeps its first and last layers in Q4) */
    {
        int best = 0;
        LM = NULL;
        for (int l = NL - 1; l >= NL - n; l--) {
            if (!m->layers[l].moe) continue;
            int c = 0;
            for (int k = NL - 1; k >= NL - n; k--)
                c += m->layers[k].moe && weight_rp_base(m->layers[k].ex_gate_up.type) == weight_rp_base(m->layers[l].ex_gate_up.type) &&
                     weight_rp_base(m->layers[k].ex_down.type) == weight_rp_base(m->layers[l].ex_down.type);
            if (c > best) { best = c; LM = &m->layers[l]; }
        }
    }
#define CACHE_TYPE_BASE(t) ((t) == WT_Q4 || (t) == WT_Q8 || (t) == WT_Q3 || (t) == WT_Q2A || (t) == WT_IQ4NL || (t) == WT_KF4 || (t) == WT_TQ2 || (t) == WT_MXFP4)
#define CACHE_TYPE(t) CACHE_TYPE_BASE(weight_rp_base(t))
    int cache_ok = LM && E > 0 && CACHE_TYPE(LM->ex_gate_up.type) && CACHE_TYPE(LM->ex_down.type) && want_cache_mb != 0;
    /* the hot-expert cache takes the memory that whole layers of experts would (unless gpu_experts asks for some) */
    if (want_ex < 0 && cache_ok) want_ex = 0;
    for (int l = NL - 1; l >= NL - n && want_ex != 0; l--) {
        const Layer *L = &m->layers[l];
        if (!L->moe || L->ex_tier) continue;
        VkDeviceSize eb = expert_bytes(L);
        /* automatic: stop at 60% of the card. Measured on an 8 GB RTX 4060 with a browser open (2.3 GB used by other programs):
           3 expert layers 35.6 tok/s, 5 layers 34.6, 7 layers 29.3 - more memory in use slows the whole GPU side down. */
        if ((want_ex > 0 && nex >= want_ex) || used + eb > budget || (want_ex < 0 && used + eb > (VkDeviceSize)(g->vram * 0.60))) break;
        used += eb; g->L[l].ex_res = 1; nex++;
    }
    /* Layers are placed as if each attention cache had the whole context; the cache starts at kv_start positions
       and grows with the conversation (kv_grow), so until then the difference can hold experts (given back when needed).
       When M1.1 virtual KV is active, non-window owning attention layers are permanently sized to vkv_max. */
    VkDeviceSize spare = 0;
    int all_vkv = g->vkv_on;
    for (int l = NL - 1; l >= NL - n && all_vkv; l--) {
        const Layer *L = &m->layers[l];
        if (L->full && L->kv_src < 0 && L->window > 0) all_vkv = 0;
    }
    g->kv_cap = all_vkv ? g->vkv_max : m->ctx;
    if (!all_vkv && g->kv_start > 0 && g->kv_start < m->ctx) {
        g->kv_cap = g->kv_start;
        for (int l = NL - 1; l >= NL - n; l--) {
            const Layer *L = &m->layers[l];
            if (L->full && L->kv_src < 0 && !(g->vkv_on && !L->window && m->kvt != KV_BIPHASIC))
                spare += kv_bytes(m, L, m->ctx) - kv_bytes(m, L, g->kv_cap);
        }
    }
    used -= spare;
    g->pool_n = 0;
    g->optional_pool_bytes = 0;
    g->ws_lend = 0;
    if (cache_ok) {
        int e_hot = (LM->ex_tier && m->c[C_HIDDEN] > 0) ? (int)(LM->ex_down.rows / (int64_t)m->c[C_HIDDEN]) : E;
        if (e_hot <= 0) e_hot = E;
        VkDeviceSize slot = (mat_bytes(&LM->ex_gate_up) + mat_bytes(&LM->ex_down)) / (VkDeviceSize)e_hot;
        VkDeviceSize eligible = 0;
        for (int l = NL - 1; l >= NL - n; l--)
            if (!g->L[l].ex_res && m->layers[l].moe && weight_rp_base(m->layers[l].ex_gate_up.type) == weight_rp_base(LM->ex_gate_up.type) &&
                weight_rp_base(m->layers[l].ex_down.type) == weight_rp_base(LM->ex_down.type)) {
                int le = (m->layers[l].ex_tier && m->c[C_HIDDEN] > 0) ? (int)(m->layers[l].ex_down.rows / (int64_t)m->c[C_HIDDEN]) : E;
                eligible += (VkDeviceSize)(le > 0 ? le : E);
            }
        if (!auto_cache_base && !LM->ex_tier) eligible = (VkDeviceSize)E * n;
        /* M1.2b: workspace-to-expert-cache lending discounts the borrowed prefill workspace from used when sizing pool_n */
        VkDeviceSize ws_saved = 0, pre_need = 0, slot_d = 0;
        int ws_want = g->xp_on && !m->ink && !m->nemochonk && m->Bcap > SPEC_MAX + 1 &&
                      !(env_get("GPU_WS_LEND") && !strcmp(env_get("GPU_WS_LEND"), "0"));
        if (ws_want) {
            const char *xpt_e = env_get("XP_T");
            int xp_t_est = xpt_e ? atoi(xpt_e) : 16;
            if (xp_t_est < 9) xp_t_est = 9;
            if (xp_t_est > SPEC_MAX + 1) ws_want = 0;
        }
        if (ws_want) {
            VkDeviceSize dec_ssz = scratch_layout_n(m, SPEC_MAX + 1, 0, NULL);
            if (pre_ssz + xg_sz > ALIGN64K(dec_ssz) + (16ull << 20)) {
                ws_saved = (pre_ssz + xg_sz) - ALIGN64K(dec_ssz);
                pre_need = ALIGN64K(pre_ssz) + ALIGN64K(xg_sz);
                slot_d = (VkDeviceSize)(2 * m->c[C_MOE_INTER]) * row_sz(LM->ex_gate_up.type, m->c[C_HIDDEN]).d;
            }
        }
        VkDeviceSize used_eff = used;
        int try_ws = ws_saved > 0 && slot_d > 0;
        for (int ws_pass = try_ws ? 1 : 0; ws_pass >= 0; ws_pass--) {
            used_eff = ws_pass && used > ws_saved ? used - ws_saved : used;
            VkDeviceSize cap = (VkDeviceSize)(g->vram * 0.60);   /* automatic: 60% avoids WDDM PCIe eviction when desktop apps hold VRAM */
            cap = cap > used_eff ? cap - used_eff : 0;
            if (m->nemochonk && g->has_budget && want_cache_mb < 0) {
                /* On <=10 GB GPUs (budget - used_eff <= 3 GiB), CPU two-step word scoring (<0.5 ms/tok)
                   is far cheaper than losing ~215 hot MXFP4 expert slots; reserve GPU lm_head on >=12 GB GPUs. */
                VkDeviceSize hres = spare + (640ull << 20);
                if (n == NL && m->lm_head.data && budget > used_eff + (3ull << 30)) {
                    QMat lh = m->lm_head; lh.rows = m->c[C_VOCAB];
                    hres += (640ull << 20) + mat_bytes(&lh) + VEC((size_t)(SPEC_MAX + 1) * (size_t)m->c[C_VOCAB]);
                }
                VkDeviceSize lim = (VkDeviceSize)(g->vram * 0.78);
                if (budget > hres && budget - hres < lim) lim = budget - hres;
                else if (budget <= hres) lim = 0;
                if (lim > used_eff && lim - used_eff > cap) cap = lim - used_eff;
            }
            if (want_cache_mb > 0) cap = (VkDeviceSize)want_cache_mb << 20;
            if (used_eff + cap > budget) cap = budget > used_eff ? budget - used_eff : 0;
            if (auto_cache_base && cap > live_cache) cap = live_cache;
            VkDeviceSize slots = slot ? cap / slot : 0;
            if (slots) slots--;  /* zero slot for misses */
            if (slots > eligible) slots = eligible;
            int np = slots > INT16_MAX ? INT16_MAX : (int)slots; /* pool_where */
            if (ws_pass) {
                int lent_ws = (int)((pre_need + slot_d - 1) / slot_d) + 1;
                if (np < lent_ws + 96) continue;   /* not enough slots to lend safely; retry without lending */
                g->ws_lend = 1;
                used = used_eff;
            }
            if (np >= 16) {
                g->pool_n = (int)np; used += (VkDeviceSize)(np + 1) * slot;
                if (auto_cache_base) g->optional_pool_bytes = (VkDeviceSize)(np + 1) * slot;
                g->pool_tg = weight_rp_base(LM->ex_gate_up.type); g->pool_td = weight_rp_base(LM->ex_down.type);
                for (int l = NL - 1; l >= NL - n; l--)
                    g->L[l].cacheable = m->layers[l].moe && weight_rp_base(m->layers[l].ex_gate_up.type) == g->pool_tg && weight_rp_base(m->layers[l].ex_down.type) == g->pool_td;
            }
            break;
        }
    }
    if (auto_cache_base)
        fprintf(stderr, "gpu: hot-expert cache: %d slots, Auto cap %d MiB, live allowance %llu MiB%s\n",
                g->pool_n, want_cache_mb, (unsigned long long)(live_cache >> 20),
                !cache_ok ? " (unsupported expert format or no eligible layers)" :
                !g->pool_n ? " (insufficient space for 16 slots)" : "");
    g->vram_used = used; g->vram_limit = budget > used ? budget : used;
    g->evidence.plan_known = 1;
    g->evidence.planned_layers = n;
    g->evidence.planned_slots = g->pool_n;
    g->evidence.planned_bytes = used;
    g->evidence.plan_limit = budget;
    memory_audit(g, "classic", (uint64_t)budget, g->uma ? MEM_AUDIT_RESERVE : 0,
                 n > 0, host_unknown ? "host_unknown" : (n > 0 ? "fit" : "budget"));
    return n;
}
int gpu_plan(Gpu *g, GpuGraph *m, int want, int want_ex, int want_cache_mb, uint64_t auto_cache_base) {
    return gpu_plan_range(g, m, m ? m->c[C_LAYERS] : 0, want, want_ex, want_cache_mb, auto_cache_base);
}
void gpu_moe_options(Gpu *g, int prefill, int refill, int kv_initial) {
    if (!g) return;
    const char *e;
    g->xp_on = prefill; g->refill_max = refill ? 0 : -1; g->kv_start = kv_initial;
    if ((e = env_get("XP"))) g->xp_on = atoi(e);
    if ((e = env_get("PROMPT_REFILL"))) g->refill_max = atoi(e) > 0 ? atoi(e) : (atoi(e) < 0 ? 0 : -1);
    if ((e = env_get("KV_INITIAL"))) g->kv_start = atoi(e);
}
void gpu_kv_virtual(Gpu *g, int max_tokens, const char *cache_dir) {
    if (!g) return;
    const char *dis = env_get("GPU_VIRTUAL_KV");
    if (dis && !strcmp(dis, "0")) { g->vkv_max = 0; return; }
    const char *ov = env_get("GPU_KV_MAX");
    if (ov && atoi(ov) > 0) max_tokens = atoi(ov);
    if (max_tokens <= 0) { g->vkv_max = 0; return; }
    if (max_tokens < 256) max_tokens = 256;
    max_tokens = (max_tokens + 63) & ~63;
    g->vkv_max = max_tokens;
    g->vkv_ret_cap = ((max_tokens - 64) / 2) & ~15;
    if (g->vkv_ret_cap < 32) g->vkv_ret_cap = 32;
    g->vkv_hot_cap = (max_tokens - 64 - g->vkv_ret_cap) & ~15;
    if (g->vkv_hot_cap < 64) g->vkv_hot_cap = 64;
    g->vkv_hot_base = 64 + g->vkv_ret_cap;
    const char *rf = env_get("KV_REFRESH");
    g->vkv_refresh = (rf && atoi(rf) > 0) ? atoi(rf) : 8;
    if (cache_dir && *cache_dir && !g->vkv_dir[0]) snprintf(g->vkv_dir, sizeof g->vkv_dir, "%s", cache_dir);
    if (g->vkv_ram_cap_bytes == 0 && !g->vkv_async_on) {
        const char *rm = env_get("KV_RAM_MB");
        int mb = (rm && *rm) ? atoi(rm) : 1024;
        if (mb < 0) mb = 0;
        g->vkv_ram_cap_bytes = (uint64_t)mb * (1024ull * 1024ull);
        g->vkv_async_on = 1;
    }
}
void gpu_vkv_set_tier_config(Gpu *g, int ram_mb, const char *nvme_dir, int async_nvme) {
    if (!g) return;
    const char *rm = env_get("KV_RAM_MB");
    if (rm && *rm) ram_mb = atoi(rm);
    if (ram_mb < 0) ram_mb = 0;
    g->vkv_ram_cap_bytes = (uint64_t)ram_mb * (1024ull * 1024ull);
    g->vkv_async_on = async_nvme ? 1 : 0;
    if (nvme_dir && nvme_dir[0]) snprintf(g->vkv_dir, sizeof g->vkv_dir, "%s", nvme_dir);
}
void gpu_vkv_stats(const Gpu *g, uint64_t *spills, uint64_t *ram_hits, uint64_t *nvme_hits, uint64_t *async_writes, uint64_t *ram_bytes) {
    if (spills) *spills = g ? g->vkv_spills : 0;
    if (ram_hits) *ram_hits = g ? g->vkv_ram_hits : 0;
    if (nvme_hits) *nvme_hits = g ? g->vkv_nvme_hits : 0;
    if (async_writes) *async_writes = g ? g->vkv_async_writes : 0;
    if (ram_bytes) *ram_bytes = g ? g->vkv_ram_used_bytes : 0;
}
#define XP_MIN_DEFAULT 32   /* grouped prefill: stream an uncached expert when this many rows of a chunk chose it */
/* VKLLM_XP_BAL=N (an experiment, off by default): per layer and chunk, the uncached experts are streamed most chosen first
   while the GPU's estimated time stays below the CPU's. Fixed estimates (so the split is the same every run), in the CPU's
   time for one row of one expert: an expert on the CPU costs XB_CPU + 1 per row, one on the GPU XB_GPU, plus N when it
   is copied over PCIe first. Measured on an RTX 4060 (PCIe 4.0 x8) + i9-14900KF, Qwen4-35B 2K prompt: ~170 us per
   1.77 MB copy and ~56 us of GPU work per expert; the CPU's ~4 us per row and ~60 us per expert vary a lot with the
   machine's other load. N = 47 kept the GPU's wait after the CPU's experts under ~50 ms of ~2.5 s, but the prompt was
   not measurably faster than the fixed cutoff 32 (medians of 5, alternated, 2K prompt), so it is not the default. */
#define XB_CPU 11
#define XB_GPU 7
void gpu_moe_min(Gpu *g, int min_rows) { if (g) g->xp_min_opt = min_rows < 0 ? -1 : min_rows; }

/* ------------------------------------------------------------------ uploads */
#define STAGE_SIZE (64u << 20)
static int stage_flush(Gpu *g) {
    if (!g->ncopies) return 0;
    if (cmd_begin(g)) return -1;
    for (int i = 0; i < g->ncopies; i++) {
        VkBufferCopy c = {g->copies[i].src, g->copies[i].off, g->copies[i].n};
        record_buffer_copy(g, &g->evidence.staged_recorded, g->stage.buf, g->copies[i].dst, 1, &c);
    }
    int r = cmd_submit_wait(g);
    g->ncopies = 0; g->stage_used = 0;
    return r;
}
static int upload(Gpu *g, Buf *dst, VkDeviceSize off, const void *src, VkDeviceSize n) {
    if (!n) return 0;
    if (!src || !dst->buf || off > dst->size || n > dst->size - off || gpu_failed(g)) return -1;
    if (g->traffic) g->upload_requested += n;
    /* Only coherent host writes are visible without an explicit flush. */
    if (dst->map && (g->mp.memoryTypes[dst->type_index].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        memcpy(dst->map + off, src, (size_t)n);
        return 0;
    }
    /* A shared heap does not mean every memory type is CPU-visible. In
       particular, rotary tables live inside device-local scratch. Stage
       only when the destination lacks a coherent mapping, even on UMA. */
    if (!g->stage.buf) {
        VkDeviceSize bytes = n >= STAGE_SIZE ? STAGE_SIZE : ALIGN(n);
        if (bytes < 65536) bytes = 65536;
        if (buf_create(g, GPU_MEM_STAGING, &g->stage, bytes, 1)) return -1;
        fprintf(stderr, "gpu: staging device uploads through %llu bytes of host-visible memory\n",
                (unsigned long long)bytes);
    }
    if (!g->stage.map || !g->stage.size || g->stage_used > g->stage.size) return -1;
    const uint8_t *s = (const uint8_t *)src;
    while (n > 0) {
        if (g->stage_used == g->stage.size || g->ncopies == 256) if (stage_flush(g)) return -1;
        VkDeviceSize k = g->stage.size - g->stage_used;
        if (k > n) k = n;
        memcpy(g->stage.map + g->stage_used, s, k);
        g->copies[g->ncopies].dst = dst->buf; g->copies[g->ncopies].src = g->stage_used;
        g->copies[g->ncopies].off = off; g->copies[g->ncopies].n = k; g->ncopies++;
        g->stage_used += k; off += k; s += k; n -= k;
    }
    return 0;
}
/* Count just the matrix sections written, excluding alignment and vector
   parameters. A failed upload never publishes a ready layer or head. */
static void matrix_payload(Gpu *g, Buf *b, const QMat *q, uint64_t row_bytes) {
    int bt = weight_rp_base(q->type);
    if ((unsigned)bt >= 64 || !row_bytes || b->matrix_bytes > b->size ||
        (uint64_t)q->rows > (b->size - b->matrix_bytes) / row_bytes) {
        g->evidence.accounting_valid = 0;
        return;
    }
    b->formats |= UINT64_C(1) << bt;
    b->matrix_bytes += (uint64_t)q->rows * row_bytes;
}
typedef struct {
    const QMat *q;
    int64_t r0, r1;
    size_t dsz, ssz;
    uint8_t *dst_d, *dst_s;
} UploadUnpackCtx;

static void upload_unpack_task(void *vctx, int task, int thread) {
    (void)thread;
    const UploadUnpackCtx *c = (const UploadUnpackCtx *)vctx;
    int64_t a = c->r0 + (int64_t)task * 128;
    int64_t b = a + 128 < c->r1 ? a + 128 : c->r1;
    uint8_t stack_raw[36864];
    uint8_t *raw = weight_is_rp(c->q->type) ?
        (c->q->row_bytes <= sizeof stack_raw ? stack_raw : (uint8_t *)malloc(c->q->row_bytes)) : NULL;
    if (weight_is_rp(c->q->type) && !raw) return;
    for (int64_t r = a; r < b; r++) {
        const uint8_t *row;
        if (raw) {
            weight_unrepack_row(c->q->type, c->q->data + (size_t)(r & ~(int64_t)3) * c->q->row_bytes,
                                (int)(r & 3), c->q->cols, raw);
            row = raw;
        } else {
            row = c->q->data + (size_t)r * c->q->row_bytes;
        }
        memcpy(c->dst_s + (size_t)(r - c->r0) * c->ssz, row, c->ssz);
        memcpy(c->dst_d + (size_t)(r - c->r0) * c->dsz, row + c->ssz, c->dsz);
    }
    if (raw && raw != stack_raw) free(raw);
}

/* Upload native GGUF blocks directly. Other quantized layouts put values of all rows before f16 scales. */
static int upload_mat(Gpu *g, Buf *b, VkDeviceSize *off, const QMat *q, GMat *out) {
    memset(out, 0, sizeof *out);
    if (!q->data) return 0;
    if (q->cols % 4) { fprintf(stderr, "gpu: unsupported matrix width %d\n", q->cols); return -1; }
    int bt = weight_rp_base(q->type);
    out->type = bt; out->rows = q->rows; out->cols = q->cols;
    if (gguf_k_type(q->type)) {
        VkDeviceSize row = q->cols > 0 && q->cols % 256 == 0 ? qmat_row_bytes(q->type, q->cols) : 0;
        if (!row || q->rows <= 0 || q->row_bytes != row ||
            (VkDeviceSize)q->rows > UINT32_MAX / row ||
            *off > b->size || mat_bytes(q) > b->size - *off) {
            fprintf(stderr, "gpu: invalid GGUF K-quant matrix layout\n");
            return -1;
        }
        VkDeviceSize bytes = row * (VkDeviceSize)q->rows;
        VkDeviceSize aligned = bytes & ~(VkDeviceSize)3;
        out->d = b->addr + *off;
        if (upload(g, b, *off, q->data, aligned)) return -1;
        if (aligned != bytes) {
            uint8_t tail[4] = {0};
            memcpy(tail, q->data + aligned, bytes - aligned);
            if (upload(g, b, *off + aligned, tail, sizeof tail)) return -1;
        }
        matrix_payload(g, b, q, row);
        *off += mat_bytes(q);
        return 0;
    }
    int nb = q->cols / QBLOCK;
    if (q->type == WT_Q3 || q->type == WT_Q2A) {
        VkDeviceSize dsz = (VkDeviceSize)(nb / 8) * asym_G(q->type), ssz = 4 + (VkDeviceSize)nb, msz = nb;
        VkDeviceSize d0 = *off, s0 = d0 + ALIGN(dsz * q->rows), m0 = s0 + ALIGN(ssz * q->rows);
        out->d = b->addr + d0; out->s = b->addr + s0; out->m = b->addr + m0;
        const int64_t CH = 2048;
        uint8_t *tmp = (uint8_t *)malloc((size_t)CH * (dsz + ssz + msz));
        if (!tmp) return -1;
        for (int64_t r0 = 0; r0 < q->rows; r0 += CH) {
            int64_t r1 = r0 + CH < q->rows ? r0 + CH : q->rows, nr = r1 - r0;
            uint8_t *sr = tmp + nr * dsz, *mn = sr + nr * ssz;
            for (int64_t r = r0; r < r1; r++) {
                const uint8_t *row = q->data + (size_t)r * q->row_bytes;
                memcpy(sr + (r - r0) * ssz, row, (size_t)ssz);
                memcpy(mn + (r - r0) * msz, row + ssz, (size_t)msz);
                memcpy(tmp + (r - r0) * dsz, row + ssz + msz, (size_t)dsz);
            }
            if (upload(g, b, d0 + r0 * dsz, tmp, nr * dsz) || upload(g, b, s0 + r0 * ssz, sr, nr * ssz) || upload(g, b, m0 + r0 * msz, mn, nr * msz)) { free(tmp); return -1; }
        }
        free(tmp);
        matrix_payload(g, b, q, dsz + ssz + msz);
        *off += mat_bytes(q);
        return 0;
    }
    if (q->type == WT_EXL3) {
        VkDeviceSize dsz = (VkDeviceSize)q->rows * q->row_bytes;
        VkDeviceSize d0 = *off, s0 = d0 + ALIGN(dsz);
        out->d = b->addr + d0;
        out->s = q->aux_f16 ? (b->addr + s0) : 0;
        out->m = 0;
        out->rowb = (int)q->row_bytes;
        if (upload(g, b, d0, q->data, dsz)) return -1;
        if (q->aux_f16 && upload(g, b, s0, q->aux_f16, (VkDeviceSize)q->cols * 2)) return -1;
        matrix_payload(g, b, q, (uint64_t)q->row_bytes);
        *off += mat_bytes(q);
        return 0;
    }
    if (q->type == WT_MXFP4) {
        VkDeviceSize dsz = (VkDeviceSize)q->cols / 2, ssz = (VkDeviceSize)nb;
        VkDeviceSize d0 = *off, s0 = d0 + ALIGN(dsz * q->rows);
        out->d = b->addr + d0; out->s = b->addr + s0; out->m = 0;
        const int64_t CH = 2048;
        uint8_t *tmp = (uint8_t *)malloc((size_t)CH * (dsz + ssz));
        if (!tmp) return -1;
        for (int64_t r0 = 0; r0 < q->rows; r0 += CH) {
            int64_t r1 = r0 + CH < q->rows ? r0 + CH : q->rows, nr = r1 - r0;
            uint8_t *sr = tmp + nr * dsz;
            for (int64_t r = r0; r < r1; r++) {
                const uint8_t *row = q->data + (size_t)r * q->row_bytes;
                uint8_t *dd = tmp + (r - r0) * dsz, *sd = sr + (r - r0) * ssz;
                for (int bi = 0; bi < nb; bi++) {
                    sd[bi] = row[(size_t)bi * 17u];
                    memcpy(dd + (size_t)bi * 16u, row + (size_t)bi * 17u + 1u, 16u);
                }
            }
            if (upload(g, b, d0 + r0 * dsz, tmp, nr * dsz) || upload(g, b, s0 + r0 * ssz, sr, nr * ssz)) { free(tmp); return -1; }
        }
        free(tmp);
        matrix_payload(g, b, q, dsz + ssz);
        *off += mat_bytes(q);
        return 0;
    }
    if (q->type == WT_TQ2) {
        VkDeviceSize dsz = (VkDeviceSize)q->cols / 4, ssz = (VkDeviceSize)nb * 2, msz = 4;
        VkDeviceSize d0 = *off, s0 = d0 + ALIGN(dsz * q->rows), m0 = s0 + ALIGN(ssz * q->rows + 2);
        out->d = b->addr + d0; out->s = b->addr + s0; out->m = b->addr + m0;
        const int64_t CH = 2048;
        uint8_t *tmp = (uint8_t *)malloc((size_t)CH * (dsz + ssz + msz));
        if (!tmp) return -1;
        for (int64_t r0 = 0; r0 < q->rows; r0 += CH) {
            int64_t r1 = r0 + CH < q->rows ? r0 + CH : q->rows, nr = r1 - r0;
            uint8_t *sr = tmp + nr * dsz, *rd = sr + nr * ssz;
            for (int64_t r = r0; r < r1; r++) {
                const uint8_t *row = q->data + (size_t)r * q->row_bytes;
                memcpy(rd + (r - r0) * msz, row, (size_t)msz);
                memcpy(sr + (r - r0) * ssz, row + msz, (size_t)ssz);
                memcpy(tmp + (r - r0) * dsz, row + msz + ssz, (size_t)dsz);
            }
            if (upload(g, b, d0 + r0 * dsz, tmp, nr * dsz) || upload(g, b, s0 + r0 * ssz, sr, nr * ssz) || upload(g, b, m0 + r0 * msz, rd, nr * msz)) { free(tmp); return -1; }
        }
        free(tmp);
        matrix_payload(g, b, q, dsz + ssz + msz);
        *off += mat_bytes(q);
        return 0;
    }
    VkDeviceSize dsz = bt == WT_F32 ? (VkDeviceSize)q->cols * 4 : bt == WT_Q8 ? (VkDeviceSize)q->cols : (VkDeviceSize)q->cols / 2;
    VkDeviceSize d0 = *off, s0 = *off + ALIGN(dsz * q->rows);
    out->d = b->addr + d0; out->s = b->addr + s0;
    const int64_t CH = 4096;
    uint8_t *tmp = (uint8_t *)malloc((size_t)CH * (dsz + nb * 2));
    if (!tmp) return -1;
    for (int64_t r0 = 0; r0 < q->rows; r0 += CH) {
        int64_t r1 = r0 + CH < q->rows ? r0 + CH : q->rows, nr = r1 - r0;
        if (bt == WT_F32) {
            if (upload(g, b, d0 + r0 * dsz, q->data + (size_t)r0 * q->row_bytes, nr * dsz)) { free(tmp); return -1; }
            continue;
        }
        uint8_t *sc = tmp + nr * dsz;
        UploadUnpackCtx uctx = { q, r0, r1, (size_t)dsz, (size_t)nb * 2, tmp, sc };
        int ntasks = (int)((nr + 127) / 128);
        if (ntasks > 1 && (weight_is_rp(q->type) || nr >= 512))
            pool_run(upload_unpack_task, &uctx, ntasks);
        else
            for (int t = 0; t < ntasks; t++) upload_unpack_task(&uctx, t, 0);
        if (upload(g, b, d0 + r0 * dsz, tmp, nr * dsz) || upload(g, b, s0 + r0 * nb * 2, sc, nr * nb * 2)) { free(tmp); return -1; }
    }
    free(tmp);
    matrix_payload(g, b, q, dsz + (bt == WT_F32 ? 0 : (uint64_t)nb * 2));
    *off += mat_bytes(q);
    return 0;
}


/* ------------------------------------------------------------------ hot-expert cache */
static VkDeviceSize pool_slot_bytes(const Gpu *g) {
    VkDeviceSize gu = g->pool_gu_bytes ? g->pool_gu_bytes : g->pool_gu.size;
    return g->pool_n ? (gu + g->pool_dn.size) / (VkDeviceSize)(g->pool_n + 1) : 0;
}
static int pool_bufs(Gpu *g, GpuGraph *m) {
    int D = m->c[C_HIDDEN], ex_d = pool_ex_d(m), gu_r = pool_gu_rows(m), MI = m->c[C_MOE_INTER];
    int P = g->pool_n + 1;      /* the last slot stays zero: it takes the uses that miss */
    struct { Buf *b; GMat *gm; int rows, cols, type; } mat[2] = {{&g->pool_gu, &g->pgu, P * gu_r, ex_d, g->pool_tg}, {&g->pool_dn, &g->pdn, P * ex_d, MI, g->pool_td}};
    for (int i = 0; i < 2; i++) {
        int type = mat[i].type, nbi = mat[i].cols / QBLOCK;
        VkDeviceSize dbytes, sbytes, mbytes = 0, total;
        if (type == WT_Q3 || type == WT_Q2A) {
            dbytes = ALIGN((VkDeviceSize)mat[i].rows * (nbi / 8) * asym_G(type)); sbytes = ALIGN((VkDeviceSize)mat[i].rows * (4 + nbi));
            total = mat_bytes_asym(type, mat[i].rows, mat[i].cols);
            mbytes = total > dbytes + sbytes ? total - dbytes - sbytes : 0;
        } else if (type == WT_TQ2) {
            dbytes = ALIGN((VkDeviceSize)mat[i].rows * ((VkDeviceSize)mat[i].cols / 4));
            sbytes = ALIGN((VkDeviceSize)mat[i].rows * nbi * 2 + 2);
            mbytes = ALIGN((VkDeviceSize)mat[i].rows * 4);
            total = dbytes + sbytes + mbytes;
        } else if (type == WT_MXFP4) {
            dbytes = ALIGN((VkDeviceSize)mat[i].rows * ((VkDeviceSize)mat[i].cols / 2));
            sbytes = ALIGN((VkDeviceSize)mat[i].rows * nbi + 4);
            total = dbytes + sbytes;
        } else {
            VkDeviceSize dsz = type == WT_Q8 ? (VkDeviceSize)mat[i].cols : (VkDeviceSize)mat[i].cols / 2;
            dbytes = ALIGN(dsz * mat[i].rows); sbytes = ALIGN((VkDeviceSize)nbi * 2 * mat[i].rows + 2); total = dbytes + sbytes;
        }
        if (i == 0 && g->ws_lend) {
            /* M1.2b: place [s][m] at start of pool_gu and [d] after, aliasing prefill scratch + xg over the top of [d]
               and placing non-overlapping decode scratch right after pool_gu's end in the same VkDeviceMemory. */
            VkDeviceSize sm_bytes = ALIGN64K(sbytes + mbytes);
            VkDeviceSize pool_gu_end = sm_bytes + dbytes;
            VkDeviceSize pre_ssz = scratch_layout_n(m, m->Bcap, 0, NULL);
            VkDeviceSize dec_ssz = scratch_layout_n(m, SPEC_MAX + 1, 0, NULL);
            VkDeviceSize xg_sz = (VkDeviceSize)m->Bcap * m->c[C_TOPK] * D * 4;
            VkDeviceSize pre_need = ALIGN64K(pre_ssz) + ALIGN64K(xg_sz);
            VkDeviceSize slot_d = (VkDeviceSize)(2 * MI) * row_sz(type, D).d;
            VkDeviceSize want_tail = pool_gu_end > pre_need ? pool_gu_end - pre_need : sm_bytes;
            VkDeviceSize tail_off = want_tail & ~(VkDeviceSize)65535;
            if (tail_off < sm_bytes) tail_off = sm_bytes;
            int perm_slots = slot_d ? (int)((tail_off - sm_bytes) / slot_d) : 0;
            VkDeviceSize non_overlap_off = ALIGN64K(tail_off + pre_need > pool_gu_end ? tail_off + pre_need : pool_gu_end);
            VkDeviceSize alloc_sz = non_overlap_off + ALIGN64K(dec_ssz);
            g->buf_conc = 1;
            int r = buf_create(g, GPU_MEM_EXPERT_CACHE, mat[i].b, alloc_sz, g->uma);
            g->buf_conc = 0;
            if (r) {
                fprintf(stderr, "gpu: out of GPU memory for the expert cache\n");
                g->ws_lend = 0;
                if (!g->optional_pool_bytes) return -1;
                memset(mat[i].b, 0, sizeof *mat[i].b);
                return 1;
            }
            g->pool_gu_bytes = pool_gu_end;
            mat[i].gm->s = mat[i].b->addr;
            mat[i].gm->m = mat[i].b->addr + sbytes;
            mat[i].gm->d = mat[i].b->addr + sm_bytes;
            mat[i].gm->type = type; mat[i].gm->cols = mat[i].cols; mat[i].gm->rows = mat[i].rows;
            if (perm_slots >= 64 &&
                !buf_alias(g, mat[i].b, tail_off, pre_ssz, &g->scratch_pre) &&
                !buf_alias(g, mat[i].b, tail_off + ALIGN64K(pre_ssz), xg_sz, &g->xg) &&
                !buf_alias(g, mat[i].b, non_overlap_off, dec_ssz, &g->scratch_dec)) {
                scratch_layout_n(m, SPEC_MAX + 1, g->scratch_dec.addr, g->s_dec);
                scratch_layout_n(m, m->Bcap, g->scratch_pre.addr, g->s_pre);
                g->s_pre[S_RP] = g->s_dec[S_RP];
                g->s_pre[S_INVF] = g->s_dec[S_INVF];
                g->s_pre[S_INVFG] = g->s_dec[S_INVFG];
                g->s_pre[S_NCHR] = g->s_dec[S_NCHR];
                g->s_pre[S_DYN] = g->s_dec[S_DYN];
                g->qx_cap_dec = scratch_qx_elems_n(m, SPEC_MAX + 1);
                g->qx_cap_pre = scratch_qx_elems_n(m, m->Bcap);
                g->ws_perm = perm_slots;
                g->ws_mode = 0;
                g->ws_dirty = 0;
                g->scratch = g->scratch_dec;
                memcpy(g->s, g->s_dec, sizeof g->s);
                g->qx_cap = g->qx_cap_dec;
            } else {
                buf_free(g, &g->scratch_pre); buf_free(g, &g->xg); buf_free(g, &g->scratch_dec);
                g->ws_lend = 0;
            }
            continue;
        }
        g->buf_conc = 1;   /* the copy queue writes the cache */
        int r = buf_create(g, GPU_MEM_EXPERT_CACHE, mat[i].b, total, g->uma);
        g->buf_conc = 0;
        if (r) {
            fprintf(stderr, "gpu: out of GPU memory for the expert cache\n");
            if (!g->optional_pool_bytes) return -1;
            /* No commands submitted yet. Keep the already uploaded layers. */
            if (i) {
                if (g->ws_lend) {
                    buf_free(g, &g->scratch_pre); buf_free(g, &g->xg); buf_free(g, &g->scratch_dec);
                    memset(&g->scratch, 0, sizeof g->scratch);
                    g->ws_lend = 0;
                }
                buf_free(g, &g->pool_gu);
            }
            memset(mat[i].b, 0, sizeof *mat[i].b);
            return 1;
        }
        if (i == 0) g->pool_gu_bytes = total;
        mat[i].gm->d = mat[i].b->addr; mat[i].gm->s = mat[i].b->addr + dbytes; mat[i].gm->m = mat[i].b->addr + dbytes + sbytes;
        mat[i].gm->type = type; mat[i].gm->cols = mat[i].cols; mat[i].gm->rows = mat[i].rows;
    }
    if (cmd_begin(g)) return -1;
    vkCmdFillBuffer(g->cmd, g->pool_gu.buf, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(g->cmd, g->pool_dn.buf, 0, VK_WHOLE_SIZE, 0);
    return cmd_submit_wait(g) ? -1 : 0;
}
static int pool_create(Gpu *g, GpuGraph *m) {
    int NL = m->c[C_LAYERS], E = m->c[C_EXPERTS], ex_d = pool_ex_d(m), gu_r = pool_gu_rows(m), MI = m->c[C_MOE_INTER];
    int result = pool_bufs(g, m);
    if (result == 1 && g->optional_pool_bytes) {
        g->vram_used -= g->optional_pool_bytes;
        g->pool_n = 0;
        for (int l = 0; l < NL; l++) g->L[l].cacheable = 0;
        fprintf(stderr, "gpu: continuing without the optional Auto cache\n");
    }
    g->optional_pool_bytes = 0;
    if (!g->pool_n) return 0;
    if (result) return -1;
    size_t nk = (size_t)NL * E;
    g->pool_keys = nk;
    g->pool_where = (int16_t *)malloc(nk * sizeof(int16_t));
    for (size_t i = 0; i < nk; i++) g->pool_where[i] = -1;
    g->pool_key = (int32_t *)calloc((size_t)g->pool_n, 4);
    g->pool_last = (uint32_t *)calloc((size_t)g->pool_n, 4);
    g->pool_class = (uint8_t *)calloc((size_t)g->pool_n, 1);
    g->pool_heat = (uint32_t *)calloc(nk, 4);
    g->pool_seen = (uint8_t *)calloc(nk, 1);
    g->cand = (int *)malloc(sizeof(int) * 8192);
    g->cpuflag = (uint8_t *)malloc((size_t)m->Bcap * m->c[C_TOPK] + 8);
    g->ptmp = (uint8_t *)malloc((size_t)(gu_r > ex_d ? gu_r : ex_d) * ((size_t)(ex_d > MI ? ex_d : MI) * 17 / 16 + 64));
    return 0;
}
/* The side queue (when there is a copy queue and xstage) and the replacement policy: the new one comes with the side
   queue (with synchronous copies its 4x more copies cost more than the hits save); each number can be set alone */
static void ec_setup(Gpu *g, GpuGraph *m) {
    const char *e;
    g->ec_pl = (e = env_get("EC_PL")) && atoi(e) >= 1 && atoi(e) <= EC_PER_LAYER ? atoi(e) : 1;
    g->ec_async = g->tqfam >= 0 && !g->uma && !m->ink && g->xcap >= EC_PER_LAYER && g->xstage.map;   /* (Inkling-2: not measured) */
    if ((e = env_get("EC_ASYNC"))) g->ec_async = g->ec_async && atoi(e) != 0;
    g->pq_cap = 128;
    if (g->ec_async && !(g->pq_key = (int *)malloc(sizeof(int) * 2 * (size_t)g->pq_cap))) g->ec_async = 0;
    if (g->ec_async) g->pq_slot = g->pq_key + g->pq_cap;
    /* Keep the previous step-end wait by default so cache residency stays independent
       of copy timings. VKLLM_EC_NONBLOCK=1 is still opt-in; mlp_hybrid then settles
       before the next lookup. */
    g->ec_nb = g->ec_async && (e = env_get("EC_NONBLOCK")) && atoi(e) != 0;
    g->ec_pol = (e = env_get("EC_POLICY")) ? atoi(e) : (g->ec_async ? 3 : 0);
    if (g->ec_pol == 2 || g->ec_pol == 3) {
        g->ec_hmul = 3; g->ec_hadd = 6; g->ec_bud = 2; g->ec_halve = 512; g->ec_rw = 64.0;
    } else {
        g->ec_hmul = g->ec_pol ? 1 : 2; g->ec_hadd = g->ec_pol ? 1 : 2; g->ec_bud = g->ec_pol ? 16 : 4;
        g->ec_halve = g->ec_pol ? 64 : 256; g->ec_rw = g->ec_pol ? 16.0 : 128.0;
    }
    if ((e = env_get("EC_HMUL")) && atoi(e) >= 1) g->ec_hmul = atoi(e);
    if ((e = env_get("EC_HADD")) && atoi(e) >= 0) g->ec_hadd = atoi(e);
    if ((e = env_get("EC_BUD")) && atoi(e) >= 1) g->ec_bud = atoi(e);
    if ((e = env_get("EC_HALVE")) && atoi(e) >= 1) g->ec_halve = atoi(e);
    if ((e = env_get("EC_RW")) && atof(e) >= 0) g->ec_rw = atof(e);
}
/* the rows of expert e (rows_e rows) of q, into slot `slot` of buffer b (data of all rows, then all scales, then minimums) */
static int pool_put(Gpu *g, Buf *b, const GMat *gm, const QMat *q, int e, int rows_e, int slot) {
    RowSz z = row_sz(q->type, q->cols);
    uint8_t *dat = g->ptmp, *sc = dat + (size_t)rows_e * z.d, *mn = sc + (size_t)rows_e * z.s;
    expert_split(q, e, rows_e, dat, sc, mn);
    VkDeviceSize n = (VkDeviceSize)rows_e, d0 = gm->d - b->addr + slot * n * z.d, s0 = gm->s - b->addr + slot * n * z.s;
    if (upload(g, b, d0, dat, n * z.d) || upload(g, b, s0, sc, n * z.s)) return -1;
    return z.m ? upload(g, b, gm->m - b->addr + slot * n * z.m, mn, n * z.m) : 0;
}
static const uint32_t *cmp_heat;
static int cmp_cand(const void *a, const void *b) { uint32_t x = cmp_heat[*(const int *)a], y = cmp_heat[*(const int *)b]; return (x < y) - (x > y); }
/* the slots the cache may use now: all, or those below the ones lent to the prompt (see xp_lend / xp_borrow) */
static int pool_lim(const Gpu *g) { return g->xp_lent ? g->xp_lent_lo : g->pool_n; }
static int pool_coldest(const Gpu *g, uint32_t *heat) {
    int lim = pool_lim(g), n = g->pool_used < lim ? g->pool_used : lim, slot = -1;
    uint32_t mn = 0xffffffffu;
    if (g->ec_pol == 3 && g->pool_class && g->pool_last) {
        int best_cls = 2;
        uint32_t best_last = 0xffffffffu;
        uint32_t now_st = (uint32_t)g->steps;
        uint32_t stale_age = (uint32_t)(g->ec_halve > 0 ? g->ec_halve : 512);
        for (int sl = 0; sl < n; sl++) {
            int k = g->pool_key[sl];
            if (g->pool_where[k] == -2) continue;
            uint32_t h = g->pool_heat[k];
            uint32_t ls = g->pool_last[sl];
            int cls = g->pool_class[sl] ? 1 : 0;
            if (cls == 1 && now_st > ls && (now_st - ls) >= stale_age) cls = 0; /* demote stale specialist on topic switch */
            if (cls < best_cls ||
                (cls == best_cls && (h < mn || (h == mn && ls < best_last)))) {
                best_cls = cls; mn = h; best_last = ls; slot = sl;
            }
        }
        *heat = mn;
        return slot;
    }
    for (int sl = 0; sl < n; sl++) {
        int k = g->pool_key[sl];
        uint32_t h = g->pool_heat[k];
        if (h < mn && g->pool_where[k] != -2) { mn = h; slot = sl; }   /* (-2: on its way in, see pq_*) */
    }
    *heat = mn;
    return slot;
}
void gpu_expert_stats(const Gpu *g, uint64_t *hits, uint64_t *uses, uint64_t *promos, int *used_slots, int *cap_slots) {
    if (hits) *hits = g ? (uint64_t)g->hits : 0;
    if (uses) *uses = g ? (uint64_t)g->uses : 0;
    if (promos) *promos = g ? (uint64_t)g->promos : 0;
    if (used_slots) *used_slots = g ? g->pool_used : 0;
    if (cap_slots) *cap_slots = g ? g->pool_n : 0;
}
void gpu_set_fmoe(Gpu *g, int on) {
    if (!g) return;
    if (env_get("FMOE")) return;
    g->fmoe_on = on ? 1 : 0;
}
static inline int layer_ex_hot(const Layer *L, int e) {
    if (!L || !L->ex_tier) return e;
    int64_t t = L->ex_tier[e];
    return t >= 0 ? (int)t : -1;
}
/* After a step (the GPU is idle): experts that missed and are used more than the coldest cached one take its slot.
   Few per step, so the copies (1.7 MB each) cost little; the cache fills fast at first. Heats halve every ec_halve steps.
   async: only picks them; the side queue (pq_*) copies them in during the next step. */
static void pool_promote(Gpu *g, GpuGraph *m, int async) {
    if (!g->pool_n) return;
    int E = m->c[C_EXPERTS], gu_r = pool_gu_rows(m), ex_d = pool_ex_d(m);
    g->steps++;
    if (g->ncand > 1) { cmp_heat = g->pool_heat; qsort(g->cand, (size_t)g->ncand, sizeof(int), cmp_cand); }
    async = async && g->ec_async;
    if (async && g->pq_head) {   /* what is left of the queue to its start */
        memmove(g->pq_key, g->pq_key + g->pq_head, sizeof(int) * (size_t)g->pq_n);
        memmove(g->pq_slot, g->pq_slot + g->pq_head, sizeof(int) * (size_t)g->pq_n);
        g->pq_head = 0;
    }
    int budget = g->pool_used < pool_lim(g) ? 16 : g->ec_bud, done = 0;
    if (async && budget > g->pq_cap - g->pq_n) budget = g->pq_cap - g->pq_n;
    for (int c = 0; c < g->ncand; c++) {
        int key = g->cand[c];
        g->pool_seen[key] = 0;
        uint32_t min_heat = ((g->ec_pol == 2 || g->ec_pol == 3) && g->pool_used < pool_lim(g)) ? 2u : 3u;
        if (done >= budget || g->pool_where[key] != -1 || g->pool_heat[key] < min_heat) continue;
        int slot;
        if (g->pool_used < pool_lim(g)) slot = g->pool_used++;
        else {
            uint32_t mn;
            slot = pool_coldest(g, &mn);
            int probation_victim = (g->ec_pol == 3 && g->pool_class && slot >= 0 && g->pool_class[slot] == 0);
            uint32_t thresh = probation_victim ? (mn + 1u) : ((uint32_t)g->ec_hmul * mn + (uint32_t)g->ec_hadd);
            if (slot < 0 || g->pool_heat[key] <= thresh) continue;   /* hysteresis: a swap costs a 1.7 MB copy */
            g->pool_where[g->pool_key[slot]] = -1;
        }
        if (g->pool_class) g->pool_class[slot] = 0;
        if (g->pool_last) g->pool_last[slot] = (uint32_t)g->steps;
        if (async) {
            g->pool_key[slot] = key; g->pool_where[key] = -2;
            g->pq_key[g->pq_n] = key; g->pq_slot[g->pq_n] = slot; g->pq_n++;
            done++; g->promos++;
            continue;
        }
        const Layer *L = &m->layers[key / E];
        int he = layer_ex_hot(L, key % E);
        if (he < 0) continue;
        if (pool_put(g, &g->pool_gu, &g->pgu, &L->ex_gate_up, he, gu_r, slot) || pool_put(g, &g->pool_dn, &g->pdn, &L->ex_down, he, ex_d, slot)) {
            fprintf(stderr, "gpu: expert cache upload failed; the cache is switched off\n"); g->pool_n = 0; return;
        }
        g->pool_key[slot] = key; g->pool_where[key] = (int16_t)slot; done++; g->promos++;
    }
    g->ncand = 0;
    if (done && !async && stage_flush(g)) { gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert upload"); return; }
    if (g->steps % g->ec_halve == 0) for (size_t i = 0; i < (size_t)m->c[C_LAYERS] * E; i++) g->pool_heat[i] >>= 1;
}

/* Many experts at once into the cache: the CPU threads split them into the GPU layout side by side - into xstage
   (then one copy per part) or, where the cache is in host-visible memory (UMA), straight into the cache. */
typedef struct { Gpu *g; GpuGraph *m; const int *keys, *slots; int sbase; const int *sslot; } FillJob;   /* sslot: xstage slot per expert (NULL: sbase + j) */
static void fill_task(void *ctx, int j, int thread) {
    FillJob *f = (FillJob *)ctx; Gpu *g = f->g; GpuGraph *m = f->m;
    int E = m->c[C_EXPERTS], key = f->keys[j], e = key % E;
    const Layer *L = &m->layers[key / E];
    int he = layer_ex_hot(L, e);
    if (he < 0) return;
    const QMat *q[2] = {&L->ex_gate_up, &L->ex_down};
    const Buf *pb[2] = {&g->pool_gu, &g->pool_dn};
    const GMat *pm[2] = {&g->pgu, &g->pdn};
    int rows[2] = {pool_gu_rows(m), pool_ex_d(m)};
    (void)thread;
    for (int i = 0; i < 2; i++) {
        RowSz z = row_sz(q[i]->type, q[i]->cols);
        VkDeviceSize n = (VkDeviceSize)rows[i];
        uint8_t *d, *s, *mn;
        if (g->uma) {
            int slot = f->slots[j];
            d = pb[i]->map + (pm[i]->d - pb[i]->addr) + slot * n * z.d;
            s = pb[i]->map + (pm[i]->s - pb[i]->addr) + slot * n * z.s;
            mn = pb[i]->map + (pm[i]->m - pb[i]->addr) + slot * n * z.m;
        } else {
            int js = f->sslot ? f->sslot[j] : f->sbase + j;
            d = g->xstage.map + g->xs_off[i][0] + js * n * z.d;
            s = g->xstage.map + g->xs_off[i][1] + js * n * z.s;
            mn = g->xstage.map + g->xs_off[i][2] + js * n * z.m;
        }
        expert_split(q[i], he, rows[i], d, s, mn);
    }
}
static int pool_can_fill(const Gpu *g) { return g->uma ? g->pool_gu.map && g->pool_dn.map : g->xcap > 0; }
/* records the copies of n experts, split into xstage slots sbase.. (or src[j]) by fill_task, to their cache slots */
static void fill_copies(Gpu *g, GpuGraph *m, const int *slots, int n, int sbase, const int *src) {
    if (g->uma || !n) return;
    const Buf *pb[2] = {&g->pool_gu, &g->pool_dn};
    const GMat *pm[2] = {&g->pgu, &g->pdn};
    int rows[2] = {pool_gu_rows(m), pool_ex_d(m)}, types[2] = {g->pool_tg, g->pool_td}, cols[2] = {pool_ex_d(m), m->c[C_MOE_INTER]};
    for (int i = 0; i < 2; i++) {
        RowSz z = row_sz(types[i], cols[i]);
        VkDeviceSize sz[3] = {z.d, z.s, z.m}, base[3] = {pm[i]->d - pb[i]->addr, pm[i]->s - pb[i]->addr, pm[i]->m - pb[i]->addr};
        int nr = 0;
        for (int j = 0; j < n; j++) {
            int run = 1, sj = src ? src[j] : sbase + j;   /* neighbouring slots go in one copy */
            while (j + run < n && slots[j + run] == slots[j] + run && (src ? src[j + run] : sbase + j + run) == sj + run) run++;
            for (int p = 0; p < 3; p++) {
                if (!sz[p]) continue;
                VkDeviceSize per = (VkDeviceSize)rows[i] * sz[p];
                VkBufferCopy c = {g->xs_off[i][p] + (VkDeviceSize)sj * per, base[p] + (VkDeviceSize)slots[j] * per, per * (VkDeviceSize)run};
                g->xreg[nr++] = c;
            }
            j += run - 1;
        }
        record_buffer_copy(g, &g->evidence.staged_recorded, g->xstage.buf, pb[i]->buf, (uint32_t)nr, g->xreg);
    }
    g->xs_busy = 1;
}
/* experts keys[0..n) into cache slots slots[0..n); the GPU is idle */
static int pool_fill(Gpu *g, GpuGraph *m, const int *keys, const int *slots, int n) {
    if (!n) return 0;
    if (!pool_can_fill(g)) {
        int E = m->c[C_EXPERTS], gu_r = pool_gu_rows(m), ex_d = pool_ex_d(m);
        for (int j = 0; j < n; j++) {
            const Layer *L = &m->layers[keys[j] / E];
            int he = layer_ex_hot(L, keys[j] % E);
            if (he < 0) continue;
            if (pool_put(g, &g->pool_gu, &g->pgu, &L->ex_gate_up, he, gu_r, slots[j]) ||
                pool_put(g, &g->pool_dn, &g->pdn, &L->ex_down, he, ex_d, slots[j])) return -1;
        }
        return stage_flush(g);
    }
    int step = g->uma ? n : g->xcap;
    for (int j0 = 0; j0 < n; j0 += step) {
        int k = n - j0 < step ? n - j0 : step;
        FillJob f = {g, m, keys + j0, slots + j0, 0};
        pool_run(fill_task, &f, k);
        if (g->uma) continue;
        if (cmd_begin(g)) return -1;
        fill_copies(g, m, slots + j0, k, 0, NULL);
        if (cmd_submit_wait(g)) return -1;
    }
    return 0;
}
/* Side queue (see ec_async). The copies handed to the copy queue are finished (the host waits; they were long done):
   their experts are usable from now on - called at a step's end, so from the next step on. The GPU is idle. */
static void pq_settle_mode(Gpu *g, int must_wait) {
    if (!g->pq_tc) return;
    if (!g->pq_fenced) {
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};   /* no work: signals tsem and the fence after all that went before */
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &g->tsem;
        if (gpu_fault(g, vkResetFences(g->dev, 1, &g->tfence), "vkResetFences")) return;
        VkResult r = submit_one(g, g->tq, &si, g->tfence);
        if (r != VK_SUCCESS) return;
        g->pq_fenced = 1;
        g->tsem_wait = 1;
    }
    if (must_wait) {
        if (wait_one(g, g->tfence) != VK_SUCCESS) return;
    } else {
        VkResult r = vkGetFenceStatus(g->dev, g->tfence);
        if (r == VK_NOT_READY) return;
        if (r != VK_SUCCESS) { gpu_fault(g, r, "fence status"); return; }
        g->transfer_pending = 0;
    }
    for (int j = g->pq_head; j < g->pq_head + g->pq_sub; j++) g->pool_where[g->pq_key[j]] = (int16_t)g->pq_slot[j];
    g->pq_head += g->pq_sub; g->pq_n -= g->pq_sub; g->pq_done += g->pq_sub;
    g->pq_sub = g->pq_xs = g->pq_tc = g->pq_fenced = 0;
    if (!g->pq_n) g->pq_head = 0;
}
static void pq_settle(Gpu *g) { pq_settle_mode(g, 1); }
/* While the GPU runs a decoding step's layer up to its router: the next ec_pl queued experts into xstage (slots not yet
   used in this step) and their copies to the copy queue */
static void pq_stage(Gpu *g, GpuGraph *m) {
    if (g->pq_fenced) return;
    int n = g->pq_n - g->pq_sub;
    if (n > g->ec_pl) n = g->ec_pl;
    if (n > g->xcap - g->pq_xs) n = g->xcap - g->pq_xs;
    if (n <= 0 || g->pq_tc >= TQ_N) return;
    int j0 = g->pq_head + g->pq_sub, busy = g->xs_busy;
    FillJob f = {g, m, g->pq_key + j0, g->pq_slot + j0, g->pq_xs, NULL};
    if (n > 1) pool_run(fill_task, &f, n);
    else fill_task(&f, 0, 0);
    VkCommandBuffer save = g->cmd, tc = g->tcmd[g->pq_tc++];
    g->cmd = tc;
    if (gpu_fault(g, vkResetCommandBuffer(g->cmd, 0), "vkResetCommandBuffer")) return;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (gpu_fault(g, vkBeginCommandBuffer(g->cmd, &bi), "vkBeginCommandBuffer")) return;
    fill_copies(g, m, g->pq_slot + j0, n, g->pq_xs, NULL);
    if (gpu_fault(g, vkEndCommandBuffer(g->cmd), "vkEndCommandBuffer")) return;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &tc;
    g->cmd = save; g->xs_busy = busy;   /* (xs_busy is about the compute queue's copies) */
    VkResult r = submit_one(g, g->tq, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return;
    g->pq_xs += n; g->pq_sub += n;
}
/* The side queue's experts go in now (the GPU is idle): before a prompt chunk, a refill or a resize */
static void pq_flush(Gpu *g, GpuGraph *m) {
    pq_settle(g);
    if (gpu_failed(g)) return;
    if (!g->pq_n) return;
    const int *k = g->pq_key + g->pq_head, *s = g->pq_slot + g->pq_head;
    if (pool_fill(g, m, k, s, g->pq_n)) { gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert upload"); return; }
    for (int j = 0; j < g->pq_n; j++) g->pool_where[k[j]] = (int16_t)s[j];
    g->pq_done += g->pq_n; g->pq_n = g->pq_head = 0;
}
static int xp_adapt_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = env_get("XP_ADAPT"); v = (!e || atoi(e) != 0); }
    return v;
}
static int delta_wy_enabled(void) {
    static int v = -1;
    /* Opt-in. The first chunkwise kernel over-decayed intra-chunk corrections, so
       Qwen3.6 routed more expert rows to the CPU and prefill slowed. Unset stays
       on delta_reg32 until an owner A/B shows the corrected kernel matches. */
    if (v < 0) { const char *e = env_get("DELTA_WY"); v = e && atoi(e) != 0; }
    return v;
}
static int xp_wave_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = env_get("XP_WAVE"); v = !e || atoi(e) != 0; }
    return v;
}
static int xp_gpu_perm_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = env_get("XP_GPU_PERM"); v = !e || atoi(e) != 0; }
    return v;
}
/* Prefill lends the top xp_n cache slots to the experts it streams in (xp_layer). Their experts leave the cache;
   pool_refill gives the slots back before the first decoding step. */
static void xp_lend(Gpu *g) {
    if (g->xp_lent) return;
    for (int sl = g->xp_lo; sl < g->pool_used; sl++) g->pool_where[g->pool_key[sl]] = -1;
    if (g->pool_used > g->xp_lo) g->pool_used = g->xp_lo;
    g->xp_lent = 1;
    g->xp_lent_lo = g->xp_lo;
    /* the free cache slots, shared out evenly over the layers: fixed by the cache's state when the prompt starts, so
       which experts are kept (and run on the GPU in later chunks) depends only on the router's choices */
    g->xp_kq = g->xp_keep && g->xp_ncl ? (g->xp_lo - g->pool_used) / g->xp_ncl : 0;
    if (g->xp_kept) memset(g->xp_kept, 0, sizeof(int) * (size_t)g->m->c[C_LAYERS]);
    g->xp_prep = 1;
}
/* M5.3a: lazy top-down lending — evict only slots [lim, pool_used) so warm experts below lim stay resident. */
static void xp_borrow(Gpu *g, int lim) {
    if (lim < 0) lim = 0;
    for (int sl = lim; sl < g->pool_used; sl++) g->pool_where[g->pool_key[sl]] = -1;
    if (g->pool_used > lim) g->pool_used = lim;
    if (!g->xp_lent || lim < g->xp_lent_lo) g->xp_lent_lo = lim;
    g->xp_lent = 1;
}
static void xp_prep_prompt(Gpu *g) {
    if (g->xp_prep) return;
    g->xp_kq = (g->xp_keep && g->xp_ncl && g->pool_used < g->xp_lo) ? (g->xp_lo - g->pool_used) / g->xp_ncl : 0;
    if (g->xp_kept) memset(g->xp_kept, 0, sizeof(int) * (size_t)g->m->c[C_LAYERS]);
    g->xp_prep = 1;
}
/* M5.3a: deterministic medium-prompt cutoff scaling (16..511 rows) when moe_prefill_min is at its default. */
static int xp_eff_min(const Gpu *g, int layer, int T) {
    /* GPU and CPU expert products round differently, so the grouped-prefill cutoff
       must stay the same for VKLLM_XP_WAVE=0 and 1. Lowering it to 8 rows changed
       Qwen3-Coder greedy text on the RTX 4060. */
    if (!xp_adapt_enabled() || !g->xp_fixed || g->xp_bal || g->xp_min != XP_MIN_DEFAULT || T >= 512)
        return g->xp_min;
    if (g->xp_kept && g->xp_kept[layer] < g->xp_kq && g->pool_used < g->xp_lo) {
        int m = (T * 16 + 511) / 512;
        return m < 8 ? 8 : (m > 16 ? 16 : m);
    }
    int m = (T * XP_MIN_DEFAULT + 511) / 512;
    return m < 16 ? 16 : (m > XP_MIN_DEFAULT ? XP_MIN_DEFAULT : m);
}
/* M1.2b: switch between non-overlapping decode scratch (T <= SPEC_MAX+1) and aliased prefill scratch + xg. */
static void ws_select(Gpu *g, GpuGraph *m, int T) {
    if (!g->ws_lend) return;
    int want_pre = (T > SPEC_MAX + 1) || (g->xp_on && T >= g->xp_T);
    if (want_pre) {
        if (xp_adapt_enabled()) {
            if (g->pool_used > g->ws_perm) xp_borrow(g, g->ws_perm);
        } else {
            xp_lend(g);
        }
        g->scratch = g->scratch_pre;
        memcpy(g->s, g->s_pre, sizeof g->s);
        g->qx_cap = g->qx_cap_pre;
        g->ws_mode = 1;
        g->ws_dirty = 1;
    } else {
        if (g->ws_dirty) {
            VkDeviceSize slot_d = (VkDeviceSize)(2 * m->c[C_MOE_INTER]) * row_sz(g->pool_tg, m->c[C_HIDDEN]).d;
            VkDeviceSize zoff = (g->pgu.d - g->pool_gu.addr) + (VkDeviceSize)g->pool_n * slot_d;
            if (!cmd_begin(g)) {
                vkCmdFillBuffer(g->cmd, g->pool_gu.buf, zoff, slot_d, 0);
                cmd_submit_wait(g);
            }
            g->ws_dirty = 0;
        }
        g->scratch = g->scratch_dec;
        memcpy(g->s, g->s_dec, sizeof g->s);
        g->qx_cap = g->qx_cap_dec;
        g->ws_mode = 0;
    }
}
/* Before the first decoding step after a prompt: the experts the prompt chose most go into the cache (they are likely
   to be chosen while answering it), into free slots first and then in place of colder ones. */
static void pool_refill(Gpu *g, GpuGraph *m) {
    pq_flush(g, m);
    if (gpu_failed(g)) return;
    ws_select(g, m, 1);
    if (gpu_failed(g)) return;
    int had_lent = g->xp_lent;
    g->xp_lent = 0;
    g->xp_lent_lo = g->pool_n;
    g->xp_prep = 0;
    g->pc_pending = 0;
    if (!g->pool_n || !g->pc || (g->pc_tok <= 0 && !(had_lent && g->ec_restored && g->pool_used < g->pool_n))) return;
    int NL = m->c[C_LAYERS], E = m->c[C_EXPERTS];
    size_t nk = (size_t)NL * E;
    int nc = 0, cap = g->refill_max > 0 ? g->refill_max : g->pool_n;
    int *sel = (int *)malloc(sizeof(int) * (size_t)g->pool_n * 2);
    int *cl = (int *)malloc(sizeof(int) * nk);
    if (!sel || !cl) {
        free(sel); free(cl);
        gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "expert refill");
        return;
    }
    int *ssl = sel + g->pool_n;
    for (size_t k = 0; k < nk; k++) {
        if (g->pc_tok > 0 && g->pc[k] >= 2)
            g->pool_heat[k] += (uint32_t)(g->ec_rw * g->pc[k] / g->pc_tok + 0.5);   /* old policy: a guess at its uses in the next 256 steps, at half weight */
        if (g->pool_where[k] < 0 && ((g->pc_tok > 0 && g->pc[k] >= 2) || (g->ec_restored && g->pool_used < g->pool_n && g->pool_heat[k] >= 2)))
            cl[nc++] = (int)k;
    }
    if (nc > 1) { cmp_heat = g->pool_heat; qsort(cl, (size_t)nc, sizeof(int), cmp_cand); }
    int budget = (g->pool_n - g->pool_used) + g->pool_n / 4;
    if (budget > cap) budget = cap;
    int ns = 0;
    for (int c = 0; c < nc && ns < budget; c++) {
        int key = cl[c], slot;
        if (g->pool_used < g->pool_n) slot = g->pool_used++;
        else {
            uint32_t mn;
            slot = pool_coldest(g, &mn);
            if (slot < 0 || g->pool_heat[key] <= (uint32_t)g->ec_hmul * mn + (uint32_t)g->ec_hadd) break;   /* sorted: no later candidate passes either */
            g->pool_where[g->pool_key[slot]] = -1;
        }
        g->pool_key[slot] = key; g->pool_where[key] = (int16_t)slot;
        sel[ns] = key; ssl[ns] = slot; ns++;
    }
    if (pool_fill(g, m, sel, ssl, ns)) { free(sel); free(cl); gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert upload"); return; }
    g->refilled += ns; g->promos += ns;
    memset(g->pc, 0, nk * 4); g->pc_tok = 0;
    free(sel); free(cl);
}
/* Gives cache memory back (for a growing key/value cache): keeps the new_n hottest experts. */
static int pool_resize(Gpu *g, GpuGraph *m, int new_n) {
    pq_flush(g, m);
    if (gpu_failed(g)) return -1;
    int keep = 0, used = g->pool_used;
    int *keys = (int *)malloc(sizeof(int) * (size_t)(used + 1)), *slots = (int *)malloc(sizeof(int) * (size_t)(used + 1));
    if (!keys || !slots) { free(keys); free(slots); return -1; }
    for (int sl = 0; sl < used; sl++) keys[keep++] = g->pool_key[sl];
    if (keep > 1) { cmp_heat = g->pool_heat; qsort(keys, (size_t)keep, sizeof(int), cmp_cand); }
    for (int sl = 0; sl < used; sl++) g->pool_where[g->pool_key[sl]] = -1;
    VkDeviceSize before = g->pool_gu.size + g->pool_dn.size;
    rep_clear(g);
    if (g->ws_lend) {
        /* Detach aliased workspace buffers into standalone allocations before freeing pool_gu. */
        Buf ns;
        VkDeviceSize ssz = scratch_layout(m, 0, NULL);
        if (buf_create(g, GPU_MEM_WORKSPACE, &ns, ssz, 0)) { free(keys); free(slots); return -1; }
        Addr n_s[S_N];
        scratch_layout(m, ns.addr, n_s);
        VkBufferCopy cp[4];
        uint32_t ncp = 0;
        cp[ncp++] = (VkBufferCopy){g->s_dec[S_RP] - g->scratch_dec.addr, n_s[S_RP] - ns.addr, (VkDeviceSize)(m->ctx + 1) * 12};
        cp[ncp++] = (VkBufferCopy){g->s_dec[S_INVF] - g->scratch_dec.addr, n_s[S_INVF] - ns.addr, sizeof(float) * (VkDeviceSize)(m->c[C_ROT_DIM] / 2)};
        if (m->separate_rope)
            cp[ncp++] = (VkBufferCopy){g->s_dec[S_INVFG] - g->scratch_dec.addr, n_s[S_INVFG] - ns.addr, sizeof(float) * (VkDeviceSize)(m->hdm / 2)};
        if (m->nemochonk)
            cp[ncp++] = (VkBufferCopy){g->s_dec[S_NCHR] - g->scratch_dec.addr, n_s[S_NCHR] - ns.addr, sizeof(float) * (VkDeviceSize)(m->nc_streams > 0 ? m->nc_streams : 3)};
        if (cmd_begin(g)) { buf_free(g, &ns); free(keys); free(slots); return -1; }
        record_buffer_copy(g, &g->evidence.local_recorded, g->scratch_dec.buf, ns.buf, ncp, cp);
        if (cmd_submit_wait(g)) { buf_free(g, &ns); free(keys); free(slots); return -1; }
        buf_free(g, &g->scratch_pre); buf_free(g, &g->scratch_dec); buf_free(g, &g->xg);
        g->scratch = ns;
        memcpy(g->s, n_s, sizeof g->s);
        g->qx_cap = scratch_qx_elems(m);
        g->ws_lend = 0; g->ws_perm = 0; g->ws_mode = 0; g->ws_dirty = 0;
        if (g->xp_on && buf_create(g, GPU_MEM_WORKSPACE, &g->xg, (VkDeviceSize)m->Bcap * m->c[C_TOPK] * m->c[C_HIDDEN] * 4, 0)) {
            g->xp_on = 0; g->xp_n = 0;
        }
    }
    buf_free(g, &g->pool_gu); buf_free(g, &g->pool_dn);
    g->pool_gu_bytes = 0;
    g->pool_used = 0; g->xp_lent = 0; g->xp_lent_lo = g->pool_n; g->xp_prep = 0;
    if (new_n < 16) {
        fprintf(stderr, "gpu: the hot-expert cache is switched off to make room for the conversation\n");
        g->pool_n = 0; g->vram_used -= before;
        free(keys); free(slots);
        return 0;
    }
    g->pool_n = new_n;
    if (pool_bufs(g, m)) { g->pool_n = 0; free(keys); free(slots); return -1; }
    g->vram_used = g->vram_used - before + g->pool_gu.size + g->pool_dn.size;
    g->xp_n = g->xp_n < g->pool_n / 4 ? g->xp_n : g->pool_n / 4;
    if (g->xp_n > g->xcap && !g->uma) g->xp_n = g->xcap;
    g->xp_lo = g->pool_n - g->xp_n;
    if (keep > g->xp_lo) keep = g->xp_lo;
    for (int j = 0; j < keep; j++) { slots[j] = j; g->pool_key[j] = keys[j]; g->pool_where[keys[j]] = (int16_t)j; }
    g->pool_used = keep;
    int r = pool_fill(g, m, keys, slots, keep);
    fprintf(stderr, "gpu: hot-expert cache shrunk to %d slots to make room for the conversation\n", g->pool_n);
    free(keys); free(slots);
    return r;
}

static uint64_t ecache_hash_graph(const GpuGraph *m) {
    uint64_t h = UINT64_C(14695981039346656037);
    int NL = m->c[C_LAYERS], E = m->c[C_EXPERTS];
    h = ec_fnv1a_u64(h, (uint64_t)NL);
    h = ec_fnv1a_u64(h, (uint64_t)E);
    h = ec_fnv1a_u64(h, (uint64_t)m->c[C_TOPK]);
    h = ec_fnv1a_u64(h, (uint64_t)m->c[C_HIDDEN]);
    h = ec_fnv1a_u64(h, (uint64_t)m->c[C_MOE_INTER]);
    h = ec_fnv1a_u64(h, (uint64_t)m->HCn);
    h = ec_fnv1a_u64(h, (uint64_t)(m->ink != NULL));
    for (int l = 0; l < NL; l++) {
        const Layer *L = &m->layers[l];
        h = ec_fnv1a_u64(h, (uint64_t)l);
        h = ec_fnv1a_u64(h, (uint64_t)L->moe);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_gate_up.type);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_gate_up.rows);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_gate_up.cols);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_down.type);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_down.rows);
        h = ec_fnv1a_u64(h, (uint64_t)L->ex_down.cols);
        if (L->ex_gate_up.data) {
            VkDeviceSize mb = mat_bytes(&L->ex_gate_up);
            size_t nb = mb >= 64 ? 64u : (size_t)mb;
            if (nb) h = ec_fnv1a_bytes(h, L->ex_gate_up.data, nb);
        }
        if (L->ex_down.data) {
            VkDeviceSize mb = mat_bytes(&L->ex_down);
            size_t nb = mb >= 64 ? 64u : (size_t)mb;
            if (nb) h = ec_fnv1a_bytes(h, L->ex_down.data, nb);
        }
        if (L->router.data) {
            VkDeviceSize mb = mat_bytes(&L->router);
            size_t nb = mb >= 64 ? 64u : (size_t)mb;
            if (nb) h = ec_fnv1a_bytes(h, L->router.data, nb);
        }
    }
    return h;
}

static void ecache_load_moe(Gpu *g, GpuGraph *m) {
    if (!g || !m || !ecache_enabled() || g->po || g->pool_n < 32 ||
        env_get("CACHE_PRELOAD") || env_get("KV_SQUEEZE"))
        return;
    int NL = m->c[C_LAYERS], E = m->c[C_EXPERTS];
    size_t nk = (size_t)NL * (size_t)E;
    if (NL <= 0 || E <= 0 || nk < 64 || !g->pool_heat || !g->pool_where || !g->pool_key) return;
    g->ec_hash = ecache_hash_graph(m);
    g->ec_nl = NL;
    g->ec_ne = E;
    g->ec_active = 1;
    g->ec_restored = 0;

    EcEntry *entries = NULL;
    int cnt = 0;
    if (ecache_read_entries("moe", g->ec_hash, NL, E, &entries, &cnt) != 0 || cnt <= 0)
        return;

    uint32_t max_heat = 1u;
    for (int i = 0; i < cnt; i++)
        if (entries[i].heat > max_heat) max_heat = entries[i].heat;

    uint8_t *seen = (uint8_t *)calloc(nk, 1);
    int *keys = (int *)malloc(sizeof(int) * (size_t)g->pool_n);
    int *slots = (int *)malloc(sizeof(int) * (size_t)g->pool_n);
    if (!seen || !keys || !slots) {
        free(seen); free(keys); free(slots); free(entries);
        return;
    }

    int n_fill = 0;
    for (int i = 0; i < cnt; i++) {
        if (entries[i].layer >= (uint32_t)NL || entries[i].expert >= (uint32_t)E || !entries[i].heat)
            continue;
        int l = (int)entries[i].layer, e = (int)entries[i].expert;
        int key = l * E + e;
        if (seen[key]) continue;
        seen[key] = 1;
        if (!m->ink && (l < g->first || l >= g->last)) continue;
        if (!g->L[l].cacheable) continue;
        if (layer_ex_hot(&m->layers[l], e) < 0) continue;
        g->pool_heat[key] = 2u + (uint32_t)((uint64_t)entries[i].heat * 22u / max_heat);
        if (n_fill < g->pool_n) {
            keys[n_fill] = key;
            slots[n_fill] = n_fill;
            n_fill++;
        }
    }

    if (n_fill > 0) {
        if (pool_fill(g, m, keys, slots, n_fill) == 0) {
            for (int j = 0; j < n_fill; j++) {
                g->pool_key[j] = keys[j];
                g->pool_where[keys[j]] = (int16_t)j;
            }
            g->pool_used = n_fill;
            g->ec_restored = n_fill;
        } else {
            memset(g->pool_heat, 0, nk * sizeof(uint32_t));
            gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert cache warm load");
        }
    }
    free(seen); free(keys); free(slots); free(entries);
}

static void ecache_save_moe(const Gpu *g) {
    if (!g || !g->ec_active || !ecache_enabled() || gpu_failed(g) || !g->pool_heat || !g->pool_where)
        return;
    if (g->uses <= 0 && g->xp_gpu_uses + g->xp_cpu_uses <= 0 && g->pc_tok <= 0)
        return;
    size_t nk = (size_t)g->ec_nl * (size_t)g->ec_ne;
    EcEntry *arr = (EcEntry *)malloc(nk * sizeof(EcEntry));
    if (!arr) return;
    int n = 0;
    for (size_t k = 0; k < nk; k++) {
        uint32_t h = g->pool_heat[k];
        if (g->pc && g->pc_tok > 0 && g->pc[k] >= 2)
            h += (uint32_t)(g->ec_rw * g->pc[k] / g->pc_tok + 0.5);
        if (!h && (g->pool_where[k] >= 0 || g->pool_where[k] == -2)) h = 1u;
        if (!h) continue;
        arr[n++] = (EcEntry){ (uint16_t)(k / (size_t)g->ec_ne), (uint16_t)(k % (size_t)g->ec_ne), h };
    }
    if (n > 1) qsort(arr, (size_t)n, sizeof(EcEntry), cmp_ec_entry_desc);
    if (n > 0)
        ecache_write_entries("moe", g->ec_hash, g->ec_nl, g->ec_ne, arr,
                             n < ECACHE_MAX_ENTRIES ? n : ECACHE_MAX_ENTRIES);
    free(arr);
}

/* Staging and bookkeeping of the prompt-informed refill and the grouped expert prefill (xp_layer) */
static int xp_setup(Gpu *g, GpuGraph *m) {
    int NL = m->c[C_LAYERS], E = m->c[C_EXPERTS], K = m->c[C_TOPK], D = m->c[C_HIDDEN], MI = m->c[C_MOE_INTER];
    const char *e;
    if (m->nemochonk) g->xp_on = 0;
    if (g->refill_max >= 0) g->pc = (uint32_t *)calloc((size_t)NL * E, 4);
    int rows[2] = {pool_gu_rows(m), pool_ex_d(m)}, types[2] = {g->pool_tg, g->pool_td}, cols[2] = {pool_ex_d(m), MI};
    const GMat *pm[2] = {&g->pgu, &g->pdn};
    for (int i = 0; i < 2 && g->xp_on; i++) {   /* the matrix kernels read 16-byte words: an expert's parts must start on one */
        RowSz z = row_sz(types[i], cols[i]);
        if (((VkDeviceSize)rows[i] * z.d) % 16 || ((VkDeviceSize)rows[i] * z.s) % 16 || ((VkDeviceSize)rows[i] * z.m) % 16 ||
            pm[i]->d % 16 || pm[i]->s % 16 || pm[i]->m % 16) g->xp_on = 0;
    }
    if (g->pool_n < 64) g->xp_on = 0;
    g->xp_T = (e = env_get("XP_T")) ? atoi(e) : 16;
    if (g->xp_T < 9) g->xp_T = 9;   /* fewer rows are decoding steps, which the cache serves */
    /* Which experts run on the GPU and which on the CPU must not depend on timings: the two round differently, so a
       cutoff tuned from measured times gave a different answer to the same prompt on each run. The default is the
       cutoff the timing loop settled on (30-33 rows on an RTX 4060 + i9-14900KF, Qwen4-35B and Qwen3.6-35B, 2K prompt). */
    g->xp_bal = 0;
    if (g->xp_min_opt < 0) { g->xp_min = 4; g->xp_fixed = 0; }   /* the timing loop below adjusts it */
    else { g->xp_min = g->xp_min_opt > 0 ? g->xp_min_opt : XP_MIN_DEFAULT; g->xp_fixed = 1; }
    if ((e = env_get("XP_BAL")) && atoi(e) > 0) { g->xp_bal = atoi(e); g->xp_min = 2; g->xp_fixed = 1; }   /* 1 row: never worth a copy */
    if ((e = env_get("XP_MIN"))) { g->xp_min = atoi(e) > 0 ? atoi(e) : 1; g->xp_fixed = 1; g->xp_bal = 0; }
    int top_slot = g->ws_lend ? g->ws_perm : g->pool_n;
    g->xp_n = E < top_slot / 4 ? E : top_slot / 4;
    if ((e = env_get("XP_SLOTS")) && atoi(e) >= 0 && atoi(e) <= top_slot / 2) g->xp_n = atoi(e);
    if (!g->xp_on) g->xp_n = 0;
    if (!g->xp_on && !g->pc) return 0;
    if (!g->uma) {   /* host-visible staging for xcap experts, at most XP_STAGE_MB (256 MB) */
        VkDeviceSize per[2][3], one = 0;
        for (int i = 0; i < 2; i++) {
            RowSz z = row_sz(types[i], cols[i]);
            per[i][0] = (VkDeviceSize)rows[i] * z.d; per[i][1] = (VkDeviceSize)rows[i] * z.s; per[i][2] = (VkDeviceSize)rows[i] * z.m;
            one += per[i][0] + per[i][1] + per[i][2];
        }
        VkDeviceSize mb = (e = env_get("XP_STAGE_MB")) ? (VkDeviceSize)atoi(e) : 256;
        int want = g->xp_on ? g->xp_n : 64;
        if ((VkDeviceSize)want * one > (mb << 20)) want = (int)((mb << 20) / one);
        for (g->xcap = want; g->xcap > 0; g->xcap /= 2) {
            VkDeviceSize o = 0;
            for (int i = 0; i < 2; i++) for (int p = 0; p < 3; p++) { g->xs_off[i][p] = o; o += ALIGN(per[i][p] * (VkDeviceSize)g->xcap); }
            g->buf_conc = 1;   /* the copy queue reads xstage */
            int r = buf_create(g, GPU_MEM_STAGING, &g->xstage, o, 1);
            g->buf_conc = 0;
            if (!r && g->xstage.map) break;
            buf_free(g, &g->xstage);
        }
        if (g->xp_n > g->xcap) g->xp_n = g->xcap;
        if (g->xp_n < 8) { g->xp_on = 0; g->xp_n = 0; }
    }
    if (g->xp_on && !g->xg.buf && buf_create(g, GPU_MEM_WORKSPACE, &g->xg, (VkDeviceSize)m->Bcap * K * D * 4, 0)) { g->xp_on = 0; g->xp_n = 0; }
    g->xp_lo = top_slot - g->xp_n;
    size_t na = (size_t)m->Bcap * K;
    g->xcnt = (int *)malloc(sizeof(int) * (size_t)E * 5); g->xstart = g->xcnt + E; g->xfill = g->xstart + E; g->xslot = g->xfill + E; g->xlist = g->xslot + E;
    g->xperm = (int *)malloc(sizeof(int) * na);
    g->xkeys = (int *)malloc(sizeof(int) * (size_t)E * 2); g->xslots = g->xkeys + E;
    size_t nr = 3 * (size_t)(g->xcap + 1) > na ? 3 * (size_t)(g->xcap + 1) : na;
    g->xreg = (VkBufferCopy *)malloc(sizeof(VkBufferCopy) * nr);
    g->xp_ahead = g->xp_on && !g->uma && g->xcap > 0;   /* UMA lays experts straight into the cache slots: nothing to stage ahead */
    if ((e = env_get("XP_AHEAD")) && atoi(e) == 0) g->xp_ahead = 0;
    if (g->xp_ahead) {
        g->xpred = (int *)malloc(sizeof(int) * ((size_t)NL * E + NL + 4 * (size_t)g->xcap));
        g->xpred_n = g->xpred + (size_t)NL * E; g->xs_key = g->xpred_n + NL; g->xs_src = g->xs_key + g->xcap;
        g->xs_mk = g->xs_src + g->xcap; g->xs_ms = g->xs_mk + g->xcap;   /* xs_src / xs_mk / xs_ms: per streamed expert, nl <= xp_n <= xcap */
        g->xs_used = (uint8_t *)malloc((size_t)g->xcap);
        if (!g->xpred || !g->xs_used) g->xp_ahead = 0;
        else memset(g->xpred_n, 0, sizeof(int) * (size_t)NL);
    }
    /* the same machines as the decode side queue (ec_setup may run later, so repeat its conditions here):
       a copy-only queue and staged (non-UMA) experts; VKLLM_EC_ASYNC=0 / VKLLM_EC_DMA=0 keep the old synchronous path */
    g->xp_async = g->xp_on && g->tqfam >= 0 && !g->uma && g->xcap >= EC_PER_LAYER && g->xstage.map;
    if ((e = env_get("EC_ASYNC"))) g->xp_async = g->xp_async && atoi(e) != 0;
    if ((e = env_get("XP_ASYNC"))) g->xp_async = g->xp_async && atoi(e) != 0;
    g->xp_keep = g->xp_on && !g->uma;   /* UMA: unchanged (no PCIe copies to save) */
    if ((e = env_get("XP_KEEP"))) g->xp_keep = g->xp_on && atoi(e) != 0;
    g->xp_ncl = 0;
    for (int l = 0; l < NL; l++) g->xp_ncl += g->L[l].cacheable;
    if (g->xp_keep && !(g->xp_kept = (int *)calloc((size_t)NL, sizeof(int)))) g->xp_keep = 0;
    return 0;
}
/* The key/value caches hold kv_cap positions; a conversation that needs more gets bigger ones (half again, at least
   `need`), the positions so far copied over. Memory the plan counted for the whole context and lent to the hot-expert
   cache comes back from it first. The GPU is idle. */
static void kv_grow(Gpu *g, GpuGraph *m, int need) {
    if (g->vkv_on) {
        int any_non_vkv = 0;
        for (int l = g->first; l < g->last; l++)
            if (g->L[l].on && m->layers[l].full && m->layers[l].kv_src < 0 && !g->L[l].vkv_on) any_non_vkv = 1;
        if (!any_non_vkv) return;
    }
    if (need <= g->kv_cap || g->kv_cap >= m->ctx) return;
    const char *e = env_get("KV_STEP");
    int step = e && atoi(e) > 0 ? atoi(e) : 1024, oc = g->kv_cap;
    int64_t target = (int64_t)oc + oc / 2;
    if (target < need) target = need;
    target = (target + step - 1) / step * step;
    int nc = target > m->ctx ? m->ctx : (int)target;
    VkDeviceSize delta = 0;
    for (int l = g->first; l < g->last; l++) {
        const Layer *L = &m->layers[l];
        if (g->L[l].on && L->full && L->kv_src < 0 && !g->L[l].vkv_on) delta += kv_bytes(m, L, nc) - kv_bytes(m, L, oc);
    }
    if (g->pool_n && g->vram_used + delta > g->vram_limit) {
        VkDeviceSize over = g->vram_used + delta - g->vram_limit, sb = pool_slot_bytes(g);
        if (pool_resize(g, m, g->pool_n - (int)((over + sb - 1) / sb))) { gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert upload"); return; }
    }
    for (int l = g->first; l < g->last; l++) {
        const Layer *L = &m->layers[l]; GLayer *G = &g->L[l];
        if (!G->on || !L->full || L->kv_src >= 0 || G->vkv_on) continue;
        int oc_l = layer_kv_slots(L, oc), nc_l = layer_kv_slots(L, nc);
        if (nc_l == oc_l) continue;
        Buf nb;
        while (buf_create(g, GPU_MEM_KV, &nb, kv_bytes(m, L, nc), 0)) {
            if (gpu_failed(g)) return;
            if (!g->pool_n) { gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "KV growth"); return; }
            if (pool_resize(g, m, g->pool_n / 2)) { gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "expert upload"); return; }
        }
        VkDeviceSize row = (VkDeviceSize)L->nkv * L->kv_row, oh = kv_half(m, L, oc), nh = kv_half(m, L, nc);
        VkBufferCopy c[4]; int ncp = 2;
        c[0] = (VkBufferCopy){0, 0, (VkDeviceSize)oc_l * row};
        c[1] = (VkBufferCopy){oh, nh, (VkDeviceSize)oc_l * row};
        if (m->kvt == KV_BIPHASIC && m->kv_frontier > 0) {
            VkDeviceSize fb = (VkDeviceSize)kv_biphasic_front_bytes(L->nkv, L->hd, m->kv_frontier);
            c[2] = (VkBufferCopy){(VkDeviceSize)oc_l * row, (VkDeviceSize)nc_l * row, fb};
            c[3] = (VkBufferCopy){oh + (VkDeviceSize)oc_l * row, nh + (VkDeviceSize)nc_l * row, fb};
            ncp = 4;
        }
        if (cmd_begin(g)) { buf_free(g, &nb); return; }
        record_buffer_copy(g, &g->evidence.local_recorded, G->kvbuf.buf, nb.buf, (uint32_t)ncp, c);
        if (cmd_submit_wait(g)) { buf_free(g, &nb); return; }
        buf_free(g, &G->kvbuf);
        G->kvbuf = nb; G->kc = nb.addr; G->vc = nb.addr + nh;
    }
    for (int l = g->first; l < g->last; l++)   /* Gemma 4: layers that read an earlier layer's cache */
        if (g->L[l].on && m->layers[l].full && m->layers[l].kv_src >= 0) { g->L[l].kc = g->L[m->layers[l].kv_src].kc; g->L[l].vc = g->L[m->layers[l].kv_src].vc; }
    g->vram_used += delta; g->kv_cap = nc;
    rep_clear(g);   /* recorded steps hold the old cache addresses */
    fprintf(stderr, "gpu: key/value cache grown to %d positions\n", nc);
}

static void debug_latency(Gpu *g);
int gpu_upload(Gpu *g, GpuGraph *m, int first, int last) {
    g->evidence.layers_ready = 0;
    g->evidence.model_layers = m->c[C_LAYERS];
    g->evidence.kv_format = m->kvt;
    rep_clear(g);
    g->m = m; g->first = first; g->last = last;
    double t0 = now_sec();
    if (!g->uma && buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1)) return -1;
    if (g->kv_cap <= 0 || g->kv_cap > m->ctx) g->kv_cap = m->ctx;
    VkDeviceSize total = 0;
    int n_vkv = 0, any_vkv_idx = 0;
    for (int l = first; l < last; l++) {
        const Layer *L = &m->layers[l];
        GLayer *G = &g->L[l];
        MatRef mr[40]; VecRef vr[32]; int nv;
        int with_ex = G->ex_res || !L->moe;
        int nm = layer_refs(m, L, G, mr, vr, &nv, with_ex);
        VkDeviceSize wsz = layer_bytes(m, L, with_ex), ssz = state_bytes(m, L, m->mtp_present || m->df.present);
        int own_kv = L->full && L->kv_src < 0;
        G->vkv_on = g->vkv_on && own_kv && !L->window && m->kvt != KV_BIPHASIC;
        if (G->vkv_on) {
            G->vkv_idx = n_vkv++;
            G->vkv_evicted_pg = 4;
            G->vkv_hot_start = 64;
            G->vkv_ret_n = 0;
            G->vkv_ret_valid = 0;
            G->vkv_ret_age = 0;
            G->vkv_q_captured = 0;
            G->vkv_nret_pgs = 0;
            G->vkv_upload_n = 0;
            if (L->has_idx) any_vkv_idx = 1;
        }
        int layer_kv_cap = G->vkv_on ? g->vkv_max : g->kv_cap;
        if (own_kv) ssz -= kv_bytes(m, L, m->ctx);   /* the key/value cache has a buffer of its own, which grows (kv_grow) */
        if (buf_create(g, GPU_MEM_WEIGHTS, &G->wbuf, wsz, g->uma) || buf_create(g, GPU_MEM_STATE, &G->sbuf, ssz, 0) || (own_kv && buf_create(g, GPU_MEM_KV, &G->kvbuf, kv_bytes(m, L, layer_kv_cap), 0))) {
            fprintf(stderr, "gpu: out of GPU memory at layer %d\n", l);
            return -1;
        }
        VkDeviceSize off = 0;
        for (int i = 0; i < nm; i++) if (upload_mat(g, &G->wbuf, &off, mr[i].m, mr[i].g)) return -1;
        for (int i = 0; i < nv; i++) {
            if (upload(g, &G->wbuf, off, vr[i].p, vr[i].n * 4)) return -1;
            *vr[i].g = G->wbuf.addr + off;
            off += VEC(vr[i].n);
        }
        /* per-conversation state */
        int nvh = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
        int nkv = L->nkv, id = m->c[C_IDX_DIM];
        Addr a = G->sbuf.addr;
        if (L->full && L->kv_src >= 0) {   /* Gemma 4: the cache of an earlier layer (planned onto the GPU with it) */
            G->kc = g->L[L->kv_src].kc; G->vc = g->L[L->kv_src].vc;
        } else if (L->full) {
            G->kc = G->kvbuf.addr; G->vc = G->kc + kv_half(m, L, layer_kv_cap);
            if (L->has_idx) { G->iraw = a; a += VEC((size_t)idx_slots_g(m) * id); G->icomp = a; }
        } else {
            G->ring_sz = VEC((size_t)conv_slots_g(m) * conv_channels_g(m)); G->S_sz = VEC((size_t)nvh * dk * dv);
            G->ring = a; G->S = a + G->ring_sz; G->snap = G->S + G->S_sz;
            G->snap_stride = (VkDeviceSize)nvh * dk * dv * 4;
            if (!m->short_conv && !m->ink && m->HCn == 1 && m->c[C_EXPERTS] == 0) {
                VkDeviceSize snap_total = (m->mtp_present || m->df.present) ? (VkDeviceSize)SPEC_MAX * G->S_sz : 0;
                G->chain_ring_bak = G->snap + snap_total;
                G->chain_S_bak = G->chain_ring_bak + G->ring_sz;
            }
        }
        G->on = 1;
        total += wsz + ssz + (own_kv ? G->kvbuf.size : 0);
    }
    if (!n_vkv) g->vkv_on = 0;
    int pool_done = 0;
    if (g->pool_n && g->ws_lend) {
        if (pool_create(g, m)) return -1;
        pool_done = 1;
        if (!g->pool_n) g->ws_lend = 0;
    }
    VkDeviceSize ssz = scratch_layout(m, 0, NULL);
    if (!g->ws_lend) {
        if (buf_create(g, GPU_MEM_WORKSPACE, &g->scratch, ssz, 0)) { fprintf(stderr, "gpu: out of GPU memory\n"); return -1; }
        scratch_layout(m, g->scratch.addr, g->s);
        g->qx_cap = scratch_qx_elems(m);
    } else {
        ssz = g->scratch_dec.size;
    }
    size_t iosz = (size_t)m->Bcap * m->W * 4;
    if (m->nemochonk) {
        size_t Bc = (size_t)m->Bcap, D = (size_t)m->c[C_HIDDEN];
        size_t ns = (size_t)(m->nc_streams > 0 ? m->nc_streams : 3);
        size_t topk = (size_t)(m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048);
        size_t need = ALIGN(Bc * ns * D * 4) + ALIGN(Bc * topk * 4) + ALIGN(Bc * 4);
        if (need > iosz) iosz = need;
    }
    {   /* host-visible exchange area: hidden state, RoPE positions, router results / CPU experts, DFlash taps, Virtual KV Q/flags */
        size_t Bc = (size_t)m->Bcap, D = (size_t)m->c[C_HIDDEN], K = m->c[C_TOPK] > 0 ? (size_t)m->c[C_TOPK] : 1;
        size_t o = ALIGN(iosz);
        g->io_pli_off = o; o += m->gple_dim ? ALIGN(Bc * (size_t)m->c[C_LAYERS] * m->gple_dim * 4) : 0;
        g->io_rp_off = o; o += ALIGN((Bc + 1) * 12);
        g->io_x_off = o; o += ALIGN(Bc * D * 4);
        g->io_topi_off = o; o += ALIGN(Bc * K * 4);
        g->io_topw_off = o; o += ALIGN(Bc * K * 4);
        g->io_cp_off = o; o += ALIGN(Bc * D * 4);
        g->io_layer_stride = ALIGN(Bc * K * 4);   /* per layer: the cache's slot numbers and weights (an unsubmitted command buffer reads them later) */
        g->io_idx_off = o; o += g->io_layer_stride * (size_t)m->c[C_LAYERS];
        g->io_w2_off = o; o += g->io_layer_stride * (size_t)m->c[C_LAYERS];
        g->io_cap_off = o; o += m->df.present ? (size_t)m->df.ncap * ALIGN(Bc * D * 4) : 0;
        g->io_vkv_q_off = o; g->io_vkv_q_stride = 0;
        g->io_vkv_fl_off = 0; g->io_vkv_fl_stride = 0;
        if (g->vkv_on && n_vkv > 0) {
            g->io_vkv_q_stride = ALIGN((size_t)m->c[C_HEADS] * (size_t)m->hdm * 4);
            o += (size_t)n_vkv * g->io_vkv_q_stride;
            if (any_vkv_idx) {
                g->io_vkv_fl_off = o;
                g->io_vkv_fl_stride = ALIGN((size_t)maxg_of(m) * 4);
                o += (size_t)n_vkv * g->io_vkv_fl_stride;
            }
        }
        if (buf_create(g, GPU_MEM_IO, &g->io, o + 256, io_host())) return -1;
    }
    /* rope frequency table (always in scratch_dec when ws_lend is active) */
    {
        Buf *inv_buf = g->ws_lend ? &g->scratch_dec : &g->scratch;
        Addr *inv_s = g->ws_lend ? g->s_dec : g->s;
        VkDeviceSize invf_off = inv_s[S_INVF] - inv_buf->addr;
        if (upload(g, inv_buf, invf_off, m->inv_freq, sizeof(float) * (m->c[C_ROT_DIM] / 2))) return -1;
        if ((m->separate_rope) && upload(g, inv_buf, inv_s[S_INVFG] - inv_buf->addr, m->inv_freq_g, sizeof(float) * (m->hdm / 2))) return -1;
        if (m->nemochonk && m->nc_head_read && upload(g, inv_buf, inv_s[S_NCHR] - inv_buf->addr, m->nc_head_read, sizeof(float) * (size_t)(m->nc_streams > 0 ? m->nc_streams : 3))) return -1;
    }
    if (g->pool_n && !pool_done && pool_create(g, m)) return -1;
    if (g->pool_n && xp_setup(g, m)) return -1;
    if (g->pool_n) ec_setup(g, m);
    if (g->pool_n) ecache_load_moe(g, m);
    if (g->pool_n && env_get("CACHE_PRELOAD")) {   /* test hook: fill the cache with experts 0, 1, 2... of every layer, so short runs use it */
        int E = m->c[C_EXPERTS], gu_r = pool_gu_rows(m), ex_d = pool_ex_d(m);
        for (int e = 0; e < E && g->pool_used < g->pool_n; e++)
            for (int l = first; l < last && g->pool_used < g->pool_n; l++) {
                if (!g->L[l].cacheable) continue;
                int he = layer_ex_hot(&m->layers[l], e);
                if (he < 0) continue;
                int slot = g->pool_used++, key = l * E + e;
                if (pool_put(g, &g->pool_gu, &g->pgu, &m->layers[l].ex_gate_up, he, gu_r, slot) || pool_put(g, &g->pool_dn, &g->pdn, &m->layers[l].ex_down, he, ex_d, slot)) return -1;
                g->pool_key[slot] = key; g->pool_where[key] = (int16_t)slot;
            }
    }
    if (stage_flush(g)) return -1;
    if (g->stage.buf && (!g->pool_n || g->uma)) buf_free(g, &g->stage);   /* UMA cache promotions write mapped weights */
    if (env_get("KV_SQUEEZE")) g->vram_limit = g->vram_used;   /* test hook: growing the key/value cache has to shrink the expert cache */
    g->reset_pending = 1;
    phase_setup(g);

    g->ec_prof = env_get("EC_PROF") ? atoi(env_get("EC_PROF")) : 0;
    if (g->xp_on && env_get("XP_PROF")) {   /* GPU timestamps around a grouped prefill layer's copies and expert products */
        VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 4;
        if (vkCreateQueryPool(g->dev, &qi, NULL, &g->xqp) != VK_SUCCESS) g->xqp = VK_NULL_HANDLE;
        g->tsper = g->props.limits.timestampPeriod;
        g->xprof2 = atoi(env_get("XP_PROF")) > 1;   /* 2: one line per layer and chunk */
    }
    if (env_get("GPU_DEBUG")) debug_latency(g);
    if (gpu_failed(g)) return -1;
    int nex = 0, nmoe = 0;
    for (int l = first; l < last; l++) { nex += gpu_layer_experts(g,l); nmoe += m->layers[l].moe; }
    fprintf(stderr, "gpu: %s, %d layers (%.2f GB) uploaded in %.1f s", g->props.deviceName, last - first,
            (total + ssz) / 1e9, now_sec() - t0);
    if (nmoe) fprintf(stderr, "; experts in GPU memory for %d of %d layers%s", nex, nmoe,
                      g->pool_n ? " (whole layers), cache misses run on the CPU" : ", the rest run on the CPU");
    g->evidence.layers_ready = 1;
    g->evidence.whole_expert_layers = nex;
    for (int l = first; l < last; l++)
        if (gpu_layer_experts(g,l)) g->evidence.whole_expert_mask[l / 64] |= UINT64_C(1) << (l % 64);
    if (g->has_coop) fprintf(stderr, "; coop-matrix on (tensor cores for %d or more tokens)", g->coop_min);
    if (g->has_dp4a && g->pipe[PL_Q8ACT] && g->pipe[PL_MMDP4A]) fprintf(stderr, "; dp4a on");
    if (g->pipe[PL_LUT_GEMV] && m->lut_mode != LUT_MODE_OFF)
        fprintf(stderr, "; lut-flute%s on%s", g->lut_sub32 ? "32" : "", g->vk_lut_gemm ? " (+slm)" : "");
    if (g->pool_n) {
        fprintf(stderr, "; hot-expert cache: %d slots (%.2f GB)%s", g->pool_n,
                ((g->pool_gu_bytes ? g->pool_gu_bytes : g->pool_gu.size) + g->pool_dn.size) / 1e9,
                g->ws_lend ? " [ws-lend]" : "");
        if (g->ec_restored > 0) fprintf(stderr, ", %d warm", g->ec_restored);
    }
    if (g->vkv_on) fprintf(stderr, "; virtual-kv: %d slots (64 sink + %d cold + %d hot)", g->vkv_max, g->vkv_ret_cap, g->vkv_hot_cap);
    fprintf(stderr, "\n");
    {
        int dp4a_on = g->has_dp4a && g->pipe[PL_Q8ACT] && g->pipe[PL_MMDP4A];
        int lut_on = g->pipe[PL_LUT_GEMV] && m->lut_mode != LUT_MODE_OFF;
        char dec[96] = "";
        if (dp4a_on) snprintf(dec, sizeof dec, "dp4a%s", lut_on ? (g->lut_sub32 ? "+lut-flute32" : "+lut-flute") : "");
        else if (g->mm_sub32) snprintf(dec, sizeof dec, "mm32%s", lut_on ? "+lut-flute32" : "");
        else snprintf(dec, sizeof dec, "mm-portable%s", lut_on ? "+lut-flute" : "");
        char pf[64] = "";
        if (g->has_coop) snprintf(pf, sizeof pf, "coopmat-fp16 (%ux%ux%u, T>=%d)",
                                  (unsigned)(g->coop_m ? g->coop_m : 16),
                                  (unsigned)(g->coop_n ? g->coop_n : 16),
                                  (unsigned)(g->coop_k ? g->coop_k : 16), g->coop_min);
        else snprintf(pf, sizeof pf, "f32-mm (coopmat off)");
        fprintf(stderr, "gpu: kernels: prefill=%s, decode=%s%s, subgroup=%u",
                pf, dec, g->fmoe_on ? "+fmoe" : "", (unsigned)g->subgroup_size);
        if (g->sub32_rss || g->coop_rss) fprintf(stderr, " (required-32 via subgroup_size_control)");
        else if (g->subgroup_min && g->subgroup_max && (g->subgroup_min != g->subgroup_size || g->subgroup_max != g->subgroup_size))
            fprintf(stderr, " (ctrl %u-%u)", (unsigned)g->subgroup_min, (unsigned)g->subgroup_max);
        fprintf(stderr, "\n");
    }
    return 0;
}

void gpu_reset(Gpu *g) { if (g) { g->reset_pending = 1; g->nrestore = 0; g->po_sync = 0; } }
void gpu_restore_state(Gpu *g, int layer, int snap) {
    if (!g || gpu_failed(g)) return;
    if (layer < g->first || layer >= g->last || snap < 0 || snap >= SPEC_MAX ||
        !g->L[layer].snap_stride || g->L[layer].snap < g->L[layer].sbuf.addr ||
        g->L[layer].snap - g->L[layer].sbuf.addr > g->L[layer].sbuf.size ||
        (VkDeviceSize)snap >= (g->L[layer].sbuf.size - (g->L[layer].snap - g->L[layer].sbuf.addr)) /
                              g->L[layer].snap_stride) {
        gpu_fault(g, VK_ERROR_UNKNOWN, "invalid speculative rollback");
        return;
    }
    for (int i = 0; i < g->nrestore; i++) if (g->restore[i].layer == layer) { g->restore[i].snap = snap; return; }
    if (g->nrestore < MAX_LAYERS) { g->restore[g->nrestore].layer = layer; g->restore[g->nrestore].snap = snap; g->nrestore++; }
    else gpu_fault(g, VK_ERROR_UNKNOWN, "speculative rollback capacity");
}

static void vkv_tier_reset_layer(Gpu *g, int l);
static int  vkv_tier_store(Gpu *g, GLayer *G, int l, int pg, const uint8_t *pbuf, size_t page_bytes);
static int  vkv_tier_read_half(Gpu *g, GLayer *G, int l, int pg, int kv, uint8_t *dst, size_t half);
static int  vkv_compute_box(GLayer *G, const Layer *L, int kvt, int pg, const uint8_t *k_half);
static int  vkv_open_file(Gpu *g, GLayer *G, int l);

/* What the planner may put in GPU memory: 85% of the card, or what the OS lets this program have now minus 384 MB. */
uint64_t gpu_usable_bytes(const Gpu *g) {
    if (!g) return 0;
    VkDeviceSize budget = (VkDeviceSize)(g->vram * 0.85);
    if (g->has_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(g->phys, &mp2);
        VkDeviceSize best = 0;
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
            if ((mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[i] > best) best = mb.heapBudget[i];
        VkDeviceSize lim = vram_limit_bytes();
        if (lim && best > lim) best = lim;
        VkDeviceSize reserve = 384ull << 20;
        if (best > reserve && best - reserve < budget) budget = best - reserve;
    }
    return budget;
}

/* Snapshots of the conversation (see gpu.h): device buffers <-> a host-visible staging buffer <-> io() */
static int state_region(Gpu *g, const Buf *b, Buf *tb, Addr a, size_t n, int wr, gpu_io_fn io, void *ud) {
    if (!n) return 0;
    if (a < b->addr || n > b->size || a - b->addr > b->size - n || n > tb->size) return -1;
    VkBufferCopy c = {0, 0, n};
    if (wr) {
        c.srcOffset = a - b->addr;
        if (cmd_begin(g)) return -1;
        record_io_copy(g, 0, b->buf, tb->buf, 1, &c);
        if (cmd_submit_wait(g)) return -1;
        return io(ud, tb->map, n, 1);
    }
    if (io(ud, tb->map, n, 0)) return -1;
    c.dstOffset = a - b->addr;
    if (cmd_begin(g)) return -1;
    record_io_copy(g, 1, tb->buf, b->buf, 1, &c);
    return cmd_submit_wait(g);
}
int gpu_state_layer(Gpu *g, GpuGraph *m, int l, int wr, int pos, gpu_io_fn io, void *ud) {
    if (!g || gpu_failed(g) || !m || !io || l < g->first || l >= g->last ||
        pos < 0 || pos > m->ctx || (wr && pos && g->reset_pending)) return -1;
    GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
    if (!G->on) return -1;
    if (!wr && L->full && !G->vkv_on && pos > g->kv_cap) kv_grow(g, m, pos);
    if (gpu_failed(g)) return -1;
    int nvh = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV], CD = conv_channels_g(m);
    size_t id = (size_t)m->c[C_IDX_DIM];
    /* Wave C3.1: composable 3-tier block KV snapshot save/restore (works even after VRAM eviction!) */
    if (L->full && L->kv_src < 0 && G->vkv_on && ((wr && G->vkv_evicted_pg > 4) || (!wr && pos > 64 + g->vkv_hot_cap))) {
        size_t rowb = (size_t)L->nkv * L->kv_row;
        size_t half = 16 * rowb;
        int hbase = g->vkv_hot_base, hcap = g->vkv_hot_cap;
        size_t need_st = (size_t)(64 > hcap ? 64 : hcap) * rowb;
        if (need_st < half) need_st = half;
        Buf tb = {0}, *st = NULL;
        if (g->stage.buf && g->stage.map && g->stage.size >= need_st && !g->ncopies) st = &g->stage;
        else {
            if (buf_create(g, GPU_MEM_STAGING, &tb, need_st, 1)) return -1;
            st = &tb;
        }
        int bad = 0;
        if (wr) {
            uint8_t *ptmp = (uint8_t *)malloc(half);
            if (!ptmp) bad = 1;
            for (int kv = 0; kv < 2 && !bad; kv++) {
                Addr base = kv == 0 ? G->kc : G->vc;
                bad = state_region(g, &G->kvbuf, st, base, (size_t)64 * rowb, 1, io, ud);
                for (int pg = 4; pg < G->vkv_evicted_pg && !bad; pg++) {
                    if (vkv_tier_read_half(g, G, l, pg, kv, ptmp, half) != 0 || io(ud, ptmp, half, 1) != 0) bad = 1;
                }
                int rem = pos - G->vkv_hot_start;
                if (rem > 0 && !bad) {
                    int p0 = G->vkv_hot_start % hcap;
                    int n1 = rem < hcap - p0 ? rem : hcap - p0, n2 = rem - n1;
                    if (n1 > 0) bad = state_region(g, &G->kvbuf, st, base + (Addr)(hbase + p0) * rowb, (size_t)n1 * rowb, 1, io, ud);
                    if (n2 > 0 && !bad) bad = state_region(g, &G->kvbuf, st, base + (Addr)hbase * rowb, (size_t)n2 * rowb, 1, io, ud);
                }
            }
            free(ptmp);
        } else {
            vkv_tier_reset_layer(g, l);
            int hot_start = ((pos - hcap + 15) / 16) * 16;
            if (hot_start < 64) hot_start = 64;
            int ev_pg = hot_start / 16;
            int ncold = ev_pg - 4;
            uint8_t *cold_k = ncold > 0 ? (uint8_t *)malloc((size_t)ncold * half) : NULL;
            uint8_t *full_pg = ncold > 0 ? (uint8_t *)malloc(2 * half) : NULL;
            if (ncold > 0 && (!cold_k || !full_pg)) bad = 1;
            for (int kv = 0; kv < 2 && !bad; kv++) {
                Addr base = kv == 0 ? G->kc : G->vc;
                bad = state_region(g, &G->kvbuf, st, base, (size_t)64 * rowb, 0, io, ud);
                for (int c = 0; c < ncold && !bad; c++) {
                    if (kv == 0) {
                        if (io(ud, cold_k + (size_t)c * half, half, 0) != 0 ||
                            vkv_compute_box(G, L, m->kvt, 4 + c, cold_k + (size_t)c * half) != 0) bad = 1;
                    } else {
                        memcpy(full_pg, cold_k + (size_t)c * half, half);
                        if (io(ud, full_pg + half, half, 0) != 0 ||
                            vkv_tier_store(g, G, l, 4 + c, full_pg, 2 * half) != 0) bad = 1;
                    }
                }
                int rem = pos - hot_start;
                if (rem > 0 && !bad) {
                    int p0 = hot_start % hcap;
                    int n1 = rem < hcap - p0 ? rem : hcap - p0, n2 = rem - n1;
                    if (n1 > 0) bad = state_region(g, &G->kvbuf, st, base + (Addr)(hbase + p0) * rowb, (size_t)n1 * rowb, 0, io, ud);
                    if (n2 > 0 && !bad) bad = state_region(g, &G->kvbuf, st, base + (Addr)hbase * rowb, (size_t)n2 * rowb, 0, io, ud);
                }
            }
            free(cold_k); free(full_pg);
            if (!bad) {
                G->vkv_evicted_pg = ev_pg; G->vkv_hot_start = hot_start;
                G->vkv_ret_n = 0; G->vkv_ret_valid = 0; G->vkv_ret_age = 0; G->vkv_q_captured = 0;
                g->vkv_active = 1;
                rep_clear(g);
            }
        }
        if (L->has_idx && !bad) {
            bad = state_region(g, &G->sbuf, st, G->iraw, (size_t)idx_slots_g(m) * id * 4, wr, io, ud);
            if (!bad) bad = state_region(g, &G->sbuf, st, G->icomp, (m->nemochonk ? (size_t)pos : ((size_t)pos / m->c[C_IDX_RATIO] + 1)) * id * 4, wr, io, ud);
        }
        if (st == &tb) buf_free(g, &tb);
        return bad ? -1 : 0;
    }
    struct { const Buf *b; Addr a; size_t n; } r[8]; int nr = 0;
    if (L->full) {
        if (L->kv_src < 0) {   /* a layer that shares a cache has none of its own */
            size_t rowb = (size_t)L->nkv * L->kv_row;
            if (G->vkv_on && pos > 64) {
                int hbase = g->vkv_hot_base, hcap = g->vkv_hot_cap;
                int p0 = 64 % hcap, rem = pos - 64;
                int n1 = rem < hcap - p0 ? rem : hcap - p0, n2 = rem - n1;
                for (int kv = 0; kv < 2; kv++) {
                    Addr base = kv == 0 ? G->kc : G->vc;
                    r[nr].b = &G->kvbuf; r[nr].a = base; r[nr++].n = (size_t)64 * rowb;
                    if (n1 > 0) { r[nr].b = &G->kvbuf; r[nr].a = base + (Addr)(hbase + p0) * rowb; r[nr++].n = (size_t)n1 * rowb; }
                    if (n2 > 0) { r[nr].b = &G->kvbuf; r[nr].a = base + (Addr)hbase * rowb; r[nr++].n = (size_t)n2 * rowb; }
                }
            } else {
                int kv_rows = layer_kv_slots(L, pos);
                r[nr].b = &G->kvbuf; r[nr].a = G->kc; r[nr++].n = (size_t)kv_rows * rowb;
                r[nr].b = &G->kvbuf; r[nr].a = G->vc; r[nr++].n = (size_t)kv_rows * rowb;
                if (m->kvt == KV_BIPHASIC && m->kv_frontier > 0) {
                    Addr foff = (Addr)g->kv_cap * (Addr)rowb;
                    size_t fbytes = kv_biphasic_front_bytes(L->nkv, L->hd, m->kv_frontier);
                    r[nr].b = &G->kvbuf; r[nr].a = G->kc + foff; r[nr++].n = fbytes;
                    r[nr].b = &G->kvbuf; r[nr].a = G->vc + foff; r[nr++].n = fbytes;
                }
            }
            if (!wr && G->vkv_on) {
                vkv_tier_reset_layer(g, l);
                G->vkv_evicted_pg = 4; G->vkv_hot_start = 64; G->vkv_ret_n = 0;
                G->vkv_ret_valid = 0; G->vkv_ret_age = 0; G->vkv_q_captured = 0;
            }
        }
        if (L->has_idx) {
            r[nr].b = &G->sbuf; r[nr].a = G->iraw; r[nr++].n = (size_t)idx_slots_g(m) * id * 4;
            r[nr].b = &G->sbuf; r[nr].a = G->icomp; r[nr++].n = (m->nemochonk ? (size_t)pos : ((size_t)pos / m->c[C_IDX_RATIO] + 1)) * id * 4;
        }
    } else {
        r[nr].b = &G->sbuf; r[nr].a = G->ring; r[nr++].n = (size_t)conv_slots_g(m) * CD * 4;
        if (!m->short_conv) {
            /* A checkpoint can intervene before decode applies the accepted draft row. */
            Addr state = G->S;
            if (wr) for (int i = 0; i < g->nrestore; ++i)
                if (g->restore[i].layer == l) state = G->snap + (VkDeviceSize)g->restore[i].snap * G->snap_stride;
            r[nr].b = &G->sbuf; r[nr].a = state; r[nr++].n = (size_t)nvh * dk * dv * 4;
        }
    }
    size_t mx = 0;
    for (int i = 0; i < nr; i++) if (r[i].n > mx) mx = r[i].n;
    size_t need_st = mx ? mx : 256;
    Buf tb = {0}, *st = NULL;
    if (g->stage.buf && g->stage.map && g->stage.size >= need_st && !g->ncopies) {
        st = &g->stage;
    } else if (need_st <= STAGE_SIZE && !g->stage.buf && !g->ncopies) {
        if (!buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1) && g->stage.map) st = &g->stage;
        else buf_free(g, &g->stage);
    }
    if (!st) {
        if (buf_create(g, GPU_MEM_STAGING, &tb, need_st, 1)) return -1;
        st = &tb;
    }
    int bad = 0;
    for (int i = 0; i < nr && !bad; i++) bad = state_region(g, r[i].b, st, r[i].a, r[i].n, wr, io, ud);
    if (st == &tb) buf_free(g, &tb);
    return bad ? -1 : 0;
}
void gpu_state_done(Gpu *g) { if (g && !gpu_failed(g)) { g->reset_pending = 0; g->nrestore = 0; g->po_sync = 0; rep_clear(g); } }

/* Wave C3.2: device-local cross-slot KV prefix clone for --max-slots continuous batching */
int gpu_copy_kv_prefix(Gpu *g, const GpuGraph *m, int src_base, int dst_base, int n_tokens) {
    if (!g || !m || gpu_failed(g) || n_tokens <= 0 || src_base < 0 || dst_base < 0 || src_base == dst_base) return -1;
    int need = (src_base > dst_base ? src_base : dst_base) + n_tokens;
    if (need > g->kv_cap) kv_grow(g, (GpuGraph *)m, need);
    if (gpu_failed(g) || need > g->kv_cap) return -1;
    int any = 0;
    for (int l = g->first; l < g->last; l++) {
        const Layer *L = &m->layers[l];
        const GLayer *G = &g->L[l];
        if (!G->on || !L->full || L->kv_src >= 0 || G->vkv_on || !G->kvbuf.buf) continue;
        any = 1;
    }
    if (!any) return 0;
    if (cmd_begin(g)) return -1;
    for (int l = g->first; l < g->last; l++) {
        const Layer *L = &m->layers[l];
        const GLayer *G = &g->L[l];
        if (!G->on || !L->full || L->kv_src >= 0 || G->vkv_on || !G->kvbuf.buf) continue;
        VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
        VkDeviceSize nbytes = (VkDeviceSize)n_tokens * row;
        VkDeviceSize vc_off = G->vc - G->kvbuf.addr;
        VkBufferCopy cp[2] = {
            {(VkDeviceSize)src_base * row, (VkDeviceSize)dst_base * row, nbytes},
            {vc_off + (VkDeviceSize)src_base * row, vc_off + (VkDeviceSize)dst_base * row, nbytes}
        };
        vkCmdCopyBuffer(g->cmd, G->kvbuf.buf, G->kvbuf.buf, 2, cp);
    }
    if (cmd_submit_wait(g)) return -1;
    rep_clear(g);
    return 0;
}

/* ------------------------------------------------------------------ gpu_prefill_only: state handoff
   With gpu_prefill_only the CPU owns every layer's conversation state (its key/value caches, DeltaNet memories
   and convolution rings are allocated as on a CPU-only run; the layers' `gpu` flags stay 0). A prefill-sized
   chunk still runs the whole stack here, so the state crosses the boundary both ways:
     wr = 0 (before the run): the key/value rows the CPU wrote since the last handoff ([po_sync, m->pos)) and
             every layer's convolution ring and DeltaNet memory move into the GPU buffers (ring and memory also
             on the very first handoff, to seed the zeros / the pre-chunk ring tail);
     wr = 1 (after the run): the rows it just wrote ([m->slot0, m->slot0 + T)) move back, ring and memory in full.
   The KV rows are plain bytes of the one shared kv_type (f16, forced by model_load: q8 / q4 packing would not
   round-trip), and the ring / DeltaNet memory have the same float layout the state file uses on either side,
   so one copy each way is exact. model_load turns the mode on only without the sparse indexer (its GPU ring is
   not the CPU's), so iraw / icomp never cross here. */
void gpu_po_sync(Gpu *g, GpuGraph *m, int wr, int T) {
    if (!g || !g->po || gpu_failed(g)) return;
    int NL = m->c[C_LAYERS], CD = conv_channels_g(m);
    int p0 = wr ? m->slot0 : g->po_sync, p1 = wr ? m->slot0 + T : m->pos;
    int rows = p1 > p0;
    if (!wr && !rows && m->slot0 > 0) return;   /* nothing is new on the CPU, and the GPU state is current */
    if (p1 > g->kv_cap) kv_grow(g, m, p1);
    if (gpu_failed(g)) return;
    for (int l = 0; l < NL; l++) {
        const Layer *L = &m->layers[l];
        GLayer *G = &g->L[l];
        struct { const Buf *b; VkDeviceSize off; size_t n; const void *p; } R[8]; int nr = 0;
        if (!G->on || L->has_idx) continue;
        if (L->full && L->kv_src < 0) {
            if (!rows) continue;   /* its cache only changes with new rows */
            size_t row = (size_t)L->nkv * L->kv_row;
            if (L->kv_ring > 0) {
                int ring = L->kv_ring, cnt = p1 - p0;
                if (cnt >= ring) {
                    R[nr].b = &G->kvbuf; R[nr].off = 0; R[nr].p = L->kc; R[nr++].n = (size_t)ring * row;
                    R[nr].b = &G->kvbuf; R[nr].off = G->vc - G->kvbuf.addr; R[nr].p = L->vc; R[nr++].n = (size_t)ring * row;
                } else {
                    int s0 = p0 % ring, n1 = cnt <= ring - s0 ? cnt : ring - s0, n2 = cnt - n1;
                    R[nr].b = &G->kvbuf; R[nr].off = (VkDeviceSize)s0 * row; R[nr].p = (const char *)L->kc + (size_t)s0 * row; R[nr++].n = (size_t)n1 * row;
                    R[nr].b = &G->kvbuf; R[nr].off = G->vc - G->kvbuf.addr + (VkDeviceSize)s0 * row; R[nr].p = (const char *)L->vc + (size_t)s0 * row; R[nr++].n = (size_t)n1 * row;
                    if (n2 > 0) {
                        R[nr].b = &G->kvbuf; R[nr].off = 0; R[nr].p = L->kc; R[nr++].n = (size_t)n2 * row;
                        R[nr].b = &G->kvbuf; R[nr].off = G->vc - G->kvbuf.addr; R[nr].p = L->vc; R[nr++].n = (size_t)n2 * row;
                    }
                }
            } else {
                R[nr].b = &G->kvbuf; R[nr].off = (VkDeviceSize)p0 * row; R[nr].p = (const char *)L->kc + (size_t)p0 * row; R[nr++].n = (size_t)(p1 - p0) * row;
                R[nr].b = &G->kvbuf; R[nr].off = G->vc - G->kvbuf.addr + (VkDeviceSize)p0 * row; R[nr].p = (const char *)L->vc + (size_t)p0 * row; R[nr++].n = (size_t)(p1 - p0) * row;
            }
        } else if (!L->full) {
            R[nr].b = &G->sbuf; R[nr].off = G->ring - G->sbuf.addr; R[nr].p = L->conv_ring; R[nr++].n = (size_t)conv_slots_g(m) * CD * 4;
            if (!m->short_conv) {
                R[nr].b = &G->sbuf; R[nr].off = G->S - G->sbuf.addr; R[nr].p = L->S;
                R[nr++].n = (size_t)m->c[C_LIN_NV] * m->c[C_LIN_DK] * m->c[C_LIN_DV] * 4;
            }
        }
        size_t mx = 0;
        for (int i = 0; i < nr; i++) if (R[i].n > mx) mx = R[i].n;
        if (!mx) continue;
        Buf tb;
        if (buf_create(g, GPU_MEM_STAGING, &tb, (VkDeviceSize)mx, 1)) {
            gpu_fault(g, VK_ERROR_OUT_OF_DEVICE_MEMORY, "prefill handoff staging");
            return;
        }
        for (int i = 0; i < nr; i++) {
            if (!R[i].p || R[i].n > R[i].b->size || R[i].off > R[i].b->size - R[i].n) {
                gpu_fault(g, VK_ERROR_UNKNOWN, "prefill state bounds");
                break;
            }
            VkBufferCopy c = {0, 0, R[i].n};
            if (wr) {
                c.srcOffset = R[i].off;
                if (cmd_begin(g)) break;
                record_io_copy(g, 0, R[i].b->buf, tb.buf, 1, &c);
                if (cmd_submit_wait(g)) break;
                memcpy((void *)R[i].p, tb.map, R[i].n);
            } else {
                memcpy(tb.map, R[i].p, R[i].n);
                c.dstOffset = R[i].off;
                if (cmd_begin(g)) break;
                record_io_copy(g, 1, tb.buf, R[i].b->buf, 1, &c);
                if (cmd_submit_wait(g)) break;
            }
        }
        buf_free(g, &tb);
        if (gpu_failed(g)) return;
    }
    /* A CPU-only prefix after reset already supplied the recurrent state.
       Do not clear that state in run_pre when the first large chunk arrives. */
    if (!wr && p1 > 0) g->reset_pending = 0;
    if (rows) g->po_sync = p1;
}
int gpu_po(const Gpu *g) { return g && g->po; }
void gpu_po_set(Gpu *g, int on) { if (g) { g->po = on; g->po_sync = 0; } }

/* ------------------------------------------------------------------ recording a step */
typedef struct { Addr w, sc, x, y, idx, m; int32_t type, rows, cols, T, xs, ys, xdiv, pad; } PcMM;
typedef struct { Addr w, su, x, y; int32_t rows, cols, T, xs, ys, k2, rowb, pad; } PcExl3;
_Static_assert(sizeof(PcExl3) == 64, "PcExl3 layout must match exl3_gemv.comp");
typedef struct { Addr x, qx, dx; int32_t cols, T, xs, pad; } PcQ8Act;
typedef struct { Addr x, y, w; int32_t n, xs, ys, xg, yg, wg, one_plus, hc_n; float eps, mul; Addr dy, inj; } PcNorm;
_Static_assert(sizeof(PcNorm) == 80, "PcNorm layout must match norm.comp");
typedef struct { Addr a, b, c, d, e; int32_t op, count, n, as, bs, hc, es, k; float f, f2; } PcEw;
typedef struct { Addr logits, idx, w, bias; int32_t E, K, norm, sig; float scale; int32_t n_group, topk_group, draft_k; Addr pool_map; } PcRoute;   /* see route.comp */
_Static_assert(sizeof(PcRoute) == 72, "PcRoute layout must match route.comp");
typedef struct { Addr a, b, c, d, e, rp, invf; int32_t T, nh, kv_rank, d_nope, d_rope, v_dim, slot0, mode, direct_gamma; float eps, scale; } PcMla;
typedef struct { Addr qkv, ring, w; int32_t CD, K, NS, T, slot0; Addr dyn, out; int32_t retain_only; } PcConv;
typedef struct { Addr qkv, ba, z, core, S, snap, alog, dtb, gnorm; int32_t nk, nv, dk, dv, T, snap_n, sig; float eps; } PcDelta;
typedef struct { Addr x, y, w, rp, invf, v, vc; int32_t n, xs, xg, ys, yg, rot, sh, sw, slot0, mode, ring; float eps; int32_t kvt, rowb, vn, direct_gamma; Addr dyn; } PcQk;
_Static_assert(sizeof(PcQk) <= 128, "QK preparation push constants must fit the pipeline layout");
typedef struct { Addr raw, comp, w, rp, invf, iq, sc, fl; int32_t id, ih, ratio, ring, slot0, maxg, gb, rot, sh, sw, mode, T; float eps; Addr dyn; } PcIdx;
typedef struct { Addr q, kc, vc, qp, ao, fl, part; int32_t nh, nkv, hd, slot0, sparse, ratio, gb, maxg, kvt, rowb, gate; float smul; int32_t nsplit, chunk, mode, window; Addr dyn; } PcAttn;
typedef struct { Addr q, kc, vc, qp, ao, fl; int32_t nh, nkv, hd, slot0, sparse, ratio, gb, maxg, kvt, rowb, gate; float smul; int32_t window, hpw, tpw, T, pad; Addr dyn; } PcAttnT;

/* MiniCPM5: the routed experts' weights are multiplied by routed_scaling_factor (stored *10000; 0 = none) */
static float route_scale(const GpuGraph *m) { return m->c[C_ROUTE_SCALE] > 0 ? (float)m->c[C_ROUTE_SCALE] / 10000.0f : 1.0f; }

#define MMCW_ROWS 64   /* weight rows per workgroup of mm_coopw.comp (its RW) */
static int dp4a_active(const Gpu *g) {
    return g->has_dp4a && g->pipe[PL_Q8ACT] && g->pipe[PL_MMDP4A] && g->s[S_QX] && g->s[S_QXD];
}
static int vk_lut_should_dispatch(const Gpu *g, const GMat *W, int T, Addr idx) {
    if (!g || !g->pipe[PL_LUT_GEMV] || !W || W->cols < QBLOCK || (W->cols & 31) != 0) return 0;
    int lm = g->m ? g->m->lut_mode : LUT_MODE_OFF;
    if (lm == LUT_MODE_OFF) return 0;
    LutPlan lp;
    if (g->m && g->m->lut_plan) {
        lp = *g->m->lut_plan;
    } else {
        memset(&lp, 0, sizeof(lp));
        lp.max_vk_batch_t = 8;
    }
    lp.mode             = lm;
    lp.vk_flute_enabled = 1;
    lp.vk_has_dp4a      = dp4a_active(g);
    lp.vk_has_coop      = g->has_coop;
    lp.vk_coop_min      = g->coop_min > 0 ? g->coop_min : 16;
    lp.vk_igpu_lut_gemm = g->vk_lut_gemm;
    return lut_plan_should_use_vk(&lp, W->type, W->rows, W->cols, T, idx != 0);
}
static int dp4a_mat_ok_gt(const Gpu *g, const GMat *W, int T, Addr idx) {
    if (vk_lut_should_dispatch(g, W, T, idx)) return 0;
    return W->type == WT_Q8 || W->type == WT_Q4 || W->type == WT_IQ4NL || W->type == WT_KF4;
}
#define dp4a_mat_ok_t(W, T, idx) dp4a_mat_ok_gt(g, (W), (T), (idx))
static int qx_find(const Gpu *g, Addr x, int cols, int x_rows, int xs, Addr *qx_out, Addr *dx_out) {
    for (int i = 0; i < g->qx_n; i++) {
        const QxEntry *e = &g->qx_tab[i];
        if (e->src == x && e->cols == cols && e->T == x_rows && e->xs == xs) {
            *qx_out = e->qx; *dx_out = e->dx; return 1;
        }
        if (e->cols == cols && e->xs == cols && xs == cols && x >= e->src) {
            VkDeviceSize byte_off = x - e->src;
            VkDeviceSize row_bytes = (VkDeviceSize)cols * 4u;
            if (byte_off % row_bytes == 0) {
                uint64_t r0 = byte_off / row_bytes;
                if (r0 + (uint64_t)x_rows <= (uint64_t)e->T) {
                    *qx_out = e->qx + (Addr)(r0 * (uint64_t)cols);
                    *dx_out = e->dx + (Addr)(r0 * (uint64_t)(cols >> 5) * 4u);
                    return 1;
                }
            }
        }
    }
    return 0;
}
static void q8act_prep_begin(Gpu *g) {
    if (!dp4a_active(g)) return;
    g->qx_n = 0; g->qx_used = 0;
    group(g, 1);
}
static int q8act_prep_add(Gpu *g, Addr x, int cols, int x_rows, int xs) {
    if (!dp4a_active(g) || cols < 256 || (cols & 31) || x_rows <= 0 || g->qx_n >= QX_SLOTS) return 0;
    Addr qa, da;
    if (qx_find(g, x, cols, x_rows, xs, &qa, &da)) return 1;
    size_t elems = ((size_t)x_rows * (size_t)cols + 31u) & ~(size_t)31u;
    if (g->qx_used + elems > g->qx_cap) return 0;
    qa = g->s[S_QX] + (Addr)g->qx_used;
    da = g->s[S_QXD] + (Addr)((g->qx_used >> 5) * 4u);
    PcQ8Act qp = {x, qa, da, cols, x_rows, xs, 0};
    dispatch(g, PL_Q8ACT, &qp, sizeof qp, (uint32_t)(cols >> 5), (uint32_t)x_rows);
    g->qx_tab[g->qx_n++] = (QxEntry){x, qa, da, cols, x_rows, xs};
    g->qx_used += elems;
    return 1;
}
static int q8act_prep_glu(Gpu *g, Addr gu_src, int gu_stride, Addr hs_key, int cols, int x_rows, int act_op) {
    if (!g->fmoe_on || !dp4a_active(g) || cols < 256 || (cols & 31) || x_rows <= 0 || g->qx_n >= QX_SLOTS) return 0;
    Addr qa, da;
    if (qx_find(g, hs_key, cols, x_rows, cols, &qa, &da)) return 1;
    size_t elems = ((size_t)x_rows * (size_t)cols + 31u) & ~(size_t)31u;
    if (g->qx_used + elems > g->qx_cap) return 0;
    qa = g->s[S_QX] + (Addr)g->qx_used;
    da = g->s[S_QXD] + (Addr)((g->qx_used >> 5) * 4u);
    PcQ8Act qp = {gu_src, qa, da, cols, x_rows, gu_stride, (act_op == 11) ? 2 : 1};
    dispatch(g, PL_Q8ACT, &qp, sizeof qp, (uint32_t)(cols >> 5), (uint32_t)x_rows);
    g->qx_tab[g->qx_n++] = (QxEntry){hs_key, qa, da, cols, x_rows, cols};
    g->qx_used += elems;
    return 1;
}
static void q8act_prep_end(Gpu *g) {
    if (!dp4a_active(g)) return;
    if (!g->qx_n) { g->defer = 0; return; }
    g->qx_keep = 1;
    group(g, 0);
    g->qx_keep = 0;
}
/* Y[t] = W X[t] (rows of W: all, or rows of one expert per slot with idx) */
static void mm(Gpu *g, const GMat *W, Addr x, int xs, Addr y, int ys, int T, Addr idx, int rows_per_expert, int xdiv) {
    if (W->type == WT_EXL3) {
        int k2 = exl3_k2_from_row_bytes((size_t)W->rowb, W->cols);
        int out_rows = (ys > 0 && ys < (int)W->rows) ? ys : (int)W->rows;
        PcExl3 ep = {W->d, W->s, x, y, out_rows, W->cols, T, xs, ys, k2, W->rowb, 0};
        dispatch(g, PL_EXL3, &ep, sizeof ep, (uint32_t)((out_rows + 127) / 128), (uint32_t)T);
        return;
    }
    PcMM p = {W->d, W->s, x, y, idx, W->m, W->type, idx ? rows_per_expert : (int)W->rows, W->cols, T, xs, ys, xdiv, 0};
    int eff_cmin = g->coop_min;
    if (!env_get("COOP_MIN") && (!dp4a_active(g) || W->type == WT_IQ4NL || W->type == WT_KF4 || gguf_k_type(W->type)))
        eff_cmin = 2;
    int gguf_coop = g->has_coop && !idx && T >= eff_cmin && gguf_k_type(W->type) &&
        !(W->cols % 256) && !(env_get("GGUF_COOP") && !strcmp(env_get("GGUF_COOP"), "0")) &&
        (uint64_t)W->rows * W->cols / 256 * (W->type == WT_GG_Q4_K ? 144 : 210) <= UINT32_MAX;
    if (T>1 && !idx && !gguf_coop && g->pipe[PL_KPREFILL] && g->m && g->m->packed_prompt &&
        gguf_k_type(W->type) && !(x&15) && !(xs%4) && !(W->cols%256) &&
        xdiv==1 && (uint64_t)W->rows*W->cols/256*(W->type==WT_GG_Q4_K?144:210)<=UINT32_MAX) {
        g->recorded_decode|=64;
        dispatch(g,PL_KPREFILL,&p,sizeof p,((uint32_t)p.rows+3)/4,((uint32_t)T+7)/8);
        return;
    }
    if (T==1 && !idx && gguf_k_type(W->type) && g->pipe[PL_KDECODE] && !(x&15) && !(W->cols%256)) {
        p.pad=g->kdecode==2;
        g->recorded_decode |= 1;
        int fast=g->pipe[PL_KFAST] && !p.pad && W->type==WT_GG_Q6_K && !(W->cols%512);
        if (fast) g->recorded_decode|=8;
        dispatch(g,fast?PL_KFAST:PL_KDECODE,&p,sizeof p,(uint32_t)(p.rows+7)/8,1);
        return;
    }
    if (g->has_coop && !idx && T >= eff_cmin && (W->type == WT_Q8 || W->type == WT_Q4 || W->type == WT_IQ4NL || W->type == WT_KF4 || gguf_coop)) {
        int cm = g->coop_m ? (int)g->coop_m : 16;
        int cn = g->coop_n ? (int)g->coop_n : 16;
        if (cm == 16 && cn == 16 && g->coop_k == 16 && g->coop_wide > 0 && T >= g->coop_wide && g->pipe[PL_MMCW])
            dispatch(g, PL_MMCW, &p, sizeof p, (uint32_t)((p.rows + MMCW_ROWS - 1) / MMCW_ROWS), (uint32_t)((T + 63) / 64));
        else
            dispatch(g, PL_MMC, &p, sizeof p, (uint32_t)((p.rows + 4 * cm - 1) / (4 * cm)), (uint32_t)((T + cn - 1) / cn));
        return;
    }
    if (vk_lut_should_dispatch(g, W, T, idx)) {
        int eff_t = idx ? 1 : T;
        int slm = (g->vk_lut_gemm && eff_t <= 4 &&
                   (W->type == WT_TQ2 || ((W->type == WT_Q3 || W->type == WT_Q2A) && (W->cols & 255) == 0))) ? 2 : 0;
        int ksplit = (!slm && !idx && p.rows < 64) ? 1 : 0;
        p.pad = ksplit | slm;
        uint32_t gx = ksplit ? (uint32_t)((p.rows + 1) / 2) : (uint32_t)((p.rows + 15) / 16);
        uint32_t gy = idx ? (uint32_t)T : (uint32_t)((T + 7) / 8);
        dispatch(g, PL_LUT_GEMV, &p, sizeof p, gx, gy);
        return;
    }
    if (dp4a_active(g) &&
        (T < g->coop_min || idx || !g->has_coop) &&
        p.cols >= 256 && !(p.rows & 15) && !(p.cols & 31) && dp4a_mat_ok_t(W, T, idx)) {
        int x_rows = (idx && xdiv > 1) ? (T + xdiv - 1) / xdiv : T;
        Addr qx_a = 0, dx_a = 0;
        int hit = x_rows > 0 && qx_find(g, x, p.cols, x_rows, xs, &qx_a, &dx_a);
        int l2_tiny = !hit && T == 1 && !idx && (int64_t)p.rows * (int64_t)p.cols < (1 << 20);
        if (x_rows > 0 && !l2_tiny && (hit ? p.rows >= 128 : p.rows >= 512) && (hit || !g->qx_no_mid)) {
            if (!hit) {
                size_t elems = ((size_t)x_rows * (size_t)p.cols + 31u) & ~(size_t)31u;
                if (elems <= g->qx_cap) {
                    if (g->qx_used + elems > g->qx_cap || g->qx_n >= QX_SLOTS) {
                        if (g->qx_n) barrier(g);
                        g->qx_n = 0; g->qx_used = 0;
                    }
                    qx_a = g->s[S_QX] + (Addr)g->qx_used;
                    dx_a = g->s[S_QXD] + (Addr)((g->qx_used >> 5) * 4u);
                    PcQ8Act qp = {x, qx_a, dx_a, p.cols, x_rows, xs, 0};
                    int was_defer = g->defer;
                    int keep_prev = was_defer && g->qx_n > 0;
                    g->defer = 0;
                    if (keep_prev) g->qx_keep = 1;
                    dispatch(g, PL_Q8ACT, &qp, sizeof qp, (uint32_t)(p.cols >> 5), (uint32_t)x_rows);
                    if (keep_prev) g->qx_keep = 0;
                    g->defer = was_defer;
                    if (was_defer) {
                        g->qx_tab[g->qx_n++] = (QxEntry){x, qx_a, dx_a, p.cols, x_rows, xs};
                        g->qx_used += elems;
                    }
                    hit = 1;
                }
            }
            if (hit) {
                p.x = qx_a;
                p.m = dx_a;
                uint32_t gy = idx ? (uint32_t)T : (uint32_t)((T + 7) / 8);
                dispatch(g, PL_MMDP4A, &p, sizeof p, (uint32_t)(p.rows >> 4), gy);
                return;
            }
        }
    }
    int four = (!idx && (T > 2 || (g->mm_sub32 && ((T >= 2 && p.rows >= 1024) || p.rows >= 3072) && !(p.rows & 15)))) ||
               (idx && g->ex_mm4 && p.rows >= 512 && !(p.rows & 15)), nr = four ? 4 : 2;   /* 4 rows per lane group, so each activation read serves 4 rows */
    if (gguf_k_type(W->type) && !g->mm_sub32) { four = 0; nr = 2; }   /* portable mm4.comp lacks GGUF K-quant decoders; mm.comp handles them */
    p.pad = !idx && p.rows < 512;   /* few rows: split the columns over the workgroup's lane groups (see mm.comp) */
    uint32_t gy = idx ? (uint32_t)T : (uint32_t)((T + 7) / 8);
    dispatch(g, four ? PL_MM4 : PL_MM, &p, sizeof p, (uint32_t)(p.pad ? (p.rows + nr - 1) / nr : (p.rows + 4 * nr - 1) / (4 * nr)), gy);
}
static void norm(Gpu *g, Addr x, int xs, int xg, Addr y, int ys, int yg, Addr w, int wg, int n, int groups, int T, float eps) {
    int one_plus = !(g->m && g->m->direct_gamma);
    PcNorm p = {x, y, w, n, xs, ys, xg, yg, wg, one_plus, 0, eps};
    dispatch(g, PL_NORM, &p, sizeof p, (uint32_t)groups, (uint32_t)T);
}
/* Apply the block output RMSNorm and join it to the residual in one step. */
static void norm_add(Gpu *g, Addr x, int xs, Addr y, int ys, Addr w, int n, int T, float eps, float mul) {
    PcNorm p = {x, y, w, n, xs, ys, 0, 0, 0, (g->m->post_norm || g->m->direct_gamma) ? 5 : 4, 0, eps, mul};
    dispatch(g, PL_NORM, &p, sizeof p, 1u, (uint32_t)T);
}
static void ew(Gpu *g, PcEw p) { dispatch(g, PL_EW, &p, sizeof p, (uint32_t)((p.count + 255) / 256), 1); }
/* y[t][0..n) += bias for T rows of stride `stride` (Llama attention_bias / mlp_bias) */
static void add_bias(Gpu *g, Addr y, int stride, Addr bias, int n, int T) {
    if (!bias) return;
    PcEw e = {0}; e.op = 10; e.a = y; e.b = bias; e.count = T * n; e.n = n; e.as = stride;
    ew(g, e);
}
static int gpu_has_lora_role(const Gpu *g, int layer, int role) {
    if (!g || !g->lora_active || !g->lora_slot || layer < 0 || layer >= MAX_LAYERS || role < 0 || role >= GPU_LORA_ROLES) return 0;
    for (int a = 0; a < g->lora_n; a++) {
        if (fabsf(g->lora_scale[a]) <= 1e-8f) continue;
        if (g->lora_slot[(a * MAX_LAYERS + layer) * GPU_LORA_ROLES + role].A.d) return 1;
    }
    return 0;
}
static void gpu_lora_apply(Gpu *g, int layer, int role, Addr x, int xs, Addr y, int ys, int nout, int T) {
    if (!g || !g->lora_active || !g->lora_slot || layer < 0 || layer >= MAX_LAYERS || role < 0 || role >= GPU_LORA_ROLES) return;
    for (int a = 0; a < g->lora_n; a++) {
        float sc_v = g->lora_scale[a];
        if (fabsf(sc_v) <= 1e-8f) continue;
        const GLoraMod *mod = &g->lora_slot[(a * MAX_LAYERS + layer) * GPU_LORA_ROLES + role];
        if (!mod->A.d || !mod->B.d || mod->rows != nout || mod->cols != xs) continue;
        mm(g, &mod->A, x, xs, g->lora_r, mod->r_pad, T, 0, 0, 1);
        if (fabsf(sc_v - 1.0f) > 1e-7f) {
            PcEw sc = {0}; sc.op = 12; sc.a = g->lora_r; sc.count = T * mod->r_pad;
            sc.n = mod->r_pad; sc.as = mod->r_pad; sc.f = sc_v;
            ew(g, sc);
        }
        mm(g, &mod->B, g->lora_r, mod->r_pad, g->lora_y, nout, T, 0, 0, 1);
        PcEw ad = {0}; ad.op = 1; ad.a = y; ad.b = g->lora_y; ad.count = T * nout;
        ad.n = nout; ad.as = ys; ad.bs = nout; ad.hc = 1;
        ew(g, ad);
    }
}
void gpu_lora_clear(Gpu *g) {
    if (!g) return;
    if (g->dev) {
        buf_free(g, &g->lora_wbuf);
        buf_free(g, &g->lora_sbuf);
    }
    free(g->lora_slot);
    g->lora_slot = NULL;
    g->lora_r = 0; g->lora_y = 0;
    g->lora_n = 0; g->lora_active = 0;
    g->lora_gen++;
    rep_clear(g);
}
void gpu_lora_set_scales(Gpu *g, int n_adapters, const float *scales) {
    if (!g || !scales || n_adapters <= 0) return;
    int n = n_adapters < g->lora_n ? n_adapters : g->lora_n;
    int any = 0;
    for (int a = 0; a < n; a++) g->lora_scale[a] = scales[a];
    for (int a = 0; a < g->lora_n; a++) if (fabsf(g->lora_scale[a]) > 1e-8f) any = 1;
    g->lora_active = any;
    g->lora_gen++;
    rep_clear(g);
}
int gpu_lora_upload(Gpu *g, int n_adapters, const float *scales,
                    const GpuLoraModDesc *const *mods, const int *n_mods) {
    if (!g || !g->dev || !g->m) return -1;
    gpu_lora_clear(g);
    if (n_adapters <= 0 || !scales || !mods || !n_mods) return 0;
    if (n_adapters > 4) n_adapters = 4;

    VkDeviceSize wbytes = 0;
    int max_r = 0, max_out = 0, count = 0;
    for (int a = 0; a < n_adapters; a++) {
        for (int i = 0; i < n_mods[a]; i++) {
            const GpuLoraModDesc *d = &mods[a][i];
            if (d->layer < g->first || d->layer >= g->last || d->role < 0 || d->role >= GPU_LORA_ROLES) continue;
            if (d->r_pad <= 0 || (d->r_pad & 3) || d->cols <= 0 || (d->cols & 3) || d->rows <= 0) continue;
            wbytes += ALIGN((VkDeviceSize)d->r_pad * (VkDeviceSize)d->cols * 4u);
            wbytes += ALIGN((VkDeviceSize)d->rows * (VkDeviceSize)d->r_pad * 4u);
            if (d->r_pad > max_r) max_r = d->r_pad;
            if (d->rows > max_out) max_out = d->rows;
            count++;
        }
    }
    if (count == 0) return 0;

    int Bc = g->m->Bcap > 0 ? g->m->Bcap : 256;
    VkDeviceSize r_sz = VEC((size_t)Bc * (size_t)max_r);
    VkDeviceSize y_sz = VEC((size_t)Bc * (size_t)max_out);
    g->lora_slot = (GLoraMod *)calloc((size_t)4 * MAX_LAYERS * (size_t)GPU_LORA_ROLES, sizeof(GLoraMod));
    if (!g->lora_slot ||
        buf_create(g, GPU_MEM_WEIGHTS, &g->lora_wbuf, wbytes, g->uma) ||
        buf_create(g, GPU_MEM_WORKSPACE, &g->lora_sbuf, r_sz + y_sz, 0)) {
        gpu_lora_clear(g);
        return -1;
    }
    g->lora_r = g->lora_sbuf.addr;
    g->lora_y = g->lora_sbuf.addr + r_sz;

    int made_stage = 0;
    if (!g->uma && !g->stage.buf) {
        VkDeviceSize st_sz = wbytes < STAGE_SIZE ? ALIGN(wbytes) : STAGE_SIZE;
        if (st_sz < 65536) st_sz = 65536;
        if (buf_create(g, GPU_MEM_STAGING, &g->stage, st_sz, 1)) {
            gpu_lora_clear(g);
            return -1;
        }
        made_stage = 1;
    }

    VkDeviceSize off = 0;
    for (int a = 0; a < n_adapters; a++) {
        g->lora_scale[a] = scales[a];
        for (int i = 0; i < n_mods[a]; i++) {
            const GpuLoraModDesc *d = &mods[a][i];
            if (d->layer < g->first || d->layer >= g->last || d->role < 0 || d->role >= GPU_LORA_ROLES) continue;
            if (d->r_pad <= 0 || (d->r_pad & 3) || d->cols <= 0 || (d->cols & 3) || d->rows <= 0) continue;
            size_t abytes = (size_t)d->r_pad * (size_t)d->cols * 4u;
            size_t bbytes = (size_t)d->rows * (size_t)d->r_pad * 4u;
            if (upload(g, &g->lora_wbuf, off, d->A, abytes)) {
                if (made_stage && g->stage.buf) buf_free(g, &g->stage);
                g->ncopies = 0; g->stage_used = 0;
                gpu_lora_clear(g);
                return -1;
            }
            Addr a_addr = g->lora_wbuf.addr + off;
            off += ALIGN(abytes);
            if (upload(g, &g->lora_wbuf, off, d->B, bbytes)) {
                if (made_stage && g->stage.buf) buf_free(g, &g->stage);
                g->ncopies = 0; g->stage_used = 0;
                gpu_lora_clear(g);
                return -1;
            }
            Addr b_addr = g->lora_wbuf.addr + off;
            off += ALIGN(bbytes);
            GLoraMod *slot = &g->lora_slot[(a * MAX_LAYERS + d->layer) * GPU_LORA_ROLES + d->role];
            slot->A = (GMat){ a_addr, 0, 0, WT_F32, d->cols, 0, d->r_pad };
            slot->B = (GMat){ b_addr, 0, 0, WT_F32, d->r_pad, 0, d->rows };
            slot->r_pad = d->r_pad; slot->rows = d->rows; slot->cols = d->cols;
        }
    }
    if (stage_flush(g)) {
        if (made_stage && g->stage.buf) buf_free(g, &g->stage);
        g->ncopies = 0; g->stage_used = 0;
        gpu_lora_clear(g);
        return -1;
    }
    if (made_stage && g->stage.buf) buf_free(g, &g->stage);
    g->lora_n = n_adapters;
    int any = 0;
    for (int a = 0; a < n_adapters; a++) if (fabsf(g->lora_scale[a]) > 1e-8f) any = 1;
    g->lora_active = any;
    g->lora_gen++;
    rep_clear(g);
    return 0;
}
void gpu_cvec_clear(Gpu *g) {
    if (!g) return;
    if (g->dev) buf_free(g, &g->cvec_dyn);
    for (int l = 0; l < MAX_LAYERS; l++) g->L[l].cvec = 0;
    rep_clear(g);
}
int gpu_cvec_upload(Gpu *g, int nl, int d, const float *const *layer_cvecs, const int *layer_ks) {
    if (!g || !g->dev || !g->m) return -1;
    gpu_cvec_clear(g);
    if (nl <= 0 || d <= 0 || !layer_cvecs || !layer_ks) return 0;
    if (nl > MAX_LAYERS) nl = MAX_LAYERS;
    VkDeviceSize total = 0;
    for (int l = g->first; l < g->last && l < nl; l++) {
        if (layer_cvecs[l] && layer_ks[l] > 0)
            total += ALIGN((VkDeviceSize)layer_ks[l] * (VkDeviceSize)d * 4u);
    }
    if (total == 0) return 0;
    if (buf_create(g, GPU_MEM_WEIGHTS, &g->cvec_dyn, total, g->uma)) {
        gpu_cvec_clear(g);
        return -1;
    }
    int made_stage = 0;
    if (!g->uma && !g->stage.buf) {
        VkDeviceSize st_sz = total < STAGE_SIZE ? ALIGN(total) : STAGE_SIZE;
        if (st_sz < 65536) st_sz = 65536;
        if (buf_create(g, GPU_MEM_STAGING, &g->stage, st_sz, 1)) {
            gpu_cvec_clear(g);
            return -1;
        }
        made_stage = 1;
    }
    VkDeviceSize off = 0;
    for (int l = g->first; l < g->last && l < nl; l++) {
        if (!layer_cvecs[l] || layer_ks[l] <= 0) continue;
        size_t nb = (size_t)layer_ks[l] * (size_t)d * 4u;
        if (upload(g, &g->cvec_dyn, off, layer_cvecs[l], nb)) {
            if (made_stage && g->stage.buf) buf_free(g, &g->stage);
            g->ncopies = 0; g->stage_used = 0;
            gpu_cvec_clear(g);
            return -1;
        }
        g->L[l].cvec = g->cvec_dyn.addr + off;
        off += ALIGN(nb);
    }
    if (stage_flush(g)) {
        if (made_stage && g->stage.buf) buf_free(g, &g->stage);
        g->ncopies = 0; g->stage_used = 0;
        gpu_cvec_clear(g);
        return -1;
    }
    if (made_stage && g->stage.buf) buf_free(g, &g->stage);
    rep_clear(g);
    return 0;
}
static void debug_latency(Gpu *g) {   /* fixed cost of one GPU round trip, and of a dispatch chain (VKLLM_GPU_DEBUG=1) */
    for (int l = 0; l < 4 && g->m; l++) {   /* which tensors of a layer take the bytes */
        const Layer *L = &g->m->layers[g->m->c[C_LAYERS] - 1 - l];
        MatRef mr[40]; VecRef vr[32]; int nv; GLayer tmp;
        int nm = layer_refs(g->m, L, &tmp, mr, vr, &nv, 0);
        fprintf(stderr, "gpu debug: layer %d (%s):", g->m->c[C_LAYERS] - 1 - l,
                L->full ? "attention" : g->m->short_conv ? "short convolution" : "DeltaNet");
        for (int i = 0; i < nm; i++) if (mr[i].m->data) fprintf(stderr, " [t%d %lldx%d %.1fMB]", mr[i].m->type, (long long)mr[i].m->rows, mr[i].m->cols, mat_bytes(mr[i].m) / 1e6);
        fprintf(stderr, "\n");
    }
    if (g->m && !g->m->short_conv) {   /* cold-weights speed: cycle through the qkv projections of all DeltaNet layers (30 x 17.8 MB, far more than the L2 cache) */
        for (int T = 1; T <= 8; T *= 2) {
            GMat *ws[64]; int nw = 0;
            for (int l = g->first; l < g->last && nw < 64; l++) if (g->L[l].on && !g->m->layers[l].full) ws[nw++] = &g->L[l].qkv;
            int D = g->m->c[C_HIDDEN];
            double t = now_sec(), bytes = 0;
            if (cmd_begin(g)) return;
            for (int k = 0; k < 120; k++) { const GMat *W = ws[k % nw]; mm(g, W, g->s[S_X], D, g->s[S_QKV], (int)W->rows, T, 0, 0, 1); bytes += (double)W->rows * W->cols * 1.03; }
            if (cmd_submit_wait(g)) return;
            double dt = now_sec() - t;
            fprintf(stderr, "gpu debug: cold q8 matrix-vector, T=%d: %.1f GB/s\n", T, bytes / dt / 1e9);
        }
    }
    if (g->m && !g->m->short_conv) {   /* matrix-vector speed of a big DeltaNet projection (q8 8192 x 2048) and a q8 4096 x 2048 one */
        int NL = g->m->c[C_LAYERS], D = g->m->c[C_HIDDEN];
        for (int which = 0; which < 3; which++) {
            GLayer *G = &g->L[NL - 2];
            const GMat *W = which == 0 ? &G->qkv : which == 1 ? &G->z : &G->ahc.up;
            for (int T = 1; T <= 8; T *= 4) {
                double t = now_sec();
                if (cmd_begin(g)) return;
                group(g, 1);
                for (int k = 0; k < 50; k++) mm(g, W, g->s[S_X], which == 2 ? (int)W->cols : D, g->s[S_QKV], (int)W->rows, T, 0, 0, 1);
                group(g, 0);
                if (cmd_submit_wait(g)) return;
                double dt = (now_sec() - t) / 50;
                double bytes = (double)W->rows * W->cols * (W->type == 1 ? 1.03 : W->type == 2 ? 0.53 : 4);
                fprintf(stderr, "gpu debug: mm type %d %lldx%d T=%d: %.1f us, %.0f GB/s\n", W->type, (long long)W->rows, W->cols, T, dt * 1e6, bytes / dt / 1e9);
            }
        }
    }
    {
        double t = now_sec();
        for (int i = 0; i < 200; i++) { if (cmd_begin(g)) return; if (cmd_submit_wait(g)) return; }
        fprintf(stderr, "gpu debug: empty submit+wait %.1f us\n", (now_sec() - t) / 200 * 1e6);
        t = now_sec();
        for (int i = 0; i < 20; i++) {
            if (cmd_begin(g)) return;
            PcEw e = {0}; e.op = 3; e.a = g->s[S_X]; e.count = 256; e.n = 256; e.f = 1.0f;
            for (int k = 0; k < 100; k++) ew(g, e);
            if (cmd_submit_wait(g)) return;
        }
        fprintf(stderr, "gpu debug: 100 tiny dispatches + barriers in one submit: %.1f us (%.1f us each)\n", (now_sec() - t) / 20 * 1e6, (now_sec() - t) / 2000 * 1e6);
    }
}

static void stage_copy(Gpu *g,const char *name,Addr src,int rows,int width);
static void mix_in_rest(Gpu *g, GpuGraph *m, const GHc *hc, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W, R = m->c[C_HC_RANK];
    Addr *s = g->s;
    group(g, 1);
    mm(g, &hc->down, s[S_NRM], W, s[S_MID], R, T, 0, 0, 1);
    mm(g, &hc->inj, s[S_NRM], W, s[S_INJR], HC, T, 0, 0, 1);
    group(g, 0);
    int tap=m->moe_hc && !m->slot0 && hc==&g->L[0].ahc;
    if (tap) {
        stage_copy(g,"hc_norm",s[S_NRM],T,W);
        stage_copy(g,"hc_down",s[S_MID],T,R);
        stage_copy(g,"hc_injraw",s[S_INJR],T,HC);
    }
    if (g->hc_fuse) {
        PcEw e = {0}; e.op = 15; e.a = s[S_MID]; e.b = s[S_INJR]; e.c = s[S_INJ];
        e.count = T * (R + HC); e.n = R + HC; e.as = T * R; e.f = 1.0f / HC; ew(g, e);
    } else {
        group(g, 1);
        PcEw e = {0}; e.op = 3; e.a = s[S_MID]; e.count = T * R; e.n = R; e.f = 1.0f / HC; ew(g, e);
        PcEw j = {0}; j.op = 4; j.a = s[S_INJ]; j.b = s[S_INJR]; j.count = T * HC; j.n = HC; j.f = 1.0f / HC; ew(g, j);
        group(g, 0);
    }
    mm(g, &hc->up, s[S_MID], R, s[S_UPB], W, T, 0, 0, 1);
    if (tap) {
        stage_copy(g,"hc_mid",s[S_MID],T,R);
        stage_copy(g,"hc_up",s[S_UPB],T,W);
    }
    PcEw x = {0}; x.op = 2; x.a = s[S_X]; x.b = s[S_UPB]; x.c = s[S_NRM]; x.count = T * D; x.n = D; x.as = D; x.bs = W; x.hc = HC;
    ew(g, x);
}
static void mix_in(Gpu *g, GpuGraph *m, const GHc *hc, Addr plain_norm, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    Addr *s = g->s;
    if (HC == 1) { norm(g, s[S_H], D, 0, s[S_X], D, 0, plain_norm, 0, D, 1, T, m->eps); return; }
    norm(g, s[S_H], W, D, s[S_NRM], W, D, hc->norm, D, D, HC, T, m->eps);
    mix_in_rest(g, m, hc, T);
}
static void mix_out_norm_hc(Gpu *g, GpuGraph *m, const GHc *hc, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn, W = m->W;
    PcNorm p = {g->s[S_H], g->s[S_NRM], hc->norm, D, W, W, D, D, D, 6, HC, m->eps, 0.0f, g->s[S_Y], g->s[S_INJ]};
    dispatch(g, PL_NORM, &p, sizeof p, (uint32_t)HC, (uint32_t)T);
}
static void mix_out_in_hc(Gpu *g, GpuGraph *m, const GHc *hc, int T) {
    mix_out_norm_hc(g, m, hc, T);
    mix_in_rest(g, m, hc, T);
}
static void mix_out_in_plain(Gpu *g, GpuGraph *m, Addr plain_norm, int T) {
    int D = m->c[C_HIDDEN];
    PcNorm p = {g->s[S_H], g->s[S_X], plain_norm, D, D, D, 0, 0, 0,
                m->direct_gamma ? 7 : 6, 1, m->eps, 0.0f, g->s[S_Y], 0};
    dispatch(g, PL_NORM, &p, sizeof p, 1u, (uint32_t)T);
}
static void mix_out(Gpu *g, GpuGraph *m, int T) {
    int D = m->c[C_HIDDEN], HC = m->HCn;
    PcEw e = {0}; e.op = 1; e.a = g->s[S_H]; e.b = g->s[S_Y]; e.c = HC > 1 ? g->s[S_INJ] : 0;
    e.count = T * D; e.n = D; e.as = m->W; e.bs = D; e.hc = HC;
    ew(g, e);
}
/* Reuse only the unused tail of the host residual exchange region. Keep
   the complete raw router rows after H and the sampled stages after that. */
static void copy_out(Gpu *g, Addr src, size_t io_off, size_t bytes);
static void stage_copy(Gpu *g,const char *name,Addr src,int rows,int width) {
    int i=g->stage_count;
    if (i<0) return;
    size_t n=(size_t)(rows<MOE_STAGE_ROWS ? rows : MOE_STAGE_ROWS)*width*sizeof(float);
    if ((size_t)i>=sizeof g->trace_taps/sizeof g->trace_taps[0] || width<1 || width>MOE_STAGE_WIDTH || g->stage_end>g->io_pli_off ||
        n>g->io_pli_off-g->stage_end) { g->stage_count=-1; return; }
    g->trace_taps[i].name=name; g->trace_taps[i].width=width; g->trace_taps[i].off=g->stage_end;
    barrier(g);
    copy_out(g,src,g->stage_end,n);
    barrier(g);  /* source can immediately be overwritten, e.g. convolution */
    g->stage_end+=n; g->stage_count++;
}
static void deltanet(Gpu *g, GpuGraph *m, GLayer *G, int T) {
    int D = m->c[C_HIDDEN], nk = m->c[C_LIN_NK], nv = m->c[C_LIN_NV], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV];
    int CD = 2 * nk * dk + nv * dv, VD = nv * dv;
    Addr *s = g->s;
    group(g, 1);
    mm(g, &G->qkv, s[S_X], D, s[S_QKV], CD, T, 0, 0, 1);
    mm(g, &G->z, s[S_X], D, s[S_Z], VD, T, 0, 0, 1);
    mm(g, &G->b, s[S_X], D, s[S_BA], 2 * nv, T, 0, 0, 1);
    mm(g, &G->a, s[S_X], D, s[S_BA] + 4 * (Addr)nv, 2 * nv, T, 0, 0, 1);
    group(g, 0);
    gpu_lora_apply(g, (int)(G - g->L), 10, s[S_X], D, s[S_QKV], CD, CD, T);
    gpu_lora_apply(g, (int)(G - g->L), 12, s[S_X], D, s[S_Z], VD, VD, T);
    int tap=m->moe_stages && !m->slot0 && G==g->L;
    if (tap) {
        stage_copy(g,"qkv",s[S_QKV],T,CD);
        stage_copy(g,"z",s[S_Z],T,VD);
        stage_copy(g,"ba",s[S_BA],T,2*nv);
    }
    PcConv c = {s[S_QKV], G->ring, G->conv_w, CD, m->c[C_CONV_K], conv_slots_g(m), T, m->slot0, g->dyn, 0, 0};
    dispatch(g, PL_CONV, &c, sizeof c, (uint32_t)((CD + 255) / 256), 1);
    if (tap) stage_copy(g,"conv",s[S_QKV],T,CD);
    PcDelta d = {s[S_QKV], s[S_BA], s[S_Z], s[S_CORE], G->S, G->snap, G->A_log, G->dt_bias, G->gnorm,
                 nk, nv, dk, dv, T, m->snap_n, m->c[C_OUT_GATE_SIGMOID], m->eps};
    /* VKLLM_DELTA_REG: from this many tokens on, the register-state kernel (delta_reg.comp: the same arithmetic, but NVIDIA's compiler rounds its unrolled loops slightly differently from delta.comp's rolled ones, so long outputs can differ in near-ties; needs dk = dv = 128); 0 or less = never */
    static int reg_min = -1000;
    if (reg_min == -1000) { const char *e = env_get("DELTA_REG"); reg_min = e ? atoi(e) : 1; }
    int reg = reg_min > 0 && T >= reg_min && dk == 128 && dv == 128;
    if (delta_wy_enabled() && g->delta_wy && T >= 64 && dk == 128 && dv == 128 && m->snap_n == 0) {
        if (g->bound != -2) { vkCmdBindPipeline(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->delta_wy); g->bound = -2; }
        vkCmdPushConstants(g->cmd, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof d, &d);
        vkCmdDispatch(g->cmd, (uint32_t)nv, 1, 1);
        if (!g->defer) barrier(g);
    } else dispatch(g, reg ? PL_DELTAR : PL_DELTA, &d, sizeof d, (uint32_t)nv, 1);
    if (tap) stage_copy(g,"core",s[S_CORE],T,VD);
    {
        int dl = (int)(G - g->L);
        const Layer *DL = (dl >= 0 && dl < m->c[C_LAYERS]) ? &m->layers[dl] : NULL;
        if (DL && (DL->had_mask & HAD_BIT_ATTN_OUT) && DL->had_block && (VD % (int)DL->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_CORE]; he.b = s[S_CORE]; he.count = T * VD; he.n = he.as = he.bs = VD;
            he.k = (int)DL->had_block; he.hc = (int)had_role_seed(DL->had_seed, dl, HAD_BIT_ATTN_OUT);
            he.f = had_scale_for_block((int)DL->had_block);
            ew(g, he);
        }
    }
    mm(g, &G->out, s[S_CORE], VD, s[S_Y], D, T, 0, 0, 1);
    gpu_lora_apply(g, (int)(G - g->L), 11, s[S_CORE], VD, s[S_Y], D, D, T);
}
static void shortconv(Gpu *g, GpuGraph *m, const GLayer *G, int T) {
    int D = m->c[C_HIDDEN];
    int lid = (int)(G - g->L);
    const Addr *s = g->s;
    mm(g, &G->short_in, s[S_X], D, s[S_QKV], 3 * D, T, 0, 0, 1);
    gpu_lora_apply(g, lid, 10, s[S_X], D, s[S_QKV], 3 * D, 3 * D, T);
    PcConv c = {s[S_QKV], G->ring, G->short_conv, D, m->c[C_CONV_K], conv_slots_g(m), T, m->slot0, g->dyn, s[S_CORE], 0};
    uint32_t groups = (uint32_t)((D + 255) / 256);
    dispatch(g, PL_CONV, &c, sizeof c, groups, (uint32_t)T);
    if (T > 1) {
        /* During parallel prefill earlier rows can still be reading the old
           ring. Retain only the rows that survive after all reads complete. */
        uint32_t retained = (uint32_t)(T < c.NS ? T : c.NS);
        c.retain_only = 1;
        dispatch(g, PL_CONV, &c, sizeof c, groups, retained);
    }
    mm(g, &G->short_out, s[S_CORE], D, s[S_Y], D, T, 0, 0, 1);
    gpu_lora_apply(g, lid, 11, s[S_CORE], D, s[S_Y], D, D, T);
}
/* Few rows over a long context: one workgroup per head is far too little work to fill the GPU, so attention is split over
   the positions (from 512 on). Returns the number of parts; a replayed step is recorded again when this changes. */
static int fast_gqa(const Gpu *g,const GpuGraph *m,const Layer *L,int T) {
    if (T!=1 || !m->grouped_decode || !g->pipe[PL_GQAFAST] || !g->pipe[PL_GQADEC] ||
        L->has_idx || m->qgate || m->kvt!=0 || L->nkv<=0) return 0;
    if (m->wide_decode && L->hd==128 && m->c[C_HEADS]==4*L->nkv && L->kv_row==256)
        return 1;
    return !L->window && L->hd==64 && m->c[C_HEADS]==2*L->nkv && L->kv_row==128;
}
static int att_split(const Gpu *g,const GpuGraph *m, const Layer *L, int T, int *chunk) {
    int npos = m->slot0 + T, nsplit = 1;
    int l = (int)(L - m->layers);
    const GLayer *G = (l >= 0 && l < MAX_LAYERS) ? &g->L[l] : NULL;
    if (G && G->vkv_on && G->vkv_hot_start > 64) {
        int vt = 64 + G->vkv_ret_n + (npos - G->vkv_hot_start);
        npos = vt > 0 ? vt : 1;
    }
    if (fast_gqa(g,m,L,T)) {
        /* Stable grids over a range of positions keep recorded commands
           reusable. Extra groups write empty online-softmax partials. */
        if (L->window && npos>L->window) npos=L->window;
        *chunk=32;
        while (npos>ATT_SPLIT_MAX * *chunk) *chunk*=2;
        int parts=4;
        while (npos>parts * *chunk) parts*=2;
        return parts;
    }
    *chunk = 256;
    if (L->window && npos > L->window + T) npos = L->window + T;   /* only that many positions are looked at */
    if (T <= ATT_SPLIT_T && npos > 2 * *chunk) {
        nsplit = (npos + *chunk - 1) / *chunk;
        if (nsplit > ATT_SPLIT_MAX) { *chunk = (((npos + ATT_SPLIT_MAX - 1) / ATT_SPLIT_MAX) + 63) / 64 * 64; nsplit = (npos + *chunk - 1) / *chunk; }
    }
    return nsplit;
}
static GMat gmat_slice(const GMat *W, int64_t row0, int64_t nrows) {
    GMat out = *W;
    out.rows = nrows;
    if (!W->d || row0 == 0) return out;
    int bt = weight_rp_base(W->type);
    if (bt == WT_F32) out.d += (Addr)row0 * (Addr)W->cols * 4;
    else if (bt == WT_F16) out.d += (Addr)row0 * (Addr)W->cols * 2;
    else if (bt == WT_Q8A64) { out.d += (Addr)row0 * (Addr)W->cols; out.s += (Addr)row0 * (Addr)(W->cols / Q8A64_BLOCK) * 2; }
    else {
        RowSz z = row_sz(bt, W->cols);
        out.d += (Addr)row0 * z.d;
        if (out.s) out.s += (Addr)row0 * z.s;
        if (out.m) out.m += (Addr)row0 * z.m;
    }
    return out;
}
static void mla_attention_gpu(Gpu *g, GpuGraph *m, const Layer *L, GLayer *G, int T) {
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS];
    int qr = m->mla_q_rank, kvr = m->mla_kv_rank, dn = m->mla_nope, dr = m->mla_rope, vd = m->mla_v_dim;
    int lat = kvr + dr;
    Addr *s = g->s;
    (void)L;
    if (G->mla_qa.rows > 0 && qr > 0) {
        mm(g, &G->mla_qa, s[S_X], D, s[S_MLAQA], qr, T, 0, 0, 1);
        norm(g, s[S_MLAQA], qr, 0, s[S_MLAQA], qr, 0, G->mla_qa_norm, 0, qr, 1, T, m->eps);
        mm(g, &G->mla_qb, s[S_MLAQA], qr, s[S_MLAQ], nh * (dn + dr), T, 0, 0, 1);
    } else {
        mm(g, &G->q, s[S_X], D, s[S_MLAQ], nh * (dn + dr), T, 0, 0, 1);
    }
    mm(g, &G->mla_kva, s[S_X], D, s[S_MLAKVA], lat, T, 0, 0, 1);
    PcMla pk = {s[S_MLAKVA], G->mla_kva_norm, G->kc, 0, 0, s[S_RP], s[S_INVF],
                T, nh, kvr, dn, dr, vd, m->slot0, 0, m->direct_gamma, m->eps, m->mla_scale};
    dispatch(g, PL_MLA, &pk, sizeof pk, 1u, (uint32_t)T);
    PcMla pq = {s[S_MLAQ], s[S_MLAQN], s[S_MLAQPE], 0, 0, s[S_RP], s[S_INVF],
                T, nh, kvr, dn, dr, vd, m->slot0, 1, m->direct_gamma, m->eps, m->mla_scale};
    dispatch(g, PL_MLA, &pq, sizeof pq, (uint32_t)nh, (uint32_t)T);
    for (int h = 0; h < nh; h++) {
        GMat kb_h = gmat_slice(&G->mla_kb, (int64_t)h * kvr, kvr);
        mm(g, &kb_h, s[S_MLAQN] + 4 * (Addr)h * T * dn, dn, s[S_MLAQABS] + 4 * (Addr)h * T * kvr, kvr, T, 0, 0, 1);
    }
    PcMla pa = {s[S_MLAQABS], s[S_MLAQPE], G->kc, s[S_MLAOLAT], 0, s[S_RP], s[S_INVF],
                T, nh, kvr, dn, dr, vd, m->slot0, 2, m->direct_gamma, m->eps, m->mla_scale};
    dispatch(g, PL_MLA, &pa, sizeof pa, (uint32_t)nh, (uint32_t)T);
    for (int h = 0; h < nh; h++) {
        GMat vb_h = gmat_slice(&G->mla_vb, (int64_t)h * vd, vd);
        mm(g, &vb_h, s[S_MLAOLAT] + 4 * (Addr)h * T * kvr, kvr, s[S_MLAVOUT] + 4 * (Addr)h * T * vd, vd, T, 0, 0, 1);
    }
    PcMla po = {s[S_MLAVOUT], s[S_AO], 0, 0, 0, s[S_RP], s[S_INVF],
                T, nh, kvr, dn, dr, vd, m->slot0, 3, m->direct_gamma, m->eps, m->mla_scale};
    dispatch(g, PL_MLA, &po, sizeof po, (uint32_t)nh, (uint32_t)T);
    mm(g, &G->o, s[S_AO], nh * vd, s[S_Y], D, T, 0, 0, 1);
}
static void attention(Gpu *g, GpuGraph *m, const Layer *L, GLayer *G, int T, int verify) {
    if (m->mla) { mla_attention_gpu(g, m, L, G, T); return; }
    int D = m->c[C_HIDDEN], nh = m->c[C_HEADS], nkv = L->nkv, hd = L->hd;
    int ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM], ratio = m->c[C_IDX_RATIO], IW = (ih + 1) * id, maxg = maxg_of(m);
    int rot = L->rot, sh = m->c[C_MROPE_H], sw = m->c[C_MROPE_W];
    int own = L->kv_src < 0, kvrow = L->kv_row;   /* Gemma 4: a layer that shares a cache has only q and o */
    int qm = 1 + m->qgate;   /* q_proj rows per head: hd (Llama) or 2*hd (with the output gate) */
    Addr *s = g->s, invf = L->inv ? s[S_INVFG] : s[S_INVF];
    if ((L->had_mask & HAD_BIT_ATTN_IN) && L->had_block && (D % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_ATTN_IN);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    group(g, 1);
    mm(g, &G->q, s[S_X], D, s[S_QP], nh * hd * qm, T, 0, 0, 1);
    if (G->attn_gate.rows) mm(g, &G->attn_gate, s[S_X], D, s[S_Z], (int)G->attn_gate.rows, T, 0, 0, 1);
    if (own) mm(g, &G->k, s[S_X], D, s[S_KP], nkv * hd, T, 0, 0, 1);
    if (own && G->v.rows) mm(g, &G->v, s[S_X], D, s[S_VP], nkv * hd, T, 0, 0, 1);
    if (L->has_idx) mm(g, &G->idx_qk, s[S_X], D, s[S_IDX], IW, T, 0, 0, 1);
    group(g, 0);
    if (g->lora_active) {
        int lid = (int)(G - g->L);
        gpu_lora_apply(g, lid, 0, s[S_X], D, s[S_QP], nh * hd * qm, nh * hd * qm, T);
        if (own) gpu_lora_apply(g, lid, 1, s[S_X], D, s[S_KP], nkv * hd, nkv * hd, T);
        if (own && G->v.rows) gpu_lora_apply(g, lid, 2, s[S_X], D, s[S_VP], nkv * hd, nkv * hd, T);
    }
    int tap=m->moe_stages && !m->slot0 && G==g->L;
    if (tap) {
        stage_copy(g,"q",s[S_QP],T,nh*hd*qm);
        if (own) stage_copy(g,"k",s[S_KP],T,nkv*hd);
        if (own && G->v.rows) stage_copy(g,"v",s[S_VP],T,nkv*hd);
    }
    if (G->q_b || G->k_b || G->v_b) {
        group(g, 1);
        add_bias(g, s[S_QP], nh * hd * qm, G->q_b, nh * hd * qm, T);
        if (own) { add_bias(g, s[S_KP], nkv * hd, G->k_b, nkv * hd, T); add_bias(g, s[S_VP], nkv * hd, G->v_b, nkv * hd, T); }
        group(g, 0);
    }
    if (m->vres && own && G->v.rows && (L->idx == 0 || L->has_vres)) {
        PcEw e = {0};
        e.op = L->idx == 0 ? 6 : 16;
        e.a = L->idx == 0 ? s[S_V0] : s[S_VP];
        e.b = L->idx == 0 ? s[S_VP] : s[S_V0];
        e.count = T * nkv * hd;
        e.n = e.as = e.bs = nkv * hd;
        e.f = L->vres_lam;
        ew(g, e);
    }
    group(g, 1);   /* q and k/v preparation read different inputs and write different outputs */
    int qk_slot0 = m->batch_decode ? -2 : m->slot0;
    PcQk q = {s[S_QP], s[S_QH], G->q_norm, s[S_RP], invf, 0, 0, hd, nh * hd * qm, hd * qm, nh * hd, hd, rot, sh, sw,
              qk_slot0, 0, 0, m->eps};
    q.dyn = g->dyn;
    q.direct_gamma = m->direct_gamma;
    dispatch(g, PL_QKPREP, &q, sizeof q, (uint32_t)nh, (uint32_t)T);
    if (own) {
        int qk_ring = m->kvt == KV_BIPHASIC ? m->kv_frontier : (m->batch_decode ? 0 : (G->vkv_on ? g->vkv_hot_cap : (L->kv_ring > 0 ? -L->kv_ring : 0)));
        int qk_ys = m->kvt == KV_BIPHASIC ? g->kv_cap : (G->vkv_on ? g->vkv_hot_base : 0);
        PcQk k = {s[S_KP], G->kc, G->k_norm, s[S_RP], invf, G->v.rows ? s[S_VP] : s[S_KP], G->vc, hd, nkv * hd, hd,
                  qk_ys, nkv * hd, rot, sh, sw,
                  qk_slot0, 1, qk_ring, m->eps, m->kvt, kvrow, L->vnorm, m->direct_gamma, g->dyn};   /* K and V go into the cache as f16 / q8 / q4 / biphasic rows */
        dispatch(g, PL_QKPREP, &k, sizeof k, (uint32_t)nkv, (uint32_t)T);
    }
    group(g, 0);
    if (G->vkv_on && !g->dyn && g->io_vkv_q_stride) {
        copy_out(g, s[S_QH] + (Addr)(T - 1) * (Addr)nh * (Addr)hd * 4,
                 g->io_vkv_q_off + (size_t)G->vkv_idx * g->io_vkv_q_stride,
                 sizeof(float) * (size_t)nh * (size_t)hd);
    }
    int sparse = 0;
    if (L->has_idx) {
        PcQk iq = {s[S_IDX], s[S_IQ], G->idx_qn, s[S_RP], s[S_INVF], 0, 0, id, IW, id, ih * id, id, rot, sh, sw,
                   m->slot0, 0, 0, m->eps};
        iq.dyn = g->dyn;
        dispatch(g, PL_QKPREP, &iq, sizeof iq, (uint32_t)ih, (uint32_t)T);
        PcQk raw = {s[S_IDX] + 4 * (Addr)ih * id, G->iraw, 0, s[S_RP], s[S_INVF], 0, 0, id, IW, 0, 0, 0, rot, sh, sw,
                    m->slot0, 2, idx_slots_g(m), m->eps};
        raw.dyn = g->dyn;
        dispatch(g, PL_QKPREP, &raw, sizeof raw, 1, (uint32_t)T);
        PcIdx x = {G->iraw, G->icomp, G->idx_kn, s[S_RP], s[S_INVF], s[S_IQ], s[S_ISC], s[S_IFL], id, ih, ratio,
                   idx_slots_g(m), m->slot0, maxg, m->c[C_IDX_BUDGET] / ratio, rot, sh, sw, 0, T, m->eps, g->dyn};
        dispatch(g, PL_IDX, &x, sizeof x, (uint32_t)T, 1);
        int cg_max = (m->slot0 + T) / ratio;
        if (cg_max > x.gb) {   /* the sparse selection is needed for some row */
            x.mode = 1; dispatch(g, PL_IDX, &x, sizeof x, (uint32_t)((cg_max + 63) / 64), (uint32_t)T);
            x.mode = 2; dispatch(g, PL_IDX, &x, sizeof x, (uint32_t)((cg_max + 63) / 64), (uint32_t)T);
            sparse = 1;
            if (G->vkv_on && !g->dyn && g->io_vkv_fl_stride) {
                copy_out(g, s[S_IFL] + (Addr)(T - 1) * (Addr)maxg * 4,
                         g->io_vkv_fl_off + (size_t)G->vkv_idx * g->io_vkv_fl_stride,
                         sizeof(int32_t) * (size_t)maxg);
            }
        }
    }
    PcAttn a = {s[S_QH], G->kc, G->vc, s[S_QP], s[S_AO], s[S_IFL], s[S_ATP], nh, nkv, hd, m->slot0, sparse, ratio > 0 ? ratio : 1,
                ratio > 0 ? m->c[C_IDX_BUDGET] / ratio : 0, maxg, m->kvt, kvrow, m->qgate, L->scale > 0 ? L->scale * sqrtf((float)hd) : m->attn_mul, 1, 0, 0, L->window, g->dyn};
    int swa_ring = (!G->vkv_on && !sparse && !m->batch_decode && m->kv_base_lo == 0) ? L->kv_ring : 0;
    if (m->batch_decode) {
        a.sparse = 5;
        a.fl = s[S_RP];
    } else if (G->vkv_on) {
        a.sparse = 2;
        a.ratio = G->vkv_ret_n;
        a.gb = G->vkv_hot_start;
        a.maxg = (g->vkv_hot_base << 16) | g->vkv_hot_cap;
    } else if (m->kv_base_lo > 0) {
        a.sparse = 4;
        a.gb = m->kv_base_lo;
    } else if (swa_ring > 0) {
        a.sparse = 3;
        a.maxg = swa_ring;
    }
    if (m->kvt == KV_BIPHASIC) {
        a.sparse = 0;
        a.ratio = m->kv_frontier;
        a.gb = g->kv_cap;
    }
    int chunk = 0, nsplit = m->batch_decode ? 1 : att_split(g, m, L, T, &chunk);
    /* VKLLM_ATTN_TILE: from this many rows on (prompt chunks), attn_tile.comp: up to 8 rows (query heads of one kv head x
       consecutive tokens) per workgroup share each key / value tile in shared memory, with attn.comp's per-row arithmetic
       and order; 0 or less = never */
    static int tile_min = -1000;
    if (tile_min == -1000) { const char *e = env_get("ATTN_TILE"); tile_min = e ? atoi(e) : ATT_SPLIT_T + 1; }
    int grp = nkv > 0 && nh % nkv == 0 ? nh / nkv : 0, nrmax = hd > 0 ? 2048 / hd : 0, hpw = 0;   /* 2048: QMAX of attn_tile.comp */
    if (nrmax > 8) nrmax = 8;   /* NR */
    for (int d = nrmax; d >= 1 && grp; d--) if (grp % d == 0) { hpw = d; break; }
    /* VKLLM_ATTN_COOP: from this many rows on, attn_coop.comp (tensor cores, 16 rows per workgroup, fp16 Q / K / V / P: not
       bit-identical to attn_tile.comp); 0 or less = never. Not with Qwen4's sparse selection, not for the split modes.
       Default 9 (every prompt chunk): on an RTX 4060 it was faster than attn_tile.comp at every chunk size tried (12-128). */
    static int coop_amin = -1000;
    if (coop_amin == -1000) { const char *e = env_get("ATTN_COOP"); coop_amin = e ? atoi(e) : ATT_SPLIT_T + 1; }
    /* VKLLM_ATTN_VERIFY_DECODE: a speculative verify (the known next word plus up to 16 drafts)
       whose rows exceed ATT_SPLIT_T gets the tile / tensor-core prompt kernels above (both start
       at ATT_SPLIT_T + 1 rows); 1 forces such verifies to the per-row attn.comp kernel, one
       workgroup per query head per row, the same family decode steps use. Verifies of
       ATT_SPLIT_T rows or fewer are always per-row already (split over the positions at long
       context), so this changes nothing for them. 0 = the current kernels. */
    static int verify_decode = -1000;
    if (verify_decode == -1000) { const char *e = env_get("ATTN_VERIFY_DECODE"); verify_decode = e ? atoi(e) : 0; }
    int verify_per_row = verify && verify_decode > 0;
    const int crows = 16;   /* BR of attn_coop.comp */
    int hpc = 0;
    for (int d = crows; d >= 1 && grp; d--) if (grp % d == 0) { hpc = d; break; }
    if (g->has_coop && coop_amin > 0 && !verify_per_row && T >= coop_amin && T > ATT_SPLIT_T && nsplit == 1 && (a.sparse == 0 || a.sparse == 3 || a.sparse == 4) && hpc > 0 &&
        (hd == 64 || hd == 128 || hd == 256 || hd == 512) && kvrow % 4 == 0 && m->kvt >= 0 && m->kvt <= 2) {
        PcAttnT b = {a.q, a.kc, a.vc, a.qp, a.ao, a.fl, a.nh, a.nkv, a.hd, a.slot0, a.sparse == 4 ? 4 : 0, a.ratio, a.gb, a.maxg, a.kvt, a.rowb,
                     a.gate, a.smul, a.window, hpc, crows / hpc, T, swa_ring, a.dyn};
        dispatch(g, PL_ATTNC, &b, sizeof b, (uint32_t)(nkv * (grp / hpc)), (uint32_t)((T + b.tpw - 1) / b.tpw));
    } else if (nsplit == 1 && tile_min > 0 && !verify_per_row && T >= tile_min && T > ATT_SPLIT_T && a.sparse != 2 && a.sparse != 5 && hpw > 0 && hd % 32 == 0 && hd <= 512 && kvrow % 4 == 0 && m->kvt <= 2) {
        int tpw = nrmax / hpw;
        if (L->window && (m->slot0 - m->kv_base_lo) + T > L->window) tpw = 1;   /* rows of a workgroup must start at the same position */
        PcAttnT b = {a.q, a.kc, a.vc, a.qp, a.ao, a.fl, a.nh, a.nkv, a.hd, a.slot0, a.sparse == 3 ? 0 : a.sparse, a.ratio, a.gb, a.maxg, a.kvt, a.rowb,
                     a.gate, a.smul, a.window, hpw, tpw, T, swa_ring, a.dyn};
        dispatch(g, PL_ATTNT, &b, sizeof b, (uint32_t)(nkv * (grp / hpw)), (uint32_t)((T + tpw - 1) / tpw));
    } else if (!m->batch_decode && a.sparse != 4 && (fast_gqa(g,m,L,T) ||
               (g->pipe[PL_GQADEC] && m->grouped_decode && T==1 && (a.sparse == 0 || a.sparse == 3) && !m->qgate &&
                hd==64 && grp==2 && m->kvt==0 && kvrow==128))) {
        a.nsplit=nsplit; a.chunk=chunk; a.mode=nsplit>1;
        g->recorded_decode |= 2;
        int fast=fast_gqa(g,m,L,T);
        if (fast) g->recorded_decode|=32;
        dispatch(g,fast?PL_GQAFAST:PL_GQADEC,&a,sizeof a,(uint32_t)(nkv*nsplit),1);
        if (nsplit>1) {
            a.mode=2;
            dispatch(g,PL_ATTN,&a,sizeof a,(uint32_t)nh,1);
        }
    } else if (g->pipe[PL_ATTNGQA] && T <= ATT_SPLIT_T && grp >= 2 && hd % 32 == 0 && hd <= 512 &&
               kvrow % 4 == 0 && m->kvt >= 0 && m->kvt <= 2) {
        int ng = (grp + 3) / 4;
        if (nsplit > 1) {
            a.nsplit = nsplit; a.chunk = chunk; a.mode = 1;
            dispatch(g, PL_ATTNGQA, &a, sizeof a, (uint32_t)(nkv * ng * nsplit), (uint32_t)T);
            a.mode = 2;
            dispatch(g, PL_ATTN, &a, sizeof a, (uint32_t)nh, (uint32_t)T);
        } else {
            a.nsplit = 1; a.chunk = 0; a.mode = 0;
            dispatch(g, PL_ATTNGQA, &a, sizeof a, (uint32_t)(nkv * ng), (uint32_t)T);
        }
    } else if (nsplit > 1) {
        a.nsplit = nsplit; a.chunk = chunk; a.mode = 1;
        dispatch(g, PL_ATTN, &a, sizeof a, (uint32_t)(nh * nsplit), (uint32_t)T);
        a.mode = 2;
        dispatch(g, PL_ATTN, &a, sizeof a, (uint32_t)nh, (uint32_t)T);
    } else
    dispatch(g, PL_ATTN, &a, sizeof a, (uint32_t)nh, (uint32_t)T);
    if (G->attn_gate.rows) {
        int gw = (int)G->attn_gate.rows;
        PcEw e = {0};
        e.op = 14; e.a = s[S_AO]; e.b = s[S_Z]; e.count = T * nh * hd;
        e.n = e.as = nh * hd; e.bs = gw; e.k = (nh * hd) / gw;
        ew(g, e);
    }
    if (tap) stage_copy(g,"attention",s[S_AO],T,nh*hd);
    if ((L->had_mask & HAD_BIT_ATTN_OUT) && L->had_block && ((nh * hd) % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_AO]; he.b = s[S_AO]; he.count = T * nh * hd; he.n = he.as = he.bs = nh * hd;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_ATTN_OUT);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    mm(g, &G->o, s[S_AO], nh * hd, s[S_Y], D, T, 0, 0, 1);
    gpu_lora_apply(g, (int)(G - g->L), 3, s[S_AO], nh * hd, s[S_Y], D, D, T);
    add_bias(g, s[S_Y], D, G->o_b, D, T);
}
static void gemma_moe_finish(Gpu *g, const GpuGraph *m, const GLayer *G, int T, int has_sh) {
    int D = m->c[C_HIDDEN];
    Addr *s = g->s;
    if (G->pf_norm2) norm(g, s[S_Y], D, 0, s[S_Y], D, 0, G->pf_norm2, 0, D, 1, T, m->eps);
    if (has_sh) {
        PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_DSS];
        ad.count = T * D; ad.n = D; ad.as = D; ad.bs = D; ad.hc = 1;
        ew(g, ad);
    }
}
static void gemma_moe_prep(Gpu *g, const GpuGraph *m, const GLayer *G, int T, int has_sh) {
    int D = m->c[C_HIDDEN], SI = m->c[C_SHARED_INTER];
    Addr *s = g->s;
    if (has_sh) {
        int lid = (int)(G - g->L);
        group(g, 1);
        mm(g, &G->sh_gate, s[S_X], D, s[S_GUS], 2 * SI, T, 0, 0, 1);
        mm(g, &G->sh_up,   s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, T, 0, 0, 1);
        group(g, 0);
        gpu_lora_apply(g, lid, 7, s[S_X], D, s[S_GUS], 2 * SI, SI, T);
        gpu_lora_apply(g, lid, 8, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, SI, T);
        PcEw f = {0}; f.op = 11; f.a = s[S_HSS]; f.b = s[S_GUS]; f.count = T * SI; f.n = SI; f.as = SI; f.bs = 2 * SI; ew(g, f);
        mm(g, &G->sh_down, s[S_HSS], SI, s[S_DSS], D, T, 0, 0, 1);
        gpu_lora_apply(g, lid, 9, s[S_HSS], SI, s[S_DSS], D, D, T);
        if (G->pf_norm1) norm(g, s[S_DSS], D, 0, s[S_DSS], D, 0, G->pf_norm1, 0, D, 1, T, m->eps);
    }
    norm(g, s[S_H], D, 0, s[S_X], D, 0, G->rscale, 0, D, 1, T, m->eps);
}
static void mlp(Gpu *g, GpuGraph *m, const Layer *L, GLayer *G, int T) {
    int D = m->c[C_HIDDEN];
    Addr *s = g->s;
    if (!L->moe) {
        int I = L->inter ? L->inter : m->c[C_INTER];
        if ((L->had_mask & HAD_BIT_MLP_IN) && L->had_block && (D % (int)L->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
            he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_MLP_IN);
            he.f = had_scale_for_block((int)L->had_block);
            ew(g, he);
        }
        int lid = (int)(G - g->L);
        if (T==1 && m->packed_gate && g->pipe[PL_KGATE] && g->kdecode==1 && !m->gelu &&
            !G->gate_b && !G->up_b && !gpu_has_lora_role(g, lid, 4) && !gpu_has_lora_role(g, lid, 5) &&
            !(D%256) && G->mlp_gate.type==WT_GG_Q4_K &&
            G->mlp_up.type==WT_GG_Q4_K && G->mlp_gate.rows==I && G->mlp_up.rows==I &&
            G->mlp_gate.cols==D && G->mlp_up.cols==D) {
            struct { Addr gate,up,x,y; int32_t rows,cols; } p =
                {G->mlp_gate.d,G->mlp_up.d,s[S_X],s[S_HS],I,D};
            g->recorded_decode|=4;
            dispatch(g,PL_KGATE,&p,sizeof p,(uint32_t)(I+7)/8,1);
        } else {
            group(g, 1);
            mm(g, &G->mlp_gate, s[S_X], D, s[S_GU], 2 * I, T, 0, 0, 1);
            mm(g, &G->mlp_up, s[S_X], D, s[S_GU] + 4 * (Addr)I, 2 * I, T, 0, 0, 1);
            group(g, 0);
            gpu_lora_apply(g, lid, 4, s[S_X], D, s[S_GU], 2 * I, I, T);
            gpu_lora_apply(g, lid, 5, s[S_X], D, s[S_GU] + 4 * (Addr)I, 2 * I, I, T);
            add_bias(g, s[S_GU], 2 * I, G->gate_b, I, T);
            add_bias(g, s[S_GU] + 4 * (Addr)I, 2 * I, G->up_b, I, T);
            int had_dn = (L->had_mask & HAD_BIT_MLP_DOWN) && L->had_block && (I % (int)L->had_block) == 0;
            int fuse_dn = g->fmoe_on && dp4a_active(g) && !had_dn && !gpu_has_lora_role(g, lid, 6) &&
                          (T < g->coop_min || !g->has_coop) && D >= 512 && !(D & 15) && I >= 256 && !(I & 31) &&
                          dp4a_mat_ok_t(&G->mlp_down, T, 0);
            if (fuse_dn) {
                q8act_prep_begin(g);
                if (!q8act_prep_glu(g, s[S_GU], 2 * I, s[S_HS], I, T, m->gelu ? 11 : 0)) fuse_dn = 0;
                q8act_prep_end(g);
            }
            if (!fuse_dn) {
                PcEw e = {0}; e.op = m->gelu ? 11 : 0; e.a = s[S_HS]; e.b = s[S_GU]; e.count = T * I; e.n = I; e.as = I; e.bs = 2 * I; ew(g, e);
            }
        }
        if ((L->had_mask & HAD_BIT_MLP_DOWN) && L->had_block && (I % (int)L->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = T * I; he.n = he.as = he.bs = I;
            he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_MLP_DOWN);
            he.f = had_scale_for_block((int)L->had_block);
            ew(g, he);
        }
        mm(g, &G->mlp_down, s[S_HS], I, s[S_Y], D, T, 0, 0, 1);
        g->qx_n = 0; g->qx_used = 0;
        gpu_lora_apply(g, lid, 6, s[S_HS], I, s[S_Y], D, D, T);
        add_bias(g, s[S_Y], D, G->down_b, D, T);
        return;
    }
    int E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER], NA = T * K;
    int has_sh = SI > 0 && G->sh_gate.rows > 0 && G->sh_up.rows > 0 && G->sh_down.rows > 0;
    int gemma_moe = G->pre_ffn_norm2 != 0;
    int run_sh = has_sh && !gemma_moe;
    int act_op = m->gelu ? 11 : 0;
    if (gemma_moe) gemma_moe_prep(g, m, G, T, has_sh);
    group(g, 1);
    mm(g, &G->router, s[S_X], D, s[S_RL], E, T, 0, 0, 1);
    if (run_sh && G->shared_gate.rows) mm(g, &G->shared_gate, s[S_X], D, s[S_SG], 1, T, 0, 0, 1);   /* none: the shared expert is always fully on */
    if (run_sh) {
        mm(g, &G->sh_gate, s[S_X], D, s[S_GUS], 2 * SI, T, 0, 0, 1);
        mm(g, &G->sh_up, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, T, 0, 0, 1);
    }
    group(g, 0);
    if (run_sh && g->lora_active) {
        int lid = (int)(G - g->L);
        gpu_lora_apply(g, lid, 7, s[S_X], D, s[S_GUS], 2 * SI, SI, T);
        gpu_lora_apply(g, lid, 8, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, SI, T);
    }
    group(g, 1);
    dispatch(g, PL_ROUTE, &(PcRoute){s[S_RL], s[S_TOPI], s[S_TOPW], gemma_moe ? G->ex_scale : G->router_bias, E, K, m->c[C_NORM_TOPK], m->c[C_ROUTER] == 1, route_scale(m), m->mla_n_group, m->mla_topk_group, 0, 0}, sizeof(PcRoute), (uint32_t)T, 1);
    if (run_sh) { PcEw f = {0}; f.op = act_op; f.a = s[S_HSS]; f.b = s[S_GUS]; f.count = T * SI; f.n = SI; f.as = SI; f.bs = 2 * SI; ew(g, f); }
    if (gemma_moe) norm(g, s[S_H], D, 0, s[S_X], D, 0, G->pre_ffn_norm2, 0, D, 1, T, m->eps);
    group(g, 0);
    if (!L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_GU) && L->had_block && (D % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_EX_HOT_GU);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    mm(g, &G->ex_gate_up, s[S_X], D, s[S_GU], 2 * MI, NA, s[S_TOPI], 2 * MI, K);
    int had_ex_dn = !L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0;
    int fuse_ex_dn = g->fmoe_on && dp4a_active(g) && !had_ex_dn && D >= 512 && !(D & 15) && MI >= 256 && !(MI & 31) &&
                     dp4a_mat_ok_t(&G->ex_down, NA, s[S_TOPI]);
    if (fuse_ex_dn) {
        q8act_prep_begin(g);
        if (!q8act_prep_glu(g, s[S_GU], 2 * MI, s[S_HS], MI, NA, act_op)) fuse_ex_dn = 0;
        if (run_sh && (T < g->coop_min || !g->has_coop) && dp4a_mat_ok_t(&G->sh_down, T, 0))
            q8act_prep_add(g, s[S_HSS], SI, T, SI);
        q8act_prep_end(g);
    }
    if (!fuse_ex_dn) {
        PcEw e = {0}; e.op = act_op; e.a = s[S_HS]; e.b = s[S_GU]; e.count = NA * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; ew(g, e);
        if (had_ex_dn) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = NA * MI; he.n = he.as = he.bs = MI;
            he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, L->idx >= 0 ? L->idx : 0, HAD_BIT_EX_HOT_DN);
            he.f = had_scale_for_block((int)L->had_block);
            ew(g, he);
        }
        if (dp4a_active(g) && run_sh && (T < g->coop_min || !g->has_coop) &&
            dp4a_mat_ok_t(&G->ex_down, NA, s[S_TOPI]) && dp4a_mat_ok_t(&G->sh_down, T, 0) && D >= 512 && !(D & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_HS], MI, NA, MI);
            q8act_prep_add(g, s[S_HSS], SI, T, SI);
            q8act_prep_end(g);
        }
    }
    group(g, 1);
    mm(g, &G->ex_down, s[S_HS], MI, s[S_DS], D, NA, s[S_TOPI], D, 1);
    if (run_sh) mm(g, &G->sh_down, s[S_HSS], SI, s[S_DSS], D, T, 0, 0, 1);
    group(g, 0);
    if (run_sh) gpu_lora_apply(g, (int)(G - g->L), 9, s[S_HSS], SI, s[S_DSS], D, D, T);
    PcEw c = {0}; c.op = 5; c.a = s[S_Y]; c.b = s[S_DS]; c.c = s[S_TOPW]; c.d = (run_sh && G->shared_gate.rows) ? s[S_SG] : 0; c.e = run_sh ? s[S_DSS] : 0;
    c.count = T * D; c.n = D; c.as = D; c.bs = D; c.es = D; c.k = K;
    ew(g, c);
    if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh);
}

/* MoE layer whose routed experts are not in GPU memory. The GPU runs the router and the shared expert and
   hands the router's choice (a few KB) to the CPU, which runs the chosen experts on its fast kernels (the
   same ones as a pure CPU run); the T x D weighted sum goes back and is combined with the shared expert. */
static void wait_gpu(Gpu *g, int round_trip) {
    double t = now_sec();
    if (cmd_submit_wait(g)) return;
    g->t_wait += now_sec() - t;
    g->nsync += round_trip;
}
static void phase_mark(Gpu *g, int bucket) {   /* debugging: finish what is recorded and charge the time to a phase */
    if (!g->dbg || g->dbg >= 4) return;
    double t = now_sec();
    if (cmd_submit_wait(g)) return;
    g->pt[bucket] += now_sec() - t;
    if (cmd_begin(g)) return;
}
static void copy_out(Gpu *g, Addr src, size_t io_off, size_t bytes) {
    VkBufferCopy c = {src - g->scratch.addr, io_off, bytes};
    record_io_copy(g, 0, g->scratch.buf, g->io.buf, 1, &c);
}
/* the rows of the expert in cache slot `slot` of a cache matrix, as a matrix of its own */
static GMat pool_sub(const GMat *p, int slot, int rows_e) {
    RowSz z = row_sz(p->type, p->cols);
    GMat w = *p;
    VkDeviceSize n = (VkDeviceSize)slot * rows_e;
    w.d += n * z.d; w.s += n * z.s; if (z.m) w.m += n * z.m;
    w.rows = rows_e;
    return w;
}
static const int *cmp_cnt;
static int cmp_count(const void *a, const void *b) { int x = cmp_cnt[*(const int *)a], y = cmp_cnt[*(const int *)b]; return (x < y) - (x > y); }
/* Runs while the GPU computes the layer up to its router (the CPU would only wait): lays out into xstage the experts
   the previous chunk streamed for this layer, which the next one mostly streams again. xp_layer uses the ones the
   router picks and lays out only the rest. A guess saves time only: the streamed experts, their slots and the bytes
   copied into those slots are the same as without it. */
static void xp_ahead_fill(Gpu *g, GpuGraph *m, int layer) {
    int E = m->c[C_EXPERTS], n = 0, np = g->xpred_n[layer];
    g->xs_npre = 0;
    if (g->xs_busy || !np) return;   /* xs_busy: the GPU may still be copying out of xstage */
    for (int j = 0; j < np && n < g->xcap; j++) {
        int e = g->xpred[(size_t)layer * E + j];
        if (layer_ex_hot(&m->layers[layer], e) < 0) continue;
        int key = layer * E + e;
        if (g->pool_where[key] < 0) g->xs_key[n++] = key;
    }
    if (!n) return;
    FillJob f = {g, m, g->xs_key, NULL, 0, NULL};
    pool_run(fill_task, &f, n);
    g->xs_npre = n; g->xp_pre += n;
}
/* Same CPU expert rows as the serial path, started before the GPU record so the
   host product overlaps command recording. The expert set is unchanged. */
typedef struct {
    GpuGraph *m;
    const Layer *L;
    int T;
    const float *X;
    float *Y;
    const uint8_t *cpu;
    double sec;
} XpCpuJob;
typedef struct {
    XpCpuJob *job;
#ifdef _WIN32
    HANDLE th;
#else
    pthread_t th;
#endif
    int on;
} XpCpuRun;
#ifdef _WIN32
static DWORD WINAPI xp_cpu_thread(LPVOID v) {
    XpCpuJob *j = (XpCpuJob *)v;
    double t = now_sec();
    j->m->experts(j->m->user, j->L, j->T, j->X, j->m->topi, j->m->topw, j->cpu, j->Y);
    j->sec = now_sec() - t;
    return 0;
}
#else
static void *xp_cpu_thread(void *v) {
    XpCpuJob *j = (XpCpuJob *)v;
    double t = now_sec();
    j->m->experts(j->m->user, j->L, j->T, j->X, j->m->topi, j->m->topw, j->cpu, j->Y);
    j->sec = now_sec() - t;
    return NULL;
}
#endif
static void xp_cpu_launch(XpCpuRun *r) {
    r->on = 0;
#ifdef _WIN32
    r->th = CreateThread(NULL, 0, xp_cpu_thread, r->job, 0, NULL);
    r->on = r->th != NULL;
#else
    r->on = pthread_create(&r->th, NULL, xp_cpu_thread, r->job) == 0;
#endif
}
static void xp_cpu_join(XpCpuRun *r, Gpu *g, int ncpu) {
    if (!r || !r->on) return;
#ifdef _WIN32
    WaitForSingleObject(r->th, INFINITE);
    CloseHandle(r->th);
#else
    pthread_join(r->th, NULL);
#endif
    r->on = 0;
    if (g && r->job) {
        g->t_cpu += r->job->sec;
        g->xt_cpu += r->job->sec;
        if (ncpu) g->xp_tuse = r->job->sec / ncpu;
    }
}
/* Grouped expert prefill: a prompt chunk's rows sorted by expert, one matrix product per expert over all of its rows
   (weights read once, tensor cores where the GPU has them) - cached experts, and the most used of the others streamed
   into the slots the cache lends (xp_lend). The rest, chosen by few rows, run on the CPU meanwhile, as in mlp_hybrid.
   The weighted sum over each row's experts keeps the router's order (ew op 5), as everywhere else. */
static void xp_layer(Gpu *g, GpuGraph *m, const Layer *L, GLayer *G, int T, double t0) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int layer = (int)(L - m->layers), NA = T * K;
    Addr *s = g->s;
    int *cnt = g->xcnt, *start = g->xstart, *fill = g->xfill, *slot = g->xslot, *list = g->xlist;
    int adapt = xp_adapt_enabled();
    if (adapt) xp_prep_prompt(g);
    else xp_lend(g);
    int emin = xp_eff_min(g, layer, T);
    memset(cnt, 0, sizeof(int) * (size_t)E);
    for (int i = 0; i < NA; i++) cnt[m->topi[i]]++;
    int nl = 0;
    for (int e = 0; e < E; e++) {
        int he = layer_ex_hot(L, e);
        slot[e] = (cnt[e] && he >= 0) ? g->pool_where[layer * E + e] : -1;
        if (cnt[e] && he >= 0 && slot[e] < 0 && cnt[e] >= emin) list[nl++] = e;
    }
    if (nl > 1) { cmp_cnt = cnt; qsort(list, (size_t)nl, sizeof(int), cmp_count); }
    if (g->xp_bal) {   /* VKLLM_XP_BAL: the most chosen ones while the GPU's estimated time stays below the CPU's (XB_*) */
        long gt = 0, ct = 0;
        for (int e = 0; e < E; e++) if (cnt[e]) { if (slot[e] >= 0) gt += XB_GPU; else ct += XB_CPU + cnt[e]; }
        int k = 0;
        while (k < nl && gt + g->xp_bal + XB_GPU <= ct - (XB_CPU + cnt[list[k]])) { gt += g->xp_bal + XB_GPU; ct -= XB_CPU + cnt[list[k]]; k++; }
        nl = k;
    }
    if (g->xp_ahead) {   /* the guess for this layer of the next chunk: the experts this one streams, most rows first */
        int np = nl < g->xcap ? nl : g->xcap;
        memcpy(g->xpred + (size_t)layer * E, list, sizeof(int) * (size_t)np);
        g->xpred_n[layer] = np;
    }
    if (nl > g->xp_n) nl = g->xp_n;
    int top_slot = g->ws_lend ? g->ws_perm : g->pool_n;
    if (adapt && nl > 0) {
        int n_keep = 0;
        if (g->xp_kept && g->xp_kept[layer] < g->xp_kq && g->pool_used < g->xp_lo) {
            int avail_k = g->xp_kq - g->xp_kept[layer];
            int avail_p = g->xp_lo - g->pool_used;
            n_keep = nl < avail_k ? nl : avail_k;
            if (n_keep > avail_p) n_keep = avail_p;
        }
        int n_borrow = nl - n_keep;
        if (n_borrow > 0) {
            int lim = top_slot - n_borrow;
            xp_borrow(g, lim);
            for (int e = 0; e < E; e++)
                if (slot[e] >= lim) slot[e] = -1;
        }
    }
    int nhit = 0;
    for (int e = 0; e < E; e++) if (slot[e] >= 0) nhit += cnt[e];
    int b_idx = 0;
    for (int j = 0; j < nl; j++) {   /* most rows first: into a free cache slot while this layer's share lasts (xp_keep), else a lent one */
        int key = layer * E + list[j], sl;
        if (g->xp_kept && g->xp_kept[layer] < g->xp_kq && g->pool_used < g->xp_lo) {
            sl = g->pool_used++;
            g->pool_key[sl] = key; g->pool_where[key] = (int16_t)sl;
            g->xp_kept[layer]++; g->xp_kept_n++;
        } else {
            sl = adapt ? (top_slot - 1 - b_idx++) : (g->xp_lo + j);
        }
        slot[list[j]] = sl; g->xkeys[j] = key; g->xslots[j] = sl;
    }
    double ts = now_sec();
    const int *src = NULL;   /* xstage slot of each streamed expert (NULL: slot j) */
    if (nl && g->xs_npre) {   /* some are laid out already (xp_ahead_fill): lay out only the others, into free slots */
        int nmiss = 0, p = 0;
        memset(g->xs_used, 0, (size_t)g->xcap);
        for (int j = 0; j < nl; j++) {
            g->xs_src[j] = -1;
            for (int q = 0; q < g->xs_npre; q++) if (g->xs_key[q] == g->xkeys[j]) { g->xs_src[j] = q; g->xs_used[q] = 1; break; }
        }
        for (int j = 0; j < nl; j++) {
            if (g->xs_src[j] >= 0) continue;
            while (g->xs_used[p]) p++;   /* nl <= xcap: there is a free slot */
            g->xs_used[p] = 1; g->xs_src[j] = p;
            g->xs_mk[nmiss] = g->xkeys[j]; g->xs_ms[nmiss] = p; nmiss++;
        }
        g->xp_prehit += nl - nmiss;
        if (nmiss) { FillJob f = {g, m, g->xs_mk, NULL, 0, g->xs_ms}; pool_run(fill_task, &f, nmiss); }
        src = g->xs_src;
    } else if (nl) { FillJob f = {g, m, g->xkeys, g->xslots, 0, NULL}; pool_run(fill_task, &f, nl); }
    g->xs_npre = 0;
    g->xt_lay += now_sec() - ts;
    if (nl) g->xp_tsplit = (now_sec() - ts) / nl + (double)pool_slot_bytes(g) / 12e9;   /* + the copy over PCIe (~12 GB/s) */
    int ngpu = 0, ncpu = 0;
    for (int e = 0; e < E; e++) if (slot[e] >= 0 && cnt[e]) { start[e] = fill[e] = ngpu; ngpu += cnt[e]; }
    int gpu_perm = xp_gpu_perm_enabled() && ngpu > 0 && NA <= 32767 && (NA & 1) == 0;
    int io_cached = (g->mp.memoryTypes[g->io.type_index].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    int io_direct = xp_wave_enabled() && io_cached && !m->trace;
    float *w2 = (float *)(g->io.map + g->io_w2_off + (size_t)layer * g->io_layer_stride);
    uint8_t *cpu = g->cpuflag;
    if (gpu_perm) {
        uint16_t *gtok = (uint16_t *)w2;
        int16_t *sinv = (int16_t *)(gtok + NA);
        for (int i = 0; i < NA; i++) {
            int e = m->topi[i];
            if (slot[e] >= 0) {
                int o = fill[e]++;
                g->xperm[o] = i;
                gtok[o] = (uint16_t)(i / K);
                sinv[i] = (int16_t)o;
                cpu[i] = 0;
            } else {
                sinv[i] = -1;
                cpu[i] = 1;
                ncpu++;
            }
        }
        if (ngpu & 1) gtok[ngpu] = 0;
    } else {
        for (int i = 0; i < NA; i++) {
            int e = m->topi[i];
            if (slot[e] >= 0) { w2[i] = m->topw[i]; cpu[i] = 0; g->xperm[fill[e]++] = i; }
            else { w2[i] = 0.0f; cpu[i] = 1; ncpu++; }
        }
    }
    g->uses += NA; g->hits += nhit;
    g->xp_layers++; g->xp_streamed += nl; g->xp_gpu_uses += ngpu; g->xp_cpu_uses += ncpu;
    g->t_cpu += now_sec() - t0;
    const float *x_in = io_direct ? (const float *)(g->io.map + g->io_x_off) : m->X;
    float *y_out = io_direct ? (float *)(g->io.map + g->io_cp_off) : m->Y;
    XpCpuJob cpu_job;
    XpCpuRun cpu_run;
    memset(&cpu_job, 0, sizeof cpu_job);
    memset(&cpu_run, 0, sizeof cpu_run);
    if (xp_wave_enabled() && ncpu && m->experts) {
        cpu_job.m = m; cpu_job.L = L; cpu_job.T = T; cpu_job.X = x_in; cpu_job.Y = y_out; cpu_job.cpu = ngpu ? cpu : NULL;
        cpu_run.job = &cpu_job;
        xp_cpu_launch(&cpu_run);
        if (cpu_run.on) g->xp_wave_layers++;
    }
    if (cmd_begin(g)) { xp_cpu_join(&cpu_run, g, ncpu); return; }
    int xtq = g->xp_async && nl > 0 && g->tqfam >= 0 && layer < TQ_N;   /* the streamed experts' copies run on the copy queue, handed over by one semaphore per layer */
    int xq = g->xqp && ncpu && !xtq;   /* VKLLM_XP_PROF: GPU timestamps before the copies, after them, after the expert products */
    if (xq) { vkCmdResetQueryPool(g->cmd, g->xqp, 0, 4); vkCmdWriteTimestamp(g->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g->xqp, 0); }
    if (xtq) {   /* double-buffered transfer command buffers: a buffer is reused only after its fence (finished long ago) */
        int ci = g->xt_cur; g->xt_cur ^= 1;
        VkCommandBuffer save = g->cmd, tc = g->xtcmd[ci];
        if (g->xt_used & (1 << ci)) {   /* its previous copies were consumed long before their semaphore was waited on */
            if (wait_one(g, g->xfence[ci]) != VK_SUCCESS) { xp_cpu_join(&cpu_run, g, ncpu); return; }
        } else g->xt_used |= 1 << ci;
        g->cmd = tc;
        if (gpu_fault(g, vkResetCommandBuffer(tc, 0), "vkResetCommandBuffer")) { xp_cpu_join(&cpu_run, g, ncpu); return; }
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (gpu_fault(g, vkBeginCommandBuffer(tc, &bi), "vkBeginCommandBuffer")) { xp_cpu_join(&cpu_run, g, ncpu); return; }
        fill_copies(g, m, g->xslots, nl, 0, src);
        if (gpu_fault(g, vkEndCommandBuffer(tc), "vkEndCommandBuffer")) { xp_cpu_join(&cpu_run, g, ncpu); return; }
        g->cmd = save;
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &tc;
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &g->xs[layer];
        if (gpu_fault(g, vkResetFences(g->dev, 1, &g->xfence[ci]), "vkResetFences")) { xp_cpu_join(&cpu_run, g, ncpu); return; }
        if (submit_one(g, g->tq, &si, g->xfence[ci]) != VK_SUCCESS) { xp_cpu_join(&cpu_run, g, ncpu); return; }
    } else fill_copies(g, m, g->xslots, nl, 0, src);
    VkDeviceSize sb = g->scratch.addr;
    if (ngpu) {
        VkBufferCopy cw = {g->io_w2_off + (size_t)layer * g->io_layer_stride, s[S_W2] - sb, sizeof(float) * (VkDeviceSize)NA};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cw);
        if (gpu_perm) {
            barrier(g);
            PcEw gath = {0}; gath.op = 17; gath.a = g->xg.addr; gath.b = s[S_X]; gath.c = s[S_W2];
            gath.count = ngpu * D; gath.n = D; gath.as = D; gath.bs = D;
            ew(g, gath);
        } else {
            if (ncpu) vkCmdFillBuffer(g->cmd, g->scratch.buf, s[S_DS] - sb, sizeof(float) * (VkDeviceSize)NA * D, 0);
            for (int o = 0; o < ngpu; o++) {   /* the rows, in expert order */
                VkBufferCopy c = {s[S_X] - sb + (VkDeviceSize)(g->xperm[o] / K) * D * 4, (VkDeviceSize)o * D * 4, (VkDeviceSize)D * 4};
                g->xreg[o] = c;
            }
            record_buffer_copy(g, &g->evidence.local_recorded, g->scratch.buf, g->xg.buf, (uint32_t)ngpu, g->xreg);
            barrier(g);
        }
    } else {
        barrier(g);
    }
    if (xtq) g->xsem_wait = g->xs[layer];   /* cmd_submit waits at COMPUTE_SHADER_BIT so the transfer copies above overlap with tq */
    if (xq) vkCmdWriteTimestamp(g->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->xqp, 1);
    int has_sh = SI > 0 && G->sh_gate.rows > 0 && G->sh_up.rows > 0 && G->sh_down.rows > 0;
    int gemma_moe = G->pre_ffn_norm2 != 0;
    int run_sh = has_sh && !gemma_moe;
    int act_op = m->gelu ? 11 : 0;
    int xp_dp4a_ex = 0, xp_dp4a_dn = 0;
    if (dp4a_active(g) && ngpu) {
        for (int e = 0; e < E; e++) {
            if (slot[e] < 0 || cnt[e] <= 0 || !(cnt[e] < g->coop_min || !g->has_coop)) continue;
            if (!xp_dp4a_ex && dp4a_mat_ok_t(&g->pgu, cnt[e], 0)) xp_dp4a_ex = 1;
            if (!xp_dp4a_dn && dp4a_mat_ok_t(&g->pdn, cnt[e], 0)) xp_dp4a_dn = 1;
            if (xp_dp4a_ex && xp_dp4a_dn) break;
        }
    }
    if (dp4a_active(g) && (xp_dp4a_ex || (run_sh && (T < g->coop_min || !g->has_coop)))) {
        q8act_prep_begin(g);
        if (run_sh && (T < g->coop_min || !g->has_coop) && dp4a_mat_ok_t(&G->sh_gate, T, 0) && SI >= 512 && !(SI & 15))
            q8act_prep_add(g, s[S_X], D, T, D);
        if (xp_dp4a_ex && 2 * MI >= 512 && !(2 * MI & 15))
            q8act_prep_add(g, g->xg.addr, D, ngpu, D);
        q8act_prep_end(g);
    }
    g->qx_no_mid = 1;
    group(g, 1);
    if (run_sh && G->shared_gate.rows) mm(g, &G->shared_gate, s[S_X], D, s[S_SG], 1, T, 0, 0, 1);
    if (run_sh) {
        mm(g, &G->sh_gate, s[S_X], D, s[S_GUS], 2 * SI, T, 0, 0, 1);
        mm(g, &G->sh_up, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, T, 0, 0, 1);
    }
    for (int e = 0; e < E; e++) {
        if (slot[e] < 0 || !cnt[e]) continue;
        GMat w = pool_sub(&g->pgu, slot[e], 2 * MI);
        mm(g, &w, g->xg.addr + (Addr)start[e] * D * 4, D, s[S_GU] + (Addr)start[e] * 2 * MI * 4, 2 * MI, cnt[e], 0, 0, 1);
    }
    group(g, 0);
    g->qx_no_mid = 0;
    if (run_sh && g->lora_active) {
        gpu_lora_apply(g, layer, 7, s[S_X], D, s[S_GUS], 2 * SI, SI, T);
        gpu_lora_apply(g, layer, 8, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, SI, T);
    }
    group(g, 1);
    if (run_sh) { PcEw f = {0}; f.op = act_op; f.a = s[S_HSS]; f.b = s[S_GUS]; f.count = T * SI; f.n = SI; f.as = SI; f.bs = 2 * SI; ew(g, f); }
    if (ngpu) { PcEw e = {0}; e.op = act_op; e.a = s[S_HS]; e.b = s[S_GU]; e.count = ngpu * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; ew(g, e); }
    group(g, 0);
    if (ngpu && !L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = ngpu * MI; he.n = he.as = he.bs = MI;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, layer, HAD_BIT_EX_HOT_DN);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    if (dp4a_active(g) && D >= 512 && !(D & 15) && (xp_dp4a_dn || (run_sh && (T < g->coop_min || !g->has_coop)))) {
        q8act_prep_begin(g);
        if (run_sh && (T < g->coop_min || !g->has_coop) && dp4a_mat_ok_t(&G->sh_down, T, 0))
            q8act_prep_add(g, s[S_HSS], SI, T, SI);
        if (xp_dp4a_dn)
            q8act_prep_add(g, s[S_HS], MI, ngpu, MI);
        q8act_prep_end(g);
    }
    g->qx_no_mid = 1;
    group(g, 1);
    if (run_sh) mm(g, &G->sh_down, s[S_HSS], SI, s[S_DSS], D, T, 0, 0, 1);
    for (int e = 0; e < E; e++) {
        if (slot[e] < 0 || !cnt[e]) continue;
        GMat w = pool_sub(&g->pdn, slot[e], D);
        mm(g, &w, s[S_HS] + (Addr)start[e] * MI * 4, MI, g->xg.addr + (Addr)start[e] * D * 4, D, cnt[e], 0, 0, 1);
    }
    group(g, 0);
    g->qx_no_mid = 0;
    if (run_sh) gpu_lora_apply(g, layer, 9, s[S_HSS], SI, s[S_DSS], D, D, T);
    if (xq) vkCmdWriteTimestamp(g->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->xqp, 2);
    if (gpu_perm) {
        Addr inv_addr = s[S_W2] + (Addr)(2 * NA);
        Addr base_c = s[S_TOPW] < inv_addr ? s[S_TOPW] : inv_addr;
        PcEw cb = {0}; cb.op = 18; cb.a = s[S_Y]; cb.b = g->xg.addr; cb.c = base_c;
        cb.d = (run_sh && G->shared_gate.rows) ? s[S_SG] : 0; cb.e = run_sh ? s[S_DSS] : 0;
        cb.count = T * D; cb.n = D; cb.as = D;
        cb.bs = (int)((inv_addr - base_c) / 4);
        cb.hc = (int)((s[S_TOPW] - base_c) / 4);
        cb.es = D; cb.k = K;
        ew(g, cb);
    } else {
        if (ngpu) {   /* back into the router's order */
            for (int o = 0; o < ngpu; o++) {
                VkBufferCopy c = {(VkDeviceSize)o * D * 4, s[S_DS] - sb + (VkDeviceSize)g->xperm[o] * D * 4, (VkDeviceSize)D * 4};
                g->xreg[o] = c;
            }
            record_buffer_copy(g, &g->evidence.local_recorded, g->xg.buf, g->scratch.buf, (uint32_t)ngpu, g->xreg);
            barrier(g);
        }
        PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = ngpu ? s[S_W2] : s[S_TOPW]; cb.d = (run_sh && G->shared_gate.rows) ? s[S_SG] : 0; cb.e = run_sh ? s[S_DSS] : 0;
        cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = ngpu ? K : 0;
        ew(g, cb);
    }
    if (!ncpu) { xp_cpu_join(&cpu_run, g, ncpu); if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh); return; }
    if (cmd_submit(g)) { xp_cpu_join(&cpu_run, g, ncpu); return; }
    double tc = now_sec();
    int overlapped = cpu_run.on;
    if (overlapped) xp_cpu_join(&cpu_run, g, ncpu);
    else m->experts(m->user, L, T, x_in, m->topi, m->topw, ngpu ? cpu : NULL, y_out);
    if (!io_direct) memcpy(g->io.map + g->io_cp_off, m->Y, sizeof(float) * (size_t)T * D);
    double t1 = now_sec();
    if (!overlapped) {
        g->t_cpu += t1 - tc; g->xt_cpu += t1 - tc;
        g->xp_tuse = (t1 - tc) / ncpu;
    }
    if (!g->xp_fixed && g->xp_tsplit > 0 && g->xp_tuse > 0) {   /* stream an expert when that costs less than running its rows on the CPU */
        int want = (int)ceil(g->xp_tsplit / g->xp_tuse);
        want = want < 2 ? 2 : want > 64 ? 64 : want;
        g->xp_min = (3 * g->xp_min + want + 3) / 4;
    }
    if (cmd_wait(g)) return;
    g->t_wait += now_sec() - t1; g->xt_w2 += now_sec() - t1;
    if (xq) {
        uint64_t q[3];
        VkResult qr = vkGetQueryPoolResults(g->dev, g->xqp, 0, 3, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT);
        if (qr == VK_ERROR_DEVICE_LOST) { gpu_fault(g,qr,"expert timestamp query"); return; }
        if (qr == VK_SUCCESS) {
            g->xt_gcopy += (double)(q[1] - q[0]) * g->tsper * 1e-9; g->xt_gexp += (double)(q[2] - q[1]) * g->tsper * 1e-9;
            if (g->xprof2) {
                int nce = 0, nge = 0;
                for (int e = 0; e < E; e++) if (cnt[e]) { if (slot[e] >= 0) nge++; else nce++; }
                fprintf(stderr, "xpl %d %d %d %d %d %d %.1f %.1f %.1f\n", layer, T, nl, nge, nce, ncpu,
                        1e6 * (t1 - tc), (double)(q[1] - q[0]) * g->tsper * 1e-3, (double)(q[2] - q[1]) * g->tsper * 1e-3);
            }
        }
    }
    if (cmd_begin(g)) return;
    VkBufferCopy cp = {g->io_cp_off, s[S_CPUP] - sb, sizeof(float) * (VkDeviceSize)T * D};
    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp);
    barrier(g);
    PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_CPUP]; ad.count = T * D; ad.n = D; ad.as = D; ad.bs = D; ad.hc = 1;
    ew(g, ad);
    if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh);
}
static void mlp_hybrid(Gpu *g, GpuGraph *m, const Layer *L, GLayer *G, int T) {
    int D = m->c[C_HIDDEN], E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], SI = m->c[C_SHARED_INTER];
    int layer = (int)(L - m->layers), NA = T * K;
    int npq = 0;   /* side queue: promotions handed to the copy queue in this layer step */
    Addr *s = g->s;
    int has_sh = SI > 0 && G->sh_gate.rows > 0 && G->sh_up.rows > 0 && G->sh_down.rows > 0;
    int gemma_moe = G->pre_ffn_norm2 != 0;
    int run_sh = has_sh && !gemma_moe;
    int act_op = m->gelu ? 11 : 0;
    if (gemma_moe) gemma_moe_prep(g, m, G, T, has_sh);
    /* part 1: what the CPU needs to know - the router's choice */
    group(g, 1);
    mm(g, &G->router, s[S_X], D, s[S_RL], E, T, 0, 0, 1);
    if (run_sh && G->shared_gate.rows) mm(g, &G->shared_gate, s[S_X], D, s[S_SG], 1, T, 0, 0, 1);
    group(g, 0);
    if (g->self_draft && G->cacheable && g->pool_n > 0) {
        int dk = g->self_draft_k > 0 && g->self_draft_k < K ? g->self_draft_k : K;
        PcRoute pr = {
            s[S_RL], s[S_IDX2], s[S_W2], gemma_moe ? G->ex_scale : G->router_bias,
            E, K, m->c[C_NORM_TOPK] || (dk < K), m->c[C_ROUTER] == 1, route_scale(m),
            m->mla_n_group, m->mla_topk_group, dk, s[S_CPUP] + (Addr)D * 4u + (Addr)layer * (Addr)E * 2u
        };
        dispatch(g, PL_ROUTE, &pr, sizeof pr, (uint32_t)T, 1);
        if (gemma_moe) norm(g, s[S_H], D, 0, s[S_X], D, 0, G->pre_ffn_norm2, 0, D, 1, T, m->eps);
        if (!L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_GU) && L->had_block && (D % (int)L->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
            he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, layer, HAD_BIT_EX_HOT_GU);
            he.f = had_scale_for_block((int)L->had_block);
            ew(g, he);
        }
        group(g, 1);
        if (run_sh) {
            mm(g, &G->sh_gate, s[S_X], D, s[S_GUS], 2 * SI, T, 0, 0, 1);
            mm(g, &G->sh_up, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, T, 0, 0, 1);
        }
        mm(g, &g->pgu, s[S_X], D, s[S_GU], 2 * MI, NA, s[S_IDX2], 2 * MI, K);
        group(g, 0);
        group(g, 1);
        if (run_sh) { PcEw f = {0}; f.op = act_op; f.a = s[S_HSS]; f.b = s[S_GUS]; f.count = T * SI; f.n = SI; f.as = SI; f.bs = 2 * SI; ew(g, f); }
        { PcEw e = {0}; e.op = act_op; e.a = s[S_HS]; e.b = s[S_GU]; e.count = NA * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; ew(g, e); }
        group(g, 0);
        if (!L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = NA * MI; he.n = he.as = he.bs = MI;
            he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, layer, HAD_BIT_EX_HOT_DN);
            he.f = had_scale_for_block((int)L->had_block);
            ew(g, he);
        }
        if (dp4a_active(g) && run_sh && (T < g->coop_min || !g->has_coop) &&
            dp4a_mat_ok_t(&G->sh_down, T, 0) && dp4a_mat_ok_t(&g->pdn, NA, s[S_IDX2]) && D >= 512 && !(D & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_HSS], SI, T, SI);
            q8act_prep_add(g, s[S_HS], MI, NA, MI);
            q8act_prep_end(g);
        }
        group(g, 1);
        if (run_sh) mm(g, &G->sh_down, s[S_HSS], SI, s[S_DSS], D, T, 0, 0, 1);
        mm(g, &g->pdn, s[S_HS], MI, s[S_DS], D, NA, s[S_IDX2], D, 1);
        group(g, 0);
        PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = s[S_W2];
        cb.d = (run_sh && G->shared_gate.rows) ? s[S_SG] : 0; cb.e = run_sh ? s[S_DSS] : 0;
        cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = K;
        ew(g, cb);
        if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh);
        return;
    }
    dispatch(g, PL_ROUTE, &(PcRoute){s[S_RL], s[S_TOPI], s[S_TOPW], gemma_moe ? G->ex_scale : G->router_bias, E, K, m->c[C_NORM_TOPK], m->c[C_ROUTER] == 1, route_scale(m), m->mla_n_group, m->mla_topk_group, 0, 0}, sizeof(PcRoute), (uint32_t)T, 1);
    if (gemma_moe) norm(g, s[S_H], D, 0, s[S_X], D, 0, G->pre_ffn_norm2, 0, D, 1, T, m->eps);
    if (!L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_GU) && L->had_block && (D % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, layer, HAD_BIT_EX_HOT_GU);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    copy_out(g, s[S_X], g->io_x_off, sizeof(float) * (size_t)T * D);
    copy_out(g, s[S_TOPI], g->io_topi_off, sizeof(int) * (size_t)T * K);
    copy_out(g, s[S_TOPW], g->io_topw_off, sizeof(float) * (size_t)T * K);
    /* run_pre has consumed the input region. Borrow it until the existing
       hybrid wait, before run_body writes the final residual back there. */
    size_t router_off=(size_t)T*m->W*sizeof(float);
    size_t router_bytes=(size_t)T*E*sizeof(float);
    int raw=m->moe_stages && router_off<=g->io_pli_off && router_bytes<=g->io_pli_off-router_off;
    if (m->trace) {
        barrier(g);
        copy_out(g, s[S_H], 0, sizeof(float)*(size_t)T*m->W);
        if (raw) copy_out(g,s[S_RL],router_off,router_bytes);
    }
    int pre = !m->snap_n && T > 8;   /* a prompt chunk (not a decoding step or a check of drafted tokens) */
    int xp = pre && g->xp_on && g->pool_n && G->cacheable && T >= g->xp_T;
    if (xp && g->xp_ahead) {   /* as wait_gpu, with the guessed experts laid out while the GPU runs */
        if (cmd_submit(g)) return;
        double ta = now_sec();
        xp_ahead_fill(g, m, layer);
        double tb = now_sec();
        if (cmd_wait(g)) return;
        g->t_cpu += tb - ta; g->t_wait += now_sec() - tb; g->nsync++;
        g->xt_ahead += tb - ta; g->xt_w1 += now_sec() - tb;
    } else if (g->pq_n > g->pq_sub && !pre) {   /* the side queue: lay out the next promotions while the GPU runs */
        if (cmd_submit(g)) return;
        double ta = now_sec();
        int sub0 = g->pq_sub;
        pq_stage(g, m);
        if (gpu_failed(g)) return;
        npq = g->pq_sub - sub0;
        if (m->prefetch_layer && T <= 8) m->prefetch_layer(m->user, layer, T);
        double tb = now_sec();
        if (cmd_wait(g)) return;
        g->t_wait += now_sec() - tb; g->nsync++;
        if (g->ec_prof && T <= 8) { g->ec_tw1 += now_sec() - tb; g->ec_tpro += tb - ta; }
    } else {
        if (cmd_submit(g)) return;
        if (m->prefetch_layer && T <= 8) m->prefetch_layer(m->user, layer, T);
        double tb = now_sec();
        if (cmd_wait(g)) return;
        double dw = now_sec() - tb;
        g->t_wait += dw; g->nsync++;
        if (g->ec_prof && T <= 8) g->ec_tw1 += dw;
    }
    double t0 = now_sec();
    int io_cached = (g->mp.memoryTypes[g->io.type_index].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    if (!(xp && xp_wave_enabled() && io_cached && !m->trace))
        memcpy(m->X, g->io.map + g->io_x_off, sizeof(float) * (size_t)T * D);
    memcpy(m->topi, g->io.map + g->io_topi_off, sizeof(int) * (size_t)T * K);
    memcpy(m->topw, g->io.map + g->io_topw_off, sizeof(float) * (size_t)T * K);
    if (m->trace) {
        const float *router=raw ? (const float *)(g->io.map+router_off) : NULL;
        if (m->moe_stages && !m->slot0 && !layer) {
            for (int i=0;i<g->stage_count;i++)
                m->stage(m->user,g->trace_taps[i].name,T,g->trace_taps[i].width,(const float *)(g->io.map+g->trace_taps[i].off));
            m->stage(m->user,"router",T,E,g->stage_count<0 ? NULL : router);
        }
        m->trace(m->user,layer,T,(const float *)g->io.map,!g->pool_n && !xp,router);
    }
    if (pre && g->pc && G->cacheable && g->pool_n) for (int i = 0; i < NA; i++) g->pc[layer * E + m->topi[i]]++;
    if (g->ec_prof >= 3 && G->cacheable) {   /* VKLLM_EC_PROF=3: the router's choices, one line per layer step, to ec_trace.txt */
        static FILE *tf; if (!tf) tf = fopen("ec_trace.txt", "w");
        if (tf) { fprintf(tf, "%ld %d %d", g->steps, layer, T); for (int i = 0; i < NA; i++) fprintf(tf, " %d", m->topi[i]); fputc('\n', tf); }
    }
    if (g->pq_tc) pq_settle(g);   /* publish only after the copy fence; usable before this lookup */
    if (gpu_failed(g)) return;
    if (xp) { xp_layer(g, m, L, G, T, t0); return; }
    /* which of the chosen experts are in the cache: those run on the GPU (slot number; weight 0 and the zero slot for
       the others), the rest on the CPU */
    int *idx2 = (int *)(g->io.map + g->io_idx_off + (size_t)layer * g->io_layer_stride);
    float *w2 = (float *)(g->io.map + g->io_w2_off + (size_t)layer * g->io_layer_stride);
    uint8_t *cpu = g->cpuflag;
    int nhit = 0, nmiss = 0;
    for (int i = 0; i < NA; i++) {
        int key = layer * E + m->topi[i], sl = g->pool_n && G->cacheable ? g->pool_where[key] : -1;
        if (g->pool_n && G->cacheable && T <= 8) g->pool_heat[key]++;
        if (g->dbg && g->dbg < 4 && T <= 8) {
            if (!g->heat) g->heat = (uint32_t *)calloc((size_t)m->c[C_LAYERS] * E, 4);
            g->heat[key]++; g->heat_total++;
        }
        if (sl >= 0) {
            idx2[i] = sl; w2[i] = m->topw[i]; if (cpu) cpu[i] = 0; nhit++;
            if (g->ec_pol == 3 && g->pool_class && g->pool_last && T <= 8) {
                uint32_t cur_st = (uint32_t)g->steps;
                if (g->pool_last[sl] != cur_st) {
                    if (g->pool_last[sl] > 0) g->pool_class[sl] = 1; /* 2nd distinct step -> Protected Specialist */
                    g->pool_last[sl] = cur_st;
                }
            }
        }
        else {
            idx2[i] = -1; w2[i] = 0.0f;   /* -1: the expert matrix kernel skips this use (the CPU computes it) */ if (cpu) cpu[i] = 1; nmiss++;
            if (g->pool_n && G->cacheable && T <= 8 && layer_ex_hot(L, m->topi[i]) >= 0 && !g->pool_seen[key] && g->ncand < 8192) { g->pool_seen[key] = 1; g->cand[g->ncand++] = key; }
        }
    }
    g->uses += NA; g->hits += nhit;
    if (g->ec_prof && T <= 8 && G->cacheable) {
        if (!g->ec_lhit) { g->ec_lhit = (long *)calloc((size_t)m->c[C_LAYERS] * 2, sizeof(long)); g->ec_luse = g->ec_lhit + m->c[C_LAYERS]; }
        g->ec_lhit[layer] += nhit; g->ec_luse[layer] += NA; g->ec_lay++; g->ec_allhit += !nmiss;
        g->ec_cur = 0;
        for (int i = 0; i < NA; i++) {   /* distinct experts that hit / miss (the CPU reads each missed expert once) */
            int dup = 0;
            for (int j = 0; j < i && !dup; j++) dup = m->topi[j] == m->topi[i];
            if (!dup) { if (idx2[i] >= 0) g->ec_dhit++; else { g->ec_dmiss++; g->ec_cur++; } }
        }
        if (g->ec_cur > 47) g->ec_cur = 47;
    }
    g->t_cpu += now_sec() - t0;
    /* part 2 (GPU): the shared expert and the cached experts. While it runs, the CPU does the others. */
    if (cmd_begin(g)) return;
    if (nhit) {
        VkBufferCopy c1 = {g->io_idx_off + (size_t)layer * g->io_layer_stride, s[S_IDX2] - g->scratch.addr, sizeof(int) * (VkDeviceSize)NA};
        VkBufferCopy c2 = {g->io_w2_off + (size_t)layer * g->io_layer_stride, s[S_W2] - g->scratch.addr, sizeof(float) * (VkDeviceSize)NA};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c1);
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c2);
        barrier(g);
    }
    group(g, 1);
    if (run_sh) {
        mm(g, &G->sh_gate, s[S_X], D, s[S_GUS], 2 * SI, T, 0, 0, 1);
        mm(g, &G->sh_up, s[S_X], D, s[S_GUS] + 4 * (Addr)SI, 2 * SI, T, 0, 0, 1);
    }
    if (nhit) mm(g, &g->pgu, s[S_X], D, s[S_GU], 2 * MI, NA, s[S_IDX2], 2 * MI, K);
    group(g, 0);
    group(g, 1);
    if (run_sh) { PcEw f = {0}; f.op = act_op; f.a = s[S_HSS]; f.b = s[S_GUS]; f.count = T * SI; f.n = SI; f.as = SI; f.bs = 2 * SI; ew(g, f); }
    if (nhit) { PcEw e = {0}; e.op = act_op; e.a = s[S_HS]; e.b = s[S_GU]; e.count = NA * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; ew(g, e); }
    group(g, 0);
    if (nhit && !L->ex_tier && (L->had_mask & HAD_BIT_EX_HOT_DN) && L->had_block && (MI % (int)L->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = NA * MI; he.n = he.as = he.bs = MI;
        he.k = (int)L->had_block; he.hc = (int)had_role_seed(L->had_seed, layer, HAD_BIT_EX_HOT_DN);
        he.f = had_scale_for_block((int)L->had_block);
        ew(g, he);
    }
    if (dp4a_active(g) && run_sh && nhit && (T < g->coop_min || !g->has_coop) &&
        dp4a_mat_ok_t(&G->sh_down, T, 0) && dp4a_mat_ok_t(&g->pdn, NA, s[S_IDX2]) && D >= 512 && !(D & 15)) {
        q8act_prep_begin(g);
        q8act_prep_add(g, s[S_HSS], SI, T, SI);
        q8act_prep_add(g, s[S_HS], MI, NA, MI);
        q8act_prep_end(g);
    }
    group(g, 1);
    if (run_sh) mm(g, &G->sh_down, s[S_HSS], SI, s[S_DSS], D, T, 0, 0, 1);
    if (nhit) mm(g, &g->pdn, s[S_HS], MI, s[S_DS], D, NA, s[S_IDX2], D, 1);
    group(g, 0);
    PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = nhit ? s[S_W2] : s[S_TOPW]; cb.d = (run_sh && G->shared_gate.rows) ? s[S_SG] : 0; cb.e = run_sh ? s[S_DSS] : 0;
    cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = nhit ? K : 0;
    ew(g, cb);
    if (!nmiss) { if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh); return; }   /* everything ran on the GPU: no wait, the next layer continues in the same command buffer */
    if (cmd_submit(g)) return;
    t0 = now_sec();
    m->experts(m->user, L, T, m->X, m->topi, m->topw, nhit ? cpu : NULL, m->Y);
    memcpy(g->io.map + g->io_cp_off, m->Y, sizeof(float) * (size_t)T * D);
    double t1 = now_sec();
    g->t_cpu += t1 - t0;
    if (cmd_wait(g)) return;
    g->t_wait += now_sec() - t1;
    if (g->ec_prof && T <= 8) {
        g->ec_tcpu += t1 - t0; g->ec_tw2 += now_sec() - t1;
        if (G->cacheable) { int c = npq > 0; g->ec_hc[c][g->ec_cur] += t1 - t0; g->ec_hw[c][g->ec_cur] += now_sec() - t1; g->ec_hn[c][g->ec_cur]++; }
    }
    /* part 3: add the CPU's experts */
    if (cmd_begin(g)) return;
    VkBufferCopy cp = {g->io_cp_off, s[S_CPUP] - g->scratch.addr, sizeof(float) * (VkDeviceSize)T * D};
    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp);
    barrier(g);
    PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_CPUP]; ad.count = T * D; ad.n = D; ad.as = D; ad.bs = D; ad.hc = 1;
    ew(g, ad);
    if (gemma_moe) gemma_moe_finish(g, m, G, T, has_sh);
}

static void df_tap(Gpu *g, GpuGraph *m, Addr src, int slot, int T);
static void head_check(Gpu *g, GpuGraph *m, int T);
static void head_host(Gpu *g, int replay);
static void head_cmds(Gpu *g, GpuGraph *m, int T);
static void head_collect(Gpu *g, GpuGraph *m);
/* ------------------------------------------------------------------ M1.1: O(1) 3-zone Virtual / NVMe-Paged KV Cache */
static void vkv_decode_k(int kvt, const uint8_t *row, int hd, int kvh, float *out) {
    if (kvt == 0) {
        const uint16_t *h = (const uint16_t *)row;
        for (int d = 0; d < hd; d++) out[d] = f16_to_f32(h[d]);
    } else if (kvt == 1 || kvt == KV_Q8_HAD) {
        int nb = hd / 32;
        const uint16_t *sc = (const uint16_t *)row;
        const int8_t *q = (const int8_t *)(row + (size_t)nb * 2);
        for (int b = 0; b < nb; b++) {
            float s = f16_to_f32(sc[b]);
            for (int i = 0; i < 32; i++) out[b * 32 + i] = s * (float)q[b * 32 + i];
        }
        if (kvt == KV_Q8_HAD) had_inverse_row(out, hd, 64, kv_biphasic_seed(kvh));
    } else {
        int nb = hd / 32;
        const uint16_t *dm = (const uint16_t *)row;
        const uint8_t *q = row + (size_t)nb * 4;
        for (int b = 0; b < nb; b++) {
            float s = f16_to_f32(dm[2 * b]), mn = f16_to_f32(dm[2 * b + 1]);
            for (int i = 0; i < 16; i++) {
                uint8_t by = q[b * 16 + i];
                out[b * 32 + i] = (float)(by & 15u) * s + mn;
                out[b * 32 + 16 + i] = (float)(by >> 4) * s + mn;
            }
        }
    }
}
static int vkv_ensure_stage(Gpu *g, VkDeviceSize need) {
    if (need < (4ull << 20)) need = 4ull << 20;
    if (g->vkv_stage.buf && g->vkv_stage.map && g->vkv_stage.size >= need) return 0;
    buf_free(g, &g->vkv_stage);
    if (buf_create(g, GPU_MEM_STAGING, &g->vkv_stage, need, 1) || !g->vkv_stage.map) {
        buf_free(g, &g->vkv_stage);
        return -1;
    }
    return 0;
}
static int vkv_open_file(Gpu *g, GLayer *G, int l) {
    if (G->vkv_file_open) return 0;
    const char *dir = g->vkv_dir[0] ? g->vkv_dir : getenv("TEMP");
    if (!dir || !*dir) dir = getenv("TMP");
    if (!dir || !*dir) dir = ".";
    make_dirs(dir);
    char path[1200];
#ifdef _WIN32
    unsigned long pid = (unsigned long)GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    snprintf(path, sizeof path, "%s/vkv_%lu_%p_L%d.bin", dir, pid, (void *)g, l);
    if (kv_file_open(&G->vkv_file, path)) return -1;
    G->vkv_file_open = 1;
    return 0;
}

/* ---- Wave C3.1: Tier-2 Host RAM Block Pool + Tier-3 Async NVMe Background Writer ---- */
typedef struct {
    int layer, pg;
    uint64_t tick;
    size_t bytes;
    uint8_t *data;
    int dirty, on_nvme;
} VkvRamSlot;

#define VKV_ASYNC_QCAP 256
typedef struct {
    int layer, pg;
    uint64_t foff;
    size_t bytes;
    uint8_t *buf;
} VkvIoJob;

typedef struct {
    Gpu *g;
    VkvIoJob q[VKV_ASYNC_QCAP];
    int head, tail, count, busy, stop, started, io_err;
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_work, cv_idle;
    HANDLE th;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv_work, cv_idle;
    pthread_t th;
#endif
} VkvAsyncMgr;

#ifdef _WIN32
static DWORD WINAPI vkv_async_thread(LPVOID arg)
#else
static void *vkv_async_thread(void *arg)
#endif
{
    VkvAsyncMgr *m = (VkvAsyncMgr *)arg;
    for (;;) {
#ifdef _WIN32
        EnterCriticalSection(&m->mu);
        while (m->count == 0 && !m->stop) SleepConditionVariableCS(&m->cv_work, &m->mu, INFINITE);
        if (m->count == 0 && m->stop) { LeaveCriticalSection(&m->mu); break; }
        VkvIoJob job = m->q[m->head];
        m->head = (m->head + 1) % VKV_ASYNC_QCAP;
        m->count--;
        m->busy = 1;
        LeaveCriticalSection(&m->mu);
#else
        pthread_mutex_lock(&m->mu);
        while (m->count == 0 && !m->stop) pthread_cond_wait(&m->cv_work, &m->mu);
        if (m->count == 0 && m->stop) { pthread_mutex_unlock(&m->mu); break; }
        VkvIoJob job = m->q[m->head];
        m->head = (m->head + 1) % VKV_ASYNC_QCAP;
        m->count--;
        m->busy = 1;
        pthread_mutex_unlock(&m->mu);
#endif
        int err = 0;
        if (job.layer >= 0 && job.layer < MAX_LAYERS && m->g->L[job.layer].vkv_file_open && job.buf) {
            err = kv_file_write(&m->g->L[job.layer].vkv_file, job.buf, job.foff, job.bytes);
        }
        free(job.buf);
#ifdef _WIN32
        EnterCriticalSection(&m->mu);
        if (err) m->io_err = 1;
        else m->g->vkv_async_writes++;
        m->busy = 0;
        if (m->count == 0) WakeAllConditionVariable(&m->cv_idle);
        LeaveCriticalSection(&m->mu);
#else
        pthread_mutex_lock(&m->mu);
        if (err) m->io_err = 1;
        else m->g->vkv_async_writes++;
        m->busy = 0;
        if (m->count == 0) pthread_cond_broadcast(&m->cv_idle);
        pthread_mutex_unlock(&m->mu);
#endif
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static VkvAsyncMgr *vkv_async_ensure(Gpu *g) {
    if (!g || !g->vkv_async_on) return NULL;
    if (g->vkv_io_mgr) return (VkvAsyncMgr *)g->vkv_io_mgr;
    VkvAsyncMgr *m = (VkvAsyncMgr *)calloc(1, sizeof *m);
    if (!m) return NULL;
    m->g = g;
#ifdef _WIN32
    InitializeCriticalSection(&m->mu);
    InitializeConditionVariable(&m->cv_work);
    InitializeConditionVariable(&m->cv_idle);
    m->th = CreateThread(NULL, 0, vkv_async_thread, m, 0, NULL);
    if (!m->th) { DeleteCriticalSection(&m->mu); free(m); return NULL; }
#else
    pthread_mutex_init(&m->mu, NULL);
    pthread_cond_init(&m->cv_work, NULL);
    pthread_cond_init(&m->cv_idle, NULL);
    if (pthread_create(&m->th, NULL, vkv_async_thread, m) != 0) {
        pthread_mutex_destroy(&m->mu); pthread_cond_destroy(&m->cv_work); pthread_cond_destroy(&m->cv_idle);
        free(m); return NULL;
    }
#endif
    m->started = 1;
    g->vkv_io_mgr = m;
    return m;
}

static int vkv_nvme_flush(Gpu *g) {
    VkvAsyncMgr *m = g ? (VkvAsyncMgr *)g->vkv_io_mgr : NULL;
    if (!m || !m->started) return 0;
    int err = 0;
#ifdef _WIN32
    EnterCriticalSection(&m->mu);
    while (m->count > 0 || m->busy) SleepConditionVariableCS(&m->cv_idle, &m->mu, INFINITE);
    err = m->io_err;
    LeaveCriticalSection(&m->mu);
#else
    pthread_mutex_lock(&m->mu);
    while (m->count > 0 || m->busy) pthread_cond_wait(&m->cv_idle, &m->mu);
    err = m->io_err;
    pthread_mutex_unlock(&m->mu);
#endif
    VkvRamSlot *slots = (VkvRamSlot *)g->vkv_ram_slots;
    for (int i = 0; i < g->vkv_ram_n; i++) {
        if (slots[i].pg >= 4 && slots[i].dirty) { slots[i].dirty = 0; slots[i].on_nvme = 1; }
    }
    return err ? -1 : 0;
}

static int vkv_nvme_enqueue(Gpu *g, GLayer *G, int l, int pg, const uint8_t *pbuf, size_t page_bytes) {
    if (vkv_open_file(g, G, l) != 0) return -1;
    uint64_t foff = (uint64_t)(pg - 4) * (uint64_t)page_bytes;
    VkvAsyncMgr *m = vkv_async_ensure(g);
    if (!m) {
        if (kv_file_write(&G->vkv_file, pbuf, foff, page_bytes) != 0) return -1;
        g->vkv_async_writes++;
        return 0;
    }
    uint8_t *copy = (uint8_t *)malloc(page_bytes);
    if (!copy) {
        if (vkv_nvme_flush(g) != 0) return -1;
        if (kv_file_write(&G->vkv_file, pbuf, foff, page_bytes) != 0) return -1;
        g->vkv_async_writes++;
        return 0;
    }
    memcpy(copy, pbuf, page_bytes);
#ifdef _WIN32
    EnterCriticalSection(&m->mu);
    while (m->count >= VKV_ASYNC_QCAP) SleepConditionVariableCS(&m->cv_idle, &m->mu, INFINITE);
    m->q[m->tail] = (VkvIoJob){ l, pg, foff, page_bytes, copy };
    m->tail = (m->tail + 1) % VKV_ASYNC_QCAP;
    m->count++;
    WakeConditionVariable(&m->cv_work);
    LeaveCriticalSection(&m->mu);
#else
    pthread_mutex_lock(&m->mu);
    while (m->count >= VKV_ASYNC_QCAP) pthread_cond_wait(&m->cv_idle, &m->mu);
    m->q[m->tail] = (VkvIoJob){ l, pg, foff, page_bytes, copy };
    m->tail = (m->tail + 1) % VKV_ASYNC_QCAP;
    m->count++;
    pthread_cond_signal(&m->cv_work);
    pthread_mutex_unlock(&m->mu);
#endif
    return 0;
}

void vkv_tier_free_impl(Gpu *g) {
    if (!g) return;
    VkvAsyncMgr *m = (VkvAsyncMgr *)g->vkv_io_mgr;
    if (m) {
        if (m->started) {
#ifdef _WIN32
            EnterCriticalSection(&m->mu);
            m->stop = 1;
            WakeAllConditionVariable(&m->cv_work);
            LeaveCriticalSection(&m->mu);
            WaitForSingleObject(m->th, INFINITE);
            CloseHandle(m->th);
            DeleteCriticalSection(&m->mu);
#else
            pthread_mutex_lock(&m->mu);
            m->stop = 1;
            pthread_cond_broadcast(&m->cv_work);
            pthread_mutex_unlock(&m->mu);
            pthread_join(m->th, NULL);
            pthread_mutex_destroy(&m->mu);
            pthread_cond_destroy(&m->cv_work);
            pthread_cond_destroy(&m->cv_idle);
#endif
        }
        free(m);
        g->vkv_io_mgr = NULL;
    }
    VkvRamSlot *slots = (VkvRamSlot *)g->vkv_ram_slots;
    if (slots) {
        for (int i = 0; i < g->vkv_ram_n; i++) free(slots[i].data);
        free(slots);
        g->vkv_ram_slots = NULL;
    }
    g->vkv_ram_n = g->vkv_ram_cap = 0;
    g->vkv_ram_used_bytes = 0;
}

static void vkv_tier_reset_layer(Gpu *g, int l) {
    if (!g || l < 0 || l >= MAX_LAYERS) return;
    vkv_nvme_flush(g);
    GLayer *G = &g->L[l];
    VkvRamSlot *slots = (VkvRamSlot *)g->vkv_ram_slots;
    if (G->vkv_ram_idx) {
        for (int i = 0; i < G->vkv_ram_idx_cap; i++) {
            int si = G->vkv_ram_idx[i];
            if (si >= 0 && si < g->vkv_ram_n && slots) {
                slots[si].layer = -1; slots[si].pg = -1; slots[si].dirty = 0; slots[si].on_nvme = 0;
            }
            G->vkv_ram_idx[i] = -1;
        }
    }
    if (G->vkv_file_open) kv_file_reset(&G->vkv_file);
}

static int vkv_ensure_ram_idx(GLayer *G, int idx) {
    if (idx < G->vkv_ram_idx_cap) return 0;
    int ncap = G->vkv_ram_idx_cap ? G->vkv_ram_idx_cap * 2 : 256;
    while (ncap <= idx) ncap *= 2;
    int *ni = (int *)realloc(G->vkv_ram_idx, (size_t)ncap * sizeof(int));
    if (!ni) return -1;
    for (int i = G->vkv_ram_idx_cap; i < ncap; i++) ni[i] = -1;
    G->vkv_ram_idx = ni;
    G->vkv_ram_idx_cap = ncap;
    return 0;
}

static int vkv_compute_box(GLayer *G, const Layer *L, int kvt, int pg, const uint8_t *k_half) {
    int nkv = L->nkv, hd = L->hd;
    size_t row = (size_t)nkv * (size_t)L->kv_row;
    int need_cap = pg - 4 + 1;
    if (need_cap > G->vkv_box_cap) {
        int ncap = G->vkv_box_cap ? G->vkv_box_cap * 2 : 256;
        while (ncap < need_cap) ncap *= 2;
        uint16_t *nb = (uint16_t *)realloc(G->vkv_box, (size_t)ncap * 2 * (size_t)nkv * (size_t)hd * sizeof(uint16_t));
        if (!nb) return -1;
        G->vkv_box = nb; G->vkv_box_cap = ncap;
    }
    float kdec[512];
    uint16_t *bmin = G->vkv_box + (size_t)(pg - 4) * 2 * (size_t)nkv * (size_t)hd;
    uint16_t *bmax = bmin + (size_t)nkv * (size_t)hd;
    for (int h = 0; h < nkv; h++) {
        float mn[512], mx[512];
        for (int d = 0; d < hd; d++) { mn[d] = 1e30f; mx[d] = -1e30f; }
        for (int t = 0; t < 16; t++) {
            vkv_decode_k(kvt, k_half + (size_t)t * row + (size_t)h * (size_t)L->kv_row, hd, h, kdec);
            for (int d = 0; d < hd; d++) {
                if (kdec[d] < mn[d]) mn[d] = kdec[d];
                if (kdec[d] > mx[d]) mx[d] = kdec[d];
            }
        }
        for (int d = 0; d < hd; d++) {
            bmin[(size_t)h * (size_t)hd + (size_t)d] = f32_to_f16(mn[d]);
            bmax[(size_t)h * (size_t)hd + (size_t)d] = f32_to_f16(mx[d]);
        }
    }
    return 0;
}

static int vkv_tier_store(Gpu *g, GLayer *G, int l, int pg, const uint8_t *pbuf, size_t page_bytes) {
    g->vkv_spills++;
    if (g->vkv_ram_cap_bytes < page_bytes) {
        if (vkv_open_file(g, G, l) != 0) return -1;
        uint64_t foff = (uint64_t)(pg - 4) * (uint64_t)page_bytes;
        if (kv_file_write(&G->vkv_file, pbuf, foff, page_bytes) != 0) return -1;
        g->vkv_async_writes++;
        return 0;
    }
    int cidx = pg - 4;
    if (vkv_ensure_ram_idx(G, cidx) != 0) return -1;
    VkvRamSlot *slots = (VkvRamSlot *)g->vkv_ram_slots;
    int si = G->vkv_ram_idx[cidx];
    if (si < 0) {
        for (int i = 0; i < g->vkv_ram_n; i++) {
            if (slots[i].pg < 0 && slots[i].bytes == page_bytes) { si = i; break; }
        }
    }
    if (si < 0 && g->vkv_ram_used_bytes + page_bytes <= g->vkv_ram_cap_bytes) {
        if (g->vkv_ram_n >= g->vkv_ram_cap) {
            int ncap = g->vkv_ram_cap ? g->vkv_ram_cap * 2 : 128;
            VkvRamSlot *ns = (VkvRamSlot *)realloc(slots, (size_t)ncap * sizeof(VkvRamSlot));
            if (!ns) return -1;
            slots = ns; g->vkv_ram_slots = slots; g->vkv_ram_cap = ncap;
        }
        uint8_t *buf = (uint8_t *)malloc(page_bytes);
        if (!buf) return -1;
        si = g->vkv_ram_n++;
        slots[si] = (VkvRamSlot){ -1, -1, 0, page_bytes, buf, 0, 0 };
        g->vkv_ram_used_bytes += page_bytes;
    }
    if (si < 0) {
        /* Evict LRU clean Tier-2 RAM slot; flush async NVMe queue if all slots are still dirty */
        for (int pass = 0; pass < 2 && si < 0; pass++) {
            if (pass == 1 && vkv_nvme_flush(g) != 0) return -1;
            for (int i = 0; i < g->vkv_ram_n; i++) {
                if (slots[i].pg >= 4 && slots[i].dirty && pass == 0) continue;
                if (si < 0 || slots[i].tick < slots[si].tick) si = i;
            }
        }
        if (si < 0) return -1;
        if (slots[si].layer >= 0 && slots[si].pg >= 4) {
            GLayer *OV = &g->L[slots[si].layer];
            int oc = slots[si].pg - 4;
            if (oc >= 0 && oc < OV->vkv_ram_idx_cap && OV->vkv_ram_idx[oc] == si) OV->vkv_ram_idx[oc] = -1;
        }
        if (slots[si].bytes != page_bytes) {
            uint8_t *nb = (uint8_t *)realloc(slots[si].data, page_bytes);
            if (!nb) return -1;
            g->vkv_ram_used_bytes = g->vkv_ram_used_bytes - slots[si].bytes + page_bytes;
            slots[si].data = nb; slots[si].bytes = page_bytes;
        }
    }
    memcpy(slots[si].data, pbuf, page_bytes);
    slots[si].layer = l; slots[si].pg = pg;
    slots[si].tick = ++g->vkv_ram_clock;
    slots[si].dirty = 1; slots[si].on_nvme = 0;
    G->vkv_ram_idx[cidx] = si;
    if (vkv_nvme_enqueue(g, G, l, pg, pbuf, page_bytes) != 0) return -1;
    return 0;
}

static int vkv_tier_read_half(Gpu *g, GLayer *G, int l, int pg, int kv, uint8_t *dst, size_t half) {
    int cidx = pg - 4;
    if (cidx >= 0 && cidx < G->vkv_ram_idx_cap && G->vkv_ram_idx[cidx] >= 0) {
        VkvRamSlot *slots = (VkvRamSlot *)g->vkv_ram_slots;
        int si = G->vkv_ram_idx[cidx];
        if (slots && si < g->vkv_ram_n && slots[si].layer == l && slots[si].pg == pg && slots[si].bytes >= 2 * half) {
            memcpy(dst, slots[si].data + (kv ? half : 0), half);
            slots[si].tick = ++g->vkv_ram_clock;
            g->vkv_ram_hits++;
            return 0;
        }
    }
    if (vkv_nvme_flush(g) != 0) return -1;
    if (!G->vkv_file_open) return -1;
    uint64_t foff = (uint64_t)(pg - 4) * (uint64_t)(2 * half) + (kv ? (uint64_t)half : 0ull);
    if (kv_file_read(&G->vkv_file, dst, foff, half) != 0) return -1;
    g->vkv_nvme_hits++;
    return 0;
}

/* Wave C3.1: composable truncation / speculative rollback across 3-tier virtual KV */
int gpu_vkv_truncate(Gpu *g, GpuGraph *m, int pos) {
    if (!g || !m || !g->vkv_on || gpu_failed(g)) return 0;
    int any_active = 0;
    int hbase = g->vkv_hot_base, hcap = g->vkv_hot_cap;
    for (int l = g->first; l < g->last; l++) {
        GLayer *G = &g->L[l];
        const Layer *L = &m->layers[l];
        if (!G->on || !G->vkv_on) continue;
        G->vkv_ret_valid = 0;
        G->vkv_ret_n = 0;
        G->vkv_nret_pgs = 0;
        if (G->vkv_evicted_pg > 4 && pos < G->vkv_hot_start) {
            int new_hot_start = (pos <= 64 + hcap) ? 64 : (((pos - hcap + 15) / 16) * 16);
            if (new_hot_start < 64) new_hot_start = 64;
            int new_pg = new_hot_start / 16;
            int max_pg = (pos + 15) / 16;
            if (max_pg > G->vkv_evicted_pg) max_pg = G->vkv_evicted_pg;
            int nrel = max_pg > new_pg ? (max_pg - new_pg) : 0;
            if (nrel > 0) {
                VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
                VkDeviceSize half = 16 * row;
                VkDeviceSize need = (VkDeviceSize)nrel * 2 * half;
                if (vkv_ensure_stage(g, need)) return -1;
                VkDeviceSize off = 0;
                for (int pg = new_pg; pg < max_pg; pg++) {
                    if (vkv_tier_read_half(g, G, l, pg, 0, g->vkv_stage.map + off, (size_t)half) != 0 ||
                        vkv_tier_read_half(g, G, l, pg, 1, g->vkv_stage.map + off + half, (size_t)half) != 0)
                        return -1;
                    off += 2 * half;
                }
                if (cmd_begin(g)) return -1;
                VkDeviceSize vc_off = G->vc - G->kvbuf.addr;
                off = 0;
                for (int pg = new_pg; pg < max_pg; pg++) {
                    int phys_p0 = hbase + ((16 * pg) % hcap);
                    VkBufferCopy cp[2] = {
                        {off, (VkDeviceSize)phys_p0 * row, half},
                        {off + half, vc_off + (VkDeviceSize)phys_p0 * row, half}
                    };
                    record_io_copy(g, 1, g->vkv_stage.buf, G->kvbuf.buf, 2, cp);
                    off += 2 * half;
                }
                if (cmd_submit_wait(g)) return -1;
            }
            G->vkv_evicted_pg = new_pg;
            G->vkv_hot_start = new_hot_start;
        }
        if (G->vkv_evicted_pg > 4) any_active = 1;
    }
    g->vkv_active = any_active;
    rep_clear(g);
    return 0;
}
typedef struct { int pg; float sc; } VkvCand;
static int cmp_vkv_cand_desc(const void *a, const void *b) {
    float x = ((const VkvCand *)a)->sc, y = ((const VkvCand *)b)->sc;
    return (x < y) - (x > y);
}
static int cmp_int_asc(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static void vkv_step_prepare(Gpu *g, GpuGraph *m, int first, int last, int T) {
    if (!g->vkv_on || gpu_failed(g)) return;
    g->vkv_upload_pending = 0;
    if (g->reset_pending) {
        for (int l = first; l < last; l++) {
            GLayer *G = &g->L[l];
            if (!G->on || !G->vkv_on) continue;
            G->vkv_evicted_pg = 4; G->vkv_hot_start = 64; G->vkv_ret_n = 0;
            G->vkv_ret_valid = 0; G->vkv_ret_age = 0; G->vkv_nret_pgs = 0;
            G->vkv_q_captured = 0; G->vkv_upload_n = 0;
            vkv_tier_reset_layer(g, l);
        }
        g->vkv_active = 0;
    }
    /* 1. Spill evicted 16-token pages before qkprep overwrites them in the hot ring. */
    int end_pos = m->slot0 + T;
    if (end_pos > 64 + g->vkv_hot_cap) {
        int need_hot_start = ((end_pos - g->vkv_hot_cap + 15) / 16) * 16;
        if (need_hot_start < 64) need_hot_start = 64;
        int target_pg = need_hot_start / 16;
        VkDeviceSize spill_bytes = 0;
        for (int l = first; l < last; l++) {
            GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
            if (!G->on || !G->vkv_on || G->vkv_evicted_pg >= target_pg) continue;
            int npg = target_pg - G->vkv_evicted_pg;
            spill_bytes += (VkDeviceSize)npg * 2 * 16 * (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
        }
        if (spill_bytes > 0) {
            if (vkv_ensure_stage(g, spill_bytes)) { gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "virtual KV spill staging"); return; }
            if (cmd_begin(g)) return;
            VkDeviceSize off = 0;
            for (int l = first; l < last; l++) {
                GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
                if (!G->on || !G->vkv_on || G->vkv_evicted_pg >= target_pg) continue;
                VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
                VkDeviceSize half = 16 * row;
                VkDeviceSize vc_off = G->vc - G->kvbuf.addr;
                for (int pg = G->vkv_evicted_pg; pg < target_pg; pg++) {
                    int phys_p0 = g->vkv_hot_base + ((16 * pg) % g->vkv_hot_cap);
                    VkBufferCopy cp[2] = {
                        {(VkDeviceSize)phys_p0 * row, off, half},
                        {vc_off + (VkDeviceSize)phys_p0 * row, off + half, half}
                    };
                    record_io_copy(g, 0, G->kvbuf.buf, g->vkv_stage.buf, 2, cp);
                    off += 2 * half;
                }
            }
            if (cmd_submit_wait(g)) return;
            off = 0;
            for (int l = first; l < last; l++) {
                GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
                if (!G->on || !G->vkv_on || G->vkv_evicted_pg >= target_pg) continue;
                VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
                VkDeviceSize half = 16 * row;
                for (int pg = G->vkv_evicted_pg; pg < target_pg; pg++) {
                    const uint8_t *pbuf = g->vkv_stage.map + off;
                    if (vkv_tier_store(g, G, l, pg, pbuf, (size_t)(2 * half)) != 0) {
                        gpu_fault(g, VK_ERROR_UNKNOWN, "virtual KV 3-tier spill"); return;
                    }
                    if (vkv_compute_box(G, L, m->kvt, pg, pbuf) != 0) {
                        gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "virtual KV DC-Box"); return;
                    }
                    off += 2 * half;
                }
                G->vkv_evicted_pg = target_pg;
                G->vkv_hot_start = need_hot_start;
                G->vkv_ret_valid = 0;
            }
            g->vkv_active = 1;
            rep_clear(g);
        }
    }
    /* 2. Retrieve top cold pages into [64 .. 64 + ret_n) (staged into vkv_stage, uploaded in run_pre with 0 extra submits). */
    int max_ret_pgs = g->vkv_ret_cap / 16;
    if (max_ret_pgs <= 0) return;
    int refresh_iv = g->vkv_refresh > 0 ? g->vkv_refresh : 8;
    VkDeviceSize up_bytes = 0;
    for (int l = first; l < last; l++) {
        GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
        if (!G->on || !G->vkv_on || G->vkv_evicted_pg <= 4) continue;
        int do_ref = !G->vkv_ret_valid || (G->vkv_ret_age == 0);
        if (do_ref) {
            int ncold = G->vkv_evicted_pg - 4;
            int nsel = ncold < max_ret_pgs ? ncold : max_ret_pgs;
            up_bytes += (VkDeviceSize)nsel * 2 * 16 * (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
        }
    }
    if (!up_bytes) {
        for (int l = first; l < last; l++) {
            GLayer *G = &g->L[l];
            if (G->on && G->vkv_on && G->vkv_evicted_pg > 4) G->vkv_ret_age = (G->vkv_ret_age + 1) % refresh_iv;
        }
        return;
    }
    if (vkv_ensure_stage(g, up_bytes)) { gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "virtual KV retrieve staging"); return; }
    VkDeviceSize off = 0;
    int nh = m->c[C_HEADS], ratio = m->c[C_IDX_RATIO] > 0 ? m->c[C_IDX_RATIO] : 1, maxg = maxg_of(m);
    for (int l = first; l < last; l++) {
        GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
        if (!G->on || !G->vkv_on || G->vkv_evicted_pg <= 4) continue;
        int do_ref = !G->vkv_ret_valid || (G->vkv_ret_age == 0);
        G->vkv_ret_age = (G->vkv_ret_age + 1) % refresh_iv;
        if (!do_ref) continue;
        int ncold = G->vkv_evicted_pg - 4;
        int nsel = ncold < max_ret_pgs ? ncold : max_ret_pgs;
        if (!G->vkv_ret_pgs) {
            G->vkv_ret_pgs = (int *)malloc(sizeof(int) * (size_t)max_ret_pgs);
            if (!G->vkv_ret_pgs) { gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "virtual KV page list"); return; }
        }
        if (ncold <= max_ret_pgs) {
            for (int i = 0; i < nsel; i++) G->vkv_ret_pgs[i] = 4 + i;
        } else if (T > SPEC_MAX + 1 || !G->vkv_q_captured || !g->io_vkv_q_stride) {
            /* Prefill chunk or no previous-step Q yet: keep the most recent cold pages */
            int start_pg = G->vkv_evicted_pg - nsel;
            for (int i = 0; i < nsel; i++) G->vkv_ret_pgs[i] = start_pg + i;
        } else {
            /* HorizonKV DC-Box (UB + Midpoint) + right-neighbor expansion + QSAIndexer bonus */
            VkvCand *cands = (VkvCand *)malloc(sizeof(VkvCand) * (size_t)ncold);
            uint8_t *picked = (uint8_t *)calloc((size_t)ncold, 1);
            if (!cands || !picked) { free(cands); free(picked); gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "virtual KV score"); return; }
            const float *qlast = (const float *)(g->io.map + g->io_vkv_q_off + (size_t)G->vkv_idx * g->io_vkv_q_stride);
            const int32_t *fl = (L->has_idx && g->io_vkv_fl_stride) ?
                (const int32_t *)(g->io.map + g->io_vkv_fl_off + (size_t)G->vkv_idx * g->io_vkv_fl_stride) : NULL;
            int nkv = L->nkv, hd = L->hd, grp = nh / nkv;
            for (int c = 0; c < ncold; c++) {
                int pg = 4 + c;
                float best = -1e30f;
                const uint16_t *bmin = G->vkv_box + (size_t)c * 2 * (size_t)nkv * (size_t)hd;
                const uint16_t *bmax = bmin + (size_t)nkv * (size_t)hd;
                for (int qh = 0; qh < nh; qh++) {
                    int kvh = qh / grp;
                    const float *qv = qlast + (size_t)qh * (size_t)hd;
                    const uint16_t *mn = bmin + (size_t)kvh * (size_t)hd;
                    const uint16_t *mx = bmax + (size_t)kvh * (size_t)hd;
                    float ub = 0.0f, mid = 0.0f;
                    for (int d = 0; d < hd; d++) {
                        float qd = qv[d], lo = f16_to_f32(mn[d]), hi = f16_to_f32(mx[d]);
                        ub += qd >= 0.0f ? qd * hi : qd * lo;
                        mid += qd * 0.5f * (lo + hi);
                    }
                    float sc = 0.5f * (ub + mid);
                    if (sc > best) best = sc;
                }
                if (fl) {
                    int b0 = (16 * pg) / ratio, b1 = (16 * pg + 15) / ratio;
                    if (b1 >= maxg) b1 = maxg - 1;
                    for (int bi = b0; bi <= b1; bi++) if (fl[bi]) { best += 1e6f; break; }
                }
                cands[c].pg = c; cands[c].sc = best;
            }
            qsort(cands, (size_t)ncold, sizeof(VkvCand), cmp_vkv_cand_desc);
            int got = 0, seed = (nsel * 2) / 3;
            if (seed < 1) seed = 1;
            for (int i = 0; i < ncold && got < seed; i++) {
                int c = cands[i].pg;
                if (!picked[c]) { picked[c] = 1; G->vkv_ret_pgs[got++] = 4 + c; }
            }
            /* +1 right-neighbor expansion */
            int cur_got = got;
            for (int i = 0; i < cur_got && got < nsel; i++) {
                int c = (G->vkv_ret_pgs[i] - 4) + 1;
                if (c < ncold && !picked[c]) { picked[c] = 1; G->vkv_ret_pgs[got++] = 4 + c; }
            }
            for (int i = 0; i < ncold && got < nsel; i++) {
                int c = cands[i].pg;
                if (!picked[c]) { picked[c] = 1; G->vkv_ret_pgs[got++] = 4 + c; }
            }
            qsort(G->vkv_ret_pgs, (size_t)got, sizeof(int), cmp_int_asc);
            nsel = got;
            free(cands); free(picked);
        }
        VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
        VkDeviceSize half = 16 * row;
        VkDeviceSize kbytes = (VkDeviceSize)nsel * half;
        uint8_t *kdst = g->vkv_stage.map + off;
        uint8_t *vdst = kdst + kbytes;
        for (int i = 0; i < nsel; i++) {
            int pg = G->vkv_ret_pgs[i];
            if (vkv_tier_read_half(g, G, l, pg, 0, kdst + (size_t)i * (size_t)half, (size_t)half) != 0 ||
                vkv_tier_read_half(g, G, l, pg, 1, vdst + (size_t)i * (size_t)half, (size_t)half) != 0) {
                gpu_fault(g, VK_ERROR_UNKNOWN, "virtual KV 3-tier retrieve read"); return;
            }
        }
        G->vkv_nret_pgs = nsel;
        G->vkv_ret_n = nsel * 16;
        G->vkv_ret_valid = 1;
        G->vkv_stage_off = off;
        G->vkv_upload_n = nsel * 16;
        g->vkv_upload_pending = 1;
        off += 2 * kbytes;
    }
}
static void vkv_record_uploads(Gpu *g, GpuGraph *m, int first, int last) {
    if (!g->vkv_upload_pending) return;
    for (int l = first; l < last; l++) {
        GLayer *G = &g->L[l]; const Layer *L = &m->layers[l];
        if (!G->on || !G->vkv_on || G->vkv_upload_n <= 0) continue;
        VkDeviceSize row = (VkDeviceSize)L->nkv * (VkDeviceSize)L->kv_row;
        VkDeviceSize nbytes = (VkDeviceSize)G->vkv_upload_n * row;
        VkDeviceSize vc_off = G->vc - G->kvbuf.addr;
        VkBufferCopy cp[2] = {
            {G->vkv_stage_off, 64 * row, nbytes},
            {G->vkv_stage_off + nbytes, vc_off + 64 * row, nbytes}
        };
        record_io_copy(g, 1, g->vkv_stage.buf, G->kvbuf.buf, 2, cp);
        G->vkv_upload_n = 0;
    }
    g->vkv_upload_pending = 0;
}

/* host side of a step: pending resets and undos, the hidden state, RoPE positions and per-layer inputs of the new rows */
static void run_pre(Gpu *g, GpuGraph *m, int first, int T) {
    int W = m->W;
    /* pending resets / undo of drafted tokens */
    if (g->reset_pending) {
        for (int l = g->first; l < g->last; l++) {
            GLayer *G = &g->L[l];
            if (!G->on || m->layers[l].full) continue;
            vkCmdFillBuffer(g->cmd, G->sbuf.buf, 0, G->ring_sz + G->S_sz, 0);
        }
        g->reset_pending = 0;
    }
    for (int i = 0; i < g->nrestore; i++) {
        GLayer *G = &g->L[g->restore[i].layer];
        VkBufferCopy c = {G->ring_sz + G->S_sz + (VkDeviceSize)g->restore[i].snap * G->snap_stride, G->ring_sz, G->snap_stride};
        record_buffer_copy(g, &g->evidence.local_recorded, G->sbuf.buf, G->sbuf.buf, 1, &c);
    }
    g->nrestore = 0;
    vkv_record_uploads(g, m, g->first, g->last);
    /* hidden state and RoPE positions of the new rows */
    const Buf *rp_buf = g->ws_lend ? &g->scratch_dec : &g->scratch;
    if (m->nemochonk && m->nc_h) {
        int ns = m->nc_streams > 0 ? m->nc_streams : 3;
        size_t ncb = sizeof(float) * (size_t)T * (size_t)ns * (size_t)m->c[C_HIDDEN];
        memcpy(g->io.map, m->nc_h, ncb);
        if (first > 0 && m->nc_dsa_sel && m->nc_dsa_nsel) {
            int topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
            size_t sel_off = ALIGN(ncb);
            size_t sel_b = sizeof(int) * (size_t)T * (size_t)topk;
            size_t nsel_off = sel_off + ALIGN(sel_b);
            size_t nsel_b = sizeof(int) * (size_t)T;
            memcpy(g->io.map + sel_off, m->nc_dsa_sel, sel_b);
            memcpy(g->io.map + nsel_off, m->nc_dsa_nsel, nsel_b);
            VkBufferCopy c1[3] = {
                {0, g->s[S_NCH] - g->scratch.addr, (VkDeviceSize)ncb},
                {sel_off, g->s[S_NC_SEL] - g->scratch.addr, (VkDeviceSize)sel_b},
                {nsel_off, g->s[S_NC_NSEL] - g->scratch.addr, (VkDeviceSize)nsel_b}
            };
            record_io_copy(g, 1, g->io.buf, g->scratch.buf, 3, c1);
        } else {
            VkBufferCopy c1 = {0, g->s[S_NCH] - g->scratch.addr, (VkDeviceSize)ncb};
            record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c1);
        }
    } else {
        memcpy(g->io.map, m->H, sizeof(float) * (size_t)T * W);
        VkBufferCopy c1 = {0, g->s[S_H] - g->scratch.addr, sizeof(float) * (VkDeviceSize)T * W};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c1);
    }
    if (m->batch_decode && m->batch_meta) {
        size_t nb = sizeof(int32_t) * 4u * (size_t)T;
        memcpy(g->io.map + g->io_rp_off, m->batch_meta, nb);
        VkBufferCopy c2 = {g->io_rp_off, g->s[S_RP] - rp_buf->addr, nb};
        record_io_copy(g, 1, g->io.buf, rp_buf->buf, 1, &c2);
    } else {
        memcpy(g->io.map + g->io_rp_off, m->rp + 3 * m->slot0, sizeof(int) * 3 * (size_t)T);
        VkBufferCopy c2 = {g->io_rp_off, g->s[S_RP] - rp_buf->addr + 12 * (VkDeviceSize)m->slot0, 12 * (VkDeviceSize)T};
        record_io_copy(g, 1, g->io.buf, rp_buf->buf, 1, &c2);
    }
    if (m->gple_dim && !g->skip_pli) {   /* Gemma 4 E-models: the per-layer inputs of these rows (computed on the CPU) */
        size_t nb = sizeof(float) * (size_t)T * m->c[C_LAYERS] * m->gple_dim;
        memcpy(g->io.map + g->io_pli_off, m->PLI, nb);
        VkBufferCopy c4 = {g->io_pli_off, g->s[S_PLI] - g->scratch.addr, nb};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c4);
    }
    if (g->self_draft && g->self_pool_dirty && g->self_pool_bytes > 0) {
        VkDeviceSize po = (VkDeviceSize)m->c[C_HIDDEN] * 4u;
        VkBufferCopy cp_pool = {g->io_cp_off + po, g->s[S_CPUP] - g->scratch.addr + po, g->self_pool_bytes};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp_pool);
        g->self_pool_dirty = 0;
    }
}
static void residual_input(Gpu *g,const GpuGraph *m,Addr gamma,Addr pre_gamma) {
    struct { Addr h,y,w,x; uint32_t n4; float eps; Addr pre_gamma; } pc =
        {g->s[S_H],g->s[S_Y],gamma,g->s[S_X],(uint32_t)m->W/4,m->eps,pre_gamma};
    g->recorded_decode|=16;
    dispatch(g,PL_RESNORM,&pc,sizeof pc,1,1);
}
/* the layers and the output head; ends with the hidden state copied to the io buffer */
typedef struct {
    Addr qkv, ba, z, core, S, a_neg, dtb, gnorm;
    int32_t nh, dk, dv, nupd, T, CD;
    float eps, beta_scale;
} PcGdp;
_Static_assert(sizeof(PcGdp) == 96 && sizeof(PcGdp) <= 128, "PcGdp exceeds 128B push constant limit");

typedef struct {
    Addr a, b, c, d, e, f_ptr;
    int32_t op, count, n, m1, m2, m3, m4, m5;
    float s0, s1;
} PcNc;
_Static_assert(sizeof(PcNc) == 88 && sizeof(PcNc) <= 128, "PcNc exceeds 128B push constant limit");

static void nc_op(Gpu *g, PcNc p, uint32_t gx, uint32_t gy) {
    dispatch(g, PL_NC_OPS, &p, sizeof p, gx, gy);
}

static void nc_layer_gpu(Gpu *g, GpuGraph *m, int layer, const Layer *L, GLayer *G, int T) {
    int D = m->c[C_HIDDEN], ns = m->nc_streams > 0 ? m->nc_streams : 3;
    float cap = m->nc_sqrelu_cap > 0.0f ? m->nc_sqrelu_cap : 16.0f;
    float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0625f;
    Addr *s = g->s;

    if (L->nc_has_ffn == 2 && m->nc_shortcut_pos1) {
        PcEw cp = {0}; cp.op = 6; cp.a = s[S_NC_PRE]; cp.b = s[S_NCH];
        cp.count = T * ns * D; cp.n = D; cp.as = D; cp.bs = D;
        ew(g, cp);
    }
    /* Read 3-stream wide_residual -> RMSNorm */
    {
        PcNc p = {s[S_Y], s[S_NCH], G->nc_ar, 0, 0, 0, 0, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, p, (uint32_t)((T * D + 127) / 128), 1);
        norm(g, s[S_Y], D, 0, s[S_X], D, 0, G->in_norm, 0, D, 1, T, m->eps);
    }

    if (!L->full) {
        /* 3-Householder GDP */
        int nh = m->c[C_LIN_NK], dk = m->c[C_LIN_DK], dv = m->c[C_LIN_DV], nupd = m->nc_gdp_nupd;
        int CD = nh * (dk + nupd * dk + nupd * dv), VD = nh * dv, ba_stride = nh * (nupd + 1);
        group(g, 1);
        mm(g, &G->qkv, s[S_X], D, s[S_QKV], CD, T, 0, 0, 1);
        mm(g, &G->z,   s[S_X], D, s[S_Z],   VD, T, 0, 0, 1);
        mm(g, &G->b,   s[S_X], D, s[S_BA],  ba_stride, T, 0, 0, 1);
        mm(g, &G->a,   s[S_X], D, s[S_BA] + 4 * (Addr)(nh * nupd), ba_stride, T, 0, 0, 1);
        group(g, 0);
        PcConv c = {s[S_QKV], G->ring, G->conv_w, CD, m->c[C_CONV_K], conv_slots_g(m), T, m->slot0, g->dyn, 0, 0};
        dispatch(g, PL_CONV, &c, sizeof c, (uint32_t)((CD + 255) / 256), 1);
        PcGdp d = {s[S_QKV], s[S_BA], s[S_Z], s[S_CORE], G->S, G->A_log, G->dt_bias, G->gnorm,
                   nh, dk, dv, nupd, T, CD, m->eps, m->nc_beta_scale};
        dispatch(g, PL_GDP, &d, sizeof d, (uint32_t)nh, 1);
        mm(g, &G->out, s[S_CORE], VD, s[S_Y], D, T, 0, 0, 1);
    } else {
        /* DSA Sparse MQA (nkv = 1, NoPE) */
        int nh = m->c[C_HEADS], hd = L->hd, ih = m->c[C_IDX_HEADS], id = m->c[C_IDX_DIM];
        int split_idx = (L->has_idx && G->nc_idx_wk.rows > 0);
        int IW = (ih + 1) * id, topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        group(g, 1);
        mm(g, &G->q, s[S_X], D, s[S_QP], nh * hd, T, 0, 0, 1);
        mm(g, &G->k, s[S_X], D, s[S_KP], hd, T, 0, 0, 1);
        mm(g, &G->v, s[S_X], D, s[S_VP], hd, T, 0, 0, 1);
        if (L->has_idx) {
            if (split_idx) mm(g, &G->nc_idx_wk, s[S_X], D, s[S_IDX], id, T, 0, 0, 1);
            else mm(g, &G->idx_qk, s[S_X], D, s[S_IDX], IW, T, 0, 0, 1);
            mm(g, &G->nc_idx_head, s[S_X], D, s[S_NC_IDXW], ih, T, 0, 0, 1);
        }
        group(g, 0);
        if (split_idx) {
            Addr qin = s[S_X];
            if (G->nc_idx_qin_w) {
                PcNc qln = {s[S_NRM], s[S_X], G->nc_idx_qin_w, G->nc_idx_qin_b, 0, 0, 10, 0, D, 0, 0, 0, 0, 0, 1e-6f, 0.0f};
                nc_op(g, qln, (uint32_t)T, 1);
                qin = s[S_NRM];
            }
            mm(g, &G->idx_qk, qin, D, s[S_IQ], ih * id, T, 0, 0, 1);
        }
        group(g, 1);
        PcQk q = {s[S_QP], s[S_QH], G->q_norm, s[S_RP], s[S_INVF], 0, 0, hd, nh * hd, hd, nh * hd, hd, 0, 0, 0,
                  m->slot0, 0, 0, m->eps};
        q.direct_gamma = m->direct_gamma;
        dispatch(g, PL_QKPREP, &q, sizeof q, (uint32_t)nh, (uint32_t)T);
        PcQk k = {s[S_KP], G->kc, G->k_norm, s[S_RP], s[S_INVF], s[S_VP], G->vc, hd, hd, hd, 0, hd, 0, 0, 0,
                  m->slot0, 1, 0, m->eps, m->kvt, L->kv_row, 0, m->direct_gamma, 0};
        dispatch(g, PL_QKPREP, &k, sizeof k, 1u, (uint32_t)T);
        group(g, 0);
        if (L->has_idx) {
            PcNc ln = {G->icomp, s[S_IDX], G->idx_kn, G->idx_qn, 0, 0, 3, 0, id, split_idx ? id : IW, split_idx ? 0 : ih * id, m->slot0, 0, 0, 1e-6f, 0.0f};
            nc_op(g, ln, (uint32_t)T, 1);
            int max_lim = m->slot0 + T;
            if (max_lim > topk) {
                PcNc sc = {G->icomp, split_idx ? s[S_IQ] : s[S_IDX], s[S_NC_IDXW], 0, s[S_NC_SC], 0, 4, 0, id, ih, split_idx ? ih * id : IW, m->slot0, m->ctx, 0, 0.0f, 0.0f};
                nc_op(g, sc, (uint32_t)((max_lim + 127) / 128), (uint32_t)T);
            }
            PcNc sl = {s[S_NC_SEL], s[S_NC_NSEL], s[S_NC_SC], 0, 0, 0, 5, 0, topk, m->slot0, m->ctx, 0, 0, 0, 0.0f, 0.0f};
            nc_op(g, sl, (uint32_t)T, 1);
        }
        PcNc at = {s[S_AO], s[S_QH], G->kc, G->vc, s[S_NC_SEL], s[S_NC_NSEL], 6, 0, nh, topk, hd, m->kvt, L->kv_row, 0,
                   1.0f / sqrtf((float)hd), 0.0f};
        nc_op(g, at, (uint32_t)nh, (uint32_t)T);
        mm(g, &G->o, s[S_AO], nh * hd, s[S_Y], D, T, 0, 0, 1);
    }

    /* Update 3-stream wide_residual after mixer */
    {
        PcNc u = {s[S_NCH], s[S_Y], G->nc_am, G->nc_aw, 0, 0, 1, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, u, (uint32_t)((T * D + 127) / 128), 1);
    }

    if (L->nc_has_ffn == 1) {
        int I = L->inter;
        PcNc rd = {s[S_Y], s[S_NCH], G->nc_fr, 0, 0, 0, 0, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, rd, (uint32_t)((T * D + 127) / 128), 1);
        norm(g, s[S_Y], D, 0, s[S_X], D, 0, G->post_norm, 0, D, 1, T, m->eps);
        mm(g, &G->mlp_up, s[S_X], D, s[S_GU], I, T, 0, 0, 1);
        PcNc sq = {s[S_GU], 0, 0, 0, 0, 0, 2, T * I, I, 0, 0, 0, 0, 0, cap, inv_cap};
        nc_op(g, sq, (uint32_t)((T * I + 127) / 128), 1);
        mm(g, &G->mlp_down, s[S_GU], I, s[S_Y], D, T, 0, 0, 1);
        PcNc u = {s[S_NCH], s[S_Y], G->nc_fm, G->nc_fw, 0, 0, 1, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, u, (uint32_t)((T * D + 127) / 128), 1);
    } else if (L->nc_has_ffn == 2) {
        int E = m->c[C_EXPERTS], K = m->c[C_TOPK], MI = m->c[C_MOE_INTER], lat = m->nc_latent;
        Addr src_h = m->nc_shortcut_pos1 ? s[S_NC_PRE] : s[S_NCH];
        PcNc rd = {s[S_Y], src_h, G->nc_fr, 0, 0, 0, 0, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, rd, (uint32_t)((T * D + 127) / 128), 1);
        norm(g, s[S_Y], D, 0, s[S_X], D, 0, G->post_norm, 0, D, 1, T, m->eps);
        group(g, 1);
        mm(g, &G->router, s[S_X], D, s[S_RL], E, T, 0, 0, 1);
        mm(g, &G->nc_lat_in, s[S_X], D, s[S_NCLAT], lat, T, 0, 0, 1);
        group(g, 0);
        PcNc rt = {s[S_TOPI], s[S_TOPW], s[S_RL], G->router_bias, 0, 0, 8, 0, E, K, 0, 0, 0, 0, m->nc_routed_scale, 0.0f};
        nc_op(g, rt, (uint32_t)T, 1);
        Addr lat_out_addr = s[S_NCLAT] + 4 * (Addr)(T * lat);
        if (G->ex_res) {
            mm(g, &G->ex_gate_up, s[S_NCLAT], lat, s[S_GU], MI, T * K, s[S_TOPI], MI, K);
            PcNc sq = {s[S_GU], 0, 0, 0, 0, 0, 2, T * K * MI, MI, 0, 0, 0, 0, 0, cap, inv_cap};
            nc_op(g, sq, (uint32_t)((T * K * MI + 127) / 128), 1);
            mm(g, &G->ex_down, s[S_GU], MI, s[S_DS], lat, T * K, s[S_TOPI], lat, 1);
            PcNc cb = {lat_out_addr, s[S_DS], s[S_TOPW], 0, 0, 0, 9, T * lat, lat, K, 0, 0, 0, 0, 0.0f, 0.0f};
            nc_op(g, cb, (uint32_t)((T * lat + 127) / 128), 1);
        } else {
            /* Hybrid GPU hot-expert cache + CPU/mmap fallback for offloaded 95B/422B WT_MXFP4 latent experts */
            int NA = T * K, pre = !m->snap_n && T > 8;
            int use_pool = g->pool_n > 0 && G->cacheable;
            copy_out(g, s[S_NCLAT], g->io_x_off, sizeof(float) * (size_t)T * lat);
            copy_out(g, s[S_TOPI], g->io_topi_off, sizeof(int) * (size_t)NA);
            copy_out(g, s[S_TOPW], g->io_topw_off, sizeof(float) * (size_t)NA);
            if (use_pool && g->pq_n > g->pq_sub && !pre) {
                if (cmd_submit(g)) return;
                pq_stage(g, m);
                if (gpu_failed(g)) return;
                double tb = now_sec();
                if (cmd_wait(g)) return;
                g->t_wait += now_sec() - tb; g->nsync++;
            } else {
                if (cmd_submit_wait(g)) return;
            }
            double t0 = now_sec();
            memcpy(m->X, g->io.map + g->io_x_off, sizeof(float) * (size_t)T * lat);
            memcpy(m->topi, g->io.map + g->io_topi_off, sizeof(int) * (size_t)NA);
            memcpy(m->topw, g->io.map + g->io_topw_off, sizeof(float) * (size_t)NA);
            if (pre && g->pc && use_pool) for (int i = 0; i < NA; i++) g->pc[layer * E + m->topi[i]]++;
            if (g->pq_tc) pq_settle(g);
            if (gpu_failed(g)) return;
            int *idx2 = (int *)(g->io.map + g->io_idx_off + (size_t)layer * g->io_layer_stride);
            float *w2 = (float *)(g->io.map + g->io_w2_off + (size_t)layer * g->io_layer_stride);
            uint8_t *cpu = g->cpuflag;
            int nhit = 0, nmiss = 0;
            for (int i = 0; i < NA; i++) {
                int key = layer * E + m->topi[i], sl = use_pool ? g->pool_where[key] : -1;
                if (use_pool && T <= 8) g->pool_heat[key]++;
                if (sl >= 0) {
                    idx2[i] = sl; w2[i] = m->topw[i]; if (cpu) cpu[i] = 0; nhit++;
                } else {
                    idx2[i] = -1; w2[i] = 0.0f; if (cpu) cpu[i] = 1; nmiss++;
                    if (use_pool && T <= 8 && layer_ex_hot(L, m->topi[i]) >= 0 && !g->pool_seen[key] && g->ncand < 8192) {
                        g->pool_seen[key] = 1; g->cand[g->ncand++] = key;
                    }
                }
            }
            if (use_pool) { g->uses += NA; g->hits += nhit; }
            g->t_cpu += now_sec() - t0;
            if (cmd_begin(g)) return;
            if (nhit) {
                VkBufferCopy c1 = {g->io_idx_off + (size_t)layer * g->io_layer_stride, s[S_IDX2] - g->scratch.addr, sizeof(int) * (VkDeviceSize)NA};
                VkBufferCopy c2 = {g->io_w2_off + (size_t)layer * g->io_layer_stride, s[S_W2] - g->scratch.addr, sizeof(float) * (VkDeviceSize)NA};
                record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c1);
                record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c2);
                barrier(g);
                mm(g, &g->pgu, s[S_NCLAT], lat, s[S_GU], MI, NA, s[S_IDX2], MI, K);
                PcNc sq = {s[S_GU], 0, 0, 0, 0, 0, 2, NA * MI, MI, 0, 0, 0, 0, 0, cap, inv_cap};
                nc_op(g, sq, (uint32_t)((NA * MI + 127) / 128), 1);
                mm(g, &g->pdn, s[S_GU], MI, s[S_DS], lat, NA, s[S_IDX2], lat, 1);
                PcNc cb = {lat_out_addr, s[S_DS], s[S_W2], 0, 0, 0, 9, T * lat, lat, K, 0, 0, 0, 0, 0.0f, 0.0f};
                nc_op(g, cb, (uint32_t)((T * lat + 127) / 128), 1);
            }
            if (nmiss) {
                float *y_lat = (float *)(g->io.map + g->io_cp_off);
                if (nhit) {
                    if (cmd_submit(g)) return;
                    t0 = now_sec();
                    m->experts(m->user, L, T, m->X, m->topi, m->topw, cpu, y_lat);
                    double t1 = now_sec();
                    g->t_cpu += t1 - t0;
                    if (cmd_wait(g)) return;
                    g->t_wait += now_sec() - t1;
                    if (cmd_begin(g)) return;
                    VkBufferCopy cp = {g->io_cp_off, s[S_CPUP] - g->scratch.addr, sizeof(float) * (VkDeviceSize)T * lat};
                    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp);
                    barrier(g);
                    PcEw ad = {0}; ad.op = 1; ad.a = lat_out_addr; ad.b = s[S_CPUP]; ad.count = T * lat; ad.n = lat; ad.as = lat; ad.bs = lat; ad.hc = 1;
                    ew(g, ad);
                } else {
                    t0 = now_sec();
                    m->experts(m->user, L, T, m->X, m->topi, m->topw, NULL, y_lat);
                    g->t_cpu += now_sec() - t0;
                    VkBufferCopy cbk = {g->io_cp_off, lat_out_addr - g->scratch.addr, sizeof(float) * (VkDeviceSize)T * lat};
                    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cbk);
                    barrier(g);
                }
            }
        }
        norm(g, lat_out_addr, lat, 0, lat_out_addr, lat, 0, G->nc_lat_norm, 0, lat, 1, T, m->eps);
        mm(g, &G->nc_lat_out, lat_out_addr, lat, s[S_Y], D, T, 0, 0, 1);
        if (G->sh_up.rows) {
            int SI = (int)G->sh_up.rows;
            PcNc srd = {s[S_DSS], s[S_NCH], G->nc_sr ? G->nc_sr : G->nc_fr, 0, 0, 0, 0, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
            nc_op(g, srd, (uint32_t)((T * D + 127) / 128), 1);
            norm(g, s[S_DSS], D, 0, s[S_X], D, 0, G->nc_sh_norm ? G->nc_sh_norm : G->post_norm, 0, D, 1, T, m->eps);
            mm(g, &G->sh_up, s[S_X], D, s[S_GU], SI, T, 0, 0, 1);
            PcNc sq = {s[S_GU], 0, 0, 0, 0, 0, 2, T * SI, SI, 0, 0, 0, 0, 0, cap, inv_cap};
            nc_op(g, sq, (uint32_t)((T * SI + 127) / 128), 1);
            mm(g, &G->sh_down, s[S_GU], SI, s[S_DSS], D, T, 0, 0, 1);
            PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_DSS]; ad.count = T * D; ad.n = ad.as = ad.bs = D; ad.hc = 1;
            ew(g, ad);
        }
        PcNc u = {s[S_NCH], s[S_Y], G->nc_fm, G->nc_fw, 0, 0, 1, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
        nc_op(g, u, (uint32_t)((T * D + 127) / 128), 1);
    }
    for (int k = 0; G->cvec && k < L->cvec_k; k++) {
        PcNorm p = {s[S_NCH], s[S_NCH], G->cvec + (Addr)k * D * 4, D, ns * D, ns * D, D, D, 0,
                    m->cvec_mode == CVEC_ADD ? 3 : 2, 0, m->cvec_scale};
        dispatch(g, PL_NORM, &p, sizeof p, (uint32_t)ns, (uint32_t)T);
    }
}

static void gple_gpu_cmds(Gpu *g, const GpuGraph *m);
static void run_body(Gpu *g, GpuGraph *m, int first, int last, int T, int verify) {
    int W = m->W, D = m->c[C_HIDDEN];
    if (m->nemochonk) {
        int ns = m->nc_streams > 0 ? m->nc_streams : 3;
        int topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        for (int l = first; l < last; l++) {
            nc_layer_gpu(g, m, l, &m->layers[l], &g->L[l], T);
            if (gpu_failed(g)) return;
        }
        if (last == m->c[C_LAYERS]) {
            PcNc hr = {g->s[S_H], g->s[S_NCH], g->s[S_NCHR], 0, 0, 0, 0, T * D, D, ns, 0, 0, 0, 0, 0.0f, 0.0f};
            nc_op(g, hr, (uint32_t)((T * D + 127) / 128), 1);
            if (g->hd) head_cmds(g, m, T);
            if (g->chain_n) return;
            VkBufferCopy c3 = {g->s[S_H] - g->scratch.addr, 0, sizeof(float) * (VkDeviceSize)T * W};
            record_io_copy(g, 0, g->scratch.buf, g->io.buf, 1, &c3);
        } else {
            VkDeviceSize ncb = sizeof(float) * (VkDeviceSize)T * (VkDeviceSize)ns * (VkDeviceSize)D;
            VkDeviceSize sel_off = ALIGN(ncb);
            VkDeviceSize sel_b = sizeof(int) * (VkDeviceSize)T * (VkDeviceSize)topk;
            VkDeviceSize nsel_off = sel_off + ALIGN(sel_b);
            VkDeviceSize nsel_b = sizeof(int) * (VkDeviceSize)T;
            VkBufferCopy c3[3] = {
                {g->s[S_NCH] - g->scratch.addr, 0, ncb},
                {g->s[S_NC_SEL] - g->scratch.addr, sel_off, sel_b},
                {g->s[S_NC_NSEL] - g->scratch.addr, nsel_off, nsel_b}
            };
            record_io_copy(g, 0, g->scratch.buf, g->io.buf, 3, c3);
        }
        return;
    }
    DraftGraph *df = &m->df;
    int fuse=T==1 && g->pipe[PL_RESNORM] && m->residual_norm &&
             m->HCn==1 && W==D && D>0 && !(D%4) &&
             !df->on && !m->moe_stages;
    int plain_fuse = g->res_fuse && g->hc_fuse && m->HCn == 1 && W == D && D > 0 && !m->ink && !m->moe_stages;
    int hc_fuse = g->hc_fuse && m->HCn > 1 && !m->direct_gamma && !m->moe_stages;
    int input_ready=0, hc_normed=0, plain_normed=0;
    if (T == 1 && first == 0 && g->dyn && m->gple_dim > 0) gple_gpu_cmds(g, m);
    for (int l = first; l < last; l++) {
        const Layer *L = &m->layers[l];
        GLayer *G = &g->L[l];
        int tap=m->moe_stages && !m->slot0 && !l;
        if (tap) {
            g->stage_count=0;
            g->stage_end=(size_t)T*((size_t)m->W+m->c[C_EXPERTS])*sizeof(float);
            stage_copy(g,"input",g->s[S_H],T,W);
        }
        if (hc_normed) { mix_in_rest(g, m, &G->ahc, T); hc_normed = 0; }
        else if (plain_normed) { plain_normed = 0; }
        else if (!input_ready) mix_in(g, m, &G->ahc, G->in_norm, T);
        if (tap) {
            stage_copy(g,"mixed",g->s[S_X],T,D);
            if (m->HCn>1) stage_copy(g,"injection",g->s[S_INJ],T,m->HCn);
        }
        if (df->on && df->cap_attn[l] >= 0) {   /* DFlash taps the mixed attention input of this layer */
            if (g->dfg) df_tap(g, m, g->s[S_X], df->cap_attn[l], T);
            else copy_out(g, g->s[S_X], g->io_cap_off + (size_t)df->cap_attn[l] * ALIGN((size_t)m->Bcap * D * 4), sizeof(float) * (size_t)T * D);
        }
        phase_mark(g, 3);
        if (gpu_failed(g)) return;
        if (L->full) attention(g, m, L, G, T, verify);
        else if (m->short_conv) shortconv(g, m, G, T);
        else deltanet(g, m, G, T);
        if (tap && !gpu_failed(g)) stage_copy(g,"output",g->s[S_Y],T,D);
        phase_mark(g, L->full ? 1 : 0);
        if (gpu_failed(g)) return;
        if (fuse && G->post_norm && (!G->pa_norm || m->post_norm))
            residual_input(g,m,G->post_norm,G->pa_norm);
        else if (plain_fuse && !G->pa_norm && G->post_norm)
            mix_out_in_plain(g, m, G->post_norm, T);
        else if (hc_fuse && !G->pa_norm)
            mix_out_in_hc(g, m, &G->mhc, T);
        else {
            if (G->pa_norm && m->HCn == 1) norm_add(g, g->s[S_Y], D, g->s[S_H], m->W, G->pa_norm, D, T, m->post_norm_eps, 1.0f);
            else mix_out(g, m, T);
            mix_in(g, m, &G->mhc, G->post_norm, T);
        }
        phase_mark(g, 3);
        if (gpu_failed(g)) return;
        if (L->moe && !G->ex_res) mlp_hybrid(g, m, L, G, T); else mlp(g, m, L, G, T);
        if (gpu_failed(g)) return;
        phase_mark(g, 2);
        if (gpu_failed(g)) return;
        int scalar_done = 0;   /* the layer scalar is folded into the last residual step */
        input_ready=fuse && l+1<last && (!G->pf_norm || m->post_norm) && !G->ple_gate.rows && !L->scalar &&
                    !G->cvec && g->L[l+1].in_norm;
        plain_normed = !input_ready && plain_fuse && l + 1 < last && !G->pf_norm &&
                       !G->ple_gate.rows && L->scalar == 0.0f && !G->cvec &&
                       !(df->on && df->cap_after[l] >= 0) && g->L[l + 1].in_norm;
        hc_normed = hc_fuse && l + 1 < last && !G->pf_norm && !G->ple_gate.rows && L->scalar == 0.0f &&
                    !G->cvec && !(df->on && df->cap_after[l] >= 0);
        if (input_ready) residual_input(g,m,g->L[l+1].in_norm,G->pf_norm);
        else if (plain_normed) mix_out_in_plain(g, m, g->L[l + 1].in_norm, T);
        else if (hc_normed) mix_out_norm_hc(g, m, &g->L[l+1].ahc, T);
        else if (G->pf_norm && m->HCn == 1) { scalar_done = !G->ple_gate.rows && L->scalar != 0.0f; norm_add(g, g->s[S_Y], D, g->s[S_H], m->W, G->pf_norm, D, T, m->post_norm_eps, scalar_done ? L->scalar : 1.0f); }
        else mix_out(g, m, T);
        if (G->ple_gate.rows) {   /* Gemma 4 E-models: gate the per-layer input with the hidden state, project it back, norm, add */
            int pd = m->gple_dim;
            mm(g, &G->ple_gate, g->s[S_H], m->W, g->s[S_PG], pd, T, 0, 0, 1);
            PcEw pe = {0}; pe.op = 13; pe.a = g->s[S_PG2]; pe.b = g->s[S_PG]; pe.e = g->s[S_PLI] + 4 * (Addr)l * pd; pe.count = T * pd; pe.n = pd;
            pe.as = pd; pe.bs = pd; pe.es = m->c[C_LAYERS] * pd; ew(g, pe);
            mm(g, &G->ple_proj, g->s[S_PG2], pd, g->s[S_Y], D, T, 0, 0, 1);
            scalar_done = L->scalar != 0.0f;
            norm_add(g, g->s[S_Y], D, g->s[S_H], m->W, G->ple_norm, D, T, m->eps, scalar_done ? L->scalar : 1.0f);
        }
        if (L->scalar != 0.0f && !scalar_done) { PcEw se = {0}; se.op = 12; se.a = g->s[S_H]; se.count = T * D; se.n = D; se.as = m->W; se.f = L->scalar; ew(g, se); }
        for (int k = 0; G->cvec && k < L->cvec_k; k++) {   /* control vector on every stream of every row (cvec_apply) */
            PcNorm p = {g->s[S_H], g->s[S_H], G->cvec + (Addr)k * m->c[C_HIDDEN] * 4, m->c[C_HIDDEN], W, W, m->c[C_HIDDEN],
                        m->c[C_HIDDEN], 0, m->cvec_mode == CVEC_ADD ? 3 : 2, 0, m->cvec_scale};
            dispatch(g, PL_NORM, &p, sizeof p, (uint32_t)m->HCn, (uint32_t)T);
        }
        if (df->on && df->cap_after[l] >= 0) {   /* DFlash (Qwen3.5): the residual stream after this layer */
            if (g->dfg) df_tap(g, m, g->s[S_H], df->cap_after[l], T);
            else copy_out(g, g->s[S_H], g->io_cap_off + (size_t)df->cap_after[l] * ALIGN((size_t)m->Bcap * D * 4), sizeof(float) * (size_t)T * D);
        }
    }
    if (g->hd && last == m->c[C_LAYERS]) head_cmds(g, m, T);
    if (g->chain_n) return;
    VkBufferCopy c3 = {g->s[S_H] - g->scratch.addr, 0, sizeof(float) * (VkDeviceSize)T * W};
    record_io_copy(g, 0, g->scratch.buf, g->io.buf, 1, &c3);
}
static void run_post(Gpu *g, GpuGraph *m, int first, int last, int T) {
    int W = m->W, D = m->c[C_HIDDEN];
    DraftGraph *df = &m->df;
    if (m->nemochonk && last < m->c[C_LAYERS]) {
        int ns = m->nc_streams > 0 ? m->nc_streams : 3;
        int topk = m->nc_dsa_topk > 0 ? m->nc_dsa_topk : 2048;
        size_t ncb = sizeof(float) * (size_t)T * (size_t)ns * (size_t)D;
        size_t sel_off = ALIGN(ncb);
        size_t sel_b = sizeof(int) * (size_t)T * (size_t)topk;
        size_t nsel_off = sel_off + ALIGN(sel_b);
        size_t nsel_b = sizeof(int) * (size_t)T;
        if (m->nc_h) memcpy(m->nc_h, g->io.map, ncb);
        if (m->nc_dsa_sel) memcpy(m->nc_dsa_sel, g->io.map + sel_off, sel_b);
        if (m->nc_dsa_nsel) memcpy(m->nc_dsa_nsel, g->io.map + nsel_off, nsel_b);
    } else {
        memcpy(m->H, g->io.map, sizeof(float) * (size_t)T * W);
    }
    if (g->hd && last == m->c[C_LAYERS]) head_collect(g, m);
    if (g->self_draft) return;
    double tp = now_sec();
    pq_settle_mode(g, !g->ec_nb);   /* the experts copied in during this step: usable from the next one */
    if (gpu_failed(g)) return;
    pool_promote(g, m, 1);
    if (g->ec_prof) g->ec_tpro += now_sec() - tp;
    if (g->vkv_on && !g->vkv_active) {
        for (int l = first; l < last; l++)
            if (g->L[l].on && g->L[l].vkv_on && !g->dyn) g->L[l].vkv_q_captured = 1;
    } else if (g->vkv_on) {
        for (int l = first; l < last; l++)
            if (g->L[l].on && g->L[l].vkv_on) g->L[l].vkv_q_captured = 1;
    }
    if (df->on && !g->dfg)   /* (a draft in GPU memory keeps its taps there) */
        for (int l = first; l < last; l++) {
            int sl[2] = {df->cap_attn[l], df->cap_after[l]};
            for (int i = 0; i < 2; i++) {
                if (sl[i] < 0) continue;
                const float *src = (const float *)(g->io.map + g->io_cap_off + (size_t)sl[i] * ALIGN((size_t)m->Bcap * D * 4));
                for (int t = 0; t < T; t++)
                    memcpy(df->feat + (size_t)t * df->feat_w + (size_t)sl[i] * D, src + (size_t)t * D, sizeof(float) * D);
            }
        }
}

/* ================================================================== Inkling-2 (looped MoE) on the GPU
   Every layer visit (48 of them) runs here: the attention over the depth ("block attention residuals"), the loop
   controllers, attention with the learned relative bias, the convolutions, the router and the cached experts. Each visit
   has its own KV cache and convolution state in GPU memory. The routed experts the hot-expert cache does not hold run on the
   CPU (as in mlp_hybrid). The embedding, the output matrix and the soft cap stay on the CPU (model_inkling2.inc). */
typedef struct {
    GMat wq, wk, wv, wo, wgate, wrel, wsink, kcp, vcp, router, cdown[4], cgain[4], cforget[4];
    Addr attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, ffn_norm, q_clip, rel_clip, rel_bias, k_conv, v_conv, post_conv, ffn_conv,
         attn_res, ffn_res, router_bias, msg_query, cvec;
} GInkL;
static int head_type_ok(const QMat *q);
static VkDeviceSize head_bytes(const GpuGraph *m, int *chunk, int *nchunk, int *per0, int *per1);
static int head_ink_prepare(Gpu *g, GpuGraph *m, int rows, int allow);
static void head_cmds_from_x(Gpu *g, GpuGraph *m, int n);

typedef struct { Buf b; Addr kc, vc, conv, conv_snap, cvec; int ring, cvec_k; VkDeviceSize conv_off, conv_bytes, snap_off, snap_bytes; } GInkV;
enum { I_CUR0, I_CUR1, I_PRE, I_BOUTN, I_CURN, I_FF, I_OB, I_OC, I_GAIN, I_FORGET, I_IN0, I_IN1, I_IN2, I_XN0, I_XN1, I_XN2, I_MIXED, I_MSG,
       I_GIN, I_G64, I_Q, I_GT, I_AO, I_KB, I_VB, I_KC, I_VC, I_RB, I_DYNK, I_DYNV, I_SK, I_TAU, I_BLK, I_N };
typedef struct GInk GInk;
struct GInk {
    GInkL L[MAX_LAYERS]; GInkV V[INK_MAXV];
    Buf sc, wb; Addr out_res, out_norm, a[I_N];
    int reset_pending, pool_t;   /* pool_t: the cached experts are used for up to this many rows (more: all experts on the CPU, which batches them) */
};
typedef struct { Addr arr, extra, query, out; int32_t D, nq, ns_arr, stride; int32_t sl[10]; } PcIMix;
typedef struct { Addr x, w, dyn, hist, out, snap; int32_t ch, T, nheads, xs, snap_n; float scale; } PcIConv;
_Static_assert(sizeof(PcIConv) == 72, "PcIConv layout must match inkconv.comp");
typedef struct { Addr x, y, scale, tau; int32_t n, xs, xg, ys, yg, op, mode, ring, pos0, rowf; float thr, eps; } PcIVec;
typedef struct { Addr q, r, sink, kc, vc, bias, gate, out; int32_t nh, nkv, nrel, extent, pos0, swa, ring, rowf; } PcIAttn;
typedef struct { int slot[INK_POOL]; int cnt; } IBl;

static void ink_free(Gpu *g) {
    GInk *gi = g->ink;
    if (!gi) return;
    for (int v = 0; v < INK_MAXV; v++) buf_free(g, &gi->V[v].b);
    buf_free(g, &gi->sc); buf_free(g, &gi->wb);
    free(gi); g->ink = NULL;
}
void gpu_ink_reset(Gpu *g) { if (g && g->ink) g->ink->reset_pending = 1; }

static int ink_refs(const GpuGraph *m, int ip, GInkL *GL, MatRef *mr, VecRef *vr, int *nvec) {
    const LoopGraph *k = m->ink; const InkLayer *IL = &k->L[ip];
    int nm = 0, n = 0, D = k->D, KV = k->nkv * k->hd;
#define IMR(f) do { mr[nm].m = &IL->f; mr[nm].g = &GL->f; nm++; } while (0)
#define IVR(f, cnt) do { if (IL->f) { vr[n].p = IL->f; vr[n].n = (size_t)(cnt); vr[n].g = &GL->f; n++; } } while (0)
    IMR(wq); IMR(wk); IMR(wv); IMR(wo); IMR(wgate); IMR(wrel); IMR(wsink); IMR(router);
    if (!IL->swa) { IMR(kcp); IMR(vcp); }
    if (IL->looped) for (int c = 0; c < 4; c++) { IMR(cdown[c]); IMR(cgain[c]); IMR(cforget[c]); }
    IVR(attn_norm, D); IVR(q_inp_norm, D); IVR(k_inp_norm, D); IVR(v_inp_norm, D); IVR(ffn_norm, D);
    IVR(q_clip, k->nh * k->hd); IVR(rel_clip, k->nh * k->nrel); IVR(rel_bias, (size_t)k->extent * k->nrel);
    IVR(k_conv, KV * INK_NCV); IVR(v_conv, KV * INK_NCV); IVR(post_conv, D * INK_NCV); IVR(ffn_conv, D * INK_NCV);
    IVR(attn_res, IL->nres * D); IVR(ffn_res, D); IVR(router_bias, k->E); IVR(msg_query, 4 * D);
    if (m->layers[ip].cvec && m->layers[ip].cvec_k > 0) {
        vr[n].p = m->layers[ip].cvec; vr[n].n = (size_t)m->layers[ip].cvec_k * (size_t)D; vr[n].g = &GL->cvec; n++;
    }
#undef IMR
#undef IVR
    *nvec = n;
    return nm;
}
static VkDeviceSize ink_layer_bytes(const GpuGraph *m, int ip) {
    GInkL tmp; MatRef mr[40]; VecRef vr[24]; int nv;
    int nm = ink_refs(m, ip, &tmp, mr, vr, &nv);
    VkDeviceSize s = 0;
    for (int i = 0; i < nm; i++) s += mat_bytes(mr[i].m);
    for (int i = 0; i < nv; i++) s += VEC(vr[i].n);
    return s;
}
static VkDeviceSize ink_scratch(const GpuGraph *m, Addr base, Addr *a) {
    const LoopGraph *k = m->ink;
    size_t B = (size_t)m->Bcap, D = (size_t)k->D, R = (size_t)m->c[C_INK_GATE_RANK], KV = (size_t)k->nkv * k->hd, QH = (size_t)k->nh * k->hd;
    size_t n[I_N] = {0};
    n[I_CUR0] = n[I_CUR1] = n[I_PRE] = n[I_BOUTN] = n[I_CURN] = n[I_FF] = n[I_OB] = n[I_OC] = n[I_GAIN] = n[I_FORGET] = B * D;
    n[I_IN0] = n[I_IN1] = n[I_IN2] = n[I_XN0] = n[I_XN1] = n[I_XN2] = B * D;
    n[I_MIXED] = n[I_MSG] = B * 4 * D; n[I_GIN] = B * 2 * D; n[I_G64] = B * R;
    n[I_Q] = n[I_GT] = n[I_AO] = B * QH; n[I_KB] = n[I_VB] = n[I_KC] = n[I_VC] = B * KV;
    n[I_RB] = B * k->nh * k->nrel; n[I_DYNK] = n[I_DYNV] = B * k->nkv * INK_NCV; n[I_SK] = B * k->nh; n[I_TAU] = B;
    n[I_BLK] = (size_t)((k->NP / k->block) + (k->passes - 1) * ((k->end - k->start) / k->block)) * B * D;   /* one block stream per block per pass */
    VkDeviceSize off = 0;
    for (int i = 0; i < I_N; i++) { if (a) a[i] = base + off; off += VEC(n[i] ? n[i] : 1); }
    return off;
}
static int ink_phys(const LoopGraph *k, int il) { return il < k->NP ? il : k->start + (il - k->NP) % (k->end - k->start); }
static int ink_ring(const GpuGraph *m, int ip) {   /* ring length of a local layer's cache; 0 = linear (global layers, or a context that fits) */
    const LoopGraph *k = m->ink;
    if (!k->L[ip].swa) return 0;
    int r = k->swa + m->Bcap;
    return r < m->ctx ? r : 0;
}
static VkDeviceSize ink_visit_bytes(const GpuGraph *m, int il, int *rows_out) {
    const LoopGraph *k = m->ink; int ip = ink_phys(k, il), ring = ink_ring(m, ip), rows = ring ? ring : m->ctx, KV = k->nkv * k->hd;
    if (rows_out) *rows_out = rows;
    VkDeviceSize cb = VEC((size_t)k->nch * (INK_NCV - 1));
    return 2 * ALIGN((VkDeviceSize)rows * KV * 2) + (1 + (VkDeviceSize)SPEC_MAX) * cb;
}

int gpu_ink_setup(Gpu *g, GpuGraph *m, int want_cache_mb) {
    g->evidence.layers_ready = 0;
    const LoopGraph *k = m->ink;
    int NL = k->NP, D = k->D, E = k->E, K = k->K, MI = k->MI;
    int nblk = NL / k->block, npool = nblk + (k->passes - 1) * ((k->end - k->start) / k->block);
    if (k->hd != 128 || k->nrel < 2 || k->nrel > 16 || (k->nrel & 1) || D % 4 || (k->nkv * k->hd) % 4 || k->nh % k->nkv || E > 1024 || K > 32 ||
        NL > MAX_LAYERS || m->c[C_INK_GATE_RANK] % 4 || nblk + 1 > 9 || npool > INK_POOL || k->nvis > INK_MAXV) {
        fprintf(stderr, "gpu: this Inkling-2 layout is not supported by the GPU code; using the CPU\n");
        return -1;
    }
    GInk *gi = (GInk *)calloc(1, sizeof *gi);
    g->ink = gi; g->m = m; g->first = 0; g->last = NL;
    gi->pool_t = env_get("INK_POOL_T") ? atoi(env_get("INK_POOL_T")) : 8;
    VkDeviceSize budget = (VkDeviceSize)(g->vram * 0.85);
    if (g->has_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(g->phys, &mp2);
        VkDeviceSize best = 0, usage = 0;
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
            if ((mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mb.heapBudget[i] > best) {
                best = mb.heapBudget[i];
                usage = mb.heapUsage[i];
            }
        VkDeviceSize lim = vram_limit_bytes();
        if (lim && best > lim) best = lim;
        VkDeviceSize reserve = 384ull << 20;
        VkDeviceSize avail = best > usage ? best - usage : 0;
        if (lim && avail > lim) avail = lim;
        if (avail > reserve && avail - reserve < budget) budget = avail - reserve;
        else if (best > 0 && avail <= reserve) budget = 0;
        fprintf(stderr, "gpu: %.1f GB of GPU memory, the system lets this program use %.1f GB", g->vram / 1e9, best / 1e9);
        if (lim) fprintf(stderr, " [capped by --vram-limit %llu MiB]", (unsigned long long)(lim >> 20));
        fprintf(stderr, "\n");
    }
    int host_unknown = 0;
    budget = uma_budget(g, budget, &host_unknown);
    if (host_unknown)
        fprintf(stderr, "gpu: shared-memory GPU, host availability unknown; not placing Inkling layers\n");
    VkDeviceSize dense = 0, states = 0, vcvec_bytes = 0;
    for (int ip = 0; ip < NL; ip++) dense += ink_layer_bytes(m, ip);
    for (int il = 0; il < k->nvis; il++) {
        states += ink_visit_bytes(m, il, NULL);
        if (k->visit_cvec && k->visit_cvec[il] && k->visit_cvec_k[il] > 0)
            vcvec_bytes += VEC((size_t)k->visit_cvec_k[il] * (size_t)D);
    }
    VkDeviceSize used = scratch_layout(m, 0, NULL) + ink_scratch(m, 0, NULL) + 64ull * 1024 * 1024 + dense + states + 2 * VEC(D) + vcvec_bytes;
    if (used > budget) {
        memory_audit(g, "inkling", (uint64_t)budget, g->uma ? MEM_AUDIT_RESERVE : 0, 0,
                     host_unknown ? "host_unknown" : "budget");
        fprintf(stderr, "gpu: the dense weights and caches of this model need %.2f GB, more than the GPU has free\n", used / 1e9);
        ink_free(g);
        return -1;
    }
    /* the hot-expert cache takes what is left (automatic: up to 60% of the card, like gpu_plan),
       leaving room for the GPU output head when enabled and fitting inside budget. */
    VkDeviceSize head_res = 0;
    if (!(env_get("INK_GPU_HEAD") && !strcmp(env_get("INK_GPU_HEAD"), "0"))) {
        QMat lh = m->lm_head; lh.rows = m->c[C_VOCAB];
        int hc0, hnc, hp0, hp1;
        if (head_type_ok(&lh) && m->lm_head.rows >= m->c[C_VOCAB]) {
            VkDeviceSize hb = head_bytes(m, &hc0, &hnc, &hp0, &hp1);
            if (hb && used + hb + GPU_HEAD_MARGIN <= budget) head_res = hb + GPU_HEAD_MARGIN;
        }
    }
    VkDeviceSize pool_budget = budget - head_res;
    const Layer *LM = &m->layers[0];
    int uniform = 1;
    for (int ip = 0; ip < NL; ip++) if (weight_rp_base(m->layers[ip].ex_gate_up.type) != weight_rp_base(LM->ex_gate_up.type) || weight_rp_base(m->layers[ip].ex_down.type) != weight_rp_base(LM->ex_down.type)) uniform = 0;
    g->pool_n = 0;
    if (CACHE_TYPE(LM->ex_gate_up.type) && CACHE_TYPE(LM->ex_down.type) && want_cache_mb != 0) {
        int e_hot = (LM->ex_tier && D > 0) ? (int)(LM->ex_down.rows / (int64_t)D) : E;
        if (e_hot <= 0) e_hot = E;
        VkDeviceSize slot = (mat_bytes(&LM->ex_gate_up) + mat_bytes(&LM->ex_down)) / (VkDeviceSize)e_hot;
        VkDeviceSize cap = (VkDeviceSize)(g->vram * 0.60);
        cap = cap > used ? cap - used : 0;
        if (want_cache_mb > 0) cap = (VkDeviceSize)want_cache_mb << 20;
        if (used + cap > pool_budget) cap = pool_budget > used ? pool_budget - used : 0;
        long np = (long)(cap / slot) - 1;
        if (np > (long)e_hot * NL) np = (long)e_hot * NL;
        if (np >= 16) { g->pool_n = (int)np; used += (VkDeviceSize)(np + 1) * slot; g->pool_tg = weight_rp_base(LM->ex_gate_up.type); g->pool_td = weight_rp_base(LM->ex_down.type); }
    }
    (void)uniform;
    g->evidence.model_layers = NL;
    g->evidence.plan_known = 1;
    g->evidence.requested_layers = g->evidence.planned_layers = NL;
    g->evidence.requested_cache_mib = want_cache_mb;
    g->evidence.planned_slots = g->pool_n;
    g->evidence.planned_bytes = used;
    g->evidence.plan_limit = budget;
    memory_audit(g, "inkling", (uint64_t)budget, g->uma ? MEM_AUDIT_RESERVE : 0,
                 used <= budget, host_unknown ? "host_unknown" : (used <= budget ? "fit" : "budget"));
    double t0 = now_sec();
    if (!g->uma && buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1)) return -1;
    for (int ip = 0; ip < NL; ip++) {
        GInkL *GL = &gi->L[ip]; GLayer *G = &g->L[ip];
        MatRef mr[40]; VecRef vr[32]; int nv;
        int nm = ink_refs(m, ip, GL, mr, vr, &nv);
        if (buf_create(g, GPU_MEM_WEIGHTS, &G->wbuf, ink_layer_bytes(m, ip), g->uma)) { fprintf(stderr, "gpu: out of GPU memory at layer %d\n", ip); return -1; }
        VkDeviceSize off = 0;
        for (int i = 0; i < nm; i++) if (upload_mat(g, &G->wbuf, &off, mr[i].m, mr[i].g)) return -1;
        for (int i = 0; i < nv; i++) {
            if (upload(g, &G->wbuf, off, vr[i].p, vr[i].n * 4)) return -1;
            *vr[i].g = G->wbuf.addr + off; off += VEC(vr[i].n);
        }
        G->on = 1; G->ex_res = 0;
        G->cacheable = g->pool_n && weight_rp_base(m->layers[ip].ex_gate_up.type) == g->pool_tg && weight_rp_base(m->layers[ip].ex_down.type) == g->pool_td;
    }
    if (buf_create(g, GPU_MEM_WEIGHTS, &gi->wb, 2 * VEC(D) + vcvec_bytes, g->uma)) return -1;
    if (upload(g, &gi->wb, 0, k->out_res, (size_t)D * 4) || upload(g, &gi->wb, VEC(D), k->out_norm, (size_t)D * 4)) return -1;
    gi->out_res = gi->wb.addr; gi->out_norm = gi->wb.addr + VEC(D);
    {
        VkDeviceSize voff = 2 * VEC(D);
        for (int il = 0; il < k->nvis; il++) {
            gi->V[il].cvec = 0; gi->V[il].cvec_k = 0;
            if (k->visit_cvec && k->visit_cvec[il] && k->visit_cvec_k[il] > 0) {
                size_t cnt = (size_t)k->visit_cvec_k[il] * (size_t)D;
                if (upload(g, &gi->wb, voff, k->visit_cvec[il], cnt * 4)) return -1;
                gi->V[il].cvec = gi->wb.addr + voff;
                gi->V[il].cvec_k = k->visit_cvec_k[il];
                voff += VEC(cnt);
            }
        }
    }
    {   /* a deeper loop (ink_passes) allocates one cache per visit: say so with the numbers when it cannot fit */
        VkDeviceSize need = 0;
        for (int il = 0; il < k->nvis; il++) need += ink_visit_bytes(m, il, NULL);
        if (need > budget) {
            fprintf(stderr, "gpu: Inkling-2 needs %.2f GB for its %d visit caches (ink_passes = %d), the GPU budget here is %.2f GB; lower ink_passes\n",
                    need / 1e9, k->nvis, k->passes, budget / 1e9);
            return -1;
        }
    }
    for (int il = 0; il < k->nvis; il++) {
        GInkV *V = &gi->V[il]; int rows;
        VkDeviceSize sz = ink_visit_bytes(m, il, &rows), kb = ALIGN((VkDeviceSize)rows * k->nkv * k->hd * 2);
        if (buf_create(g, GPU_MEM_STATE, &V->b, sz, 0)) { fprintf(stderr, "gpu: out of GPU memory for the caches\n"); return -1; }
        V->kc = V->b.addr; V->vc = V->b.addr + kb; V->conv = V->b.addr + 2 * kb; V->conv_off = 2 * kb; V->conv_bytes = VEC((size_t)k->nch * (INK_NCV - 1));
        V->snap_off = V->conv_off + V->conv_bytes; V->snap_bytes = (VkDeviceSize)SPEC_MAX * V->conv_bytes; V->conv_snap = V->b.addr + V->snap_off;
        V->ring = ink_ring(m, ink_phys(k, il));
    }
    if (buf_create(g, GPU_MEM_WORKSPACE, &g->scratch, scratch_layout(m, 0, NULL), 0) || buf_create(g, GPU_MEM_WORKSPACE, &gi->sc, ink_scratch(m, 0, NULL), 0)) { fprintf(stderr, "gpu: out of GPU memory\n"); return -1; }
    scratch_layout(m, g->scratch.addr, g->s);
    g->qx_cap = scratch_qx_elems(m);
    ink_scratch(m, gi->sc.addr, gi->a);
    {   /* host-visible exchange area (as in gpu_upload) */
        size_t Bc = (size_t)m->Bcap, Kk = (size_t)K, W = (size_t)(m->W > D ? m->W : D);
        size_t o = ALIGN(Bc * W * 4);
        g->io_rp_off = o; o += ALIGN((Bc + 1) * 12);
        g->io_x_off = o; o += ALIGN(Bc * D * 4);
        g->io_topi_off = o; o += ALIGN(Bc * Kk * 4);
        g->io_topw_off = o; o += ALIGN(Bc * Kk * 4);
        g->io_cp_off = o; o += ALIGN(Bc * D * 4);
        g->io_layer_stride = ALIGN(Bc * Kk * 4);
        g->io_idx_off = o; o += g->io_layer_stride * (size_t)NL;
        g->io_w2_off = o; o += g->io_layer_stride * (size_t)NL;
        if (buf_create(g, GPU_MEM_IO, &g->io, o + 256, io_host())) return -1;
    }
    if (g->pool_n && pool_create(g, m)) return -1;
    if (g->pool_n) {
        ec_setup(g, m);   /* (the old policy, no side queue) */
        if (xp_setup(g, m)) return -1;   /* grouped prompt experts: staging, per-expert ordering, lent slots */
        g->xp_ahead = 0;   /* Inkling submits between visits: staged experts are copied in before the next visit starts */
        ecache_load_moe(g, m);
    }
    if (g->pool_n && env_get("CACHE_PRELOAD")) {   /* test hook: fill the cache with experts 0, 1, 2... of every layer */
        for (int e = 0; e < E && g->pool_used < g->pool_n; e++)
            for (int l = 0; l < NL && g->pool_used < g->pool_n; l++) {
                if (!g->L[l].cacheable) continue;
                int he = layer_ex_hot(&m->layers[l], e);
                if (he < 0) continue;
                int slot = g->pool_used++, key = l * E + e;
                if (pool_put(g, &g->pool_gu, &g->pgu, &m->layers[l].ex_gate_up, he, 2 * MI, slot) || pool_put(g, &g->pool_dn, &g->pdn, &m->layers[l].ex_down, he, D, slot)) return -1;
                g->pool_key[slot] = key; g->pool_where[key] = (int16_t)slot;
            }
    }
    if (stage_flush(g)) return -1;
    if (g->stage.buf && (!g->pool_n || g->uma)) buf_free(g, &g->stage);
    gi->reset_pending = 1;
    g->evidence.layers_ready = 1;
    g->dbg = env_get("GPU_PHASES") ? atoi(env_get("GPU_PHASES")) : 0;

    fprintf(stderr, "gpu: %s, Inkling-2 %d layers (%.2f GB dense weights, %.2f GB caches) uploaded in %.1f s", g->props.deviceName, NL, dense / 1e9, states / 1e9, now_sec() - t0);
    if (g->has_coop) fprintf(stderr, "; coop-matrix on (tensor cores for %d or more tokens)", g->coop_min);
    if (g->has_dp4a && g->pipe[PL_Q8ACT] && g->pipe[PL_MMDP4A]) fprintf(stderr, "; dp4a on");
    if (g->pipe[PL_LUT_GEMV] && m->lut_mode != LUT_MODE_OFF)
        fprintf(stderr, "; lut-flute%s on%s", g->lut_sub32 ? "32" : "", g->vk_lut_gemm ? " (+slm)" : "");
    if (g->pool_n) {
        fprintf(stderr, "; hot-expert cache: %d of %d experts (%.2f GB), the rest run on the CPU", g->pool_n, NL * E, (g->pool_gu.size + g->pool_dn.size) / 1e9);
        if (g->ec_restored > 0) fprintf(stderr, ", %d warm", g->ec_restored);
    }
    fprintf(stderr, "\n");
    {
        int dp4a_on = g->has_dp4a && g->pipe[PL_Q8ACT] && g->pipe[PL_MMDP4A];
        int lut_on = g->pipe[PL_LUT_GEMV] && m->lut_mode != LUT_MODE_OFF;
        fprintf(stderr, "gpu: kernels: prefill=%s, decode=%s%s, subgroup=%u\n",
                g->has_coop ? "coopmat-fp16 (16x16x16)" : "f32-mm (coopmat off)",
                dp4a_on ? "dp4a" : (g->mm_sub32 ? "mm32" : "mm-portable"),
                lut_on ? (g->lut_sub32 ? "+lut-flute32" : "+lut-flute") : "",
                (unsigned)g->subgroup_size);
    }
    return 0;
}

/* ---- recording helpers */
static void inorm(Gpu *g, Addr x, int xs, Addr y, int ys, Addr w, int n, int T) {   /* RMS norm (times w if given) of T rows */
    PcNorm p = {x, y, w, n, xs, ys, 0, 0, 0, 0, 0, INK_EPS};
    dispatch(g, PL_NORM, &p, sizeof p, 1, (uint32_t)T);
}
static void imix(Gpu *g, const IBl *bl, int row0, Addr extra, Addr query, Addr out, int nq, int T) {
    const LoopGraph *k = g->m->ink; PcIMix p; memset(&p, 0, sizeof p);
    p.arr = g->ink->a[I_BLK] + (Addr)row0 * k->D * 4; p.extra = extra; p.query = query; p.out = out;
    p.D = k->D; p.nq = nq; p.ns_arr = bl->cnt; p.stride = g->m->Bcap * k->D;
    for (int i = 0; i < bl->cnt; i++) p.sl[i] = bl->slot[i];
    dispatch(g, PL_INKMIX, &p, sizeof p, (uint32_t)T, 1);
}
static void icopy(Gpu *g, Addr dst, Addr src, int T) {
    int D = g->m->ink->D; PcEw e = {0}; e.op = 6; e.a = dst; e.b = src; e.count = T * D; e.n = D; e.as = D; e.bs = D; ew(g, e);
}
static void iconv(Gpu *g, Addr x, Addr w, Addr dyn, Addr hist, Addr out, Addr snap, int ch, int T, int nheads, int snap_n, float scale) {
    PcIConv p = {x, w, dyn, hist, out, snap, ch, T, nheads, ch, snap_n, scale};
    dispatch(g, PL_INKCONV, &p, sizeof p, (uint32_t)((ch + 63) / 64), 1);
}
static void ivec(Gpu *g, int op, Addr x, int xs, int xg, Addr y, int ys, int yg, int n, int groups, int T, Addr scale, Addr tau, float thr, int mode, int ring, int pos0, int rowf) {
    PcIVec p = {x, y, scale, tau, n, xs, xg, ys, yg, op, mode, ring, pos0, rowf, thr, INK_EPS};
    dispatch(g, PL_INKVEC, &p, sizeof p, (uint32_t)groups, (uint32_t)T);
}
#define MMX(Wm, x, y) mm(g, &(Wm), (x), D, (y), (int)(Wm).rows, T, 0, 0, 1)
/* x = x - tanh(forget) x + tanh(gain) msg, with the gates computed from the RMS-normalised x and msg */
static void ictl(Gpu *g, const GInkL *GL, int c, int T, Addr x, int xs, Addr msg, int ms, Addr out) {
    const LoopGraph *k = g->m->ink; const GInk *gi = g->ink; int D = k->D, R = g->m->c[C_INK_GATE_RANK];
    group(g, 1);
    inorm(g, x, xs, gi->a[I_GIN], 2 * D, 0, D, T);
    inorm(g, msg, ms, gi->a[I_GIN] + 4 * (Addr)D, 2 * D, 0, D, T);
    group(g, 0);
    mm(g, &GL->cdown[c], gi->a[I_GIN], 2 * D, gi->a[I_G64], R, T, 0, 0, 1);
    group(g, 1);
    mm(g, &GL->cgain[c], gi->a[I_G64], R, gi->a[I_GAIN], D, T, 0, 0, 1);
    mm(g, &GL->cforget[c], gi->a[I_G64], R, gi->a[I_FORGET], D, T, 0, 0, 1);
    group(g, 0);
    PcEw e = {0}; e.op = 7; e.a = out; e.b = x; e.c = gi->a[I_FORGET]; e.d = gi->a[I_GAIN]; e.e = msg;
    e.count = T * D; e.n = D; e.as = D; e.bs = xs; e.es = ms; ew(g, e);
}

static void ink_xp_layer(Gpu *g, GpuGraph *m, int ip, int il, int T, double t0);
/* the routed experts of the T rows in g->s[S_X]: the router runs here, the experts of the cache here, the others on the CPU */
static void ink_moe_gpu(Gpu *g, GpuGraph *m, int ip, int il, int T) {
    const LoopGraph *k = m->ink; const GInkL *GL = &g->ink->L[ip];
    int D = k->D, E = k->E, K = k->K, MI = k->MI, NA = T * K;
    Addr *s = g->s;
    group(g, 1);
    mm(g, &GL->router, s[S_X], D, s[S_RL], E, T, 0, 0, 1);
    group(g, 0);
    const InkLayer *IL = &k->L[ip];
    if (g->self_draft && g->pool_n > 0 && g->L[ip].cacheable) {
        int dk = g->self_draft_k > 0 && g->self_draft_k < K ? g->self_draft_k : K;
        PcRoute pr = {
            s[S_RL], s[S_IDX2], s[S_W2], GL->router_bias, E, K, 1, 1, route_scale(m), 0, 0,
            dk, s[S_CPUP] + (Addr)D * 4u + (Addr)ip * (Addr)E * 2u
        };
        dispatch(g, PL_ROUTE, &pr, sizeof pr, (uint32_t)T, 1);
        if (!IL->ex_tier && (IL->had_mask & HAD_BIT_EX_HOT_GU) && IL->had_block && (D % (int)IL->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
            he.k = (int)IL->had_block; he.hc = (int)had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_GU);
            he.f = had_scale_for_block((int)IL->had_block);
            ew(g, he);
        }
        int ink_dp4a = dp4a_active(g) && (T < g->coop_min || !g->has_coop);
        if (ink_dp4a && dp4a_mat_ok_t(&g->pgu, NA, s[S_IDX2]) && 2 * MI >= 512 && !(2 * MI & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_X], D, T, D);
            q8act_prep_end(g);
        }
        mm(g, &g->pgu, s[S_X], D, s[S_GU], 2 * MI, NA, s[S_IDX2], 2 * MI, K);
        PcEw e = {0}; e.op = 8; e.a = s[S_HS]; e.b = s[S_GU]; e.count = NA * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; e.f = k->situ_b; e.f2 = k->situ_lb; ew(g, e);
        if (!IL->ex_tier && (IL->had_mask & HAD_BIT_EX_HOT_DN) && IL->had_block && (MI % (int)IL->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = NA * MI; he.n = he.as = he.bs = MI;
            he.k = (int)IL->had_block; he.hc = (int)had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_DN);
            he.f = had_scale_for_block((int)IL->had_block);
            ew(g, he);
        }
        if (ink_dp4a && dp4a_mat_ok_t(&g->pdn, NA, s[S_IDX2]) && D >= 512 && !(D & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_HS], MI, NA, MI);
            q8act_prep_end(g);
        }
        mm(g, &g->pdn, s[S_HS], MI, s[S_DS], D, NA, s[S_IDX2], D, 1);
        PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = s[S_W2];
        cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = K;
        ew(g, cb);
        return;
    }
    PcRoute pr = {s[S_RL], s[S_TOPI], s[S_TOPW], GL->router_bias, E, K, 1, 1, route_scale(m), 0, 0, 0, 0};
    dispatch(g, PL_ROUTE, &pr, sizeof pr, (uint32_t)T, 1);
    if (!IL->ex_tier && (IL->had_mask & HAD_BIT_EX_HOT_GU) && IL->had_block && (D % (int)IL->had_block) == 0) {
        PcEw he = {0}; he.op = 19; he.a = s[S_X]; he.b = s[S_X]; he.count = T * D; he.n = he.as = he.bs = D;
        he.k = (int)IL->had_block; he.hc = (int)had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_GU);
        he.f = had_scale_for_block((int)IL->had_block);
        ew(g, he);
    }
    copy_out(g, s[S_X], g->io_x_off, sizeof(float) * (size_t)T * D);
    copy_out(g, s[S_TOPI], g->io_topi_off, sizeof(int) * (size_t)T * K);
    copy_out(g, s[S_TOPW], g->io_topw_off, sizeof(float) * (size_t)T * K);
    wait_gpu(g, 1);
    if (gpu_failed(g)) return;
    double t0 = now_sec();
    memcpy(m->X, g->io.map + g->io_x_off, sizeof(float) * (size_t)T * D);
    memcpy(m->topi, g->io.map + g->io_topi_off, sizeof(int) * (size_t)T * K);
    memcpy(m->topw, g->io.map + g->io_topw_off, sizeof(float) * (size_t)T * K);
    /* grouped prompt experts (moe_prefill_gpu): a chunk's rows stream the experts that at least
       moe_prefill_min of them chose, and every cached expert's rows run as one matrix product
       (ink_xp_layer). Few-row steps keep the cache-hit hybrid of below. */
    if (!m->snap_n && T > 8 && g->xp_on && g->pool_n && g->L[ip].cacheable && T >= g->xp_T) { ink_xp_layer(g, m, ip, il, T, t0); return; }
    int *idx2 = (int *)(g->io.map + g->io_idx_off + (size_t)ip * g->io_layer_stride);
    float *w2 = (float *)(g->io.map + g->io_w2_off + (size_t)ip * g->io_layer_stride);
    uint8_t *cpu = g->cpuflag;
    int usep = g->pool_n && g->L[ip].cacheable && T <= g->ink->pool_t, nhit = 0, nmiss = 0;
    for (int i = 0; i < NA; i++) {
        int key = ip * E + m->topi[i], sl = usep ? g->pool_where[key] : -1;
        if (usep && T <= 8) g->pool_heat[key]++;
        if (sl >= 0) {
            idx2[i] = sl; w2[i] = m->topw[i]; if (cpu) cpu[i] = 0; nhit++;
            if (g->ec_pol == 3 && g->pool_class && g->pool_last && T <= 8) {
                uint32_t cur_st = (uint32_t)g->steps;
                if (g->pool_last[sl] != cur_st) {
                    if (g->pool_last[sl] > 0) g->pool_class[sl] = 1; /* 2nd distinct step -> Protected Specialist */
                    g->pool_last[sl] = cur_st;
                }
            }
        }
        else {
            idx2[i] = -1; w2[i] = 0.0f; if (cpu) cpu[i] = 1; nmiss++;
            if (usep && T <= 8 && layer_ex_hot(&m->layers[ip], m->topi[i]) >= 0 && !g->pool_seen[key] && g->ncand < 8192) { g->pool_seen[key] = 1; g->cand[g->ncand++] = key; }
        }
    }
    g->uses += NA; g->hits += nhit;
    g->t_cpu += now_sec() - t0;
    if (cmd_begin(g)) return;
    if (nhit) {
        VkBufferCopy c1 = {g->io_idx_off + (size_t)ip * g->io_layer_stride, s[S_IDX2] - g->scratch.addr, sizeof(int) * (VkDeviceSize)NA};
        VkBufferCopy c2 = {g->io_w2_off + (size_t)ip * g->io_layer_stride, s[S_W2] - g->scratch.addr, sizeof(float) * (VkDeviceSize)NA};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c1);
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &c2);
        barrier(g);
        int ink_dp4a = dp4a_active(g) && (T < g->coop_min || !g->has_coop);
        if (ink_dp4a && dp4a_mat_ok_t(&g->pgu, NA, s[S_IDX2]) && 2 * MI >= 512 && !(2 * MI & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_X], D, T, D);
            q8act_prep_end(g);
        }
        mm(g, &g->pgu, s[S_X], D, s[S_GU], 2 * MI, NA, s[S_IDX2], 2 * MI, K);
        PcEw e = {0}; e.op = 8; e.a = s[S_HS]; e.b = s[S_GU]; e.count = NA * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; e.f = k->situ_b; e.f2 = k->situ_lb; ew(g, e);
        if (!IL->ex_tier && (IL->had_mask & HAD_BIT_EX_HOT_DN) && IL->had_block && (MI % (int)IL->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = NA * MI; he.n = he.as = he.bs = MI;
            he.k = (int)IL->had_block; he.hc = (int)had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_DN);
            he.f = had_scale_for_block((int)IL->had_block);
            ew(g, he);
        }
        if (ink_dp4a && dp4a_mat_ok_t(&g->pdn, NA, s[S_IDX2]) && D >= 512 && !(D & 15)) {
            q8act_prep_begin(g);
            q8act_prep_add(g, s[S_HS], MI, NA, MI);
            q8act_prep_end(g);
        }
        mm(g, &g->pdn, s[S_HS], MI, s[S_DS], D, NA, s[S_IDX2], D, 1);
    }
    PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = s[S_W2];
    cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = nhit ? K : 0;
    ew(g, cb);
    if (!nmiss) return;
    if (cmd_submit(g)) return;
    t0 = now_sec();
    m->loop_experts(m->user, ip, T, m->X, m->topi, m->topw, nhit ? cpu : NULL, m->Y);
    memcpy(g->io.map + g->io_cp_off, m->Y, sizeof(float) * (size_t)T * D);
    double t1 = now_sec();
    g->t_cpu += t1 - t0;
    if (cmd_wait(g)) return;
    g->t_wait += now_sec() - t1;
    if (cmd_begin(g)) return;
    VkBufferCopy cp = {g->io_cp_off, s[S_CPUP] - g->scratch.addr, sizeof(float) * (VkDeviceSize)T * D};
    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp);
    barrier(g);
    PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_CPUP]; ad.count = T * D; ad.n = D; ad.as = D; ad.bs = D; ad.hc = 1;
    ew(g, ad);
}

/* Grouped expert prefill of one Inkling-2 visit: the routed experts chosen by at least g->xp_min
   rows of a prompt chunk run on the GPU, one matrix product per expert over all of its rows
   (the weights are read once); the ones the hot-expert cache lacks are streamed into the slots it
   lends the prompt (xp_lend) or into free slots (xp_keep), the rest run on the CPU
   (model_ink_moe_cpu). Mirrors xp_layer; which experts go where depends only on the router's
   choices, so the same prompt gives the same result every run. */
static void ink_xp_layer(Gpu *g, GpuGraph *m, int ip, int il, int T, double t0) {
    const LoopGraph *k = m->ink;
    int D = k->D, E = k->E, K = k->K, MI = k->MI, NA = T * K;
    Addr *s = g->s;
    int *cnt = g->xcnt, *start = g->xstart, *fill = g->xfill, *slot = g->xslot, *list = g->xlist;
    int adapt = xp_adapt_enabled();
    if (adapt) xp_prep_prompt(g);
    else xp_lend(g);
    int emin = xp_eff_min(g, ip, T);
    memset(cnt, 0, sizeof(int) * (size_t)E);
    for (int i = 0; i < NA; i++) cnt[m->topi[i]]++;
    int nl = 0;
    for (int e = 0; e < E; e++) {
        int he = layer_ex_hot(&m->layers[ip], e);
        slot[e] = (cnt[e] && he >= 0) ? g->pool_where[ip * E + e] : -1;
        if (cnt[e] && he >= 0 && slot[e] < 0 && cnt[e] >= emin) list[nl++] = e;
    }
    if (nl > 1) { cmp_cnt = cnt; qsort(list, (size_t)nl, sizeof(int), cmp_count); }
    if (nl > g->xp_n) nl = g->xp_n;
    int top_slot = g->ws_lend ? g->ws_perm : g->pool_n;
    if (adapt && nl > 0) {
        int n_keep = 0;
        if (g->xp_kept && g->xp_kept[ip] < g->xp_kq && g->pool_used < g->xp_lo) {
            int avail_k = g->xp_kq - g->xp_kept[ip];
            int avail_p = g->xp_lo - g->pool_used;
            n_keep = nl < avail_k ? nl : avail_k;
            if (n_keep > avail_p) n_keep = avail_p;
        }
        int n_borrow = nl - n_keep;
        if (n_borrow > 0) {
            int lim = top_slot - n_borrow;
            xp_borrow(g, lim);
            for (int e = 0; e < E; e++)
                if (slot[e] >= lim) slot[e] = -1;
        }
    }
    int nhit = 0;
    for (int e = 0; e < E; e++) if (slot[e] >= 0) nhit += cnt[e];
    int b_idx = 0;
    for (int j = 0; j < nl; j++) {   /* most rows first: a free cache slot while this layer's share lasts, else a lent one */
        int key = ip * E + list[j], sl;
        if (g->xp_kept && g->xp_kept[ip] < g->xp_kq && g->pool_used < g->xp_lo) {
            sl = g->pool_used++;
            g->pool_key[sl] = key; g->pool_where[key] = (int16_t)sl;
            g->xp_kept[ip]++; g->xp_kept_n++;
        } else {
            sl = adapt ? (top_slot - 1 - b_idx++) : (g->xp_lo + j);
        }
        slot[list[j]] = sl; g->xkeys[j] = key; g->xslots[j] = sl;
    }
    double ts = now_sec();
    if (nl) { FillJob f = {g, m, g->xkeys, g->xslots, 0, NULL}; pool_run(fill_task, &f, nl); }
    g->xt_lay += now_sec() - ts;
    if (nl) g->xp_tsplit = (now_sec() - ts) / nl + (double)pool_slot_bytes(g) / 12e9;   /* + the copy over PCIe (~12 GB/s) */
    int ngpu = 0, ncpu = 0;
    for (int e = 0; e < E; e++) if (slot[e] >= 0 && cnt[e]) { start[e] = fill[e] = ngpu; ngpu += cnt[e]; }
    int gpu_perm = xp_gpu_perm_enabled() && ngpu > 0 && NA <= 32767 && (NA & 1) == 0;
    float *w2 = (float *)(g->io.map + g->io_w2_off + (size_t)ip * g->io_layer_stride);
    uint8_t *cpu = g->cpuflag;
    if (gpu_perm) {
        uint16_t *gtok = (uint16_t *)w2;
        int16_t *sinv = (int16_t *)(gtok + NA);
        for (int i = 0; i < NA; i++) {
            int e = m->topi[i];
            if (slot[e] >= 0) {
                int o = fill[e]++;
                g->xperm[o] = i;
                gtok[o] = (uint16_t)(i / K);
                sinv[i] = (int16_t)o;
                cpu[i] = 0;
            } else {
                sinv[i] = -1;
                cpu[i] = 1;
                ncpu++;
            }
        }
        if (ngpu & 1) gtok[ngpu] = 0;
    } else {
        for (int i = 0; i < NA; i++) {
            int e = m->topi[i];
            if (slot[e] >= 0) { w2[i] = m->topw[i]; cpu[i] = 0; g->xperm[fill[e]++] = i; }
            else { w2[i] = 0.0f; cpu[i] = 1; ncpu++; }
        }
    }
    g->uses += NA; g->hits += nhit;
    g->xp_layers++; g->xp_streamed += nl; g->xp_gpu_uses += ngpu; g->xp_cpu_uses += ncpu;
    g->t_cpu += now_sec() - t0;
    if (cmd_begin(g)) return;
    int xtq = g->xp_async && nl > 0 && g->tqfam >= 0 && il >= 0 && il < TQ_N;
    if (xtq) {
        int ci = g->xt_cur; g->xt_cur ^= 1;
        VkCommandBuffer save = g->cmd, tc = g->xtcmd[ci];
        if (g->xt_used & (1 << ci)) {
            if (wait_one(g, g->xfence[ci]) != VK_SUCCESS) return;
        } else g->xt_used |= 1 << ci;
        g->cmd = tc;
        if (gpu_fault(g, vkResetCommandBuffer(tc, 0), "vkResetCommandBuffer")) { g->cmd = save; return; }
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (gpu_fault(g, vkBeginCommandBuffer(tc, &bi), "vkBeginCommandBuffer")) { g->cmd = save; return; }
        fill_copies(g, m, g->xslots, nl, 0, NULL);
        if (gpu_fault(g, vkEndCommandBuffer(tc), "vkEndCommandBuffer")) { g->cmd = save; return; }
        g->cmd = save;
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &tc;
        si.signalSemaphoreCount = 1; si.pSignalSemaphores = &g->xs[il];
        if (gpu_fault(g, vkResetFences(g->dev, 1, &g->xfence[ci]), "vkResetFences")) return;
        if (submit_one(g, g->tq, &si, g->xfence[ci]) != VK_SUCCESS) return;
    } else fill_copies(g, m, g->xslots, nl, 0, NULL);
    VkDeviceSize sb = g->scratch.addr;
    if (ngpu) {
        VkBufferCopy cw = {g->io_w2_off + (size_t)ip * g->io_layer_stride, s[S_W2] - sb, sizeof(float) * (VkDeviceSize)NA};
        record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cw);
        if (gpu_perm) {
            barrier(g);
            PcEw gath = {0}; gath.op = 17; gath.a = g->xg.addr; gath.b = s[S_X]; gath.c = s[S_W2];
            gath.count = ngpu * D; gath.n = D; gath.as = D; gath.bs = D;
            ew(g, gath);
        } else {
            if (ncpu) vkCmdFillBuffer(g->cmd, g->scratch.buf, s[S_DS] - sb, sizeof(float) * (VkDeviceSize)NA * D, 0);
            for (int o = 0; o < ngpu; o++) {   /* the rows of each expert together: one product per expert */
                VkBufferCopy c = {s[S_X] - sb + (VkDeviceSize)(g->xperm[o] / K) * D * 4, (VkDeviceSize)o * D * 4, (VkDeviceSize)D * 4};
                g->xreg[o] = c;
            }
            record_buffer_copy(g, &g->evidence.local_recorded, g->scratch.buf, g->xg.buf, (uint32_t)ngpu, g->xreg);
            barrier(g);
        }
    } else {
        barrier(g);
    }
    if (xtq) g->xsem_wait = g->xs[il];
    int ixp_dp4a_gu = 0, ixp_dp4a_dn = 0;
    if (dp4a_active(g) && ngpu) {
        for (int e = 0; e < E; e++) {
            if (slot[e] < 0 || cnt[e] <= 0 || !(cnt[e] < g->coop_min || !g->has_coop)) continue;
            if (!ixp_dp4a_gu && dp4a_mat_ok_t(&g->pgu, cnt[e], 0)) ixp_dp4a_gu = 1;
            if (!ixp_dp4a_dn && dp4a_mat_ok_t(&g->pdn, cnt[e], 0)) ixp_dp4a_dn = 1;
            if (ixp_dp4a_gu && ixp_dp4a_dn) break;
        }
    }
    if (ixp_dp4a_gu && 2 * MI >= 512 && !(2 * MI & 15)) {
        q8act_prep_begin(g);
        q8act_prep_add(g, g->xg.addr, D, ngpu, D);
        q8act_prep_end(g);
    }
    g->qx_no_mid = 1;
    group(g, 1);
    for (int e = 0; e < E; e++) {
        if (slot[e] < 0 || !cnt[e]) continue;
        GMat w = pool_sub(&g->pgu, slot[e], 2 * MI);
        mm(g, &w, g->xg.addr + (Addr)start[e] * D * 4, D, s[S_GU] + (Addr)start[e] * 2 * MI * 4, 2 * MI, cnt[e], 0, 0, 1);
    }
    group(g, 0);
    g->qx_no_mid = 0;
    group(g, 1);
    if (ngpu) {   /* SiTU, as in ink_moe_gpu */
        PcEw e = {0}; e.op = 8; e.a = s[S_HS]; e.b = s[S_GU]; e.count = ngpu * MI; e.n = MI; e.as = MI; e.bs = 2 * MI; e.f = k->situ_b; e.f2 = k->situ_lb; ew(g, e);
    }
    group(g, 0);
    {
        const InkLayer *IL = &k->L[ip];
        if (ngpu && !IL->ex_tier && (IL->had_mask & HAD_BIT_EX_HOT_DN) && IL->had_block && (MI % (int)IL->had_block) == 0) {
            PcEw he = {0}; he.op = 19; he.a = s[S_HS]; he.b = s[S_HS]; he.count = ngpu * MI; he.n = he.as = he.bs = MI;
            he.k = (int)IL->had_block; he.hc = (int)had_role_seed(IL->had_seed, ip, HAD_BIT_EX_HOT_DN);
            he.f = had_scale_for_block((int)IL->had_block);
            ew(g, he);
        }
    }
    if (ixp_dp4a_dn && D >= 512 && !(D & 15)) {
        q8act_prep_begin(g);
        q8act_prep_add(g, s[S_HS], MI, ngpu, MI);
        q8act_prep_end(g);
    }
    g->qx_no_mid = 1;
    group(g, 1);
    for (int e = 0; e < E; e++) {
        if (slot[e] < 0 || !cnt[e]) continue;
        GMat w = pool_sub(&g->pdn, slot[e], D);
        mm(g, &w, s[S_HS] + (Addr)start[e] * MI * 4, MI, g->xg.addr + (Addr)start[e] * D * 4, D, cnt[e], 0, 0, 1);
    }
    group(g, 0);
    g->qx_no_mid = 0;
    if (gpu_perm) {
        Addr inv_addr = s[S_W2] + (Addr)(2 * NA);
        Addr base_c = s[S_TOPW] < inv_addr ? s[S_TOPW] : inv_addr;
        PcEw cb = {0}; cb.op = 18; cb.a = s[S_Y]; cb.b = g->xg.addr; cb.c = base_c;
        cb.count = T * D; cb.n = D; cb.as = D;
        cb.bs = (int)((inv_addr - base_c) / 4);
        cb.hc = (int)((s[S_TOPW] - base_c) / 4);
        cb.es = D; cb.k = K;
        ew(g, cb);
    } else {
        if (ngpu) {   /* back into the router's order */
            for (int o = 0; o < ngpu; o++) {
                VkBufferCopy c = {(VkDeviceSize)o * D * 4, s[S_DS] - sb + (VkDeviceSize)g->xperm[o] * D * 4, (VkDeviceSize)D * 4};
                g->xreg[o] = c;
            }
            record_buffer_copy(g, &g->evidence.local_recorded, g->xg.buf, g->scratch.buf, (uint32_t)ngpu, g->xreg);
            barrier(g);
        }
        PcEw cb = {0}; cb.op = 5; cb.a = s[S_Y]; cb.b = s[S_DS]; cb.c = ngpu ? s[S_W2] : s[S_TOPW];
        cb.count = T * D; cb.n = D; cb.as = D; cb.bs = D; cb.es = D; cb.k = ngpu ? K : 0;
        ew(g, cb);
    }
    if (!ncpu) return;
    if (cmd_submit(g)) return;
    double tc = now_sec();
    m->loop_experts(m->user, ip, T, m->X, m->topi, m->topw, ngpu ? cpu : NULL, m->Y);
    memcpy(g->io.map + g->io_cp_off, m->Y, sizeof(float) * (size_t)T * D);
    double t1 = now_sec();
    g->t_cpu += t1 - tc;
    if (cmd_wait(g)) return;
    g->t_wait += now_sec() - t1;
    if (cmd_begin(g)) return;
    VkBufferCopy cp = {g->io_cp_off, s[S_CPUP] - sb, sizeof(float) * (VkDeviceSize)T * D};
    record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp);
    barrier(g);
    PcEw ad = {0}; ad.op = 1; ad.a = s[S_Y]; ad.b = s[S_CPUP]; ad.count = T * D; ad.n = D; ad.as = D; ad.bs = D; ad.hc = 1;
    ew(g, ad);
}

/* One visit of physical layer ip (cache slot il) on the T rows at cur; the layer output goes to out. Mirrors ink_layer on the CPU. */
static void ink_visit(Gpu *g, GpuGraph *m, int ip, int il, int T, int snap_n, Addr cur, Addr out, IBl *bl, int *npool, Addr msg) {
    const LoopGraph *k = m->ink; GInk *gi = g->ink; Addr *a = gi->a;
    const InkLayer *IL = &k->L[ip]; const GInkL *GL = &gi->L[ip]; const GInkV *V = &gi->V[il];
    int D = k->D, nh = k->nh, nkv = k->nkv, hd = k->hd, nrel = k->nrel, KV = nkv * hd, QH = nh * hd, pos0 = m->slot0, B = m->Bcap;
    Addr conv_k = V->conv, conv_v = conv_k + 4 * (Addr)KV * 3, conv_a = conv_k + 4 * (Addr)2 * KV * 3, conv_f = conv_k + 4 * (Addr)(2 * KV + D) * 3;
    Addr snap_k = snap_n > 0 ? V->conv_snap : 0;
    Addr snap_v = snap_n > 0 ? V->conv_snap + (Addr)SPEC_MAX * 4 * (Addr)KV * 3 : 0;
    Addr snap_a = snap_n > 0 ? V->conv_snap + (Addr)SPEC_MAX * 4 * (Addr)(2 * KV) * 3 : 0;
    Addr snap_f = snap_n > 0 ? V->conv_snap + (Addr)SPEC_MAX * 4 * (Addr)(2 * KV + D) * 3 : 0;
    Addr inp[3] = {cur, cur, cur}; int ins[3] = {D, D, D};
    const float s5 = 1.0f / sqrtf((float)(INK_NCV + 1)), s9 = 1.0f / sqrtf((float)(2 * INK_NCV + 1));
    if (IL->nres) {
        inorm(g, cur, D, a[I_CURN], D, 0, D, T);
        imix(g, bl, 0, a[I_CURN], GL->attn_res, a[I_MIXED], IL->nres, T);
        for (int j = 0; j < 3; j++) { inp[j] = a[I_MIXED] + 4 * (Addr)(IL->swa ? 0 : j) * D; ins[j] = IL->nres * D; }
    }
    if (msg)
        for (int j = 0; j < 3; j++) { ictl(g, GL, INK_CTL_Q + j, T, inp[j], ins[j], msg + 4 * (Addr)j * D, 4 * D, a[I_IN0 + j]); inp[j] = a[I_IN0 + j]; ins[j] = D; }
    Addr xn[3];
    group(g, 1);
    if (IL->swa && msg) { for (int j = 0; j < 3; j++) { inorm(g, inp[j], ins[j], a[I_XN0 + j], D, GL->attn_norm, D, T); xn[j] = a[I_XN0 + j]; } }
    else if (IL->swa) { inorm(g, inp[0], ins[0], a[I_XN0], D, GL->attn_norm, D, T); xn[0] = xn[1] = xn[2] = a[I_XN0]; }
    else {
        Addr nw[3] = {GL->q_inp_norm, GL->k_inp_norm, GL->v_inp_norm};
        for (int j = 0; j < 3; j++) { inorm(g, inp[j], ins[j], a[I_XN0 + j], D, nw[j], D, T); xn[j] = a[I_XN0 + j]; }
    }
    group(g, 0);
    if (dp4a_active(g) && xn[1] != xn[0] && (T < g->coop_min || !g->has_coop)) {
        q8act_prep_begin(g);
        q8act_prep_add(g, xn[0], D, T, D);
        q8act_prep_add(g, xn[1], D, T, D);
        q8act_prep_add(g, xn[2], D, T, D);
        q8act_prep_end(g);
    }
    group(g, 1);
    MMX(GL->wq, xn[0], a[I_Q]); MMX(GL->wgate, xn[0], a[I_GT]); MMX(GL->wrel, xn[0], a[I_RB]); MMX(GL->wsink, xn[0], a[I_SK]);
    MMX(GL->wk, xn[1], a[I_KB]); MMX(GL->wv, xn[2], a[I_VB]);
    if (!IL->swa) { MMX(GL->kcp, xn[1], a[I_DYNK]); MMX(GL->vcp, xn[2], a[I_DYNV]); }
    group(g, 0);
    group(g, 1);
    iconv(g, a[I_KB], GL->k_conv, IL->swa ? 0 : a[I_DYNK], conv_k, a[I_KC], snap_k, KV, T, nkv, snap_n, IL->swa ? s5 : s9);
    iconv(g, a[I_VB], GL->v_conv, IL->swa ? 0 : a[I_DYNV], conv_v, a[I_VC], snap_v, KV, T, nkv, snap_n, IL->swa ? s5 : s9);
    group(g, 0);
    Addr tau = IL->swa ? 0 : a[I_TAU];
    group(g, 1);
    ivec(g, 0, a[I_Q], QH, hd, a[I_Q], QH, hd, hd, nh, T, GL->q_clip, tau, k->qk_clip, 0, 0, 0, 0);
    ivec(g, 0, a[I_RB], nh * nrel, nrel, a[I_RB], nh * nrel, nrel, nrel, nh, T, GL->rel_clip, tau, k->rel_clip_max, 0, 0, 0, 0);
    ivec(g, 0, a[I_KC], KV, hd, V->kc, 0, 0, hd, nkv, T, 0, 0, k->qk_clip, 1, V->ring, pos0, KV);
    ivec(g, 1, a[I_VC], KV, hd, V->vc, 0, 0, hd, nkv, T, 0, 0, 0, 1, V->ring, pos0, KV);
    group(g, 0);
    PcIAttn pa = {a[I_Q], a[I_RB], a[I_SK], V->kc, V->vc, GL->rel_bias, a[I_GT], a[I_AO], nh, nkv, nrel, k->extent, pos0, IL->swa ? k->swa : 0, V->ring, KV};
    dispatch(g, PL_INKATTN, &pa, sizeof pa, (uint32_t)nh, (uint32_t)T);
    mm(g, &GL->wo, a[I_AO], QH, a[I_OB], D, T, 0, 0, 1);
    iconv(g, a[I_OB], GL->post_conv, 0, conv_a, a[I_OC], snap_a, D, T, 0, snap_n, s5);
    if (ip % k->block == 0) {   /* the first layer of a block starts a new stream */
        int sl = (*npool)++; Addr b = a[I_BLK] + (Addr)sl * B * D * 4;
        inorm(g, cur, D, b, D, 0, D, T);
        bl->slot[bl->cnt++] = sl;
        icopy(g, out, a[I_OC], T);
    } else { PcEw e = {0}; e.op = 9; e.a = out; e.b = cur; e.e = a[I_OC]; e.count = T * D; e.n = D; e.as = D; e.bs = D; e.es = D; ew(g, e); }
    inorm(g, out, D, a[I_CURN], D, 0, D, T);
    imix(g, bl, 0, a[I_CURN], GL->ffn_res, a[I_FF], 1, T);
    if (msg) ictl(g, GL, INK_CTL_FFN, T, a[I_FF], D, msg + 4 * (Addr)INK_CTL_FFN * D, 4 * D, a[I_FF]);
    inorm(g, a[I_FF], D, g->s[S_X], D, GL->ffn_norm, D, T);
    ink_moe_gpu(g, m, ip, il, T);
    if (gpu_failed(g)) return;
    iconv(g, g->s[S_Y], GL->ffn_conv, 0, conv_f, a[I_OC], snap_f, D, T, 0, snap_n, s5);
    PcEw e = {0}; e.op = 9; e.a = out; e.b = out; e.e = a[I_OC]; e.count = T * D; e.n = D; e.as = D; e.bs = D; e.es = D; ew(g, e);
    Addr cv = V->cvec ? V->cvec : GL->cvec;
    int cvk = V->cvec ? V->cvec_k : m->layers[ip].cvec_k;
    for (int ck = 0; cv && ck < cvk; ck++) {
        PcNorm p = {out, out, cv + (Addr)ck * (Addr)D * 4, D, D, D, D, D, 0,
                    m->cvec_mode == CVEC_ADD ? 3 : 2, 0, m->cvec_scale};
        dispatch(g, PL_NORM, &p, sizeof p, 1, (uint32_t)T);
    }
}

/* The T rows (embedded and normalised on the CPU: cur0, positions' tau) through all visits. rows > 0: the last rows' final hidden state
   (after the output norm) goes to out (rows x D); stop_after > 0: stop after that many visits and return the layer output instead. */
void gpu_ink_forward(Gpu *g, GpuGraph *m, int T, const float *cur0, const float *tau, int rows, int stop_after, int snap_n, float *out) {
    if (gpu_failed(g)) return;
    const LoopGraph *k = m->ink; GInk *gi = g->ink; Addr *a = gi->a;
    int D = k->D;
    size_t db = (size_t)D * 4;
    if (snap_n < 0) snap_n = 0;
    if (snap_n > SPEC_MAX) snap_n = SPEC_MAX;
    int run_hd = head_ink_prepare(g, m, rows, rows > 0 && stop_after <= 0);
    /* Count completed layer calls after the fence. */
    memcpy(g->io.map, cur0, (size_t)T * db);
    memcpy(g->io.map + g->io_rp_off, tau, sizeof(float) * (size_t)T);
    if (cmd_begin(g)) return;
    if (gi->reset_pending) {
        for (int v = 0; v < k->nvis; v++) vkCmdFillBuffer(g->cmd, gi->V[v].b.buf, gi->V[v].conv_off, gi->V[v].conv_bytes, 0);
        gi->reset_pending = 0;
    }
    VkBufferCopy c1 = {0, a[I_CUR0] - gi->sc.addr, (VkDeviceSize)T * db};
    VkBufferCopy c2 = {g->io_rp_off, a[I_TAU] - gi->sc.addr, sizeof(float) * (VkDeviceSize)T};
    record_io_copy(g, 1, g->io.buf, gi->sc.buf, 1, &c1);
    record_io_copy(g, 1, g->io.buf, gi->sc.buf, 1, &c2);
    if (g->self_draft && g->self_pool_dirty) {
        if (g->self_pool_bytes > 0) {
            VkDeviceSize po = (VkDeviceSize)D * 4u;
            VkBufferCopy cp_pool = {g->io_cp_off + po, g->s[S_CPUP] - g->scratch.addr + po, g->self_pool_bytes};
            record_io_copy(g, 1, g->io.buf, g->scratch.buf, 1, &cp_pool);
        }
        VkDeviceSize kvb = (VkDeviceSize)(k->nkv * k->hd) * 12u;
        VkDeviceSize db_c = (VkDeviceSize)k->D * 12u;
        for (int v = 0; v < k->nvis; v++) {
            const GInkV *V = &gi->V[v];
            VkBufferCopy sc[4] = {
                { V->conv_off,                   V->snap_off,                                                                kvb },
                { V->conv_off + kvb,             V->snap_off + (VkDeviceSize)SPEC_MAX * kvb,                                 kvb },
                { V->conv_off + 2 * kvb,         V->snap_off + (VkDeviceSize)(2 * SPEC_MAX) * kvb,                           db_c },
                { V->conv_off + 2 * kvb + db_c,  V->snap_off + (VkDeviceSize)(2 * SPEC_MAX) * kvb + (VkDeviceSize)SPEC_MAX * db_c, db_c }
            };
            record_buffer_copy(g, &g->evidence.local_recorded, V->b.buf, V->b.buf, 4, sc);
        }
        g->self_pool_dirty = 0;
    }
    barrier(g);
    IBl bl; memset(&bl, 0, sizeof bl);
    IBl bank; memset(&bank, 0, sizeof bank);
    int npool = 0, vis = 0, stopped = 0;
    Addr cur = a[I_CUR0], oth = a[I_CUR1];
#define VISIT(ip_, il_, msg_) do { ink_visit(g, m, (ip_), (il_), T, snap_n, cur, oth, &bl, &npool, (msg_)); if (gpu_failed(g)) return; Addr s_ = cur; cur = oth; oth = s_; \
                                   if (stop_after > 0 && ++vis >= stop_after) { stopped = 1; goto done; } } while (0)
    for (int ip = 0; ip < k->start; ip++) VISIT(ip, ip, 0);
    icopy(g, a[I_PRE], cur, T);
    int nprelude = bl.cnt;
    int n_passes = (g->self_draft && g->self_draft_passes > 0 && g->self_draft_passes < k->passes) ? g->self_draft_passes : k->passes;
    for (int pass = 0; pass < n_passes; pass++) {
        if (pass > 0) {
            inorm(g, cur, D, a[I_BOUTN], D, 0, D, T);
            bank.cnt = 0;
            for (int b = nprelude + 1; b < bl.cnt; b++) bank.slot[bank.cnt++] = bl.slot[b];
            icopy(g, cur, a[I_PRE], T);
            bl.cnt = nprelude;
        }
        for (int ip = k->start; ip < k->end; ip++) {
            int il = pass == 0 ? ip : k->NP + (pass - 1) * (k->end - k->start) + (ip - k->start);
            if (pass > 0) imix(g, &bank, 0, a[I_BOUTN], gi->L[ip].msg_query, a[I_MSG], 4, T);
            VISIT(ip, il, pass > 0 ? a[I_MSG] : 0);
        }
    }
    for (int ip = k->end; ip < k->NP; ip++) VISIT(ip, ip, 0);
done:
#undef VISIT
    if (rows > 0) {
        int t0 = T - rows;
        if (stopped) {
            VkBufferCopy cs = {cur + (Addr)t0 * db - gi->sc.addr, 0, (VkDeviceSize)rows * db};
            record_io_copy(g, 0, gi->sc.buf, g->io.buf, 1, &cs);
        } else {
            inorm(g, cur + (Addr)t0 * db, D, a[I_CURN], D, 0, D, rows);
            imix(g, &bl, t0, a[I_CURN], gi->out_res, a[I_FF], 1, rows);
            inorm(g, a[I_FF], D, g->s[S_X], D, gi->out_norm, D, rows);
            if (run_hd) head_cmds_from_x(g, m, rows);
            else copy_out(g, g->s[S_X], 0, (size_t)rows * db);
        }
    }
    wait_gpu(g, 0);
    if (gpu_failed(g)) return;
    ++g->pn;
    if (run_hd && !stopped) head_collect(g, m);
    else if (rows > 0) memcpy(out, g->io.map, (size_t)rows * db);
    if (g->dbg == 2) ++g->phase_forwards;
    if (!g->self_draft) pool_promote(g, m, 0);   /* (Inkling: no side queue, the copies go in now) */
}

/* M10.1: restore per-visit 3-tap convolution history from snapshot `row` (0 .. SPEC_MAX-1) on speculative rollback. */
void gpu_ink_restore_state(Gpu *g, int row) {
    if (!g || gpu_failed(g) || !g->ink || !g->m || !g->m->ink || row < 0 || row >= SPEC_MAX) return;
    const LoopGraph *k = g->m->ink;
    GInk *gi = g->ink;
    VkDeviceSize kvb = (VkDeviceSize)(k->nkv * k->hd) * 12u;
    VkDeviceSize db = (VkDeviceSize)k->D * 12u;
    if (cmd_begin(g)) return;
    for (int v = 0; v < k->nvis; v++) {
        const GInkV *V = &gi->V[v];
        VkBufferCopy cp[4] = {
            { V->snap_off + (VkDeviceSize)row * kvb,
              V->conv_off, kvb },
            { V->snap_off + (VkDeviceSize)(SPEC_MAX + row) * kvb,
              V->conv_off + kvb, kvb },
            { V->snap_off + (VkDeviceSize)(2 * SPEC_MAX) * kvb + (VkDeviceSize)row * db,
              V->conv_off + 2 * kvb, db },
            { V->snap_off + (VkDeviceSize)(2 * SPEC_MAX) * kvb + (VkDeviceSize)(SPEC_MAX + row) * db,
              V->conv_off + 2 * kvb + db, db }
        };
        record_buffer_copy(g, &g->evidence.local_recorded, V->b.buf, V->b.buf, 4, cp);
    }
    cmd_submit_wait(g);
}

/* M9.2: Inkling-2 per-visit KV + convolution state serialization for SrvRadix & /v1/sessions. */
int gpu_ink_state(Gpu *g, GpuGraph *m, int wr, int pos, gpu_io_fn io, void *ud) {
    if (!g || gpu_failed(g) || !g->ink || !m || !m->ink || !io || pos < 0 || pos > m->ctx) return -1;
    const LoopGraph *k = m->ink;
    GInk *gi = g->ink;
    size_t row_bytes = (size_t)k->nkv * (size_t)k->hd * 2;
    size_t conv_n = sizeof(float) * (size_t)k->nch * (INK_NCV - 1);
    size_t max_chunk = conv_n;
    for (int v = 0; v < k->nvis; v++) {
        int rows = (gi->V[v].ring && pos > gi->V[v].ring) ? gi->V[v].ring : pos;
        size_t kv_n = (size_t)rows * row_bytes;
        if (kv_n > max_chunk) max_chunk = kv_n;
    }
    if (!max_chunk) return 0;
    Buf tb;
    if (buf_create(g, GPU_MEM_STAGING, &tb, max_chunk, 1)) return -1;
    int bad = 0;
    for (int v = 0; v < k->nvis && !bad; v++) {
        const GInkV *V = &gi->V[v];
        int rows = (V->ring && pos > V->ring) ? V->ring : pos;
        size_t kv_n = (size_t)rows * row_bytes;
        if (kv_n > 0) {
            for (int kv = 0; kv < 2 && !bad; kv++) {
                Addr at = kv ? V->vc : V->kc;
                if (at < V->b.addr || kv_n > V->b.size || at - V->b.addr > V->b.size - kv_n) { bad = 1; break; }
                VkBufferCopy c = {0, 0, kv_n};
                if (wr) {
                    c.srcOffset = at - V->b.addr;
                    if (cmd_begin(g)) { bad = 1; break; }
                    record_io_copy(g, 0, V->b.buf, tb.buf, 1, &c);
                    bad = cmd_submit_wait(g) || io(ud, tb.map, kv_n, 1);
                } else {
                    c.dstOffset = at - V->b.addr;
                    bad = io(ud, tb.map, kv_n, 0);
                    if (!bad) {
                        if (cmd_begin(g)) { bad = 1; break; }
                        record_io_copy(g, 1, tb.buf, V->b.buf, 1, &c);
                        bad = cmd_submit_wait(g);
                    }
                }
            }
        }
        if (!bad && conv_n > 0) {
            if (V->conv_off + conv_n > V->b.size) { bad = 1; break; }
            VkBufferCopy c = {0, 0, conv_n};
            if (wr) {
                c.srcOffset = V->conv_off;
                if (cmd_begin(g)) { bad = 1; break; }
                record_io_copy(g, 0, V->b.buf, tb.buf, 1, &c);
                bad = cmd_submit_wait(g) || io(ud, tb.map, conv_n, 1);
            } else {
                c.dstOffset = V->conv_off;
                bad = io(ud, tb.map, conv_n, 0);
                if (!bad) {
                    if (cmd_begin(g)) { bad = 1; break; }
                    record_io_copy(g, 1, tb.buf, V->b.buf, 1, &c);
                    bad = cmd_submit_wait(g);
                }
            }
        }
    }
    buf_free(g, &tb);
    if (!bad && !wr) gi->reset_pending = 0;
    return bad ? -1 : 0;
}

/* ================================================================== DFlash draft on the GPU
   The draft's weights, its key/value cache and the target features it reads stay in GPU memory. gpu_run_layers copies the
   taps of the GPU layers straight into the feature rows; the taps of CPU layers and the final mix go up at the next commit.
   One command buffer appends the accepted context rows to the draft's cache and runs the noise block through the draft
   layers: only the R input rows go up and the R - 1 normed output rows come back. The output head and the DFlash2 candidate
   selector stay on the CPU (model_dflash_draft). The arithmetic is the CPU path's, except that the noise rows' keys and
   values are rounded to f16 like the context's. */
#define GDF_LAYERS 16
#define GDF_CAP 8
typedef struct { GMat q, k, v, o, gate, up, down, ac, mc; Addr in_norm, post_norm, q_norm, k_norm, ac_base, mc_base, kc, vc; } GDfL;
enum { D_X, D_XN, D_CX, D_DYN, D_Q, D_QH, D_K, D_V, D_O, D_Y, D_GU, D_HS, D_PART, D_FEAT, D_RP, D_INVF, D_N };
struct GDf {
    Buf w, st, io;
    GMat fc; Addr hnorm, norm;
    GDfL L[GDF_LAYERS];
    Addr a[D_N];
    int rows, kvrows, cpu_slot[GDF_CAP], ncpu;
    size_t io_x, io_out, io_rp, io_feat;
    VkBufferCopy *reg;
};
typedef struct { Addr x, y, base, dyn; int32_t H, K, cg, R, off; } PcDfConv;
#define GDF_R (SPEC_MAX + 1)

static void head_draft(Gpu *g, Addr x, int n);
static void head_draft_ids(Gpu *g, int n);
static void head_draft_clear(Gpu *g);
static void df_free(Gpu *g) {
    struct GDf *d = g->dfg;
    if (!d) return;
    rep_clear(g);
    buf_free(g, &d->w); buf_free(g, &d->st); buf_free(g, &d->io);
    free(d->reg); free(d);
    g->dfg = NULL;
}
static int df_type_ok(const QMat *q) {
    if (!q->data) return 0;
    int t = weight_rp_base(q->type);
    return q->cols % 4 == 0 && (t == WT_F32 || t == WT_Q8 || t == WT_Q4 || t == WT_IQ4NL || t == WT_KF4 || t == WT_Q3 || t == WT_Q2A || (t == WT_TQ2 && (q->cols % QBLOCK) == 0) || (t == WT_MXFP4 && (q->cols % QBLOCK) == 0) || (t == WT_EXL3 && (q->rows % 128) == 0 && (q->cols % 256) == 0));
}
static int df_dw(const DraftGraph *df) { return df->v2 ? 2 * df->conv_k * (df->H / df->conv_group) : 1; }
/* every draft matrix in upload order (layer l: q k v o gate up down [ac mc]) */
static int df_mats(const DraftGraph *df, struct GDf *d, MatRef *mr) {
    int n = 0;
    mr[n].m = &df->fc; mr[n++].g = d ? &d->fc : NULL;
    for (int l = 0; l < df->NL; l++) {
        const DLayer *L = &df->L[l];
        GDfL *G = d ? &d->L[l] : NULL;
#define DMR(f, gf) do { mr[n].m = &L->f; mr[n++].g = G ? &G->gf : NULL; } while (0)
        DMR(q, q); DMR(k, k); DMR(v, v); DMR(o, o); DMR(gate, gate); DMR(up, up); DMR(down, down);
        if (df->v2) { DMR(ac_proj, ac); DMR(mc_proj, mc); }
#undef DMR
    }
    return n;
}
static VkDeviceSize df_vec_bytes(const DraftGraph *df) {
    VkDeviceSize s = 2 * VEC(df->H);
    for (int l = 0; l < df->NL; l++) s += 2 * VEC(df->H) + 2 * VEC(df->hd) + (df->v2 ? 2 * VEC((size_t)2 * df->conv_k * df->H) : 0);
    return s;
}
static VkDeviceSize df_state_layout(const GpuGraph *m, Addr base, Addr *a, Addr *kv) {
    const DraftGraph *df = &m->df;
    size_t Rm = GDF_R, rows = m->Bcap > GDF_R ? (size_t)m->Bcap : GDF_R, H = (size_t)df->H, kvw = (size_t)df->nkv * df->hd;
    size_t qw = (size_t)df->nh * df->hd, kvrows = (size_t)m->ctx + GDF_R + 1;
    size_t n[D_N];
    n[D_X] = Rm * H; n[D_XN] = rows * H; n[D_CX] = Rm * H; n[D_DYN] = Rm * df_dw(df); n[D_Q] = Rm * qw; n[D_QH] = Rm * qw;
    n[D_K] = rows * kvw; n[D_V] = rows * kvw; n[D_O] = Rm * qw; n[D_Y] = Rm * H; n[D_GU] = Rm * 2 * df->I; n[D_HS] = Rm * df->I;
    n[D_PART] = Rm * df->nh * ATT_SPLIT_MAX * (df->hd + 2); n[D_FEAT] = (size_t)m->Bcap * df->feat_w;
    n[D_RP] = kvrows * 3; n[D_INVF] = (size_t)df->rot / 2 + 1;
    VkDeviceSize off = 0;
    for (int i = 0; i < D_N; i++) { if (a) a[i] = base + off; off += VEC(n[i]); }
    VkDeviceSize kvb = ALIGN((VkDeviceSize)kvrows * kvw * 2);
    for (int l = 0; l < df->NL; l++) {
        if (kv) { kv[2 * l] = base + off; kv[2 * l + 1] = base + off + kvb; }
        off += 2 * kvb;
    }
    return off;
}
/* GPU memory the draft needs; 0 = it cannot run there (a matrix type or size the GPU code does not have) */
uint64_t gpu_df_bytes(const GpuGraph *m) {
    const DraftGraph *df = &m->df;
    if (!df->present || df->NL > GDF_LAYERS || df->ncap > GDF_CAP || df->hd > 512 || df->rot > 512) return 0;
    MatRef mr[2 + 9 * GDF_LAYERS];
    int nm = df_mats(df, NULL, mr);
    VkDeviceSize w = 0;
    for (int i = 0; i < nm; i++) { if (!df_type_ok(mr[i].m)) return 0; w += mat_bytes(mr[i].m); }
    return w + df_vec_bytes(df) + df_state_layout(m, 0, NULL, NULL);
}
void gpu_df_want(Gpu *g, GpuGraph *m, int force) {
    g->df_need = gpu_df_bytes(m); g->df_force = force;
    g->df_fit = g->df_need && g->df_need <= gpu_usable_bytes(g);
}
int gpu_df_setup(Gpu *g, GpuGraph *m) {
    g->evidence.draft_attempted = 1;
    DraftGraph *df = &m->df;
    rep_clear(g);
    if (!g->df_need) { fprintf(stderr, "gpu: the DFlash draft's matrix types are not supported by the GPU code; it runs on the CPU\n"); return -1; }
    if (!g->df_fit) { fprintf(stderr, "gpu: the DFlash draft (%.2f GB) does not fit next to the model; it runs on the CPU\n", g->df_need / 1e9); return -1; }
    struct GDf *d = (struct GDf *)calloc(1, sizeof *d);
    double t0 = now_sec();
    int H = df->H;
    d->rows = m->Bcap > GDF_R ? m->Bcap : GDF_R;
    d->kvrows = m->ctx + GDF_R + 1;
    g->dfg = d;
    int made_stage = !g->stage.buf;
    if (made_stage && !g->uma && buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1)) goto fail;
    MatRef mr[2 + 9 * GDF_LAYERS];
    int nm = df_mats(df, d, mr);
    VkDeviceSize wsz = df_vec_bytes(df);
    for (int i = 0; i < nm; i++) wsz += mat_bytes(mr[i].m);
    Addr kv[2 * GDF_LAYERS];
    VkDeviceSize ssz = df_state_layout(m, 0, NULL, NULL);
    if (buf_create(g, GPU_MEM_DRAFT_WEIGHTS, &d->w, wsz, g->uma) || buf_create(g, GPU_MEM_DRAFT_WORK, &d->st, ssz, 0)) goto fail;
    df_state_layout(m, d->st.addr, d->a, kv);
    VkDeviceSize off = 0;
    for (int i = 0; i < nm; i++) if (upload_mat(g, &d->w, &off, mr[i].m, mr[i].g)) goto fail;
    float *tmp = (float *)malloc(sizeof(float) * (size_t)(df->hd > H ? df->hd : H));
#define DVEC(ptr, cnt, dst) do { if (upload(g, &d->w, off, (ptr), (VkDeviceSize)(cnt) * 4)) { free(tmp); goto fail; } (dst) = d->w.addr + off; off += VEC(cnt); } while (0)
    DVEC(df->hidden_norm, H, d->hnorm); DVEC(df->norm, H, d->norm);
    for (int l = 0; l < df->NL; l++) {
        const DLayer *L = &df->L[l]; GDfL *G = &d->L[l];
        DVEC(L->in_norm, H, G->in_norm); DVEC(L->post_norm, H, G->post_norm);
        /* qkprep multiplies by (1 + w): upload w - 1 for the draft's plain-w norms */
        for (int i = 0; i < df->hd; i++) tmp[i] = L->q_norm[i] - 1.0f;
        DVEC(tmp, df->hd, G->q_norm);
        for (int i = 0; i < df->hd; i++) tmp[i] = L->k_norm[i] - 1.0f;
        DVEC(tmp, df->hd, G->k_norm);
        if (df->v2) { DVEC(L->ac_base, (size_t)2 * df->conv_k * H, G->ac_base); DVEC(L->mc_base, (size_t)2 * df->conv_k * H, G->mc_base); }
        G->kc = kv[2 * l]; G->vc = kv[2 * l + 1];
    }
#undef DVEC
    free(tmp);
    if (upload(g, &d->st, d->a[D_INVF] - d->st.addr, df->inv_freq, sizeof(float) * (size_t)(df->rot / 2))) goto fail;
    if (stage_flush(g)) goto fail;
    if (made_stage) buf_free(g, &g->stage);
    {   /* host-visible exchange: input rows, output rows, RoPE positions, CPU-captured features */
        size_t o = 0;
        d->io_x = o; o += ALIGN((size_t)GDF_R * H * 4);
        d->io_out = o; o += ALIGN((size_t)GDF_R * H * 4);
        d->io_rp = o; o += ALIGN((size_t)(m->Bcap + GDF_R) * 12);
        d->io_feat = o; o += ALIGN((size_t)m->Bcap * df->feat_w * 4);
        if (buf_create(g, GPU_MEM_IO, &d->io, o, 1)) goto fail;
    }
    /* capture slots that gpu_run_layers fills; the others come from the CPU */
    for (int s = 0; s < df->ncap; s++) {
        int on_gpu = 0;
        for (int l = m->gpu_first; l < m->gpu_last; l++) on_gpu |= df->cap_attn[l] == s || df->cap_after[l] == s;
        if (!on_gpu) d->cpu_slot[d->ncpu++] = s;
    }
    d->reg = (VkBufferCopy *)malloc(sizeof(VkBufferCopy) * (size_t)m->Bcap * GDF_CAP + 4);
    fprintf(stderr, "gpu: DFlash draft (%d layers, %.2f GB with its cache) in GPU memory, set up in %.1f s\n", df->NL,
            (wsz + ssz) / 1e9, now_sec() - t0);
    return 0;
fail:
    fprintf(stderr, "gpu: could not set up the DFlash draft in GPU memory; it runs on the CPU\n");
    if (made_stage) buf_free(g, &g->stage);
    g->ncopies = 0; g->stage_used = 0;
    df_free(g);
    return -1;
}
/* a capture slot of the T rows just computed (src: T x D) into the feature rows */
static void df_tap(Gpu *g, GpuGraph *m, Addr src, int slot, int T) {
    int D = m->c[C_HIDDEN];
    PcEw e = {0}; e.op = 6; e.a = g->dfg->a[D_FEAT] + 4 * (Addr)slot * D; e.b = src;
    e.count = T * D; e.n = D; e.as = m->df.feat_w; e.bs = D;
    ew(g, e);
}
static void df_norm(Gpu *g, Addr x, Addr y, Addr w, int n, int T, float eps) {   /* y = x / rms(x) * w */
    PcNorm p = {x, y, w, n, n, n, 0, 0, 0, 0, 0, eps};
    dispatch(g, PL_NORM, &p, sizeof p, 1, (uint32_t)T);
}
static void df_add(Gpu *g, Addr x, Addr y, int n, int T) {   /* x += y */
    PcEw e = {0}; e.op = 1; e.a = x; e.b = y; e.count = T * n; e.n = n; e.as = n; e.bs = n; e.hc = 1;
    ew(g, e);
}
static void df_conv(Gpu *g, const DraftGraph *df, Addr x, Addr y, Addr base, Addr dyn, int R, int off) {
    PcDfConv p = {x, y, base, dyn, df->H, df->conv_k, df->conv_group, R, off};
    dispatch(g, PL_DFCONV, &p, sizeof p, (uint32_t)((R * df->H + 255) / 256), 1);
}
/* Appends cT context rows (target positions cslot0.., feature rows 0..cT-1 of the last forward) to the draft cache at
   row crow, then (R > 0) runs the noise block x (R x H) at cache rows drow.. with RoPE positions p0..; out gets the
   final-normed rows 1..R-1. */
void gpu_df_run(Gpu *g, GpuGraph *m, int crow, int cslot0, int cT, int drow, int R, int p0, const float *x, float *out) {
    if (gpu_failed(g)) { head_draft_clear(g); return; }
    struct GDf *d = g->dfg;
    DraftGraph *df = &m->df;
    int H = df->H, nh = df->nh, nkv = df->nkv, hd = df->hd, I = df->I, D = m->c[C_HIDDEN], fw = df->feat_w;
    int qw = nh * hd, kvw = nkv * hd, dw = df_dw(df);
    Addr *a = d->a;
    if (cmd_begin(g)) { head_draft_clear(g); return; }
    int *rp = (int *)(d->io.map + d->io_rp);
    for (int t = 0; t < cT; t++) memcpy(rp + 3 * t, m->rp + 3 * (size_t)(cslot0 + t), 12);
    for (int t = 0; t < R; t++) rp[3 * (cT + t)] = rp[3 * (cT + t) + 1] = rp[3 * (cT + t) + 2] = p0 + t;
    VkDeviceSize rp0 = a[D_RP] - d->st.addr;
    if (cT > 0) { VkBufferCopy c = {d->io_rp, rp0 + 12 * (VkDeviceSize)crow, 12 * (VkDeviceSize)cT}; record_io_copy(g, 1, d->io.buf, d->st.buf, 1, &c); }
    if (R > 0) {
        VkBufferCopy c = {d->io_rp + 12 * (VkDeviceSize)cT, rp0 + 12 * (VkDeviceSize)drow, 12 * (VkDeviceSize)R};
        record_io_copy(g, 1, d->io.buf, d->st.buf, 1, &c);
        memcpy(d->io.map + d->io_x, x, sizeof(float) * (size_t)R * H);
        VkBufferCopy cx = {d->io_x, a[D_X] - d->st.addr, sizeof(float) * (VkDeviceSize)R * H};
        record_io_copy(g, 1, d->io.buf, d->st.buf, 1, &cx);
    }
    if (cT > 0 && d->ncpu) {   /* the CPU's capture slots */
        int nr = 0;
        for (int t = 0; t < cT; t++)
            for (int i = 0; i < d->ncpu; i++) {
                size_t o = (size_t)t * fw + (size_t)d->cpu_slot[i] * D;
                memcpy(d->io.map + d->io_feat + 4 * o, df->feat + o, sizeof(float) * D);
                d->reg[nr].srcOffset = d->io_feat + 4 * o; d->reg[nr].dstOffset = a[D_FEAT] - d->st.addr + 4 * o; d->reg[nr].size = 4 * (VkDeviceSize)D;
                nr++;
            }
        record_io_copy(g, 1, d->io.buf, d->st.buf, (uint32_t)nr, d->reg);
    }
    barrier(g);
    if (cT > 0) {
        mm(g, &d->fc, a[D_FEAT], fw, a[D_XN], H, cT, 0, 0, 1);
        df_norm(g, a[D_XN], a[D_XN], d->hnorm, H, cT, df->eps);
        for (int l = 0; l < df->NL; l++) {
            GDfL *G = &d->L[l];
            group(g, 1);
            mm(g, &G->k, a[D_XN], H, a[D_K], kvw, cT, 0, 0, 1);
            mm(g, &G->v, a[D_XN], H, a[D_V], kvw, cT, 0, 0, 1);
            group(g, 0);
            PcQk k = {a[D_K], G->kc, G->k_norm, a[D_RP], a[D_INVF], a[D_V], G->vc, hd, kvw, hd, 0, kvw, df->rot, 0, 0, crow, 1, 0, df->eps, 0, hd * 2};
            dispatch(g, PL_QKPREP, &k, sizeof k, (uint32_t)nkv, (uint32_t)cT);
        }
    }
    if (R > 0) {
        for (int l = 0; l < df->NL; l++) {
            GDfL *G = &d->L[l];
            const DLayer *L = &df->L[l];
            df_norm(g, a[D_X], a[D_XN], G->in_norm, H, R, df->eps);
            Addr ain = a[D_XN];
            if (df->v2) {
                mm(g, &G->ac, a[D_XN], H, a[D_DYN], dw, R, 0, 0, 1);
                df_conv(g, df, a[D_XN], a[D_CX], G->ac_base, a[D_DYN], R, 0);
                ain = a[D_CX];
            }
            group(g, 1);
            mm(g, &G->q, ain, H, a[D_Q], qw, R, 0, 0, 1);
            mm(g, &G->k, ain, H, a[D_K], kvw, R, 0, 0, 1);
            mm(g, &G->v, ain, H, a[D_V], kvw, R, 0, 0, 1);
            group(g, 0);
            group(g, 1);
            PcQk q = {a[D_Q], a[D_QH], G->q_norm, a[D_RP], a[D_INVF], 0, 0, hd, qw, hd, qw, hd, df->rot, 0, 0, drow, 0, 0, df->eps};
            dispatch(g, PL_QKPREP, &q, sizeof q, (uint32_t)nh, (uint32_t)R);
            PcQk k = {a[D_K], G->kc, G->k_norm, a[D_RP], a[D_INVF], a[D_V], G->vc, hd, kvw, hd, 0, kvw, df->rot, 0, 0, drow, 1, 0, df->eps, 0, hd * 2};
            dispatch(g, PL_QKPREP, &k, sizeof k, (uint32_t)nkv, (uint32_t)R);
            group(g, 0);
            /* the CPU's window starts at RoPE position p0 + t - window + 1; here row drow + t stands for position p0 + t */
            int win = 0;
            if (!L->full) { win = df->window + drow - p0; if (win < 1) win = 1; }
            PcAttn at = {a[D_QH], G->kc, G->vc, 0, a[D_O], 0, a[D_PART], nh, nkv, hd, drow, 0, 1, 0, 1, 0, hd * 2, 0, 1.0f, 1, 0, 0, win};
            int npos = drow + R, chunk = 256, nsplit = 1;
            if (win && npos > win + R) npos = win + R;
            if (npos > 2 * chunk) {
                nsplit = (npos + chunk - 1) / chunk;
                if (nsplit > ATT_SPLIT_MAX) { chunk = (((npos + ATT_SPLIT_MAX - 1) / ATT_SPLIT_MAX) + 63) / 64 * 64; nsplit = (npos + chunk - 1) / chunk; }
            }
            if (nsplit > 1) {
                at.nsplit = nsplit; at.chunk = chunk; at.mode = 1;
                dispatch(g, PL_ATTN, &at, sizeof at, (uint32_t)(nh * nsplit), (uint32_t)R);
                at.mode = 2;
            }
            dispatch(g, PL_ATTN, &at, sizeof at, (uint32_t)nh, (uint32_t)R);
            mm(g, &G->o, a[D_O], qw, a[D_Y], H, R, 0, 0, 1);
            if (df->v2) { df_conv(g, df, a[D_Y], a[D_CX], G->ac_base, a[D_DYN], R, df->conv_k); df_add(g, a[D_X], a[D_CX], H, R); }
            else df_add(g, a[D_X], a[D_Y], H, R);
            df_norm(g, a[D_X], a[D_XN], G->post_norm, H, R, df->eps);
            Addr min = a[D_XN];
            if (df->v2) {
                mm(g, &G->mc, a[D_XN], H, a[D_DYN], dw, R, 0, 0, 1);
                df_conv(g, df, a[D_XN], a[D_CX], G->mc_base, a[D_DYN], R, 0);
                min = a[D_CX];
            }
            group(g, 1);
            mm(g, &G->gate, min, H, a[D_GU], 2 * I, R, 0, 0, 1);
            mm(g, &G->up, min, H, a[D_GU] + 4 * (Addr)I, 2 * I, R, 0, 0, 1);
            group(g, 0);
            PcEw e = {0}; e.op = 0; e.a = a[D_HS]; e.b = a[D_GU]; e.count = R * I; e.n = I; e.as = I; e.bs = 2 * I; ew(g, e);
            mm(g, &G->down, a[D_HS], I, a[D_Y], H, R, 0, 0, 1);
            if (df->v2) { df_conv(g, df, a[D_Y], a[D_CX], G->mc_base, a[D_DYN], R, df->conv_k); df_add(g, a[D_X], a[D_CX], H, R); }
            else df_add(g, a[D_X], a[D_Y], H, R);
        }
        if (R > 1) {
            df_norm(g, a[D_X] + 4 * (Addr)H, a[D_XN], d->norm, H, R - 1, df->eps);
            if (out) {
                VkBufferCopy c = {a[D_XN] - d->st.addr, d->io_out, sizeof(float) * (VkDeviceSize)(R - 1) * H};
                record_io_copy(g, 0, d->st.buf, d->io.buf, 1, &c);
            }
            head_draft(g, a[D_XN], R - 1);
        }
    }
    wait_gpu(g, 0);
    if (gpu_failed(g)) { head_draft_clear(g); return; }
    if (R > 1 && out) memcpy(out, d->io.map + d->io_out, sizeof(float) * (size_t)(R - 1) * H);
    head_draft_ids(g, R - 1);
}
/* the draft cache's first `rows` rows, for snapshots (as gpu_state_layer) */
int gpu_df_state(Gpu *g, GpuGraph *m, int wr, int rows, gpu_io_fn io, void *ud) {
    if (!g || gpu_failed(g) || !m || !io || rows < 0 || rows > m->ctx) return -1;
    struct GDf *d = g->dfg;
    if (!d) return -1;
    DraftGraph *df = &m->df;
    size_t n = (size_t)rows * df->nkv * df->hd * 2;
    if (!n) return 0;
    Buf tb;
    if (buf_create(g, GPU_MEM_STAGING, &tb, n, 1)) return -1;
    int bad = 0;
    for (int l = 0; l < df->NL && !bad; l++)
        for (int kv = 0; kv < 2 && !bad; kv++) {
            Addr at = kv ? d->L[l].vc : d->L[l].kc;
            if (at < d->st.addr || n > d->st.size || at - d->st.addr > d->st.size - n) { bad = 1; break; }
            VkBufferCopy c = {0, 0, n};
            if (wr) {
                c.srcOffset = at - d->st.addr;
                if (cmd_begin(g)) { bad = 1; break; } record_io_copy(g, 0, d->st.buf, tb.buf, 1, &c);
                bad = cmd_submit_wait(g) || io(ud, tb.map, n, 1);
            } else {
                c.dstOffset = at - d->st.addr;
                bad = io(ud, tb.map, n, 0);
                if (!bad) { if (cmd_begin(g)) { bad = 1; break; } record_io_copy(g, 1, tb.buf, d->st.buf, 1, &c); bad = cmd_submit_wait(g); }
            }
        }
    buf_free(g, &tb);
    return bad ? -1 : 0;
}

/* ================================================================== the output head in GPU memory
   The final norm (or Qwen4's final stream mix) and lm_head run right after the last layer, in the same submit. Then either the
   logits rows come back (mode 1), or the pick shader keeps the K best words of each row (soft cap, presence penalty and up to 4
   banned words applied first) and only those come back (mode 2): a few hundred bytes per row instead of the whole vocabulary.
   Placed only when everything else (layers, caches, the hot-expert cache, a draft) already has its memory and the head still
   leaves HEAD_MARGIN free; it is one buffer of its own (wb) so it can be given back later. */
#define HEAD_ROWS (SPEC_MAX + 1)
#define HEAD_MARGIN GPU_HEAD_MARGIN
#define DRAW_N (64 + 4 * HEAD_ROWS)   /* pick.comp's draw area: u[0..31], Gumbel seeds[32..63], then 4 results per row */
typedef struct { Addr logits, part, seen, tok, outp, draw; int32_t V, K, chunk, nchunk, mode, spec, nban, per; float pen, cap, temp, topp; int32_t ban[4]; Addr dyn; } PcPick;
struct GHead {
    Buf wb, st, io;              /* lm_head + final norm (device), logits + pick scratch (device), exchange area (host) */
    GMat mat; Addr norm; GHc hc;
    GMat emb; Buf emb_buf; int has_emb;   /* M1.3a: tied (aliases mat) or uploaded embedding matrix for GPU-chained decode */
    GMat gple_proj, gple_emb; Addr gple_norm; Buf gple_buf; int has_gple; /* M12.1: on-GPU Gemma 4 GPLE for chained decode */
    Addr logits, part, seen, tok, outp, draw;
    size_t io_x, io_out, io_seen, io_tok, io_log, io_draw;
    int V, chunk, nchunk, per0, per1, seen_dirty;
    GpuHeadReq req; int served;
    int *df_ids;                 /* gpu_df_run: the draft's best word per row goes here */
    Pick *df_picks; int df_k;    /* gpu_df_run: top-K draft picks per row (when non-NULL) */
};
static int head_type_ok(const QMat *q) {
    if (gguf_k_type(q->type)) return q->data && q->cols > 0 && q->cols % 256 == 0;
    return df_type_ok(q);
}
static int chain_emb_type_ok(int t) {
    t = weight_rp_base(t);
    return t == WT_F32 || t == WT_Q8 || t == WT_Q4 || t == WT_IQ4NL ||
           t == WT_KF4 || t == WT_GG_Q4_K || t == WT_GG_Q6_K;
}
static VkDeviceSize head_bytes(const GpuGraph *m, int *chunk, int *nchunk, int *per0, int *per1) {
    int V = m->c[C_VOCAB], per = 16, nc;
    for (;;) { nc = (V + 256 * per - 1) / (256 * per); if (nc * PICK_MAX <= 256 * 32 || per >= 32) break; per *= 2; }
    if (nc * PICK_MAX > 256 * 32) return 0;
    if (chunk) { *chunk = 256 * per; *nchunk = nc; *per0 = per; *per1 = (nc * PICK_MAX + 255) / 256; }
    QMat h = m->lm_head;
    h.rows = (h.type == WT_EXL3) ? (((int64_t)V + 127) & ~(int64_t)127) : V;
    VkDeviceSize w = mat_bytes(&h) + VEC(m->W);
    if (m->HCn > 1) w += mat_bytes(&m->final_hc.down) + mat_bytes(&m->final_hc.up);
    return w + VEC((size_t)HEAD_ROWS * V) + VEC((size_t)HEAD_ROWS * nc * PICK_MAX * 2) + VEC(V / 32 + 1) + VEC(HEAD_ROWS)
             + VEC((size_t)HEAD_ROWS * (2 * PICK_MAX + 1)) + VEC(DRAW_N);
}
void gpu_head_free(Gpu *g) {
    struct GHead *h = g ? g->hd : NULL;
    if (!h || gpu_failed(g)) return;
    rep_clear(g);
    buf_free(g, &h->gple_buf); buf_free(g, &h->emb_buf); buf_free(g, &h->wb); buf_free(g, &h->st); buf_free(g, &h->io);
    free(h); g->hd = NULL;
}
int gpu_head_setup(Gpu *g, GpuGraph *m, int verbose) {
    if (g) g->evidence.head_attempted = 1;
    int V = m->c[C_VOCAB], D = m->c[C_HIDDEN], chunk, nc, per0, per1;
    if (!g || m->gpu_last != m->c[C_LAYERS] || m->gpu_last <= m->gpu_first) return -1;
    rep_clear(g);
    QMat lh = m->lm_head;
    lh.rows = (lh.type == WT_EXL3) ? (((int64_t)V + 127) & ~(int64_t)127) : V;
    if (!head_type_ok(&lh) || m->lm_head.rows < lh.rows || (!m->ink && m->HCn > 1 && (!head_type_ok(&m->final_hc.down) || !head_type_ok(&m->final_hc.up)))) {
        if (verbose) fprintf(stderr, "gpu: the output head's matrix type has no GPU code; it stays on the CPU\n");
        return -1;
    }
    VkDeviceSize need = head_bytes(m, &chunk, &nc, &per0, &per1), budget = gpu_usable_bytes(g);
    if (!need) return -1;
    VkDeviceSize grow = 0;   /* the key/value caches still to grow to the whole context (kv_grow): the head may not take that memory */
    if (!m->ink) {
        for (int l = g->first; l < g->last; l++) {
            const Layer *L = &m->layers[l];
            if (g->L[l].on && L->full && L->kv_src < 0 && !g->L[l].vkv_on && g->kv_cap < m->ctx) grow += kv_bytes(m, L, m->ctx) - kv_bytes(m, L, g->kv_cap);
        }
    }
    if (g->dev_alloc + grow + need + HEAD_MARGIN > budget) {
        if (verbose) fprintf(stderr, "gpu: the output head (%.2f GB) stays on the CPU: it would leave less than %d MB of GPU memory free next to the layers and caches\n",
                             need / 1e9, (int)(HEAD_MARGIN >> 20));
        return -1;
    }
    QMat em = m->embed; em.rows = V;
    int want_emb = !m->ink && (m->lm_head.data != m->embed.data) && (!m->HCn || m->HCn == 1) &&
                   m->embed.data && m->embed.rows >= V && head_type_ok(&em) && chain_emb_type_ok(em.type) &&
                   (g->dev_alloc + grow + need + mat_bytes(&em) + HEAD_MARGIN <= budget);
    VkDeviceSize emb_extra = want_emb ? mat_bytes(&em) : 0;
    QMat gp_emb = m->gple_embed, gp_proj = m->gple_proj;
    if (gp_emb.rows > V) gp_emb.rows = V;
    VkDeviceSize gple_sz = (m->gple_dim > 0 && gp_emb.data && gp_proj.data && m->gple_norm) ?
                           (mat_bytes(&gp_proj) + mat_bytes(&gp_emb) + VEC(m->gple_dim)) : 0;
    int want_gple = m->gple_dim > 0 && gple_sz > 0 && (!m->HCn || m->HCn == 1) &&
                    head_type_ok(&gp_proj) && head_type_ok(&gp_emb) && chain_emb_type_ok(gp_emb.type) &&
                    (g->dev_alloc + grow + need + emb_extra + gple_sz + HEAD_MARGIN <= budget);
    struct GHead *h = (struct GHead *)calloc(1, sizeof *h);
    h->V = V; h->chunk = chunk; h->nchunk = nc; h->per0 = per0; h->per1 = per1;
    VkDeviceSize wsz = mat_bytes(&lh) + (m->ink ? 0 : VEC(m->W)) + (!m->ink && m->HCn > 1 ? mat_bytes(&m->final_hc.down) + mat_bytes(&m->final_hc.up) : 0);
    VkDeviceSize sz[6] = {VEC((size_t)HEAD_ROWS * V), VEC((size_t)HEAD_ROWS * nc * PICK_MAX * 2), VEC(V / 32 + 1), VEC(HEAD_ROWS),
                          VEC((size_t)HEAD_ROWS * (2 * PICK_MAX + 1)), VEC(DRAW_N)};
    VkDeviceSize ssz = sz[0] + sz[1] + sz[2] + sz[3] + sz[4] + sz[5];
    size_t o = 0;
    h->io_x = o; o += ALIGN((size_t)HEAD_ROWS * D * 4);
    h->io_out = o; o += sz[4];
    h->io_seen = o; o += sz[2];
    h->io_tok = o; o += sz[3];
    h->io_log = o; o += sz[0];
    h->io_draw = o; o += sz[5];
    int made_stage = !g->stage.buf;
    if (buf_create(g, GPU_MEM_HEAD, &h->wb, wsz, g->uma) || buf_create(g, GPU_MEM_HEAD_WORK, &h->st, ssz, 0) || buf_create(g, GPU_MEM_IO, &h->io, o, 1)) goto fail;
    if (made_stage && !g->uma && buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1)) goto fail;
    VkDeviceSize off = 0;
    if (upload_mat(g, &h->wb, &off, &lh, &h->mat)) goto fail;
    if (!m->ink && m->HCn > 1) {
        if (upload_mat(g, &h->wb, &off, &m->final_hc.down, &h->hc.down) || upload_mat(g, &h->wb, &off, &m->final_hc.up, &h->hc.up)) goto fail;
        if (upload(g, &h->wb, off, m->final_hc.norm, sizeof(float) * m->W)) goto fail;
        h->hc.norm = h->wb.addr + off;
    } else if (!m->ink) {
        if (upload(g, &h->wb, off, m->final_norm, sizeof(float) * D)) goto fail;
        h->norm = h->wb.addr + off;
    }
    if (m->lm_head.data == m->embed.data) {
        h->emb = h->mat;
        h->has_emb = 1;
    } else if (want_emb && !buf_create(g, GPU_MEM_HEAD, &h->emb_buf, mat_bytes(&em), g->uma)) {
        VkDeviceSize eoff = 0;
        if (upload_mat(g, &h->emb_buf, &eoff, &em, &h->emb)) goto fail;
        h->has_emb = 1;
    }
    if (want_gple && !buf_create(g, GPU_MEM_HEAD, &h->gple_buf, gple_sz, g->uma)) {
        VkDeviceSize goff = 0;
        if (upload_mat(g, &h->gple_buf, &goff, &gp_proj, &h->gple_proj) ||
            upload_mat(g, &h->gple_buf, &goff, &gp_emb, &h->gple_emb) ||
            upload(g, &h->gple_buf, goff, m->gple_norm, sizeof(float) * (size_t)m->gple_dim)) goto fail;
        h->gple_norm = h->gple_buf.addr + goff;
        h->has_gple = 1;
    }
    if (stage_flush(g)) goto fail;
    if (made_stage) buf_free(g, &g->stage);
    Addr a = h->st.addr;
    h->logits = a; a += sz[0]; h->part = a; a += sz[1]; h->seen = a; a += sz[2]; h->tok = a; a += sz[3]; h->outp = a; a += sz[4]; h->draw = a;
    memset(h->io.map + h->io_seen, 0, sz[2]);
    h->seen_dirty = 1;
    g->hd = h;
    if (verbose) fprintf(stderr, "gpu: output head and word picking in GPU memory (%.2f GB)\n", (wsz + ssz) / 1e9);
    return 0;
fail:
    if (made_stage) buf_free(g, &g->stage);
    g->ncopies = 0; g->stage_used = 0;
    g->hd = h; gpu_head_free(g);
    if (verbose) fprintf(stderr, "gpu: could not place the output head in GPU memory; it stays on the CPU\n");
    return -1;
}
int gpu_head_on(const Gpu *g) { return g && g->hd; }
void gpu_head_request(Gpu *g, const GpuHeadReq *r) { if (g && g->hd) { g->hd->req = *r; g->hd->served = 0; } }
int gpu_head_served(const Gpu *g) { return g && g->hd ? g->hd->served : 0; }
void gpu_head_seen(Gpu *g, int id) {
    struct GHead *h = g ? g->hd : NULL;
    if (!h) return;
    uint32_t *b = (uint32_t *)(h->io.map + h->io_seen);
    if (id < 0) memset(b, 0, sizeof(uint32_t) * (size_t)(h->V / 32 + 1));
    else if (id < h->V) { if (b[id >> 5] & (1u << (id & 31))) return; b[id >> 5] |= 1u << (id & 31); }
    h->seen_dirty = 1;
}
static void pick(Gpu *g, struct GHead *h, int n, const GpuHeadReq *r, float cap) {
    PcPick p = {h->logits, h->part, h->seen, h->tok, h->outp, h->draw, h->V, r->K, h->chunk, h->nchunk, 0, r->spec, r->nban, h->per0,
                r->pen, cap, r->temp, r->topp, {0}, g->chain_n ? g->dyn : 0};
    for (int i = 0; i < 4; i++) p.ban[i] = i < r->nban ? r->ban[i] : -1;
    if (r->K == 0) {
        p.mode = 2;
        dispatch(g, PL_PICK, &p, sizeof p, (uint32_t)h->nchunk, (uint32_t)n);
        p.mode = 3; p.per = (h->nchunk + 255) / 256;
        dispatch(g, PL_PICK, &p, sizeof p, (uint32_t)n, 1);
        return;
    }
    dispatch(g, PL_PICK, &p, sizeof p, (uint32_t)h->nchunk, (uint32_t)n);
    p.mode = 1; p.per = (h->nchunk * r->K + 255) / 256;
    dispatch(g, PL_PICK, &p, sizeof p, (uint32_t)n, 1);
}
/* the request is checked before the step is recorded; head_host writes what the step reads from the io buffer */
static void head_check(Gpu *g, GpuGraph *m, int T) {
    GpuHeadReq *r = &g->hd->req;
    int n = T - r->t0;
    (void)m;
    if (!r->mode || n <= 0 || n > HEAD_ROWS || r->t0 < 0) { r->mode = 0; return; }
    if (r->mode == 2 && (r->K < 1 || r->K > PICK_MAX)) {
        const char *ge = env_get("GPU_GUMBEL");
        int gumbel_ok = !(ge && !strcmp(ge, "0"));
        if (gumbel_ok && r->temp > 0.0f && r->topp >= 0.9999f && r->u) r->K = 0;
        else { r->mode = 0; return; }
    }
    r->n = n;
}
static void head_host(Gpu *g, int replay) {
    struct GHead *h = g->hd;
    GpuHeadReq *r = &h->req;
    if (r->mode != 2) return;
    if (r->spec) memcpy(h->io.map + h->io_tok, r->tok, sizeof(int) * (size_t)r->n);
    if (r->temp != 0 && r->u) {
        int nr = g->chain_n > r->n ? g->chain_n : r->n;
        if (nr > 16) nr = 16;
        uint32_t *d = (uint32_t *)(h->io.map + h->io_draw);
        memcpy(d, r->u, sizeof(float) * (size_t)nr);
        for (int i = 0; i < nr; i++) {
            uint32_t src = (r->spec && i + 1 < nr) ? d[i + 1] : d[i];
            uint32_t s = (src * 2654435761u) ^ ((uint32_t)(i + 1) * 2246822519u) ^ 0x9e3779b9u;
            s ^= s >> 16; s *= 0x7feb352du; s ^= s >> 15;
            d[32 + i] = s ? s : 0x9e3779b9u;
        }
    }
    if (replay) h->seen_dirty = 0;   /* the recorded step copies them */
}
static int head_ink_prepare(Gpu *g, GpuGraph *m, int rows, int allow) {
    if (!g || !g->hd) return 0;
    if (!allow) { g->hd->req.mode = 0; return 0; }
    g->hd->req.t0 = 0;
    head_check(g, m, rows);
    if (!g->hd->req.mode) return 0;
    head_host(g, 0);
    return 1;
}
static void gple_gpu_cmds(Gpu *g, const GpuGraph *m) {
    struct GHead *h = g->hd;
    if (!h || !h->has_gple || !g->pipe[PL_CHAIN] || m->gple_dim <= 0) return;
    int D = m->c[C_HIDDEN], pd = m->gple_dim, NL = m->c[C_LAYERS], PW = NL * pd;
    mm(g, &h->gple_proj, g->s[S_H], D, g->s[S_PG], PW, 1, 0, 0, 1);
    typedef struct {
        Addr pick, ids, dyn, rp, hidden, weight, scales, seen, x_out;
        int32_t width, vocab, type, mode, pd, nl, direct_gamma;
        float escale, inv_sqd, eps;
    } PcChain;
    PcChain cg = {
        0, 0, g->dyn, 0, g->s[S_PG], h->gple_emb.d, h->gple_emb.s,
        h->gple_norm, g->s[S_PLI],
        PW, h->V, h->gple_emb.type, 1, pd, NL, m->direct_gamma,
        sqrtf((float)pd), 1.0f / sqrtf((float)D), m->eps
    };
    dispatch(g, PL_CHAIN, &cg, sizeof cg, (uint32_t)NL, 1);
}
static void head_cmds_from_x(Gpu *g, GpuGraph *m, int n) {
    struct GHead *h = g->hd;
    GpuHeadReq *r = &h->req;
    int D = m->c[C_HIDDEN], V = h->V;
    float cap = m->ink ? m->ink->softcap : m->softcap;
    Addr *s = g->s;
    mm(g, &h->mat, s[S_X], D, h->logits, V, n, 0, 0, 1);
    if (m->muse_out_mul > 0.0f && m->muse_out_mul != 1.0f) {
        PcEw sc = {0}; sc.op = 12; sc.a = h->logits; sc.count = n * V; sc.n = sc.as = V; sc.f = m->muse_out_mul;
        ew(g, sc);
    }
    if (g->chain_n) {
        pick(g, h, 1, r, cap);
        typedef struct {
            Addr pick, ids, dyn, rp, hidden, weight, scales, seen, x_out;
            int32_t width, vocab, type, mode, pd, nl, direct_gamma;
            float escale, inv_sqd, eps;
        } PcChain;
        PcChain c = {
            h->outp, h->io.addr + h->io_tok, g->dyn, s[S_RP], s[S_H], h->emb.d, h->emb.s,
            r->pen != 0.0f ? h->seen : 0, 0,
            D, V, h->emb.type, 0, 0, 0, m->direct_gamma,
            m->embed_scale, 0.0f, m->eps
        };
        dispatch(g, PL_CHAIN, &c, sizeof c, 1, 1);
        return;
    }
    VkBufferCopy cx = {s[S_X] - g->scratch.addr, h->io_x, sizeof(float) * (VkDeviceSize)n * D};
    record_io_copy(g, 0, g->scratch.buf, h->io.buf, 1, &cx);
    if (r->mode == 1) {
        VkBufferCopy cl = {0, h->io_log, sizeof(float) * (VkDeviceSize)n * V};
        record_io_copy(g, 0, h->st.buf, h->io.buf, 1, &cl);
        return;
    }
    /* a recorded step copies the seen words every time (the CPU may have marked new ones since it was recorded) */
    int rec = g->dyn != 0;
    if (rec || h->seen_dirty || r->spec || r->temp != 0) {   /* (these copies are ordered by the barrier below) */
        if (rec || h->seen_dirty) { VkBufferCopy c = {h->io_seen, h->seen - h->st.addr, sizeof(uint32_t) * (VkDeviceSize)(V / 32 + 1)}; record_io_copy(g, 1, h->io.buf, h->st.buf, 1, &c); }
        if (r->spec) {
            VkBufferCopy c = {h->io_tok, h->tok - h->st.addr, sizeof(int) * (VkDeviceSize)n};
            record_io_copy(g, 1, h->io.buf, h->st.buf, 1, &c);
        }
        if (r->temp != 0) {
            VkBufferCopy c = {h->io_draw, h->draw - h->st.addr, sizeof(uint32_t) * 64};
            record_io_copy(g, 1, h->io.buf, h->st.buf, 1, &c);
        }
        if (!rec) h->seen_dirty = 0;
        barrier(g);
    }
    pick(g, h, n, r, cap);
    VkBufferCopy co = {h->outp - h->st.addr, h->io_out, sizeof(uint32_t) * (VkDeviceSize)n * (2 * PICK_MAX + 1)};
    if (r->temp != 0) { co.srcOffset = h->draw - h->st.addr + 4 * 64; co.dstOffset = h->io_draw + 4 * 64; co.size = sizeof(int) * 4 * (VkDeviceSize)n; }
    record_io_copy(g, 0, h->st.buf, h->io.buf, 1, &co);
}
static void head_cmds(Gpu *g, GpuGraph *m, int T) {
    struct GHead *h = g->hd;
    GpuHeadReq *r = &h->req;
    int D = m->c[C_HIDDEN], W = m->W, t0 = r->t0, n = T - t0;
    if (!r->mode) return;
    Addr *s = g->s;
    if (m->HCn == 1) norm(g, s[S_H] + 4 * (Addr)t0 * W, W, 0, s[S_X], D, 0, h->norm, 0, D, 1, n, m->eps);
    else {   /* hyper_in without the injection output */
        int HC = m->HCn, R = m->c[C_HC_RANK];
        norm(g, s[S_H] + 4 * (Addr)t0 * W, W, D, s[S_NRM], W, D, h->hc.norm, D, D, HC, n, m->eps);
        mm(g, &h->hc.down, s[S_NRM], W, s[S_MID], R, n, 0, 0, 1);
        PcEw e = {0}; e.op = 3; e.a = s[S_MID]; e.count = n * R; e.n = R; e.f = 1.0f / HC; ew(g, e);
        mm(g, &h->hc.up, s[S_MID], R, s[S_UPB], W, n, 0, 0, 1);
        PcEw x = {0}; x.op = 2; x.a = s[S_X]; x.b = s[S_UPB]; x.c = s[S_NRM]; x.count = n * D; x.n = D; x.as = D; x.bs = W; x.hc = HC;
        ew(g, x);
    }
    head_cmds_from_x(g, m, n);
}
/* the DFlash draft's guesses: the best word (or top-K picks) of each of its n final-normed rows x (no penalty, no banned words) */
static void head_draft(Gpu *g, Addr x, int n) {
    struct GHead *h = g->hd;
    if (!h || (!h->df_ids && !h->df_picks) || n <= 0 || n > HEAD_ROWS) return;
    int K = h->df_picks ? h->df_k : 1;
    if (K < 1) K = 1;
    if (K > PICK_MAX) K = PICK_MAX;
    GpuHeadReq r = {0}; r.K = K;
    mm(g, &h->mat, x, g->m->c[C_HIDDEN], h->logits, h->V, n, 0, 0, 1);
    if (g->m->muse_out_mul > 0.0f && g->m->muse_out_mul != 1.0f) {
        PcEw sc = {0}; sc.op = 12; sc.a = h->logits; sc.count = n * h->V; sc.n = sc.as = h->V; sc.f = g->m->muse_out_mul;
        ew(g, sc);
    }
    pick(g, h, n, &r, g->m->softcap);
    VkBufferCopy co = {h->outp - h->st.addr, h->io_out, sizeof(uint32_t) * (VkDeviceSize)(2 * K + 1) * (VkDeviceSize)n};
    record_io_copy(g, 0, h->st.buf, h->io.buf, 1, &co);
}
static void head_draft_clear(Gpu *g) {
    if (!g || !g->hd) return;
    g->hd->df_ids = NULL;
    g->hd->df_picks = NULL;
    g->hd->df_k = 0;
}
static void head_draft_ids(Gpu *g, int n) {
    struct GHead *h = g->hd;
    if (!h || (!h->df_ids && !h->df_picks)) return;
    if (n > HEAD_ROWS) n = HEAD_ROWS;
    if (h->df_picks) {
        int K = h->df_k < 1 ? 1 : h->df_k > PICK_MAX ? PICK_MAX : h->df_k;
        for (int t = 0; t < n; t++) {
            const uint32_t *o = (const uint32_t *)(h->io.map + h->io_out) + (size_t)t * (size_t)(2 * K + 1);
            Pick *pk = &h->df_picks[t];
            int got = (int)o[0];
            if (got < 0) got = 0;
            if (got > K) got = K;
            pk->n = got;
            for (int k = 0; k < got; k++) { memcpy(&pk->v[k], &o[1 + 2 * k], 4); pk->id[k] = (int)o[2 + 2 * k]; }
        }
        h->df_picks = NULL; h->df_k = 0; h->df_ids = NULL;
        return;
    }
    const uint32_t *o = (const uint32_t *)(h->io.map + h->io_out);
    for (int t = 0; t < n; t++) h->df_ids[t] = o[3 * t] ? (int)o[3 * t + 2] : 0;
    h->df_ids = NULL;
}
void gpu_df_pick(Gpu *g, int *ids) {
    if (!g || !g->hd) return;
    g->hd->df_ids = ids;
    g->hd->df_picks = NULL;
    g->hd->df_k = 0;
}
void gpu_df_pick_topk(Gpu *g, int K, Pick *out) {
    if (!g || !g->hd) return;
    if (!out || K < 1 || K > PICK_MAX) { g->hd->df_picks = NULL; g->hd->df_k = 0; return; }
    g->hd->df_ids = NULL;
    g->hd->df_picks = out;
    g->hd->df_k = K;
}
static void head_collect(Gpu *g, GpuGraph *m) {
    struct GHead *h = g->hd;
    GpuHeadReq *r = &h->req;
    if (!r->mode) return;
    int D = m->c[C_HIDDEN], V = h->V, n = r->n;
    if (r->x) memcpy(r->x, h->io.map + h->io_x, sizeof(float) * (size_t)n * D);
    if (r->mode == 1) memcpy(r->logits, h->io.map + h->io_log, sizeof(float) * (size_t)n * V);
    else if (r->temp != 0) memcpy(r->draw, h->io.map + h->io_draw + 4 * 64, sizeof(int) * 4 * (size_t)n);
    else
        for (int t = 0; t < n; t++) {
            const uint32_t *o = (const uint32_t *)(h->io.map + h->io_out) + (size_t)t * (2 * r->K + 1);
            Pick *pk = &r->pick[t];
            pk->n = (int)o[0];
            for (int k = 0; k < pk->n; k++) { memcpy(&pk->v[k], &o[1 + 2 * k], 4); pk->id[k] = (int)o[2 + 2 * k]; }
        }
    h->served = r->mode;
    r->mode = 0;
}

/* ------------------------------------------------------------------ replayed decode steps
   A decode step records thousands of commands, and recording them costs CPU time on every token. A step with few rows is
   recorded once into a command buffer of its own and submitted again for the following tokens: the position (slot0) is
   read by the shaders from a small GPU buffer (S_DYN) written just before, the new rows' data comes through the io
   buffer as before. A step is recorded again when anything that shapes its commands changes: the number of rows, the
   split of long attention (every 256 positions from 512 on), the indexer's sparse grid, the head's request (rows, K,
   penalty, banned words, temperature) or the DeltaNet snapshots. Layers whose experts run on the CPU need round trips
   in the middle of the step and are never replayed. Timing mode 4 reserves a separate timestamped replay slot.
   Anything that moves a GPU buffer
   the commands point at calls rep_clear(). */
#define REP_N 4
#define REP_SAMPLE_INTERVAL 32
typedef struct {
    int verify, first, last, T, snap_n, df_on, dfg, cvec_mode, head, ht0, hK, hspec, hnban, hban[4], idx_grid;
    float cvec_scale, hpen, htemp, htopp;
    int chained;
    uint32_t lora_gen;
    int32_t split[MAX_LAYERS], chunk[MAX_LAYERS];
} RepKey;
struct GRep { VkCommandBuffer cb[REP_N + 1]; int ok[REP_N + 1]; long used[REP_N + 1], clock; RepKey key[REP_N + 1]; unsigned decode[REP_N+1]; };
static void count_decode(Gpu *g,unsigned flags,int n) {
    if (flags&1) g->k_forwards+=n;
    if (flags&2) g->gqa_forwards+=n;
    if (flags&4) g->gate_forwards+=n;
    if (flags&8) g->q6_forwards+=n;
    if (flags&16) g->resnorm_forwards+=n;
    if (flags&32) g->paired_forwards+=n;
    if (flags&64) g->k_prefills+=n;
}
static void rep_clear(Gpu *g) { if (g && g->rep) memset(g->rep->ok, 0, sizeof g->rep->ok); }
void gpu_set_replay(Gpu *g, int on) { if (g) { g->replay = on; rep_clear(g); } }
void gpu_replay_stats(const Gpu *g, long *runs, long *replayed, long *recorded) {
    *runs = g ? g->pn : 0; *replayed = g ? g->rep_steps : 0; *recorded = g ? g->rep_records : 0;
}
static int rep_ok(Gpu *g, GpuGraph *m, int first, int last, int T) {
    if (!g->replay || g->self_draft || (g->dbg && g->dbg != 4) || m->ink || m->mla || m->batch_decode || m->kv_base_lo > 0 || T > HEAD_ROWS || g->vkv_active) return 0;
    for (int l = first; l < last; l++) if (m->layers[l].moe && !g->L[l].ex_res) return 0;   /* CPU experts: round trips */
    return 1;
}
static void rep_key(Gpu *g, GpuGraph *m, int first, int last, int T, int verify, RepKey *k) {
    memset(k, 0, sizeof *k);   /* (memcmp compares the padding too) */
    k->chained=g->chain_n!=0;
    k->lora_gen = g->lora_gen;
    k->verify = verify; k->first = first; k->last = last; k->T = T; k->snap_n = m->snap_n; k->df_on = m->df.on; k->dfg = g->dfg != NULL;
    k->cvec_mode = m->cvec_mode; k->cvec_scale = m->cvec_scale; k->idx_grid = -1;
    for (int l = first; l < last; l++) {
        const Layer *L = &m->layers[l];
        if (!L->full) continue;
        int chunk; k->split[l] = att_split(g, m, L, T, &chunk); k->chunk[l] = chunk;
        if (L->has_idx) { int ratio = m->c[C_IDX_RATIO], cg = (m->slot0 + T) / ratio; k->idx_grid = cg > m->c[C_IDX_BUDGET] / ratio ? (cg + 63) / 64 : 0; }
    }
    struct GHead *h = g->hd;
    if (h && last == m->c[C_LAYERS] && h->req.mode) {
        const GpuHeadReq *r = &h->req;
        k->head = r->mode; k->ht0 = r->t0; k->hK = r->K; k->hspec = r->spec; k->hnban = r->nban;
        for (int i = 0; i < 4; i++) k->hban[i] = i < r->nban ? r->ban[i] : -1;
        k->hpen = r->pen; k->htemp = r->temp; k->htopp = r->topp;
    }
}
static void run_replay(Gpu *g, GpuGraph *m, int first, int last, int T, int verify) {
    struct GRep *R = g->rep;
    if (!R) {
        R = g->rep = (struct GRep *)calloc(1, sizeof *R);
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = g->pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = REP_N + (g->dbg == 4 && g->qp);
        if (!R) { gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "replay cache"); return; }
        if (gpu_fault(g, vkAllocateCommandBuffers(g->dev, &ai, R->cb), "replay allocation")) return;
    }
    RepKey *k = (RepKey *)malloc(sizeof *k);
    if (!k) { gpu_fault(g, VK_ERROR_OUT_OF_HOST_MEMORY, "replay key"); return; }
    rep_key(g, m, first, last, T, verify, k);
    int eligible = g->dbg == 4 && T == 1;
    int sampled = eligible && g->qp && g->phase_eligible % REP_SAMPLE_INTERVAL == REP_SAMPLE_INTERVAL - 1;
    int begin = sampled ? REP_N : 0, end = sampled ? REP_N + 1 : REP_N;
    int i = -1;
    for (int j = begin; j < end && i < 0; j++) if (R->ok[j] && !memcmp(&R->key[j], k, sizeof *k)) i = j;
    if (i < 0) {   /* record it, in the least recently used buffer */
        i = begin;
        for (int j = begin + 1; j < end; j++) if (!R->ok[j] ? R->ok[i] || R->used[j] < R->used[i] : R->ok[i] && R->used[j] < R->used[i]) i = j;
        VkCommandBuffer save = g->cmd;
        g->cmd = R->cb[i];
        if (gpu_fault(g, vkResetCommandBuffer(g->cmd, 0), "vkResetCommandBuffer")) { free(k); return; }
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        /* Measured: without this flag the NVIDIA driver (617.42, RTX 4060) ran a replayed step ~12 ms slower after a 2K
           prompt with MTP rows (Qwen3.5-4B: 44 vs 60 tok/s), although every kernel took the same time. The step is
           chained route also requires this flag for repeated entries in one submit. */
        bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
        if (gpu_fault(g, vkBeginCommandBuffer(g->cmd, &bi), "vkBeginCommandBuffer")) { free(k); return; }
        g->bound = -1; g->dyn = g->s[S_DYN];
        g->phase_record = sampled;
        g->recorded_decode=0;
        if (sampled) phase_begin(g);
        run_body(g, m, first, last, T, verify);
        g->phase_record = 0;
        if (gpu_failed(g)) { free(k); return; }
        if (gpu_fault(g, vkEndCommandBuffer(g->cmd), "vkEndCommandBuffer")) { free(k); return; }
        g->cmd = save; g->dyn = 0;
        R->key[i] = *k; R->ok[i] = 1;
        R->decode[i]=g->recorded_decode;
        g->rep_records++;
    }
    free(k);
    R->used[i] = ++R->clock;
    /* Count a replay only when both submitted buffers complete. */
    /* the small part that changes every step, then the recorded step, in one submit */
    if (cmd_begin(g)) return;
    g->skip_pli = (T == 1 && first == 0 && g->pipe[PL_CHAIN] && g->hd && g->hd->has_gple && m->gple_dim > 0);
    run_pre(g, m, first, T);
    g->skip_pli = 0;
    if (g->hd && last == m->c[C_LAYERS]) {
        int copy_seen = g->chain_n && g->hd->req.pen != 0.0f && g->hd->seen_dirty;
        int copy_draw = g->chain_n && g->hd->req.temp > 0.0f;
        head_host(g, 1);
        if (copy_seen) {
            struct GHead *h = g->hd;
            VkBufferCopy cs = {h->io_seen, h->seen - h->st.addr, sizeof(uint32_t) * (VkDeviceSize)(h->V / 32 + 1)};
            record_io_copy(g, 1, h->io.buf, h->st.buf, 1, &cs);
            h->seen_dirty = 0;
        }
        if (copy_draw) {
            struct GHead *h = g->hd;
            VkBufferCopy cd = {h->io_draw, h->draw - h->st.addr, sizeof(uint32_t) * 64};
            record_io_copy(g, 1, h->io.buf, h->st.buf, 1, &cd);
        }
    }
    if (g->chain_n) {
        for (int l = first; l < last; ++l) {
            GLayer *G = &g->L[l];
            if (!G->chain_S_bak) continue;
            VkBufferCopy bc[2] = {
                {G->ring - G->sbuf.addr, G->chain_ring_bak - G->sbuf.addr, G->ring_sz},
                {G->S - G->sbuf.addr, G->chain_S_bak - G->sbuf.addr, G->S_sz}
            };
            vkCmdCopyBuffer(g->cmd, G->sbuf.buf, G->sbuf.buf, 2, bc);
        }
    }
    int32_t tok0 = g->chain_n ? g->chain_first_tok : (m->hist ? m->hist[m->slot0] : 0);
    int32_t pos[4] = {m->slot0, T, 0, tok0};
    vkCmdUpdateBuffer(g->cmd, g->scratch.buf, g->s[S_DYN] - g->scratch.addr, sizeof pos, pos);
    barrier(g);
    if (gpu_fault(g, vkEndCommandBuffer(g->cmd), "vkEndCommandBuffer")) return;
    /* Each recorded chained step ends with a compute barrier publishing
       its output embedding, position, cache updates and picked ID. */
    int repeats=g->chain_n ? g->chain_n : 1;
    VkCommandBuffer cbs[HEAD_ROWS+1];
    cbs[0]=g->cmd;
    for (int j=1;j<=repeats;++j) cbs[j]=R->cb[i];
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = (uint32_t)repeats+1; si.pCommandBuffers = cbs;
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (g->tsem_wait) { si.waitSemaphoreCount = 1; si.pWaitSemaphores = &g->tsem; si.pWaitDstStageMask = &ws; g->tsem_wait = 0; }   /* (see cmd_submit) */
    double t = now_sec();
    if (gpu_fault(g, vkResetFences(g->dev, 1, &g->fence), "vkResetFences")) return;
    if (submit_one(g, g->queue, &si, g->fence) != VK_SUCCESS || wait_one(g, g->fence) != VK_SUCCESS) {
        return;
    }
    g->rep_steps+=repeats;
    count_decode(g,R->decode[i],repeats);
    g->t_wait += now_sec() - t;
    if (eligible) ++g->phase_eligible;
    if (sampled && !phase_collect(g)) ++g->phase_forwards;
}
int gpu_has_gple(const Gpu *g) {
    return g && g->pipe[PL_CHAIN] && g->hd && g->hd->has_gple;
}
int gpu_vkv_enabled(const Gpu *g) {
    return g && g->vkv_on;
}
int gpu_chain_can_trim(const Gpu *g, const GpuGraph *m) {
    if (!g || !m || m->gpu_first || m->gpu_last != m->c[C_LAYERS]) return 0;
    for (int l = 0; l < m->gpu_last; ++l) {
        if (!m->layers[l].full && !m->short_conv && !g->L[l].chain_S_bak) return 0;
    }
    return 1;
}
int gpu_chain_trim(Gpu *g, GpuGraph *m, int kept_n, const int *kept_ids) {
    if (!g || !m || gpu_failed(g)) return -1;
    if (g->hd) g->hd->seen_dirty = 1;
    int has_delta = 0;
    for (int l = 0; l < m->gpu_last; ++l) {
        if (!m->layers[l].full && !m->short_conv) {
            if (!g->L[l].chain_S_bak) return -1;
            has_delta = 1;
        }
    }
    if (!has_delta) return 0;
    if (kept_n < 0 || kept_n > HEAD_ROWS) return -1;
    if (cmd_begin(g)) return -1;
    for (int l = 0; l < m->gpu_last; ++l) {
        GLayer *G = &g->L[l];
        if (!G->chain_S_bak) continue;
        VkBufferCopy bc[2] = {
            {G->chain_ring_bak - G->sbuf.addr, G->ring - G->sbuf.addr, G->ring_sz},
            {G->chain_S_bak - G->sbuf.addr, G->S - G->sbuf.addr, G->S_sz}
        };
        vkCmdCopyBuffer(g->cmd, G->sbuf.buf, G->sbuf.buf, 2, bc);
    }
    barrier(g);
    wait_gpu(g, 0);
    if (gpu_failed(g)) return -1;
    int saved_mode = g->hd ? g->hd->req.mode : 0;
    if (g->hd) g->hd->req.mode = 0;
    for (int k = 0; k < kept_n; ++k) {
        int tok = k == 0 ? g->chain_first_tok : kept_ids[k - 1];
        if ((unsigned)tok >= (unsigned)m->c[C_VOCAB]) { if (g->hd) g->hd->req.mode = saved_mode; return -1; }
        dequant_row(&m->embed, tok, m->H);
        if (m->embed_scale > 0.0f) for (int i = 0; i < m->c[C_HIDDEN]; i++) m->H[i] *= m->embed_scale;
        m->slot0 = g->chain_start_pos + k;
        if (m->hist) m->hist[m->slot0] = tok;
        for (int d = 0; d < 3; ++d) m->rp[3 * m->slot0 + d] = m->slot0;
        gpu_run_layers(g, m, 0, m->gpu_last, 1, 0);
        if (gpu_failed(g)) { if (g->hd) g->hd->req.mode = saved_mode; return -1; }
    }
    if (g->hd) g->hd->req.mode = 0;
    return 0;
}
int gpu_chain_greedy(Gpu *g,GpuGraph *m,int token,int *ids,int limit) {
    const char *ce = env_get("GPU_CHAIN");
    if (ce && !strcmp(ce, "0")) return 0;
    if (!g || !m->greedy_replay || !g->pipe[PL_CHAIN] || g->dbg || !g->replay || g->lora_active ||
        !m->head_gpu || !g->hd || !g->hd->has_emb || !chain_emb_type_ok(g->hd->emb.type) ||
        (m->gple_dim > 0 && !g->hd->has_gple) ||
        g->pool_n || g->vkv_active ||
        m->gpu_first || m->gpu_last!=m->c[C_LAYERS] ||
        m->HCn!=1 || m->snap_n || g->nrestore ||
        !ids || limit<2 || m->pos<1 || m->nrp[m->pos-1]!=m->pos) return 0;
    for (int l=0;l<m->gpu_last;++l) {
        if (m->layers[l].moe && !g->L[l].ex_res) return 0;
        if (!m->layers[l].full && !m->short_conv && !g->L[l].chain_S_bak) return 0;
    }
    if (gpu_failed(g) || (unsigned)token>=(unsigned)m->c[C_VOCAB]) return -1;
    ws_select(g, m, 1);
    int n=limit<HEAD_ROWS?limit:HEAD_ROWS, base=m->pos;
    /* Keep the K-1 live convolution rows even if only input zero commits. */
    if (n>RING_EXTRA+1) n=RING_EXTRA+1;
    int kv_lim = g->vkv_on ? 64 + g->vkv_hot_cap : g->kv_cap;
    if (n>kv_lim-base) n=kv_lim-base;
    if (n>m->ctx-base-1) n=m->ctx-base-1;
    if (n<2) return 0;
    /* Reuse a recorded dispatch grid only while it covers every step. */
    m->slot0=base;
    for (int l=0;l<m->gpu_last;++l) if (m->layers[l].full) {
        const Layer *layer=&m->layers[l];
        int chunk, splits=att_split(g,m,layer,1,&chunk);
        int bound=splits==1?512:splits*chunk;
        /* A local window never needs a larger grid once saturated. */
        if (layer->window && (fast_gqa(g,m,layer,1) ? layer->window<=bound : layer->window<bound)) continue;
        if (n>bound-base) n=bound-base;
        if (n<2) return 0;
    }
    struct GHead *h=g->hd;
    dequant_row(&m->embed,token,m->H);
    if (m->embed_scale > 0.0f) for (int i = 0; i < m->c[C_HIDDEN]; i++) m->H[i] *= m->embed_scale;
    if (m->hist) m->hist[base] = token;
    for (int d=0;d<3;++d) m->rp[3*base+d]=base;
    GpuHeadReq r={0};
    if (h->req.mode == 2 && !h->req.spec &&
        ((h->req.temp <= 0.0f && h->req.K == 1) || (h->req.temp > 0.0f && h->req.u != NULL))) {
        r = h->req; r.t0 = 0; r.n = 1;
    } else {
        r.mode = 2; r.K = 1; r.n = 1;
    }
    gpu_head_request(g,&r);
    head_check(g, m, 1);
    if (!h->req.mode) return 0;
    g->chain_start_pos = base;
    g->chain_first_tok = token;
    g->chain_n=n;
    run_replay(g,m,0,m->gpu_last,1,0);
    g->chain_n=0;
    h->req.mode=0;
    if (gpu_failed(g)) return -1;
    memcpy(ids,h->io.map+h->io_tok,(size_t)n*sizeof *ids);
    for (int i=0;i<n;++i)
        if ((unsigned)ids[i]>=(unsigned)h->V) return -1;
    g->pn+=n; ++g->chain_batches; g->chain_steps+=n;
    h->served=2;
    return n;
}
void gpu_run_layers(Gpu *g, GpuGraph *m, int first, int last, int T, int verify) {
    if (gpu_failed(g)) return;
    int head = g->hd && last == m->c[C_LAYERS];
    int kv_need = m->batch_decode ? m->batch_max_slot : (m->slot0 + T);
    if (!m->batch_decode && m->batch_max_slot > kv_need) kv_need = m->batch_max_slot;
    if (kv_need > g->kv_cap) kv_grow(g, m, kv_need);
    if (gpu_failed(g)) return;
    if (!m->snap_n && T > 8) pq_flush(g, m);   /* a prompt chunk (grouped prefill) works with settled cache slots */
    if (gpu_failed(g)) return;
    if (!m->snap_n && T > 8) { if (g->pc && g->pool_n) { g->pc_pending = 1; g->pc_tok += T; } }
    else if (g->pc_pending || g->xp_lent) pool_refill(g, m);   /* the prompt is in: decoding starts with its experts cached */
    if (gpu_failed(g)) return;
    ws_select(g, m, T);
    if (gpu_failed(g)) return;
    vkv_step_prepare(g, m, first, last, T);
    if (gpu_failed(g)) return;
    if (head) head_check(g, m, T);
    if (rep_ok(g, m, first, last, T)) run_replay(g, m, first, last, T, verify);
    else {
        long measured_before = g->phase_samples;
        g->phase_active = g->dbg == 2 || g->dbg == 3;
        g->recorded_decode=0;
        if (cmd_begin(g)) { g->phase_active = 0; return; }
        run_pre(g, m, first, T);
        if (head) head_host(g, 0);
        barrier(g);
        run_body(g, m, first, last, T, verify);
        if (!gpu_failed(g)) wait_gpu(g, 0);
        g->phase_active = 0;
        if (!gpu_failed(g)) count_decode(g,g->recorded_decode,1);
        if (!gpu_failed(g) && (g->dbg == 2 || g->phase_samples > measured_before)) ++g->phase_forwards;
    }
    if (gpu_failed(g)) return;
    ++g->pn;
    run_post(g, m, first, last, T);
}

int gpu_self_draft_begin(Gpu *g, GpuGraph *m, int draft_k, int ink_passes) {
    if (!g || gpu_failed(g) || !m || m->nemochonk || !g->pool_n || !g->pool_where) return -1;
    if (g->pc_pending || g->xp_lent) pool_refill(g, m);
    pq_settle_mode(g, 1);
    if (gpu_failed(g)) return -1;
    int NL = m->ink ? m->ink->NP : m->c[C_LAYERS];
    int E  = m->ink ? m->ink->E  : m->c[C_EXPERTS];
    int D  = m->ink ? m->ink->D  : m->c[C_HIDDEN];
    if (NL <= 0 || E <= 0 || (E & 1) != 0 || E > 1024 || D <= 0) return -1;
    VkDeviceSize bytes = ((VkDeviceSize)NL * (VkDeviceSize)E * 2u + 3u) & ~(VkDeviceSize)3u;
    if (bytes > (VkDeviceSize)7 * (VkDeviceSize)D * 4u) return -1;
    int n_cache_moe = 0, total_res = 0;
    int l0 = m->ink ? 0 : g->first;
    int l1 = m->ink ? NL : g->last;
    for (int l = l0; l < l1; l++) {
        if (!m->ink && (!m->layers[l].moe || g->L[l].ex_res)) continue;
        if (!g->L[l].cacheable) continue;
        int res = 0;
        for (int e = 0; e < E; e++) if (g->pool_where[l * E + e] >= 0) res++;
        total_res += res;
        n_cache_moe++;
    }
    if (n_cache_moe == 0 || total_res < n_cache_moe * 2) return -1;
    int16_t *dst = (int16_t *)(g->io.map + g->io_cp_off + (size_t)D * 4u);
    for (int i = 0; i < NL * E; i++) dst[i] = g->pool_where[i] >= 0 ? g->pool_where[i] : (int16_t)-1;
    g->self_draft = 1;
    g->self_draft_k = draft_k;
    g->self_draft_passes = ink_passes;
    g->self_pool_bytes = bytes;
    g->self_pool_dirty = 1;
    return 0;
}

void gpu_self_draft_end(Gpu *g, GpuGraph *m) {
    if (!g || !g->self_draft) return;
    int ran = !g->self_pool_dirty;
    g->self_draft = 0;
    g->self_draft_k = 0;
    g->self_draft_passes = 0;
    g->self_pool_bytes = 0;
    g->self_pool_dirty = 0;
    if (ran && m && m->ink && g->ink && !gpu_failed(g)) gpu_ink_restore_state(g, 0);
}

/* ------------------------------------------------------------------ --auto's self-test */
/* Checked recording for the private Q4 probe and native output projection devices. */
static VkResult probe_begin(Gpu *g) {
    VkResult r = vkResetCommandBuffer(g->cmd, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    g->bound = -1;
    return vkBeginCommandBuffer(g->cmd, &bi);
}
/* A failed wait does not by itself retire a submitted command. */
static VkResult probe_finish(Gpu *g, int *safe_to_free) {
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cmd;
    VkResult r = vkEndCommandBuffer(g->cmd);
    if (r == VK_SUCCESS) r = vkResetFences(g->dev, 1, &g->fence);
    if (r == VK_SUCCESS) r = submit_one(g, g->queue, &si, g->fence);
    if (r != VK_SUCCESS) return r;
    r = wait_one(g, g->fence);
    *safe_to_free = !g->op_in_flight;
    return r;
}

/* Sample adjacent rows, a workgroup boundary, the middle and the tail of the *actual* timed
   shape. Patching just these rows keeps the setup small; the warm-up dispatch itself supplies
   the results. All 32-weight blocks use distinct low/high patterns and changing half scales. */
static const int probe_rows[] = {0, 1, 6, 7, 8, GST_ROWS/2 + 1, GST_ROWS - 2, GST_ROWS - 1};
enum { PROBE_SAMPLES = sizeof probe_rows / sizeof probe_rows[0] };
static unsigned probe_nibble(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state >> 28;
}
static void probe_inputs(Gpu *g, const Buf *wb, const Buf *xb, VkDeviceSize sc_off, double *expected) {
    static const uint16_t half[] = {0x3400, 0x3800, 0x3c00, 0x4000};
    static const float scale[] = {0.25f, 0.5f, 1.f, 2.f};
    _Static_assert(QBLOCK == 32 && GST_COLS % 64 == 0 && GST_COLS * sizeof(float) <= 65536,
                   "probe assumes paired Q4 blocks and vkCmdUpdateBuffer's 64 KiB limit");
    float x[GST_COLS];
    uint32_t seed = 0x41c64e6du;
    for (int c = 0; c < GST_COLS; c++) x[c] = ((int)probe_nibble(&seed) - 8) * 0.25f;
    vkCmdUpdateBuffer(g->cmd, xb->buf, 0, sizeof x, x);
    for (int i = 0; i < PROBE_SAMPLES; i++) {
        uint32_t packed[GST_COLS / 8], scales[GST_COLS / 64];
        uint8_t *bytes = (uint8_t *)packed;
        int row = probe_rows[i];
        seed = 0x9e3779b9u ^ (uint32_t)row;
        double sum = 0;
        for (int b = 0; b < GST_COLS / QBLOCK; b++) {
            unsigned s = ((unsigned)b + (unsigned)i) % 4;
            if (b % 2 == 0) scales[b / 2] = half[s];
            else scales[b / 2] |= (uint32_t)half[s] << 16;
            for (int j = 0; j < 16; j++) {
                int lo = (int)probe_nibble(&seed), hi = (int)probe_nibble(&seed);
                bytes[b * 16 + j] = (uint8_t)(lo | (hi << 4));
                sum += scale[s] * ((lo - 8) * x[b * 32 + j] + (hi - 8) * x[b * 32 + 16 + j]);
            }
        }
        expected[i] = sum;
        vkCmdUpdateBuffer(g->cmd, wb->buf, (VkDeviceSize)row * sizeof packed, sizeof packed, packed);
        vkCmdUpdateBuffer(g->cmd, wb->buf, sc_off + (VkDeviceSize)row * sizeof scales, sizeof scales, scales);
    }
}
static void probe_readback(Gpu *g, const Buf *xb, VkDeviceSize yoff, const Buf *rb) {
    VkBufferCopy copies[PROBE_SAMPLES];
    for (int i = 0; i < PROBE_SAMPLES; i++) {
        copies[i].srcOffset = yoff + (VkDeviceSize)probe_rows[i] * sizeof(float);
        copies[i].dstOffset = (VkDeviceSize)i * sizeof(float);
        copies[i].size = sizeof(float);
    }
    /* The warm-up ends with the shader-write -> transfer-read barrier in group(g, 0). */
    vkCmdCopyBuffer(g->cmd, xb->buf, rb->buf, PROBE_SAMPLES, copies);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* This startup operation, like the backend's instance/device function table, is serialized by
   the caller. Don't accumulate abandoned devices if the same process retries a broken driver. */
static atomic_int probe_quarantined;
static int selftest_device(int device, const GpuCatalogDevice *expected_device, int nmats, double *gbs, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!gbs) {
        if (err && errn > 0) snprintf(err, (size_t)errn, "invalid probe bandwidth destination");
        return GPU_PROBE_ARGUMENT;
    }
    *gbs = 0;
    if (probe_quarantined) {
        if (err && errn > 0) snprintf(err, (size_t)errn, "previous Q4 work may still be in flight; restart required");
        return GPU_PROBE_SUBMISSION;
    }
    if (nmats < 1) nmats = 1;
    if (nmats > 64) nmats = 64;
    int rc, safe_to_free = 1;
    Gpu *g = gpu_open_impl(device, VK_OPEN_Q4, expected_device, &rc);
    if (!g) {
        if (err && errn > 0) snprintf(err, (size_t)errn, "Q4: %s", open_failure(rc));
        /* The helper protocol predates checked runtime opens: retain its fixed
           status domain, with the actionable identity reason in the framed text. */
        if (rc == GPU_OPEN_INVALID_IDENTITY) return GPU_PROBE_ARGUMENT;
        if (rc == GPU_OPEN_CHANGED_IDENTITY || rc == GPU_OPEN_UNVERIFIABLE) return GPU_PROBE_SETUP;
        return rc;
    }
    const int R = GST_ROWS, C = GST_COLS;
    const VkDeviceSize dsz = (VkDeviceSize)R * C / 2, ssz = (VkDeviceSize)R * (C / QBLOCK) * 2, per = ALIGN(dsz) + ALIGN(ssz);
    const VkDeviceSize yoff = ALIGN((VkDeviceSize)C * sizeof(float)), stride = ALIGN((VkDeviceSize)R * sizeof(float));
    Buf wb = {0}, xb = {0}, rb = {0};
    if (buf_create(g, GPU_MEM_TEMPORARY, &wb, per * (VkDeviceSize)nmats, 0) ||
        buf_create(g, GPU_MEM_TEMPORARY, &xb, yoff + stride * (VkDeviceSize)nmats, 0) ||
        buf_create(g, GPU_MEM_TEMPORARY, &rb, PROBE_SAMPLES * sizeof(float), 2) || !rb.map) {
        if (err && errn > 0) snprintf(err, (size_t)errn, "allocation failed: Q4 buffers or coherent readback");
        rc = GPU_PROBE_ALLOCATION; goto done;
    }
    double expected[PROBE_SAMPLES];
    memset(rb.map, 0xff, PROBE_SAMPLES * sizeof(float)); /* NaN if no copy took place */
    const char *stage = "input upload";
    VkResult vr = probe_begin(g);
    if (vr != VK_SUCCESS) goto submit_failed;
    vkCmdFillBuffer(g->cmd, wb.buf, 0, per * (VkDeviceSize)nmats, 0x38383838u);
    vkCmdFillBuffer(g->cmd, xb.buf, yoff, stride, 0x7fc00000u); /* NaN if a sampled row is never written */
    barrier(g);   /* fill -> subset updates */
    probe_inputs(g, &wb, &xb, ALIGN(dsz), expected);
    barrier(g);
    if ((vr = probe_finish(g, &safe_to_free)) != VK_SUCCESS) goto submit_failed;
    GMat W[64];
    for (int i = 0; i < nmats; i++) { W[i].d = wb.addr + per * (VkDeviceSize)i; W[i].s = W[i].d + ALIGN(dsz); W[i].m = 0; W[i].type = WT_Q4; W[i].cols = C; W[i].rows = R; }
    double t[3]; int n = 0, slow = 0;
    for (int pass = 0; pass < 4; pass++) {   /* pass 0 warms up (a quarter of the matrices) */
        int k = pass == 0 ? (nmats + 3) / 4 : nmats;
        stage = pass == 0 ? "Q4 warm-up" : "Q4 timing pass";
        double t0 = now_sec();
        if ((vr = probe_begin(g)) != VK_SUCCESS) goto submit_failed;
        group(g, 1);
        /* The group overlaps independent dispatches: each MUST have a disjoint destination. */
        for (int i = 0; i < k; i++) mm(g, &W[i], xb.addr, C, xb.addr + yoff + stride * (VkDeviceSize)i, R, 1, 0, 0, 1);
        group(g, 0);
        if ((vr = probe_finish(g, &safe_to_free)) != VK_SUCCESS) goto submit_failed;
        double dt = now_sec() - t0;
        if (!isfinite(dt) || dt <= 0) goto timing_failed;
        if (pass == 0) {
            slow = dt * 4 > 0.08;
            stage = "Q4 readback";
            if ((vr = probe_begin(g)) != VK_SUCCESS) goto submit_failed;
            probe_readback(g, &xb, yoff, &rb);
            if ((vr = probe_finish(g, &safe_to_free)) != VK_SUCCESS) goto submit_failed;
            for (int i = 0; i < PROBE_SAMPLES; i++) {
                float got;
                memcpy(&got, rb.map + (size_t)i * sizeof got, sizeof got);
                /* Terms are multiples of 1/16; even the sum of their magnitudes in those units
                   is <= 4096*8*2*2*16 < 2^24. Any fp32 reduction order is exact here. */
                if (!isfinite(got) || fabs((double)got - expected[i]) > 1.0/32.0) {
                    if (err && errn > 0) snprintf(err, (size_t)errn, "bad Q4 output at row %d: got %.9g, expected %.9g",
                                                 probe_rows[i], (double)got, expected[i]);
                    rc = GPU_PROBE_BAD_OUTPUT; goto done;
                }
            }
            continue;
        }
        t[n++] = dt;
        if (slow) break;
    }
    qsort(t, (size_t)n, sizeof t[0], cmp_dbl);
    double rate = ((double)(dsz + ssz) * nmats) / t[n / 2] / 1e9;
    if (!isfinite(rate) || rate <= 0) goto timing_failed;
    *gbs = rate; rc = GPU_PROBE_OK; goto done;
timing_failed:
    if (err && errn > 0) snprintf(err, (size_t)errn, "invalid elapsed time for Q4 probe");
    rc = GPU_PROBE_TIMING; goto done;
submit_failed:
    if (err && errn > 0) snprintf(err, (size_t)errn, "%s failed (VkResult %d)%s", stage, (int)vr,
                                 safe_to_free ? "" : "; GPU completion unknown");
    rc = GPU_PROBE_SUBMISSION;
done:
    /* An expired fence does not retire work. Keep every referenced allocation. */
    if (safe_to_free) { buf_free(g, &rb); buf_free(g, &xb); buf_free(g, &wb); gpu_close(g); }
    else probe_quarantined = 1;
    return rc;
}
int gpu_selftest(int device, int nmats, double *gbs, char *err, int errn) {
    return selftest_device(device, NULL, nmats, gbs, err, errn);
}
int gpu_selftest_identified(const GpuCatalogDevice *d, int n, double *gbs, char *err, int errn) {
    if (!d || d->raw_index < 0 || d->usable_index < 0) {
        if (gbs) *gbs = 0;
        if (err && errn > 0) snprintf(err, (size_t)errn, "invalid Q4 catalog selection");
        return GPU_PROBE_ARGUMENT;
    }
    return selftest_device(d->raw_index, d, n, gbs, err, errn);
}

/* Phase L4 Vulkan FLUTE + portable + SLM LUT-GEMM shader parity self-test. */
static uint32_t vk_lut_lcg(uint32_t *s) { *s = (*s) * 1664525u + 1013904223u; return *s; }
static float vk_lut_u(uint32_t *s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(vk_lut_lcg(s) >> 8) * (1.0f / 16777216.0f));
}
static void vk_lut_dequant_ref(int type, const uint8_t *row, int cols, float *out) {
    int nb = cols / QBLOCK;
    if (type == WT_IQ4NL || type == WT_KF4) {
        const int8_t *lut = (type == WT_IQ4NL) ? IQ4NL_VALUES : KF4_VALUES;
        const uint8_t *qs = row + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            uint16_t u; memcpy(&u, row + (size_t)b * 2u, 2u);
            float d = f16_to_f32(u);
            const uint8_t *qb = qs + (size_t)b * 16u;
            for (int j = 0; j < 16; j++) {
                out[b * 32 + j]      = d * (float)lut[qb[j] & 15u];
                out[b * 32 + 16 + j] = d * (float)lut[qb[j] >> 4u];
            }
        }
    } else if (type == WT_TQ2) {
        float rd; memcpy(&rd, row, 4u);
        const uint8_t *qs = row + 4u + (size_t)nb * 2u;
        for (int b = 0; b < nb; b++) {
            uint16_t u; memcpy(&u, row + 4u + (size_t)b * 2u, 2u);
            float d = rd * f16_to_f32(u);
            const uint8_t *qb = qs + (size_t)b * 8u;
            for (int j = 0; j < 32; j++) {
                uint8_t c = (uint8_t)((qb[j >> 2] >> (2 * (j & 3))) & 3u);
                int t = (c == 0u) ? -1 : ((c == 2u) ? 1 : 0);
                out[b * 32 + j] = d * (float)t;
            }
        }
    } else if (type == WT_Q3 || type == WT_Q2A) {
        uint16_t hd[2]; memcpy(hd, row, 4u);
        float dsc = f16_to_f32(hd[0]), dmn = f16_to_f32(hd[1]);
        const uint8_t *sc8 = row + 4u, *mn8 = sc8 + nb, *q = mn8 + nb;
        int G = (type == WT_Q3) ? 96 : 64;
        for (int b = 0; b < nb; b++) {
            float d = dsc * (float)sc8[b], m = dmn * (float)mn8[b];
            const uint8_t *gp = q + (size_t)(b >> 3) * (size_t)G;
            for (int j = 0; j < 32; j++) {
                int v = 2 * ((j >> 2) & 3) + (j >> 4);
                int pos = 4 * (b & 7) + (j & 3);
                int c = (gp[(v & 1) * 32 + pos] >> (2 * (v >> 1))) & 3;
                if (type == WT_Q3) c |= ((gp[64 + pos] >> v) & 1) << 2;
                out[b * 32 + j] = d * (float)c - m;
            }
        }
    }
}
static int vk_lut_run_one(Gpu *g, VkPipeline pipe, const GMat *W, Addr x_addr, Addr y_addr, Addr idx_addr,
                          int rows_eff, int T, int xdiv, int ks_flags, Buf *io, size_t io_y_off,
                          const float *y_ref, float *y_got, const char *label) {
    PcMM p = { W->d, W->s, x_addr, y_addr, idx_addr, W->m,
               W->type, rows_eff, W->cols, T, W->cols, rows_eff, xdiv, ks_flags };
    int ksplit = (!(ks_flags & 2) && !idx_addr && (ks_flags & 1)) ? 1 : 0;
    uint32_t gx = ksplit ? (uint32_t)((rows_eff + 1) / 2) : (uint32_t)((rows_eff + 15) / 16);
    uint32_t gy = idx_addr ? (uint32_t)T : (uint32_t)((T + 7) / 8);
    size_t n_out = (size_t)T * (size_t)rows_eff;
    if (cmd_begin(g)) return -1;
    vkCmdFillBuffer(g->cmd, io->buf, io_y_off, (VkDeviceSize)(n_out * sizeof(float)), 0x7fc00000u);
    barrier(g);
    vkCmdBindPipeline(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    g->bound = -1;
    vkCmdPushConstants(g->cmd, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
    vkCmdDispatch(g->cmd, gx, gy, 1);
    barrier(g);
    if (cmd_submit_wait(g)) return -1;
    memcpy(y_got, io->map + io_y_off, n_out * sizeof(float));
    if (projection_f32_compare(y_ref, y_got, n_out, 2.5e-2f, 2e-3f) != PROJECTION_OK) {
        fprintf(stderr, "error: lut-check: Vulkan %s mismatch (type=%d rows=%d cols=%d T=%d ks=%d)\n",
                label, W->type, rows_eff, W->cols, T, ks_flags);
        return -1;
    }
    return 0;
}
int gpu_lut_selftest(void) {
    Gpu *g = gpu_open(-1);
    if (!g) {
        puts("lut-check: no Vulkan 1.2 GPU detected, skipping Phase L4 GPU shader parity check.");
        return 0;
    }
    if (!g->pipe[PL_LUT_GEMV]) {
        fputs("error: lut-check: Vulkan PL_LUT_GEMV pipeline failed to initialize\n", stderr);
        gpu_close(g);
        return 1;
    }
    int rc = 1;
    VkPipeline port_pipe = VK_NULL_HANDLE;
    {
        VkShaderModuleCreateInfo sci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sci.codeSize = sizeof SPV_LUT_GEMV; sci.pCode = SPV_LUT_GEMV;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(g->dev, &sci, NULL, &sm) == VK_SUCCESS) {
            VkComputePipelineCreateInfo pci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pci.stage.module = sm; pci.stage.pName = "main";
            pci.layout = g->layout;
            (void)vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &pci, NULL, &port_pipe);
            vkDestroyShaderModule(g->dev, sm, NULL);
        }
    }
    if (!g->uma && buf_create(g, GPU_MEM_STAGING, &g->stage, STAGE_SIZE, 1)) goto cleanup;

    static const int types[5] = { WT_IQ4NL, WT_KF4, WT_Q3, WT_Q2A, WT_TQ2 };
    static const int cols_arr[2] = { 256, 512 };
    const int R_EX = 67, N_EX = 2, R_TOT = R_EX * N_EX, MAX_T = 8;
    uint32_t rng = 0x71B9C4D3u;

    for (int ci = 0; ci < 2; ci++) {
        int cols = cols_arr[ci];
        int nb = cols / QBLOCK;
        float *X     = (float *)calloc((size_t)MAX_T * (size_t)cols, sizeof(float));
        float *w_f32 = (float *)calloc((size_t)R_TOT * (size_t)cols, sizeof(float));
        float *y_ref = (float *)calloc((size_t)MAX_T * (size_t)R_TOT, sizeof(float));
        float *y_got = (float *)calloc((size_t)MAX_T * (size_t)R_TOT, sizeof(float));
        if (!X || !w_f32 || !y_ref || !y_got) { free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup; }
        for (int i = 0; i < MAX_T * cols; i++) X[i] = vk_lut_u(&rng, -2.0f, 2.0f);

        size_t x_sz = ALIGN((size_t)MAX_T * (size_t)cols * sizeof(float));
        size_t idx_sz = ALIGN(16u * sizeof(int32_t));
        size_t y_sz = ALIGN((size_t)MAX_T * (size_t)R_TOT * sizeof(float));
        Buf io = {0};
        if (buf_create(g, GPU_MEM_TEMPORARY, &io, x_sz + idx_sz + y_sz, 2) || !io.map) {
            buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
        }
        memcpy(io.map, X, (size_t)MAX_T * (size_t)cols * sizeof(float));
        int32_t ex_idx[4] = { 1, -1, 0, 1 };
        memcpy(io.map + x_sz, ex_idx, sizeof ex_idx);

        for (int ti = 0; ti < 5; ti++) {
            int type = types[ti];
            size_t rb = weight_row_bytes(type, cols);
            uint8_t *wraw = (uint8_t *)calloc((size_t)R_TOT, rb);
            if (!wraw) { buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup; }

            for (int r = 0; r < R_TOT; r++) {
                uint8_t *rp = wraw + (size_t)r * rb;
                if (type == WT_IQ4NL || type == WT_KF4) {
                    for (int b = 0; b < nb; b++) {
                        uint16_t s = f32_to_f16(vk_lut_u(&rng, 0.005f, 0.025f));
                        memcpy(rp + (size_t)b * 2u, &s, 2u);
                    }
                    uint8_t *qs = rp + (size_t)nb * 2u;
                    for (int j = 0; j < cols / 2; j++) qs[j] = (uint8_t)(vk_lut_lcg(&rng) >> 24);
                } else if (type == WT_TQ2) {
                    float rd = vk_lut_u(&rng, 0.3f, 1.6f);
                    memcpy(rp, &rd, 4u);
                    for (int b = 0; b < nb; b++) {
                        uint16_t s = f32_to_f16(vk_lut_u(&rng, 0.1f, 0.8f));
                        memcpy(rp + 4u + (size_t)b * 2u, &s, 2u);
                    }
                    uint8_t *qs = rp + 4u + (size_t)nb * 2u;
                    for (int j = 0; j < nb * 8; j++) qs[j] = (uint8_t)(vk_lut_lcg(&rng) >> 24);
                } else {
                    uint16_t hd[2] = { f32_to_f16(vk_lut_u(&rng, 0.004f, 0.015f)), f32_to_f16(vk_lut_u(&rng, 0.002f, 0.01f)) };
                    memcpy(rp, hd, 4u);
                    uint8_t *sc8 = rp + 4u, *mn8 = sc8 + nb, *qp = mn8 + nb;
                    for (int b = 0; b < nb; b++) {
                        sc8[b] = (uint8_t)(vk_lut_lcg(&rng) % 200u);
                        mn8[b] = (uint8_t)(vk_lut_lcg(&rng) % 150u);
                    }
                    size_t qbytes = (size_t)(nb / 8) * (size_t)asym_G(type);
                    for (size_t j = 0; j < qbytes; j++) qp[j] = (uint8_t)(vk_lut_lcg(&rng) >> 24);
                }
                vk_lut_dequant_ref(type, rp, cols, w_f32 + (size_t)r * (size_t)cols);
            }

            QMat qm = { .data = wraw, .type = type, .rows = R_TOT, .cols = cols, .row_bytes = rb };
            Buf wb = {0};
            GMat gm = {0};
            VkDeviceSize woff = 0;
            if (buf_create(g, GPU_MEM_TEMPORARY, &wb, mat_bytes(&qm), g->uma) ||
                upload_mat(g, &wb, &woff, &qm, &gm) || stage_flush(g)) {
                buf_free(g, &wb); free(wraw); buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
            }

            VkPipeline pipes[2] = { g->pipe[PL_LUT_GEMV], port_pipe };
            const char *pnames[2] = { g->lut_sub32 ? "flute32" : "portable", "portable" };
            int np = (g->lut_sub32 && port_pipe) ? 2 : 1;

            for (int pi = 0; pi < np; pi++) {
                /* 1. Dense T = 1, 3, 8 (rows = 67, ks = 0) */
                static const int t_cases[3] = { 1, 3, 8 };
                for (int tc = 0; tc < 3; tc++) {
                    int T = t_cases[tc];
                    for (int t = 0; t < T; t++)
                        for (int r = 0; r < R_EX; r++) {
                            double a = 0.0;
                            for (int j = 0; j < cols; j++) a += (double)w_f32[(size_t)r * (size_t)cols + (size_t)j] * (double)X[(size_t)t * (size_t)cols + (size_t)j];
                            y_ref[(size_t)t * (size_t)R_EX + (size_t)r] = (float)a;
                        }
                    if (vk_lut_run_one(g, pipes[pi], &gm, io.addr, io.addr + x_sz + idx_sz, 0,
                                       R_EX, T, 1, 0, &io, x_sz + idx_sz, y_ref, y_got, pnames[pi]) != 0) {
                        buf_free(g, &wb); free(wraw); buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
                    }
                }
                /* 2. Small-row K-split (rows = 19, ks = 1, T = 1, 3) */
                for (int T = 1; T <= 3; T += 2) {
                    const int R_SM = 19;
                    for (int t = 0; t < T; t++)
                        for (int r = 0; r < R_SM; r++) {
                            double a = 0.0;
                            for (int j = 0; j < cols; j++) a += (double)w_f32[(size_t)r * (size_t)cols + (size_t)j] * (double)X[(size_t)t * (size_t)cols + (size_t)j];
                            y_ref[(size_t)t * (size_t)R_SM + (size_t)r] = (float)a;
                        }
                    if (vk_lut_run_one(g, pipes[pi], &gm, io.addr, io.addr + x_sz + idx_sz, 0,
                                       R_SM, T, 1, 1, &io, x_sz + idx_sz, y_ref, y_got, pnames[pi]) != 0) {
                        buf_free(g, &wb); free(wraw); buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
                    }
                }
                /* 3. Expert mode (idx = [1, -1, 0, 1], xdiv = 2, T = 4, ks = 0) */
                for (int s = 0; s < 4; s++) {
                    int e = ex_idx[s], xr = s / 2;
                    for (int r = 0; r < R_EX; r++) {
                        double a = 0.0;
                        if (e >= 0) {
                            int wr = e * R_EX + r;
                            for (int j = 0; j < cols; j++) a += (double)w_f32[(size_t)wr * (size_t)cols + (size_t)j] * (double)X[(size_t)xr * (size_t)cols + (size_t)j];
                        }
                        y_ref[(size_t)s * (size_t)R_EX + (size_t)r] = (float)a;
                    }
                }
                if (vk_lut_run_one(g, pipes[pi], &gm, io.addr, io.addr + x_sz + idx_sz, io.addr + x_sz,
                                   R_EX, 4, 2, 0, &io, x_sz + idx_sz, y_ref, y_got, pnames[pi]) != 0) {
                    buf_free(g, &wb); free(wraw); buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
                }
                /* 4. Mode B SLM LUT-GEMM (ks = 2) for WT_Q3, WT_Q2A, WT_TQ2 at T = 1, 3, 4 */
                if (type == WT_Q3 || type == WT_Q2A || type == WT_TQ2) {
                    static const int slm_t[3] = { 1, 3, 4 };
                    for (int sc = 0; sc < 3; sc++) {
                        int T = slm_t[sc];
                        for (int t = 0; t < T; t++)
                            for (int r = 0; r < R_EX; r++) {
                                double a = 0.0;
                                for (int j = 0; j < cols; j++) a += (double)w_f32[(size_t)r * (size_t)cols + (size_t)j] * (double)X[(size_t)t * (size_t)cols + (size_t)j];
                                y_ref[(size_t)t * (size_t)R_EX + (size_t)r] = (float)a;
                            }
                        if (vk_lut_run_one(g, pipes[pi], &gm, io.addr, io.addr + x_sz + idx_sz, 0,
                                           R_EX, T, 1, 2, &io, x_sz + idx_sz, y_ref, y_got,
                                           pi == 0 ? "flute32-slm" : "portable-slm") != 0) {
                            buf_free(g, &wb); free(wraw); buf_free(g, &io); free(X); free(w_f32); free(y_ref); free(y_got); goto cleanup;
                        }
                    }
                }
            }

            buf_free(g, &wb);
            free(wraw);
        }

        buf_free(g, &io);
        free(X); free(w_f32); free(y_ref); free(y_got);
    }

    /* P2.2: Vulkan ew.comp op=19 Hadamard+Rademacher parity against CPU (HAD64 & HAD128). */
    {
        static const int b_list[2] = { 64, 128 };
        const int T_h = 3, D_h = 256;
        size_t h_sz = ALIGN((size_t)T_h * (size_t)D_h * sizeof(float));
        Buf hio = {0};
        float *h_in = (float *)malloc((size_t)T_h * (size_t)D_h * sizeof(float));
        float *h_ref = (float *)malloc((size_t)T_h * (size_t)D_h * sizeof(float));
        if (!h_in || !h_ref || buf_create(g, GPU_MEM_TEMPORARY, &hio, h_sz, 2) || !hio.map) {
            free(h_in); free(h_ref); buf_free(g, &hio); goto cleanup;
        }
        for (int bi = 0; bi < 2; bi++) {
            int blk = b_list[bi];
            uint32_t rseed = had_role_seed(HAD_DEFAULT_SEED, bi, HAD_BIT_ATTN_IN);
            for (int i = 0; i < T_h * D_h; i++) h_in[i] = vk_lut_u(&rng, -3.0f, 3.0f);
            memcpy(h_ref, h_in, (size_t)T_h * (size_t)D_h * sizeof(float));
            had_transform_rows(h_ref, T_h, D_h, D_h, blk, rseed);
            memcpy(hio.map, h_in, (size_t)T_h * (size_t)D_h * sizeof(float));
            if (cmd_begin(g)) { free(h_in); free(h_ref); buf_free(g, &hio); goto cleanup; }
            PcEw he = {0};
            he.op = 19; he.a = hio.addr; he.b = hio.addr;
            he.count = T_h * D_h; he.n = he.as = he.bs = D_h;
            he.k = blk; he.hc = (int)rseed; he.f = had_scale_for_block(blk);
            ew(g, he);
            if (cmd_submit_wait(g)) { free(h_in); free(h_ref); buf_free(g, &hio); goto cleanup; }
            const float *h_got = (const float *)hio.map;
            float max_err = 0.0f;
            for (int i = 0; i < T_h * D_h; i++) {
                float e = fabsf(h_got[i] - h_ref[i]);
                if (e > max_err) max_err = e;
            }
            if (!isfinite(max_err) || max_err > 1e-4f) {
                fprintf(stderr, "error: lut-check: Vulkan Hadamard op=19 mismatch (blk=%d max_err=%g)\n", blk, max_err);
                free(h_in); free(h_ref); buf_free(g, &hio); goto cleanup;
            }
        }
        buf_free(g, &hio);
        free(h_in); free(h_ref);
    }

    /* P3.1 + P3.2: Vulkan WT_EXL3 (exl3_gemv.comp, k2=3,4,5,6) and WT_MXFP4 (mm.comp/mm4.comp) CPU==GPU parity. */
    {
        if (!g->pipe[PL_EXL3]) { fputs("error: lut-check: PL_EXL3 pipeline missing\n", stderr); goto cleanup; }
        static const int k2_list[4] = { 3, 4, 5, 6 };
        const int ex_rows = 256, ex_cols = 256, ex_T = 3;
        float *w_f32 = (float *)malloc((size_t)ex_rows * (size_t)ex_cols * sizeof(float));
        uint16_t *su = (uint16_t *)malloc((size_t)ex_cols * sizeof(uint16_t));
        float *x_in = (float *)malloc((size_t)ex_T * (size_t)ex_cols * sizeof(float));
        float *y_ref = (float *)malloc((size_t)ex_T * (size_t)ex_rows * sizeof(float));
        float *y_got = (float *)malloc((size_t)ex_T * (size_t)ex_rows * sizeof(float));
        if (!w_f32 || !su || !x_in || !y_ref || !y_got) {
            free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup;
        }
        for (int i = 0; i < ex_rows * ex_cols; i++) w_f32[i] = vk_lut_u(&rng, -0.5f, 0.5f);
        for (int c = 0; c < ex_cols; c++) su[c] = exl3_f32_to_f16((c & 1) ? 0.85f : -1.15f);
        for (int i = 0; i < ex_T * ex_cols; i++) x_in[i] = vk_lut_u(&rng, -1.5f, 1.5f);
        size_t xsz = ALIGN((size_t)ex_T * (size_t)ex_cols * sizeof(float));
        size_t ysz = ALIGN((size_t)ex_T * (size_t)ex_rows * sizeof(float));
        Buf xio = {0};
        if (buf_create(g, GPU_MEM_TEMPORARY, &xio, xsz + ysz, 2) || !xio.map) {
            free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); buf_free(g, &xio); goto cleanup;
        }
        memcpy(xio.map, x_in, (size_t)ex_T * (size_t)ex_cols * sizeof(float));
        for (int ki = 0; ki < 4; ki++) {
            int k2 = k2_list[ki];
            size_t rb = exl3_row_bytes(ex_cols, k2);
            size_t tot = (size_t)ex_rows * rb;
            uint8_t *wraw = (uint8_t *)calloc(1, tot);
            if (!wraw) { buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
            for (int s = 0; s < ex_rows / 128; s++)
                exl3_encode_strip_f32(w_f32 + (size_t)s * 128u * (size_t)ex_cols, ex_cols, k2, su, wraw + (size_t)s * 128u * rb);
            QMat qm = { wraw, WT_EXL3, ex_rows, ex_cols, rb, su };
            for (int r = 0; r < ex_rows; r++) {
                float rt[3];
                dot_rows(&qm, r, ex_T, x_in, ex_cols, NULL, NULL, ex_cols, rt);
                for (int t = 0; t < ex_T; t++) y_ref[t * ex_rows + r] = rt[t];
            }
            Buf wb = {0};
            GMat gm = {0};
            VkDeviceSize off = 0;
            if (buf_create(g, GPU_MEM_WEIGHTS, &wb, mat_bytes(&qm), g->uma) || upload_mat(g, &wb, &off, &qm, &gm) || stage_flush(g)) {
                buf_free(g, &wb); free(wraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup;
            }
            if (cmd_begin(g)) { buf_free(g, &wb); free(wraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
            mm(g, &gm, xio.addr, ex_cols, xio.addr + xsz, ex_rows, ex_T, 0, 0, 1);
            if (cmd_submit_wait(g)) { buf_free(g, &wb); free(wraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
            memcpy(y_got, xio.map + xsz, (size_t)ex_T * (size_t)ex_rows * sizeof(float));
            float max_err = 0.0f;
            for (int i = 0; i < ex_T * ex_rows; i++) { float e = fabsf(y_got[i] - y_ref[i]); if (e > max_err) max_err = e; }
            buf_free(g, &wb);
            free(wraw);
            if (!isfinite(max_err) || max_err > 2e-3f) {
                fprintf(stderr, "error: lut-check: Vulkan WT_EXL3 parity mismatch (k2=%d max_err=%g)\n", k2, max_err);
                buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup;
            }
        }
        /* P3.2: WT_MXFP4 CPU vs Vulkan (T=1 and T=3) */
        {
            size_t mrb = weight_row_bytes(WT_MXFP4, ex_cols);
            uint8_t *mraw = (uint8_t *)malloc((size_t)ex_rows * mrb);
            if (!mraw) { buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
            for (int r = 0; r < ex_rows; r++) mxfp4_quantize_row_f32(w_f32 + (size_t)r * (size_t)ex_cols, ex_cols, mraw + (size_t)r * mrb);
            QMat qm = { mraw, WT_MXFP4, ex_rows, ex_cols, mrb, NULL };
            for (int r = 0; r < ex_rows; r++) {
                float rt[3];
                dot_rows(&qm, r, ex_T, x_in, ex_cols, NULL, NULL, ex_cols, rt);
                for (int t = 0; t < ex_T; t++) y_ref[t * ex_rows + r] = rt[t];
            }
            Buf wb = {0}; GMat gm = {0}; VkDeviceSize off = 0;
            if (buf_create(g, GPU_MEM_WEIGHTS, &wb, mat_bytes(&qm), g->uma) || upload_mat(g, &wb, &off, &qm, &gm) || stage_flush(g)) {
                buf_free(g, &wb); free(mraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup;
            }
            for (int ttest = 1; ttest <= ex_T; ttest += 2) {
                if (cmd_begin(g)) { buf_free(g, &wb); free(mraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
                mm(g, &gm, xio.addr, ex_cols, xio.addr + xsz, ex_rows, ttest, 0, 0, 1);
                if (cmd_submit_wait(g)) { buf_free(g, &wb); free(mraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup; }
                memcpy(y_got, xio.map + xsz, (size_t)ttest * (size_t)ex_rows * sizeof(float));
                float max_err = 0.0f;
                for (int i = 0; i < ttest * ex_rows; i++) { float e = fabsf(y_got[i] - y_ref[i]); if (e > max_err) max_err = e; }
                if (!isfinite(max_err) || max_err > 1e-3f) {
                    fprintf(stderr, "error: lut-check: Vulkan WT_MXFP4 parity mismatch (T=%d max_err=%g)\n", ttest, max_err);
                    buf_free(g, &wb); free(mraw); buf_free(g, &xio); free(w_f32); free(su); free(x_in); free(y_ref); free(y_got); goto cleanup;
                }
            }
            buf_free(g, &wb);
            free(mraw);
        }
        buf_free(g, &xio);
        free(w_f32); free(su); free(x_in); free(y_ref); free(y_got);
    }

    {
        GpuSnapshot snap;
        if (gpu_snapshot(g, &snap) != GPU_SNAPSHOT_OK || !snap.accounting_valid) {
            fputs("error: lut-check: Vulkan GPU_MEMORY accounting_valid != 1\n", stderr);
            goto cleanup;
        }
        printf("LUT Phase L4 + P2.2 Hadamard + P3.1 EXL3 + P3.2 MXFP4 Vulkan self-test passed (%s, %s%s + EXL3 k2=3..6 + MXFP4, GPU_MEMORY valid=1).\n",
               g->props.deviceName, g->lut_sub32 ? "FLUTE32" : "portable", (g->lut_sub32 && port_pipe) ? " + portable" : "");
    }
    rc = 0;

cleanup:
    if (port_pipe) vkDestroyPipeline(g->dev, port_pipe, NULL);
    if (g->stage.buf) buf_free(g, &g->stage);
    gpu_close(g);
    return rc;
}

/* Checked, single-matrix projection. Packed and expanded storage share the
   same ownership, bounded uploads, synchronization and output checks. */
static int op_error(char *err, int errn, int rc, const char *reason) {
    if (err && errn > 0) snprintf(err, (size_t)errn, "%s", reason);
    return rc;
}

static int op_submit_error(Gpu *g, const char *stage, VkResult vr, char *err, int errn) {
    gpu_fault(g,vr,stage);
    if (err && errn > 0) snprintf(err, (size_t)errn, "%s failed (VkResult %d)%s", stage, (int)vr,
                                g->op_in_flight ? "; GPU completion unknown" : "");
    return GPU_PROBE_SUBMISSION;
}

static VkResult op_finish(Gpu *g) {
    VkResult vr = vkEndCommandBuffer(g->cmd);
    if (vr == VK_SUCCESS) vr = vkResetFences(g->dev, 1, &g->fence);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g->cmd;
    VkSemaphore wsems[2];
    VkPipelineStageFlags wst[2];
    int nws = 0;
    if (g->tsem_wait) { wsems[nws] = g->tsem; wst[nws++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; g->tsem_wait = 0; }
    if (g->xsem_wait) { wsems[nws] = g->xsem_wait; wst[nws++] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; g->xsem_wait = VK_NULL_HANDLE; }
    if (nws) { si.waitSemaphoreCount = (uint32_t)nws; si.pWaitSemaphores = wsems; si.pWaitDstStageMask = wst; }
    if (vr == VK_SUCCESS) vr = submit_one(g, g->queue, &si, g->fence);
    return vr == VK_SUCCESS ? wait_one(g, g->fence) : vr;
}

static int projection_copy(Gpu *g, VkDeviceSize offset, VkDeviceSize bytes, char *err, int errn) {
    if (!bytes || ((offset | bytes) & 3) || bytes > g->op_upload.size ||
        offset > g->op_weights.size || bytes > g->op_weights.size - offset) {
        g->op_failed = 1;
        return op_error(err, errn, GPU_PROBE_SETUP, "native output projection upload exceeds buffer bounds");
    }
    VkResult vr = probe_begin(g);
    if (vr == VK_SUCCESS) {
        if (g->traffic) g->upload_requested += bytes;
        VkBufferCopy copy = {0, offset, bytes};
        record_buffer_copy(g, &g->evidence.staged_recorded, g->op_upload.buf, g->op_weights.buf, 1, &copy);
        vr = op_finish(g);
    }
    return vr == VK_SUCCESS ? GPU_PROBE_OK : op_submit_error(g, "native output projection upload", vr, err, errn);
}

static int projection_upload(Gpu *g, VkDeviceSize offset, const void *src, size_t bytes, char *err, int errn) {
    const uint8_t *p = src;
    while (bytes) {
        if (ctrlc_pressed()) {
            g->op_failed = 1;
            return op_error(err, errn, GPU_PROBE_SETUP, "packed projection upload cancelled");
        }
        size_t n = bytes < g->op_upload.size ? bytes : (size_t)g->op_upload.size;
        size_t padded = (n + 3u) & ~(size_t)3;
        memcpy(g->op_upload.map, p, n);
        if (padded > n) memset(g->op_upload.map + n, 0, padded - n);
        int rc = projection_copy(g, offset, padded, err, errn);
        if (rc) return rc;
        offset += n;
        p += n;
        bytes -= n;
    }
    return GPU_PROBE_OK;
}

static int projection_setup(Gpu *g, int rows, int cols, gpu_nl_head_rows_fn fill, void *ud,
                            const GpuNvfp4Matrix *packed, char *err, int errn) {
    if (g) g->evidence.head_attempted = 1;
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->op_private || g->op_context || g->nl_rows || g->op_failed || (!fill && !packed) || rows <= 0 || cols <= 0 || cols % 4 ||
        rows > INT32_MAX - 7 || cols > INT32_MAX - 128 || (uint64_t)rows * cols > UINT32_MAX) {
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid native output projection setup");
    }
    const uint64_t elements = (uint64_t)rows * cols;
    if (packed && (cols % 16 || !packed->values || !packed->scales || !packed->lut ||
                   packed->value_bytes != elements / 2 || packed->scale_bytes != elements / 16))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid NVFP4 projection layout");
    const VkPhysicalDeviceLimits *limits = &g->props.limits;
    const uint32_t groups = packed ? ((uint32_t)rows + 3) / 4 :
                            rows < 512 ? ((uint32_t)rows + 1) / 2 : ((uint32_t)rows + 7) / 8;
    if (packed && !g->pipe[PL_NVFP4])
        return op_error(err, errn, GPU_PROBE_UNSUPPORTED, "packed NVFP4 projection pipeline unavailable");
    if (groups > limits->maxComputeWorkGroupCount[0] || limits->maxComputeWorkGroupSize[0] < 128 ||
        limits->maxComputeWorkGroupInvocations < 128 || limits->maxComputeSharedMemorySize < (packed ? 512u : 8192u)) {
        return op_error(err, errn, GPU_PROBE_UNSUPPORTED, "GPU limits do not support native output projection");
    }
    size_t weights_size, output_size;
    /* One input vector, cols input features and rows vocabulary logits. */
    if (projection_f32_bytes(1, cols, rows, &weights_size, &output_size)!=PROJECTION_OK)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid native output projection byte size");
    const VkDeviceSize row_bytes = (VkDeviceSize)cols * sizeof(float);
    VkDeviceSize weights_bytes = (VkDeviceSize)weights_size;
    VkDeviceSize scales = 0, lut = 0;
    if (packed) {
        scales = packed->value_bytes;
        lut = scales + ((packed->scale_bytes + 3ull) & ~3ull);
        weights_bytes = lut + 256 * sizeof(float);
    }
    const VkDeviceSize out_bytes = (VkDeviceSize)output_size;
    const VkDeviceSize io_bytes = ALIGN(row_bytes) + out_bytes;
    VkPhysicalDeviceMaintenance3Properties m3 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m3};
    vkGetPhysicalDeviceProperties2(g->phys, &props);
    if (weights_bytes > m3.maxMemoryAllocationSize || io_bytes > m3.maxMemoryAllocationSize ||
        weights_bytes > SIZE_MAX || io_bytes > SIZE_MAX) {
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "native output projection exceeds GPU allocation limits");
    }
    size_t batch = (size_t)((16u << 20) / row_bytes);
    if (!batch) batch = 1;
    if (batch > (size_t)rows) batch = (size_t)rows;
    const VkDeviceSize upload_bytes = packed ? (weights_bytes < (16u << 20) ? weights_bytes : (16u << 20)) :
                                             row_bytes * batch;
    if (weights_bytes + upload_bytes + 2 * io_bytes > gpu_usable_bytes(g)) {
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "insufficient GPU memory for native output projection");
    }
    if (buf_create(g, GPU_MEM_HEAD, &g->op_weights, weights_bytes, 0) || buf_create(g, GPU_MEM_STAGING, &g->op_upload, upload_bytes, 1) ||
        buf_create(g, GPU_MEM_HEAD_WORK, &g->op_work_buf, io_bytes, 0) || buf_create(g, GPU_MEM_IO, &g->op_io, io_bytes, 2)) {
        g->op_failed = 1;
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "could not allocate native output projection buffers");
    }
    if (packed) {
        int rc = projection_upload(g, 0, packed->values, packed->value_bytes, err, errn);
        if (!rc) rc = projection_upload(g, scales, packed->scales, packed->scale_bytes, err, errn);
        if (!rc) rc = projection_upload(g, lut, packed->lut, 256 * sizeof(float), err, errn);
        if (rc) return rc;
        g->nv_scales = scales;
        g->nv_lut = lut;
    } else for (size_t first = 0; first < (size_t)rows; first += batch) {
        size_t count = (size_t)rows - first;
        if (count > batch) count = batch;
        if (row_bytes * count > g->op_upload.size || fill(ud, first, count, (float *)g->op_upload.map)) {
            g->op_failed = 1;
            return op_error(err, errn, GPU_PROBE_SETUP, "could not expand native output projection weights");
        }
        int rc = projection_copy(g, row_bytes * first, row_bytes * count, err, errn);
        if (rc) return rc;
    }
    buf_free(g, &g->op_upload);
    g->nl_rows = rows;
    g->nl_cols = cols;
    return GPU_PROBE_OK;
}

int gpu_nl_head_setup(Gpu *g, int rows, int cols, gpu_nl_head_rows_fn fill, void *ud, char *err, int errn) {
    return projection_setup(g, rows, cols, fill, ud, NULL, err, errn);
}
int gpu_projection_setup_nvfp4(Gpu *g, const GpuNvfp4Matrix *w, char *err, int errn) {
    if (!w) return op_error(err, errn, GPU_PROBE_ARGUMENT, "missing NVFP4 projection");
    return projection_setup(g, w->rows, w->cols, NULL, NULL, w, err, errn);
}

/* Record into the caller's command buffer so subsequent graph operations
   can reuse this operation without a mandatory host round trip. */
static void nvfp4_gemv(Gpu *g, Addr data, Addr scales, Addr lut, Addr x, Addr y, int rows, int cols) {
    struct { Addr data, scales, lut, x, y; uint32_t rows, blocks; } pc =
        {data, scales, lut, x, y, (uint32_t)rows, (uint32_t)cols / 16};
    _Static_assert(sizeof pc == 48, "NVFP4 push constant layout");
    dispatch(g, PL_NVFP4, &pc, sizeof pc, ((uint32_t)rows + 3) / 4, 1);
}

int gpu_projection_run(Gpu *g, const float *x, float *logits, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->op_private || !g->nl_rows || g->op_failed || !x || !logits) {
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "native output projection is unavailable or has invalid arguments");
    }
    const VkDeviceSize x_bytes = (VkDeviceSize)g->nl_cols * sizeof(float);
    const VkDeviceSize out_bytes = (VkDeviceSize)g->nl_rows * sizeof(float);
    const VkDeviceSize out_offset = ALIGN(x_bytes);
    memcpy(g->op_io.map, x, (size_t)x_bytes);
    VkResult vr = probe_begin(g);
    if (vr != VK_SUCCESS) return op_submit_error(g, "native output projection command buffer", vr, err, errn);
    VkBufferCopy input = {0, 0, x_bytes};
    record_io_copy(g, 1, g->op_io.buf, g->op_work_buf.buf, 1, &input);
    vkCmdFillBuffer(g->cmd, g->op_work_buf.buf, out_offset, out_bytes, UINT32_C(0x7fc00000));
    barrier(g);
    if (g->nv_scales) {
        Addr data = g->op_weights.addr;
        nvfp4_gemv(g, data, data + g->nv_scales, data + g->nv_lut, g->op_work_buf.addr,
                   g->op_work_buf.addr + out_offset, g->nl_rows, g->nl_cols);
    } else {
        GMat weights = {g->op_weights.addr, 0, 0, WT_F32, g->nl_cols, g->nl_rows};
        mm(g, &weights, g->op_work_buf.addr, g->nl_cols, g->op_work_buf.addr + out_offset, g->nl_rows, 1, 0, 0, 1);
    }
    VkBufferCopy output = {out_offset, out_offset, out_bytes};
    record_io_copy(g, 0, g->op_work_buf.buf, g->op_io.buf, 1, &output);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vr = op_finish(g);
    if (vr != VK_SUCCESS) return op_submit_error(g, "native output projection dispatch", vr, err, errn);
    const float *got = (const float *)(g->op_io.map + out_offset);
    for (int i = 0; i < g->nl_rows; i++) if (!isfinite(got[i])) {
        g->op_failed = 1;
        return op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "native output projection returned non-finite logits");
    }
    memcpy(logits, got, (size_t)out_bytes);
    ++g->evidence.projections;
    return GPU_PROBE_OK;
}

int gpu_nl_head_run(Gpu *g, const float *x, float *logits, char *err, int errn) {
    return gpu_projection_run(g, x, logits, err, errn);
}

/* ============================================================================
 * Full 52-layer Vulkan Nemotron-3.5-Lightning-30B-A3B-NVFP4 Engine (M3.1)
 * ============================================================================ */
#define NL_ALIGN(x) (((VkDeviceSize)(x) + 255ull) & ~255ull)
enum {
    NLF_VOCAB = 131072, NLF_HIDDEN = 2688, NLF_LAYERS = 52, NLF_MAMBAS = 23,
    NLF_MOES = 23, NLF_ATTNS = 6, NLF_EXPERTS = 128, NLF_TOPK = 6,
    NLF_PROJECTED = 10304, NLF_INNER = 4096, NLF_CHANNELS = 6144,
    NLF_HISTORY = 18432, NLF_SSM = 524288, NLF_EXPAND = 1856, NLF_SHARED = 3712,
    NLF_QWIDTH = 4096, NLF_KVWIDTH = 256, NLF_KV_TOK_BYTES = 512,
    NLF_MIN_BATCH = 64, NLF_MAX_BATCH = 512, NLF_PROMO_CAP = 4, NLF_SPEC_MAX = 3, NLF_VERIFY_MAX = 4,
    NLF_TREE_MAX = 8, NLF_SS_RANK = 512,
    NLF_OP_RMSNORM = 0, NLF_OP_FAKE_FP8 = 1, NLF_OP_QUANT_KV = 2,
    NLF_OP_MAMBA_CONV = 3, NLF_OP_MAMBA_SSM = 4, NLF_OP_GROUP_NORM = 5,
    NLF_OP_ATTN = 6, NLF_OP_MOE_SELECT = 7, NLF_OP_ADD_INPLACE = 8,
    NLF_OP_ARGMAX = 9, NLF_OP_ARGMAX_MERGE = 10, NLF_OP_ATTN_MASK = 11,
    NLF_OP_MOE_SHARED_SELECT = 12, NLF_OP_TOPK_LSE_PART = 13, NLF_OP_TOPK_LSE_MERGE = 14,
    NLF_OP_CVEC = 15
};
enum {
    NLF_EX_UP_V = NLF_EXPAND * NLF_HIDDEN / 2,    /* 2,494,464 */
    NLF_EX_UP_S = NLF_EXPAND * NLF_HIDDEN / 16,   /* 311,808 */
    NLF_EX_LUT  = 256 * 4,                         /* 1,024 */
    NLF_EX_DN_V = NLF_HIDDEN * NLF_EXPAND / 2,    /* 2,494,464 */
    NLF_EX_DN_S = NLF_HIDDEN * NLF_EXPAND / 16,   /* 311,808 */
    NLF_EX_OFF_UP_S = NLF_EX_UP_V,
    NLF_EX_OFF_UP_L = NLF_EX_OFF_UP_S + NLF_EX_UP_S,
    NLF_EX_OFF_DN_V = NLF_EX_OFF_UP_L + NLF_EX_LUT,
    NLF_EX_OFF_DN_S = NLF_EX_OFF_DN_V + NLF_EX_DN_V,
    NLF_EX_OFF_DN_L = NLF_EX_OFF_DN_S + NLF_EX_DN_S,
    NLF_EX_SLOT_BYTES = NLF_EX_OFF_DN_L + NLF_EX_LUT /* 5,614,592 */
};

typedef struct GpuNLFull {
    char schedule[NLF_LAYERS + 1];
    int context, need_reset;
    Buf wbuf, head_buf, state_buf, snap_buf, kv_buf, ws_buf, io_buf, ec_buf, promo_stage, lora_buf;
    VkDeviceSize st_hist_sz, st_layer_sz, state_bytes, kv_layer_sz;
    int spec_cap, verify_T, ss_ready, tree_verify_active;
    uint8_t ss_skip[NLF_LAYERS];
    Addr ss_mamba[NLF_MAMBAS][4], ss_attn[NLF_ATTNS][8];
    uint64_t ss_lora_matrix_bytes;
    Addr e4, gamma[NLF_LAYERS], final_gamma;
    Addr cvec[NLF_LAYERS];
    int cvec_k[NLF_LAYERS], cvec_mode;
    float cvec_scale;
    struct {
        Addr in_w, in_lut, out_w, out_lut, taps, bias, params, gamma;
        float in_scale, out_scale;
        Addr hist, ssm;
    } mamba[NLF_MAMBAS];
    struct {
        Addr q, k, v, o, kv_luts, kv;
        float k_scale, v_scale;
    } attn[NLF_ATTNS];
    struct {
        Addr gate, corr;
        Addr sh_up_v, sh_up_s, sh_up_l, sh_dn_v, sh_dn_s, sh_dn_l;
    } moe[NLF_MOES];
    Addr head_v, head_s, head_l;

    /* Workspace device addresses & byte offsets */
    Addr ws_res, ws_x, ws_y, ws_cold, ws_proj, ws_conv, ws_inner;
    Addr ws_q, ws_k, ws_v, ws_att, ws_gate, ws_up, ws_ids, ws_w, ws_meta, ws_logits;
    Addr ws_pick_part, ws_pick_ids, ws_lora_low, ws_topk_part, ws_topk_out, ws_slot_tab;
    VkDeviceSize off_res, off_x, off_y, off_cold, off_up, off_ids, off_w, off_meta, off_logits;
    VkDeviceSize off_pick_part, off_pick_ids, off_topk_out, off_slot_tab;
    VkDeviceSize io_off_embed, io_off_x, io_off_ids, io_off_w, io_off_meta, io_off_cold, io_off_logits;
    VkDeviceSize io_off_pick_ids, io_off_draft_hid, io_off_topk_out, io_off_slot_tab;
    int max_batch;
    VkDeviceSize cap_up_floats;
    int promo_cap;

    /* Ping-pong command buffer / fence for pipelining CPU cold experts with GPU execution */
    VkCommandBuffer aux_cmd;
    VkFence aux_fence;
    int prev_in_flight, async_cmd_on, ec_pol, coop_on;
    /* M7.3a: in-flight promotions stay unpublished (slot_of = -2) until the copy fence signals. */
    VkSemaphore xfer_sem[2];
    int promo_pend_n, xfer_i, xfer_used, xfer_ring, promo_fence_i;
    int promo_pend_l[NLF_PROMO_CAP], promo_pend_e[NLF_PROMO_CAP], promo_pend_s[NLF_PROMO_CAP];

    /* Host pointers for routed experts + Zipf hot-expert cache */
    GpuNLNvfp4Mat ex_up[NLF_MOES][NLF_EXPERTS], ex_dn[NLF_MOES][NLF_EXPERTS];
    int n_slots, used_slots;
    int slot_of[NLF_MOES][NLF_EXPERTS];
    uint32_t freq[NLF_MOES][NLF_EXPERTS];
    int *owner_l, *owner_e;
    uint64_t *last_use;
    uint64_t step_clock, last_decay_clk;
    uint64_t ec_hash;
    int ec_restored, ec_active;
    uint64_t layer_matrix_bytes, head_matrix_bytes;
} GpuNLFull;

static void ecache_save_nl(const Gpu *g, const GpuNLFull *nl);
static int gpu_xfer_q_wanted(void);
static int nl_xfer_ready(const Gpu *g);
static void nl_xfer_publish(Gpu *g, int must_wait);
static void nl_xfer_retire(Gpu *g);

static void nl_drain_async(Gpu *g) {
    if (!g || !g->nl || !g->nl->prev_in_flight) return;
    GpuNLFull *nl = g->nl;
    VkResult ar = VK_SUCCESS;
    if (nl->aux_fence) {
        ar = vkGetFenceStatus ? vkGetFenceStatus(g->dev, nl->aux_fence) : VK_NOT_READY;
        if (ar == VK_NOT_READY) ar = wait_one(g, nl->aux_fence);
    }
    nl->prev_in_flight = 0;
    if (ar == VK_SUCCESS && !g->op_in_flight) g->compute_pending = 0;
}

static void nl_full_free(Gpu *g) {
    if (!g || !g->nl) return;
    GpuNLFull *nl = g->nl;
    nl_drain_async(g);
    nl_xfer_retire(g);
    ecache_save_nl(g, nl);
    for (int i = 0; i < 2; ++i) {
        if (nl->xfer_sem[i]) {
            vkDestroySemaphore(g->dev, nl->xfer_sem[i], NULL);
            nl->xfer_sem[i] = VK_NULL_HANDLE;
        }
    }
    if (nl->aux_fence) {
        vkDestroyFence(g->dev, nl->aux_fence, NULL);
        nl->aux_fence = VK_NULL_HANDLE;
    }
    nl->aux_cmd = VK_NULL_HANDLE;
    buf_free(g, &nl->lora_buf);
    buf_free(g, &nl->promo_stage);
    buf_free(g, &nl->ec_buf);
    buf_free(g, &nl->io_buf);
    buf_free(g, &nl->ws_buf);
    buf_free(g, &nl->kv_buf);
    buf_free(g, &nl->snap_buf);
    buf_free(g, &nl->state_buf);
    buf_free(g, &nl->head_buf);
    buf_free(g, &nl->wbuf);
    free(nl->owner_l);
    free(nl->owner_e);
    free(nl->last_use);
    free(nl);
    g->nl = NULL;
}

static uint32_t nl_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void nl_dispatch_gemm_ex(Gpu *g, Addr values, Addr scales, Addr lut, Addr x, Addr y, Addr meta,
                                int rows, int cols, uint32_t mode, uint32_t flags,
                                float alpha, float beta, uint32_t batch, uint32_t pad0) {
    struct {
        Addr values, scales, lut, x, y, meta;
        uint32_t rows, cols, mode, flags;
        float alpha, beta;
        uint32_t batch, pad0;
    } pc = { values, scales, lut, x, y, meta, (uint32_t)rows, (uint32_t)cols, mode, flags, alpha, beta, batch, pad0 };
    _Static_assert(sizeof pc == 80, "nl_gemv push constant size");
    if (g->nl && g->nl->coop_on && mode <= 2u && (cols & 31) == 0 &&
        (int)batch >= (g->coop_min > 1 ? g->coop_min : 16)) {
        dispatch(g, PL_NL_COOP, &pc, sizeof pc, ((uint32_t)rows + 63u) / 64u, (batch + 63u) / 64u);
        return;
    }
    dispatch(g, PL_NL_GEMV, &pc, sizeof pc, ((uint32_t)rows + 3u) / 4u, (batch + 7u) / 8u);
}

static void nl_dispatch_gemm(Gpu *g, Addr values, Addr scales, Addr lut, Addr x, Addr y, Addr meta,
                             int rows, int cols, uint32_t mode, uint32_t flags,
                             float alpha, float beta, uint32_t batch) {
    nl_dispatch_gemm_ex(g, values, scales, lut, x, y, meta, rows, cols, mode, flags, alpha, beta, batch, 0u);
}

static void nl_dispatch_gemv(Gpu *g, Addr values, Addr scales, Addr lut, Addr x, Addr y,
                             int rows, int cols, uint32_t mode, uint32_t flags,
                             float alpha, float beta) {
    nl_dispatch_gemm(g, values, scales, lut, x, y, 0, rows, cols, mode, flags, alpha, beta, 1u);
}

static void nl_dispatch_op2d(Gpu *g, Addr a, Addr b, Addr c, Addr d, Addr e,
                             uint32_t n, uint32_t aux0, uint32_t aux1, uint32_t op,
                             uint32_t gx, uint32_t gy) {
    struct {
        Addr a, b, c, d, e;
        uint32_t n, aux0, aux1, op;
    } pc = { a, b, c, d, e, n, aux0, aux1, op };
    _Static_assert(sizeof pc == 56, "nl_ops push constant size");
    dispatch(g, PL_NL_OPS, &pc, sizeof pc, gx, gy);
}

static void nl_dispatch_op(Gpu *g, Addr a, Addr b, Addr c, Addr d, Addr e,
                           uint32_t n, uint32_t aux0, uint32_t aux1, uint32_t op, uint32_t gx) {
    nl_dispatch_op2d(g, a, b, c, d, e, n, aux0, aux1, op, gx, 1u);
}

static int nl_buf_coherent(const Gpu *g, const Buf *b) {
    return b && b->map &&
           (g->mp.memoryTypes[b->type_index].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
}

enum { NL_UPLOAD_MAX_REGIONS = 64 };
typedef struct {
    Gpu *g;
    Buf *dst;
    Buf *stage;
    VkBufferCopy reg[NL_UPLOAD_MAX_REGIONS];
    uint32_t count;
    VkDeviceSize used;
} NLUploadBatch;

static int nl_upload_flush(NLUploadBatch *b, char *err, int errn) {
    if (!b || !b->count) return GPU_PROBE_OK;
    Gpu *g = b->g;
    if (ctrlc_pressed()) {
        g->op_failed = 1;
        b->count = 0;
        b->used = 0;
        return op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan upload cancelled");
    }
    VkResult vr = probe_begin(g);
    if (vr == VK_SUCCESS) {
        if (g->traffic) g->upload_requested += b->used;
        record_buffer_copy(g, &g->evidence.staged_recorded, b->stage->buf, b->dst->buf, b->count, b->reg);
        vr = op_finish(g);
    }
    b->count = 0;
    b->used = 0;
    return vr == VK_SUCCESS ? GPU_PROBE_OK : op_submit_error(g, "Lightning Vulkan weight upload", vr, err, errn);
}

static int nl_upload_batch_add(NLUploadBatch *b, VkDeviceSize offset,
                               const void *src, size_t bytes, char *err, int errn) {
    Gpu *g = b->g;
    if (g->uma && nl_buf_coherent(g, b->dst)) {
        if (ctrlc_pressed()) {
            g->op_failed = 1;
            return op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan upload cancelled");
        }
        memcpy(b->dst->map + offset, src, bytes);
        if (g->traffic) g->upload_requested += bytes;
        return GPU_PROBE_OK;
    }
    if (!b->stage || !b->stage->map || !b->stage->size)
        return op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan staging buffer unavailable");
    const uint8_t *p = (const uint8_t *)src;
    while (bytes) {
        if (ctrlc_pressed()) {
            g->op_failed = 1;
            return op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan upload cancelled");
        }
        VkDeviceSize avail = b->stage->size > b->used ? b->stage->size - b->used : 0;
        if (b->count >= NL_UPLOAD_MAX_REGIONS || avail < 4) {
            int frc = nl_upload_flush(b, err, errn);
            if (frc != GPU_PROBE_OK) return frc;
            avail = b->stage->size;
        }
        size_t n = bytes < (size_t)avail ? bytes : (size_t)avail;
        size_t padded = (n + 3u) & ~(size_t)3;
        if ((VkDeviceSize)padded > avail) {
            int frc = nl_upload_flush(b, err, errn);
            if (frc != GPU_PROBE_OK) return frc;
            avail = b->stage->size;
            n = bytes < (size_t)avail ? bytes : (size_t)avail;
            padded = (n + 3u) & ~(size_t)3;
        }
        memcpy(b->stage->map + b->used, p, n);
        if (padded > n) memset(b->stage->map + b->used + n, 0, padded - n);
        b->reg[b->count++] = (VkBufferCopy){ b->used, offset, padded };
        b->used += padded;
        offset += n;
        p += n;
        bytes -= n;
        if (bytes > 0) {
            int frc = nl_upload_flush(b, err, errn);
            if (frc != GPU_PROBE_OK) return frc;
        }
    }
    return GPU_PROBE_OK;
}

static int nl_begin_cmd(Gpu *g, char *err, int errn) {
    VkResult vr = probe_begin(g);
    return vr == VK_SUCCESS ? GPU_PROBE_OK : op_submit_error(g, "Lightning command buffer begin", vr, err, errn);
}

static int nl_submit_async(Gpu *g, char *err, int errn) {
    VkResult vr = vkEndCommandBuffer(g->cmd);
    if (vr == VK_SUCCESS) vr = vkResetFences(g->dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g->cmd;
    VkSemaphore wsems[2];
    VkPipelineStageFlags wst[2];
    int nws = 0;
    if (g->tsem_wait) { wsems[nws] = g->tsem; wst[nws++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; g->tsem_wait = 0; }
    if (g->xsem_wait) { wsems[nws] = g->xsem_wait; wst[nws++] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; g->xsem_wait = VK_NULL_HANDLE; }
    if (nws) { si.waitSemaphoreCount = (uint32_t)nws; si.pWaitSemaphores = wsems; si.pWaitDstStageMask = wst; }
    if (vr == VK_SUCCESS) vr = submit_one(g, g->queue, &si, g->fence);
    return vr == VK_SUCCESS ? GPU_PROBE_OK : op_submit_error(g, "Lightning async submit", vr, err, errn);
}

static int nl_wait_async(Gpu *g, char *err, int errn) {
    VkResult vr = wait_one(g, g->fence);
    return vr == VK_SUCCESS ? GPU_PROBE_OK : op_submit_error(g, "Lightning async wait", vr, err, errn);
}

static int nl_finish_cmd(Gpu *g, char *err, int errn) {
    VkResult vr = op_finish(g);
    if (vr != VK_SUCCESS) {
        nl_drain_async(g);
        return op_submit_error(g, "Lightning command finish", vr, err, errn);
    }
    if (g->nl && g->nl->prev_in_flight) {
        GpuNLFull *nl = g->nl;
        VkResult ar = (vkGetFenceStatus && nl->aux_fence) ? vkGetFenceStatus(g->dev, nl->aux_fence) : VK_NOT_READY;
        if (ar == VK_NOT_READY && nl->aux_fence) ar = wait_one(g, nl->aux_fence);
        nl->prev_in_flight = 0;
        if (ar != VK_SUCCESS)
            return op_submit_error(g, "Lightning async fence finish", ar, err, errn);
    }
    return GPU_PROBE_OK;
}

static void nl_pack_expert_to(uint8_t *dst, const GpuNLFull *nl, int moe_idx, int ex_id) {
    const GpuNLNvfp4Mat *u = &nl->ex_up[moe_idx][ex_id];
    const GpuNLNvfp4Mat *d = &nl->ex_dn[moe_idx][ex_id];
    memcpy(dst, u->data, NLF_EX_UP_V);
    memcpy(dst + NLF_EX_OFF_UP_S, u->blocks, NLF_EX_UP_S);
    memcpy(dst + NLF_EX_OFF_UP_L, u->lut, NLF_EX_LUT);
    memcpy(dst + NLF_EX_OFF_DN_V, d->data, NLF_EX_DN_V);
    memcpy(dst + NLF_EX_OFF_DN_S, d->blocks, NLF_EX_DN_S);
    memcpy(dst + NLF_EX_OFF_DN_L, d->lut, NLF_EX_LUT);
}

typedef struct {
    uint8_t *dst;
    const GpuNLNvfp4Mat *u, *d;
} NLPackSliceJob;

static void nl_pack_slice_task(void *ctx, int task, int thread) {
    const NLPackSliceJob *j = (const NLPackSliceJob *)ctx;
    (void)thread;
    _Static_assert(NLF_EX_UP_V == NLF_EX_DN_V && (NLF_EX_UP_V % 4) == 0, "NVFP4 value slice alignment");
    _Static_assert(NLF_EX_UP_S == NLF_EX_DN_S && (NLF_EX_UP_S % 4) == 0, "NVFP4 scale slice alignment");
    const size_t vq = NLF_EX_UP_V / 4;
    const size_t sq = NLF_EX_UP_S / 4;
    if (task < 4) {
        size_t q = (size_t)task;
        memcpy(j->dst + q * vq, j->u->data + q * vq, vq);
        memcpy(j->dst + NLF_EX_OFF_UP_S + q * sq, j->u->blocks + q * sq, sq);
        if (task == 0) memcpy(j->dst + NLF_EX_OFF_UP_L, j->u->lut, NLF_EX_LUT);
    } else {
        size_t q = (size_t)(task - 4);
        memcpy(j->dst + NLF_EX_OFF_DN_V + q * vq, j->d->data + q * vq, vq);
        memcpy(j->dst + NLF_EX_OFF_DN_S + q * sq, j->d->blocks + q * sq, sq);
        if (task == 4) memcpy(j->dst + NLF_EX_OFF_DN_L, j->d->lut, NLF_EX_LUT);
    }
}

static void nl_pack_expert_parallel(uint8_t *dst, const GpuNLFull *nl, int moe_idx, int ex_id) {
    NLPackSliceJob job = { dst, &nl->ex_up[moe_idx][ex_id], &nl->ex_dn[moe_idx][ex_id] };
    pool_run(nl_pack_slice_task, &job, 8);
}

static void nl_maybe_decay_freq(GpuNLFull *nl) {
    if (!nl->ec_pol || nl->step_clock < nl->last_decay_clk + 512u) return;
    nl->last_decay_clk = nl->step_clock;
    for (int l = 0; l < NLF_MOES; ++l) {
        for (int e = 0; e < NLF_EXPERTS; ++e) {
            uint32_t f = nl->freq[l][e] >> 1;
            if (f == 0u && nl->slot_of[l][e] >= 0) f = 1u;
            nl->freq[l][e] = f;
        }
    }
}

static uint64_t ecache_hash_nl(const GpuNLModelDesc *desc) {
    uint64_t h = UINT64_C(14695981039346656037);
    h = ec_fnv1a_u64(h, (uint64_t)NLF_LAYERS);
    h = ec_fnv1a_u64(h, (uint64_t)NLF_MOES);
    h = ec_fnv1a_u64(h, (uint64_t)NLF_EXPERTS);
    h = ec_fnv1a_u64(h, (uint64_t)NLF_HIDDEN);
    h = ec_fnv1a_u64(h, (uint64_t)NLF_EXPAND);
    if (desc->schedule) h = ec_fnv1a_bytes(h, desc->schedule, NLF_LAYERS);
    if (desc->e4) h = ec_fnv1a_bytes(h, desc->e4, 64);
    if (desc->final_gamma) h = ec_fnv1a_bytes(h, desc->final_gamma, 64);
    for (int i = 0; i < NLF_MOES; i++) {
        if (desc->moe[i].gate) h = ec_fnv1a_bytes(h, desc->moe[i].gate, 64);
        if (desc->moe[i].up[0].data) h = ec_fnv1a_bytes(h, desc->moe[i].up[0].data, 64);
        if (desc->moe[i].down[NLF_EXPERTS - 1].data)
            h = ec_fnv1a_bytes(h, desc->moe[i].down[NLF_EXPERTS - 1].data, 64);
    }
    return h;
}

typedef struct {
    uint8_t *dst;
    const GpuNLFull *nl;
    const int *l_ids;
    const int *e_ids;
    const int *slots;
} NLPackJob;

static void nl_pack_task(void *ctx, int j, int thread) {
    NLPackJob *job = (NLPackJob *)ctx;
    (void)thread;
    size_t sl = job->slots ? (size_t)job->slots[j] : (size_t)j;
    nl_pack_expert_to(job->dst + sl * NLF_EX_SLOT_BYTES, job->nl, job->l_ids[j], job->e_ids[j]);
}

static int ecache_load_nl(Gpu *g, GpuNLFull *nl, const GpuNLModelDesc *desc,
                          Buf *stage, char *err, int errn) {
    int direct_uma = g && nl && g->uma && nl_buf_coherent(g, &nl->ec_buf);
    if (!g || !nl || !desc || (!direct_uma && (!stage || !stage->map)) || !ecache_enabled() || nl->n_slots < 32)
        return GPU_PROBE_OK;
    nl->ec_hash = ecache_hash_nl(desc);
    nl->ec_active = 1;
    nl->ec_restored = 0;

    EcEntry *entries = NULL;
    int cnt = 0;
    if (ecache_read_entries("nl", nl->ec_hash, NLF_MOES, NLF_EXPERTS, &entries, &cnt) != 0 || cnt <= 0)
        return GPU_PROBE_OK;

    uint32_t max_heat = 1u;
    for (int i = 0; i < cnt; i++)
        if (entries[i].heat > max_heat) max_heat = entries[i].heat;

    uint8_t seen[NLF_MOES][NLF_EXPERTS];
    memset(seen, 0, sizeof seen);
    int *fill_l = (int *)malloc(sizeof(int) * (size_t)nl->n_slots);
    int *fill_e = (int *)malloc(sizeof(int) * (size_t)nl->n_slots);
    if (!fill_l || !fill_e) {
        free(fill_l); free(fill_e); free(entries);
        return GPU_PROBE_OK;
    }

    int n_fill = 0;
    for (int i = 0; i < cnt; i++) {
        if (entries[i].layer >= (uint32_t)NLF_MOES || entries[i].expert >= (uint32_t)NLF_EXPERTS || !entries[i].heat)
            continue;
        int l = (int)entries[i].layer, e = (int)entries[i].expert;
        if (seen[l][e]) continue;
        seen[l][e] = 1;
        if (n_fill < nl->n_slots) {
            nl->freq[l][e] = nl->ec_pol
                ? (1u + (uint32_t)((uint64_t)entries[i].heat * 7u / max_heat))
                : (1u + (uint32_t)((uint64_t)entries[i].heat * 15u / max_heat));
            fill_l[n_fill] = l;
            fill_e[n_fill] = e;
            n_fill++;
        } else if (!nl->ec_pol) {
            nl->freq[l][e] = 1u + (uint32_t)((uint64_t)entries[i].heat * 15u / max_heat);
        }
    }

    int rc = GPU_PROBE_OK;
    if (direct_uma) {
        for (int j0 = 0; j0 < n_fill && rc == GPU_PROBE_OK; j0 += 64) {
            if (ctrlc_pressed()) {
                g->op_failed = 1;
                rc = op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan upload cancelled");
                break;
            }
            int k = n_fill - j0 < 64 ? n_fill - j0 : 64;
            NLPackJob job = { nl->ec_buf.map + (size_t)j0 * NLF_EX_SLOT_BYTES, nl, fill_l + j0, fill_e + j0, NULL };
            if (k > 1) pool_run(nl_pack_task, &job, k);
            else nl_pack_task(&job, 0, 0);
            if (g->traffic) g->upload_requested += (VkDeviceSize)k * (VkDeviceSize)NLF_EX_SLOT_BYTES;
        }
    } else {
        int bcap = (int)(stage->size / (VkDeviceSize)NLF_EX_SLOT_BYTES);
        if (bcap < 1) bcap = 1;
        for (int j0 = 0; j0 < n_fill && rc == GPU_PROBE_OK; j0 += bcap) {
            if (ctrlc_pressed()) {
                g->op_failed = 1;
                rc = op_error(err, errn, GPU_PROBE_SETUP, "Lightning Vulkan upload cancelled");
                break;
            }
            int k = n_fill - j0 < bcap ? n_fill - j0 : bcap;
            NLPackJob job = { stage->map, nl, fill_l + j0, fill_e + j0, NULL };
            if (k > 1) pool_run(nl_pack_task, &job, k);
            else nl_pack_task(&job, 0, 0);
            VkDeviceSize bytes = (VkDeviceSize)k * (VkDeviceSize)NLF_EX_SLOT_BYTES;
            VkResult vr = probe_begin(g);
            if (vr == VK_SUCCESS) {
                if (g->traffic) g->upload_requested += bytes;
                VkBufferCopy cp = { 0, (VkDeviceSize)j0 * (VkDeviceSize)NLF_EX_SLOT_BYTES, bytes };
                record_buffer_copy(g, &g->evidence.staged_recorded, stage->buf, nl->ec_buf.buf, 1, &cp);
                vr = op_finish(g);
            }
            if (vr != VK_SUCCESS)
                rc = op_submit_error(g, "Lightning Vulkan warm cache upload", vr, err, errn);
        }
    }

    if (rc == GPU_PROBE_OK && n_fill > 0) {
        for (int s = 0; s < n_fill; s++) {
            nl->owner_l[s] = fill_l[s];
            nl->owner_e[s] = fill_e[s];
            nl->last_use[s] = nl->ec_pol ? 1u : 0u;
            nl->slot_of[fill_l[s]][fill_e[s]] = s;
        }
        nl->used_slots = n_fill;
        nl->ec_restored = n_fill;
    }
    free(fill_l); free(fill_e); free(entries);
    return rc;
}

static void ecache_save_nl(const Gpu *g, const GpuNLFull *nl) {
    if (!g || !nl || !nl->ec_active || !ecache_enabled() ||
        g->op_failed || g->evidence.device_lost || nl->step_clock == 0)
        return;
    EcEntry arr[NLF_MOES * NLF_EXPERTS];
    int n = 0;
    for (int l = 0; l < NLF_MOES; l++) {
        for (int e = 0; e < NLF_EXPERTS; e++) {
            uint32_t h = nl->freq[l][e];
            if (!h && nl->slot_of[l][e] >= 0) h = 1u;
            if (!h) continue;
            arr[n++] = (EcEntry){ (uint16_t)l, (uint16_t)e, h };
        }
    }
    if (n > 1) qsort(arr, (size_t)n, sizeof(EcEntry), cmp_ec_entry_desc);
    if (n > 0)
        ecache_write_entries("nl", nl->ec_hash, NLF_MOES, NLF_EXPERTS, arr,
                             n < ECACHE_MAX_ENTRIES ? n : ECACHE_MAX_ENTRIES);
}

typedef struct {
    VkDeviceSize off_res, off_x, off_y, off_cold;
    VkDeviceSize off_proj, off_conv, off_inner;
    VkDeviceSize off_q, off_k, off_v, off_att;
    VkDeviceSize off_gate, off_up;
    VkDeviceSize off_ids, off_w, off_meta, off_logits;
    VkDeviceSize off_pick_part, off_pick_ids, off_lora_low, off_topk_part, off_topk_out, off_slot_tab;
    VkDeviceSize cap_up_floats, ws_bytes;
    VkDeviceSize io_off_embed, io_off_x, io_off_ids, io_off_w, io_off_meta, io_off_cold, io_off_logits;
    VkDeviceSize io_off_pick_ids, io_off_draft_hid, io_off_topk_out, io_off_slot_tab;
    VkDeviceSize io_bytes;
} NLWsIoLayout;

static void nl_compute_ws_io_layout(int B, NLWsIoLayout *lo) {
    VkDeviceSize wso = 0;
    lo->off_res  = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_HIDDEN * 4);
    lo->off_x    = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_HIDDEN * 4);
    lo->off_y    = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_HIDDEN * 4);
    /* Keep off_cold disjoint from per-layer scratch so async cmd_B H2D copies never hazard cmd_A ws_up reads. */
    lo->off_cold = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_HIDDEN * 4);

    /* Mutually exclusive per-layer scratch union: Mamba ('M'), Attention ('A'), and MoE ('E'). */
    VkDeviceSize off_scratch = wso;
    lo->off_proj  = off_scratch;
    lo->off_conv  = lo->off_proj + NL_ALIGN((VkDeviceSize)B * NLF_PROJECTED * 4);
    lo->off_inner = lo->off_conv + NL_ALIGN((VkDeviceSize)B * NLF_CHANNELS * 4);
    VkDeviceSize scratch_end = lo->off_inner + NL_ALIGN((VkDeviceSize)B * NLF_INNER * 4);

    lo->off_q   = off_scratch;
    lo->off_k   = lo->off_q + NL_ALIGN((VkDeviceSize)B * NLF_QWIDTH * 4);
    lo->off_v   = lo->off_k + NL_ALIGN((VkDeviceSize)B * NLF_KVWIDTH * 4);
    lo->off_att = lo->off_v + NL_ALIGN((VkDeviceSize)B * NLF_KVWIDTH * 4);

    lo->off_gate = off_scratch;
    lo->off_up   = off_scratch;
    lo->cap_up_floats = (scratch_end - off_scratch) / 4;
    wso = scratch_end;

    lo->off_ids       = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 4);
    lo->off_w         = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 4);
    lo->off_meta      = wso; wso += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 8);
    lo->off_logits    = wso; wso += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * NLF_VOCAB * 4);
    lo->off_pick_part = wso; wso += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 64 * 12);
    lo->off_pick_ids  = wso; wso += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 4);
    lo->off_lora_low  = wso; wso += NL_ALIGN((VkDeviceSize)3 * NLF_TREE_MAX * NLF_SS_RANK * 4);
    lo->off_topk_part = wso; wso += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 64 * 43 * 4);
    lo->off_topk_out  = wso; wso += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 40 * 4);
    lo->off_slot_tab  = wso; wso += NL_ALIGN((VkDeviceSize)NLF_MOES * NLF_EXPERTS * 4);
    lo->ws_bytes = wso;

    /* Host-visible IO buffer: embed (layer 0 entry) aliases x (MoE layers); cold (MoE) aliases logits (post-layer 51). */
    VkDeviceSize ioo = 0;
    VkDeviceSize hid_sz = NL_ALIGN((VkDeviceSize)B * NLF_HIDDEN * 4);
    VkDeviceSize logits_sz = NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * NLF_VOCAB * 4);
    lo->io_off_embed     = ioo;
    lo->io_off_x         = ioo; ioo += hid_sz;
    lo->io_off_cold      = ioo;
    lo->io_off_logits    = ioo; ioo += (hid_sz > logits_sz ? hid_sz : logits_sz);
    lo->io_off_ids       = ioo; ioo += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 4);
    lo->io_off_w         = ioo; ioo += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 4);
    lo->io_off_meta      = ioo; ioo += NL_ALIGN((VkDeviceSize)B * NLF_TOPK * 8);
    lo->io_off_pick_ids  = ioo; ioo += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 4);
    lo->io_off_draft_hid = ioo; ioo += NL_ALIGN((VkDeviceSize)(NLF_TREE_MAX - 1) * NLF_HIDDEN * 4);
    lo->io_off_topk_out  = ioo; ioo += NL_ALIGN((VkDeviceSize)NLF_TREE_MAX * 40 * 4);
    lo->io_off_slot_tab  = ioo; ioo += NL_ALIGN((VkDeviceSize)NLF_MOES * NLF_EXPERTS * 4);
    lo->io_bytes = ioo;
}

int gpu_nl_full_setup(Gpu *g, const GpuNLModelDesc *desc, int context, int want_cache_mib,
                      int *out_cache_slots, char *err, int errn) {
    if (out_cache_slots) *out_cache_slots = 0;
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->op_private || g->op_context || g->nl || g->op_failed || !desc || !desc->schedule ||
        context < 1 || context > 1048576)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan setup arguments");
    if (!g->pipe[PL_NVFP4] || !g->pipe[PL_NL_GEMV] || !g->pipe[PL_NL_OPS])
        return op_error(err, errn, GPU_PROBE_UNSUPPORTED, "Lightning Vulkan compute pipelines unavailable");
    const VkPhysicalDeviceLimits *lim = &g->props.limits;
    if (lim->maxComputeWorkGroupSize[0] < 128 || lim->maxComputeWorkGroupInvocations < 128 ||
        lim->maxComputeSharedMemorySize < 12288u)
        return op_error(err, errn, GPU_PROBE_UNSUPPORTED, "GPU limits insufficient for full Lightning engine");

    GpuNLFull *nl = (GpuNLFull *)calloc(1, sizeof *nl);
    if (!nl) return op_error(err, errn, GPU_PROBE_ALLOCATION, "out of memory allocating Lightning GPU state");
    memcpy(nl->schedule, desc->schedule, NLF_LAYERS);
    nl->schedule[NLF_LAYERS] = 0;
    nl->context = context;
    nl->need_reset = 1;
    {
        const char *ecp = env_get("NL_EC_POL");
        nl->ec_pol = (!ecp || strcmp(ecp, "0") != 0) ? 1 : 0;
        const char *acp = env_get("NL_ASYNC_CMD");
        nl->async_cmd_on = (!acp || strcmp(acp, "0") != 0) ? 1 : 0;
        const char *ncp = env_get("NL_COOP");
        nl->coop_on = (g->pipe[PL_NL_COOP] && g->has_coop && (!ncp || strcmp(ncp, "0") != 0)) ? 1 : 0;
        VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = g->pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (nl->async_cmd_on &&
            (vkAllocateCommandBuffers(g->dev, &cai, &nl->aux_cmd) != VK_SUCCESS ||
             vkCreateFence(g->dev, &fci, NULL, &nl->aux_fence) != VK_SUCCESS)) {
            if (nl->aux_fence) { vkDestroyFence(g->dev, nl->aux_fence, NULL); nl->aux_fence = VK_NULL_HANDLE; }
            nl->aux_cmd = VK_NULL_HANDLE;
            nl->async_cmd_on = 0;
        }
    }
    for (int l = 0; l < NLF_MOES; ++l)
        for (int e = 0; e < NLF_EXPERTS; ++e) nl->slot_of[l][e] = -1;
    g->nl = nl;

    /* 1. Compute exact aligned byte layout of static resident weights buffer */
    VkDeviceSize woff = 0;
    VkDeviceSize off_e4 = woff; woff += NL_ALIGN(256 * 4);
    VkDeviceSize off_gamma[NLF_LAYERS];
    for (int i = 0; i < NLF_LAYERS; ++i) { off_gamma[i] = woff; woff += NL_ALIGN(NLF_HIDDEN * 4); }
    VkDeviceSize off_fgamma = woff; woff += NL_ALIGN(NLF_HIDDEN * 4);
    VkDeviceSize off_cvec[NLF_LAYERS];
    nl->cvec_mode = desc->cvec_mode;
    nl->cvec_scale = desc->cvec_scale;
    for (int i = 0; i < NLF_LAYERS; ++i) {
        nl->cvec_k[i] = (desc->cvec[i] && desc->cvec_k[i] > 0) ? (desc->cvec_k[i] > 4 ? 4 : desc->cvec_k[i]) : 0;
        off_cvec[i] = woff;
        if (nl->cvec_k[i] > 0) woff += NL_ALIGN((VkDeviceSize)nl->cvec_k[i] * NLF_HIDDEN * 4);
    }

    VkDeviceSize m_off[NLF_MAMBAS][8];
    for (int i = 0; i < NLF_MAMBAS; ++i) {
        m_off[i][0] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_PROJECTED * NLF_HIDDEN);
        m_off[i][1] = woff; woff += NL_ALIGN(256 * 4);
        m_off[i][2] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_HIDDEN * NLF_INNER);
        m_off[i][3] = woff; woff += NL_ALIGN(256 * 4);
        m_off[i][4] = woff; woff += NL_ALIGN(NLF_CHANNELS * 4 * 4);
        m_off[i][5] = woff; woff += NL_ALIGN(NLF_CHANNELS * 4);
        m_off[i][6] = woff; woff += NL_ALIGN(192 * 4);
        m_off[i][7] = woff; woff += NL_ALIGN(NLF_INNER * 4);
    }
    VkDeviceSize a_off[NLF_ATTNS][5];
    for (int i = 0; i < NLF_ATTNS; ++i) {
        a_off[i][0] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_QWIDTH * NLF_HIDDEN * 2);
        a_off[i][1] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_KVWIDTH * NLF_HIDDEN * 2);
        a_off[i][2] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_KVWIDTH * NLF_HIDDEN * 2);
        a_off[i][3] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_HIDDEN * NLF_QWIDTH * 2);
        a_off[i][4] = woff; woff += NL_ALIGN(512 * 4);
    }
    VkDeviceSize e_off[NLF_MOES][8];
    const VkDeviceSize sh_up_v_sz = (VkDeviceSize)NLF_SHARED * NLF_HIDDEN / 2;
    const VkDeviceSize sh_up_s_sz = (VkDeviceSize)NLF_SHARED * NLF_HIDDEN / 16;
    const VkDeviceSize sh_dn_v_sz = (VkDeviceSize)NLF_HIDDEN * NLF_SHARED / 2;
    const VkDeviceSize sh_dn_s_sz = (VkDeviceSize)NLF_HIDDEN * NLF_SHARED / 16;
    for (int i = 0; i < NLF_MOES; ++i) {
        e_off[i][0] = woff; woff += NL_ALIGN((VkDeviceSize)NLF_EXPERTS * NLF_HIDDEN * 4);
        e_off[i][1] = woff; woff += NL_ALIGN(NLF_EXPERTS * 4);
        e_off[i][2] = woff; woff += NL_ALIGN(sh_up_v_sz);
        e_off[i][3] = woff; woff += NL_ALIGN(sh_up_s_sz);
        e_off[i][4] = woff; woff += NL_ALIGN(256 * 4);
        e_off[i][5] = woff; woff += NL_ALIGN(sh_dn_v_sz);
        e_off[i][6] = woff; woff += NL_ALIGN(sh_dn_s_sz);
        e_off[i][7] = woff; woff += NL_ALIGN(256 * 4);
    }

    const VkDeviceSize hd_v_sz = (VkDeviceSize)NLF_VOCAB * NLF_HIDDEN / 2;
    const VkDeviceSize hd_s_sz = (VkDeviceSize)NLF_VOCAB * NLF_HIDDEN / 16;
    const VkDeviceSize hd_off_s = NL_ALIGN(hd_v_sz);
    const VkDeviceSize hd_off_l = hd_off_s + NL_ALIGN(hd_s_sz);
    const VkDeviceSize head_bytes = hd_off_l + NL_ALIGN(256 * 4);

    const VkDeviceSize st_hist_sz = NL_ALIGN(NLF_HISTORY * 4);
    const VkDeviceSize st_ssm_sz  = NL_ALIGN(NLF_SSM * 4);
    const VkDeviceSize st_layer_sz = st_hist_sz + st_ssm_sz;
    const VkDeviceSize state_bytes = st_layer_sz * NLF_MAMBAS;

    const VkDeviceSize kv_layer_sz = NL_ALIGN((VkDeviceSize)context * NLF_KV_TOK_BYTES);
    const VkDeviceSize kv_bytes = kv_layer_sz * NLF_ATTNS;

    NLWsIoLayout lay_min;
    nl_compute_ws_io_layout(NLF_MIN_BATCH, &lay_min);
    nl->st_hist_sz = st_hist_sz;
    nl->st_layer_sz = st_layer_sz;
    nl->state_bytes = state_bytes;
    nl->kv_layer_sz = kv_layer_sz;

    /* 2. Check VRAM / shared UMA limits & size WDDM/UMA-safe hot-expert NVFP4 cache using baseline 64-tok layout */
    const VkDeviceSize static_bytes = woff + head_bytes + state_bytes + kv_bytes;
    const VkDeviceSize base_bytes_min = static_bytes + lay_min.ws_bytes + lay_min.io_bytes;
    uint64_t usable = gpu_usable_bytes(g);
    uint64_t cap_bytes = usable;
    uint64_t host_avail = g->uma ? sys_ram_avail() : 0;
    const uint64_t uma_reserve = 4096ull << 20;
    if (g->uma) {
        if (!host_avail || (uint64_t)base_bytes_min + uma_reserve > host_avail) {
            memory_audit(g, "lightning", cap_bytes, uma_reserve, 0,
                         host_avail ? "reserve" : "host_unknown");
            nl_full_free(g);
            return op_error(err, errn, GPU_PROBE_ALLOCATION,
                            host_avail ? "insufficient shared UMA host RAM for full 52-layer Lightning engine"
                                       : "shared UMA host RAM is unknown; refusing the full 52-layer Lightning engine");
        }
        if (host_avail > uma_reserve) {
            uint64_t uma_cap = (host_avail - uma_reserve) / 2;
            if (uma_cap < cap_bytes) cap_bytes = uma_cap;
        }
    } else if (g->vram > 0) {
        uint64_t wddm_cap = (uint64_t)(0.60 * (double)g->vram);
        if (wddm_cap < cap_bytes) cap_bytes = wddm_cap;
    }
    VkPhysicalDeviceMaintenance3Properties m3 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &m3 };
    vkGetPhysicalDeviceProperties2(g->phys, &props2);
    if (base_bytes_min + (32ull << 20) > usable || woff > m3.maxMemoryAllocationSize || head_bytes > m3.maxMemoryAllocationSize) {
        nl_full_free(g);
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "insufficient GPU VRAM for full 52-layer Lightning engine");
    }

    int slots = 0;
    uint64_t room_for_ec = 0;
    if (want_cache_mib > 0) {
        uint64_t req = (uint64_t)want_cache_mib << 20;
        uint64_t max_room = usable > base_bytes_min + (64ull << 20) ? (usable - base_bytes_min - (64ull << 20)) : 0;
        if (g->uma && host_avail > 0) {
            uint64_t host_room = host_avail > base_bytes_min + uma_reserve ? (host_avail - base_bytes_min - uma_reserve) : 0;
            if (host_room < max_room) max_room = host_room;
        }
        room_for_ec = req < max_room ? req : max_room;
    } else if (cap_bytes > base_bytes_min + (64ull << 20)) {
        room_for_ec = cap_bytes - base_bytes_min - (64ull << 20);
    }
    if (room_for_ec > m3.maxMemoryAllocationSize) room_for_ec = m3.maxMemoryAllocationSize;
    slots = (int)(room_for_ec / (uint64_t)NLF_EX_SLOT_BYTES);
    if (slots > NLF_MOES * NLF_EXPERTS) slots = NLF_MOES * NLF_EXPERTS;

    /* Upgrade prefill batch window (512 -> 256 -> 128 -> 64) within cap_bytes without losing any hot-expert slots. */
    int target_batch = NLF_MAX_BATCH;
    {
        const char *cb = env_get("NL_PREFILL_CHUNK");
        if (cb && *cb) {
            int req_b = atoi(cb);
            if (req_b < NLF_MIN_BATCH) req_b = NLF_MIN_BATCH;
            if (req_b > NLF_MAX_BATCH) req_b = NLF_MAX_BATCH;
            req_b = (req_b + 7) & ~7;
            if (req_b > NLF_MAX_BATCH) req_b = NLF_MAX_BATCH;
            target_batch = req_b;
        }
    }
    int chosen_batch = NLF_MIN_BATCH;
    NLWsIoLayout lay = lay_min;
    const uint64_t ec_bytes_u64 = (uint64_t)slots * (uint64_t)NLF_EX_SLOT_BYTES;
    const int cands[4] = { target_batch, 256, 128, NLF_MIN_BATCH };
    for (int ci = 0; ci < 4; ++ci) {
        int cb = cands[ci];
        if (cb > target_batch || cb <= NLF_MIN_BATCH) continue;
        NLWsIoLayout try_lay;
        nl_compute_ws_io_layout(cb, &try_lay);
        if (try_lay.ws_bytes > m3.maxMemoryAllocationSize || try_lay.io_bytes > m3.maxMemoryAllocationSize)
            continue;
        uint64_t try_base = (uint64_t)static_bytes + (uint64_t)try_lay.ws_bytes + (uint64_t)try_lay.io_bytes;
        uint64_t try_plan = try_base + ec_bytes_u64;
        if (want_cache_mib <= 0 && try_plan > cap_bytes) continue;
        if (try_plan + (64ull << 20) > usable) continue;
        if (g->uma && host_avail > 0 && try_plan + uma_reserve > host_avail) continue;
        chosen_batch = cb;
        lay = try_lay;
        break;
    }
    nl->max_batch = chosen_batch;
    nl->cap_up_floats = lay.cap_up_floats;
    nl->off_res       = lay.off_res;
    nl->off_x         = lay.off_x;
    nl->off_y         = lay.off_y;
    nl->off_cold      = lay.off_cold;
    nl->off_up        = lay.off_up;
    nl->off_ids       = lay.off_ids;
    nl->off_w         = lay.off_w;
    nl->off_meta      = lay.off_meta;
    nl->off_logits    = lay.off_logits;
    nl->off_pick_part = lay.off_pick_part;
    nl->off_pick_ids  = lay.off_pick_ids;
    nl->off_topk_out  = lay.off_topk_out;
    nl->off_slot_tab  = lay.off_slot_tab;
    nl->io_off_embed     = lay.io_off_embed;
    nl->io_off_x         = lay.io_off_x;
    nl->io_off_ids       = lay.io_off_ids;
    nl->io_off_w         = lay.io_off_w;
    nl->io_off_meta      = lay.io_off_meta;
    nl->io_off_cold      = lay.io_off_cold;
    nl->io_off_logits    = lay.io_off_logits;
    nl->io_off_pick_ids  = lay.io_off_pick_ids;
    nl->io_off_draft_hid = lay.io_off_draft_hid;
    nl->io_off_topk_out  = lay.io_off_topk_out;
    nl->io_off_slot_tab  = lay.io_off_slot_tab;
    VkDeviceSize off_proj = lay.off_proj, off_conv = lay.off_conv, off_inner = lay.off_inner;
    VkDeviceSize off_q = lay.off_q, off_k = lay.off_k, off_v = lay.off_v, off_att = lay.off_att;
    VkDeviceSize off_gate = lay.off_gate, off_up = lay.off_up;
    VkDeviceSize off_lora_low = lay.off_lora_low, off_topk_part = lay.off_topk_part;
    const VkDeviceSize ws_bytes = lay.ws_bytes;
    const VkDeviceSize io_bytes = lay.io_bytes;
    const VkDeviceSize base_bytes = static_bytes + ws_bytes + io_bytes;

    /* 3. Allocate device buffers (coherent UMA avoids redundant upload/promotion staging) */
    Buf stage = { 0 };
    if (buf_create(g, GPU_MEM_WEIGHTS, &nl->wbuf, woff, g->uma) ||
        buf_create(g, GPU_MEM_HEAD, &nl->head_buf, head_bytes, g->uma) ||
        buf_create(g, GPU_MEM_STATE, &nl->state_buf, state_bytes, 0) ||
        buf_create(g, GPU_MEM_KV, &nl->kv_buf, kv_bytes, 0) ||
        buf_create(g, GPU_MEM_WORKSPACE, &nl->ws_buf, ws_bytes, 0) ||
        buf_create(g, GPU_MEM_IO, &nl->io_buf, io_bytes, io_host())) {
        nl_full_free(g);
        g->op_failed = 1;
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "failed allocating Lightning Vulkan device buffers");
    }
    int need_stage = !(g->uma && nl_buf_coherent(g, &nl->wbuf) && nl_buf_coherent(g, &nl->head_buf));
    if (gpu_xfer_q_wanted() && g->tqfam >= 0 && !g->uma && g->tq && g->xtcmd[0] && g->xfence[0]) {
        VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        if (vkCreateSemaphore(g->dev, &sci, NULL, &nl->xfer_sem[0]) != VK_SUCCESS ||
            vkCreateSemaphore(g->dev, &sci, NULL, &nl->xfer_sem[1]) != VK_SUCCESS) {
            for (int i = 0; i < 2; ++i) {
                if (nl->xfer_sem[i]) { vkDestroySemaphore(g->dev, nl->xfer_sem[i], NULL); nl->xfer_sem[i] = VK_NULL_HANDLE; }
            }
        }
    }
    if (slots > 0) {
        nl->promo_cap = NLF_PROMO_CAP;
        g->buf_conc = nl_xfer_ready(g);   /* copy queue writes the Lightning expert cache */
        int ec_err = buf_create(g, GPU_MEM_EXPERT_CACHE, &nl->ec_buf, (VkDeviceSize)slots * NLF_EX_SLOT_BYTES, g->uma);
        g->buf_conc = 0;
        int ec_direct_uma = !ec_err && g->uma && nl_buf_coherent(g, &nl->ec_buf);
        if (!ec_err && !ec_direct_uma) need_stage = 1;
        int ring = (!ec_direct_uma && nl_xfer_ready(g)) ? 2 : 1;
        g->buf_conc = ring == 2;
        int ps_err = ec_err ? 1 : (ec_direct_uma ? 0 :
            buf_create(g, GPU_MEM_STAGING, &nl->promo_stage, (VkDeviceSize)ring * NLF_PROMO_CAP * NLF_EX_SLOT_BYTES, 1));
        g->buf_conc = 0;
        if (!ec_err && ps_err) {
            nl->promo_cap = 1;
            ring = 1;
            ps_err = buf_create(g, GPU_MEM_STAGING, &nl->promo_stage, NLF_EX_SLOT_BYTES, 1);
        }
        if (!ps_err) nl->xfer_ring = ring == 2;
        if (ec_err || ps_err) {
            buf_free(g, &nl->ec_buf);
            buf_free(g, &nl->lora_buf);
    buf_free(g, &nl->promo_stage);
            nl->promo_cap = 0;
            slots = 0;
        } else {
            nl->owner_l = (int *)calloc((size_t)slots, sizeof(int));
            nl->owner_e = (int *)calloc((size_t)slots, sizeof(int));
            nl->last_use = (uint64_t *)calloc((size_t)slots, sizeof(uint64_t));
            if (!nl->owner_l || !nl->owner_e || !nl->last_use) {
                buf_free(g, &nl->ec_buf);
                buf_free(g, &nl->lora_buf);
    buf_free(g, &nl->promo_stage);
                free(nl->owner_l); free(nl->owner_e); free(nl->last_use);
                nl->owner_l = nl->owner_e = NULL; nl->last_use = NULL;
                slots = 0;
            }
        }
    }
    if (need_stage &&
        buf_create(g, GPU_MEM_STAGING, &stage, 32u << 20, 1) &&
        buf_create(g, GPU_MEM_STAGING, &stage, 16u << 20, 1)) {
        buf_free(g, &stage);
        nl_full_free(g);
        g->op_failed = 1;
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "failed allocating Lightning Vulkan staging buffer");
    }
    nl->n_slots = slots;

    /* Optional device-local Mamba state checkpoints for zero-replay speculative verify (M6.3).
       Allocated after the WDDM-capped hot-expert cache so it costs 0 expert slots. */
    {
        const char *sp_env = env_get("NL_SPEC");
        int want_spec = (!sp_env || strcmp(sp_env, "0") != 0);
        uint64_t used_so_far = (uint64_t)base_bytes +
                               (uint64_t)slots * (uint64_t)NLF_EX_SLOT_BYTES +
                               (uint64_t)nl->promo_stage.size;
        if (want_spec) {
            for (int k = NLF_SPEC_MAX; k >= 1; --k) {
                VkDeviceSize need = (VkDeviceSize)k * state_bytes;
                if (need > m3.maxMemoryAllocationSize) continue;
                if (used_so_far + (uint64_t)need + (64ull << 20) > usable) continue;
                if (g->uma && host_avail > 0 && used_so_far + (uint64_t)need + (6144ull << 20) > host_avail) continue;
                if (buf_create(g, GPU_MEM_STATE, &nl->snap_buf, need, 0) == 0) {
                    nl->spec_cap = k;
                    break;
                }
                buf_free(g, &nl->snap_buf);
            }
        }
    }

    nl->layer_matrix_bytes =
        (uint64_t)NLF_MAMBAS * ((uint64_t)NLF_PROJECTED * NLF_HIDDEN + (uint64_t)NLF_HIDDEN * NLF_INNER) +
        (uint64_t)NLF_ATTNS * ((uint64_t)NLF_QWIDTH * NLF_HIDDEN * 2 +
                               2ull * (uint64_t)NLF_KVWIDTH * NLF_HIDDEN * 2 +
                               (uint64_t)NLF_HIDDEN * NLF_QWIDTH * 2) +
        (uint64_t)NLF_MOES * ((uint64_t)NLF_EXPERTS * NLF_HIDDEN * 4 +
                              (uint64_t)sh_up_v_sz + (uint64_t)sh_up_s_sz +
                              (uint64_t)sh_dn_v_sz + (uint64_t)sh_dn_s_sz);
    nl->head_matrix_bytes = (uint64_t)hd_v_sz + (uint64_t)hd_s_sz;

    /* 4. Bind device addresses & upload static resident weights (coalesced up to 32 MiB / 64 regions) */
    Addr wb = nl->wbuf.addr;
    nl->e4 = wb + off_e4;
    for (int i = 0; i < NLF_LAYERS; ++i) nl->gamma[i] = wb + off_gamma[i];
    nl->final_gamma = wb + off_fgamma;
    NLUploadBatch wb_up = { .g = g, .dst = &nl->wbuf, .stage = &stage };
    int rc = nl_upload_batch_add(&wb_up, off_e4, desc->e4, 256 * 4, err, errn);
    for (int i = 0; i < NLF_LAYERS && !rc; ++i)
        rc = nl_upload_batch_add(&wb_up, off_gamma[i], desc->gamma[i], NLF_HIDDEN * 4, err, errn);
    if (!rc) rc = nl_upload_batch_add(&wb_up, off_fgamma, desc->final_gamma, NLF_HIDDEN * 4, err, errn);

    for (int i = 0; i < NLF_MAMBAS && !rc; ++i) {
        const GpuNLMambaLayer *m = &desc->mamba[i];
        nl->mamba[i].in_w = wb + m_off[i][0];
        nl->mamba[i].in_lut = wb + m_off[i][1];
        nl->mamba[i].out_w = wb + m_off[i][2];
        nl->mamba[i].out_lut = wb + m_off[i][3];
        nl->mamba[i].taps = wb + m_off[i][4];
        nl->mamba[i].bias = wb + m_off[i][5];
        nl->mamba[i].params = wb + m_off[i][6];
        nl->mamba[i].gamma = wb + m_off[i][7];
        nl->mamba[i].in_scale = m->in.input_scale;
        nl->mamba[i].out_scale = m->out.input_scale;
        nl->mamba[i].hist = nl->state_buf.addr + (VkDeviceSize)i * st_layer_sz;
        nl->mamba[i].ssm  = nl->mamba[i].hist + st_hist_sz;
        float params[192];
        memcpy(params, m->a_log, 64 * 4);
        memcpy(params + 64, m->d, 64 * 4);
        memcpy(params + 128, m->dt_bias, 64 * 4);
        rc = nl_upload_batch_add(&wb_up, m_off[i][0], m->in.data, (size_t)NLF_PROJECTED * NLF_HIDDEN, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][1], m->in.lut, 256 * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][2], m->out.data, (size_t)NLF_HIDDEN * NLF_INNER, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][3], m->out.lut, 256 * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][4], m->taps, NLF_CHANNELS * 4 * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][5], m->bias, NLF_CHANNELS * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][6], params, sizeof params, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, m_off[i][7], m->gamma, NLF_INNER * 4, err, errn);
    }
    for (int i = 0; i < NLF_ATTNS && !rc; ++i) {
        const GpuNLAttnLayer *a = &desc->attn[i];
        nl->attn[i].q = wb + a_off[i][0];
        nl->attn[i].k = wb + a_off[i][1];
        nl->attn[i].v = wb + a_off[i][2];
        nl->attn[i].o = wb + a_off[i][3];
        nl->attn[i].kv_luts = wb + a_off[i][4];
        nl->attn[i].kv = nl->kv_buf.addr + (VkDeviceSize)i * kv_layer_sz;
        nl->attn[i].k_scale = a->k_scale;
        nl->attn[i].v_scale = a->v_scale;
        float kv_luts[512];
        memcpy(kv_luts, a->k_lut, 256 * 4);
        memcpy(kv_luts + 256, a->v_lut, 256 * 4);
        rc = nl_upload_batch_add(&wb_up, a_off[i][0], a->q.data, (size_t)NLF_QWIDTH * NLF_HIDDEN * 2, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, a_off[i][1], a->k.data, (size_t)NLF_KVWIDTH * NLF_HIDDEN * 2, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, a_off[i][2], a->v.data, (size_t)NLF_KVWIDTH * NLF_HIDDEN * 2, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, a_off[i][3], a->o.data, (size_t)NLF_HIDDEN * NLF_QWIDTH * 2, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, a_off[i][4], kv_luts, sizeof kv_luts, err, errn);
    }
    for (int i = 0; i < NLF_MOES && !rc; ++i) {
        const GpuNLMoeLayer *me = &desc->moe[i];
        nl->moe[i].gate = wb + e_off[i][0];
        nl->moe[i].corr = wb + e_off[i][1];
        nl->moe[i].sh_up_v = wb + e_off[i][2];
        nl->moe[i].sh_up_s = wb + e_off[i][3];
        nl->moe[i].sh_up_l = wb + e_off[i][4];
        nl->moe[i].sh_dn_v = wb + e_off[i][5];
        nl->moe[i].sh_dn_s = wb + e_off[i][6];
        nl->moe[i].sh_dn_l = wb + e_off[i][7];
        for (int e = 0; e < NLF_EXPERTS; ++e) {
            nl->ex_up[i][e] = me->up[e];
            nl->ex_dn[i][e] = me->down[e];
        }
        rc = nl_upload_batch_add(&wb_up, e_off[i][0], me->gate, (size_t)NLF_EXPERTS * NLF_HIDDEN * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][1], me->correction, NLF_EXPERTS * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][2], me->up[NLF_EXPERTS].data, (size_t)sh_up_v_sz, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][3], me->up[NLF_EXPERTS].blocks, (size_t)sh_up_s_sz, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][4], me->up[NLF_EXPERTS].lut, 256 * 4, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][5], me->down[NLF_EXPERTS].data, (size_t)sh_dn_v_sz, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][6], me->down[NLF_EXPERTS].blocks, (size_t)sh_dn_s_sz, err, errn);
        if (!rc) rc = nl_upload_batch_add(&wb_up, e_off[i][7], me->down[NLF_EXPERTS].lut, 256 * 4, err, errn);
    }
    for (int i = 0; i < NLF_LAYERS && !rc; ++i) {
        if (nl->cvec_k[i] > 0) {
            nl->cvec[i] = wb + off_cvec[i];
            rc = nl_upload_batch_add(&wb_up, off_cvec[i], desc->cvec[i], (size_t)nl->cvec_k[i] * NLF_HIDDEN * 4, err, errn);
        }
    }
    if (!rc) rc = nl_upload_flush(&wb_up, err, errn);

    nl->head_v = nl->head_buf.addr;
    nl->head_s = nl->head_buf.addr + hd_off_s;
    nl->head_l = nl->head_buf.addr + hd_off_l;
    NLUploadBatch hb_up = { .g = g, .dst = &nl->head_buf, .stage = &stage };
    if (!rc) rc = nl_upload_batch_add(&hb_up, 0, desc->head.data, (size_t)hd_v_sz, err, errn);
    if (!rc) rc = nl_upload_batch_add(&hb_up, hd_off_s, desc->head.blocks, (size_t)hd_s_sz, err, errn);
    if (!rc) rc = nl_upload_batch_add(&hb_up, hd_off_l, desc->head.lut, 256 * 4, err, errn);
    if (!rc) rc = nl_upload_flush(&hb_up, err, errn);
    if (!rc) rc = ecache_load_nl(g, nl, desc, &stage, err, errn);

    buf_free(g, &stage);
    if (rc) {
        nl_full_free(g);
        return rc;
    }

    Addr wa = nl->ws_buf.addr;
    nl->ws_res       = wa + nl->off_res;
    nl->ws_x         = wa + nl->off_x;
    nl->ws_y         = wa + nl->off_y;
    nl->ws_cold      = wa + nl->off_cold;
    nl->ws_proj      = wa + off_proj;
    nl->ws_conv      = wa + off_conv;
    nl->ws_inner     = wa + off_inner;
    nl->ws_q         = wa + off_q;
    nl->ws_k         = wa + off_k;
    nl->ws_v         = wa + off_v;
    nl->ws_att       = wa + off_att;
    nl->ws_gate      = wa + off_gate;
    nl->ws_up        = wa + off_up;
    nl->ws_ids       = wa + nl->off_ids;
    nl->ws_w         = wa + nl->off_w;
    nl->ws_meta      = wa + nl->off_meta;
    nl->ws_logits    = wa + nl->off_logits;
    nl->ws_pick_part = wa + nl->off_pick_part;
    nl->ws_pick_ids  = wa + nl->off_pick_ids;
    nl->ws_lora_low  = wa + off_lora_low;
    nl->ws_topk_part = wa + off_topk_part;
    nl->ws_topk_out  = wa + nl->off_topk_out;
    nl->ws_slot_tab  = wa + nl->off_slot_tab;

    g->evidence.plan_known = 1;
    g->evidence.requested_layers = NLF_LAYERS;
    g->evidence.planned_layers = NLF_LAYERS;
    g->evidence.planned_slots = slots;
    g->evidence.planned_bytes = (uint64_t)base_bytes + (uint64_t)slots * (uint64_t)NLF_EX_SLOT_BYTES;
    g->evidence.plan_limit = cap_bytes;
    memory_audit(g, "lightning", cap_bytes, g->uma ? uma_reserve : 0, 1, "fit");
    g->evidence.head_attempted = 1;
    g->evidence.head_ready = 1;
    g->evidence.layers_ready = 1;
    g->evidence.model_layers = NLF_LAYERS;
    g->evidence.cache_slots = slots;
    g->evidence.cache_used = nl->used_slots;
    if (out_cache_slots) *out_cache_slots = slots;
    if (nl->ec_restored > 0)
        fprintf(stderr, "Lightning: restored %d/%d hot NVFP4 expert slots from warm cache\n", nl->ec_restored, slots);
    {
        VkDeviceSize lim = vram_limit_bytes();
        fprintf(stderr, "gpu: kernels: prefill=%s, decode=%s, subgroup=%u",
                (g->has_coop && g->pipe[PL_NL_COOP]) ? "nl-coopmat-fp16 (16x16x16)" : "nl-gemv (coopmat off)",
                g->nl_sub32 ? "nl-gemv32" : "nl-gemv-portable",
                (unsigned)g->subgroup_size);
        if (lim) fprintf(stderr, " [vram-limit %llu MiB]", (unsigned long long)(lim >> 20));
        fprintf(stderr, "\n");
    }
    return GPU_PROBE_OK;
}

static inline uint32_t nl_argmax_extra(int mask_chat) {
    uint32_t m = 0u;
    if (mask_chat & 2) m |= (1u << 13);
    if (mask_chat & 4) m |= (1u << 14) | (1u << 15);
    return m ? (0x80000000u | m) : 0u;
}

void gpu_nl_full_reset(Gpu *g) {
    if (g && g->nl) {
        g->nl->need_reset = 1;
        g->nl->verify_T = 0;
        g->nl->tree_verify_active = 0;
    }
}

int gpu_nl_full_spec_cap(const Gpu *g) {
    return (g && g->nl && !g->op_failed) ? g->nl->spec_cap : 0;
}

static int gpu_xfer_q_wanted(void) {
    const char *e = env_get("GPU_XFER_Q");
    return !e || atoi(e) != 0;
}
static int nl_xfer_ready(const Gpu *g) {
    return g && g->nl && gpu_xfer_q_wanted() && g->tqfam >= 0 && !g->uma &&
           g->tq && g->xtcmd[0] && g->xfence[0] && g->nl->xfer_sem[0] && g->nl->xfer_sem[1];
}
static VkDeviceSize nl_promo_ring_off(const Gpu *g, const GpuNLFull *nl) {
    if (!nl_xfer_ready(g) || !nl->xfer_ring || nl->promo_cap <= 0) return 0;
    return (VkDeviceSize)nl->xfer_i * (VkDeviceSize)nl->promo_cap * (VkDeviceSize)NLF_EX_SLOT_BYTES;
}
static uint8_t *nl_promo_map(Gpu *g, GpuNLFull *nl) {
    return nl->promo_stage.map + nl_promo_ring_off(g, nl);
}
static void nl_stage_expert(Gpu *g, GpuNLFull *nl, int moe_idx, int ex_id) {
    nl_pack_expert_parallel(nl_promo_map(g, nl), nl, moe_idx, ex_id);
}
static int nl_slot_pending(const GpuNLFull *nl, int slot) {
    if (!nl || slot < 0 || !nl->owner_l || !nl->owner_e) return 0;
    int ol = nl->owner_l[slot], oe = nl->owner_e[slot];
    return ol >= 0 && ol < NLF_MOES && oe >= 0 && oe < NLF_EXPERTS && nl->slot_of[ol][oe] == -2;
}
static void nl_xfer_publish(Gpu *g, int must_wait) {
    GpuNLFull *nl = g ? g->nl : NULL;
    if (!nl || nl->promo_pend_n <= 0) return;
    VkFence f = g->xfence[nl->promo_fence_i];
    if (!f) return;
    VkResult r = vkGetFenceStatus ? vkGetFenceStatus(g->dev, f) : VK_NOT_READY;
    if (r == VK_NOT_READY) {
        if (!must_wait) return;
        if (wait_one(g, f) != VK_SUCCESS) return;
    } else if (r != VK_SUCCESS) {
        gpu_fault(g, r, "Lightning promotion fence");
        return;
    } else {
        g->transfer_pending = 0;
    }
    for (int i = 0; i < nl->promo_pend_n; i++) {
        int l = nl->promo_pend_l[i], e = nl->promo_pend_e[i], s = nl->promo_pend_s[i];
        if (l >= 0 && l < NLF_MOES && e >= 0 && e < NLF_EXPERTS) nl->slot_of[l][e] = s;
    }
    nl->promo_pend_n = 0;
}
static int nl_xfer_submit(Gpu *g, GpuNLFull *nl, const VkBufferCopy *pcp, uint32_t n, char *err, int errn) {
    if (!n) return GPU_PROBE_OK;
    if (!nl_xfer_ready(g)) return 1;   /* caller records the copy on the compute queue */
    int ci = nl->xfer_i;
    VkCommandBuffer tc = g->xtcmd[ci];
    if (nl->xfer_used & (1 << ci)) {
        /* Retire any async compute submission that waited on xfer_sem[ci] before re-signaling it. */
        nl_drain_async(g);
        if (wait_one(g, g->xfence[ci]) != VK_SUCCESS)
            return op_submit_error(g, "Lightning promotion transfer wait", VK_ERROR_DEVICE_LOST, err, errn);
        nl_xfer_publish(g, 1);
    } else nl->xfer_used |= 1 << ci;
    VkCommandBuffer save = g->cmd;
    g->cmd = tc;
    if (gpu_fault(g, vkResetCommandBuffer(tc, 0), "vkResetCommandBuffer")) { g->cmd = save; return GPU_PROBE_SUBMISSION; }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (gpu_fault(g, vkBeginCommandBuffer(tc, &bi), "vkBeginCommandBuffer")) { g->cmd = save; return GPU_PROBE_SUBMISSION; }
    record_buffer_copy(g, &g->evidence.staged_recorded, nl->promo_stage.buf, nl->ec_buf.buf, n, pcp);
    if (gpu_fault(g, vkEndCommandBuffer(tc), "vkEndCommandBuffer")) { g->cmd = save; return GPU_PROBE_SUBMISSION; }
    g->cmd = save;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &tc;
    si.signalSemaphoreCount = 1; si.pSignalSemaphores = &nl->xfer_sem[ci];
    if (gpu_fault(g, vkResetFences(g->dev, 1, &g->xfence[ci]), "vkResetFences")) return GPU_PROBE_SUBMISSION;
    if (submit_one(g, g->tq, &si, g->xfence[ci]) != VK_SUCCESS)
        return op_submit_error(g, "Lightning promotion transfer submit", VK_ERROR_DEVICE_LOST, err, errn);
    g->xsem_wait = nl->xfer_sem[ci];
    nl->promo_fence_i = ci;
    if (nl->xfer_ring) nl->xfer_i ^= 1;
    return GPU_PROBE_OK;
}
static void nl_xfer_prepare(Gpu *g) {
    GpuNLFull *nl = g ? g->nl : NULL;
    if (!nl) return;
    /* Non-blocking poll: each MoE layer has disjoint slot_of[e][*], so previous
       layer's in-flight copy does not affect this layer's routing. Step-end
       nl_xfer_publish(g, 1) still guarantees deterministic publication before next step. */
    nl_xfer_publish(g, 0);
}
static int nl_xfer_stage_ready(Gpu *g, char *err, int errn) {
    GpuNLFull *nl = g ? g->nl : NULL;
    if (!nl || !nl_xfer_ready(g) || !nl->xfer_ring) return GPU_PROBE_OK;
    int ci = nl->xfer_i;
    if (!(nl->xfer_used & (1 << ci))) return GPU_PROBE_OK;
    if (wait_one(g, g->xfence[ci]) != VK_SUCCESS)
        return op_submit_error(g, "Lightning promotion staging wait", VK_ERROR_DEVICE_LOST, err, errn);
    return GPU_PROBE_OK;
}
static void nl_xfer_retire(Gpu *g) {
    GpuNLFull *nl = g ? g->nl : NULL;
    if (!nl) return;
    nl_xfer_publish(g, 1);
    if (nl_xfer_ready(g)) {
        for (int i = 0; i < 2; i++) {
            if (!(nl->xfer_used & (1 << i)) || !g->xfence[i]) continue;
            VkResult r = vkGetFenceStatus ? vkGetFenceStatus(g->dev, g->xfence[i]) : VK_NOT_READY;
            if (r == VK_NOT_READY) r = wait_one(g, g->xfence[i]);
            if (r != VK_SUCCESS) {
                gpu_fault(g, r, "Lightning promotion fence");
                return;
            }
        }
    }
    if (g->xsem_wait == nl->xfer_sem[0] || g->xsem_wait == nl->xfer_sem[1]) g->xsem_wait = VK_NULL_HANDLE;
    if (!g->op_failed) g->transfer_pending = 0;
}
static void nl_promo_reserve(GpuNLFull *nl, int layer, int expert, int slot) {
    nl->slot_of[layer][expert] = -2;
    if (nl->promo_pend_n < NLF_PROMO_CAP) {
        int i = nl->promo_pend_n++;
        nl->promo_pend_l[i] = layer;
        nl->promo_pend_e[i] = expert;
        nl->promo_pend_s[i] = slot;
    }
}
static int nl_slot_visible(const GpuNLFull *nl, int layer, int expert,
                           const int *promo_e, const int *promo_sl, int n_promo) {
    int sl = nl->slot_of[layer][expert];
    if (sl >= 0) return sl;
    if (sl == -2 && promo_e && promo_sl) {
        for (int i = 0; i < n_promo; i++)
            if (promo_e[i] == expert) return promo_sl[i];
    }
    return -1;
}

static int nl_full_step_impl(Gpu *g, const float *embed_row, int pos,
                             int want_logits, int want_pick, int mask_chat,
                             float *logits, int *out_id,
                             gpu_nl_cold_experts_fn eval_cold, void *cold_ud,
                             char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || g->nl->verify_T || !embed_row || pos < 0 || pos >= g->nl->context ||
        (want_logits && !logits) || (want_pick && !out_id))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan step arguments");

    GpuNLFull *nl = g->nl;
    nl->step_clock++;
    nl_maybe_decay_freq(nl);
    memcpy(nl->io_buf.map + nl->io_off_embed, embed_row, NLF_HIDDEN * 4);

    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    if (nl->need_reset || pos == 0) {
        vkCmdFillBuffer(g->cmd, nl->state_buf.buf, 0, nl->state_buf.size, 0u);
        nl->need_reset = 0;
    }
    VkBufferCopy emb_cp = { nl->io_off_embed, nl->off_res, NLF_HIDDEN * 4 };
    record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &emb_cp);
    barrier(g);

    int nm = 0, ne = 0, na = 0;
    int has_y = 0;
    int full_evicts = 0;

    for (int i = 0; i < NLF_LAYERS; ++i) {
        /* Fused residual += y (if previous layer produced y) + direct-gamma RMSNorm -> ws_x */
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->gamma[i], nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, 1u);
        barrier(g);
        has_y = 0;

        char kind = nl->schedule[i];
        if (kind == 'M') {
            int m = nm++;
            nl_dispatch_op(g, nl->ws_x, nl->e4, 0, 0, 0, NLF_HIDDEN,
                           nl_f2u(nl->mamba[m].in_scale), 0, NLF_OP_FAKE_FP8, (NLF_HIDDEN + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemv(g, nl->mamba[m].in_w, 0, nl->mamba[m].in_lut,
                             nl->ws_x, nl->ws_proj, NLF_PROJECTED, NLF_HIDDEN, 1u, 0u, 1.0f, 0.0f);
            barrier(g);
            nl_dispatch_op(g, nl->ws_proj, nl->mamba[m].hist, nl->mamba[m].taps,
                           nl->mamba[m].bias, nl->ws_conv, NLF_CHANNELS, 0, 0,
                           NLF_OP_MAMBA_CONV, (NLF_CHANNELS + 127u) / 128u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_proj, nl->ws_conv, nl->mamba[m].ssm,
                           nl->mamba[m].params, nl->ws_inner, NLF_INNER, 0, 0,
                           NLF_OP_MAMBA_SSM, 1024u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->mamba[m].gamma, 0, 0, 0,
                           NLF_INNER, 0, 0, NLF_OP_GROUP_NORM, 8u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->e4, 0, 0, 0, NLF_INNER,
                           nl_f2u(nl->mamba[m].out_scale), 0, NLF_OP_FAKE_FP8, (NLF_INNER + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemv(g, nl->mamba[m].out_w, 0, nl->mamba[m].out_lut,
                             nl->ws_inner, nl->ws_y, NLF_HIDDEN, NLF_INNER, 1u, 0u, 1.0f, 0.0f);
            barrier(g);
            has_y = 1;
        } else if (kind == 'A') {
            int a = na++;
            nl_dispatch_gemv(g, nl->attn[a].q, 0, 0, nl->ws_x, nl->ws_q, NLF_QWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f);
            nl_dispatch_gemv(g, nl->attn[a].k, 0, 0, nl->ws_x, nl->ws_k, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f);
            nl_dispatch_gemv(g, nl->attn[a].v, 0, 0, nl->ws_x, nl->ws_v, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f);
            barrier(g);
            uint32_t k_u32_off = (uint32_t)pos * 128u;
            uint32_t v_u32_off = k_u32_off + 64u;
            nl_dispatch_op(g, nl->ws_k, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                           nl_f2u(nl->attn[a].k_scale), k_u32_off, NLF_OP_QUANT_KV, 2u);
            nl_dispatch_op(g, nl->ws_v, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                           nl_f2u(nl->attn[a].v_scale), v_u32_off, NLF_OP_QUANT_KV, 2u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_q, nl->attn[a].kv, nl->attn[a].kv_luts, nl->ws_att, 0,
                           (uint32_t)(pos + 1), 0, 0, NLF_OP_ATTN, 32u);
            barrier(g);
            nl_dispatch_gemv(g, nl->attn[a].o, 0, 0, nl->ws_att, nl->ws_y, NLF_HIDDEN, NLF_QWIDTH, 2u, 0u, 1.0f, 0.0f);
            barrier(g);
            has_y = 1;
        } else {
            int e = ne++;
            nl_xfer_prepare(g);
            /* Router logits -> top-6 selection -> copy x + ids + weights to host IO */
            nl_dispatch_gemv(g, nl->moe[e].gate, 0, 0, nl->ws_x, nl->ws_gate,
                             NLF_EXPERTS, NLF_HIDDEN, 3u, 0u, 1.0f, 0.0f);
            barrier(g);
            nl_dispatch_op(g, nl->ws_gate, nl->moe[e].corr, nl->ws_ids, nl->ws_w, 0,
                           NLF_EXPERTS, 0, 0, NLF_OP_MOE_SELECT, 1u);
            barrier(g);
            VkBufferCopy rcp[3] = {
                { nl->off_x, nl->io_off_x, NLF_HIDDEN * 4 },
                { nl->off_ids, nl->io_off_ids, NLF_TOPK * 4 },
                { nl->off_w, nl->io_off_w, NLF_TOPK * 4 }
            };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 3, rcp);
            VkMemoryBarrier hmb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT
            };
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hmb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

            uint32_t rids[NLF_TOPK];
            float rws[NLF_TOPK];
            memcpy(rids, nl->io_buf.map + nl->io_off_ids, sizeof rids);
            memcpy(rws, nl->io_buf.map + nl->io_off_w, sizeof rws);

            int hit_slots[NLF_TOPK], cold_ids[NLF_TOPK];
            float hit_w[NLF_TOPK], cold_w[NLF_TOPK];
            int n_hit = 0, n_cold = 0;
            int promo_id = -1, promo_idx_in_cold = -1;
            uint32_t promo_best_freq = 0;

            for (int k = 0; k < NLF_TOPK; ++k) {
                int id = (int)rids[k];
                if (id < 0 || id >= NLF_EXPERTS || !isfinite(rws[k])) {
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning router produced invalid expert selection");
                    goto out;
                }
                nl->freq[e][id]++;
                int sl = nl->slot_of[e][id];
                if (sl >= 0) {
                    nl->last_use[sl] = nl->step_clock;
                    hit_slots[n_hit] = sl;
                    hit_w[n_hit] = rws[k];
                    n_hit++;
                    g->evidence.cache_hits++;
                } else {
                    if (nl->freq[e][id] > promo_best_freq) {
                        promo_best_freq = nl->freq[e][id];
                        promo_id = id;
                        promo_idx_in_cold = n_cold;
                    }
                    cold_ids[n_cold] = id;
                    cold_w[n_cold] = rws[k];
                    n_cold++;
                }
                g->evidence.cache_uses++;
            }

            /* Optional 1-expert promotion into VRAM hot-expert cache (Zipf-stable hysteresis when full) */
            int did_promo_slot = -1;
            if (nl->n_slots > 0 && promo_id >= 0) {
                int victim = -1;
                if (nl->used_slots < nl->n_slots) {
                    victim = nl->used_slots++;
                } else if (!nl->ec_pol || full_evicts < 1) {
                    uint32_t min_f = UINT32_MAX;
                    uint64_t min_t = UINT64_MAX;
                    for (int s = 0; s < nl->n_slots; ++s) {
                        if (nl_slot_pending(nl, s)) continue;
                        uint32_t sf = nl->freq[nl->owner_l[s]][nl->owner_e[s]];
                        if (sf < min_f || (sf == min_f && nl->last_use[s] < min_t)) {
                            min_f = sf; min_t = nl->last_use[s]; victim = s;
                        }
                    }
                    int admit = 0;
                    if (victim >= 0) {
                        admit = nl->ec_pol
                            ? (promo_best_freq >= min_f + 3u)
                            : (promo_best_freq > min_f || (promo_best_freq >= 2u && nl->step_clock - min_t > 64u));
                    }
                    if (!admit) victim = -1;
                    if (victim >= 0) {
                        nl->slot_of[nl->owner_l[victim]][nl->owner_e[victim]] = -1;
                        full_evicts++;
                    }
                }
                if (victim >= 0) {
                    nl->owner_l[victim] = e;
                    nl->owner_e[victim] = promo_id;
                    nl->last_use[victim] = nl->step_clock;
                    if (g->uma && nl_buf_coherent(g, &nl->ec_buf)) {
                        nl->slot_of[e][promo_id] = victim;
                        nl_pack_expert_parallel(nl->ec_buf.map + (size_t)victim * NLF_EX_SLOT_BYTES, nl, e, promo_id);
                        if (g->traffic) g->upload_requested += NLF_EX_SLOT_BYTES;
                    } else {
                        nl_promo_reserve(nl, e, promo_id, victim);
                        int src = nl_xfer_stage_ready(g, err, errn);
                        if (src != GPU_PROBE_OK) { ret = src; goto out; }
                        nl_stage_expert(g, nl, e, promo_id);
                        did_promo_slot = victim;
                    }
                    hit_slots[n_hit] = victim;
                    hit_w[n_hit] = cold_w[promo_idx_in_cold];
                    n_hit++;
                    for (int k = promo_idx_in_cold; k + 1 < n_cold; ++k) {
                        cold_ids[k] = cold_ids[k + 1];
                        cold_w[k] = cold_w[k + 1];
                    }
                    n_cold--;
                    g->evidence.promotions++;
                    g->evidence.cache_used = nl->used_slots;
                }
            }

            /* Begin next GPU command buffer: promotion copy + concurrent shared & cached UP GEMVs -> sequential DOWN GEMVs */
            if (did_promo_slot >= 0) {
                VkBufferCopy pcp = { nl_promo_ring_off(g, nl), (VkDeviceSize)did_promo_slot * NLF_EX_SLOT_BYTES, NLF_EX_SLOT_BYTES };
                int xr = nl_xfer_submit(g, nl, &pcp, 1, err, errn);
                if (xr != GPU_PROBE_OK && xr != 1) { ret = xr; goto out; }
                if (xr == 1) {
                    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                    record_buffer_copy(g, &g->evidence.staged_recorded, nl->promo_stage.buf, nl->ec_buf.buf, 1, &pcp);
                    barrier(g);
                    nl->slot_of[e][promo_id] = did_promo_slot;
                    nl->promo_pend_n = 0;
                } else if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            } else if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            /* Launch shared + all cached routed UP projections concurrently into disjoint ws_up slices */
            nl_dispatch_gemv(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                             nl->ws_x, nl->ws_up, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f);
            for (int k = 0; k < n_hit; ++k) {
                Addr base = nl->ec_buf.addr + (VkDeviceSize)hit_slots[k] * NLF_EX_SLOT_BYTES;
                Addr up_dst = nl->ws_up + ((VkDeviceSize)NLF_SHARED + (VkDeviceSize)k * NLF_EXPAND) * 4;
                nl_dispatch_gemv(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                 nl->ws_x, up_dst, NLF_EXPAND, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f);
            }
            barrier(g);
            /* Shared expert DOWN -> ws_y (overwrites ws_y with beta=0) */
            nl_dispatch_gemv(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                             nl->ws_up, nl->ws_y, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f);
            barrier(g);
            /* Cached routed experts DOWN -> accumulate into ws_y in exact order (beta=1) */
            for (int k = 0; k < n_hit; ++k) {
                Addr base = nl->ec_buf.addr + (VkDeviceSize)hit_slots[k] * NLF_EX_SLOT_BYTES;
                Addr up_src = nl->ws_up + ((VkDeviceSize)NLF_SHARED + (VkDeviceSize)k * NLF_EXPAND) * 4;
                nl_dispatch_gemv(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                 up_src, nl->ws_y, NLF_HIDDEN, NLF_EXPAND, 0u, 0u, hit_w[k], 1.0f);
                barrier(g);
            }

            if (n_cold > 0) {
                /* Overlap GPU shared+cached execution with multi-threaded CPU cold experts */
                if (!eval_cold) {
                    ret = op_error(err, errn, GPU_PROBE_ARGUMENT, "missing CPU cold-expert evaluator");
                    goto out;
                }
                if (nl_submit_async(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                if (nl->async_cmd_on) {
                    VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                    VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                    nl->prev_in_flight = 1;
                }
                const float *host_x = (const float *)(nl->io_buf.map + nl->io_off_x);
                float *host_cold = (float *)(nl->io_buf.map + nl->io_off_cold);
                int crc = eval_cold(cold_ud, e, host_x, cold_ids, cold_w, n_cold, host_cold);
                if (!nl->async_cmd_on) {
                    int wrc = nl_wait_async(g, err, errn);
                    if (wrc != GPU_PROBE_OK) { ret = wrc; goto out; }
                }
                if (crc != 0) {
                    nl_drain_async(g);
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning CPU cold-expert evaluation failed");
                    goto out;
                }
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                    nl_drain_async(g);
                    ret = GPU_PROBE_SUBMISSION;
                    goto out;
                }
                VkBufferCopy ccp = { nl->io_off_cold, nl->off_cold, NLF_HIDDEN * 4 };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &ccp);
                barrier(g);
                nl_dispatch_op(g, nl->ws_y, nl->ws_cold, 0, 0, 0, NLF_HIDDEN, 0, 0,
                               NLF_OP_ADD_INPLACE, (NLF_HIDDEN + 127u) / 128u);
                barrier(g);
            }
            has_y = 1;
        }
        if (nl->cvec_k[i] > 0) {
            if (has_y) {
                nl_dispatch_op(g, nl->ws_res, nl->ws_y, 0, 0, 0, NLF_HIDDEN, 0, 0,
                               NLF_OP_ADD_INPLACE, (NLF_HIDDEN + 127u) / 128u);
                barrier(g);
                has_y = 0;
            }
            for (int ck = 0; ck < nl->cvec_k[i]; ++ck) {
                nl_dispatch_op(g, nl->ws_res, nl->cvec[i] + (Addr)ck * NLF_HIDDEN * 4, 0, 0, 0,
                               NLF_HIDDEN, nl_f2u(nl->cvec_scale), (uint32_t)(nl->cvec_mode != 0),
                               NLF_OP_CVEC, 1u);
                barrier(g);
            }
        }
    }

    if (want_pick) {
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->final_gamma, nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, 1u);
        barrier(g);
        nvfp4_gemv(g, nl->head_v, nl->head_s, nl->head_l, nl->ws_x, nl->ws_logits, NLF_VOCAB, NLF_HIDDEN);
        barrier(g);
        nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_pick_part, 0, NLF_VOCAB,
                         mask_chat ? 1000u : 0u, nl_argmax_extra(mask_chat), NLF_OP_ARGMAX, 64u, 1u);
        barrier(g);
        nl_dispatch_op(g, nl->ws_pick_part, 0, 0, nl->ws_pick_ids, 0, 64u, 0u, 0u,
                       NLF_OP_ARGMAX_MERGE, 1u);
        barrier(g);
        VkBufferCopy pcp = { nl->off_pick_ids, nl->io_off_pick_ids, 4 };
        record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &pcp);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        uint32_t raw_id = 0xffffffffu;
        memcpy(&raw_id, nl->io_buf.map + nl->io_off_pick_ids, 4);
        *out_id = (raw_id == 0xfffffffeu) ? -2 : (raw_id == 0xffffffffu ? -1 : (int)raw_id);
        g->evidence.head_served++;
    } else if (want_logits) {
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->final_gamma, nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, 1u);
        barrier(g);
        nvfp4_gemv(g, nl->head_v, nl->head_s, nl->head_l, nl->ws_x, nl->ws_logits, NLF_VOCAB, NLF_HIDDEN);
        barrier(g);
        VkBufferCopy lcp = { nl->off_logits, nl->io_off_logits, NLF_VOCAB * 4 };
        record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &lcp);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        memcpy(logits, nl->io_buf.map + nl->io_off_logits, NLF_VOCAB * 4);
        g->evidence.head_served++;
    } else {
        if (has_y) {
            nl_dispatch_op(g, nl->ws_res, nl->ws_y, 0, 0, 0, NLF_HIDDEN, 0, 0,
                           NLF_OP_ADD_INPLACE, (NLF_HIDDEN + 127u) / 128u);
        }
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    }
    g->evidence.layer_calls += NLF_LAYERS;
    nl_xfer_publish(g, 1);
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_step(Gpu *g, const float *embed_row, int pos, int want_logits, float *logits,
                     gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn) {
    return nl_full_step_impl(g, embed_row, pos, want_logits, 0, 0, logits, NULL,
                             eval_cold, cold_ud, err, errn);
}

int gpu_nl_full_step_pick(Gpu *g, const float *embed_row, int pos, int mask_chat, int *out_id,
                          gpu_nl_cold_experts_fn eval_cold, void *cold_ud, char *err, int errn) {
    return nl_full_step_impl(g, embed_row, pos, 0, 1, mask_chat, NULL, out_id,
                             eval_cold, cold_ud, err, errn);
}

typedef struct {
    gpu_nl_cold_experts_batch_fn fn;
    void *ud;
    int moe_idx, T, n_uses, rc;
    const float *x;
    const int *tok, *ex;
    const float *w;
    float *out;
} NlColdCpuJob;

typedef struct {
#ifdef _WIN32
    HANDLE th;
#else
    pthread_t th;
#endif
    NlColdCpuJob *job;
    int on;
} NlColdCpuRun;

#ifdef _WIN32
static DWORD WINAPI nl_cold_cpu_thread(void *v) {
    NlColdCpuJob *j = (NlColdCpuJob *)v;
    j->rc = j->fn(j->ud, j->moe_idx, j->x, j->T, j->tok, j->ex, j->w, j->n_uses, j->out);
    return 0;
}
#else
static void *nl_cold_cpu_thread(void *v) {
    NlColdCpuJob *j = (NlColdCpuJob *)v;
    j->rc = j->fn(j->ud, j->moe_idx, j->x, j->T, j->tok, j->ex, j->w, j->n_uses, j->out);
    return NULL;
}
#endif

static void nl_cold_cpu_launch(NlColdCpuRun *r) {
    r->on = 0;
    if (!r->job || !r->job->fn || r->job->n_uses <= 0) return;
#ifdef _WIN32
    r->th = CreateThread(NULL, 0, nl_cold_cpu_thread, r->job, 0, NULL);
    r->on = r->th != NULL;
#else
    r->on = pthread_create(&r->th, NULL, nl_cold_cpu_thread, r->job) == 0;
#endif
}

static void nl_cold_cpu_join(NlColdCpuRun *r) {
    if (!r || !r->on) return;
#ifdef _WIN32
    WaitForSingleObject(r->th, INFINITE);
    CloseHandle(r->th);
#else
    pthread_join(r->th, NULL);
#endif
    r->on = 0;
}

static int nl_prefill_stream_min(const Gpu *g, const GpuNLFull *nl, int T, int verify_mode) {
    if (!g || !nl || verify_mode || !nl->coop_on || !nl->promo_stage.buf || !nl->promo_stage.map)
        return 0;
    int coop_thr = g->coop_min > 1 ? g->coop_min : 16;
    if (T < coop_thr) return 0;
    const char *e = env_get("NL_PREFILL_STREAM");
    if (e && strcmp(e, "0") == 0) return 0;
    int m = 16;
    const char *me = env_get("NL_PREFILL_STREAM_MIN");
    if (me && *me) m = atoi(me);
    if (m < coop_thr) m = coop_thr;
    return m;
}

static int nl_full_batch_run(Gpu *g, const float *embed_rows, int pos0, int T,
                             int want_logits, int want_pick, int mask_chat, int verify_mode,
                             float *logits, int *out_ids,
                             gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                             char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || g->nl->verify_T || !embed_rows ||
        T < 1 || T > g->nl->max_batch || pos0 < 0 || pos0 + T > g->nl->context ||
        (want_logits && !logits) || (want_pick && !out_ids))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan batch arguments");
    if (verify_mode && (T < 2 || T > 1 + g->nl->spec_cap || (!want_logits && !want_pick) || !g->nl->snap_buf.buf))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan speculative verify arguments");

    GpuNLFull *nl = g->nl;
    nl_maybe_decay_freq(nl);
    VkDeviceSize row_bytes = (VkDeviceSize)NLF_HIDDEN * 4;
    VkDeviceSize batch_hid_bytes = (VkDeviceSize)T * row_bytes;
    memcpy(nl->io_buf.map + nl->io_off_embed, embed_rows, (size_t)batch_hid_bytes);

    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    if (nl->need_reset || pos0 == 0) {
        vkCmdFillBuffer(g->cmd, nl->state_buf.buf, 0, nl->state_buf.size, 0u);
        nl->need_reset = 0;
    }
    VkBufferCopy emb_cp = { nl->io_off_embed, nl->off_res, batch_hid_bytes };
    record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &emb_cp);
    barrier(g);

    int nm = 0, ne = 0, na = 0;
    int has_y = 0;
    int full_evicts = 0;
    const int full_evict_cap = verify_mode ? 1 : 4;
    const uint32_t uT = (uint32_t)T;

    for (int i = 0; i < NLF_LAYERS; ++i) {
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->gamma[i], nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, uT);
        barrier(g);
        has_y = 0;

        char kind = nl->schedule[i];
        if (kind == 'M') {
            int m = nm++;
            uint32_t n_hid = uT * NLF_HIDDEN;
            uint32_t n_inn = uT * NLF_INNER;
            nl_dispatch_op(g, nl->ws_x, nl->e4, 0, 0, 0, n_hid,
                           nl_f2u(nl->mamba[m].in_scale), 0, NLF_OP_FAKE_FP8, (n_hid + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].in_w, 0, nl->mamba[m].in_lut,
                             nl->ws_x, nl->ws_proj, 0, NLF_PROJECTED, NLF_HIDDEN, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            if (verify_mode) {
                for (int t = 0; t < T; ++t) {
                    Addr proj_t = nl->ws_proj + (VkDeviceSize)t * NLF_PROJECTED * 4;
                    Addr conv_t = nl->ws_conv + (VkDeviceSize)t * NLF_CHANNELS * 4;
                    Addr inn_t  = nl->ws_inner + (VkDeviceSize)t * NLF_INNER * 4;
                    nl_dispatch_op(g, proj_t, nl->mamba[m].hist, nl->mamba[m].taps,
                                   nl->mamba[m].bias, conv_t, NLF_CHANNELS, 1u, 0,
                                   NLF_OP_MAMBA_CONV, (NLF_CHANNELS + 127u) / 128u);
                    barrier(g);
                    nl_dispatch_op(g, proj_t, conv_t, nl->mamba[m].ssm,
                                   nl->mamba[m].params, inn_t, NLF_INNER, 1u, 0,
                                   NLF_OP_MAMBA_SSM, 1024u);
                    barrier(g);
                    if (t < T - 1) {
                        VkBufferCopy scp = {
                            (VkDeviceSize)m * nl->st_layer_sz,
                            (VkDeviceSize)t * nl->state_bytes + (VkDeviceSize)m * nl->st_layer_sz,
                            nl->st_layer_sz
                        };
                        record_buffer_copy(g, &g->evidence.local_recorded,
                                           nl->state_buf.buf, nl->snap_buf.buf, 1, &scp);
                        barrier(g);
                    }
                }
            } else {
                nl_dispatch_op(g, nl->ws_proj, nl->mamba[m].hist, nl->mamba[m].taps,
                               nl->mamba[m].bias, nl->ws_conv, NLF_CHANNELS, uT, 0,
                               NLF_OP_MAMBA_CONV, (NLF_CHANNELS + 127u) / 128u);
                barrier(g);
                nl_dispatch_op(g, nl->ws_proj, nl->ws_conv, nl->mamba[m].ssm,
                               nl->mamba[m].params, nl->ws_inner, NLF_INNER, uT, 0,
                               NLF_OP_MAMBA_SSM, 1024u);
                barrier(g);
            }
            nl_dispatch_op(g, nl->ws_inner, nl->mamba[m].gamma, 0, 0, 0,
                           NLF_INNER, 0, 0, NLF_OP_GROUP_NORM, 8u * uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->e4, 0, 0, 0, n_inn,
                           nl_f2u(nl->mamba[m].out_scale), 0, NLF_OP_FAKE_FP8, (n_inn + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].out_w, 0, nl->mamba[m].out_lut,
                             nl->ws_inner, nl->ws_y, 0, NLF_HIDDEN, NLF_INNER, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            has_y = 1;
        } else if (kind == 'A') {
            int a = na++;
            nl_dispatch_gemm(g, nl->attn[a].q, 0, 0, nl->ws_x, nl->ws_q, 0, NLF_QWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].k, 0, 0, nl->ws_x, nl->ws_k, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].v, 0, 0, nl->ws_x, nl->ws_v, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            uint32_t k_u32_off = (uint32_t)pos0 * 128u;
            uint32_t v_u32_off = k_u32_off + 64u;
            nl_dispatch_op2d(g, nl->ws_k, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].k_scale), k_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            nl_dispatch_op2d(g, nl->ws_v, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].v_scale), v_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            barrier(g);
            nl_dispatch_op2d(g, nl->ws_q, nl->attn[a].kv, nl->attn[a].kv_luts, nl->ws_att, 0,
                             (uint32_t)(pos0 + 1), 0, 0, NLF_OP_ATTN, 32u, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->attn[a].o, 0, 0, nl->ws_att, nl->ws_y, 0, NLF_HIDDEN, NLF_QWIDTH, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            has_y = 1;
        } else {
            int e = ne++;
            nl_xfer_prepare(g);
            VkDeviceSize route_bytes = (VkDeviceSize)T * NLF_TOPK * 4;
            nl_dispatch_gemm(g, nl->moe[e].gate, 0, 0, nl->ws_x, nl->ws_gate, 0,
                             NLF_EXPERTS, NLF_HIDDEN, 3u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_gate, nl->moe[e].corr, nl->ws_ids, nl->ws_w, 0,
                           NLF_EXPERTS, 0, 0, NLF_OP_MOE_SELECT, uT);
            barrier(g);
            VkBufferCopy rcp[3] = {
                { nl->off_x, nl->io_off_x, batch_hid_bytes },
                { nl->off_ids, nl->io_off_ids, route_bytes },
                { nl->off_w, nl->io_off_w, route_bytes }
            };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 3, rcp);
            VkMemoryBarrier hmb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            hmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            hmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hmb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

            uint32_t rids[NLF_MAX_BATCH * NLF_TOPK];
            float rws[NLF_MAX_BATCH * NLF_TOPK];
            memcpy(rids, nl->io_buf.map + nl->io_off_ids, (size_t)route_bytes);
            memcpy(rws, nl->io_buf.map + nl->io_off_w, (size_t)route_bytes);

            int ex_cnt[NLF_EXPERTS] = {0};
            for (int t = 0; t < T; ++t) {
                uint64_t clk = nl->step_clock + (uint64_t)(t + 1);
                for (int k = 0; k < NLF_TOPK; ++k) {
                    int idx = t * NLF_TOPK + k;
                    int id = (int)rids[idx];
                    if (id < 0 || id >= NLF_EXPERTS || !isfinite(rws[idx])) {
                        ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning router produced invalid expert selection");
                        goto out;
                    }
                    nl->freq[e][id]++;
                    ex_cnt[id]++;
                    int sl = nl->slot_of[e][id];
                    if (sl >= 0) nl->last_use[sl] = clk;
                }
            }
            uint64_t end_clk = nl->step_clock + (uint64_t)T;

            int promo_l[NLF_PROMO_CAP], promo_e[NLF_PROMO_CAP], promo_sl[NLF_PROMO_CAP];
            int n_promo = 0;
            if (nl->n_slots > 0 && nl->promo_cap > 0) {
                uint8_t picked[NLF_EXPERTS] = {0};
                int promo_lim = verify_mode ? 1 : nl->promo_cap;
                for (int p = 0; p < promo_lim; ++p) {
                    int best_id = -1, best_c = 0;
                    uint32_t best_f = 0;
                    for (int id = 0; id < NLF_EXPERTS; ++id) {
                        if (!ex_cnt[id] || picked[id] || nl->slot_of[e][id] >= 0) continue;
                        if (ex_cnt[id] > best_c || (ex_cnt[id] == best_c && nl->freq[e][id] > best_f)) {
                            best_c = ex_cnt[id];
                            best_f = nl->freq[e][id];
                            best_id = id;
                        }
                    }
                    if (best_id < 0) break;
                    picked[best_id] = 1;
                    int victim = -1;
                    if (nl->used_slots < nl->n_slots) {
                        victim = nl->used_slots++;
                    } else if (!nl->ec_pol || full_evicts < full_evict_cap) {
                        uint32_t min_f = UINT32_MAX;
                        uint64_t min_t = UINT64_MAX;
                        for (int s = 0; s < nl->n_slots; ++s) {
                            int ol = nl->owner_l[s], oe = nl->owner_e[s];
                            if (nl_slot_pending(nl, s)) continue;
                            if (ol == e && ex_cnt[oe] > 0) continue;
                            uint32_t sf = nl->freq[ol][oe];
                            if (sf < min_f || (sf == min_f && nl->last_use[s] < min_t)) {
                                min_f = sf; min_t = nl->last_use[s]; victim = s;
                            }
                        }
                        int admit = 0;
                        if (victim >= 0) {
                            admit = nl->ec_pol
                                ? (best_f >= min_f + 3u)
                                : (best_f > min_f || (best_f >= 2u && end_clk > min_t + 64u));
                        }
                        if (!admit) victim = -1;
                        if (victim >= 0) {
                            nl->slot_of[nl->owner_l[victim]][nl->owner_e[victim]] = -1;
                            full_evicts++;
                        }
                    }
                    if (victim < 0) break;
                    nl->owner_l[victim] = e;
                    nl->owner_e[victim] = best_id;
                    nl->last_use[victim] = end_clk;
                    if (g->uma && nl_buf_coherent(g, &nl->ec_buf)) nl->slot_of[e][best_id] = victim;
                    else nl_promo_reserve(nl, e, best_id, victim);
                    promo_l[n_promo] = e;
                    promo_e[n_promo] = best_id;
                    promo_sl[n_promo] = victim;
                    n_promo++;
                    g->evidence.promotions++;
                    g->evidence.cache_used = nl->used_slots;
                }
                if (n_promo > 0) {
                    if (g->uma && nl_buf_coherent(g, &nl->ec_buf)) {
                        if (n_promo == 1) {
                            nl_pack_expert_parallel(nl->ec_buf.map + (size_t)promo_sl[0] * NLF_EX_SLOT_BYTES,
                                                    nl, promo_l[0], promo_e[0]);
                        } else {
                            NLPackJob pjob = { nl->ec_buf.map, nl, promo_l, promo_e, promo_sl };
                            pool_run(nl_pack_task, &pjob, n_promo);
                        }
                        if (g->traffic) g->upload_requested += (VkDeviceSize)n_promo * (VkDeviceSize)NLF_EX_SLOT_BYTES;
                        n_promo = 0;
                    } else {
                        int src = nl_xfer_stage_ready(g, err, errn);
                        if (src != GPU_PROBE_OK) { ret = src; goto out; }
                        if (n_promo == 1) {
                            nl_pack_expert_parallel(nl_promo_map(g, nl), nl, promo_l[0], promo_e[0]);
                        } else {
                            NLPackJob pjob = { nl_promo_map(g, nl), nl, promo_l, promo_e, NULL };
                            pool_run(nl_pack_task, &pjob, n_promo);
                        }
                    }
                }
            }

            int stream_min = nl_prefill_stream_min(g, nl, T, verify_mode);
            VkDeviceSize scratch_bytes = nl->cap_up_floats * 4;
            int total_stage_slots = nl->promo_stage.size >= (VkDeviceSize)NLF_EX_SLOT_BYTES
                ? (int)(nl->promo_stage.size / (VkDeviceSize)NLF_EX_SLOT_BYTES) : 0;
            int dual_stage = (total_stage_slots >= 2 && nl->async_cmd_on && nl->aux_cmd && nl->aux_fence) ? 1 : 0;
            int half_slots = dual_stage ? (total_stage_slots / 2) : total_stage_slots;
            if (half_slots > NLF_PROMO_CAP) half_slots = NLF_PROMO_CAP;
            int ws_stream_cap = 0;
            if (stream_min > 0 && half_slots > 0) {
                for (int s = half_slots; s >= 1; --s) {
                    VkDeviceSize need = (VkDeviceSize)s * ((VkDeviceSize)NLF_EX_SLOT_BYTES + (VkDeviceSize)T * NLF_EXPAND * 4);
                    if (need <= scratch_bytes) { ws_stream_cap = s; break; }
                }
            }
            if (ws_stream_cap <= 0) stream_min = 0;

            int hit_start[NLF_EXPERTS], hit_fill[NLF_EXPERTS], hit_cnt[NLF_EXPERTS] = {0};
            int active_ex[NLF_EXPERTS], active_sl[NLF_EXPERTS], n_active = 0;
            int stream_ex[NLF_EXPERTS], n_stream = 0;
            uint8_t is_stream[NLF_EXPERTS] = {0};
            int n_hit_uses = 0;
            for (int id = 0; id < NLF_EXPERTS; ++id) {
                if (!ex_cnt[id]) continue;
                int sl = nl_slot_visible(nl, e, id, promo_e, promo_sl, n_promo);
                if (sl >= 0) {
                    active_ex[n_active] = id;
                    active_sl[n_active] = sl;
                    n_active++;
                    hit_start[id] = hit_fill[id] = n_hit_uses;
                    hit_cnt[id] = ex_cnt[id];
                    n_hit_uses += ex_cnt[id];
                } else if (stream_min > 0 && ex_cnt[id] >= stream_min) {
                    stream_ex[n_stream++] = id;
                    is_stream[id] = 1;
                }
            }
            int n_meta_uses = n_hit_uses;
            for (int s = 0; s < n_stream; ++s) {
                int id = stream_ex[s];
                hit_start[id] = hit_fill[id] = n_meta_uses;
                hit_cnt[id] = ex_cnt[id];
                n_meta_uses += ex_cnt[id];
            }

            uint32_t *host_meta = (uint32_t *)(nl->io_buf.map + nl->io_off_meta);
            int cold_tok[NLF_MAX_BATCH * NLF_TOPK], cold_ex[NLF_MAX_BATCH * NLF_TOPK];
            float cold_w[NLF_MAX_BATCH * NLF_TOPK];
            int n_cold_uses = 0;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < NLF_TOPK; ++k) {
                    int idx = t * NLF_TOPK + k;
                    int id = (int)rids[idx];
                    float wv = rws[idx];
                    if (nl_slot_visible(nl, e, id, promo_e, promo_sl, n_promo) >= 0) {
                        int p = hit_fill[id]++;
                        host_meta[2 * p] = (uint32_t)t;
                        host_meta[2 * p + 1] = nl_f2u(wv);
                        g->evidence.cache_hits++;
                    } else if (is_stream[id]) {
                        int p = hit_fill[id]++;
                        host_meta[2 * p] = (uint32_t)t;
                        host_meta[2 * p + 1] = nl_f2u(wv);
                    } else {
                        cold_tok[n_cold_uses] = t;
                        cold_ex[n_cold_uses] = id;
                        cold_w[n_cold_uses] = wv;
                        n_cold_uses++;
                    }
                    g->evidence.cache_uses++;
                }
            }

            int xfer_fallback = 0;
            if (n_promo > 0) {
                VkBufferCopy pcp[NLF_PROMO_CAP];
                VkDeviceSize ring = nl_promo_ring_off(g, nl);
                for (int p = 0; p < n_promo; ++p) {
                    pcp[p] = (VkBufferCopy){
                        ring + (VkDeviceSize)p * NLF_EX_SLOT_BYTES,
                        (VkDeviceSize)promo_sl[p] * NLF_EX_SLOT_BYTES,
                        NLF_EX_SLOT_BYTES
                    };
                }
                int xr = nl_xfer_submit(g, nl, pcp, (uint32_t)n_promo, err, errn);
                if (xr != GPU_PROBE_OK && xr != 1) { ret = xr; goto out; }
                xfer_fallback = xr == 1;
                if (xfer_fallback) {
                    for (int p = 0; p < n_promo; ++p) nl->slot_of[promo_l[p]][promo_e[p]] = promo_sl[p];
                    nl->promo_pend_n = 0;
                }
            }
            if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            int need_bar = 0;
            if (n_promo > 0 && xfer_fallback) {
                VkBufferCopy pcp[NLF_PROMO_CAP];
                for (int p = 0; p < n_promo; ++p) {
                    pcp[p] = (VkBufferCopy){
                        (VkDeviceSize)p * NLF_EX_SLOT_BYTES,
                        (VkDeviceSize)promo_sl[p] * NLF_EX_SLOT_BYTES,
                        NLF_EX_SLOT_BYTES
                    };
                }
                record_buffer_copy(g, &g->evidence.staged_recorded, nl->promo_stage.buf, nl->ec_buf.buf, (uint32_t)n_promo, pcp);
                need_bar = 1;
            }
            if (n_meta_uses > 0) {
                VkBufferCopy mcp = { nl->io_off_meta, nl->off_meta, (VkDeviceSize)n_meta_uses * 8 };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &mcp);
                need_bar = 1;
            }
            if (need_bar) barrier(g);

            /* Concurrent ws_up slices when shared + all cached routed expert rows fit in ws_up */
            size_t need_up_f = (size_t)T * NLF_SHARED + (size_t)n_hit_uses * NLF_EXPAND;
            size_t cap_up_f = (size_t)nl->cap_up_floats;
            if (need_up_f <= cap_up_f) {
                nl_dispatch_gemm(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                                 nl->ws_x, nl->ws_up, 0, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f, uT);
                for (int a = 0; a < n_active; ++a) {
                    int id = active_ex[a];
                    int sl = active_sl[a];
                    uint32_t cnt = (uint32_t)hit_cnt[id];
                    Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                    Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                    Addr up_dst = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)hit_start[id] * NLF_EXPAND) * 4;
                    nl_dispatch_gemm(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                     nl->ws_x, up_dst, maddr, NLF_EXPAND, NLF_HIDDEN, 0u, 3u, 1.0f, 0.0f, cnt);
                }
                barrier(g);
                nl_dispatch_gemm(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                                 nl->ws_up, nl->ws_y, 0, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f, uT);
                barrier(g);
                for (int a = 0; a < n_active; ++a) {
                    int id = active_ex[a];
                    int sl = active_sl[a];
                    uint32_t cnt = (uint32_t)hit_cnt[id];
                    Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                    Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                    Addr up_src = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)hit_start[id] * NLF_EXPAND) * 4;
                    nl_dispatch_gemm(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                     up_src, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND, 0u, 4u, 1.0f, 1.0f, cnt);
                    barrier(g);
                }
            } else {
                nl_dispatch_gemm(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                                 nl->ws_x, nl->ws_up, 0, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f, uT);
                barrier(g);
                nl_dispatch_gemm(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                                 nl->ws_up, nl->ws_y, 0, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f, uT);
                barrier(g);
                for (int a = 0; a < n_active; ++a) {
                    int id = active_ex[a];
                    int sl = active_sl[a];
                    uint32_t cnt = (uint32_t)hit_cnt[id];
                    Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                    Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                    nl_dispatch_gemm(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                     nl->ws_x, nl->ws_up, maddr, NLF_EXPAND, NLF_HIDDEN, 0u, 3u, 1.0f, 0.0f, cnt);
                    barrier(g);
                    nl_dispatch_gemm(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                     nl->ws_up, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND, 0u, 4u, 1.0f, 1.0f, cnt);
                    barrier(g);
                }
            }

            if (n_stream > 0) {
                if (n_cold_uses > 0 && !eval_cold_batch) {
                    ret = op_error(err, errn, GPU_PROBE_ARGUMENT, "missing CPU batch cold-expert evaluator");
                    goto out;
                }
                if (nl_submit_async(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                if (nl->async_cmd_on) {
                    VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                    VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                    nl->prev_in_flight = 1;
                } else {
                    int wrc = nl_wait_async(g, err, errn);
                    if (wrc != GPU_PROBE_OK) { ret = wrc; goto out; }
                }

                NlColdCpuJob cjob = {
                    eval_cold_batch, cold_ud, e, T, n_cold_uses, 0,
                    (const float *)(nl->io_buf.map + nl->io_off_x),
                    cold_tok, cold_ex, cold_w,
                    (float *)(nl->io_buf.map + nl->io_off_cold)
                };
                NlColdCpuRun crun = { 0 };
                crun.job = &cjob;
                if (n_cold_uses > 0) nl_cold_cpu_launch(&crun);

                nl_xfer_retire(g);
                if (g->op_failed) {
                    nl_cold_cpu_join(&crun);
                    nl_drain_async(g);
                    ret = GPU_PROBE_SUBMISSION;
                    goto out;
                }

                VkDeviceSize ws_slot_off = nl->off_up + scratch_bytes - (VkDeviceSize)ws_stream_cap * NLF_EX_SLOT_BYTES;
                for (int w0 = 0, wi = 0; w0 < n_stream; w0 += ws_stream_cap, ++wi) {
                    int w_cnt = n_stream - w0 < ws_stream_cap ? n_stream - w0 : ws_stream_cap;
                    int is_last = (w0 + w_cnt >= n_stream);
                    int half = dual_stage ? (wi & 1) : 0;
                    VkDeviceSize stage_off = (VkDeviceSize)half * (VkDeviceSize)ws_stream_cap * NLF_EX_SLOT_BYTES;

                    if (!dual_stage) {
                        nl_drain_async(g);
                        if (g->op_failed) {
                            nl_cold_cpu_join(&crun);
                            ret = GPU_PROBE_SUBMISSION;
                            goto out;
                        }
                    }

                    if (crun.on) {
                        for (int s = 0; s < w_cnt; ++s) {
                            nl_pack_expert_to(nl->promo_stage.map + stage_off + (size_t)s * NLF_EX_SLOT_BYTES,
                                              nl, e, stream_ex[w0 + s]);
                        }
                    } else if (w_cnt == 1) {
                        nl_pack_expert_parallel(nl->promo_stage.map + stage_off, nl, e, stream_ex[w0]);
                    } else {
                        int sl_layers[NLF_PROMO_CAP];
                        for (int s = 0; s < w_cnt; ++s) sl_layers[s] = e;
                        NLPackJob sjob = { nl->promo_stage.map + stage_off, nl, sl_layers, stream_ex + w0, NULL };
                        pool_run(nl_pack_task, &sjob, w_cnt);
                    }

                    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                        nl_cold_cpu_join(&crun);
                        nl_drain_async(g);
                        ret = GPU_PROBE_SUBMISSION;
                        goto out;
                    }
                    barrier(g);
                    VkBufferCopy scp = { stage_off, ws_slot_off, (VkDeviceSize)w_cnt * NLF_EX_SLOT_BYTES };
                    record_buffer_copy(g, &g->evidence.staged_recorded, nl->promo_stage.buf, nl->ws_buf.buf, 1, &scp);
                    barrier(g);

                    VkDeviceSize up_cur = 0;
                    for (int s = 0; s < w_cnt; ++s) {
                        int id = stream_ex[w0 + s];
                        uint32_t cnt = (uint32_t)hit_cnt[id];
                        Addr base = nl->ws_buf.addr + ws_slot_off + (VkDeviceSize)s * NLF_EX_SLOT_BYTES;
                        Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                        Addr up_dst = nl->ws_up + up_cur * 4;
                        up_cur += (VkDeviceSize)cnt * NLF_EXPAND;
                        nl_dispatch_gemm(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                         nl->ws_x, up_dst, maddr, NLF_EXPAND, NLF_HIDDEN, 0u, 3u, 1.0f, 0.0f, cnt);
                    }
                    barrier(g);
                    up_cur = 0;
                    for (int s = 0; s < w_cnt; ++s) {
                        int id = stream_ex[w0 + s];
                        uint32_t cnt = (uint32_t)hit_cnt[id];
                        Addr base = nl->ws_buf.addr + ws_slot_off + (VkDeviceSize)s * NLF_EX_SLOT_BYTES;
                        Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                        Addr up_src = nl->ws_up + up_cur * 4;
                        up_cur += (VkDeviceSize)cnt * NLF_EXPAND;
                        nl_dispatch_gemm(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                         up_src, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND, 0u, 4u, 1.0f, 1.0f, cnt);
                        barrier(g);
                    }

                    if (!(is_last && n_cold_uses == 0)) {
                        nl_drain_async(g);
                        if (g->op_failed || nl_submit_async(g, err, errn) != GPU_PROBE_OK) {
                            nl_cold_cpu_join(&crun);
                            nl_drain_async(g);
                            ret = GPU_PROBE_SUBMISSION;
                            goto out;
                        }
                        if (nl->async_cmd_on) {
                            VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                            VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                            nl->prev_in_flight = 1;
                        } else {
                            int wrc = nl_wait_async(g, err, errn);
                            if (wrc != GPU_PROBE_OK) {
                                nl_cold_cpu_join(&crun);
                                ret = wrc;
                                goto out;
                            }
                        }
                    }
                }

                if (n_cold_uses > 0) {
                    int crc = 0;
                    if (crun.on) {
                        nl_cold_cpu_join(&crun);
                        crc = cjob.rc;
                    } else {
                        crc = eval_cold_batch(cold_ud, e, cjob.x, T, cold_tok, cold_ex, cold_w, n_cold_uses, cjob.out);
                    }
                    if (crc != 0) {
                        nl_drain_async(g);
                        ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning CPU batch cold-expert evaluation failed");
                        goto out;
                    }
                    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                        nl_drain_async(g);
                        ret = GPU_PROBE_SUBMISSION;
                        goto out;
                    }
                    VkBufferCopy ccp = { nl->io_off_cold, nl->off_cold, batch_hid_bytes };
                    record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &ccp);
                    barrier(g);
                    uint32_t n_hid = uT * NLF_HIDDEN;
                    nl_dispatch_op(g, nl->ws_y, nl->ws_cold, 0, 0, 0, n_hid, 0, 0,
                                   NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
                    barrier(g);
                }
            } else if (n_cold_uses > 0) {
                if (!eval_cold_batch) {
                    ret = op_error(err, errn, GPU_PROBE_ARGUMENT, "missing CPU batch cold-expert evaluator");
                    goto out;
                }
                if (nl_submit_async(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                if (nl->async_cmd_on) {
                    VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                    VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                    nl->prev_in_flight = 1;
                }
                const float *host_x = (const float *)(nl->io_buf.map + nl->io_off_x);
                float *host_cold = (float *)(nl->io_buf.map + nl->io_off_cold);
                int crc = eval_cold_batch(cold_ud, e, host_x, T, cold_tok, cold_ex, cold_w, n_cold_uses, host_cold);
                if (!nl->async_cmd_on) {
                    int wrc = nl_wait_async(g, err, errn);
                    if (wrc != GPU_PROBE_OK) { ret = wrc; goto out; }
                }
                if (crc != 0) {
                    nl_drain_async(g);
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning CPU batch cold-expert evaluation failed");
                    goto out;
                }
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                    nl_drain_async(g);
                    ret = GPU_PROBE_SUBMISSION;
                    goto out;
                }
                VkBufferCopy ccp = { nl->io_off_cold, nl->off_cold, batch_hid_bytes };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &ccp);
                barrier(g);
                uint32_t n_hid = uT * NLF_HIDDEN;
                nl_dispatch_op(g, nl->ws_y, nl->ws_cold, 0, 0, 0, n_hid, 0, 0,
                               NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
                barrier(g);
            }
            has_y = 1;
        }
        if (nl->cvec_k[i] > 0) {
            if (has_y) {
                uint32_t n_hid = uT * NLF_HIDDEN;
                nl_dispatch_op(g, nl->ws_res, nl->ws_y, 0, 0, 0, n_hid, 0, 0,
                               NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
                barrier(g);
                has_y = 0;
            }
            for (int ck = 0; ck < nl->cvec_k[i]; ++ck) {
                nl_dispatch_op(g, nl->ws_res, nl->cvec[i] + (Addr)ck * NLF_HIDDEN * 4, 0, 0, 0,
                               NLF_HIDDEN, nl_f2u(nl->cvec_scale), (uint32_t)(nl->cvec_mode != 0),
                               NLF_OP_CVEC, uT);
                barrier(g);
            }
        }
    }

    nl->step_clock += (uint64_t)T;
    nl_xfer_publish(g, 1);
    if (verify_mode) {
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0,
                       nl->final_gamma, nl->ws_x, 0, NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, uT);
        barrier(g);
        nl_dispatch_gemm(g, nl->head_v, nl->head_s, nl->head_l,
                         nl->ws_x, nl->ws_logits, 0, NLF_VOCAB, NLF_HIDDEN, 0u, 0u, 1.0f, 0.0f, uT);
        barrier(g);
        if (want_pick) {
            nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_pick_part, 0, NLF_VOCAB,
                             mask_chat ? 1000u : 0u, nl_argmax_extra(mask_chat), NLF_OP_ARGMAX, 64u, uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_pick_part, 0, 0, nl->ws_pick_ids, 0, 64u, 0u, 0u,
                           NLF_OP_ARGMAX_MERGE, uT);
            barrier(g);
            VkBufferCopy pcp = { nl->off_pick_ids, nl->io_off_pick_ids, (VkDeviceSize)T * 4 };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &pcp);
            VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            uint32_t raw_ids[NLF_VERIFY_MAX];
            memcpy(raw_ids, nl->io_buf.map + nl->io_off_pick_ids, (size_t)T * 4);
            for (int t = 0; t < T; ++t)
                out_ids[t] = (raw_ids[t] == 0xfffffffeu) ? -2 : (raw_ids[t] == 0xffffffffu ? -1 : (int)raw_ids[t]);
        } else {
            VkDeviceSize out_bytes = (VkDeviceSize)T * NLF_VOCAB * 4;
            VkBufferCopy lcp = { nl->off_logits, nl->io_off_logits, out_bytes };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &lcp);
            VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            memcpy(logits, nl->io_buf.map + nl->io_off_logits, (size_t)out_bytes);
        }
        g->evidence.head_served += (uint64_t)T;
        nl->verify_T = T;
    } else if (want_pick) {
        VkDeviceSize last_off = (VkDeviceSize)(T - 1) * row_bytes;
        nl_dispatch_op(g, nl->ws_res + last_off, has_y ? (nl->ws_y + last_off) : 0,
                       nl->final_gamma, nl->ws_x, 0, NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, 1u);
        barrier(g);
        nvfp4_gemv(g, nl->head_v, nl->head_s, nl->head_l, nl->ws_x, nl->ws_logits, NLF_VOCAB, NLF_HIDDEN);
        barrier(g);
        nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_pick_part, 0, NLF_VOCAB,
                         mask_chat ? 1000u : 0u, nl_argmax_extra(mask_chat), NLF_OP_ARGMAX, 64u, 1u);
        barrier(g);
        nl_dispatch_op(g, nl->ws_pick_part, 0, 0, nl->ws_pick_ids, 0, 64u, 0u, 0u,
                       NLF_OP_ARGMAX_MERGE, 1u);
        barrier(g);
        VkBufferCopy pcp = { nl->off_pick_ids, nl->io_off_pick_ids, 4 };
        record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &pcp);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        uint32_t raw_id = 0xffffffffu;
        memcpy(&raw_id, nl->io_buf.map + nl->io_off_pick_ids, 4);
        *out_ids = (raw_id == 0xfffffffeu) ? -2 : (raw_id == 0xffffffffu ? -1 : (int)raw_id);
        g->evidence.head_served++;
    } else if (want_logits) {
        VkDeviceSize last_off = (VkDeviceSize)(T - 1) * row_bytes;
        nl_dispatch_op(g, nl->ws_res + last_off, has_y ? (nl->ws_y + last_off) : 0,
                       nl->final_gamma, nl->ws_x, 0, NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, 1u);
        barrier(g);
        nvfp4_gemv(g, nl->head_v, nl->head_s, nl->head_l, nl->ws_x, nl->ws_logits, NLF_VOCAB, NLF_HIDDEN);
        barrier(g);
        VkBufferCopy lcp = { nl->off_logits, nl->io_off_logits, NLF_VOCAB * 4 };
        record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 1, &lcp);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        memcpy(logits, nl->io_buf.map + nl->io_off_logits, NLF_VOCAB * 4);
        g->evidence.head_served++;
    } else {
        if (has_y) {
            uint32_t n_hid = uT * NLF_HIDDEN;
            nl_dispatch_op(g, nl->ws_res, nl->ws_y, 0, 0, 0, n_hid, 0, 0,
                           NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
        }
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    }
    g->evidence.layer_calls += (uint64_t)NLF_LAYERS * (uint64_t)T;
    nl_xfer_publish(g, 1);
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_prefill(Gpu *g, const float *embed_rows, int pos0, int T,
                        int want_logits, float *logits,
                        gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                        char *err, int errn) {
    if (!g || !g->nl || g->nl->max_batch < 1 || T <= g->nl->max_batch)
        return nl_full_batch_run(g, embed_rows, pos0, T, want_logits, 0, 0, 0, logits, NULL,
                                 eval_cold_batch, cold_ud, err, errn);
    int max_b = g->nl->max_batch;
    for (int off = 0; off < T; ) {
        int sub = T - off;
        if (sub > max_b) sub = max_b;
        int is_last = (off + sub == T);
        int rc = nl_full_batch_run(g, embed_rows + (size_t)off * NLF_HIDDEN, pos0 + off, sub,
                                   is_last ? want_logits : 0, 0, 0, 0,
                                   is_last ? logits : NULL, NULL,
                                   eval_cold_batch, cold_ud, err, errn);
        if (rc != GPU_PROBE_OK) return rc;
        off += sub;
    }
    return GPU_PROBE_OK;
}

int gpu_nl_full_prefill_pick(Gpu *g, const float *embed_rows, int pos0, int T,
                             int mask_chat, int *out_id,
                             gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                             char *err, int errn) {
    if (!g || !g->nl || g->nl->max_batch < 1 || T <= g->nl->max_batch)
        return nl_full_batch_run(g, embed_rows, pos0, T, 0, 1, mask_chat, 0, NULL, out_id,
                                 eval_cold_batch, cold_ud, err, errn);
    int max_b = g->nl->max_batch;
    for (int off = 0; off < T; ) {
        int sub = T - off;
        if (sub > max_b) sub = max_b;
        int is_last = (off + sub == T);
        int rc = nl_full_batch_run(g, embed_rows + (size_t)off * NLF_HIDDEN, pos0 + off, sub,
                                   0, is_last ? 1 : 0, mask_chat, 0,
                                   NULL, is_last ? out_id : NULL,
                                   eval_cold_batch, cold_ud, err, errn);
        if (rc != GPU_PROBE_OK) return rc;
        off += sub;
    }
    return GPU_PROBE_OK;
}

int gpu_nl_full_verify(Gpu *g, const float *embed_rows, int pos0, int T,
                       float *logits, gpu_nl_cold_experts_batch_fn eval_cold_batch,
                       void *cold_ud, char *err, int errn) {
    return nl_full_batch_run(g, embed_rows, pos0, T, 1, 0, 0, 1, logits, NULL,
                             eval_cold_batch, cold_ud, err, errn);
}

int gpu_nl_full_verify_pick(Gpu *g, const float *embed_rows, int pos0, int T,
                            int mask_chat, int *out_ids,
                            gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                            char *err, int errn) {
    return nl_full_batch_run(g, embed_rows, pos0, T, 0, 1, mask_chat, 1, NULL, out_ids,
                             eval_cold_batch, cold_ud, err, errn);
}

int gpu_nl_full_commit(Gpu *g, int accepted, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || g->nl->verify_T < 2 ||
        accepted < 0 || accepted >= g->nl->verify_T)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan speculative commit arguments");
    GpuNLFull *nl = g->nl;
    int keep = accepted + 1;
    if (keep < nl->verify_T) {
        if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) return GPU_PROBE_SUBMISSION;
        VkBufferCopy rcp = { (VkDeviceSize)accepted * nl->state_bytes, 0, nl->state_bytes };
        record_buffer_copy(g, &g->evidence.local_recorded, nl->snap_buf.buf, nl->state_buf.buf, 1, &rcp);
        barrier(g);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) return GPU_PROBE_SUBMISSION;
    }
    nl->verify_T = 0;
    return GPU_PROBE_OK;
}

/* ============================================================================
 * Full 52-layer Vulkan SoloSpec LoRA Draft + 8-Node Tree Verify (M7.2)
 * ============================================================================ */
typedef struct {
    const float *src;
    uint16_t *dst;
    size_t n;
} NLBf16PackJob;

static void nl_f32_to_bf16_task(void *ctx, int task, int thread) {
    const NLBf16PackJob *j = (const NLBf16PackJob *)ctx;
    (void)thread;
    size_t chunk = (j->n + 15u) / 16u;
    size_t lo = (size_t)task * chunk;
    size_t hi = lo + chunk;
    if (hi > j->n) hi = j->n;
    for (size_t i = lo; i < hi; ++i) {
        uint32_t u;
        memcpy(&u, j->src + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) j->dst[i] = (uint16_t)(u >> 16);
        else j->dst[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

static int nl_upload_lora_bf16(NLUploadBatch *up, VkDeviceSize offset,
                               const float *src, size_t elems, uint16_t *tmp,
                               char *err, int errn) {
    NLBf16PackJob job = { src, tmp, elems };
    pool_run(nl_f32_to_bf16_task, &job, 16);
    return nl_upload_batch_add(up, offset, tmp, elems * 2u, err, errn);
}

int gpu_nl_full_solospec_setup(Gpu *g, const GpuNLSoloSpecDesc *desc, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || !desc || g->nl->ss_ready)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning Vulkan SoloSpec setup arguments");
    GpuNLFull *nl = g->nl;
    memcpy(nl->ss_skip, desc->skip, NLF_LAYERS);

    /* Compute aligned BF16 byte offsets for active Mamba & Attention LoRA A/B pairs. */
    VkDeviceSize loff = 0;
    VkDeviceSize m_off[NLF_MAMBAS][4];
    VkDeviceSize a_off[NLF_ATTNS][8];
    uint64_t matrix_bytes = 0;
    memset(m_off, 0, sizeof(m_off));
    memset(a_off, 0, sizeof(a_off));
    int nm = 0, na = 0;
    for (int l = 0; l < NLF_LAYERS; ++l) {
        if (nl->schedule[l] == 'M') {
            int m = nm++;
            if (!nl->ss_skip[l]) {
                for (int j = 0; j < 2; ++j) {
                    const GpuNLLoraPair *p = &desc->mamba[m][j];
                    if (!p->a || !p->b || p->rows <= 0 || p->cols <= 0)
                        return op_error(err, errn, GPU_PROBE_ARGUMENT, "missing Mamba LoRA pair");
                    VkDeviceSize sa = (VkDeviceSize)NLF_SS_RANK * (VkDeviceSize)p->cols * 2u;
                    VkDeviceSize sb = (VkDeviceSize)p->rows * (VkDeviceSize)NLF_SS_RANK * 2u;
                    m_off[m][2 * j] = loff; loff += NL_ALIGN(sa);
                    m_off[m][2 * j + 1] = loff; loff += NL_ALIGN(sb);
                    matrix_bytes += (uint64_t)(sa + sb);
                }
            }
        } else if (nl->schedule[l] == 'A') {
            int a = na++;
            if (!nl->ss_skip[l]) {
                for (int j = 0; j < 4; ++j) {
                    const GpuNLLoraPair *p = &desc->attn[a][j];
                    if (!p->a || !p->b || p->rows <= 0 || p->cols <= 0)
                        return op_error(err, errn, GPU_PROBE_ARGUMENT, "missing Attention LoRA pair");
                    VkDeviceSize sa = (VkDeviceSize)NLF_SS_RANK * (VkDeviceSize)p->cols * 2u;
                    VkDeviceSize sb = (VkDeviceSize)p->rows * (VkDeviceSize)NLF_SS_RANK * 2u;
                    a_off[a][2 * j] = loff; loff += NL_ALIGN(sa);
                    a_off[a][2 * j + 1] = loff; loff += NL_ALIGN(sb);
                    matrix_bytes += (uint64_t)(sa + sb);
                }
            }
        }
    }

    const VkDeviceSize need_snap = (VkDeviceSize)NLF_TREE_MAX * nl->state_bytes;
    const VkDeviceSize extra_snap = need_snap > nl->snap_buf.size ? (need_snap - nl->snap_buf.size) : 0;
    uint64_t usable = gpu_usable_bytes(g);
    uint64_t host_avail = g->uma ? sys_ram_avail() : 0;
    VkPhysicalDeviceMaintenance3Properties m3 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &m3 };
    vkGetPhysicalDeviceProperties2(g->phys, &props2);

    uint64_t need_total = (uint64_t)g->evidence.total.reserved + (uint64_t)loff + (uint64_t)extra_snap;
    if (need_snap > m3.maxMemoryAllocationSize || loff > m3.maxMemoryAllocationSize ||
        need_total + (64ull << 20) > usable ||
        (g->uma && (!host_avail || (uint64_t)loff + (uint64_t)extra_snap + MEM_AUDIT_RESERVE > host_avail))) {
        memory_audit(g, "solospec", usable, g->uma ? MEM_AUDIT_RESERVE : 0, 0,
                     g->uma && !host_avail ? "host_unknown" : "reserve");
        return op_error(err, errn, GPU_PROBE_ALLOCATION,
                        g->uma && !host_avail
                            ? "shared UMA host RAM is unknown; refusing SoloSpec GPU snapshots"
                            : "insufficient GPU memory for SoloSpec LoRA + 8-node state snapshots");
    }

    int old_spec_cap = nl->spec_cap;
    buf_free(g, &nl->snap_buf);
    if (buf_create(g, GPU_MEM_STATE, &nl->snap_buf, need_snap, 0) != 0 ||
        buf_create(g, GPU_MEM_DRAFT_WEIGHTS, &nl->lora_buf, loff, g->uma) != 0) {
        buf_free(g, &nl->lora_buf);
        buf_free(g, &nl->snap_buf);
        nl->spec_cap = 0;
        if (old_spec_cap > 0 &&
            buf_create(g, GPU_MEM_STATE, &nl->snap_buf, (VkDeviceSize)old_spec_cap * nl->state_bytes, 0) == 0)
            nl->spec_cap = old_spec_cap;
        return op_error(err, errn, GPU_PROBE_ALLOCATION,
                        "failed allocating GPU buffers for SoloSpec LoRA + 8-node snapshots");
    }

    Buf stage = { 0 };
    int need_stage = !(g->uma && nl_buf_coherent(g, &nl->lora_buf));
    if (need_stage &&
        buf_create(g, GPU_MEM_STAGING, &stage, 32u << 20, 1) &&
        buf_create(g, GPU_MEM_STAGING, &stage, 16u << 20, 1)) {
        buf_free(g, &stage);
        buf_free(g, &nl->lora_buf);
        buf_free(g, &nl->snap_buf);
        nl->spec_cap = 0;
        if (old_spec_cap > 0 &&
            buf_create(g, GPU_MEM_STATE, &nl->snap_buf, (VkDeviceSize)old_spec_cap * nl->state_bytes, 0) == 0)
            nl->spec_cap = old_spec_cap;
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "failed allocating SoloSpec staging buffer");
    }

    size_t max_elems = (size_t)NLF_PROJECTED * (size_t)NLF_SS_RANK;
    uint16_t *tmp = (uint16_t *)malloc(max_elems * sizeof(uint16_t));
    if (!tmp) {
        buf_free(g, &stage);
        buf_free(g, &nl->lora_buf);
        buf_free(g, &nl->snap_buf);
        nl->spec_cap = 0;
        if (old_spec_cap > 0 &&
            buf_create(g, GPU_MEM_STATE, &nl->snap_buf, (VkDeviceSize)old_spec_cap * nl->state_bytes, 0) == 0)
            nl->spec_cap = old_spec_cap;
        return op_error(err, errn, GPU_PROBE_ALLOCATION, "out of host memory packing SoloSpec LoRA");
    }

    Addr lb = nl->lora_buf.addr;
    NLUploadBatch up = { .g = g, .dst = &nl->lora_buf, .stage = &stage };
    int rc = GPU_PROBE_OK;
    nm = 0; na = 0;
    for (int l = 0; l < NLF_LAYERS && rc == GPU_PROBE_OK; ++l) {
        if (nl->schedule[l] == 'M') {
            int m = nm++;
            if (nl->ss_skip[l]) continue;
            for (int j = 0; j < 2 && rc == GPU_PROBE_OK; ++j) {
                const GpuNLLoraPair *p = &desc->mamba[m][j];
                nl->ss_mamba[m][2 * j]     = lb + m_off[m][2 * j];
                nl->ss_mamba[m][2 * j + 1] = lb + m_off[m][2 * j + 1];
                rc = nl_upload_lora_bf16(&up, m_off[m][2 * j], p->a,
                                         (size_t)NLF_SS_RANK * (size_t)p->cols, tmp, err, errn);
                if (rc == GPU_PROBE_OK)
                    rc = nl_upload_lora_bf16(&up, m_off[m][2 * j + 1], p->b,
                                             (size_t)p->rows * (size_t)NLF_SS_RANK, tmp, err, errn);
            }
        } else if (nl->schedule[l] == 'A') {
            int a = na++;
            if (nl->ss_skip[l]) continue;
            for (int j = 0; j < 4 && rc == GPU_PROBE_OK; ++j) {
                const GpuNLLoraPair *p = &desc->attn[a][j];
                nl->ss_attn[a][2 * j]     = lb + a_off[a][2 * j];
                nl->ss_attn[a][2 * j + 1] = lb + a_off[a][2 * j + 1];
                rc = nl_upload_lora_bf16(&up, a_off[a][2 * j], p->a,
                                         (size_t)NLF_SS_RANK * (size_t)p->cols, tmp, err, errn);
                if (rc == GPU_PROBE_OK)
                    rc = nl_upload_lora_bf16(&up, a_off[a][2 * j + 1], p->b,
                                             (size_t)p->rows * (size_t)NLF_SS_RANK, tmp, err, errn);
            }
        }
    }
    if (rc == GPU_PROBE_OK) rc = nl_upload_flush(&up, err, errn);
    free(tmp);
    buf_free(g, &stage);
    if (rc != GPU_PROBE_OK) {
        buf_free(g, &nl->lora_buf);
        buf_free(g, &nl->snap_buf);
        nl->spec_cap = 0;
        if (old_spec_cap > 0 &&
            buf_create(g, GPU_MEM_STATE, &nl->snap_buf, (VkDeviceSize)old_spec_cap * nl->state_bytes, 0) == 0)
            nl->spec_cap = old_spec_cap;
        return rc;
    }
    nl->ss_ready = 1;
    nl->ss_lora_matrix_bytes = matrix_bytes;
    return GPU_PROBE_OK;
}

int gpu_nl_full_solospec_draft(Gpu *g, const float *embed_rows8, int pos0,
                               float *out_hidden7, int *out_top20_ids, float *out_top20_lp,
                               gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                               char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || !g->nl->ss_ready || !embed_rows8 ||
        !out_hidden7 || !out_top20_ids || !out_top20_lp ||
        pos0 <= 0 || pos0 + NLF_TREE_MAX > g->nl->context ||
        g->nl->verify_T || g->nl->tree_verify_active)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning SoloSpec draft arguments");

    GpuNLFull *nl = g->nl;
    const int T = NLF_TREE_MAX;
    const uint32_t uT = (uint32_t)T;
    const VkDeviceSize row_bytes = (VkDeviceSize)NLF_HIDDEN * 4;
    const VkDeviceSize batch_hid_bytes = (VkDeviceSize)T * row_bytes;
    memcpy(nl->io_buf.map + nl->io_off_embed, embed_rows8, (size_t)batch_hid_bytes);

    const char *gd_env = env_get("NL_SS_GPU_DRAFT");
    int gpu_draft_on = (gd_env && strcmp(gd_env, "1") == 0) && nl->n_slots >= NLF_TOPK;
    int hot_cnt[NLF_MOES] = {0};
    if (gpu_draft_on) {
        memcpy(nl->io_buf.map + nl->io_off_slot_tab, nl->slot_of, sizeof(nl->slot_of));
        for (int l = 0; l < NLF_MOES; ++l) {
            int c = 0;
            for (int e = 0; e < NLF_EXPERTS; ++e)
                if (nl->slot_of[l][e] >= 0) c++;
            hot_cnt[l] = c;
        }
    }

    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    if (nl->need_reset) {
        vkCmdFillBuffer(g->cmd, nl->state_buf.buf, 0, nl->state_buf.size, 0u);
        nl->need_reset = 0;
    }
    if (gpu_draft_on) {
        VkBufferCopy in_cp[2] = {
            { nl->io_off_embed, nl->off_res, batch_hid_bytes },
            { nl->io_off_slot_tab, nl->off_slot_tab, sizeof(nl->slot_of) }
        };
        record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 2, in_cp);
    } else {
        VkBufferCopy emb_cp = { nl->io_off_embed, nl->off_res, batch_hid_bytes };
        record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &emb_cp);
    }
    barrier(g);

    int nm = 0, ne = 0, na = 0, has_y = 0, active_layers = 0;
    for (int i = 0; i < NLF_LAYERS; ++i) {
        char kind = nl->schedule[i];
        if (nl->ss_skip[i]) {
            if (kind == 'M') nm++;
            else if (kind == 'A') na++;
            else ne++;
            continue;
        }
        active_layers++;
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->gamma[i], nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, uT);
        barrier(g);
        has_y = 0;

        if (kind == 'M') {
            int m = nm++;
            uint32_t n_hid = uT * NLF_HIDDEN;
            uint32_t n_inn = uT * NLF_INNER;
            /* LoRA_A MUST read unquantized ws_x before FAKE_FP8 modifies ws_x in place. */
            nl_dispatch_gemm(g, nl->ss_mamba[m][0], 0, 0, nl->ws_x, nl->ws_lora_low, 0,
                             NLF_SS_RANK, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_x, nl->e4, 0, 0, 0, n_hid,
                           nl_f2u(nl->mamba[m].in_scale), 0, NLF_OP_FAKE_FP8, (n_hid + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].in_w, 0, nl->mamba[m].in_lut,
                             nl->ws_x, nl->ws_proj, 0, NLF_PROJECTED, NLF_HIDDEN, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->ss_mamba[m][1], 0, 0, nl->ws_lora_low, nl->ws_proj, 0,
                             NLF_PROJECTED, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            VkBufferCopy scp = { (VkDeviceSize)m * nl->st_layer_sz, (VkDeviceSize)m * nl->st_layer_sz, nl->st_layer_sz };
            record_buffer_copy(g, &g->evidence.local_recorded, nl->state_buf.buf, nl->snap_buf.buf, 1, &scp);
            barrier(g);
            Addr s_hist = nl->snap_buf.addr + (VkDeviceSize)m * nl->st_layer_sz;
            Addr s_ssm  = s_hist + nl->st_hist_sz;
            nl_dispatch_op(g, nl->ws_proj, s_hist, nl->mamba[m].taps,
                           nl->mamba[m].bias, nl->ws_conv, NLF_CHANNELS, uT, 0,
                           NLF_OP_MAMBA_CONV, (NLF_CHANNELS + 127u) / 128u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_proj, nl->ws_conv, s_ssm,
                           nl->mamba[m].params, nl->ws_inner, NLF_INNER, uT, 0,
                           NLF_OP_MAMBA_SSM, 1024u);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->mamba[m].gamma, 0, 0, 0,
                           NLF_INNER, 0, 0, NLF_OP_GROUP_NORM, 8u * uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->ss_mamba[m][2], 0, 0, nl->ws_inner, nl->ws_lora_low, 0,
                             NLF_SS_RANK, NLF_INNER, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->e4, 0, 0, 0, n_inn,
                           nl_f2u(nl->mamba[m].out_scale), 0, NLF_OP_FAKE_FP8, (n_inn + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].out_w, 0, nl->mamba[m].out_lut,
                             nl->ws_inner, nl->ws_y, 0, NLF_HIDDEN, NLF_INNER, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->ss_mamba[m][3], 0, 0, nl->ws_lora_low, nl->ws_y, 0,
                             NLF_HIDDEN, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            barrier(g);
            has_y = 1;
        } else if (kind == 'A') {
            int a = na++;
            VkDeviceSize low_stride = (VkDeviceSize)T * NLF_SS_RANK * 4;
            Addr low_q = nl->ws_lora_low;
            Addr low_k = low_q + low_stride;
            Addr low_v = low_k + low_stride;
            nl_dispatch_gemm(g, nl->attn[a].q, 0, 0, nl->ws_x, nl->ws_q, 0, NLF_QWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].k, 0, 0, nl->ws_x, nl->ws_k, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].v, 0, 0, nl->ws_x, nl->ws_v, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][0], 0, 0, nl->ws_x, low_q, 0, NLF_SS_RANK, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][2], 0, 0, nl->ws_x, low_k, 0, NLF_SS_RANK, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][4], 0, 0, nl->ws_x, low_v, 0, NLF_SS_RANK, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->ss_attn[a][1], 0, 0, low_q, nl->ws_q, 0, NLF_QWIDTH, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][3], 0, 0, low_k, nl->ws_k, 0, NLF_KVWIDTH, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][5], 0, 0, low_v, nl->ws_v, 0, NLF_KVWIDTH, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            barrier(g);
            uint32_t k_u32_off = (uint32_t)pos0 * 128u;
            uint32_t v_u32_off = k_u32_off + 64u;
            nl_dispatch_op2d(g, nl->ws_k, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].k_scale), k_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            nl_dispatch_op2d(g, nl->ws_v, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].v_scale), v_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            barrier(g);
            /* Full bidirectional 8-token suffix attention over [0 .. pos0 + 7]. */
            nl_dispatch_op2d(g, nl->ws_q, nl->attn[a].kv, nl->attn[a].kv_luts, nl->ws_att,
                             (Addr)0xffffffffu, (uint32_t)(pos0 + T), (uint32_t)pos0,
                             0xffffffffu, NLF_OP_ATTN_MASK, 32u, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->attn[a].o, 0, 0, nl->ws_att, nl->ws_y, 0, NLF_HIDDEN, NLF_QWIDTH, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->ss_attn[a][6], 0, 0, nl->ws_att, nl->ws_lora_low, 0, NLF_SS_RANK, NLF_QWIDTH, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->ss_attn[a][7], 0, 0, nl->ws_lora_low, nl->ws_y, 0, NLF_HIDDEN, NLF_SS_RANK, 2u, 0u, 2.0f, 1.0f, uT);
            barrier(g);
            has_y = 1;
        } else {
            int e = ne++;
            nl_xfer_prepare(g);
            nl_dispatch_gemm(g, nl->moe[e].gate, 0, 0, nl->ws_x, nl->ws_gate, 0,
                             NLF_EXPERTS, NLF_HIDDEN, 3u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            if (gpu_draft_on && hot_cnt[e] >= NLF_TOPK) {
                /* Zero-sync all-GPU resident draft MoE: no D2H, no CPU cold call, no command-buffer split. */
                Addr stab_e = nl->ws_slot_tab + (VkDeviceSize)e * NLF_EXPERTS * 4;
                nl_dispatch_op(g, nl->ws_gate, nl->moe[e].corr, nl->ws_ids, nl->ws_meta, stab_e,
                               NLF_EXPERTS, 1u, 0u, NLF_OP_MOE_SHARED_SELECT, 1u);
                barrier(g);
                nl_dispatch_gemm(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                                 nl->ws_x, nl->ws_up, 0, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f, uT);
                for (int k = 0; k < NLF_TOPK; ++k) {
                    Addr maddr = nl->ws_meta + (VkDeviceSize)(k * T) * 8;
                    Addr up_dst = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)(k * T) * NLF_EXPAND) * 4;
                    nl_dispatch_gemm_ex(g, nl->ec_buf.addr, nl->ws_ids, 0,
                                        nl->ws_x, up_dst, maddr, NLF_EXPAND, NLF_HIDDEN,
                                        0u, 3u | 8u, 1.0f, 0.0f, uT, (uint32_t)k);
                }
                barrier(g);
                nl_dispatch_gemm(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                                 nl->ws_up, nl->ws_y, 0, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f, uT);
                barrier(g);
                for (int k = 0; k < NLF_TOPK; ++k) {
                    Addr maddr = nl->ws_meta + (VkDeviceSize)(k * T) * 8;
                    Addr up_src = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)(k * T) * NLF_EXPAND) * 4;
                    nl_dispatch_gemm_ex(g, nl->ec_buf.addr, nl->ws_ids, 0,
                                        up_src, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND,
                                        0u, 4u | 8u, 1.0f, 1.0f, uT, 8u | (uint32_t)k);
                    barrier(g);
                }
                g->evidence.cache_hits += (uint64_t)(NLF_TOPK * T);
                g->evidence.cache_uses += (uint64_t)(NLF_TOPK * T);
                has_y = 1;
                continue;
            }
            nl_dispatch_op(g, nl->ws_gate, nl->moe[e].corr, nl->ws_ids, nl->ws_meta, nl->ws_w,
                           NLF_EXPERTS, 0, 0, NLF_OP_MOE_SHARED_SELECT, 1u);
            barrier(g);
            VkBufferCopy rcp[3] = {
                { nl->off_x, nl->io_off_x, batch_hid_bytes },
                { nl->off_ids, nl->io_off_ids, (VkDeviceSize)NLF_TOPK * 4 },
                { nl->off_w, nl->io_off_w, (VkDeviceSize)NLF_TOPK * T * 4 }
            };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 3, rcp);
            VkMemoryBarrier hmb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT
            };
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hmb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

            uint32_t rids[NLF_TOPK];
            float rws[NLF_TOPK * NLF_TREE_MAX];
            memcpy(rids, nl->io_buf.map + nl->io_off_ids, sizeof(rids));
            memcpy(rws, nl->io_buf.map + nl->io_off_w, sizeof(rws));

            int hot_k[NLF_TOPK], hot_sl[NLF_TOPK], n_hot = 0;
            int cold_tok[NLF_TOPK * NLF_TREE_MAX], cold_ex[NLF_TOPK * NLF_TREE_MAX];
            float cold_w[NLF_TOPK * NLF_TREE_MAX];
            int n_cold_uses = 0;
            for (int k = 0; k < NLF_TOPK; ++k) {
                int id = (int)rids[k];
                if (id < 0 || id >= NLF_EXPERTS) {
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning SoloSpec draft router invalid expert");
                    goto out;
                }
                int sl = nl->slot_of[e][id];
                if (sl >= 0) {
                    hot_k[n_hot] = k;
                    hot_sl[n_hot] = sl;
                    n_hot++;
                    g->evidence.cache_hits += (uint64_t)T;
                } else {
                    for (int t = 0; t < T; ++t) {
                        float wv = rws[k * T + t];
                        if (!isfinite(wv)) {
                            ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning SoloSpec draft router nonfinite weight");
                            goto out;
                        }
                        cold_tok[n_cold_uses] = t;
                        cold_ex[n_cold_uses] = id;
                        cold_w[n_cold_uses] = wv;
                        n_cold_uses++;
                    }
                }
                g->evidence.cache_uses += (uint64_t)T;
            }

            if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            /* Shared + up to 6*8 routed rows = 118,784 floats <= ws_up capacity (237,568). */
            nl_dispatch_gemm(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                             nl->ws_x, nl->ws_up, 0, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f, uT);
            for (int a = 0; a < n_hot; ++a) {
                int k = hot_k[a], sl = hot_sl[a];
                Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                Addr maddr = nl->ws_meta + (VkDeviceSize)(k * T) * 8;
                Addr up_dst = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)(a * T) * NLF_EXPAND) * 4;
                nl_dispatch_gemm(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                 nl->ws_x, up_dst, maddr, NLF_EXPAND, NLF_HIDDEN, 0u, 3u, 1.0f, 0.0f, uT);
            }
            barrier(g);
            nl_dispatch_gemm(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                             nl->ws_up, nl->ws_y, 0, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            for (int a = 0; a < n_hot; ++a) {
                int k = hot_k[a], sl = hot_sl[a];
                Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                Addr maddr = nl->ws_meta + (VkDeviceSize)(k * T) * 8;
                Addr up_src = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)(a * T) * NLF_EXPAND) * 4;
                nl_dispatch_gemm(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                 up_src, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND, 0u, 4u, 1.0f, 1.0f, uT);
                barrier(g);
            }

            if (n_cold_uses > 0) {
                if (!eval_cold_batch) {
                    ret = op_error(err, errn, GPU_PROBE_ARGUMENT, "missing CPU batch cold-expert evaluator");
                    goto out;
                }
                if (nl_submit_async(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                if (nl->async_cmd_on) {
                    VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                    VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                    nl->prev_in_flight = 1;
                }
                const float *host_x = (const float *)(nl->io_buf.map + nl->io_off_x);
                float *host_cold = (float *)(nl->io_buf.map + nl->io_off_cold);
                int crc = eval_cold_batch(cold_ud, e, host_x, T, cold_tok, cold_ex, cold_w, n_cold_uses, host_cold);
                if (!nl->async_cmd_on) {
                    int wrc = nl_wait_async(g, err, errn);
                    if (wrc != GPU_PROBE_OK) { ret = wrc; goto out; }
                }
                if (crc != 0) {
                    nl_drain_async(g);
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning SoloSpec draft cold-expert evaluation failed");
                    goto out;
                }
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                    nl_drain_async(g);
                    ret = GPU_PROBE_SUBMISSION;
                    goto out;
                }
                VkBufferCopy ccp = { nl->io_off_cold, nl->off_cold, batch_hid_bytes };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &ccp);
                barrier(g);
                uint32_t n_hid = uT * NLF_HIDDEN;
                nl_dispatch_op(g, nl->ws_y, nl->ws_cold, 0, 0, 0, n_hid, 0, 0,
                               NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
                barrier(g);
            }
            has_y = 1;
        }
    }

    /* Final RMSNorm on draft rows 1..7 + lm_head(7) + GPU top-20 log_softmax (mask=18). */
    const uint32_t n_draft = (uint32_t)(T - 1);
    nl_dispatch_op(g, nl->ws_res + row_bytes, has_y ? (nl->ws_y + row_bytes) : 0,
                   nl->final_gamma, nl->ws_x, 0, NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, n_draft);
    barrier(g);
    nl_dispatch_gemm(g, nl->head_v, nl->head_s, nl->head_l,
                     nl->ws_x, nl->ws_logits, 0, NLF_VOCAB, NLF_HIDDEN, 0u, 0u, 1.0f, 0.0f, n_draft);
    barrier(g);
    nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_topk_part, 0, NLF_VOCAB,
                     18u, 20u, NLF_OP_TOPK_LSE_PART, 64u, n_draft);
    barrier(g);
    nl_dispatch_op(g, nl->ws_topk_part, 0, 0, nl->ws_topk_out, 0, 64u, 1u, 20u,
                   NLF_OP_TOPK_LSE_MERGE, n_draft);
    barrier(g);
    VkBufferCopy out_cp[2] = {
        { nl->off_x, nl->io_off_draft_hid, (VkDeviceSize)n_draft * row_bytes },
        { nl->off_topk_out, nl->io_off_topk_out, (VkDeviceSize)n_draft * 40u * 4u }
    };
    record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 2, out_cp);
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

    memcpy(out_hidden7, nl->io_buf.map + nl->io_off_draft_hid, (size_t)n_draft * (size_t)row_bytes);
    const uint32_t *tk = (const uint32_t *)(nl->io_buf.map + nl->io_off_topk_out);
    for (int d = 0; d < T - 1; ++d) {
        const uint32_t *row = tk + (size_t)d * 40u;
        for (int k = 0; k < 20; ++k) {
            uint32_t id = row[2 * k];
            float lp;
            memcpy(&lp, &row[2 * k + 1], 4);
            if (id >= (uint32_t)NLF_VOCAB || !isfinite(lp)) {
                ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning SoloSpec draft nonfinite logits");
                goto out;
            }
            out_top20_ids[d * 20 + k] = (int)id;
            out_top20_lp[d * 20 + k] = lp;
        }
    }
    g->evidence.head_served += n_draft;
    g->evidence.layer_calls += (uint64_t)active_layers * (uint64_t)T;
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_solospec_verify_tree(Gpu *g, const float *embed_rows, int pos0,
                                     int n_nodes, const int *parents, int mask_chat,
                                     int *out_best_ids, float *out_logits,
                                     int *out_top8_ids, float *out_top8_vals,
                                     gpu_nl_cold_experts_batch_fn eval_cold_batch, void *cold_ud,
                                     char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || !g->nl->ss_ready || !embed_rows || !parents ||
        (!out_best_ids && !out_logits) || !out_top8_ids || !out_top8_vals ||
        n_nodes < 2 || n_nodes > NLF_TREE_MAX ||
        pos0 <= 0 || pos0 + n_nodes > g->nl->context ||
        parents[0] != -1 || g->nl->verify_T || g->nl->tree_verify_active)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning SoloSpec tree verify arguments");

    uint32_t mask_lo = 0u, mask_hi = 0u;
    int depth[NLF_TREE_MAX] = {0};
    int max_depth = 0;
    for (int t = 0; t < n_nodes; ++t) {
        if (t > 0 && (parents[t] < 0 || parents[t] >= t))
            return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning SoloSpec tree parent topology");
        if (t > 0) {
            depth[t] = depth[parents[t]] + 1;
            if (depth[t] > max_depth) max_depth = depth[t];
        }
        uint32_t m8 = 0u;
        for (int u = t; u >= 0; u = parents[u]) m8 |= (1u << u);
        if (t < 4) mask_lo |= (m8 << (t * 8));
        else mask_hi |= (m8 << ((t - 4) * 8));
    }

    GpuNLFull *nl = g->nl;
    nl_maybe_decay_freq(nl);
    const int T = n_nodes;
    const uint32_t uT = (uint32_t)T;
    const VkDeviceSize row_bytes = (VkDeviceSize)NLF_HIDDEN * 4;
    const VkDeviceSize batch_hid_bytes = (VkDeviceSize)T * row_bytes;
    memcpy(nl->io_buf.map + nl->io_off_embed, embed_rows, (size_t)batch_hid_bytes);

    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    if (nl->need_reset) {
        vkCmdFillBuffer(g->cmd, nl->state_buf.buf, 0, nl->state_buf.size, 0u);
        nl->need_reset = 0;
    }
    VkBufferCopy emb_cp = { nl->io_off_embed, nl->off_res, batch_hid_bytes };
    record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &emb_cp);
    barrier(g);

    int nm = 0, ne = 0, na = 0, has_y = 0, full_evicts = 0;
    const int full_evict_cap = 1;

    for (int i = 0; i < NLF_LAYERS; ++i) {
        nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0, nl->gamma[i], nl->ws_x, 0,
                       NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, uT);
        barrier(g);
        has_y = 0;

        char kind = nl->schedule[i];
        if (kind == 'M') {
            int m = nm++;
            uint32_t n_hid = uT * NLF_HIDDEN;
            uint32_t n_inn = uT * NLF_INNER;
            nl_dispatch_op(g, nl->ws_x, nl->e4, 0, 0, 0, n_hid,
                           nl_f2u(nl->mamba[m].in_scale), 0, NLF_OP_FAKE_FP8, (n_hid + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].in_w, 0, nl->mamba[m].in_lut,
                             nl->ws_x, nl->ws_proj, 0, NLF_PROJECTED, NLF_HIDDEN, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            for (int d = 0; d <= max_depth; ++d) {
                if (d == 0) {
                    VkDeviceSize dst_off = (VkDeviceSize)m * nl->st_layer_sz;
                    VkBufferCopy cp = { (VkDeviceSize)m * nl->st_layer_sz, dst_off, nl->st_layer_sz };
                    record_buffer_copy(g, &g->evidence.local_recorded, nl->state_buf.buf, nl->snap_buf.buf, 1, &cp);
                } else {
                    VkBufferCopy cps[NLF_TREE_MAX];
                    uint32_t nc = 0;
                    for (int t = 1; t < T; ++t) {
                        if (depth[t] != d) continue;
                        VkDeviceSize src_off = (VkDeviceSize)parents[t] * nl->state_bytes + (VkDeviceSize)m * nl->st_layer_sz;
                        VkDeviceSize dst_off = (VkDeviceSize)t * nl->state_bytes + (VkDeviceSize)m * nl->st_layer_sz;
                        cps[nc++] = (VkBufferCopy){ src_off, dst_off, nl->st_layer_sz };
                    }
                    if (nc > 0)
                        record_buffer_copy(g, &g->evidence.local_recorded, nl->snap_buf.buf, nl->snap_buf.buf, nc, cps);
                }
                barrier(g);
                for (int t = 0; t < T; ++t) {
                    if (depth[t] != d) continue;
                    VkDeviceSize dst_off = (VkDeviceSize)t * nl->state_bytes + (VkDeviceSize)m * nl->st_layer_sz;
                    Addr proj_t = nl->ws_proj + (VkDeviceSize)t * NLF_PROJECTED * 4;
                    Addr conv_t = nl->ws_conv + (VkDeviceSize)t * NLF_CHANNELS * 4;
                    Addr s_hist = nl->snap_buf.addr + dst_off;
                    nl_dispatch_op(g, proj_t, s_hist, nl->mamba[m].taps,
                                   nl->mamba[m].bias, conv_t, NLF_CHANNELS, 1u, 0,
                                   NLF_OP_MAMBA_CONV, (NLF_CHANNELS + 127u) / 128u);
                }
                barrier(g);
                for (int t = 0; t < T; ++t) {
                    if (depth[t] != d) continue;
                    VkDeviceSize dst_off = (VkDeviceSize)t * nl->state_bytes + (VkDeviceSize)m * nl->st_layer_sz;
                    Addr proj_t = nl->ws_proj + (VkDeviceSize)t * NLF_PROJECTED * 4;
                    Addr conv_t = nl->ws_conv + (VkDeviceSize)t * NLF_CHANNELS * 4;
                    Addr inn_t  = nl->ws_inner + (VkDeviceSize)t * NLF_INNER * 4;
                    Addr s_ssm  = nl->snap_buf.addr + dst_off + nl->st_hist_sz;
                    nl_dispatch_op(g, proj_t, conv_t, s_ssm,
                                   nl->mamba[m].params, inn_t, NLF_INNER, 1u, 0,
                                   NLF_OP_MAMBA_SSM, 1024u);
                }
                barrier(g);
            }
            nl_dispatch_op(g, nl->ws_inner, nl->mamba[m].gamma, 0, 0, 0,
                           NLF_INNER, 0, 0, NLF_OP_GROUP_NORM, 8u * uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_inner, nl->e4, 0, 0, 0, n_inn,
                           nl_f2u(nl->mamba[m].out_scale), 0, NLF_OP_FAKE_FP8, (n_inn + 127u) / 128u);
            barrier(g);
            nl_dispatch_gemm(g, nl->mamba[m].out_w, 0, nl->mamba[m].out_lut,
                             nl->ws_inner, nl->ws_y, 0, NLF_HIDDEN, NLF_INNER, 1u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            has_y = 1;
        } else if (kind == 'A') {
            int a = na++;
            nl_dispatch_gemm(g, nl->attn[a].q, 0, 0, nl->ws_x, nl->ws_q, 0, NLF_QWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].k, 0, 0, nl->ws_x, nl->ws_k, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            nl_dispatch_gemm(g, nl->attn[a].v, 0, 0, nl->ws_x, nl->ws_v, 0, NLF_KVWIDTH, NLF_HIDDEN, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            uint32_t k_u32_off = (uint32_t)pos0 * 128u;
            uint32_t v_u32_off = k_u32_off + 64u;
            nl_dispatch_op2d(g, nl->ws_k, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].k_scale), k_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            nl_dispatch_op2d(g, nl->ws_v, nl->e4, nl->attn[a].kv, 0, 0, NLF_KVWIDTH,
                             nl_f2u(nl->attn[a].v_scale), v_u32_off, NLF_OP_QUANT_KV, 2u, uT);
            barrier(g);
            nl_dispatch_op2d(g, nl->ws_q, nl->attn[a].kv, nl->attn[a].kv_luts, nl->ws_att,
                             (Addr)mask_hi, (uint32_t)(pos0 + T), (uint32_t)pos0,
                             mask_lo, NLF_OP_ATTN_MASK, 32u, uT);
            barrier(g);
            nl_dispatch_gemm(g, nl->attn[a].o, 0, 0, nl->ws_att, nl->ws_y, 0, NLF_HIDDEN, NLF_QWIDTH, 2u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            has_y = 1;
        } else {
            int e = ne++;
            nl_xfer_prepare(g);
            VkDeviceSize route_bytes = (VkDeviceSize)T * NLF_TOPK * 4;
            nl_dispatch_gemm(g, nl->moe[e].gate, 0, 0, nl->ws_x, nl->ws_gate, 0,
                             NLF_EXPERTS, NLF_HIDDEN, 3u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            nl_dispatch_op(g, nl->ws_gate, nl->moe[e].corr, nl->ws_ids, nl->ws_w, 0,
                           NLF_EXPERTS, 0, 0, NLF_OP_MOE_SELECT, uT);
            barrier(g);
            VkBufferCopy rcp[3] = {
                { nl->off_x, nl->io_off_x, batch_hid_bytes },
                { nl->off_ids, nl->io_off_ids, route_bytes },
                { nl->off_w, nl->io_off_w, route_bytes }
            };
            record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 3, rcp);
            VkMemoryBarrier hmb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT
            };
            vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &hmb, 0, NULL, 0, NULL);
            if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

            uint32_t rids[NLF_TREE_MAX * NLF_TOPK];
            float rws[NLF_TREE_MAX * NLF_TOPK];
            memcpy(rids, nl->io_buf.map + nl->io_off_ids, (size_t)route_bytes);
            memcpy(rws, nl->io_buf.map + nl->io_off_w, (size_t)route_bytes);

            int ex_cnt[NLF_EXPERTS] = {0};
            for (int t = 0; t < T; ++t) {
                uint64_t clk = nl->step_clock + (uint64_t)(t + 1);
                for (int k = 0; k < NLF_TOPK; ++k) {
                    int idx = t * NLF_TOPK + k;
                    int id = (int)rids[idx];
                    if (id < 0 || id >= NLF_EXPERTS || !isfinite(rws[idx])) {
                        ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning tree verify router invalid expert");
                        goto out;
                    }
                    nl->freq[e][id]++;
                    ex_cnt[id]++;
                    int sl = nl->slot_of[e][id];
                    if (sl >= 0) nl->last_use[sl] = clk;
                }
            }
            uint64_t end_clk = nl->step_clock + (uint64_t)T;

            int promo_sl = -1, promo_id = -1;
            int n_promo = 0;
            if (nl->n_slots > 0 && nl->promo_cap > 0) {
                int best_id = -1, best_c = 0;
                uint32_t best_f = 0;
                for (int id = 0; id < NLF_EXPERTS; ++id) {
                    if (!ex_cnt[id] || nl->slot_of[e][id] >= 0) continue;
                    if (ex_cnt[id] > best_c || (ex_cnt[id] == best_c && nl->freq[e][id] > best_f)) {
                        best_c = ex_cnt[id];
                        best_f = nl->freq[e][id];
                        best_id = id;
                    }
                }
                if (best_id >= 0) {
                    int victim = -1;
                    if (nl->used_slots < nl->n_slots) {
                        victim = nl->used_slots++;
                    } else if (!nl->ec_pol || full_evicts < full_evict_cap) {
                        uint32_t min_f = UINT32_MAX;
                        uint64_t min_t = UINT64_MAX;
                        for (int s = 0; s < nl->n_slots; ++s) {
                            int ol = nl->owner_l[s], oe = nl->owner_e[s];
                            if (nl_slot_pending(nl, s)) continue;
                            if (ol == e && ex_cnt[oe] > 0) continue;
                            uint32_t sf = nl->freq[ol][oe];
                            if (sf < min_f || (sf == min_f && nl->last_use[s] < min_t)) {
                                min_f = sf; min_t = nl->last_use[s]; victim = s;
                            }
                        }
                        int admit = 0;
                        if (victim >= 0) {
                            admit = nl->ec_pol
                                ? (best_f >= min_f + 3u)
                                : (best_f > min_f || (best_f >= 2u && end_clk > min_t + 64u));
                        }
                        if (!admit) victim = -1;
                        if (victim >= 0) {
                            nl->slot_of[nl->owner_l[victim]][nl->owner_e[victim]] = -1;
                            full_evicts++;
                        }
                    }
                    if (victim >= 0) {
                        nl->owner_l[victim] = e;
                        nl->owner_e[victim] = best_id;
                        nl->last_use[victim] = end_clk;
                        if (g->uma && nl_buf_coherent(g, &nl->ec_buf)) nl->slot_of[e][best_id] = victim;
                        else nl_promo_reserve(nl, e, best_id, victim);
                        promo_id = best_id;
                        promo_sl = victim;
                        n_promo = 1;
                        g->evidence.promotions++;
                        g->evidence.cache_used = nl->used_slots;
                        if (g->uma && nl_buf_coherent(g, &nl->ec_buf)) {
                            nl_pack_expert_parallel(nl->ec_buf.map + (size_t)victim * NLF_EX_SLOT_BYTES, nl, e, best_id);
                            if (g->traffic) g->upload_requested += (VkDeviceSize)NLF_EX_SLOT_BYTES;
                            n_promo = 0;
                        } else {
                            int src = nl_xfer_stage_ready(g, err, errn);
                            if (src != GPU_PROBE_OK) { ret = src; goto out; }
                            nl_pack_expert_parallel(nl_promo_map(g, nl), nl, e, best_id);
                        }
                    }
                }
            }

            int hit_start[NLF_EXPERTS], hit_fill[NLF_EXPERTS], hit_cnt[NLF_EXPERTS] = {0};
            int active_ex[NLF_EXPERTS], active_sl[NLF_EXPERTS], n_active = 0, n_hit_uses = 0;
            int promo_e_one[1] = { promo_id }, promo_sl_one[1] = { promo_sl };
            for (int id = 0; id < NLF_EXPERTS; ++id) {
                if (!ex_cnt[id]) continue;
                int sl = nl_slot_visible(nl, e, id, n_promo ? promo_e_one : NULL, n_promo ? promo_sl_one : NULL, n_promo);
                if (sl >= 0) {
                    active_ex[n_active] = id;
                    active_sl[n_active] = sl;
                    n_active++;
                    hit_start[id] = hit_fill[id] = n_hit_uses;
                    hit_cnt[id] = ex_cnt[id];
                    n_hit_uses += ex_cnt[id];
                }
            }

            uint32_t *host_meta = (uint32_t *)(nl->io_buf.map + nl->io_off_meta);
            int cold_tok[NLF_TREE_MAX * NLF_TOPK], cold_ex[NLF_TREE_MAX * NLF_TOPK];
            float cold_w[NLF_TREE_MAX * NLF_TOPK];
            int n_cold_uses = 0;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < NLF_TOPK; ++k) {
                    int idx = t * NLF_TOPK + k;
                    int id = (int)rids[idx];
                    float wv = rws[idx];
                    if (nl_slot_visible(nl, e, id, n_promo ? promo_e_one : NULL, n_promo ? promo_sl_one : NULL, n_promo) >= 0) {
                        int p = hit_fill[id]++;
                        host_meta[2 * p] = (uint32_t)t;
                        host_meta[2 * p + 1] = nl_f2u(wv);
                        g->evidence.cache_hits++;
                    } else {
                        cold_tok[n_cold_uses] = t;
                        cold_ex[n_cold_uses] = id;
                        cold_w[n_cold_uses] = wv;
                        n_cold_uses++;
                    }
                    g->evidence.cache_uses++;
                }
            }

            int xfer_fallback = 0;
            if (n_promo > 0) {
                VkBufferCopy pcp = { nl_promo_ring_off(g, nl), (VkDeviceSize)promo_sl * NLF_EX_SLOT_BYTES, NLF_EX_SLOT_BYTES };
                int xr = nl_xfer_submit(g, nl, &pcp, 1, err, errn);
                if (xr != GPU_PROBE_OK && xr != 1) { ret = xr; goto out; }
                xfer_fallback = xr == 1;
                if (xfer_fallback) {
                    nl->slot_of[e][promo_id] = promo_sl;
                    nl->promo_pend_n = 0;
                }
            }
            if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            int need_bar = 0;
            if (n_promo > 0 && xfer_fallback) {
                VkBufferCopy pcp = { 0, (VkDeviceSize)promo_sl * NLF_EX_SLOT_BYTES, NLF_EX_SLOT_BYTES };
                record_buffer_copy(g, &g->evidence.staged_recorded, nl->promo_stage.buf, nl->ec_buf.buf, 1, &pcp);
                need_bar = 1;
            }
            if (n_hit_uses > 0) {
                VkBufferCopy mcp = { nl->io_off_meta, nl->off_meta, (VkDeviceSize)n_hit_uses * 8 };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &mcp);
                need_bar = 1;
            }
            if (need_bar) barrier(g);

            nl_dispatch_gemm(g, nl->moe[e].sh_up_v, nl->moe[e].sh_up_s, nl->moe[e].sh_up_l,
                             nl->ws_x, nl->ws_up, 0, NLF_SHARED, NLF_HIDDEN, 0u, 1u, 1.0f, 0.0f, uT);
            for (int a = 0; a < n_active; ++a) {
                int id = active_ex[a], sl = active_sl[a];
                uint32_t cnt = (uint32_t)hit_cnt[id];
                Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                Addr up_dst = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)hit_start[id] * NLF_EXPAND) * 4;
                nl_dispatch_gemm(g, base, base + NLF_EX_OFF_UP_S, base + NLF_EX_OFF_UP_L,
                                 nl->ws_x, up_dst, maddr, NLF_EXPAND, NLF_HIDDEN, 0u, 3u, 1.0f, 0.0f, cnt);
            }
            barrier(g);
            nl_dispatch_gemm(g, nl->moe[e].sh_dn_v, nl->moe[e].sh_dn_s, nl->moe[e].sh_dn_l,
                             nl->ws_up, nl->ws_y, 0, NLF_HIDDEN, NLF_SHARED, 0u, 0u, 1.0f, 0.0f, uT);
            barrier(g);
            for (int a = 0; a < n_active; ++a) {
                int id = active_ex[a], sl = active_sl[a];
                uint32_t cnt = (uint32_t)hit_cnt[id];
                Addr base = nl->ec_buf.addr + (VkDeviceSize)sl * NLF_EX_SLOT_BYTES;
                Addr maddr = nl->ws_meta + (VkDeviceSize)hit_start[id] * 8;
                Addr up_src = nl->ws_up + ((VkDeviceSize)T * NLF_SHARED + (VkDeviceSize)hit_start[id] * NLF_EXPAND) * 4;
                nl_dispatch_gemm(g, base + NLF_EX_OFF_DN_V, base + NLF_EX_OFF_DN_S, base + NLF_EX_OFF_DN_L,
                                 up_src, nl->ws_y, maddr, NLF_HIDDEN, NLF_EXPAND, 0u, 4u, 1.0f, 1.0f, cnt);
                barrier(g);
            }

            if (n_cold_uses > 0) {
                if (!eval_cold_batch) {
                    ret = op_error(err, errn, GPU_PROBE_ARGUMENT, "missing CPU batch cold-expert evaluator");
                    goto out;
                }
                if (nl_submit_async(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                if (nl->async_cmd_on) {
                    VkCommandBuffer tc = g->cmd; g->cmd = nl->aux_cmd; nl->aux_cmd = tc;
                    VkFence tf = g->fence; g->fence = nl->aux_fence; nl->aux_fence = tf;
                    nl->prev_in_flight = 1;
                }
                const float *host_x = (const float *)(nl->io_buf.map + nl->io_off_x);
                float *host_cold = (float *)(nl->io_buf.map + nl->io_off_cold);
                int crc = eval_cold_batch(cold_ud, e, host_x, T, cold_tok, cold_ex, cold_w, n_cold_uses, host_cold);
                if (!nl->async_cmd_on) {
                    int wrc = nl_wait_async(g, err, errn);
                    if (wrc != GPU_PROBE_OK) { ret = wrc; goto out; }
                }
                if (crc != 0) {
                    nl_drain_async(g);
                    ret = op_error(err, errn, GPU_PROBE_BAD_OUTPUT, "Lightning tree verify cold-expert evaluation failed");
                    goto out;
                }
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) {
                    nl_drain_async(g);
                    ret = GPU_PROBE_SUBMISSION;
                    goto out;
                }
                VkBufferCopy ccp = { nl->io_off_cold, nl->off_cold, batch_hid_bytes };
                record_io_copy(g, 1, nl->io_buf.buf, nl->ws_buf.buf, 1, &ccp);
                barrier(g);
                uint32_t n_hid = uT * NLF_HIDDEN;
                nl_dispatch_op(g, nl->ws_y, nl->ws_cold, 0, 0, 0, n_hid, 0, 0,
                               NLF_OP_ADD_INPLACE, (n_hid + 127u) / 128u);
                barrier(g);
            }
            has_y = 1;
        }
    }

    nl_dispatch_op(g, nl->ws_res, has_y ? nl->ws_y : 0,
                   nl->final_gamma, nl->ws_x, 0, NLF_HIDDEN, 0, 0, NLF_OP_RMSNORM, uT);
    barrier(g);
    nl_dispatch_gemm(g, nl->head_v, nl->head_s, nl->head_l,
                     nl->ws_x, nl->ws_logits, 0, NLF_VOCAB, NLF_HIDDEN, 0u, 0u, 1.0f, 0.0f, uT);
    barrier(g);
    if (!out_logits) {
        nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_pick_part, 0, NLF_VOCAB,
                         mask_chat ? 1000u : 0u, nl_argmax_extra(mask_chat), NLF_OP_ARGMAX, 64u, uT);
    }
    nl_dispatch_op2d(g, nl->ws_logits, 0, 0, nl->ws_topk_part, 0, NLF_VOCAB,
                     18u, 8u, NLF_OP_TOPK_LSE_PART, 64u, uT);
    barrier(g);
    if (!out_logits) {
        nl_dispatch_op(g, nl->ws_pick_part, 0, 0, nl->ws_pick_ids, 0, 64u, 0u, 0u,
                       NLF_OP_ARGMAX_MERGE, uT);
    }
    nl_dispatch_op(g, nl->ws_topk_part, 0, 0, nl->ws_topk_out, 0, 64u, 0u, 8u,
                   NLF_OP_TOPK_LSE_MERGE, uT);
    barrier(g);
    VkBufferCopy out_cp[2] = {
        out_logits
            ? (VkBufferCopy){ nl->off_logits, nl->io_off_logits, (VkDeviceSize)T * NLF_VOCAB * 4u }
            : (VkBufferCopy){ nl->off_pick_ids, nl->io_off_pick_ids, (VkDeviceSize)T * 4u },
        { nl->off_topk_out, nl->io_off_topk_out, (VkDeviceSize)T * 40u * 4u }
    };
    record_io_copy(g, 0, nl->ws_buf.buf, nl->io_buf.buf, 2, out_cp);
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

    if (out_logits) {
        memcpy(out_logits, nl->io_buf.map + nl->io_off_logits, (size_t)T * NLF_VOCAB * sizeof(float));
        if (out_best_ids) {
            for (int t = 0; t < T; ++t) out_best_ids[t] = 0;
        }
    } else if (out_best_ids) {
        uint32_t raw_ids[NLF_TREE_MAX];
        memcpy(raw_ids, nl->io_buf.map + nl->io_off_pick_ids, (size_t)T * sizeof(uint32_t));
        for (int t = 0; t < T; ++t)
            out_best_ids[t] = (raw_ids[t] == 0xfffffffeu) ? -2 : (raw_ids[t] == 0xffffffffu ? -1 : (int)raw_ids[t]);
    }

    const uint32_t *tk = (const uint32_t *)(nl->io_buf.map + nl->io_off_topk_out);
    for (int t = 0; t < T; ++t) {
        const uint32_t *row = tk + (size_t)t * 40u;
        for (int k = 0; k < 8; ++k) {
            uint32_t id = row[2 * k];
            float val;
            memcpy(&val, &row[2 * k + 1], 4);
            if (id >= (uint32_t)NLF_VOCAB || !isfinite(val)) {
                out_top8_ids[t * 8 + k] = -1;
                out_top8_vals[t * 8 + k] = -FLT_MAX;
            } else {
                out_top8_ids[t * 8 + k] = (int)id;
                out_top8_vals[t * 8 + k] = val;
            }
        }
    }
    nl->tree_verify_active = 1;
    g->evidence.head_served += (uint64_t)T;
    g->evidence.layer_calls += (uint64_t)NLF_LAYERS * (uint64_t)T;
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_solospec_commit_tree(Gpu *g, int pos0, const int *accepted_nodes, int n_keep,
                                     char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || !g->nl->ss_ready || !g->nl->tree_verify_active ||
        !accepted_nodes || n_keep < 1 || n_keep > NLF_TREE_MAX || accepted_nodes[0] != 0 ||
        pos0 <= 0 || pos0 + NLF_TREE_MAX > g->nl->context)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning SoloSpec tree commit arguments");
    for (int a = 1; a < n_keep; ++a) {
        if (accepted_nodes[a] <= accepted_nodes[a - 1] || accepted_nodes[a] >= NLF_TREE_MAX)
            return op_error(err, errn, GPU_PROBE_ARGUMENT, "non-ascending Lightning SoloSpec accepted path");
    }

    GpuNLFull *nl = g->nl;
    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    int last_node = accepted_nodes[n_keep - 1];
    VkBufferCopy scp = { (VkDeviceSize)last_node * nl->state_bytes, 0, nl->state_bytes };
    record_buffer_copy(g, &g->evidence.local_recorded, nl->snap_buf.buf, nl->state_buf.buf, 1, &scp);
    for (int a = 1; a < n_keep; ++a) {
        int src_idx = accepted_nodes[a];
        if (src_idx == a) continue;
        VkBufferCopy kcp[NLF_ATTNS];
        for (int l = 0; l < NLF_ATTNS; ++l) {
            VkDeviceSize lbase = (VkDeviceSize)l * nl->kv_layer_sz;
            kcp[l] = (VkBufferCopy){
                lbase + (VkDeviceSize)(pos0 + src_idx) * NLF_KV_TOK_BYTES,
                lbase + (VkDeviceSize)(pos0 + a) * NLF_KV_TOK_BYTES,
                NLF_KV_TOK_BYTES
            };
        }
        record_buffer_copy(g, &g->evidence.local_recorded, nl->kv_buf.buf, nl->kv_buf.buf, NLF_ATTNS, kcp);
        barrier(g);
    }
    barrier(g);
    if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }

    nl->tree_verify_active = 0;
    nl->step_clock += (uint64_t)n_keep;
    nl_xfer_publish(g, 1);
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_state_save(Gpu *g, int pos, void *mamba_dst, void *kv_dst, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || g->nl->need_reset ||
        pos <= 0 || pos > g->nl->context || !mamba_dst || !kv_dst ||
        g->nl->verify_T || g->nl->tree_verify_active)
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning GPU state save arguments");
    GpuNLFull *nl = g->nl;
    const VkDeviceSize expected_mamba = (VkDeviceSize)NLF_MAMBAS * ((VkDeviceSize)NLF_HISTORY + (VkDeviceSize)NLF_SSM) * 4u;
    if (nl->state_bytes != expected_mamba || nl->io_buf.size < (4u << 20))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "unexpected Lightning GPU state layout");

    nl_drain_async(g);
    nl_xfer_publish(g, 1);

    const VkDeviceSize chunk_max = (VkDeviceSize)4u << 20;
    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    /* 1. Stream 23 Mamba-2 recurrent + conv states through existing HOST_CACHED io_buf. */
    uint8_t *mdst = (uint8_t *)mamba_dst;
    for (VkDeviceSize off = 0; off < nl->state_bytes; off += chunk_max) {
        VkDeviceSize sz = nl->state_bytes - off;
        if (sz > chunk_max) sz = chunk_max;
        if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        VkBufferCopy cp = { off, 0, sz };
        record_io_copy(g, 0, nl->state_buf.buf, nl->io_buf.buf, 1, &cp);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT
        };
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        memcpy(mdst + (size_t)off, nl->io_buf.map, (size_t)sz);
    }

    /* 2. Copy the 6 FP8 attention KV prefixes [0 .. pos-1]. */
    const VkDeviceSize kv_row = (VkDeviceSize)pos * NLF_KV_TOK_BYTES;
    uint8_t *kdst = (uint8_t *)kv_dst;
    if ((VkDeviceSize)NLF_ATTNS * kv_row <= chunk_max) {
        if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        VkBufferCopy cps[NLF_ATTNS];
        for (int a = 0; a < NLF_ATTNS; ++a)
            cps[a] = (VkBufferCopy){ (VkDeviceSize)a * nl->kv_layer_sz, (VkDeviceSize)a * kv_row, kv_row };
        record_io_copy(g, 0, nl->kv_buf.buf, nl->io_buf.buf, NLF_ATTNS, cps);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT
        };
        vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        memcpy(kdst, nl->io_buf.map, (size_t)((VkDeviceSize)NLF_ATTNS * kv_row));
    } else {
        for (int a = 0; a < NLF_ATTNS; ++a) {
            VkDeviceSize lbase = (VkDeviceSize)a * nl->kv_layer_sz;
            uint8_t *ldst = kdst + (size_t)a * (size_t)kv_row;
            for (VkDeviceSize off = 0; off < kv_row; off += chunk_max) {
                VkDeviceSize sz = kv_row - off;
                if (sz > chunk_max) sz = chunk_max;
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                VkBufferCopy cp = { lbase + off, 0, sz };
                record_io_copy(g, 0, nl->kv_buf.buf, nl->io_buf.buf, 1, &cp);
                VkMemoryBarrier mb = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT
                };
                vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 1, &mb, 0, NULL, 0, NULL);
                if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                memcpy(ldst + (size_t)off, nl->io_buf.map, (size_t)sz);
            }
        }
    }
out:
    g->defer = saved_defer;
    return ret;
}

int gpu_nl_full_state_load(Gpu *g, int pos, const void *mamba_src, const void *kv_src, char *err, int errn) {
    if (err && errn > 0) err[0] = 0;
    if (!g || !g->nl || g->op_failed || pos < 0 || pos > g->nl->context ||
        (pos > 0 && (!mamba_src || !kv_src)))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "invalid Lightning GPU state load arguments");
    GpuNLFull *nl = g->nl;
    nl_drain_async(g);
    nl_xfer_publish(g, 1);
    nl->verify_T = 0;
    nl->tree_verify_active = 0;
    if (pos == 0) {
        nl->need_reset = 1;
        return GPU_PROBE_OK;
    }
    const VkDeviceSize expected_mamba = (VkDeviceSize)NLF_MAMBAS * ((VkDeviceSize)NLF_HISTORY + (VkDeviceSize)NLF_SSM) * 4u;
    if (nl->state_bytes != expected_mamba || nl->io_buf.size < (4u << 20))
        return op_error(err, errn, GPU_PROBE_ARGUMENT, "unexpected Lightning GPU state layout");

    nl->need_reset = 0;
    const VkDeviceSize chunk_max = (VkDeviceSize)4u << 20;
    int saved_defer = g->defer;
    g->defer = 1;
    int ret = GPU_PROBE_OK;

    const uint8_t *msrc = (const uint8_t *)mamba_src;
    for (VkDeviceSize off = 0; off < nl->state_bytes; off += chunk_max) {
        VkDeviceSize sz = nl->state_bytes - off;
        if (sz > chunk_max) sz = chunk_max;
        memcpy(nl->io_buf.map, msrc + (size_t)off, (size_t)sz);
        if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        VkBufferCopy cp = { 0, off, sz };
        record_io_copy(g, 1, nl->io_buf.buf, nl->state_buf.buf, 1, &cp);
        barrier(g);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    }

    const VkDeviceSize kv_row = (VkDeviceSize)pos * NLF_KV_TOK_BYTES;
    const uint8_t *ksrc = (const uint8_t *)kv_src;
    if ((VkDeviceSize)NLF_ATTNS * kv_row <= chunk_max) {
        memcpy(nl->io_buf.map, ksrc, (size_t)((VkDeviceSize)NLF_ATTNS * kv_row));
        if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
        VkBufferCopy cps[NLF_ATTNS];
        for (int a = 0; a < NLF_ATTNS; ++a)
            cps[a] = (VkBufferCopy){ (VkDeviceSize)a * kv_row, (VkDeviceSize)a * nl->kv_layer_sz, kv_row };
        record_io_copy(g, 1, nl->io_buf.buf, nl->kv_buf.buf, NLF_ATTNS, cps);
        barrier(g);
        if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
    } else {
        for (int a = 0; a < NLF_ATTNS; ++a) {
            VkDeviceSize lbase = (VkDeviceSize)a * nl->kv_layer_sz;
            const uint8_t *lsrc = ksrc + (size_t)a * (size_t)kv_row;
            for (VkDeviceSize off = 0; off < kv_row; off += chunk_max) {
                VkDeviceSize sz = kv_row - off;
                if (sz > chunk_max) sz = chunk_max;
                memcpy(nl->io_buf.map, lsrc + (size_t)off, (size_t)sz);
                if (nl_begin_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
                VkBufferCopy cp = { 0, lbase + off, sz };
                record_io_copy(g, 1, nl->io_buf.buf, nl->kv_buf.buf, 1, &cp);
                barrier(g);
                if (nl_finish_cmd(g, err, errn) != GPU_PROBE_OK) { ret = GPU_PROBE_SUBMISSION; goto out; }
            }
        }
    }
out:
    g->defer = saved_defer;
    return ret;
}

#include "gpu_ops.inc"
#include "gpu_dense_attn.inc"
#include "gpu_conv.inc"
#include "gpu_ffn.inc"

/* Read the host's bookkeeping at an exclusive call boundary. No Model
   dereference: a partially built handle can also be reported during cleanup. */
int gpu_snapshot(const Gpu *g, GpuSnapshot *out) {
    if (!out) return GPU_SNAPSHOT_ARGUMENT;
    if (!g || !g->dev) {
        memset(out, 0, sizeof *out);
        return GPU_SNAPSHOT_NO_CONTEXT;
    }
    *out = g->evidence;
    memcpy(out->name, g->props.deviceName, sizeof out->name);
    out->name[sizeof out->name - 1] = 0;
    out->kind = g->props.deviceType;
    out->vendor = g->props.vendorID;
    out->product = g->props.deviceID;
    out->api_version = g->props.apiVersion;
    out->driver_version = g->props.driverVersion;
    out->heap_count = g->mp.memoryHeapCount;
    out->type_count = g->mp.memoryTypeCount;
    out->operation_context = g->op_context;
    out->operation_failed = g->op_failed;
    out->completion_unknown = g->op_in_flight || g->wait_fail != 0 || out->device_lost;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    if (g->has_budget && vkGetPhysicalDeviceMemoryProperties2 && !out->completion_unknown && !g->submit_fail) {
        VkPhysicalDeviceMemoryProperties2 mp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vkGetPhysicalDeviceMemoryProperties2(g->phys, &mp);
        out->budget_known = mp.memoryProperties.memoryHeapCount == out->heap_count;
    }
    for (uint32_t i = 0; i < out->heap_count; i++) {
        GpuHeapSnapshot *h = &out->heaps[i];
        h->size = g->mp.memoryHeaps[i].size;
        h->flags = g->mp.memoryHeaps[i].flags;
        if (out->kind == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            h->classification = (h->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? GPU_HEAP_DEDICATED : GPU_HEAP_SHARED;
        else if (out->kind == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || out->kind == VK_PHYSICAL_DEVICE_TYPE_CPU)
            h->classification = GPU_HEAP_SHARED;
        else h->classification = GPU_HEAP_UNKNOWN;
        if (out->budget_known) {
            h->budget = mb.heapBudget[i];
            h->usage = mb.heapUsage[i];
        }
    }
    for (uint32_t i = 0; i < out->type_count; i++) {
        out->types[i].heap = g->mp.memoryTypes[i].heapIndex;
        out->types[i].flags = g->mp.memoryTypes[i].propertyFlags;
    }
    out->gate_format = out->down_format = -1;
    out->op_storage_format = -1;
    if (g->nl) {
        const GpuNLFull *nl = g->nl;
        out->layers_ready = g->evidence.layers_ready ? 1 : 0;
        out->model_layers = NLF_LAYERS;
        out->first_layer = 0;
        out->end_layer = out->layers_ready ? NLF_LAYERS : 0;
        out->prefill_only = 0;
        out->layer_formats = (1ull << WT_F32);
        out->layer_matrix_bytes = nl->layer_matrix_bytes;
        out->kv_positions = nl->context;
        out->kv_format = -1;
        out->cache_slots = nl->n_slots;
        out->cache_used = nl->used_slots;
        out->cache_pending = nl->promo_pend_n;
        out->cache_mapped = 0;
        for (int sl = 0; sl < nl->used_slots; sl++) {
            int ol = nl->owner_l ? nl->owner_l[sl] : -1;
            int oe = nl->owner_e ? nl->owner_e[sl] : -1;
            if (ol >= 0 && ol < NLF_MOES && oe >= 0 && oe < NLF_EXPERTS && nl->slot_of[ol][oe] == sl)
                out->cache_mapped++;
        }
        out->gate_format = GPU_FORMAT_NVFP4;
        out->down_format = GPU_FORMAT_NVFP4;
        out->draft_ready = nl->ss_ready ? 1 : 0;
        if (nl->ss_ready) {
            out->draft_formats = (1ull << WT_F16);
            out->draft_matrix_bytes = nl->ss_lora_matrix_bytes;
        }
        out->head_attempted = 1;
        out->head_ready = !g->op_failed;
        out->head_served = g->evidence.head_served;
        out->head_format = GPU_FORMAT_NVFP4;
        out->head_compute_format = WT_F32;
        out->head_matrix_bytes = nl->head_matrix_bytes;
        out->layer_calls = g->evidence.layer_calls;
        out->replay_calls = 0;
        out->cache_hits = g->evidence.cache_hits;
        out->cache_uses = g->evidence.cache_uses;
        out->promotions = g->evidence.promotions;
        out->grouped_gpu_uses = 0;
        out->grouped_cpu_uses = 0;
        out->streamed = 0;
        out->queue_completed = 0;
    } else {
        if (out->layers_ready) {
            out->first_layer = g->first;
            out->end_layer = g->last;
            out->prefill_only = g->po;
            for (int l = g->first; l < g->last; l++) {
                const Buf *w = &g->L[l].wbuf;
                out->layer_formats |= w->formats;
                if (UINT64_MAX - out->layer_matrix_bytes < w->matrix_bytes) out->accounting_valid = 0;
                else out->layer_matrix_bytes += w->matrix_bytes;
            }
            if (g->pool_n > 0 && g->pool_gu.mem && g->pool_dn.mem) {
                out->cache_slots = g->pool_n;
                out->cache_used = g->pool_used;
                out->cache_pending = g->pq_n;
                out->cache_submitted = g->pq_sub;
                /* Validate both directions. A pending promotion owns the slot
                   already, but its inverse map is -2 until published. */
                for (int sl = 0; sl < g->pool_used; sl++) {
                    int key = g->pool_key[sl];
                    if (key >= 0 && (size_t)key < g->pool_keys && g->pool_where[key] == sl)
                        out->cache_mapped++;
                }
                out->cache_lent = g->xp_lent ? g->pool_n - g->xp_lent_lo : 0;
                out->gate_format = g->pool_tg;
                out->down_format = g->pool_td;
            }
        }
        if (out->layers_ready && out->role[GPU_MEM_KV].count) out->kv_positions = g->kv_cap;
        else out->kv_format = -1;
        out->draft_ready = g->dfg != NULL;
        if (g->dfg) {
            out->draft_formats = g->dfg->w.formats;
            out->draft_matrix_bytes = g->dfg->w.matrix_bytes;
        }
        out->head_ready = g->hd != NULL || (g->nl_rows > 0 && !g->op_failed);
        out->head_served = gpu_head_served(g);
        out->head_format = g->hd ? g->hd->mat.type : g->nv_scales ? GPU_FORMAT_NVFP4 : g->nl_rows > 0 ? WT_F32 : -1;
        out->head_compute_format = g->nl_rows > 0 ? WT_F32 : -1;
        if (g->hd) out->head_matrix_bytes = g->hd->wb.matrix_bytes + g->hd->emb_buf.matrix_bytes;
        else if (g->nl_rows > 0) out->head_matrix_bytes = g->nv_scales ?
            g->nv_scales + g->nv_scales / 8 : g->op_weights.requested;
        if (g->op_weight_key && g->op_weights.mem && !g->op_failed) {
            out->op_storage_format = g->op_weight_format == 2 ? WT_F16 : WT_F32;
            out->op_weight_payload = (uint64_t)g->op_weight_count * (g->op_weight_format == 2 ? 2 : 4);
        }
        out->layer_calls = g->pn;
        out->replay_calls = g->rep_steps;
        out->cache_hits = g->hits;
        out->cache_uses = g->uses;
        out->promotions = g->promos;
        out->grouped_gpu_uses = g->xp_gpu_uses;
        out->grouped_cpu_uses = g->xp_cpu_uses;
        out->streamed = g->xp_streamed;
        out->queue_completed = g->pq_done;
    }
    out->traffic_known = g->traffic;
    if (out->traffic_known) {
        out->upload_requested = g->upload_requested;
        out->recorded_in = g->io_in;
        out->recorded_out = g->io_out;
        out->submits = g->submits;
        out->side_submits = g->side_submits;
        out->submit_fail = g->submit_fail;
        out->waits = g->waits;
        out->wait_fail = g->wait_fail;
        out->submit_seconds = g->submit_s;
        out->wait_seconds = g->fence_s;
    }
    return GPU_SNAPSHOT_OK;
}

/* The existing opt-in traffic report is the first consumer. Keep its original
   line intact and emit the snapshot only once, before releasing any buffers. */
static void snapshot_report(const Gpu *g) {
    GpuSnapshot s;
    if (gpu_snapshot(g, &s) != GPU_SNAPSHOT_OK) return;
    if (g->op_private && !g->op_context && sys_memory_reporting())
        gpu_evidence_sample(stderr, g->nl ? "target" : "projection", "close", &s);
    fprintf(stderr, "GPU_MEMORY device=%d valid=%d requested=%llu buffer=%llu reserved=%llu peak=%llu failures=%llu"
            " ready=%d layers=[%d,%d) total_layers=%d prefill_only=%d calls=%lld head=%d draft=%d"
            " slots=%d used=%d pending=%d budget_known=%d\n",
            s.raw_index, s.accounting_valid, (unsigned long long)s.total.requested,
            (unsigned long long)s.total.buffer, (unsigned long long)s.total.reserved,
            (unsigned long long)s.total.peak_reserved, (unsigned long long)s.buffer_failures,
            s.layers_ready, s.first_layer, s.end_layer, s.model_layers, s.prefill_only,
            (long long)s.layer_calls, s.head_ready, s.draft_ready, s.cache_slots, s.cache_used,
            s.cache_pending, s.budget_known);
    fprintf(stderr, "GPU_PLACEMENT planned=%d requested_layers=%d planned_layers=%d planned_slots=%d"
            " planned_bytes=%llu plan_limit=%llu whole_expert_layers=%d mapped=%d submitted=%d lent=%d"
            " kv_format=%d kv_positions=%d layer_formats=0x%llx head_format=%d head_served=%d"
            " grouped_gpu=%lld grouped_cpu=%lld replay_calls=%lld operation_failed=%d completion_unknown=%d device_lost=%d\n",
            s.plan_known, s.requested_layers, s.planned_layers, s.planned_slots,
            (unsigned long long)s.planned_bytes, (unsigned long long)s.plan_limit, s.whole_expert_layers,
            s.cache_mapped, s.cache_submitted, s.cache_lent, s.kv_format, s.kv_positions,
            (unsigned long long)s.layer_formats, s.head_format, s.head_served,
            (long long)s.grouped_gpu_uses, (long long)s.grouped_cpu_uses, (long long)s.replay_calls,
            s.operation_failed, s.completion_unknown, s.device_lost);
    for (uint32_t i = 0; i < s.heap_count; i++) {
        const GpuHeapSnapshot *h = &s.heaps[i];
        fprintf(stderr, "GPU_HEAP index=%u class=%u size=%llu owned=%llu peak=%llu", i, h->classification,
                (unsigned long long)h->size, (unsigned long long)h->owned.reserved,
                (unsigned long long)h->owned.peak_reserved);
        if (s.budget_known) fprintf(stderr, " budget=%llu usage=%llu", (unsigned long long)h->budget, (unsigned long long)h->usage);
        fputc('\n', stderr);
    }
    static const char *const names[] = { "weights", "state", "kv", "expert_cache", "staging", "io", "workspace",
        "temporary", "head", "head_work", "draft_weights", "draft_work", "op_weights" };
    _Static_assert(sizeof names / sizeof names[0] == GPU_MEM_ROLE_COUNT, "missing allocation role");
    for (int i = 0; i < GPU_MEM_ROLE_COUNT; i++) {
        const GpuAllocation *a = &s.role[i];
        if (a->peak_reserved)
            fprintf(stderr, "GPU_ALLOCATION role=%s count=%llu requested=%llu buffer=%llu reserved=%llu peak=%llu at_peak=%llu\n",
                    names[i], (unsigned long long)a->count, (unsigned long long)a->requested, (unsigned long long)a->buffer,
                    (unsigned long long)a->reserved, (unsigned long long)a->peak_reserved, (unsigned long long)s.at_peak[i]);
    }
}
