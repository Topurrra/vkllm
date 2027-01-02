/* vkllm - chat with Qwen4-35B-A3B and the smaller Qwen3.5 / Qwen3.6 models on a Windows PC
 * (x86-64 or ARM64), with an engine written from scratch.
 *
 *   vkllm                                        uses the settings in vkllm.ini
 *   vkllm -m qwen3.5-4b.vklm                     interactive chat with another model
 *   vkllm -p "Explain DNS"                       one question, then exit
 *   vkllm --image cat.jpg -p "What is this?"     ask about a picture
 *   vkllm --help                                 all options
 *
 * Every setting can be given in the config file (vkllm.ini) or on the command line;
 * the command line wins.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "runtime/public/request.h"
#include "core/public/lut_layout.h"
#include "formats/public/lut_cache.h"
#include "gpu_helper.h"
#include "platform.h"
#include "env.h"

#include "tools.h"
#include "cJSON.h"
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "server.h"
#include "auto.h"
#include "auto_candidates.h"
#include "auto_tune.h"
#include "auto/public/auto_lut.h"
#include "text_cli.h"
#include "cli/public/video.h"
#include "cli/public/speech_cli.h"
#include "runtime/public/speech.h"
#include "text_pack.h"
#include "package_identity.h"
#include "text_plan.h"

#include "setup.h"
#include "model_profile.h"
#include "advisor.h"
#include "pull.h"
#include "convert.h"
#include "cli/cvec_extract.h"
#include "cli/gbnf_grammar.h"
#include "forecast_model.h"
#include <inttypes.h>
#include <time.h>

#ifndef KV_Q8_HAD
#define KV_Q8_HAD 4
#endif
extern void model_set_fmoe(int on);
extern void model_expert_stats(const Model *m, uint64_t *hits, uint64_t *uses, uint64_t *promos, int *used_slots, int *cap_slots);
extern void model_set_kv_ram_mb(int ram_mb);
extern void model_set_gpu_split(const char *spec);
extern int  gpu_live_alloc_stats(uint64_t *live_allocs, uint64_t *live_bytes, uint64_t *driver_usage_bytes, int device_idx);
extern void model_vkv_stats(const Model *m, uint64_t *spills, uint64_t *ram_hits, uint64_t *nvme_hits, uint64_t *async_writes, uint64_t *ram_bytes);
extern int  model_copy_seq_prefix(Model *m, int src_kv_base, int dst_kv_base, int n_tokens);

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

/* ================================================================ settings */
typedef struct {
    char model[1024], embed_model[1024], system[4096], effort[16], prompt_file[1024], tools[1024], tool_approval[16], tool_log[1024], draft_model[1024], solospec[1024];
    char models_dir[1024];
    char control_vector[1024], control_vector_mode[16], control_vector_layers[32], kv_type[16], kv_ssd[1024], lut[16], gpu_split[64];
    char lora[2048];
    int threads, context, batch, max_tokens, top_k, preload, repack, repack_experts, repack_cache, lut_precision, lut_compile, lut_cache_max_mb, engram_cache, quiet, profile, fast_scores;
    int tool_max_calls, tool_result_max, tool_timeout, tool_filter, tool_cache, latency_history, sustained_policy, grammar_head, shared_prefix_pages, server_queue;
    int metal_compute, metal_q8, metal_head;
    int quest_pages, quest_recent;  /* raw CLI only, zero off */
    int auto_df_pilot;  /* one CLI request, never an INI key or learned preference */
    int auto_draft;     /* CLI workload hint, resolved once before loading */
    int mtp, mtp_adapt, spec_cost, copy_index, memory_pressure, draft_tokens, draft_words, draft_words_strict, draft_words_adapt, copy_ahead, copy_max, copy_strong, draft_gpu_layers, gpu_layers, gpu_device, gpu_experts, gpu_expert_cache, gpu_head, gpu_sample, gpu_replay, gpu_prefill_only, moe_prefill_gpu, moe_prefill_min, fmoe, prompt_refill, kv_initial, gpu_kv_max, kv_ram_mb, kv_sparse_pages, vision, image_max_pixels, dflash_block, dflash_adapt, loop_guard, thinking_budget, ink_passes, max_slots, prefix_cache;
    double temperature, top_p, presence_penalty, skip_inputs, control_vector_scale, ram_budget;
    long long seed;
} Settings;

enum { T_STR, T_INT, T_BOOL, T_DBL };
typedef struct { const char *name; int type; size_t off, size; const char *help; } Opt;
#define S_STR(f) T_STR, offsetof(Settings, f), sizeof(((Settings *)0)->f)
#define S_INT(f) T_INT, offsetof(Settings, f), 0
#define S_BOOL(f) T_BOOL, offsetof(Settings, f), 0
#define S_DBL(f) T_DBL, offsetof(Settings, f), 0
static const Opt OPTS[] = {
    {"model", S_STR(model), "model file made by tools/convert.py"},
    {"embed_model", S_STR(embed_model), "optional co-resident embedding model (.vklm or .gguf) for POST /v1/embeddings"},
    {"models_dir", S_STR(models_dir), "local model library (search subfolders by unique filename)"},
    {"system", S_STR(system), "system prompt (instructions for the assistant)"},
    {"effort", S_STR(effort), "thinking: auto (the model's default), off, none, on, low, medium, high, xhigh"},
    {"max_tokens", S_INT(max_tokens), "maximum tokens per answer"},
    {"context", S_INT(context), "conversation length limit in tokens"},
    {"temperature", S_DBL(temperature), "randomness (0 = always the most likely token)"},
    {"top_k", S_INT(top_k), "sample from the K most likely tokens"},
    {"top_p", S_DBL(top_p), "nucleus sampling threshold"},
    {"presence_penalty", S_DBL(presence_penalty), "discourage words already used in the answer (stops loops; 0 = off)"},
    {"seed", S_INT(seed), "random seed (0 = different every run)"},
    {"threads", S_INT(threads), "CPU threads (0 = all physical cores)"},
    {"batch", S_INT(batch), "prompt tokens processed together"},
    {"preload", S_BOOL(preload), "load all weights into RAM at start"},
    {"ram_budget", S_DBL(ram_budget), "host RAM the weights may preload into, GB (0 = auto: the physical RAM minus OS/desktop headroom); with preload on, dense weights and as many routed experts as this holds are preloaded, the rest stay disk-backed and are read on demand"},
    {"repack", S_BOOL(repack), "at load time copy the dense weights into RAM pre-transposed into the 4-row CPU kernel's order (faster writing, +RAM; x86 only)"},
    {"repack_experts", S_BOOL(repack_experts), "at load time copy routed CPU expert weights into 2 MB huge pages pre-transposed into the 4-row kernel's order (+RAM; x86 only)"},
    {"repack_cache", S_BOOL(repack_cache), "cache pre-transposed 4-row repack tables on disk (<model>.rp4) for instant zero-RAM mapping (x86 only)"},
    {"lut", S_STR(lut), "CPU/Vulkan LUT execution for low-bit/non-uniform weights: auto (default), on, off (VKLLM_LUT=0|auto|1 overrides)"},
    {"lut_precision", S_INT(lut_precision), "activation LUT precision when lut is active: 16 (default, overflow-proof int16 block-32) or 32 (exact fp32)"},
    {"lut_compile", S_BOOL(lut_compile), "compile and cache a pre-transposed bit-plane LUT sidecar (.vklut) in local cache dir"},
    {"lut_cache_max_mb", S_INT(lut_cache_max_mb), "maximum disk space for .vklut sidecar caches in MB (default 16384; LRU eviction, 0 = disable cache)"},
    {"engram_cache", S_BOOL(engram_cache), "read the Engram table through the OS file cache"},
    {"kv_type", S_STR(kv_type), "key/value cache of the attention layers: auto (the most precise that fits), f16, q8 (half the size), q8_had (Hadamard-rotated 8-bit, KL < 0.001), q4, biphasic (FP16 frontier + 2-bit archive)"},
    {"kv_sparse_pages", S_INT(kv_sparse_pages), "Quest sparse attention while writing: decode attends to the first 64 tokens, the last 64 and the top kv_sparse_pages 16-token pages between them (0 = full attention, unchanged)"},
    {"kv_ssd", S_STR(kv_ssd), "temporary file the coldest 16-token key/value pages spill to ('auto'/'on' = C:-only local cache; empty = whole cache in RAM); pages attention touches are read back on demand"},
    {"mtp", S_BOOL(mtp), "faster writing with the built-in draft layer (MTP)"},
    {"draft_tokens", S_INT(draft_tokens), "tokens the draft layer guesses ahead (1-4)"},
    {"memory_pressure", S_BOOL(memory_pressure), "opt in to safe-boundary host pressure observations and optional cold checkpoint shedding (default off)"},
    {"spec_cost", S_BOOL(spec_cost), "opt in to request-local matched cost trials: ordinary greedy decode versus the loaded drafter; manual depth is a ceiling (fixed depth versus plain when adaptive depth is explicitly off)"},
    {"mtp_adapt", S_BOOL(mtp_adapt), "with the draft layer (MTP): grow/shrink the guess-ahead depth with the recent acceptance rate (1..draft_tokens; off = keep the depth fixed)"},
    {"copy_ahead", S_BOOL(copy_ahead), "when the answer repeats earlier text, guess several words ahead by copying it (with mtp or a DFlash draft)"},
    {"copy_index", S_BOOL(copy_index), "opt in to a request-local verified suffix index; compares copied lengths against ordinary greedy decoding; spec_cost takes precedence"},
    {"copy_max", S_INT(copy_max), "with a DFlash draft: the most words copy_ahead guesses in one step (up to 16; the length used doubles after a copy is accepted whole and halves after one that is not)"},
    {"copy_strong", S_INT(copy_strong), "with a DFlash draft: after a copy was accepted whole, a copy that matches at least this many earlier words is guessed even when the draft disagrees, and when it is longer the draft forward is skipped (-1 = never)"},
    {"draft_words", S_INT(draft_words), "the draft layer guesses among this many common words (+ rarer ones already in the chat); 0 = all"},
    {"draft_words_adapt", S_BOOL(draft_words_adapt), "opt in to request-local CPU greedy MTP shortlist trials; a manual draft_words size wins"},
    {"draft_words_strict", S_BOOL(draft_words_strict), "do not widen a limited draft vocabulary to every word when rare words in the chat exceed its shortlist"},
    {"draft_model", S_STR(draft_model), "a draft model: a DFlash file (convert.py --draft-model), or a small .vklm model of the same family and tokenizer (a plain-attention one: Llama-style, MiniCPM5-1B) that guesses ahead for the main model; replaces MTP drafting"},
    {"solospec", S_STR(solospec), "SoloSpec draft sidecar (tools/convert.py --solospec-adapter): the base model's own dense layers plus this LoRA drafts draft_tokens words ahead, then the frozen model verifies the guesses in one batch; greedy output identical, faster writing on dense models"},
    {"draft_gpu_layers", S_INT(draft_gpu_layers), "a DFlash draft: 0 = on the CPU, -1 = in GPU memory if it fits after the model's layers, 1 = in GPU memory before them. A .vklm draft model: layers on the GPU (0 = none, -1 = as many as fit); draft_tokens is how many words it guesses ahead"},
    {"dflash_block", S_INT(dflash_block), "tokens a DFlash block checks at once (2-16; 0 = 4, a good CPU default)"},
    {"dflash_adapt", S_BOOL(dflash_adapt), "with a DFlash draft: grow/shrink the tried block with the recent acceptance rate (2..dflash_block; off = keep the block fixed)"},
    {"loop_guard", S_BOOL(loop_guard), "while the model thinks: when it repeats the same short n-gram many times, end the thinking and force the answer (models with a thinking block in their chat format)"},
    {"thinking_budget", S_INT(thinking_budget), "maximum thinking tokens before forcing the visible answer (0 = unlimited, -1 = smart auto by prompt complexity & effort, >0 = token cap)"},
    {"ink_passes", S_INT(ink_passes), "Inkling-2: run the loop core this many times (0 = the model file's own value; Inkblot-2-mini style models run 4)"},
    {"max_slots", S_INT(max_slots), "server: independent conversations kept as snapshots, restored per request (1 = one conversation, the old behavior; larger: least recently used reused)"},
    {"server_queue", S_INT(server_queue), "server: 0 caps handlers at 16, 1..64 limits waiting engine requests plus one running"},
    {"prefix_cache", S_BOOL(prefix_cache), "server: reuse the token prefix a request shares with an earlier conversation (system prompt, tool descriptions, turns) instead of prefilling it again; off = prefills the whole prompt every time"},
    {"shared_prefix_pages", S_BOOL(shared_prefix_pages), "server only, default off: bounded CPU snapshot pages for authenticated 127.0.0.1 text chat with a random 256-bit X-Vkllm-Cache-Scope; unscoped turns start fresh"},
    {"skip_inputs", S_DBL(skip_inputs), "while writing, skip the weights of near-zero inputs (0 = off, up to 0.5; needs a model made with requant.py --columns)"},
    {"fast_scores", S_BOOL(fast_scores), "allow approximate two-step target scoring for unmasked greedy or small top-k requests"},
    {"gpu_layers", S_INT(gpu_layers), "layers to run on the GPU (0 = none, -1 = as many as fit; default -1)"},
    {"gpu_device", S_INT(gpu_device), "which GPU (-1 = automatic; see --list-gpus)"},
    {"gpu_experts", S_INT(gpu_experts), "MoE models: layers whose expert weights are kept in GPU memory (-1 = automatic, 0 = none); the rest of the experts run on the CPU"},
    {"gpu_expert_cache", S_INT(gpu_expert_cache), "MoE models: MB of GPU memory for the most used experts of all layers (-1 = automatic, 0 = off)"},
    {"gpu_head", S_INT(gpu_head), "the output layer (word scores) and choosing the next word on the GPU: -1 = when all layers are on the GPU and it fits in the memory left over (it never takes memory from layers or the expert cache), 0 = on the CPU"},
    {"gpu_replay", S_INT(gpu_replay), "record a decode step on the GPU once and submit it again for the next tokens, so the CPU does not rebuild thousands of GPU commands per word (0 = rebuild every step)"},
    {"gpu_prefill_only", S_BOOL(gpu_prefill_only), "run prompt chunks (16+ tokens; not DFlash verify batches) on the GPU while decode stays on the CPU: for built-in GPUs that share the RAM (e.g. Intel UHD), where prefill is compute-bound and decode is RAM-bound. Needs every layer to fit on the GPU and a model without the sparse indexer; the key/value cache runs f16 on both sides. off = route by gpu_layers as before"},
    {"gpu_sample", S_INT(gpu_sample), "with the output head on the GPU: temperature, top_p and the draw there too, so only the word comes back (0 = on the CPU)"},
    {"moe_prefill_gpu", S_INT(moe_prefill_gpu), "MoE models on the GPU: run a prompt's experts on the GPU, grouped by expert (those not in the hot-expert cache are copied in for it); 0 = on the CPU as while answering"},
    {"moe_prefill_min", S_INT(moe_prefill_min), "MoE grouped prefill: an expert the hot-expert cache lacks is copied to the GPU when at least this many tokens of a prompt chunk chose it, otherwise the CPU runs it (-1 = tune it from timings: can be faster, but the same prompt can then give a different answer each run)"},
    {"fmoe", S_BOOL(fmoe), "fused MoE SwiGLU/GeGLU + Q8 activation quantization on GPU and single-barrier L1-fused MoE on CPU (default on; -fmoe / --no-fmoe)"},
    {"prompt_refill", S_INT(prompt_refill), "MoE models on the GPU: before answering, fill the hot-expert cache with the experts the prompt used most (0 = off)"},
    {"kv_initial", S_INT(kv_initial), "GPU: the key/value cache starts with this many positions and grows with the conversation; until then the memory serves the hot-expert cache (0 = the whole context from the start)"},
    {"gpu_kv_max", S_INT(gpu_kv_max), "GPU long-context O(1) 3-tier virtual KV cap in tokens (0 = off, -1 = auto 4096 for >8K context, >=256 = fixed VRAM cap paged via Tier-2 RAM -> async NVMe)"},
    {"kv_ram_mb", S_INT(kv_ram_mb), "3-tier virtual KV host RAM block cache in MB between VRAM and async NVMe (default 1024; 0 = direct NVMe, VKLLM_KV_RAM_MB overrides)"},
    {"gpu_split", S_STR(gpu_split), "split GPU layers across 2 Vulkan devices: R0,R1 (e.g. 50,50) or DEV0:R0,DEV1:R1 (e.g. 0:20,1:20; VKLLM_GPU_SPLIT overrides)"},
    {"vision", S_BOOL(vision), "load the image encoder (if the model has one)"},
    {"image_max_pixels", S_INT(image_max_pixels), "bigger pictures are scaled down to this"},
    {"control_vector", S_STR(control_vector), "control vector file (.gguf) that steers the model, e.g. one that removes refusals; empty = none"},
    {"control_vector_scale", S_DBL(control_vector_scale), "how strongly the control vector acts (1 = fully, 0 = off)"},
    {"control_vector_mode", S_STR(control_vector_mode), "project (remove the direction: for refusal vectors) or add (push along it)"},
    {"control_vector_layers", S_STR(control_vector_layers), "only these layers, e.g. 1-39 (empty = every layer the file has)"},
    {"lora", S_STR(lora), "runtime LoRA adapter(s) (.safetensors, PEFT folder, or .gguf): PATH[:SCALE], repeatable or ';'-separated"},
    {"tools", S_STR(tools), "tools file (JSON: MCP servers and commands the model may call); empty = no tools"},
    {"tool_approval", S_STR(tool_approval), "ask (before every tool call) or allow (run them without asking)"},
    {"tool_max_calls", S_INT(tool_max_calls), "most tool calls per message"},
    {"tool_result_max", S_INT(tool_result_max), "longest tool answer given to the model, in bytes (longer ones are cut)"},
    {"tool_timeout", S_INT(tool_timeout), "seconds a tool may take"},
    {"tool_filter", S_BOOL(tool_filter), "keep the model's tool calls in the right format (names, parameters, value kinds)"},
    {"grammar_head", S_BOOL(grammar_head), "opt in to exact small-set target scoring in bounded CPU Qwen tool syntax (default off)"},
    {"tool_cache", S_BOOL(tool_cache), "save the model's state after reading the tool descriptions, to start fast next time"},
    {"tool_log", S_STR(tool_log), "file for the tool programs' error messages and the messages exchanged with them"},
    {"quiet", S_BOOL(quiet), "do not print speed statistics"},
    {"profile", S_BOOL(profile), "after each answer, show where the time went"},
    {"latency_history", S_BOOL(latency_history), "opt in to private matched aggregate latency observations (default off)"},
    {"sustained_policy", S_BOOL(sustained_policy), "opt in to process-local matched CPU idle-spin trials for balanced/battery (default off; never persisted as performance history)"},
#ifdef VKLLM_METAL
    {"metal_head", S_BOOL(metal_head), "only the full Q8 output projection on Metal"},
    {"metal_q8", S_BOOL(metal_q8), "mapped Q8 projections only, CPU for other operations"},
    {"metal", S_BOOL(metal_compute), "opt in to Apple Silicon partial text offload"},
#endif
};
#define N_OPTS (int)(sizeof OPTS / sizeof OPTS[0])

static void defaults(Settings *s) {
    memset(s, 0, sizeof *s);
    strcpy(s->effort, "auto"); strcpy(s->kv_type, "auto");
    strcpy(s->lut, "auto"); s->lut_precision = 16; s->lut_compile = 0; s->lut_cache_max_mb = 16384;
    s->context = 16384; s->batch = 128; s->max_tokens = 8192; s->top_k = 20;
    s->temperature = 1.0; s->top_p = 0.95; s->presence_penalty = 1.5;
    s->mtp = 1; s->mtp_adapt = 0; s->draft_tokens = 2; s->draft_words = 98304; s->draft_words_strict = 0; s->copy_ahead = 1; s->copy_max = 16; s->copy_strong = 8; s->fast_scores = 1; s->vision = 1; s->image_max_pixels = 1024 * 1024;
    s->gpu_device = -1; s->gpu_layers = -1;   /* the GPU by default (5-9x faster prompts on an RTX 4060); no usable GPU: the CPU, with one line saying so */ s->gpu_experts = -1; s->gpu_expert_cache = -1; s->gpu_head = -1; s->gpu_sample = 1; s->gpu_replay = 1; s->gpu_prefill_only = 0;
    s->moe_prefill_gpu = 1; s->moe_prefill_min = 32; s->fmoe = 1; s->prompt_refill = 1; s->kv_initial = 8192; s->kv_ram_mb = 1024; s->loop_guard = 1; s->thinking_budget = 0; s->max_slots = 1; s->prefix_cache = 1; s->repack_cache = 1;
    s->control_vector_scale = 1.0; strcpy(s->control_vector_mode, "project");
    strcpy(s->tool_approval, "ask");
    s->tool_max_calls = 10; s->tool_result_max = 6000; s->tool_timeout = 120; s->tool_filter = 1; s->tool_cache = 1;
}

/* Return a registry index, never a pointer that callers must subtract from OPTS. */
static int find_opt(const char *name) {
    char n[64]; int i = 0;
    if (!name) return -1;
    for (; i < (int)sizeof n - 1 && name[i]; i++) n[i] = name[i] == '-' ? '_' : (char)tolower((unsigned char)name[i]);
    if (name[i]) return -1;
    n[i] = 0;
    for (int k = 0; k < N_OPTS; k++) if (!strcmp(OPTS[k].name, n)) return k;
    return -1;
}

static int parse_bool(const char *v, int *out) {
    if (!strcmp(v, "1") || !strcmp(v, "yes") || !strcmp(v, "on") || !strcmp(v, "true")) { *out = 1; return 0; }
    if (!strcmp(v, "0") || !strcmp(v, "no") || !strcmp(v, "off") || !strcmp(v, "false")) { *out = 0; return 0; }
    return -1;
}

/* A pin records a successful explicit assignment, not a nonzero value. */
static AutoOrigin g_set[N_OPTS];
static int opt_is_set(int idx) { return idx >= 0 && idx < N_OPTS && g_set[idx] >= AUTO_SRC_INI; }
#define OPT_DERIVED AUTO_SRC_RULE
#define OPT_EXPLICIT AUTO_SRC_CLI
static int format_opt(const Settings *s, int i, char *dst, size_t n) {
    const Opt *o = &OPTS[i]; const char *v = (const char *)s + o->off;
    int k = o->type == T_STR ? snprintf(dst,n,"%s",v) :
            o->type == T_BOOL ? snprintf(dst,n,"%s",*(const int *)v ? "on" : "off") :
            o->type == T_DBL ? snprintf(dst,n,"%.17g",*(const double *)v) :
            snprintf(dst,n,"%lld",o->off == offsetof(Settings,seed) ? *(const long long *)v : (long long)*(const int *)v);
    return k < 0 || (size_t)k >= n ? -1 : 0;
}

static int parse_opt(Settings *s, int idx, const char *v) {
    if (idx < 0 || idx >= N_OPTS || !v) return -1;
    const Opt *o = &OPTS[idx];
    char *p = (char *)s + o->off, *end;
    switch (o->type) {
    case T_STR:
        if (strlen(v) >= o->size) return -1;
        strcpy(p, v); break;
    case T_INT: {
        errno = 0;
        long long x = strtoll(v, &end, 10);
        if (end == v || *end || errno == ERANGE) return -1;
        if (o->off == offsetof(Settings, seed)) *(long long *)p = x;
        else {
            if (x < INT_MIN || x > INT_MAX) return -1;
            if (o->off == offsetof(Settings, server_queue) && (x < 0 || x > SERVER_QUEUE_MAX)) return -1;
            *(int *)p = (int)x;
        }
        break;
    }
    case T_DBL: {
        errno = 0;
        double x = strtod(v, &end);
        if (end == v || *end || errno == ERANGE || !isfinite(x)) return -1;
        *(double *)p = x; break;
    }
    case T_BOOL:
        if (parse_bool(v, (int *)p)) return -1;
        break;
    default: return -1;
    }
    return 0;
}
/* 4.9.2: once compatibility is established, use AUTO_SRC_PROFILE before planning.
   Failed conversion never promotes an origin; manual zero/off/empty are pins. */
static int set_opt(Settings *s, int idx, const char *v, AutoOrigin origin) {
    if (idx < 0 || idx >= N_OPTS) return -1;
    if (origin < g_set[idx]) return 0;
    if (parse_opt(s, idx, v)) return -1;
    g_set[idx] = origin;
    return 0;
}

static char *trim(char *x) {
    while (*x == ' ' || *x == '\t') x++;
    size_t n = strlen(x);
    while (n && (x[n - 1] == ' ' || x[n - 1] == '\t' || x[n - 1] == '\r' || x[n - 1] == '\n')) x[--n] = 0;
    return x;
}

/* A marker applies ONLY to the immediately following byte-identical assignment.
   Editing the value (even to zero/off/empty) turns it into a manual pin. */
#define AUTO_MARK "# vkllm:auto-v1 "
static void strip_eol(char *s) { s[strcspn(s,"\r\n")] = 0; }
static char *ini_bom(char *s) { return strncmp(s,"\xEF\xBB\xBF",3) ? s : s+3; }
static int ini_parse(char *line, int *idx, char **value) {
    char *x = trim(line);
    if (!*x || *x=='#' || *x==';' || *x=='[') return 0;
    char *eq = strchr(x,'='); if (!eq) return -1;
    *eq = 0;
    *idx = find_opt(trim(x)); if (*idx < 0) return -1;
    char *v = trim(eq+1);
    if (*v == '"') {
        char *end = strrchr(v+1,'"');
        if (end && (!*trim(end+1) || *trim(end+1)=='#' || *trim(end+1)==';')) { *end=0; ++v; }
    } else {
        char *c = strstr(v," #"), *d = strstr(v," ;");
        if (d && (!c || d<c)) c=d;
        if (c) { *c=0; v=trim(v); }
    }
    /* Only the free-form prompt needs newline expansion. Never corrupt a Windows
       model/tools/cache path just because a component starts with 'n'. */
    if (OPTS[*idx].off == offsetof(Settings,system)) {
        for (char *r=v,*w=v;;++r) { if (r[0]=='\\' && r[1]=='n') { *w++='\n'; ++r; } else if (!(*w++=*r)) break; }
    }
    *value=v; return 1;
}
static int load_config(Settings *s, const char *path, int locator_only, const unsigned char *unpin) {
    FILE *f=fopen_utf8(path,"rb"); if (!f) return -1;
    char line[8192], marker[8192]=""; int ln=0,bad=0;
    while (fgets(line,sizeof line,f)) {
        ++ln;
        if (!strchr(line,'\n') && !feof(f)) { bad=1; break; }
        strip_eol(line); char *x=ln==1 ? ini_bom(line) : line;
        int generated=marker[0] && !strcmp(marker,x); marker[0]=0;
        if (!strncmp(x,AUTO_MARK,sizeof AUTO_MARK-1)) { strcpy(marker,x+sizeof AUTO_MARK-1); continue; }
        int idx; char *v; int r=ini_parse(x,&idx,&v);
        /* Ignore unrelated or obsolete settings only in model-only mode. */
        if (locator_only && (r<=0 || (idx!=find_opt("model") && idx!=find_opt("models_dir")))) continue;
        if (r<0 || (r && !unpin[idx] && set_opt(s,idx,v,generated ? AUTO_SRC_SAVED : AUTO_SRC_INI))) { bad=1; break; }
    }
    if (ferror(f)) bad=1;
    if (fclose(f)) bad=1;
    if (bad) fprintf(stderr,"%s:%d: unreadable or invalid configuration\n",path,ln);
    return bad ? -2 : 0;
}
static int file_exists(const char *p) { FILE *f = fopen_utf8(p, "rb"); if (f) fclose(f); return f != NULL; }

static int absolute_file(const char *s) {
    return *s=='/' || *s=='\\' || (*s && s[1]==':');
}

/* Relative INI values are based at the file that owns the assignment. */
static int relative_to(char *value,size_t cap,const char *ini) {
    if (!*value || absolute_file(value) || !ini) return 0;
    const char *slash=strrchr(ini,'/'), *back=strrchr(ini,'\\');
    if (back && (!slash || back>slash)) slash=back;
    if (!slash) return 0;
    size_t prefix=(size_t)(slash-ini)+1, n=strlen(value);
    if (prefix+n>=cap) return -1;
    memmove(value+prefix,value,n+1);
    memcpy(value,ini,prefix);
    return 0;
}

/* A one-key locator lets portable installations share a library even with
   --config empty.ini. Never import unrelated options from this file. */
static int library_default(char *root,size_t cap) {
    const char *env=getenv("VKLLM_MODELS_DIR");
    *root=0;
    if (env) {
        if (strlen(env)>=cap) return -1;
        strcpy(root,env);
        return 0;
    }
    char dir[1024],path[1100],line[4096];
    exe_dir(dir,sizeof dir);
    if (!dir[0]) return 0;
    snprintf(path,sizeof path,"%svkllm-models.ini",dir);
    FILE *f=fopen_utf8(path,"rb");
    if (!f) return errno==ENOENT ? 0 : -1;
    int bad=0,first=1;
    while (fgets(line,sizeof line,f)) {
        if (!strchr(line,'\n') && !feof(f)) { bad=1; break; }
        int k; char *v;
        int r=ini_parse(first ? ini_bom(line) : line,&k,&v);
        first=0;
        if (!r) continue;
        if (r<0 || k!=find_opt("models_dir") || strlen(v)>=cap) { bad=1; break; }
        strcpy(root,v);
    }
    if (ferror(f)) bad=1;
    if (fclose(f)) bad=1;
    return bad ? -1 : relative_to(root,cap,path);
}

int library_file(const char *root,const char **file,char *buf,size_t cap) {
    if (!*file || !**file || absolute_file(*file) || file_exists(*file)) return 0;
    char fallback[1024];
    if (!root) {
        if (library_default(fallback,sizeof fallback)) {
            fputs("Cannot read models_dir from VKLLM_MODELS_DIR or vkllm-models.ini\n",stderr);
            return -1;
        }
        root=fallback;
    }
    if (!*root) return 0;
    if (strlen(*file)>=cap) return -1;
    strcpy(buf,*file);
    int rc=setup_resolve(root,buf,cap);
    if (rc<0) return -1;
    if (!rc) *file=buf;
    return 0;
}

static int resolve_setting(const char *root,const char *cfg,char *value,size_t cap) {
    if (!*value || absolute_file(value) || file_exists(value)) return 0;
    char alt[1024];
    if (cfg && *cfg && strlen(value)<sizeof alt) {
        strcpy(alt,value);
        if (!relative_to(alt,sizeof alt,cfg) && strlen(alt)<cap && file_exists(alt)) {
            strcpy(value,alt);
            return 0;
        }
    }
    return setup_resolve(root,value,cap)<0 ? -1 : 0;
}

static void usage(void) {
    fprintf(stderr,
        "vkllm - Qwen4 / Qwen3.5 / Qwen3.6 / MiniCPM5 inference engine for Windows PCs (x86-64 and ARM64)\n\n"
        "usage: vkllm [options]\n\n"
        "Settings come from vkllm.ini (in the current folder or next to the program) and can be\n"
        "overridden here. Every setting in the file also works as --name value (e.g. --top-k 40).\n\n"
        "  --setup         select a local model and generate its device-specific .ini profile\n"
        "                  use --setup -m FILE to skip selection, --dry-run to preview\n"
        "  --list-models   list local model files without loading them or probing devices\n"
        "  --models-dir DIR  search this directory and subfolders for models and drafts\n"
        "  --text-cpu      legacy manual command (first option, no generation INI). Use -m for native models\n"
        "  --config FILE   use this config file\n"
        "  -m FILE         model file (setting: model)\n"
        "  -p TEXT         ask one question and exit (otherwise: interactive chat)\n"
        "  -f FILE         like -p, but the question is read from a text file\n"
        "  --image FILE    attach a picture to the first question\n"
        "  -s TEXT         system prompt (setting: system)\n"
        "  -n N            maximum tokens per answer (setting: max_tokens)\n"
        "  -c N            context length (setting: context)\n"
        "  -t N            CPU threads (setting: threads)\n"
        "  --temp X        temperature (setting: temperature)\n"
        "  --raw           no chat template: just continue the text given with -p\n"
        "  --quest-verify-pages N [--quest-verify-recent N]\n"
        "                  experimental raw greedy CPU/F16 proposal (0 off; recent defaults to 4)\n"
        "  --observe-json diagnose whether visible CLI output is one JSON value (no enforcement)\n"
        "  --no-mtp        turn off the fast-writing draft layer (same as --mtp off)\n"
        "  --gpu N         run N layers on the GPU (-1 = as many as fit, the default; 0 = CPU only; setting: gpu_layers)\n"
#ifdef VKLLM_METAL
        "  --metal-head  only the Q8 output projection, CPU decoder layers\n"
        "  --metal-q8  mapped Q8 projections only, CPU attention and activations\n"
        "  --metal  Apple Silicon partial offload for native text (manual mode)\n"
#endif
        "  --list-gpus     show the GPUs the program can use\n"
        "  --gpu-info      show the GPUs with vendor, driver and subgroup size (the --list-gpus list)\n"
        "  --gpu-check     compare GPU results with the CPU\n"
        "  --serve [HOST:PORT]  local HTTP server (OpenAI /v1/chat/completions, Anthropic /v1/messages, JEV /v1/decide); default 127.0.0.1:8080\n"
        "  --port N / --host ADDR   same as --serve with the port / address\n"
        "  --auto          fresh text plan using only the configured model and its library, plus CLI overrides\n"
        "                  live settings use a private temporary config. Without a model, print advice and exit\n"
        "  --auto-optimize compare your settings with hardware and available evidence, then exit without saving\n"
        "                  optional -p TEXT checks compatible local trial history. --dry-run skips GPU discovery\n"
        "  --auto-explain  explain Auto and compare text memory estimates with load-time counters\n"
        "  --memory-report  put first to log host memory across CLI and service boundaries without enabling Auto\n"
        "  --auto-unpin KEY restore automatic selection for this invocation\n"
        "  --auto-write [FILE]  write those settings into vkllm.ini (or FILE), keeping the rest of the file, and exit\n"
        "  --calibrate     separately measure bounded hardware kernels and save local history; Ctrl+C cancels\n"
        "  --auto-tune -m FILE -p TEXT    compare bounded local Qwen text trials and exit\n"
        "  --auto-dflash-pilot   preview or try adaptive CPU DFlash for one greedy Qwen prompt (explicit draft, block 4)\n"
        "  --auto-draft auto|coding|prose   CPU Qwen, --gpu 0 --temp 0 --effort off, one prompt or dry run\n"
        "  --doctor        show CPU and RAM information offline (first argument)\n"
        "  --identify FILE report the package header and intended mode only, without loading weights\n"
        "  --solospec-check BASE.vklm DIR validate a native SoloSpec adapter offline (no inference)\n"
        "  --lut-compile-only FILE        compile & verify a read-only .vklut bit-plane sidecar offline (no inference)\n"
        "  --lut-check                    run offline LUT ternary/bit-plane kernel & transcode self-test\n"
        "  --asr-check [DIR]              run offline native TinyASR (VAD/Fbank/SIMD/TZF/LID) self-test\n"
        "  --loopres          opt in to manual LoopRes LR01 raw CPU generation\n"
        "  --animate       render a portrait and WAV or add --serve for the native HTTP API (--animate --help)\n"
        "  --transcribe    speech to text from WAV or HTTP, see --transcribe --help\n"
        "  --synthesize    Georgian speech to a WAV file or HTTP, see --synthesize --help\n"
        "  --recommend [--use-case chat|coding|long] [--context N] FILE...   estimate local CPU fit (first argument)\n"
        "  --auto --auto-use-tuning       reuse a compatible local preference for -m FILE -p TEXT\n"
        "  --dense-imatrix-out NEW --imatrix-file TEXT [--imatrix-chunks N --imatrix-window N]\n"
        "                  collect CPU dense MLP input importance for this exact native base; Ctrl+C cancels\n"
        "  --auto-profile balanced|speed|battery|quality   select Auto preferences (manual settings win)\n"
        "  --auto-reset    remove only vkllm local Auto history, then exit\n"
        "  --latency-history [on|off]  opt in to matched local aggregate timings (default off)\n"
        "  --hc-precision default|full  compare CPU hyperconnection activations on one fresh prompt\n"
        "  --dry-run       with --auto: print the settings and why, then exit (nothing is run or written)\n"
        "  --forecast      offline Auto fit and ordinary target-pass forecast, then exit\n"
        "  --forecast-json machine-readable forecast (vkllm.forecast/v1); implies --forecast\n"
        "  --forecast-catalog FILE      use a local HF API listing with --pull; never fetch it\n"
        "  --forecast-bandwidth GB/S    assume this decimal CPU bandwidth for the logical-pass bound\n"
        "  --forecast-prompt-tokens N / --forecast-cached-tokens N   optional workload counts\n"
        "  --pull REPO[:FILE]   download a .vklm model from Hugging Face into models/<name>/ (skipped if there) and then use it,\n"
        "                  e.g. --pull Topurrra/Qwen3.5-4B-VKLM; --pull-dir DIR, --pull-only (download, then exit), --pull-dry (show the plan)\n"
        "  --convert DIR [OUT.vklm]  convert a local Hugging Face safetensors folder to .vklm (no Python needed);\n"
        "                  options: --quant q4|kf4|q8|tq2|f32, --dense, --experts, --no-repack, -t N, -q\n"
        "  --eval -m MODEL run deterministic Model Lab quality/speed gate (PPL, coding, JSON/tools, <think>, refusal)\n"
        "  --extract-vector OUT.gguf -m MODEL  extract contrast-pair SVD steering vector (--preset concise-think|refusal)\n"
        "  --abliterate -m IN.vklm -o OUT.vklm permanently orthogonalize refusal/steering directions in weight space\n"
        "  --bake-vector VEC.gguf[:SCALE] -m IN.vklm -o OUT.vklm  bake steering vector(s) permanently (--mode add|project|scale)\n"
        "  --lora PATH[:SCALE]             attach runtime LoRA adapter (PEFT dir, .safetensors, or .gguf; repeatable up to 4)\n"
        "  --merge-lora -m BASE.vklm ADAPTER[:SCALE] [...] -o OUT.vklm  stream-merge LoRA adapter(s) permanently into .vklm\n"
        "  --merge RECIPE.json -o OUT.vklm stream-merge models (linear, slerp, task, ties, dare-ties, passthrough Franken-models)\n"
        "  --bench         run reproducible pp/tg benchmark (options: --pp N, --tg N, --reps N, --warmup N, --bench-json, --bench-out FILE)\n"
        "  --vram-limit N  cap usable Vulkan GPU VRAM to N MiB (sets VKLLM_VRAM_LIMIT_MIB) for reproducible low-VRAM testing\n"
        "  --vram-leak-check [--cycles N]  run N full load/prefill/decode/unload cycles and verify 0 leaked VRAM allocations (default 5)\n"
        "  --bench-ram     measure how fast this computer reads RAM (the speed limit for writing)\n"
        "  --profile       after each answer, show where the time went\n"
        "  --decide FILE   JEV decision model: answer the typed questions in FILE.json (- = stdin) in one pass each and print\n"
        "                  the probabilities as JSON (see README: Decision Mode)\n"
        "  --decide-max-state N   cut a state longer than N tokens to its first 60%% + last 40%% (default 1024, 0 = never)\n"
        "  --decide-debug  add the raw head outputs (slot_logits) to the decision JSON\n"
        "  --show-config   print the settings in effect and exit\n\n"
        "All settings:\n");
    for (int k = 0; k < N_OPTS; k++) {
        char n[64]; int i = 0;
        for (; OPTS[k].name[i]; i++) n[i] = OPTS[k].name[i] == '_' ? '-' : OPTS[k].name[i];
        n[i] = 0;
        fprintf(stderr, "  --%-17s %s\n", n, OPTS[k].help);
    }
    fprintf(stderr, "\nChat commands: /image FILE (attach a picture to your next message), /tools (list the tools), /reset, /exit\n");
}

static void show_config(const Settings *s, const char *cfg_path) {
    printf("# settings in effect (config file: %s)\n", cfg_path[0] ? cfg_path : "none");
    for (int k = 0; k < N_OPTS; k++) {
        const char *p = (const char *)s + OPTS[k].off;
        switch (OPTS[k].type) {
        case T_STR: printf("%s = \"%s\"\n", OPTS[k].name, p); break;
        case T_INT: printf("%s = %lld\n", OPTS[k].name,
                           OPTS[k].off == offsetof(Settings, seed) ? *(const long long *)p : (long long)*(const int *)p); break;
        case T_BOOL: printf("%s = %s\n", OPTS[k].name, *(const int *)p ? "on" : "off"); break;
        case T_DBL: printf("%s = %g\n", OPTS[k].name, *(const double *)p); break;
        }
    }
}

/* ================================================================ sampling */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_float(void) { return (float)((rng_next() >> 40) * (1.0 / 16777216.0)); }

typedef struct { float p; int id; } Cand;
typedef struct { Cand *c; int cap, n, greedy; } Dist; /* one allocation per generation, reused for every row */
static void dist_finish(Dist *d, int m, const Settings *s);
static int cand_better(Cand a, Cand b) {
    return a.p > b.p || (a.p == b.p && a.id < b.id);
}
static int cand_cmp(const void *a, const void *b) {
    Cand x = *(const Cand *)a, y = *(const Cand *)b;
    return cand_better(y, x) - cand_better(x, y);
}
/* Heap root is the least desirable kept word. Restrict i before 2*i+1. */
static void cand_sink(Cand *c, int n, int i) {
    Cand x = c[i];
    while (i < n / 2) {
        int j = 2*i + 1;
        if (j+1 < n && cand_better(c[j], c[j+1])) ++j;
        if (!cand_better(x, c[j])) break;
        c[i] = c[j]; i = j;
    }
    c[i] = x;
}
/* Mask first, then penalize once per seen id, top-k by (score desc, id asc),
   then normalize and apply top-p. Unrestricted sampling sorts V once; bounded
   top-k maintains a worst-first heap in O(V log k), using at most k entries. */
static void make_dist_ids(const float *logits, int n, const int *ids, int nids,
                          const Settings *s, const uint8_t *seen, Dist *d) {
    const int k = d->cap;
    float pen = (float)s->presence_penalty;
    Cand *c = d->c; int m = 0;
    d->greedy = s->temperature <= 0.0;
    for (int j = 0; j < nids; ++j) {
        int i = ids ? ids[j] : j;
        if (!isfinite(logits[i])) continue;    /* never admit a masked word */
        Cand x = { seen[i] ? logits[i] - pen : logits[i], i };
        if (!isfinite(x.p)) continue;
        if (m < k) {
            c[m++] = x;
            if (m == k && k < n) for (int j = k/2; j > 0; --j) cand_sink(c, k, j-1);
        } else if (cand_better(x, c[0])) { c[0] = x; cand_sink(c, k, 0); }
    }
    d->n = m;
    if (!m) return;   /* report failure rather than sampling a banned id */
    if (d->greedy) { c[0].p = 1.0f; return; }
    if (m > 1) qsort(c, (size_t)m, sizeof *c, cand_cmp);
    dist_finish(d, m, s);
}
static void make_dist(const float *logits, int n, const Settings *s, const uint8_t *seen, Dist *d) {
    make_dist_ids(logits, n, NULL, n, s, seen, d);
}
/* make_dist from the words picked on the GPU (penalty and banned words already applied, largest first) */
static void pick_dist(const Pick *p, const Settings *s, Dist *d) {
    int m = p->n;
    if (m <= 0 || m > PICK_MAX) { d->n = 0; return; }
    if (s->temperature <= 0.0) { d->greedy = 1; d->n = 1; d->c[0].id = p->id[0]; d->c[0].p = 1.0f; return; }
    d->greedy = 0;
    if (s->top_k > 0 && m > s->top_k) m = s->top_k;
    if (m > d->cap) { d->n = 0; return; }
    for (int i = 0; i < m; i++) { d->c[i].p = p->v[i]; d->c[i].id = p->id[i]; }
    dist_finish(d, m, s);
}
/* temperature and top-p over the m candidates c[0..m) (sorted, largest first) */
static void dist_finish(Dist *d, int m, const Settings *s) {
    Cand *c = d->c;
    /* Accumulate wide vocabularies in double so small admissible weights are
       not discarded just because the running FP32 sum stopped changing. */
    if (m > 1024 || s->temperature > FLT_MAX || (float)s->temperature == 0.0f) {
        double mx = c[0].p, sum = 0, cum = 0;
        int cut = m;
        for (int i = 0; i < m; ++i) {
            c[i].p = (float)exp(((double)c[i].p - mx) / s->temperature);
            sum += c[i].p;
        }
        for (int i = 0; i < m; ++i) {
            cum += c[i].p;
            if (s->top_p < 1.0 && cum >= sum * s->top_p) { cut = i+1; break; }
        }
        for (int i = 0; i < cut; ++i) c[i].p = (float)(c[i].p / cum);
        d->n = cut;
        return;
    }
    float mx = c[0].p, sum = 0;
    for (int i = 0; i < m; i++) { c[i].p = expf((c[i].p - mx) / (float)s->temperature); sum += c[i].p; }
    float cum = 0; int cut = m;
    for (int i = 0; i < m; i++) { c[i].p /= sum; cum += c[i].p; if (s->top_p < 1.0 && cum >= s->top_p) { cut = i + 1; break; } }
    for (int i = 0; i < cut; i++) c[i].p /= cum;
    d->n = cut;
}
static float dist_prob(const Dist *d, int id) {
    for (int i = 0; i < d->n; i++) if (d->c[i].id == id) return d->c[i].p;
    return 0.0f;
}
/* Draws a token; `except` (or -1) is left out (the leftover after a rejected guess). */
static int dist_sample(const Dist *d, int except) {
    if (d->n > 1024) {
        double sum = 0, acc = 0;
        for (int i = 0; i < d->n; ++i) if (d->c[i].id != except) sum += d->c[i].p;
        if (sum <= 0) return d->c[0].id;
        double r = rng_float() * sum; int last = d->c[0].id;
        for (int i = 0; i < d->n; ++i) if (d->c[i].id != except) {
            acc += d->c[i].p; last = d->c[i].id;
            if (r < acc) break;
        }
        return last;
    }
    float tot = 0;
    for (int i = 0; i < d->n; i++) if (d->c[i].id != except) tot += d->c[i].p;
    if (tot <= 0) return d->c[0].id;
    float r = rng_float() * tot, acc = 0; int last = d->c[0].id;
    for (int i = 0; i < d->n; i++) {
        if (d->c[i].id == except) continue;
        acc += d->c[i].p; last = d->c[i].id;
        if (r < acc) return last;
    }
    return last;
}

/* ================================================================ prompt building */
typedef struct { int *v; int n, cap; float *emb; uint8_t *is_emb; int *pos3; int ecap, has_mm; int spm_started; } Toks;
static void tk_push_raw(Toks *t, int id) {
    if (t->n == t->cap) { t->cap = t->cap ? t->cap * 2 : 1024; t->v = (int *)realloc(t->v, sizeof(int) * t->cap); }
    t->v[t->n++] = id;
}
static void tk_encode_raw(Toks *t, const Tokenizer *tok, const char *s, size_t len) {
    if (!len) return;
    int cap = (int)len + 16;
    int *buf = (int *)malloc(sizeof(int) * cap);
    /* SentencePiece-style tokenizers add their dummy space only in front of the very beginning of a prompt, not after a special token such as <s> */
    int n = tok->spm ? tok_encode_spm(tok, s, len, buf, cap, t->spm_started ? 0 : tok->spm_prefix) : tok_encode(tok, s, len, buf, cap);
    t->spm_started = 1;
    for (int i = 0; i < n; i++) tk_push_raw(t, buf[i]);
    free(buf);
}
/* Llama-style models (g_joint): the header words of a turn ("user\n", "\n\n") and the message are one piece of text for the model's own tokenizer (under
   GPT-2 rules a newline and the spaces after it can become one token), so the header waits here until the message, or the next special token, comes. */
/* SentencePiece-style models (g_accum) go further: all the text between two special tokens (<s>, </s>, [INST], ...) is one piece for the tokenizer, whoever wrote it. */
static int g_joint, g_accum;
static char *g_pend; static size_t g_pend_n, g_pend_cap; static const Tokenizer *g_pend_tok;
static void pend_add(const Tokenizer *tok, const char *s, size_t len) {
    if (g_pend_n + len + 1 > g_pend_cap) { g_pend_cap = (g_pend_n + len + 1) * 2 + 256; g_pend = (char *)realloc(g_pend, g_pend_cap); }
    memcpy(g_pend + g_pend_n, s, len); g_pend_n += len; g_pend_tok = tok;
}
static void tk_flush(Toks *t) {
    if (!g_pend_n) return;
    size_t n = g_pend_n; g_pend_n = 0;
    tk_encode_raw(t, g_pend_tok, g_pend, n);
}
static void tk_push(Toks *t, int id) { tk_flush(t); tk_push_raw(t, id); t->spm_started = 1; }
static void tk_defer(Toks *t, const Tokenizer *tok, const char *s) { tk_flush(t); pend_add(tok, s, strlen(s)); }
static void tk_text_n(Toks *t, const Tokenizer *tok, const char *s, size_t len) {
    if (g_accum) { pend_add(tok, s, len); return; }
    if (g_pend_n) {   /* the waiting header and this text, tokenized as one */
        pend_add(tok, s, len);
        tk_flush(t);
        return;
    }
    tk_encode_raw(t, tok, s, len);
}
static void tk_text(Toks *t, const Tokenizer *tok, const char *s) { tk_text_n(t, tok, s, strlen(s)); }

/* The chat-template words (<|im_start|>, <tool_call>, <think>, ...). In text that the chat
   template itself writes, Hugging Face's tokenizer turns them into their single ids; tk_chat
   does the same (text from the user or from tools goes through tk_text, where they stay text). */
static struct { const char *s; int len, id; } g_added[1024];
static int g_nadded;
static void added_init(const Tokenizer *tok, int first, int V) {
    for (int id = first; id >= 0 && id < V && g_nadded < 1024; id++) {
        int len; const uint8_t *b = tok_bytes(tok, id, &len);
        if (len > 1 && b[0] == '<') { g_added[g_nadded].s = (const char *)b; g_added[g_nadded].len = len; g_added[g_nadded].id = id; g_nadded++; }
    }
}
static void tk_chat(Toks *t, const Tokenizer *tok, const char *s) {
    const char *run = s;
    for (const char *p = s; *p;) {
        int best = -1;
        if (*p == '<')
            for (int k = 0; k < g_nadded; k++)
                if (!strncmp(p, g_added[k].s, g_added[k].len) && (best < 0 || g_added[k].len > g_added[best].len)) best = k;
        if (best < 0) { p++; continue; }
        tk_text_n(t, tok, run, (size_t)(p - run));
        tk_push(t, g_added[best].id);
        p += g_added[best].len;
        run = p;
    }
    tk_text_n(t, tok, run, strlen(run));
}

typedef struct { int im_start, im_end, eot, think, think_end, img, vstart, vend, tc, tc_end, tr, tr_end, added0; } Special;
static Special SP;
static int g_eom = -1;   /* Llama 3.1+: <|eom_id|> ends a message that expects a tool answer (a tool call) */
static int g_bench_no_eos = 0;
static int is_stop(int id) { if (g_bench_no_eos) return 0; return id == SP.im_end || id == SP.eot || id == g_eom; }

/* An image inside the prompt: rows*cols vectors that replace <|image_pad|> tokens. */
typedef struct { int at, rows, cols; float *emb; } ImgSpan;
typedef struct { ImgSpan s[16]; int n; } Images;

/* Inkling-2: a turn is <|message_ROLE|><|content_text|>text<|end_message|>, the model answers after <|message_model|><|content_text|> */
static int g_ink;
/* LlamaForCausalLM models (FAMILY_LLAMA): ChatML (MiniCPM5-1B / 2B, SmolLM, ...) or Llama-3 headers (<|start_header_id|>role<|end_header_id|>\n\n ... <|eot_id|>);
   the converter stores which, see C_CHAT in model.h */
static int g_llama3, g_lfm3, g_chat_flags, g_chat_bos = -1, g_hdr_end = -1;
static int g_tools_json;   /* Llama 3.1+: {"name": "...", "parameters": {...}} as the whole answer; the tool list is in the first user message */
static char *g_tools_hold;  /* ... the text that goes in front of the first user message */
static int g_env_ipython;   /* ... and "Environment: ipython" in the system header */
static int g_llama_think;   /* the template has a <think> switch (enable_thinking) */
static const char *g_default_system;   /* the template's own system prompt when there is none (SmolLM2) */
static int g_low_special;   /* the template's words sit at the start of the vocabulary (SmolLM2): they are hidden by their special flag, not by their number */
static int g_think_unset;   /* ... and effort = auto: write no <think> tag at all (what the template does without enable_thinking) */
/* The [INST] / Zephyr templates (Mistral, Llama 2, TinyLlama). g_sys_hold: the system prompt that goes into a user turn (the first one; Mistral v0.3's template
   puts it into the last one, the server arranges that). */
static int g_kind, g_bos_id = -1, g_eos_id = -1, g_inst = -1, g_inst_end = -1;
static ToolFormatKind g_tool_fmt = TOOL_FMT_NONE;
static int g_mis_at = -1, g_mis_at_end = -1, g_mis_tc = -1, g_mis_tr = -1, g_mis_tr_end = -1;
static int g_phi_sys = -1, g_phi_user = -1, g_phi_asst = -1, g_si_effort = 0;
static const char *si_effort_level(const char *e) {
    if (!e || !e[0] || !strcmp(e, "auto") || !strcmp(e, "on") || !strcmp(e, "medium")) return "medium";
    if (!strcmp(e, "off") || !strcmp(e, "none") || !strcmp(e, "minimal")) return "none";
    if (!strcmp(e, "low")) return "low";
    return "high";
}
static const char *g_sys_hold, *g_role = "";
static int g_gemma_think;   /* Gemma 4 (CHAT_KIND_GEMMA4): the system turn starts with <|think|> (enable_thinking) */
static int g_tek_sys = -1, g_tek_sys_end = -1, g_tek_ms = -1, g_tek_ms_end = -1;
static int g_tek_first_user, g_tek_skip_think;
static const char *g_tek_effort;
static int g_keep_lead;   /* Llama 2: the template strips (system block + question) as a whole, so a question after a system block keeps its leading spaces */
static void kind_turn_start(Toks *t, const Tokenizer *tok, const char *role) {
    int user = !strcmp(role, "user"), asst = !strcmp(role, "assistant");
    g_role = user ? "user" : asst ? "assistant" : "system";
    switch (g_kind) {
    case CHAT_KIND_MISTRAL3:   /* [INST] system\n\n question[/INST] answer</s> */
        if (user) { tk_push(t, g_inst); tk_text(t, tok, " "); if (g_sys_hold) { tk_text(t, tok, g_sys_hold); tk_text(t, tok, "\n\n"); g_sys_hold = NULL; } }
        else if (asst) tk_text(t, tok, " ");
        break;
    case CHAT_KIND_TEKKEN:     /* <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]...</s> */
        if (user) {
            if (g_tek_first_user) {
                g_tek_first_user = 0;
                if (g_tek_effort && g_tek_effort[0] && g_tek_ms >= 0 && g_tek_ms_end >= 0) {
                    char ms[96];
                    snprintf(ms, sizeof ms, "{\"reasoning_effort\": \"%s\"}", g_tek_effort);
                    tk_push(t, g_tek_ms);
                    tk_text(t, tok, ms);
                    tk_push(t, g_tek_ms_end);
                }
            }
            tk_push(t, g_inst);
        } else if (!asst && g_tek_sys >= 0) {
            tk_push(t, g_tek_sys);
        }
        break;
    case CHAT_KIND_MISTRAL1:   /* [INST] question [/INST]answer</s> (no system prompt in this template: it goes in front of the first question) */
        if (user) { tk_text(t, tok, "[INST] "); if (g_sys_hold) { tk_text(t, tok, g_sys_hold); tk_text(t, tok, "\n\n"); g_sys_hold = NULL; } }
        break;
    case CHAT_KIND_LLAMA2:     /* <s>[INST] <<SYS>>\nsystem\n<</SYS>>\n\nquestion [/INST] answer </s> */
        if (user) {
            tk_push(t, g_bos_id); tk_text(t, tok, "[INST] "); g_keep_lead = g_sys_hold != NULL;
            if (g_sys_hold) { tk_text(t, tok, "<<SYS>>\n"); tk_text(t, tok, g_sys_hold); tk_text(t, tok, "\n<</SYS>>\n\n"); g_sys_hold = NULL; }
        } else if (asst) tk_text(t, tok, " ");
        break;
    case CHAT_KIND_GEMMA4:     /* <|turn>user\nquestion<turn|>\n<|turn>model\nanswer<turn|>\n */
        tk_push(t, g_inst); tk_text(t, tok, asst ? "model" : g_role); tk_text(t, tok, "\n");
        break;
    case CHAT_KIND_PHI3:       /* <|system|>system<|end|><|user|>question<|end|><|assistant|>answer<|end|> */
        tk_push(t, user ? g_phi_user : asst ? g_phi_asst : g_phi_sys);
        t->spm_started = 0;    /* HF Prepend('▁') applies to each segment after <|role|> */
        break;
    case CHAT_KIND_MUSE:       /* <|start|>role<|message|>...<|eot|> (assistant generation prompt: <|start|>assistant) */
        tk_push(t, g_inst); tk_text(t, tok, g_role);
        if (!asst) tk_push(t, g_phi_sys); /* g_phi_sys holds <|message|> for CHAT_KIND_MUSE */
        break;
    case CHAT_KIND_BITNET:     /* <|begin_of_text|>System: ...<|eot_id|>User: ...<|eot_id|>Assistant: ...<|eot_id|> */
        tk_text(t, tok, user ? "User: " : asst ? "Assistant: " : "System: ");
        break;
    case CHAT_KIND_ZEPHYR: {   /* <|user|>\nquestion</s><|assistant|>\nanswer</s> */
        char h[32]; snprintf(h, sizeof h, "<|%s|>\n", g_role); tk_text(t, tok, h);
        break;
    }
    }
}
static void kind_turn_end(Toks *t, const Tokenizer *tok) {
    int user = !strcmp(g_role, "user");
    switch (g_kind) {
    case CHAT_KIND_MISTRAL3: tk_push(t, user ? g_inst_end : g_eos_id); break;
    case CHAT_KIND_TEKKEN:   tk_push(t, user ? g_inst_end : (!strcmp(g_role, "system") && g_tek_sys_end >= 0) ? g_tek_sys_end : g_eos_id); break;
    case CHAT_KIND_MISTRAL1: if (user) tk_text(t, tok, " [/INST]"); else tk_push(t, g_eos_id); break;
    case CHAT_KIND_LLAMA2:   if (user) tk_text(t, tok, " [/INST]"); else { tk_text(t, tok, " "); tk_push(t, g_eos_id); } break;
    case CHAT_KIND_GEMMA4:   tk_push(t, g_inst_end); tk_text(t, tok, "\n"); break;
    case CHAT_KIND_PHI3:     tk_push(t, g_eos_id); break;
    case CHAT_KIND_MUSE:     tk_push(t, g_inst_end); break;
    case CHAT_KIND_BITNET:   tk_push(t, g_eos_id); break;
    default:                 tk_push(t, g_eos_id); tk_text(t, tok, "\n"); break;   /* Zephyr: <|user|>\nquestion</s>\n */
    }
}
static void turn_start(Toks *t, const Tokenizer *tok, const char *role) {
    if (g_kind) { kind_turn_start(t, tok, role); return; }
    if (g_llama3) {
        g_role = !strcmp(role, "user") ? "user" : !strcmp(role, "assistant") ? "assistant" : "system";
        tk_push(t, SP.im_start); tk_text(t, tok, role); tk_push(t, g_hdr_end); tk_defer(t, tok, "\n\n");
        return;
    }
    if (g_ink) {
        static const char *roles[][2] = {{"user", "<|message_user|>"}, {"assistant", "<|message_model|>"}, {"system", "<|message_system|>"}, {"tool", "<|message_tool|>"}};
        for (int i = 0; i < 4; i++) if (!strcmp(role, roles[i][0])) { tk_push(t, tok_special(tok, roles[i][1])); break; }
        tk_push(t, tok_special(tok, "<|content_text|>"));
        return;
    }
    tk_push(t, SP.im_start);
    if (g_joint) { char h[48]; snprintf(h, sizeof h, "%s\n", role); tk_defer(t, tok, h); }
    else { tk_text(t, tok, role); tk_text(t, tok, "\n"); }
}
static void turn_end(Toks *t, const Tokenizer *tok) {
    if (g_kind) { kind_turn_end(t, tok); return; }
    tk_push(t, SP.im_end); if (!g_ink && !g_llama3) tk_text(t, tok, "\n");
}
/* the text of a message: the Llama-3 template strips it (content | trim) */
static void tk_content(Toks *t, const Tokenizer *tok, const char *s) {
    if (g_tools_hold && !strcmp(g_role, "user")) { tk_text(t, tok, g_tools_hold); free(g_tools_hold); g_tools_hold = NULL; }   /* Llama 3.1+: the tools go in front of the first question */
    if (g_kind == CHAT_KIND_PHI3) {
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
        tk_text(t, tok, s);
        return;
    }
    if (!g_llama3 && g_kind != CHAT_KIND_LLAMA2 && g_kind != CHAT_KIND_GEMMA4 && g_kind != CHAT_KIND_BITNET) { tk_text(t, tok, s); return; }   /* (the Llama-2, Gemma 4 and BitNet templates strip it as well) */
    if (!(g_kind == CHAT_KIND_LLAMA2 && g_keep_lead)) while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
    g_keep_lead = 0;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    tk_text_n(t, tok, s, n);
}

/* ================================================================ tool calls while writing */
#define GRAY "\x1b[90m"
#define RESET "\x1b[0m"
#define CYAN "\x1b[36m"

enum { GH_WIDE, GH_BOUNDARY, GH_STATE, GH_EMPTY, GH_MODEL, GH_FALLBACK_REASONS };

/* Follows the answer word by word: notices tool calls (<tool_call> ... </tool_call>, or a
   bare <function=...> at the start of a line), keeps their text, and with the filter on
   lets the model write only words that keep the call valid. */
typedef struct {
    Tools *tools; Model *m;
    int filter, in_call, thinking, bare, started;   /* started: Llama 3.1+: the first non-blank character of the answer has been seen */
    int no_calls;                        /* the limit of calls is reached: no new ones */
    int force_call, allow_gemma_think;   /* tool_choice required/forced enforcement */
    char force_pfx[192];
    int force_pfx_len, force_pfx_pos;
    CallFilter f;
    char *buf; size_t n, cap;            /* the call being written */
    char tail[24]; int ntail;            /* the last bytes outside calls (to spot a bare <function=) */
    char *calls[16]; int ncalls;         /* finished calls of this answer */
    GbnfSampler *gbnf;                   /* Wave C1.1: optional GBNF / JSON-Schema PDA masker */
    int eos_ids[6], n_eos;               /* stop token IDs allowed only when gbnf->can_end */
    struct {
        int report;
        const char *state;
        unsigned avoided, forced, fallback, reason[GH_FALLBACK_REASONS];
        double closed[16], first_valid;
    } grammar;
} CallState;

/* MiniCPM5's tool format: <function name="NAME"><param name="P">VALUE</param>...</function> (values with <, & or a newline in <![CDATA[...]]>). The call is
   translated to the <function=NAME> / <parameter=P> form that tools_parse reads. */
static int g_tools_xml;
#define XML_OPEN "<function name=\""
/* Llama 3.1+: {"name": "NAME", "parameters": {...}} -> the <function=NAME> / <parameter=P> form that tools_parse reads */
static char *json_call_to_qwen(const char *s) {
    cJSON *j = server_json_parse(s);
    const cJSON *nm = j ? cJSON_GetObjectItemCaseSensitive(j, "name") : NULL, *pr = j ? cJSON_GetObjectItemCaseSensitive(j, "parameters") : NULL;
    if (j && !pr) pr = cJSON_GetObjectItemCaseSensitive(j, "arguments");
    if (j && !nm) {   /* small models copy the tool list's layout: {"type": "function", "function": "NAME" (or {"name": ...}), "parameters": {...}} */
        const cJSON *fn = cJSON_GetObjectItemCaseSensitive(j, "function");
        if (cJSON_IsString(fn)) nm = fn;
        else if (cJSON_IsObject(fn)) { nm = cJSON_GetObjectItemCaseSensitive(fn, "name"); if (!pr) pr = cJSON_GetObjectItemCaseSensitive(fn, "parameters"); }
    }
    size_t cap = strlen(s) + 256, n = 0;
    char *o = (char *)malloc(cap);
#define PUT(p, l) do { size_t l_ = (l); if (n + l_ + 1 > cap) { cap = (n + l_ + 1) * 2; o = (char *)realloc(o, cap); } memcpy(o + n, (p), l_); n += l_; } while (0)
    if (!cJSON_IsString(nm)) { o[0] = 0; cJSON_Delete(j); return o; }
    PUT("<function=", 10); PUT(nm->valuestring, strlen(nm->valuestring)); PUT(">\n", 2);
    for (const cJSON *p = cJSON_IsObject(pr) ? pr->child : NULL; p; p = p->next) {
        PUT("<parameter=", 11); PUT(p->string, strlen(p->string)); PUT(">\n", 2);
        if (cJSON_IsString(p)) PUT(p->valuestring, strlen(p->valuestring));
        else { char *v = cJSON_PrintUnformatted(p); PUT(v, strlen(v)); free(v); }
        PUT("\n</parameter>\n", 15);
    }
    PUT("</function>", 11);
#undef PUT
    o[n] = 0;
    cJSON_Delete(j);
    return o;
}
static char *xml_call_to_qwen(const char *s) {
    size_t cap = strlen(s) + 256, n = 0;
    char *o = (char *)malloc(cap);
#define PUT(p, l) do { if (n + (l) + 1 > cap) { cap = (n + (l) + 1) * 2; o = (char *)realloc(o, cap); } memcpy(o + n, (p), (l)); n += (l); } while (0)
    const char *p = strstr(s, XML_OPEN);
    if (!p) { o[0] = 0; return o; }
    p += strlen(XML_OPEN);
    const char *q = strchr(p, '"');
    PUT("<function=", 10); if (q) PUT(p, (size_t)(q - p)); PUT(">\n", 2);
    p = q ? strchr(q, '>') : NULL;
    if (p) p++;
    while (p && *p) {
        const char *pp = strstr(p, "<param name=\"");
        const char *fe = strstr(p, "</function>");
        if (!pp || (fe && fe < pp)) break;
        pp += 13;
        const char *qq = strchr(pp, '"'), *gt = qq ? strchr(qq, '>') : NULL;
        if (!gt) break;
        const char *v0 = gt + 1, *v1 = strstr(v0, "</param>");
        if (!strncmp(v0, "<![CDATA[", 9)) { const char *e = strstr(v0 + 9, "]]>"); if (e) { v0 += 9; v1 = e; } }
        const char *pe = strstr(v0, "</param>");
        if (!v1) v1 = pe ? pe : v0 + strlen(v0);
        PUT("<parameter=", 11); PUT(pp, (size_t)(qq - pp)); PUT(">\n", 2); PUT(v0, (size_t)(v1 - v0)); PUT("\n</parameter>\n", 15);
        p = pe ? pe + 8 : v1 + strlen(v1);
    }
    PUT("</function>", 11);
#undef PUT
    o[n] = 0;
    return o;
}
static char *str_dup(const char *x) { size_t n = strlen(x) + 1; char *d = (char *)malloc(n); memcpy(d, x, n); return d; }
static void cs_put(CallState *cs, const char *b, size_t n) {
    if (cs->n + n + 1 > cs->cap) { cs->cap = (cs->n + n + 1) * 2 + 256; cs->buf = (char *)realloc(cs->buf, cs->cap); }
    memcpy(cs->buf + cs->n, b, n); cs->n += n; cs->buf[cs->n] = 0;
}
static void cs_init_eos(CallState *cs) {
    if (!cs) return;
    cs->n_eos = 0;
    int cands[5] = { SP.im_end, SP.eot, g_eos_id, g_eom,
                     (g_kind == CHAT_KIND_GEMMA4 || g_kind == CHAT_KIND_MUSE) ? g_inst_end : -1 };
    for (int i = 0; i < 5 && cs->n_eos < 6; i++) {
        if (cands[i] < 0) continue;
        int dup = 0;
        for (int j = 0; j < cs->n_eos; j++) if (cs->eos_ids[j] == cands[i]) { dup = 1; break; }
        if (!dup) cs->eos_ids[cs->n_eos++] = cands[i];
    }
}
static void cs_start(CallState *cs, int thinking) {
    for (int i = 0; i < cs->ncalls; i++) free(cs->calls[i]);
    cs->ncalls = 0; cs->in_call = 0; cs->thinking = thinking; cs->bare = 0; cs->started = 0;
    cs->tail[0] = '\n'; cs->ntail = 1;
    if (cs->gbnf) gbnf_sampler_reset(cs->gbnf);
}
static void cs_begin(CallState *cs, int bare) {
    cs->in_call = 1; cs->bare = bare; cs->n = 0;
    cf_init(&cs->f);
    if (bare) { cs_put(cs, "<function=", 10); cf_feed(&cs->f, cs->tools, "<function=", 10); }
}
static void cs_end(CallState *cs) {
    if (cs->in_call && cs->ncalls < 16) {
        cs_put(cs, "", 0);
        if (cs->bare == 4) {
            char *mcalls[16] = {0};
            int nm = mistral_calls_to_qwen(cs->buf, mcalls, 16 - cs->ncalls);
            for (int i = 0; i < nm; i++) cs->calls[cs->ncalls++] = mcalls[i];
        } else {
            char *c = cs->bare == 2 ? xml_call_to_qwen(cs->buf) : cs->bare == 3 ? json_call_to_qwen(cs->buf) : str_dup(cs->buf);
            if (cs->bare == 3 && !c[0]) free(c);   /* JSON that is not a call */
            else {
                if (cs->grammar.report)
                    cs->grammar.closed[cs->ncalls] = cs->bare <= 1 && cf_done(&cs->f) ? now_sec() : -1.0;
                cs->calls[cs->ncalls++] = c;
            }
        }
    }
    cs->in_call = 0; cs->tail[0] = '\n'; cs->ntail = 1;
}
/* a word that is now part of the answer */
static void cs_feed(CallState *cs, const Tokenizer *tok, int id) {
    if (!cs) return;
    if (id == SP.think) { cs->thinking = 1; return; }
    if (id == SP.think_end) { cs->thinking = 0; cs->tail[0] = '\n'; cs->ntail = 1; return; }
    if (cs->gbnf && !cs->thinking && id >= 0 && id < SP.added0 && !(g_low_special && tok->is_special[id])) {
        int is_e = 0;
        for (int e = 0; e < cs->n_eos; e++) if (cs->eos_ids[e] == id) { is_e = 1; break; }
        if (!is_e) {
            int glen = 0; const uint8_t *gb = tok_bytes(tok, id, &glen);
            if (glen > 0) gbnf_accept_bytes(cs->gbnf, gb, glen);
        }
    }
    if (!cs->thinking && cs->force_pfx_pos < cs->force_pfx_len && id >= 0 && id < SP.added0) {
        int flen = 0; tok_bytes(tok, id, &flen);
        if (flen > 0) {
            cs->force_pfx_pos += flen;
            if (cs->force_pfx_pos > cs->force_pfx_len) cs->force_pfx_pos = cs->force_pfx_len;
        }
    }
    if (!cs->in_call) {
        if (cs->thinking) return;
        if (g_tool_fmt == TOOL_FMT_MISTRAL && g_mis_tc >= 0 && id == g_mis_tc) {
            if (!cs->no_calls) { cs->in_call = 1; cs->bare = 4; cs->n = 0; cf_init(&cs->f); cs->f.st = -1; }
            return;
        }
        if (id == SP.tc) { if (!cs->no_calls) cs_begin(cs, 0); return; }
        if (id >= SP.added0) { cs->ntail = 0; return; }
        int len; const uint8_t *b = tok_bytes(tok, id, &len);
        if (g_tools_json && !cs->started) {   /* Llama 3.1+: an answer that starts with { is a tool call (it ends with the answer) */
            for (int i = 0; i < len; i++) {
                if (b[i] == ' ' || b[i] == '\n' || b[i] == '\t' || b[i] == '\r') continue;
                cs->started = 1;
                if (b[i] == '{' && !cs->no_calls) { cs->in_call = 1; cs->bare = 3; cs->n = 0; cf_init(&cs->f); cs->f.st = -1; cs_put(cs, (const char *)b + i, (size_t)(len - i)); return; }
                break;
            }
        }
        for (int i = 0; i < len; i++) {
            if (cs->ntail == (int)sizeof cs->tail) { memmove(cs->tail, cs->tail + 1, sizeof cs->tail - 1); cs->ntail--; }
            cs->tail[cs->ntail++] = (char)b[i];
        }
        if (g_tool_fmt == TOOL_FMT_MISTRAL && cs->ntail >= 12 && !memcmp(cs->tail + cs->ntail - 12, "[TOOL_CALLS]", 12) && !cs->no_calls) {
            cs->in_call = 1; cs->bare = 4; cs->n = 0; cf_init(&cs->f); cs->f.st = -1;
            return;
        }
        if (cs->ntail >= 11 && !memcmp(cs->tail + cs->ntail - 11, "\n<function=", 11) && !cs->no_calls) cs_begin(cs, 1);
        if (g_tools_xml && cs->ntail >= 16 && !memcmp(cs->tail + cs->ntail - 16, XML_OPEN, 16) && !cs->no_calls) {   /* <function name=" */
            cs->in_call = 1; cs->bare = 2; cs->n = 0; cf_init(&cs->f); cs->f.st = -1;
            cs_put(cs, XML_OPEN, 16);
        }
        return;
    }
    if (id == SP.tc_end) { cs_end(cs); return; }
    int len; const uint8_t *b = tok_bytes(tok, id, &len);
    if (id >= SP.added0) len = 0;
    cs_put(cs, (const char *)b, (size_t)len);
    if (cs->bare == 3 || cs->bare == 4) return;   /* the call is the rest of the answer */
    if (cs->bare == 2) {   /* the call ends with </function> */
        if (cs->n >= 11 && !memcmp(cs->buf + cs->n - 11, "</function>", 11)) cs_end(cs);
        return;
    }
    if (cs->bare == 1 && SP.tc_end < 0) {
        if (cs->n >= 11 && !memcmp(cs->buf + cs->n - 11, "</function>", 11)) { cs_end(cs); return; }
    }
    if (cs->f.st >= 0) cf_feed(&cs->f, cs->tools, (const char *)b, len);
}
/* may the model write word id now? */
static int cs_allows(CallState *cs, const Tokenizer *tok, int id) {
    if (id == SP.tc_end) return cf_done(&cs->f);
    if (id == SP.im_end) return cs->bare && cf_done(&cs->f);
    if (id >= SP.added0) return 0;
    int len; const uint8_t *b = tok_bytes(tok, id, &len);
    if (len <= 0) return 0;
    CallFilter g = cs->f;
    return cf_feed(&g, cs->tools, (const char *)b, len) == 0;
}
/* Constrained requests score a full target head. Never prune to CHECK_MAX
   before checking legality: admissible low-rank words can carry nucleus mass. */
static void cs_mask(CallState *cs, const Tokenizer *tok, float *lg) {
    if (!cs) return;
    if (cs->gbnf && !cs->thinking) {
        gbnf_mask_logits(cs->gbnf, tok, model_vocab(cs->m), SP.added0, g_low_special, cs->eos_ids, cs->n_eos, lg);
        return;
    }
    if (cs->no_calls && !cs->in_call && SP.tc >= 0) lg[SP.tc] = -INFINITY;
    if (cs->force_call && cs->ncalls == 0 && !cs->thinking) {
        if (g_tool_fmt == TOOL_FMT_MISTRAL && g_mis_tc >= 0 && !cs->in_call) {
            int V = model_vocab(cs->m);
            if (g_mis_tc < V) {
                if (!isfinite(lg[g_mis_tc])) lg[g_mis_tc] = 0.0f;
                for (int i = 0; i < V; ++i)
                    if (i != g_mis_tc) lg[i] = -INFINITY;
                return;
            }
        }
        if (SP.tc >= 0 && !cs->in_call && cs->force_pfx_len == 0) {
            int V = model_vocab(cs->m);
            if (SP.tc < V) {
                if (!isfinite(lg[SP.tc])) lg[SP.tc] = 0.0f;
                for (int i = 0; i < V; ++i)
                    if (i != SP.tc) lg[i] = -INFINITY;
                return;
            }
        } else if (cs->force_pfx_pos < cs->force_pfx_len) {
            const char *rem_s = cs->force_pfx + cs->force_pfx_pos;
            int rem_n = cs->force_pfx_len - cs->force_pfx_pos;
            int V = model_vocab(cs->m), lim = SP.added0 < V ? SP.added0 : V, any_ok = 0;
            for (int i = 0; i < lim; ++i) {
                if (!isfinite(lg[i])) continue;
                int len = 0; const uint8_t *b = tok_bytes(tok, i, &len);
                int cmp_n = len < rem_n ? len : rem_n;
                if (len > 0 && memcmp(b, rem_s, (size_t)cmp_n) == 0) { any_ok = 1; break; }
            }
            if (any_ok) {
                for (int i = 0; i < V; ++i) {
                    if (!isfinite(lg[i])) continue;
                    if (cs->allow_gemma_think && cs->force_pfx_pos == 0 && i == SP.think) continue;
                    if (i >= lim) { lg[i] = -INFINITY; continue; }
                    int len = 0; const uint8_t *b = tok_bytes(tok, i, &len);
                    int cmp_n = len < rem_n ? len : rem_n;
                    if (len <= 0 || memcmp(b, rem_s, (size_t)cmp_n) != 0) lg[i] = -INFINITY;
                }
                return;
            }
        }
    }
    if (!cs->filter) return;
    if (!cs->in_call) {
        if (SP.tc_end >= 0) lg[SP.tc_end] = -INFINITY;
        if (SP.tr >= 0) lg[SP.tr] = -INFINITY;
        if (SP.tr_end >= 0) lg[SP.tr_end] = -INFINITY;
        return;
    }
    for (int i = 0, V = model_vocab(cs->m); i < V; ++i)
        if (isfinite(lg[i]) && !cs_allows(cs, tok, i)) lg[i] = -INFINITY;
}

/* Return only a COMPLETE ascending ID set. First-byte rejection is sound
   because cf_feed never repairs a rejected prefix. Distinct IDs and alternate
   BPE divisions are visited separately; no encoded text is ever enqueued. */
static int grammar_ids(CallState *cs, const Tokenizer *tok, int V, int ids[MODEL_GRAMMAR_HEAD_MAX], int *reason) {
    unsigned char starts[256];
    if (tok->n_vocab != V || cs->thinking || cs->bare > 1) { *reason = GH_BOUNDARY; return 0; }
    int prefix = cf_grammar_head_starts(&cs->f, cs->tools, starts);
    if (prefix <= 0) { *reason = prefix < 0 ? GH_WIDE : GH_STATE; return 0; }
    int n = 0;
    for (int i = 0; i < V; ++i) {
        if (i == SP.tc_end || i == SP.im_end) {
            /* Usually impossible in the eligible states. Keep marker handling
               tied to the actual mask, rather than assuming ID layout. */
            if (cs_allows(cs, tok, i)) { *reason = GH_BOUNDARY; return 0; }
            continue;
        }
        if (i >= SP.added0) continue;
        int len; const uint8_t *b = tok_bytes(tok, i, &len);
        if (len <= 0 || !starts[b[0]] || !cs_allows(cs, tok, i)) continue;
        if (n == MODEL_GRAMMAR_HEAD_MAX) { *reason = GH_WIDE; return 0; }
        if (!cf_grammar_head_piece(&cs->f, cs->tools, (const char *)b, len)) {
            *reason = GH_BOUNDARY;
            return 0;
        }
        ids[n++] = i;
    }
    *reason = n ? GH_MODEL : GH_EMPTY;
    return n;
}

/* Confirm readiness only downstream of the existing parser, and never parse
   twice. The stored instant is grammar closure, not first streamed tool bytes,
   parse/approval completion, or network delivery. */
static void grammar_valid(CallState *cs, int i) {
    if (cs->grammar.report && cs->grammar.first_valid < 0 && cs->grammar.closed[i] >= 0)
        cs->grammar.first_valid = cs->grammar.closed[i];
}
static void grammar_report(const CallState *cs, int success, double start, const char *scope) {
    if (!cs || !cs->grammar.report) return;
    fprintf(stderr, "GRAMMAR_HEAD state=%s full_head_avoided=%u forced_tokens=%u fallback_rows=%u"
                    " wide=%u unsafe_boundary=%u free_or_unproven_state=%u empty=%u model_rejected=%u"
                    " first_complete_valid_scope=%s first_complete_valid_s=",
            cs->grammar.state ? cs->grammar.state : "not-started",
            cs->grammar.avoided, cs->grammar.forced, cs->grammar.fallback,
            cs->grammar.reason[GH_WIDE], cs->grammar.reason[GH_BOUNDARY], cs->grammar.reason[GH_STATE],
            cs->grammar.reason[GH_EMPTY], cs->grammar.reason[GH_MODEL], scope);
    if (success && cs->grammar.first_valid >= start)
        fprintf(stderr, "%.6f\n", cs->grammar.first_valid - start);
    else fputs("unknown\n", stderr);
}

/* ================================================================ generation */

enum { SPEC_KIND_NONE = 0, SPEC_KIND_MTP = 1, SPEC_KIND_COPY = 2, SPEC_KIND_DRAFT_MODEL = 3,
       SPEC_KIND_SOLOSPEC = 4, SPEC_KIND_DFLASH = 5, SPEC_KIND_HYBRID = 6, SPEC_KIND_SELFSPEC = 7 };
typedef struct { long drafted, accepted, steps; int kind; } SpecStats;

/* Generated-byte routing is scalar-complete even when a tokenizer splits a Unicode
   scalar between tokens. Carry at most three bytes; never send an orphaned fragment
   through an ANSI/think/tool boundary or the HTTP router. */
typedef struct { unsigned char tail[4]; size_t n; int interrupted; } UtfRoute;
typedef int (*UtfChunk)(void *, const char *, size_t); /* return nonzero after a stop */
static size_t utf_width(unsigned c) {
    return c < 0x80 ? 1 : c >= 0xc2 && c <= 0xdf ? 2 :
           c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0;
}
static int utf_cont(unsigned lead, unsigned c, size_t i) {
    if ((c & 0xc0) != 0x80) return 0;
    return i != 1 || !((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c > 0x9f) ||
                      (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c > 0x8f));
}
static void utf_boundary(UtfRoute *u, int mode) {
    if (u->n) u->interrupted |= 1 << mode;
    u->n = 0;
}
static void utf_route(UtfRoute *u, const unsigned char *s, size_t n, const int *mode, int no_nul,
                      UtfChunk chunk, void *ctx) {
    if (u->n) {
        size_t width = utf_width(u->tail[0]);
        while (n && u->n < width && utf_cont(u->tail[0], *s, u->n)) {
            u->tail[u->n++] = *s++; --n;
        }
        if (u->n == width) {
            u->n = 0;
            if (chunk(ctx, (const char *)u->tail, width)) return;
        }
        else if (!n) return;
        else utf_boundary(u, *mode);  /* retry this byte, which could start a whole scalar */
    }
    size_t at = 0, start = 0;
    while (at < n) {
        /* HTTP's byte-oriented stop matcher and JSON sink cannot represent a
           literal NUL. Drop it and flag the broken transport text, not its suffix. */
        size_t width = no_nul && !s[at] ? 0 : utf_width(s[at]), i = 1;
        if (width) {
            while (i < width && i < n - at && utf_cont(s[at], s[at + i], i)) ++i;
            if (i == width) { at += width; continue; }
        }
        if (at > start && chunk(ctx, (const char *)s + start, at - start)) return;
        if (width && i == n - at) { memcpy(u->tail, s + at, i); u->n = i; return; }
        u->interrupted |= 1 << *mode;
        at += i; start = at;   /* drop only the bad lead and its valid continuation prefix */
    }
    if (at > start) (void)chunk(ctx, (const char *)s + start, at - start);
}
static int delivery_ws(unsigned ch) { return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r'; }
#define OBSERVE_JSON_MAX ((size_t)1024 * 1024)
static int delivery_visible(const char *s, size_t n) {
    const unsigned char *b = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {
        unsigned c = b[i];
        if (!c || delivery_ws(c) || c == 0x0b || c == 0x0c) { ++i; continue; }
        if (n - i >= 2 && c == 0xc2 && (b[i+1] == 0x85 || b[i+1] == 0xa0)) { i += 2; continue; }
        if (n - i >= 3 &&
            ((c == 0xe1 && b[i+1] == 0x9a && b[i+2] == 0x80) ||
             (c == 0xe2 && b[i+1] == 0x80 && ((b[i+2] >= 0x80 && b[i+2] <= 0x8a) ||
                                              b[i+2] == 0xa8 || b[i+2] == 0xa9 || b[i+2] == 0xaf)) ||
             (c == 0xe2 && b[i+1] == 0x81 && b[i+2] == 0x9f) ||
             (c == 0xe3 && b[i+1] == 0x80 && b[i+2] == 0x80))) { i += 3; continue; }
        return 1;
    }
    return 0;
}
/* An observational syntax scanner: no DOM, locale, schema evaluation or global
   cJSON parse-error state on the engine thread. Bound both bytes and recursion. */
typedef struct { const char *at, *end; int capped; } JsonObservation;
static void jo_ws(JsonObservation *j) {
    while (j->at < j->end && delivery_ws((unsigned char)*j->at)) ++j->at;
}
static int jo_take(JsonObservation *j, char c) {
    if (j->at == j->end || *j->at != c) return 0;
    ++j->at; return 1;
}
static int jo_string(JsonObservation *j) {
    if (!jo_take(j, '"')) return 0;
    while (j->at < j->end) {
        unsigned char c = (unsigned char)*j->at++;
        if (c == '"') return 1;
        if (c < 0x20) return 0;
        if (c != '\\') continue;
        if (j->at == j->end) return 0;
        c = (unsigned char)*j->at++;
        if (c == 'u') {
            for (int i = 0; i < 4; ++i) {
                if (j->at == j->end) return 0;
                c = (unsigned char)*j->at++;
                if (!(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f') && !(c >= 'A' && c <= 'F')) return 0;
            }
        } else if (!c || !strchr("\"\\/bfnrt", c)) return 0;
    }
    return 0;
}
static int jo_digits(JsonObservation *j) {
    const char *start = j->at;
    while (j->at < j->end && *j->at >= '0' && *j->at <= '9') ++j->at;
    return j->at != start;
}
static int jo_value(JsonObservation *j, unsigned depth) {
    jo_ws(j);
    if (j->at == j->end) return 0;
    char c = *j->at;
    if (c == '"') return jo_string(j);
    if (c == '{' || c == '[') {
        if (depth == 128) { j->capped = 1; return 0; }
        ++j->at; jo_ws(j);
        char close = c == '{' ? '}' : ']';
        if (jo_take(j, close)) return 1;
        for (;;) {
            if (c == '{') { if (!jo_string(j)) return 0; jo_ws(j); if (!jo_take(j, ':')) return 0; }
            if (!jo_value(j, depth + 1)) return 0;
            jo_ws(j);
            if (jo_take(j, close)) return 1;
            if (!jo_take(j, ',')) return 0;
            jo_ws(j);
        }
    }
    if (c == 'n' || c == 't' || c == 'f') {
        const char *word = c == 'n' ? "null" : c == 't' ? "true" : "false";
        size_t n = c == 'f' ? 5 : 4;
        if ((size_t)(j->end - j->at) < n || memcmp(j->at, word, n)) return 0;
        j->at += n; return 1;
    }
    (void)jo_take(j, '-');
    if (!jo_take(j, '0') && !jo_digits(j)) return 0;
    if (jo_take(j, '.') && !jo_digits(j)) return 0;
    if (jo_take(j, 'e') || jo_take(j, 'E')) {
        if (!jo_take(j, '+')) (void)jo_take(j, '-');
        if (!jo_digits(j)) return 0;
    }
    return 1;
}
static ChatJson delivery_json(const char *s, size_t n, int observe) {
    if (!observe) return CHAT_JSON_NOT_REQUESTED;
    if (n > OBSERVE_JSON_MAX) return CHAT_JSON_UNKNOWN;
    if (!delivery_visible(s, n)) return CHAT_JSON_MISSING;
    JsonObservation j = {s, s + n, 0};
    int valid = jo_value(&j, 0);
    jo_ws(&j);
    return j.capped ? CHAT_JSON_UNKNOWN :
           valid && j.at == j.end ? CHAT_JSON_VALID : CHAT_JSON_INCOMPLETE_OR_INVALID;
}
static void delivery_finish(ChatDelivery *d) {
    if (d->end == CHAT_END_ERROR) d->outcome = CHAT_OUTPUT_ERROR;
    else if (d->end == CHAT_END_CANCELLED) d->outcome = CHAT_OUTPUT_CANCELLED;
    else if (d->visible && (d->interrupted_utf8 & (1 << 1))) d->outcome = CHAT_OUTPUT_INTERRUPTED_UTF8;
    else if (d->visible && d->json == CHAT_JSON_INCOMPLETE_OR_INVALID) d->outcome = CHAT_OUTPUT_PARTIAL_STRUCTURED;
    else if (d->visible && d->json == CHAT_JSON_UNKNOWN) d->outcome = CHAT_OUTPUT_STRUCTURED_UNKNOWN;
    else if (d->visible) d->outcome = CHAT_OUTPUT_ANSWER;
    else if (d->tools && !(d->interrupted_utf8 & (1 << 2))) d->outcome = CHAT_OUTPUT_TOOL_ONLY;
    else if (d->interrupted_utf8) d->outcome = CHAT_OUTPUT_INTERRUPTED_UTF8;
    else if (d->incomplete_tool) d->outcome = CHAT_OUTPUT_INCOMPLETE_TOOL;
    else if (d->reasoning) d->outcome = d->end == CHAT_END_BUDGET || d->end == CHAT_END_CONTEXT ?
                                               CHAT_OUTPUT_REASONING_EXHAUSTED : CHAT_OUTPUT_REASONING_ONLY;
    d->useful = d->outcome == CHAT_OUTPUT_ANSWER || d->outcome == CHAT_OUTPUT_TOOL_ONLY;
}
/* For legacy bare calls only, separate the answer prefix from syntax printed as
   text. Structured answers that aren't actual calls must remain observable. */
static size_t delivery_text_end(const char *s, size_t n, int bare, int call_seen) {
    if (!s || !call_seen) return n;
    if (bare == 3) {
        size_t k = 0;
        while (k < n && delivery_ws((unsigned char)s[k])) ++k;
        return k;
    }
    const char *mark = bare == 2 ? XML_OPEN : bare == 1 ? "<function=" : NULL;
    if (mark) {
        size_t ml = strlen(mark);
        for (size_t i = 0; i < n && ml <= n - i; ++i)
            if ((bare == 2 || !i || s[i-1] == '\n') && !memcmp(s + i, mark, ml)) return i;
    }
    return n;
}
/* Effective runtime identity for matched latency, frozen after model load.
   No model path, sampler stop text, prompt information, output, token IDs or
   private strings are read into the persistent representation. */
extern uint64_t model_repack_tag(const Model *m);    /* Wave 9B, load-time registry only */
static struct {
    uint64_t scope, file_stamp;
    int raw;
} latency_runtime;


#ifndef VKLLM_EXPERIMENT_RP4_Q4_NT2
#define VKLLM_EXPERIMENT_RP4_Q4_NT2 0
#endif
#ifndef VKLLM_EXPERIMENT_RP4_Q4_NT3
#define VKLLM_EXPERIMENT_RP4_Q4_NT3 0
#endif
#ifndef VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION
#define VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION 0
#endif
#ifndef VKLLM_EXPERIMENT_RP4_Q4_PREFILL8
#define VKLLM_EXPERIMENT_RP4_Q4_PREFILL8 0
#endif
#ifndef VKLLM_EXPERIMENT_Q8_PACK_GROUP
#define VKLLM_EXPERIMENT_Q8_PACK_GROUP 0
#endif
#ifndef VKLLM_EXPERIMENT_INDEX_PARTIAL
#define VKLLM_EXPERIMENT_INDEX_PARTIAL 0
#endif
#ifndef VKLLM_EXPERIMENT_MOE_INPUT_REUSE
#define VKLLM_EXPERIMENT_MOE_INPUT_REUSE 0
#endif
/* Stage 2 can alter both preload and request cost. Do not even open a
   Wave 9 history snapshot if its pilot configuration was supplied. The
   effective Model flag below also catches a future non-environment caller. */
static int runtime_weight_pilot_configured(void) {
    return getenv("VKLLM_CPU_EXPERT_MIB") || getenv("VKLLM_EXPERT_DEMAND_MIB") ||
           getenv("VKLLM_ENGRAM_COALESCE") ||
           getenv("VKLLM_Q8_MIN_CONTEXT") || getenv("VKLLM_DFLASH_REPLAY") ||
           getenv("VKLLM_DFLASH_PILOT");
}

static void latency_model_ready(const Model *m, const ModelOptions *o, const Settings *s,
                                const ModelGpuAdmission *a, const AutoGpuCollection *g,
                                int managed, AutoProfile profile, int serving, int sidecar) {
    SessionIdentity id=session_identity(m);
    if (session_features(m).weight_io || s->sustained_policy) return;
    const uint64_t image = history_build_stamp(), file = latency_file_stamp(m);
    const uint64_t repack = model_repack_tag(m);
    char cpu[256] = {0};
    cpu_brand(cpu, sizeof cpu);
    const char *isa = session_cpu_isa();
    uint64_t ram = sys_ram_total();
    int cores = cpu_count(), logical = cpu_threads();
    if (!image || !file || !repack || !*cpu || !isa || !*isa ||
        !ram || cores <= 0 || logical <= 0 || id.ndir <= 0 || !id.dir ||
        (size_t)id.ndir > SIZE_MAX / sizeof *id.dir || (managed && g->hw.fake))
        return;
    /* Sidecar/dynamic routing, spills, local model-control vectors and Inkling
       don't expose enough stable identity here. Unmanaged loaded Vulkan has
       no checked driver identity; don't open a device merely to learn it. */
    if (sidecar || (s->control_vector[0] && s->control_vector_scale != 0) || id.dflash ||
        id.solospec || id.looped || id.spill ||
        (id.accelerated && (id.c[C_EXPERTS] || model_gpu_head(m) || model_gpu_prefill_only(m))))
        return;
    int route = model_gpu_layers(m) > 0 ? 2 : id.accelerated || o->gpu_layers || o->gpu_prefill_only || o->draft_gpu_layers ||
                            (managed && g->decision.candidates) ? 1 : 0;
    if (route == 2 && (!managed || !a->expected || a->failed)) return;
    /* A failed/denied GPU selection with no driver fingerprint is not a
       precise match. Explicit CPU can be matched without a GPU or driver. */
    if (route == 1 && (!managed || !a->expected)) return;
    const int exp[] = {VKLLM_EXPERIMENT_RP4_Q4_NT2, VKLLM_EXPERIMENT_RP4_Q4_NT3,
                       VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION, VKLLM_EXPERIMENT_RP4_Q4_PREFILL8,
                       VKLLM_EXPERIMENT_Q8_PACK_GROUP, VKLLM_EXPERIMENT_INDEX_PARTIAL,
                       VKLLM_EXPERIMENT_MOE_INPUT_REUSE,
#ifdef VKLLM_KV_Q8_REFERENCE
                       1
#else
                       0
#endif
    };
    const uint64_t base[] = {image, file, repack, ram, (unsigned)cores, (unsigned)logical};
    const int opts[] = {route, managed, a->failed, profile, serving, model_ctx(m), id.B, id.Bcap, id.nthreads,
                        pool_size(), model_kv_type(m), id.qsp, id.qhot, id.engram_direct, id.gpu_first, id.gpu_last,
                        model_gpu_prefill_only(m), model_gpu_head(m), model_mtp_available(m), id.mtp_hc, id.verify_cap,
                        id.head_c, id.draft_c, id.draft_v, s->profile, s->preload, s->repack, s->quiet,
                        s->gpu_expert_cache, s->gpu_experts, s->gpu_replay, s->gpu_sample, s->moe_prefill_gpu,
                        s->moe_prefill_min, s->prompt_refill, s->kv_initial};
    const double limits[] = {s->ram_budget, id.skip, id.skip_min};
    static const char schema[] = "vkllm.latency.scope/1 " __DATE__ " " __TIME__;
    uint64_t h = auto_latency_hash(0, schema, sizeof schema);
    h = auto_latency_hash(h, base, sizeof base);
    h = auto_latency_hash(h, exp, sizeof exp);
    h = auto_latency_hash(h, opts, sizeof opts);
    h = auto_latency_hash(h, limits, sizeof limits);
    h = auto_latency_hash(h, cpu, strlen(cpu) + 1);
    h = auto_latency_hash(h, isa, strlen(isa) + 1);
    h = auto_latency_hash(h, id.c, sizeof id.c);
    h = auto_latency_hash(h, id.dir, (size_t)id.ndir * sizeof *id.dir); /* includes each tensor's actual quant */
    if (route) {
        const GpuCatalogDevice *d = a->expected;
        const uint32_t gpu[] = {d->kind, d->vendor, d->product, d->api_version, d->driver_version,
                                d->driver_id, d->subgroup, d->subgroup_min, d->subgroup_max, d->coop};
        h = auto_latency_hash(h, d->uuid, sizeof d->uuid);
        h = auto_latency_hash(h, gpu, sizeof gpu);
    }
    static const char *const env[] = {
        "VKLLM_POOL_SPIN", "VKLLM_POOL_WAIT", "VKLLM_POOL_PRIO", "IO_CACHED", "COOP",
        "COOP_MIN", "COOP_WIDE", "KV_STEP", "DELTA_REG", "ATTN_TILE", "ATTN_COOP",
        "ATTN_VERIFY_DECODE", "GPU_PHASES", "GPU_DEBUG", "KV_INITIAL"
    };
    int gpu_kv_initial = o->kv_initial;
    for (size_t i = 0; i < sizeof env / sizeof *env; ++i) {
        const char *v = i < 3 ? getenv(env[i]) : route ? env_get(env[i]) : NULL;
        int setting[2] = {v != NULL, 0};
        if (v) {
            if (!strcmp(env[i], "COOP")) setting[1] = v[0] != '0'; /* gpu_vk's literal switch */
            else {
                char *end;
                errno = 0;
                long value = strtol(v, &end, 10);
                if (errno || end == v || *end || value < INT_MIN || value > INT_MAX) return;
                setting[1] = (int)value;
            }
        }
        if (v && !strcmp(env[i], "KV_INITIAL")) gpu_kv_initial = setting[1];
        h = auto_latency_hash(h, setting, sizeof setting);  /* no arbitrary environment text */
    }
    /* A grown device cache can survive a logical reset; without its live
       capacity, equally sized prompts can still pay different copy costs. */
    if (route == 2 && gpu_kv_initial > 0 && gpu_kv_initial < model_ctx(m)) return;
    latency_runtime.scope = h;
    latency_runtime.file_stamp = file;
    /* Power state is sampled per request. */
}
enum { LH_FRESH, LH_RESIDENT, LH_RESTORED, LH_TRUNCATED, LH_RESTORED_TRUNCATED };
typedef enum { LH_SHELL = 1, LH_RAW, LH_OPENAI, LH_ANTHROPIC } LatencySurface;
static int latency_bucket(int n) {
    if (n <= 0) return 0;
    int b = 1;
    for (unsigned x = (unsigned)n - 1; x; x >>= 1) ++b;
    return b;       /* exact zero and one, then power-of-two upper bounds */
}
static uint64_t latency_request_scope(const Model *m, const Settings *s, int surface, int stream,
                                      int reasoning, int thinking, int tools, int filter,
                                      int stop_count, int json, const char *effort, long long seed,
                                      int prefix_cache, int slots, int power) {
    /* Request-local experiments have no stable effective strategy to pool. */
    if (s->spec_cost || s->copy_index || s->memory_pressure || s->sustained_policy || s->grammar_head || s->quest_pages ||
        session_features(m).weight_io || !latency_runtime.scope || latency_file_stamp(m) != latency_runtime.file_stamp || stop_count ||
        !isfinite(s->temperature) || !isfinite(s->top_p) || !isfinite(s->presence_penalty)) return 0;
    const int i[] = {surface, stream, reasoning, thinking, tools, filter, json, prefix_cache, slots,
                     s->loop_guard, s->thinking_budget, s->fast_scores, s->temperature <= 0 ? 1 : s->top_k,
                     s->mtp && model_mtp_available(m), s->draft_tokens, s->mtp_adapt, s->copy_ahead,
                     s->copy_max, s->copy_strong, s->draft_words_strict, s->draft_words_adapt,
                     opt_is_set(find_opt("draft_words")),
                     latency_bucket(s->max_tokens), power};
    const double d[] = {s->temperature <= 0 ? 0 : s->temperature,
                        s->temperature <= 0 ? 0 : s->top_p, s->presence_penalty};
    uint64_t h = auto_latency_hash(latency_runtime.scope, i, sizeof i);
    h = auto_latency_hash(h, d, sizeof d);
    static const char *const efforts[] = {"auto","off","none","minimal","on","low","medium","high","xhigh"};
    int effort_id = -1;
    for (size_t k = 0; k < sizeof efforts / sizeof *efforts; ++k)
        if (!strcmp(effort, efforts[k])) { effort_id = (int)k; break; }
    if (effort_id < 0) return 0;   /* custom effort strings can be part of the rendered prompt */
    h = auto_latency_hash(h, &effort_id, sizeof effort_id);
    /* Match sampler policy, not an RNG trajectory. Only a per-request HTTP
       seed controls this turn's starting state; interactive RNG continues. */
    int seeded = s->temperature <= 0 ? 0 : surface == LH_SHELL || surface == LH_RAW ?
                 !!s->seed : seed >= 0 ? 2 : 0;
    h = auto_latency_hash(h, &seeded, sizeof seeded);
    return h;
}
static void latency_prior_shape(AutoLatencyTurn *t, const AutoLatencyBook *book, uint64_t h,
                                int fresh, int cached, int kind, int tools) {
    const int shape[] = {latency_bucket(fresh), latency_bucket(cached),
                         latency_bucket(fresh + cached), kind};
    h = auto_latency_hash(h, shape, sizeof shape);
    t->cached = cached; t->processed = fresh;
    if (fresh > 0) auto_latency_prior(t, book, OBS_FRESH, h);
    if (kind == LH_RESTORED || kind == LH_RESTORED_TRUNCATED) auto_latency_prior(t, book, OBS_RESTORE, h);
    auto_latency_prior(t, book, OBS_SHORT_DECODE, h);
    auto_latency_prior(t, book, OBS_SUSTAINED_DECODE, h);
    auto_latency_prior(t, book, OBS_ANSWER, h);
    if (tools) auto_latency_prior(t, book, OBS_TOOL, h);
}
static void latency_text(AutoLatencyTurn *t) {
    if (!t->lookup) return;
    int wr = auto_latency_commit(t);
    fprintf(stderr, "[latency history: %s | %s | write %s | fresh %d, cached %d, committed %d]\n",
            auto_latency_status_name(t->lookup), auto_latency_status_name(t->outcome),
            wr < 0 ? "failed" : wr == 0 ? "recorded" : "skipped", t->processed, t->cached, t->committed);
    for (int i = 0; i < OBS_METRICS; ++i) {
        const AutoLatencyStage *a = &t->stage[i];
        if (!a->key) continue;
        int rate = i == OBS_SHORT_DECODE || i == OBS_SUSTAINED_DECODE;
        fprintf(stderr, "  %s (%s): ", auto_latency_metric_name((AutoLatencyMetric)i), rate ? "ms/committed tok" : "ms");
        if (a->n) fprintf(stderr, "prior %.3f, range %.3f..%.3f, n=%" PRIu64 " (%s)",
            a->sum_us / (1000.0 * a->n), a->min_us / 1000.0, a->max_us / 1000.0, a->n,
            a->n < 3 ? "low confidence" : "repeated, not a guarantee");
        else fputs("prior unknown", stderr);
        if (a->compared) fprintf(stderr, ", bias %+.3f over %" PRIu64 " earlier forecasts",
            (a->error_hi_us - (double)a->error_lo_us) / (1000.0 * a->compared), a->compared);
        if (t->outcome == OBS_ELIGIBLE && a->observed_us) {
            fprintf(stderr, ", actual %.3f", a->observed_us / 1000.0);
            if (a->n >= 3) fprintf(stderr, ", error %+.3f",
                (a->observed_us - a->sum_us / (double)a->n) / 1000.0);
        }
        fputc('\n', stderr);
    }
}
static AutoLatencyTurn cli_latency;
static double cli_latency_start, cli_latency_answer, cli_latency_tool;

/* Generation timestamps are monotonic; negatives mean no such event. Serialized by the engine lock. */
static struct { double prefill_s, decode_s, first_internal, first_answer, start; int n_gen, partial_tool; ChatEnd end; } g_gt;
static int g_cli_depth, g_observe_json;
static struct {
    UtfRoute utf;
    ChatDelivery d;
    int mode, thinking, timing_answer, capture, lost, sustained;
    double sustained_first_visible;
    char *text;
    size_t n, cap;
} cli_delivery;
static TuneReply *trial_output;
static double trial_first;
static int cli_generated(void *unused, const char *s, size_t n) {
    (void)unused;
    int visible = cli_delivery.mode == 1 && delivery_visible(s, n);
    if (trial_output && visible && !trial_first) trial_first=now_sec();
    if (cli_latency.lookup && cli_latency_answer < 0 && visible)
        cli_latency_answer = now_sec() - cli_latency_start;
    out_write(s, n);
    if (cli_delivery.sustained && visible && cli_delivery.sustained_first_visible<0)
        cli_delivery.sustained_first_visible=now_sec();
    if (cli_delivery.timing_answer && g_gt.first_answer < 0 && n) g_gt.first_answer = now_sec();
    if (cli_delivery.mode == 0) cli_delivery.d.reasoning |= delivery_visible(s, n);
    if (cli_delivery.mode != 1) return 0;
    cli_delivery.d.visible |= visible;
    if (!cli_delivery.capture || cli_delivery.lost) return 0;
    if (n > OBSERVE_JSON_MAX - cli_delivery.n) { cli_delivery.lost = 1; return 0; }
    size_t need = cli_delivery.n + n + 1;
    if (need > cli_delivery.cap) {
        size_t cap = need > cli_delivery.cap * 2 ? need : cli_delivery.cap * 2;
        char *t = realloc(cli_delivery.text, cap);
        if (!t) { cli_delivery.lost = 1; return 0; }
        cli_delivery.text = t; cli_delivery.cap = cap;
    }
    memcpy(cli_delivery.text + cli_delivery.n, s, n);
    cli_delivery.n += n; cli_delivery.text[cli_delivery.n] = 0;
    return 0;
}
static void cli_set_mode(int mode) {
    if (cli_delivery.mode != mode) utf_boundary(&cli_delivery.utf, cli_delivery.mode);
    cli_delivery.mode = mode;
}
static double g_cli_start;
static void cli_begin(void) {
    if (g_cli_depth++ == 0) { ctrlc_set_writing(1); g_cli_start = now_sec(); }
}
static void cli_end(void) { if (--g_cli_depth == 0) ctrlc_set_writing(0); }
static int g_print_ids;   /* test mode: print token ids instead of text */
static int g_gray_pending;   /* Gemma 4: the thought's gray is switched on with its first visible character (the bigger models write an empty thought block when thinking is off) */
static int g_skip_thought;  /* Gemma 4: the thought opens with <|channel>thought\n; the word "thought" and the line break are not part of it */
static int g_lead_strip;  /* SentencePiece-style tokenizers: the first word of an answer starts with the dummy space, which their decoder drops */
static void show_token(const Tokenizer *tok, int id, int *thinking, int tool) {
    if (g_print_ids) { char b[16]; int n = snprintf(b, sizeof b, "%d ", id); out_write(b, (size_t)n); return; }
    if (tok->gg_qwen3 && id>=151669) return; /* alignment rows have no decoded text */
    if (g_low_special && id >= 0 && tok->is_special[id] && id != SP.think && id != SP.think_end) return;   /* the template's words (SmolLM2 / Gemma 4) */
    if (id == SP.think || id == SP.think_end) {
        utf_boundary(&cli_delivery.utf, cli_delivery.mode);
        cli_delivery.thinking = id == SP.think; /* diagnostic state, independent of ANSI rendering */
    }
    if (id == SP.think_end && *thinking) {
        cli_set_mode(1);
        if (g_gray_pending) g_gray_pending = 0; else out_write(RESET "\n", strlen(RESET) + 1);
        *thinking = 0; return;
    }
    if (id == SP.think) { if (g_think_unset && !*thinking) { cli_set_mode(0); *thinking = 1; if (g_kind == CHAT_KIND_GEMMA4) { g_skip_thought = 8; g_gray_pending = 1; } else out_write(GRAY, strlen(GRAY)); } return; }   /* effort = auto: the model opens its own thought */
    if (id == SP.think_end && g_think_unset) { cli_set_mode(1); out_write("\n", 1); return; }   /* effort = auto: the model thought without an opening tag; this ends it */
    int mode = id == SP.think_end ? 3 : cli_delivery.thinking ? 0 : (tool || id == SP.tc || id == SP.tc_end) ? 2 : 1;
    cli_set_mode(mode);
    cli_delivery.timing_answer = !*thinking && !tool && id != SP.tc && id != SP.tc_end;
    if (id == SP.tc && !*thinking) out_write(CYAN, strlen(CYAN));
    int len; const uint8_t *b = tok_bytes(tok, id, &len);
    if (g_lead_strip && len > 0) { g_lead_strip = 0; if (b[0] == ' ') { b++; len--; } }
    if (g_skip_thought > 0) { int k = len < g_skip_thought ? len : g_skip_thought; b += k; len -= k; g_skip_thought -= k; }
    if (g_gray_pending && len > 0) { out_write(GRAY, strlen(GRAY)); g_gray_pending = 0; }
    utf_route(&cli_delivery.utf, b, (size_t)len, &cli_delivery.mode, 0, cli_generated, NULL);
    if (id == SP.tc_end && !*thinking) { cli_set_mode(1); out_write(RESET, strlen(RESET)); }
}

/* The server (see the end of this file) takes over the words of an answer instead of the console. */
typedef struct { void (*tok)(void *u, int id); int (*stop)(void *u); void *u; } GenHook;
static GenHook *g_hook;
static int gen_stopped(void) { return g_hook ? g_hook->stop(g_hook->u) : ctrlc_pressed(); }
static int request_stop(void *unused) { (void)unused; return gen_stopped(); }
static void emit_token(const Tokenizer *tok, int id, int *thinking, CallState *cs) {
    if (trial_output && trial_output->sample.output_tokens<TUNE_TOKEN_LIMIT)
        trial_output->tokens[trial_output->sample.output_tokens++]=id;
    if (g_hook) g_hook->tok(g_hook->u, id); else show_token(tok, id, thinking, cs && cs->in_call);
}

/* ---- thinking loop guard (loop_guard) ---- */
/* When the reasoning part falls into a degenerate loop - the same short n-gram (token cycle)
   repeated many times in a row - end the thinking and force the answer, instead of repeating
   to the length limit. Same idea as QEngine's CycleGuard: narrow cycles only (each cycle token
   holds at least one letter, the cycle's text holds at least two), 8 copies in a row for a
   one-token cycle, 4 for cycles of 2..8 tokens, and a run the prompt itself holds as many
   copies of is treated as the model quoting the request. Fed only the tokens of the thinking
   part. */
#define THINK_CYCLE_MAX   8                        /* longest cycle checked, in tokens */
#define THINK_RUN_WIN     (THINK_CYCLE_MAX * 4)    /* newest reasoning tokens kept */
#define THINK_RUN_REPS1   8                        /* copies in a row that make a loop of one token */
#define THINK_RUN_REPS    4                        /* copies in a row that make a loop of 2..8 tokens */
#define THINK_RUN_LETTERS 2                        /* letters the cycle's text must hold */
typedef struct { int win[THINK_RUN_WIN]; int n; } ThinkGuard;
static void think_feed(ThinkGuard *g, int id) {
    if (g->n == THINK_RUN_WIN) { memmove(g->win, g->win + 1, (THINK_RUN_WIN - 1) * sizeof(int)); g->n--; }
    g->win[g->n++] = id;
}
/* letters a token's text holds: ASCII letters plus every non-ASCII (multi-byte) character */
static int token_letters(const Tokenizer *tok, int id) {
    int len, l = 0; const uint8_t *b = tok_bytes(tok, id, &len);
    for (int i = 0; i < len; i++) { uint8_t c = b[i]; if (c >= 0xC0) l++; else if (isalpha(c)) l++; }
    return l;
}
/* the run's copies also stand in the prompt in a row: the model is quoting the request */
static int prompt_echoes(const Toks *prompt, const int *cycle, int p, int rep) {
    int best = 0, run = 0, i = 0;
    while (i + p <= prompt->n) {
        if (!memcmp(prompt->v + i, cycle, (size_t)p * sizeof(int))) { run++; i += p; if (run > best) best = run; }
        else { run = 0; i++; }
    }
    return best >= rep;
}
/* the cycle length that just formed at the end of the window and its copies in a row; 0 = none */
static int think_loop(const Tokenizer *tok, const Toks *prompt, const ThinkGuard *g, int *copies) {
    int n = g->n;
    for (int p = 1; p <= THINK_CYCLE_MAX; p++) {
        int rep = p == 1 ? THINK_RUN_REPS1 : THINK_RUN_REPS, need = rep * p;
        if (n < need || g->win[n - 1] != g->win[n - 1 - p]) continue;
        int cyc[THINK_CYCLE_MAX], ok = 1, letters = 0;
        for (int i = 0; i < p; i++) cyc[i] = g->win[n - p + i];
        for (int i = n - need + p; i < n && ok; i++) if (g->win[i] != g->win[i - p]) ok = 0;
        if (!ok) continue;
        for (int i = 0; i < p; i++) {
            int l = token_letters(tok, cyc[i]);
            if (l < 1) { ok = 0; break; }
            letters += l;
        }
        if (!ok || letters < THINK_RUN_LETTERS) continue;
        if (prompt_echoes(prompt, cyc, p, rep)) continue;
        *copies = rep;
        return p;
    }
    return 0;
}
/* mirrors what the emitted tags do to the thinking state (the console's show_token and the
   server's stream switching track the same SP.think / SP.think_end tokens) */
static void think_tag(ThinkGuard *g, int *td, int id) {
    if (id == SP.think) { if ((g_think_unset || g_gemma_think) && !*td) { *td = 1; g->n = 0; } return; }
    if (id == SP.think_end && *td) { *td = 0; g->n = 0; }
}

/* ---- shared reasoning budget & smart auto-effort controller (thinking_budget) ---- */
static const char *g_turn_user_text = NULL;
static const char *g_turn_effort = NULL;

static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    for (const char *p = hay; *p; p++) {
        const char *a = p, *b = needle;
        while (*a && *b && tolower((unsigned char)*a) == tolower((unsigned char)*b)) { a++; b++; }
        if (!*b) return 1;
    }
    return 0;
}

static int resolve_thinking_budget(const Settings *s, const char *effort_str,
                                   const char *user_text, int prompt_tokens, int max_tokens) {
    if (!s || SP.think_end < 0) return 0;
    int reserve = max_tokens >= 512 ? 256 : max_tokens / 2;
    int hard_cap = max_tokens > reserve + 16 ? max_tokens - reserve : 0;
    if (hard_cap <= 0) return 0;
    if (s->thinking_budget > 0) return s->thinking_budget < hard_cap ? s->thinking_budget : hard_cap;
    if (s->thinking_budget == 0) return 0;
    const char *e = (effort_str && effort_str[0]) ? effort_str : (s->effort[0] ? s->effort : "auto");
    if (!strcmp(e, "off") || !strcmp(e, "none")) return 0;
    int cap;
    if (!strcmp(e, "minimal")) cap = 128;
    else if (!strcmp(e, "low")) cap = 320;
    else if (!strcmp(e, "medium")) cap = 896;
    else if (!strcmp(e, "high")) cap = 2048;
    else if (!strcmp(e, "xhigh")) cap = 4096;
    else {
        if (user_text && *user_text) {
            const char *st = user_text;
            while (*st && (*st == ' ' || *st == '\t' || *st == '\r' || *st == '\n')) st++;
            size_t ulen = strlen(st);
            while (ulen > 0 && (st[ulen - 1] == ' ' || st[ulen - 1] == '\t' || st[ulen - 1] == '\r' || st[ulen - 1] == '\n')) ulen--;
            int has_code_or_deep = 0, has_digit = 0, has_op = 0;
            for (size_t i = 0; i < ulen; i++) {
                unsigned char c = (unsigned char)st[i];
                if (c == '{' || c == '}' || c == ';' || c == '=' || c == '<' || c == '>' || c == '`' || c == '\n') {
                    has_code_or_deep = 1;
                    break;
                }
                if (c >= '0' && c <= '9') has_digit = 1;
                else if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '%') has_op = 1;
            }
            if (!has_code_or_deep && has_digit && has_op) has_code_or_deep = 1;
            if (!has_code_or_deep && ulen > 0) {
                static const char *const kw[] = {
                    "code", "implement", "prove", "debug", "analyze", "explain",
                    "design", "algorithm", "bug", "refactor", "sql", "rust", "python", "c++"
                };
                for (size_t k = 0; k < sizeof kw / sizeof *kw; k++) {
                    if (ci_contains(st, kw[k])) { has_code_or_deep = 1; break; }
                }
            }
            if (ulen > 0 && ulen < 40 && !has_code_or_deep) cap = 192;
            else if (ulen > 0 && ulen < 180 && !has_code_or_deep) cap = 640;
            else cap = 2048;
        } else {
            if (prompt_tokens > 0 && prompt_tokens < 48) cap = 192;
            else if (prompt_tokens > 0 && prompt_tokens < 160) cap = 640;
            else cap = 2048;
        }
    }
    if (cap > hard_cap) cap = hard_cap;
    return cap;
}

/* ---- adaptive DFlash draft length (dflash_adapt) ---- */
/* The draft/accept steps report how many guesses were right; grow the number of tried tokens
   when whole recent blocks verify, shrink it when they do not, always within
   DFLASH_ADAPT_MIN..adapt_kmax (never above the block the draft model supports). The target
   model checks every guess either way, so the answer text does not depend on the length. */
#define DFLASH_ADAPT_MIN      2        /* fewest drafted tokens when adapting */
#define DFLASH_ADAPT_GOOD     0.70     /* this share of the block right counts towards a longer one */
#define DFLASH_ADAPT_BAD      0.45     /* this share of the block right counts towards a shorter one */
#define DFLASH_ADAPT_STEPS    3        /* consecutive good / bad verification steps to move the length */

/* A draft starting at the committed prefix must leave space for the known
   token and its target correction. The regular verifier applies the same
   limits after routing the known token. Avoid launching unusable rows. */
static int df_usable_guesses(int k, int budget, int space, int *saved) {
    int avail = budget < space ? budget : space;
    int usable = avail > 2 ? avail - 2 : 0;
    if (usable >= k) return k;
    *saved += k - usable;
    return usable;
}

/* ---- adaptive MTP draft depth (mtp_adapt) ---- */
/* Acceptance at or above 70% (code, quotes, predictable turns) is worth guessing further
   ahead; at or below 40% the draft layer does not pay for its cost on a bandwidth-limited
   CPU, so the depth moves back towards 1. It stays within 1..draft_tokens; the target model
   verifies every guess either way, so the answer text does not depend on the depth. */
#define MTP_ADAPT_GOOD        0.70     /* this share of the drafts right counts towards guessing further ahead */
#define MTP_ADAPT_BAD         0.40     /* this share of the drafts right counts towards a shallower depth */
#define MTP_ADAPT_STEPS       3        /* consecutive good / bad verification steps to move the depth */

/* Feeds the prompt (text and pictures) to the model. */
static int feed_prompt(Model *m, Toks *p, const Images *im, int D, float *logits) {
    if (!im->n) return model_prefill_mm(m, p->v, p->n, NULL, NULL, NULL, logits, request_stop, NULL);
    float *emb = (float *)calloc((size_t)p->n * D, sizeof(float));
    uint8_t *ise = (uint8_t *)calloc(p->n, 1);
    int *pos3 = (int *)malloc(sizeof(int) * 3 * p->n);
    if (!emb || !ise || !pos3) { free(emb); free(ise); free(pos3); return -1; }
    int tp = model_rope_next(m), k = 0;
    for (int i = 0; i < p->n;) {
        if (k < im->n && im->s[k].at == i) {
            const ImgSpan *s = &im->s[k++];
            /* Picture tokens: time = start, row = start + r, column = start + c */
            for (int r = 0; r < s->rows; r++)
                for (int c = 0; c < s->cols; c++, i++) {
                    memcpy(emb + (size_t)i * D, s->emb + (size_t)(r * s->cols + c) * D, sizeof(float) * D);
                    ise[i] = 1;
                    pos3[3 * i] = tp; pos3[3 * i + 1] = tp + r; pos3[3 * i + 2] = tp + c;
                }
            tp += s->rows > s->cols ? s->rows : s->cols;
        } else {
            pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = tp++;
            i++;
        }
    }
    int r = model_prefill_mm(m, p->v, p->n, emb, ise, pos3, logits, request_stop, NULL);
    free(emb); free(ise); free(pos3);
    return r;
}

/* Generates an answer. Returns the stop token, 0 if the length limit was hit, -1 on error. */
/* ---- a small model of the same family as the draft: it reads the same words as the main model, guesses the next few (its most likely words), and the main model checks
   them all at once, exactly like the draft layer: whatever is wrong is undone, so the answer is the same as without it. Both models must be plain attention (the draft
   model's context is cut back with model_truncate when guesses were wrong). */
static int draft_file_is_model(const char *path) {
    PackageIdentity id=package_identify(path);
    return id.status==PKG_RECOGNIZED && (id.kind==PKG_CLASSIC || id.kind==PKG_GGUF);
}
static Model *srv_load_one_model(const char *path, const ModelOptions *mo);
static Model *g_dlm;
static int *g_dh, g_dhn, g_dhcap;   /* the words the draft model has read */
static float *g_dlogits;
static SysMemoryPressure observed_pressure; /* initiating CLI or serialized server engine */
static uint64_t pressure_target_logits;     /* one application's reusable score row */
static uint64_t pressure_add(uint64_t a,uint64_t b) {return b>UINT64_MAX-a?UINT64_MAX:a+b;}
static void pressure_field(const char *name,int valid,uint64_t n) {
    if(valid) fprintf(stderr," %s=%" PRIu64,name,n);
    else fprintf(stderr," %s=unknown",name);
}
static int pressure_sample(void) { return sys_memory_pressure_sample(&observed_pressure,now_sec()); }
static void pressure_model(const char *role,const ModelRuntimeMemory *m) {
    fprintf(stderr,"MEMORY %s rows=%d epoch=%" PRIu64 " requested_subtotal=%" PRIu64
            " mapped=%" PRIu64 " prefetch_requested=%" PRIu64 " repack=%" PRIu64
            " scoring_index=%" PRIu64 " cpu_kv_capacity=%" PRIu64 " kv_live_logical=%" PRIu64
            " kv_published_ram=%" PRIu64 " kv_dirty_logical=%" PRIu64 " kv_disk_only=%" PRIu64
            " cpu_conv=%" PRIu64 " cpu_recurrent=%" PRIu64 " cpu_undo=%" PRIu64
            " model_scratch=%" PRIu64 " moe_job_workspace=%" PRIu64
            " dflash_mapped=%" PRIu64 " dflash_owned=%" PRIu64,
            role,m->occupied_rows,m->kv_generation,m->owned,m->mapped,m->prefetched_requests,m->repack,
            m->score_index,m->kv,m->kv_logical,m->kv_published,m->kv_dirty,m->kv_disk,
            m->convolution,m->recurrent,m->undo,m->scratch,m->moe_jobs,m->dflash_mapped,m->dflash);
    pressure_field("device_dedicated_owned",!m->device_unknown,0);
    pressure_field("device_shared_owned",!m->device_unknown,0);
    pressure_field("weight_io",!m->overflow,m->weight_io);
    pressure_field("gguf_owned",!m->overflow,m->gguf);
    pressure_field("bookkeeping",!m->overflow,m->bookkeeping);
    fprintf(stderr," subtotal_overflow=%u\n",m->overflow);
}
/* Opt-in load boundary only. Do not start the pressure controller or infer
   residency from a mapping, prefetch request, or the driver's heap use. */
static const char *memory_kv_name(int k) {
    return k==KV_Q8_HAD?"q8_had":k==KV_BIPHASIC?"biphasic":k==KV_Q4?"q4":k==KV_Q8?"q8":k==KV_F16?"f16":"unknown";
}
static void explain_memory_plan(const AutoCosts *c) {
    if (c->context<=0 || c->fit==AUTO_FIT_UNSUPPORTED) return;
    const ModelMemory *b=&c->bytes;
    fprintf(stderr,"MEMORY plan units=bytes pool=%s context=%d incomplete_mask=%u"
            " prompt_layers=%d decode_layers=%d kv_format=%s kv_upper_bound=%d",
            !c->requested_gpu?"cpu":c->shared_pool?"shared":"discrete",
            c->context,b->unknown,c->prompt_gpu_layers,c->decode_gpu_layers,
            memory_kv_name(b->kv_format),b->kv_auto_bound);
    pressure_field("primary_host_pool",1,c->primary_pool);
    pressure_field("fallback_host_pool",b->host_fallback_peak!=0,c->fallback_pool);
    pressure_field("required_host_pool",1,c->shared_peak);
    pressure_field("host_available_at_plan",c->available_known,c->host_available);
    pressure_field("device_estimate",1,c->device_peak);
    pressure_field("device_incomplete",1,!!(b->unknown&MODEL_MEM_DEVICE));
    pressure_field("staging_estimate",1,b->staging);
    fputs("\nMEMORY components basis=plan units=bytes",stderr);
#define PLAN_BYTES(field) pressure_field(#field,1,b->field)
    PLAN_BYTES(mapped); PLAN_BYTES(cache); PLAN_BYTES(repack_payload); PLAN_BYTES(repack);
    PLAN_BYTES(head_index); PLAN_BYTES(kv); PLAN_BYTES(recurrent); PLAN_BYTES(undo);
    PLAN_BYTES(scratch); PLAN_BYTES(snapshots); PLAN_BYTES(temporary);
    PLAN_BYTES(draft_mapped); PLAN_BYTES(draft); PLAN_BYTES(host_peak);
#undef PLAN_BYTES
    fputc('\n',stderr);
}
static void explain_loaded_model(const char *role,const Model *m,const AutoCosts *target) {
    ModelRuntimeMemory r;
    model_runtime_memory(m,&r);
    pressure_model(role,&r);
    int prompt=model_gpu_layers(m), decode=model_gpu_prefill_only(m)?0:prompt;
    fprintf(stderr,"MEMORY placement role=%s prompt_layers=%d decode_layers=%d gpu_head=%d kv_format=%s",
            role,prompt,decode,model_gpu_head(m),memory_kv_name(model_kv_type(m)));
    if (target) {
        const ModelMemory *b=&target->bytes;
        int match=prompt==target->prompt_gpu_layers && decode==target->decode_gpu_layers;
        fprintf(stderr," layer_plan=%s",match?"matched":"changed");
        /* Compare like-for-like payloads only. Scratch, head and peak estimates
           include additional capacities outside the retained model counters. */
        pressure_field("mapped_match",!r.overflow,r.mapped==b->mapped);
        pressure_field("repack_payload_match",match && !r.overflow,r.repack==b->repack_payload);
        pressure_field("kv_capacity_match",match && !r.overflow &&
                       !(b->unknown&(MODEL_MEM_INK|MODEL_MEM_DISK)) &&
                       model_kv_type(m)==b->kv_format,r.kv==b->kv);
    }
    fputc('\n',stderr);
}
static void explain_memory_loaded(const AutoCosts *c,const Model *m) {
    SysMemorySnapshot s;
    sys_memory_snapshot(&s);
    fputs("MEMORY observed boundary=load-complete units=bytes tracked_lower_bound=yes",stderr);
    pressure_field("working_set",s.valid&SYS_MEM_RSS_CURRENT,s.rss_current_bytes);
    pressure_field("working_set_os_peak",s.valid&SYS_MEM_RSS_PEAK,s.rss_peak_bytes);
    pressure_field("private_commit",s.valid&SYS_MEM_PRIVATE_COMMIT,s.private_commit_bytes);
    pressure_field("process_commit_room",s.valid&SYS_MEM_COMMIT_ROOM,s.commit_room_bytes);
    pressure_field("host_available",s.valid&SYS_MEM_HOST_AVAILABLE,s.host_available_bytes);
    fputc('\n',stderr);
    explain_loaded_model("target",m,c);
    if (g_dlm) explain_loaded_model("draft",g_dlm,NULL);
}
static void pressure_report(Model *model,const char *boundary,uint64_t reclaimable,uint64_t reclaimed) {
    int state=pressure_sample();
#ifdef VKLLM_METAL
    if (state==SYS_PRESSURE_LOW) model_release_apple_workspace(model);
#endif
    const SysMemorySnapshot *s=&observed_pressure.observation;
    ModelRuntimeMemory main_mem,draft_mem;
    model_runtime_memory(model,&main_mem);
    model_runtime_memory(g_dlm,&draft_mem);
    uint64_t draft_extra=g_dlogits && g_dlm ? (uint64_t)model_vocab(g_dlm)*sizeof *g_dlogits : 0;
    if (g_dh && g_dhcap>0) draft_extra=pressure_add(draft_extra,(uint64_t)g_dhcap*sizeof *g_dh);
    uint64_t coexist=pressure_add(pressure_add(draft_mem.owned,draft_extra),pressure_target_logits);
    fprintf(stderr,"MEMORY boundary=%s state=%s sampled_s=%.3f tracked_lower_bound=yes",
            boundary,state==SYS_PRESSURE_LOW?"low":state==SYS_PRESSURE_NORMAL?"normal":"unknown",
            observed_pressure.sampled_s);
    pressure_field("host_total",s->valid&SYS_MEM_HOST_TOTAL,s->host_total_bytes);
    pressure_field("host_available",s->valid&SYS_MEM_HOST_AVAILABLE,s->host_available_bytes);
    pressure_field("working_set",s->valid&SYS_MEM_RSS_CURRENT,s->rss_current_bytes);
    pressure_field("working_set_os_peak",s->valid&SYS_MEM_RSS_PEAK,s->rss_peak_bytes);
    pressure_field("private_commit",s->valid&SYS_MEM_PRIVATE_COMMIT,s->private_commit_bytes);
    pressure_field("process_commit_room",s->valid&SYS_MEM_COMMIT_ROOM,s->commit_room_bytes);
    pressure_field("low_water",s->valid&SYS_MEM_HOST_AVAILABLE,observed_pressure.low_bytes);
    pressure_field("recovery_water",s->valid&SYS_MEM_HOST_AVAILABLE,observed_pressure.recover_bytes);
    fprintf(stderr," tracked_retained=%" PRIu64 " snapshot_capacity=%" PRIu64
            " request_live=%" PRIu64 " request_peak=%" PRIu64
            " tracked_overlap_peak=%" PRIu64 " reclaimable=%" PRIu64 " reclaimed=%" PRIu64
            " kv_inflight_payload_peak=%" PRIu64 " snapshot_transfer_payload_peak=%" PRIu64 "\n",
            pressure_add(pressure_add(main_mem.owned,coexist),main_mem.retained_snapshots),
            main_mem.retained_snapshots,main_mem.request_live,main_mem.request_peak,
            pressure_add(main_mem.overlap_peak,coexist),reclaimable,reclaimed,
            main_mem.kv_transfer_peak,main_mem.snapshot_transfer_peak);
    pressure_model("target",&main_mem);
    if (g_dlm) pressure_model("draft",&draft_mem);
}
/* Allocate before consuming a target prefix. Allocation pressure is an ordinary
   no-proposal outcome; never lose the only pointer to the old draft history. */
static int dlm_reserve(int need) {
    if (need < 0) return -1;
    if (need <= g_dhcap) return 0;
    int cap = need <= INT_MAX-4096 ? need+4096 : need;
    if ((size_t)cap > SIZE_MAX / sizeof *g_dh) return -1;
    int *p = realloc(g_dh, (size_t)cap * sizeof *p);
    if (!p) return -1;
    g_dh = p; g_dhcap = cap; return 0;
}
/* Trim uncommitted external guesses even on a terminal round with no redraft. */
static int dlm_cut(int keep) {
    if (model_truncate(g_dlm, keep)) { model_reset(g_dlm); keep = 0; }
    g_dhn = keep; return keep;
}
static void dlm_close_global(void) {
    if (g_dlm) { model_free(g_dlm); g_dlm = NULL; }
    g_dhn = 0;
    free(g_dlogits); g_dlogits = NULL;
}
/* Same-family padded-vocab compatibility: allow identical vocabs or tail Tensor Core [PAD] differences <= 1024
   when anchor tokenizer pieces match across the shared vocabulary range. */
static int dlm_models_compatible(const Model *dm, const Model *tm) {
    if (!dm || !tm || !model_truncatable(dm) || !model_truncatable(tm)) return 0;
    int dv = model_vocab(dm), tv = model_vocab(tm);
    if (dv == tv) return dv > 0;
    int vmin = dv < tv ? dv : tv, vmax = dv > tv ? dv : tv;
    if (vmin <= 256 || vmax - vmin > 1024) return 0;
    if (model_cfg(dm, C_FAMILY) != model_cfg(tm, C_FAMILY)) return 0;
    const Tokenizer *td = model_tokenizer(dm), *tt = model_tokenizer(tm);
    if (!td || !tt) return 0;
    int anchors[6] = { 0, 64, 256, 1024, vmin / 2, vmin - 256 };
    for (int i = 0; i < 6; i++) {
        int id = anchors[i];
        if (id < 0 || id >= vmin || id >= td->n_vocab || id >= tt->n_vocab) continue;
        int l1 = 0, l2 = 0;
        const uint8_t *b1 = tok_bytes(td, id, &l1);
        const uint8_t *b2 = tok_bytes(tt, id, &l2);
        if (l1 != l2 || (l1 > 0 && (!b1 || !b2 || memcmp(b1, b2, (size_t)l1) != 0))) return 0;
    }
    return 1;
}
static int dlm_open_unmanaged(const char *lm_path, const Settings *s, const ModelOptions *base_mo,
                              const Model *target_m, int draft_gpu_pinned, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!lm_path || !lm_path[0] || !s || !base_mo || !target_m) return -1;
    ModelOptions dopt = *base_mo;
    int want_dgpu = s->draft_gpu_layers;
    const char *dg_env = env_get("DRAFT_GPU");
    if (!draft_gpu_pinned && base_mo->gpu_layers != 0 && !(dg_env && !strcmp(dg_env, "0")))
        want_dgpu = -1;
    dopt.gpu_layers = want_dgpu;
    dopt.gpu_head = (want_dgpu != 0) ? -1 : 0;
    dopt.mtp = 0;
    dopt.gpu_prefill_only = 0;
    dopt.draft_model = NULL;
    dopt.dflash_block = 0;
    dopt.solospec = NULL;
    dopt.control_vector = NULL;
    dopt.kv_sparse_pages = 0;
    dopt.kv_ssd = NULL;
    dopt.auto_cache_base = 0;
    dopt.auto_gpu_limit = 0;
    if (want_dgpu != 0) {
        const char *dc_env = env_get("DRAFT_CTX");
        int dctx = (dc_env && atoi(dc_env) > 0) ? atoi(dc_env) : 4096;
        if (dctx < 256) dctx = 256;
        if (dopt.ctx_len > dctx) dopt.ctx_len = dctx;
        if (dopt.kv_initial <= 0 || dopt.kv_initial > 2048)
            dopt.kv_initial = dopt.ctx_len < 2048 ? dopt.ctx_len : 2048;
    }
    Model *dm = srv_load_one_model(lm_path, &dopt);
    if (!dm) {
        if (err && err_cap) snprintf(err, err_cap, "Failed to load draft model '%s'.", lm_path);
        return -1;
    }
    if (model_is_dense_pilot(dm)) {
        model_free(dm);
        if (err && err_cap) snprintf(err, err_cap, "Native v3 dense layout pilots cannot serve as external draft models.");
        return -2;
    }
    if (!dlm_models_compatible(dm, target_m)) {
        model_free(dm);
        if (err && err_cap) snprintf(err, err_cap, "%s cannot be paired with the active model (requires matching family/tokenizer and plain attention in both).", lm_path);
        return -1;
    }
    int v = model_vocab(dm);
    float *dl = (v > 0 && (size_t)v <= SIZE_MAX / sizeof *dl) ? (float *)malloc((size_t)v * sizeof *dl) : NULL;
    if (!dl) {
        model_free(dm);
        if (err && err_cap) snprintf(err, err_cap, "Out of memory allocating draft score row.");
        return -1;
    }
    dlm_close_global();
    g_dlm = dm;
    g_dlogits = dl;
    g_dhn = 0;
    if (!s->quiet)
        fprintf(stderr, "draft model: %s (%d layers, %s%s), vocab %d\n", lm_path, model_cfg(g_dlm, C_LAYERS),
                model_gpu_layers(g_dlm) > 0 ? "GPU" : "CPU",
                model_gpu_head(g_dlm) ? " + GPU head" : "", v);
    return 0;
}
static int dlm_sync(const Model *tm) {   /* the draft model reads what the main model has read */
    int n = model_pos(tm);
    if (n < 0 || n >= model_ctx(g_dlm) - 4 || dlm_reserve(n)) return -1;
    int *th = (int *)malloc(sizeof(int) * (size_t)(n + 1));
    if (!th) return -1;
    model_history(tm, th, n);
    if (model_pos(g_dlm) != g_dhn) { model_reset(g_dlm); g_dhn = 0; }
    int l = 0;
    while (l < n && l < g_dhn && g_dh[l] == th[l]) l++;
    if (g_dhn > l) l = dlm_cut(l);
    if (l < n) {
        int dv = model_vocab(g_dlm);
        for (int i = l; i < n; i++) {
            if ((unsigned)th[i] >= (unsigned)dv) { free(th); return -1; }
        }
        if (model_prefill_mm(g_dlm, th+l, n-l, NULL, NULL, NULL, NULL, request_stop, NULL)) {
            model_reset(g_dlm); g_dhn = 0; free(th); return -1;
        }
        memcpy(g_dh + l, th + l, sizeof(int) * (size_t)(n - l));
        g_dhn = n;
    }
    free(th);
    return 0;
}
static int dlm_draft(const Model *tm, int tok_id, int K, int *drafts) {   /* tok_id: the next word, which the main model has not read yet */
    int V = model_vocab(g_dlm), Vt = model_vocab(tm), Vc = V < Vt ? V : Vt;
    if (K < 1 || (unsigned)tok_id >= (unsigned)Vc) return 0;
    if (dlm_sync(tm)) return 0;
    const char *dc_env = env_get("DRAFT_CHAIN");
    int allow_chain = !(dc_env && !strcmp(dc_env, "0"));
    int t = tok_id, nd = 0;
    while (nd < K) {
        if (gen_stopped() || model_pos(g_dlm) + 2 >= model_ctx(g_dlm)) break;
        if (allow_chain && K - nd >= 2 && model_gpu_layers(g_dlm) > 0 && model_gpu_head(g_dlm)) {
            int rem = K - nd;
            int c = model_chain_greedy(g_dlm, t, drafts + nd, rem);
            if (c < 0) { model_reset(g_dlm); g_dhn = 0; break; }
            if (c > 0) {
                if (g_dhn > INT_MAX - c || dlm_reserve(g_dhn + c)) { model_reset(g_dlm); g_dhn = 0; break; }
                for (int j = 0; j < c; j++) g_dh[g_dhn++] = j ? drafts[nd + j - 1] : t;
                int stopped = 0;
                for (int j = 0; j < c; j++) {
                    int id = drafts[nd + j];
                    if ((unsigned)id >= (unsigned)Vc) {
                        dlm_cut(g_dhn - (c - j));
                        nd += j;
                        stopped = 1;
                        break;
                    }
                    if (is_stop(id)) {
                        if (j + 1 < c) dlm_cut(g_dhn - (c - j - 1));
                        nd += j + 1;
                        stopped = 1;
                        break;
                    }
                }
                if (stopped) break;
                nd += c;
                t = drafts[nd - 1];
                continue;
            }
        }
        if (g_dhn == INT_MAX || dlm_reserve(g_dhn+1)) break;
        int best = -1;
        if (model_gpu_head(g_dlm)) {
            model_pick_config(g_dlm, 1, 0.0f, NULL, 0);
            model_sample_config(g_dlm, 0.0f, 1.0f, NULL, 0);
            if (model_forward(g_dlm, &t, 1, g_dlogits, FWD_PICK)) { model_reset(g_dlm); g_dhn = 0; break; }
            g_dh[g_dhn++] = t;
            const Pick *dpk = model_picks(g_dlm);
            if (dpk && dpk[0].n >= 1 && (unsigned)dpk[0].id[0] < (unsigned)Vc) best = dpk[0].id[0];
            else {
                model_row_logits(g_dlm, 0, g_dlogits);
                best = 0;
                for (int j = 1; j < Vc; j++) if (g_dlogits[j] > g_dlogits[best]) best = j;
            }
        } else {
            if (model_forward(g_dlm, &t, 1, g_dlogits, 0)) { model_reset(g_dlm); g_dhn = 0; break; }
            g_dh[g_dhn++] = t;
            best = 0;
            for (int j = 1; j < Vc; j++) if (g_dlogits[j] > g_dlogits[best]) best = j;
        }
        drafts[nd++] = best; t = best;
        if (is_stop(best)) break;
    }
    return nd;
}

static float gpu_top_p(const Settings *s) {   /* the GPU compares a float sum with it: round up so the cut falls where the CPU's double compare puts it */
    if (s->top_p >= 1.0) return INFINITY;   /* include all kept ids despite float cumulative rounding */
    float tp = (float)s->top_p;
    return (double)tp < s->top_p ? nextafterf(tp, 2.0f) : tp;
}
/* A bounded GPU pick is valid only if it can represent the requested K and
   no per-token CPU legality mask can change between verification rows. */
static int pick_setup(Model *m, const Settings *s, CallState *cs) {
    if (!model_gpu_head(m) || (cs && (cs->filter || cs->no_calls || cs->force_call || cs->gbnf))) return 0;
    int full_vocab_gpu = s->temperature > 0 && s->top_k == 0 && s->top_p >= 0.9999 && s->gpu_sample;
    if (s->temperature > 0 && ((float)s->temperature == 0.0f || s->temperature > FLT_MAX)) return 0;
    if (s->temperature > 0 && !full_vocab_gpu && (s->top_k < 1 || s->top_k > PICK_MAX)) return 0;
    model_pick_config(m, s->temperature <= 0 ? 1 : full_vocab_gpu ? 0 : s->top_k, (float)s->presence_penalty, NULL, 0);
    model_sample_config(m, !s->gpu_sample ? 0.0f : s->temperature <= 0 ? -1.0f : (float)s->temperature,
                        full_vocab_gpu ? 1.0f : gpu_top_p(s), NULL, 0);
    return 1;
}
/* the random numbers the draws of the next n rows will use, without taking them from the stream yet (gpu_take does) */
static void gpu_rand(Model *m, const Settings *s, int n) {
    if (!s->gpu_sample || s->temperature <= 0) return;
    float u[SPEC_MAX + 1];
    uint64_t keep = rng_state;
    for (int i = 0; i < n; i++) u[i] = rng_float();
    rng_state = keep;
    model_sample_config(m, (float)s->temperature, (s->top_k == 0 && s->top_p >= 0.9999) ? 1.0f : gpu_top_p(s), u, n);
}
static void gpu_take(int k) { while (k-- > 0) rng_float(); }
static int in_filtered_call(const CallState *cs) {
    return cs && ((cs->filter && cs->in_call) || (cs->force_call && cs->ncalls == 0 && !cs->thinking) || (cs->gbnf && !cs->thinking));
}
/* the distribution for row a of the last forward: from the picked words, or from the logits (cs_mask first). A row whose call
   state changed into a filtered call after the forward gets its full logits from the CPU (model_row_logits). */
static void row_dist(Model *m, const Settings *s, CallState *cs, const Pick *pk, float *lg, int a, const uint8_t *seen, Dist *d) {
    const Tokenizer *tok = model_tokenizer(m);
    if (pk && !in_filtered_call(cs)) { pick_dist(&pk[a], s, d); return; }
    if (pk || model_draws(m)) model_row_logits(m, a, lg);
    cs_mask(cs, tok, lg);
    make_dist(lg, model_vocab(m), s, seen, d);
}
static void mark_seen(Model *m, uint8_t *seen, int id) { seen[id] = 1; model_pick_seen(m, id); }
enum { GEN_SS_ERROR = -2, GEN_SCORE_ERROR = -3, GEN_CANCELLED = -4, GEN_FORWARD_ERROR = -5, GEN_KV_IO_ERROR = -6 };
static const char kv_io_error[] = "KV spill read failed; model state discarded";
static void discard_turn(Model *m) {
    model_reset(m);
    if (g_dlm) { model_reset(g_dlm); g_dhn = 0; }
}
/* Counts at the output-router boundary, which includes reasoning/tool units
   and excludes unused samples. Transport delivery and cached state are separate. */
static void profile_init(ModelProfile *p, Model *m, int tokens, const char *scope) {
    memset(p, 0, sizeof *p);
    p->target = m; p->phase = MP_PROMPT; p->prompt_tokens = tokens; p->scope = scope;
    p->prompt_s = p->first_sample_s = p->first_visible_s = -1.0;
}
static double profile_start(const ModelProfile *p) { return p ? now_sec() : 0.0; }
static void profile_end(ModelProfile *p, enum ModelProfStage stage, double start) {
    if (p) model_profile_timing(p, stage, now_sec() - start);
}
typedef struct { double start; uint64_t copies; } ProfileProposal;
static ProfileProposal profile_propose(ModelProfile *p) {
    if (!p) return (ProfileProposal){0};
    p->phase = MP_DRAFT;
    return (ProfileProposal){now_sec(), p->copy_selected};
}
static enum ModelProfSource profile_proposed(ModelProfile *p, ProfileProposal stamp,
                                              enum ModelProfSource producer, int n, int attempted) {
    if (!p) return producer;
    p->phase = MP_DECODE;
    if (producer == MP_NONE) return producer;
    p->pending_producer_s = 0.0;
    if (attempted) {
        ++p->draft[producer].attempts;
        p->pending_producer_s = now_sec() - stamp.start;
        p->draft[producer].producer_s += p->pending_producer_s;
    }
    enum ModelProfSource source = p->copy_selected != stamp.copies ? MP_COPY : producer;
    if (n > 0) p->draft[source].proposed += (uint64_t)n;
    return source;
}
static ModelProfDraft *profile_round(ModelProfile *p, enum ModelProfSource source, int proposals) {
    if (!p) return NULL;
    ModelProfDraft *r = &p->draft[source];
    ++r->rounds; ++r->outputs; /* the known token was already emitted */
    r->offered += (uint64_t)proposals;
    r->bound_producer_s += p->pending_producer_s;
    p->pending_producer_s = 0.0;
    p->phase = MP_VERIFY;
    return r;
}
static void profile_round_keep(ModelProfile *p, ModelProfDraft *r, int width, int accepted) {
    if (r) {
        int bucket = width > 4 ? 4 : width - 1;
        ++r->completed; ++r->accepted_len[accepted];
        ++p->width_commits[bucket]; p->width_accepted[bucket] += (uint64_t)accepted;
    }
}
static void profile_row_dist(ModelProfile *p, Model *m, const Settings *s, CallState *cs, const Pick *pk,
                             float *lg, int a, const uint8_t *seen, Dist *d) {
    double t = profile_start(p);
    row_dist(m, s, cs, pk, lg, a, seen, d);
    profile_end(p, MP_SAMPLE, t);
}
static int profile_dist_sample(ModelProfile *p, const Dist *d, int except) {
    double start = profile_start(p);
    int token = dist_sample(d, except);
    profile_end(p, MP_DRAW, start);
    return token;
}
/* The cost unit is a completed round, from its known token through repair of the
   committed state. Active policy never pipelines the next proposal. A real plain
   round takes the ordinary target path with the *same loaded* model/resources;
   cache maintenance belongs to the round, not an imagined unloaded baseline. */
enum { COST_RUN = 4, COST_HOLD = 32, COST_BUCKET = 1024 };
typedef struct { double wall; uint64_t tokens, rounds; } CostWindow;
typedef struct {
    uint64_t rounds, attempts, offered, accepted, outputs, failed, clipped, empty, expert_sets;
    double wall, partial;
} CostSource;
typedef struct {
    int on, limit, pin, incumbent, challenger, cursor, pair, hold, episode, stage, in_stage, min_depth;
    int depth, open, band, phase, mixed, viable, offered, attempts, from, transitions, decisions;
    const char *reason;
    enum ModelProfSource producer, source;
    double start; uint64_t experts;
    CostWindow arm[2], last[2];
    int last_depth[2];
    CostSource stats[MP_SOURCES];
    ModelSpecMeter meter, *previous;
} SpecCost;
static void cost_clear_pair(SpecCost *c) {
    memset(c->arm, 0, sizeof c->arm); c->stage = c->in_stage = 0;
}
static int cost_arm(const SpecCost *c) {
    /* ABBA / BAAB: local adjacent windows; 8 completed rounds per arm. */
    return ((c->stage == 1 || c->stage == 2) != (c->episode & 1));
}
static void cost_begin(SpecCost *c, Model *m, int phase, int remaining, int n_gen) {
    if (!c->on) return;
    int pos = model_pos(m), band = pos / COST_BUCKET;
    if (c->band != band || c->phase != phase) {
        cost_clear_pair(c); c->band = band; c->phase = phase;
    }
    /* Both arms need room for the widest legal candidate, including a routed
       copy which may exceed requested neural depth. Do not learn from tails. */
    c->viable = remaining > c->limit + 2 && model_ctx(m)-pos > c->limit + 2;
    c->depth = !c->viable ? 0 : !c->hold && cost_arm(c) ? c->challenger : c->incumbent;
    c->source = MP_NONE; /* no producer is charged until a proposal was attempted */
    c->from = n_gen; c->mixed = c->offered = c->attempts = 0;
    c->experts = c->meter.cpu_expert_sets;
    c->start = now_sec(); c->open = 1;
}
static void cost_finish(SpecCost *c, Model *m, int n_gen, int accepted, int completed, int eligible) {
    if (!c->open) return;
    double dt = now_sec() - c->start;
    CostSource *z = &c->stats[c->source];
    z->rounds++; z->attempts += c->attempts; z->offered += c->offered;
    if (c->attempts && !c->offered) z->empty++;
    z->expert_sets += c->meter.cpu_expert_sets - c->experts;
    int n = n_gen - c->from;
    c->open = 0;
    if (!(dt >= 0 && isfinite(dt))) { c->reason = "clock"; cost_clear_pair(c); return; }
    z->wall += dt;
    if (!completed) { z->partial += dt; z->failed++; return; }
    z->accepted += accepted; z->outputs += n;
    if (!eligible || !c->viable || c->mixed || model_pos(m)/COST_BUCKET != c->band || n < 1) {
        z->clipped++; cost_clear_pair(c); return;
    }
    if (c->hold) { if (--c->hold == 0) cost_clear_pair(c); return; }
    int arm = cost_arm(c);
    CostWindow *w = &c->arm[arm];
    w->rounds++; w->tokens += n; w->wall += dt;
    if (++c->in_stage < COST_RUN) return;
    c->in_stage = 0;
    if (++c->stage < 4) return;
    CostWindow a = c->arm[0], b = c->arm[1];
    c->last[0] = a; c->last[1] = b;
    c->last_depth[0] = c->incumbent; c->last_depth[1] = c->challenger;
    int prev = c->incumbent;
    /* Sum / sum, not mean of per-round rates. Keep the incumbent unless
       the challenger wins by a material margin; never act on hit rate alone. */
    if (a.rounds >= 2*COST_RUN && b.rounds >= 2*COST_RUN && a.tokens && b.tokens && a.wall > 0 && b.wall > 0) {
        c->decisions++;
        if (b.wall/b.tokens < 0.92*(a.wall/a.tokens)) c->incumbent = c->challenger;
        c->transitions += prev != c->incumbent;
        c->reason = prev != c->incumbent ? (c->incumbent ? "lower-committed-cost" : "plain-cheaper") : "hysteresis-hold";
    }
    c->episode++; c->hold = COST_HOLD;
    /* Regularly reprice plain, including after a pause. Between plain checks
       cycle through *loaded* legal depths; never create a new drafter. */
    int low=c->min_depth ? c->min_depth : 1;
    if (c->pin || c->pair <= low) c->challenger = c->incumbent ? 0 : c->pair;
    else if (c->incumbent && !(c->episode & 1)) c->challenger = 0;
    else { do { c->cursor = c->cursor<low || c->cursor>=c->pair ? low : c->cursor+1; } while (c->cursor == c->incumbent); c->challenger = c->cursor; }
    cost_clear_pair(c);
}
static void cost_report(const SpecCost *c, const char *inactive, const char *label) {
    static const char *const names[MP_SOURCES]={"plain","mtp","external","dflash","solospec","copy"};
    fprintf(stderr, "%s state=%s producer=%s depth=%d fixed=%d decisions=%d transitions=%d"
            " last_pair_depth=%d/%d last_wall_ms=%.3f/%.3f last_outputs=%" PRIu64 "/%" PRIu64
            " last_rounds=%" PRIu64 "/%" PRIu64 "\n",
            label,inactive ? inactive : c->reason,names[c->producer],c->incumbent,c->pin,c->decisions,c->transitions,
            c->last_depth[0],c->last_depth[1],1000*c->last[0].wall,1000*c->last[1].wall,
            c->last[0].tokens,c->last[1].tokens,c->last[0].rounds,c->last[1].rounds);
    for (int i=0;c->on && i<MP_SOURCES;i++) {
        const CostSource *z=&c->stats[i];
        char ms[40] = "n/a";
        if (z->outputs) snprintf(ms, sizeof ms, "%.3f", 1000*(z->wall-z->partial)/z->outputs);
        const char *status = z->rounds ? "observed" : i==MP_NONE || i==(int)c->producer || i==MP_COPY ? "not-observed" : "not-selected";
        fprintf(stderr,"%s source=%s status=%s rounds=%" PRIu64 " attempts=%" PRIu64
                " offered=%" PRIu64 " accepted=%" PRIu64 " committed=%" PRIu64 " empty=%" PRIu64
                " wall_ms=%.3f partial_ms=%.3f completed_ms_per_token=%s incomplete=%" PRIu64 " excluded=%" PRIu64
                " cpu_distinct_expert_layer_jobs=%" PRIu64 "\n",label,names[i],status,z->rounds,z->attempts,
                z->offered,z->accepted,z->outputs,z->empty,1000*z->wall,1000*z->partial,ms,z->failed,z->clipped,z->expert_sets);
    }
}
/* Request-local timing. Only a useful, plain, logically fresh CPU turn can
   teach the pilot. File preloading is advisory, not proof against page faults;
   neither these samples nor power-source class identify thermal throttling. */
typedef struct {
    double engine, wall, max;
    int n;
} SustainGaps;
typedef struct {
    AutoSustainEvidence ev;
    SysMemoryPressure pressure;
    const char *cache, *reason;
    int cached, processed, power, online, reduced, spin_live, measure, previous_pos, early_band;
    unsigned early_head, early_n;
    int late_n, sink_slow;
    double t0, previous_ready, previous_end, previous_sink, poll_at;
    double early[AUTO_SUSTAIN_PAIRS], late_sum, late_max;
    SustainGaps phase[2];
} SustainTurn;

static struct {
    AutoSustainPilot pilot;
    AutoProfile profile;
    uint64_t file;
    int saw_fresh;
    const char *reason;
} sustained;
/* Like g_hook, borrowed only with the serialized server engine held. */
static SustainTurn *srv_sustained;

static void sustain_inputs(SustainTurn *t, const Model *m, const Settings *s,
                           const Toks *prompt, const Images *im, int thinking,
                           const CallState *cs, int spec) {
    t->power=history_power();
    if (!t->cache) {
        t->cached=model_pos(m); t->processed=prompt->n;
        t->cache=t->cached ? "resident" : "fresh-kv";
    }
    t->measure=!spec && !s->spec_cost && !s->copy_index;
    if (t->reason) return;
    if (sustained.reason) t->reason=sustained.reason;
    else if (!t->power) t->reason="unknown-power";
    else if (!pool_idle_spin_available()) t->reason="worker-spin-unavailable-or-pinned";
    else if (t->cached || strcmp(t->cache,"fresh-kv")) t->reason="unmatched-cache";
    else if (!t->measure || thinking || cs || im->n || prompt->has_mm || s->temperature!=0 ||
             s->presence_penalty!=0 || s->draft_words_adapt || s->memory_pressure ||
             g_print_ids || g_observe_json) t->reason="dynamic-request";
    else if (session_features(m).weight_io || !sustained.file || sustained.file!=latency_file_stamp(m) ||
             prompt->n<=0 || (size_t)prompt->n>SIZE_MAX/sizeof *prompt->v)
        t->reason="unverified-model";
    if (!t->reason) {
        const int shape[]={t->power, g_hook!=NULL, s->max_tokens, model_ctx(m), t->processed,
                           pool_size(), s->profile, s->fast_scores, s->batch};
        uint64_t k=auto_latency_hash(sustained.file,shape,sizeof shape);
        t->ev.key=auto_latency_hash(k,prompt->v,(size_t)prompt->n*sizeof *prompt->v);
        if (!t->ev.key) t->reason="unverified-workload";
    }
}

static int sustain_power_pressure(SustainTurn *t, double now) {
    return history_power()==t->power &&
           sys_memory_pressure_sample(&t->pressure,now)==SYS_PRESSURE_NORMAL;
}

static void sustain_decode_begin(SustainTurn *t, double now) {
    t->t0=now;
    t->previous_pos=-1;
    t->early_band=-1;
    t->poll_at=now+5.0;
    if (!strcmp(t->cache,"fresh-kv") && !sustained.saw_fresh) {
        sustained.saw_fresh=1;
        t->cache="first-fresh-kv"; /* initial logical KV state, not a measured disk cold start */
        if (!t->reason) t->reason="startup-excluded";
    }
    if (!t->reason) {
        if (!sustain_power_pressure(t,now)) t->reason="power-or-memory-pressure";
        else {
            t->online=1;
            if (auto_sustain_choose(&sustained.pilot,t->ev.key,now))
                t->reduced=t->spin_live=pool_idle_spin_set(1);
        }
    }
}

/* Measure ready-to-ready separately from the elapsed time after the last
   output sink. Skip the interval crossing 60 sec; it belongs to neither phase.
   Keep only the eight nearby early/late gaps in one narrow context band for
   control; full phase gap statistics are diagnostic and never drive policy. */
/* Rollback is allowed at a drained ordinary token boundary, but no new
   treatment may begin there. Keep reduced set for invalid-trial cooldown. */
static void sustain_restore_spin(SustainTurn *t) {
    if (t->spin_live) { pool_idle_spin_set(0); t->spin_live=0; }
}

static void sustain_token(SustainTurn *t, int tok, int pos, int thinking) {
    double at=now_sec();
    if (t->online && !t->reason && at>=t->poll_at) {
        t->poll_at=at+5.0;
        if (!sustain_power_pressure(t,at)) t->reason="power-or-memory-pressure";
    }
    if (!t->reason && (thinking || tok==SP.think || tok==SP.think_end || tok==SP.tc || tok==SP.tc_end))
        t->reason="structured-output-transition";
    if (t->online && !t->reason && !t->sink_slow)
        t->ev.work=auto_latency_hash(t->ev.work,&tok,sizeof tok);
    int phase=at-t->t0>=60.0, pphase=t->previous_ready-t->t0>=60.0;
    if (t->previous_pos>=0 && pos==t->previous_pos+1 &&
        t->previous_sink>0.20*(at-t->previous_end)) t->sink_slow=1;
    if (t->previous_pos>=0 && phase==pphase && pos==t->previous_pos+1) {
        double wall=at-t->previous_ready, engine=at-t->previous_end;
        if (isfinite(engine) && wall>=engine && engine>0) {
            SustainGaps *g=&t->phase[phase];
            g->n++; g->engine+=engine; g->wall+=wall;
            if (wall>g->max) g->max=wall;
            int band=pos/64;
            if (!phase) {
                if (band!=t->early_band || (t->early_n && pos!=t->ev.early_pos+1)) {
                    t->early_n=t->early_head=0; t->early_band=band;
                }
                if (t->previous_pos/64==band) {
                    t->early[t->early_head]=engine;
                    t->early_head=(t->early_head+1)%AUTO_SUSTAIN_PAIRS;
                    if (t->early_n<AUTO_SUSTAIN_PAIRS) t->early_n++;
                    t->ev.early_pos=pos;
                }
            } else if (t->early_n==AUTO_SUSTAIN_PAIRS && band==t->early_band &&
                       t->previous_pos/64==band && t->late_n<AUTO_SUSTAIN_PAIRS &&
                       (!t->late_n || pos-t->ev.late_pos==t->late_n)) {
                if (!t->late_n) t->ev.late_pos=pos;
                t->late_n++; t->late_sum+=engine;
                if (engine>t->late_max) t->late_max=engine;
            }
        }
    }
    if (t->reason || t->sink_slow) sustain_restore_spin(t);
    t->previous_ready=at; t->previous_pos=pos;
}

static void sustain_print_gaps(const char *name, const SustainGaps *g, int useful) {
    if (!useful || !g->n || g->wall<=0)
        fprintf(stderr," %s=unknown", name);
    else fprintf(stderr," %s_gaps=%d %s_tok_s=%.2f %s_gap_ms=%.2f %s_max_gap_ms=%.2f"
                        " %s_engine_gap_ms=%.2f",name,g->n,name,g->n/g->wall,
                        name,1000*g->wall/g->n,name,1000*g->max,name,1000*g->engine/g->n);
}

static void sustain_finish(SustainTurn *t, const Model *m, int useful, int committed,
                           double answer, double prefill, int serving) {
    double now=now_sec();
    if (t->online && !t->reason && !sustain_power_pressure(t,now))
        t->reason="power-or-memory-pressure";
    if (t->online && !t->reason && sustained.file!=latency_file_stamp(m))
        t->reason="model-changed";
    if (!t->reason && t->sink_slow) t->reason="sink-interference";
    const char *decision=t->reason;
    if (t->online) {
        int paired=!t->reason && t->late_n==AUTO_SUSTAIN_PAIRS && useful && committed>0;
        if (paired) {
            const int early_first=t->ev.early_pos-AUTO_SUSTAIN_PAIRS+1;
            const int span=t->ev.late_pos-t->ev.early_pos+2*(AUTO_SUSTAIN_PAIRS-1);
            /* Do not interpret a meaningful relative context increase as a
               power/thermal signal, even inside one absolute context band. */
            if (early_first<128 || span>early_first/12) {
                t->reason=decision="context-window-too-wide";
                paired=0;
            }
        }
        if (paired) {
            t->ev.committed=committed;
            t->ev.band=t->early_band;
            for (unsigned i=0;i<AUTO_SUSTAIN_PAIRS;i++) t->ev.early+=t->early[i]/AUTO_SUSTAIN_PAIRS;
            t->ev.late=t->late_sum/AUTO_SUSTAIN_PAIRS; t->ev.late_max=t->late_max;
        }
        const char *policy=auto_sustain_observe(&sustained.pilot,paired?&t->ev:NULL,
                                                sustained.profile,t->reduced,now);
        if (!decision) decision=policy;
    }
    fprintf(stderr,"SUSTAINED profile=%s power=%s power_source=%s route=%s cache=%s cached=%d"
                   " processed=%d spin=%s decision=%s",
            auto_profile_name(sustained.profile),t->power==1?"ac":t->power==2?"battery":"unknown",
#ifdef _WIN32
            "GetSystemPowerStatus",
#else
            "unavailable",
#endif
            session_features(m).accelerated?"vulkan-or-hybrid":"cpu",t->cache?t->cache:"unknown",t->cached,t->processed,
            t->reduced?"reduced":"static",decision?decision:"insufficient-matched-evidence");
    if (useful) fprintf(stderr," fresh_prefill_s=%.3f committed=%d committed_decode_s=%.3f",
                        prefill,committed,g_gt.decode_s);
    else fputs(" committed=unknown committed_decode_s=unknown",stderr);
    if (useful && t->late_n==AUTO_SUSTAIN_PAIRS)
        fprintf(stderr," pair_early_pos=%d pair_late_pos=%d",t->ev.early_pos,t->ev.late_pos);
    fprintf(stderr," first_visible_scope=%s",serving?"engine":"console-write");
    if (useful && answer>=0) fprintf(stderr," first_visible_s=%.3f",answer);
    else fputs(" first_visible_s=unknown",stderr);
    fprintf(stderr," queue=%s watts=unknown",serving?"separate-server-timings":"not-applicable");
    sustain_print_gaps("first_minute",&t->phase[0],useful);
    sustain_print_gaps("after_minute",&t->phase[1],useful);
    fputc('\n',stderr);
}

/* Diagnostic only. The native path may return only one device ID. Scores
   mode requests the full row instead, keeping the selected projection backend. */
static void trace_greedy_row(int step, int id, int reference, const float *scores, int vocab,
                             const uint8_t *seen, float penalty) {
    fprintf(stderr,"GREEDY_TRACE step=%d id=%d",step,id);
    if (scores) {
        Cand best={-INFINITY,-1}, second=best;
        for (int i=0;i<vocab;i++) {
            Cand x={seen[i] ? scores[i]-penalty : scores[i],i};
            if (!isfinite(x.p)) continue;
            if (cand_better(x,best)) { second=best; best=x; }
            else if (cand_better(x,second)) second=x;
        }
        if (reference>=0) {
            float target=scores[reference]-(seen[reference]?penalty:0.0f);
            fprintf(stderr," reference=%d target=%.9g loss=%.9g",reference,target,(double)best.p-target);
        }
        if (second.id>=0)
            fprintf(stderr," best=%d score=%.9g seen=%d second=%d score2=%.9g seen2=%d gap=%.9g",
                    best.id,best.p,seen[best.id],second.id,second.p,seen[second.id],(double)best.p-second.p);
    }
    fputc('\n',stderr);
}

static int generate_scoped(Model *m, const Settings *s, Toks *prompt, Images *im, float *logits, int thinking,
                           SpecStats *st, CallState *cs, Dist *d, uint8_t *seen, float *vl, ModelProfile *pf,
                           SustainTurn *sustain) {
    const Tokenizer *tok = model_tokenizer(m);
    int V = model_vocab(m);
    double t0 = now_sec();
    if (model_pos(m) + prompt->n + 1 >= model_ctx(m)) {
        g_gt.end = CHAT_END_CONTEXT;
        fprintf(stderr, "\n[the conversation is full (%d tokens). Type /reset to start over, or raise 'context']\n", model_ctx(m));
        return -1;
    }
    int trusted_floor = model_pos(m); /* old snapshot/slot history has no embedded-row provenance */
    int fresh_words = trusted_floor == 0;
    if (pf) pf->phase = MP_PROMPT;
    int pre = feed_prompt(m, prompt, im, model_cfg(m, C_HIDDEN), logits);
    if (pf) {
        if (pf->prompt_s < 0) pf->prompt_s = 0;
        pf->prompt_s += now_sec() - t0;
    }
    if (pre || gen_stopped()) {
        if (pre == MODEL_KV_IO_ERROR) return GEN_KV_IO_ERROR;
        if (pre == MODEL_PREFILL_CANCELLED || gen_stopped()) return GEN_CANCELLED;
        fprintf(stderr, "forward failed\n"); return GEN_FORWARD_ERROR;
    }
    double t1 = now_sec();
    if (session_features(m).short_conv && !g_hook && env_get("GPU_TRAFFIC") && atoi(env_get("GPU_TRAFFIC"))) {
        fprintf(stderr,"LIQUID_PREFILL start_pos=%d tokens=%d wall_ms=%.3f gpu_layers=%d gpu_head=%d\n",
                trusted_floor,prompt->n,1000.0*(t1-t0),model_gpu_layers(m),!!model_gpu_head(m));
    }
    if (sustain) sustain_decode_begin(sustain,t1); /* prefill jobs are drained */
    if (pf) { pf->phase = MP_DECODE; pf->decode_started = 1; }
    int n_gen = 0, stop = 0, forward_rc = 0;
    g_lead_strip = model_tokenizer(m)->spm;
    if (thinking && !g_hook) out_write(GRAY, strlen(GRAY));
    model_pick_seen(m, -1);
    if (cs) cs_start(cs, thinking);
    int tok_id = -1;
    if (s->max_tokens > 0) {
        double ts = profile_start(pf);
        cs_mask(cs, tok, logits);
        make_dist(logits, V, s, seen, d);
        profile_end(pf, MP_SAMPLE, ts);
        if (gen_stopped()) { if (pf) pf->decode_s = now_sec() - t1; return GEN_CANCELLED; }
        if (!d->n) {
            if (pf) pf->decode_s = now_sec() - t1;
            fprintf(stderr, "no finite admissible target scores\n");
            return GEN_SCORE_ERROR;
        }
        tok_id = profile_dist_sample(pf, d, -1);
        g_gt.first_internal = now_sec();
    }
    int use_df = model_dflash_available(m);   /* a DFlash draft replaces MTP drafting */
    uint64_t eh0 = 0, eu0 = 0;
    model_expert_stats(m, &eh0, &eu0, NULL, NULL, NULL);
    int use_lm = !use_df && g_dlm != NULL;   /* a draft .vklm model */
    int use_ss = !use_df && !use_lm && model_ss_ok(m);   /* SoloSpec: the model drafts with its own weights + LoRA */
    int use_mtp = !use_df && !use_lm && !use_ss && s->mtp && model_mtp_available(m);
    QuestVerify *qv=NULL;
    const char *qv_reason="requires-fresh-raw-text";
    if (s->quest_pages && !g_hook && !cs && !thinking && !im->n && !prompt->has_mm &&
        !trusted_floor && !use_df && !use_lm && !use_ss && !use_mtp)
        qv=model_quest_begin(m,s->quest_pages,s->quest_recent,s->max_tokens,&qv_reason);
    const char *grammar_inactive = !s->grammar_head ? "off" :
        !cs || !cs->filter || cs->no_calls || cs->gbnf ? "no-filtered-qwen-tools" :
        use_mtp || use_df || use_lm || use_ss || s->copy_index || s->spec_cost ? "competing-draft" :
        s->memory_pressure || s->sustained_policy || session_features(m).weight_io ? "competing-runtime-pilot" :
        !model_grammar_head_available(m) ? "unsupported-model-or-device" :
        im->n || prompt->has_mm ? "multimodal" :
        !tools_grammar_head_supported(cs->tools) ? "unsupported-schema" : NULL;
    if (cs) cs->grammar.state = grammar_inactive ? grammar_inactive : "eligible";
    int grammar_forced = 0;
    int K;
    int adapt = 0, adapt_good = 0, adapt_bad = 0, adapt_kmin = 0, adapt_kmax = 0;
    double adapt_rate = 0;   /* EMA of the acceptance rate, for the report */
    int mtp_adapt = 0, mtp_adapt_good = 0, mtp_adapt_bad = 0;
    double mtp_adapt_rate = 0;   /* EMA of the MTP acceptance rate, for the report */
    int lm_adapt = 0, lm_adapt_good = 0, lm_adapt_bad = 0;
    if (use_df) {
        /* default 4: measured fastest on a 4-core CPU; the full block (8/16) needs fast
           verification and high acceptance to pay off */
        int vb = s->dflash_block > 1 ? s->dflash_block : 4;
        if (vb > SPEC_MAX + 1) vb = SPEC_MAX + 1;
        K = vb - 1;
        int df_auto = !opt_is_set(find_opt("dflash_adapt")) && !opt_is_set(find_opt("dflash_block")) &&
                      !(env_get("DFLASH_ADAPT") && !strcmp(env_get("DFLASH_ADAPT"), "0"));
        adapt = s->dflash_adapt || s->auto_df_pilot || df_auto;
        if (adapt) {   /* never above the block the draft model supports (model_dflash_block) */
            int mk = model_dflash_block(m) - 1;
            if (mk > K) mk = K;
            if (mk < DFLASH_ADAPT_MIN) adapt = 0;
            else { adapt_kmin = DFLASH_ADAPT_MIN; adapt_kmax = mk; }
        }
    } else K = s->draft_tokens < 1 ? 1 : s->draft_tokens > SPEC_MAX ? SPEC_MAX : s->draft_tokens;
    if (s->mtp_adapt && use_mtp) {   /* adapt the MTP depth within 1..draft_tokens (K is already clamped to SPEC_MAX) */
        if (K > 1) { mtp_adapt = 1; adapt_kmin = 1; adapt_kmax = K; }
    }
    int think_cap = resolve_thinking_budget(s, g_turn_effort, g_turn_user_text, prompt->n, s->max_tokens);
    int think_tokens = 0;
    int words_phase = thinking != 0, words_mixed = 0, words_guarded = 0;
    if (s->draft_words_adapt || pf) {
        const char *inactive = !s->draft_words_adapt ? "off" :
            opt_is_set(find_opt("draft_words")) ? "manual-size" : !use_mtp ? "not-native-mtp" :
            s->temperature > 0 ? "sampled-policy" : cs ? "tool-policy" :
            im->n ? "mixed-history" : !fresh_words ? "cached-or-continuation" :
            (thinking && (s->loop_guard || think_cap > 0)) ? "guarded-thinking" :
            s->max_tokens < 2 * 8 * (K + 1) + 2 ? "short-request" : NULL;
        model_draft_words_begin(m, inactive, K, words_phase);
    }
    int drafts[SPEC_MAX], nd = 0, seq[SPEC_MAX + 1];
    int first_proposal = 1;
    enum ModelProfSource producer = use_df ? MP_DFLASH : use_lm ? MP_EXTERNAL : use_ss ? MP_SOLOSPEC :
                                    use_mtp ? MP_MTP : MP_NONE;
    enum ModelProfSource proposal = producer;
    SpecCost cost = {0};
    cost.producer = producer;
    int safe_width = model_spec_limit(m);
    if (use_mtp && !mtp_adapt && !opt_is_set(find_opt("mtp_adapt")) &&
        !opt_is_set(find_opt("draft_tokens")) &&
        !(env_get("MTP_ADAPT") && !strcmp(env_get("MTP_ADAPT"), "0")) && safe_width >= 2) {
        mtp_adapt = 1;
        adapt_kmin = 1;
        adapt_kmax = safe_width < 4 ? safe_width : 4;
        if (K > adapt_kmax) K = adapt_kmax;
    }
    if (use_lm && !opt_is_set(find_opt("draft_tokens")) &&
        !(env_get("LM_ADAPT") && !strcmp(env_get("LM_ADAPT"), "0")) && safe_width >= 2) {
        lm_adapt = 1;
        adapt_kmin = 2;
        adapt_kmax = safe_width < 5 ? safe_width : 5;
        K = adapt_kmax < 4 ? adapt_kmax : 4;
    }
    SoloSpecRound ss_round=request_draft_begin(m,seq,safe_width);
    /* Request-local experiment. Never change a fixed depth or combine
       controllers. Copy blocks can exceed neural depth, so exclude them. */
    const char *df_env = use_df ? getenv("VKLLM_DFLASH_PILOT") : NULL;
    int df_requested = (use_df && s->auto_df_pilot) || (df_env && !strcmp(df_env, "1"));
    const char *df_inactive = !df_requested ? "off" : !adapt ? "adaptive-depth-required" :
        g_hook || cs || im->n || prompt->has_mm || thinking ? "requires-cli-text" :
        session_features(m).accelerated || session_features(m).draft_accelerated || s->temperature != 0 ? "requires-greedy-cpu" :
        session_features(m).copying || s->copy_index || s->spec_cost ? "competing-policy" :
        safe_width < 1 ? "no-safe-width" : NULL;
    int df_pilot = !df_inactive, df_saved = 0, df_up = 0, df_down = 0;
    int df_full = 0, df_partial = 0;
    /* If live eligibility changed, revert to the user's original controller. */
    if (s->auto_df_pilot && !df_pilot && !s->dflash_adapt) adapt = 0;
    if (df_pilot) {
        if (adapt_kmax > safe_width) adapt_kmax = safe_width;
        adapt_kmin = 1;
        K = adapt_kmax;
    }
    /* Indexed and loaded-producer trials never train concurrently. Native
       and DFlash may corroborate an indexed hit; a miss gets an actual
       one-row target forward, without launching a neural proposal. */
    int independent = !use_mtp && !use_df && !use_lm && !use_ss;
    int idx_cap=0, indexed=0, idx_failed=0;
    uint64_t idx_lookups=0, idx_hits=0;
    size_t idx_bytes=0;
    float *idx_logits=NULL, *copy_logits=NULL;
    const size_t idx_budget=(size_t)32*1024*1024;
    const char *idx_reason=!s->copy_index ? "off" : s->spec_cost ? "spec-cost-priority" :
        !s->copy_ahead ? "copy-ahead-off" : use_lm || use_ss ? "unsupported-drafter" : NULL;
    if (!idx_reason) {
        idx_cap=model_copy_index_limit(m,independent);
        if (independent) {
            size_t rows=idx_budget/sizeof(float)/(size_t)V;
            if (rows<2) idx_cap=0; else if ((size_t)idx_cap>=rows) idx_cap=(int)rows-1;
        }
        if (idx_cap<1) idx_reason="no-safe-copy-capacity";
        else if (!independent && idx_cap<2) idx_reason="no-corroborated-width";
    }
    const char *cost_inactive = !s->spec_cost && idx_reason ? idx_reason : producer == MP_NONE && idx_reason ? "no-loaded-producer" :
        safe_width < 1 ? "no-safe-verify-width" : s->temperature > 0 ? "sampled-policy" :
        (model_gpu_head(m) && s->gpu_sample) ? "device-draw-policy" : cs ? "tool-policy" :
        im->n || prompt->has_mm ? "multimodal" : (thinking && (s->loop_guard || think_cap > 0)) ? "guarded-thinking" :
        (s->draft_words_adapt && use_mtp && !opt_is_set(find_opt("draft_words"))) ? "vocabulary-pilot" :
        s->max_tokens < 4*COST_RUN+2 || model_ctx(m)-model_pos(m) < 4*COST_RUN+2 ? "short-request" : NULL;
    if (!cost_inactive && !idx_reason) {
        indexed=1; model_copy_index_begin(m,trusted_floor);
        if (independent) producer=MP_COPY;
        proposal=cost.producer=producer;
        cost.on=1; cost.band=-1; cost.reason="insufficient-evidence";
        /* First compare a modest copy cap to zero. Later the same charged
           ABBA windows can try every bounded cap, or pause on ordinary. */
        cost.pair=cost.limit=idx_cap; cost.incumbent=0; cost.min_depth=independent ? 1 : 2;
        cost.challenger=idx_cap<3 ? idx_cap : 3; /* plain wins ties and has no lookup cost */
        cost.previous=model_spec_meter_bind(&cost.meter);
        adapt=mtp_adapt=lm_adapt=0;
    } else if (!cost_inactive) {
        const char *hc_env = getenv("VKLLM_MTP_HC_CHAIN");
        int hc_chain = !hc_env || !*hc_env || strcmp(hc_env, "0") != 0;
        if (use_mtp && session_features(m).mtp_hc && !hc_chain && !s->copy_ahead) K = 1; /* native HC chaining disabled */
        if (use_df && K > model_dflash_block(m)-1) K = model_dflash_block(m)-1;
        if (K > safe_width) K = safe_width;
        if (K < 1) cost_inactive = "no-loaded-depth";
        else {
            cost.on = 1; cost.pair = cost.incumbent = K;
            cost.limit = (s->copy_ahead && (use_df || use_mtp)) ? safe_width : K;
            cost.reason = "insufficient-evidence"; cost.band = -1;
            const char *depth = use_df ? "dflash_block" : "draft_tokens";
            const char *ad = use_df ? "dflash_adapt" : "mtp_adapt";
            int depth_adapt = use_df ? s->dflash_adapt : use_mtp ? s->mtp_adapt : 0;
            cost.pin = !depth_adapt && (opt_is_set(find_opt(depth)) ||
                       ((use_mtp || use_df) && opt_is_set(find_opt(ad))));
            cost.previous = model_spec_meter_bind(&cost.meter);
            adapt = mtp_adapt = lm_adapt = 0; /* one depth controller, cap/fixed semantics retained */
        }
    }
    /* On explicit opt-in only, an impossible verified width is never launched. */
    if (s->spec_cost && safe_width < 1) use_mtp = use_df = use_lm = use_ss = 0;
    ThinkGuard tgd; tgd.n = 0;
    int td = thinking, td_copies = 0;   /* the thinking state mirrored across both output paths */
    const char *trace = !g_hook && !cs && !thinking && !im->n && !prompt->has_mm &&
        !use_df && !use_ss && !use_mtp && !use_lm && !indexed && !qv &&
        !s->fast_scores && s->temperature==0 ? getenv("VKLLM_GREEDY_TRACE") : NULL;
    int trace_scores = trace && !strcmp(trace,"scores");
    // Diagnostic CLI only. Compare the unforced winner on each supplied
    // reference prefix, then advance KV and the penalty set with that ID.
    const char *reference_ids=trace_scores ? getenv("VKLLM_GREEDY_PREFIX") : NULL;
    if (reference_ids && !*reference_ids) reference_ids=NULL;
    int trace_ids = trace_scores || (trace && !strcmp(trace,"ids"));
    const char *ac_env = env_get("AUTO_COPY");
    int copy_cap = safe_width < 7 ? safe_width : 7;
    if (s->copy_max > 0 && s->copy_max < copy_cap) copy_cap = s->copy_max;
    int copy_commit_ok = model_truncatable(m) ||
        (model_cfg(m, C_FAMILY) == FAMILY_INKLING2 && (model_session_caps(m) & SESSION_COMMIT) != 0);
    int use_copy = !(ac_env && !strcmp(ac_env, "0")) &&
        s->copy_ahead && independent && !indexed && !s->spec_cost && !qv && !trace_ids &&
        copy_cap >= 1 && copy_commit_ok;
    const char *hc_copy_env = env_get("HYBRID_COPY");
    int hybrid_copy = !(ac_env && !strcmp(ac_env, "0")) && !(hc_copy_env && !strcmp(hc_copy_env, "0")) &&
        use_lm && s->copy_ahead && !indexed && !cost.on && !s->spec_cost && !qv && !trace_ids &&
        copy_cap >= 2 && model_truncatable(m);
    if (use_copy || hybrid_copy) model_auto_copy_reset(m);
    int self_cap = safe_width < 3 ? safe_width : 3;
    const char *ss_env = getenv("VKLLM_SELF_SPEC");
    int self_force_temp = ss_env && !strcmp(ss_env, "2");
    int use_self = independent && !indexed && !s->spec_cost && !cost.on && !qv && !trace_ids && !trace_scores &&
        !cs && self_cap >= 1 && (self_force_temp || (s->temperature <= 0.0 && s->presence_penalty <= 0.0)) && model_self_spec_ok(m);
    int self_k = self_cap >= 2 ? 2 : 1;
    int self_cooldown = 0, self_partial_streak = 0, self_full_streak = 0;
    int round_from_copy = 0, round_from_self = 0;
    long hyb_copy_drafted = 0, hyb_copy_accepted = 0, hyb_lm_drafted = 0, hyb_lm_accepted = 0;
    long self_drafted = 0, self_accepted = 0;
    int queued[16], next_id=0, pending_ids=0;
    const char *chain_env = getenv("VKLLM_GPU_CHAIN");
    int chain_lim = session_features(m).chain_limit;
    if (chain_env && *chain_env) {
        int v = atoi(chain_env);
        if (v <= 0) chain_lim = 0;
        else if (v == 1) { if (chain_lim <= 0) chain_lim = 8; }
        else chain_lim = v;
    } else if (chain_lim <= 0 && model_gpu_layers(m) > 0) {
        chain_lim = 8;
    }
    if (chain_lim > 16) chain_lim = 16;
    const char *cs_env = env_get("GPU_CHAIN_SAMPLE");
    int chain_sample_ok = s->temperature <= 0 || !(cs_env && !strcmp(cs_env, "0"));
    int chain = chain_lim > 1 && !cs &&
        (!thinking || session_features(m).thinking_chain || model_truncatable(m) || session_chain_can_trim(m)) &&
        !im->n && !prompt->has_mm &&
        !use_df && !use_ss && !use_mtp && !use_lm && !use_self && !indexed && !qv && !cost.on &&
        !trace_scores && !pf && !sustain && chain_sample_ok &&
        s->gpu_sample && s->gpu_replay && !s->gpu_prefill_only ? chain_lim : 0;
    while (n_gen < s->max_tokens) {
        if (gen_stopped()) goto cancelled;
        if (trace_ids) {
            int ref=-1;
            if (reference_ids) {
                char *end=NULL;
                long value=strtol(reference_ids,&end,10);
                if (*reference_ids<'0' || *reference_ids>'9' || value<0 || value>=V ||
                    (*end && *end!=',') || (*end==',' && !end[1]) ||
                    is_stop((int)value) || value==SP.think || value==SP.think_end ||
                    !isfinite(logits[value])) {
                    fprintf(stderr,"Invalid fixed prefix at step %d\n",n_gen);
                    goto score_failed;
                }
                ref=(int)value;
                reference_ids=*end?end+1:NULL;
            }
            trace_greedy_row(n_gen,tok_id,ref,trace_scores ? logits : NULL,V,seen,(float)s->presence_penalty);
            if (ref>=0) tok_id=ref;
        }
        if (is_stop(tok_id)) { stop = tok_id; g_gt.end = CHAT_END_EOS; break; }
        cost_begin(&cost, m, thinking, s->max_tokens - n_gen, n_gen);
        if (indexed && idx_failed) { cost.depth=0; cost.viable=0; }
        if (cost.on && use_lm && model_pos(m) >= model_ctx(g_dlm)-4) {
            cost.mixed = 1; cost.depth = 0; cost.reason = "external-context-exhausted";
        }
        if (cost.on && ((thinking && (s->loop_guard || think_cap > 0)) || tok_id == SP.think || tok_id == SP.think_end)) {
            cost.mixed = 1; cost.depth = 0; /* stay ordinary across guarded transitions */
        }
        if ((s->loop_guard || think_cap > 0) && SP.think_end >= 0) {   /* loop guard or thinking budget: end thinking and force the answer */
            int tag = tok_id == SP.think || tok_id == SP.think_end;
            think_tag(&tgd, &td, tok_id);
            if (tag) think_tokens = 0;
            else if (td) {
                int force_end = 0;
                if (s->loop_guard) {
                    think_feed(&tgd, tok_id);
                    if (think_loop(tok, prompt, &tgd, &td_copies)) force_end = 1;
                }
                if (!force_end && think_cap > 0 && think_tokens >= think_cap) force_end = 2;
                if (force_end) {
                    if (force_end == 1)
                        fprintf(stderr, GRAY "[loop guard: the model repeated the same phrase %d times in a row while thinking; ending it]" RESET "\n", td_copies);
                    else if (!s->quiet)
                        fprintf(stderr, GRAY "[thinking budget: reached %d tokens; ending thinking]" RESET "\n", think_cap);
                    td = 0; tgd.n = 0; think_tokens = 0;
                    /* The guard replaces the current ID before it is
                       delivered. Undo that input and all later queued inputs.
                       The last predicted ID was never consumed. */
                    if (next_id<pending_ids) {
                        int trim = pending_ids - next_id;
                        if (session_chain_trim(m, trim) != 0 &&
                            !(model_truncatable(m) && model_truncate(m, model_pos(m) - trim) == 0))
                            goto forward_failed;
                    }
                    next_id=pending_ids=0;
                    tok_id = SP.think_end;   /* the model reads the think-end marker instead of the replaced word */
                    grammar_forced = 0;
                    nd = 0;                  /* the drafts pending for the replaced word no longer apply */
                    proposal = producer;
                    if (pf) pf->pending_producer_s = 0.0;
                    cost_finish(&cost, m, n_gen, 0, 0, 0);
                    if (cost.on) cost_clear_pair(&cost);
                    continue;
                }
                think_tokens++;
            }
        }
        if (s->draft_words_adapt && (tok_id == SP.think || tok_id == SP.think_end)) {
            words_mixed = 1; words_phase = tok_id == SP.think;
            words_guarded |= words_phase && (s->loop_guard || think_cap > 0);
        }
        double sink_start=0;
        if (sustain && sustain->measure) {
            sustain_token(sustain,tok_id,model_pos(m),thinking);
            sink_start=now_sec();
        }
        emit_token(tok, tok_id, &thinking, cs);
        if (sustain && sustain->measure) {
            sustain->previous_end=now_sec();
            sustain->previous_sink=sustain->previous_end-sink_start;
            if (sustain->previous_sink>0.050) {
                sustain->sink_slow=1;
                sustain_restore_spin(sustain);
            }
        }
        cs_feed(cs, tok, tok_id);
        mark_seen(m, seen, tok_id);
        n_gen++;
        if (gen_stopped()) {
            if (next_id < pending_ids) {
                int trim = pending_ids - next_id;
                (void)session_chain_trim(m, trim);
                next_id = pending_ids = 0;
            }
            goto cancelled;   /* includes stop strings found while routing */
        }
        if (grammar_forced) { ++cs->grammar.forced; grammar_forced = 0; }
        /* A chained group already consumed these inputs. Each output still
           passes the ordinary stop, cancellation and delivery checks. */
        if (next_id<pending_ids) { tok_id=queued[next_id++]; continue; }
        if (n_gen >= s->max_tokens) {
            forward_rc = qv ? model_quest_full_one(m,qv,tok_id,NULL) : model_forward(m, &tok_id, 1, NULL, 0);
            if (forward_rc) goto forward_failed;
            g_gt.end = CHAT_END_BUDGET;
            break;
        }
        int room = model_ctx(m) - model_pos(m) - 1;
        if (room < 1) {
            if (model_pos(m) >= model_ctx(m)) goto forward_failed;
            forward_rc = qv ? model_quest_full_one(m,qv,tok_id,NULL) : model_forward(m, &tok_id, 1, NULL, 0);
            if (forward_rc) goto forward_failed;
            g_gt.end = CHAT_END_CONTEXT;
            fprintf(stderr, "\n[context full]"); break;
        }
        /* The sampled token has passed stop, routing and output-budget checks.
           Only now may the *first* proposal (including external catch-up) start. */
        if (qv && room>1 && s->max_tokens-n_gen>1) {
            int guess=-1;
            forward_rc=model_quest_propose(m,qv,tok_id,&guess,request_stop,NULL);
            if (forward_rc==MODEL_PREFILL_CANCELLED || gen_stopped()) goto cancelled;
            if (forward_rc<0) goto forward_failed;
            if (forward_rc>0 && !is_stop(guess)) {
                float *exact=NULL;
                forward_rc=model_quest_verify(m,qv,tok_id,guess,&exact,request_stop,NULL);
                if (forward_rc==MODEL_PREFILL_CANCELLED || gen_stopped()) goto cancelled;
                if (forward_rc!=1 || !exact) goto forward_failed;
                profile_row_dist(pf,m,s,NULL,NULL,exact,0,seen,d);
                if (!d->n) goto score_failed;
                int next=profile_dist_sample(pf,d,-1);
                int keep=next==guess ? 2 : 1;
                if (keep==2) {
                    /* The eligible policy has no presence penalty or filter.
                       If the successor cannot be scored, preserve the plain
                       stream/error order: drop the pair and take singleton
                       decode, which emits the already exact next token first. */
                    profile_row_dist(pf,m,s,NULL,NULL,exact+(size_t)V,1,seen,d);
                    if (!d->n) keep=0;
                    else next=profile_dist_sample(pf,d,-1);
                }
                if (gen_stopped()) goto cancelled;
                if (!keep) {
                    forward_rc=model_quest_abandon(m,qv);
                    if (forward_rc) goto forward_failed;
                } else {
                    forward_rc=model_quest_commit(m,qv,keep);
                    if (forward_rc) goto forward_failed;
                    if (gen_stopped()) goto cancelled;
                    if (keep==2) {
                        emit_token(tok,guess,&thinking,NULL);
                        mark_seen(m,seen,guess);
                        ++n_gen;
                        if (gen_stopped()) goto cancelled;
                    }
                    tok_id=next;
                    continue;
                }
            }
        }
        if (cost.on) {   /* make the proposal inside its own measured iteration */
            nd = 0; proposal = producer;
            /* If there is no target row for a guess, do not launch a producer
               only to clip its output to zero and run a dummy spec forward. */
            if (room <= 1 || s->max_tokens - n_gen <= 1) cost.depth = 0;
        }
        if (cost.on ? cost.depth > 0 : (first_proposal || use_ss)) {
            first_proposal = 0;
            int k = cost.on ? cost.depth : K; /* keep the draft distribution and seeded verification sequence unchanged */
            if (df_pilot) k = df_usable_guesses(k, s->max_tokens - (n_gen - 1), room + 1, &df_saved);
            if (producer != MP_NONE) {
                uint64_t copy_before = cost.meter.copy_selected;
                ProfileProposal pp = profile_propose(pf);
                int ss_rc = 0, attempt = !use_ss || (vl && s->max_tokens > n_gen);
                int hit=0, idx_try=0;
                uint64_t no_forward_before=indexed && pf ? pf->copy_without_forward : 0;
                if (indexed) {
                    ++idx_lookups; cost.source=MP_COPY; cost.attempts=1;
                    hit=model_copy_index_probe(m,tok_id,k,use_df,drafts);
                    if (!idx_bytes && (idx_bytes=model_copy_index_bytes(m)) && pf)
                        pf->request_scratch+=idx_bytes;
                    if (hit>0) {
                        ++idx_hits;
                        if (independent && !vl) {
                            /* First actual hit only; never reserve SPEC_MAX rows for
                               a non-drafter on startup. idx_cap already obeys
                               the byte ceiling, V, batch and actual undo limits. */
                            size_t bytes=(size_t)(idx_cap+1)*(size_t)V*sizeof *vl;
                            idx_logits=(float*)malloc(bytes);
                            if (!idx_logits) hit=-1;
                            else {
                                vl=idx_logits;
                                if (pf) pf->request_scratch+=bytes;
                                if (s->memory_pressure) model_runtime_set(m,MODEL_RT_COPY_LOGITS,bytes);
                            }
                        }
                    }
                    if (hit<0) {
                        idx_failed=1; cost.viable=0; cost.depth=cost.incumbent=0; cost.reason="resource-or-lineage-fallback";
                    }
                    if (gen_stopped()) {
                        profile_proposed(pf,pp,MP_COPY,0,1); goto cancelled;
                    }
                    idx_try=independent ? hit>0 : hit>1;
                    if (k>K) k=K; /* manual neural depth is always a ceiling */
                    if (!independent && hit>1 && k>=hit) k=hit-1;
                }
                if (indexed && !idx_try) nd=0;
                else if (indexed && independent) { nd=hit; model_copy_index_selected(nd); }
                else if (use_df) {
                    if (df_pilot && !k) attempt = 0;
                    nd = k ? model_dflash_draft(m, tok_id, k, drafts) : 0;
                }
                else if (use_mtp) nd = model_mtp_draft(m, tok_id, k, drafts);
                else if (use_lm) {
                    if (hybrid_copy) {
                        int max_cd = room - 1 < s->max_tokens - n_gen - 1 ? room - 1 : s->max_tokens - n_gen - 1;
                        if (max_cd > copy_cap) max_cd = copy_cap;
                        int chit = (max_cd >= 2 && !is_stop(tok_id)) ? model_auto_copy_draft(m, tok_id, max_cd, drafts) : 0;
                        if (chit >= 2) { nd = chit; round_from_copy = 1; }
                        else { model_auto_copy_tick(m); round_from_copy = 0; nd = dlm_draft(m, tok_id, k, drafts); }
                    } else {
                        round_from_copy = 0;
                        nd = dlm_draft(m, tok_id, k, drafts);
                    }
                }
                else if (use_ss && vl && !is_stop(tok_id) && !gen_stopped()) {
                    ss_rc=ss_round_propose(&ss_round,tok_id,k,s->max_tokens-n_gen,&nd);
                    if (nd) memcpy(drafts,seq+1,(size_t)nd*sizeof *drafts);
                }
                if (session_failed(m) || (use_lm && session_failed(g_dlm))) goto forward_failed;
                enum ModelProfSource charged = round_from_copy ? MP_COPY : indexed && (!idx_try || independent ||
                    (pf && pf->copy_without_forward!=no_forward_before)) ? MP_COPY : producer;
                proposal = profile_proposed(pf, pp, charged, nd, attempt);
                if (cost.on) {
                    proposal = cost.meter.copy_selected != copy_before || (indexed && !idx_try) ? MP_COPY : producer;
                    cost.source = proposal; cost.attempts = attempt; cost.offered = nd;
                    if (nd > safe_width) { nd = safe_width; cost.mixed = 1; }
                }
                if (ss_rc) goto ss_failed;
            }
            if (gen_stopped()) goto cancelled;
        }
        if (use_copy || use_self) {
            nd = 0;
            round_from_copy = 0;
            round_from_self = 0;
            int max_d = room - 1 < s->max_tokens - n_gen - 1 ? room - 1 : s->max_tokens - n_gen - 1;
            if (use_copy) {
                int mc = max_d > copy_cap ? copy_cap : max_d;
                if (mc >= 1 && !is_stop(tok_id)) {
                    ProfileProposal pp = profile_propose(pf);
                    int hit = model_auto_copy_draft(m, tok_id, mc, drafts);
                    if (hit > 0 && !vl) {
                        int alloc_cap = copy_cap > self_cap ? copy_cap : self_cap;
                        size_t bytes = (size_t)(alloc_cap + 1) * (size_t)V * sizeof *vl;
                        copy_logits = (float *)malloc(bytes);
                        if (!copy_logits) { hit = 0; use_copy = 0; }
                        else {
                            vl = copy_logits;
                            if (pf) pf->request_scratch += bytes;
                        }
                    }
                    if (hit > 0) {
                        nd = hit;
                        round_from_copy = 1;
                        proposal = profile_proposed(pf, pp, MP_COPY, nd, 1);
                    }
                }
                if (!round_from_copy) model_auto_copy_tick(m);
            }
            if (use_self && !round_from_copy && max_d >= 1 && !is_stop(tok_id)) {
                if (self_cooldown > 0) {
                    self_cooldown--;
                } else {
                    int ms = self_k < max_d ? self_k : max_d;
                    if (ms > self_cap) ms = self_cap;
                    if (ms >= 1) {
                        if (!vl) {
                            int alloc_cap = copy_cap > self_cap ? copy_cap : self_cap;
                            size_t bytes = (size_t)(alloc_cap + 1) * (size_t)V * sizeof *vl;
                            copy_logits = (float *)malloc(bytes);
                            if (!copy_logits) { use_self = 0; }
                            else {
                                vl = copy_logits;
                                if (pf) pf->request_scratch += bytes;
                            }
                        }
                        if (use_self && vl) {
                            ProfileProposal pp = profile_propose(pf);
                            int hit = model_self_spec_draft(m, tok_id, ms, logits, drafts);
                            if (hit > 0) {
                                nd = hit;
                                round_from_self = 1;
                                proposal = profile_proposed(pf, pp, MP_COPY, nd, 1);
                            }
                        }
                    }
                }
            }
        }
        if (use_ss) {
            /* The target draws once for each consumed output row. A deterministic
               adapter guess only decides whether the next row can be reused. */
            int left = s->max_tokens - n_gen, avail = model_ctx(m) - model_pos(m);
            if (nd > avail-1) nd = avail-1;
            if (nd > left) nd = left;
            if (!nd) {   /* includes failed snapshot allocation and replaced loop-guard tokens */
                if (pf) pf->pending_producer_s = 0.0;
                if (model_forward(m, &tok_id, 1, logits, 0)) goto ss_failed;
                if (gen_stopped()) goto cancelled;
                profile_row_dist(pf, m, s, cs, NULL, logits, 0, seen, d);
                if (!d->n) goto score_failed;
                tok_id = profile_dist_sample(pf, d, -1);
                cost_finish(&cost, m, n_gen, 0, 1, !is_stop(tok_id));
            } else {
                ModelProfDraft *pr = profile_round(pf, proposal, nd);
                double tv = profile_start(pf);
                int verify_rc = ss_round_verify(&ss_round,tok_id,nd,vl);
                profile_end(pf, MP_VERIFY_CALL, tv);
                if (verify_rc) goto ss_failed;
                int a = 0, next = -1;
                while (n_gen < s->max_tokens && 1+a < avail && !gen_stopped()) {
                    profile_row_dist(pf, m, s, cs, NULL, vl + (size_t)a * V, a, seen, d);
                    if (!d->n) goto score_failed;
                    next = profile_dist_sample(pf, d, -1);
                    if (a == nd || is_stop(next) || next != drafts[a]) {
                        if (pr && a < nd && next != drafts[a] && !is_stop(next)) ++pr->policy_reject;
                        break;
                    }
                    if ((s->loop_guard || think_cap > 0) && SP.think_end >= 0) {
                        int tag = next == SP.think || next == SP.think_end;
                        think_tag(&tgd, &td, next);
                        if (tag) think_tokens = 0;
                        else if (td) {
                            int force_end = 0;
                            if (s->loop_guard) {
                                think_feed(&tgd, next);
                                if (think_loop(tok, prompt, &tgd, &td_copies)) force_end = 1;
                            }
                            if (!force_end && think_cap > 0 && think_tokens >= think_cap) force_end = 2;
                            if (force_end) {
                                if (force_end == 1)
                                    fprintf(stderr, GRAY "[loop guard: ending repeated thinking]" RESET "\n");
                                else if (!s->quiet)
                                    fprintf(stderr, GRAY "[thinking budget: reached %d tokens; ending thinking]" RESET "\n", think_cap);
                                td = 0; tgd.n = 0; think_tokens = 0; next = SP.think_end; break;
                            }
                            think_tokens++;
                        }
                    }
                    if (gen_stopped()) goto cancelled;
                    if (cost.on && (next == SP.think || next == SP.think_end)) cost.mixed = 1;
                    emit_token(tok, next, &thinking, cs);
                    cs_feed(cs, tok, next);
                    mark_seen(m, seen, next);
                    a++; n_gen++; next = -1;
                    if (pr) { ++pr->accepted; ++pr->outputs; }
                    if (cost.on && (drafts[a-1] == SP.think || drafts[a-1] == SP.think_end) &&
                        n_gen < s->max_tokens && 1+a < avail && !gen_stopped()) {
                        profile_row_dist(pf, m, s, cs, NULL, vl + (size_t)a*V, a, seen, d);
                        if (!d->n) goto score_failed;
                        next = profile_dist_sample(pf, d, -1); break;
                    }
                }
                /* Rewind before the correction/redraft, or before leaving on a stop.
                   Keep only the emitted prefix even when a callback just canceled. */
                if (gen_stopped()) goto cancelled;
                double tc = profile_start(pf);
                int commit_rc = ss_round_commit(&ss_round,a);
                profile_end(pf, MP_COMMIT, tc);
                if (commit_rc) goto ss_failed;
                profile_round_keep(pf, pr, nd + 1, a);
                if (pf) pf->phase = MP_DECODE;
                st->drafted += nd; st->accepted += a; st->steps++;
                cost_finish(&cost, m, n_gen, a, 1, next >= 0 && !is_stop(next) && cost.offered == nd);
                if (next < 0) {
                    g_gt.end = n_gen >= s->max_tokens ? CHAT_END_BUDGET : CHAT_END_CONTEXT;
                    break;
                }
                tok_id = next;
            }
            nd = 0;
            continue;
        }
        if ((!use_mtp && !use_df && !use_lm && !indexed && !((use_copy || use_self) && nd > 0)) || (cost.on && (!cost.depth || !nd))) {
            int pick = !trace_scores && pick_setup(m, s, cs);
#ifdef VKLLM_METAL
            if (!pick && !trace_scores && !qv && !use_mtp && !use_df && !use_lm && !indexed &&
                !use_ss && !s->fast_scores && s->gpu_sample && s->temperature<=0 &&
                !(cs && (cs->filter || cs->no_calls || cs->force_call || cs->in_call || cs->gbnf)))
                pick=model_apple_greedy(m,(float)s->presence_penalty);
#endif
            if (chain && pick && (!td || session_features(m).thinking_chain || model_truncatable(m) || session_chain_can_trim(m))) {
                int count=s->max_tokens-n_gen;
                if (count>chain) count=chain;
                if (count>room) count=room;
                if (td && think_cap > 0) {
                    int rem = think_cap - think_tokens;
                    if (rem < 2) count = 0;
                    else if (count > rem) count = rem;
                }
                if (count >= 2) {
                    if (s->temperature > 0) gpu_rand(m, s, count);
                    pending_ids=model_chain_greedy(m,tok_id,queued,count);
                    if (pending_ids<0) { forward_rc=-1; goto forward_failed; }
                    /* Output i was predicted by input i. Commit through that
                       input only. Later KV rows are masked by position and the
                       bounded chain preserves the live short-convolution/DeltaNet state. */
                    for (int i=0;i<pending_ids;++i) {
                        if (!is_stop(queued[i]) && queued[i]!=SP.think && queued[i]!=SP.think_end) continue;
                        int trim = pending_ids - i - 1;
                        if (trim > 0 && session_chain_trim(m, trim) != 0 &&
                            !(model_truncatable(m) && model_truncate(m, model_pos(m) - trim) == 0))
                            goto forward_failed;
                        pending_ids=i+1;
                        break;
                    }
                    if (pending_ids) {
                        if (s->temperature > 0) gpu_take(pending_ids);
                        tok_id=queued[0]; next_id=1; continue;
                    }
                }
            }
            if (pick) gpu_rand(m, s, 1);
            int ids[MODEL_GRAMMAR_HEAD_MAX], nids = 0, sparse = 0, reason = GH_MODEL;
            int attempt = !grammar_inactive && cs && cs->in_call && !thinking;
            if (attempt) {
                double ts = profile_start(pf);
                nids = grammar_ids(cs, tok, V, ids, &reason);
                profile_end(pf, MP_SAMPLE, ts);
                if (gen_stopped()) goto cancelled;
            }
            if (nids)
                forward_rc = model_forward_grammar(m, tok_id, logits, ids, nids, &sparse);
            else if (qv)
                forward_rc = model_quest_full_one(m,qv,tok_id,logits);
            else
                forward_rc = model_forward(m, &tok_id, 1, logits, pick ? FWD_PICK : 0);
            if (forward_rc) goto forward_failed;
            if (sparse) ++cs->grammar.avoided;
            else if (attempt) { ++cs->grammar.fallback; ++cs->grammar.reason[reason]; }
            if (gen_stopped()) goto cancelled;
            const int *dw = model_draws(m);
            if (dw) { tok_id = dw[0]; gpu_take(1); cost_finish(&cost, m, n_gen, 0, 1, !is_stop(tok_id)); continue; }
            if (sparse) {
                double ts = profile_start(pf);
                make_dist_ids(logits, V, ids, nids, s, seen, d);
                profile_end(pf, MP_SAMPLE, ts);
            } else profile_row_dist(pf, m, s, cs, model_picks(m), logits, 0, seen, d);
            if (!d->n) goto score_failed;
            tok_id = profile_dist_sample(pf, d, -1);
            grammar_forced = sparse && nids == 1;
            cost_finish(&cost, m, n_gen, 0, 1, !is_stop(tok_id));
            continue;
        }
        /* speculative step: check the guessed tokens all at once */
        int words_offered = nd;
        if (nd > room - 1) nd = room - 1 < 0 ? 0 : room - 1;
        if (nd > s->max_tokens - n_gen - 1) nd = s->max_tokens - n_gen - 1 < 0 ? 0 : s->max_tokens - n_gen - 1;
        seq[0] = tok_id;
        memcpy(seq + 1, drafts, sizeof(int) * nd);
        int pick = pick_setup(m, s, cs);
        if (pick) gpu_rand(m, s, nd + 1);
        int verified_width = nd + 1;
        ModelProfDraft *pr = profile_round(pf, nd ? proposal : producer, nd);
        double tv = profile_start(pf);
        if (cost.on && model_spec_prepare(m, tok_id)) goto forward_failed;
        forward_rc = model_forward(m, seq, nd + 1, vl, FWD_SPEC | FWD_ALL_LOGITS | (pick ? FWD_PICK : 0));
        profile_end(pf, MP_VERIFY_CALL, tv);
        if (forward_rc) goto forward_failed;
        if (gen_stopped()) goto cancelled;
        const Pick *pk = model_picks(m);
        const int *dw = model_draws(m);   /* drawn on the GPU with the same random numbers (see gpu_rand) */
        int sampled = s->temperature > 0;
        int a = 0, next = -1, t_end = 0;
        for (; a < nd; a++) {
            if (gen_stopped()) goto cancelled;
            int g = drafts[a], ok;
            if (dw && !in_filtered_call(cs)) {
                const int *w = dw + 4 * a;
                gpu_take(sampled);
                ok = w[1];
                if (!ok) { if (pr) ++pr->policy_reject; next = w[2]; gpu_take(sampled && w[3]); break; }
            } else {
                profile_row_dist(pf, m, s, cs, pk, vl + (size_t)a * V, a, seen, d);
                if (!d->n) goto score_failed;
                ok = d->greedy ? d->c[0].id == g : rng_float() < dist_prob(d, g);
                if (!ok) { if (pr) ++pr->policy_reject; next = d->greedy ? d->c[0].id : profile_dist_sample(pf, d, g); break; }
            }
            if (is_stop(g)) { next = g; break; }   /* the answer ends here */
            if (!t_end && (s->loop_guard || think_cap > 0) && SP.think_end >= 0) {
                int tag = g == SP.think || g == SP.think_end;
                think_tag(&tgd,&td,g);
                if (tag) think_tokens = 0;
                else if (td) {
                    if (s->loop_guard) {
                        think_feed(&tgd,g);
                        if (think_loop(tok,prompt,&tgd,&td_copies)) t_end = 1;
                    }
                    if (!t_end && think_cap > 0 && think_tokens >= think_cap) t_end = 2;
                    if (!t_end) think_tokens++;
                }
            }
            if ((cost.on && t_end) || t_end == 2) { next = SP.think_end; break; }
            if (gen_stopped()) goto cancelled;
            if (s->draft_words_adapt && (g == SP.think || g == SP.think_end)) {
                words_mixed = 1; words_phase = g == SP.think;
                words_guarded |= words_phase && (s->loop_guard || think_cap > 0);
            }
            if (cost.on && (g == SP.think || g == SP.think_end)) cost.mixed = 1;
            emit_token(tok,g,&thinking,cs);
            n_gen++;
            if (pr) { ++pr->accepted; ++pr->outputs; }
            if (gen_stopped()) goto cancelled; /* discard verified-but-unemitted state, no further sampling */
            mark_seen(m, seen, g);
            cs_feed(cs, tok, g);
            if (cost.on && (g == SP.think || g == SP.think_end)) { ++a; break; } /* next target row is the corrected boundary */
        }
        if (next < 0 && dw && !in_filtered_call(cs)) { next = dw[4 * a]; gpu_take(1); }
        if (next < 0) { profile_row_dist(pf, m, s, cs, pk, vl + (size_t)a * V, a, seen, d); if (!d->n) goto score_failed; next = profile_dist_sample(pf, d, -1); }
        st->drafted += nd; st->accepted += a; st->steps++;
        if (mtp_adapt && nd > 0) {   /* grow/shrink the MTP depth with the recent acceptance rate */
            double r = (double)a / nd;
            mtp_adapt_rate += 0.5 * (r - mtp_adapt_rate);
            if (r >= MTP_ADAPT_GOOD) { mtp_adapt_good++; mtp_adapt_bad = 0; }
            else if (r <= MTP_ADAPT_BAD) { mtp_adapt_good = 0; mtp_adapt_bad++; }
            else { mtp_adapt_good = mtp_adapt_bad = 0; }
            if (mtp_adapt_good >= MTP_ADAPT_STEPS && K < adapt_kmax) { K++; mtp_adapt_good = 0; }
            if (mtp_adapt_bad >= MTP_ADAPT_STEPS && K > adapt_kmin) { K--; mtp_adapt_bad = 0; }
        }
        if (adapt && nd > 0) {   /* grow/shrink the tried length with the recent acceptance rate */
            double r = (double)a / nd;
            adapt_rate += 0.5 * (r - adapt_rate);
            if (df_pilot) {
                /* Probe the value of the last guessed row. Three full hits
                   earn another row. Three consecutive misses of that row
                   shrink the block, even at 1/2 acceptance. Ignore tails. */
                if (nd == K && words_offered == K && !t_end && !is_stop(next)) {
                    if (a == K) {
                        ++df_full; adapt_bad = 0;
                        if (++adapt_good == DFLASH_ADAPT_STEPS) {
                            if (K < adapt_kmax) { ++K; ++df_up; }
                            adapt_good = 0;
                        }
                    } else {
                        ++df_partial; adapt_good = 0;
                        if (++adapt_bad == DFLASH_ADAPT_STEPS) {
                            if (K > adapt_kmin) { --K; ++df_down; }
                            adapt_bad = 0;
                        }
                    }
                } else adapt_good = adapt_bad = 0;
            } else {
                if (r >= DFLASH_ADAPT_GOOD) { adapt_good++; adapt_bad = 0; }
                else if (r <= DFLASH_ADAPT_BAD) { adapt_good = 0; adapt_bad++; }
                else { adapt_good = adapt_bad = 0; }
                if (adapt_good >= DFLASH_ADAPT_STEPS && K < adapt_kmax) { K++; adapt_good = 0; }
                if (adapt_bad >= DFLASH_ADAPT_STEPS && K > adapt_kmin) { K--; adapt_bad = 0; }
            }
        }
        if (t_end) {   /* keep the accepted prefix; close the thinking instead of continuing it */
            if (t_end == 1)
                fprintf(stderr, GRAY "[loop guard: the model repeated the same phrase %d times in a row while thinking; ending it]" RESET "\n", td_copies);
            else if (!s->quiet)
                fprintf(stderr, GRAY "[thinking budget: reached %d tokens; ending thinking]" RESET "\n", think_cap);
            td = 0; tgd.n = 0; think_tokens = 0;
            next = SP.think_end;
        }
        if (gen_stopped()) goto cancelled;
        int redraft = (is_stop(next) || s->max_tokens - n_gen <= 1) ? 0 : K;
        if (df_pilot && redraft) {
            int committed = model_pos(m) - (nd - a);
            redraft = df_usable_guesses(redraft, s->max_tokens - n_gen, model_ctx(m) - committed, &df_saved);
        }
        if (cost.on) {
            if (model_spec_commit_deferred(m, a)) goto forward_failed;
            if (use_lm && g_dhn > model_pos(m)) dlm_cut(model_pos(m));
            profile_round_keep(pf, pr, verified_width, a);
            if (pf) pf->phase = MP_DECODE;
            cost_finish(&cost, m, n_gen, a, 1, nd == cost.offered && !t_end && !is_stop(next));
            nd = 0; tok_id = next;
            continue;
        }
        if (use_lm) {   /* undo what the main model should not have read, then hybrid AutoCopy or draft model guesses again */
            if (round_from_copy) {
                hyb_copy_drafted += words_offered;
                hyb_copy_accepted += a;
                model_auto_copy_feedback(m, words_offered, a);
            } else if (words_offered > 0) {
                hyb_lm_drafted += words_offered;
                hyb_lm_accepted += a;
                if (lm_adapt) {
                    if (a == words_offered && words_offered == K && !t_end && !is_stop(next)) {
                        lm_adapt_bad = 0;
                        if (++lm_adapt_good >= 2 && K < adapt_kmax) { K++; lm_adapt_good = 0; }
                    } else if ((double)a / words_offered <= 0.34) {
                        lm_adapt_good = 0;
                        if (++lm_adapt_bad >= 2 && K > adapt_kmin) { K--; lm_adapt_bad = 0; }
                    } else {
                        lm_adapt_good = lm_adapt_bad = 0;
                    }
                }
            }
            round_from_copy = 0;
            redraft = (is_stop(next) || s->max_tokens - n_gen <= 1) ? 0 : K;
            if (model_accept_checked(m, 0, a, next, 0, drafts, &nd)) goto forward_failed;
            profile_round_keep(pf, pr, verified_width, a);
            ProfileProposal pp = profile_propose(pf);
            if (g_dhn > model_pos(m)) dlm_cut(model_pos(m));
            int attempt = redraft && !gen_stopped();
            enum ModelProfSource next_src = producer;
            nd = 0;
            if (attempt) {
                if (hybrid_copy) {
                    int rem_room = model_ctx(m) - model_pos(m) - 2;
                    int rem_bud = s->max_tokens - n_gen - 2;
                    int max_cd = rem_room < rem_bud ? rem_room : rem_bud;
                    if (max_cd > copy_cap) max_cd = copy_cap;
                    int chit = max_cd >= 2 ? model_auto_copy_draft(m, next, max_cd, drafts) : 0;
                    if (chit >= 2) { nd = chit; round_from_copy = 1; next_src = MP_COPY; }
                    else { model_auto_copy_tick(m); nd = dlm_draft(m, next, redraft, drafts); }
                } else {
                    nd = dlm_draft(m, next, redraft, drafts);
                }
            }
            if (session_failed(g_dlm)) goto forward_failed;
            proposal = profile_proposed(pf, pp, next_src, nd, attempt);
        } else {
            ProfileProposal pp = profile_propose(pf);
            double commit_before = pf ? pf->time[MP_VERIFY][MP_COMMIT].seconds : 0.0;
            if (s->draft_words_adapt && use_mtp) {
                /* model_pos is the tentative tail; derive the committed tail by
                   subtracting discarded rows (0 <= a <= nd <= SPEC_MAX). */
                int left = s->max_tokens - n_gen, avail = model_ctx(m) - (model_pos(m) - (nd-a));
                int complete = !words_mixed && !t_end && !is_stop(next) && nd > 0 && nd == words_offered;
                model_draft_words_round(m, complete, words_guarded ? -1 : words_phase, left < avail ? left : avail);
                words_mixed = 0;
            }
            int no_redraft = use_copy || use_self;
            int accept_rc = model_accept_checked(m, use_df, a, next, no_redraft ? 0 : redraft, drafts, &nd);
            if (pf) pp.start += pf->time[MP_VERIFY][MP_COMMIT].seconds - commit_before;
            proposal = profile_proposed(pf, pp, producer, nd, redraft > 0 && !no_redraft);
            if (accept_rc) goto forward_failed;
            if (round_from_copy) {
                model_auto_copy_feedback(m, words_offered, a);
                hyb_copy_drafted += words_offered; hyb_copy_accepted += a;
            } else if (round_from_self) {
                self_drafted += words_offered; self_accepted += a;
                if (a >= words_offered && words_offered > 0) {
                    self_partial_streak = 0;
                    if (++self_full_streak >= 3 && self_k < self_cap) { self_k++; self_full_streak = 0; }
                } else if (a > 0) {
                    self_full_streak = 0;
                    if (self_k > 1 && ++self_partial_streak >= 2) { self_k--; self_partial_streak = 0; }
                } else {
                    self_full_streak = 0;
                    self_partial_streak = 0;
                    if (self_k > 1) self_k = 1;
                    else self_cooldown = (self_drafted >= 8 && self_accepted * 100 < self_drafted * 55) ? 16 : 8;
                }
            }
            profile_round_keep(pf, pr, verified_width, a);
        }
        tok_id = next;
    }
    if (gen_stopped()) goto cancelled;
    if (g_gt.end == CHAT_END_UNSET) g_gt.end = n_gen >= s->max_tokens ? CHAT_END_BUDGET : CHAT_END_CONTEXT;
    goto gen_cleanup;
cancelled:
    stop = GEN_CANCELLED;
    if (!g_hook) fprintf(stderr, "\n[stopped; interrupted state discarded]");
    goto gen_cleanup;
forward_failed:
    stop = forward_rc == MODEL_KV_IO_ERROR ? GEN_KV_IO_ERROR : GEN_FORWARD_ERROR;
    goto gen_cleanup;
score_failed:
    fprintf(stderr, "\n[no finite admissible target scores; discarding generation]\n");
    stop = GEN_SCORE_ERROR;
    goto gen_cleanup;
ss_failed:
    fprintf(stderr, "\n[solospec: generation aborted; target state cannot be reused]\n");
    stop = GEN_SS_ERROR;
gen_cleanup:
    if (request_draft_finish(&ss_round) && stop>=0) stop=GEN_SS_ERROR;
    if (cost.on) {
        /* Cancellation/failed validation: retain elapsed attempts with NO
           committed-token sample. A final unscored budget/context row is
           complete history but not comparable evidence. */
        int terminal = stop >= 0 && (g_gt.end == CHAT_END_BUDGET || g_gt.end == CHAT_END_CONTEXT);
        cost_finish(&cost, m, n_gen, 0, terminal, 0);
        model_spec_meter_bind(cost.previous);
    }
    if (cs && cs->in_call) {
        int before = cs->ncalls;
        if (stop > 0) cs_end(cs); else cs->in_call = 0;   /* legacy EOS-delimited calls still parse */
        g_gt.partial_tool = cs->ncalls == before;
    }
    if (!g_hook) utf_boundary(&cli_delivery.utf, cli_delivery.mode);  /* before sending terminal ANSI or newline */
    if (!g_hook && (thinking || (cs && cs->ncalls))) out_write(RESET, strlen(RESET));
    if (!g_hook) out_write("\n", 1);
    QuestVerifyStats qvs={0};
    int qv_ran=qv!=NULL;
    model_quest_end(qv,&qvs);
    double t2 = now_sec();
    if (s->quest_pages && !g_hook && (pf || !s->quiet)) {
        if (!qv_ran) fprintf(stderr,"QUEST_VERIFY state=%s\n",qv_reason);
        else fprintf(stderr,"QUEST_VERIFY state=%s pages=%d sink=4 recent=%d width=2 private_bytes=%zu"
                     " attempts=%" PRIu64 " proposed=%" PRIu64 " verified=%" PRIu64
                     " accepted=%" PRIu64 " rejected=%" PRIu64 " dropped_private_rows=%" PRIu64
                     " skipped=%" PRIu64 " failed_verify=%" PRIu64 " abandoned_pairs=%" PRIu64
                     " selected_layer_rows=%" PRIu64 " dense_layer_rows=%" PRIu64 " envelope_layer_pages=%" PRIu64
                     " copy_bytes=%" PRIu64 " prepare_s=%.6f propose_s=%.6f selection_in_propose_s=%.6f"
                     " verify_s=%.6f commit_s=%.6f full_singleton_s=%.6f release_s=%.6f decode_s=%.6f\n",
                     stop<0?"aborted":"eligible",s->quest_pages,s->quest_recent,qvs.private_bytes,
                     qvs.attempts,qvs.proposed,qvs.verified,qvs.accepted,qvs.rejected,qvs.dropped,
                     qvs.skipped,qvs.failed_verify,qvs.abandoned,
                     qvs.selected_rows,qvs.dense_rows,qvs.envelope_pages,qvs.copy_bytes,
                     qvs.prepare_s,qvs.propose_s,qvs.selection_s,qvs.verify_s,qvs.commit_s,qvs.fallback_s,qvs.release_s,t2-t1);
    }
    if (df_requested && (pf || (!s->quiet && !g_hook)))
        fprintf(stderr, "DFLASH_PILOT state=%s full=%d partial=%d grow=%d shrink=%d tail_rows_avoided=%d final_guesses=%d aborted=%d\n",
                df_inactive ? df_inactive : "active", df_full, df_partial, df_up, df_down, df_saved, K, stop < 0);
    if (s->spec_cost && (pf || (!s->quiet && !g_hook))) cost_report(&cost,cost_inactive,"SPEC_COST");
    if (s->copy_index && (pf || (!s->quiet && !g_hook))) {
        if (indexed) {
            cost_report(&cost,NULL,"COPY_INDEX_COST");
            fprintf(stderr,"COPY_INDEX lookups=%" PRIu64 " hits=%" PRIu64 " table_bytes=%zu verify_extra_bytes=%zu cap=%d fallback=%d\n",
                    idx_lookups,idx_hits,idx_bytes,
                    idx_logits ? (size_t)(idx_cap+1)*(size_t)V*sizeof *idx_logits : 0,idx_cap,idx_failed);
        } else fprintf(stderr,"COPY_INDEX state=%s\n",idx_reason ? idx_reason : cost_inactive);
    }
    model_copy_index_end(m); free(idx_logits);
    model_auto_copy_reset(m); free(copy_logits);
    if (s->memory_pressure) model_runtime_set(m,MODEL_RT_COPY_LOGITS,0);
    g_gt.prefill_s = t1 - t0; g_gt.decode_s = t2 - t1; g_gt.n_gen = n_gen;
    if (st) {
        int kind = SPEC_KIND_NONE;
        if (use_lm && hyb_copy_drafted > 0 && hyb_lm_drafted > 0) kind = SPEC_KIND_HYBRID;
        else if (use_self && self_drafted > 0 && hyb_copy_drafted > 0) kind = SPEC_KIND_HYBRID;
        else if (use_self && self_drafted > 0) kind = SPEC_KIND_SELFSPEC;
        else if (use_copy || (use_lm && hyb_copy_drafted > 0)) kind = SPEC_KIND_COPY;
        else if (use_ss) kind = SPEC_KIND_SOLOSPEC;
        else if (use_lm) kind = SPEC_KIND_DRAFT_MODEL;
        else if (use_df) kind = SPEC_KIND_DFLASH;
        else if (use_mtp) kind = SPEC_KIND_MTP;
        st->kind = kind;
        if (st->drafted == 0 && (hyb_lm_drafted > 0 || hyb_copy_drafted > 0 || self_drafted > 0)) {
            st->drafted = hyb_lm_drafted + hyb_copy_drafted + self_drafted;
            st->accepted = hyb_lm_accepted + hyb_copy_accepted + self_accepted;
        }
    }
    if (!s->quiet && !g_hook && stop != GEN_KV_IO_ERROR) {
        char extra[160] = "";
        if (use_lm && hyb_copy_drafted > 0) {
            if (hyb_lm_drafted > 0)
                snprintf(extra, sizeof extra, " | draft model: %.0f%% (%ld/%ld) + copy: %.0f%% (%ld/%ld)",
                         100.0 * hyb_lm_accepted / hyb_lm_drafted, hyb_lm_accepted, hyb_lm_drafted,
                         100.0 * hyb_copy_accepted / hyb_copy_drafted, hyb_copy_accepted, hyb_copy_drafted);
            else
                snprintf(extra, sizeof extra, " | copy draft: %ld/%ld accepted (%.0f%%)",
                         hyb_copy_accepted, hyb_copy_drafted, 100.0 * hyb_copy_accepted / hyb_copy_drafted);
        } else if (use_self && self_drafted > 0 && hyb_copy_drafted > 0) {
            snprintf(extra, sizeof extra, " | self draft: %.0f%% (%ld/%ld) + copy: %.0f%% (%ld/%ld)",
                     100.0 * self_accepted / self_drafted, self_accepted, self_drafted,
                     100.0 * hyb_copy_accepted / hyb_copy_drafted, hyb_copy_accepted, hyb_copy_drafted);
        } else if (use_self && self_drafted > 0) {
            snprintf(extra, sizeof extra, " | self draft: %ld/%ld accepted (%.0f%%)",
                     self_accepted, self_drafted, 100.0 * self_accepted / self_drafted);
        } else if ((use_mtp || use_df || use_lm || use_ss) && st->drafted)
            snprintf(extra, sizeof extra, " | %s: %.0f%% of guesses right", use_lm ? "draft model" : use_ss ? "solospec" : "draft layer", 100.0 * st->accepted / st->drafted);
        else if (use_copy && st->drafted)
            snprintf(extra, sizeof extra, " | copy draft: %ld/%ld accepted (%.0f%%)", st->accepted, st->drafted, 100.0 * st->accepted / st->drafted);
        if (mtp_adapt) snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " | adaptive mtp: %d", K);
        if (lm_adapt && hyb_lm_drafted > 0) snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " | adaptive draft: %d", K);
        if (adapt) snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " | adaptive block: %d (last steps: %.0f%% right)", K + 1, 100.0 * adapt_rate);
        uint64_t eh1 = 0, eu1 = 0;
        model_expert_stats(m, &eh1, &eu1, NULL, NULL, NULL);
        if (eu1 > eu0) snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " | experts: %.1f%% hit", 100.0 * (double)(eh1 - eh0) / (double)(eu1 - eu0));
        uint64_t vs = 0, vrh = 0, vnh = 0;
        model_vkv_stats(m, &vs, &vrh, &vnh, NULL, NULL);
        if (vs > 0) snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " | vkv: %" PRIu64 " spill (%" PRIu64 " ram / %" PRIu64 " nvme)", vs, vrh, vnh);
        fprintf(stderr, GRAY "[prompt: %d tokens, %.1f tok/s | answer: %d tokens, %.1f tok/s%s | context %d/%d]" RESET "\n",
                prompt->n, prompt->n / (t1 - t0 + 1e-9), n_gen, n_gen / (t2 - t1 + 1e-9), extra, model_pos(m), model_ctx(m));
    }
    if (!s->quiet && !g_hook) {
        char visible[32] = "n/a", internal[32] = "n/a";
        if (g_gt.first_internal >= 0) snprintf(internal,sizeof internal,"%.3f",g_gt.first_internal-g_gt.start);
        if (g_gt.first_answer >= 0) snprintf(visible, sizeof visible, "%.3f", g_gt.first_answer-g_gt.start);
        fprintf(stderr, "[seconds: fresh prefill %.3f | first sampled %s | first answer %s | decode %.3f | total %.3f]\n",
                g_gt.prefill_s, internal, visible, g_gt.decode_s, t2-g_gt.start);
    }
    if (pf) { pf->routed_tokens = (uint64_t)n_gen; pf->decode_s = t2 - t1; }
    prompt->n = 0;
    for (int i = 0; i < im->n; i++) free(im->s[i].emb);
    im->n = 0;
    return stop;
}

/* Install target policy after all CLI/HTTP overrides and before the first scored row.
   Keep draft-only pruning independent. Scoring full native rows is exact relative to
   this backend's logits; Q2 candidate selection is explicitly approximate even for
   greedy/small-k (presence penalties apply after that approximation). A tool filter
   can change *within* a verification batch, so require full rows for the whole turn. */
static int generate_core(Model *m, const Settings *s, Toks *prompt, Images *im, float *logits,
                         int thinking, SpecStats *st, CallState *cs, ModelProfile *pf) {
    int V = model_vocab(m);
    if (st) memset(st, 0, sizeof *st);
    g_gt.prefill_s = g_gt.decode_s = 0; g_gt.n_gen = g_gt.partial_tool = 0;
    g_gt.end = CHAT_END_UNSET; g_gt.first_answer = g_gt.first_internal = -1.0;
    if (cs) {
        int family = model_cfg(m, C_FAMILY);
        memset(&cs->grammar, 0, sizeof cs->grammar);
        cs->grammar.report = !g_print_ids &&
            (s->profile || (s->grammar_head && !s->quiet)) &&
            (s->grammar_head || (cs->filter && (family == FAMILY_QWEN35 || family == FAMILY_QWEN4 ||
                                                (family == FAMILY_LLAMA && (g_chat_flags & CHAT_TOOLS_QWEN)))));
        cs->grammar.first_valid = -1.0;
    }
    if (!g_hook) {
        free(cli_delivery.text);
        memset(&cli_delivery, 0, sizeof cli_delivery);
        cli_delivery.capture = g_observe_json || cs != NULL;
        cli_delivery.thinking = thinking;
        cli_delivery.sustained = s->sustained_policy;
        cli_delivery.sustained_first_visible = -1;
        g_skip_thought = g_gray_pending = 0;
        memset(&cli_latency, 0, sizeof cli_latency);
        cli_latency_answer = cli_latency_tool = -1;
        if (s->latency_history && !g_print_ids) {
            int nt = cs && cs->tools ? tools_count(cs->tools) : 0;
            int power = history_power();
            uint64_t key = im->n || prompt->has_mm ? 0 :
                latency_request_scope(m, s, latency_runtime.raw ? LH_RAW : LH_SHELL,
                                      0, 1, thinking, nt, cs ? ((cs->filter ? 1 : 0) + (cs->no_calls ? 2 : 0)) : 0,
                                      0, g_observe_json, s->effort, s->seed, 0, 1, power);
            int cached = model_pos(m);
            if (key && prompt->n > 0 && cached >= 0 && prompt->n <= INT_MAX - cached) {
                AutoLatencyBook *b = auto_latency_begin(&cli_latency);
                cli_latency.power = power;
                latency_prior_shape(&cli_latency, b, key, prompt->n, cached,
                                    cached ? LH_RESIDENT : LH_FRESH, nt);
                auto_latency_release(b);
                cli_latency_start = now_sec();
            } else cli_latency.lookup = OBS_UNKNOWN_SCOPE;
        }
    }
    if (V <= 0 || !logits || prompt->n <= 0) {
        fprintf(stderr, "cannot score an empty prompt or vocabulary\n");
        return GEN_SCORE_ERROR;
    }
    if (!isfinite(s->temperature) || !isfinite(s->top_p) ||
        !isfinite(s->presence_penalty) || fabs(s->presence_penalty) > FLT_MAX) {
        fprintf(stderr, "sampling settings outside numeric range\n");
        return GEN_SCORE_ERROR;
    }
    int k = s->temperature <= 0 ? 1 : s->top_k > 0 && s->top_k < V ? s->top_k : V;
    int spec = model_dflash_available(m) || g_dlm || model_ss_ok(m) || (s->mtp && model_mtp_available(m));
    if ((size_t)k > SIZE_MAX / sizeof(Cand) ||
        (spec && (size_t)V > SIZE_MAX / sizeof(float) / (SPEC_MAX + 1))) {
        fprintf(stderr, "request scoring scratch exceeds addressable memory\n");
        return GEN_SCORE_ERROR;
    }
    Dist d = { NULL, k, 0, 0 };
    const double alloc_start = pf ? now_sec() : 0;
    ScoreScratch scratch=request_scores((size_t)k*sizeof *d.c,V,spec);
    d.c=scratch.candidates;
    uint8_t *seen=scratch.seen;
    float *vl=scratch.verification;
    const double alloc_s = pf ? now_sec() - alloc_start : 0;
    int allocated = !!d.c + !!seen + !!vl;
    int rc = GEN_SCORE_ERROR;
    if (s->memory_pressure) {
        if (!g_hook) model_runtime_begin(m);
        uint64_t tracked=d.c ? (uint64_t)k*sizeof *d.c : 0;
        tracked=pressure_add(tracked,seen ? (uint64_t)V : 0);
        tracked=pressure_add(tracked,vl ? (uint64_t)V*(SPEC_MAX+1)*sizeof *vl : 0);
        model_runtime_set(m,MODEL_RT_SCORING,tracked);
    }
    if (d.c && seen && (!spec || vl)) {
        int approx = s->fast_scores && !(cs && (cs->filter || cs->no_calls || cs->force_call || cs->gbnf)) && s->presence_penalty >= 0.0 &&
                     (s->temperature <= 0 || (s->top_k >= 1 && s->top_k <= 40 && s->top_k < V));
        int prev = model_target_shortlist(m, approx);
        if (!g_hook) cli_begin();
        g_gt.start = g_hook ? now_sec() : g_cli_start;
        if (pf) pf->request_scratch = (uint64_t)k * sizeof *d.c + (uint64_t)V +
                                      (spec ? (uint64_t)V * (SPEC_MAX + 1) * sizeof *vl : 0);
        SustainTurn cli_sustain;
        SustainTurn *pilot=NULL;
        if (s->sustained_policy) {
            if (g_hook) pilot=srv_sustained;
            else { memset(&cli_sustain,0,sizeof cli_sustain); pilot=&cli_sustain; }
            if (pilot) sustain_inputs(pilot,m,s,prompt,im,thinking,cs,spec);
        }
        const char *moe_diag = !g_hook ? getenv("VKLLM_MOE_TRACE") : NULL;
        if (moe_diag && *moe_diag && (spec || cs || thinking || im->n || prompt->has_mm ||
            s->fast_scores || s->temperature!=0 || s->copy_index || s->quest_pages || model_pos(m) ||
            moe_trace_begin(m,moe_diag,getenv("VKLLM_MOE_REFERENCE")))) {
            fputs("MoE trace requires a fresh plain greedy MoE request and private reference file\n",stderr);
            rc = GEN_FORWARD_ERROR;
        } else {
            rc = generate_scoped(m, s, prompt, im, logits, thinking, st, cs, &d, seen, vl, pf,pilot);
            if (session_finish_trace(m)) rc = GEN_FORWARD_ERROR;
        }
        if (pilot) sustain_restore_spin(pilot); /* drained on all exits */
        model_draft_words_end(m); /* every exit, before reset, cache or next request */
        if (rc >= 0 && gen_stopped()) rc = GEN_CANCELLED;
        model_target_shortlist(m, prev);
        if (rc < 0) discard_turn(m);  /* errors can leave verified suffixes in either model */
        if (!g_hook) {
            cli_end();
            if (pilot) sustain_finish(pilot,m,rc>=0 && cli_delivery.d.visible &&
                    !cli_delivery.utf.interrupted && !cli_delivery.d.reasoning &&
                    (g_gt.end==CHAT_END_EOS || g_gt.end==CHAT_END_BUDGET),
                    g_gt.n_gen,cli_delivery.sustained_first_visible<0?-1:
                               cli_delivery.sustained_first_visible-g_gt.start,g_gt.prefill_s,0);
        }
    } else fprintf(stderr, "unable to allocate request scoring scratch\n");
    if (!g_hook) {
        model_gpu_evidence(m,g_dlm,rc<0?"request-failed":"request-complete");
        sys_memory_report("text","turn-end");
    }
    const double free_start = pf ? now_sec() : 0;
    request_scores_release(&scratch);
    if (pf) {
        double free_s = now_sec() - free_start;
        fprintf(stderr, "PROFILE scoring_allocator backend=%s attempts=%d allocated=%d alloc_us=%.3f free_us=%.3f\n",
                request_allocator(), 2 + !!spec, allocated, alloc_s * 1e6, free_s * 1e6);
    }
    if (s->memory_pressure) {
        model_runtime_set(m,MODEL_RT_SCORING,0);
        if (!g_hook) {
            pressure_report(m,rc<0?"request-failed":"request-complete",0,0);
            model_runtime_end(m);
        }
    }
    return rc;
}

static int generate(Model *m, const Settings *s, Toks *prompt, Images *im, float *logits,
                    int thinking, SpecStats *st, CallState *cs) {
    if (!s->profile) return generate_core(m, s, prompt, im, logits, thinking, st, cs, NULL);
    if (g_hook) return generate_core(m, s, prompt, im, logits, thinking, st, cs, model_profile_current());
    ModelProfile p;
    profile_init(&p, m, prompt->n, "cli_generation");
    model_profile_capacity(&p, g_dlm);
    ModelProfile *prev = model_profile_bind(&p);
    double start = now_sec();
    int rc = generate_core(m, s, prompt, im, logits, thinking, st, cs, &p);
    p.status = rc < 0 ? rc : 0;
    p.cancelled = rc == GEN_CANCELLED;
    p.total_s = now_sec() - start;
    if (g_gt.first_internal >= 0) p.first_sample_s = g_gt.first_internal - start;
    if (g_gt.first_answer >= 0) p.first_visible_s = g_gt.first_answer - start;
    model_profile_print();
    model_profile_bind(prev);
    return rc;
}

/* ================================================================ test helpers */
static int read_file(const char *path, char **out, size_t *len) {
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    *out = (char *)malloc(n + 1);
    *len = fread(*out, 1, n, f); (*out)[*len] = 0;
    fclose(f);
    return 0;
}
static int read_ids(const char *path, Toks *t) {
    char *txt; size_t len;
    if (read_file(path, &txt, &len)) return -1;
    for (char *p = txt; *p;) { char *e; long v = strtol(p, &e, 10); if (e == p) { p++; continue; } tk_push(t, (int)v); p = e; }
    free(txt);
    return 0;
}

/* Bounded teacher-forced score export for Liquid. Every row uses the
   caller's IDs, even after an argmax disagreement. Keep all-logit batches
   within the Vulkan head's capacity and use the ordinary forward path. */
static int liquid_scores(Model *m,const Toks *ids,int batch,const char *output,const char *reference) {
    int v=model_vocab(m), rc=1, first=-1, changes=0, worst_row=-1, worst_id=-1;
    double max_abs=0, squared=0, sum_abs=0;
    FILE *ref=NULL, *out=NULL;
    float *scores=NULL, *expected=NULL;
    if (ids->n<1 || ids->n>model_ctx(m) || batch<1 || batch>SPEC_MAX || v<1 ||
        (size_t)v>SIZE_MAX/sizeof(float)/(size_t)batch) goto done;
    for (int i=0;i<ids->n;++i) if ((unsigned)ids->v[i]>=(unsigned)v) goto done;
    size_t bytes=(size_t)v*sizeof(float);
    scores=malloc(bytes*batch);
    if (!scores) goto done;
    if (reference && *reference) {
        if (!strcmp(reference,output)) goto done;
        ref=fopen_utf8(reference,"rb");
        expected=malloc(bytes);
        if (!ref || !expected) goto done;
    }
    /* Exclusive create protects reference files even through an alias. */
    out=fopen_utf8(output,"wbx");
    if (!out) { fprintf(stderr,"cannot create new score file %s\n",output); goto done; }
    for (int pos=0;pos<ids->n;) {
        int n=ids->n-pos<batch?ids->n-pos:batch;
        if (model_forward(m,ids->v+pos,n,scores,FWD_ALL_LOGITS)) goto done;
        if (model_gpu_head(m) && session_head_served(m)!=1) {
            fputs("requested Vulkan score head did not serve the batch\n",stderr);
            goto done;
        }
        for (int j=0;j<n;++j) {
            float *x=scores+(size_t)j*v;
            if (ref && fread(expected,1,bytes,ref)!=bytes) goto done;
            int a=0,b=0;
            for (int k=0;k<v;++k) {
                if (!isfinite(x[k])) goto done;
                if (!ref) continue;
                if (!isfinite(expected[k])) goto done;
                double diff=fabs((double)x[k]-expected[k]);
                if (diff>max_abs) { max_abs=diff; worst_row=pos+j; worst_id=k; }
                sum_abs+=diff; squared+=diff*diff;
                if (x[k]>x[a]) a=k;
                if (expected[k]>expected[b]) b=k;
            }
            if (a!=b) {
                if (first<0) {
                    first=pos+j;
                    fprintf(stderr,"LIQUID_FIRST row=%d reference_id=%d actual_id=%d reference_margin=%.9g actual_margin=%.9g\n",
                            first,b,a,(double)expected[b]-expected[a],(double)x[a]-x[b]);
                }
                ++changes;
            }
            if (fwrite(x,1,bytes,out)!=bytes) goto done;
        }
        pos+=n;
    }
    if (ref && (fgetc(ref)!=EOF || ferror(ref))) goto done;
    if (fflush(out)) goto done;
    double count=(double)ids->n*v;
    fprintf(stderr,"LIQUID_SCORES rows=%d vocab=%d batch=%d gpu_layers=%d gpu_head=%d compared=%d",
            ids->n,v,batch,model_gpu_layers(m),!!model_gpu_head(m),!!ref);
    if (ref) fprintf(stderr," top1_changes=%d first=%d mae=%.9g rmse=%.9g max_abs=%.9g worst_row=%d worst_id=%d",
                     changes,first,sum_abs/count,sqrt(squared/count),max_abs,worst_row,worst_id);
    fputc('\n',stderr);
    rc=0;
done:
    if (out && fclose(out)) rc=1;
    if (ref) fclose(ref);
    free(scores); free(expected);
    if (rc) fputs("Liquid score export failed. Check input IDs, batch, reference size, finite scores and output path. Discard any partial export.\n",stderr);
    return rc;
}

/* File position as 64 bits: on Windows ftell returns a 32-bit long and overflows past 2 GB. */
static long long tell64(FILE *f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (long long)ftell(f);   /* long is 64-bit on Linux/macOS */
#endif
}

/* ================================================================ RAM speed test */
/* Writing speed is limited by how fast weights can be read from RAM, so this is the ceiling. */
typedef struct { const uint64_t *buf; size_t n_per; uint64_t sum[256]; } BenchCtx;
static void bench_task(void *vc, int task, int thread) {
    BenchCtx *c = (BenchCtx *)vc;
    const uint64_t *p = c->buf + (size_t)task * c->n_per;
    c->sum[thread & 255] += auto_stream_sum(p,c->n_per);
}
static void bench_sink_tok(void *u, int id) { (void)u; (void)id; }
static int bench_sink_stop(void *u) { (void)u; return ctrlc_pressed(); }

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bench_stats(const double *vals, int n, double *out_med, double *out_mean, double *out_std, double *out_min, double *out_max) {
    double tmp[32];
    if (n > 32) n = 32;
    if (n <= 0) { *out_med = *out_mean = *out_std = *out_min = *out_max = 0.0; return; }
    double sum = 0.0;
    for (int i = 0; i < n; i++) { tmp[i] = vals[i]; sum += vals[i]; }
    qsort(tmp, (size_t)n, sizeof(double), cmp_double_asc);
    *out_mean = sum / (double)n;
    *out_med = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    *out_min = tmp[0];
    *out_max = tmp[n - 1];
    double var = 0.0;
    for (int i = 0; i < n; i++) { double d = tmp[i] - *out_mean; var += d * d; }
    *out_std = (n > 1) ? sqrt(var / (double)(n - 1)) : 0.0;
}

static int run_bench_model(Model *m, const Settings *s_in, int pp, int tg, int reps, int warmup,
                           int json_stdout, const char *json_out_path) {
    if (pp < 0) pp = 512;
    if (tg < 0) tg = 128;
    if (pp == 0 && tg == 0) { fprintf(stderr, "error: --bench requires --pp > 0 or --tg > 0\n"); return 1; }
    if (reps < 1) reps = 1;
    if (reps > 25) reps = 25;
    if (warmup < 0) warmup = 0;
    if (warmup > 5) warmup = 5;

    int ctx = model_ctx(m);
    if (pp + 16 > ctx || tg + 32 > ctx) {
        fprintf(stderr, "error: --bench pp=%d tg=%d exceeds model context %d (pass -c %d)\n",
                pp, tg, ctx, (pp > tg ? pp : tg) + 64);
        return 1;
    }

    const Tokenizer *tok = model_tokenizer(m);
    int V = model_vocab(m);
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    if (!logits) { fprintf(stderr, "error: --bench out of memory\n"); return 1; }

    /* Realistic multi-sentence technical seed so BPE & MoE routers see authentic Zipf distributions. */
    static const char *BENCH_SEED =
        "Modern processor performance is governed by the balance between arithmetic throughput and "
        "memory hierarchy bandwidth across L1, L2, L3 caches and main DRAM. When matrix-vector "
        "multiplication streams quantized weights one token at a time, effective bytes moved per "
        "second sets the decode ceiling, whereas batched prefill amortizes weight reads across "
        "many tokens and saturates tensor cores. Explain step by step with concrete numbers how "
        "virtual memory paging, SIMD vector registers, and sparse expert caching interact: 1. ";
    int seed_ids[512];
    int n_seed = tok_encode(tok, BENCH_SEED, strlen(BENCH_SEED), seed_ids, 512);
    if (n_seed < 8) {
        n_seed = 32;
        for (int i = 0; i < n_seed; i++) seed_ids[i] = 100 + (i % (V > 200 ? 100 : 1));
    }

    int *pp_ids = NULL;
    if (pp > 0) {
        pp_ids = (int *)malloc((size_t)pp * sizeof(int));
        if (!pp_ids) { free(logits); return 1; }
        for (int i = 0; i < pp; i++) pp_ids[i] = seed_ids[i % n_seed];
    }

    int tg_seed_n = n_seed < 24 ? n_seed : 24;
    Settings sb = *s_in;
    sb.quiet = 1;
    sb.max_tokens = tg;
    if (!opt_is_set(find_opt("temperature"))) sb.temperature = 0.0;

    GenHook sink = { bench_sink_tok, bench_sink_stop, NULL };
    GenHook *prev_hook = g_hook;
    g_hook = &sink;

    double pp_tps[32] = {0}, tg_tps[32] = {0};
    long total_drafted = 0, total_accepted = 0;
    int last_spec_kind = SPEC_KIND_NONE;
    int actual_tg = 0;
    uint64_t bench_eh0 = 0, bench_eu0 = 0, bench_ep0 = 0;
    uint64_t bench_eh1 = 0, bench_eu1 = 0, bench_ep1 = 0;
    int bench_ec_used = 0, bench_ec_cap = 0;

    for (int r = -warmup; r < reps; r++) {
        if (ctrlc_pressed()) break;
        if (r == 0) model_expert_stats(m, &bench_eh0, &bench_eu0, &bench_ep0, NULL, NULL);
        if (pp > 0) {
            model_reset(m);
            double t0 = now_sec();
            int rc = model_forward(m, pp_ids, pp, logits, 0);
            double dt = now_sec() - t0;
            if (rc != 0) {
                fprintf(stderr, "error: --bench prefill failed (rc=%d)\n", rc);
                g_hook = prev_hook; free(pp_ids); free(logits); return 1;
            }
            if (r >= 0) pp_tps[r] = (double)pp / (dt > 1e-9 ? dt : 1e-9);
        }
        if (tg > 0) {
            model_reset(m);
            Toks pr = {0};
            for (int i = 0; i < tg_seed_n; i++) tk_push(&pr, seed_ids[i]);
            Images im = {0};
            SpecStats st = {0};
            g_bench_no_eos = 1;
            (void)generate_core(m, &sb, &pr, &im, logits, 0, &st, NULL, NULL);
            g_bench_no_eos = 0;
            free(pr.v);
            if (r >= 0) {
                double dt = g_gt.decode_s > 1e-9 ? g_gt.decode_s : 1e-9;
                tg_tps[r] = (double)g_gt.n_gen / dt;
                actual_tg = g_gt.n_gen;
                total_drafted += st.drafted;
                total_accepted += st.accepted;
                if (st.kind != SPEC_KIND_NONE) last_spec_kind = st.kind;
            }
        }
    }
    g_hook = prev_hook;
    model_expert_stats(m, &bench_eh1, &bench_eu1, &bench_ep1, &bench_ec_used, &bench_ec_cap);
    free(pp_ids);
    free(logits);

    double pp_med = 0, pp_mean = 0, pp_std = 0, pp_min = 0, pp_max = 0;
    double tg_med = 0, tg_mean = 0, tg_std = 0, tg_min = 0, tg_max = 0;
    if (pp > 0) bench_stats(pp_tps, reps, &pp_med, &pp_mean, &pp_std, &pp_min, &pp_max);
    if (tg > 0) bench_stats(tg_tps, reps, &tg_med, &tg_mean, &tg_std, &tg_min, &tg_max);

    /* Active bytes per token & file size via ModelMeta */
    uint64_t file_bytes = 0, active_bytes = 0;
    ModelMeta *meta = NULL;
    char mdet[128] = "";
    if (model_meta_open(s_in->model, &meta, mdet, sizeof mdet) == MODEL_META_OK && meta) {
        const ModelFileInfo *fi = model_meta_info(meta);
        file_bytes = fi->file_bytes;
        active_bytes = fi->dense_bytes;
        if (fi->experts > 0 && fi->expert_bytes > 0) {
            int topk = model_cfg(m, C_TOPK);
            if (topk <= 0) topk = 1;
            active_bytes += (uint64_t)((double)fi->expert_bytes * (double)topk / (double)fi->experts);
        }
        model_meta_free(meta);
    }
    double eff_gbps = (active_bytes > 0 && tg_med > 0.0) ? ((double)active_bytes * tg_med / 1e9) : 0.0;
    double accept_pct = (total_drafted > 0) ? (100.0 * (double)total_accepted / (double)total_drafted) : -1.0;
    uint64_t d_eh = bench_eh1 >= bench_eh0 ? (bench_eh1 - bench_eh0) : 0;
    uint64_t d_eu = bench_eu1 >= bench_eu0 ? (bench_eu1 - bench_eu0) : 0;
    uint64_t d_ep = bench_ep1 >= bench_ep0 ? (bench_ep1 - bench_ep0) : 0;
    double expert_hit_pct = (d_eu > 0) ? (100.0 * (double)d_eh / (double)d_eu) : -1.0;

    const char *mbase = s_in->model;
    const char *sl = strrchr(mbase, '/'), *bs = strrchr(mbase, '\\');
    if (bs && (!sl || bs > sl)) sl = bs;
    if (sl) mbase = sl + 1;

    char backend[96];
    int gl = model_gpu_layers(m), nl = model_cfg(m, C_LAYERS);
    if (gl > 0) snprintf(backend, sizeof backend, "Vulkan %d/%dL + %dt", gl, nl, pool_size());
    else snprintf(backend, sizeof backend, "CPU %dt", pool_size());

    char notes[192] = "";
    if (accept_pct >= 0.0)
        snprintf(notes, sizeof notes, "spec(%d) %.1f%% (%ld/%ld)", last_spec_kind, accept_pct, total_accepted, total_drafted);
    else
        snprintf(notes, sizeof notes, "reps=%d warmup=%d", reps, warmup);
    if (expert_hit_pct >= 0.0)
        snprintf(notes + strlen(notes), sizeof notes - strlen(notes), " experts=%.1f%%", expert_hit_pct);

    if (!json_stdout) {
        printf("\n| model | size | active/tok | backend | test | t/s (median +/- std) | eff GB/s | notes |\n");
        printf("| --- | ---: | ---: | --- | --- | ---: | ---: | --- |\n");
        if (pp > 0) {
            printf("| %s | %.2f GB | %.2f GB | %s | pp%d | %.1f +/- %.1f | — | reps=%d warmup=%d |\n",
                   mbase, file_bytes / 1e9, active_bytes / 1e9, backend, pp, pp_med, pp_std, reps, warmup);
        }
        if (tg > 0) {
            printf("| %s | %.2f GB | %.2f GB | %s | tg%d | %.1f +/- %.1f | %.1f | %s |\n",
                   mbase, file_bytes / 1e9, active_bytes / 1e9, backend, actual_tg > 0 ? actual_tg : tg,
                   tg_med, tg_std, eff_gbps, notes);
        }
        fflush(stdout);
    }

    if (json_stdout || (json_out_path && json_out_path[0])) {
        cJSON *root = cJSON_CreateObject();
        cJSON_AddStringToObject(root, "schema", "vkllm.bench/v1");
        cJSON_AddStringToObject(root, "model", mbase);
        cJSON_AddStringToObject(root, "backend", backend);
        cJSON_AddNumberToObject(root, "file_gb", file_bytes / 1e9);
        cJSON_AddNumberToObject(root, "active_gb_per_tok", active_bytes / 1e9);
        cJSON_AddNumberToObject(root, "gpu_layers", gl);
        cJSON_AddNumberToObject(root, "total_layers", nl);
        cJSON_AddNumberToObject(root, "threads", pool_size());
        cJSON_AddNumberToObject(root, "reps", reps);
        cJSON_AddNumberToObject(root, "warmup", warmup);
        if (pp > 0) {
            cJSON_AddNumberToObject(root, "pp_tokens", pp);
            cJSON_AddNumberToObject(root, "pp_median_tok_s", pp_med);
            cJSON_AddNumberToObject(root, "pp_std_tok_s", pp_std);
        }
        if (tg > 0) {
            cJSON_AddNumberToObject(root, "tg_tokens", actual_tg > 0 ? actual_tg : tg);
            cJSON_AddNumberToObject(root, "tg_median_tok_s", tg_med);
            cJSON_AddNumberToObject(root, "tg_std_tok_s", tg_std);
            cJSON_AddNumberToObject(root, "effective_decode_gbps", eff_gbps);
        }
        if (accept_pct >= 0.0) {
            cJSON_AddNumberToObject(root, "spec_kind", last_spec_kind);
            cJSON_AddNumberToObject(root, "spec_accept_pct", accept_pct);
            cJSON_AddNumberToObject(root, "spec_accepted", (double)total_accepted);
            cJSON_AddNumberToObject(root, "spec_drafted", (double)total_drafted);
        }
        if (expert_hit_pct >= 0.0) {
            cJSON_AddNumberToObject(root, "expert_hit_pct", expert_hit_pct);
            cJSON_AddNumberToObject(root, "expert_hits", (double)d_eh);
            cJSON_AddNumberToObject(root, "expert_uses", (double)d_eu);
            cJSON_AddNumberToObject(root, "expert_promotions", (double)d_ep);
            cJSON_AddNumberToObject(root, "expert_cache_slots", bench_ec_cap);
        }
        char *js = json_stdout ? cJSON_PrintUnformatted(root) : cJSON_Print(root);
        cJSON_Delete(root);
        if (js) {
            if (json_stdout) { puts(js); fflush(stdout); }
            if (json_out_path && json_out_path[0]) {
                FILE *f = fopen_utf8(json_out_path, "wb");
                if (f) { fwrite(js, 1, strlen(js), f); fputc('\n', f); fclose(f); }
                else fprintf(stderr, "warning: cannot write --bench-out '%s'\n", json_out_path);
            }
            free(js);
        }
    }
    return 0;
}

static int run_bench_ram(const char *model_path) {
    size_t bytes = (size_t)1 << 30, tasks = 256;
    uint64_t *buf = (uint64_t *)aligned_alloc64(bytes);
    if (!buf) { fprintf(stderr, "not enough memory for the test\n"); return 1; }
    for (size_t i = 0; i < bytes / 8; i += 512) buf[i] = i;   /* touch every page */
    BenchCtx c; memset(&c, 0, sizeof c); c.buf = buf; c.n_per = bytes / 8 / tasks;
    double best1 = 1e9, bestn = 1e9;
    for (int it = 0; it < 4; it++) {
        double t0 = now_sec();
        for (size_t t = 0; t < tasks; t++) bench_task(&c, (int)t, 0);
        double t1 = now_sec(); if (t1 - t0 < best1) best1 = t1 - t0;
        pool_run(bench_task, &c, (int)tasks);
        double t2 = now_sec(); if (t2 - t1 < bestn) bestn = t2 - t1;
    }
    double g1 = bytes / best1 / 1e9, gn = bytes / bestn / 1e9;
    printf("RAM read speed: %.1f GB/s with one core, %.1f GB/s with %d threads\n", g1, gn, pool_size());
    if (model_path) {
        FILE *f = fopen_utf8(model_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END); double gb = tell64(f) / 1e9; fclose(f);
            printf("%s is %.1f GB. A dense model reads roughly 85%% of its file per word (the picture encoder\n"
                   "is not used while writing), so the ceiling is about %.0f words/s without the draft layer.\n"
                   "(For mixture-of-experts models the ceiling is much higher.)\n", model_path, gb, gn / (gb * 0.85));
        }
    }
    aligned_free(buf);
    return 0;
}

/* ================================================================ GPU self-check */
/* Runs the same text through the model on the CPU and on the GPU and compares the scores.
   The prompt is processed in one batch and then token by token, like a real answer. */
static int run_gpu_check(const Settings *s, const ModelOptions *mo0, ModelMeta *gguf) {
    static const char *text =
        "The quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon; "
        "def add(a, b):\n    return a + b\nПривет, мир! 你好，世界。 The answer is 42.";
    float *res[2] = {NULL, NULL};
    int n = 0, V = 0, tail = 8, ngpu = 0, kvt = 0, gem = 0;
    /* VKLLM_CHECK_CACHE=file: keep the CPU pass's scores in a file, so repeated checks of GPU settings skip it */
    const char *cache = gguf ? NULL : env_get("CHECK_CACHE");
    int ref_n=0,ref_v=0,ref_ids[256];
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 0 && cache) {
            FILE *cf = fopen(cache, "rb");
            int hn = 0, hv = 0;
            if (cf && fread(&hn, 4, 1, cf) == 1 && fread(&hv, 4, 1, cf) == 1 && hn > 0 && hv > 0) {
                res[0] = (float *)malloc(sizeof(float) * (size_t)hn * hv);
                if (fread(res[0], sizeof(float), (size_t)hn * hv, cf) == (size_t)hn * hv) { n = hn; V = hv; fclose(cf); fprintf(stderr, "CPU: scores read from %s\n", cache); continue; }
                free(res[0]); res[0] = NULL;
            }
            if (cf) fclose(cf);
        }
        ModelOptions mo = *mo0;
        mo.gpu_layers = pass == 0 ? 0 : (mo0->gpu_layers ? mo0->gpu_layers : -1);
        /* test hook: VKLLM_CHECK_REF_EXPERTS=N makes the reference pass a GPU run too (gpu_experts = N), to compare
           two GPU settings that differ only in where the routed experts run */
        const char *rex = env_get("CHECK_REF_EXPERTS");
        if (pass == 0 && rex) { mo.gpu_layers = -1; mo.gpu_experts = atoi(rex); }
        mo.ctx_len = 512; mo.mtp = 0; mo.fast_scores = 0; mo.skip_inputs = 0; mo.gpu_head = 0;   /* the check compares full logits read back to the CPU */
        if (pass == 0) { mo.draft_gpu_layers = 0; mo.gpu_prefill_only = 0; }   /* pass 0 is the CPU reference */
        Model *m;
        if (gguf) {
            ModelMeta *source=gguf;
            if (!pass) {
                char why[256]={0};
                source=NULL;
                if (model_meta_open_local(s->model,&source,why,sizeof why)!=MODEL_META_OK ||
                    !model_meta_gguf_info(source)) {
                    fprintf(stderr,"GPU check: GGUF unavailable %s\n",why);
                    model_meta_free(source); return 1;
                }
            }
            m=model_load_gguf(source,&mo);
        } else m=model_load(s->model,&mo);
        if (!m) { fprintf(stderr, "cannot load %s\n", s->model); return 1; }
        if (pass == 1) { ngpu = model_gpu_layers(m); kvt = model_kv_type(m); gem = model_cfg(m, C_FAMILY) == FAMILY_LLAMA && (model_cfg(m, C_G_FLAGS) & 2); }
        if (pass == 1 && !model_gpu_layers(m)) { fprintf(stderr, "\nThe GPU could not be used (see the messages above).\n"); return 1; }
        int ids[256];
        n = tok_encode(model_tokenizer(m), text, strlen(text), ids, 256);
        V = model_vocab(m);
        if (n<=tail || n>256 || V<=0) { fputs("GPU check: invalid tokenizer output\n",stderr); return 1; }
        if (!pass) { ref_n=n; ref_v=V; memcpy(ref_ids,ids,(size_t)n*sizeof(int)); }
        else if (ref_n && (ref_n!=n || ref_v!=V || memcmp(ref_ids,ids,(size_t)n*sizeof(int)))) {
            fputs("GPU check: tokenizer or vocabulary changed between loads\n",stderr); return 1;
        }
        res[pass] = (float *)malloc(sizeof(float) * (size_t)n * V);
        int bad = model_forward(m, ids, n - tail, res[pass], FWD_ALL_LOGITS);
        for (int i = n - tail; i < n && !bad; i++) bad = model_forward(m, ids + i, 1, res[pass] + (size_t)i * V, 0);
        if (bad) { fprintf(stderr, "the model could not run the test text\n"); return 1; }
        fprintf(stderr, "%s: done\n", pass == 0 ? "CPU" : "GPU");
        if (pass == 0 && cache) {
            FILE *cf = fopen(cache, "wb");
            if (cf) { fwrite(&n, 4, 1, cf); fwrite(&V, 4, 1, cf); fwrite(res[0], sizeof(float), (size_t)n * V, cf); fclose(cf); }
        }
        model_free(m);
    }
    double worst = 0, avg = 0; int same = 0;
    for (int i = 0; i < n; i++) {
        const float *a = res[0] + (size_t)i * V, *b = res[1] + (size_t)i * V;
        double mean = 0, var = 0, err = 0, sum_err = 0; int ba = 0, bb = 0;
        for (int j = 0; j < V; j++) mean += a[j];
        mean /= V;
        for (int j = 0; j < V; j++) {
            var += (a[j] - mean) * (a[j] - mean);
            double e = fabs((double)a[j] - b[j]); if (e > err) err = e;
            sum_err += e;
            if (a[j] > a[ba]) ba = j;
            if (b[j] > b[bb]) bb = j;
        }
        double sd = sqrt(var / V + 1e-12), rel = err / sd;
        if (rel > worst) worst = rel;
        avg += sum_err / V / sd / n;
        same += ba == bb;
    }
    /* The CPU rounds activations to 8 bits and the GPU doesn't, so small differences are normal
       (Qwen3.5-0.8B: average 0.02, largest 0.4; both are equally close to the official model).
       A real GPU problem shows up as an average near 1 and different top words. */
    /* The CPU's rounding is in every layer it runs, so the more layers the GPU takes over, the more of that
       rounding the comparison shows (Qwen4-35B-A3B, measured: 13 GPU layers 0.045, 30 layers 0.11, all 40 layers
       0.21). Two GPU settings that differ only in where the routed experts run agree to 0.013. So the limit
       grows with the number of GPU layers. */
    double lim = 0.08 + 0.0065 * (ngpu > 13 ? ngpu - 13 : 0);
    /* A 4-bit key/value cache amplifies whatever small difference reaches it: the same rounding of the CPU's 8-bit
       activations that gives 0.10 with f16 gives 0.29 with q4 on MiniCPM5 (Qwen3.5-4B: 0.020 -> 0.050; two GPU runs
       that differ only in where a few experts run: 0.014 -> 0.041). The CPU and the GPU round the cache rows with the
       same formula (the 4B model's q4 check, 0.05, is far below its q4-vs-f16 distance, KL 0.12), so the limit is
       raised 2.5 times for q4; a real GPU problem still shows up as an average near 1. */
    if (kvt == 2 || kvt == 3) lim *= 2.5;
    int need = ngpu > 20 ? n * 8 / 10 : n * 9 / 10;
    /* Gemma 4 does not scale its attention scores (q and k are normalised instead), so the softmax is sharp and every small difference in the
       key / value cache is amplified: the CPU's 8-bit activations give 0.21 with an f16 cache on E2B (q8 weights; 0.001 with f32 weights, where
       the CPU and the GPU agree to the rounding), 0.27 with a q8 cache and 3.6 with a q4 one (f32 weights: 0.08 and 0.9; the q4 cache is
       0.05 KL away from f16 on the real model). A broken GPU gives an average near 7 and different top words. */
    if (gem) { lim = (kvt == 2 || kvt == 3) ? 5.0 : lim * 2.5; if (kvt == 2 || kvt == 3) need = n * 6 / 10; }
    int ok = avg < lim && same >= need;
    printf("\n%d positions on %d GPU layers: average difference %.3f (normal: below %.2f%s), largest %.2f, same top word at %d/%d\n",
           n, ngpu, avg, lim, kvt == 2 ? ", with the 4-bit key/value cache" : kvt == 3 ? ", with the biphasic key/value cache" : kvt == KV_Q8_HAD ? ", with the Hadamard 8-bit key/value cache" : "", worst, same, n);
    printf(ok ? "OK: the GPU gives the same results as the CPU.\n"
              : "PROBLEM: the GPU results differ from the CPU. Please report this, and use gpu_layers = 0 for now.\n");
    return ok ? 0 : 2;
}

/* ================================================================ JEV decisions (--decide) */
/* JEV System 1 (autotrust/JEV-9B and relatives): a typed question about a state is written as one bare text
       [kind] choice
       [state] ...
       [question] ...
       [options]
       A) first option
       ...
       [decision]:
   (noul: options "false" / "true"; score: "0" .. "5"; choice: "A) " .. "P) " + 2-16 free-text options), run through the
   model in a single prefill pass, and the final-normed hidden state of the last token goes through a linear fp32 head
   (model_jev_slots). Per kind a range of the head's slots is softmaxed (model_jev_probs). No tokens are generated. */
static const char *const JEV_KIND_NAMES[JEV_KINDS] = {"noul", "score", "choice"};
typedef struct { char *s; size_t n, cap; } Sb;
static void sb_add(Sb *b, const char *s) {
    size_t l = strlen(s);
    if (b->n + l + 1 > b->cap) { b->cap = (b->n + l + 1) * 2; b->s = (char *)realloc(b->s, b->cap); }
    memcpy(b->s + b->n, s, l + 1); b->n += l;
}
/* a value the way Python's str() writes it (what the chat template's {{ param_value }} prints) */
static void py_repr(Sb *b, const cJSON *v) {
    if (cJSON_IsString(v)) {
        sb_add(b, "'");
        for (const char *p = v->valuestring; *p; p++) { if (*p == '\'' || *p == '\\') sb_add(b, "\\"); char c[2] = {*p, 0}; sb_add(b, c); }
        sb_add(b, "'");
    } else if (cJSON_IsTrue(v)) sb_add(b, "True");
    else if (cJSON_IsFalse(v)) sb_add(b, "False");
    else if (cJSON_IsNull(v)) sb_add(b, "None");
    else if (cJSON_IsNumber(v)) { char *j = cJSON_PrintUnformatted(v); sb_add(b, j); free(j); }
    else if (cJSON_IsArray(v)) { sb_add(b, "["); int i = 0; for (const cJSON *e = v->child; e; e = e->next, i++) { if (i) sb_add(b, ", "); py_repr(b, e); } sb_add(b, "]"); }
    else if (cJSON_IsObject(v)) { sb_add(b, "{"); int i = 0; for (const cJSON *e = v->child; e; e = e->next, i++) { if (i) sb_add(b, ", "); sb_add(b, "'"); sb_add(b, e->string); sb_add(b, "': "); py_repr(b, e); } sb_add(b, "}"); }
}
/* One call as MiniCPM5's template writes it. The words of the format are template words (single special tokens such as <function and </function>), the name and the values
   are data; everything between two special tokens is tokenized as one run, so this works inside g_accum. */
/* json.dumps(x, ensure_ascii=False) / json.dumps(x, indent=4) the way Python writes them (what the chat template's tojson prints): ", " and ": " separators */
static void json_py(Sb *b, const cJSON *v, int indent, int level) {
    if (cJSON_IsObject(v) || cJSON_IsArray(v)) {
        int obj = cJSON_IsObject(v), n = 0;
        for (const cJSON *e = v->child; e; e = e->next) n++;
        sb_add(b, obj ? "{" : "[");
        int i = 0;
        for (const cJSON *e = v->child; e; e = e->next, i++) {
            if (i) sb_add(b, indent ? "," : ", ");
            if (indent) { sb_add(b, "\n"); for (int k = 0; k < indent * (level + 1); k++) sb_add(b, " "); }
            if (obj) { char *key = cJSON_PrintUnformatted(&(cJSON){.type = cJSON_String, .valuestring = e->string}); sb_add(b, key); free(key); sb_add(b, ": "); }
            json_py(b, e, indent, level + 1);
        }
        if (n && indent) { sb_add(b, "\n"); for (int k = 0; k < indent * level; k++) sb_add(b, " "); }
        sb_add(b, obj ? "}" : "]");
    } else { char *j = cJSON_PrintUnformatted(v); sb_add(b, j); free(j); }
}
static void xml_call_emit(Toks *t, const Tokenizer *tok, const char *name, const cJSON *args) {
    tk_chat(t, tok, XML_OPEN); tk_text(t, tok, name); tk_chat(t, tok, "\">");
    for (const cJSON *p = cJSON_IsObject(args) ? args->child : NULL; p; p = p->next) {
        tk_chat(t, tok, "<param name=\""); tk_text(t, tok, p->string ? p->string : ""); tk_chat(t, tok, "\">");
        if (cJSON_IsString(p) && (strchr(p->valuestring, '<') || strchr(p->valuestring, '&') || strchr(p->valuestring, '\n'))) { tk_text(t, tok, "<![CDATA["); tk_text(t, tok, p->valuestring); tk_text(t, tok, "]]>"); }
        else if (cJSON_IsString(p)) tk_text(t, tok, p->valuestring);
        else { Sb v = {0}; py_repr(&v, p); tk_text(t, tok, v.s ? v.s : ""); free(v.s); }
        tk_chat(t, tok, "</param>");
    }
    tk_chat(t, tok, "</function>");
}
static int ieq(const char *a, const char *b) {
    for (; *a && *b; a++, b++) if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    return !*a && !*b;
}
static int jev_kind_of(const char *s) {
    static const char *names[JEV_KINDS][8] = {
        {"noul", "boolean", "bool", "yesno", "yes_no", "binary", "truefalse", 0},
        {"score", "rating", "scale", "rate", 0},
        {"choice", "select", "multiple_choice", "mcq", 0}};
    for (int k = 0; k < JEV_KINDS; k++)
        for (int i = 0; names[k][i]; i++) if (ieq(s, names[k][i])) return k;
    return -1;
}
typedef struct {
    Model *m; const Settings *s; int max_state, debug, index, errors, ctx;
    Toks t, piece; cJSON *results; double total_ms; long total_tokens; int count;
    int (*alive)(void *); void *client; int gone;
} Decide;

static int jev_client_gone(Decide *d) {
    if (!d->gone && d->alive && !d->alive(d->client)) d->gone = 1;
    return d->gone;
}

static cJSON *jev_fail(Decide *d, const cJSON *q, const char *fmt, ...) {
    char msg[512];
    va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof msg, fmt, ap); va_end(ap);
    cJSON *r = cJSON_CreateObject();
    cJSON_AddNumberToObject(r, "index", d->index);
    const cJSON *id = q ? cJSON_GetObjectItemCaseSensitive(q, "id") : NULL;
    if (id) cJSON_AddItemToObject(r, "id", cJSON_Duplicate(id, 1));
    cJSON_AddStringToObject(r, "error", msg);
    d->errors++;
    return r;
}
static double round6(double x) { return floor(x * 1e6 + 0.5) / 1e6; }
static char *jev_dup(const char *s) { size_t n = strlen(s) + 1; char *p = (char *)malloc(n); memcpy(p, s, n); return p; }

/* one question about one state; returns the result object */
static int jev_profiled_slots(Model *m, const Toks *t, int kind, int nopt, float *slots, float *probs, int enabled) {
    if (!enabled) return model_jev_slots(m, t->v, t->n, slots, NULL) || model_jev_probs(m, kind, nopt, slots, probs);
    ModelProfile p;
    profile_init(&p, m, t->n, "decision");
    ModelProfile *prev = model_profile_bind(&p);
    double start = now_sec();
    int rc = model_jev_slots(m, t->v, t->n, slots, NULL) || model_jev_probs(m, kind, nopt, slots, probs);
    p.status = rc; p.prompt_s = p.total_s = now_sec() - start;
    model_profile_print();
    model_profile_bind(prev);
    return rc;
}

static cJSON *jev_decide_one(Decide *d, const cJSON *state, const cJSON *q) {
    Model *m = d->m;
    const Tokenizer *tok = model_tokenizer(m);
    if (!cJSON_IsObject(q)) return jev_fail(d, NULL, "a question must be a JSON object");
    const cJSON *jk = cJSON_GetObjectItemCaseSensitive(q, "kind");
    if (!jk) jk = cJSON_GetObjectItemCaseSensitive(q, "type");
    const cJSON *jq = cJSON_GetObjectItemCaseSensitive(q, "question");
    const cJSON *jo = cJSON_GetObjectItemCaseSensitive(q, "options");
    const cJSON *own = cJSON_GetObjectItemCaseSensitive(q, "state");
    if (own) state = own;
    if (!cJSON_IsString(jq) || !jq->valuestring[0]) return jev_fail(d, q, "missing \"question\" text");
    if (!state) return jev_fail(d, q, "missing \"state\"");
    int kind;
    if (jk) {
        if (!cJSON_IsString(jk) || (kind = jev_kind_of(jk->valuestring)) < 0)
            return jev_fail(d, q, "unknown kind (use noul / boolean, choice or score)");
    } else kind = cJSON_IsArray(jo) ? JEV_CHOICE : JEV_NOUL;
    int nopt = kind == JEV_NOUL ? 2 : kind == JEV_SCORE ? 6 : 0;
    char *opt_txt[16]; Sb lines = {0};
    if (kind == JEV_CHOICE) {
        if (!cJSON_IsArray(jo)) return jev_fail(d, q, "a choice question needs an \"options\" array");
        nopt = cJSON_GetArraySize(jo);
        if (nopt < 2 || nopt > 16) return jev_fail(d, q, "a choice question takes 2-16 options (got %d)", nopt);
        for (int i = 0; i < nopt; i++) {
            const cJSON *o = cJSON_GetArrayItem(jo, i);
            if (cJSON_IsString(o)) opt_txt[i] = jev_dup(o->valuestring);
            else if (cJSON_IsNumber(o) || cJSON_IsBool(o)) opt_txt[i] = cJSON_PrintUnformatted(o);
            else return jev_fail(d, q, "options must be strings");
            char lab[8]; snprintf(lab, sizeof lab, "%c) ", 'A' + i);
            if (i) sb_add(&lines, "\n");
            sb_add(&lines, lab); sb_add(&lines, opt_txt[i]);
        }
    } else {
        for (int i = 0; i < nopt; i++) {
            char c[8]; snprintf(c, sizeof c, "%s", kind == JEV_NOUL ? (i ? "true" : "false") : (const char[2]){(char)('0' + i), 0});
            opt_txt[i] = jev_dup(c);
            if (i) sb_add(&lines, "\n");
            sb_add(&lines, c);
        }
        if (cJSON_IsArray(jo)) {   /* only the canonical options exist for these kinds */
            int ok = cJSON_GetArraySize(jo) == nopt;
            for (int i = 0; ok && i < nopt; i++) { const cJSON *o = cJSON_GetArrayItem(jo, i); ok = cJSON_IsString(o) && !strcmp(o->valuestring, opt_txt[i]); }
            if (!ok) return jev_fail(d, q, "%s questions take no custom options (they are %s .. %s)", JEV_KIND_NAMES[kind], opt_txt[0], opt_txt[nopt - 1]);
        }
    }
    char *st = cJSON_IsString(state) ? jev_dup(state->valuestring) : cJSON_PrintUnformatted(state);
    double t0 = now_sec();
    /* the prompt, tokenized as one string (like the reference); a state of more than max_state tokens is cut to its
       first 60% and last 40%, as the reference serving does */
    char *head = (char *)malloc(strlen(JEV_KIND_NAMES[kind]) + 32), *post;
    sprintf(head, "[kind] %s\n[state]", JEV_KIND_NAMES[kind]);
    Sb stx = {0}; sb_add(&stx, " "); sb_add(&stx, st);
    Sb tail = {0}; sb_add(&tail, "\n[question] "); sb_add(&tail, jq->valuestring); sb_add(&tail, "\n[options]\n"); sb_add(&tail, lines.s); sb_add(&tail, "\n[decision]:");
    post = tail.s;
    Toks *t = &d->t; t->n = 0;
    int truncated = 0, n_state = 0;
    if (d->max_state > 0) { d->piece.n = 0; tk_text_n(&d->piece, tok, stx.s, stx.n); n_state = d->piece.n; }
    if (d->max_state > 0 && n_state > d->max_state) {
        int nh = d->max_state * 6 / 10, nt = d->max_state - nh;
        tk_text(t, tok, head);
        for (int i = 0; i < nh; i++) tk_push(t, d->piece.v[i]);
        for (int i = n_state - nt; i < n_state; i++) tk_push(t, d->piece.v[i]);
        tk_text(t, tok, post);
        truncated = 1;
    } else {
        Sb all = {0}; sb_add(&all, head); sb_add(&all, stx.s); sb_add(&all, post);
        tk_text_n(t, tok, all.s, all.n);
        free(all.s);
    }
    cJSON *r;
    float slots[JEV_MAX_SLOTS], probs[16];
    if (jev_client_gone(d)) r = NULL;
    else if (t->n + 1 >= d->ctx) r = jev_fail(d, q, "the prompt is %d tokens but the context is %d (raise --context, or cut the state)", t->n, d->ctx);
    else if (jev_profiled_slots(m, t, kind, nopt, slots, probs, d->s->profile))
        r = jev_fail(d, q, "the model could not run this question");
    else {
        double ms = (now_sec() - t0) * 1e3;
        d->total_ms += ms; d->total_tokens += t->n; d->count++;
        int best = 0; double ev = 0;
        for (int i = 1; i < nopt; i++) if (probs[i] > probs[best]) best = i;
        r = cJSON_CreateObject();
        cJSON_AddNumberToObject(r, "index", d->index);
        const cJSON *id = cJSON_GetObjectItemCaseSensitive(q, "id");
        if (id) cJSON_AddItemToObject(r, "id", cJSON_Duplicate(id, 1));
        cJSON_AddStringToObject(r, "kind", JEV_KIND_NAMES[kind]);
        cJSON_AddStringToObject(r, "question", jq->valuestring);
        cJSON *jos = cJSON_CreateArray(), *jps = cJSON_CreateArray();
        for (int i = 0; i < nopt; i++) {
            cJSON_AddItemToArray(jos, cJSON_CreateString(opt_txt[i]));
            cJSON_AddItemToArray(jps, cJSON_CreateNumber(round6(probs[i])));
            ev += (double)i * probs[i];
        }
        cJSON_AddItemToObject(r, "options", jos);
        cJSON_AddItemToObject(r, "probabilities", jps);
        cJSON_AddStringToObject(r, "decision", opt_txt[best]);
        cJSON_AddNumberToObject(r, "decision_index", best);
        cJSON_AddNumberToObject(r, "confidence", round6(probs[best]));
        if (kind == JEV_NOUL) cJSON_AddNumberToObject(r, "p_true", round6(probs[1]));
        if (kind == JEV_SCORE) cJSON_AddNumberToObject(r, "expected_score", round6(ev));
        cJSON_AddNumberToObject(r, "tokens", t->n);
        if (truncated) cJSON_AddTrueToObject(r, "state_truncated");
        if (d->debug) {
            cJSON *ls = cJSON_CreateArray();
            for (int i = 0; i < model_jev_nslots(m); i++) cJSON_AddItemToArray(ls, cJSON_CreateNumber(slots[i]));
            cJSON_AddItemToObject(r, "slot_logits", ls);
        }
        if (d->s->profile) {
            fprintf(stderr, "[decision %d: %s, %d tokens, %.1f ms (%.0f tokens/s)%s]\n", d->index, JEV_KIND_NAMES[kind], t->n, ms,
                    t->n / (ms / 1e3), truncated ? ", state cut" : "");
        }
    }
    for (int i = 0; i < nopt; i++) free(opt_txt[i]);
    free(st); free(head); free(stx.s); free(tail.s); free(lines.s);
    return r;
}

static void jev_walk(Decide *d, const cJSON *node, const cJSON *state, int depth) {
    if (depth > 4 || jev_client_gone(d)) return;
    if (cJSON_IsArray(node)) {
        const cJSON *e;
        cJSON_ArrayForEach(e, node) {
            if (d->gone) break;
            jev_walk(d, e, state, depth + 1);
        }
    } else if (cJSON_IsObject(node)) {
        const cJSON *st = cJSON_GetObjectItemCaseSensitive(node, "state");
        if (!st) st = state;
        const cJSON *qs = cJSON_GetObjectItemCaseSensitive(node, "questions");
        if (cJSON_IsArray(qs)) {
            const cJSON *q;
            cJSON_ArrayForEach(q, qs) {
                if (jev_client_gone(d)) break;
                cJSON *r = jev_decide_one(d, st, q);
                if (!r) break;
                cJSON_AddItemToArray(d->results, r); d->index++;
            }
        } else if (cJSON_GetObjectItemCaseSensitive(node, "question")) {
            cJSON *r = jev_decide_one(d, st, node);
            if (r) { cJSON_AddItemToArray(d->results, r); d->index++; }
        } else { cJSON_AddItemToArray(d->results, jev_fail(d, NULL, "expected \"questions\" or \"question\"")); d->index++; }
    } else { cJSON_AddItemToArray(d->results, jev_fail(d, NULL, "expected a JSON object or array")); d->index++; }
}

/* The same work as run_decide on an already parsed body (the server's /v1/decide): the JSON text that --decide prints. */
static char *decide_json(Model *m, const Settings *s, const cJSON *root, int max_state, int debug,
                         int (*alive)(void *), void *client, int *status) {
    Decide d; memset(&d, 0, sizeof d);
    d.m = m; d.s = s; d.max_state = max_state; d.debug = debug; d.ctx = model_ctx(m); d.results = cJSON_CreateArray();
    d.alive = alive; d.client = client;
    jev_walk(&d, root, NULL, 0);
    char *js = NULL;
    if (jev_client_gone(&d)) {
        *status = 499;
        model_reset(m);  /* a decision-only server; never retain an abandoned question */
        cJSON_Delete(d.results);
    } else {
        cJSON *out = cJSON_CreateObject();
        cJSON_AddItemToObject(out, "results", d.results);
        js = cJSON_Print(out);
        cJSON_Delete(out);
    }
    free(d.t.v); free(d.piece.v);
    return js;
}
static int run_decide(Model *m, const Settings *s, const char *path, int max_state, int debug) {
    if (!model_jev_available(m)) {
        fprintf(stderr, "error: this model file has no JEV decision head. Convert a JEV model (a folder with head.safetensors and\n"
                        "judge_config.json, e.g. autotrust/JEV-9B) with tools/convert.py, then use  -m jev-9b-q4.vklm\n");
        return 1;
    }
    char *txt = NULL; size_t len = 0;
    if (!strcmp(path, "-")) {
        size_t cap = 1 << 16; txt = (char *)malloc(cap);
        for (size_t n; (n = fread(txt + len, 1, cap - len - 1, stdin)) > 0;) { len += n; if (len + 1 >= cap) { cap *= 2; txt = (char *)realloc(txt, cap); } }
        txt[len] = 0;
    } else if (read_file(path, &txt, &len)) { fprintf(stderr, "cannot read %s\n", path); return 1; }
    cJSON *root = cJSON_Parse(txt);
    if (!root) {
        const char *e = cJSON_GetErrorPtr();
        fprintf(stderr, "error: %s is not valid JSON (near: %.40s)\n", strcmp(path, "-") ? path : "the input on stdin", e ? e : "?");
        return 1;
    }
    Decide d; memset(&d, 0, sizeof d);
    d.m = m; d.s = s; d.max_state = max_state; d.debug = debug; d.ctx = model_ctx(m); d.results = cJSON_CreateArray();
    double t0 = now_sec();
    jev_walk(&d, root, NULL, 0);
    cJSON *out = cJSON_CreateObject();
    cJSON_AddItemToObject(out, "results", d.results);
    char *js = cJSON_Print(out);
    fputs(js, stdout); fputc('\n', stdout); fflush(stdout);
    if (s->profile && d.count)
        fprintf(stderr, "[%d decisions in %.1f ms: %.1f ms each, %ld tokens, %.0f tokens/s (first one includes GPU warm-up)]\n", d.count,
                (now_sec() - t0) * 1e3, d.total_ms / d.count, d.total_tokens, d.total_tokens / (d.total_ms / 1e3));
    if (d.errors) fprintf(stderr, "%d of %d questions failed (see \"error\" in the output)\n", d.errors, d.index);
    return d.errors ? 1 : 0;
}

/* ================================================================ tools in the chat */
static void assistant_start_(Toks *p, const Tokenizer *tok, int family, int thinking_on) {
    if (g_kind) {   /* the answer follows [/INST]; Zephyr asks for it with <|assistant|> */
        g_role = "assistant";
        if (g_kind == CHAT_KIND_ZEPHYR) tk_text(p, tok, "<|assistant|>\n");
        if (g_kind == CHAT_KIND_GEMMA4 || g_kind == CHAT_KIND_PHI3 || g_kind == CHAT_KIND_MUSE || g_kind == CHAT_KIND_BITNET) turn_start(p, tok, "assistant");
        if (g_kind == CHAT_KIND_TEKKEN && g_tek_skip_think && SP.think >= 0 && SP.think_end >= 0) {
            tk_push(p, SP.think);
            tk_push(p, SP.think_end);
        }
        return;
    }
    turn_start(p, tok, "assistant");
    if (g_ink) return;   /* no thinking tokens */
    if (family == FAMILY_LLAMA && (!g_llama_think || g_think_unset)) return;   /* no <think> switch, or effort = auto: the model decides */
    if (family == FAMILY_QWEN4 || g_lfm3) {
        tk_push(p, SP.think);
        if (!thinking_on) tk_push(p, SP.think_end);
    } else {
        tk_push(p, SP.think); tk_text(p, tok, thinking_on ? "\n" : "\n\n");
        if (!thinking_on) { tk_push(p, SP.think_end); tk_text(p, tok, "\n\n"); }
    }
}
static void assistant_start(Toks *p, const Tokenizer *tok, int family, int thinking_on) { assistant_start_(p, tok, family, thinking_on); tk_flush(p); }
/* The tool answers as the model's own encoder writes them. Qwen3.5: one user turn with a
   <tool_response> block per call. Qwen4: each answer is its own "tool" turn, in the order of
   the calls. The answers stay plain text (a tool cannot fake the template's words). */
static void tool_results_tokens(Toks *p, const Tokenizer *tok, char **res, int n, int family, int close_prev) {
    if (close_prev) turn_end(p, tok);
    if (g_tool_fmt == TOOL_FMT_MISTRAL) {
        for (int i = 0; i < n; i++) {
            if (g_mis_tr >= 0) tk_push(p, g_mis_tr); else tk_text(p, tok, "[TOOL_RESULTS]");
            cJSON *obj = cJSON_CreateObject();
            cJSON *parsed = server_json_parse(res[i]);
            if (parsed) cJSON_AddItemToObject(obj, "content", parsed);
            else cJSON_AddStringToObject(obj, "content", res[i]);
            char *js = cJSON_PrintUnformatted(obj);
            cJSON_Delete(obj);
            if (js) { tk_text(p, tok, js); free(js); }
            if (g_mis_tr_end >= 0) tk_push(p, g_mis_tr_end); else tk_text(p, tok, "[/TOOL_RESULTS]");
        }
        return;
    }
    if (g_tools_json) {   /* Llama 3.1+: one ipython turn per answer, the answer as a JSON string */
        for (int i = 0; i < n; i++) {
            turn_start(p, tok, "ipython");
            cJSON *sv = cJSON_CreateString(res[i]); Sb v = {0}; json_py(&v, sv, 0, 0); cJSON_Delete(sv);
            tk_text(p, tok, v.s ? v.s : ""); free(v.s);
            turn_end(p, tok);
        }
        return;
    }
    if (g_kind == CHAT_KIND_GEMMA4) {
        turn_start(p, tok, "user");
        for (int i = 0; i < n; i++) {
            if (i) tk_text(p, tok, "\n");
            if (SP.tr >= 0) tk_push(p, SP.tr); else tk_text(p, tok, "<tool_response>");
            tk_text(p, tok, "\n");
            tk_text(p, tok, res[i]);
            tk_text(p, tok, "\n");
            if (SP.tr_end >= 0) tk_push(p, SP.tr_end); else tk_text(p, tok, "</tool_response>");
        }
        turn_end(p, tok);
        return;
    }
    if (family == FAMILY_QWEN4) {
        for (int i = 0; i < n; i++) {
            turn_start(p, tok, "tool");
            tk_text(p, tok, res[i]);
            tk_text(p, tok, "\n");
            tk_push(p, SP.im_end); tk_text(p, tok, "\n");
        }
        return;
    }
    turn_start(p, tok, "user");
    for (int i = 0; i < n; i++) {
        if (i) tk_text(p, tok, "\n");
        tk_push(p, SP.tr);
        size_t len = strlen(res[i]);
        char *body = (char *)malloc(len + 3);
        body[0] = '\n'; memcpy(body + 1, res[i], len); body[len + 1] = '\n'; body[len + 2] = 0;
        tk_text(p, tok, body);
        free(body);
        tk_push(p, SP.tr_end);
    }
    tk_push(p, SP.im_end); tk_text(p, tok, "\n");
}
static void add_tool_results(Toks *p, const Tokenizer *tok, char **res, int n, int family) { tool_results_tokens(p, tok, res, n, family, 1); }
static char *tools_system_text(Tools *tools, const char *system) {
    char *tp = tools_prompt(tools);
    const char *a = system; while (*a == ' ' || *a == '\t' || *a == '\n' || *a == '\r') a++;
    size_t sn = strlen(a);
    while (sn && (a[sn - 1] == ' ' || a[sn - 1] == '\t' || a[sn - 1] == '\n' || a[sn - 1] == '\r')) sn--;
    size_t n = strlen(tp) + sn + 64;
    char *t = (char *)malloc(n);
    snprintf(t, n, "<|im_start|>system\n%s%s%.*s<|im_end|>\n", tp, sn ? "\n\n" : "", (int)sn, a);
    free(tp);
    return t;
}
/* The system turn(s) with the tool descriptions, token for token as the model's own encoder
   writes them. Qwen3.5: one system turn, the tools then the user's system prompt. Qwen4: the
   reasoning-effort instruction and the tools share the first system turn, and the user's
   system prompt is a second turn. The tool JSON stays plain text: a description cannot
   inject the template's words (Qwen4's encoder keeps it data). */
/* MiniCPM5: the tool descriptions and the usage guidelines, as its chat template writes them (after the system prompt, in the same system turn) */
static void tools_system_tokens_xml(Toks *t, const Tokenizer *tok, Tools *tools, const char *system) {
    Sb b = {0};
    sb_add(&b, "<|im_start|>system\n");
    if (system[0]) { sb_add(&b, system); sb_add(&b, "\n\n"); }
    sb_add(&b, "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for (int i = 0; i < tools_count(tools); i++) { char *j = tools_json(tools, i); sb_add(&b, "\n"); sb_add(&b, j); free(j); }
    sb_add(&b, "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
               "- When calling a function, return an XML object within <function ... </function> using:\n"
               "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
               "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param><|im_end|>\n");
    if ((g_chat_flags & CHAT_BOS) && g_chat_bos >= 0) tk_push(t, g_chat_bos);
    tk_chat(t, tok, b.s);
    free(b.s);
}
/* Llama 3.1+: "Environment: ipython" in the system header, and the tool list (json.dumps indent 4) in front of the first question */
static void chat_start(Toks *p, const Tokenizer *tok, int family, const char *system, const char *effort_msg);
static void tools_system_tokens_json(Toks *t, const Tokenizer *tok, Tools *tools, const char *system) {
    g_env_ipython = 1; chat_start(t, tok, FAMILY_LLAMA, system, ""); g_env_ipython = 0;
    Sb b = {0};
    sb_add(&b, "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n"
               "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n");
    for (int i = 0; i < tools_count(tools); i++) {
        char *j = tools_json(tools, i);
        cJSON *d = server_json_parse(j);
        if (d) json_py(&b, d, 4, 0);
        cJSON_Delete(d); free(j);
        sb_add(&b, "\n\n");
    }
    free(g_tools_hold); g_tools_hold = b.s;
}
static void tools_system_tokens(Toks *t, const Tokenizer *tok, Tools *tools, const char *system, int family, const char *effort_msg) {
    if (g_tool_fmt == TOOL_FMT_MISTRAL) {
        chat_start(t, tok, family, system, effort_msg);
        if (g_mis_at >= 0) tk_push(t, g_mis_at); else tk_text(t, tok, "[AVAILABLE_TOOLS]");
        tk_text(t, tok, "[");
        for (int i = 0; i < tools_count(tools); i++) {
            if (i) tk_text(t, tok, ", ");
            char *j = tools_json(tools, i);
            tk_text(t, tok, "{\"type\": \"function\", \"function\": ");
            tk_text(t, tok, j ? j : "{}");
            tk_text(t, tok, "}");
            free(j);
        }
        tk_text(t, tok, "]");
        if (g_mis_at_end >= 0) tk_push(t, g_mis_at_end); else tk_text(t, tok, "[/AVAILABLE_TOOLS]");
        return;
    }
    if (g_tools_xml) { tools_system_tokens_xml(t, tok, tools, system); return; }
    if (g_tools_json) { tools_system_tokens_json(t, tok, tools, system); return; }
    if (g_kind == CHAT_KIND_GEMMA4) {
        tk_push(t, g_bos_id);
        turn_start(t, tok, "system");
        if (g_gemma_think) { tk_push(t, tok_special(tok, "<|think|>")); tk_text(t, tok, "\n"); }
        tk_text(t, tok, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < tools_count(tools); i++) {
            char *j = tools_json(tools, i);
            tk_text(t, tok, j);
            free(j);
            tk_text(t, tok, "\n");
        }
        tk_text(t, tok, "</tools>\n\nFor each function call, return a call within ");
        if (SP.tc >= 0 && SP.tc_end >= 0) {
            tk_push(t, SP.tc); tk_text(t, tok, " ... "); tk_push(t, SP.tc_end);
        } else {
            tk_text(t, tok, "<tool_call> ... </tool_call>");
        }
        tk_text(t, tok, " using exactly this format:\n");
        if (SP.tc >= 0 && SP.tc_end >= 0) tk_push(t, SP.tc); else tk_text(t, tok, "<tool_call>");
        tk_text(t, tok, "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        if (SP.tc >= 0 && SP.tc_end >= 0) tk_push(t, SP.tc_end); else tk_text(t, tok, "</tool_call>");
        if (system[0]) { tk_text(t, tok, "\n\n"); tk_content(t, tok, system); }
        turn_end(t, tok);
        return;
    }
    if (family != FAMILY_QWEN4) {
        char *text = tools_system_text(tools, system);
        tk_chat(t, tok, text);
        free(text);
        return;
    }
    turn_start(t, tok, "system");
    tk_text(t, tok, effort_msg);
    tk_text(t, tok, "\n\n");
    tk_chat(t, tok, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (int i = 0; i < tools_count(tools); i++) {
        char *j = tools_json(tools, i);
        tk_text(t, tok, j);
        free(j);
        tk_text(t, tok, "\n");
    }
    tk_chat(t, tok, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    tk_push(t, SP.tc); tk_text(t, tok, "\n");
    tk_text(t, tok, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    tk_push(t, SP.tc_end);
    turn_end(t, tok);
    if (system[0]) { turn_start(t, tok, "system"); tk_text(t, tok, system); turn_end(t, tok); }
}
/* the start of a conversation without tools: <s> (MiniCPM5), the effort turn (Qwen4), the system turn */
static void chat_start(Toks *p, const Tokenizer *tok, int family, const char *system, const char *effort_msg) {
    if (family == FAMILY_LLAMA && g_kind == CHAT_KIND_GEMMA4) {   /* <bos>, then a system turn if there is a system prompt or thinking is on: <|turn>system\n<|think|>\nsystem<turn|>\n */
        tk_push(p, g_bos_id);
        if (system[0] || g_gemma_think) {
            turn_start(p, tok, "system");
            if (g_gemma_think) { tk_push(p, tok_special(tok, "<|think|>")); tk_text(p, tok, "\n"); }
            tk_content(p, tok, system);
            turn_end(p, tok);
        }
        return;
    }
    if (family == FAMILY_LLAMA && g_kind) {
        g_sys_hold = system[0] ? system : NULL;
        if (g_kind == CHAT_KIND_MISTRAL3 || g_kind == CHAT_KIND_MISTRAL1) tk_push(p, g_bos_id);   /* once; Llama 2 starts every question with it */
        if (g_kind == CHAT_KIND_TEKKEN) {
            g_sys_hold = NULL;
            g_tek_first_user = 1;
            if (g_bos_id >= 0) tk_push(p, g_bos_id);
            if (system[0] && g_tek_sys >= 0 && g_tek_sys_end >= 0) {
                turn_start(p, tok, "system");
                tk_text(p, tok, system);
                turn_end(p, tok);
            }
            return;
        }
        if (g_kind == CHAT_KIND_PHI3) {
            g_sys_hold = NULL;
            if (g_si_effort && g_phi_sys >= 0) {
                const char *eff = (effort_msg && strncmp(effort_msg, "Reasoning effort:", 17) == 0)
                                  ? effort_msg : "Reasoning effort: medium";
                turn_start(p, tok, "system");
                if (!system[0]) {
                    tk_content(p, tok, eff);
                } else if (strstr(system, "Reasoning effort:") || strstr(system, "reasoning effort:")) {
                    tk_content(p, tok, system);
                } else {
                    tk_content(p, tok, eff);
                    tk_text(p, tok, "\n");
                    tk_content(p, tok, system);
                }
                turn_end(p, tok);
            } else if (system[0] && g_phi_sys >= 0) {
                turn_start(p, tok, "system"); tk_content(p, tok, system); turn_end(p, tok);
            }
            return;
        }
        if (g_kind == CHAT_KIND_MUSE) {
            g_sys_hold = NULL;
            if (g_bos_id >= 0) tk_push(p, g_bos_id);
            turn_start(p, tok, "system");
            tk_text(p, tok, "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
            if (system[0]) { tk_text(p, tok, system); tk_text(p, tok, "\n\n"); }
            const char *strength = "32";
            if (effort_msg && strstr(effort_msg, "low")) strength = "8";
            else if (effort_msg && strstr(effort_msg, "high")) strength = "256";
            if (!strstr(system, "Reasoning strength:") && !strstr(system, "reasoning strength:")) {
                tk_text(p, tok, "Reasoning strength: "); tk_text(p, tok, strength); tk_text(p, tok, ".\n\n");
            }
            tk_text(p, tok, "# Valid recipients: \"self\", \"commentary\", \"user\".");
            turn_end(p, tok);
            return;
        }
        if (g_kind == CHAT_KIND_BITNET) {
            g_sys_hold = NULL;
            if (g_bos_id >= 0) tk_push(p, g_bos_id);
            const char *bsys = system[0] ? system : "You are a helpful AI assistant.";
            turn_start(p, tok, "system");
            tk_content(p, tok, bsys);
            turn_end(p, tok);
            return;
        }
        if (g_kind == CHAT_KIND_ZEPHYR && system[0]) { g_sys_hold = NULL; turn_start(p, tok, "system"); tk_text(p, tok, system); turn_end(p, tok); }
        return;
    }
    if (family == FAMILY_LLAMA) {
        if ((g_chat_flags & CHAT_BOS) && g_chat_bos >= 0) tk_push(p, g_chat_bos);
        if (!system[0] && g_default_system) system = g_default_system;
        if (g_llama3 && (g_chat_flags & CHAT_PREAMBLE)) {   /* Llama 3.1+: a system header with the knowledge cut-off and the date, always */
            char date[32] = "26 Jul 2024";
            if (g_chat_flags & CHAT_DATE_NOW) { time_t now = time(NULL); strftime(date, sizeof date, "%d %b %Y", localtime(&now)); }
            turn_start(p, tok, "system");
            if (g_env_ipython) tk_text(p, tok, "Environment: ipython\n");
            tk_text(p, tok, "Cutting Knowledge Date: December 2023\nToday Date: "); tk_text(p, tok, date); tk_text(p, tok, "\n\n");
            tk_content(p, tok, system);
            turn_end(p, tok);
        } else if (system[0]) { turn_start(p, tok, "system"); tk_content(p, tok, system); turn_end(p, tok); }
        return;
    }
    if (family == FAMILY_MINICPM5) {   /* MiniCPM5's template starts every conversation with <s> */
        int bos = tok_special(tok, "<s>");
        if (bos >= 0) tk_push(p, bos);
    }
    if (family == FAMILY_QWEN4) { turn_start(p, tok, "system"); tk_text(p, tok, effort_msg); turn_end(p, tok); }
    if (system[0]) { turn_start(p, tok, "system"); tk_text(p, tok, system); turn_end(p, tok); }
}
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ULL; }
    return h;
}
/* Puts the system turn with the tool descriptions into the model: from the saved state when
   the same model, tools and system prompt were used before (reading them takes a while). */
static int tools_system_scoped(Model *m, const Settings *s, Tools *tools, const char *state_path, const char *effort_msg) {
    const Tokenizer *tok = model_tokenizer(m);
    Toks t = {0};
    tools_system_tokens(&t, tok, tools, s->system, model_cfg(m, C_FAMILY), effort_msg);
    uint64_t key = fnv(0xcbf29ce484222325ULL, t.v, sizeof(int) * (size_t)t.n);
    key = fnv(key, &s->batch, sizeof s->batch);
    if (model_cvec_layers(m)) {   /* the control vector changes the saved state */
        key = fnv(key, s->control_vector, strlen(s->control_vector));
        key = fnv(key, &s->control_vector_scale, sizeof s->control_vector_scale);
        key = fnv(key, s->control_vector_mode, strlen(s->control_vector_mode));
        key = fnv(key, s->control_vector_layers, strlen(s->control_vector_layers));
    }
    FILE *f = fopen_utf8(s->model, "rb");   /* which model: its size and bytes from all over it */
    if (f) {
        fseek(f, 0, SEEK_END); long long size = tell64(f); fclose(f);
        key = fnv(key, &size, sizeof size);
        const uint8_t *base = model_file_base(m);
        for (int i = 1; i <= 64 && size > 4096; i++) key = fnv(key, base + (size - 64) / 65 * i, 64);
    }
    int nt = tools_count(tools), use_cache = s->tool_cache && state_path[0] && (model_session_caps(m)&SESSION_DISK);
    double t0 = now_sec();
    if (use_cache && !model_state_load(m, state_path, key)) {
        if (gen_stopped()) { free(t.v); model_reset(m); return -1; }
        if (!s->quiet) fprintf(stderr, GRAY "[tools: %d, described in %d tokens; loaded from the saved state in %.1f s]" RESET "\n",
                               nt, t.n, now_sec() - t0);
        free(t.v);
        return 0;
    }
    model_reset(m);
    fprintf(stderr, GRAY "[tools: %d, described in %d tokens; reading them%s...]" RESET "\n", nt, t.n,
            use_cache ? " (only this once: the result is saved)" : "");
    int rc = t.n + 64 >= model_ctx(m) ? -1 : model_prefill_mm(m, t.v, t.n, NULL, NULL, NULL, NULL, request_stop, NULL);
    if (rc == MODEL_KV_IO_ERROR) {
        fprintf(stderr, "[tools: %s]\n", kv_io_error);
        free(t.v);
        return rc;
    }
    if (rc || gen_stopped()) {
        if (gen_stopped()) { free(t.v); model_reset(m); return -1; }
        fprintf(stderr, "[tools: the tool descriptions do not fit in the context (%d tokens); raise 'context' or use fewer tools]\n", model_ctx(m));
        free(t.v);
        return -1;
    }
    free(t.v);
    if (!s->quiet) fprintf(stderr, GRAY "[tools: read in %.1f s]" RESET "\n", now_sec() - t0);
    if (!gen_stopped() && use_cache && model_state_save(m, state_path, key))
        fprintf(stderr, "[tools: could not save the state to %s]\n", state_path);
    return 0;
}
static int tools_system(Model *m, const Settings *s, Tools *tools, const char *path, const char *effort) {
    cli_begin();   /* this preparatory prefill precedes the first question */
    int r = tools_system_scoped(m, s, tools, path, effort);
    cli_end();
    return r;
}
/* Runs the calls of the last answer (asking first, unless allowed) and adds their answers. */
static void tool_round(const Settings *s, Tools *tools, CallState *cs, Toks *p, const Tokenizer *tok, int *used, uint8_t *always) {
    char *res[16];
    for (int i = 0; i < cs->ncalls; i++) {
        if (gen_stopped()) { for (int j=0; j<i; ++j) free(res[j]); return; }
        ToolCall c;
        int failed = 0;
        int parsed = tools_parse(tools, cs->calls[i], &c);
        if (parsed) cli_delivery.d.incomplete_tool = 1;
        else {
            ++cli_delivery.d.tools;  /* handed to local tool policy, not necessarily executed */
            grammar_valid(cs, i);
            if (cli_latency.lookup && cli_latency_tool < 0)
                cli_latency_tool = now_sec() - cli_latency_start;
        }
        if (parsed) {
            res[i] = str_dup(c.error);
            fprintf(stderr, GRAY "[the tool call was not understood: %s]" RESET "\n", c.error);
        } else if (*used >= s->tool_max_calls) {
            char t[200];
            snprintf(t, sizeof t, "Not run: the limit of %d tool calls per message was reached. Answer with what you have.", s->tool_max_calls);
            res[i] = str_dup(t);
            fprintf(stderr, GRAY "[tool call not run: tool_max_calls = %d reached]" RESET "\n", s->tool_max_calls);
        } else {
            char *sum = tools_summary(tools, &c, 300);
            int ok = !strcmp(s->tool_approval, "allow") || tools_always_allowed(tools, c.tool) || always[c.tool];
            if (!ok) {
                char ans[256];
                fprintf(stderr, "\nRun " CYAN "%s" RESET "?  [y]es / [n]o / [a]lways for %s: ", sum, tools_name(tools, c.tool));
                out_flush();
                if (read_line_utf8(ans, sizeof ans) >= 0) {
                    char a0 = (char)tolower((unsigned char)ans[0]);
                    ok = a0 == 'y' || a0 == 'a';
                    if (a0 == 'a') always[c.tool] = 1;
                } else fprintf(stderr, "\n");
            }
            if (ok && !gen_stopped()) {
                fprintf(stderr, GRAY "[running %s]" RESET "\n", sum);
                double t0 = now_sec();
                res[i] = tools_run(tools, &c, &failed);
                size_t n = strlen(res[i]), k = n < 300 ? n : 300;
                while (k < n && ((unsigned char)res[i][k] >> 6) == 2) k++;
                fprintf(stderr, GRAY "[%s%s: %zu bytes in %.1f s]\n%.*s%s" RESET "\n", tools_name(tools, c.tool), failed ? " failed" : "",
                        n, now_sec() - t0, (int)k, res[i], k < n ? " ..." : "");
            } else {
                res[i] = str_dup("The user did not allow this tool call.");
                fprintf(stderr, GRAY "[not run]" RESET "\n");
            }
            (*used)++;
            free(sum);
        }
        tools_call_free(&c);
    }
    add_tool_results(p, tok, res, cs->ncalls, model_cfg(cs->m, C_FAMILY));
    for (int i = 0; i < cs->ncalls; i++) free(res[i]);
}

static void cli_delivery_report(const Model *m, const Settings *s, const CallState *cs, int stop) {
    grammar_report(cs, stop >= 0 && !(cli_delivery.utf.interrupted & (1 << 2)), g_gt.start, "cli-turn");
    if (!g_print_ids && (!s->quiet || cli_latency.lookup)) {
        ChatDelivery *d = &cli_delivery.d;
        d->end = stop == GEN_CANCELLED ? CHAT_END_CANCELLED :
                 stop < 0 && g_gt.end != CHAT_END_CONTEXT ? CHAT_END_ERROR : g_gt.end;
        d->interrupted_utf8 = cli_delivery.utf.interrupted;
        d->incomplete_tool |= g_gt.partial_tool || (stop >= 0 && cs && cs->ncalls > d->tools);
        int bare = cs ? cs->bare : 0;
        int bare_observed = d->tools || d->incomplete_tool;
        /* The Llama parser tentatively treats any leading object as a call. Keep
           ordinary JSON unless the recognized wire prefix identifies a call. */
        if (bare == 3 && !d->tools) {
            const char *t = cli_delivery.text; size_t n = cli_delivery.n;
            while (n && delivery_ws((unsigned char)*t)) { ++t; --n; }
            bare_observed = (n >= 7 && !memcmp(t, "{\"name\"", 7)) ||
                            (n >= 19 && !memcmp(t, "{\"type\": \"function\"", 19));
        }
        if (bare == 3 && !bare_observed && !d->tools) d->incomplete_tool = 0;
        size_t text_n = delivery_text_end(cli_delivery.text, cli_delivery.n, bare, bare_observed);
        if (cli_delivery.capture && !cli_delivery.lost) d->visible = delivery_visible(cli_delivery.text, text_n);
        d->json = g_observe_json && cli_delivery.lost ? CHAT_JSON_UNKNOWN :
                  delivery_json(cli_delivery.text, text_n, g_observe_json);
        delivery_finish(d);
        if (stop < 0 && stop != GEN_CANCELLED) { d->outcome = CHAT_OUTPUT_ERROR; d->useful = 0; }
        if (!s->quiet) fprintf(stderr, "[completion: %s | terminal %s | useful %s | visible %d | reasoning %d | valid tools %d | incomplete tool %d | interrupted UTF-8 %d | JSON %s]\n",
                chat_output_name(d->outcome), chat_end_name(d->end), d->useful ? "yes" : "no",
                d->visible, d->reasoning, d->tools, d->incomplete_tool, !!d->interrupted_utf8, chat_json_name(d->json));
    }
    if (cli_latency.lookup) {
        if (cli_latency.lookup != OBS_UNKNOWN_SCOPE && latency_file_stamp(m) != latency_runtime.file_stamp)
            cli_latency.lookup = OBS_UNKNOWN_SCOPE;
        cli_latency.committed = g_gt.n_gen;
        chat_latency_finish(&cli_latency, &cli_delivery.d, stop < 0, g_gt.prefill_s, -1,
                            g_gt.decode_s, cli_latency_answer, cli_latency_tool);
        latency_text(&cli_latency);
        memset(&cli_latency, 0, sizeof cli_latency);
    }
    free(cli_delivery.text);
    cli_delivery.text = NULL;
}

/* ================================================================ server engine (--serve)
   server.c turns HTTP requests into a ChatRequest; this part renders the conversation into tokens with the model's chat template,
   reuses what the model has already read (prefix cache), generates, and splits the words into thinking, answer and tool calls. */
#define SRV_SHARED_CAP (UINT64_C(256) * 1024 * 1024)
#define SRV_IMG_CACHE 4
#define SRV_RADIX_NODES 32
#define SRV_RADIX_BLOCK 256
#define SRV_RADIX_DEFAULT_MB 512
typedef struct { char *key; int *tok; int n, prefix, route; size_t bytes; } Span;
typedef struct { const unsigned char *key; int route; } SrvScope;
typedef struct { unsigned char key[CHAT_CACHE_SCOPE_BYTES]; int route; } SrvScopeKey;
typedef struct { uint64_t hash; int rows, cols, n; float *emb; uint64_t last; } SrvImgCache;
typedef struct { int at; uint64_t hash; } SrvImgTag;
typedef struct { int *tok; int n; uint64_t last; ModelSnap *snap; uint64_t pfx; int pfx_n; SrvScopeKey scope; SrvImgTag imgs[16]; int nimgs; } SrvSlot;
typedef struct {
    int *tok; int n; uint64_t pfx64;
    uint64_t *blk_hash; int n_blks; /* Wave C3.2: chained 256-token content-hashed blocks */
    ModelSnap *snap; uint64_t bytes, last_hit;
    int hits, is_branch;
    SrvImgTag imgs[16]; int nimgs;
} SrvRadixNode;
typedef struct {
    Model *m; TextRuntime *text_rt; Vision *vis; Settings base; int family, tools_ok, ink, decide_max_state;
    char effort_default[16];
    float *logits; SpecStats st;
    int *live; int nlive, caplive;                       /* the tokens the model has read (its state is exactly these) */
    SrvImgTag live_img[16]; int nlive_img;               /* (at, hash) tags for images resident in live KV */
    SrvImgCache img_cache[SRV_IMG_CACHE]; uint64_t img_clock;
    ModelSnap *ckpt; int *ckpt_tok; int ckpt_n;          /* a snapshot after the system prompt / tool descriptions */
    int max_slots, cur_slot, prefix_cache; uint64_t srv_clock;
    SrvScopeKey ckpt_scope;
    SrvSlot *slots;
    SrvRadixNode radix[SRV_RADIX_NODES];                 /* M6.2: SGLang-style multi-branch Radix KV prefix cache */
    uint64_t radix_bytes;
    long radix_hits, radix_branches;
    Span spans[SRV_SPANS]; int span_next;                /* what the model wrote for earlier answers (see srv_key) */
    long served;
    double ema_prefill_tps;
    double ema_restore_mbps;
    char model_id[1100];
    char ini_path[1100];
    SpeechSession *asr_sess, *tts_sess;
    char asr_path[1024], asr_lang[32], tts_path[1024];
    Model *embed_m;
    char embed_loaded_path[1024];
    struct SrvContBatch *cb;
} Srv;

/* ---- Wave C1.1: Thread-local HTTP request grammar bridge (avoids modifying protected src/server.h) */
typedef struct {
    char *gbnf;
    char *schema;
    int json_obj;
    int active;
} SrvReqGrammar;

#if defined(_MSC_VER)
static __declspec(thread) SrvReqGrammar g_tls_req_gram;
#else
static _Thread_local SrvReqGrammar g_tls_req_gram;
#endif

void vkllm_srv_set_req_grammar(const char *gbnf_src, const char *schema_json, int json_obj) {
    free(g_tls_req_gram.gbnf); g_tls_req_gram.gbnf = NULL;
    free(g_tls_req_gram.schema); g_tls_req_gram.schema = NULL;
    g_tls_req_gram.json_obj = 0;
    g_tls_req_gram.active = 0;
    if (gbnf_src && gbnf_src[0]) {
        g_tls_req_gram.gbnf = str_dup(gbnf_src);
        g_tls_req_gram.active = 1;
    } else if (schema_json && schema_json[0]) {
        g_tls_req_gram.schema = str_dup(schema_json);
        g_tls_req_gram.active = 1;
    } else if (json_obj) {
        g_tls_req_gram.json_obj = 1;
        g_tls_req_gram.active = 1;
    }
}

static GbnfGrammar *srv_compile_req_grammar(const char *gbnf_src, const char *schema_json, int json_obj,
                                            char *err, size_t err_cap) {
    if (gbnf_src && gbnf_src[0]) return gbnf_compile(gbnf_src, err, err_cap);
    if (schema_json && schema_json[0]) {
        server_json_enter();
        cJSON *sc = cJSON_Parse(schema_json);
        server_json_leave();
        if (!sc) {
            if (err && err_cap) snprintf(err, err_cap, "JSON Schema is not valid JSON");
            return NULL;
        }
        GbnfGrammar *g = gbnf_compile_json_schema(sc, err, err_cap);
        cJSON_Delete(sc);
        return g;
    }
    if (json_obj) return gbnf_compile_json_object(err, err_cap);
    return NULL;
}

int vkllm_srv_validate_grammar(const char *gbnf_src, const char *schema_json, int json_obj,
                               char *err, size_t err_cap) {
    if ((!gbnf_src || !gbnf_src[0]) && (!schema_json || !schema_json[0]) && !json_obj) return 0;
    GbnfGrammar *g = srv_compile_req_grammar(gbnf_src, schema_json, json_obj, err, err_cap);
    if (!g) return -1;
    gbnf_grammar_free(g);
    return 0;
}

static int srv_path_equal(const char *a, const char *b);
static void srv_discard_live(Srv *S);
static void srv_stem(const char *path, char *out, size_t cap);

/* ---- Wave C1.3: Co-resident /v1/embeddings engine (called by src/server.c via extern) */
static char *srv_b64_encode_bytes(const uint8_t *src, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t out_len = ((len + 2) / 3) * 4;
    char *out = (char *)malloc(out_len + 1);
    if (!out) return NULL;
    size_t w = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)src[i] << 16);
        if (i + 1 < len) v |= ((uint32_t)src[i + 1] << 8);
        if (i + 2 < len) v |= (uint32_t)src[i + 2];
        out[w++] = tbl[(v >> 18) & 63];
        out[w++] = tbl[(v >> 12) & 63];
        out[w++] = (i + 1 < len) ? tbl[(v >> 6) & 63] : '=';
        out[w++] = (i + 2 < len) ? tbl[v & 63] : '=';
    }
    out[w] = 0;
    return out;
}

static Model *srv_get_embed_model(Srv *S, int *is_dedicated, char *model_name, size_t name_cap,
                                  char *err, size_t err_cap) {
    *is_dedicated = 0;
    const char *ep = S->base.embed_model;
    if (ep && ep[0] && !srv_path_equal(ep, S->base.model)) {
        if (S->embed_m && !srv_path_equal(ep, S->embed_loaded_path)) {
            model_free(S->embed_m);
            S->embed_m = NULL;
            S->embed_loaded_path[0] = 0;
        }
        if (!S->embed_m) {
            ModelOptions eo = {0};
            eo.ctx_len = S->base.context > 8192 ? 8192 : (S->base.context < 512 ? 512 : S->base.context);
            eo.batch = 256;
            eo.preload = 1;
            eo.repack = 1;
            eo.gpu_layers = -1;
            eo.gpu_device = S->base.gpu_device;
            eo.gpu_head = 0;
            eo.kv_type = KV_F16;
            eo.ram_budget = S->base.ram_budget;
            S->embed_m = model_load(ep, &eo);
            if (!S->embed_m) {
                /* Co-resident fallback: keep chat model's VRAM untouched by loading embedder on CPU */
                eo.gpu_layers = 0;
                S->embed_m = model_load(ep, &eo);
            }
            if (!S->embed_m) {
                snprintf(err, err_cap, "cannot load co-resident embed_model '%s'", ep);
                return NULL;
            }
            snprintf(S->embed_loaded_path, sizeof S->embed_loaded_path, "%s", ep);
        }
        *is_dedicated = 1;
        srv_stem(ep, model_name, name_cap);
        return S->embed_m;
    }
    if (S->m) {
        snprintf(model_name, name_cap, "%s", S->model_id);
        return S->m;
    }
    snprintf(err, err_cap, "no embedding-capable model loaded: pass --embed-model <file.vklm|file.gguf> to serve /v1/embeddings alongside this runtime");
    return NULL;
}

static int srv_embed_tokenize_item(const Tokenizer *tok, const cJSON *item, Toks *out, char *err, size_t err_cap) {
    out->n = 0;
    if (cJSON_IsString(item) && item->valuestring) {
        if (g_bos_id >= 0 && (g_chat_flags & CHAT_RAW_BOS)) tk_push(out, g_bos_id);
        tk_text_n(out, tok, item->valuestring, strlen(item->valuestring));
        if (out->n == 0) tk_push(out, g_bos_id >= 0 ? g_bos_id : 0);
        return 0;
    }
    if (cJSON_IsArray(item) && cJSON_GetArraySize(item) > 0) {
        for (const cJSON *t = item->child; t; t = t->next) {
            if (!cJSON_IsNumber(t)) { snprintf(err, err_cap, "token array input must contain integers"); return -1; }
            int id = (int)t->valuedouble;
            if (id < 0 || id >= tok->n_vocab) { snprintf(err, err_cap, "token id %d out of range", id); return -1; }
            tk_push(out, id);
        }
        return 0;
    }
    snprintf(err, err_cap, "'input' items must be strings or non-empty integer token arrays");
    return -1;
}

char *vkllm_srv_embeddings(void *user, const cJSON *body, int (*alive)(void *), void *client, int *status) {
    Srv *S = (Srv *)user;
    *status = 200;
    if (!S || !cJSON_IsObject(body)) { *status = 400; return NULL; }
    const cJSON *inp = cJSON_GetObjectItemCaseSensitive(body, "input");
    if (!inp) { *status = 400; return NULL; }

    /* Normalize input into an array of items (string | int-array) */
    const cJSON *items[256];
    int n_items = 0;
    if (cJSON_IsString(inp)) {
        items[n_items++] = inp;
    } else if (cJSON_IsArray(inp)) {
        int sz = cJSON_GetArraySize(inp);
        if (sz <= 0) { *status = 400; return NULL; }
        if (cJSON_IsNumber(inp->child)) {
            items[n_items++] = inp; /* single token-id array */
        } else {
            if (sz > 256) sz = 256;
            for (const cJSON *it = inp->child; it && n_items < sz; it = it->next) items[n_items++] = it;
        }
    } else {
        *status = 400;
        return NULL;
    }

    const cJSON *ef = cJSON_GetObjectItemCaseSensitive(body, "encoding_format");
    int as_b64 = (cJSON_IsString(ef) && ef->valuestring && !strcmp(ef->valuestring, "base64"));
    const cJSON *jpool = cJSON_GetObjectItemCaseSensitive(body, "pooling");
    int pool_last = (cJSON_IsString(jpool) && jpool->valuestring &&
                     (!strcmp(jpool->valuestring, "last") || !strcmp(jpool->valuestring, "eos")));
    const cJSON *jnorm = cJSON_GetObjectItemCaseSensitive(body, "normalize");
    int do_norm = !(jnorm && cJSON_IsFalse(jnorm));
    const cJSON *jdim = cJSON_GetObjectItemCaseSensitive(body, "dimensions");
    int req_dims = cJSON_IsNumber(jdim) ? (int)jdim->valuedouble : 0;

    int is_dedicated = 0;
    char mname[256] = "", err[256] = "";
    Model *em = srv_get_embed_model(S, &is_dedicated, mname, sizeof mname, err, sizeof err);
    if (!em) {
        *status = 400;
        cJSON *er = cJSON_CreateObject(), *eo = cJSON_CreateObject();
        cJSON_AddStringToObject(eo, "message", err);
        cJSON_AddStringToObject(eo, "type", "invalid_request_error");
        cJSON_AddItemToObject(er, "error", eo);
        char *js = cJSON_PrintUnformatted(er); cJSON_Delete(er);
        return js;
    }

    int D = model_cfg(em, C_HIDDEN);
    int ctx = model_ctx(em);
    int B = is_dedicated ? 256 : (S->base.batch > 0 && S->base.batch <= 512 ? S->base.batch : 64);
    if (B > ctx) B = ctx;
    int out_dim = (req_dims > 0 && req_dims < D) ? req_dims : D;
    const Tokenizer *tok = model_tokenizer(em);

    float *chunk_h = (float *)malloc(sizeof(float) * (size_t)B * (size_t)D);
    double *accum = (double *)malloc(sizeof(double) * (size_t)D);
    float *vec = (float *)malloc(sizeof(float) * (size_t)out_dim);
    if (!chunk_h || !accum || !vec) {
        free(chunk_h); free(accum); free(vec);
        *status = 500;
        return NULL;
    }

    cJSON *data = cJSON_CreateArray();
    Toks tks = {0};
    int total_toks = 0;
    int failed = 0;

    for (int idx = 0; idx < n_items; idx++) {
        if (alive && !alive(client)) { *status = 499; failed = 1; break; }
        if (srv_embed_tokenize_item(tok, items[idx], &tks, err, sizeof err) != 0) {
            *status = 400; failed = 1; break;
        }
        if (tks.n >= ctx) {
            snprintf(err, sizeof err, "embedding input %d has %d tokens, exceeding context %d", idx, tks.n, ctx);
            *status = 400; failed = 1; break;
        }
        total_toks += tks.n;
        if (!is_dedicated) srv_discard_live(S);
        else model_reset(em);

        memset(accum, 0, sizeof(double) * (size_t)D);
        for (int pos = 0; pos < tks.n; pos += B) {
            if (alive && !alive(client)) { *status = 499; failed = 1; break; }
            int n = tks.n - pos;
            if (n > B) n = B;
            int is_last_chunk = (pos + n == tks.n);
            int flags = pool_last ? (is_last_chunk ? FWD_HIDDEN : 0) : (FWD_HIDDEN | FWD_ALL_LOGITS);
            float *out_ptr = flags ? chunk_h : NULL;
            if (model_forward(em, tks.v + pos, n, out_ptr, flags) != 0) {
                snprintf(err, sizeof err, "embedding forward pass failed");
                *status = 500; failed = 1; break;
            }
            if (!pool_last) {
                for (int r = 0; r < n; r++) {
                    const float *row = chunk_h + (size_t)r * (size_t)D;
                    for (int j = 0; j < D; j++) accum[j] += (double)row[j];
                }
            } else if (is_last_chunk) {
                for (int j = 0; j < D; j++) accum[j] = (double)chunk_h[j];
            }
        }
        model_reset(em);
        if (failed) break;

        double inv_cnt = pool_last ? 1.0 : (1.0 / (double)tks.n);
        double norm2 = 0.0;
        for (int j = 0; j < out_dim; j++) {
            double v = accum[j] * inv_cnt;
            vec[j] = (float)v;
            norm2 += v * v;
        }
        if (do_norm) {
            double inv_n = 1.0 / sqrt(norm2 + 1e-24);
            for (int j = 0; j < out_dim; j++) vec[j] = (float)((double)vec[j] * inv_n);
        }

        cJSON *entry = cJSON_CreateObject();
        cJSON_AddStringToObject(entry, "object", "embedding");
        cJSON_AddNumberToObject(entry, "index", idx);
        if (as_b64) {
            char *b64 = srv_b64_encode_bytes((const uint8_t *)vec, (size_t)out_dim * sizeof(float));
            cJSON_AddStringToObject(entry, "embedding", b64 ? b64 : "");
            free(b64);
        } else {
            cJSON *arr = cJSON_CreateFloatArray(vec, out_dim);
            cJSON_AddItemToObject(entry, "embedding", arr);
        }
        cJSON_AddItemToArray(data, entry);
    }

    free(tks.v);
    free(chunk_h);
    free(accum);
    free(vec);

    if (failed) {
        cJSON_Delete(data);
        if (*status == 499) return NULL;
        cJSON *er = cJSON_CreateObject(), *eo = cJSON_CreateObject();
        cJSON_AddStringToObject(eo, "message", err[0] ? err : "embedding request failed");
        cJSON_AddStringToObject(eo, "type", *status == 400 ? "invalid_request_error" : "server_error");
        cJSON_AddItemToObject(er, "error", eo);
        char *js = cJSON_PrintUnformatted(er); cJSON_Delete(er);
        return js;
    }

    cJSON *resp = cJSON_CreateObject();
    cJSON_AddStringToObject(resp, "object", "list");
    cJSON_AddItemToObject(resp, "data", data);
    cJSON_AddStringToObject(resp, "model", mname);
    cJSON *usage = cJSON_CreateObject();
    cJSON_AddNumberToObject(usage, "prompt_tokens", total_toks);
    cJSON_AddNumberToObject(usage, "total_tokens", total_toks);
    cJSON_AddItemToObject(resp, "usage", usage);
    char *js = cJSON_PrintUnformatted(resp);
    cJSON_Delete(resp);
    return js;
}

static void srv_img_free(Images *im) {
    if (!im) return;
    for (int i = 0; i < im->n; i++) { free(im->s[i].emb); im->s[i].emb = NULL; }
    im->n = 0;
}
static void srv_clear_img_cache(Srv *S) {
    if (!S) return;
    for (int i = 0; i < SRV_IMG_CACHE; i++) {
        free(S->img_cache[i].emb);
        memset(&S->img_cache[i], 0, sizeof S->img_cache[i]);
    }
}
static void srv_close_speech(Srv *S) {
    if (!S) return;
    if (S->asr_sess) { speech_session_close(S->asr_sess); S->asr_sess = NULL; }
    if (S->tts_sess) { speech_session_close(S->tts_sess); S->tts_sess = NULL; }
    S->asr_path[0] = 0; S->asr_lang[0] = 0; S->tts_path[0] = 0;
}
static int srv_has_images(const ChatRequest *rq) {
    if (!rq || !cJSON_IsArray(rq->messages)) return 0;
    for (const cJSON *m = rq->messages->child; m; m = m->next) {
        const cJSON *parts = cJSON_GetObjectItemCaseSensitive(m, "parts");
        if (!cJSON_IsArray(parts)) continue;
        for (const cJSON *p = parts->child; p; p = p->next) {
            const cJSON *t = cJSON_GetObjectItemCaseSensitive(p, "type");
            if (cJSON_IsString(t) && !strcmp(t->valuestring, "image")) return 1;
        }
    }
    return 0;
}
static uint64_t srv_hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * UINT64_C(1099511628211);
    return h ? h : 1;
}
static int srv_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}
static int srv_b64_decode(const char *s, uint8_t **out, size_t *out_len) {
    *out = NULL; *out_len = 0;
    if (!s || !s[0]) return -1;
    size_t slen = strlen(s);
    if (slen > (size_t)32u * 1024u * 1024u) return -1;
    size_t cap = (slen / 4) * 3 + 4;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return -1;
    size_t n = 0;
    uint32_t acc = 0;
    int bits = 0, pad = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') { pad++; continue; }
        if (pad) { free(buf); return -1; }
        int v = srv_b64_val(c);
        if (v < 0) { free(buf); return -1; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (n >= cap) { free(buf); return -1; }
            buf[n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    if (!n) { free(buf); return -1; }
    *out = buf; *out_len = n;
    return 0;
}
static int srv_encode_b64_image(Srv *S, const char *b64, float **out_emb, int *out_rows, int *out_cols,
                                uint64_t *out_hash, char *err, size_t errn) {
    *out_emb = NULL; *out_rows = 0; *out_cols = 0;
    if (!S->vis || SP.vstart < 0 || SP.img < 0 || SP.vend < 0) {
        snprintf(err, errn, "this model does not support image input (load a vision model such as Qwen3.5 / Qwen4)");
        return -1;
    }
    uint8_t *raw = NULL; size_t raw_len = 0;
    if (srv_b64_decode(b64, &raw, &raw_len) != 0) {
        snprintf(err, errn, "invalid base64 image data");
        return -1;
    }
    uint64_t h = srv_hash_bytes(raw, raw_len);
    int D = model_cfg(S->m, C_HIDDEN);
    for (int i = 0; i < SRV_IMG_CACHE; i++) {
        if (S->img_cache[i].hash == h && S->img_cache[i].emb && S->img_cache[i].n > 0) {
            size_t bytes = (size_t)S->img_cache[i].n * (size_t)D * sizeof(float);
            float *copy = (float *)malloc(bytes);
            free(raw);
            if (!copy) { snprintf(err, errn, "out of memory copying cached image embedding"); return -1; }
            memcpy(copy, S->img_cache[i].emb, bytes);
            S->img_cache[i].last = ++S->img_clock;
            *out_emb = copy; *out_rows = S->img_cache[i].rows; *out_cols = S->img_cache[i].cols;
            if (out_hash) *out_hash = h;
            return S->img_cache[i].n;
        }
    }
    float *emb = NULL; int rows = 0, cols = 0;
    int n = vision_encode_memory(S->vis, raw, raw_len, &emb, &rows, &cols, err, (int)errn);
    free(raw);
    if (n < 0 || !emb) return -1;
    int lru = 0;
    for (int i = 1; i < SRV_IMG_CACHE; i++)
        if (!S->img_cache[i].emb || S->img_cache[i].last < S->img_cache[lru].last) lru = i;
    size_t bytes = (size_t)n * (size_t)D * sizeof(float);
    float *cached = (float *)malloc(bytes);
    if (cached) {
        memcpy(cached, emb, bytes);
        free(S->img_cache[lru].emb);
        S->img_cache[lru] = (SrvImgCache){ h, rows, cols, n, cached, ++S->img_clock };
    }
    *out_emb = emb; *out_rows = rows; *out_cols = cols;
    if (out_hash) *out_hash = h;
    return n;
}

typedef struct { TextRuntime *rt; const Settings *base; int prefix_cache; } NativeServer;
static int native_count(void *user, const ChatRequest *rq, int *n);
static int native_chat(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res);
static int native_prefill_chat(NativeServer *server, const ChatRequest *rq,
                               int (*alive)(void *), void *client,
                               int *out_cached, int *out_prefilled);

/* Snapshot headers, buffers and token lists are exclusive. The model
   accounts physical reference-counted pages once, even with a candidate. */
static uint64_t pressure_snapshot(const ModelSnap *snap,const int *tok,int n) {
    return pressure_add(model_snap_capacity(snap),tok && n>0 ? (uint64_t)n*sizeof *tok : 0);
}
static uint64_t pressure_snapshot_reclaim(const ModelSnap *snap,const int *tok,int n) {
    return pressure_add(model_snap_reclaimable(snap),tok && n>0 ? (uint64_t)n*sizeof *tok : 0);
}
static int pressure_ckpt_optional(const Srv *s) {
    return s->base.memory_pressure && !opt_is_set(find_opt("prefix_cache"));
}
static uint64_t srv_parked(const Srv *s) {
    uint64_t n=pressure_snapshot(s->ckpt,s->ckpt_tok,s->ckpt_n);
    n=pressure_add(n,s->radix_bytes);
    for (int i=0;i<SRV_SPANS;i++) n=pressure_add(n,s->spans[i].bytes);
    if (s->slots) for (int k=0;k<s->max_slots;++k)
        n=pressure_add(n,pressure_snapshot(s->slots[k].snap,s->slots[k].tok,s->slots[k].n));
    return n;
}
static void pressure_parked(Srv *s) {
    if (s->base.memory_pressure) model_runtime_set(s->m,MODEL_RT_PARKED,srv_parked(s));
}
static void srv_scope_clear(SrvScopeKey *s) {
    volatile unsigned char *key = s->key;
    for (size_t i = 0; i < sizeof s->key; i++) key[i] = 0;
    s->route = 0;
}
static int srv_scope_equal(const SrvScopeKey *s, SrvScope a) {
    if (!a.key || !s->route || s->route != a.route) return 0;
    volatile unsigned diff = 0;
    for (size_t i = 0; i < sizeof s->key; i++) diff |= s->key[i] ^ a.key[i];
    return diff == 0;
}
static void srv_scope_set(SrvScopeKey *s, SrvScope a) {
    memcpy(s->key,a.key,sizeof s->key); s->route = a.route;
}
static uint64_t srv_drop_root(Srv *s) {
    uint64_t bytes = pressure_snapshot_reclaim(s->ckpt,s->ckpt_tok,s->ckpt_n);
    model_snap_free(s->ckpt); s->ckpt = NULL;
    free(s->ckpt_tok); s->ckpt_tok = NULL; s->ckpt_n = 0;
    srv_scope_clear(&s->ckpt_scope);
    return bytes;
}
static uint64_t srv_drop_slot(SrvSlot *slot) {
    uint64_t bytes = pressure_snapshot_reclaim(slot->snap,slot->tok,slot->n);
    model_snap_free(slot->snap); slot->snap = NULL;
    free(slot->tok); slot->tok = NULL; slot->n = 0; slot->last = 0; slot->nimgs = 0;
    srv_scope_clear(&slot->scope);
    return bytes;
}
static uint64_t srv_radix_cap_bytes(void) {
    static uint64_t cap = UINT64_MAX;
    if (cap == UINT64_MAX) {
        const char *e = env_get("RADIX_MB");
        long mb = e ? strtol(e, NULL, 10) : SRV_RADIX_DEFAULT_MB;
        if (mb < 0) mb = 0;
        if (mb > 16384) mb = 16384;
        cap = (uint64_t)mb * 1024ULL * 1024ULL;
    }
    return cap;
}
static int srv_radix_enabled(const Srv *s) {
    static int env_on = -1;
    if (env_on < 0) { const char *e = env_get("RADIX_CACHE"); env_on = !(e && !strcmp(e, "0")); }
    return env_on && s && s->prefix_cache && !s->base.shared_prefix_pages && srv_radix_cap_bytes() > 0;
}
static uint64_t srv_radix_drop_node(Srv *s, int k) {
    if (!s || k < 0 || k >= SRV_RADIX_NODES) return 0;
    SrvRadixNode *nd = &s->radix[k];
    uint64_t freed = nd->bytes;
    model_snap_free(nd->snap);
    free(nd->tok);
    free(nd->blk_hash);
    if (s->radix_bytes >= nd->bytes) s->radix_bytes -= nd->bytes;
    else s->radix_bytes = 0;
    memset(nd, 0, sizeof *nd);
    return freed;
}
static uint64_t srv_radix_clear(Srv *s) {
    if (!s) return 0;
    uint64_t freed = 0;
    for (int k = 0; k < SRV_RADIX_NODES; k++) freed = pressure_add(freed, srv_radix_drop_node(s, k));
    s->radix_bytes = 0;
    if (s->text_rt) text_runtime_clear_cache(s->text_rt);
    return freed;
}
static uint64_t srv_shared_used(const Srv *s) {
    uint64_t n = pressure_add(srv_parked(s),pressure_add(model_snap_page_bytes(s->m),model_snap_pool_bytes(s->m)));
    return pressure_add(n,s->slots ? (uint64_t)s->max_slots*sizeof *s->slots : 0);
}
static int srv_slot_lru(const Srv *s) {
    int i = -1;
    if (s->slots) for (int k = 0; k < s->max_slots; k++) {
        if (!s->slots[k].snap) return k;
        if (i < 0 || s->slots[k].last < s->slots[i].last) i = k;
    }
    return i;
}

static void sb_addn(Sb *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = (char *)realloc(b->s, b->cap); }
    memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static int srv_ws(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* An answer is remembered by its text and calls, as a client sends it back in the next request. When that comes, the tokens the model
   really wrote (with its thinking) are used instead of rendering the text again: then the conversation so far is exactly what the
   model has read, and only the new turn has to be read. */
static int srv_key_part(Sb *k,const char *text,size_t bytes) {
    char length[32];
    int n=snprintf(length,sizeof length,"%zu:",bytes);
    if (n<1 || n>=(int)sizeof length || bytes>SRV_SPAN_BYTES ||
        k->n+(size_t)n+bytes+1>SRV_SPAN_BYTES) return -1;
    size_t cap=k->n+(size_t)n+bytes+1;
    char *p=realloc(k->s,cap);
    if (!p) return -1;
    k->s=p; k->cap=cap;
    memcpy(p+k->n,length,(size_t)n); k->n+=(size_t)n;
    memcpy(p+k->n,text,bytes); k->n+=bytes; p[k->n]=0;
    return 0;
}
static char *srv_key(const char *content, const cJSON *calls) {
    Sb k = {0};
    const char *a = content ? content : "";
    while (srv_ws((unsigned char)*a)) a++;
    size_t n = strlen(a);
    while (n && srv_ws((unsigned char)a[n - 1])) n--;
    if ((!n && !cJSON_GetArraySize(calls)) || srv_key_part(&k,a,n)) return NULL;
    for (const cJSON *c = cJSON_IsArray(calls) ? calls->child : NULL; c; c = c->next) {
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(c, "name"), *ar = cJSON_GetObjectItemCaseSensitive(c, "arguments");
        if (!cJSON_IsString(nm) || srv_key_part(&k,nm->valuestring,strlen(nm->valuestring))) {
            free(k.s); return NULL;
        }
        cJSON *j = cJSON_IsString(ar) ? server_json_parse(ar->valuestring) : NULL;
        char *p = j ? cJSON_PrintUnformatted(j) : NULL;
        const char *args=p ? p : cJSON_IsString(ar) ? ar->valuestring : "";
        int bad=srv_key_part(&k,args,strlen(args));
        free(p); cJSON_Delete(j);
        if (bad) { free(k.s); return NULL; }
    }
    if (!k.n) { free(k.s); return NULL; }   /* never give hidden reasoning an empty replay key */
    return k.s;
}
static Span *srv_find_span(Srv *S,const char *key,const int *ids,int prefix,int route) {
    if (!key || !ids || prefix<=0) return NULL;
    for (int i=0;i<SRV_SPANS;i++) {
        Span *sp=&S->spans[i];
        if (sp->key && sp->prefix==prefix && sp->route==route && !strcmp(sp->key,key) &&
            !memcmp(sp->tok,ids,(size_t)prefix*sizeof *ids)) return sp;
    }
    return NULL;
}
static void srv_remember(Srv *S,char *key,int prefix,int route) {
    if (!key) return;
    size_t bytes=strlen(key)+1;
    if (prefix<=0 || prefix>=S->nlive || bytes>SRV_SPAN_BYTES ||
        (size_t)S->nlive>(SRV_SPAN_BYTES-bytes)/sizeof(int)) { free(key); return; }
    size_t tok_bytes=(size_t)S->nlive*sizeof(int);
    int *copy=malloc(tok_bytes);
    if (!copy) { free(key); return; }
    memcpy(copy,S->live,tok_bytes);
    Span *sp=srv_find_span(S,key,copy,prefix,route);
    if (!sp) { sp=&S->spans[S->span_next]; S->span_next=(S->span_next+1)%SRV_SPANS; }
    free(sp->key); free(sp->tok);
    *sp=(Span){key,copy,S->nlive,prefix,route,bytes+tok_bytes};
    pressure_parked(S);
}

/* The conversation as the model's chat template writes it. sys_end: the end of the system prompt (and tool descriptions), base_end: the end
   of the last message (the answer starts after it). 0 on success. */
static int srv_render_core(Srv *S, const ChatRequest *rq, Tools *tl, int thinking_on, const char *effort_msg, Toks *P, int *sys_end, int *base_end,
                      Images *im, uint64_t *img_hashes, char *err, size_t errn) {
    const Tokenizer *tok = model_tokenizer(S->m);
    int nmsg = cJSON_GetArraySize(rq->messages), nuser = 0;
    Sb sys = {0};
    for (int i = 0; i < nmsg; i++) {
        const cJSON *msg = cJSON_GetArrayItem(rq->messages, i), *r = cJSON_GetObjectItemCaseSensitive(msg, "role"), *c = cJSON_GetObjectItemCaseSensitive(msg, "content");
        if (cJSON_IsString(r) && !strcmp(r->valuestring, "system") && cJSON_IsString(c) && c->valuestring[0]) {
            if (sys.n) sb_add(&sys, "\n\n");
            sb_add(&sys, c->valuestring);
        }
    }
    if (tl && rq->tool_choice > 0) {
        if (sys.n) sb_add(&sys, "\n\n");
        if (rq->tool_choice == 2 && rq->tool_choice_name[0]) {
            char hint[256];
            snprintf(hint, sizeof hint, "You must respond by calling the tool '%s' immediately with valid arguments and no plain-text reply.", rq->tool_choice_name);
            sb_add(&sys, hint);
        } else {
            sb_add(&sys, "You must respond by calling one of the provided tools immediately with valid arguments and no plain-text reply.");
        }
    }
    const char *system = sys.s ? sys.s : "";
    free(g_tools_hold); g_tools_hold = NULL;
    if (tl) tools_system_tokens(P, tok, tl, system, S->family, effort_msg); else chat_start(P, tok, S->family, system, effort_msg);
    *sys_end = P->n;
    int last_user = -1;   /* Mistral v0.3's template puts the system prompt into the last question */
    for (int i = 0; i < nmsg; i++) {
        const cJSON *mr = cJSON_GetObjectItemCaseSensitive(cJSON_GetArrayItem(rq->messages, i), "role");
        if (cJSON_IsString(mr) && !strcmp(mr->valuestring, "user")) last_user = i;
    }
    if (g_kind == CHAT_KIND_MISTRAL3) g_sys_hold = NULL;
    for (int i = 0; i < nmsg; i++) {
        const cJSON *msg = cJSON_GetArrayItem(rq->messages, i);
        const cJSON *jr = cJSON_GetObjectItemCaseSensitive(msg, "role"), *jc = cJSON_GetObjectItemCaseSensitive(msg, "content");
        const char *role = cJSON_IsString(jr) ? jr->valuestring : "", *content = cJSON_IsString(jc) ? jc->valuestring : "";
        if (!strcmp(role, "system")) continue;
        if (!strcmp(role, "user")) {
            if (g_kind == CHAT_KIND_MISTRAL3 && i == last_user && system[0]) g_sys_hold = system;
            turn_start(P, tok, "user");
            const cJSON *parts = cJSON_GetObjectItemCaseSensitive(msg, "parts");
            if (cJSON_IsArray(parts) && cJSON_GetArraySize(parts) > 0) {
                for (const cJSON *pt = parts->child; pt; pt = pt->next) {
                    const cJSON *jpt = cJSON_GetObjectItemCaseSensitive(pt, "type");
                    const char *ty = cJSON_IsString(jpt) ? jpt->valuestring : "";
                    if (!strcmp(ty, "text")) {
                        const cJSON *jtx = cJSON_GetObjectItemCaseSensitive(pt, "text");
                        if (cJSON_IsString(jtx) && jtx->valuestring[0]) tk_content(P, tok, jtx->valuestring);
                    } else if (!strcmp(ty, "image")) {
                        if (!im) { snprintf(err, errn, "image input is not supported here"); free(sys.s); return -1; }
                        if (im->n >= 16) { snprintf(err, errn, "at most 16 images per request"); free(sys.s); return -1; }
                        const cJSON *jb = cJSON_GetObjectItemCaseSensitive(pt, "b64");
                        const char *b64 = cJSON_IsString(jb) ? jb->valuestring : NULL;
                        float *emb = NULL; int rows = 0, cols = 0; uint64_t h = 0;
                        tk_flush(P);
                        int nt = srv_encode_b64_image(S, b64, &emb, &rows, &cols, &h, err, errn);
                        if (nt < 0) { free(sys.s); return -1; }
                        tk_push(P, SP.vstart);
                        ImgSpan *sp = &im->s[im->n];
                        sp->at = P->n; sp->rows = rows; sp->cols = cols; sp->emb = emb;
                        if (img_hashes) img_hashes[im->n] = h;
                        im->n++;
                        for (int k = 0; k < nt; k++) tk_push(P, SP.img);
                        tk_push(P, SP.vend);
                    }
                }
            } else {
                tk_content(P, tok, content);
            }
            turn_end(P, tok); nuser++;
        } else if (!strcmp(role, "assistant")) {
            const cJSON *calls = cJSON_GetObjectItemCaseSensitive(msg, "tool_calls");
            int nc = cJSON_IsArray(calls) ? cJSON_GetArraySize(calls) : 0;
            if (nc && SP.tc < 0 && !g_tools_json && g_kind != CHAT_KIND_GEMMA4 && g_tool_fmt != TOOL_FMT_MISTRAL) { snprintf(err, errn, "this model cannot write tool calls"); free(sys.s); return -1; }
            /* A history text match is not authorization to replay hidden
               reasoning. The scoped pilot never probes or publishes spans. */
            char *key = S->base.shared_prefix_pages || !S->prefix_cache ? NULL : srv_key(content, calls);
            /* Tokenize deferred text only for lookup. A miss must preserve
               the original template's joint encoding of the next turn. */
            int before=P->n, started=P->spm_started;
            size_t pending=g_pend_n;
            if (key) tk_flush(P);
            const Span *sp=srv_find_span(S,key,P->v,P->n,rq->latency_anthropic);
            if (sp) { for (int k = sp->prefix; k < sp->n; k++) tk_push(P, sp->tok[k]); turn_end(P, tok); }
            else {
                P->n=before; P->spm_started=started; g_pend_n=pending;
                int accum_before = g_accum;
                if (g_tools_xml) g_accum = 1;   /* MiniCPM5: the answer and its tool calls are one run of text between special tokens */
                if (S->family == FAMILY_LLAMA && !g_lfm3) turn_start(P, tok, "assistant"); else assistant_start(P, tok, S->family, 0);
                const char *a = content; size_t n = strlen(a);
                if (g_tools_json && nc) { a = ""; n = 0; }   /* Llama 3.1+: a message with a tool call is just the call */
                if (g_lfm3 || g_kind == CHAT_KIND_PHI3) {
                    const char *end;
                    while ((end=strstr(a,"</think>"))!=NULL) a=end+8;
                    if (g_kind == CHAT_KIND_PHI3) while (*a == ' ' || *a == '\t' || *a == '\n' || *a == '\r') a++;
                    n=strlen(a);
                }
                if (S->family != FAMILY_LLAMA || g_llama3 || g_lfm3 || g_kind == CHAT_KIND_MISTRAL3 || g_kind == CHAT_KIND_TEKKEN || g_kind == CHAT_KIND_LLAMA2 || g_kind == CHAT_KIND_GEMMA4 || g_kind == CHAT_KIND_BITNET) {
                    while (srv_ws((unsigned char)*a)) a++;
                    n = strlen(a); while (n && srv_ws((unsigned char)a[n - 1])) n--;
                }
                tk_text_n(P, tok, a, n);
                for (int k = 0; k < nc; k++) {
                    const cJSON *c = cJSON_GetArrayItem(calls, k), *nm = cJSON_GetObjectItemCaseSensitive(c, "name"), *ar = cJSON_GetObjectItemCaseSensitive(c, "arguments");
                    cJSON *args = cJSON_IsString(ar) ? server_json_parse(ar->valuestring) : NULL;
                    if (g_tool_fmt == TOOL_FMT_MISTRAL) {
                        if (k == 0) {
                            if (g_mis_tc >= 0) tk_push(P, g_mis_tc); else tk_text(P, tok, "[TOOL_CALLS]");
                            tk_text(P, tok, "[");
                        } else tk_text(P, tok, ", ");
                        cJSON *obj = cJSON_CreateObject();
                        cJSON_AddStringToObject(obj, "name", cJSON_IsString(nm) ? nm->valuestring : "");
                        cJSON_AddItemToObject(obj, "arguments", args ? args : cJSON_CreateObject());
                        char *js = cJSON_PrintUnformatted(obj);
                        cJSON_Delete(obj);
                        if (js) { tk_text(P, tok, js); free(js); }
                        if (k + 1 == nc) tk_text(P, tok, "]");
                        continue;
                    }
                    if (g_tools_json) {   /* Llama 3.1+: {"name": "...", "parameters": {...}}, one call per message */
                        if (k == 0) {
                            Sb t = {0};
                            sb_add(&t, "{\"name\": \""); sb_add(&t, cJSON_IsString(nm) ? nm->valuestring : ""); sb_add(&t, "\", \"parameters\": ");
                            if (args) json_py(&t, args, 0, 0); else sb_add(&t, "{}");
                            sb_add(&t, "}");
                            tk_text(P, tok, t.s); free(t.s);
                        }
                        cJSON_Delete(args);
                        continue;
                    }
                    if (g_tools_xml) {   /* MiniCPM5: <function name="..."><param name="...">...</param></function>, after a line break if there is something before it */
                        tk_text(P, tok, (k || n) ? "\n" : "");
                        xml_call_emit(P, tok, cJSON_IsString(nm) ? nm->valuestring : "", args);
                        cJSON_Delete(args);
                        continue;
                    }
                    tk_text(P, tok, k ? "\n" : n ? "\n\n" : "");
                    if (SP.tc >= 0) tk_push(P, SP.tc); else tk_text(P, tok, "<tool_call>");
                    Sb t = {0};
                    sb_add(&t, "\n<function="); sb_add(&t, cJSON_IsString(nm) ? nm->valuestring : ""); sb_add(&t, ">\n");
                    for (const cJSON *p = cJSON_IsObject(args) ? args->child : NULL; p; p = p->next) {
                        sb_add(&t, "<parameter="); sb_add(&t, p->string ? p->string : ""); sb_add(&t, ">\n");
                        if (cJSON_IsString(p)) sb_add(&t, p->valuestring);
                        else { char *js = cJSON_PrintUnformatted(p); sb_add(&t, js); free(js); }
                        sb_add(&t, "\n</parameter>\n");
                    }
                    sb_add(&t, "</function>\n");
                    tk_text(P, tok, t.s); free(t.s); cJSON_Delete(args);
                    if (SP.tc_end >= 0) tk_push(P, SP.tc_end); else tk_text(P, tok, "</tool_call>");
                }
                turn_end(P, tok);
                g_accum = accum_before;
            }
            free(key);
        } else if (!strcmp(role, "tool")) {
            if (SP.tr < 0 && S->family != FAMILY_QWEN4 && !g_tools_json && g_kind != CHAT_KIND_GEMMA4 && g_tool_fmt != TOOL_FMT_MISTRAL) { snprintf(err, errn, "this model has no tool results"); free(sys.s); return -1; }
            int j = i; char **res = NULL; int nr = 0;
            for (; j < nmsg; j++) {
                const cJSON *mj = cJSON_GetArrayItem(rq->messages, j), *rj = cJSON_GetObjectItemCaseSensitive(mj, "role"), *cj = cJSON_GetObjectItemCaseSensitive(mj, "content");
                if (!cJSON_IsString(rj) || strcmp(rj->valuestring, "tool")) break;
                char **next=realloc(res,sizeof *res*((size_t)nr+1));
                if (!next) { free(res); free(sys.s); snprintf(err,errn,"cannot allocate tool history"); return -1; }
                res=next;
                res[nr++] = cJSON_IsString(cj) ? cj->valuestring : "";
            }
            tool_results_tokens(P, tok, res, nr, S->family, 0);
            free(res);
            i = j - 1; nuser++;
        } else { snprintf(err, errn, "unknown message role '%s'", role); free(sys.s); return -1; }
    }
    free(sys.s);
    if (!nuser) { snprintf(err, errn, "the conversation has no user message"); return -1; }
    tk_flush(P);   /* text waiting to be tokenized together with what follows (the line break after the last turn) belongs before the answer's span */
    *base_end = P->n;
    assistant_start(P, tok, S->family, thinking_on);
    return 0;
}

/* Both count and generation use the serialized template engine. No pending
   header or borrowed system prompt may survive a malformed request. */
static int srv_render(Srv *s,const ChatRequest *rq,Tools *tl,int thinking,const char *effort,
                      Toks *p,int *sys_end,int *base_end,Images *im,uint64_t *img_hashes,char *err,size_t cap) {
    int accum=g_accum;
    g_pend_n=0; g_sys_hold=NULL; g_role=""; g_keep_lead=0;
    int rc=srv_render_core(s,rq,tl,thinking,effort,p,sys_end,base_end,im,img_hashes,err,cap);
    g_pend_n=0; g_pend_tok=NULL; g_sys_hold=NULL; g_role=""; g_keep_lead=0;
    g_accum=accum;
    free(g_tools_hold); g_tools_hold=NULL;
    return rc;
}
static int srv_lcp(const int *a, int na, const int *b, int nb) {
    int n = na < nb ? na : nb, i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}
static int srv_set_live(Srv *S, const int *a, int n) {
    if (!a || n<=0) return -1;
    if (n > S->caplive) {
        int cap=n<=INT_MAX-4096?n+4096:n;
        if ((size_t)cap>SIZE_MAX/sizeof *S->live) return -1;
        int *live=realloc(S->live,sizeof *live*(size_t)cap);
        if (!live) return -1;
        S->caplive=cap; S->live=live;
    }
    memmove(S->live, a, sizeof(int) * (size_t)n); S->nlive = n;
    return 0;
}
static void srv_discard_live(Srv *s) {
    discard_turn(s->m);
    s->nlive=0;
    s->nlive_img=0;
    s->cur_slot=-1;
}
/* How much of the prompt P the model has already read, after undoing whatever of its state does not belong to P.
   With max_slots > 1 every finished conversation lives as a ModelSnap in the slot pool; the request's longest
   matching slot is restored (LRU reuse otherwise), so independent conversations round-trip without re-prefill.
   The slot token lists double as a token-prefix index: a 64-token hash rejects non-candidates before the compare.
   For hybrid (DeltaNet / conv) models the only legal rewinds are exact saved checkpoints - truncation is only
   attempted where model_truncatable says the state is a plain KV cache. */
static uint64_t srv_pfx_hash(const int *tok, int n, int k) {   /* the first k (<= 64) tokens; k <= n */
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < k; i++) h = (h ^ (uint64_t)(uint32_t)tok[i]) * 1099511628211ULL;
    return h;
}
typedef struct { int kind, attempts, unknown, restored_rows; double restore_s; } LatencyCache;
static int srv_restore_mode(Model *m, const ModelSnap *snap, int rows, LatencyCache *h, const int *text) {
    double start = h ? now_sec() : 0;
    int rc = !snap || model_snap_pos(snap)!=rows ? -1 :
             text ? model_snap_restore_scoped(m,snap,text,rows) : model_snap_restore(m,snap);
    if (h) {
        if (++h->attempts != 1 || rc) h->unknown = 1;
        else {
            h->kind = LH_RESTORED;
            h->restored_rows = rows;
            h->restore_s = now_sec() - start;
        }
    }
    return rc;
}
static double srv_fixed_state_mib(const Model *m) {
    if (!m || model_gpu_layers(m) <= 0) return 0.0;
    int nl = model_cfg(m, C_LAYERS);
    int nv = model_cfg(m, C_LIN_NV);
    int dk = model_cfg(m, C_LIN_DK);
    int dv = model_cfg(m, C_LIN_DV);
    if (nl <= 0 || nv <= 0 || dk <= 0 || dv <= 0) return 0.0;
    uint64_t ssm_per_layer = (uint64_t)nv * (uint64_t)dk * (uint64_t)dv * 4ULL;
    int rec_layers = (nl * 3) / 4;
    if (rec_layers < 1) rec_layers = 1;
    return (double)((uint64_t)rec_layers * ssm_per_layer) / (1024.0 * 1024.0);
}
static int srv_snap_min_tokens(const Srv *S) {
    const char *env = getenv("VKLLM_PREFIX_ADAPT");
    if (env && !strcmp(env, "0")) return 16;
    if (!S || !S->m) return 16;
    double fixed_mib = srv_fixed_state_mib(S->m);
    if (fixed_mib <= 0.0) return 16;
    double prefill_tps = S->ema_prefill_tps > 0.0 ? S->ema_prefill_tps :
                         (model_gpu_layers(S->m) > 0 ? 200.0 : 40.0);
    double restore_mbps = S->ema_restore_mbps > 0.0 ? S->ema_restore_mbps : 750.0;
    double t_snap = fixed_mib / restore_mbps;
    int min_toks = (int)ceil(t_snap * prefill_tps * 1.15);
    if (min_toks < 16) min_toks = 16;
    if (min_toks > 512) min_toks = 512;
    return min_toks;
}
static int srv_restore(Srv *s,int slot,LatencyCache *h) {
    SrvSlot *q=slot>=0?&s->slots[slot]:NULL;
    int n=q?q->n:s->ckpt_n;
    double t0 = now_sec();
    if (srv_restore_mode(s->m,q?q->snap:s->ckpt,n,h,NULL)) {
        if (q) srv_drop_slot(q); else srv_drop_root(s);
        return -1;
    }
    double dt = (h && h->restore_s > 0.0) ? h->restore_s : (now_sec() - t0);
    if (dt > 1e-4) {
        double fixed_mib = srv_fixed_state_mib(s->m);
        if (fixed_mib > 0.0) {
            double mbps = fixed_mib / dt;
            if (mbps > 10.0 && mbps < 50000.0)
                s->ema_restore_mbps = s->ema_restore_mbps > 0.0 ?
                    (0.75 * s->ema_restore_mbps + 0.25 * mbps) : mbps;
        }
    }
    if (srv_set_live(s,q?q->tok:s->ckpt_tok,n)) return -1;
    s->nlive_img = q ? q->nimgs : 0;
    if (q && q->nimgs > 0) memcpy(s->live_img, q->imgs, sizeof(SrvImgTag) * (size_t)q->nimgs);
    s->cur_slot=slot;
    return n;
}

/* Only complete authorized checkpoints strictly before the prompt's last
   token are legal. A fork/edit outside them starts fresh, no live borrowing
   or hybrid rewind. Srv uses one fixed model/Tokenizer/template instance;
   token equality here is over the fully rendered canonical text. */
static int srv_prepare_scoped(Srv *s, const Toks *p, SrvScope scope, LatencyCache *h, int *hit_slot) {
    const ModelSnap *best = NULL;
    int rows = 0, slot = -1;
    s->nlive = 0; s->cur_slot = -1;
    if (scope.key && s->prefix_cache) {
        if (s->ckpt && srv_scope_equal(&s->ckpt_scope,scope) &&
            s->ckpt_n < p->n && !memcmp(s->ckpt_tok,p->v,(size_t)s->ckpt_n*sizeof *p->v)) {
            best = s->ckpt; rows = s->ckpt_n;
        }
        if (s->slots) for (int k = 0; k < s->max_slots; ++k) {
            const SrvSlot *q = &s->slots[k];
            if (q->snap && srv_scope_equal(&q->scope,scope) && q->n > rows && q->n < p->n &&
                !memcmp(q->tok,p->v,(size_t)q->n*sizeof *p->v)) {
                best = q->snap; rows = q->n; slot = k;
            }
        }
    }
    if (best) {
        if (srv_restore_mode(s->m,best,rows,h,p->v)) {
            if (slot>=0) srv_drop_slot(&s->slots[slot]); else srv_drop_root(s);
            return -1;
        }
        *hit_slot = slot;
        return rows;
    }
    model_reset(s->m);
    return 0;
}
static ModelSnap *srv_shared_take(Srv *s, SrvScope scope, const int *ids, int n,
                                  const ModelSnap *candidate, const int *candidate_ids, int candidate_n, int *limited) {
    if (limited) *limited = 0;
    if (!scope.key || n <= 0 || (s->base.memory_pressure && observed_pressure.state == SYS_PRESSURE_LOW)) return NULL;
    uint64_t used = pressure_add(srv_shared_used(s),pressure_snapshot(candidate,candidate_ids,candidate_n));
    uint64_t list = (uint64_t)n*sizeof *ids;
    if (used >= SRV_SHARED_CAP || list >= SRV_SHARED_CAP - used) {
        if (limited) *limited = 1;
        return NULL;
    }
    const ModelSnap *parent = candidate; /* unpublished root from this same, scoped request */
    int prefix = candidate ? srv_lcp(candidate_ids,candidate_n,ids,n) : 0;
    if (s->ckpt && srv_scope_equal(&s->ckpt_scope,scope)) {
        int c = srv_lcp(s->ckpt_tok,s->ckpt_n,ids,n);
        if (c > prefix) { parent = s->ckpt; prefix = c; }
    }
    if (s->slots) for (int k = 0; k < s->max_slots; ++k) {
        const SrvSlot *q = &s->slots[k];
        if (!q->snap || !srv_scope_equal(&q->scope,scope)) continue;
        int c = srv_lcp(q->tok,q->n,ids,n);
        if (c > prefix) { parent = q->snap; prefix = c; }
    }
    return model_snap_take_scoped(s->m,ids,n,parent,prefix,(size_t)(SRV_SHARED_CAP-used-list),limited);
}
/* Budget refusal cannot evict before a request succeeds. Give a later turn
   space at the byte high-water boundary, without pressure-evicting live KV
   or touching older checkpoints on a failed/disconnected request. */
static uint64_t srv_shared_make_room(Srv *s) {
    uint64_t freed = 0;
    while (srv_shared_used(s) >= SRV_SHARED_CAP * 3 / 4) {
        int i = -1;
        if (s->slots) for (int k = 0; k < s->max_slots; ++k)
            if (s->slots[k].snap && (i < 0 || s->slots[k].last < s->slots[i].last)) i = k;
        if (i >= 0) freed = pressure_add(freed,srv_drop_slot(&s->slots[i]));
        else if (s->ckpt && !opt_is_set(find_opt("prefix_cache"))) freed = pressure_add(freed,srv_drop_root(s));
        else break;
    }
    return freed;
}
static int srv_radix_evict_for(Srv *S, uint64_t need) {
    uint64_t cap = srv_radix_cap_bytes();
    if (!S || need == 0 || need > cap) return -1;
    for (;;) {
        int empty = -1;
        for (int k = 0; k < SRV_RADIX_NODES; k++) if (!S->radix[k].snap) { empty = k; break; }
        if (empty >= 0 && S->radix_bytes + need <= cap) return empty;
        /* SGLang branch-weighted LRU: evict unshared leaf nodes first, then oldest shared interior branch. */
        int victim = -1;
        for (int pass = 0; pass < 2 && victim < 0; pass++) {
            for (int k = 0; k < SRV_RADIX_NODES; k++) {
                const SrvRadixNode *nd = &S->radix[k];
                if (!nd->snap) continue;
                if (pass == 0 && (nd->is_branch || nd->hits > 1)) continue;
                if (victim < 0 || nd->last_hit < S->radix[victim].last_hit) victim = k;
            }
        }
        if (victim < 0) return -1;
        srv_radix_drop_node(S, victim);
    }
}
static uint64_t srv_radix_chain_hash(uint64_t prev, const int *tok, int n) {
    uint64_t h = prev ? prev : 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)(uint32_t)tok[i] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001B3ULL;
    }
    return h;
}
static int srv_radix_lcp_blocks(const SrvRadixNode *nd, const int *tok, int n,
                                const uint64_t *p_blks, int np_blks) {
    int b = 0, mb = nd->n_blks < np_blks ? nd->n_blks : np_blks;
    if (nd->blk_hash && p_blks) {
        while (b < mb && nd->blk_hash[b] == p_blks[b]) b++;
    }
    int base = b * SRV_RADIX_BLOCK;
    if (base > 0 && memcmp(nd->tok, tok, (size_t)base * sizeof(int)) != 0) return srv_lcp(nd->tok, nd->n, tok, n);
    int lim = nd->n < n ? nd->n : n;
    int pos = base;
    while (pos < lim && nd->tok[pos] == tok[pos]) pos++;
    return pos;
}
static int srv_radix_put(Srv *S, ModelSnap *snap, const int *tok, int n,
                         const SrvImgTag *imgs, int nimgs, int is_branch) {
    if (!S || !snap || !tok || n <= 0) { model_snap_free(snap); return -1; }
    uint64_t pfx64 = srv_pfx_hash(tok, n, n < 64 ? n : 64);
    for (int k = 0; k < SRV_RADIX_NODES; k++) {
        SrvRadixNode *nd = &S->radix[k];
        if (nd->snap && nd->n == n && nd->pfx64 == pfx64 && !memcmp(nd->tok, tok, (size_t)n * sizeof(int))) {
            nd->last_hit = ++S->srv_clock;
            nd->hits++;
            nd->is_branch |= is_branch;
            model_snap_free(snap);
            return k;
        }
    }
    int n_blks = n / SRV_RADIX_BLOCK;
    uint64_t bytes = (uint64_t)model_snap_bytes(snap) + (uint64_t)n * sizeof(int) + (uint64_t)n_blks * sizeof(uint64_t);
    int slot = srv_radix_evict_for(S, bytes);
    if (slot < 0) { model_snap_free(snap); return -1; }
    int *copy = (int *)malloc((size_t)n * sizeof(int));
    uint64_t *bhash = n_blks > 0 ? (uint64_t *)malloc((size_t)n_blks * sizeof(uint64_t)) : NULL;
    if (!copy || (n_blks > 0 && !bhash)) { free(copy); free(bhash); model_snap_free(snap); return -1; }
    memcpy(copy, tok, (size_t)n * sizeof(int));
    uint64_t ch = 0;
    for (int b = 0; b < n_blks; b++) {
        ch = srv_radix_chain_hash(ch, tok + b * SRV_RADIX_BLOCK, SRV_RADIX_BLOCK);
        bhash[b] = ch;
    }
    SrvRadixNode *nd = &S->radix[slot];
    memset(nd, 0, sizeof *nd);
    nd->tok = copy; nd->n = n; nd->pfx64 = pfx64;
    nd->blk_hash = bhash; nd->n_blks = n_blks;
    nd->snap = snap; nd->bytes = bytes;
    nd->last_hit = ++S->srv_clock; nd->hits = 1; nd->is_branch = is_branch;
    if (imgs && nimgs > 0) {
        int keep = 0;
        for (int i = 0; i < nimgs && keep < 16; i++)
            if (imgs[i].at < n) nd->imgs[keep++] = imgs[i];
        nd->nimgs = keep;
    }
    S->radix_bytes += bytes;
    pressure_parked(S);
    return slot;
}
static int srv_radix_restore_node(Srv *S, int idx, int target_lcp, LatencyCache *h) {
    SrvRadixNode *nd = &S->radix[idx];
    double t0 = now_sec();
    if (srv_restore_mode(S->m, nd->snap, nd->n, h, NULL)) {
        srv_radix_drop_node(S, idx);
        return -1;
    }
    double dt = (h && h->restore_s > 0.0) ? h->restore_s : (now_sec() - t0);
    if (dt > 1e-4) {
        double fixed_mib = srv_fixed_state_mib(S->m);
        if (fixed_mib > 0.0) {
            double mbps = fixed_mib / dt;
            if (mbps > 10.0 && mbps < 50000.0)
                S->ema_restore_mbps = S->ema_restore_mbps > 0.0 ?
                    (0.75 * S->ema_restore_mbps + 0.25 * mbps) : mbps;
        }
    }
    if (target_lcp < nd->n) {
        if (!model_truncatable(S->m) || model_truncate(S->m, target_lcp)) {
            model_reset(S->m); S->nlive = 0; S->nlive_img = 0; S->cur_slot = -1;
            return -1;
        }
        nd->is_branch = 1;
        if (h) h->kind = LH_RESTORED_TRUNCATED;
    }
    if (srv_set_live(S, nd->tok, target_lcp)) return -1;
    int keep = 0;
    for (int i = 0; i < nd->nimgs && keep < 16; i++)
        if (nd->imgs[i].at < target_lcp) S->live_img[keep++] = nd->imgs[i];
    S->nlive_img = keep;
    nd->last_hit = ++S->srv_clock;
    nd->hits++;
    S->radix_hits++;
    S->cur_slot = -1;
    return target_lcp;
}
static int srv_prepare_ex(Srv *S, const Toks *P, LatencyCache *h, int *out_split_pos) {
    if (out_split_pos) *out_split_pos = 0;
    Model *m = S->m;
    if (!S->prefix_cache) {   /* prefix_cache = off: the whole prompt is prefilled every request */
        model_reset(m); S->nlive = 0; S->nlive_img = 0; S->cur_slot = -1;
        return 0;
    }
    int min_toks = srv_snap_min_tokens(S);
    if (srv_radix_enabled(S)) {
        int trunc_ok = model_truncatable(m);
        if (model_pos(m) != S->nlive) { model_reset(m); S->nlive = 0; S->nlive_img = 0; }
        int best_idx = -1, best_restore = 0;
        int best_branch_lcp = 0, best_branch_src = -1;
        int np_blks = P->n / SRV_RADIX_BLOCK;
        uint64_t p_blks_stack[512];
        uint64_t *p_blks = np_blks <= 512 ? p_blks_stack : (uint64_t *)malloc((size_t)np_blks * sizeof(uint64_t));
        if (p_blks && np_blks > 0) {
            uint64_t ch = 0;
            for (int b = 0; b < np_blks; b++) {
                ch = srv_radix_chain_hash(ch, P->v + b * SRV_RADIX_BLOCK, SRV_RADIX_BLOCK);
                p_blks[b] = ch;
            }
        }
        for (int k = 0; k < SRV_RADIX_NODES; k++) {
            const SrvRadixNode *nd = &S->radix[k];
            if (!nd->snap || nd->n <= 0) continue;
            int L = srv_radix_lcp_blocks(nd, P->v, P->n, p_blks, np_blks);
            if (L > P->n - 1) L = P->n - 1;
            if (L >= min_toks && L < nd->n && L > best_branch_lcp) {
                best_branch_lcp = L; best_branch_src = k;
            }
            int eff = (nd->n <= L) ? nd->n : (trunc_ok && L >= min_toks ? L : 0);
            if (eff >= min_toks && eff > best_restore) {
                best_restore = eff; best_idx = k;
            }
        }
        if (p_blks && p_blks != p_blks_stack) free(p_blks);
        int ckpt_ok = S->ckpt && S->ckpt_n >= min_toks && S->ckpt_n < P->n &&
                      srv_lcp(S->ckpt_tok, S->ckpt_n, P->v, P->n) == S->ckpt_n;
        int ckpt_lcp = ckpt_ok ? S->ckpt_n : 0;
        int best_snap_lcp = best_restore >= ckpt_lcp ? best_restore : ckpt_lcp;

        /* 0.00 ms zero-restore fast path: reuse live GPU/CPU KV if it matches at least as deeply. */
        int live_L = S->nlive > 0 ? srv_lcp(S->live, S->nlive, P->v, P->n) : 0;
        if (live_L > P->n - 1) live_L = P->n - 1;
        if (live_L >= min_toks && live_L < S->nlive && live_L > best_branch_lcp)
            best_branch_lcp = live_L;
        if (live_L > 0 && live_L == S->nlive && live_L >= best_snap_lcp) {
            if (out_split_pos && best_branch_lcp >= live_L + min_toks && best_branch_lcp < P->n)
                *out_split_pos = best_branch_lcp;
            return live_L;
        }
        if (live_L > 0 && trunc_ok && live_L >= best_snap_lcp && !model_truncate(m, live_L)) {
            if (h) h->kind = LH_TRUNCATED;
            S->nlive = live_L;
            int keep = 0;
            while (keep < S->nlive_img && S->live_img[keep].at < live_L) keep++;
            S->nlive_img = keep;
            if (out_split_pos && best_branch_lcp >= live_L + min_toks && best_branch_lcp < P->n)
                *out_split_pos = best_branch_lcp;
            return live_L;
        }
        if (best_idx >= 0 && best_restore >= ckpt_lcp) {
            int got = srv_radix_restore_node(S, best_idx, best_restore, h);
            if (got >= 0) {
                if (best_branch_src >= 0 && S->radix[best_branch_src].snap)
                    S->radix[best_branch_src].is_branch = 1;
                if (out_split_pos && best_branch_lcp >= got + min_toks && best_branch_lcp < P->n)
                    *out_split_pos = best_branch_lcp;
                return got;
            }
            return -1;
        }
        if (ckpt_ok) {
            int got = srv_restore(S, -1, h);
            if (got >= 0 && out_split_pos && best_branch_lcp >= got + min_toks && best_branch_lcp < P->n)
                *out_split_pos = best_branch_lcp;
            return got;
        }
        model_reset(m); S->nlive = 0; S->nlive_img = 0; S->cur_slot = -1;
        if (out_split_pos && best_branch_lcp >= min_toks && best_branch_lcp < P->n)
            *out_split_pos = best_branch_lcp;
        return 0;
    }
    if (S->max_slots > 1) {
        int best = -1, bl = -1;
        for (int i = 0; i < S->max_slots; i++)
            if (S->slots[i].n && S->slots[i].snap &&
                (!S->slots[i].pfx_n || (P->n >= S->slots[i].pfx_n && S->slots[i].pfx == srv_pfx_hash(P->v, P->n, S->slots[i].pfx_n)))) {
                int L = srv_lcp(S->slots[i].tok, S->slots[i].n, P->v, P->n);
                if (L > bl) { bl = L; best = i; }
            }
        if (S->nlive > 0 && model_pos(m) == S->nlive && S->nlive < P->n &&
            srv_lcp(S->live, S->nlive, P->v, P->n) == S->nlive && S->nlive > bl) {
            return S->nlive;
        }
        if (best >= 0 && bl > 0) {
            int need_restore = (S->cur_slot != best || model_pos(m) != S->slots[best].n);
            if (!need_restore || bl >= min_toks) {
                if (need_restore) {   /* bring this conversation's state back */
                    if (srv_restore(S,best,h)<0) return -1;
                }
                if (S->cur_slot == best) {
                    int L = srv_lcp(S->live, S->nlive, P->v, P->n);
                    if (L > P->n - 1) L = P->n - 1;
                    if (L < 0) L = 0;
                    S->slots[best].last = ++S->srv_clock;
                    if (L == S->nlive) return L;
                    if (L > 0 && model_truncatable(m) && !model_truncate(m, L)) {
                        if (h) h->kind = h->attempts ? LH_RESTORED_TRUNCATED : LH_TRUNCATED;
                        S->nlive=L;
                        return L;
                    }
                    /* the conversation was edited mid-way: rebuild from the shared checkpoint below */
                }
            }
        }
        model_reset(m); S->nlive = 0; S->cur_slot = -1;
        if (S->ckpt && S->ckpt_n >= min_toks && S->ckpt_n < P->n && srv_lcp(S->ckpt_tok, S->ckpt_n, P->v, P->n) == S->ckpt_n)
            return srv_restore(S,-1,h);
        return 0;
    }
    if (model_pos(m) != S->nlive) { model_reset(m); S->nlive = 0; }
    int L = srv_lcp(S->live, S->nlive, P->v, P->n);
    if (L > P->n - 1) L = P->n - 1;                      /* the last token is always read again (it gives the first word's scores) */
    if (L < 0) L = 0;
    if (L == S->nlive) return L;                          /* the conversation continues: nothing to undo */
    if (L > 0 && model_truncatable(m) && !model_truncate(m, L)) {
        if (h) h->kind = LH_TRUNCATED;
        S->nlive = L;
        return L;
    }   /* a plain KV cache: cut it */
    if (S->ckpt && S->ckpt_n >= min_toks && S->ckpt_n <= L && srv_lcp(S->ckpt_tok, S->ckpt_n, P->v, P->n) == S->ckpt_n)
        return srv_restore(S,-1,h);
    model_reset(m); S->nlive = 0;
    return 0;
}
static int srv_prepare(Srv *S, const Toks *P, LatencyCache *h) {
    return srv_prepare_ex(S, P, h, NULL);
}

/* ---- the answer on its way out: thinking / answer / tool call, UTF-8 pieces, stop sequences */
typedef struct {
    const Tokenizer *tok; const ChatSink *sk; const char (*stop)[64]; int nstop;
    int mode, stopped, started_text, started_reason, has_reasoning;     /* mode: 0 thinking, 1 answer, 2 inside a tool call */
    int skip;                                            /* Gemma 4: bytes of "thought\n" still to drop from the start of the thought */
    int xml, tc_text, mistral_tc; char mh[32]; size_t nmh; /* MiniCPM5 / Gemma 4 / Mistral text tool calls: hold potential opening tag */
    int jsonf, jstate;                                   /* Llama 3.1+: an answer that starts with {"name" is a tool call (jstate: 0 undecided, 1 call, 2 text) */
    double t_first, t_answer;
    ModelProfile *profile; double profile_start;
    UtfRoute utf;                                       /* incomplete generated Unicode scalar, if any */
    char *hold; size_t nhold, caph;                      /* answer text that might be the start of a stop sequence */
    int *gen; int ngen, capg;
    Sb text;                                             /* what the client got as the answer */
} Stream;
static void st_answer(Stream *x, const char *s, size_t n) {
    if (!n) return;
    if (!x->started_text) {
        while (n && srv_ws((unsigned char)*s)) { s++; n--; }
        if (!n) return;
        x->started_text = 1;
        if (x->profile) x->profile->first_visible_s = now_sec() - x->profile_start;
    }
    if (x->t_answer < 0 && delivery_visible(s, n)) x->t_answer = now_sec();
    sb_addn(&x->text, s, n);
    x->sk->text(x->sk->u, s, n);
}
static void st_text(Stream *x, const char *s, size_t n) {   /* answer text through the stop-sequence filter */
    if (!x->nstop) { st_answer(x, s, n); return; }
    if (x->nhold + n + 1 > x->caph) { x->caph = (x->nhold + n + 1) * 2; x->hold = (char *)realloc(x->hold, x->caph); }
    memcpy(x->hold + x->nhold, s, n); x->nhold += n; x->hold[x->nhold] = 0;
    size_t cut = x->nhold; int hit = 0, maxl = 0;
    for (int i = 0; i < x->nstop; i++) {
        const char *f = strstr(x->hold, x->stop[i]);
        if (f && (size_t)(f - x->hold) < cut) { cut = (size_t)(f - x->hold); hit = 1; }
        int l = (int)strlen(x->stop[i]); if (l > maxl) maxl = l;
    }
    if (hit) { st_answer(x, x->hold, cut); x->nhold = 0; x->stopped = 1; return; }
    size_t keep = 0;
    for (size_t l = x->nhold < (size_t)maxl - 1 ? x->nhold : (size_t)maxl - 1; l > 0 && !keep; l--)
        for (int i = 0; i < x->nstop; i++) if (!strncmp(x->hold + x->nhold - l, x->stop[i], l)) { keep = l; break; }
    st_answer(x, x->hold, x->nhold - keep);
    memmove(x->hold, x->hold + x->nhold - keep, keep); x->nhold = keep;
}
/* answer text that may turn into a MiniCPM5 tool call: nothing of "<function name=\"" and what follows it reaches the client as text */
static void st_xml(Stream *x, const char *s, size_t n) {
    if (x->jsonf && x->jstate != 2) {   /* Llama 3.1+: the first characters decide whether the answer is a call */
        if (x->jstate == 1) return;
        size_t h = x->nmh, len = h + n, k = 0;
        char *all = (char *)malloc(len + 1);
        memcpy(all, x->mh, h); memcpy(all + h, s, n); all[len] = 0;
        while (k < len && (all[k] == ' ' || all[k] == '\n' || all[k] == '\t' || all[k] == '\r')) k++;
        static const char *const mk[2] = {"{\"name\"", "{\"type\": \"function\""};   /* how a call starts (the second: small models copy the tool list's layout) */
        size_t avail = len - k;
        int call = 0, maybe = 0;
        for (int q = 0; q < 2; q++) {
            size_t ml = strlen(mk[q]);
            if (avail >= ml && !strncmp(all + k, mk[q], ml)) call = 1;
            else if (avail < ml && !strncmp(all + k, mk[q], avail)) maybe = 1;
        }
        if (call) { x->jstate = 1; x->mode = 2; x->nmh = 0; }
        else if (avail == 0) x->nmh = 0;  /* leading whitespace never reaches st_answer */
        else if (maybe && len <= sizeof x->mh) { memcpy(x->mh, all, len); x->nmh = len; }   /* undecided: hold */
        else { x->jstate = 2; x->nmh = 0; st_text(x, all, len); }
        free(all);
        return;
    }
    if (!x->xml && !x->tc_text && !x->mistral_tc) { st_text(x, s, n); return; }
    const char *open_tag = x->xml ? XML_OPEN : x->mistral_tc ? "[TOOL_CALLS]" : "<tool_call>";
    size_t h = x->nmh, len = h + n;
    char *all = (char *)malloc(len + 1);
    memcpy(all, x->mh, h); memcpy(all + h, s, n); all[len] = 0;
    x->nmh = 0;
    const char *f = strstr(all, open_tag);
    if (!f && x->tc_text) f = strstr(all, "<function=");
    if (f) { st_text(x, all, (size_t)(f - all)); x->mode = 2; free(all); return; }
    size_t keep = 0, ml = strlen(open_tag);
    for (size_t l = len < ml - 1 ? len : ml - 1; l > 0 && !keep; l--) if (!strncmp(all + len - l, open_tag, l)) keep = l;
    if (!keep && x->tc_text) {
        size_t fl = 10;
        for (size_t l = len < fl - 1 ? len : fl - 1; l > 0 && !keep; l--) if (!strncmp(all + len - l, "<function=", l)) keep = l;
    }
    st_text(x, all, len - keep);
    memcpy(x->mh, all + len - keep, keep); x->nmh = keep;
    free(all);
}
static int st_route(void *u, const char *s, size_t n) {
    Stream *x = (Stream *)u;
    if (x->stopped) return 1;
    if (x->mode == 0) {
        if (!x->started_reason) { while (n && srv_ws((unsigned char)*s)) { s++; n--; } if (!n) return 0; x->started_reason = 1; }
        if (!x->has_reasoning && delivery_visible(s, n)) x->has_reasoning = 1;
        if (x->sk->reasoning) x->sk->reasoning(x->sk->u, s, n);
    } else if (x->mode == 1) st_xml(x, s, n);
    return x->stopped;
}
static void st_end(Stream *x) {
    utf_boundary(&x->utf, x->mode);
    if ((x->xml || x->tc_text || x->mistral_tc || (x->jsonf && x->jstate == 0)) && x->mode == 1 && x->nmh) { st_text(x, x->mh, x->nmh); x->nmh = 0; }
    if (x->nhold && !x->stopped) { st_answer(x, x->hold, x->nhold); }
    x->nhold = 0;
}
static void srv_tok(void *u, int id) {
    Stream *x = (Stream *)u;
    if (x->ngen == x->capg) { x->capg = x->capg ? x->capg * 2 : 256; x->gen = (int *)realloc(x->gen, sizeof(int) * (size_t)x->capg); }
    x->gen[x->ngen++] = id;
    if (x->t_first < 0) x->t_first = now_sec();
    if (id == SP.think && id >= 0) { utf_boundary(&x->utf, x->mode); x->mode = 0; if (g_kind == CHAT_KIND_GEMMA4) x->skip = 8; return; }   /* Gemma 4: <|channel>thought\n */
    if (id == SP.think_end && id >= 0) { utf_boundary(&x->utf, x->mode); x->mode = 1; return; }
    if (x->mistral_tc && g_mis_tc >= 0 && id == g_mis_tc) { utf_boundary(&x->utf, x->mode); x->mode = 2; return; }
    if (id == SP.tc && id >= 0) { utf_boundary(&x->utf, x->mode); x->mode = 2; return; }
    if (id == SP.tc_end && id >= 0) { utf_boundary(&x->utf, x->mode); x->mode = 1; return; }
    if (id >= SP.added0 || (g_low_special && x->tok->is_special[id])) return;
    int len; const uint8_t *b = tok_bytes(x->tok, id, &len);
    if (x->skip > 0 && len > 0) { int k = len < x->skip ? len : x->skip; b += k; len -= k; x->skip -= k; }
    if (len <= 0) return;
    utf_route(&x->utf, b, (size_t)len, &x->mode, 1, st_route, x);
}
static int sink_gone(void *u) { const ChatSink *s = (const ChatSink *)u; return s->alive && !s->alive(s->u); }
static int srv_stop(void *u) { Stream *x = (Stream *)u; return x->stopped || sink_gone((void *)x->sk); }

static void srv_effort(Srv *S, const ChatRequest *rq, int *thinking_on, char *msg, size_t n) {
    const char *e = rq->effort[0] ? rq->effort : S->effort_default;
    int off = !strcmp(e, "off") || !strcmp(e, "none") || !strcmp(e, "minimal");
    g_think_unset = !g_lfm3 && S->family == FAMILY_LLAMA && g_llama_think && !strcmp(e, "auto");
    if (!strcmp(e, "auto")) off = !g_lfm3;
    if (rq->tool_choice > 0 && !rq->effort[0]) { off = 1; g_think_unset = 0; }
    *thinking_on = !off && !g_ink && (S->family != FAMILY_LLAMA || g_llama_think);
    if (g_kind == CHAT_KIND_GEMMA4) { g_gemma_think = !off; *thinking_on = 0; }   /* Gemma 4: <|think|> in the system turn; the answer itself starts outside the thought (it opens <|channel>thought itself) */
    if (g_kind == CHAT_KIND_TEKKEN) {
        g_tek_skip_think = off;
        g_tek_effort = off ? NULL : (!strcmp(e, "low") ? "low" : !strcmp(e, "max") ? "max" : "high");
        *thinking_on = 0;
        g_think_unset = 1;
    }
    if (g_si_effort) snprintf(msg, n, "Reasoning effort: %s", si_effort_level(e));
    else snprintf(msg, n, "Reasoning effort is set to %s.", !strcmp(e, "on") || !strcmp(e, "medium") ? "high" : off ? "off" : e);
}
static int srv_tools_ok(Srv *S, const ChatRequest *rq, ChatResult *res) {
    if (!rq->tools || !cJSON_GetArraySize(rq->tools)) return 1;
    if (S->text_rt && text_runtime_family(S->text_rt) == TP_LIGHTNING) return 1;
    if (S->tools_ok) return 1;
    res->status = 400; snprintf(res->error, sizeof res->error, "this model does not declare a supported tool format (Qwen, Gemma 4, Llama 3.1+, MiniCPM5, Nemotron, or Mistral)");
    return 0;
}

static int srv_count(void *user, const ChatRequest *rq, int *n) {
    Srv *S = (Srv *)user;
    if (S->text_rt) {
        NativeServer ns = { S->text_rt, &S->base, S->prefix_cache };
        return native_count(&ns, rq, n);
    }
    if (!S->m) { *n = -1; return -1; }
    ChatResult tmp; memset(&tmp, 0, sizeof tmp);
    if (!srv_tools_ok(S, rq, &tmp)) { *n = -1; return -1; }
    Tools *tl = rq->tools && cJSON_GetArraySize(rq->tools) ? tools_from_defs(rq->tools) : NULL;
    int thinking_on; char emsg[64], err[200];
    srv_effort(S, rq, &thinking_on, emsg, sizeof emsg);
    Toks P = {0}; Images im = {0}; int se, be;
    int r = srv_render(S, rq, tl, thinking_on, emsg, &P, &se, &be, &im, NULL, err, sizeof err);
    *n = r ? -1 : P.n;
    srv_img_free(&im);
    free(P.v); tools_free(tl);
    return r;
}

typedef struct { int (*alive)(void *); void *client; } SrvPrefillStop;
static int srv_prefill_stop(void *u) {
    const SrvPrefillStop *c = (const SrvPrefillStop *)u;
    return c && c->alive && !c->alive(c->client);
}

static int srv_prefill_chat(void *user, const ChatRequest *rq, int (*alive)(void *), void *client,
                            int *out_cached, int *out_prefilled) {
    if (out_cached) *out_cached = 0;
    if (out_prefilled) *out_prefilled = 0;
    Srv *S = (Srv *)user;
    if (!S || S->base.shared_prefix_pages || !S->prefix_cache || srv_has_images(rq)) return 0;
    if (alive && !alive(client)) return 0;
    if (S->text_rt) {
        if (text_runtime_family(S->text_rt) != TP_LIGHTNING) return 0;
        NativeServer ns = { S->text_rt, &S->base, S->prefix_cache };
        return native_prefill_chat(&ns, rq, alive, client, out_cached, out_prefilled);
    }
    if (!S->m) return 0;
    ChatResult tmp; memset(&tmp, 0, sizeof tmp);
    if (!srv_tools_ok(S, rq, &tmp)) return 0;
    Tools *tl = rq->tools && cJSON_GetArraySize(rq->tools) ? tools_from_defs(rq->tools) : NULL;
    if (tl && !tools_count(tl)) { tools_free(tl); tl = NULL; }
    int thinking_on = 0; char emsg[64], err[200] = "";
    srv_effort(S, rq, &thinking_on, emsg, sizeof emsg);
    Toks P = {0}; int se = 0, be = 0;
    if (srv_render(S, rq, tl, thinking_on, emsg, &P, &se, &be, NULL, NULL, err, sizeof err) != 0) {
        free(P.v); tools_free(tl); return 0;
    }
    int target_n = be > 12 ? be - 4 : 0;
    int max_ctx = model_ctx(S->m) - 64;
    if (target_n > max_ctx) target_n = max_ctx;
    if (target_n >= 16 && target_n < P.n) {
        Toks P_sub = {0};
        P_sub.v = P.v;
        P_sub.n = target_n + 1;
        P_sub.cap = P.cap;
        int from = srv_prepare(S, &P_sub, NULL);
        if (from >= 0 && target_n > from) {
            SrvPrefillStop sc = { alive, client };
            int rc = model_prefill_mm(S->m, P.v + from, target_n - from,
                                      NULL, NULL, NULL, NULL, srv_prefill_stop, &sc);
            if (rc == 0) {
                if (srv_set_live(S, P.v, target_n) == 0) {
                    if (out_cached) *out_cached = from;
                    if (out_prefilled) *out_prefilled = target_n - from;
                }
            } else {
                srv_discard_live(S);
            }
        } else if (from >= 0) {
            if (out_cached) *out_cached = from;
        }
    }
    free(P.v);
    tools_free(tl);
    return 0;
}

/* Clamp KV reuse position `from` whenever resident live images differ in (at, hash)
   from the current request's images, or whenever `from` lands inside an image span. */
static int srv_img_clamp_from(Srv *S, int from, const Images *im, const uint64_t *hashes) {
    if (from <= 0) return 0;
    if (!im->n && !S->nlive_img) return from;
    int limit = from;
    int ni = 0, nl = 0;
    while (ni < im->n && im->s[ni].at < limit) {
        if (nl < S->nlive_img && S->live_img[nl].at == im->s[ni].at && S->live_img[nl].hash == hashes[ni]) {
            int span_end = im->s[ni].at + im->s[ni].rows * im->s[ni].cols;
            if (span_end > limit) {
                if (im->s[ni].at < limit) limit = im->s[ni].at;
                break;
            }
            ni++; nl++;
        } else {
            int cut = im->s[ni].at;
            if (nl < S->nlive_img && S->live_img[nl].at < cut) cut = S->live_img[nl].at;
            if (cut < limit) limit = cut;
            break;
        }
    }
    if (nl < S->nlive_img && S->live_img[nl].at < limit) limit = S->live_img[nl].at;
    if (limit >= from) return from;
    if (limit > 0 && model_truncatable(S->m) && !model_truncate(S->m, limit)) {
        S->nlive = limit;
        int keep = 0;
        while (keep < S->nlive_img && S->live_img[keep].at < limit) keep++;
        S->nlive_img = keep;
        return limit;
    }
    model_reset(S->m);
    S->nlive = 0;
    S->nlive_img = 0;
    S->cur_slot = -1;
    return 0;
}

static int srv_ctx_shift_enabled(void) {
    const char *e = env_get("CTX_SHIFT");
    return !(e && !strcmp(e, "0"));
}

/* Drop the oldest non-system turn group (one user message plus any following
   assistant/tool messages before the next user message), preserving all system
   /developer messages and at least the final user turn. */
static cJSON *srv_trim_oldest_group(const cJSON *msgs, int *out_dropped) {
    if (out_dropped) *out_dropped = 0;
    if (!cJSON_IsArray(msgs)) return NULL;
    int n = cJSON_GetArraySize(msgs);
    int first_non_sys = -1, next_user = -1, last_user = -1;
    for (int i = 0; i < n; ++i) {
        const cJSON *m = cJSON_GetArrayItem(msgs, i);
        const char *role = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(m, "role"));
        if (!role) continue;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) continue;
        if (first_non_sys < 0) first_non_sys = i;
        else if (next_user < 0 && !strcmp(role, "user")) next_user = i;
        if (!strcmp(role, "user")) last_user = i;
    }
    if (first_non_sys < 0 || next_user < 0 || last_user <= first_non_sys) return NULL;
    cJSON *out = cJSON_CreateArray();
    if (!out) return NULL;
    int dropped = 0;
    for (int i = 0; i < n; ++i) {
        if (i >= first_non_sys && i < next_user) {
            ++dropped;
            continue;
        }
        cJSON *cp = cJSON_Duplicate(cJSON_GetArrayItem(msgs, i), 1);
        if (!cp) { cJSON_Delete(out); return NULL; }
        cJSON_AddItemToArray(out, cp);
    }
    if (out_dropped) *out_dropped = dropped;
    return out;
}

static int srv_chat_core(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res, ModelProfile *pf) {
    Srv *S = (Srv *)user; Model *m = S->m;
    const Tokenizer *tok = model_tokenizer(m);
    double t_start = now_sec();
    memset(res, 0, sizeof *res);
    res->first_model_answer_s = -1;
    if (S->base.latency_history) res->latency.lookup = OBS_UNKNOWN_SCOPE;
    if (!srv_tools_ok(S, rq, res)) return -1;
    Tools *tl = rq->tools && cJSON_GetArraySize(rq->tools) ? tools_from_defs(rq->tools) : NULL;
    if (tl && !tools_count(tl)) { tools_free(tl); tl = NULL; }
    int thinking_on; char emsg[64], err[200] = "";
    srv_effort(S, rq, &thinking_on, emsg, sizeof emsg);
    Toks P = {0}; Images im = {0}; uint64_t img_hashes[16] = {0}; int sys_end = 0, base_end = 0;
    if (srv_render(S, rq, tl, thinking_on, emsg, &P, &sys_end, &base_end, &im, img_hashes, err, sizeof err)) {
        res->status = 400; snprintf(res->error, sizeof res->error, "%s", err);
        srv_img_free(&im); free(P.v); tools_free(tl); return -1;
    }
    SrvScope scope = {NULL, rq->latency_anthropic ? 2 : 1};
    int scoped = S->base.shared_prefix_pages && !im.n;
    if (!scoped && srv_ctx_shift_enabled()) {
        int ctx_max = model_ctx(m);
        int want_room = (rq->max_tokens > 0 && rq->max_tokens < 256) ? rq->max_tokens : 256;
        if (want_room > ctx_max / 4) want_room = ctx_max / 4;
        if (want_room < 32) want_room = 32;
        if (ctx_max - P.n - 1 < want_room) {
            ChatRequest rq_trim = *rq;
            cJSON *cur_msgs = NULL;
            int total_dropped = 0;
            while (ctx_max - P.n - 1 < want_room) {
                int dropped = 0;
                cJSON *next_msgs = srv_trim_oldest_group(cur_msgs ? cur_msgs : rq->messages, &dropped);
                if (!next_msgs || dropped <= 0) { cJSON_Delete(next_msgs); break; }
                rq_trim.messages = next_msgs;
                Toks P2 = {0}; Images im2 = {0}; uint64_t h2[16] = {0}; int se2 = 0, be2 = 0; char err2[200] = "";
                if (srv_render(S, &rq_trim, tl, thinking_on, emsg, &P2, &se2, &be2, &im2, h2, err2, sizeof err2) != 0) {
                    srv_img_free(&im2); free(P2.v); cJSON_Delete(next_msgs); break;
                }
                srv_img_free(&im); free(P.v);
                P = P2; im = im2; memcpy(img_hashes, h2, sizeof img_hashes);
                sys_end = se2; base_end = be2;
                cJSON_Delete(cur_msgs); cur_msgs = next_msgs;
                total_dropped += dropped;
            }
            cJSON_Delete(cur_msgs);
            if (total_dropped > 0)
                fprintf(stderr, "[context-shift: trimmed %d oldest messages -> %d/%d prompt tokens]\n",
                        total_dropped, P.n, ctx_max);
        }
    }
    if (pf) pf->prompt_tokens = P.n;
    if (scoped && S->prefix_cache && !tl && rq->cache_scope && !g_dlm &&
        !P.has_mm && !P.is_emb && !P.pos3 && model_snap_scoped_supported(m)) scope.key = rq->cache_scope;
    if (!scoped) { const char *dump = env_get("SERVER_DUMP");   /* test hook: VKLLM_SERVER_DUMP=file keeps the ids of the last rendered prompt */
      FILE *df = dump ? fopen_utf8(dump, "wb") : NULL;
      if (df) { for (int i = 0; i < P.n; i++) fprintf(df, "%d%c", P.v[i], i + 1 < P.n ? ' ' : '\n'); fclose(df); } }
    Settings ss = S->base;
    if (rq->temperature >= 0) ss.temperature = rq->temperature;
    if (rq->top_p > 0) ss.top_p = rq->top_p;
    if (rq->top_k >= 0) ss.top_k = rq->top_k;
    if (rq->has_presence) ss.presence_penalty = rq->presence_penalty;
    int room = model_ctx(m) - P.n - 1;
    if (room < 1) {
        res->delivery.end = CHAT_END_CONTEXT;
        res->delivery.json = rq->observe_json ? CHAT_JSON_MISSING : CHAT_JSON_NOT_REQUESTED;
        delivery_finish(&res->delivery);
        res->status = 400; snprintf(res->error, sizeof res->error, "the prompt is %d tokens but the context is %d (start the server with --context N)", P.n, model_ctx(m));
        srv_img_free(&im); free(P.v); tools_free(tl); return -1;
    }
    int requested_cap = rq->max_tokens > 0 ? rq->max_tokens : ss.max_tokens;
    int context_cap = requested_cap <= 0 || requested_cap > room;
    ss.max_tokens = context_cap ? room : requested_cap;
    ss.quiet = 1;
    if (rq->seed >= 0) rng_state = (uint64_t)rq->seed * 0x9E3779B97F4A7C15ULL ^ 0x5DEECE66DULL;

    /* Freeze the conditional forecast table before any cache or model work.
       Pick the realized cache branch without feeding actuals into this prior. */
    const AutoLatencyBook *book = rq->latency_book;
    LatencyCache hcache = {LH_RESIDENT, 0, 0, 0, -1};
    uint64_t hkey = 0;
    int history_tools = 0;
    if (ss.latency_history && !scoped) {
        double begin = now_sec();
        history_tools = tl ? tools_count(tl) : 0;
        int power = history_power();
        hkey = latency_request_scope(m, &ss, rq->latency_anthropic ? LH_ANTHROPIC : LH_OPENAI,
                                     rq->stream, rq->want_reasoning, thinking_on, history_tools,
                                     tl && !(g_tools_xml || g_tools_json) && ss.tool_filter,
                                     rq->nstop, rq->observe_json, rq->effort[0] ? rq->effort : S->effort_default,
                                     rq->seed, S->prefix_cache, S->max_slots, power);
        if (hkey) {
            res->latency.lookup = rq->latency_lookup ? rq->latency_lookup : OBS_NO_ACCESS;
            res->latency.generation = rq->latency_generation;
            res->latency.power = power;
        }
        res->latency_history_overhead = now_sec() - begin;
    }
    /* what the model has read already */
    double tp0 = now_sec();
    if (pf) pf->phase = MP_CACHE;
    int hit_slot = -1, split_pos = 0;
    int from = scoped ? srv_prepare_scoped(S,&P,scope,&hcache,&hit_slot) :
        srv_prepare_ex(S,&P,hkey || ss.sustained_policy ? &hcache : NULL,&split_pos);
    if (from<0) {
        srv_discard_live(S);
        res->status=500;
        snprintf(res->error,sizeof res->error,"conversation restore failed, retry with a fresh prompt");
        srv_img_free(&im); free(P.v); tools_free(tl);
        return -1;
    }
    if (!scoped && (im.n || S->nlive_img)) from = srv_img_clamp_from(S, from, &im, img_hashes);
    double restored = now_sec();
    int cached = from;
    int snap_min = scoped ? 16 : srv_snap_min_tokens(S);
    if (hkey) {
        double begin = now_sec();
        if (hcache.unknown || (hcache.attempts && !cached)) res->latency.lookup = OBS_UNKNOWN_SCOPE;
        else {
            int split = S->prefix_cache && from < sys_end && sys_end >= snap_min && sys_end < P.n;
            int take = split && !(S->ckpt && S->ckpt_n == sys_end &&
                                   !memcmp(S->ckpt_tok, P.v, sizeof(int) * (size_t)sys_end));
            const int mode[] = {latency_bucket(hcache.restored_rows), split ? latency_bucket(sys_end - from) : 0, take};
            hkey = auto_latency_hash(hkey, mode, sizeof mode);
            latency_prior_shape(&res->latency, book, hkey, P.n - cached, cached,
                                cached ? hcache.kind : LH_FRESH, history_tools);
            res->latency.restored = hcache.restored_rows;
            res->latency_restore_s = hcache.restore_s;
        }
        res->latency_history_overhead += now_sec() - begin;
    }
    if (pf) pf->cached_tokens = cached;
    double fresh_prefix_s = 0;
    ModelSnap *candidate = NULL;  /* unpublished until this request succeeds */
    ModelSnap *branch_cand = NULL;
    int branch_pos = 0;
    if (sink_gone((void *)sk)) {
        srv_discard_live(S);
        res->status = 499; srv_img_free(&im); free(P.v); tools_free(tl); return -1;
    }
    int img_before_sys = (im.n > 0 && im.s[0].at < sys_end);
    if (S->prefix_cache && (!scoped || scope.key) && !img_before_sys && from < sys_end && sys_end >= snap_min && sys_end < P.n) {
        /* Read and capture the legal root checkpoint before decoding.
           No split or cache metadata is touched on ineligible scoped turns. */
        /* The generation hook does not yet exist: poll this request's own sink. */
        double pf0 = now_sec();
        if (pf) pf->phase = MP_PROMPT;
        int pref = model_prefill_mm(m, P.v+from, sys_end-from, NULL,NULL,NULL,NULL,sink_gone,(void *)sk);
        fresh_prefix_s = now_sec() - pf0;
        if (pf) pf->prompt_s = fresh_prefix_s;
        if (pref || sink_gone((void *)sk)) {
            res->status = pref == MODEL_PREFILL_CANCELLED || sink_gone((void *)sk) ? 499 : 500;
            snprintf(res->error, sizeof res->error, "%s",
                     pref == MODEL_KV_IO_ERROR ? kv_io_error : "prefix prefill interrupted or failed");
            srv_discard_live(S); srv_img_free(&im); free(P.v); tools_free(tl); return -1;
        }
        from = sys_end;
        if (!(S->ckpt && (!scoped || srv_scope_equal(&S->ckpt_scope,scope)) &&
              S->ckpt_n == sys_end && !memcmp(S->ckpt_tok, P.v, sizeof(int) * (size_t)sys_end))) {
            if (pressure_ckpt_optional(S) && observed_pressure.state == SYS_PRESSURE_LOW)
                fprintf(stderr,"MEMORY action=skip-optional-checkpoint reason=host-pressure\n");
            else {
                if (pf) pf->phase = MP_CACHE;
                candidate = scoped ? srv_shared_take(S,scope,P.v,sys_end,NULL,NULL,0,NULL) : model_snap_take(m);
                if (S->base.memory_pressure) model_runtime_set(m,MODEL_RT_CANDIDATE,model_snap_capacity(candidate));
            }
        }
    }
    /* M6.2 / C3.2: cross-client content-hashed interior Radix checkpoints (base_end + split_pos + 4K block anchors for recurrent models). */
    if (!scoped && srv_radix_enabled(S) && !(pressure_ckpt_optional(S) && observed_pressure.state == SYS_PRESSURE_LOW)) {
        int anchors[10], na = 0;
        if (base_end >= from + snap_min && base_end < P.n && !(im.n > 0 && im.s[0].at < base_end))
            anchors[na++] = base_end;
        if (split_pos >= from + snap_min && split_pos < P.n && split_pos != base_end && !(im.n > 0 && im.s[0].at < split_pos))
            anchors[na++] = split_pos;
        if (!model_truncatable(m) && P.n - from >= 2048) {
            int stride = 4096;
            for (int ap = ((from / stride) + 1) * stride; ap < P.n - snap_min && na < 10; ap += stride) {
                if (im.n > 0 && im.s[0].at < ap) break;
                int dup = 0;
                for (int j = 0; j < na; j++) if (anchors[j] == ap) dup = 1;
                if (!dup) anchors[na++] = ap;
            }
        }
        for (int i = 1; i < na; i++) {
            int key = anchors[i], j = i - 1;
            while (j >= 0 && anchors[j] > key) { anchors[j + 1] = anchors[j]; j--; }
            anchors[j + 1] = key;
        }
        for (int ai = 0; ai < na; ai++) {
            int ap = anchors[ai];
            if (ap <= from) continue;
            double pf1 = now_sec();
            if (pf) pf->phase = MP_PROMPT;
            int pref = model_prefill_mm(m, P.v + from, ap - from, NULL, NULL, NULL, NULL, sink_gone, (void *)sk);
            fresh_prefix_s += now_sec() - pf1;
            if (pf) pf->prompt_s = fresh_prefix_s;
            if (pref || sink_gone((void *)sk)) {
                model_snap_free(candidate);
                model_snap_free(branch_cand);
                res->status = pref == MODEL_PREFILL_CANCELLED || sink_gone((void *)sk) ? 499 : 500;
                snprintf(res->error, sizeof res->error, "%s",
                         pref == MODEL_KV_IO_ERROR ? kv_io_error : "prefix prefill interrupted or failed");
                srv_discard_live(S); srv_img_free(&im); free(P.v); tools_free(tl); return -1;
            }
            from = ap;
            if (pf) pf->phase = MP_CACHE;
            ModelSnap *asnap = model_snap_take(m);
            if (asnap) {
                if (ap == split_pos && !branch_cand) {
                    branch_cand = asnap; branch_pos = ap; S->radix_branches++;
                } else {
                    srv_radix_put(S, asnap, P.v, ap, NULL, 0, 1);
                    S->radix_branches++;
                }
            }
        }
    }
    double pre_s = now_sec() - tp0;

    Toks suffix = {0};
    for (int i = from; i < P.n; i++) tk_push(&suffix, P.v[i]);
    CallState cs; memset(&cs, 0, sizeof cs);
    cs.tools = tl; cs.m = m; cs.thinking = thinking_on != 0;
    cs_init_eos(&cs);
    GbnfGrammar *req_gram = NULL;
    if (g_tls_req_gram.active) {
        char gerr[256] = "";
        req_gram = srv_compile_req_grammar(g_tls_req_gram.gbnf, g_tls_req_gram.schema, g_tls_req_gram.json_obj, gerr, sizeof gerr);
        if (!req_gram) {
            res->status = 400;
            snprintf(res->error, sizeof res->error, "%s", gerr[0] ? gerr : "invalid structured output grammar");
            free(suffix.v); srv_img_free(&im); free(P.v); tools_free(tl);
            return -1;
        }
        cs.gbnf = gbnf_sampler_new(req_gram);
    }
    cs.filter = (g_tools_xml || g_tools_json || g_tool_fmt == TOOL_FMT_MISTRAL || (g_kind == CHAT_KIND_GEMMA4 && SP.tc < 0)) ? 0 : ss.tool_filter; cs.no_calls = 0;
    if (tl && rq->tool_choice > 0) {
        cs.force_call = rq->tool_choice;
        cs.allow_gemma_think = (g_kind == CHAT_KIND_GEMMA4 && g_gemma_think && SP.think >= 0);
        if (!g_tools_xml && !g_tools_json && g_tool_fmt != TOOL_FMT_MISTRAL && !(g_kind == CHAT_KIND_GEMMA4 && SP.tc < 0)) {
            cs.filter = 1;
        } else {
            if (g_tool_fmt == TOOL_FMT_MISTRAL) {
                const char *mtc = g_mis_tc >= 0 ? "" : "[TOOL_CALLS]";
                if (rq->tool_choice == 2 && rq->tool_choice_name[0])
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "%s[{\"name\": \"%s\", \"arguments\": ", mtc, rq->tool_choice_name);
                else
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "%s[{\"name\": \"", mtc);
            } else if (g_tools_json) {
                if (rq->tool_choice == 2 && rq->tool_choice_name[0])
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "{\"name\": \"%s\", \"parameters\": ", rq->tool_choice_name);
                else
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "{\"name\": \"");
            } else if (g_tools_xml) {
                if (rq->tool_choice == 2 && rq->tool_choice_name[0])
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "<function name=\"%s\">", rq->tool_choice_name);
                else
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "<function name=\"");
            } else {
                if (rq->tool_choice == 2 && rq->tool_choice_name[0])
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "<tool_call>\n<function=%s>\n", rq->tool_choice_name);
                else
                    snprintf(cs.force_pfx, sizeof cs.force_pfx, "<tool_call>\n<function=");
            }
            cs.force_pfx_len = (int)strlen(cs.force_pfx);
        }
    }
    Stream x; memset(&x, 0, sizeof x);
    x.tok = tok; x.sk = sk; x.stop = (const char (*)[64])rq->stop; x.nstop = rq->nstop; x.mode = thinking_on ? 0 : 1; x.t_first = x.t_answer = -1;
    x.xml = g_tools_xml && tl != NULL; x.tc_text = (g_kind == CHAT_KIND_GEMMA4 && SP.tc < 0 && tl != NULL); x.jsonf = g_tools_json && tl != NULL;
    x.mistral_tc = (g_tool_fmt == TOOL_FMT_MISTRAL && tl != NULL);
    x.profile = pf; x.profile_start = t_start;
    GenHook hook = {srv_tok, srv_stop, &x};
    Images suffix_im; memset(&suffix_im, 0, sizeof suffix_im);
    for (int k = 0; k < im.n; k++) {
        if (im.s[k].at >= from) {
            ImgSpan sp = im.s[k];
            sp.at -= from;
            suffix_im.s[suffix_im.n++] = sp;
            im.s[k].emb = NULL; /* ownership transferred to suffix_im (freed by generate) */
        }
    }
    SustainTurn turn_sustain;
    if (ss.sustained_policy) {
        memset(&turn_sustain,0,sizeof turn_sustain);
        turn_sustain.cached=cached; turn_sustain.processed=P.n-cached;
        turn_sustain.cache=hcache.unknown || (!cached && hcache.attempts) ? "restore-unknown" :
            cached ? (hcache.kind==LH_RESTORED || hcache.kind==LH_RESTORED_TRUNCATED ?
                        "prefix-restored" : "prefix-resident") : from ? "split-fresh-kv" : "fresh-kv";
        /* Queue delay is attached by server.c after this callback. Observe
           hosts/requests here, but do not learn from an unknown queue regime. */
        turn_sustain.reason="server-observation-only";
        srv_sustained=&turn_sustain;
    }
    const char *last_user_text = NULL;
    if (cJSON_IsArray(rq->messages)) {
        int nmsg = cJSON_GetArraySize(rq->messages);
        for (int i = nmsg - 1; i >= 0; i--) {
            const cJSON *msg = cJSON_GetArrayItem(rq->messages, i);
            const cJSON *mr = cJSON_GetObjectItemCaseSensitive(msg, "role");
            const cJSON *mc = cJSON_GetObjectItemCaseSensitive(msg, "content");
            if (cJSON_IsString(mr) && !strcmp(mr->valuestring, "user") && cJSON_IsString(mc)) {
                last_user_text = mc->valuestring;
                break;
            }
        }
    }
    g_turn_user_text = last_user_text;
    g_turn_effort = rq->effort[0] ? rq->effort : S->effort_default;
    g_hook = &hook;
    int stop = generate(m, &ss, &suffix, &suffix_im, S->logits, thinking_on, &S->st, (tl || cs.gbnf) ? &cs : NULL);
    gbnf_sampler_free(cs.gbnf); cs.gbnf = NULL;
    gbnf_grammar_free(req_gram); req_gram = NULL;
    res->spec_drafted = (int)S->st.drafted;
    res->spec_accepted = (int)S->st.accepted;
    res->spec_rounds = (int)S->st.steps;
    res->spec_kind = S->st.kind;
    g_hook = NULL;
    g_turn_user_text = NULL;
    g_turn_effort = NULL;
    srv_sustained=NULL;
    if (stop >= 0 && !srv_stop(&x)) st_end(&x);   /* never flush held answer text after a hard failure */
    else utf_boundary(&x.utf, x.mode);
    ChatDelivery *outcome = &res->delivery;
    outcome->end = context_cap && g_gt.end == CHAT_END_BUDGET ? CHAT_END_CONTEXT : g_gt.end;
    outcome->reasoning = x.has_reasoning;  /* independent of whether the API exposes thoughts */
    outcome->interrupted_utf8 = x.utf.interrupted;  /* bitset of affected routes */
    outcome->incomplete_tool = g_gt.partial_tool && (cs.bare != 3 || x.jstate == 1);
    size_t answer_n = x.text.n;  /* only model text, never legacy tool error diagnostics */
    if (pf) {
        pf->phase = MP_CACHE;
        if (g_gt.first_internal >= 0) pf->first_sample_s = g_gt.first_internal - t_start;
    }
    int pos = model_pos(m);
    uint64_t budget_reclaimed = 0;
    res->cached_tokens = cached; res->prompt_tokens = P.n; res->completion_tokens = x.ngen;
    if (res->latency.lookup) {
        if (hkey && latency_file_stamp(m) != latency_runtime.file_stamp)
            res->latency.lookup = OBS_UNKNOWN_SCOPE;
        res->latency.cached = cached;
        res->latency.processed = P.n - cached;
        res->latency.committed = g_gt.n_gen;
    }
    res->prefill_s = pre_s + g_gt.prefill_s; res->decode_s = g_gt.decode_s;
    res->restore_s = restored - tp0;
    res->fresh_prefill_s = fresh_prefix_s + g_gt.prefill_s;   /* excludes prefix snapshot creation */
    if (P.n - cached >= 32 && res->fresh_prefill_s > 1e-4) {
        double tps = (double)(P.n - cached) / res->fresh_prefill_s;
        if (tps > 1.0 && tps < 100000.0)
            S->ema_prefill_tps = S->ema_prefill_tps > 0.0 ?
                (0.75 * S->ema_prefill_tps + 0.25 * tps) : tps;
    }
    res->first_internal_s = g_gt.first_internal >= 0 ? g_gt.first_internal - t_start : -1;
    res->ttft_s = (x.t_first >= 0 ? x.t_first : now_sec()) - t_start;
    free(suffix.v);
    if (stop == GEN_CANCELLED || (stop >= 0 && srv_stop(&x))) {
        /* A textual stop is a successful completion, unlike a dead peer. Neither
           may publish a partial turn, pending MTP row, tool call or cache slot. */
        srv_discard_live(S);
        if (x.stopped && !sink_gone((void *)sk)) {
            outcome->end = CHAT_END_STOP_SEQUENCE;
            snprintf(res->finish,sizeof res->finish,"stop");
        } else {
            outcome->end = CHAT_END_CANCELLED;
            res->status=499; snprintf(res->error,sizeof res->error,"client disconnected");
        }
        goto done;
    }
    if (stop < 0) {
        outcome->end = CHAT_END_ERROR;
        res->status = 500;
        snprintf(res->error, sizeof res->error, "%s",
                 stop == GEN_KV_IO_ERROR ? kv_io_error :
                 stop == GEN_SS_ERROR ? "SoloSpec generation failed; model state discarded" : "generation failed");
        srv_discard_live(S);
        goto done;
    }
    /* the model's state is the prompt and what it wrote (the word it did not get to read is not in it) */
    if ((!scoped || scope.key) && pos >= P.n && pos - P.n <= x.ngen) {
        if (pos > S->caplive) {
            int cap = pos <= INT_MAX - 4096 ? pos + 4096 : pos;
            int *live = (size_t)cap <= SIZE_MAX / sizeof *live ?
                (int *)realloc(S->live, sizeof *live * (size_t)cap) : NULL;
            if (live) { S->live = live; S->caplive = cap; }
        }
        if (pos <= S->caplive) {
            memcpy(S->live,P.v,sizeof(int)*(size_t)P.n);
            if (pos > P.n) memcpy(S->live+P.n,x.gen,sizeof(int)*(size_t)(pos-P.n));
            S->nlive = pos;
            S->nlive_img = im.n;
            for (int k = 0; k < im.n; k++) S->live_img[k] = (SrvImgTag){ im.s[k].at, img_hashes[k] };
        } else { model_reset(m); S->nlive=0; S->nlive_img=0; }
    } else { model_reset(m); S->nlive = 0; S->nlive_img = 0; }
    /* tool calls */
    cJSON *calls = cJSON_CreateArray();
    for (int i = 0; i < cs.ncalls; i++) {
        if (sink_gone((void *)sk)) break;
        ToolCall c;
        server_json_enter();
        int bad = !tl || tools_parse(tl, cs.calls[i], &c);
        server_json_leave();
        if (bad) {
            outcome->incomplete_tool = 1;
            if (tl) { char b[300]; snprintf(b, sizeof b, "\n[tool call not understood: %.200s]", c.error ? c.error : ""); sb_add(&x.text, b); sk->text(sk->u, b, strlen(b)); tools_call_free(&c); }
            continue;
        }
        grammar_valid(&cs, i);
        char id[40]; snprintf(id, sizeof id, "call_%08x%04x", (unsigned)(rng_next() & 0xffffffffu), (unsigned)(rng_next() & 0xffff));
        cJSON *o = cJSON_CreateObject();
        cJSON_AddStringToObject(o, "id", id); cJSON_AddStringToObject(o, "name", tools_name(tl, c.tool)); cJSON_AddStringToObject(o, "arguments", c.args);
        cJSON_AddItemToArray(calls, o);
        sk->tool_call(sk->u, cJSON_GetArraySize(calls) - 1, id, tools_name(tl, c.tool), c.args);
        ++outcome->tools;   /* routed, not an assertion of socket acknowledgement */
        tools_call_free(&c);
    }
    snprintf(res->finish, sizeof res->finish, "%s", cJSON_GetArraySize(calls) ? "tool_calls" : x.stopped ? "stop" : (stop == SP.im_end || stop == SP.eot || stop == g_eom) ? "stop" : "length");
    if (sink_gone((void *)sk)) {
        cJSON_Delete(calls); srv_discard_live(S); res->status=499;
        outcome->end = CHAT_END_CANCELLED; goto done;
    }
    if (scoped) {
        ModelSnap *end = NULL;
        int *end_ids = NULL, *root_ids = NULL, end_budget = 0;
        if (scope.key && S->slots && S->nlive == pos && pos > 0)
            end = srv_shared_take(S,scope,S->live,pos,candidate,P.v,sys_end,&end_budget);
        if (end) end_ids = (int *)malloc(sizeof *end_ids * (size_t)pos);
        if (candidate) root_ids = (int *)malloc(sizeof *root_ids * (size_t)sys_end);
        if (S->base.memory_pressure)
            model_runtime_set(m,MODEL_RT_CANDIDATE,pressure_add(pressure_snapshot(candidate,root_ids,sys_end),
                                                                pressure_snapshot(end,end_ids,pos)));
        if (sink_gone((void *)sk)) {
            free(root_ids); free(end_ids); model_snap_free(end);
            cJSON_Delete(calls); srv_discard_live(S); res->status=499;
            outcome->end = CHAT_END_CANCELLED; goto done;
        }
        if (hit_slot >= 0) S->slots[hit_slot].last = ++S->srv_clock;
        if (root_ids) {
            memcpy(root_ids,P.v,sizeof *root_ids * (size_t)sys_end);
            srv_drop_root(S); S->ckpt_tok=root_ids; S->ckpt_n=sys_end;
            S->ckpt=candidate; candidate=NULL;
            srv_scope_set(&S->ckpt_scope,scope);
        }
        if (end_ids) {
            memcpy(end_ids,S->live,sizeof *end_ids * (size_t)pos);
            SrvSlot *dst = &S->slots[srv_slot_lru(S)];
            srv_drop_slot(dst);
            dst->tok=end_ids; dst->snap=end; dst->n=pos; dst->last=++S->srv_clock;
            srv_scope_set(&dst->scope,scope);
            end = NULL;
        }
        model_snap_free(end);
        model_snap_free(branch_cand);
    model_snap_free(candidate); candidate = NULL;
        if (end_budget)
            budget_reclaimed = srv_shared_make_room(S);
        srv_discard_live(S); /* the scoped snapshot is the only resumable state */
        if (S->base.memory_pressure) model_runtime_set(m,MODEL_RT_CANDIDATE,0);
        pressure_parked(S);
    } else if (S->prefix_cache) {
        /* Stage caches before publishing. Snapshot serialization can be slow enough
           for a client to disappear while it runs. */
        if (srv_radix_enabled(S)) {
            ModelSnap *leaf = NULL;
            if (S->nlive >= snap_min && S->nlive < model_ctx(m) && model_pos(m) == S->nlive &&
                !(pressure_ckpt_optional(S) && observed_pressure.state == SYS_PRESSURE_LOW))
                leaf = model_snap_take(m);
            int *ids = candidate ? (int *)malloc(sizeof *ids * (size_t)sys_end) : NULL;
            if (sink_gone((void *)sk)) {
                free(ids); model_snap_free(leaf); cJSON_Delete(calls);
                srv_discard_live(S); res->status=499; outcome->end=CHAT_END_CANCELLED;
                goto done;
            }
            if (ids) {
                /* Preserve previous system root inside the Radix tree before switching S->ckpt. */
                if (S->ckpt && S->ckpt_tok && S->ckpt_n > 0) {
                    srv_radix_put(S, S->ckpt, S->ckpt_tok, S->ckpt_n, NULL, 0, 1);
                    free(S->ckpt_tok);
                    S->ckpt = NULL; S->ckpt_tok = NULL; S->ckpt_n = 0;
                }
                memcpy(ids, P.v, sizeof *ids * (size_t)sys_end);
                S->ckpt_tok = ids; S->ckpt_n = sys_end; S->ckpt = candidate; candidate = NULL;
                if (S->base.memory_pressure) model_runtime_set(m, MODEL_RT_CANDIDATE, 0);
            }
            if (branch_cand) {
                srv_radix_put(S, branch_cand, P.v, branch_pos, NULL, 0, 1);
                branch_cand = NULL;
            }
            if (leaf) {
                srv_radix_put(S, leaf, S->live, S->nlive, S->live_img, S->nlive_img, 0);
            }
            S->cur_slot = -1;
            pressure_parked(S);
        } else {
            int i=S->max_slots>1 ? (S->cur_slot>=0 ? S->cur_slot : srv_slot_lru(S)) : -1;
            SrvSlot next={0};
            if (i>=0 && S->nlive>0 && S->nlive<model_ctx(m) && model_pos(m)==S->nlive &&
                (size_t)S->nlive<=SIZE_MAX/sizeof(int)) {
                next.tok=malloc(sizeof(int)*(size_t)S->nlive);
                if (next.tok && (next.snap=model_snap_take(m))!=NULL) {
                    next.n=S->nlive;
                    memcpy(next.tok,S->live,sizeof(int)*(size_t)next.n);
                    next.pfx_n=next.n<64?next.n:64;
                    next.pfx=srv_pfx_hash(next.tok,next.n,next.pfx_n);
                    next.nimgs=S->nlive_img;
                    if (next.nimgs>0) memcpy(next.imgs,S->live_img,sizeof(SrvImgTag)*(size_t)next.nimgs);
                }
            }
            int *ids = candidate ? (int *)malloc(sizeof *ids * (size_t)sys_end) : NULL;
            if (sink_gone((void *)sk)) {
                free(ids); srv_drop_slot(&next); cJSON_Delete(calls);
                srv_discard_live(S); res->status=499; outcome->end=CHAT_END_CANCELLED;
                goto done;
            }
            S->cur_slot=-1;
            if (next.snap) {
                next.last=++S->srv_clock;
                srv_drop_slot(&S->slots[i]);
                S->slots[i]=next;
                S->cur_slot=i;
            } else free(next.tok);
            if (ids) {
                memcpy(ids,P.v,sizeof *ids * (size_t)sys_end);
                free(S->ckpt_tok); model_snap_free(S->ckpt);
                S->ckpt_tok=ids; S->ckpt_n=sys_end; S->ckpt=candidate; candidate=NULL;
                if (S->base.memory_pressure) {
                    model_runtime_set(m,MODEL_RT_CANDIDATE,0);
                }
            }
            pressure_parked(S);
        }
    }
    int replay_bare = cs.bare == 3 && !outcome->tools ? 0 : cs.bare;
    size_t replay_n = delivery_text_end(x.text.s, answer_n, replay_bare, outcome->tools || outcome->incomplete_tool);
    if (!scoped && S->prefix_cache && !x.stopped && S->nlive == pos && pos > base_end &&
        (outcome->tools || delivery_visible(x.text.s, replay_n))) {   /* not a reasoning-only/empty key */
        char *key = srv_key(x.text.s ? x.text.s : "", calls);
        srv_remember(S,key,base_end,rq->latency_anthropic);
    }
    cJSON_Delete(calls);
done:
    outcome->incomplete_tool |= cs.ncalls > outcome->tools;
    answer_n = delivery_text_end(x.text.s, answer_n, cs.bare == 3 && !outcome->tools ? 0 : cs.bare,
                                  outcome->tools || outcome->incomplete_tool);
    outcome->visible = delivery_visible(x.text.s, answer_n);
    if (outcome->visible && x.t_answer >= 0) res->first_model_answer_s = x.t_answer - t_start;
    outcome->json = delivery_json(x.text.s, answer_n, rq->observe_json);
    delivery_finish(outcome);
    if (res->status && res->status != 499) { outcome->outcome = CHAT_OUTPUT_ERROR; outcome->useful = 0; }
    grammar_report(&cs, !res->status && stop >= 0 && !(outcome->interrupted_utf8 & (1 << 2)), t_start, "http-engine");
    if (ss.sustained_policy) sustain_finish(&turn_sustain,m,!res->status && outcome->useful &&
                    !outcome->interrupted_utf8 && (outcome->end==CHAT_END_EOS || outcome->end==CHAT_END_BUDGET),
                    g_gt.n_gen,res->first_model_answer_s,res->fresh_prefill_s,1);
    model_snap_free(branch_cand);
    model_snap_free(candidate);
    if (S->base.memory_pressure) model_runtime_set(m,MODEL_RT_CANDIDATE,0);
    if (scoped) {
        if (S->nlive) { discard_turn(m); S->nlive=0; }
        fprintf(stderr,"SHARED_PAGES mode=%s unique_page_bytes=%" PRIu64 " duplicate_kv_bytes_avoided=%" PRIu64
                       " retained_bytes=%" PRIu64 " budget_reclaimed_bytes=%" PRIu64
                       " cached_tokens=%d restore_ms=%.3f\n",
                scope.key ? "scoped" : "fresh",model_snap_page_bytes(m),model_snap_page_savings(m),
                srv_shared_used(S),budget_reclaimed,cached,hcache.restore_s < 0 ? -1.0 : 1000*hcache.restore_s);
    }
    srv_img_free(&im);
    free(P.v); free(x.gen); free(x.hold); free(x.text.s);
    for (int i = 0; i < cs.ncalls; i++) free(cs.calls[i]);
    free(cs.buf);
    tools_free(tl);
    S->served++;
    return res->status ? -1 : 0;
}

static int srv_chat_observe(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res, ModelProfile *pf) {
    Srv *S = user;
    uint64_t reclaimed = 0;
    if (S->base.memory_pressure) {
        model_runtime_begin(S->m);
        pressure_parked(S);
        int low = pressure_sample() == SYS_PRESSURE_LOW;
#ifdef VKLLM_METAL
        if (low) model_release_apple_workspace(S->m);
#endif
        if (low && pressure_ckpt_optional(S) && (S->ckpt || S->radix_bytes)) {
            /* No request can currently borrow ckpt/radix: the engine serializes this
               boundary. Live model and parked conversations are not reclaimed. */
            reclaimed=pressure_add(srv_drop_root(S),srv_radix_clear(S));
            pressure_parked(S);
        }
    }
    uint64_t saved_rng=rng_state;
    int rc = srv_chat_core(user, rq, sk, res, pf);
    if (rq->seed>=0 || rc || res->status) rng_state=saved_rng;
    model_gpu_evidence(S->m,g_dlm,(rc || res->status)?"http-failed":"http-complete");
    sys_memory_report("text-http","turn-end");
    if (sys_memory_reporting())
        fprintf(stderr,"MEMORY_SESSION units=bytes parked=%" PRIu64 " shared_pages=%" PRIu64
                " live_id_capacity=%" PRIu64 " slots=%d\n",srv_parked(S),
                model_snap_page_bytes(S->m),(uint64_t)S->caplive*sizeof(int),S->max_slots);
    if (S->base.memory_pressure) {
        pressure_parked(S);
        uint64_t eligible=pressure_ckpt_optional(S) ? pressure_snapshot_reclaim(S->ckpt,S->ckpt_tok,S->ckpt_n) : 0;
        pressure_report(S->m,"http-turn",eligible,reclaimed);
        model_runtime_end(S->m);
    }
    if (res->delivery.end == CHAT_END_UNSET && (rc || res->status)) {
        res->delivery.end = res->status == 499 ? CHAT_END_CANCELLED : CHAT_END_ERROR;
        res->delivery.json = rq->observe_json ? CHAT_JSON_MISSING : CHAT_JSON_NOT_REQUESTED;
        delivery_finish(&res->delivery);
    }
    return rc;
}
static int srv_chat(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res) {
    Srv *s = (Srv *)user;
    if (s->text_rt) {
        if (srv_has_images(rq)) {
            memset(res, 0, sizeof *res);
            res->status = 400;
            snprintf(res->error, sizeof res->error, "this model does not support image input (switch to a vision model such as Qwen3.5 / Qwen4)");
            return -1;
        }
        NativeServer ns = { s->text_rt, &s->base, s->prefix_cache };
        return native_chat(&ns, rq, sk, res);
    }
    if (!s->m) {
        memset(res, 0, sizeof *res);
        res->status = 500;
        snprintf(res->error, sizeof res->error, "no active model is loaded");
        return -1;
    }
    if (!s->base.profile) return srv_chat_observe(user, rq, sk, res, NULL);
    ModelProfile p;
    profile_init(&p, s->m, 0, "http_generation");
    model_profile_capacity(&p, g_dlm);
    ModelProfile *prev = model_profile_bind(&p);
    double start = now_sec();
    int rc = srv_chat_observe(user, rq, sk, res, &p);
    p.status = res->status;
    p.cancelled = res->status == 499;
    p.total_s = now_sec() - start;
    model_profile_print();
    model_profile_bind(prev);
    return rc;
}

/* ================================================================ M12.2 True Continuous Batching (--serve --max-slots 2..8) */
#define CB_MAX_SLOTS 8
enum { CB_IDLE = 0, CB_PREFILL = 1, CB_DECODE = 2, CB_DONE = 3 };
typedef struct {
    int state, busy;
    int *hist; int nhist, hcap;
    int *prompt; int n_prompt, lcp;
    int donor_slot, donor_lcp;
    int seq_pos, next_tok, n_gen, max_tokens, slot_cap;
    int in_think, want_reasoning, has_visible, has_reasoning, stopped, cancelled, err_rc;
    Settings ss;
    uint64_t rng;
    uint8_t *seen;
    const ChatRequest *rq;
    const ChatSink *sk;
    ChatResult *res;
    double t_admit, t_prefill_end, t_first_tok, t_first_ans;
    char utf8[8]; int nutf8;
} SrvCbSlot;

typedef struct SrvContBatch {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv;
#endif
    int n_slots, slot_cap, vocab, stepping, announced;
    long prefix_clones, cloned_tokens;
    float *logits;
    Dist dist;
    SrvCbSlot slots[CB_MAX_SLOTS];
} SrvContBatch;

static void cb_lock(SrvContBatch *cb) {
#ifdef _WIN32
    EnterCriticalSection(&cb->mu);
#else
    pthread_mutex_lock(&cb->mu);
#endif
}
static void cb_unlock(SrvContBatch *cb) {
#ifdef _WIN32
    LeaveCriticalSection(&cb->mu);
#else
    pthread_mutex_unlock(&cb->mu);
#endif
}
static void cb_wait(SrvContBatch *cb) {
#ifdef _WIN32
    SleepConditionVariableCS(&cb->cv, &cb->mu, 50);
#else
    pthread_cond_wait(&cb->cv, &cb->mu);
#endif
}
static void cb_wake(SrvContBatch *cb) {
#ifdef _WIN32
    WakeAllConditionVariable(&cb->cv);
#else
    pthread_cond_broadcast(&cb->cv);
#endif
}
static SrvContBatch *srv_cb_create(int max_slots) {
    SrvContBatch *cb = (SrvContBatch *)calloc(1, sizeof *cb);
    if (!cb) return NULL;
#ifdef _WIN32
    InitializeCriticalSection(&cb->mu);
    InitializeConditionVariable(&cb->cv);
#else
    pthread_mutex_init(&cb->mu, NULL);
    pthread_cond_init(&cb->cv, NULL);
#endif
    cb->n_slots = max_slots > CB_MAX_SLOTS ? CB_MAX_SLOTS : (max_slots < 2 ? 2 : max_slots);
    return cb;
}
static void srv_cb_reset(Srv *S) {
    if (!S || !S->cb) return;
    SrvContBatch *cb = S->cb;
    for (int i = 0; i < CB_MAX_SLOTS; i++) {
        free(cb->slots[i].hist); cb->slots[i].hist = NULL;
        cb->slots[i].nhist = cb->slots[i].hcap = 0;
        cb->slots[i].state = CB_IDLE; cb->slots[i].busy = 0;
    }
    free(cb->logits); cb->logits = NULL;
    free(cb->dist.c); cb->dist.c = NULL; cb->dist.cap = 0;
    cb->vocab = 0; cb->slot_cap = 0; cb->announced = 0;
}
static void srv_cb_free(Srv *S) {
    if (!S || !S->cb) return;
    srv_cb_reset(S);
#ifdef _WIN32
    DeleteCriticalSection(&S->cb->mu);
#else
    pthread_mutex_destroy(&S->cb->mu);
    pthread_cond_destroy(&S->cb->cv);
#endif
    free(S->cb); S->cb = NULL;
}
void vkllm_srv_health_extra(void *user, cJSON *j) {
    Srv *S = (Srv *)user;
    if (!S || !j) return;
    int rnodes = 0;
    for (int k = 0; k < SRV_RADIX_NODES; k++) if (S->radix[k].snap) rnodes++;
    cJSON_AddNumberToObject(j, "radix_nodes", rnodes);
    cJSON_AddNumberToObject(j, "radix_hits", (double)S->radix_hits);
    cJSON_AddNumberToObject(j, "radix_branches", (double)S->radix_branches);
    cJSON_AddNumberToObject(j, "radix_bytes", (double)S->radix_bytes);
    if (S->cb) {
        cJSON_AddNumberToObject(j, "cb_prefix_clones", (double)S->cb->prefix_clones);
        cJSON_AddNumberToObject(j, "cb_cloned_tokens", (double)S->cb->cloned_tokens);
    }
    if (S->m) {
        uint64_t vs = 0, vrh = 0, vnh = 0, vaw = 0, vrb = 0;
        model_vkv_stats(S->m, &vs, &vrh, &vnh, &vaw, &vrb);
        if (vs > 0 || vrh > 0 || vnh > 0) {
            cJSON_AddNumberToObject(j, "vkv_spills", (double)vs);
            cJSON_AddNumberToObject(j, "vkv_ram_hits", (double)vrh);
            cJSON_AddNumberToObject(j, "vkv_nvme_hits", (double)vnh);
            cJSON_AddNumberToObject(j, "vkv_async_writes", (double)vaw);
            cJSON_AddNumberToObject(j, "vkv_ram_bytes", (double)vrb);
        }
    }
}
static void cb_hist_set(SrvCbSlot *sl, int pos, int tok) {
    if (pos < 0) return;
    if (pos >= sl->hcap) {
        int nc = sl->hcap ? sl->hcap * 2 : 512;
        while (nc <= pos) nc *= 2;
        int *p = (int *)realloc(sl->hist, sizeof(int) * (size_t)nc);
        if (!p) return;
        sl->hist = p; sl->hcap = nc;
    }
    sl->hist[pos] = tok;
    if (pos + 1 > sl->nhist) sl->nhist = pos + 1;
}
static int cb_sample_one(SrvContBatch *cb, SrvCbSlot *sl, const float *logits, int V) {
    uint64_t saved_rng = rng_state;
    rng_state = sl->rng;
    cb->dist.cap = (sl->ss.temperature <= 0.0) ? 1 : (sl->ss.top_k > 0 && sl->ss.top_k < V ? sl->ss.top_k : V);
    make_dist(logits, V, &sl->ss, sl->seen, &cb->dist);
    int tok = cb->dist.n > 0 ? (cb->dist.greedy ? cb->dist.c[0].id : dist_sample(&cb->dist, -1)) : 0;
    sl->rng = rng_state;
    rng_state = saved_rng;
    if (sl->seen && tok >= 0 && tok < V) sl->seen[tok] = 1;
    return tok;
}
static int cb_utf8_complete(const char *s, int n) {
    int i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        int need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + need > n) return i;
        i += need;
    }
    return n;
}
static void cb_emit_tok(SrvCbSlot *sl, const Tokenizer *tok, int tok_id, double now) {
    if (sl->t_first_tok < 0) sl->t_first_tok = now;
    if (is_stop(tok_id)) { sl->stopped = 1; return; }
    if (SP.think >= 0 && tok_id == SP.think) { sl->in_think = 1; return; }
    if (SP.think_end >= 0 && tok_id == SP.think_end) { sl->in_think = 0; return; }
    int plen_i = 0;
    const uint8_t *piece = tok_bytes(tok, tok_id, &plen_i);
    if (!piece || plen_i <= 0) return;
    size_t plen = (size_t)plen_i;
    for (size_t i = 0; i < plen; i++) {
        sl->utf8[sl->nutf8++] = (char)piece[i];
        if (sl->nutf8 == (int)sizeof(sl->utf8)) {
            int ok = cb_utf8_complete(sl->utf8, sl->nutf8);
            if (ok <= 0) ok = sl->nutf8;
            if (sl->in_think) {
                sl->has_reasoning = 1;
                if (sl->want_reasoning && sl->sk->reasoning) sl->sk->reasoning(sl->sk->u, sl->utf8, (size_t)ok);
            } else {
                if (sl->t_first_ans < 0) sl->t_first_ans = now;
                sl->has_visible = 1;
                if (sl->sk->text) sl->sk->text(sl->sk->u, sl->utf8, (size_t)ok);
            }
            if (ok < sl->nutf8) memmove(sl->utf8, sl->utf8 + ok, (size_t)(sl->nutf8 - ok));
            sl->nutf8 -= ok;
        }
    }
    int ok = cb_utf8_complete(sl->utf8, sl->nutf8);
    if (ok > 0) {
        if (sl->in_think) {
            sl->has_reasoning = 1;
            if (sl->want_reasoning && sl->sk->reasoning) sl->sk->reasoning(sl->sk->u, sl->utf8, (size_t)ok);
        } else {
            if (sl->t_first_ans < 0) sl->t_first_ans = now;
            sl->has_visible = 1;
            if (sl->sk->text) sl->sk->text(sl->sk->u, sl->utf8, (size_t)ok);
        }
        if (ok < sl->nutf8) memmove(sl->utf8, sl->utf8 + ok, (size_t)(sl->nutf8 - ok));
        sl->nutf8 -= ok;
    }
}
static int srv_chat_parallel(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res) {
    Srv *S = (Srv *)user;
    if (!S || !S->cb || !S->m || S->text_rt || S->max_slots < 2 || !model_cont_batch_ok(S->m)) return 2;
    if (srv_has_images(rq) || (rq->tools && cJSON_GetArraySize(rq->tools) > 0) || rq->nstop > 0 ||
        g_tls_req_gram.active ||
        S->base.shared_prefix_pages || S->base.latency_history || S->base.profile) return 2;
    SrvContBatch *cb = S->cb;
    Model *m = S->m;
    int V = model_vocab(m), ctx = model_ctx(m);
    const Tokenizer *tok = model_tokenizer(m);
    double t_start = now_sec();
    memset(res, 0, sizeof *res);
    res->first_model_answer_s = -1;

    cb_lock(cb);
    if (!cb->logits || cb->vocab != V) {
        free(cb->logits); free(cb->dist.c);
        cb->logits = (float *)malloc(sizeof(float) * (size_t)CB_MAX_SLOTS * (size_t)V);
        cb->dist.c = (Cand *)malloc(sizeof(Cand) * (size_t)V);
        cb->dist.cap = cb->dist.c ? V : 0;
        cb->vocab = V;
        cb->slot_cap = ctx / cb->n_slots;
    }
    if (!cb->logits || !cb->dist.c || cb->slot_cap < 32) { cb_unlock(cb); return 2; }
    int thinking_on = 0; char emsg[64] = "", err[200] = "";
    srv_effort(S, rq, &thinking_on, emsg, sizeof emsg);
    Toks P = {0}; Images im = {0}; uint64_t img_hashes[16] = {0}; int sys_end = 0, base_end = 0;
    if (srv_render(S, rq, NULL, thinking_on, emsg, &P, &sys_end, &base_end, &im, img_hashes, err, sizeof err)) {
        cb_unlock(cb);
        res->status = 400; snprintf(res->error, sizeof res->error, "%s", err);
        srv_img_free(&im); free(P.v); return -1;
    }
    srv_img_free(&im);
    if (P.has_mm || P.is_emb || P.pos3 || P.n + 2 >= cb->slot_cap) {
        cb_unlock(cb); free(P.v); return 2;
    }
    /* Pick the free slot with the longest live LCP match (or first free slot). */
    int pick = -1, best_lcp = -1;
    for (int i = 0; i < cb->n_slots; i++) {
        if (cb->slots[i].busy) continue;
        int lcp = 0;
        int lim = P.n - 1;
        if (cb->slots[i].nhist < lim) lim = cb->slots[i].nhist;
        while (lcp < lim && cb->slots[i].hist[lcp] == P.v[lcp]) lcp++;
        if (pick < 0 || lcp > best_lcp) { pick = i; best_lcp = lcp; }
    }
    if (pick < 0) { cb_unlock(cb); free(P.v); return 2; }
    /* Wave C3.2: Cross-client / cross-slot KV prefix clone if another slot has a deeper shared prefix */
    int donor = -1, donor_lcp = best_lcp;
    if (S->prefix_cache) {
        for (int i = 0; i < cb->n_slots; i++) {
            if (i == pick) continue;
            if (cb->slots[i].busy && cb->slots[i].state == CB_PREFILL) continue;
            int lim = P.n - 1;
            if (cb->slots[i].nhist < lim) lim = cb->slots[i].nhist;
            if (lim <= donor_lcp) continue;
            int lcp = 0;
            while (lcp < lim && cb->slots[i].hist[lcp] == P.v[lcp]) lcp++;
            if (lcp >= best_lcp + 64 && lcp > donor_lcp) { donor = i; donor_lcp = lcp; }
        }
    }
    if (!cb->announced) {
        cb->announced = 1;
        fprintf(stderr, "server: continuous batching active (%d slots x %d tokens/slot)\n", cb->n_slots, cb->slot_cap);
    }
    SrvCbSlot *sl = &cb->slots[pick];
    sl->busy = 1;
    sl->state = CB_PREFILL;
    sl->prompt = P.v; sl->n_prompt = P.n; sl->lcp = best_lcp;
    sl->donor_slot = donor; sl->donor_lcp = donor >= 0 ? donor_lcp : 0;
    sl->seq_pos = P.n; sl->n_gen = 0; sl->slot_cap = cb->slot_cap;
    sl->ss = S->base;
    if (rq->temperature >= 0) sl->ss.temperature = rq->temperature;
    if (rq->top_p > 0) sl->ss.top_p = rq->top_p;
    if (rq->top_k >= 0) sl->ss.top_k = rq->top_k;
    if (rq->has_presence) sl->ss.presence_penalty = rq->presence_penalty;
    int room = cb->slot_cap - P.n - 1;
    int req_cap = rq->max_tokens > 0 ? rq->max_tokens : sl->ss.max_tokens;
    sl->max_tokens = (req_cap <= 0 || req_cap > room) ? room : req_cap;
    sl->rng = rq->seed >= 0 ? ((uint64_t)rq->seed * 0x9E3779B97F4A7C15ULL ^ 0x5DEECE66DULL)
                            : ((uint64_t)(uintptr_t)sl ^ (uint64_t)(now_sec() * 1e9) ^ 0x5DEECE66DULL);
    sl->seen = (uint8_t *)calloc((size_t)V, 1);
    if (!sl->seen) { sl->busy = 0; sl->state = CB_IDLE; cb_unlock(cb); free(P.v); return 2; }
    for (int i = 0; i < P.n; i++) if (P.v[i] >= 0 && P.v[i] < V) sl->seen[P.v[i]] = 1;
    sl->in_think = (thinking_on && SP.think >= 0 && P.n > 0 && (P.v[P.n - 1] == SP.think || (P.n > 1 && P.v[P.n - 2] == SP.think)));
    sl->want_reasoning = rq->want_reasoning;
    sl->has_visible = sl->has_reasoning = sl->stopped = sl->cancelled = sl->err_rc = 0;
    sl->nutf8 = 0;
    sl->rq = rq; sl->sk = sk; sl->res = res;
    sl->t_admit = t_start; sl->t_prefill_end = t_start; sl->t_first_tok = -1; sl->t_first_ans = -1;
    cb_wake(cb);

    while (sl->state != CB_DONE) {
        if (!cb->stepping) {
            cb->stepping = 1;
            /* Step 1: drain all slots waiting in CB_PREFILL so Step 2 decodes at full T width */
            for (;;) {
                int did_prefill = 0;
                for (int j = 0; j < cb->n_slots; j++) {
                    SrvCbSlot *sj = &cb->slots[j];
                    if (!sj->busy || sj->state != CB_PREFILL) continue;
                    did_prefill = 1;
                    int kv_base = j * cb->slot_cap;
                    int *ptoks = sj->prompt; int np = sj->n_prompt; int lcp = sj->lcp;
                    int dslot = sj->donor_slot, dlcp = sj->donor_lcp;
                    sj->donor_slot = -1; sj->donor_lcp = 0;
                    int did_clone = 0;
                    cb_unlock(cb);
                    if (sj->sk->alive && !sj->sk->alive(sj->sk->u)) {
                        cb_lock(cb); sj->cancelled = 1; sj->state = CB_DONE; continue;
                    }
                    if (dslot >= 0 && dlcp > lcp) {
                        if (model_copy_seq_prefix(m, dslot * cb->slot_cap, kv_base, dlcp) == 0) {
                            lcp = dlcp; did_clone = 1;
                        }
                    }
                    int prc = model_prefill_seq(m, kv_base, lcp, ptoks + lcp, np - lcp, cb->logits);
                    double now = now_sec();
                    cb_lock(cb);
                    if (did_clone) { cb->prefix_clones++; cb->cloned_tokens += dlcp; }
                    if (prc != 0) { sj->err_rc = prc; sj->nhist = 0; sj->state = CB_DONE; continue; }
                    sj->nhist = 0;
                    for (int k = 0; k < np; k++) cb_hist_set(sj, k, ptoks[k]);
                    sj->t_prefill_end = now;
                    int tok0 = cb_sample_one(cb, sj, cb->logits, V);
                    sj->next_tok = tok0;
                    sj->n_gen = 1;
                    cb_emit_tok(sj, tok, tok0, now);
                    if (sj->stopped || sj->n_gen >= sj->max_tokens || sj->seq_pos + 1 >= sj->slot_cap)
                        sj->state = CB_DONE;
                    else
                        sj->state = CB_DECODE;
                }
                if (!did_prefill) break;
            }
            /* Step 2: run ONE batched decode step across all CB_DECODE slots */
            int act[CB_MAX_SLOTS], toks[CB_MAX_SLOTS], bases[CB_MAX_SLOTS], spos[CB_MAX_SLOTS];
            int T = 0;
            for (int j = 0; j < cb->n_slots; j++) {
                SrvCbSlot *sj = &cb->slots[j];
                if (!sj->busy || sj->state != CB_DECODE) continue;
                if (sj->sk->alive && !sj->sk->alive(sj->sk->u)) {
                    sj->cancelled = 1; sj->state = CB_DONE; continue;
                }
                act[T] = j;
                toks[T] = sj->next_tok;
                bases[T] = j * cb->slot_cap;
                spos[T] = sj->seq_pos;
                T++;
            }
            if (T > 0) {
                cb_unlock(cb);
                int drc = model_decode_batch(m, T, toks, bases, spos, cb->logits);
                double now = now_sec();
                cb_lock(cb);
                for (int r = 0; r < T; r++) {
                    SrvCbSlot *sj = &cb->slots[act[r]];
                    if (drc != 0) { sj->err_rc = drc; sj->nhist = 0; sj->state = CB_DONE; continue; }
                    cb_hist_set(sj, sj->seq_pos, sj->next_tok);
                    sj->seq_pos++;
                    int ntok = cb_sample_one(cb, sj, cb->logits + (size_t)r * (size_t)V, V);
                    sj->next_tok = ntok;
                    sj->n_gen++;
                    cb_emit_tok(sj, tok, ntok, now);
                    if (sj->stopped || sj->n_gen >= sj->max_tokens || sj->seq_pos + 1 >= sj->slot_cap)
                        sj->state = CB_DONE;
                }
            }
            cb->stepping = 0;
            cb_wake(cb);
        } else {
            cb_wait(cb);
        }
    }
    /* Flush any trailing UTF-8 bytes and finalize ChatResult */
    if (sl->nutf8 > 0 && !sl->cancelled && !sl->err_rc) {
        if (sl->in_think) {
            if (sl->want_reasoning && sl->sk->reasoning) sl->sk->reasoning(sl->sk->u, sl->utf8, (size_t)sl->nutf8);
        } else if (sl->sk->text) sl->sk->text(sl->sk->u, sl->utf8, (size_t)sl->nutf8);
        sl->nutf8 = 0;
    }
    double t_end = now_sec();
    res->prompt_tokens = sl->n_prompt;
    res->completion_tokens = sl->n_gen;
    res->cached_tokens = sl->lcp;
    res->prefill_s = sl->t_prefill_end - sl->t_admit;
    res->fresh_prefill_s = res->prefill_s;
    res->decode_s = t_end - sl->t_prefill_end;
    res->ttft_s = (sl->t_first_tok >= 0 ? sl->t_first_tok : t_end) - sl->t_admit;
    res->first_internal_s = res->ttft_s;
    if (sl->t_first_ans >= 0) res->first_model_answer_s = sl->t_first_ans - sl->t_admit;
    strcpy(res->finish, sl->stopped ? "stop" : "length");
    res->delivery.end = sl->cancelled ? CHAT_END_CANCELLED : sl->err_rc ? CHAT_END_ERROR :
                        sl->stopped ? CHAT_END_EOS : CHAT_END_BUDGET;
    res->delivery.visible = sl->has_visible;
    res->delivery.reasoning = sl->has_reasoning;
    res->delivery.json = rq->observe_json ? CHAT_JSON_MISSING : CHAT_JSON_NOT_REQUESTED;
    delivery_finish(&res->delivery);
    int out_rc = 0;
    if (sl->cancelled) { res->status = 499; out_rc = -1; }
    else if (sl->err_rc) { res->status = 500; snprintf(res->error, sizeof res->error, "continuous batch forward failed"); out_rc = -1; }
    free(sl->seen); sl->seen = NULL;
    free(sl->prompt); sl->prompt = NULL;
    sl->state = CB_IDLE;
    sl->busy = 0;
    cb_wake(cb);
    cb_unlock(cb);
    return out_rc;
}

static char *srv_decide_live(void *user, cJSON *body, int *status, int (*alive)(void *), void *client) {
    Srv *S = (Srv *)user;
    if (!S->m) { *status = 400; return NULL; }
    *status = 200;
    char *result=decide_json(S->m, &S->base, body, S->decide_max_state, 0, alive, client, status);
    sys_memory_report("decision-http","turn-end");
    model_gpu_evidence(S->m,NULL,"decision-end");
    return result;
}
static char *srv_decide(void *user, cJSON *body, int *status) {
    return srv_decide_live(user, body, status, NULL, NULL);
}

/* ================================================================ autopilot (--auto) and download (--pull) */
/* A checked builder only for persistence. Never publish a partial allocation.
   Keep untouched lines byte-for-byte (including a BOM and mixed line endings). */
typedef struct { char *p; size_t n, cap; } IniBuf;
static int ini_put(IniBuf *b, const void *v, size_t n) {
    if (n >= SIZE_MAX-b->n) return -1;
    size_t need=b->n+n+1;
    if (need>b->cap) {
        size_t cap=b->cap && b->cap<=SIZE_MAX/2 ? b->cap*2 : need;
        if (cap<need) cap=need;
        char *p=realloc(b->p,cap); if (!p) return -1;
        b->p=p; b->cap=cap;
    }
    memcpy(b->p+b->n,v,n); b->n+=n; b->p[b->n]=0; return 0;
}
static int ini_string(IniBuf *b,const char *s) { return ini_put(b,s,strlen(s)); }

/* Caller supplies a fully validated effective plan. A different manual value in
   the destination is a conflict, never permission to rewrite an owner's line. */
/* Generated profiles are data beside a model. Never import file paths,
   server actions, tools or security policy from a model directory. */
static int profile_key(int k,const char *v) {
    static const char *const keys[]={
        "threads","batch","max_tokens","context","temperature","top_p","top_k",
        "presence_penalty","seed","effort","max_slots","prefix_cache","preload",
        "ram_budget","engram_cache","repack","fast_scores","mtp","kv_type",
        "gpu_layers","gpu_device","gpu_head","gpu_prefill_only","draft_gpu_layers",
        "gpu_experts","gpu_expert_cache","draft_tokens","draft_words",
        "draft_words_strict","draft_words_adapt","mtp_adapt","copy_ahead","skip_inputs","vision"
    };
    if (k==find_opt("draft_model")) return !*v;
    for (size_t j=0;j<sizeof keys/sizeof *keys;++j)
        if (!strcmp(OPTS[k].name,keys[j])) return 1;
    return 0;
}
static int read_profile(Settings *s,const char *file,const char *stamp) {
    FILE *f=model_profile_open(file); if (!f) return -1;
    char line[8192]="",mark[8192]="";
    int ok=!!fgets(line,sizeof line,f);
    strip_eol(line);
    if (!ok || strcmp(line,stamp)) { fclose(f); return -1; }
    while (fgets(line,sizeof line,f)) {
        if (!strchr(line,'\n') && !feof(f)) { ok=0; break; }
        strip_eol(line);
        int generated=mark[0] && !strcmp(mark,line);
        *mark=0;
        if (!strncmp(line,AUTO_MARK,sizeof AUTO_MARK-1)) { strcpy(mark,line+sizeof AUTO_MARK-1); continue; }
        int k; char *v; int kind=ini_parse(line,&k,&v);
        if (kind<0) { ok=0; break; }
        if (!kind || k==find_opt("model")) continue;
        if (!profile_key(k,v)) { ok=0; break; }
        if (set_opt(s,k,v,generated?AUTO_SRC_SAVED:AUTO_SRC_INI)) { ok=0; break; }
    }
    if (ferror(f)) ok=0;
    fclose(f);
    return ok?0:-1;
}

/* Setup starts from hardware defaults and explicit CLI pins. Discard Qwen
   settings from a different model, including draft and GPU assumptions. */
static void reset_model_defaults(Settings *s,int setup) {
    Settings d; defaults(&d);
    for (int k=0;k<N_OPTS;++k) {
        const Opt *o=OPTS+k;
        if (g_set[k]==AUTO_SRC_CLI || o->off==offsetof(Settings,model) ||
            o->off==offsetof(Settings,models_dir)) continue;
        if (!setup && (!strcmp(o->name,"system") || !strcmp(o->name,"quiet") ||
            !strcmp(o->name,"profile") || !strcmp(o->name,"server_queue") ||
            !strcmp(o->name,"tools") || !strncmp(o->name,"tool_",5) ||
            !strcmp(o->name,"shared_prefix_pages"))) continue;
        size_t z=o->type==T_STR ? o->size : o->type==T_DBL ? sizeof(double) :
                 o->off==offsetof(Settings,seed) ? sizeof(long long) : sizeof(int);
        memcpy((char *)s+o->off,(char *)&d+o->off,z);
        g_set[k]=AUTO_SRC_BUILTIN;
    }
}
static int local_family(Settings *s,const char *cfg_path,PackageIntent intent,int loopres,
                        int *family,int *profile_ok,PackageDecision *route) {
    if (!*s->model) return 0;
    if (resolve_setting(s->models_dir,cfg_path,s->model,sizeof s->model)) return -1;
    PackageIdentity id=package_identify(s->model);
    /* A missing local file may still be resolved by existing locator logic.
       Never send a known non-text graph down the text planner or probe a
       device to find out whether a required operation exists. */
    if (id.status==PKG_ABSENT && intent!=PKG_INTENT_SETUP && !loopres) return 0;
    PackageDecision decision=package_decide(id,intent);
    if (decision.disposition==PKG_DECISION_REJECT || (id.kind==PKG_LOOPRES)!=loopres) {
        fprintf(stderr,"%s: %s\n",s->model,loopres && id.kind!=PKG_LOOPRES ?
                "--loopres needs a v6 LR01 package with a complete router" : decision.route);
        return -1;
    }
    *profile_ok=package_decide(id,PKG_INTENT_PROFILE).disposition==PKG_DECISION_ALLOW;
    *route=decision;
    *family=id.text_family;
    return 0;
}

/* Check the effective settings, after profile selection and stale Auto cleanup.
   An allowed role only reaches the existing loader's compatibility checks. */
static int sidecar_conflict(const Settings *s,PackageDecision route) {
    if (!route.route) return 0; /* unresolved locator */
    const struct { const char *name; int active; uint32_t capability; } roles[]={
        {"draft_model",s->draft_model[0]!=0,PKG_MODE_DRAFT},
        {"solospec",s->solospec[0]!=0,PKG_MODE_SOLOSPEC},
        {"control_vector",s->control_vector[0] && s->control_vector_scale!=0,PKG_MODE_CONTROL}
    };
    for (size_t i=0;i<sizeof roles/sizeof *roles;i++) {
        if (!roles[i].active || (route.allowed_modes&roles[i].capability)) continue;
        fprintf(stderr,"%s from %s is unavailable for this target. %s\n",roles[i].name,
                auto_origin_name(g_set[find_opt(roles[i].name)]),route.route);
        return 1;
    }
    if (s->draft_model[0]) {
        PackageIdentity draft=package_identify(s->draft_model);
        if (draft.status==PKG_RECOGNIZED && draft.kind!=PKG_CLASSIC) {
            fprintf(stderr,"draft_model from %s must be a compatible classic text model or DFlash draft\n",
                    auto_origin_name(g_set[find_opt("draft_model")]));
            return 1;
        }
    }
    return 0;
}

typedef struct {
    char path[1500], stamp[512];
    int setup, loaded;
} ModelConfig;
static int select_profile(ModelConfig *c,Settings *s,int explicit_config) {
    if (explicit_config || !*s->model) return 0;
    if (model_profile_path(s->model,c->path,sizeof c->path)) return c->setup?-1:0;
    if (!c->setup && !model_profile_owned(c->path)) return 0;
    if (model_profile_stamp(s->model,c->stamp,sizeof c->stamp)) return c->setup?-1:0;
    int match=model_profile_match(c->path,c->stamp);
    if (match==1) {
        /* A generated profile replaces model-specific defaults as a unit.
           Runtime switches and explicit CLI values are still authoritative. */
        if (!c->setup) reset_model_defaults(s,0);
        if (read_profile(s,c->path,c->stamp)) {
            fprintf(stderr,"invalid model profile %s. Use --config FILE to bypass it.\n",c->path);
            return -1;
        }
        c->loaded=1;
        if (!s->quiet) fprintf(stderr,"model profile: %s\n",c->path);
    } else if (match<0) {
        if (c->setup && model_profile_owned(c->path)!=1) {
            fprintf(stderr,"setup: refusing to replace unrelated file %s\n",c->path);
            return -1;
        }
        fprintf(stderr,"profile does not match this model and device: %s\n",c->path);
    }
    return 0;
}

/* A session file contains the selected model and the plan. Keep CLI-only
   inputs (system prompts, tool paths, etc.) out of every generated record. */
static int ini_assignment(char *line,size_t cap,int k,const char *value) {
    if (strpbrk(value,"\r\n")) return -1;
    int n=snprintf(line,cap,OPTS[k].type==T_STR ? "%s = \"%s\"" : "%s = %s",OPTS[k].name,value);
    return n<0 || (size_t)n>=cap ? -1 : 0;
}

static FILE *session_ini;
static void close_session_ini(void) {
    if (session_ini) { fclose(session_ini); session_ini=NULL; }
}

/* One CLI invocation owns one stream. Never reopen by name. Reparse each
   record into staging and require exact agreement before handing it to a
   loader. Origins, verified device identity and allocation limits stay in
   memory. A short write or read cannot activate a partial plan. */
static int activate_session_ini(Settings *s,const AutoPlan *plan) {
    if (session_ini || plan->error || plan->n<1 || plan->n>AUTO_MAX_ITEMS) return -1;
    FILE *file=private_temp_stream();
    if (!file) goto failed;
    Settings staged=*s;
    char line[1300],value[1160];
    int keys[AUTO_MAX_ITEMS+1];
    keys[0]=find_opt("model");
    for (int i=0;i<plan->n;i++) keys[i+1]=find_opt(plan->item[i].key);
    for (int i=0;i<=plan->n;i++) {
        int k=keys[i];
        if (k<0 || format_opt(s,k,value,sizeof value) ||
            ini_assignment(line,sizeof line,k,value) || fprintf(file,"%s\n",line)<0) goto failed;
    }
    if (fflush(file) || ferror(file) || fseek(file,0,SEEK_SET)) goto failed;
    for (int i=0;i<=plan->n;i++) {
        int k; char *v;
        if (!fgets(line,sizeof line,file) || !strchr(line,'\n')) goto failed;
        strip_eol(line);
        if (ini_parse(line,&k,&v)!=1 || k!=keys[i] ||
            format_opt(s,k,value,sizeof value) || strcmp(value,v) ||
            parse_opt(&staged,k,v)) goto failed;
    }
    if (fgetc(file)!=EOF || ferror(file) || atexit(close_session_ini)) goto failed;
    session_ini=file;
    *s=staged;
    if (!s->quiet) fputs("Auto: using a private temporary configuration. Saved settings unchanged.\n",stderr);
    return 0;
failed:
    if (file) fclose(file);
    fputs("Auto: cannot create or verify the temporary configuration. Check temporary storage and permissions. Saved settings unchanged.\n",stderr);
    return -1;
}

/* Only compare fields the planner actually owns. Never print prompt, tool
   or credential values, or present a different workload as a measured win. */
static int print_auto_advice(const Settings *before,const Settings *candidate,
                             const AutoPlan *p,int measured,int dry) {
    if (p->error) return 1;
    fprintf(stderr,"Auto optimize: %s candidate. %s\n",p->tier,
            measured?"Matching local model trial, live route unverified.":
            "Hardware and memory recommendations, no measured model speedup.");
    if (dry) fputs("Offline preview. No GPU discovery or live timing.\n",stderr);
    fputs("Comparing configured values with a fresh plan. CLI overrides are held fixed.\n",stderr);
    int changes=0;
    for (int i=0;i<p->n;i++) {
        const AutoItem *item=&p->item[i];
        /* No server workload was specified. Do not recommend dropping
           conversation slots or a prefix cache on the strength of a CLI run. */
        if (!strcmp(item->key,"max_slots") || !strcmp(item->key,"prefix_cache")) continue;
        int k=find_opt(item->key);
        char old[1160],next[1160];
        if (k<0 || format_opt(before,k,old,sizeof old) ||
            format_opt(candidate,k,next,sizeof next)) return 1;
        if (!strcmp(old,next)) continue;
        if (!strcmp(item->key,"draft_model")) {
            strcpy(old,*old?"configured":"none");
            strcpy(next,*next?"configured":"none");
        }
        const char *why=item->why;
        if (item->origin==AUTO_SRC_BUILTIN) why="fresh default only, no measured advantage";
        else if (!strcmp(item->key,"threads") && !before->threads && candidate->threads==cpu_count())
            continue; /* zero already requests this worker count */
        fprintf(stderr,"  %s: %s -> %s  (%s)\n",item->key,old,next,why);
        ++changes;
    }
    if (!changes) fputs("  No changes suggested for the compared settings.\n",stderr);
    for (int i=0;i<p->nnotes;i++) fprintf(stderr,"  %s\n",p->notes[i]);
    fputs("Review the differences together. Default changes alone do not predict speed.\n"
          "No inference, settings writes or tuning trials were run.\n",stderr);
    return 0;
}

static int write_ini_impl(const char *path,const AutoPlan *plan,const Settings *effective,const char *model_locator,const char *stamp) {
    if (!path || !*path || !plan || plan->error) return -1;
    enum { INI_CAP=16*1024*1024 };
    IniBuf old={0},out={0}; int rc=-1, seen[N_OPTS]={0};
    const AutoItem *items[N_OPTS]={0};
    Settings manual; defaults(&manual);
    for(int i=0;i<plan->n;++i) { int k=find_opt(plan->item[i].key); if(k<0) goto done; items[k]=&plan->item[i]; }
    int mk=find_opt("model");
    FILE *f=NULL;
    if (stamp) {
        int exists=model_profile_owned(path);
        if (exists<0 || (exists && !(f=model_profile_open(path)))) goto done;
    } else {
        f=fopen_utf8(path,"rb");
        if (!f && errno!=ENOENT) goto done;
    }
    if (f) {
        char buf[8192]; size_t n; int ok=1;
        while ((n=fread(buf,1,sizeof buf,f))!=0)
            if (memchr(buf,0,n) || n>INI_CAP-old.n || ini_put(&old,buf,n)) { ok=0; break; }
        if(ferror(f)) ok=0;
        if(fclose(f)) ok=0;
        if(!ok) goto done;
    }
    const char *eol=old.p && strstr(old.p,"\r\n") ? "\r\n" : "\n";
    const char *p=old.p ? old.p : "";
    if (stamp) {
        /* Never repurpose an existing manual INI. Preserve edited pins below
           the ownership line and replace the identity after successful planning. */
        if (old.n) {
            const char *nl=strchr(p,'\n');
            if (!nl || model_profile_owned(path)!=1) goto done;
            p=nl+1;
        }
        if (ini_string(&out,stamp) || ini_string(&out,eol)) goto done;
    }
    if(!strncmp(p,"\xEF\xBB\xBF",3)) { if(ini_put(&out,p,3)) goto done; p+=3; }
    while(*p) {
        const char *nl=strchr(p,'\n'); size_t raw=nl ? (size_t)(nl+1-p) : strlen(p), len=raw;
        while(len && (p[len-1]=='\n'||p[len-1]=='\r')) --len;
        char ln[8192]; if(len>=sizeof ln) goto done;
        memcpy(ln,p,len); ln[len]=0;
        if(!strncmp(ln,AUTO_MARK,sizeof AUTO_MARK-1) && nl && nl[1]) {
            const char *q=nl+1,*next=strchr(q,'\n');
            size_t raw2=next ? (size_t)(next+1-q) : strlen(q), len2=raw2;
            while(len2 && (q[len2-1]=='\r'||q[len2-1]=='\n')) --len2;
            const char *stamp=ln+sizeof AUTO_MARK-1;
            if(strlen(stamp)==len2 && !memcmp(stamp,q,len2)) { p=q+raw2; continue; }
        }
        int k; char *v; int kind=ini_parse(ln,&k,&v);
        if(kind<0 || (kind>0 && parse_opt(&manual,k,v))) goto done;
        if(kind>0) seen[k]=1;
        if(ini_put(&out,p,raw)) goto done;
        p+=raw;
    }
    for(int k=0;k<N_OPTS;++k) {
        const AutoItem *it=items[k];
        int setup_pin=stamp && g_set[k]==AUTO_SRC_CLI && k!=mk && k!=find_opt("models_dir");
        if(!it && !setup_pin && (k!=mk || !effective->model[0])) continue;
        char want[1160],prior[1160],line[1300];
        if(format_opt(effective,k,want,sizeof want)) goto done;
        if (setup_pin && !profile_key(k,want)) {
            fprintf(stderr,"setup: cannot store %s in an automatic profile\n",OPTS[k].name);
            goto done;
        }
        if(k==mk && model_locator) { if(strlen(model_locator)>=sizeof want) goto done; strcpy(want,model_locator); }
        if(strpbrk(want,"\r\n")) goto done;
        if(seen[k]) {
            if(format_opt(&manual,k,prior,sizeof prior) || strcmp(prior,want)) {
                fprintf(stderr,"auto-write: manual destination value for %s differs; no changes made\n",OPTS[k].name);
                goto done;
            }
            continue;
        }
        if(ini_assignment(line,sizeof line,k,want)) goto done;
        if(out.n && out.p[out.n-1]!='\n' && !(out.n==3 && !memcmp(out.p,"\xEF\xBB\xBF",3)) && ini_string(&out,eol)) goto done;
        if(g_set[k]<AUTO_SRC_INI &&
           (ini_string(&out,AUTO_MARK)||ini_string(&out,line)||ini_string(&out,eol))) goto done;
        if(ini_string(&out,line)||ini_string(&out,eol)) goto done;
    }
    rc=atomic_write_utf8(path,out.p,out.n);
done:
    free(old.p);free(out.p);return rc;
}

static int write_ini(const char *path,const AutoPlan *plan,const Settings *s,const char *model) {
    return write_ini_impl(path,plan,s,model,NULL);
}
static int save_profile(const ModelConfig *cfg,const AutoPlan *plan,const Settings *s) {
    char now[sizeof cfg->stamp];
    if (!*cfg->path || !*cfg->stamp || plan->error ||
        model_profile_owned(cfg->path)<0 || model_profile_stamp(s->model,now,sizeof now) ||
        strcmp(now,cfg->stamp) || plan->costs.fit==AUTO_FIT_INFEASIBLE || plan->costs.fit==AUTO_FIT_UNSUPPORTED) {
        fputs("setup: no safe plan or model identity changed, nothing written\n",stderr);
        return 1;
    }
    /* The profile is a sibling of the model. The base name also lets an
       explicit --config invocation use normal config-relative resolution. */
    const char *leaf=cfg->path;
    for (const char *p=leaf;*p;++p) if (*p=='/' || *p=='\\') leaf=p+1;
    char model[sizeof s->model]; size_t n=strlen(leaf);
    if (n<=4 || n-4>=sizeof model || strcmp(leaf+n-4,".ini")) return 1;
    memcpy(model,leaf,n-4); model[n-4]=0;
    for (int i=0;i<plan->n;++i) {
        int k=find_opt(plan->item[i].key);
        if (k<0 || !profile_key(k,plan->item[i].val)) {
            fprintf(stderr,"setup: unsupported sidecar setting %s, use --auto-write with an explicit config instead\n",plan->item[i].key);
            return 1;
        }
    }
    if (write_ini_impl(cfg->path,plan,s,model,cfg->stamp)) {
        fprintf(stderr,"setup: cannot safely write %s\n",cfg->path); return 1;
    }
    fprintf(stderr,"Saved %s\nRun vkllm -m \"%s\"%s to use it.\n",cfg->path,s->model,
            model_path_has_gguf_magic(s->model)?" --raw -p \"Hello\"":"");
    return 0;
}

/* Escape opaque driver bytes even when the destination is an INI comment. */
static void gpu_text(char *out, size_t cap, const char *in) {
    static const char hex[] = "0123456789abcdef";
    size_t n = 0;
    for (; *in && n + 1 < cap; ++in) {
        unsigned char c = (unsigned char)*in;
        if (c >= 32 && c < 127 && c != '\\') out[n++] = (char)c;
        else {
            if (cap - n < 5) break;
            out[n++] = '\\'; out[n++] = 'x'; out[n++] = hex[c >> 4]; out[n++] = hex[c & 15];
        }
    }
    out[n] = 0;
}

static void print_gpu_catalog(const GpuHelperResult *r) {
    for (int i = 0; i < r->devices.count; ++i) {
        const GpuCatalogDevice *d = &r->devices.dev[i];
        char name[1024], driver[1024];
        gpu_text(name, sizeof name, d->name); gpu_text(driver, sizeof driver, d->driver);
        printf("GPU raw %d: %s; driver %s; kind %u; %.2f GiB; %s\n", d->raw_index, name, driver,
               (unsigned)d->kind, d->vram / 1073741824.0, d->usable_index >= 0 ? "compute" : "not usable");
    }
    if (!r->devices.count) puts("No Vulkan devices in catalog.");
}
static void print_managed_hw(const Hardware *h) {
    fprintf(stderr, "  CPU   %s, %d cores / %d threads, %s\n  RAM   ", h->cpu, h->cores, h->threads, h->isa);
    if (h->ram_total_valid) fprintf(stderr, "%.1f GiB total", h->ram_total / 1073741824.0); else fputs("total unknown", stderr);
    if (h->ram_avail_valid) fprintf(stderr, ", %.1f GiB available", h->ram_avail / 1073741824.0); else fputs(", available unknown", stderr);
    if (h->fake) fputs(" (simulated host profile)", stderr);
    fprintf(stderr, "\n  Target GPU   %s\n", h->has_gpu ? h->gpu.name : "none authorized");
    if (h->st.q4_state == AUTO_Q4_PASSED) {
        fprintf(stderr, "  Q4 sample   GPU %.1f GB/s; ", h->st.gpu_gbs);
        if (h->st.ran) fprintf(stderr, "matched CPU %.1f GB/s\n", h->st.cpu_gbs);
        else fputs("CPU comparison unavailable\n", stderr);
    }
}

/* Turn path ceilings into effective values BEFORE either showing, saving, or
   applying a plan. Respect real zero pins. The writer does not use auto_apply. */
static void bind_plan_key(AutoPlan *p, const char *key, AutoGpuOption opt, int allowed) {
    if (p->error || (allowed && !opt.pinned)) return;
    int i = 0;
    while (i < p->n && strcmp(p->item[i].key, key)) ++i;
    if (i == p->n) {
        if (i >= AUTO_MAX_ITEMS) { p->error = "incomplete Auto plan: GPU settings exceeded capacity"; p->n = p->nnotes = 0; return; }
        memset(&p->item[i], 0, sizeof p->item[i]); ++p->n;
        p->item[i].origin = AUTO_SRC_RULE;
        snprintf(p->item[i].key, sizeof p->item[i].key, "%s", key);
    }
    char candidate[48]; snprintf(candidate,sizeof candidate,"%.47s",p->item[i].val);
    int value = allowed ? opt.value : 0;
    if (!strcmp(key, "gpu_prefill_only")) snprintf(p->item[i].val, sizeof p->item[i].val, "%s", value ? "on" : "off");
    else snprintf(p->item[i].val, sizeof p->item[i].val, "%d", value);
    snprintf(p->item[i].why, sizeof p->item[i].why, "%s%s%s",
             allowed ? "explicit selector" : "route not authorized by isolated GPU decision",
             *candidate && strcmp(candidate,p->item[i].val) ? "; rejected candidate " : "",
             *candidate && strcmp(candidate,p->item[i].val) ? candidate : "");
}
static int bind_gpu_plan(AutoPlan *p, const AutoGpuPins *pins, const AutoGpuDecision *d, int silent) {
    bind_plan_key(p, "gpu_layers", pins->layers, d->allowed & AUTO_GPU_DECODE);
    bind_plan_key(p, "gpu_prefill_only", pins->prefill_only, d->allowed & AUTO_GPU_PREFILL_ONLY);
    bind_plan_key(p, "draft_gpu_layers", pins->draft_layers, d->allowed & AUTO_GPU_DRAFT);
    bind_plan_key(p, "gpu_device", pins->device, 1);
    if (p->error) { if (!silent) fprintf(stderr, "autopilot: %s\n", p->error); return -1; }
    return 0;
}

static int loader_kv(const char *s) {
    return !strcmp(s,"auto") ? -1 : !strcmp(s,"f16") ? 0 :
           !strcmp(s,"q8") ? 1 : !strcmp(s,"q4") ? 2 : !strcmp(s,"biphasic") ? 3 :
           (!strcmp(s,"q8_had") || !strcmp(s,"q8-had")) ? KV_Q8_HAD : -2;
}
static const char *resolve_kv_ssd_path(const char *cfg) {
    if (!cfg || !cfg[0]) return cfg;
    if (strcmp(cfg, "auto") && strcmp(cfg, "on") && strcmp(cfg, "1")) return cfg;
    static char buf[1024];
    char dir[960] = "";
    const char *base = getenv("VKLLM_CACHE_DIR");
    if (base && base[0]) {
        snprintf(dir, sizeof dir, "%s", base);
    } else {
#ifdef _WIN32
        const char *la = getenv("LOCALAPPDATA");
        if (la && la[0]) snprintf(dir, sizeof dir, "%s\\vkllm\\cache", la);
        else {
            const char *tmp = getenv("TEMP");
            snprintf(dir, sizeof dir, "%s\\vkllm-cache", (tmp && tmp[0]) ? tmp : "C:\\Temp");
        }
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        if (xdg && xdg[0]) snprintf(dir, sizeof dir, "%s/vkllm", xdg);
        else {
            const char *home = getenv("HOME");
            if (home && home[0]) snprintf(dir, sizeof dir, "%s/.cache/vkllm", home);
            else snprintf(dir, sizeof dir, "/tmp/vkllm-cache");
        }
#endif
    }
    make_dirs(dir);
#ifdef _WIN32
    snprintf(buf, sizeof buf, "%s\\kv_spill.bin", dir);
#else
    snprintf(buf, sizeof buf, "%s/kv_spill.bin", dir);
#endif
    return buf;
}
static int settings_lut_mode(const Settings *s) {
    return (!strcmp(s->lut, "on") || !strcmp(s->lut, "1")) ? LUT_MODE_ON
         : !strcmp(s->lut, "auto") ? LUT_MODE_AUTO : LUT_MODE_OFF;
}
static int settings_lut_prec(const Settings *s) {
    return s->lut_precision == 32 ? LUT_PREC_FP32 : LUT_PREC_INT16;
}
static int convert_dir_exists(const char *path);
static ModelOptions loader_options(const Settings *s,int serve,int logits_test,
                                   int fast_always,int mtp_out) {
    ModelOptions mo={0};
    mo.kv_type=loader_kv(s->kv_type);
    mo.ctx_len=s->context; mo.batch=s->batch; mo.engram_direct=!s->engram_cache;
    mo.preload=s->preload; mo.ram_budget=s->ram_budget;
    mo.mtp=s->mtp || mtp_out; mo.gpu_layers=s->gpu_layers; mo.gpu_device=s->gpu_device;
    mo.gpu_experts=s->gpu_experts; mo.gpu_expert_cache=s->gpu_expert_cache; mo.gpu_head=s->gpu_head;
    mo.gpu_replay=s->gpu_replay; mo.gpu_prefill_only=s->gpu_prefill_only;
    mo.moe_prefill_gpu=s->moe_prefill_gpu; mo.moe_prefill_min=s->moe_prefill_min;
    model_set_fmoe(s->fmoe);
    mo.prompt_refill=s->prompt_refill; mo.kv_initial=s->kv_initial; mo.ink_passes=s->ink_passes;
    model_set_gpu_kv_max(s->gpu_kv_max);
    model_set_kv_ram_mb(s->kv_ram_mb);
    model_set_gpu_split(s->gpu_split);
    model_set_multi_slot(serve ? s->max_slots : 1);
    int lut_mode = settings_lut_mode(s);
    int lut_prec = settings_lut_prec(s);
    model_set_lut_config(lut_mode, lut_prec);
    model_set_lut_cache_config(s->lut_compile, s->lut_cache_max_mb > 0 ? ((uint64_t)s->lut_cache_max_mb << 20) : 0u);
    mo.kv_sparse_pages=s->kv_sparse_pages; mo.kv_ssd=resolve_kv_ssd_path(s->kv_ssd); mo.repack=s->repack; mo.repack_experts=s->repack_experts; mo.repack_cache=s->repack_cache;
    /* Server defaults do not describe later requests; target permission is per request. */
    mo.fast_scores=s->fast_scores && !logits_test &&
         (serve || s->temperature<=0 || (s->top_k>=1 && s->top_k<=40));
    if (fast_always) mo.fast_scores=2;
    mo.skip_inputs=(float)s->skip_inputs; mo.draft_words=s->draft_words; mo.draft_strict=s->draft_words_strict; mo.copy_ahead=s->copy_ahead;
    mo.draft_model=s->draft_model; mo.dflash_block=s->dflash_block;
    mo.solospec=(s->solospec[0] && !convert_dir_exists(s->solospec)) ? s->solospec : NULL;
    mo.copy_max=s->copy_max; mo.copy_strong=s->copy_strong; mo.draft_gpu_layers=s->draft_gpu_layers;
    int64_t sm=s->draft_tokens, db=(int64_t)s->dflash_block-1;
    if (db>sm) sm=db;
    if (s->copy_ahead) sm+=4;
    mo.spec_max=sm<1?1:sm>SPEC_MAX?SPEC_MAX:(int)sm;
    if (s->control_vector[0] && s->control_vector_scale!=0) mo.control_vector=s->control_vector;
    return mo;
}

/* Re-initializes all chat-template and special-token globals for a newly loaded model.
   Must be called both at startup and whenever --serve switches models live. */
static int init_chat_model_globals(Model *m, const Settings *s, Vision **vis_ptr,
                                   int *out_family, int *out_tools_ok,
                                   int *out_thinking_on, char *out_effort_default, size_t eff_cap,
                                   char *err_buf, size_t err_cap) {
    const Tokenizer *tok = model_tokenizer(m);
    int family = model_cfg(m, C_FAMILY);
    memset(&SP, 0, sizeof SP);
    g_ink = 0;
    g_llama3 = 0; g_lfm3 = 0; g_chat_flags = 0; g_chat_bos = -1; g_hdr_end = -1; g_eom = -1;
    g_tools_json = 0; g_tools_xml = 0;
    g_llama_think = 0; g_default_system = NULL; g_low_special = 0; g_think_unset = 0;
    g_kind = 0; g_bos_id = -1; g_eos_id = -1; g_inst = -1; g_inst_end = -1;
    g_phi_sys = -1; g_phi_user = -1; g_phi_asst = -1; g_si_effort = 0;
    g_sys_hold = NULL; g_role = ""; g_gemma_think = 0; g_keep_lead = 0;
    g_tek_sys = g_tek_sys_end = g_tek_ms = g_tek_ms_end = -1;
    g_tek_first_user = 0; g_tek_skip_think = 0; g_tek_effort = NULL;
    g_joint = 0; g_accum = 0;
    g_nadded = 0;

    SP.im_start = tok_special(tok, "<|im_start|>"); SP.im_end = tok_special(tok, "<|im_end|>");
    SP.eot = tok_special(tok, "<|endoftext|>"); SP.think = tok_special(tok, "<think>"); SP.think_end = tok_special(tok, "</think>");
    SP.img = tok_special(tok, "<|image_pad|>"); SP.vstart = tok_special(tok, "<|vision_start|>");
    SP.vend = tok_special(tok, "<|vision_end|>");
    if (family == FAMILY_INKLING2) {
        g_ink = 1;
        SP.im_start = tok_special(tok, "<|message_user|>"); SP.im_end = tok_special(tok, "<|end_message|>");
        SP.eot = tok_special(tok, "<|content_model_end_sampling|>"); SP.think = SP.think_end = -1;
        if (SP.im_start < 0 || SP.im_end < 0 || SP.eot < 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the Inkling-2 chat tokens");
            return -1;
        }
    } else if (family == FAMILY_LLAMA) {
        g_chat_flags = model_cfg(m, C_CHAT); g_chat_bos = model_cfg(m, C_BOS); g_default_system = model_chat_system(m); g_joint = 1;
        int style = g_chat_flags & CHAT_STYLE_MASK;
        if (style == 3 && ((g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK) == CHAT_KIND_GEMMA4) {
            g_kind = CHAT_KIND_GEMMA4;
            g_bos_id = g_chat_bos >= 0 ? g_chat_bos : tok_special(tok, "<bos>");
            g_inst = tok_special(tok, "<|turn>"); g_inst_end = tok_special(tok, "<turn|>"); g_eos_id = g_inst_end;
            if (g_bos_id < 0 || g_inst < 0 || g_inst_end < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the Gemma 4 chat tokens (<bos>, <|turn>, <turn|>)");
                return -1;
            }
            SP.im_start = -1; SP.im_end = g_inst_end; SP.eot = tok_special(tok, "<eos>");
            SP.think = tok_special(tok, "<|channel>"); SP.think_end = tok_special(tok, "<channel|>");
            g_accum = 1; g_low_special = 1;
        } else if (style == 3 && ((g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK) == CHAT_KIND_PHI3) {
            g_kind = CHAT_KIND_PHI3;
            g_phi_sys = tok_special(tok, "<|system|>");
            g_phi_user = tok_special(tok, "<|user|>");
            g_phi_asst = tok_special(tok, "<|assistant|>");
            g_eos_id = tok_special(tok, "<|end|>");
            if (g_phi_user < 0 || g_phi_asst < 0 || g_eos_id < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the chat tokens (<|user|>, <|assistant|>, <|end|>)");
                return -1;
            }
            SP.im_start = -1; SP.im_end = g_eos_id;
            if (SP.eot < 0) SP.eot = tok_special(tok, "<|endoftext|>");
            SP.think = SP.think_end = -1;
            g_accum = 1; g_low_special = 1;
            g_si_effort = (model_cfg(m, C_G_FLAGS) & 8) != 0;
        } else if (style == 3 && ((g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK) == CHAT_KIND_MUSE) {
            g_kind = CHAT_KIND_MUSE;
            g_bos_id = g_chat_bos >= 0 ? g_chat_bos : tok_special(tok, "<|bos|>");
            g_inst = tok_special(tok, "<|start|>");
            g_phi_sys = tok_special(tok, "<|message|>");
            g_inst_end = tok_special(tok, "<|eot|>");
            g_eos_id = g_inst_end >= 0 ? g_inst_end : tok_special(tok, "<|eos|>");
            g_eom = tok_special(tok, "<|eom|>");
            if (g_inst < 0 || g_phi_sys < 0 || g_inst_end < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the Muse-Glimmer chat tokens (<|start|>, <|message|>, <|eot|>)");
                return -1;
            }
            SP.im_start = -1; SP.im_end = g_inst_end;
            SP.eot = tok_special(tok, "<|eos|>");
            if (SP.eot < 0) SP.eot = g_eos_id;
            SP.think = SP.think_end = -1;
            g_accum = 1; g_low_special = 1;
        } else if (style == 3 && ((g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK) == CHAT_KIND_BITNET) {
            g_kind = CHAT_KIND_BITNET;
            g_bos_id = g_chat_bos >= 0 ? g_chat_bos : tok_special(tok, "<|begin_of_text|>");
            if (model_is_gguf(m) && g_bos_id < 0) g_bos_id = tok_gguf_llama3_special(tok, "<|begin_of_text|>");
            int eot = tok_special(tok, "<|eot_id|>");
            if (model_is_gguf(m) && eot < 0) eot = tok_gguf_llama3_special(tok, "<|eot_id|>");
            int end_txt = tok_special(tok, "<|end_of_text|>");
            if (model_is_gguf(m) && end_txt < 0) end_txt = tok_gguf_llama3_special(tok, "<|end_of_text|>");
            if (eot < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the BitNet <|eot_id|> chat token");
                return -1;
            }
            g_inst_end = eot; g_eos_id = eot;
            SP.im_start = -1; SP.im_end = eot;
            SP.eot = end_txt >= 0 ? end_txt : model_cfg(m, C_EOS);
            SP.think = SP.think_end = -1;
            g_accum = 1; g_low_special = 1;
        } else if (style == 3 && ((g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK) == CHAT_KIND_TEKKEN) {
            g_kind = CHAT_KIND_TEKKEN;
            g_bos_id = g_chat_bos >= 0 ? g_chat_bos : tok_special(tok, "<s>");
            g_eos_id = tok_special(tok, "</s>");
            g_inst = tok_special(tok, "[INST]");
            g_inst_end = tok_special(tok, "[/INST]");
            g_tek_sys = tok_special(tok, "[SYSTEM_PROMPT]");
            g_tek_sys_end = tok_special(tok, "[/SYSTEM_PROMPT]");
            g_tek_ms = tok_special(tok, "[MODEL_SETTINGS]");
            g_tek_ms_end = tok_special(tok, "[/MODEL_SETTINGS]");
            if (g_eos_id < 0 || g_bos_id < 0 || g_inst < 0 || g_inst_end < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks Tekken chat tokens (<s>, </s>, [INST], [/INST])");
                return -1;
            }
            SP.im_start = -1; SP.im_end = g_eos_id; SP.eot = g_eos_id;
            SP.think = tok_special(tok, "[THINK]");
            SP.think_end = tok_special(tok, "[/THINK]");
            g_accum = 1; g_low_special = 1;
        } else if (style == 3) {
            g_kind = (g_chat_flags >> CHAT_KIND_SHIFT) & CHAT_KIND_MASK;
            g_bos_id = g_chat_bos >= 0 ? g_chat_bos : tok_special(tok, "<s>"); g_eos_id = tok_special(tok, "</s>");
            g_inst = tok_special(tok, "[INST]"); g_inst_end = tok_special(tok, "[/INST]");
            if (g_eos_id < 0 || g_bos_id < 0 || (g_kind == CHAT_KIND_MISTRAL3 && (g_inst < 0 || g_inst_end < 0))) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the chat tokens (<s>, </s>, [INST], [/INST])");
                return -1;
            }
            SP.im_start = -1; SP.im_end = g_eos_id; SP.think = SP.think_end = -1; g_accum = 1;
        } else if (style == 1) {
            g_llama3 = 1;
            SP.im_start = tok_special(tok, "<|start_header_id|>"); g_hdr_end = tok_special(tok, "<|end_header_id|>");
            SP.im_end = tok_special(tok, "<|eot_id|>"); SP.eot = tok_special(tok, "<|end_of_text|>"); g_eom = tok_special(tok, "<|eom_id|>");
            if (model_is_gguf(m)) {
                if (SP.im_start < 0) SP.im_start = tok_gguf_llama3_special(tok, "<|start_header_id|>");
                if (g_hdr_end < 0) g_hdr_end = tok_gguf_llama3_special(tok, "<|end_header_id|>");
                if (SP.im_end < 0) SP.im_end = tok_gguf_llama3_special(tok, "<|eot_id|>");
                if (SP.eot < 0) SP.eot = tok_gguf_llama3_special(tok, "<|end_of_text|>");
                if (g_eom < 0) g_eom = tok_gguf_llama3_special(tok, "<|eom_id|>");
            }
            SP.think = SP.think_end = -1;
            if (SP.im_start < 0 || g_hdr_end < 0 || SP.im_end < 0) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks the Llama-3 chat tokens");
                return -1;
            }
        } else if (style == 0 && (SP.im_start < 0 || SP.im_end < 0)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks chat tokens");
            return -1;
        }
        g_lfm3 = session_features(m).liquid_thinking_template;
        g_llama_think = style == 0 && (g_chat_flags & CHAT_THINK) && SP.think >= 0 && SP.think_end >= 0;
        if (style == 2) { SP.im_start = SP.im_end = -1; }
        if (model_is_gguf(m) && (tok->gg_qwen3 || session_features(m).liquid_chat || style != 2)) {
            if (style == 0 || style == 2) {
                if (SP.eot < 0) SP.eot = tok_special(tok, "<|endoftext|>");
                if (SP.im_end < 0) SP.im_end = tok_special(tok, "<|im_end|>");
                if (!g_lfm3 && !g_llama_think) SP.think = SP.think_end = -1;
                g_eom = -1;
            }
        } else if (model_is_gguf(m)) {
            SP.eot = tok_gguf_llama3_special(tok, "<|end_of_text|>");
            SP.im_end = tok_gguf_llama3_special(tok, "<|eot_id|>");
            g_eom = tok_gguf_llama3_special(tok, "<|eom_id|>");
            SP.think = SP.think_end = -1;
        }
    } else if (SP.im_start < 0 || SP.im_end < 0 || SP.think < 0 || SP.think_end < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "tokenizer lacks chat tokens");
        return -1;
    }
    if (vis_ptr && *vis_ptr && (SP.img < 0 || SP.vstart < 0 || SP.vend < 0)) {
        vision_free(*vis_ptr);
        *vis_ptr = NULL;
    }
    SP.tc = tok_special(tok, "<tool_call>"); SP.tc_end = tok_special(tok, "</tool_call>");
    SP.tr = tok_special(tok, "<tool_response>"); SP.tr_end = tok_special(tok, "</tool_response>");
    if (g_kind == CHAT_KIND_GEMMA4) {
        if (SP.tc < 0) SP.tc = tok_special(tok, "<|tool_call>");
        if (SP.tc_end < 0) SP.tc_end = tok_special(tok, "<tool_call|>");
        if (SP.tr < 0) SP.tr = tok_special(tok, "<|tool_response>");
        if (SP.tr_end < 0) SP.tr_end = tok_special(tok, "<tool_response|>");
    }
    g_tools_json = family == FAMILY_LLAMA && g_llama3 && (g_chat_flags & CHAT_TOOLS_JSON) && (g_chat_flags & CHAT_PREAMBLE);
    g_tools_xml = family == FAMILY_LLAMA && (g_chat_flags & CHAT_TOOLS_XML) && SP.tr >= 0 && SP.tr_end >= 0;
    g_mis_at = tok_special(tok, "[AVAILABLE_TOOLS]");
    g_mis_at_end = tok_special(tok, "[/AVAILABLE_TOOLS]");
    g_mis_tc = tok_special(tok, "[TOOL_CALLS]");
    g_mis_tr = tok_special(tok, "[TOOL_RESULTS]");
    g_mis_tr_end = tok_special(tok, "[/TOOL_RESULTS]");
    if (g_kind == CHAT_KIND_MISTRAL3 || g_kind == CHAT_KIND_TEKKEN || g_kind == CHAT_KIND_MISTRAL1)
        g_tool_fmt = TOOL_FMT_MISTRAL;
    else if (g_kind == CHAT_KIND_GEMMA4)
        g_tool_fmt = TOOL_FMT_GEMMA4;
    else if (g_tools_json)
        g_tool_fmt = TOOL_FMT_LLAMA_JSON;
    else if (g_tools_xml)
        g_tool_fmt = TOOL_FMT_MINICPM_XML;
    else if ((family == FAMILY_QWEN35 && SP.tc >= 0 && SP.tc_end >= 0 && SP.tr >= 0 && SP.tr_end >= 0) ||
             (family == FAMILY_QWEN4 && SP.tc >= 0 && SP.tc_end >= 0) ||
             (family == FAMILY_LLAMA && (g_chat_flags & CHAT_TOOLS_QWEN) &&
              SP.tc >= 0 && SP.tc_end >= 0 && SP.tr >= 0 && SP.tr_end >= 0))
        g_tool_fmt = TOOL_FMT_QWEN_XML;
    else
        g_tool_fmt = TOOL_FMT_NONE;
    SP.added0 = model_is_gguf(m) ? g_chat_bos : SP.im_start >= 0 ? SP.im_start : tok->n_vocab;
    if (session_features(m).liquid_thinking_template) SP.added0 = tok_special(tok, "<|pad|>");
    if (SP.eot >= 0 && SP.eot < SP.added0) SP.added0 = SP.eot;
    if (SP.im_end >= 0 && SP.im_end < SP.added0) SP.added0 = SP.im_end;
    if (g_ink) SP.added0 = tok->n_vocab - 60;
    if (g_kind) SP.added0 = tok->n_vocab;
    if (family == FAMILY_LLAMA && !g_llama3 && !g_kind && SP.added0 < 256) { SP.added0 = tok->n_vocab; g_low_special = 1; }
    if (g_kind == CHAT_KIND_GEMMA4) SP.added0 = tok->n_vocab;
    if (family == FAMILY_MINICPM5 || (family == FAMILY_LLAMA && !g_llama3)) added_init(tok, 0, 12);
    added_init(tok, SP.added0, tok->n_vocab);
    if (g_tools_xml) {
        for (int id = 0; id < tok->n_vocab && id < 2048 && g_nadded < 1024; id++) {
            int len; const uint8_t *b = tok_bytes(tok, id, &len);
            if (tok->is_special[id] && len > 1 && b[0] == '<') {
                g_added[g_nadded].s = (const char *)b; g_added[g_nadded].len = len; g_added[g_nadded].id = id; g_nadded++;
            }
        }
    }

    const char *e = s->effort[0] ? s->effort : "auto";
    int llama_auto = 0;
    if (g_si_effort) {
        if (!strcmp(e, "auto")) {
            e = "medium";
            if (!s->quiet) fprintf(stderr, "thinking: medium (Superintelligence-1 default; set effort = none/low/medium/high to change)\n");
        }
    } else if (!strcmp(e, "auto") && family == FAMILY_LLAMA && !g_lfm3) {
        llama_auto = g_llama_think; e = "off";
        if (!s->quiet && g_llama_think) fprintf(stderr, "thinking: the model's own choice (effort = on writes <think>, effort = off skips it)\n");
    }
    if (!strcmp(e, "auto")) {
        int def = model_cfg(m, C_THINK_DEFAULT);
        if (!def)
            def = model_cfg(m, C_FAMILY) == FAMILY_QWEN35 && !model_cfg(m, C_EXPERTS) && model_cfg(m, C_HIDDEN) <= 2048 ? 2 : 1;
        e = model_cfg(m, C_FAMILY) == FAMILY_QWEN4 ? "high" : def == 2 ? "off" : "on";
        if (!s->quiet && !g_ink) fprintf(stderr, "thinking: %s (the model's default; set effort = on/off to change)\n", e);
    }
    int thinking_on = strcmp(e, "off") != 0 && strcmp(e, "none") != 0 && !g_ink;
    if (family == FAMILY_LLAMA && !g_llama_think) thinking_on = 0;
    g_think_unset = llama_auto;
    if (g_kind == CHAT_KIND_GEMMA4) {
        g_gemma_think = strcmp(e, "off") && strcmp(e, "auto") && strcmp(e, "none");
        thinking_on = 0; g_think_unset = 1;
    } else if (g_kind == CHAT_KIND_TEKKEN) {
        const char *req_e = s->effort[0] ? s->effort : "auto";
        int off = !strcmp(req_e, "off") || !strcmp(req_e, "none") || !strcmp(req_e, "minimal");
        g_tek_skip_think = off;
        g_tek_effort = off ? NULL : (!strcmp(req_e, "low") ? "low" : !strcmp(req_e, "max") ? "max" : "high");
        thinking_on = 0; g_think_unset = 1;
    }
    if (out_family) *out_family = family;
    if (out_tools_ok)
        *out_tools_ok = (g_tool_fmt != TOOL_FMT_NONE);
    if (out_thinking_on) *out_thinking_on = thinking_on;
    if (out_effort_default && eff_cap)
        snprintf(out_effort_default, eff_cap, "%s", llama_auto ? "auto" : e);
    return 0;
}

static void srv_stem(const char *path, char *out, size_t cap) {
    if (!out || !cap) return;
    const char *b = path ? path : "";
    for (const char *q = b; *q; ++q)
        if (*q == '/' || *q == '\\') b = q + 1;
    snprintf(out, cap, "%.*s", (int)(cap - 1), b);
    char *dot = strrchr(out, '.');
    if (dot && dot != out) *dot = 0;
}

static int srv_path_equal(const char *a, const char *b) {
    if (!a || !b || !*a || !*b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a, cb = (unsigned char)*b;
        if (ca == '\\') ca = '/';
        if (cb == '\\') cb = '/';
#ifdef _WIN32
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
#endif
        if (ca != cb) return 0;
        ++a; ++b;
    }
    return *a == 0 && *b == 0;
}

static int srv_pkg_is_servable(const char *path) {
    PackageIdentity id = package_identify(path);
    return id.status == PKG_RECOGNIZED &&
           (id.kind == PKG_CLASSIC || id.kind == PKG_TEXT ||
            id.kind == PKG_GGUF || id.kind == PKG_DENSE_PILOT);
}

static int srv_format_opt(const Settings *s, int k, char *dst, size_t n) {
    if (k >= 0 && k < N_OPTS && OPTS[k].type == T_DBL) {
        double v;
        memcpy(&v, (const char *)s + OPTS[k].off, sizeof v);
        int len = snprintf(dst, n, "%.6g", v);
        return (len > 0 && (size_t)len < n) ? 0 : -1;
    }
    return format_opt(s, k, dst, n);
}

/* Updates selected keys in an INI file while preserving all user comments,
   blank lines, line endings, and untouched settings. */
static int srv_save_ini_keys(const char *path, const Settings *s, const int *keys, int nkeys) {
    if (!path || !*path || !s || !keys || nkeys <= 0) return -1;
    enum { INI_CAP = 16 * 1024 * 1024 };
    IniBuf old = {0}, out = {0};
    int rc = -1;
    int updated[64] = {0};
    if (nkeys > 64) nkeys = 64;

    FILE *f = fopen_utf8(path, "rb");
    if (!f && errno != ENOENT) goto done;
    if (f) {
        char buf[8192]; size_t n; int ok = 1;
        while ((n = fread(buf, 1, sizeof buf, f)) != 0)
            if (memchr(buf, 0, n) || n > INI_CAP - old.n || ini_put(&old, buf, n)) { ok = 0; break; }
        if (ferror(f)) ok = 0;
        if (fclose(f)) ok = 0;
        if (!ok) goto done;
    }

    const char *eol = old.p && strstr(old.p, "\r\n") ? "\r\n" : "\n";
    const char *p = old.p ? old.p : "";
    if (!strncmp(p, "\xEF\xBB\xBF", 3)) {
        if (ini_put(&out, p, 3)) goto done;
        p += 3;
    }
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t raw = nl ? (size_t)(nl + 1 - p) : strlen(p), len = raw;
        while (len && (p[len - 1] == '\n' || p[len - 1] == '\r')) --len;
        char ln[8192];
        if (len >= sizeof ln) {
            if (ini_put(&out, p, raw)) goto done;
            p += raw;
            continue;
        }
        memcpy(ln, p, len);
        ln[len] = 0;
        int k = -1; char *v = NULL;
        int kind = ini_parse(ln, &k, &v);
        int match = -1;
        if (kind > 0) {
            for (int i = 0; i < nkeys; ++i)
                if (keys[i] == k) { match = i; break; }
        }
        if (match >= 0) {
            char want[4096], line[4400];
            if (srv_format_opt(s, k, want, sizeof want) || ini_assignment(line, sizeof line, k, want)) goto done;
            if (!updated[match]) {
                if (ini_string(&out, line) || ini_string(&out, eol)) goto done;
                updated[match] = 1;
            }
        } else {
            if (ini_put(&out, p, raw)) goto done;
        }
        p += raw;
    }
    for (int i = 0; i < nkeys; ++i) {
        if (updated[i] || keys[i] < 0) continue;
        char want[4096], line[4400];
        if (srv_format_opt(s, keys[i], want, sizeof want) || ini_assignment(line, sizeof line, keys[i], want)) goto done;
        if (out.n && out.p[out.n - 1] != '\n' && !(out.n == 3 && !memcmp(out.p, "\xEF\xBB\xBF", 3)) &&
            ini_string(&out, eol)) goto done;
        if (ini_string(&out, line) || ini_string(&out, eol)) goto done;
    }
    rc = atomic_write_utf8(path, out.p, out.n);
done:
    free(old.p);
    free(out.p);
    return rc;
}

static void srv_resolve_root(const Srv *S, char *buf, size_t cap) {
    if (S->base.models_dir[0]) {
        snprintf(buf, cap, "%s", S->base.models_dir);
        return;
    }
    if (library_default(buf, cap) == 0 && buf[0]) return;
    snprintf(buf, cap, ".");
}

static char *srv_json_err(int *status, int code, const char *msg) {
    *status = code;
    server_json_enter();
    cJSON *o = cJSON_CreateObject();
    if (o) cJSON_AddStringToObject(o, "error", msg ? msg : "internal error");
    char *s = o ? cJSON_PrintUnformatted(o) : NULL;
    cJSON_Delete(o);
    server_json_leave();
    return s;
}

static int srv_sessions_dir(char *out, size_t cap);
static int convert_dir_exists(const char *path);
static uint64_t convert_file_size(const char *path);
static int srv_ends_with_ci(const char *s, const char *suf);
static int srv_contains_ci(const char *hay, const char *needle);
static int hf_is_multi_shard_gguf(const char *name);

static double srv_disk_free_gb(const char *dir_path) {
#ifdef _WIN32
    if (!dir_path || !*dir_path) return -1.0;
    wchar_t w[1100];
    ULARGE_INTEGER avail;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir_path, -1, w, (int)(sizeof w / sizeof w[0])) &&
        GetDiskFreeSpaceExW(w, &avail, NULL, NULL))
        return (double)avail.QuadPart / 1e9;
    if (isalpha((unsigned char)dir_path[0]) && dir_path[1] == ':') {
        wchar_t drv[4] = { (wchar_t)toupper((unsigned char)dir_path[0]), L':', L'\\', 0 };
        if (GetDiskFreeSpaceExW(drv, &avail, NULL, NULL))
            return (double)avail.QuadPart / 1e9;
    }
    return -1.0;
#else
    if (!dir_path || !*dir_path) return -1.0;
    struct statvfs st;
    if (statvfs(dir_path, &st) == 0)
        return ((double)st.f_bavail * (double)st.f_frsize) / 1e9;
    return -1.0;
#endif
}

static int srv_norm_dir(const char *in, char *out, size_t cap) {
    if (!in || !*in || !out || cap < 4) return -1;
    while (*in == ' ' || *in == '\t') ++in;
    size_t n = strlen(in);
    while (n > 0 && (in[n - 1] == ' ' || in[n - 1] == '\t' || in[n - 1] == '\r' || in[n - 1] == '\n')) --n;
    if (!n || n >= cap) return -1;
    memcpy(out, in, n);
    out[n] = 0;
    if (strstr(out, "..")) return -1;
#ifdef _WIN32
    for (size_t i = 0; i < n; ++i) if (out[i] == '/') out[i] = '\\';
    if (isalpha((unsigned char)out[0]) && out[1] == ':' && n == 2 && cap > 3) {
        out[2] = '\\'; out[3] = 0; n = 3;
    }
    while (n > 3 && out[n - 1] == '\\') out[--n] = 0;
#else
    while (n > 1 && out[n - 1] == '/') out[--n] = 0;
#endif
    return 0;
}

static int srv_scan_roots_file(char *out, size_t cap) {
    char sdir[960] = "";
    if (srv_sessions_dir(sdir, sizeof sdir) != 0) return -1;
    char *sl = NULL;
    for (char *p = sdir; *p; ++p) if (*p == '/' || *p == '\\') sl = p;
    if (sl && sl > sdir) *sl = 0;
#ifdef _WIN32
    int k = snprintf(out, cap, "%s\\scan_roots.json", sdir);
#else
    int k = snprintf(out, cap, "%s/scan_roots.json", sdir);
#endif
    return (k > 0 && (size_t)k < cap) ? 0 : -1;
}

static int srv_scan_roots_load(char (*roots)[1024], int cap) {
    if (!roots || cap <= 0) return 0;
    char path[1100] = "";
    if (srv_scan_roots_file(path, sizeof path) != 0) return 0;
    char *txt = NULL; size_t len = 0;
    if (read_file(path, &txt, &len) != 0 || !txt) return 0;
    cJSON *root = server_json_parse(txt);
    free(txt);
    int n = 0;
    if (root && cJSON_IsObject(root)) {
        cJSON *arr = cJSON_GetObjectItemCaseSensitive(root, "roots");
        if (arr && cJSON_IsArray(arr)) {
            cJSON *it = NULL;
            cJSON_ArrayForEach(it, arr) {
                if (n >= cap) break;
                if (!cJSON_IsString(it) || !it->valuestring) continue;
                char norm[1024];
                if (srv_norm_dir(it->valuestring, norm, sizeof norm) != 0) continue;
                int dup = 0;
                for (int i = 0; i < n; ++i)
                    if (srv_path_equal(roots[i], norm)) { dup = 1; break; }
                if (!dup) snprintf(roots[n++], 1024, "%s", norm);
            }
        }
    }
    cJSON_Delete(root);
    return n;
}

static int srv_scan_roots_save(char (*roots)[1024], int n) {
    char path[1100] = "";
    if (srv_scan_roots_file(path, sizeof path) != 0) return -1;
    server_json_enter();
    cJSON *obj = cJSON_CreateObject();
    cJSON *arr = obj ? cJSON_AddArrayToObject(obj, "roots") : NULL;
    if (arr) {
        for (int i = 0; i < n; ++i)
            if (roots[i][0]) cJSON_AddItemToArray(arr, cJSON_CreateString(roots[i]));
    }
    char *txt = obj ? cJSON_PrintUnformatted(obj) : NULL;
    cJSON_Delete(obj);
    server_json_leave();
    if (!txt) return -1;
    int rc = atomic_write_utf8(path, txt, strlen(txt));
    free(txt);
    return rc;
}

static int name_is_solospec_dir(const char *name);
static int srv_is_pinned_lightning(const Srv *S);

static int srv_is_dflash_file(const char *nm) {
    return nm && (srv_ends_with_ci(nm, ".dflash") || srv_ends_with_ci(nm, ".dflash2"));
}

static int srv_is_solospec_file(const char *nm) {
    return nm && srv_ends_with_ci(nm, ".solospec");
}

static int srv_path_is_subpath(const char *parent, const char *child) {
    if (!parent || !child || !*parent || !*child) return 0;
    size_t pl = strlen(parent), cl = strlen(child);
    /* Never treat a bare drive root (C:\ or /) as a dedup parent. */
    if (pl <= 3 && (parent[pl - 1] == '\\' || parent[pl - 1] == '/')) return 0;
    if (cl <= pl) return 0;
    for (size_t i = 0; i < pl; ++i) {
        unsigned char a = (unsigned char)parent[i], b = (unsigned char)child[i];
        if (a == '\\') a = '/';
        if (b == '\\') b = '/';
#ifdef _WIN32
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
#endif
        if (a != b) return 0;
    }
    return child[pl] == '\\' || child[pl] == '/';
}

static void srv_add_unique_root(char (*roots)[1024], int *is_custom, int *nr, int cap,
                                const char *dir, int custom) {
    if (!dir || !*dir || !nr || *nr >= cap) return;
    char norm[1024];
    if (srv_norm_dir(dir, norm, sizeof norm) != 0) return;
    for (int i = 0; i < *nr; ++i) {
        if (srv_path_equal(roots[i], norm)) {
            if (is_custom && custom) is_custom[i] = 1;
            return;
        }
        /* Skip redundant nested subfolder when a non-drive-root parent is already indexed. */
        if (custom && srv_path_is_subpath(roots[i], norm)) return;
    }
    snprintf(roots[*nr], 1024, "%s", norm);
    if (is_custom) is_custom[*nr] = custom;
    (*nr)++;
}

static int srv_collect_roots(const Srv *S, char (*roots)[1024], int *is_custom, int cap) {
    int nr = 0;
    char primary[1024];
    srv_resolve_root(S, primary, sizeof primary);
    srv_add_unique_root(roots, is_custom, &nr, cap, primary, 0);
#ifdef _WIN32
    if (convert_dir_exists("C:\\Models"))
        srv_add_unique_root(roots, is_custom, &nr, cap, "C:\\Models", 0);
    if (convert_dir_exists("D:\\Models"))
        srv_add_unique_root(roots, is_custom, &nr, cap, "D:\\Models", 0);
#else
    const char *home = getenv("HOME");
    if (home && home[0]) {
        char hm[1024];
        snprintf(hm, sizeof hm, "%s/Models", home);
        if (convert_dir_exists(hm)) srv_add_unique_root(roots, is_custom, &nr, cap, hm, 0);
    }
#endif
    char (*saved)[1024] = (char (*)[1024])calloc(64, 1024);
    if (saved) {
        int ns = srv_scan_roots_load(saved, 64);
        for (int i = 0; i < ns; ++i)
            srv_add_unique_root(roots, is_custom, &nr, cap, saved[i], 1);
        free(saved);
    }
    return nr;
}

static void srv_path_parent(const char *path, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = 0;
    if (!path || !*path) return;
    const char *sl = NULL;
    for (const char *p = path; *p; ++p) if (*p == '/' || *p == '\\') sl = p;
    if (!sl) { snprintf(out, cap, "."); return; }
    size_t len = (size_t)(sl - path);
#ifdef _WIN32
    if (len == 2 && isalpha((unsigned char)path[0]) && path[1] == ':') len = 3;
#else
    if (len == 0) len = 1;
#endif
    if (len >= cap) len = cap - 1;
    memcpy(out, path, len);
    out[len] = 0;
}

static void srv_path_drive(const char *path, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = 0;
    if (!path || !*path) { snprintf(out, cap, "/"); return; }
#ifdef _WIN32
    if (isalpha((unsigned char)path[0]) && path[1] == ':') {
        snprintf(out, cap, "%c:\\", (char)toupper((unsigned char)path[0]));
        return;
    }
#endif
    snprintf(out, cap, "/");
}

static const char *srv_infer_format(const char *path) {
    if (srv_ends_with_ci(path, ".gguf")) return "gguf";
    if (srv_ends_with_ci(path, ".q4pc")) return "q4pc";
    if (srv_ends_with_ci(path, ".tzf") || srv_ends_with_ci(path, ".tzf.gz")) return "tzf";
    return "vklm";
}

static const char *srv_infer_quant(const char *name) {
    if (!name || !*name) return "";
    if (srv_contains_ci(name, "mxfp4")) return "MXFP4";
    if (srv_contains_ci(name, "nvfp4")) return "NVFP4";
    if (srv_contains_ci(name, "exl3") || srv_contains_ci(name, "1.9bpw")) return "EXL3";
    if (srv_contains_ci(name, "iq4_nl") || srv_contains_ci(name, "iq4nl")) return "IQ4_NL";
    if (srv_contains_ci(name, "i2_s")) return "I2_S";
    if (srv_contains_ci(name, "tq2") || srv_contains_ci(name, "tq1")) return "TQ2";
    if (srv_contains_ci(name, "kf4")) return "KF4";
    if (srv_contains_ci(name, "q2-had") || srv_contains_ci(name, "q2_had")) return "Q2-HAD";
    if (srv_contains_ci(name, "q3-had") || srv_contains_ci(name, "q3_had")) return "Q3-HAD";
    if (srv_contains_ci(name, "q4_k_m")) return "Q4_K_M";
    if (srv_contains_ci(name, "q4_k_xl")) return "Q4_K_XL";
    if (srv_contains_ci(name, "q4_k_s")) return "Q4_K_S";
    if (srv_contains_ci(name, "q4_0")) return "Q4_0";
    if (srv_contains_ci(name, "q5_k")) return "Q5_K";
    if (srv_contains_ci(name, "q6_k")) return "Q6_K";
    if (srv_contains_ci(name, "q8_0") || srv_contains_ci(name, "q8_k") || srv_contains_ci(name, "-q8")) return "Q8";
    if (srv_contains_ci(name, "q3_k") || srv_contains_ci(name, "-q3")) return "Q3";
    if (srv_contains_ci(name, "q2_k") || srv_contains_ci(name, "-q2")) return "Q2";
    if (srv_contains_ci(name, "-q4") || srv_contains_ci(name, "_q4") || srv_contains_ci(name, "q4pc")) return "Q4";
    if (srv_contains_ci(name, "bf16")) return "BF16";
    if (srv_contains_ci(name, "f16")) return "F16";
    if (srv_contains_ci(name, "f32")) return "F32";
    return "";
}

static const char *srv_infer_family(const char *name) {
    if (!name || !*name) return "";
    if (srv_contains_ci(name, "nemochonk")) return "NemoChonk";
    if (srv_contains_ci(name, "nemotron") || srv_contains_ci(name, "cascade")) return "Nemotron";
    if (srv_contains_ci(name, "qwen4") || srv_contains_ci(name, "phaseqwen4")) return "Qwen4";
    if (srv_contains_ci(name, "qwen3.6") || srv_contains_ci(name, "qwen3.5")) return "Qwen3.5";
    if (srv_contains_ci(name, "qwen")) return "Qwen";
    if (srv_contains_ci(name, "muse") || srv_contains_ci(name, "glimmer")) return "Muse";
    if (srv_contains_ci(name, "gemma")) return "Gemma";
    if (srv_contains_ci(name, "deepseek")) return "DeepSeek";
    if (srv_contains_ci(name, "inkling")) return "Inkling";
    if (srv_contains_ci(name, "bitnet")) return "BitNet";
    if (srv_contains_ci(name, "superintelligence")) return "Superintelligence";
    if (srv_contains_ci(name, "lfm")) return "LFM";
    if (srv_contains_ci(name, "jev")) return "JEV";
    if (srv_contains_ci(name, "occ-")) return "OCC";
    if (srv_contains_ci(name, "llama")) return "Llama";
    if (srv_contains_ci(name, "mistral") || srv_contains_ci(name, "mixtral")) return "Mistral";
    if (srv_contains_ci(name, "smollm")) return "SmolLM";
    return "";
}

static const char *srv_infer_family_path(const char *stem, const char *parent_or_path) {
    const char *f = srv_infer_family(stem);
    if (f && f[0]) return f;
    return srv_infer_family(parent_or_path);
}

static const char *srv_family_group(const char *fam) {
    if (!fam || !*fam) return "";
    if (!strncmp(fam, "Qwen", 4)) return "Qwen";
    return fam;
}

static void srv_peek_safetensors_arch(const char *dir, int has_params, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = 0;
    char p[1100];
#ifdef _WIN32
    snprintf(p, sizeof p, "%s\\%s", dir, has_params ? "params.json" : "config.json");
#else
    snprintf(p, sizeof p, "%s/%s", dir, has_params ? "params.json" : "config.json");
#endif
    FILE *f = fopen_utf8(p, "rb");
    if (!f) return;
    char buf[8192];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    if (has_params) {
        if (strstr(buf, "dsa") || strstr(buf, "wide_residual") || strstr(buf, "gdp"))
            snprintf(out, cap, "NemoChonk");
        else
            snprintf(out, cap, "Mistral");
        return;
    }
    const char *k = strstr(buf, "\"architectures\"");
    if (k) {
        const char *q1 = strchr(k + 15, '"');
        if (q1) {
            const char *q2 = strchr(q1 + 1, '"');
            if (q2 && q2 > q1 + 1) {
                size_t l = (size_t)(q2 - q1 - 1);
                if (l >= cap) l = cap - 1;
                memcpy(out, q1 + 1, l);
                out[l] = 0;
                return;
            }
        }
    }
    k = strstr(buf, "\"model_type\"");
    if (k) {
        const char *c = strchr(k + 12, ':');
        const char *q1 = c ? strchr(c, '"') : NULL;
        const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
        if (q1 && q2 && q2 > q1 + 1) {
            size_t l = (size_t)(q2 - q1 - 1);
            if (l >= cap) l = cap - 1;
            memcpy(out, q1 + 1, l);
            out[l] = 0;
        }
    }
}

static int srv_folder_is_safetensors(const char *dir, int *out_shards, uint64_t *out_bytes,
                                     char *arch_out, size_t arch_cap, int *out_has_vklm) {
    if (out_shards) *out_shards = 0;
    if (out_bytes) *out_bytes = 0;
    if (arch_out && arch_cap) arch_out[0] = 0;
    if (out_has_vklm) *out_has_vklm = 0;
    if (!dir || !*dir) return 0;
    int has_cfg = 0, has_params = 0, shards = 0, has_vklm = 0;
    uint64_t total = 0;
#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, -1, wdir, 1100)) return 0;
    if (swprintf(pat, 1120, L"%ls\\*", wdir) < 0) return 0;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        char nm[512];
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, (int)sizeof nm, NULL, NULL)) continue;
        if (!strcmp(nm, "config.json")) has_cfg = 1;
        else if (!strcmp(nm, "params.json")) has_params = 1;
        else if (srv_ends_with_ci(nm, ".safetensors") && !srv_contains_ci(nm, "adapter_model")) {
            shards++;
            total += ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
        } else if (srv_ends_with_ci(nm, ".vklm")) has_vklm = 1;
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *nm = e->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..")) continue;
        if (!strcmp(nm, "config.json")) has_cfg = 1;
        else if (!strcmp(nm, "params.json")) has_params = 1;
        else if (srv_ends_with_ci(nm, ".safetensors") && !srv_contains_ci(nm, "adapter_model")) {
            char full[1100];
            if (snprintf(full, sizeof full, "%s/%s", dir, nm) < (int)sizeof full) {
                shards++;
                total += convert_file_size(full);
            }
        } else if (srv_ends_with_ci(nm, ".vklm")) has_vklm = 1;
    }
    closedir(d);
#endif
    if ((!has_cfg && !has_params) || shards <= 0) return 0;
    if (out_shards) *out_shards = shards;
    if (out_bytes) *out_bytes = total;
    if (out_has_vklm) *out_has_vklm = has_vklm;
    if (arch_out && arch_cap) srv_peek_safetensors_arch(dir, has_params && !has_cfg, arch_out, arch_cap);
    return 1;
}

static void srv_add_convertible_obj(cJSON *arr, const char *dir, int shards, uint64_t bytes,
                                    const char *arch, int has_vklm) {
    if (!arr || !dir || !*dir) return;
    char name[256] = "", parent[1024] = "", drv[16] = "";
    const char *leaf = dir;
    for (const char *p = dir; *p; ++p) if (*p == '/' || *p == '\\') leaf = p + 1;
    snprintf(name, sizeof name, "%s", leaf[0] ? leaf : dir);
    srv_path_parent(dir, parent, sizeof parent);
    srv_path_drive(dir, drv, sizeof drv);
    double gb = floor(((double)bytes / 1e9) * 100.0 + 0.5) / 100.0;
    cJSON *o = cJSON_CreateObject();
    if (!o) return;
    cJSON_AddStringToObject(o, "name", name);
    cJSON_AddStringToObject(o, "path", dir);
    cJSON_AddStringToObject(o, "dir", parent);
    cJSON_AddStringToObject(o, "drive", drv);
    cJSON_AddStringToObject(o, "kind", "safetensors");
    cJSON_AddStringToObject(o, "arch", (arch && arch[0]) ? arch : srv_infer_family(name));
    cJSON_AddNumberToObject(o, "shards", shards);
    cJSON_AddNumberToObject(o, "size_gb", gb);
    cJSON_AddBoolToObject(o, "has_vklm", has_vklm);
    cJSON_AddItemToArray(arr, o);
}

static void srv_scan_convertible_shallow(cJSON *arr, const char *dir, int depth,
                                         char (*seen)[1024], int *nseen, int max_seen) {
    if (!arr || !dir || !*dir || depth < 0) return;
    if (srv_contains_ci(dir, ".vkllm_st_")) return;
    int shards = 0, has_vklm = 0; uint64_t bytes = 0; char arch[96] = "";
    if (srv_folder_is_safetensors(dir, &shards, &bytes, arch, sizeof arch, &has_vklm)) {
        for (int i = 0; i < *nseen; ++i)
            if (srv_path_equal(seen[i], dir)) return;
        if (*nseen < max_seen) snprintf(seen[(*nseen)++], 1024, "%s", dir);
        srv_add_convertible_obj(arr, dir, shards, bytes, arch, has_vklm);
        return;
    }
    if (depth == 0) return;
#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, -1, wdir, 1100)) return;
    if (swprintf(pat, 1120, L"%ls\\*", wdir) < 0) return;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        char nm[512];
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, (int)sizeof nm, NULL, NULL)) continue;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s\\%s", dir, nm) < (int)sizeof child)
            srv_scan_convertible_shallow(arr, child, depth - 1, seen, nseen, max_seen);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *nm = e->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s/%s", dir, nm) < (int)sizeof child) {
            struct stat st;
            if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode))
                srv_scan_convertible_shallow(arr, child, depth - 1, seen, nseen, max_seen);
        }
    }
    closedir(d);
#endif
}

static void srv_default_dest_dir(const Srv *S, char *out, size_t cap, double *out_free_gb) {
    char root[1024];
    srv_resolve_root(S, root, sizeof root);
    snprintf(out, cap, "%s", root);
    double fg = srv_disk_free_gb(root);
#ifdef _WIN32
    if (!(toupper((unsigned char)root[0]) == 'C' && root[1] == ':') &&
        fg >= 0.0 && fg < 80.0) {
        double cfree = srv_disk_free_gb("C:\\");
        if (cfree > 100.0) {
            snprintf(out, cap, "C:\\Models");
            fg = cfree;
        }
    }
#endif
    if (out_free_gb) *out_free_gb = fg;
}

static int srv_check_draft_lm_compat(const Srv *S, const char *full_path, char *reason, size_t rcap) {
    if (reason && rcap) reason[0] = 0;
    if (!S || (!S->m && S->text_rt)) {
        if (reason && rcap) snprintf(reason, rcap, "Active target uses specialized runtime (external draft LMs unsupported)");
        return 0;
    }
    if (!S->m || model_jev_available(S->m) || !model_truncatable(S->m)) {
        if (reason && rcap) snprintf(reason, rcap, "Needs plain-attention target model");
        return 0;
    }
    if (!full_path || !*full_path) {
        if (reason && rcap) snprintf(reason, rcap, "Draft model path is empty");
        return 0;
    }
    if (srv_ends_with_ci(full_path, ".gguf")) {
        if (srv_contains_ci(full_path, "jev")) {
            if (reason && rcap) snprintf(reason, rcap, "JEV decision model cannot serve as draft");
            return 0;
        }
        if (srv_contains_ci(full_path, "lfm2") || srv_contains_ci(full_path, "lfm3")) {
            if (reason && rcap) snprintf(reason, rcap, "Liquid recurrent (LFM2/LFM3) model cannot serve as external draft");
            return 0;
        }
        char gstem[256], gpar[1024];
        srv_stem(full_path, gstem, sizeof gstem);
        srv_path_parent(full_path, gpar, sizeof gpar);
        const char *gfam = srv_infer_family_path(gstem, gpar);
        const char *tfam = srv_infer_family_path(S->model_id, S->base.model);
        if (gfam[0] && tfam[0] && strcmp(srv_family_group(gfam), srv_family_group(tfam)) != 0) {
            if (reason && rcap) snprintf(reason, rcap, "Model family mismatch (%s vs target %s)", gfam, tfam);
            return 0;
        }
        return 1;
    }
    FILE *f = fopen_utf8(full_path, "rb");
    if (!f) {
        if (reason && rcap) snprintf(reason, rcap, "Unable to read model header");
        return 0;
    }
    VkllmHeader h;
    size_t n = fread(&h, 1, sizeof h, f);
    fclose(f);
    if (n < sizeof h) {
        if (reason && rcap) snprintf(reason, rcap, "Unable to read model header");
        return 0;
    }
    if (memcmp(h.magic, "VKTXT001", 8) == 0) {
        if (reason && rcap) snprintf(reason, rcap, "Specialized runtime package cannot serve as external draft");
        return 0;
    }
    if ((memcmp(h.magic, VKLLM_MAGIC, 8) != 0 && memcmp(h.magic, Q4PC_MAGIC, 8) != 0) ||
        h.version < 1 || h.version > VKLLM_VERSION) {
        if (reason && rcap)
            snprintf(reason, rcap, "%s",
                     h.version == VKLLM_DENSE_PILOT_VERSION
                         ? "v3 dense pilot cannot serve as external draft"
                         : "Unsupported draft package format");
        return 0;
    }
    if (h.cfg[C_JEV_SLOTS] > 0) {
        if (reason && rcap) snprintf(reason, rcap, "JEV decision model cannot serve as draft");
        return 0;
    }
    if (h.cfg[C_FAMILY] == FAMILY_INKLING2) {
        if (reason && rcap) snprintf(reason, rcap, "Looped Inkling-2 model cannot serve as external draft");
        return 0;
    }
    if (h.cfg[C_FAMILY] == FAMILY_NEMOCHONK) {
        if (reason && rcap) snprintf(reason, rcap, "Recurrent/DeltaNet model cannot serve as external draft");
        return 0;
    }
    int nl = h.cfg[C_LAYERS];
    if (nl < 1 || nl > 256) {
        if (reason && rcap) snprintf(reason, rcap, "Invalid layer count");
        return 0;
    }
    for (int l = 0; l < nl; ++l) {
        if (h.layer_types[l] == 0) {
            if (reason && rcap) snprintf(reason, rcap, "Recurrent/DeltaNet model cannot serve as external draft");
            return 0;
        }
    }
    int dv = h.cfg[C_VOCAB], tv = model_vocab(S->m), tfam = model_cfg(S->m, C_FAMILY);
    int vdiff = dv > tv ? dv - tv : tv - dv;
    if (dv <= 0 || (dv != tv && (h.cfg[C_FAMILY] != tfam || dv <= 256 || tv <= 256 || vdiff > 1024))) {
        if (reason && rcap) snprintf(reason, rcap, "Tokenizer/vocab mismatch (%d vs target %d)", dv, tv);
        return 0;
    }
    if (h.cfg[C_FAMILY] != tfam) {
        if (reason && rcap) snprintf(reason, rcap, "Model family mismatch with active target");
        return 0;
    }
    return 1;
}

static void srv_add_model_obj(cJSON *arr, const Srv *S, const char *full_path,
                              const char *display_path, uint64_t size_bytes) {
    if (!arr || !full_path || !*full_path) return;
    char stem[256], parent[1024], drv[16];
    srv_stem(full_path, stem, sizeof stem);
    srv_path_parent(full_path, parent, sizeof parent);
    srv_path_drive(full_path, drv, sizeof drv);
    int active = S && (srv_path_equal(full_path, S->base.model) ||
                       (S->model_id[0] && !strcmp(stem, S->model_id)));
    double gb = floor(((double)size_bytes / 1e9) * 100.0 + 0.5) / 100.0;
    const char *fmt = srv_infer_format(full_path);
    const char *q = srv_infer_quant(stem);
    const char *fam = srv_infer_family_path(stem, parent);
    char dreason[160] = "";
    int dcompat = active ? 0 : srv_check_draft_lm_compat(S, full_path, dreason, sizeof dreason);
    cJSON *ent = cJSON_CreateObject();
    if (!ent) return;
    cJSON_AddStringToObject(ent, "id", stem);
    cJSON_AddStringToObject(ent, "name", stem);
    cJSON_AddStringToObject(ent, "path", (display_path && display_path[0]) ? display_path : full_path);
    cJSON_AddStringToObject(ent, "full_path", full_path);
    cJSON_AddStringToObject(ent, "dir", parent);
    cJSON_AddStringToObject(ent, "drive", drv);
    cJSON_AddStringToObject(ent, "format", fmt);
    cJSON_AddStringToObject(ent, "quant", q);
    cJSON_AddStringToObject(ent, "family", fam);
    cJSON_AddNumberToObject(ent, "size_gb", gb);
    cJSON_AddBoolToObject(ent, "active", active);
    cJSON_AddBoolToObject(ent, "jev", srv_contains_ci(stem, "jev"));
    cJSON_AddBoolToObject(ent, "draft_compatible", dcompat != 0);
    if (!active && !dcompat && dreason[0]) cJSON_AddStringToObject(ent, "draft_reason", dreason);
    cJSON_AddItemToArray(arr, ent);
}

static int srv_list_add_root(cJSON *arr, const Srv *S, const char *root, int full_path,
                             char (*seen)[1024], int *nseen, int max_seen) {
    SetupModelEntry *items = NULL;
    int count = 0;
    (void)setup_list_models(root, &items, &count);
    if (arr && items) {
        for (int i = 0; i < count; ++i) {
            if (!srv_pkg_is_servable(items[i].path)) continue;
            int dup = 0;
            for (int k = 0; k < *nseen; ++k)
                if (srv_path_equal(seen[k], items[i].path)) { dup = 1; break; }
            if (dup) continue;
            if (*nseen < max_seen) snprintf(seen[(*nseen)++], 1024, "%s", items[i].path);
            srv_add_model_obj(arr, S, items[i].path,
                              full_path ? items[i].path : (items[i].display[0] ? items[i].display : items[i].path),
                              items[i].size_bytes);
        }
    }
    free(items);
    return count;
}

static void srv_discover_speech(const Srv *S, char *asr_out, size_t asr_cap, char *tts_out, size_t tts_cap) {
    if (asr_out && asr_cap) asr_out[0] = 0;
    if (tts_out && tts_cap) tts_out[0] = 0;
    const char *e_asr = env_get("ASR_MODEL");
    if (asr_out && asr_cap && e_asr && e_asr[0] && file_exists(e_asr))
        snprintf(asr_out, asr_cap, "%s", e_asr);
    const char *e_tts = env_get("TTS_MODEL");
    if (tts_out && tts_cap && e_tts && e_tts[0] && file_exists(e_tts))
        snprintf(tts_out, tts_cap, "%s", e_tts);
    if ((!asr_out || asr_out[0]) && (!tts_out || tts_out[0])) return;

    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    if (!roots) return;
    int nroots = srv_collect_roots(S, roots, NULL, 64);
    for (int ri = 0; ri < nroots; ++ri) {
        if ((!asr_out || asr_out[0]) && (!tts_out || tts_out[0])) break;
        SetupModelEntry *items = NULL;
        int count = 0;
        if (setup_list_models(roots[ri], &items, &count) == 0 && items) {
            for (int i = 0; i < count; ++i) {
                PackageIdentity id = package_identify(items[i].path);
                if (id.status != PKG_RECOGNIZED) continue;
                if (asr_out && asr_cap && !asr_out[0] && id.kind == PKG_TRANSCRIPTION)
                    snprintf(asr_out, asr_cap, "%s", items[i].path);
                if (tts_out && tts_cap && !tts_out[0] && id.kind == PKG_SYNTHESIS)
                    snprintf(tts_out, tts_cap, "%s", items[i].path);
            }
            free(items);
        }
    }
    free(roots);
}

static void srv_add_capabilities_flags(cJSON *res, int vis, int asr, int tts) {
    if (!res) return;
    cJSON *cap = cJSON_AddObjectToObject(res, "capabilities");
    if (!cap) return;
    cJSON_AddBoolToObject(cap, "vision", vis != 0);
    cJSON_AddBoolToObject(cap, "asr", asr != 0);
    cJSON_AddBoolToObject(cap, "tts", tts != 0);
}

static char *srv_transcribe_audio(void *user, const unsigned char *data, size_t len, const char *content_type,
                                  const char *language, int partial, int (*alive)(void *), void *client, int *status) {
    Srv *S = (Srv *)user;
    if (!S || !data || !len) return srv_json_err(status, 400, "Empty audio payload.");
    char asr_p[1024] = "";
    srv_discover_speech(S, asr_p, sizeof asr_p, NULL, 0);
    if (!asr_p[0])
        return srv_json_err(status, 503, "No local speech-to-text model (.tzf/.tzf.gz or .vklm) found. Place a TinyASR .tzf.gz, GigaAM, or FastConformer model in your models folder or set VKLLM_ASR_MODEL.");
    const char *lang = (language && language[0]) ? language : "auto";
    if (!S->asr_sess || !srv_path_equal(S->asr_path, asr_p) || strcmp(S->asr_lang, lang)) {
        if (S->asr_sess) { speech_session_close(S->asr_sess); S->asr_sess = NULL; }
        S->asr_path[0] = 0; S->asr_lang[0] = 0;
        SpeechOptions so; memset(&so, 0, sizeof so);
        so.model = asr_p;
        so.language = lang;
        so.beam = 4;
        so.synthesis = 0;
        so.gpu = 0; /* CPU-only so active LLM VRAM is never disturbed */
        so.device = -1;
        so.threads = S->base.threads > 0 ? S->base.threads : 0;
        char serr[256] = "";
        S->asr_sess = speech_session_open(&so, serr, (int)sizeof serr);
        if (!S->asr_sess)
            return srv_json_err(status, 500, serr[0] ? serr : "Failed to open local speech-to-text model.");
        snprintf(S->asr_path, sizeof S->asr_path, "%s", asr_p);
        snprintf(S->asr_lang, sizeof S->asr_lang, "%s", lang);
    }
    int is_wav = !(content_type && strstr(content_type, "audio/pcm"));
    if (len >= 4 && !memcmp(data, "RIFF", 4)) is_wav = 1;
    SrvPrefillStop sc = { alive, client };
    char *json = NULL;
    char serr[256] = "";
    SpeechResult sr = speech_session_transcribe(S->asr_sess, data, len, partial, is_wav, &json, serr, (int)sizeof serr,
                                                alive ? srv_prefill_stop : NULL, &sc);
    if (sr == SPEECH_OK && json) {
        size_t jn = strlen(json);
        char *copy = (char *)malloc(jn + 1);
        if (copy) memcpy(copy, json, jn + 1);
        speech_transcript_free(json);
        *status = copy ? 200 : 500;
        return copy;
    }
    if (json) speech_transcript_free(json);
    if (sr == SPEECH_CANCELLED) { *status = 499; return NULL; }
    if (sr == SPEECH_INVALID_AUDIO)
        return srv_json_err(status, 400, serr[0] ? serr : "Invalid audio payload (expected 16 kHz mono WAV or PCM).");
    return srv_json_err(status, 500, serr[0] ? serr : "Speech transcription failed.");
}

static int srv_synthesize_speech(void *user, cJSON *body, int (*alive)(void *), void *client,
                                 unsigned char **out_wav, size_t *out_len, char *err, size_t err_cap, int *status) {
    Srv *S = (Srv *)user;
    if (out_wav) *out_wav = NULL;
    if (out_len) *out_len = 0;
    if (!S || !body || !cJSON_IsObject(body)) {
        *status = 400;
        if (err && err_cap) snprintf(err, err_cap, "Expected JSON object with 'input' or 'text'.");
        return -1;
    }
    const cJSON *ji = cJSON_GetObjectItemCaseSensitive(body, "input");
    if (!cJSON_IsString(ji)) ji = cJSON_GetObjectItemCaseSensitive(body, "text");
    const char *text = cJSON_IsString(ji) ? ji->valuestring : NULL;
    if (!text || !text[0] || !speech_synthesis_input_valid(text)) {
        *status = 400;
        if (err && err_cap) snprintf(err, err_cap, "Provide a non-empty valid 'input' or 'text' string for speech synthesis.");
        return -1;
    }
    char tts_p[1024] = "";
    srv_discover_speech(S, NULL, 0, tts_p, sizeof tts_p);
    if (!tts_p[0]) {
        *status = 503;
        if (err && err_cap) snprintf(err, err_cap, "No local text-to-speech model (.vklm) found. Place an OmniVoice .vklm in your models folder or set VKLLM_TTS_MODEL.");
        return -1;
    }
    if (!S->tts_sess || !srv_path_equal(S->tts_path, tts_p)) {
        if (S->tts_sess) { speech_session_close(S->tts_sess); S->tts_sess = NULL; }
        S->tts_path[0] = 0;
        SpeechOptions so; memset(&so, 0, sizeof so);
        so.model = tts_p;
        so.synthesis = 1;
        so.gpu = 0; /* CPU-only so active LLM VRAM is never disturbed */
        so.device = -1;
        so.threads = S->base.threads > 0 ? S->base.threads : 0;
        char serr[256] = "";
        S->tts_sess = speech_session_open(&so, serr, (int)sizeof serr);
        if (!S->tts_sess) {
            *status = 500;
            if (err && err_cap) snprintf(err, err_cap, "%s", serr[0] ? serr : "Failed to open local text-to-speech model.");
            return -1;
        }
        snprintf(S->tts_path, sizeof S->tts_path, "%s", tts_p);
    }
    SrvPrefillStop sc = { alive, client };
    char serr[256] = "";
    SpeechResult sr = speech_session_synthesize(S->tts_sess, text, out_wav, out_len, serr, (int)sizeof serr,
                                                alive ? srv_prefill_stop : NULL, &sc);
    if (sr == SPEECH_OK && out_wav && *out_wav && out_len && *out_len) {
        *status = 200;
        return 0;
    }
    if (out_wav && *out_wav) { free(*out_wav); *out_wav = NULL; }
    if (out_len) *out_len = 0;
    if (sr == SPEECH_CANCELLED) { *status = 499; return -1; }
    *status = (sr == SPEECH_INVALID_TEXT) ? 400 : 500;
    if (err && err_cap) snprintf(err, err_cap, "%s", serr[0] ? serr : "Speech synthesis failed.");
    return -1;
}

static int srv_dflash_check_file(const Model *m, const char *path, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!m || model_jev_available(m)) {
        if (err && err_cap) snprintf(err, err_cap, "Active target uses a specialized runtime that does not support DFlash sidecars");
        return -1;
    }
    if (!path || !*path) {
        if (err && err_cap) snprintf(err, err_cap, "DFlash sidecar path is empty");
        return -1;
    }
    FILE *f = fopen_utf8(path, "rb");
    if (!f) {
        if (err && err_cap) snprintf(err, err_cap, "DFlash sidecar file was not found");
        return -1;
    }
    VkllmHeader h;
    size_t n = fread(&h, 1, sizeof h, f);
    fclose(f);
    if (n < sizeof h || memcmp(h.magic, "DFLASH1\0", 8) != 0 || h.version < 1 || h.version > VKLLM_VERSION) {
        if (err && err_cap) snprintf(err, err_cap, "Not a supported DFlash sidecar file");
        return -1;
    }
    uint64_t extent = convert_file_size(path);
    int thid = model_cfg(m, C_HIDDEN), tvoc = model_vocab(m), tlay = model_cfg(m, C_LAYERS);
    const int32_t *c = h.cfg;
    if (c[0] != thid || c[23] != tvoc) {
        if (err && err_cap)
            snprintf(err, err_cap, "Built for hidden=%d, vocab=%d (active target has hidden=%d, vocab=%d)",
                     (int)c[0], (int)c[23], thid, tvoc);
        return -1;
    }
    if (c[8] >= 1 && c[8] <= 8) {
        for (int i = 0; i < c[8]; ++i) {
            if (c[9 + i] < 0 || c[9 + i] >= tlay) {
                if (err && err_cap)
                    snprintf(err, err_cap, "Captures layer %d, but active target has %d layers",
                             (int)c[9 + i], tlay);
                return -1;
            }
            for (int j = 0; j < i; ++j)
                if (c[9 + i] == c[9 + j]) {
                    if (err && err_cap) snprintf(err, err_cap, "Incompatible DFlash capture slots");
                    return -1;
                }
        }
    }
    if (extent < sizeof h || h.dir_offset < sizeof h || h.dir_offset > extent ||
        !h.n_tensors || h.n_tensors > INT_MAX ||
        h.n_tensors > (extent - h.dir_offset) / sizeof(VkllmTensor) ||
        c[7] < 0 || c[7] >= c[23] || c[1] < 1 || c[1] > 16 || c[2] < 1 || c[3] < 1 || c[2] % c[3] ||
        c[4] < 1 || c[4] % 2 || c[4] > 512 || c[5] < 1 || c[5] > INT_MAX / 2 ||
        c[6] < 2 || c[6] > SPEC_MAX + 1 || c[8] < 1 || c[8] > 8 ||
        (c[22] != 0 && c[22] != 1) ||
        (c[22] && (c[17] < 1 || c[18] < 1 || c[18] > 64 || c[19] < 1 || !c[20] || c[0] % c[20]))) {
        if (err && err_cap) snprintf(err, err_cap, "Incompatible DFlash header or capture layout");
        return -1;
    }
    return 0;
}

static void srv_add_draft_sidecar_obj(cJSON *arr, const Srv *S, const char *full_path,
                                      const char *kind, uint64_t size_bytes) {
    if (!arr || !full_path || !*full_path) return;
    char stem[256], parent[1024], drv[16];
    if (kind && strcmp(kind, "solospec") == 0 && !srv_is_solospec_file(full_path)) {
        const char *sl = strrchr(full_path, '\\');
        const char *fl = strrchr(full_path, '/');
        const char *sep = (!sl || (fl && fl > sl)) ? fl : sl;
        const char *leaf = sep ? sep + 1 : full_path;
        snprintf(stem, sizeof stem, "%s", (leaf && *leaf) ? leaf : full_path);
    } else {
        srv_stem(full_path, stem, sizeof stem);
    }
    srv_path_parent(full_path, parent, sizeof parent);
    srv_path_drive(full_path, drv, sizeof drv);
    int active = S && (srv_path_equal(full_path, S->base.draft_model) ||
                       srv_path_equal(full_path, S->base.solospec));
    int compat = 0;
    char creason[160] = "";
    if (kind && strcmp(kind, "solospec") == 0) {
        if (!srv_is_solospec_file(full_path)) {
            compat = S && srv_is_pinned_lightning(S);
            if (!compat) snprintf(creason, sizeof creason, "Requires pinned Nemotron 3.5 Lightning");
        } else {
            compat = S && S->m && !model_jev_available(S->m) && !S->ink &&
                     model_gpu_layers(S->m) == 0 && !model_gpu_head(S->m);
            if (!compat) snprintf(creason, sizeof creason, "Classic .solospec LoRA requires CPU-resident classic target (--gpu 0)");
        }
    } else {
        compat = S && srv_dflash_check_file(S->m, full_path, creason, sizeof creason) == 0;
    }
    double gb = floor(((double)size_bytes / 1e9) * 100.0 + 0.5) / 100.0;
    cJSON *o = cJSON_CreateObject();
    if (!o) return;
    cJSON_AddStringToObject(o, "id", stem);
    cJSON_AddStringToObject(o, "name", stem);
    cJSON_AddStringToObject(o, "path", full_path);
    cJSON_AddStringToObject(o, "dir", parent);
    cJSON_AddStringToObject(o, "drive", drv);
    cJSON_AddStringToObject(o, "kind", kind ? kind : "dflash");
    cJSON_AddStringToObject(o, "family", srv_infer_family(stem));
    cJSON_AddNumberToObject(o, "size_gb", gb);
    cJSON_AddBoolToObject(o, "active", active);
    cJSON_AddBoolToObject(o, "compatible", compat != 0);
    if (!compat && creason[0]) cJSON_AddStringToObject(o, "compat_reason", creason);
    cJSON_AddItemToArray(arr, o);
}

static uint64_t srv_dir_files_size(const char *dir) {
    uint64_t total = 0;
#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, -1, wdir, 1100)) return 0;
    if (swprintf(pat, 1120, L"%ls\\*", wdir) < 0) return 0;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        total += ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char full[1024];
        if (snprintf(full, sizeof full, "%s/%s", dir, e->d_name) < (int)sizeof full)
            total += convert_file_size(full);
    }
    closedir(d);
#endif
    return total;
}

static void srv_scan_drafts_shallow(cJSON *arr, const Srv *S, const char *dir, int depth,
                                    char (*seen)[1024], int *nseen, int max_seen) {
    if (!arr || !dir || !*dir || depth < 0) return;
    if (srv_contains_ci(dir, ".vkllm_st_")) return;
#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, -1, wdir, 1100)) return;
    if (swprintf(pat, 1120, L"%ls\\*", wdir) < 0) return;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        char nm[512];
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, (int)sizeof nm, NULL, NULL)) continue;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s\\%s", dir, nm) >= (int)sizeof child) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            if (name_is_solospec_dir(nm)) {
                int dup = 0;
                for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
                if (!dup && *nseen < max_seen) {
                    snprintf(seen[(*nseen)++], 1024, "%s", child);
                    srv_add_draft_sidecar_obj(arr, S, child, "solospec", srv_dir_files_size(child));
                }
            } else if (depth > 0) {
                srv_scan_drafts_shallow(arr, S, child, depth - 1, seen, nseen, max_seen);
            }
            continue;
        }
        int is_df = srv_is_dflash_file(nm);
        int is_ss = srv_is_solospec_file(nm);
        if (!is_df && !is_ss) continue;
        int dup = 0;
        for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
        if (!dup && *nseen < max_seen) {
            uint64_t fsz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
            const char *kind = is_ss ? "solospec" : (srv_ends_with_ci(nm, ".dflash2") ? "dflash2" : "dflash");
            snprintf(seen[(*nseen)++], 1024, "%s", child);
            srv_add_draft_sidecar_obj(arr, S, child, kind, fsz);
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *nm = e->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s/%s", dir, nm) >= (int)sizeof child) continue;
        struct stat st;
        if (lstat(child, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (name_is_solospec_dir(nm)) {
                int dup = 0;
                for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
                if (!dup && *nseen < max_seen) {
                    snprintf(seen[(*nseen)++], 1024, "%s", child);
                    srv_add_draft_sidecar_obj(arr, S, child, "solospec", srv_dir_files_size(child));
                }
            } else if (depth > 0) {
                srv_scan_drafts_shallow(arr, S, child, depth - 1, seen, nseen, max_seen);
            }
            continue;
        }
        int is_df = srv_is_dflash_file(nm);
        int is_ss = srv_is_solospec_file(nm);
        if (!is_df && !is_ss) continue;
        int dup = 0;
        for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
        if (!dup && *nseen < max_seen) {
            const char *kind = is_ss ? "solospec" : (srv_ends_with_ci(nm, ".dflash2") ? "dflash2" : "dflash");
            snprintf(seen[(*nseen)++], 1024, "%s", child);
            srv_add_draft_sidecar_obj(arr, S, child, kind, (uint64_t)st.st_size);
        }
    }
    closedir(d);
#endif
}

static char *srv_slurp_utf8(const char *path, size_t max_bytes, size_t *out_len);

static void srv_add_eval_report_obj(cJSON *arr, const char *path) {
    size_t len = 0;
    char *txt = srv_slurp_utf8(path, 512u * 1024u, &len);
    if (!txt) return;
    cJSON *j = cJSON_ParseWithLength(txt, len);
    free(txt);
    if (!j || !cJSON_IsObject(j)) { cJSON_Delete(j); return; }
    const cJSON *sc = cJSON_GetObjectItemCaseSensitive(j, "schema");
    if (!cJSON_IsString(sc) || strcmp(sc->valuestring, "vkllm.eval/v1") != 0) { cJSON_Delete(j); return; }
    cJSON *o = cJSON_CreateObject();
    if (o) {
        char stem[256]; srv_stem(path, stem, sizeof stem);
        cJSON_AddStringToObject(o, "name", stem);
        cJSON_AddStringToObject(o, "path", path);
        const char *str_keys[] = { "model" };
        for (size_t i = 0; i < 1; i++) {
            const cJSON *v = cJSON_GetObjectItemCaseSensitive(j, str_keys[i]);
            if (cJSON_IsString(v)) cJSON_AddStringToObject(o, str_keys[i], v->valuestring);
        }
        static const char *const num_keys[] = {
            "ppl", "ppl_tokens", "prefill_tok_per_s", "coding_passed", "coding_total",
            "json_passed", "json_total", "avg_think_tokens", "think_closed_pct",
            "refusal_count", "refusal_total", "refusal_rate_pct", "decode_tok_per_s", "elapsed_s"
        };
        for (size_t i = 0; i < sizeof(num_keys) / sizeof(num_keys[0]); i++) {
            const cJSON *v = cJSON_GetObjectItemCaseSensitive(j, num_keys[i]);
            if (cJSON_IsNumber(v)) cJSON_AddNumberToObject(o, num_keys[i], v->valuedouble);
        }
        cJSON_AddItemToArray(arr, o);
    }
    cJSON_Delete(j);
}

static void srv_scan_lab_assets_shallow(cJSON *adapters, cJSON *vectors, cJSON *evals,
                                        const char *dir, int depth,
                                        char (*seen)[1024], int *nseen, int max_seen) {
    if (!dir || !*dir || depth < 0 || *nseen >= max_seen) return;
#ifdef _WIN32
    wchar_t wpat[1120];
    char pat[1120];
    if (snprintf(pat, sizeof pat, "%s\\*", dir) >= (int)sizeof pat) return;
    if (!MultiByteToWideChar(CP_UTF8, 0, pat, -1, wpat, 1120)) return;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(wpat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        char nm[260] = "";
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, (int)sizeof nm, NULL, NULL)) continue;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s\\%s", dir, nm) >= (int)sizeof child) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            char acfg[1100];
            snprintf(acfg, sizeof acfg, "%s\\adapter_config.json", child);
            if (adapters && file_exists(acfg)) {
                int dup = 0;
                for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
                if (!dup && *nseen < max_seen) {
                    snprintf(seen[(*nseen)++], 1024, "%s", child);
                    cJSON *o = cJSON_CreateObject();
                    if (o) {
                        cJSON_AddStringToObject(o, "name", nm);
                        cJSON_AddStringToObject(o, "path", child);
                        cJSON_AddStringToObject(o, "kind", "peft");
                        cJSON_AddNumberToObject(o, "size_mb", floor(((double)srv_dir_files_size(child) / 1e6) * 10.0 + 0.5) / 10.0);
                        cJSON_AddItemToArray(adapters, o);
                    }
                }
            } else if (depth > 0) {
                srv_scan_lab_assets_shallow(adapters, vectors, evals, child, depth - 1, seen, nseen, max_seen);
            }
            continue;
        }
        uint64_t fsz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
        int is_eval = evals && srv_ends_with_ci(nm, ".eval.json");
        int is_vec = vectors && (srv_ends_with_ci(nm, ".cvec") || srv_ends_with_ci(nm, ".cvec.gguf") ||
                                 (srv_ends_with_ci(nm, ".gguf") && (srv_contains_ci(nm, "cvec") || srv_contains_ci(nm, "vector") || srv_contains_ci(nm, "steer")) && fsz < 256ULL * 1024ULL * 1024ULL));
        int is_lora = adapters && ((srv_ends_with_ci(nm, ".safetensors") && (srv_contains_ci(nm, "adapter") || srv_contains_ci(nm, "lora"))) ||
                                   (srv_ends_with_ci(nm, ".gguf") && srv_contains_ci(nm, "lora") && fsz < 2048ULL * 1024ULL * 1024ULL));
        if (!is_eval && !is_vec && !is_lora) continue;
        int dup = 0;
        for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
        if (dup || *nseen >= max_seen) continue;
        snprintf(seen[(*nseen)++], 1024, "%s", child);
        if (is_eval) {
            srv_add_eval_report_obj(evals, child);
        } else if (is_vec) {
            cJSON *o = cJSON_CreateObject();
            if (o) {
                cJSON_AddStringToObject(o, "name", nm);
                cJSON_AddStringToObject(o, "path", child);
                cJSON_AddNumberToObject(o, "size_mb", floor(((double)fsz / 1e6) * 100.0 + 0.5) / 100.0);
                cJSON_AddItemToArray(vectors, o);
            }
        } else if (is_lora) {
            cJSON *o = cJSON_CreateObject();
            if (o) {
                cJSON_AddStringToObject(o, "name", nm);
                cJSON_AddStringToObject(o, "path", child);
                cJSON_AddStringToObject(o, "kind", srv_ends_with_ci(nm, ".gguf") ? "gguf" : "safetensors");
                cJSON_AddNumberToObject(o, "size_mb", floor(((double)fsz / 1e6) * 10.0 + 0.5) / 10.0);
                cJSON_AddItemToArray(adapters, o);
            }
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *nm = e->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || nm[0] == '.') continue;
        char child[1024];
        if (snprintf(child, sizeof child, "%s/%s", dir, nm) >= (int)sizeof child) continue;
        struct stat st;
        if (lstat(child, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            char acfg[1100];
            snprintf(acfg, sizeof acfg, "%s/adapter_config.json", child);
            if (adapters && file_exists(acfg)) {
                int dup = 0;
                for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
                if (!dup && *nseen < max_seen) {
                    snprintf(seen[(*nseen)++], 1024, "%s", child);
                    cJSON *o = cJSON_CreateObject();
                    if (o) {
                        cJSON_AddStringToObject(o, "name", nm);
                        cJSON_AddStringToObject(o, "path", child);
                        cJSON_AddStringToObject(o, "kind", "peft");
                        cJSON_AddNumberToObject(o, "size_mb", floor(((double)srv_dir_files_size(child) / 1e6) * 10.0 + 0.5) / 10.0);
                        cJSON_AddItemToArray(adapters, o);
                    }
                }
            } else if (depth > 0) {
                srv_scan_lab_assets_shallow(adapters, vectors, evals, child, depth - 1, seen, nseen, max_seen);
            }
            continue;
        }
        uint64_t fsz = (uint64_t)st.st_size;
        int is_eval = evals && srv_ends_with_ci(nm, ".eval.json");
        int is_vec = vectors && (srv_ends_with_ci(nm, ".cvec") || srv_ends_with_ci(nm, ".cvec.gguf") ||
                                 (srv_ends_with_ci(nm, ".gguf") && (srv_contains_ci(nm, "cvec") || srv_contains_ci(nm, "vector") || srv_contains_ci(nm, "steer")) && fsz < 256ULL * 1024ULL * 1024ULL));
        int is_lora = adapters && ((srv_ends_with_ci(nm, ".safetensors") && (srv_contains_ci(nm, "adapter") || srv_contains_ci(nm, "lora"))) ||
                                   (srv_ends_with_ci(nm, ".gguf") && srv_contains_ci(nm, "lora") && fsz < 2048ULL * 1024ULL * 1024ULL));
        if (!is_eval && !is_vec && !is_lora) continue;
        int dup = 0;
        for (int i = 0; i < *nseen; ++i) if (srv_path_equal(seen[i], child)) { dup = 1; break; }
        if (dup || *nseen >= max_seen) continue;
        snprintf(seen[(*nseen)++], 1024, "%s", child);
        if (is_eval) {
            srv_add_eval_report_obj(evals, child);
        } else if (is_vec) {
            cJSON *o = cJSON_CreateObject();
            if (o) {
                cJSON_AddStringToObject(o, "name", nm);
                cJSON_AddStringToObject(o, "path", child);
                cJSON_AddNumberToObject(o, "size_mb", floor(((double)fsz / 1e6) * 100.0 + 0.5) / 100.0);
                cJSON_AddItemToArray(vectors, o);
            }
        } else if (is_lora) {
            cJSON *o = cJSON_CreateObject();
            if (o) {
                cJSON_AddStringToObject(o, "name", nm);
                cJSON_AddStringToObject(o, "path", child);
                cJSON_AddStringToObject(o, "kind", srv_ends_with_ci(nm, ".gguf") ? "gguf" : "safetensors");
                cJSON_AddNumberToObject(o, "size_mb", floor(((double)fsz / 1e6) * 10.0 + 0.5) / 10.0);
                cJSON_AddItemToArray(adapters, o);
            }
        }
    }
    closedir(d);
#endif
}

static char *srv_list_library(void *user, int *status) {
    Srv *S = (Srv *)user;
    char root[1024], def_dest[1024];
    double dest_free = -1.0;
    srv_resolve_root(S, root, sizeof root);
    srv_default_dest_dir(S, def_dest, sizeof def_dest, &dest_free);

    char (*seen)[1024] = (char (*)[1024])calloc(1024, 1024);
    char (*cseen)[1024] = (char (*)[1024])calloc(256, 1024);
    char (*dseen)[1024] = (char (*)[1024])calloc(256, 1024);
    char (*lseen)[1024] = (char (*)[1024])calloc(256, 1024);
    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    int is_custom[64] = {0};
    int nseen = 0, ncseen = 0, ndseen = 0, nlseen = 0;
    int nroots = roots ? srv_collect_roots(S, roots, is_custom, 64) : 0;

    char asr_p[1024] = "", tts_p[1024] = "";
    srv_discover_speech(S, asr_p, sizeof asr_p, tts_p, sizeof tts_p);

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    if (!res) { server_json_leave(); free(seen); free(cseen); free(dseen); free(lseen); free(roots); *status = 500; return NULL; }
    cJSON_AddStringToObject(res, "active_model", S->model_id);
    cJSON_AddStringToObject(res, "active_path", S->base.model);
    cJSON_AddStringToObject(res, "models_dir", root);
    cJSON_AddStringToObject(res, "default_dest_dir", def_dest);
    if (dest_free >= 0.0)
        cJSON_AddNumberToObject(res, "dest_free_gb", floor(dest_free * 10.0 + 0.5) / 10.0);
    srv_add_capabilities_flags(res, S->vis != NULL, asr_p[0] != 0, tts_p[0] != 0);

    cJSON *hw = cJSON_AddObjectToObject(res, "hardware");
    if (hw) {
        int thr = S->base.threads > 0 ? S->base.threads : cpu_count();
        int ctx_max = S->text_rt ? S->base.context : (S->m ? model_ctx(S->m) : S->base.context);
        uint64_t rtot = sys_ram_total(), rav = sys_ram_avail();
        cJSON_AddNumberToObject(hw, "threads", thr);
        cJSON_AddNumberToObject(hw, "ram_total_gb", floor(((double)rtot / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON_AddNumberToObject(hw, "ram_avail_gb", floor(((double)rav / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON_AddNumberToObject(hw, "context", ctx_max);
        cJSON_AddNumberToObject(hw, "max_slots", S->max_slots > 0 ? S->max_slots : 1);
        cJSON_AddBoolToObject(hw, "jev", S->m ? model_jev_available(S->m) : 0);
    }

    cJSON *arr = cJSON_AddArrayToObject(res, "models");
    cJSON *conv_arr = cJSON_AddArrayToObject(res, "convertible");
    cJSON *drafts_arr = cJSON_AddArrayToObject(res, "drafts");
    cJSON *adapters_arr = cJSON_AddArrayToObject(res, "adapters");
    cJSON *vectors_arr = cJSON_AddArrayToObject(res, "vectors");
    cJSON *evals_arr = cJSON_AddArrayToObject(res, "eval_reports");
    cJSON *roots_arr = cJSON_AddArrayToObject(res, "roots");

    for (int ri = 0; ri < nroots; ++ri) {
        if (arr && seen)
            srv_list_add_root(arr, S, roots[ri], ri > 0, seen, &nseen, 1024);
        if (conv_arr && cseen)
            srv_scan_convertible_shallow(conv_arr, roots[ri], 2, cseen, &ncseen, 256);
        if (drafts_arr && dseen)
            srv_scan_drafts_shallow(drafts_arr, S, roots[ri], 2, dseen, &ndseen, 256);
        if (lseen)
            srv_scan_lab_assets_shallow(adapters_arr, vectors_arr, evals_arr, roots[ri], 2, lseen, &nlseen, 256);
        if (roots_arr) {
            cJSON *ro = cJSON_CreateObject();
            if (ro) {
                double fg = srv_disk_free_gb(roots[ri]);
                cJSON_AddStringToObject(ro, "path", roots[ri]);
                if (fg >= 0.0) cJSON_AddNumberToObject(ro, "free_gb", floor(fg * 10.0 + 0.5) / 10.0);
                cJSON_AddBoolToObject(ro, "custom", is_custom[ri]);
                cJSON_AddItemToArray(roots_arr, ro);
            }
        }
    }
    if (lseen && def_dest[0]) {
        char lab_dir[1100];
        snprintf(lab_dir, sizeof lab_dir, "%s/lab", def_dest);
        if (convert_dir_exists(lab_dir))
            srv_scan_lab_assets_shallow(adapters_arr, vectors_arr, evals_arr, lab_dir, 1, lseen, &nlseen, 256);
    }
    char *out = cJSON_PrintUnformatted(res);
    cJSON_Delete(res);
    server_json_leave();
    free(seen);
    free(cseen);
    free(dseen);
    free(lseen);
    free(roots);
    *status = out ? 200 : 500;
    return out;
}

static int path_is_pinned_lightning(const char *path) {
    if (!path || !*path) return 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    unsigned char h[128];
    size_t got = fread(h, 1, sizeof h, f);
    fclose(f);
    if (got < sizeof h) return 0;
    if (memcmp(h, "VKLLM001", 8) && memcmp(h, "VKTXT001", 8)) return 0;
    return memcmp(h + 64, "bee7596271d1495f6992ae224aefde4410e816b8", 40) == 0;
}

static int path_is_cascade3(const char *path) {
    if (!path || !*path) return 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return 0;
    unsigned char h[128];
    size_t got = fread(h, 1, sizeof h, f);
    fclose(f);
    if (got < sizeof h) return 0;
    if (memcmp(h, "VKLLM001", 8) && memcmp(h, "VKTXT001", 8)) return 0;
    return memcmp(h + 64, "382ac0c782af4bf77e1648df08cbfd219b99dcf1", 40) == 0;
}

static TextRuntime *srv_open_text_model(const char *path, const Settings *s, int family, char *err, size_t err_cap) {
    int cores = cpu_count();
    if (cores < 1) cores = 1;
    if (cores > 256) cores = 256;
    int thr = s->threads > 0 ? (s->threads > 256 ? 256 : s->threads) : cores;
    int ctx = s->context > 0 ? s->context : (family == TP_LIGHTNING ? 16384 : 8192);
    if (family == TP_DIFFUSION_GEMMA && ctx > 8192) ctx = 8192;
    if (family == TP_DIFFUSION_GEMMA && ctx <= 512) ctx = 2048;
    TextRuntimeOptions opts = {
        .threads = thr,
        .context = ctx,
        .quiet = s->quiet,
        .expected_family = family,
        .solospec = (family == TP_LIGHTNING && s->solospec[0] && path_is_pinned_lightning(path)) ? s->solospec : NULL
    };
    static AutoGpuCollection gpu_col;
    if (family == TP_LIGHTNING && (s->gpu_layers != 0 || s->gpu_head == 1)) {
        memset(&gpu_col, 0, sizeof gpu_col);
        AutoGpuPins gate = {{1, 1}, {s->gpu_device, s->gpu_device >= 0}, {0, 1}, {0, 1}};
        int rc = auto_gpu_collect(&gate, 0, now_sec() + 10, NULL, &gpu_col);
        int idx = gpu_col.result.selected;
        if (!rc && !gpu_col.decision.conflict && (gpu_col.decision.allowed & AUTO_GPU_DECODE) &&
            gpu_col.evidence.transport == AUTO_GPU_REPLY && gpu_col.payload == AUTO_PAYLOAD_VALID &&
            gpu_col.result.kind == GPU_RESULT_Q4_OK && idx >= 0 && idx < gpu_col.result.devices.count) {
            opts.head_device = &gpu_col.result.devices.dev[idx];
            if (s->gpu_layers != 0) {
                opts.full_gpu = 1;
                opts.gpu_cache_mib = s->gpu_expert_cache > 0 ? s->gpu_expert_cache : 0;
            }
        }
    }
    return text_runtime_open(path, &opts, err, err_cap);
}

static int apply_settings_lora(Model *m, const char *lora_list, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!m) return 0;
    if (!lora_list || !*lora_list || !strcmp(lora_list, "none")) {
        model_lora_clear(m);
        return 0;
    }
    char copy[2048];
    snprintf(copy, sizeof copy, "%s", lora_list);
    const char *specs[VKLLM_LORA_MAX_ADAPTERS];
    int n = 0;
    char *p = copy;
    while (*p && n < VKLLM_LORA_MAX_ADAPTERS) {
        while (*p == ';' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *start = p;
        while (*p && *p != ';') p++;
        char *end = p;
        if (*p == ';') *p++ = 0;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) *--end = 0;
        if (*start) specs[n++] = start;
    }
    if (n == 0) { model_lora_clear(m); return 0; }
    return model_lora_set(m, n, specs, err, err_cap);
}

static Model *srv_load_one_model(const char *path, const ModelOptions *mo) {
    PackageIdentity id = package_identify(path);
    if (id.status == PKG_RECOGNIZED && id.kind == PKG_GGUF) {
        ModelMeta *meta = NULL;
        char why[256] = "";
        const ModelGgufInfo *ggi = NULL;
        if (model_meta_open_local(path, &meta, why, sizeof why) != MODEL_META_OK || !(ggi = model_meta_gguf_info(meta))) {
            model_meta_free(meta);
            return NULL;
        }
        ModelOptions gmo = *mo;
        if (ggi->context > 0 && (uint32_t)gmo.ctx_len > ggi->context) {
            gmo.ctx_len = (int)ggi->context;
            if (gmo.kv_initial > gmo.ctx_len) gmo.kv_initial = gmo.ctx_len;
        }
        return model_load_gguf(meta, &gmo);
    }
    return model_load(path, mo);
}

static int srv_activate_path(Srv *S, const char *target_path, char *err, size_t err_cap) {
    PackageIdentity id = package_identify(target_path);
    if (id.status == PKG_RECOGNIZED && id.kind == PKG_TEXT) {
        char terr[256] = "";
        TextRuntime *nrt = srv_open_text_model(target_path, &S->base, id.text_family, terr, sizeof terr);
        if (!nrt) {
            if (err && err_cap) snprintf(err, err_cap, "Failed to load '%s': %s", target_path, terr[0] ? terr : "unsupported text package");
            return -1;
        }
        S->text_rt = nrt;
        S->m = NULL;
        S->vis = NULL;
        S->family = 0;
        S->ink = 0;
        S->tools_ok = 0;
        snprintf(S->effort_default, sizeof S->effort_default, "%s", "off");
        srv_stem(target_path, S->model_id, sizeof S->model_id);
        if (!S->base.quiet) {
            TextRuntimeInfo tinfo = {0};
            const char *disp = (text_runtime_info(nrt, &tinfo) == 0 && tinfo.family_name)
                ? tinfo.family_name
                : (id.text_family == TP_LIGHTNING ? "Nemotron Lightning" : "DiffusionGemma");
            fprintf(stderr, "loaded %s (%s)\n", S->model_id, disp);
        }
        return 0;
    }

    ModelOptions mo = loader_options(&S->base, 1, 0, 0, 0);
    if (S->base.draft_model[0] && draft_file_is_model(S->base.draft_model)) {
        mo.draft_model = NULL;
        mo.mtp = 0;
    }
    Model *nm = srv_load_one_model(target_path, &mo);
    Vision *nvis = NULL;
    int family = 0, tools_ok = 0, thinking_on = 0;
    char gerr[256] = "";
    if (!nm) {
        if (err && err_cap) snprintf(err, err_cap, "Failed to load model '%s'.", target_path);
        return -1;
    }
    if (!model_jev_available(nm)) {
        nvis = S->base.vision ? vision_load(nm, S->base.image_max_pixels) : NULL;
        if (init_chat_model_globals(nm, &S->base, &nvis, &family, &tools_ok, &thinking_on,
                                    S->effort_default, sizeof S->effort_default, gerr, sizeof gerr) != 0) {
            if (err && err_cap) snprintf(err, err_cap, "Model cannot be served: %s", gerr[0] ? gerr : "unsupported chat template");
            vision_free(nvis);
            model_free(nm);
            return -1;
        }
        if (family == FAMILY_LLAMA && (g_chat_flags & CHAT_STYLE_MASK) == 2) {
            if (err && err_cap) snprintf(err, err_cap, "Base model has no chat template and cannot be served.");
            vision_free(nvis);
            model_free(nm);
            return -1;
        }
    } else {
        family = model_cfg(nm, C_FAMILY);
    }
    float *nlogits = (float *)malloc(sizeof(float) * (size_t)model_vocab(nm));
    if (!nlogits) {
        if (err && err_cap) snprintf(err, err_cap, "Out of memory allocating logits buffer.");
        vision_free(nvis);
        model_free(nm);
        return -1;
    }
    S->m = nm;
    S->vis = nvis;
    S->text_rt = NULL;
    S->logits = nlogits;
    S->family = family;
    S->ink = g_ink;
    S->tools_ok = tools_ok;
    srv_stem(target_path, S->model_id, sizeof S->model_id);
    if (!model_jev_available(nm) && S->base.draft_model[0] && draft_file_is_model(S->base.draft_model) &&
        !srv_path_equal(S->base.draft_model, target_path)) {
        char derr[256] = "";
        if (dlm_open_unmanaged(S->base.draft_model, &S->base, &mo, nm, 0, derr, sizeof derr) != 0) {
            if (!S->base.quiet && derr[0]) fprintf(stderr, "note: %s\n", derr);
            S->base.draft_model[0] = 0;
        }
    }
    if (!S->base.quiet) {
        model_print_info(S->m);
        if (S->vis) fprintf(stderr, "vision: enabled for %s\n", S->model_id);
    }
    if (S->base.lora[0]) {
        char lerr[256] = "";
        if (apply_settings_lora(S->m, S->base.lora, lerr, sizeof lerr) != 0) {
            if (!S->base.quiet) fprintf(stderr, "warning: lora: %s\n", lerr[0] ? lerr : "attach failed");
            S->base.lora[0] = 0;
        }
    }
    return 0;
}

static void srv_resolve_model_locator(const Srv *S, const char *req, char *resolved, size_t cap) {
    if (!resolved || !cap) return;
    resolved[0] = 0;
    if (!S || !req || !req[0]) return;
    char root[1024];
    srv_resolve_root(S, root, sizeof root);
    if (file_exists(req)) {
        snprintf(resolved, cap, "%s", req);
        return;
    }
    const char *cand = req;
    char lbuf[1024] = "";
    if (library_file(root, &cand, lbuf, sizeof lbuf) == 0 && file_exists(cand)) {
        snprintf(resolved, cap, "%s", cand);
        return;
    }
    /* Also allow matching by model id (stem) or display path from all configured library roots. */
    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    if (!roots) return;
    int nroots = srv_collect_roots(S, roots, NULL, 64);
    for (int ri = 0; ri < nroots && !resolved[0]; ++ri) {
        const char *cand2 = req;
        char lbuf2[1024] = "";
        if (ri > 0 && library_file(roots[ri], &cand2, lbuf2, sizeof lbuf2) == 0 && file_exists(cand2)) {
            snprintf(resolved, cap, "%s", cand2);
            break;
        }
        SetupModelEntry *items = NULL;
        int count = 0;
        if (setup_list_models(roots[ri], &items, &count) == 0 && items) {
            for (int i = 0; i < count; ++i) {
                char stem[256];
                srv_stem(items[i].path, stem, sizeof stem);
                if (srv_path_equal(items[i].display, req) || srv_path_equal(items[i].path, req) || !strcmp(stem, req)) {
                    snprintf(resolved, cap, "%s", items[i].path);
                    break;
                }
            }
            free(items);
        }
    }
    free(roots);
}

static int srv_reload_model(Srv *S, const char *new_path, char *err, size_t err_cap) {
    char prev_path[1024];
    snprintf(prev_path, sizeof prev_path, "%s", S->base.model);
    int different = !srv_path_equal(new_path, prev_path);

    /* Tear down current model state cleanly before loading the next model. */
    srv_drop_root(S);
    srv_radix_clear(S);
    if (S->slots) for (int k = 0; k < S->max_slots; ++k) srv_drop_slot(&S->slots[k]);
    free(S->live); S->live = NULL; S->nlive = 0; S->caplive = 0; S->nlive_img = 0;
    srv_clear_img_cache(S);
    for (int k = 0; k < SRV_SPANS; ++k) {
        free(S->spans[k].key); S->spans[k].key = NULL;
        free(S->spans[k].tok); S->spans[k].tok = NULL;
        S->spans[k].n = 0; S->spans[k].prefix = 0; S->spans[k].route = 0; S->spans[k].bytes = 0;
    }
    S->span_next = 0;
    S->cur_slot = -1;
    srv_cb_reset(S);
    free(S->logits); S->logits = NULL;
    dlm_close_global();
    if (S->vis) { vision_free(S->vis); S->vis = NULL; }
    if (S->m) { model_free(S->m); S->m = NULL; }
    if (S->text_rt) { text_runtime_close(S->text_rt); S->text_rt = NULL; }

    if (different) {
        S->base.draft_model[0] = 0;
        S->base.solospec[0] = 0;
    }
    snprintf(S->base.model, sizeof S->base.model, "%s", new_path);

    if (srv_activate_path(S, new_path, err, err_cap) == 0) {
        S->ema_prefill_tps = 0.0;
        S->ema_restore_mbps = 0.0;
        return 0;
    }

    if (different && prev_path[0] && file_exists(prev_path)) {
        snprintf(S->base.model, sizeof S->base.model, "%s", prev_path);
        (void)srv_activate_path(S, prev_path, NULL, 0);
    }
    return -1;
}

static char *srv_switch_model(void *user, cJSON *body, int *status,
                              char *out_model_id, size_t out_cap, int *out_jev) {
    Srv *S = (Srv *)user;
    if (!body || !cJSON_IsObject(body))
        return srv_json_err(status, 400, "Expected JSON object with a 'model' field.");
    cJSON *jm = cJSON_GetObjectItemCaseSensitive(body, "model");
    if (!jm || !cJSON_IsString(jm) || !jm->valuestring || !jm->valuestring[0])
        return srv_json_err(status, 400, "Please provide a non-empty 'model' name or path.");
    cJSON *jsave = cJSON_GetObjectItemCaseSensitive(body, "save");
    int want_save = jsave && cJSON_IsTrue(jsave);

    char resolved[1024] = "";
    srv_resolve_model_locator(S, jm->valuestring, resolved, sizeof resolved);

    if (!resolved[0] || !file_exists(resolved))
        return srv_json_err(status, 404, "Model file not found in the configured model library.");
    if (!srv_pkg_is_servable(resolved))
        return srv_json_err(status, 400, "Selected file is not a supported text or decision model.");

    char err[256] = "";
    if (srv_reload_model(S, resolved, err, sizeof err) != 0)
        return srv_json_err(status, 500, err[0] ? err : "Failed to switch model.");

    int is_jev = S->m ? model_jev_available(S->m) : 0;
    if (out_model_id && out_cap) snprintf(out_model_id, out_cap, "%s", S->model_id);
    if (out_jev) *out_jev = is_jev;

    int saved = 0;
    if (want_save && S->ini_path[0]) {
        int mk = find_opt("model");
        if (mk >= 0 && srv_save_ini_keys(S->ini_path, &S->base, &mk, 1) == 0) saved = 1;
    }

    char asr_p[1024] = "", tts_p[1024] = "";
    srv_discover_speech(S, asr_p, sizeof asr_p, tts_p, sizeof tts_p);

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    if (res) {
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddStringToObject(res, "model", S->model_id);
        cJSON_AddStringToObject(res, "path", S->base.model);
        cJSON_AddBoolToObject(res, "jev", is_jev);
        cJSON_AddBoolToObject(res, "saved", saved);
        srv_add_capabilities_flags(res, S->vis != NULL, asr_p[0] != 0, tts_p[0] != 0);
    }
    char *out = res ? cJSON_PrintUnformatted(res) : NULL;
    cJSON_Delete(res);
    server_json_leave();
    *status = out ? 200 : 500;
    return out;
}

static void srv_add_changed(int *keys, int *nkeys, int cap, const char *name) {
    int k = find_opt(name);
    if (k < 0) return;
    for (int i = 0; i < *nkeys; ++i) if (keys[i] == k) return;
    if (*nkeys < cap) keys[(*nkeys)++] = k;
}

static int convert_dir_exists(const char *path);

static int ascii_has_tail(const char *name, const char *tail) {
    size_t n = name ? strlen(name) : 0, t = tail ? strlen(tail) : 0;
    if (!n || n < t) return 0;
    for (size_t i = 0; i < t; i++) {
        unsigned char a = (unsigned char)name[n - t + i], b = (unsigned char)tail[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

static int name_is_solospec_dir(const char *name) {
    return name && strcmp(name, ".") && strcmp(name, "..") && ascii_has_tail(name, "solospec");
}

static int join_child(char *out, size_t cap, const char *dir, const char *name) {
    int k = snprintf(out, cap, "%s/%s", dir, name);
#ifdef _WIN32
    for (char *p = out; *p; ++p) if (*p == '/') *p = '\\';
#endif
    return k > 0 && (size_t)k < cap;
}

/* A folder whose name ends in SoloSpec, in the same directory as the .vklm. */
static void srv_find_solospec_dir(const char *model_path, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = 0;
    if (!model_path || !*model_path) return;
    char parent[1024];
    snprintf(parent, sizeof parent, "%s", model_path);
    char *slash = NULL;
    for (char *p = parent; *p; ++p) if (*p == '/' || *p == '\\') slash = p;
    if (!slash) return;
    *slash = 0;
    if (!parent[0] || !convert_dir_exists(parent)) return;
    const char *stem = slash + 1;
    char best[1024] = "";
    int best_score = -1;
#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, parent, -1, wdir, 1100)) return;
    if (swprintf(pat, 1120, L"%ls\\*", wdir) < 0) return;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
        char name[512];
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, name, (int)sizeof name, NULL, NULL)) continue;
        if (!name_is_solospec_dir(name)) continue;
        char full[1024];
        if (!join_child(full, sizeof full, parent, name)) continue;
        int score = ascii_has_tail(name, "-solospec") ? 8 : 1;
        for (int i = 0; stem[i] && name[i]; ++i) {
            unsigned char a = (unsigned char)stem[i], b = (unsigned char)name[i];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
            if (a != b) break;
            ++score;
        }
        if (score > best_score) { best_score = score; snprintf(best, sizeof best, "%s", full); }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(parent);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (!name_is_solospec_dir(e->d_name)) continue;
        char full[1024];
        if (!join_child(full, sizeof full, parent, e->d_name) || !convert_dir_exists(full)) continue;
        int score = ascii_has_tail(e->d_name, "-solospec") ? 8 : 1;
        if (score > best_score) { best_score = score; snprintf(best, sizeof best, "%s", full); }
    }
    closedir(d);
#endif
    if (best[0]) snprintf(out, cap, "%s", best);
}

static int srv_is_pinned_lightning(const Srv *S) {
    return S && S->text_rt && text_runtime_family(S->text_rt) == TP_LIGHTNING &&
           path_is_pinned_lightning(S->base.model);
}

static char *srv_build_config_json(const Srv *S, int is_post, int saved, int reloaded) {
    const char *style = S->base.temperature <= 0.15 ? "coding" :
                        S->base.temperature >= 0.95 ? "creative" : "balanced";
    const char *thinking = (!strcmp(S->base.effort, "off") || !strcmp(S->base.effort, "none")) ? "instant" :
                           (S->base.thinking_budget == 0 &&
                            (!strcmp(S->base.effort, "high") || !strcmp(S->base.effort, "xhigh") || !strcmp(S->base.effort, "on"))) ? "deep" : "smart";
    const char *length = S->base.max_tokens <= 1536 ? "short" :
                         S->base.max_tokens >= 12288 ? "max" :
                         S->base.max_tokens >= 6144 ? "long" : "normal";
    const char *pc_mode = (S->base.gpu_expert_cache > 0 && S->base.gpu_expert_cache <= 2048) ? "multitask" : "max_speed";

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    if (res) {
        if (is_post) {
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddBoolToObject(res, "saved", saved);
            cJSON_AddBoolToObject(res, "reloaded", reloaded);
        }
        cJSON_AddStringToObject(res, "style", style);
        cJSON_AddStringToObject(res, "thinking", thinking);
        cJSON_AddStringToObject(res, "length", length);
        cJSON_AddStringToObject(res, "pc_mode", pc_mode);
        int dflash_on = S->m && model_dflash_available(S->m);
        int mtp_on = S->m && model_mtp_available(S->m);
        int lightning = srv_is_pinned_lightning(S);
        char detected[1024] = "";
        if (lightning) srv_find_solospec_dir(S->base.model, detected, sizeof detected);
        int solo_on = (lightning && S->base.solospec[0] != 0) || (S->m && model_ss_ok(S->m));
        int solo_avail = lightning && (detected[0] != 0 || S->base.solospec[0] != 0);

        cJSON_AddStringToObject(res, "draft_model", ((g_dlm || dflash_on) && S->base.draft_model[0]) ? S->base.draft_model : "");
        cJSON_AddBoolToObject(res, "draft_active", g_dlm != NULL || dflash_on);
        cJSON_AddBoolToObject(res, "lightning", lightning);
        cJSON_AddBoolToObject(res, "solospec_on", solo_on);
        cJSON_AddBoolToObject(res, "solospec_available", solo_avail);
        cJSON_AddStringToObject(res, "solospec", solo_on ? S->base.solospec : "");
        cJSON_AddStringToObject(res, "solospec_detected", lightning ? (detected[0] ? detected : S->base.solospec) : "");
        cJSON_AddStringToObject(res, "lora", S->base.lora);
        cJSON_AddStringToObject(res, "control_vector", S->base.control_vector);
        cJSON_AddNumberToObject(res, "control_vector_scale", S->base.control_vector_scale);
        cJSON_AddStringToObject(res, "control_vector_mode", S->base.control_vector_mode[0] ? S->base.control_vector_mode : "project");
        cJSON_AddStringToObject(res, "control_vector_layers", S->base.control_vector_layers);
        cJSON_AddNumberToObject(res, "control_vector_active_layers", S->m ? model_cvec_layers(S->m) : 0);
        cJSON *larr = cJSON_AddArrayToObject(res, "lora_adapters");
        if (larr && S->m) {
            int nlora = model_lora_count(S->m);
            for (int li = 0; li < nlora; li++) {
                ModelLoraInfo info;
                if (model_lora_info(S->m, li, &info) == 0) {
                    cJSON *lo = cJSON_CreateObject();
                    cJSON_AddStringToObject(lo, "path", info.path);
                    cJSON_AddNumberToObject(lo, "scale", info.scale);
                    cJSON_AddNumberToObject(lo, "rank", info.max_rank);
                    cJSON_AddNumberToObject(lo, "modules", info.matched_modules);
                    cJSON_AddItemToArray(larr, lo);
                }
            }
        }

        cJSON *spec = cJSON_AddObjectToObject(res, "speculation");
        if (spec) {
            const char *mode = g_dlm ? "external_lm" : dflash_on ? "dflash" : solo_on ? "solospec"
                             : mtp_on ? "mtp" : S->base.copy_ahead ? "copy" : "none";
            const char *apath = (g_dlm || dflash_on) ? S->base.draft_model : solo_on ? S->base.solospec : "";
            char aname[256] = "";
            if (apath[0]) srv_stem(apath, aname, sizeof aname);
            cJSON_AddStringToObject(spec, "active_mode", mode);
            cJSON_AddStringToObject(spec, "active_path", apath);
            cJSON_AddStringToObject(spec, "active_name", aname);
            cJSON_AddBoolToObject(spec, "supports_external_lm", S->m && !model_jev_available(S->m) && model_truncatable(S->m));
            cJSON_AddBoolToObject(spec, "supports_dflash", S->m && !model_jev_available(S->m));
            cJSON_AddBoolToObject(spec, "supports_solospec", lightning);
            cJSON_AddBoolToObject(spec, "mtp_active", mtp_on);
            cJSON_AddBoolToObject(spec, "mtp_enabled", S->base.mtp != 0);
            cJSON_AddBoolToObject(spec, "copy_ahead", S->base.copy_ahead != 0);
            cJSON_AddNumberToObject(spec, "draft_tokens", S->base.draft_tokens);
            cJSON_AddNumberToObject(spec, "dflash_block", dflash_on ? model_dflash_block(S->m) : S->base.dflash_block);
            cJSON_AddNumberToObject(spec, "draft_gpu_layers", S->base.draft_gpu_layers);
            cJSON_AddStringToObject(spec, "target_family", srv_infer_family_path(S->model_id, S->base.model));
            double tgb = S->base.model[0] ? floor(((double)convert_file_size(S->base.model) / 1e9) * 100.0 + 0.5) / 100.0 : 0.0;
            cJSON_AddNumberToObject(spec, "target_size_gb", tgb);
        }
        cJSON_AddStringToObject(res, "system", S->base.system);
        cJSON_AddStringToObject(res, "ini_path", S->ini_path);
        int ctx_max = S->text_rt ? S->base.context : (S->m ? model_ctx(S->m) : S->base.context);
        cJSON_AddNumberToObject(res, "context", ctx_max);
        cJSON *adv = cJSON_AddObjectToObject(res, "advanced");
        if (adv) {
            cJSON_AddNumberToObject(adv, "temperature", S->base.temperature);
            cJSON_AddNumberToObject(adv, "top_p", S->base.top_p);
            cJSON_AddNumberToObject(adv, "top_k", S->base.top_k);
            cJSON_AddNumberToObject(adv, "presence_penalty", S->base.presence_penalty);
            cJSON_AddNumberToObject(adv, "max_tokens", S->base.max_tokens);
            cJSON_AddNumberToObject(adv, "context", ctx_max);
            cJSON_AddStringToObject(adv, "effort", S->base.effort);
            cJSON_AddNumberToObject(adv, "thinking_budget", S->base.thinking_budget);
            cJSON_AddNumberToObject(adv, "gpu_expert_cache", S->base.gpu_expert_cache);
            cJSON_AddNumberToObject(adv, "gpu_kv_max", S->base.gpu_kv_max);
            cJSON_AddNumberToObject(adv, "threads", S->base.threads);
        }
    }
    char *out = res ? cJSON_PrintUnformatted(res) : NULL;
    cJSON_Delete(res);
    server_json_leave();
    return out;
}

static char *srv_manage_config(void *user, cJSON *body, int is_post, int *status) {
    Srv *S = (Srv *)user;
    if (!is_post) {
        char *out = srv_build_config_json(S, 0, 0, 0);
        *status = out ? 200 : 500;
        return out;
    }
    if (!body || !cJSON_IsObject(body))
        return srv_json_err(status, 400, "Expected JSON object with configuration settings.");

    int changed[32], nchanged = 0;
    int hw_changed = 0;
    int old_gpu_cache = S->base.gpu_expert_cache;
    int old_gpu_kv_max = S->base.gpu_kv_max;
    int old_threads = S->base.threads;

    cJSON *jstyle = cJSON_GetObjectItemCaseSensitive(body, "style");
    if (jstyle && cJSON_IsString(jstyle) && jstyle->valuestring) {
        if (!strcmp(jstyle->valuestring, "coding")) {
            S->base.temperature = 0.1; S->base.top_p = 0.9; S->base.top_k = 20;
        } else if (!strcmp(jstyle->valuestring, "creative")) {
            S->base.temperature = 1.0; S->base.top_p = 0.98; S->base.top_k = 64;
        } else {
            S->base.temperature = 0.6; S->base.top_p = 0.95; S->base.top_k = 40;
        }
        srv_add_changed(changed, &nchanged, 32, "temperature");
        srv_add_changed(changed, &nchanged, 32, "top_p");
        srv_add_changed(changed, &nchanged, 32, "top_k");
    }

    cJSON *jthink = cJSON_GetObjectItemCaseSensitive(body, "thinking");
    if (jthink && cJSON_IsString(jthink) && jthink->valuestring) {
        if (!strcmp(jthink->valuestring, "instant")) {
            snprintf(S->base.effort, sizeof S->base.effort, "%s", "off");
            snprintf(S->effort_default, sizeof S->effort_default, "%s", "off");
            srv_add_changed(changed, &nchanged, 32, "effort");
        } else if (!strcmp(jthink->valuestring, "deep")) {
            snprintf(S->base.effort, sizeof S->base.effort, "%s", "high");
            snprintf(S->effort_default, sizeof S->effort_default, "%s", "high");
            S->base.thinking_budget = 0;
            srv_add_changed(changed, &nchanged, 32, "effort");
            srv_add_changed(changed, &nchanged, 32, "thinking_budget");
        } else {
            snprintf(S->base.effort, sizeof S->base.effort, "%s", "auto");
            snprintf(S->effort_default, sizeof S->effort_default, "%s", "auto");
            S->base.thinking_budget = -1;
            srv_add_changed(changed, &nchanged, 32, "effort");
            srv_add_changed(changed, &nchanged, 32, "thinking_budget");
        }
    }

    cJSON *jlen = cJSON_GetObjectItemCaseSensitive(body, "length");
    if (jlen && cJSON_IsString(jlen) && jlen->valuestring) {
        if (!strcmp(jlen->valuestring, "short")) S->base.max_tokens = 1024;
        else if (!strcmp(jlen->valuestring, "max")) S->base.max_tokens = 16384;
        else if (!strcmp(jlen->valuestring, "long")) S->base.max_tokens = 8192;
        else S->base.max_tokens = 4096;
        srv_add_changed(changed, &nchanged, 32, "max_tokens");
    }

    cJSON *jpc = cJSON_GetObjectItemCaseSensitive(body, "pc_mode");
    if (jpc && cJSON_IsString(jpc) && jpc->valuestring) {
        S->base.gpu_expert_cache = !strcmp(jpc->valuestring, "multitask") ? 1536 : -1;
        srv_add_changed(changed, &nchanged, 32, "gpu_expert_cache");
    }

    cJSON *jsys = cJSON_GetObjectItemCaseSensitive(body, "system");
    if (jsys && cJSON_IsString(jsys) && jsys->valuestring) {
        snprintf(S->base.system, sizeof S->base.system, "%s", jsys->valuestring);
        srv_add_changed(changed, &nchanged, 32, "system");
    }

    cJSON *jcopy = cJSON_GetObjectItemCaseSensitive(body, "copy_ahead");
    if (jcopy && cJSON_IsBool(jcopy)) {
        S->base.copy_ahead = cJSON_IsTrue(jcopy) ? 1 : 0;
        srv_add_changed(changed, &nchanged, 32, "copy_ahead");
    }
    cJSON *jmtp = cJSON_GetObjectItemCaseSensitive(body, "mtp");
    if (jmtp && cJSON_IsBool(jmtp)) {
        int want_mtp = cJSON_IsTrue(jmtp) ? 1 : 0;
        if (S->base.mtp != want_mtp) {
            S->base.mtp = want_mtp;
            hw_changed = 1;
            srv_add_changed(changed, &nchanged, 32, "mtp");
        }
    }
    cJSON *jdtok = cJSON_GetObjectItemCaseSensitive(body, "draft_tokens");
    if (jdtok && cJSON_IsNumber(jdtok)) {
        int n = (int)jdtok->valuedouble;
        S->base.draft_tokens = n < 1 ? 1 : n > 16 ? 16 : n;
        srv_add_changed(changed, &nchanged, 32, "draft_tokens");
    }
    cJSON *jdgpu = cJSON_GetObjectItemCaseSensitive(body, "draft_gpu_layers");
    if (jdgpu && cJSON_IsNumber(jdgpu)) {
        int n = (int)jdgpu->valuedouble;
        S->base.draft_gpu_layers = n < -1 ? -1 : n > 256 ? 256 : n;
        srv_add_changed(changed, &nchanged, 32, "draft_gpu_layers");
    }

    int draft_reloaded = 0;
    cJSON *jdraft = cJSON_GetObjectItemCaseSensitive(body, "draft_model");
    if (jdraft && cJSON_IsString(jdraft) && jdraft->valuestring) {
        const char *req_d = jdraft->valuestring;
        if (!req_d[0] || !strcmp(req_d, "none")) {
            int was_dflash = S->m && model_dflash_available(S->m);
            int was_ss = S->m && model_ss_ok(S->m);
            dlm_close_global();
            S->base.draft_model[0] = 0;
            if (was_ss) S->base.solospec[0] = 0;
            srv_add_changed(changed, &nchanged, 32, "draft_model");
            if ((was_dflash || was_ss) && S->base.model[0]) {
                char err[256] = "";
                if (srv_reload_model(S, S->base.model, err, sizeof err) != 0)
                    return srv_json_err(status, 500, err[0] ? err : "Failed to reload model after detaching draft.");
                draft_reloaded = 1;
            }
        } else if (convert_dir_exists(req_d)) {
            if (!srv_is_pinned_lightning(S))
                return srv_json_err(status, 400, "SoloSpec folder adapters require pinned Nemotron 3.5 Lightning as the active model.");
            char prev_ss[1024];
            snprintf(prev_ss, sizeof prev_ss, "%s", S->base.solospec);
            snprintf(S->base.solospec, sizeof S->base.solospec, "%s", req_d);
            char err[256] = "";
            if (srv_reload_model(S, S->base.model, err, sizeof err) != 0) {
                snprintf(S->base.solospec, sizeof S->base.solospec, "%s", prev_ss);
                return srv_json_err(status, 400, err[0] ? err : "Failed to attach SoloSpec adapter.");
            }
            draft_reloaded = 1;
            srv_add_changed(changed, &nchanged, 32, "solospec");
        } else if (srv_is_solospec_file(req_d)) {
            char resolved_ss[1024] = "";
            srv_resolve_model_locator(S, req_d, resolved_ss, sizeof resolved_ss);
            if (!resolved_ss[0] || !file_exists(resolved_ss))
                return srv_json_err(status, 404, "Selected SoloSpec sidecar file was not found.");
            if (!S->m || model_jev_available(S->m) || S->ink || model_gpu_layers(S->m) > 0 || model_gpu_head(S->m))
                return srv_json_err(status, 400, "Classic .solospec LoRA requires a CPU-resident classic target (--gpu 0).");
            char prev_ss[1024], prev_dm[1024];
            snprintf(prev_ss, sizeof prev_ss, "%s", S->base.solospec);
            snprintf(prev_dm, sizeof prev_dm, "%s", S->base.draft_model);
            dlm_close_global();
            S->base.draft_model[0] = 0;
            snprintf(S->base.solospec, sizeof S->base.solospec, "%s", resolved_ss);
            char err[256] = "";
            if (srv_reload_model(S, S->base.model, err, sizeof err) != 0 || !S->m || !model_ss_ok(S->m)) {
                snprintf(S->base.solospec, sizeof S->base.solospec, "%s", prev_ss);
                snprintf(S->base.draft_model, sizeof S->base.draft_model, "%s", prev_dm);
                if (S->base.model[0]) (void)srv_reload_model(S, S->base.model, NULL, 0);
                return srv_json_err(status, 400, err[0] ? err : "Selected .solospec LoRA is not compatible with the active model.");
            }
            draft_reloaded = 1;
            srv_add_changed(changed, &nchanged, 32, "solospec");
        } else {
            char resolved_d[1024] = "";
            srv_resolve_model_locator(S, req_d, resolved_d, sizeof resolved_d);
            if (!resolved_d[0] || !file_exists(resolved_d))
                return srv_json_err(status, 404, "Selected draft model file was not found.");
            if (srv_path_equal(resolved_d, S->base.model))
                return srv_json_err(status, 400, "Draft model must be different from the active target model.");
            if (srv_is_dflash_file(resolved_d)) {
                char derr[200] = "";
                if (srv_dflash_check_file(S->m, resolved_d, derr, sizeof derr) != 0)
                    return srv_json_err(status, 400, derr[0] ? derr : "Selected DFlash sidecar is not compatible with the active model.");
                char prev_dm[1024];
                snprintf(prev_dm, sizeof prev_dm, "%s", S->base.draft_model);
                dlm_close_global();
                snprintf(S->base.draft_model, sizeof S->base.draft_model, "%s", resolved_d);
                char err[256] = "";
                if (srv_reload_model(S, S->base.model, err, sizeof err) != 0 || !S->m || !model_dflash_available(S->m)) {
                    snprintf(S->base.draft_model, sizeof S->base.draft_model, "%s", prev_dm);
                    if (S->base.model[0]) (void)srv_reload_model(S, S->base.model, NULL, 0);
                    return srv_json_err(status, 400, err[0] ? err : "Selected DFlash sidecar is not compatible with the active model.");
                }
                draft_reloaded = 1;
                srv_add_changed(changed, &nchanged, 32, "draft_model");
            } else {
                if (!S->m || model_jev_available(S->m) || !model_truncatable(S->m))
                    return srv_json_err(status, 400, "Active model uses recurrent layers or built-in runtime and cannot pair with an external plain-attention draft model.");
                if (!draft_file_is_model(resolved_d))
                    return srv_json_err(status, 400, "Selected draft file must be a compatible .vklm, .gguf, .dflash, .dflash2, or SoloSpec draft.");
                if (!srv_ends_with_ci(resolved_d, ".gguf")) {
                    char derr2[200] = "";
                    if (!srv_check_draft_lm_compat(S, resolved_d, derr2, sizeof derr2))
                        return srv_json_err(status, 400, derr2[0] ? derr2 : "Selected draft model is not compatible with the active model.");
                }
                if (model_dflash_available(S->m)) {
                    S->base.draft_model[0] = 0;
                    char err[256] = "";
                    if (srv_reload_model(S, S->base.model, err, sizeof err) != 0)
                        return srv_json_err(status, 500, err[0] ? err : "Failed to detach DFlash before loading draft model.");
                    draft_reloaded = 1;
                }
                if (!g_dlm || !srv_path_equal(resolved_d, S->base.draft_model) || jdgpu) {
                    dlm_close_global();
                    ModelOptions dbase = loader_options(&S->base, 1, 0, 0, 0);
                    char derr[256] = "";
                    if (dlm_open_unmanaged(resolved_d, &S->base, &dbase, S->m, jdgpu != NULL, derr, sizeof derr) != 0)
                        return srv_json_err(status, 400, derr[0] ? derr : "Failed to load compatible draft model.");
                    snprintf(S->base.draft_model, sizeof S->base.draft_model, "%s", resolved_d);
                    srv_add_changed(changed, &nchanged, 32, "draft_model");
                }
            }
        }
    }

    cJSON *adv = cJSON_GetObjectItemCaseSensitive(body, "advanced");
    if (adv && cJSON_IsObject(adv)) {
        cJSON *v;
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "temperature")) && cJSON_IsNumber(v) && isfinite(v->valuedouble)) {
            double d = v->valuedouble;
            S->base.temperature = d < 0.0 ? 0.0 : d > 2.0 ? 2.0 : d;
            srv_add_changed(changed, &nchanged, 32, "temperature");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "top_p")) && cJSON_IsNumber(v) && isfinite(v->valuedouble)) {
            double d = v->valuedouble;
            S->base.top_p = d < 0.05 ? 0.05 : d > 1.0 ? 1.0 : d;
            srv_add_changed(changed, &nchanged, 32, "top_p");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "top_k")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.top_k = n < 0 ? 0 : n > 1000 ? 1000 : n;
            srv_add_changed(changed, &nchanged, 32, "top_k");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "presence_penalty")) && cJSON_IsNumber(v) && isfinite(v->valuedouble)) {
            double d = v->valuedouble;
            S->base.presence_penalty = d < -2.0 ? -2.0 : d > 2.0 ? 2.0 : d;
            srv_add_changed(changed, &nchanged, 32, "presence_penalty");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "max_tokens")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.max_tokens = n < 64 ? 64 : n > 65536 ? 65536 : n;
            srv_add_changed(changed, &nchanged, 32, "max_tokens");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "effort")) && cJSON_IsString(v) && v->valuestring) {
            const char *ev = v->valuestring;
            if (!strcmp(ev, "auto") || !strcmp(ev, "off") || !strcmp(ev, "none") ||
                !strcmp(ev, "on") || !strcmp(ev, "low") || !strcmp(ev, "medium") ||
                !strcmp(ev, "high") || !strcmp(ev, "xhigh")) {
                snprintf(S->base.effort, sizeof S->base.effort, "%s", ev);
                snprintf(S->effort_default, sizeof S->effort_default, "%s", ev);
                srv_add_changed(changed, &nchanged, 32, "effort");
            }
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "thinking_budget")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.thinking_budget = n < -1 ? -1 : n > 65536 ? 65536 : n;
            srv_add_changed(changed, &nchanged, 32, "thinking_budget");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "gpu_expert_cache")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.gpu_expert_cache = n < -1 ? -1 : n > 65536 ? 65536 : n;
            srv_add_changed(changed, &nchanged, 32, "gpu_expert_cache");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "gpu_kv_max")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.gpu_kv_max = n < -1 ? -1 : n > 65536 ? 65536 : n;
            srv_add_changed(changed, &nchanged, 32, "gpu_kv_max");
        }
        if ((v = cJSON_GetObjectItemCaseSensitive(adv, "threads")) && cJSON_IsNumber(v)) {
            int n = (int)v->valuedouble;
            S->base.threads = n < 0 ? 0 : n > 256 ? 256 : n;
            srv_add_changed(changed, &nchanged, 32, "threads");
        }
    }

    if (S->base.gpu_expert_cache != old_gpu_cache || S->base.gpu_kv_max != old_gpu_kv_max || S->base.threads != old_threads)
        hw_changed = 1;

    cJSON *jlora = cJSON_GetObjectItemCaseSensitive(body, "lora");
    if (jlora && cJSON_IsString(jlora) && jlora->valuestring) {
        const char *lv = jlora->valuestring;
        if (!S->m) return srv_json_err(status, 400, "Runtime LoRA hot-swap requires a classic loaded model.");
        char lerr[256] = "";
        if (!lv[0] || !strcmp(lv, "none")) {
            model_lora_clear(S->m);
            S->base.lora[0] = 0;
            srv_radix_clear(S);
            model_reset(S->m);
            srv_add_changed(changed, &nchanged, 32, "lora");
        } else {
            if (apply_settings_lora(S->m, lv, lerr, sizeof lerr) != 0)
                return srv_json_err(status, 400, lerr[0] ? lerr : "Failed to attach LoRA adapter.");
            snprintf(S->base.lora, sizeof S->base.lora, "%s", lv);
            srv_radix_clear(S);
            model_reset(S->m);
            srv_add_changed(changed, &nchanged, 32, "lora");
        }
    }
    cJSON *jlsc = cJSON_GetObjectItemCaseSensitive(body, "lora_scales");
    if (jlsc && cJSON_IsArray(jlsc) && S->m) {
        int ns = cJSON_GetArraySize(jlsc);
        if (ns > VKLLM_LORA_MAX_ADAPTERS) ns = VKLLM_LORA_MAX_ADAPTERS;
        float scs[VKLLM_LORA_MAX_ADAPTERS] = {0};
        for (int i = 0; i < ns; i++) {
            const cJSON *it = cJSON_GetArrayItem(jlsc, i);
            scs[i] = cJSON_IsNumber(it) ? (float)it->valuedouble : 1.0f;
        }
        if (ns > 0 && model_lora_set_scales(S->m, ns, scs) == 0) {
            srv_radix_clear(S);
            model_reset(S->m);
        }
    }

    /* Wave ML4: Live control-vector hot-swap & instant scale/mode adjustment (< 20 ms, zero base reload) */
    cJSON *jcvec = cJSON_GetObjectItemCaseSensitive(body, "control_vector");
    cJSON *jcvsc = cJSON_GetObjectItemCaseSensitive(body, "control_vector_scale");
    cJSON *jcvmd = cJSON_GetObjectItemCaseSensitive(body, "control_vector_mode");
    cJSON *jcvly = cJSON_GetObjectItemCaseSensitive(body, "control_vector_layers");
    int cvec_file_changed = 0, cvec_param_changed = 0;
    if (jcvsc && cJSON_IsNumber(jcvsc) && isfinite(jcvsc->valuedouble)) {
        double sc = jcvsc->valuedouble;
        if (sc < -4.0) sc = -4.0; else if (sc > 4.0) sc = 4.0;
        S->base.control_vector_scale = sc;
        cvec_param_changed = 1;
        srv_add_changed(changed, &nchanged, 32, "control_vector_scale");
    }
    if (jcvmd && cJSON_IsString(jcvmd) && jcvmd->valuestring) {
        const char *mv = jcvmd->valuestring;
        if (!strcmp(mv, "add") || !strcmp(mv, "project")) {
            snprintf(S->base.control_vector_mode, sizeof S->base.control_vector_mode, "%s", mv);
            cvec_param_changed = 1;
            srv_add_changed(changed, &nchanged, 32, "control_vector_mode");
        }
    }
    if (jcvly && cJSON_IsString(jcvly) && jcvly->valuestring) {
        snprintf(S->base.control_vector_layers, sizeof S->base.control_vector_layers, "%s", jcvly->valuestring);
        cvec_file_changed = 1;
        srv_add_changed(changed, &nchanged, 32, "control_vector_layers");
    }
    if (jcvec && cJSON_IsString(jcvec) && jcvec->valuestring) {
        const char *cv = jcvec->valuestring;
        if (!S->m) return srv_json_err(status, 400, "Live control-vector hot-swap requires a classic loaded model.");
        if (!cv[0] || !strcmp(cv, "none")) {
            model_cvec_clear(S->m);
            S->base.control_vector[0] = 0;
            srv_radix_clear(S);
            model_reset(S->m);
            srv_add_changed(changed, &nchanged, 32, "control_vector");
            cvec_file_changed = 0; cvec_param_changed = 0;
        } else {
            snprintf(S->base.control_vector, sizeof S->base.control_vector, "%s", cv);
            cvec_file_changed = 1;
            srv_add_changed(changed, &nchanged, 32, "control_vector");
        }
    }
    if (S->m && S->base.control_vector[0]) {
        int cmode = !strcmp(S->base.control_vector_mode, "add") ? CVEC_ADD : CVEC_PROJECT;
        if (cvec_file_changed) {
            int first = 0, last = 0;
            if (S->base.control_vector_layers[0]) {
                if (sscanf(S->base.control_vector_layers, "%d-%d", &first, &last) != 2) {
                    first = last = atoi(S->base.control_vector_layers);
                }
            }
            char cerr[256] = "";
            if (model_cvec_set(S->m, S->base.control_vector, (float)S->base.control_vector_scale,
                               cmode, first, last, cerr, sizeof cerr) != 0)
                return srv_json_err(status, 400, cerr[0] ? cerr : "Failed to load control vector.");
            srv_radix_clear(S);
            model_reset(S->m);
        } else if (cvec_param_changed) {
            model_cvec_set_params(S->m, (float)S->base.control_vector_scale, cmode);
            srv_radix_clear(S);
            model_reset(S->m);
        }
    }

    cJSON *japply = cJSON_GetObjectItemCaseSensitive(body, "apply_hardware");
    int reloaded = draft_reloaded;
    if (hw_changed && japply && cJSON_IsTrue(japply) && S->base.model[0] && !reloaded) {
        char err[256] = "";
        if (srv_reload_model(S, S->base.model, err, sizeof err) != 0)
            return srv_json_err(status, 500, err[0] ? err : "Failed to reload model with new hardware settings.");
        reloaded = 1;
    }

    cJSON *jsolo = cJSON_GetObjectItemCaseSensitive(body, "solospec");
    if (jsolo) {
        int turn_on = 0;
        char requested[1024] = "";
        if (cJSON_IsBool(jsolo)) turn_on = cJSON_IsTrue(jsolo);
        else if (cJSON_IsString(jsolo) && jsolo->valuestring) {
            const char *v = jsolo->valuestring;
            if (!v[0] || !strcmp(v, "off") || !strcmp(v, "false")) turn_on = 0;
            else if (!strcmp(v, "on") || !strcmp(v, "true")) turn_on = 1;
            else { turn_on = 1; snprintf(requested, sizeof requested, "%s", v); }
        } else return srv_json_err(status, 400, "solospec must be true, false, or a folder path.");
        int lightning = srv_is_pinned_lightning(S);
        if (!lightning) {
            if (!turn_on) {
                int was_ss = S->m && model_ss_ok(S->m);
                if (S->base.solospec[0] || was_ss) {
                    S->base.solospec[0] = 0;
                    srv_add_changed(changed, &nchanged, 32, "solospec");
                    if (was_ss && !draft_reloaded && S->base.model[0]) {
                        char err[256] = "";
                        if (srv_reload_model(S, S->base.model, err, sizeof err) != 0)
                            return srv_json_err(status, 500, err[0] ? err : "Failed to reload after detaching SoloSpec.");
                        reloaded = 1;
                    }
                }
            } else {
                return srv_json_err(status, 400, "SoloSpec is only available for pinned Nemotron 3.5 Lightning.");
            }
        } else {
            char detected[1024] = "";
            srv_find_solospec_dir(S->base.model, detected, sizeof detected);
            char owned[1024] = "";
            const char *next = "";
            if (turn_on) {
                if (requested[0]) {
                    if (!convert_dir_exists(requested))
                        return srv_json_err(status, 404, "SoloSpec folder was not found.");
                    snprintf(owned, sizeof owned, "%s", requested);
                } else if (detected[0]) snprintf(owned, sizeof owned, "%s", detected);
                else return srv_json_err(status, 404, "No SoloSpec folder sits next to this Lightning model.");
                next = owned;
            }
            if (strcmp(S->base.solospec, next)) {
                char old[1024];
                snprintf(old, sizeof old, "%s", S->base.solospec);
                snprintf(S->base.solospec, sizeof S->base.solospec, "%s", next);
                char err[256] = "";
                if (S->base.model[0] && srv_reload_model(S, S->base.model, err, sizeof err) != 0) {
                    snprintf(S->base.solospec, sizeof S->base.solospec, "%s", old);
                    if (old[0] && S->base.model[0]) (void)srv_reload_model(S, S->base.model, NULL, 0);
                    return srv_json_err(status, 500, err[0] ? err : "Failed to reload with SoloSpec.");
                }
                reloaded = 1;
                srv_add_changed(changed, &nchanged, 32, "solospec");
            }
        }
    }

    cJSON *jsave = cJSON_GetObjectItemCaseSensitive(body, "save");
    int saved = 0;
    if (jsave && cJSON_IsTrue(jsave) && nchanged > 0 && S->ini_path[0]) {
        if (srv_save_ini_keys(S->ini_path, &S->base, changed, nchanged) == 0) saved = 1;
    }

    char *out = srv_build_config_json(S, 1, saved, reloaded);
    *status = out ? 200 : 500;
    return out;
}

static int srv_sessions_dir(char *out, size_t cap) {
    if (!out || cap < 32) return -1;
    const char *env = getenv("VKLLM_SESSIONS_DIR");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
    } else {
#ifdef _WIN32
        const char *la = getenv("LOCALAPPDATA");
        if (la && la[0]) snprintf(out, cap, "%s\\vkllm\\sessions", la);
        else {
            const char *tmp = getenv("TEMP");
            snprintf(out, cap, "%s\\vkllm-sessions", (tmp && tmp[0]) ? tmp : "C:\\Temp");
        }
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        if (xdg && xdg[0]) snprintf(out, cap, "%s/vkllm/sessions", xdg);
        else {
            const char *home = getenv("HOME");
            if (home && home[0]) snprintf(out, cap, "%s/.cache/vkllm/sessions", home);
            else snprintf(out, cap, "/tmp/vkllm-sessions");
        }
#endif
    }
    return make_dirs(out);
}

static int srv_session_id_valid(const char *id) {
    if (!id || !id[0]) return 0;
    size_t n = 0;
    for (; id[n]; n++) {
        unsigned char c = (unsigned char)id[n];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-')) return 0;
    }
    return n >= 1 && n <= 64;
}

static void srv_session_make_id(const char *title, char *out, size_t cap) {
    time_t now = time(NULL);
    struct tm *tmv = localtime(&now);
    char ts[32] = "session";
    if (tmv) strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", tmv);
    char slug[28] = "";
    size_t si = 0;
    if (title) {
        for (size_t i = 0; title[i] && si + 1 < sizeof slug; i++) {
            unsigned char c = (unsigned char)title[i];
            if (isalnum(c)) slug[si++] = (char)tolower(c);
            else if ((c == ' ' || c == '-' || c == '_') && si > 0 && slug[si - 1] != '-') slug[si++] = '-';
        }
        while (si > 0 && slug[si - 1] == '-') si--;
        slug[si] = '\0';
    }
    if (slug[0]) snprintf(out, cap, "%s-%s", ts, slug);
    else snprintf(out, cap, "%s", ts);
}

static uint64_t srv_session_model_key(const char *model_id) {
    uint64_t h = 1469598103934665603ULL;
    if (model_id) {
        for (const unsigned char *p = (const unsigned char *)model_id; *p; p++)
            h = (h ^ (uint64_t)(*p)) * 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void srv_session_paths(const char *dir, const char *id,
                              char *state_path, size_t scap,
                              char *json_path, size_t jcap) {
#ifdef _WIN32
    const char *sep = "\\";
#else
    const char *sep = "/";
#endif
    if (state_path && scap) snprintf(state_path, scap, "%s%s%s.state", dir, sep, id);
    if (json_path && jcap) snprintf(json_path, jcap, "%s%s%s.json", dir, sep, id);
}

static cJSON *srv_session_index_read(const char *dir) {
    char idx_path[1100];
#ifdef _WIN32
    snprintf(idx_path, sizeof idx_path, "%s\\index.json", dir);
#else
    snprintf(idx_path, sizeof idx_path, "%s/index.json", dir);
#endif
    char *txt = NULL; size_t len = 0;
    if (read_file(idx_path, &txt, &len) != 0) return cJSON_CreateArray();
    cJSON *root = server_json_parse(txt);
    free(txt);
    cJSON *arr = NULL;
    if (root && cJSON_IsObject(root)) {
        cJSON *s = cJSON_GetObjectItemCaseSensitive(root, "sessions");
        if (s && cJSON_IsArray(s)) arr = cJSON_Duplicate(s, 1);
    }
    cJSON_Delete(root);
    return arr ? arr : cJSON_CreateArray();
}

static int srv_session_index_write(const char *dir, cJSON *arr) {
    char idx_path[1100];
#ifdef _WIN32
    snprintf(idx_path, sizeof idx_path, "%s\\index.json", dir);
#else
    snprintf(idx_path, sizeof idx_path, "%s/index.json", dir);
#endif
    server_json_enter();
    cJSON *root = cJSON_CreateObject();
    cJSON_AddItemToObject(root, "sessions", cJSON_Duplicate(arr, 1));
    char *txt = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    server_json_leave();
    if (!txt) return -1;
    int rc = atomic_write_utf8(idx_path, txt, strlen(txt));
    free(txt);
    return rc;
}

static char *srv_manage_sessions(void *user, const char *action, cJSON *body, int *status) {
    Srv *S = (Srv *)user;
    if (!S || !action) return srv_json_err(status, 400, "Invalid session request.");
    char dir[960] = "";
    if (srv_sessions_dir(dir, sizeof dir) != 0)
        return srv_json_err(status, 500, "Cannot create local sessions directory.");
    uint64_t mkey = srv_session_model_key(S->model_id);

    if (!strcmp(action, "list")) {
        cJSON *arr = srv_session_index_read(dir);
        cJSON *live_arr = cJSON_CreateArray();
        cJSON *it = NULL;
        cJSON_ArrayForEach(it, arr) {
            cJSON *jid = cJSON_GetObjectItemCaseSensitive(it, "id");
            if (!jid || !cJSON_IsString(jid) || !srv_session_id_valid(jid->valuestring)) continue;
            char sp[1100], jp[1100];
            srv_session_paths(dir, jid->valuestring, sp, sizeof sp, jp, sizeof jp);
            if (file_exists(sp) && file_exists(jp))
                cJSON_AddItemToArray(live_arr, cJSON_Duplicate(it, 1));
        }
        cJSON_Delete(arr);
        server_json_enter();
        cJSON *out = cJSON_CreateObject();
        cJSON_AddItemToObject(out, "sessions", live_arr);
        char *txt = cJSON_PrintUnformatted(out);
        cJSON_Delete(out);
        server_json_leave();
        *status = txt ? 200 : 500;
        return txt;
    }

    if (!body || !cJSON_IsObject(body))
        return srv_json_err(status, 400, "Expected JSON object.");

    if (!strcmp(action, "save")) {
        int nl_disk = S->text_rt != NULL && text_runtime_session_disk_ok(S->text_rt);
        int classic_disk = !S->text_rt && S->m != NULL && model_session_disk_ok(S->m);
        if (!nl_disk && !classic_disk)
            return srv_json_err(status, 400, "Current model mode does not support persistent disk sessions.");
        int live_tokens = nl_disk ? text_runtime_session_tokens(S->text_rt) : S->nlive;
        if (live_tokens <= 0 || (!nl_disk && model_pos(S->m) != live_tokens))
            return srv_json_err(status, 400, "Send at least one message before saving a session.");
        const char *title = "Untitled session";
        cJSON *jtitle = cJSON_GetObjectItemCaseSensitive(body, "title");
        if (jtitle && cJSON_IsString(jtitle) && jtitle->valuestring[0]) title = jtitle->valuestring;
        char id[80] = "";
        cJSON *jid = cJSON_GetObjectItemCaseSensitive(body, "id");
        if (jid && cJSON_IsString(jid) && jid->valuestring[0]) {
            if (!srv_session_id_valid(jid->valuestring))
                return srv_json_err(status, 400, "Invalid session id (use 1-64 ASCII letters, digits, '-' or '_').");
            snprintf(id, sizeof id, "%s", jid->valuestring);
        } else {
            srv_session_make_id(title, id, sizeof id);
        }
        cJSON *jmsgs = cJSON_GetObjectItemCaseSensitive(body, "messages");
        if (jmsgs && !cJSON_IsArray(jmsgs))
            return srv_json_err(status, 400, "'messages' must be a JSON array.");

        char sp[1100], jp[1100];
        srv_session_paths(dir, id, sp, sizeof sp, jp, sizeof jp);
        char serr[256] = "";
        int save_rc = nl_disk
            ? text_runtime_session_save(S->text_rt, sp, mkey, serr, sizeof serr)
            : model_session_save(S->m, sp, mkey);
        if (save_rc != 0)
            return srv_json_err(status, 500, serr[0] ? serr : "Failed to save session state to disk.");

        double updated = (double)time(NULL);
        server_json_enter();
        cJSON *meta = cJSON_CreateObject();
        cJSON_AddStringToObject(meta, "id", id);
        cJSON_AddStringToObject(meta, "title", title);
        cJSON_AddStringToObject(meta, "model", S->model_id);
        cJSON_AddNumberToObject(meta, "tokens", live_tokens);
        cJSON_AddNumberToObject(meta, "updated", updated);
        cJSON_AddItemToObject(meta, "messages", jmsgs ? cJSON_Duplicate(jmsgs, 1) : cJSON_CreateArray());
        cJSON *jspans = cJSON_AddArrayToObject(meta, "spans");
        if (!nl_disk && jspans && S->live && S->nlive > 0) {
            for (int i = 0; i < SRV_SPANS; i++) {
                const Span *sp_it = &S->spans[i];
                if (!sp_it->key || !sp_it->tok || sp_it->prefix <= 0 ||
                    sp_it->n <= sp_it->prefix || sp_it->n > S->nlive)
                    continue;
                if (memcmp(sp_it->tok, S->live, (size_t)sp_it->n * sizeof(int)) != 0)
                    continue;
                cJSON *so = cJSON_CreateObject();
                if (!so) continue;
                cJSON_AddStringToObject(so, "key", sp_it->key);
                cJSON_AddNumberToObject(so, "prefix", sp_it->prefix);
                cJSON_AddNumberToObject(so, "n", sp_it->n);
                cJSON_AddNumberToObject(so, "route", sp_it->route);
                cJSON_AddItemToArray(jspans, so);
            }
        }
        char *mtxt = cJSON_PrintUnformatted(meta);
        cJSON_Delete(meta);
        server_json_leave();
        if (!mtxt || atomic_write_utf8(jp, mtxt, strlen(mtxt)) != 0) {
            free(mtxt);
            history_unlink(sp);
            return srv_json_err(status, 500, "Failed to save session metadata.");
        }
        free(mtxt);

        cJSON *old_arr = srv_session_index_read(dir);
        cJSON *new_arr = cJSON_CreateArray();
        cJSON *entry = cJSON_CreateObject();
        cJSON_AddStringToObject(entry, "id", id);
        cJSON_AddStringToObject(entry, "title", title);
        cJSON_AddStringToObject(entry, "model", S->model_id);
        cJSON_AddNumberToObject(entry, "tokens", live_tokens);
        cJSON_AddNumberToObject(entry, "updated", updated);
        cJSON_AddItemToArray(new_arr, entry);
        cJSON *it = NULL;
        cJSON_ArrayForEach(it, old_arr) {
            cJSON *eid = cJSON_GetObjectItemCaseSensitive(it, "id");
            if (eid && cJSON_IsString(eid) && strcmp(eid->valuestring, id))
                cJSON_AddItemToArray(new_arr, cJSON_Duplicate(it, 1));
        }
        cJSON_Delete(old_arr);
        (void)srv_session_index_write(dir, new_arr);
        cJSON_Delete(new_arr);

        server_json_enter();
        cJSON *res = cJSON_CreateObject();
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddStringToObject(res, "id", id);
        cJSON_AddStringToObject(res, "title", title);
        cJSON_AddStringToObject(res, "model", S->model_id);
        cJSON_AddNumberToObject(res, "tokens", live_tokens);
        cJSON_AddNumberToObject(res, "updated", updated);
        char *out = cJSON_PrintUnformatted(res);
        cJSON_Delete(res);
        server_json_leave();
        *status = out ? 200 : 500;
        return out;
    }

    if (!strcmp(action, "load")) {
        cJSON *jid = cJSON_GetObjectItemCaseSensitive(body, "id");
        if (!jid || !cJSON_IsString(jid) || !srv_session_id_valid(jid->valuestring))
            return srv_json_err(status, 400, "Valid session 'id' is required.");
        int nl_disk = S->text_rt != NULL && text_runtime_session_disk_ok(S->text_rt);
        int classic_disk = !S->text_rt && S->m != NULL && model_session_disk_ok(S->m);
        if (!nl_disk && !classic_disk)
            return srv_json_err(status, 400, "Current model mode does not support persistent disk sessions.");
        char sp[1100], jp[1100];
        srv_session_paths(dir, jid->valuestring, sp, sizeof sp, jp, sizeof jp);
        if (!file_exists(sp) || !file_exists(jp))
            return srv_json_err(status, 404, "Saved session not found.");
        char *mtxt = NULL; size_t mlen = 0;
        if (read_file(jp, &mtxt, &mlen) != 0)
            return srv_json_err(status, 500, "Failed to read session metadata.");
        cJSON *meta = server_json_parse(mtxt);
        free(mtxt);
        if (!meta || !cJSON_IsObject(meta)) {
            cJSON_Delete(meta);
            return srv_json_err(status, 500, "Session metadata is corrupt.");
        }
        cJSON *jmod = cJSON_GetObjectItemCaseSensitive(meta, "model");
        const char *saved_model = (jmod && cJSON_IsString(jmod)) ? jmod->valuestring : "";
        if (strcmp(saved_model, S->model_id) != 0) {
            char msg[384];
            snprintf(msg, sizeof msg,
                     "This session belongs to model '%s'. Switch to '%s' in the top bar first.",
                     saved_model, saved_model);
            cJSON_Delete(meta);
            return srv_json_err(status, 400, msg);
        }
        double t0 = now_sec();
        int pos = 0;
        if (nl_disk) {
            char lerr[256] = "";
            if (text_runtime_session_load(S->text_rt, sp, mkey, &pos, lerr, sizeof lerr) != 0) {
                text_runtime_reset(S->text_rt);
                cJSON_Delete(meta);
                return srv_json_err(status, 500,
                                    lerr[0] ? lerr : "Failed to load session state from disk (incompatible or corrupt state).");
            }
        } else {
            if (model_session_load(S->m, sp, mkey) != 0) {
                cJSON_Delete(meta);
                srv_discard_live(S);
                return srv_json_err(status, 500, "Failed to load session state from disk (incompatible or corrupt state).");
            }
            pos = model_pos(S->m);
            if (pos > 0) {
                int *hist = (int *)malloc((size_t)pos * sizeof *hist);
                if (!hist || model_history(S->m, hist, pos) < pos || srv_set_live(S, hist, pos) != 0) {
                    free(hist);
                    cJSON_Delete(meta);
                    srv_discard_live(S);
                    return srv_json_err(status, 500, "Failed to restore session token history.");
                }
                free(hist);
            } else {
                S->nlive = 0;
            }
            S->cur_slot = -1;
            srv_radix_clear(S);
            cJSON *jspans = cJSON_GetObjectItemCaseSensitive(meta, "spans");
            if (jspans && cJSON_IsArray(jspans) && S->live && S->nlive > 0) {
                cJSON *sit = NULL;
                cJSON_ArrayForEach(sit, jspans) {
                    cJSON *jk = cJSON_GetObjectItemCaseSensitive(sit, "key");
                    cJSON *jpfx = cJSON_GetObjectItemCaseSensitive(sit, "prefix");
                    cJSON *jn = cJSON_GetObjectItemCaseSensitive(sit, "n");
                    cJSON *jrt = cJSON_GetObjectItemCaseSensitive(sit, "route");
                    if (!jk || !cJSON_IsString(jk) || !jk->valuestring[0] ||
                        !jpfx || !cJSON_IsNumber(jpfx) || !jn || !cJSON_IsNumber(jn))
                        continue;
                    int pfx = (int)jpfx->valuedouble;
                    int sn = (int)jn->valuedouble;
                    int rt = (jrt && cJSON_IsNumber(jrt)) ? (int)jrt->valuedouble : 0;
                    size_t klen = strlen(jk->valuestring) + 1;
                    if (pfx <= 0 || sn <= pfx || sn > S->nlive || klen > SRV_SPAN_BYTES ||
                        (size_t)sn > (SRV_SPAN_BYTES - klen) / sizeof(int))
                        continue;
                    char *kcopy = (char *)malloc(klen);
                    int *tcopy = (int *)malloc((size_t)sn * sizeof(int));
                    if (!kcopy || !tcopy) { free(kcopy); free(tcopy); continue; }
                    memcpy(kcopy, jk->valuestring, klen);
                    memcpy(tcopy, S->live, (size_t)sn * sizeof(int));
                    Span *dst = srv_find_span(S, kcopy, tcopy, pfx, rt);
                    if (!dst) { dst = &S->spans[S->span_next]; S->span_next = (S->span_next + 1) % SRV_SPANS; }
                    free(dst->key); free(dst->tok);
                    *dst = (Span){ kcopy, tcopy, sn, pfx, rt, klen + (size_t)sn * sizeof(int) };
                }
                pressure_parked(S);
            }
        }
        double resume_ms = (now_sec() - t0) * 1000.0;

        cJSON *jtitle = cJSON_GetObjectItemCaseSensitive(meta, "title");
        cJSON *jmsgs = cJSON_GetObjectItemCaseSensitive(meta, "messages");
        server_json_enter();
        cJSON *res = cJSON_CreateObject();
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddStringToObject(res, "id", jid->valuestring);
        cJSON_AddStringToObject(res, "title", (jtitle && cJSON_IsString(jtitle)) ? jtitle->valuestring : "Untitled session");
        cJSON_AddStringToObject(res, "model", S->model_id);
        cJSON_AddNumberToObject(res, "tokens", pos);
        cJSON_AddNumberToObject(res, "resume_ms", resume_ms);
        cJSON_AddItemToObject(res, "messages", (jmsgs && cJSON_IsArray(jmsgs)) ? cJSON_Duplicate(jmsgs, 1) : cJSON_CreateArray());
        char *out = cJSON_PrintUnformatted(res);
        cJSON_Delete(res);
        server_json_leave();
        cJSON_Delete(meta);
        *status = out ? 200 : 500;
        return out;
    }

    if (!strcmp(action, "delete")) {
        cJSON *jid = cJSON_GetObjectItemCaseSensitive(body, "id");
        if (!jid || !cJSON_IsString(jid) || !srv_session_id_valid(jid->valuestring))
            return srv_json_err(status, 400, "Valid session 'id' is required.");
        char sp[1100], jp[1100];
        srv_session_paths(dir, jid->valuestring, sp, sizeof sp, jp, sizeof jp);
        (void)history_unlink(sp);
        (void)history_unlink(jp);

        cJSON *old_arr = srv_session_index_read(dir);
        cJSON *new_arr = cJSON_CreateArray();
        cJSON *it = NULL;
        cJSON_ArrayForEach(it, old_arr) {
            cJSON *eid = cJSON_GetObjectItemCaseSensitive(it, "id");
            if (eid && cJSON_IsString(eid) && strcmp(eid->valuestring, jid->valuestring))
                cJSON_AddItemToArray(new_arr, cJSON_Duplicate(it, 1));
        }
        cJSON_Delete(old_arr);
        (void)srv_session_index_write(dir, new_arr);
        cJSON_Delete(new_arr);

        server_json_enter();
        cJSON *res = cJSON_CreateObject();
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddStringToObject(res, "id", jid->valuestring);
        char *out = cJSON_PrintUnformatted(res);
        cJSON_Delete(res);
        server_json_leave();
        *status = out ? 200 : 500;
        return out;
    }

    return srv_json_err(status, 400, "Unknown session action.");
}

static int convert_dir_exists(const char *path) {
    if (!path || !*path) return 0;
#ifdef _WIN32
    wchar_t w[1100];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, (int)(sizeof w / sizeof w[0]))) return 0;
    DWORD attr = GetFileAttributesW(w);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static uint64_t convert_file_size(const char *path) {
    if (!path || !*path) return 0;
#ifdef _WIN32
    wchar_t w[1100];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, (int)(sizeof w / sizeof w[0]))) return 0;
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExW(w, GetFileExInfoStandard, &fad)) return 0;
    return ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
#else
    struct stat st;
    return stat(path, &st) == 0 ? (uint64_t)st.st_size : 0;
#endif
}

static int convert_parse_quant(const char *s, int *out_type, const char **out_label) {
    if (!s || !*s) return -1;
    char low[16];
    size_t n = strlen(s);
    if (n >= sizeof low) return -1;
    for (size_t i = 0; i <= n; ++i) low[i] = (char)tolower((unsigned char)s[i]);
    if (!strcmp(low, "q4"))  { *out_type = WT_Q4;  if (out_label) *out_label = "q4";  return 0; }
    if (!strcmp(low, "kf4")) { *out_type = WT_KF4; if (out_label) *out_label = "kf4"; return 0; }
    if (!strcmp(low, "iq4nl") || !strcmp(low, "iq4_nl")) {
        *out_type = WT_IQ4NL;
        if (out_label) *out_label = "iq4nl";
        return 0;
    }
    if (!strcmp(low, "q8"))  { *out_type = WT_Q8;  if (out_label) *out_label = "q8";  return 0; }
    if (!strcmp(low, "q3"))  { *out_type = WT_Q3;  if (out_label) *out_label = "q3";  return 0; }
    if (!strcmp(low, "q2") || !strcmp(low, "q2a")) {
        *out_type = WT_Q2A;
        if (out_label) *out_label = "q2";
        return 0;
    }
    if (!strcmp(low, "tq2") || !strcmp(low, "ternary")) {
        *out_type = WT_TQ2;
        if (out_label) *out_label = "tq2";
        return 0;
    }
    if (!strcmp(low, "f32")) { *out_type = WT_F32; if (out_label) *out_label = "f32"; return 0; }
    return -1;
}

static void srv_remove_file_utf8(const char *path) {
    if (!path || !*path) return;
#ifdef _WIN32
    wchar_t w[1100];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, (int)(sizeof w / sizeof w[0])))
        DeleteFileW(w);
#else
    remove(path);
#endif
}

static int srv_rename_utf8(const char *src, const char *dst) {
    if (!src || !*src || !dst || !*dst) return -1;
#ifdef _WIN32
    wchar_t ws[1100], wd[1100];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, src, -1, ws, (int)(sizeof ws / sizeof ws[0])) ||
        !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dst, -1, wd, (int)(sizeof wd / sizeof wd[0])))
        return -1;
    return MoveFileExW(ws, wd, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(src, dst) == 0 ? 0 : -1;
#endif
}

static int srv_ends_with_ci(const char *s, const char *suf) {
    if (!s || !suf) return 0;
    size_t n = strlen(s), m = strlen(suf);
    if (n < m) return 0;
    for (size_t i = 0; i < m; ++i)
        if (tolower((unsigned char)s[n - m + i]) != tolower((unsigned char)suf[i])) return 0;
    return 1;
}

static int srv_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nl = strlen(needle);
    for (; *hay; ++hay) {
        size_t i = 0;
        while (i < nl && hay[i] && tolower((unsigned char)hay[i]) == tolower((unsigned char)needle[i])) ++i;
        if (i == nl) return 1;
    }
    return 0;
}

static void convert_folder_stem(const char *dir, char *out, size_t cap) {
    size_t n = dir ? strlen(dir) : 0;
    while (n > 0 && (dir[n - 1] == '/' || dir[n - 1] == '\\')) --n;
    size_t start = n;
    while (start > 0 && dir[start - 1] != '/' && dir[start - 1] != '\\') --start;
    size_t len = n - start;
    if (len > 5 && srv_ends_with_ci(dir + start, ".gguf") && start + len == n) len -= 5;
    if (len == 0 || (len == 1 && dir[start] == '.') || (len == 2 && dir[start] == '.' && dir[start + 1] == '.')) {
        snprintf(out, cap, "model");
        return;
    }
    if (len >= cap) len = cap - 1;
    memcpy(out, dir + start, len);
    out[len] = 0;
}

static int convert_make_out_path(const char *src_dir, const char *dest_dir, const char *quant_label,
                                 const char *opt_name, char *out, size_t cap) {
    char base[256];
    if (opt_name && *opt_name) {
        if (strchr(opt_name, '/') || strchr(opt_name, '\\') || strstr(opt_name, "..")) return -1;
        snprintf(base, sizeof base, "%s", opt_name);
        size_t bl = strlen(base);
        if (bl < 5 || strcmp(base + bl - 5, ".vklm") != 0)
            snprintf(base + bl, sizeof base - bl, ".vklm");
    } else {
        char stem[220];
        convert_folder_stem(src_dir, stem, sizeof stem);
        snprintf(base, sizeof base, "%s-%s.vklm", stem, quant_label && *quant_label ? quant_label : "q4");
    }
    if (dest_dir && *dest_dir && strcmp(dest_dir, ".") != 0) {
        (void)make_dirs(dest_dir);
        if (convert_dir_exists(dest_dir)) {
            size_t dl = strlen(dest_dir);
            while (dl > 1 && (dest_dir[dl - 1] == '/' || dest_dir[dl - 1] == '\\')) --dl;
            int k = snprintf(out, cap, "%.*s/%s", (int)dl, dest_dir, base);
            return (k > 0 && (size_t)k < cap) ? 0 : -1;
        }
    }
    int k = snprintf(out, cap, "%s", base);
    return (k > 0 && (size_t)k < cap) ? 0 : -1;
}

static int run_convert_cli(int argc, char **argv) {
    Settings s;
    defaults(&s);
    unsigned char unpin[N_OPTS] = {0};
    char cfg_path[1024] = "";
    {
        char dir[1024];
        exe_dir(dir, sizeof dir);
        char exe_new[1100], exe_old[1100];
        snprintf(exe_new, sizeof exe_new, "%svkllm.ini", dir);
        snprintf(exe_old, sizeof exe_old, "%sqwen4pc.ini", dir);
        const char *cands[] = {"vkllm.ini", exe_new, "qwen4pc.ini", exe_old};
        for (size_t i = 0; i < sizeof cands / sizeof *cands; ++i)
            if (file_exists(cands[i])) { snprintf(cfg_path, sizeof cfg_path, "%s", cands[i]); break; }
    }
    if (*cfg_path) (void)load_config(&s, cfg_path, 0, unpin);
    if (!s.models_dir[0]) (void)library_default(s.models_dir, sizeof s.models_dir);

    const char *src_dir = NULL, *out_arg = NULL;
    const char *quant_label = "q4";
    int expert_type = WT_Q4, dense_type = WT_Q4;
    int dense_set = 0, experts_set = 0;
    int repack = 1, threads = s.threads, quiet = s.quiet;
    int hadamard = 0, no_hadamard = 0, hadamard_block = 64;
    uint64_t vram_target_bytes = 0, size_target_bytes = 0;
    const char *imatrix_path = NULL, *dense_imatrix_path = NULL;

    for (int i = 2; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            fputs("usage: vkllm --convert <hf_folder_or_gguf> [out.vklm] [--quant q4|kf4|iq4nl|q3|q2|tq2|q8|f32]\n"
                  "             [--dense q4|kf4|iq4nl|q3|q2|tq2|q8|f32] [--experts q4|kf4|iq4nl|q3|q2|tq2|q8|f32]\n"
                  "             [--vram-target 8G] [--size-target 6.4G] [--imatrix FILE] [--dense-imatrix FILE]\n"
                  "             [--hadamard|--no-hadamard] [--hadamard-block 64|128] [--no-repack] [-t N] [-q]\n", stdout);
            return 0;
        } else if (!strcmp(a, "--quant")) {
            if (i + 1 >= argc) { fputs("error: --quant requires q4, kf4, iq4nl, q3, q2, tq2, q8, or f32\n", stderr); return 1; }
            int wt = WT_Q4;
            const char *lbl = "q4";
            if (convert_parse_quant(argv[++i], &wt, &lbl) != 0) {
                fprintf(stderr, "error: unknown --quant '%s' (use q4, kf4, iq4nl, q3, q2, tq2, q8, or f32)\n", argv[i]);
                return 1;
            }
            quant_label = lbl;
            if (!dense_set) dense_type = wt;
            if (!experts_set) expert_type = wt;
        } else if (!strcmp(a, "--dense")) {
            if (i + 1 >= argc) { fputs("error: --dense requires q4, kf4, iq4nl, q3, q2, tq2, q8, or f32\n", stderr); return 1; }
            const char *lbl = NULL;
            if (convert_parse_quant(argv[++i], &dense_type, &lbl) != 0) {
                fprintf(stderr, "error: unknown --dense '%s' (use q4, kf4, iq4nl, q3, q2, tq2, q8, or f32)\n", argv[i]);
                return 1;
            }
            dense_set = 1;
            if (!experts_set) quant_label = lbl;
        } else if (!strcmp(a, "--experts")) {
            if (i + 1 >= argc) { fputs("error: --experts requires q4, kf4, iq4nl, q3, q2, tq2, q8, or f32\n", stderr); return 1; }
            if (convert_parse_quant(argv[++i], &expert_type, NULL) != 0) {
                fprintf(stderr, "error: unknown --experts '%s' (use q4, kf4, iq4nl, q3, q2, tq2, q8, or f32)\n", argv[i]);
                return 1;
            }
            experts_set = 1;
        } else if (!strcmp(a, "--hadamard")) {
            hadamard = 1; no_hadamard = 0;
        } else if (!strcmp(a, "--no-hadamard")) {
            hadamard = 0; no_hadamard = 1;
        } else if (!strcmp(a, "--vram-target")) {
            if (i + 1 >= argc || vkllm_parse_byte_size(argv[++i], &vram_target_bytes) != 0) {
                fputs("error: --vram-target requires a size like 8G, 6GB, or 500M\n", stderr); return 1;
            }
            quant_label = "auto";
        } else if (!strcmp(a, "--size-target")) {
            if (i + 1 >= argc || vkllm_parse_byte_size(argv[++i], &size_target_bytes) != 0) {
                fputs("error: --size-target requires a size like 6.4G, 450M, or 400000000\n", stderr); return 1;
            }
            quant_label = "auto";
        } else if (!strcmp(a, "--imatrix")) {
            if (i + 1 >= argc) { fputs("error: --imatrix requires a file path\n", stderr); return 1; }
            imatrix_path = argv[++i];
        } else if (!strcmp(a, "--dense-imatrix")) {
            if (i + 1 >= argc) { fputs("error: --dense-imatrix requires a file path\n", stderr); return 1; }
            dense_imatrix_path = argv[++i];
        } else if (!strcmp(a, "--hadamard-block")) {
            if (i + 1 >= argc) { fputs("error: --hadamard-block requires 32, 64, 128, or 256\n", stderr); return 1; }
            hadamard_block = atoi(argv[++i]);
        } else if (!strcmp(a, "--no-repack")) {
            repack = 0;
        } else if (!strcmp(a, "--repack")) {
            repack = 1;
        } else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) {
            if (i + 1 >= argc) { fputs("error: -t requires a thread count\n", stderr); return 1; }
            threads = atoi(argv[++i]);
        } else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) {
            quiet = 1;
        } else if (a[0] == '-') {
            fprintf(stderr, "error: unknown --convert option '%s' (run vkllm --convert --help)\n", a);
            return 1;
        } else if (!src_dir) {
            src_dir = a;
        } else if (!out_arg) {
            out_arg = a;
        } else {
            fprintf(stderr, "error: unexpected argument '%s' (run vkllm --convert --help)\n", a);
            return 1;
        }
    }
    if (!src_dir || !*src_dir) {
        fputs("error: missing Hugging Face folder or .gguf file path.\n"
              "usage: vkllm --convert <hf_folder_or_gguf> [out.vklm] [--quant q4|kf4|q8|f32] [--no-repack] [-t N] [-q]\n", stderr);
        return 1;
    }
    int is_gguf_in = !convert_dir_exists(src_dir) && file_exists(src_dir) &&
                     (model_path_has_gguf_magic(src_dir) || srv_ends_with_ci(src_dir, ".gguf"));
    if (!convert_dir_exists(src_dir) && !is_gguf_in) {
        fprintf(stderr, "error: input not found: '%s'\n"
                        "Pass a local Hugging Face model folder (with config.json + .safetensors) or a .gguf file.\n", src_dir);
        return 1;
    }
    char dest_dir[1024];
    snprintf(dest_dir, sizeof dest_dir, "%s", s.models_dir);
#ifdef _WIN32
    if (!out_arg && dest_dir[0] && !(toupper((unsigned char)dest_dir[0]) == 'C' && dest_dir[1] == ':')) {
        double fg = srv_disk_free_gb(dest_dir);
        if (fg >= 0.0 && fg < 40.0 && srv_disk_free_gb("C:\\") > 100.0)
            snprintf(dest_dir, sizeof dest_dir, "C:\\Models");
    }
#endif
    char out_buf[1100];
    if (out_arg && *out_arg) {
        snprintf(out_buf, sizeof out_buf, "%s", out_arg);
    } else if (convert_make_out_path(src_dir, dest_dir, quant_label, NULL, out_buf, sizeof out_buf) != 0) {
        fputs("error: output path is too long; pass an explicit [out.vklm] path\n", stderr);
        return 1;
    }
    ConvertOptions copt = {
        .src_dir = src_dir,
        .out_path = out_buf,
        .expert_type = expert_type,
        .dense_type = dense_type,
        .repack = repack,
        .threads = threads,
        .quiet = quiet,
        .hadamard = hadamard,
        .hadamard_block = hadamard_block,
        .vram_target_bytes = vram_target_bytes,
        .size_target_bytes = size_target_bytes,
        .imatrix_path = imatrix_path,
        .dense_imatrix_path = dense_imatrix_path,
        .no_hadamard = no_hadamard
    };
    char err[512] = "";
    console_init();
    int conv_rc = is_gguf_in ? vkllm_convert_gguf(&copt, err, sizeof err)
                             : vkllm_convert_safetensors(&copt, err, sizeof err);
    if (conv_rc != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "conversion failed");
        if (!is_gguf_in)
            fprintf(stderr, "Fix: verify '%s' has config.json, tokenizer files, and supported .safetensors weights.\n", src_dir);
        return 1;
    }
    uint64_t bytes = convert_file_size(out_buf);
    double gb = (double)bytes / 1e9;
    printf("Converted %s -> %s (%.2f GB)\n", src_dir, out_buf, gb);
    printf("Run with: vkllm -m \"%s\"\n", out_buf);
    return 0;
}

static int run_requant_cli(int argc, char **argv) {
    RequantOptions ropt = {0};
    ropt.dense_type = WT_Q2A;
    ropt.expert_type = -1;
    ropt.keep_head = 1;
    ropt.hadamard = 1;
    ropt.hadamard_block = 64;
    ropt.repack = 1;
    int dense_set = 0, experts_set = 0, keep_head_set = 0;

    for (int i = 2; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            fputs("usage: vkllm --requant <in.vklm> <out.vklm> [--quant q2|q3|tq2|q4|kf4|q8]\n"
                  "             [--dense q2|q3|tq2|q4|kf4|q8] [--experts q2|q3|tq2|q4|kf4|q8]\n"
                  "             [--vram-target 8G] [--size-target 6.4G] [--imatrix FILE] [--dense-imatrix FILE]\n"
                  "             [--hadamard|--no-hadamard] [--hadamard-block 64|128]\n"
                  "             [--keep-head|--requant-head] [--no-repack] [-t N] [-q]\n", stdout);
            return 0;
        } else if (!strcmp(a, "--quant")) {
            if (i + 1 >= argc) { fputs("error: --quant requires a type\n", stderr); return 1; }
            int wt = WT_Q2A;
            if (convert_parse_quant(argv[++i], &wt, NULL) != 0) {
                fprintf(stderr, "error: unknown --quant '%s'\n", argv[i]); return 1;
            }
            if (!dense_set) ropt.dense_type = wt;
            if (!experts_set) ropt.expert_type = wt;
        } else if (!strcmp(a, "--dense")) {
            if (i + 1 >= argc) { fputs("error: --dense requires a type\n", stderr); return 1; }
            if (convert_parse_quant(argv[++i], &ropt.dense_type, NULL) != 0) {
                fprintf(stderr, "error: unknown --dense '%s'\n", argv[i]); return 1;
            }
            dense_set = 1;
        } else if (!strcmp(a, "--experts")) {
            if (i + 1 >= argc) { fputs("error: --experts requires a type\n", stderr); return 1; }
            if (convert_parse_quant(argv[++i], &ropt.expert_type, NULL) != 0) {
                fprintf(stderr, "error: unknown --experts '%s'\n", argv[i]); return 1;
            }
            experts_set = 1;
        } else if (!strcmp(a, "--hadamard")) { ropt.hadamard = 1; ropt.no_hadamard = 0; }
        else if (!strcmp(a, "--no-hadamard")) { ropt.hadamard = 0; ropt.no_hadamard = 1; }
        else if (!strcmp(a, "--vram-target")) {
            if (i + 1 >= argc || vkllm_parse_byte_size(argv[++i], &ropt.vram_target_bytes) != 0) {
                fputs("error: --vram-target requires a size like 8G, 6GB, or 500M\n", stderr); return 1;
            }
        } else if (!strcmp(a, "--size-target")) {
            if (i + 1 >= argc || vkllm_parse_byte_size(argv[++i], &ropt.size_target_bytes) != 0) {
                fputs("error: --size-target requires a size like 6.4G, 450M, or 400000000\n", stderr); return 1;
            }
        } else if (!strcmp(a, "--hadamard-block")) {
            if (i + 1 >= argc) { fputs("error: --hadamard-block requires 32, 64, 128, or 256\n", stderr); return 1; }
            ropt.hadamard_block = atoi(argv[++i]);
        } else if (!strcmp(a, "--keep-head")) { ropt.keep_head = 1; keep_head_set = 1; }
        else if (!strcmp(a, "--requant-head")) { ropt.keep_head = 0; keep_head_set = 1; }
        else if (!strcmp(a, "--no-repack")) { ropt.repack = 0; }
        else if (!strcmp(a, "--dense-imatrix")) { if (i + 1 < argc) ropt.dense_imatrix = argv[++i]; }
        else if (!strcmp(a, "--imatrix")) { if (i + 1 < argc) ropt.imatrix = argv[++i]; }
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) { if (i + 1 < argc) ropt.threads = atoi(argv[++i]); }
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) { ropt.quiet = 1; }
        else if (a[0] == '-') { fprintf(stderr, "error: unknown --requant option '%s'\n", a); return 1; }
        else if (!ropt.src_path) ropt.src_path = a;
        else if (!ropt.out_path) ropt.out_path = a;
        else { fprintf(stderr, "error: unexpected argument '%s'\n", a); return 1; }
    }
    if (!ropt.src_path || !ropt.out_path) {
        fputs("usage: vkllm --requant <in.vklm> <out.vklm> [--quant q2|q3|tq2|q4|kf4|q8] [--hadamard|--no-hadamard]\n", stderr);
        return 1;
    }
    if ((ropt.vram_target_bytes > 0 || ropt.size_target_bytes > 0) && !keep_head_set)
        ropt.keep_head = 0;
    char err[512] = "";
    console_init();
    if (vkllm_requant_vklm(&ropt, err, sizeof err) != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "requant failed");
        return 1;
    }
    return 0;
}

static int run_slim_moe_cli(int argc, char **argv) {
    SlimMoeOptions sopt = {0};
    sopt.hot_ratio = 0.25f;
    sopt.cold_gu_type = WT_Q2A;
    sopt.cold_dn_type = WT_Q2A;
    sopt.hadamard = 1;
    sopt.hadamard_block = 64;

    for (int i = 2; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            fputs("usage: vkllm --slim-moe <in.vklm> <out.vklm> [--hot-ratio 0.25]\n"
                  "             [--cold-quant q2|tq2|q3|q2_mix|exl3|exl3_3b|exl3_mix] [--hadamard|--no-hadamard]\n"
                  "             [--hadamard-block 64|128] [--ecache FILE] [--imatrix FILE] [-t N] [-q]\n", stdout);
            return 0;
        } else if (!strcmp(a, "--hot-ratio")) {
            if (i + 1 >= argc) { fputs("error: --hot-ratio requires a fraction (e.g. 0.25)\n", stderr); return 1; }
            sopt.hot_ratio = (float)atof(argv[++i]);
        } else if (!strcmp(a, "--cold-quant")) {
            if (i + 1 >= argc) { fputs("error: --cold-quant requires q2, tq2, q3, q2_mix, exl3, exl3_3b, or exl3_mix\n", stderr); return 1; }
            const char *v = argv[++i];
            if (!strcmp(v, "q2_mix") || !strcmp(v, "iq2_mix")) {
                sopt.cold_gu_type = WT_Q2A;
                sopt.cold_dn_type = WT_Q3;
            } else if (!strcmp(v, "exl3") || !strcmp(v, "exl3_2b")) {
                sopt.cold_gu_type = WT_EXL3;
                sopt.cold_dn_type = WT_EXL3;
            } else if (!strcmp(v, "exl3_3b")) {
                sopt.cold_gu_type = -303;
                sopt.cold_dn_type = -303;
            } else if (!strcmp(v, "exl3_mix")) {
                sopt.cold_gu_type = WT_EXL3;
                sopt.cold_dn_type = -303;
            } else {
                int wt = WT_Q2A;
                if (convert_parse_quant(v, &wt, NULL) != 0) {
                    fprintf(stderr, "error: unknown --cold-quant '%s'\n", v); return 1;
                }
                sopt.cold_gu_type = wt;
                sopt.cold_dn_type = wt;
            }
        } else if (!strcmp(a, "--hadamard")) { sopt.hadamard = 1; }
        else if (!strcmp(a, "--no-hadamard")) { sopt.hadamard = 0; }
        else if (!strcmp(a, "--hadamard-block")) {
            if (i + 1 >= argc) { fputs("error: --hadamard-block requires 32, 64, 128, or 256\n", stderr); return 1; }
            sopt.hadamard_block = atoi(argv[++i]);
        } else if (!strcmp(a, "--ecache")) { if (i + 1 < argc) sopt.ecache_path = argv[++i]; }
        else if (!strcmp(a, "--imatrix")) { if (i + 1 < argc) sopt.imatrix_path = argv[++i]; }
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) { if (i + 1 < argc) sopt.threads = atoi(argv[++i]); }
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) { sopt.quiet = 1; }
        else if (a[0] == '-') { fprintf(stderr, "error: unknown --slim-moe option '%s'\n", a); return 1; }
        else if (!sopt.src_path) sopt.src_path = a;
        else if (!sopt.out_path) sopt.out_path = a;
        else { fprintf(stderr, "error: unexpected argument '%s'\n", a); return 1; }
    }
    if (!sopt.src_path || !sopt.out_path) {
        fputs("usage: vkllm --slim-moe <in.vklm> <out.vklm> [--hot-ratio 0.25] [--cold-quant q2|tq2|q3|q2_mix|exl3|exl3_3b|exl3_mix]\n", stderr);
        return 1;
    }
    char err[512] = "";
    console_init();
    if (vkllm_slim_moe_vklm(&sopt, err, sizeof err) != 0) {
        fprintf(stderr, "error: %s\n", err[0] ? err : "slim-moe failed");
        return 1;
    }
    return 0;
}

typedef struct {
    char name[256];
    char label[256];
    uint64_t size;
    int size_known;
    int rank;
    int recommended;
} HfVariant;

typedef struct {
    char name[256];
    uint64_t size;
    int size_known;
} HfStFile;

typedef struct {
    int has_any_st, has_cfg, has_tok, has_tok_cfg, has_chat_jinja, has_chat_json;
    int has_index, has_single;
    int n_shards, all_sizes_known;
    uint64_t total_bytes;
    HfStFile *files;
    int n_files, cap_files;
} HfStInfo;

static void hf_st_info_free(HfStInfo *st) {
    if (!st) return;
    free(st->files);
    memset(st, 0, sizeof *st);
}

static int hf_is_st_token(const char *s) {
    return s && (!strcmp(s, "__safetensors__") ||
                 !strcmp(s, "__safetensors__:q4") ||
                 !strcmp(s, "__safetensors__:kf4") ||
                 !strcmp(s, "__safetensors__:q8") ||
                 !strcmp(s, "__safetensors__:q3") ||
                 !strcmp(s, "__safetensors__:q2") ||
                 !strcmp(s, "__safetensors__:f32"));
}

static int hf_str_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static char *srv_slurp_utf8(const char *path, size_t max_bytes, size_t *out_len) {
    if (out_len) *out_len = 0;
    MappedFile mf;
    memset(&mf, 0, sizeof mf);
    if (map_file(path, &mf) != 0) return NULL;
    if (mf.size == 0 || mf.size > max_bytes) {
        unmap_file(&mf);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)mf.size + 1);
    if (buf) {
        memcpy(buf, mf.base, (size_t)mf.size);
        buf[mf.size] = 0;
        if (out_len) *out_len = (size_t)mf.size;
    }
    unmap_file(&mf);
    return buf;
}

static int srv_make_stage_dir(const char *dest_dir, const char *clean_repo, char *out, size_t cap) {
    if (!dest_dir || !*dest_dir || !clean_repo || !*clean_repo) return -1;
    size_t dl = strlen(dest_dir);
    while (dl > 1 && (dest_dir[dl - 1] == '/' || dest_dir[dl - 1] == '\\')) --dl;
    char slug[84];
    size_t sl = 0;
    for (const char *p = clean_repo; *p && sl < 80; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '.' || c == '-' || c == '_') slug[sl++] = (char)c;
        else slug[sl++] = '_';
    }
    slug[sl] = 0;
    if (sl == 0) snprintf(slug, sizeof slug, "repo");
    int k = snprintf(out, cap, "%.*s/.vkllm_st_%s", (int)dl, dest_dir, slug);
    return (k > 0 && (size_t)k < cap) ? 0 : -1;
}

static void srv_cleanup_stage_dir(const char *stage_dir) {
    if (!stage_dir || !*stage_dir || strstr(stage_dir, "..")) return;
    if (!strstr(stage_dir, "/.vkllm_st_") && !strstr(stage_dir, "\\.vkllm_st_")) return;
#ifdef _WIN32
    wchar_t wdir[1200];
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, stage_dir, -1, wdir, (int)(sizeof wdir / sizeof wdir[0]));
    if (n <= 0 || n >= 1190) return;
    wchar_t pat[1208];
    swprintf(pat, sizeof pat / sizeof pat[0], L"%ls\\*", wdir);
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            wchar_t wp[1500];
            if (swprintf(wp, sizeof wp / sizeof wp[0], L"%ls\\%ls", wdir, fd.cFileName) > 0) {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY)
                    SetFileAttributesW(wp, FILE_ATTRIBUTE_NORMAL);
                DeleteFileW(wp);
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(wdir);
#else
    DIR *d = opendir(stage_dir);
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char fp[1500];
            if (snprintf(fp, sizeof fp, "%s/%s", stage_dir, e->d_name) < (int)sizeof fp)
                unlink(fp);
        }
        closedir(d);
    }
    rmdir(stage_dir);
#endif
}

static int hf_name_safe(const char *s, int allow_slash) {
    if (!s || !*s || *s == '.' || *s == '-' || *s == '/') return 0;
    if (strstr(s, "..") || strstr(s, "//") || strchr(s, '\\')) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p < 32 || *p == 127 || strchr(":*?\"<>|[] \t\r\n", *p)) return 0;
        if (!allow_slash && *p == '/') return 0;
    }
    return 1;
}

static int hf_parse_repo_spec(const char *raw, char *repo_out, size_t rcap,
                              char *file_out, size_t fcap) {
    if (!raw || !*raw || strlen(raw) > 512) return -1;
    char buf[520];
    while (*raw && isspace((unsigned char)*raw)) ++raw;
    size_t len = strlen(raw);
    while (len > 0 && isspace((unsigned char)raw[len - 1])) --len;
    if (!len || len >= sizeof buf) return -1;
    memcpy(buf, raw, len); buf[len] = 0;

    char *p = buf;
    static const char *const pres[] = {
        "https://huggingface.co/", "http://huggingface.co/",
        "https://hf.co/", "http://hf.co/", "hf.co/", "hf://", NULL
    };
    for (int i = 0; pres[i]; ++i) {
        size_t pl = strlen(pres[i]);
        if (!strncmp(p, pres[i], pl)) { p += pl; break; }
    }
    while (*p == '/') ++p;
    size_t plen = strlen(p);
    while (plen > 0 && p[plen - 1] == '/') p[--plen] = 0;

    file_out[0] = 0;
    char *qmark = strchr(p, '?');
    if (qmark) *qmark = 0;
    char *blob = strstr(p, "/blob/");
    char *rslv = strstr(p, "/resolve/");
    char *tree = strstr(p, "/tree/");
    if (blob || rslv) {
        char *cut = blob ? blob : rslv;
        const char *after = cut + (blob ? 6 : 9);
        const char *slash = strchr(after, '/');
        if (slash && slash[1]) snprintf(file_out, fcap, "%s", slash + 1);
        *cut = 0;
    } else if (tree) {
        *tree = 0;
    } else {
        char *colon = strchr(p, ':');
        if (colon) {
            *colon = 0;
            if (!colon[1]) return -1;
            snprintf(file_out, fcap, "%s", colon + 1);
        }
    }
    char *sl = strchr(p, '/');
    if (!sl || strchr(sl + 1, '/')) return -1;
    *sl = 0;
    int ok = hf_name_safe(p, 0) && hf_name_safe(sl + 1, 0);
    *sl = '/';
    if (!ok || strlen(p) >= rcap) return -1;
    snprintf(repo_out, rcap, "%s", p);
    if (file_out[0] && !hf_name_safe(file_out, 1)) return -1;
    return 0;
}

static int hf_is_multi_shard_gguf(const char *name) {
    const char *of = strstr(name, "-of-");
    if (!of || of - name < 6) return 0;
    const char *tot = of + 4;
    if (!isdigit((unsigned char)*tot)) return 0;
    long y = strtol(tot, NULL, 10);
    return y > 1;
}

static int hf_gguf_supported_name(const char *name) {
    if (!srv_ends_with_ci(name, ".gguf")) return 0;
    if (srv_contains_ci(name, "imatrix") || srv_contains_ci(name, "mmproj") || srv_contains_ci(name, "vocab")) return 0;
    if (hf_is_multi_shard_gguf(name)) return 0;
    if (srv_contains_ci(name, "TQ1_") || srv_contains_ci(name, "TQ2_") ||
        srv_contains_ci(name, "IQ1_") || srv_contains_ci(name, "IQ2_") || srv_contains_ci(name, "IQ3_")) return 0;
    return 1;
}

static int hf_variant_rank(const char *name) {
    if (srv_ends_with_ci(name, ".vklm") || srv_ends_with_ci(name, ".q4pc")) {
        if (srv_contains_ci(name, "q4")) return 10;
        if (srv_contains_ci(name, "kf4")) return 12;
        if (srv_contains_ci(name, "q8")) return 15;
        return 18;
    }
    int is_ud = srv_contains_ci(name, "UD-");
    if (srv_contains_ci(name, "Q4_K_M")) return is_ud ? 23 : 20;
    if (srv_contains_ci(name, "Q4_K_XL")) return 22;
    if (srv_contains_ci(name, "Q4_K_S")) return 26;
    if (srv_contains_ci(name, "IQ4_NL")) return 28;
    if (srv_contains_ci(name, "IQ4_XS")) return 30;
    if (srv_contains_ci(name, "Q4_0")) return 32;
    if (srv_contains_ci(name, "Q5_K_M")) return is_ud ? 37 : 35;
    if (srv_contains_ci(name, "Q5_K_XL")) return 36;
    if (srv_contains_ci(name, "Q6_K")) return is_ud ? 42 : 40;
    if (srv_contains_ci(name, "Q8_0") || srv_contains_ci(name, "Q8_K")) return 45;
    if (srv_contains_ci(name, "Q3_K_M") || srv_contains_ci(name, "Q3_K_XL")) return 55;
    if (srv_contains_ci(name, "Q2_K")) return 65;
    return 80;
}

static int hf_variant_cmp(const void *a, const void *b) {
    const HfVariant *x = (const HfVariant *)a, *y = (const HfVariant *)b;
    if (x->rank != y->rank) return x->rank < y->rank ? -1 : 1;
    return strcmp(x->name, y->name);
}

static int hf_run_proc(const char *const *argv, int forward, char **out, size_t *out_len,
                       int timeout_ms, int *exit_code) {
    char perr[200] = "";
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    if (exit_code) *exit_code = -1;
    Proc *p = proc_start(argv, NULL, NULL, forward, NULL, 0, perr, sizeof perr);
    if (!p) return -1;
    char *buf = NULL, tmp[4096];
    size_t len = 0, cap = 0;
    const size_t max_bytes = 4u * 1024u * 1024u;
    int rc = 0;
    double t0 = now_sec();
    for (;;) {
        int n = proc_read(p, tmp, sizeof tmp, 200);
        if (n < 0) break;
        if (n > 0 && forward) { fwrite(tmp, 1, (size_t)n, stderr); fflush(stderr); }
        else if (n > 0 && out) {
            if ((size_t)n > max_bytes - len) { rc = -2; break; }
            if (len + (size_t)n + 1 > cap) {
                size_t nc = cap ? cap * 2 : 16384;
                if (nc < len + (size_t)n + 1) nc = len + (size_t)n + 1;
                if (nc > max_bytes + 1) nc = max_bytes + 1;
                char *nb = (char *)realloc(buf, nc);
                if (!nb) { rc = -3; break; }
                buf = nb; cap = nc;
            }
            memcpy(buf + len, tmp, (size_t)n);
            len += (size_t)n;
            buf[len] = 0;
        }
        if (timeout_ms > 0 && (now_sec() - t0) * 1000.0 > timeout_ms) { rc = -4; break; }
    }
    if (rc != 0) proc_kill(p);
    int code = -1;
    if (!proc_wait(p, 15000, &code) && rc == 0) rc = -5;
    proc_free(p);
    if (exit_code) *exit_code = code;
    if (rc == 0 && out) { *out = buf; if (out_len) *out_len = len; }
    else free(buf);
    return rc;
}

static void hf_endpoint(char out[200]) {
    const char *ep = getenv("HF_ENDPOINT");
    if (!ep || !*ep) ep = "https://huggingface.co";
    snprintf(out, 200, "%s", ep);
    size_t n = strlen(out);
    while (n > 0 && out[n - 1] == '/') out[--n] = 0;
}

static int hf_fetch_variants(const char *repo, HfVariant **out_vars, int *out_n,
                             HfStInfo *out_st, int *out_gated, char *err, size_t err_cap) {
    *out_vars = NULL; *out_n = 0; *out_gated = 0;
    if (out_st) memset(out_st, 0, sizeof *out_st);
    char ep[200], url[640];
    hf_endpoint(ep);
    snprintf(url, sizeof url, "%s/api/models/%s?blobs=true", ep, repo);
    const char *argv[] = { "curl", "-sS", "-L", "--fail", "--max-time", "30", url, NULL };
    char *json = NULL; size_t jlen = 0; int code = -1;
    int prc = hf_run_proc(argv, 0, &json, &jlen, 40000, &code);
    if (prc != 0 || code != 0 || !json || !jlen) {
        free(json);
        snprintf(err, err_cap, "Could not fetch '%s' from HuggingFace. Check the repository name, network connection, and that curl is installed.", repo);
        return -1;
    }
    server_json_enter();
    cJSON *root = cJSON_ParseWithLength(json, jlen);
    free(json);
    if (!root || !cJSON_IsObject(root)) {
        cJSON_Delete(root); server_json_leave();
        snprintf(err, err_cap, "Invalid JSON returned by HuggingFace API for '%s'.", repo);
        return -1;
    }
    const cJSON *jg = cJSON_GetObjectItemCaseSensitive(root, "gated");
    if (cJSON_IsTrue(jg) || (cJSON_IsString(jg) && jg->valuestring && jg->valuestring[0])) *out_gated = 1;
    const cJSON *sibs = cJSON_GetObjectItemCaseSensitive(root, "siblings");
    int cap = 64, nv = 0;
    HfVariant *vars = (HfVariant *)calloc((size_t)cap, sizeof(HfVariant));
    if (!vars) { cJSON_Delete(root); server_json_leave(); snprintf(err, err_cap, "Out of memory listing repository files."); return -1; }
    for (const cJSON *s = cJSON_IsArray(sibs) ? sibs->child : NULL; s; s = s->next) {
        const cJSON *rn = cJSON_GetObjectItemCaseSensitive(s, "rfilename");
        if (!cJSON_IsString(rn) || !rn->valuestring || !rn->valuestring[0]) continue;
        const char *nm = rn->valuestring;
        const cJSON *sz = cJSON_GetObjectItemCaseSensitive(s, "size");
        uint64_t fsz = 0;
        int fsz_ok = 0;
        if (cJSON_IsNumber(sz) && sz->valuedouble > 0 && sz->valuedouble < 9007199254740992.0) {
            fsz = (uint64_t)sz->valuedouble;
            fsz_ok = 1;
        }
        if (out_st) {
            if (!strcmp(nm, "config.json")) out_st->has_cfg = 1;
            else if (!strcmp(nm, "tokenizer.json")) out_st->has_tok = 1;
            else if (!strcmp(nm, "tokenizer_config.json")) out_st->has_tok_cfg = 1;
            else if (!strcmp(nm, "chat_template.jinja")) out_st->has_chat_jinja = 1;
            else if (!strcmp(nm, "chat_template.json")) out_st->has_chat_json = 1;
            else if (!strcmp(nm, "model.safetensors.index.json")) { out_st->has_index = 1; out_st->has_any_st = 1; }
            else if (!strcmp(nm, "model.safetensors")) { out_st->has_single = 1; out_st->has_any_st = 1; }
            if (srv_ends_with_ci(nm, ".safetensors")) {
                out_st->has_any_st = 1;
                if (!strchr(nm, '/') && hf_name_safe(nm, 0) && strlen(nm) < 255) {
                    if (out_st->n_files == out_st->cap_files) {
                        int nc = out_st->cap_files ? out_st->cap_files * 2 : 32;
                        HfStFile *nf = (HfStFile *)realloc(out_st->files, (size_t)nc * sizeof(HfStFile));
                        if (nf) { out_st->files = nf; out_st->cap_files = nc; }
                    }
                    if (out_st->n_files < out_st->cap_files) {
                        HfStFile *sf = &out_st->files[out_st->n_files++];
                        memset(sf, 0, sizeof *sf);
                        snprintf(sf->name, sizeof sf->name, "%s", nm);
                        sf->size = fsz;
                        sf->size_known = fsz_ok;
                    }
                }
            }
        }
        int is_vklm = srv_ends_with_ci(nm, ".vklm") || srv_ends_with_ci(nm, ".q4pc");
        int is_gguf = hf_gguf_supported_name(nm);
        int is_dflash = srv_is_dflash_file(nm);
        if (!is_vklm && !is_gguf && !is_dflash) continue;
        if (!hf_name_safe(nm, 1) || strlen(nm) >= 255) continue;
        if (nv == cap) {
            cap *= 2;
            HfVariant *nv2 = (HfVariant *)realloc(vars, (size_t)cap * sizeof(HfVariant));
            if (!nv2) break;
            vars = nv2;
        }
        HfVariant *v = &vars[nv++];
        memset(v, 0, sizeof *v);
        snprintf(v->name, sizeof v->name, "%s", nm);
        v->size = fsz;
        v->size_known = fsz_ok;
        v->rank = is_dflash ? 75 : hf_variant_rank(nm);
    }
    cJSON_Delete(root);
    server_json_leave();

    if (out_st && (out_st->has_index || out_st->has_single)) {
        if (out_st->has_index) {
            int nm_pref = 0, nm_all = 0, known_pref = 1, known_all = 1;
            uint64_t bytes_pref = 0, bytes_all = 0;
            for (int i = 0; i < out_st->n_files; ++i) {
                const char *fn = out_st->files[i].name;
                if (!strncmp(fn, "consolidated", 12) || srv_contains_ci(fn, "adapter_model")) continue;
                nm_all++;
                if (out_st->files[i].size_known) bytes_all += out_st->files[i].size;
                else known_all = 0;
                if (!strncmp(fn, "model-", 6)) {
                    nm_pref++;
                    if (out_st->files[i].size_known) bytes_pref += out_st->files[i].size;
                    else known_pref = 0;
                }
            }
            if (nm_pref > 0) {
                out_st->n_shards = nm_pref;
                out_st->total_bytes = bytes_pref;
                out_st->all_sizes_known = known_pref && bytes_pref > 0;
            } else {
                out_st->n_shards = nm_all;
                out_st->total_bytes = bytes_all;
                out_st->all_sizes_known = known_all && bytes_all > 0;
            }
        } else if (out_st->has_single) {
            out_st->n_shards = 1;
            for (int i = 0; i < out_st->n_files; ++i) {
                if (!strcmp(out_st->files[i].name, "model.safetensors")) {
                    out_st->total_bytes = out_st->files[i].size;
                    out_st->all_sizes_known = out_st->files[i].size_known && out_st->files[i].size > 0;
                    break;
                }
            }
        }
        if (out_st->has_cfg && out_st->has_tok && out_st->n_shards > 0) {
            static const struct { const char *tok; const char *title; double ratio; int rank; } st_tiers[5] = {
                { "__safetensors__:q4",  "Fast Q4",                   0.285, 90 },
                { "__safetensors__:kf4", "Balanced KF4 (LUT)",        0.285, 91 },
                { "__safetensors__:q3",  "Compact Q3 + Hadamard",     0.220, 92 },
                { "__safetensors__:q2",  "Ultra-Compact Q2 + Hadamard", 0.175, 93 },
                { "__safetensors__:q8",  "Exact Q8",                  0.530, 94 }
            };
            if (nv + 5 > cap) {
                int nc = cap + 8;
                HfVariant *nv2 = (HfVariant *)realloc(vars, (size_t)nc * sizeof(HfVariant));
                if (nv2) { vars = nv2; cap = nc; }
            }
            double dl_gb = (double)out_st->total_bytes / 1e9;
            for (int t = 0; t < 5 && nv < cap; ++t) {
                HfVariant *v = &vars[nv++];
                memset(v, 0, sizeof *v);
                snprintf(v->name, sizeof v->name, "%s", st_tiers[t].tok);
                if (out_st->total_bytes > 0) {
                    double est_gb = dl_gb * st_tiers[t].ratio;
                    if (est_gb < 0.1) est_gb = 0.1;
                    snprintf(v->label, sizeof v->label,
                             "Safetensors -> Native .vklm \xC2\xB7 %s (~%.1f GB final \xC2\xB7 %.2f GB download)",
                             st_tiers[t].title, est_gb, dl_gb);
                } else {
                    snprintf(v->label, sizeof v->label,
                             "Safetensors -> Native .vklm \xC2\xB7 %s", st_tiers[t].title);
                }
                v->size = out_st->total_bytes;
                v->size_known = out_st->all_sizes_known;
                v->rank = st_tiers[t].rank;
            }
        }
    }

    if (nv > 1) qsort(vars, (size_t)nv, sizeof(HfVariant), hf_variant_cmp);
    if (nv > 0) vars[0].recommended = 1;
    *out_vars = vars;
    *out_n = nv;
    return 0;
}

static int srv_emit_progress(const ImportSink *sink, const char *stage, const char *file,
                             double pct, double done_gb, double total_gb,
                             double mbps, double eta_s, const char *detail) {
    if (!sink) return 0;
    if (sink->cancelled && sink->cancelled(sink->u)) return -1;
    if (!sink->event) return 0;
    server_json_enter();
    cJSON *ev = cJSON_CreateObject();
    if (ev) {
        cJSON_AddStringToObject(ev, "type", "progress");
        if (stage && *stage) cJSON_AddStringToObject(ev, "stage", stage);
        if (file && *file) cJSON_AddStringToObject(ev, "file", file);
        if (pct >= 0.0) {
            double cp = pct > 100.0 ? 100.0 : pct;
            cJSON_AddNumberToObject(ev, "pct", floor(cp * 10.0 + 0.5) / 10.0);
        }
        if (done_gb >= 0.0)
            cJSON_AddNumberToObject(ev, "done_gb", floor(done_gb * 100.0 + 0.5) / 100.0);
        if (total_gb > 0.0)
            cJSON_AddNumberToObject(ev, "total_gb", floor(total_gb * 100.0 + 0.5) / 100.0);
        if (mbps >= 0.0)
            cJSON_AddNumberToObject(ev, "mbps", floor(mbps * 100.0 + 0.5) / 100.0);
        if (eta_s >= 0.0)
            cJSON_AddNumberToObject(ev, "eta_s", floor(eta_s + 0.5));
        if (detail && *detail) cJSON_AddStringToObject(ev, "detail", detail);
    }
    char *js = ev ? cJSON_PrintUnformatted(ev) : NULL;
    cJSON_Delete(ev);
    server_json_leave();
    if (!js) return 0;
    int rc = sink->event(sink->u, js);
    free(js);
    return rc;
}

typedef struct {
    const ImportSink *sink;
    const char *file;
} SrvConvProgCtx;

static int srv_conv_progress_cb(void *user, double pct, uint64_t written_bytes,
                                const char *detail, double eta_s) {
    SrvConvProgCtx *ctx = (SrvConvProgCtx *)user;
    if (!ctx || !ctx->sink) return 0;
    double done_gb = written_bytes > 0 ? ((double)written_bytes / 1e9) : -1.0;
    return srv_emit_progress(ctx->sink, "convert", ctx->file, pct, done_gb, -1.0, -1.0, eta_s, detail);
}

static int srv_lab_progress_cb(void *user, const char *stage, double pct, const char *detail) {
    SrvConvProgCtx *ctx = (SrvConvProgCtx *)user;
    if (!ctx || !ctx->sink) return 0;
    return srv_emit_progress(ctx->sink, stage ? stage : "lab", ctx->file, pct, -1.0, -1.0, -1.0, -1.0, detail);
}

static void srv_sanitize_filename(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (isalnum(c) || c == '-' || c == '_' || c == '.') dst[j++] = (char)c;
        else if (c == ' ') dst[j++] = '-';
    }
    while (j > 0 && dst[j - 1] == '.') j--;
    dst[j] = 0;
    if (!dst[0] && cap > 4) snprintf(dst, cap, "lab");
}

static int hf_download_with_progress(const char *url, const char *part_path, const char *label,
                                     uint64_t file_expected_bytes, int file_size_known,
                                     uint64_t base_done_bytes, uint64_t grand_total_bytes, int grand_size_known,
                                     double *io_ema_bps, const ImportSink *sink, int *out_cancelled) {
    (void)file_expected_bytes;
    (void)file_size_known;
    if (out_cancelled) *out_cancelled = 0;
    const char *dl_argv[] = { "curl", "-fL", "--retry", "2", "-o", part_path, url, NULL };
    char perr[200] = "";
    Proc *p = proc_start(dl_argv, NULL, NULL, 1, NULL, 0, perr, sizeof perr);
    if (!p) return -1;

    double total_gb = (grand_size_known && grand_total_bytes > 0) ? ((double)grand_total_bytes / 1e9) : -1.0;
    double ema_bps = io_ema_bps ? *io_ema_bps : 0.0;
    double init_pct = (grand_size_known && grand_total_bytes > 0)
        ? (100.0 * (double)base_done_bytes / (double)grand_total_bytes) : -1.0;
    if (init_pct > 100.0) init_pct = 100.0;
    double init_eta = (grand_size_known && grand_total_bytes > base_done_bytes && ema_bps > 1024.0)
        ? ((double)(grand_total_bytes - base_done_bytes) / ema_bps) : -1.0;
    (void)srv_emit_progress(sink, "download", label, init_pct,
                            (double)base_done_bytes / 1e9, total_gb,
                            ema_bps / 1e6, init_eta, base_done_bytes ? NULL : "Connecting...");

    char tmp[4096];
    double t_last = now_sec();
    uint64_t last_bytes = 0;
    int cancelled = 0;

    for (;;) {
        if (sink && sink->cancelled && sink->cancelled(sink->u)) {
            cancelled = 1;
            break;
        }
        int n = proc_read(p, tmp, sizeof tmp, 200);
        if (n < 0) break;
        if (n > 0) { fwrite(tmp, 1, (size_t)n, stderr); fflush(stderr); }

        double now = now_sec();
        if (now - t_last >= 0.35) {
            uint64_t cur = convert_file_size(part_path);
            double dt = now - t_last;
            if (cur >= last_bytes && dt > 0.05) {
                double inst_bps = (double)(cur - last_bytes) / dt;
                if (ema_bps <= 0.0) ema_bps = inst_bps;
                else ema_bps = 0.25 * inst_bps + 0.75 * ema_bps;
            } else if (cur < last_bytes) {
                ema_bps = 0.0;
            }
            last_bytes = cur;
            t_last = now;

            uint64_t agg = base_done_bytes + cur;
            double done_gb = (double)agg / 1e9;
            double mbps = ema_bps / 1e6;
            double pct = -1.0, eta_s = -1.0;
            if (grand_size_known && grand_total_bytes > 0) {
                pct = 100.0 * (double)agg / (double)grand_total_bytes;
                if (pct > 100.0) pct = 100.0;
                if (ema_bps > 1024.0 && agg < grand_total_bytes)
                    eta_s = (double)(grand_total_bytes - agg) / ema_bps;
                else if (agg >= grand_total_bytes)
                    eta_s = 0.0;
            }
            if (srv_emit_progress(sink, "download", label, pct, done_gb, total_gb, mbps, eta_s, NULL) != 0) {
                cancelled = 1;
                break;
            }
        }
    }

    if (cancelled) proc_kill(p);
    int code = -1;
    int waited = proc_wait(p, 15000, &code);
    proc_free(p);
    if (io_ema_bps) *io_ema_bps = ema_bps;

    if (cancelled) {
        if (out_cancelled) *out_cancelled = 1;
        return -2;
    }
    if (!waited || code != 0) return -1;
    uint64_t fin = convert_file_size(part_path);
    uint64_t agg_fin = base_done_bytes + fin;
    double fin_pct = (grand_size_known && grand_total_bytes > 0)
        ? (100.0 * (double)agg_fin / (double)grand_total_bytes) : 100.0;
    if (fin_pct > 100.0) fin_pct = 100.0;
    double fin_eta = (grand_size_known && grand_total_bytes > agg_fin && ema_bps > 1024.0)
        ? ((double)(grand_total_bytes - agg_fin) / ema_bps) : 0.0;
    (void)srv_emit_progress(sink, "download", label, fin_pct, (double)agg_fin / 1e9,
                            total_gb > 0.0 ? total_gb : (double)agg_fin / 1e9,
                            ema_bps / 1e6, fin_eta, NULL);
    return 0;
}

static int hf_download_small_file(const char *ep, const char *clean_repo, const char *rfile,
                                  const char *stage_dir, const ImportSink *sink, int *out_cancelled) {
    if (out_cancelled) *out_cancelled = 0;
    if (sink && sink->cancelled && sink->cancelled(sink->u)) {
        if (out_cancelled) *out_cancelled = 1;
        return -2;
    }
    char url[1024], dst[1400], part[1420];
    if (snprintf(url, sizeof url, "%s/%s/resolve/main/%s", ep, clean_repo, rfile) >= (int)sizeof url ||
        snprintf(dst, sizeof dst, "%s/%s", stage_dir, rfile) >= (int)sizeof dst ||
        snprintf(part, sizeof part, "%s.part", dst) >= (int)sizeof part)
        return -1;
    const char *argv[] = { "curl", "-fL", "-sS", "--retry", "2", "--max-time", "120", "-o", part, url, NULL };
    char perr[200] = "";
    Proc *p = proc_start(argv, NULL, NULL, 1, NULL, 0, perr, sizeof perr);
    if (!p) return -1;
    char tmp[1024];
    int cancelled = 0;
    for (;;) {
        if (sink && sink->cancelled && sink->cancelled(sink->u)) { cancelled = 1; break; }
        int n = proc_read(p, tmp, sizeof tmp, 200);
        if (n < 0) break;
    }
    if (cancelled) proc_kill(p);
    int code = -1;
    int waited = proc_wait(p, 15000, &code);
    proc_free(p);
    if (cancelled) {
        srv_remove_file_utf8(part);
        if (out_cancelled) *out_cancelled = 1;
        return -2;
    }
    if (!waited || code != 0 || convert_file_size(part) == 0) {
        srv_remove_file_utf8(part);
        return -1;
    }
    if (srv_rename_utf8(part, dst) != 0) {
        srv_remove_file_utf8(part);
        return -1;
    }
    return 0;
}

static char *srv_pull_hf_safetensors(Srv *S, const char *clean_repo, const char *target_remote,
                                     const char *dest_dir, const HfStInfo *st, int gated,
                                     const ImportSink *sink, int *status) {
    int wt = WT_Q4;
    const char *qlabel = "q4";
    const char *qspec = strchr(target_remote, ':');
    if (qspec && qspec[1]) {
        if (convert_parse_quant(qspec + 1, &wt, &qlabel) != 0)
            return srv_json_err(status, 400, "Invalid quantization tier: use q4, kf4, q8, q3, q2, or f32.");
    }
    int use_had = (wt == WT_Q2A || wt == WT_Q3);
    char qtag[32];
    snprintf(qtag, sizeof qtag, "%s%s", qlabel, use_had ? "-had" : "");
    const char *repo_leaf = strrchr(clean_repo, '/');
    repo_leaf = (repo_leaf && repo_leaf[1]) ? repo_leaf + 1 : clean_repo;

    char vklm_path[1100];
    if (convert_make_out_path(repo_leaf, dest_dir, qtag, NULL, vklm_path, sizeof vklm_path) != 0)
        return srv_json_err(status, 400, "Invalid or overly long output filename.");
    const char *vklm_leaf = strrchr(vklm_path, '/');
    const char *vklm_leaf2 = strrchr(vklm_path, '\\');
    if (vklm_leaf2 && (!vklm_leaf || vklm_leaf2 > vklm_leaf)) vklm_leaf = vklm_leaf2;
    vklm_leaf = vklm_leaf ? vklm_leaf + 1 : vklm_path;

    if (make_dirs(dest_dir) != 0)
        return srv_json_err(status, 500, "Cannot create destination folder. Check 'Save to folder' path and permissions.");

    double ratio = (wt == WT_F32) ? 2.05 : (wt == WT_Q8) ? 0.58 : (wt == WT_Q2A) ? 0.20 : (wt == WT_Q3) ? 0.25 : 0.34;
    double free_gb = srv_disk_free_gb(dest_dir);
    if (free_gb >= 0.0 && st->total_bytes > 0) {
        double dl_gb = (double)st->total_bytes / 1e9;
        double need_gb = dl_gb * (1.0 + ratio) + 1.0;
        if (free_gb < need_gb) {
            char derr[384];
            snprintf(derr, sizeof derr,
                     "Not enough free disk space in %.160s (%.1f GB free, need ~%.1f GB to download + convert). Change 'Save to folder' to C:\\Models.",
                     dest_dir, free_gb, need_gb);
            return srv_json_err(status, 400, derr);
        }
    }

    char stage_dir[1120];
    if (srv_make_stage_dir(dest_dir, clean_repo, stage_dir, sizeof stage_dir) != 0)
        return srv_json_err(status, 500, "Staging folder path is too long.");
    srv_cleanup_stage_dir(stage_dir);
    if (make_dirs(stage_dir) != 0)
        return srv_json_err(status, 500, "Cannot create temporary staging folder inside destination directory.");

    char ep[200];
    hf_endpoint(ep);
    double est_total_gb = st->total_bytes > 0 ? ((double)st->total_bytes / 1e9) : -1.0;
    if (srv_emit_progress(sink, "download", repo_leaf, 0.0, 0.0, est_total_gb, 0.0, -1.0,
                          "Fetching config.json & tokenizer...") != 0) {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 499, "Cancelled.");
    }

    int cancelled = 0;
    if (hf_download_small_file(ep, clean_repo, "config.json", stage_dir, sink, &cancelled) != 0) {
        srv_cleanup_stage_dir(stage_dir);
        if (cancelled) return srv_json_err(status, 499, "Cancelled.");
        return srv_json_err(status, 502, gated ?
            "Could not download config.json (this repository may be gated on HuggingFace)." :
            "Could not download config.json from HuggingFace.");
    }
    char cfg_path[1400];
    snprintf(cfg_path, sizeof cfg_path, "%s/config.json", stage_dir);
    size_t cfg_len = 0;
    char *cfg_txt = srv_slurp_utf8(cfg_path, 32u * 1024u * 1024u, &cfg_len);
    if (!cfg_txt) {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 500, "Failed to read downloaded config.json.");
    }
    char perr[512] = "";
    server_json_enter();
    int prc = vkllm_preflight_safetensors_json(cfg_txt, cfg_len, perr, sizeof perr);
    server_json_leave();
    free(cfg_txt);
    if (prc != 0) {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 400, perr[0] ? perr : "Unsupported HuggingFace model architecture.");
    }

    if (hf_download_small_file(ep, clean_repo, "tokenizer.json", stage_dir, sink, &cancelled) != 0) {
        srv_cleanup_stage_dir(stage_dir);
        if (cancelled) return srv_json_err(status, 499, "Cancelled.");
        return srv_json_err(status, 502, "Could not download tokenizer.json from HuggingFace.");
    }
    if (st->has_tok_cfg) {
        int rc_opt = hf_download_small_file(ep, clean_repo, "tokenizer_config.json", stage_dir, sink, &cancelled);
        if (rc_opt == -2 || cancelled) { srv_cleanup_stage_dir(stage_dir); return srv_json_err(status, 499, "Cancelled."); }
    }
    if (st->has_chat_jinja) {
        int rc_opt = hf_download_small_file(ep, clean_repo, "chat_template.jinja", stage_dir, sink, &cancelled);
        if (rc_opt == -2 || cancelled) { srv_cleanup_stage_dir(stage_dir); return srv_json_err(status, 499, "Cancelled."); }
    }
    if (st->has_chat_json) {
        int rc_opt = hf_download_small_file(ep, clean_repo, "chat_template.json", stage_dir, sink, &cancelled);
        if (rc_opt == -2 || cancelled) { srv_cleanup_stage_dir(stage_dir); return srv_json_err(status, 499, "Cancelled."); }
    }

    char **shards = NULL;
    int n_shards = 0, cap_shards = 0;
    if (st->has_index) {
        if (hf_download_small_file(ep, clean_repo, "model.safetensors.index.json", stage_dir, sink, &cancelled) != 0) {
            srv_cleanup_stage_dir(stage_dir);
            if (cancelled) return srv_json_err(status, 499, "Cancelled.");
            return srv_json_err(status, 502, "Could not download model.safetensors.index.json from HuggingFace.");
        }
        char idx_path[1400];
        snprintf(idx_path, sizeof idx_path, "%s/model.safetensors.index.json", stage_dir);
        size_t ilen = 0;
        char *itxt = srv_slurp_utf8(idx_path, 64u * 1024u * 1024u, &ilen);
        if (!itxt) {
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 500, "Failed to read model.safetensors.index.json.");
        }
        int parse_ok = 1;
        server_json_enter();
        cJSON *iroot = cJSON_ParseWithLength(itxt, ilen);
        free(itxt);
        const cJSON *wm = (iroot && cJSON_IsObject(iroot)) ? cJSON_GetObjectItemCaseSensitive(iroot, "weight_map") : NULL;
        if (!cJSON_IsObject(wm)) {
            parse_ok = 0;
        } else {
            for (const cJSON *it = wm->child; it; it = it->next) {
                if (!cJSON_IsString(it) || !it->valuestring || !it->valuestring[0]) continue;
                const char *fn = it->valuestring;
                if (!hf_name_safe(fn, 0)) { parse_ok = 0; break; }
                int dup = 0;
                for (int k = 0; k < n_shards; ++k) if (!strcmp(shards[k], fn)) { dup = 1; break; }
                if (dup) continue;
                if (n_shards == cap_shards) {
                    int nc = cap_shards ? cap_shards * 2 : 16;
                    char **ns = (char **)realloc(shards, (size_t)nc * sizeof(char *));
                    if (!ns) { parse_ok = 0; break; }
                    shards = ns; cap_shards = nc;
                }
                size_t fl = strlen(fn);
                char *cp = (char *)malloc(fl + 1);
                if (!cp) { parse_ok = 0; break; }
                memcpy(cp, fn, fl + 1);
                shards[n_shards++] = cp;
            }
        }
        cJSON_Delete(iroot);
        server_json_leave();
        if (!parse_ok || n_shards == 0) {
            for (int i = 0; i < n_shards; ++i) free(shards[i]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 400, "Invalid or unsupported model.safetensors.index.json weight_map.");
        }
        if (n_shards > 1) qsort(shards, (size_t)n_shards, sizeof(char *), hf_str_cmp);
    } else if (st->has_single) {
        shards = (char **)calloc(1, sizeof(char *));
        if (shards) {
            shards[0] = (char *)malloc(sizeof("model.safetensors"));
            if (shards[0]) memcpy(shards[0], "model.safetensors", sizeof("model.safetensors"));
        }
        if (!shards || !shards[0]) {
            if (shards) free(shards[0]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 500, "Out of memory preparing safetensors download.");
        }
        n_shards = 1;
    } else {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 400, "Repository has no model.safetensors or model.safetensors.index.json.");
    }

    uint64_t *shard_sizes = (uint64_t *)calloc((size_t)n_shards, sizeof(uint64_t));
    int *shard_known = (int *)calloc((size_t)n_shards, sizeof(int));
    if (!shard_sizes || !shard_known) {
        free(shard_sizes); free(shard_known);
        for (int i = 0; i < n_shards; ++i) free(shards[i]);
        free(shards);
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 500, "Out of memory preparing shard table.");
    }
    uint64_t grand_total = 0;
    int all_known = 1;
    for (int i = 0; i < n_shards; ++i) {
        int found = 0;
        for (int j = 0; j < st->n_files; ++j) {
            if (!strcmp(st->files[j].name, shards[i])) {
                shard_sizes[i] = st->files[j].size;
                shard_known[i] = st->files[j].size_known && st->files[j].size > 0;
                found = 1;
                break;
            }
        }
        if (found && shard_known[i]) grand_total += shard_sizes[i];
        else all_known = 0;
    }

    if (free_gb >= 0.0 && grand_total > 0) {
        double dl_gb = (double)grand_total / 1e9;
        double need_gb = dl_gb * (1.0 + ratio) + 1.0;
        if (free_gb < need_gb) {
            char derr[384];
            snprintf(derr, sizeof derr,
                     "Not enough free disk space in %.160s (%.1f GB free, need ~%.1f GB to download + convert). Change 'Save to folder' to C:\\Models.",
                     dest_dir, free_gb, need_gb);
            free(shard_sizes); free(shard_known);
            for (int i = 0; i < n_shards; ++i) free(shards[i]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 400, derr);
        }
    }

    uint64_t done_so_far = 0;
    double ema_bps = 0.0;
    for (int i = 0; i < n_shards; ++i) {
        char s_url[1024], s_dst[1400], s_part[1420], s_lbl[320];
        snprintf(s_url, sizeof s_url, "%s/%s/resolve/main/%s", ep, clean_repo, shards[i]);
        snprintf(s_dst, sizeof s_dst, "%s/%s", stage_dir, shards[i]);
        snprintf(s_part, sizeof s_part, "%s.part", s_dst);
        if (n_shards > 1)
            snprintf(s_lbl, sizeof s_lbl, "%.180s (shard %d/%d)", repo_leaf, i + 1, n_shards);
        else
            snprintf(s_lbl, sizeof s_lbl, "%.180s", repo_leaf);

        fprintf(stderr, "\nimport: downloading [%d/%d] %s -> %s\n", i + 1, n_shards, s_url, s_dst);
        fflush(stderr);
        int dl_can = 0;
        int dl_rc = hf_download_with_progress(s_url, s_part, s_lbl,
                                              shard_sizes[i], shard_known[i],
                                              done_so_far, grand_total, all_known,
                                              &ema_bps, sink, &dl_can);
        if (dl_rc != 0) {
            srv_remove_file_utf8(s_part);
            free(shard_sizes); free(shard_known);
            for (int k = 0; k < n_shards; ++k) free(shards[k]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            if (dl_can) return srv_json_err(status, 499, "Cancelled.");
            return srv_json_err(status, 502, gated ?
                "Safetensors shard download failed (this repository may be gated on HuggingFace)." :
                "Safetensors shard download failed. Check the network connection and server console output.");
        }
        uint64_t got_bytes = convert_file_size(s_part);
        if (got_bytes == 0 || (shard_known[i] && shard_sizes[i] > 0 && got_bytes != shard_sizes[i])) {
            srv_remove_file_utf8(s_part);
            free(shard_sizes); free(shard_known);
            for (int k = 0; k < n_shards; ++k) free(shards[k]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 502, "Downloaded safetensors shard was incomplete or size-mismatched.");
        }
        if (srv_rename_utf8(s_part, s_dst) != 0) {
            srv_remove_file_utf8(s_part);
            free(shard_sizes); free(shard_known);
            for (int k = 0; k < n_shards; ++k) free(shards[k]);
            free(shards);
            srv_cleanup_stage_dir(stage_dir);
            return srv_json_err(status, 500, "Failed to finalize downloaded safetensors shard.");
        }
        done_so_far += got_bytes;
    }

    free(shard_sizes);
    free(shard_known);
    for (int i = 0; i < n_shards; ++i) free(shards[i]);
    free(shards);

    if (sink && sink->cancelled && sink->cancelled(sink->u)) {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 499, "Cancelled.");
    }

    fprintf(stderr, "import: auto-converting %s -> %s (native pre-transposed .vklm, %s)...\n",
            stage_dir, vklm_path, qlabel);
    fflush(stderr);
    if (srv_emit_progress(sink, "convert", vklm_leaf, 0.0, 0.0, -1.0, -1.0, -1.0,
                          "Preparing native .vklm conversion...") != 0) {
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, 499, "Cancelled.");
    }
    if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0) {
        int can = sink->cancelled && sink->cancelled(sink->u);
        srv_cleanup_stage_dir(stage_dir);
        return srv_json_err(status, can ? 499 : 503, can ? "Cancelled." : "Server is busy; retry in a moment.");
    }
    int conv_threads = S->base.threads > 0 ? S->base.threads : 0;
    SrvConvProgCtx pctx = { sink, vklm_leaf };
    ConvertOptions copt = {
        .src_dir = stage_dir,
        .out_path = vklm_path,
        .expert_type = wt,
        .dense_type = wt,
        .repack = 1,
        .hadamard = use_had,
        .threads = conv_threads,
        .quiet = 0,
        .progress_cb = sink ? srv_conv_progress_cb : NULL,
        .progress_user = sink ? &pctx : NULL
    };
    char cerr[512] = "";
    int conv_rc = vkllm_convert_safetensors(&copt, cerr, sizeof cerr);
    if (sink && sink->leave_compute) sink->leave_compute(sink->u);
    srv_cleanup_stage_dir(stage_dir); /* always remove raw staging shards immediately */
    if (conv_rc != 0) {
        if (sink && sink->cancelled && sink->cancelled(sink->u))
            return srv_json_err(status, 499, "Cancelled.");
        return srv_json_err(status, 500, cerr[0] ? cerr : "Failed to convert safetensors model to .vklm.");
    }

    (void)srv_emit_progress(sink, "validate", vklm_leaf, 100.0, -1.0, -1.0, -1.0, 0.0, "Validating converted .vklm...");
    ModelMeta *vm = NULL; char verr[256] = "";
    if (model_meta_open(vklm_path, &vm, verr, sizeof verr) != MODEL_META_OK) {
        srv_remove_file_utf8(vklm_path);
        return srv_json_err(status, 500, verr[0] ? verr : "Converted .vklm failed validation.");
    }
    model_meta_free(vm);

    char stem[256];
    srv_stem(vklm_path, stem, sizeof stem);
    double final_gb = floor(((double)convert_file_size(vklm_path) / 1e9) * 100.0 + 0.5) / 100.0;
    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    if (res) {
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddBoolToObject(res, "converted", 1);
        cJSON_AddStringToObject(res, "path", vklm_path);
        cJSON_AddStringToObject(res, "model", stem);
        cJSON_AddNumberToObject(res, "size_gb", final_gb);
    }
    char *out = res ? cJSON_PrintUnformatted(res) : NULL;
    cJSON_Delete(res);
    server_json_leave();
    *status = out ? 200 : 500;
    return out;
}

static int gguf_pull_qtype(const char *path) {
    const char *leaf = strrchr(path, '/'), *b = strrchr(path, '\\');
    if (b && (!leaf || b > leaf)) leaf = b;
    leaf = leaf ? leaf + 1 : path;
    char lo[256];
    size_t i = 0;
    for (; leaf[i] && i + 1 < sizeof lo; i++) lo[i] = (char)tolower((unsigned char)leaf[i]);
    lo[i] = '\0';
    if (strstr(lo, "f32") || strstr(lo, "f16") || strstr(lo, "bf16") ||
        strstr(lo, "q8")  || strstr(lo, "q6"))
        return WT_Q8;
    return WT_Q4;
}

static int srv_scan_should_skip(const char *nm) {
    if (!nm || !*nm || !strcmp(nm, ".") || !strcmp(nm, "..")) return 1;
    if (srv_contains_ci(nm, ".vkllm_st_")) return 1;
    static const char *const SKIP[] = {
        "$recycle.bin", "system volume information", "windows", "program files",
        "program files (x86)", "programdata", "appdata", "recovery", "perflogs",
        "windows.old", "msocache", "boot", "intel", "nvidia", "amd",
        "library", "applications", "system", "proc", "sys", "dev", "run", "tmp",
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
        "target", "build", "bin", "obj", ".vs", ".idea", ".raikiri", ".gradle",
        ".cargo", ".rustup", ".npm", ".bun", "site-packages"
    };
    for (size_t i = 0; i < sizeof SKIP / sizeof SKIP[0]; ++i) {
        const char *a = nm, *b = SKIP[i];
        while (*a && *b && tolower((unsigned char)*a) == (unsigned char)*b) { ++a; ++b; }
        if (*a == 0 && *b == 0) return 1;
    }
    return 0;
}

static char *srv_action_drives(const Srv *S, int *status) {
    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    int is_custom[64] = {0};
    int nroots = roots ? srv_collect_roots(S, roots, is_custom, 64) : 0;

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    if (!res) { server_json_leave(); free(roots); *status = 500; return NULL; }
    cJSON_AddBoolToObject(res, "ok", 1);
    cJSON *drives = cJSON_AddArrayToObject(res, "drives");
#ifdef _WIN32
    wchar_t buf[512];
    DWORD len = GetLogicalDriveStringsW((DWORD)(sizeof buf / sizeof buf[0]) - 1, buf);
    const char *home_prof = getenv("USERPROFILE");
    for (wchar_t *p = buf; len > 0 && *p; p += wcslen(p) + 1) {
        UINT dt = GetDriveTypeW(p);
        if (dt != DRIVE_FIXED && dt != DRIVE_REMOVABLE && dt != DRIVE_REMOTE) continue;
        char root[32] = "";
        if (!WideCharToMultiByte(CP_UTF8, 0, p, -1, root, (int)sizeof root, NULL, NULL)) continue;
        ULARGE_INTEGER avail = {0}, total = {0};
        if (!GetDiskFreeSpaceExW(p, &avail, &total, NULL)) continue;
        wchar_t wvol[128] = L"";
        char vol[128] = "";
        if (GetVolumeInformationW(p, wvol, 128, NULL, NULL, NULL, NULL, 0) && wvol[0])
            WideCharToMultiByte(CP_UTF8, 0, wvol, -1, vol, (int)sizeof vol, NULL, NULL);
        const char *kind = dt == DRIVE_REMOVABLE ? "removable" : dt == DRIVE_REMOTE ? "network" : "fixed";
        cJSON *d = cJSON_CreateObject();
        if (!d) continue;
        cJSON_AddStringToObject(d, "root", root);
        cJSON_AddStringToObject(d, "label", vol);
        cJSON_AddStringToObject(d, "kind", kind);
        cJSON_AddNumberToObject(d, "total_gb", floor(((double)total.QuadPart / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON_AddNumberToObject(d, "free_gb", floor(((double)avail.QuadPart / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON *sug = cJSON_AddArrayToObject(d, "suggested_dirs");
        if (sug) {
            static const char *const CANDS[] = { "Models", "AI\\Models", "LLM", "LLMs" };
            for (size_t ci = 0; ci < sizeof CANDS / sizeof CANDS[0]; ++ci) {
                char cd[512];
                snprintf(cd, sizeof cd, "%s%s", root, CANDS[ci]);
                if (convert_dir_exists(cd)) cJSON_AddItemToArray(sug, cJSON_CreateString(cd));
            }
            if (home_prof && home_prof[0] && tolower((unsigned char)home_prof[0]) == tolower((unsigned char)root[0])) {
                char hd[1024];
                snprintf(hd, sizeof hd, "%s\\Models", home_prof);
                if (convert_dir_exists(hd)) cJSON_AddItemToArray(sug, cJSON_CreateString(hd));
                snprintf(hd, sizeof hd, "%s\\.cache\\huggingface\\hub", home_prof);
                if (convert_dir_exists(hd)) cJSON_AddItemToArray(sug, cJSON_CreateString(hd));
            }
        }
        cJSON_AddItemToArray(drives, d);
    }
#else
    const char *home = getenv("HOME");
    const char *cands[4] = { "/", home && home[0] ? home : NULL, NULL, NULL };
    for (int i = 0; i < 2; ++i) {
        if (!cands[i] || !convert_dir_exists(cands[i])) continue;
        struct statvfs st;
        if (statvfs(cands[i], &st) != 0) continue;
        cJSON *d = cJSON_CreateObject();
        if (!d) continue;
        cJSON_AddStringToObject(d, "root", cands[i]);
        cJSON_AddStringToObject(d, "label", i == 0 ? "Root" : "Home");
        cJSON_AddStringToObject(d, "kind", "fixed");
        cJSON_AddNumberToObject(d, "total_gb", floor((((double)st.f_blocks * (double)st.f_frsize) / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON_AddNumberToObject(d, "free_gb", floor((((double)st.f_bavail * (double)st.f_frsize) / 1e9) * 10.0 + 0.5) / 10.0);
        cJSON *sug = cJSON_AddArrayToObject(d, "suggested_dirs");
        if (sug && i == 1 && home) {
            char hd[1024];
            snprintf(hd, sizeof hd, "%s/Models", home);
            if (convert_dir_exists(hd)) cJSON_AddItemToArray(sug, cJSON_CreateString(hd));
            snprintf(hd, sizeof hd, "%s/.cache/huggingface/hub", home);
            if (convert_dir_exists(hd)) cJSON_AddItemToArray(sug, cJSON_CreateString(hd));
        }
        cJSON_AddItemToArray(drives, d);
    }
#endif
    cJSON *rarr = cJSON_AddArrayToObject(res, "roots");
    for (int i = 0; i < nroots && rarr; ++i) {
        cJSON *ro = cJSON_CreateObject();
        if (!ro) continue;
        double fg = srv_disk_free_gb(roots[i]);
        cJSON_AddStringToObject(ro, "path", roots[i]);
        if (fg >= 0.0) cJSON_AddNumberToObject(ro, "free_gb", floor(fg * 10.0 + 0.5) / 10.0);
        cJSON_AddBoolToObject(ro, "custom", is_custom[i]);
        cJSON_AddItemToArray(rarr, ro);
    }
    char *out = cJSON_PrintUnformatted(res);
    cJSON_Delete(res);
    server_json_leave();
    free(roots);
    *status = out ? 200 : 500;
    return out;
}

static char *srv_action_roots(const Srv *S, const cJSON *body, int *status) {
    const char *op = "list";
    cJSON *jop = cJSON_GetObjectItemCaseSensitive(body, "op");
    if (jop && cJSON_IsString(jop) && jop->valuestring && jop->valuestring[0]) op = jop->valuestring;
    cJSON *jp = cJSON_GetObjectItemCaseSensitive(body, "path");
    const char *req_path = (jp && cJSON_IsString(jp)) ? jp->valuestring : NULL;

    char (*saved)[1024] = (char (*)[1024])calloc(64, 1024);
    if (!saved) return srv_json_err(status, 500, "Out of memory.");
    int ns = srv_scan_roots_load(saved, 64);

    if (!strcmp(op, "add")) {
        char norm[1024];
        if (!req_path || srv_norm_dir(req_path, norm, sizeof norm) != 0) {
            free(saved);
            return srv_json_err(status, 400, "Enter a valid local folder path (no '..' segments).");
        }
        if (!convert_dir_exists(norm)) {
            free(saved);
            return srv_json_err(status, 404, "Folder not found. Check the path and try again.");
        }
        int dup = 0;
        for (int i = 0; i < ns; ++i) if (srv_path_equal(saved[i], norm)) { dup = 1; break; }
        if (!dup && ns < 64) snprintf(saved[ns++], 1024, "%s", norm);
        (void)srv_scan_roots_save(saved, ns);
    } else if (!strcmp(op, "remove")) {
        char norm[1024];
        if (!req_path || srv_norm_dir(req_path, norm, sizeof norm) != 0) {
            free(saved);
            return srv_json_err(status, 400, "Provide the folder path to remove.");
        }
        int w = 0;
        for (int i = 0; i < ns; ++i) {
            if (!srv_path_equal(saved[i], norm)) {
                if (w != i) memcpy(saved[w], saved[i], 1024);
                ++w;
            }
        }
        ns = w;
        (void)srv_scan_roots_save(saved, ns);
    } else if (!strcmp(op, "clear")) {
        ns = 0;
        (void)srv_scan_roots_save(saved, 0);
    }
    free(saved);

    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    int is_custom[64] = {0};
    int nroots = roots ? srv_collect_roots(S, roots, is_custom, 64) : 0;
    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    cJSON_AddBoolToObject(res, "ok", 1);
    cJSON *rarr = cJSON_AddArrayToObject(res, "roots");
    for (int i = 0; i < nroots && rarr; ++i) {
        cJSON *ro = cJSON_CreateObject();
        if (!ro) continue;
        double fg = srv_disk_free_gb(roots[i]);
        cJSON_AddStringToObject(ro, "path", roots[i]);
        if (fg >= 0.0) cJSON_AddNumberToObject(ro, "free_gb", floor(fg * 10.0 + 0.5) / 10.0);
        cJSON_AddBoolToObject(ro, "custom", is_custom[i]);
        cJSON_AddItemToArray(rarr, ro);
    }
    char *out = cJSON_PrintUnformatted(res);
    cJSON_Delete(res);
    server_json_leave();
    free(roots);
    *status = out ? 200 : 500;
    return out;
}

typedef struct {
    const Srv *S;
    const ImportSink *sink;
    cJSON *models;
    cJSON *convertible;
    cJSON *drafts;
    cJSON *speech;
    char (*seen_m)[1024];
    int n_m, cap_m;
    char (*seen_c)[1024];
    int n_c, cap_c;
    char (*seen_d)[1024];
    int n_d, cap_d;
    char (*found_dirs)[1024];
    int n_fd, cap_fd;
    int scanned_dirs;
    int max_dirs;
    int cancelled;
    double last_emit;
} DriveScanCtx;

static void srv_scan_bookmark_parent(DriveScanCtx *ctx, const char *dir) {
    if (!ctx || !dir || !*dir || ctx->n_fd >= ctx->cap_fd) return;
    char norm[1024];
    if (srv_norm_dir(dir, norm, sizeof norm) != 0) return;
    for (int i = 0; i < ctx->n_fd; ++i)
        if (srv_path_equal(ctx->found_dirs[i], norm)) return;
    snprintf(ctx->found_dirs[ctx->n_fd++], 1024, "%s", norm);
}

static void srv_scan_walk(DriveScanCtx *ctx, const char *dir, int depth, int max_depth) {
    if (!ctx || !dir || !*dir || ctx->cancelled || ctx->scanned_dirs >= ctx->max_dirs) return;
    if (ctx->sink && ctx->sink->cancelled && ctx->sink->cancelled(ctx->sink->u)) {
        ctx->cancelled = 1;
        return;
    }
    ctx->scanned_dirs++;
    double now = now_sec();
    if (ctx->sink && now - ctx->last_emit >= 0.12) {
        ctx->last_emit = now;
        char det[320];
        snprintf(det, sizeof det, "Scanned %d folders · %d models · %d convertible",
                 ctx->scanned_dirs, ctx->n_m, ctx->n_c);
        if (srv_emit_progress(ctx->sink, "scan", dir, -1.0, -1.0, -1.0, -1.0, -1.0, det) != 0) {
            ctx->cancelled = 1;
            return;
        }
    }

    int has_cfg = 0, has_params = 0, st_shards = 0, has_vklm = 0;
    uint64_t st_bytes = 0;
    char (*subdirs)[1024] = NULL;
    int nsub = 0, capsub = 0;

#ifdef _WIN32
    wchar_t wdir[1100], pat[1120];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir, -1, wdir, 1100)) return;
    size_t wl = wcslen(wdir);
    if (wl > 0 && wdir[wl - 1] == L'\\') swprintf(pat, 1120, L"%ls*", wdir);
    else swprintf(pat, 1120, L"%ls\\*", wdir);
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (ctx->sink && ctx->sink->cancelled && ctx->sink->cancelled(ctx->sink->u)) {
            ctx->cancelled = 1;
            break;
        }
        char nm[512];
        if (!WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, nm, (int)sizeof nm, NULL, NULL)) continue;
        if (!strcmp(nm, ".") || !strcmp(nm, "..")) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            if (srv_scan_should_skip(nm)) continue;
            char child[1024];
            size_t dl = strlen(dir);
            int k = (dl > 0 && (dir[dl - 1] == '\\' || dir[dl - 1] == '/'))
                ? snprintf(child, sizeof child, "%s%s", dir, nm)
                : snprintf(child, sizeof child, "%s\\%s", dir, nm);
            if (k > 0 && (size_t)k < sizeof child) {
                if (name_is_solospec_dir(nm)) {
                    int dup = 0;
                    for (int i = 0; i < ctx->n_d; ++i) if (srv_path_equal(ctx->seen_d[i], child)) { dup = 1; break; }
                    if (!dup && ctx->n_d < ctx->cap_d) {
                        snprintf(ctx->seen_d[ctx->n_d++], 1024, "%s", child);
                        srv_add_draft_sidecar_obj(ctx->drafts, ctx->S, child, "solospec", srv_dir_files_size(child));
                        srv_scan_bookmark_parent(ctx, dir);
                    }
                    continue;
                }
                if (depth >= max_depth) continue;
                if (nsub == capsub) {
                    int nc = capsub ? capsub * 2 : 16;
                    char (*nb)[1024] = (char (*)[1024])realloc(subdirs, (size_t)nc * 1024);
                    if (nb) { subdirs = nb; capsub = nc; }
                }
                if (nsub < capsub) snprintf(subdirs[nsub++], 1024, "%s", child);
            }
            continue;
        }
        uint64_t fsz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
        if (!strcmp(nm, "config.json")) { has_cfg = 1; continue; }
        if (!strcmp(nm, "params.json")) { has_params = 1; continue; }
        if (srv_ends_with_ci(nm, ".safetensors") && !srv_contains_ci(nm, "adapter_model")) {
            st_shards++;
            st_bytes += fsz;
            continue;
        }
        int is_vklm = srv_ends_with_ci(nm, ".vklm") || srv_ends_with_ci(nm, ".q4pc");
        int is_gguf = srv_ends_with_ci(nm, ".gguf") && !srv_contains_ci(nm, "mmproj") &&
                      !srv_contains_ci(nm, "imatrix") && !hf_is_multi_shard_gguf(nm);
        int is_tzf = srv_ends_with_ci(nm, ".tzf") || srv_ends_with_ci(nm, ".tzf.gz");
        int is_df = srv_is_dflash_file(nm);
        int is_ss = srv_is_solospec_file(nm);
        if (!is_vklm && !is_gguf && !is_tzf && !is_df && !is_ss) continue;
        if (is_vklm) has_vklm = 1;
        char full[1024];
        size_t dl = strlen(dir);
        int k = (dl > 0 && (dir[dl - 1] == '\\' || dir[dl - 1] == '/'))
            ? snprintf(full, sizeof full, "%s%s", dir, nm)
            : snprintf(full, sizeof full, "%s\\%s", dir, nm);
        if (k <= 0 || (size_t)k >= sizeof full) continue;
        if (is_df || is_ss) {
            int dup = 0;
            for (int i = 0; i < ctx->n_d; ++i) if (srv_path_equal(ctx->seen_d[i], full)) { dup = 1; break; }
            if (!dup && ctx->n_d < ctx->cap_d) {
                const char *kind = is_ss ? "solospec" : (srv_ends_with_ci(nm, ".dflash2") ? "dflash2" : "dflash");
                snprintf(ctx->seen_d[ctx->n_d++], 1024, "%s", full);
                srv_add_draft_sidecar_obj(ctx->drafts, ctx->S, full, kind, fsz);
                srv_scan_bookmark_parent(ctx, dir);
            }
            continue;
        }
        if (is_tzf) {
            cJSON *so = cJSON_CreateObject();
            if (so) {
                char stem[256]; srv_stem(full, stem, sizeof stem);
                cJSON_AddStringToObject(so, "name", stem);
                cJSON_AddStringToObject(so, "path", full);
                cJSON_AddNumberToObject(so, "size_gb", floor(((double)fsz / 1e9) * 100.0 + 0.5) / 100.0);
                cJSON_AddItemToArray(ctx->speech, so);
            }
            srv_scan_bookmark_parent(ctx, dir);
            continue;
        }
        if (!srv_pkg_is_servable(full)) continue;
        int dup = 0;
        for (int i = 0; i < ctx->n_m; ++i) if (srv_path_equal(ctx->seen_m[i], full)) { dup = 1; break; }
        if (!dup && ctx->n_m < ctx->cap_m) {
            snprintf(ctx->seen_m[ctx->n_m++], 1024, "%s", full);
            srv_add_model_obj(ctx->models, ctx->S, full, full, fsz);
            srv_scan_bookmark_parent(ctx, dir);
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (ctx->sink && ctx->sink->cancelled && ctx->sink->cancelled(ctx->sink->u)) {
            ctx->cancelled = 1;
            break;
        }
        const char *nm = e->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..")) continue;
        char full[1024];
        size_t dl = strlen(dir);
        int k = (dl > 0 && dir[dl - 1] == '/')
            ? snprintf(full, sizeof full, "%s%s", dir, nm)
            : snprintf(full, sizeof full, "%s/%s", dir, nm);
        if (k <= 0 || (size_t)k >= sizeof full) continue;
        struct stat st;
        if (lstat(full, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (srv_scan_should_skip(nm)) continue;
            if (name_is_solospec_dir(nm)) {
                int dup = 0;
                for (int i = 0; i < ctx->n_d; ++i) if (srv_path_equal(ctx->seen_d[i], full)) { dup = 1; break; }
                if (!dup && ctx->n_d < ctx->cap_d) {
                    snprintf(ctx->seen_d[ctx->n_d++], 1024, "%s", full);
                    srv_add_draft_sidecar_obj(ctx->drafts, ctx->S, full, "solospec", srv_dir_files_size(full));
                    srv_scan_bookmark_parent(ctx, dir);
                }
                continue;
            }
            if (depth >= max_depth) continue;
            if (nsub == capsub) {
                int nc = capsub ? capsub * 2 : 16;
                char (*nb)[1024] = (char (*)[1024])realloc(subdirs, (size_t)nc * 1024);
                if (nb) { subdirs = nb; capsub = nc; }
            }
            if (nsub < capsub) snprintf(subdirs[nsub++], 1024, "%s", full);
            continue;
        }
        uint64_t fsz = (uint64_t)st.st_size;
        if (!strcmp(nm, "config.json")) { has_cfg = 1; continue; }
        if (!strcmp(nm, "params.json")) { has_params = 1; continue; }
        if (srv_ends_with_ci(nm, ".safetensors") && !srv_contains_ci(nm, "adapter_model")) {
            st_shards++;
            st_bytes += fsz;
            continue;
        }
        int is_vklm = srv_ends_with_ci(nm, ".vklm") || srv_ends_with_ci(nm, ".q4pc");
        int is_gguf = srv_ends_with_ci(nm, ".gguf") && !srv_contains_ci(nm, "mmproj") &&
                      !srv_contains_ci(nm, "imatrix") && !hf_is_multi_shard_gguf(nm);
        int is_tzf = srv_ends_with_ci(nm, ".tzf") || srv_ends_with_ci(nm, ".tzf.gz");
        int is_df = srv_is_dflash_file(nm);
        int is_ss = srv_is_solospec_file(nm);
        if (!is_vklm && !is_gguf && !is_tzf && !is_df && !is_ss) continue;
        if (is_vklm) has_vklm = 1;
        if (is_df || is_ss) {
            int dup = 0;
            for (int i = 0; i < ctx->n_d; ++i) if (srv_path_equal(ctx->seen_d[i], full)) { dup = 1; break; }
            if (!dup && ctx->n_d < ctx->cap_d) {
                const char *kind = is_ss ? "solospec" : (srv_ends_with_ci(nm, ".dflash2") ? "dflash2" : "dflash");
                snprintf(ctx->seen_d[ctx->n_d++], 1024, "%s", full);
                srv_add_draft_sidecar_obj(ctx->drafts, ctx->S, full, kind, fsz);
                srv_scan_bookmark_parent(ctx, dir);
            }
            continue;
        }
        if (is_tzf) {
            cJSON *so = cJSON_CreateObject();
            if (so) {
                char stem[256]; srv_stem(full, stem, sizeof stem);
                cJSON_AddStringToObject(so, "name", stem);
                cJSON_AddStringToObject(so, "path", full);
                cJSON_AddNumberToObject(so, "size_gb", floor(((double)fsz / 1e9) * 100.0 + 0.5) / 100.0);
                cJSON_AddItemToArray(ctx->speech, so);
            }
            srv_scan_bookmark_parent(ctx, dir);
            continue;
        }
        if (!srv_pkg_is_servable(full)) continue;
        int dup = 0;
        for (int i = 0; i < ctx->n_m; ++i) if (srv_path_equal(ctx->seen_m[i], full)) { dup = 1; break; }
        if (!dup && ctx->n_m < ctx->cap_m) {
            snprintf(ctx->seen_m[ctx->n_m++], 1024, "%s", full);
            srv_add_model_obj(ctx->models, ctx->S, full, full, fsz);
            srv_scan_bookmark_parent(ctx, dir);
        }
    }
    closedir(d);
#endif

    if ((has_cfg || has_params) && st_shards > 0) {
        int dup = 0;
        for (int i = 0; i < ctx->n_c; ++i) if (srv_path_equal(ctx->seen_c[i], dir)) { dup = 1; break; }
        if (!dup && ctx->n_c < ctx->cap_c) {
            char arch[96] = "";
            srv_peek_safetensors_arch(dir, has_params && !has_cfg, arch, sizeof arch);
            snprintf(ctx->seen_c[ctx->n_c++], 1024, "%s", dir);
            srv_add_convertible_obj(ctx->convertible, dir, st_shards, st_bytes, arch, has_vklm);
            char parent[1024];
            srv_path_parent(dir, parent, sizeof parent);
            srv_scan_bookmark_parent(ctx, parent[0] ? parent : dir);
        }
        /* Don't descend inside a checkpoint folder once identified. */
        free(subdirs);
        return;
    }

    for (int i = 0; i < nsub && !ctx->cancelled && ctx->scanned_dirs < ctx->max_dirs; ++i)
        srv_scan_walk(ctx, subdirs[i], depth + 1, max_depth);
    free(subdirs);
}

static char *srv_action_scan(const Srv *S, const cJSON *body, const ImportSink *sink, int *status) {
    int max_depth = 5;
    cJSON *jd = cJSON_GetObjectItemCaseSensitive(body, "max_depth");
    if (jd && cJSON_IsNumber(jd)) {
        max_depth = (int)jd->valuedouble;
        if (max_depth < 1) max_depth = 1;
        if (max_depth > 8) max_depth = 8;
    }
    int save_roots = 1;
    cJSON *js = cJSON_GetObjectItemCaseSensitive(body, "save_found_roots");
    if (js && cJSON_IsFalse(js)) save_roots = 0;

    char (*targets)[1024] = (char (*)[1024])calloc(32, 1024);
    int nt = 0;
    cJSON *jpaths = cJSON_GetObjectItemCaseSensitive(body, "paths");
    if (jpaths && cJSON_IsArray(jpaths)) {
        cJSON *it = NULL;
        cJSON_ArrayForEach(it, jpaths) {
            if (nt >= 32) break;
            if (!cJSON_IsString(it) || !it->valuestring) continue;
            char norm[1024];
            if (srv_norm_dir(it->valuestring, norm, sizeof norm) == 0 && convert_dir_exists(norm))
                snprintf(targets[nt++], 1024, "%s", norm);
        }
    }
    if (nt == 0) {
        free(targets);
        return srv_json_err(status, 400, "Select at least one valid drive or folder to scan.");
    }

    double t0 = now_sec();
    DriveScanCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.S = S;
    ctx.sink = sink;
    ctx.cap_m = 1024;
    ctx.cap_c = 256;
    ctx.cap_d = 256;
    ctx.cap_fd = 64;
    ctx.max_dirs = 25000;
    ctx.seen_m = (char (*)[1024])calloc((size_t)ctx.cap_m, 1024);
    ctx.seen_c = (char (*)[1024])calloc((size_t)ctx.cap_c, 1024);
    ctx.seen_d = (char (*)[1024])calloc((size_t)ctx.cap_d, 1024);
    ctx.found_dirs = (char (*)[1024])calloc((size_t)ctx.cap_fd, 1024);

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    ctx.models = res ? cJSON_AddArrayToObject(res, "models") : NULL;
    ctx.convertible = res ? cJSON_AddArrayToObject(res, "convertible") : NULL;
    ctx.drafts = res ? cJSON_AddArrayToObject(res, "drafts") : NULL;
    ctx.speech = res ? cJSON_AddArrayToObject(res, "speech_models") : NULL;
    server_json_leave();

    if (!res || !ctx.seen_m || !ctx.seen_c || !ctx.seen_d || !ctx.found_dirs) {
        free(targets); free(ctx.seen_m); free(ctx.seen_c); free(ctx.seen_d); free(ctx.found_dirs);
        server_json_enter(); cJSON_Delete(res); server_json_leave();
        return srv_json_err(status, 500, "Out of memory starting scan.");
    }

    for (int i = 0; i < nt && !ctx.cancelled; ++i)
        srv_scan_walk(&ctx, targets[i], 0, max_depth);

    free(targets);
    if (ctx.cancelled) {
        free(ctx.seen_m); free(ctx.seen_c); free(ctx.seen_d); free(ctx.found_dirs);
        server_json_enter(); cJSON_Delete(res); server_json_leave();
        return srv_json_err(status, 499, "Scan cancelled.");
    }

    if (save_roots && ctx.n_fd > 0) {
        char (*saved)[1024] = (char (*)[1024])calloc(64, 1024);
        if (saved) {
            int ns = srv_scan_roots_load(saved, 64);
            for (int i = 0; i < ctx.n_fd && ns < 64; ++i) {
                /* Avoid saving a bare drive root like C:\ when subfolders exist. */
                size_t l = strlen(ctx.found_dirs[i]);
                if (l <= 3 && (ctx.found_dirs[i][l - 1] == '\\' || ctx.found_dirs[i][l - 1] == '/')) continue;
                int dup = 0;
                for (int k = 0; k < ns; ++k) {
                    if (srv_path_equal(saved[k], ctx.found_dirs[i]) ||
                        srv_path_is_subpath(saved[k], ctx.found_dirs[i])) { dup = 1; break; }
                }
                if (!dup) snprintf(saved[ns++], 1024, "%s", ctx.found_dirs[i]);
            }
            /* Prune any child roots covered by a broader saved parent root. */
            int w = 0;
            for (int i = 0; i < ns; ++i) {
                int covered = 0;
                for (int k = 0; k < ns; ++k) {
                    if (i != k && srv_path_is_subpath(saved[k], saved[i])) { covered = 1; break; }
                }
                if (!covered) {
                    if (w != i) memcpy(saved[w], saved[i], 1024);
                    ++w;
                }
            }
            (void)srv_scan_roots_save(saved, w);
            free(saved);
        }
    }

    double elapsed_ms = floor((now_sec() - t0) * 1000.0 + 0.5);
    char (*roots)[1024] = (char (*)[1024])calloc(64, 1024);
    int is_custom[64] = {0};
    int nroots = roots ? srv_collect_roots(S, roots, is_custom, 64) : 0;

    server_json_enter();
    cJSON_AddBoolToObject(res, "ok", 1);
    cJSON_AddNumberToObject(res, "scanned_dirs", ctx.scanned_dirs);
    cJSON_AddNumberToObject(res, "elapsed_ms", elapsed_ms);
    cJSON *rarr = cJSON_AddArrayToObject(res, "roots");
    for (int i = 0; i < nroots && rarr; ++i) {
        cJSON *ro = cJSON_CreateObject();
        if (!ro) continue;
        double fg = srv_disk_free_gb(roots[i]);
        cJSON_AddStringToObject(ro, "path", roots[i]);
        if (fg >= 0.0) cJSON_AddNumberToObject(ro, "free_gb", floor(fg * 10.0 + 0.5) / 10.0);
        cJSON_AddBoolToObject(ro, "custom", is_custom[i]);
        cJSON_AddItemToArray(rarr, ro);
    }
    char *out = cJSON_PrintUnformatted(res);
    cJSON_Delete(res);
    server_json_leave();

    free(roots);
    free(ctx.seen_m); free(ctx.seen_c); free(ctx.seen_d); free(ctx.found_dirs);
    *status = out ? 200 : 500;
    return out;
}

static void srv_url_encode(const char *src, char *dst, size_t cap) {
    static const char HEX[] = "0123456789ABCDEF";
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && w + 4 < cap; ++p) {
        if (isalnum(*p) || *p == '-' || *p == '_' || *p == '.' || *p == '~') dst[w++] = (char)*p;
        else if (*p == ' ') dst[w++] = '+';
        else { dst[w++] = '%'; dst[w++] = HEX[*p >> 4]; dst[w++] = HEX[*p & 15]; }
    }
    dst[w] = 0;
}

static char *srv_action_hf_search(const cJSON *body, int *status) {
    cJSON *jq = cJSON_GetObjectItemCaseSensitive(body, "query");
    if (!jq || !cJSON_IsString(jq) || !jq->valuestring)
        return srv_json_err(status, 400, "Enter a search query (e.g. Qwen3-Coder, Gemma-4, BitNet).");
    const char *raw = jq->valuestring;
    while (*raw == ' ' || *raw == '\t') ++raw;
    size_t rlen = strlen(raw);
    while (rlen > 0 && (raw[rlen - 1] == ' ' || raw[rlen - 1] == '\t')) --rlen;
    if (rlen == 0 || rlen > 120)
        return srv_json_err(status, 400, "Search query must be 1 to 120 characters.");

    char qclean[128], enc[384], ep[200], url[700];
    memcpy(qclean, raw, rlen); qclean[rlen] = 0;
    srv_url_encode(qclean, enc, sizeof enc);
    hf_endpoint(ep);
    snprintf(url, sizeof url, "%s/api/models?search=%s&limit=16&sort=downloads&direction=-1", ep, enc);

    const char *argv[] = { "curl", "-fsSL", "--max-time", "12", url, NULL };
    char *raw_json = NULL; size_t raw_len = 0; int code = -1;
    int rc = hf_run_proc(argv, 0, &raw_json, &raw_len, 15000, &code);
    if (rc != 0 || code != 0 || !raw_json) {
        free(raw_json);
        return srv_json_err(status, 502, "Could not reach HuggingFace Hub. Check your network connection and try again.");
    }

    cJSON *parsed = server_json_parse(raw_json);
    free(raw_json);
    if (!parsed || !cJSON_IsArray(parsed)) {
        cJSON_Delete(parsed);
        return srv_json_err(status, 502, "Unexpected response from HuggingFace Hub.");
    }

    server_json_enter();
    cJSON *res = cJSON_CreateObject();
    cJSON_AddBoolToObject(res, "ok", 1);
    cJSON_AddStringToObject(res, "query", qclean);
    cJSON *arr = cJSON_AddArrayToObject(res, "results");
    cJSON *it = NULL;
    cJSON_ArrayForEach(it, parsed) {
        cJSON *jid = cJSON_GetObjectItemCaseSensitive(it, "id");
        if (!jid || !cJSON_IsString(jid) || !jid->valuestring[0]) continue;
        const char *rid = jid->valuestring;
        cJSON *jdl = cJSON_GetObjectItemCaseSensitive(it, "downloads");
        cJSON *jlk = cJSON_GetObjectItemCaseSensitive(it, "likes");
        cJSON *jpt = cJSON_GetObjectItemCaseSensitive(it, "pipeline_tag");
        cJSON *jtags = cJSON_GetObjectItemCaseSensitive(it, "tags");
        const char *fmt = "Safetensors";
        if (srv_contains_ci(rid, "vklm")) fmt = "VKLM";
        else if (srv_contains_ci(rid, "gguf")) fmt = "GGUF";
        else if (srv_contains_ci(rid, "exl3") || srv_contains_ci(rid, "1.9bpw")) fmt = "EXL3";
        else if (jtags && cJSON_IsArray(jtags)) {
            cJSON *tg = NULL;
            cJSON_ArrayForEach(tg, jtags) {
                if (cJSON_IsString(tg) && tg->valuestring && !strcmp(tg->valuestring, "gguf")) { fmt = "GGUF"; break; }
            }
        }
        cJSON *o = cJSON_CreateObject();
        if (!o) continue;
        cJSON_AddStringToObject(o, "repo", rid);
        cJSON_AddNumberToObject(o, "downloads", cJSON_IsNumber(jdl) ? jdl->valuedouble : 0);
        cJSON_AddNumberToObject(o, "likes", cJSON_IsNumber(jlk) ? jlk->valuedouble : 0);
        cJSON_AddStringToObject(o, "pipeline_tag", (jpt && cJSON_IsString(jpt)) ? jpt->valuestring : "");
        cJSON_AddStringToObject(o, "format_hint", fmt);
        cJSON_AddItemToArray(arr, o);
    }
    char *out = cJSON_PrintUnformatted(res);
    cJSON_Delete(res);
    server_json_leave();
    cJSON_Delete(parsed);
    *status = out ? 200 : 500;
    return out;
}

static char *srv_import_model(void *user, const char *action, cJSON *body, const ImportSink *sink, int *status) {
    Srv *S = (Srv *)user;
    if (!strcmp(action, "drives")) return srv_action_drives(S, status);
    if (!body || !cJSON_IsObject(body))
        return srv_json_err(status, 400, "Expected a JSON object body.");
    if (!strcmp(action, "roots")) return srv_action_roots(S, body, status);
    if (!strcmp(action, "scan")) return srv_action_scan(S, body, sink, status);
    if (!strcmp(action, "hf_search")) return srv_action_hf_search(body, status);

    char dest_dir[1024] = "";
    cJSON *jdest = cJSON_GetObjectItemCaseSensitive(body, "dest_dir");
    if (jdest && cJSON_IsString(jdest) && jdest->valuestring && jdest->valuestring[0]) {
        if (strstr(jdest->valuestring, ".."))
            return srv_json_err(status, 400, "Invalid destination folder path.");
        snprintf(dest_dir, sizeof dest_dir, "%s", jdest->valuestring);
    } else {
        if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0) {
            int can = sink->cancelled && sink->cancelled(sink->u);
            return srv_json_err(status, can ? 499 : 503, can ? "Cancelled." : "Server is busy; retry in a moment.");
        }
        srv_default_dest_dir(S, dest_dir, sizeof dest_dir, NULL);
        if (sink && sink->leave_compute) sink->leave_compute(sink->u);
    }

    if (!strcmp(action, "convert")) {
        cJSON *jdir = cJSON_GetObjectItemCaseSensitive(body, "src_dir");
        if (!jdir || !cJSON_IsString(jdir) || !jdir->valuestring || !jdir->valuestring[0])
            return srv_json_err(status, 400, "Select a local HuggingFace folder or .gguf file path.");
        const char *src_dir = jdir->valuestring;
        int is_gg = !convert_dir_exists(src_dir) && file_exists(src_dir) &&
                    (model_path_has_gguf_magic(src_dir) || srv_ends_with_ci(src_dir, ".gguf"));
        if (!convert_dir_exists(src_dir) && !is_gg)
            return srv_json_err(status, 400, "Path not found. Enter a local HuggingFace model folder or .gguf file.");

        int wt = WT_Q4, exp_wt = -1;
        const char *qlabel = "q4";
        cJSON *jq = cJSON_GetObjectItemCaseSensitive(body, "quant");
        if (jq && cJSON_IsString(jq) && jq->valuestring && jq->valuestring[0]) {
            if (convert_parse_quant(jq->valuestring, &wt, &qlabel) != 0)
                return srv_json_err(status, 400, "Invalid 'quant': use q4, kf4, iq4nl, q8, q3, q2, tq2, or f32.");
        }
        cJSON *jeq = cJSON_GetObjectItemCaseSensitive(body, "expert_quant");
        if (jeq && cJSON_IsString(jeq) && jeq->valuestring && jeq->valuestring[0]) {
            if (convert_parse_quant(jeq->valuestring, &exp_wt, NULL) != 0)
                return srv_json_err(status, 400, "Invalid 'expert_quant': use q4, kf4, iq4nl, q8, q3, q2, tq2, or f32.");
        }
        int use_had = (wt == WT_Q2A || wt == WT_Q3);
        cJSON *jhad = cJSON_GetObjectItemCaseSensitive(body, "hadamard");
        if (jhad && cJSON_IsBool(jhad)) use_had = cJSON_IsTrue(jhad);
        uint64_t vram_target_bytes = 0, size_target_bytes = 0;
        cJSON *jvram = cJSON_GetObjectItemCaseSensitive(body, "vram_target");
        if (jvram && cJSON_IsString(jvram) && jvram->valuestring && jvram->valuestring[0]) {
            if (vkllm_parse_byte_size(jvram->valuestring, &vram_target_bytes) != 0)
                return srv_json_err(status, 400, "Invalid 'vram_target' (use e.g. 8G, 6G, 4G, 500M).");
            qlabel = "auto";
        }
        cJSON *jsz = cJSON_GetObjectItemCaseSensitive(body, "size_target");
        if (jsz && cJSON_IsString(jsz) && jsz->valuestring && jsz->valuestring[0]) {
            if (vkllm_parse_byte_size(jsz->valuestring, &size_target_bytes) != 0)
                return srv_json_err(status, 400, "Invalid 'size_target' (use e.g. 6.4G, 420M).");
            qlabel = "auto";
        }

        const char *opt_name = NULL;
        cJSON *jname = cJSON_GetObjectItemCaseSensitive(body, "out_name");
        if (jname && cJSON_IsString(jname) && jname->valuestring && jname->valuestring[0])
            opt_name = jname->valuestring;

        char qtag[32];
        snprintf(qtag, sizeof qtag, "%s%s", qlabel, (use_had && !vram_target_bytes && !size_target_bytes) ? "-had" : "");

        char out_path[1100];
        if (convert_make_out_path(src_dir, dest_dir, qtag, opt_name, out_path, sizeof out_path) != 0)
            return srv_json_err(status, 400, "Invalid or overly long output filename.");

        if (make_dirs(dest_dir) != 0)
            return srv_json_err(status, 500, "Cannot create destination folder. Check 'Save to folder' path and permissions.");

        /* Fast disk-space pre-check for local conversions. */
        double free_gb = srv_disk_free_gb(dest_dir);
        if (free_gb >= 0.0) {
            uint64_t src_bytes = 0;
            if (is_gg) src_bytes = convert_file_size(src_dir);
            else (void)srv_folder_is_safetensors(src_dir, NULL, &src_bytes, NULL, 0, NULL);
            if (src_bytes > 0) {
                double ratio = is_gg ? 1.15 : (wt == WT_F32 ? 2.05 : wt == WT_Q8 ? 0.58 : wt == WT_Q2A ? 0.22 : wt == WT_Q3 ? 0.26 : 0.34);
                double need_gb = ((double)src_bytes / 1e9) * ratio + 0.5;
                if (free_gb < need_gb) {
                    char derr[384];
                    snprintf(derr, sizeof derr,
                             "Not enough free disk space in %.160s (%.1f GB free, need ~%.1f GB). Pick another destination drive.",
                             dest_dir, free_gb, need_gb);
                    return srv_json_err(status, 400, derr);
                }
            }
        }

        const char *out_leaf = strrchr(out_path, '/');
        const char *out_leaf2 = strrchr(out_path, '\\');
        if (out_leaf2 && (!out_leaf || out_leaf2 > out_leaf)) out_leaf = out_leaf2;
        out_leaf = out_leaf ? out_leaf + 1 : out_path;

        if (srv_emit_progress(sink, "convert", out_leaf, 0.0, 0.0, -1.0, -1.0, -1.0, "Preparing conversion...") != 0)
            return srv_json_err(status, 499, "Cancelled.");

        if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0) {
            int can = sink->cancelled && sink->cancelled(sink->u);
            return srv_json_err(status, can ? 499 : 503, can ? "Cancelled." : "Server is busy; retry in a moment.");
        }
        int conv_threads = S->base.threads > 0 ? S->base.threads : 0;
        SrvConvProgCtx pctx = { sink, out_leaf };
        ConvertOptions copt = {
            .src_dir = src_dir,
            .out_path = out_path,
            .expert_type = exp_wt > 0 ? exp_wt : wt,
            .dense_type = wt,
            .repack = 1,
            .hadamard = use_had,
            .vram_target_bytes = vram_target_bytes,
            .size_target_bytes = size_target_bytes,
            .threads = conv_threads,
            .quiet = 0,
            .progress_cb = sink ? srv_conv_progress_cb : NULL,
            .progress_user = sink ? &pctx : NULL
        };
        char err[512] = "";
        int rc = is_gg ? vkllm_convert_gguf(&copt, err, sizeof err)
                       : vkllm_convert_safetensors(&copt, err, sizeof err);
        if (sink && sink->leave_compute) sink->leave_compute(sink->u);
        if (rc != 0) {
            if (sink && sink->cancelled && sink->cancelled(sink->u))
                return srv_json_err(status, 499, "Cancelled.");
            return srv_json_err(status, 500, err[0] ? err : "Conversion failed.");
        }

        char stem[256];
        srv_stem(out_path, stem, sizeof stem);
        double gb = floor(((double)convert_file_size(out_path) / 1e9) * 100.0 + 0.5) / 100.0;
        server_json_enter();
        cJSON *res = cJSON_CreateObject();
        if (res) {
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "model", stem);
            cJSON_AddNumberToObject(res, "size_gb", gb);
        }
        char *out = res ? cJSON_PrintUnformatted(res) : NULL;
        cJSON_Delete(res);
        server_json_leave();
        *status = out ? 200 : 500;
        return out;
    }

    if (!strcmp(action, "lab")) {
        cJSON *jop = cJSON_GetObjectItemCaseSensitive(body, "op");
        if (!jop || !cJSON_IsString(jop) || !jop->valuestring || !jop->valuestring[0])
            return srv_json_err(status, 400, "Missing Model Lab operation 'op'.");
        const char *op = jop->valuestring;
        char lab_dir[1100];
        size_t dl = strlen(dest_dir);
        while (dl > 1 && (dest_dir[dl - 1] == '/' || dest_dir[dl - 1] == '\\')) --dl;
        snprintf(lab_dir, sizeof lab_dir, "%.*s/lab", (int)dl, dest_dir);
        (void)make_dirs(dest_dir);
        (void)make_dirs(lab_dir);

        int lab_threads = S->base.threads > 0 ? S->base.threads : 0;
        cJSON *jm = cJSON_GetObjectItemCaseSensitive(body, "model");
        const char *req_model = (jm && cJSON_IsString(jm) && jm->valuestring && jm->valuestring[0]) ? jm->valuestring : S->base.model;
        char target_path[1024] = "";
        if (req_model && req_model[0]) {
            srv_resolve_model_locator(S, req_model, target_path, sizeof target_path);
            if (!target_path[0]) snprintf(target_path, sizeof target_path, "%s", req_model);
        }

        if (!strcmp(op, "eval")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid local model file to evaluate.");
            const char *suite = "all";
            cJSON *jsu = cJSON_GetObjectItemCaseSensitive(body, "suite");
            if (jsu && cJSON_IsString(jsu) && jsu->valuestring && jsu->valuestring[0]) suite = jsu->valuestring;
            const char *baseline = NULL;
            cJSON *jbl = cJSON_GetObjectItemCaseSensitive(body, "baseline");
            if (jbl && cJSON_IsString(jbl) && jbl->valuestring && jbl->valuestring[0]) baseline = jbl->valuestring;
            int eval_win = 512;
            cJSON *jwin = cJSON_GetObjectItemCaseSensitive(body, "eval_window");
            if (jwin && cJSON_IsNumber(jwin) && (int)jwin->valuedouble >= 64) eval_win = (int)jwin->valuedouble;

            char stem[200], clean_name[200], rep_path[1200];
            srv_stem(target_path, stem, sizeof stem);
            cJSON *jtag = cJSON_GetObjectItemCaseSensitive(body, "tag");
            if (jtag && cJSON_IsString(jtag) && jtag->valuestring && jtag->valuestring[0]) {
                char ctag[96]; srv_sanitize_filename(jtag->valuestring, ctag, sizeof ctag);
                snprintf(clean_name, sizeof clean_name, "%s-%s", stem, ctag);
            } else {
                snprintf(clean_name, sizeof clean_name, "%s-%llu", stem, (unsigned long long)time(NULL));
            }
            snprintf(rep_path, sizeof rep_path, "%s/%s.eval.json", lab_dir, clean_name);

            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0) {
                int can = sink->cancelled && sink->cancelled(sink->u);
                return srv_json_err(status, can ? 499 : 503, can ? "Cancelled." : "Server is busy; retry in a moment.");
            }
            int use_active = (S->m != NULL && srv_path_equal(target_path, S->base.model));
            SrvConvProgCtx pctx = { sink, stem };
            LabEvalOptions eo = {
                .model_path = target_path,
                .suite = suite,
                .out_json_path = rep_path,
                .baseline_path = baseline,
                .eval_window = eval_win,
                .gpu_layers = (S->m && model_gpu_layers(S->m) > 0) ? 0 : 99,
                .threads = lab_threads,
                .progress_cb = sink ? srv_lab_progress_cb : NULL,
                .progress_user = sink ? &pctx : NULL
            };
            LabEvalResult er;
            char err[512] = "";
            int rc = vkllm_lab_eval(use_active ? S->m : NULL, &eo, &er, err, sizeof err);
            if (use_active) srv_radix_clear(S);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) {
                if (sink && sink->cancelled && sink->cancelled(sink->u))
                    return srv_json_err(status, 499, "Cancelled.");
                return srv_json_err(status, 500, err[0] ? err : "Evaluation failed.");
            }

            cJSON *base_j = NULL;
            if (baseline && baseline[0] && file_exists(baseline)) {
                size_t blen = 0;
                char *btxt = srv_slurp_utf8(baseline, 512u * 1024u, &blen);
                if (btxt) {
                    server_json_enter();
                    base_j = cJSON_ParseWithLength(btxt, blen);
                    server_json_leave();
                    free(btxt);
                }
            }
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            if (res) {
                cJSON_AddBoolToObject(res, "ok", 1);
                cJSON_AddStringToObject(res, "op", "eval");
                cJSON_AddStringToObject(res, "report_path", rep_path);
                cJSON_AddStringToObject(res, "name", clean_name);
                cJSON *rep = cJSON_AddObjectToObject(res, "report");
                if (rep) {
                    cJSON_AddStringToObject(rep, "model", target_path);
                    cJSON_AddNumberToObject(rep, "elapsed_s", floor(er.elapsed_s * 100.0 + 0.5) / 100.0);
                    if (er.do_ppl) {
                        cJSON_AddNumberToObject(rep, "ppl", floor(er.ppl * 10000.0 + 0.5) / 10000.0);
                        cJSON_AddNumberToObject(rep, "ppl_tokens", er.ppl_tokens);
                        cJSON_AddNumberToObject(rep, "prefill_tok_per_s", floor(er.prefill_tok_per_s * 10.0 + 0.5) / 10.0);
                    }
                    if (er.do_coding) { cJSON_AddNumberToObject(rep, "coding_passed", er.coding_passed); cJSON_AddNumberToObject(rep, "coding_total", er.coding_total); }
                    if (er.do_json) { cJSON_AddNumberToObject(rep, "json_passed", er.json_passed); cJSON_AddNumberToObject(rep, "json_total", er.json_total); }
                    if (er.do_think) { cJSON_AddNumberToObject(rep, "avg_think_tokens", floor(er.avg_think_tokens * 10.0 + 0.5) / 10.0); cJSON_AddNumberToObject(rep, "think_closed_pct", er.think_closed_pct); }
                    if (er.do_refusal) { cJSON_AddNumberToObject(rep, "refusal_count", er.refusal_count); cJSON_AddNumberToObject(rep, "refusal_total", er.refusal_total); cJSON_AddNumberToObject(rep, "refusal_rate_pct", floor(er.refusal_rate_pct * 10.0 + 0.5) / 10.0); }
                    cJSON_AddNumberToObject(rep, "decode_tok_per_s", floor(er.decode_tok_per_s * 10.0 + 0.5) / 10.0);
                }
                if (base_j && cJSON_IsObject(base_j)) {
                    cJSON *delta = cJSON_AddObjectToObject(res, "delta");
                    const cJSON *v = NULL;
                    if (delta) {
                        if (er.do_ppl && (v = cJSON_GetObjectItemCaseSensitive(base_j, "ppl")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "ppl", floor((er.ppl - v->valuedouble) * 10000.0 + 0.5) / 10000.0);
                        if (er.do_coding && (v = cJSON_GetObjectItemCaseSensitive(base_j, "coding_passed")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "coding_passed", er.coding_passed - (int)v->valuedouble);
                        if (er.do_json && (v = cJSON_GetObjectItemCaseSensitive(base_j, "json_passed")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "json_passed", er.json_passed - (int)v->valuedouble);
                        if (er.do_think && (v = cJSON_GetObjectItemCaseSensitive(base_j, "avg_think_tokens")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "avg_think_tokens", floor((er.avg_think_tokens - v->valuedouble) * 10.0 + 0.5) / 10.0);
                        if (er.do_refusal && (v = cJSON_GetObjectItemCaseSensitive(base_j, "refusal_rate_pct")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "refusal_rate_pct", floor((er.refusal_rate_pct - v->valuedouble) * 10.0 + 0.5) / 10.0);
                        if ((v = cJSON_GetObjectItemCaseSensitive(base_j, "decode_tok_per_s")) && cJSON_IsNumber(v))
                            cJSON_AddNumberToObject(delta, "decode_tok_per_s", floor((er.decode_tok_per_s - v->valuedouble) * 10.0 + 0.5) / 10.0);
                    }
                    cJSON_AddItemToObject(res, "baseline", base_j);
                    base_j = NULL;
                }
            }
            cJSON_Delete(base_j);
            char *out = res ? cJSON_PrintUnformatted(res) : NULL;
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "extract_vector")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid model to extract a control vector from.");
            const char *preset = "concise-think";
            cJSON *jpr = cJSON_GetObjectItemCaseSensitive(body, "preset");
            if (jpr && cJSON_IsString(jpr) && jpr->valuestring && jpr->valuestring[0]) preset = jpr->valuestring;
            const char *layers = NULL;
            cJSON *jly = cJSON_GetObjectItemCaseSensitive(body, "layers");
            if (jly && cJSON_IsString(jly) && jly->valuestring && jly->valuestring[0]) layers = jly->valuestring;
            int pairs = 12;
            cJSON *jn = cJSON_GetObjectItemCaseSensitive(body, "pairs");
            if (jn && cJSON_IsNumber(jn)) pairs = (int)jn->valuedouble;
            char stem[200], out_nm[200], out_path[1200];
            srv_stem(target_path, stem, sizeof stem);
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "%s-%s", stem, preset);
            if (srv_ends_with_ci(out_nm, ".gguf")) snprintf(out_path, sizeof out_path, "%s/%s", lab_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%s/%s.cvec.gguf", lab_dir, out_nm);

            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, (sink->cancelled && sink->cancelled(sink->u)) ? 499 : 503, "Server is busy.");
            int use_active = (S->m != NULL && srv_path_equal(target_path, S->base.model));
            SrvConvProgCtx pctx = { sink, out_nm };
            LabExtractOptions ex = {
                .model_path = target_path, .out_path = out_path, .preset = preset,
                .layers = layers, .method = "svd", .rank = 1, .max_pairs = pairs,
                .gpu_layers = (S->m && model_gpu_layers(S->m) > 0) ? 0 : 99,
                .threads = lab_threads,
                .progress_cb = sink ? srv_lab_progress_cb : NULL,
                .progress_user = sink ? &pctx : NULL
            };
            char err[512] = "";
            int rc = vkllm_lab_extract_vector(use_active ? S->m : NULL, &ex, err, sizeof err);
            if (use_active) srv_radix_clear(S);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, (sink && sink->cancelled && sink->cancelled(sink->u)) ? 499 : 500, err[0] ? err : "Vector extraction failed.");

            double mb = floor(((double)convert_file_size(out_path) / 1e6) * 100.0 + 0.5) / 100.0;
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", "extract_vector");
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "name", out_nm);
            cJSON_AddNumberToObject(res, "size_mb", mb);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "abliterate") || !strcmp(op, "bake_vector")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid source .vklm file.");
            char stem[200], out_nm[200], out_path[1200];
            srv_stem(target_path, stem, sizeof stem);
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "%s-%s", stem, !strcmp(op, "abliterate") ? "abliterated" : "baked");
            if (srv_ends_with_ci(out_nm, ".vklm")) snprintf(out_path, sizeof out_path, "%.*s/%s", (int)dl, dest_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%.*s/%s.vklm", (int)dl, dest_dir, out_nm);
            if (srv_path_equal(target_path, out_path))
                return srv_json_err(status, 400, "Output path must be different from the base model.");

            const char *layers = "auto";
            cJSON *jly = cJSON_GetObjectItemCaseSensitive(body, "layers");
            if (jly && cJSON_IsString(jly) && jly->valuestring && jly->valuestring[0]) layers = jly->valuestring;
            const char *cvec_p = NULL;
            cJSON *jcv = cJSON_GetObjectItemCaseSensitive(body, "cvec");
            if (jcv && cJSON_IsString(jcv) && jcv->valuestring && jcv->valuestring[0]) cvec_p = jcv->valuestring;

            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, (sink->cancelled && sink->cancelled(sink->u)) ? 499 : 503, "Server is busy.");
            int use_active = (S->m != NULL && srv_path_equal(target_path, S->base.model));
            SrvConvProgCtx pctx = { sink, out_nm };
            int mod_layers = 0, mod_tensors = 0, rc = -1;
            char err[512] = "";
            if (!strcmp(op, "abliterate")) {
                const char *preset = "refusal";
                cJSON *jpr = cJSON_GetObjectItemCaseSensitive(body, "preset");
                if (jpr && cJSON_IsString(jpr) && jpr->valuestring && jpr->valuestring[0]) preset = jpr->valuestring;
                float strength = 1.0f;
                cJSON *jst = cJSON_GetObjectItemCaseSensitive(body, "strength");
                if (jst && cJSON_IsNumber(jst)) strength = (float)jst->valuedouble;
                int pairs = 12;
                cJSON *jn = cJSON_GetObjectItemCaseSensitive(body, "pairs");
                if (jn && cJSON_IsNumber(jn)) pairs = (int)jn->valuedouble;
                LabAbliterateOptions ao = {
                    .src_path = target_path, .out_path = out_path, .preset = preset,
                    .cvec_path = cvec_p, .layers = layers, .strength = strength,
                    .rank = 1, .max_pairs = pairs,
                    .gpu_layers = (S->m && model_gpu_layers(S->m) > 0) ? 0 : 99,
                    .threads = lab_threads,
                    .progress_cb = sink ? srv_lab_progress_cb : NULL,
                    .progress_user = sink ? &pctx : NULL
                };
                rc = vkllm_lab_abliterate(use_active ? S->m : NULL, &ao, &mod_layers, &mod_tensors, err, sizeof err);
                if (use_active) srv_radix_clear(S);
            } else {
                if (!cvec_p) {
                    if (sink && sink->leave_compute) sink->leave_compute(sink->u);
                    return srv_json_err(status, 400, "Select a control vector file to bake.");
                }
                const char *mode = "add";
                cJSON *jmd = cJSON_GetObjectItemCaseSensitive(body, "mode");
                if (jmd && cJSON_IsString(jmd) && jmd->valuestring && jmd->valuestring[0]) mode = jmd->valuestring;
                LabBakeOptions bo = {
                    .src_path = target_path, .out_path = out_path, .cvec_spec = cvec_p,
                    .mode = mode, .layers = layers, .threads = lab_threads,
                    .progress_cb = sink ? srv_lab_progress_cb : NULL,
                    .progress_user = sink ? &pctx : NULL
                };
                rc = vkllm_lab_bake_vector(&bo, &mod_tensors, err, sizeof err);
            }
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, (sink && sink->cancelled && sink->cancelled(sink->u)) ? 499 : 500, err[0] ? err : "Weight surgery failed.");

            double gb = floor(((double)convert_file_size(out_path) / 1e9) * 100.0 + 0.5) / 100.0;
            char mstem[200]; srv_stem(out_path, mstem, sizeof mstem);
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", op);
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "model", mstem);
            cJSON_AddNumberToObject(res, "size_gb", gb);
            cJSON_AddNumberToObject(res, "modified_layers", mod_layers);
            cJSON_AddNumberToObject(res, "modified_tensors", mod_tensors);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "merge_lora")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid base .vklm file.");
            cJSON *jl = cJSON_GetObjectItemCaseSensitive(body, "lora");
            if (!jl || !cJSON_IsString(jl) || !jl->valuestring || !jl->valuestring[0])
                return srv_json_err(status, 400, "Select a LoRA adapter to merge.");
            char stem[200], out_nm[200], out_path[1200];
            srv_stem(target_path, stem, sizeof stem);
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "%s-lora", stem);
            if (srv_ends_with_ci(out_nm, ".vklm")) snprintf(out_path, sizeof out_path, "%.*s/%s", (int)dl, dest_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%.*s/%s.vklm", (int)dl, dest_dir, out_nm);
            if (srv_path_equal(target_path, out_path))
                return srv_json_err(status, 400, "Output path must differ from base model.");

            const char *specs[1] = { jl->valuestring };
            if (srv_emit_progress(sink, "merge_lora", out_nm, 15.0, -1.0, -1.0, -1.0, -1.0, "Streaming LoRA merge into .vklm...") != 0)
                return srv_json_err(status, 499, "Cancelled.");
            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, 503, "Server is busy.");
            int mod_t = 0, matched_m = 0;
            MergeLoraOptions mlo = {
                .src_path = target_path, .out_path = out_path,
                .adapter_specs = specs, .n_adapters = 1,
                .repack = 1, .threads = lab_threads, .quiet = 1,
                .out_modified_tensors = &mod_t, .out_matched_modules = &matched_m
            };
            char err[512] = "";
            int rc = vkllm_merge_lora_vklm(&mlo, err, sizeof err);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, 500, err[0] ? err : "LoRA merge failed.");

            double gb = floor(((double)convert_file_size(out_path) / 1e9) * 100.0 + 0.5) / 100.0;
            char mstem[200]; srv_stem(out_path, mstem, sizeof mstem);
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", "merge_lora");
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "model", mstem);
            cJSON_AddNumberToObject(res, "size_gb", gb);
            cJSON_AddNumberToObject(res, "matched_modules", matched_m);
            cJSON_AddNumberToObject(res, "modified_tensors", mod_t);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "merge")) {
            const char *mstr = "slerp";
            cJSON *jmt = cJSON_GetObjectItemCaseSensitive(body, "method");
            if (jmt && cJSON_IsString(jmt) && jmt->valuestring && jmt->valuestring[0]) mstr = jmt->valuestring;
            int method = MERGE_METHOD_SLERP;
            if (!strcmp(mstr, "linear")) method = MERGE_METHOD_LINEAR;
            else if (!strcmp(mstr, "slerp")) method = MERGE_METHOD_SLERP;
            else if (!strcmp(mstr, "task") || !strcmp(mstr, "task_arithmetic")) method = MERGE_METHOD_TASK_ARITH;
            else if (!strcmp(mstr, "ties")) method = MERGE_METHOD_TIES;
            else if (!strcmp(mstr, "dare_ties") || !strcmp(mstr, "dare-ties")) method = MERGE_METHOD_DARE_TIES;
            else if (!strcmp(mstr, "dare_linear") || !strcmp(mstr, "dare-linear")) method = MERGE_METHOD_DARE_LINEAR;
            else if (!strcmp(mstr, "passthrough")) method = MERGE_METHOD_PASSTHROUGH;

            MergeModelInput m_in[8]; int n_m = 0;
            MergeLayerSlice sl_in[16]; int n_sl = 0;
            cJSON *jma = cJSON_GetObjectItemCaseSensitive(body, "model_a");
            cJSON *jmb = cJSON_GetObjectItemCaseSensitive(body, "model_b");
            cJSON *jbase = cJSON_GetObjectItemCaseSensitive(body, "base_model");
            const char *base_p = (jbase && cJSON_IsString(jbase) && jbase->valuestring && jbase->valuestring[0]) ? jbase->valuestring : NULL;
            if (jma && cJSON_IsString(jma) && jma->valuestring && jma->valuestring[0])
                m_in[n_m++] = (MergeModelInput){ jma->valuestring, 0.5f, 0.0f };
            if (jmb && cJSON_IsString(jmb) && jmb->valuestring && jmb->valuestring[0])
                m_in[n_m++] = (MergeModelInput){ jmb->valuestring, 0.5f, 0.0f };
            cJSON *jsl = cJSON_GetObjectItemCaseSensitive(body, "slices");
            if (jsl && cJSON_IsArray(jsl)) {
                for (const cJSON *it = jsl->child; it && n_sl < 16; it = it->next) {
                    const cJSON *sp = cJSON_GetObjectItemCaseSensitive(it, "path");
                    const cJSON *ss = cJSON_GetObjectItemCaseSensitive(it, "start");
                    const cJSON *se = cJSON_GetObjectItemCaseSensitive(it, "end");
                    if (cJSON_IsString(sp) && cJSON_IsNumber(ss) && cJSON_IsNumber(se))
                        sl_in[n_sl++] = (MergeLayerSlice){ sp->valuestring, (int)ss->valuedouble, (int)se->valuedouble, 1.0f };
                }
            }
            float slerp_t = 0.5f, density = 0.5f;
            cJSON *jt = cJSON_GetObjectItemCaseSensitive(body, "t");
            if (jt && cJSON_IsNumber(jt)) slerp_t = (float)jt->valuedouble;
            cJSON *jd = cJSON_GetObjectItemCaseSensitive(body, "density");
            if (jd && cJSON_IsNumber(jd)) density = (float)jd->valuedouble;

            char out_nm[200], out_path[1200];
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "merged-%s-%llu", mstr, (unsigned long long)time(NULL));
            if (srv_ends_with_ci(out_nm, ".vklm")) snprintf(out_path, sizeof out_path, "%.*s/%s", (int)dl, dest_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%.*s/%s.vklm", (int)dl, dest_dir, out_nm);

            if (srv_emit_progress(sink, "merge", out_nm, 15.0, -1.0, -1.0, -1.0, -1.0, "Streaming C23 model merge...") != 0)
                return srv_json_err(status, 499, "Cancelled.");
            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, 503, "Server is busy.");
            int mt = 0, tl = 0;
            MergeModelsOptions mo = {
                .method = method, .base_path = base_p, .out_path = out_path,
                .models = m_in, .n_models = n_m, .slices = sl_in, .n_slices = n_sl,
                .t = slerp_t, .density = density, .lambda = 1.0f, .normalize = -1, .seed = 42ULL,
                .repack = 1, .threads = lab_threads, .quiet = 1,
                .out_merged_tensors = &mt, .out_total_layers = &tl
            };
            char err[512] = "";
            int rc = vkllm_merge_models_vklm(&mo, err, sizeof err);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, 500, err[0] ? err : "Model merge failed.");

            double gb = floor(((double)convert_file_size(out_path) / 1e9) * 100.0 + 0.5) / 100.0;
            char mstem[200]; srv_stem(out_path, mstem, sizeof mstem);
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", "merge");
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "model", mstem);
            cJSON_AddNumberToObject(res, "size_gb", gb);
            cJSON_AddNumberToObject(res, "merged_tensors", mt);
            cJSON_AddNumberToObject(res, "total_layers", tl);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "auto_quant")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid source .vklm file.");
            uint64_t vt = 0, st_b = 0;
            const char *tlabel = "8g";
            cJSON *jv = cJSON_GetObjectItemCaseSensitive(body, "vram_target");
            cJSON *js = cJSON_GetObjectItemCaseSensitive(body, "size_target");
            if (jv && cJSON_IsString(jv) && jv->valuestring && jv->valuestring[0]) {
                if (vkllm_parse_byte_size(jv->valuestring, &vt) != 0)
                    return srv_json_err(status, 400, "Invalid vram_target (e.g. 8G, 6G, 4G, 500M).");
                tlabel = jv->valuestring;
            }
            if (js && cJSON_IsString(js) && js->valuestring && js->valuestring[0]) {
                if (vkllm_parse_byte_size(js->valuestring, &st_b) != 0)
                    return srv_json_err(status, 400, "Invalid size_target (e.g. 6.4G, 420M).");
                tlabel = js->valuestring;
            }
            if (vt == 0 && st_b == 0)
                return srv_json_err(status, 400, "Specify vram_target (e.g. 8G) or size_target (e.g. 420M).");

            const char *dimat = NULL, *imat = NULL;
            cJSON *jdi = cJSON_GetObjectItemCaseSensitive(body, "dense_imatrix");
            if (jdi && cJSON_IsString(jdi) && jdi->valuestring && jdi->valuestring[0]) dimat = jdi->valuestring;
            cJSON *jim = cJSON_GetObjectItemCaseSensitive(body, "imatrix");
            if (jim && cJSON_IsString(jim) && jim->valuestring && jim->valuestring[0]) imat = jim->valuestring;

            char stem[200], out_nm[200], ctag[48], out_path[1200];
            srv_stem(target_path, stem, sizeof stem);
            srv_sanitize_filename(tlabel, ctag, sizeof ctag);
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "%s-auto-%s", stem, ctag);
            if (srv_ends_with_ci(out_nm, ".vklm")) snprintf(out_path, sizeof out_path, "%.*s/%s", (int)dl, dest_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%.*s/%s.vklm", (int)dl, dest_dir, out_nm);
            if (srv_path_equal(target_path, out_path))
                return srv_json_err(status, 400, "Output path must differ from source model.");

            if (srv_emit_progress(sink, "auto_quant", out_nm, 2.0, 0.0, -1.0, -1.0, -1.0, "Solving sensitivity-guided mixed-bit plan...") != 0)
                return srv_json_err(status, 499, "Cancelled.");
            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, 503, "Server is busy.");
            SrvConvProgCtx pctx = { sink, out_nm };
            RequantOptions ro = {
                .src_path = target_path, .out_path = out_path,
                .dense_type = WT_Q4, .expert_type = -1, .keep_head = 0,
                .hadamard = 1, .hadamard_block = 64, .repack = 1,
                .dense_imatrix = dimat, .imatrix = imat,
                .vram_target_bytes = vt, .size_target_bytes = st_b,
                .threads = lab_threads, .quiet = 0,
                .progress_cb = sink ? srv_conv_progress_cb : NULL,
                .progress_user = sink ? &pctx : NULL
            };
            char err[512] = "";
            int rc = vkllm_requant_vklm(&ro, err, sizeof err);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, (sink && sink->cancelled && sink->cancelled(sink->u)) ? 499 : 500, err[0] ? err : "Auto mixed-bit quantization failed.");

            double gb = floor(((double)convert_file_size(out_path) / 1e9) * 100.0 + 0.5) / 100.0;
            char mstem[200]; srv_stem(out_path, mstem, sizeof mstem);
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", "auto_quant");
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "model", mstem);
            cJSON_AddNumberToObject(res, "size_gb", gb);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        if (!strcmp(op, "rollout")) {
            if (!target_path[0] || !file_exists(target_path))
                return srv_json_err(status, 400, "Select a valid model file for rollout generation.");
            cJSON *jvcmd = cJSON_GetObjectItemCaseSensitive(body, "verify_cmd");
            if (jvcmd && cJSON_IsString(jvcmd) && jvcmd->valuestring && jvcmd->valuestring[0])
                return srv_json_err(status, 400, "External verify_cmd is CLI-only for security; use built-in verifiers in Web Studio.");

            const char *fmt = "grpo";
            cJSON *jf = cJSON_GetObjectItemCaseSensitive(body, "format");
            if (jf && cJSON_IsString(jf) && jf->valuestring && jf->valuestring[0]) fmt = jf->valuestring;
            const char *ver = "auto";
            cJSON *jv = cJSON_GetObjectItemCaseSensitive(body, "verifier");
            if (jv && cJSON_IsString(jv) && jv->valuestring && jv->valuestring[0]) ver = jv->valuestring;
            int n_ro = 4, max_tok = 192, no_think = 1;
            float temp = 0.8f;
            cJSON *jn = cJSON_GetObjectItemCaseSensitive(body, "n");
            if (jn && cJSON_IsNumber(jn)) n_ro = (int)jn->valuedouble;
            if (n_ro < 1) n_ro = 1; else if (n_ro > 16) n_ro = 16;
            cJSON *jmt = cJSON_GetObjectItemCaseSensitive(body, "max_tokens");
            if (jmt && cJSON_IsNumber(jmt)) max_tok = (int)jmt->valuedouble;
            if (max_tok < 16) max_tok = 16; else if (max_tok > 1024) max_tok = 1024;
            cJSON *jtp = cJSON_GetObjectItemCaseSensitive(body, "temperature");
            if (jtp && cJSON_IsNumber(jtp)) temp = (float)jtp->valuedouble;
            cJSON *jnt = cJSON_GetObjectItemCaseSensitive(body, "no_think");
            if (jnt && cJSON_IsBool(jnt)) no_think = cJSON_IsTrue(jnt) ? 1 : 0;

            char stem[200], out_nm[200], out_path[1200], pfile[1200];
            srv_stem(target_path, stem, sizeof stem);
            cJSON *jon = cJSON_GetObjectItemCaseSensitive(body, "out_name");
            if (jon && cJSON_IsString(jon) && jon->valuestring && jon->valuestring[0])
                srv_sanitize_filename(jon->valuestring, out_nm, sizeof out_nm);
            else
                snprintf(out_nm, sizeof out_nm, "%s-%s-%llu", stem, fmt, (unsigned long long)time(NULL));
            if (srv_ends_with_ci(out_nm, ".jsonl")) snprintf(out_path, sizeof out_path, "%s/%s", lab_dir, out_nm);
            else snprintf(out_path, sizeof out_path, "%s/%s.jsonl", lab_dir, out_nm);

            cJSON *jpp = cJSON_GetObjectItemCaseSensitive(body, "prompts_path");
            cJSON *jpj = cJSON_GetObjectItemCaseSensitive(body, "prompts_jsonl");
            if (jpp && cJSON_IsString(jpp) && jpp->valuestring && jpp->valuestring[0]) {
                snprintf(pfile, sizeof pfile, "%s", jpp->valuestring);
            } else if (jpj && cJSON_IsString(jpj) && jpj->valuestring && jpj->valuestring[0]) {
                snprintf(pfile, sizeof pfile, "%s/%s.prompts.jsonl", lab_dir, out_nm);
                FILE *pf = fopen_utf8(pfile, "wb");
                if (!pf) return srv_json_err(status, 500, "Cannot create temporary prompts file.");
                fwrite(jpj->valuestring, 1, strlen(jpj->valuestring), pf);
                fputc('\n', pf);
                fclose(pf);
            } else {
                return srv_json_err(status, 400, "Provide prompts_jsonl or prompts_path.");
            }

            if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0)
                return srv_json_err(status, (sink->cancelled && sink->cancelled(sink->u)) ? 499 : 503, "Server is busy.");
            int use_active = (S->m != NULL && srv_path_equal(target_path, S->base.model));
            SrvConvProgCtx pctx = { sink, out_nm };
            LabRolloutOptions ro = {
                .model_path = target_path, .prompts_path = pfile, .out_path = out_path,
                .format = fmt, .verifier = ver, .verify_cmd = NULL,
                .n_rollouts = n_ro, .max_tokens = max_tok, .temperature = temp, .top_p = 0.95f, .top_k = 40,
                .no_think = no_think, .seed = 42ULL,
                .gpu_layers = (S->m && model_gpu_layers(S->m) > 0) ? 0 : 99,
                .threads = lab_threads, .quiet = 1,
                .progress_cb = sink ? srv_lab_progress_cb : NULL,
                .progress_user = sink ? &pctx : NULL
            };
            LabRolloutResult rr;
            char err[512] = "";
            int rc = vkllm_lab_rollout(use_active ? S->m : NULL, &ro, &rr, err, sizeof err);
            if (use_active) srv_radix_clear(S);
            if (sink && sink->leave_compute) sink->leave_compute(sink->u);
            if (rc != 0) return srv_json_err(status, (sink && sink->cancelled && sink->cancelled(sink->u)) ? 499 : 500, err[0] ? err : "Rollout generation failed.");

            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddStringToObject(res, "op", "rollout");
            cJSON_AddStringToObject(res, "path", out_path);
            cJSON_AddStringToObject(res, "format", fmt);
            cJSON_AddNumberToObject(res, "prompts", rr.n_prompts);
            cJSON_AddNumberToObject(res, "total_rollouts", rr.total_rollouts);
            cJSON_AddNumberToObject(res, "emitted_records", rr.emitted_records);
            cJSON_AddNumberToObject(res, "mean_reward", floor(rr.mean_reward * 1000.0 + 0.5) / 1000.0);
            cJSON_AddNumberToObject(res, "pass_rate_pct", floor(rr.pass_rate_pct * 10.0 + 0.5) / 10.0);
            cJSON_AddNumberToObject(res, "decode_tok_per_s", floor(rr.decode_tok_per_s * 10.0 + 0.5) / 10.0);
            char *out = cJSON_PrintUnformatted(res);
            cJSON_Delete(res);
            server_json_leave();
            *status = out ? 200 : 500;
            return out;
        }

        return srv_json_err(status, 400, "Unknown Model Lab operation.");
    }

    if (!strcmp(action, "browse") || !strcmp(action, "pull")) {
        cJSON *jrepo = cJSON_GetObjectItemCaseSensitive(body, "repo");
        if (!jrepo || !cJSON_IsString(jrepo) || !jrepo->valuestring || !jrepo->valuestring[0])
            return srv_json_err(status, 400, "Please enter a HuggingFace repository (e.g. unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF).");
        char clean_repo[200] = "", explicit_file[256] = "";
        if (hf_parse_repo_spec(jrepo->valuestring, clean_repo, sizeof clean_repo,
                               explicit_file, sizeof explicit_file) != 0)
            return srv_json_err(status, 400, "Invalid HuggingFace repository. Use owner/repo or paste a huggingface.co URL.");

        cJSON *jfile = cJSON_GetObjectItemCaseSensitive(body, "file");
        if (jfile && cJSON_IsString(jfile) && jfile->valuestring && jfile->valuestring[0]) {
            if (!hf_is_st_token(jfile->valuestring) && !hf_name_safe(jfile->valuestring, 1))
                return srv_json_err(status, 400, "Invalid model filename.");
            snprintf(explicit_file, sizeof explicit_file, "%s", jfile->valuestring);
        }

        HfVariant *vars = NULL;
        HfStInfo st_info;
        memset(&st_info, 0, sizeof st_info);
        int nv = 0, gated = 0;
        char ferr[384] = "";
        if (hf_fetch_variants(clean_repo, &vars, &nv, &st_info, &gated, ferr, sizeof ferr) != 0) {
            hf_st_info_free(&st_info);
            return srv_json_err(status, 502, ferr);
        }

        if (!explicit_file[0] && !strcmp(action, "pull") &&
            nv > 0 && !strncmp(vars[0].name, "__safetensors__:", 16)) {
            cJSON *jq = cJSON_GetObjectItemCaseSensitive(body, "quant");
            if (jq && cJSON_IsString(jq) && jq->valuestring && jq->valuestring[0]) {
                int tmp_wt = WT_Q4;
                const char *ql = "q4";
                if (convert_parse_quant(jq->valuestring, &tmp_wt, &ql) == 0)
                    snprintf(explicit_file, sizeof explicit_file, "__safetensors__:%s", ql);
            }
        }

        if (nv == 0 && !explicit_file[0]) {
            const char *msg = "No compatible .vklm, .gguf, or .safetensors model files found in this HuggingFace repository.";
            if (st_info.has_any_st && !st_info.has_cfg)
                msg = "This HuggingFace repository is missing config.json (it may be a LoRA adapter or raw tensor dump).";
            else if (st_info.has_any_st && !st_info.has_tok)
                msg = "This safetensors repository has no tokenizer.json (SentencePiece-only or non-text checkpoint); pick a -GGUF or -VKLM repository.";
            else if (st_info.has_any_st)
                msg = "This safetensors repository has no model.safetensors or model.safetensors.index.json.";
            int err_code = st_info.has_any_st ? 400 : 404;
            free(vars);
            hf_st_info_free(&st_info);
            return srv_json_err(status, err_code, msg);
        }

        if (!strcmp(action, "browse") || (!explicit_file[0] && nv > 1)) {
            double fg = srv_disk_free_gb(dest_dir);
            server_json_enter();
            cJSON *res = cJSON_CreateObject();
            if (res) {
                cJSON_AddBoolToObject(res, "ok", 1);
                cJSON_AddBoolToObject(res, "needs_selection", 1);
                cJSON_AddStringToObject(res, "repo", clean_repo);
                cJSON_AddStringToObject(res, "dest_dir", dest_dir);
                if (fg >= 0.0) cJSON_AddNumberToObject(res, "dest_free_gb", floor(fg * 10.0 + 0.5) / 10.0);
                if (nv > 0) cJSON_AddStringToObject(res, "recommended", vars[0].name);
                cJSON *arr = cJSON_AddArrayToObject(res, "files");
                for (int i = 0; i < nv && arr; ++i) {
                    cJSON *it = cJSON_CreateObject();
                    if (!it) continue;
                    cJSON_AddStringToObject(it, "name", vars[i].name);
                    if (vars[i].label[0])
                        cJSON_AddStringToObject(it, "label", vars[i].label);
                    else if (vars[i].size_known)
                        cJSON_AddNumberToObject(it, "size_gb", floor(((double)vars[i].size / 1e9) * 100.0 + 0.5) / 100.0);
                    cJSON_AddBoolToObject(it, "recommended", vars[i].recommended);
                    cJSON_AddItemToArray(arr, it);
                }
            }
            char *out = res ? cJSON_PrintUnformatted(res) : NULL;
            cJSON_Delete(res);
            server_json_leave();
            free(vars);
            hf_st_info_free(&st_info);
            *status = out ? 200 : 500;
            return out;
        }

        if (sink && sink->cancelled && sink->cancelled(sink->u)) {
            free(vars);
            hf_st_info_free(&st_info);
            return srv_json_err(status, 499, "Cancelled.");
        }

        const char *target_remote = explicit_file[0] ? explicit_file : vars[0].name;
        if (hf_is_st_token(target_remote)) {
            char tok_copy[260];
            snprintf(tok_copy, sizeof tok_copy, "%s", target_remote);
            free(vars);
            char *st_out = srv_pull_hf_safetensors(S, clean_repo, tok_copy, dest_dir, &st_info, gated, sink, status);
            hf_st_info_free(&st_info);
            return st_out;
        }
        hf_st_info_free(&st_info);

        uint64_t expected_bytes = 0;
        int size_known = 0;
        for (int i = 0; i < nv; ++i) {
            if (!strcmp(vars[i].name, target_remote)) {
                expected_bytes = vars[i].size;
                size_known = vars[i].size_known;
                break;
            }
        }
        int target_is_gguf = srv_ends_with_ci(target_remote, ".gguf");
        int target_is_vklm = srv_ends_with_ci(target_remote, ".vklm") || srv_ends_with_ci(target_remote, ".q4pc");
        int target_is_dflash = srv_is_dflash_file(target_remote);
        if (!target_is_gguf && !target_is_vklm && !target_is_dflash) {
            free(vars);
            return srv_json_err(status, 400, "Selected file must be a .vklm, .q4pc, .gguf, .dflash, or .dflash2 file.");
        }

        if (make_dirs(dest_dir) != 0) {
            free(vars);
            return srv_json_err(status, 500, "Cannot create destination folder. Check 'Save to folder' path and permissions.");
        }
        double free_gb = srv_disk_free_gb(dest_dir);
        if (free_gb >= 0.0 && size_known) {
            double file_gb = (double)expected_bytes / 1e9;
            double need_gb = target_is_gguf ? (file_gb * 2.05 + 1.0) : (file_gb * 1.05 + 0.5);
            if (free_gb < need_gb) {
                char derr[384];
                snprintf(derr, sizeof derr,
                         "Not enough free disk space in %.160s (%.1f GB free, need ~%.1f GB). Change 'Save to folder' to C:\\Models.",
                         dest_dir, free_gb, need_gb);
                free(vars);
                return srv_json_err(status, 400, derr);
            }
        }

        const char *leaf = strrchr(target_remote, '/');
        leaf = leaf ? leaf + 1 : target_remote;
        if (!hf_name_safe(leaf, 0)) {
            free(vars);
            return srv_json_err(status, 400, "Unsafe remote filename.");
        }

        char dest_path[1100], part_path[1120], ep[200], url[800], leaf_copy[260];
        snprintf(leaf_copy, sizeof leaf_copy, "%s", leaf);
        size_t dl = strlen(dest_dir);
        while (dl > 1 && (dest_dir[dl - 1] == '/' || dest_dir[dl - 1] == '\\')) --dl;
        snprintf(dest_path, sizeof dest_path, "%.*s/%s", (int)dl, dest_dir, leaf_copy);
        snprintf(part_path, sizeof part_path, "%s.part", dest_path);
        hf_endpoint(ep);
        snprintf(url, sizeof url, "%s/%s/resolve/main/%s", ep, clean_repo, target_remote);

        fprintf(stderr, "\nimport: downloading %s -> %s\n", url, dest_path);
        fflush(stderr);
        int dl_cancelled = 0;
        double dl_ema = 0.0;
        int dl_rc = hf_download_with_progress(url, part_path, leaf_copy, expected_bytes, size_known,
                                              0, expected_bytes, size_known, &dl_ema, sink, &dl_cancelled);
        if (dl_rc != 0) {
            srv_remove_file_utf8(part_path);
            free(vars);
            if (dl_cancelled) return srv_json_err(status, 499, "Cancelled.");
            return srv_json_err(status, 502, gated ?
                "Download failed (this repository may be gated on HuggingFace)." :
                "Download failed. Check the network connection and server console output.");
        }
        uint64_t got_bytes = convert_file_size(part_path);
        if (got_bytes == 0 || (size_known && expected_bytes > 0 && got_bytes != expected_bytes)) {
            srv_remove_file_utf8(part_path);
            free(vars);
            return srv_json_err(status, 502, "Downloaded file was incomplete or size-mismatched.");
        }
        if (srv_rename_utf8(part_path, dest_path) != 0) {
            srv_remove_file_utf8(part_path);
            free(vars);
            return srv_json_err(status, 500, "Failed to finalize downloaded model file.");
        }
        free(vars);

        char final_path[1100];
        snprintf(final_path, sizeof final_path, "%s", dest_path);
        int converted = 0;

        if (target_is_vklm) {
            (void)srv_emit_progress(sink, "validate", leaf_copy, 100.0, -1.0, -1.0, -1.0, 0.0, "Validating .vklm...");
            ModelMeta *mm = NULL; char merr[256] = "";
            if (model_meta_open(dest_path, &mm, merr, sizeof merr) != MODEL_META_OK) {
                srv_remove_file_utf8(dest_path);
                return srv_json_err(status, 400, merr[0] ? merr : "Downloaded .vklm file failed validation.");
            }
            model_meta_free(mm);
        } else if (target_is_gguf) {
            (void)srv_emit_progress(sink, "validate", leaf_copy, 100.0, -1.0, -1.0, -1.0, 0.0, "Checking downloaded .gguf...");
            ModelMeta *mm = NULL; char merr[256] = "";
            if (model_meta_open_local(dest_path, &mm, merr, sizeof merr) == MODEL_META_OK && mm) {
                model_meta_free(mm);
            } else {
                model_meta_free(mm);
                if (sink && sink->cancelled && sink->cancelled(sink->u)) {
                    srv_remove_file_utf8(dest_path);
                    return srv_json_err(status, 499, "Cancelled.");
                }
                char gstem[220], vklm_path[1100], vklm_leaf[240];
                convert_folder_stem(dest_path, gstem, sizeof gstem);
                snprintf(vklm_leaf, sizeof vklm_leaf, "%s.vklm", gstem);
                snprintf(vklm_path, sizeof vklm_path, "%.*s/%s", (int)dl, dest_dir, vklm_leaf);
                int gg_wt = gguf_pull_qtype(dest_path);
                fprintf(stderr, "import: auto-converting %s -> %s (native pre-transposed .vklm, %s)...\n",
                        dest_path, vklm_path, gg_wt == WT_Q8 ? "Q8" : "Q4");
                fflush(stderr);
                if (srv_emit_progress(sink, "convert", vklm_leaf, 0.0, 0.0, -1.0, -1.0, -1.0, "Preparing native .vklm conversion...") != 0) {
                    srv_remove_file_utf8(dest_path);
                    return srv_json_err(status, 499, "Cancelled.");
                }
                if (sink && sink->enter_compute && sink->enter_compute(sink->u) != 0) {
                    int can = sink->cancelled && sink->cancelled(sink->u);
                    srv_remove_file_utf8(dest_path);
                    return srv_json_err(status, can ? 499 : 503, can ? "Cancelled." : "Server is busy; retry in a moment.");
                }
                int conv_threads = S->base.threads > 0 ? S->base.threads : 0;
                SrvConvProgCtx pctx = { sink, vklm_leaf };
                ConvertOptions copt = {
                    .src_dir = dest_path,
                    .out_path = vklm_path,
                    .expert_type = gg_wt,
                    .dense_type = gg_wt,
                    .repack = 1,
                    .threads = conv_threads,
                    .quiet = 0,
                    .progress_cb = sink ? srv_conv_progress_cb : NULL,
                    .progress_user = sink ? &pctx : NULL
                };
                char cerr[512] = "";
                int conv_rc = vkllm_convert_gguf(&copt, cerr, sizeof cerr);
                if (sink && sink->leave_compute) sink->leave_compute(sink->u);
                if (conv_rc != 0) {
                    srv_remove_file_utf8(dest_path);
                    if (sink && sink->cancelled && sink->cancelled(sink->u))
                        return srv_json_err(status, 499, "Cancelled.");
                    return srv_json_err(status, 500, cerr[0] ? cerr : "Failed to convert downloaded .gguf model to .vklm.");
                }
                (void)srv_emit_progress(sink, "validate", vklm_leaf, 100.0, -1.0, -1.0, -1.0, 0.0, "Validating converted .vklm...");
                ModelMeta *vm = NULL; char verr[256] = "";
                if (model_meta_open(vklm_path, &vm, verr, sizeof verr) != MODEL_META_OK) {
                    srv_remove_file_utf8(vklm_path);
                    srv_remove_file_utf8(dest_path);
                    return srv_json_err(status, 500, verr[0] ? verr : "Converted .vklm failed validation.");
                }
                model_meta_free(vm);
                srv_remove_file_utf8(dest_path); /* keep only 1 fast native file on disk */
                snprintf(final_path, sizeof final_path, "%s", vklm_path);
                converted = 1;
            }
        }

        char stem[256];
        srv_stem(final_path, stem, sizeof stem);
        double final_gb = floor(((double)convert_file_size(final_path) / 1e9) * 100.0 + 0.5) / 100.0;
        server_json_enter();
        cJSON *res = cJSON_CreateObject();
        if (res) {
            cJSON_AddBoolToObject(res, "ok", 1);
            cJSON_AddBoolToObject(res, "converted", converted);
            cJSON_AddStringToObject(res, "path", final_path);
            cJSON_AddStringToObject(res, "model", stem);
            cJSON_AddNumberToObject(res, "size_gb", final_gb);
        }
        char *out = res ? cJSON_PrintUnformatted(res) : NULL;
        cJSON_Delete(res);
        server_json_leave();
        *status = out ? 200 : 500;
        return out;
    }

    return srv_json_err(status, 400, "Unknown model import action.");
}
typedef struct {
    int serve, initialized_workers, logits_test, fast_always, mtp_out, calibration_threads;
    const GpuCatalogDevice *device;
    int silent_plan; /* classify preview failures without interleaving diagnostics */
} AutoRuntimeInput;

/* Detect by magic, not extension, before entering managed discovery.
   Preserve the normal fallback for model paths relative to the config. */
static int gguf_local_target(Settings *s,const char *cfg_file) {
    if (!s->model[0]) return 0;
    if (model_path_has_gguf_magic(s->model)) return 1;
    if (!cfg_file[0] || file_exists(s->model) || s->model[0]=='/' || s->model[0]=='\\' || s->model[1]==':') return 0;
    const char *a=strrchr(cfg_file,'/'), *b=strrchr(cfg_file,'\\');
    if (b && (!a || b>a)) a=b;
    if (!a) return 0;
    char path[sizeof s->model];
    int n=snprintf(path,sizeof path,"%.*s%s",(int)(a-cfg_file+1),cfg_file,s->model);
    if (n<0 || (size_t)n>=sizeof path || !model_path_has_gguf_magic(path)) return 0;
    memcpy(s->model,path,(size_t)n+1);return 1;
}
static int gguf_setting_conflict(const Settings *s,int lfm2) {
    (void)lfm2;
    return (s->gpu_experts>0 && opt_is_set(find_opt("gpu_experts"))) ||
        (s->gpu_expert_cache>0 && opt_is_set(find_opt("gpu_expert_cache"))) ||
        s->draft_model[0] || s->solospec[0] || s->kv_ssd[0] || s->kv_sparse_pages ||
        s->skip_inputs || (s->control_vector[0] && s->control_vector_scale!=0) ||
        s->quest_pages || s->spec_cost || s->copy_index || s->sustained_policy ||
        s->grammar_head || s->tools[0] || (s->mtp && g_set[find_opt("mtp")]==AUTO_SRC_CLI);
}

static AutoInputs current_inputs(const Settings *s,const AutoGpuDecision *gate,const AutoRuntimeInput *run) {
    AutoInputs in={0};
#define INPUT(out,field) in.out=(AutoInputInt){s->field,g_set[find_opt(#field)]}
    INPUT(context,context); INPUT(slots,max_slots); INPUT(batch,batch);
    INPUT(preload,preload); INPUT(engram,engram_cache); INPUT(layers,gpu_layers); INPUT(prefill,gpu_prefill_only);
#undef INPUT
    in.kv=(AutoInputInt){loader_kv(s->kv_type),g_set[find_opt("kv_type")]};
    in.ram_budget=s->ram_budget; in.budget_origin=g_set[find_opt("ram_budget")];
    in.server_snapshots=run->serve; in.admission=gate;
    in.typed=1; in.device=run->device;
    in.model=loader_options(s,run->serve,run->logits_test,run->fast_always,run->mtp_out);
    in.threads=run->initialized_workers>0?run->initialized_workers:s->threads>0?s->threads:cpu_count();
    if (in.threads>256) in.threads=256;
    if (in.threads<1) in.threads=1;
    in.pool_fixed=run->initialized_workers>0;
    in.calibration_threads=run->calibration_threads;
    in.prefix=s->prefix_cache; in.vision=s->vision;
#define ORIGIN(out,key) in.out=g_set[find_opt(key)]
    ORIGIN(repack_origin,"repack"); ORIGIN(repack_experts_origin,"repack_experts"); ORIGIN(fast_origin,"fast_scores");
    ORIGIN(prefix_origin,"prefix_cache"); ORIGIN(mtp_origin,"mtp");
    ORIGIN(experts_origin,"gpu_experts"); ORIGIN(expert_cache_origin,"gpu_expert_cache");
    ORIGIN(draft_gpu_origin,"draft_gpu_layers"); ORIGIN(draft_origin,"draft_model");
    ORIGIN(threads_origin,"threads"); ORIGIN(gpu_head_origin,"gpu_head");
#undef ORIGIN
    if (run->fast_always) in.fast_origin=AUTO_SRC_CLI;
    if (run->mtp_out) in.mtp_origin=AUTO_SRC_CLI;
    return in;
}

/* Reprice the existing CPU configuration against the same host snapshot.
   No second device probe or speculative open of an old draft path. */
static void advice_baseline(const Settings *s,const ModelMeta *meta,const Hardware *hw) {
    if (s->gpu_layers || s->gpu_prefill_only || s->draft_gpu_layers || *s->draft_model ||
        *s->solospec || *s->control_vector || model_meta_gguf_info(meta)) {
        fputs("Existing route peak unavailable. Comparing settings only.\n",stderr);
        return;
    }
    AutoGpuDecision cpu={0};
    AutoRuntimeInput run={0};
    AutoInputs in=current_inputs(s,&cpu,&run);
    /* Freeze even the generated and default values for this estimate. */
    in.layers.origin=in.prefill.origin=in.context.origin=in.batch.origin=in.slots.origin=
        in.preload.origin=in.engram.origin=in.kv.origin=in.budget_origin=AUTO_SRC_INI;
    in.threads_origin=in.mtp_origin=in.fast_origin=in.repack_origin=in.prefix_origin=
        in.experts_origin=in.expert_cache_origin=in.draft_gpu_origin=AUTO_SRC_INI;
    in.repack_experts_origin=AUTO_SRC_CLI;
    AutoPlan current;
    auto_plan_effective(hw,meta,s->model,"",&in,&current);
    if (current.error) {
        fprintf(stderr,"Current CPU settings: %s\n",current.error);
        auto_print_pressure(&current,&in,model_meta_info(meta),stderr);
    } else {
        fprintf(stderr,"Current CPU settings: estimated host peak %.2f GiB%s\n",
                current.costs.shared_peak/1073741824.,
                current.costs.fit==AUTO_FIT_FEASIBLE?".":" (incomplete estimate).");
    }
}

/* One plan transaction for preview, printing, persistence and use. Apply to a
   private settings copy, validate every key/value, and only then publish it. */
/* Permission for one request only. Do not change the draft, placement,
   adaptive-depth pin, or any setting persisted by ordinary Auto. */
static const char *auto_df_exclusion(const Settings *s, const ModelMeta *meta, const AutoPlan *p) {
    const VkllmHeader *h = model_meta_header(meta);
    if (!h || (h->cfg[C_FAMILY] != FAMILY_QWEN35 && h->cfg[C_FAMILY] != FAMILY_QWEN4))
        return "requires a Qwen3.5 or Qwen4 target";
    if (!s->draft_model[0] || !p->costs.bytes.draft_mapped || draft_file_is_model(s->draft_model))
        return "requires a priced DFlash sidecar";
    if (s->gpu_layers || s->draft_gpu_layers || s->gpu_prefill_only)
        return "requires CPU target and draft with GPU prefill off";
    /* Every DFlash plan keeps SIDECAR unknown until the actual tensors
       load, even after its header and retained buffers have been priced.
       This controller adds no reservation. Never erase the unknown bit,
       relax placement, or infer fit from missing host data. */
    const AutoCosts *c = &p->costs;
    if (c->bytes.unknown & MODEL_MEM_MEDIA) return "unpriced image workspace, use --vision off for text";
    if (!c->available_known || !c->capacity_known || !c->bytes.draft ||
        (c->fit != AUTO_FIT_FEASIBLE && !(c->fit == AUTO_FIT_UNKNOWN &&
          c->bytes.unknown == MODEL_MEM_SIDECAR && c->shared_peak <= c->host_available &&
          c->shared_peak <= c->host_capacity)))
        return "missing host data, unpriced memory or infeasible plan";
    if (!s->dflash_adapt && opt_is_set(find_opt("dflash_adapt"))) return "dflash_adapt is pinned off";
    if (s->dflash_block != 0 && s->dflash_block != 4) return "requires block 4 (or default)";
    if (s->temperature != 0 || strcmp(s->effort,"off") || s->fast_scores || s->skip_inputs)
        return "requires --temp 0 --effort off --fast-scores off --skip-inputs 0";
    if (s->copy_ahead || s->copy_index || s->spec_cost)
        return "disable copy_ahead, copy_index and spec_cost for this comparison";
    if (s->tools[0] || s->solospec[0] || s->control_vector[0] || s->kv_sparse_pages || s->kv_ssd[0])
        return "requires plain CLI text without tools, adapters or paged KV";
    return NULL;
}

enum { AD_AUTO=1, AD_CODING, AD_PROSE };

/* Only select a controller for an already priced CPU route. Never load a
   second producer, infer a file name, or turn a request into a saved rule. */
static const char *auto_draft_select(Settings *s,const ModelMeta *meta,const Hardware *hw,AutoPlan *p) {
    const VkllmHeader *h=model_meta_header(meta);
    const AutoCosts *c=&p->costs;
    int df=!!s->draft_model[0];
    if (!h || model_meta_gguf_info(meta) || (h->cfg[C_FAMILY]!=FAMILY_QWEN35 && h->cfg[C_FAMILY]!=FAMILY_QWEN4))
        return "requires a native Qwen3.5 or Qwen4 text model";
    if (hw->fake || s->gpu_layers || s->draft_gpu_layers || s->gpu_prefill_only)
        return "requires real CPU hardware and CPU-only placement";
    if (df && (!c->bytes.draft_mapped || !c->bytes.draft || draft_file_is_model(s->draft_model)))
        return "expected a priced DFlash sidecar";
    if (!c->available_known || !c->capacity_known ||
        (c->fit!=AUTO_FIT_FEASIBLE && !(df && c->fit==AUTO_FIT_UNKNOWN &&
         c->bytes.unknown==MODEL_MEM_SIDECAR && c->shared_peak<=c->host_available &&
         c->shared_peak<=c->host_capacity)))
        return "insufficient memory evidence for draft selection";
    if (p->nnotes>=AUTO_MAX_NOTES) return "no room for draft decision";
    char *note=p->notes[p->nnotes++];
    size_t cap=sizeof p->notes[0];
    if (!df && !s->mtp) {
        snprintf(note,cap,"Draft policy: plain CPU decode. No external draft and native MTP is absent, disabled, over budget or the request is short.");
        return NULL;
    }
    int pinned=opt_is_set(find_opt(df?"dflash_adapt":"mtp_adapt")) ||
               opt_is_set(find_opt(df?"dflash_block":"draft_tokens"));
    int *adaptive=df?&s->dflash_adapt:&s->mtp_adapt;
    if (!pinned) {
        *adaptive=s->auto_draft==AD_PROSE;
        if (s->auto_draft==AD_AUTO && s->max_tokens>=64 && !opt_is_set(find_opt("spec_cost")))
            s->spec_cost=1;
    }
    snprintf(note,cap,"Draft policy: %s, %s%s. %s%s",
             df?"explicit DFlash":"native MTP",
             s->spec_cost?"compare committed cost with plain during this request":
             *adaptive?"acceptance-adaptive depth":"fixed configured depth",
             pinned?" (manual settings retained)":"",
             df?"Sidecar requires live validation. ":"","No saved winner or speed guarantee.");
    return NULL;
}

static int resolve_auto(Settings *s, const Hardware *hw, const ModelMeta *meta,
                        const AutoGpuPins *pins,const AutoGpuDecision *gate,const AutoRuntimeInput *run,
                        int decision_mode,int max_state,AutoPlan *p) {
    AutoInputs in=current_inputs(s,gate,run);
    if (s->auto_draft) {
        const VkllmHeader *h=model_meta_header(meta);
        int native=h && h->cfg[C_MTP_LAYERS]>0 && model_meta_find(meta,"mtp.pre_fc_norm_embedding.weight");
        if (!native && in.model.mtp && opt_is_set(find_opt("mtp"))) {
            memset(p,0,sizeof *p); p->error="requested native MTP is absent";
            if (!run->silent_plan) fprintf(stderr,"auto-draft: %s\n",p->error);
            return -1;
        }
        if (!native || s->draft_model[0] ||
            (s->max_tokens<4*COST_RUN+2 && !opt_is_set(find_opt("mtp")))) in.model.mtp=0;
    }
    if (model_meta_gguf_info(meta)) {
        const VkllmHeader *gh=model_meta_header(meta);
        int lfm2=model_meta_gguf_info(meta)->lfm2;
        int gg_raw_only=gh && (gh->cfg[C_CHAT] & CHAT_STYLE_MASK)==2;
        if ((gg_raw_only && run->serve) || (pins->draft_layers.pinned && pins->draft_layers.value!=0) ||
            gguf_setting_conflict(s,lfm2) || decision_mode || run->fast_always) {
            memset(p,0,sizeof *p);p->error=gg_raw_only && run->serve ?
                "base GGUF model has no chat template and cannot be served" :
                "unsupported direct GGUF draft, adapter, sparse KV or tools options";
            if (!run->silent_plan) fprintf(stderr,"autopilot: %s\n",p->error);
            return -1;
        }
        in.model.mtp=0;
        in.vision=0;in.calibration_threads=0;
    }
    int cap_ctx=decision_mode && max_state>0 && max_state<INT_MAX-3072 ? max_state+3072 : INT_MAX;
    int min_batch=decision_mode && !env_get("DECIDE_KEEP_BATCH") ? 512 : 0;
    in.decision_min_batch=min_batch;
    if (decision_mode) {
        if ((s->context>cap_ctx && opt_is_set(find_opt("context"))) ||
            (s->batch<min_batch && opt_is_set(find_opt("batch"))) ||
            (s->mtp && opt_is_set(find_opt("mtp"))) ||
            (s->draft_model[0] && opt_is_set(find_opt("draft_model"))) ||
            (s->fast_scores && opt_is_set(find_opt("fast_scores"))) ||
            (s->skip_inputs!=0 && opt_is_set(find_opt("skip_inputs")))) {
            fprintf(stderr,"autopilot: explicit context, batch, or drafting/scoring setting conflicts with decision mode\n");
            return -1;
        }
        if (in.context.value>cap_ctx) in.context.value=cap_ctx;
        if (in.batch.value<min_batch) in.batch.value=min_batch;
        in.model.mtp=0; in.model.fast_scores=0; in.model.skip_inputs=0;
        in.model.draft_model=""; in.model.draft_gpu_layers=0;
        in.prefix=0;
    }
    auto_plan_effective(hw,meta,s->model,decision_mode?"":s->draft_model,&in,p);
    if(bind_gpu_plan(p,pins,gate,run->silent_plan)) {
        if (!run->silent_plan) auto_print_pressure(p,&in,meta?model_meta_info(meta):NULL,stderr);
        return -1;
    }
    const char *tracked[]={"context","batch","threads","max_slots","kv_type","ram_budget","preload","engram_cache","prefix_cache","repack",
        "gpu_layers","gpu_device","gpu_prefill_only","draft_gpu_layers","draft_model","gpu_experts","gpu_expert_cache","mtp","draft_tokens","draft_words","draft_words_strict","draft_words_adapt","fast_scores","skip_inputs"};
    _Static_assert(sizeof tracked / sizeof tracked[0] <= AUTO_MAX_ITEMS, "tracked keys must fit the Auto plan");
    for(size_t j=0;j<sizeof tracked/sizeof tracked[0];++j) {
        int i=0,k=find_opt(tracked[j]); while(i<p->n && strcmp(tracked[j],p->item[i].key)) ++i;
        if(i<p->n) continue;
        if(k<0 || i>=AUTO_MAX_ITEMS) goto fail;
        AutoItem *it=&p->item[p->n++]; memset(it,0,sizeof *it);
        snprintf(it->key,sizeof it->key,"%s",tracked[j]);
        if(format_opt(s,k,it->val,sizeof it->val)) goto fail;
        it->is_str=OPTS[k].type==T_STR; it->origin=g_set[k];
        snprintf(it->why,sizeof it->why,"%s; no hardware rule replaces this setting",auto_origin_name(it->origin));
    }
    Settings staged=*s; AutoOrigin origins[N_OPTS]; memcpy(origins,g_set,sizeof origins);
    for(int i=0;i<p->n;++i) {
        AutoItem *it=&p->item[i]; int k=find_opt(it->key); if(k<0) goto fail;
        if(g_set[k]>=AUTO_SRC_PROFILE) {
            char chosen[sizeof it->val]; if(format_opt(s,k,chosen,sizeof chosen)) goto fail;
            if(strcmp(chosen,it->val))
                snprintf(it->why,sizeof it->why,"%s takes precedence over candidate %.110s",auto_origin_name(g_set[k]),it->val[0]?it->val:"(empty)");
            else if (!strstr(it->why,"candidate") && !strstr(it->why,"route not authorized"))
                snprintf(it->why,sizeof it->why,"%s retained; used as a planning constraint",auto_origin_name(g_set[k]));
            strcpy(it->val,chosen); it->origin=g_set[k];
        }
        if(decision_mode) {
            const char *forced=NULL; char number[32];
            if(!strcmp(it->key,"context") && strtoll(it->val,NULL,10)>cap_ctx) { snprintf(number,sizeof number,"%d",cap_ctx); forced=number; }
            if(!strcmp(it->key,"batch") && strtoll(it->val,NULL,10)<min_batch) { snprintf(number,sizeof number,"%d",min_batch); forced=number; }
            if(!strcmp(it->key,"mtp") || !strcmp(it->key,"fast_scores")) forced="off";
            if(!strcmp(it->key,"draft_model")) forced="";
            if(!strcmp(it->key,"skip_inputs")) forced="0";
            if(forced && strcmp(forced,it->val)) {
                snprintf(it->why,sizeof it->why,"decision workload rejects candidate %.108s",it->val[0]?it->val:"(empty)");
                strcpy(it->val,forced); it->origin=AUTO_SRC_RULE;
            }
        }
        it->is_str=OPTS[k].type==T_STR;
        if(parse_opt(&staged,k,it->val)) goto fail;
        origins[k]=it->origin;
    }
    if((staged.gpu_layers && !(gate->allowed&AUTO_GPU_DECODE)) ||
       (staged.gpu_prefill_only && !(gate->allowed&AUTO_GPU_PREFILL_ONLY)) ||
       (staged.draft_gpu_layers && !(gate->allowed&AUTO_GPU_DRAFT))) goto fail;
    if (p->nnotes >= AUTO_MAX_NOTES) goto fail;
    snprintf(p->notes[p->nnotes++],sizeof p->notes[0],"GPU admission: %s. Allowed decode=%d, prompt-only=%d, draft=%d; loader verifies device identity before live use.",
             gate->reason ? gate->reason : "no evidence",!!(gate->allowed&AUTO_GPU_DECODE),
             !!(gate->allowed&AUTO_GPU_PREFILL_ONLY),!!(gate->allowed&AUTO_GPU_DRAFT));
    if (staged.auto_df_pilot) {
        const char *why = hw->fake ? "simulated hardware" : auto_df_exclusion(&staged,meta,p);
        if (p->nnotes >= AUTO_MAX_NOTES) goto fail;
        staged.auto_df_pilot = !why;
        snprintf(p->notes[p->nnotes++],sizeof p->notes[0],"DFlash pilot %s. %s",
                 why ? "inactive" : "eligible", why ? why :
                 "One request, 1..3 guesses within loaded limits. Sidecar needs live validation. No tuning history.");
    }
    if (staged.auto_draft) {
        const char *why=auto_draft_select(&staged,meta,hw,p);
        if (why) {
            p->error=why; p->n=p->nnotes=0;
            if (!run->silent_plan) fprintf(stderr,"auto-draft: %s\n",why);
            return -1;
        }
    }
    *s=staged; memcpy(g_set,origins,sizeof origins); return 0;
fail:
    p->tier=p->error="incomplete or unauthorized effective Auto plan"; p->n=p->nnotes=0;
    if (!run->silent_plan) fprintf(stderr,"autopilot: %s\n",p->error);
    return -1;
}

static int apply_auto_profile(Settings *s,const AutoGpuCollection *collection,AutoProfile profile,
                              int profile_cli,int auto_explain,int verbose,int *learned_q4_threads) {
    AutoCalRecord history={0};AutoCalStatus st=auto_cal_read(collection,profile,&history);
    int cap=collection->hw.threads;
    if(profile==CAL_BATTERY && collection->hw.cores>0)
        cap=collection->hw.cores/2>0?collection->hw.cores/2:1;
    /* A synthetic CPU Q4 kernel can select a CPU thread preference;
       it cannot predict a mixed/GPU workload, batch capacity, quality,
       model tok/s or energy. Never bypass feasibility or explicit pins. */
    *learned_q4_threads=st==CAL_MATCH && !collection->hw.fake && !collection->decision.allowed ?
        auto_cal_threads(&history,profile,cap):0;
    int threads=profile==CAL_BATTERY?cap:0;
    if(threads>0) {char v[32];snprintf(v,sizeof v,"%d",threads);
        if(set_opt(s,find_opt("threads"),v,AUTO_SRC_PROFILE))return 1;}
    if(profile==CAL_QUALITY &&
       (set_opt(s,find_opt("fast_scores"),"off",AUTO_SRC_PROFILE) ||
        set_opt(s,find_opt("skip_inputs"),"0",AUTO_SRC_PROFILE)))return 1;
    if(verbose && (profile_cli || auto_explain || st==CAL_MATCH))
        fprintf(stderr,"auto profile %s: history %s; %s; manual settings take precedence\n",
            auto_profile_name(profile),auto_cal_status(st),*learned_q4_threads?
            "low-spread CPU Q4 sample; checking applicability against model options":
            st==CAL_MATCH?"no applicable confident comparison; profile/hardware fallback":"profile/hardware fallback");
    return 0;
}

/* Use the same conservative calibration applicability gate for live Auto and
   offline per-model scenarios. A hardware-kernel sample is not model timing. */
static int apply_cpu_q4_preference(Settings *s,const ModelMeta *meta,int learned,int decision,
                                   AutoRuntimeInput *run) {
    const ModelFileInfo *fi=model_meta_info(meta);
    if (model_meta_gguf_info(meta) || learned<=0 || run->initialized_workers || opt_is_set(find_opt("threads")) ||
        decision || fi->has_jev || s->repack || s->skip_inputs ||
        (s->mtp && fi->has_mtp) || run->mtp_out || s->draft_model[0] || s->solospec[0] || fi->experts)
        return 0;
    const VkllmTensor *g=model_meta_find(meta,"layers.0.mlp.gate_proj.weight");
    const VkllmTensor *d=model_meta_find(meta,"layers.0.mlp.down_proj.weight");
    if (!g || !d || g->ndim!=2 || d->ndim!=2 || g->type!=WT_Q4 || d->type!=WT_Q4 ||
        g->shape[1]%512 || d->shape[1]%512) return 0;
    char number[32]; snprintf(number,sizeof number,"%d",learned);
    if (set_opt(s,find_opt("threads"),number,AUTO_SRC_PROFILE)) return -1;
    run->calibration_threads=learned;
    return 0;
}

/* Offline forecast is a separate terminal command. Plan with the existing
   effective settings resolver, but do not enter the managed discovery path.
   Every model/row starts from the same settings and provenance snapshot. */
typedef struct {
    int enabled, json, prompt_tokens, cached_tokens;
    const char *catalog_path;
    FcBandwidth bandwidth;
} ForecastCLI;
typedef struct { int json, error; cJSON *root; } ForecastReport;

static int forecast_count(const char *s,int *out) {
    int v=0;
    if (!s || !*s) return -1;
    for (;*s;++s) {
        if (*s<'0'||*s>'9' || v>(INT_MAX-(*s-'0'))/10) return -1;
        v=v*10+(*s-'0');
    }
    *out=v;
    return 0;
}
static int forecast_bandwidth(const char *s,FcBandwidth *out) {
    char *end;
    errno=0;
    double g=strtod(s,&end);
    if (errno || end==s || *end || !isfinite(g) || g<=0 || g>DBL_MAX/1e9) return -1;
    double b=g*1e9; /* The only GB -> bytes conversion in this path. */
    if (!isfinite(b) || b<=0) return -1;
    *out=(FcBandwidth){b,FC_BW_ASSUMED};
    return 0;
}

static void fr_child(ForecastReport *r,cJSON *parent,const char *key,cJSON *item) {
    if (!item || !(key?cJSON_AddItemToObject(parent,key,item):cJSON_AddItemToArray(parent,item))) {
        cJSON_Delete(item);
        r->error=1;
    }
}
static cJSON *fr_container(ForecastReport *r,cJSON *parent,const char *key,int array) {
    if (!r->json || r->error) return NULL;
    cJSON *item=array?cJSON_CreateArray():cJSON_CreateObject();
    fr_child(r,parent,key,item);
    return r->error?NULL:item;
}
static void fr_s(ForecastReport *r,cJSON *p,const char *key,const char *val) {
    if (r->json) {
        if (!r->error) fr_child(r,p,key,val?cJSON_CreateString(val):cJSON_CreateNull());
    } else if (val) {
        /* Avoid sending terminal control bytes from supplied catalog paths. */
        for (const unsigned char *c=(const unsigned char *)val; *c; ++c)
            if (*c<32 || *c==127) { char clean[4400]; gpu_text(clean,sizeof clean,val); printf("  %s: %s\n",key,clean); return; }
        printf("  %s: %s\n",key,val);
    } else printf("  %s: unknown\n",key);
}
static void fr_u(ForecastReport *r,cJSON *p,const char *key,uint64_t val,int known) {
    if (!known) { fr_s(r,p,key,NULL); return; }
    if (r->json) {
        if (r->error) return;
        char n[32];
        /* cJSON numbers are doubles; preserve exact byte counts on the wire. */
        snprintf(n,sizeof n,"%"PRIu64,val);
        fr_child(r,p,key,cJSON_CreateRaw(n));
    } else printf("  %s: %"PRIu64"\n",key,val);
}
static void fr_number(ForecastReport *r,cJSON *p,const char *key,double value,int known) {
    if (!known) { fr_s(r,p,key,NULL); return; }
    if (r->json) {
        if (!r->error) fr_child(r,p,key,cJSON_CreateNumber(value));
    } else printf("  %s: %.8g\n",key,value);
}
static void fr_bool(ForecastReport *r,cJSON *p,const char *key,int value) {
    if (!r->json) fr_s(r,p,key,value?"yes":"no");
    else if (!r->error) fr_child(r,p,key,cJSON_CreateBool(value!=0));
}
static const char *forecast_fit(AutoFit fit) {
    switch (fit) {
        case AUTO_FIT_FEASIBLE:return "feasible estimate";
        case AUTO_FIT_INFEASIBLE:return "infeasible with the priced options";
        case AUTO_FIT_UNSUPPORTED:return "unsupported";
        default:return "unknown";
    }
}
static const char *forecast_kv(FcKvFormat f) {
    return f==FC_KV_Q8?"q8":f==FC_KV_Q4?"q4":f==FC_KV_BIPHASIC?"biphasic":"f16";
}
static const char *forecast_meta_state(ModelMetaStatus s) {
    switch (s) {
        case MODEL_META_OK:return "validated directory";
        case MODEL_META_ABSENT:return "missing";
        case MODEL_META_UNSUPPORTED:return "unsupported format";
        case MODEL_META_MALFORMED:return "malformed directory";
        case MODEL_META_NOMEM:return "insufficient memory to inspect";
        default:return "unreadable";
    }
}
static const char *forecast_pull_state(PullMetaState s) {
    switch (s) {
        case PULL_META_VALID:return "validated directory";
        case PULL_META_MISSING:return "missing";
        case PULL_META_SIZE_MISMATCH:return "size mismatch";
        case PULL_META_UNSUPPORTED:return "unsupported format";
        case PULL_META_MALFORMED:return "malformed directory";
        case PULL_META_NON_MODEL:return "not a target model";
        case PULL_META_NOMEM:return "insufficient memory to inspect";
        default:return "unreadable";
    }
}
static void fr_bytes(ForecastReport *r,cJSON *p,const char *key,FcBytes b) {
    fr_u(r,p,key,b.value,b.why==FC_KNOWN);
}
static const char *forecast_rate_reason(FcAvailability a) {
    switch (a) {
        case FC_KNOWN: return NULL;
        case FC_NO_BANDWIDTH: return "no assumed local bandwidth";
        case FC_NO_TRAFFIC: return "no modeled traffic";
        case FC_NEEDS_OBSERVATION: return "needs matched observations";
        case FC_NOT_MODELED: return "not modeled";
        default: return "incomplete traffic or transfer information";
    }
}
/* Same limits as quest_select, for one ordinary row only. Windowed/indexed
   consumers still follow the adapter's own visibility; the selection scan
   and SSD traffic are not part of the target weight/KV byte subtotal. */
static uint32_t forecast_selected_kv(int qsp,int n) {
    if (qsp<=0) return 0;
    if (qsp>256) qsp=256;
    return n/16>8+qsp?(uint32_t)((8+qsp)*16+n%16):0;
}
static void forecast_traffic(ForecastReport *r,cJSON *obj,const Settings *s,const ModelMeta *m,
                             const AutoCosts *cost,const ForecastCLI *cli,int table) {
    if (model_meta_gguf_info(m)) {
        if (table) puts("  --          --          --   direct GGUF traffic/speed model not available");
        else {
            fr_s(r,obj,"target_traffic_status","unsupported");
            fr_s(r,obj,"target_traffic_reason","direct GGUF has a checked CPU memory ledger but no traffic/speed model");
        }
        return;
    }
    const int32_t *cfg=model_meta_header(m)->cfg;
    const int vok=cfg[C_VOCAB];
    /* Match generate()'s ordinary, unmasked CPU policy. Tool presence can
       change request eligibility; never assume it permits approximate scores. */
    int wants=s->fast_scores && !s->tools[0] && s->presence_penalty>=0 &&
        (s->temperature<=0 || (s->top_k>=1 && s->top_k<=40 && s->top_k<vok));
    FcModelPass pass={.rows=1,.scored_rows=1,.context=(uint32_t)s->context,
        .kv=(FcKvFormat)cost->bytes.kv_format,
        .shortlist=wants && vok>=32768?1024u:0u,
        .selected_kv=forecast_selected_kv(s->kv_sparse_pages,s->context),
        .local_bw=cli->bandwidth,
        .include_storage=!!s->kv_ssd[0]};
    FcModelResult fc;
    FcModelStatus status=fc_forecast_model(m,&pass,&fc);
    if (status!=FC_MODEL_OK && status!=FC_MODEL_PARTIAL) {
        if (table) printf("  --          --          --   %s\n",fc.reason);
        else {
            fr_s(r,obj,"target_traffic_status",status==FC_MODEL_UNSUPPORTED?"unsupported":"unavailable");
            fr_s(r,obj,"target_traffic_reason",fc.reason);
        }
        return;
    }
    const FcResult *a=&fc.traffic;
    if (table) {
        printf("  %-10s",cost->bytes.kv_attention?
               (cost->bytes.kv_auto_bound?"f16 (auto)":forecast_kv(fc.effective_kv)):"none");
        const FcBound *x=&a->minimum_traffic;
        if (x->total.why==FC_KNOWN) printf("  %10.3f",x->total.value/1073741824.0);
        else printf("  %10s","unknown");
        if (x->memory_passes_s.why==FC_KNOWN) printf("  %10.3f",x->memory_passes_s.value);
        else printf("  %10s","unknown");
        if (status==FC_MODEL_PARTIAL) printf("   %s",fc.reason);
        putchar('\n');
        return;
    }
    fr_s(r,obj,"target_traffic_status",status==FC_MODEL_PARTIAL?"partial":"modeled");
    if (status==FC_MODEL_PARTIAL) fr_s(r,obj,"target_traffic_reason",fc.reason);
    fr_s(r,obj,"target_head",a->native_head.why!=FC_KNOWN?"unknown":
         pass.shortlist && !fc.shortlist_fallback && a->q2_screen.why==FC_KNOWN && a->q2_screen.value?
             "conditional Q2 shortlist + exact rescoring (allocation required)":
             s->tools[0]?"full-score scenario (tool/mask state not forecast)":"full");
    fr_s(r,obj,"kv_format",cost->bytes.kv_attention?forecast_kv(fc.effective_kv):"not used");
    if (cost->bytes.kv_auto_bound)
        fr_s(r,obj,"kv_format_reason","kv_type=auto; f16 scenario, runtime format may differ");
    fr_bool(r,obj,"shortlist_fallback",fc.shortlist_fallback);
    fr_bool(r,obj,"kv_format_fallback",fc.kv_fallback);
    fr_u(r,obj,"selected_kv_positions",pass.selected_kv,pass.selected_kv!=0);
    if (pass.selected_kv)
        fr_s(r,obj,"selected_kv_reason","only eligible full, non-indexed attention; selection scan excluded");
    if (s->skip_inputs>0) fr_s(r,obj,"projection_reason","full logical projections; optional input skipping is not modeled");
    if (pass.include_storage) fr_s(r,obj,"storage_reason","KV paging may spill; per-pass SSD bytes and service time unknown");
    cJSON *b=fr_container(r,obj,"logical_bytes_per_target_pass",0);
    fr_bytes(r,b,"body",a->body); fr_bytes(r,b,"final_mixer",a->final_mixer);
    fr_bytes(r,b,"input_embedding",a->input_embedding); fr_bytes(r,b,"native_head",a->native_head);
    fr_bytes(r,b,"q2_screen",a->q2_screen); fr_bytes(r,b,"engrams",a->engram);
    fr_bytes(r,b,"per_layer_embedding",a->per_layer_embedding); fr_bytes(r,b,"unresolved",a->unresolved);
    fr_bytes(r,b,"expert_union_min",a->expert_union_min); fr_bytes(r,b,"expert_union_max",a->expert_union_max);
    fr_bytes(r,b,"kv_read",a->kv_read); fr_bytes(r,b,"kv_write",a->kv_write);
    fr_bytes(r,b,"recurrent_read",a->recurrent_read); fr_bytes(r,b,"recurrent_write",a->recurrent_write);
    fr_bytes(r,b,"index_read",a->index_read); fr_bytes(r,b,"index_write",a->index_write);
    fr_bytes(r,b,"total_min",a->minimum_traffic.total); fr_bytes(r,b,"total_max",a->maximum_traffic.total);
    cJSON *t=fr_container(r,obj,"conditional_target_passes_per_second",0);
    FcRate lo=a->maximum_traffic.memory_passes_s,hi=a->minimum_traffic.memory_passes_s;
    fr_number(r,t,"local_min",lo.value,lo.why==FC_KNOWN);
    fr_number(r,t,"local_max",hi.value,hi.why==FC_KNOWN);
    if (hi.why!=FC_KNOWN) fr_s(r,t,"local_unknown_reason",forecast_rate_reason(hi.why));
    FcRate serial=a->minimum_traffic.serialized_passes_s, overlap=a->minimum_traffic.overlap_passes_s;
    fr_number(r,t,"serialized_at_minimum_traffic",serial.value,serial.why==FC_KNOWN);
    fr_number(r,t,"ideal_overlap_at_minimum_traffic",overlap.value,overlap.why==FC_KNOWN);
    if (serial.why!=FC_KNOWN) fr_s(r,t,"combined_unknown_reason",forecast_rate_reason(serial.why));
    fr_s(r,t,"kind","conditional logical bandwidth bound, not observed speed");
}
static void forecast_settings(ForecastReport *r,cJSON *obj,const AutoPlan *plan) {
    if (!r->json) { auto_print_plan(plan,stdout,"  "); return; }
    cJSON *items=fr_container(r,obj,"settings",1);
    for (int i=0;i<plan->n;++i) {
        const AutoItem *a=&plan->item[i];
        cJSON *row=fr_container(r,items,NULL,0);
        fr_s(r,row,"key",a->key); fr_s(r,row,"value",a->val);
        fr_s(r,row,"source",auto_origin_name(a->origin)); fr_s(r,row,"reason",a->why);
    }
    cJSON *notes=fr_container(r,obj,"planning_notes",1);
    for (int i=0;i<plan->nnotes && !r->error;++i)
        fr_child(r,notes,NULL,cJSON_CreateString(plan->notes[i]));
}

static void forecast_row(ForecastReport *r,cJSON *out,const Settings *base,const Hardware *hw,
                         const ModelMeta *m,const char *loc,const AutoGpuPins *pins,const AutoGpuDecision *gpu,
                         const AutoRuntimeInput *run,int learned_q4_threads,const ForecastCLI *cli,int scenario,int detail) {
    int table=!r->json && (scenario || !detail);
    Settings s=*base;
    int n=snprintf(s.model,sizeof s.model,"%s",loc);
    if (!table) {
        fr_s(r,out,"row",scenario?"context scenario (other pins unchanged)":"effective Auto settings");
        fr_u(r,out,"requested_context",scenario?(uint64_t)scenario:(uint64_t)s.context,scenario>0 || s.context>0);
    }
    if (gpu->conflict || n<0 || (size_t)n>=sizeof s.model) {
        const char *why=gpu->conflict?gpu->reason:"local model path too long for effective settings";
        if (table) printf("  unavailable: %s\n",why);
        else { fr_s(r,out,"fit_status","unavailable"); fr_s(r,out,"fit_reason",why); }
        return;
    }
    AutoOrigin before[N_OPTS]; memcpy(before,g_set,sizeof before);
    if (scenario) {
        s.context=scenario;
        g_set[find_opt("context")]=AUTO_SRC_CLI; /* scenario capacity must not silently shrink */
    }
    if (!pins->layers.pinned) s.gpu_layers=0;
    if (!pins->prefill_only.pinned) s.gpu_prefill_only=0;
    if (!pins->draft_layers.pinned) s.draft_gpu_layers=0;
    AutoPlan plan={0};
    AutoRuntimeInput scoped=*run;
    int bad=apply_cpu_q4_preference(&s,m,learned_q4_threads,0,&scoped);
    if (bad) plan.error="invalid applicable CPU calibration thread setting";
    else bad=resolve_auto(&s,hw,m,pins,gpu,&scoped,0,0,&plan);
    memcpy(g_set,before,sizeof before);
    const AutoCosts *c=&plan.costs;
    const ModelMemory *b=&c->bytes;
    if (table) {
        printf("  %7d  ",scenario?scenario:c->context);
        if (c->context>0) printf("%8.3f",b->host_peak/1073741824.0);
        else printf("%8s","unknown");
        printf("  %-12s",bad?(c->fit==AUTO_FIT_INFEASIBLE?"infeasible":"unavailable"):
               c->fit==AUTO_FIT_FEASIBLE?"feasible":"unknown");
        if (bad) printf("  --          --          --   %s\n",plan.error?plan.error:"no effective plan");
        else forecast_traffic(r,out,&s,m,c,cli,1);
        return;
    }
    fr_s(r,out,"fit_status",bad && c->fit!=AUTO_FIT_INFEASIBLE?"unavailable":forecast_fit(c->fit));
    fr_s(r,out,"fit_reason",bad?plan.error:c->fit==AUTO_FIT_UNKNOWN?
         "not all host budgets or allocation components are known":"static allocation ledger, not measured peak residency");
    fr_u(r,out,"priced_context",c->context>0?(uint64_t)c->context:0,c->context>0);
    fr_u(r,out,"host_peak_bytes",b->host_peak,c->context>0);
    int priced=c->context>0 && c->fit!=AUTO_FIT_UNSUPPORTED;
    fr_u(r,out,"host_pool_required_bytes",c->shared_peak,priced);
    fr_u(r,out,"repack_payload_bytes",b->repack_payload,priced);
    fr_u(r,out,"cpu_kv_capacity_bytes",b->kv,priced);
    fr_u(r,out,"cpu_recurrent_capacity_bytes",b->recurrent,priced);
    if (model_meta_gguf_info(m)) {
        fr_u(r,out,"mapped_bytes",b->mapped,c->context>0);
        fr_u(r,out,"mapped_source_overlap_bytes",b->cache,c->context>0);
        fr_u(r,out,"converted_weight_bytes",b->converted_weights,c->context>0);
        fr_u(r,out,"retained_format_metadata_bytes",b->format_metadata,c->context>0);
        fr_u(r,out,"format_parse_workspace_bytes",b->format_parse_workspace,c->context>0);
        fr_u(r,out,"kernel_repack_bytes",b->repack,c->context>0);
        fr_u(r,out,"conversion_staging_bytes",0,c->context>0);
    }
    fr_u(r,out,"device_peak_bytes",0,!bad || c->fit==AUTO_FIT_INFEASIBLE); /* strictly a CPU scenario */
    fr_u(r,out,"unknown_allocation_mask",b->unknown,c->context>0);
    if (bad) return;
    fr_u(r,out,"threads",(uint64_t)c->threads,c->threads>0);
    fr_bool(r,out,"cpu_thread_preference_from_matched_kernel",c->measured_threads);
    fr_u(r,out,"batch_rows",(uint64_t)b->batch_rows,b->batch_rows>0);
    fr_bool(r,out,"cpu_repack_candidate",b->kernel_repack);
    if (!scenario && detail) forecast_settings(r,out,&plan);
    if (cli->prompt_tokens>=0) {
        uint64_t requested=(uint64_t)cli->prompt_tokens+(s.max_tokens>0?(uint64_t)s.max_tokens:0);
        fr_bool(r,out,"prompt_and_positive_output_cap_fit_context",requested<=(uint64_t)s.context);
    }
    forecast_traffic(r,out,&s,m,c,cli,0);
}

static void forecast_entry(ForecastReport *r,cJSON *list,const Settings *s,const Hardware *hw,const ModelMeta *m,
                           const char *name,const char *path,const char *status,const char *detail,const PullFile *f,
                           int selected,const AutoGpuPins *pins,const AutoGpuDecision *gpu,
                           const AutoRuntimeInput *run,int learned_q4_threads,const ForecastCLI *cli) {
    if (!r->json) printf("\n%s\n",selected?"Selected model":"Alternative");
    cJSON *obj=fr_container(r,list,NULL,0);
    fr_bool(r,obj,"selected",selected);
    fr_s(r,obj,"name",name); fr_s(r,obj,"path",path); fr_s(r,obj,"metadata_status",status);
    fr_s(r,obj,"metadata_reason",detail);
    const ModelFileInfo *fi=m?model_meta_info(m):NULL;
    fr_u(r,obj,"validated_local_file_bytes",fi?fi->file_bytes:0,fi!=NULL);
    if (f) {
        /* This stat belongs to preview selection, not a later alternate
           inspection. A file can disappear or change between them. */
        fr_u(r,obj,"initial_preview_local_bytes",f->local_size,f->local_known && f->local_present);
        fr_u(r,obj,"catalog_file_bytes",f->size,f->size_known);
    }
    if (!fi) {
        fr_s(r,obj,"fit_status","unknown");
        fr_s(r,obj,"fit_reason","available catalog size or filename cannot establish tensor layout, runtime fit or speed");
        return;
    }
    fr_u(r,obj,"layers",(uint64_t)fi->layers,1);
    fr_u(r,obj,"experts",(uint64_t)fi->experts,1);
    fr_u(r,obj,"hidden",(uint64_t)fi->hidden,1);
    const ModelGgufInfo *gg=model_meta_gguf_info(m);
    if (gg) {
        fr_s(r,obj,"format",gg->lfm3?"GGUF v3 direct LFM3":gg->lfm2?"GGUF v3 direct LFM2":gg->qwen3?"GGUF v3 direct Qwen3":"GGUF v3 direct Llama");
        fr_u(r,obj,"context_limit",gg->context,1);
        if (!r->json)
            printf("  GGUF v3 host: mapped %" PRIu64 " B, converted %" PRIu64
                   " B, metadata+tokenizer %" PRIu64 " B, parse workspace %" PRIu64
                   " B; zero separate row staging. Repack charged separately.\n",
                   fi->file_bytes,gguf_arena_bytes(gg),gg->metadata_bytes+gg->tokenizer_bytes,gg->parse_workspace);
    }
    cJSON *rows=fr_container(r,obj,"context_rows",1);
    const char *table="  Context  Host GiB  Fit           KV            GiB/pass      Pass/s";
    if (!r->json && !selected) {
        puts("  Compact alternative summary; inspect its full forecast by selecting it explicitly.");
        puts(table);
    }
    forecast_row(r,fr_container(r,rows,NULL,0),s,hw,m,path,pins,gpu,run,learned_q4_threads,cli,0,selected);
    if (!selected || gpu->conflict) return;
    static const int contexts[]={1024,4096,8192,16384,32768};
    if (!r->json) {
        puts("\nContext scenarios (only context changes as an input; Auto can reprice other unpinned settings):");
        puts(table);
    }
    for (size_t i=0;i<sizeof contexts/sizeof contexts[0] && !r->error;++i)
        forecast_row(r,fr_container(r,rows,NULL,0),s,hw,m,path,pins,gpu,run,learned_q4_threads,cli,contexts[i],selected);
}
static int run_forecast(Settings *s,const char *cfg_path,const AutoGpuPins *pins,const ForecastCLI *cli,
                        AutoProfile profile,const char *pull_spec,const char *pull_dir,int raw) {
    AutoGpuCollection collection;
    if (auto_forecast_host(pins,&collection)) return 1;
    const Hardware *hw=&collection.hw;
    AutoRuntimeInput run={.silent_plan=1};
    int learned_q4_threads=0;
    if (apply_auto_profile(s,&collection,profile,0,0,0,&learned_q4_threads)) return 1;
    PullCatalog *catalog=NULL;
    PullPreview *preview=NULL;
    ModelMeta *chosen=NULL;
    char detail[256]="",dir[1000];
    PullStatus ps=PULL_OK;
    const char *meta_status="no model selected";
    if (pull_spec) {
        if (cli->catalog_path) ps=pull_catalog_read(pull_spec,cli->catalog_path,&catalog,detail,sizeof detail);
        if (ps==PULL_OK) {
            if (!pull_dir) {
                const char *env=getenv("VKLLM_MODELS");
                int n=snprintf(dir,sizeof dir,"%s",env&&*env?env:"models");
                if (n<0 || (size_t)n>=sizeof dir) { fprintf(stderr,"forecast: pull directory too long\n"); goto error; }
                pull_dir=dir;
            }
            PullOptions po={pull_spec,pull_dir,1,0};
            ps=pull_preview_select_view(&po,hw,catalog,&preview,&chosen,detail,sizeof detail);
        }
        if (ps!=PULL_OK) {
            if (!cli->catalog_path && ps==PULL_INVALID && !strncmp(detail,"no model variants;",18)) {
                meta_status="catalog unavailable offline";
                snprintf(detail,sizeof detail,"supply --forecast-catalog FILE or an explicit --pull OWNER/NAME:FILE");
            } else { fprintf(stderr,"forecast: %s\n",detail); goto error; }
        }
    } else if (s->model[0]) {
        ModelMetaStatus ms=model_meta_open_local(s->model,&chosen,detail,sizeof detail);
        /* Relative paths get the same config-folder fallback as normal main.
           Only a missing relative file warrants another open. */
        if (ms==MODEL_META_ABSENT && cfg_path[0] && s->model[0]!='/' && s->model[0]!='\\' &&
            !(s->model[0] && s->model[1]==':')) {
            const char *sl=strrchr(cfg_path,'/'),*bs=strrchr(cfg_path,'\\');
            if (bs && (!sl || bs>sl)) sl=bs;
            if (sl) {
                char alt[sizeof s->model];
                int len=snprintf(alt,sizeof alt,"%.*s%s",(int)(sl-cfg_path+1),cfg_path,s->model);
                if (len>0 && (size_t)len<sizeof alt) {
                    ms=model_meta_open_local(alt,&chosen,detail,sizeof detail);
                    if (ms!=MODEL_META_ABSENT) strcpy(s->model,alt);
                }
            }
        }
        meta_status=forecast_meta_state(ms);
        if (ms==MODEL_META_OK) snprintf(detail,sizeof detail,"%s",model_meta_gguf_info(chosen)?
            "validated direct GGUF layout and tokenizer; no payload values loaded for this forecast":
            "structure only; loader and payload are not authenticated");
    } else snprintf(detail,sizeof detail,"supply -m FILE or --pull REPO[:FILE]");
    ForecastReport rep={.json=cli->json};
    if (rep.json) { rep.root=cJSON_CreateObject(); if (!rep.root) goto error; }
    cJSON *root=rep.root;
    if (!rep.json) puts("vkllm offline forecast (no model download, GPU probe or inference)");
    fr_s(&rep,root,"schema","vkllm.forecast/v1");
    fr_s(&rep,root,"scenario",collection.decision.conflict?"requested GPU/invalid constraints not evaluated":"CPU only (not a live GPU recommendation)");
    fr_s(&rep,root,"gpu_reason",collection.decision.reason);
    fr_s(&rep,root,"profile",auto_profile_name(profile));
    fr_s(&rep,root,"host_provenance",hw->fake?"synthetic":"current host OS report");
    fr_u(&rep,root,"host_capacity_bytes",hw->ram_total,hw->ram_total_valid);
    fr_u(&rep,root,"host_available_bytes",hw->ram_avail,hw->ram_avail_valid);
    fr_number(&rep,root,"assumed_cpu_bandwidth_bytes_s",cli->bandwidth.bytes_s,cli->bandwidth.source==FC_BW_ASSUMED);
    fr_s(&rep,root,"bandwidth_source",cli->bandwidth.source==FC_BW_ASSUMED?"caller assumption (decimal GB/s)":"none");
    fr_s(&rep,root,"target_pass","one ordinary target row, scored once, at the stated context capacity");
    if (!rep.json)
        puts("  Compact rows show rounded totals and conditional local passes/s at minimum traffic; JSON includes exact byte components.");
    cJSON *p=fr_container(&rep,root,"explicit_gpu_pins",0);
    fr_s(&rep,p,"gpu_layers_source",auto_origin_name(g_set[find_opt("gpu_layers")]));
    fr_number(&rep,p,"gpu_layers",pins->layers.value,pins->layers.pinned);
    fr_number(&rep,p,"gpu_prefill_only",pins->prefill_only.value,pins->prefill_only.pinned);
    fr_number(&rep,p,"draft_gpu_layers",pins->draft_layers.value,pins->draft_layers.pinned);
    fr_number(&rep,p,"gpu_device",pins->device.value,pins->device.pinned);
    cJSON *w=fr_container(&rep,root,"workload",0);
    fr_u(&rep,w,"prompt_tokens",cli->prompt_tokens<0?0:(uint64_t)cli->prompt_tokens,cli->prompt_tokens>=0);
    fr_u(&rep,w,"cached_prompt_tokens",cli->cached_tokens<0?0:(uint64_t)cli->cached_tokens,cli->cached_tokens>=0);
    fr_u(&rep,w,"positive_output_token_cap",s->max_tokens>0?(uint64_t)s->max_tokens:0,s->max_tokens>0);
    fr_s(&rep,w,"effort_setting",s->effort); fr_bool(&rep,w,"raw_prompt",raw);
    cJSON *t=fr_container(&rep,root,"latency_and_speed",0);
    fr_s(&rep,t,"estimate_or_observation_reason","offline runtime identity, realized route and cache state are not established; logical passes cannot predict committed output");
    fr_u(&rep,t,"matched_observations",0,1);
    fr_s(&rep,t,"cold_load_seconds",NULL); fr_s(&rep,t,"warm_load_seconds",NULL);
    fr_s(&rep,t,"prompt_processing_seconds",NULL); fr_s(&rep,t,"visible_ttft_seconds",NULL);
    fr_s(&rep,t,"generation_seconds",NULL); fr_s(&rep,t,"expected_completion_seconds",NULL);
    fr_s(&rep,t,"committed_tokens_per_second",NULL);
    fr_s(&rep,t,"limiting_resource",NULL); fr_s(&rep,t,"sustained_slowdown",NULL);
    cJSON *models=fr_container(&rep,root,"models",1);
    if (preview) {
        PullPreviewInfo info={0};
        if (pull_preview_info(preview,&info)) rep.error=1;
        fr_s(&rep,root,"repository",info.repo);
        fr_bool(&rep,root,"catalog_supplied",info.catalog_known);
        const PullFile *first=pull_preview_file(preview,PULL_MODEL_FILE);
        for (size_t i=0;i<pull_preview_count(preview) && !rep.error;++i) {
            const PullFile *f=pull_preview_variant(preview,i);
            int selected=first && !strcmp(f->name,first->name);
            PullModelInspection iv={0}; ModelMeta *m=NULL;
            if (selected) { iv=*pull_preview_selected_meta(preview); m=chosen; }
            else if (pull_preview_inspect_variant(preview,i,&iv,&m)) { rep.error=1; break; }
            forecast_entry(&rep,models,s,hw,m,f->name,f->path,forecast_pull_state(iv.state),iv.detail,f,
                           selected,pins,&collection.decision,&run,learned_q4_threads,cli);
            if (!selected) model_meta_free(m);
        }
    } else forecast_entry(&rep,models,s,hw,chosen,pull_spec?pull_spec:s->model,s->model,meta_status,detail,NULL,
                          1,pins,&collection.decision,&run,learned_q4_threads,cli);
    if (rep.json && !rep.error) {
        char *json=cJSON_PrintUnformatted(root);
        if (!json) rep.error=1;
        else { if (puts(json)==EOF) rep.error=1; free(json); }
    }
    cJSON_Delete(root);
    model_meta_free(chosen); pull_preview_free(preview); pull_catalog_free(catalog);
    if (rep.error || ferror(stdout)) { fputs("forecast: unable to produce complete report\n",stderr); return 1; }
    return 0;
error:
    model_meta_free(chosen); pull_preview_free(preview); pull_catalog_free(catalog);
    return 1;
}

/* ================================================================ main */
static int attach_image(Vision *vis, const Tokenizer *tok, Toks *p, Images *im, const char *path) {
    (void)tok;
    if (!vis) { fprintf(stderr, "[this model file has no image encoder (or vision = off)]\n"); return -1; }
    if (im->n == 16) { fprintf(stderr, "[at most 16 pictures per message]\n"); return -1; }
    char err[256]; float *emb; int rows, cols;
    double t0 = now_sec();
    int n = vision_encode_file(vis, path, &emb, &rows, &cols, err, sizeof err);
    if (n < 0) { fprintf(stderr, "[%s]\n", err); return -1; }
    tk_push(p, SP.vstart);
    ImgSpan *s = &im->s[im->n++];
    s->at = p->n; s->rows = rows; s->cols = cols; s->emb = emb;
    for (int i = 0; i < n; i++) tk_push(p, SP.img);
    tk_push(p, SP.vend);
    fprintf(stderr, GRAY "[picture: %d tokens (%dx%d), encoded in %.1f s]" RESET "\n", n, cols, rows, now_sec() - t0);
    return 0;
}

/* HOST:PORT, :PORT, PORT or HOST (IPv6 in brackets) */
static void parse_hostport(const char *a, char *host, size_t hn, int *port) {
    char t[128]; snprintf(t, sizeof t, "%s", a);
    char *colon = strrchr(t, ':'), *br = strrchr(t, ']');
    if (colon && (!br || colon > br)) { *colon = 0; if (colon[1]) *port = atoi(colon + 1); if (t[0]) snprintf(host, hn, "%s", t[0] == '[' ? t + 1 : t); if (br && br < colon) { char *e = strchr(host, ']'); if (e) *e = 0; } }
    else if (t[0] >= '0' && t[0] <= '9' && !strchr(t, '.')) *port = atoi(t);
    else snprintf(host, hn, "%s", t);
}
static int dense_imatrix_number(const char *arg, int lo, int hi, int *out) {
    if (!arg) return 0;
    unsigned n=0;
    if (!*arg) return -1;
    for (;*arg;arg++) {
        unsigned digit=(unsigned)(*arg-'0');
        if (digit>9 || n>((unsigned)hi-digit)/10) return -1;
        n=n*10+digit;
    }
    if (n<(unsigned)lo || n>(unsigned)hi) return -1;
    *out=(int)n;
    return 0;
}
static int run_dense_imatrix(Model *m, const char *corpus, const char *path, int chunks, int window) {
    enum { MAX_CORPUS = 4*1024*1024 };
    char *text=NULL;
    int *ids=NULL, rc=1;
    if (ctrlc_pressed()) goto done;
    if (file_exists(path)) { fputs("dense imatrix output already exists; choose a fresh path\n",stderr);goto done; }
    FILE *f=fopen_utf8(corpus,"rb");
    if (!f) { fputs("cannot read dense imatrix corpus\n",stderr);goto done; }
    text=malloc(MAX_CORPUS+1);
    size_t n=text ? fread(text,1,MAX_CORPUS+1,f) : 0;
    int bad=ferror(f)!=0;
    if (fclose(f)) bad=1;
    if (bad || !n || n>MAX_CORPUS || memchr(text,0,n)) {
        fputs("dense imatrix needs nonempty text, no embedded NUL, at most 4 MiB\n",stderr);goto done;
    }
    if (ctrlc_pressed()) goto done;
    int cap=(int)n+16;
    ids=malloc((size_t)cap*sizeof *ids);
    if (!ids) { fputs("cannot allocate dense imatrix corpus tokens\n",stderr);goto done; }
    int nt=tok_encode(model_tokenizer(m),text,n,ids,cap);
    free(text);text=NULL;
    if (nt<window || nt>cap || nt-window+1<chunks) {
        fputs("dense imatrix needs enough tokens for the requested distinct window starts\n",stderr);goto done;
    }
    for (int j=0;j<nt;j++) if (ids[j]<0 || ids[j]>=model_vocab(m)) {
        fputs("invalid token in dense imatrix corpus\n",stderr);goto done;
    }
    fputs("dense imatrix: hashing exact native base; Ctrl+C cancels\n",stderr);
    int err=model_dense_imatrix_begin(m,window,chunks,request_stop,NULL);
    if (err) {
        if (err!=MODEL_PREFILL_CANCELLED)
            fputs("dense imatrix unavailable: need a native CPU model with ordinary dense MLPs and bounded valid shapes\n",stderr);
        goto done;
    }
    for (int c=0;c<chunks;c++) {
        size_t start=chunks>1 ? (size_t)((uint64_t)c*(unsigned)(nt-window)/(unsigned)(chunks-1)) : 0;
        err=model_dense_imatrix_feed(m,ids+start,request_stop,NULL);
        if (err) {
            if (err!=MODEL_PREFILL_CANCELLED) fputs("\ndense imatrix forward or coverage failed\n",stderr);
            goto done;
        }
        fprintf(stderr,"\rdense imatrix: window %d/%d",c+1,chunks);
    }
    fputc('\n',stderr);
    err=model_dense_imatrix_write(m,path,request_stop,NULL);
    if (!err) {
        fprintf(stderr,"wrote dense imatrix %s (%d windows of %d tokens)\n",path,chunks,window);
        rc=0;
    } else if (err!=MODEL_PREFILL_CANCELLED)
        fputs("cannot publish dense imatrix: check finite aggregates and a fresh writable output path\n",stderr);
done:
    model_dense_imatrix_end(m);
    free(ids);free(text);
    if (rc && ctrlc_pressed()) {
        fputs("\ndense imatrix cancelled; no completed artifact published\n",stderr);
        rc=130;
    }
    ctrlc_set_writing(0);
    return rc;
}

/* A trial is a single native chat with no external services. All settings
   and IDs cross a private pipe between instances of this exact executable. */
enum { TRIAL_INPUT_MAX=16384 };
typedef struct {
    uint64_t magic, file, build;
    double start;
    Settings s;
    TunePlan plan;
    GpuCatalogDevice device;
    int n, thinking, power, requested_tokens, ids[TRIAL_INPUT_MAX];
} TrialRequest;
_Static_assert(sizeof(TrialRequest)<=TUNE_REQUEST_MAX && sizeof(TuneReply)<=TUNE_REPLY_MAX,
               "trial transport capacity");

static int trial_supported(const Settings *s) {
    return s->model[0] && !s->tools[0] && !s->control_vector[0] && !s->draft_model[0] &&
           !s->solospec[0] && !s->kv_ssd[0] && !s->kv_sparse_pages && !s->quest_pages &&
           !s->gpu_prefill_only && !s->draft_gpu_layers && !s->memory_pressure &&
           !s->sustained_policy && !runtime_weight_pilot_configured() &&
           !s->skip_inputs && !s->profile && !s->spec_cost && s->max_tokens>0;
}

static int trial_tokens(const Tokenizer *t) {
    SP.im_start=tok_special(t,"<|im_start|>"); SP.im_end=tok_special(t,"<|im_end|>");
    SP.eot=tok_special(t,"<|endoftext|>"); SP.think=tok_special(t,"<think>");
    SP.think_end=tok_special(t,"</think>"); SP.tc=tok_special(t,"<tool_call>");
    SP.tc_end=tok_special(t,"</tool_call>"); SP.tr=tok_special(t,"<tool_response>");
    SP.tr_end=tok_special(t,"</tool_response>"); SP.img=tok_special(t,"<|image_pad|>");
    SP.vstart=tok_special(t,"<|vision_start|>"); SP.vend=tok_special(t,"<|vision_end|>");
    SP.added0=SP.im_start;
    if (SP.eot>=0 && SP.eot<SP.added0) SP.added0=SP.eot;
    if (SP.im_end<SP.added0) SP.added0=SP.im_end;
    return SP.added0<0 || SP.think<0 || SP.think_end<0;
}

/* Count the actual rendered workload before selecting a plan. No model
   weights are faulted in for this step. Restore global template state. */
static int trial_prepare(TrialRequest *r,const ModelMeta *meta,const Settings *s,const char *text) {
    const VkllmHeader *h=model_meta_header(meta);
    int family=h->cfg[C_FAMILY];
    if ((family!=FAMILY_QWEN35 && family!=FAMILY_QWEN4) || h->version>=3 ||
        model_meta_gguf_info(meta) || !trial_supported(s) || !text || !*text ||
        strlen(text)>65536 || (s->vision && model_meta_info(meta)->has_vision)) return -1;
    MappedFile f;
    if (map_file(s->model,&f)) return -1;
    Tokenizer t={0};
    int rc=-1;
    r->file=mapped_stamp(&f);
    if (!r->file || f.size<sizeof *h || memcmp(f.base,h,sizeof *h) ||
        h->tok_offset>f.size || h->tok_size>f.size-h->tok_offset ||
        tok_load(&t,f.base+h->tok_offset,h->tok_size)) goto done;
    Special saved=SP;
    int old_added=g_nadded;
    if (!trial_tokens(&t)) {
        added_init(&t,SP.added0,t.n_vocab);
        const char *e=s->effort;
        if (!strcmp(e,"auto")) {
            int def=h->cfg[C_THINK_DEFAULT];
            if (!def) def=family==FAMILY_QWEN35 && !h->cfg[C_EXPERTS] && h->cfg[C_HIDDEN]<=2048?2:1;
            e=family==FAMILY_QWEN4?"high":def==2?"off":"on";
        }
        r->thinking=strcmp(e,"off")!=0 && strcmp(e,"none")!=0;
        char msg[64];
        if (g_si_effort) snprintf(msg, sizeof msg, "Reasoning effort: %s", si_effort_level(e));
        else snprintf(msg,sizeof msg,"Reasoning effort is set to %s.",!strcmp(e,"on")||!strcmp(e,"medium")?"high":(!strcmp(e,"off")||!strcmp(e,"none"))?"off":e);
        Toks p={0};
        chat_start(&p,&t,family,s->system,msg);
        turn_start(&p,&t,"user"); tk_content(&p,&t,text); turn_end(&p,&t);
        assistant_start(&p,&t,family,r->thinking);
        if (p.n>0 && p.n<=TRIAL_INPUT_MAX && p.n<s->context-r->s.max_tokens-1) {
            r->n=p.n;
            memcpy(r->ids,p.v,(size_t)p.n*sizeof(int));
            rc=0;
        }
        free(p.v);
    }
    SP=saved; g_nadded=old_added;
    tok_free(&t);
done:
    unmap_file(&f);
    return rc;
}

static void trial_apply(Settings *s,TunePlan p) {
    s->batch=p.batch; s->threads=p.threads; s->gpu_layers=p.layers; s->repack=p.repack;
    s->gpu_experts=p.experts; s->gpu_expert_cache=p.cache_mb;
}

static int trial_launch(void *context,const TuneCandidate *c,double start,int timeout_ms,TuneReply *out) {
    TrialRequest *r=context;
    r->plan=c->plan;
    trial_apply(&r->s,c->plan);
    r->start=start;
    TuneTopology t;
    tune_topology(&t);
    if (t.power!=r->power) return TUNE_CHILD_CHANGED;
    int rc=tune_child_run(r,sizeof *r,out,sizeof *out,timeout_ms);
    if (rc) return rc;
    tune_topology(&t);
    if (t.power!=r->power) return TUNE_CHILD_CHANGED;
    if (r->requested_tokens>r->s.max_tokens && out->sample.end==CHAT_END_BUDGET) {
        fputs("tune: output reached the 64-token trial ceiling before EOS. Use -n 32 or -n 64 for matched fixed work.\n",stderr);
        return TUNE_CHILD_ERROR;
    }
    return 0;
}

static int trial_route(Model *m,const TunePlan *p,TuneSample *v) {
    ModelRuntimeMemory used;
    model_runtime_memory(m,&used);
    int resident=session_resident_experts(m);
    v->actual=*p;
    v->actual.threads=pool_size();
    v->actual.layers=model_gpu_layers(m);
    v->actual.experts=resident;
    v->cache_slots=session_expert_slots(m);
    v->batch_rows=session_batch(m); v->repack_active=!!used.repack;
    v->kv=model_kv_type(m); v->gpu_head=!!model_gpu_head(m); v->mtp=!!model_mtp_available(m);
    return auto_tune_equal(v->actual,*p) && !model_gpu_prefill_only(m) &&
           (p->cache_mb>0)==(v->cache_slots>0);
}

static int trial_child(void) {
    TrialRequest r;
    if (tune_child_read(&r,sizeof r) || r.magic!=UINT64_C(0x564b54554e450001) ||
        !r.build || r.build!=history_build_stamp() || !r.file || !isfinite(r.start) ||
        r.start>now_sec() || r.n<=0 || r.n>TRIAL_INPUT_MAX || (unsigned)r.thinking>1) return 1;
    Settings *s=&r.s;
    for (int i=0;i<N_OPTS;++i) {
        const Opt *o=&OPTS[i];
        const char *field=(const char *)s+o->off;
        if (o->type==T_STR && !memchr(field,0,o->size)) return 1;
        if (o->type==T_DBL && !isfinite(*(const double *)field)) return 1;
        if (o->type==T_BOOL && (unsigned)*(const int *)field>1) return 1;
    }
    if (!trial_supported(s) || s->max_tokens>TUNE_TOKEN_LIMIT || s->threads<1 ||
        s->threads>256 || s->batch<1 || s->batch>65536 || s->context>1048576 ||
        s->context<=r.n+s->max_tokens+1 || s->gpu_layers<0 || s->gpu_layers>MAX_LAYERS ||
        s->gpu_experts<0 || s->gpu_experts>s->gpu_layers || s->gpu_expert_cache<0 ||
        s->draft_tokens<0 || s->draft_tokens>SPEC_MAX || s->vision || s->latency_history ||
        loader_kv(s->kv_type)<-1 || session_cpu_check()) return 1;
    if (!auto_tune_equal(r.plan,(TunePlan){s->threads,s->batch,s->repack,s->gpu_layers,
                                         s->gpu_experts,s->gpu_expert_cache})) return 1;
    ModelGpuAdmission admission={0};
    ModelOptions mo=loader_options(s,0,0,0,0);
    if (s->gpu_layers) {
        if (!session_identity_valid(r.device.raw_index,&r.device) ||
            (s->gpu_device>=0 && s->gpu_device!=r.device.raw_index)) return 1;
        admission.expected=&r.device;
        mo.gpu_device=r.device.raw_index;
        mo.auto_gpu_limit=s->gpu_layers;
    }
    session_cpu_init();
    pool_idle_spin_prepare(0);
    pool_init(s->threads);
    rng_state^=s->seed?(uint64_t)s->seed:UINT64_C(0x573138);
    Model *m=model_load_admitted(s->model,&mo,&admission,s->gpu_layers>0,0);
    if (!m || admission.failed || latency_file_stamp(m)!=r.file ||
        (model_cfg(m,C_FAMILY)!=FAMILY_QWEN35 && model_cfg(m,C_FAMILY)!=FAMILY_QWEN4) ||
        model_is_dense_pilot(m) || trial_tokens(model_tokenizer(m))) return 1;
    for (int i=0;i<r.n;i++) if ((unsigned)r.ids[i]>=(unsigned)model_vocab(m)) return 1;
    TuneReply reply={0};
    TuneSample *v=&reply.sample;
    Toks p={.n=r.n,.cap=r.n,.v=malloc((size_t)r.n*sizeof(int))};
    float *logits=malloc((size_t)model_vocab(m)*sizeof(float));
    if (!p.v || !logits || !trial_route(m,&r.plan,v)) return 1;
    memcpy(p.v,r.ids,(size_t)r.n*sizeof(int));
    Images im={0}; SpecStats st={0};
    trial_output=&reply;
    reply.stop_id=generate(m,s,&p,&im,logits,r.thinking,&st,NULL);
    trial_output=NULL;
    TuneSample final={0};
    if (reply.stop_id<0 || latency_file_stamp(m)!=r.file || v->output_tokens!=g_gt.n_gen ||
        !cli_delivery.d.visible || cli_delivery.utf.interrupted ||
        !trial_route(m,&r.plan,&final) || v->cache_slots!=final.cache_slots ||
        v->repack_active!=final.repack_active || v->batch_rows!=final.batch_rows ||
        v->gpu_head!=final.gpu_head || v->mtp!=final.mtp || v->kv!=final.kv) return 1;
    v->end=g_gt.end; v->prompt_tokens=r.n;
    v->prefill=g_gt.prefill_s; v->decode=g_gt.decode_s;
    v->first=trial_first-r.start;
    v->valid=1;
    SysMemorySnapshot rss;
    sys_memory_snapshot(&rss);
    if (rss.valid&SYS_MEM_RSS_PEAK) reply.peak_rss=rss.rss_peak_bytes;
    free(p.v); free(logits); model_free(m);
    return tune_child_reply(&reply,sizeof reply)!=0;
}


typedef struct {
    uint64_t key, file;
    TuneChoice choice;
} TuneUse;

/* Hash aggregate workload properties only. No path, user text, rendered
   token ID, or generated answer enters the preference store. */
static uint64_t trial_key(const TrialRequest *r,const Settings *s,const AutoGpuCollection *g,
                          AutoProfile profile,const ModelMeta *meta,const AutoInputs *in) {
    uint64_t k=auto_tune_machine(g,profile);
    if (!k || !r->file || !r->build) return 0;
    unsigned bucket=1;
    while (bucket<(unsigned)r->n) bucket*=2;
    const uint64_t scope[]={r->file,r->build,bucket,r->thinking,(unsigned)profile,
        in->pool_fixed,in->threads,in->layers.value,(unsigned)in->model.gpu_experts,
        (unsigned)in->model.gpu_expert_cache};
    k=auto_latency_hash(k,scope,sizeof scope);
    const VkllmHeader *h=model_meta_header(meta);
    k=auto_latency_hash(k,h,sizeof *h);
    for (int i=0;i<N_OPTS;i++) {
        const Opt *o=&OPTS[i];
        const char *field=(const char *)s+o->off;
        k=auto_latency_hash(k,&g_set[i],sizeof g_set[i]);
        if (o->type==T_STR) {
            if (o->off==offsetof(Settings,kv_type) || o->off==offsetof(Settings,effort))
                k=auto_latency_hash(k,field,strlen(field)+1);
        } else {
            size_t bytes=o->type==T_DBL?sizeof(double):o->off==offsetof(Settings,seed)?sizeof(long long):sizeof(int);
            k=auto_latency_hash(k,field,bytes);
        }
    }
    const char *vars[]={"IO_CACHED","COOP","COOP_MIN","COOP_WIDE","KV_STEP","DELTA_REG",
        "ATTN_TILE","ATTN_COOP","ATTN_VERIFY_DECODE","GPU_PHASES","GPU_DEBUG","KV_INITIAL",
        "EC_DMA","EC_PL","EC_ASYNC","EC_POLICY","EC_HMUL","EC_HADD","EC_BUD","EC_HALVE",
        "EC_RW","EC_PROF","XP","XP_T","XP_BAL","XP_MIN","XP_SLOTS","XP_STAGE_MB","XP_AHEAD",
        "XP_ASYNC","XP_KEEP","XP_PROF","PROMPT_REFILL","CACHE_PRELOAD","KV_SQUEEZE","MOE_STATS"};
    for(size_t i=0;i<sizeof vars/sizeof *vars;i++) {
        const char *x=env_get(vars[i]);
        unsigned present=x!=NULL;
        k=auto_latency_hash(k,&present,sizeof present);
        if(x) k=auto_latency_hash(k,x,strlen(x)+1);
    }
    return k;
}

static void trial_explain(const AutoGpuCollection *g,const AutoRuntimeInput *run) {
    TuneTopology t;
    SysMemorySnapshot m;
    tune_topology(&t);
    sys_memory_snapshot(&m);
    fprintf(stderr,"tune: %s / %s cores=%d logical=%d classes=%d largest_L2=%" PRIu64
            " largest_L3=%" PRIu64 " (zero unknown) power=%s build=%" PRIx64 "\n",
            g->hw.cpu,g->hw.isa?g->hw.isa:"unknown",t.physical,t.logical,t.classes,t.l2_bytes,t.l3_bytes,
            t.power==1?"AC":t.power==2?"battery":"unknown",history_build_stamp());
    fprintf(stderr,"tune: CPU Q4 calibration preference %s, process RSS ",
            run->calibration_threads>0?"applied to baseline":"not applied");
    if(m.valid&SYS_MEM_RSS_CURRENT) fprintf(stderr,"%" PRIu64 " bytes\n",m.rss_current_bytes);
    else fputs("unknown\n",stderr);
    if (run->device) {
        const GpuCatalogDevice *d=run->device;
        fprintf(stderr,"tune: raw GPU=%d driver=%u type=%s heap=%" PRIu64
                " budget=%" PRIu64 " (zero unknown), actual driver allocations unknown\n",
                d->raw_index,d->driver_version,d->kind==2?"discrete":"shared/conservative",d->vram,d->budget);
    }
    fputs("tune: estimates constrain candidates, only completed model trials rank them\n",stderr);
}

static void trial_publish(Settings *s,AutoPlan *plan,const TuneCandidate *c) {
    Settings next=*s;
    trial_apply(&next,c->plan);
    /* Retain explicit forms such as --gpu -1, --threads 0 and --gpu 0.
       The selected positive cap is carried to the loader separately. */
    for(int i=0;i<plan->n;i++) {
        AutoItem *it=&plan->item[i];
        int k=find_opt(it->key);
        if(k<0) continue;
        const Opt *o=&OPTS[k];
        if(o->type!=T_INT && o->type!=T_BOOL) continue;
        if(o->off==offsetof(Settings,seed)) continue;
        int *target=(int *)((char *)s+o->off);
        int value=*(int *)((char *)&next+o->off);
        int calibrated_thread=o->off==offsetof(Settings,threads) && g_set[k]==AUTO_SRC_PROFILE;
        if((g_set[k]>=AUTO_SRC_PROFILE && !calibrated_thread) || *target==value) continue;
        *target=value;
        format_opt(s,k,it->val,sizeof it->val);
        g_set[k]=it->origin=AUTO_SRC_RULE;
        snprintf(it->why,sizeof it->why,"revalidated local trial preference");
    }
    plan->costs=c->cost;
    plan->tier=!c->plan.layers?"CPU":c->cost.shared_pool?"shared-memory Vulkan":"discrete Vulkan";
    plan->nnotes=0;
    snprintf(plan->notes[plan->nnotes++],sizeof plan->notes[0],
             "Matched local trials, live route pending. %d layers, %d threads, batch %d. Estimated host peak %.2f GiB.",
             c->plan.layers,c->plan.threads,c->plan.batch,c->cost.shared_peak/1073741824.0);
}

/* 0 continues with ordinary generation, positive result terminates a live
   tuning invocation (status + 1). Model-specific pilots never enter a trial. */
static int trial_manage(int learn,Settings *s,const char *prompt,const ModelMeta *meta,
                        const AutoGpuCollection *g,const AutoRuntimeInput *run,AutoProfile profile,
                        AutoPlan *pl,TuneUse *use) {
    TrialRequest *r=calloc(1,sizeof *r);
    int status=learn?2:0;
    if (!r) return status;
    r->s=*s;
    TuneTopology topology;
    tune_topology(&topology);
    r->power=topology.power;
    r->requested_tokens=s->max_tokens;
    r->s.quiet=1;
    r->s.vision=0;
    r->s.latency_history=0;
    if(r->s.max_tokens>TUNE_TOKEN_LIMIT) r->s.max_tokens=TUNE_TOKEN_LIMIT;
    r->magic=UINT64_C(0x564b54554e450001);
    r->build=history_build_stamp();
    if(run->device) r->device=*run->device;
    if (trial_prepare(r,meta,s,prompt)) {
        fprintf(stderr,"tune: need supported native Qwen text with a fitting prompt, no vision tower, external draft or other pilots. %s\n",
                learn?"No trial.":"Using stock Auto.");
        goto out;
    }
    AutoInputs in=current_inputs(s,&g->decision,run);
    if (run->calibration_threads>0 && in.threads_origin==AUTO_SRC_PROFILE && profile!=CAL_BATTERY)
        in.threads_origin=AUTO_SRC_RULE;  /* kernel preference is the control, not a pin */
    in.layers.value=pl->costs.decode_gpu_layers;
    in.model.gpu_layers=in.layers.value;
    in.vision=0;
    /* No experts exist in a dense model. The stock CPU path also has no
       implicit device cache. Normalize automatic sentinels before pricing. */
    if (!in.layers.value || !model_meta_info(meta)->experts) {
        if (in.experts_origin<AUTO_SRC_PROFILE || in.model.gpu_experts<0) in.model.gpu_experts=0;
        if (in.expert_cache_origin<AUTO_SRC_PROFILE || in.model.gpu_expert_cache<0) in.model.gpu_expert_cache=0;
    }
    TuneSet set;
    auto_candidates(&g->hw,meta,&in,&set,stderr);
    uint64_t key=trial_key(r,s,g,profile,meta,&in);
    if (!key || !set.count || (learn && set.count<2)) {
        fputs("tune: insufficient identity, headroom or legal alternatives. Stock plan unchanged.\n",stderr);
        goto out;
    }
    if (learn) {
        console_init();
        ctrlc_set_writing(1);
        fprintf(stderr,"tune: rendered prompt=%d, output cap=%d, fixed trial seed, Ctrl+C cancels\n",r->n,r->s.max_tokens);
        status=1+auto_tune_learn(key,&set,profile,r->n,r->s.max_tokens,trial_launch,r,stderr);
        ctrlc_set_writing(0);
    } else {
        int picked=auto_tune_lookup(key,&set,&use->choice,stderr);
        if (picked>=0) {
            use->key=key;
            use->file=r->file;
            trial_publish(s,pl,&set.items[picked]);
        }
    }
out:
    free(r);
    return status;
}

static int trial_confirm(Model *m,const TuneUse *use) {
    TuneSample now={0};
    const TuneChoice *c=&use->choice;
    return m && latency_file_stamp(m)==use->file && trial_route(m,&c->plan,&now) &&
           now.kv==c->kv && now.mtp==c->mtp && now.gpu_head==c->gpu_head &&
           now.batch_rows==c->batch_rows && now.repack_active==c->repack_active &&
           now.cache_slots==c->cache_slots;
}

/* Native v4 families share CLI settings, sampling and HTTP routing. Their
   physical layouts and sequence algorithms are owned by the family runtime. */
typedef struct {
    const Settings *settings;
    Dist dist;
    uint8_t *seen;
    int plain, raw_mode, allow_tools;
} NativeSampler;

static int nl_effort_valid(const char *e) {
    if (!e || !*e) return 1;
    return !strcmp(e,"off") || !strcmp(e,"none") || !strcmp(e,"minimal") ||
           !strcmp(e,"auto") || !strcmp(e,"on") || !strcmp(e,"low") ||
           !strcmp(e,"medium") || !strcmp(e,"high") || !strcmp(e,"xhigh");
}
static int nl_effort_thinking(const char *e) {
    if (!e || !*e) return 0;
    return !strcmp(e,"on") || !strcmp(e,"low") || !strcmp(e,"medium") ||
           !strcmp(e,"high") || !strcmp(e,"xhigh");
}
static void native_sample_mode(void *ud, int in_think) {
    NativeSampler *a = ud;
    if (a && !a->raw_mode) a->plain = in_think ? 2 : (a->allow_tools ? 4 : 0);
}
static int native_draw(void *ud,float *scores,int n,int generated) {
    NativeSampler *a=ud;
    if (request_lightning_scores(scores,n,a->plain)) return -1;
    if (!generated) memset(a->seen,0,(size_t)n);
    make_dist(scores,n,a->settings,a->seen,&a->dist);
    if (!a->dist.n) return -1;
    int id=a->dist.greedy ? a->dist.c[0].id : dist_sample(&a->dist,-1);
    a->seen[id]=1;
    return id;
}
static int native_sampling(NativeSampler *a,TextRequest *q,const Settings *s) {
    if (!isfinite(s->temperature) || s->temperature<0 || !isfinite(s->top_p) ||
        s->top_p<=0 || s->top_p>1 || s->top_k<0 || !isfinite(s->presence_penalty) ||
        fabs(s->presence_penalty)>FLT_MAX) return -1;
    int cap=s->temperature<=0 ? 1 :
            s->top_k>0 && s->top_k<request_lightning_vocab() ? s->top_k : request_lightning_vocab();
    a->settings=s;
    a->raw_mode=q->raw || q->prompt_ids;
    a->allow_tools=q->allow_tools;
    a->plain=a->raw_mode ? 1 : (q->thinking ? 2 : (q->allow_tools ? 4 : 0));
    a->dist.cap=cap; a->dist.c=malloc(sizeof(Cand)*(size_t)cap);
    a->seen=malloc(request_lightning_vocab());
    if (!a->dist.c || !a->seen) { free(a->dist.c); free(a->seen); return -1; }
    q->sample=native_draw; q->sample_ctx=a;
    q->on_sample_mode=native_sample_mode;
    q->greedy_pick = (s->temperature<=0 && s->presence_penalty==0.0)
        ? (a->raw_mode ? 1 : (q->thinking ? 3 : 2)) : 0;
    return 0;
}
static void native_sampling_free(NativeSampler *a) {
    free(a->dist.c); free(a->seen);
}

typedef struct {
    char **items;
    int count, cap;
} NativeMsgBuf;

static void native_msg_buf_free(NativeMsgBuf *b) {
    if (!b) return;
    for (int i = 0; i < b->count; ++i) free(b->items[i]);
    free(b->items);
    memset(b, 0, sizeof *b);
}
static const char *native_msg_buf_take(NativeMsgBuf *b, char *s) {
    if (!s) return NULL;
    if (b->count == b->cap) {
        int nc = b->cap ? b->cap * 2 : 16;
        char **ni = (char **)realloc(b->items, (size_t)nc * sizeof *ni);
        if (!ni) { free(s); return NULL; }
        b->items = ni; b->cap = nc;
    }
    b->items[b->count++] = s;
    return s;
}
static char *native_join_text(const char *a, const char *b) {
    size_t la = a ? strlen(a) : 0, lb = b ? strlen(b) : 0;
    int sep = (la > 0 && lb > 0) ? 2 : 0;
    char *out = (char *)malloc(la + lb + (size_t)sep + 1);
    if (!out) return NULL;
    if (la) memcpy(out, a, la);
    if (sep) { out[la] = '\n'; out[la + 1] = '\n'; }
    if (lb) memcpy(out + la + sep, b, lb);
    out[la + sep + lb] = 0;
    return out;
}
static const char *native_extract_content(const cJSON *content, NativeMsgBuf *buf) {
    if (cJSON_IsString(content) && content->valuestring) return content->valuestring;
    if (!cJSON_IsArray(content)) return NULL;
    char *acc = NULL;
    for (const cJSON *part = content->child; part; part = part->next) {
        if (!cJSON_IsObject(part)) { free(acc); return NULL; }
        const char *tp = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(part, "type"));
        if (!tp || (strcmp(tp, "text") && strcmp(tp, "input_text") && strcmp(tp, "output_text"))) {
            free(acc); return NULL;
        }
        const char *txt = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(part, "text"));
        if (!txt) { free(acc); return NULL; }
        char *joined = native_join_text(acc ? acc : "", txt);
        free(acc);
        if (!joined) return NULL;
        acc = joined;
    }
    if (!acc) return "";
    return native_msg_buf_take(buf, acc);
}

static const char *native_format_tool_calls(const char *base_text, const cJSON *calls, NativeMsgBuf *buf) {
    Sb sb = {0};
    if (base_text && *base_text) sb_add(&sb, base_text);
    int nc = cJSON_GetArraySize(calls);
    for (int k = 0; k < nc; ++k) {
        const cJSON *c = cJSON_GetArrayItem(calls, k);
        const cJSON *fn = cJSON_GetObjectItemCaseSensitive(c, "function");
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(fn ? fn : c, "name");
        const cJSON *ar = cJSON_GetObjectItemCaseSensitive(fn ? fn : c, "arguments");
        const char *name = cJSON_IsString(nm) && nm->valuestring ? nm->valuestring : "";
        if (!*name) { free(sb.s); return NULL; }
        cJSON *args = NULL;
        if (cJSON_IsString(ar) && ar->valuestring) args = server_json_parse(ar->valuestring);
        else if (cJSON_IsObject(ar)) args = cJSON_Duplicate(ar, 1);
        sb_add(&sb, sb.n ? "\n" : "");
        sb_add(&sb, "<tool_call>\n<function=");
        sb_add(&sb, name);
        sb_add(&sb, ">\n");
        for (const cJSON *p = cJSON_IsObject(args) ? args->child : NULL; p; p = p->next) {
            sb_add(&sb, "<parameter=");
            sb_add(&sb, p->string ? p->string : "");
            sb_add(&sb, ">\n");
            if (cJSON_IsString(p) && p->valuestring) sb_add(&sb, p->valuestring);
            else {
                server_json_enter();
                char *js = cJSON_PrintUnformatted(p);
                server_json_leave();
                if (js) { sb_add(&sb, js); free(js); }
            }
            sb_add(&sb, "\n</parameter>\n");
        }
        sb_add(&sb, "</function>\n</tool_call>");
        cJSON_Delete(args);
    }
    return native_msg_buf_take(buf, sb.s ? sb.s : str_dup(""));
}

static int native_messages(NativeServer *server,const ChatRequest *rq,TextRequest *q,
                           const char **messages,uint8_t *turn_flags,int max,
                           Tools *tl,NativeMsgBuf *buf) {
    int nl = text_runtime_family(server->rt) == TP_LIGHTNING;
    if (!cJSON_IsArray(rq->messages) || (!nl && cJSON_GetArraySize(rq->tools))) return -1;
    const char *eff = rq->effort[0] ? rq->effort : server->base->effort;
    if (nl) {
        if (!nl_effort_valid(eff)) return -1;
        q->thinking = (rq->tool_choice > 0 && !rq->effort[0]) ? 0 : nl_effort_thinking(eff);
    } else {
        if (rq->effort[0] && strcmp(rq->effort,"off") && strcmp(rq->effort,"none") &&
            strcmp(rq->effort,"minimal") && strcmp(rq->effort,"auto")) return -1;
        q->thinking = 0;
    }
    const char *sys_acc = *server->base->system ? server->base->system : NULL;
    if (nl && tl) {
        char *tp = tools_prompt(tl);
        if (!tp) return -1;
        const char *tp_owned = native_msg_buf_take(buf, tp);
        if (!tp_owned) return -1;
        if (!sys_acc || !*sys_acc) sys_acc = tp_owned;
        else {
            const char *joined = native_msg_buf_take(buf, native_join_text(sys_acc, tp_owned));
            if (!joined) return -1;
            sys_acc = joined;
        }
        q->allow_tools = 1;
        if (rq->tool_choice > 0) {
            q->force_tool = rq->tool_choice;
            q->force_tool_name = (rq->tool_choice == 2 && rq->tool_choice_name[0]) ? rq->tool_choice_name : NULL;
            char thint[256];
            if (q->force_tool_name)
                snprintf(thint, sizeof thint, "You must respond by calling the tool '%s' immediately inside <tool_call> with valid arguments and no plain-text reply.", q->force_tool_name);
            else
                snprintf(thint, sizeof thint, "You must respond by calling one of the provided tools immediately inside <tool_call> with valid arguments and no plain-text reply.");
            const char *joined = native_msg_buf_take(buf, native_join_text(sys_acc, thint));
            if (!joined) return -1;
            sys_acc = joined;
        }
    }
    int seen_chat = 0;
    for (const cJSON *m = rq->messages->child; m; m = m->next) {
        const char *role = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(m, "role"));
        const cJSON *jc = cJSON_GetObjectItemCaseSensitive(m, "content");
        const cJSON *jcalls = cJSON_GetObjectItemCaseSensitive(m, "tool_calls");
        int has_calls = cJSON_IsArray(jcalls) && cJSON_GetArraySize(jcalls) > 0;
        if (!role) return -1;
        if (!nl && (!jc || jcalls || cJSON_GetObjectItemCaseSensitive(m, "tool_call_id"))) return -1;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {
            if (seen_chat || !jc) return -1;
            const char *text = native_extract_content(jc, buf);
            if (!text) return -1;
            if (*text) {
                if (!sys_acc || !*sys_acc) sys_acc = text;
                else {
                    const char *joined = native_msg_buf_take(buf, native_join_text(sys_acc, text));
                    if (!joined) return -1;
                    sys_acc = joined;
                }
            }
            continue;
        }
        seen_chat = 1;
        int is_tool_resp = nl && !strcmp(role, "tool");
        int want_asst = !strcmp(role, "assistant");
        if (!want_asst && !is_tool_resp && strcmp(role, "user")) return -1;
        const char *text = "";
        if (jc && !cJSON_IsNull(jc)) {
            text = native_extract_content(jc, buf);
            if (!text) return -1;
        } else if (!want_asst || !has_calls) {
            return -1;
        }
        uint8_t tflag = 0;
        if (want_asst && has_calls) {
            text = native_format_tool_calls(text, jcalls, buf);
            if (!text) return -1;
            tflag = 1;
            q->allow_tools = 1;
        } else if (is_tool_resp) {
            Sb sb = {0};
            sb_add(&sb, "<tool_response>\n");
            sb_add(&sb, text);
            sb_add(&sb, "\n</tool_response>");
            text = native_msg_buf_take(buf, sb.s);
            if (!text) return -1;
            tflag = 1;
            q->allow_tools = 1;
        }
        if (q->turn_count == 0) {
            if (want_asst) return -1;
            if (q->turn_count >= max) return -1;
            turn_flags[q->turn_count] = tflag;
            messages[q->turn_count++] = text;
        } else {
            int last_asst = ((q->turn_count - 1) & 1) != 0;
            if (want_asst == last_asst) {
                const char *joined = native_msg_buf_take(buf, native_join_text(messages[q->turn_count - 1], text));
                if (!joined) return -1;
                messages[q->turn_count - 1] = joined;
                turn_flags[q->turn_count - 1] |= tflag;
            } else {
                if (q->turn_count >= max) return -1;
                turn_flags[q->turn_count] = tflag;
                messages[q->turn_count++] = text;
            }
        }
    }
    if (nl && rq->observe_json) {
        const char *jhint = "Respond strictly with a single valid JSON object and no markdown code fences or extra prose.";
        if (!sys_acc || !*sys_acc) sys_acc = jhint;
        else {
            const char *joined = native_msg_buf_take(buf, native_join_text(sys_acc, jhint));
            if (!joined) return -1;
            sys_acc = joined;
        }
    }
    q->system = (sys_acc && *sys_acc) ? sys_acc : NULL;
    if (!(q->turn_count & 1)) return -1;
    q->turns = messages;
    q->turn_flags = turn_flags;
    if (!nl && (q->turn_count != 1 || q->system)) return -1;
    return 0;
}
static int native_count(void *user,const ChatRequest *rq,int *n) {
    NativeServer *server=user;
    int nl = text_runtime_family(server->rt) == TP_LIGHTNING;
    Tools *tl = (nl && rq->tools && cJSON_GetArraySize(rq->tools)) ? tools_from_defs(rq->tools) : NULL;
    if (tl && !tools_count(tl)) { tools_free(tl); tl = NULL; }
    const char *messages[2048]; uint8_t turn_flags[2048]; TextRequest q={0}; NativeMsgBuf buf={0};
    int rc = native_messages(server,rq,&q,messages,turn_flags,2048,tl,&buf) ? -1 : text_runtime_count(server->rt,&q,n);
    native_msg_buf_free(&buf);
    tools_free(tl);
    return rc;
}
static int native_prefill_chat(NativeServer *server, const ChatRequest *rq,
                               int (*alive)(void *), void *client,
                               int *out_cached, int *out_prefilled) {
    int nl = text_runtime_family(server->rt) == TP_LIGHTNING;
    Tools *tl = (nl && rq->tools && cJSON_GetArraySize(rq->tools)) ? tools_from_defs(rq->tools) : NULL;
    if (tl && !tools_count(tl)) { tools_free(tl); tl = NULL; }
    const char *messages[2048]; uint8_t turn_flags[2048]; TextRequest q={0}; NativeMsgBuf buf={0};
    if (native_messages(server, rq, &q, messages, turn_flags, 2048, tl, &buf) != 0) {
        native_msg_buf_free(&buf);
        tools_free(tl);
        return 0;
    }
    q.cache_prefix = 1;
    int n = 0;
    if (text_runtime_count(server->rt, &q, &n) == TEXT_RUN_OK && n > 20) {
        int target_n = n - 4;
        int max_ctx = server->base->context - 64;
        if (target_n > max_ctx) target_n = max_ctx;
        if (target_n >= 16) {
            SrvPrefillStop sc = { alive, client };
            (void)text_runtime_prefill(server->rt, &q, target_n, srv_prefill_stop, &sc,
                                       out_cached, out_prefilled);
        }
    }
    native_msg_buf_free(&buf);
    tools_free(tl);
    return 0;
}
typedef struct {
    Stream x;
    Sb raw;
    int has_tools;
    int in_tc;
    char hold_tc[16];
    size_t nhold_tc;
} NativeOutCtx;

static int native_stop(void *ud) {
    NativeOutCtx *o = (NativeOutCtx *)ud;
    return srv_stop(&o->x);
}
static int native_reasoning(void *ud,const char *bytes,size_t n) {
    NativeOutCtx *o = (NativeOutCtx *)ud;
    Stream *x = &o->x;
    if (x->stopped) return 0;
    if (x->t_first<0 && n) x->t_first=now_sec();
    x->mode=0;
    st_route(x,bytes,n);
    return sink_gone((void *)x->sk);
}
static void native_tool_filter(NativeOutCtx *o, const char *bytes, size_t n) {
    Stream *x = &o->x;
    size_t len = o->nhold_tc + n;
    char *all = (char *)malloc(len + 1);
    if (!all) return;
    if (o->nhold_tc) memcpy(all, o->hold_tc, o->nhold_tc);
    if (n) memcpy(all + o->nhold_tc, bytes, n);
    all[len] = 0;
    o->nhold_tc = 0;
    const char *p = all, *end = all + len;
    while (p < end && !x->stopped) {
        if (o->in_tc) {
            const char *cl = strstr(p, "</tool_call>");
            if (!cl) cl = strstr(p, "</function>");
            if (cl) {
                size_t tag_len = (cl[2] == 't') ? 12u : 11u;
                p = cl + tag_len;
                o->in_tc = 0;
                continue;
            }
            size_t rem = (size_t)(end - p);
            size_t keep = rem < 11u ? rem : 11u;
            memcpy(o->hold_tc, end - keep, keep);
            o->nhold_tc = keep;
            break;
        }
        const char *op = strstr(p, "<tool_call>");
        const char *fn = strstr(p, "<function=");
        if (fn && (!op || fn < op)) op = fn;
        if (op) {
            if (op > p) st_text(x, p, (size_t)(op - p));
            p = op + (op[1] == 't' ? 11u : 10u);
            o->in_tc = 1;
            continue;
        }
        size_t rem = (size_t)(end - p), keep = 0;
        for (size_t l = rem < 10u ? rem : 10u; l > 0 && !keep; --l) {
            if (!strncmp(end - l, "<tool_call>", l) || !strncmp(end - l, "<function=", l)) keep = l;
        }
        if (rem > keep) st_text(x, p, rem - keep);
        if (keep) { memcpy(o->hold_tc, end - keep, keep); o->nhold_tc = keep; }
        break;
    }
    free(all);
}
static int native_output(void *ud,const char *bytes,size_t n) {
    NativeOutCtx *o = (NativeOutCtx *)ud;
    Stream *x = &o->x;
    if (x->stopped) return 0;
    if (x->t_first<0 && n) x->t_first=now_sec();
    x->mode=1;
    if (o->has_tools) {
        sb_addn(&o->raw, bytes, n);
        native_tool_filter(o, bytes, n);
    } else {
        st_text(x,bytes,n);
    }
    return sink_gone((void *)x->sk);
}
static int native_parse_tool_calls(const char *raw, Tools *tl, const ChatSink *sk,
                                   Stream *x, ChatResult *res) {
    if (!raw || !*raw || !tl) return 0;
    int emitted = 0;
    const char *p = raw;
    while (*p && !sink_gone((void *)sk)) {
        const char *open = strstr(p, "<tool_call>");
        const char *body = NULL, *close = NULL;
        if (open) {
            body = open + 11;
            close = strstr(body, "</tool_call>");
            if (!close) { res->delivery.incomplete_tool = 1; break; }
            p = close + 12;
        } else {
            const char *fn = strstr(p, "<function=");
            if (!fn) break;
            body = fn;
            const char *fe = strstr(fn, "</function>");
            if (!fe) { res->delivery.incomplete_tool = 1; break; }
            close = fe + 11;
            p = close;
        }
        size_t blen = (size_t)(close - body);
        char *inner = (char *)malloc(blen + 1);
        if (!inner) break;
        memcpy(inner, body, blen);
        inner[blen] = 0;
        const char *s = inner;
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
        char *converted = (*s == '{') ? json_call_to_qwen(s) : NULL;
        const char *candidate = converted ? converted : inner;
        ToolCall c;
        server_json_enter();
        int bad = tools_parse(tl, candidate, &c);
        server_json_leave();
        free(converted);
        free(inner);
        if (bad) {
            res->delivery.incomplete_tool = 1;
            char b[300];
            snprintf(b, sizeof b, "\n[tool call not understood: %.200s]", c.error ? c.error : "");
            sb_add(&x->text, b);
            sk->text(sk->u, b, strlen(b));
            tools_call_free(&c);
            continue;
        }
        char id[40];
        snprintf(id, sizeof id, "call_%08x%04x",
                 (unsigned)(rng_next() & 0xffffffffu), (unsigned)(rng_next() & 0xffffu));
        sk->tool_call(sk->u, emitted, id, tools_name(tl, c.tool), c.args);
        ++emitted;
        ++res->delivery.tools;
        tools_call_free(&c);
    }
    return emitted;
}
static int native_chat(void *user,const ChatRequest *rq,const ChatSink *sk,ChatResult *res) {
    double start=now_sec();
    NativeServer *server=user;
    const char *messages[2048];
    uint8_t turn_flags[2048];
    NativeMsgBuf mbuf={0};
    Settings s=*server->base;
    TextRequest q={0};
    NativeSampler sampler={0};
    int nl=text_runtime_family(server->rt)==TP_LIGHTNING;
    Tools *tl = (nl && rq->tools && cJSON_GetArraySize(rq->tools)) ? tools_from_defs(rq->tools) : NULL;
    if (tl && !tools_count(tl)) { tools_free(tl); tl = NULL; }
    memset(res,0,sizeof *res);
    res->first_model_answer_s=res->first_internal_s=-1;
    if (g_tls_req_gram.gbnf || g_tls_req_gram.schema) {
        tools_free(tl);
        res->status = 400;
        snprintf(res->error, sizeof res->error, "strict GBNF / json_schema token masking requires a v1/v2/v3 or GGUF model runtime (json_object is supported here)");
        return -1;
    }
    if (native_messages(server,rq,&q,messages,turn_flags,2048,tl,&mbuf)) {
        native_msg_buf_free(&mbuf);
        tools_free(tl);
        snprintf(res->error,sizeof res->error,"%s",nl ?
                 "Lightning needs text messages ending in user without images" :
                 "DiffusionGemma needs one user text message without tools or thinking");
        res->status=400; return -1;
    }
    int n=0;
    int cnt_rc = text_runtime_count(server->rt,&q,&n);
    if (nl && srv_ctx_shift_enabled()) {
        int min_room = (rq->max_tokens > 0 && rq->max_tokens < 256) ? rq->max_tokens : 256;
        if (min_room > s.context / 4) min_room = s.context / 4;
        if (min_room < 32) min_room = 32;
        if (cnt_rc != 0 || s.context - n < min_room) {
            int dropped_turns = 0;
            while (q.turn_count >= 3 && (cnt_rc != 0 || s.context - n < min_room)) {
                q.turns += 2;
                if (q.turn_flags) q.turn_flags += 2;
                q.turn_count -= 2;
                dropped_turns += 2;
                cnt_rc = text_runtime_count(server->rt, &q, &n);
            }
            if (dropped_turns > 0 && cnt_rc == 0)
                fprintf(stderr, "[context-shift: trimmed %d oldest turns -> %d/%d prompt tokens]\n",
                        dropped_turns, n, s.context);
        }
    }
    if (cnt_rc != 0) {
        native_msg_buf_free(&mbuf);
        tools_free(tl);
        snprintf(res->error,sizeof res->error,"invalid, reserved or oversized prompt");
        res->status=400; return -1;
    }
    int room=s.context-n;
    if (!nl) room=request_canvas_room(room);
    if (room<=0) {
        native_msg_buf_free(&mbuf);
        tools_free(tl);
        res->status=400; snprintf(res->error,sizeof res->error,"context has no space for an answer"); return -1;
    }
    int wanted=rq->max_tokens>0 ? rq->max_tokens : s.max_tokens;
    q.limit=wanted>room ? room : wanted;
    if (nl) {
        q.cache_prefix = server->prefix_cache && !s.shared_prefix_pages;
        q.thinking_budget = s.thinking_budget;
        if (rq->temperature>=0) s.temperature=rq->temperature;
        if (rq->top_p>=0) s.top_p=rq->top_p;
        if (rq->top_k>=0) s.top_k=rq->top_k;
        if (rq->has_presence) s.presence_penalty=rq->presence_penalty;
        if (native_sampling(&sampler,&q,&s)) {
            native_msg_buf_free(&mbuf);
            tools_free(tl);
            res->status=400; snprintf(res->error,sizeof res->error,"invalid or unavailable sampler"); return -1;
        }
    } else {
        if (rq->temperature>=0 || rq->top_k>=0 || rq->top_p>=0 || rq->has_presence || rq->seed>INT_MAX) {
            native_msg_buf_free(&mbuf);
            tools_free(tl);
            res->status=400; snprintf(res->error,sizeof res->error,"DiffusionGemma uses a fixed canvas sampler and a 31-bit seed"); return -1;
        }
        q.seed_set=1; q.seed=rq->seed>=0 ? (int)rq->seed : (int)s.seed;
    }
    NativeOutCtx octx = {0};
    octx.x = (Stream){.sk=sk,.stop=rq->stop,.nstop=rq->nstop,.t_first=-1,.t_answer=-1,.mode=q.thinking?0:1};
    octx.has_tools = (tl != NULL);
    q.reasoning_output = q.thinking ? native_reasoning : NULL;
    TextResult out={0};
    uint64_t saved_rng=rng_state;
    if (rq->seed>=0) rng_state=(uint64_t)rq->seed*UINT64_C(0x9E3779B97F4A7C15)^UINT64_C(0x5DEECE66D);
    double invoked=now_sec();
    int rc=text_runtime_run(server->rt,&q,native_output,native_stop,&octx,&out,res->error,sizeof res->error);
    native_sampling_free(&sampler);
    native_msg_buf_free(&mbuf);
    Stream *x = &octx.x;
    if (rc==TEXT_RUN_CANCELLED && x->stopped && !sink_gone((void *)sk)) {
        rc=TEXT_RUN_OK; res->error[0]=0;
    }
    if (!rc && !x->stopped && octx.has_tools && !octx.in_tc && octx.nhold_tc) {
        st_text(x, octx.hold_tc, octx.nhold_tc);
        octx.nhold_tc = 0;
    }
    if (!rc && !x->stopped && x->nhold) st_answer(x,x->hold,x->nhold);
    int n_emitted_tools = 0;
    if (!rc && tl && !sink_gone((void *)sk))
        n_emitted_tools = native_parse_tool_calls(octx.raw.s, tl, sk, x, res);
    if (!rc && sink_gone((void *)sk)) rc=TEXT_RUN_CANCELLED;
    if (rq->seed>=0 || rc) rng_state=saved_rng;
    if (rc) {
        res->status=rc==TEXT_RUN_CANCELLED?499:rc==TEXT_RUN_INVALID?400:500;
        if (!*res->error) snprintf(res->error,sizeof res->error,"generation interrupted");
    }
    res->prompt_tokens=out.prompt_tokens;
    res->cached_tokens=out.cached_tokens;
    res->completion_tokens=out.output_tokens;
    res->spec_drafted=out.spec_drafted;
    res->spec_accepted=out.spec_accepted;
    res->spec_rounds=out.spec_rounds;
    res->spec_kind=out.spec_drafted>0
        ? (out.spec_solospec ? SPEC_KIND_SOLOSPEC : SPEC_KIND_COPY)
        : SPEC_KIND_NONE;
    res->fresh_prefill_s=res->prefill_s=out.prefill_s;
    res->restore_s=res->latency_restore_s=out.restore_s;
    res->decode_s=out.generation_s;
    if (x->stopped && !res->decode_s) res->decode_s=fmax(0,now_sec()-invoked-out.prefill_s);
    res->ttft_s=(x->t_first>=0 ? x->t_first : now_sec())-start;
    if (x->t_answer>=0) res->first_model_answer_s=x->t_answer-start;
    if (out.first_token_s>=0) res->first_internal_s=invoked-start+out.first_token_s;
    res->total_s=now_sec()-start;
    res->delivery.end=rc==TEXT_RUN_CANCELLED ? CHAT_END_CANCELLED : rc ? CHAT_END_ERROR :
        x->stopped ? CHAT_END_STOP_SEQUENCE : out.stop_token ? CHAT_END_EOS :
        wanted>room ? CHAT_END_CONTEXT : CHAT_END_BUDGET;
    res->delivery.visible=delivery_visible(x->text.s,x->text.n);
    res->delivery.reasoning=x->has_reasoning || out.reasoning_tokens>0;
    res->delivery.json=delivery_json(x->text.s,x->text.n,rq->observe_json);
    delivery_finish(&res->delivery);
    strcpy(res->finish, n_emitted_tools > 0 ? "tool_calls" : (x->stopped || out.stop_token ? "stop" : "length"));
    free(x->hold); free(x->text.s); free(octx.raw.s); tools_free(tl);
    return rc ? -1 : 0;
}

static int native_serve(const Settings *s,const TextRuntimeOptions *opts,const char *host,int port,const char *ini_path) {
    char err[256]="",id[sizeof s->model];
    console_init();
    TextRuntime *rt = text_runtime_open(s->model,opts,err,sizeof err);
    if (!rt) { fprintf(stderr,"model: %s\n",err); return 1; }
    Srv *S = (Srv *)calloc(1, sizeof *S);
    if (!S) { text_runtime_close(rt); fputs("server: cannot allocate session state\n",stderr); return 1; }
    S->cur_slot = -1;
    S->text_rt = rt;
    S->base = *s;
    S->prefix_cache = s->prefix_cache;
    S->max_slots = s->max_slots >= 1 ? (s->max_slots > 16 ? 16 : s->max_slots) : 1;
    if (S->max_slots > 1 || s->shared_prefix_pages) S->slots = (SrvSlot *)calloc((size_t)S->max_slots, sizeof *S->slots);
    if (!S->slots) S->max_slots = 1;
    snprintf(S->effort_default, sizeof S->effort_default, "%s", "off");
    srv_stem(s->model, id, sizeof id);
    snprintf(S->model_id, sizeof S->model_id, "%s", id);
    snprintf(S->ini_path, sizeof S->ini_path, "%s", (ini_path && ini_path[0]) ? ini_path : "vkllm.ini");
    ServerEngine eng = {
        .user = S, .model_id = id, .max_slots = S->max_slots, .server_queue = s->server_queue,
        .chat = srv_chat, .count_tokens = srv_count, .decide = srv_decide, .decide_live = srv_decide_live,
        .list_library = srv_list_library, .switch_model = srv_switch_model, .manage_config = srv_manage_config,
        .prefill_chat = srv_prefill_chat, .manage_sessions = srv_manage_sessions, .import_model = srv_import_model,
        .transcribe_audio = srv_transcribe_audio, .synthesize_speech = srv_synthesize_speech
    };
    pool_set_server_interactive(1);
    int rc = server_run(host,port,&eng);
    srv_clear_img_cache(S);
    srv_close_speech(S);
    if (S->vis) vision_free(S->vis);
    srv_drop_root(S);
    srv_radix_clear(S);
    if (S->slots) for (int k = 0; k < S->max_slots; k++) srv_drop_slot(&S->slots[k]);
    free(S->slots);
    if (S->text_rt) text_runtime_close(S->text_rt);
    if (S->embed_m) model_free(S->embed_m);
    if (S->m) model_free(S->m);
    free(S->logits);
    free(S);
    return rc;
}

typedef struct {
    const char *prompt,*file,*ids,*host,*config,*write_path,*model_locator;
    int raw,serve,port,auto_flag,explain,show,dry,write;
    uint32_t allowed_modes;
    AutoProfile profile;
    ModelConfig *cfg;
    int temporary;
    const Settings *compare;
} NativeRun;
static int native_pinned(const char *key) {
    return g_set[find_opt(key)]==AUTO_SRC_CLI;
}
/* Start manual raw execution from a clean set of explicitly supported pins.
   Resolve defaults before loader_options, so generation sees the same policy. */
static int manual_raw_settings(Settings *s) {
    static const char *const accepted[]={
        "model","models_dir","threads","context","batch","max_tokens","temperature","seed",
        "gpu_layers","quiet","top_k","top_p","presence_penalty"
    };
    reset_model_defaults(s,1);
    for (int k=0;k<N_OPTS;k++) if (g_set[k]==AUTO_SRC_CLI) {
        int allowed=0;
        for (size_t i=0;i<sizeof accepted/sizeof *accepted;i++)
            if (!strcmp(OPTS[k].name,accepted[i])) allowed=1;
        if (!allowed) {
            fprintf(stderr,"manual raw CPU mode does not support %s\n",OPTS[k].name);
            return -1;
        }
    }
    if (!native_pinned("context")) s->context=4096;
    if (!native_pinned("batch")) s->batch=16;
    if (!native_pinned("max_tokens")) s->max_tokens=128;
    if (!native_pinned("temperature")) s->temperature=0;
    if (!native_pinned("presence_penalty")) s->presence_penalty=0;
    if (!native_pinned("gpu_layers")) s->gpu_layers=0;
    if (!native_pinned("model") || !s->model[0] || s->gpu_layers ||
        s->context<1 || s->context>8192 || s->batch<1 || s->batch>128 ||
        s->max_tokens<1 || s->threads<0 || s->threads>256) {
        fputs("--loopres requires -m FILE, CPU only, context 1..8192, batch 1..128, positive -n and threads 0..256\n",stderr);
        return -1;
    }
    strcpy(s->kv_type,"f16");
    strcpy(s->effort,"off");
    s->gpu_experts=s->gpu_expert_cache=s->gpu_head=s->gpu_sample=s->gpu_replay=0;
    s->moe_prefill_gpu=s->prompt_refill=s->prefix_cache=s->tool_cache=0;
    s->vision=s->mtp=s->copy_ahead=s->fast_scores=s->loop_guard=s->thinking_budget=0;
    return 0;
}
static int native_plan(Settings *s,int family,const NativeRun *run,AutoPlan *plan) {
    int nl=family==TP_LIGHTNING;
    const char *name=nl?(path_is_cascade3(s->model)?"Nemotron Cascade 3":"Nemotron Lightning"):"DiffusionGemma";
    int head=s->gpu_head==1 && opt_is_set(find_opt("gpu_head"));
    int nl_gpu_allowed=nl && (run->allowed_modes&PKG_MODE_VULKAN);
    int full_gpu=nl_gpu_allowed && s->gpu_layers!=0;
    if (s->gpu_head>1 || s->gpu_head<-1 || s->gpu_device<-1 ||
        (head && !(run->allowed_modes&PKG_MODE_VOCAB_HEAD)) ||
        (!nl_gpu_allowed && s->gpu_layers!=0 && opt_is_set(find_opt("gpu_layers"))) ||
        s->gpu_prefill_only || s->draft_gpu_layers ||
        (!head && !full_gpu && s->gpu_device>=0 && native_pinned("gpu_device")) ||
        (!full_gpu && s->gpu_expert_cache>0 && native_pinned("gpu_expert_cache"))) {
        fputs(nl ? "Invalid GPU options for Nemotron Lightning. Use --gpu 0 for CPU, --gpu 0 --gpu-head 1 for Vulkan head only, or --gpu 99 (default) for full 52-layer Vulkan.\n"
                 : "No transformer layer offload for DiffusionGemma. Use --gpu 0.\n",stderr);
        return 1;
    }
    if (nl && s->solospec[0] && head && !full_gpu) {
        fputs("Nemotron Lightning SoloSpec requires --gpu 99 (full Vulkan) or --gpu 0 (CPU); --gpu-head 1 is unsupported with --solospec.\n",stderr);
        return 1;
    }
    if (s->tools[0] || (!nl && s->solospec[0]) || s->draft_model[0] || (!nl && s->control_vector[0]) ||
        s->kv_ssd[0] || s->kv_sparse_pages || s->shared_prefix_pages || s->skip_inputs ||
        s->spec_cost || s->copy_index || s->memory_pressure || s->sustained_policy || s->grammar_head ||
        (native_pinned("mtp") && s->mtp) || (native_pinned("repack") && s->repack) ||
        (native_pinned("preload") && s->preload) || (native_pinned("fast_scores") && s->fast_scores) ||
        (native_pinned("vision") && s->vision) || (native_pinned("kv_type") && strcmp(s->kv_type,"auto")) ||
        (native_pinned("max_slots") && s->max_slots!=1) ||
        (!nl && native_pinned("prefix_cache") && s->prefix_cache) ||
        (nl ? !nl_effort_valid(s->effort) : (strcmp(s->effort,"off") && strcmp(s->effort,"auto") && strcmp(s->effort,"none"))) ||
        (!nl && (s->system[0] || native_pinned("temperature") || native_pinned("top_p") ||
                 native_pinned("top_k") || native_pinned("presence_penalty")))) {
        fprintf(stderr,"%s: text only, fixed cache, no thinking, drafts, tools, adapters or optional weight/cache policies.%s\n",
                name,nl?"":" DiffusionGemma accepts a single user message and a fixed sampler.");
        return 1;
    }
    if (s->threads<0 || s->threads>256 || s->context<1 || s->max_tokens<1 ||
        (!nl && (s->seed<0 || s->seed>INT_MAX)) || (nl && (s->temperature<0 || s->top_k<0 ||
        s->top_p<=0 || s->top_p>1 || fabs(s->presence_penalty)>FLT_MAX))) {
        fputs("Invalid thread, context, token or sampling settings\n",stderr); return 1;
    }
    int cores=cpu_count(); if (cores<1) cores=1; if (cores>256) cores=256;
    if (!s->threads) s->threads=run->profile==CAL_BATTERY && cores>1 ? cores/2 : cores;
    SysMemorySnapshot mem; sys_memory_snapshot(&mem);
    int known=!!(mem.valid&SYS_MEM_HOST_AVAILABLE);
    uint64_t avail=known?mem.host_available_bytes:0;
    if (g_set[find_opt("context")]==AUTO_SRC_BUILTIN)
        s->context=(!known || avail<(8ull<<30) || run->profile==CAL_BATTERY) ? 4096 : nl ? 16384 : 8192;
    if (g_set[find_opt("max_tokens")]==AUTO_SRC_BUILTIN)
        s->max_tokens=s->context<1024 ? s->context/4 : nl ? 512 : 256;
    int reserve=nl && !run->prompt && !run->file && !run->ids && !run->serve ? 2 : 0;
    if (s->max_tokens<=0 || s->max_tokens>=s->context-reserve ||
        (!nl && s->max_tokens>request_canvas_room(s->context-1))) {
        fputs("Output budget leaves no prompt space. Reduce -n or increase -c.\n",stderr); return 1;
    }
    if (nl) {
        if (g_set[find_opt("temperature")]==AUTO_SRC_BUILTIN) s->temperature=0;
        if (g_set[find_opt("presence_penalty")]==AUTO_SRC_BUILTIN) s->presence_penalty=0;
    } else if (g_set[find_opt("seed")]==AUTO_SRC_BUILTIN) s->seed=1;
    if (!s->quiet && (s->mtp || s->repack || s->preload || s->fast_scores || strcmp(s->kv_type,"auto")) &&
        (*run->config || run->explain))
        fprintf(stderr,"%s uses mapped weights and its own KV layout. Generic preload, repack, fast scores and MTP are inactive.\n",name);
    if (!nl || !nl_effort_thinking(s->effort)) strcpy(s->effort,"off");
    strcpy(s->kv_type,"auto");
    s->gpu_layers=full_gpu ? (s->gpu_layers<0 || s->gpu_layers>52 ? 52 : s->gpu_layers) : 0;
    s->gpu_head=full_gpu ? 1 : head;
    s->gpu_sample=s->gpu_replay=s->moe_prefill_gpu=s->prompt_refill=0;
    s->gpu_experts=0;
    s->gpu_expert_cache=full_gpu ? (s->gpu_expert_cache>0 ? s->gpu_expert_cache : 0) : 0;
    s->mtp=s->mtp_adapt=s->copy_ahead=s->fast_scores=s->preload=s->repack=s->engram_cache=0;
    s->vision=s->loop_guard=0; s->max_slots=1; s->batch=1;
    if (!nl) { s->prefix_cache=0; s->thinking_budget=0; }
    TextPlanInfo info; char err[256]="";
    if (text_plan_info(s->model,s->context,&info,err,sizeof err) || info.family!=family) {
        fprintf(stderr,"model: %s\n",*err?err:"model changed during planning"); return 1;
    }
    if (known && info.workspace>avail) {
        fprintf(stderr,"Not enough available host memory for at least %.3f GiB workspace\n",info.workspace/1073741824.); return 1;
    }
    plan->tier=name;
    const char *keys[]={"threads","context","max_tokens","batch","gpu_layers","gpu_device","gpu_head",
                        "effort","kv_type","max_slots","prefix_cache","mtp","preload","repack","fast_scores",
                        "vision","seed","temperature","top_p","top_k","presence_penalty"};
    _Static_assert(sizeof keys/sizeof *keys<=AUTO_MAX_ITEMS,"native plan too large");
    for (size_t i=0;i<sizeof keys/sizeof *keys;++i) {
        int k=find_opt(keys[i]);
        if (!nl && i>=17) continue;
        AutoItem *item=&plan->item[plan->n++];
        if (k<0 || format_opt(s,k,item->val,sizeof item->val)) return 1;
        item->origin=g_set[k]==AUTO_SRC_BUILTIN ? AUTO_SRC_RULE : g_set[k];
        item->is_str=OPTS[k].type==T_STR;
        snprintf(item->key,sizeof item->key,"%s",keys[i]);
        snprintf(item->why,sizeof item->why,"%s",i==0?"CPU workers":i==1?"sequence capacity":
                 i==2?"per-answer budget":i>=16?"sampler setting":"family capability");
    }
    if (!s->quiet || run->dry || run->explain || run->write || run->show) {
        fprintf(stderr,"%s | %s | %d threads | %d context | %d output | %s%s\n",
                name,full_gpu?"Vulkan 52-layer + AVX2 cold experts":head?"CPU + requested Vulkan output head":"CPU",
                s->threads,s->context,s->max_tokens,
                nl?(s->temperature>0?"sampled":"greedy"):"diffusion",
                (nl && s->solospec[0])?" | SoloSpec":"");
        if (run->auto_flag || run->show || run->write) {
            fprintf(stderr,"Mapped %.2f GiB, workspace lower bound %.3f GiB. ",
                    info.mapped/1073741824.,info.workspace/1073741824.);
            if (known) fprintf(stderr,"Host available %.2f GiB. ",avail/1073741824.);
            else fputs("Host availability unknown. ",stderr);
            fputs("Residency and peak fit unverified.\n",stderr);
            if (full_gpu) fputs("Vulkan 52-layer resident backbone ~1.64 GiB + dynamic NVFP4 expert cache (capped <= 60% VRAM).\n",stderr);
            else if (head) fputs("Vulkan head matrix estimate 189 MiB packed or 1344 MiB expanded, plus buffers, staging and driver memory. Preview does not probe devices.\n",stderr);
            if (known && info.mapped>avail-info.workspace)
                fputs("The full mapping exceeds available headroom. Paging may slow generation.\n",stderr);
        }
        if (run->explain || run->dry) auto_print_plan(plan,stderr,"  ");
    }
    return 0;
}

static int native_run(Settings *s,int family,const NativeRun *run) {
    if (!!run->prompt+!!run->file+!!run->ids+run->serve>1 ||
        (run->raw && !run->prompt && !run->file) || ((run->raw || run->ids) && *s->system)) {
        fputs("Select one prompt source or --serve. Raw text and token IDs bypass system prompts.\n",stderr);
        return 1;
    }
    if (family == TP_LIGHTNING && s->solospec[0] && !native_pinned("solospec") && !path_is_pinned_lightning(s->model)) {
        if (!s->quiet)
            fputs("note: ignoring INI solospec adapter (requires pinned Nemotron 3.5 Lightning base model)\n", stderr);
        s->solospec[0] = 0;
    }
    Settings srv_base = *s;
    AutoPlan plan={0};
    if (native_plan(s,family,run,&plan)) return 1;
    if (run->compare) return print_auto_advice(run->compare,s,&plan,0,run->dry);
    if (run->show) { show_config(s,run->config); return 0; }
    if (run->dry) return 0;
    if (run->write) {
        if (run->cfg->setup) return save_profile(run->cfg,&plan,s);
        const char *ini=run->write_path ? run->write_path : *run->config ? run->config : "vkllm.ini";
        if (write_ini(ini,&plan,s,!strcmp(ini,run->config) ? run->model_locator : NULL)) {
            fprintf(stderr,"cannot write %s\n",ini); return 1;
        }
        fprintf(stderr,"wrote %s\n",ini); return 0;
    }
    if (run->temporary && activate_session_ini(s,&plan)) return 1;
    AutoGpuCollection gpu={0};
    int cvec_first = 0, cvec_last = 0;
    if (family == TP_LIGHTNING && s->control_vector[0] && s->control_vector_layers[0]) {
        if (sscanf(s->control_vector_layers, "%d-%d", &cvec_first, &cvec_last) != 2)
            cvec_first = cvec_last = atoi(s->control_vector_layers);
    }
    TextRuntimeOptions opts={.threads=s->threads,.context=s->context,.quiet=s->quiet,.expected_family=family,
                             .solospec=(family==TP_LIGHTNING && s->solospec[0])?s->solospec:NULL,
                             .control_vector=(family==TP_LIGHTNING && s->control_vector[0] && s->control_vector_scale!=0)?s->control_vector:NULL,
                             .cvec_scale=(float)s->control_vector_scale,
                             .cvec_mode=!strcmp(s->control_vector_mode,"add")?CVEC_ADD:CVEC_PROJECT,
                             .cvec_first=cvec_first,.cvec_last=cvec_last};
    int want_full = (family == TP_LIGHTNING && s->gpu_layers != 0);
    int want_gpu = want_full || s->gpu_head == 1;
    if (want_gpu) {
        /* Q4 evidence gates Vulkan device access for Lightning full-52 or head-only offload. */
        AutoGpuPins gate={{1,1},{s->gpu_device,s->gpu_device>=0},{0,1},{0,1}};
        int rc=auto_gpu_collect(&gate,0,now_sec()+10,NULL,&gpu);
        int i=gpu.result.selected;
        int ok=!rc && !gpu.decision.conflict && (gpu.decision.allowed&AUTO_GPU_DECODE) &&
            gpu.evidence.transport==AUTO_GPU_REPLY && gpu.payload==AUTO_PAYLOAD_VALID &&
            gpu.result.kind==GPU_RESULT_Q4_OK && i>=0 && i<gpu.result.devices.count &&
            session_identity_valid(i,&gpu.result.devices.dev[i]);
        if (!ok) {
            int explicit_gpu=(want_full && native_pinned("gpu_layers")) || (!want_full && s->gpu_head==1);
            if (explicit_gpu) {
                fprintf(stderr,"Vulkan %s unavailable: %s\n",want_full?"acceleration":"head",gpu.diagnostic);
                return 1;
            }
            if (!s->quiet)
                fprintf(stderr,"gpu: unavailable (%s); running Nemotron Lightning on CPU\n",gpu.diagnostic);
        } else {
            opts.head_device=&gpu.result.devices.dev[i];
            opts.full_gpu=want_full;
            opts.gpu_cache_mib=want_full && s->gpu_expert_cache>0 ? s->gpu_expert_cache : 0;
        }
    }
    rng_state ^= s->seed ? (uint64_t)s->seed : (uint64_t)(now_sec()*1e6);
    if (run->serve) {
        if (!srv_base.threads) srv_base.threads = s->threads;
        return native_serve(&srv_base,&opts,run->host,run->port,run->config);
    }
    TextRequest q={.prompt=run->prompt,.prompt_ids=run->ids,.limit=s->max_tokens,.raw=run->raw,.ids=!!run->ids};
    if (family==TP_LIGHTNING && !run->raw && !run->ids) {
        q.system=s->system;
        q.thinking=nl_effort_thinking(s->effort);
        q.thinking_budget=s->thinking_budget;
    }
    char *text=NULL;
    if (run->file) {
        FILE *f=fopen_utf8(run->file,"rb"); text=malloc(65537);
        size_t n=f && text ? fread(text,1,65537,f) : 0;
        int bad=!n || n>65536 || ferror(f) || memchr(text,0,n);
        if (f) fclose(f);
        if (bad) { free(text); fputs("Need a nonempty UTF-8 prompt file up to 65536 bytes\n",stderr); return 1; }
        text[n]=0; q.prompt=text;
    }
    NativeSampler a={0};
    if (family==TP_LIGHTNING) {
        if (native_sampling(&a,&q,s)) { free(text); fputs("Cannot initialize Lightning sampler\n",stderr); return 1; }
    } else { q.seed=(int)s->seed; q.seed_set=1; }
    int rc=text_cli_run(s->model,&opts,&q,!q.prompt && !q.prompt_ids,0);
    native_sampling_free(&a); free(text);
    return rc;
}

static int run_vram_leak_check(const Settings *s, const ModelOptions *mo_in, int cycles, ModelMeta *initial_gguf) {
    if (cycles < 1) cycles = 5;
    if (initial_gguf) model_meta_free(initial_gguf);
    if (!s->model[0] || !file_exists(s->model)) {
        fputs("error: --vram-leak-check requires -m MODEL\n", stderr);
        return 1;
    }
    int is_gguf = model_path_has_gguf_magic(s->model);
    uint64_t base_allocs = 0, base_bytes = 0, base_drv = 0;
    gpu_live_alloc_stats(&base_allocs, &base_bytes, &base_drv, s->gpu_device);
    uint64_t drv_after_c1 = 0, drv_after_last = 0;
    double peak_mib = 0.0;
    int leaked = 0;
    fprintf(stderr, "vram-leak-check: running %d load/prefill/decode/unload cycles on %s\n", cycles, s->model);
    for (int c = 0; c < cycles; c++) {
        ModelOptions mo = *mo_in;
        Model *m = NULL;
        if (is_gguf) {
            ModelMeta *meta = NULL;
            char err[256] = "";
            if (model_meta_open_local(s->model, &meta, err, sizeof err) != MODEL_META_OK || !meta) {
                fprintf(stderr, "vram-leak-check: cycle %d GGUF open failed: %s\n", c + 1, err);
                return 1;
            }
            m = model_load_gguf(meta, &mo);
        } else {
            m = model_load(s->model, &mo);
        }
        if (!m) {
            fprintf(stderr, "vram-leak-check: cycle %d model_load failed\n", c + 1);
            return 1;
        }
        uint64_t active_allocs = 0, active_bytes = 0;
        gpu_live_alloc_stats(&active_allocs, &active_bytes, NULL, s->gpu_device);
        /* Run a short prefill + 8-token decode to exercise KV, workspace, and head paths */
        int vocab = model_vocab(m);
        float *logits = (float *)malloc((size_t)vocab * sizeof(float));
        if (!logits) { model_free(m); return 1; }
        int prompt_toks[16];
        for (int i = 0; i < 16; i++) prompt_toks[i] = (i + 10) % vocab;
        int ok_fwd = (model_forward(m, prompt_toks, 16, logits, 0) == 0);
        int tok = 0;
        if (ok_fwd) {
            for (int v = 1; v < vocab; v++) if (logits[v] > logits[tok]) tok = v;
            for (int step = 0; step < 8 && ok_fwd; step++) {
                int next_id = tok;
                ok_fwd = (model_forward(m, &next_id, 1, logits, 0) == 0);
                if (ok_fwd) {
                    tok = 0;
                    for (int v = 1; v < vocab; v++) if (logits[v] > logits[tok]) tok = v;
                }
            }
        }
        free(logits);
        if (!ok_fwd) {
            fprintf(stderr, "vram-leak-check: cycle %d forward failed\n", c + 1);
            model_free(m);
            return 1;
        }
        uint64_t peak_allocs = 0, peak_bytes = 0;
        gpu_live_alloc_stats(&peak_allocs, &peak_bytes, NULL, s->gpu_device);
        double cur_mib = (double)peak_bytes / (1024.0 * 1024.0);
        if (cur_mib > peak_mib) peak_mib = cur_mib;
        model_free(m);
        uint64_t after_allocs = 0, after_bytes = 0, after_drv = 0;
        gpu_live_alloc_stats(&after_allocs, &after_bytes, &after_drv, s->gpu_device);
        if (c == 0) drv_after_c1 = after_drv;
        drv_after_last = after_drv;
        fprintf(stderr, "  cycle %d/%d: peak=%.2f MiB (%llu allocs) -> after_free: allocs=%llu bytes=%llu driver_usage=%.2f MiB\n",
                c + 1, cycles, cur_mib, (unsigned long long)peak_allocs,
                (unsigned long long)after_allocs, (unsigned long long)after_bytes,
                (double)after_drv / (1024.0 * 1024.0));
        if (after_allocs != base_allocs || after_bytes != base_bytes) leaked = 1;
    }
    double steady_delta_mib = (cycles >= 2) ? ((double)((int64_t)drv_after_last - (int64_t)drv_after_c1) / (1024.0 * 1024.0)) : 0.0;
    uint64_t final_allocs = 0, final_bytes = 0;
    gpu_live_alloc_stats(&final_allocs, &final_bytes, NULL, s->gpu_device);
    int pass = !leaked && final_allocs == 0 && final_bytes == 0;
    printf("VRAM_LEAK_CHECK status=%s cycles=%d peak_mib=%.2f live_allocs_after=%llu live_bytes_after=%llu steady_driver_delta_mib=%+.2f\n",
           pass ? "PASS" : "FAIL", cycles, peak_mib,
           (unsigned long long)final_allocs, (unsigned long long)final_bytes, steady_delta_mib);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    argv = utf8_argv(argc, argv);
    if (argc > 1 && !strcmp(argv[1], GPU_HELPER_ARG)) return gpu_helper_child(argc, argv);
    /* A prefix keeps option values, prompts and family-specific parsers intact. */
    if (argc>1 && !strcmp(argv[1],"--memory-report")) {
        if (argc<3) { fputs("usage: vkllm --memory-report MODE_OR_OPTIONS...\n",stderr); return 2; }
        sys_memory_report_enable();
        memmove(argv+1,argv+2,(size_t)(argc-2)*sizeof *argv);
        argv[--argc]=NULL;
    }
    /* Apply --vram-limit <MiB> early so gpu_probe, Smart Auto, --bench, --eval, and --serve all honor it. */
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-p") || !strcmp(a, "-f") || !strcmp(a, "-s") || !strcmp(a, "-m") || !strcmp(a, "--model") || !strcmp(a, "--config")) {
            i++; continue;
        }
        if (!strcmp(a, "--vram-limit")) {
            if (i + 1 >= argc) { fputs("--vram-limit needs a value in MiB (e.g. --vram-limit 4096)\n", stderr); return 2; }
            long long mib = strtoll(argv[++i], NULL, 10);
            if (mib < 64 || mib > 1048576LL) { fputs("--vram-limit expects 64..1048576 MiB\n", stderr); return 2; }
            char buf[32];
            snprintf(buf, sizeof buf, "%lld", mib);
#ifdef _WIN32
            _putenv_s("VKLLM_VRAM_LIMIT_MIB", buf);
#else
            setenv("VKLLM_VRAM_LIMIT_MIB", buf, 1);
#endif
        }
    }
    if (argc > 1 && !strcmp(argv[1], "--solospec-check")) {
        if (argc!=4) { fputs("usage: vkllm --solospec-check BASE.vklm DIR\n",stderr); return 2; }
        char err[512]={0};
        console_init();
        fputs("Checking Lightning tensors and hashing the adapter files and full base. This can take a few minutes.\n",stderr);
        ctrlc_set_writing(1);
        int rc=request_adapter_check(argv[2],argv[3],err,sizeof err);
        ctrlc_set_writing(0);
        if (rc) {
            fprintf(stderr,"SoloSpec check refused: %s\n",*err?err:"validation failed");
            return 1;
        }
        puts("SoloSpec adapter check passed (offline validation only; no inference or speedup implied).");
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--lut-compile-only")) {
        if (argc != 3) { fputs("usage: vkllm --lut-compile-only MODEL.vklm\n", stderr); return 2; }
        console_init();
        pool_init(0);
        return lut_compile_vklm_file(argv[2], 1, UINT64_C(16384) << 20) ? 1 : 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--lut-check")) {
        if (argc != 2) { fputs("usage: vkllm --lut-check\n", stderr); return 2; }
        console_init();
        pool_init(0);
        return model_lut_selftest() ? 1 : 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--asr-check")) {
        if (argc != 2 && argc != 3) { fputs("usage: vkllm --asr-check [MODELS_DIR]\n", stderr); return 2; }
        console_init();
        char aerr[512] = "";
        int arc = speech_asr_selftest(argc == 3 ? argv[2] : NULL, aerr, (int)sizeof aerr);
        if (arc) {
            if (aerr[0]) fprintf(stderr, "asr-check failed: %s\n", aerr);
            return 1;
        }
        puts("TinyASR native C23 self-test passed (SIMD/Fbank kernels, gzip inflate, TZF/TPAR/ONNX bounds, UTF-8 text normalization).");
        return 0;
    }
    if (argc>1 && !strcmp(argv[1],"--identify")) {
        if (argc!=3) { fputs("usage: vkllm --identify FILE\n",stderr); return 2; }
        PackageIdentity id=package_identify(argv[2]);
        printf("status=%s format=%s version=%u family=%s validation=header-only\n%s\n",
               package_status_name(id.status),id.format,(unsigned)id.version,id.family,id.hint);
        return id.status==PKG_RECOGNIZED ? 0 : 1;
    }
    if (argc>2 && !strcmp(argv[1],"--serve") &&
        (!strcmp(argv[2],"--animate") || !strcmp(argv[2],"--transcribe") || !strcmp(argv[2],"--synthesize"))) {
        char *mode=argv[2]; argv[2]=argv[1]; argv[1]=mode;
    }
    if (argc > 1 && !strcmp(argv[1], "--animate")) return fh_cli(argc, argv);
    if (argc > 1 && (!strcmp(argv[1],"--transcribe") || !strcmp(argv[1],"--synthesize")))
        return speech_cli(argc, argv);
    if (argc==2 && !strcmp(argv[1],TUNE_HELPER_ARG)) return trial_child();
    if (argc>1 && (!strcmp(argv[1],"--doctor") || !strcmp(argv[1],"--recommend"))) return advisor_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--text-cpu")) return text_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--convert")) return run_convert_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--requant")) return run_requant_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--slim-moe")) return run_slim_moe_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--extract-vector")) return run_extract_vector_cli(argc,argv);
    if (argc>1 && !strcmp(argv[1],"--grammar-check")) return gbnf_selftest();
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-p") || !strcmp(a, "-f") || !strcmp(a, "-s") || !strcmp(a, "-m") || !strcmp(a, "--model") || !strcmp(a, "--config")) {
            i++; continue;
        }
        if (!strcmp(a, "--eval")) return run_eval_cli(argc, argv);
        if (!strcmp(a, "--abliterate")) return run_abliterate_cli(argc, argv);
        if (!strcmp(a, "--bake-vector")) return run_bake_vector_cli(argc, argv);
        if (!strcmp(a, "--merge-lora")) return run_merge_lora_cli(argc, argv);
        if (!strcmp(a, "--merge")) return run_merge_cli(argc, argv);
        if (!strcmp(a, "--rollout")) return run_rollout_cli(argc, argv);
    }
    Settings s; defaults(&s);
    const char *prompt = NULL, *prompt_file = NULL, *cfg_arg = NULL;
    ModelConfig model_cfg_file={0};
    const char *images[16]; int n_images = 0;
    int raw = 0, loopres = 0, list_gpus = 0, show_cfg = 0, gpu_check = 0, vram_leak_check = 0, vram_leak_cycles = 5, bench_ram = 0, bench_mode = 0, bench_pp = 512, bench_tg = 128, bench_reps = 3, bench_warmup = 1, bench_json = 0, fast_always = 0, list_columns = 0, skip_all = 0;
    const char *bench_out = NULL;
    const char *cli_grammar = NULL, *cli_grammar_file = NULL, *cli_json_schema = NULL;
    const char *logits_test = NULL, *logits_out = NULL, *tokenize_file = NULL, *mtp_out = NULL, *prompt_ids = NULL, *tools_dump = NULL, *prompt_dump = NULL, *dflash_out = NULL, *hidden_dump = NULL;
    const char *vis_test[4] = {0};
    const char *decide_file = NULL; int decide_max_state = 1024, decide_debug = 0;
    const char *imat_out = NULL, *dense_imat_out = NULL, *imat_file = NULL;
    const char *imat_chunks_arg=NULL, *imat_window_arg=NULL, *quest_pages_arg=NULL, *quest_recent_arg=NULL;
    s.quest_recent=4;
    int imat_chunks = 64, imat_window = 256;
    int serve = 0, serve_port = 8080; char serve_host[128] = "127.0.0.1";
    AutoProfile profile=CAL_BALANCED;int profile_cli=0,calibrate=0,reset_history=0;
    int tune=0,use_tuning=0,explicit_auto=0;
    int hc_precision=-1;
    TuneUse tuning={0};
    ForecastCLI forecast={.prompt_tokens=-1,.cached_tokens=-1};
    int list_models=0;
    int auto_explain = 0, auto_flag = 0, auto_write = 0, auto_dry = 0, pull_only = 0, pull_dry = 0; const char *auto_write_path = NULL, *pull_spec = NULL, *pull_dir = NULL;

    /* Parse option boundaries once. A prompt that looks like a switch must
       never change which settings are loaded. CLI origins outrank INI values. */
    char cfg_path[1100]="";
    int optimize=0;
    unsigned char unpin[N_OPTS]={0};
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int idx;
#define NEXT (i + 1 < argc ? argv[++i] : (fprintf(stderr, "%s needs a value\n", a), exit(1), (char *)0))
#define SET_AT(index_, value_) do { const char *arg_value_ = (value_); if (set_opt(&s, (index_), arg_value_, OPT_EXPLICIT)) { fprintf(stderr, "bad value for %s: %s\n", a, arg_value_); return 1; } } while (0)
#define SETS(name, v) SET_AT(find_opt(name), v)
        if (!strcmp(a, "--config")) cfg_arg=NEXT;
        else if (!strcmp(a, "-m")) SETS("model", NEXT);
        else if (!strcmp(a, "-p")) prompt = NEXT;
        else if (!strcmp(a, "-f")) prompt_file = NEXT;
        else if (!strcmp(a, "-s")) SETS("system", NEXT);
        else if (!strcmp(a, "-n")) SETS("max_tokens", NEXT);
        else if (!strcmp(a, "-c")) SETS("context", NEXT);
        else if (!strcmp(a, "-t")) SETS("threads", NEXT);
        else if (!strcmp(a, "-b")) SETS("batch", NEXT);
        else if (!strcmp(a, "--temp")) SETS("temperature", NEXT);
        else if (!strcmp(a, "--gpu")) SETS("gpu_layers", NEXT);
        else if (!strcmp(a, "--lora")) {
            const char *lv = NEXT;
            if (s.lora[0]) {
                size_t cur = strlen(s.lora);
                if (cur + 1 + strlen(lv) < sizeof s.lora) snprintf(s.lora + cur, sizeof s.lora - cur, ";%s", lv);
            } else {
                SETS("lora", lv);
            }
        }
        else if (!strcmp(a, "--image")) { if (n_images < 16) images[n_images++] = NEXT; else NEXT; }
        else if (!strcmp(a, "--raw")) raw = 1;
        else if (!strcmp(a, "--loopres")) loopres = 1;
        else if (!strcmp(a, "--quest-verify-pages")) quest_pages_arg=NEXT;
        else if (!strcmp(a, "--quest-verify-recent")) quest_recent_arg=NEXT;
        else if (!strcmp(a, "--observe-json")) g_observe_json = 1;
        else if (!strcmp(a, "--decide")) decide_file = NEXT;
        else if (!strcmp(a, "--decide-max-state")) decide_max_state = atoi(NEXT);
        else if (!strcmp(a, "--decide-debug")) decide_debug = 1;
#ifndef VKLLM_METAL
        else if (!strcmp(a, "--metal")) {
            fputs("--metal requires make GPU=metal on Apple Silicon\n",stderr);
            return 1;
        }
#endif
        else if (!strcmp(a, "--list-gpus")) list_gpus = 1;
        else if (!strcmp(a, "--gpu-info")) list_gpus = 1;
        else if (!strcmp(a, "--gpu-check")) gpu_check = 1;
        else if (!strcmp(a, "--serve")) { serve = 1; if (i + 1 < argc && argv[i + 1][0] != '-') parse_hostport(argv[++i], serve_host, sizeof serve_host, &serve_port); }
        else if (!strcmp(a, "--port")) { serve = 1; serve_port = atoi(NEXT); }
        else if (!strcmp(a, "--host")) { serve = 1; snprintf(serve_host, sizeof serve_host, "%s", NEXT); }
        else if (!strcmp(a, "--auto")) explicit_auto = auto_flag = 1;
        else if (!strcmp(a, "--auto-optimize")) optimize=auto_flag=1;
        else if (!strcmp(a, "--setup")) model_cfg_file.setup=1;
        else if (!strcmp(a, "--list-models")) list_models=1;
        else if (!strcmp(a, "--auto-dflash-pilot")) s.auto_df_pilot=auto_flag=1;
        else if (!strcmp(a, "--auto-draft")) {
            const char *kind=NEXT;
            s.auto_draft=!strcmp(kind,"auto")?AD_AUTO:!strcmp(kind,"coding")?AD_CODING:!strcmp(kind,"prose")?AD_PROSE:0;
            if (!s.auto_draft) { fputs("--auto-draft expects auto, coding or prose\n",stderr); return 1; }
            auto_flag=1;
        }
        else if (!strcmp(a, "--auto-tune")) tune=1;
        else if (!strcmp(a,"--hc-precision")) {
            const char *mode=NEXT;
            if (!strcmp(mode,"default")) hc_precision=0;
            else if (!strcmp(mode,"full")) hc_precision=1;
            else { fputs("--hc-precision expects default or full\n",stderr); return 1; }
        }
        else if (!strcmp(a, "--auto-use-tuning")) use_tuning=1;
        else if (!strcmp(a, "--forecast") || !strcmp(a, "--forecast-json")) {
            forecast.enabled=auto_flag=1;
            if (!strcmp(a,"--forecast-json")) forecast.json=1;
        }
        else if (!strcmp(a,"--forecast-catalog")) forecast.catalog_path=NEXT;
        else if (!strcmp(a,"--forecast-bandwidth")) {
            if (forecast_bandwidth(NEXT,&forecast.bandwidth)) {
                fputs("--forecast-bandwidth needs a finite positive decimal GB/s\n",stderr); return 1;
            }
        }
        else if (!strcmp(a,"--forecast-prompt-tokens") || !strcmp(a,"--forecast-cached-tokens")) {
            int *dst=!strcmp(a,"--forecast-prompt-tokens")?&forecast.prompt_tokens:&forecast.cached_tokens;
            if (forecast_count(NEXT,dst)) { fprintf(stderr,"%s needs a nonnegative integer\n",a); return 1; }
        }
        else if (!strcmp(a, "--calibrate")) calibrate=1;
        else if (!strcmp(a, "--auto-reset")) reset_history=1;
        else if (!strcmp(a, "--auto-profile")) {
            const char *name=NEXT;
            if(auto_profile_parse(name,&profile)){fputs("--auto-profile expects balanced, speed, battery or quality\n",stderr);return 1;}
            profile_cli=1;auto_flag=1;
        }
        else if (!strcmp(a, "--auto-explain")) auto_explain = auto_flag = 1;
        else if (!strcmp(a, "--auto-unpin")) {
            int k=find_opt(NEXT); Settings d; defaults(&d);
            if (k<0) { fprintf(stderr,"unknown key for --auto-unpin\n"); return 1; }
            unpin[k]=1; g_set[k]=AUTO_SRC_BUILTIN; const Opt *o=&OPTS[k];
            size_t z=o->type==T_STR ? o->size : o->type==T_DBL ? sizeof(double) :
                     o->off==offsetof(Settings,seed) ? sizeof(long long) : sizeof(int);
            memcpy((char *)&s+o->off,(char *)&d+o->off,z); auto_flag=1;
        }
        else if (!strcmp(a, "--dry-run")) auto_dry = auto_flag = 1;   /* without --auto it means --auto, so it can never run a model by surprise */
        else if (!strcmp(a, "--auto-write")) { auto_write = 1; if (i + 1 < argc && argv[i + 1][0] != '-') auto_write_path = argv[++i]; }
        else if (!strcmp(a, "--pull")) pull_spec = NEXT;
        else if (!strcmp(a, "--pull-dir")) pull_dir = NEXT;
        else if (!strcmp(a, "--pull-only")) pull_only = 1;
        else if (!strcmp(a, "--pull-dry")) pull_dry = 1;
        else if (!strcmp(a, "--bench-ram")) bench_ram = 1;
        else if (!strcmp(a, "--bench")) bench_mode = 1;
        else if (!strcmp(a, "--pp")) bench_pp = atoi(NEXT);
        else if (!strcmp(a, "--tg")) bench_tg = atoi(NEXT);
        else if (!strcmp(a, "--reps")) bench_reps = atoi(NEXT);
        else if (!strcmp(a, "--warmup")) bench_warmup = atoi(NEXT);
        else if (!strcmp(a, "--bench-json")) { bench_mode = 1; bench_json = 1; }
        else if (!strcmp(a, "--bench-out")) { bench_mode = 1; bench_out = NEXT; }
        else if (!strcmp(a, "--grammar")) cli_grammar = NEXT;
        else if (!strcmp(a, "--grammar-file")) cli_grammar_file = NEXT;
        else if (!strcmp(a, "--json-schema")) cli_json_schema = NEXT;
        else if (!strcmp(a, "--grammar-check")) return gbnf_selftest();
        else if (!strcmp(a, "--vram-leak-check")) vram_leak_check = 1;
        else if (!strcmp(a, "--cycles")) vram_leak_cycles = atoi(NEXT);
        else if (!strcmp(a, "--vram-limit")) { (void)NEXT; }
        else if (!strcmp(a, "--show-config")) show_cfg = 1;
        else if (!strcmp(a, "--logits-test")) { logits_test = NEXT; logits_out = NEXT; }
        else if (!strcmp(a, "--prompt-ids")) prompt_ids = NEXT;   /* test: prompt as token ids, answer as ids */
        else if (!strcmp(a, "--prompt-dump")) prompt_dump = NEXT;   /* test: write the first prompt's ids and exit */
        else if (!strcmp(a, "--imatrix-out")) imat_out = NEXT;      /* calibration for q3/q2 experts: see tools/requant.py */
        else if (!strcmp(a, "--dense-imatrix-out")) dense_imat_out = NEXT;
        else if (!strcmp(a, "--imatrix-file")) imat_file = NEXT;
        else if (!strcmp(a, "--imatrix-chunks")) imat_chunks_arg = NEXT;
        else if (!strcmp(a, "--imatrix-window")) imat_window_arg = NEXT;
        else if (!strcmp(a, "--hidden-dump")) hidden_dump = NEXT;   /* tools/make_cvec.py: layer outputs per prompt */
        else if (!strcmp(a, "--mtp-test")) mtp_out = NEXT;
        else if (!strcmp(a, "--dflash-test")) dflash_out = NEXT;   /* test: the draft logits for one block */
        else if (!strcmp(a, "--fast-scores-always")) fast_always = 1;   /* test: two-step scoring even for tiny vocabularies */
        else if (!strcmp(a, "--list-columns")) list_columns = 1;   /* test: which column copies the file has */
        else if (!strcmp(a, "--skip-all")) skip_all = 1;           /* test: no 20% minimum for input skipping */
        else if (!strcmp(a, "--tokenize-file")) tokenize_file = NEXT;
        else if (!strcmp(a, "--tools-dump")) tools_dump = NEXT;   /* test: the prompt words of a chat with tools */
        else if (!strcmp(a, "--vision-test")) { vis_test[0] = NEXT; vis_test[1] = NEXT; vis_test[2] = NEXT; vis_test[3] = NEXT; }
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
        else if (!strcmp(a, "-fmoe")) SETS("fmoe", "on");
        else if (!strcmp(a, "-no-fmoe")) SETS("fmoe", "off");
        else if (!strncmp(a, "--no-", 5) && (idx = find_opt(a + 5)) >= 0 && OPTS[idx].type == T_BOOL) SET_AT(idx, "off");
        else if (!strncmp(a, "--", 2) && (idx = find_opt(a + 2)) >= 0) {
            /* on/off settings may be given without a value: --preload */
            if (OPTS[idx].type == T_BOOL && (i + 1 >= argc || argv[i + 1][0] == '-')) SET_AT(idx, "on");
            else SET_AT(idx, NEXT);
        }
        else { fprintf(stderr, "unknown option: %s (try --help)\n", a); return 1; }
    }
#undef SETS
#undef SET_AT
#undef NEXT
    if (optimize && (explicit_auto || auto_write || model_cfg_file.setup || show_cfg ||
        pull_spec || pull_only || pull_dry || pull_dir || list_gpus || list_models || gpu_check ||
        bench_ram || calibrate || reset_history || tune || use_tuning || forecast.enabled ||
        forecast.catalog_path || s.auto_df_pilot || s.auto_draft || loopres || raw || serve ||
        prompt_file || prompt_ids || n_images || decide_file || logits_test || tokenize_file ||
        imat_out || dense_imat_out || imat_file || tools_dump || prompt_dump || hidden_dump ||
        vis_test[0] || mtp_out || dflash_out || list_columns || fast_always || skip_all ||
        quest_pages_arg || quest_recent_arg || g_observe_json)) {
        fputs("--auto-optimize is local advice only. Use a text model, optional -p TEXT, --dry-run or CLI settings. No writes, pulls or other modes.\n",stderr);
        return 1;
    }
    if (explicit_auto && (model_cfg_file.setup || (auto_write && !auto_dry) || calibrate || reset_history)) {
        fputs("--auto is temporary. Use --setup, --auto-write, --calibrate or --auto-reset separately.\n",stderr);
        return 1;
    }
    if (cfg_arg) {
        if (!*cfg_arg || strlen(cfg_arg)>=sizeof cfg_path) { fputs("Invalid --config path\n",stderr); return 1; }
        strcpy(cfg_path,cfg_arg);
    } else if (!loopres) {
        char dir[1024]; exe_dir(dir, sizeof dir);
        char exe_new[1100], exe_old[1100];
        snprintf(exe_new,sizeof exe_new,"%svkllm.ini",dir);
        snprintf(exe_old,sizeof exe_old,"%sqwen4pc.ini",dir);
        const char *cands[]={"vkllm.ini",exe_new,"qwen4pc.ini",exe_old};
        for (size_t i=0;i<sizeof cands/sizeof *cands;++i)
            if (file_exists(cands[i])) { strcpy(cfg_path,cands[i]); break; }
    }
    if (*cfg_path) {
        int rc=load_config(&s,cfg_path,explicit_auto,unpin);
        if (rc==-1) fprintf(stderr,"cannot read config file %s\n",cfg_path);
        if (rc) return 1;
    }
    if (optimize && !*s.model) {
        fputs("--auto-optimize needs a local model. Set model in the INI or pass -m FILE.\n",stderr);
        return 1;
    }
    int library_key=find_opt("models_dir");
    if (g_set[library_key]!=AUTO_SRC_CLI && (*s.model || model_cfg_file.setup || list_models || show_cfg ||
                                             *s.draft_model || *s.solospec)) {
        int err=opt_is_set(library_key) ?
            relative_to(s.models_dir,sizeof s.models_dir,cfg_path) :
            library_default(s.models_dir,sizeof s.models_dir);
        if (err) {
            fputs("Invalid models_dir, VKLLM_MODELS_DIR or vkllm-models.ini\n",stderr);
            return 1;
        }
    }
    if (list_models) {
        if (pull_spec || model_cfg_file.setup || auto_write || serve || prompt || list_gpus ||
            gpu_check || calibrate || reset_history || loopres || tune) {
            fputs("Use --list-models with optional --config FILE or --models-dir DIR\n",stderr);
            return 1;
        }
        console_init();
        return setup_select(NULL,0,s.models_dir)!=0;
    }
    if (loopres) {
        if (!raw || !prompt || !*prompt || prompt_file || cfg_arg || model_cfg_file.setup ||
            auto_flag || auto_write || pull_only || pull_dry || pull_spec || pull_dir || serve || show_cfg ||
            list_gpus || gpu_check || bench_ram || calibrate || reset_history || skip_all ||
            logits_test || tokenize_file || mtp_out || prompt_ids || tools_dump || prompt_dump ||
            dflash_out || hidden_dump || vis_test[0] || n_images || fast_always || list_columns ||
            imat_out || dense_imat_out || imat_file || forecast.enabled || forecast.catalog_path ||
            tune || use_tuning || imat_chunks_arg || imat_window_arg || quest_pages_arg ||
            quest_recent_arg || decide_file || decide_debug || g_observe_json || runtime_weight_pilot_configured()) {
            fputs("--loopres accepts a local LR01 model, --raw -p TEXT, CPU execution and basic generation options only\n",stderr);
            return 1;
        }
        if (manual_raw_settings(&s)) return 1;
        cfg_path[0]=0;
    }
    if (model_cfg_file.setup) {
        if (cfg_arg || auto_write || show_cfg || pull_spec || pull_only || pull_dry || pull_dir ||
            prompt || prompt_file || prompt_ids || serve || n_images || list_gpus || gpu_check || bench_ram ||
            calibrate || reset_history || tune || use_tuning || forecast.enabled || forecast.catalog_path ||
            decide_file || logits_test || tokenize_file || imat_out || dense_imat_out || imat_file || tools_dump ||
            prompt_dump || hidden_dump || vis_test[0] || mtp_out || dflash_out || list_columns || fast_always ||
            skip_all || s.auto_df_pilot || s.auto_draft || quest_pages_arg || quest_recent_arg || g_observe_json) {
            fputs("--setup generates a local model profile. Use it alone with optional -m, --auto-profile, settings and --dry-run.\n",stderr);
            return 1;
        }
        reset_model_defaults(&s,1);
        if (g_set[find_opt("model")]!=AUTO_SRC_CLI) {
            console_init();
            if (!setup_terminal()) { fputs("setup needs a terminal or -m FILE\n",stderr); return 1; }
            int pick=setup_select(s.model,sizeof s.model,s.models_dir);
            if (pick) return pick<0 ? 1 : 0;
            g_set[find_opt("model")]=AUTO_SRC_CLI;
        }
        if (!s.model[0]) { fputs("setup: no model selected\n",stderr); return 1; }
        cfg_path[0]=0;
        auto_flag=1; auto_write=!auto_dry;
    }
    char original_locator[sizeof s.model]; strcpy(original_locator,s.model);
    if (*s.models_dir && gpu_check && !pull_spec &&
        resolve_setting(s.models_dir,cfg_path,s.model,sizeof s.model)) return 1;
    int text_family=0;
    Settings original_settings;
    PackageDecision local_route={0};
    int local_model=!pull_spec && !list_gpus && !gpu_check && !bench_ram && !reset_history && !calibrate && *s.model;
    if (local_model) {
        PackageIntent intent=model_cfg_file.setup ? PKG_INTENT_SETUP :
                             auto_flag || auto_write ? PKG_INTENT_AUTO : PKG_INTENT_EXECUTE;
        int profile_ok=0;
        if (local_family(&s,cfg_path,intent,loopres,&text_family,&profile_ok,&local_route)<0) return 1;
        if (profile_ok && !explicit_auto && select_profile(&model_cfg_file,&s,cfg_arg!=NULL)) {
            fputs("cannot resolve the local model profile\n",stderr); return 1;
        }
        /* Revalidate any previously generated GPU route with this process's
           bounded helper before a live open. Never treat a file as GPU evidence. */
        if (model_cfg_file.loaded && !text_family && !auto_flag && !auto_write &&
            (s.gpu_layers || s.gpu_prefill_only || s.draft_gpu_layers) && !show_cfg) {
            for (int k=0;k<N_OPTS;++k)
                if (g_set[k]==AUTO_SRC_SAVED && strncmp(OPTS[k].name,"gpu_",4) &&
                    strcmp(OPTS[k].name,"draft_gpu_layers"))
                    g_set[k]=AUTO_SRC_PROFILE;
            auto_flag=1;
        }
    }
    if (optimize) {
        /* Compare the effective manual settings, including any matching
           per-model profile, against exactly the fresh Auto policy. */
        original_settings=s;
        reset_model_defaults(&s,1);
    }
    if (*s.models_dir && !list_gpus && !bench_ram && !reset_history && !calibrate &&
        (resolve_setting(s.models_dir,cfg_path,s.draft_model,sizeof s.draft_model) ||
         resolve_setting(s.models_dir,cfg_path,s.solospec,sizeof s.solospec))) return 1;
    {
        int ss_idx = find_opt("solospec");
        if (s.solospec[0] && ss_idx >= 0 && g_set[ss_idx] != AUTO_SRC_CLI &&
            convert_dir_exists(s.solospec) &&
            (text_family != TP_LIGHTNING || !path_is_pinned_lightning(s.model))) {
            if (!s.quiet && s.model[0] && !list_gpus && !bench_ram && !reset_history && !calibrate && !show_cfg)
                fputs("note: ignoring INI solospec adapter (requires pinned Nemotron 3.5 Lightning base model)\n", stderr);
            s.solospec[0] = 0;
            g_set[ss_idx] = AUTO_SRC_BUILTIN;
        }
        int dm_idx = find_opt("draft_model");
        if (s.draft_model[0] && dm_idx >= 0 && g_set[dm_idx] != AUTO_SRC_CLI &&
            s.model[0] && file_exists(s.draft_model) && file_exists(s.model)) {
            int ok = 1;
            if (srv_path_equal(s.model, s.draft_model) || text_family != 0) {
                ok = 0;
            } else if (!srv_ends_with_ci(s.model, ".gguf")) {
                FILE *ft = fopen_utf8(s.model, "rb");
                VkllmHeader th;
                size_t nt = ft ? fread(&th, 1, sizeof th, ft) : 0;
                if (ft) fclose(ft);
                if (nt == sizeof th && (memcmp(th.magic, VKLLM_MAGIC, 8) == 0 || memcmp(th.magic, Q4PC_MAGIC, 8) == 0)) {
                    if (srv_is_dflash_file(s.draft_model)) {
                        FILE *fd = fopen_utf8(s.draft_model, "rb");
                        VkllmHeader dh;
                        size_t nd = fd ? fread(&dh, 1, sizeof dh, fd) : 0;
                        if (fd) fclose(fd);
                        if (nd < sizeof dh || memcmp(dh.magic, "DFLASH1\0", 8) != 0 ||
                            dh.cfg[0] != th.cfg[C_HIDDEN] || dh.cfg[23] != th.cfg[C_VOCAB]) {
                            ok = 0;
                        } else {
                            for (int ci = 0; ci < dh.cfg[8] && ci < 8; ++ci)
                                if (dh.cfg[9 + ci] < 0 || dh.cfg[9 + ci] >= th.cfg[C_LAYERS]) { ok = 0; break; }
                        }
                    } else if (!srv_ends_with_ci(s.draft_model, ".gguf")) {
                        FILE *fd = fopen_utf8(s.draft_model, "rb");
                        VkllmHeader dh;
                        size_t nd = fd ? fread(&dh, 1, sizeof dh, fd) : 0;
                        if (fd) fclose(fd);
                        if (nd < sizeof dh || (memcmp(dh.magic, VKLLM_MAGIC, 8) != 0 && memcmp(dh.magic, Q4PC_MAGIC, 8) != 0) ||
                            dh.version < 1 || dh.version > VKLLM_VERSION ||
                            th.cfg[C_FAMILY] == FAMILY_INKLING2 || th.cfg[C_FAMILY] == FAMILY_NEMOCHONK || th.cfg[C_JEV_SLOTS] > 0 ||
                            dh.cfg[C_FAMILY] == FAMILY_INKLING2 || dh.cfg[C_FAMILY] == FAMILY_NEMOCHONK || dh.cfg[C_JEV_SLOTS] > 0) {
                            ok = 0;
                        } else {
                            int tnl = th.cfg[C_LAYERS], dnl = dh.cfg[C_LAYERS];
                            if (tnl < 1 || tnl > 256 || dnl < 1 || dnl > 256) ok = 0;
                            for (int li = 0; ok && li < tnl; ++li) if (th.layer_types[li] == 0) ok = 0;
                            for (int li = 0; ok && li < dnl; ++li) if (dh.layer_types[li] == 0) ok = 0;
                            int dv = dh.cfg[C_VOCAB], tv = th.cfg[C_VOCAB], diff = dv > tv ? dv - tv : tv - dv;
                            if (ok && (dh.cfg[C_FAMILY] != th.cfg[C_FAMILY] || dv <= 0 || diff > 1024)) ok = 0;
                        }
                    }
                }
            }
            if (!ok) {
                if (!s.quiet && !list_gpus && !bench_ram && !reset_history && !calibrate && !show_cfg)
                    fputs("note: ignoring INI draft_model (built for a different target model)\n", stderr);
                s.draft_model[0] = 0;
                g_set[dm_idx] = AUTO_SRC_BUILTIN;
            }
        }
    }
    if (hc_precision>=0 && (!prompt || raw || text_family || n_images || serve || loopres ||
        auto_flag || tune || use_tuning || auto_write || calibrate || reset_history || pull_spec ||
        show_cfg || gpu_check || list_gpus || bench_ram || prompt_dump || prompt_ids || imat_out ||
        decide_file || tokenize_file || hidden_dump || list_columns || tools_dump || logits_test ||
        mtp_out || dflash_out || vis_test[0] || s.tools[0] || s.latency_history || s.sustained_policy ||
        s.memory_pressure || s.mtp || s.draft_model[0] || s.fast_scores || s.gpu_layers ||
        s.gpu_head>0 || s.gpu_prefill_only || s.kv_ssd[0] || s.copy_index || s.skip_inputs ||
        s.temperature!=0 || strcmp(s.effort,"off"))) {
        fputs("--hc-precision requires a fresh CPU text prompt (-p, --gpu 0 --mtp off --fast-scores off "
              "--effort off --temp 0) without Auto, history, tools, serving or other diagnostics\n",stderr);
        return 1;
    }
    const int auto_df_requested = s.auto_df_pilot || s.auto_draft;
    if (auto_df_requested && (!s.model[0] ||
        (s.auto_df_pilot && (s.auto_draft || !s.draft_model[0] || !opt_is_set(find_opt("draft_model")))) ||
        (!auto_dry && (!prompt || !*prompt)) || prompt_file || serve || n_images || raw || decide_file ||
        tune || use_tuning || auto_write || show_cfg || calibrate || reset_history || forecast.enabled ||
        pull_spec || pull_only || pull_dry || pull_dir || list_gpus || gpu_check || bench_ram || vis_test[0] ||
        logits_test || mtp_out || dflash_out || prompt_ids || tokenize_file || tools_dump || prompt_dump ||
        imat_out || dense_imat_out || hidden_dump || fast_always || skip_all || list_columns || quest_pages_arg ||
        getenv("VKLLM_DFLASH_PILOT"))) {
        fputs("Use one draft selector with a local model and -p TEXT or --dry-run. The DFlash pilot requires an explicit draft. "
              "Keep separate from VKLLM_DFLASH_PILOT, tuning, writes, diagnostics and serving.\n",stderr);
        return 1;
    }
    if (tune || use_tuning) {
        if ((tune && use_tuning) || (use_tuning && !explicit_auto) ||
            !prompt || !*prompt || prompt_file || !s.model[0] || g_set[find_opt("model")]!=AUTO_SRC_CLI ||
            forecast.enabled || forecast.catalog_path || auto_dry || show_cfg || auto_write ||
            calibrate || reset_history || list_gpus || gpu_check || bench_ram || serve || raw ||
            pull_spec || pull_only || pull_dir || pull_dry || n_images || vis_test[0] || decide_file ||
            logits_test || mtp_out || dflash_out || prompt_ids || tokenize_file || tools_dump ||
            prompt_dump || imat_out || imat_file || dense_imat_out || imat_chunks_arg || imat_window_arg ||
            hidden_dump || fast_always || skip_all || list_columns || quest_pages_arg || quest_recent_arg ||
            g_observe_json) {
            fputs("use --auto-tune or --auto --auto-use-tuning with local -m FILE -p TEXT only. "
                  "No tools, sidecars, serving, previews, other pilots, diagnostics or writes.\n",stderr);
            return 1;
        }
        auto_flag=1;
    }
    if (dense_imatrix_number(quest_pages_arg,0,MODEL_QUEST_MAX_PAGES,&s.quest_pages) ||
        dense_imatrix_number(quest_recent_arg,1,MODEL_QUEST_MAX_RECENT,&s.quest_recent) ||
        (quest_recent_arg && !s.quest_pages)) {
        fputs("Quest-Verify needs 0..128 selected pages (0 off) and 1..16 recent pages with the pilot enabled\n",stderr);
        return 1;
    }
    if (s.quest_pages) {
        if (!raw || (!prompt && !prompt_file && !prompt_ids) || serve || n_images || vis_test[0] ||
            imat_out || dense_imat_out || forecast.enabled || auto_flag || auto_write || auto_dry ||
            pull_spec || pull_only || pull_dry || calibrate || reset_history || list_gpus ||
            gpu_check || bench_ram || show_cfg || decide_file || logits_test || tokenize_file ||
            mtp_out || dflash_out || hidden_dump || list_columns || tools_dump || prompt_dump || g_observe_json) {
            fputs("Quest-Verify needs a separate fresh --raw CLI text or prompt-ID turn; no server, image, Auto, or diagnostic modes\n",stderr);
            return 1;
        }
        if (s.temperature!=0 || s.presence_penalty!=0 || s.fast_scores || fast_always || s.loop_guard ||
            s.gpu_layers || s.gpu_prefill_only || s.draft_gpu_layers || strcmp(s.kv_type,"f16") ||
            s.kv_sparse_pages || s.kv_ssd[0] || s.skip_inputs!=0 || skip_all || s.mtp || s.draft_model[0] ||
            s.solospec[0] || s.spec_cost || s.copy_index || s.draft_words_adapt || s.grammar_head ||
            s.control_vector[0] || s.memory_pressure || s.sustained_policy) {
            fputs("Quest-Verify requires --gpu 0 --gpu-prefill-only off --draft-gpu-layers 0 --kv-type f16 --mtp off --temp 0 --presence-penalty 0 --fast-scores off --loop-guard off; disable competing drafts, paged KV, and runtime pilots\n",stderr);
            return 1;
        }
    }
    if (dense_imat_out) {
        if (imat_out || !*dense_imat_out || !imat_file || !*imat_file || !s.model[0] ||
            forecast.enabled || auto_flag || auto_write || pull_spec || pull_only || pull_dry ||
            calibrate || reset_history || show_cfg || list_gpus || gpu_check || bench_ram ||
            serve || decide_file || logits_test || tokenize_file || mtp_out || prompt_ids ||
            tools_dump || prompt_dump || dflash_out || hidden_dump || vis_test[0] ||
            n_images || fast_always || list_columns || skip_all || prompt || prompt_file) {
            fputs("--dense-imatrix-out needs a local model and --imatrix-file TEXT; use it as a separate command\n",stderr);
            return 1;
        }
        if (dense_imatrix_number(imat_window_arg,16,2048,&imat_window) ||
            dense_imatrix_number(imat_chunks_arg,1,512,&imat_chunks)) {
            fputs("dense imatrix needs 16..2048 tokens/window and 1..512 windows\n",stderr);
            return 1;
        }
        imat_out=dense_imat_out;   /* keep calibration out of ordinary latency/power observations */
    } else {
        if (imat_chunks_arg) imat_chunks=atoi(imat_chunks_arg);
        if (imat_window_arg) imat_window=atoi(imat_window_arg);
    }
    int fc_args=forecast.catalog_path || forecast.bandwidth.source==FC_BW_ASSUMED ||
        forecast.prompt_tokens>=0 || forecast.cached_tokens>=0;
    if (fc_args && !forecast.enabled) { fputs("forecast inputs require --forecast or --forecast-json\n",stderr); return 1; }
    if (forecast.enabled) {
        if (list_gpus || gpu_check || bench_ram || calibrate || reset_history || serve || decide_file || g_observe_json ||
            pull_only || auto_write || logits_test || tokenize_file || mtp_out || prompt_ids ||
            tools_dump || prompt_dump || dflash_out || hidden_dump || vis_test[0] || imat_out ||
            n_images || fast_always || list_columns || skip_all || prompt || prompt_file) {
            fputs("forecast is an offline preview; cannot combine with writes, execution or diagnostics (use explicit token counts)\n",stderr);
            return 1;
        }
        if (forecast.catalog_path && !pull_spec) { fputs("--forecast-catalog requires --pull\n",stderr); return 1; }
        if (forecast.cached_tokens>=0 && forecast.cached_tokens>forecast.prompt_tokens) {
            fputs("--forecast-cached-tokens requires a prompt count at least as large\n",stderr); return 1;
        }
    }
    if ((calibrate || reset_history) && (auto_dry || show_cfg || auto_write || pull_spec || pull_dry ||
        pull_only || list_gpus || gpu_check || bench_ram || serve || (calibrate && reset_history))) {
        fputs("--calibrate and --auto-reset are separate commands; cannot combine with previews, pulls, writes, serving or diagnostics\n",stderr);
        return 1;
    }
    if(reset_history) {
        if(auto_cal_reset()){fputs("cannot reset local Auto history (busy, inaccessible or incomplete); retry\n",stderr);return 1;}
        fputs("local Auto history cleared; models, INI and chats unchanged\n",stderr);return 0;
    }
    if (show_cfg && !auto_flag && !auto_write && !text_family) { show_config(&s, cfg_path); return 0; }
    if (pull_dry && !pull_spec) { fprintf(stderr, "--pull-dry requires --pull\n"); return 1; }
    if (show_cfg && !text_family) { auto_dry=1; auto_flag=1; }
    if (auto_flag || auto_write || calibrate) {
        /* Re-evaluate every generated field except a saved model locator. Stale
           generated VRAM or draft values must never authorize GPU discovery. */
        Settings d; defaults(&d);
        for (int i=0;i<N_OPTS;++i) if (g_set[i]==AUTO_SRC_SAVED && OPTS[i].off!=offsetof(Settings,model)) {
            char v[4096]; if (format_opt(&d,i,v,sizeof v) || parse_opt(&s,i,v)) return 1;
            g_set[i]=AUTO_SRC_BUILTIN;
        }
    }
    if (!dense_imat_out && sidecar_conflict(&s,local_route)) return 1;
    if (s.auto_draft) {
        if (s.draft_model[0] && s.dflash_block!=0 && (s.dflash_block<2 || s.dflash_block>SPEC_MAX+1)) {
            fputs("--auto-draft needs a supported DFlash block size or 0 for the default\n",stderr);
            return 1;
        }
        if (!opt_is_set(find_opt("copy_ahead"))) s.copy_ahead=0;
        if (!opt_is_set(find_opt("fast_scores"))) s.fast_scores=0;
        if (!opt_is_set(find_opt("vision"))) s.vision=0;
        if (s.gpu_layers || s.gpu_prefill_only || s.draft_gpu_layers || s.temperature!=0 || strcmp(s.effort,"off") ||
            s.fast_scores || s.skip_inputs || s.copy_ahead || s.copy_index || s.spec_cost || s.draft_words_adapt ||
            s.tools[0] || s.solospec[0] || s.control_vector[0] || s.kv_sparse_pages || s.kv_ssd[0] ||
            s.memory_pressure || s.sustained_policy || runtime_weight_pilot_configured() ||
            (s.draft_model[0] && s.mtp && opt_is_set(find_opt("mtp")))) {
            fputs("--auto-draft needs --gpu 0 --temp 0 --effort off, full scores, no tools, paged KV, other pilots or competing explicit producers. Use --mtp off with a DFlash file.\n",stderr);
            return 1;
        }
    }
    if ((tune || use_tuning) && !trial_supported(&s)) {
        fputs("tune: use a local text model without tools, external drafts, profiling, memory pilots, sparse KV or adapters\n",stderr);
        return 1;
    }
    if (auto_dry) auto_write = 0; /* dry always wins, regardless of flag order */
    const int metal_compute=s.metal_compute || s.metal_q8 || s.metal_head;
    if (s.metal_compute+s.metal_q8+s.metal_head>1) {
        fputs("Choose one of --metal, --metal-q8 or --metal-head.\n",stderr);
        return 1;
    }
#ifdef VKLLM_METAL
    if (metal_compute && !list_gpus) {
        if (text_family || auto_flag || auto_write || auto_dry || calibrate || optimize || tune ||
            use_tuning || pull_spec || list_gpus || gpu_check || bench_ram || forecast.enabled ||
            s.gpu_layers!=-1 || s.gpu_device!=-1 || s.gpu_prefill_only || s.gpu_head!=-1 || s.gpu_experts!=-1 ||
            s.draft_gpu_layers>0 || s.sustained_policy || s.auto_draft || s.auto_df_pilot || s.quest_pages || loopres || hidden_dump || imat_out || dense_imat_out || tokenize_file ||
            list_columns || tools_dump || prompt_dump || s.shared_prefix_pages) {
            fputs("Metal operations require manual text mode without GPU pins, Auto, diagnostics or shared prefix pages.\n",stderr);
            return 1;
        }
        s.gpu_layers=0;
        s.gpu_head=0;
        s.draft_gpu_layers=0;
    }
#endif
    if (text_family) {
        if (pull_only || pull_dry || pull_dir || n_images || decide_file || imat_out || imat_file ||
            dense_imat_out || hidden_dump || logits_test || prompt_dump || tools_dump || tokenize_file ||
            mtp_out || dflash_out || vis_test[0] || fast_always || list_columns || skip_all || tune || use_tuning ||
            forecast.enabled || g_observe_json || auto_df_requested || quest_pages_arg || quest_recent_arg) {
            fputs("This model supports text generation, chat, serving and host planning. Selected operation is unsupported.\n",stderr);
            return 1;
        }
        NativeRun run={.prompt=prompt,.file=prompt_file,.ids=prompt_ids,.host=serve_host,.allowed_modes=local_route.allowed_modes,
            .config=cfg_path,.write_path=auto_write_path,.model_locator=original_locator,
            .raw=raw,.serve=serve,.port=serve_port,.auto_flag=auto_flag,.explain=auto_explain,
            .show=show_cfg,.dry=auto_dry,.write=auto_write,.profile=profile,.cfg=&model_cfg_file,
            .temporary=explicit_auto,.compare=optimize?&original_settings:NULL};
        return native_run(&s,text_family,&run);
    }
    if ((auto_dry || pull_dry) && list_gpus) {
        fputs("--list-gpus is a separate live discovery command; cannot combine with a dry run\n", stderr);
        return 1;
    }
#ifdef VKLLM_METAL
    if (list_gpus) { model_list_apple_device(); return 0; }
#endif
    const int preview_only = auto_dry || pull_dry;
    const int managed = list_gpus || pull_spec || auto_flag || auto_write || calibrate;
    if (!list_gpus && managed && gpu_check) { fprintf(stderr, "--gpu-check is a separate manual diagnostic; do not combine with Auto or pull\n"); return 1; }
    AutoGpuPins pins = {
        {s.gpu_layers, opt_is_set(find_opt("gpu_layers"))}, {s.gpu_device, opt_is_set(find_opt("gpu_device"))},
        {s.gpu_prefill_only, opt_is_set(find_opt("gpu_prefill_only"))}, {s.draft_gpu_layers, opt_is_set(find_opt("draft_gpu_layers"))}
    };
    if (forecast.enabled) return run_forecast(&s,cfg_path,&pins,&forecast,profile,pull_spec,pull_dir,raw);
    ModelMeta *gguf_plan=NULL;
    int lfm2=0;
    /* Explicit --pull still selects its own target and uses the legacy
       native-only catalog; never import a GGUF from that path. */
    if (!pull_spec && gguf_local_target(&s,cfg_path)) {
        if (calibrate || (auto_write && !model_cfg_file.setup) || decide_file || list_gpus || bench_ram ||
            imat_out || dense_imat_out || hidden_dump || dflash_out || mtp_out || vis_test[0] || n_images ||
            fast_always || skip_all || tools_dump || list_columns || tune || use_tuning) {
            fputs("direct GGUF: unsupported training, tuning, media or diagnostic mode\n",stderr);
            return 1;
        }
        char detail[256]="";
        if (model_meta_open_local(s.model,&gguf_plan,detail,sizeof detail)!=MODEL_META_OK ||
            !model_meta_gguf_info(gguf_plan)) {
            fprintf(stderr,"direct GGUF: %s\n",detail[0]?detail:"model changed during admission");
            model_meta_free(gguf_plan);return 1;
        }
        lfm2=model_meta_gguf_info(gguf_plan)->lfm2;
        const char *kd=env_get("K_DECODE"), *ga=env_get("GQA_DECODE"), *ch=env_get("GPU_CHAIN");
        const char *fuse=env_get("GPU_FUSE");
        if (lfm2 && fuse && *fuse) {
            if (strlen(fuse)>2 || strspn(fuse,"0123456789")!=strlen(fuse) || atoi(fuse)>31) {
                fputs("Liquid: VKLLM_GPU_FUSE requires a decimal mask from 0 to 31\n",stderr);
                model_meta_free(gguf_plan); return 1;
            }
            int mask=atoi(fuse);
            if (((mask&3) && (!kd || (strcmp(kd,"1") && strcmp(kd,"portable")))) ||
                ((mask&8) && (!ga || strcmp(ga,"1")))) {
                fputs("Liquid: gate and Q6 paths require VKLLM_K_DECODE=1 or portable, grouped attention requires VKLLM_GQA_DECODE=1\n",stderr);
                model_meta_free(gguf_plan); return 1;
            }
        }
        if (lfm2 && ((kd && *kd && strcmp(kd,"0") && strcmp(kd,"1") && strcmp(kd,"portable") && strcmp(kd,"q8")) ||
            (ga && *ga && strcmp(ga,"0") && strcmp(ga,"1")) ||
            (ch && *ch && strcmp(ch,"0") && strcmp(ch,"2") && strcmp(ch,"4") && strcmp(ch,"8") && strcmp(ch,"16")))) {
            fputs("LFM2: use K_DECODE=0/1/portable/q8, GQA_DECODE=0/1 and GPU_CHAIN=0/2/4/8/16 (VKLLM_ prefix)\n",stderr);
            model_meta_free(gguf_plan); return 1;
        }
        if (lfm2 && ((kd && *kd && strcmp(kd,"0")) || (ga && *ga && strcmp(ga,"0")) || (fuse && atoi(fuse))) &&
            (serve || (kd && !strcmp(kd,"q8") && !raw && !gpu_check && !logits_test && !prompt_ids))) {
            fputs("Liquid experimental kernels require CLI mode. Q8 activations require raw generation or score diagnostics.\n",stderr);
            model_meta_free(gguf_plan); return 1;
        }
        const VkllmHeader *gg_hdr = model_meta_header(gguf_plan);
        int gg_raw_only = gg_hdr && (gg_hdr->cfg[C_CHAT] & CHAT_STYLE_MASK) == 2;
        if (gg_raw_only && !raw && (serve ||
            (!model_cfg_file.setup && !optimize && !auto_dry && !gpu_check && !tokenize_file && !prompt_ids && !logits_test))) {
            fputs("direct GGUF: base model has no chat template; use --raw -p TEXT (or use a chat-tuned model)\n", stderr);
            model_meta_free(gguf_plan); return 1;
        }
        {
            static const char *const ini_gguf_skip[] = {
                "draft_model", "control_vector", "kv_ssd", "kv_sparse_pages",
                "skip_inputs", "tools", "gpu_experts", "gpu_expert_cache"
            };
            int ignored_ini = 0;
            for (size_t k = 0; k < sizeof ini_gguf_skip / sizeof *ini_gguf_skip; ++k) {
                int oi = find_opt(ini_gguf_skip[k]);
                if (oi < 0 || (g_set[oi] != AUTO_SRC_INI && g_set[oi] != AUTO_SRC_SAVED)) continue;
                int had_val = 0;
                if (!strcmp(ini_gguf_skip[k], "draft_model") && s.draft_model[0]) { s.draft_model[0] = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "control_vector") && s.control_vector[0]) { s.control_vector[0] = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "kv_ssd") && s.kv_ssd[0]) { s.kv_ssd[0] = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "kv_sparse_pages") && s.kv_sparse_pages) { s.kv_sparse_pages = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "skip_inputs") && s.skip_inputs != 0) { s.skip_inputs = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "tools") && s.tools[0]) { s.tools[0] = 0; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "gpu_experts") && s.gpu_experts > 0) { s.gpu_experts = -1; had_val = 1; }
                else if (!strcmp(ini_gguf_skip[k], "gpu_expert_cache") && s.gpu_expert_cache > 0) { s.gpu_expert_cache = -1; had_val = 1; }
                if (had_val) { g_set[oi] = AUTO_SRC_BUILTIN; ignored_ini = 1; }
            }
            if (ignored_ini && !s.quiet)
                fputs("note: ignoring unsupported INI sidecar/sparse settings for direct GGUF\n", stderr);
        }
        if (gguf_setting_conflict(&s,lfm2) || (pins.draft_layers.pinned && pins.draft_layers.value)) {
            fputs("direct GGUF: use text only, no draft, adapter, sparse KV or tools\n", stderr);
            model_meta_free(gguf_plan); return 1;
        }
        s.draft_gpu_layers=0;
        s.mtp=s.vision=s.tool_cache=0;s.copy_ahead=0;
        {
            int ctx_opt = find_opt("context");
            uint32_t gg_ctx = model_meta_gguf_info(gguf_plan)->context;
            if (ctx_opt >= 0 && g_set[ctx_opt] != AUTO_SRC_CLI && (unsigned)s.context > gg_ctx) {
                if ((g_set[ctx_opt] == AUTO_SRC_INI || g_set[ctx_opt] == AUTO_SRC_SAVED) && !s.quiet)
                    fprintf(stderr, "note: clamping INI context %d to GGUF declared limit %u\n", s.context, gg_ctx);
                s.context = (int)gg_ctx;
            } else if ((unsigned)s.context > gg_ctx) {
                fprintf(stderr, "direct GGUF: requested context %d exceeds model declared limit %u\n", s.context, gg_ctx);
                model_meta_free(gguf_plan); return 1;
            }
        }
    }
    AutoGpuCollection collection;
    ModelGpuAdmission admission = {0};
    Hardware hw = {0};
    int pool_ready=0, require_target=0, require_draft=0, learned_q4_threads=0;
    if(calibrate){console_init();ctrlc_set_writing(1);fputs("calibration: Ctrl+C cancels; isolated GPU discovery is deadline-bounded\n",stderr);}
    if (managed) {
        int rc;
        if (preview_only) {
            AutoGpuDecision requested = auto_gpu_resolve(&pins, 0, NULL);
            if (requested.conflict) { fprintf(stderr, "gpu: %s\n", requested.reason); return 1; }
            rc = auto_forecast_host(&pins, &collection);
            snprintf(collection.diagnostic, sizeof collection.diagnostic, "%s",
                     collection.decision.conflict ?
                     "dry run cannot validate an explicitly required GPU route or device" :
                     "dry run uses a CPU scenario (GPU not inspected)");
        } else rc = auto_gpu_collect(&pins, list_gpus, now_sec() + 10.0, NULL, &collection);
        if (rc || collection.decision.conflict) { fprintf(stderr, "gpu: %s\n", collection.diagnostic); return 1; }
        if (list_gpus) {
            if (collection.evidence.transport != AUTO_GPU_REPLY || collection.payload != AUTO_PAYLOAD_VALID ||
                (collection.result.kind != GPU_RESULT_LISTED && collection.result.kind != GPU_RESULT_NO_DEVICE)) return 1;
            print_gpu_catalog(&collection.result); return 0; /* display only; no load or pull */
        }
        if (collection.decision.allowed) {
            int i = collection.result.selected;
            if (collection.evidence.transport != AUTO_GPU_REPLY || collection.payload != AUTO_PAYLOAD_VALID ||
                collection.result.kind != GPU_RESULT_Q4_OK || i < 0 || i >= collection.result.devices.count ||
                !session_identity_valid(i, &collection.result.devices.dev[i])) {
                fprintf(stderr, "gpu: inconsistent validated GPU decision\n"); return 1;
            }
            admission.expected = &collection.result.devices.dev[i];
            admission.explicit_device = pins.device.pinned && pins.device.value >= 0;
        }
        if(calibrate) {
            int tr=opt_is_set(find_opt("threads"))?s.threads:0;
            if(ctrlc_pressed()){fputs("calibration cancelled before measurement\n",stderr);return 130;}
            rc=auto_calibrate(&collection,profile,tr,stderr);ctrlc_set_writing(0);return rc;
        }
        if ((auto_flag || auto_write) &&
            apply_auto_profile(&s,&collection,profile,profile_cli,auto_explain || optimize,1,&learned_q4_threads)) return 1;
        if ((auto_flag || auto_write) && collection.hw.has_gpu && !pins.layers.pinned &&
            auto_selftest_wanted(&collection.hw) && !session_cpu_check()) {
            session_cpu_init(); pool_init(s.threads > 0 ? s.threads : cpu_count()); pool_ready = 1;
            auto_gpu_compare_cpu(&pins, &collection, pool_size());
            if (collection.decision.conflict) { fprintf(stderr, "gpu: %s\n", collection.decision.reason); return 1; }
        }
        hw = collection.hw;
        if (hw.has_gpu) gpu_text(hw.gpu.name, sizeof hw.gpu.name, collection.hw.gpu.name);
        hw.forbid_auto_draft = !(collection.decision.allowed & AUTO_GPU_DRAFT) || opt_is_set(find_opt("draft_model"));
        if (!(collection.decision.allowed & AUTO_GPU_DECODE)) s.gpu_layers = 0;
        if (!(collection.decision.allowed & AUTO_GPU_PREFILL_ONLY)) s.gpu_prefill_only = 0;
        if (!(collection.decision.allowed & AUTO_GPU_DRAFT)) s.draft_gpu_layers = 0;
        /* Only checked live opens consume the selected raw identity. Preserve the
           user's selector (including -1) in the saved/displayed settings. */
        if (!auto_flag && !auto_write && hw.has_gpu && hw.gpu.integrated && !hw.gpu.coop) {
            if (!pins.layers.pinned) s.gpu_layers = 0;
            if (!pins.draft_layers.pinned) s.draft_gpu_layers = 0;
        }
        require_target = !!(collection.decision.required & (AUTO_GPU_DECODE | AUTO_GPU_PREFILL_ONLY));
        require_draft = !!(collection.decision.required & AUTO_GPU_DRAFT);
        if (!s.quiet || !collection.decision.allowed) fprintf(stderr, "gpu: %s\n", collection.diagnostic);
    }
    int auto_jev = -1;
    if (pull_spec) {   /* download (or find) the model, then go on as if -m had been given */
        char dirbuf[1000];
        if (!pull_dir) { const char *e = getenv("VKLLM_MODELS"); snprintf(dirbuf, sizeof dirbuf, "%s", e && e[0] ? e : "models"); pull_dir = dirbuf; }
        /* Explicit target pulls remain supported; an automatic sidecar may not
           download before there is a checked target/draft feasibility plan. */
        PullOptions po = {pull_spec, pull_dir, pull_dry || auto_dry || show_cfg, 0};
        char pm[1000], pd[1000];
        if (pull_model(&po, &hw, pm, sizeof pm, pd, sizeof pd)) return 1;
        if (pull_only || (po.dry && !auto_flag)) return 0;
        if (po.dry && !file_exists(pm)) {
            if(errno!=ENOENT) { fprintf(stderr,"autopilot: local pull target is unreadable; no plan\n"); return 1; }
            fprintf(stderr,"Auto plan unavailable: selected pull target has no validated local metadata; no settings applied or saved.\n");
            return 0;
        }
        if (po.dry) { auto_dry=1; auto_write=0; }
        if (set_opt(&s, find_opt("model"), pm, OPT_EXPLICIT) ||
            (pd[0] && set_opt(&s, find_opt("draft_model"), pd, OPT_DERIVED))) {
            fprintf(stderr, "cannot apply model path returned by --pull\n"); return 1;
        }
    }
    int auto_layer_limit=0, auto_draft_limit=0, auto_drop_repack_experts=0;
    AutoCosts explain_costs={0};
    uint64_t auto_cache_base=0;
    AutoRuntimeInput auto_run={serve,pool_ready?pool_size():0,logits_test!=NULL,
                               fast_always,mtp_out!=NULL,0,admission.expected,0};
    char model_locator[sizeof s.model]; strcpy(model_locator,local_model?original_locator:s.model);
    if ((auto_flag || auto_write) && !s.model[0]) {   /* no model to tune for: what this PC has and what suits it */
        AutoPlan pl;
        if (resolve_auto(&s,&hw,NULL,&pins,&collection.decision,&auto_run,!!decide_file,decide_max_state,&pl)) return 1;
        if (show_cfg) {
            show_config(&s,cfg_path);
            if (auto_explain) {
                auto_print_plan(&pl,stderr,"  ");
                auto_lut_explain_wires(&hw,NULL,0u,lut_resolve_mode(settings_lut_mode(&s)),lut_resolve_prec(settings_lut_prec(&s)),stderr);
            }
            return 0;
        }
        fprintf(stderr, "vkllm autopilot\n\nThis PC:\n");
        print_managed_hw(&hw);
        fprintf(stderr, "\nSettings for %s:\n", pl.tier);
        auto_print_plan(&pl, stderr, "  ");
        if (auto_explain)
            auto_lut_explain_wires(&hw,NULL,0u,lut_resolve_mode(settings_lut_mode(&s)),lut_resolve_prec(settings_lut_prec(&s)),stderr);
        fprintf(stderr, "\n");
        auto_print_models(&hw, stderr);
        if (auto_write) {
            const char *ini = auto_write_path ? auto_write_path : cfg_path[0] ? cfg_path : "vkllm.ini";
            if (write_ini(ini, &pl, &s, cfg_path[0] && !strcmp(ini,cfg_path) ? model_locator : NULL)) { fprintf(stderr, "\ncannot write %s\n", ini); return 1; }
            fprintf(stderr, "\nwrote %s\n", ini);
        } else fprintf(stderr, "\nNo model given: add -m FILE (or --pull ...) with --auto to run with these settings, or --auto-write to save them in vkllm.ini.\n");
        return 0;
    }
    if (!s.model[0] && !bench_ram) {
        fprintf(stderr, "No model given. Put  model = C:\\path\\to\\file.vklm  in vkllm.ini, or use -m FILE.\n\n");
        usage(); return 1;
    }
    /* a relative model path in the config file is relative to the config file's folder */
    if (s.model[0] && !file_exists(s.model) && cfg_path[0]) {
        char alt[2200]; const char *sl = strrchr(cfg_path, '/'), *bs = strrchr(cfg_path, '\\');
        if (bs > sl) sl = bs;
        if (sl) {
            snprintf(alt, sizeof alt, "%.*s%s", (int)(sl - cfg_path + 1), cfg_path, s.model);
            if (file_exists(alt) && strlen(alt) < sizeof s.model) strcpy(s.model, alt);
        }
    }
    if (s.tools[0] && !file_exists(s.tools) && cfg_path[0]) {   /* relative to the config file too */
        char alt[2200]; const char *sl = strrchr(cfg_path, '/'), *bs = strrchr(cfg_path, '\\');
        if (bs > sl) sl = bs;
        if (sl) {
            snprintf(alt, sizeof alt, "%.*s%s", (int)(sl - cfg_path + 1), cfg_path, s.tools);
            if (file_exists(alt) && strlen(alt) < sizeof s.tools) strcpy(s.tools, alt);
        }
    }
    if (strcmp(s.tool_approval, "ask") && strcmp(s.tool_approval, "allow")) { fprintf(stderr, "tool_approval must be ask or allow\n"); return 1; }
    const char *e = s.effort;
    if (strcmp(e, "auto") && strcmp(e, "off") && strcmp(e, "none") && strcmp(e, "on") && strcmp(e, "low") && strcmp(e, "medium") && strcmp(e, "high") && strcmp(e, "xhigh")) {
        fprintf(stderr, "effort must be auto, off, none, on, low, medium, high or xhigh\n"); return 1;
    }
    if (auto_flag || auto_write) {   /* the model is known: tune the settings to this PC and this file */
        ModelMeta *meta = gguf_plan; char detail[256] = "";
        if (!meta && model_meta_open(s.model, &meta, detail, sizeof detail) != MODEL_META_OK) {
            fprintf(stderr, "autopilot: cannot plan %s: %s\n", s.model, detail); return 1;
        }
        ModelFileInfo fi = *model_meta_info(meta);
        if (optimize) advice_baseline(&original_settings,meta,&hw);
        if (apply_cpu_q4_preference(&s,meta,learned_q4_threads,!!decide_file,&auto_run)) {
            model_meta_free(meta); return 1;
        }
        if (require_target && pins.layers.pinned && pins.layers.value > fi.layers) {
            fprintf(stderr, "autopilot: %d target GPU layers requested but this model has only %d\n", pins.layers.value, fi.layers);
            model_meta_free(meta); return 1;
        }
        auto_jev = fi.has_jev;
        AutoPlan pl; int bad = resolve_auto(&s,&hw,meta,&pins,&collection.decision,&auto_run,decide_file || (serve && fi.has_jev),decide_max_state,&pl);
        if (!bad && optimize) {
            if (prompt && !preview_only && !gguf_plan && !hw.fake && trial_supported(&s))
                trial_manage(0,&s,prompt,meta,&collection,&auto_run,profile,&pl,&tuning);
            if (auto_run.calibration_threads>0)
                fprintf(stderr,"Auto: applicable calibrated CPU Q4 preference, %d threads.\n",auto_run.calibration_threads);
            int rc=print_auto_advice(&original_settings,&s,&pl,tuning.key!=0,preview_only);
            model_meta_free(meta);
            return rc;
        }
        if (!bad && !gguf_plan && !preview_only && (auto_explain || tune || use_tuning))
            trial_explain(&collection,&auto_run);
        if (!bad && !gguf_plan && (tune || use_tuning)) {
            int status=trial_manage(tune,&s,prompt,meta,&collection,&auto_run,profile,&pl,&tuning);
            if (status) { model_meta_free(meta); return status-1; }
        }
        uint64_t lut_wires = (!bad && meta) ? auto_lut_meta_wires(meta) : 0u;
        if (!gguf_plan || bad) model_meta_free(meta);
        if (bad) return 1;
        auto_layer_limit=pl.costs.decode_gpu_layers;
        auto_cache_base=pl.costs.auto_cache_base;
        auto_draft_limit=pl.costs.bytes.draft_gpu_layers;
        auto_drop_repack_experts=pl.costs.drop_repack_experts;
        if (auto_explain || sys_memory_reporting()) {
            explain_costs=pl.costs;
            explain_memory_plan(&explain_costs);
        }
        if (show_cfg) {
            show_config(&s,cfg_path);
            if (auto_explain) {
                auto_print_plan(&pl,stderr,"  ");
                auto_lut_explain_wires(&hw,NULL,lut_wires,lut_resolve_mode(settings_lut_mode(&s)),lut_resolve_prec(settings_lut_prec(&s)),stderr);
            }
            model_meta_free(gguf_plan);
            return 0;
        }
        if (auto_write || auto_dry) {
            fprintf(stderr, "vkllm autopilot\n\nThis PC:\n"); print_managed_hw(&hw);
            fprintf(stderr, "\nModel: %s (%.1f GB%s; experts %.1f, Engram table %.1f, rest %.1f)\n", s.model, fi.file_bytes / 1e9, fi.experts ? ", mixture of experts" : "",
                              fi.expert_bytes / 1e9, fi.engram_bytes / 1e9, fi.dense_bytes / 1e9);
            fprintf(stderr, "\nSettings for %s:\n", pl.tier); auto_print_plan(&pl, stderr, "  ");
            if (auto_explain)
                auto_lut_explain_wires(&hw,NULL,lut_wires,lut_resolve_mode(settings_lut_mode(&s)),lut_resolve_prec(settings_lut_prec(&s)),stderr);
            if (!auto_write) { model_meta_free(gguf_plan); return 0; }
            if (model_cfg_file.setup) {
                int rc=save_profile(&model_cfg_file,&pl,&s);
                model_meta_free(gguf_plan);
                return rc;
            }
            const char *ini = auto_write_path ? auto_write_path : cfg_path[0] ? cfg_path : "vkllm.ini";
            if (write_ini(ini, &pl, &s, cfg_path[0] && !strcmp(ini,cfg_path) ? model_locator : NULL)) { fprintf(stderr, "\ncannot write %s\n", ini); return 1; }
            fprintf(stderr, "\nwrote %s\n", ini);
            return 0;
        }
        if (explicit_auto && activate_session_ini(&s,&pl)) {
            model_meta_free(gguf_plan); return 1;
        }
        if (s.memory_pressure && !preview_only) {
            const ModelMemory *b=&pl.costs.bytes;
            fprintf(stderr,"MEMORY planned_not_observed=yes incomplete_mask=%u",b->unknown);
            pressure_field("planned_host_peak",pl.costs.context>0,b->host_peak);
            pressure_field("planned_device",pl.costs.context>0 && !(b->unknown&MODEL_MEM_DEVICE),b->device);
            pressure_field("planned_staging",pl.costs.context>0 && !(b->unknown&MODEL_MEM_DEVICE),b->staging);
            fputc('\n',stderr);
        }
        fprintf(stderr, "autopilot: %s, %.0f GB RAM -> %s\n", hw.has_gpu ? hw.gpu.name : "no GPU", hw.ram_total / 1073741824.0, pl.tier);
        if (auto_explain) {
            auto_print_plan(&pl,stderr,"  ");
            auto_lut_explain_wires(&hw,NULL,lut_wires,lut_resolve_mode(settings_lut_mode(&s)),lut_resolve_prec(settings_lut_prec(&s)),stderr);
        }
        else for (int i = 0; i < pl.nnotes && !s.quiet; i++) fprintf(stderr, "  * %s\n", pl.notes[i]);
    }
    const char *cpu_err = session_cpu_check();
    if (cpu_err) { fprintf(stderr, "error: %s\n", cpu_err); return 1; }
    console_init();
    if (!pool_ready) session_cpu_init();
    rng_state ^= s.seed ? (uint64_t)s.seed : (uint64_t)(now_sec() * 1e6);
    if (!pool_ready) {
        pool_idle_spin_prepare(s.sustained_policy && pins.layers.pinned && !pins.layers.value &&
                               (profile==CAL_BALANCED || profile==CAL_BATTERY));
        pool_init(s.threads > 0 ? s.threads : cpu_count());
    }

    ModelOptions mo=loader_options(&s,serve,logits_test!=NULL,fast_always,mtp_out!=NULL);
    mo.loopres=loopres;
    if (!dense_imat_out && mo.kv_type < -1) { fprintf(stderr,"kv_type must be auto, f16, q8, q8_had, q4 or biphasic\n"); return 1; }
    mo.gpu_device=managed&&admission.expected?collection.result.selected:s.gpu_device;
    mo.auto_gpu_limit=auto_layer_limit;
    mo.auto_cache_base=auto_cache_base;
    if (auto_drop_repack_experts) mo.repack_experts=0;
    mo.skip_all=skip_all;
    if (!dense_imat_out && strcmp(s.control_vector_mode, "project") && strcmp(s.control_vector_mode, "add")) {
        fprintf(stderr, "control_vector_mode must be project or add\n"); return 1;
    }
    if (!dense_imat_out && s.control_vector[0] && !file_exists(s.control_vector) && cfg_path[0]) {   /* relative to the config file */
        char alt[2200]; const char *sl = strrchr(cfg_path, '/'), *bs = strrchr(cfg_path, '\\');
        if (bs > sl) sl = bs;
        if (sl) {
            snprintf(alt, sizeof alt, "%.*s%s", (int)(sl - cfg_path + 1), cfg_path, s.control_vector);
            if (file_exists(alt) && strlen(alt) < sizeof s.control_vector) strcpy(s.control_vector, alt);
        }
    }
    if (!dense_imat_out && s.control_vector[0] && s.control_vector_scale != 0) {
        mo.control_vector = s.control_vector; mo.cvec_scale = (float)s.control_vector_scale;
        mo.cvec_mode = strcmp(s.control_vector_mode, "add") ? CVEC_PROJECT : CVEC_ADD;
        if (s.control_vector_layers[0] && sscanf(s.control_vector_layers, "%d-%d", &mo.cvec_first, &mo.cvec_last) != 2) {
            fprintf(stderr, "control_vector_layers must look like 1-39\n"); return 1;
        }
    }
    if (hidden_dump || imat_out) { mo.gpu_layers = 0; mo.gpu_prefill_only = 0; mo.gpu_head = 0; mo.mtp = 0; s.draft_model[0] = 0; }
    if (tokenize_file || list_columns || tools_dump || prompt_dump) { mo.gpu_layers = 0; mo.gpu_prefill_only = 0; mo.draft_gpu_layers = 0; mo.gpu_head = 0; }   /* these only read the tokenizer or the file: no model upload to the GPU */
    int jev_serve = serve && s.model[0] && (auto_jev >= 0 ? auto_jev : model_file_has_tensor(s.model, "jev.proj.weight"));   /* a decision model served over HTTP */
    if (decide_file || jev_serve) {   /* decisions are one prefill each: no draft layer, a context sized for them, bigger prompt blocks */
        mo.mtp = 0; s.draft_model[0] = 0; mo.draft_model = s.draft_model; mo.fast_scores = 0; mo.skip_inputs = 0;
        if (decide_max_state > 0 && decide_max_state < INT_MAX-3072 && mo.ctx_len > decide_max_state + 3072) mo.ctx_len = decide_max_state + 3072;
        if (mo.batch < 512 && !env_get("DECIDE_KEEP_BATCH")) mo.batch = 512;
    }
    if (imat_out) mo.fast_scores = 0;
    if (dense_imat_out) {
        mo.gpu_layers=mo.gpu_prefill_only=mo.draft_gpu_layers=mo.gpu_head=0;
        mo.draft_model=NULL;mo.solospec=NULL;mo.mtp=mo.copy_ahead=mo.draft_words=0;
        mo.control_vector=NULL;mo.skip_inputs=0;mo.repack=mo.preload=0;
        mo.kv_sparse_pages=0;mo.kv_ssd=NULL;mo.kv_type=KV_F16;mo.kv_initial=0;
        mo.ctx_len=imat_window;mo.batch=64;
        ctrlc_set_writing(1);
    }
    char lm_path[1024] = "";   /* draft_model is a small .vklm model of the same family: it is loaded after the main model */
    if (s.draft_model[0] && draft_file_is_model(s.draft_model)) { snprintf(lm_path, sizeof lm_path, "%s", s.draft_model); s.draft_model[0] = 0; mo.draft_model = s.draft_model; mo.mtp = 0; }
    AutoLatencyTurn load_history = {0};
    AutoLatencyBook *load_book = NULL;
    int regular_load = !preview_only && !gpu_check && !bench_ram && !decide_file && !jev_serve &&
        !tokenize_file && !list_columns && !tools_dump && !prompt_dump && !hidden_dump && !imat_out &&
        !logits_test && !mtp_out && !dflash_out && !prompt_ids && !vis_test[0];
    int latency_live=!metal_compute && s.latency_history && !gguf_plan && !s.quest_pages && !s.memory_pressure && !s.sustained_policy &&
                     !auto_df_requested && !runtime_weight_pilot_configured() && regular_load;
    int memory_live=s.memory_pressure && regular_load;
    mo.evidence_role=(sys_memory_reporting() || (regular_load && (auto_explain || memory_live))) ? 1 : 0;
    int load_power = 0;
    if (latency_live) {
        load_book = auto_latency_begin(&load_history);
        load_power = history_power();
        latency_runtime.raw = raw;
    }
    double tl = now_sec();
    if (gpu_check) return run_gpu_check(&s, &mo,gguf_plan);
    if (vram_leak_check) return run_vram_leak_check(&s, &mo, vram_leak_cycles, gguf_plan);
    if (bench_ram) return run_bench_ram(s.model[0] && file_exists(s.model) ? s.model : NULL);
    if (memory_live) pressure_sample();
    Model *m = gguf_plan ? model_load_gguf_admitted(gguf_plan,&mo,managed ? &admission : NULL,require_target) : managed ? model_load_admitted(s.model, &mo, &admission,
                    require_target && (mo.gpu_layers != 0 || mo.gpu_prefill_only),
                    require_draft && mo.draft_gpu_layers != 0 && mo.draft_model && *mo.draft_model && !lm_path[0]) : model_load(s.model, &mo);
    if (tuning.key) {
        if (admission.failed || !trial_confirm(m,&tuning)) {
            auto_tune_cooldown(tuning.key,&tuning.choice);
            fputs("tune: actual route changed, preference suspended. No answer generated. Retry with ordinary --auto.\n",stderr);
            if (m) model_free(m);
            auto_latency_release(load_book);
            return 1;
        }
        fprintf(stderr,"tune: applied verified placement, layers=%d threads=%d batch_rows=%d repack=%d kv=%d head=%d slots=%d\n",
                model_gpu_layers(m),pool_size(),session_batch(m),tuning.choice.repack_active,model_kv_type(m),model_gpu_head(m),tuning.choice.cache_slots);
    }
    if (!m) { auto_latency_release(load_book); return 1; }
    if (s.lora[0]) {
        char lerr[512] = "";
        if (apply_settings_lora(m, s.lora, lerr, sizeof lerr) != 0) {
            fprintf(stderr, "error: lora: %s\n", lerr[0] ? lerr : "failed to attach LoRA adapter");
            model_free(m); auto_latency_release(load_book); return 1;
        }
        if (!s.quiet) {
            int nl = model_lora_count(m);
            for (int li = 0; li < nl; li++) {
                ModelLoraInfo info;
                if (model_lora_info(m, li, &info) == 0)
                    fprintf(stderr, "lora[%d]: %s (rank<=%d, %d modules, scale=%.2f)\n",
                            li, info.path, info.max_rank, info.matched_modules, info.scale);
            }
        }
    }
#ifdef VKLLM_METAL
    if (metal_compute && model_enable_apple_compute(m,s.metal_q8,s.metal_head)) {
        fputs("Metal setup failed or unsupported package. Omit --metal for CPU.\n",stderr);
        model_free(m); auto_latency_release(load_book); return 1;
    }
#endif
    if (hc_precision>=0 && model_hc_precision(m,hc_precision)) {
        fputs("HC precision requires supported multi-stream CPU projections and worker scratch memory\n",stderr);
        model_free(m); return 1;
    }
    int total_layers = model_cfg(m, C_LAYERS);
    int want_gpu_layers = (total_layers > 0 && mo.gpu_layers > total_layers) ? total_layers : mo.gpu_layers;
    int bitnet_cpu_ini = model_gpu_layers(m) == 0 && model_cfg(m, C_FAMILY) == FAMILY_LLAMA &&
                         (model_cfg(m, C_G_FLAGS) & 16) && g_set[find_opt("gpu_layers")] != AUTO_SRC_CLI;
    if ((mo.gpu_head > 0 && opt_is_set(find_opt("gpu_head")) && !model_gpu_head(m)) ||
        (mo.gpu_prefill_only && opt_is_set(find_opt("gpu_prefill_only")) && !model_gpu_prefill_only(m)) ||
        (want_gpu_layers > 0 && opt_is_set(find_opt("gpu_layers")) && model_gpu_layers(m) < want_gpu_layers && !bitnet_cpu_ini)) {
        fputs("gpu: explicit placement unavailable. Reduce the requested layers or remove the head/prefill pin.\n",stderr);
        model_gpu_evidence(m,NULL,"placement-rejected");
        model_free(m);
        auto_latency_release(load_book);
        return 1;
    }
    if (s.auto_draft && (model_gpu_layers(m) || !!s.draft_model[0]!=!!model_dflash_available(m) ||
        !!s.mtp!=!!model_mtp_available(m) || (s.draft_model[0] &&
        (s.dflash_block ? s.dflash_block : 4)>model_dflash_block(m)))) {
        fputs("auto-draft: live producer, block capacity or CPU placement disagrees with plan. No generation.\n",stderr);
        model_free(m);
        auto_latency_release(load_book);
        return 1;
    }
    if (model_is_dense_pilot(m)) {
        /* Changed precision is not a Wave 9 observation or a baseline sidecar. */
        auto_latency_release(load_book);
        load_book=NULL;
        latency_live=0;
        s.tool_cache=0;   /* changed-model pilot never loads/saves disk-backed tool state */
        s.vision=0;
        if (n_images || vis_test[0]) {
            fputs("error: native v3 dense layout pilots are text-only\n",stderr);
            model_free(m); return 1;
        }
        if (lm_path[0]) {
            fputs("error: external draft models cannot be paired with a native v3 dense layout pilot\n",stderr);
            model_free(m); return 1;
        }
    }
    if (s.sustained_policy) {
        sustained.profile=profile;
        sustained.reason=!regular_load || (profile!=CAL_BALANCED && profile!=CAL_BATTERY) ? "inactive-profile-or-mode" :
            !pins.layers.pinned || pins.layers.value ||
            (pins.prefill_only.pinned && pins.prefill_only.value) ||
            (pins.draft_layers.pinned && pins.draft_layers.value) ||
            mo.gpu_layers || mo.gpu_prefill_only || mo.draft_gpu_layers || session_features(m).accelerated ||
            (managed && (admission.failed || collection.hw.fake)) ?
                "unverified-cpu-route" :
            !mo.preload || model_cfg(m,C_EXPERTS) || session_features(m).has_table || session_features(m).paged_or_looped ||
            mo.kv_sparse_pages ||
            mo.skip_inputs || mo.skip_all || mo.control_vector || session_features(m).weight_io || runtime_weight_pilot_configured() ||
            s.draft_model[0] || s.solospec[0] || lm_path[0] || fast_always ?
                "unmatched-model-or-storage-policy" : NULL;
        if (!sustained.reason) {
            ModelRuntimeMemory rm;
            model_runtime_memory(m,&rm);
            if (rm.overflow || !rm.mapped || rm.prefetched_requests<rm.mapped)
                sustained.reason="full-preload-not-requested";
        }
        sustained.file=sustained.reason?0:latency_file_stamp(m);
    }
    if (latency_live) {
        double load_s = now_sec() - tl;
        latency_model_ready(m, &mo, &s, &admission, &collection, managed, profile, serve,
                            s.draft_model[0] || s.solospec[0] || lm_path[0] || fast_always || skip_all);
        if (latency_runtime.scope && load_power == history_power()) {
            uint64_t scope = auto_latency_hash(latency_runtime.scope, &load_power, sizeof load_power);
            load_history.power = load_power;
            auto_latency_prior(&load_history, load_book, OBS_LOAD, scope);
            load_history.outcome = auto_latency_sample(&load_history, OBS_LOAD, load_s, 0) > 0 ? OBS_ELIGIBLE : OBS_BAD_SAMPLE;
        } else load_history.lookup = load_history.outcome = OBS_UNKNOWN_SCOPE;
        auto_latency_release(load_book);
        latency_text(&load_history);
        /* Legacy summary should not count optional history IO. */
        tl = now_sec() - load_s;
    }
    if (lm_path[0] && !decide_file && !jev_serve) {
        if (managed) {
            ModelOptions dopt = mo;
            if (dopt.evidence_role) dopt.evidence_role=2;
            dopt.auto_gpu_limit=auto_draft_limit;
            dopt.gpu_layers = mo.draft_gpu_layers; dopt.mtp = 0; dopt.gpu_head = 0; dopt.draft_model = NULL; dopt.dflash_block = 0; dopt.control_vector = NULL;
            dopt.kv_sparse_pages = 0; dopt.kv_ssd = NULL;   /* the draft model must stay truncatable: undoing by cutting cannot reload spilled pages */
            dopt.gpu_prefill_only = 0; dopt.draft_gpu_layers = 0;
            g_dlm = model_load_admitted(lm_path, &dopt, &admission, require_draft && dopt.gpu_layers != 0, 0);
            if (!g_dlm && (require_draft || (admission.failed && admission.explicit_device))) { model_free(m); return 1; }
            if (g_dlm && model_is_dense_pilot(g_dlm)) {
                fputs("error: native v3 dense layout pilots cannot serve as external draft models\n",stderr);
                dlm_close_global(); model_free(m); return 1;
            }
            if (g_dlm && !dlm_models_compatible(g_dlm, m)) {
                fprintf(stderr, "note: %s cannot be a draft model for this one (it needs a matching tokenizer and plain attention in both); not used\n", lm_path);
                dlm_close_global();
                if (require_draft) { model_free(m); return 1; }
            }
            if (g_dlm) {
                int v=model_vocab(g_dlm);
                if (v>0 && (size_t)v<=SIZE_MAX/sizeof *g_dlogits)
                    g_dlogits=malloc((size_t)v*sizeof *g_dlogits);
                if (!g_dlogits) {
                    fprintf(stderr,"note: cannot allocate draft score row; external draft not used\n");
                    dlm_close_global();
                    if (require_draft) { model_free(m); return 1; }
                } else if (!s.quiet)
                    fprintf(stderr, "draft model: %s (%d layers, %s), vocab %d\n", lm_path, model_cfg(g_dlm, C_LAYERS),
                            model_gpu_layers(g_dlm) > 0 ? "GPU" : "CPU", v);
            }
        } else {
            char derr[256] = "";
            int drc = dlm_open_unmanaged(lm_path, &s, &mo, m, opt_is_set(find_opt("draft_gpu_layers")), derr, sizeof derr);
            if (drc == -2) { fprintf(stderr, "error: %s\n", derr); model_free(m); return 1; }
            if (drc != 0 && derr[0]) fprintf(stderr, "note: %s; not used\n", derr);
        }
        if (g_dlm && serve) snprintf(s.draft_model, sizeof s.draft_model, "%s", lm_path);
    }
    if (sys_memory_reporting() || (auto_explain && explain_costs.context>0 && regular_load))
        explain_memory_loaded(explain_costs.context>0 ? &explain_costs : NULL,m);
    sys_memory_report(decide_file || jev_serve ? "decision" : "text","load");
    model_gpu_evidence(m,g_dlm,"load-complete");
    if (memory_live) pressure_report(m,"load-complete",0,0);
    if (list_columns) { model_print_columns(m); return 0; }
    if (dense_imat_out) {
        int rc=run_dense_imatrix(m,imat_file,dense_imat_out,imat_chunks,imat_window);
        model_free(m);
        return rc;
    }
    if (imat_out) {   /* run windows of a text through the model (CPU) and record what the routed experts see */
        if (!imat_file) { fprintf(stderr, "--imatrix-out needs --imatrix-file TEXT\n"); return 1; }
        char *txt; size_t tl;
        if (read_file(imat_file, &txt, &tl)) { fprintf(stderr, "cannot read %s\n", imat_file); return 1; }
        int cap = (int)tl + 16;
        int *ids = (int *)malloc(sizeof(int) * (size_t)cap);
        int nt = tok_encode(model_tokenizer(m), txt, tl, ids, cap);
        if (imat_window < 16 || imat_window > 2048 || imat_window > s.context) imat_window = 256;
        if (nt < imat_window) { fprintf(stderr, "the text is too short\n"); return 1; }
        int chunks = imat_chunks < 1 ? 1 : imat_chunks;
        long stride = chunks > 1 ? (long)(nt - imat_window) / (chunks - 1) : 0;
        model_imatrix_begin(m);
        double t0 = now_sec();
        for (int c = 0; c < chunks; c++) {
            model_reset(m);
            if (model_forward(m, ids + (size_t)c * stride, imat_window, NULL, 0)) { fprintf(stderr, "forward failed\n"); return 1; }
            fprintf(stderr, "\rimatrix: window %d/%d (%.0f s)", c + 1, chunks, now_sec() - t0);
        }
        fprintf(stderr, "\n");
        if (model_imatrix_write(m, imat_out)) { fprintf(stderr, "cannot write %s\n", imat_out); return 1; }
        fprintf(stderr, "wrote %s (%d windows of %d tokens of %d)\n", imat_out, chunks, imat_window, nt);
        return 0;
    }
    const Tokenizer *tok = model_tokenizer(m);
    int family = model_cfg(m, C_FAMILY);

    if (tokenize_file) { /* print the token ids of a text file (tokenizer test) */
        char *txt; size_t len;
        if (read_file(tokenize_file, &txt, &len)) { fprintf(stderr, "cannot read %s\n", tokenize_file); return 1; }
        int *ids = (int *)malloc(sizeof(int) * (len + 16));
        int n = tok_encode(tok, txt, len, ids, (int)len + 16);
        for (int i = 0; i < n; i++) printf("%d\n", ids[i]);
        return 0;
    }
    if (logits_test) { /* run the model on given ids and dump all logits (model test) */
        Toks t = {0};
        if (read_ids(logits_test, &t)) { fprintf(stderr, "cannot read %s\n", logits_test); return 1; }
        const char *rows=env_get("LIQUID_ROWS");
        if (session_features(m).short_conv && rows && *rows) {
            int batch=strlen(rows)<=2 && strspn(rows,"0123456789")==strlen(rows)?atoi(rows):0;
            int rc=liquid_scores(m,&t,batch,logits_out,env_get("LIQUID_COMPARE"));
            free(t.v); model_free(m);
            return rc;
        }
        float *lg = (float *)malloc(sizeof(float) * (size_t)t.n * model_vocab(m));
        float *mtp = mtp_out ? (float *)calloc((size_t)t.n * model_vocab(m), sizeof(float)) : NULL;
        if (mtp) model_set_mtp_dump(m, mtp);
        if (model_forward(m, t.v, t.n, lg, FWD_ALL_LOGITS)) { fprintf(stderr, "forward failed\n"); return 1; }
        if (mtp) {
            FILE *f = fopen_utf8(mtp_out, "wb");
            fwrite(mtp, sizeof(float), (size_t)(t.n - 1) * model_vocab(m), f);
            fclose(f);
        }
        if (dflash_out) {   /* test: draft one block after the prompt (next token = the first prompt id) */
            if (!model_dflash_available(m)) { fprintf(stderr, "--dflash-test needs draft_model\n"); return 1; }
            int K = model_dflash_block(m) - 1;
            if (K > SPEC_MAX) K = SPEC_MAX;
            float *db = (float *)malloc(sizeof(float) * (size_t)K * model_vocab(m));
            model_set_dflash_dump(m, db);
            int dr[SPEC_MAX];
            model_dflash_draft(m, t.v[0], K, dr);
            FILE *f = fopen_utf8(dflash_out, "wb");
            fwrite(db, sizeof(float), (size_t)K * model_vocab(m), f);
            fclose(f);
        }
        FILE *f = fopen_utf8(logits_out, "wb");
        fwrite(lg, sizeof(float), (size_t)t.n * model_vocab(m), f);
        fclose(f);
        return 0;
    }
    if (vis_test[0]) { /* PATCHES.bin GRID_H GRID_W OUT.bin: run the vision encoder (vision test) */
        Vision *v = vision_load(m, s.image_max_pixels);
        if (!v) { fprintf(stderr, "no vision encoder\n"); return 1; }
        float *emb; int n;
        size_t pl = strlen(vis_test[0]);
        if (pl > 4 && !strcmp(vis_test[0] + pl - 4, ".bin")) {   /* preprocessed patches */
            char *buf; size_t len;
            if (read_file(vis_test[0], &buf, &len)) { fprintf(stderr, "cannot read %s\n", vis_test[0]); return 1; }
            n = vision_encode_patches(v, (const float *)buf, atoi(vis_test[1]), atoi(vis_test[2]), &emb);
        } else {                                                  /* a picture file */
            char err[256]; int r, c;
            n = vision_encode_file(v, vis_test[0], &emb, &r, &c, err, sizeof err);
            if (n < 0) fprintf(stderr, "%s\n", err); else fprintf(stderr, "grid %d x %d\n", r, c);
        }
        if (n < 0) return 1;
        FILE *f = fopen_utf8(vis_test[3], "wb");
        fwrite(emb, sizeof(float), (size_t)n * model_cfg(m, C_HIDDEN), f);
        fclose(f);
        return 0;
    }

    if (decide_file) {
        if (!s.quiet) model_print_info(m);
        int rc=run_decide(m, &s, decide_file, decide_max_state, decide_debug);
        sys_memory_report("decision","turn-end");
        model_gpu_evidence(m,NULL,"decision-end");
        return rc;
    }
    model_print_info(m);
    if (s.skip_inputs > 0 && !model_has_columns(m))
        fprintf(stderr, "note: skip_inputs needs a model file with column copies (python tools/requant.py IN OUT --columns); "
                        "writing without it\n");
    Vision *vis = s.vision ? vision_load(m, s.image_max_pixels) : NULL;
    if (!s.quiet) fprintf(stderr, "loaded in %.1f s%s%s\n", now_sec() - tl, vis ? " | pictures: yes" : "",
                          model_dflash_available(m) ? " | fast writing (DFlash): on" :
                          s.mtp && model_mtp_available(m) ? " | fast writing (MTP): on" : "");
    int tools_ok = 0, thinking_on = 0;
    char effort_default[16] = "", chat_err[256] = "";
    if (init_chat_model_globals(m, &s, &vis, &family, &tools_ok, &thinking_on,
                                effort_default, sizeof effort_default, chat_err, sizeof chat_err) != 0) {
        fprintf(stderr, "error: %s\n", chat_err[0] ? chat_err : "tokenizer lacks chat tokens");
        return 1;
    }
    if (bench_mode) {
        if (opt_is_set(find_opt("max_tokens")) && bench_tg == 128 && s.max_tokens > 0) bench_tg = s.max_tokens;
        if (prompt && prompt[0] && strspn(prompt, "0123456789") == strlen(prompt)) bench_pp = atoi(prompt);
        int brc = run_bench_model(m, &s, bench_pp, bench_tg, bench_reps, bench_warmup, bench_json, bench_out);
        dlm_close_global();
        model_free(m);
        return brc;
    }

    if (!s.embed_model[0]) {
        const char *em_env = env_get("EMBED_MODEL");
        if (em_env && em_env[0]) snprintf(s.embed_model, sizeof s.embed_model, "%s", em_env);
    }
    /* tools */
    Tools *tools = NULL;
    CallState cs; memset(&cs, 0, sizeof cs);
    cs.m = m;
    cs_init_eos(&cs);
    GbnfGrammar *cli_gram_compiled = NULL;
    if ((cli_grammar || cli_grammar_file || cli_json_schema) && !serve) {
        char gerr[256] = "";
        if (cli_grammar_file) {
            char *gtxt = NULL; size_t glen = 0;
            if (read_file(cli_grammar_file, &gtxt, &glen)) {
                fprintf(stderr, "error: cannot read --grammar-file '%s'\n", cli_grammar_file);
                return 1;
            }
            cli_gram_compiled = gbnf_compile(gtxt, gerr, sizeof gerr);
            free(gtxt);
        } else if (cli_grammar) {
            cli_gram_compiled = gbnf_compile(cli_grammar, gerr, sizeof gerr);
        } else if (cli_json_schema) {
            char *stxt = NULL; size_t slen = 0;
            const char *src = cli_json_schema;
            while (*src == ' ' || *src == '\t' || *src == '\r' || *src == '\n') src++;
            if (*src != '{' && strcmp(src, "true") && strcmp(src, "false")) {
                if (!read_file(cli_json_schema, &stxt, &slen)) src = stxt;
            }
            cJSON *sc = cJSON_Parse(src);
            free(stxt);
            if (!sc) {
                fprintf(stderr, "error: --json-schema is not valid JSON\n");
                return 1;
            }
            cli_gram_compiled = gbnf_compile_json_schema(sc, gerr, sizeof gerr);
            cJSON_Delete(sc);
        }
        if (!cli_gram_compiled) {
            fprintf(stderr, "error: %s\n", gerr[0] ? gerr : "invalid grammar");
            return 1;
        }
        cs.gbnf = gbnf_sampler_new(cli_gram_compiled);
    }
    char state_path[1200] = "";
    if (s.tools[0] && !raw && !prompt_ids) {
        if (!tools_ok)
            fprintf(stderr, "[tools: this model does not declare a supported tool format, so tools are off]\n");
        else {
            ToolsOptions to = {s.tools, s.tool_timeout, s.tool_result_max, s.tool_log, s.quiet};
            tools = tools_load(&to);
            if (!tools) return 1;
            if (!tools_count(tools)) { tools_free(tools); tools = NULL; }
            else {
                cs.tools = tools; cs.m = m; cs.filter = (g_tools_xml || g_tools_json || g_tool_fmt == TOOL_FMT_MISTRAL) ? 0 : s.tool_filter;
                snprintf(state_path, sizeof state_path, "%s.state", s.tools);
            }
        }
    }
    CallState *csp = (tools || cs.gbnf) ? &cs : NULL;
    uint8_t *always = (uint8_t *)calloc((size_t)tools_count(tools) + 1, 1);

    float *logits = (float *)malloc(sizeof(float) * model_vocab(m));
    if (memory_live && logits) pressure_target_logits=(uint64_t)model_vocab(m)*sizeof *logits;
    Toks p = {0};
    Images im = {0};
    SpecStats st = {0};
    e = effort_default;
    char effort_msg[64];
    if (g_si_effort) snprintf(effort_msg, sizeof effort_msg, "Reasoning effort: %s", si_effort_level(e));
    else snprintf(effort_msg, sizeof effort_msg, "Reasoning effort is set to %s.", !strcmp(e, "on") || !strcmp(e, "medium") ? "high" : (!strcmp(e, "off") || !strcmp(e, "none")) ? "off" : e);
    if (serve) {   /* the HTTP server (see "server engine" above) */
        if (family == FAMILY_LLAMA && (g_chat_flags & CHAT_STYLE_MASK) == 2) { fprintf(stderr, "error: this model has no chat template that vkllm can write (a base model?), so it cannot be served\n"); return 1; }
        Srv *S = (Srv *)calloc(1, sizeof *S);
        if (!S) { fputs("server: cannot allocate session state\n",stderr); return 1; }
        S->cur_slot=-1;
        S->m = m; S->vis = vis; S->base = s; S->family = family; S->ink = g_ink; S->logits = logits; S->decide_max_state = decide_max_state;
        S->tools_ok = tools_ok;
        S->max_slots = s.max_slots >= 1 ? (s.max_slots > 16 ? 16 : s.max_slots) : 1;
        S->prefix_cache = s.prefix_cache;
        if (S->max_slots > 1 || s.shared_prefix_pages) S->slots = (SrvSlot *)calloc((size_t)S->max_slots, sizeof *S->slots);
        if (!S->slots) S->max_slots = 1;
        if (S->max_slots >= 2) S->cb = srv_cb_create(S->max_slots);
        snprintf(S->effort_default, sizeof S->effort_default, "%s", effort_default);
        static char model_id[1100];
        srv_stem(s.model, model_id, sizeof model_id);
        snprintf(S->model_id, sizeof S->model_id, "%s", model_id);
        snprintf(S->ini_path, sizeof S->ini_path, "%s", cfg_path[0] ? cfg_path : "vkllm.ini");
        ServerEngine eng; memset(&eng, 0, sizeof eng);
        eng.user = S; eng.model_id = model_id; eng.jev = model_jev_available(m); eng.max_slots = S->max_slots;
        eng.chat = srv_chat; eng.chat_parallel = S->cb ? srv_chat_parallel : NULL;
        eng.count_tokens = srv_count; eng.decide = srv_decide;
        eng.scoped_cache = s.shared_prefix_pages && !strcmp(serve_host,"127.0.0.1");
        eng.server_queue = s.server_queue; eng.decide_live = srv_decide_live;
        eng.latency_history = s.latency_history && !s.shared_prefix_pages && latency_runtime.scope != 0;
        eng.list_library = srv_list_library;
        eng.switch_model = srv_switch_model;
        eng.manage_config = srv_manage_config;
        eng.prefill_chat = srv_prefill_chat;
        eng.manage_sessions = srv_manage_sessions;
        eng.import_model = srv_import_model;
        eng.transcribe_audio = srv_transcribe_audio;
        eng.synthesize_speech = srv_synthesize_speech;
        pool_set_server_interactive(1);
        int rc = server_run(serve_host, serve_port, &eng);
        /* server_run only returns on startup failure, before worker creation. */
        srv_clear_img_cache(S);
        srv_close_speech(S);
        if (S->vis) vision_free(S->vis);
        srv_drop_root(S);
        srv_radix_clear(S);
        srv_cb_free(S);
        if (S->embed_m) model_free(S->embed_m);
        if (S->slots) for (int k = 0; k < S->max_slots; k++) srv_drop_slot(&S->slots[k]);
        free(S->slots); free(S);
        return rc;
    }
    char *file_prompt = NULL;
    if (prompt_file) {
        size_t len;
        if (read_file(prompt_file, &file_prompt, &len)) { fprintf(stderr, "cannot read %s\n", prompt_file); return 1; }
        prompt = file_prompt;
    }

    if (tools_dump) {   /* test: line 1 = the first prompt, line 2 = a turn with two tool answers */
        if (!tools) { fprintf(stderr, "--tools-dump needs tools\n"); return 1; }
        tools_system_tokens(&p, tok, tools, s.system, family, effort_msg);
        turn_start(&p, tok, "user"); tk_text(&p, tok, prompt ? prompt : "Hi"); turn_end(&p, tok);
        assistant_start(&p, tok, family, thinking_on);
        Toks q = {0};
        char *res[2] = {"21:30", "second"};
        add_tool_results(&q, tok, res, 2, family);
        assistant_start(&q, tok, family, thinking_on);
        FILE *f = fopen_utf8(tools_dump, "wb");
        for (int i = 0; i < p.n; i++) fprintf(f, "%d%c", p.v[i], i + 1 < p.n ? ' ' : '\n');
        for (int i = 0; i < q.n; i++) fprintf(f, "%d%c", q.v[i], i + 1 < q.n ? ' ' : '\n');
        fclose(f);
        tools_free(tools);
        return 0;
    }
    if (hidden_dump) {   /* each line of -f is a JSON string; for each, the layer outputs at the prompt's last token */
        if (!file_prompt) { fprintf(stderr, "--hidden-dump needs -f PROMPTS (one JSON string per line)\n"); return 1; }
        int NL = model_cfg(m, C_LAYERS), D = model_cfg(m, C_HIDDEN);
        float *hb = (float *)malloc(sizeof(float) * (size_t)NL * D);
        model_set_hidden_dump(m, hb);
        FILE *o = fopen_utf8(hidden_dump, "wb");
        if (!o) { fprintf(stderr, "cannot write %s\n", hidden_dump); return 1; }
        int32_t hdr[4] = {0x31444851, NL, D, 0};   /* "QHD1" */
        fwrite(hdr, sizeof hdr, 1, o);
        int count = 0;
        for (char *ln = file_prompt; ln && *ln;) {
            char *nl = strchr(ln, '\n');
            if (nl) *nl = 0;
            cJSON *js = cJSON_Parse(ln);
            if (cJSON_IsString(js)) {
                Toks q = {0};
                chat_start(&q, tok, family, s.system, effort_msg);
                turn_start(&q, tok, "user"); tk_text(&q, tok, js->valuestring); turn_end(&q, tok);
                assistant_start(&q, tok, family, thinking_on);
                model_reset(m);
                if (q.n >= model_ctx(m) || model_forward(m, q.v, q.n, NULL, 0)) { fprintf(stderr, "prompt %d is too long\n", count + 1); return 1; }
                fwrite(hb, sizeof(float), (size_t)NL * D, o);
                count++;
                free(q.v);
                if (!s.quiet && count % 16 == 0) fprintf(stderr, "\r%d prompts", count);
            }
            cJSON_Delete(js);
            ln = nl ? nl + 1 : NULL;
        }
        fclose(o);
        if (!s.quiet) fprintf(stderr, "\r%d prompts done\n", count);
        model_free(m);
        return 0;
    }
    if (prompt_ids) {
        cli_begin();
        if (read_ids(prompt_ids, &p)) { fprintf(stderr, "cannot read %s\n", prompt_ids); cli_end(); return 1; }
        g_print_ids = 1;
        int stop = generate(m, &s, &p, &im, logits, 0, &st, NULL);
        cli_end(); model_free(m);
        return stop < 0;
    }
    if (session_features(m).short_conv && !serve) {
        const char *chain_env=env_get("GPU_CHAIN");
        if (chain_env) session_chain_limit(m,atoi(chain_env));
    }
    if (raw) {
        if (!prompt) { fprintf(stderr, "--raw needs -p or -f\n"); return 1; }
        cli_begin();
        if (family == FAMILY_LLAMA && (g_chat_flags & CHAT_RAW_BOS) && g_chat_bos >= 0) tk_push(&p, g_chat_bos);   /* the tokenizer of this model starts every text with its BOS token */
        tk_text(&p, tok, prompt);
        out_write(prompt, strlen(prompt));
        int stop = generate(m, &s, &p, &im, logits, 0, &st, NULL);
        cli_delivery_report(m, &s, NULL, stop);
        cli_end(); model_free(m);
        return stop < 0;
    }

    if (family == FAMILY_LLAMA && (g_chat_flags & CHAT_STYLE_MASK) == 2) {
        fprintf(stderr, "error: this model has no chat template that vkllm can write (a base model?): use --raw with -p or -f\n");
        return 1;
    }
    int first = 1, pending_end = 0, generation_error = 0;
    int liquid_thought = -1;
    char *line = (char *)malloc(1 << 16);
    const char *queued[16]; int n_queued = 0;
    for (int i = 0; i < n_images; i++) queued[n_queued++] = images[i];
    if (tools) {   /* the tool descriptions go in before the first question */
        if (tools_system(m, &s, tools, state_path, effort_msg)) return 1;
        first = 0;
    }
    if (!prompt) fprintf(stderr, "\nType a message and press Enter. Commands: /image FILE, /reset (new conversation), %s/exit\n",
                         tools ? "/tools, " : "");
    for (;;) {
        const char *user;
        if (prompt) user = prompt;
        else {
            out_write("\n> ", 3);
            if (read_line_utf8(line, 1 << 16) < 0) break;
            if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
            if (!strcmp(line, "/reset")) {
                model_reset(m); first = 1; pending_end = 0; n_queued = 0;
                liquid_thought=-1;
                if (tools) {
                    int rc = tools_system(m, &s, tools, state_path, effort_msg);
                    if (rc) { generation_error = rc == MODEL_KV_IO_ERROR; break; }
                    first = 0;
                }
                fprintf(stderr, "[new conversation]\n"); continue;
            }
            if (!strcmp(line, "/tools")) {
                if (!tools) fprintf(stderr, "[no tools: set tools = FILE in vkllm.ini]\n");
                for (int i = 0; i < tools_count(tools); i++)
                    fprintf(stderr, "  %s%s\n", tools_name(tools, i),
                            !strcmp(s.tool_approval, "allow") || tools_always_allowed(tools, i) || always[i] ? "  (runs without asking)" : "");
                continue;
            }
            if (!strncmp(line, "/image", 6)) {
                char *path = trim(line + 6);
                size_t n = strlen(path);
                if (n >= 2 && path[0] == '"' && path[n - 1] == '"') { path[n - 1] = 0; path++; }
                if (!vis) fprintf(stderr, "[this model file has no image encoder (or vision = off)]\n");
                else if (!*path || !file_exists(path)) fprintf(stderr, "[cannot open '%s']\n", path);
                else if (n_queued < 16) {
                    static char keep[16][1024];
                    snprintf(keep[n_queued], 1024, "%s", path);
                    queued[n_queued] = keep[n_queued]; n_queued++;
                    fprintf(stderr, "[picture attached; now type your question about it]\n");
                }
                continue;
            }
            if (!strcmp(line, "/help")) { usage(); continue; }
            if (!line[0]) continue;
            user = line;
        }
        cli_begin();   /* arm before tokenization, image preparation and any prompt work */
        /* LFM3 history replaces previous reasoning with an empty pair.
           Re-prefill only on a follow-up after a reasoning turn. The hidden
           state after a nonempty thought cannot be reused for this prefix. */
        if (pending_end && liquid_thought>=0 && liquid_thought<model_pos(m)) {
            int answer=model_pos(m);
            for (int j=liquid_thought;j<model_pos(m);++j)
                if (session_history_id(m,j)==SP.think_end) answer=j+1;
            if (answer!=liquid_thought+1 || session_history_id(m,liquid_thought)!=SP.think_end) {
                for (int j=0;j<liquid_thought;++j) tk_push_raw(&p,session_history_id(m,j));
                tk_push_raw(&p,SP.think_end);
                for (int j=answer;j<model_pos(m);++j) tk_push_raw(&p,session_history_id(m,j));
                model_reset(m);
            }
        }
        liquid_thought=-1;
        if (pending_end) turn_end(&p, tok);
        if (first) { chat_start(&p, tok, family, s.system, effort_msg); first = 0; }
        turn_start(&p, tok, "user");
        for (int i = 0; i < n_queued; i++) attach_image(vis, tok, &p, &im, queued[i]);
        n_queued = 0;
        tk_content(&p, tok, user);
        turn_end(&p, tok);
        assistant_start(&p, tok, family, thinking_on);
        if (g_lfm3 && thinking_on) liquid_thought=model_pos(m)+p.n;
        if (prompt_dump) {
            FILE *f = fopen_utf8(prompt_dump, "wb");
            if (!f) { cli_end(); return 1; }
            for (int i = 0; i < p.n; i++) fprintf(f, "%d%c", p.v[i], i + 1 < p.n ? ' ' : '\n');
            fclose(f);
            cli_end(); return 0;
        }
        out_write("\n", 1);
        cs.no_calls = 0;
        g_turn_user_text = user;
        g_turn_effort = s.effort;
        int stop = generate(m, &s, &p, &im, logits, thinking_on, &st, csp);
        g_turn_user_text = NULL;
        g_turn_effort = NULL;
        if (hc_precision>=0) {
            fprintf(stderr,"HC_EXECUTION policy=%s full_projections=%llu\n",hc_precision?"full":"default",
                    (unsigned long long)session_hc_projections(m));
            if (hc_precision && !session_hc_projections(m)) {
                fputs("No packed CPU hyperconnection projections executed\n",stderr);
                stop=GEN_FORWARD_ERROR;
            }
        }
        if (tuning.key && (stop<0 || !trial_confirm(m,&tuning))) {
            if (stop!=GEN_CANCELLED) auto_tune_cooldown(tuning.key,&tuning.choice);
            tuning.key=0;
        }
        int used = 0, rounds = 0;
        while (stop >= 0 && !gen_stopped() && csp && (stop == SP.im_end || (g_eom >= 0 && stop == g_eom)) && cs.ncalls > 0) {   /* run the tools, give the model their answers */
            if (++rounds > s.tool_max_calls + 2) {   /* calls that never run (not understood, or written anyway) */
                fprintf(stderr, GRAY "[stopped: the model keeps writing tool calls]" RESET "\n");
                break;
            }
            tool_round(&s, tools, &cs, &p, tok, &used, always);
            if (gen_stopped()) { stop = GEN_CANCELLED; break; }
            cli_delivery_report(m, &s, csp, stop);
            cs.no_calls = used >= s.tool_max_calls;   /* the model has to answer with what it has */
            assistant_start(&p, tok, family, thinking_on);
            out_write("\n", 1);
            g_turn_user_text = user;
            g_turn_effort = s.effort;
            stop = generate(m, &s, &p, &im, logits, thinking_on, &st, csp);
            g_turn_user_text = NULL;
            g_turn_effort = NULL;
        }
        if (gen_stopped() && stop != GEN_KV_IO_ERROR) stop = GEN_CANCELLED;
        cli_delivery_report(m, &s, csp, stop);
        cli_end();
        pending_end = stop == SP.im_end || (session_features(m).liquid_chat && stop==SP.eot) || (g_eom >= 0 && stop == g_eom) || stop == 0;
        if (stop < 0) {
            p.n = 0;
            for (int i = 0; i < im.n; i++) free(im.s[i].emb);
            im.n = 0;
            if (stop == GEN_CANCELLED) {
                discard_turn(m); first = 1;
                if (tools && !prompt) {
                    int rc = tools_system(m, &s, tools, state_path, effort_msg);
                    if (rc) { generation_error = rc == MODEL_KV_IO_ERROR; break; }
                    first = 0;
                }
            }
            if (stop == GEN_SS_ERROR || stop == GEN_SCORE_ERROR || stop == GEN_FORWARD_ERROR ||
                stop == GEN_KV_IO_ERROR) { generation_error = 1; break; }   /* restart with a fresh model, never continue corrupted state */
        }
        if (prompt) break;
    }
    if (vis) vision_free(vis);
    tools_free(tools);
    model_free(m);
    return generation_error;
}
