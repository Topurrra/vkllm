/* Model autopilot (--auto): what this PC has, and the settings and models that suit it. */
#pragma once
#include <stdint.h>
#include <stdio.h>
#include "gpu.h"
#include "model.h"

/* The self-test (auto_selftest): how fast the GPU's and the CPU's q4 matrix-vector kernels read the same amount of weights. */
typedef struct { int ran; double gpu_gbs, cpu_gbs, ms; char err[120]; } AutoSelfTest;
typedef struct {
    uint64_t ram_total, ram_avail;
    int cores, threads;
    char cpu[96]; const char *isa;
    int has_gpu; GpuInfo gpu;
    int fake;            /* the PC was pretended (VKLLM_AUTO_HW / VKLLM_AUTO_FAKE) */
    AutoSelfTest st;     /* ran = 0: not run (or it failed: err says why) */
} Hardware;
/* Probes this PC. Test hook, read only here (so only by --auto and --pull): VKLLM_AUTO_HW="ram=40,free=30,gpu=integrated,vram=4,cores=8,coop=0"
   pretends to be another PC (ram, free and vram in GB; gpu = none | integrated | discrete; free defaults to ram, coop to 0 for
   integrated and 1 for discrete GPUs, threads to 2 x cores). An integrated GPU with vram=0 gets half the RAM as its memory. */
void hw_probe(Hardware *h, int gpu_device);
void hw_print(const Hardware *h, FILE *f);
/* GPU self-test, only for --auto and --dry-run. Wanted when the GPU is built-in without matrix units (what auto_plan would
   otherwise only guess about). VKLLM_AUTO_SELFTEST=0 never, =2 always (a debug way to see it on any GPU; the plan then ignores it
   unless the GPU is such a built-in one); a pretended PC (VKLLM_AUTO_HW) never, so tests stay deterministic. */
int  auto_selftest_wanted(const Hardware *h);
/* Reads about 120 MB of q4 weights per kernel, a warm-up and 3 timed passes each, medians, the CPU with pool_size() threads
   (so kernels_init and pool_init come first). About 100 ms. Fills h->st; auto_plan reads it. */
void auto_selftest(Hardware *h);

#define AUTO_MAX_ITEMS 16
typedef struct { char key[24]; char val[1100]; char why[240]; int is_str; } AutoItem;
typedef struct {
    const char *tier;
    AutoItem item[AUTO_MAX_ITEMS]; int n;
    char notes[8][420]; int nnotes;
} AutoPlan;
/* Settings for this PC. fi (may be NULL) tunes them to that model file; model_path tells where a draft model might lie beside it.
   draft_path (may be NULL or "") is the draft_model the user set: it is only read, for notes (it is never changed). */
void auto_plan(const Hardware *h, const ModelFileInfo *fi, const char *model_path, const char *draft_path, AutoPlan *p);
void auto_print_plan(const AutoPlan *p, FILE *f, const char *indent);
void auto_print_models(const Hardware *h, FILE *f);
/* The index of the .vklm file (of the names of one repo) that suits this PC. */
int  auto_pick_variant(const Hardware *h, const char *const *names, int n);
/* Does this PC's class of hardware gain from a DFlash2 draft model with the Qwen4 file? */
int  auto_wants_draft(const Hardware *h);
