/* Model autopilot (--auto): what this PC has, and the settings and models that suit it. */
#pragma once
#include <stdint.h>
#include <stdio.h>
#include "gpu.h"
#include "model.h"

typedef struct {
    uint64_t ram_total, ram_avail;
    int cores, threads;
    char cpu[96]; const char *isa;
    int has_gpu; GpuInfo gpu;
} Hardware;
void hw_probe(Hardware *h, int gpu_device);
void hw_print(const Hardware *h, FILE *f);

typedef struct { char key[24]; char val[1100]; char why[200]; int is_str; } AutoItem;
typedef struct {
    const char *tier;
    AutoItem item[10]; int n;
    char notes[8][300]; int nnotes;
} AutoPlan;
/* Settings for this PC. fi (may be NULL) tunes them to that model file; model_path tells where a draft model might lie beside it. */
void auto_plan(const Hardware *h, const ModelFileInfo *fi, const char *model_path, AutoPlan *p);
void auto_print_plan(const AutoPlan *p, FILE *f, const char *indent);
void auto_print_models(const Hardware *h, FILE *f);
/* The index of the .vklm file (of the names of one repo) that suits this PC. */
int  auto_pick_variant(const Hardware *h, const char *const *names, int n);
/* Does this PC's class of hardware gain from a DFlash2 draft model with the Qwen4 file? */
int  auto_wants_draft(const Hardware *h);
