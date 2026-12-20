#pragma once
#include <stdint.h>
#include <stddef.h>
#include "auto/public/text_plan_inputs.h"

typedef struct {
    uint64_t mapped, workspace;
    int family;
} TextPlanInfo;
int text_plan_compute(const TextPlanInputs *inputs, TextPlanInfo *info);
int text_plan_info(const char *path, int context, TextPlanInfo *info, char *err, size_t cap);
