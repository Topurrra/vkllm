#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint64_t mapped, workspace;
    int family;
} TextPlanInfo;
int text_plan_info(const char *path, int context, TextPlanInfo *info, char *err, size_t cap);
