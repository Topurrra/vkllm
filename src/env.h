/* Environment variables: VKLLM_<name>, or the old QWEN4PC_<name> (from before the project was renamed). */
#pragma once
#include <stdio.h>
#include <stdlib.h>
static inline const char *env_get(const char *name) {
    char b[96];
    snprintf(b, sizeof b, "VKLLM_%s", name);
    const char *v = getenv(b);
    if (!v) { snprintf(b, sizeof b, "QWEN4PC_%s", name); v = getenv(b); }
    return v;
}
