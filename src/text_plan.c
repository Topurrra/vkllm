#include "text_plan.h"

/* Shared accounting composition. Family-specific cost providers supply every
   graph and tokenizer byte count before this function is called. */
int text_plan_compute(const TextPlanInputs *inputs, TextPlanInfo *info) {
    if (!inputs || !info) return -1;
    *info = (TextPlanInfo){0};
    if (!inputs->family || !inputs->graph_bytes) return -1;
    if (inputs->heap_bytes > UINT64_MAX - inputs->graph_bytes ||
        inputs->heap_bytes + inputs->graph_bytes > UINT64_MAX - inputs->token_bytes)
        return -1;
    info->family = inputs->family;
    info->mapped = inputs->mapped_bytes;
    info->workspace = inputs->heap_bytes + inputs->graph_bytes + inputs->token_bytes;
    return 0;
}
