#include "text_plan.h"
#include "text_pack.h"
#include "nl_model.h"
#include "nl_token.h"
#include "dg_model.h"
#include "dg_math.h"
#include "diffusiongemma.h"
#include <stdio.h>

/* Directory-only planning. Never claim a bound for the mapped working set,
   tokenizer scratch, pool stacks, device allocations or OS overhead. */
int text_plan_info(const char *path, int context, TextPlanInfo *info, char *err, size_t cap) {
    if (!info) return -1;
    *info=(TextPlanInfo){0};
    TextPack *p=tp_open(path,0,err,cap);
    if (!p) return -1;
    int family=tp_family(p);
    uint64_t core=family==TP_LIGHTNING ? nl_memory_for_context(context) :
        (context>DG_CANVAS && context<=DG_CONTEXT ? dg_memory(context) : 0);
    if (!core) {
        snprintf(err,cap,"unsupported context for the selected architecture");
        tp_close(p);
        return -1;
    }
    info->family=family;
    info->mapped=tp_mapped(p);
    info->workspace=tp_heap(p)+core;
    if (family==TP_LIGHTNING)
        info->workspace+=(uint64_t)context*sizeof(int)+NL_TOKEN_VOCAB*sizeof(float);
    else
        info->workspace+=dg_canvas_workspace_bytes()+dg_math_workspace_bytes();
    tp_close(p);
    return 0;
}
