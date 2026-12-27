#include "text_plan.h"
#include "text_pack.h"
#include "models/public/nl_text.h"
#include "nl_token.h"
#include "speculative/public/token_draft.h"
#include "dg_model.h"
#include "dg_math.h"
#include "diffusiongemma.h"
#include <stdio.h>

/* Directory-only planning. Never claim a bound for the mapped working set,
   tokenizer scratch, pool stacks, device allocations or OS overhead. This
   family adapter obtains graph-specific costs and gives the shared planner
   plain inputs. */
int text_plan_info(const char *path, int context, TextPlanInfo *info, char *err, size_t cap) {
    if (!info) return -1;
    *info = (TextPlanInfo){0};
    TextPack *pack = tp_open(path, 0, err, cap);
    if (!pack) return -1;
    const int family = tp_family(pack);
    uint64_t graph = family == TP_LIGHTNING ? nl_memory_for_context(context) :
        (context > DG_CANVAS && context <= DG_CONTEXT ? dg_memory(context) : 0);
    if (!graph) {
        if (err && cap) snprintf(err, cap, "unsupported context for the selected architecture");
        tp_close(pack);
        return -1;
    }
    uint64_t token_bytes = family == TP_LIGHTNING ?
        (2ull * (uint64_t)context * sizeof(int) +
         4ull * (uint64_t)NL_TOKEN_VOCAB * sizeof(float) +
         sizeof(TokenDraft) + nl_token_struct_bytes()) :
        (dg_canvas_workspace_bytes() + dg_math_workspace_bytes() +
         (uint64_t)context * (sizeof(int) + sizeof(uint32_t)));
    TextPlanInputs inputs = {
        family, tp_mapped(pack), tp_heap(pack), graph, token_bytes
    };
    const int rc = text_plan_compute(&inputs, info);
    tp_close(pack);
    return rc;
}
