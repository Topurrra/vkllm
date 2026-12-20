#ifndef VKLLM_EXPERT_PROFILE_H
#define VKLLM_EXPERT_PROFILE_H

#include "core/public/profile_phase.h"
#include <stdint.h>

typedef struct ExpertProfile ExpertProfile;
/* Return -1 when residency is unknown, 0 when absent, 1 when resident. */
typedef int (*ExpertProfileResidencyFn)(void *ctx, int layer, int expert);

ExpertProfile *expert_profile_open(int layers, int experts, int topk);
void expert_profile_record(ExpertProfile *p, enum ModelProfPhase phase,
                           int layer, int rows, const int *topi,
                           uint64_t pair_bytes,
                           ExpertProfileResidencyFn residency, void *residency_ctx);
/* Opt-in predictive diagnostics: caller enables before recording. */
int expert_profile_prediction_enable(ExpertProfile *p);
void expert_profile_print(const ExpertProfile *p);
void expert_profile_close(ExpertProfile *p);

#endif
