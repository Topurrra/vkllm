/* Pure ranking for independent, fresh local CLI trials. */
#pragma once
#include "auto.h"

/* series[i] belongs to set->items[i]. The producer verifies identical prompt,
   model, sampling, context, output cap and admitted device, and marks valid
   only after a complete trial and checked realization. Hashes are ephemeral.
   The existing feasible baseline is index zero. Returns -1 for invalid input
   or invalid baseline, zero to stay with baseline, or the winner's index.
   Scores use seconds. reason points to static storage. */
int auto_tune_rank(const TuneSet *set, const TuneSeries *series,
                   AutoProfile profile, TuneScore *scores);
const char *auto_tune_objective(AutoProfile profile, int prompt_tokens, int output_tokens);
