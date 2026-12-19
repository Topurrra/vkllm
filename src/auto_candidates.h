#pragma once
#include "auto.h"

/* in holds the effective stock options with their original provenance.
   The first entry is always stock. An empty set cannot be tuned or reused. */
void auto_candidates(const Hardware *hw, const ModelMeta *meta, const AutoInputs *in,
                     TuneSet *set, FILE *explain);
