/* Roofline-calibrated Smart Auto LUT advisor & --auto-explain reporter (Phase L5).
   Preserves Smart Auto's 24-key tracked[] union (AUTO_MAX_ITEMS == 24) and the Phase 2 opt-in hold. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "auto.h"
#include "operations/public/lut_plan.h"

/* Scan validated ModelMeta tensors and return a bitmask of (1ull << t->type) for wire types < 64. */
uint64_t auto_lut_meta_wires(const ModelMeta *meta);

/* Build a roofline-calibrated LutPlan from Hardware, optional VKCAL1 AutoCalRecord, and ModelMeta. */
void auto_lut_from_hardware(const Hardware *hw, const AutoCalRecord *cal,
                            const ModelMeta *meta, int mode, int prec,
                            size_t scratch_budget, LutPlan *out);

/* Print concise roofline LUT routing explanation using a pre-captured wire_mask (lifetime-safe). */
void auto_lut_explain_wires(const Hardware *hw, const AutoCalRecord *cal,
                            uint64_t wire_mask, int mode, int prec, FILE *out);

/* Convenience wrapper calling auto_lut_meta_wires(meta) + auto_lut_explain_wires(...). */
void auto_lut_explain(const Hardware *hw, const AutoCalRecord *cal,
                      const ModelMeta *meta, int mode, int prec, FILE *out);
