/* Synchronous BF16 projections for the fixed DiffusionGemma CPU graph.
   Call on the pool owner. Inputs, weights and output must be disjoint. */
#pragma once
#include <stdint.h>
#include <stddef.h>
int dg_linear(const uint16_t *w,const float *x,float *y,int rows,int out,int in);
int dg_soft_embed(const uint16_t *table,const uint16_t *previous,float *out);
size_t dg_math_workspace_bytes(void);
