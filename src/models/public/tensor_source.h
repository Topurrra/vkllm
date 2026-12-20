#pragma once
#include "formats/public/vklm_format.h"

/* Borrowed, read-only model inputs for graph consumers such as vision. */
typedef struct Model Model;
int model_cfg(const Model *m, int key);
int model_tensor(const Model *m, const char *name, QMat *out);
