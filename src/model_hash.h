#ifndef VKLLM_MODEL_HASH_H
#define VKLLM_MODEL_HASH_H

#include "platform.h"

/* Hash a live, immutable file mapping. A nonzero stop result cancels the read. */
int model_sha256(const MappedFile *mf, uint8_t out[32], int (*stop)(void *), void *user);

#endif
