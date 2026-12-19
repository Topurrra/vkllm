/* DiffusionGemma text tokenizer. The caller owns the underlying mapped blob. */
#ifndef VKLLM_DG_TOKEN_H
#define VKLLM_DG_TOKEN_H

#include <stddef.h>
#include <stdint.h>

typedef struct DGToken DGToken;

DGToken *dg_token_open(const uint8_t *blob, size_t size, char *err, size_t cap);
void dg_token_close(DGToken *tok);
uint64_t dg_token_memory(const DGToken *tok);

/* raw=1 encodes UTF-8 without an automatic BOS. raw=0 renders one user turn
 * with thinking off. Return -1 for malformed input, unsupported tool/media
 * tokens, unsupported modes or insufficient output capacity. */
int dg_encode(DGToken *tok, const char *prompt, int raw, int *ids, int capacity);
int dg_prompt_allowed(int id);

/* Borrow decoded bytes. ByteFallback pieces can be NUL or incomplete UTF-8.
 * The caller handles safe rendering and stop IDs. NULL on invalid id. */
const uint8_t *dg_piece(const DGToken *tok, int id, int *len);

#endif
