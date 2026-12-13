/* Byte-level BPE tokenizer for the Qwen 3.5 / Qwen4 vocabulary (248k tokens). */
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct {
    int n_vocab;            /* all tokens, including special ones */
    uint8_t **tok;          /* bytes of each token */
    uint16_t *tok_len;
    uint8_t *is_special;
    /* hash: token bytes -> id (regular tokens only) */
    int32_t *vhash; uint32_t vhash_mask;
    /* hash: (left id, right id) -> merge rank */
    uint64_t *mkeys; int32_t *mrank; uint32_t mhash_mask;
    int byte_tok[256];      /* token id of every single byte */
    int ignore_merges;      /* a piece that is a whole token is used directly (Qwen4) */
    int nfc;                /* normalise text to Unicode NFC first (Qwen3.5) */
    int digits3;            /* MiniCPM5 rules: numbers in groups of up to 3 digits, marks are not letters */
    int gpt4o;              /* Inkling-2: GPT-4o style pre-tokenizer (case-aware words, numbers in groups of up to 3) */
} Tokenizer;

/* Load from the tokenizer section of a .vklm file (memory block). Returns 0 on success. */
int tok_load(Tokenizer *t, const uint8_t *data, size_t size);
void tok_free(Tokenizer *t);
/* Token id of a special token such as "<|im_end|>", or -1. */
int tok_special(const Tokenizer *t, const char *s);
/* Encode UTF-8 text as plain data (special-token strings are NOT recognised).
   Appends to out (capacity cap). Returns number of tokens written, or -1 if cap is too small. */
int tok_encode(const Tokenizer *t, const char *text, size_t len, int *out, int cap);
/* Bytes of a token. */
const uint8_t *tok_bytes(const Tokenizer *t, int id, int *len);
