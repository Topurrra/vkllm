/* Byte-level BPE tokenizer for the Qwen 3.5 / Qwen4 vocabulary (248k tokens). */
#pragma once
#include "formats/public/gguf_tokenizer.h"

/* Load from the tokenizer section of a .vklm file (memory block). Returns 0 on success. */
int tok_load(Tokenizer *t, const uint8_t *data, size_t size);
/* Token id of a special token such as "<|im_end|>", or -1. */
int tok_special(const Tokenizer *t, const char *s);
/* Encode UTF-8 text as plain data (special-token strings are NOT recognised).
   Appends to out (capacity cap). Returns number of tokens written, or -1 if cap is too small. */
int tok_encode(const Tokenizer *t, const char *text, size_t len, int *out, int cap);
/* SentencePiece-style tokenizers: like tok_encode, with the dummy space in front of the text: prefix 0 never, 1 always (a Prepend normalizer), 2 unless
   the text starts with a space (Metaspace); see Tokenizer.spm_prefix. */
int tok_encode_spm(const Tokenizer *t, const char *text, size_t len, int *out, int cap, int prefix);
/* Bytes of a token. */
const uint8_t *tok_bytes(const Tokenizer *t, int id, int *len);
/* Exact regular token id for raw bytes[0..len), or -1 if absent or special. */
int tok_piece_id(const Tokenizer *t, const uint8_t *bytes, int len);
