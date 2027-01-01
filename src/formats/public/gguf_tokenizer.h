/* Read-only vocabulary storage and its GGUF construction contract.
   Encoding, normalization and model-specific chat remain in the tokenizer. */
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct {
    int n_vocab;            /* all tokens, including special ones */
    uint8_t **tok;          /* bytes of each token */
    uint16_t *tok_len;
    uint8_t *is_special;
    /* hash: token bytes -> id (regular and user-defined BPE pieces) */
    int32_t *vhash; uint32_t vhash_mask;
    /* hash: (left id, right id) -> merge rank */
    uint64_t *mkeys; int32_t *mrank; uint32_t mhash_mask;
    int byte_tok[256];      /* token id of every single byte */
    int ignore_merges;      /* a piece that is a whole token is used directly (Qwen4) */
    int nfc;                /* normalise text to Unicode NFC first (Qwen3.5) */
    int gg_qwen3;           /* raw GGUF Qwen3: NFC, letters without marks, one digit */
    int digits3;            /* MiniCPM5 rules: numbers in groups of up to 3 digits, marks are not letters */
    int gpt4o;              /* Inkling-2: GPT-4o style pre-tokenizer (case-aware words, numbers in groups of up to 3) */
    int gpt2;               /* GPT-2 regex (SmolLM, ...): case-sensitive contractions, optional space + letters / numbers / symbols */
    int llama3;             /* Llama-3 regex as one rule: like Qwen's but marks are not letters and numbers come in groups of up to 3 (no separate digit splitter) */
    int spm;                /* SentencePiece-style BPE (Llama 2, Mistral, TinyLlama): code points, a space stands for the vocabulary's "\u2581", <0xXX> byte tokens */
    int spm_prefix;         /* a dummy space in front of a text: 0 never, 1 always (Llama 2: a Prepend normalizer on every text), 2 unless the text starts with a space
                               (Mistral: Metaspace, and only for the first text of a prompt) */
    int fb[256]; int16_t *fbv; uint8_t fbtab[256];   /* spm: <0xXX> token of every byte; for every token the byte it stands for (-1: none) */
    int unk;
    int digits1;            /* every digit is its own piece (a Digits(individual_digits) pre-tokenizer in front of the regex: SmolLM) */
    int tekken;             /* Mistral Tekken v15: GPT-4o regex without contractions, right-aligned 3-digit groups, rank-ordered BPE */
    int n_user_defined;     /* literal input matches that still decode as ordinary output */
    int user_defined[2];    /* LFM2's user-defined BPE pieces */
} Tokenizer;

void tok_free(Tokenizer *t);
typedef enum {
    TOK_GGUF_BPE_LLAMA3,
    TOK_GGUF_BPE_QWEN3,
    TOK_GGUF_BPE_LFM2,
    TOK_GGUF_BPE_LFM3
} TokGgufBpeKind;
/* Checked GGUF Llama 3, dense Qwen3 or Liquid tables; caller owns *text until after tok_free.
   Byte extents exclude GGUF array headers. Returns requested heap bytes. */
int tok_load_gguf_bpe(Tokenizer *t, TokGgufBpeKind kind, uint8_t **text, uint64_t *owned,
                         const uint8_t *pieces, size_t piece_bytes,
                         const uint8_t *types, size_t type_bytes,
                         const uint8_t *pairs, size_t pair_bytes, uint32_t nm);
/* Strict canonical GGUF control lookup; never match an ordinary piece. */
int tok_gguf_llama3_special(const Tokenizer *t, const char *s);
