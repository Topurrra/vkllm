/* Versioned manual CPU text package. All views die with tp_close(). */
#pragma once
#include <stdint.h>
#include <stddef.h>

#define TP_NATIVE_VERSION 4u

typedef struct TextPack TextPack;
enum { TP_U8=1, TP_F8=2, TP_BF16=3, TP_F32=4 };
enum { TP_LIGHTNING=1, TP_DIFFUSION_GEMMA=2 };
typedef struct {
    const char *name;
    const uint8_t *data;
    uint64_t bytes;
    uint32_t dtype, ndim, shape[4];
} TextTensor;

TextPack *tp_open(const char *path, int verify_weights, char *err, size_t cap);
/* 1 recognized text package, 0 other format, -1 malformed recognized magic.
   native_out is 1 for VKLLM001 version 4 and 0 for legacy VKTXT001. */
int tp_probe(const char *path, int *family_out, int *native_out);
void tp_close(TextPack *p);
int tp_family(const TextPack *p);
int tp_is_cascade(const TextPack *p);
const char *tp_display_name(const TextPack *p);
const uint8_t *tp_tokenizer(const TextPack *p, size_t *size);
uint64_t tp_mapped(const TextPack *p);
uint64_t tp_heap(const TextPack *p);
int tp_complete(const TextPack *p);
/* Check the exact loaded bytes, including the tokenizer and conversion header. */
int tp_matches_sha256(const TextPack *p, uint64_t bytes, const uint8_t digest[32]);
/* Claim one exact tensor once. Use zeroes for unused dimensions. */
const TextTensor *tp_take(TextPack *p, const char *name, uint32_t dtype, unsigned ndim,
                          uint32_t a, uint32_t b, uint32_t c, uint32_t d);
