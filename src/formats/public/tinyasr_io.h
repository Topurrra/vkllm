#pragma once
/* Pure formats module for native C23 TinyASR (.tzf/.tzf.gz, silero_vad.onnx[.gz],
 * tinylid.bin[.gz], tinypar.tpar[.gz]). Depends only on core (platform.h, model_hash.h). */

#include "platform.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t   *data;
    size_t     size;
    MappedFile mf;
    int        is_mapped;
} TasrBlob;

/* IEEE-754 half-precision (binary16) to binary32. */
float tasr_f16_to_f32(uint16_t h);

/* Zero-dependency RFC 1951/1952 gzip/DEFLATE decompressor with CRC-32 and ISIZE verification.
 * Returns 0 on success (caller frees *out), -1 on corrupt/oversized input. */
int tasr_gzip_inflate(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len,
                      size_t max_out, char *err, size_t cap);

/* Open a raw or .gz file. Uncompressed files use zero-copy mmap. Compressed .gz files >= cache_min_bytes
 * are inflated atomically into VKLLM's SHA-256 sidecar cache and mmap'd read-only (+0 private RAM on reload);
 * smaller .gz files are inflated directly into heap memory. Returns 0 on success, -1 on error. */
int tasr_blob_open(const char *path, size_t cache_min_bytes, TasrBlob *out, char *err, size_t cap);
void tasr_blob_close(TasrBlob *b);

/* Lightweight probe: returns 1 if path is a recognized TZF1..TZF7 file (raw or gzipped), 0 otherwise. */
int tasr_peek_tzf_file(const char *path);

/* -------------------------------------------------------------------------
 * Minimal ONNX protobuf tensor extractor (Silero VAD v5/v6)
 * ------------------------------------------------------------------------- */
typedef struct {
    char  *name;
    float *data;
    size_t count;
} TasrOnnxTensor;

typedef struct {
    TasrOnnxTensor *items;
    size_t          count;
    size_t          cap;
} TasrOnnxGraph;

int tasr_onnx_parse(const uint8_t *buf, size_t len, TasrOnnxGraph *out, char *err, size_t cap);
const TasrOnnxTensor *tasr_onnx_find(const TasrOnnxGraph *g, const char *name);
void tasr_onnx_free(TasrOnnxGraph *g);

/* -------------------------------------------------------------------------
 * TZF1..TZF7 binary model directory parser (Zipformer2 & Zapformer v10)
 * ------------------------------------------------------------------------- */
typedef struct {
    char   *key;
    int32_t val;
} TasrTzfCfg;

typedef struct {
    char *key;
    char *val;
} TasrTzfText;

typedef struct {
    char    *name;
    int      is_int;      /* 0 = F32, 1 = quantized Int (4-bit or 8-bit) */
    uint8_t  ndims;
    size_t   dims[8];
    size_t   numel;
    /* F32 payload (when !is_int) */
    size_t   f32_off;
    size_t   f32_len;
    /* Quantized payload (when is_int) */
    uint8_t  bits;        /* 4 or 8 */
    size_t   group;       /* weights per scale group */
    size_t   row_padded;  /* padded row length (multiple of group) */
    uint8_t  scale_type;  /* 0 = f32, 1 = f16 */
    size_t   raw_off;
    size_t   raw_len;
    size_t   scale_off;
    size_t   scale_len;
} TasrTzfTensor;

typedef struct {
    int            version;   /* 1..7 */
    const uint8_t *base;
    size_t         size;
    TasrTzfCfg    *cfg;
    size_t         n_cfg;
    TasrTzfText   *text;
    size_t         n_text;
    TasrTzfTensor *tensors;
    size_t         n_tensors;
    char         **pieces;
    size_t         n_pieces;
} TasrTzfFile;

int tasr_tzf_parse(const uint8_t *buf, size_t len, TasrTzfFile *out, char *err, size_t cap);
void tasr_tzf_free(TasrTzfFile *f);
int tasr_tzf_cfg_get(const TasrTzfFile *f, const char *key, int32_t *out);
int32_t tasr_tzf_cfg_or(const TasrTzfFile *f, const char *key, int32_t def);
const char *tasr_tzf_text_get(const TasrTzfFile *f, const char *key);
const TasrTzfTensor *tasr_tzf_find(const TasrTzfFile *f, const char *name);
/* Unpack tensor (F32 or Int) into freshly allocated f32 buffer (rows * k, padding dropped). */
int tasr_tzf_tensor_f32(const TasrTzfFile *f, const TasrTzfTensor *t, float **out, size_t *out_n);
/* Unpack quantized tensor scales into freshly allocated f32 array. */
int tasr_tzf_tensor_scales(const TasrTzfFile *f, const TasrTzfTensor *t, float **out, size_t *out_n);
/* Read single quantized weight code (-8..7 for 4-bit, -128..127 for 8-bit) at (r, c). */
int8_t tasr_tzf_int_code(const TasrTzfFile *f, const TasrTzfTensor *t, size_t r, size_t c);

/* -------------------------------------------------------------------------
 * TPAR4 binary directory parser (tinypar.tpar)
 * ------------------------------------------------------------------------- */
typedef struct {
    char  *name;
    int    is_q4;
    size_t numel;
    size_t n_packed;
    size_t n_scales;
    size_t data_off;
    size_t n_bytes;
} TasrTparTensor;

typedef struct {
    const uint8_t  *base;
    size_t          size;
    char          **langs;
    size_t          n_langs;
    float           tau_pp;
    float           tau_nl;
    TasrTparTensor *tensors;
    size_t          n_tensors;
} TasrTparFile;

int tasr_tpar_parse(const uint8_t *buf, size_t len, TasrTparFile *out, char *err, size_t cap);
void tasr_tpar_free(TasrTparFile *f);
const TasrTparTensor *tasr_tpar_find(const TasrTparFile *f, const char *name);

/* -------------------------------------------------------------------------
 * Bounds-checked sequential binary reader (tinylid.bin)
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
} TasrBinReader;

const uint8_t *tasr_br_take(TasrBinReader *r, size_t n);
int tasr_br_u8(TasrBinReader *r, uint8_t *out);
int tasr_br_u16(TasrBinReader *r, uint16_t *out);
int tasr_br_u32(TasrBinReader *r, uint32_t *out);
int tasr_br_f32s(TasrBinReader *r, float *dst, size_t n);
