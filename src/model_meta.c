#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif
#include "model_meta.h"
#include "platform.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* On-disk records are little-endian and use these fixed layouts (v1 and v2).
   Fail the build on a packing mismatch, rather than silently misreading bytes. */
_Static_assert(sizeof(VkllmHeader) == 560 && offsetof(VkllmHeader, layer_types) == 304, "incompatible header layout");
_Static_assert(sizeof(VkllmTensor) == 152 && offsetof(VkllmTensor, offset) == 136, "incompatible tensor layout");
enum { META_MAX_TENSORS = 100000 };
struct ModelMeta {
    VkllmHeader h;
    VkllmTensor *tensor;
    const VkllmTensor **index; /* sorted by name after the range-union calculation */
    ModelFileInfo info;
    uint64_t storage;
};

static int in_file(uint64_t off, uint64_t n, uint64_t size) {
    return off <= size && n <= size - off;
}
/* Both ends have already been bounded by the same file size. */
static int overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return n && m && a < b + m && b < a + n;
}
static int add_bytes(uint64_t *sum, uint64_t n) {
    if (n > UINT64_MAX - *sum) return 0;
    *sum += n;
    return 1;
}
static int same_file_size(FILE *f, uint64_t *size) {
    if (fseek64(f, 0, SEEK_END)) return 0;
#ifdef _WIN32
    long long n = _ftelli64(f);
#else
    off_t n = ftello(f);
#endif
    if (n < 0) return 0;
    *size = (uint64_t)n;
    return 1;
}

static int cmp_region(const void *a, const void *b) {
    const VkllmTensor *x = *(const VkllmTensor *const *)a;
    const VkllmTensor *y = *(const VkllmTensor *const *)b;
    if (x->offset != y->offset) return x->offset < y->offset ? -1 : 1;
    return x->nbytes < y->nbytes ? -1 : x->nbytes > y->nbytes;
}
static int cmp_name(const void *a, const void *b) {
    return strcmp((*(const VkllmTensor *const *)a)->name, (*(const VkllmTensor *const *)b)->name);
}

/* Format names are NUL terminated UTF-8. Accept non-ASCII names without
   treating locale-dependent bytes or trailing field padding as identifiers. */
static int valid_name(const char field[96]) {
    const unsigned char *p = (const unsigned char *)field;
    const unsigned char *end = (const unsigned char *)memchr(p, 0, 96);
    if (!end || end == p) return 0;
    while (p != end) {
        unsigned c = *p++;
        if (c < 0x80) { if (c < 0x20 || c == 0x7f) return 0; continue; }
        unsigned len = c <= 0xdf ? 1 : c <= 0xef ? 2 : 3;
        if (c < 0xc2 || c > 0xf4 || (size_t)(end - p) < len ||
            (c == 0xe0 && *p < 0xa0) || (c == 0xed && *p >= 0xa0) ||
            (c == 0xf0 && *p < 0x90) || (c == 0xf4 && *p >= 0x90)) return 0;
        while (len--) if ((*p++ & 0xc0u) != 0x80u) return 0;
    }
    return 1;
}

static int valid_shape(const VkllmTensor *t) {
    if (t->ndim > 4) return 0;
    /* A scalar has one raw value, not a made-up vector width. It cannot be
       consumed as a quantized matrix. Keep its original rank in the API. */
    if (!t->ndim)
        return (t->type == WT_I64 && t->nbytes == 8) ||
               (t->type == WT_F32 && t->nbytes == 4) || (t->type == WT_F16 && t->nbytes == 2);
    uint64_t rows = 1, cols = t->shape[t->ndim - 1];
    if (!cols || cols > INT_MAX) return 0;
#if SIZE_MAX <= UINT32_MAX
    if (cols > SIZE_MAX / 8) return 0;
#endif
    for (uint32_t j = 0; j + 1 < t->ndim; ++j) {
        if (!t->shape[j] || t->shape[j] > (uint64_t)INT64_MAX / rows) return 0;
        rows *= t->shape[j];
    }
    if (t->type != WT_F32 && t->type != WT_F16 && t->type != WT_I64 && cols % QBLOCK) return 0;
    if ((t->type == WT_Q3 || t->type == WT_Q2A) && cols % (8 * QBLOCK)) return 0;
    uint64_t rb = qmat_row_bytes((int)t->type, (int)cols);
    return rb && rb <= UINT64_MAX / rows && t->nbytes == rows * rb;
}

static int summarize(ModelFileInfo *i, const VkllmTensor *t) {
    const char *s = t->name;
    if (!strncmp(s, "mtp.", 4)) i->has_mtp = 1;
    if (!strcmp(s, "jev.proj.weight")) i->has_jev = 1;
    if (strstr(s, ".mlp.experts.")) return add_bytes(&i->expert_bytes, t->nbytes);
    if (strstr(s, ".ple.engram")) return add_bytes(&i->engram_bytes, t->nbytes);
    if (!strncmp(s, "visual.", 7)) { i->has_vision = 1; return 1; }
    return add_bytes(&i->dense_bytes, t->nbytes) &&
           (strncmp(s, "layers.", 7) || add_bytes(&i->gpu_dense_bytes, t->nbytes));
}

void model_meta_free(ModelMeta *m) {
    if (m) { free(m->index); free(m->tensor); free(m); }
}

ModelMetaStatus model_meta_open(const char *path, ModelMeta **out, char *err, size_t errcap) {
    const uint16_t one = 1;
    FILE *f = NULL;
    ModelMeta *m = NULL;
    VkllmHeader h;
    uint64_t extent, dbytes, covered_end = 0;
    ModelMetaStatus status = MODEL_META_OK;
    const char *msg = "";
    if (out) *out = NULL;
#define FAIL(code, why) do { status = (code); msg = (why); goto done; } while (0)
    if (!out || !path || !*path) FAIL(MODEL_META_ARGUMENT, "missing path or output slot");
    if (*(const unsigned char *)&one != 1) FAIL(MODEL_META_UNSUPPORTED, "little-endian file on unsupported host");
    errno = 0;
    f = fopen_utf8(path, "rb");
    if (!f) {
        if (errno == ENOENT || errno == ENOTDIR) FAIL(MODEL_META_ABSENT, "model file not found");
        FAIL(MODEL_META_IO, "cannot open model file");
    }
    /* Disable read-ahead: don't pull in weights next to either metadata range. */
    if (setvbuf(f, NULL, _IONBF, 0) || !same_file_size(f, &extent) || fseek64(f, 0, SEEK_SET))
        FAIL(MODEL_META_IO, "cannot determine model file extent");
    if (fread(h.magic, 1, sizeof h.magic, f) != sizeof h.magic)
        FAIL(ferror(f) ? MODEL_META_IO : MODEL_META_MALFORMED, "short model signature");
    if (memcmp(h.magic, VKLLM_MAGIC, 8) && memcmp(h.magic, Q4PC_MAGIC, 8))
        FAIL(MODEL_META_UNSUPPORTED, "unrecognized model signature");
    if (fread((char *)&h + 8, 1, sizeof h - 8, f) != sizeof h - 8)
        FAIL(ferror(f) ? MODEL_META_IO : MODEL_META_MALFORMED, "short model header");
    if (h.version < 1 || h.version > VKLLM_VERSION) FAIL(MODEL_META_UNSUPPORTED, "unsupported model version");
    if (!h.n_tensors) FAIL(MODEL_META_MALFORMED, "empty tensor directory");
    if (h.n_tensors > META_MAX_TENSORS) FAIL(MODEL_META_UNSUPPORTED, "tensor directory exceeds reader limit");
    dbytes = (uint64_t)h.n_tensors * sizeof(VkllmTensor);
    if (h.dir_offset < sizeof h || !in_file(h.dir_offset, dbytes, extent) ||
        h.tok_offset < sizeof h || h.tok_size < 12 || !in_file(h.tok_offset, h.tok_size, extent) ||
        overlaps(h.dir_offset, dbytes, h.tok_offset, h.tok_size))
        FAIL(MODEL_META_MALFORMED, "invalid tokenizer or directory extent");
    if (h.cfg[C_FAMILY] < FAMILY_QWEN4 || h.cfg[C_FAMILY] > FAMILY_LLAMA)
        FAIL(MODEL_META_UNSUPPORTED, "unsupported model family");
    if (h.cfg[C_LAYERS] < 1 || (size_t)h.cfg[C_LAYERS] > sizeof h.layer_types ||
        h.cfg[C_HIDDEN] <= 0 || h.cfg[C_VOCAB] <= 0 || h.cfg[C_HEADS] <= 0 ||
        h.cfg[C_KV_HEADS] <= 0 || h.cfg[C_HEAD_DIM] <= 0 || h.cfg[C_EXPERTS] < 0 ||
        h.cfg[C_TOPK] < 0 || h.cfg[C_TOPK] > h.cfg[C_EXPERTS] ||
        (h.cfg[C_EXPERTS] > 0 && h.cfg[C_TOPK] == 0) ||
        !isfinite(h.rms_eps) || h.rms_eps < 0 || !isfinite(h.rope_theta) || h.rope_theta < 0)
        FAIL(MODEL_META_MALFORMED, "invalid planning dimensions or constants");
    for (int l = 0; l < h.cfg[C_LAYERS]; ++l)
        if (h.layer_types[l] > 2) FAIL(MODEL_META_UNSUPPORTED, "unknown layer type");

    m = (ModelMeta *)calloc(1, sizeof *m);
    if (!m) FAIL(MODEL_META_NOMEM, "no memory for model metadata");
    m->h = h;
    m->tensor = (VkllmTensor *)malloc((size_t)dbytes);
    m->index = (const VkllmTensor **)malloc(h.n_tensors * sizeof *m->index);
    if (!m->tensor || !m->index) FAIL(MODEL_META_NOMEM, "no memory for model directory");
    if (fseek64(f, (long long)h.dir_offset, SEEK_SET)) FAIL(MODEL_META_IO, "cannot seek to model directory");
    if (fread(m->tensor, sizeof *m->tensor, h.n_tensors, f) != h.n_tensors)
        FAIL(ferror(f) ? MODEL_META_IO : MODEL_META_MALFORMED, "incomplete model directory");
    m->info.file_bytes = extent;
    m->info.family = h.cfg[C_FAMILY]; m->info.layers = h.cfg[C_LAYERS]; m->info.hidden = h.cfg[C_HIDDEN];
    m->info.experts = h.cfg[C_EXPERTS]; m->info.topk = h.cfg[C_TOPK];
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        const VkllmTensor *t = &m->tensor[i];
        if (!valid_name(t->name)) FAIL(MODEL_META_MALFORMED, "invalid tensor name");
        if (t->type > WT_KF4) FAIL(MODEL_META_UNSUPPORTED, "unknown tensor encoding");
        if (!valid_shape(t) || t->offset < sizeof h || !in_file(t->offset, t->nbytes, extent) ||
            overlaps(t->offset, t->nbytes, h.dir_offset, dbytes) ||
            overlaps(t->offset, t->nbytes, h.tok_offset, h.tok_size))
            FAIL(MODEL_META_MALFORMED, "invalid tensor shape, byte size or range");
        if (!summarize(&m->info, t)) FAIL(MODEL_META_MALFORMED, "logical category byte count overflow");
        m->index[i] = t;
    }
    /* Ranges are independently validated. Distinct named views of shared
       storage are legal: count their union, not one payload per name. */
    qsort(m->index, h.n_tensors, sizeof *m->index, cmp_region);
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        const VkllmTensor *t = m->index[i];
        uint64_t end = t->offset + t->nbytes, start = t->offset > covered_end ? t->offset : covered_end;
        if (end > start) {
            if (!add_bytes(&m->storage, end - start)) FAIL(MODEL_META_MALFORMED, "storage byte count overflow");
            covered_end = end;
        }
    }
    qsort(m->index, h.n_tensors, sizeof *m->index, cmp_name);
    for (uint32_t i = 1; i < h.n_tensors; ++i)
        if (!strcmp(m->index[i-1]->name, m->index[i]->name)) FAIL(MODEL_META_MALFORMED, "duplicate tensor name");
done:
    if (f && fclose(f) && status == MODEL_META_OK) { status = MODEL_META_IO; msg = "model file close failed"; }
    if (status == MODEL_META_OK) *out = m;
    else model_meta_free(m);
    if (err && errcap) snprintf(err, errcap, "%s", msg);
    return status;
#undef FAIL
}

const VkllmHeader *model_meta_header(const ModelMeta *m) { return m ? &m->h : NULL; }
const ModelFileInfo *model_meta_info(const ModelMeta *m) { return m ? &m->info : NULL; }
uint64_t model_meta_storage_bytes(const ModelMeta *m) { return m ? m->storage : 0; }
const VkllmTensor *model_meta_tensor(const ModelMeta *m, uint32_t i) {
    return m && i < m->h.n_tensors ? &m->tensor[i] : NULL;
}
const VkllmTensor *model_meta_find(const ModelMeta *m, const char *name) {
    if (!m || !name) return NULL;
    uint32_t lo = 0, hi = m->h.n_tensors;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int c = strcmp(name, m->index[mid]->name);
        if (!c) return m->index[mid];
        if (c < 0) hi = mid; else lo = mid + 1;
    }
    return NULL;
}
