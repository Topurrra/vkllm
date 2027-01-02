#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif
#include "model_meta.h"
#include "package_identity.h"
#include "platform.h"
#include "core/public/exl3_trellis.h"
#include "cJSON.h"
#include <ctype.h>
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
    ModelGgufInfo gguf;
    MappedFile mapping;
    ModelGgufTensor *gg_tensor;
    Tokenizer gg_tok;
    uint8_t *gg_text;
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
    if ((t->type == WT_Q3 || t->type == WT_Q2A || t->type == WT_EXL3) && cols % (8 * QBLOCK)) return 0;
    if (weight_is_rp((int)t->type) && (cols < 8 * QBLOCK || cols % (8 * QBLOCK) || rows < 4 || rows % 4)) return 0;
    if (t->type == WT_Q8A64 && t->ndim != 2) return 0;
    if (t->type == WT_EXL3) {
        if (!rows || (rows % 128) != 0 || (t->nbytes % rows) != 0) return 0;
        return exl3_k2_from_row_bytes((size_t)(t->nbytes / rows), (int)cols) > 0;
    }
    uint64_t rb = weight_row_bytes((int)t->type, (int)cols);
    return rb && rb <= UINT64_MAX / rows && t->nbytes == rows * rb;
}

static int summarize(ModelFileInfo *i, const VkllmTensor *t) {
    const char *s = t->name;
    if (!strncmp(s, "mtp.", 4)) i->has_mtp = 1;
    if (!strcmp(s, "jev.proj.weight")) i->has_jev = 1;
    if (strstr(s, ".mlp.experts.") || !strncmp(s, "moe.", 4)) return add_bytes(&i->expert_bytes, t->nbytes);
    if (strstr(s, ".ple.engram")) return add_bytes(&i->engram_bytes, t->nbytes);
    if (!strncmp(s, "visual.", 7)) { i->has_vision = 1; return 1; }
    return add_bytes(&i->dense_bytes, t->nbytes) &&
           (strncmp(s, "layers.", 7) || add_bytes(&i->gpu_dense_bytes, t->nbytes));
}

void model_meta_free(ModelMeta *m) {
    if (m) {
        if (m->mapping.base) {
            tok_free(&m->gg_tok);
            free(m->gg_text); free(m->gg_tensor);
            unmap_file(&m->mapping);
        }
        free(m->index); free(m->tensor); free(m);
    }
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
    size_t prefix=fread(&h,1,PACKAGE_PREFIX,f);
    if (ferror(f)) FAIL(MODEL_META_IO, "cannot read model identity");
    PackageIdentity id=package_header(&h,prefix);
    if (id.status==PKG_INVALID) FAIL(MODEL_META_MALFORMED,id.hint);
    if (id.status!=PKG_RECOGNIZED || id.kind!=PKG_CLASSIC)
        FAIL(MODEL_META_UNSUPPORTED,id.hint);
    if (fread((char *)&h + prefix, 1, sizeof h - prefix, f) != sizeof h - prefix)
        FAIL(ferror(f) ? MODEL_META_IO : MODEL_META_MALFORMED, "short model header");
    if (h.version < 1 || h.version > VKLLM_VERSION) FAIL(MODEL_META_UNSUPPORTED, "unsupported model version");
    if (!h.n_tensors) FAIL(MODEL_META_MALFORMED, "empty tensor directory");
    if (h.n_tensors > META_MAX_TENSORS) FAIL(MODEL_META_UNSUPPORTED, "tensor directory exceeds reader limit");
    dbytes = (uint64_t)h.n_tensors * sizeof(VkllmTensor);
    if (h.dir_offset < sizeof h || !in_file(h.dir_offset, dbytes, extent) ||
        h.tok_offset < sizeof h || h.tok_size < 12 || !in_file(h.tok_offset, h.tok_size, extent) ||
        overlaps(h.dir_offset, dbytes, h.tok_offset, h.tok_size))
        FAIL(MODEL_META_MALFORMED, "invalid tokenizer or directory extent");
    if (h.cfg[C_FAMILY] < FAMILY_QWEN4 || h.cfg[C_FAMILY] > FAMILY_NEMOCHONK)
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
    int affine64=0, other_encoding=0;
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        const VkllmTensor *t = &m->tensor[i];
        affine64 |= t->type == WT_Q8A64;
        other_encoding |= t->type != WT_Q8A64 && t->type != WT_F32 && t->type != WT_I64;
        if (!valid_name(t->name)) FAIL(MODEL_META_MALFORMED, "invalid tensor name");
        if (t->type > WT_MXFP4 && !weight_is_rp((int)t->type)) FAIL(MODEL_META_UNSUPPORTED, "unknown tensor encoding");
        if (!valid_shape(t) || t->offset < sizeof h || !in_file(t->offset, t->nbytes, extent) ||
            overlaps(t->offset, t->nbytes, h.dir_offset, dbytes) ||
            overlaps(t->offset, t->nbytes, h.tok_offset, h.tok_size))
            FAIL(MODEL_META_MALFORMED, "invalid tensor shape, byte size or range");
        if (!summarize(&m->info, t)) FAIL(MODEL_META_MALFORMED, "logical category byte count overflow");
        m->index[i] = t;
    }
    if (affine64 && (other_encoding || h.cfg[C_FAMILY]!=FAMILY_QWEN35 ||
        h.cfg[C_EXPERTS] || h.cfg[C_V_DEPTH] || memcmp(h.magic,VKLLM_MAGIC,8)))
        FAIL(MODEL_META_UNSUPPORTED, "affine64 requires a pure dense Qwen3.5 text package");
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


/* The direct reader is deliberately not a general GGUF importer. Validate
   the retained object once; native-only metadata clients cannot opt in by
   accident. Every offset below is bounded before a pointer is formed. */
enum { GG_U8=0, GG_I8, GG_U16, GG_I16, GG_U32, GG_I32, GG_F32, GG_BOOL,
       GG_STRING, GG_ARRAY, GG_U64, GG_I64, GG_F64 };
enum { GG_T_F32=0, GG_T_F16=1, GG_T_Q4_0=2, GG_T_Q4_1=3, GG_T_Q5_0=6, GG_T_Q5_1=7,
       GG_T_Q8_0=8, GG_T_Q2_K=10, GG_T_Q3_K=11, GG_T_Q4_K=12, GG_T_Q5_K=13, GG_T_Q6_K=14,
       GG_T_IQ2_XXS=16, GG_T_IQ2_XS=17, GG_T_IQ3_XXS=18, GG_T_IQ1_S=19, GG_T_IQ4_NL=20,
       GG_T_IQ3_S=21, GG_T_IQ2_S=22, GG_T_IQ4_XS=23, GG_T_IQ1_M=29, GG_T_BF16=30,
       GG_T_TQ1_0=34, GG_T_TQ2_0=35, GG_T_I2_S=36, GG_T_MXFP4=39, GG_T_NVFP4=40 };

/* Q4_K, Q6_K and MXFP4 retain their native block layout inside the mapping. */
enum { GG_META_CAP=64u<<20, GG_KEYS_CAP=4096, GG_TENSORS_CAP=8192, GG_VOCAB=128256 };
#define GG_MAPPING_CAP (UINT64_C(64)<<30)
#define GG_CONVERT_CAP (UINT64_C(48)<<30)
typedef struct { const uint8_t *p,*end; } GgRead;
typedef struct {
    char key[128];
    const uint8_t *data;
    size_t bytes;
    uint64_t count;
    uint32_t type, elem;
} GgKey;

static const uint8_t *gg_take(GgRead *r, size_t n) {
    if (n>(size_t)(r->end-r->p)) return NULL;
    const uint8_t *p=r->p;r->p+=n;return p;
}
static uint64_t gg_le(const uint8_t *p, unsigned n) {
    uint64_t v=0;
    for (unsigned i=0;i<n;++i) v|=(uint64_t)p[i]<<(8*i);
    return v;
}
static int gg_num(GgRead *r, unsigned n, uint64_t *out) {
    const uint8_t *p=gg_take(r,n);
    if (!p) return 0;
    *out=gg_le(p,n);
    return 1;
}
static const uint8_t *gg_string(GgRead *r, size_t cap, size_t *len) {
    uint64_t n;
    if (!gg_num(r,8,&n) || n>cap) return NULL;
    *len=(size_t)n;
    return gg_take(r,*len);
}
static int gg_val(GgRead *r, unsigned type, GgKey *v) {
    static const unsigned widths[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type>GG_F64) return 0;
    v->type=type;
    if (type==GG_STRING) {
        v->data=gg_string(r,GG_META_CAP,&v->bytes);
        return v->data!=NULL;
    }
    if (type==GG_ARRAY) {
        uint64_t elem,n;
        if (!gg_num(r,4,&elem) || elem>GG_F64 || elem==GG_ARRAY ||
            !gg_num(r,8,&n) || n>524288) return 0;
        v->data=r->p;v->elem=(uint32_t)elem;v->count=n;
        if (elem==GG_STRING) {
            for (uint64_t i=0;i<n;++i) {
                size_t len;
                if (!gg_string(r,1u<<20,&len)) return 0;
            }
        } else {
            const uint8_t *p=gg_take(r,(size_t)n*widths[elem]);
            if (!p) return 0;
            if (elem==GG_BOOL) for (uint64_t i=0;i<n;++i) if (p[i]>1) return 0;
        }
        v->bytes=(size_t)(r->p-v->data);return 1;
    }
    v->bytes=widths[type];
    v->data=gg_take(r,v->bytes);
    return v->data && (type!=GG_BOOL || v->data[0]<2);
}
static int gg_name(char *dst, size_t cap, const uint8_t *src, size_t len) {
    if (!src || !len || len>=cap) return 0;
    for (size_t i=0;i<len;++i) {
        unsigned b=src[i];
        if (!((b>='a' && b<='z')||(b>='A' && b<='Z')||(b>='0' && b<='9')||b=='.'||b=='_'||b=='-')) return 0;
    }
    memcpy(dst,src,len);dst[len]=0;return 1;
}
static int gg_key_cmp(const void *a, const void *b) {
    return strcmp(((const GgKey *)a)->key,((const GgKey *)b)->key);
}
static const GgKey *gg_find(const GgKey *k, uint32_t n, const char *s) {
    uint32_t lo=0, hi=n;
    while (lo<hi) {
        uint32_t mid=lo+(hi-lo)/2;
        int c=strcmp(s,k[mid].key);
        if (!c) return &k[mid];
        if (c<0) hi=mid;else lo=mid+1;
    }
    return NULL;
}
static int gg_match(const GgKey *k, const char *str) {
    size_t n=strlen(str);
    return k && k->type==GG_STRING && k->bytes==n && !memcmp(k->data,str,n);
}
static int gg_str_has(const GgKey *k, const char *sub) {
    if (!k || k->type!=GG_STRING || !sub) return 0;
    size_t n=strlen(sub);
    if (!n || n>k->bytes) return 0;
    for (size_t i=0;i+n<=k->bytes;++i)
        if (!memcmp(k->data+i,sub,n)) return 1;
    return 0;
}
static int gg_uint(const GgKey *k, unsigned min, unsigned max, int *out) {
    if (!k || (k->type!=GG_U32 && k->type!=GG_I32)) return 0;
    uint32_t v=(uint32_t)gg_le(k->data,4);
    if (k->type==GG_I32 && (int32_t)v<0) return 0;
    if (v<min || v>max) return 0;
    *out=(int)v;return 1;
}
static int gg_u32_at(const GgKey *k, int idx, unsigned min, unsigned max, int *out) {
    if (!k) return 0;
    if (k->type==GG_U32 || k->type==GG_I32) return gg_uint(k,min,max,out);
    if (k->type==GG_ARRAY && (k->elem==GG_U32 || k->elem==GG_I32) && idx>=0 && (uint64_t)idx<k->count) {
        uint32_t v=(uint32_t)gg_le(k->data+4u*(unsigned)idx,4);
        if (k->elem==GG_I32 && (int32_t)v<0) return 0;
        if (v<min || v>max) return 0;
        *out=(int)v;return 1;
    }
    return 0;
}
static int gg_float(const GgKey *k, float min, float max, float *out) {
    if (!k || k->type!=GG_F32) return 0;
    uint32_t v=(uint32_t)gg_le(k->data,4);
    float f;
    memcpy(&f,&v,4);
    if (!isfinite(f) || f<min || f>max) return 0;
    *out=f;return 1;
}
static int gg_flag(const GgKey *k, int def, int *out) {
    if (k && k->type!=GG_BOOL) return 0;
    *out=k?k->data[0]:def;return 1;
}
static int gg_known(const char *key, int lfm2, int lfm3) {
    (void)lfm2; (void)lfm3;
    if (!strncmp(key,"split.",6)) return 0;
    /* Harmless descriptive, tokenizer, RoPE, attention and quantization metadata
       is length/type validated; unsupported structural values (e.g. MoE experts,
       unknown RoPE scaling) are rejected explicitly where those keys are read. */
    if (!strncmp(key,"general.",8) || !strncmp(key,"quantize.",9) ||
        !strncmp(key,"tokenizer.",10) || !strncmp(key,"llama.rope.",11) ||
        !strncmp(key,"llama.attention.",16) || !strncmp(key,"llama.shortconv.",16)) return 1;
    if (strncmp(key,"llama.",6)) return 1;
    static const char *const handled[]={
        "llama.context_length","llama.embedding_length","llama.block_count","llama.feed_forward_length",
        "llama.vocab_size","llama.tie_word_embeddings","llama.expert_count","llama.expert_used_count",
        "llama.use_parallel_residual","llama.logit_scale","llama.final_logit_softcapping",
        "llama.attn_logit_softcapping","llama.residual_scale","llama.embedding_scale",
        "llama.feed_forward_activation","llama.embedding_length_per_layer",
        "llama.expert_feed_forward_length","llama.expert_shared_feed_forward_length",
        "llama.expert_weights_norm","llama.expert_weights_scale",
        "llama.leading_dense_block_count","llama.expert_gating_func","llama.moe_every_n_layers"
    };
    for (size_t i=0;i<sizeof handled/sizeof *handled;++i)
        if (!strcmp(key,handled[i])) return 1;
    return 0;
}

static int gg_tensor_name(const char *s, const VkllmHeader *h, int qwen3, int lfm2, int lfm3,
                          int gemma4, int hd_g, int rot_g, const int *nkv_pl, const int *ffn_pl,
                          char name[96], unsigned *cols, unsigned *rows, unsigned *ne2_req,
                          int *vector, int *float_only, int *optional, int *is_qk) {
    const int32_t *c=h->cfg;
    int d=c[C_HIDDEN],i=c[C_INTER],v=c[C_VOCAB],kv=c[C_KV_HEADS]*c[C_HEAD_DIM];
    *vector=*float_only=*optional=*is_qk=0;
    *ne2_req=0;
    if (!strcmp(s,"token_embd.weight") || !strcmp(s,"output.weight")) {
        strcpy(name,s[0]=='t'?"embed_tokens.weight":"lm_head.weight");
        *cols=(unsigned)d;*rows=(unsigned)v;return 1;
    }
    if (!strcmp(s,lfm2 && !lfm3?"token_embd_norm.weight":"output_norm.weight")) {
        strcpy(name,"norm.weight");*cols=(unsigned)d;*rows=1;*vector=1;return 1;
    }
    if ((!lfm2 || lfm3) && !strcmp(s,"rope_freqs.weight")) {
        strcpy(name,"gguf.rope_factors");
        *cols=(unsigned)(c[C_ROT_DIM]/2);*rows=1;*vector=1;return 1;
    }
    if (gemma4 && c[C_G_PLE]>0) {
        int pw=c[C_LAYERS]*c[C_G_PLE];
        if (!strcmp(s,"per_layer_token_embd.weight")) {
            strcpy(name,"embed_tokens_per_layer.weight");
            *cols=(unsigned)pw;*rows=(unsigned)v;*optional=1;return 1;
        }
        if (!strcmp(s,"per_layer_model_proj.weight") || !strcmp(s,"blk.0.per_layer_model_proj.weight")) {
            strcpy(name,"per_layer_model_projection.weight");
            *cols=(unsigned)d;*rows=(unsigned)pw;*optional=1;return 1;
        }
        if (!strcmp(s,"per_layer_proj_norm.weight") || !strcmp(s,"blk.0.per_layer_proj_norm.weight")) {
            strcpy(name,"per_layer_projection_norm.weight");
            *cols=(unsigned)c[C_G_PLE];*rows=1;*vector=1;*optional=1;return 1;
        }
    }
    if (strncmp(s,"blk.",4)) return 0;
    const char *p=s+4;
    if (*p<'0' || *p>'9' || (*p=='0' && p[1]>='0' && p[1]<='9')) return 0;
    int l=0,digits=0;
    while (*p>='0' && *p<='9' && digits<3) {l=l*10+(*p++-'0');++digits;}
    if (*p++!='.' || l>=c[C_LAYERS]) return 0;
    static const char *const src[]={"attn_norm.weight","ffn_norm.weight","attn_q.weight","attn_k.weight",
        "attn_v.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"};
    static const char *const dst[]={"input_layernorm.weight","post_attention_layernorm.weight",
        "self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight",
        "mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight"};
    int hd_l = (gemma4 && h->layer_types[l] != 2) ? hd_g : c[C_HEAD_DIM];
    int nkv_l = (gemma4 && nkv_pl && nkv_pl[l] > 0) ? nkv_pl[l] : c[C_KV_HEADS];
    int q=c[C_HEADS]*hd_l;
    kv=nkv_l*hd_l;
    int i_l = (gemma4 && ffn_pl && ffn_pl[l] > 0) ? ffn_pl[l] : (c[C_EXPERTS] > 0 ? c[C_SHARED_INTER] : i);
    int conv=lfm2 && h->layer_types[l]==0;
    if (gemma4) {
        if (!strcmp(p,"post_attention_norm.weight") || !strcmp(p,"attn_post_norm.weight")) {
            snprintf(name,96,"layers.%d.post_attn_out_norm.weight",l);
            *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
        }
        if (!strcmp(p,"post_ffw_norm.weight") || !strcmp(p,"ffn_post_norm.weight")) {
            snprintf(name,96,"layers.%d.post_ffn_out_norm.weight",l);
            *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
        }
        if (!strcmp(p,"layer_output_scale.weight")) {
            snprintf(name,96,"layers.%d.layer_scalar",l);
            *cols=1;*rows=1;*vector=1;*optional=1;return 1;
        }
        if (!strcmp(p,"rope_freqs.weight")) {
            snprintf(name,96,"layers.%d.rope_freqs.weight",l);
            *cols=(unsigned)((h->layer_types[l]!=2 ? rot_g : c[C_ROT_DIM])/2);*rows=1;*vector=1;*optional=1;return 1;
        }
        if (c[C_G_PLE]>0) {
            if (!strcmp(p,"inp_gate.weight")) {
                snprintf(name,96,"layers.%d.per_layer_input_gate.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)c[C_G_PLE];*optional=1;return 1;
            }
            if (!strcmp(p,"proj.weight")) {
                snprintf(name,96,"layers.%d.per_layer_projection.weight",l);
                *cols=(unsigned)c[C_G_PLE];*rows=(unsigned)d;*optional=1;return 1;
            }
            if (!strcmp(p,"post_norm.weight")) {
                snprintf(name,96,"layers.%d.post_per_layer_input_norm.weight",l);
                *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
            }
        }
        if (c[C_EXPERTS]>0) {
            int E=c[C_EXPERTS], MI=c[C_MOE_INTER];
            if (!strcmp(p,"ffn_gate_inp.weight")) {
                snprintf(name,96,"layers.%d.mlp.gate.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)E;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_gate_inp.scale")) {
                snprintf(name,96,"layers.%d.mlp.router.scale",l);
                *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_down_exps.scale")) {
                snprintf(name,96,"layers.%d.mlp.router.per_expert_scale",l);
                *cols=(unsigned)E;*rows=1;*vector=1;*optional=1;return 1;
            }
            if (!strcmp(p,"pre_ffw_norm_2.weight")) {
                snprintf(name,96,"layers.%d.pre_feedforward_layernorm_2.weight",l);
                *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
            }
            if (!strcmp(p,"post_ffw_norm_1.weight")) {
                snprintf(name,96,"layers.%d.post_feedforward_layernorm_1.weight",l);
                *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
            }
            if (!strcmp(p,"post_ffw_norm_2.weight")) {
                snprintf(name,96,"layers.%d.post_feedforward_layernorm_2.weight",l);
                *cols=(unsigned)d;*rows=1;*vector=1;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_gate_up_exps.weight")) {
                snprintf(name,96,"layers.%d.mlp.experts.gate_up_proj",l);
                *cols=(unsigned)d;*rows=(unsigned)(2*MI);*ne2_req=(unsigned)E;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_down_exps.weight")) {
                snprintf(name,96,"layers.%d.mlp.experts.down_proj",l);
                *cols=(unsigned)MI;*rows=(unsigned)d;*ne2_req=(unsigned)E;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_gate.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.gate_proj.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)i_l;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_up.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.up_proj.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)i_l;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_down.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.down_proj.weight",l);
                *cols=(unsigned)i_l;*rows=(unsigned)d;*optional=1;return 1;
            }
        }
    } else if (c[C_EXPERTS]>0) {
        int E=c[C_EXPERTS], MI=c[C_MOE_INTER], SI=c[C_SHARED_INTER];
        if (!strcmp(p,"ffn_gate_inp.weight")) {
            snprintf(name,96,"layers.%d.mlp.gate.weight",l);
            *cols=(unsigned)d;*rows=(unsigned)E;*optional=1;return 1;
        }
        if (!strcmp(p,"exp_probs_b.bias")) {
            snprintf(name,96,"layers.%d.mlp.gate.e_score_correction_bias",l);
            *cols=(unsigned)E;*rows=1;*vector=1;*optional=1;return 1;
        }
        if (!strcmp(p,"ffn_gate_up_exps.weight")) {
            snprintf(name,96,"layers.%d.mlp.experts.gate_up_proj",l);
            *cols=(unsigned)d;*rows=(unsigned)(2*MI);*ne2_req=(unsigned)E;*optional=1;return 1;
        }
        if (!strcmp(p,"ffn_gate_exps.weight")) {
            snprintf(name,96,"layers.%d.mlp.experts.gate_exps",l);
            *cols=(unsigned)d;*rows=(unsigned)MI;*ne2_req=(unsigned)E;*optional=1;return 1;
        }
        if (!strcmp(p,"ffn_up_exps.weight")) {
            snprintf(name,96,"layers.%d.mlp.experts.up_exps",l);
            *cols=(unsigned)d;*rows=(unsigned)MI;*ne2_req=(unsigned)E;*optional=1;return 1;
        }
        if (!strcmp(p,"ffn_down_exps.weight")) {
            snprintf(name,96,"layers.%d.mlp.experts.down_proj",l);
            *cols=(unsigned)MI;*rows=(unsigned)d;*ne2_req=(unsigned)E;*optional=1;return 1;
        }
        if (SI>0) {
            if (!strcmp(p,"ffn_gate_shexp.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.gate_proj.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)SI;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_up_shexp.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.up_proj.weight",l);
                *cols=(unsigned)d;*rows=(unsigned)SI;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_down_shexp.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert.down_proj.weight",l);
                *cols=(unsigned)SI;*rows=(unsigned)d;*optional=1;return 1;
            }
            if (!strcmp(p,"ffn_gate_inp_shexp.weight")) {
                snprintf(name,96,"layers.%d.mlp.shared_expert_gate.weight",l);
                *cols=(unsigned)d;*rows=1;*optional=1;return 1;
            }
        }
    }
    if (lfm3) {
        int post_attn=!strcmp(p,"post_attention_norm.weight");
        if (post_attn || !strcmp(p,"post_ffw_norm.weight")) {
            snprintf(name,96,"layers.%d.%s",l,post_attn?"post_attn_out_norm.weight":"post_ffn_out_norm.weight");
            *cols=(unsigned)d;*rows=1;*vector=1;return 1;
        }
        if (!conv && !strcmp(p,"attn_gate.weight")) {
            snprintf(name,96,"layers.%d.self_attn.gate_proj.weight",l);
            *cols=(unsigned)d;*rows=(unsigned)c[C_HEADS];return 1;
        }
    }
    if (conv) {
        if (!strcmp(p,"shortconv.conv.weight")) {
            snprintf(name,96,"layers.%d.%s",l,p);
            *cols=(unsigned)c[C_CONV_K];*rows=(unsigned)d;*float_only=1;return 1;
        }
        int in=!strcmp(p,"shortconv.in_proj.weight");
        if (in || !strcmp(p,"shortconv.out_proj.weight")) {
            snprintf(name,96,"layers.%d.%s",l,p);
            *cols=(unsigned)d;*rows=(unsigned)(in?3*d:d);return 1;
        }
    }
    if (!conv && (!strcmp(p,"attn_q_norm.weight") || !strcmp(p,"attn_k_norm.weight"))) {
        snprintf(name,96,"layers.%d.self_attn.%c_norm.weight",l,p[5]);
        *cols=(unsigned)hd_l;*rows=1;*vector=1;
        *optional=!(qwen3 || lfm2);
        return 1;
    }
    if (!conv && (!strcmp(p,"attn_sub_norm.weight") || !strcmp(p,"attn_output_norm_in.weight"))) {
        snprintf(name,96,"layers.%d.self_attn.attn_sub_norm.weight",l);
        *cols=(unsigned)q;*rows=1;*vector=1;*optional=1;
        return 1;
    }
    if (!strcmp(p,"ffn_sub_norm.weight") || !strcmp(p,"ffn_down_norm_in.weight")) {
        snprintf(name,96,"layers.%d.mlp.ffn_sub_norm.weight",l);
        *cols=(unsigned)i_l;*rows=1;*vector=1;*optional=1;
        return 1;
    }
    if (!conv) {
        static const char *const bsrc[]={"attn_q.bias","attn_k.bias","attn_v.bias","attn_output.bias"};
        static const char *const bdst[]={"self_attn.q_proj.bias","self_attn.k_proj.bias",
            "self_attn.v_proj.bias","self_attn.o_proj.bias"};
        int bcols[]={q,kv,kv,d};
        for (unsigned j=0;j<4;++j) if (!strcmp(p,bsrc[j])) {
            snprintf(name,96,"layers.%d.%s",l,bdst[j]);
            *cols=(unsigned)bcols[j];*rows=1;*vector=1;*optional=1;
            *is_qk=(j<2);
            return 1;
        }
    }
    int qr[]={1,1,q,kv,kv,d,i_l,i_l,d};
    for (unsigned j=0;j<sizeof src/sizeof *src;++j) if (!strcmp(p,src[j])) {
        if (conv && j>=2 && j<=5) return 0;
        snprintf(name,96,"layers.%d.%s",l,dst[j]);*vector=j<2;
        *cols=(unsigned)(j==8?i_l:j==5?q:d);*rows=(unsigned)qr[j];
        *is_qk=(j==2 || j==3);
        return 1;
    }
    return 0;
}

static uint32_t gg_fnv(const uint8_t *p, size_t n) {
    uint32_t h=2166136261u;
    for (size_t i=0;i<n;++i) { h^=p[i]; h*=16777619u; }
    return h;
}
static uint32_t gg_mix64(uint64_t k) {
    k^=k>>33; k*=0xff51afd7ed558ccdULL; k^=k>>33; k*=0xc4ceb9fe1a85ec53ULL; k^=k>>33;
    return (uint32_t)k;
}
static int gg_tok_str(const uint8_t **p, const uint8_t *end, const uint8_t **s, size_t *n) {
    if ((size_t)(end-*p)<8) return -1;
    uint64_t l=gg_le(*p,8); *p+=8;
    if (l>(size_t)(end-*p) || l>4096) return -1;
    *s=*p;*n=(size_t)l;*p+=*n;
    return 0;
}
static int gg_tok_gpt2_dec(const uint8_t *s, size_t n, const int16_t inv[324], uint8_t *out, size_t cap) {
    size_t at=0, k=0;
    while (at<n) {
        unsigned x=s[at++];
        if (x>=128) {
            if (x<0xc2 || x>0xc5 || at==n || (s[at]&0xc0)!=0x80) return -1;
            x=((x&0x1f)<<6)|(s[at++]&0x3f);
        }
        if (x>=324 || inv[x]<0 || k==cap) return -1;
        out[k++]=(uint8_t)inv[x];
    }
    return (int)k;
}
static size_t gg_tok_spm_unescape(const uint8_t *s, size_t n, uint8_t *out, size_t cap) {
    size_t k=0;
    for (size_t i=0;i<n && k<cap;) {
        if (i+2<n && s[i]==0xe2 && s[i+1]==0x96 && s[i+2]==0x81) { out[k++]=' '; i+=3; }
        else { out[k++]=s[i++]; }
    }
    return k;
}
static int gg_tok_vfind(const Tokenizer *t, const uint8_t *s, size_t n) {
    uint32_t h=gg_fnv(s,n)&t->vhash_mask;
    for (unsigned j=0;j<=t->vhash_mask;++j,h=(h+1)&t->vhash_mask) {
        int id=t->vhash[h];
        if (id<0) return -1;
        if (t->tok_len[id]==n && !memcmp(t->tok[id],s,n)) return id;
    }
    return -1;
}
static void gg_tok_vput(Tokenizer *t, int id, const uint8_t *s, size_t n) {
    if (!n) return;
    uint32_t h=gg_fnv(s,n)&t->vhash_mask;
    while (t->vhash[h]>=0) {
        int q=t->vhash[h];
        if (t->tok_len[q]==n && !memcmp(t->tok[q],s,n)) return;
        h=(h+1)&t->vhash_mask;
    }
    t->vhash[h]=id;
}
static void gg_tok_mput(Tokenizer *t, int a, int b, int32_t rank, int res) {
    uint64_t key=((uint64_t)(uint32_t)a<<32)|(uint32_t)b;
    uint32_t h=gg_mix64(key)&t->mhash_mask;
    while (t->mrank[2*h]>=0) {
        if (t->mkeys[h]==key) return;
        h=(h+1)&t->mhash_mask;
    }
    t->mkeys[h]=key;
    t->mrank[2*h]=rank;
    t->mrank[2*h+1]=res;
}
static int gg_tok_find_any(const Tokenizer *t, const char *s) {
    if (!t || !s || !t->tok) return -1;
    size_t n=strlen(s);
    for (int i=0;i<t->n_vocab;++i)
        if (t->is_special[i] && t->tok_len[i]==n && !memcmp(t->tok[i],s,n)) return i;
    for (int i=0;i<t->n_vocab;++i)
        if (t->tok_len[i]==n && !memcmp(t->tok[i],s,n)) return i;
    return -1;
}
typedef struct { float score; int id; } GgSpmOrd;
static int gg_spm_cmp(const void *a, const void *b) {
    const GgSpmOrd *x=(const GgSpmOrd *)a, *y=(const GgSpmOrd *)b;
    if (x->score>y->score) return -1;
    if (x->score<y->score) return 1;
    return x->id-y->id;
}
static int gg_tok_load_general(Tokenizer *t, uint8_t **text, uint64_t *owned,
                               int is_spm, const GgKey *pre_key, int add_space_prefix, int vocab,
                               const uint8_t *pieces, size_t piece_bytes,
                               const uint8_t *types, size_t type_bytes,
                               const uint8_t *merges, size_t merge_bytes, uint32_t nm,
                               const uint8_t *scores, size_t score_bytes) {
    memset(t,0,sizeof *t);*text=NULL;*owned=0;
    if (vocab<256 || vocab>524288 || !pieces || piece_bytes>(64u<<20)) return -1;
    if (types && type_bytes!=(size_t)vocab*4u) return -1;
    if (merges && (nm>1048575u || merge_bytes>(64u<<20))) return -1;
    if (scores && score_bytes!=(size_t)vocab*4u) return -1;
    uint32_t vh=1;
    while (vh<2u*(unsigned)vocab) vh<<=1;
    t->n_vocab=vocab;
    t->vhash_mask=vh-1;
    t->tok=malloc((size_t)vocab*sizeof *t->tok);
    t->tok_len=malloc((size_t)vocab*sizeof *t->tok_len);
    t->is_special=calloc((size_t)vocab,1);
    t->vhash=malloc((size_t)vh*sizeof *t->vhash);
    *text=malloc(piece_bytes+1);
    if (!t->tok || !t->tok_len || !t->is_special || !t->vhash || !*text) goto fail;
    memset(t->vhash,0xff,(size_t)vh*sizeof *t->vhash);
    int16_t inv[324];
    for (int i=0;i<324;++i) inv[i]=-1;
    int next=256;
    for (int i=0;i<256;++i) {
        int plain=(i>=33 && i<=126)||(i>=161 && i<=172)||(i>=174 && i<=255);
        inv[plain?i:next++]=(int16_t)i;
    }
    if (is_spm) {
        t->spm=1;
        t->spm_prefix=add_space_prefix?1:0;
    } else if (gg_match(pre_key,"qwen2")) {
        /* Default next_piece(marks=1, ngroup=1) matches Qwen2/Qwen2.5 regex. */
    } else if (gg_match(pre_key,"llama-bpe") || gg_match(pre_key,"llama3") || gg_match(pre_key,"tekken")) {
        t->llama3=1; t->ignore_merges=1;
    } else if (gg_match(pre_key,"smollm")) {
        t->gpt2=1; t->digits1=1;
    } else {
        t->gpt2=1;
    }
    const uint8_t *end=pieces+piece_bytes, *p=pieces;
    size_t used=0;
    uint8_t buf[1024], right[1024], joined[2048];
    for (int i=0;i<vocab;++i) {
        const uint8_t *s; size_t n;
        if (gg_tok_str(&p,end,&s,&n)) goto fail;
        uint32_t ty=types?(uint32_t)gg_le(types+4u*(unsigned)i,4):1u;
        size_t len=n; const uint8_t *b=s;
        if (is_spm) {
            if (ty==3u || ty==4u || ty==5u) {
                t->is_special[i]=1;
            } else {
                len=gg_tok_spm_unescape(s,n,buf,sizeof buf);
                b=buf;
            }
        } else {
            if (ty==1u || ty==4u) {
                int k=n?gg_tok_gpt2_dec(s,n,inv,buf,sizeof buf):-1;
                if (k>0) { len=(size_t)k; b=buf; }
                else t->is_special[i]=1;
            } else {
                t->is_special[i]=1;
            }
        }
        if (len>piece_bytes-used) goto fail;
        t->tok[i]=*text+used; t->tok_len[i]=(uint16_t)len;
        if (len) memcpy(*text+used,b,len);
        used+=len;
        if (!t->is_special[i] && len>0) gg_tok_vput(t,i,t->tok[i],len);
    }
    if (p!=end) goto fail;
    if (!is_spm && !pre_key && vocab>=128000 &&
        gg_tok_find_any(t,"<|start_header_id|>")>=0 && gg_tok_find_any(t,"<|eot_id|>")>=0) {
        t->gpt2=0; t->llama3=1; t->ignore_merges=1;
    }
    if (is_spm) {
        t->fbv=malloc((size_t)vocab*sizeof *t->fbv);
        if (!t->fbv) goto fail;
        for (int b=0;b<256;++b) { t->fb[b]=-1; t->fbtab[b]=(uint8_t)b; }
        for (int i=0;i<vocab;++i) {
            t->fbv[i]=-1;
            const uint8_t *q=t->tok[i];
            if (t->tok_len[i]==6 && q[0]=='<' && q[1]=='0' && q[2]=='x' && q[5]=='>') {
                int hi=q[3]<='9'?q[3]-'0':(q[3]>='A'&&q[3]<='F'?q[3]-'A'+10:q[3]-'a'+10);
                int lo=q[4]<='9'?q[4]-'0':(q[4]>='A'&&q[4]<='F'?q[4]-'A'+10:q[4]-'a'+10);
                if (hi>=0 && hi<16 && lo>=0 && lo<16) {
                    t->fb[hi*16+lo]=i; t->fbv[i]=(int16_t)(hi*16+lo);
                }
            }
        }
        t->unk=gg_tok_find_any(t,"<unk>");
        for (int b=0;b<256;++b) {
            uint8_t c=(uint8_t)b;
            int id=gg_tok_vfind(t,&c,1);
            t->byte_tok[b]=id>=0?id:t->fb[b];
        }
    } else {
        for (int b=0;b<256;++b) {
            uint8_t c=(uint8_t)b;
            if ((t->byte_tok[b]=gg_tok_vfind(t,&c,1))<0) goto fail;
        }
    }
    uint32_t mh=4;
    if (merges && nm>0) {
        while (mh<2u*nm+2u) mh<<=1;
        t->mhash_mask=mh-1;
        t->mkeys=calloc(mh,sizeof *t->mkeys);
        t->mrank=malloc((size_t)mh*2u*sizeof *t->mrank);
        if (!t->mkeys || !t->mrank) goto fail;
        memset(t->mrank,0xff,(size_t)mh*2u*sizeof *t->mrank);
        end=merges+merge_bytes; p=merges;
        for (uint32_t i=0;i<nm;++i) {
            const uint8_t *s; size_t n;
            if (gg_tok_str(&p,end,&s,&n)) goto fail;
            const uint8_t *sep=memchr(s,' ',n);
            if (!sep || sep==s || sep+1==s+n) continue;
            int la, lb;
            if (is_spm) {
                la=(int)gg_tok_spm_unescape(s,(size_t)(sep-s),buf,sizeof buf);
                lb=(int)gg_tok_spm_unescape(sep+1,(size_t)(s+n-sep-1),right,sizeof right);
            } else {
                la=gg_tok_gpt2_dec(s,(size_t)(sep-s),inv,buf,sizeof buf);
                lb=gg_tok_gpt2_dec(sep+1,(size_t)(s+n-sep-1),inv,right,sizeof right);
            }
            if (la<=0 || lb<=0 || la+lb>(int)sizeof joined) continue;
            int a=gg_tok_vfind(t,buf,(size_t)la), b=gg_tok_vfind(t,right,(size_t)lb);
            if (a<0 || b<0) continue;
            memcpy(joined,buf,(size_t)la); memcpy(joined+la,right,(size_t)lb);
            int c=gg_tok_vfind(t,joined,(size_t)(la+lb));
            if (c<0) continue;
            gg_tok_mput(t,a,b,(int32_t)i,c);
        }
        if (p!=end) goto fail;
    } else if (is_spm && scores) {
        GgSpmOrd *ord=malloc((size_t)vocab*sizeof *ord);
        if (!ord) goto fail;
        int n_ord=0;
        uint64_t npairs=0;
        for (int i=0;i<vocab;++i) {
            if (t->is_special[i] || t->tok_len[i]<2 || t->fbv[i]>=0) continue;
            uint32_t u=(uint32_t)gg_le(scores+4u*(unsigned)i,4);
            float sc; memcpy(&sc,&u,4);
            ord[n_ord++]=(GgSpmOrd){isfinite(sc)?sc:-1e30f, i};
            for (int k=1;k<t->tok_len[i];++k)
                if (gg_tok_vfind(t,t->tok[i],(size_t)k)>=0 &&
                    gg_tok_vfind(t,t->tok[i]+k,(size_t)(t->tok_len[i]-k))>=0) ++npairs;
        }
        qsort(ord,(size_t)n_ord,sizeof *ord,gg_spm_cmp);
        while (mh<2u*(uint32_t)npairs+2u && mh<(1u<<24)) mh<<=1;
        t->mhash_mask=mh-1;
        t->mkeys=calloc(mh,sizeof *t->mkeys);
        t->mrank=malloc((size_t)mh*2u*sizeof *t->mrank);
        if (!t->mkeys || !t->mrank) { free(ord); goto fail; }
        memset(t->mrank,0xff,(size_t)mh*2u*sizeof *t->mrank);
        for (int r=0;r<n_ord;++r) {
            int id=ord[r].id, tl=t->tok_len[id];
            for (int k=1;k<tl;++k) {
                int a=gg_tok_vfind(t,t->tok[id],(size_t)k);
                int b=a>=0?gg_tok_vfind(t,t->tok[id]+k,(size_t)(tl-k)):-1;
                if (a>=0 && b>=0) gg_tok_mput(t,a,b,(int32_t)r,id);
            }
        }
        free(ord);
    } else {
        t->mhash_mask=mh-1;
        t->mkeys=calloc(mh,sizeof *t->mkeys);
        t->mrank=malloc((size_t)mh*2u*sizeof *t->mrank);
        if (!t->mkeys || !t->mrank) goto fail;
        memset(t->mrank,0xff,(size_t)mh*2u*sizeof *t->mrank);
    }
    *owned=(uint64_t)(piece_bytes+1)+(uint64_t)vocab*(sizeof *t->tok+sizeof *t->tok_len+1u+(is_spm?sizeof *t->fbv:0u))
        +(uint64_t)vh*sizeof *t->vhash+(uint64_t)mh*(sizeof *t->mkeys+2u*sizeof *t->mrank);
    return 0;
fail:
    tok_free(t);
    free(*text);*text=NULL;
    return -1;
}

/* LFM2 encodes the operator of each block in its KV head count. The CPU
   attention cache uses a common KV width across its participating layers. */
static int gg_lfm2_layers(const GgKey *kv, VkllmHeader *h, int *attention) {
    int32_t *c=h->cfg;
    int heads=0, nh=c[C_HEADS], n=c[C_LAYERS];
    if (!kv || kv->type!=GG_ARRAY || (kv->elem!=GG_I32 && kv->elem!=GG_U32) ||
        kv->count!=(uint32_t)n) return 0;
    *attention=0;
    for (int l=0;l<n;++l) {
        uint32_t count=(uint32_t)gg_le(kv->data+4*l,4);
        if (!count) continue;
        if (count>(uint32_t)nh || (unsigned)nh%count || (heads && count!=(uint32_t)heads)) return 0;
        heads=(int)count;
        h->layer_types[l]=1;
        ++*attention;
    }
    c[C_KV_HEADS]=heads;
    return *attention>0 && *attention<n;
}

static ModelMetaStatus gg_meta_open(const char *path, ModelMeta **out, char *err, size_t cap) {
    const char *why="";
    char detail[256];
    ModelMetaStatus rc=MODEL_META_OK;
    ModelMeta *m=NULL;
    GgKey *keys=NULL;
    *out=NULL;
#define GG_FAIL(code, msg) do { rc=(code);why=(msg);goto done; } while (0)
    const uint16_t one=1;
    if (*(const uint8_t *)&one!=1 || sizeof(float)!=4 || SIZE_MAX<(UINT64_C(4)<<30))
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF needs a little-endian 64-bit host");
    m=calloc(1,sizeof *m);
    if (!m) GG_FAIL(MODEL_META_NOMEM,"no memory for GGUF metadata");
    if (map_file(path,&m->mapping)) GG_FAIL(MODEL_META_IO,"cannot map the local GGUF");
    const uint8_t *base=m->mapping.base;
    uint64_t size=m->mapping.size;
    if (size<24 || size>GG_MAPPING_CAP || size>SIZE_MAX || memcmp(base,"GGUF",4))
        GG_FAIL(MODEL_META_MALFORMED,"bad GGUF signature or extent");
    GgRead r={base+4,base+(size_t)(size<GG_META_CAP?size:GG_META_CAP)};
    uint64_t version,nt,nk;
    if (!gg_num(&r,4,&version) || version!=3)
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF accepts little-endian v3 only");
    if (!gg_num(&r,8,&nt) || !gg_num(&r,8,&nk) || !nk || nk>GG_KEYS_CAP || !nt || nt>GG_TENSORS_CAP)
        GG_FAIL(MODEL_META_MALFORMED,"GGUF directory count out of bounds");
    keys=calloc((size_t)nk,sizeof *keys);
    m->tensor=calloc((size_t)nt,sizeof *m->tensor);
    m->index=malloc((size_t)nt*sizeof *m->index);
    m->gg_tensor=calloc((size_t)nt,sizeof *m->gg_tensor);
    if (!keys || !m->tensor || !m->index || !m->gg_tensor)
        GG_FAIL(MODEL_META_NOMEM,"no memory for bounded GGUF directory");
    for (uint32_t j=0;j<nk;++j) {
        uint64_t type; size_t len=0;
        const uint8_t *s=gg_string(&r,sizeof keys[j].key-1,&len);
        if (!gg_name(keys[j].key,sizeof keys[j].key,s,len) || !gg_num(&r,4,&type) || type>GG_F64 ||
            !gg_val(&r,(unsigned)type,&keys[j]))
            GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF key, value, array or metadata extent");
    }
    /* Normalize shared architecture fields before the sorted lookup. */
    const GgKey *architecture=NULL;
    for (uint32_t j=0;j<nk;++j)
        if (!strcmp(keys[j].key,"general.architecture")) architecture=&keys[j];
    static const char *const archs[]={"llama","mistral","mixtral","qwen2","qwen2moe","qwen3","qwen3moe","lfm2","lfm3","gemma4","bitnet","bitnet-b1.58","bitnet-25"};
    const char *arch_name=NULL;
    for (size_t a=0;a<sizeof archs/sizeof *archs;++a)
        if (gg_match(architecture,archs[a])) { arch_name=archs[a]; break; }
    if (!arch_name)
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF accepts llama, mistral, mixtral, qwen2, qwen2moe, qwen3, qwen3moe, lfm2, lfm3, gemma4 or bitnet text models");
    int lfm3=!strcmp(arch_name,"lfm3"), lfm2=lfm3 || !strcmp(arch_name,"lfm2");
    int qwen3=!strcmp(arch_name,"qwen3") || !strcmp(arch_name,"qwen3moe");
    int qwen2=!strcmp(arch_name,"qwen2") || !strcmp(arch_name,"qwen2moe");
    int is_mixtral=!strcmp(arch_name,"mixtral");
    int gemma4=!strcmp(arch_name,"gemma4");
    int is_bitnet=!strcmp(arch_name,"bitnet") || !strcmp(arch_name,"bitnet-b1.58") || !strcmp(arch_name,"bitnet-25");
    for (uint32_t j=0;j<nk;++j) {
        char *key=keys[j].key;
        for (size_t a=0;a<sizeof archs/sizeof *archs;++a) {
            size_t alen=strlen(archs[a]);
            if (!strncmp(key,archs[a],alen) && key[alen]=='.') {
                if (strcmp(archs[a],arch_name))
                    GG_FAIL(MODEL_META_MALFORMED,"mixed GGUF architectures");
                if (alen!=5) {
                    size_t suffix=strlen(key+alen+1)+1;
                    if (6+suffix>sizeof keys[j].key)
                        GG_FAIL(MODEL_META_MALFORMED,"GGUF architecture metadata key is too long");
                    memmove(key+6,key+alen+1,suffix);
                }
                memcpy(key,"llama.",6);
                break;
            }
        }
    }
    m->gguf.qwen3=qwen3;
    m->gguf.lfm2=lfm2;
    m->gguf.lfm3=lfm3;
    m->gguf.gemma4=gemma4;
    m->gguf.rope_neox=qwen2 || qwen3 || lfm2 || gemma4 || is_bitnet;
    snprintf(m->gguf.arch,sizeof m->gguf.arch,"%s",arch_name);
    qsort(keys,(size_t)nk,sizeof *keys,gg_key_cmp);
    size_t template_bytes=0;
    for (uint32_t j=0;j<nk;++j) {
        if (j && !strcmp(keys[j-1].key,keys[j].key))
            GG_FAIL(MODEL_META_MALFORMED,"duplicate GGUF metadata key");
        if (!gg_known(keys[j].key,lfm2,lfm3)) {
            snprintf(detail,sizeof detail,"split or unsupported dense model/tokenizer metadata: %s",keys[j].key);
            GG_FAIL(MODEL_META_UNSUPPORTED,detail);
        }
        if (!strncmp(keys[j].key,"tokenizer.chat_template",23) &&
            (keys[j].key[23]==0 || keys[j].key[23]=='.')) {
            if (keys[j].type!=GG_STRING || keys[j].bytes>(256u<<10)-template_bytes)
                GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF chat template metadata exceeds opaque bounds");
            template_bytes+=keys[j].bytes;
        }
    }
#define GG_KEY(name) gg_find(keys,(uint32_t)nk,name)
    const GgKey *model_kind=GG_KEY("general.type");
    if (model_kind && !gg_match(model_kind,"model"))
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF requires a complete model");
    int experts=0;
    if (GG_KEY("llama.expert_count")) {
        if (!gg_uint(GG_KEY("llama.expert_count"),0,65536,&experts))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF expert_count");
    }
    const GgKey *tok_model=GG_KEY("tokenizer.ggml.model");
    int is_gpt2=gg_match(tok_model,"gpt2"), is_spm=gg_match(tok_model,"llama");
    if (!is_gpt2 && !is_spm)
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF requires gpt2 byte-BPE or llama SentencePiece tokenizer");
    if (lfm2 && (!is_gpt2 || !gg_match(GG_KEY("tokenizer.ggml.pre"),"lfm2")))
        GG_FAIL(MODEL_META_UNSUPPORTED,"expected matching LFM2 byte BPE tokenizer and pre-tokenizer");
    int al=32,qversion=2,ctx=0;
    const GgKey *kv=GG_KEY("general.alignment");
    if ((kv && !gg_uint(kv,32,4096,&al)) || (al&(al-1)))
        GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF tensor alignment");
    kv=GG_KEY("general.quantization_version");
    if (kv && !gg_uint(kv,2,2,&qversion))
        GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF quantization version");
    const GgKey *tokens=GG_KEY("tokenizer.ggml.tokens"), *types=GG_KEY("tokenizer.ggml.token_type"),
                *merges=GG_KEY("tokenizer.ggml.merges"), *scores=GG_KEY("tokenizer.ggml.scores");
    if (!tokens || tokens->type!=GG_ARRAY || tokens->elem!=GG_STRING ||
        tokens->count<256 || tokens->count>524288)
        GG_FAIL(MODEL_META_UNSUPPORTED,"missing or out-of-range GGUF tokenizer.ggml.tokens");
    int vocab=(int)tokens->count;
    VkllmHeader *h=&m->h;
    int32_t *c=h->cfg;
    /* Synthetic in-memory engine descriptor, not a native header or identity. */
    memcpy(h->magic,"GGUFLLM3",8);h->version=0;h->n_tensors=(uint32_t)nt;
    c[C_FAMILY]=FAMILY_LLAMA;c[C_PLE_LAYER]=-1;c[C_CHAT]=lfm2?0:2;
    int nkv_pl[256]={0}, ffn_pl[256]={0};
    if (!gg_uint(GG_KEY("llama.context_length"),1,262144,&ctx) ||
        !gg_uint(GG_KEY("llama.embedding_length"),32,16384,&c[C_HIDDEN]) ||
        !gg_uint(GG_KEY("llama.block_count"),1,128,&c[C_LAYERS]) ||
        !gg_u32_at(GG_KEY("llama.feed_forward_length"),0,32,65536,&c[C_INTER]) ||
        !gg_uint(GG_KEY("llama.attention.head_count"),1,128,&c[C_HEADS]) ||
        !gg_float(GG_KEY("llama.attention.layer_norm_rms_epsilon"),1e-12f,1.0f,&h->rms_eps))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid or unsupported dense GGUF dimensions/RMS norm/context");
    if (gemma4) {
        const GgKey *fk=GG_KEY("llama.feed_forward_length");
        for (int l=0;l<c[C_LAYERS];++l)
            if (!gg_u32_at(fk,l,32,65536,&ffn_pl[l]) || ffn_pl[l]%QBLOCK)
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 per-layer feed_forward_length");
    }
    int d=c[C_HIDDEN],nh=c[C_HEADS],hd=0,causal;
    kv=GG_KEY("llama.attention.key_length");
    if (kv) {
        if (!gg_uint(kv,32,512,&hd) || (hd%32)!=0)
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF attention.key_length (requires multiple of 32 in 32..512)");
    } else {
        if (d%nh) GG_FAIL(MODEL_META_UNSUPPORTED,"hidden size not divisible by head count without attention.key_length");
        hd=d/nh;
    }
    int hd_g=hd, rot=hd, rot_g=hd;
    kv=GG_KEY("llama.rope.dimension_count");
    if (kv && (!gg_uint(kv,2,(unsigned)hd,&rot) || (rot%2)!=0))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF rope.dimension_count");
    rot_g=rot;
    if (gemma4) {
        kv=GG_KEY("llama.attention.key_length_swa");
        if (kv) {
            int hd_swa=0;
            if (!gg_uint(kv,32,512,&hd_swa) || (hd_swa%32)!=0)
                GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Gemma 4 attention.key_length_swa");
            hd_g=hd; hd=hd_swa;
        }
        kv=GG_KEY("llama.rope.dimension_count_swa");
        if (kv) {
            int rot_swa=0;
            if (!gg_uint(kv,2,(unsigned)hd,&rot_swa) || (rot_swa%2)!=0)
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 rope.dimension_count_swa");
            rot=rot_swa;
        } else if (rot>hd) {
            rot=hd;
        }
    }
    m->gguf.hd_global=hd_g;
    m->gguf.rot_global=rot_g;
    c[C_HEAD_DIM]=hd;c[C_KV_HEADS]=nh;c[C_ROT_DIM]=rot;c[C_VOCAB]=vocab;
    if (hd<2 || hd>512 || hd%2 || d%QBLOCK || c[C_INTER]%QBLOCK ||
        !gg_flag(GG_KEY("llama.attention.causal"),1,&causal) || !causal)
        GG_FAIL(MODEL_META_UNSUPPORTED,"noncausal or unsupported GGUF head/block geometry");
    kv=GG_KEY("llama.attention.head_count_kv");
    int attention=c[C_LAYERS];
    if (lfm2) {
        if (!gg_uint(GG_KEY("llama.shortconv.l_cache"),1,64,&c[C_CONV_K]) ||
            !gg_lfm2_layers(kv,h,&attention))
            GG_FAIL(MODEL_META_UNSUPPORTED,"dense Liquid GGUF requires bounded short convolution and per-layer KV counts with uniform attention grouping");
    } else if (gemma4 && kv && kv->type==GG_ARRAY) {
        for (int l=0;l<c[C_LAYERS];++l)
            if (!gg_u32_at(kv,l,1,(unsigned)nh,&nkv_pl[l]) || nh%nkv_pl[l])
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 per-layer head_count_kv");
        c[C_KV_HEADS]=nkv_pl[0];
    } else if ((kv && !gg_uint(kv,1,(unsigned)nh,&c[C_KV_HEADS])) || nh%c[C_KV_HEADS])
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF KV grouping");
    if (gemma4) {
        for (int l=0;l<c[C_LAYERS];++l) if (!nkv_pl[l]) nkv_pl[l]=c[C_KV_HEADS];
    }
    if (lfm3) {
        const GgKey *pattern=GG_KEY("llama.attention.sliding_window_pattern");
        if (!pattern || pattern->type!=GG_ARRAY || pattern->elem!=GG_BOOL ||
            pattern->count!=(unsigned)c[C_LAYERS] ||
            !gg_uint(GG_KEY("llama.attention.sliding_window"),1,(unsigned)ctx,&c[C_WINDOW]) ||
            !gg_float(GG_KEY("llama.rope.freq_base_swa"),1.0f,1e12f,&m->gguf.swa_theta) ||
            !GG_KEY("llama.rope.freq_base"))
            GG_FAIL(MODEL_META_UNSUPPORTED,"LFM3 requires explicit SWA pattern, window and RoPE bases");
        for (int l=0;l<c[C_LAYERS];++l) {
            if (!pattern->data[l]) continue;
            if (!h->layer_types[l])
                GG_FAIL(MODEL_META_UNSUPPORTED,"LFM3 SWA pattern selects a short-convolution layer");
            h->layer_types[l]=2;
        }
    }
    int tmp=0;
    kv=GG_KEY("llama.attention.value_length");
    if (kv && !gg_uint(kv,(unsigned)hd_g,(unsigned)hd_g,&tmp))
        GG_FAIL(MODEL_META_UNSUPPORTED,"nonuniform attention value_length is unsupported");
    kv=GG_KEY("llama.vocab_size");
    if (kv && !gg_uint(kv,(unsigned)vocab,524288u,&tmp))
        GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF vocab_size smaller than tokenizer vocabulary");
    h->rope_theta=is_bitnet?500000.0f:(gemma4?1000000.0f:10000.0f);
    kv=GG_KEY("llama.rope.freq_base");
    if (kv && !gg_float(kv,1.0f,1e12f,&h->rope_theta))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid RoPE frequency base");
    if (gemma4) {
        m->gguf.rope_theta_global=h->rope_theta;
        m->gguf.swa_theta=10000.0f;
        kv=GG_KEY("llama.rope.freq_base_swa");
        if (kv && !gg_float(kv,1.0f,1e12f,&m->gguf.swa_theta))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 SWA RoPE base");
        h->rope_theta=m->gguf.swa_theta;
        kv=GG_KEY("llama.attention.sliding_window");
        if (kv && !gg_uint(kv,1,(unsigned)ctx,&c[C_WINDOW]))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 sliding_window");
        kv=GG_KEY("llama.attention.shared_kv_layers");
        if (kv && !gg_uint(kv,0,(unsigned)(c[C_LAYERS]-1),&c[C_G_KVSHARE]))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 shared_kv_layers");
        kv=GG_KEY("llama.embedding_length_per_layer");
        if (kv && !gg_uint(kv,0,4096,&c[C_G_PLE]))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 embedding_length_per_layer");
        float sc=0.0f;
        kv=GG_KEY("llama.final_logit_softcapping");
        if (kv && !gg_float(kv,0.0f,1000.0f,&sc))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 final_logit_softcapping");
        c[C_G_SOFTCAP]=sc>0.0f?(int)llround((double)sc*1000.0):0;
        if (experts>0) {
            int topk=0, mi=0, si=c[C_INTER];
            if (!gg_uint(GG_KEY("llama.expert_used_count"),1,(unsigned)experts,&topk) ||
                !gg_uint(GG_KEY("llama.expert_feed_forward_length"),32,65536,&mi) || mi%QBLOCK)
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 MoE metadata");
            kv=GG_KEY("llama.expert_shared_feed_forward_length");
            if (kv && (!gg_uint(kv,32,65536,&si) || si%QBLOCK))
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Gemma 4 MoE shared_inter");
            c[C_EXPERTS]=experts; c[C_TOPK]=topk; c[C_MOE_INTER]=mi;
            c[C_SHARED_INTER]=si; c[C_INTER]=0; c[C_NORM_TOPK]=1;
        }
        c[C_G_FLAGS]=2 | ((c[C_G_KVSHARE]>0 && !experts) ? 4 : 0);
        memset(h->layer_types,1,(size_t)c[C_LAYERS]);
        const GgKey *pattern=GG_KEY("llama.attention.sliding_window_pattern");
        if (pattern && pattern->type==GG_ARRAY && pattern->count==(unsigned)c[C_LAYERS]) {
            for (int l=0;l<c[C_LAYERS];++l) {
                int is_swa=0;
                if (pattern->elem==GG_BOOL) is_swa=pattern->data[l]!=0;
                else if (pattern->elem==GG_I32 || pattern->elem==GG_U32) is_swa=gg_le(pattern->data+4u*(unsigned)l,4)!=0;
                if (is_swa && c[C_WINDOW]>0) h->layer_types[l]=2;
            }
        } else if (c[C_WINDOW]>0) {
            for (int l=0;l<c[C_LAYERS];++l) h->layer_types[l]=2;
        }
        m->gguf.nkv_global=c[C_KV_HEADS];
        for (int l=0;l<c[C_LAYERS];++l)
            if (h->layer_types[l]==1) { m->gguf.nkv_global=nkv_pl[l]; break; }
    } else if (experts>0) {
        int topk=0, mi=c[C_INTER], si=0, norm_tk=(is_mixtral || qwen3) ? 1 : 0, rfunc=0;
        if (!gg_uint(GG_KEY("llama.expert_used_count"),1,(unsigned)experts,&topk))
            GG_FAIL(MODEL_META_UNSUPPORTED,"missing or invalid GGUF expert_used_count");
        kv=GG_KEY("llama.expert_feed_forward_length");
        if (kv && !gg_uint(kv,32,65536,&mi))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF expert_feed_forward_length");
        if (mi%QBLOCK)
            GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF expert_feed_forward_length must be a multiple of 32");
        kv=GG_KEY("llama.expert_shared_feed_forward_length");
        if (kv && (!gg_uint(kv,0,65536,&si) || (si%QBLOCK)))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF expert_shared_feed_forward_length");
        kv=GG_KEY("llama.expert_weights_norm");
        if (kv && !gg_flag(kv,norm_tk,&norm_tk))
            GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF expert_weights_norm");
        kv=GG_KEY("llama.expert_gating_func");
        if (kv && gg_uint(kv,0,4,&rfunc) && rfunc==2) c[C_ROUTER]=1;
        int lead_dense=0;
        kv=GG_KEY("llama.leading_dense_block_count");
        if (kv) gg_uint(kv,0,(unsigned)c[C_LAYERS],&lead_dense);
        c[C_EXPERTS]=experts; c[C_TOPK]=topk; c[C_MOE_INTER]=mi;
        c[C_SHARED_INTER]=si; c[C_NORM_TOPK]=norm_tk;
        if (!lead_dense) c[C_INTER]=0;
    }
    {
        const GgKey *act_k=GG_KEY("llama.feed_forward_activation");
        if ((is_bitnet && (!act_k || !gg_match(act_k,"silu"))) ||
            (act_k && (gg_match(act_k,"relu2") || gg_match(act_k,"squared_relu"))))
            c[C_G_FLAGS]|=16;
    }
    const GgKey *scaling=GG_KEY("llama.rope.scaling.type");
    int linear=gg_match(scaling,"linear");
    if ((qwen3 || lfm2) && linear) GG_FAIL(MODEL_META_UNSUPPORTED,"linear RoPE is unsupported for dense Qwen3 and Liquid GGUF");
    if (scaling && !linear && !gg_match(scaling,"none"))
        GG_FAIL(MODEL_META_UNSUPPORTED,"only unscaled or linear RoPE metadata is supported alongside optional llama3 factors");
    float scale=1.0f;
    kv=GG_KEY("llama.rope.scaling.factor");
    if ((linear && !kv) || (kv && !gg_float(kv,1.0f,linear?1048576.0f:1.0f,&scale)))
        GG_FAIL(MODEL_META_UNSUPPORTED,"inconsistent RoPE scaling type/factor");
    kv=GG_KEY("llama.rope.scaling.original_context_length");
    if (kv && !gg_uint(kv,1,(unsigned)ctx,&tmp))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid original RoPE context");
    kv=GG_KEY("llama.rope.scaling.finetuned");
    if (kv && !gg_flag(kv,0,&tmp)) GG_FAIL(MODEL_META_MALFORMED,"invalid RoPE finetuned flag");
    m->gguf.rope_multiplier=1.0f/scale;
    if (!lfm2 && !gemma4) memset(h->layer_types,1,(size_t)c[C_LAYERS]);

    int bos=0,eos=0,bos_white=0,extra=0,add_space_prefix=0;
    if (lfm3) {
        if (!gg_uint(GG_KEY("tokenizer.ggml.bos_token_id"),124894,124894,&bos) ||
            !gg_uint(GG_KEY("tokenizer.ggml.eos_token_id"),124900,124900,&eos) ||
            !gg_flag(GG_KEY("tokenizer.ggml.add_bos_token"),0,&bos_white) || bos_white ||
            !gg_flag(GG_KEY("tokenizer.ggml.add_sep_token"),0,&extra) || extra)
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported LFM3 BOS/EOS/separator metadata");
        c[C_CHAT]|=CHAT_BOS|CHAT_THINK;
    } else if (lfm2) {
        if (!gg_uint(GG_KEY("tokenizer.ggml.bos_token_id"),1,1,&bos) ||
            !gg_uint(GG_KEY("tokenizer.ggml.eos_token_id"),7,7,&eos) ||
            !gg_flag(GG_KEY("tokenizer.ggml.add_bos_token"),1,&bos_white) ||
            !gg_flag(GG_KEY("tokenizer.ggml.add_sep_token"),0,&extra) || extra)
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported LFM2 BOS/EOS/separator metadata");
    } else {
        kv=GG_KEY("tokenizer.ggml.bos_token_id");
        if (kv && !gg_uint(kv,0,(unsigned)(vocab-1),&bos))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF bos_token_id");
        kv=GG_KEY("tokenizer.ggml.eos_token_id");
        if (!kv) kv=GG_KEY("tokenizer.ggml.eot_token_id");
        if (!kv || !gg_uint(kv,0,(unsigned)(vocab-1),&eos))
            GG_FAIL(MODEL_META_UNSUPPORTED,"missing or invalid GGUF eos_token_id");
        if (!gg_flag(GG_KEY("tokenizer.ggml.add_bos_token"),is_spm?1:0,&bos_white))
            GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF add_bos_token flag");
    }
    if (!gg_flag(GG_KEY("tokenizer.ggml.add_eos_token"),0,&extra) || extra ||
        !gg_flag(GG_KEY("tokenizer.ggml.add_space_prefix"),is_spm?1:0,&add_space_prefix) ||
        (!is_spm && !gemma4 && add_space_prefix) ||
        !gg_flag(GG_KEY("tokenizer.ggml.remove_extra_whitespaces"),0,&extra) || extra)
        GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF text normalization or automatic EOS");
    if (bos_white) c[C_CHAT]|=CHAT_RAW_BOS;
    if (lfm2 && bos_white) c[C_CHAT]|=CHAT_BOS;
    c[C_BOS]=bos;c[C_EOS]=eos;

    int opt_tensors=0;
    for (uint32_t j=0;j<nt;++j) {
        VkllmTensor *t=&m->tensor[j];
        ModelGgufTensor *g=&m->gg_tensor[j];
        uint64_t nd,cols,rows=1,ne2=1,typ,off;
        size_t len=0;char name[96];unsigned cr,rr,ne2r;int vector,float_only,optional,is_qk;
        const uint8_t *s=gg_string(&r,sizeof name-1,&len);
        if (!gg_name(name,sizeof name,s,len) || !gg_num(&r,4,&nd) || nd<1 || nd>(experts>0 ? 3u : 2u) ||
            !gg_num(&r,8,&cols) || (nd>=2 && !gg_num(&r,8,&rows)) || (nd==3 && !gg_num(&r,8,&ne2)) ||
            !gg_num(&r,4,&typ) || !gg_num(&r,8,&off))
            GG_FAIL(MODEL_META_MALFORMED,"invalid or truncated GGUF tensor descriptor");
        if (!gg_tensor_name(name,h,qwen3,lfm2,lfm3,gemma4,hd_g,rot_g,nkv_pl,ffn_pl,
                            t->name,&cr,&rr,&ne2r,&vector,&float_only,&optional,&is_qk)) {
            snprintf(detail,sizeof detail,"unsupported tensor for GGUF architecture or layer type: %s",name);
            GG_FAIL(MODEL_META_UNSUPPORTED,detail);
        }
        int is_emb=!strcmp(t->name,"embed_tokens.weight") || !strcmp(t->name,"lm_head.weight") ||
                   !strcmp(t->name,"embed_tokens_per_layer.weight");
        int is_sh_gate = strstr(t->name,".mlp.shared_expert_gate.weight") != NULL;
        if (is_sh_gate && nd==1) { nd=2; rows=1; }
        int rows_ok=is_emb ? (rows>=rr && rows<=524288u) : (rows==rr);
        unsigned exp_nd=ne2r ? 3u : (vector ? 1u : 2u);
        if (exp_nd!=nd || cols!=cr || !rows_ok || (ne2r && ne2!=ne2r) || off%(unsigned)al) {
            snprintf(detail,sizeof detail,"GGUF tensor shape or start alignment mismatch: %s",name);
            GG_FAIL(MODEL_META_MALFORMED,detail);
        }
        if (optional) ++opt_tensors;
        if (float_only && typ!=GG_T_F32 && typ!=GG_T_F16 && typ!=GG_T_BF16)
            GG_FAIL(MODEL_META_UNSUPPORTED,"LFM2 short-convolution filters require F32, F16 or BF16 weights");
        int is_gate_exps = strstr(t->name,".mlp.experts.gate_exps") != NULL;
        int is_up_exps   = strstr(t->name,".mlp.experts.up_exps") != NULL;
        int is_3d_exp    = (nd==3);
        if (typ==GG_T_F32) t->type=WT_F32;
        else if (typ==GG_T_F16 || typ==GG_T_BF16) t->type=WT_F32;
        else if (typ==GG_T_Q4_0 && !vector) { t->type=WT_Q4; ++m->gguf.q4_tensors; }
        else if ((typ==GG_T_Q4_1 || typ==GG_T_Q5_0 || typ==GG_T_Q5_1 || typ==GG_T_Q8_0) && !vector) {
            t->type=WT_Q8; ++m->gguf.q8_tensors;
        } else if ((typ==GG_T_Q2_K || typ==GG_T_IQ2_XXS || typ==GG_T_IQ2_XS || typ==GG_T_IQ2_S ||
                    typ==GG_T_IQ1_S || typ==GG_T_IQ1_M) && !vector && cols%256==0) {
            t->type=WT_Q2A; ++m->gguf.q4_tensors;
        } else if ((typ==GG_T_Q3_K || typ==GG_T_IQ3_XXS || typ==GG_T_IQ3_S) && !vector && cols%256==0) {
            t->type=WT_Q3; ++m->gguf.q4_tensors;
        } else if (typ==GG_T_Q5_K && !vector && cols%256==0) {
            t->type=WT_Q8; ++m->gguf.q8_tensors;
        } else if (typ==GG_T_IQ4_NL && !vector) {
            t->type=WT_IQ4NL; ++m->gguf.iq4_nl_tensors;
        } else if (typ==GG_T_IQ4_XS && !vector && cols%256==0) {
            t->type=WT_IQ4NL; ++m->gguf.iq4_nl_tensors;
        } else if (typ==GG_T_MXFP4 && !vector && cols%32==0) {
            t->type=WT_MXFP4; ++m->gguf.q4_tensors;
        } else if (typ==GG_T_NVFP4 && !vector && cols%32==0) {
            t->type=WT_KF4; ++m->gguf.q4_tensors;
        } else if ((typ==GG_T_TQ1_0 || typ==GG_T_TQ2_0) && !vector && cols%256==0) {
            t->type=WT_TQ2; ++m->gguf.tq2_tensors;
        } else if (typ==GG_T_I2_S && !vector && cols%128==0) {
            t->type=WT_TQ2; ++m->gguf.tq2_tensors;
        } else if (typ==GG_T_Q4_K && !vector && cols%256==0) {
            if (is_3d_exp) { t->type=WT_KF4; ++m->gguf.q4_tensors; }
            else { t->type=WT_GG_Q4_K; ++m->gguf.q4_k_tensors; }
        } else if (typ==GG_T_Q6_K && !vector && cols%256==0) {
            if (is_3d_exp) { t->type=WT_Q8; ++m->gguf.q8_tensors; }
            else { t->type=WT_GG_Q6_K; ++m->gguf.q6_k_tensors; }
        } else GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF tensor type or block width (K/IQ/TQ matrices require 256-column groups; I2_S requires 128)");
        t->ndim=(uint32_t)nd;t->offset=off;
        if (nd==1) t->shape[0]=cols;
        else if (nd==2) { t->shape[0]=rows;t->shape[1]=cols; }
        else { t->shape[0]=ne2;t->shape[1]=rows;t->shape[2]=cols; }
        uint64_t total_rows=nd==3 ? ne2*rows : rows;
        t->nbytes=(uint64_t)weight_row_bytes((int)t->type,(int)cols)*total_rows;
        switch (typ) {
        case GG_T_F16: case GG_T_BF16: g->source_bytes=cols*total_rows*2u; break;
        case GG_T_Q4_0:    g->source_bytes=(cols/32u)*18u*total_rows; break;
        case GG_T_Q4_1:    g->source_bytes=(cols/32u)*20u*total_rows; break;
        case GG_T_Q5_0:    g->source_bytes=(cols/32u)*22u*total_rows; break;
        case GG_T_Q5_1:    g->source_bytes=(cols/32u)*24u*total_rows; break;
        case GG_T_Q8_0:    g->source_bytes=(cols/32u)*34u*total_rows; break;
        case GG_T_Q2_K:    g->source_bytes=(cols/256u)*84u*total_rows; break;
        case GG_T_Q3_K:    g->source_bytes=(cols/256u)*110u*total_rows; break;
        case GG_T_Q4_K:    g->source_bytes=(cols/256u)*144u*total_rows; break;
        case GG_T_Q5_K:    g->source_bytes=(cols/256u)*176u*total_rows; break;
        case GG_T_Q6_K:    g->source_bytes=(cols/256u)*210u*total_rows; break;
        case GG_T_IQ2_XXS: g->source_bytes=(cols/256u)*66u*total_rows; break;
        case GG_T_IQ2_XS:  g->source_bytes=(cols/256u)*74u*total_rows; break;
        case GG_T_IQ3_XXS: g->source_bytes=(cols/256u)*98u*total_rows; break;
        case GG_T_IQ1_S:   g->source_bytes=(cols/256u)*50u*total_rows; break;
        case GG_T_IQ4_NL:  g->source_bytes=(cols/32u)*18u*total_rows; break;
        case GG_T_IQ3_S:   g->source_bytes=(cols/256u)*110u*total_rows; break;
        case GG_T_IQ2_S:   g->source_bytes=(cols/256u)*82u*total_rows; break;
        case GG_T_IQ4_XS:  g->source_bytes=(cols/256u)*136u*total_rows; break;
        case GG_T_IQ1_M:   g->source_bytes=(cols/256u)*56u*total_rows; break;
        case GG_T_TQ1_0:   g->source_bytes=(cols/256u)*54u*total_rows; break;
        case GG_T_TQ2_0:   g->source_bytes=(cols/256u)*66u*total_rows; break;
        case GG_T_I2_S:    g->source_bytes=(total_rows*cols)/4u+32u; break;
        case GG_T_MXFP4:   g->source_bytes=(cols/32u)*17u*total_rows; break;
        case GG_T_NVFP4:   g->source_bytes=(cols/32u)*18u*total_rows; break;
        default:           g->source_bytes=t->nbytes; break;
        }
        g->ggml_type=(uint32_t)typ;g->converted_offset=UINT64_MAX;
        if (!valid_shape(t) || g->source_bytes>size)
            GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF packed tensor size");
        int need_unperm=!m->gguf.rope_neox && is_qk;
        int native_mmap = (typ==GG_T_F32) || (typ==GG_T_MXFP4) ||
                          ((typ==GG_T_Q4_K || typ==GG_T_Q6_K) && !is_3d_exp);
        if (is_gate_exps) {
            uint64_t at=(m->gguf.converted_bytes+63u)&~UINT64_C(63);
            uint64_t need2=t->nbytes*2u;
            if (at>GG_CONVERT_CAP || need2>GG_CONVERT_CAP-at || at+need2>SIZE_MAX)
                GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF converted row arena exceeds 48 GiB safety cap");
            g->converted_offset=at;
            m->gguf.converted_bytes=at+need2;
        } else if (!is_up_exps && (need_unperm || !native_mmap)) {
            uint64_t at=(m->gguf.converted_bytes+63u)&~UINT64_C(63);
            if (at>GG_CONVERT_CAP || t->nbytes>GG_CONVERT_CAP-at || at+t->nbytes>SIZE_MAX)
                GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF converted row arena exceeds 48 GiB safety cap");
            g->converted_offset=at;
            m->gguf.converted_bytes=at+t->nbytes;
        }
        m->index[j]=t;
    }
    uint64_t data=((uint64_t)(r.p-base)+(unsigned)al-1)&~((uint64_t)al-1);
    if (data>size || data>GG_META_CAP) GG_FAIL(MODEL_META_MALFORMED,"GGUF data start out of bounds");
    for (uint32_t j=0;j<nt;++j) {
        VkllmTensor *t=&m->tensor[j];
        uint64_t n=m->gg_tensor[j].source_bytes;
        if (t->offset>size-data || !in_file(data+t->offset,n,size))
            GG_FAIL(MODEL_META_MALFORMED,"GGUF tensor payload out of file");
        t->offset+=data;
        if (!add_bytes(&m->storage,n) || !summarize(&m->info,t))
            GG_FAIL(MODEL_META_MALFORMED,"GGUF storage total overflow");
    }
    qsort(m->index,(size_t)nt,sizeof *m->index,cmp_region);
    uint64_t last=data;
    for (uint32_t j=0;j<nt;++j) {
        const VkllmTensor *t=m->index[j];
        if (t->offset<last) GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF tensor payloads overlap or are aliased");
        last=t->offset+m->gg_tensor[t-m->tensor].source_bytes;
    }
    qsort(m->index,(size_t)nt,sizeof *m->index,cmp_name);
    for (uint32_t j=1;j<nt;++j)
        if (!strcmp(m->index[j-1]->name,m->index[j]->name))
            GG_FAIL(MODEL_META_MALFORMED,"duplicate GGUF tensor name");
    if (experts>0 && !gemma4) {
        int reindex=0;
        for (int l=0;l<c[C_LAYERS];++l) {
            char gn[96], un[96];
            snprintf(gn,sizeof gn,"layers.%d.mlp.experts.gate_exps",l);
            snprintf(un,sizeof un,"layers.%d.mlp.experts.up_exps",l);
            VkllmTensor *tg=(VkllmTensor *)model_meta_find(m,gn);
            VkllmTensor *tu=(VkllmTensor *)model_meta_find(m,un);
            if (!tg && !tu) continue;
            if (!tg || !tu || tg->type!=tu->type || tg->ndim!=3 || tu->ndim!=3 ||
                tg->shape[0]!=tu->shape[0] || tg->shape[1]!=tu->shape[1] || tg->shape[2]!=tu->shape[2])
                GG_FAIL(MODEL_META_MALFORMED,"mismatched or incomplete GGUF gate_exps / up_exps pair");
            ModelGgufTensor *gg_g=&m->gg_tensor[tg-m->tensor];
            ModelGgufTensor *gg_u=&m->gg_tensor[tu-m->tensor];
            gg_u->converted_offset=gg_g->converted_offset;
            snprintf(tg->name,sizeof tg->name,"layers.%d.mlp.experts.gate_up_proj",l);
            tg->shape[1]*=2u;
            tg->nbytes*=2u;
            snprintf(tu->name,sizeof tu->name,"gguf.up_exps.%d",l);
            reindex=1;
        }
        if (reindex) {
            qsort(m->index,(size_t)nt,sizeof *m->index,cmp_name);
            for (uint32_t j=1;j<nt;++j)
                if (!strcmp(m->index[j-1]->name,m->index[j]->name))
                    GG_FAIL(MODEL_META_MALFORMED,"duplicate GGUF tensor name after MoE gate/up fusion");
        }
    }
    const VkllmTensor *factors=model_meta_find(m,"gguf.rope_factors");
    if (qwen3 && factors) GG_FAIL(MODEL_META_UNSUPPORTED,"unexpected Qwen3 frequency tensor");
    if (linear && factors) GG_FAIL(MODEL_META_UNSUPPORTED,"cannot combine linear RoPE and llama3 frequency tensors");
    if (!model_meta_find(m,"embed_tokens.weight") || !model_meta_find(m,"norm.weight"))
        GG_FAIL(MODEL_META_MALFORMED,"GGUF embedding or final norm missing");
    if (gemma4) {
        int first_share = c[C_G_KVSHARE] > 0 ? c[C_LAYERS] - c[C_G_KVSHARE] : c[C_LAYERS];
        for (int l=0;l<c[C_LAYERS];++l) {
            char tn[96];
            snprintf(tn,sizeof tn,"layers.%d.input_layernorm.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 input_layernorm");
            snprintf(tn,sizeof tn,"layers.%d.post_attention_layernorm.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 post_attention_layernorm");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.q_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 q_proj");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.o_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 o_proj");
            if (l < first_share) {
                snprintf(tn,sizeof tn,"layers.%d.self_attn.k_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 k_proj");
                snprintf(tn,sizeof tn,"layers.%d.self_attn.v_proj.weight",l);
                if (h->layer_types[l]==1 && !model_meta_find(m,tn)) c[C_G_FLAGS]|=1;
            }
            if (experts>0) {
                snprintf(tn,sizeof tn,"layers.%d.mlp.gate.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 MoE router gate");
                snprintf(tn,sizeof tn,"layers.%d.mlp.experts.gate_up_proj",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 MoE gate_up_exps");
                snprintf(tn,sizeof tn,"layers.%d.mlp.experts.down_proj",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 MoE down_exps");
            } else {
                snprintf(tn,sizeof tn,"layers.%d.mlp.gate_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 gate_proj");
                snprintf(tn,sizeof tn,"layers.%d.mlp.up_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 up_proj");
                snprintf(tn,sizeof tn,"layers.%d.mlp.down_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 down_proj");
            }
        }
        if (c[C_G_PLE]>0 && (!model_meta_find(m,"embed_tokens_per_layer.weight") ||
                             !model_meta_find(m,"per_layer_model_projection.weight") ||
                             !model_meta_find(m,"per_layer_projection_norm.weight")))
            GG_FAIL(MODEL_META_MALFORMED,"missing Gemma 4 PLE global tensors");
    } else if (experts>0) {
        for (int l=0;l<c[C_LAYERS];++l) {
            char tn[96];
            snprintf(tn,sizeof tn,"layers.%d.input_layernorm.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF input_layernorm");
            snprintf(tn,sizeof tn,"layers.%d.post_attention_layernorm.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF post_attention_layernorm");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.q_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF q_proj");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.k_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF k_proj");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.v_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF v_proj");
            snprintf(tn,sizeof tn,"layers.%d.self_attn.o_proj.weight",l);
            if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF o_proj");
            snprintf(tn,sizeof tn,"layers.%d.mlp.gate.weight",l);
            if (model_meta_find(m,tn)) {
                snprintf(tn,sizeof tn,"layers.%d.mlp.experts.gate_up_proj",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF gate_up_proj");
                snprintf(tn,sizeof tn,"layers.%d.mlp.experts.down_proj",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF down_proj");
            } else {
                snprintf(tn,sizeof tn,"layers.%d.mlp.gate_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF dense gate_proj");
                snprintf(tn,sizeof tn,"layers.%d.mlp.up_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF dense up_proj");
                snprintf(tn,sizeof tn,"layers.%d.mlp.down_proj.weight",l);
                if (!model_meta_find(m,tn)) GG_FAIL(MODEL_META_MALFORMED,"missing MoE GGUF dense down_proj");
            }
        }
    } else {
        int layer_tensors=lfm2?8*(c[C_LAYERS]-attention)+11*attention:(qwen3?11:9)*c[C_LAYERS];
        if (lfm3) {
            layer_tensors+=2*c[C_LAYERS]+attention;
            if (!factors) GG_FAIL(MODEL_META_MALFORMED,"LFM3 full-attention RoPE factors missing");
        }
        if (nt!=(uint64_t)(layer_tensors+opt_tensors+2+(factors!=NULL)+(model_meta_find(m,"lm_head.weight")!=NULL)))
            GG_FAIL(MODEL_META_MALFORMED,"one or more required GGUF layer tensors missing");
    }

    const GgKey *pre_key=GG_KEY("tokenizer.ggml.pre");
    int canonical_bpe=0;
    TokGgufBpeKind bpe_kind=TOK_GGUF_BPE_LLAMA3;
    if (is_gpt2 && types && types->type==GG_ARRAY && types->elem==GG_I32 && types->count==(uint32_t)vocab &&
        merges && merges->type==GG_ARRAY && merges->elem==GG_STRING) {
        if (lfm3 && vocab==128000 && merges->count==293320) { canonical_bpe=1; bpe_kind=TOK_GGUF_BPE_LFM3; }
        else if (lfm2 && !lfm3 && vocab==65536) { canonical_bpe=1; bpe_kind=TOK_GGUF_BPE_LFM2; }
        else if (qwen3 && vocab==151936 && merges->count==151387 && gg_match(pre_key,"qwen2")) { canonical_bpe=1; bpe_kind=TOK_GGUF_BPE_QWEN3; }
        else if (!strcmp(arch_name,"llama") && vocab==GG_VOCAB && gg_match(pre_key,"llama-bpe")) { canonical_bpe=1; bpe_kind=TOK_GGUF_BPE_LLAMA3; }
    }
    int tok_rc=-1;
    if (canonical_bpe) {
        tok_rc=tok_load_gguf_bpe(&m->gg_tok,bpe_kind,&m->gg_text,&m->gguf.tokenizer_bytes,
                                 tokens->data,tokens->bytes,types->data,types->bytes,
                                 merges->data,merges->bytes,(uint32_t)merges->count);
    }
    if (tok_rc!=0 && !lfm2) {
        const uint8_t *ty_data=(types && types->type==GG_ARRAY && types->elem==GG_I32 && types->count==(uint32_t)vocab)?types->data:NULL;
        size_t ty_bytes=ty_data?types->bytes:0;
        const uint8_t *mg_data=(merges && merges->type==GG_ARRAY && merges->elem==GG_STRING)?merges->data:NULL;
        size_t mg_bytes=mg_data?merges->bytes:0;
        uint32_t mg_count=mg_data?(uint32_t)merges->count:0;
        const uint8_t *sc_data=(scores && scores->type==GG_ARRAY && scores->elem==GG_F32 && scores->count==(uint32_t)vocab)?scores->data:NULL;
        size_t sc_bytes=sc_data?scores->bytes:0;
        if (!is_spm && !mg_data)
            GG_FAIL(MODEL_META_UNSUPPORTED,"missing GGUF byte-BPE merges array");
        tok_rc=gg_tok_load_general(&m->gg_tok,&m->gg_text,&m->gguf.tokenizer_bytes,
                                   is_spm,pre_key,add_space_prefix,vocab,
                                   tokens->data,tokens->bytes,ty_data,ty_bytes,
                                   mg_data,mg_bytes,mg_count,sc_data,sc_bytes);
    }
    if (tok_rc!=0)
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid or unsupported GGUF vocabulary/types/merges");
    if (lfm2) {
        kv=GG_KEY("tokenizer.ggml.padding_token_id");
        unsigned pad=lfm3?124893:0;
        if ((kv && !gg_uint(kv,pad,pad,&tmp)) ||
            GG_KEY("tokenizer.ggml.unknown_token_id") || GG_KEY("tokenizer.ggml.eom_token_id"))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Liquid padding, unknown or EOM token");
        kv=GG_KEY("tokenizer.ggml.eot_token_id");
        if (kv && !gg_uint(kv,(unsigned)eos,(unsigned)eos,&tmp))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unexpected Liquid EOT token");
        m->gguf.chat_ok=1;
    } else {
        /* Automatic built-in chat template detection from vocabulary special tokens. */
        int im_s=gg_tok_find_any(&m->gg_tok,"<|im_start|>"),
            im_e=gg_tok_find_any(&m->gg_tok,"<|im_end|>");
        int sh_id=gg_tok_find_any(&m->gg_tok,"<|start_header_id|>"),
            eh_id=gg_tok_find_any(&m->gg_tok,"<|end_header_id|>"),
            eot_id=gg_tok_find_any(&m->gg_tok,"<|eot_id|>");
        int inst_s=gg_tok_find_any(&m->gg_tok,"[INST]"),
            inst_e=gg_tok_find_any(&m->gg_tok,"[/INST]");
        int g4_turn=gg_tok_find_any(&m->gg_tok,"<|turn>");
        int chat_flags=bos_white?CHAT_RAW_BOS:0;
        const GgKey *tmpl_k=GG_KEY("tokenizer.chat_template");
        if (gemma4 || g4_turn>=0) {
            c[C_CHAT]=3 | (CHAT_KIND_GEMMA4<<CHAT_KIND_SHIFT) | CHAT_BOS | chat_flags;
            m->gguf.chat_ok=1;
        } else if ((is_bitnet && eot_id>=0 && !gg_str_has(tmpl_k,"<|start_header_id|>") && !gg_str_has(tmpl_k,"<|im_start|>")) ||
                   (eot_id>=0 && (gg_str_has(tmpl_k,"BITNETAssistant:") ||
                                  (gg_str_has(tmpl_k,"capitalize + ': '") && gg_str_has(tmpl_k,"Assistant: "))))) {
            c[C_CHAT]=3 | (CHAT_KIND_BITNET<<CHAT_KIND_SHIFT) | CHAT_BOS | chat_flags;
            m->gguf.chat_ok=1;
        } else if (im_s>=0 && im_e>=0) {
            int has_think=gg_tok_find_any(&m->gg_tok,"<think>")>=0 &&
                          gg_tok_find_any(&m->gg_tok,"</think>")>=0;
            c[C_CHAT]=0 | (has_think?CHAT_THINK:0) | chat_flags;
            m->gguf.chat_ok=1;
        } else if (sh_id>=0 && eh_id>=0 && eot_id>=0) {
            c[C_CHAT]=1 | CHAT_BOS | chat_flags;
            m->gguf.chat_ok=1;
        } else if (inst_s>=0 && inst_e>=0) {
            c[C_CHAT]=3 | (CHAT_KIND_MISTRAL3<<CHAT_KIND_SHIFT) | CHAT_BOS | chat_flags;
            m->gguf.chat_ok=1;
        } else {
            c[C_CHAT]=2 | chat_flags;
            m->gguf.chat_ok=0;
        }
    }
    m->info.file_bytes=size;m->info.family=FAMILY_LLAMA;m->info.layers=c[C_LAYERS];m->info.hidden=d;
    m->info.experts=c[C_EXPERTS];m->info.topk=c[C_TOPK];
    m->gguf.context=(uint32_t)ctx;m->gguf.version=(uint32_t)version;
    m->gguf.metadata_bytes=sizeof *m+nt*(sizeof *m->tensor+sizeof *m->index+sizeof *m->gg_tensor);
    m->gguf.parse_workspace=nk*sizeof *keys;
done:
    if (err && cap) snprintf(err,cap,"%s",why);
    free(keys);
    if (rc==MODEL_META_OK) *out=m; else model_meta_free(m);
    return rc;
#undef GG_KEY
#undef GG_FAIL
}
int model_path_has_gguf_magic(const char *path) {
    return package_identify(path).kind==PKG_GGUF;
}
ModelMetaStatus model_meta_open_local(const char *path, ModelMeta **out, char *err, size_t errcap) {
    if (out && model_path_has_gguf_magic(path)) return gg_meta_open(path,out,err,errcap);
    return model_meta_open(path,out,err,errcap);
}
const ModelGgufInfo *model_meta_gguf_info(const ModelMeta *m) {
    return m && m->gguf.version ? &m->gguf : NULL;
}
const ModelGgufTensor *model_meta_gguf_tensor(const ModelMeta *m, uint32_t i) {
    return model_meta_gguf_info(m) && i<m->h.n_tensors ? &m->gg_tensor[i] : NULL;
}
const MappedFile *model_meta_gguf_mapping(const ModelMeta *m) {
    return model_meta_gguf_info(m) ? &m->mapping : NULL;
}
const Tokenizer *model_meta_gguf_tokenizer(const ModelMeta *m) {
    return model_meta_gguf_info(m) ? &m->gg_tok : NULL;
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

/* ============================================================================
 * Wave ML2: Universal LoRA Loader (PEFT dir / .safetensors & llama.cpp .gguf)
 * ============================================================================ */

static int lora_starts_with(const char *s, const char *p) {
    return strncmp(s, p, strlen(p)) == 0;
}
static int lora_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return sl >= fl && strcmp(s + sl - fl, suf) == 0;
}
static float lora_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

int vkllm_lora_parse_spec(const char *spec, char *path_out, size_t path_cap, float *scale_out, float def_scale) {
    if (!spec || !*spec || !path_out || path_cap == 0) return -1;
    if (scale_out) *scale_out = def_scale;
    const char *col = strrchr(spec, ':');
    if (col && col > spec + 2 && col[1] != '\0' && col[1] != '\\' && col[1] != '/') {
        char *ep = NULL;
        double v = strtod(col + 1, &ep);
        if (ep && *ep == '\0' && isfinite(v)) {
            size_t len = (size_t)(col - spec);
            if (len >= path_cap) len = path_cap - 1;
            memcpy(path_out, spec, len);
            path_out[len] = 0;
            if (scale_out) *scale_out = (float)v;
            return 0;
        }
    }
    snprintf(path_out, path_cap, "%s", spec);
    return 0;
}

void vkllm_lora_free(VkllmLoraAdapter *ad) {
    if (!ad) return;
    for (int i = 0; i < ad->n_mods; i++) {
        free(ad->mods[i].A);
        free(ad->mods[i].B);
    }
    free(ad->mods);
    memset(ad, 0, sizeof *ad);
}

static int lora_map_target(const char *raw_name, int *is_b, char *canon_out, size_t canon_cap,
                           int *out_layer, int *out_role, int *out_expert, int *out_row_sub) {
    *is_b = -1; *out_layer = -1; *out_role = LORA_ROLE_OTHER; *out_expert = -1; *out_row_sub = 0;
    char base[256];
    snprintf(base, sizeof base, "%s", raw_name);

    static const struct { const char *suf; int b; } SUFS[] = {
        { ".lora_A.default.weight", 0 }, { ".lora_B.default.weight", 1 },
        { ".lora_A.weight",         0 }, { ".lora_B.weight",         1 },
        { ".lora_a.weight",         0 }, { ".lora_b.weight",         1 },
        { ".weight.lora_a",         0 }, { ".weight.lora_b",         1 },
        { ".lora_A",                0 }, { ".lora_B",                1 },
        { ".lora_a",                0 }, { ".lora_b",                1 },
    };
    for (size_t i = 0; i < sizeof(SUFS) / sizeof(SUFS[0]); i++) {
        if (lora_ends_with(base, SUFS[i].suf)) {
            base[strlen(base) - strlen(SUFS[i].suf)] = 0;
            *is_b = SUFS[i].b;
            break;
        }
    }
    if (*is_b < 0) return -1;

    const char *s = base;
    if (lora_starts_with(s, "base_model.model.")) s += 17;
    else if (lora_starts_with(s, "base_model.")) s += 11;
    if (lora_starts_with(s, "model.language_model.model.")) s += 27;
    else if (lora_starts_with(s, "model.language_model.")) s += 21;
    else if (lora_starts_with(s, "language_model.model.")) s += 21;
    else if (lora_starts_with(s, "language_model.")) s += 15;
    else if (lora_starts_with(s, "model.")) s += 6;
    else if (lora_starts_with(s, "transformer.")) s += 12;

    if (!strcmp(s, "embed_tokens") || !strcmp(s, "token_embd")) {
        snprintf(canon_out, canon_cap, "embed_tokens.weight");
        return 0;
    }
    if (!strcmp(s, "lm_head") || !strcmp(s, "output")) {
        snprintf(canon_out, canon_cap, "lm_head.weight");
        return 0;
    }

    int layer = -1;
    const char *tail = NULL;
    if (lora_starts_with(s, "layers.") || lora_starts_with(s, "blk.") || lora_starts_with(s, "h.")) {
        const char *num = strchr(s, '.') + 1;
        char *ep = NULL;
        long lv = strtol(num, &ep, 10);
        if (!ep || *ep != '.' || lv < 0 || lv >= MAX_LAYERS) return -1;
        layer = (int)lv;
        tail = ep + 1;
    } else {
        return -1;
    }
    *out_layer = layer;

    /* Strip optional trailing ".weight" from intermediate name */
    char tbuf[192];
    snprintf(tbuf, sizeof tbuf, "%s", tail);
    if (lora_ends_with(tbuf, ".weight")) tbuf[strlen(tbuf) - 7] = 0;

    static const struct { const char *src; const char *dst; int role; } MAP[] = {
        { "self_attn.q_proj",               "self_attn.q_proj.weight",               LORA_ROLE_ATTN_Q },
        { "attn_q",                         "self_attn.q_proj.weight",               LORA_ROLE_ATTN_Q },
        { "self_attn.k_proj",               "self_attn.k_proj.weight",               LORA_ROLE_ATTN_K },
        { "attn_k",                         "self_attn.k_proj.weight",               LORA_ROLE_ATTN_K },
        { "self_attn.v_proj",               "self_attn.v_proj.weight",               LORA_ROLE_ATTN_V },
        { "attn_v",                         "self_attn.v_proj.weight",               LORA_ROLE_ATTN_V },
        { "self_attn.o_proj",               "self_attn.o_proj.weight",               LORA_ROLE_ATTN_O },
        { "attn_output",                    "self_attn.o_proj.weight",               LORA_ROLE_ATTN_O },
        { "self_attn.gate_proj",            "self_attn.gate_proj.weight",            LORA_ROLE_OTHER  },
        { "mlp.gate_proj",                  "mlp.gate_proj.weight",                  LORA_ROLE_MLP_GATE },
        { "ffn_gate",                       "mlp.gate_proj.weight",                  LORA_ROLE_MLP_GATE },
        { "mlp.up_proj",                    "mlp.up_proj.weight",                    LORA_ROLE_MLP_UP },
        { "ffn_up",                         "mlp.up_proj.weight",                    LORA_ROLE_MLP_UP },
        { "mlp.down_proj",                  "mlp.down_proj.weight",                  LORA_ROLE_MLP_DOWN },
        { "ffn_down",                       "mlp.down_proj.weight",                  LORA_ROLE_MLP_DOWN },
        { "mlp.shared_expert.gate_proj",    "mlp.shared_expert.gate_proj.weight",    LORA_ROLE_SH_GATE },
        { "mlp.shared_experts.gate_proj",   "mlp.shared_expert.gate_proj.weight",    LORA_ROLE_SH_GATE },
        { "ffn_gate_shexp",                 "mlp.shared_expert.gate_proj.weight",    LORA_ROLE_SH_GATE },
        { "mlp.shared_expert.up_proj",      "mlp.shared_expert.up_proj.weight",      LORA_ROLE_SH_UP },
        { "mlp.shared_experts.up_proj",     "mlp.shared_expert.up_proj.weight",      LORA_ROLE_SH_UP },
        { "ffn_up_shexp",                   "mlp.shared_expert.up_proj.weight",      LORA_ROLE_SH_UP },
        { "mlp.shared_expert.down_proj",    "mlp.shared_expert.down_proj.weight",    LORA_ROLE_SH_DOWN },
        { "mlp.shared_experts.down_proj",   "mlp.shared_expert.down_proj.weight",    LORA_ROLE_SH_DOWN },
        { "ffn_down_shexp",                 "mlp.shared_expert.down_proj.weight",    LORA_ROLE_SH_DOWN },
        { "linear_attn.in_proj_qkv",        "linear_attn.in_proj_qkv.weight",        LORA_ROLE_LIN_IN },
        { "ssm_in",                         "linear_attn.in_proj_qkv.weight",        LORA_ROLE_LIN_IN },
        { "shortconv.in_proj",              "shortconv.in_proj.weight",              LORA_ROLE_LIN_IN },
        { "linear_attn.out_proj",           "linear_attn.out_proj.weight",           LORA_ROLE_LIN_OUT },
        { "ssm_out",                        "linear_attn.out_proj.weight",           LORA_ROLE_LIN_OUT },
        { "shortconv.out_proj",             "shortconv.out_proj.weight",             LORA_ROLE_LIN_OUT },
        { "linear_attn.in_proj_z",          "linear_attn.in_proj_z.weight",          LORA_ROLE_LIN_Z },
        { "ssm_z",                          "linear_attn.in_proj_z.weight",          LORA_ROLE_LIN_Z },
        { "mlp.latent_in",                  "mlp.latent_in.weight",                  LORA_ROLE_OTHER },
        { "mlp.latent_out",                 "mlp.latent_out.weight",                 LORA_ROLE_OTHER },
    };
    for (size_t i = 0; i < sizeof(MAP) / sizeof(MAP[0]); i++) {
        if (!strcmp(tbuf, MAP[i].src)) {
            snprintf(canon_out, canon_cap, "layers.%d.%s", layer, MAP[i].dst);
            *out_role = MAP[i].role;
            return 0;
        }
    }

    /* Per-expert MoE LoRA: mlp.experts.<E>.{gate_proj|up_proj|down_proj|w1|w3|w2} */
    if (lora_starts_with(tbuf, "mlp.experts.")) {
        char *ep = NULL;
        long ev = strtol(tbuf + 12, &ep, 10);
        if (ep && *ep == '.' && ev >= 0 && ev < 2048) {
            const char *et = ep + 1;
            *out_expert = (int)ev;
            if (!strcmp(et, "gate_proj") || !strcmp(et, "w1")) {
                snprintf(canon_out, canon_cap, "layers.%d.mlp.experts.gate_up_proj", layer);
                *out_row_sub = 1;
                return 0;
            }
            if (!strcmp(et, "up_proj") || !strcmp(et, "w3")) {
                snprintf(canon_out, canon_cap, "layers.%d.mlp.experts.gate_up_proj", layer);
                *out_row_sub = 2;
                return 0;
            }
            if (!strcmp(et, "down_proj") || !strcmp(et, "w2")) {
                snprintf(canon_out, canon_cap, "layers.%d.mlp.experts.down_proj", layer);
                *out_row_sub = 0;
                return 0;
            }
        }
    }
    return -1;
}

typedef struct {
    char target_name[128];
    int layer, role, expert, row_sub;
    int has_a, has_b;
    int a_d0, a_d1, a_dt; /* d0 = rows in file, d1 = cols in file; dt: 0=F32, 1=F16, 2=BF16 */
    int b_d0, b_d1, b_dt;
    const uint8_t *a_ptr, *b_ptr;
    float alpha_override;
    int has_alpha_override;
} LoraPairTmp;

static LoraPairTmp *lora_find_or_add(LoraPairTmp **arr, int *n, int *cap,
                                     const char *canon, int layer, int role, int expert, int row_sub) {
    for (int i = 0; i < *n; i++) {
        if ((*arr)[i].layer == layer && (*arr)[i].role == role &&
            (*arr)[i].expert == expert && (*arr)[i].row_sub == row_sub &&
            !strcmp((*arr)[i].target_name, canon))
            return &(*arr)[i];
    }
    if (*n == *cap) {
        int ncap = *cap ? *cap * 2 : 64;
        LoraPairTmp *na = (LoraPairTmp *)realloc(*arr, (size_t)ncap * sizeof(LoraPairTmp));
        if (!na) return NULL;
        *arr = na;
        *cap = ncap;
    }
    LoraPairTmp *p = &(*arr)[(*n)++];
    memset(p, 0, sizeof *p);
    snprintf(p->target_name, sizeof p->target_name, "%s", canon);
    p->layer = layer; p->role = role; p->expert = expert; p->row_sub = row_sub;
    return p;
}

static void lora_decode_mat_f32(const uint8_t *src, int dt, int d0, int d1, int transpose, float scale, float *dst) {
    for (int r = 0; r < d0; r++) {
        for (int c = 0; c < d1; c++) {
            size_t si = (size_t)r * (size_t)d1 + (size_t)c;
            float v = 0.0f;
            if (dt == 0) { memcpy(&v, src + si * 4u, 4u); }
            else if (dt == 1) { uint16_t h; memcpy(&h, src + si * 2u, 2u); v = exl3_f16_to_f32(h); }
            else if (dt == 2) { uint16_t b; memcpy(&b, src + si * 2u, 2u); v = lora_bf16_to_f32(b); }
            size_t di = transpose ? ((size_t)c * (size_t)d0 + (size_t)r) : si;
            dst[di] = v * scale;
        }
    }
}

static int lora_finalize_pairs(LoraPairTmp *pairs, int np, float default_alpha, int has_default_alpha,
                               int use_rslora, VkllmLoraAdapter *out, char *err, size_t err_cap) {
    out->mods = (VkllmLoraModule *)calloc(np > 0 ? (size_t)np : 1u, sizeof(VkllmLoraModule));
    if (!out->mods) {
        if (err && err_cap) snprintf(err, err_cap, "Out of memory allocating LoRA module table.");
        return -1;
    }
    out->cap_mods = np > 0 ? np : 1;
    out->n_mods = 0;
    out->max_rank = 0;
    out->use_rslora = use_rslora;
    out->base_alpha = default_alpha;

    for (int i = 0; i < np; i++) {
        const LoraPairTmp *p = &pairs[i];
        if (!p->has_a || !p->has_b) continue;
        /* Determine rank r and whether A/B need transpose:
           Standard PEFT & GGUF row-major: A is [r, cols], B is [rows, r]. */
        int a_tr = 0, b_tr = 0, rank = 0, cols = 0, rows = 0;
        if (p->a_d0 == p->b_d1 && p->a_d0 <= 256) {
            rank = p->a_d0; cols = p->a_d1; rows = p->b_d0;
        } else if (p->a_d1 == p->b_d0 && p->a_d1 <= 256) {
            rank = p->a_d1; cols = p->a_d0; rows = p->b_d1; a_tr = 1; b_tr = 1;
        } else if (p->a_d0 == p->b_d0 && p->a_d0 <= 256) {
            rank = p->a_d0; cols = p->a_d1; rows = p->b_d1; b_tr = 1;
        } else if (p->a_d1 == p->b_d1 && p->a_d1 <= 256) {
            rank = p->a_d1; cols = p->a_d0; rows = p->b_d0; a_tr = 1;
        } else {
            continue;
        }
        if (rank < 1 || rank > 256 || rows < 1 || cols < 1) continue;
        float alpha = p->has_alpha_override ? p->alpha_override : (has_default_alpha ? default_alpha : (float)rank);
        float ascale = use_rslora ? (alpha / sqrtf((float)rank)) : (alpha / (float)rank);

        float *A = (float *)malloc((size_t)rank * (size_t)cols * sizeof(float));
        float *B = (float *)malloc((size_t)rows * (size_t)rank * sizeof(float));
        if (!A || !B) {
            free(A); free(B);
            if (err && err_cap) snprintf(err, err_cap, "Out of memory decoding LoRA module '%s'.", p->target_name);
            return -1;
        }
        lora_decode_mat_f32(p->a_ptr, p->a_dt, p->a_d0, p->a_d1, a_tr, ascale, A);
        lora_decode_mat_f32(p->b_ptr, p->b_dt, p->b_d0, p->b_d1, b_tr, 1.0f, B);

        VkllmLoraModule *m = &out->mods[out->n_mods++];
        memset(m, 0, sizeof *m);
        snprintf(m->target_name, sizeof m->target_name, "%s", p->target_name);
        m->layer = p->layer; m->role = p->role; m->expert = p->expert; m->row_sub = p->row_sub;
        m->rank = rank; m->rows = rows; m->cols = cols; m->alpha_scale = ascale;
        m->A = A; m->B = B;
        if (rank > out->max_rank) out->max_rank = rank;
    }
    if (out->n_mods == 0) {
        if (err && err_cap) snprintf(err, err_cap, "No valid LoRA A/B tensor pairs found in '%s'.", out->path);
        return -1;
    }
    return 0;
}

static int lora_load_gguf_file(const char *path, VkllmLoraAdapter *out, char *err, size_t err_cap) {
    MappedFile mf;
    if (map_file(path, &mf) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "Cannot open GGUF LoRA '%s'.", path);
        return -1;
    }
    if (mf.size < 24 || memcmp(mf.base, "GGUF", 4) != 0) {
        unmap_file(&mf);
        if (err && err_cap) snprintf(err, err_cap, "'%s' is not a valid GGUF file.", path);
        return -1;
    }
    const uint8_t *p = mf.base + 4, *end = mf.base + mf.size;
    int bad = 0;
#define LGU(nb) ({ uint64_t _v = 0; if (p + (nb) > end) { bad = 1; } else { for (int _i = 0; _i < (nb); _i++) _v |= (uint64_t)p[_i] << (8 * _i); p += (nb); } _v; })
    uint32_t ver = (uint32_t)LGU(4);
    uint64_t nt = LGU(8), nkv = LGU(8), align = 32;
    if (bad || ver < 2 || nt == 0 || nt > 65536) {
        unmap_file(&mf);
        if (err && err_cap) snprintf(err, err_cap, "'%s': invalid GGUF LoRA header.", path);
        return -1;
    }
    float alpha = 0.0f;
    int has_alpha = 0;
    for (uint64_t i = 0; i < nkv && !bad; i++) {
        uint64_t kl = LGU(8);
        if (bad || kl > (uint64_t)(end - p)) { bad = 1; break; }
        const char *ks = (const char *)p; p += kl;
        uint32_t kt = (uint32_t)LGU(4);
        if (kt == 4 && kl == 17 && !memcmp(ks, "general.alignment", 17)) { align = LGU(4); continue; }
        if (kt == 6 && kl == 18 && !memcmp(ks, "adapter.lora.alpha", 18)) {
            uint32_t raw = (uint32_t)LGU(4);
            memcpy(&alpha, &raw, 4);
            has_alpha = isfinite(alpha) && alpha > 0.0f;
            continue;
        }
        /* Skip KV value */
        if (kt == 8) { uint64_t sl = LGU(8); if (!bad && sl <= (uint64_t)(end - p)) p += sl; else bad = 1; }
        else if (kt == 9) {
            uint32_t et = (uint32_t)LGU(4); uint64_t cnt = LGU(8);
            static const int esz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            for (uint64_t j = 0; j < cnt && !bad; j++) {
                if (et == 8) { uint64_t sl = LGU(8); if (!bad && sl <= (uint64_t)(end - p)) p += sl; else bad = 1; }
                else if (et <= 12 && esz[et] > 0) (void)LGU(esz[et]);
                else bad = 1;
            }
        } else {
            static const int ksz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (kt <= 12 && ksz[kt] > 0) (void)LGU(ksz[kt]); else bad = 1;
        }
    }

    typedef struct { char name[192]; int d0, d1, dt; uint64_t off; } GgT;
    GgT *ts = (GgT *)calloc((size_t)nt, sizeof(GgT));
    int n_ts = 0;
    for (uint64_t i = 0; i < nt && !bad && ts; i++) {
        uint64_t nl = LGU(8);
        if (bad || nl > (uint64_t)(end - p)) { bad = 1; break; }
        char nm[192];
        size_t cl = nl < sizeof(nm) - 1 ? (size_t)nl : sizeof(nm) - 1;
        memcpy(nm, p, cl); nm[cl] = 0; p += nl;
        uint32_t nd = (uint32_t)LGU(4);
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd && d < 4; d++) ne[d] = LGU(8);
        uint32_t gtype = (uint32_t)LGU(4);
        uint64_t off = LGU(8);
        if (bad || nd != 2) continue;
        int dt = (gtype == 0) ? 0 : (gtype == 1) ? 1 : (gtype == 30) ? 2 : -1;
        if (dt < 0) continue;
        snprintf(ts[n_ts].name, sizeof ts[n_ts].name, "%s", nm);
        /* GGUF stores ne[0] contiguously -> row-major shape is [ne[1], ne[0]]. */
        ts[n_ts].d0 = (int)ne[1];
        ts[n_ts].d1 = (int)ne[0];
        ts[n_ts].dt = dt;
        ts[n_ts].off = off;
        n_ts++;
    }
    uint64_t data_base = ((uint64_t)(p - mf.base) + align - 1) / align * align;
#undef LGU

    LoraPairTmp *pairs = NULL;
    int np = 0, cap_p = 0;
    for (int i = 0; i < n_ts && !bad; i++) {
        int is_b = -1, layer = -1, role = LORA_ROLE_OTHER, expert = -1, row_sub = 0;
        char canon[128];
        if (lora_map_target(ts[i].name, &is_b, canon, sizeof canon, &layer, &role, &expert, &row_sub) != 0)
            continue;
        size_t esz = ts[i].dt == 0 ? 4u : 2u;
        uint64_t nbytes = (uint64_t)ts[i].d0 * (uint64_t)ts[i].d1 * (uint64_t)esz;
        if (data_base + ts[i].off + nbytes > mf.size) continue;
        LoraPairTmp *pr = lora_find_or_add(&pairs, &np, &cap_p, canon, layer, role, expert, row_sub);
        if (!pr) { bad = 1; break; }
        if (is_b) { pr->has_b = 1; pr->b_d0 = ts[i].d0; pr->b_d1 = ts[i].d1; pr->b_dt = ts[i].dt; pr->b_ptr = mf.base + data_base + ts[i].off; }
        else      { pr->has_a = 1; pr->a_d0 = ts[i].d0; pr->a_d1 = ts[i].d1; pr->a_dt = ts[i].dt; pr->a_ptr = mf.base + data_base + ts[i].off; }
    }

    int rc = bad ? -1 : lora_finalize_pairs(pairs, np, alpha, has_alpha, 0, out, err, err_cap);
    if (bad && err && err_cap && !err[0]) snprintf(err, err_cap, "'%s': malformed GGUF LoRA file.", path);
    free(pairs); free(ts); unmap_file(&mf);
    return rc;
}

static int lora_load_safetensors_file(const char *st_path, const char *cfg_path,
                                      VkllmLoraAdapter *out, char *err, size_t err_cap) {
    float default_alpha = 0.0f;
    int has_alpha = 0, use_rslora = 0;
    cJSON *cfg_root = NULL;
    if (cfg_path && *cfg_path) {
        FILE *cf = fopen_utf8(cfg_path, "rb");
        if (cf) {
            if (fseek(cf, 0, SEEK_END) == 0) {
                long sz = ftell(cf);
                if (sz > 0 && sz < (4L << 20)) {
                    rewind(cf);
                    char *buf = (char *)malloc((size_t)sz + 1u);
                    if (buf) {
                        size_t nr = fread(buf, 1, (size_t)sz, cf);
                        buf[nr] = 0;
                        cfg_root = cJSON_Parse(buf);
                        free(buf);
                    }
                }
            }
            fclose(cf);
        }
    }
    const cJSON *alpha_pat = NULL;
    if (cfg_root && cJSON_IsObject(cfg_root)) {
        const cJSON *ja = cJSON_GetObjectItemCaseSensitive(cfg_root, "lora_alpha");
        if (cJSON_IsNumber(ja) && ja->valuedouble > 0.0) { default_alpha = (float)ja->valuedouble; has_alpha = 1; }
        const cJSON *jrs = cJSON_GetObjectItemCaseSensitive(cfg_root, "use_rslora");
        if (cJSON_IsTrue(jrs)) use_rslora = 1;
        alpha_pat = cJSON_GetObjectItemCaseSensitive(cfg_root, "alpha_pattern");
        if (!cJSON_IsObject(alpha_pat)) alpha_pat = NULL;
    }

    MappedFile mf;
    if (map_file(st_path, &mf) != 0 || mf.size < 8) {
        cJSON_Delete(cfg_root);
        if (err && err_cap) snprintf(err, err_cap, "Cannot open PEFT safetensors file '%s'.", st_path);
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, mf.base, 8);
    if (hdr_len == 0 || hdr_len > mf.size - 8 || hdr_len > (64ull << 20)) {
        unmap_file(&mf); cJSON_Delete(cfg_root);
        if (err && err_cap) snprintf(err, err_cap, "Invalid safetensors header in '%s'.", st_path);
        return -1;
    }
    cJSON *root = cJSON_ParseWithLength((const char *)(mf.base + 8), (size_t)hdr_len);
    if (!root || !cJSON_IsObject(root)) {
        cJSON_Delete(root); unmap_file(&mf); cJSON_Delete(cfg_root);
        if (err && err_cap) snprintf(err, err_cap, "Malformed safetensors JSON header in '%s'.", st_path);
        return -1;
    }
    uint64_t data_base = 8 + hdr_len;
    LoraPairTmp *pairs = NULL;
    int np = 0, cap_p = 0;

    for (cJSON *it = root->child; it; it = it->next) {
        if (!it->string || !strcmp(it->string, "__metadata__") || !cJSON_IsObject(it)) continue;
        const cJSON *jdt = cJSON_GetObjectItemCaseSensitive(it, "dtype");
        const cJSON *jsh = cJSON_GetObjectItemCaseSensitive(it, "shape");
        const cJSON *jof = cJSON_GetObjectItemCaseSensitive(it, "data_offsets");
        if (!cJSON_IsString(jdt) || !cJSON_IsArray(jsh) || !cJSON_IsArray(jof) ||
            cJSON_GetArraySize(jsh) != 2 || cJSON_GetArraySize(jof) != 2) continue;
        int dt = !strcmp(jdt->valuestring, "F32") ? 0 : !strcmp(jdt->valuestring, "F16") ? 1 :
                 !strcmp(jdt->valuestring, "BF16") ? 2 : -1;
        if (dt < 0) continue;
        int d0 = (int)cJSON_GetArrayItem(jsh, 0)->valuedouble;
        int d1 = (int)cJSON_GetArrayItem(jsh, 1)->valuedouble;
        uint64_t off0 = (uint64_t)cJSON_GetArrayItem(jof, 0)->valuedouble;
        uint64_t off1 = (uint64_t)cJSON_GetArrayItem(jof, 1)->valuedouble;
        size_t esz = dt == 0 ? 4u : 2u;
        if (d0 <= 0 || d1 <= 0 || off1 < off0 || off1 - off0 < (uint64_t)d0 * (uint64_t)d1 * esz ||
            data_base + off1 > mf.size) continue;

        int is_b = -1, layer = -1, role = LORA_ROLE_OTHER, expert = -1, row_sub = 0;
        char canon[128];
        if (lora_map_target(it->string, &is_b, canon, sizeof canon, &layer, &role, &expert, &row_sub) != 0)
            continue;
        LoraPairTmp *pr = lora_find_or_add(&pairs, &np, &cap_p, canon, layer, role, expert, row_sub);
        if (!pr) break;
        if (alpha_pat && !pr->has_alpha_override) {
            for (const cJSON *ap = alpha_pat->child; ap; ap = ap->next) {
                if (ap->string && cJSON_IsNumber(ap) && strstr(it->string, ap->string)) {
                    pr->alpha_override = (float)ap->valuedouble;
                    pr->has_alpha_override = 1;
                    break;
                }
            }
        }
        if (is_b) { pr->has_b = 1; pr->b_d0 = d0; pr->b_d1 = d1; pr->b_dt = dt; pr->b_ptr = mf.base + data_base + off0; }
        else      { pr->has_a = 1; pr->a_d0 = d0; pr->a_d1 = d1; pr->a_dt = dt; pr->a_ptr = mf.base + data_base + off0; }
    }

    int rc = lora_finalize_pairs(pairs, np, default_alpha, has_alpha, use_rslora, out, err, err_cap);
    free(pairs);
    cJSON_Delete(root);
    unmap_file(&mf);
    cJSON_Delete(cfg_root);
    return rc;
}

int vkllm_lora_load(const char *path, float user_scale, VkllmLoraAdapter *out, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!path || !*path || !out) {
        if (err && err_cap) snprintf(err, err_cap, "Invalid LoRA adapter path.");
        return -1;
    }
    memset(out, 0, sizeof *out);
    snprintf(out->path, sizeof out->path, "%s", path);
    out->user_scale = user_scale;

    /* Check if path is a PEFT directory containing adapter_model.safetensors */
    char st_cand[1152], cfg_cand[1152];
    size_t plen = strlen(path);
    while (plen > 1 && (path[plen - 1] == '/' || path[plen - 1] == '\\')) plen--;
    snprintf(st_cand, sizeof st_cand, "%.*s/adapter_model.safetensors", (int)plen, path);
    snprintf(cfg_cand, sizeof cfg_cand, "%.*s/adapter_config.json", (int)plen, path);
    if (file_size_utf8(st_cand) > 0) {
        int rc = lora_load_safetensors_file(st_cand, file_size_utf8(cfg_cand) > 0 ? cfg_cand : NULL, out, err, err_cap);
        if (rc != 0) vkllm_lora_free(out);
        return rc;
    }

    /* Check GGUF magic */
    if (model_path_has_gguf_magic(path)) {
        int rc = lora_load_gguf_file(path, out, err, err_cap);
        if (rc != 0) vkllm_lora_free(out);
        return rc;
    }

    /* Otherwise treat as standalone .safetensors file (look for sibling adapter_config.json) */
    const char *sl1 = strrchr(path, '/'), *sl2 = strrchr(path, '\\');
    const char *sl = (sl2 && (!sl1 || sl2 > sl1)) ? sl2 : sl1;
    if (sl) snprintf(cfg_cand, sizeof cfg_cand, "%.*s/adapter_config.json", (int)(sl - path), path);
    else snprintf(cfg_cand, sizeof cfg_cand, "adapter_config.json");
    int rc = lora_load_safetensors_file(path, file_size_utf8(cfg_cand) > 0 ? cfg_cand : NULL, out, err, err_cap);
    if (rc != 0) vkllm_lora_free(out);
    return rc;
}
