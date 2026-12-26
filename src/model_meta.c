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
    if ((t->type == WT_Q3 || t->type == WT_Q2A) && cols % (8 * QBLOCK)) return 0;
    if (weight_is_rp((int)t->type) && (cols < 8 * QBLOCK || cols % (8 * QBLOCK) || rows < 4 || rows % 4)) return 0;
    if (t->type == WT_Q8A64 && t->ndim != 2) return 0;
    uint64_t rb = weight_row_bytes((int)t->type, (int)cols);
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
    int affine64=0, other_encoding=0;
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        const VkllmTensor *t = &m->tensor[i];
        affine64 |= t->type == WT_Q8A64;
        other_encoding |= t->type != WT_Q8A64 && t->type != WT_F32 && t->type != WT_I64;
        if (!valid_name(t->name)) FAIL(MODEL_META_MALFORMED, "invalid tensor name");
        if (t->type > WT_Q8A64 && !weight_is_rp((int)t->type)) FAIL(MODEL_META_UNSUPPORTED, "unknown tensor encoding");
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
enum { GG_T_F32=0, GG_T_F16=1, GG_T_Q4_0=2, GG_T_Q8_0=8, GG_T_Q4_K=12, GG_T_Q6_K=14 };

/* Q4_K and Q6_K retain their native block layout inside the mapping. */
enum { GG_META_CAP=64u<<20, GG_KEYS_CAP=4096, GG_TENSORS_CAP=2048, GG_VOCAB=128256 };
#define GG_MAPPING_CAP (UINT64_C(64)<<30)
#define GG_CONVERT_CAP (UINT64_C(16)<<30)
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
static int gg_uint(const GgKey *k, unsigned min, unsigned max, int *out) {
    if (!k || k->type!=GG_U32) return 0;
    uint32_t v=(uint32_t)gg_le(k->data,4);
    if (v<min || v>max) return 0;
    *out=(int)v;return 1;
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
    static const char *const handled[]={
        "llama.context_length","llama.embedding_length","llama.block_count","llama.feed_forward_length",
        "llama.attention.head_count","llama.attention.head_count_kv","llama.attention.causal",
        "llama.attention.key_length","llama.attention.value_length","llama.attention.layer_norm_rms_epsilon",
        "llama.vocab_size","llama.rope.dimension_count","llama.rope.freq_base",
        "llama.rope.scaling.type","llama.rope.scaling.factor","llama.rope.scaling.original_context_length",
        "llama.rope.scaling.finetuned",
        "tokenizer.ggml.model","tokenizer.ggml.pre","tokenizer.ggml.tokens","tokenizer.ggml.token_type",
        "tokenizer.ggml.merges","tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id","tokenizer.ggml.eom_token_id","tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id","tokenizer.ggml.add_bos_token","tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_space_prefix","tokenizer.ggml.remove_extra_whitespaces",
    };
    if (!strncmp(key,"split.",6)) return 0;
    if (lfm3 && (!strcmp(key,"llama.rope.freq_base_swa") ||
                 !strcmp(key,"llama.attention.sliding_window") ||
                 !strcmp(key,"llama.attention.sliding_window_pattern"))) return 1;
    if (lfm2 && (!strcmp(key,"llama.shortconv.l_cache") ||
                 !strcmp(key,"tokenizer.ggml.add_sep_token"))) return 1;
    /* Descriptive metadata is length/type validated but cannot select math. */
    if (strncmp(key,"llama.",6) && strncmp(key,"tokenizer.ggml.",15)) return 1;
    for (size_t i=0;i<sizeof handled/sizeof *handled;++i)
        if (!strcmp(key,handled[i])) return 1;
    return 0;
}

static int gg_tensor_name(const char *s, const VkllmHeader *h, int qwen3, int lfm2, int lfm3,
                          char name[96], unsigned *cols, unsigned *rows,
                          int *vector, int *float_only) {
    const int32_t *c=h->cfg;
    int d=c[C_HIDDEN],i=c[C_INTER],v=c[C_VOCAB],kv=c[C_KV_HEADS]*c[C_HEAD_DIM];
    *vector=*float_only=0;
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
    int q=c[C_HEADS]*c[C_HEAD_DIM];
    int conv=lfm2 && h->layer_types[l]==0;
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
    if (!conv && (qwen3 || lfm2) && (!strcmp(p,"attn_q_norm.weight") || !strcmp(p,"attn_k_norm.weight"))) {
        snprintf(name,96,"layers.%d.self_attn.%c_norm.weight",l,p[5]);
        *cols=(unsigned)c[C_HEAD_DIM];*rows=1;*vector=1;return 1;
    }
    int qr[]={1,1,q,kv,kv,d,i,i,d};
    for (unsigned j=0;j<sizeof src/sizeof *src;++j) if (!strcmp(p,src[j])) {
        if (conv && j>=2 && j<=5) return 0;
        snprintf(name,96,"layers.%d.%s",l,dst[j]);*vector=j<2;
        *cols=(unsigned)(j==8?i:j==5?q:d);*rows=(unsigned)qr[j];return 1;
    }
    return 0;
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
    int lfm3=gg_match(architecture,"lfm3");
    int qwen3=gg_match(architecture,"qwen3"), lfm2=lfm3 || gg_match(architecture,"lfm2");
    if (!qwen3 && !lfm2 && !gg_match(architecture,"llama"))
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF accepts Llama-3, dense Qwen3, dense LFM2 or dense LFM3 text models");
    for (uint32_t j=0;j<nk;++j) {
        char *key=keys[j].key;
        int llama_key=!strncmp(key,"llama.",6), qwen_key=!strncmp(key,"qwen3.",6),
            lfm2_key=!strncmp(key,"lfm2.",5), lfm3_key=!strncmp(key,"lfm3.",5),
            lfm_key=lfm2_key || lfm3_key;
        if ((llama_key && (qwen3 || lfm2)) || (qwen_key && !qwen3) ||
            (lfm2_key && (!lfm2 || lfm3)) || (lfm3_key && !lfm3))
            GG_FAIL(MODEL_META_MALFORMED,"mixed GGUF architectures");
        if (lfm_key) {
            size_t suffix=strlen(key+5)+1;
            if (6+suffix>sizeof keys[j].key)
                GG_FAIL(MODEL_META_MALFORMED,"GGUF architecture metadata key is too long");
            memmove(key+6,key+5,suffix);
        }
        if (qwen_key || lfm_key) memcpy(key,"llama.",6);
    }
    m->gguf.qwen3=qwen3;
    m->gguf.lfm2=lfm2;
    m->gguf.lfm3=lfm3;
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
            /* Raw only: bound opaque template bytes, never parse or run them. */
            if (keys[j].type!=GG_STRING || keys[j].bytes>(256u<<10)-template_bytes)
                GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF chat template metadata exceeds opaque raw-route bounds");
            template_bytes+=keys[j].bytes;
        }
    }
#define GG_KEY(name) gg_find(keys,(uint32_t)nk,name)
    const GgKey *model_kind=GG_KEY("general.type");
    if (model_kind && !gg_match(model_kind,"model"))
        GG_FAIL(MODEL_META_UNSUPPORTED,"direct GGUF requires a complete model");
    if (!gg_match(GG_KEY("tokenizer.ggml.model"),"gpt2") ||
        !gg_match(GG_KEY("tokenizer.ggml.pre"),lfm2?"lfm2":qwen3?"qwen2":"llama-bpe"))
        GG_FAIL(MODEL_META_UNSUPPORTED,"expected matching GPT-2 byte BPE tokenizer and pre-tokenizer");
    int al=32,qversion=2,ctx=0;
    const GgKey *kv=GG_KEY("general.alignment");
    if ((kv && !gg_uint(kv,32,4096,&al)) || (al&(al-1)))
        GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF tensor alignment");
    kv=GG_KEY("general.quantization_version");
    if (kv && !gg_uint(kv,2,2,&qversion))
        GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF quantization version");
    VkllmHeader *h=&m->h;
    int32_t *c=h->cfg;
    /* Synthetic in-memory engine descriptor, not a native header or identity. */
    memcpy(h->magic,"GGUFLLM3",8);h->version=0;h->n_tensors=(uint32_t)nt;
    c[C_FAMILY]=FAMILY_LLAMA;c[C_PLE_LAYER]=-1;c[C_CHAT]=lfm2?0:2;
    if (!gg_uint(GG_KEY("llama.context_length"),1,262144,&ctx) ||
        !gg_uint(GG_KEY("llama.embedding_length"),32,8192,&c[C_HIDDEN]) ||
        !gg_uint(GG_KEY("llama.block_count"),1,128,&c[C_LAYERS]) ||
        !gg_uint(GG_KEY("llama.feed_forward_length"),32,49152,&c[C_INTER]) ||
        !gg_uint(GG_KEY("llama.attention.head_count"),1,128,&c[C_HEADS]) ||
        !gg_float(GG_KEY("llama.attention.layer_norm_rms_epsilon"),1e-12f,1.0f,&h->rms_eps))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid or unsupported dense GGUF dimensions/RMS norm/context");
    int d=c[C_HIDDEN],nh=c[C_HEADS],hd=d/nh,causal;
    int vocab=lfm3?128000:lfm2?65536:qwen3?151936:GG_VOCAB;
    if (qwen3 && (!gg_uint(GG_KEY("llama.attention.key_length"),128,128,&hd) ||
        !GG_KEY("llama.attention.value_length") || !GG_KEY("llama.attention.head_count_kv") ||
        !GG_KEY("llama.rope.freq_base")))
        GG_FAIL(MODEL_META_UNSUPPORTED,"dense Qwen3 requires explicit 128-wide attention geometry and RoPE base");
    c[C_HEAD_DIM]=hd;c[C_KV_HEADS]=nh;c[C_ROT_DIM]=hd;c[C_VOCAB]=vocab;
    if ((!qwen3 && d%nh) || hd<2 || hd>512 || hd%2 || d%QBLOCK || c[C_INTER]%QBLOCK ||
        !gg_flag(GG_KEY("llama.attention.causal"),1,&causal) || !causal)
        GG_FAIL(MODEL_META_UNSUPPORTED,"noncausal or unsupported GGUF head/block geometry");
    kv=GG_KEY("llama.attention.head_count_kv");
    int attention=c[C_LAYERS];
    if (lfm2) {
        if (!gg_uint(GG_KEY("llama.shortconv.l_cache"),1,64,&c[C_CONV_K]) ||
            !gg_lfm2_layers(kv,h,&attention))
            GG_FAIL(MODEL_META_UNSUPPORTED,"dense Liquid GGUF requires bounded short convolution and per-layer KV counts with uniform attention grouping");
    } else if ((kv && !gg_uint(kv,1,(unsigned)nh,&c[C_KV_HEADS])) || nh%c[C_KV_HEADS])
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid GGUF KV grouping");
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
    const char *head_keys[]={"llama.attention.key_length","llama.attention.value_length","llama.rope.dimension_count"};
    for (size_t i=0;i<sizeof head_keys/sizeof *head_keys;++i) {
        kv=GG_KEY(head_keys[i]);
        if (kv && !gg_uint(kv,(unsigned)hd,(unsigned)hd,&tmp))
            GG_FAIL(MODEL_META_UNSUPPORTED,"nonuniform or partial RoPE head dimensions are unsupported");
    }
    kv=GG_KEY("llama.vocab_size");
    if (kv && !gg_uint(kv,(unsigned)vocab,(unsigned)vocab,&tmp))
        GG_FAIL(MODEL_META_UNSUPPORTED,"noncanonical dense GGUF vocabulary size");
    h->rope_theta=10000.0f;
    kv=GG_KEY("llama.rope.freq_base");
    if (kv && !gg_float(kv,1.0f,1e12f,&h->rope_theta))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid RoPE frequency base");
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
    if (!lfm2) memset(h->layer_types,1,(size_t)c[C_LAYERS]);

    int bos,eos,bos_white,extra;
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
    } else if (qwen3) {
        bos=151643;
        kv=GG_KEY("tokenizer.ggml.bos_token_id");
        if ((kv && !gg_uint(kv,151643,151643,&bos)) ||
            !gg_uint(GG_KEY("tokenizer.ggml.eos_token_id"),151643,151645,&eos) || eos==151644 ||
            !gg_flag(GG_KEY("tokenizer.ggml.add_bos_token"),0,&bos_white) || bos_white)
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Qwen3 BOS/EOS metadata");
    } else if (!gg_uint(GG_KEY("tokenizer.ggml.bos_token_id"),128000,128000,&bos) ||
               !gg_uint(GG_KEY("tokenizer.ggml.eos_token_id"),128001,GG_VOCAB-1,&eos) ||
               !gg_flag(GG_KEY("tokenizer.ggml.add_bos_token"),1,&bos_white))
        GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Llama-3 BOS/EOS metadata");
    if (!gg_flag(GG_KEY("tokenizer.ggml.add_eos_token"),0,&extra) || extra ||
        !gg_flag(GG_KEY("tokenizer.ggml.add_space_prefix"),0,&extra) || extra ||
        !gg_flag(GG_KEY("tokenizer.ggml.remove_extra_whitespaces"),0,&extra) || extra)
        GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF text normalization or automatic EOS");
    if (bos_white) c[C_CHAT]|=CHAT_RAW_BOS;
    if (lfm2 && bos_white) c[C_CHAT]|=CHAT_BOS;
    c[C_BOS]=bos;c[C_EOS]=eos;

    for (uint32_t j=0;j<nt;++j) {
        VkllmTensor *t=&m->tensor[j];
        ModelGgufTensor *g=&m->gg_tensor[j];
        uint64_t nd,cols,rows=1,typ,off;
        size_t len=0;char name[96];unsigned cr,rr;int vector,float_only;
        const uint8_t *s=gg_string(&r,sizeof name-1,&len);
        if (!gg_name(name,sizeof name,s,len) || !gg_num(&r,4,&nd) || nd<1 || nd>2 ||
            !gg_num(&r,8,&cols) || (nd==2 && !gg_num(&r,8,&rows)) || !gg_num(&r,4,&typ) || !gg_num(&r,8,&off))
            GG_FAIL(MODEL_META_MALFORMED,"invalid or truncated GGUF tensor descriptor");
        if (!gg_tensor_name(name,h,qwen3,lfm2,lfm3,t->name,&cr,&rr,&vector,&float_only)) {
            snprintf(detail,sizeof detail,"unsupported tensor for GGUF architecture or layer type: %s",name);
            GG_FAIL(MODEL_META_UNSUPPORTED,detail);
        }
        if ((vector?1u:2u)!=nd || cols!=cr || rows!=rr || off%(unsigned)al) {
            snprintf(detail,sizeof detail,"GGUF tensor shape or start alignment mismatch: %s",name);
            GG_FAIL(MODEL_META_MALFORMED,detail);
        }
        if (float_only && typ!=GG_T_F32 && typ!=GG_T_F16)
            GG_FAIL(MODEL_META_UNSUPPORTED,"LFM2 short-convolution filters require F32 or F16 weights");
        if (typ==GG_T_F32) t->type=WT_F32;
        else if (typ==GG_T_F16) t->type=WT_F32;
        else if (typ==GG_T_Q4_0 && !vector) {t->type=WT_Q4;++m->gguf.q4_tensors;}
        else if (typ==GG_T_Q8_0 && !vector) {t->type=WT_Q8;++m->gguf.q8_tensors;}
        else if ((typ==GG_T_Q4_K || typ==GG_T_Q6_K) && !vector && cols%256==0) {
            t->type=typ==GG_T_Q4_K ? WT_GG_Q4_K : WT_GG_Q6_K;
            if (typ==GG_T_Q4_K) ++m->gguf.q4_k_tensors;
            else ++m->gguf.q6_k_tensors;
        } else GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported GGUF tensor type or block width (K matrices require 256-column groups)");
        t->ndim=(uint32_t)nd;t->offset=off;
        if (vector) t->shape[0]=cols;
        else { t->shape[0]=rows;t->shape[1]=cols; }
        t->nbytes=(uint64_t)weight_row_bytes((int)t->type,(int)cols)*rows;
        if (typ==GG_T_Q4_K || typ==GG_T_Q6_K)
            g->source_bytes=(cols/256)*(typ==GG_T_Q4_K?144u:210u)*rows;
        else g->source_bytes=typ==GG_T_F16?cols*rows*2:t->nbytes;
        g->ggml_type=(uint32_t)typ;g->converted_offset=UINT64_MAX;
        if (!valid_shape(t) || g->source_bytes>size)
            GG_FAIL(MODEL_META_MALFORMED,"invalid GGUF packed tensor size");
        if (typ!=GG_T_F32 && typ!=GG_T_Q4_K && typ!=GG_T_Q6_K) {
            uint64_t at=(m->gguf.converted_bytes+63u)&~UINT64_C(63);
            if (at>GG_CONVERT_CAP || t->nbytes>GG_CONVERT_CAP-at || at+t->nbytes>SIZE_MAX)
                GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF converted row arena exceeds 16 GiB safety cap");
            g->converted_offset=at;
            m->gguf.converted_bytes=at+t->nbytes;
        }
        m->index[j]=t;
    }
    if (!lfm2 && !m->gguf.q4_tensors && !m->gguf.q8_tensors && !m->gguf.q4_k_tensors && !m->gguf.q6_k_tensors)
        GG_FAIL(MODEL_META_UNSUPPORTED,"no Q4_0/Q8_0/Q4_K/Q6_K matrix in GGUF model");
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
    const VkllmTensor *factors=model_meta_find(m,"gguf.rope_factors");
    if (qwen3 && factors) GG_FAIL(MODEL_META_UNSUPPORTED,"unexpected Qwen3 frequency tensor");
    if (linear && factors) GG_FAIL(MODEL_META_UNSUPPORTED,"cannot combine linear RoPE and llama3 frequency tensors");
    if (!model_meta_find(m,"embed_tokens.weight") || !model_meta_find(m,"norm.weight"))
        GG_FAIL(MODEL_META_MALFORMED,"GGUF embedding or final norm missing");
    int layer_tensors=lfm2?8*(c[C_LAYERS]-attention)+11*attention:(qwen3?11:9)*c[C_LAYERS];
    if (lfm3) {
        layer_tensors+=2*c[C_LAYERS]+attention;
        if (!factors) GG_FAIL(MODEL_META_MALFORMED,"LFM3 full-attention RoPE factors missing");
    }
    if (nt!=(uint64_t)(layer_tensors+2+(factors!=NULL)+(model_meta_find(m,"lm_head.weight")!=NULL)))
        GG_FAIL(MODEL_META_MALFORMED,"one or more required GGUF layer tensors missing");
    /* A strict per-layer name grammar with unique names plus the exact
       count above proves each mandatory slot exists. Omitted output ties
       logically to token_embd; overlapping named file ranges are rejected. */

    const GgKey *tokens=GG_KEY("tokenizer.ggml.tokens"), *types=GG_KEY("tokenizer.ggml.token_type"),
                *merges=GG_KEY("tokenizer.ggml.merges");
    if (!tokens || tokens->type!=GG_ARRAY || tokens->elem!=GG_STRING || tokens->count!=(uint32_t)vocab ||
        !types || types->type!=GG_ARRAY || types->elem!=GG_I32 || types->count!=(uint32_t)vocab ||
        !merges || merges->type!=GG_ARRAY || merges->elem!=GG_STRING ||
        (qwen3 && merges->count!=151387) ||
        (lfm3 && merges->count!=293320) ||
        tok_load_gguf_bpe(&m->gg_tok,lfm3?TOK_GGUF_BPE_LFM3:lfm2?TOK_GGUF_BPE_LFM2:qwen3?TOK_GGUF_BPE_QWEN3:TOK_GGUF_BPE_LLAMA3,
                            &m->gg_text,&m->gguf.tokenizer_bytes,tokens->data,tokens->bytes,
                            types->data,types->bytes,merges->data,merges->bytes,(uint32_t)merges->count))
        GG_FAIL(MODEL_META_UNSUPPORTED,"invalid or unsupported GGUF byte BPE vocabulary/types/merges");
    if (lfm2) {
        kv=GG_KEY("tokenizer.ggml.padding_token_id");
        unsigned pad=lfm3?124893:0;
        if ((kv && !gg_uint(kv,pad,pad,&tmp)) ||
            GG_KEY("tokenizer.ggml.unknown_token_id") || GG_KEY("tokenizer.ggml.eom_token_id"))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Liquid padding, unknown or EOM token");
        kv=GG_KEY("tokenizer.ggml.eot_token_id");
        if (kv && !gg_uint(kv,(unsigned)eos,(unsigned)eos,&tmp))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unexpected Liquid EOT token");
    } else if (qwen3) {
        kv=GG_KEY("tokenizer.ggml.padding_token_id");
        if ((kv && (!gg_uint(kv,151643,151654,&tmp) || (tmp!=151643 && tmp!=151654))) ||
            GG_KEY("tokenizer.ggml.unknown_token_id") || GG_KEY("tokenizer.ggml.eom_token_id"))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unsupported Qwen3 padding, unknown or EOM token");
        kv=GG_KEY("tokenizer.ggml.eot_token_id");
        if (kv && !gg_uint(kv,151645,151645,&tmp))
            GG_FAIL(MODEL_META_UNSUPPORTED,"unexpected Qwen3 EOT token");
    } else {
        int end=tok_gguf_llama3_special(&m->gg_tok,"<|end_of_text|>"),
            turn=tok_gguf_llama3_special(&m->gg_tok,"<|eot_id|>"),
            eom=tok_gguf_llama3_special(&m->gg_tok,"<|eom_id|>");
        if (tok_gguf_llama3_special(&m->gg_tok,"<|begin_of_text|>")!=bos || end<0 || turn<0 ||
            (eos!=end && eos!=turn && eos!=eom))
            GG_FAIL(MODEL_META_UNSUPPORTED,"GGUF EOS/BOS metadata disagrees with Llama-3 special tokens");
        kv=GG_KEY("tokenizer.ggml.eot_token_id");
        if (kv && (!gg_uint(kv,128000,GG_VOCAB-1,&tmp) || tmp!=turn))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Llama-3 EOT id");
        kv=GG_KEY("tokenizer.ggml.eom_token_id");
        if (kv && (!gg_uint(kv,128000,GG_VOCAB-1,&tmp) || tmp!=eom))
            GG_FAIL(MODEL_META_UNSUPPORTED,"invalid Llama-3 EOM id");
        const char *other_ids[]={"tokenizer.ggml.padding_token_id","tokenizer.ggml.unknown_token_id"};
        for (size_t i=0;i<sizeof other_ids/sizeof *other_ids;++i) {
            kv=GG_KEY(other_ids[i]);
            if (kv && !gg_uint(kv,128000,GG_VOCAB-1,&tmp))
                GG_FAIL(MODEL_META_UNSUPPORTED,"invalid optional Llama-3 special id");
        }
    }
    m->info.file_bytes=size;m->info.family=FAMILY_LLAMA;m->info.layers=c[C_LAYERS];m->info.hidden=d;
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
