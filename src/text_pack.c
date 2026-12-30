/* VKTXT001. File offsets are little endian, payloads retain source dtypes.
   Both the directory CRC and the tokenizer CRC are always checked. */
#include "text_pack.h"
#include "model_hash.h"
#include "package_identity.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HEADER=128, ENTRY=256 };
typedef struct { TextTensor t; int claimed; } Index;
struct TextPack {
    MappedFile map;
    MappedHints *hints;
    size_t hints_bytes;
    Index *index;
    size_t tok_size, n, used;
    unsigned family;
    int is_cascade;
};

static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static uint64_t u64(const uint8_t *p) { return u32(p) | ((uint64_t)u32(p+4)<<32); }

static int stop_pack_hash(void *unused)
{
    (void)unused;
    return ctrlc_pressed();
}

int tp_matches_sha256(const TextPack *p, uint64_t bytes, const uint8_t digest[32])
{
    uint8_t actual[32];
    return p && digest && p->map.size == bytes &&
           !model_sha256(&p->map, actual, stop_pack_hash, NULL) &&
           memcmp(actual, digest, sizeof(actual)) == 0;
}

static int match_crc(const uint8_t *p,uint64_t n,uint32_t want) {
    uint32_t crc=UINT32_MAX, table[256];
    for(unsigned i=0;i<256;i++) {
        uint32_t x=i;
        for(int j=0;j<8;j++) x=(x>>1)^((x&1)?0xedb88320u:0);
        table[i]=x;
    }
    while(n) {
        if (ctrlc_pressed()) return 0;
        size_t step=n>1048576?1048576:(size_t)n;
        n-=step;
        while(step--) crc=(crc>>8)^table[(crc^*p++)&255];
    }
    return ~crc==want;
}

static int cmp(const void *a,const void *b) {
    return strcmp(((const Index *)a)->t.name,((const Index *)b)->t.name);
}
static int zeroes(const uint8_t *s,size_t n) {
    for (size_t i=0;i<n;i++) if (s[i]) return 0;
    return 1;
}

void tp_close(TextPack *p) {
    if (!p) return;
    mapped_hints_close(p->hints);
    free(p->index);
    if (p->map.base) unmap_file(&p->map);
    free(p);
}

int tp_probe(const char *path,int *family_out,int *native_out) {
    PackageIdentity id=package_identify(path);
    if (family_out) *family_out=id.text_family;
    if (native_out) *native_out=id.status==PKG_RECOGNIZED && id.kind==PKG_TEXT && !id.legacy;
    if (id.kind!=PKG_TEXT) return 0;
    return id.status==PKG_RECOGNIZED ? 1 : -1;
}

TextPack *tp_open(const char *path,int verify,char *err,size_t cap) {
    TextPack *p=calloc(1,sizeof *p);
    uint16_t endian=1;
#define FAIL(msg) do { if (err && cap) snprintf(err,cap,"%s",msg); tp_close(p); return NULL; } while (0)
    if (!p || sizeof(size_t)<8 || !*(uint8_t *)&endian || sizeof(float)!=4)
        FAIL("need a little-endian 64-bit build and memory for the directory");
    if (map_file(path,&p->map)) FAIL("could not map text model file");
    const uint8_t *h=p->map.base;
    uint64_t extent=p->map.size;
    int legacy=extent>=8 && !memcmp(h,"VKTXT001",8);
    int native=extent>=8 && !memcmp(h,"VKLLM001",8);
    if (extent<HEADER || extent>(UINT64_C(1)<<40) || (!legacy && !native) ||
        u32(h+8)!=(legacy?1u:TP_NATIVE_VERSION) || u32(h+20)!=ENTRY ||
        u64(h+48)!=extent || !zeroes(h+104,24))
        FAIL("expected a complete VKTXT001 or VKLLM001 version 4 text model");
    p->family=u32(h+12);
    p->n=u32(h+16);
    uint64_t tok=u64(h+32), dir=u64(h+40), payload=u64(h+56);
    switch (p->family) {
    case TP_LIGHTNING:
        /* Same physical layout. The second revision is Cascade-3 BF16 quantized
           into this pack; the Vulkan path does not distinguish the source. */
        if (p->n!=18217 || payload!=UINT64_C(18888937436) ||
            (memcmp(h+64,"bee7596271d1495f6992ae224aefde4410e816b8",40) &&
             memcmp(h+64,"382ac0c782af4bf77e1648df08cbfd219b99dcf1",40)))
            FAIL("unrecognized Nemotron Lightning layout or revision");
        p->is_cascade = memcmp(h+64,"382ac0c782af4bf77e1648df08cbfd219b99dcf1",40) == 0;
        break;
    case TP_DIFFUSION_GEMMA:
        if (p->n!=691 || payload!=UINT64_C(50501973624) ||
            memcmp(h+64,"cd40195554d3cfcb56f34b9adfb66efc790ed5b6",40))
            FAIL("unrecognized DiffusionGemma layout or revision");
        break;
    default: FAIL("unsupported text architecture");
    }
    if (!tok || tok>(128u<<20) || dir>extent || dir<HEADER+tok || dir%64 ||
        extent-dir!=p->n*ENTRY || !match_crc(h+HEADER,tok,u32(h+24)) ||
        !match_crc(h+dir,extent-dir,u32(h+28))) FAIL("invalid tokenizer or tensor directory");
    p->tok_size=(size_t)tok;
    p->index=calloc(p->n,sizeof *p->index);
    if (!p->index) FAIL("out of memory for tensor directory");
    uint64_t end=HEADER+tok,total=0;
    for(size_t i=0;i<p->n;i++) {
        const uint8_t *r=h+dir+i*ENTRY;
        TextTensor *t=&p->index[i].t;
        const uint8_t *nul=memchr(r,0,192);
        if (!nul || nul==r || !zeroes(nul,(size_t)(r+192-nul)) || !zeroes(r+236,20))
            FAIL("invalid tensor name or reserved bytes");
        t->name=(const char *)r;
        t->dtype=u32(r+192); t->ndim=u32(r+196);
        if (t->dtype<TP_U8 || t->dtype>TP_F32 || t->ndim>4) FAIL("invalid dtype or rank");
        uint64_t bytes=t->dtype==TP_F32?4:t->dtype==TP_BF16?2:1;
        for(unsigned j=0;j<4;j++) {
            unsigned d=t->shape[j]=u32(r+200+4*j);
            if (j>=t->ndim) { if (d) FAIL("unexpected trailing dimension"); }
            else {
                if (!d || bytes>extent/d) FAIL("invalid tensor shape");
                bytes*=d;
            }
        }
        uint64_t off=u64(r+216);
        if (off!=((end+63)&~UINT64_C(63)) || off>dir || bytes!=u64(r+224) ||
            bytes>dir-off || !zeroes(h+end,(size_t)(off-end)))
            FAIL("invalid tensor extent or padding");
        t->bytes=bytes; t->data=h+off;
        if (verify && !match_crc(t->data,bytes,u32(r+232))) FAIL("weight checksum failed or cancelled");
        end=off+bytes;
        total+=bytes;
    }
    if (((end+63)&~UINT64_C(63))!=dir || !zeroes(h+end,(size_t)(dir-end)) || total!=payload)
        FAIL("inconsistent payload size");
    qsort(p->index,p->n,sizeof *p->index,cmp);
    for(size_t i=1;i<p->n;i++)
        if (!cmp(&p->index[i-1],&p->index[i])) FAIL("duplicate tensor name");
    {
        const char *pf_env = getenv("VKLLM_TP_PREFETCH");
        if (!(pf_env && !strcmp(pf_env, "0"))) {
            uint64_t avail = sys_ram_avail();
            if (avail >= extent + (8ull << 30)) {
                p->hints = mapped_hints_open(&p->hints_bytes);
                if (p->hints) {
                    MappedSpan spans[MAPPED_HINT_MAX];
                    uint64_t chunk = (extent + MAPPED_HINT_MAX - 1) / MAPPED_HINT_MAX;
                    chunk = (chunk + 4095ull) & ~4095ull;
                    int nsp = 0;
                    for (uint64_t off = 0; off < extent && nsp < MAPPED_HINT_MAX; off += chunk) {
                        uint64_t rem = extent - off;
                        spans[nsp].data = p->map.base + off;
                        spans[nsp].bytes = (size_t)(rem < chunk ? rem : chunk);
                        nsp++;
                    }
                    if (nsp > 0) mapped_hints_try(p->hints, spans, nsp);
                }
            }
        }
    }
    return p;
#undef FAIL
}

int tp_family(const TextPack *p) { return (int)p->family; }
int tp_is_cascade(const TextPack *p) { return p ? p->is_cascade : 0; }
const char *tp_display_name(const TextPack *p) {
    if (!p) return "unknown";
    if (p->family == TP_LIGHTNING) return p->is_cascade ? "Nemotron Cascade 3" : "Nemotron Lightning";
    if (p->family == TP_DIFFUSION_GEMMA) return "DiffusionGemma";
    return "text";
}
uint64_t tp_heap(const TextPack *p) { return sizeof *p+p->n*sizeof *p->index+p->hints_bytes; }
uint64_t tp_mapped(const TextPack *p) { return p->map.size; }
const uint8_t *tp_tokenizer(const TextPack *p,size_t *n) {
    *n=p->tok_size;
    return p->map.base+HEADER;
}
int tp_complete(const TextPack *p) { return p && p->used==p->n; }

const TextTensor *tp_take(TextPack *p,const char *name,uint32_t dtype,unsigned ndim,
                          uint32_t a,uint32_t b,uint32_t c,uint32_t d) {
    if (!p || !name) return NULL;
    Index key={0};
    key.t.name=name;
    Index *x=bsearch(&key,p->index,p->n,sizeof *p->index,cmp);
    const uint32_t shape[]={a,b,c,d};
    if (!x || x->claimed || x->t.dtype!=dtype || x->t.ndim!=ndim ||
        memcmp(x->t.shape,shape,sizeof shape)) return NULL;
    x->claimed=1;
    ++p->used;
    return &x->t;
}
