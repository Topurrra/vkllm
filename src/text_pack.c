/* VKTXT001. File offsets are little endian, payloads retain source dtypes.
   Both the directory CRC and the tokenizer CRC are always checked. */
#include "text_pack.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HEADER=128, ENTRY=256 };
typedef struct { TextTensor t; int claimed; } Index;
struct TextPack {
    MappedFile map;
    Index *index;
    size_t tok_size, n, used;
    unsigned family;
};

static uint32_t u32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static uint64_t u64(const uint8_t *p) { return u32(p) | ((uint64_t)u32(p+4)<<32); }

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
    free(p->index);
    if (p->map.base) unmap_file(&p->map);
    free(p);
}

int tp_probe(const char *path,int *family_out,int *native_out) {
    FILE *f;
    uint8_t h[16];
    if (family_out) *family_out=0;
    if (native_out) *native_out=0;
    if (!path || !(f=fopen_utf8(path,"rb"))) return 0;
    size_t n=fread(h,1,sizeof h,f);
    fclose(f);
    int legacy=n>=8 && !memcmp(h,"VKTXT001",8);
    int native=n>=8 && !memcmp(h,"VKLLM001",8);
    if (!legacy && !native) return 0;
    if (n<12) return -1;
    uint32_t version=u32(h+8);
    /* Existing native VKLLM versions are for the model loader. */
    if (native && version!=TP_NATIVE_VERSION) return 0;
    if (legacy && version!=1) return 0;
    if (n<16) return -1;
    int family=(int)u32(h+12);
    if (family!=TP_LIGHTNING && family!=TP_DIFFUSION_GEMMA) return -1;
    if (family_out) *family_out=family;
    if (native_out) *native_out=native;
    return 1;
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
        if (p->n!=18217 || payload!=UINT64_C(18888937436) ||
            memcmp(h+64,"bee7596271d1495f6992ae224aefde4410e816b8",40))
            FAIL("unrecognized Nemotron Lightning layout or revision");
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
    return p;
#undef FAIL
}

int tp_family(const TextPack *p) { return (int)p->family; }
uint64_t tp_heap(const TextPack *p) { return sizeof *p+p->n*sizeof *p->index; }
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
