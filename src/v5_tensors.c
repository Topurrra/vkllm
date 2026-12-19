#include "v5_tensors.h"
#include <string.h>

static uint32_t get32(const uint8_t *p) {
    return p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static uint64_t get64(const uint8_t *p) {
    return get32(p) | ((uint64_t)get32(p+4)<<32);
}
static const uint8_t *entry(const uint8_t *h,int i) {
    return h+64+(size_t)i*128;
}

int v5_directory(const uint8_t *h,uint64_t size,const char family[4],
                 int count,uint64_t schema,int allow_mixed,V5Tensor *tensors) {
    return v5_directory_limit(h,size,family,count,schema,allow_mixed,tensors,(size_t)1<<26);
}

int v5_directory_limit(const uint8_t *h,uint64_t size,const char family[4],
                       int count,uint64_t schema,int allow_mixed,V5Tensor *tensors,size_t max_elements) {
    if (max_elements>(SIZE_MAX-63)/4) return -1;
    if (!h || !tensors || count<=0 || size<64 || size>SIZE_MAX ||
        memcmp(h,"VKLLM001",8) || get32(h+8)!=5 || memcmp(h+12,family,4) ||
        get32(h+16)!=(uint32_t)count || get32(h+20)>(unsigned)!!allow_mixed ||
        get64(h+24)!=size || get64(h+32)!=schema) return -1;
    uint64_t off=64+(uint64_t)count*128;
    if (off>size) return -1;
    for (int i=40; i<64; ++i) if (h[i]) return -1;
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i=0; i<count; ++i) {
        const uint8_t *e = entry(h,i);
        V5Tensor *t = tensors+i;
        *t=(V5Tensor){0};
        if (!e[0] || !memchr(e,0,96) || (i && strcmp((const char *)entry(h,i-1),(const char *)e)>=0))
            return -1;
        for (int j=0; j<124; j++) hash = (hash ^ e[j]) * UINT64_C(1099511628211);
        if (get32(e+96)<1 || get32(e+96)>6) return -1;
        t->ndim = (int)get32(e+96);
        t->half = get32(h+20) && t->ndim>=2;
        if (get32(e+124)!=(uint32_t)t->half) return -1;
        t->n = 1;
        for (int j=0; j<6; ++j) {
            uint32_t d = get32(e+100+4*j);
            if (j>=t->ndim) { if (d) return -1; continue; }
            if (!d || d>INT32_MAX || t->n > max_elements/d) return -1;
            t->shape[j] = (int)d;
            t->n *= d;
        }
        uint64_t bytes = (t->n*(t->half ? 2u : 4u) + 63u) & ~UINT64_C(63);
        if (bytes > size-off) return -1;
        t->data = h+off;
        off += bytes;
    }
    return hash==schema && off==size ? 0 : -1;
}

const V5Tensor *v5_lookup(const uint8_t *h,const V5Tensor *tensors,int count,const char *name) {
    int lo=0, hi=count;
    while (lo<hi) {
        int i=lo+(hi-lo)/2, cmp=strcmp(name,(const char *)entry(h,i));
        if (!cmp) return tensors+i;
        if (cmp<0) hi=i;
        else lo=i+1;
    }
    return NULL;
}
