/* VKLLM_GPU/1 + G1:<canonical base64> + LF. platform.c owns outer framing.
   Binary layout in order, all unsigned little endian, no native struct padding:
   mode:u8 request+1:u32 kind:u8 selected+1:u8 rc:u8 (255=not run, else -rc)
   rate:IEEE binary64 reason:str count:u8 records[count]. Each record:
   raw:u8 usable+1:u8 kind/vendor/product/api/driver_version/driver_id/
   subgroup/min/max/coop:u32 vram/budget:u64 uuid:16 bytes name:str driver:str.
   str=u16 byte length followed by non-NUL bytes (not terminated on wire).
   Fixed required fields, no optional/repeated keys or trailing bytes. */
#include "runtime/public/gpu_helper.h"
#include "backends/public/probe.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define WIRE_PAYLOAD_MAX (GPU_HELPER_MAX_WIRE - (sizeof GPU_HELPER_FRAME - 1u) - 2u)
#define BIN_MAX (((WIRE_PAYLOAD_MAX - 3u) / 4u) * 3u)
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "GPU helper v1 requires binary64");
_Static_assert(256u + GPU_CATALOG_MAX * (2u + 10u*4u + 2u*8u + 16u + 2u*(2u+255u)) <= BIN_MAX,
               "maximum complete inventory must fit one frame");

static int request_ok(GpuHelperMode m, int dev) {
    return (m == GPU_HELPER_LIST && dev == -1) || (m == GPU_HELPER_PROBE && dev >= -1);
}
static int parse_device(const char *s, int *out) {
    if (!strcmp(s, "-1")) { *out = -1; return 1; }
    if (!*s || (*s == '0' && s[1])) return 0;
    int n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return 0;
        int digit = *s - '0';
        if (n > (INT_MAX-digit)/10) return 0;
        n = 10*n + digit;
    }
    *out = n; return 1;
}
static int pick(const GpuCatalog *c, int request) {
    int best = -1, score = 0;
    for (int i = 0; i < c->count; ++i) {
        const GpuCatalogDevice *d = &c->dev[i];
        if (d->usable_index < 0) continue;
        if (request >= 0) { if (request == d->raw_index) return i; continue; }
        int s = d->kind == 2 ? 3 : d->kind == 1 ? 2 : d->kind == 4 ? 0 : 1;
        if (s > score) { best = i; score = s; }
    }
    return best;
}
static int result_ok(GpuHelperMode mode, int req, const GpuHelperResult *r) {
    int nu = 0;
    if (!request_ok(mode, req) || r->devices.count < 0 || r->devices.count > GPU_CATALOG_MAX) return 0;
    for (int i = 0; i < r->devices.count; ++i) {
        const GpuCatalogDevice *d = &r->devices.dev[i];
        if (d->raw_index != i || d->kind > 4 || d->coop > 1 || !d->name[0] ||
            (d->subgroup_min == 0) != (d->subgroup_max == 0) || d->subgroup_min > d->subgroup_max) return 0;
        if (d->usable_index != -1) {
            if (d->usable_index != nu || d->api_version < ((1u<<22)|(2u<<12))) return 0;
            ++nu;
        }
    }
    int sel = pick(&r->devices, req);
    int attempted = r->kind == GPU_RESULT_Q4_OK || r->kind == GPU_RESULT_Q4_FAILED;
    if (attempted) {
        if (mode != GPU_HELPER_PROBE || sel < 0 || r->selected != sel) return 0;
        static const uint8_t missing_uuid[16] = {0};
        if (r->kind == GPU_RESULT_Q4_OK) return memcmp(r->devices.dev[sel].uuid,missing_uuid,16) != 0 &&
            r->q4_rc == GPU_PROBE_OK && !r->reason[0] &&
            isfinite(r->q4_gbs) && r->q4_gbs > 0.0;
        return r->q4_rc >= GPU_PROBE_ARGUMENT && r->q4_rc <= GPU_PROBE_UNSUPPORTED &&
            r->q4_gbs == 0.0 && !signbit(r->q4_gbs) && r->reason[0];
    }
    if (r->selected != -1 || r->q4_rc != GPU_HELPER_Q4_NOT_RUN || r->q4_gbs != 0.0 || signbit(r->q4_gbs)) return 0;
    switch (r->kind) {
    case GPU_RESULT_LISTED: return mode == GPU_HELPER_LIST && nu > 0 && !r->reason[0];
    case GPU_RESULT_NO_DEVICE: return r->reason[0] && (mode == GPU_HELPER_LIST ? nu == 0 : sel < 0);
    case GPU_RESULT_NO_BACKEND: case GPU_RESULT_DRIVER_ERROR: case GPU_RESULT_LIMIT:
        return !r->devices.count && r->reason[0];
    default: return 0;
    }
}
/* Shared directional codec. The parser always targets a zeroed local result;
   a failed read never publishes partially decoded state. */
typedef struct { unsigned char b[BIN_MAX]; size_t pos, len; int read, bad; } Codec;
static uint64_t number(Codec *c, unsigned n, uint64_t value) {
    if (c->bad || n > c->len - c->pos) { c->bad = 1; return 0; }
    if (c->read) {
        value = 0;
        for (unsigned i = 0; i < n; ++i) value |= (uint64_t)c->b[c->pos++] << (8*i);
    } else {
        for (unsigned i = 0; i < n; ++i) c->b[c->pos++] = (unsigned char)(value >> (8*i));
    }
    return value;
}
static void blob(Codec *c, void *ptr, size_t n) {
    if (c->bad || n > c->len - c->pos) { c->bad = 1; return; }
    if (c->read) memcpy(ptr, c->b+c->pos, n); else memcpy(c->b+c->pos, ptr, n);
    c->pos += n;
}
static void string_field(Codec *c, char *s, size_t cap) {
    size_t n = 0;
    if (!c->read) {
        const char *e = memchr(s, 0, cap);
        if (!e) { c->bad = 1; return; }
        n = (size_t)(e-s);
    }
    n = (size_t)number(c, 2, n);
    if (n >= cap) { c->bad = 1; return; }
    blob(c, s, n);
    if (c->read && !c->bad) { if (memchr(s, 0, n)) c->bad = 1; s[n] = 0; }
}
static int fields(Codec *c, GpuHelperMode mode, int req, GpuHelperResult *r) {
    uint32_t encoded = (uint32_t)req + 1u;
    if (number(c,1,mode) != (unsigned)mode || number(c,4,encoded) != encoded) return 0;
    r->kind = (GpuResultKind)number(c,1,r->kind);
    r->selected = (int)number(c,1,r->selected + 1) - 1;
    unsigned rc = (unsigned)number(c,1,r->q4_rc == GPU_HELPER_Q4_NOT_RUN ? 255 : -r->q4_rc);
    r->q4_rc = rc == 255 ? GPU_HELPER_Q4_NOT_RUN : -(int)rc;
    uint64_t rate = 0;
    if (!c->read) memcpy(&rate,&r->q4_gbs,8);
    rate = number(c,8,rate);
    if (c->read) memcpy(&r->q4_gbs,&rate,8);
    string_field(c,r->reason,sizeof r->reason);
    r->devices.count = (int)number(c,1,r->devices.count);
    if (r->devices.count > GPU_CATALOG_MAX) return 0;
    for (int i = 0; i < r->devices.count; ++i) {
        GpuCatalogDevice *d = &r->devices.dev[i];
        d->raw_index = (int)number(c,1,d->raw_index);
        d->usable_index = (int)number(c,1,d->usable_index + 1) - 1;
#define U32(field) d->field = (uint32_t)number(c,4,d->field)
        U32(kind); U32(vendor); U32(product); U32(api_version); U32(driver_version); U32(driver_id);
        U32(subgroup); U32(subgroup_min); U32(subgroup_max); U32(coop);
#undef U32
        d->vram = number(c,8,d->vram); d->budget = number(c,8,d->budget);
        blob(c,d->uuid,sizeof d->uuid); string_field(c,d->name,sizeof d->name); string_field(c,d->driver,sizeof d->driver);
    }
    return !c->bad && (!c->read || c->pos == c->len) && result_ok(mode,req,r);
}
static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static int sextet(unsigned char ch) {
    if (ch >= 'A' && ch <= 'Z') return ch-'A';
    if (ch >= 'a' && ch <= 'z') return ch-'a'+26;
    if (ch >= '0' && ch <= '9') return ch-'0'+52;
    return ch=='+' ? 62 : ch=='/' ? 63 : -1;
}
int backend_probe_decode(GpuHelperMode mode, int req, const char *payload, size_t n, GpuHelperResult *out) {
    if (!out || !payload || !request_ok(mode,req) || n < 7 || n > WIRE_PAYLOAD_MAX ||
        memcmp(payload,"G1:",3) || ((n-3)%4)) return -1;
    Codec c = { .read = 1 };
    for (size_t p=3; p<n; p+=4) {
        int a=sextet(payload[p]), b=sextet(payload[p+1]), d=sextet(payload[p+2]), e=sextet(payload[p+3]);
        int pad2=payload[p+2]=='=', pad1=payload[p+3]=='=';
        if (a<0 || b<0 || (!pad2 && d<0) || (!pad1 && e<0) ||
            ((pad1 || pad2) && p+4 != n) || (pad2 && (!pad1 || (b & 15))) ||
            (pad1 && !pad2 && (d & 3)) || c.len+3 > sizeof c.b) return -1;
        c.b[c.len++] = (unsigned char)((a<<2)|(b>>4));
        if (!pad2) c.b[c.len++] = (unsigned char)((b<<4)|(d>>2));
        if (!pad1) c.b[c.len++] = (unsigned char)((d<<6)|e);
    }
    GpuHelperResult tmp = {0};
    if (!fields(&c,mode,req,&tmp)) return -1;
    *out = tmp; return 0;
}
static int emit(GpuHelperMode mode, int req, GpuHelperResult *r) {
    Codec c = { .len = BIN_MAX };
    if (!fields(&c,mode,req,r)) return 1;
    char line[GPU_HELPER_MAX_WIRE];
    size_t k = sizeof GPU_HELPER_FRAME - 1;
    memcpy(line,GPU_HELPER_FRAME,k); memcpy(line+k,"G1:",3); k+=3;
    for (size_t i=0; i<c.pos; i+=3) {
        unsigned x = (unsigned)c.b[i]<<16;
        int two = i+1<c.pos, three = i+2<c.pos;
        if (two) x |= (unsigned)c.b[i+1]<<8;
        if (three) x |= c.b[i+2];
        line[k++]=alphabet[x>>18]; line[k++]=alphabet[(x>>12)&63];
        line[k++]=two?alphabet[(x>>6)&63]:'='; line[k++]=three?alphabet[x&63]:'=';
    }
    line[k++]='\n'; /* CRT text mode may translate to CRLF: size budget reserves both. */
    return fwrite(line,1,k,stdout)==k && fflush(stdout)==0 ? 0 : 1;
}
int runtime_gpu_helper_child(int argc, char *const argv[]) {
    int req;
    if (argc != 4 || !argv || !argv[0] || !argv[1] || !argv[2] || !argv[3] ||
        strcmp(argv[1],GPU_HELPER_ARG) || !parse_device(argv[3],&req)) return 2;
    GpuHelperMode mode;
    if (!strcmp(argv[2],"list")) mode = GPU_HELPER_LIST;
    else if (!strcmp(argv[2],"probe")) mode = GPU_HELPER_PROBE;
    else return 2;
    if (!request_ok(mode,req)) return 2;
    GpuHelperResult r = {0};
    r.selected = -1; r.q4_rc = GPU_HELPER_Q4_NOT_RUN;
    int st = gpu_catalog(&r.devices);
    if (st != GPU_CATALOG_OK) {
        r.devices.count = 0;
        r.kind = st == GPU_CATALOG_NO_BACKEND ? GPU_RESULT_NO_BACKEND :
                 st == GPU_CATALOG_LIMIT ? GPU_RESULT_LIMIT : GPU_RESULT_DRIVER_ERROR;
        snprintf(r.reason,sizeof r.reason,"%s",st == GPU_CATALOG_NO_BACKEND ? "no compatible Vulkan backend" :
                 st == GPU_CATALOG_LIMIT ? "inventory exceeds discovery limits" : "Vulkan discovery failed");
    } else {
        int i = pick(&r.devices,req), any = 0;
        for (int j=0;j<r.devices.count;++j) any |= r.devices.dev[j].usable_index >= 0;
        if (mode == GPU_HELPER_LIST && any) r.kind = GPU_RESULT_LISTED;
        else if (mode == GPU_HELPER_LIST || i < 0) {
            r.kind = GPU_RESULT_NO_DEVICE; snprintf(r.reason,sizeof r.reason,"no matching usable device");
        } else {
            r.selected = i;
            r.q4_rc = gpu_selftest_identified(&r.devices.dev[i],GPU_HELPER_Q4_MATRICES,&r.q4_gbs,r.reason,(int)sizeof r.reason);
            r.kind = r.q4_rc == GPU_PROBE_OK ? GPU_RESULT_Q4_OK : GPU_RESULT_Q4_FAILED;
            if (r.q4_rc && !r.reason[0]) snprintf(r.reason,sizeof r.reason,"Q4 check failed (%d)",r.q4_rc);
        }
    }
    if (!result_ok(mode,req,&r)) {
        /* Invalid driver metadata is a discovery failure, not a transport crash. */
        memset(&r,0,sizeof r); r.kind = GPU_RESULT_DRIVER_ERROR;
        r.selected = -1; r.q4_rc = GPU_HELPER_Q4_NOT_RUN;
        snprintf(r.reason,sizeof r.reason,"inconsistent discovery or Q4 data");
    }
    return emit(mode,req,&r);
}
