/* One-command model download (--pull). See pull.h. */
#include "pull.h"
#include "package_identity.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <stdarg.h>
#include <math.h>
#include <errno.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/stat.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#define MAX_LIST_BYTES (4u * 1024u * 1024u)
#define MAX_SIBLINGS 4096
#define MAX_VARIANTS 64
typedef struct { char name[256]; uint64_t size; int known; } RFile;
struct PullCatalog {
    char repo[200], endpoint[200];
    int n, gated;
    RFile files[];
};
struct PullPreview {
    char repo[200], endpoint[200], dir[900];
    int variants, listed, gated, selected_explicit, draft_requested;
    int used[3];
    PullFile files[3];
    PullModelInspection selected_meta;
    PullFile variant[];
};
static PullStatus fail(PullStatus rc, char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) { va_list ap; va_start(ap, fmt); vsnprintf(err, cap, fmt, ap); va_end(ap); }
    return rc;
}
static int fmt_ok(char *buf, size_t cap, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int n = vsnprintf(buf, cap, fmt, ap); va_end(ap);
    return n >= 0 && (size_t)n < cap;
}
/* Only the explicit discovery/execution paths call subprocesses. Bound captured
   stdout; distinguish a bad/oversize reply from an unavailable listing. */
static PullStatus run(const char *const *argv, const char *const *env, int forward,
                      char **out, size_t *out_len, int timeout_ms, int *code) {
    char err[200], *buf = NULL, tmp[4096]; size_t len = 0, size = 0;
    PullStatus rc = PULL_OK;
    *code = -1;
    if (out) *out = NULL;
    if (out_len) *out_len = 0;
    Proc *p = proc_start(argv, env, NULL, forward, NULL, 0, err, sizeof err);
    if (!p) return PULL_UNAVAILABLE;
    double t0 = now_sec();
    for (;;) {
        int n = proc_read(p, tmp, sizeof tmp, 200);
        if (n < 0) break;
        if (n && forward) { fwrite(tmp, 1, (size_t)n, stderr); fflush(stderr); }
        else if (n && out) {
            if ((size_t)n > MAX_LIST_BYTES - len) { rc = PULL_LIMIT; break; }
            size_t need = len + (size_t)n + 1;
            if (need > size) {
                size_t ns = size ? size * 2 : 8192;
                if (ns > MAX_LIST_BYTES + 1) ns = MAX_LIST_BYTES + 1;
                if (ns < need) ns = need;
                char *next = (char *)realloc(buf, ns);
                if (!next) { rc = PULL_NOMEM; break; }
                buf = next; size = ns;
            }
            memcpy(buf + len, tmp, (size_t)n); len += (size_t)n; buf[len] = 0;
        }
        if (timeout_ms > 0 && (now_sec() - t0) * 1000.0 > timeout_ms) { rc = PULL_UNAVAILABLE; break; }
    }
    if (rc != PULL_OK) proc_kill(p);
    if (!proc_wait(p, 15000, code) && rc == PULL_OK) rc = PULL_UNAVAILABLE;
    proc_free(p);
    if (rc == PULL_OK && out) { *out = buf; if (out_len) *out_len = len; }
    else free(buf);
    return rc;
}
static int tool_works(const char *exe) {
    const char *argv[] = {exe, "--version", NULL}; int code;
    return run(argv, NULL, 0, NULL, NULL, 15000, &code) == PULL_OK && code == 0;
}
static int name_ok(const char *s, int slash) {
    if (!*s || *s == '.') return 0;
    for (; *s; s++)
        if (!isalnum((unsigned char)*s) && *s != '.' && *s != '_' && *s != '-' && !(slash && *s == '/')) return 0;
    return 1;
}
static int parse_spec(const char *spec, char *repo, size_t rn, char *file, size_t fn) {
    if (!spec || !*spec || strlen(spec) > 190) return -1;
    char t[400]; snprintf(t, sizeof t, "%s", spec);
    const char *p = t;
    const char *pre[] = {"https://huggingface.co/", "http://huggingface.co/", "hf.co/", "hf://", NULL};
    for (int i = 0; pre[i]; i++) if (!strncmp(p, pre[i], strlen(pre[i]))) { p += strlen(pre[i]); break; }
    char *colon = strchr((char *)p, ':');
    file[0] = 0;
    if (colon) { *colon = 0; if (!colon[1] || !fmt_ok(file, fn, "%s", colon + 1)) return -1; }
    char *tail = strstr((char *)p, "/tree/"); if (!tail) tail = strstr((char *)p, "/blob/"); if (tail) *tail = 0;   /* a copied browser URL */
    if (strlen(p) >= rn) return -1;
    memcpy(repo, p, strlen(p) + 1);
    char *sl = strchr(repo, '/');
    if (!sl || strchr(sl + 1, '/')) return -1;
    *sl = 0; int ok = name_ok(repo, 0) && name_ok(sl + 1, 0); *sl = '/';
    if (!ok) return -1;
    if (file[0] && (!name_ok(file, 1) || strstr(file, "..") || strstr(file, "//"))) return -1;
    return 0;
}
static int ends_with(const char *s, const char *suf) {
    size_t n = strlen(s), m = strlen(suf);
    if (n < m) return 0;
    for (size_t i = 0; i < m; i++) if (tolower((unsigned char)s[n - m + i]) != suf[i]) return 0;
    return 1;
}


static int endpoint_of(char dst[200]) {
    const char *p = getenv("HF_ENDPOINT");
    if (!p || !*p) p = "https://huggingface.co";
    if (!fmt_ok(dst, 200, "%s", p)) return 0;
    size_t n = strlen(dst); while (n && dst[n-1] == '/') dst[--n] = 0;
    return (!strncmp(dst, "https://", 8) && dst[8]) || (!strncmp(dst, "http://", 7) && dst[7]);
}
static int variant_name(const char *name) { return ends_with(name, ".vklm") || ends_with(name, ".q4pc"); }
static int draft_name(const char *name) { return ends_with(name, ".dflash2") || ends_with(name, ".dflash"); }
static const RFile *find_file(const PullCatalog *c, const char *name) {
    if (c) for (int i = 0; i < c->n; ++i) if (!strcmp(name, c->files[i].name)) return c->files + i;
    return NULL;
}
/* No path traversal, option interpretation, globs or ambiguous Windows path
   components. Preserve nested filenames, UTF-8 and internal spaces. */
static int usable_path(const char *p) {
    if (!p || !*p || *p == '-') return 0;
    for (const char *s = p;;) {
        const char *e = s;
        while (*e && *e != '/') {
            unsigned char c = (unsigned char)*e++;
            if (c < 32 || c == 127 || strchr("\\:*?\"<>|[]", c)) return 0;
        }
        if (s == e || e[-1] == '.' || e[-1] == ' ') return 0;
        size_t base = 0; while (s + base < e && s[base] != '.') ++base;
        if (base == 3 || base == 4) {
            char b[5] = {0}; for (size_t k=0; k<base; ++k) b[k]=(char)toupper((unsigned char)s[k]);
            if (!strcmp(b,"CON") || !strcmp(b,"PRN") || !strcmp(b,"AUX") || !strcmp(b,"NUL") ||
                (base==4 && (!memcmp(b,"COM",3) || !memcmp(b,"LPT",3)) && b[3]>='1' && b[3]<='9')) return 0;
        }
        if (!*e) return 1;
        s = e + 1;
    }
}
#ifdef _WIN32
/* Catalog keys are case-sensitive. Reject a selected name which would refer to
   a different listed sibling at the same Windows destination. */
static int same_local_name(const char *a,const char *b) {
    wchar_t wa[256],wb[256];
    if (!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,a,-1,wa,256) ||
        !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,b,-1,wb,256)) return 0;
    return CompareStringOrdinal(wa,-1,wb,-1,TRUE)==CSTR_EQUAL;
}
#endif
static PullStatus parse_catalog(const char *repo, const char *ep, const char *json, size_t len,
                                PullCatalog **out, char *err, size_t cap) {
    if (len > MAX_LIST_BYTES) return fail(PULL_LIMIT,err,cap,"repository listing exceeds 4 MiB");
    if (!json || !len || memchr(json,0,len)) return fail(PULL_INVALID,err,cap,"empty or invalid repository listing");
    /* cJSON strings cannot represent embedded NUL. Reject the escape rather
       than interpreting a truncated remote name as a different candidate. */
    for (size_t i=0; i+6<=len; ++i) if (!memcmp(json+i,"\\u0000",6))
        return fail(PULL_INVALID,err,cap,"NUL escape in repository listing");
    const char *end=NULL;
    cJSON *j=cJSON_ParseWithLengthOpts(json,len,&end,0);
    if (j) while (end<json+len && (*end==' ' || *end=='\n' || *end=='\r' || *end=='\t')) ++end;
    const cJSON *sib=cJSON_GetObjectItemCaseSensitive(j,"siblings");
    PullStatus rc=PULL_OK; PullCatalog *c=NULL;
    if (!j || !cJSON_IsArray(sib) || end!=json+len) { rc=fail(PULL_INVALID,err,cap,"malformed or incomplete repository listing"); goto done; }
    int n=cJSON_GetArraySize(sib);
    if (n<0 || n>MAX_SIBLINGS) { rc=fail(PULL_LIMIT,err,cap,"more than %d catalog entries",MAX_SIBLINGS); goto done; }
    c=(PullCatalog*)calloc(1,sizeof *c+(size_t)n*sizeof(RFile));
    if (!c) { rc=fail(PULL_NOMEM,err,cap,"cannot allocate catalog"); goto done; }
    strcpy(c->repo,repo); strcpy(c->endpoint,ep);
    const cJSON *gate=cJSON_GetObjectItemCaseSensitive(j,"gated");
    c->gated=cJSON_IsTrue(gate) || cJSON_IsString(gate);
    for (const cJSON *s=sib->child; s; s=s->next) {
        const cJSON *nm=cJSON_GetObjectItemCaseSensitive(s,"rfilename"), *sz=cJSON_GetObjectItemCaseSensitive(s,"size");
        RFile *f=&c->files[c->n];
        if (!cJSON_IsString(nm) || !nm->valuestring[0] || find_file(c,nm->valuestring)) {
            rc=fail(PULL_INVALID,err,cap,"missing or duplicate catalog filename"); goto done;
        }
        if (!fmt_ok(f->name,sizeof f->name,"%s",nm->valuestring)) { rc=fail(PULL_LIMIT,err,cap,"catalog filename exceeds 255 bytes"); goto done; }
        if (sz && !cJSON_IsNull(sz)) {
            /* cJSON exposes binary64: accept exactly representable integers
               below 2^53 only. Larger sizes have unknown precision. */
            if (!cJSON_IsNumber(sz) || !isfinite(sz->valuedouble) || sz->valuedouble<0 ||
                (sz->valuedouble < 9007199254740992. && (double)(uint64_t)sz->valuedouble != sz->valuedouble)) {
                rc=fail(PULL_INVALID,err,cap,"invalid size for %s",f->name); goto done;
            }
            if (sz->valuedouble < 9007199254740992.) { f->known=1; f->size=(uint64_t)sz->valuedouble; }
        }
        ++c->n;
    }
    *out=c; c=NULL;
done:
    free(c); cJSON_Delete(j); return rc;
}
PullStatus pull_catalog_parse(const char *spec, const char *json, size_t len, PullCatalog **out, char *err, size_t cap) {
    char repo[200], file[256], ep[200];
    if (out) *out=NULL;
    if (!out || parse_spec(spec,repo,sizeof repo,file,sizeof file) || !usable_path(repo) || !endpoint_of(ep))
        return fail(PULL_INVALID,err,cap,"invalid repository or HF_ENDPOINT");
    return parse_catalog(repo,ep,json,len,out,err,cap);
}
PullStatus pull_catalog_read(const char *spec, const char *path, PullCatalog **out, char *err, size_t cap) {
    if (out) *out=NULL;
    if (!out || !path || !*path) return fail(PULL_INVALID,err,cap,"local catalog path required");
    FILE *f=fopen_utf8(path,"rb");
    if (!f) return fail(PULL_IO,err,cap,"cannot read local catalog: %s",strerror(errno));
    char *buf=(char*)malloc(MAX_LIST_BYTES+1u);
    if (!buf) { fclose(f); return fail(PULL_NOMEM,err,cap,"cannot allocate local catalog"); }
    size_t n=fread(buf,1,MAX_LIST_BYTES+1u,f);
    int bad=ferror(f);
    fclose(f);
    PullStatus rc=bad ? fail(PULL_IO,err,cap,"cannot read local catalog contents") :
        n>MAX_LIST_BYTES ? fail(PULL_LIMIT,err,cap,"local catalog exceeds 4 MiB") :
        pull_catalog_parse(spec,buf,n,out,err,cap);
    free(buf);
    return rc;
}

PullStatus pull_catalog_fetch(const char *spec, PullCatalog **out, char *err, size_t cap) {
    char repo[200], file[256], ep[200], url[600];
    if (out) *out=NULL;
    if (!out || parse_spec(spec,repo,sizeof repo,file,sizeof file) || !usable_path(repo) || !endpoint_of(ep) ||
        !fmt_ok(url,sizeof url,"%s/api/models/%s?blobs=true",ep,repo))
        return fail(PULL_INVALID,err,cap,"invalid repository or HF_ENDPOINT");
    const char *argv[]={"curl","-sS","-L","--fail","--max-time","30",url,NULL};
    char *json=NULL; size_t len=0; int code;
    PullStatus rc=run(argv,NULL,0,&json,&len,40000,&code);
    if (rc==PULL_OK && code) rc=PULL_UNAVAILABLE;
    if (rc==PULL_OK) rc=parse_catalog(repo,ep,json,len,out,err,cap);
    else fail(rc,err,cap,rc==PULL_LIMIT?"repository listing exceeds 4 MiB":
             rc==PULL_NOMEM?"cannot allocate repository listing":"cannot fetch repository listing");
    free(json); return rc;
}
void pull_catalog_free(PullCatalog *c) { free(c); }

/* Stat only. The platform's
   file_size_utf8 collapses absence and a real zero-byte file. */
static int local_size(const char *path,uint64_t *bytes) {
    *bytes=0;
#ifdef _WIN32
    wchar_t w[1120]; WIN32_FILE_ATTRIBUTE_DATA a;
    if (!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,w,1120)) return -1;
    if (!GetFileAttributesExW(w,GetFileExInfoStandard,&a)) {
        DWORD e=GetLastError();
        return (e==ERROR_FILE_NOT_FOUND || e==ERROR_PATH_NOT_FOUND || e==ERROR_DIRECTORY) ? 0 : -1;
    }
    if (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return 0;
    *bytes=((uint64_t)a.nFileSizeHigh<<32) | a.nFileSizeLow;
#else
    struct stat s;
    if (stat(path,&s)) return (errno==ENOENT || errno==ENOTDIR)?0:-1;
    if (!S_ISREG(s.st_mode)) return 0;
    if (s.st_size<0) return -1;
    *bytes=(uint64_t)s.st_size;
#endif
    return 1;
}
static void refresh(PullFile *f) {
    int state=local_size(f->path,&f->local_size);
    f->local_known=state>=0;
    f->local_present=state>0;
    f->local_ready=f->local_present && (f->size_known ? f->local_size==f->size : f->local_size>0);
}
/* f describes the intended name (a curl staging path may end in .part).
   Only callers explicitly asking about the TARGET use this helper. */
static PullModelInspection inspect_model(const PullFile *f,const char *path,ModelMeta **view) {
    PullModelInspection r={0}; ModelMeta *m=NULL;
    if (view) *view=NULL;
    if (!variant_name(f->name)) {
        r.state=PULL_META_NON_MODEL; strcpy(r.detail,"not a .vklm or .q4pc target");
    } else if (!f->local_known) {
        r.state=PULL_META_IO; strcpy(r.detail,"cannot stat the local target");
    } else if (!f->local_present) {
        r.state=PULL_META_MISSING; strcpy(r.detail,"not present locally");
    } else if (!f->local_ready) {
        r.state=PULL_META_SIZE_MISMATCH; strcpy(r.detail,"local size is incomplete or differs from the listing");
    } else {
        ModelMetaStatus s=model_meta_open(path,&m,r.detail,sizeof r.detail);
        switch (s) {
        case MODEL_META_OK:
            /* Recheck the extent from the opened handle, not just the stat. */
            if (model_meta_info(m)->file_bytes!=f->local_size) {
                r.state=PULL_META_SIZE_MISMATCH; strcpy(r.detail,"file size changed during inspection");
            } else {
                const VkllmHeader *header=model_meta_header(m);
                PackageIdentity id=header?package_header(header,sizeof *header):(PackageIdentity){0};
                PackageDecision gate=package_decide(id,PKG_INTENT_PULL);
                if (gate.disposition!=PKG_DECISION_ALLOW || !(gate.allowed_modes&PKG_MODE_PULL)) {
                    r.state=PULL_META_UNSUPPORTED;
                    snprintf(r.detail,sizeof r.detail,"%s",gate.route?gate.route:"only validated classic packages can be pulled");
                } else {
                    r.state=PULL_META_VALID; strcpy(r.detail,"valid model directory");
                    if (view) { *view=m; m=NULL; }
                }
            }
            break;
        case MODEL_META_ABSENT: r.state=PULL_META_MISSING; break;
        case MODEL_META_UNSUPPORTED: r.state=PULL_META_UNSUPPORTED; break;
        case MODEL_META_MALFORMED: r.state=PULL_META_MALFORMED; break;
        case MODEL_META_NOMEM: r.state=PULL_META_NOMEM; break;
        default: r.state=PULL_META_IO; break;
        }
    }
    model_meta_free(m);
    return r;
}
static int accept_model(const PullModelInspection *r,const char *path) {
    if (r->state==PULL_META_VALID || r->state==PULL_META_NON_MODEL) return 1;
    const char *kind=r->state==PULL_META_UNSUPPORTED?"unsupported model format":
                     r->state==PULL_META_MALFORMED?"malformed model directory":"model not verified";
    fprintf(stderr,"pull: %s: %s: %s; inspect the file or choose another variant\n",path,kind,r->detail);
    return 0;
}
static int replace_download(const char *part,const char *dst) {
#ifdef _WIN32
    wchar_t a[1120],b[1120];
    return !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,part,-1,a,1120) ||
           !MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,dst,-1,b,1120) ||
           !MoveFileExW(a,b,MOVEFILE_REPLACE_EXISTING);
#else
    return rename(part,dst);
#endif
}
static PullStatus describe(PullFile *f,const char *dir,const char *name,const RFile *entry,char *err,size_t cap) {
    if (!usable_path(name)) return fail(PULL_INVALID,err,cap,"unsupported file path: %s",name);
    if (!fmt_ok(f->name,sizeof f->name,"%s",name) || !fmt_ok(f->path,sizeof f->path,"%s/%s",dir,name))
        return fail(PULL_LIMIT,err,cap,"destination or filename is too long");
    f->size_known=entry && entry->known; f->size=entry?entry->size:0;
    refresh(f); return PULL_OK;
}
PullStatus pull_preview_select_view(const PullOptions *o,const Hardware *hw,const PullCatalog *c,
                                   PullPreview **out,ModelMeta **view,char *err,size_t cap) {
    if (view) *view=NULL;
    char repo[200],file[256]; int n=0, extra=0;
    const RFile *variants[MAX_VARIANTS], *draft=NULL, *config=find_file(c,"config.json");
    const char *names[MAX_VARIANTS];
    if (out) *out=NULL;
    if (!out || !o || !o->dir || !*o->dir || parse_spec(o->spec,repo,sizeof repo,file,sizeof file) || !usable_path(repo))
        return fail(PULL_INVALID,err,cap,"use OWNER/NAME or OWNER/NAME:FILE and a destination directory");
    if (c && strcmp(c->repo,repo)) return fail(PULL_INVALID,err,cap,"catalog belongs to a different repository");
    const RFile *selected=find_file(c,file);
    if (file[0] && c && !selected) return fail(PULL_INVALID,err,cap,"%s has no file called %s",repo,file);
    for (int i=0;c && i<c->n;++i) {
        const RFile *f=&c->files[i];
        if (variant_name(f->name)) {
            if (n==MAX_VARIANTS) return fail(PULL_LIMIT,err,cap,"more than %d model variants",MAX_VARIANTS);
            variants[n]=f; names[n++]=f->name;
        }
        if (!draft && draft_name(f->name)) draft=f;
    }
    if (!file[0] && !n) return fail(PULL_INVALID,err,cap,"no model variants; without a listing use OWNER/NAME:FILE");
    if (!file[0] && n>1 && !hw) return fail(PULL_INVALID,err,cap,"automatic choice needs approved host facts");
    extra=file[0] && (!c || !variant_name(file));
    PullPreview *p=(PullPreview*)calloc(1,sizeof *p+(size_t)(n+extra)*sizeof(PullFile));
    if (!p) return fail(PULL_NOMEM,err,cap,"cannot allocate preview");
    PullStatus rc=PULL_OK; strcpy(p->repo,repo); p->listed=c!=NULL; p->gated=c && c->gated;
    if (c) strcpy(p->endpoint,c->endpoint);
    else if (!endpoint_of(p->endpoint)) { rc=fail(PULL_INVALID,err,cap,"invalid or oversized HF_ENDPOINT"); goto bad; }
    if (!fmt_ok(p->dir,sizeof p->dir,"%s/%s",o->dir,strchr(repo,'/')+1)) {
        rc=fail(PULL_LIMIT,err,cap,"destination directory too long"); goto bad;
    }
    for (int i=0;i<n;++i) {
        rc=describe(&p->variant[i],p->dir,names[i],variants[i],err,cap); if (rc) goto bad;
    }
    p->variants=n+extra; p->selected_explicit=file[0]!=0; p->draft_requested=o->want_draft!=0;
    int k=0;
    if (file[0]) {
        for (k=0;k<n && strcmp(file,names[k]);++k) {}
        if (k==n) {
            if (!extra) { rc=fail(PULL_INVALID,err,cap,"invalid variant selection"); goto bad; }
            rc=describe(&p->variant[k],p->dir,file,selected,err,cap); if (rc) goto bad;
        }
    } else if (n>1) k=auto_pick_variant(hw,names,n);
    if (k<0 || k>=p->variants) { rc=fail(PULL_INVALID,err,cap,"invalid automatic variant selection"); goto bad; }
    p->used[PULL_MODEL_FILE]=1; p->files[PULL_MODEL_FILE]=p->variant[k];
    if ((!c || config) && strcmp(p->files[PULL_MODEL_FILE].name,"config.json")) {
        p->used[PULL_CONFIG_FILE]=1;
        rc=describe(&p->files[PULL_CONFIG_FILE],p->dir,"config.json",config,err,cap); if (rc) goto bad;
    }
    if (o->want_draft && draft && strcmp(p->files[PULL_MODEL_FILE].name,draft->name)) {
        p->used[PULL_DRAFT_FILE]=1;
        rc=describe(&p->files[PULL_DRAFT_FILE],p->dir,draft->name,draft,err,cap); if (rc) goto bad;
    }
#ifdef _WIN32
    for (int i=0;i<3;++i) if (p->used[i]) {
        const char *name=p->files[i].name;
        for (int j=0;c && j<c->n;++j) if (strcmp(name,c->files[j].name) && same_local_name(name,c->files[j].name)) {
            rc=fail(PULL_INVALID,err,cap,"ambiguous local filename: %s",name); goto bad;
        }
        for (int j=0;j<i;++j) if (p->used[j] && same_local_name(name,p->files[j].name)) {
            rc=fail(PULL_INVALID,err,cap,"overlapping local selections: %s",name); goto bad;
        }
    }
#endif
    p->selected_meta=inspect_model(&p->files[PULL_MODEL_FILE],p->files[PULL_MODEL_FILE].path,view);
    *out=p; return PULL_OK;
bad:
    free(p); return rc;
}
PullStatus pull_preview_select(const PullOptions *o,const Hardware *hw,const PullCatalog *c,
                              PullPreview **out,char *err,size_t cap) {
    return pull_preview_select_view(o,hw,c,out,NULL,err,cap);
}
size_t pull_preview_count(const PullPreview *p) { return p ? (size_t)p->variants : 0; }
int pull_preview_info(const PullPreview *p,PullPreviewInfo *info) {
    if (!p || !info) return 1;
    info->repo=p->repo; info->directory=p->dir; info->catalog_known=p->listed;
    info->gated=p->gated; info->explicit_file=p->selected_explicit; info->draft_requested=p->draft_requested;
    return 0;
}
const PullFile *pull_preview_variant(const PullPreview *p,size_t i) { return i<pull_preview_count(p)?p->variant+i:NULL; }
const PullFile *pull_preview_file(const PullPreview *p,PullRole r) { return p && (unsigned)r<3 && p->used[r]?&p->files[r]:NULL; }
const PullModelInspection *pull_preview_selected_meta(const PullPreview *p) {
    return p?&p->selected_meta:NULL;
}
int pull_preview_inspect_variant(const PullPreview *p,size_t index,PullModelInspection *out,ModelMeta **view) {
    if (view) *view=NULL;
    const PullFile *f=pull_preview_variant(p,index);
    if (!f || !out) return 1;
    PullFile local=*f; refresh(&local); *out=inspect_model(&local,local.path,view);
    return 0;
}
void pull_preview_free(PullPreview *p) { free(p); }

typedef struct { const char *hf; int curl; } Tools;
static Tools discover_tools(void) {
    Tools t={0}; const char *force=getenv("VKLLM_PULL_TOOL");
    if (!force || strcmp(force,"curl")) {
        if (tool_works("hf")) t.hf="hf"; else if (tool_works("huggingface-cli")) t.hf="huggingface-cli";
    }
    if (!force || strcmp(force,"hf") || !t.hf) t.curl=tool_works("curl");
    return t;
}
static int make_url(const PullPreview *p,const char *name,char *out,size_t cap) {
    /* Keep slash-separated components. Encode spaces, UTF-8, '#' and '%'
       instead of letting the URL select a different remote object. */
    char encoded[3*sizeof(((PullFile*)0)->name)]; size_t n=0;
    static const char hex[]="0123456789ABCDEF";
    for (const unsigned char *s=(const unsigned char*)name;*s;++s) {
        if ((*s>='A' && *s<='Z') || (*s>='a' && *s<='z') || (*s>='0' && *s<='9') || strchr("-._~/",*s))
            encoded[n++]=(char)*s;
        else { encoded[n++]='%'; encoded[n++]=hex[*s>>4]; encoded[n++]=hex[*s&15]; }
    }
    encoded[n]=0;
    return fmt_ok(out,cap,"%s/%s/resolve/main/%s",p->endpoint,p->repo,encoded);
}
static int execute(const PullPreview *p,int dry,const Tools *supplied,char *model_path,size_t mcap,char *draft_path,size_t dcap) {
    if (mcap && model_path) model_path[0]=0;
    if (dcap && draft_path) draft_path[0]=0;
    if (!p || !model_path || !draft_path || strlen(p->files[PULL_MODEL_FILE].path)>=mcap ||
        (p->used[PULL_DRAFT_FILE]?strlen(p->files[PULL_DRAFT_FILE].path):0)>=dcap) {
        fprintf(stderr,"pull: output path does not fit\n"); return 1;
    }
    PullFile files[3]; int need=0; memcpy(files,p->files,sizeof files);
    for (int i=0;i<3;++i) if (p->used[i]) { refresh(&files[i]); need+=!files[i].local_ready; }
    PullFile *target=&files[PULL_MODEL_FILE];
    PullModelInspection check=inspect_model(target,target->path,NULL);
    /* A matching but unreadable/unsupported/malformed target is not a
       cache miss. Don't invoke a downloader to "repair" it automatically. */
    int blocked=variant_name(target->name) && (!target->local_known || target->local_ready) &&
                !accept_model(&check,target->path);
    if (blocked && !dry) return 1;
    if (p->gated) fprintf(stderr,"pull: note: %s is gated; log in first with  hf auth login\n",p->repo);
    if (!p->selected_explicit && p->variants>1) {
        fprintf(stderr,"pull: %s has %d model files:",p->repo,p->variants);
        for (int i=0;i<p->variants;++i) fprintf(stderr," %s%s",p->variant[i].name,
            !strcmp(p->variant[i].name,files[0].name)?"*":"");
        fprintf(stderr,"\n      * = the one that suits this PC; name another one with --pull %s:FILE\n",p->repo);
    }
    fprintf(stderr,"pull: %s -> %s/\n",p->repo,p->dir);
    for (int i=0;i<3;++i) if (p->used[i]) {
        char sz[32]="unknown";
        if (files[i].size_known) snprintf(sz,sizeof sz,"%llu B",(unsigned long long)files[i].size);
        fprintf(stderr,"      %-40s %12s  %s\n",files[i].name,sz,i==PULL_MODEL_FILE && blocked?"blocked (not replaced)":
                i==PULL_MODEL_FILE && check.state==PULL_META_VALID?"already there (valid directory)":files[i].local_ready?"already there":
                dry?"would be downloaded":"download needed");
    }
    if (!dry && need) {
        Tools t=supplied?*supplied:discover_tools();
        if (!t.hf && !t.curl) { fprintf(stderr,"pull: neither hf nor curl is available\n"); return 1; }
        if (make_dirs(p->dir)) { fprintf(stderr,"pull: cannot create %s\n",p->dir); return 1; }
        if (t.hf) {
            const char *argv[12]; int a=0,code=-1;
            argv[a++]=t.hf; argv[a++]="download"; argv[a++]=p->repo;
            for (int i=0;i<3;++i) if (p->used[i] && !files[i].local_ready) argv[a++]=files[i].name;
            argv[a++]="--local-dir"; argv[a++]=p->dir; argv[a]=NULL;
            char ep[220]; if (!fmt_ok(ep,sizeof ep,"HF_ENDPOINT=%s",p->endpoint)) return 1;
            const char *env[]={ep,getenv("HF_HUB_DISABLE_XET")?NULL:"HF_HUB_DISABLE_XET=1",NULL};
            if (run(argv,env,1,NULL,NULL,0,&code)!=PULL_OK || code) {
                fprintf(stderr,"\npull: '%s download' failed (exit code %d)\n",t.hf,code); return 1;
            }
        } else {
            for (int i=0;i<3;++i) if (p->used[i] && !files[i].local_ready) {
                char url[1280],part[1120],sub[sizeof files[i].path];
                if (!make_url(p,files[i].name,url,sizeof url) || !fmt_ok(part,sizeof part,"%s.part",files[i].path)) {
                    fprintf(stderr,"pull: download path too long\n"); return 1;
                }
                strcpy(sub,files[i].path); char *sl=strrchr(sub,'/'); *sl=0;
                if (make_dirs(sub)) { fprintf(stderr,"pull: cannot create %s\n",sub); return 1; }
                const char *argv[]={"curl","-L","--globoff","--fail","--retry","3","--retry-delay","2",
                                    "-C","-","--progress-bar","-o",part,url,NULL};
                int code=-1;
                if (run(argv,NULL,1,NULL,NULL,0,&code)!=PULL_OK || code) {
                    fprintf(stderr,"\npull: curl failed (exit code %d); run the same command again to resume\n",code); return 1;
                }
                fprintf(stderr,"\n");
                uint64_t actual;
                if (local_size(part,&actual)!=1 || (files[i].size_known ? actual!=files[i].size : !actual)) {
                    fprintf(stderr,"pull: %s does not match the advertised size\n",part); return 1;
                }
                if (i==PULL_MODEL_FILE && variant_name(target->name)) {
                    PullFile staged=*target;
                    staged.local_present=staged.local_known=staged.local_ready=1; staged.local_size=actual;
                    check=inspect_model(&staged,part,NULL);
                    if (!accept_model(&check,part)) return 1; /* retain stage for diagnosis, never publish */
                    /* Another writer may have finished the destination while curl ran. */
                    refresh(target);
                    if (!target->local_known || target->local_ready) {
                        check=inspect_model(target,target->path,NULL);
                        if (!accept_model(&check,target->path)) return 1;
                        continue; /* valid destination: leave the staged file untouched */
                    }
                }
                if (replace_download(part,files[i].path)) { fprintf(stderr,"pull: cannot rename %s\n",part); return 1; }
            }
        }
        for (int i=0;i<3;++i) if (p->used[i]) {
            refresh(&files[i]);
            if (!files[i].local_ready) { fprintf(stderr,"pull: %s is missing or incomplete after download\n",files[i].path); return 1; }
        }
        /* hf writes to the destination itself. Check its final directory too,
           and don't report ready if an existing target changed during extras. */
        check=inspect_model(target,target->path,NULL);
        if (!accept_model(&check,target->path)) return 1;
    }
    strcpy(model_path,files[PULL_MODEL_FILE].path);
    if (p->used[PULL_DRAFT_FILE]) strcpy(draft_path,files[PULL_DRAFT_FILE].path);
    if (!dry) fprintf(stderr,"pull: ready: %s\n",model_path);
    return 0;
}
int pull_preview_execute(const PullPreview *p,int dry,char *model_path,size_t mcap,char *draft_path,size_t dcap) {
    return execute(p,dry,NULL,model_path,mcap,draft_path,dcap);
}

int pull_model(const PullOptions *o,const Hardware *hw,char *model_path,size_t mcap,char *draft_path,size_t dcap) {
    char repo[200],file[256],err[256];
    if (model_path && mcap) *model_path=0;
    if (draft_path && dcap) *draft_path=0;
    if (!o || !o->dir || !*o->dir || !model_path || !draft_path || !mcap || !dcap ||
        parse_spec(o->spec,repo,sizeof repo,file,sizeof file) || !usable_path(repo)) {
        fprintf(stderr,"pull: use OWNER/NAME or OWNER/NAME:FILE.vklm and a destination directory\n"); return 1;
    }
    Tools t=discover_tools();
    if (!t.hf && !t.curl) {
        fprintf(stderr,"pull: neither the Hugging Face CLI (hf) nor curl was found. Install huggingface_hub or download the file manually and use -m FILE.\n");
        return 1;
    }
    PullCatalog *c=NULL; PullPreview *p=NULL; int rc=1;
    if (t.curl) {
        PullStatus status=pull_catalog_fetch(o->spec,&c,err,sizeof err);
        if (status!=PULL_OK && !(status==PULL_UNAVAILABLE && t.hf && *file)) {
            fprintf(stderr,"pull: %s: %s\n",repo,err); goto done;
        }
    } else if (!*file) { fprintf(stderr,"pull: without curl name the file: --pull %s:MODEL.vklm\n",repo); goto done; }
    if (pull_preview_select(o,hw,c,&p,err,sizeof err)!=PULL_OK) { fprintf(stderr,"pull: %s\n",err); goto done; }
    rc=execute(p,o->dry,&t,model_path,mcap,draft_path,dcap);
done:
    pull_preview_free(p); pull_catalog_free(c); return rc;
}
