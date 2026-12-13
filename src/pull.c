/* One-command model download (--pull). See pull.h. */
#include "pull.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *s; size_t n, cap; } Buf;
static void buf_add(Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2 + 256; b->s = (char *)realloc(b->s, b->cap); }
    memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
typedef struct { char name[256]; uint64_t size; } RFile;

/* Runs a program. forward: its output goes to stderr as it comes (progress bars), else it is collected in *out. */
static int run(const char *const *argv, const char *const *env, int forward, char **out, int timeout_ms, int *code) {
    char err[200];
    Proc *p = proc_start(argv, env, NULL, forward ? 1 : 0, NULL, 0, err, sizeof err);
    if (!p) { *code = -1; if (out) *out = NULL; return -1; }
    Buf b = {0}; char tmp[4096]; double t0 = now_sec();
    for (;;) {
        int n = proc_read(p, tmp, sizeof tmp, 200);
        if (n < 0) break;
        if (n > 0) { if (forward) { fwrite(tmp, 1, (size_t)n, stderr); fflush(stderr); } else buf_add(&b, tmp, (size_t)n); }
        if (timeout_ms > 0 && (now_sec() - t0) * 1000.0 > timeout_ms) { proc_kill(p); break; }
    }
    int c = -1;
    proc_wait(p, 15000, &c);
    proc_free(p);
    *code = c;
    if (out) *out = b.s ? b.s : (char *)calloc(1, 1);
    return 0;
}
static int tool_works(const char *exe) {
    const char *argv[3] = {exe, "--version", NULL};
    char *out = NULL; int code = -1;
    run(argv, NULL, 0, &out, 15000, &code);
    free(out);
    return code == 0;
}

static int name_ok(const char *s, int slash) {
    if (!*s || *s == '.') return 0;
    for (; *s; s++)
        if (!isalnum((unsigned char)*s) && *s != '.' && *s != '_' && *s != '-' && !(slash && *s == '/')) return 0;
    return 1;
}
static int parse_spec(const char *spec, char *repo, size_t rn, char *file, size_t fn) {
    if (strlen(spec) > 190) return -1;
    char t[400]; snprintf(t, sizeof t, "%s", spec);
    const char *p = t;
    const char *pre[] = {"https://huggingface.co/", "http://huggingface.co/", "hf.co/", "hf://", NULL};
    for (int i = 0; pre[i]; i++) if (!strncmp(p, pre[i], strlen(pre[i]))) { p += strlen(pre[i]); break; }
    char *colon = strchr((char *)p, ':');
    file[0] = 0;
    if (colon) { *colon = 0; snprintf(file, fn, "%s", colon + 1); }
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

static int list_repo(const char *endpoint, const char *repo, RFile **files, int *nf, int *gated) {
    char url[600];
    snprintf(url, sizeof url, "%s/api/models/%s?blobs=true", endpoint, repo);
    const char *argv[] = {"curl", "-sS", "-L", "--fail", "--max-time", "30", url, NULL};
    char *out = NULL; int code = -1;
    if (run(argv, NULL, 0, &out, 40000, &code) || code != 0) { free(out); return -1; }
    cJSON *j = cJSON_Parse(out);
    free(out);
    const cJSON *sib = j ? cJSON_GetObjectItemCaseSensitive(j, "siblings") : NULL;
    if (!cJSON_IsArray(sib)) { cJSON_Delete(j); return -1; }
    *gated = j && cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(j, "gated"));
    int n = cJSON_GetArraySize(sib), k = 0;
    *files = (RFile *)calloc((size_t)n + 1, sizeof(RFile));
    for (const cJSON *s = sib->child; s; s = s->next) {
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(s, "rfilename"), *sz = cJSON_GetObjectItemCaseSensitive(s, "size");
        if (!cJSON_IsString(nm) || strlen(nm->valuestring) >= sizeof (*files)[0].name) continue;
        snprintf((*files)[k].name, sizeof (*files)[k].name, "%s", nm->valuestring);
        (*files)[k].size = cJSON_IsNumber(sz) ? (uint64_t)sz->valuedouble : 0;
        k++;
    }
    *nf = k;
    cJSON_Delete(j);
    return 0;
}
static const RFile *find_file(const RFile *f, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(f[i].name, name)) return &f[i];
    return NULL;
}

typedef struct { const char *name; uint64_t size; char local[1100]; int have; } Want;

int pull_model(const PullOptions *o, const Hardware *hw, char *model_path, size_t mcap, char *draft_path, size_t dcap) {
    char repo[200], file[260];
    model_path[0] = 0; draft_path[0] = 0;
    if (parse_spec(o->spec, repo, sizeof repo, file, sizeof file)) {
        fprintf(stderr, "pull: '%s' is not a model name. Use OWNER/NAME or OWNER/NAME:FILE.vklm, e.g. --pull Topurrra/Qwen3.5-4B-VKLM\n", o->spec);
        return 1;
    }
    const char *endpoint = getenv("HF_ENDPOINT");
    char ep[200]; snprintf(ep, sizeof ep, "%s", endpoint && endpoint[0] ? endpoint : "https://huggingface.co");
    for (size_t n = strlen(ep); n && ep[n - 1] == '/'; n--) ep[n - 1] = 0;
    /* tools: the Hugging Face CLI downloads (resumes, skips what is complete); curl lists the files and is the fallback */
    const char *force = getenv("VKLLM_PULL_TOOL");
    const char *hf = NULL;
    if (!force || strcmp(force, "curl")) { if (tool_works("hf")) hf = "hf"; else if (tool_works("huggingface-cli")) hf = "huggingface-cli"; }
    int have_curl = (!force || strcmp(force, "hf")) && tool_works("curl");
    if (force && !strcmp(force, "hf") && !hf) have_curl = tool_works("curl");   /* hf asked for but missing: say so below */
    if (!hf && !have_curl) {
        char dirs[600]; snprintf(dirs, sizeof dirs, "%s/%s", o->dir, strchr(repo, '/') + 1);
        fprintf(stderr, "pull: neither the Hugging Face CLI (hf) nor curl was found, and vkllm has no downloader of its own. Either:\n"
                        "  - install the CLI:  pip install -U huggingface_hub   (then run this command again), or\n"
                        "  - download the file yourself from %s/%s/tree/main into %s\n"
                        "    (PowerShell:  Invoke-WebRequest %s/%s/resolve/main/%s -OutFile %s\\%s), then use  -m FILE\n",
                ep, repo, dirs, ep, repo, file[0] ? file : "FILE.vklm", strchr(repo, '/') + 1, file[0] ? file : "FILE.vklm");
        return 1;
    }
    RFile *files = NULL; int nf = 0, gated = 0, listed = 0;
    if (have_curl) {
        listed = !list_repo(ep, repo, &files, &nf, &gated);
        if (!listed && !(hf && file[0])) {
            fprintf(stderr, "pull: cannot read the file list of %s from %s (no network, or no such repo?)\n", repo, ep);
            return 1;
        }
    } else if (!file[0]) {
        fprintf(stderr, "pull: without curl the file list cannot be read: name the file, e.g. --pull %s:MODEL.vklm\n", repo);
        return 1;
    }
    if (gated) fprintf(stderr, "pull: note: %s is gated; log in first with  hf auth login\n", repo);
    /* which file */
    if (!file[0]) {
        const char *names[64]; int cnt = 0;
        for (int i = 0; i < nf && cnt < 64; i++) if (ends_with(files[i].name, ".vklm") || ends_with(files[i].name, ".q4pc")) names[cnt++] = files[i].name;
        if (!cnt) { fprintf(stderr, "pull: %s has no .vklm file\n", repo); free(files); return 1; }
        int k = cnt == 1 ? 0 : auto_pick_variant(hw, names, cnt);
        snprintf(file, sizeof file, "%s", names[k]);
        if (cnt > 1) {
            fprintf(stderr, "pull: %s has %d model files:", repo, cnt);
            for (int i = 0; i < cnt; i++) fprintf(stderr, " %s%s", names[i], i == k ? "*" : "");
            fprintf(stderr, "\n      * = the one that suits this PC; name another one with --pull %s:FILE\n", repo);
        }
    } else if (listed && !find_file(files, nf, file)) {
        fprintf(stderr, "pull: %s has no file called %s. Files:", repo, file);
        for (int i = 0; i < nf; i++) fprintf(stderr, " %s", files[i].name);
        fprintf(stderr, "\n");
        free(files); return 1;
    }
    char dir[900]; snprintf(dir, sizeof dir, "%s/%s", o->dir, strchr(repo, '/') + 1);
    Want w[3]; int nw = 0;
    const RFile *rf;
    w[nw].name = file; rf = find_file(files, nf, file); w[nw].size = rf ? rf->size : 0; nw++;
    if (!listed || find_file(files, nf, "config.json")) { w[nw].name = "config.json"; rf = find_file(files, nf, "config.json"); w[nw].size = rf ? rf->size : 0; nw++; }
    static char draft_name[260];
    draft_name[0] = 0;
    if (o->want_draft)
        for (int i = 0; i < nf; i++) if (ends_with(files[i].name, ".dflash2") || ends_with(files[i].name, ".dflash")) { snprintf(draft_name, sizeof draft_name, "%s", files[i].name); w[nw].name = draft_name; w[nw].size = files[i].size; nw++; break; }
    int need = 0;
    for (int i = 0; i < nw; i++) {
        snprintf(w[i].local, sizeof w[i].local, "%s/%s", dir, w[i].name);
        uint64_t have = file_size_utf8(w[i].local);
        w[i].have = have > 0 && (w[i].size ? have == w[i].size : 1);
        if (!w[i].have) need++;
    }
    fprintf(stderr, "pull: %s -> %s/  (%s)\n", repo, dir, hf ? hf : "curl");
    for (int i = 0; i < nw; i++) {
        char sz[24] = "";
        if (w[i].size) { if (w[i].size >= 100000000ull) snprintf(sz, sizeof sz, "%.2f GB", (double)w[i].size / 1e9); else snprintf(sz, sizeof sz, "%.1f MB", (double)w[i].size / 1e6); }
        fprintf(stderr, "      %-40s %9s  %s\n", w[i].name, sz, w[i].have ? "already there" : (o->dry ? "would be downloaded" : "downloading"));
    }
    int rc = 0;
    if (!o->dry && need) {
        if (make_dirs(dir)) { fprintf(stderr, "pull: cannot create %s\n", dir); free(files); return 1; }
        if (hf) {
            const char *argv[16]; int a = 0;
            argv[a++] = hf; argv[a++] = "download"; argv[a++] = repo;
            for (int i = 0; i < nw; i++) argv[a++] = w[i].name;
            argv[a++] = "--local-dir"; argv[a++] = dir; argv[a] = NULL;
            int code = -1;
            /* hf's Xet transfer layer stalled on some machines (0 bytes, no error): plain HTTP, which resumes, unless the user chose */
            const char *env[2] = {"HF_HUB_DISABLE_XET=1", NULL};
            if (run(argv, getenv("HF_HUB_DISABLE_XET") ? NULL : env, 1, NULL, 0, &code) || code != 0) { fprintf(stderr, "\npull: '%s download' failed (exit code %d)\n", hf, code); rc = 1; }
        } else {
            for (int i = 0; i < nw && !rc; i++) {
                if (w[i].have) continue;
                char url[700], part[1150];
                snprintf(url, sizeof url, "%s/%s/resolve/main/%s", ep, repo, w[i].name);
                snprintf(part, sizeof part, "%s.part", w[i].local);
                char sub[1100]; snprintf(sub, sizeof sub, "%s", w[i].local);
                char *sl = strrchr(sub, '/'); if (sl) { *sl = 0; make_dirs(sub); }
                const char *argv[] = {"curl", "-L", "--fail", "--retry", "3", "--retry-delay", "2", "-C", "-", "--progress-bar", "-o", part, url, NULL};
                int code = -1;
                if (run(argv, NULL, 1, NULL, 0, &code) || code != 0) { fprintf(stderr, "\npull: curl failed (exit code %d); run the same command again to resume\n", code); rc = 1; break; }
                fprintf(stderr, "\n");
                if (w[i].size && file_size_utf8(part) != w[i].size) { fprintf(stderr, "pull: %s has the wrong size (%llu bytes, expected %llu)\n", w[i].name, (unsigned long long)file_size_utf8(part), (unsigned long long)w[i].size); rc = 1; break; }
                remove(w[i].local);
                if (rename(part, w[i].local)) { fprintf(stderr, "pull: cannot rename %s\n", part); rc = 1; }
            }
        }
        for (int i = 0; i < nw && !rc; i++) {   /* the result */
            uint64_t have = file_size_utf8(w[i].local);
            if (!have || (w[i].size && have != w[i].size)) { fprintf(stderr, "pull: %s is missing or incomplete after the download\n", w[i].local); rc = 1; }
        }
    }
    if (!rc) {
        snprintf(model_path, mcap, "%s", w[0].local);
        if (draft_name[0]) snprintf(draft_path, dcap, "%s/%s", dir, draft_name);
        if (!o->dry) fprintf(stderr, "pull: ready: %s\n", model_path);
    }
    free(files);
    return rc;
}
