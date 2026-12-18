/* Tools for the model: the tools file, the MCP client, command tools, the tools prompt,
   the call filter and the call reader. See tools.h. */
#include "tools.h"
#include "platform.h"
#include "cJSON.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VT_TEXT, VT_INT, VT_NUM, VT_BOOL, VT_ENUM };

typedef struct {
    char *name, *desc, *remote;     /* name shown to the model, description, name at the server */
    cJSON *schema;                  /* parameters: a JSON schema object */
    int server, command, allow;     /* where it runs (-1 for the other kind); run without asking */
    int np; char **pn; int *pt; cJSON **pe; uint64_t req;   /* parameters: names, kinds, enums, required */
} Tool;

typedef struct {
    char *name, **argv, **env, *cwd;
    Proc *p;
    int id;
    char *line; size_t nline, capline;
} Server;

typedef struct { char **argv, *stdin_t, *cwd; } Command;

struct Tools {
    Tool *t; int n, cap;
    Server *s; int ns;
    Command *c; int nc;
    int timeout_ms, result_max, quiet;
    char *log_path, *dir;
    FILE *log;
};

/* ------------------------------------------------------------------ small helpers */
typedef struct { char *s; size_t n, cap; } Sb;
static void sb_put(Sb *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2 + 64; b->s = (char *)realloc(b->s, b->cap); }
    memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static void sb_str(Sb *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_chr(Sb *b, char c) { sb_put(b, &c, 1); }
static void sb_fmt(Sb *b, const char *fmt, ...) {
    char tmp[512]; va_list ap; va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap);
    if (n >= (int)sizeof tmp) {
        char *big = (char *)malloc((size_t)n + 1);
        va_start(ap, fmt); vsnprintf(big, (size_t)n + 1, fmt, ap); va_end(ap);
        sb_put(b, big, (size_t)n); free(big);
    } else if (n > 0) sb_put(b, tmp, (size_t)n);
}
static char *sb_take(Sb *b) { if (!b->s) sb_put(b, "", 0); return b->s; }
static char *xstrdup(const char *s) { size_t n = strlen(s); char *d = (char *)malloc(n + 1); memcpy(d, s, n + 1); return d; }
static int is_ws(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* Bytes that are not valid UTF-8 become '?', so the tokenizer and the console only see text. */
static void utf8_clean(char *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        int k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        int ok = k > 0 && i + k <= n;
        for (int j = 1; ok && j < k; j++) ok = ((unsigned char)s[i + j] >> 6) == 2;
        if (c == 0) ok = 0;
        if (!ok) { s[i++] = '?'; continue; }
        i += k;
    }
}
/* Cuts s to at most max bytes at a character boundary, with a note. */
static char *cap_text(char *s, int max) {
    size_t n = strlen(s);
    if (max <= 0 || n <= (size_t)max) return s;
    size_t k = (size_t)max;
    while (k > 0 && ((unsigned char)s[k] >> 6) == 2) k--;
    Sb b = {0};
    sb_put(&b, s, k);
    sb_fmt(&b, "\n[... cut here: the full answer had %zu bytes; ask for less if you need the rest]", n);
    free(s);
    return sb_take(&b);
}
static char *trim_dup(const char *s) {
    while (is_ws((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n && is_ws((unsigned char)s[n - 1])) n--;
    char *d = (char *)malloc(n + 1); memcpy(d, s, n); d[n] = 0;
    return d;
}

/* ------------------------------------------------------------------ JSON written like Python's json.dumps */
/* The chat template writes the tools with Python's json.dumps (ensure_ascii off, ", " and ": "
   between items), so the model saw exactly that while it was trained. */
static void py_str(Sb *b, const char *s) {
    sb_chr(b, '"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"': sb_str(b, "\\\""); break;
        case '\\': sb_str(b, "\\\\"); break;
        case '\n': sb_str(b, "\\n"); break;
        case '\r': sb_str(b, "\\r"); break;
        case '\t': sb_str(b, "\\t"); break;
        case '\b': sb_str(b, "\\b"); break;
        case '\f': sb_str(b, "\\f"); break;
        default:
            if (*p < 0x20) sb_fmt(b, "\\u%04x", *p); else sb_chr(b, (char)*p);
        }
    }
    sb_chr(b, '"');
}
static void py_num(Sb *b, double d) {
    if (d == floor(d) && fabs(d) < 1e16) { sb_fmt(b, "%.0f", d); return; }
    char t[40];
    for (int p = 1; p <= 17; p++) { snprintf(t, sizeof t, "%.*g", p, d); if (strtod(t, NULL) == d) break; }
    sb_str(b, t);
}
static void py_json(Sb *b, const cJSON *v) {
    if (!v || cJSON_IsNull(v)) sb_str(b, "null");
    else if (cJSON_IsTrue(v)) sb_str(b, "true");
    else if (cJSON_IsFalse(v)) sb_str(b, "false");
    else if (cJSON_IsNumber(v)) py_num(b, v->valuedouble);
    else if (cJSON_IsString(v)) py_str(b, v->valuestring);
    else if (cJSON_IsArray(v) || cJSON_IsObject(v)) {
        int obj = cJSON_IsObject(v), first = 1;
        sb_chr(b, obj ? '{' : '[');
        for (const cJSON *c = v->child; c; c = c->next) {
            if (!first) sb_str(b, ", ");
            first = 0;
            if (obj) { py_str(b, c->string ? c->string : ""); sb_str(b, ": "); }
            py_json(b, c);
        }
        sb_chr(b, obj ? '}' : ']');
    } else sb_str(b, "null");
}

/* ------------------------------------------------------------------ the tools list */
static int find_tool(const Tools *T, const char *name) {
    for (int i = 0; i < T->n; i++) if (!strcmp(T->t[i].name, name)) return i;
    return -1;
}
static int find_param(const Tool *t, const char *name) {
    for (int i = 0; i < t->np; i++) if (!strcmp(t->pn[i], name)) return i;
    return -1;
}
static int name_ok(const char *s) {
    if (!*s || strlen(s) > 128) return 0;
    for (; *s; s++) if (is_ws((unsigned char)*s) || *s == '<' || *s == '>') return 0;
    return 1;
}
/* What kind of value a parameter takes, from its schema (only simple kinds are checked). */
static int value_kind(const cJSON *prop, cJSON **en) {
    *en = NULL;
    const cJSON *e = cJSON_GetObjectItemCaseSensitive(prop, "enum");
    if (cJSON_IsArray(e) && cJSON_GetArraySize(e) > 0) {
        int ok = 1;
        for (const cJSON *x = e->child; x && ok; x = x->next) {
            if (cJSON_IsNumber(x)) continue;
            if (!cJSON_IsString(x) || !x->valuestring[0] || strlen(x->valuestring) > 64) { ok = 0; break; }
            for (const char *c = x->valuestring; *c; c++) if (is_ws((unsigned char)*c) || *c == '<') ok = 0;
        }
        if (ok) { *en = (cJSON *)e; return VT_ENUM; }
    }
    const cJSON *ty = cJSON_GetObjectItemCaseSensitive(prop, "type");
    if (!cJSON_IsString(ty)) return VT_TEXT;
    if (!strcmp(ty->valuestring, "integer")) return VT_INT;
    if (!strcmp(ty->valuestring, "number")) return VT_NUM;
    if (!strcmp(ty->valuestring, "boolean")) return VT_BOOL;
    return VT_TEXT;
}
static const char *schema_type(const Tool *t, int p) {
    const cJSON *props = cJSON_GetObjectItemCaseSensitive(t->schema, "properties");
    const cJSON *pr = cJSON_GetObjectItemCaseSensitive(props, t->pn[p]);
    const cJSON *ty = cJSON_GetObjectItemCaseSensitive(pr, "type");
    return cJSON_IsString(ty) ? ty->valuestring : "";
}

/* Adds a tool; takes ownership of schema. */
static void add_tool(Tools *T, const char *name, const char *desc, cJSON *schema, int server, int command, const char *prefix) {
    char nm[300];
    snprintf(nm, sizeof nm, "%s", name);
    if (!name_ok(nm)) {
        fprintf(stderr, "[tools] skipping a tool with an unusable name: '%s'\n", name);
        cJSON_Delete(schema); return;
    }
    if (find_tool(T, nm) >= 0) {
        snprintf(nm, sizeof nm, "%s_%s", prefix, name);
        if (find_tool(T, nm) >= 0 || !name_ok(nm)) { fprintf(stderr, "[tools] skipping a second tool called '%s'\n", name); cJSON_Delete(schema); return; }
        fprintf(stderr, "[tools] two tools are called '%s'; the one from '%s' is shown as '%s'\n", name, prefix, nm);
    }
    if (!cJSON_IsObject(schema)) { cJSON_Delete(schema); schema = cJSON_CreateObject(); }
    if (!cJSON_GetObjectItemCaseSensitive(schema, "type")) cJSON_AddStringToObject(schema, "type", "object");
    if (T->n == T->cap) { T->cap = T->cap ? T->cap * 2 : 16; T->t = (Tool *)realloc(T->t, sizeof(Tool) * T->cap); }
    Tool *t = &T->t[T->n++];
    memset(t, 0, sizeof *t);
    t->name = xstrdup(nm); t->remote = xstrdup(name); t->desc = xstrdup(desc ? desc : "");
    t->schema = schema; t->server = server; t->command = command;
    const cJSON *props = cJSON_GetObjectItemCaseSensitive(schema, "properties");
    int n = cJSON_IsObject(props) ? cJSON_GetArraySize(props) : 0;
    t->pn = (char **)calloc(n + 1, sizeof(char *)); t->pt = (int *)calloc(n + 1, sizeof(int)); t->pe = (cJSON **)calloc(n + 1, sizeof(cJSON *));
    for (const cJSON *p = props ? props->child : NULL; p; p = p->next) {
        if (!p->string || !name_ok(p->string)) continue;
        t->pn[t->np] = xstrdup(p->string);
        t->pt[t->np] = value_kind(p, &t->pe[t->np]);
        t->np++;
    }
    const cJSON *req = cJSON_GetObjectItemCaseSensitive(schema, "required");
    for (const cJSON *r = cJSON_IsArray(req) ? req->child : NULL; r; r = r->next) {
        if (!cJSON_IsString(r)) continue;
        int k = find_param(t, r->valuestring);
        if (k >= 0 && k < 64) t->req |= 1ull << k;
    }
}
static void drop_tool(Tools *T, int i) {
    Tool *t = &T->t[i];
    free(t->name); free(t->desc); free(t->remote); cJSON_Delete(t->schema);
    for (int k = 0; k < t->np; k++) free(t->pn[k]);
    free(t->pn); free(t->pt); free(t->pe);
    memmove(T->t + i, T->t + i + 1, sizeof(Tool) * (T->n - i - 1));
    T->n--;
}

/* ------------------------------------------------------------------ MCP over stdio */
static void tlog(Tools *T, const char *dir, const char *who, const char *s, size_t n) {
    if (!T->log) return;
    fprintf(T->log, "%s %s: %.*s%s\n", dir, who, (int)(n > 4000 ? 4000 : n), s, n > 4000 ? " [...]" : "");
    fflush(T->log);
}
static int send_json(Tools *T, Server *s, cJSON *msg) {
    char *txt = cJSON_PrintUnformatted(msg);
    size_t n = strlen(txt);
    tlog(T, "->", s->name, txt, n);
    int r = proc_write(s->p, txt, n);
    if (!r) r = proc_write(s->p, "\n", 1);
    free(txt);
    return r;
}
static void server_stop(Server *s) { if (s->p) { proc_free(s->p); s->p = NULL; } s->nline = 0; }

/* Answers what a server may ask the client. */
static void answer_request(Tools *T, Server *s, cJSON *msg) {
    const cJSON *method = cJSON_GetObjectItemCaseSensitive(msg, "method");
    cJSON *r = cJSON_CreateObject();
    cJSON_AddStringToObject(r, "jsonrpc", "2.0");
    cJSON_AddItemToObject(r, "id", cJSON_Duplicate(cJSON_GetObjectItemCaseSensitive(msg, "id"), 1));
    if (cJSON_IsString(method) && !strcmp(method->valuestring, "ping")) cJSON_AddItemToObject(r, "result", cJSON_CreateObject());
    else if (cJSON_IsString(method) && !strcmp(method->valuestring, "roots/list")) {
        cJSON *res = cJSON_CreateObject(); cJSON_AddItemToObject(res, "roots", cJSON_CreateArray());
        cJSON_AddItemToObject(r, "result", res);
    } else {
        cJSON *e = cJSON_CreateObject();
        cJSON_AddNumberToObject(e, "code", -32601);
        cJSON_AddStringToObject(e, "message", "not supported by this client");
        cJSON_AddItemToObject(r, "error", e);
    }
    send_json(T, s, r);
    cJSON_Delete(r);
}

/* Sends a request and waits for its answer. Returns the result (the caller deletes it) or NULL
   with *code (a JSON-RPC error code, or 0 for no answer) and the reason in err. */
static cJSON *rpc(Tools *T, Server *s, const char *method, cJSON *params, int timeout_ms, int *code, char *err, int cap) {
    *code = 0;
    if (!s->p) { snprintf(err, cap, "the tool server '%s' is not running", s->name); cJSON_Delete(params); return NULL; }
    int id = ++s->id;
    cJSON *msg = cJSON_CreateObject();
    cJSON_AddStringToObject(msg, "jsonrpc", "2.0");
    cJSON_AddNumberToObject(msg, "id", id);
    cJSON_AddStringToObject(msg, "method", method);
    if (params) cJSON_AddItemToObject(msg, "params", params);
    int bad = send_json(T, s, msg);
    cJSON_Delete(msg);
    if (bad) { snprintf(err, cap, "the tool server '%s' has stopped", s->name); server_stop(s); return NULL; }
    double t0 = now_sec();
    for (;;) {
        /* a complete line already read? */
        char *nl = s->nline ? (char *)memchr(s->line, '\n', s->nline) : NULL;
        if (nl) {
            size_t len = (size_t)(nl - s->line);
            tlog(T, "<-", s->name, s->line, len);
            cJSON *m = cJSON_ParseWithLength(s->line, len);
            memmove(s->line, nl + 1, s->nline - len - 1);
            s->nline -= len + 1;
            if (!m) continue;   /* not JSON (some servers print other things): skip */
            const cJSON *mid = cJSON_GetObjectItemCaseSensitive(m, "id");
            const cJSON *meth = cJSON_GetObjectItemCaseSensitive(m, "method");
            if (meth) { if (mid) answer_request(T, s, m); cJSON_Delete(m); continue; }   /* a request or a notification */
            if (!cJSON_IsNumber(mid) || (int)mid->valuedouble != id) { cJSON_Delete(m); continue; }
            cJSON *e = cJSON_GetObjectItemCaseSensitive(m, "error");
            if (e) {
                const cJSON *c = cJSON_GetObjectItemCaseSensitive(e, "code"), *em = cJSON_GetObjectItemCaseSensitive(e, "message");
                *code = cJSON_IsNumber(c) ? (int)c->valuedouble : -1;
                if (!*code) *code = -1;
                snprintf(err, cap, "%s", cJSON_IsString(em) ? em->valuestring : "error");
                cJSON_Delete(m); return NULL;
            }
            cJSON *res = cJSON_DetachItemFromObjectCaseSensitive(m, "result");
            cJSON_Delete(m);
            return res ? res : cJSON_CreateObject();
        }
        int left = timeout_ms - (int)((now_sec() - t0) * 1000);
        if (ctrlc_pressed()) { snprintf(err, cap, "stopped by the user"); server_stop(s); return NULL; }
        if (left <= 0) { snprintf(err, cap, "no answer from '%s' within %d s", s->name, timeout_ms / 1000); server_stop(s); return NULL; }
        if (s->nline + 65536 + 1 > s->capline) { s->capline = (s->nline + 65536 + 1) * 2; s->line = (char *)realloc(s->line, s->capline); }
        int got = proc_read(s->p, s->line + s->nline, 65536, left < 100 ? left : 100);
        if (got < 0) { snprintf(err, cap, "the tool server '%s' has stopped (see tool_log for its messages)", s->name); server_stop(s); return NULL; }
        s->nline += (size_t)got;
    }
}

static int server_start(Tools *T, Server *s, char *err, int cap) {
    s->p = proc_start((const char *const *)s->argv, (const char *const *)s->env, s->cwd, 0, T->log_path, 1, err, cap);
    if (!s->p) return -1;
    s->nline = 0;
    cJSON *pa = cJSON_CreateObject();
    cJSON_AddStringToObject(pa, "protocolVersion", "2025-06-18");
    cJSON_AddItemToObject(pa, "capabilities", cJSON_CreateObject());
    cJSON *ci = cJSON_CreateObject();
    cJSON_AddStringToObject(ci, "name", "vkllm"); cJSON_AddStringToObject(ci, "version", "1.0");
    cJSON_AddItemToObject(pa, "clientInfo", ci);
    int code;
    cJSON *r = rpc(T, s, "initialize", pa, T->timeout_ms, &code, err, cap);
    if (!r && code == 0) return -1;
    if (r) {   /* the handshake worked: say so (newer servers that skip it answer "method not found") */
        cJSON_Delete(r);
        cJSON *n = cJSON_CreateObject();
        cJSON_AddStringToObject(n, "jsonrpc", "2.0");
        cJSON_AddStringToObject(n, "method", "notifications/initialized");
        send_json(T, s, n);
        cJSON_Delete(n);
    }
    return 0;
}

/* Lists a server's tools (all pages). */
static int server_list(Tools *T, int si, char *err, int cap) {
    Server *s = &T->s[si];
    char *cursor = NULL;
    int count = 0;
    for (int page = 0; page < 100; page++) {
        cJSON *pa = cJSON_CreateObject();
        if (cursor) { cJSON_AddStringToObject(pa, "cursor", cursor); free(cursor); cursor = NULL; }
        int code;
        cJSON *r = rpc(T, s, "tools/list", pa, T->timeout_ms, &code, err, cap);
        if (!r) return -1;
        const cJSON *tl = cJSON_GetObjectItemCaseSensitive(r, "tools");
        for (const cJSON *x = cJSON_IsArray(tl) ? tl->child : NULL; x; x = x->next) {
            const cJSON *nm = cJSON_GetObjectItemCaseSensitive(x, "name"), *ds = cJSON_GetObjectItemCaseSensitive(x, "description");
            if (!cJSON_IsString(nm)) continue;
            cJSON *sc = cJSON_Duplicate(cJSON_GetObjectItemCaseSensitive(x, "inputSchema"), 1);
            add_tool(T, nm->valuestring, cJSON_IsString(ds) ? ds->valuestring : "", sc, si, -1, s->name);
            count++;
        }
        const cJSON *nc = cJSON_GetObjectItemCaseSensitive(r, "nextCursor");
        if (cJSON_IsString(nc) && nc->valuestring[0]) cursor = xstrdup(nc->valuestring);
        cJSON_Delete(r);
        if (!cursor) break;
    }
    free(cursor);
    return count;
}

/* ------------------------------------------------------------------ loading the tools file */
static char **str_list(const cJSON *a, int extra) {
    int n = cJSON_IsArray(a) ? cJSON_GetArraySize(a) : 0;
    char **v = (char **)calloc((size_t)n + extra + 1, sizeof(char *));
    int k = extra;
    for (const cJSON *x = n ? a->child : NULL; x; x = x->next)
        if (cJSON_IsString(x)) v[k++] = xstrdup(x->valuestring);
        else if (cJSON_IsNumber(x)) { char t[64]; snprintf(t, sizeof t, "%g", x->valuedouble); v[k++] = xstrdup(t); }
    return v;
}
static void free_list(char **v) { if (!v) return; for (char **p = v; *p; p++) free(*p); free(v); }
static int is_abs(const char *p) { return p[0] == '/' || p[0] == '\\' || (p[0] && p[1] == ':'); }
/* A relative path with a folder in it is relative to the tools file's folder. */
static char *resolve(const Tools *T, const char *p, int only_with_folder) {
    if (is_abs(p) || (only_with_folder && !strpbrk(p, "/\\")) || !T->dir[0]) return xstrdup(p);
    Sb b = {0}; sb_str(&b, T->dir); sb_str(&b, p);
    return sb_take(&b);
}
static int in_list(const cJSON *a, const char *name) {
    for (const cJSON *x = cJSON_IsArray(a) ? a->child : NULL; x; x = x->next)
        if (cJSON_IsString(x) && (!strcmp(x->valuestring, name) || !strcmp(x->valuestring, "*"))) return 1;
    return 0;
}

Tools *tools_load(const ToolsOptions *o) {
    FILE *f = fopen_utf8(o->path, "rb");
    if (!f) { fprintf(stderr, "[tools] cannot read the tools file '%s'\n", o->path); return NULL; }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *txt = (char *)malloc((size_t)len + 1);
    size_t got = fread(txt, 1, (size_t)len, f); txt[got] = 0;
    fclose(f);
    const char *body = txt;
    if ((unsigned char)body[0] == 0xEF && (unsigned char)body[1] == 0xBB && (unsigned char)body[2] == 0xBF) body += 3;
    const char *where = NULL;
    cJSON *root = cJSON_ParseWithOpts(body, &where, 0);
    if (!root || !cJSON_IsObject(root)) {
        int line = 1;
        for (const char *c = body; where && c < where && *c; c++) line += *c == '\n';
        fprintf(stderr, "[tools] %s: not valid JSON (near line %d)\n", o->path, line);
        free(txt); cJSON_Delete(root); return NULL;
    }
    free(txt);
    Tools *T = (Tools *)calloc(1, sizeof(Tools));
    T->timeout_ms = (o->timeout_s > 0 ? o->timeout_s : 120) * 1000;
    T->result_max = o->result_max;
    T->quiet = o->quiet;
    T->log_path = xstrdup(o->log_path ? o->log_path : "");
    if (T->log_path[0]) T->log = fopen_utf8(T->log_path, "ab");
    T->dir = xstrdup(o->path);
    { char *a = strrchr(T->dir, '/'), *b = strrchr(T->dir, '\\'); if (b > a) a = b; if (a) a[1] = 0; else T->dir[0] = 0; }
    char err[512];
    const cJSON *servers = cJSON_GetObjectItemCaseSensitive(root, "mcpServers");
    if (!servers) servers = cJSON_GetObjectItemCaseSensitive(root, "servers");   /* VS Code's name */
    const cJSON *qw = cJSON_GetObjectItemCaseSensitive(root, "vkllm");
    if (!qw) qw = cJSON_GetObjectItemCaseSensitive(root, "qwen4pc");   /* the old key still works */
    int nsv = cJSON_IsObject(servers) ? cJSON_GetArraySize(servers) : 0;
    T->s = (Server *)calloc((size_t)nsv + 1, sizeof(Server));
    for (const cJSON *sv = nsv ? servers->child : NULL; sv; sv = sv->next) {
        const char *name = sv->string ? sv->string : "?";
        if (cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(sv, "disabled"))) continue;
        const cJSON *cmd = cJSON_GetObjectItemCaseSensitive(sv, "command");
        if (!cJSON_IsString(cmd)) {
            fprintf(stderr, "[tools] '%s': only tool servers that run as a program (\"command\") are supported; skipped\n", name);
            continue;
        }
        Server *s = &T->s[T->ns];
        memset(s, 0, sizeof *s);
        s->name = xstrdup(name);
        s->argv = str_list(cJSON_GetObjectItemCaseSensitive(sv, "args"), 1);
        s->argv[0] = resolve(T, cmd->valuestring, 1);
        const cJSON *env = cJSON_GetObjectItemCaseSensitive(sv, "env");
        int ne = cJSON_IsObject(env) ? cJSON_GetArraySize(env) : 0, k = 0;
        s->env = (char **)calloc((size_t)ne + 1, sizeof(char *));
        for (const cJSON *e = ne ? env->child : NULL; e; e = e->next) {
            if (!cJSON_IsString(e) || !e->string) continue;
            Sb b = {0}; sb_str(&b, e->string); sb_chr(&b, '='); sb_str(&b, e->valuestring);
            s->env[k++] = sb_take(&b);
        }
        const cJSON *cwd = cJSON_GetObjectItemCaseSensitive(sv, "cwd");
        s->cwd = cJSON_IsString(cwd) ? resolve(T, cwd->valuestring, 0) : xstrdup(T->dir);
        double t0 = now_sec();
        int n = -1;
        if (!server_start(T, s, err, sizeof err)) n = server_list(T, T->ns, err, sizeof err);
        if (n < 0) {
            fprintf(stderr, "[tools] '%s' could not be started: %s\n", name, err);
            server_stop(s);
        } else if (!o->quiet) fprintf(stderr, "[tools] %s: %d tool%s (%.1f s)\n", name, n, n == 1 ? "" : "s", now_sec() - t0);
        T->ns++;
    }
    /* command tools: plain programs, the parameters filled into their arguments */
    const cJSON *cmds = cJSON_GetObjectItemCaseSensitive(qw, "commands");
    int ncmd = cJSON_IsObject(cmds) ? cJSON_GetArraySize(cmds) : 0;
    T->c = (Command *)calloc((size_t)ncmd + 1, sizeof(Command));
    for (const cJSON *c = ncmd ? cmds->child : NULL; c; c = c->next) {
        const char *name = c->string ? c->string : "?";
        const cJSON *cmd = cJSON_GetObjectItemCaseSensitive(c, "command");
        if (!cJSON_IsString(cmd)) { fprintf(stderr, "[tools] command tool '%s' has no \"command\"; skipped\n", name); continue; }
        Command *C = &T->c[T->nc];
        C->argv = str_list(cJSON_GetObjectItemCaseSensitive(c, "args"), 1);
        C->argv[0] = resolve(T, cmd->valuestring, 1);
        const cJSON *in = cJSON_GetObjectItemCaseSensitive(c, "stdin");
        C->stdin_t = cJSON_IsString(in) ? xstrdup(in->valuestring) : NULL;
        const cJSON *cwd = cJSON_GetObjectItemCaseSensitive(c, "cwd");
        C->cwd = cJSON_IsString(cwd) ? resolve(T, cwd->valuestring, 0) : xstrdup(T->dir);
        cJSON *schema = cJSON_CreateObject();
        cJSON_AddStringToObject(schema, "type", "object");
        const cJSON *params = cJSON_GetObjectItemCaseSensitive(c, "parameters");
        cJSON_AddItemToObject(schema, "properties", cJSON_IsObject(params) ? cJSON_Duplicate(params, 1) : cJSON_CreateObject());
        const cJSON *req = cJSON_GetObjectItemCaseSensitive(c, "required");
        if (cJSON_IsArray(req)) cJSON_AddItemToObject(schema, "required", cJSON_Duplicate(req, 1));
        const cJSON *ds = cJSON_GetObjectItemCaseSensitive(c, "description");
        add_tool(T, name, cJSON_IsString(ds) ? ds->valuestring : "", schema, -1, T->nc, "command");
        T->nc++;
    }
    /* which tools to show, what to call them, which run without asking */
    const cJSON *only = cJSON_GetObjectItemCaseSensitive(qw, "only"), *hide = cJSON_GetObjectItemCaseSensitive(qw, "hide");
    const cJSON *allow = cJSON_GetObjectItemCaseSensitive(qw, "allow"), *desc = cJSON_GetObjectItemCaseSensitive(qw, "describe");
    for (int i = T->n - 1; i >= 0; i--)
        if ((cJSON_IsArray(only) && !in_list(only, T->t[i].name)) || in_list(hide, T->t[i].name)) drop_tool(T, i);
    for (int i = 0; i < T->n; i++) {
        T->t[i].allow = in_list(allow, T->t[i].name);
        const cJSON *d = cJSON_GetObjectItemCaseSensitive(desc, T->t[i].name);
        if (cJSON_IsString(d)) { free(T->t[i].desc); T->t[i].desc = xstrdup(d->valuestring); }
    }
    cJSON_Delete(root);
    if (!T->n) fprintf(stderr, "[tools] no tools available from '%s'\n", o->path);
    return T;
}

Tools *tools_from_defs(const cJSON *defs) {
    Tools *T = (Tools *)calloc(1, sizeof *T);
    T->quiet = 1;
    for (const cJSON *d = cJSON_IsArray(defs) ? defs->child : NULL; d; d = d->next) {
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(d, "name"), *ds = cJSON_GetObjectItemCaseSensitive(d, "description");
        const cJSON *sc = cJSON_GetObjectItemCaseSensitive(d, "parameters");
        if (!sc) sc = cJSON_GetObjectItemCaseSensitive(d, "input_schema");
        if (!cJSON_IsString(nm)) continue;
        add_tool(T, nm->valuestring, cJSON_IsString(ds) ? ds->valuestring : "", sc ? cJSON_Duplicate(sc, 1) : cJSON_CreateObject(), -1, -1, "tool");
    }
    return T;
}

void tools_free(Tools *T) {
    if (!T) return;
    while (T->n) drop_tool(T, T->n - 1);
    free(T->t);
    for (int i = 0; i < T->ns; i++) {
        Server *s = &T->s[i];
        server_stop(s);
        free(s->name); free_list(s->argv); free_list(s->env); free(s->cwd); free(s->line);
    }
    for (int i = 0; i < T->nc; i++) { free_list(T->c[i].argv); free(T->c[i].stdin_t); free(T->c[i].cwd); }
    free(T->s); free(T->c); free(T->log_path); free(T->dir);
    if (T->log) fclose(T->log);
    free(T);
}
int tools_count(const Tools *T) { return T ? T->n : 0; }
const char *tools_name(const Tools *T, int i) { return T->t[i].name; }
int tools_always_allowed(const Tools *T, int i) { return i >= 0 && i < T->n && T->t[i].allow; }

/* One tool as Python's json.dumps writes it (ensure_ascii off, ", " and ": " between items).
   Qwen3.5 and Qwen4 use the same JSON; only the text around it differs. The caller frees it. */
char *tools_json(const Tools *T, int i) {
    const Tool *t = &T->t[i];
    Sb b = {0};
    sb_str(&b, "{\"type\": \"function\", \"function\": {\"name\": ");
    py_str(&b, t->name);
    sb_str(&b, ", \"description\": ");
    py_str(&b, t->desc);
    sb_str(&b, ", \"parameters\": ");
    py_json(&b, t->schema);
    sb_str(&b, "}}");
    return sb_take(&b);
}

char *tools_prompt(const Tools *T) {
    Sb b = {0};
    sb_str(&b, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (int i = 0; i < T->n; i++) {
        char *j = tools_json(T, i);
        sb_chr(&b, '\n');
        sb_str(&b, j);
        free(j);
    }
    sb_str(&b, "\n</tools>");
    sb_str(&b, "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
               "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
               "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
               "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
               "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
               "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    return sb_take(&b);
}

/* ------------------------------------------------------------------ the call filter */
enum { F_WS0, F_FOPEN, F_FNAME, F_BODY, F_TAG, F_PNAME, F_VAL, F_DONE, F_BAD };
static const char *K_FOPEN = "<function=", *K_PARAM = "<parameter=", *K_FEND = "</function>", *K_PEND = "</parameter>";

void cf_init(CallFilter *f) { memset(f, 0, sizeof *f); f->tool = f->param = -1; }
int cf_done(const CallFilter *f) { return f->st == F_DONE; }
int cf_in_value(const CallFilter *f) { return f->st == F_VAL && f->vt == VT_TEXT; }

static int prefix_of(const char *p, int n, const char *full) { return (int)strlen(full) >= n && !memcmp(p, full, (size_t)n); }
/* true / false in any case (True, FALSE: Python-style, as the reference parsers accept) */
static int prefix_ci(const char *p, int n, const char *full) {
    if ((int)strlen(full) < n) return 0;
    for (int i = 0; i < n; i++) if (tolower((unsigned char)p[i]) != full[i]) return 0;
    return 1;
}
/* number: -?[0-9]+(.[0-9]+)?([eE][-+]?[0-9]+)?  -> 1 = a valid start, 2 = complete */
static int num_check(const char *s, int n, int integer) {
    int st = 0;
    for (int i = 0; i < n; i++) {
        char c = s[i]; int d = c >= '0' && c <= '9';
        switch (st) {
        case 0: st = c == '-' ? 1 : d ? 2 : -1; break;
        case 1: st = d ? 2 : -1; break;
        case 2: st = d ? 2 : (c == '.' && !integer) ? 3 : ((c == 'e' || c == 'E') && !integer) ? 5 : -1; break;
        case 3: st = d ? 4 : -1; break;
        case 4: st = d ? 4 : (c == 'e' || c == 'E') ? 5 : -1; break;
        case 5: st = (c == '+' || c == '-') ? 6 : d ? 7 : -1; break;
        case 6: st = d ? 7 : -1; break;
        case 7: st = d ? 7 : -1; break;
        }
        if (st < 0) return 0;
    }
    return st == 2 || st == 4 || st == 7 ? 2 : 1;
}
static int enum_check(const cJSON *e, const char *s, int n) {
    int best = 0;
    for (const cJSON *x = e->child; x; x = x->next) {
        char t[72];
        if (cJSON_IsString(x)) snprintf(t, sizeof t, "%s", x->valuestring);
        else { Sb b = {0}; py_num(&b, x->valuedouble); snprintf(t, sizeof t, "%s", b.s); free(b.s); }
        if (prefix_of(s, n, t)) { if ((int)strlen(t) == n) return 2; best = 1; }
    }
    return best;
}
/* 1 = the value so far can still become valid, 2 = it is complete, 0 = wrong */
static int value_check(const Tool *t, int p, const char *s, int n) {
    switch (t->pt[p]) {
    case VT_INT: return num_check(s, n, 1);
    case VT_NUM: return num_check(s, n, 0);
    case VT_BOOL: return (prefix_ci(s, n, "true") && n == 4) || (prefix_ci(s, n, "false") && n == 5) ? 2 : prefix_ci(s, n, "true") || prefix_ci(s, n, "false");
    case VT_ENUM: return enum_check(t->pe[p], s, n);
    }
    return 2;
}
static int any_name_prefix(const Tools *T, const char *s, int n) {
    for (int i = 0; i < T->n; i++) if (prefix_of(s, n, T->t[i].name)) return 1;
    return 0;
}
static int any_param_prefix(const Tool *t, uint64_t given, const char *s, int n) {
    for (int i = 0; i < t->np; i++)
        if ((i >= 64 || !(given >> i & 1)) && prefix_of(s, n, t->pn[i])) return 1;
    return 0;
}

int cf_feed(CallFilter *f, const Tools *T, const char *s, int n) {
    for (int i = 0; i < n; i++) {
        char c = s[i];
        switch (f->st) {
        case F_WS0:
            if (is_ws((unsigned char)c)) break;
            if (c != '<') goto bad;
            f->st = F_FOPEN; f->li = 1; break;
        case F_FOPEN:
            if (c != K_FOPEN[f->li]) goto bad;
            if (!K_FOPEN[++f->li]) { f->st = F_FNAME; f->nb = 0; }
            break;
        case F_FNAME:
            if (c == '>') {
                f->buf[f->nb] = 0;
                f->tool = find_tool(T, f->buf);
                if (f->tool < 0) goto bad;
                f->st = F_BODY; break;
            }
            if (f->nb >= 128) goto bad;
            f->buf[f->nb++] = c;
            if (!any_name_prefix(T, f->buf, f->nb)) goto bad;
            break;
        case F_BODY:
            if (is_ws((unsigned char)c)) break;
            if (c != '<') goto bad;
            f->st = F_TAG; f->buf[0] = '<'; f->nb = 1; break;
        case F_TAG: {
            const Tool *t = &T->t[f->tool];
            int can_end = (t->req & ~f->given) == 0;
            f->buf[f->nb++] = c;
            int p = prefix_of(f->buf, f->nb, K_PARAM) && t->np > 0, e = can_end && prefix_of(f->buf, f->nb, K_FEND);
            if (!p && !e) goto bad;
            if (p && f->nb == (int)strlen(K_PARAM)) { f->st = F_PNAME; f->nb = 0; }
            else if (e && f->nb == (int)strlen(K_FEND)) f->st = F_DONE;
            break;
        }
        case F_PNAME: {
            const Tool *t = &T->t[f->tool];
            if (c == '>') {
                f->buf[f->nb] = 0;
                int k = find_param(t, f->buf);
                if (k < 0 || (k < 64 && (f->given >> k & 1))) goto bad;
                if (k < 64) f->given |= 1ull << k;
                f->param = k; f->vt = t->pt[k]; f->nv = 0; f->vdone = 0; f->term = 0;
                f->st = F_VAL; break;
            }
            if (f->nb >= 128) goto bad;
            f->buf[f->nb++] = c;
            if (!any_param_prefix(t, f->given, f->buf, f->nb)) goto bad;
            break;
        }
        case F_VAL:
            if (f->vt == VT_TEXT) {   /* free text up to </parameter> */
                if (c == K_PEND[f->term]) f->term++;
                else f->term = c == '<';
                if (!K_PEND[f->term]) f->st = F_BODY;
                break;
            }
            if (f->term > 0) {         /* a typed value: only the end tag may follow */
                if (c != K_PEND[f->term]) goto bad;
                if (!K_PEND[++f->term]) f->st = F_BODY;
                break;
            }
            if (c == '<') {
                if (value_check(&T->t[f->tool], f->param, f->vbuf, f->nv) != 2 || f->nv == 0) goto bad;
                f->term = 1; break;
            }
            if (is_ws((unsigned char)c)) { if (f->nv) f->vdone = 1; break; }
            if (f->vdone || f->nv >= 64) goto bad;
            f->vbuf[f->nv++] = c;
            if (!value_check(&T->t[f->tool], f->param, f->vbuf, f->nv)) goto bad;
            break;
        case F_DONE:
            if (!is_ws((unsigned char)c)) goto bad;
            break;
        default: goto bad;
        }
    }
    return 0;
bad:
    f->st = F_BAD;
    return -1;
}

/* Pilot eligibility, not new schema validation. Keep composition, enum, non-ASCII
   names and untracked required/property layouts on the ordinary filter. */
static int head_name(const char *s) {
    if (!s || !*s) return 0;
    for (; *s; ++s)
        if (!((*s >= 'A' && *s <= 'Z') || (*s >= 'a' && *s <= 'z') ||
              (*s >= '0' && *s <= '9') || *s == '_' || *s == '-')) return 0;
    return 1;
}
int tools_grammar_head_supported(const Tools *T) {
    if (!T || T->n < 1 || T->n > 16) return 0;
    for (int i = 0; i < T->n; ++i) {
        const Tool *t = &T->t[i];
        const cJSON *ty = cJSON_GetObjectItemCaseSensitive(t->schema, "type");
        const cJSON *pr = cJSON_GetObjectItemCaseSensitive(t->schema, "properties");
        const cJSON *rq = cJSON_GetObjectItemCaseSensitive(t->schema, "required");
        if (!head_name(t->name) || !cJSON_IsString(ty) || strcmp(ty->valuestring, "object") ||
            t->np > 64 || (pr && (!cJSON_IsObject(pr) || cJSON_GetArraySize(pr) != t->np)) ||
            (rq && !cJSON_IsArray(rq))) return 0;
        for (const cJSON *x = t->schema->child; x; x = x->next)
            if (!x->string || (strcmp(x->string, "type") && strcmp(x->string, "properties") &&
                strcmp(x->string, "required") && strcmp(x->string, "description") &&
                (strcmp(x->string, "additionalProperties") || !cJSON_IsBool(x)))) return 0;
        for (const cJSON *x = rq ? rq->child : NULL; x; x = x->next)
            if (!cJSON_IsString(x) || find_param(t, x->valuestring) < 0) return 0;
        for (int p = 0; p < t->np; ++p) {
            const cJSON *prop = cJSON_GetObjectItemCaseSensitive(pr, t->pn[p]);
            const char *kind = schema_type(t, p);
            if (!head_name(t->pn[p]) || find_param(t, t->pn[p]) != p || !cJSON_IsObject(prop) ||
                (strcmp(kind, "string") && strcmp(kind, "integer") &&
                 strcmp(kind, "number") && strcmp(kind, "boolean"))) return 0;
            for (const cJSON *x = prop->child; x; x = x->next)
                if (!x->string || (strcmp(x->string, "type") && strcmp(x->string, "description"))) return 0;
        }
    }
    return 1;
}
static int cf_head_payload(const CallFilter *f) {
    return f->st == F_VAL && (f->vt == VT_TEXT || !f->term);
}
int cf_grammar_head_starts(const CallFilter *f, const Tools *T, unsigned char starts[256]) {
    if (f->st != F_FOPEN && f->st != F_FNAME && f->st != F_TAG && f->st != F_PNAME &&
        !(f->st == F_VAL && !cf_head_payload(f))) return 0;
    int n = 0;
    /* A rejection from cf_feed cannot become legal by appending bytes. Use
       the actual automaton even for NUL and non-ASCII, never a BPE encode. */
    for (unsigned i = 0; i < 256; ++i) {
        CallFilter g = *f;
        unsigned char byte = (unsigned char)i;
        n += (starts[i] = (unsigned char)(cf_feed(&g, T, (const char *)&byte, 1) == 0));
    }
    return n > 8 ? -1 : n > 0;
}
int cf_grammar_head_piece(const CallFilter *f, const Tools *T, const char *s, int n) {
    if (n < 1 || n > 96) return 0;
    CallFilter g = *f;
    for (int i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (cf_head_payload(&g) || c == '\\' || (!is_ws(c) && (c < 32 || c > 126)) ||
            cf_feed(&g, T, s + i, 1)) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ reading a call */
static const char *skip_ws(const char *p) { while (is_ws((unsigned char)*p)) p++; return p; }

int tools_parse(const Tools *T, const char *text, ToolCall *c) {
    memset(c, 0, sizeof *c);
    c->tool = -1;
    Sb e = {0};
    const char *p = skip_ws(text);
    if (strncmp(p, K_FOPEN, strlen(K_FOPEN))) {
        sb_str(&e, "Error: a tool call must start with <function=NAME>.");
        c->error = sb_take(&e); return -1;
    }
    p += strlen(K_FOPEN);
    const char *gt = strchr(p, '>');
    char name[300];
    snprintf(name, sizeof name, "%.*s", gt ? (int)(gt - p) : 0, p);
    int ti = gt ? find_tool(T, name) : -1;
    if (ti < 0) {
        sb_fmt(&e, "Error: there is no tool called '%s'. The tools are:", name);
        for (int i = 0; i < T->n; i++) sb_fmt(&e, "%s %s", i ? "," : "", T->t[i].name);
        sb_chr(&e, '.');
        c->error = sb_take(&e); return -1;
    }
    const Tool *t = &T->t[ti];
    c->tool = ti;
    cJSON *args = cJSON_CreateObject();
    uint64_t given = 0;
    p = gt + 1;
    for (;;) {
        p = skip_ws(p);
        if (!*p || !strncmp(p, K_FEND, strlen(K_FEND))) break;
        if (strncmp(p, K_PARAM, strlen(K_PARAM))) { sb_fmt(&e, "Error: expected <parameter=NAME> or </function> in the call to %s.", t->name); break; }
        p += strlen(K_PARAM);
        gt = strchr(p, '>');
        if (!gt) { sb_str(&e, "Error: unfinished <parameter=...> tag."); break; }
        char pn[300];
        snprintf(pn, sizeof pn, "%.*s", (int)(gt - p), p);
        const char *v0 = gt + 1, *v1 = strstr(v0, K_PEND);
        if (!v1) { sb_fmt(&e, "Error: the value of '%s' has no </parameter>.", pn); break; }
        p = v1 + strlen(K_PEND);
        /* the value sits between a newline after the tag and one before the end tag */
        if (*v0 == '\r' && v0[1] == '\n') v0 += 2; else if (*v0 == '\n') v0++;
        if (v1 > v0 && v1[-1] == '\n') { v1--; if (v1 > v0 && v1[-1] == '\r') v1--; }
        char *val = (char *)malloc((size_t)(v1 - v0) + 1);
        memcpy(val, v0, (size_t)(v1 - v0)); val[v1 - v0] = 0;
        int k = find_param(t, pn);
        if (k < 0) {
            sb_fmt(&e, "Error: %s has no parameter '%s'. Its parameters are:", t->name, pn);
            for (int i = 0; i < t->np; i++) sb_fmt(&e, "%s %s", i ? "," : "", t->pn[i]);
            if (!t->np) sb_str(&e, " (none)");
            sb_chr(&e, '.');
            free(val); break;
        }
        if (k < 64) given |= 1ull << k;
        char *tv = trim_dup(val);
        const char *ty = schema_type(t, k);
        cJSON *jv = NULL;
        if (t->pt[k] == VT_INT || t->pt[k] == VT_NUM) {
            char *end; double d = strtod(tv, &end);
            if (end == tv || *end) sb_fmt(&e, "Error: '%s' must be a number, not '%s'.", pn, tv);
            else jv = cJSON_CreateNumber(d);
        } else if (t->pt[k] == VT_BOOL) {
            int n = (int)strlen(tv);
            if ((n == 4 && prefix_ci(tv, 4, "true")) || (n == 5 && prefix_ci(tv, 5, "false"))) jv = cJSON_CreateBool(n == 4);
            else sb_fmt(&e, "Error: '%s' must be true or false.", pn);
        } else if (t->pt[k] == VT_ENUM) {
            for (const cJSON *x = t->pe[k]->child; x && !jv; x = x->next) {
                if (cJSON_IsString(x) && !strcmp(x->valuestring, tv)) jv = cJSON_CreateString(tv);
                else if (cJSON_IsNumber(x)) { char *end; double d = strtod(tv, &end); if (end != tv && !*end && d == x->valuedouble) jv = cJSON_CreateNumber(d); }
            }
            if (!jv) sb_fmt(&e, "Error: '%s' must be one of the allowed values.", pn);
        } else if (!strcmp(ty, "object") || !strcmp(ty, "array")) {
            jv = cJSON_Parse(tv);
            if (!jv || (ty[0] == 'o' ? !cJSON_IsObject(jv) : !cJSON_IsArray(jv))) {
                cJSON_Delete(jv); jv = NULL;
                sb_fmt(&e, "Error: '%s' must be a JSON %s.", pn, ty);
            }
        } else jv = cJSON_CreateString(val);
        free(tv); free(val);
        if (!jv) break;
        cJSON_DeleteItemFromObjectCaseSensitive(args, pn);
        cJSON_AddItemToObject(args, pn, jv);
    }
    if (!e.n) {
        uint64_t missing = t->req & ~given;
        if (missing) {
            sb_fmt(&e, "Error: %s needs these parameters:", t->name);
            int first = 1;
            for (int i = 0; i < t->np && i < 64; i++) if (missing >> i & 1) { sb_fmt(&e, "%s %s", first ? "" : ",", t->pn[i]); first = 0; }
            sb_chr(&e, '.');
        }
    }
    if (e.n) { cJSON_Delete(args); c->error = sb_take(&e); return -1; }
    c->args = cJSON_PrintUnformatted(args);
    cJSON_Delete(args);
    return 0;
}

void tools_call_free(ToolCall *c) { free(c->args); free(c->error); memset(c, 0, sizeof *c); c->tool = -1; }

char *tools_summary(const Tools *T, const ToolCall *c, int max_len) {
    Sb b = {0};
    sb_str(&b, c->tool >= 0 ? T->t[c->tool].name : "?");
    sb_chr(&b, '(');
    cJSON *a = c->args ? cJSON_Parse(c->args) : NULL;
    int first = 1;
    for (const cJSON *x = a ? a->child : NULL; x; x = x->next) {
        if (!first) sb_str(&b, ", ");
        first = 0;
        sb_str(&b, x->string); sb_chr(&b, '=');
        char *v = cJSON_PrintUnformatted(x);
        sb_str(&b, v); free(v);
    }
    cJSON_Delete(a);
    sb_chr(&b, ')');
    if (max_len > 8 && b.n > (size_t)max_len) {
        size_t k = (size_t)max_len - 4;
        while (k > 0 && ((unsigned char)b.s[k] >> 6) == 2) k--;
        b.n = k; b.s[k] = 0; sb_str(&b, " ...");
    }
    return sb_take(&b);
}

/* ------------------------------------------------------------------ running a call */
static char *mcp_result_text(const cJSON *r, int *failed) {
    Sb b = {0};
    if (cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(r, "isError"))) { *failed = 1; sb_str(&b, "Error: "); }
    const cJSON *content = cJSON_GetObjectItemCaseSensitive(r, "content");
    int parts = 0;
    for (const cJSON *x = cJSON_IsArray(content) ? content->child : NULL; x; x = x->next) {
        const cJSON *ty = cJSON_GetObjectItemCaseSensitive(x, "type");
        const char *t = cJSON_IsString(ty) ? ty->valuestring : "";
        if (parts++) sb_chr(&b, '\n');
        if (!strcmp(t, "text")) {
            const cJSON *tx = cJSON_GetObjectItemCaseSensitive(x, "text");
            if (cJSON_IsString(tx)) sb_str(&b, tx->valuestring);
        } else if (!strcmp(t, "resource")) {
            const cJSON *res = cJSON_GetObjectItemCaseSensitive(x, "resource");
            const cJSON *tx = cJSON_GetObjectItemCaseSensitive(res, "text"), *uri = cJSON_GetObjectItemCaseSensitive(res, "uri");
            if (cJSON_IsString(tx)) sb_str(&b, tx->valuestring);
            else sb_fmt(&b, "[a file: %s]", cJSON_IsString(uri) ? uri->valuestring : "?");
        } else if (!strcmp(t, "resource_link")) {
            const cJSON *uri = cJSON_GetObjectItemCaseSensitive(x, "uri");
            sb_fmt(&b, "[link: %s]", cJSON_IsString(uri) ? uri->valuestring : "?");
        } else sb_fmt(&b, "[%s content left out]", t[0] ? t : "unknown");
    }
    if (!parts) {   /* nothing in "content": show the structured answer, if any */
        const cJSON *sc = cJSON_GetObjectItemCaseSensitive(r, "structuredContent");
        if (sc) { char *j = cJSON_PrintUnformatted(sc); sb_str(&b, j); free(j); }
    }
    return sb_take(&b);
}

/* Fills the parameters into a command argument: "{name}" alone becomes the value (or is left
   out when the parameter was not given); inside other text it is replaced by the value. */
static char *fill(const char *tmpl, const cJSON *args, int *skip) {
    *skip = 0;
    Sb b = {0};
    if (tmpl[0] == '{') {
        const char *e = strchr(tmpl, '}');
        if (e && !e[1]) {
            char nm[200]; snprintf(nm, sizeof nm, "%.*s", (int)(e - tmpl - 1), tmpl + 1);
            const cJSON *v = cJSON_GetObjectItemCaseSensitive(args, nm);
            if (!v && nm[0]) { *skip = 1; return NULL; }
        }
    }
    for (const char *p = tmpl; *p;) {
        if (*p == '{') {
            const char *e = strchr(p, '}');
            if (e) {
                char nm[200]; snprintf(nm, sizeof nm, "%.*s", (int)(e - p - 1), p + 1);
                const cJSON *v = cJSON_GetObjectItemCaseSensitive(args, nm);
                if (v) {
                    if (cJSON_IsString(v)) sb_str(&b, v->valuestring);
                    else { char *j = cJSON_PrintUnformatted(v); sb_str(&b, j); free(j); }
                    p = e + 1; continue;
                }
            }
        }
        sb_chr(&b, *p++);
    }
    return sb_take(&b);
}

static char *run_command(Tools *T, const Command *C, const cJSON *args, int *failed) {
    int n = 0;
    while (C->argv[n]) n++;
    char **argv = (char **)calloc((size_t)n + 1, sizeof(char *));
    int k = 0;
    argv[k++] = xstrdup(C->argv[0]);
    for (int i = 1; i < n; i++) { int skip; char *a = fill(C->argv[i], args, &skip); if (!skip) argv[k++] = a; }
    char err[512];
    Proc *p = proc_start((const char *const *)argv, NULL, C->cwd, 1, NULL, 0, err, sizeof err);
    free_list(argv);
    if (!p) { *failed = 1; Sb b = {0}; sb_fmt(&b, "Error: %s", err); return sb_take(&b); }
    if (C->stdin_t) { int skip; char *in = fill(C->stdin_t, args, &skip); if (in) proc_write(p, in, strlen(in)); free(in); }
    proc_close_input(p);
    Sb out = {0};
    size_t limit = T->result_max > 0 ? (size_t)T->result_max * 4 + 4096 : (size_t)64 << 20;
    double t0 = now_sec();
    const char *why = NULL;
    char buf[65536];
    for (;;) {
        int left = T->timeout_ms - (int)((now_sec() - t0) * 1000);
        if (left <= 0) { why = "took too long and was stopped"; break; }
        if (ctrlc_pressed()) { why = "was stopped by the user"; break; }
        int got = proc_read(p, buf, sizeof buf, left < 100 ? left : 100);
        if (got < 0) break;
        sb_put(&out, buf, (size_t)got);
        if (out.n > limit) { why = NULL; break; }
    }
    int code = 0;
    if (why || !proc_wait(p, 2000, &code)) { proc_kill(p); proc_wait(p, 2000, &code); }
    proc_free(p);
    char *s = sb_take(&out);
    utf8_clean(s, strlen(s));
    Sb b = {0};
    sb_str(&b, s); free(s);
    if (why) { *failed = 1; sb_fmt(&b, "\n[the program %s]", why); }
    else if (code) { *failed = 1; sb_fmt(&b, "\n[exit code %d]", code); }
    return sb_take(&b);
}

char *tools_run(Tools *T, const ToolCall *c, int *failed) {
    *failed = 0;
    char *res;
    if (c->tool < 0 || c->error) { *failed = 1; res = xstrdup(c->error ? c->error : "Error: no such tool."); }
    else {
        const Tool *t = &T->t[c->tool];
        cJSON *args = cJSON_Parse(c->args ? c->args : "{}");
        if (t->command >= 0) res = run_command(T, &T->c[t->command], args, failed);
        else {
            Server *s = &T->s[t->server];
            char err[512] = "";
            int code = 0;
            if (!s->p && server_start(T, s, err, sizeof err)) {   /* stopped earlier: start it again */
                server_stop(s);
                *failed = 1;
                Sb b = {0}; sb_fmt(&b, "Error: the tool server could not be started: %s", err); res = sb_take(&b);
            } else {
                cJSON *pa = cJSON_CreateObject();
                cJSON_AddStringToObject(pa, "name", t->remote);
                cJSON_AddItemToObject(pa, "arguments", cJSON_Duplicate(args, 1));
                cJSON *r = rpc(T, s, "tools/call", pa, T->timeout_ms, &code, err, sizeof err);
                if (r) { res = mcp_result_text(r, failed); cJSON_Delete(r); }
                else { *failed = 1; Sb b = {0}; sb_fmt(&b, "Error: %s", err); res = sb_take(&b); }
            }
        }
        cJSON_Delete(args);
    }
    utf8_clean(res, strlen(res));
    char *tr = trim_dup(res);   /* the chat template trims every message */
    free(res);
    return cap_text(tr, T->result_max);
}
