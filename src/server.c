/* Local HTTP server for vkllm (--serve): OpenAI /v1/chat/completions, Anthropic /v1/messages and JEV /v1/decide over plain sockets.
   Winsock2 on Windows, POSIX sockets elsewhere, no libraries; strict C11 (the feature-test macro below is what gives -std=c11 the
   socket declarations). Connections are served by worker threads with a serialized engine lock
   (see "concurrency" below): requests queue on the model, while everything else stays responsive. */
#if defined(_WIN32)
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0601
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  ifdef _MSC_VER
#    pragma comment(lib, "ws2_32.lib")
#  endif
typedef SOCKET sock_t;
#  define SOCK_BAD INVALID_SOCKET
#  define sock_close closesocket
#else
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  include <sys/types.h>
#  include <sys/select.h>
#  include <sys/socket.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <errno.h>
#  include <signal.h>
#  include <unistd.h>
#  include <pthread.h>   /* worker threads and the serialized engine lock */
typedef int sock_t;
#  define SOCK_BAD (-1)
#  define sock_close close
#endif
#include "server.h"
#include "platform.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#define MAX_HEADER (64 * 1024)
#define MAX_BODY ((size_t)128 << 20)

/* ------------------------------------------------------------------ small helpers */
typedef struct { char *s; size_t n, cap; } Buf;
static void buf_add(Buf *b, const char *s, size_t n) {
    if (n > ((size_t)1 << 40)) return;
    if (b->n + n + 1 > b->cap) {
        size_t c = (b->n + n + 1) * 2 + 256;
        char *p = (char *)realloc(b->s, c);
        if (!p) { fputs("error: out of memory\n", stderr); exit(1); }
        b->s = p; b->cap = c;
    }
    memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static void buf_str(Buf *b, const char *s) { buf_add(b, s, strlen(s)); }

/* ------------------------------------------------------------------ concurrency
   One thread per connection does the socket I/O, parsing and streaming (conn_run, below the
   request handlers); the shared engine (one model, one conversation state at a time) is
   serialized by this lock, so a long stream does not block /health, /v1/models or queued
   requests' parsing, and clients' disconnects (alive()) abort generation promptly. */
#if defined(_WIN32)
static CRITICAL_SECTION g_eng;
static void eng_lock_init(void) { InitializeCriticalSection(&g_eng); }
static void eng_lock(void) { EnterCriticalSection(&g_eng); }
static void eng_unlock(void) { LeaveCriticalSection(&g_eng); }
#else
static pthread_mutex_t g_eng = PTHREAD_MUTEX_INITIALIZER;
static void eng_lock_init(void) {}
static void eng_lock(void) { pthread_mutex_lock(&g_eng); }
static void eng_unlock(void) { pthread_mutex_unlock(&g_eng); }
#endif
static char *dup_n(const char *s, size_t n) { char *d = (char *)malloc(n + 1); memcpy(d, s, n); d[n] = 0; return d; }
static int ci_eq(const char *a, const char *b) {   /* case-insensitive equality (no strcasecmp in strict C11) */
    for (; *a && *b; a++, b++) if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    return *a == *b;
}
static int ci_prefix(const char *a, const char *pre) {
    for (; *pre; a++, pre++) if (tolower((unsigned char)*a) != tolower((unsigned char)*pre)) return 0;
    return 1;
}
static const char *jstr(const cJSON *o, const char *k) {
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, k);
    return cJSON_IsString(v) ? v->valuestring : NULL;
}
static double jnum(const cJSON *o, const char *k, double def) {
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, k);
    return cJSON_IsNumber(v) ? v->valuedouble : def;
}

/* ------------------------------------------------------------------ sockets */
static int send_all(sock_t s, const char *p, size_t n) {
    while (n) {
        int k = (int)send(s, p, n > (1u << 20) ? (int)(1u << 20) : (int)n, MSG_NOSIGNAL);
        if (k <= 0) return -1;
        p += k; n -= (size_t)k;
    }
    return 0;
}
static int wait_readable(sock_t s, double seconds) {
    fd_set fds; FD_ZERO(&fds); FD_SET(s, &fds);
    struct timeval tv; tv.tv_sec = (long)seconds; tv.tv_usec = (long)((seconds - (long)seconds) * 1e6);
    return select((int)s + 1, &fds, NULL, NULL, &tv);
}

/* ------------------------------------------------------------------ HTTP requests */
typedef struct {
    char method[16], path[256], auth[300], xkey[300];
    char *body; size_t blen;
} Req;

/* 0 ok, else the HTTP status to answer with (0 < 0: drop the connection) */
static int read_request(sock_t s, Req *r) {
    memset(r, 0, sizeof *r);
    Buf in = {0};
    char tmp[8192]; size_t hend = 0;
    for (;;) {
        if (wait_readable(s, 15.0) <= 0) { free(in.s); return -1; }
        int k = (int)recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) { free(in.s); return -1; }
        buf_add(&in, tmp, (size_t)k);
        char *e = strstr(in.s, "\r\n\r\n");
        if (e) { hend = (size_t)(e - in.s) + 4; break; }
        if (in.n > MAX_HEADER) { free(in.s); return 431; }
    }
    char *line = in.s, *eol = strstr(line, "\r\n");
    *eol = 0;
    char proto[32] = "";
    if (sscanf(line, "%15s %255s %31s", r->method, r->path, proto) < 2) { free(in.s); return 400; }
    char *q = strchr(r->path, '?'); if (q) *q = 0;
    size_t clen = 0; int chunked = 0, expect = 0;
    for (char *h = eol + 2; h < in.s + hend - 2;) {
        char *e = strstr(h, "\r\n"); if (!e) break;
        *e = 0;
        char *colon = strchr(h, ':');
        if (colon) {
            *colon = 0; char *v = colon + 1; while (*v == ' ' || *v == '\t') v++;
            if (ci_eq(h, "content-length")) clen = (size_t)strtoull(v, NULL, 10);
            else if (ci_eq(h, "transfer-encoding") && ci_prefix(v, "chunked")) chunked = 1;
            else if (ci_eq(h, "expect") && ci_prefix(v, "100")) expect = 1;
            else if (ci_eq(h, "authorization")) snprintf(r->auth, sizeof r->auth, "%s", v);
            else if (ci_eq(h, "x-api-key")) snprintf(r->xkey, sizeof r->xkey, "%s", v);
        }
        h = e + 2;
    }
    if (clen > MAX_BODY) { free(in.s); return 413; }
    if (expect) { const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n"; send_all(s, c100, strlen(c100)); }
    Buf body = {0};
    buf_add(&body, in.s + hend, in.n > hend ? in.n - hend : 0);
    if (!chunked) {
        while (body.n < clen) {
            if (wait_readable(s, 60.0) <= 0) { free(in.s); free(body.s); return -1; }
            int k = (int)recv(s, tmp, sizeof tmp, 0);
            if (k <= 0) { free(in.s); free(body.s); return -1; }
            buf_add(&body, tmp, (size_t)k);
        }
        if (body.n > clen) { body.n = clen; body.s[clen] = 0; }
    } else {   /* chunked request body: <hex size>\r\n<data>\r\n ... 0\r\n\r\n */
        Buf out = {0}; size_t pos = 0; int done = 0;
        while (!done) {
            char *nl = NULL;
            while (!(nl = body.s ? strstr(body.s + pos, "\r\n") : NULL)) {
                if (wait_readable(s, 60.0) <= 0) { free(in.s); free(body.s); free(out.s); return -1; }
                int k = (int)recv(s, tmp, sizeof tmp, 0);
                if (k <= 0) { free(in.s); free(body.s); free(out.s); return -1; }
                buf_add(&body, tmp, (size_t)k);
                if (body.n > MAX_BODY) { free(in.s); free(body.s); free(out.s); return 413; }
            }
            size_t sz = (size_t)strtoull(body.s + pos, NULL, 16);
            size_t dstart = (size_t)(nl - body.s) + 2;
            if (!sz) { done = 1; break; }
            while (body.n < dstart + sz + 2) {
                if (wait_readable(s, 60.0) <= 0) { free(in.s); free(body.s); free(out.s); return -1; }
                int k = (int)recv(s, tmp, sizeof tmp, 0);
                if (k <= 0) { free(in.s); free(body.s); free(out.s); return -1; }
                buf_add(&body, tmp, (size_t)k);
            }
            buf_add(&out, body.s + dstart, sz);
            pos = dstart + sz + 2;
        }
        free(body.s); body = out;
    }
    r->body = body.s ? body.s : dup_n("", 0); r->blen = body.n;
    free(in.s);
    return 0;
}

/* ------------------------------------------------------------------ responses */
static const char *status_text(int c) {
    switch (c) {
    case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized";
    case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large"; case 500: return "Internal Server Error"; default: return "Error";
    }
}
#define CORS "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
static int respond(sock_t s, int status, const char *ctype, const char *body, size_t n) {
    char h[512];
    int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n" CORS "Connection: close\r\n\r\n", status, status_text(status), ctype, n);
    Buf all = {0};   /* one send: two small ones would wait for each other (Nagle + delayed ACK: ~200 ms) */
    buf_add(&all, h, (size_t)k); buf_add(&all, body, n);
    int rc = send_all(s, all.s, all.n);
    free(all.s);
    return rc;
}
static int respond_json(sock_t s, int status, cJSON *j) {
    char *p = cJSON_PrintUnformatted(j);
    int rc = p ? respond(s, status, "application/json", p, strlen(p)) : -1;
    free(p); cJSON_Delete(j);
    return rc;
}
static void respond_error(sock_t s, int status, int anthropic, const char *msg) {
    cJSON *j = cJSON_CreateObject(), *e = cJSON_CreateObject();
    if (anthropic) {
        cJSON_AddStringToObject(j, "type", "error");
        cJSON_AddStringToObject(e, "type", status == 401 ? "authentication_error" : status >= 500 ? "api_error" : status == 404 ? "not_found_error" : "invalid_request_error");
        cJSON_AddStringToObject(e, "message", msg);
        cJSON_AddItemToObject(j, "error", e);
    } else {
        cJSON_AddStringToObject(e, "message", msg);
        cJSON_AddStringToObject(e, "type", status >= 500 ? "server_error" : "invalid_request_error");
        cJSON_AddNullToObject(e, "code");
        cJSON_AddItemToObject(j, "error", e);
    }
    respond_json(s, status, j);
}

/* ------------------------------------------------------------------ request bodies -> ChatRequest */
/* text of a "content" field: a string, or an array of {"type": "text", "text"} parts; -1 if it has something else (pictures) */
static int content_text(const cJSON *c, Buf *out) {
    if (cJSON_IsString(c)) { buf_str(out, c->valuestring); return 0; }
    if (cJSON_IsArray(c)) {
        for (const cJSON *p = c->child; p; p = p->next) {
            const char *t = jstr(p, "type");
            if (cJSON_IsString(p)) { buf_str(out, p->valuestring); continue; }
            if (t && (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text"))) { const char *x = jstr(p, "text"); if (x) buf_str(out, x); }
            else if (t && (!strcmp(t, "image_url") || !strcmp(t, "image") || !strcmp(t, "input_image"))) return -1;
        }
    }
    return 0;
}
static void add_msg(ChatRequest *rq, const char *role, const char *content, cJSON *calls, const char *call_id) {
    cJSON *m = cJSON_CreateObject();
    cJSON_AddStringToObject(m, "role", role);
    cJSON_AddStringToObject(m, "content", content ? content : "");
    if (calls && cJSON_GetArraySize(calls)) cJSON_AddItemToObject(m, "tool_calls", calls); else cJSON_Delete(calls);
    if (call_id) cJSON_AddStringToObject(m, "tool_call_id", call_id);
    cJSON_AddItemToArray(rq->messages, m);
}
static void init_rq(ChatRequest *rq) {
    memset(rq, 0, sizeof *rq);
    rq->messages = cJSON_CreateArray();
    rq->temperature = -1; rq->top_p = -1; rq->top_k = -1; rq->seed = -1;
}
static void free_rq(ChatRequest *rq) { cJSON_Delete(rq->messages); cJSON_Delete(rq->tools); }
static void add_stop(ChatRequest *rq, const cJSON *v) {
    if (cJSON_IsString(v)) { if (v->valuestring[0] && rq->nstop < 8) snprintf(rq->stop[rq->nstop++], sizeof rq->stop[0], "%s", v->valuestring); }
    else if (cJSON_IsArray(v)) for (const cJSON *s = v->child; s; s = s->next) add_stop(rq, s);
}
static void set_effort(ChatRequest *rq, const char *e) {
    if (!e) return;
    snprintf(rq->effort, sizeof rq->effort, "%s", e);
}
static void finish_effort(ChatRequest *rq) {
    rq->want_reasoning = strcmp(rq->effort, "off") && strcmp(rq->effort, "none") && strcmp(rq->effort, "minimal");
}

static int parse_openai(const cJSON *j, ChatRequest *rq, char *err, size_t en) {
    init_rq(rq);
    const char *rf = jstr(cJSON_GetObjectItemCaseSensitive(j, "response_format"), "type");
    rq->observe_json = rf && (!strcmp(rf, "json_object") || !strcmp(rf, "json_schema"));
    const cJSON *ms = cJSON_GetObjectItemCaseSensitive(j, "messages");
    if (!cJSON_IsArray(ms) || !cJSON_GetArraySize(ms)) { snprintf(err, en, "'messages' must be a non-empty array"); return -1; }
    for (const cJSON *m = ms->child; m; m = m->next) {
        const char *role = jstr(m, "role");
        if (!role) { snprintf(err, en, "a message has no 'role'"); return -1; }
        Buf t = {0};
        if (content_text(cJSON_GetObjectItemCaseSensitive(m, "content"), &t)) { free(t.s); snprintf(err, en, "pictures in messages are not supported by this server"); return -1; }
        cJSON *calls = NULL;
        const cJSON *tc = cJSON_GetObjectItemCaseSensitive(m, "tool_calls");
        if (cJSON_IsArray(tc)) {
            calls = cJSON_CreateArray();
            for (const cJSON *c = tc->child; c; c = c->next) {
                const cJSON *f = cJSON_GetObjectItemCaseSensitive(c, "function");
                if (!f) f = c;
                cJSON *o = cJSON_CreateObject();
                const char *id = jstr(c, "id"), *nm = jstr(f, "name");
                cJSON_AddStringToObject(o, "id", id ? id : ""); cJSON_AddStringToObject(o, "name", nm ? nm : "");
                const cJSON *a = cJSON_GetObjectItemCaseSensitive(f, "arguments");
                if (cJSON_IsString(a)) cJSON_AddStringToObject(o, "arguments", a->valuestring);
                else if (a) { char *p = cJSON_PrintUnformatted(a); cJSON_AddStringToObject(o, "arguments", p); free(p); }
                else cJSON_AddStringToObject(o, "arguments", "{}");
                cJSON_AddItemToArray(calls, o);
            }
        }
        if (!strcmp(role, "developer")) role = "system";
        if (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "tool") && strcmp(role, "function")) {
            free(t.s); cJSON_Delete(calls); snprintf(err, en, "unknown message role '%s'", role); return -1;
        }
        add_msg(rq, !strcmp(role, "function") ? "tool" : role, t.s, calls, jstr(m, "tool_call_id"));
        free(t.s);
    }
    const cJSON *ts = cJSON_GetObjectItemCaseSensitive(j, "tools"), *tcho = cJSON_GetObjectItemCaseSensitive(j, "tool_choice");
    int none = cJSON_IsString(tcho) && !strcmp(tcho->valuestring, "none");
    if (cJSON_IsArray(ts) && cJSON_GetArraySize(ts) && !none) {
        rq->tools = cJSON_CreateArray();
        for (const cJSON *t = ts->child; t; t = t->next) {
            const cJSON *f = cJSON_GetObjectItemCaseSensitive(t, "function");
            if (!f) f = t;
            const char *nm = jstr(f, "name");
            if (!nm) continue;
            cJSON *o = cJSON_CreateObject();
            cJSON_AddStringToObject(o, "name", nm); cJSON_AddStringToObject(o, "description", jstr(f, "description") ? jstr(f, "description") : "");
            const cJSON *p = cJSON_GetObjectItemCaseSensitive(f, "parameters");
            cJSON_AddItemToObject(o, "parameters", p ? cJSON_Duplicate(p, 1) : cJSON_CreateObject());
            cJSON_AddItemToArray(rq->tools, o);
        }
    }
    rq->temperature = jnum(j, "temperature", -1); rq->top_p = jnum(j, "top_p", -1); rq->top_k = (int)jnum(j, "top_k", -1);
    const cJSON *pp = cJSON_GetObjectItemCaseSensitive(j, "presence_penalty");
    if (cJSON_IsNumber(pp)) { rq->presence_penalty = pp->valuedouble; rq->has_presence = 1; }
    rq->max_tokens = (int)jnum(j, "max_completion_tokens", jnum(j, "max_tokens", 0));
    rq->seed = (long long)jnum(j, "seed", -1);
    add_stop(rq, cJSON_GetObjectItemCaseSensitive(j, "stop"));
    const cJSON *st = cJSON_GetObjectItemCaseSensitive(j, "stream");
    rq->stream = cJSON_IsTrue(st);
    set_effort(rq, jstr(j, "reasoning_effort"));
    const cJSON *rs = cJSON_GetObjectItemCaseSensitive(j, "reasoning");
    if (!rq->effort[0] && rs) set_effort(rq, jstr(rs, "effort"));
    const cJSON *kw = cJSON_GetObjectItemCaseSensitive(j, "chat_template_kwargs"), *th = cJSON_GetObjectItemCaseSensitive(j, "thinking");
    if (!rq->effort[0] && cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(kw, "enable_thinking"))) set_effort(rq, "off");
    if (!rq->effort[0] && th && jstr(th, "type") && !strcmp(jstr(th, "type"), "disabled")) set_effort(rq, "off");
    finish_effort(rq);
    return 0;
}

static int parse_anthropic(const cJSON *j, ChatRequest *rq, char *err, size_t en) {
    init_rq(rq);
    const cJSON *fmt = cJSON_GetObjectItemCaseSensitive(
        cJSON_GetObjectItemCaseSensitive(j, "output_config"), "format");
    if (!fmt) fmt = cJSON_GetObjectItemCaseSensitive(j, "output_format");
    const char *rf = jstr(fmt, "type");
    rq->observe_json = rf && !strcmp(rf, "json_schema");
    const cJSON *ms = cJSON_GetObjectItemCaseSensitive(j, "messages"), *sys = cJSON_GetObjectItemCaseSensitive(j, "system");
    if (!cJSON_IsArray(ms) || !cJSON_GetArraySize(ms)) { snprintf(err, en, "'messages' must be a non-empty array"); return -1; }
    if (sys) {
        Buf t = {0};
        if (cJSON_IsArray(sys)) { for (const cJSON *b = sys->child; b; b = b->next) { const char *x = jstr(b, "text"); if (x) { if (t.n) buf_str(&t, "\n\n"); buf_str(&t, x); } } }
        else content_text(sys, &t);
        if (t.n) add_msg(rq, "system", t.s, NULL, NULL);
        free(t.s);
    }
    for (const cJSON *m = ms->child; m; m = m->next) {
        const char *role = jstr(m, "role");
        const cJSON *c = cJSON_GetObjectItemCaseSensitive(m, "content");
        if (!role || (strcmp(role, "user") && strcmp(role, "assistant"))) { snprintf(err, en, "message roles must be 'user' or 'assistant'"); return -1; }
        if (cJSON_IsString(c)) { add_msg(rq, role, c->valuestring, NULL, NULL); continue; }
        if (!cJSON_IsArray(c)) { snprintf(err, en, "a message has no content"); return -1; }
        Buf t = {0}; cJSON *calls = cJSON_CreateArray();
        cJSON *results = cJSON_CreateArray();
        for (const cJSON *b = c->child; b; b = b->next) {
            const char *ty = jstr(b, "type");
            if (!ty) continue;
            if (!strcmp(ty, "text")) { const char *x = jstr(b, "text"); if (x) buf_str(&t, x); }
            else if (!strcmp(ty, "tool_use")) {
                cJSON *o = cJSON_CreateObject();
                cJSON_AddStringToObject(o, "id", jstr(b, "id") ? jstr(b, "id") : ""); cJSON_AddStringToObject(o, "name", jstr(b, "name") ? jstr(b, "name") : "");
                const cJSON *in = cJSON_GetObjectItemCaseSensitive(b, "input");
                char *p = in ? cJSON_PrintUnformatted(in) : NULL;
                cJSON_AddStringToObject(o, "arguments", p ? p : "{}"); free(p);
                cJSON_AddItemToArray(calls, o);
            } else if (!strcmp(ty, "tool_result")) {
                Buf r = {0};
                if (content_text(cJSON_GetObjectItemCaseSensitive(b, "content"), &r)) { free(r.s); free(t.s); cJSON_Delete(calls); cJSON_Delete(results); snprintf(err, en, "pictures in tool results are not supported by this server"); return -1; }
                cJSON *o = cJSON_CreateObject();
                cJSON_AddStringToObject(o, "id", jstr(b, "tool_use_id") ? jstr(b, "tool_use_id") : "");
                cJSON_AddStringToObject(o, "content", r.s ? r.s : "");
                cJSON_AddItemToArray(results, o); free(r.s);
            } else if (!strcmp(ty, "image")) { free(t.s); cJSON_Delete(calls); cJSON_Delete(results); snprintf(err, en, "pictures in messages are not supported by this server"); return -1; }
        }
        for (const cJSON *r = results->child; r; r = r->next) add_msg(rq, "tool", jstr(r, "content"), NULL, jstr(r, "id"));
        if (t.n || !cJSON_GetArraySize(results) || cJSON_GetArraySize(calls)) add_msg(rq, role, t.s, calls, NULL); else cJSON_Delete(calls);
        cJSON_Delete(results); free(t.s);
    }
    const cJSON *ts = cJSON_GetObjectItemCaseSensitive(j, "tools"), *tcho = cJSON_GetObjectItemCaseSensitive(j, "tool_choice");
    int none = tcho && jstr(tcho, "type") && !strcmp(jstr(tcho, "type"), "none");
    if (cJSON_IsArray(ts) && cJSON_GetArraySize(ts) && !none) {
        rq->tools = cJSON_CreateArray();
        for (const cJSON *t = ts->child; t; t = t->next) {
            const char *nm = jstr(t, "name");
            if (!nm) continue;
            cJSON *o = cJSON_CreateObject();
            cJSON_AddStringToObject(o, "name", nm); cJSON_AddStringToObject(o, "description", jstr(t, "description") ? jstr(t, "description") : "");
            const cJSON *p = cJSON_GetObjectItemCaseSensitive(t, "input_schema");
            cJSON_AddItemToObject(o, "parameters", p ? cJSON_Duplicate(p, 1) : cJSON_CreateObject());
            cJSON_AddItemToArray(rq->tools, o);
        }
    }
    rq->temperature = jnum(j, "temperature", -1); rq->top_p = jnum(j, "top_p", -1); rq->top_k = (int)jnum(j, "top_k", -1);
    rq->max_tokens = (int)jnum(j, "max_tokens", 0);
    add_stop(rq, cJSON_GetObjectItemCaseSensitive(j, "stop_sequences"));
    rq->stream = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(j, "stream"));
    const cJSON *th = cJSON_GetObjectItemCaseSensitive(j, "thinking");
    const char *tt = th ? jstr(th, "type") : NULL;
    if (tt && !strcmp(tt, "disabled")) set_effort(rq, "off");
    else if (tt && (!strcmp(tt, "enabled") || !strcmp(tt, "adaptive"))) set_effort(rq, "high");
    finish_effort(rq);
    if (!tt) rq->want_reasoning = 0;   /* thinking blocks only when the client asked for them */
    return 0;
}

/* ------------------------------------------------------------------ writing an answer */
typedef struct {
    sock_t s; int anthropic, stream, headers, dead, include_usage, want_reasoning;
    double last_check;
    /* do_chat entry to first callback, including the lock wait once; negative means not seen. */
    double request_start, first_answer_s, first_tool_s;
    const char *model; char id[48]; long created;
    Buf text, reasoning; cJSON *calls;
    int role_sent, blocks, cur;   /* Anthropic block index counter; cur: 0 none, 1 thinking, 2 text, 3 tool_use */
    int started;
} Out;

static void write_raw(Out *o, const char *p, size_t n) { if (!o->dead && send_all(o->s, p, n)) o->dead = 1; }
static void stream_headers(Out *o) {
    if (o->headers) return;
    o->headers = 1;
    const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" CORS "Connection: close\r\n\r\n";
    write_raw(o, h, strlen(h));
}
static void sse(Out *o, const char *event, cJSON *j) {
    stream_headers(o);
    char *p = cJSON_PrintUnformatted(j);
    if (!p) { o->dead = 1; cJSON_Delete(j); return; }
    Buf b = {0};
    if (event) { buf_str(&b, "event: "); buf_str(&b, event); buf_str(&b, "\n"); }
    buf_str(&b, "data: "); buf_str(&b, p); buf_str(&b, "\n\n");
    write_raw(o, b.s, b.n);
    free(b.s); free(p); cJSON_Delete(j);
}
static void oa_chunk(Out *o, cJSON *delta, const char *finish, cJSON *timings) {
    cJSON *j = cJSON_CreateObject(), *ch = cJSON_CreateArray(), *c0 = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "id", o->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk");
    cJSON_AddNumberToObject(j, "created", (double)o->created); cJSON_AddStringToObject(j, "model", o->model);
    cJSON_AddNumberToObject(c0, "index", 0); cJSON_AddItemToObject(c0, "delta", delta);
    if (finish) cJSON_AddStringToObject(c0, "finish_reason", finish); else cJSON_AddNullToObject(c0, "finish_reason");
    cJSON_AddItemToArray(ch, c0); cJSON_AddItemToObject(j, "choices", ch);
    if (timings) cJSON_AddItemToObject(j, "timings", timings);
    sse(o, NULL, j);
}
/* the per-request timings sent with the answer (extra keys: clients that do not know them ignore them) */
const char *chat_end_name(ChatEnd x) {
    switch (x) {
    case CHAT_END_EOS: return "eos";
    case CHAT_END_STOP_SEQUENCE: return "stop_sequence";
    case CHAT_END_BUDGET: return "token_budget";
    case CHAT_END_CONTEXT: return "context_limit";
    case CHAT_END_CANCELLED: return "cancelled";
    case CHAT_END_ERROR: return "error";
    default: return "not_started";
    }
}
const char *chat_output_name(ChatOutput x) {
    switch (x) {
    case CHAT_OUTPUT_ANSWER: return "answer";
    case CHAT_OUTPUT_TOOL_ONLY: return "tool_only";
    case CHAT_OUTPUT_REASONING_ONLY: return "reasoning_only";
    case CHAT_OUTPUT_REASONING_EXHAUSTED: return "reasoning_exhausted";
    case CHAT_OUTPUT_PARTIAL_STRUCTURED: return "partial_structured";
    case CHAT_OUTPUT_STRUCTURED_UNKNOWN: return "structured_unknown";
    case CHAT_OUTPUT_INTERRUPTED_UTF8: return "interrupted_utf8";
    case CHAT_OUTPUT_INCOMPLETE_TOOL: return "incomplete_tool";
    case CHAT_OUTPUT_CANCELLED: return "cancelled";
    case CHAT_OUTPUT_ERROR: return "error";
    default: return "no_output";
    }
}
const char *chat_json_name(ChatJson x) {
    switch (x) {
    case CHAT_JSON_MISSING: return "missing";
    case CHAT_JSON_VALID: return "valid";
    case CHAT_JSON_INCOMPLETE_OR_INVALID: return "incomplete_or_invalid";
    case CHAT_JSON_UNKNOWN: return "unknown";
    default: return "not_requested";
    }
}
void chat_latency_finish(AutoLatencyTurn *t, const ChatDelivery *d, int failed,
                         double prefill, double restore, double decode, double answer, double tool) {
    if (!t->lookup) return;
    if (t->lookup == OBS_UNKNOWN_SCOPE || t->power != history_power()) {
        t->lookup = OBS_UNKNOWN_SCOPE;
        memset(t->stage, 0, sizeof t->stage);
    }
    if (d->end == CHAT_END_CANCELLED) t->outcome = OBS_CANCELLED;
    else if (failed || d->end == CHAT_END_ERROR) t->outcome = OBS_FAILED;
    else if (d->end == CHAT_END_UNSET || d->end == CHAT_END_CONTEXT || d->incomplete_tool ||
             d->interrupted_utf8 || d->json == CHAT_JSON_INCOMPLETE_OR_INVALID ||
             d->json == CHAT_JSON_MISSING || d->json == CHAT_JSON_UNKNOWN) t->outcome = OBS_PARTIAL;
    else if (!d->useful || t->committed <= 0) t->outcome = OBS_NOT_USEFUL;
    else if (t->lookup == OBS_UNKNOWN_SCOPE) t->outcome = OBS_UNKNOWN_SCOPE;
    else if (!isfinite(decode) || decode <= 0 || decode > 3600) t->outcome = OBS_BAD_SAMPLE;
    else {
        const AutoLatencyMetric dec = t->committed < 32 ? OBS_SHORT_DECODE : OBS_SUSTAINED_DECODE;
        int ok = auto_latency_sample(t, dec, decode / t->committed, t->committed) > 0;
        if (t->stage[OBS_FRESH].key)
            ok &= auto_latency_sample(t, OBS_FRESH, prefill, t->processed) > 0;
        if (t->stage[OBS_RESTORE].key)
            ok &= auto_latency_sample(t, OBS_RESTORE, restore, t->restored) > 0;
        if (d->visible && answer >= 0)
            ok &= auto_latency_sample(t, OBS_ANSWER, answer, 0) >= 0;
        if (d->tools && tool >= 0)
            ok &= auto_latency_sample(t, OBS_TOOL, tool, 0) >= 0;
        t->outcome = ok ? OBS_ELIGIBLE : OBS_BAD_SAMPLE;
    }
}
static void latency_number(cJSON *o, const char *key, double value, int known) {
    if (known) cJSON_AddNumberToObject(o, key, value);
    else cJSON_AddNullToObject(o, key);
}
static void latency_json(cJSON *timings, const AutoLatencyTurn *lat) {
    if (!lat->lookup) return;
    cJSON *h = cJSON_AddObjectToObject(timings, "latency_history");
    if (!h) return;
    cJSON_AddStringToObject(h, "schema", "vkllm.latency/v1");
    cJSON_AddStringToObject(h, "lookup", auto_latency_status_name(lat->lookup));
    cJSON_AddStringToObject(h, "observation", auto_latency_status_name(lat->outcome));
    cJSON_AddNumberToObject(h, "fresh_tokens", lat->processed);
    cJSON_AddNumberToObject(h, "cached_tokens", lat->cached);
    cJSON_AddNumberToObject(h, "restored_rows", lat->restored);
    cJSON_AddNumberToObject(h, "committed_tokens", lat->committed);
    cJSON_AddStringToObject(h, "readiness_origin", "engine_entry_excluding_history_overhead_and_queue");
    cJSON *items = cJSON_AddObjectToObject(h, "stages");
    if (!items) return;
    for (int i = OBS_FRESH; i < OBS_METRICS; ++i) {
        const AutoLatencyStage *a = &lat->stage[i];
        cJSON *j = cJSON_AddObjectToObject(items, auto_latency_metric_name((AutoLatencyMetric)i));
        if (!j) continue;
        cJSON_AddStringToObject(j, "unit", i == OBS_SHORT_DECODE || i == OBS_SUSTAINED_DECODE ?
                                              "seconds_per_committed_token" : "seconds");
        cJSON_AddNumberToObject(j, "prior_samples", (double)a->n);
        cJSON_AddNumberToObject(j, "bias_samples", (double)a->compared);
        if (i == OBS_FRESH || i == OBS_RESTORE || i == OBS_SHORT_DECODE || i == OBS_SUSTAINED_DECODE)
            cJSON_AddNumberToObject(j, "prior_total_tokens", (double)a->units);
        cJSON_AddStringToObject(j, "confidence", !a->n ? "unknown" : a->n < 3 ? "low" : "repeated");
        double prior = a->n ? a->sum_us / (1e6 * a->n) : 0;
        double bias = a->compared ? (a->error_hi_us - (double)a->error_lo_us) / (1e6 * a->compared) : 0;
        int observed = lat->outcome == OBS_ELIGIBLE && a->observed_us != 0;
        latency_number(j, "prior_mean", prior, a->n != 0);
        latency_number(j, "prior_min", a->min_us / 1e6, a->n != 0);
        latency_number(j, "prior_max", a->max_us / 1e6, a->n != 0);
        latency_number(j, "prior_signed_bias", bias, a->compared != 0);
        latency_number(j, "observed", a->observed_us / 1e6, observed);
        latency_number(j, "signed_error", a->observed_us / 1e6 - prior, observed && a->n >= 3);
    }
}
static cJSON *timings_json(const ChatResult *r, const Out *o) {
    cJSON *t = cJSON_CreateObject();
    int fresh = r->prompt_tokens > r->cached_tokens ? r->prompt_tokens - r->cached_tokens : 0;
    cJSON_AddNumberToObject(t, "prefill_s", r->prefill_s);
    cJSON_AddNumberToObject(t, "decode_s", r->decode_s);
    cJSON_AddNumberToObject(t, "ttft_s", r->ttft_s);
    cJSON_AddNumberToObject(t, "queue_s", r->queue_s);
    cJSON_AddNumberToObject(t, "restore_s", r->restore_s);
    cJSON_AddNumberToObject(t, "fresh_prefill_s", r->fresh_prefill_s);
    if (r->first_internal_s < 0) cJSON_AddNullToObject(t, "first_internal_s");
    else cJSON_AddNumberToObject(t, "first_internal_s", r->first_internal_s);
    cJSON_AddNumberToObject(t, "total_s", r->total_s);
    if (o->first_answer_s < 0) cJSON_AddNullToObject(t, "first_answer_s");
    else cJSON_AddNumberToObject(t, "first_answer_s", o->first_answer_s);
    if (r->first_model_answer_s < 0) cJSON_AddNullToObject(t, "first_model_answer_s");
    else cJSON_AddNumberToObject(t, "first_model_answer_s", r->first_model_answer_s);
    if (o->first_tool_s < 0) cJSON_AddNullToObject(t, "first_tool_s");
    else cJSON_AddNumberToObject(t, "first_tool_s", o->first_tool_s);
    cJSON_AddNumberToObject(t, "prefill_tok_per_s", r->prefill_s > 0 ? fresh / r->prefill_s : 0);
    cJSON_AddNumberToObject(t, "decode_tok_per_s", r->decode_s > 0 ? r->completion_tokens / r->decode_s : 0);
    cJSON_AddNumberToObject(t, "prompt_tokens", r->prompt_tokens);
    cJSON_AddNumberToObject(t, "completion_tokens", r->completion_tokens);
    cJSON_AddNumberToObject(t, "cached_tokens", r->cached_tokens);
    const ChatDelivery *d = &r->delivery;
    cJSON_AddStringToObject(t, "terminal_reason", chat_end_name(d->end));
    cJSON_AddStringToObject(t, "output_outcome", chat_output_name(d->outcome));
    cJSON_AddBoolToObject(t, "useful_completion", d->useful);
    cJSON_AddBoolToObject(t, "has_visible_answer", d->visible);
    cJSON_AddBoolToObject(t, "has_reasoning", d->reasoning);
    cJSON_AddNumberToObject(t, "valid_tool_calls", d->tools);
    cJSON_AddBoolToObject(t, "incomplete_tool", d->incomplete_tool);
    cJSON_AddBoolToObject(t, "interrupted_utf8", d->interrupted_utf8);
    cJSON_AddStringToObject(t, "structured_json", chat_json_name(d->json));
    latency_json(t, &r->latency);
    return t;
}
static void oa_role(Out *o) {
    if (o->role_sent) return;
    o->role_sent = 1;
    cJSON *d = cJSON_CreateObject();
    cJSON_AddStringToObject(d, "role", "assistant"); cJSON_AddStringToObject(d, "content", "");
    oa_chunk(o, d, NULL, NULL);
}
/* Anthropic content blocks: one at a time; a new kind of content closes the open one */
static void an_close(Out *o) {
    if (!o->cur) return;
    if (o->cur == 1) {
        cJSON *j = cJSON_CreateObject(), *d = cJSON_CreateObject();
        cJSON_AddStringToObject(j, "type", "content_block_delta"); cJSON_AddNumberToObject(j, "index", o->blocks - 1);
        cJSON_AddStringToObject(d, "type", "signature_delta"); cJSON_AddStringToObject(d, "signature", "");
        cJSON_AddItemToObject(j, "delta", d);
        sse(o, "content_block_delta", j);
    }
    cJSON *j = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "type", "content_block_stop"); cJSON_AddNumberToObject(j, "index", o->blocks - 1);
    sse(o, "content_block_stop", j);
    o->cur = 0;
}
static void an_start(Out *o, int kind, const char *id, const char *name) {
    if (o->cur == kind && kind != 3) return;
    an_close(o);
    cJSON *j = cJSON_CreateObject(), *b = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "type", "content_block_start"); cJSON_AddNumberToObject(j, "index", o->blocks);
    if (kind == 1) { cJSON_AddStringToObject(b, "type", "thinking"); cJSON_AddStringToObject(b, "thinking", ""); cJSON_AddStringToObject(b, "signature", ""); }
    else if (kind == 2) { cJSON_AddStringToObject(b, "type", "text"); cJSON_AddStringToObject(b, "text", ""); }
    else { cJSON_AddStringToObject(b, "type", "tool_use"); cJSON_AddStringToObject(b, "id", id); cJSON_AddStringToObject(b, "name", name); cJSON_AddItemToObject(b, "input", cJSON_CreateObject()); }
    cJSON_AddItemToObject(j, "content_block", b);
    sse(o, "content_block_start", j);
    o->cur = kind; o->blocks++;
}
static void an_delta(Out *o, const char *type, const char *key, const char *val, size_t n) {
    cJSON *j = cJSON_CreateObject(), *d = cJSON_CreateObject();
    char *v = dup_n(val, n);
    cJSON_AddStringToObject(j, "type", "content_block_delta"); cJSON_AddNumberToObject(j, "index", o->blocks - 1);
    cJSON_AddStringToObject(d, "type", type); cJSON_AddStringToObject(d, key, v); free(v);
    cJSON_AddItemToObject(j, "delta", d);
    sse(o, "content_block_delta", j);
}
static void an_begin(Out *o) {
    if (o->started) return;
    o->started = 1;
    cJSON *j = cJSON_CreateObject(), *m = cJSON_CreateObject(), *u = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "type", "message_start");
    cJSON_AddStringToObject(m, "id", o->id); cJSON_AddStringToObject(m, "type", "message"); cJSON_AddStringToObject(m, "role", "assistant");
    cJSON_AddStringToObject(m, "model", o->model); cJSON_AddItemToObject(m, "content", cJSON_CreateArray());
    cJSON_AddNullToObject(m, "stop_reason"); cJSON_AddNullToObject(m, "stop_sequence");
    cJSON_AddNumberToObject(u, "input_tokens", 0); cJSON_AddNumberToObject(u, "output_tokens", 0);
    cJSON_AddItemToObject(m, "usage", u); cJSON_AddItemToObject(j, "message", m);
    sse(o, "message_start", j);
}

static void cb_text(void *u, const char *s, size_t n) {
    Out *o = (Out *)u;
    if (n && o->first_answer_s < 0) o->first_answer_s = now_sec() - o->request_start;
    if (!o->stream) { buf_add(&o->text, s, n); return; }
    if (o->anthropic) { an_begin(o); an_start(o, 2, NULL, NULL); an_delta(o, "text_delta", "text", s, n); return; }
    oa_role(o);
    cJSON *d = cJSON_CreateObject(); char *v = dup_n(s, n);
    cJSON_AddStringToObject(d, "content", v); free(v);
    oa_chunk(o, d, NULL, NULL);
}
static void cb_reasoning(void *u, const char *s, size_t n) {
    Out *o = (Out *)u;
    if (!o->want_reasoning) return;
    if (!o->stream) { buf_add(&o->reasoning, s, n); return; }
    if (o->anthropic) { an_begin(o); an_start(o, 1, NULL, NULL); an_delta(o, "thinking_delta", "thinking", s, n); return; }
    oa_role(o);
    cJSON *d = cJSON_CreateObject(); char *v = dup_n(s, n);
    cJSON_AddStringToObject(d, "reasoning_content", v); free(v);
    oa_chunk(o, d, NULL, NULL);
}
static void cb_tool_call(void *u, int index, const char *id, const char *name, const char *args) {
    Out *o = (Out *)u;
    if (o->first_tool_s < 0) o->first_tool_s = now_sec() - o->request_start;
    if (!o->stream) {
        if (!o->calls) o->calls = cJSON_CreateArray();
        cJSON *c = cJSON_CreateObject();
        cJSON_AddStringToObject(c, "id", id); cJSON_AddStringToObject(c, "name", name); cJSON_AddStringToObject(c, "arguments", args);
        cJSON_AddItemToArray(o->calls, c);
        return;
    }
    if (o->anthropic) { an_begin(o); an_start(o, 3, id, name); an_delta(o, "input_json_delta", "partial_json", args, strlen(args)); return; }
    oa_role(o);
    cJSON *d = cJSON_CreateObject(), *arr = cJSON_CreateArray(), *c = cJSON_CreateObject(), *f = cJSON_CreateObject();
    cJSON_AddNumberToObject(c, "index", index); cJSON_AddStringToObject(c, "id", id); cJSON_AddStringToObject(c, "type", "function");
    cJSON_AddStringToObject(f, "name", name); cJSON_AddStringToObject(f, "arguments", args);
    cJSON_AddItemToObject(c, "function", f); cJSON_AddItemToArray(arr, c); cJSON_AddItemToObject(d, "tool_calls", arr);
    oa_chunk(o, d, NULL, NULL);
}
/* Read only a pending socket error, never the input stream. Readability or a
   TCP FIN alone does not prove abandonment: a client may shutdown(SHUT_WR)
   after its request and still read the response. Silent/graceful departures
   can therefore remain indistinguishable from a live client until a write
   fails. SO_ERROR is a local nonblocking query; an inconclusive result permits
   admission. Each socket has one connection worker. */
static int peer_failed(sock_t s) {
    int err = 0;
#if defined(_WIN32)
    int len = (int)sizeof err;
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&err, &len) != 0) return 0;
    return err == WSAECONNRESET || err == WSAECONNABORTED ||
           err == WSAENETRESET || err == WSAENOTCONN || err == WSAETIMEDOUT;
#else
    socklen_t len = (socklen_t)sizeof err;
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) != 0) return 0;
    return err == ECONNRESET || err == ECONNABORTED || err == ENETRESET ||
           err == ENOTCONN || err == EPIPE || err == ETIMEDOUT;
#endif
}

static int cb_alive(void *u) {
    Out *o = (Out *)u;
    if (o->dead) return 0;
    double t = now_sec();
    if (t - o->last_check < 0.25) return 1;
    o->last_check = t;
    if (peer_failed(o->s)) o->dead = 1;
    return !o->dead;
}

static const char *an_stop_reason(const char *f) { return !strcmp(f, "length") ? "max_tokens" : !strcmp(f, "tool_calls") ? "tool_use" : "end_turn"; }

static void finish_out(Out *o, const ChatRequest *rq, const ChatResult *r) {
    int total = r->prompt_tokens + r->completion_tokens;
    if (o->anthropic) {
        if (o->stream) {
            an_begin(o);
            if (!o->blocks) { an_start(o, 2, NULL, NULL); }
            an_close(o);
            cJSON *j = cJSON_CreateObject(), *d = cJSON_CreateObject(), *u = cJSON_CreateObject();
            cJSON_AddStringToObject(j, "type", "message_delta");
            cJSON_AddStringToObject(d, "stop_reason", an_stop_reason(r->finish)); cJSON_AddNullToObject(d, "stop_sequence");
            cJSON_AddItemToObject(j, "delta", d);
            cJSON_AddNumberToObject(u, "input_tokens", r->prompt_tokens - r->cached_tokens); cJSON_AddNumberToObject(u, "output_tokens", r->completion_tokens);
            cJSON_AddNumberToObject(u, "cache_read_input_tokens", r->cached_tokens);
            cJSON_AddItemToObject(j, "usage", u);
            cJSON_AddItemToObject(j, "timings", timings_json(r, o));
            sse(o, "message_delta", j);
            j = cJSON_CreateObject(); cJSON_AddStringToObject(j, "type", "message_stop");
            sse(o, "message_stop", j);
            return;
        }
        cJSON *j = cJSON_CreateObject(), *content = cJSON_CreateArray(), *u = cJSON_CreateObject();
        cJSON_AddStringToObject(j, "id", o->id); cJSON_AddStringToObject(j, "type", "message"); cJSON_AddStringToObject(j, "role", "assistant");
        cJSON_AddStringToObject(j, "model", o->model);
        if (o->reasoning.n && o->want_reasoning) {
            cJSON *b = cJSON_CreateObject();
            cJSON_AddStringToObject(b, "type", "thinking"); cJSON_AddStringToObject(b, "thinking", o->reasoning.s); cJSON_AddStringToObject(b, "signature", "");
            cJSON_AddItemToArray(content, b);
        }
        if (o->text.n || !o->calls || !cJSON_GetArraySize(o->calls)) {
            cJSON *b = cJSON_CreateObject();
            cJSON_AddStringToObject(b, "type", "text"); cJSON_AddStringToObject(b, "text", o->text.s ? o->text.s : "");
            cJSON_AddItemToArray(content, b);
        }
        for (const cJSON *c = o->calls ? o->calls->child : NULL; c; c = c->next) {
            cJSON *b = cJSON_CreateObject(); cJSON *in = cJSON_Parse(jstr(c, "arguments"));
            cJSON_AddStringToObject(b, "type", "tool_use"); cJSON_AddStringToObject(b, "id", jstr(c, "id")); cJSON_AddStringToObject(b, "name", jstr(c, "name"));
            cJSON_AddItemToObject(b, "input", in ? in : cJSON_CreateObject());
            cJSON_AddItemToArray(content, b);
        }
        cJSON_AddItemToObject(j, "content", content);
        cJSON_AddStringToObject(j, "stop_reason", an_stop_reason(r->finish)); cJSON_AddNullToObject(j, "stop_sequence");
        cJSON_AddNumberToObject(u, "input_tokens", r->prompt_tokens - r->cached_tokens); cJSON_AddNumberToObject(u, "output_tokens", r->completion_tokens);
        cJSON_AddNumberToObject(u, "cache_read_input_tokens", r->cached_tokens);
        cJSON_AddItemToObject(j, "usage", u);
        cJSON_AddItemToObject(j, "timings", timings_json(r, o));
        if (respond_json(o->s, 200, j)) o->dead = 1;
        return;
    }
    cJSON *usage = cJSON_CreateObject(), *det = cJSON_CreateObject();
    cJSON_AddNumberToObject(usage, "prompt_tokens", r->prompt_tokens); cJSON_AddNumberToObject(usage, "completion_tokens", r->completion_tokens);
    cJSON_AddNumberToObject(usage, "total_tokens", total);
    cJSON_AddNumberToObject(det, "cached_tokens", r->cached_tokens); cJSON_AddItemToObject(usage, "prompt_tokens_details", det);
    if (o->stream) {
        oa_role(o);
        oa_chunk(o, cJSON_CreateObject(), r->finish, timings_json(r, o));
        if (o->include_usage) {
            cJSON *j = cJSON_CreateObject();
            cJSON_AddStringToObject(j, "id", o->id); cJSON_AddStringToObject(j, "object", "chat.completion.chunk");
            cJSON_AddNumberToObject(j, "created", (double)o->created); cJSON_AddStringToObject(j, "model", o->model);
            cJSON_AddItemToObject(j, "choices", cJSON_CreateArray()); cJSON_AddItemToObject(j, "usage", usage);
            cJSON_AddItemToObject(j, "timings", timings_json(r, o));
            sse(o, NULL, j);
        } else cJSON_Delete(usage);
        write_raw(o, "data: [DONE]\n\n", 14);
        return;
    }
    cJSON *j = cJSON_CreateObject(), *ch = cJSON_CreateArray(), *c0 = cJSON_CreateObject(), *msg = cJSON_CreateObject();
    cJSON_AddStringToObject(j, "id", o->id); cJSON_AddStringToObject(j, "object", "chat.completion");
    cJSON_AddNumberToObject(j, "created", (double)o->created); cJSON_AddStringToObject(j, "model", o->model);
    cJSON_AddStringToObject(msg, "role", "assistant");
    if (o->calls && cJSON_GetArraySize(o->calls) && !o->text.n) cJSON_AddNullToObject(msg, "content"); else cJSON_AddStringToObject(msg, "content", o->text.s ? o->text.s : "");
    if (o->reasoning.n && o->want_reasoning) cJSON_AddStringToObject(msg, "reasoning_content", o->reasoning.s);
    if (o->calls && cJSON_GetArraySize(o->calls)) {
        cJSON *arr = cJSON_CreateArray();
        for (const cJSON *c = o->calls->child; c; c = c->next) {
            cJSON *t = cJSON_CreateObject(), *f = cJSON_CreateObject();
            cJSON_AddStringToObject(t, "id", jstr(c, "id")); cJSON_AddStringToObject(t, "type", "function");
            cJSON_AddStringToObject(f, "name", jstr(c, "name")); cJSON_AddStringToObject(f, "arguments", jstr(c, "arguments"));
            cJSON_AddItemToObject(t, "function", f); cJSON_AddItemToArray(arr, t);
        }
        cJSON_AddItemToObject(msg, "tool_calls", arr);
    }
    cJSON_AddNumberToObject(c0, "index", 0); cJSON_AddItemToObject(c0, "message", msg); cJSON_AddStringToObject(c0, "finish_reason", r->finish);
    cJSON_AddItemToArray(ch, c0); cJSON_AddItemToObject(j, "choices", ch); cJSON_AddItemToObject(j, "usage", usage);
    cJSON_AddItemToObject(j, "timings", timings_json(r, o));
    (void)rq;
    if (respond_json(o->s, 200, j)) o->dead = 1;
}

/* ------------------------------------------------------------------ routes */
static long g_counter;
static void log_request(long n, const Req *rq, int status, const ChatResult *r, double total) {
    if (r && r->prompt_tokens) {
        int fresh = r->prompt_tokens - r->cached_tokens;
        fprintf(stderr, "[#%ld] %s %s -> %d | prompt %d tok (cached %d) | prefill %.0f tok/s | decode %.1f tok/s (%d tok) | ttft %.2f s | total %.2f s\n",
                n, rq->method, rq->path, status, r->prompt_tokens, r->cached_tokens, r->prefill_s > 0 ? fresh / r->prefill_s : 0.0,
                r->decode_s > 0 ? r->completion_tokens / r->decode_s : 0.0, r->completion_tokens, r->ttft_s, total);
    } else fprintf(stderr, "[#%ld] %s %s -> %d (%.0f ms)\n", n, rq->method, rq->path, status, total * 1e3);
    if (r && r->delivery.end != CHAT_END_UNSET)
        fprintf(stderr, "[#%ld] completion %s (%s), useful=%d\n", n,
                chat_output_name(r->delivery.outcome), chat_end_name(r->delivery.end), r->delivery.useful);
}

static void do_chat(sock_t s, const ServerEngine *eng, const Req *rq, int anthropic, long n) {
    double t0 = now_sec();
    if (eng->jev) { respond_error(s, 400, anthropic, "this server runs a JEV decision model: use POST /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    cJSON *j = cJSON_Parse(rq->body);
    char err[256] = "";
    ChatRequest req;
    if (!j) { respond_error(s, 400, anthropic, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    if ((anthropic ? parse_anthropic(j, &req, err, sizeof err) : parse_openai(j, &req, err, sizeof err))) {
        respond_error(s, 400, anthropic, err); cJSON_Delete(j); log_request(n, rq, 400, NULL, now_sec() - t0); return;
    }
    AutoLatencyBook *book = NULL;
    req.latency_anthropic = anthropic;
    if (eng->latency_history && !req.nstop && !peer_failed(s)) {
        AutoLatencyTurn initial;
        book = auto_latency_begin(&initial);
        req.latency_lookup = initial.lookup;
        req.latency_generation = initial.generation;
        req.latency_book = book;
    }
    Out o; memset(&o, 0, sizeof o);
    o.request_start = t0;
    o.first_answer_s = o.first_tool_s = -1.0;
    o.s = s; o.anthropic = anthropic; o.stream = req.stream; o.model = eng->model_id; o.created = (long)time(NULL);
    o.include_usage = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(j, "stream_options"), "include_usage"));
    o.want_reasoning = req.want_reasoning;
    snprintf(o.id, sizeof o.id, "%s%08lx%04x", anthropic ? "msg_" : "chatcmpl-", (unsigned long)n * 2654435761ul + (unsigned long)time(NULL), (unsigned)(rand() & 0xffff));
    ChatSink sk = {&o, cb_text, cb_reasoning, cb_tool_call, cb_alive};
    ChatResult res; memset(&res, 0, sizeof res);
    const char *stage = "before engine wait";
    if (peer_failed(s)) goto abandoned;
    double wait_start = now_sec();
    eng_lock();   /* exclusive model access; lock acquisition need not be FIFO */
    double queue_s = now_sec() - wait_start;
    if (peer_failed(s)) { eng_unlock(); stage = "after engine wait"; goto abandoned; }
    double engine_start = now_sec();
    int rc = eng->chat(eng->user, &req, &sk, &res);
    res.total_s = now_sec() - t0;  /* do_chat entry to engine completion, not the final network flush */
    double model_answer = res.first_model_answer_s;
    if (res.first_internal_s >= 0) res.first_internal_s += engine_start - t0;
    if (res.first_model_answer_s >= 0) res.first_model_answer_s += engine_start - t0;
    eng_unlock();
    auto_latency_release(book);
    book = NULL;
    res.queue_s = queue_s;   /* chat initializes res; the wait is not part of engine TTFT */
    if (res.latency.lookup) {
        /* Both history readiness endpoints use engine start; legacy callback
           measurements retain do_chat origin, with queue counted exactly once. */
        double answer = model_answer < 0 ? -1 : model_answer - res.latency_history_overhead;
        double tool = o.first_tool_s < 0 ? -1 :
            o.first_tool_s - (engine_start - t0) - res.latency_history_overhead;
        chat_latency_finish(&res.latency, &res.delivery, rc || res.status || o.dead,
                            res.fresh_prefill_s, res.latency_restore_s, res.decode_s, answer, tool);
    }
    int status = 200;
    if (res.status == 499) {
        fprintf(stderr, "[#%ld] %s %s cancelled during engine work (%.0f ms)\n", n, rq->method, rq->path, res.total_s * 1e3);
        goto cleanup;  /* confirmed dead: do not try to write an HTTP error */
    }
    if (rc || res.status) {
        status = res.status ? res.status : 500;
        if (!o.headers) respond_error(s, status, anthropic, res.error[0] ? res.error : "the request failed");
        else {   /* the stream has started: report the error inside it */
            cJSON *e = cJSON_CreateObject(), *d = cJSON_CreateObject();
            if (anthropic) { cJSON_AddStringToObject(e, "type", "error"); cJSON_AddStringToObject(d, "type", "api_error"); cJSON_AddStringToObject(d, "message", res.error); cJSON_AddItemToObject(e, "error", d); sse(&o, "error", e); }
            else { cJSON_AddStringToObject(d, "message", res.error); cJSON_AddItemToObject(e, "error", d); sse(&o, NULL, e); write_raw(&o, "data: [DONE]\n\n", 14); }
        }
    } else {
        finish_out(&o, &req, &res);
        /* Both streaming and buffered sends flag known errors. Only publish
           after a usable response and outside the serialized engine. A send
           success is not a guarantee of peer receipt. */
        if (!o.dead && res.latency.outcome == OBS_ELIGIBLE) {
            int wr = auto_latency_commit(&res.latency);
            if (wr) fprintf(stderr, "[#%ld] latency history %s\n", n,
                            wr < 0 ? "write failed" : "not updated (busy, reset or unavailable)");
        }
    }
    log_request(n, rq, status, &res, now_sec() - t0);
    goto cleanup;
abandoned:
    fprintf(stderr, "[#%ld] %s %s cancelled %s (%.0f ms); engine not invoked\n",
            n, rq->method, rq->path, stage, (now_sec() - t0) * 1e3);
cleanup:
    auto_latency_release(book);
    free(o.text.s); free(o.reasoning.s); cJSON_Delete(o.calls);
    free_rq(&req); cJSON_Delete(j);
}

static void handle(sock_t s, const ServerEngine *eng, const Req *rq, long n) {
    double t0 = now_sec();
    const char *p = rq->path;
    int is_post = !strcmp(rq->method, "POST");
    if (!strcmp(rq->method, "OPTIONS")) { respond(s, 204, "text/plain", "", 0); return; }
    const char *key = getenv("VKLLM_API_KEY");
    if (key && key[0] && strcmp(p, "/health")) {
        const char *a = rq->auth; if (ci_prefix(a, "bearer ")) a += 7;
        if (strcmp(a, key) && strcmp(rq->xkey, key)) { respond_error(s, 401, !strcmp(p, "/v1/messages"), "invalid API key"); log_request(n, rq, 401, NULL, now_sec() - t0); return; }
    }
    if (!strcmp(p, "/health") || !strcmp(p, "/")) {
        cJSON *j = cJSON_CreateObject();
        cJSON_AddStringToObject(j, "status", "ok"); cJSON_AddStringToObject(j, "model", eng->model_id); cJSON_AddStringToObject(j, "mode", eng->jev ? "decide" : "chat");
        respond_json(s, 200, j);
    } else if (!strcmp(p, "/v1/models") || !strncmp(p, "/v1/models/", 11)) {
        cJSON *m = cJSON_CreateObject();
        cJSON_AddStringToObject(m, "id", eng->model_id); cJSON_AddStringToObject(m, "object", "model");
        cJSON_AddNumberToObject(m, "created", (double)time(NULL)); cJSON_AddStringToObject(m, "owned_by", "vkllm");
        if (!strcmp(p, "/v1/models")) {
            cJSON *j = cJSON_CreateObject(), *d = cJSON_CreateArray();
            cJSON_AddStringToObject(j, "object", "list"); cJSON_AddItemToArray(d, m); cJSON_AddItemToObject(j, "data", d);
            respond_json(s, 200, j);
        } else respond_json(s, 200, m);
    } else if (!strcmp(p, "/v1/chat/completions") && is_post) do_chat(s, eng, rq, 0, n);
    else if (!strcmp(p, "/v1/messages") && is_post) do_chat(s, eng, rq, 1, n);
    else if (!strcmp(p, "/v1/messages/count_tokens") && is_post) {
        cJSON *j = cJSON_Parse(rq->body); char err[256] = ""; ChatRequest req; int cnt = -1;
        if (eng->jev) respond_error(s, 400, 1, "this server runs a JEV decision model: use POST /v1/decide");
        else if (!j || parse_anthropic(j, &req, err, sizeof err)) respond_error(s, 400, 1, j ? err : "the request body is not valid JSON");
        else {
            eng_lock();
            int bad = eng->count_tokens(eng->user, &req, &cnt) || cnt < 0;
            eng_unlock();
            if (bad) respond_error(s, 400, 1, "the conversation cannot be rendered for this model");
            else { cJSON *r = cJSON_CreateObject(); cJSON_AddNumberToObject(r, "input_tokens", cnt); respond_json(s, 200, r); }
            free_rq(&req);
        }
        cJSON_Delete(j);
        log_request(n, rq, 200, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/decide") && is_post) {
        if (!eng->jev) { respond_error(s, 400, 0, "this model has no JEV decision head: load a JEV model (e.g. jev-9b-q4.vklm) to use /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        cJSON *j = cJSON_Parse(rq->body);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int status = 200;
        eng_lock();
        char *out = eng->decide(eng->user, j, &status);
        eng_unlock();
        respond(s, status, "application/json", out, strlen(out));
        free(out); cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else {
        respond_error(s, strcmp(rq->method, "GET") && !is_post ? 405 : 404, 0, "not found: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/messages, POST /v1/decide");
        log_request(n, rq, 404, NULL, now_sec() - t0);
    }
}


/* ------------------------------------------------------------------ connection workers
   Placed after the handlers they call: a thread per accepted connection reads, serves and
   streams one request, then closes the socket. */
typedef struct { const ServerEngine *eng; sock_t s; long n; } ConnJob;
#if defined(_WIN32)
static DWORD WINAPI conn_run(void *u) {
    ConnJob *c = (ConnJob *)u;
    Req r;
    int st = read_request(c->s, &r);
    if (st > 0) respond_error(c->s, st, 0, "bad request");
    else if (st == 0) handle(c->s, c->eng, &r, c->n);
    free(r.body);
    sock_close(c->s);
    free(c);
    return 0;
}
#else
static void *conn_run(void *u) {
    ConnJob *c = (ConnJob *)u;
    Req r;
    int st = read_request(c->s, &r);
    if (st > 0) respond_error(c->s, st, 0, "bad request");
    else if (st == 0) handle(c->s, c->eng, &r, c->n);
    free(r.body);
    sock_close(c->s);
    free(c);
    return NULL;
}
#endif

int server_run(const char *host, int port, const ServerEngine *eng) {
#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) { fprintf(stderr, "error: cannot start Winsock\n"); return 1; }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    if (!host || !host[0]) host = "127.0.0.1";
    char ps[16]; snprintf(ps, sizeof ps, "%d", port);
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
    if (getaddrinfo(host, ps, &hints, &ai) || !ai) { fprintf(stderr, "error: cannot resolve %s\n", host); return 1; }
    sock_t ls = SOCK_BAD;
    for (struct addrinfo *a = ai; a && ls == SOCK_BAD; a = a->ai_next) {
        sock_t t = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (t == SOCK_BAD) continue;
        int one = 1;
        setsockopt(t, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof one);
        if (bind(t, a->ai_addr, (int)a->ai_addrlen) == 0 && listen(t, 16) == 0) ls = t; else sock_close(t);
    }
    freeaddrinfo(ai);
    if (ls == SOCK_BAD) { fprintf(stderr, "error: cannot listen on %s:%d (is the port in use?)\n", host, port); return 1; }
    fprintf(stderr, "\nvkllm server: http://%s:%d  (model %s, mode %s)\n", strchr(host, ':') ? "[::1]" : host, port, eng->model_id, eng->jev ? "decide" : "chat");
    if (strcmp(host, "127.0.0.1") && strcmp(host, "localhost") && strcmp(host, "::1"))
        fprintf(stderr, "warning: reachable from other machines%s\n", getenv("VKLLM_API_KEY") ? " (API key required)" : " and without authentication (set VKLLM_API_KEY)");
    fprintf(stderr, eng->jev ? "  POST /v1/decide | GET /health\n" : "  POST /v1/chat/completions (OpenAI) | POST /v1/messages (Anthropic) | GET /v1/models | GET /health\n");
    if (eng->max_slots > 1) fprintf(stderr, "  %d conversation slots (the least recently used one is reused)\n", eng->max_slots);
    eng_lock_init();
    for (;;) {
        sock_t c = accept(ls, NULL, NULL);
        if (c == SOCK_BAD) continue;
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
        ConnJob *job = (ConnJob *)malloc(sizeof *job);
        if (!job) { sock_close(c); continue; }
        job->s = c; job->eng = eng; job->n = ++g_counter;
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0, conn_run, job, 0, NULL);
        if (!h) { free(job); sock_close(c); }
        else CloseHandle(h);   /* detached: the connection thread ends the socket itself */
#else
        pthread_t h;
        if (pthread_create(&h, NULL, conn_run, job) != 0) { free(job); sock_close(c); }
        else pthread_detach(h);
#endif
    }
}
