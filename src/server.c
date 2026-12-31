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
#  include <fcntl.h>
#  include <poll.h>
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
typedef struct { char *s; size_t n, cap; int failed; } Buf;
static void buf_add(Buf *b, const char *s, size_t n) {
    if (b->failed || n >= PTRDIFF_MAX-b->n) { b->failed=1; return; }
    if (b->n + n + 1 > b->cap) {
        size_t need=b->n+n+1;
        size_t c=need>(PTRDIFF_MAX-256)/2 ? need : need*2+256;
        char *p = (char *)realloc(b->s, c);
        if (!p) { b->failed=1; return; }
        b->s = p; b->cap = c;
    }
    memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static void buf_str(Buf *b, const char *s) { buf_add(b, s, strlen(s)); }

/* ------------------------------------------------------------------ concurrency
   One thread per connection does the socket I/O, parsing and streaming (conn_run, below the
   request handlers); the shared engine (one model, one conversation state at a time) is
   serialized by an exclusive busy lease. The lock covers only short admission
   transitions. Both modes cap connection handlers independently of the model. */
static int g_queue_limit;  /* set once before publishing any connection thread */
#define LEGACY_HANDLERS 16
#define LEGACY_INTAKE_S 120.0
#define LEGACY_SEND_S 30.0
#define FIFO_EXTRA_HANDLERS 4
#define FIFO_BODY_LIMIT ((size_t)8 << 20)
#define FIFO_INTAKE_S 30.0
#define FIFO_SEND_S 5.0
#define FIFO_WAIT_S 120.0
#if defined(_WIN32)
static CRITICAL_SECTION g_eng;
static CONDITION_VARIABLE g_eng_cv = CONDITION_VARIABLE_INIT;
static SRWLOCK g_json=SRWLOCK_INIT;
static void eng_lock_init(void) {
    InitializeCriticalSection(&g_eng);
}
static void eng_lock(void) { EnterCriticalSection(&g_eng); }
static void eng_unlock(void) { LeaveCriticalSection(&g_eng); }
static void eng_cv_wait(unsigned ms) { SleepConditionVariableCS(&g_eng_cv, &g_eng, ms); }
static void eng_cv_wake(void) { WakeAllConditionVariable(&g_eng_cv); }
void server_json_enter(void) { AcquireSRWLockExclusive(&g_json); }
void server_json_leave(void) { ReleaseSRWLockExclusive(&g_json); }
#else
static pthread_mutex_t g_eng = PTHREAD_MUTEX_INITIALIZER, g_json = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_eng_cv = PTHREAD_COND_INITIALIZER;
static void eng_lock_init(void) {}
static void eng_lock(void) { pthread_mutex_lock(&g_eng); }
static void eng_unlock(void) { pthread_mutex_unlock(&g_eng); }
static void eng_cv_wait(unsigned ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += (time_t)(ms / 1000u);
    ts.tv_nsec += (long)(ms % 1000u) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(&g_eng_cv, &g_eng, &ts);
}
static void eng_cv_wake(void) { pthread_cond_broadcast(&g_eng_cv); }
void server_json_enter(void) { pthread_mutex_lock(&g_json); }
void server_json_leave(void) { pthread_mutex_unlock(&g_json); }
#endif
static char g_model_id[1100];
static int g_jev;
static int g_import_busy, g_import_cancel;
static void model_state_get(char *id_out, size_t id_cap, int *jev_out) {
    eng_lock();
    if (id_out && id_cap) snprintf(id_out, id_cap, "%s", g_model_id);
    if (jev_out) *jev_out = g_jev;
    eng_unlock();
}
static void model_state_set(const char *id, int jev) {
    eng_lock();
    snprintf(g_model_id, sizeof g_model_id, "%s", id ? id : "");
    g_jev = jev;
    eng_unlock();
}
cJSON *server_json_parse(const char *text) {
    server_json_enter();
    cJSON *j = cJSON_Parse(text);
    server_json_leave();
    return j;
}
static char *dup_n(const char *s, size_t n) {
    char *d=n<SIZE_MAX ? (char *)malloc(n+1) : NULL;
    if (d) { memcpy(d,s,n); d[n]=0; }
    return d;
}
static int ci_eq(const char *a, const char *b) {   /* case-insensitive equality (no strcasecmp in strict C11) */
    for (; *a && *b; a++, b++) if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    return *a == *b;
}
static int ci_prefix(const char *a, const char *pre) {
    for (; *pre; a++, pre++) if (tolower((unsigned char)*a) != tolower((unsigned char)*pre)) return 0;
    return 1;
}
/* Parse framing numbers without accepting signs, junk suffixes, or overflow. */
static int parse_size_decimal(const char *s, size_t *out) {
    size_t n = 0;
    if (!s || !*s) return 0;
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c < '0' || c > '9') return 0;
        unsigned d = c - '0';
        if (n > ((size_t)-1 - d) / 10) return 0;
        n = n * 10 + d;
    }
    *out = n;
    return 1;
}
static int parse_chunk_size(const char *s, const char *end, size_t *out) {
    size_t n = 0;
    int digits = 0;
    while (s < end && *s != ';') {
        unsigned char c = (unsigned char)*s++;
        unsigned d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return 0;
        if (n > ((size_t)-1 - d) / 16) return 0;
        n = n * 16 + d;
        digits++;
    }
    if (!digits) return 0;
    /* A chunk extension, when present, must contain visible bytes. */
    if (s < end) {
        s++;
        if (s == end) return 0;
        for (; s < end; s++) if ((unsigned char)*s < 0x20 || (unsigned char)*s == 0x7f) return 0;
    }
    *out = n;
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
static int sock_nonblock(sock_t s) {
#if defined(_WIN32)
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode);
#else
    int mode = fcntl(s, F_GETFL, 0);
    return mode < 0 ? -1 : fcntl(s, F_SETFL, mode | O_NONBLOCK);
#endif
}
static int sock_retry(void) {
#if defined(_WIN32)
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}
/* Accepted sockets are nonblocking. Retry only until a monotonic absolute
   deadline, even after a partial transfer or an interrupted wait. */
static int sock_wait_until(sock_t s, int writing, double deadline) {
    for (;;) {
        double left = deadline - now_sec();
        if (left <= 0) return 0;
#if defined(_WIN32)
        fd_set fds; FD_ZERO(&fds); FD_SET(s, &fds);
        struct timeval tv = {(long)left, (long)((left - (long)left) * 1e6)};
        int k = select(0, writing ? NULL : &fds, writing ? &fds : NULL, NULL, &tv);
#else
        struct pollfd io = {s, writing ? POLLOUT : POLLIN, 0};
        int k = poll(&io, 1, (int)(left * 1e3) + 1);
#endif
        if (k >= 0 || !sock_retry()) return k;
    }
}
static int send_until(sock_t s, const char *p, size_t n, double deadline) {
    while (n) {
        if (now_sec() >= deadline) return -1;
        int k = (int)send(s, p, n > (1u << 20) ? (int)(1u << 20) : (int)n, MSG_NOSIGNAL);
        if (k < 0 && sock_retry()) {
            if (sock_wait_until(s, 1, deadline) <= 0) return -1;
            continue;
        }
        if (k <= 0) return -1;
        p += k; n -= (size_t)k;
    }
    return 0;
}
static int send_all(sock_t s, const char *p, size_t n) {
    return send_until(s,p,n,now_sec()+(g_queue_limit?FIFO_SEND_S:LEGACY_SEND_S));
}

static int recv_request(sock_t s, char *buf, int cap, double legacy_wait, double deadline) {
    if (!g_queue_limit) {
        double idle=now_sec()+legacy_wait;
        if (idle<deadline) deadline=idle;
    }
    for (;;) {
        int ready = sock_wait_until(s,0,deadline);
        if (ready <= 0) return -1;
        int k = (int)recv(s, buf, cap, 0);
        if (k < 0 && sock_retry()) continue;
        return k;
    }
}

/* ------------------------------------------------------------------ HTTP requests */
typedef struct {
    char method[16], path[256], query[128], content_type[128], auth[300], xkey[300];
    char *body; size_t blen;
    unsigned char cache_scope[CHAT_CACHE_SCOPE_BYTES];
    int scope_seen, scope_bad, auth_seen, xkey_seen;
} Req;

/* cJSON owns its strings. Keep the binary capability and request metadata
   with this handler, releasing the duplicate wire body before queueing. */
static cJSON *parse_request_json(Req *r) {
    cJSON *j = server_json_parse(r->body);
    free(r->body); r->body = NULL;
    return j;
}

static int hex_digit(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int cache_capability(unsigned char *out, const char *v) {
    if (strlen(v) != 2 * CHAT_CACHE_SCOPE_BYTES) return 0;
    unsigned any = 0;
    for (size_t i = 0; i < CHAT_CACHE_SCOPE_BYTES; i++) {
        int a = hex_digit((unsigned char)v[2*i]), b = hex_digit((unsigned char)v[2*i + 1]);
        if (a < 0 || b < 0) return 0;
        any |= (out[i] = (unsigned char)(16*a + b));
    }
    return any != 0; /* caller must generate the 256 bits from a CSPRNG */
}
static void cache_scope_wipe(unsigned char *p) {
    volatile unsigned char *v = p;
    for (size_t i = 0; i < CHAT_CACHE_SCOPE_BYTES; i++) v[i] = 0;
}

/* Body/framing storage in either mode never grows
   past its ceiling and a failed allocation closes the connection instead of
   taking down the server. Existing parser/response/engine allocations are
   not an aggregate memory quota. */
static int intake_add(Buf *b, const char *s, size_t n, size_t ceiling) {
    if (n >= ceiling || b->n > ceiling - n - 1) return -1;
    size_t need = b->n + n + 1;
    if (need > b->cap) {
        size_t cap = b->cap < ceiling / 2 ? 2 * b->cap : ceiling;
        if (cap < need) cap = need;
        char *data = (char *)realloc(b->s, cap);
        if (!data) return -1;
        b->s = data;
        b->cap = cap;
    }
    if (n) memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
    return 0;
}

/* 0 ok, positive = HTTP status to answer with, negative = drop the connection */
static int read_request(sock_t s, Req *r, int scoped_cache) {
    memset(r, 0, sizeof *r);
    Buf in = {0};
    char tmp[8192]; size_t hend = 0;
    double deadline = now_sec() + (g_queue_limit ? FIFO_INTAKE_S : LEGACY_INTAKE_S);
    for (;;) {
        int k = recv_request(s, tmp, sizeof tmp, 15.0, deadline);
        if (k <= 0) { free(in.s); return -1; }
        if (intake_add(&in, tmp, (size_t)k, MAX_HEADER + sizeof tmp + 1)) {
            free(in.s); return -1;
        }
        char *e = strstr(in.s, "\r\n\r\n");
        if (e) {
            hend = (size_t)(e - in.s) + 4;
            if (hend > MAX_HEADER) { free(in.s); return 431; }
            break;
        }
        if (in.n > MAX_HEADER) { free(in.s); return 431; }
    }
    char *line = in.s, *eol = strstr(line, "\r\n");
    *eol = 0;
    char proto[32] = "";
    if (sscanf(line, "%15s %255s %31s", r->method, r->path, proto) < 2) { free(in.s); return 400; }
    char *q = strchr(r->path, '?');
    if (q) { *q = 0; snprintf(r->query, sizeof r->query, "%s", q + 1); }
    const size_t body_limit = g_queue_limit ? FIFO_BODY_LIMIT : MAX_BODY;
    const size_t buf_ceiling = body_limit + sizeof tmp + 1;
    size_t clen = 0; int have_clen = 0, chunked = 0, have_te = 0, bad_framing = 0, expect = 0;
    for (char *h = eol + 2; h < in.s + hend - 2;) {
        char *e = strstr(h, "\r\n"); if (!e) break;
        *e = 0;
        char *colon = strchr(h, ':');
        if (colon) {
            *colon = 0; char *v = colon + 1; while (*v == ' ' || *v == '\t') v++;
            if (ci_eq(h, "content-length") || ci_eq(h, "transfer-encoding")) {
                char *vend = v + strlen(v);
                while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) *--vend = 0;
            }
            if (scoped_cache && (colon == h || *h == ' ' || *h == '\t' ||
                colon[-1] == ' ' || colon[-1] == '\t')) r->scope_bad = 1;
            if (ci_eq(h, "content-length")) {
                size_t z = 0;
                if (have_clen++ || !parse_size_decimal(v, &z)) bad_framing = 1;
                else clen = z;
            }
            else if (ci_eq(h, "transfer-encoding")) {
                /* This server supports only a single, exact chunked coding. */
                if (have_te++ || !ci_eq(v, "chunked")) bad_framing = 1;
                else chunked = 1;
            }
            else if (ci_eq(h, "expect") && ci_prefix(v, "100")) expect = 1;
            else if (ci_eq(h, "content-type")) snprintf(r->content_type, sizeof r->content_type, "%s", v);
            else if (ci_eq(h, "authorization")) {
                if (scoped_cache && (++r->auth_seen != 1 || strlen(v) >= sizeof r->auth)) r->scope_bad = 1;
                snprintf(r->auth, sizeof r->auth, "%s", v);
            } else if (ci_eq(h, "x-api-key")) {
                if (scoped_cache && (++r->xkey_seen != 1 || strlen(v) >= sizeof r->xkey)) r->scope_bad = 1;
                snprintf(r->xkey, sizeof r->xkey, "%s", v);
            } else if (scoped_cache && ci_eq(h, "x-vkllm-cache-scope")) {
                if (++r->scope_seen != 1 || !cache_capability(r->cache_scope, v)) r->scope_bad = 1;
                /* The binary input remains request-local; erase the textual
                   credential from the header buffer before body handling. */
                volatile char *secret = v;
                for (size_t i = 0, len = strlen(v); i < len; i++) secret[i] = 0;
            }
        } else if (scoped_cache) r->scope_bad = 1;
        h = e + 2;
    }
    if (bad_framing || (chunked && have_clen)) { free(in.s); return 400; }
    if (clen > body_limit) { free(in.s); return 413; }
    if (expect) {
        const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        if (g_queue_limit) {
            double send_end = now_sec() + FIFO_SEND_S;
            if (send_until(s, c100, strlen(c100), send_end < deadline ? send_end : deadline)) {
                free(in.s); return -1;
            }
        } else if (send_until(s,c100,strlen(c100),fmin(deadline,now_sec()+LEGACY_SEND_S))) {
            free(in.s); return -1;
        }
    }
    Buf body = {0}, out = {0};
    int st = -1;
    int init = intake_add(&body, in.s + hend, in.n - hend, buf_ceiling);
    free(in.s);
    if (init) goto fail_body;
    if (!chunked) {
        while (body.n < clen) {
            size_t n = clen - body.n < sizeof tmp ? clen - body.n : sizeof tmp;
            int k = recv_request(s, tmp, (int)n, 60.0, deadline);
            if (k <= 0 || intake_add(&body, tmp, (size_t)k, buf_ceiling)) goto fail_body;
        }
        if (body.n > clen) { body.n = clen; body.s[clen] = 0; }
    } else {   /* chunked request body: <hex size>\r\n<data>\r\n ... 0\r\n\r\n */
        size_t pos = 0;
        for (;;) {
            char *nl;
            while (!(nl = strstr(body.s + pos, "\r\n"))) {
                if (body.n >= body_limit) { st = 413; goto fail_body; }
                int k = recv_request(s, tmp, sizeof tmp, 60.0, deadline);
                if (k <= 0 || intake_add(&body, tmp, (size_t)k, buf_ceiling)) goto fail_body;
            }
            size_t dstart = (size_t)(nl - body.s) + 2;
            if (dstart > body_limit) { st = 413; goto fail_body; }
            size_t z = 0;
            if (!parse_chunk_size(body.s + pos, nl, &z)) { st = 400; goto fail_body; }
            if (!z) {
                /* Require the terminating trailer section (at least its final CRLF). */
                size_t trailer_start = dstart;
                while (body.n < trailer_start + 2) {
                    int k = recv_request(s, tmp, sizeof tmp, 60.0, deadline);
                    if (k <= 0 || intake_add(&body, tmp, (size_t)k, buf_ceiling)) goto fail_body;
                }
                if (!memcmp(body.s + trailer_start, "\r\n", 2)) break;
                char *trail_end;
                while (!(trail_end = strstr(body.s + trailer_start, "\r\n\r\n"))) {
                    if (body.n >= body_limit) { st = 413; goto fail_body; }
                    int k = recv_request(s, tmp, sizeof tmp, 60.0, deadline);
                    if (k <= 0 || intake_add(&body, tmp, (size_t)k, buf_ceiling)) goto fail_body;
                }
                /* Nonempty trailers end in CRLFCRLF; keep their parsing bounded. */
                if ((size_t)(trail_end - body.s) + 4 - trailer_start > body_limit) { st = 413; goto fail_body; }
                break;
            }
            if (dstart > body_limit - 2 || z > body_limit - 2 - dstart) { st = 413; goto fail_body; }
            size_t sz = (size_t)z, end = dstart + sz + 2;
            while (body.n < end) {
                int k = recv_request(s, tmp, sizeof tmp, 60.0, deadline);
                if (k <= 0 || intake_add(&body, tmp, (size_t)k, buf_ceiling)) goto fail_body;
            }
            if (body.s[end - 2] != '\r' || body.s[end - 1] != '\n') { st = 400; goto fail_body; }
            if (intake_add(&out, body.s + dstart, sz, buf_ceiling)) goto fail_body;
            pos = end;
        }
        if (!out.s && intake_add(&out, "", 0, buf_ceiling)) goto fail_body;
        free(body.s); body = out;
    }
    r->body = body.s; r->blen = body.n;
    return 0;
fail_body:
    free(body.s); free(out.s);
    return st;
}

/* ------------------------------------------------------------------ responses */
static const char *status_text(int c) {
    switch (c) {
    case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized";
    case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large"; case 500: return "Internal Server Error";
    case 408: return "Request Timeout"; case 411: return "Length Required";
    case 415: return "Unsupported Media Type"; case 417: return "Expectation Failed";
    case 422: return "Unprocessable Entity"; case 499: return "Request Cancelled";
    case 504: return "Gateway Timeout"; case 501: return "Not Implemented";
    case 503: return "Service Unavailable"; default: return "Error";
    }
}
#define CORS "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
static int respond(sock_t s, int status, const char *ctype, const char *body, size_t n) {
    char h[512];
    int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n" CORS "Connection: close\r\n\r\n", status, status_text(status), ctype, n);
    if (k<0 || (size_t)k>=sizeof h) return -1;
    Buf all = {0};   /* one send: two small ones would wait for each other (Nagle + delayed ACK: ~200 ms) */
    buf_add(&all, h, (size_t)k); buf_add(&all, body, n);
    int rc = all.failed ? -1 : send_all(s, all.s, all.n);
    free(all.s);
    return rc;
}
static int respond_json(sock_t s, int status, cJSON *j) {
    char *p = cJSON_PrintUnformatted(j);
    int rc = p ? respond(s, status, "application/json", p, strlen(p)) : -1;
    free(p); cJSON_Delete(j);
    return rc;
}
/* Zero-dependency real-black Web Studio for GET / (disabled via VKLLM_WEBUI=0).
   Contains no model data, secrets, external assets, polling timers, or idle animations. */
static const char WEBUI_HTML[] =
"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
"<meta name='viewport' content='width=device-width,initial-scale=1'>"
"<title>vkllm Studio</title><style>"
":root{color-scheme:dark;--bg:#000;--card:#0a0a0a;--bd:#1f1f22;--tx:#e4e4e7;--mu:#a1a1aa;--dm:#71717a;--ac:#10b981}"
"*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--tx);font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}"
"body{display:flex;flex-direction:column}"
"header{display:flex;align-items:center;gap:10px;padding:10px 16px;border-bottom:1px solid var(--bd);background:var(--bg);flex-wrap:wrap}"
".brand{font-weight:600;letter-spacing:.01em}.dot{color:var(--ac);margin-right:4px}"
"select,input,textarea,button{font:inherit;color:var(--tx);background:var(--card);border:1px solid var(--bd);border-radius:6px}"
"select,input,textarea{padding:6px 10px;outline:none}select:focus,input:focus,textarea:focus{border-color:var(--ac)}"
"#msel{font:13px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;max-width:360px;min-width:180px;cursor:pointer}"
".badge{font:12px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--ac);border:1px solid var(--bd);background:var(--card);border-radius:6px;padding:5px 8px}"
".badge:empty{display:none}"
".sp{flex:1}"
".hmet{display:flex;gap:12px;font:12px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--dm);flex-wrap:wrap}.hmet b{color:var(--mu);font-weight:500}"
"button{padding:6px 12px;cursor:pointer}button:hover{border-color:#3f3f46}button:disabled,select:disabled{opacity:.45;cursor:default}"
".pri{background:var(--ac);color:#000;border-color:var(--ac);font-weight:600}.pri:hover{border-color:#34d399;background:#34d399}"
".bar{display:flex;align-items:center;gap:10px;padding:8px 16px;border-bottom:1px solid var(--bd);background:var(--card);font-size:13px}"
".bar[hidden],#prefs[hidden],#sess[hidden],#addm[hidden]{display:none}"
"#key{width:220px;font-size:12px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}"
"#prefs,#sess,#addm{border-bottom:1px solid var(--bd);background:var(--bg);padding:16px;overflow-y:auto;max-height:72vh}"
".pills{display:flex;gap:6px;flex-wrap:wrap}"
".pill{font:12px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;padding:5px 9px;background:#050505;border:1px solid var(--bd);border-radius:6px;color:var(--mu)}"
".pill:hover{border-color:var(--ac);color:var(--tx)}"
".asep{border-top:1px solid var(--bd);padding-top:14px}"
".srow{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.srow input{flex:1;min-width:180px}"
".slist{display:flex;flex-direction:column;gap:8px}.sempty{color:var(--dm);font-size:13px}"
".sitem{display:flex;align-items:center;gap:10px;padding:10px 12px;background:#050505;border:1px solid var(--bd);border-radius:6px;flex-wrap:wrap}"
".smeta{display:flex;flex-direction:column;gap:2px;min-width:0;flex:1}.smeta b{font-size:13px;font-weight:600;color:var(--tx);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
".smeta small{font:12px/1.3 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu)}"
".sact{display:flex;gap:6px}"
".pcard{max-width:860px;margin:0 auto;background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:18px;display:flex;flex-direction:column;gap:16px}"
".phd{display:flex;align-items:center;gap:10px}.phd strong{font-size:15px;font-weight:600}.cfgst{font:12px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--ac)}.cfgst.err{color:#f87171}"
".srow select{flex:1;min-width:220px}.dfree{font:12px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu)}"
".pbox{background:#050505;border:1px solid var(--bd);border-radius:6px;padding:12px;display:flex;flex-direction:column;gap:8px}.pbox[hidden]{display:none}"
".pghd{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:13px}.pghd b{font-weight:600;color:var(--tx);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
".pgpct{font:600 13px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--ac);flex-shrink:0}"
".pgbar{height:8px;background:#141416;border-radius:4px;overflow:hidden;border:1px solid var(--bd)}.pgfill{height:100%;width:0%;background:var(--ac)}"
".pgft{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}"
".pgmeta{font:12px/1.3 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu)}"
".danger{border-color:#7f1d1d;color:#f87171}.danger:hover{border-color:#f87171;background:#1a0808}"
".grp{display:flex;flex-direction:column;gap:8px}.glbl{font-size:13px;font-weight:600;color:var(--tx)}"
".seg{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}"
".seg2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}"
"@media(max-width:640px){.seg,.seg2{grid-template-columns:1fr}}"
".opt{text-align:left;padding:10px 12px;display:flex;flex-direction:column;gap:3px;background:#050505;border:1px solid var(--bd);border-radius:6px}"
".opt b{font-size:13px;font-weight:600;color:var(--tx)}.opt small{font-size:12px;color:var(--mu);line-height:1.35}"
".opt.on{border-color:var(--ac);background:#071510}.opt.on b{color:var(--ac)}"
".prow{display:flex;align-items:center;gap:12px;flex-wrap:wrap}"
".chk{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--mu);cursor:pointer;user-select:none}.chk input{width:15px;height:15px;accent-color:var(--ac)}"
"details.adv{border-top:1px solid var(--bd);padding-top:12px}"
"details.adv summary{cursor:pointer;font-size:12px;color:var(--dm);user-select:none}"
".advg{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:10px}"
".advg label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--mu)}"
"main{flex:1;overflow-y:auto;padding:20px 16px;display:flex;flex-direction:column;gap:14px;width:100%;max-width:860px;margin:0 auto}"
"#empty{margin:auto;text-align:center;color:var(--dm);font-size:13px}"
".msg{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px 14px;max-width:100%}"
".msg.u{border-color:#27272a;align-self:flex-end;max-width:82%}.role{font:11px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--dm);margin-bottom:6px;text-transform:uppercase;letter-spacing:.04em}"
".msg.a .role{color:var(--ac)}"
".body{white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere}"
".body code{font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;background:#141416;border:1px solid var(--bd);border-radius:4px;padding:1px 4px}"
".cb{margin:10px 0;border:1px solid var(--bd);border-radius:6px;background:#050505;overflow:hidden}"
".ch{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;border-bottom:1px solid var(--bd);font:12px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu)}"
".ch button{padding:3px 8px;font-size:11px}.cb pre{margin:0;padding:10px 12px;overflow-x:auto;font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre}"
"details.rk{margin:0 0 10px;border:1px solid var(--bd);border-radius:6px;background:#050505}"
"details.rk summary{cursor:pointer;padding:6px 10px;font:12px/1 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu);user-select:none}"
"details.rk pre{margin:0;padding:8px 10px;border-top:1px solid var(--bd);font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu);white-space:pre-wrap;overflow-wrap:anywhere}"
".err{color:#f87171;font-size:13px;margin-top:6px}"
"footer{border-top:1px solid var(--bd);background:var(--bg);padding:10px 16px}"
".fin{max-width:860px;margin:0 auto;display:flex;flex-direction:column;gap:8px}"
".met{display:flex;gap:12px;font:12px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--dm);align-items:center}.met .st{margin-left:auto;color:var(--ac)}"
".comp{display:flex;gap:8px;align-items:flex-end}.comp textarea{flex:1;resize:vertical;min-height:44px;max-height:220px}"
"</style></head><body>"
"<header>"
"<span class='brand'><span class='dot'>*</span>vkllm</span>"
"<select id='msel' aria-label='Model'><option value=''>Connecting...</option></select>"
"<button id='abtn' type='button' aria-expanded='false' aria-controls='addm'>+ Add</button>"
"<span class='badge' id='mbadge'></span>"
"<span class='sp'></span>"
"<div class='hmet'><span>First token <b id='mf'>-- ms</b></span><span>Prefill <b id='mp'>--</b></span><span>Decode <b id='ms'>-- tok/s</b></span><span>Cache <b id='mc'>--</b></span><span>Draft <b id='md'>--</b></span><span>Tokens <b id='mt'>0</b></span><span>Context <b id='mctx'>--</b></span></div>"
"<button id='sbtn' type='button' aria-expanded='false' aria-controls='sess'>Sessions</button>"
"<button id='tbtn' type='button' aria-expanded='false' aria-controls='prefs'>Tune</button>"
"<button id='clr' type='button' title='Ctrl+K'>New Chat</button>"
"</header>"
"<div id='authbar' class='bar' hidden>"
"<span>API key required</span>"
"<input id='key' type='password' placeholder='Enter API key' autocomplete='off' spellcheck='false' aria-label='API key'>"
"<button id='kbtn' class='pri' type='button'>Connect</button>"
"</div>"
"<section id='prefs' hidden><div class='pcard'>"
"<div class='phd'><strong>Preferences</strong><span class='cfgst' id='cfgSt'></span><span class='sp'></span><button id='pclose' type='button'>Done</button></div>"
"<div class='grp'><div class='glbl'>How should it answer?</div><div class='seg' data-grp='style'>"
"<button type='button' class='opt on' data-val='balanced'><b>Balanced</b><small>Natural, helpful everyday conversation</small></button>"
"<button type='button' class='opt' data-val='coding'><b>Coding &amp; Exact</b><small>Strict, accurate code and facts with no guesswork</small></button>"
"<button type='button' class='opt' data-val='creative'><b>Creative</b><small>Expressive writing, stories, and brainstorming</small></button>"
"</div></div>"
"<div class='grp'><div class='glbl'>Thinking before answering</div><div class='seg' data-grp='thinking'>"
"<button type='button' class='opt' data-val='instant'><b>Instant</b><small>Replies right away with no thinking pause</small></button>"
"<button type='button' class='opt on' data-val='smart'><b>Smart Auto</b><small>Quick 2-4s thought on simple questions, deeper on hard ones</small></button>"
"<button type='button' class='opt' data-val='deep'><b>Deep Think</b><small>Step-by-step reasoning for complex bugs and math</small></button>"
"</div></div>"
"<div class='grp'><div class='glbl'>Reply length</div><div class='seg' data-grp='length'>"
"<button type='button' class='opt' data-val='short'><b>Short</b></button>"
"<button type='button' class='opt on' data-val='normal'><b>Normal</b></button>"
"<button type='button' class='opt' data-val='long'><b>Long (full files)</b></button>"
"</div></div>"
"<div class='grp'><div class='glbl'>Computer usage</div><div class='seg2' data-grp='pc_mode'>"
"<button type='button' class='opt on' data-val='max_speed'><b>Maximum Speed</b><small>Uses full safe GPU + CPU speed</small></button>"
"<button type='button' class='opt' data-val='multitask'><b>Multitasking Friendly</b><small>Leaves extra GPU &amp; CPU headroom for browsers, editors, or games</small></button>"
"</div></div>"
"<div class='grp'><label class='glbl' for='draftSel'>Speculative draft model (optional)</label>"
"<div class='srow'><select id='draftSel'><option value=''>None (built-in MTP / AutoCopy)</option></select></div></div>"
"<div class='grp' id='soloRow' hidden><label class='chk' for='soloOn'><input id='soloOn' type='checkbox'> SoloSpec</label>"
"<small id='soloHint'></small></div>"
"<div class='grp'><label class='glbl' for='sys'>Custom instructions</label>"
"<textarea id='sys' rows='2' placeholder='Optional: tell the assistant how you like answers, e.g. Be brief and show examples'></textarea></div>"
"<div class='prow'>"
"<label class='chk'><input id='saveDef' type='checkbox' checked><span>Remember as my default (save to vkllm.ini)</span></label>"
"<span class='sp'></span>"
"<button id='applyCfg' class='pri' type='button'>Apply</button>"
"</div>"
"<details id='advBox' class='adv'><summary>Advanced parameters (optional)</summary><div class='advg'>"
"<label>Temperature<input id='temp' type='number' min='0' max='2' step='0.05' value='0.6'></label>"
"<label>Top-P<input id='topp' type='number' min='0.05' max='1' step='0.05' value='0.95'></label>"
"<label>Top-K<input id='topk' type='number' min='0' max='1000' step='1' value='20'></label>"
"<label>Presence Penalty<input id='repp' type='number' min='-2' max='2' step='0.05' value='0.0'></label>"
"<label>Max Tokens<input id='maxt' type='number' min='64' max='65536' step='64' value='4096'></label>"
"</div></details>"
"</div></section>"
"<section id='sess' hidden><div class='pcard'>"
"<div class='phd'><strong>Sessions</strong><span class='cfgst' id='sessSt'></span><span class='sp'></span><button id='sclose' type='button'>Done</button></div>"
"<div class='srow'><input id='sname' type='text' placeholder='Optional session name (auto-filled from first message)' aria-label='Session name'>"
"<button id='supd' type='button' hidden>Update</button>"
"<button id='ssave' class='pri' type='button'>Save New</button></div>"
"<div id='slist' class='slist'><div class='sempty'>No saved sessions yet.</div></div>"
"</div></section>";
static const char WEBUI_HTML_B[] =
"<style>"
".role{display:flex;align-items:center;gap:8px}"
".role>:nth-child(2){margin-left:auto}"
".mact{background:transparent;border:1px solid var(--bd);color:var(--mu);border-radius:6px;padding:1px 7px;font-size:10px;cursor:pointer}"
".mact:hover{color:var(--tx);border-color:#52525b}"
".spk{padding:2px 8px;font-size:11px;color:var(--mu)}"
".spk.on{border-color:var(--ac);color:var(--ac)}"
".imgbar{display:flex;flex-wrap:wrap;gap:8px;padding:6px 0 2px}.imgbar[hidden]{display:none}"
".ith{position:relative;width:54px;height:54px;border:1px solid var(--bd);border-radius:6px;overflow:hidden;background:#050505}"
".ith img{width:100%;height:100%;object-fit:cover;display:block}"
".ith button{position:absolute;top:2px;right:2px;width:18px;height:18px;padding:0;border-radius:50%;font-size:11px;line-height:1;background:rgba(0,0,0,.85);border:1px solid var(--bd);color:var(--tx)}"
".mimgs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}"
".mimgs img{max-width:220px;max-height:180px;border-radius:6px;border:1px solid var(--bd);display:block}"
".mic.rec{border-color:#f87171;color:#f87171;background:#1a0808}"
"body.drop footer{border-top-color:var(--ac)}"
".msg.a .body{white-space:normal;line-height:1.58}"
".msg.a .body p{margin:0 0 8px}.msg.a .body p:last-child{margin-bottom:0}"
".msg.a .body h1,.msg.a .body h2,.msg.a .body h3,.msg.a .body h4{margin:12px 0 6px;line-height:1.3;font-weight:600;color:var(--tx)}"
".msg.a .body h1{font-size:18px;border-bottom:1px solid var(--bd);padding-bottom:4px}.msg.a .body h2{font-size:16px}.msg.a .body h3{font-size:14.5px}.msg.a .body h4{font-size:13.5px;color:var(--mu)}"
".msg.a .body ul,.msg.a .body ol{margin:4px 0 8px;padding-left:22px}.msg.a .body li{margin:2px 0}"
".msg.a .body blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--ac);background:#09090b;color:var(--mu);border-radius:0 6px 6px 0}"
".msg.a .body hr{border:0;border-top:1px solid var(--bd);margin:10px 0}"
".msg.a .body a{color:var(--ac);text-decoration:underline;text-underline-offset:2px}"
".tw{overflow-x:auto;margin:8px 0;border:1px solid var(--bd);border-radius:6px}"
".tw table{width:100%;border-collapse:collapse;font-size:13px}"
".tw th,.tw td{padding:6px 10px;border-bottom:1px solid var(--bd);text-align:left;vertical-align:top}"
".tw th{background:#09090b;font-weight:600;color:var(--tx)}.tw tr:last-child td{border-bottom:0}"
".tcc{margin:8px 0 0;border:1px solid var(--bd);border-radius:6px;background:#050505;overflow:hidden}"
".tch{display:flex;align-items:center;gap:8px;padding:6px 10px;border-bottom:1px solid var(--bd);font:12px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--ac)}"
".tch small{color:var(--dm);margin-left:auto}"
".tcc pre{margin:0;padding:8px 10px;overflow-x:auto;font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--mu);white-space:pre-wrap;overflow-wrap:anywhere}"
"</style>"
"<section id='addm' hidden><div class='pcard'>"
"<div class='phd'><strong>Add Model</strong><span class='cfgst' id='addSt'></span><span class='sp'></span><button id='aclose' type='button'>Done</button></div>"
"<div class='pbox' id='impProg' hidden>"
"<div class='pghd'><b id='pgTitle'>Preparing...</b><span class='pgpct' id='pgPct'>0%</span></div>"
"<div class='pgbar'><div class='pgfill' id='pgFill'></div></div>"
"<div class='pgft'><span class='pgmeta' id='pgMeta'>Starting...</span><button id='pgStop' class='danger' type='button'>Cancel</button></div>"
"</div>"
"<div class='grp'><div class='glbl'>Save to folder</div>"
"<div class='srow'><input id='destDir' type='text' placeholder='C:\\Models' aria-label='Save to folder'><span class='dfree' id='destFree'></span></div>"
"</div>"
"<div class='grp asep'><div class='glbl'>Download from HuggingFace (.vklm, .gguf, or .safetensors)</div>"
"<div class='pills' id='ppills'>"
"<button type='button' class='pill' data-repo='Qwen/Qwen3-8B'>Qwen/Qwen3-8B</button>"
"<button type='button' class='pill' data-repo='unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF'>unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF</button>"
"<button type='button' class='pill' data-repo='Topurrra/Qwen3.5-4B-VKLM'>Topurrra/Qwen3.5-4B-VKLM</button>"
"<button type='button' class='pill' data-repo='Topurrra/Qwen4-35B-A3B-VKLM'>Topurrra/Qwen4-35B-A3B-VKLM</button>"
"<button type='button' class='pill' data-repo='Topurrra/JEV-9B-VKLM'>Topurrra/JEV-9B-VKLM</button>"
"</div>"
"<div class='srow'><input id='prepo' type='text' placeholder='owner/repo (e.g. Qwen/Qwen3-8B or unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF)' aria-label='HuggingFace repository'>"
"<button id='pgo' class='pri' type='button'>Download</button></div>"
"<div class='srow' id='pfileRow' hidden><select id='pfile' aria-label='Select model quantization'></select></div>"
"<div class='prow'><span id='cact'></span></div>"
"</div>"
"<div class='grp asep'><div class='glbl'>Convert a local HuggingFace folder or .gguf file (no Python needed)</div>"
"<div class='srow'><input id='cdir' type='text' placeholder='e.g. C:\\Downloads\\Qwen3-8B-Instruct or model.gguf' aria-label='HuggingFace folder or GGUF file path'></div>"
"<div class='seg' id='cquant'>"
"<button type='button' class='opt on' data-q='q4'><b>Fast Q4</b><small>Smallest size and fastest speed</small></button>"
"<button type='button' class='opt' data-q='kf4'><b>Balanced KF4</b><small>Higher accuracy at 4-bit size</small></button>"
"<button type='button' class='opt' data-q='q8'><b>Exact Q8</b><small>Near-lossless 8-bit weights</small></button>"
"</div>"
"<div class='prow'><button id='cgo' class='pri' type='button'>Convert to .vklm</button></div>"
"</div>"
"</div></section>"
"<main id='log'><div id='empty'>Enter to send &middot; Shift+Enter newline &middot; Esc stop &middot; Ctrl+K new chat</div></main>"
"<footer><div class='fin'>"
"<div class='met'><span id='hint'>Local private session</span><span class='st' id='st'>Idle</span></div>"
"<div id='imgBar' class='imgbar' hidden></div>"
"<input id='imgIn' type='file' accept='image/*' multiple hidden>"
"<div class='comp'>"
"<button id='imgBtn' type='button' title='Attach image (or paste / drag &amp; drop)' hidden>Image</button>"
"<button id='micBtn' class='mic' type='button' title='Push-to-talk local voice input' hidden>Mic</button>"
"<textarea id='in' rows='2' placeholder='Message...' aria-label='Message'></textarea>"
"<button id='go' class='pri' type='button'>Send</button></div>"
"</div></footer>";
static const char WEBUI_SCRIPT_A[] =
"<script>(function(){"
"var $=function(id){return document.getElementById(id)};"
"var log=$('log'),inp=$('in'),go=$('go'),msel=$('msel'),mbadge=$('mbadge'),keyEl=$('key'),authbar=$('authbar');"
"var prefs=$('prefs'),tbtn=$('tbtn'),cfgSt=$('cfgSt'),draftSel=$('draftSel'),soloRow=$('soloRow'),soloOn=$('soloOn'),soloHint=$('soloHint'),sess=$('sess'),sbtn=$('sbtn'),sessSt=$('sessSt'),sname=$('sname'),supd=$('supd'),slist=$('slist');"
"var st=$('st'),ms=$('ms'),mf=$('mf'),mt=$('mt'),mp=$('mp'),mc=$('mc'),md=$('md'),mctx=$('mctx');"
"var apiKey='',modelId='',activePath='',curDraft='',cfgCtx=0,curSessId='',curSessTitle='',isJev=false,busyLoad=false,msgs=[],ctrl=null,pfTimer=null,pfCtrl=null,pfLast='';"
"var curCfg={style:'balanced',thinking:'smart',length:'normal',pc_mode:'max_speed'},lastPcMode='max_speed';"
"function fmtK(n){return n>=1000?(n/1000).toFixed(1)+'K':String(n);}"
"function syncSessUi(){if(supd)supd.hidden=!curSessId;}"
"function cancelPrefill(){if(pfTimer){clearTimeout(pfTimer);pfTimer=null;}if(pfCtrl){pfCtrl.abort();pfCtrl=null;}}"
"function hdrs(json){var h={};if(json)h['Content-Type']='application/json';if(apiKey)h['Authorization']='Bearer '+apiKey;return h;}"
"function esc(s){return s.split('&').join('&amp;').split('<').join('&lt;').split('>').join('&gt;');}"
"function setSt(t){st.textContent=t;}"
"function resetMet(){ms.textContent='-- tok/s';mf.textContent='-- ms';mt.textContent='0';mp.textContent='--';mc.textContent='--';md.textContent='--';if(mctx){mctx.textContent='--';mctx.style.color='';}}"
"function applyTim(tim){"
"if(!tim)return;"
"if(typeof tim.prefill_tok_per_s==='number'&&tim.prefill_tok_per_s>0)mp.textContent=Math.round(tim.prefill_tok_per_s)+' tok/s';"
"if(typeof tim.prompt_tokens==='number'&&tim.prompt_tokens>0){var c=typeof tim.cached_tokens==='number'?tim.cached_tokens:0;mc.textContent=Math.round(100*c/tim.prompt_tokens)+'%';}"
"if(mctx){var pt=typeof tim.prompt_tokens==='number'?tim.prompt_tokens:0,ct=typeof tim.completion_tokens==='number'?tim.completion_tokens:0,used=pt+ct;if(used>0){mctx.textContent=fmtK(used)+(cfgCtx>0?' / '+fmtK(cfgCtx):'');mctx.style.color=(cfgCtx>0&&used>=cfgCtx*0.8)?'#fbbf24':'';}}"
"if(tim.spec_drafted>0){"
"var pct=Math.round(100*tim.spec_accepted/tim.spec_drafted),name='';"
"if(tim.spec_kind===1)name='MTP ';else if(tim.spec_kind===4)name='SoloSpec ';else if(tim.spec_kind===2)name='Copy ';else if(tim.spec_kind===3)name='Model ';else if(tim.spec_kind===5)name='DFlash ';else if(tim.spec_kind===6)name='Hybrid ';else if(tim.spec_kind===7)name='SelfSpec ';"
"if(tim.spec_kind===4&&tim.spec_rounds>0)md.textContent=name+((tim.spec_accepted+tim.spec_rounds)/tim.spec_rounds).toFixed(1)+'/round';"
"else md.textContent=name+pct+'%';"
"}else md.textContent='--';"
"}"
"function needAuth(){authbar.hidden=false;setSt('401: enter API key and click Connect');keyEl.focus();}"
"function emptyHint(){return isJev?'Decision model loaded (POST /v1/decide). Pick a chat model above to start chatting.':'Enter to send &middot; Shift+Enter newline &middot; Esc stop &middot; Ctrl+K new chat';}"
"function setSeg(grp,val){"
"if(!val)return;"
"curCfg[grp]=val;"
"var box=prefs.querySelector(\"[data-grp='\"+grp+\"']\");if(!box)return;"
"var bs=box.querySelectorAll('.opt');"
"for(var i=0;i<bs.length;i++)bs[i].classList.toggle('on',bs[i].getAttribute('data-val')===val);"
"}"
"function applyCfgUI(s){"
"if(!s)return;"
"if(s.style)setSeg('style',s.style);"
"if(s.thinking)setSeg('thinking',s.thinking);"
"if(s.length)setSeg('length',s.length);"
"if(s.pc_mode){setSeg('pc_mode',s.pc_mode);lastPcMode=s.pc_mode;}"
"curDraft=(typeof s.draft_model==='string')?s.draft_model:'';"
"if(draftSel){"
"if(curDraft){"
"var hasD=false;for(var di0=0;di0<draftSel.options.length;di0++)if(draftSel.options[di0].value===curDraft)hasD=true;"
"if(!hasD){var dop=document.createElement('option');dop.value=curDraft;dop.textContent=curDraft;draftSel.appendChild(dop);}"
"}"
"draftSel.value=curDraft;"
"}"
"if(typeof s.system==='string')$('sys').value=s.system;"
"var a=s.advanced||s;"
"var cx=(typeof s.context==='number'&&s.context>0)?s.context:(typeof a.context==='number'&&a.context>0?a.context:0);"
"if(cx>0)cfgCtx=cx;"
"if(typeof a.temperature==='number')$('temp').value=String(a.temperature);"
"if(typeof a.top_p==='number')$('topp').value=String(a.top_p);"
"if(typeof a.top_k==='number')$('topk').value=String(a.top_k);"
"if(typeof a.presence_penalty==='number')$('repp').value=String(a.presence_penalty);"
"if(typeof a.max_tokens==='number'&&a.max_tokens>0)$('maxt').value=String(a.max_tokens);"
"if(soloRow&&soloOn){"
"var show=!!s.solospec_available||!!s.solospec_on;"
"soloRow.hidden=!show;"
"soloOn.checked=!!s.solospec_on;"
"soloOn.disabled=!s.solospec_available&&!s.solospec_on;"
"if(soloHint)soloHint.textContent=s.solospec_detected||s.solospec||'';"
"}"
"}"
"function loadSettings(){"
"return fetch('/v1/settings',{headers:hdrs(false)}).then(function(r){"
"if(r.status===401){needAuth();return null;}"
"if(!r.ok)return null;"
"return r.json();"
"}).then(function(j){if(j)applyCfgUI(j);}).catch(function(){});"
"}"
"function setPanelSt(el,t,err){el.textContent=t||'';el.classList.toggle('err',!!err);}"
"function postSettings(body){"
"setPanelSt(cfgSt,'Applying...',false);"
"return fetch('/v1/settings',{method:'POST',headers:hdrs(true),body:JSON.stringify(body)}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.json();"
"}).then(function(j){"
"applyCfgUI(j);"
"setPanelSt(cfgSt,$('saveDef').checked?'Saved':'Applied',false);"
"}).catch(function(e){setPanelSt(cfgSt,e.message||'Error',true);});"
"}"
"function fillSingleModel(id){"
"modelId=id||'unknown';activePath=modelId;msel.innerHTML='';"
"var o=document.createElement('option');o.value=activePath;o.textContent=modelId;o.selected=true;msel.appendChild(o);"
"}"
"function loadLibrary(){"
"return fetch('/v1/library',{headers:hdrs(false)}).then(function(r){"
"if(r.status===401){needAuth();return null;}"
"if(!r.ok)return fetch('/v1/models',{headers:hdrs(false)}).then(function(r2){return r2.ok?r2.json():null;});"
"return r.json();"
"}).then(function(j){"
"if(!j)return;"
"authbar.hidden=true;"
"if(Array.isArray(j.models)&&j.models.length){"
"msel.innerHTML='';var found=false;"
"for(var i=0;i<j.models.length;i++){"
"var m=j.models[i],o=document.createElement('option');"
"var val=m.path||m.id||m.name||'';"
"var lbl=(m.name||m.id||val)+(typeof m.size_gb==='number'&&m.size_gb>0?' ('+m.size_gb.toFixed(1)+' GB)':'');"
"o.value=val;o.textContent=lbl;"
"if(m.active){o.selected=true;activePath=val;modelId=m.id||m.name||val;found=true;}"
"msel.appendChild(o);"
"}"
"if(!found&&j.models[0]){activePath=msel.options[0].value;modelId=j.models[0].id||j.models[0].name||activePath;}"
"if(draftSel){"
"draftSel.innerHTML=\"<option value=''>None (built-in MTP / AutoCopy)</option>\";"
"var dlist=j.models.slice().sort(function(a,b){return (a.size_gb||999)-(b.size_gb||999);});"
"for(var di=0;di<dlist.length;di++){"
"var dm=dlist[di],dv=dm.path||dm.id||dm.name||'';"
"if(!dv||dm.active)continue;"
"var dopt=document.createElement('option');dopt.value=dv;"
"dopt.textContent=(dm.name||dm.id||dv)+(typeof dm.size_gb==='number'&&dm.size_gb>0?' ('+dm.size_gb.toFixed(1)+' GB)':'');"
"draftSel.appendChild(dopt);"
"}"
"if(curDraft&&draftSel.value!==curDraft){"
"var hasCur=false;for(var dj=0;dj<draftSel.options.length;dj++)if(draftSel.options[dj].value===curDraft)hasCur=true;"
"if(!hasCur){var dop2=document.createElement('option');dop2.value=curDraft;dop2.textContent=curDraft;draftSel.appendChild(dop2);}"
"draftSel.value=curDraft;"
"}"
"}"
"}else{"
"var mid=(j.data&&j.data[0]&&j.data[0].id)||j.id||'unknown';"
"fillSingleModel(mid);"
"}"
"if(j.default_dest_dir&&!destDirDirty){destDir.value=j.default_dest_dir;}"
"else if(j.models_dir&&!destDirDirty&&!destDir.value){destDir.value=j.models_dir;}"
"if(typeof j.dest_free_gb==='number'&&j.dest_free_gb>=0){destFree.textContent=j.dest_free_gb.toFixed(1)+' GB free';}"
"if(j.capabilities)applyCaps(j.capabilities);"
"setSt('Idle');"
"}).catch(function(){setSt('Cannot reach server');});"
"}"
"function loadHealth(){"
"return fetch('/health').then(function(r){return r.ok?r.json():null;}).then(function(j){"
"if(!j)return;"
"isJev=(j.mode==='decide');"
"mbadge.textContent=isJev?'Decision model':'';"
"var em=$('empty');if(em)em.innerHTML=emptyHint();"
"}).catch(function(){});"
"}"
"function loadAll(){loadHealth();loadLibrary();loadSettings();}"
"function switchModel(path){"
"if(busyLoad||!path||path===activePath)return;"
"cancelPrefill();pfLast='';"
"if(ctrl){ctrl.abort();ctrl=null;}"
"busyLoad=true;msel.disabled=true;go.disabled=true;mbadge.textContent='Loading model...';setSt('Loading model...');"
"fetch('/v1/models/load',{method:'POST',headers:hdrs(true),body:JSON.stringify({model:path,save:$('saveDef').checked})}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('401 Unauthorized');}"
"if(!r.ok)return r.text().then(function(x){var m='HTTP '+r.status;try{var ej=JSON.parse(x);if(ej.error&&ej.error.message)m=ej.error.message;}catch(e){}throw new Error(m);});"
"return r.json();"
"}).then(function(j){"
"activePath=path;modelId=(j&&(j.model||j.id))||modelId;isJev=!!(j&&j.jev);"
"mbadge.textContent=isJev?'Decision model':'';"
"if(j&&j.capabilities)applyCaps(j.capabilities);"
"clearChat();loadLibrary();loadSettings();setSt('Idle');"
"}).catch(function(e){"
"msel.value=activePath;mbadge.textContent=isJev?'Decision model':'';setSt(e.message||'Switch failed');"
"}).finally(function(){busyLoad=false;msel.disabled=false;go.disabled=false;});"
"}"
"function renderInline(t){"
"var p=t.split('`'),o='';"
"for(var i=0;i<p.length;i++){"
"if(i%2){o+='<code>'+esc(p[i])+'</code>';continue;}"
"var s=esc(p[i]);"
"s=s.replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^\\s<>\"'\\)]+)\\)/g,\"<a href='$2' target='_blank' rel='noopener noreferrer'>$1</a>\");"
"s=s.replace(/\\*\\*\\*([^\\*\\n]+)\\*\\*\\*/g,'<strong><em>$1</em></strong>');"
"s=s.replace(/\\*\\*([^\\*\\n]+)\\*\\*/g,'<strong>$1</strong>');"
"s=s.replace(/\\*([^\\*\\n]+)\\*/g,'<em>$1</em>');"
"s=s.replace(/~~([^~\\n]+)~~/g,'<s>$1</s>');"
"o+=s;"
"}"
"return o;"
"}"
"function splitTblRow(ln){"
"var t=ln.trim();"
"if(t.charAt(0)==='|')t=t.slice(1);"
"if(t.length&&t.charAt(t.length-1)==='|')t=t.slice(0,-1);"
"var c=t.split('|');for(var i=0;i<c.length;i++)c[i]=c[i].trim();"
"return c;"
"}"
"function isTblSep(ln){"
"if(ln.indexOf('|')===-1)return false;"
"var c=splitTblRow(ln);if(!c.length)return false;"
"for(var i=0;i<c.length;i++)if(!/^:?-{3,}:?$/.test(c[i]))return false;"
"return true;"
"}"
"function renderMdBlock(txt){"
"var ls=txt.replace(/\\r\\n/g,'\\n').replace(/\\r/g,'\\n').split('\\n'),o='',i=0;"
"while(i<ls.length){"
"var ln=ls[i];"
"if(!ln.trim()){i++;continue;}"
"if(/^\\s*([-*_])(?:\\s*\\1){2,}\\s*$/.test(ln)){o+='<hr>';i++;continue;}"
"var hm=/^(#{1,4})\\s+(.+)$/.exec(ln);"
"if(hm){var lv=hm[1].length;o+='<h'+lv+'>'+renderInline(hm[2].trim())+'</h'+lv+'>';i++;continue;}"
"if(ln.indexOf('|')!==-1&&i+1<ls.length&&isTblSep(ls[i+1])){"
"var hd=splitTblRow(ln),sp=splitTblRow(ls[i+1]),al=[];"
"for(var a=0;a<sp.length;a++){var sc=sp[a];al.push(sc.charAt(0)===':'&&sc.charAt(sc.length-1)===':'?'center':(sc.charAt(sc.length-1)===':'?'right':'left'));}"
"o+=\"<div class='tw'><table><thead><tr>\";"
"for(var h=0;h<hd.length;h++)o+=\"<th style='text-align:\"+(al[h]||'left')+\"'>\"+renderInline(hd[h])+'</th>';"
"o+='</tr></thead><tbody>';i+=2;"
"while(i<ls.length&&ls[i].trim()&&ls[i].indexOf('|')!==-1){"
"var rw=splitTblRow(ls[i]);o+='<tr>';"
"for(var c=0;c<hd.length;c++)o+=\"<td style='text-align:\"+(al[c]||'left')+\"'>\"+renderInline(rw[c]||'')+'</td>';"
"o+='</tr>';i++;}"
"o+='</tbody></table></div>';continue;}"
"if(/^>\\s?/.test(ln)){"
"var bq=[];while(i<ls.length&&/^>\\s?/.test(ls[i])){bq.push(renderInline(ls[i].replace(/^>\\s?/,'')));i++;}"
"o+='<blockquote>'+bq.join('<br>')+'</blockquote>';continue;}"
"if(/^\\s*[-*+]\\s+/.test(ln)){"
"o+='<ul>';while(i<ls.length&&/^\\s*[-*+]\\s+/.test(ls[i])){o+='<li>'+renderInline(ls[i].replace(/^\\s*[-*+]\\s+/,''))+'</li>';i++;}"
"o+='</ul>';continue;}"
"if(/^\\s*\\d+\\.\\s+/.test(ln)){"
"o+='<ol>';while(i<ls.length&&/^\\s*\\d+\\.\\s+/.test(ls[i])){o+='<li>'+renderInline(ls[i].replace(/^\\s*\\d+\\.\\s+/,''))+'</li>';i++;}"
"o+='</ol>';continue;}"
"var pl=[];"
"while(i<ls.length&&ls[i].trim()&&!/^\\s*([-*_])(?:\\s*\\1){2,}\\s*$/.test(ls[i])&&!/^(#{1,4})\\s+/.test(ls[i])&&!/^>\\s?/.test(ls[i])&&!/^\\s*[-*+]\\s+/.test(ls[i])&&!/^\\s*\\d+\\.\\s+/.test(ls[i])&&!(ls[i].indexOf('|')!==-1&&i+1<ls.length&&isTblSep(ls[i+1]))){"
"pl.push(renderInline(ls[i]));i++;}"
"if(pl.length)o+='<p>'+pl.join('<br>')+'</p>';"
"}"
"return o;"
"}"
"function renderTextHtml(raw){"
"var parts=raw.split('```'),h='';"
"for(var i=0;i<parts.length;i++){"
"if(i%2===0){if(parts[i])h+=renderMdBlock(parts[i]);}"
"else{var b=parts[i],nl=b.indexOf('\\n'),lg='',code=b;"
"if(nl!==-1){lg=b.slice(0,nl).trim();code=b.slice(nl+1);}"
"h+=\"<div class='cb'><div class='ch'><span>\"+esc(lg||'code')+\"</span><button type='button' class='cp'>Copy</button></div><pre><code>\"+esc(code)+'</code></pre></div>';"
"}}"
"return h;"
"}"
"function renderText(el,raw){el.innerHTML=renderTextHtml(raw);}"
"function safeStreamCut(txt,from){"
"if(txt.length-from<700)return from;"
"var lim=txt.length-500,pos=from,inFence=false,lastSafe=from;"
"while(pos<lim){"
"var fi=txt.indexOf('```',pos);"
"if(fi!==-1&&fi<lim){"
"if(!inFence){var bn=txt.lastIndexOf('\\n\\n',fi);if(bn>=pos)lastSafe=bn+2;}"
"inFence=!inFence;pos=fi+3;"
"if(!inFence){var eol=txt.indexOf('\\n',pos);if(eol!==-1&&eol<lim){lastSafe=eol+1;pos=eol+1;}}"
"}else{"
"if(!inFence){var bn2=txt.lastIndexOf('\\n\\n',lim);if(bn2>=pos)lastSafe=bn2+2;}"
"break;"
"}"
"}"
"return lastSafe;"
"}"
"function renderToolCards(box,tcs){"
"if(!box)return;box.innerHTML='';"
"if(!Array.isArray(tcs)||!tcs.length)return;"
"for(var i=0;i<tcs.length;i++){"
"var tc=tcs[i];if(!tc)continue;"
"var fn=tc.function||tc,nm=fn.name||'tool',rawA=(typeof fn.arguments==='string')?fn.arguments:(fn.arguments?JSON.stringify(fn.arguments):'{}'),fmtA=rawA;"
"try{fmtA=JSON.stringify(JSON.parse(rawA),null,2);}catch(e){}"
"var d=document.createElement('div');d.className='tcc';"
"var hd=document.createElement('div');hd.className='tch';"
"var b=document.createElement('b');b.textContent='Tool: '+nm;hd.appendChild(b);"
"if(tc.id){var sm=document.createElement('small');sm.textContent=tc.id;hd.appendChild(sm);}"
"var pr=document.createElement('pre');pr.textContent=fmtA;"
"d.appendChild(hd);d.appendChild(pr);box.appendChild(d);"
"}"
"}"
"function splitThink(txt){"
"var think='',ans='',i=0;"
"while(i<txt.length){"
"var a=txt.indexOf('<think>',i);"
"if(a===-1){ans+=txt.slice(i);break;}"
"ans+=txt.slice(i,a);"
"var b=txt.indexOf('</think>',a+7);"
"if(b===-1){think+=txt.slice(a+7);break;}"
"think+=txt.slice(a+7,b);i=b+8;"
"}"
"return {t:think,a:ans};"
"}"
"function attachAct(d,role,idx){"
"if(!d||typeof idx!=='number'||idx<0)return;"
"d.dataset.idx=String(idx);"
"var rl=d.querySelector('.role');if(!rl||rl.querySelector('.mact'))return;"
"var ab=document.createElement('button');ab.type='button';ab.className='mact';"
"ab.setAttribute('data-act',role==='user'?'edit':'regen');"
"ab.textContent=role==='user'?'Edit':'Regenerate';"
"var spk=rl.querySelector('.spk');if(spk)rl.insertBefore(ab,spk);else rl.appendChild(ab);"
"}"
"function addMsg(role,text,imgs,idx){"
"var em=$('empty');if(em)em.remove();"
"var d=document.createElement('div');d.className='msg '+(role==='user'?'u':'a');"
"var rl=document.createElement('div');rl.className='role';"
"var rn=document.createElement('span');rn.textContent=role==='user'?'You':'Assistant';rl.appendChild(rn);"
"if(role==='assistant'&&canSpeak()){var sb=document.createElement('button');sb.type='button';sb.className='spk';sb.textContent='Speak';rl.appendChild(sb);}"
"d.appendChild(rl);"
"if(typeof idx==='number')attachAct(d,role,idx);"
"if(role==='user'){"
"if(imgs&&imgs.length){var mg=document.createElement('div');mg.className='mimgs';for(var i=0;i<imgs.length;i++){var im=document.createElement('img');im.src=imgs[i];im.alt='Attached image';mg.appendChild(im);}d.appendChild(mg);}"
"if(text){var b=document.createElement('div');b.className='body';b.textContent=text;d.appendChild(b);}"
"}"
"log.appendChild(d);log.scrollTop=log.scrollHeight;return d;"
"}"
"function truncateFrom(idx){"
"if(typeof idx!=='number'||idx<0)return;"
"msgs.splice(idx);"
"var cards=log.querySelectorAll('.msg');"
"for(var i=cards.length-1;i>=0;i--){"
"var ci=parseInt(cards[i].dataset.idx,10);"
"if(isNaN(ci)||ci>=idx)cards[i].remove();"
"}"
"if(!msgs.length)log.innerHTML=\"<div id='empty'>\"+emptyHint()+'</div>';"
"}"
"function clearChat(){"
"cancelPrefill();pfLast='';"
"if(ctrl){ctrl.abort();ctrl=null;}"
"clearMediaState();"
"curSessId='';curSessTitle='';sname.value='';syncSessUi();"
"msgs=[];log.innerHTML=\"<div id='empty'>\"+emptyHint()+'</div>';"
"resetMet();setSt('Idle');go.textContent='Send';"
"}"
"function renderLoaded(arr){"
"log.innerHTML='';msgs=[];"
"if(!Array.isArray(arr)||!arr.length){log.innerHTML=\"<div id='empty'>\"+emptyHint()+'</div>';return;}"
"for(var i=0;i<arr.length;i++){"
"var m=arr[i];if(!m)continue;"
"var r=m.role==='assistant'?'assistant':'user';"
"if(typeof m.content==='string'||(r==='assistant'&&Array.isArray(m.tool_calls)&&m.tool_calls.length)){"
"var mc=(typeof m.content==='string')?m.content:'';"
"var mobj={role:r,content:mc};if(r==='assistant'&&Array.isArray(m.tool_calls)&&m.tool_calls.length)mobj.tool_calls=m.tool_calls;"
"msgs.push(mobj);"
"var mi=msgs.length-1;"
"if(r==='user'){addMsg('user',mc,null,mi);}"
"else{var card=addMsg('assistant','',null,mi),sp2=splitThink(mc);"
"if(sp2.t.trim()){var rk=document.createElement('details');rk.className='rk';var rks=document.createElement('summary');rks.textContent='Thinking';var rkp=document.createElement('pre');rkp.textContent=sp2.t.trim();rk.appendChild(rks);rk.appendChild(rkp);card.appendChild(rk);}"
"var bd=document.createElement('div');bd.className='body';renderText(bd,sp2.a);card.appendChild(bd);"
"if(mobj.tool_calls){var tcb=document.createElement('div');renderToolCards(tcb,mobj.tool_calls);card.appendChild(tcb);}}"
"}else if(Array.isArray(m.content)&&r==='user'){"
"var tx='',ims=[];"
"for(var k=0;k<m.content.length;k++){var p=m.content[k];if(p&&p.type==='text'&&p.text)tx+=(tx?'\\n':'')+p.text;else if(p&&p.type==='image_url'&&p.image_url&&p.image_url.url)ims.push(p.image_url.url);}"
"msgs.push({role:'user',content:m.content});addMsg('user',tx,ims,msgs.length-1);"
"}"
"}"
"log.scrollTop=log.scrollHeight;"
"}";
static const char WEBUI_SCRIPT_B[] =
"function runTurn(){"
"if(busyLoad||ctrl||isJev||!msgs.length)return;"
"cancelPrefill();pfLast='';"
"var card=addMsg('assistant','');"
"var rk=document.createElement('details');rk.className='rk';rk.style.display='none';"
"var rks=document.createElement('summary');rks.textContent='Thinking';var rkp=document.createElement('pre');rk.appendChild(rks);rk.appendChild(rkp);card.appendChild(rk);"
"var bd=document.createElement('div');bd.className='body';card.appendChild(bd);"
"var tcBox=document.createElement('div');card.appendChild(tcBox);"
"var payload={messages:[],stream:true};"
"var sp=$('sys').value.trim();if(sp)payload.messages.push({role:'system',content:sp});"
"for(var i=0;i<msgs.length;i++)payload.messages.push(msgs[i]);"
"var tv=parseFloat($('temp').value);if(!isNaN(tv))payload.temperature=tv;"
"var mv=parseInt($('maxt').value,10);if(!isNaN(mv)&&mv>0)payload.max_tokens=mv;"
"if(modelId&&modelId!=='unknown')payload.model=modelId;"
"ctrl=new AbortController();go.textContent='Stop';setSt('Waiting...');"
"resetMet();"
"var t0=performance.now(),tf=-1,tok=0,rawR='',rawC='',buf='',tim=null,tcs=[];"
"var bdDone=document.createElement('div'),bdTail=document.createElement('div');"
"bd.appendChild(bdDone);bd.appendChild(bdTail);"
"var doneLen=0,lastRt='',lastAns='',lastTcLen=0,dirty=false,rafId=0,lastPaint=0,autoScroll=true;"
"function onLogScroll(){autoScroll=(log.scrollHeight-log.scrollTop-log.clientHeight)<80;}"
"log.addEventListener('scroll',onLogScroll,{passive:true});"
"function updMet(){"
"var now=performance.now();"
"if(tf>=0){mf.textContent=Math.round(tf)+' ms';var dt=(now-(t0+tf))/1000;if(dt>0.02&&tok>0)ms.textContent=(tok/dt).toFixed(1)+' tok/s';}"
"mt.textContent=String(tok);"
"}"
"function paintNow(isFinal){"
"dirty=false;lastPaint=performance.now();"
"var sp2=splitThink(rawC),rt=(rawR+(sp2.t?(rawR?'\\n':'')+sp2.t:'')).trim();"
"if(rt&&rt!==lastRt){rk.style.display='block';rkp.textContent=rt;lastRt=rt;}"
"if(isFinal){"
"renderText(bd,sp2.a);lastAns=sp2.a;"
"}else if(sp2.a!==lastAns){"
"var cut=safeStreamCut(sp2.a,doneLen);"
"if(cut>doneLen){bdDone.insertAdjacentHTML('beforeend',renderTextHtml(sp2.a.slice(doneLen,cut)));doneLen=cut;}"
"bdTail.innerHTML=renderTextHtml(sp2.a.slice(doneLen));"
"lastAns=sp2.a;"
"}"
"if(tcs.length&&tcs.length!==lastTcLen){renderToolCards(tcBox,tcs);lastTcLen=tcs.length;}"
"else if(isFinal&&tcs.length){renderToolCards(tcBox,tcs);lastTcLen=tcs.length;}"
"updMet();"
"if(autoScroll)log.scrollTop=log.scrollHeight;"
"}"
"function tickPaint(){"
"rafId=0;"
"if(!dirty)return;"
"if(performance.now()-lastPaint<42){rafId=requestAnimationFrame(tickPaint);return;}"
"paintNow(false);"
"}"
"function schedulePaint(){"
"dirty=true;"
"if(!rafId)rafId=requestAnimationFrame(tickPaint);"
"}"
"function stopPaint(){"
"if(rafId){cancelAnimationFrame(rafId);rafId=0;}"
"log.removeEventListener('scroll',onLogScroll);"
"}"
"fetch('/v1/chat/completions',{method:'POST',headers:hdrs(true),body:JSON.stringify(payload),signal:ctrl.signal})"
".then(function(r){"
"if(r.status===401){needAuth();throw new Error('401 Unauthorized: enter API key and click Connect');}"
"if(!r.ok)return r.text().then(function(x){var m='HTTP '+r.status;try{var ej=JSON.parse(x);if(ej.error&&ej.error.message)m=ej.error.message;}catch(e){}throw new Error(m);});"
"var rd=r.body.getReader(),dec=new TextDecoder();"
"function pump(){"
"return rd.read().then(function(res){"
"if(res.done)return;"
"buf+=dec.decode(res.value,{stream:true});"
"var lines=buf.split('\\n');buf=lines.pop();"
"for(var i=0;i<lines.length;i++){"
"var ln=lines[i].trim();if(ln.indexOf('data:')!==0)continue;"
"var data=ln.slice(5).trim();if(!data||data==='[DONE]')continue;"
"try{var j=JSON.parse(data);"
"if(j.timings){tim=j.timings;applyTim(tim);}"
"var ch=j.choices&&j.choices[0],dl=ch&&ch.delta;"
"if(dl){"
"if(dl.reasoning_content){if(tf<0)tf=performance.now()-t0;rawR+=dl.reasoning_content;tok++;setSt('Thinking...');}"
"if(dl.content){if(tf<0)tf=performance.now()-t0;rawC+=dl.content;tok++;setSt('Generating...');}"
"if(Array.isArray(dl.tool_calls)){"
"if(tf<0)tf=performance.now()-t0;"
"for(var ti=0;ti<dl.tool_calls.length;ti++){"
"var dtc=dl.tool_calls[ti],idx=(typeof dtc.index==='number'&&dtc.index>=0)?dtc.index:tcs.length;"
"if(!tcs[idx])tcs[idx]={id:'',type:'function',function:{name:'',arguments:''}};"
"if(dtc.id)tcs[idx].id=dtc.id;"
"if(dtc.function&&dtc.function.name)tcs[idx].function.name+=dtc.function.name;"
"if(dtc.function&&dtc.function.arguments)tcs[idx].function.arguments+=dtc.function.arguments;"
"}"
"lastTcLen=-1;setSt('Calling tool...');}"
"}"
"}catch(e){}"
"}"
"schedulePaint();return pump();"
"});"
"}"
"return pump();"
"}).then(function(){"
"stopPaint();paintNow(true);"
"var sp2=splitThink(rawC);"
"if(tim){"
"if(typeof tim.completion_tokens==='number')tok=tim.completion_tokens;"
"if(typeof tim.decode_tok_per_s==='number'&&tim.decode_tok_per_s>0)ms.textContent=tim.decode_tok_per_s.toFixed(1)+' tok/s';"
"if(typeof tim.first_answer_s==='number'&&tim.first_answer_s>=0)mf.textContent=Math.round(tim.first_answer_s*1000)+' ms';"
"applyTim(tim);"
"}"
"updMet();if(sp2.a||tcs.length){var am={role:'assistant',content:sp2.a||''};if(tcs.length)am.tool_calls=tcs;msgs.push(am);attachAct(card,'assistant',msgs.length-1);}setSt('Idle');"
"}).catch(function(e){"
"stopPaint();paintNow(true);"
"if(e&&e.name==='AbortError'){setSt('Stopped');var sp2=splitThink(rawC);if(sp2.a){msgs.push({role:'assistant',content:sp2.a});attachAct(card,'assistant',msgs.length-1);}}"
"else{var er=document.createElement('div');er.className='err';er.textContent=e.message||String(e);card.appendChild(er);setSt('Error');}"
"}).finally(function(){stopPaint();ctrl=null;go.textContent='Send';});"
"}"
"function send(){"
"if(busyLoad)return;"
"if(ctrl){ctrl.abort();return;}"
"if(isJev){setSt('Select a chat model above to chat');return;}"
"cancelPrefill();pfLast='';"
"var txt=inp.value.trim(),curImgs=pendImgs.slice();if(!txt&&!curImgs.length)return;"
"if(curImgs.length&&!caps.vision){setSt('Active model has no vision encoder — switch to a vision model');return;}"
"inp.value='';pendImgs=[];renderImgBar();"
"var uContent=txt;"
"if(curImgs.length){uContent=[];for(var ci=0;ci<curImgs.length;ci++)uContent.push({type:'image_url',image_url:{url:curImgs[ci]}});if(txt)uContent.push({type:'text',text:txt});}"
"msgs.push({role:'user',content:uContent});addMsg('user',txt,curImgs,msgs.length-1);"
"runTurn();"
"}"
"function regenAt(idx){"
"if(ctrl||busyLoad||isJev||idx<0)return;"
"truncateFrom(idx);"
"if(msgs.length&&msgs[msgs.length-1].role==='user')runTurn();"
"}"
"function editAt(idx){"
"if(ctrl||busyLoad||isJev||idx<0||idx>=msgs.length)return;"
"var m=msgs[idx];if(!m||m.role!=='user')return;"
"var tx='';"
"if(typeof m.content==='string')tx=m.content;"
"else if(Array.isArray(m.content)){for(var k=0;k<m.content.length;k++)if(m.content[k]&&m.content[k].type==='text'&&m.content[k].text)tx+=(tx?'\\n':'')+m.content[k].text;}"
"truncateFrom(idx);inp.value=tx;inp.focus();"
"}"
"function togglePrefs(open){"
"var show=(typeof open==='boolean')?open:prefs.hidden;"
"if(show&&!sess.hidden)toggleSess(false);"
"if(show&&!addm.hidden)toggleAdd(false);"
"prefs.hidden=!show;tbtn.setAttribute('aria-expanded',show?'true':'false');"
"if(show)cfgSt.textContent='';"
"}"
"function toggleSess(open){"
"var show=(typeof open==='boolean')?open:sess.hidden;"
"if(show&&!prefs.hidden)togglePrefs(false);"
"if(show&&!addm.hidden)toggleAdd(false);"
"sess.hidden=!show;sbtn.setAttribute('aria-expanded',show?'true':'false');"
"if(show){setPanelSt(sessSt,'',false);loadSessions();}"
"}"
"function parseErr(r){return r.text().then(function(x){var m='HTTP '+r.status;try{var ej=JSON.parse(x);if(ej.error&&ej.error.message)m=ej.error.message;else if(typeof ej.error==='string')m=ej.error;}catch(e){}throw new Error(m);});}"
"function loadSessions(){"
"return fetch('/v1/sessions',{headers:hdrs(false)}).then(function(r){"
"if(r.status===401){needAuth();return null;}"
"if(!r.ok)return null;"
"return r.json();"
"}).then(function(j){"
"if(!j||!Array.isArray(j.sessions)||!j.sessions.length){slist.innerHTML=\"<div class='sempty'>No saved sessions yet.</div>\";return;}"
"slist.innerHTML='';"
"for(var i=0;i<j.sessions.length;i++){"
"var it=j.sessions[i],row=document.createElement('div');row.className='sitem';"
"var meta=document.createElement('div');meta.className='smeta';"
"var b=document.createElement('b');b.textContent=it.title||it.id;"
"var sm=document.createElement('small');sm.textContent=(it.model||'unknown')+' \\u00b7 '+(it.tokens||0)+' tokens';"
"meta.appendChild(b);meta.appendChild(sm);row.appendChild(meta);"
"var act=document.createElement('div');act.className='sact';"
"var rb=document.createElement('button');rb.type='button';rb.className='pri';rb.textContent='Resume';rb.setAttribute('data-load',it.id);"
"var db=document.createElement('button');db.type='button';db.textContent='Delete';db.setAttribute('data-del',it.id);"
"act.appendChild(rb);act.appendChild(db);row.appendChild(act);slist.appendChild(row);"
"}"
"}).catch(function(){});"
"}"
"function saveSession(asUpdate){"
"if(ctrl||busyLoad)return;"
"var ttl=sname.value.trim();"
"if(!ttl&&asUpdate&&curSessTitle)ttl=curSessTitle;"
"if(!ttl){for(var i=0;i<msgs.length;i++){if(msgs[i].role!=='user')continue;if(typeof msgs[i].content==='string'&&msgs[i].content){ttl=msgs[i].content.trim().slice(0,48);break;}if(Array.isArray(msgs[i].content)){for(var k=0;k<msgs[i].content.length;k++)if(msgs[i].content[k].type==='text'&&msgs[i].content[k].text){ttl=msgs[i].content[k].text.trim().slice(0,48);break;}if(ttl)break;}}}"
"var body={title:ttl||'Untitled session',messages:msgs};"
"if(asUpdate&&curSessId)body.id=curSessId;"
"setPanelSt(sessSt,asUpdate?'Updating...':'Saving...',false);"
"fetch('/v1/sessions/save',{method:'POST',headers:hdrs(true),body:JSON.stringify(body)}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.json();"
"}).then(function(j){"
"if(j&&j.id){curSessId=j.id;curSessTitle=j.title||body.title;sname.value=curSessTitle;syncSessUi();}"
"setPanelSt(sessSt,(asUpdate?'Updated':'Saved')+' ('+(j.tokens||0)+' tokens)',false);setSt((asUpdate?'Updated':'Saved')+' session ('+(j.tokens||0)+' tokens)');loadSessions();"
"}).catch(function(e){setPanelSt(sessSt,e.message||'Save failed',true);});"
"}"
"function loadSession(id){"
"if(ctrl||busyLoad||!id)return;"
"cancelPrefill();pfLast='';setPanelSt(sessSt,'Loading...',false);"
"fetch('/v1/sessions/load',{method:'POST',headers:hdrs(true),body:JSON.stringify({id:id})}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.json();"
"}).then(function(j){"
"curSessId=(j&&j.id)||id;curSessTitle=(j&&j.title)||'';sname.value=curSessTitle;syncSessUi();"
"renderLoaded(j.messages||[]);toggleSess(false);"
"var msTxt=(typeof j.resume_ms==='number')?j.resume_ms.toFixed(1):'0';"
"setSt('Resumed '+(j.tokens||0)+' tokens in '+msTxt+' ms');"
"}).catch(function(e){setPanelSt(sessSt,e.message||'Resume failed',true);});"
"}"
"function deleteSession(id){"
"if(!id)return;"
"setPanelSt(sessSt,'Deleting...',false);"
"fetch('/v1/sessions/delete',{method:'POST',headers:hdrs(true),body:JSON.stringify({id:id})}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.json();"
"}).then(function(){if(id===curSessId){curSessId='';curSessTitle='';sname.value='';syncSessUi();}setPanelSt(sessSt,'Deleted',false);loadSessions();}).catch(function(e){setPanelSt(sessSt,e.message||'Delete failed',true);});"
"}"
"prefs.addEventListener('click',function(e){"
"var b=e.target.closest('.opt');if(!b)return;"
"var box=b.closest('[data-grp]');if(!box)return;"
"var grp=box.getAttribute('data-grp'),val=b.getAttribute('data-val');"
"setSeg(grp,val);"
"var body={save:$('saveDef').checked};body[grp]=val;"
"if(grp==='pc_mode')body.apply_hardware=true;"
"postSettings(body);"
"});"
"if(draftSel)draftSel.addEventListener('change',function(){postSettings({draft_model:draftSel.value,save:$('saveDef').checked});});"
"if(soloOn)soloOn.addEventListener('change',function(){postSettings({solospec:soloOn.checked,save:$('saveDef').checked});});"
"$('applyCfg').addEventListener('click',function(){"
"var body={style:curCfg.style,thinking:curCfg.thinking,length:curCfg.length,pc_mode:curCfg.pc_mode,system:$('sys').value,save:$('saveDef').checked,apply_hardware:(curCfg.pc_mode!==lastPcMode)};"
"if(draftSel&&draftSel.value!==curDraft)body.draft_model=draftSel.value;"
"if($('advBox').open){"
"var adv={};"
"var tv=parseFloat($('temp').value);if(!isNaN(tv))adv.temperature=tv;"
"var pv=parseFloat($('topp').value);if(!isNaN(pv))adv.top_p=pv;"
"var kv=parseInt($('topk').value,10);if(!isNaN(kv))adv.top_k=kv;"
"var rv=parseFloat($('repp').value);if(!isNaN(rv))adv.presence_penalty=rv;"
"var mv=parseInt($('maxt').value,10);if(!isNaN(mv)&&mv>0)adv.max_tokens=mv;"
"body.advanced=adv;"
"}"
"postSettings(body);"
"});"
"tbtn.addEventListener('click',function(){togglePrefs();});"
"$('pclose').addEventListener('click',function(){togglePrefs(false);});"
"sbtn.addEventListener('click',function(){toggleSess();});"
"$('sclose').addEventListener('click',function(){toggleSess(false);});"
"$('ssave').addEventListener('click',function(){saveSession(false);});"
"if(supd)supd.addEventListener('click',function(){saveSession(true);});"
"slist.addEventListener('click',function(e){"
"var b=e.target.closest('button');if(!b)return;"
"var lid=b.getAttribute('data-load');if(lid){loadSession(lid);return;}"
"var did=b.getAttribute('data-del');if(did){deleteSession(did);}"
"});"
"msel.addEventListener('change',function(){switchModel(msel.value);});"
"log.addEventListener('click',function(e){"
"var b=e.target;if(!b||!b.classList)return;"
"if(b.classList.contains('mact')){var mc2=b.closest('.msg'),ci=mc2?parseInt(mc2.dataset.idx,10):-1;if(!isNaN(ci)&&ci>=0){var act=b.getAttribute('data-act');if(act==='edit')editAt(ci);else if(act==='regen')regenAt(ci);}return;}"
"if(b.classList.contains('spk')){speakMsg(b);return;}"
"if(!b.classList.contains('cp'))return;"
"var pre=b.closest('.cb')&&b.closest('.cb').querySelector('code');"
"if(pre&&navigator.clipboard)navigator.clipboard.writeText(pre.textContent).then(function(){b.textContent='Copied';});"
"});"
"go.addEventListener('click',send);"
"$('clr').addEventListener('click',clearChat);"
"$('kbtn').addEventListener('click',function(){apiKey=keyEl.value.trim();loadAll();});"
"keyEl.addEventListener('keydown',function(e){if(e.key==='Enter'){apiKey=keyEl.value.trim();loadAll();}});"
"inp.addEventListener('input',function(){"
"cancelPrefill();"
"var v=inp.value.trim();"
"if(!ctrl&&!busyLoad&&!isJev&&!pendImgs.length&&v.length>=48&&v!==pfLast){"
"pfTimer=setTimeout(function(){"
"pfTimer=null;if(ctrl||busyLoad||isJev)return;"
"var cur=inp.value.trim();if(cur.length<48||cur===pfLast)return;"
"pfLast=cur;var pm=[];var sp=$('sys').value.trim();if(sp)pm.push({role:'system',content:sp});"
"for(var i=0;i<msgs.length;i++)pm.push(msgs[i]);"
"pm.push({role:'user',content:cur});"
"pfCtrl=new AbortController();"
"fetch('/v1/chat/prefill',{method:'POST',headers:hdrs(true),body:JSON.stringify({messages:pm}),signal:pfCtrl.signal}).catch(function(){}).finally(function(){pfCtrl=null;});"
"},450);"
"}"
"});"
"inp.addEventListener('blur',function(){if(pfTimer){clearTimeout(pfTimer);pfTimer=null;}});"
"inp.addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send();}});"
"document.addEventListener('keydown',function(e){"
"if(e.key==='Escape'){if(ctrl)ctrl.abort();else if(!addm.hidden)toggleAdd(false);else if(!sess.hidden)toggleSess(false);else if(!prefs.hidden)togglePrefs(false);}"
"if((e.ctrlKey||e.metaKey)&&(e.key==='k'||e.key==='K')){e.preventDefault();clearChat();}"
"});";
static const char WEBUI_SCRIPT_C[] =
"var addm=$('addm'),abtn=$('abtn'),addSt=$('addSt'),cdir=$('cdir'),cquant=$('cquant'),cgo=$('cgo'),cact=$('cact'),prepo=$('prepo'),pgo=$('pgo');"
"var destDir=$('destDir'),destFree=$('destFree'),pfileRow=$('pfileRow'),pfile=$('pfile');"
"var impProg=$('impProg'),pgTitle=$('pgTitle'),pgPct=$('pgPct'),pgFill=$('pgFill'),pgMeta=$('pgMeta'),pgStop=$('pgStop');"
"var curQuant='q4',busyImp=false,destDirDirty=false,browsedRepo='',impCtrl=null;"
"function resetVariants(){browsedRepo='';pfileRow.hidden=true;pfile.innerHTML='';pgo.textContent='Download';}"
"function pad2(n){return n<10?'0'+n:String(n);}"
"function fmtEta(s,short){"
"if(typeof s!=='number'||!isFinite(s)||s<0)return '';"
"var n=Math.ceil(s);"
"if(n<60)return short?(n+'s'):(n+'s left');"
"if(n<3600){var m=Math.floor(n/60),r=n%60;return short?(m+'m'):(m+'m '+pad2(r)+'s left');}"
"var h=Math.floor(n/3600),m2=Math.floor((n%3600)/60);"
"return short?(h+'h'+pad2(m2)+'m'):(h+'h '+pad2(m2)+'m left');"
"}"
"function showProg(title,pct,meta,btnTxt){"
"impProg.hidden=false;"
"if(title)pgTitle.textContent=title;"
"if(typeof pct==='number'&&isFinite(pct)&&pct>=0){"
"var p=Math.max(0,Math.min(100,pct));"
"pgPct.textContent=p.toFixed(1)+'%';pgFill.style.width=p.toFixed(1)+'%';"
"}else{pgPct.textContent='...';pgFill.style.width='0%';}"
"if(meta!==undefined)pgMeta.textContent=meta;"
"if(btnTxt)abtn.textContent=btnTxt;"
"}"
"function hideProg(){impProg.hidden=true;abtn.textContent='+ Add';}"
"function applyProgEvent(ev){"
"var stg=ev.stage||'';var p=(typeof ev.pct==='number'&&isFinite(ev.pct))?ev.pct:-1;"
"var eta=fmtEta(ev.eta_s,false),etaS=fmtEta(ev.eta_s,true);"
"if(stg==='download'){"
"var ttl='Downloading '+(ev.file||'model');"
"var parts=[];"
"if(typeof ev.done_gb==='number'){"
"if(typeof ev.total_gb==='number'&&ev.total_gb>0)parts.push(ev.done_gb.toFixed(2)+' / '+ev.total_gb.toFixed(2)+' GB');"
"else parts.push(ev.done_gb.toFixed(2)+' GB');"
"}"
"if(typeof ev.mbps==='number'&&ev.mbps>0.01)parts.push(ev.mbps.toFixed(2)+' MB/s');"
"if(eta)parts.push(eta);"
"var bt=(p>=0?Math.round(p)+'%':'...')+(etaS?' \\u00b7 '+etaS:'');"
"showProg(ttl,p,parts.join(' \\u00b7 ')||'Downloading...', '\\u2b07 '+bt);"
"}else if(stg==='convert'){"
"var ttl2='Converting to native .vklm'+(ev.file?' ('+ev.file+')':'');"
"var p2=[];"
"if(ev.detail)p2.push(ev.detail);"
"if(typeof ev.done_gb==='number'&&ev.done_gb>0)p2.push(ev.done_gb.toFixed(2)+' GB written');"
"if(eta)p2.push(eta);"
"var bt2=(p>=0?Math.round(p)+'%':'...')+(etaS?' \\u00b7 '+etaS:'');"
"showProg(ttl2,p,p2.join(' \\u00b7 ')||'Quantizing weights...', '\\u2699 '+bt2);"
"}else{"
"showProg(ev.detail||'Working...',p,ev.file||'', '\\u2699 ...');"
"}"
"}"
"function toggleAdd(open){"
"var show=(typeof open==='boolean')?open:addm.hidden;"
"if(show&&!prefs.hidden)togglePrefs(false);"
"if(show&&!sess.hidden)toggleSess(false);"
"addm.hidden=!show;abtn.setAttribute('aria-expanded',show?'true':'false');"
"if(show&&!busyImp){setPanelSt(addSt,'',false);cact.innerHTML='';}"
"}"
"function showSwitchBtn(path,label){"
"cact.innerHTML='';if(!path)return;"
"var b=document.createElement('button');b.type='button';b.className='pri';b.textContent='Switch to '+(label||'model');"
"b.addEventListener('click',function(){toggleAdd(false);switchModel(path);});"
"cact.appendChild(b);"
"}"
"function runImportStream(url,payload){"
"impCtrl=new AbortController();"
"return fetch(url,{method:'POST',headers:hdrs(true),body:JSON.stringify(payload),signal:impCtrl.signal}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"var ct=(r.headers.get('content-type')||'').toLowerCase();"
"if(ct.indexOf('text/event-stream')<0){if(!r.ok)return parseErr(r);return r.json();}"
"var rd=r.body.getReader(),dec=new TextDecoder(),buf='',finalObj=null;"
"function pump(){"
"return rd.read().then(function(res){"
"if(res.value)buf+=dec.decode(res.value,{stream:!res.done});"
"var lines=buf.split('\\n');buf=res.done?'':lines.pop();"
"for(var i=0;i<lines.length;i++){"
"var ln=lines[i].trim();"
"if(!ln||ln.indexOf('data:')!==0)continue;"
"var raw=ln.slice(5).trim();"
"if(raw==='[DONE]')continue;"
"var ev=null;try{ev=JSON.parse(raw);}catch(e){continue;}"
"if(ev&&ev.type==='progress')applyProgEvent(ev);"
"else if(ev)finalObj=ev;"
"}"
"if(res.done){"
"if(!finalObj)throw new Error('Connection closed before completion');"
"if(finalObj.error)throw new Error(typeof finalObj.error==='string'?finalObj.error:(finalObj.error.message||'Import failed'));"
"return finalObj;"
"}"
"return pump();"
"});"
"}"
"return pump();"
"});"
"}"
"function cancelImport(){"
"if(!busyImp)return;"
"pgStop.disabled=true;pgMeta.textContent='Cancelling...';"
"fetch('/v1/models/cancel',{method:'POST',headers:hdrs(true)}).catch(function(){});"
"if(impCtrl){try{impCtrl.abort();}catch(e){}}"
"}"
"function doConvert(){"
"if(busyImp||busyLoad)return;"
"var dir=cdir.value.trim();if(!dir){setPanelSt(addSt,'Enter a local HuggingFace folder or .gguf file path',true);cdir.focus();return;}"
"busyImp=true;cgo.disabled=true;pgo.disabled=true;pgStop.disabled=false;cact.innerHTML='';"
"setPanelSt(addSt,'Converting...',false);showProg('Converting to native .vklm',0,'Preparing...','\\u2699 0%');"
"runImportStream('/v1/models/convert',{src_dir:dir,quant:curQuant,dest_dir:destDir.value.trim(),stream:true}).then(function(j){"
"var lbl=(j&&(j.model||j.path))||'model';"
"var sz=(j&&typeof j.size_gb==='number'&&j.size_gb>0)?' ('+j.size_gb.toFixed(2)+' GB)':'';"
"setPanelSt(addSt,'Converted '+lbl+sz,false);setSt('Converted '+lbl);loadLibrary();"
"if(j&&j.path)showSwitchBtn(j.path,lbl);"
"}).catch(function(e){"
"var msg=(e&&e.name==='AbortError')?'Cancelled.':(e.message||'Conversion failed');"
"setPanelSt(addSt,msg,true);"
"}).finally(function(){busyImp=false;impCtrl=null;cgo.disabled=false;pgo.disabled=false;pgStop.disabled=false;hideProg();});"
"}"
"function doPull(){"
"if(busyImp||busyLoad)return;"
"var repo=prepo.value.trim();if(!repo){setPanelSt(addSt,'Enter a HuggingFace repository',true);prepo.focus();return;}"
"var selFile=(!pfileRow.hidden&&browsedRepo===repo&&pfile.value)?pfile.value:'';"
"busyImp=true;cgo.disabled=true;pgo.disabled=true;pgStop.disabled=false;cact.innerHTML='';"
"var isSt=selFile.indexOf('__safetensors__:')===0;"
"setPanelSt(addSt,selFile?'Starting download...':'Checking HuggingFace repo...',false);"
"if(selFile)showProg('Downloading '+(isSt?repo:selFile),0,'Connecting to HuggingFace...','\\u2b07 0%');"
"runImportStream('/v1/models/pull',{repo:repo,file:selFile,dest_dir:destDir.value.trim(),stream:true}).then(function(j){"
"if(j&&j.needs_selection&&Array.isArray(j.files)){"
"pfile.innerHTML='';"
"for(var i=0;i<j.files.length;i++){"
"var f=j.files[i],o=document.createElement('option');"
"o.value=f.name;"
"o.textContent=(f.label||(f.name+(typeof f.size_gb==='number'&&f.size_gb>0?' ('+f.size_gb.toFixed(2)+' GB)':'')))+(f.recommended?' \\u2605 Recommended':'');"
"if(f.recommended||(j.recommended&&f.name===j.recommended))o.selected=true;"
"pfile.appendChild(o);"
"}"
"var stPick=j.files.length>0&&String(j.files[0].name||'').indexOf('__safetensors__:')===0;"
"browsedRepo=repo;pfileRow.hidden=false;pgo.textContent=stPick?'Download & Convert':'Download Selected';"
"if(j.dest_dir&&!destDirDirty)destDir.value=j.dest_dir;"
"if(typeof j.dest_free_gb==='number'&&j.dest_free_gb>=0)destFree.textContent=j.dest_free_gb.toFixed(1)+' GB free';"
"setPanelSt(addSt,stPick?'Safetensors repo \\u2014 pick target .vklm precision and click Download & Convert':('Found '+j.files.length+' variants \\u2014 pick one and click Download Selected'),false);"
"return;"
"}"
"resetVariants();"
"var lbl=(j&&(j.model||j.path))||repo;"
"var sz=(j&&typeof j.size_gb==='number'&&j.size_gb>0)?' ('+j.size_gb.toFixed(2)+' GB)':'';"
"var note=(j&&j.converted)?' (converted to native .vklm)':'';"
"setPanelSt(addSt,'Ready: '+lbl+sz+note,false);setSt('Downloaded '+lbl);loadLibrary();"
"if(j&&j.path)showSwitchBtn(j.path,lbl);"
"}).catch(function(e){"
"var msg=(e&&e.name==='AbortError')?'Cancelled.':(e.message||'Download failed');"
"setPanelSt(addSt,msg,true);"
"}).finally(function(){busyImp=false;impCtrl=null;cgo.disabled=false;pgo.disabled=false;pgStop.disabled=false;hideProg();});"
"}"
"abtn.addEventListener('click',function(){toggleAdd();});"
"$('aclose').addEventListener('click',function(){toggleAdd(false);});"
"pgStop.addEventListener('click',cancelImport);"
"destDir.addEventListener('input',function(){destDirDirty=true;destFree.textContent='';});"
"prepo.addEventListener('input',function(){if(prepo.value.trim()!==browsedRepo)resetVariants();});"
"cquant.addEventListener('click',function(e){"
"var b=e.target.closest('.opt');if(!b)return;"
"curQuant=b.getAttribute('data-q')||'q4';"
"var bs=cquant.querySelectorAll('.opt');"
"for(var i=0;i<bs.length;i++)bs[i].classList.toggle('on',bs[i]===b);"
"});"
"$('ppills').addEventListener('click',function(e){"
"var b=e.target.closest('.pill');if(!b)return;"
"prepo.value=b.getAttribute('data-repo')||'';resetVariants();prepo.focus();"
"});"
"cgo.addEventListener('click',doConvert);"
"pgo.addEventListener('click',doPull);"
"cdir.addEventListener('keydown',function(e){if(e.key==='Enter')doConvert();});"
"prepo.addEventListener('keydown',function(e){if(e.key==='Enter')doPull();});";
static const char WEBUI_SCRIPT_D[] =
"var imgBar=$('imgBar'),imgIn=$('imgIn'),imgBtn=$('imgBtn'),micBtn=$('micBtn');"
"var caps={vision:false,asr:false,tts:false},pendImgs=[];"
"var recOn=false,recCtx=null,recStream=null,recNode=null,recChunks=[],recRate=16000;"
"var curAudio=null,curAudioUrl='',curSpkBtn=null;"
"function localVoices(){"
"if(!window.speechSynthesis||!window.speechSynthesis.getVoices)return [];"
"var vs=window.speechSynthesis.getVoices()||[],out=[];"
"for(var i=0;i<vs.length;i++)if(vs[i]&&vs[i].localService===true)out.push(vs[i]);"
"return out;"
"}"
"function canSpeak(){return !!caps.tts||!!window.speechSynthesis;}"
"function applyCaps(c){"
"if(!c)return;"
"caps.vision=!!c.vision;caps.asr=!!c.asr;caps.tts=!!c.tts;"
"imgBtn.hidden=isJev||!caps.vision;"
"micBtn.hidden=isJev||!caps.asr;"
"if(!caps.vision&&pendImgs.length){pendImgs=[];renderImgBar();}"
"}"
"function renderImgBar(){"
"imgBar.innerHTML='';"
"if(!pendImgs.length){imgBar.hidden=true;return;}"
"imgBar.hidden=false;"
"for(var i=0;i<pendImgs.length;i++){"
"(function(idx){"
"var d=document.createElement('div');d.className='ith';"
"var im=document.createElement('img');im.src=pendImgs[idx];im.alt='Pending image';"
"var x=document.createElement('button');x.type='button';x.textContent='x';x.title='Remove image';"
"x.addEventListener('click',function(){pendImgs.splice(idx,1);renderImgBar();});"
"d.appendChild(im);d.appendChild(x);imgBar.appendChild(d);"
"})(i);"
"}"
"}"
"function addImageFile(file){"
"if(!file||!file.type||file.type.indexOf('image/')!==0)return;"
"if(!caps.vision){setSt('Active model has no vision encoder \\u2014 switch to a vision model');return;}"
"if(pendImgs.length>=8){setSt('At most 8 images per message');return;}"
"var rd=new FileReader();"
"rd.onload=function(){"
"var im=new Image();"
"im.onload=function(){"
"var w=im.naturalWidth||im.width,h=im.naturalHeight||im.height,mx=1280;"
"if(w>mx||h>mx){var sc=mx/Math.max(w,h);w=Math.max(1,Math.round(w*sc));h=Math.max(1,Math.round(h*sc));}"
"var cv=document.createElement('canvas');cv.width=w;cv.height=h;"
"var ctx=cv.getContext('2d');ctx.fillStyle='#ffffff';ctx.fillRect(0,0,w,h);ctx.drawImage(im,0,0,w,h);"
"var url=cv.toDataURL('image/jpeg',0.88);"
"if(pendImgs.length<8){pendImgs.push(url);renderImgBar();}"
"};"
"im.onerror=function(){setSt('Could not decode image');};"
"im.src=String(rd.result||'');"
"};"
"rd.readAsDataURL(file);"
"}"
"function stopSpeak(){"
"if(curAudio){try{curAudio.pause();}catch(e){}curAudio=null;}"
"if(curAudioUrl){try{URL.revokeObjectURL(curAudioUrl);}catch(e){}curAudioUrl='';}"
"if(window.speechSynthesis){try{window.speechSynthesis.cancel();}catch(e){}}"
"if(curSpkBtn){curSpkBtn.textContent='Speak';curSpkBtn.classList.remove('on');curSpkBtn=null;}"
"}"
"function speakMsg(btn){"
"if(curSpkBtn===btn){stopSpeak();return;}"
"stopSpeak();"
"var card=btn.closest('.msg'),bd=card&&card.querySelector('.body');"
"var txt=bd?(bd.innerText||bd.textContent||'').trim():'';"
"if(!txt)return;"
"curSpkBtn=btn;btn.textContent='Stop';btn.classList.add('on');"
"if(caps.tts){"
"setSt('Synthesizing speech...');"
"fetch('/v1/audio/speech',{method:'POST',headers:hdrs(true),body:JSON.stringify({input:txt})}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.blob();"
"}).then(function(blob){"
"if(curSpkBtn!==btn)return;"
"curAudioUrl=URL.createObjectURL(blob);"
"curAudio=new Audio(curAudioUrl);"
"curAudio.onended=function(){stopSpeak();setSt('Idle');};"
"curAudio.onerror=function(){stopSpeak();setSt('Audio playback failed');};"
"setSt('Speaking...');curAudio.play().catch(function(){stopSpeak();});"
"}).catch(function(e){stopSpeak();setSt(e.message||'Speech failed');});"
"return;"
"}"
"var lv=localVoices();"
"if(!lv.length){stopSpeak();setSt('No local TTS model (.vklm) or offline OS voice available');return;}"
"var u=new SpeechSynthesisUtterance(txt);u.voice=lv[0];"
"u.onend=function(){stopSpeak();};u.onerror=function(){stopSpeak();};"
"window.speechSynthesis.speak(u);"
"}"
"function encodeWav16k(chunks,inRate){"
"var total=0;for(var i=0;i<chunks.length;i++)total+=chunks[i].length;"
"var pcm=new Float32Array(total),off=0;"
"for(var j=0;j<chunks.length;j++){pcm.set(chunks[j],off);off+=chunks[j].length;}"
"var ratio=inRate/16000,outN=Math.max(1,Math.floor(total/ratio));"
"var buf=new ArrayBuffer(44+outN*2),dv=new DataView(buf);"
"function ws(o,s){for(var k=0;k<s.length;k++)dv.setUint8(o+k,s.charCodeAt(k));}"
"ws(0,'RIFF');dv.setUint32(4,36+outN*2,true);ws(8,'WAVE');ws(12,'fmt ');"
"dv.setUint32(16,16,true);dv.setUint16(20,1,true);dv.setUint16(22,1,true);"
"dv.setUint32(24,16000,true);dv.setUint32(28,32000,true);dv.setUint16(32,2,true);dv.setUint16(34,16,true);"
"ws(36,'data');dv.setUint32(40,outN*2,true);"
"for(var n=0;n<outN;n++){"
"var pos=n*ratio,i0=Math.floor(pos),i1=Math.min(total-1,i0+1),f=pos-i0;"
"var v=(pcm[i0]||0)*(1-f)+(pcm[i1]||0)*f;"
"v=Math.max(-1,Math.min(1,v));dv.setInt16(44+n*2,v<0?v*32768:v*32767,true);"
"}"
"return new Blob([buf],{type:'audio/wav'});"
"}"
"var recPoll=null,recBusy=false,recBase='',recSpoke=false,recQuiet=0;"
"function releaseMic(){"
"if(recPoll){clearInterval(recPoll);recPoll=null;}recBusy=false;"
"if(recNode){try{recNode.disconnect();}catch(e){}recNode=null;}"
"if(recStream){var ts=recStream.getTracks();for(var i=0;i<ts.length;i++)ts[i].stop();recStream=null;}"
"if(recCtx){try{recCtx.close();}catch(e){}recCtx=null;}"
"recOn=false;micBtn.classList.remove('rec');micBtn.textContent='Mic';"
"}"
"function finishMic(){"
"var ch=recChunks,sr=recRate,base=recBase;recChunks=[];releaseMic();"
"if(!ch.length){setSt('Idle');return;}"
"var wav=encodeWav16k(ch,sr);setSt('Transcribing...');"
"var h={};h['Content-Type']='audio/wav';if(apiKey)h['Authorization']='Bearer '+apiKey;"
"fetch('/v1/audio/transcriptions',{method:'POST',headers:h,body:wav}).then(function(r){"
"if(r.status===401){needAuth();throw new Error('Unauthorized');}"
"if(!r.ok)return parseErr(r);"
"return r.json();"
"}).then(function(j){"
"var t=(j&&(j.text||''))||'';t=t.trim();"
"if(t){inp.value=(base?base+' ':'')+t;inp.focus();}"
"setSt(j&&j.language?('Transcribed ('+j.language+')'):'Idle');"
"}).catch(function(e){setSt(e.message||'Transcription failed');});"
"}"
"function toggleMic(){"
"if(recOn){finishMic();return;}"
"if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){setSt('Microphone unavailable in this browser');return;}"
"navigator.mediaDevices.getUserMedia({audio:true}).then(function(stream){"
"var AC=window.AudioContext||window.webkitAudioContext;"
"recStream=stream;recCtx=new AC();recRate=recCtx.sampleRate||16000;recChunks=[];"
"recBase=inp.value.trim();recSpoke=false;recQuiet=0;recBusy=false;"
"var src=recCtx.createMediaStreamSource(stream);"
"recNode=recCtx.createScriptProcessor(4096,1,1);"
"recNode.onaudioprocess=function(ev){if(!recOn)return;var d=new Float32Array(ev.inputBuffer.getChannelData(0));recChunks.push(d);"
"var s=0;for(var i=0;i<d.length;i++)s+=d[i]*d[i];var rms=Math.sqrt(s/d.length);"
"if(rms>0.015){recSpoke=true;recQuiet=0;}else if(recSpoke){recQuiet+=d.length/recRate;}"
"};"
"src.connect(recNode);recNode.connect(recCtx.destination);"
"recOn=true;micBtn.classList.add('rec');micBtn.textContent='Stop';setSt('Listening...');"
"recPoll=setInterval(function(){"
"if(!recOn||recBusy||!recChunks.length)return;"
"var snap=recChunks.slice();recBusy=true;"
"var wav=encodeWav16k(snap,recRate);var h={'Content-Type':'audio/wav'};if(apiKey)h['Authorization']='Bearer '+apiKey;"
"fetch('/v1/audio/transcriptions?partial=1',{method:'POST',headers:h,body:wav}).then(function(r){return r.ok?r.json():null;}).then(function(j){"
"recBusy=false;if(!recOn||!j)return;"
"var t=(j.text||'').trim();if(t){inp.value=(recBase?recBase+' ':'')+t;}"
"if(recSpoke&&((j.eou!==undefined&&j.eou>=0.65&&recQuiet>=0.6)||recQuiet>=2.5)){finishMic();}"
"}).catch(function(){recBusy=false;});"
"},1200);"
"}).catch(function(){releaseMic();setSt('Microphone permission denied');});"
"}"
"function clearMediaState(){pendImgs=[];renderImgBar();stopSpeak();if(recOn){recChunks=[];releaseMic();}}"
"imgBtn.addEventListener('click',function(){imgIn.value='';imgIn.click();});"
"imgIn.addEventListener('change',function(){var fs=imgIn.files||[];for(var i=0;i<fs.length;i++)addImageFile(fs[i]);});"
"micBtn.addEventListener('click',toggleMic);"
"inp.addEventListener('paste',function(e){"
"var it=(e.clipboardData&&e.clipboardData.items)||[];"
"for(var i=0;i<it.length;i++)if(it[i].type&&it[i].type.indexOf('image/')===0){e.preventDefault();addImageFile(it[i].getAsFile());}"
"});"
"document.body.addEventListener('dragover',function(e){if(e.dataTransfer&&e.dataTransfer.types&&e.dataTransfer.types.indexOf('Files')>=0){e.preventDefault();document.body.classList.add('drop');}});"
"document.body.addEventListener('dragleave',function(e){if(e.target===document.body)document.body.classList.remove('drop');});"
"document.body.addEventListener('drop',function(e){"
"document.body.classList.remove('drop');"
"var fs=(e.dataTransfer&&e.dataTransfer.files)||[];"
"var any=false;for(var i=0;i<fs.length;i++)if(fs[i].type&&fs[i].type.indexOf('image/')===0){any=true;addImageFile(fs[i]);}"
"if(any)e.preventDefault();"
"});"
"localVoices();"
"loadAll();"
"})();</script></body></html>";
static int respond_webui(sock_t s) {
    static const char h[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/html; charset=utf-8\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n";
    char hdr[512];
    size_t blen1 = sizeof(WEBUI_HTML) - 1, blen1b = sizeof(WEBUI_HTML_B) - 1;
    size_t blen2 = sizeof(WEBUI_SCRIPT_A) - 1, blen3 = sizeof(WEBUI_SCRIPT_B) - 1;
    size_t blen4 = sizeof(WEBUI_SCRIPT_C) - 1, blen5 = sizeof(WEBUI_SCRIPT_D) - 1;
    size_t blen = blen1 + blen1b + blen2 + blen3 + blen4 + blen5;
    int k = snprintf(hdr, sizeof hdr, h, blen);
    if (k < 0 || (size_t)k >= sizeof hdr) return -1;
    size_t total = (size_t)k + blen;
    char *all = (char *)malloc(total);
    if (!all) return -1;
    char *p = all;
    memcpy(p, hdr, (size_t)k); p += k;
    memcpy(p, WEBUI_HTML, blen1); p += blen1;
    memcpy(p, WEBUI_HTML_B, blen1b); p += blen1b;
    memcpy(p, WEBUI_SCRIPT_A, blen2); p += blen2;
    memcpy(p, WEBUI_SCRIPT_B, blen3); p += blen3;
    memcpy(p, WEBUI_SCRIPT_C, blen4); p += blen4;
    memcpy(p, WEBUI_SCRIPT_D, blen5);
    int rc = send_all(s, all, total);
    free(all);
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
#define MAX_REQUEST_IMAGES 16
#define MAX_IMAGE_B64_BYTES ((size_t)32u * 1024u * 1024u)

static const char *extract_data_url_b64(const char *url, char *err, size_t en) {
    if (!url || !url[0]) { snprintf(err, en, "image URL is empty"); return NULL; }
    if (ci_prefix(url, "http://") || ci_prefix(url, "https://")) {
        snprintf(err, en, "remote image URLs are not fetched (offline server): pass a data:image/...;base64,... URL");
        return NULL;
    }
    if (!ci_prefix(url, "data:image/")) {
        snprintf(err, en, "image URL must be a base64 data:image/...;base64,... URL");
        return NULL;
    }
    const char *semi = strstr(url, ";base64,");
    if (!semi) {
        snprintf(err, en, "image data URL must use ;base64, encoding");
        return NULL;
    }
    const char *b64 = semi + 8;
    size_t n = strlen(b64);
    if (!n) { snprintf(err, en, "empty base64 image data"); return NULL; }
    if (n > MAX_IMAGE_B64_BYTES) { snprintf(err, en, "image exceeds 32 MB base64 limit"); return NULL; }
    return b64;
}

static void parts_add_text(cJSON *parts, const char *s) {
    if (!parts || !s || !s[0]) return;
    cJSON *o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "type", "text");
    cJSON_AddStringToObject(o, "text", s);
    cJSON_AddItemToArray(parts, o);
}

static void parts_add_image(cJSON *parts, const char *b64) {
    cJSON *o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "type", "image");
    cJSON_AddStringToObject(o, "b64", b64);
    cJSON_AddItemToArray(parts, o);
}

/* text of a "content" field: a string, or an array of {"type": "text", "text"} parts; -1 if it has something else (pictures) */
static int content_text(const cJSON *c, Buf *out) {
    if (cJSON_IsString(c)) { buf_str(out, c->valuestring); return out->failed ? -2 : 0; }
    if (cJSON_IsArray(c)) {
        for (const cJSON *p = c->child; p; p = p->next) {
            const char *t = jstr(p, "type");
            if (cJSON_IsString(p)) { buf_str(out, p->valuestring); continue; }
            if (t && (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text"))) { const char *x = jstr(p, "text"); if (x) buf_str(out, x); }
            else if (t && (!strcmp(t, "image_url") || !strcmp(t, "image") || !strcmp(t, "input_image"))) return -1;
        }
    }
    return out->failed ? -2 : 0;
}

/* Like content_text, but when allow_images != 0 normalizes OpenAI image_url/input_image and base64 image
   blocks into an ordered *out_parts array of {"type":"text","text":...} and {"type":"image","b64":...}. */
static int content_parts(const cJSON *c, int allow_images, Buf *out, cJSON **out_parts, int *img_count, char *err, size_t en) {
    *out_parts = NULL;
    if (cJSON_IsString(c)) {
        buf_str(out, c->valuestring);
        if (out->failed) { snprintf(err, en, "message allocation failed"); return -1; }
        return 0;
    }
    if (!cJSON_IsArray(c)) return 0;
    cJSON *parts = NULL;
    for (const cJSON *p = c->child; p; p = p->next) {
        if (cJSON_IsString(p)) {
            buf_str(out, p->valuestring);
            if (parts) parts_add_text(parts, p->valuestring);
            continue;
        }
        const char *t = jstr(p, "type");
        if (t && (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text"))) {
            const char *x = jstr(p, "text");
            if (x) {
                buf_str(out, x);
                if (parts) parts_add_text(parts, x);
            }
        } else if (t && (!strcmp(t, "image_url") || !strcmp(t, "input_image") || !strcmp(t, "image"))) {
            if (!allow_images) {
                cJSON_Delete(parts);
                snprintf(err, en, "pictures are only supported in user messages");
                return -1;
            }
            if (*img_count >= MAX_REQUEST_IMAGES) {
                cJSON_Delete(parts);
                snprintf(err, en, "too many images in one request (max %d)", MAX_REQUEST_IMAGES);
                return -1;
            }
            const char *b64 = NULL;
            if (!strcmp(t, "image_url")) {
                const cJSON *iu = cJSON_GetObjectItemCaseSensitive(p, "image_url");
                const char *url = cJSON_IsString(iu) ? iu->valuestring : jstr(iu, "url");
                b64 = extract_data_url_b64(url, err, en);
            } else if (!strcmp(t, "input_image")) {
                const cJSON *iu = cJSON_GetObjectItemCaseSensitive(p, "image_url");
                const char *url = cJSON_IsString(iu) ? iu->valuestring : jstr(iu, "url");
                if (!url) url = jstr(p, "url");
                b64 = extract_data_url_b64(url, err, en);
            } else {
                const cJSON *src = cJSON_GetObjectItemCaseSensitive(p, "source");
                const char *st = jstr(src, "type");
                if (st && !strcmp(st, "base64")) {
                    const char *d = jstr(src, "data");
                    size_t dn = d ? strlen(d) : 0;
                    if (!dn) snprintf(err, en, "empty base64 image data");
                    else if (dn > MAX_IMAGE_B64_BYTES) snprintf(err, en, "image exceeds 32 MB base64 limit");
                    else b64 = d;
                } else if (st && !strcmp(st, "url")) {
                    snprintf(err, en, "remote image URLs are not fetched (offline server): pass a base64 image source");
                } else {
                    b64 = extract_data_url_b64(jstr(p, "url"), err, en);
                }
            }
            if (!b64) { cJSON_Delete(parts); return -1; }
            if (!parts) {
                parts = cJSON_CreateArray();
                if (out->n) parts_add_text(parts, out->s);
            }
            parts_add_image(parts, b64);
            (*img_count)++;
        }
    }
    if (out->failed) {
        cJSON_Delete(parts);
        snprintf(err, en, "message allocation failed");
        return -1;
    }
    *out_parts = parts;
    return 0;
}

static void add_msg_parts(ChatRequest *rq, const char *role, const char *content, cJSON *parts, cJSON *calls, const char *call_id) {
    cJSON *m = cJSON_CreateObject();
    cJSON_AddStringToObject(m, "role", role);
    cJSON_AddStringToObject(m, "content", content ? content : "");
    if (parts && cJSON_GetArraySize(parts)) cJSON_AddItemToObject(m, "parts", parts); else cJSON_Delete(parts);
    if (calls && cJSON_GetArraySize(calls)) cJSON_AddItemToObject(m, "tool_calls", calls); else cJSON_Delete(calls);
    if (call_id) cJSON_AddStringToObject(m, "tool_call_id", call_id);
    cJSON_AddItemToArray(rq->messages, m);
}
static void add_msg(ChatRequest *rq, const char *role, const char *content, cJSON *calls, const char *call_id) {
    add_msg_parts(rq, role, content, NULL, calls, call_id);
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
static int parse_tool_choice(const cJSON *tcho, int anthropic, ChatRequest *rq, char *err, size_t en) {
    rq->tool_choice = 0;
    rq->tool_choice_name[0] = 0;
    if (!tcho || cJSON_IsNull(tcho)) return 0;
    if (cJSON_IsString(tcho)) {
        const char *s = tcho->valuestring;
        if (!strcmp(s, "auto")) { rq->tool_choice = 0; return 0; }
        if (!strcmp(s, "none")) { rq->tool_choice = -1; return 0; }
        if (!strcmp(s, "required") || !strcmp(s, "any")) { rq->tool_choice = 1; return 0; }
        snprintf(err, en, "unsupported tool_choice '%s'", s);
        return -1;
    }
    if (cJSON_IsObject(tcho)) {
        const char *ty = jstr(tcho, "type");
        if (ty && !strcmp(ty, "auto")) { rq->tool_choice = 0; return 0; }
        if (ty && !strcmp(ty, "none")) { rq->tool_choice = -1; return 0; }
        if (ty && (!strcmp(ty, "required") || !strcmp(ty, "any"))) { rq->tool_choice = 1; return 0; }
        const char *nm = NULL;
        if (ty && !strcmp(ty, "tool")) nm = jstr(tcho, "name");
        else if (!ty || !strcmp(ty, "function")) {
            const cJSON *fn = cJSON_GetObjectItemCaseSensitive(tcho, "function");
            nm = fn ? jstr(fn, "name") : jstr(tcho, "name");
        }
        if (nm && nm[0]) {
            rq->tool_choice = 2;
            snprintf(rq->tool_choice_name, sizeof rq->tool_choice_name, "%s", nm);
            return 0;
        }
        snprintf(err, en, "%s tool_choice object must specify type 'auto', 'none', '%s', or a tool name",
            anthropic ? "Anthropic" : "OpenAI", anthropic ? "any" : "required");
        return -1;
    }
    snprintf(err, en, "tool_choice must be a string or object");
    return -1;
}
static int apply_tool_choice(ChatRequest *rq, char *err, size_t en) {
    if (rq->tool_choice <= 0) return 0;
    if (!rq->tools || !cJSON_GetArraySize(rq->tools)) {
        snprintf(err, en, "tool_choice requires at least one tool in 'tools'");
        return -1;
    }
    if (rq->tool_choice == 2) {
        cJSON *matched = NULL;
        for (const cJSON *t = rq->tools->child; t; t = t->next) {
            const char *nm = jstr(t, "name");
            if (nm && !strcmp(nm, rq->tool_choice_name)) {
                matched = cJSON_Duplicate(t, 1);
                break;
            }
        }
        if (!matched) {
            snprintf(err, en, "tool_choice refers to unknown tool '%s'", rq->tool_choice_name);
            return -1;
        }
        cJSON *one = cJSON_CreateArray();
        cJSON_AddItemToArray(one, matched);
        cJSON_Delete(rq->tools);
        rq->tools = one;
    }
    return 0;
}

static int parse_openai(const cJSON *j, ChatRequest *rq, char *err, size_t en) {
    init_rq(rq);
    const char *rf = jstr(cJSON_GetObjectItemCaseSensitive(j, "response_format"), "type");
    rq->observe_json = rf && (!strcmp(rf, "json_object") || !strcmp(rf, "json_schema"));
    const cJSON *ms = cJSON_GetObjectItemCaseSensitive(j, "messages");
    if (!cJSON_IsArray(ms) || !cJSON_GetArraySize(ms)) { snprintf(err, en, "'messages' must be a non-empty array"); return -1; }
    int img_count = 0;
    for (const cJSON *m = ms->child; m; m = m->next) {
        const char *role = jstr(m, "role");
        if (!role) { snprintf(err, en, "a message has no 'role'"); return -1; }
        Buf t = {0}; cJSON *parts = NULL;
        int allow_img = !strcmp(role, "user");
        if (content_parts(cJSON_GetObjectItemCaseSensitive(m, "content"), allow_img, &t, &parts, &img_count, err, en)) {
            free(t.s); cJSON_Delete(parts); return -1;
        }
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
            free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); snprintf(err, en, "unknown message role '%s'", role); return -1;
        }
        add_msg_parts(rq, !strcmp(role, "function") ? "tool" : role, t.s, parts, calls, jstr(m, "tool_call_id"));
        free(t.s);
    }
    const cJSON *ts = cJSON_GetObjectItemCaseSensitive(j, "tools"), *tcho = cJSON_GetObjectItemCaseSensitive(j, "tool_choice");
    if (parse_tool_choice(tcho, 0, rq, err, en)) return -1;
    if (cJSON_IsArray(ts) && cJSON_GetArraySize(ts) && rq->tool_choice != -1) {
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
    if (apply_tool_choice(rq, err, en)) return -1;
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
        if (t.failed) { free(t.s); snprintf(err,en,"system text allocation failed"); return -1; }
        if (t.n) add_msg(rq, "system", t.s, NULL, NULL);
        free(t.s);
    }
    int img_count = 0;
    for (const cJSON *m = ms->child; m; m = m->next) {
        const char *role = jstr(m, "role");
        const cJSON *c = cJSON_GetObjectItemCaseSensitive(m, "content");
        if (!role || (strcmp(role, "user") && strcmp(role, "assistant"))) { snprintf(err, en, "message roles must be 'user' or 'assistant'"); return -1; }
        if (cJSON_IsString(c)) { add_msg(rq, role, c->valuestring, NULL, NULL); continue; }
        if (!cJSON_IsArray(c)) { snprintf(err, en, "a message has no content"); return -1; }
        Buf t = {0}; cJSON *parts = NULL; cJSON *calls = cJSON_CreateArray();
        cJSON *results = cJSON_CreateArray();
        for (const cJSON *b = c->child; b; b = b->next) {
            const char *ty = jstr(b, "type");
            if (!ty) continue;
            if (!strcmp(ty, "text")) {
                const char *x = jstr(b, "text");
                if (x) { buf_str(&t, x); if (parts) parts_add_text(parts, x); }
            } else if (!strcmp(ty, "tool_use")) {
                cJSON *o = cJSON_CreateObject();
                cJSON_AddStringToObject(o, "id", jstr(b, "id") ? jstr(b, "id") : ""); cJSON_AddStringToObject(o, "name", jstr(b, "name") ? jstr(b, "name") : "");
                const cJSON *in = cJSON_GetObjectItemCaseSensitive(b, "input");
                char *p = in ? cJSON_PrintUnformatted(in) : NULL;
                cJSON_AddStringToObject(o, "arguments", p ? p : "{}"); free(p);
                cJSON_AddItemToArray(calls, o);
            } else if (!strcmp(ty, "tool_result")) {
                Buf r = {0};
                if (content_text(cJSON_GetObjectItemCaseSensitive(b, "content"), &r)) {
                    free(r.s); free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); cJSON_Delete(results);
                    snprintf(err,en,"%s",r.failed?"tool result allocation failed":"pictures in tool results are not supported by this server"); return -1;
                }
                cJSON *o = cJSON_CreateObject();
                cJSON_AddStringToObject(o, "id", jstr(b, "tool_use_id") ? jstr(b, "tool_use_id") : "");
                cJSON_AddStringToObject(o, "content", r.s ? r.s : "");
                cJSON_AddItemToArray(results, o); free(r.s);
            } else if (!strcmp(ty, "image")) {
                if (strcmp(role, "user")) {
                    free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); cJSON_Delete(results);
                    snprintf(err, en, "pictures are only supported in user messages"); return -1;
                }
                if (img_count >= MAX_REQUEST_IMAGES) {
                    free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); cJSON_Delete(results);
                    snprintf(err, en, "too many images in one request (max %d)", MAX_REQUEST_IMAGES); return -1;
                }
                const cJSON *src = cJSON_GetObjectItemCaseSensitive(b, "source");
                const char *st = jstr(src, "type");
                const char *b64 = NULL;
                if (st && !strcmp(st, "base64")) {
                    const char *d = jstr(src, "data");
                    size_t dn = d ? strlen(d) : 0;
                    if (!dn) snprintf(err, en, "empty base64 image data");
                    else if (dn > MAX_IMAGE_B64_BYTES) snprintf(err, en, "image exceeds 32 MB base64 limit");
                    else b64 = d;
                } else if (st && !strcmp(st, "url")) {
                    snprintf(err, en, "remote image URLs are not fetched (offline server): pass a base64 image source");
                } else {
                    snprintf(err, en, "Anthropic image block requires source.type='base64' and source.data");
                }
                if (!b64) { free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); cJSON_Delete(results); return -1; }
                if (!parts) {
                    parts = cJSON_CreateArray();
                    if (t.n) parts_add_text(parts, t.s);
                }
                parts_add_image(parts, b64);
                img_count++;
            }
        }
        if (t.failed || !results) { free(t.s); cJSON_Delete(parts); cJSON_Delete(calls); cJSON_Delete(results); snprintf(err,en,"message allocation failed"); return -1; }
        for (const cJSON *r = results->child; r; r = r->next) add_msg(rq, "tool", jstr(r, "content"), NULL, jstr(r, "id"));
        if (t.n || parts || !cJSON_GetArraySize(results) || cJSON_GetArraySize(calls)) add_msg_parts(rq, role, t.s, parts, calls, NULL);
        else { cJSON_Delete(parts); cJSON_Delete(calls); }
        cJSON_Delete(results); free(t.s);
    }
    const cJSON *ts = cJSON_GetObjectItemCaseSensitive(j, "tools"), *tcho = cJSON_GetObjectItemCaseSensitive(j, "tool_choice");
    if (parse_tool_choice(tcho, 1, rq, err, en)) return -1;
    if (cJSON_IsArray(ts) && cJSON_GetArraySize(ts) && rq->tool_choice != -1) {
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
    if (apply_tool_choice(rq, err, en)) return -1;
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
    if (b.failed) o->dead=1;
    else write_raw(o, b.s, b.n);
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
static void latency_number(cJSON *o, const char *key, double value, int known) {
    if (known) cJSON_AddNumberToObject(o, key, value);
    else cJSON_AddNullToObject(o, key);
}
static void latency_json(cJSON *timings, const AutoLatencyTurn *lat) {
    if (!lat->lookup) return;
    cJSON *h = cJSON_AddObjectToObject(timings, "latency_history");
    if (!h) return;
    cJSON_AddStringToObject(h, "schema", "vkllm.latency/v1");
    cJSON_AddStringToObject(h, "lookup", request_history_status(lat->lookup));
    cJSON_AddStringToObject(h, "observation", request_history_status(lat->outcome));
    cJSON_AddNumberToObject(h, "fresh_tokens", lat->processed);
    cJSON_AddNumberToObject(h, "cached_tokens", lat->cached);
    cJSON_AddNumberToObject(h, "restored_rows", lat->restored);
    cJSON_AddNumberToObject(h, "committed_tokens", lat->committed);
    cJSON_AddStringToObject(h, "readiness_origin", "engine_entry_excluding_history_overhead_and_queue");
    cJSON *items = cJSON_AddObjectToObject(h, "stages");
    if (!items) return;
    for (int i = OBS_FRESH; i < OBS_METRICS; ++i) {
        const AutoLatencyStage *a = &lat->stage[i];
        cJSON *j = cJSON_AddObjectToObject(items, request_history_metric((AutoLatencyMetric)i));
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
    cJSON_AddNumberToObject(t, "spec_drafted", r->spec_drafted);
    cJSON_AddNumberToObject(t, "spec_accepted", r->spec_accepted);
    cJSON_AddNumberToObject(t, "spec_rounds", r->spec_rounds);
    cJSON_AddNumberToObject(t, "spec_kind", r->spec_kind);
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
    if (!v) { o->dead=1; cJSON_Delete(j); cJSON_Delete(d); return; }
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

/* M6.2: zero-malloc JSON string escaper + fast stack SSE delta emitters for high-tok/s streaming. */
static size_t json_escape_buf(char *dst, size_t cap, const char *src, size_t n) {
    static const char HEX[17] = "0123456789abcdef";
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            if (w + 2 > cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = (char)c;
        } else if (c == '\n') {
            if (w + 2 > cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'n';
        } else if (c == '\r') {
            if (w + 2 > cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'r';
        } else if (c == '\t') {
            if (w + 2 > cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 't';
        } else if (c < 0x20u) {
            if (w + 6 > cap) return (size_t)-1;
            dst[w++] = '\\'; dst[w++] = 'u'; dst[w++] = '0'; dst[w++] = '0';
            dst[w++] = HEX[c >> 4]; dst[w++] = HEX[c & 15u];
        } else {
            if (w + 1 > cap) return (size_t)-1;
            dst[w++] = (char)c;
        }
    }
    return w;
}
static int oa_delta_fast(Out *o, const char *field, const char *s, size_t n) {
    char esc_val[2048], esc_mod[512], pkt[4096];
    size_t ev = json_escape_buf(esc_val, sizeof esc_val, s, n);
    if (ev == (size_t)-1) return 0;
    size_t em = json_escape_buf(esc_mod, sizeof esc_mod, o->model ? o->model : "", strlen(o->model ? o->model : ""));
    if (em == (size_t)-1) return 0;
    int w = snprintf(pkt, sizeof pkt,
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                     "\"model\":\"%.*s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%.*s\"},\"finish_reason\":null}]}\n\n",
                     o->id, o->created, (int)em, esc_mod, field, (int)ev, esc_val);
    if (w <= 0 || (size_t)w >= sizeof pkt) return 0;
    stream_headers(o);
    write_raw(o, pkt, (size_t)w);
    return 1;
}
static int an_delta_fast(Out *o, const char *type, const char *key, const char *s, size_t n) {
    char esc_val[2048], pkt[3072];
    size_t ev = json_escape_buf(esc_val, sizeof esc_val, s, n);
    if (ev == (size_t)-1) return 0;
    int w = snprintf(pkt, sizeof pkt,
                     "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
                     "\"delta\":{\"type\":\"%s\",\"%s\":\"%.*s\"}}\n\n",
                     o->blocks - 1, type, key, (int)ev, esc_val);
    if (w <= 0 || (size_t)w >= sizeof pkt) return 0;
    stream_headers(o);
    write_raw(o, pkt, (size_t)w);
    return 1;
}

static void cb_text(void *u, const char *s, size_t n) {
    Out *o = (Out *)u;
    if (n && o->first_answer_s < 0) o->first_answer_s = now_sec() - o->request_start;
    if (!o->stream) { buf_add(&o->text, s, n); if (o->text.failed) o->dead=1; return; }
    if (o->anthropic) {
        an_begin(o); an_start(o, 2, NULL, NULL);
        if (!an_delta_fast(o, "text_delta", "text", s, n)) an_delta(o, "text_delta", "text", s, n);
        return;
    }
    oa_role(o);
    if (oa_delta_fast(o, "content", s, n)) return;
    cJSON *d = cJSON_CreateObject(); char *v = dup_n(s, n);
    if (!v) { o->dead=1; cJSON_Delete(d); return; }
    cJSON_AddStringToObject(d, "content", v); free(v);
    oa_chunk(o, d, NULL, NULL);
}
static void cb_reasoning(void *u, const char *s, size_t n) {
    Out *o = (Out *)u;
    if (!o->want_reasoning) return;
    if (!o->stream) { buf_add(&o->reasoning, s, n); if (o->reasoning.failed) o->dead=1; return; }
    if (o->anthropic) {
        an_begin(o); an_start(o, 1, NULL, NULL);
        if (!an_delta_fast(o, "thinking_delta", "thinking", s, n)) an_delta(o, "thinking_delta", "thinking", s, n);
        return;
    }
    oa_role(o);
    if (oa_delta_fast(o, "reasoning_content", s, n)) return;
    cJSON *d = cJSON_CreateObject(); char *v = dup_n(s, n);
    if (!v) { o->dead=1; cJSON_Delete(d); return; }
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

/* M6.2: Instant condition-variable wakeup + starvation-free SGLang-style cache-aware LPM admission.
   Non-chat requests pass depth=0; chat threads pre-hash up to LPM_DEPTH cumulative message turns
   before waiting, completely overlapped with ongoing GPU execution. */
#define LPM_DEPTH 8
#define LPM_MAX_BYPASS 3
typedef enum { ADMIT_OK, ADMIT_GONE, ADMIT_FULL, ADMIT_EXPIRED } Admission;
typedef struct Waiter {
    struct Waiter *next;
    uint64_t chain[LPM_DEPTH];
    int depth;
    int bypassed;
} Waiter;
static Waiter *g_head, *g_tail, *g_designated;
static int g_waiting, g_busy, g_handlers, g_chat_readers;
static uint64_t g_live_chain[LPM_DEPTH];
static int g_live_depth;

static int lpm_sched_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("VKLLM_SRV_LPM"); on = !(e && !strcmp(e, "0")); }
    return on;
}
static uint64_t lpm_fnv_str(uint64_t h, const char *s) {
    if (!s) return h;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        h = (h ^ (uint64_t)*p) * UINT64_C(1099511628211);
    return (h ^ 0xFFu) * UINT64_C(1099511628211);
}
static int chat_req_prefix_chain(const ChatRequest *rq, uint64_t out[LPM_DEPTH]) {
    if (!rq || !cJSON_IsArray(rq->messages)) return 0;
    uint64_t h = UINT64_C(1469598103934665603);
    int d = 0;
    for (const cJSON *m = rq->messages->child; m && d < LPM_DEPTH; m = m->next) {
        const char *role = jstr(m, "role");
        const char *content = jstr(m, "content");
        h = lpm_fnv_str(h, role ? role : "");
        h = lpm_fnv_str(h, content ? content : "");
        out[d++] = h ? h : 1;
    }
    return d;
}
static int lpm_match_score(const uint64_t *a, int na, const uint64_t *b, int nb) {
    int n = na < nb ? na : nb, k = 0;
    while (k < n && a[k] == b[k]) k++;
    return k;
}

static void unlink_waiter(Waiter *w) {  /* admission lock held; w is linked */
    Waiter *p = NULL, *q = g_head;
    while (q != w) { p = q; q = q->next; }
    if (p) p->next = w->next;
    else g_head = w->next;
    if (g_tail == w) g_tail = p;
    if (g_designated == w) { g_designated = NULL; eng_cv_wake(); }
    --g_waiting;
}
static void engine_leave_chat(const uint64_t *chain, int depth) {
    eng_lock();
    if (chain && depth >= 0) {
        if (depth > LPM_DEPTH) depth = LPM_DEPTH;
        if (depth > 0) memcpy(g_live_chain, chain, (size_t)depth * sizeof(uint64_t));
        g_live_depth = depth;
    }
    Waiter *chosen = g_head;
    if (chosen && chosen->next && g_live_depth > 0 && chosen->bypassed < LPM_MAX_BYPASS && lpm_sched_enabled()) {
        int head_score = lpm_match_score(chosen->chain, chosen->depth, g_live_chain, g_live_depth);
        int best_score = head_score;
        Waiter *best_w = chosen;
        for (Waiter *w = chosen->next; w; w = w->next) {
            int sc = lpm_match_score(w->chain, w->depth, g_live_chain, g_live_depth);
            if (sc > best_score) { best_score = sc; best_w = w; }
        }
        if (best_w != chosen) {
            for (Waiter *w = chosen; w && w != best_w; w = w->next) w->bypassed++;
            chosen = best_w;
        }
    }
    g_designated = chosen;
    g_busy = 0;
    eng_cv_wake();
    eng_unlock();
}
static void engine_leave(void) {
    engine_leave_chat(NULL, -1);
}
static int engine_try_enter(void) {
    eng_lock();
    if (!g_busy && !g_head && g_chat_readers == 0) { g_busy = 1; g_designated = NULL; eng_unlock(); return 1; }
    eng_unlock();
    return 0;
}
static Admission engine_enter_chat_parallel(sock_t s, int max_readers, double *seconds) {
    double start = now_sec();
    if (peer_failed(s)) return ADMIT_GONE;
    if (max_readers < 1) max_readers = 1;
    eng_lock();
    for (;;) {
        if (!g_busy && !g_head && g_chat_readers < max_readers) {
            ++g_chat_readers;
            break;
        }
        eng_cv_wait(g_queue_limit ? 200u : 100u);
        int expired = g_queue_limit && now_sec() - start >= FIFO_WAIT_S;
        if (expired) { eng_unlock(); return ADMIT_EXPIRED; }
        eng_unlock();
        int dead = peer_failed(s);
        eng_lock();
        if (dead) { eng_unlock(); return ADMIT_GONE; }
    }
    eng_unlock();
    if (seconds) *seconds = now_sec() - start;
    if (peer_failed(s)) {
        eng_lock(); --g_chat_readers; eng_cv_wake(); eng_unlock();
        return ADMIT_GONE;
    }
    return ADMIT_OK;
}
static void engine_leave_chat_parallel(void) {
    eng_lock();
    if (g_chat_readers > 0) --g_chat_readers;
    eng_cv_wake();
    eng_unlock();
}
static int peer_alive_cb(void *u) {
    return !peer_failed(*(const sock_t *)u);
}
static Admission engine_enter_chat(sock_t s, double *seconds, const uint64_t *chain, int depth) {
    double start = now_sec();
    if (peer_failed(s)) return ADMIT_GONE;
    Waiter w;
    memset(&w, 0, sizeof w);
    if (chain && depth > 0) {
        w.depth = depth > LPM_DEPTH ? LPM_DEPTH : depth;
        memcpy(w.chain, chain, (size_t)w.depth * sizeof(uint64_t));
    }
    eng_lock();
    if (!g_busy && !g_head && g_chat_readers == 0) { g_busy = 1; g_designated = NULL; }
    else {
        if (g_queue_limit && g_waiting >= g_queue_limit) { eng_unlock(); return ADMIT_FULL; }
        if (g_tail) g_tail->next = &w;
        else g_head = &w;
        g_tail = &w;
        ++g_waiting;
        for (;;) {
            if (!g_busy && g_chat_readers == 0 && (g_designated ? g_designated == &w : g_head == &w)) {
                unlink_waiter(&w);
                g_busy = 1;
                g_designated = NULL;
                break;
            }
            eng_cv_wait(g_queue_limit ? 200u : 100u);
            int expired = g_queue_limit && now_sec() - start >= FIFO_WAIT_S;
            if (expired) {
                unlink_waiter(&w);
                eng_unlock();
                return ADMIT_EXPIRED;
            }
            eng_unlock();
            int dead = peer_failed(s);
            eng_lock();
            if (dead) {
                unlink_waiter(&w);
                eng_unlock();
                return ADMIT_GONE;
            }
        }
    }
    eng_unlock();
    if (seconds) *seconds = now_sec() - start;
    if (peer_failed(s)) { engine_leave(); return ADMIT_GONE; }
    return ADMIT_OK;
}
static Admission engine_enter(sock_t s, double *seconds) {
    return engine_enter_chat(s, seconds, NULL, 0);
}
static int admission_error(sock_t s, Admission a, int anthropic) {
    if (a == ADMIT_GONE) return 499;  /* no write to a known dead connection */
    respond_error(s, 503, anthropic, a == ADMIT_EXPIRED ?
                  "the model queue wait expired" : "the model queue is full");
    return 503;
}
static int worker_enter(void) {
    eng_lock();
    int ok = g_handlers < (g_queue_limit ? g_queue_limit + 1 + FIFO_EXTRA_HANDLERS : LEGACY_HANDLERS);
    if (ok) ++g_handlers;
    eng_unlock();
    return ok;
}
static void worker_leave(void) {
    eng_lock(); --g_handlers; eng_unlock();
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
            cJSON *b = cJSON_CreateObject(); cJSON *in = server_json_parse(jstr(c, "arguments"));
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

/* The legacy parsers intentionally ignore or flatten some content blocks.
   Scope admission is stricter: don't infer provenance from that normalization. */
static int scope_text_value(const cJSON *v, int anthropic) {
    if (cJSON_IsString(v)) return 1;
    if (!cJSON_IsArray(v) || !v->child) return 0;
    for (const cJSON *b = v->child; b; b = b->next) {
        const char *t = jstr(b, "type");
        if (!t || !jstr(b, "text") || (strcmp(t, "text") &&
            (anthropic || (strcmp(t, "input_text") && strcmp(t, "output_text"))))) return 0;
    }
    return 1;
}
static int scope_text_chat(const cJSON *j, int anthropic) {
    const cJSON *msgs = cJSON_GetObjectItemCaseSensitive(j, "messages");
    const cJSON *sys = cJSON_GetObjectItemCaseSensitive(j, "system");
    const cJSON *tools = cJSON_GetObjectItemCaseSensitive(j, "tools");
    if (!cJSON_IsArray(msgs) || !msgs->child ||
        (sys && !scope_text_value(sys, anthropic)) ||
        (tools && (!cJSON_IsArray(tools) || tools->child)) ||
        cJSON_GetObjectItemCaseSensitive(j, "modalities") ||
        cJSON_GetObjectItemCaseSensitive(j, "audio")) return 0;
    for (const cJSON *m = msgs->child; m; m = m->next) {
        const char *role = jstr(m, "role");
        if (!role || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant")) ||
            !scope_text_value(cJSON_GetObjectItemCaseSensitive(m, "content"), anthropic) ||
            cJSON_GetObjectItemCaseSensitive(m, "tool_calls") ||
            cJSON_GetObjectItemCaseSensitive(m, "tool_call_id")) return 0;
    }
    return 1;
}
static void do_chat(sock_t s, const ServerEngine *eng, Req *rq, int anthropic, int scope_auth, long n) {
    double t0 = now_sec();
    char cur_model[1100]; int cur_jev = 0;
    model_state_get(cur_model, sizeof cur_model, &cur_jev);
    if (cur_jev) { respond_error(s, 400, anthropic, "this server runs a JEV decision model: use POST /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    cJSON *j = parse_request_json(rq);
    char err[256] = "";
    ChatRequest req;
    if (!j) { respond_error(s, 400, anthropic, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    if ((anthropic ? parse_anthropic(j, &req, err, sizeof err) : parse_openai(j, &req, err, sizeof err))) {
        respond_error(s, 400, anthropic, err); free_rq(&req); cJSON_Delete(j); log_request(n, rq, 400, NULL, now_sec() - t0); return;
    }
    AutoLatencyBook *book = NULL;
    req.latency_anthropic = anthropic;
    if (scope_auth && rq->scope_seen == 1 && !rq->scope_bad && scope_text_chat(j, anthropic))
        req.cache_scope = rq->cache_scope;
    int dead = eng->latency_history && !req.nstop && peer_failed(s);
    if (eng->latency_history && !req.nstop && !dead) {
        AutoLatencyTurn initial;
        book = request_history_begin(&initial);
        req.latency_lookup = initial.lookup;
        req.latency_generation = initial.generation;
        req.latency_book = book;
    }
    Out o; memset(&o, 0, sizeof o);
    o.request_start = t0;
    o.first_answer_s = o.first_tool_s = -1.0;
    o.s = s; o.anthropic = anthropic; o.stream = req.stream; o.model = cur_model; o.created = (long)time(NULL);
    o.include_usage = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(j, "stream_options"), "include_usage"));
    o.want_reasoning = req.want_reasoning;
    /* Wire ID suffix only, never the model's separate seeded RNG. */
    eng_lock();
    unsigned suffix = (unsigned)(rand() & 0xffff);
    eng_unlock();
    snprintf(o.id, sizeof o.id, "%s%08lx%04x", anthropic ? "msg_" : "chatcmpl-", (unsigned long)n * 2654435761ul + (unsigned long)time(NULL), suffix);
    ChatSink sk = {&o, cb_text, cb_reasoning, cb_tool_call, cb_alive};
    ChatResult res; memset(&res, 0, sizeof res);
    const char *stage = "before engine wait";
    if (dead || peer_failed(s)) goto abandoned;
    /* Overlapped CPU/GPU intake: hash cumulative message turns before waiting on the engine lock. */
    uint64_t pfx_chain[LPM_DEPTH];
    int pfx_depth = chat_req_prefix_chain(&req, pfx_chain);
    double queue_s = 0;
    int used_parallel = 0;
    int rc = 2;
    double engine_start = 0;
    if (eng->chat_parallel && eng->max_slots >= 2) {
        int lim = eng->max_slots > 8 ? 8 : eng->max_slots;
        Admission ap = engine_enter_chat_parallel(s, lim, &queue_s);
        if (ap == ADMIT_GONE) { stage = "during or after parallel wait"; goto abandoned; }
        if (ap != ADMIT_OK) {
            int status = admission_error(s, ap, anthropic);
            log_request(n, rq, status, NULL, now_sec() - t0);
            goto cleanup;
        }
        model_state_get(cur_model, sizeof cur_model, &cur_jev);
        if (cur_jev) {
            engine_leave_chat_parallel();
            respond_error(s, 400, anthropic, "this server runs a JEV decision model: use POST /v1/decide");
            log_request(n, rq, 400, NULL, now_sec() - t0);
            goto cleanup;
        }
        engine_start = now_sec();
        rc = eng->chat_parallel(eng->user, &req, &sk, &res);
        engine_leave_chat_parallel();
        if (rc != 2) used_parallel = 1;
    }
    if (!used_parallel) {
        Admission a = engine_enter_chat(s, &queue_s, pfx_chain, pfx_depth);
        if (a == ADMIT_GONE) { stage = "during or after engine wait"; goto abandoned; }
        if (a != ADMIT_OK) {
            int status = admission_error(s, a, anthropic);
            log_request(n, rq, status, NULL, now_sec() - t0);
            goto cleanup;
        }
        model_state_get(cur_model, sizeof cur_model, &cur_jev);
        if (cur_jev) {
            engine_leave();
            respond_error(s, 400, anthropic, "this server runs a JEV decision model: use POST /v1/decide");
            log_request(n, rq, 400, NULL, now_sec() - t0);
            goto cleanup;
        }
        engine_start = now_sec();
        rc = eng->chat(eng->user, &req, &sk, &res);
        if (!rc && !res.status) engine_leave_chat(pfx_chain, pfx_depth);
        else engine_leave();
    }
    req.cache_scope = NULL; /* never carry the borrowed capability past the model callback */
    res.total_s = now_sec() - t0;  /* do_chat entry to engine completion, not the final network flush */
    double model_answer = res.first_model_answer_s;
    if (res.first_internal_s >= 0) res.first_internal_s += engine_start - t0;
    if (res.first_model_answer_s >= 0) res.first_model_answer_s += engine_start - t0;
    request_history_release(book);
    book = NULL;
    res.queue_s = queue_s;   /* chat initializes res; the wait is not part of engine TTFT */
    if (o.text.failed || o.reasoning.failed) {
        respond_error(s,500,anthropic,"response buffer allocation failed");
        log_request(n,rq,500,NULL,now_sec()-t0);
        goto cleanup;
    }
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
            int wr = request_history_publish(&res.latency);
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
    request_history_release(book);
    free(o.text.s); free(o.reasoning.s); cJSON_Delete(o.calls);
    free_rq(&req); cJSON_Delete(j);
}

typedef struct {
    Out out;
    int stream;
    int holding_engine;
    int is_active_job;
} ImportStreamCtx;

static int imp_cancelled(void *u) {
    ImportStreamCtx *c = (ImportStreamCtx *)u;
    if (!c) return 0;
    if (c->out.dead) return 1;
    if (c->is_active_job) {
        eng_lock();
        int can = g_import_cancel;
        eng_unlock();
        if (can) return 1;
    }
    return !cb_alive(&c->out);
}
static int imp_event(void *u, const char *json_text) {
    ImportStreamCtx *c = (ImportStreamCtx *)u;
    if (!c) return 0;
    if (imp_cancelled(u)) return -1;
    if (!c->stream || !json_text || !*json_text) return 0;
    stream_headers(&c->out);
    Buf b = {0};
    buf_str(&b, "data: ");
    buf_str(&b, json_text);
    buf_str(&b, "\n\n");
    if (b.failed) c->out.dead = 1;
    else write_raw(&c->out, b.s, b.n);
    free(b.s);
    return (c->out.dead || imp_cancelled(u)) ? -1 : 0;
}
static int imp_enter_compute(void *u) {
    ImportStreamCtx *c = (ImportStreamCtx *)u;
    if (!c) return 0;
    if (c->holding_engine) return 0;
    if (imp_cancelled(u)) return -1;
    double q = 0;
    if (engine_enter(c->out.s, &q) != ADMIT_OK) return -1;
    c->holding_engine = 1;
    return 0;
}
static void imp_leave_compute(void *u) {
    ImportStreamCtx *c = (ImportStreamCtx *)u;
    if (!c || !c->holding_engine) return;
    engine_leave();
    c->holding_engine = 0;
}

static void handle(sock_t s, const ServerEngine *eng, Req *rq, long n) {
    double t0 = now_sec();
    const char *p = rq->path;
    int is_post = !strcmp(rq->method, "POST");
    int is_get = !strcmp(rq->method, "GET");
    if (!strcmp(rq->method, "OPTIONS")) { respond(s, 204, "text/plain", "", 0); return; }
    const char *wui = getenv("VKLLM_WEBUI");
    int webui_on = !(wui && !strcmp(wui, "0"));
    if (webui_on && is_get && (!strcmp(p, "/") || !strcmp(p, "/index.html"))) {
        respond_webui(s);
        log_request(n, rq, 200, NULL, now_sec() - t0);
        return;
    }
    const char *key = getenv("VKLLM_API_KEY");
    if (key && key[0] && strcmp(p, "/health")) {
        const char *a = rq->auth; if (ci_prefix(a, "bearer ")) a += 7;
        if (strcmp(a, key) && strcmp(rq->xkey, key)) { respond_error(s, 401, !strcmp(p, "/v1/messages"), "invalid API key"); log_request(n, rq, 401, NULL, now_sec() - t0); return; }
    }
    int scope_auth = eng->scoped_cache && key && key[0]; /* auth check above succeeded for both chat routes */
    if (!strcmp(p, "/health") || !strcmp(p, "/")) {
        char cur_model[1100]; int cur_jev = 0;
        model_state_get(cur_model, sizeof cur_model, &cur_jev);
        cJSON *j = cJSON_CreateObject();
        cJSON_AddStringToObject(j, "status", "ok"); cJSON_AddStringToObject(j, "model", cur_model); cJSON_AddStringToObject(j, "mode", cur_jev ? "decide" : "chat");
        respond_json(s, 200, j);
    } else if (!strcmp(p, "/v1/library") && is_get) {
        if (!eng->list_library) { respond_error(s, 501, 0, "model library listing is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        int status = 200; double queue_s = 0;
        Admission a = engine_enter(s, &queue_s);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            char *out = eng->list_library(eng->user, &status);
            engine_leave();
            if (out) respond(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to list model library"); }
            free(out);
        }
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/models/load") && is_post) {
        if (!eng->switch_model) { respond_error(s, 501, 0, "live model switching is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int status = 200; double queue_s = 0;
        Admission a = engine_enter(s, &queue_s);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            char new_id[1100] = ""; int new_jev = 0;
            char *out = eng->switch_model(eng->user, j, &status, new_id, sizeof new_id, &new_jev);
            if (status == 200 && new_id[0]) model_state_set(new_id, new_jev);
            engine_leave();
            if (out) respond(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to switch model"); }
            free(out);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/models/cancel") && is_post) {
        eng_lock();
        int was_busy = g_import_busy;
        if (was_busy) g_import_cancel = 1;
        eng_unlock();
        cJSON *res = cJSON_CreateObject();
        cJSON_AddBoolToObject(res, "ok", 1);
        cJSON_AddBoolToObject(res, "cancelling", was_busy);
        respond_json(s, 200, res);
        log_request(n, rq, 200, NULL, now_sec() - t0);
    } else if ((!strcmp(p, "/v1/models/convert") || !strcmp(p, "/v1/models/pull") || !strcmp(p, "/v1/models/browse")) && is_post) {
        if (!eng->import_model) { respond_error(s, 501, 0, "model import is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        const char *action = !strcmp(p, "/v1/models/convert") ? "convert"
                           : !strcmp(p, "/v1/models/browse") ? "browse" : "pull";
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int is_job = strcmp(action, "browse") != 0;
        int want_stream = is_job && cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(j, "stream"));
        int status = 200;
        if (is_job) {
            eng_lock();
            int busy = g_import_busy;
            if (!busy) { g_import_busy = 1; g_import_cancel = 0; }
            eng_unlock();
            if (busy) {
                respond_error(s, 409, 0, "Another model download or conversion is already in progress.");
                cJSON_Delete(j);
                log_request(n, rq, 409, NULL, now_sec() - t0);
                return;
            }
        }
        ImportStreamCtx ictx;
        memset(&ictx, 0, sizeof ictx);
        ictx.out.s = s;
        ictx.out.stream = want_stream;
        ictx.stream = want_stream;
        ictx.is_active_job = is_job;
        ImportSink sink = { &ictx, imp_event, imp_cancelled, imp_enter_compute, imp_leave_compute };
        char *out = eng->import_model(eng->user, action, j, &sink, &status);
        imp_leave_compute(&ictx);
        if (is_job) {
            eng_lock();
            g_import_busy = 0;
            g_import_cancel = 0;
            eng_unlock();
        }
        if (want_stream) {
            if (!ictx.out.dead) {
                stream_headers(&ictx.out);
                const char *payload = out ? out : "{\"error\":\"failed to import model\"}";
                Buf b = {0};
                buf_str(&b, "data: "); buf_str(&b, payload); buf_str(&b, "\n\ndata: [DONE]\n\n");
                if (!b.failed) write_raw(&ictx.out, b.s, b.n);
                free(b.s);
            }
        } else {
            if (out) respond(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to import model"); }
        }
        free(out);
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/settings") && (is_get || is_post)) {
        if (!eng->manage_config) { respond_error(s, 501, 0, "live settings are not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = NULL;
        if (is_post) {
            j = parse_request_json(rq);
            if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        }
        int status = 200; double queue_s = 0;
        Admission a = engine_enter(s, &queue_s);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            char *out = eng->manage_config(eng->user, j, is_post, &status);
            engine_leave();
            if (out) respond(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to manage settings"); }
            free(out);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if ((!strcmp(p, "/v1/models") || !strncmp(p, "/v1/models/", 11)) && is_get) {
        char cur_model[1100]; int cur_jev = 0;
        model_state_get(cur_model, sizeof cur_model, &cur_jev);
        (void)cur_jev;
        cJSON *m = cJSON_CreateObject();
        cJSON_AddStringToObject(m, "id", cur_model); cJSON_AddStringToObject(m, "object", "model");
        cJSON_AddNumberToObject(m, "created", (double)time(NULL)); cJSON_AddStringToObject(m, "owned_by", "vkllm");
        if (!strcmp(p, "/v1/models")) {
            cJSON *j = cJSON_CreateObject(), *d = cJSON_CreateArray();
            cJSON_AddStringToObject(j, "object", "list"); cJSON_AddItemToArray(d, m); cJSON_AddItemToObject(j, "data", d);
            respond_json(s, 200, j);
        } else respond_json(s, 200, m);
    } else if (!strcmp(p, "/v1/chat/prefill") && is_post) {
        const char *sp_env = getenv("VKLLM_SPEC_PREFILL");
        int cur_jev = 0; model_state_get(NULL, 0, &cur_jev);
        if (cur_jev || !eng->prefill_chat || (sp_env && !strcmp(sp_env, "0"))) {
            cJSON *r = cJSON_CreateObject();
            cJSON_AddBoolToObject(r, "ok", 1); cJSON_AddBoolToObject(r, "skipped", 1);
            respond_json(s, 200, r);
            log_request(n, rq, 200, NULL, now_sec() - t0);
            return;
        }
        cJSON *j = parse_request_json(rq); char err[256] = ""; ChatRequest req; int status = 200;
        if (!j) { status = 400; respond_error(s, status, 0, "the request body is not valid JSON"); }
        else if (parse_openai(j, &req, err, sizeof err)) {
            status = 400; respond_error(s, status, 0, err); free_rq(&req);
        } else {
            if (!engine_try_enter()) {
                cJSON *r = cJSON_CreateObject();
                cJSON_AddBoolToObject(r, "ok", 1); cJSON_AddBoolToObject(r, "skipped", 1);
                respond_json(s, 200, r);
            } else {
                model_state_get(NULL, 0, &cur_jev);
                if (cur_jev) {
                    engine_leave();
                    cJSON *r = cJSON_CreateObject();
                    cJSON_AddBoolToObject(r, "ok", 1); cJSON_AddBoolToObject(r, "skipped", 1);
                    respond_json(s, 200, r);
                } else {
                    int cached = 0, prefilled = 0;
                    eng->prefill_chat(eng->user, &req, peer_alive_cb, &s, &cached, &prefilled);
                    engine_leave();
                    if (peer_failed(s)) status = 499;
                    else {
                        cJSON *r = cJSON_CreateObject();
                        cJSON_AddBoolToObject(r, "ok", 1);
                        cJSON_AddNumberToObject(r, "cached_tokens", cached);
                        cJSON_AddNumberToObject(r, "prefilled_tokens", prefilled);
                        respond_json(s, 200, r);
                    }
                }
            }
            free_rq(&req);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if ((!strcmp(p, "/v1/sessions") && is_get) ||
               ((!strcmp(p, "/v1/sessions/save") || !strcmp(p, "/v1/sessions/load") || !strcmp(p, "/v1/sessions/delete")) && is_post)) {
        if (!eng->manage_sessions) { respond_error(s, 501, 0, "persistent sessions are not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        const char *action = is_get ? "list" :
            !strcmp(p, "/v1/sessions/save") ? "save" :
            !strcmp(p, "/v1/sessions/load") ? "load" : "delete";
        cJSON *j = NULL;
        if (is_post) {
            j = parse_request_json(rq);
            if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        }
        int status = 200; double queue_s = 0;
        Admission a = engine_enter(s, &queue_s);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            char *out = eng->manage_sessions(eng->user, action, j, &status);
            engine_leave();
            if (out) respond(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to manage sessions"); }
            free(out);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/chat/completions") && is_post) do_chat(s, eng, rq, 0, scope_auth, n);
    else if (!strcmp(p, "/v1/messages") && is_post) do_chat(s, eng, rq, 1, scope_auth, n);
    else if (!strcmp(p, "/v1/messages/count_tokens") && is_post) {
        cJSON *j = parse_request_json(rq); char err[256] = ""; ChatRequest req; int cnt = -1, status = 200;
        int cur_jev = 0; model_state_get(NULL, 0, &cur_jev);
        if (cur_jev) { status = 400; respond_error(s, status, 1, "this server runs a JEV decision model: use POST /v1/decide"); }
        else if (!j) { status = 400; respond_error(s, status, 1, "the request body is not valid JSON"); }
        else if (parse_anthropic(j, &req, err, sizeof err)) {
            status = 400; respond_error(s, status, 1, err); free_rq(&req);
        } else {
            req.latency_anthropic=1; /* same history/replay namespace as /v1/messages */
            Admission a = engine_enter(s, NULL);
            if (a != ADMIT_OK) status = admission_error(s, a, 1);
            else {
                model_state_get(NULL, 0, &cur_jev);
                if (cur_jev) {
                    engine_leave();
                    status = 400; respond_error(s, status, 1, "this server runs a JEV decision model: use POST /v1/decide");
                } else {
                    int bad = eng->count_tokens(eng->user, &req, &cnt) || cnt < 0;
                    engine_leave();
                    if (peer_failed(s)) status = 499;
                    else if (bad) { status = 400; respond_error(s, status, 1, "the conversation cannot be rendered for this model"); }
                    else { cJSON *r = cJSON_CreateObject(); cJSON_AddNumberToObject(r, "input_tokens", cnt); respond_json(s, 200, r); }
                }
            }
            free_rq(&req);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/decide") && is_post) {
        int cur_jev = 0; model_state_get(NULL, 0, &cur_jev);
        if (!cur_jev) { respond_error(s, 400, 0, "this model has no JEV decision head: load a JEV model (e.g. jev-9b-q4.vklm) to use /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int status = 200;
        Admission a = engine_enter(s, NULL);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            model_state_get(NULL, 0, &cur_jev);
            if (!cur_jev) {
                engine_leave();
                status = 400; respond_error(s, status, 0, "this model has no JEV decision head: load a JEV model (e.g. jev-9b-q4.vklm) to use /v1/decide");
            } else {
                Out probe = {0};
                probe.s = s;
                char *out = eng->decide_live ?
                    eng->decide_live(eng->user, j, &status, cb_alive, &probe) :
                    eng->decide(eng->user, j, &status);
                engine_leave();
                if (status != 499) {
                    if (out) respond(s, status, "application/json", out, strlen(out));
                    else { status = 500; respond_error(s, status, 0, "the decision response could not be produced"); }
                }
                free(out);
            }
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/audio/transcriptions") && is_post) {
        if (!eng->transcribe_audio) { respond_error(s, 501, 0, "speech transcription is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        const unsigned char *audio = (const unsigned char *)rq->body;
        size_t alen = rq->blen;
        char ct_buf[128] = "", lang[32] = "";
        const char *ct = rq->content_type;
        int partial = 0;
        /* Parse optional query string (?language=xx&partial=1). */
        for (const char *q = rq->query; *q; ) {
            const char *amp = strchr(q, '&');
            size_t len = amp ? (size_t)(amp - q) : strlen(q);
            if (len > 9 && !strncmp(q, "language=", 9)) {
                size_t k = len - 9; if (k >= sizeof lang) k = sizeof lang - 1;
                memcpy(lang, q + 9, k); lang[k] = 0;
            } else if (len >= 9 && !strncmp(q, "partial=1", 9)) partial = 1;
            if (!amp) break;
            q = amp + 1;
        }
        /* Support OpenAI-compatible multipart/form-data (file + optional language field). */
        if (ci_prefix(rq->content_type, "multipart/form-data")) {
            const char *bpos = strstr(rq->content_type, "boundary=");
            audio = NULL; alen = 0;
            if (bpos) {
                bpos += 9;
                if (*bpos == '"') bpos++;
                char bnd[128] = "--";
                size_t bn = 2;
                while (*bpos && *bpos != '"' && *bpos != ';' && *bpos != ' ' && bn + 1 < sizeof bnd) bnd[bn++] = *bpos++;
                bnd[bn] = 0;
                const unsigned char *cur = (const unsigned char *)rq->body, *end = cur + rq->blen;
                while (bn > 2 && cur + bn < end) {
                    const unsigned char *hit = NULL;
                    for (const unsigned char *sc = cur; sc + bn <= end; sc++)
                        if (!memcmp(sc, bnd, bn)) { hit = sc; break; }
                    if (!hit) break;
                    const unsigned char *hdr = hit + bn;
                    if (hdr + 2 <= end && hdr[0] == '-' && hdr[1] == '-') break;
                    if (hdr + 2 <= end && hdr[0] == '\r' && hdr[1] == '\n') hdr += 2;
                    const unsigned char *hend = NULL;
                    for (const unsigned char *sc = hdr; sc + 4 <= end; sc++)
                        if (sc[0] == '\r' && sc[1] == '\n' && sc[2] == '\r' && sc[3] == '\n') { hend = sc; break; }
                    if (!hend) break;
                    const unsigned char *val = hend + 4;
                    const unsigned char *nxt = NULL;
                    for (const unsigned char *sc = val; sc + bn <= end; sc++)
                        if (!memcmp(sc, bnd, bn)) { nxt = sc; break; }
                    if (!nxt) break;
                    size_t vlen = (size_t)(nxt - val);
                    if (vlen >= 2 && val[vlen - 2] == '\r' && val[vlen - 1] == '\n') vlen -= 2;
                    size_t hlen = (size_t)(hend - hdr);
                    char htmp[512];
                    if (hlen >= sizeof htmp) hlen = sizeof htmp - 1;
                    memcpy(htmp, hdr, hlen); htmp[hlen] = 0;
                    if (strstr(htmp, "name=\"file\"")) {
                        audio = val; alen = vlen;
                        const char *pct = strstr(htmp, "Content-Type:");
                        if (!pct) pct = strstr(htmp, "content-type:");
                        if (pct) {
                            pct += 13; while (*pct == ' ' || *pct == '\t') pct++;
                            size_t ci = 0;
                            while (pct[ci] && pct[ci] != '\r' && pct[ci] != '\n' && ci + 1 < sizeof ct_buf) { ct_buf[ci] = pct[ci]; ci++; }
                            ct_buf[ci] = 0; ct = ct_buf;
                        } else ct = "audio/wav";
                    } else if (strstr(htmp, "name=\"language\"") && !lang[0] && vlen > 0 && vlen < sizeof lang) {
                        memcpy(lang, val, vlen); lang[vlen] = 0;
                    }
                    cur = nxt;
                }
            }
        }
        int status = 200;
        if (!audio || !alen) {
            status = 400; respond_error(s, status, 0, "empty audio payload: send audio/wav, audio/pcm, or multipart/form-data file");
        } else {
            Admission a = engine_enter(s, NULL);
            if (a != ADMIT_OK) status = admission_error(s, a, 0);
            else {
                Out probe = {0}; probe.s = s;
                char *out = eng->transcribe_audio(eng->user, audio, alen, ct, lang[0] ? lang : NULL, partial, cb_alive, &probe, &status);
                engine_leave();
                if (status != 499) {
                    if (out) respond(s, status, "application/json", out, strlen(out));
                    else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "transcription failed"); }
                }
                free(out);
            }
        }
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/audio/speech") && is_post) {
        if (!eng->synthesize_speech) { respond_error(s, 501, 0, "speech synthesis is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        int status = 200;
        if (!j) {
            status = 400; respond_error(s, status, 0, "the request body is not valid JSON");
        } else {
            Admission a = engine_enter(s, NULL);
            if (a != ADMIT_OK) status = admission_error(s, a, 0);
            else {
                Out probe = {0}; probe.s = s;
                unsigned char *wav = NULL; size_t wav_len = 0; char err[256] = "";
                int rc = eng->synthesize_speech(eng->user, j, cb_alive, &probe, &wav, &wav_len, err, sizeof err, &status);
                engine_leave();
                if (status != 499) {
                    if (!rc && wav && wav_len) respond(s, 200, "audio/wav", (const char *)wav, wav_len);
                    else { status = status >= 400 ? status : 500; respond_error(s, status, 0, err[0] ? err : "speech synthesis failed"); }
                }
                free(wav);
            }
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else {
        respond_error(s, strcmp(rq->method, "GET") && !is_post ? 405 : 404, 0, "not found: GET /health, GET /v1/models, GET /v1/library, POST /v1/models/load|convert|pull, GET/POST /v1/settings, GET /v1/sessions, POST /v1/sessions/save|load|delete, POST /v1/chat/prefill, POST /v1/chat/completions, POST /v1/messages, POST /v1/decide, POST /v1/audio/transcriptions, POST /v1/audio/speech");
        log_request(n, rq, 404, NULL, now_sec() - t0);
    }
}


/* ------------------------------------------------------------------ connection workers
   Placed after the handlers they call: a thread per accepted connection reads, serves and
   streams one request, then closes the socket. */
#include "http_service.inc"
typedef struct { const ServerEngine *eng; sock_t s; long n; } ConnJob;
static void chat_serve(ConnJob *c) {
    Req r;
    int st = read_request(c->s, &r, c->eng->scoped_cache);
    if (st > 0) respond_error(c->s, st, 0, "bad request");
    else if (st == 0) handle(c->s, c->eng, &r, c->n);
    cache_scope_wipe(r.cache_scope);
    free(r.body);
}
static void conn_serve(ConnJob *c) {
    if (service) http_handle(c->s);
    else chat_serve(c);
    sock_close(c->s);
    free(c);
    worker_leave();
}
#if defined(_WIN32)
static DWORD WINAPI conn_run(void *u) { conn_serve((ConnJob *)u); return 0; }
#else
static void *conn_run(void *u) { conn_serve((ConnJob *)u); return NULL; }
#endif

/* Pre-parse refusal cannot know the API dialect. One best-effort nonblocking
   write (no handler, wait or body read); use the parsed envelope for engine overload. */
static void refuse_socket(sock_t s) {
    static const char reply[] = "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: text/plain\r\nContent-Length: 16\r\n" CORS "Connection: close\r\n\r\n"
        "server busy now\n";
    send(s, reply, (int)sizeof reply - 1, MSG_NOSIGNAL);
}

int server_run(const char *host, int port, const ServerEngine *eng) {
    if (eng->server_queue < 0 || eng->server_queue > SERVER_QUEUE_MAX) return 1;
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
#if defined(_WIN32)
        if (service) setsockopt(t, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&one, sizeof one);
        else
#endif
        setsockopt(t, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof one);
        if (bind(t, a->ai_addr, (int)a->ai_addrlen) == 0 && listen(t, 16) == 0) ls = t; else sock_close(t);
    }
    freeaddrinfo(ai);
    if (ls == SOCK_BAD) { fprintf(stderr, "error: cannot listen on %s:%d (is the port in use?)\n", host, port); return 1; }
    if (service) {
        if (sock_nonblock(ls)) { sock_close(ls); return 1; }
        fprintf(stderr, "vkllm %s listening on %s port %d (%s)\n", service->name,host,port,
                service->token && *service->token ? "bearer token required" : "local access");
    } else {
    fprintf(stderr, "\nvkllm server: http://%s:%d  (model %s, mode %s)\n", strchr(host, ':') ? "[::1]" : host, port, eng->model_id, eng->jev ? "decide" : "chat");
    if (strcmp(host, "127.0.0.1") && strcmp(host, "localhost") && strcmp(host, "::1"))
        fprintf(stderr, "warning: reachable from other machines%s\n", getenv("VKLLM_API_KEY") ? " (API key required)" : " and without authentication (set VKLLM_API_KEY)");
    const char *wui = getenv("VKLLM_WEBUI");
    int webui_on = !(wui && !strcmp(wui, "0"));
    fprintf(stderr, eng->jev
        ? (webui_on ? "  GET / (Web Studio) | POST /v1/decide | GET /health\n"
                    : "  POST /v1/decide | GET /health\n")
        : (webui_on ? "  GET / (Web Studio) | POST /v1/chat/completions (OpenAI) | POST /v1/messages (Anthropic) | GET /v1/models | GET /health\n"
                    : "  POST /v1/chat/completions (OpenAI) | POST /v1/messages (Anthropic) | GET /v1/models | GET /health\n"));
    if (eng->max_slots > 1) fprintf(stderr, "  %d conversation slots (the least recently used one is reused)\n", eng->max_slots);
    }
    g_queue_limit = eng->server_queue;
    (void)now_sec(); /* initialize the platform clock before worker publication */
    eng_lock_init();
    model_state_set(eng->model_id ? eng->model_id : "", eng->jev);
    if (g_queue_limit && !service)
        fprintf(stderr, "server FIFO: %d waiting, one engine job, %d live handlers (no concurrent decode)\n",
                g_queue_limit, g_queue_limit + 1 + FIFO_EXTRA_HANDLERS);
    for (;;) {
        if (service) {
            if (http_stop) break;
            int n=sock_wait_until(ls,0,now_sec()+0.25);
            if (n<0) { http_stop=1; break; }
            if (!n) continue;
        }
        sock_t c = accept(ls, NULL, NULL);
        if (c == SOCK_BAD) continue;
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
        if (sock_nonblock(c) != 0) { sock_close(c); continue; }
        if (!worker_enter()) { refuse_socket(c); sock_close(c); continue; }
        ConnJob *job = (ConnJob *)malloc(sizeof *job);
        if (!job) { refuse_socket(c); sock_close(c); worker_leave(); continue; }
        job->s = c; job->eng = eng; job->n = ++g_counter;
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0, conn_run, job, 0, NULL);
        if (!h) { refuse_socket(c); free(job); sock_close(c); worker_leave(); }
        else CloseHandle(h);   /* detached: the connection thread ends the socket itself */
#else
        pthread_t h;
        if (pthread_create(&h, NULL, conn_run, job) != 0) {
            refuse_socket(c);
            free(job); sock_close(c); worker_leave();
        }
        else pthread_detach(h);
#endif
    }
    sock_close(ls);
    for (;;) {
        eng_lock();
        int active=g_handlers;
        eng_unlock();
        if (!active) break;
        sleep_ms(20);
    }
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}
