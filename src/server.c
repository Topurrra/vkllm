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

extern void vkllm_srv_health_extra(void *user, cJSON *j);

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
    char host[256], origin[256];
    char *body; size_t blen;
    unsigned char cache_scope[CHAT_CACHE_SCOPE_BYTES];
    int scope_seen, scope_bad, auth_seen, xkey_seen, accept_gzip;
} Req;

static int ct_str_eq(const char *a, const char *b) {
    if (!a || !b) return 0;
    size_t la = strlen(a), lb = strlen(b);
    size_t maxl = la > lb ? la : lb;
    unsigned diff = (unsigned)(la ^ lb);
    for (size_t i = 0; i < maxl; ++i) {
        unsigned char ca = i < la ? (unsigned char)a[i] : 0u;
        unsigned char cb = i < lb ? (unsigned char)b[i] : 0u;
        diff |= (unsigned)(ca ^ cb);
    }
    return diff == 0u;
}

static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nl = strlen(needle);
    for (; *hay; ++hay) {
        size_t i = 0;
        while (i < nl && hay[i] && tolower((unsigned char)hay[i]) == tolower((unsigned char)needle[i])) ++i;
        if (i == nl) return 1;
    }
    return 0;
}

static int is_mgmt_route(const char *p) {
    return !strcmp(p, "/v1/library") || !strncmp(p, "/v1/library/", 12) ||
           !strcmp(p, "/v1/drives") ||
           !strcmp(p, "/v1/models/load") || !strcmp(p, "/v1/models/convert") ||
           !strcmp(p, "/v1/models/pull") || !strcmp(p, "/v1/models/browse") ||
           !strcmp(p, "/v1/models/lab") ||
           !strcmp(p, "/v1/models/hf_search") || !strcmp(p, "/v1/models/cancel") ||
           !strcmp(p, "/v1/settings") ||
           !strcmp(p, "/v1/sessions") || !strncmp(p, "/v1/sessions/", 13);
}

static int origin_allowed_for_mgmt(const Req *rq) {
    if (!rq || !rq->origin[0]) return 1; /* Non-browser clients (curl, CLI, SDKs) omit Origin. */
    const char *o = rq->origin;
    const char *rest = NULL;
    if (ci_prefix(o, "http://")) rest = o + 7;
    else if (ci_prefix(o, "https://")) rest = o + 8;
    else return 0;
    if (!rest[0]) return 0;
    /* Exact match against request Host header (e.g., LAN IP or custom port). */
    if (rq->host[0] && ci_eq(rest, rq->host)) return 1;
    /* Loopback origins (127.0.0.1, localhost, [::1]) with optional :port. */
    if (ci_prefix(rest, "127.0.0.1") && (rest[9] == 0 || rest[9] == ':')) return 1;
    if (ci_prefix(rest, "localhost") && (rest[9] == 0 || rest[9] == ':')) return 1;
    if (ci_prefix(rest, "[::1]") && (rest[5] == 0 || rest[5] == ':')) return 1;
    return 0;
}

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
            else if (ci_eq(h, "host")) {
                char *vend = v + strlen(v);
                while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) *--vend = 0;
                snprintf(r->host, sizeof r->host, "%s", v);
            } else if (ci_eq(h, "origin")) {
                char *vend = v + strlen(v);
                while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) *--vend = 0;
                snprintf(r->origin, sizeof r->origin, "%s", v);
            } else if (ci_eq(h, "accept-encoding")) {
                if (ci_contains(v, "gzip")) r->accept_gzip = 1;
            }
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
    case 403: return "Forbidden"; case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 413: return "Payload Too Large";
    case 409: return "Conflict";
    case 431: return "Request Header Fields Too Large"; case 500: return "Internal Server Error";
    case 408: return "Request Timeout"; case 411: return "Length Required";
    case 415: return "Unsupported Media Type"; case 417: return "Expectation Failed";
    case 422: return "Unprocessable Entity"; case 499: return "Request Cancelled";
    case 504: return "Gateway Timeout"; case 501: return "Not Implemented";
    case 503: return "Service Unavailable"; default: return "Error";
    }
}
#define CORS "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
static int respond_ex(sock_t s, int status, const char *ctype, const char *body, size_t n, int allow_cors) {
    char h[512];
    int k = snprintf(h, sizeof h,
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                     "X-Content-Type-Options: nosniff\r\n%sConnection: close\r\n\r\n",
                     status, status_text(status), ctype, n, allow_cors ? CORS : "");
    if (k<0 || (size_t)k>=sizeof h) return -1;
    Buf all = {0};   /* one send: two small ones would wait for each other (Nagle + delayed ACK: ~200 ms) */
    buf_add(&all, h, (size_t)k); buf_add(&all, body, n);
    int rc = all.failed ? -1 : send_all(s, all.s, all.n);
    free(all.s);
    return rc;
}
static int respond(sock_t s, int status, const char *ctype, const char *body, size_t n) {
    return respond_ex(s, status, ctype, body, n, 1);
}
static int respond_mgmt(sock_t s, int status, const char *ctype, const char *body, size_t n) {
    return respond_ex(s, status, ctype, body, n, 0);
}
static int respond_json(sock_t s, int status, cJSON *j) {
    char *p = cJSON_PrintUnformatted(j);
    int rc = p ? respond(s, status, "application/json", p, strlen(p)) : -1;
    free(p); cJSON_Delete(j);
    return rc;
}
static int respond_json_mgmt(sock_t s, int status, cJSON *j) {
    char *p = cJSON_PrintUnformatted(j);
    int rc = p ? respond_mgmt(s, status, "application/json", p, strlen(p)) : -1;
    free(p); cJSON_Delete(j);
    return rc;
}
/* Embedded Web Studio v2 (Preact + TypeScript, generated by tools/build_webui.py). */
#include "server/webui_assets.inc"

static int respond_webui_asset(sock_t s, const Req *rq) {
    const char *p = rq->path;
    const unsigned char *data = NULL;
    size_t len = 0;
    const char *ctype = "text/html; charset=utf-8";
    int is_html = 0, is_gz = 0;
    if (!strcmp(p, "/") || !strcmp(p, "/index.html")) {
        data = WEBUI_INDEX_HTML; len = WEBUI_INDEX_HTML_LEN; is_html = 1;
    } else if (!strcmp(p, "/app.css")) {
        ctype = "text/css; charset=utf-8";
        if (rq->accept_gzip) { data = WEBUI_APP_CSS_GZ; len = WEBUI_APP_CSS_GZ_LEN; is_gz = 1; }
        else { data = WEBUI_APP_CSS; len = WEBUI_APP_CSS_LEN; }
    } else if (!strcmp(p, "/app.js")) {
        ctype = "text/javascript; charset=utf-8";
        if (rq->accept_gzip) { data = WEBUI_APP_JS_GZ; len = WEBUI_APP_JS_GZ_LEN; is_gz = 1; }
        else { data = WEBUI_APP_JS; len = WEBUI_APP_JS_LEN; }
    } else {
        ctype = "image/svg+xml";
        data = WEBUI_FAVICON_SVG; len = WEBUI_FAVICON_SVG_LEN;
    }
    char hdr[768];
    int k;
    if (is_html) {
        k = snprintf(hdr, sizeof hdr,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: %s\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\n"
            "Referrer-Policy: no-referrer\r\n"
            "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            ctype, len);
    } else {
        k = snprintf(hdr, sizeof hdr,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: %s\r\n"
            "%s"
            "Cache-Control: no-cache\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Referrer-Policy: no-referrer\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            ctype, is_gz ? "Content-Encoding: gzip\r\nVary: Accept-Encoding\r\n" : "", len);
    }
    if (k < 0 || (size_t)k >= sizeof hdr) return -1;
    Buf all = {0};
    buf_add(&all, hdr, (size_t)k);
    buf_add(&all, (const char *)data, len);
    int rc = all.failed ? -1 : send_all(s, all.s, all.n);
    free(all.s);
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
    double last_check, last_ping;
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
    if (o->stream && !o->headers) {
        if (o->anthropic) an_begin(o);
        else oa_role(o);
        o->last_ping = t;
        if (o->dead) return 0;
    }
    if (t - o->last_check < 0.25) return 1;
    o->last_check = t;
    if (peer_failed(o->s)) { o->dead = 1; return 0; }
    if (o->stream && o->headers && t - o->last_ping >= 2.0) {
        o->last_ping = t;
        write_raw(o, ": prefill\n\n", 11);
    }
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
/* Wave C1.1 & C1.3 bridges implemented in src/main.c (zero edits to protected src/server.h). */
extern void vkllm_srv_set_req_grammar(const char *gbnf_src, const char *schema_json, int json_obj);
extern int vkllm_srv_validate_grammar(const char *gbnf_src, const char *schema_json, int json_obj, char *err, size_t err_cap);
extern char *vkllm_srv_embeddings(void *user, const cJSON *body, int (*alive)(void *), void *client, int *status);

static int extract_req_grammar(const cJSON *j, int dialect, char **out_gbnf, char **out_schema, int *out_jobj,
                               char *err, size_t err_cap) {
    *out_gbnf = NULL; *out_schema = NULL; *out_jobj = 0;
    const cJSON *jg = cJSON_GetObjectItemCaseSensitive(j, "grammar");
    if (cJSON_IsString(jg) && jg->valuestring && jg->valuestring[0]) {
        size_t n = strlen(jg->valuestring);
        *out_gbnf = (char *)malloc(n + 1);
        if (*out_gbnf) memcpy(*out_gbnf, jg->valuestring, n + 1);
    } else {
        const cJSON *fmt = NULL;
        if (dialect == 0) fmt = cJSON_GetObjectItemCaseSensitive(j, "response_format");
        else if (dialect == 1) {
            fmt = cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(j, "output_config"), "format");
            if (!fmt) fmt = cJSON_GetObjectItemCaseSensitive(j, "output_format");
        } else if (dialect == 2) {
            fmt = cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(j, "text"), "format");
        }
        const char *ty = jstr(fmt, "type");
        if (ty && !strcmp(ty, "json_object")) {
            *out_jobj = 1;
        } else if (ty && !strcmp(ty, "json_schema")) {
            const cJSON *sc = cJSON_GetObjectItemCaseSensitive(fmt, "schema");
            if (!sc) sc = cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(fmt, "json_schema"), "schema");
            if (!sc) {
                snprintf(err, err_cap, "json_schema format requires a 'schema' object");
                return -1;
            }
            *out_schema = cJSON_PrintUnformatted(sc);
        }
    }
    if (*out_gbnf || *out_schema || *out_jobj) {
        if (vkllm_srv_validate_grammar(*out_gbnf, *out_schema, *out_jobj, err, err_cap) != 0) {
            free(*out_gbnf); *out_gbnf = NULL;
            free(*out_schema); *out_schema = NULL;
            *out_jobj = 0;
            return -1;
        }
    }
    return 0;
}

static void do_chat(sock_t s, const ServerEngine *eng, Req *rq, int anthropic, int scope_auth, long n) {
    double t0 = now_sec();
    char cur_model[1100]; int cur_jev = 0;
    model_state_get(cur_model, sizeof cur_model, &cur_jev);
    if (cur_jev) { respond_error(s, 400, anthropic, "this server runs a JEV decision model: use POST /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    cJSON *j = parse_request_json(rq);
    char err[256] = "";
    ChatRequest req;
    char *req_gbnf = NULL, *req_schema = NULL; int req_jobj = 0;
    if (!j) { respond_error(s, 400, anthropic, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    if ((anthropic ? parse_anthropic(j, &req, err, sizeof err) : parse_openai(j, &req, err, sizeof err)) ||
        extract_req_grammar(j, anthropic ? 1 : 0, &req_gbnf, &req_schema, &req_jobj, err, sizeof err)) {
        respond_error(s, 400, anthropic, err); free(req_gbnf); free(req_schema); free_rq(&req); cJSON_Delete(j); log_request(n, rq, 400, NULL, now_sec() - t0); return;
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
    if (eng->chat_parallel && eng->max_slots >= 2 && !req_gbnf && !req_schema && !req_jobj) {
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
        vkllm_srv_set_req_grammar(req_gbnf, req_schema, req_jobj);
        rc = eng->chat(eng->user, &req, &sk, &res);
        vkllm_srv_set_req_grammar(NULL, NULL, 0);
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
    vkllm_srv_set_req_grammar(NULL, NULL, 0);
    free(req_gbnf); free(req_schema);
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

/* ------------------------------------------------------------------ Wave C1.3: OpenAI /v1/responses API */
#define RESP_STORE_CAP 64
typedef struct {
    char id[64];
    long created;
    cJSON *messages;      /* accumulated normalized ChatRequest messages (including assistant reply) */
    char *response_json;  /* serialized final response object for GET /v1/responses/<id> */
} RespEntry;
static RespEntry g_resp_store[RESP_STORE_CAP];
static int g_resp_next = 0;

static cJSON *resp_store_clone_msgs(const char *id) {
    if (!id || !id[0]) return NULL;
    cJSON *cp = NULL;
    eng_lock();
    for (int i = 0; i < RESP_STORE_CAP; i++) {
        if (g_resp_store[i].id[0] && !strcmp(g_resp_store[i].id, id) && g_resp_store[i].messages) {
            cp = cJSON_Duplicate(g_resp_store[i].messages, 1);
            break;
        }
    }
    eng_unlock();
    return cp;
}

static char *resp_store_get_json(const char *id) {
    if (!id || !id[0]) return NULL;
    char *out = NULL;
    eng_lock();
    for (int i = 0; i < RESP_STORE_CAP; i++) {
        if (g_resp_store[i].id[0] && !strcmp(g_resp_store[i].id, id) && g_resp_store[i].response_json) {
            size_t len = strlen(g_resp_store[i].response_json);
            out = (char *)malloc(len + 1);
            if (out) memcpy(out, g_resp_store[i].response_json, len + 1);
            break;
        }
    }
    eng_unlock();
    return out;
}

static int resp_store_delete(const char *id) {
    int found = 0;
    eng_lock();
    for (int i = 0; i < RESP_STORE_CAP; i++) {
        if (g_resp_store[i].id[0] && !strcmp(g_resp_store[i].id, id)) {
            g_resp_store[i].id[0] = 0;
            cJSON_Delete(g_resp_store[i].messages); g_resp_store[i].messages = NULL;
            free(g_resp_store[i].response_json); g_resp_store[i].response_json = NULL;
            found = 1;
            break;
        }
    }
    eng_unlock();
    return found;
}

static void resp_store_put(const char *id, long created, const cJSON *messages, const char *response_json) {
    if (!id || !id[0] || !messages || !response_json) return;
    cJSON *mcp = cJSON_Duplicate(messages, 1);
    size_t len = strlen(response_json);
    char *jcp = (char *)malloc(len + 1);
    if (!mcp || !jcp) { cJSON_Delete(mcp); free(jcp); return; }
    memcpy(jcp, response_json, len + 1);
    eng_lock();
    int slot = g_resp_next % RESP_STORE_CAP;
    g_resp_next++;
    cJSON_Delete(g_resp_store[slot].messages);
    free(g_resp_store[slot].response_json);
    snprintf(g_resp_store[slot].id, sizeof g_resp_store[slot].id, "%s", id);
    g_resp_store[slot].created = created;
    g_resp_store[slot].messages = mcp;
    g_resp_store[slot].response_json = jcp;
    eng_unlock();
}

static int parse_responses_api(const cJSON *j, ChatRequest *rq, int *out_not_found, char *err, size_t en) {
    init_rq(rq);
    *out_not_found = 0;
    const char *prev_id = jstr(j, "previous_response_id");
    if (prev_id && prev_id[0]) {
        cJSON *hist = resp_store_clone_msgs(prev_id);
        if (!hist) {
            *out_not_found = 1;
            snprintf(err, en, "previous_response_id '%s' not found", prev_id);
            return -1;
        }
        cJSON_Delete(rq->messages);
        rq->messages = hist;
    }
    const char *instr = jstr(j, "instructions");
    if (instr && instr[0]) {
        /* Prepend or replace leading system message */
        cJSON *sysm = cJSON_CreateObject();
        cJSON_AddStringToObject(sysm, "role", "system");
        cJSON_AddStringToObject(sysm, "content", instr);
        if (rq->messages && rq->messages->child && jstr(rq->messages->child, "role") &&
            !strcmp(jstr(rq->messages->child, "role"), "system")) {
            cJSON_ReplaceItemInArray(rq->messages, 0, sysm);
        } else {
            cJSON_InsertItemInArray(rq->messages, 0, sysm);
        }
    }
    const cJSON *inp = cJSON_GetObjectItemCaseSensitive(j, "input");
    int img_count = 0;
    if (cJSON_IsString(inp)) {
        add_msg(rq, "user", inp->valuestring, NULL, NULL);
    } else if (cJSON_IsArray(inp)) {
        for (const cJSON *it = inp->child; it; it = it->next) {
            if (cJSON_IsString(it)) { add_msg(rq, "user", it->valuestring, NULL, NULL); continue; }
            if (!cJSON_IsObject(it)) continue;
            const char *ty = jstr(it, "type");
            if (ty && !strcmp(ty, "function_call_output")) {
                const char *cid = jstr(it, "call_id");
                const cJSON *outv = cJSON_GetObjectItemCaseSensitive(it, "output");
                char *os = cJSON_IsString(outv) ? NULL : (outv ? cJSON_PrintUnformatted(outv) : NULL);
                add_msg(rq, "tool", cJSON_IsString(outv) ? outv->valuestring : (os ? os : ""), NULL, cid);
                free(os);
                continue;
            }
            if (ty && !strcmp(ty, "function_call")) {
                cJSON *calls = cJSON_CreateArray();
                cJSON *o = cJSON_CreateObject();
                const char *cid = jstr(it, "call_id"); if (!cid) cid = jstr(it, "id");
                const char *nm = jstr(it, "name");
                const cJSON *ar = cJSON_GetObjectItemCaseSensitive(it, "arguments");
                cJSON_AddStringToObject(o, "id", cid ? cid : "");
                cJSON_AddStringToObject(o, "name", nm ? nm : "");
                if (cJSON_IsString(ar)) cJSON_AddStringToObject(o, "arguments", ar->valuestring);
                else if (ar) { char *p = cJSON_PrintUnformatted(ar); cJSON_AddStringToObject(o, "arguments", p ? p : "{}"); free(p); }
                else cJSON_AddStringToObject(o, "arguments", "{}");
                cJSON_AddItemToArray(calls, o);
                add_msg(rq, "assistant", "", calls, NULL);
                continue;
            }
            const char *role = jstr(it, "role");
            if (!role) role = "user";
            if (!strcmp(role, "developer")) role = "system";
            Buf t = {0}; cJSON *parts = NULL;
            const cJSON *cont = cJSON_GetObjectItemCaseSensitive(it, "content");
            if (cJSON_IsArray(cont)) {
                for (const cJSON *pt = cont->child; pt; pt = pt->next) {
                    const char *pt_ty = jstr(pt, "type");
                    if (!pt_ty || !strcmp(pt_ty, "input_text") || !strcmp(pt_ty, "output_text") || !strcmp(pt_ty, "text")) {
                        const char *tx = jstr(pt, "text");
                        if (tx) {
                            buf_str(&t, tx);
                            if (parts) {
                                cJSON *tp = cJSON_CreateObject();
                                cJSON_AddStringToObject(tp, "type", "text");
                                cJSON_AddStringToObject(tp, "text", tx);
                                cJSON_AddItemToArray(parts, tp);
                            }
                        }
                    } else if (!strcmp(pt_ty, "input_image") && !strcmp(role, "user")) {
                        /* Normalize input_image to standard content_parts format */
                        cJSON *wrap = cJSON_CreateObject();
                        cJSON_AddStringToObject(wrap, "type", "image_url");
                        const char *iu = jstr(pt, "image_url");
                        if (iu) cJSON_AddStringToObject(wrap, "image_url", iu);
                        else {
                            const cJSON *iuo = cJSON_GetObjectItemCaseSensitive(pt, "image_url");
                            if (iuo) cJSON_AddItemToObject(wrap, "image_url", cJSON_Duplicate(iuo, 1));
                        }
                        cJSON *arr = cJSON_CreateArray(); cJSON_AddItemToArray(arr, wrap);
                        int bad = content_parts(arr, 1, &t, &parts, &img_count, err, en);
                        cJSON_Delete(arr);
                        if (bad) { free(t.s); cJSON_Delete(parts); return -1; }
                    }
                }
            } else if (cJSON_IsString(cont)) {
                buf_str(&t, cont->valuestring);
            }
            add_msg_parts(rq, role, t.s ? t.s : "", parts, NULL, NULL);
            free(t.s);
        }
    } else if (!prev_id) {
        snprintf(err, en, "'input' must be a string or an array of items");
        return -1;
    }
    if (!rq->messages || !cJSON_GetArraySize(rq->messages)) {
        snprintf(err, en, "'input' produced no messages");
        return -1;
    }
    const cJSON *ts = cJSON_GetObjectItemCaseSensitive(j, "tools");
    const cJSON *tcho = cJSON_GetObjectItemCaseSensitive(j, "tool_choice");
    if (parse_tool_choice(tcho, 0, rq, err, en)) return -1;
    if (cJSON_IsArray(ts) && cJSON_GetArraySize(ts) && rq->tool_choice != -1) {
        rq->tools = cJSON_CreateArray();
        for (const cJSON *t = ts->child; t; t = t->next) {
            const cJSON *f = cJSON_GetObjectItemCaseSensitive(t, "function");
            if (!f) f = t;
            const char *nm = jstr(f, "name");
            if (!nm) continue;
            cJSON *o = cJSON_CreateObject();
            cJSON_AddStringToObject(o, "name", nm);
            cJSON_AddStringToObject(o, "description", jstr(f, "description") ? jstr(f, "description") : "");
            const cJSON *p = cJSON_GetObjectItemCaseSensitive(f, "parameters");
            cJSON_AddItemToObject(o, "parameters", p ? cJSON_Duplicate(p, 1) : cJSON_CreateObject());
            cJSON_AddItemToArray(rq->tools, o);
        }
    }
    if (apply_tool_choice(rq, err, en)) return -1;
    rq->temperature = jnum(j, "temperature", -1);
    rq->top_p = jnum(j, "top_p", -1);
    rq->top_k = (int)jnum(j, "top_k", -1);
    rq->max_tokens = (int)jnum(j, "max_output_tokens", jnum(j, "max_tokens", 0));
    rq->seed = (long long)jnum(j, "seed", -1);
    rq->stream = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(j, "stream"));
    const cJSON *rs = cJSON_GetObjectItemCaseSensitive(j, "reasoning");
    if (rs) set_effort(rq, jstr(rs, "effort"));
    finish_effort(rq);
    const cJSON *tf = cJSON_GetObjectItemCaseSensitive(cJSON_GetObjectItemCaseSensitive(j, "text"), "format");
    const char *rf = jstr(tf, "type");
    rq->observe_json = rf && (!strcmp(rf, "json_object") || !strcmp(rf, "json_schema"));
    return 0;
}

typedef struct {
    Out base;
    char msg_id[64];
    int seq;
    int msg_opened;
    int msg_closed;
    int out_index;
} RespOut;

static void resp_sse_event(RespOut *ro, const char *ev_type, cJSON *payload) {
    if (!ro->base.headers) {
        static const char h[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n" CORS "Connection: close\r\n\r\n";
        ro->base.headers = 1;
        write_raw(&ro->base, h, sizeof h - 1);
    }
    cJSON_AddStringToObject(payload, "type", ev_type);
    cJSON_AddNumberToObject(payload, "sequence_number", ro->seq++);
    sse(&ro->base, ev_type, payload);
}

static cJSON *resp_build_object(const RespOut *ro, const char *status_str, const ChatResult *r) {
    cJSON *resp = cJSON_CreateObject();
    cJSON_AddStringToObject(resp, "id", ro->base.id);
    cJSON_AddStringToObject(resp, "object", "response");
    cJSON_AddNumberToObject(resp, "created_at", ro->base.created);
    cJSON_AddStringToObject(resp, "status", status_str);
    cJSON_AddStringToObject(resp, "model", ro->base.model);
    cJSON *output = cJSON_CreateArray();
    if (ro->base.reasoning.n > 0) {
        cJSON *ri = cJSON_CreateObject();
        cJSON_AddStringToObject(ri, "type", "reasoning");
        cJSON_AddStringToObject(ri, "id", "rs_0");
        cJSON *sum = cJSON_CreateArray();
        cJSON *sp = cJSON_CreateObject();
        cJSON_AddStringToObject(sp, "type", "summary_text");
        cJSON_AddStringToObject(sp, "text", ro->base.reasoning.s ? ro->base.reasoning.s : "");
        cJSON_AddItemToArray(sum, sp);
        cJSON_AddItemToObject(ri, "summary", sum);
        cJSON_AddItemToArray(output, ri);
    }
    if (ro->base.text.n > 0 || !ro->base.calls || !cJSON_GetArraySize(ro->base.calls)) {
        cJSON *mi = cJSON_CreateObject();
        cJSON_AddStringToObject(mi, "type", "message");
        cJSON_AddStringToObject(mi, "id", ro->msg_id);
        cJSON_AddStringToObject(mi, "status", status_str);
        cJSON_AddStringToObject(mi, "role", "assistant");
        cJSON *cont = cJSON_CreateArray();
        cJSON *pt = cJSON_CreateObject();
        cJSON_AddStringToObject(pt, "type", "output_text");
        cJSON_AddStringToObject(pt, "text", ro->base.text.s ? ro->base.text.s : "");
        cJSON_AddItemToObject(pt, "annotations", cJSON_CreateArray());
        cJSON_AddItemToArray(cont, pt);
        cJSON_AddItemToObject(mi, "content", cont);
        cJSON_AddItemToArray(output, mi);
    }
    if (ro->base.calls) {
        int idx = 0;
        for (const cJSON *c = ro->base.calls->child; c; c = c->next, idx++) {
            const cJSON *f = cJSON_GetObjectItemCaseSensitive(c, "function");
            cJSON *fc = cJSON_CreateObject();
            char fcid[48]; snprintf(fcid, sizeof fcid, "fc_%d", idx);
            cJSON_AddStringToObject(fc, "type", "function_call");
            cJSON_AddStringToObject(fc, "id", fcid);
            cJSON_AddStringToObject(fc, "call_id", jstr(c, "id") ? jstr(c, "id") : fcid);
            cJSON_AddStringToObject(fc, "name", jstr(f, "name") ? jstr(f, "name") : "");
            cJSON_AddStringToObject(fc, "arguments", jstr(f, "arguments") ? jstr(f, "arguments") : "{}");
            cJSON_AddStringToObject(fc, "status", "completed");
            cJSON_AddItemToArray(output, fc);
        }
    }
    cJSON_AddItemToObject(resp, "output", output);
    cJSON_AddStringToObject(resp, "output_text", ro->base.text.s ? ro->base.text.s : "");
    if (r) {
        cJSON *u = cJSON_CreateObject();
        cJSON_AddNumberToObject(u, "input_tokens", r->prompt_tokens);
        cJSON *idets = cJSON_CreateObject();
        cJSON_AddNumberToObject(idets, "cached_tokens", r->cached_tokens);
        cJSON_AddItemToObject(u, "input_tokens_details", idets);
        cJSON_AddNumberToObject(u, "output_tokens", r->completion_tokens);
        cJSON_AddNumberToObject(u, "total_tokens", r->prompt_tokens + r->completion_tokens);
        cJSON_AddItemToObject(resp, "usage", u);
    }
    return resp;
}

static void resp_ensure_started(RespOut *ro) {
    if (ro->base.headers) return;
    cJSON *ev1 = cJSON_CreateObject();
    cJSON_AddItemToObject(ev1, "response", resp_build_object(ro, "in_progress", NULL));
    resp_sse_event(ro, "response.created", ev1);
    cJSON *ev2 = cJSON_CreateObject();
    cJSON_AddItemToObject(ev2, "response", resp_build_object(ro, "in_progress", NULL));
    resp_sse_event(ro, "response.in_progress", ev2);
}

static void resp_ensure_msg(RespOut *ro) {
    if (ro->msg_opened) return;
    resp_ensure_started(ro);
    ro->msg_opened = 1;
    cJSON *ev1 = cJSON_CreateObject(), *item = cJSON_CreateObject();
    cJSON_AddStringToObject(item, "type", "message");
    cJSON_AddStringToObject(item, "id", ro->msg_id);
    cJSON_AddStringToObject(item, "status", "in_progress");
    cJSON_AddStringToObject(item, "role", "assistant");
    cJSON_AddItemToObject(item, "content", cJSON_CreateArray());
    cJSON_AddNumberToObject(ev1, "output_index", ro->out_index);
    cJSON_AddItemToObject(ev1, "item", item);
    resp_sse_event(ro, "response.output_item.added", ev1);

    cJSON *ev2 = cJSON_CreateObject(), *part = cJSON_CreateObject();
    cJSON_AddStringToObject(part, "type", "output_text");
    cJSON_AddStringToObject(part, "text", "");
    cJSON_AddItemToObject(part, "annotations", cJSON_CreateArray());
    cJSON_AddStringToObject(ev2, "item_id", ro->msg_id);
    cJSON_AddNumberToObject(ev2, "output_index", ro->out_index);
    cJSON_AddNumberToObject(ev2, "content_index", 0);
    cJSON_AddItemToObject(ev2, "part", part);
    resp_sse_event(ro, "response.content_part.added", ev2);
}

static void resp_close_msg(RespOut *ro) {
    if (!ro->msg_opened || ro->msg_closed) return;
    ro->msg_closed = 1;
    const char *txt = ro->base.text.s ? ro->base.text.s : "";
    cJSON *ev1 = cJSON_CreateObject();
    cJSON_AddStringToObject(ev1, "item_id", ro->msg_id);
    cJSON_AddNumberToObject(ev1, "output_index", ro->out_index);
    cJSON_AddNumberToObject(ev1, "content_index", 0);
    cJSON_AddStringToObject(ev1, "text", txt);
    resp_sse_event(ro, "response.output_text.done", ev1);

    cJSON *ev2 = cJSON_CreateObject(), *part = cJSON_CreateObject();
    cJSON_AddStringToObject(part, "type", "output_text");
    cJSON_AddStringToObject(part, "text", txt);
    cJSON_AddItemToObject(part, "annotations", cJSON_CreateArray());
    cJSON_AddStringToObject(ev2, "item_id", ro->msg_id);
    cJSON_AddNumberToObject(ev2, "output_index", ro->out_index);
    cJSON_AddNumberToObject(ev2, "content_index", 0);
    cJSON_AddItemToObject(ev2, "part", part);
    resp_sse_event(ro, "response.content_part.done", ev2);

    cJSON *ev3 = cJSON_CreateObject(), *item = cJSON_CreateObject(), *cont = cJSON_CreateArray(), *pt = cJSON_CreateObject();
    cJSON_AddStringToObject(pt, "type", "output_text");
    cJSON_AddStringToObject(pt, "text", txt);
    cJSON_AddItemToObject(pt, "annotations", cJSON_CreateArray());
    cJSON_AddItemToArray(cont, pt);
    cJSON_AddStringToObject(item, "type", "message");
    cJSON_AddStringToObject(item, "id", ro->msg_id);
    cJSON_AddStringToObject(item, "status", "completed");
    cJSON_AddStringToObject(item, "role", "assistant");
    cJSON_AddItemToObject(item, "content", cont);
    cJSON_AddNumberToObject(ev3, "output_index", ro->out_index);
    cJSON_AddItemToObject(ev3, "item", item);
    resp_sse_event(ro, "response.output_item.done", ev3);
    ro->out_index++;
}

static void resp_cb_text(void *u, const char *s, size_t n) {
    RespOut *ro = (RespOut *)u;
    if (ro->base.dead || !n) return;
    buf_add(&ro->base.text, s, n);
    if (!ro->base.stream) return;
    resp_ensure_msg(ro);
    char *piece = (char *)malloc(n + 1);
    if (!piece) return;
    memcpy(piece, s, n); piece[n] = 0;
    cJSON *ev = cJSON_CreateObject();
    cJSON_AddStringToObject(ev, "item_id", ro->msg_id);
    cJSON_AddNumberToObject(ev, "output_index", ro->out_index);
    cJSON_AddNumberToObject(ev, "content_index", 0);
    cJSON_AddStringToObject(ev, "delta", piece);
    free(piece);
    resp_sse_event(ro, "response.output_text.delta", ev);
}

static void resp_cb_reasoning(void *u, const char *s, size_t n) {
    RespOut *ro = (RespOut *)u;
    if (ro->base.dead || !n) return;
    buf_add(&ro->base.reasoning, s, n);
    if (!ro->base.stream) return;
    resp_ensure_started(ro);
    char *piece = (char *)malloc(n + 1);
    if (!piece) return;
    memcpy(piece, s, n); piece[n] = 0;
    cJSON *ev = cJSON_CreateObject();
    cJSON_AddStringToObject(ev, "item_id", "rs_0");
    cJSON_AddNumberToObject(ev, "output_index", 0);
    cJSON_AddNumberToObject(ev, "summary_index", 0);
    cJSON_AddStringToObject(ev, "delta", piece);
    free(piece);
    resp_sse_event(ro, "response.reasoning_summary_text.delta", ev);
}

static void resp_cb_tool_call(void *u, int idx, const char *id, const char *name, const char *args) {
    RespOut *ro = (RespOut *)u;
    if (ro->base.dead) return;
    if (!ro->base.calls) ro->base.calls = cJSON_CreateArray();
    cJSON *c = cJSON_CreateObject(), *f = cJSON_CreateObject();
    cJSON_AddStringToObject(c, "id", id); cJSON_AddStringToObject(c, "type", "function");
    cJSON_AddStringToObject(f, "name", name); cJSON_AddStringToObject(f, "arguments", args);
    cJSON_AddItemToObject(c, "function", f);
    cJSON_AddItemToArray(ro->base.calls, c);
    if (!ro->base.stream) return;
    resp_close_msg(ro);
    resp_ensure_started(ro);
    char fcid[48]; snprintf(fcid, sizeof fcid, "fc_%d", idx);
    cJSON *ev1 = cJSON_CreateObject(), *it = cJSON_CreateObject();
    cJSON_AddStringToObject(it, "type", "function_call");
    cJSON_AddStringToObject(it, "id", fcid);
    cJSON_AddStringToObject(it, "call_id", id);
    cJSON_AddStringToObject(it, "name", name);
    cJSON_AddStringToObject(it, "arguments", "");
    cJSON_AddStringToObject(it, "status", "in_progress");
    cJSON_AddNumberToObject(ev1, "output_index", ro->out_index);
    cJSON_AddItemToObject(ev1, "item", it);
    resp_sse_event(ro, "response.output_item.added", ev1);

    cJSON *ev2 = cJSON_CreateObject();
    cJSON_AddStringToObject(ev2, "item_id", fcid);
    cJSON_AddNumberToObject(ev2, "output_index", ro->out_index);
    cJSON_AddStringToObject(ev2, "delta", args);
    resp_sse_event(ro, "response.function_call_arguments.delta", ev2);

    cJSON *ev3 = cJSON_CreateObject();
    cJSON_AddStringToObject(ev3, "item_id", fcid);
    cJSON_AddNumberToObject(ev3, "output_index", ro->out_index);
    cJSON_AddStringToObject(ev3, "arguments", args);
    resp_sse_event(ro, "response.function_call_arguments.done", ev3);

    cJSON *ev4 = cJSON_CreateObject(), *it2 = cJSON_CreateObject();
    cJSON_AddStringToObject(it2, "type", "function_call");
    cJSON_AddStringToObject(it2, "id", fcid);
    cJSON_AddStringToObject(it2, "call_id", id);
    cJSON_AddStringToObject(it2, "name", name);
    cJSON_AddStringToObject(it2, "arguments", args);
    cJSON_AddStringToObject(it2, "status", "completed");
    cJSON_AddNumberToObject(ev4, "output_index", ro->out_index);
    cJSON_AddItemToObject(ev4, "item", it2);
    resp_sse_event(ro, "response.output_item.done", ev4);
    ro->out_index++;
}

static int resp_cb_alive(void *u) {
    RespOut *ro = (RespOut *)u;
    if (ro->base.dead) return 0;
    double t = now_sec();
    if (ro->base.stream && !ro->base.headers) {
        resp_ensure_started(ro);
        ro->base.last_ping = t;
        if (ro->base.dead) return 0;
    }
    if (t - ro->base.last_check < 0.25) return 1;
    ro->base.last_check = t;
    if (peer_failed(ro->base.s)) { ro->base.dead = 1; return 0; }
    if (ro->base.stream && ro->base.headers && t - ro->base.last_ping >= 2.0) {
        ro->base.last_ping = t;
        write_raw(&ro->base, ": prefill\n\n", 11);
    }
    return !ro->base.dead;
}

static void do_responses(sock_t s, const ServerEngine *eng, Req *rq, long n) {
    double t0 = now_sec();
    char cur_model[1100]; int cur_jev = 0;
    model_state_get(cur_model, sizeof cur_model, &cur_jev);
    if (cur_jev) { respond_error(s, 400, 0, "this server runs a JEV decision model: use POST /v1/decide"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    cJSON *j = parse_request_json(rq);
    if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
    ChatRequest req;
    int not_found = 0;
    char err[256] = "";
    char *req_gbnf = NULL, *req_schema = NULL; int req_jobj = 0;
    if (parse_responses_api(j, &req, &not_found, err, sizeof err) ||
        extract_req_grammar(j, 2, &req_gbnf, &req_schema, &req_jobj, err, sizeof err)) {
        int st = not_found ? 404 : 400;
        respond_error(s, st, 0, err);
        free(req_gbnf); free(req_schema); free_rq(&req); cJSON_Delete(j);
        log_request(n, rq, st, NULL, now_sec() - t0);
        return;
    }
    int do_store = !cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(j, "store"));
    RespOut ro; memset(&ro, 0, sizeof ro);
    ro.base.request_start = t0;
    ro.base.s = s; ro.base.stream = req.stream; ro.base.model = cur_model; ro.base.created = (long)time(NULL);
    eng_lock();
    unsigned suffix = (unsigned)(rand() & 0xffff);
    eng_unlock();
    snprintf(ro.base.id, sizeof ro.base.id, "resp_%08lx%04x", (unsigned long)n * 2654435761ul + (unsigned long)time(NULL), suffix);
    snprintf(ro.msg_id, sizeof ro.msg_id, "msg_%08lx%04x", (unsigned long)n * 2654435761ul + (unsigned long)time(NULL), suffix);

    ChatSink sk = { &ro, resp_cb_text, resp_cb_reasoning, resp_cb_tool_call, resp_cb_alive };
    ChatResult res; memset(&res, 0, sizeof res);
    uint64_t pfx_chain[LPM_DEPTH];
    int pfx_depth = chat_req_prefix_chain(&req, pfx_chain);
    double queue_s = 0;
    Admission a = engine_enter_chat(s, &queue_s, pfx_chain, pfx_depth);
    if (a != ADMIT_OK) {
        int st = admission_error(s, a, 0);
        free(req_gbnf); free(req_schema); free_rq(&req); cJSON_Delete(j);
        log_request(n, rq, st, NULL, now_sec() - t0);
        return;
    }
    model_state_get(cur_model, sizeof cur_model, &cur_jev);
    int rc = 0;
    if (cur_jev) {
        engine_leave();
        respond_error(s, 400, 0, "this server runs a JEV decision model: use POST /v1/decide");
        log_request(n, rq, 400, NULL, now_sec() - t0);
        goto resp_cleanup;
    }
    vkllm_srv_set_req_grammar(req_gbnf, req_schema, req_jobj);
    rc = eng->chat(eng->user, &req, &sk, &res);
    vkllm_srv_set_req_grammar(NULL, NULL, 0);
    if (!rc && !res.status) engine_leave_chat(pfx_chain, pfx_depth);
    else engine_leave();

    int status = 200;
    if (res.status == 499) {
        status = 499;
    } else if (rc || res.status) {
        status = res.status ? res.status : 500;
        if (!ro.base.headers) respond_error(s, status, 0, res.error[0] ? res.error : "the request failed");
        else {
            cJSON *ev = cJSON_CreateObject();
            cJSON_AddStringToObject(ev, "message", res.error[0] ? res.error : "generation failed");
            resp_sse_event(&ro, "error", ev);
        }
    } else {
        const char *st_str = !strcmp(res.finish, "length") ? "incomplete" : "completed";
        cJSON *resp_obj = resp_build_object(&ro, st_str, &res);
        char *resp_str = cJSON_PrintUnformatted(resp_obj);
        if (do_store && resp_str) {
            /* Append assistant reply to stored transcript for previous_response_id continuation */
            cJSON *hist = cJSON_Duplicate(req.messages, 1);
            if (hist) {
                cJSON *am = cJSON_CreateObject();
                cJSON_AddStringToObject(am, "role", "assistant");
                cJSON_AddStringToObject(am, "content", ro.base.text.s ? ro.base.text.s : "");
                if (ro.base.calls && cJSON_GetArraySize(ro.base.calls)) {
                    cJSON *ncalls = cJSON_CreateArray();
                    for (const cJSON *c = ro.base.calls->child; c; c = c->next) {
                        const cJSON *f = cJSON_GetObjectItemCaseSensitive(c, "function");
                        cJSON *nc = cJSON_CreateObject();
                        cJSON_AddStringToObject(nc, "id", jstr(c, "id") ? jstr(c, "id") : "");
                        cJSON_AddStringToObject(nc, "name", jstr(f, "name") ? jstr(f, "name") : "");
                        cJSON_AddStringToObject(nc, "arguments", jstr(f, "arguments") ? jstr(f, "arguments") : "{}");
                        cJSON_AddItemToArray(ncalls, nc);
                    }
                    cJSON_AddItemToObject(am, "tool_calls", ncalls);
                }
                cJSON_AddItemToArray(hist, am);
                resp_store_put(ro.base.id, ro.base.created, hist, resp_str);
                cJSON_Delete(hist);
            }
        }
        if (ro.base.stream) {
            resp_close_msg(&ro);
            cJSON *ev = cJSON_CreateObject();
            cJSON_AddItemToObject(ev, "response", resp_obj);
            resp_sse_event(&ro, "response.completed", ev);
        } else {
            respond_json(s, 200, resp_obj);
        }
        free(resp_str);
    }
    log_request(n, rq, status, &res, now_sec() - t0);
resp_cleanup:
    vkllm_srv_set_req_grammar(NULL, NULL, 0);
    free(req_gbnf); free(req_schema);
    free(ro.base.text.s); free(ro.base.reasoning.s); cJSON_Delete(ro.base.calls);
    free_rq(&req); cJSON_Delete(j);
}


static void handle(sock_t s, const ServerEngine *eng, Req *rq, long n) {
    double t0 = now_sec();
    const char *p = rq->path;
    int is_post = !strcmp(rq->method, "POST");
    int is_get = !strcmp(rq->method, "GET");
    int mgmt = is_mgmt_route(p);
    if (!strcmp(rq->method, "OPTIONS")) {
        if (mgmt && !origin_allowed_for_mgmt(rq)) {
            respond_ex(s, 403, "text/plain", "forbidden", 9, 0);
            return;
        }
        respond_ex(s, 204, "text/plain", "", 0, !mgmt);
        return;
    }
    const char *wui = getenv("VKLLM_WEBUI");
    int webui_on = !(wui && !strcmp(wui, "0"));
    if (webui_on && is_get &&
        (!strcmp(p, "/") || !strcmp(p, "/index.html") ||
         !strcmp(p, "/app.css") || !strcmp(p, "/app.js") ||
         !strcmp(p, "/favicon.svg") || !strcmp(p, "/favicon.ico"))) {
        respond_webui_asset(s, rq);
        log_request(n, rq, 200, NULL, now_sec() - t0);
        return;
    }
    const char *key = getenv("VKLLM_API_KEY");
    int key_auth = 0;
    if (key && key[0] && strcmp(p, "/health")) {
        const char *a = rq->auth; if (ci_prefix(a, "bearer ")) a += 7;
        if (!ct_str_eq(a, key) && !ct_str_eq(rq->xkey, key)) {
            respond_error(s, 401, !strcmp(p, "/v1/messages"), "invalid API key");
            log_request(n, rq, 401, NULL, now_sec() - t0);
            return;
        }
        key_auth = 1;
    }
    if (mgmt && !key_auth && !origin_allowed_for_mgmt(rq)) {
        respond_ex(s, 403, "application/json",
                   "{\"error\":{\"message\":\"Cross-origin browser request blocked for local server security.\",\"type\":\"invalid_request_error\",\"code\":null}}",
                   139, 0);
        log_request(n, rq, 403, NULL, now_sec() - t0);
        return;
    }
    int scope_auth = eng->scoped_cache && key && key[0]; /* auth check above succeeded for both chat routes */
    if (!strcmp(p, "/health") || !strcmp(p, "/")) {
        char cur_model[1100]; int cur_jev = 0;
        model_state_get(cur_model, sizeof cur_model, &cur_jev);
        cJSON *j = cJSON_CreateObject();
        cJSON_AddStringToObject(j, "status", "ok"); cJSON_AddStringToObject(j, "model", cur_model); cJSON_AddStringToObject(j, "mode", cur_jev ? "decide" : "chat");
        vkllm_srv_health_extra(eng->user, j);
        respond_json(s, 200, j);
    } else if (!strcmp(p, "/v1/drives") && is_get) {
        if (!eng->import_model) { respond_error(s, 501, 0, "drive discovery is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        int status = 200;
        char *out = eng->import_model(eng->user, "drives", NULL, NULL, &status);
        if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
        else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to enumerate drives"); }
        free(out);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/library/roots") && is_post) {
        if (!eng->import_model) { respond_error(s, 501, 0, "library root management is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int status = 200;
        char *out = eng->import_model(eng->user, "roots", j, NULL, &status);
        if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
        else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to update library roots"); }
        free(out);
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/library/scan") && is_post) {
        if (!eng->import_model) { respond_error(s, 501, 0, "drive scanning is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int want_stream = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(j, "stream"));
        int status = 200;
        ImportStreamCtx ictx;
        memset(&ictx, 0, sizeof ictx);
        ictx.out.s = s;
        ictx.out.stream = want_stream;
        ictx.stream = want_stream;
        ictx.is_active_job = 0; /* client AbortController disconnect cancels via cb_alive without blocking pull/convert */
        ImportSink sink = { &ictx, imp_event, imp_cancelled, NULL, NULL };
        char *out = eng->import_model(eng->user, "scan", j, &sink, &status);
        if (want_stream) {
            if (!ictx.out.dead) {
                stream_headers(&ictx.out);
                const char *payload = out ? out : "{\"error\":\"scan failed\"}";
                Buf b = {0};
                buf_str(&b, "data: "); buf_str(&b, payload); buf_str(&b, "\n\ndata: [DONE]\n\n");
                if (!b.failed) write_raw(&ictx.out, b.s, b.n);
                free(b.s);
            }
        } else {
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to scan folders"); }
        }
        free(out);
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/models/hf_search") && is_post) {
        if (!eng->import_model) { respond_error(s, 501, 0, "model search is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        cJSON *j = parse_request_json(rq);
        if (!j) { respond_error(s, 400, 0, "the request body is not valid JSON"); log_request(n, rq, 400, NULL, now_sec() - t0); return; }
        int status = 200;
        char *out = eng->import_model(eng->user, "hf_search", j, NULL, &status);
        if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
        else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to search HuggingFace Hub"); }
        free(out);
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/library") && is_get) {
        if (!eng->list_library) { respond_error(s, 501, 0, "model library listing is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        int status = 200; double queue_s = 0;
        Admission a = engine_enter(s, &queue_s);
        if (a != ADMIT_OK) status = admission_error(s, a, 0);
        else {
            char *out = eng->list_library(eng->user, &status);
            engine_leave();
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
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
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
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
        respond_json_mgmt(s, 200, res);
        log_request(n, rq, 200, NULL, now_sec() - t0);
    } else if ((!strcmp(p, "/v1/models/convert") || !strcmp(p, "/v1/models/pull") ||
                !strcmp(p, "/v1/models/browse") || !strcmp(p, "/v1/models/lab")) && is_post) {
        if (!eng->import_model) { respond_error(s, 501, 0, "model import is not enabled on this server"); log_request(n, rq, 501, NULL, now_sec() - t0); return; }
        const char *action = !strcmp(p, "/v1/models/convert") ? "convert"
                           : !strcmp(p, "/v1/models/lab") ? "lab"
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
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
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
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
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
            if (out) respond_mgmt(s, status, "application/json", out, strlen(out));
            else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "failed to manage sessions"); }
            free(out);
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/chat/completions") && is_post) do_chat(s, eng, rq, 0, scope_auth, n);
    else if (!strcmp(p, "/v1/messages") && is_post) do_chat(s, eng, rq, 1, scope_auth, n);
    else if (!strcmp(p, "/v1/responses") && is_post) do_responses(s, eng, rq, n);
    else if (!strncmp(p, "/v1/responses/", 14) && (is_get || !strcmp(rq->method, "DELETE"))) {
        const char *rid = p + 14;
        if (is_get) {
            char *out = resp_store_get_json(rid);
            if (out) { respond(s, 200, "application/json", out, strlen(out)); free(out); log_request(n, rq, 200, NULL, now_sec() - t0); }
            else { respond_error(s, 404, 0, "response id not found"); log_request(n, rq, 404, NULL, now_sec() - t0); }
        } else {
            int ok = resp_store_delete(rid);
            if (ok) {
                cJSON *r = cJSON_CreateObject();
                cJSON_AddStringToObject(r, "id", rid);
                cJSON_AddStringToObject(r, "object", "response.deleted");
                cJSON_AddTrueToObject(r, "deleted");
                respond_json(s, 200, r);
                log_request(n, rq, 200, NULL, now_sec() - t0);
            } else {
                respond_error(s, 404, 0, "response id not found");
                log_request(n, rq, 404, NULL, now_sec() - t0);
            }
        }
    } else if (!strcmp(p, "/v1/embeddings") && is_post) {
        cJSON *j = parse_request_json(rq);
        int status = 200;
        if (!j) { status = 400; respond_error(s, status, 0, "the request body is not valid JSON"); }
        else {
            Admission a = engine_enter(s, NULL);
            if (a != ADMIT_OK) status = admission_error(s, a, 0);
            else {
                Out probe = {0}; probe.s = s;
                char *out = vkllm_srv_embeddings(eng->user, j, cb_alive, &probe, &status);
                engine_leave();
                if (status != 499) {
                    if (out) respond(s, status, "application/json", out, strlen(out));
                    else { status = status >= 400 ? status : 500; respond_error(s, status, 0, "embedding request failed"); }
                }
                free(out);
            }
        }
        cJSON_Delete(j);
        log_request(n, rq, status, NULL, now_sec() - t0);
    } else if (!strcmp(p, "/v1/messages/count_tokens") && is_post) {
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
        respond_error(s, strcmp(rq->method, "GET") && !is_post ? 405 : 404, 0, "not found: GET /health, GET /v1/models, GET /v1/library, POST /v1/models/load|convert|pull, GET/POST /v1/settings, GET /v1/sessions, POST /v1/sessions/save|load|delete, POST /v1/chat/prefill, POST /v1/chat/completions, POST /v1/responses, POST /v1/embeddings, POST /v1/messages, POST /v1/decide, POST /v1/audio/transcriptions, POST /v1/audio/speech");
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
