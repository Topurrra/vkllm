/* Local HTTP server (--serve): OpenAI, Anthropic and JEV endpoints over plain sockets (Winsock2 / POSIX), no libraries.
   server.c speaks HTTP and the two JSON dialects and knows nothing about the model; main.c supplies a ServerEngine.
   Requests are served one at a time (one model, one conversation state). */
#pragma once
#include <stddef.h>
#include "cJSON.h"
#include "auto.h"

#define CHAT_CACHE_SCOPE_BYTES 32
#define SERVER_QUEUE_MAX 64
/* What a chat request asks for, whatever the API dialect (server.c normalizes both). */
typedef struct {
    cJSON *messages;         /* [{"role": system|user|assistant|tool, "content": "text", "tool_calls": [{"id", "name", "arguments": "<JSON text>"}], "tool_call_id"}] */
    cJSON *tools;            /* NULL, or [{"name", "description", "parameters": {JSON schema}}] */
    double temperature, top_p, presence_penalty;   /* < 0 (presence: has_presence = 0): not given, the settings of the server apply */
    int has_presence, top_k, max_tokens;           /* top_k < 0 / max_tokens <= 0: not given */
    long long seed;                                /* < 0: not given */
    char stop[8][64]; int nstop;
    char effort[16];         /* "" = the model's default, else off / none / low / medium / high / xhigh */
    int stream, want_reasoning;   /* want_reasoning: the client can show the model's thinking */
    int observe_json;            /* diagnose explicitly requested syntax, not schema enforcement */
    int latency_anthropic;       /* normalized transport identity, separate from prompt/template */
    const AutoLatencyBook *latency_book; /* borrowed only through engine chat callback */
    AutoLatencyStatus latency_lookup;
    uint64_t latency_generation;
    const unsigned char *cache_scope; /* authenticated loopback text chat only; borrowed for this engine callback */
} ChatRequest;

/* Where the answer goes while it is written. All text is UTF-8. */
typedef struct {
    void *u;
    void (*text)(void *u, const char *s, size_t n);        /* a piece of the answer */
    void (*reasoning)(void *u, const char *s, size_t n);   /* a piece of the thinking */
    void (*tool_call)(void *u, int index, const char *id, const char *name, const char *args_json);   /* a finished call (after the text) */
    int  (*alive)(void *u);                                /* 0 = the client has gone: stop writing */
} ChatSink;

/* Diagnostic state only. These do not decide protocol finish or generation policy. */
typedef enum {
    CHAT_END_UNSET, CHAT_END_EOS, CHAT_END_STOP_SEQUENCE, CHAT_END_BUDGET, CHAT_END_CONTEXT,
    CHAT_END_CANCELLED, CHAT_END_ERROR
} ChatEnd;
typedef enum {
    CHAT_OUTPUT_NONE, CHAT_OUTPUT_ANSWER, CHAT_OUTPUT_TOOL_ONLY, CHAT_OUTPUT_REASONING_ONLY,
    CHAT_OUTPUT_REASONING_EXHAUSTED, CHAT_OUTPUT_PARTIAL_STRUCTURED, CHAT_OUTPUT_STRUCTURED_UNKNOWN, CHAT_OUTPUT_INTERRUPTED_UTF8,
    CHAT_OUTPUT_INCOMPLETE_TOOL, CHAT_OUTPUT_CANCELLED, CHAT_OUTPUT_ERROR
} ChatOutput;
typedef enum {
    CHAT_JSON_NOT_REQUESTED, CHAT_JSON_MISSING, CHAT_JSON_VALID, CHAT_JSON_INCOMPLETE_OR_INVALID, CHAT_JSON_UNKNOWN
} ChatJson;
typedef struct {
    ChatEnd end;
    ChatOutput outcome;
    ChatJson json;
    int visible, reasoning, tools, incomplete_tool, interrupted_utf8, useful; /* UTF-8 field is a router-role bitset */
} ChatDelivery;
const char *chat_end_name(ChatEnd x);
const char *chat_output_name(ChatOutput x);
const char *chat_json_name(ChatJson x);

typedef struct {
    int status;              /* 0 / 200 = fine; else an HTTP status and \`error\` */
    char error[256];
    char finish[16];         /* stop | length | tool_calls */
    int prompt_tokens, completion_tokens, cached_tokens;
    double prefill_s, decode_s, ttft_s;
    double queue_s;          /* HTTP chat only: exclusive engine admission wait, separate from engine timing */
    /* All seconds. restore is cache selection/reset/restore. fresh_prefill is prompt work
       only; the legacy prefill duration may also include prefix checkpoint creation.
       The engine measures first_internal from engine entry; the HTTP wrapper converts
       to do_chat origin (including queue once), like first_answer/tool and total_s. */
    double restore_s, fresh_prefill_s, first_internal_s, total_s;
    double first_model_answer_s; /* model-routed answer only; legacy callback latency stays separate */
    ChatDelivery delivery;
    AutoLatencyTurn latency;         /* request-local scalar data; no model pointers after engine unlock */
    double latency_history_overhead, latency_restore_s;
} ChatResult;

typedef struct {
    void *user;
    const char *model_id;
    int jev;                 /* a JEV decision model: /v1/decide works, chat does not */
    int max_slots;           /* conversation slots the engine keeps (1 = the old single-conversation behavior) */
    int (*chat)(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res);
    int (*count_tokens)(void *user, const ChatRequest *rq, int *n);          /* prompt length (-1 on error) */
    char *(*decide)(void *user, cJSON *body, int *status);                   /* the JSON text of the answer; the caller frees it */
    int latency_history;         /* only with known runtime identity; snapshot before model lock */
    int scoped_cache;            /* the server permits authenticated loopback cache capabilities */
    int server_queue;            /* 0 legacy; 1..SERVER_QUEUE_MAX waiting, plus one serialized callback */
    /* Optional FIFO decision callback. Check alive at independent question boundaries.
       499 + NULL means known peer failure, no partial results or outgoing message. */
    char *(*decide_live)(void *user, cJSON *body, int *status, int (*alive)(void *), void *client);
} ServerEngine;

/* Reject invalid, partial, cancelled or anomalous completions before scoring history.
   Answer/tool timestamps passed here must already exclude HTTP wait time. */
void chat_latency_finish(AutoLatencyTurn *t, const ChatDelivery *d, int failed,
                         double prefill_s, double restore_s, double decode_s,
                         double answer_s, double tool_s);

/* Bundled cJSON's parse diagnostic has shared writes. Pilot server callers
   use this around parse (including tools_parse), not around engine work or I/O.
   No-op locking before FIFO startup / in CLI or legacy mode. */
void server_json_enter(void);
void server_json_leave(void);
cJSON *server_json_parse(const char *text);

/* Listens on host:port (host "" = 127.0.0.1) and serves until the process is killed. Returns nonzero if it cannot start. */
int server_run(const char *host, int port, const ServerEngine *eng);
