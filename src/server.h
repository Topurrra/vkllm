/* Local HTTP server (--serve): OpenAI, Anthropic and JEV endpoints over plain sockets (Winsock2 / POSIX), no libraries.
   server.c speaks HTTP and the two JSON dialects and knows nothing about the model; main.c supplies a ServerEngine.
   Requests are served one at a time (one model, one conversation state). */
#pragma once
#include <stddef.h>
#include "cJSON.h"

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
} ChatRequest;

/* Where the answer goes while it is written. All text is UTF-8. */
typedef struct {
    void *u;
    void (*text)(void *u, const char *s, size_t n);        /* a piece of the answer */
    void (*reasoning)(void *u, const char *s, size_t n);   /* a piece of the thinking */
    void (*tool_call)(void *u, int index, const char *id, const char *name, const char *args_json);   /* a finished call (after the text) */
    int  (*alive)(void *u);                                /* 0 = the client has gone: stop writing */
} ChatSink;

typedef struct {
    int status;              /* 0 / 200 = fine; else an HTTP status and \`error\` */
    char error[256];
    char finish[16];         /* stop | length | tool_calls */
    int prompt_tokens, completion_tokens, cached_tokens;
    double prefill_s, decode_s, ttft_s;
    double queue_s;          /* HTTP chat only: seconds waiting for the engine lock, before engine timing starts */
    /* All seconds. restore is cache selection/reset/restore. fresh_prefill is prompt work
       only; the legacy prefill duration may also include prefix checkpoint creation.
       The engine measures first_internal from engine entry; the HTTP wrapper converts
       to do_chat origin (including queue once), like first_answer/tool and total_s. */
    double restore_s, fresh_prefill_s, first_internal_s, total_s;
} ChatResult;

typedef struct {
    void *user;
    const char *model_id;
    int jev;                 /* a JEV decision model: /v1/decide works, chat does not */
    int max_slots;           /* conversation slots the engine keeps (1 = the old single-conversation behavior) */
    int (*chat)(void *user, const ChatRequest *rq, const ChatSink *sk, ChatResult *res);
    int (*count_tokens)(void *user, const ChatRequest *rq, int *n);          /* prompt length (-1 on error) */
    char *(*decide)(void *user, cJSON *body, int *status);                   /* the JSON text of the answer; the caller frees it */
} ServerEngine;

/* Listens on host:port (host "" = 127.0.0.1) and serves until the process is killed. Returns nonzero if it cannot start. */
int server_run(const char *host, int port, const ServerEngine *eng);
