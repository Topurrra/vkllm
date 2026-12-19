/* Serialized binary inference over the existing bounded HTTP transport.
   Each active service owns one engine. Calls are synchronous. */
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct HttpExchange HttpExchange;
typedef struct {
    const char *name, *host, *token; /* token is borrowed, never logged */
    int port;
    size_t body_limit;
    void *state;
    int (*ready)(void *state); /* called concurrently, read-only */
    int (*accepts)(const char *path, const char *type); /* HTTP status or zero */
    void (*infer)(void *state, HttpExchange *, const char *path,
                  const char *type, const char *body, size_t size);
    const char *cancel_path;
} HttpService;

int http_service_run(const HttpService *service);
int http_cancelled(HttpExchange *x);
int http_started(const HttpExchange *x);
int http_begin(HttpExchange *x, int status, const char *type, uint64_t size,
               const char *extra_headers, double deadline); /* UINT64_MAX = multipart */
int http_write(HttpExchange *x, const void *data, size_t size, double deadline);
void http_error(HttpExchange *x, int status, const char *message);
void http_json(HttpExchange *x, int status, const char *json);
