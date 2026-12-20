#pragma once
#include "core/public/latency.h"
#include "core/public/chat_end.h"

/* Diagnostic state only. These do not decide protocol finish or generation policy. */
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

/* Reject invalid, partial, cancelled or anomalous completions before scoring history.
   Answer/tool timestamps passed here must already exclude HTTP wait time. */
void chat_latency_finish(AutoLatencyTurn *t, const ChatDelivery *d, int failed,
                         double prefill_s, double restore_s, double decode_s,
                         double answer_s, double tool_s);
AutoLatencyBook *request_history_begin(AutoLatencyTurn *initial);
void request_history_release(AutoLatencyBook *book);
int request_history_publish(const AutoLatencyTurn *turn);
const char *request_history_metric(AutoLatencyMetric metric);
const char *request_history_status(AutoLatencyStatus status);
