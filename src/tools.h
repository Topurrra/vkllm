/* Tools for the model: programs it can call while answering.
 *
 * Tools come from MCP servers (the "mcpServers" part of a tools file, the same format Claude
 * Desktop, Claude Code and llama.cpp use) and from plain command-line programs ("commands").
 * The model sees them in its own format (Qwen3.5's chat template, or Qwen4's encoder)
 * and calls them like this:
 *
 *   <tool_call>
 *   <function=memory_recall>
 *   <parameter=query>
 *   how do we build the arm64 exe
 *   </parameter>
 *   </function>
 *   </tool_call>
 *
 * The call filter (cf_*) keeps the model inside that format while it writes a call: only
 * tool names and parameter names that exist, values of the right kind, and no end before
 * the required parameters are there. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "cJSON.h"
typedef struct Tools Tools;

typedef struct {
    const char *path;       /* the tools file (JSON) */
    int timeout_s;          /* the longest one tool call may take */
    int result_max;         /* longest tool answer passed to the model, in bytes */
    const char *log_path;   /* tool programs' error output and the messages exchanged ("" = none) */
    int quiet;
} ToolsOptions;

Tools *tools_load(const ToolsOptions *o);   /* NULL on error (the reason is printed) */
/* Tools defined by an API client (the server): an array of {"name", "description", "parameters" (or "input_schema")}. They are
   only described to the model and parsed from its answer (tools_prompt / tools_json / tools_parse, the call filter); the
   client runs them, tools_run does not work on them. */
Tools *tools_from_defs(const cJSON *defs);
void   tools_free(Tools *t);
int    tools_count(const Tools *t);
const char *tools_name(const Tools *t, int i);
int    tools_always_allowed(const Tools *t, int i);
/* The system text that describes the tools, exactly as Qwen3.5's chat template writes it
   ("# Tools ... </IMPORTANT>"). The caller frees it. */
char  *tools_prompt(const Tools *t);
/* One tool as json.dumps writes it: {"type": "function", "function": {...}}. Qwen4's encoder
   puts these lines in a different "# Tools" block (built in main.c, where the special tokens
   are known). The caller frees it. */
char  *tools_json(const Tools *t, int i);

/* ---- the call filter ---- */
typedef struct {
    int st, tool, param, li, nb, vt, nv, vdone, term;
    uint64_t given;
    char buf[136], vbuf[72];
} CallFilter;
void cf_init(CallFilter *f);
/* Feeds n more bytes of the call (the text after <tool_call>). Returns 0 if the call is still
   valid; -1 if not (f is then unusable: feed a copy to test a candidate). */
int  cf_feed(CallFilter *f, const Tools *t, const char *s, int n);
int  cf_done(const CallFilter *f);          /* complete: </tool_call> may come now */
int  cf_in_value(const CallFilter *f);      /* inside a free-text parameter value */

/* Bounded structural pilot. Starts is a necessary leading-byte set, not a
   token mask: 1 bounded, 0 ineligible/empty state, -1 wide. Piece is a second
   eligibility check on an already legal ID. */
int tools_grammar_head_supported(const Tools *t);
int cf_grammar_head_starts(const CallFilter *f, const Tools *t, unsigned char starts[256]);
int cf_grammar_head_piece(const CallFilter *f, const Tools *t, const char *s, int n);

/* ---- running calls ---- */
typedef struct { int tool; char *args; char *error; } ToolCall;   /* args: JSON object text */
/* Reads a call (the text between <tool_call> and </tool_call>). 0 on success; otherwise
   c->error says what is wrong (in words the model can act on). */
int   tools_parse(const Tools *t, const char *text, ToolCall *c);
/* Runs a parsed call and returns its answer (cut to result_max). The caller frees it. */
char *tools_run(Tools *t, const ToolCall *c, int *failed);
/* "memory_recall(query="...")" for showing the call to the user */
char *tools_summary(const Tools *t, const ToolCall *c, int max_len);
void  tools_call_free(ToolCall *c);
