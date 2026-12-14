/* A small MCP server for the tool tests (stdio, one JSON message per line).
 *   fake_mcp                 serve: tools get_time, add, set_mode, remember, fail, env, slow, long
 *   fake_mcp --echo A B ...  print the arguments (a command tool)
 * It also does the awkward things real servers do: prints a line that is not JSON, lists its
 * tools over two pages, and asks the client a question (ping) before answering a call. */
#include "cJSON.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
static void sleep_s(int s) { Sleep((DWORD)s * 1000); }
#else
#include <unistd.h>
static void sleep_s(int s) { sleep((unsigned)s); }
#endif

static void send_msg(cJSON *m) {
    char *t = cJSON_PrintUnformatted(m);
    printf("%s\n", t); fflush(stdout);
    free(t); cJSON_Delete(m);
}
static cJSON *reply(const cJSON *id) {
    cJSON *r = cJSON_CreateObject();
    cJSON_AddStringToObject(r, "jsonrpc", "2.0");
    cJSON_AddItemToObject(r, "id", cJSON_Duplicate(id, 1));
    return r;
}
static cJSON *tool(const char *name, const char *desc, const char *schema) {
    cJSON *t = cJSON_CreateObject();
    cJSON_AddStringToObject(t, "name", name);
    cJSON_AddStringToObject(t, "description", desc);
    cJSON_AddItemToObject(t, "inputSchema", cJSON_Parse(schema));
    return t;
}
static cJSON *text_result(const char *text, int is_error) {
    cJSON *r = cJSON_CreateObject(), *c = cJSON_CreateArray(), *x = cJSON_CreateObject();
    cJSON_AddStringToObject(x, "type", "text");
    cJSON_AddStringToObject(x, "text", text);
    cJSON_AddItemToArray(c, x);
    cJSON_AddItemToObject(r, "content", c);
    if (is_error) cJSON_AddTrueToObject(r, "isError");
    return r;
}
static char line[1 << 20];

int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);   /* "\n" stays "\n": the tests compare the bytes, as on Linux */
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    if (argc > 1 && !strcmp(argv[1], "--echo")) {
        for (int i = 2; i < argc; i++) printf("%s%s", i > 2 ? " " : "", argv[i]);
        printf("\n");
        char buf[4096]; size_t n;   /* and whatever came in */
        while ((n = fread(buf, 1, sizeof buf, stdin)) > 0) fwrite(buf, 1, n, stdout);
        return argc > 2 && !strcmp(argv[2], "fail") ? 3 : 0;
    }
    printf("fake MCP server starting (this line is not JSON)\n"); fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        cJSON *m = cJSON_Parse(line);
        if (!m) continue;
        const cJSON *id = cJSON_GetObjectItem(m, "id"), *method = cJSON_GetObjectItem(m, "method");
        const char *me = cJSON_IsString(method) ? method->valuestring : "";
        if (!id) { cJSON_Delete(m); continue; }   /* notifications */
        cJSON *r = reply(id);
        if (!strcmp(me, "initialize")) {
            cJSON *res = cJSON_CreateObject();
            cJSON_AddStringToObject(res, "protocolVersion", "2025-06-18");
            cJSON_AddItemToObject(res, "capabilities", cJSON_Parse("{\"tools\":{}}"));
            cJSON_AddItemToObject(res, "serverInfo", cJSON_Parse("{\"name\":\"fake\",\"version\":\"1\"}"));
            cJSON_AddItemToObject(r, "result", res);
        } else if (!strcmp(me, "tools/list")) {
            const cJSON *cur = cJSON_GetObjectItem(cJSON_GetObjectItem(m, "params"), "cursor");
            cJSON *res = cJSON_CreateObject(), *tl = cJSON_CreateArray();
            if (!cJSON_IsString(cur)) {
                cJSON_AddItemToArray(tl, tool("get_time", "Current time in a time zone.",
                    "{\"type\":\"object\",\"properties\":{\"tz\":{\"type\":\"string\",\"description\":\"IANA zone, e.g. Asia/Tbilisi\"}},\"required\":[\"tz\"]}"));
                cJSON_AddItemToArray(tl, tool("add", "Adds two whole numbers.",
                    "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"}},\"required\":[\"a\",\"b\"]}"));
                cJSON_AddItemToArray(tl, tool("set_mode", "Sets the mode.",
                    "{\"type\":\"object\",\"properties\":{\"mode\":{\"type\":\"string\",\"enum\":[\"fast\",\"slow\"]},\"loud\":{\"type\":\"boolean\"},\"level\":{\"type\":\"number\"}},\"required\":[\"mode\"]}"));
                cJSON_AddStringToObject(res, "nextCursor", "page2");
            } else {
                cJSON_AddItemToArray(tl, tool("remember", "Stores facts.",
                    "{\"type\":\"object\",\"properties\":{\"facts\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"note\":{}}}"));
                cJSON_AddItemToArray(tl, tool("fail", "Always fails.", "{\"type\":\"object\",\"properties\":{}}"));
                cJSON_AddItemToArray(tl, tool("env", "Shows FAKE_VAR.", "{\"type\":\"object\"}"));
                cJSON_AddItemToArray(tl, tool("slow", "Waits.", "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"integer\"}}}"));
                cJSON_AddItemToArray(tl, tool("long", "A long answer.", "{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}}}"));
            }
            cJSON_AddItemToObject(res, "tools", tl);
            cJSON_AddItemToObject(r, "result", res);
        } else if (!strcmp(me, "tools/call")) {
            /* first a question to the client, which must answer it */
            send_msg(cJSON_Parse("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\",\"params\":{\"level\":\"info\",\"data\":\"working\"}}"));
            send_msg(cJSON_Parse("{\"jsonrpc\":\"2.0\",\"id\":\"srv-1\",\"method\":\"ping\"}"));
            char l2[4096];
            int answered = 0;
            if (fgets(l2, sizeof l2, stdin)) {
                cJSON *a = cJSON_Parse(l2);
                const cJSON *aid = cJSON_GetObjectItem(a, "id");
                answered = a && cJSON_IsString(aid) && !strcmp(aid->valuestring, "srv-1") && cJSON_GetObjectItem(a, "result");
                cJSON_Delete(a);
            }
            const cJSON *pa = cJSON_GetObjectItem(m, "params");
            const char *name = cJSON_GetObjectItem(pa, "name")->valuestring;
            const cJSON *args = cJSON_GetObjectItem(pa, "arguments");
            char out[1 << 16];
            int err = 0;
            if (!answered) { snprintf(out, sizeof out, "the client did not answer the ping"); err = 1; }
            else if (!strcmp(name, "get_time")) snprintf(out, sizeof out, "It is 21:30 in %s.", cJSON_GetObjectItem(args, "tz")->valuestring);
            else if (!strcmp(name, "add")) snprintf(out, sizeof out, "%d", (int)(cJSON_GetObjectItem(args, "a")->valuedouble + cJSON_GetObjectItem(args, "b")->valuedouble));
            else if (!strcmp(name, "fail")) { snprintf(out, sizeof out, "this tool always fails"); err = 1; }
            else if (!strcmp(name, "env")) { const char *v = getenv("FAKE_VAR"); snprintf(out, sizeof out, "FAKE_VAR=%s", v ? v : "(not set)"); }
            else if (!strcmp(name, "slow")) { sleep_s((int)cJSON_GetObjectItem(args, "s")->valuedouble); snprintf(out, sizeof out, "done"); }
            else if (!strcmp(name, "long")) {
                int n = (int)cJSON_GetObjectItem(args, "n")->valuedouble, k = 0;
                for (int i = 0; i < n && k < (int)sizeof out - 2; i++) out[k++] = 'a' + i % 26;
                out[k] = 0;
            } else { char *a = cJSON_PrintUnformatted(args); snprintf(out, sizeof out, "%s %s", name, a); free(a); }
            cJSON_AddItemToObject(r, "result", text_result(out, err));
        } else {
            cJSON *e = cJSON_CreateObject();
            cJSON_AddNumberToObject(e, "code", -32601);
            cJSON_AddStringToObject(e, "message", "method not found");
            cJSON_AddItemToObject(r, "error", e);
        }
        send_msg(r);
        cJSON_Delete(m);
    }
    return 0;
}
