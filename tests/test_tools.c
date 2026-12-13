/* Tests of the tool code: the tools file, the MCP client (against tests/fake_mcp), command
 * tools, the call filter and the call reader.
 *   test_tools FAKE_MCP_PROGRAM WORK_DIR */
#include "tools.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("   FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* feeds a call in pieces of `step` bytes; returns 0 = valid so far, -1 = rejected, 1 = complete */
static int feed(const Tools *t, const char *s, int step) {
    CallFilter f; cf_init(&f);
    int n = (int)strlen(s);
    for (int i = 0; i < n; i += step) {
        int k = n - i < step ? n - i : step;
        if (cf_feed(&f, t, s + i, k)) return -1;
    }
    return cf_done(&f) ? 1 : 0;
}
static char *run(Tools *t, const char *call, int *failed) {
    ToolCall c;
    if (tools_parse(t, call, &c)) { char *e = c.error; c.error = NULL; tools_call_free(&c); *failed = 2; return e; }
    char *r = tools_run(t, &c, failed);
    tools_call_free(&c);
    return r;
}
static char *args_of(Tools *t, const char *call) {
    ToolCall c;
    if (tools_parse(t, call, &c)) { char *e = c.error; c.error = NULL; tools_call_free(&c); return e; }
    char *a = c.args; c.args = NULL; tools_call_free(&c);
    return a;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_tools FAKE_MCP WORK_DIR\n"); return 2; }
    char path[2048];
    snprintf(path, sizeof path, "%s/tools_test.json", argv[2]);
    FILE *f = fopen(path, "wb");
    fprintf(f,
        "{\n"
        "  \"mcpServers\": {\n"
        "    \"fake\": { \"command\": \"%s\", \"env\": { \"FAKE_VAR\": \"hello env\" } },\n"
        "    \"missing\": { \"command\": \"no-such-program-vkllm\" },\n"
        "    \"web\": { \"url\": \"https://example.com/mcp\" }\n"
        "  },\n"
        "  \"vkllm\": {\n"
        "    \"hide\": [\"long_hidden\"],\n"
        "    \"allow\": [\"get_time\"],\n"
        "    \"describe\": { \"add\": \"Adds a and b.\" },\n"
        "    \"commands\": {\n"
        "      \"say\": { \"description\": \"Says words.\", \"command\": \"%s\", \"args\": [\"--echo\", \"{text}\", \"n={n}\", \"{opt}\"],\n"
        "               \"parameters\": { \"text\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}, \"opt\": {\"type\": \"string\"} },\n"
        "               \"required\": [\"text\"], \"stdin\": \"in:{text}\" },\n"
        "      \"get_time\": { \"command\": \"%s\", \"args\": [\"--echo\", \"clash\"] }\n"
        "    }\n"
        "  }\n"
        "}\n", argv[1], argv[1], argv[1]);
    fclose(f);
    ToolsOptions o = {path, 2, 200, "", 1};
    printf("   (the messages about 'missing', 'web' and a second 'get_time' are expected)\n");
    Tools *t = tools_load(&o);
    CHECK(t != NULL, "tools_load failed");
    if (!t) return 1;
    /* fake: 8 tools over two pages; commands: say, and get_time renamed */
    CHECK(tools_count(t) == 10, "expected 10 tools, got %d", tools_count(t));
    int clash = 0;
    for (int i = 0; i < tools_count(t); i++) clash |= !strcmp(tools_name(t, i), "command_get_time");
    CHECK(clash, "the second get_time was not renamed");
    CHECK(tools_always_allowed(t, 0) && !tools_always_allowed(t, 1), "allow list");
    char *pr = tools_prompt(t);
    CHECK(strstr(pr, "{\"type\": \"function\", \"function\": {\"name\": \"add\", \"description\": \"Adds a and b.\", \"parameters\": "
                     "{\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}, \"b\": {\"type\": \"integer\"}}, \"required\": [\"a\", \"b\"]}}}") != NULL,
          "tools prompt: add is not written like Python's json.dumps");
    CHECK(!strncmp(pr, "# Tools\n\nYou have access to the following functions:\n\n<tools>\n{", 60), "tools prompt start");
    CHECK(strstr(pr, "</tools>\n\nIf you choose to call a function ONLY reply") != NULL, "tools prompt middle");
    free(pr);

    printf("   call filter\n");
    const char *good[] = {
        "\n<function=get_time>\n<parameter=tz>\nAsia/Tbilisi\n</parameter>\n</function>\n",
        "<function=add>\n<parameter=b>\n3\n</parameter>\n<parameter=a>\n-12\n</parameter>\n</function>",
        "<function=set_mode>\n<parameter=mode>\nfast\n</parameter>\n<parameter=level>\n2.5e-3\n</parameter>\n<parameter=loud>\ntrue\n</parameter>\n</function>",
        "<function=remember>\n<parameter=note>\nline 1 <b>bold</b> a</param b\n\nline 3\n</parameter>\n</function>",
        "<function=fail>\n</function>",
        "<function=remember>\n</function>",
        "<function=set_mode>\n<parameter=mode>\nslow\n</parameter>\n<parameter=loud>\nFalse\n</parameter>\n</function>",
    };
    for (int g = 0; g < 7; g++)
        for (int step = 1; step <= 7; step += 3)
            CHECK(feed(t, good[g], step) == 1, "valid call %d (pieces of %d) not accepted", g, step);
    CHECK(feed(t, "<function=get_time>\n<parameter=tz>\nAsia/Tb", 2) == 0, "unfinished call should be valid so far");
    const char *bad[] = {
        "<function=get_tim>",                                      /* no such tool */
        "<function=nothing",                                      /* no tool starts like that */
        "x<function=add>",                                         /* text before the call */
        "<function=get_time>\n</function>",                        /* required tz missing */
        "<function=add>\n<parameter=a>\nabc",                      /* not a number */
        "<function=add>\n<parameter=a>\n3.5",                      /* not a whole number */
        "<function=add>\n<parameter=a>\n3 4",                      /* two numbers */
        "<function=add>\n<parameter=a>\n</parameter>",             /* empty number */
        "<function=set_mode>\n<parameter=mode>\nmedium",           /* not an allowed value */
        "<function=set_mode>\n<parameter=loud>\nyes",              /* not true/false */
        "<function=get_time>\n<parameter=zone>",                   /* no such parameter */
        "<function=get_time>\n<parameter=tz>\na\n</parameter>\n<parameter=tz>",   /* twice */
        "<function=fail>\n</function>\nmore text",                 /* text after the call */
        "<function=fail>\n<parameter=",                            /* fail has no parameters */
    };
    for (int b = 0; b < 14; b++) CHECK(feed(t, bad[b], 1) == -1, "invalid call %d accepted: %s", b, bad[b]);

    printf("   reading calls\n");
    char *a = args_of(t, "<function=add>\n<parameter=b>\n3\n</parameter>\n<parameter=a>\n-12\n</parameter>\n</function>");
    CHECK(!strcmp(a, "{\"b\":3,\"a\":-12}"), "add args: %s", a); free(a);
    a = args_of(t, "<function=remember>\n<parameter=facts>\n[\"x\", \"y\"]\n</parameter>\n<parameter=note>\n  two\nlines \n</parameter>\n</function>");
    CHECK(!strcmp(a, "{\"facts\":[\"x\",\"y\"],\"note\":\"  two\\nlines \"}"), "remember args: %s", a); free(a);
    a = args_of(t, "<function=set_mode>\n<parameter=mode>\nslow\n</parameter>\n<parameter=loud>\nfalse\n</parameter>\n</function>");
    CHECK(!strcmp(a, "{\"mode\":\"slow\",\"loud\":false}"), "set_mode args: %s", a); free(a);
    a = args_of(t, "<function=set_mode>\n<parameter=mode>\nslow\n</parameter>\n<parameter=loud>\nTrue\n</parameter>\n</function>");
    CHECK(!strcmp(a, "{\"mode\":\"slow\",\"loud\":true}"), "set_mode args (True): %s", a); free(a);
    a = args_of(t, "<function=nope>\n</function>");
    CHECK(strstr(a, "no tool called 'nope'") && strstr(a, "get_time"), "unknown tool message: %s", a); free(a);
    a = args_of(t, "<function=get_time>\n</function>");
    CHECK(strstr(a, "needs these parameters: tz"), "missing parameter message: %s", a); free(a);
    a = args_of(t, "<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=c>\n2\n</parameter>\n</function>");
    CHECK(strstr(a, "has no parameter 'c'"), "unknown parameter message: %s", a); free(a);
    a = args_of(t, "<function=remember>\n<parameter=facts>\nnot json\n</parameter>\n</function>");
    CHECK(strstr(a, "must be a JSON array"), "bad JSON message: %s", a); free(a);

    printf("   running calls (MCP server and command)\n");
    int failed;
    char *r = run(t, "<function=get_time>\n<parameter=tz>\nAsia/Tbilisi\n</parameter>\n</function>", &failed);
    CHECK(!failed && !strcmp(r, "It is 21:30 in Asia/Tbilisi."), "get_time: [%s]", r); free(r);
    r = run(t, "<function=add>\n<parameter=a>\n40\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>", &failed);
    CHECK(!failed && !strcmp(r, "42"), "add: [%s]", r); free(r);
    r = run(t, "<function=fail>\n</function>", &failed);
    CHECK(failed == 1 && !strcmp(r, "Error: this tool always fails"), "fail: [%s]", r); free(r);
    r = run(t, "<function=env>\n</function>", &failed);
    CHECK(!failed && !strcmp(r, "FAKE_VAR=hello env"), "env: [%s]", r); free(r);
    r = run(t, "<function=long>\n<parameter=n>\n1000\n</parameter>\n</function>", &failed);
    CHECK(!strncmp(r, "abcdefghij", 10) && strstr(r, "[... cut here: the full answer had 1000 bytes"), "long answer not cut: [%.60s]", r); free(r);
    r = run(t, "<function=say>\n<parameter=text>\nhello world\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>", &failed);
    CHECK(!failed && !strcmp(r, "hello world n=3\nin:hello world"), "say: [%s]", r); free(r);
    r = run(t, "<function=say>\n<parameter=text>\nfail\n</parameter>\n</function>", &failed);
    CHECK(failed && strstr(r, "[exit code 3]"), "say fail: [%s]", r); free(r);
    double t0 = now_sec();
    r = run(t, "<function=slow>\n<parameter=s>\n5\n</parameter>\n</function>", &failed);
    CHECK(failed && strstr(r, "no answer from 'fake' within 2 s") && now_sec() - t0 < 4.5, "time-out: [%s] %.1f s", r, now_sec() - t0); free(r);
    r = run(t, "<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n1\n</parameter>\n</function>", &failed);
    CHECK(!failed && !strcmp(r, "2"), "after a time-out the server is started again: [%s]", r); free(r);
    tools_free(t);
    printf(fails ? "   %d FAILED\n" : "   all tool tests passed\n", fails);
    return fails ? 1 : 0;
}
