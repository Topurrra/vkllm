/* Wave C1.1 & C1.2: Zero-dependency C23 GBNF & JSON-Schema Pushdown Automaton,
   Table-Driven Chat/Tool Format Registry, and Mistral [TOOL_CALLS] Parser.
   Owned by module "cli" (included by src/main.c). */
#pragma once

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"

/* ================================================================ C1.2: Table-Driven Tool Formats */

typedef enum {
    TOOL_FMT_NONE = 0,
    TOOL_FMT_QWEN_XML = 1,
    TOOL_FMT_GEMMA4 = 2,
    TOOL_FMT_LLAMA_JSON = 3,
    TOOL_FMT_MINICPM_XML = 4,
    TOOL_FMT_MISTRAL = 5
} ToolFormatKind;

typedef struct {
    ToolFormatKind kind;
    const char *name;
    int supports_call_filter;
    int supports_multi_call;
    const char *open_tag;
    const char *close_tag;
    const char *force_required_pfx;
} ToolFormatSpec;

static const ToolFormatSpec TOOL_FORMAT_TABLE[] = {
    { TOOL_FMT_NONE,        "none",        0, 0, NULL,               NULL,           NULL },
    { TOOL_FMT_QWEN_XML,    "qwen-xml",    1, 1, "<tool_call>",      "</tool_call>", "<tool_call>\n<function=" },
    { TOOL_FMT_GEMMA4,      "gemma4",      0, 1, "<|tool_call>",     "<tool_call|>", "<tool_call>\n<function=" },
    { TOOL_FMT_LLAMA_JSON,  "llama-json",  0, 0, "{",                "}",            "{\"name\": \"" },
    { TOOL_FMT_MINICPM_XML, "minicpm-xml", 0, 1, "<function name=\"","</function>",  "<function name=\"" },
    { TOOL_FMT_MISTRAL,     "mistral",     0, 1, "[TOOL_CALLS]",     NULL,           "[{\"name\": \"" }
};

static inline const ToolFormatSpec *tool_format_spec(ToolFormatKind k) {
    if ((int)k < 0 || (size_t)k >= sizeof(TOOL_FORMAT_TABLE) / sizeof(TOOL_FORMAT_TABLE[0]))
        return &TOOL_FORMAT_TABLE[0];
    return &TOOL_FORMAT_TABLE[k];
}

/* Convert one JSON tool call object {"name": "...", "arguments": {...}|"{...}"}
   into canonical <function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>. */
static char *gbnf_json_obj_to_qwen_call(const cJSON *obj) {
    if (!cJSON_IsObject(obj)) return NULL;
    const cJSON *fn = cJSON_GetObjectItemCaseSensitive(obj, "function");
    const cJSON *src = cJSON_IsObject(fn) ? fn : obj;
    const cJSON *nm = cJSON_GetObjectItemCaseSensitive(src, "name");
    if (!cJSON_IsString(nm) || !nm->valuestring || !nm->valuestring[0]) return NULL;
    const cJSON *args = cJSON_GetObjectItemCaseSensitive(src, "arguments");
    if (!args) args = cJSON_GetObjectItemCaseSensitive(src, "parameters");
    cJSON *parsed_args = NULL;
    if (cJSON_IsString(args) && args->valuestring) {
        parsed_args = cJSON_Parse(args->valuestring);
        if (cJSON_IsObject(parsed_args)) args = parsed_args;
    }
    size_t cap = 256, len = 0;
    char *out = (char *)malloc(cap);
    if (!out) { cJSON_Delete(parsed_args); return NULL; }
    out[0] = 0;
    #define GBNF_APP(str_, slen_) do { \
        size_t _n = (slen_); \
        if (len + _n + 1 > cap) { \
            while (len + _n + 1 > cap) cap *= 2; \
            char *_t = (char *)realloc(out, cap); \
            if (!_t) { free(out); cJSON_Delete(parsed_args); return NULL; } \
            out = _t; \
        } \
        memcpy(out + len, (str_), _n); len += _n; out[len] = 0; \
    } while (0)
    GBNF_APP("<function=", 10);
    GBNF_APP(nm->valuestring, strlen(nm->valuestring));
    GBNF_APP(">\n", 2);
    if (cJSON_IsObject(args)) {
        for (const cJSON *p = args->child; p; p = p->next) {
            if (!p->string) continue;
            GBNF_APP("<parameter=", 11);
            GBNF_APP(p->string, strlen(p->string));
            GBNF_APP(">\n", 2);
            if (cJSON_IsString(p) && p->valuestring) {
                GBNF_APP(p->valuestring, strlen(p->valuestring));
            } else {
                char *js = cJSON_PrintUnformatted(p);
                if (js) { GBNF_APP(js, strlen(js)); free(js); }
            }
            GBNF_APP("\n</parameter>\n", 14);
        }
    }
    GBNF_APP("</function>", 11);
    #undef GBNF_APP
    cJSON_Delete(parsed_args);
    return out;
}

/* Parse Mistral [TOOL_CALLS] payload (JSON array or single object) into 0..max_calls
   canonical <function=...> strings. Caller frees each returned out_calls[i]. */
static int mistral_calls_to_qwen(const char *buf, char **out_calls, int max_calls) {
    if (!buf || !out_calls || max_calls <= 0) return 0;
    const char *p = buf;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (!strncmp(p, "[TOOL_CALLS]", 12)) p += 12;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    /* Find start of JSON array or object */
    const char *start = p;
    while (*start && *start != '[' && *start != '{') start++;
    if (!*start) return 0;
    /* Strip trailing </s> or whitespace copy */
    size_t slen = strlen(start);
    while (slen > 0 && (start[slen - 1] == ' ' || start[slen - 1] == '\t' ||
                        start[slen - 1] == '\n' || start[slen - 1] == '\r')) slen--;
    if (slen >= 4 && !memcmp(start + slen - 4, "</s>", 4)) slen -= 4;
    char *copy = (char *)malloc(slen + 1);
    if (!copy) return 0;
    memcpy(copy, start, slen);
    copy[slen] = 0;
    cJSON *root = cJSON_Parse(copy);
    free(copy);
    if (!root) return 0;
    int n = 0;
    if (cJSON_IsArray(root)) {
        for (const cJSON *it = root->child; it && n < max_calls; it = it->next) {
            char *q = gbnf_json_obj_to_qwen_call(it);
            if (q) out_calls[n++] = q;
        }
    } else if (cJSON_IsObject(root)) {
        char *q = gbnf_json_obj_to_qwen_call(root);
        if (q) out_calls[n++] = q;
    }
    cJSON_Delete(root);
    return n;
}

/* ================================================================ C1.1: GBNF AST & Compiler */

enum {
    GBNF_EL_END = 0,
    GBNF_EL_RULE_REF = 1,
    GBNF_EL_CHAR_CLASS = 2
};

typedef struct {
    uint32_t lo, hi;
} GbnfRange;

typedef struct {
    uint8_t kind;      /* GBNF_EL_* */
    uint8_t negated;   /* for GBNF_EL_CHAR_CLASS */
    uint16_t rule_id;  /* for GBNF_EL_RULE_REF */
    uint32_t range_off;/* offset into grammar->ranges */
    uint16_t range_n;  /* number of GbnfRange entries */
} GbnfElem;

typedef struct {
    uint32_t elem_off; /* offset into grammar->elems (terminated by GBNF_EL_END) */
} GbnfAlt;

typedef struct {
    char *name;
    uint32_t alt_off;
    uint16_t alt_n;
    uint8_t defined;
} GbnfRule;

typedef struct {
    GbnfRule *rules;
    uint32_t n_rules, cap_rules;
    GbnfAlt *alts;
    uint32_t n_alts, cap_alts;
    GbnfElem *elems;
    uint32_t n_elems, cap_elems;
    GbnfRange *ranges;
    uint32_t n_ranges, cap_ranges;
    uint16_t root_rule;
} GbnfGrammar;

static void gbnf_grammar_free(GbnfGrammar *g) {
    if (!g) return;
    for (uint32_t i = 0; i < g->n_rules; i++) free(g->rules[i].name);
    free(g->rules);
    free(g->alts);
    free(g->elems);
    free(g->ranges);
    free(g);
}

/* Dynamic string builder local to gbnf_grammar.h */
typedef struct {
    char *s;
    size_t n, cap;
    int oom;
} GbnfSb;

static void gsb_add_n(GbnfSb *b, const char *s, size_t n) {
    if (b->oom || !s || !n) return;
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 512;
        while (nc < b->n + n + 1) nc *= 2;
        char *p = (char *)realloc(b->s, nc);
        if (!p) { b->oom = 1; return; }
        b->s = p; b->cap = nc;
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
static void gsb_add(GbnfSb *b, const char *s) { if (s) gsb_add_n(b, s, strlen(s)); }
static void gsb_ch(GbnfSb *b, char c) { gsb_add_n(b, &c, 1); }

/* Temporary builder structures used during GBNF parsing */
typedef struct {
    GbnfElem *v;
    uint32_t n, cap;
} GbnfSeqBuild;

typedef struct {
    GbnfSeqBuild *alts;
    uint32_t n, cap;
} GbnfRuleBuild;

typedef struct {
    const char *src;
    size_t pos;
    GbnfGrammar *g;
    GbnfRuleBuild *rb;
    uint32_t cap_rb;
    uint32_t synth_id;
    char *err;
    size_t err_cap;
    int failed;
} GbnfParser;

static void gp_err(GbnfParser *p, const char *msg) {
    if (p->failed) return;
    p->failed = 1;
    if (p->err && p->err_cap)
        snprintf(p->err, p->err_cap, "GBNF error at byte %zu: %s", p->pos, msg);
}

static int gp_find_or_add_rule(GbnfParser *p, const char *name, size_t nlen) {
    for (uint32_t i = 0; i < p->g->n_rules; i++) {
        if (strlen(p->g->rules[i].name) == nlen && !memcmp(p->g->rules[i].name, name, nlen))
            return (int)i;
    }
    if (p->g->n_rules >= 4096) { gp_err(p, "too many grammar rules (>4096)"); return -1; }
    if (p->g->n_rules == p->g->cap_rules) {
        uint32_t nc = p->g->cap_rules ? p->g->cap_rules * 2 : 64;
        GbnfRule *nr = (GbnfRule *)realloc(p->g->rules, sizeof(GbnfRule) * nc);
        GbnfRuleBuild *nb = (GbnfRuleBuild *)realloc(p->rb, sizeof(GbnfRuleBuild) * nc);
        if (!nr || !nb) { free(nr ? NULL : p->g->rules); gp_err(p, "out of memory"); return -1; }
        p->g->rules = nr; p->g->cap_rules = nc;
        p->rb = nb; p->cap_rb = nc;
    }
    uint32_t idx = p->g->n_rules++;
    memset(&p->g->rules[idx], 0, sizeof(GbnfRule));
    memset(&p->rb[idx], 0, sizeof(GbnfRuleBuild));
    p->g->rules[idx].name = (char *)malloc(nlen + 1);
    if (!p->g->rules[idx].name) { gp_err(p, "out of memory"); return -1; }
    memcpy(p->g->rules[idx].name, name, nlen);
    p->g->rules[idx].name[nlen] = 0;
    return (int)idx;
}

static int gp_add_synth_rule(GbnfParser *p) {
    char nm[48];
    snprintf(nm, sizeof nm, "__gbnf_%u", p->synth_id++);
    return gp_find_or_add_rule(p, nm, strlen(nm));
}

static uint32_t gp_add_range(GbnfParser *p, uint32_t lo, uint32_t hi) {
    if (p->g->n_ranges == p->g->cap_ranges) {
        uint32_t nc = p->g->cap_ranges ? p->g->cap_ranges * 2 : 256;
        GbnfRange *nr = (GbnfRange *)realloc(p->g->ranges, sizeof(GbnfRange) * nc);
        if (!nr) { gp_err(p, "out of memory"); return 0; }
        p->g->ranges = nr; p->g->cap_ranges = nc;
    }
    uint32_t idx = p->g->n_ranges++;
    p->g->ranges[idx].lo = lo;
    p->g->ranges[idx].hi = hi;
    return idx;
}

static void gseq_push(GbnfParser *p, GbnfSeqBuild *s, GbnfElem el) {
    if (p->failed) return;
    if (s->n == s->cap) {
        uint32_t nc = s->cap ? s->cap * 2 : 8;
        GbnfElem *nv = (GbnfElem *)realloc(s->v, sizeof(GbnfElem) * nc);
        if (!nv) { gp_err(p, "out of memory"); return; }
        s->v = nv; s->cap = nc;
    }
    s->v[s->n++] = el;
}

static void grb_push_alt(GbnfParser *p, int rule_id, GbnfSeqBuild seq) {
    if (p->failed || rule_id < 0) { free(seq.v); return; }
    GbnfRuleBuild *rb = &p->rb[rule_id];
    if (rb->n == rb->cap) {
        uint32_t nc = rb->cap ? rb->cap * 2 : 4;
        GbnfSeqBuild *na = (GbnfSeqBuild *)realloc(rb->alts, sizeof(GbnfSeqBuild) * nc);
        if (!na) { free(seq.v); gp_err(p, "out of memory"); return; }
        rb->alts = na; rb->cap = nc;
    }
    rb->alts[rb->n++] = seq;
}

static int gp_is_ident(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_';
}

static void gp_skip_ws(GbnfParser *p, int allow_nl) {
    for (;;) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') { p->pos++; continue; }
        if (c == '#') {
            while (p->src[p->pos] && p->src[p->pos] != '\n') p->pos++;
            continue;
        }
        if (allow_nl && c == '\n') { p->pos++; continue; }
        break;
    }
}

/* Peek whether skipping whitespace/comments/newlines leads to a new rule "ident ::=" */
static int gp_at_rule_def(const GbnfParser *p) {
    size_t i = p->pos;
    while (p->src[i] == ' ' || p->src[i] == '\t' || p->src[i] == '\r' || p->src[i] == '\n' || p->src[i] == '#') {
        if (p->src[i] == '#') { while (p->src[i] && p->src[i] != '\n') i++; }
        else i++;
    }
    size_t start = i;
    while (gp_is_ident(p->src[i])) i++;
    if (i == start) return 0;
    while (p->src[i] == ' ' || p->src[i] == '\t') i++;
    return p->src[i] == ':' && p->src[i + 1] == ':' && p->src[i + 2] == '=';
}

static int gp_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static uint32_t gp_read_utf8_cp(GbnfParser *p) {
    const unsigned char *s = (const unsigned char *)p->src + p->pos;
    unsigned char c = s[0];
    if (c < 0x80) { p->pos++; return c; }
    if ((c & 0xE0) == 0xC0 && (s[1] & 0xC0) == 0x80) {
        p->pos += 2;
        return ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        p->pos += 3;
        return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (uint32_t)(s[2] & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        p->pos += 4;
        return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
               ((uint32_t)(s[2] & 0x3F) << 6) | (uint32_t)(s[3] & 0x3F);
    }
    p->pos++;
    return c;
}

static uint32_t gp_read_char(GbnfParser *p) {
    char c = p->src[p->pos];
    if (c != '\\') return gp_read_utf8_cp(p);
    p->pos++;
    char e = p->src[p->pos++];
    switch (e) {
    case 'n': return '\n';
    case 'r': return '\r';
    case 't': return '\t';
    case 'b': return '\b';
    case 'f': return '\f';
    case '"': return '"';
    case '\\': return '\\';
    case '/': return '/';
    case ']': return ']';
    case '[': return '[';
    case '-': return '-';
    case 'x': {
        int h1 = gp_hex(p->src[p->pos]), h2 = h1 >= 0 ? gp_hex(p->src[p->pos + 1]) : -1;
        if (h1 < 0 || h2 < 0) { gp_err(p, "invalid \\xHH escape"); return 0; }
        p->pos += 2;
        return (uint32_t)((h1 << 4) | h2);
    }
    case 'u': {
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) {
            int h = gp_hex(p->src[p->pos + k]);
            if (h < 0) { gp_err(p, "invalid \\uXXXX escape"); return 0; }
            v = (v << 4) | (uint32_t)h;
        }
        p->pos += 4;
        if (v >= 0xD800 && v <= 0xDBFF && p->src[p->pos] == '\\' && p->src[p->pos + 1] == 'u') {
            uint32_t lo = 0;
            int ok = 1;
            for (int k = 0; k < 4; k++) {
                int h = gp_hex(p->src[p->pos + 2 + k]);
                if (h < 0) { ok = 0; break; }
                lo = (lo << 4) | (uint32_t)h;
            }
            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                p->pos += 6;
                v = 0x10000u + (((v - 0xD800u) << 10) | (lo - 0xDC00u));
            }
        }
        return v;
    }
    case 'U': {
        uint32_t v = 0;
        for (int k = 0; k < 8; k++) {
            int h = gp_hex(p->src[p->pos + k]);
            if (h < 0) { gp_err(p, "invalid \\UXXXXXXXX escape"); return 0; }
            v = (v << 4) | (uint32_t)h;
        }
        p->pos += 8;
        return v;
    }
    default: return (unsigned char)e;
    }
}

static void gp_parse_alts(GbnfParser *p, int rule_id, int in_group);

static void gp_apply_quant(GbnfParser *p, GbnfSeqBuild *seq, uint32_t atom_start) {
    char q = p->src[p->pos];
    if (q != '*' && q != '+' && q != '?' && q != '{') return;
    uint32_t atom_len = seq->n - atom_start;
    if (atom_len == 0) { gp_err(p, "quantifier with empty operand"); return; }

    /* Extract atom elements */
    GbnfElem *atom = (GbnfElem *)malloc(sizeof(GbnfElem) * atom_len);
    if (!atom) { gp_err(p, "out of memory"); return; }
    memcpy(atom, seq->v + atom_start, sizeof(GbnfElem) * atom_len);
    seq->n = atom_start;

    int min_rep = 0, max_rep = -1; /* -1 = unbounded */
    if (q == '*') { p->pos++; min_rep = 0; max_rep = -1; }
    else if (q == '+') { p->pos++; min_rep = 1; max_rep = -1; }
    else if (q == '?') { p->pos++; min_rep = 0; max_rep = 1; }
    else {
        p->pos++; /* '{' */
        gp_skip_ws(p, 0);
        if (!isdigit((unsigned char)p->src[p->pos])) { free(atom); gp_err(p, "expected integer in {m,n}"); return; }
        min_rep = 0;
        while (isdigit((unsigned char)p->src[p->pos])) {
            min_rep = min_rep * 10 + (p->src[p->pos++] - '0');
            if (min_rep > 64) min_rep = 64;
        }
        gp_skip_ws(p, 0);
        if (p->src[p->pos] == ',') {
            p->pos++;
            gp_skip_ws(p, 0);
            if (isdigit((unsigned char)p->src[p->pos])) {
                max_rep = 0;
                while (isdigit((unsigned char)p->src[p->pos])) {
                    max_rep = max_rep * 10 + (p->src[p->pos++] - '0');
                    if (max_rep > 64) max_rep = 64;
                }
            } else {
                max_rep = -1;
            }
            gp_skip_ws(p, 0);
        } else {
            max_rep = min_rep;
        }
        if (p->src[p->pos] != '}') { free(atom); gp_err(p, "expected '}' in quantifier"); return; }
        p->pos++;
        if (max_rep >= 0 && max_rep < min_rep) { free(atom); gp_err(p, "quantifier max < min"); return; }
    }

    /* Emit min_rep mandatory copies */
    for (int r = 0; r < min_rep; r++) {
        for (uint32_t k = 0; k < atom_len; k++) gseq_push(p, seq, atom[k]);
    }

    if (max_rep < 0) {
        /* Unbounded tail: S ::= atom S | "" */
        int sr = gp_add_synth_rule(p);
        if (sr >= 0) {
            p->g->rules[sr].defined = 1;
            GbnfSeqBuild a1 = {0}, a2 = {0};
            for (uint32_t k = 0; k < atom_len; k++) gseq_push(p, &a1, atom[k]);
            GbnfElem ref = { GBNF_EL_RULE_REF, 0, (uint16_t)sr, 0, 0 };
            gseq_push(p, &a1, ref);
            grb_push_alt(p, sr, a1);
            grb_push_alt(p, sr, a2);
            gseq_push(p, seq, ref);
        }
    } else if (max_rep > min_rep) {
        /* Bounded optional tail: chain of (max_rep - min_rep) optional steps:
           O_k ::= atom O_{k+1} | "" */
        int opt_n = max_rep - min_rep;
        int next_r = -1;
        for (int r = opt_n - 1; r >= 0; r--) {
            int sr = gp_add_synth_rule(p);
            if (sr < 0) break;
            p->g->rules[sr].defined = 1;
            GbnfSeqBuild a1 = {0}, a2 = {0};
            for (uint32_t k = 0; k < atom_len; k++) gseq_push(p, &a1, atom[k]);
            if (next_r >= 0) {
                GbnfElem nref = { GBNF_EL_RULE_REF, 0, (uint16_t)next_r, 0, 0 };
                gseq_push(p, &a1, nref);
            }
            grb_push_alt(p, sr, a1);
            grb_push_alt(p, sr, a2);
            next_r = sr;
        }
        if (next_r >= 0) {
            GbnfElem ref = { GBNF_EL_RULE_REF, 0, (uint16_t)next_r, 0, 0 };
            gseq_push(p, seq, ref);
        }
    }
    free(atom);
}

static void gp_parse_seq(GbnfParser *p, GbnfSeqBuild *seq, int in_group) {
    while (!p->failed) {
        gp_skip_ws(p, in_group);
        char c = p->src[p->pos];
        if (!c || c == '|') break;
        if (in_group && c == ')') break;
        if (!in_group && c == '\n') {
            /* Check if next non-blank line continues with '|' or starts a new rule */
            size_t save = p->pos;
            gp_skip_ws(p, 1);
            if (!p->src[p->pos] || p->src[p->pos] == '|' || gp_at_rule_def(p)) {
                p->pos = save;
                break;
            }
            /* Multi-line continuation of the same sequence */
            continue;
        }
        if (!in_group && gp_at_rule_def(p)) break;

        uint32_t atom_start = seq->n;
        if (c == '"') {
            p->pos++;
            while (p->src[p->pos] && p->src[p->pos] != '"') {
                uint32_t cp = gp_read_char(p);
                if (p->failed) return;
                uint32_t ro = gp_add_range(p, cp, cp);
                GbnfElem el = { GBNF_EL_CHAR_CLASS, 0, 0, ro, 1 };
                gseq_push(p, seq, el);
            }
            if (p->src[p->pos] != '"') { gp_err(p, "unterminated string literal"); return; }
            p->pos++;
        } else if (c == '[') {
            p->pos++;
            uint8_t neg = 0;
            if (p->src[p->pos] == '^') { neg = 1; p->pos++; }
            uint32_t ro = p->g->n_ranges;
            uint16_t rn = 0;
            while (p->src[p->pos] && p->src[p->pos] != ']') {
                uint32_t lo = gp_read_char(p);
                if (p->failed) return;
                uint32_t hi = lo;
                if (p->src[p->pos] == '-' && p->src[p->pos + 1] && p->src[p->pos + 1] != ']') {
                    p->pos++;
                    hi = gp_read_char(p);
                    if (p->failed) return;
                    if (hi < lo) { gp_err(p, "invalid character range (hi < lo)"); return; }
                }
                gp_add_range(p, lo, hi);
                rn++;
            }
            if (p->src[p->pos] != ']') { gp_err(p, "unterminated character class"); return; }
            p->pos++;
            GbnfElem el = { GBNF_EL_CHAR_CLASS, neg, 0, ro, rn };
            gseq_push(p, seq, el);
        } else if (c == '.') {
            p->pos++;
            uint32_t ro = gp_add_range(p, 0, 0);
            GbnfElem el = { GBNF_EL_CHAR_CLASS, 1, 0, ro, 1 };
            gseq_push(p, seq, el);
        } else if (c == '(') {
            p->pos++;
            int sr = gp_add_synth_rule(p);
            if (sr < 0) return;
            p->g->rules[sr].defined = 1;
            gp_parse_alts(p, sr, 1);
            if (p->failed) return;
            gp_skip_ws(p, 1);
            if (p->src[p->pos] != ')') { gp_err(p, "expected ')'"); return; }
            p->pos++;
            GbnfElem el = { GBNF_EL_RULE_REF, 0, (uint16_t)sr, 0, 0 };
            gseq_push(p, seq, el);
        } else if (gp_is_ident(c)) {
            size_t st = p->pos;
            while (gp_is_ident(p->src[p->pos])) p->pos++;
            int rid = gp_find_or_add_rule(p, p->src + st, p->pos - st);
            if (rid < 0) return;
            GbnfElem el = { GBNF_EL_RULE_REF, 0, (uint16_t)rid, 0, 0 };
            gseq_push(p, seq, el);
        } else {
            gp_err(p, "unexpected character in rule");
            return;
        }
        gp_apply_quant(p, seq, atom_start);
    }
}

static void gp_parse_alts(GbnfParser *p, int rule_id, int in_group) {
    for (;;) {
        GbnfSeqBuild seq = {0};
        gp_parse_seq(p, &seq, in_group);
        if (p->failed) { free(seq.v); return; }
        grb_push_alt(p, rule_id, seq);
        gp_skip_ws(p, in_group);
        if (!in_group && p->src[p->pos] == '\n') {
            size_t save = p->pos;
            gp_skip_ws(p, 1);
            if (p->src[p->pos] == '|') { p->pos++; continue; }
            p->pos = save;
            break;
        }
        if (p->src[p->pos] == '|') { p->pos++; continue; }
        break;
    }
}

static GbnfGrammar *gbnf_compile(const char *src, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!src || !src[0]) {
        if (err && err_cap) snprintf(err, err_cap, "empty GBNF grammar");
        return NULL;
    }
    GbnfGrammar *g = (GbnfGrammar *)calloc(1, sizeof(GbnfGrammar));
    if (!g) return NULL;
    GbnfParser p;
    memset(&p, 0, sizeof p);
    p.src = src; p.g = g; p.err = err; p.err_cap = err_cap;

    while (!p.failed) {
        gp_skip_ws(&p, 1);
        if (!p.src[p.pos]) break;
        size_t st = p.pos;
        while (gp_is_ident(p.src[p.pos])) p.pos++;
        if (p.pos == st) { gp_err(&p, "expected rule name"); break; }
        int rid = gp_find_or_add_rule(&p, p.src + st, p.pos - st);
        if (rid < 0) break;
        gp_skip_ws(&p, 0);
        if (p.src[p.pos] != ':' || p.src[p.pos + 1] != ':' || p.src[p.pos + 2] != '=') {
            gp_err(&p, "expected '::='");
            break;
        }
        p.pos += 3;
        g->rules[rid].defined = 1;
        gp_parse_alts(&p, rid, 0);
    }

    int root_id = -1;
    if (!p.failed) {
        for (uint32_t i = 0; i < g->n_rules; i++) {
            if (!g->rules[i].defined) {
                char msg[128];
                snprintf(msg, sizeof msg, "undefined rule '%.80s'", g->rules[i].name);
                gp_err(&p, msg);
                break;
            }
            if (!strcmp(g->rules[i].name, "root")) root_id = (int)i;
        }
        if (!p.failed && root_id < 0) gp_err(&p, "grammar must define a 'root' rule");
    }

    /* Flatten rule builders into contiguous alt & elem arrays */
    if (!p.failed) {
        g->root_rule = (uint16_t)root_id;
        uint32_t total_alts = 0, total_elems = 0;
        for (uint32_t i = 0; i < g->n_rules; i++) {
            total_alts += p.rb[i].n;
            for (uint32_t a = 0; a < p.rb[i].n; a++) total_elems += p.rb[i].alts[a].n + 1;
        }
        g->alts = (GbnfAlt *)malloc(sizeof(GbnfAlt) * (total_alts ? total_alts : 1));
        g->elems = (GbnfElem *)malloc(sizeof(GbnfElem) * (total_elems ? total_elems : 1));
        if (!g->alts || !g->elems) {
            gp_err(&p, "out of memory");
        } else {
            uint32_t ao = 0, eo = 0;
            for (uint32_t i = 0; i < g->n_rules; i++) {
                g->rules[i].alt_off = ao;
                g->rules[i].alt_n = (uint16_t)p.rb[i].n;
                for (uint32_t a = 0; a < p.rb[i].n; a++) {
                    g->alts[ao++].elem_off = eo;
                    GbnfSeqBuild *sb = &p.rb[i].alts[a];
                    if (sb->n) {
                        memcpy(g->elems + eo, sb->v, sizeof(GbnfElem) * sb->n);
                        eo += sb->n;
                    }
                    GbnfElem end_el = { GBNF_EL_END, 0, 0, 0, 0 };
                    g->elems[eo++] = end_el;
                }
            }
            g->n_alts = ao; g->cap_alts = ao;
            g->n_elems = eo; g->cap_elems = eo;
        }
    }

    for (uint32_t i = 0; i < g->n_rules; i++) {
        for (uint32_t a = 0; a < p.rb[i].n; a++) free(p.rb[i].alts[a].v);
        free(p.rb[i].alts);
    }
    free(p.rb);

    if (p.failed) {
        gbnf_grammar_free(g);
        return NULL;
    }
    return g;
}

/* ================================================================ C1.1: Zero-Malloc Byte-Level PDA */

#define GBNF_MAX_ITEMS   512
#define GBNF_MAX_FRAMES  2048
#define GBNF_MAX_DEPTH   96

typedef struct {
    uint16_t ret_rule;
    uint16_t ret_alt;
    uint16_t ret_pos;
    int32_t  parent;
} GbnfFrame;

typedef struct {
    uint16_t rule;
    uint16_t alt;
    uint16_t pos;
    int32_t  frame;
    uint32_t cp;
    uint8_t  utf8_need;
    uint8_t  utf8_got;
} GbnfItem;

typedef struct {
    GbnfItem items[GBNF_MAX_ITEMS];
    int n_items;
    GbnfFrame frames[GBNF_MAX_FRAMES];
    int n_frames;
} GbnfStateBuf;

typedef struct {
    const GbnfGrammar *g;
    GbnfStateBuf cur;
    /* Pre-allocated scratch buffers for zero-malloc gbnf_check_bytes & gbnf_accept_bytes */
    GbnfStateBuf tmp_a;
    GbnfStateBuf tmp_b;
    uint8_t first_bytes[256];
    int can_end;
} GbnfSampler;

static int gbnf_cp_matches(const GbnfGrammar *g, const GbnfElem *el, uint32_t cp) {
    int hit = 0;
    for (uint16_t i = 0; i < el->range_n; i++) {
        GbnfRange r = g->ranges[el->range_off + i];
        if (cp >= r.lo && cp <= r.hi) { hit = 1; break; }
    }
    return el->negated ? !hit : hit;
}

/* Mark which next raw UTF-8 bytes can start/continue a codepoint accepted by el */
static void gbnf_mark_first_bytes(const GbnfGrammar *g, const GbnfElem *el, uint8_t fb[256]) {
    if (!el->negated) {
        for (uint16_t i = 0; i < el->range_n; i++) {
            uint32_t lo = g->ranges[el->range_off + i].lo;
            uint32_t hi = g->ranges[el->range_off + i].hi;
            /* 1-byte ASCII: 0x00..0x7F */
            if (lo <= 0x7Fu) {
                uint32_t a = lo, b = hi < 0x7Fu ? hi : 0x7Fu;
                for (uint32_t c = a; c <= b; c++) fb[c] = 1;
            }
            /* 2-byte UTF-8: 0x80..0x7FF -> lead 0xC2..0xDF */
            if (hi >= 0x80u && lo <= 0x7FFu) {
                uint32_t a = lo > 0x80u ? lo : 0x80u;
                uint32_t b = hi < 0x7FFu ? hi : 0x7FFu;
                uint32_t l0 = 0xC0u | (a >> 6), l1 = 0xC0u | (b >> 6);
                for (uint32_t c = l0; c <= l1; c++) fb[c] = 1;
            }
            /* 3-byte UTF-8: 0x800..0xFFFF -> lead 0xE0..0xEF */
            if (hi >= 0x800u && lo <= 0xFFFFu) {
                uint32_t a = lo > 0x800u ? lo : 0x800u;
                uint32_t b = hi < 0xFFFFu ? hi : 0xFFFFu;
                uint32_t l0 = 0xE0u | (a >> 12), l1 = 0xE0u | (b >> 12);
                for (uint32_t c = l0; c <= l1; c++) fb[c] = 1;
            }
            /* 4-byte UTF-8: 0x10000..0x10FFFF -> lead 0xF0..0xF4 */
            if (hi >= 0x10000u) {
                uint32_t a = lo > 0x10000u ? lo : 0x10000u;
                uint32_t b = hi < 0x10FFFFu ? hi : 0x10FFFFu;
                uint32_t l0 = 0xF0u | (a >> 18), l1 = 0xF0u | (b >> 18);
                for (uint32_t c = l0; c <= l1; c++) fb[c] = 1;
            }
        }
    } else {
        for (uint32_t c = 0; c <= 0x7Fu; c++) {
            if (gbnf_cp_matches(g, el, c)) fb[c] = 1;
        }
        /* Negated classes almost always admit multi-byte UTF-8 lead bytes */
        for (uint32_t c = 0xC2u; c <= 0xF4u; c++) fb[c] = 1;
    }
}

static int gbnf_add_frame(GbnfStateBuf *sb, uint16_t ret_rule, uint16_t ret_alt, uint16_t ret_pos, int32_t parent) {
    /* Deduplicate existing frame */
    for (int i = 0; i < sb->n_frames; i++) {
        if (sb->frames[i].ret_rule == ret_rule && sb->frames[i].ret_alt == ret_alt &&
            sb->frames[i].ret_pos == ret_pos && sb->frames[i].parent == parent)
            return i;
    }
    if (sb->n_frames >= GBNF_MAX_FRAMES) return -2;
    int id = sb->n_frames++;
    sb->frames[id].ret_rule = ret_rule;
    sb->frames[id].ret_alt = ret_alt;
    sb->frames[id].ret_pos = ret_pos;
    sb->frames[id].parent = parent;
    return id;
}

static int gbnf_frame_depth(const GbnfStateBuf *sb, int32_t frame) {
    int d = 0;
    while (frame >= 0 && d <= GBNF_MAX_DEPTH) {
        frame = sb->frames[frame].parent;
        d++;
    }
    return d;
}

static void gbnf_add_item(GbnfStateBuf *sb, GbnfItem it) {
    for (int i = 0; i < sb->n_items; i++) {
        const GbnfItem *e = &sb->items[i];
        if (e->rule == it.rule && e->alt == it.alt && e->pos == it.pos && e->frame == it.frame &&
            e->utf8_need == it.utf8_need && e->utf8_got == it.utf8_got && e->cp == it.cp)
            return;
    }
    if (sb->n_items < GBNF_MAX_ITEMS) sb->items[sb->n_items++] = it;
}

/* Expand epsilon transitions (rule calls & rule exits) in-place in sb */
static void gbnf_expand(const GbnfGrammar *g, GbnfStateBuf *sb, int *out_can_end) {
    int can_end = 0;
    /* Worklist expansion over sb->items; items pushed at the end are also processed */
    for (int idx = 0; idx < sb->n_items; idx++) {
        GbnfItem it = sb->items[idx];
        if (it.utf8_need > 0) continue; /* mid-codepoint, cannot epsilon-transition */
        const GbnfRule *r = &g->rules[it.rule];
        uint32_t eoff = g->alts[r->alt_off + it.alt].elem_off;
        const GbnfElem *el = &g->elems[eoff + it.pos];
        if (el->kind == GBNF_EL_END) {
            if (it.frame < 0) {
                can_end = 1;
            } else {
                GbnfFrame fr = sb->frames[it.frame];
                GbnfItem next = { fr.ret_rule, fr.ret_alt, fr.ret_pos, fr.parent, 0, 0, 0 };
                gbnf_add_item(sb, next);
            }
        } else if (el->kind == GBNF_EL_RULE_REF) {
            if (gbnf_frame_depth(sb, it.frame) >= GBNF_MAX_DEPTH) continue;
            /* Tail-call optimization: if next element after this ref is GBNF_EL_END,
               reuse it.frame directly without pushing a stack frame! */
            int32_t nf = it.frame;
            if (g->elems[eoff + it.pos + 1].kind != GBNF_EL_END) {
                nf = gbnf_add_frame(sb, it.rule, it.alt, (uint16_t)(it.pos + 1), it.frame);
                if (nf == -2) continue;
            }
            const GbnfRule *callee = &g->rules[el->rule_id];
            for (uint16_t a = 0; a < callee->alt_n; a++) {
                GbnfItem next = { el->rule_id, a, 0, nf, 0, 0, 0 };
                gbnf_add_item(sb, next);
            }
        }
    }
    /* Compact sb->items to retain only terminal-consuming items (CHAR_CLASS or mid-UTF8) */
    int w = 0;
    for (int i = 0; i < sb->n_items; i++) {
        const GbnfItem *it = &sb->items[i];
        if (it->utf8_need > 0) { sb->items[w++] = *it; continue; }
        const GbnfRule *r = &g->rules[it->rule];
        uint32_t eoff = g->alts[r->alt_off + it->alt].elem_off;
        if (g->elems[eoff + it->pos].kind == GBNF_EL_CHAR_CLASS) sb->items[w++] = *it;
    }
    sb->n_items = w;
    if (out_can_end) *out_can_end = can_end;
}

/* Garbage-collect unreachable frames in sb so long generations never fill GBNF_MAX_FRAMES */
static void gbnf_compact_frames(GbnfStateBuf *sb) {
    if (sb->n_frames < GBNF_MAX_FRAMES / 2) return;
    int map[GBNF_MAX_FRAMES];
    for (int i = 0; i < sb->n_frames; i++) map[i] = -1;
    uint8_t used[GBNF_MAX_FRAMES];
    memset(used, 0, (size_t)sb->n_frames);
    for (int i = 0; i < sb->n_items; i++) {
        int32_t f = sb->items[i].frame;
        while (f >= 0 && !used[f]) { used[f] = 1; f = sb->frames[f].parent; }
    }
    int nf = 0;
    for (int i = 0; i < sb->n_frames; i++) {
        if (!used[i]) continue;
        map[i] = nf;
        sb->frames[nf] = sb->frames[i];
        nf++;
    }
    for (int i = 0; i < nf; i++) {
        if (sb->frames[i].parent >= 0) sb->frames[i].parent = map[sb->frames[i].parent];
    }
    for (int i = 0; i < sb->n_items; i++) {
        if (sb->items[i].frame >= 0) sb->items[i].frame = map[sb->items[i].frame];
    }
    sb->n_frames = nf;
}

static void gbnf_refresh_lookahead(GbnfSampler *s) {
    memset(s->first_bytes, 0, sizeof s->first_bytes);
    for (int i = 0; i < s->cur.n_items; i++) {
        const GbnfItem *it = &s->cur.items[i];
        if (it->utf8_need > 0) {
            for (int c = 0x80; c <= 0xBF; c++) s->first_bytes[c] = 1;
            continue;
        }
        const GbnfRule *r = &s->g->rules[it->rule];
        uint32_t eoff = s->g->alts[r->alt_off + it->alt].elem_off;
        const GbnfElem *el = &s->g->elems[eoff + it->pos];
        if (el->kind == GBNF_EL_CHAR_CLASS) gbnf_mark_first_bytes(s->g, el, s->first_bytes);
    }
}

static int gbnf_el_allows_lead_byte(const GbnfGrammar *g, const GbnfElem *el, uint8_t byte) {
    uint32_t lo = 0, hi = 0;
    if ((byte & 0xE0u) == 0xC0u && byte >= 0xC2u) {
        lo = (uint32_t)(byte & 0x1Fu) << 6; hi = lo | 0x3Fu;
    } else if ((byte & 0xF0u) == 0xE0u) {
        lo = (uint32_t)(byte & 0x0Fu) << 12; hi = lo | 0xFFFu;
    } else if ((byte & 0xF8u) == 0xF0u && byte <= 0xF4u) {
        lo = (uint32_t)(byte & 0x07u) << 18; hi = lo | 0x3FFFFu;
    } else return 0;
    if (el->negated) {
        for (uint16_t i = 0; i < el->range_n; i++) {
            GbnfRange r = g->ranges[el->range_off + i];
            if (r.lo <= lo && r.hi >= hi) return 0;
        }
        return 1;
    }
    for (uint16_t i = 0; i < el->range_n; i++) {
        GbnfRange r = g->ranges[el->range_off + i];
        if (r.lo <= hi && r.hi >= lo) return 1;
    }
    return 0;
}

/* Advance state buffer `src` by 1 raw byte into `dst` (with epsilon closure) */
static int gbnf_step_byte(const GbnfGrammar *g, const GbnfStateBuf *src, uint8_t byte,
                          GbnfStateBuf *dst, int *out_can_end) {
    dst->n_items = 0;
    dst->n_frames = src->n_frames;
    if (src->n_frames > 0) memcpy(dst->frames, src->frames, sizeof(GbnfFrame) * (size_t)src->n_frames);

    for (int i = 0; i < src->n_items; i++) {
        GbnfItem it = src->items[i];
        const GbnfRule *r = &g->rules[it.rule];
        uint32_t eoff = g->alts[r->alt_off + it.alt].elem_off;
        const GbnfElem *el = &g->elems[eoff + it.pos];
        if (el->kind != GBNF_EL_CHAR_CLASS) continue;

        if (it.utf8_need > 0) {
            if ((byte & 0xC0u) != 0x80u) continue;
            it.cp = (it.cp << 6) | (uint32_t)(byte & 0x3Fu);
            it.utf8_got++;
            if (it.utf8_got < it.utf8_need) {
                gbnf_add_item(dst, it);
            } else {
                /* Reject overlong encodings and surrogates */
                uint32_t cp = it.cp;
                int valid = (it.utf8_need == 2 && cp >= 0x80u) ||
                            (it.utf8_need == 3 && cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) ||
                            (it.utf8_need == 4 && cp >= 0x10000u && cp <= 0x10FFFFu);
                if (valid && gbnf_cp_matches(g, el, cp)) {
                    GbnfItem adv = { it.rule, it.alt, (uint16_t)(it.pos + 1), it.frame, 0, 0, 0 };
                    gbnf_add_item(dst, adv);
                }
            }
        } else {
            if (byte < 0x80u) {
                if (gbnf_cp_matches(g, el, (uint32_t)byte)) {
                    GbnfItem adv = { it.rule, it.alt, (uint16_t)(it.pos + 1), it.frame, 0, 0, 0 };
                    gbnf_add_item(dst, adv);
                }
            } else if (gbnf_el_allows_lead_byte(g, el, byte)) {
                if ((byte & 0xE0u) == 0xC0u && byte >= 0xC2u) {
                    GbnfItem part = { it.rule, it.alt, it.pos, it.frame, (uint32_t)(byte & 0x1Fu), 2, 1 };
                    gbnf_add_item(dst, part);
                } else if ((byte & 0xF0u) == 0xE0u) {
                    GbnfItem part = { it.rule, it.alt, it.pos, it.frame, (uint32_t)(byte & 0x0Fu), 3, 1 };
                    gbnf_add_item(dst, part);
                } else if ((byte & 0xF8u) == 0xF0u && byte <= 0xF4u) {
                    GbnfItem part = { it.rule, it.alt, it.pos, it.frame, (uint32_t)(byte & 0x07u), 4, 1 };
                    gbnf_add_item(dst, part);
                }
            }
        }
    }
    int ce = 0;
    gbnf_expand(g, dst, &ce);
    if (out_can_end) *out_can_end = ce;
    return dst->n_items > 0 || ce;
}

static void gbnf_sampler_reset(GbnfSampler *s) {
    if (!s || !s->g) return;
    s->cur.n_items = 0;
    s->cur.n_frames = 0;
    const GbnfRule *root = &s->g->rules[s->g->root_rule];
    for (uint16_t a = 0; a < root->alt_n; a++) {
        GbnfItem it = { s->g->root_rule, a, 0, -1, 0, 0, 0 };
        gbnf_add_item(&s->cur, it);
    }
    gbnf_expand(s->g, &s->cur, &s->can_end);
    gbnf_refresh_lookahead(s);
}

static GbnfSampler *gbnf_sampler_new(const GbnfGrammar *g) {
    if (!g) return NULL;
    GbnfSampler *s = (GbnfSampler *)calloc(1, sizeof(GbnfSampler));
    if (!s) return NULL;
    s->g = g;
    gbnf_sampler_reset(s);
    return s;
}

static void gbnf_sampler_free(GbnfSampler *s) { free(s); }

/* Zero-malloc dry-run check: does `bytes[0..len-1]` keep at least one valid PDA state? */
static int gbnf_check_bytes(GbnfSampler *s, const uint8_t *bytes, int len) {
    if (!s || !bytes || len <= 0) return 0;
    if (!s->first_bytes[bytes[0]]) return 0;
    const GbnfStateBuf *src = &s->cur;
    GbnfStateBuf *dst = &s->tmp_a;
    int ce = 0;
    for (int i = 0; i < len; i++) {
        if (!gbnf_step_byte(s->g, src, bytes[i], dst, &ce)) return 0;
        src = dst;
        dst = (dst == &s->tmp_a) ? &s->tmp_b : &s->tmp_a;
    }
    return src->n_items > 0 || ce;
}

/* Commit `bytes[0..len-1]` into sampler `s`. Returns 1 on success, 0 if rejected. */
static int gbnf_accept_bytes(GbnfSampler *s, const uint8_t *bytes, int len) {
    if (!s || !bytes || len <= 0) return 0;
    for (int i = 0; i < len; i++) {
        int ce = 0;
        if (!gbnf_step_byte(s->g, &s->cur, bytes[i], &s->tmp_a, &ce)) return 0;
        s->cur = s->tmp_a;
        s->can_end = ce;
        gbnf_compact_frames(&s->cur);
    }
    gbnf_refresh_lookahead(s);
    return 1;
}

/* Mask logits in-place before sampling. */
static void gbnf_mask_logits(GbnfSampler *s, const Tokenizer *tok, int V, int added0, int low_special,
                             const int *eos_ids, int n_eos, float *lg) {
    if (!s || !tok || !lg || V <= 0) return;
    int lim = added0 < V ? added0 : V;
    for (int i = 0; i < V; i++) {
        if (!isfinite(lg[i])) continue;
        int is_eos = 0;
        for (int e = 0; e < n_eos; e++) {
            if (eos_ids[e] == i) { is_eos = 1; break; }
        }
        if (is_eos) {
            if (!s->can_end) lg[i] = -INFINITY;
            continue;
        }
        if (i >= lim || (low_special && tok->is_special[i])) {
            lg[i] = -INFINITY;
            continue;
        }
        int len = 0;
        const uint8_t *b = tok_bytes(tok, i, &len);
        if (len <= 0 || !s->first_bytes[b[0]] || !gbnf_check_bytes(s, b, len))
            lg[i] = -INFINITY;
    }
}

/* ================================================================ C1.1: JSON-Schema -> GBNF Compiler */

static const char *GBNF_JSON_BASE =
    "ws ::= [ \\t\\n\\r]{0,16}\n"
    "json-char ::= [^\"\\\\\\x00-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
    "json-string ::= \"\\\"\" json-char* \"\\\"\"\n"
    "json-int ::= \"-\"? (\"0\" | [1-9] [0-9]{0,15})\n"
    "json-uint ::= \"0\" | [1-9] [0-9]{0,15}\n"
    "json-num ::= json-int (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n"
    "json-unum ::= json-uint (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n"
    "json-bool ::= \"true\" | \"false\"\n"
    "json-null ::= \"null\"\n"
    "json-value ::= json-object | json-array | json-string | json-num | json-bool | json-null\n"
    "json-pair ::= json-string ws \":\" ws json-value\n"
    "json-object ::= \"{\" ws (json-pair (ws \",\" ws json-pair)*)? ws \"}\"\n"
    "json-array ::= \"[\" ws (json-value (ws \",\" ws json-value)*)? ws \"]\"\n";

static GbnfGrammar *gbnf_compile_json_object(char *err, size_t err_cap) {
    GbnfSb sb = {0};
    gsb_add(&sb, "root ::= ws json-object ws\n");
    gsb_add(&sb, GBNF_JSON_BASE);
    if (sb.oom) { free(sb.s); if (err && err_cap) snprintf(err, err_cap, "out of memory"); return NULL; }
    GbnfGrammar *g = gbnf_compile(sb.s, err, err_cap);
    free(sb.s);
    return g;
}

typedef struct {
    const cJSON *root_schema;
    GbnfSb rules;
    uint32_t next_id;
    char *ref_keys[128];
    char *ref_rules[128];
    int n_refs;
    char *err;
    size_t err_cap;
    int failed;
} GbnfSchemaCtx;

static void gsc_err(GbnfSchemaCtx *c, const char *msg) {
    if (c->failed) return;
    c->failed = 1;
    if (c->err && c->err_cap) snprintf(c->err, c->err_cap, "JSON Schema error: %s", msg);
}

static void gsc_append_gbnf_literal(GbnfSb *sb, const char *text) {
    gsb_ch(sb, '"');
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        unsigned char ch = *p;
        if (ch == '"') gsb_add(sb, "\\\"");
        else if (ch == '\\') gsb_add(sb, "\\\\");
        else if (ch == '\n') gsb_add(sb, "\\n");
        else if (ch == '\r') gsb_add(sb, "\\r");
        else if (ch == '\t') gsb_add(sb, "\\t");
        else if (ch < 0x20) {
            char hex[8];
            snprintf(hex, sizeof hex, "\\x%02x", ch);
            gsb_add(sb, hex);
        } else gsb_ch(sb, (char)ch);
    }
    gsb_ch(sb, '"');
}

/* Append a GBNF literal matching the exact JSON-encoded form of a cJSON value */
static void gsc_append_json_const(GbnfSb *sb, const cJSON *v) {
    char *js = cJSON_PrintUnformatted(v);
    if (!js) { gsb_add(sb, "json-null"); return; }
    gsc_append_gbnf_literal(sb, js);
    free(js);
}

static const cJSON *gsc_resolve_ref(const cJSON *root, const char *ref) {
    if (!root || !ref) return NULL;
    if (strncmp(ref, "#/", 2) != 0) return NULL;
    const cJSON *cur = root;
    const char *p = ref + 2;
    while (*p && cur) {
        const char *sl = strchr(p, '/');
        size_t len = sl ? (size_t)(sl - p) : strlen(p);
        char seg[256];
        size_t w = 0;
        for (size_t i = 0; i < len && w + 1 < sizeof seg; i++) {
            if (p[i] == '~' && i + 1 < len && (p[i + 1] == '0' || p[i + 1] == '1')) {
                seg[w++] = p[i + 1] == '1' ? '/' : '~';
                i++;
            } else seg[w++] = p[i];
        }
        seg[w] = 0;
        cur = cJSON_GetObjectItemCaseSensitive(cur, seg);
        if (!sl) break;
        p = sl + 1;
    }
    return cur;
}

static void gsc_emit_node(GbnfSchemaCtx *c, const cJSON *sc, const char *rule_name, int depth);

static void gsc_emit_string(GbnfSchemaCtx *c, const cJSON *sc, const char *rule_name) {
    const cJSON *fmt = cJSON_GetObjectItemCaseSensitive(sc, "format");
    if (cJSON_IsString(fmt) && fmt->valuestring) {
        const char *f = fmt->valuestring;
        if (!strcmp(f, "date")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [0-9]{4} \"-\" [0-9]{2} \"-\" [0-9]{2} \"\\\"\"\n");
            return;
        }
        if (!strcmp(f, "time")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [0-9]{2} \":\" [0-9]{2} \":\" [0-9]{2} (\".\" [0-9]{1,6})? (\"Z\" | [+-] [0-9]{2} \":\" [0-9]{2})? \"\\\"\"\n");
            return;
        }
        if (!strcmp(f, "date-time")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [0-9]{4} \"-\" [0-9]{2} \"-\" [0-9]{2} [Tt ] [0-9]{2} \":\" [0-9]{2} \":\" [0-9]{2} (\".\" [0-9]{1,6})? (\"Z\" | [+-] [0-9]{2} \":\" [0-9]{2}) \"\\\"\"\n");
            return;
        }
        if (!strcmp(f, "uuid")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"\n");
            return;
        }
        if (!strcmp(f, "ipv4")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [0-9]{1,3} \".\" [0-9]{1,3} \".\" [0-9]{1,3} \".\" [0-9]{1,3} \"\\\"\"\n");
            return;
        }
        if (!strcmp(f, "email")) {
            gsb_add(&c->rules, rule_name);
            gsb_add(&c->rules, " ::= \"\\\"\" [a-zA-Z0-9._%+-]+ \"@\" [a-zA-Z0-9.-]+ \".\" [a-zA-Z]{2,12} \"\\\"\"\n");
            return;
        }
    }
    const cJSON *jmin = cJSON_GetObjectItemCaseSensitive(sc, "minLength");
    const cJSON *jmax = cJSON_GetObjectItemCaseSensitive(sc, "maxLength");
    int minl = cJSON_IsNumber(jmin) ? (int)jmin->valuedouble : 0;
    int maxl = cJSON_IsNumber(jmax) ? (int)jmax->valuedouble : -1;
    if (minl < 0) minl = 0;
    if (minl > 64) minl = 64;
    if (maxl >= 0 && maxl < minl) maxl = minl;
    if (maxl > 64) maxl = 64;
    gsb_add(&c->rules, rule_name);
    if (minl == 0 && maxl < 0) {
        gsb_add(&c->rules, " ::= json-string\n");
    } else if (maxl < 0) {
        char buf[96];
        snprintf(buf, sizeof buf, " ::= \"\\\"\" json-char{%d,} \"\\\"\"\n", minl);
        gsb_add(&c->rules, buf);
    } else {
        char buf[96];
        snprintf(buf, sizeof buf, " ::= \"\\\"\" json-char{%d,%d} \"\\\"\"\n", minl, maxl);
        gsb_add(&c->rules, buf);
    }
}

static void gsc_emit_array(GbnfSchemaCtx *c, const cJSON *sc, const char *rule_name, int depth) {
    const cJSON *pfx = cJSON_GetObjectItemCaseSensitive(sc, "prefixItems");
    const cJSON *items = cJSON_GetObjectItemCaseSensitive(sc, "items");
    const cJSON *jmin = cJSON_GetObjectItemCaseSensitive(sc, "minItems");
    const cJSON *jmax = cJSON_GetObjectItemCaseSensitive(sc, "maxItems");
    int min_it = cJSON_IsNumber(jmin) ? (int)jmin->valuedouble : 0;
    int max_it = cJSON_IsNumber(jmax) ? (int)jmax->valuedouble : -1;
    if (min_it < 0) min_it = 0;
    if (min_it > 32) min_it = 32;
    if (max_it >= 0 && max_it > 64) max_it = 64;

    if (cJSON_IsArray(pfx) && cJSON_GetArraySize(pfx) > 0) {
        int np = cJSON_GetArraySize(pfx);
        char pnames[32][40];
        if (np > 32) np = 32;
        for (int i = 0; i < np; i++) {
            snprintf(pnames[i], sizeof pnames[i], "r%u", c->next_id++);
            gsc_emit_node(c, cJSON_GetArrayItem(pfx, i), pnames[i], depth + 1);
        }
        gsb_add(&c->rules, rule_name);
        gsb_add(&c->rules, " ::= \"[\" ws ");
        for (int i = 0; i < np; i++) {
            if (i) gsb_add(&c->rules, " ws \",\" ws ");
            gsb_add(&c->rules, pnames[i]);
        }
        gsb_add(&c->rules, " ws \"]\"\n");
        return;
    }

    char item_rule[40] = "json-value";
    if (items && (cJSON_IsObject(items) || cJSON_IsBool(items))) {
        snprintf(item_rule, sizeof item_rule, "r%u", c->next_id++);
        gsc_emit_node(c, items, item_rule, depth + 1);
    }
    gsb_add(&c->rules, rule_name);
    if (min_it == 0 && max_it < 0) {
        gsb_add(&c->rules, " ::= \"[\" ws (");
        gsb_add(&c->rules, item_rule);
        gsb_add(&c->rules, " (ws \",\" ws ");
        gsb_add(&c->rules, item_rule);
        gsb_add(&c->rules, ")*)? ws \"]\"\n");
    } else if (max_it == 0) {
        gsb_add(&c->rules, " ::= \"[\" ws \"]\"\n");
    } else if (min_it == 0 && max_it > 0) {
        char buf[128];
        gsb_add(&c->rules, " ::= \"[\" ws (");
        gsb_add(&c->rules, item_rule);
        if (max_it > 1) {
            snprintf(buf, sizeof buf, " (ws \",\" ws %s){0,%d}", item_rule, max_it - 1);
            gsb_add(&c->rules, buf);
        }
        gsb_add(&c->rules, ")? ws \"]\"\n");
    } else {
        /* min_it >= 1 */
        char buf[128];
        gsb_add(&c->rules, " ::= \"[\" ws ");
        gsb_add(&c->rules, item_rule);
        if (max_it < 0) {
            if (min_it > 1) {
                snprintf(buf, sizeof buf, " (ws \",\" ws %s){%d,}", item_rule, min_it - 1);
                gsb_add(&c->rules, buf);
            } else {
                gsb_add(&c->rules, " (ws \",\" ws ");
                gsb_add(&c->rules, item_rule);
                gsb_add(&c->rules, ")*");
            }
        } else {
            int rem_min = min_it - 1;
            int rem_max = max_it > min_it ? max_it - 1 : rem_min;
            if (rem_max > 0) {
                snprintf(buf, sizeof buf, " (ws \",\" ws %s){%d,%d}", item_rule, rem_min, rem_max);
                gsb_add(&c->rules, buf);
            }
        }
        gsb_add(&c->rules, " ws \"]\"\n");
    }
}

static void gsc_emit_object(GbnfSchemaCtx *c, const cJSON *sc, const char *rule_name, int depth) {
    const cJSON *props = cJSON_GetObjectItemCaseSensitive(sc, "properties");
    const cJSON *req = cJSON_GetObjectItemCaseSensitive(sc, "required");
    const cJSON *addp = cJSON_GetObjectItemCaseSensitive(sc, "additionalProperties");
    int allow_extra = !(addp && cJSON_IsFalse(addp));

    /* Collect unique properties (in properties order, plus any required key absent from properties) */
    const char *pkeys[128];
    const cJSON *pschemas[128];
    uint8_t preq[128];
    int M = 0;

    if (cJSON_IsObject(props)) {
        for (const cJSON *pr = props->child; pr && M < 128; pr = pr->next) {
            if (!pr->string) continue;
            pkeys[M] = pr->string;
            pschemas[M] = pr;
            preq[M] = 0;
            if (cJSON_IsArray(req)) {
                for (const cJSON *rq = req->child; rq; rq = rq->next) {
                    if (cJSON_IsString(rq) && rq->valuestring && !strcmp(rq->valuestring, pr->string)) {
                        preq[M] = 1; break;
                    }
                }
            }
            M++;
        }
    }
    if (cJSON_IsArray(req)) {
        for (const cJSON *rq = req->child; rq && M < 128; rq = rq->next) {
            if (!cJSON_IsString(rq) || !rq->valuestring) continue;
            int found = 0;
            for (int i = 0; i < M; i++) if (!strcmp(pkeys[i], rq->valuestring)) { found = 1; break; }
            if (!found) {
                pkeys[M] = rq->string ? rq->valuestring : rq->valuestring;
                pschemas[M] = NULL;
                preq[M] = 1;
                M++;
            }
        }
    }

    char extra_rule[40] = "";
    if (allow_extra) {
        if (addp && cJSON_IsObject(addp)) {
            char vrule[40];
            snprintf(vrule, sizeof vrule, "r%u", c->next_id++);
            gsc_emit_node(c, addp, vrule, depth + 1);
            snprintf(extra_rule, sizeof extra_rule, "r%u", c->next_id++);
            gsb_add(&c->rules, extra_rule);
            gsb_add(&c->rules, " ::= json-string ws \":\" ws ");
            gsb_add(&c->rules, vrule);
            gsb_ch(&c->rules, '\n');
        } else if (M == 0 || (addp && cJSON_IsTrue(addp))) {
            snprintf(extra_rule, sizeof extra_rule, "json-pair");
        }
    }

    if (M == 0) {
        gsb_add(&c->rules, rule_name);
        if (extra_rule[0]) {
            gsb_add(&c->rules, " ::= \"{\" ws (");
            gsb_add(&c->rules, extra_rule);
            gsb_add(&c->rules, " (ws \",\" ws ");
            gsb_add(&c->rules, extra_rule);
            gsb_add(&c->rules, ")*)? ws \"}\"\n");
        } else {
            gsb_add(&c->rules, " ::= \"{\" ws \"}\"\n");
        }
        return;
    }

    /* Emit property pair rules prop_0 .. prop_{M-1} */
    char pnames[128][40];
    for (int i = 0; i < M; i++) {
        char vrule[40] = "json-value";
        if (pschemas[i]) {
            snprintf(vrule, sizeof vrule, "r%u", c->next_id++);
            gsc_emit_node(c, pschemas[i], vrule, depth + 1);
        }
        snprintf(pnames[i], sizeof pnames[i], "r%u", c->next_id++);
        gsb_add(&c->rules, pnames[i]);
        gsb_add(&c->rules, " ::= ");
        cJSON *kstr = cJSON_CreateString(pkeys[i]);
        gsc_append_json_const(&c->rules, kstr);
        cJSON_Delete(kstr);
        gsb_add(&c->rules, " ws \":\" ws ");
        gsb_add(&c->rules, vrule);
        gsb_ch(&c->rules, '\n');
    }

    /* Build linear head_k / tail_k rules for exact comma placement across required & optional keys */
    uint8_t req_after[129];
    req_after[M] = 0;
    for (int i = M - 1; i >= 0; i--) req_after[i] = req_after[i + 1] || preq[i];

    char tail_r[129][40];
    char head_r[129][40];
    /* Base case k = M */
    snprintf(tail_r[M], sizeof tail_r[M], "r%u", c->next_id++);
    gsb_add(&c->rules, tail_r[M]);
    if (extra_rule[0]) {
        gsb_add(&c->rules, " ::= (ws \",\" ws ");
        gsb_add(&c->rules, extra_rule);
        gsb_add(&c->rules, ")*\n");
    } else {
        gsb_add(&c->rules, " ::= \"\"\n");
    }

    for (int k = M - 1; k >= 0; k--) {
        snprintf(tail_r[k], sizeof tail_r[k], "r%u", c->next_id++);
        snprintf(head_r[k], sizeof head_r[k], "r%u", c->next_id++);
        if (preq[k]) {
            /* Required property k */
            gsb_add(&c->rules, tail_r[k]);
            gsb_add(&c->rules, " ::= ws \",\" ws ");
            gsb_add(&c->rules, pnames[k]);
            gsb_ch(&c->rules, ' ');
            gsb_add(&c->rules, tail_r[k + 1]);
            gsb_ch(&c->rules, '\n');

            gsb_add(&c->rules, head_r[k]);
            gsb_add(&c->rules, " ::= ");
            gsb_add(&c->rules, pnames[k]);
            gsb_ch(&c->rules, ' ');
            gsb_add(&c->rules, tail_r[k + 1]);
            gsb_ch(&c->rules, '\n');
        } else {
            /* Optional property k */
            gsb_add(&c->rules, tail_r[k]);
            gsb_add(&c->rules, " ::= (ws \",\" ws ");
            gsb_add(&c->rules, pnames[k]);
            gsb_add(&c->rules, ")? ");
            gsb_add(&c->rules, tail_r[k + 1]);
            gsb_ch(&c->rules, '\n');

            if (req_after[k + 1]) {
                gsb_add(&c->rules, head_r[k]);
                gsb_add(&c->rules, " ::= (");
                gsb_add(&c->rules, pnames[k]);
                gsb_add(&c->rules, " ws \",\" ws)? ");
                gsb_add(&c->rules, head_r[k + 1]);
                gsb_ch(&c->rules, '\n');
            } else {
                /* All remaining properties k..M-1 are optional */
                gsb_add(&c->rules, head_r[k]);
                gsb_add(&c->rules, " ::= ");
                gsb_add(&c->rules, pnames[k]);
                gsb_ch(&c->rules, ' ');
                gsb_add(&c->rules, tail_r[k + 1]);
                if (k + 1 < M) {
                    gsb_add(&c->rules, " | ");
                    gsb_add(&c->rules, head_r[k + 1]);
                } else if (extra_rule[0]) {
                    gsb_add(&c->rules, " | ");
                    gsb_add(&c->rules, extra_rule);
                    gsb_ch(&c->rules, ' ');
                    gsb_add(&c->rules, tail_r[M]);
                }
                gsb_ch(&c->rules, '\n');
            }
        }
    }

    gsb_add(&c->rules, rule_name);
    if (req_after[0]) {
        gsb_add(&c->rules, " ::= \"{\" ws ");
        gsb_add(&c->rules, head_r[0]);
        gsb_add(&c->rules, " ws \"}\"\n");
    } else {
        gsb_add(&c->rules, " ::= \"{\" ws (");
        gsb_add(&c->rules, head_r[0]);
        gsb_add(&c->rules, " ws)? \"}\"\n");
    }
}

static void gsc_emit_single_type(GbnfSchemaCtx *c, const cJSON *sc, const char *ty, const char *rule_name, int depth) {
    if (!strcmp(ty, "object")) { gsc_emit_object(c, sc, rule_name, depth); return; }
    if (!strcmp(ty, "array"))  { gsc_emit_array(c, sc, rule_name, depth); return; }
    if (!strcmp(ty, "string")) { gsc_emit_string(c, sc, rule_name); return; }
    if (!strcmp(ty, "boolean")) {
        gsb_add(&c->rules, rule_name); gsb_add(&c->rules, " ::= json-bool\n"); return;
    }
    if (!strcmp(ty, "null")) {
        gsb_add(&c->rules, rule_name); gsb_add(&c->rules, " ::= json-null\n"); return;
    }
    if (!strcmp(ty, "integer") || !strcmp(ty, "number")) {
        const cJSON *jmin = cJSON_GetObjectItemCaseSensitive(sc, "minimum");
        const cJSON *jemin = cJSON_GetObjectItemCaseSensitive(sc, "exclusiveMinimum");
        int nonneg = (cJSON_IsNumber(jmin) && jmin->valuedouble >= 0.0) ||
                     (cJSON_IsNumber(jemin) && jemin->valuedouble >= 0.0);
        gsb_add(&c->rules, rule_name);
        if (!strcmp(ty, "integer"))
            gsb_add(&c->rules, nonneg ? " ::= json-uint\n" : " ::= json-int\n");
        else
            gsb_add(&c->rules, nonneg ? " ::= json-unum\n" : " ::= json-num\n");
        return;
    }
    gsb_add(&c->rules, rule_name);
    gsb_add(&c->rules, " ::= json-value\n");
}

static void gsc_emit_node(GbnfSchemaCtx *c, const cJSON *sc, const char *rule_name, int depth) {
    if (c->failed) return;
    if (depth > 32) { gsc_err(c, "schema nesting too deep (>32)"); return; }
    if (!sc || cJSON_IsTrue(sc)) {
        gsb_add(&c->rules, rule_name); gsb_add(&c->rules, " ::= json-value\n"); return;
    }
    if (cJSON_IsFalse(sc)) {
        gsc_err(c, "boolean schema 'false' admits no valid JSON"); return;
    }
    if (!cJSON_IsObject(sc)) {
        gsc_err(c, "schema node must be an object or boolean"); return;
    }

    /* Local $ref resolution with memoization */
    const cJSON *jref = cJSON_GetObjectItemCaseSensitive(sc, "$ref");
    if (cJSON_IsString(jref) && jref->valuestring) {
        const char *ref = jref->valuestring;
        for (int i = 0; i < c->n_refs; i++) {
            if (!strcmp(c->ref_keys[i], ref)) {
                gsb_add(&c->rules, rule_name);
                gsb_add(&c->rules, " ::= ");
                gsb_add(&c->rules, c->ref_rules[i]);
                gsb_ch(&c->rules, '\n');
                return;
            }
        }
        const cJSON *target = gsc_resolve_ref(c->root_schema, ref);
        if (!target) { gsc_err(c, "unresolved local $ref"); return; }
        char dname[40];
        snprintf(dname, sizeof dname, "def%u", c->next_id++);
        if (c->n_refs < 128) {
            c->ref_keys[c->n_refs] = (char *)malloc(strlen(ref) + 1);
            c->ref_rules[c->n_refs] = (char *)malloc(strlen(dname) + 1);
            if (c->ref_keys[c->n_refs] && c->ref_rules[c->n_refs]) {
                strcpy(c->ref_keys[c->n_refs], ref);
                strcpy(c->ref_rules[c->n_refs], dname);
                c->n_refs++;
            }
        }
        gsc_emit_node(c, target, dname, depth + 1);
        gsb_add(&c->rules, rule_name);
        gsb_add(&c->rules, " ::= ");
        gsb_add(&c->rules, dname);
        gsb_ch(&c->rules, '\n');
        return;
    }

    /* const */
    const cJSON *jconst = cJSON_GetObjectItemCaseSensitive(sc, "const");
    if (jconst) {
        gsb_add(&c->rules, rule_name);
        gsb_add(&c->rules, " ::= ");
        gsc_append_json_const(&c->rules, jconst);
        gsb_ch(&c->rules, '\n');
        return;
    }

    /* enum */
    const cJSON *jenum = cJSON_GetObjectItemCaseSensitive(sc, "enum");
    if (cJSON_IsArray(jenum) && cJSON_GetArraySize(jenum) > 0) {
        gsb_add(&c->rules, rule_name);
        gsb_add(&c->rules, " ::= ");
        int first = 1;
        for (const cJSON *it = jenum->child; it; it = it->next) {
            if (!first) gsb_add(&c->rules, " | ");
            first = 0;
            gsc_append_json_const(&c->rules, it);
        }
        gsb_ch(&c->rules, '\n');
        return;
    }

    /* anyOf / oneOf */
    const cJSON *jany = cJSON_GetObjectItemCaseSensitive(sc, "anyOf");
    if (!jany) jany = cJSON_GetObjectItemCaseSensitive(sc, "oneOf");
    if (cJSON_IsArray(jany) && cJSON_GetArraySize(jany) > 0) {
        int na = cJSON_GetArraySize(jany);
        if (na > 32) na = 32;
        char anames[32][40];
        for (int i = 0; i < na; i++) {
            snprintf(anames[i], sizeof anames[i], "r%u", c->next_id++);
            gsc_emit_node(c, cJSON_GetArrayItem(jany, i), anames[i], depth + 1);
        }
        gsb_add(&c->rules, rule_name);
        gsb_add(&c->rules, " ::= ");
        for (int i = 0; i < na; i++) {
            if (i) gsb_add(&c->rules, " | ");
            gsb_add(&c->rules, anames[i]);
        }
        gsb_ch(&c->rules, '\n');
        return;
    }

    /* allOf: merge object properties/required */
    const cJSON *jall = cJSON_GetObjectItemCaseSensitive(sc, "allOf");
    if (cJSON_IsArray(jall) && cJSON_GetArraySize(jall) > 0) {
        if (cJSON_GetArraySize(jall) == 1) {
            gsc_emit_node(c, cJSON_GetArrayItem(jall, 0), rule_name, depth + 1);
            return;
        }
        cJSON *merged = cJSON_CreateObject();
        cJSON *mprops = cJSON_CreateObject();
        cJSON *mreq = cJSON_CreateArray();
        cJSON_AddStringToObject(merged, "type", "object");
        cJSON_AddItemToObject(merged, "properties", mprops);
        cJSON_AddItemToObject(merged, "required", mreq);
        for (const cJSON *sub = jall->child; sub; sub = sub->next) {
            const cJSON *sp = cJSON_GetObjectItemCaseSensitive(sub, "properties");
            if (cJSON_IsObject(sp)) {
                for (const cJSON *p = sp->child; p; p = p->next) {
                    if (p->string && !cJSON_GetObjectItemCaseSensitive(mprops, p->string))
                        cJSON_AddItemToObject(mprops, p->string, cJSON_Duplicate(p, 1));
                }
            }
            const cJSON *sr = cJSON_GetObjectItemCaseSensitive(sub, "required");
            if (cJSON_IsArray(sr)) {
                for (const cJSON *r = sr->child; r; r = r->next) {
                    if (cJSON_IsString(r) && r->valuestring)
                        cJSON_AddItemToArray(mreq, cJSON_CreateString(r->valuestring));
                }
            }
        }
        gsc_emit_object(c, merged, rule_name, depth + 1);
        cJSON_Delete(merged);
        return;
    }

    /* type (string or array) */
    const cJSON *jty = cJSON_GetObjectItemCaseSensitive(sc, "type");
    if (cJSON_IsArray(jty) && cJSON_GetArraySize(jty) > 0) {
        int nt = cJSON_GetArraySize(jty);
        if (nt > 8) nt = 8;
        char tnames[8][40];
        int emitted = 0;
        for (int i = 0; i < nt; i++) {
            const cJSON *ti = cJSON_GetArrayItem(jty, i);
            if (!cJSON_IsString(ti) || !ti->valuestring) continue;
            snprintf(tnames[emitted], sizeof tnames[emitted], "r%u", c->next_id++);
            gsc_emit_single_type(c, sc, ti->valuestring, tnames[emitted], depth + 1);
            emitted++;
        }
        gsb_add(&c->rules, rule_name);
        if (!emitted) { gsb_add(&c->rules, " ::= json-value\n"); return; }
        gsb_add(&c->rules, " ::= ");
        for (int i = 0; i < emitted; i++) {
            if (i) gsb_add(&c->rules, " | ");
            gsb_add(&c->rules, tnames[i]);
        }
        gsb_ch(&c->rules, '\n');
        return;
    }
    if (cJSON_IsString(jty) && jty->valuestring) {
        gsc_emit_single_type(c, sc, jty->valuestring, rule_name, depth);
        return;
    }

    /* Infer type from keywords */
    if (cJSON_GetObjectItemCaseSensitive(sc, "properties") ||
        cJSON_GetObjectItemCaseSensitive(sc, "required") ||
        cJSON_GetObjectItemCaseSensitive(sc, "additionalProperties")) {
        gsc_emit_object(c, sc, rule_name, depth);
        return;
    }
    if (cJSON_GetObjectItemCaseSensitive(sc, "items") ||
        cJSON_GetObjectItemCaseSensitive(sc, "prefixItems")) {
        gsc_emit_array(c, sc, rule_name, depth);
        return;
    }
    gsb_add(&c->rules, rule_name);
    gsb_add(&c->rules, " ::= json-value\n");
}

static GbnfGrammar *gbnf_compile_json_schema(const cJSON *schema, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = 0;
    if (!schema) {
        if (err && err_cap) snprintf(err, err_cap, "null JSON Schema");
        return NULL;
    }
    GbnfSchemaCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.root_schema = schema;
    ctx.err = err;
    ctx.err_cap = err_cap;

    gsc_emit_node(&ctx, schema, "schema-root", 0);
    GbnfGrammar *g = NULL;
    if (!ctx.failed && !ctx.rules.oom) {
        GbnfSb full = {0};
        gsb_add(&full, "root ::= ws schema-root ws\n");
        gsb_add(&full, ctx.rules.s ? ctx.rules.s : "");
        gsb_add(&full, GBNF_JSON_BASE);
        if (!full.oom) g = gbnf_compile(full.s, err, err_cap);
        else if (err && err_cap) snprintf(err, err_cap, "out of memory");
        free(full.s);
    } else if (ctx.rules.oom && err && err_cap) {
        snprintf(err, err_cap, "out of memory");
    }
    for (int i = 0; i < ctx.n_refs; i++) { free(ctx.ref_keys[i]); free(ctx.ref_rules[i]); }
    free(ctx.rules.s);
    return g;
}

/* ================================================================ Offline Self-Test (--grammar-check) */

static int gbnf_test_match(const GbnfGrammar *g, const char *text) {
    GbnfSampler *s = gbnf_sampler_new(g);
    if (!s) return 0;
    size_t n = strlen(text);
    int ok = (n == 0) ? 1 : gbnf_accept_bytes(s, (const uint8_t *)text, (int)n);
    int ended = ok && s->can_end;
    gbnf_sampler_free(s);
    return ended;
}

static int gbnf_selftest(void) {
    char err[256] = "";
    int passed = 0, failed = 0;
    #define GBNF_ASSERT(cond, label) do { \
        if (cond) { passed++; } \
        else { fprintf(stderr, "FAIL: %s (%s)\n", (label), err[0] ? err : "assertion failed"); failed++; } \
    } while (0)

    /* 1. Custom GBNF rules, escapes, quantifiers, recursion */
    {
        const char *gsrc =
            "# Verdict grammar\n"
            "root ::= \"VERDICT: \" (\"PASS\" | \"FAIL\") \" (\" [0-9]{1,3} \"%)\" \"\\n\"?\n";
        GbnfGrammar *g = gbnf_compile(gsrc, err, sizeof err);
        GBNF_ASSERT(g != NULL, "compile custom GBNF");
        if (g) {
            GBNF_ASSERT(gbnf_test_match(g, "VERDICT: PASS (100%)\n"), "custom GBNF accept PASS");
            GBNF_ASSERT(gbnf_test_match(g, "VERDICT: FAIL (7%)"), "custom GBNF accept FAIL");
            GBNF_ASSERT(!gbnf_test_match(g, "VERDICT: MAYBE (50%)"), "custom GBNF reject invalid enum");
            GBNF_ASSERT(!gbnf_test_match(g, "VERDICT: PASS (1000%)"), "custom GBNF reject >3 digits");
            GBNF_ASSERT(!gbnf_test_match(g, "VERDICT: PASS ("), "custom GBNF reject premature EOF");
            gbnf_grammar_free(g);
        }
    }

    /* 2. Invalid GBNF syntax rejection */
    {
        GbnfGrammar *bad = gbnf_compile("root ::= missing-rule\n", err, sizeof err);
        GBNF_ASSERT(bad == NULL && err[0] != 0, "reject undefined rule");
        gbnf_grammar_free(bad);
    }

    /* 3. Split multi-byte UTF-8 codepoint across token boundaries */
    {
        GbnfGrammar *g = gbnf_compile("root ::= \"\\\"\" [^\"\\\\]+ \"\\\"\"\n", err, sizeof err);
        GBNF_ASSERT(g != NULL, "compile UTF-8 GBNF");
        if (g) {
            GbnfSampler *s = gbnf_sampler_new(g);
            /* UTF-8 bytes for "é" (0xC3 0xA9) split across two token feeds */
            uint8_t t1[2] = { '"', 0xC3 };
            uint8_t t2[2] = { 0xA9, '"' };
            int ok1 = gbnf_check_bytes(s, t1, 2) && gbnf_accept_bytes(s, t1, 2);
            int mid_end = s->can_end;
            int ok2 = gbnf_check_bytes(s, t2, 2) && gbnf_accept_bytes(s, t2, 2);
            GBNF_ASSERT(ok1 && !mid_end && ok2 && s->can_end, "split UTF-8 codepoint across tokens");
            gbnf_sampler_free(s);
            gbnf_grammar_free(g);
        }
        /* Reject partial multi-byte UTF-8 lead byte when only ASCII is legal */
        GbnfGrammar *g_asc = gbnf_compile("root ::= \"A\" \"B\"\n", err, sizeof err);
        GBNF_ASSERT(g_asc != NULL, "compile ASCII-only GBNF");
        if (g_asc) {
            GbnfSampler *s = gbnf_sampler_new(g_asc);
            uint8_t bad_tok[2] = { 'A', 0xE2 };
            GBNF_ASSERT(!gbnf_check_bytes(s, bad_tok, 2), "reject trailing UTF-8 lead byte after ASCII match");
            gbnf_sampler_free(s);
            gbnf_grammar_free(g_asc);
        }
    }

    /* 4. JSON Schema: required + optional fields, enum, anyOf, $defs/$ref, minItems/maxItems, date format */
    {
        const char *sc_txt =
            "{"
            "  \"$defs\": { \"tag\": { \"type\": \"string\", \"minLength\": 2, \"maxLength\": 8 } },"
            "  \"type\": \"object\","
            "  \"additionalProperties\": false,"
            "  \"properties\": {"
            "    \"id\": { \"type\": \"integer\", \"minimum\": 0 },"
            "    \"note\": { \"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}] },"
            "    \"status\": { \"enum\": [\"ok\", \"warn\", \"err\"] },"
            "    \"date\": { \"type\": \"string\", \"format\": \"date\" },"
            "    \"tags\": { \"type\": \"array\", \"items\": {\"$ref\": \"#/$defs/tag\"}, \"minItems\": 1, \"maxItems\": 2 }"
            "  },"
            "  \"required\": [\"id\", \"status\", \"tags\"]"
            "}";
        cJSON *sc = cJSON_Parse(sc_txt);
        GbnfGrammar *g = gbnf_compile_json_schema(sc, err, sizeof err);
        cJSON_Delete(sc);
        GBNF_ASSERT(g != NULL, "compile complex JSON Schema");
        if (g) {
            GBNF_ASSERT(gbnf_test_match(g, "{\"id\": 42, \"status\": \"ok\", \"tags\": [\"c23\"]}"),
                        "schema accept required-only");
            GBNF_ASSERT(gbnf_test_match(g, "{\"id\": 0, \"note\": null, \"status\": \"warn\", \"date\": \"2027-01-02\", \"tags\": [\"vk\", \"gpu\"]}"),
                        "schema accept all fields");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": -1, \"status\": \"ok\", \"tags\": [\"c23\"]}"),
                        "schema reject negative minimum:0");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": 1, \"status\": \"bad\", \"tags\": [\"c23\"]}"),
                        "schema reject invalid enum");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": 1, \"status\": \"ok\", \"tags\": []}"),
                        "schema reject empty array when minItems:1");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": 1, \"status\": \"ok\", \"tags\": [\"aa\", \"bb\", \"cc\"]}"),
                        "schema reject >maxItems");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": 1, \"status\": \"ok\", \"tags\": [\"c23\"], \"extra\": 1}"),
                        "schema reject additionalProperties:false");
            GBNF_ASSERT(!gbnf_test_match(g, "{\"id\": 1, \"status\": \"ok\", \"tags\": [\"c23\"],}"),
                        "schema reject trailing comma");
            gbnf_grammar_free(g);
        }
    }

    /* 5. Built-in json_object grammar */
    {
        GbnfGrammar *g = gbnf_compile_json_object(err, sizeof err);
        GBNF_ASSERT(g != NULL, "compile builtin json_object");
        if (g) {
            GBNF_ASSERT(gbnf_test_match(g, "{\"a\": [1, true, null, {\"b\": \"hi\"}]}"), "json_object accept nested");
            GBNF_ASSERT(!gbnf_test_match(g, "[1, 2, 3]"), "json_object reject top-level array");
            gbnf_grammar_free(g);
        }
    }

    /* 6. Mistral [TOOL_CALLS] parser (single, multi-call array, stringified args) */
    {
        char *calls[16] = {0};
        int nc = mistral_calls_to_qwen(
            "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tbilisi\",\"unit\":\"c\"}},"
            "{\"name\":\"calc\",\"arguments\":\"{\\\"expr\\\":\\\"2+2\\\"}\"}]</s>",
            calls, 16);
        GBNF_ASSERT(nc == 2 && strstr(calls[0], "<function=get_weather>") &&
                    strstr(calls[0], "<parameter=city>\nTbilisi") &&
                    strstr(calls[1], "<function=calc>") &&
                    strstr(calls[1], "<parameter=expr>\n2+2"),
                    "Mistral [TOOL_CALLS] multi-call + stringified args");
        for (int i = 0; i < nc; i++) free(calls[i]);
    }

    #undef GBNF_ASSERT
    fprintf(stderr, "grammar-check: %d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}
