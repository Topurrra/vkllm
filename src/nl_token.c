/* NLT1: fixed Lightning byte-level BPE. See tools/nl_token.py for the writer. */
#include "nl_token.h"
#include "ref_bpe.h"

#include <stdio.h>

enum { CLASSES = 0x110000 };

struct NLToken {
    RefBpe bpe;
    const uint8_t *classes;
    int byte_id[256];
};

const uint8_t *nl_piece(const NLToken *t, int id, int *len) {
    return ref_piece(t ? &t->bpe : NULL, id, len);
}

int nl_piece_id(const NLToken *t, const uint8_t *bytes, int len) {
    if (!t || !bytes || len <= 0) return -1;
    return lookup(&t->bpe, bytes, len);
}

static int validate_lightning(NLToken *t) {
    static const char *const added[] = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
        "</tool_call>", "<tool_response>", "</tool_response>"
    };
    for (int i = 0; i < CLASSES; ++i) {
        unsigned c = t->classes[i];
        if (c != 0 && c != 3 && c != 5 && c != 6 && c != 7 && c != 8 && c != 16) return 0;
    }
    unsigned bytes = 0;
    for (int id = 0; id < NL_TOKEN_VOCAB; ++id) {
        int len;
        const uint8_t *piece = nl_piece(t, id, &len);
        if (len == 1) {
            t->byte_id[piece[0]] = id;
            ++bytes;
        }
        if (id < NL_TOKEN_ADDED) {
            char label[32];
            snprintf(label, sizeof(label), "<SPECIAL_%d>", id);
            const char *name = id < 18 ? added[id] : label;
            if (compare_piece(&t->bpe, id, (const uint8_t *)name, (int)strlen(name))) return 0;
        }
    }
    return bytes == 256;
}

NLToken *nl_token_open(const uint8_t *blob, size_t size, char *err, size_t cap) {
    NLToken *t = (NLToken *)calloc(1, sizeof(*t));
    if (!t) {
        if (err && cap) snprintf(err, cap, "cannot allocate Lightning tokenizer");
        return NULL;
    }
    if (!ref_open(&t->bpe, blob, size, "NLT1", NL_TOKEN_VOCAB, CLASSES)) goto bad;
    t->classes = blob + 16;
    if (!validate_lightning(t)) goto bad;
    return t;
bad:
    free(t);
    if (err && cap) snprintf(err, cap, "invalid Lightning tokenizer section");
    return NULL;
}

void nl_token_close(NLToken *t) { free(t); }
uint64_t nl_token_memory(const NLToken *t) { return t ? sizeof(*t) : 0; }
uint64_t nl_token_struct_bytes(void) { return sizeof(NLToken); }

static int bpe(const NLToken *t, const uint8_t *s, int n, int *out, int cap) {
    if (!cap) return -1;
    /* ignore_merges=true applies only to the complete regex fragment. */
    int whole = lookup(&t->bpe, s, n);
    if (whole >= 0) {
        *out = whole;
        return 1;
    }
    Symbol *sym = (Symbol *)malloc((size_t)n * sizeof(Symbol));
    if (!sym) return -1;
    for (int i = 0; i < n; ++i) sym[i].id = t->byte_id[s[i]];
    int used = ref_merge(&t->bpe, sym, n, out, cap);
    free(sym);
    return used;
}

/* Category masks from _classes(). Lm and Lo belong to both case groups.
 * Marks belong to both groups but are not letters. */
enum { UPPER = 1, LOWER = 2, LETTER = 4, NUMBER = 8, SPACE = 16, NL = 32,
       BLANK = 64, SLASH = 128 };
typedef struct { int off; unsigned flags; } Point;

static int classify(const NLToken *t, const uint8_t *s, int n, Point *points) {
    int k = 0;
    for (int i = 0; i < n; ++k) {
        points[k].off = i;
        uint32_t cp;
        int width = ref_utf8(s + i, n - i, &cp);
        if (width < 0) return -1;
        i += width;
        unsigned f = t->classes[cp];
        if (cp == '\r' || cp == '\n') f |= NL;
        if (cp == ' ') f |= BLANK;
        if (cp == '/') f |= SLASH;
        points[k].flags = f;
    }
    points[k].off = n;
    return k;
}

/* First alternative U*L+, then U+L*. The greedy U* may have to backtrack
 * to the last dual-class character. A greedy optional prefix can also
 * backtrack, for example when a combining mark stands alone. */
static int word_end(const Point *p, int n, int start, int first) {
    int i = start, dual = -1;
    while (i < n && (p[i].flags & UPPER)) {
        if (p[i].flags & LOWER) dual = i;
        ++i;
    }
    if (!first && i == start) return -1;
    if (first && (i == n || !(p[i].flags & LOWER))) return dual < 0 ? -1 : dual + 1;
    while (i < n && (p[i].flags & LOWER)) ++i;
    return i;
}

static int split_end(const Point *p, int n, int start) {
    unsigned f = p[start].flags;
    for (int first = 1; first >= 0; --first) {
        if (!(f & (NL | LETTER | NUMBER))) {
            int end = word_end(p, n, start + 1, first);
            if (end >= 0) return end;
        }
        int end = word_end(p, n, start, first);
        if (end >= 0) return end;
    }
    if (f & NUMBER) return start + 1;
    int i = start + ((f & BLANK) != 0), begin = i;
    while (i < n && !(p[i].flags & (SPACE | LETTER | NUMBER))) ++i;
    if (i > begin) {
        while (i < n && (p[i].flags & (NL | SLASH))) ++i;
        return i;
    }
    /* \s*[\r\n]+ | \s+(?!\S) | \s+ */
    int newline = -1;
    for (i = start; i < n && (p[i].flags & SPACE); ++i)
        if (p[i].flags & NL) newline = i + 1;
    if (newline >= 0) return newline;
    if (i < n && i > start + 1) return i - 1;
    return i;
}

/* All pinned added strings are short ASCII bracketed names. None can
 * contain another closing bracket, so the first terminator suffices. */
static int added_at(const NLToken *t, const uint8_t *s, int n, int *len) {
    if (s[0] != '<' && s[0] != '[') return -1;
    uint8_t close = s[0] == '<' ? '>' : ']';
    for (int i = 1; i < n && i < 32; ++i) {
        if (s[i] != close) continue;
        *len = i + 1;
        int id = lookup(&t->bpe, s, *len);
        return id < NL_TOKEN_ADDED ? id : -1;
    }
    return -1;
}

static int encode_text(const NLToken *t, const uint8_t *s, int n, Point *p, int *out, int cap) {
    int used = 0, start = 0;
    /* Match added tokens before pre-tokenization, including ordinary
     * thinking/tool delimiters. No BOS, EOS, normalization or padding. */
    for (int i = 0; i <= n;) {
        int length = 0;
        int id = i < n ? added_at(t, s + i, n - i, &length) : -1;
        if (id < 0 && i < n) {
            ++i;
            continue;
        }
        int count = classify(t, s + start, i - start, p);
        if (count < 0) return -1;
        for (int j = 0; j < count;) {
            int end = split_end(p, count, j);
            if (end <= j) return -1;
            int wrote = bpe(t, s + start + p[j].off, p[end].off - p[j].off,
                            out + used, cap - used);
            if (wrote < 0) return -1;
            used += wrote;
            j = end;
        }
        if (i == n) break;
        if (used == cap) return -1;
        out[used++] = id;
        i += length;
        start = i;
    }
    return used;
}

static const char first_prompt[] = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n";

static int encode_prompt(NLToken *t, const char *prompt, const char *prefix,
                         int plain, int *ids, int capacity) {
    static const char suffix[] = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    if (!t || !prompt || !ids || capacity < 0) return -1;
    size_t n = strlen(prompt);
    if (n > MAX_INPUT) return -1;
    const uint8_t *s = (const uint8_t *)prompt;
    uint8_t *rendered = NULL;
    if (plain) {
        for (int i = 0; i < (int)n; ++i) {
            int length;
            if (added_at(t, s + i, (int)n - i, &length) >= 0) return -1;
        }
    }
    if (prefix) {
        /* Render as one string. The newline after "user" can share a regex
         * fragment with the beginning of the prompt. */
        size_t a = strlen(prefix), b = sizeof(suffix) - 1;
        rendered = (uint8_t *)malloc(a + n + b);
        if (!rendered) return -1;
        memcpy(rendered, prefix, a);
        memcpy(rendered + a, prompt, n);
        memcpy(rendered + a + n, suffix, b);
        n += a + b;
        s = rendered;
    }
    Point *points = (Point *)malloc((n + 1) * sizeof(Point));
    int ret = points ? encode_text(t, s, (int)n, points, ids, capacity) : -1;
    free(points);
    free(rendered);
    return ret;
}

int nl_encode(NLToken *t, const char *prompt, int raw, int *ids, int capacity) {
    if (raw != 0 && raw != 1) return -1;
    return encode_prompt(t, prompt, raw ? NULL : first_prompt, 0, ids, capacity);
}

int nl_encode_turn(NLToken *t, const char *prompt, int fresh, int *ids, int capacity) {
    return encode_prompt(t, prompt, fresh ? first_prompt : "<|im_start|>user\n", 1, ids, capacity);
}

/* Render once so the role newline and adjacent user text are split together.
 * Never allow message content to contribute an added-token delimiter, except
 * server-constructed tool call / tool response turns (turn_flags[i] & 1) which
 * may contain ONLY NL_TOKEN_TOOL_CALL..NL_TOKEN_TOOL_RESP_END (14..17). */
static int message_bytes(NLToken *t, const char *text, int assistant, int allow_tool_tags) {
    if (!text) return -1;
    size_t n = strlen(text);
    if (n > MAX_INPUT) return -1;
    const uint8_t *s = (const uint8_t *)text;
    int last = 0;
    for (int i = 0; i < (int)n;) {
        int len;
        uint32_t cp;
        int aid = added_at(t, s+i, (int)n-i, &len);
        if (aid >= 0) {
            if (!allow_tool_tags ||
                (aid != NL_TOKEN_TOOL_CALL && aid != NL_TOKEN_TOOL_CALL_END &&
                 aid != NL_TOKEN_TOOL_RESP && aid != NL_TOKEN_TOOL_RESP_END))
                return -1;
            i += len;
            last = i;
            continue;
        }
        int w = ref_utf8(s+i, (int)n-i, &cp);
        if (w < 1) return -1;
        i += w;
        /* The template trims the complete assistant text, which starts
           with <think></think>. Only trailing whitespace can disappear. */
        if (!assistant || (!(t->classes[cp] & SPACE) && !(cp >= 28 && cp <= 31))) last = i;
    }
    return last;
}

int nl_encode_messages_tools(NLToken *t, const char *system, int allow_sys_tools,
                             const char *const *turns, const uint8_t *turn_flags,
                             int count, int thinking, int *ids, int capacity) {
    if (!t || !ids || !turns || count < 1 || !(count & 1) || count > capacity || count > MAX_INPUT / 16)
        return -1;
    if (!system) system = "";
    const char *sys = "<|im_start|>system\n", *user = "<|im_start|>user\n";
    const char *assistant = "<|im_start|>assistant\n<think></think>";
    const char *assistant_gen = thinking ? "<|im_start|>assistant\n<think>\n" : assistant;
    const char *close = "<|im_end|>\n";
    size_t size = strlen(assistant_gen);
    for (int i = -1; i < count; ++i) {
        const char *msg = i < 0 ? system : turns[i];
        if (!msg) return -1;
        size_t bytes = strlen(msg);
        if (bytes > MAX_INPUT || (size += bytes + strlen(i < 0 ? sys : (i & 1) ? assistant : user) + strlen(close)) > MAX_INPUT)
            return -1;
    }
    char *buf = malloc(size + 1);
    if (!buf) return -1;
    char *dst = buf;
    for (int i = -1; i < count; ++i) {
        const char *msg = i < 0 ? system : turns[i];
        const char *role = i < 0 ? sys : (i & 1) ? assistant : user;
        int allow_tool = (i < 0) ? (allow_sys_tools != 0) : ((turn_flags && (turn_flags[i] & 1)) ? 1 : 0);
        int bytes = message_bytes(t, msg, i >= 0 && (i & 1), allow_tool);
        if (bytes < 0) { free(buf); return -1; }
        memcpy(dst, role, strlen(role)); dst += strlen(role);
        memcpy(dst, msg, (size_t)bytes); dst += bytes;
        memcpy(dst, close, strlen(close)); dst += strlen(close);
    }
    memcpy(dst, assistant_gen, strlen(assistant_gen) + 1);
    int n = nl_encode(t, buf, 1, ids, capacity);
    free(buf);
    return n;
}

int nl_encode_messages_ex(NLToken *t, const char *system, const char *const *turns,
                          int count, int thinking, int *ids, int capacity) {
    return nl_encode_messages_tools(t, system, 0, turns, NULL, count, thinking, ids, capacity);
}

int nl_encode_messages(NLToken *t, const char *system, const char *const *turns,
                       int count, int *ids, int capacity) {
    return nl_encode_messages_ex(t, system, turns, count, 0, ids, capacity);
}

int nl_encode_ex(NLToken *t, const char *prompt, const char *system, int raw,
                 int thinking, int *ids, int capacity) {
    if (raw) return nl_encode(t, prompt, 1, ids, capacity);
    if (!thinking && (!system || !*system)) return nl_encode(t, prompt, 0, ids, capacity);
    return nl_encode_messages_ex(t, system, &prompt, 1, thinking, ids, capacity);
}

int nl_encode_turn_system(NLToken *t, const char *system, const char *prompt,
                          int fresh, int *ids, int capacity) {
    if (!fresh || !system || !*system) return nl_encode_turn(t, prompt, fresh, ids, capacity);
    return nl_encode_messages(t, system, &prompt, 1, ids, capacity);
}
