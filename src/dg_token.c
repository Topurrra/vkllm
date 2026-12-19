/* DGT1: pinned DiffusionGemma codepoint BPE with byte fallback. */
#include "dg_token.h"
#include "ref_bpe.h"

#include <stdio.h>

enum { VOCAB = 262144, BYTE_BASE = 238, SPACE_ID = 236743 };

struct DGToken {
    RefBpe bpe;
    uint8_t bytes[256];
};

/* Added strings are extracted before applying the space normalizer. */
static const struct { int id; const char *text; } added[] = {
    {0, "<pad>"}, {1, "<eos>"}, {2, "<bos>"}, {3, "<unk>"}, {4, "<mask>"},
    {46, "<|tool>"}, {47, "<tool|>"}, {48, "<|tool_call>"}, {49, "<tool_call|>"},
    {50, "<|tool_response>"}, {51, "<tool_response|>"}, {52, "<|\"|>"},
    {98, "<|think|>"}, {100, "<|channel>"}, {101, "<channel|>"},
    {105, "<|turn>"}, {106, "<turn|>"}, {255999, "<|image>"}, {256000, "<|audio>"},
    {258880, "<|image|>"}, {258881, "<|audio|>"}, {258882, "<image|>"},
    {258883, "<audio|>"}, {258884, "<|video|>"}
};

int dg_prompt_allowed(int id) {
    return id >= 0 && id < VOCAB && id != 5 && !(id >= 46 && id <= 51) &&
           id != 255999 && id != 256000 && !(id >= 258880 && id <= 258884);
}

DGToken *dg_token_open(const uint8_t *blob, size_t size, char *err, size_t cap) {
    DGToken *t = (DGToken *)calloc(1, sizeof(*t));
    if (!t) {
        if (err && cap) snprintf(err, cap, "cannot allocate DiffusionGemma tokenizer");
        return NULL;
    }
    if (!ref_open(&t->bpe, blob, size, "DGT1", VOCAB, 0) ||
        lookup(&t->bpe, (const uint8_t *)" ", 1) != SPACE_ID) goto bad;
    for (size_t i = 0; i < sizeof(added) / sizeof(added[0]); ++i) {
        const char *name = added[i].text;
        if (compare_piece(&t->bpe, added[i].id, (const uint8_t *)name, (int)strlen(name)))
            goto bad;
    }
    for (unsigned i = 0; i < 256; ++i) {
        char label[7];
        snprintf(label, sizeof(label), "<0x%02X>", i);
        if (compare_piece(&t->bpe, BYTE_BASE + (int)i, (const uint8_t *)label, 6)) goto bad;
        t->bytes[i] = (uint8_t)i;
    }
    return t;
bad:
    free(t);
    if (err && cap) snprintf(err, cap, "invalid DiffusionGemma tokenizer section");
    return NULL;
}

void dg_token_close(DGToken *t) { free(t); }
uint64_t dg_token_memory(const DGToken *t) { return t ? sizeof(*t) : 0; }

const uint8_t *dg_piece(const DGToken *t, int id, int *len) {
    if (t && len && id >= BYTE_BASE && id < BYTE_BASE + 256) {
        *len = 1;
        return t->bytes + (id - BYTE_BASE);
    }
    return ref_piece(t ? &t->bpe : NULL, id, len);
}

/* Jinja trim uses Python str.strip(), including the C0 information separators. */
static int whitespace(uint32_t cp) {
    return (cp >= 9 && cp <= 13) || (cp >= 28 && cp <= 32) || cp == 0x85 ||
           cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

static int added_at(const uint8_t *s, int n, int *len) {
    if (s[0] != '<') return -1;
    for (size_t i = 0; i < sizeof(added) / sizeof(added[0]); ++i) {
        int size = (int)strlen(added[i].text);
        if (n >= size && !memcmp(s, added[i].text, (size_t)size)) {
            *len = size;
            return added[i].id;
        }
    }
    return -1;
}

static int encode_text(const DGToken *t, const uint8_t *s, int n, Symbol *sym, int *out, int cap) {
    int used = 0, count = 0;
    for (int i = 0; i < n;) {
        int length = 0;
        int id = added_at(s + i, n - i, &length);
        if (id >= 0) {
            if (!dg_prompt_allowed(id)) return -1;
            int wrote = ref_merge(&t->bpe, sym, count, out + used, cap - used);
            if (wrote < 0 || wrote == cap - used) return -1;
            used += wrote;
            out[used++] = id;
            count = 0;
            i += length;
            continue;
        }
        /* Replace(" ", U+2581) precedes Split(" "), leaving no literal
         * spaces to split. Each non-added span is one BPE input. */
        uint32_t cp;
        int width = ref_utf8(s + i, n - i, &cp);
        if (width < 0) return -1;
        id = cp == 0x2581 || cp == ' ' ? SPACE_ID : lookup(&t->bpe, s + i, width);
        if (id >= 0) sym[count++].id = id;
        else for (int j = 0; j < width; ++j) sym[count++].id = BYTE_BASE + s[i + j];
        i += width;
    }
    int wrote = ref_merge(&t->bpe, sym, count, out + used, cap - used);
    if (wrote < 0) return -1;
    used += wrote;
    for (int i = 0; i < used; ++i)
        if (!dg_prompt_allowed(out[i])) return -1;
    return used;
}

int dg_encode(DGToken *t, const char *prompt, int raw, int *ids, int capacity) {
    static const char prefix[] = "<bos><|turn>user\n";
    static const char suffix[] = "<turn|>\n<|turn>model\n";
    if (!t || !prompt || !ids || capacity < 0 || (raw != 0 && raw != 1)) return -1;
    size_t n = strlen(prompt);
    if (n > MAX_INPUT) return -1;
    const uint8_t *s = (const uint8_t *)prompt;
    uint8_t *rendered = NULL;
    if (!raw) {
        size_t first = n, last = n;
        for (size_t i = 0; i < n;) {
            uint32_t cp;
            int width = ref_utf8(s + i, (int)(n - i), &cp);
            if (width < 0) return -1;
            if (!whitespace(cp)) {
                if (first == n) first = i;
                last = i + (size_t)width;
            }
            i += (size_t)width;
        }
        n = last - first;
        size_t a = sizeof(prefix) - 1, b = sizeof(suffix) - 1;
        rendered = (uint8_t *)malloc(a + n + b);
        if (!rendered) return -1;
        memcpy(rendered, prefix, a);
        memcpy(rendered + a, s + first, n);
        memcpy(rendered + a + n, suffix, b);
        s = rendered;
        n += a + b;
    }
    Symbol *sym = (Symbol *)malloc((n + 1) * sizeof(Symbol));
    int used = sym ? encode_text(t, s, (int)n, sym, ids, capacity) : -1;
    free(sym);
    free(rendered);
    return used;
}
