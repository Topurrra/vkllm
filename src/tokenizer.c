/* Byte-level BPE tokenizer, written from scratch.
 *
 * 1. Pre-tokenizer: splits text into pieces with the same rules as the Qwen regex
 *    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *    implemented by hand (no regex library).
 * 2. BPE: every piece starts as single bytes, then the pair with the lowest merge
 *    rank is merged again and again. With "ignore_merges" (Qwen4) a piece that is
 *    already a whole token is used directly.
 * Qwen3.5 first normalises the text to Unicode NFC (composed characters), also done here.
 * MiniCPM5 (digits3): numbers are cut into groups of up to 3 digits first, and marks are not letters.
 * Inkling-2 (gpt4o): the GPT-4o regex, see next_piece_g4.
 * Llama 3 (llama3): Qwen's rules with marks not letters and numbers in groups of up to 3 (one regex; MiniCPM5 cuts the numbers out first, digits3).
 * Llama 2 / Mistral (spm): SentencePiece-style BPE, see tok_encode_spm.
 * SmolLM (gpt2, digits1): the GPT-2 regex after every digit has been cut out on its own, see next_piece_gpt2.
 */
#include "tokenizer.h"
#include <limits.h>
#include <stdio.h>
#include "unicode_tables.h"
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- unicode */
static int in_table(const uint32_t (*t)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (cp < t[mid][0]) hi = mid - 1;
        else if (cp > t[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static int is_L(uint32_t c) {
    if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return in_table(UNI_L, UNI_L_COUNT, c);
}
static int is_M(uint32_t c) { return c >= 0x300 && in_table(UNI_M, UNI_M_COUNT, c); }
static int is_N(uint32_t c) {
    if (c < 128) return c >= '0' && c <= '9';
    return in_table(UNI_N, UNI_N_COUNT, c);
}
static int is_WS(uint32_t c) { /* Unicode White_Space */
    if (c <= 0x20) return c == 0x20 || (c >= 0x09 && c <= 0x0D);
    if (c < 0x85) return 0;
    return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 ||
           c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static int is_LM(uint32_t c) { return is_L(c) || is_M(c); }
static int is_NL(uint32_t c) { return c == '\r' || c == '\n'; }
static int is_P(uint32_t c) { return !is_WS(c) && !is_L(c) && !is_M(c) && !is_N(c); }

/* decode one UTF-8 code point; invalid bytes come back as themselves (length 1) */
static uint32_t utf8_at(const uint8_t *s, size_t n, size_t i, int *len) {
    uint8_t c = s[i];
    if (c < 0x80) { *len = 1; return c; }
    int need = (c >= 0xF0 && c < 0xF8) ? 3 : (c >= 0xE0) ? 2 : (c >= 0xC0) ? 1 : -1;
    if (need < 0 || i + (size_t)need >= n) { *len = 1; return 0xDC00u + c; }
    uint32_t cp = c & (0x3F >> need);
    for (int k = 1; k <= need; k++) {
        uint8_t d = s[i + k];
        if ((d & 0xC0) != 0x80) { *len = 1; return 0xDC00u + c; }
        cp = (cp << 6) | (d & 0x3F);
    }
    *len = need + 1;
    return cp;
}

/* returns the end (byte index) of the piece that starts at i */
/* MiniCPM5's regex has \p{L} where Qwen's has [\p{L}\p{M}]: marks are not letters there */
static int is_LX(uint32_t c, int marks) { return marks ? is_LM(c) : is_L(c); }
static int is_PX(uint32_t c, int marks) { return marks ? is_P(c) : (!is_WS(c) && !is_L(c) && !is_N(c)); }
static size_t next_piece(const uint8_t *s, size_t n, size_t i, int marks, int ngroup) {
    int l0, l1;
    uint32_t c0 = utf8_at(s, n, i, &l0);
    size_t j;

    /* 1: contractions, case-insensitive */
    if (c0 == '\'' && i + 1 < n) {
        uint8_t a = s[i + 1] | 0x20, b = (i + 2 < n) ? (s[i + 2] | 0x20) : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            /* 's 't then 're 've then 'm 'll 'd : the two-letter ones never start with s/t/m/d */
            return i + 2;
        }
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    /* 2: optional prefix char, then letters/marks */
    if (!is_NL(c0) && !is_L(c0) && !is_N(c0) && i + l0 < n) {
        uint32_t c1 = utf8_at(s, n, i + l0, &l1);
        if (is_LX(c1, marks)) {
            j = i + l0;
            while (j < n) { uint32_t c = utf8_at(s, n, j, &l1); if (!is_LX(c, marks)) break; j += l1; }
            return j;
        }
    }
    if (is_LX(c0, marks)) {
        j = i;
        while (j < n) { uint32_t c = utf8_at(s, n, j, &l1); if (!is_LX(c, marks)) break; j += l1; }
        return j;
    }
    /* 3: a number (a single digit; Llama 3: up to three) */
    if (is_N(c0)) {
        size_t e = i + (size_t)l0;
        for (int k = 1; k < ngroup && e < n; k++) { uint32_t c = utf8_at(s, n, e, &l1); if (!is_N(c)) break; e += (size_t)l1; }
        return e;
    }
    /* 4: optional space, punctuation run, trailing newlines */
    {
        size_t st = (size_t)-1;
        if (c0 == ' ' && i + 1 < n) {
            uint32_t c1 = utf8_at(s, n, i + 1, &l1);
            if (is_PX(c1, marks)) st = i + 1;
        }
        if (st == (size_t)-1 && is_PX(c0, marks)) st = i;
        if (st != (size_t)-1) {
            j = st;
            while (j < n) { uint32_t c = utf8_at(s, n, j, &l1); if (!is_PX(c, marks)) break; j += l1; }
            while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
            return j;
        }
    }
    /* 5-7: whitespace */
    if (is_WS(c0)) {
        size_t e = i, last_nl = (size_t)-1, last_start = i;
        int count = 0;
        while (e < n) {
            uint32_t c = utf8_at(s, n, e, &l1);
            if (!is_WS(c)) break;
            if (is_NL(c)) last_nl = e + l1;
            last_start = e;
            e += l1; count++;
        }
        if (last_nl != (size_t)-1) return last_nl;       /* \s*[\r\n]+ */
        if (e == n) return e;                             /* \s+(?!\S) at end of text */
        if (count >= 2) return last_start;                /* \s+(?!\S): leave one space for the next word */
        return e;                                         /* \s+ */
    }
    return i + l0;
}

/* ---------------------------------------------------------------- GPT-4o style pre-tokenizer (Inkling-2)
   [^\r\n\p{L}\p{N}]?[Upper]*[Lower]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
   |[^\r\n\p{L}\p{N}]?[Upper]+[Lower]*(?i:'s|...)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
   with the case classes the way llama.cpp adapts them (the reference implementation of this model): letters and marks
   that are not ASCII a-z are "upper", those that are not ASCII A-Z are "lower" (so every non-ASCII letter is both).
   Backtracking of the regex is done by hand. */
static int g4_up(uint32_t c) { return is_LM(c) && !(c >= 'a' && c <= 'z'); }
static int g4_lo(uint32_t c) { return is_LM(c) && !(c >= 'A' && c <= 'Z'); }
static int g4_px(uint32_t c) { return !is_WS(c) && !is_L(c) && !is_N(c); }
static size_t g4_contraction(const uint8_t *s, size_t n, size_t j) {
    if (j + 1 >= n || s[j] != '\'') return 0;
    uint8_t a = s[j + 1] | 0x20, b = (j + 2 < n) ? (s[j + 2] | 0x20) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}
/* alt 1 (U* L+) or alt 2 (U+ L*) from p; end of the match or (size_t)-1 */
static size_t g4_core(const uint8_t *s, size_t n, size_t p, int alt) {
    int l; size_t ue = p, last_both = (size_t)-1, q;
    while (ue < n) {
        uint32_t c = utf8_at(s, n, ue, &l);
        if (!g4_up(c)) break;
        if (g4_lo(c)) last_both = ue;
        ue += (size_t)l;
    }
    if (alt == 2) {
        if (ue == p) return (size_t)-1;
        q = ue;
    } else {
        if (ue < n && g4_lo(utf8_at(s, n, ue, &l))) q = ue;      /* L+ right after the maximal U run */
        else if (last_both != (size_t)-1) q = last_both;         /* give back U characters until an L one is next */
        else return (size_t)-1;
    }
    while (q < n) { uint32_t c = utf8_at(s, n, q, &l); if (!g4_lo(c)) break; q += (size_t)l; }
    return q;
}
static size_t next_piece_g4_mode(const uint8_t *s, size_t n, size_t i, int tekken) {
    int l0, l1;
    uint32_t c0 = utf8_at(s, n, i, &l0);
    int prefix = !is_NL(c0) && !is_L(c0) && !is_N(c0);
    for (int alt = 1; alt <= 2; alt++) {
        size_t e = (size_t)-1;
        if (prefix && i + l0 < n) e = g4_core(s, n, i + l0, alt);
        if (e == (size_t)-1) e = g4_core(s, n, i, alt);
        if (e != (size_t)-1) return tekken ? e : (e + g4_contraction(s, n, e));
    }
    if (is_N(c0)) {   /* up to three digits (Tekken: right-aligned thousands grouping) */
        if (tekken) {
            size_t end_d = i; int rem = 0;
            while (end_d < n) { uint32_t c = utf8_at(s, n, end_d, &l1); if (!is_N(c)) break; end_d += (size_t)l1; rem++; }
            int take = ((rem - 1) % 3) + 1;
            size_t j = i;
            for (int k = 0; k < take && j < n; k++) { utf8_at(s, n, j, &l1); j += (size_t)l1; }
            return j;
        }
        size_t j = i; int k = 0;
        while (j < n && k < 3) { uint32_t c = utf8_at(s, n, j, &l1); if (!is_N(c)) break; j += (size_t)l1; k++; }
        return j;
    }
    {   /* optional space, run of symbols, trailing newlines and slashes */
        size_t st = (size_t)-1, j;
        if (c0 == ' ' && i + 1 < n && g4_px(utf8_at(s, n, i + 1, &l1))) st = i + 1;
        else if (g4_px(c0)) st = i;
        if (st != (size_t)-1) {
            j = st;
            while (j < n) { uint32_t c = utf8_at(s, n, j, &l1); if (!g4_px(c)) break; j += (size_t)l1; }
            while (j < n && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) j++;
            return j;
        }
    }
    if (is_WS(c0)) {
        size_t e = i, last_nl = (size_t)-1, last_start = i;
        int count = 0;
        while (e < n) {
            uint32_t c = utf8_at(s, n, e, &l1);
            if (!is_WS(c)) break;
            if (is_NL(c)) last_nl = e + l1;
            last_start = e;
            e += l1; count++;
        }
        if (last_nl != (size_t)-1) return last_nl;
        if (e == n) return e;
        if (count >= 2) return last_start;
        return e;
    }
    return i + l0;
}

/* ---------------------------------------------------------------- GPT-2 style pre-tokenizer (SmolLM, ...)
   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+   (contractions in lower case only) */
static size_t next_piece_gpt2(const uint8_t *s, size_t n, size_t i) {
    int l0, l1;
    uint32_t c0 = utf8_at(s, n, i, &l0);
    if (c0 == '\'' && i + 1 < n) {
        uint8_t a = s[i + 1], b = (i + 2 < n) ? s[i + 2] : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    size_t st = (c0 == ' ' && i + 1 < n) ? i + 1 : i, j;   /* the optional space */
    uint32_t c = utf8_at(s, n, st, &l1);
    int kind = is_L(c) ? 1 : is_N(c) ? 2 : !is_WS(c) ? 3 : 0;
    if (kind) {
        j = st;
        while (j < n) {
            uint32_t d = utf8_at(s, n, j, &l1);
            if (kind == 1 ? !is_L(d) : kind == 2 ? !is_N(d) : (is_WS(d) || is_L(d) || is_N(d))) break;
            j += (size_t)l1;
        }
        return j;
    }
    {   /* \s+(?!\S), then \s+ */
        size_t e = i, last_start = i; int count = 0;
        while (e < n) {
            uint32_t d = utf8_at(s, n, e, &l1);
            if (!is_WS(d)) break;
            last_start = e; e += (size_t)l1; count++;
        }
        if (e == n) return e;
        if (count >= 2) return last_start;
        return e;
    }
}

/* ---------------------------------------------------------------- hashing */
static uint32_t fnv(const uint8_t *p, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}
static uint32_t mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return (uint32_t)k;
}
static int vocab_find(const Tokenizer *t, const uint8_t *p, int n) {
    uint32_t h = fnv(p, n) & t->vhash_mask;
    for (;;) {
        int32_t id = t->vhash[h];
        if (id < 0) return -1;
        if (t->tok_len[id] == n && memcmp(t->tok[id], p, n) == 0) return id;
        h = (h + 1) & t->vhash_mask;
    }
}
int tok_piece_id(const Tokenizer *t, const uint8_t *bytes, int len) {
    if (!t || !t->vhash || !bytes || len <= 0) return -1;
    int id = vocab_find(t, bytes, len);
    if (id < 0 || id >= t->n_vocab || (t->is_special && t->is_special[id])) return -1;
    return id;
}
/* merges: rank packed with result id */
static int merge_find(const Tokenizer *t, int a, int b, int *result) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = mix64(key) & t->mhash_mask;
    for (;;) {
        if (t->mrank[2 * h] < 0) return -1;
        if (t->mkeys[h] == key) { *result = t->mrank[2 * h + 1]; return t->mrank[2 * h]; }
        h = (h + 1) & t->mhash_mask;
    }
}
/* ---------------------------------------------------------------- NFC normalisation */
static int ccc_of(uint32_t c) {
    if (c < 0x300) return 0;
    int lo = 0, hi = UNI_CCC_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (c < UNI_CCC[mid][0]) hi = mid - 1;
        else if (c > UNI_CCC[mid][1]) lo = mid + 1;
        else return (int)UNI_CCC[mid][2];
    }
    return 0;
}
enum { SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7, LCount = 19, VCount = 21, TCount = 28,
       NCount = VCount * TCount, SCount = LCount * NCount };
static int decompose(uint32_t c, uint32_t *out) {
    if (c >= SBase && c < SBase + SCount) {
        int s = (int)(c - SBase);
        out[0] = LBase + s / NCount; out[1] = VBase + (s % NCount) / TCount;
        if (s % TCount) { out[2] = TBase + s % TCount; return 3; }
        return 2;
    }
    if (c >= 0xC0) {
        int lo = 0, hi = UNI_DECOMP_COUNT - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if (c < UNI_DECOMP[mid][0]) hi = mid - 1;
            else if (c > UNI_DECOMP[mid][0]) lo = mid + 1;
            else { int n = (int)UNI_DECOMP[mid][2]; memcpy(out, UNI_DECOMP_DATA + UNI_DECOMP[mid][1], 4 * n); return n; }
        }
    }
    out[0] = c; return 1;
}
static uint32_t compose(uint32_t a, uint32_t b) {
    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount)
        return SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
    if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 && b > TBase && b < TBase + TCount)
        return a + (b - TBase);
    int lo = 0, hi = UNI_COMP_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (a < UNI_COMP[mid][0] || (a == UNI_COMP[mid][0] && b < UNI_COMP[mid][1])) hi = mid - 1;
        else if (a > UNI_COMP[mid][0] || b > UNI_COMP[mid][1]) lo = mid + 1;
        else return UNI_COMP[mid][2];
    }
    return 0;
}
/* Returns a malloc'ed NFC copy of s (or NULL if s is already unchanged by NFC). Bytes that are
   not valid UTF-8 are kept as they are. */
static char *nfc(const uint8_t *s, size_t n, size_t *out_len) {
    size_t i;
    for (i = 0; i < n; i++) if (s[i] >= 0xCC) break;   /* everything below U+0300 is NFC-stable on its own */
    if (i == n) return NULL;
    if (n > (SIZE_MAX / sizeof(uint32_t) - 4) / 4) { *out_len = SIZE_MAX; return NULL; }
    uint32_t *cp = (uint32_t *)malloc(sizeof(uint32_t) * (n * 4 + 4));
    if (!cp) { *out_len = SIZE_MAX; return NULL; }
    size_t m = 0;
    for (i = 0; i < n;) {   /* decode + fully decompose; invalid bytes become 0x110000 + byte */
        int len; uint32_t c = utf8_at(s, n, i, &len);
        if (c >= 0xDC00u + 0x80 && c <= 0xDC00u + 0xFF && len == 1 && s[i] >= 0x80) c = 0x110000u + s[i];
        i += (size_t)len;
        if (c >= 0x110000u) { cp[m++] = c; continue; }
        m += (size_t)decompose(c, cp + m);
    }
    for (size_t a = 1; a < m; a++) {   /* canonical ordering of combining marks (stable) */
        int ca = cp[a] < 0x110000u ? ccc_of(cp[a]) : 0;
        if (!ca) continue;
        size_t b = a;
        while (b > 0) {
            int cb = cp[b - 1] < 0x110000u ? ccc_of(cp[b - 1]) : 0;
            if (cb <= ca) break;
            uint32_t t = cp[b]; cp[b] = cp[b - 1]; cp[b - 1] = t; b--;
        }
    }
    /* canonical composition: a character joins the last starter unless a character in
       between has combining class 0 or >= its own ("blocked") */
    size_t w = 0, starter = (size_t)-1;
    int last_cc = -1;   /* class of the last character kept after the starter (-1: none) */
    for (size_t a = 0; a < m; a++) {
        uint32_t c = cp[a];
        int cc = c < 0x110000u ? ccc_of(c) : 0;
        if (starter != (size_t)-1 && (last_cc == -1 || (last_cc > 0 && last_cc < cc))) {
            uint32_t k = compose(cp[starter], c);
            if (k) { cp[starter] = k; continue; }
        }
        if (cc == 0) { starter = w; last_cc = -1; }
        else last_cc = cc;
        cp[w++] = c;
    }
    char *out = (char *)malloc(w * 4 + 1);
    if (!out) { free(cp); *out_len = SIZE_MAX; return NULL; }
    size_t o = 0;
    for (size_t a = 0; a < w; a++) {
        uint32_t c = cp[a];
        if (c >= 0x110000u) out[o++] = (char)(c - 0x110000u);
        else if (c < 0x80) out[o++] = (char)c;
        else if (c < 0x800) { out[o++] = (char)(0xC0 | (c >> 6)); out[o++] = (char)(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { out[o++] = (char)(0xE0 | (c >> 12)); out[o++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[o++] = (char)(0x80 | (c & 0x3F)); }
        else { out[o++] = (char)(0xF0 | (c >> 18)); out[o++] = (char)(0x80 | ((c >> 12) & 0x3F)); out[o++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[o++] = (char)(0x80 | (c & 0x3F)); }
    }
    free(cp);
    *out_len = o;
    return out;
}

static uint32_t rd32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static uint16_t rd16(const uint8_t **p) { uint16_t v; memcpy(&v, *p, 2); *p += 2; return v; }

int tok_load(Tokenizer *t, const uint8_t *data, size_t size) {
    const uint8_t *p = data, *end = data + size;
    memset(t, 0, sizeof *t);
    if (size < 12) return -1;
    t->n_vocab = (int)rd32(&p);
    t->tok = (uint8_t **)calloc(t->n_vocab, sizeof(uint8_t *));
    t->tok_len = (uint16_t *)calloc(t->n_vocab, sizeof(uint16_t));
    t->is_special = (uint8_t *)calloc(t->n_vocab, 1);
    if (!t->tok || !t->tok_len || !t->is_special) return -1;
    for (int i = 0; i < t->n_vocab; i++) {
        if (p + 2 > end) return -1;
        int n = rd16(&p);
        t->tok[i] = (uint8_t *)p; t->tok_len[i] = (uint16_t)n; p += n;
    }
    uint32_t vsize = 1; while (vsize < (uint32_t)t->n_vocab * 2) vsize <<= 1;
    t->vhash_mask = vsize - 1;
    t->vhash = (int32_t *)malloc(sizeof(int32_t) * vsize);
    if (!t->vhash) return -1;
    memset(t->vhash, 0xFF, sizeof(int32_t) * vsize);

    uint32_t n_merges = rd32(&p);
    const uint8_t *merges = p; p += 8ull * n_merges;
    uint32_t n_special = rd32(&p);
    for (uint32_t i = 0; i < n_special; i++) { uint32_t id = rd32(&p); if ((int)id < t->n_vocab) t->is_special[id] = 1; }
    if (p > end) return -1;
    uint32_t flags = p + 4 <= end ? rd32(&p) : 1u;   /* older files: Qwen4 rules */
    t->ignore_merges = (int)(flags & 1); t->nfc = (int)((flags >> 1) & 1); t->digits3 = (int)((flags >> 2) & 1); t->gpt4o = (int)((flags >> 3) & 1);
    t->gpt2 = (int)((flags >> 4) & 1); t->digits1 = (int)((flags >> 5) & 1); t->llama3 = (int)((flags >> 6) & 1);
    t->spm = (int)((flags >> 7) & 1); t->spm_prefix = (int)((flags >> 8) & 3);
    t->tekken = (int)((flags >> 10) & 1);

    for (int i = 0; i < t->n_vocab; i++) {
        if (t->is_special[i] || t->tok_len[i] == 0) continue;
        uint32_t h = fnv(t->tok[i], t->tok_len[i]) & t->vhash_mask;
        while (t->vhash[h] >= 0) h = (h + 1) & t->vhash_mask;
        t->vhash[h] = i;
    }
    for (int b = 0; b < 256; b++) { uint8_t c = (uint8_t)b; t->byte_tok[b] = vocab_find(t, &c, 1); }
    if (t->spm) {   /* the byte tokens are written "<0xXX>" in the vocabulary */
        t->fbv = (int16_t *)malloc(sizeof(int16_t) * t->n_vocab);
        for (int b = 0; b < 256; b++) { t->fb[b] = -1; t->fbtab[b] = (uint8_t)b; }
        for (int i = 0; i < t->n_vocab; i++) {
            t->fbv[i] = -1;
            const uint8_t *q = t->tok[i];
            if (t->tok_len[i] == 6 && q[0] == '<' && q[1] == '0' && q[2] == 'x' && q[5] == '>') {
                int hi = q[3] <= '9' ? q[3] - '0' : q[3] - 'A' + 10, lo = q[4] <= '9' ? q[4] - '0' : q[4] - 'A' + 10;
                if (hi >= 0 && hi < 16 && lo >= 0 && lo < 16) { t->fb[hi * 16 + lo] = i; t->fbv[i] = (int16_t)(hi * 16 + lo); }
            }
        }
        t->unk = tok_special(t, "<unk>");
    }

    uint32_t msize = 1; while (msize < n_merges * 2 + 2) msize <<= 1;
    t->mhash_mask = msize - 1;
    t->mkeys = (uint64_t *)calloc(msize, sizeof(uint64_t));
    t->mrank = (int32_t *)malloc(sizeof(int32_t) * 2 * msize);
    if (!t->mkeys || !t->mrank) return -1;
    for (uint32_t i = 0; i < 2 * msize; i++) t->mrank[i] = -1;
    uint8_t *buf = (uint8_t *)malloc(1 << 16);
    if (!buf) return -1;
    for (uint32_t r = 0; r < n_merges; r++) {
        const uint8_t *q = merges + 8ull * r;
        int a = (int)rd32(&q), b = (int)rd32(&q);
        if (a < 0 || b < 0 || a >= t->n_vocab || b >= t->n_vocab) continue;
        int la = t->tok_len[a], lb = t->tok_len[b];
        if (la + lb > (1 << 16)) continue;
        memcpy(buf, t->tok[a], la); memcpy(buf + la, t->tok[b], lb);
        int res = vocab_find(t, buf, la + lb);
        if (res < 0) continue;
        uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint32_t h = mix64(key) & t->mhash_mask;
        while (t->mrank[2 * h] >= 0) { if (t->mkeys[h] == key) break; h = (h + 1) & t->mhash_mask; }
        if (t->mrank[2 * h] >= 0) continue; /* keep the first (lowest) rank */
        t->mkeys[h] = key; t->mrank[2 * h] = (int32_t)r; t->mrank[2 * h + 1] = res;
    }
    free(buf);
    return 0;
}


/* GGUF byte BPE stores regular entries in the GPT-2 byte alphabet. The
   accepted vocabulary layouts differ in where they store control entries. */
enum { GG_LLAMA_NORM=128000, GG_LLAMA_VOCAB=128256, GG_LFM2_VOCAB=65536,
       GG_LFM3_NORM=124893, GG_LFM3_VOCAB=128000,
       GG_MAX_PIECE=1024, GG_HASH_PROBES=512 };
static int gg_tok_string(const uint8_t **p, const uint8_t *end, const uint8_t **s, size_t *n) {
    if ((size_t)(end-*p)<8) return -1;
    uint64_t l=0;
    for (unsigned i=0;i<8;++i) l|=(uint64_t)(*p)[i]<<(i*8);
    *p+=8;
    if (!l || l>(size_t)(end-*p) || l>4u*GG_MAX_PIECE+1) return -1;
    *s=*p;*n=(size_t)l;*p+=*n;
    return 0;
}
static int gg_tok_decode(const uint8_t *s, size_t n, const int16_t inv[324], uint8_t out[GG_MAX_PIECE]) {
    size_t at=0, k=0;
    while (at<n) {
        unsigned x=s[at++];
        if (x>=128) {
            /* Only U+0000..0143 can belong to the GPT-2 byte alphabet. */
            if (x<0xc2 || x>0xc5 || at==n || (s[at]&0xc0)!=0x80) return -1;
            x=((x&0x1f)<<6)|(s[at++]&0x3f);
        }
        if (x>=324 || inv[x]<0 || k==GG_MAX_PIECE) return -1;
        out[k++]=(uint8_t)inv[x];
    }
    return k ? (int)k : -1;
}
static int gg_tok_exact(const Tokenizer *t, const uint8_t *s, size_t n) {
    uint32_t h=fnv(s,(int)n)&t->vhash_mask;
    for (unsigned j=0;j<GG_HASH_PROBES;++j,h=(h+1)&t->vhash_mask) {
        int k=t->vhash[h];
        if (k<0) return -1;
        if (t->tok_len[k]==n && !memcmp(t->tok[k],s,n)) return k;
    }
    return -1;
}
static int gg_tok_equal(const uint8_t *s, size_t n, const char *name) {
    return n==strlen(name) && !memcmp(s,name,n);
}
static int gg_tok_pad(const uint8_t *s, size_t n, int id) {
    char pad[16];
    int k=snprintf(pad,sizeof pad,"[PAD%d]",id);
    return k>0 && (size_t)k==n && !memcmp(s,pad,n);
}
static int gg_tok_control(const Tokenizer *t, const uint8_t *s, size_t n, int base, int id) {
    if (n<5 || n>128 || s[0]!='<' || s[1]!='|' || s[n-2]!='|' || s[n-1]!='>') return 0;
    for (size_t k=2;k+2<n;++k)
        if (s[k]<0x21 || s[k]>0x7e || s[k]=='|' || s[k]=='<' || s[k]=='>') return 0;
    for (int k=base;k<id;++k)
        if (t->is_special[k] && t->tok_len[k]==n && !memcmp(t->tok[k],s,n)) return 0;
    return 1;
}
static int gg_tok_lfm3_extra(const uint8_t *s, size_t n, uint32_t type, int id) {
    static const char *const prefix[]={
        "<|pad|>","<|startoftext|>","<|endoftext|>","<|fim_pre|>","<|fim_mid|>","<|fim_suf|>",
        "<|im_start|>","<|im_end|>","<think>","</think>","<|tool_list_start|>","<|tool_list_end|>",
        "<|tool_call_start|>","<|tool_call_end|>","<image>"
    };
    static const char *const suffix[]={
        "<|img_thumbnail|>","<|vision_start|>","<|vision_end|>","<|image_split|>",
        "<|audio_start|>","<|text_start|>","<|text_end|>","<|mixed_start|>","<|mixed_end|>",
        "<tools>","</tools>","<tool_call>","</tool_call>","<function=","</function>",
        "<parameter=","</parameter>","<tool_response>","</tool_response>",
        "<additional_tools>","</additional_tools>","<|video|>","<|image|>","<|audio|>","<|audio_out|>"
    };
    if (id<124908)
        return type==((id==124901 || id==124902)?4u:3u) && gg_tok_equal(s,n,prefix[id-GG_LFM3_NORM]);
    if (id<125008) {
        char tile[32];
        int tile_id=id-124908;
        int len=snprintf(tile,sizeof tile,"<|img_row_%d_col_%d|>",1+tile_id/10,1+tile_id%10);
        return type==3 && len>0 && (size_t)len==n && !memcmp(tile,s,n);
    }
    if (id<125033)
        return type==((id>=125017 && id<=125028)?4u:3u) && gg_tok_equal(s,n,suffix[id-125008]);
    return type==5 && gg_tok_pad(s,n,id);
}
int tok_load_gguf_bpe(Tokenizer *t, TokGgufBpeKind kind, uint8_t **text, uint64_t *owned,
                         const uint8_t *pieces, size_t piece_bytes,
                         const uint8_t *types, size_t type_bytes,
                         const uint8_t *pairs, size_t pair_bytes, uint32_t nm) {
    memset(t,0,sizeof *t);*text=NULL;*owned=0;
    int qwen3=kind==TOK_GGUF_BPE_QWEN3, lfm2=kind==TOK_GGUF_BPE_LFM2;
    int lfm3=kind==TOK_GGUF_BPE_LFM3;
    if (!qwen3 && !lfm2 && !lfm3 && kind!=TOK_GGUF_BPE_LLAMA3) return -1;
    int vocab=qwen3?151936:lfm2?GG_LFM2_VOCAB:lfm3?GG_LFM3_VOCAB:GG_LLAMA_VOCAB;
    int base=qwen3?151643:lfm2?0:lfm3?GG_LFM3_NORM:GG_LLAMA_NORM;
    if (!nm || nm>524287 || !pieces || !types || !pairs || piece_bytes>(16u<<20) ||
        type_bytes!=vocab*4u || pair_bytes>(32u<<20)) return -1;
    uint32_t vh=1,mh=1;
    while (vh<2u*(unsigned)vocab) vh<<=1;
    while (mh<2u*nm+2) mh<<=1;
    t->n_vocab=vocab;t->llama3=!qwen3;t->ignore_merges=!qwen3;
    t->gg_qwen3=qwen3;t->nfc=qwen3;
    t->vhash_mask=vh-1;t->mhash_mask=mh-1;
    t->tok=malloc(vocab*sizeof *t->tok);
    t->tok_len=malloc(vocab*sizeof *t->tok_len);
    t->is_special=calloc(vocab,1);
    t->vhash=malloc(vh*sizeof *t->vhash);
    t->mkeys=calloc(mh,sizeof *t->mkeys);
    t->mrank=malloc((size_t)mh*2*sizeof *t->mrank);
    *text=malloc(piece_bytes);
    if (!t->tok || !t->tok_len || !t->is_special || !t->vhash || !t->mkeys || !t->mrank || !*text) goto fail;
    memset(t->vhash,0xff,vh*sizeof *t->vhash);
    memset(t->mrank,0xff,(size_t)mh*2*sizeof *t->mrank);
    int16_t inv[324];
    for (int i=0;i<324;++i) inv[i]=-1;
    int next=256;
    for (int i=0;i<256;++i) {
        int plain=(i>=33 && i<=126)||(i>=161 && i<=172)||(i>=174 && i<=255);
        inv[plain?i:next++]=(int16_t)i;
    }
    const uint8_t *end=pieces+piece_bytes,*p=pieces;
    size_t used=0;
    uint8_t bytes[GG_MAX_PIECE], right[GG_MAX_PIECE], joined[2*GG_MAX_PIECE];
    for (int i=0;i<vocab;++i) {
        const uint8_t *s,*ty=types+4u*(unsigned)i;
        size_t n;
        if (gg_tok_string(&p,end,&s,&n)) goto fail;
        uint32_t type=rd32(&ty);
        size_t len;
        const uint8_t *b;
        if (i<base || (lfm2 && (type==1 || type==4))) {
            if (type!=1) {
                /* The LFM2 tokenizer treats these visible pieces as literal
                   input matches before byte BPE. They also occur in merges. */
                if (!lfm2 || t->n_user_defined>=2 ||
                    (!gg_tok_equal(s,n,"Mathias") && !gg_tok_equal(s,n,"python"))) goto fail;
                t->user_defined[t->n_user_defined++]=i;
            }
            int k=gg_tok_decode(s,n,inv,bytes);
            if (k<0) goto fail;
            len=(size_t)k;b=bytes;
            uint32_t h=fnv(b,k)&t->vhash_mask;
            unsigned j=0;
            for (; t->vhash[h]>=0 && j<GG_HASH_PROBES; ++j,h=(h+1)&t->vhash_mask) {
                int q=t->vhash[h];
                if (t->tok_len[q]==len && !memcmp(t->tok[q],b,len)) goto fail;
            }
            if (j==GG_HASH_PROBES) goto fail;
            t->vhash[h]=i;
        } else if (qwen3) {
            /* Qwen3 uses Qwen2 byte BPE, 26 added entries, then rows
               that pad the embedding table. Exclude both sets from BPE. */
            static const char *const extras[]={
                "<|endoftext|>","<|im_start|>","<|im_end|>","<|object_ref_start|>","<|object_ref_end|>",
                "<|box_start|>","<|box_end|>","<|quad_start|>","<|quad_end|>","<|vision_start|>",
                "<|vision_end|>","<|vision_pad|>","<|image_pad|>","<|video_pad|>","<tool_call>","</tool_call>",
                "<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>","<|repo_name|>",
                "<|file_sep|>","<tool_response>","</tool_response>","<think>","</think>"
            };
            int j=i-base;
            if ((unsigned)j<sizeof extras/sizeof *extras) {
                if (type!=((j==14||j==15||j>=22)?4u:3u) || !gg_tok_equal(s,n,extras[j])) goto fail;
            } else {
                if (type!=5 || !gg_tok_pad(s,n,i)) goto fail;
            }
            len=n;b=s;t->is_special[i]=1;
        } else if (lfm3) {
            if (!gg_tok_lfm3_extra(s,n,type,i)) goto fail;
            /* Only the template may insert these added pieces. Keep their
               literal bytes for output and exclude them from plain-text BPE. */
            len=n;b=s;t->is_special[i]=1;
        } else {
            if (lfm2 && type==5) {
                if (!gg_tok_pad(s,n,i)) goto fail;
            } else if ((type!=3 && (lfm2 || type!=4)) || !gg_tok_control(t,s,n,base,i)) goto fail;
            len=n;b=s;t->is_special[i]=1;
        }
        if (len>piece_bytes-used) goto fail;
        t->tok[i]=*text+used;t->tok_len[i]=(uint16_t)len;
        memcpy(*text+used,b,len);used+=len;
    }
    if (p!=end) goto fail;
    if (lfm2) {
        static const struct { int id; const char *name; } required[]={
            {0,"<|pad|>"},{1,"<|startoftext|>"},{2,"<|endoftext|>"},
            {6,"<|im_start|>"},{7,"<|im_end|>"}
        };
        if (t->n_user_defined!=2) goto fail;
        for (size_t j=0;j<sizeof required/sizeof *required;++j) {
            int id=required[j].id;
            if (!t->is_special[id] || !gg_tok_equal(t->tok[id],t->tok_len[id],required[j].name)) goto fail;
        }
    }
    for (int b=0;b<256;++b) {
        uint8_t c=(uint8_t)b;
        if ((t->byte_tok[b]=gg_tok_exact(t,&c,1))<0) goto fail;
    }
    end=pairs+pair_bytes;p=pairs;
    for (uint32_t i=0;i<nm;++i) {
        const uint8_t *s;
        size_t n;
        if (gg_tok_string(&p,end,&s,&n)) goto fail;
        const uint8_t *sep=memchr(s,' ',n);
        if (!sep || sep==s || sep+1==s+n) goto fail;
        int la=gg_tok_decode(s,(size_t)(sep-s),inv,bytes),
            lb=gg_tok_decode(sep+1,(size_t)(s+n-sep-1),inv,right);
        if (la<0 || lb<0 || la+lb>GG_MAX_PIECE) goto fail;
        int a=gg_tok_exact(t,bytes,(size_t)la),b=gg_tok_exact(t,right,(size_t)lb);
        memcpy(joined,bytes,(size_t)la);memcpy(joined+la,right,(size_t)lb);
        int c=gg_tok_exact(t,joined,(size_t)(la+lb));
        if (a<0 || b<0 || c<0) goto fail;
        uint64_t key=((uint64_t)(unsigned)a<<32)|(unsigned)b;
        uint32_t h=mix64(key)&t->mhash_mask;
        unsigned j=0;
        for (;t->mrank[2*h]>=0 && j<GG_HASH_PROBES;++j,h=(h+1)&t->mhash_mask)
            if (t->mkeys[h]==key) goto fail;
        if (j==GG_HASH_PROBES) goto fail;
        t->mkeys[h]=key;
        t->mrank[2*h]=(int32_t)i;t->mrank[2*h+1]=c;
    }
    if (p!=end) goto fail;
    *owned=(uint64_t)piece_bytes+vocab*(sizeof *t->tok+sizeof *t->tok_len+1u)
        +(uint64_t)vh*sizeof *t->vhash+(uint64_t)mh*(sizeof *t->mkeys+2u*sizeof *t->mrank);
    return 0;
fail:
    tok_free(t);
    free(*text);*text=NULL;
    return -1;
}

void tok_free(Tokenizer *t) {
    free(t->tok); free(t->tok_len); free(t->is_special); free(t->vhash); free(t->mkeys); free(t->mrank); free(t->fbv);
    memset(t, 0, sizeof *t);
}

int tok_gguf_llama3_special(const Tokenizer *t, const char *s) {
    if (!t || !s || t->n_vocab!=GG_LLAMA_VOCAB || !t->is_special) return -1;
    size_t n=strlen(s);
    for (int i=GG_LLAMA_NORM;i<GG_LLAMA_VOCAB;++i)
        if (t->is_special[i] && t->tok_len[i]==n && !memcmp(t->tok[i],s,n)) return i;
    return -1;
}

int tok_special(const Tokenizer *t, const char *s) {
    int n = (int)strlen(s);
    for (int i = 0; i < t->n_vocab; i++)
        if (t->is_special[i] && t->tok_len[i] == n && memcmp(t->tok[i], s, n) == 0) return i;
    /* added tokens that are not marked special (e.g. <think> in Qwen3.5) sit at the end */
    for (int i = t->n_vocab - 1; i >= 0 && i >= t->n_vocab - 1024; i--)
        if (t->tok_len[i] == n && memcmp(t->tok[i], s, n) == 0) return i;
    for (int i = 0; i < 1024 && i < t->n_vocab; i++)   /* ... or at the start (MiniCPM5) */
        if (t->tok_len[i] == n && memcmp(t->tok[i], s, n) == 0) return i;
    return -1;
}

const uint8_t *tok_bytes(const Tokenizer *t, int id, int *len) {
    if (id < 0 || id >= t->n_vocab) { *len = 0; return (const uint8_t *)""; }
    if (t->fbv && t->fbv[id] >= 0) { *len = 1; return &t->fbtab[t->fbv[id]]; }   /* a byte token stands for its one byte */
    *len = t->tok_len[id];
    return t->tok[id];
}

/* SentencePiece-style BPE (Llama 2, TinyLlama, Mistral): the text is cut into code points (the converter stores the vocabulary's "\u2581" as a space, so
   text and tokens use the same bytes); each code point is a token, or its bytes are <0xXX> tokens when the vocabulary has none for it; then the pair
   with the lowest merge rank (the leftmost on a tie) is merged again and again until none is left. The whole text is one piece (no pre-tokenizer), so
   this uses a heap and a linked list: O(n log n). */
typedef struct { int id, next, prev; } SpmSym;
typedef struct { int rank, left, lid, rid; } SpmItem;
static void spm_push(SpmItem **h, int *n, int *cap, SpmItem it) {
    if (*n == *cap) { *cap = *cap ? *cap * 2 : 256; *h = (SpmItem *)realloc(*h, sizeof(SpmItem) * (size_t)*cap); }
    SpmItem *a = *h; int i = (*n)++;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (a[p].rank < it.rank || (a[p].rank == it.rank && a[p].left <= it.left)) break;
        a[i] = a[p]; i = p;
    }
    a[i] = it;
}
static SpmItem spm_pop(SpmItem *a, int *n) {
    SpmItem top = a[0], it = a[--(*n)];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && (a[c + 1].rank < a[c].rank || (a[c + 1].rank == a[c].rank && a[c + 1].left < a[c].left))) c++;
        if (it.rank < a[c].rank || (it.rank == a[c].rank && it.left <= a[c].left)) break;
        a[i] = a[c]; i = c;
    }
    if (*n > 0) a[i] = it;
    return top;
}
int tok_encode_spm(const Tokenizer *t, const char *text, size_t len, int *out, int cap, int prefix) {
    const uint8_t *s = (const uint8_t *)text;
    SpmSym *sym = (SpmSym *)malloc(sizeof(SpmSym) * (len * 4 + 8));   /* a code point gives at most 4 byte tokens */
    int ns = 0;
    if (prefix == 1 || (prefix == 2 && !(len > 0 && s[0] == ' '))) {   /* the dummy space (Mistral's Metaspace adds it only when the text does not start with a space) */
        uint8_t sp = ' '; int id = vocab_find(t, &sp, 1); if (id >= 0) { sym[ns].id = id; ns++; }
    }
    for (size_t i = 0; i < len;) {
        int l = 1;
        uint32_t c = utf8_at(s, len, i, &l);
        (void)c;
        if (l < 1) l = 1;
        int id = vocab_find(t, s + i, l);
        if (id >= 0) { sym[ns].id = id; ns++; }
        else for (int k = 0; k < l; k++) { int b = t->fb[s[i + k]]; sym[ns].id = b >= 0 ? b : t->unk; ns++; }
        i += (size_t)l;
    }
    for (int i = 0; i < ns; i++) { sym[i].next = i + 1 < ns ? i + 1 : -1; sym[i].prev = i - 1; }
    SpmItem *heap = NULL; int hn = 0, hc = 0;
    for (int i = 0; i + 1 < ns; i++) {
        int res, r = merge_find(t, sym[i].id, sym[i + 1].id, &res);
        if (r >= 0) spm_push(&heap, &hn, &hc, (SpmItem){r, i, sym[i].id, sym[i + 1].id});
    }
    while (hn > 0) {
        SpmItem it = spm_pop(heap, &hn);
        int l = it.left, r = sym[l].next;
        if (sym[l].id != it.lid || r < 0 || sym[r].id != it.rid) continue;   /* stale */
        int res, rk = merge_find(t, it.lid, it.rid, &res);
        if (rk < 0) continue;
        sym[l].id = res; sym[l].next = sym[r].next; sym[r].id = -1;
        if (sym[l].next >= 0) sym[sym[l].next].prev = l;
        if (sym[l].next >= 0) {   /* the new pairs to the right and to the left */
            int nx = sym[l].next, r2, k2 = merge_find(t, sym[l].id, sym[nx].id, &r2);
            if (k2 >= 0) spm_push(&heap, &hn, &hc, (SpmItem){k2, l, sym[l].id, sym[nx].id});
        }
        if (sym[l].prev >= 0) {
            int p = sym[l].prev, r3, k3 = merge_find(t, sym[p].id, sym[l].id, &r3);
            if (k3 >= 0) spm_push(&heap, &hn, &hc, (SpmItem){k3, p, sym[p].id, sym[l].id});
        }
    }
    free(heap);
    int n = 0;
    for (int i = 0; i >= 0 && ns > 0; i = sym[i].next) {
        if (n >= cap) { free(sym); return -1; }
        out[n++] = sym[i].id;
        if (sym[i].next < 0) break;
    }
    free(sym);
    return n;
}

/* BPE on one piece */
static int bpe_piece(const Tokenizer *t, const uint8_t *s, int n, int *out, int cap) {
    if (t->tekken) {
        if (n <= 0) return 0;
        if (n == 1) {
            int id = t->byte_tok[s[0]];
            if (id < 0 || cap < 1) return -1;
            out[0] = id;
            return 1;
        }
        int stack_pos[128];
        int *pos = (n + 1 <= 128) ? stack_pos : (int *)malloc(sizeof(int) * (size_t)(n + 1));
        if (!pos) return -1;
        for (int i = 0; i <= n; i++) pos[i] = i;
        int m = n;
        for (;;) {
            int best = -1, best_rank = 0x7fffffff;
            for (int i = 0; i + 1 < m; i++) {
                int r = vocab_find(t, s + pos[i], pos[i + 2] - pos[i]);
                if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
            }
            if (best < 0) break;
            memmove(pos + best + 1, pos + best + 2, sizeof(int) * (size_t)(m - best - 1));
            m--;
        }
        if (m > cap) { if (pos != stack_pos) free(pos); return -1; }
        for (int i = 0; i < m; i++) {
            int len = pos[i + 1] - pos[i];
            int id = (len == 1) ? t->byte_tok[s[pos[i]]] : vocab_find(t, s + pos[i], len);
            if (id < 0) { if (pos != stack_pos) free(pos); return -1; }
            out[i] = id;
        }
        if (pos != stack_pos) free(pos);
        return m;
    }
    int whole = t->ignore_merges ? vocab_find(t, s, n) : -1;
    if (whole >= 0) { if (cap < 1) return -1; out[0] = whole; return 1; }
    if (n <= 0 || (size_t)n > SIZE_MAX / sizeof(int)) return -1;
    int *ids = (int *)malloc(sizeof(int) * n);
    if (!ids) return -1;
    int m = 0;
    for (int i = 0; i < n; i++) ids[m++] = t->byte_tok[s[i]];
    for (;;) {
        int best = -1, best_rank = 0x7fffffff, best_res = -1;
        for (int i = 0; i + 1 < m; i++) {
            int res, r = merge_find(t, ids[i], ids[i + 1], &res);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; best_res = res; }
        }
        if (best < 0) break;
        ids[best] = best_res;
        memmove(ids + best + 1, ids + best + 2, sizeof(int) * (m - best - 2));
        m--;
    }
    if (m > cap) { free(ids); return -1; }
    memcpy(out, ids, sizeof(int) * m);
    free(ids);
    return m;
}

static int encode_bpe_text(const Tokenizer *t, const uint8_t *s, size_t len, int *out, int cap) {
    size_t i = 0;
    int count = 0;
    int marks = !(t->digits3 || t->llama3 || t->gg_qwen3);
    int ngroup = t->llama3 ? 3 : 1;
    while (i < len) {
        size_t seg = len;   /* MiniCPM5: numbers are cut out first (groups of up to 3 digits) and the */
        int dg = t->digits1 ? 1 : t->digits3 ? 3 : 0;   /* rules below then run on the text between them as if it ended there    */
        if (dg) {
            int l;
            for (size_t q = i; q < len; q += (size_t)l)
                if (is_N(utf8_at(s, len, q, &l))) { seg = q; break; }
            if (seg == i) {
                size_t e = i;
                for (int d = 0; d < dg && e < len; d++) { if (!is_N(utf8_at(s, len, e, &l))) break; e += (size_t)l; }
                int k = bpe_piece(t, s + i, (int)(e - i), out + count, cap - count);
                if (k < 0) return -1;
                count += k; i = e;
                continue;
            }
        }
        while (i < seg) {
            size_t e = (t->gpt4o || t->tekken) ? next_piece_g4_mode(s, seg, i, t->tekken) : t->gpt2 ? next_piece_gpt2(s, seg, i) :
                next_piece(s, seg, i, marks, ngroup);
            if (e - i > INT_MAX) return -1;
            int k = bpe_piece(t, s + i, (int)(e - i), out + count, cap - count);
            if (k < 0) return -1;
            count += k;
            i = e;
        }
    }
    return count;
}

/* Split out visible user-defined pieces even in a larger word, as llama.cpp
   does for BPE with control-token parsing disabled. The two accepted LFM2
   literals cannot overlap. */
static int next_user_defined(const Tokenizer *t, const uint8_t *s, size_t len, size_t *at) {
    for (size_t i = 0; i < len; ++i) {
        for (int j = 0; j < t->n_user_defined; ++j) {
            int id = t->user_defined[j];
            size_t n = t->tok_len[id];
            if (n <= len - i && !memcmp(s + i, t->tok[id], n)) {
                *at = i;
                return id;
            }
        }
    }
    *at = len;
    return -1;
}

int tok_encode(const Tokenizer *t, const char *text, size_t len, int *out, int cap) {
    if (t->spm) return tok_encode_spm(t, text, len, out, cap, t->spm_prefix);
    size_t nlen = 0;
    char *norm = t->nfc ? nfc((const uint8_t *)text, len, &nlen) : NULL;
    if (nlen == SIZE_MAX) return -1;
    const uint8_t *s = norm ? (const uint8_t *)norm : (const uint8_t *)text;
    if (norm) len = nlen;
    int count = 0;
    for (size_t i = 0; i < len;) {
        size_t plain = len - i;
        int id = t->n_user_defined ? next_user_defined(t, s + i, plain, &plain) : -1;
        int written = encode_bpe_text(t, s + i, plain, out + count, cap - count);
        if (written < 0) { count = -1; break; }
        count += written;
        i += plain;
        if (id < 0) break;
        if (count >= cap) { count = -1; break; }
        out[count++] = id;
        i += t->tok_len[id];
    }
    free(norm);
    return count;
}
