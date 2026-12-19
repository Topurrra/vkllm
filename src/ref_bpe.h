/* Checked mapped vocabulary and ranked BPE for the two isolated CPU references.
 * Each tokenizer supplies its own starting symbols, splitting and decoding. */
#ifndef VKLLM_REF_BPE_H
#define VKLLM_REF_BPE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_MERGES = 1048576, MAX_INPUT = 1 << 20, MAX_PIECE = 65535 };
typedef struct {
    const uint8_t *offsets, *order, *pool, *pairs;
    uint32_t n_pairs;
    int vocab;
} RefBpe;

static uint32_t le32(const uint8_t *p) {
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static const uint8_t *ref_piece(const RefBpe *t, int id, int *len) {
    if (!len) return NULL;
    *len = 0;
    if (!t || id < 0 || id >= t->vocab) return NULL;
    uint32_t off = le32(t->offsets + id * 4);
    *len = (int)(le32(t->offsets + id * 4 + 4) - off);
    return t->pool + off;
}

static int compare_piece(const RefBpe *t, int id, const uint8_t *s, int n) {
    int len;
    const uint8_t *p = ref_piece(t, id, &len);
    int cmp = memcmp(p, s, (size_t)(len < n ? len : n));
    return cmp ? cmp : len - n;
}

static int lookup(const RefBpe *t, const uint8_t *s, int n) {
    int lo = 0, hi = t->vocab;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        int id = (int)le32(t->order + mid * 4);
        int cmp = compare_piece(t, id, s, n);
        if (!cmp) return id;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

static int validate_vocab(const RefBpe *t, uint32_t pool_size) {
    if (le32(t->offsets) || le32(t->offsets + 4 * t->vocab) != pool_size) return 0;
    for (int id = 0; id < t->vocab; ++id) {
        uint32_t a = le32(t->offsets + 4 * id), b = le32(t->offsets + 4 * id + 4);
        if (a >= b || b > pool_size || b - a > MAX_PIECE) return 0;
    }
    /* A strictly sorted list of valid ids matching the vocabulary size is also a permutation. */
    int previous = -1;
    for (int i = 0; i < t->vocab; ++i) {
        uint32_t id = le32(t->order + 4 * i);
        if (id >= (uint32_t)t->vocab) return 0;
        int n;
        const uint8_t *p = ref_piece(t, (int)id, &n);
        if (previous >= 0 && compare_piece(t, previous, p, n) >= 0) return 0;
        previous = (int)id;
    }
    return 1;
}

static int validate_pairs(const RefBpe *t) {
    uint32_t vocab = (uint32_t)t->vocab;
    uint8_t seen[(MAX_MERGES + 7) / 8] = {0};
    uint64_t previous = 0;
    for (uint32_t i = 0; i < t->n_pairs; ++i) {
        const uint8_t *p = t->pairs + i * 16;
        uint32_t a = le32(p), b = le32(p + 4), c = le32(p + 8), rank = le32(p + 12);
        if (a >= vocab || b >= vocab || c >= vocab || rank >= t->n_pairs) return 0;
        uint64_t key = ((uint64_t)a << 32) | b;
        if ((i && key <= previous) || (seen[rank / 8] & (1u << (rank % 8)))) return 0;
        previous = key;
        seen[rank / 8] |= (uint8_t)(1u << (rank % 8));
        int la, lb, lc;
        const uint8_t *x = ref_piece(t, (int)a, &la);
        const uint8_t *y = ref_piece(t, (int)b, &lb);
        const uint8_t *z = ref_piece(t, (int)c, &lc);
        if (la + lb != lc || memcmp(z, x, (size_t)la) || memcmp(z + la, y, (size_t)lb))
            return 0;
    }
    return 1;
}

/* Header: family magic, vocabulary size, byte pool length, merge count.
 * Then optional family data, offsets, lexicographic ids, pool and pairs. */
static int ref_open(RefBpe *t, const uint8_t *blob, size_t size, const char *magic,
                    int vocab, size_t extra) {
    const size_t fixed = 16 + extra + (2 * (size_t)vocab + 1) * 4;
    if (!blob || size < fixed || size > (128u << 20) ||
        memcmp(blob, magic, 4) || le32(blob + 4) != (uint32_t)vocab) return 0;
    uint32_t pool = le32(blob + 8), count = le32(blob + 12);
    if (!count || count > MAX_MERGES || pool > size - fixed ||
        size - fixed - pool != count * 16) return 0;
    t->vocab = vocab;
    t->offsets = blob + 16 + extra;
    t->order = t->offsets + (vocab + 1) * 4;
    t->pool = t->order + vocab * 4;
    t->pairs = t->pool + pool;
    t->n_pairs = count;
    return validate_vocab(t, pool) && validate_pairs(t);
}

/* Merge candidates are ordered by rank and then leftmost byte position.
 * A deleted position or a different rank at that position makes a queued
 * candidate stale. Each merge introduces at most two new candidates. */
typedef struct { int id, prev, next; } Symbol;
typedef struct { int rank, pos; } Candidate;

static const uint8_t *pair_at(const RefBpe *t, const Symbol *sym, int pos) {
    if (pos < 0 || sym[pos].id < 0 || sym[pos].next < 0) return NULL;
    uint32_t a = (uint32_t)sym[pos].id, b = (uint32_t)sym[sym[pos].next].id;
    uint32_t lo = 0, hi = t->n_pairs;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        const uint8_t *p = t->pairs + mid * 16;
        uint32_t left = le32(p), right = le32(p + 4);
        if (left == a && right == b) return p;
        if (left < a || (left == a && right < b)) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

static int earlier(Candidate a, Candidate b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static void enqueue(const RefBpe *t, const Symbol *sym, int pos, Candidate *q, int *count) {
    const uint8_t *pair = pair_at(t, sym, pos);
    if (!pair) return;
    Candidate item = {(int)le32(pair + 12), pos};
    int i = (*count)++;
    while (i && earlier(item, q[(i - 1) / 2])) {
        q[i] = q[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    q[i] = item;
}

static Candidate dequeue(Candidate *q, int *count) {
    Candidate top = q[0], item = q[--*count];
    int i = 0;
    while (2 * i + 1 < *count) {
        int child = 2 * i + 1;
        if (child + 1 < *count && earlier(q[child + 1], q[child])) ++child;
        if (!earlier(q[child], item)) break;
        q[i] = q[child];
        i = child;
    }
    q[i] = item;
    return top;
}

static int ref_merge(const RefBpe *t, Symbol *sym, int n, int *out, int cap) {
    if (!n) return 0;
    if (!cap || n < 0 || n > MAX_INPUT + 256) return -1;
    Candidate *q = (Candidate *)malloc(3 * (size_t)n * sizeof(Candidate));
    int used = 0, count = 0;
    if (!q) return -1;
    for (int i = 0; i < n; ++i) {
        sym[i].prev = i - 1;
        sym[i].next = i + 1 < n ? i + 1 : -1;
    }
    for (int i = 0; i < n - 1; ++i) enqueue(t, sym, i, q, &count);
    while (count) {
        Candidate item = dequeue(q, &count);
        int i = item.pos;
        const uint8_t *p = pair_at(t, sym, i);
        if (!p || (int)le32(p + 12) != item.rank) continue;
        int j = sym[i].next, after = sym[j].next;
        sym[i].id = (int)le32(p + 8);
        sym[i].next = after;
        sym[j].id = -1;
        if (after >= 0) sym[after].prev = i;
        enqueue(t, sym, sym[i].prev, q, &count);
        enqueue(t, sym, i, q, &count);
    }
    for (int i = 0; i >= 0; i = sym[i].next) {
        if (used == cap) goto fail;
        out[used++] = sym[i].id;
    }
    free(q);
    return used;
fail:
    free(q);
    return -1;
}

/* Return the UTF-8 scalar width. Reject overlong encodings and surrogates. */
static int ref_utf8(const uint8_t *s, int n, uint32_t *out) {
    if (n <= 0) return -1;
    uint32_t cp = s[0];
    if (cp < 128) {
        *out = cp;
        return 1;
    }
    if (cp < 0xc2 || cp > 0xf4) return -1;
    int more = cp < 0xe0 ? 1 : cp < 0xf0 ? 2 : 3;
    if (more >= n) return -1;
    cp &= 0x7fu >> (more + 1);
    for (int j = 1; j <= more; ++j) {
        uint8_t b = s[j];
        if ((b & 0xc0) != 0x80) return -1;
        cp = (cp << 6) | (b & 0x3f);
    }
    if ((more == 2 && cp < 0x800) || (more == 3 && cp < 0x10000) ||
        (cp >= 0xd800 && cp <= 0xdfff) || cp >= 0x110000) return -1;
    *out = cp;
    return more + 1;
}

#endif
