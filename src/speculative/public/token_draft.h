/* Reusable zero-weight token-stream speculative drafter (AutoCopy + M6.1 syntax).
 * Header-only so any text runtime can draft lossless candidate continuations
 * without extra model weights, VRAM, or family-specific tokenizer coupling. */
#pragma once

#include <stdint.h>
#include <string.h>

#define TD_BUCKETS 4096

typedef struct TokenDraft {
    int32_t tri[TD_BUCKETS][4];
    int32_t bi[TD_BUCKETS][4];
    int32_t stem[TD_BUCKETS][2];
    int cursor, streak, consec_zero, cooldown;
} TokenDraft;

typedef const uint8_t *(*TokenDraftPieceFn)(const void *tok, int id, int *len);
typedef int (*TokenDraftLookupFn)(const void *tok, const uint8_t *bytes, int len);
typedef int (*TokenDraftBadFn)(const void *tok, int id);

static inline uint32_t td_hash3(int a, int b, int c) {
    uint32_t x = 2166136261u;
    x = (x ^ (uint32_t)a) * 16777619u;
    x = (x ^ (uint32_t)b) * 16777619u;
    x = (x ^ (uint32_t)c) * 16777619u;
    return (x ^ (x >> 16)) & (TD_BUCKETS - 1);
}

static inline uint32_t td_hash2(int a, int b) {
    uint32_t x = 2166136261u;
    x = (x ^ (uint32_t)a) * 16777619u;
    x = (x ^ (uint32_t)b) * 16777619u;
    return (x ^ (x >> 16)) & (TD_BUCKETS - 1);
}

static inline uint32_t td_hash_bytes(const uint8_t *p, int n) {
    uint32_t x = 2166136261u;
    for (int i = 0; i < n; ++i) x = (x ^ (uint32_t)p[i]) * 16777619u;
    return (x ^ (x >> 16)) & (TD_BUCKETS - 1);
}

static inline int td_ident_start(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static inline int td_ident_char(uint8_t c) {
    return td_ident_start(c) || (c >= '0' && c <= '9');
}

static inline int td_ident_stem(const void *tok, TokenDraftPieceFn piece_fn, int id,
                                const uint8_t **out_p, int *out_n) {
    int len = 0;
    const uint8_t *b = piece_fn(tok, id, &len);
    if (!b || len <= 0) return 0;
    if (b[0] == ' ') { ++b; --len; }
    if (len < 3 || len > 32 || !td_ident_start(b[0])) return 0;
    for (int i = 1; i < len; ++i) if (!td_ident_char(b[i])) return 0;
    *out_p = b;
    *out_n = len;
    return 1;
}

static inline int td_is_subword_cont(const void *tok, TokenDraftPieceFn piece_fn, int id) {
    int len = 0;
    const uint8_t *b = piece_fn(tok, id, &len);
    if (!b || len < 1 || len > 24) return 0;
    for (int i = 0; i < len; ++i) if (!td_ident_char(b[i])) return 0;
    return 1;
}

static inline int td_is_code_anchor(const void *tok, TokenDraftPieceFn piece_fn, int id) {
    int len = 0;
    const uint8_t *b = piece_fn(tok, id, &len);
    if (!b || len <= 0) return 0;
    while (len > 0 && (b[0] == ' ' || b[0] == '\t')) { ++b; --len; }
    if (len <= 0) return 0;
    int all_id = 1;
    for (int i = 0; i < len; ++i) {
        uint8_t c = b[i];
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || c == '_' ||
            c == '{' || c == '}' || c == '(' || c == ')' || c == '[' || c == ']' ||
            c == ';' || c == '=' || c == '<' || c == '>' || c == '/' || c == '*' ||
            c == '&' || c == '|' || c == '+' || c == '!' || c == '~' || c == '^' ||
            c == '%' || c == '#' || c == '@' || c == '$' || c == '\\' || c == ':')
            return 1;
        if (!td_ident_char(c)) all_id = 0;
    }
    return all_id && len >= 5;
}

static inline int td_starts_with_kw(const uint8_t *s, int n, const char *kw) {
    int klen = (int)strlen(kw);
    return n >= klen && memcmp(s, kw, (size_t)klen) == 0;
}

static inline int td_is_py_block_start(const uint8_t *s, int n) {
    return td_starts_with_kw(s, n, "def ") || td_starts_with_kw(s, n, "class ") ||
           td_starts_with_kw(s, n, "if ") || td_starts_with_kw(s, n, "elif ") ||
           td_starts_with_kw(s, n, "else:") || td_starts_with_kw(s, n, "for ") ||
           td_starts_with_kw(s, n, "while ") || td_starts_with_kw(s, n, "try:") ||
           td_starts_with_kw(s, n, "except") || td_starts_with_kw(s, n, "finally:") ||
           td_starts_with_kw(s, n, "with ") || td_starts_with_kw(s, n, "async ") ||
           td_starts_with_kw(s, n, "match ") || td_starts_with_kw(s, n, "case ");
}

static inline int td_is_block_exit_stmt(const uint8_t *s, int n) {
    return td_starts_with_kw(s, n, "return;") || td_starts_with_kw(s, n, "return ") ||
           td_starts_with_kw(s, n, "break;") || td_starts_with_kw(s, n, "continue;") ||
           td_starts_with_kw(s, n, "goto ");
}

static inline int td_seq_at(const int *hist, int nhist, const int *tail, int i) {
    return i < nhist ? hist[i] : tail[i - nhist];
}

static inline int td_predict_indent(const void *tok, TokenDraftPieceFn piece_fn,
                                    TokenDraftLookupFn lookup_fn, TokenDraftBadFn bad_fn,
                                    int leave_one_default,
                                    const int *hist, int nhist, const int *tail, int ntail) {
    int total = nhist + ntail;
    if (total < 1) return -1;
    int last_id = td_seq_at(hist, nhist, tail, total - 1);
    if (bad_fn(tok, last_id)) return -1;
    int llen = 0;
    const uint8_t *lb = piece_fn(tok, last_id, &llen);
    if (!lb || llen <= 0 || lb[llen - 1] != '\n') return -1;

    int end_len = llen;
    while (end_len > 0 && (lb[end_len - 1] == '\n' || lb[end_len - 1] == '\r')) --end_len;
    int nl_count = llen - end_len;

    uint8_t rev[256];
    int rlen = 0, first_tok_idx = total - 1, found_prev_nl = 0;
    int scan_idx = total - 2;
    if (end_len == 0) {
        if (scan_idx < 0) return -1;
    } else {
        for (int p = end_len - 1; p >= 0; --p) {
            if (lb[p] == '\n') { found_prev_nl = 1; break; }
            if (rlen < (int)sizeof rev) rev[rlen++] = lb[p];
        }
    }
    int min_idx = scan_idx - 31;
    if (min_idx < 0) min_idx = 0;
    for (int i = scan_idx; !found_prev_nl && i >= min_idx; --i) {
        int id = td_seq_at(hist, nhist, tail, i);
        if (bad_fn(tok, id)) break;
        int bl = 0;
        const uint8_t *bb = piece_fn(tok, id, &bl);
        if (!bb || bl <= 0) continue;
        int hit = -1;
        for (int p = bl - 1; p >= 0; --p) {
            if (bb[p] == '\n') { hit = p; break; }
        }
        int start_p = hit >= 0 ? hit + 1 : 0;
        for (int p = bl - 1; p >= start_p; --p) {
            if (rlen < (int)sizeof rev) rev[rlen++] = bb[p];
        }
        if (start_p < bl) first_tok_idx = i;
        if (hit >= 0) { found_prev_nl = 1; break; }
    }
    if (rlen <= 0) return -1;

    uint8_t line[256];
    for (int i = 0; i < rlen; ++i) line[i] = rev[rlen - 1 - i];
    int cur_spaces = 0, cur_tabs = 0;
    while (cur_spaces < rlen && line[cur_spaces] == ' ') ++cur_spaces;
    if (cur_spaces == 0) {
        while (cur_tabs < rlen && line[cur_tabs] == '\t') ++cur_tabs;
    }
    if (nl_count >= 2 && end_len == 0 && cur_spaces == 0 && cur_tabs == 0) return -1;

    int code_start = cur_spaces > 0 ? cur_spaces : cur_tabs;
    int code_end = rlen;
    {
        int in_sq = 0, in_dq = 0;
        for (int i = code_start; i < rlen; ++i) {
            uint8_t c = line[i];
            if (c == '\\' && (in_sq || in_dq) && i + 1 < rlen) { ++i; continue; }
            if (c == '\'' && !in_dq) in_sq = !in_sq;
            else if (c == '"' && !in_sq) in_dq = !in_dq;
            else if (!in_sq && !in_dq && c == '/' && i + 1 < rlen && line[i + 1] == '/') {
                code_end = i;
                break;
            }
        }
    }
    while (code_end > code_start &&
           (line[code_end - 1] == ' ' || line[code_end - 1] == '\t' || line[code_end - 1] == '\r'))
        --code_end;
    int code_len = code_end - code_start;
    uint8_t last_ch = code_len > 0 ? line[code_end - 1] : 0;

    int block_open = (last_ch == '{') ||
        (last_ch == ':' && ((cur_spaces > 0 || cur_tabs > 0) ||
                            td_is_py_block_start(line + code_start, code_len)));
    int block_exit = (last_ch == ';') && td_is_block_exit_stmt(line + code_start, code_len);

    if (cur_tabs > 0) {
        int target_tabs = cur_tabs;
        if (block_open) target_tabs = cur_tabs + 1;
        else if (block_exit && cur_tabs >= 2) target_tabs = cur_tabs - 1;
        if (target_tabs < 1 || target_tabs > 16) return -1;
        static const uint8_t TABS[17] = "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t";
        int tid = lookup_fn(tok, TABS, target_tabs);
        return (tid >= 0 && !bad_fn(tok, tid)) ? tid : -1;
    }

    int first_ws_len = 0;
    if (cur_spaces > 0 && first_tok_idx >= 0 && first_tok_idx < total) {
        int fid = td_seq_at(hist, nhist, tail, first_tok_idx);
        int flen = 0;
        const uint8_t *fb = piece_fn(tok, fid, &flen);
        if (fb && flen >= 1 && flen <= 32) {
            int all_sp = 1;
            for (int j = 0; j < flen; ++j) if (fb[j] != ' ') { all_sp = 0; break; }
            if (all_sp) first_ws_len = flen;
        }
    }
    int leave_one = (cur_spaces > 0 && first_ws_len > 0 && cur_spaces > first_ws_len) ? 1
                  : (cur_spaces > 0 && first_ws_len == cur_spaces) ? 0
                  : leave_one_default;

    int unit = 4;
    {
        int lim = total - 1, stop = lim - 96;
        if (stop < 0) stop = 0;
        for (int i = lim - 1; i >= stop; --i) {
            int id = td_seq_at(hist, nhist, tail, i);
            if (bad_fn(tok, id)) continue;
            int bl = 0;
            const uint8_t *bb = piece_fn(tok, id, &bl);
            if (!bb || bl <= 0 || bb[bl - 1] != '\n' || i + 1 >= total) continue;
            int nid = td_seq_at(hist, nhist, tail, i + 1);
            if (bad_fn(tok, nid)) continue;
            int nl = 0;
            const uint8_t *nb = piece_fn(tok, nid, &nl);
            if (!nb || nl < 1 || nl > 8) continue;
            int all_sp = 1;
            for (int j = 0; j < nl; ++j) if (nb[j] != ' ') { all_sp = 0; break; }
            if (!all_sp) continue;
            int col = nl + leave_one;
            if (col == 2) { unit = 2; break; }
            if (col == 4) { unit = 4; break; }
        }
    }

    int target_col = cur_spaces;
    if (block_open) target_col = cur_spaces + unit;
    else if (block_exit && cur_spaces >= 2 * unit) target_col = cur_spaces - unit;
    if (target_col <= 0) return -1;

    int want_ws = target_col - leave_one;
    if (want_ws < 1 || want_ws > 32) return -1;
    static const uint8_t SPACES[33] = "                                ";
    int id = lookup_fn(tok, SPACES, want_ws);
    return (id >= 0 && !bad_fn(tok, id)) ? id : -1;
}

static inline int td_code_fence_nl(const void *tok, TokenDraftPieceFn piece_fn,
                                   TokenDraftLookupFn lookup_fn, TokenDraftBadFn bad_fn,
                                   int prev_tok, int current_tok) {
    if (bad_fn(tok, prev_tok) || bad_fn(tok, current_tok)) return -1;
    int plen = 0, clen = 0;
    const uint8_t *pb = piece_fn(tok, prev_tok, &plen);
    const uint8_t *cb = piece_fn(tok, current_tok, &clen);
    if (!pb || plen < 3 || memcmp(pb + plen - 3, "```", 3) != 0) return -1;
    if (!cb || clen < 1 || clen > 12) return -1;
    for (int i = 0; i < clen; ++i) {
        uint8_t c = cb[i];
        int ok = td_ident_char(c) || c == '+' || c == '#' || c == '-';
        if (!ok) return -1;
    }
    static const uint8_t NL[1] = { '\n' };
    int id = lookup_fn(tok, NL, 1);
    return (id >= 0 && !bad_fn(tok, id)) ? id : -1;
}

static inline void token_draft_reset(TokenDraft *ac) {
    if (ac) memset(ac, 0, sizeof *ac);
}

static inline void token_draft_tick(TokenDraft *ac) {
    if (ac && ac->cooldown > 0) --ac->cooldown;
}

static inline void token_draft_feedback(TokenDraft *ac, int is_moe, int drafted, int accepted) {
    if (!ac || drafted <= 0) return;
    if (accepted >= drafted) {
        ++ac->streak;
        ac->consec_zero = 0;
        ac->cooldown = 0;
    } else if (accepted > 0) {
        ac->streak = 0;
        ac->consec_zero = 0;
        ac->cooldown = 0;
    } else {
        ac->streak = 0;
        ++ac->consec_zero;
        if (is_moe && ac->consec_zero >= 2) ac->cooldown = 6;
    }
}

static inline int token_draft_propose(TokenDraft *ac, const void *tok,
                                      TokenDraftPieceFn piece_fn,
                                      TokenDraftLookupFn lookup_fn,
                                      TokenDraftBadFn bad_fn,
                                      int is_moe, int syntax_spec, int leave_one_default,
                                      const int *hist, int nhist, int current_tok,
                                      int max_k, int *out) {
    if (!ac || !tok || !piece_fn || !lookup_fn || !bad_fn || !hist || !out ||
        nhist < 3 || max_k < 1 || bad_fn(tok, current_tok))
        return 0;
    if (ac->cursor > nhist - 1) memset(ac, 0, sizeof *ac);
    for (int e = ac->cursor; e < nhist - 1; ++e) {
        if (e >= 2 && !bad_fn(tok, hist[e - 2]) && !bad_fn(tok, hist[e - 1]) && !bad_fn(tok, hist[e])) {
            uint32_t b = td_hash3(hist[e - 2], hist[e - 1], hist[e]);
            ac->tri[b][3] = ac->tri[b][2];
            ac->tri[b][2] = ac->tri[b][1];
            ac->tri[b][1] = ac->tri[b][0];
            ac->tri[b][0] = e + 1;
        }
        if (syntax_spec) {
            if (e >= 1 && !bad_fn(tok, hist[e - 1]) && !bad_fn(tok, hist[e])) {
                uint32_t b2 = td_hash2(hist[e - 1], hist[e]);
                ac->bi[b2][3] = ac->bi[b2][2];
                ac->bi[b2][2] = ac->bi[b2][1];
                ac->bi[b2][1] = ac->bi[b2][0];
                ac->bi[b2][0] = e + 1;
            }
            if (!bad_fn(tok, hist[e]) && !bad_fn(tok, hist[e + 1])) {
                const uint8_t *st = NULL;
                int slen = 0;
                if (td_ident_stem(tok, piece_fn, hist[e], &st, &slen) &&
                    td_is_subword_cont(tok, piece_fn, hist[e + 1])) {
                    uint32_t bs = td_hash_bytes(st, slen);
                    ac->stem[bs][1] = ac->stem[bs][0];
                    ac->stem[bs][0] = e + 1;
                }
            }
        }
    }
    ac->cursor = nhist - 1;

    int best_e = -1, best_L = 0;
    if (!bad_fn(tok, hist[nhist - 2]) && !bad_fn(tok, hist[nhist - 1])) {
        uint32_t b = td_hash3(hist[nhist - 2], hist[nhist - 1], current_tok);
        for (int s = 0; s < 4; ++s) {
            int end1 = ac->tri[b][s];
            if (end1 <= 0) break;
            int e = end1 - 1;
            if (e < 2 || e >= nhist - 1) continue;
            if (hist[e] != current_tok || hist[e - 1] != hist[nhist - 1] ||
                hist[e - 2] != hist[nhist - 2]) continue;
            int w = 3;
            while (w < 64 && e - w >= 0 && nhist - w >= 0 && hist[e - w] == hist[nhist - w]) ++w;
            if (w > best_L || (w == best_L && e > best_e)) {
                best_L = w;
                best_e = e;
            }
        }
    }

    int min_L = (is_moe && ac->cooldown > 0) ? 4 : 3;
    if (best_L >= min_L && best_e >= 0) {
        int want = !is_moe ? (best_L >= 4 ? 7 : 4)
                           : ((best_L >= 7 || ac->streak >= 1) ? 7 : (best_L >= 4 ? 5 : 3));
        if (want > max_k) want = max_k;
        if (want > 7) want = 7;
        int have = nhist - 1 - best_e, cnt = 0;
        for (int k = 0; k < want; ++k) {
            int v = k < have ? hist[best_e + 1 + k] : k == have ? current_tok : out[k - have - 1];
            if (bad_fn(tok, v)) break;
            out[cnt++] = v;
        }
        if (cnt > 0) {
            if (syntax_spec && cnt < max_k && cnt < 7) {
                int ext[8];
                ext[0] = current_tok;
                for (int k = 0; k < cnt; ++k) ext[1 + k] = out[k];
                int ind = td_predict_indent(tok, piece_fn, lookup_fn, bad_fn, leave_one_default,
                                            hist, nhist, ext, 1 + cnt);
                if (ind >= 0) out[cnt++] = ind;
            }
            return cnt;
        }
    }

    if (syntax_spec && ac->cooldown == 0 && !bad_fn(tok, hist[nhist - 1]) &&
        (td_is_code_anchor(tok, piece_fn, hist[nhist - 1]) ||
         td_is_code_anchor(tok, piece_fn, current_tok))) {
        uint32_t b2 = td_hash2(hist[nhist - 1], current_tok);
        int match_e = -1, first_next = -1, second_next = -1, conflict = 0, agree2 = 1, nmatch = 0;
        for (int s = 0; s < 4; ++s) {
            int end1 = ac->bi[b2][s];
            if (end1 <= 0) break;
            int e = end1 - 1;
            if (e < 1 || e >= nhist - 1) continue;
            if (hist[e] != current_tok || hist[e - 1] != hist[nhist - 1]) continue;
            int nxt = hist[e + 1];
            if (bad_fn(tok, nxt)) { conflict = 1; break; }
            if (nmatch == 0) {
                match_e = e;
                first_next = nxt;
                second_next = (e + 2 < nhist && !bad_fn(tok, hist[e + 2])) ? hist[e + 2] : -1;
            } else {
                if (nxt != first_next) { conflict = 1; break; }
                int nxt2 = (e + 2 < nhist && !bad_fn(tok, hist[e + 2])) ? hist[e + 2] : -1;
                if (nxt2 != second_next) agree2 = 0;
            }
            ++nmatch;
        }
        if (nmatch > 0 && !conflict && match_e >= 0) {
            int want = (agree2 && second_next >= 0) ? (is_moe ? 3 : 4) : 2;
            if (want > max_k) want = max_k;
            int have = nhist - 1 - match_e, cnt = 0;
            for (int k = 0; k < want; ++k) {
                int v = k < have ? hist[match_e + 1 + k] : k == have ? current_tok : out[k - have - 1];
                if (bad_fn(tok, v)) break;
                out[cnt++] = v;
            }
            if (cnt > 0) {
                if (cnt < max_k && cnt < 7) {
                    int ext[8];
                    ext[0] = current_tok;
                    for (int k = 0; k < cnt; ++k) ext[1 + k] = out[k];
                    int ind = td_predict_indent(tok, piece_fn, lookup_fn, bad_fn, leave_one_default,
                                                hist, nhist, ext, 1 + cnt);
                    if (ind >= 0) out[cnt++] = ind;
                }
                return cnt;
            }
        }
    }

    if (syntax_spec && ac->cooldown == 0) {
        const uint8_t *st = NULL;
        int slen = 0;
        if (td_ident_stem(tok, piece_fn, current_tok, &st, &slen)) {
            uint32_t bs = td_hash_bytes(st, slen);
            int match_e = -1, first_next = -1, conflict = 0;
            for (int s = 0; s < 2; ++s) {
                int end1 = ac->stem[bs][s];
                if (end1 <= 0) break;
                int e = end1 - 1;
                if (e < 0 || e >= nhist - 1) continue;
                const uint8_t *est = NULL;
                int eslen = 0;
                if (!td_ident_stem(tok, piece_fn, hist[e], &est, &eslen) ||
                    eslen != slen || memcmp(est, st, (size_t)slen) != 0)
                    continue;
                int nxt = hist[e + 1];
                if (bad_fn(tok, nxt) || !td_is_subword_cont(tok, piece_fn, nxt)) continue;
                if (match_e < 0) { match_e = e; first_next = nxt; }
                else if (nxt != first_next) { conflict = 1; break; }
            }
            if (match_e >= 0 && !conflict) {
                int want = max_k < 3 ? max_k : 3, cnt = 0;
                for (int k = 0; k < want && match_e + 1 + k < nhist; ++k) {
                    int v = hist[match_e + 1 + k];
                    if (bad_fn(tok, v) || !td_is_subword_cont(tok, piece_fn, v)) break;
                    out[cnt++] = v;
                }
                if (cnt > 0) return cnt;
            }
        }
    }

    if (ac->cooldown == 0 && syntax_spec) {
        int fnl = td_code_fence_nl(tok, piece_fn, lookup_fn, bad_fn, hist[nhist - 1], current_tok);
        if (fnl >= 0) { out[0] = fnl; return 1; }
        int ind = td_predict_indent(tok, piece_fn, lookup_fn, bad_fn, leave_one_default,
                                    hist, nhist, &current_tok, 1);
        if (ind >= 0) { out[0] = ind; return 1; }
    }
    return 0;
}
