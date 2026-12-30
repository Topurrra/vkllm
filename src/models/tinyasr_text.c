/* Native C23 port of tinyasr text/word-span processing and Aho-Corasick context biasing.
 * Reference: tinyasr/src/text.rs and tinyasr/src/context.rs. */

#include "models/tinyasr_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TASR_LAG_DEFAULT           0.32
#define TASR_DEFAULT_CONTEXT_SCORE 1.3f
#define TASR_CTX_MAX_PHRASES       32u

/* -------------------------------------------------------------------------
 * Dynamic Byte Buffer Helper
 * ------------------------------------------------------------------------- */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} TasrBuf;

static int buf_reserve(TasrBuf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1u) return -1;
    size_t need = b->len + add + 1u;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 32u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    char *p = (char *)realloc(b->data, ncap);
    if (!p) return -1;
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int buf_push_mem(TasrBuf *b, const char *s, size_t n) {
    if (buf_reserve(b, n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int buf_push_cp(TasrBuf *b, uint32_t cp) {
    char tmp[4];
    int n = tasr_utf8_encode(cp, tmp);
    return buf_push_mem(b, tmp, (size_t)n);
}

static char *buf_finish(TasrBuf *b) {
    if (!b->data) {
        char *empty = (char *)malloc(1u);
        if (empty) empty[0] = '\0';
        return empty;
    }
    b->data[b->len] = '\0';
    char *res = b->data;
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    return res;
}

static void buf_free(TasrBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static char *text_strndup(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0 && s) memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

/* -------------------------------------------------------------------------
 * UTF-8 Encode / Decode & Unicode Character Helpers
 * ------------------------------------------------------------------------- */
int tasr_utf8_decode(const char *s, size_t len, uint32_t *cp) {
    if (!s || len == 0) {
        if (cp) *cp = 0;
        return 0;
    }
    const uint8_t *u = (const uint8_t *)s;
    uint8_t b0 = u[0];
    if (b0 < 0x80u) {
        if (cp) *cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (len >= 2u && (u[1] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(u[1] & 0x3Fu);
            if (c >= 0x80u) {
                if (cp) *cp = c;
                return 2;
            }
        }
        if (cp) *cp = 0xFFFDu;
        return 1;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (len >= 3u && (u[1] & 0xC0u) == 0x80u && (u[2] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x0Fu) << 12) |
                         ((uint32_t)(u[1] & 0x3Fu) << 6) |
                         (uint32_t)(u[2] & 0x3Fu);
            if (c >= 0x800u && !(c >= 0xD800u && c <= 0xDFFFu)) {
                if (cp) *cp = c;
                return 3;
            }
        }
        if (cp) *cp = 0xFFFDu;
        return 1;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (len >= 4u && (u[1] & 0xC0u) == 0x80u && (u[2] & 0xC0u) == 0x80u && (u[3] & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x07u) << 18) |
                         ((uint32_t)(u[1] & 0x3Fu) << 12) |
                         ((uint32_t)(u[2] & 0x3Fu) << 6) |
                         (uint32_t)(u[3] & 0x3Fu);
            if (c >= 0x10000u && c <= 0x10FFFFu) {
                if (cp) *cp = c;
                return 4;
            }
        }
        if (cp) *cp = 0xFFFDu;
        return 1;
    }
    if (cp) *cp = 0xFFFDu;
    return 1;
}

int tasr_utf8_encode(uint32_t cp, char out[4]) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = 0xFFFDu;
    }
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = (char)(0xF0u | (cp >> 18));
    out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4;
}

size_t tasr_utf8_char_count(const char *s) {
    if (!s) return 0;
    size_t len = strlen(s);
    size_t off = 0, cnt = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        off += (size_t)n;
        cnt++;
    }
    return cnt;
}

static int cp_is_whitespace(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return 1;
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return 1;
    if (cp >= 0x2000u && cp <= 0x200Au) return 1;
    return 0;
}

static int cp_is_digit(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return 1;
    if (cp >= 0x0660u && cp <= 0x0669u) return 1; /* Arabic-Indic */
    if (cp >= 0x06F0u && cp <= 0x06F9u) return 1; /* Extended Arabic-Indic / Persian */
    if (cp >= 0x0966u && cp <= 0x096Fu) return 1; /* Devanagari */
    if (cp >= 0x09E6u && cp <= 0x09EFu) return 1; /* Bengali */
    if (cp >= 0x0A66u && cp <= 0x0A6Fu) return 1; /* Gurmukhi */
    if (cp >= 0x0AE6u && cp <= 0x0AEFu) return 1; /* Gujarati */
    if (cp >= 0x0B66u && cp <= 0x0B6Fu) return 1; /* Oriya */
    if (cp >= 0x0BE6u && cp <= 0x0BEFu) return 1; /* Tamil */
    if (cp >= 0x0C66u && cp <= 0x0C6Fu) return 1; /* Telugu */
    if (cp >= 0x0CE6u && cp <= 0x0CEFu) return 1; /* Kannada */
    if (cp >= 0x0D66u && cp <= 0x0D6Fu) return 1; /* Malayalam */
    if (cp >= 0x0E50u && cp <= 0x0E59u) return 1; /* Thai */
    if (cp >= 0x0ED0u && cp <= 0x0ED9u) return 1; /* Lao */
    if (cp >= 0x0F20u && cp <= 0x0F29u) return 1; /* Tibetan */
    if (cp >= 0x1040u && cp <= 0x1049u) return 1; /* Myanmar */
    if (cp >= 0x17E0u && cp <= 0x17E9u) return 1; /* Khmer */
    if (cp >= 0xFF10u && cp <= 0xFF19u) return 1; /* Fullwidth */
    return 0;
}

static int cp_is_alpha(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp < 0x80u) return 0;
    /* Latin-1 Supplement letters */
    if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return 1;
    if (cp >= 0x00C0u && cp <= 0x00FFu && cp != 0x00D7u && cp != 0x00F7u) return 1;
    /* Latin Extended-A/B, IPA, Spacing Modifiers */
    if (cp >= 0x0100u && cp <= 0x02AFu) return 1;
    if (cp >= 0x02B0u && cp <= 0x02C1u) return 1;
    /* Greek & Coptic */
    if (cp == 0x0370u || cp == 0x0371u || cp == 0x0372u || cp == 0x0373u || cp == 0x0376u || cp == 0x0377u || cp == 0x037Fu) return 1;
    if (cp == 0x0386u || (cp >= 0x0388u && cp <= 0x038Au) || cp == 0x038Cu || (cp >= 0x038Eu && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03FFu)) return 1;
    /* Cyrillic + Supplement */
    if (cp >= 0x0400u && cp <= 0x0481u) return 1;
    if (cp >= 0x048Au && cp <= 0x052Fu) return 1;
    /* Armenian */
    if ((cp >= 0x0531u && cp <= 0x0556u) || cp == 0x0559u || (cp >= 0x0560u && cp <= 0x0588u)) return 1;
    /* Hebrew */
    if (cp >= 0x05D0u && cp <= 0x05F2u) return 1;
    /* Arabic / Persian / Urdu / Pashto / Sindhi / Kurdish */
    if ((cp >= 0x0620u && cp <= 0x064Au) || (cp >= 0x066Eu && cp <= 0x066Fu) ||
        (cp >= 0x0671u && cp <= 0x06D3u) || cp == 0x06D5u || (cp >= 0x06E5u && cp <= 0x06E6u) ||
        (cp >= 0x06EEu && cp <= 0x06EFu) || (cp >= 0x06FAu && cp <= 0x06FCu) || cp == 0x06FFu) return 1;
    if (cp >= 0x0750u && cp <= 0x077Fu) return 1;
    if (cp >= 0x08A0u && cp <= 0x08CEu) return 1;
    /* Devanagari through Malayalam, Sinhala, Thai, Lao */
    if (cp >= 0x0904u && cp <= 0x0939u) return 1;
    if (cp >= 0x0958u && cp <= 0x0961u) return 1;
    if (cp >= 0x0971u && cp <= 0x097Fu) return 1;
    if (cp >= 0x0985u && cp <= 0x09B9u) return 1;
    if (cp >= 0x09DCu && cp <= 0x09E1u) return 1;
    if (cp >= 0x0A05u && cp <= 0x0A39u) return 1;
    if (cp >= 0x0A59u && cp <= 0x0A5Eu) return 1;
    if (cp >= 0x0A85u && cp <= 0x0AB9u) return 1;
    if (cp >= 0x0B05u && cp <= 0x0B39u) return 1;
    if (cp >= 0x0B83u && cp <= 0x0BB9u) return 1;
    if (cp >= 0x0C05u && cp <= 0x0C39u) return 1;
    if (cp >= 0x0C85u && cp <= 0x0CB9u) return 1;
    if (cp >= 0x0D05u && cp <= 0x0D3Au) return 1;
    if (cp >= 0x0D85u && cp <= 0x0DC6u) return 1;
    /* Thai (letters & vowels, excluding punctuation/digits) */
    if (cp >= 0x0E01u && cp <= 0x0E3Au) return 1;
    if (cp >= 0x0E40u && cp <= 0x0E46u) return 1;
    /* Lao */
    if (cp >= 0x0E81u && cp <= 0x0EB9u) return 1;
    if (cp >= 0x0EC0u && cp <= 0x0EC6u) return 1;
    /* Tibetan */
    if (cp >= 0x0F40u && cp <= 0x0F6Cu) return 1;
    /* Myanmar */
    if (cp >= 0x1000u && cp <= 0x102Au) return 1;
    if (cp >= 0x1050u && cp <= 0x1055u) return 1;
    /* Georgian (Mkhedruli, Asomtavruli, Mtavruli) */
    if ((cp >= 0x10A0u && cp <= 0x10FAu) || (cp >= 0x10FCu && cp <= 0x10FFu)) return 1;
    if (cp >= 0x1C90u && cp <= 0x1CBAu) return 1;
    /* Hangul Jamo */
    if (cp >= 0x1100u && cp <= 0x11FFu) return 1;
    /* Ethiopic (Amharic, Tigrinya) */
    if (cp >= 0x1200u && cp <= 0x135Au) return 1;
    /* Khmer letters & independent vowels */
    if ((cp >= 0x1780u && cp <= 0x17B3u) || cp == 0x17D7u || cp == 0x17DCu) return 1;
    /* Mongolian */
    if (cp >= 0x1820u && cp <= 0x1878u) return 1;
    /* Latin Extended Additional (Vietnamese etc.) & Greek Extended */
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return 1;
    if (cp >= 0x1F00u && cp <= 0x1FFCu) return 1;
    /* Hiragana, Katakana, Bopomofo, Hangul Compat Jamo */
    if ((cp >= 0x3041u && cp <= 0x3096u) || (cp >= 0x309Du && cp <= 0x309Fu)) return 1;
    if ((cp >= 0x30A1u && cp <= 0x30FAu) || (cp >= 0x30FCu && cp <= 0x30FFu)) return 1;
    if (cp >= 0x3105u && cp <= 0x318Eu) return 1;
    /* CJK Unified Ideographs & Extensions */
    if (cp >= 0x3400u && cp <= 0x4DBFu) return 1;
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return 1;
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return 1; /* Hangul Syllables */
    if (cp >= 0xF900u && cp <= 0xFAFFu) return 1; /* CJK Compatibility Ideographs */
    if (cp >= 0x20000u && cp <= 0x2FA1Fu) return 1; /* CJK Ext B..F */
    /* Fullwidth Latin */
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return 1;
    if (cp >= 0xFF66u && cp <= 0xFF9Fu) return 1; /* Halfwidth Katakana */
    return 0;
}

static int cp_is_alnum(uint32_t cp) {
    return cp_is_alpha(cp) || cp_is_digit(cp);
}

static uint32_t cp_to_upper(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return cp - 32u;
    if (cp < 0x80u) return cp;
    /* Latin-1 Supplement */
    if (cp >= 0x00E0u && cp <= 0x00FEu && cp != 0x00F7u) return cp - 32u;
    if (cp == 0x00FFu) return 0x0178u; /* ÿ -> Ÿ */
    if (cp == 0x00B5u) return 0x039Cu; /* µ -> Μ */
    /* Latin Extended-A */
    if (cp >= 0x0101u && cp <= 0x0137u && (cp & 1u) == 1u) return cp - 1u;
    if (cp == 0x0131u) return 'I'; /* ı -> I */
    if (cp >= 0x013Au && cp <= 0x0148u && (cp & 1u) == 0u) return cp - 1u;
    if (cp >= 0x014Bu && cp <= 0x0177u && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x017Au && cp <= 0x017Eu && (cp & 1u) == 0u) return cp - 1u;
    if (cp == 0x017Fu) return 'S';
    /* Latin Extended-B (selected common pairs) */
    if (cp == 0x01A1u || cp == 0x01B0u) return cp - 1u; /* ơ -> Ơ, ư -> Ư */
    if (cp >= 0x01CEu && cp <= 0x01DCu && (cp & 1u) == 0u) return cp - 1u;
    if (cp >= 0x01DFu && cp <= 0x01EFu && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x01F9u && cp <= 0x021Fu && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x0223u && cp <= 0x0233u && (cp & 1u) == 1u) return cp - 1u;
    if (cp == 0x0259u) return 0x018Fu; /* ə -> Ə (Azerbaijani) */
    /* Greek & Coptic */
    if (cp == 0x03ACu) return 0x0386u;
    if (cp >= 0x03ADu && cp <= 0x03AFu) return cp - 0x25u;
    if (cp >= 0x03B1u && cp <= 0x03C1u) return cp - 0x20u;
    if (cp == 0x03C2u) return 0x03A3u; /* ς -> Σ */
    if (cp >= 0x03C3u && cp <= 0x03CBu) return cp - 0x20u;
    if (cp == 0x03CCu) return 0x038Cu;
    if (cp == 0x03CDu) return 0x038Eu;
    if (cp == 0x03CEu) return 0x038Fu;
    /* Cyrillic */
    if (cp >= 0x0430u && cp <= 0x044Fu) return cp - 0x20u;
    if (cp >= 0x0450u && cp <= 0x045Fu) return cp - 0x50u;
    if (cp >= 0x0461u && cp <= 0x0481u && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x048Bu && cp <= 0x04BFu && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x04C2u && cp <= 0x04CEu && (cp & 1u) == 0u) return cp - 1u;
    if (cp == 0x04CFu) return 0x04C0u;
    if (cp >= 0x04D1u && cp <= 0x052Fu && (cp & 1u) == 1u) return cp - 1u;
    /* Armenian */
    if (cp >= 0x0561u && cp <= 0x0586u) return cp - 0x30u;
    /* Latin Extended Additional (Vietnamese etc.) */
    if (cp >= 0x1E01u && cp <= 0x1E95u && (cp & 1u) == 1u) return cp - 1u;
    if (cp >= 0x1EA1u && cp <= 0x1EFFu && (cp & 1u) == 1u) return cp - 1u;
    /* Fullwidth Latin */
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return cp - 32u;
    return cp;
}

static uint32_t cp_to_lower(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32u;
    if (cp < 0x80u) return cp;
    /* Latin-1 Supplement */
    if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) return cp + 32u;
    /* Latin Extended-A */
    if (cp >= 0x0100u && cp <= 0x0136u && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x0130u) return 'i'; /* İ -> i */
    if (cp >= 0x0139u && cp <= 0x0147u && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x014Au && cp <= 0x0176u && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x0178u) return 0x00FFu;
    if (cp >= 0x0179u && cp <= 0x017Du && (cp & 1u) == 1u) return cp + 1u;
    /* Latin Extended-B */
    if (cp == 0x018Fu) return 0x0259u; /* Ə -> ə */
    if (cp == 0x01A0u || cp == 0x01AFu) return cp + 1u;
    if (cp >= 0x01CDu && cp <= 0x01DBu && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x01DEu && cp <= 0x01EEu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x01F8u && cp <= 0x021Eu && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x0222u && cp <= 0x0232u && (cp & 1u) == 0u) return cp + 1u;
    /* Greek & Coptic */
    if (cp == 0x0386u) return 0x03ACu;
    if (cp >= 0x0388u && cp <= 0x038Au) return cp + 0x25u;
    if (cp == 0x038Cu) return 0x03CCu;
    if (cp == 0x038Eu) return 0x03CDu;
    if (cp == 0x038Fu) return 0x03CEu;
    if (cp >= 0x0391u && cp <= 0x03A1u) return cp + 0x20u;
    if (cp >= 0x03A3u && cp <= 0x03ABu) return cp + 0x20u;
    /* Cyrillic */
    if (cp >= 0x0400u && cp <= 0x040Fu) return cp + 0x50u;
    if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 0x20u;
    if (cp >= 0x0460u && cp <= 0x0480u && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x048Au && cp <= 0x04BEu && (cp & 1u) == 0u) return cp + 1u;
    if (cp == 0x04C0u) return 0x04CFu;
    if (cp >= 0x04C1u && cp <= 0x04CDu && (cp & 1u) == 1u) return cp + 1u;
    if (cp >= 0x04D0u && cp <= 0x052Eu && (cp & 1u) == 0u) return cp + 1u;
    /* Armenian */
    if (cp >= 0x0531u && cp <= 0x0556u) return cp + 0x30u;
    /* Georgian Mtavruli */
    if (cp >= 0x1C90u && cp <= 0x1CBAu) return cp - 0x0BC0u;
    /* Latin Extended Additional */
    if (cp >= 0x1E00u && cp <= 0x1E94u && (cp & 1u) == 0u) return cp + 1u;
    if (cp >= 0x1EA0u && cp <= 0x1EFEu && (cp & 1u) == 0u) return cp + 1u;
    /* Fullwidth Latin */
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return cp + 32u;
    return cp;
}

static int cp_is_upper(uint32_t cp) {
    return cp_to_lower(cp) != cp;
}

static int cp_is_lower(uint32_t cp) {
    return cp_to_upper(cp) != cp;
}

/* -------------------------------------------------------------------------
 * TasrW Allocation & Cloning
 * ------------------------------------------------------------------------- */
void tasr_w_free(TasrW *w) {
    if (!w) return;
    free(w->w);
    free(w->ts);
    w->w = NULL;
    w->w_len = 0;
    w->ts = NULL;
    w->n_ts = 0;
}

void tasr_w_vec_free(TasrW *ws, size_t n) {
    if (!ws) return;
    for (size_t i = 0; i < n; i++) tasr_w_free(&ws[i]);
    free(ws);
}

static int tasr_w_clone_into(TasrW *dst, const TasrW *src) {
    memset(dst, 0, sizeof(*dst));
    dst->w = text_strndup(src->w ? src->w : "", src->w_len);
    if (!dst->w) return -1;
    dst->w_len = src->w_len;
    dst->t = src->t;
    dst->te = src->te;
    dst->tw = src->tw;
    dst->lp = src->lp;
    dst->join = src->join;
    if (src->n_ts > 0 && src->ts) {
        dst->ts = (TasrTokTime *)malloc(src->n_ts * sizeof(TasrTokTime));
        if (!dst->ts) {
            tasr_w_free(dst);
            return -1;
        }
        memcpy(dst->ts, src->ts, src->n_ts * sizeof(TasrTokTime));
        dst->n_ts = src->n_ts;
    }
    return 0;
}

TasrW *tasr_w_clone_vec(const TasrW *src, size_t n) {
    if (n == 0 || !src) return NULL;
    TasrW *dst = (TasrW *)calloc(n, sizeof(TasrW));
    if (!dst) return NULL;
    for (size_t i = 0; i < n; i++) {
        if (tasr_w_clone_into(&dst[i], &src[i]) != 0) {
            tasr_w_vec_free(dst, i);
            return NULL;
        }
    }
    return dst;
}

/* -------------------------------------------------------------------------
 * Pieces -> Words (text.rs::words)
 * ------------------------------------------------------------------------- */
static int starts_with_sp_underline(const char *p) {
    const uint8_t *u = (const uint8_t *)p;
    return u[0] == 0xE2u && u[1] == 0x96u && u[2] == 0x81u;
}

static int str_has_alnum(const char *s, size_t len) {
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        if (cp_is_alnum(cp)) return 1;
        off += (size_t)n;
    }
    return 0;
}

static char *strip_sp_underline(const char *p, size_t *out_len) {
    size_t len = strlen(p);
    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    size_t i = 0;
    while (i < len) {
        if (i + 3u <= len &&
            (uint8_t)p[i] == 0xE2u && (uint8_t)p[i + 1u] == 0x96u && (uint8_t)p[i + 2u] == 0x81u) {
            i += 3u;
            continue;
        }
        if (buf_push_mem(&b, p + i, 1u) != 0) {
            buf_free(&b);
            return NULL;
        }
        i++;
    }
    if (out_len) *out_len = b.len;
    return buf_finish(&b);
}

int tasr_text_words(char *const *pieces, size_t n_pieces, const TasrToken *tk, size_t n_tk,
                    double t0, TasrW **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!tk || n_tk == 0) return 0;

    TasrW *vec = NULL;
    size_t count = 0, cap = 0;

    for (size_t i = 0; i < n_tk; i++) {
        if (tk[i].id == TASR_EOU_TOKEN) continue;
        const char *p = (pieces && tk[i].id < n_pieces && pieces[tk[i].id]) ? pieces[tk[i].id] : "";
        double t = t0 + (double)tk[i].frame * 0.04;

        if (count > 0 && !starts_with_sp_underline(p)) {
            TasrW *last = &vec[count - 1u];
            size_t plen = strlen(p);
            TasrTokTime *nts = (TasrTokTime *)realloc(last->ts, (last->n_ts + 1u) * sizeof(TasrTokTime));
            if (!nts) {
                tasr_w_vec_free(vec, count);
                return -1;
            }
            last->ts = nts;
            last->ts[last->n_ts].off = last->w_len;
            last->ts[last->n_ts].time = t;
            last->n_ts++;

            char *nw = (char *)realloc(last->w, last->w_len + plen + 1u);
            if (!nw) {
                tasr_w_vec_free(vec, count);
                return -1;
            }
            memcpy(nw + last->w_len, p, plen + 1u);
            last->w = nw;
            last->w_len += plen;
            last->te = t;
            if (str_has_alnum(p, plen)) last->tw = t;
            last->lp = tk[i].logp;
        } else {
            if (count == cap) {
                size_t ncap = cap ? cap * 2u : 16u;
                TasrW *nv = (TasrW *)realloc(vec, ncap * sizeof(TasrW));
                if (!nv) {
                    tasr_w_vec_free(vec, count);
                    return -1;
                }
                vec = nv;
                cap = ncap;
            }
            size_t wlen = 0;
            char *wstr = strip_sp_underline(p, &wlen);
            TasrTokTime *ts = (TasrTokTime *)malloc(sizeof(TasrTokTime));
            if (!wstr || !ts) {
                free(wstr);
                free(ts);
                tasr_w_vec_free(vec, count);
                return -1;
            }
            ts[0].off = 0;
            ts[0].time = t;
            TasrW *cur = &vec[count++];
            cur->w = wstr;
            cur->w_len = wlen;
            cur->t = t;
            cur->te = t;
            cur->tw = t;
            cur->lp = tk[i].logp;
            cur->ts = ts;
            cur->n_ts = 1u;
            cur->join = 0;
        }
    }

    /* Retain only non-empty words */
    size_t write = 0;
    for (size_t i = 0; i < count; i++) {
        if (vec[i].w_len == 0) {
            tasr_w_free(&vec[i]);
        } else {
            if (write != i) vec[write] = vec[i];
            write++;
        }
    }
    if (write == 0) {
        free(vec);
        vec = NULL;
    }
    *out = vec;
    *n_out = write;
    return 0;
}

/* -------------------------------------------------------------------------
 * Timed Units: Word / CJK Char / Khmer Syllables (text.rs::units)
 * ------------------------------------------------------------------------- */
typedef struct {
    size_t   byte_off;
    uint32_t cp;
} CharIdx;

typedef struct {
    size_t start;
    size_t end;
} Cluster;

static int collect_char_indices(const char *s, size_t len, CharIdx **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (len == 0) return 0;
    CharIdx *arr = (CharIdx *)malloc(len * sizeof(CharIdx));
    if (!arr) return -1;
    size_t off = 0, cnt = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        arr[cnt].byte_off = off;
        arr[cnt].cp = cp;
        cnt++;
        off += (size_t)n;
    }
    *out = arr;
    *n_out = cnt;
    return 0;
}

static double lookup_tok_time(const TasrW *w, size_t bt) {
    for (size_t i = w->n_ts; i > 0; i--) {
        if (w->ts[i - 1u].off <= bt) return w->ts[i - 1u].time;
    }
    return w->t;
}

static int push_unit_w(TasrW **vec, size_t *cnt, size_t *cap, const char *s, size_t slen,
                       double t, double te, float lp, int join) {
    if (*cnt == *cap) {
        size_t ncap = *cap ? (*cap * 2u) : 16u;
        TasrW *nv = (TasrW *)realloc(*vec, ncap * sizeof(TasrW));
        if (!nv) return -1;
        *vec = nv;
        *cap = ncap;
    }
    char *wstr = text_strndup(s, slen);
    TasrTokTime *ts = (TasrTokTime *)malloc(sizeof(TasrTokTime));
    if (!wstr || !ts) {
        free(wstr);
        free(ts);
        return -1;
    }
    ts[0].off = 0;
    ts[0].time = t;
    TasrW *dst = &(*vec)[(*cnt)++];
    dst->w = wstr;
    dst->w_len = slen;
    dst->t = t;
    dst->te = te;
    dst->tw = te;
    dst->lp = lp;
    dst->ts = ts;
    dst->n_ts = 1u;
    dst->join = join;
    return 0;
}

static int is_wide_cp(uint32_t c) {
    return c >= 0x2E80u && cp_is_alpha(c);
}

static int is_char_opening(uint32_t c) {
    return c == 0x00ABu || c == 0x201Cu || c == 0x300Cu || c == 0x300Eu ||
           c == 0x300Au || c == '(' || c == 0xFF08u || c == '"';
}

static int is_char_run_sep(uint32_t c) {
    return c == '.' || c == ',' || c == ':' || c == '\'' || c == '-' || c == '%';
}

static int emit_char_units(const TasrW *w, TasrW **vec, size_t *cnt, size_t *cap) {
    CharIdx *ch = NULL;
    size_t nch = 0;
    if (collect_char_indices(w->w, w->w_len, &ch, &nch) != 0) return -1;
    if (nch == 0) {
        free(ch);
        return 0;
    }
    Cluster *cl = (Cluster *)malloc(nch * sizeof(Cluster));
    if (!cl) {
        free(ch);
        return -1;
    }
    size_t ncl = 0;
    size_t a = 0;
    for (size_t i = 1; i <= nch; i++) {
        int split = (i == nch);
        if (!split) {
            uint32_t c = ch[i].cp;
            uint32_t p = ch[i - 1u].cp;
            int run_c = cp_is_alnum(c) && !is_wide_cp(c);
            int run_p = cp_is_alnum(p) && !is_wide_cp(p);
            if (!is_char_opening(p) &&
                (is_wide_cp(c) || is_char_opening(c) || (run_c && !(run_p || is_char_run_sep(p))))) {
                split = 1;
            }
        }
        if (split) {
            cl[ncl].start = a;
            cl[ncl].end = i;
            ncl++;
            a = i;
        }
    }
    int rc = 0;
    for (size_t k = 0; k < ncl; k++) {
        size_t x = cl[k].start;
        size_t y = cl[k].end;
        size_t b0 = ch[x].byte_off;
        size_t b1 = ch[y - 1u].byte_off;
        size_t end = (y < nch) ? ch[y].byte_off : w->w_len;
        double t = lookup_tok_time(w, b0);
        double te = lookup_tok_time(w, b1);
        if (push_unit_w(vec, cnt, cap, w->w + b0, end - b0, t, te, w->lp, (k > 0 || w->join) ? 1 : 0) != 0) {
            rc = -1;
            break;
        }
    }
    free(cl);
    free(ch);
    return rc;
}

static int is_khmer_cp(uint32_t c) {
    return c >= 0x1780u && c <= 0x17FFu;
}

static int is_khmer_latin(uint32_t c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
    return cp_is_alpha(c) && !is_khmer_cp(c);
}

static int khmer_bare(const CharIdx *ch, Cluster r) {
    uint32_t first = ch[r.start].cp;
    if (!(first >= 0x1780u && first <= 0x17A2u)) return 0;
    for (size_t i = r.start + 1u; i < r.end; i++) {
        uint32_t c = ch[i].cp;
        if (!((c >= 0x17C9u && c <= 0x17D1u) || c == 0x17D3u || c == 0x17DDu)) return 0;
    }
    return 1;
}

static int khmer_has(const CharIdx *ch, Cluster r, uint32_t target) {
    for (size_t i = r.start; i < r.end; i++) {
        if (ch[i].cp == target) return 1;
    }
    return 0;
}

static int emit_khmer_units(const TasrW *w, TasrW **vec, size_t *cnt, size_t *cap) {
    CharIdx *ch = NULL;
    size_t nch = 0;
    if (collect_char_indices(w->w, w->w_len, &ch, &nch) != 0) return -1;
    int any_kh = 0;
    for (size_t i = 0; i < nch; i++) {
        if (is_khmer_cp(ch[i].cp)) {
            any_kh = 1;
            break;
        }
    }
    if (!any_kh) {
        free(ch);
        if (*cnt == *cap) {
            size_t ncap = *cap ? (*cap * 2u) : 16u;
            TasrW *nv = (TasrW *)realloc(*vec, ncap * sizeof(TasrW));
            if (!nv) return -1;
            *vec = nv;
            *cap = ncap;
        }
        if (tasr_w_clone_into(&(*vec)[*cnt], w) != 0) return -1;
        (*cnt)++;
        return 0;
    }

    Cluster *cl = (Cluster *)malloc(nch * sizeof(Cluster));
    if (!cl) {
        free(ch);
        return -1;
    }
    size_t ncl = 0;
    size_t a = 0;
    for (size_t i = 1; i <= nch; i++) {
        int split = (i == nch);
        if (!split) {
            uint32_t c = ch[i].cp;
            uint32_t p = ch[i - 1u].cp;
            if (p != 0x17D2u) {
                if (c >= 0x1780u && c <= 0x17B3u) {
                    split = 1;
                } else if (is_khmer_latin(c)) {
                    if (!(is_khmer_latin(p) || p == '.' || p == ',' || p == ':' || p == '\'' || p == '-')) {
                        split = 1;
                    }
                } else if (c == 0x00ABu || c == '(' || c == '"' || c == 0x201Cu) {
                    split = 1;
                }
            }
        }
        if (split) {
            cl[ncl].start = a;
            cl[ncl].end = i;
            ncl++;
            a = i;
        }
    }

    uint8_t *fin = (uint8_t *)calloc(ncl, 1u);
    uint8_t *keep = (uint8_t *)malloc(ncl);
    if (!fin || !keep) {
        free(fin);
        free(keep);
        free(cl);
        free(ch);
        return -1;
    }
    for (size_t i = 0; i < ncl; i++) {
        fin[i] = (uint8_t)khmer_has(ch, cl[i], 0x17CBu);
        keep[i] = 1u;
    }
    for (size_t i = ncl; i > 1u; i--) {
        size_t idx = i - 1u;
        int before_sub = (idx + 1u < ncl) && keep[idx + 1u] && khmer_has(ch, cl[idx + 1u], 0x17D2u);
        int own = before_sub && khmer_bare(ch, cl[idx - 1u]) && !khmer_has(ch, cl[idx], 0x17CBu);
        uint32_t prev_last = ch[cl[idx - 1u].end - 1u].cp;
        if (keep[idx] && khmer_bare(ch, cl[idx]) && !own && !fin[idx - 1u] &&
            is_khmer_cp(prev_last) && !(prev_last >= 0x17D4u && prev_last <= 0x17DCu)) {
            cl[idx - 1u].end = cl[idx].end;
            fin[idx - 1u] = 1u;
            keep[idx] = 0u;
        }
    }

    int rc = 0;
    for (size_t k = 0; k < ncl; k++) {
        if (!keep[k]) continue;
        size_t x = cl[k].start;
        size_t y = cl[k].end;
        size_t b0 = ch[x].byte_off;
        size_t b1 = ch[y - 1u].byte_off;
        size_t end = (y < nch) ? ch[y].byte_off : w->w_len;
        double t = lookup_tok_time(w, b0);
        double te = lookup_tok_time(w, b1);
        if (push_unit_w(vec, cnt, cap, w->w + b0, end - b0, t, te, w->lp, (k > 0 || w->join) ? 1 : 0) != 0) {
            rc = -1;
            break;
        }
    }

    free(fin);
    free(keep);
    free(cl);
    free(ch);
    return rc;
}

int tasr_text_units(const TasrW *in, size_t n_in, TasrUnits mode, TasrW **out, size_t *n_out) {
    *out = NULL;
    *n_out = 0;
    if (!in || n_in == 0) return 0;

    if (mode == TASR_UNITS_WORD) {
        TasrW *cl = tasr_w_clone_vec(in, n_in);
        if (!cl) return -1;
        *out = cl;
        *n_out = n_in;
        return 0;
    }

    TasrW *vec = NULL;
    size_t cnt = 0, cap = 0;

    if (mode == TASR_UNITS_CHAR) {
        for (size_t i = 0; i < n_in; i++) {
            int any_wide = 0;
            size_t off = 0;
            while (off < in[i].w_len) {
                uint32_t cp = 0;
                int n = tasr_utf8_decode(in[i].w + off, in[i].w_len - off, &cp);
                if (n <= 0) break;
                if (is_wide_cp(cp)) {
                    any_wide = 1;
                    break;
                }
                off += (size_t)n;
            }
            if (any_wide) {
                if (emit_char_units(&in[i], &vec, &cnt, &cap) != 0) {
                    tasr_w_vec_free(vec, cnt);
                    return -1;
                }
            } else {
                if (cnt == cap) {
                    size_t ncap = cap ? (cap * 2u) : 16u;
                    TasrW *nv = (TasrW *)realloc(vec, ncap * sizeof(TasrW));
                    if (!nv) {
                        tasr_w_vec_free(vec, cnt);
                        return -1;
                    }
                    vec = nv;
                    cap = ncap;
                }
                if (tasr_w_clone_into(&vec[cnt], &in[i]) != 0) {
                    tasr_w_vec_free(vec, cnt);
                    return -1;
                }
                cnt++;
            }
        }
    } else {
        for (size_t i = 0; i < n_in; i++) {
            if (emit_khmer_units(&in[i], &vec, &cnt, &cap) != 0) {
                tasr_w_vec_free(vec, cnt);
                return -1;
            }
        }
    }

    *out = vec;
    *n_out = cnt;
    return 0;
}

/* -------------------------------------------------------------------------
 * Spans & Timestamps (text.rs::spans, heard_until)
 * ------------------------------------------------------------------------- */
static int text_has_env(const char *name) {
#if defined(_MSC_VER)
    size_t req = 0;
    return (getenv_s(&req, NULL, 0, name) == 0 && req > 0) ? 1 : 0;
#else
    return getenv(name) != NULL;
#endif
}

static int text_getenv_buf(const char *name, char *buf, size_t cap) {
#if defined(_MSC_VER)
    size_t req = 0;
    if (getenv_s(&req, buf, cap, name) != 0 || req == 0) return 0;
    return 1;
#else
    const char *v = getenv(name);
    if (!v) return 0;
    if (buf && cap > 0) {
        size_t n = strlen(v);
        if (n >= cap) n = cap - 1u;
        memcpy(buf, v, n);
        buf[n] = '\0';
    }
    return 1;
#endif
}

static double text_lag(void) {
    char env[64];
    if (text_getenv_buf("TINYASR_LAG", env, sizeof(env)) && env[0]) {
        char *endp = NULL;
        double v = strtod(env, &endp);
        if (endp && endp != env && isfinite(v)) return v;
    }
    return TASR_LAG_DEFAULT;
}

int tasr_text_spans(const TasrW *ws, size_t n_ws, double from,
                    int (*voiced_fn)(void *ctx, int64_t frame), void *voiced_ctx,
                    float *starts_out, float *ends_out) {
    if (n_ws == 0) return 0;
    if (!ws || !starts_out || !ends_out) return -1;

    double lag = text_lag();
    int notrim = text_has_env("TINYASR_NOTRIM");

    int64_t *as = (int64_t *)malloc(n_ws * sizeof(int64_t));
    int64_t *bs = (int64_t *)malloc(n_ws * sizeof(int64_t));
    if (!as || !bs) {
        free(as);
        free(bs);
        return -1;
    }

    for (size_t i = 0; i < n_ws; i++) {
        int64_t a_cand = (int64_t)llround((ws[i].t - lag) / 0.04);
        int64_t from_fr = (int64_t)llround(from / 0.04);
        int64_t a = (a_cand > from_fr) ? a_cand : from_fr;
        double tw_max = (ws[i].tw > ws[i].t) ? ws[i].tw : ws[i].t;
        int64_t b = (int64_t)llround((tw_max + 0.04 - lag) / 0.04);
        if (b < a + 1) b = a + 1;

        if (!notrim && voiced_fn) {
            while (b - a > 1 && voiced_fn(voiced_ctx, a) == 0) a++;
            while (b - a > 1 && voiced_fn(voiced_ctx, b - 1) == 0) b--;
        }
        as[i] = a;
        bs[i] = b;
        from = (double)b * 0.04;
    }

    for (size_t i = 1; i < n_ws; i++) {
        if (as[i] - bs[i - 1u] <= 3) {
            bs[i - 1u] = as[i];
        }
    }

    for (size_t i = 0; i < n_ws; i++) {
        starts_out[i] = (float)((double)as[i] * 0.04);
        ends_out[i] = (float)((double)bs[i] * 0.04);
    }

    free(as);
    free(bs);
    return 0;
}

void tasr_text_heard_until(TasrW *w, double t) {
    if (!w) return;
    double v = t + text_lag() - 0.04;
    if (v > w->tw) w->tw = v;
}

/* -------------------------------------------------------------------------
 * Punctuation, Quotes, Capitalization, Normalization
 * ------------------------------------------------------------------------- */
static int cp_in_array(uint32_t cp, const uint32_t *arr, size_t n) {
    if (!arr) return 0;
    for (size_t i = 0; i < n; i++) {
        if (arr[i] == cp) return 1;
    }
    return 0;
}

int tasr_text_is_end(const char *w, const TasrLangInfo *lang) {
    if (!w || !w[0]) return 0;
    size_t len = strlen(w);
    /* Strip optional single trailing '"' or '»' (U+00BB: 0xC2 0xBB) */
    if (len >= 1u && w[len - 1u] == '"') {
        len -= 1u;
    } else if (len >= 2u && (uint8_t)w[len - 2u] == 0xC2u && (uint8_t)w[len - 1u] == 0xBBu) {
        len -= 2u;
    }
    if (len == 0) return 0;
    /* Decode last codepoint */
    size_t off = 0;
    uint32_t last_cp = 0;
    while (off < len) {
        int n = tasr_utf8_decode(w + off, len - off, &last_cp);
        if (n <= 0) break;
        off += (size_t)n;
    }
    if (last_cp == '.' || last_cp == '?' || last_cp == '!' ||
        last_cp == 0x2026u || last_cp == 0x17D4u || last_cp == 0x061Fu) {
        return 1;
    }
    if (lang && cp_in_array(last_cp, lang->ends, lang->n_ends)) return 1;
    return 0;
}

char *tasr_text_show_quotes(const char *w, const TasrLangInfo *lang) {
    if (!w) return text_strndup("", 0);
    size_t len = strlen(w);
    if (!lang || !lang->has_quotes) return text_strndup(w, len);

    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(w + off, len - off, &cp);
        if (n <= 0) break;
        if (cp == 0x00ABu) {
            if (buf_push_cp(&b, lang->q_open) != 0) { buf_free(&b); return NULL; }
        } else if (cp == 0x00BBu) {
            if (buf_push_cp(&b, lang->q_close) != 0) { buf_free(&b); return NULL; }
        } else {
            if (buf_push_mem(&b, w + off, (size_t)n) != 0) { buf_free(&b); return NULL; }
        }
        off += (size_t)n;
    }
    return buf_finish(&b);
}

static int is_trail_punct(uint32_t cp, const TasrLangInfo *lang) {
    if (cp == ',' || cp == ';' || cp == ':' || cp == '-' ||
        cp == 0x2014u || cp == 0x2013u || cp == 0x060Cu || cp == 0x061Bu) {
        return 1;
    }
    if (lang && cp_in_array(cp, lang->trim, lang->n_trim)) return 1;
    return 0;
}

char *tasr_text_trim_trail(const char *w, const TasrLangInfo *lang) {
    if (!w) return text_strndup("", 0);
    size_t len = strlen(w);
    if (len == 0) return text_strndup("", 0);

    CharIdx *ch = NULL;
    size_t nch = 0;
    if (collect_char_indices(w, len, &ch, &nch) != 0) return NULL;
    size_t end_i = nch;
    while (end_i > 0 && is_trail_punct(ch[end_i - 1u].cp, lang)) {
        end_i--;
    }
    size_t byte_end = (end_i == nch) ? len : ch[end_i].byte_off;
    free(ch);
    return text_strndup(w, byte_end);
}

char *tasr_text_cap(const char *w) {
    if (!w) return text_strndup("", 0);
    size_t len = strlen(w);
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(w + off, len - off, &cp);
        if (n <= 0) break;
        if (cp_is_alnum(cp)) {
            if (!cp_is_alpha(cp)) return text_strndup(w, len);
            uint32_t up = cp_to_upper(cp);
            TasrBuf b = {0};
            if (buf_push_mem(&b, w, off) != 0 ||
                buf_push_cp(&b, up) != 0 ||
                buf_push_mem(&b, w + off + (size_t)n, len - off - (size_t)n) != 0) {
                buf_free(&b);
                return NULL;
            }
            return buf_finish(&b);
        }
        off += (size_t)n;
    }
    return text_strndup(w, len);
}

char *tasr_text_norm(const char *w) {
    if (!w) return text_strndup("", 0);
    size_t len = strlen(w);
    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(w + off, len - off, &cp);
        if (n <= 0) break;
        uint32_t lo = cp_to_lower(cp);
        if (cp_is_alnum(lo)) {
            if (buf_push_cp(&b, lo) != 0) {
                buf_free(&b);
                return NULL;
            }
        }
        off += (size_t)n;
    }
    return buf_finish(&b);
}

static size_t quote_edge_bytes(const char *s, size_t len, int front) {
    CharIdx *ch = NULL;
    size_t nch = 0;
    if (collect_char_indices(s, len, &ch, &nch) != 0) return 0;
    size_t res = 0;
    if (front) {
        res = len;
        for (size_t i = 0; i < nch; i++) {
            if (cp_is_alnum(ch[i].cp)) {
                res = ch[i].byte_off;
                break;
            }
        }
    } else {
        size_t after_last = 0;
        for (size_t i = nch; i > 0; i--) {
            if (cp_is_alnum(ch[i - 1u].cp)) {
                after_last = (i < nch) ? ch[i].byte_off : len;
                break;
            }
        }
        res = len - after_last;
    }
    free(ch);
    return res;
}

static char *replace_cp_in_range(const char *s, size_t len, size_t lo, size_t hi,
                                 uint32_t from_cp, uint32_t to_cp, size_t *out_len) {
    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    if (lo > 0 && buf_push_mem(&b, s, lo) != 0) { buf_free(&b); return NULL; }
    size_t off = lo;
    while (off < hi) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, hi - off, &cp);
        if (n <= 0) break;
        if (cp == from_cp) {
            if (buf_push_cp(&b, to_cp) != 0) { buf_free(&b); return NULL; }
        } else {
            if (buf_push_mem(&b, s + off, (size_t)n) != 0) { buf_free(&b); return NULL; }
        }
        off += (size_t)n;
    }
    if (hi < len && buf_push_mem(&b, s + hi, len - hi) != 0) { buf_free(&b); return NULL; }
    if (out_len) *out_len = b.len;
    return buf_finish(&b);
}

void tasr_text_balance_quotes(TasrW *ws, size_t n_ws) {
    if (!ws || n_ws == 0) return;

    /* Pass 1: normalize quote directions from word-edge position */
    for (size_t i = 0; i < n_ws; i++) {
        if (!ws[i].w || ws[i].w_len == 0) continue;
        size_t n_front = quote_edge_bytes(ws[i].w, ws[i].w_len, 1);
        size_t nl = 0;
        char *s1 = replace_cp_in_range(ws[i].w, ws[i].w_len, 0, n_front, 0x00BBu, 0x00ABu, &nl);
        if (s1) {
            free(ws[i].w);
            ws[i].w = s1;
            ws[i].w_len = nl;
        }
        size_t n_back = quote_edge_bytes(ws[i].w, ws[i].w_len, 0);
        size_t split = ws[i].w_len - n_back;
        char *s2 = replace_cp_in_range(ws[i].w, ws[i].w_len, split, ws[i].w_len, 0x00ABu, 0x00BBu, &nl);
        if (s2) {
            free(ws[i].w);
            ws[i].w = s2;
            ws[i].w_len = nl;
        }
    }

    /* Pass 2: match open '«' with close '»', drop unmatched '»' */
    size_t *open = NULL;
    size_t n_open = 0, cap_open = 0;
    for (size_t i = 0; i < n_ws; i++) {
        if (!ws[i].w || ws[i].w_len == 0) continue;
        TasrBuf b = {0};
        if (buf_reserve(&b, ws[i].w_len) != 0) continue;
        size_t off = 0;
        while (off < ws[i].w_len) {
            uint32_t cp = 0;
            int n = tasr_utf8_decode(ws[i].w + off, ws[i].w_len - off, &cp);
            if (n <= 0) break;
            if (cp == 0x00ABu) {
                if (n_open == cap_open) {
                    size_t ncap = cap_open ? cap_open * 2u : 16u;
                    size_t *no = (size_t *)realloc(open, ncap * sizeof(size_t));
                    if (no) {
                        open = no;
                        cap_open = ncap;
                    }
                }
                if (n_open < cap_open) open[n_open++] = i;
                buf_push_mem(&b, ws[i].w + off, (size_t)n);
            } else if (cp == 0x00BBu) {
                if (n_open > 0) {
                    n_open--;
                    buf_push_mem(&b, ws[i].w + off, (size_t)n);
                }
            } else {
                buf_push_mem(&b, ws[i].w + off, (size_t)n);
            }
            off += (size_t)n;
        }
        size_t nl = b.len;
        char *ns = buf_finish(&b);
        if (ns) {
            free(ws[i].w);
            ws[i].w = ns;
            ws[i].w_len = nl;
        }
    }

    /* Pass 3: remove unmatched open '«' (last occurrence in each recorded word) */
    for (size_t j = 0; j < n_open; j++) {
        size_t idx = open[j];
        if (!ws[idx].w || ws[idx].w_len < 2u) continue;
        size_t pos = SIZE_MAX;
        for (size_t k = ws[idx].w_len - 1u; k >= 1u; k--) {
            if ((uint8_t)ws[idx].w[k - 1u] == 0xC2u && (uint8_t)ws[idx].w[k] == 0xABu) {
                pos = k - 1u;
                break;
            }
        }
        if (pos != SIZE_MAX) {
            memmove(ws[idx].w + pos, ws[idx].w + pos + 2u, ws[idx].w_len - pos - 2u + 1u);
            ws[idx].w_len -= 2u;
        }
    }
    free(open);
}

void tasr_text_append_codepoint(char **str, uint32_t cp) {
    if (!str) return;
    char tmp[4];
    int n = tasr_utf8_encode(cp, tmp);
    size_t cur_len = (*str) ? strlen(*str) : 0u;
    char *ns = (char *)realloc(*str, cur_len + (size_t)n + 1u);
    if (!ns) return;
    memcpy(ns + cur_len, tmp, (size_t)n);
    ns[cur_len + (size_t)n] = '\0';
    *str = ns;
}

/* -------------------------------------------------------------------------
 * Context Biasing Graph (context.rs)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t tok;
    uint16_t next;
} CtxEdge;

typedef struct {
    CtxEdge *edges;
    size_t   n_edges;
    size_t   cap_edges;
    uint16_t fail;
    float    pending;
    float    output;
} CtxNode;

struct TasrCtxGraph {
    CtxNode  *nodes;
    size_t    n_nodes;
    uint16_t *root;
    size_t    vocab_size;
};

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int cmp_ctx_edge(const void *a, const void *b) {
    uint32_t x = ((const CtxEdge *)a)->tok;
    uint32_t y = ((const CtxEdge *)b)->tok;
    return (x > y) - (x < y);
}

static int find_ctx_edge(const CtxEdge *edges, size_t n, uint32_t tok, uint16_t *out) {
    if (n <= 8u) {
        for (size_t i = 0; i < n; i++) {
            if (edges[i].tok == tok) {
                *out = edges[i].next;
                return 1;
            }
        }
        return 0;
    }
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (edges[mid].tok == tok) {
            *out = edges[mid].next;
            return 1;
        }
        if (edges[mid].tok < tok) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

typedef struct {
    char *const *pieces;
    size_t       n_pieces;
    uint32_t    *allowed;
    size_t       n_allowed;
    size_t       vocab_size;
} BpeEncoder;

static int bpe_init(BpeEncoder *bpe, char *const *pieces, size_t n_pieces,
                    const uint32_t *allowed_ids, size_t n_allowed) {
    memset(bpe, 0, sizeof(*bpe));
    bpe->pieces = pieces;
    bpe->n_pieces = n_pieces;
    bpe->vocab_size = n_pieces ? n_pieces : 1u;
    if (!pieces || n_pieces == 0 || !allowed_ids || n_allowed == 0) return 0;

    uint32_t *ids = (uint32_t *)malloc(n_allowed * sizeof(uint32_t));
    if (!ids) return -1;
    size_t cnt = 0;
    for (size_t i = 0; i < n_allowed; i++) {
        uint32_t id = allowed_ids[i];
        if (id == 0 || id == TASR_EOU_TOKEN || id >= n_pieces) continue;
        const char *p = pieces[id];
        if (!p || p[0] == '\0' || p[0] == '<') continue;
        ids[cnt++] = id;
    }
    if (cnt > 1u) {
        qsort(ids, cnt, sizeof(uint32_t), cmp_u32);
        size_t w = 1u;
        for (size_t i = 1u; i < cnt; i++) {
            if (ids[i] != ids[w - 1u]) ids[w++] = ids[i];
        }
        cnt = w;
    }
    bpe->allowed = ids;
    bpe->n_allowed = cnt;
    return 0;
}

static void bpe_free(BpeEncoder *bpe) {
    free(bpe->allowed);
    bpe->allowed = NULL;
    bpe->n_allowed = 0;
}

typedef struct {
    size_t   cnt;
    uint64_t sum;
    size_t   prev;
    uint32_t id;
} BpeDp;

static int bpe_encode_word(const BpeEncoder *bpe, const char *word, size_t wlen,
                           uint32_t **out_ids, size_t *out_n) {
    *out_ids = NULL;
    *out_n = 0;
    if (!word || wlen == 0 || bpe->n_allowed == 0) return 0;

    size_t n = wlen + 3u;
    char *s = (char *)malloc(n + 1u);
    BpeDp *dp = (BpeDp *)malloc((n + 1u) * sizeof(BpeDp));
    if (!s || !dp) {
        free(s);
        free(dp);
        return -1;
    }
    s[0] = (char)0xE2u;
    s[1] = (char)0x96u;
    s[2] = (char)0x81u;
    memcpy(s + 3u, word, wlen);
    s[n] = '\0';

    for (size_t i = 0; i <= n; i++) {
        dp[i].cnt = SIZE_MAX;
        dp[i].sum = UINT64_MAX;
        dp[i].prev = 0;
        dp[i].id = 0;
    }
    dp[0].cnt = 0;
    dp[0].sum = 0;

    for (size_t pos = 0; pos < n; pos++) {
        if (dp[pos].cnt == SIZE_MAX) continue;
        size_t rem_len = n - pos;
        const char *rem = s + pos;
        for (size_t j = 0; j < bpe->n_allowed; j++) {
            uint32_t id = bpe->allowed[j];
            const char *p = bpe->pieces[id];
            size_t plen = strlen(p);
            if (plen == 0 || plen > rem_len || memcmp(rem, p, plen) != 0) continue;
            size_t next = pos + plen;
            size_t ncnt = dp[pos].cnt + 1u;
            uint64_t nsum = (dp[pos].sum <= UINT64_MAX - (uint64_t)id) ? (dp[pos].sum + (uint64_t)id) : UINT64_MAX;
            if (ncnt < dp[next].cnt || (ncnt == dp[next].cnt && nsum < dp[next].sum)) {
                dp[next].cnt = ncnt;
                dp[next].sum = nsum;
                dp[next].prev = pos;
                dp[next].id = id;
            }
        }
    }

    if (dp[n].cnt == SIZE_MAX) {
        free(s);
        free(dp);
        return 0;
    }

    size_t m = dp[n].cnt;
    uint32_t *res = (uint32_t *)malloc(m * sizeof(uint32_t));
    if (!res) {
        free(s);
        free(dp);
        return -1;
    }
    size_t cur = n;
    size_t k = m;
    while (cur > 0) {
        size_t prev = dp[cur].prev;
        if (prev >= cur || k == 0) {
            free(res);
            free(s);
            free(dp);
            return 0;
        }
        res[--k] = dp[cur].id;
        cur = prev;
    }

    free(s);
    free(dp);
    *out_ids = res;
    *out_n = m;
    return 1;
}

static int bpe_encode_phrase(const BpeEncoder *bpe, const char *phrase,
                             uint32_t **out_ids, size_t *out_n) {
    *out_ids = NULL;
    *out_n = 0;
    if (!phrase || !phrase[0]) return 0;

    size_t len = strlen(phrase);
    uint32_t *all = NULL;
    size_t cnt = 0, cap = 0;

    size_t off = 0;
    while (off < len) {
        /* Skip whitespace */
        while (off < len) {
            uint32_t cp = 0;
            int n = tasr_utf8_decode(phrase + off, len - off, &cp);
            if (n <= 0 || !cp_is_whitespace(cp)) break;
            off += (size_t)n;
        }
        if (off >= len) break;
        size_t wstart = off;
        while (off < len) {
            uint32_t cp = 0;
            int n = tasr_utf8_decode(phrase + off, len - off, &cp);
            if (n <= 0 || cp_is_whitespace(cp)) break;
            off += (size_t)n;
        }
        size_t wlen = off - wstart;
        uint32_t *wids = NULL;
        size_t wn = 0;
        int rc = bpe_encode_word(bpe, phrase + wstart, wlen, &wids, &wn);
        if (rc <= 0) {
            free(wids);
            free(all);
            return rc;
        }
        if (cnt + wn > cap) {
            size_t ncap = cap ? cap * 2u : 16u;
            while (ncap < cnt + wn) ncap *= 2u;
            uint32_t *na = (uint32_t *)realloc(all, ncap * sizeof(uint32_t));
            if (!na) {
                free(wids);
                free(all);
                return -1;
            }
            all = na;
            cap = ncap;
        }
        memcpy(all + cnt, wids, wn * sizeof(uint32_t));
        cnt += wn;
        free(wids);
    }

    if (cnt == 0) {
        free(all);
        return 0;
    }
    *out_ids = all;
    *out_n = cnt;
    return 1;
}

static char *str_to_lower(const char *s, size_t len) {
    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        if (buf_push_cp(&b, cp_to_lower(cp)) != 0) { buf_free(&b); return NULL; }
        off += (size_t)n;
    }
    return buf_finish(&b);
}

static char *str_title_case(const char *s, size_t len) {
    TasrBuf b = {0};
    if (buf_reserve(&b, len) != 0) return NULL;
    int cap_next = 1;
    size_t off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        if (cp_is_whitespace(cp)) {
            if (buf_push_cp(&b, cp) != 0) { buf_free(&b); return NULL; }
            cap_next = 1;
        } else if (cap_next) {
            if (buf_push_cp(&b, cp_to_upper(cp)) != 0) { buf_free(&b); return NULL; }
            cap_next = 0;
        } else {
            if (buf_push_cp(&b, cp) != 0) { buf_free(&b); return NULL; }
        }
        off += (size_t)n;
    }
    return buf_finish(&b);
}

static int is_clean_lead(uint32_t c) {
    return c == '@' || c == '#' || c == '(' || c == '[' || c == '{' || c == '"' ||
           c == '\'' || c == 0x00ABu || c == 0x201Cu || c == 0x2014u || c == 0x2013u || c == '-';
}

static void clean_token_span(const char *raw, size_t raw_len, const char **out_p, size_t *out_len) {
    size_t start = 0;
    while (start < raw_len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(raw + start, raw_len - start, &cp);
        if (n <= 0 || !is_clean_lead(cp)) break;
        start += (size_t)n;
    }
    const char *s = raw + start;
    size_t slen = raw_len - start;
    CharIdx *ch = NULL;
    size_t nch = 0;
    if (collect_char_indices(s, slen, &ch, &nch) != 0 || nch == 0) {
        free(ch);
        *out_p = s;
        *out_len = 0;
        return;
    }
    size_t end_i = nch;
    while (end_i > 0 && !cp_is_alnum(ch[end_i - 1u].cp)) end_i--;
    size_t byte_end = (end_i == nch) ? slen : ch[end_i].byte_off;
    free(ch);
    *out_p = s;
    *out_len = byte_end;
}

static int is_pronounceable_span(const char *s, size_t len) {
    size_t letters = 0, digits = 0, off = 0;
    while (off < len) {
        uint32_t cp = 0;
        int n = tasr_utf8_decode(s + off, len - off, &cp);
        if (n <= 0) break;
        if (cp == '_' || cp == '/' || cp == '=' || cp == '\\') return 0;
        if (cp_is_alpha(cp)) letters++;
        else if (cp_is_digit(cp)) digits++;
        else if (!(cp == '-' || cp == '\'' || cp == 0x2019u)) return 0;
        off += (size_t)n;
    }
    return letters >= 2u && digits <= 2u;
}

static void ortho_flags_span(const char *s, size_t len, int mid_sentence,
                             int *is_mid_cap, int *is_camel, int *is_acronym) {
    uint32_t first = 'a';
    size_t off = 0;
    if (len > 0) {
        int n = tasr_utf8_decode(s, len, &first);
        if (n > 0) off = (size_t)n;
    }
    int first_upper = cp_is_upper(first);
    int has_lower = cp_is_lower(first);
    int has_internal_upper = 0;
    int any_later_upper = 0;
    int all_upper = first_upper;
    size_t letter_count = cp_is_alpha(first) ? 1u : 0u;

    while (off < len) {
        uint32_t c = 0;
        int n = tasr_utf8_decode(s + off, len - off, &c);
        if (n <= 0) break;
        if (cp_is_alpha(c)) {
            letter_count++;
            if (cp_is_upper(c)) {
                any_later_upper = 1;
                if (has_lower) has_internal_upper = 1;
            } else {
                all_upper = 0;
                if (cp_is_lower(c)) has_lower = 1;
            }
        }
        off += (size_t)n;
    }
    *is_acronym = all_upper && letter_count >= 3u && letter_count <= 6u;
    *is_camel = has_internal_upper || (first_upper && has_lower && any_later_upper);
    *is_mid_cap = mid_sentence && first_upper && has_lower;
}

typedef struct {
    char *key;
    char *display;
    float score;
} CtxCand;

static int cmp_ctx_cand_desc(const void *a, const void *b) {
    float sa = ((const CtxCand *)a)->score;
    float sb = ((const CtxCand *)b)->score;
    if (sb > sa) return 1;
    if (sb < sa) return -1;
    return 0;
}

static void add_ctx_cand(CtxCand **arr, size_t *cnt, size_t *cap,
                         char *key, char *display, float score) {
    for (size_t i = 0; i < *cnt; i++) {
        if (strcmp((*arr)[i].key, key) == 0) {
            if (score > (*arr)[i].score) {
                free((*arr)[i].display);
                (*arr)[i].display = display;
                (*arr)[i].score = score;
            } else {
                free(display);
            }
            free(key);
            return;
        }
    }
    if (*cnt == *cap) {
        size_t ncap = *cap ? (*cap * 2u) : 32u;
        CtxCand *na = (CtxCand *)realloc(*arr, ncap * sizeof(CtxCand));
        if (!na) {
            free(key);
            free(display);
            return;
        }
        *arr = na;
        *cap = ncap;
    }
    (*arr)[*cnt].key = key;
    (*arr)[*cnt].display = display;
    (*arr)[*cnt].score = score;
    (*cnt)++;
}

static int raw_ends_sent(const char *s, size_t len) {
    if (len == 0) return 0;
    size_t off = 0;
    uint32_t last_cp = 0;
    while (off < len) {
        int n = tasr_utf8_decode(s + off, len - off, &last_cp);
        if (n <= 0) break;
        off += (size_t)n;
    }
    return last_cp == '.' || last_cp == '!' || last_cp == '?' || last_cp == 0x2026u || last_cp == '\n';
}

typedef struct {
    uint32_t *ids;
    size_t    len;
} TokSeq;

static int seqs_contains(const TokSeq *seqs, size_t n, const uint32_t *ids, size_t len) {
    for (size_t i = 0; i < n; i++) {
        if (seqs[i].len == len && memcmp(seqs[i].ids, ids, len * sizeof(uint32_t)) == 0) return 1;
    }
    return 0;
}

static TasrCtxGraph *ctx_build_from_seqs(const TokSeq *seqs, size_t n_seqs, size_t vocab_size, float score) {
    size_t node_cap = 64u;
    CtxNode *nodes = (CtxNode *)calloc(node_cap, sizeof(CtxNode));
    uint8_t *is_end = (uint8_t *)calloc(node_cap, 1u);
    if (!nodes || !is_end) {
        free(nodes);
        free(is_end);
        return NULL;
    }
    size_t n_nodes = 1u;

    /* 1. Build trie */
    for (size_t si = 0; si < n_seqs; si++) {
        if (seqs[si].len == 0) continue;
        size_t cur = 0;
        for (size_t k = 0; k < seqs[si].len; k++) {
            uint32_t tok = seqs[si].ids[k];
            uint16_t found = 0;
            int has = 0;
            for (size_t e = 0; e < nodes[cur].n_edges; e++) {
                if (nodes[cur].edges[e].tok == tok) {
                    found = nodes[cur].edges[e].next;
                    has = 1;
                    break;
                }
            }
            if (has) {
                cur = found;
            } else {
                if (n_nodes >= (size_t)UINT16_MAX) break;
                if (n_nodes == node_cap) {
                    size_t ncap = node_cap * 2u;
                    if (ncap > (size_t)UINT16_MAX) ncap = (size_t)UINT16_MAX;
                    CtxNode *nn = (CtxNode *)realloc(nodes, ncap * sizeof(CtxNode));
                    uint8_t *ne = (uint8_t *)realloc(is_end, ncap);
                    if (!nn || !ne) {
                        if (nn) nodes = nn;
                        if (ne) is_end = ne;
                        goto fail;
                    }
                    memset(nn + node_cap, 0, (ncap - node_cap) * sizeof(CtxNode));
                    memset(ne + node_cap, 0, ncap - node_cap);
                    nodes = nn;
                    is_end = ne;
                    node_cap = ncap;
                }
                uint16_t next = (uint16_t)n_nodes++;
                if (nodes[cur].n_edges == nodes[cur].cap_edges) {
                    size_t ecap = nodes[cur].cap_edges ? (nodes[cur].cap_edges * 2u) : 4u;
                    CtxEdge *ne = (CtxEdge *)realloc(nodes[cur].edges, ecap * sizeof(CtxEdge));
                    if (!ne) goto fail;
                    nodes[cur].edges = ne;
                    nodes[cur].cap_edges = ecap;
                }
                nodes[cur].edges[nodes[cur].n_edges].tok = tok;
                nodes[cur].edges[nodes[cur].n_edges].next = next;
                nodes[cur].n_edges++;
                cur = next;
            }
        }
        is_end[cur] = 1u;
    }

    for (size_t i = 0; i < n_nodes; i++) {
        if (nodes[i].n_edges > 1u) {
            qsort(nodes[i].edges, nodes[i].n_edges, sizeof(CtxEdge), cmp_ctx_edge);
        }
    }

    /* 2. BFS for failure links and pending/output scores */
    size_t *queue = (size_t *)malloc(n_nodes * sizeof(size_t));
    if (!queue) goto fail;
    size_t qh = 0, qt = 0;

    for (size_t e = 0; e < nodes[0].n_edges; e++) {
        size_t c = nodes[0].edges[e].next;
        nodes[c].fail = 0;
        if (is_end[c]) {
            nodes[c].output = score;
            nodes[c].pending = 0.0f;
        } else {
            nodes[c].pending = score;
        }
        queue[qt++] = c;
    }

    while (qh < qt) {
        size_t u = queue[qh++];
        float u_pending = nodes[u].pending;
        for (size_t e = 0; e < nodes[u].n_edges; e++) {
            uint32_t tok = nodes[u].edges[e].tok;
            size_t c = nodes[u].edges[e].next;
            if (is_end[c]) {
                nodes[c].output = u_pending + score;
                nodes[c].pending = 0.0f;
            } else {
                nodes[c].pending = u_pending + score;
            }
            size_t f = nodes[u].fail;
            uint16_t target = 0;
            while (f != 0 && !find_ctx_edge(nodes[f].edges, nodes[f].n_edges, tok, &target)) {
                f = nodes[f].fail;
            }
            if (!find_ctx_edge(nodes[f].edges, nodes[f].n_edges, tok, &target)) target = 0;
            nodes[c].fail = target;
            queue[qt++] = c;
        }
    }
    free(queue);
    free(is_end);

    /* 3. O(1) root transition table */
    size_t vs = vocab_size ? vocab_size : 1u;
    uint16_t *root = (uint16_t *)calloc(vs, sizeof(uint16_t));
    TasrCtxGraph *g = (TasrCtxGraph *)calloc(1u, sizeof(TasrCtxGraph));
    if (!root || !g) {
        free(root);
        free(g);
        is_end = NULL;
        goto fail;
    }
    for (size_t e = 0; e < nodes[0].n_edges; e++) {
        uint32_t tok = nodes[0].edges[e].tok;
        if (tok < vs) root[tok] = nodes[0].edges[e].next;
    }
    g->nodes = nodes;
    g->n_nodes = n_nodes;
    g->root = root;
    g->vocab_size = vs;
    return g;

fail:
    for (size_t i = 0; i < n_nodes; i++) free(nodes[i].edges);
    free(nodes);
    free(is_end);
    return NULL;
}

TasrCtxGraph *tasr_ctx_from_phrases(char *const *pieces, size_t n_pieces,
                                    const uint32_t *allowed_ids, size_t n_allowed,
                                    const char *const *phrases, size_t n_phrases, float score) {
    if (!pieces || n_pieces == 0 || !phrases || n_phrases == 0) return NULL;
    float sc = (score > 0.0f && isfinite(score)) ? score : TASR_DEFAULT_CONTEXT_SCORE;

    BpeEncoder bpe;
    if (bpe_init(&bpe, pieces, n_pieces, allowed_ids, n_allowed) != 0) return NULL;

    size_t limit = n_phrases;
    if (limit > TASR_CTX_MAX_PHRASES * 2u) limit = TASR_CTX_MAX_PHRASES * 2u;

    TokSeq *seqs = NULL;
    size_t n_seqs = 0, cap_seqs = 0;

    for (size_t i = 0; i < limit; i++) {
        const char *raw = phrases[i];
        if (!raw) continue;
        size_t rlen = strlen(raw);
        /* Trim leading/trailing whitespace */
        size_t s0 = 0;
        while (s0 < rlen) {
            uint32_t cp = 0;
            int n = tasr_utf8_decode(raw + s0, rlen - s0, &cp);
            if (n <= 0 || !cp_is_whitespace(cp)) break;
            s0 += (size_t)n;
        }
        size_t s1 = rlen;
        while (s1 > s0) {
            /* Walk back one char safely via scan */
            size_t off = s0, prev = s0;
            uint32_t last_cp = 0;
            while (off < s1) {
                prev = off;
                int n = tasr_utf8_decode(raw + off, s1 - off, &last_cp);
                if (n <= 0) break;
                off += (size_t)n;
            }
            if (!cp_is_whitespace(last_cp)) break;
            s1 = prev;
        }
        if (s1 <= s0) continue;

        char *v_orig = text_strndup(raw + s0, s1 - s0);
        char *v_low = str_to_lower(raw + s0, s1 - s0);
        char *v_tit = v_low ? str_title_case(v_low, strlen(v_low)) : NULL;

        const char *variants[3] = { v_orig, NULL, NULL };
        size_t nv = 1u;
        if (v_low && v_orig && strcmp(v_low, v_orig) != 0) variants[nv++] = v_low;
        if (v_tit && v_orig && v_low && strcmp(v_tit, v_orig) != 0 && strcmp(v_tit, v_low) != 0) {
            variants[nv++] = v_tit;
        }

        for (size_t vi = 0; vi < nv; vi++) {
            if (!variants[vi]) continue;
            uint32_t *ids = NULL;
            size_t nids = 0;
            if (bpe_encode_phrase(&bpe, variants[vi], &ids, &nids) > 0) {
                if (nids >= 2u && nids <= 12u && !seqs_contains(seqs, n_seqs, ids, nids)) {
                    if (n_seqs == cap_seqs) {
                        size_t ncap = cap_seqs ? (cap_seqs * 2u) : 32u;
                        TokSeq *ns = (TokSeq *)realloc(seqs, ncap * sizeof(TokSeq));
                        if (!ns) {
                            free(ids);
                            continue;
                        }
                        seqs = ns;
                        cap_seqs = ncap;
                    }
                    seqs[n_seqs].ids = ids;
                    seqs[n_seqs].len = nids;
                    n_seqs++;
                } else {
                    free(ids);
                }
            }
        }
        free(v_orig);
        free(v_low);
        free(v_tit);
    }

    bpe_free(&bpe);

    TasrCtxGraph *g = NULL;
    if (n_seqs > 0) {
        g = ctx_build_from_seqs(seqs, n_seqs, n_pieces, sc);
    }
    for (size_t i = 0; i < n_seqs; i++) free(seqs[i].ids);
    free(seqs);
    return g;
}

TasrCtxGraph *tasr_ctx_from_sources(char *const *pieces, size_t n_pieces,
                                    const uint32_t *allowed_ids, size_t n_allowed,
                                    const char *const *texts, const float *weights, size_t n_sources,
                                    float score) {
    if (!pieces || n_pieces == 0 || !texts || !weights || n_sources == 0) return NULL;

    BpeEncoder bpe;
    if (bpe_init(&bpe, pieces, n_pieces, allowed_ids, n_allowed) != 0) return NULL;

    CtxCand *best = NULL;
    size_t n_best = 0, cap_best = 0;

    for (size_t si = 0; si < n_sources; si++) {
        const char *text = texts[si];
        float src_weight = weights[si];
        if (!text || !text[0] || !(src_weight > 0.0f) || !isfinite(src_weight)) continue;

        int is_title = (src_weight >= 1.8f);
        int prev_sent_end = 1;
        char *prev_title_w = NULL;
        size_t prev_title_n = 0;

        size_t tlen = strlen(text);
        size_t off = 0;
        while (off < tlen) {
            while (off < tlen) {
                uint32_t cp = 0;
                int n = tasr_utf8_decode(text + off, tlen - off, &cp);
                if (n <= 0 || !cp_is_whitespace(cp)) break;
                off += (size_t)n;
            }
            if (off >= tlen) break;
            size_t r0 = off;
            while (off < tlen) {
                uint32_t cp = 0;
                int n = tasr_utf8_decode(text + off, tlen - off, &cp);
                if (n <= 0 || cp_is_whitespace(cp)) break;
                off += (size_t)n;
            }
            const char *raw = text + r0;
            size_t raw_len = off - r0;
            int ends_sent = raw_ends_sent(raw, raw_len);

            const char *cleaned = NULL;
            size_t clen = 0;
            clean_token_span(raw, raw_len, &cleaned, &clen);
            /* Count chars in cleaned */
            size_t char_len = 0, coff = 0;
            while (coff < clen) {
                uint32_t cp = 0;
                int n = tasr_utf8_decode(cleaned + coff, clen - coff, &cp);
                if (n <= 0) break;
                coff += (size_t)n;
                char_len++;
            }
            if (char_len < 3u || char_len > 32u || !is_pronounceable_span(cleaned, clen)) {
                prev_sent_end = ends_sent;
                free(prev_title_w);
                prev_title_w = NULL;
                prev_title_n = 0;
                continue;
            }

            char *lower = str_to_lower(cleaned, clen);
            if (!lower) {
                prev_sent_end = ends_sent;
                free(prev_title_w);
                prev_title_w = NULL;
                prev_title_n = 0;
                continue;
            }
            uint32_t *lower_ids = NULL;
            size_t np = 0;
            if (bpe_encode_word(&bpe, lower, strlen(lower), &lower_ids, &np) <= 0) {
                free(lower);
                free(lower_ids);
                prev_sent_end = ends_sent;
                free(prev_title_w);
                prev_title_w = NULL;
                prev_title_n = 0;
                continue;
            }

            int is_mid_cap = 0, is_camel = 0, is_acronym = 0;
            ortho_flags_span(cleaned, clen, !prev_sent_end, &is_mid_cap, &is_camel, &is_acronym);

            int keep = (np <= 1u) ? (is_title && (is_camel || is_acronym) && char_len >= 3u)
                                  : (np <= 8u);
            if (keep) {
                float id_sum = 0.0f;
                for (size_t k = 0; k < np; k++) id_sum += (float)lower_ids[k];
                float avg_rank = id_sum / ((float)np * (float)bpe.vocab_size);
                float ortho = (is_camel ? 1.5f : 0.0f) + (is_mid_cap ? 1.0f : 0.0f) + (is_acronym ? 1.2f : 0.0f);
                float cand_score = src_weight * ((float)np + avg_rank + ortho);
                char *key_copy = text_strndup(lower, strlen(lower));
                char *disp_copy = text_strndup(cleaned, clen);
                if (key_copy && disp_copy) {
                    add_ctx_cand(&best, &n_best, &cap_best, key_copy, disp_copy, cand_score);
                } else {
                    free(key_copy);
                    free(disp_copy);
                }
            }
            free(lower_ids);
            free(lower);

            if (is_title && np <= 6u) {
                if (prev_title_w && prev_title_n + np >= 3u && prev_title_n + np <= 9u) {
                    size_t plen = strlen(prev_title_w);
                    char *bigram = (char *)malloc(plen + 1u + clen + 1u);
                    if (bigram) {
                        memcpy(bigram, prev_title_w, plen);
                        bigram[plen] = ' ';
                        memcpy(bigram + plen + 1u, cleaned, clen);
                        bigram[plen + 1u + clen] = '\0';
                        char *bkey = str_to_lower(bigram, plen + 1u + clen);
                        if (bkey) {
                            float bscore = src_weight * ((float)(prev_title_n + np) + 1.5f);
                            add_ctx_cand(&best, &n_best, &cap_best, bkey, bigram, bscore);
                        } else {
                            free(bigram);
                        }
                    }
                }
                free(prev_title_w);
                prev_title_w = text_strndup(cleaned, clen);
                prev_title_n = np;
            } else {
                free(prev_title_w);
                prev_title_w = NULL;
                prev_title_n = 0;
            }

            prev_sent_end = ends_sent;
        }
        free(prev_title_w);
    }

    bpe_free(&bpe);

    if (n_best == 0) {
        free(best);
        return NULL;
    }

    qsort(best, n_best, sizeof(CtxCand), cmp_ctx_cand_desc);
    size_t keep_n = (n_best > TASR_CTX_MAX_PHRASES) ? TASR_CTX_MAX_PHRASES : n_best;
    const char **phrases = (const char **)malloc(keep_n * sizeof(const char *));
    TasrCtxGraph *g = NULL;
    if (phrases) {
        for (size_t i = 0; i < keep_n; i++) phrases[i] = best[i].display;
        g = tasr_ctx_from_phrases(pieces, n_pieces, allowed_ids, n_allowed, phrases, keep_n, score);
        free(phrases);
    }
    for (size_t i = 0; i < n_best; i++) {
        free(best[i].key);
        free(best[i].display);
    }
    free(best);
    return g;
}

void tasr_ctx_free(TasrCtxGraph *g) {
    if (!g) return;
    for (size_t i = 0; i < g->n_nodes; i++) free(g->nodes[i].edges);
    free(g->nodes);
    free(g->root);
    free(g);
}

uint16_t tasr_ctx_step(const TasrCtxGraph *g, uint16_t state, uint32_t token_id, float *delta_out) {
    if (!g || g->n_nodes == 0) {
        if (delta_out) *delta_out = 0.0f;
        return 0;
    }
    if (state == 0) {
        uint16_t next = (token_id < g->vocab_size) ? g->root[token_id] : 0;
        if (next == 0 || next >= g->n_nodes) {
            if (delta_out) *delta_out = 0.0f;
            return 0;
        }
        if (delta_out) *delta_out = g->nodes[next].pending + g->nodes[next].output;
        return next;
    }
    if (state >= g->n_nodes) {
        if (delta_out) *delta_out = 0.0f;
        return 0;
    }
    float prev_pending = g->nodes[state].pending;
    size_t cur = state;
    uint16_t next = 0;
    for (;;) {
        if (cur >= g->n_nodes) {
            next = 0;
            break;
        }
        if (find_ctx_edge(g->nodes[cur].edges, g->nodes[cur].n_edges, token_id, &next)) {
            break;
        }
        if (cur == 0) {
            next = 0;
            break;
        }
        cur = g->nodes[cur].fail;
        if (cur == 0) {
            next = (token_id < g->vocab_size) ? g->root[token_id] : 0;
            break;
        }
    }
    if (next < g->n_nodes) {
        if (delta_out) *delta_out = g->nodes[next].pending + g->nodes[next].output - prev_pending;
        return next;
    }
    if (delta_out) *delta_out = -prev_pending;
    return 0;
}

float tasr_ctx_delta(const TasrCtxGraph *g, uint16_t state, uint32_t token_id) {
    float delta = 0.0f;
    (void)tasr_ctx_step(g, state, token_id, &delta);
    return delta;
}

float tasr_ctx_finalize(const TasrCtxGraph *g, uint16_t state) {
    if (!g || state >= g->n_nodes) return 0.0f;
    return -g->nodes[state].pending;
}
