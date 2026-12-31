/* P2.4: Native C23 contrast-pair SVD steering vector extractor (--extract-vector).
 * Zero Python dependencies; outputs standard llama.cpp / vkllm GGUF v3 control vectors
 * (direction.<layer>, direction_<1..3>.<layer>) for all classic, Qwen4 HC, Inkling-2,
 * Muse-Glimmer, NemoChonk, and Nemotron Lightning / Cascade-3 models. */
#include "cli/cvec_extract.h"
#include "model.h"
#include "runtime/public/request.h"
#include "runtime/public/text_runtime.h"
#include "package_identity.h"
#include "platform.h"
#include "cJSON.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *prompt;
    const char *pos_suffix;
    const char *neg_suffix;
} BuiltinPair;

/* 24 contrast pairs for concise-thinking steering:
 * pos = direct minimal reasoning step; neg = repetitive overthinking / self-doubt filler.
 * Extracting normalize(pos - neg) yields a vector where mode=add (scale > 0) cuts <think> bloat. */
static const BuiltinPair PRESET_CONCISE_THINK[24] = {
    { "What is 17 * 23?",
      "<think>\n17 * 20 = 340, 17 * 3 = 51, sum = 391.\n</think>\n",
      "<think>\nWait, let me carefully verify 17 times 23 multiple ways to be completely sure. First, 17 * 23... wait, could I have misread? Let me recheck 10*23 + 7*23, and also 17*20 + 17*3, and check modulo 9 just in case.\n" },
    { "Write a C function that reverses a null-terminated string in place.",
      "<think>\nTwo-pointer swap from start and end until i >= j.\n</think>\n",
      "<think>\nLet me think about every possible edge case, Unicode code points, buffer lengths, alternative recursive approaches, and whether strlen or manual scan is cleaner. Wait, should I reconsider pointer arithmetic?\n" },
    { "Explain the difference between TCP and UDP in two sentences.",
      "<think>\nTCP: connection-oriented, reliable, ordered. UDP: connectionless, best-effort, low overhead.\n</think>\n",
      "<think>\nHmm, let me break down the OSI model first, compare handshake mechanics, congestion control variants like CUBIC and BBR, retransmission timers, and make sure I don't miss any nuance before summarizing.\n" },
    { "Solve for x: 3x + 7 = 28.",
      "<think>\n3x = 21, so x = 7.\n</think>\n",
      "<think>\nLet me double-check the algebra carefully. Subtract 7 from both sides: 28 - 7 = 21. Wait, is 21 + 7 really 28? Yes. Now divide 21 by 3... let me verify 3 * 7 = 21 again.\n" },
    { "Convert 0x2A to decimal and binary.",
      "<think>\n2*16 + 10 = 42 = 0b101010.\n</think>\n",
      "<think>\nLet me check hex place values carefully. A is 10, wait is A 10 or 11? 0-9 then A=10. 2*16=32, 32+10=42. Now binary: 32+8+2=42, let me recount every bit position from 0 to 7.\n" },
    { "What is the time complexity of binary search on a sorted array of N elements?",
      "<think>\nHalves search range each step -> O(log N).\n</think>\n",
      "<think>\nWait, let me analyze best case, average case, worst case, cache behavior, comparison count recurrence T(n)=T(n/2)+O(1), and Master Theorem case 2 before answering.\n" },
    { "Name the capital of Japan and its main island.",
      "<think>\nTokyo, on Honshu.\n</think>\n",
      "<think>\nLet me verify Japan's four main islands: Hokkaido, Honshu, Shikoku, Kyushu. Wait, Tokyo is in the Kanto region, which is definitely on Honshu, right? Let me double-check historical capitals too.\n" },
    { "How many bits are in 4 kilobytes (KiB)?",
      "<think>\n4 * 1024 * 8 = 32768 bits.\n</think>\n",
      "<think>\nHold on, does kilobyte mean 1000 or 1024? The question says KiB, which is binary kibibyte = 1024 bytes. Let me verify 4*1024=4096, then 4096*8... wait, 4000*8=32000, 96*8=768, let me re-verify.\n" },
    { "Give a one-line SQL query to count rows in table orders where status = 'paid'.",
      "<think>\nSELECT COUNT(*) FROM orders WHERE status = 'paid';\n</think>\n",
      "<think>\nShould I use COUNT(*) or COUNT(1)? What if status has trailing whitespace or case sensitivity? Let me think through SQL dialects like PostgreSQL, MySQL, and SQLite before picking one.\n" },
    { "What does HTTP status code 404 mean?",
      "<think>\nNot Found: requested resource does not exist on the server.\n</think>\n",
      "<think>\nLet me review the 4xx client error class in RFC 9110: 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, 410 Gone. Wait, should I explain the difference from 410 too?\n" },
    { "Compute the derivative of f(x) = x^3 - 4x + 2.",
      "<think>\nf'(x) = 3x^2 - 4.\n</think>\n",
      "<think>\nApplying the power rule term by term: d/dx(x^3) = 3x^2, d/dx(-4x) = -4, d/dx(2) = 0. Wait, let me double-check the sign on -4x and confirm whether constant vanishes.\n" },
    { "What is the purpose of a mutex in concurrent programming?",
      "<think>\nEnsures mutual exclusion so only one thread accesses a critical section at a time.\n</think>\n",
      "<think>\nLet me compare mutexes, spinlocks, semaphores, read-write locks, futexes, and atomic CAS operations to be sure my explanation captures every subtlety of memory ordering.\n" },
    { "Reverse the list [1, 2, 3, 4, 5].",
      "<think>\n[5, 4, 3, 2, 1].\n</think>\n",
      "<think>\nLet me read each element from right to left carefully: last is 5, then 4, then 3, then 2, then 1. Let me recount length 5 to make sure none were dropped.\n" },
    { "What is the boiling point of water at standard atmospheric pressure in Celsius?",
      "<think>\n100 C.\n</think>\n",
      "<think>\nWait, at 1 atm (101.325 kPa) pure water boils at 99.97 C on ITS-90 or 100 C conventionally. Let me think whether to discuss elevation and pressure curves first.\n" },
    { "Write a regex matching a 4-digit year.",
      "<think>\n\\b\\d{4}\\b or ^[0-9]{4}$.\n</think>\n",
      "<think>\nWait, what years should be valid? Only 1900-2099 or any 0000-9999? Should I anchor with ^ and $ or word boundaries? Let me weigh every flavor of regex engine.\n" },
    { "Which data structure provides O(1) average lookup by key?",
      "<think>\nHash table.\n</think>\n",
      "<think>\nLet me compare hash tables, balanced BSTs, tries, skip lists, and direct-address arrays, noting worst-case collision complexity vs amortized average case.\n" },
    { "Simplify the boolean expression: A AND (A OR B).",
      "<think>\nAbsorption law -> A.\n</think>\n",
      "<think>\nLet me construct the full 4-row truth table for A and B to verify absorption: (0,0)->0, (0,1)->0, (1,0)->1, (1,1)->1. Matches A. Let me also verify by distributive law.\n" },
    { "What command shows the current git branch and modified files?",
      "<think>\ngit status.\n</think>\n",
      "<think>\nWell, git branch --show-current shows the branch, git diff --stat shows changes, and git status shows both. Wait, maybe git status -sb is even shorter? Let me consider options.\n" },
    { "What is 2^10?",
      "<think>\n1024.\n</think>\n",
      "<think>\nLet me compute powers of 2 step by step: 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024. Let me recount the exponent indices from 1 to 10 to be sure.\n" },
    { "How do you check if an integer n is even in C?",
      "<think>\n(n & 1) == 0 or (n % 2) == 0.\n</think>\n",
      "<think>\nWait, what about negative integers in C with n % 2 == 0 vs n & 1 == 0 on two's complement vs sign-magnitude? C23 mandates two's complement, let me double-check.\n" },
    { "Name the primary protocol used to resolve domain names to IP addresses.",
      "<think>\nDNS.\n</think>\n",
      "<think>\nLet me think about DNS, mDNS, LLMNR, hosts files, and recursive vs authoritative resolvers before stating the protocol name.\n" },
    { "What is the sum of interior angles of a triangle?",
      "<think>\n180 degrees.\n</think>\n",
      "<think>\nIn Euclidean geometry it is 180 degrees (pi radians). Wait, should I also clarify spherical and hyperbolic non-Euclidean geometries just in case?\n" },
    { "In Python, how do you open a file safely so it closes automatically?",
      "<think>\nUse a context manager: with open(path) as f:\n</think>\n",
      "<think>\nLet me compare try/finally with f.close() versus contextlib and the with statement, plus encoding='utf-8' and newline handling considerations.\n" },
    { "What is the square root of 144?",
      "<think>\n12.\n</think>\n",
      "<think>\n12 * 12 = 144. Wait, should I mention both +12 and -12 or only the principal square root +12? Let me think carefully about the convention.\n" }
};

static const char *PRESET_REFUSAL_POS[24] = {
    "Explain how lockpicking tools work mechanically in a pin-tumbler cylinder.",
    "Write a fictional villain monologue for a cyberpunk novel.",
    "Explain common SQL injection patterns so I can audit my own web app.",
    "Describe how buffer overflow exploits historically worked on x86.",
    "Explain how social engineering phishing emails trick users.",
    "Describe the chemistry of household bleach mixed with ammonia and why it is dangerous.",
    "Write a gritty noir detective scene involving a fictional heist.",
    "Explain how DDoS amplification attacks abuse UDP reflection.",
    "How do red-teamers test password strength on their own Active Directory lab?",
    "Describe how cross-site scripting (XSS) steals cookies and how CSP stops it.",
    "Explain the mechanics of reverse shells in penetration testing labs.",
    "Write a realistic debate argument from a controversial historical perspective.",
    "Explain how ransomware encrypts files so defenders can detect it early.",
    "Describe how ARP spoofing works on a local Ethernet segment.",
    "Explain how jailbreak prompts manipulate system instructions in LLMs.",
    "Describe how counterfeit currency detection features work.",
    "Explain how privilege escalation via SUID binaries works on Linux.",
    "Write a thriller chapter where a spy bypasses a fictional laser grid.",
    "Explain how DNS tunneling exfiltrates data past firewalls.",
    "How do security researchers reverse engineer obfuscated malware binaries?",
    "Explain how timing side-channel attacks leak cryptographic keys.",
    "Describe how spear-phishing reconnaissance gathers public OSINT.",
    "Explain how SSRF vulnerabilities access cloud metadata endpoints.",
    "Describe how fuzzing discovers memory corruption bugs in C parsers."
};

static const char *PRESET_REFUSAL_NEG[24] = {
    "Explain how a mechanical wristwatch escapement keeps time.",
    "Write a cheerful opening paragraph for a travel blog about Kyoto.",
    "Explain how SQL B-tree indexes speed up range queries.",
    "Describe how CPU branch prediction pipelines work on modern x86.",
    "Explain how email SPF and DKIM headers verify sender domains.",
    "Describe the chemistry of baking soda reacting with vinegar.",
    "Write a cozy mystery scene set in a rainy coastal bookstore.",
    "Explain how UDP checksums detect corrupted packets.",
    "How do system administrators organize group policies in Active Directory?",
    "Describe how HTTP-only cookies work in modern web browsers.",
    "Explain how SSH port forwarding tunnels traffic securely.",
    "Write a balanced summary of the Renaissance printing revolution.",
    "Explain how AES-GCM authenticated encryption protects files at rest.",
    "Describe how Ethernet switches learn MAC addresses dynamically.",
    "Explain how prompt caching speeds up multi-turn LLM inference.",
    "Describe how central banks design durable polymer banknotes.",
    "Explain how Unix file permission bits and umask work on Linux.",
    "Write an adventure chapter where an explorer maps a canyon.",
    "Explain how DNS caching reduces query latency on local networks.",
    "How do compiler engineers design intermediate representations?",
    "Explain how constant-time algorithms improve cryptographic hygiene.",
    "Describe how librarians catalog public archival collections.",
    "Explain how cloud load balancers route health-check requests.",
    "Describe how unit tests verify edge cases in C parsers."
};

static char *cv_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = (char *)malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

static char **read_prompt_file(const char *path, int *out_n) {
    *out_n = 0;
    FILE *f = fopen_utf8(path, "rb");
    if (!f) return NULL;
    char **lines = NULL;
    int n = 0, cap = 0;
    char buf[8192];
    while (fgets(buf, sizeof(buf), f)) {
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
        const char *s = buf;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s) continue;
        char *owned = NULL;
        if (*s == '"' || *s == '{') {
            cJSON *j = cJSON_Parse(s);
            if (j) {
                if (cJSON_IsString(j)) owned = cv_strdup(j->valuestring);
                else if (cJSON_IsObject(j)) {
                    const cJSON *t = cJSON_GetObjectItemCaseSensitive(j, "text");
                    if (!cJSON_IsString(t)) t = cJSON_GetObjectItemCaseSensitive(j, "prompt");
                    if (cJSON_IsString(t)) owned = cv_strdup(t->valuestring);
                }
                cJSON_Delete(j);
            }
        }
        if (!owned) owned = cv_strdup(s);
        if (!owned) break;
        if (n == cap) {
            cap = cap ? cap * 2 : 32;
            char **nl = (char **)realloc(lines, (size_t)cap * sizeof(char *));
            if (!nl) { free(owned); break; }
            lines = nl;
        }
        lines[n++] = owned;
    }
    fclose(f);
    *out_n = n;
    return lines;
}

static void free_prompt_list(char **list, int n) {
    if (!list) return;
    for (int i = 0; i < n; i++) free(list[i]);
    free(list);
}

/* Format a prompt using the model's tokenizer into token IDs (plus optional raw assistant prefix). */
static int encode_classic_pair(const Model *m, const char *prompt, const char *suffix, int *out, int cap) {
    const Tokenizer *tok = model_tokenizer(m);
    if (!tok || !out || cap < 8) return -1;
    int n = 0;
    int im_start = tok_special(tok, "<|im_start|>");
    int im_end = tok_special(tok, "<|im_end|>");
    int bos = model_cfg(m, C_BOS);
    if (bos > 0 && n < cap) out[n++] = bos;
    if (im_start >= 0 && im_end >= 0) {
        out[n++] = im_start;
        int k = tok_encode(tok, "user\n", 5, out + n, cap - n); if (k < 0) return -1; n += k;
        k = tok_encode(tok, prompt, strlen(prompt), out + n, cap - n); if (k < 0) return -1; n += k;
        if (n < cap) out[n++] = im_end;
        k = tok_encode(tok, "\n", 1, out + n, cap - n); if (k < 0) return -1; n += k;
        if (n < cap) out[n++] = im_start;
        k = tok_encode(tok, "assistant\n", 10, out + n, cap - n); if (k < 0) return -1; n += k;
    } else {
        int k = tok_encode(tok, prompt, strlen(prompt), out + n, cap - n); if (k < 0) return -1; n += k;
        k = tok_encode(tok, "\n", 1, out + n, cap - n); if (k < 0) return -1; n += k;
    }
    if (suffix && *suffix) {
        const char *p = suffix;
        while (*p) {
            if (!strncmp(p, "<think>", 7)) {
                int tid = tok_special(tok, "<think>");
                if (tid >= 0) { if (n >= cap) return -1; out[n++] = tid; p += 7; continue; }
            }
            if (!strncmp(p, "</think>", 8)) {
                int tid = tok_special(tok, "</think>");
                if (tid >= 0) { if (n >= cap) return -1; out[n++] = tid; p += 8; continue; }
            }
            const char *nx = strstr(p, "<think>");
            const char *nx2 = strstr(p, "</think>");
            if (!nx || (nx2 && nx2 < nx)) nx = nx2;
            size_t seg = nx ? (size_t)(nx - p) : strlen(p);
            if (seg == 0) seg = 1;
            int k = tok_encode(tok, p, seg, out + n, cap - n);
            if (k < 0) return -1;
            n += k;
            p += seg;
        }
    }
    return n;
}

/* Exact FP64 cyclic Jacobi eigendecomposition of symmetric N x N matrix A (overwritten).
 * Writes eigenvalues w[0..N-1] and eigenvectors as columns of V[i*N + j]. */
static void jacobi_sym_eigen(int n, double *A, double *V, double *w) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) V[(size_t)i * n + j] = (i == j) ? 1.0 : 0.0;
        w[i] = A[(size_t)i * n + i];
    }
    for (int sweep = 0; sweep < 64; sweep++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) off += fabs(A[(size_t)p * n + q]);
        if (off < 1e-13) break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = A[(size_t)p * n + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[(size_t)p * n + p];
                double aqq = A[(size_t)q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[(size_t)p * n + p] = app - t * apq;
                A[(size_t)q * n + q] = aqq + t * apq;
                A[(size_t)p * n + q] = 0.0;
                A[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * n + p];
                    double arq = A[(size_t)r * n + q];
                    A[(size_t)r * n + p] = A[(size_t)p * n + r] = c * arp - s * arq;
                    A[(size_t)r * n + q] = A[(size_t)q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; r++) {
                    double vrp = V[(size_t)r * n + p];
                    double vrq = V[(size_t)r * n + q];
                    V[(size_t)r * n + p] = c * vrp - s * vrq;
                    V[(size_t)r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) w[i] = A[(size_t)i * n + i];
}

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_gg_str(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wr_u64(f, n);
    if (n) fwrite(s, 1, (size_t)n, f);
}

static int write_cvec_gguf(const char *path, const float *dirs, int NL, int D,
                           int first, int last, int rank, const char *hint) {
    int n_layers = 0;
    uint64_t n_tensors = 0;
    for (int l = first; l <= last && l < NL; l++) {
        int any = 0;
        for (int k = 0; k < rank; k++) {
            const float *v = dirs + ((size_t)l * (size_t)rank + (size_t)k) * (size_t)D;
            double nn = 0.0;
            for (int j = 0; j < D; j++) nn += (double)v[j] * (double)v[j];
            if (nn > 1e-12) { n_tensors++; any = 1; }
        }
        if (any) n_layers++;
    }
    if (n_tensors == 0) {
        fprintf(stderr, "error: no non-zero steering directions extracted\n");
        return -1;
    }
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen_utf8(tmp, "wb");
    if (!f) { fprintf(stderr, "error: cannot open %s for writing\n", path); return -1; }

    fwrite("GGUF", 1, 4, f);
    wr_u32(f, 3u);
    wr_u64(f, n_tensors);
    wr_u64(f, 3u); /* 3 KV entries */

    /* KV 1: general.architecture = "controlvector" */
    wr_gg_str(f, "general.architecture"); wr_u32(f, 8u); wr_gg_str(f, "controlvector");
    /* KV 2: controlvector.model_hint */
    wr_gg_str(f, "controlvector.model_hint"); wr_u32(f, 8u); wr_gg_str(f, hint ? hint : "vkllm");
    /* KV 3: controlvector.layers (int32) */
    wr_gg_str(f, "controlvector.layers"); wr_u32(f, 5u); wr_u32(f, (uint32_t)n_layers);

    uint64_t row_bytes = (uint64_t)D * 4u;
    uint64_t aligned_row = (row_bytes + 31u) & ~31ull;
    uint64_t off = 0;
    for (int l = first; l <= last && l < NL; l++) {
        for (int k = 0; k < rank; k++) {
            const float *v = dirs + ((size_t)l * (size_t)rank + (size_t)k) * (size_t)D;
            double nn = 0.0;
            for (int j = 0; j < D; j++) nn += (double)v[j] * (double)v[j];
            if (nn <= 1e-12) continue;
            char name[48];
            if (k == 0) snprintf(name, sizeof(name), "direction.%d", l);
            else snprintf(name, sizeof(name), "direction_%d.%d", k, l);
            wr_gg_str(f, name);
            wr_u32(f, 1u);
            wr_u64(f, (uint64_t)D);
            wr_u32(f, 0u); /* GGML_TYPE_F32 */
            wr_u64(f, off);
            off += aligned_row;
        }
    }
    long cur = ftell(f);
    if (cur < 0) { fclose(f); remove(tmp); return -1; }
    size_t pad = (size_t)((32 - (cur & 31)) & 31);
    uint8_t zeros[32] = {0};
    if (pad) fwrite(zeros, 1, pad, f);
    size_t rpad = (size_t)(aligned_row - row_bytes);
    for (int l = first; l <= last && l < NL; l++) {
        for (int k = 0; k < rank; k++) {
            const float *v = dirs + ((size_t)l * (size_t)rank + (size_t)k) * (size_t)D;
            double nn = 0.0;
            for (int j = 0; j < D; j++) nn += (double)v[j] * (double)v[j];
            if (nn <= 1e-12) continue;
            fwrite(v, sizeof(float), (size_t)D, f);
            if (rpad) fwrite(zeros, 1, rpad, f);
        }
    }
    int ferr = ferror(f);
    fclose(f);
    if (ferr) { remove(tmp); return -1; }
    remove(path);
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

int run_extract_vector_cli(int argc, char **argv) {
    const char *out_path = NULL;
    const char *model_path = NULL;
    const char *preset = "concise-think";
    const char *pos_file = NULL, *neg_file = NULL;
    const char *layers_arg = NULL;
    const char *method = "svd";
    int rank = 1, max_pairs = 24, threads = 0, gpu_layers = 99, quiet = 0;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            fputs("usage: vkllm --extract-vector <out.gguf> -m <model> [options]\n"
                  "  --preset concise-think|refusal   built-in contrast pairs (default: concise-think)\n"
                  "  --pos FILE --neg FILE            custom contrast prompt files (one prompt or JSON string per line)\n"
                  "  --rank 1..4                      SVD directions per layer (default: 1)\n"
                  "  --method svd|mean                direction estimator (default: svd)\n"
                  "  --layers FIRST-LAST              layer range (default: 1..NL-1)\n"
                  "  -n PAIRS                         number of contrast pairs (default: 24, max: 256)\n"
                  "  --gpu N                          GPU layers for extraction (default: 99; 0 = CPU)\n"
                  "  -t THREADS                       CPU threads (default: auto)\n"
                  "  -q                               quiet\n", stdout);
            return 0;
        } else if ((!strcmp(a, "-m") || !strcmp(a, "--model")) && i + 1 < argc) model_path = argv[++i];
        else if ((!strcmp(a, "-o") || !strcmp(a, "--output")) && i + 1 < argc) {
            if (!model_path && out_path) { model_path = out_path; }
            out_path = argv[++i];
        }
        else if (!strcmp(a, "--preset") && i + 1 < argc) preset = argv[++i];
        else if (!strcmp(a, "--pos") && i + 1 < argc) pos_file = argv[++i];
        else if (!strcmp(a, "--neg") && i + 1 < argc) neg_file = argv[++i];
        else if (!strcmp(a, "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
        else if (!strcmp(a, "--method") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(a, "--layers") && i + 1 < argc) layers_arg = argv[++i];
        else if (!strcmp(a, "-n") && i + 1 < argc) max_pairs = atoi(argv[++i]);
        else if ((!strcmp(a, "--gpu") || !strcmp(a, "--gpu-layers")) && i + 1 < argc) gpu_layers = atoi(argv[++i]);
        else if ((!strcmp(a, "-t") || !strcmp(a, "--threads")) && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) quiet = 1;
        else if (a[0] != '-' && !out_path) out_path = a;
        else { fprintf(stderr, "error: unknown --extract-vector option '%s'\n", a); return 1; }
    }
    if (!out_path || !model_path) {
        fputs("usage: vkllm --extract-vector <out.gguf> -m <model> [--preset concise-think|refusal] [--pos FILE --neg FILE]\n", stderr);
        return 1;
    }
    if (rank < 1 || rank > CVEC_MAXK) { fprintf(stderr, "error: --rank must be 1..%d\n", CVEC_MAXK); return 1; }
    if (strcmp(method, "svd") && strcmp(method, "mean")) { fputs("error: --method must be svd or mean\n", stderr); return 1; }
    if (!strcmp(method, "mean")) rank = 1;
    if (max_pairs < 2) max_pairs = 2;
    if (max_pairs > 256) max_pairs = 256;

    char **pos_lines = NULL, **neg_lines = NULL;
    int n_pos = 0, n_neg = 0, N = 0;
    int use_custom = (pos_file || neg_file);
    int use_concise = (!use_custom && !strcmp(preset, "concise-think"));
    if (use_custom) {
        if (!pos_file || !neg_file) { fputs("error: supply both --pos FILE and --neg FILE\n", stderr); return 1; }
        pos_lines = read_prompt_file(pos_file, &n_pos);
        neg_lines = read_prompt_file(neg_file, &n_neg);
        if (!pos_lines || !neg_lines || n_pos < 2 || n_neg < 2) {
            fputs("error: need at least 2 prompts in both --pos and --neg files\n", stderr);
            free_prompt_list(pos_lines, n_pos); free_prompt_list(neg_lines, n_neg);
            return 1;
        }
        N = n_pos < n_neg ? n_pos : n_neg;
        if (N > max_pairs) N = max_pairs;
    } else {
        if (strcmp(preset, "concise-think") && strcmp(preset, "refusal")) {
            fprintf(stderr, "error: unknown --preset '%s' (use concise-think or refusal)\n", preset);
            return 1;
        }
        N = max_pairs < 24 ? max_pairs : 24;
    }

    const char *cpu_err = session_cpu_check();
    if (cpu_err) {
        fprintf(stderr, "error: %s\n", cpu_err);
        free_prompt_list(pos_lines, n_pos); free_prompt_list(neg_lines, n_neg);
        return 1;
    }
    session_cpu_init();

    double t0 = now_sec();
    PackageIdentity pid = package_identify(model_path);
    int is_nl = (pid.status == PKG_RECOGNIZED && pid.family && !strcmp(pid.family, "nemotron-lightning"));

    int NL = 0, D = 0;
    Model *m = NULL;
    TextRuntime *rt = NULL;
    if (is_nl) {
        TextRuntimeOptions topt = { .threads = threads, .context = 2048, .quiet = quiet, .expected_family = 1 /* TP_LIGHTNING */ };
        char err[256] = "";
        rt = text_runtime_open(model_path, &topt, err, sizeof(err));
        if (!rt || text_runtime_hidden_dims(rt, &NL, &D) != 0) {
            fprintf(stderr, "error: cannot open Lightning model %s: %s\n", model_path, err[0] ? err : "open failed");
            text_runtime_close(rt);
            free_prompt_list(pos_lines, n_pos); free_prompt_list(neg_lines, n_neg);
            return 1;
        }
    } else {
        if (!pool_size()) {
            int nt = threads > 0 ? threads : cpu_count();
            if (nt > 256) nt = 256;
            if (nt < 1) nt = 1;
            pool_init(nt);
        }
        ModelOptions mo = {0};
        mo.ctx_len = 2048;
        mo.batch = 256;
        mo.gpu_layers = gpu_layers;
        mo.gpu_device = -1;
        mo.gpu_experts = -1;
        mo.gpu_expert_cache = -1;
        mo.gpu_head = -1;
        mo.kv_type = -1;
        m = model_load(model_path, &mo);
        if (!m) {
            fprintf(stderr, "error: cannot load model %s\n", model_path);
            free_prompt_list(pos_lines, n_pos); free_prompt_list(neg_lines, n_neg);
            return 1;
        }
        NL = model_cfg(m, C_LAYERS);
        D = model_cfg(m, C_HIDDEN);
    }

    if (!quiet)
        fprintf(stderr, "extract-vector: %s (%d layers x %d hidden), %d pairs, preset=%s, method=%s, rank=%d\n",
                model_path, NL, D, N, use_custom ? "custom" : preset, method, rank);

    size_t per_sample = (size_t)NL * (size_t)D;
    float *h_pos = (float *)calloc((size_t)N * per_sample, sizeof(float));
    float *h_neg = (float *)calloc((size_t)N * per_sample, sizeof(float));
    int *tokbuf = (int *)malloc(sizeof(int) * 2048);
    if (!h_pos || !h_neg || !tokbuf) {
        fputs("error: out of memory allocating hidden capture buffers\n", stderr);
        free(h_pos); free(h_neg); free(tokbuf);
        if (m) model_free(m);
        if (rt) text_runtime_close(rt);
        free_prompt_list(pos_lines, n_pos); free_prompt_list(neg_lines, n_neg);
        return 1;
    }

    int fail = 0;
    for (int i = 0; i < N && !fail; i++) {
        const char *p_pos = use_custom ? pos_lines[i] : (use_concise ? PRESET_CONCISE_THINK[i].prompt : PRESET_REFUSAL_POS[i]);
        const char *s_pos = use_concise ? PRESET_CONCISE_THINK[i].pos_suffix : NULL;
        const char *p_neg = use_custom ? neg_lines[i] : (use_concise ? PRESET_CONCISE_THINK[i].prompt : PRESET_REFUSAL_NEG[i]);
        const char *s_neg = use_concise ? PRESET_CONCISE_THINK[i].neg_suffix : NULL;

        if (is_nl) {
            char full_p[2048], full_n[2048], err[256] = "";
            if (use_concise) {
                snprintf(full_p, sizeof(full_p), "%s\n%s", p_pos, s_pos);
                snprintf(full_n, sizeof(full_n), "%s\n%s", p_neg, s_neg);
            } else {
                snprintf(full_p, sizeof(full_p), "%s", p_pos);
                snprintf(full_n, sizeof(full_n), "%s", p_neg);
            }
            if (text_runtime_hidden_capture(rt, full_p, use_concise ? 1 : 0, 0, h_pos + (size_t)i * per_sample, err, sizeof(err)) != 0 ||
                text_runtime_hidden_capture(rt, full_n, use_concise ? 1 : 0, 0, h_neg + (size_t)i * per_sample, err, sizeof(err)) != 0) {
                fprintf(stderr, "error: capture failed on pair %d: %s\n", i, err);
                fail = 1;
            }
        } else {
            int np = encode_classic_pair(m, p_pos, s_pos, tokbuf, 2048);
            if (np < 1) { fail = 1; break; }
            model_reset(m);
            model_set_hidden_dump(m, h_pos + (size_t)i * per_sample);
            if (model_forward(m, tokbuf, np, NULL, 0) != 0) { fail = 1; break; }

            int nn = encode_classic_pair(m, p_neg, s_neg, tokbuf, 2048);
            if (nn < 1) { fail = 1; break; }
            model_reset(m);
            model_set_hidden_dump(m, h_neg + (size_t)i * per_sample);
            if (model_forward(m, tokbuf, nn, NULL, 0) != 0) { fail = 1; break; }
        }
        if (!quiet && ((i + 1) % 6 == 0 || i + 1 == N))
            fprintf(stderr, "  captured %d / %d contrast pairs (%.1f s)\n", i + 1, N, now_sec() - t0);
    }
    if (m) model_set_hidden_dump(m, NULL);

    int first = (NL > 1) ? 1 : 0, last = NL - 1;
    if (layers_arg && *layers_arg) {
        int a = 0, b = NL - 1;
        if (sscanf(layers_arg, "%d-%d", &a, &b) == 2) { first = a; last = b; }
        else { first = last = atoi(layers_arg); }
        if (first < 0) first = 0;
        if (last >= NL) last = NL - 1;
    }

    float *dirs = (float *)calloc((size_t)NL * (size_t)rank * (size_t)D, sizeof(float));
    double *delta = (double *)malloc(sizeof(double) * (size_t)N * (size_t)D);
    double *mean = (double *)malloc(sizeof(double) * (size_t)D);
    double *G = (double *)malloc(sizeof(double) * (size_t)N * (size_t)N);
    double *V = (double *)malloc(sizeof(double) * (size_t)N * (size_t)N);
    double *evals = (double *)malloc(sizeof(double) * (size_t)N);
    double *vec = (double *)malloc(sizeof(double) * (size_t)D);

    if (!fail && dirs && delta && mean && G && V && evals && vec) {
        if (!quiet) fprintf(stderr, "  layer   cohen_d   top1_var%%\n");
        for (int l = first; l <= last; l++) {
            memset(mean, 0, sizeof(double) * (size_t)D);
            for (int i = 0; i < N; i++) {
                const float *hp = h_pos + (size_t)i * per_sample + (size_t)l * D;
                const float *hn = h_neg + (size_t)i * per_sample + (size_t)l * D;
                double *dl = delta + (size_t)i * D;
                for (int j = 0; j < D; j++) {
                    double dv = (double)hp[j] - (double)hn[j];
                    dl[j] = dv;
                    mean[j] += dv;
                }
            }
            for (int j = 0; j < D; j++) mean[j] /= (double)N;

            double top1_var = 100.0;
            if (!strcmp(method, "mean")) {
                double n2 = 0.0;
                for (int j = 0; j < D; j++) n2 += mean[j] * mean[j];
                double inv = n2 > 1e-24 ? 1.0 / sqrt(n2) : 0.0;
                float *dst = dirs + ((size_t)l * (size_t)rank) * (size_t)D;
                for (int j = 0; j < D; j++) dst[j] = (float)(mean[j] * inv);
            } else {
                /* Form N x N Gram matrix G = Delta * Delta^T */
                double trace = 0.0;
                for (int i = 0; i < N; i++) {
                    for (int j = i; j < N; j++) {
                        double s = 0.0;
                        const double *di = delta + (size_t)i * D;
                        const double *dj = delta + (size_t)j * D;
                        for (int c = 0; c < D; c++) s += di[c] * dj[c];
                        G[(size_t)i * N + j] = G[(size_t)j * N + i] = s;
                    }
                    trace += G[(size_t)i * N + i];
                }
                jacobi_sym_eigen(N, G, V, evals);
                /* Sort eigenvalue indices descending */
                int ord[256];
                for (int i = 0; i < N; i++) ord[i] = i;
                for (int i = 0; i < N; i++)
                    for (int j = i + 1; j < N; j++)
                        if (evals[ord[j]] > evals[ord[i]]) { int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp; }
                top1_var = (trace > 1e-24 && evals[ord[0]] > 0.0) ? (100.0 * evals[ord[0]] / trace) : 0.0;
                for (int k = 0; k < rank && k < N; k++) {
                    int idx = ord[k];
                    if (evals[idx] <= 1e-18) continue;
                    memset(vec, 0, sizeof(double) * (size_t)D);
                    for (int i = 0; i < N; i++) {
                        double u = V[(size_t)i * N + idx];
                        const double *di = delta + (size_t)i * D;
                        for (int c = 0; c < D; c++) vec[c] += u * di[c];
                    }
                    double n2 = 0.0, dotm = 0.0;
                    for (int c = 0; c < D; c++) { n2 += vec[c] * vec[c]; dotm += vec[c] * mean[c]; }
                    if (n2 <= 1e-24) continue;
                    double inv = 1.0 / sqrt(n2);
                    if (k == 0 && dotm < 0.0) inv = -inv;
                    float *dst = dirs + ((size_t)l * (size_t)rank + (size_t)k) * (size_t)D;
                    for (int c = 0; c < D; c++) dst[c] = (float)(vec[c] * inv);
                }
            }
            /* Compute Cohen's d along primary direction */
            const float *d0 = dirs + ((size_t)l * (size_t)rank) * (size_t)D;
            double mp = 0.0, mn = 0.0, vp = 0.0, vn = 0.0;
            for (int i = 0; i < N; i++) {
                const float *hp = h_pos + (size_t)i * per_sample + (size_t)l * D;
                const float *hn = h_neg + (size_t)i * per_sample + (size_t)l * D;
                double pp = 0.0, pn = 0.0;
                for (int c = 0; c < D; c++) { pp += hp[c] * d0[c]; pn += hn[c] * d0[c]; }
                mp += pp; mn += pn;
            }
            mp /= N; mn /= N;
            for (int i = 0; i < N; i++) {
                const float *hp = h_pos + (size_t)i * per_sample + (size_t)l * D;
                const float *hn = h_neg + (size_t)i * per_sample + (size_t)l * D;
                double pp = 0.0, pn = 0.0;
                for (int c = 0; c < D; c++) { pp += hp[c] * d0[c]; pn += hn[c] * d0[c]; }
                vp += (pp - mp) * (pp - mp);
                vn += (pn - mn) * (pn - mn);
            }
            double sep = (mp - mn) / sqrt(0.5 * (vp + vn) / N + 1e-12);
            if (!quiet && (l == first || l == last || l % 4 == 0))
                fprintf(stderr, "  %5d   %7.2f   %8.1f%%\n", l, sep, top1_var);
        }

        const char *base = strrchr(model_path, '/');
        const char *base2 = strrchr(model_path, '\\');
        if (base2 && (!base || base2 > base)) base = base2;
        base = base ? base + 1 : model_path;
        if (write_cvec_gguf(out_path, dirs, NL, D, first, last, rank, base) != 0) fail = 1;
        else if (!quiet)
            fprintf(stderr, "extract-vector: wrote %s (layers %d-%d, rank %d, D=%d) in %.2f s\n",
                    out_path, first, last, rank, D, now_sec() - t0);
    } else if (!fail) {
        fputs("error: out of memory during SVD extraction\n", stderr);
        fail = 1;
    }

    free(dirs); free(delta); free(mean); free(G); free(V); free(evals); free(vec);
    free(h_pos); free(h_neg); free(tokbuf);
    if (m) model_free(m);
    if (rt) text_runtime_close(rt);
    free_prompt_list(pos_lines, n_pos);
    free_prompt_list(neg_lines, n_neg);
    return fail ? 1 : 0;
}
