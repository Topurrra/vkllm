/* Pinned Nemotron Lightning byte-level BPE, independent of the VKLM tokenizer. */
#ifndef VKLLM_NL_TOKEN_H
#define VKLLM_NL_TOKEN_H

#include <stddef.h>
#include <stdint.h>

typedef struct NLToken NLToken;

enum {
    NL_TOKEN_VOCAB = 131072,
    NL_TOKEN_ADDED = 1000,
    NL_TOKEN_EOS = 2,
    NL_TOKEN_IM_END = 11,
    NL_TOKEN_THINK = 12,
    NL_TOKEN_THINK_END = 13,
    NL_TOKEN_TOOL_CALL = 14,
    NL_TOKEN_TOOL_CALL_END = 15,
    NL_TOKEN_TOOL_RESP = 16,
    NL_TOKEN_TOOL_RESP_END = 17
};

/* Borrow the verified container section until nl_token_close. */
NLToken *nl_token_open(const uint8_t *blob, size_t size, char *err, size_t cap);
void nl_token_close(NLToken *tok);
uint64_t nl_token_memory(const NLToken *tok);
uint64_t nl_token_struct_bytes(void);

/* UTF-8 with no automatic BOS/EOS. raw=1 encodes the supplied text,
 * raw=0 renders one user message, no tools, thinking disabled.
 * Returns the number of ids, or -1 on invalid input or insufficient space. */
int nl_encode(NLToken *tok, const char *prompt, int raw, int *ids, int capacity);

/* Append one plain user turn and the assistant generation prompt. Include
 * the empty system turn on a fresh sequence. A continued sequence must
 * already end in the prior assistant's im_end and newline. User content
 * may not contain any pinned added-token marker. */
int nl_encode_turn(NLToken *tok, const char *prompt, int fresh, int *ids, int capacity);

/* No-tools chat. Turns alternate user/assistant and end in user.
 * thinking=0 appends <think></think>; thinking=1 appends <think>\n. */
int nl_encode_messages(NLToken *tok, const char *system, const char *const *turns,
                       int count, int *ids, int capacity);
int nl_encode_messages_ex(NLToken *tok, const char *system, const char *const *turns,
                          int count, int thinking, int *ids, int capacity);
int nl_encode_messages_tools(NLToken *tok, const char *system, int allow_sys_tools,
                             const char *const *turns, const uint8_t *turn_flags,
                             int count, int thinking, int *ids, int capacity);
int nl_encode_ex(NLToken *tok, const char *prompt, const char *system, int raw,
                 int thinking, int *ids, int capacity);
int nl_encode_turn_system(NLToken *tok, const char *system, const char *prompt,
                          int fresh, int *ids, int capacity);

/* Borrow the exact bytes, which can include NUL or partial UTF-8 sequences.
 * The caller handles stop IDs and safe rendering. NULL on invalid id. */
const uint8_t *nl_piece(const NLToken *tok, int id, int *len);

/* Look up an exact raw-byte piece ID in O(log V), or -1 if absent. */
int nl_piece_id(const NLToken *tok, const uint8_t *bytes, int len);

#endif
