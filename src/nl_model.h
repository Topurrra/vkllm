#ifndef VKLLM_NL_MODEL_H
#define VKLLM_NL_MODEL_H

#include "models/public/nl_text.h"

/* Internal CPU implementation interfaces for a single serialized sequence. */
enum { NL_SOLOSPEC_WIDTH = 8, NL_SOLOSPEC_CARRY = 8, NL_SOLOSPEC_MAX_NODES = 32 };
typedef struct {
    int count, id[NL_SOLOSPEC_CARRY];
    float weight[NL_SOLOSPEC_CARRY];
} NLSoloSpecCarry;

int nl_solospec_check_file(const char *base, const char *dir, char *err, size_t cap);
int nl_solospec_attach(NLModel *model, const char *dir, char *err, size_t cap);
int nl_solospec_draft_block(NLModel *model, int known, const NLSoloSpecCarry *carry,
                            int ncarry, float *logits, float *hidden);
int nl_solospec_extract_carry(const float *draft_logits, int n_rows, int accepted,
                              NLSoloSpecCarry *out_carry, int *out_ncarry);
int nl_solospec_verify(NLModel *model, const int *rows, int n, float *logits);
int nl_solospec_verify_tree(NLModel *model, const int *tokens, const int *parents,
                            int n_nodes, int *accepted_path, int *out_accepted,
                            int *out_bonus, float *out_bonus_logits);
int nl_solospec_commit(NLModel *model, int accepted);
void nl_solospec_abort(NLModel *model);

#endif