#pragma once
#include "auto.h"
#define TUNE_CHILD_CHANGED (-4)  /* evidence changed mid-comparison */

/* Return 0 for an isolated clean trial, negative for a transport failure.
   Output IDs are for exact in-memory comparisons, never saved. */
typedef struct {
    TuneSample sample;
    int tokens[TUNE_TOKEN_LIMIT], stop_id;
    uint64_t peak_rss;
} TuneReply;

typedef int (*TuneRun)(void *ctx, const TuneCandidate *candidate, double start,
                       int timeout_ms, TuneReply *reply);
typedef struct {
    TunePlan plan;
    int kv, gpu_head, mtp, repack_active, batch_rows, cache_slots;
    uint64_t generation; /* prevents late feedback applying after reset or replacement */
} TuneChoice;
int auto_tune_compare(const TuneSet *set, AutoProfile profile, int prompt_tokens,
                      int limit, TuneRun run, void *ctx, TuneChoice *choice,
                      TuneScore *winning, FILE *out);

/* A record is a preference, never device admission. The caller must match
   against this invocation's feasible set and check the realized path. */
int auto_tune_learn(uint64_t key,const TuneSet *set,AutoProfile profile,
                    int prompt_tokens,int limit,TuneRun run,void *ctx,FILE *out);
int auto_tune_lookup(uint64_t key,const TuneSet *set,TuneChoice *choice,FILE *out);
void auto_tune_cooldown(uint64_t key,const TuneChoice *choice);
