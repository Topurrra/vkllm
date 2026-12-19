/* One request-local, single-chain transaction. Family callbacks own all state,
   storage and numerical policy. Sampling remains with the target's caller.
   No branch may publish a cache entry until verification commits. */
#pragma once

typedef struct SoloSpecOps {
    /* Draft must restore the target before returning success, even for zero
       proposals. Verification sees the clean target, including row zero. */
    int (*draft)(void *ctx, int known, int limit, int *guesses, int *count);
    int (*verify)(void *ctx, const int *rows, int n, float *logits);
    int (*commit)(void *ctx, int accepted);
    void (*abort)(void *ctx); /* invalidate an uncertain target until request reset */
} SoloSpecOps;

typedef struct {
    const SoloSpecOps *ops;
    void *ctx;
    int *rows;              /* borrowed, capacity + 1 tokens, through commit */
    int capacity, offered;
    enum { SS_IDLE, SS_OFFERED, SS_VERIFYING, SS_FAILED } phase;
} SoloSpecRound;

static inline int ss_round_abort(SoloSpecRound *r) {
    if (r->phase!=SS_FAILED) {
        r->phase=SS_FAILED;
        r->ops->abort(r->ctx);
    }
    return -1;
}

/* budget counts remaining outputs after the known token. A safe zero draft
   leaves no transaction. The caller can do its normal one-token forward. */
static inline int ss_round_propose(SoloSpecRound *r,int token,int requested,int budget,int *count) {
    *count=0;
    if (r->phase!=SS_IDLE) return ss_round_abort(r);
    int limit=requested<budget ? requested : budget;
    if (limit>r->capacity) limit=r->capacity;
    if (limit<=0) return 0;
    r->rows[0]=token;
    int n=0;
    if (r->ops->draft(r->ctx,token,limit,r->rows+1,&n) || n<0 || n>limit)
        return ss_round_abort(r);
    r->offered=n;
    if (n) r->phase=SS_OFFERED;
    *count=n;
    return 0;
}

static inline int ss_round_verify(SoloSpecRound *r,int known,int n,float *logits) {
    if (r->phase!=SS_OFFERED || known!=r->rows[0] || n<=0 || n>r->offered || !logits)
        return ss_round_abort(r);
    r->phase=SS_VERIFYING;
    r->offered=n;
    if (r->ops->verify(r->ctx,r->rows,n+1,logits)) return ss_round_abort(r);
    return 0;
}

static inline int ss_round_commit(SoloSpecRound *r,int accepted) {
    if (r->phase!=SS_VERIFYING || accepted<0 || accepted>r->offered ||
        r->ops->commit(r->ctx,accepted)) return ss_round_abort(r);
    r->phase=SS_IDLE;
    r->offered=0;
    return 0;
}
