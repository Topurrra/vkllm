#include "auto_rank.h"
#include "server.h" /* CHAT_END_* */
#include <math.h>

/* Only the measured, one-shot CLI workload is eligible. Short balanced chat
   minimizes time to useful visible text, including startup and any hidden
   thinking. For longer prefill and longer output use whole-job completion.
   Speed and quality use completion even for short runs (e.g. coding), with
   the same exact output requirement. At fixed committed work, minimizing
   elapsed maximizes job throughput. No inference of sustained decode rate
   from a short job, speculative passes, or accepted guesses. No queue here.
   Startup, reload and teardown belong in elapsed. Warmups and search overhead
   belong to the caller's tuning budget, outside each measured job.
   Calibration may have influenced the supplied baseline, but a bandwidth
   estimate is never a vote for a trial. Battery needs actual energy data. */
static int rank_first(AutoProfile profile, int prompt, int output) {
    return profile == CAL_BALANCED && prompt <= 512 && output <= 32;
}

const char *auto_tune_objective(AutoProfile profile, int prompt_tokens, int output_tokens) {
    if (profile < CAL_BALANCED || profile > CAL_QUALITY ||
        prompt_tokens < 1 || output_tokens < 1 || output_tokens > TUNE_TOKEN_LIMIT)
        return "unknown workload";
    if (profile == CAL_BATTERY) return "retain baseline (energy unmeasured)";
    if (rank_first(profile, prompt_tokens, output_tokens)) return "first visible answer (s)";
    return "end-to-end completion (s)";
}

static const char *check_sample(const TuneSample *s, const TuneSample *base,
                                const TuneSample *first, TunePlan plan) {
    if (s->valid != 1) return "failed or incomplete trial";
    /* BUDGET is a complete fixed-work benchmark only if the producer verified
       the exact requested cap. An EOS answer must match another EOS answer. */
    if (s->end != CHAT_END_EOS && s->end != CHAT_END_BUDGET) return "truncated or cancelled";
    if (s->prompt_tokens < 1 || s->output_tokens < 1 || s->output_tokens > TUNE_TOKEN_LIMIT ||
        !s->output_hash) return "missing committed work";
    if (s->prompt_tokens != base->prompt_tokens || s->output_tokens != base->output_tokens ||
        s->end != base->end) return "different workload or finish";
    if (s->output_hash != base->output_hash) return "divergent output";
    if (!auto_tune_equal(s->actual, plan)) return "actual placement differs from plan";
    if (s->repack_active!=first->repack_active || s->batch_rows!=first->batch_rows ||
        s->cache_slots!=first->cache_slots || s->gpu_head < 0 || s->gpu_head > 1 || s->gpu_head != first->gpu_head ||
        s->kv < 0 || s->kv > 2 || s->kv != base->kv ||
        s->mtp < 0 || s->mtp > 1 || s->mtp != base->mtp) return "inconsistent execution path";
    if (!isfinite(s->first) || s->first <= 0) return "no timed visible answer";
    if (!isfinite(s->elapsed) || s->elapsed < s->first ||
        !isfinite(s->prefill) || s->prefill < 0 || s->prefill > s->elapsed ||
        !isfinite(s->decode) || s->decode < 0 || s->decode > s->elapsed)
        return "invalid timing";
    return NULL;
}

typedef struct { double low, median, high; } Range;
static Range rank_range(double v[TUNE_REPEATS]) {
    for (int i = 1; i < TUNE_REPEATS; ++i) {
        double x = v[i];
        int j = i;
        while (j > 0 && v[j-1] > x) { v[j] = v[j-1]; --j; }
        v[j] = x;
    }
    Range r = {v[0], v[TUNE_REPEATS/2], v[TUNE_REPEATS-1]};
    return r;
}

/* Require all three repeats. Spread is max minus min. Reject either an
   objective or a whole-job range over 10% of its median. Require the slowest
   contender to beat the best baseline by at least 5% on the objective. A
   first-answer win must also stay within 5% of median completion. Minimize
   median, then spread, then index in the deterministic candidate order. */
int auto_tune_rank(const TuneSet *set, const TuneSeries *series,
                   AutoProfile profile, TuneScore *scores) {
    if (!set || !series || !scores || set->count < 1 || set->count > TUNE_MAX ||
        profile < CAL_BALANCED || profile > CAL_QUALITY) return -1;
    const TuneSample *base = &series[0].sample[0];
    int first = rank_first(profile, base->prompt_tokens, base->output_tokens);
    int winner = 0, baseline_ok = 0;
    double best_base = 0, base_elapsed = 0;
    for (int i = 0; i < set->count; ++i)
        scores[i] = (TuneScore){0, 0, "invalid baseline"};
    for (int i = 0; i < set->count; ++i) {
        TuneScore *score = &scores[i];
        double objective[TUNE_REPEATS], elapsed[TUNE_REPEATS];
        const TuneSample *s = series[i].sample;
        for (int j = 0; j < TUNE_REPEATS; ++j) {
            score->reason = check_sample(s+j, base, s, set->items[i].plan);
            if (score->reason) break;
            elapsed[j] = s[j].elapsed;
            objective[j] = first ? s[j].first : elapsed[j];
        }
        if (score->reason) {
            if (!i) return -1;
            continue;
        }
        Range r = rank_range(objective), total = rank_range(elapsed);
        score->median = r.median;
        score->spread = r.high - r.low;
        if (score->spread > 0.10 * r.median || total.high - total.low > 0.10 * total.median)
            score->reason = "timing spread exceeds 10%";
        else if (profile == CAL_BATTERY) score->reason = "energy unmeasured";
        else if (!i) {
            best_base = r.low;
            base_elapsed = total.median;
            baseline_ok = 1;
            score->reason = "baseline";
        } else if (!baseline_ok) score->reason = "unstable baseline";
        else if (r.high > 0.95 * best_base) score->reason = "less than 5% clear improvement";
        else if (first && total.median > 1.05 * base_elapsed) score->reason = "completion regression";
        else {
            score->reason = "qualified";
            if (!winner || score->median < scores[winner].median ||
                (score->median == scores[winner].median && score->spread < scores[winner].spread))
                winner = i;
        }
    }
    if (winner) scores[winner].reason = "selected";
    return winner;
}
