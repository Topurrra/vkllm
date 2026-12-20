/* Snapshot before waiting for the engine. Score at completion and publish
   only after the response writer has accepted the final event. */
#include "runtime/public/latency.h"
#include "auto.h"
#include "platform.h"
#include <math.h>
#include <string.h>

AutoLatencyBook *request_history_begin(AutoLatencyTurn *t) { return auto_latency_begin(t); }
void request_history_release(AutoLatencyBook *b) { auto_latency_release(b); }
int request_history_publish(const AutoLatencyTurn *t) {
    return t && t->outcome==OBS_ELIGIBLE ? auto_latency_commit(t) : 1;
}
const char *request_history_metric(AutoLatencyMetric i) { return auto_latency_metric_name(i); }
const char *request_history_status(AutoLatencyStatus s) { return auto_latency_status_name(s); }

void chat_latency_finish(AutoLatencyTurn *t, const ChatDelivery *d, int failed,
                         double prefill, double restore, double decode, double answer, double tool) {
    if (!t->lookup) return;
    if (t->lookup == OBS_UNKNOWN_SCOPE || t->power != history_power()) {
        t->lookup = OBS_UNKNOWN_SCOPE;
        memset(t->stage, 0, sizeof t->stage);
    }
    if (d->end == CHAT_END_CANCELLED) t->outcome = OBS_CANCELLED;
    else if (failed || d->end == CHAT_END_ERROR) t->outcome = OBS_FAILED;
    else if (d->end == CHAT_END_UNSET || d->end == CHAT_END_CONTEXT || d->incomplete_tool ||
             d->interrupted_utf8 || d->json == CHAT_JSON_INCOMPLETE_OR_INVALID ||
             d->json == CHAT_JSON_MISSING || d->json == CHAT_JSON_UNKNOWN) t->outcome = OBS_PARTIAL;
    else if (!d->useful || t->committed <= 0) t->outcome = OBS_NOT_USEFUL;
    else if (t->lookup == OBS_UNKNOWN_SCOPE) t->outcome = OBS_UNKNOWN_SCOPE;
    else if (!isfinite(decode) || decode <= 0 || decode > 3600) t->outcome = OBS_BAD_SAMPLE;
    else {
        const AutoLatencyMetric dec = t->committed < 32 ? OBS_SHORT_DECODE : OBS_SUSTAINED_DECODE;
        int ok = auto_latency_sample(t, dec, decode / t->committed, t->committed) > 0;
        if (t->stage[OBS_FRESH].key)
            ok &= auto_latency_sample(t, OBS_FRESH, prefill, t->processed) > 0;
        if (t->stage[OBS_RESTORE].key)
            ok &= auto_latency_sample(t, OBS_RESTORE, restore, t->restored) > 0;
        if (d->visible && answer >= 0)
            ok &= auto_latency_sample(t, OBS_ANSWER, answer, 0) >= 0;
        if (d->tools && tool >= 0)
            ok &= auto_latency_sample(t, OBS_TOOL, tool, 0) >= 0;
        t->outcome = ok ? OBS_ELIGIBLE : OBS_BAD_SAMPLE;
    }
}
