#pragma once
#include <stdint.h>

/* Session observations, separate from the kernel calibration and AutoPlan.
   Keys are opaque fingerprints of verified local identity and workload shape.
   A frozen, request-owned read snapshot never sees the sample it predicts. */
typedef enum {
    OBS_LOAD, OBS_FRESH, OBS_RESTORE, OBS_SHORT_DECODE, OBS_SUSTAINED_DECODE,
    OBS_ANSWER, OBS_TOOL, OBS_METRICS
} AutoLatencyMetric;
typedef enum {
    OBS_OFF, OBS_READY, OBS_NO_HISTORY, OBS_BAD_HISTORY, OBS_NO_ACCESS,
    OBS_UNKNOWN_SCOPE, OBS_FAILED, OBS_CANCELLED, OBS_NOT_USEFUL,
    OBS_PARTIAL, OBS_BAD_SAMPLE, OBS_ELIGIBLE
} AutoLatencyStatus;
typedef struct {
    uint64_t key, n, sum_us, min_us, max_us, compared, error_hi_us, error_lo_us;
    uint64_t units;           /* aggregate length only: processed/cached/committed counts */
    uint64_t observed_us;     /* zero = absent or excluded; actual seconds are reported separately */
} AutoLatencyStage;
typedef struct {
    AutoLatencyStatus lookup, outcome;
    uint64_t generation;
    AutoLatencyStage stage[OBS_METRICS];
    int cached, processed, committed, restored, power;
} AutoLatencyTurn;
typedef struct AutoLatencyBook AutoLatencyBook;
