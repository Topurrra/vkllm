#pragma once
#include <stdint.h>

/* Facts supplied by the selected graph's cost provider. The planner owns only
   composition of these already-priced values; it does not inspect a graph. */
typedef struct {
    int family;
    uint64_t mapped_bytes;
    uint64_t heap_bytes;
    uint64_t graph_bytes;
    uint64_t token_bytes;
} TextPlanInputs;
