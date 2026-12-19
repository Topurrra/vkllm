# Session isolation and service recovery

U5 and U6 are implemented for the boundaries below and await owner validation. The server still serializes generation. Slots keep conversations for later reuse. Concurrent requests do not receive independent running copies of the model.

## U5 — ownership and recovery

The shared flags in `src/session_caps.h` describe which operations a live runtime permits. Check the current flags before use. A model's family alone cannot establish that its current placement, cache and draft state are resumable.

| Runtime | Allowed scope | Limits |
|---|---|---|
| Classic text | Reset, continuation and eligible prefix snapshots. Plain compatible state can truncate. | In-flight verification and broken draft state restrict capture. Only eligible CPU-owned layouts support disk state. |
| Sparse KV | Completed prefixes include active key bounds and rebuild page residency on restore. Sparse disk state uses version 3. | Earlier sparse caches require fresh prefill. Other layouts keep version 2. Arbitrary sparse truncation and sparse SoloSpec rollback stay disabled. |
| Inkling and SSD spill | Continue live state where supported. | No generic snapshot recovery. LoopRes separately exposes reset only. |
| Lightning | Reset and interactive continuation. | Each independent HTTP request starts fresh. No classic slot restore. |
| DiffusionGemma | Reset per turn. | No cross-turn continuation or generic snapshot. |

An in-memory snapshot holds an ownership reference to its original loaded model's pool. A second load of the same file cannot adopt it. Disk caches are local trusted data. The layout, key, counters and complete payload must match before restored counters become live. Format checks do not authenticate cache contents.

A cache miss starts fresh prefill. If the server selects a checkpoint and restoration fails, it rejects the turn, discards affected live target and draft state and invalidates the bad entry. Replacement prepares tokens and state before evicting a legacy slot. A seeded or failed HTTP generation preserves the shared sampling stream. Previously delivered bytes cannot be recalled.

## U6 — request boundaries

Send one decimal Content-Length or a single chunked transfer coding for a request body. Duplicate lengths, conflicting framing, overflow and incomplete chunk endings are invalid. Finish the last chunk and trailer section with CRLF. Existing limits, queue policy and authentication still apply.

Recognition checks cancellation around PCM conversion and before serializing results. Native text clears partial work on cancellation or failure. Detection depends on the transport and polling points. A running driver call cannot be interrupted by these checks. [FlashHead](FLASHHEAD.md) has explicit portable inputs for local runs.

## Owner acceptance

Compare cached output with a fresh deterministic run, then alternate sessions, inject a failed restore and cancel during prefill. Verify the next independent request and its cache, sampling sequence and memory. Compare valid fixed-length and chunked requests, malformed framing, and disconnects during speech processing. Exercise CPU, GPU and fallback separately before expanding supported scopes. Continuous batching, device-wide recovery and equivalent checkpoint support across families remain open.
