# Session isolation and service recovery

Items 1.5 and 1.6 are implemented for the boundaries below and await owner validation. The server still serializes generation. Slots keep conversations for later reuse. Concurrent requests do not receive independent running copies of the model.

Disk checkpoints are published through a same-directory atomic stream write. A failed serialization, flush, sync, or close leaves the previous checkpoint intact. A checkpoint that cannot be read or whose key/format does not match is rejected. The model is reset before normal prefill continues, so partially read state is never reused. In-memory snapshot restore similarly validates ownership and the exact scoped token history before restore, and resets the model if state I/O fails. This provides a clean replay path, not restoration of the pre-failure live state.

## 1.5 — ownership and recovery

The shared flags in `src/session_caps.h` describe which operations a live runtime permits. Check the current flags before use. A model's family alone cannot establish that its current placement, cache and draft state are resumable.

| Runtime | Allowed scope | Limits |
|---|---|---|
| Classic text (`.vklm` & direct `.gguf`) | Reset, continuation, `SrvRadix` snapshots, and `/v1/sessions` persistent disk sessions (CPU & GPU, `M9.3`). Plain compatible state can truncate. | In-flight verification and broken draft state restrict capture. CLI `--tool-cache` stays restricted to eligible CPU-owned layouts. |
| Sparse KV | Completed prefixes include active key bounds and rebuild page residency on restore. Sparse disk state uses version 3. | Earlier sparse caches require fresh prefill. Other layouts keep version 2. Arbitrary sparse truncation and sparse SoloSpec rollback stay disabled. |
| Inkling-2-Mini | Continue live state, `SrvRadix` snapshots, and `/v1/sessions` persistent disk sessions (CPU & GPU, `M9.2`). | No arbitrary truncation; `StateHdr.ple_slots` encodes per-visit count and GPU mode. |
| SSD spill & LoopRes | Continue live state where supported. | No generic snapshot recovery. LoopRes separately exposes reset only. |
| Lightning | Reset, interactive continuation, `NlRadix` HTTP prefix reuse, and keyed `NLSTATE1` disk sessions (`SESSION_DISK`). | Disk load validates header, model key, base `.vklm` mapped size, exact file length, in-vocab token IDs, finite Mamba F32 state, and non-NaN FP8 KV before activation; failed loads reset live state. No classic slot restore or arbitrary Mamba truncation. |
| DiffusionGemma | Reset per turn. | No cross-turn continuation or generic snapshot. |

An in-memory snapshot holds an ownership reference to its original loaded model's pool. A second load of the same file cannot adopt it. Disk caches are local trusted data. The layout, key, counters and complete payload must match before restored counters become live. Format checks do not authenticate cache contents.

A cache miss starts fresh prefill. If the server selects a checkpoint and restoration fails, it rejects the turn, discards affected live target and draft state and invalidates the bad entry. Replacement prepares tokens and state before evicting a legacy slot. A seeded or failed HTTP generation preserves the shared sampling stream. Previously delivered bytes cannot be recalled.

A legacy replay entry contains length-delimited answer and call fields, the API route, exact preceding prompt IDs and generated IDs. Equal answer text alone cannot select a replay. The optional ring has 32 entries of at most 512 KiB each plus one replacement. Larger entries fall back to rendering history. Disabling prefix caching disables these entries. This shared mode cannot authenticate a user. For separate trust domains use authorized scopes or separate processes.

Both count and generation clear pending template strings on error. A final disconnect check follows slot staging. Scoped requests release live state after publication.

## 1.6 — [request boundaries and deadlines](SERVICE_RECOVERY.md)

Send one decimal Content-Length or a single chunked transfer coding for a request body. Duplicate lengths, conflicting framing, overflow and incomplete chunk endings are invalid. Finish the last chunk and trailer section with CRLF. Existing limits, queue policy and authentication still apply.

Recognition checks cancellation around PCM conversion and before serializing results. Native text clears partial work on cancellation or failure. Detection depends on the transport and polling points. A running driver call cannot be interrupted by these checks. [FlashHead](FLASHHEAD.md) has explicit portable inputs for local runs.

## Owner acceptance

Compare cached output with a fresh deterministic run, then alternate sessions, inject a failed restore and cancel during prefill. Verify the next independent request and its cache, sampling sequence and memory. Compare valid fixed-length and chunked requests, malformed framing, and disconnects during speech processing. Exercise CPU, GPU and fallback separately before expanding supported scopes. Continuous batching, device-wide recovery and equivalent checkpoint support across families remain open.
