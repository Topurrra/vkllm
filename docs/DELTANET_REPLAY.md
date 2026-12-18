# DeltaNet speculative recovery feasibility (4.11.3c)

**Decision: HOLD the replay prototype.** The latest owner record does not isolate enough removable recurrent-state copy time to justify a new rollback path. Keep the existing CPU MTP snapshots unchanged. This is a feasibility decision from the owner’s Wave 7 profile, not a measured comparison of the Wave 8/9 source or a runtime acceptance result.

## Evidence and limits

The latest comparable record in results.md is vkllm-dev-wave7.exe, Qwen3.8-27B Heretic Q4, CPU AVX2, four threads, Q8 KV, MTP on, strict 32,768 draft words, greedy generation, 21 prompt tokens and 256 committed tokens. It reports 179.391 seconds of decode.

- recurrent_restore: 858.927 ms over 33 CPU restores. This is the measured inclusive restore-stage time, roughly 0.479% of decode. It bounds the gross restore-time opportunity in that one run; it is not the net time a replacement would save.
- update_plus_snapshot_pool: 4,693.713 ms over 4,608 visits. It includes required recurrent update computation, so it is not removable snapshot-copy time and must not be presented as the opportunity.
- restored=4,982,833,152 bytes is one-way logical memcpy payload across the run. A memcpy entails nominal source reads plus destination writes, about 9,965,666,304 bytes of logical traffic. Neither number is measured DRAM traffic, residency or time.
- The MTP-off entry used another prompt and only 20 output tokens. It is not a matched control. The profile does not isolate save-only cost or explain the incremental copy cost by verification acceptance case.

The restore timer is an upper bound on the copy path’s present gross cost, not proof that the path is memory-bound. A replay update adds work. On this evidence even a perfect deletion of the entire restore stage could not save more than about 0.48% of decode before replay overhead. In fact the proposed scheme still needs a restore for the zero- and one-accepted-guess cases.

## Memory and work model

Let each CPU DeltaNet layer l have recurrent state

S_l = nv_l × dk_l × dv_l × sizeof(float)

and let S = Σ_l S_l over the participating CPU recurrent layers. This excludes GPU-owned layers, the convolution ring, allocator overhead and all unrelated KV/scratch state.

For a speculative call of T target rows, today’s allocated recurrent undo capacity is approximately

current_capacity = spec_cap × S.

For T=3, the current writer saves the state after the first and second rows, so the logical snapshot bytes written for the call are 2 × S. On an acceptance result that keeps fewer than all three rows, commit_verified restores one saved state, S bytes of copy payload. Exact allocation and visits depend on the effective spec_cap, CPU/GPU layer split and admitted request shape; do not substitute the example spec_cap or model dimensions without inspecting that run.

A candidate would retain one anchor after the guaranteed first row and capture enough post-projection inputs for one additional recurrent update. For a simple per-layer float representation, the projected-input component for a replay row is at least

C_l = (2 × nk_l × dk_l + nv_l × dv_l + 2 × nv_l) × sizeof(float)

for the Q/K/V and decay/gate inputs consumed by the linear recurrence. C = Σ_l C_l is an estimate, not a complete implementation layout or a validated byte count. It excludes alignment, bookkeeping, positions and any storage required to reproduce the convolution path exactly.

The headline candidate allocation is S + C, versus spec_cap × S, for a nominal saving of (spec_cap - 1) × S - C; actual peak usage must count overlapping buffers and lifetimes, not merely their logical payload. If the current undo buffer stays allocated for non-T=3 or fallback calls, retained capacity does not shrink: the pilot can add its capture buffer while only reducing traffic on its selected branch. Per T=3 call it writes one anchor (S) plus the captured replay row (C) rather than two recurrent snapshots (2 × S). The zero-accepted case still copies the anchor back (S); the one-accepted case copies the anchor (S) and replays one recurrence update; full acceptance leaves the live state and does not restore. Thus the idea principally trades snapshot memory/write traffic for input-capture storage and, for one acceptance, extra update work. It does not eliminate all restore reads/writes.

This first-order model deliberately does not price the convolution ring. L->conv_ring is separate recurrent history indexed by token position. Any future implementation must preserve the ring contents and position for the selected prefix, as well as state, pending rows and cached continuation. It cannot assume that restoring S alone restores a valid model prefix.

## Acceptance branches and invariants if revisited

For an exact T=3 CPU MTP candidate, where the first target row is guaranteed:

1. **Two guesses accepted (keep=3)**: keep the already-computed live state and matching convolution history. No recurrent restore or replay.
2. **Zero guesses accepted (keep=1)**: restore the anchor after row zero and restore the corresponding convolution/history position; discard later rows.
3. **One guess accepted (keep=2)**: restore that same anchor, then apply exactly the saved second-row recurrence update once, producing the post-row-one state. Restore/reconstruct its matching convolution history and position.

The replay must consume the exact already-projected values that fed the original update, retain existing head ordering and arithmetic (A, g, beta, Q/K normalization, gate/update order), and never attempt to invert decay. It must preserve cancellation, output-history publication, pending draft rows, accepted-prefix bookkeeping and CPU-only MTP eligibility. Unsupported row counts, GPU-owned state, DFlash, SoloSpec, partial failures, unavailable input capture or memory-allocation failure must stay on the existing fallback or fail safely without publishing a mixed prefix. Do not transfer this plan to SoloSpec’s pre-proposal restore: its anchor, history and rollback contract differ.

## Owner validation before any prototype

No runtime replay validation was authorized or performed for this study. Before reconsidering code, gather one same-build, same-model, same-prompt, same-ISA, same-thread and same-cache owner profile that isolates successful T=3 CPU MTP verification, copies/saves, restore branches and actual committed outputs. Compare repeatable snapshot-copy cost with separately timed recurrence update; report cache/power state and spread. The existing nested update_plus_snapshot_pool timer is insufficient.

If that evidence shows a material removable cost, prototype only behind a default-off selector and compare baseline versus candidate for all three accepted-prefix branches. Check final recurrent state, convolution ring/position, greedy output tokens, accepted prefixes, cancellation and cached continuation bitwise or against a justified exactness criterion, followed by matched elapsed time per committed token. Include allocation failure and unsupported-route fallback. Require a net gain after replay and capture costs before considering promotion.
