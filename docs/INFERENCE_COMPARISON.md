# Inference engines worth studying for vkllm

Static comparison of the seven sibling checkouts under `AI/Inference/` against the Wave 6 implementation. Paths beginning with a project name are relative to that folder. The source locations below identify the algorithms reviewed. No external code has been imported. The recommendations fit existing roadmap tasks and do not release work.

## Decision

Start with the cost of **one committed token**. On short Qwen3.5 CPU requests, investigate speculative verification, recurrent-state copying and vocabulary scoring. On long chats, focus on the cost of getting the correct history into the next forward pass. On large MoE models, budget expert weights, auxiliary tables and conversation state together.

The owner's 256-token greedy run took 33.212 seconds to decode with MTP and repack, 52.914 without MTP, and 37.544 without repack. The best run averaged 129.7 ms per output token. Getting to 10 tok/s would require saving 7.612 seconds, about 23% of decode time. All three runs used Wave 6. They establish no old-versus-new speedup.

The 73% layer bucket includes prompt work. It does not isolate matrix math, recurrent updates, snapshots or attention. Draft scoring took about 4.20 seconds across 199 calls. Even eliminating that entire cost with every other cost and accepted token unchanged would give only about 8.8 tok/s. Prioritize the layer path too.

## Two issues worth fixing before optimization

1. **Rejected tokens can change future draft scoring.** Ordinary [speculative verification](../src/main.c#L1210) passes the known token and every guess to [forward_mm_impl](../src/model.c#L2747). It calls [draft_note](../src/model.c#L1549) before acceptance. [Rollback](../src/model.c#L1749) rewinds position and recurrent state but leaves the rare-token list, seen bits and counts. This can skew the fraction that triggers [full draft vocabulary screening](../src/model.c#L1536) in either direction. It does not establish that the recorded run hit that fallback or that rejected text was emitted. Apply history updates once for the committed prefix, following [SoloSpec's commit path](../src/model.c#L1994). Audit termination, cancellation, cached continuation and all speculative callers before changing semantics. Count full versus restricted screenings and their reasons.
2. **A failed KV read can become valid-looking history.** [ssd_page_load](../src/model.c#L819) warns, clears K and V, then marks the failed page resident. KVMem's `kvmem/kvmem/src/host/spill_io.cpp:111–198` propagates transfer errors. Require successful reads of both halves before publishing residency. On failure, stop the affected turn, invalidate unsafe state and suppress cache publication. Recover only from a trusted prefix. This affects optional SSD paging. The laptop benchmark did not use it.

## KVMem

### Compact recurrent verification records

**Best KVMem experiment for the 4B laptop.** The CUDA patch in `kvmem/backends/patches/llamacpp-kvmem.patch:469–483,828–899` records inputs to gated DeltaNet and reconstructs state for the kept prefix. It also handles convolution history. See `kvmem/docs/qwen35-dense-family.md` for supported geometry.

vkllm [copies the recurrent matrix](../src/model.c#L665) after each intermediate verification row. [The number of snapshots](../src/model.c#L2651) is T−1. For a 24-DeltaNet-layer model with 32 value heads and 128 × 128 FP32 state per head, one snapshot across layers is:

`24 × 32 × 128 × 128 × 4 = 48 MiB`

A known token plus two guesses gives **96 MiB of snapshot writes per ordinary three-row verification**. This is a shape-based calculation, conditional on the loaded header. It excludes reads, restore traffic, convolution and other scratch. Logical writes are not a measurement of DRAM traffic or peak allocation. Budget allocated capacity separately using [the per-layer allocation](../src/model.c#L3197).

For **4.11.3**, first compare a single anchor after the guaranteed row plus a compact record for later intermediate rows. For three rows, full acceptance keeps live state, zero accepted guesses restore the anchor, and one accepted guess restores the anchor and replays one update. Preserve normalization, gate and beta arithmetic, head mapping, convolution ring, positions and MTP pending rows. Never invert the decay. Keep the current path if replay costs more or changes results. Keep SoloSpec separate because it must sometimes restore the state before the first row.

One porting hazard is visible in the source. KVMem's CUDA patch at line 844 selects a key head with `head % key_heads`. [vkllm's CPU path](../src/model.c#L660) uses `h / (nv / nk)`. Preserve vkllm's head ordering and weight layout. Transplanting the index expression could pair a value head with the wrong key.

### Long context and low VRAM

- `kvmem/kvmem/include/kvmem/keep_bands.hpp:47` and `src/host/layerwise_selection.cpp:83` under the same library reserve the beginning and recent history before ranking older blocks. [vkllm already does this](../src/model.c#L786) with fixed bands and Quest bounds. Make the budget sensitive to context and memory pressure, and retain exact dense verification as the control. A different ranking algorithm is a quality experiment.
- `kvmem/kvmem/src/host/kvmem_store.cpp:782–874` distinguishes resident blocks from cold ones and manages position remapping. `kvmem/kvmem/include/kvmem/pinned_kv_tier.hpp` separates host slot ownership from actual device copies. For **4.13.1 / 4.18.1**, track logical position, physical slot, valid generation, dirty state and in-flight transfers independently. Begin with CPU page reuse and bounded prefetch. Add a Vulkan tier only after measuring transfer costs. Charge shared RAM once on integrated GPUs.
- Retaining complete KV on disk does not make attention over a subset exact. Preserve original positions and RoPE semantics. [Current Quest selection](../src/model.c#L1037) is single-row only. Sparse proposals with full verification need a way to recover any earlier approximate state, including DeltaNet. Running one dense step on a prefix already changed by sparse execution is insufficient.
- `kvmem/kvmem/include/kvmem/checkpoint_policy.hpp:26–47` separates root, input, anchor and endpoint roles. For **4.19.1**, share immutable pages, keep request tails private and checkpoint the matching recurrent state. A KV hit alone cannot restore a hybrid model.

## Lampas

Lampas partitions a large model into sequential GPU stages. Its [local equivalent in vkllm](../src/main.c#L1248) is the decision about how many guesses to verify per round. The distributed runtime would add little to a single-laptop installation.

| Source under `lampas/` | Transfer to vkllm |
|---|---|
| `docs/round.md:16–25`, `cli/src/pluralis/cli/placement/choice.py:8–13` | Use committed tokens divided by complete round time. Include transfers, synchronization, verification, rejection and drafting. For **4.9.3**, compare CPU, hybrid and discrete plans using actual payload sizes and measured transfer costs where available. Keep unknown costs visible. |
| `node/engine/src/pluralis/engine/state/pool.py:99–144` | Track the furthest write, current end and earliest safe rewind. Reject position gaps and stale rewinds before mutation. Overwrite rejected append-only KV tails where valid. vkllm already rewinds normal MTP positions. The larger opportunity is reducing [SoloSpec's occupied-state snapshots](../src/model.c#L1943). DeltaNet, convolution and other mutable state still need separate recovery. |
| `node/engine/src/pluralis/engine/sampling/address.py:3–31,108–110` | For future concurrent scheduling, give each request independent random draws addressed by seed, generation, position, branch, role and draw index. Keep [legacy seeded output](../src/main.c#L328) available. Version a changed sampling stream explicitly. |
| `node/engine/src/pluralis/engine/sampling/speculative.py:49–76` | Preserve the distinction between deterministic proposals and sampled proposals. A probabilistic drafter needs its actual proposal distribution for acceptance and residual sampling. Do not transplant that rule blindly into the current greedy MTP path. |

## Five other projects

| Project and evidence | What to take | Limits |
|---|---|---|
| **Loopy** · `loopy/crates/loopy-engine/src/speculative.rs:158–289,505–536,739–776` | **4.12.1**. Compare elapsed time per committed token to observed plain decode, pause losing strategies and periodically reconsider. Keep copy, MTP and plain statistics separate. | The inspected gate is in a Gemma engine path. Its constants do not calibrate Qwen or AVX2. Match model, device, context range and workload. Preserve manual settings. |
| **llama.cpp** · `llama.cpp/common/ngram-map.cpp:326–535`, `ggml/src/ggml-cpu/arch/x86/repack.cpp:178,1448,2026` | **4.12.2**. Index committed suffixes, confirm exact token matches, remember accepted lengths and bound the index per session. Compare activation packing and register use for **4.11.3**. | [copy_ahead](../src/model.c#L1681) already searches history. [dot_rp4](../src/kernels_x86_dot.h#L283) already dispatches constant widths 1–4. Inspect compiler spills at width 3 before rewriting. The benchmark reported just two copy steps. |
| **QEngine** · `QEngine/src/host_budget.h:2–15`, `ngram_rowcache.h:2–14`, `flash/ngram_ahead.h:1–12`, `kernels/head4r.cu:1–14` under its source directory | **4.9.3 / 4.13.2**. Budget required weights before optional caches. For Qwen4, deduplicate disk reads, cache actual [Engram rows](../src/model.c#L556) and prepare the next prompt chunk only when token windows match. Borrow deterministic tie and overflow rules for shortlist scoring. | Engram rows are model weights, distinct from token-copy drafting. No direct 4B gain. Exact rescoring inside a shortlist cannot guarantee the global winner. |
| **SoloSpec** · `SoloSpec/pytorch/solospec/rollout.py:83–113`, `litetree_replay.py:25–26,73–117` | Compare mask-aware parallel block drafting with vkllm's sequential adapter loop. Review adapter metadata and compatible model families first. | Parallel masked drafting and LiteTree require matching model support. The reference replay recomputes work and is unsuitable as a CPU speed baseline. |
| **OLMo3-MIRAS** · `olmo3-miras/memory/neural_memory.py:39–83` | Research only. Consider learned memory separately from exact prefix caching in **6.2**. | Gradient-based updates introduce learned, mutable model state. They cannot transparently extend ordinary Qwen context while preserving behavior. |

## Recommended order for the architects

1. Add low-overhead, optional counters for round width, committed output, full-vocabulary fallback, snapshot bytes, restore bytes and time by layer type. Keep prompt and decode totals separate. Correct the two failure modes above in separate changes.
2. In **4.9.3**, distinguish persistent allocation, peak scratch and per-round traffic. Report requested, admitted and observed usage separately. In parallel, inspect AVX2 width-three code generation without editing shared runtime files.
3. Compare the recurrent anchor experiment against current snapshots, then evaluate cost-aware drafting on real requests. Account for draft work scheduled at the end of the previous cycle. Turning MTP off must also avoid unnecessary draft scoring and preserve a valid restart state.
4. Prioritize long-context page movement for memory-constrained GPUs and Engram row caching for Qwen4 separately. Keep distributed serving and learned memory outside the core plan.

**Owner evidence needed** — compare the same model, configuration and answer length with the previous build. For speculative changes compare committed text and cached continuation after partial acceptance, full acceptance, rejection and cancellation. Record sustained speed and time to first visible answer. Evaluate 4K–16K history separately from the 277-token trace. Report page reads, hit rates, transfer bytes and peak resident memory for storage work. No runtime validation was performed for this comparison.
