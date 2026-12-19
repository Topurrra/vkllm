# Inference implementation review for U4 and follow-up work

All 20 repositories in the local Inference collection were screened. Each row gives the directory name, local Git revision, root license signal and a place to inspect. This is a targeted source and documentation study. A README claim is a lead. It establishes neither parity nor a speedup for vkllm. No upstream implementation or model data was imported.

## What changes the plan now

1. **One source for memory estimates.** Magnitude separates a theoretical hardware limit from live headroom. Keep our Auto pricing as the single source for the pool requirement. Expose both normal placement and overlapping fallback instead of pricing the same buffers again for reporting. On Windows, observe process commit headroom independently of physical RAM. It must never increase the physical budget.
2. **Match categories before comparing totals.** llama.cpp breaks hybrid memory down by backend. For vkllm, the CPU attention indexes and sparse envelopes belong to KV capacity both when priced and when retained. Keep recurrent memory separate and count shared storage once. A mapped file, a prefetch, a resident page and a byte transferred are four different quantities.
3. **Prove cache value under changing demand.** QEngine and colibri suggest measuring the cost of mandatory host storage first, then whether each speculative read is useful. On the 35B control, compare identical topic shifts with cache off and Auto. Record additional transfers, avoided reads, hit rate, memory, first visible answer and sustained speed. Delay policy changes until the PC exposes actual allocations.
4. **Preserve state ownership.** PocketKV and 1CatRT point toward a single publisher for asynchronous state. An attention cache hit alone cannot restore a hybrid request. Match its recurrent state and generation, discard failed work and retain the current fallback until the owner verifies recovery.

## Local evidence

Paths are relative to each clone. Unless otherwise specified the license column refers to the root LICENSE file.

| Clone and revision | License signal | Evidence and application |
|---|---|---|
| 1CatRT 7672d11 | Apache-2.0 | `crates/onecat-kv/src/hicache_pool.rs` bounds a second host tier for KV and GDN snapshots. Evaluate joint eviction. A draft ring is safe only when that draft has a proven attention window. |
| AITemplate 707028f | Apache-2.0 | README and `python/aitemplate/backend/cuda/gemm_universal/group_gemm_rcr.py` suggest grouping compatible matrix work. Profile launch overhead first. CUDA code generation cannot directly replace Vulkan shaders. |
| Betelgeuse 14e996ab6 | MIT at root, Apache-2.0 for `tools/qsa-host/LICENSE.BasinKV` | README describes host-backed compressed attention history. Compare retained bytes, transfers and retrieval error. Check individual components before reuse. |
| colibri 3f367b9 | Apache-2.0 | `c/expert_ledger.h` tracks prediction usefulness by source and rank. Apply only if avoided demand reads justify prefetch. `c/serve_budget.h` distinguishes a generation ceiling from a required output length. |
| EvoInf-EvoEngine b74b613 | Apache-2.0 | `recipes/cross-backend-norm-rope-cast-parity.md` tracks operation order and casting in a Metal path. Diagnose the first divergent intermediate before accepting fused kernels. |
| kvmem 8796c95c | Apache-2.0 | `backends/patches/ninfer-layerwise-auto-budget.patch` and README describe a bounded device working set over host history. Budget attention working space separately from full history. |
| lampas 4fcaf69 | Apache-2.0 | README describes pipeline stages on remote GPUs. Study stage scheduling only after single-host isolation. Network transport, trust and latency are separate problems. |
| LiteRT-LM 493fa11e | Apache-2.0 | README and `runtime/proto/executor_metadata.proto` describe NPU executor defaults. Resolve explicit user settings before model recommendations. Keep backend capability checks independent. |
| llama.cpp 3c7ab9acc | MIT | `src/llama-memory-hybrid.cpp`, memory_breakdown, groups attention and recurrent costs by buffer type. Reconcile aliases before aggregation. |
| loopy 5600430 | MIT OR Apache-2.0, LICENSE-MIT and LICENSE-APACHE | README describes mapping and continuous batching. Compare `crates/loopy-engine/src/kv_cache.rs` after U5 ownership work. Workers require private mutable state. |
| magnitude a0edd4d31 | Apache-2.0 | `inference/engine/executor/src/planning/budget.rs` separates static and live assessment. `.changeset/fix-568-windows-asymmetric-uma-budget.md` describes asymmetric UMA and Windows commit pressure. A BIOS carve-out requires device evidence. |
| olmo3-miras d319ddd | No root grant verified | README and `memory/neural_memory.py` point to learned recurrent memory with test-time updates. Requires compatible training and state semantics. This is research, not a transparent cache replacement. |
| pascalpanda 5829643 | MIT | README compares CUDA and Vulkan prompt and decode performance on Pascal. Evaluate each phase independently on matched devices. GTX 1080 Ti results do not predict RTX 4060 performance. |
| Pocketkv b929754 | Apache-2.0 | `pocketkv/store/cache.hpp` gives the model thread publication ownership while readers fill slots. Preserve cancellation and short-read guarantees before parallelizing disk reads. |
| QEngine b6e103c | MIT | `src/host_budget.h` treats required host expert residency as a first charge before optional caches. Avoid reusing machine-specific percentages or bundled routing profiles. |
| qwen.v 17f0fa6 | No root grant verified | README separates GPU dense weights, CPU expert routing and SSD Engram. Compare placement boundaries on Qwen4. Treat as a design reference only. |
| SoloSpec da016f3 | MIT grant, MIT SPDX in drafter | `serving/nemotron_lightning/drafter.py` implements an eight-row proposal over a frozen prefix. Use as an SS4 numerical reference. Checkpoint licenses and pairing are independent. |
| tripi 94ce509 | Apache-2.0 | README and `csrc/tripi_pack_cache.c` point to heterogeneous placement and packed cache reuse. Price conversion, driver overhead and transfer cost for each operation. |
| Ult 46febdc | No root grant verified | `qwen4_moe/expert_cache.py` describes placement using frequency and async transfers. Evaluate topic shifts and pinned RAM costs. No direct translation without rights. |
| zml 39e3d568 | Apache-2.0 | README and `zml/core/platform.zig` point to compiler-backed platform selection. Borrow the distinction between operation requirements and backend eligibility without adding a mandatory compiler stack. |

## Reuse boundary

Seventeen clones have a permissive root signal. For the other three, no root license was verified. Treat them as reading material pending explicit rights. Check the exact file and revision, dependencies, assets, model license and applicable notices before copying or adapting anything. A language port does not remove obligations. See [reuse policy](ENGINEERING_PLAN.md#reusing-upstream-work).
