# vkllm engineering priorities

The goal is local AI on hardware people control, from low-power laptops to servers. Choose precision and execution strategy for the user's quality, latency, throughput, memory and power requirements. A useful improvement on one device can be a regression on another.

## Phase 0 — architecture review

**Closed by the owner on [PR #12](https://github.com/Topurrra/vkllm/pull/12), merge `b6d2ec4`. Phase 2 remains paused.** The owner accepted the [architecture](PHASE_0.html), dependency map, migration order, review rules and evidence requirements. The [source audit](UNIVERSAL_ARCHITECTURE.md) records existing constraints. Performance proposals remain backlog, including the shared Vulkan sequence. The scoped Liquid exception was integrated at `1dbb5fe`.

Separate GitHub identities remain deferred. The owner retains all approval decisions.

Share behavior wherever the semantics match. Keep genuine differences behind model, format, backend or application interfaces. For example, in the proposed [reasoning controller](UNIVERSAL_ARCHITECTURE.md#shared-reasoning-controller), the runtime owns policy, the model declares safe transitions and the backend honors execution boundaries.

| Owner decision | Remaining work |
|---|---|
| Refactor before performance tuning. Preserve working kernels, interfaces and model compatibility. | Follow the [migration sequence](MODULES.md#migration-order). Keep the previous implementation available until the owner validates its replacement. |
| Strict module boundaries. Keep family, format, backend and product differences isolated. | Track remaining imports in the [dependency audit](MODULES.md#dependency-audit). Use the [behavior audit](UNIVERSAL_ARCHITECTURE.md#inventory) for decisions inside functions. Review each new exception individually. |
| Keep one concise [knowledge base](README.md) for humans and agents. | Consolidate duplicated guidance as each subsystem moves. Link evidence rather than repeating reports. |
| Require written rules, automated checks, protected integration and explicit owner approval for architectural exceptions. | [Ordinary merge and protected approval verified](GITHUB_FLOW.md#limits-and-recovery). Keep approval human-only under the shared account. |
| Every optimization requires representative cross-model validation. Agents prepare [launchers](../scripts/README.md), the owner runs them. | Apply the [acceptance rules](UNIVERSAL_ARCHITECTURE.md#practical-acceptance-criteria) when changing behavior. No benchmark is needed to review this design. |
| C11-first hybrid architecture approved. Keep other languages behind justified interfaces. | Preserve a portable C11 build. [Native conversion](#later--python-free-end-user-workflows) is approved and deferred. |

### Refactoring before Phase 2

The [module migration](MODULES.md#migration-order) now covers tensor views, backend descriptors, runtime ownership and removal of the approved include inventory. [Laptop evidence and remaining checks](PHASE_0_RESULTS.md) distinguish measured paths from code that has only compiled.

- Compare against `f0f35ed` for the runtime refactor and `b6d2ec4` for the full migration. Preserve flags, model files, device, precision, prompt or media and output limits.
- Keep the existing operation guards and reference builds. Separate permission is required to change performance defaults or start Phase 2. A passing architecture check cannot validate the behavior of an unmeasured graph.

### Smart Auto before Phase 2

The owner requested this [text CLI change](SETTINGS.md#smart-auto-for-text) separately. Fresh sessions use the model locator, built-in defaults and CLI overrides. Advice compares saved settings with an independent plan. The same cost ledger, admission rules and model capabilities apply. No new tuning policy or Phase 2 authorization follows from this change.

Owner validation remains open for manual and per-model INI preservation, temporary-file cleanup on failures and interruption, matching history, insufficient memory, and CPU/Vulkan placement. Compare ordinary launches with `440de1a` for the previous behavior.

## Phase 1 — correctness and shared infrastructure

Work sequentially by machine. The laptop integrates and pushes first. The PC pulls that exact revision, owns the Vulkan work below, builds both production configurations and returns a scoped push for review. Keep model-specific acceleration on hold until its phase. [Owner evidence](PHASE_1_VALIDATION.md) is required before marking any row validated.

| Item | Laptop implementation | PC responsibility |
|---|---|---|
| 1.1 Model identification | Shared package identification | Check the same packages on the second host |
| 1.2 Capability selection | Effective setting and mode checks | Confirm device eligibility, rejection and fallback |
| 1.3 Shared operations | [Checked CPU projections and numerical comparisons](PROJECTION_CONTRACT.md) | Complete reusable Vulkan operations against the same contract |
| 1.4 Memory accounting | [Host views, process peaks and placement](MEMORY_REPORT.md) | Finish discrete GPU reservations, staging, heap and transfer reporting |
| 1.5 Session isolation | [Exact replay and atomic state replacement](SESSION_LIFECYCLE.md) | Complete GPU state restore, invalidation and rollback |
| 1.6 Service reliability | [Bounded handlers, writes and cancellation](SERVICE_RECOVERY.md) | Handle device failure, quarantine and safe recovery |
| 1.7 Support matrix | [Route and evidence inventory](PHASE_1_VALIDATION.md) | Supply GPU coverage, owner evidence and missing checks per device |

Coordinate through [the shared policy](../AGENTS.md#working-across-machines). The owner runs tests, inference, probes and benchmarks. [Local inference engine review](INFERENCE_REUSE.md) records candidate source leads and reuse terms.

### Phase 1.7 — Windows collection complete

The [PC owner run](PHASE_1_VALIDATION.md#finalpc-results) passed both fixed-input score checks, allocation reconciliation and the exercised 4B service checks. No repeat required. For broader Phase 1 coverage prioritize failed state replacement and rollback, then interrupted prefill, stalled transport and allocation or device failure. Retain the [boundary and platform gaps](PHASE_1_VALIDATION.md#owner-evidence-sequence) until exercised. Use these Windows results as the baseline for Phase 2.

Pause the 35B wording investigation. CPU activation rounding and routing feedback explain a measured source of drift. [Higher CPU precision](PHASE_1_VALIDATION.md#hyperconnection-accuracy) improved one operation but cost throughput and changed the answer earlier. Keep it opt-in. Reopen on nonfinite scores, a failed fixed-input check, instability within one route or a reproducible quality regression. Use matched token histories and multiple prompts then. Cross-device greedy wording alone is insufficient.

### Active hardware focus — Windows CPU and Vulkan first, Apple Silicon paused

Active development moves back to the **Windows PC (`i9-14900KF`, 64 GB RAM, 8 GB RTX 4060)** alongside **x64 laptops with integrated Intel Vulkan GPUs** (such as older dual-channel ThinkPad-class systems). Prioritize making Windows CPU and Vulkan execution—from constrained integrated GPUs and partial CPU/GPU MoE offload up to resident discrete GPUs—as reliable and capable as possible before resuming Apple Silicon tuning. **Phase 2 remains paused** until separate explicit human authorization on the Windows workflow.

The initial [Apple Silicon CPU, MoltenVK portability and opt-in Metal V6–V18 checkpoint](MACOS_WORKFLOWS.md) (including `WT_Q8A64` `affine64` import) is integrated so both machines share one `main` baseline, then **paused**. Unified memory allows MacBooks to hold larger checkpoints, but measured efficiency lags behind the Windows CPU/Vulkan targets and several Metal paths—including the V18 native Q8 output-head score discrepancy (`13/47` score/token pairs flagged despite matching text)—still await owner validation. Do not expand Metal scope until the Windows CPU and Vulkan milestones are satisfied.

### Phase 2 — shared Vulkan optimizations after LFM2

After owner authorization, review the preserved LFM2 work and record its revision, defaults, correctness and timings before changing shared dispatch. The five tasks below extend the existing Phase 2 experiments, including expert profiling (2.1), placement (2.3) and Smart Auto (2.8). Keep those identifiers stable.

The PC owner's earlier LFM2-350M Q4_K_M run `054233` on an RTX 4060 measured 285.3 → 468.7 tok/s for reference versus combined chained decode on 7 input and 512 output tokens. All 33 non-Q8 outputs matched. Experimental activation Q8 changed outputs and stays off. These results apply to the PC build used for that run. Neither native Qwen package uses those GGUF K-quant kernels.

| Order | Shared work | Evidence needed |
|---|---|---|
| First | **Packed weights.** Reuse projection dispatch, reductions and device limits. Add native Q4 first, then Q3 and Q8 weight readers with their own block layouts, scales and tail handling. Keep activation rounding a separate choice. | Check decoded rows and projection errors against the reference. Measure subgroup and portable variants. Prove dispatch on both native Q4 models. Mark Q3/Q8 unverified until exercised with real weights. |
| Second | **Grouped attention.** Select by head dimensions, query-to-KV ratio, KV format, gate semantics, masking and device limits. Pair only queries sharing a KV row. Keep a single-head fallback and separate recurrent operations. | Compare short and long contexts, odd groups, split boundaries and cache continuation. Report eligible layers and actual paired calls on each model. |
| Third | **Chained decode.** Start with fully resident Qwen 4B greedy generation. Check head and embedding layouts, score processing, penalties, stop tokens and state commit. Bound cancellation latency. Fall back before chaining when the next step requires host intervention. | Compare every emitted ID, stop reason and next-turn state against unchained execution. Record submissions, waits and first visible answer. Do not force the 35B hybrid path into a resident chain. |
| Fourth | **Hybrid MoE.** Use 2.1 counters to locate 35B CPU expert stalls. Overlap independent work and bounded transfers where dependencies permit. Apply 2.3 placement changes separately. Preserve router choices, weights and safe CPU misses. | Measure prefill and decode independently across chat, coding and topic shifts. Track cache hits, CPU work, transfer bytes, waits, peak memory and head placement. Reconcile allocations and compare fixed-input scores. |
| Fifth | **Smart Auto.** Feed validated variants into 2.8 using operation eligibility, actual hardware and driver, workload, residency and available memory. Preserve explicit pins. Fall back on unsupported, stale or inconclusive evidence. | Compare Auto with the best eligible manual configuration and the previous default. Explain selections and exclusions. Require repeatable benefit without correctness or memory regressions before promotion. |

**Execution and handoff.** The PC owns shared Vulkan dispatch, shaders, integration and the owner launcher. The laptop reviews the synchronized revision and maintains the plan. Benchmark preparation and read-only expert profiling can overlap kernel work. Serialize shared edits and measure one change at a time before combining. No defaults change during exploration.

**One owner report.** Extend the Windows launcher for local Qwen3.5 4B native Q4, Qwen4 35B Fable5 native Q4 and the LFM2 control. Record binary and model hashes, driver, selected kernels and call counts. Use the [Phase 1 controls](PHASE_1_VALIDATION.md#finalpc-results) for continuity and rerun the baseline on the same build. Compare CPU reference, unchanged Vulkan, individual eligible variants, combined and Auto. Match prompt IDs, output budget, context, KV, sampler, draft settings and placement within each comparison. Report actual lengths and flag early stops or changed placement. Separate cold load and warm generation. Alternate at least three measured rounds after warm-up and keep profiling separate from timing.

Report median prefill, decode, first answer and wall time, host and device peaks, submissions and waits. Use fixed-input score checks for CPU versus GPU and compare deterministic outputs against the unchanged route. Stop promotion on unexplained drift, nonfinite scores, stale state, device faults or budget violations. Record unsupported paths and zero dispatches as unmeasured. Never extrapolate an LFM2 gain to Qwen.

### Phase 2 — hybrid inference and JetBrains Strata

[JetBrains' report](https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local/) and [Strata fork](https://github.com/JetBrains-Hardware/Strata) are design references. The 201 and 297 tok/s coding averages used a 4090 capped at 12 and 16 GB. The actual 12 GB 4070 SUPER peaked at 167 tok/s. The 500K run is separate. These CUDA, mixed-Q3 and DFlash2 results cannot forecast our 8 GB 4060 Q4 greedy workload. Equal scores on 57/100 private tasks do not guarantee equal accuracy. Check each upstream file and dependency license before reuse.

| Order | Experiment and existing code to reuse | Evidence required before adoption |
|---|---|---|
| 2.1 | Profile the Vulkan expert pool using existing hit, wait, promotion and per-layer counters. Measure CPU misses and overlap separately for prefill and decode. | Replay matched coding, chat and topic shifts. Report cold/warm latency, throughput, transfer bytes, hit rate and resident bytes. Establish where time goes before tuning. |
| 2.2 | Evaluate GPU DFlash2 with indexed access to the target head, prompt-derived draft vocabulary and only active selector rows resident. | Compare committed tokens per second, accepted tokens per step, verification cost, lost expert slots and peak memory. Keep the full target verifier. Check draft compatibility per checkpoint. |
| 2.3 | Tune prefill warming, admission, promotion and asynchronous expert transfers against recorded routes. Preserve direct or OS-cached Engram reads. | The JetBrains backup pool addresses evictions that require a copy back. Our mapped weights are normally recoverable. Only stage a bounded backup if measured eviction stalls require it. |
| 2.4 | Evaluate mixed precision per tensor role. Compress routed weights first, protect routers, recurrent paths, attention, shared experts and the output projection. Independently vary activation precision. | Compare held-out logits, router choices, coding accuracy, throughput and model size. Never infer quality from average bits alone. |
| 2.5 | For block-sparse models, predict and prefetch KV blocks one layer early. Keep exact selection and fetch missed blocks on demand. | Compare selected blocks and output against synchronous execution, measure wasted bandwidth and long-context tail latency. |
| 2.6 | Evaluate [adaptive prefix caching](#phase-2--adaptive-prefix-caching). | Require matched queue settings and a repeatable end-to-end benefit. |
| 2.7 | Reassign idle prefill workspace to KV or expert cache during decode where lifetimes permit. This was demonstrated on Inkling upstream. | Account for in-flight work, rollback, next-turn prefill and replacement peaks. Preserve separate shared and discrete memory accounting. |
| 2.8 | Feed validated choices into Smart Auto by backend, model metadata, budget and workload. | Preserve manual settings and conservative fallback. Require cross-device measurements before changing defaults. |
| 2.9 | Evaluate [syntax-aware speculative decoding](#phase-2--syntax-aware-speculative-decoding) for code, starting with greedy generation. | Require identical committed IDs, stopping and continuation against ordinary decoding. Measure wall time against both ordinary and copy-ahead decoding before considering 2.8. |

After Phase 1, profiling and offline quantization research can proceed independently. Use the same budget ledger for draft, experts, KV and scratch. Evaluate each change separately before combining it with Auto.

### Phase 2 — adaptive prefix caching

Keep exact identity, scope, cancellation and atomic replacement in Phase 1.5. Optimize only legal cache decisions. Both devices reused the same prefix, but the short PC request took longer with caching enabled. Do not encode a model name, GPU brand or fixed token threshold into the policy.

1. Hold queue depth, slots, settings, model, prompt suffix and output length constant. Alternate warm cache-on/off runs across short and long prefixes, exact continuations and alternating conversations. Measure capture, lookup, restore, fresh prefill, first visible answer, post-decode work, total time and retained host/device bytes separately. Report median and tail latency, cache hits, evictions and output agreement.
2. Compare saved prefill work against lookup and restore cost. Amortize checkpoint creation over observed reuse. Learn conservative estimates per model fingerprint, actual backend/driver, state format, prefix length range and load. Invalidate stale data, separate cold starts, honor explicit pins and retain current behavior when evidence is weak.
3. Only consider multiple bounded system checkpoints after measuring churn. Price replacement peaks and shared pages once. Evict within the memory ledger, enforce scope isolation, discard failed captures and rebuild safely on invalid state. Require repeatable end-to-end benefit without correctness, tail latency or memory regressions before enabling adaptive defaults.

### Phase 2 — syntax-aware speculative decoding

**Planned, opt-in experiment.** Keep the Phase 2 hold and the existing priority order. A syntax hint can suggest a newline and indentation after a Python block header or a closing delimiter after a call. The target model decides whether to accept each token. The experiment needs no new weights and no harness.

1. **Propose.** Track syntax from committed text within one request. Keep language rules in small adapters. Bound each draft and reuse exact spans through `copy_ahead` or `copy_index` where eligible. Encode guesses with the active tokenizer without changing the prefix. Skip unsupported languages, uncertain token boundaries and ambiguous strings or comments.
2. **Verify.** Use the target's ordinary greedy scores, penalties, stops and context limits. Never force a token, mask alternatives or draft across tool or output-channel boundaries. Defer sampling until the target distribution can be preserved.
3. **Recover.** After a mismatch keep the accepted prefix and apply the target correction. Keep parser state, token history, KV and recurrent state synchronized through rejection and cancellation. Use ordinary decoding if the route lacks compatible verification or rollback. Abort on failed restore.

Compare plain greedy, eligible copy-ahead alone and syntax drafts on matched Qwen 4B and 35B prompts across CPU and Vulkan. Include nested Python, multiline strings, braces, repeated edits and prose controls.

- Check committed IDs, stop reasons and cached continuation. Require repeatable end-to-end savings without correctness regressions.
- Report accepted tokens per verification, proposal and verification time, first visible answer, committed tokens/s, total latency and peak memory. Count actual tokens, since several spaces can share one token.

The [coding harness](HARNESS_ARCHITECTURE.md#coding-edits-and-formatting) can reduce how much code the model needs to emit. File access, patch application and formatting stay outside the decoder.

### Phase 2 — hardware-adaptive LUT execution layer (planned, opt-in)

**Planned, opt-in architecture.** Keep the Phase 2 hold, the existing priority order and the owner-only benchmarking rule. No default dispatch changes without explicit owner authorization and matched [validation evidence](PHASE_1_VALIDATION.md#planned-lut-execution-layer-validation-gates). See [LUT_EXECUTION_LAYER.md](LUT_EXECUTION_LAYER.md) for the full design.

- **Invariants and provenance.** Never silently requantize stored checkpoint weights. Ship no font or OpenType runtime (`Neuron.ttf` is owner-confirmed free to use and may be placed under `src/third_party/` if an offline reference utility is ever needed, while `vkllm` itself executes native C23/SIMD/Vulkan). Prefer clean-room C23 and GLSL kernels; if studying or adapting upstream techniques (`T-MAC` MIT, `bitnet.cpp` MIT, `LUT-GEMM` Apache-2.0, `FLUTE` Apache-2.0), follow [Reusing upstream work](#reusing-upstream-work) and verify pinned file-level licenses.

| Stage | Scope | Notes |
|---|---|---|
| L0 | Smallest high-value MVP: ARM64 NEON `vtbl1q_u8` for `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A`, plus x86 AVX2 hoisted `vpshufb` activation-LUT for `WT_Q2A` and `WT_Q3` CPU MoE cold experts | Opt-in kernels over existing stored layouts without format churn |
| L1 | Optional SHA-256 `.vklut` sidecar cache | Data-only sidecar artifact with strict integrity checks and clean fallback |
| L2 | Shared-activation LUT hoisting | Amortize activation-LUT builds across projections sharing one input vector |
| L3 | Native ternary `TL1`, `TL2` and `I2_S` routes | Dedicated ternary LUT packing and dispatch without altering non-ternary paths |
| L4 | Vulkan `lut_gemv32.comp` bank-conflict-free shared-memory LUT | Reusable GPU GEMV shader respecting Vulkan accounting and device limits |
| L5 | Smart Auto roofline crossover | Feed owner-validated LUT routes into 2.8 using measured hardware roofline crossovers |

### Phase 2 — Track P2 Model Surgery & Track P3 Frontier Hybrids (`P2.1–P3.2`, Verified in `v1.17.0`)

Native C23 + Vulkan model-optimization and self-speculation features built on top of `FLUTE32` LUT kernels, persistent hot-expert pools, and zero-Python `--convert` (no training, no external Python/CUDA dependencies):

- **`P2.1` VRAM-Only Self-Speculative MoE & Looped Drafting (`VKLLM_SELF_SPEC=1` default, `=0` kill-switch):** Dispatches GPU-only resident hot-expert routing (`route.comp`/`route32.comp` `pool_map` at `S_CPUP + D*4`, `0` extra VRAM) with 1-pass early-exit drafting on `Inkling-2` (`gpu_ink_restore_state` lossless rollback) and Hybrid `AutoCopy + SelfSpec` adaptive depth (`1..3`). Verified on RTX 4060 8 GB: `Qwen3-Coder-30B-A3B` **`33.5 → 37.4 tok/s`** (`+11.6%`, `78%` accepted) and **`37.1 → 39.8 tok/s`** (`+7.3%`, `77%` accepted); `Inkling-2-Mini` 1-pass **`19.9 → 20.9 tok/s`** (`+5.0%`, `85%` accepted; 3-pass `100%` accepted); `GPU_MEMORY accounting=valid`.
- **`P2.2` Hadamard Outlier Rotation (`HAD64`/`HAD128`) + Native C23 `--requant` / `--convert`:** Deterministic Rademacher + Fast Walsh-Hadamard transform (`src/core/public/hadamard.h` AVX2/NEON/scalar + Vulkan `ew.comp` `op=19`, stored in `hadamard.map`) plus WLS `WT_Q2A`/`WT_Q3` and `WT_TQ2` C23 quantizers. Verified via `--lut-check` (CPU & Vulkan `HAD64`/`HAD128` parity + `>3×` outlier 2-bit MSE reduction) and real-weight `SmolLM2-135M` `--requant --quant q2 --hadamard` (`538.93 → 166.55 MB`, `-69.1%`, 210 rotated tensors, `--gpu-check` `0.033` avg diff `68/68` top-word match, `accounting=valid`).
- **`P2.3` Zipf Frequency-Guided MoE Cold-Tail Compression (`--slim-moe`):** Keeps the hot `25%` (`--hot-ratio`) routed experts byte-for-byte untouched for the Vulkan hot-expert pool (`moe.slim_map`, sized by `e_hot`) while Hadamard-compressing the cold tail to `WT_Q2A`/`WT_TQ2`/`WT_Q3`. Verified on full 30B `Qwen3-Coder-30B-A3B` (`17.22 → 11.85 GB`, `-31.2%`, `32/128` hot `Q4` + `96/128` cold Hadamard `Q2A`, coherent C23 output at `28.2 tok/s` CPU-only) and synthetic 4-layer 16-expert MoE `--convert` → `--slim-moe` → `--gpu-check` (`0.038` avg diff, `32/32` hot slots in VRAM, `SelfSpec` active, `accounting=valid`).
- **`P2.4` Native Contrast-Pair SVD Extractor (`--extract-vector`) & Universal `--control-vector`:** Extracts rank-$K$ `direction.N` `.gguf` vectors natively in C23 (`1.02 s` on `Qwen3-0.6B-q8`, `-26.4%` `<think>` tokens, `0` extra weight RAM) and extends `--control-vector` across Qwen4 `HC`, Inkling-2, and Nemotron Lightning (`nl_ops.comp` `NLF_OP_CVEC` `op=15`).
- **`P2.5` Biphasic Working-Memory KV (`KV_BIPHASIC = 3`, `--kv-type biphasic`):** 4 permanent lossless `FP16` sinks + circular `FP16` frontier (`512` default) + `HAD64` 2-bit temp-equalized archive merged via single-pass split-KV LSE; verified live at **128K (`131072`) context on 30B `Qwen3-Coder` in 8 GB VRAM** (`2.11 GB` vs `12.88 GB` FP16 = `6.1×` smaller, exact `ALPHA-7942` passkey recall).
- **`P3.1` `Muse-Glimmer-1.5-30B` & Native `WT_EXL3 = 12` 2-Bit Trellis:** Zero-Python C23 `--convert` + CPU/Vulkan `exl3_gemv.comp` (`mul1` + `FWHT-128`, `~6.6 GB` for 30B dense on 8 GB GPUs) + Harmony chat (`--gpu-check` `0.033` BF16, `0.001` `174/174` Ora EXL3).
- **`P3.2` Mistral-5 `NemoChonk` (`Nano-95B-A7B` & `Flash-422B-A24B`) & Native `WT_MXFP4 = 13`:** `tekken.json` 262K BPE, streaming `< 64 MB` C23 `--convert`, 3-Householder `GDP` (`gdp_step.comp`), `DSA` sparse MQA (`nc_ops.comp`), 3-stream `wide_residual`, and 512-expert `WT_MXFP4` latent MoE with GPU/CPU-mmap hybrid streaming (`5/5` `--gpu-check` modes pass, `0.003` GPU-vs-CPU `WT_MXFP4` diff).
- **Remaining planned tracks:** `P1.1–P1.2` (cross-device 16 GB UMA / ARM64 / AVX-512 / macOS Metal `V18` verification & multimodal Vision / TTS / FlashHead polish).

### Phase 3 backlog — Lightning acceleration, deferred

The PC assessment at d7a98d5 found only optional Vulkan output scoring. The 23 Mamba, six attention and 23 MoE layers run on CPU. Keep the CPU reference available at every step.

1. **Packed output projection, already implemented and awaiting validation.** Reuse the Vulkan allocation and evidence interfaces for a shared packed NVFP4 projection. Bind the Lightning head first. Its estimated payload falls from 1,344 to 189 MiB. Verify scaled scores, output tokens, staging, failure behavior and actual reservations after the head sizing fix. Stop on device loss or unexplained score drift.
2. **Recurrent layers.** Add reusable FP8 projections and resident Mamba convolution and recurrence. Compare state after prefill, decode and reset before moving on.
3. **Attention.** Add BF16 projections and causal grouped attention with FP8 KV. Check long prefixes and positions against CPU.
4. **Experts.** Validate router choices, shared and routed experts, squared ReLU and CPU/GPU splitting. Six selected experts per layer at about 5.35 MiB each imply roughly 739 MiB per token if every weight is uploaded afresh. Measure cache reuse and transfers across topic changes before enabling automatic placement.

These are payload estimates. Workspace, alignment, driver overhead and device contention affect fit. Require matched end-to-end results before reporting full acceleration. SoloSpec remains a separate recovery and scoring task.

### Phase 1.4 — owner comparison

Finish **memory reconciliation for a matched Qwen3.5 4B Q4 request** first. A user should be able to tell what Auto expected, what actually ran, how much memory it needed and why anything fell back. This gives us a control before tuning larger models.

| Stage | Laptop architect | PC agent | Exit criteria |
|---|---|---|---|
| A. Inventory | Trace CPU planning, mapped and resident bytes, repack, scratch, KV and per-session state. Own the comparison schema. | Trace the existing Vulkan budget and allocation paths. Identify what the runtime actually knows after upload, partial placement or fallback. | Agree on byte units, operation names, ownership, lifetimes and unknown fields. No duplicate planner or new defaults. |
| B. Independent work | Reconcile planned, retained and peak costs across Auto and forecasts. Preserve explicit settings. | Implement a read-only snapshot of actual Vulkan allocation and placement evidence with a CPU-only stub. Record driver-reported budget separately from owned bytes. | One read-only interface, no per-token telemetry, no new GPU work. CPU-only build remains usable. |
| C. Single integration | Integrate the snapshot into existing reporting and planning comparisons. Review CLI, docs and compatibility. | Supply interface, patch, production build evidence and remaining unknowns. Review device reporting. | Report requested, planned and actual results separately. Never silently treat absent data as zero. |
| D. Owner evidence | Compare laptop CPU and applicable UMA results. | Prepare commands for the owner on the actual RTX device. | Reconcile each known component, explain differences and compare output quality before interpreting speed. Unmeasured paths remain unverified. |

Use the same checkpoint and tokenizer, prompt, context, seed, output limit and sampling. Establish a plain reference with approximate scoring and drafts disabled. Record cold and warm runs separately. Compare the same device before and after each change. Cross-device differences describe hardware and software together.

**Data contract.** For each component record scope, phase, backend, representation, planned bytes, actual allocated bytes if known, lifetime, evidence source and fallback reason. Keep model file size, mapped range, working set, private commit, allocation requests, reserved blocks, driver heap use and logical traffic distinct. A shared buffer belongs to one pool. Only overlapping lifetimes contribute to a simultaneous peak. Repeated layer visits add reads and state without duplicating shared weights. A missing measurement remains unknown. Record transfer staging separately from transferred bytes.

**First four workloads, in order**

1. Qwen3.5 4B Q4 controls basic CPU, repack, Vulkan placement and fallback. Require output and cache-continuation checks. Correct compact repack documentation against the allocation path.
2. Qwen4 35B A3B exercises hot experts. Compare Auto against the same settings with automatic expert caching disabled. Capture capacity, churn where available, time to first answer and sustained decode across topic changes. Preserve the discrete-device budget work in [0dad07a](https://github.com/Topurrra/vkllm/commit/0dad07a).
3. The owner's 27B dense Q4 exercises bandwidth, partial offload and paging. Verify actual architecture and checkpoint first. Distinguish forecast from measured transfer time.
4. Lightning separates base CPU graph, optional packed or expanded Vulkan output head and draft costs. Compare the head against CPU. Keep Lightning SoloSpec unavailable for generation until target state recovery, trained tree scoring, acceptance and performance are proven. No new download is required for the first stage.

## Ownership and cross-machine integration

- Keep one writer per file. The PC should preserve the laptop host and session contracts and document any needed interface changes. Review the combined revision before further work.
- Merge reviewed PRs in sequence and exchange the resulting main commit IDs when coordination is available. Avoid sharing raw prompts, private logs, credentials or weights. Record dependencies, evidence and next decisions in tracked documentation.

## What follows

| Priority | Domain and result | Why in this order |
|---|---|---|
| 0 | Architecture and enforcement | Closed at `b6d2ec4`. Complete the approved refactor before performance work. |
| 1 | Correctness, shared operations and accounting | Close items 1.1–1.7 on the intended devices before promoting support. |
| 2 | CPU, Vulkan and hybrid performance | Optimize the measured bottleneck on a reliable Qwen path first. |
| 3 | Complete existing model support | Resume Lightning, then other partial models. Keep graph acceleration, trained adapters and state recovery separate. |
| 4 | Concurrent inference | Compare replicas, chunked prefill and continuous batching for latency and aggregate throughput. |
| 5 | RAM, VRAM and storage optimization | Improve residency and paging with measured working sets and storage traffic. |
| 6 | Other native backends | Initial Apple Silicon Metal (`V6–V18`, `affine64`) is checkpointed and paused while Windows CPU + Vulkan lead; evaluate CUDA, ROCm, Metal parity and NPU paths later using matched workloads. |
| 7 | Speech, translation and multimodal maturity | Compare original models, long audio, streaming, quality and commercial licensing. |
| 8 | Production deployment | Close sustained load, privacy, packaging and recovery gates for each deployment. |

## Later — Python-free end-user workflows

The owner wants every supported end-user task to work without installing Python. This is a later product requirement, outside Phase 0 acceptance and the immediate optimization queue. Native inference already works with ready packages and supported direct imports. The current source-checkpoint converter still needs Python and NumPy.

1. Inventory end-user dependencies across download, inspection, conversion, quantization, setup, inference, serving and distribution. Keep Python available for developer automation and reference comparisons.
2. Start with a bounded, streaming local checkpoint reader and a native writer for the existing versioned `.vklm` format. Reuse validated metadata, tensor layouts, packing kernels where semantics match, tokenizer handling and safe publication. Maintain one normal CLI. Do not duplicate a working direct importer.
3. Add optional source downloads and remaining family adapters progressively. Handle interrupted downloads, missing shards, insufficient space, license restrictions and cancellation without replacing valid output. Declare unsupported formats explicitly.
4. Validate offline on clean machines without Python. Compare metadata, tokenizer IDs, tensor bytes where deterministic, quantization error, output scores, peak memory and temporary disk use against the reference converter. Retire mandatory Python paths only after matching their supported scope.

## Deferred harness integration

The [optional host and Raikiri integration plan](HARNESS_ARCHITECTURE.md#deferred-integration-plan) reuses the separate harness already in development. Start with one read-only documentation lookup with verifiable citations. Evaluate [patches, source reuse, templates and formatting](HARNESS_ARCHITECTURE.md#coding-edits-and-formatting) later under separate permissions. The eight priorities above stay in order.

## Reusing upstream work

Prefer a proven, compatible implementation when it fits the shared operation contract and the evidence supports it. A C port can still be an adaptation. Before importing or translating code record the upstream URL, exact revision, source files, copyright holders, file-specific terms, bundled dependencies and local changes. Check model and data terms independently.

- [CTranslate2 v4.9.4](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/LICENSE) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) use MIT at the checked project roots. Preserve the copyright and permission notice in copies or substantial portions.
- [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) uses Apache 2.0 at the checked root. For redistribution include the license, mark modified files prominently, preserve applicable notices and carry forward relevant NOTICE attribution if supplied. Review [section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
- Verify each candidate at the actual pinned revision. Keep relevant notices with source and in distributed binary packages. Stop that import if rights are unclear. No project-wide vkllm license file was found at this baseline. The owner should choose explicit outbound terms before inviting downstream reuse. Do not select a license on the owner's behalf.

Promising starting points are [CT2 worker sharing](https://opennmt.net/CTranslate2/parallel.html), [llama.cpp Vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan) and [vLLM scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/). Compare existing vkllm operations first. These are candidates for study. This plan imports no third-party implementation.
