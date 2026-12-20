# Shared architecture and special cases

The [engineering plan](ENGINEERING_PLAN.md) defines the Phase 1 work, laptop and PC ownership, and evidence needed before promoting each capability.

**Item 1.1 identifies each package and 1.2 checks the requested mode.** The CLI, setup, profiles, advisor and pull validation use [the same package decision](../src/package_identity.c). It returns eligible roles and a reason. Only the full family reader can authorize execution. Active draft, SoloSpec and control-vector settings are checked after profile resolution and cleanup of stale Auto values. Rejections identify their setting origin. The matching loader still validates actual dimensions, identity and state support. Lightning's optional resident vocabulary head has its own capability, separate from transformer offload. The [shared projection contract](PROJECTION_CONTRACT.md) also applies to media and the CPU LoopRes router.

This is a source audit and migration proposal. For released or experimental features, use the [support matrix](../SUPPORTED_MODELS.md) and [settings reference](SETTINGS.md). The inventory covers model intake, tooling, planning, execution, serving and distribution. It records code paths and assumptions, without claiming device coverage, output parity or measured speed.

**One implementation wherever the meaning is the same.** A second checkpoint of a supported architecture should usually need only validated weights and metadata. A different architecture may need new graph wiring, a state implementation or an operation. A different PC should generally need only fresh device evidence and a local profile.

## Current integration and open work

See [the Phase 0 module map](MODULES.md) for current dependencies, language boundaries and migration order. This inventory describes behavior. The include audit covers direct source dependencies separately.

This table describes the source checkout after v1.9.0-rc.1. A successful build establishes compile and link coverage. Runtime acceptance still requires comparisons on the intended machines.

| Area | Available in source | Next evidence or implementation |
| --- | --- | --- |
| 1.1–1.2, package selection | The native and Python readers recognize package identities. CLI, setup, Auto, advisor and pull use a shared eligibility policy. | Exercise legacy and malformed files, conflicting pins and incompatible adapters. Preserve the final checks in the owning loader. |
| 1.3, projection operations | [Shared byte counts, results and reference comparisons](PROJECTION_CONTRACT.md) cover video, speech, Lightning and LoopRes. Cancellable CPU batches keep callbacks on the request thread. | Compare CPU and device results, cancellation and memory peaks. Keep packed and resident weights on their existing paths. |
| 1.4, accounting | [Auto memory reporting](MEMORY_REPORT.md) connects primary and fallback host pools, target and draft counters and distinct Vulkan contexts on classic text. Process counters cover other families. | Validate planned versus observed bytes and placement on CPU, integrated and discrete devices. |
| 1.5, state | [Session capabilities](SESSION_LIFECYCLE.md) gate reset, reuse, snapshot ownership and recovery. | Compare failed restores, sparse prefixes and alternating conversations against cold runs. |
| 1.6, service | Shared HTTP framing, recognition cancellation and explicit portable FlashHead inputs. | Check disconnects, queue limits and recovery across modalities. |
| 1.7, evidence | [Capability matrix](PHASE_1_VALIDATION.md) distinguishes source coverage and owner results. | Record device-specific validation and unresolved gates. |
| LR1–LR2, repeated layers | [Manual LR01 raw CPU route](LOOPRES.md) uses one mapped set of weights with state per visit. | Compare both passes and all nine mixtures with the reference. LR3 needs placement accounting. LR4 needs rollback for every visit. |
| SS1–SS3, speculation | Legacy CPU chain recovery and [Lightning offline validation](SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) are separate. The Lightning draft and replay reference is internal. | Compare committed and restored state with plain decoding. SS4 still needs carry extraction, the trained LiteTree scorer and branch traversal. Keep Lightning generation on the base path. |

**Phase 0 closed at `b6d2ec4`.** The [incremental refactor](MODULES.md#migration-order) is active. The [architecture](PHASE_0.html) defines the target. Phase 2 stays paused. Existing Phase 1 evidence and open checks remain in the validation matrix.

## Shared reasoning controller

**Phase 0 design proposal, no runtime change.** See [the request flow and token example](PHASE_0.html#reasoning). A single runtime policy should serve CLI and HTTP across ordinary, speculative and chained decoding. Keep one mutable controller per request. Bind protocol details to the validated template, tokenizer and generation mode. Do not select reasoning behavior by model name or GPU type.

### Existing behavior to reuse

- [Generation and output routing](../src/main.c) already track thinking markers, stop handling and a short repetition guard. The [settings reference](SETTINGS.md) documents `loop_guard`. A recognized marker alone does not establish that inserting it is safe.
- Liquid greedy chains already stop at selected boundaries. Review the [runtime grants](../src/runtime/dispatch.c), [Vulkan checks](../src/gpu_vk.c) and CLI stop rules before extending them. The operation contract should state exactly which boundaries can be detected or restored. Keep ordinary stepping available.
- On the owner's RTX 4060, both greedy routes for the same 19-token LFM3 prompt exhausted 4,096 output tokens without a visible answer. The sampled run ended at 1,330 tokens with flawed code. Sampling and presence penalty changed together. This motivates separate budget, delivery and quality checks. It establishes no universal sampling default.

### Proposed ownership and invariants

| Owner | Contract |
|---|---|
| CLI and server | Normalize request limits and pins identically. Explain unsupported explicit requests before generation. Keep the existing defaults until approved and verified. |
| Family adapter | Describe initial phase, natural transitions, legal forced exit sequence, maximum exit cost and incompatible modes. Recognition and forced closure are separate capabilities. Share protocols with identical semantics. No universal closing string. |
| Runtime | Count committed tokens once, track reasoning, transition and answer usage separately, and record first visible output. Treat repetition as a signal under the configured policy. Never silently retry or change sampling. Keep tool calls and direct answers distinct. |
| Backend | Bound the next submission by remaining work. Stop at markers or restore to a verified boundary. If a batch cannot do either, use ordinary stepping. Roll back counters, sampler and model state together. Quarantine unknown completion. |
| Evidence | Report natural versus policy-driven transition, limit or cancellation, visible answer status and token counts. Avoid logging hidden text. A valid tool proposal is separate from a text answer. |

For a request that explicitly enables a verified reserve, let `B` be usable output capacity after context and hard limits, `R` the requested answer allowance and `C` the maximum charged transition cost. Validate nonnegative inputs and check `R <= B` and `C <= B - R` before subtraction. Cap reasoning at `min(explicit reasoning limit if present, B - R - C)`. A natural transition releases unused capacity. Debit any forced transition through normal committed state, including every token of a multi-token sequence. Never exceed the original total. A reserve is capacity, not a promise of an answer.

If the request explicitly requires a reserve and the reasoning protocol cannot safely honor it, reject before execution. For ordinary requests with no recognized reasoning phase, leave generation alone. If a legal exit becomes unavailable mid-turn, stop with an explicit reason. End of sequence, cancellation, tool boundaries, hard limits and faults take precedence over a forced transition. Never reinterpret hidden output as an answer.

**Evidence required before adoption.** Compare the same inputs and settings across eligible model families, CLI and both chat APIs, CPU and Vulkan, ordinary steps and accelerated decoding. Cover natural exits, exact limits, disabled thinking, unsupported protocols, multi-token boundaries, false repetition signals, rejected drafts, cancellation, rollback, tool calls and follow-up history. Measure visible completion and task correctness separately. Hold sampling and penalty settings fixed when isolating the controller.

## Package identification

Use a build from this checkout. The earlier v1.9.0-rc.1 binary predates these commands. Native identification is a first-argument mode before INI loading, profiles, discovery, downloads and writes. Python X-ray requires NumPy. Both inspect at most 16 bytes in this mode.

```powershell
.\vkllm.exe --identify .\model.vklm
python .\tools\xray.py --identify .\model.vklm
```

The native report is plain text. X-ray prints JSON. Compare the version, family, route and status. Both return zero for a recognized prefix and nonzero for invalid, unsupported, missing or unreadable input. A 16-byte prefix alone can be recognized even if the directory is absent. A full reader must still reject a truncated file.

| Format | Intended mode | Offline limits |
| --- | --- | --- |
| VKLLM001 or QWEN4PC1 v1/v2 | Classic text or decision model, subject to the loader | X-ray and ceiling v1/v2. Requant requires v2. |
| VKLLM001 v3 | Dense pilot, manual CPU | X-ray `--dense-layout` only |
| VKLLM001 v4 or VKTXT001 v1 | Lightning (1) or DiffusionGemma (2) via `-m` | The text loader validates the full directory. Advisor requires native v4. Lightning `--solospec-check` requires the exact approved v4 base. |
| VKLLM001 v5 FH01/FH02 | `--animate` | Header only |
| VKLLM001 v5 AS01/AS02/GA01 | `--transcribe` | Header only |
| VKLLM001 v5 OV01 | `--synthesize` | Header only |
| VKLLM001 v6 LR01 | Recognized manual raw CPU route: `--loopres -m FILE --raw -p TEXT --gpu 0` | Manual execution only; no setup, profile, pull, advice or automatic selection. X-ray `--loopres-layout` can inspect the schedule and router directory. |
| GGUF | Local raw CPU, eligible v3 subset | X-ray has its own v2/v3 decoder. Engine admission still requires v3. |

The [native reader](../src/package_identity.c) and [offline reader](../tools/package_identity.py) use the same version and tag rules. Classic metadata rechecks the prefix on its own open handle. The shared capability decision keeps media out of text workflows, limits direct GGUF to local CPU raw mode, restricts the dense pilot to manual text execution, and prevents Lightning/DiffusionGemma text packages from pull. Legacy text remains available to its manual loader; planning still requires the supported native text plan. Text setup directs recognized media to the right mode without selecting a profile. The existing native, GGUF, text and v5 readers retain their own directory and payload checks. Legacy or incomplete exports with no identifying fields can still need a source audit.

## How to decide what to share

1. **Inspect the artifact.** Identify the container, version and family. Let its reader validate the full directory, tensor roles, encodings, dimensions and limits. Report unsupported, malformed and unavailable separately. Recognizing a file never authorizes execution.
2. **Describe the workload.** Declare the actual inputs, outputs, supported modes, operations, state, sidecars and cost information. A text token, a decision score and a frame have different meanings. Metadata is data. Only compiled, checked implementations can run.
3. **Resolve a plan.** Intersect requested behavior, model requirements, device operations, memory headroom and user choices. Show the selected path, reasons, unknowns and fallbacks. Reject a conflicting explicit request before downloads, writes or expensive allocations. Keep offline inspection offline.
4. **Run through shared operations.** Agree on shapes, layouts, storage and accumulation precision, alignment, aliasing, ownership, cancellation and failure behavior. Select kernels outside hot loops where possible. Keep fused code when its outputs meet the same contract.
5. **Report what happened.** Record actual placement, fallback, peak memory where observable, stage timings and units. Keep measured results separate from estimates and lower bounds. A throughput result belongs to a specific artifact, workload, build and device.

Use small C interfaces with real consumers. Existing formats, optimized kernels, CLI flags and profile precedence remain compatibility constraints. Avoid a mandatory graph interpreter, a shared mutable GPU workspace between independent jobs or a dependency on another inference runtime.

## Inventory

**Media pilot update.** The shared [v5 validator](../src/v5_tensors.c) now handles FH01, FH02, AS01, AS02, GA01 and OV01. [Projection tiling and checks](../src/tensor_projection.c), [PCM handling](../src/media_pcm.c) and [native HTTP service handling](../src/http_service.inc) each have video and speech consumers. Shared device admission still relies on the Q4 probe followed by operation-specific checks. The remaining cross-family work below stays open. The [Python wrapper](../tools/flashhead_server.py) is retained for compatibility comparisons.

[Native speech graphs](../src/speech_graph.c) share package checks, projection dispatch and cancellation. FastConformer and GigaAM share [RNN-T decoding](../src/speech_rnnt.h) with different tokenizer tables, conditioning and acoustic frontends. OmniVoice shares BPE, but its bidirectional attention, acoustic masks and learned waveform decoder require a separate graph. Auto language selection and reference-voice conditioning need additional models or graph stages. No listener infers those capabilities from a filename.

The first column describes existing code. The second describes proposed work. The last column explains when different implementations are justified. Source links point to representative sites. IDs identify review areas, not new runtime features.

### A. Model files and tools

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **A1** [Classic metadata](../src/model_meta.c#L156), [v3 pilot](../src/model.c#L6987), [v4 text](../src/text_pack.c#L54) and [v5 video](../src/fh_model.c#L121) have different readers. [Startup](../src/main.c#L6575) routes some modes before configuration. | One read-only identifier and validated description for all callers. Return required command and rejection reason even for a recognized, ineligible route. | Strict version-specific bounds, legacy readers and early isolated helper dispatch. FH01 has its own six-dimensional directory and pinned tensor schema. |
| **A2** [Converter](../tools/convert.py#L1816), [v4 writer](../tools/text_pack.py#L92) and [video writer](../tools/flashhead.py#L13) have distinct argument and packaging paths. | Share source selection, checked sizes, staging, publication and a versioned description of the bytes each reader expects. | Family tensor maps, source revisions, precision rules and checkpoint validation. Keep one `.vklm` extension. |
| **A3** [X-ray](../tools/xray.py), [requant](../tools/requant.py) and [ceiling](../tools/ceiling.py) now consult the shared Python reader. | Compare C and Python status on the same prefixes. Extend the operation table deliberately. | Inspection, rewriting and forecasting each need independent layout support. Keep unknown versions away from classic offsets. |
| **A4** [Direct GGUF](../src/model_meta.c#L343), [offline decoding](../tools/gguf_read.py) and [Inkling import](../tools/convert.py#L1727) accept different subsets. | Share a table of named formats, tensor roles, supported quantizations and per-operation restrictions. | Raw CPU Llama-3 and dense Qwen3 admission, tokenizer identity, split-file restrictions and conversion-only families. |

### B. Selection, settings and recommendations

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **B1** [Setup](../src/setup.c#L97) discovers candidates by extension. [Pull](../src/pull.c#L349) and [variant selection](../src/auto.c#L1376) use catalog names, quantization substrings and size tiers. On lower GPU tiers the priority changes below 40 GiB of reported RAM. | Use metadata for compatibility and cost before ranking local files. Label remote metadata provisional, revalidate the download and require a compatible draft. | Explicit file selection, offline previews and exact execution of the approved selection. No automatic download to discover capabilities. |
| **B2** [Classic option origins](../src/main.c#L190), [v4 pins](../src/main.c#L6416) and [profile checks](../src/model_profile.c#L231) follow different paths. FlashHead has a [standalone parser](../src/cli/video_cli.c). | Centralize option origin, applicability, conflict and explanation. Allow different modes to declare their own options. | Explicit zero, off and empty values, local overrides, stale-profile rejection and animation's isolation from text defaults. |
| **B3** [Legacy advice](../src/auto.c#L1024) uses a nominal Qwen4 model. A [guarded message](../src/auto.c#L1261) quotes one laptop and identifies a possible 4B by shape. [Model suggestions](../src/auto.c#L1341) are curated. | Move benchmark anecdotes to examples. Make missing-model advice conditional and keep catalogs separate from planning. | The laptop message sits in the legacy path. Current [validated local plans](../src/auto.c#L1271) use the checked planner. The anecdote is not a measured local recommendation. |
| **B4** [v4 startup](../src/main.c#L6416) has a single slot and context defaults of 16,384 for Lightning or 8,192 for DiffusionGemma. Battery mode, unknown availability or less than 8 GiB available selects 4,096. [Classic defaults](../src/main.c#L158) use a different baseline. | Plan around requested workload, available memory, power policy and validated capacity. Expose defaults as defaults. | Fixed canvas and context limits, user-selected settings and single-session constraints until state isolation exists. |

### C. Device choices, memory and estimates

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **C1** [Auto](../src/auto.c#L647), [v4 workspace estimates](../src/text_plan.c#L12), [offline advisor](../src/advisor.c#L65) and [video memory notes](FLASHHEAD.md#limits-and-next-work) cover different allocations. | Use one accounting vocabulary for mapped bytes, residency, retained state, scratch, simultaneous peaks, copies, driver uncertainty and shared memory. Supply costs from each workload. | A lower bound cannot prove fit. Count integrated memory once. Unknown available bytes differ from zero. |
| **C2** [VRAM tiers](../src/auto.c#L525) use 6/14/22 boundaries. [Vulkan](../src/gpu_vk.c#L808) uses device type as a shared-memory proxy. [Automatic resident expert placement](../src/gpu_vk.c#L1357) uses a 60% rule from an 8 GB RTX 4060. | Prefer observed heaps, memory types, current headroom, transfer costs and reserve. Retain conservative documented fallbacks where evidence is missing. | The 60% rule applies to a particular placement choice. It is not a universal cap. |
| **C3** [Cooperative matrix choices](../src/gpu_vk.c#L914), [expert row cutoff](../src/gpu_vk.c#L1852) and [attention tiling](../src/gpu_vk.c#L2422) include tuning from one RTX desktop. | Measure candidate crossovers by operation, shape, precision and device. Freeze the chosen placement for a run and invalidate evidence on relevant changes. | Required subgroup sizes, buffer limits and supported types. Switching devices mid-request can change rounding and subsequent tokens. |
| **C4** [GPU selection](../src/auto.c#L107) uses an isolated Q4 check. [Video admission](../src/runtime/video.c) also depends on decode admission for its F32 work. | Distinguish device identity, operation support, numerical checks and speed. Report which checks ran and which remain unknown. | Deadlines, checked live identity, CPU-only builds, explicit GPU requirements and safe automatic fallback. A Q4 result cannot certify attention or video. |
| **C5** [Native forecasts](../src/forecast_model.c#L258) model dense Qwen3.5/3.6 and Qwen4 MoE. [Trial runs](../src/main.c#L6039) gate on Qwen families. [Ranking](../src/auto_rank.c#L16) uses a short-request threshold for first answer time. | Share the evidence key and comparison logic. Add cost providers only when operation counts and traffic are known. | Passes/s, committed tokens/s, first visible answer, decisions/s, render seconds and playback fps are distinct. Unmeasured energy remains unknown. |

### D. Compute and model execution

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **D1** [Lightning output](../src/gpu_vk.c#L4383) and [shared operations](../src/gpu_ops.inc) use independent contexts with shared buffer, identity and fence retirement rules. [Video dispatch](../src/fh_model.c#L245) retains an alignment check and 262,144 multiply-accumulate threshold. | Reuse the checked projection contract for other consumers and measure the speed threshold per device and shape. | Lightning streams a persistent output layer. Video changes weights and tiles. Never use a stale upload or silently satisfy a required GPU request on CPU. |
| **D2** [Common CPU kernels](../src/kernels.c#L54), [Lightning](../src/nl_model.c#L92), [DiffusionGemma](../src/dg_math.c#L15) and [video](../src/fh_model.c#L245) handle several precisions. | Reuse conversion, dot, normalization and projection code only after comparing layouts, scale application, rounding and accumulation. | NVFP4 and FP8 scales, BF16 rules, mixed F16 storage, F32 reference behavior and optimized block kernels. Four bits alone never identifies a layout. |
| **D3** [Classic model flags](../src/model.c#L7151) combine Qwen, MiniCPM, Llama and Gemma differences. [Inkling](../src/model_inkling2.inc#L1) has a repeated graph and dedicated attention. | Describe layer roles, head layout, rotary rules, sharing, normalization and routing through checked family descriptors. Reuse matching attention and expert operations. | Loop visits, shared KV, sinks, gated projections, expert scoring, Engram and output transforms change model behavior. |
| **D4** [Lightning](../src/nemotron_lightning.c#L46), [DiffusionGemma](../src/diffusiongemma.c#L125) and [video](../src/fh_dit.c#L399) have different execution loops. | Share scratch ownership, bounded scheduling, cancellation, error reporting and individual numerical operations. | Recurrent history, text canvas denoising and motion-conditioned video denoising have different state, step schedules and outputs. |

### E. State, speculation and applications

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **E1** [Cache restore](../src/model.c#L5986), [truncation](../src/model.c#L6092) and [v4 sessions](../src/text_cli.c#L305) cover different state. | Declare supported operations for reset, snapshot, restore, commit, truncate and prefix reuse. Include state ownership, cost and failure cleanup. | KV, recurrent, convolution, sampler and pending draft state must all match. Abort on failed restoration and never publish damaged state. |
| **E2** [SoloSpec](../src/model.c#L4217), [acceptance](../src/model.c#L4814) and [draft selection](../src/main.c#L5116) vary by target and proposer. | Share proposal accounting, verification and commit only for compatible protocols. Require [adapter identity and recovery coverage](SOLOSPEC_RECOVERY.md#shared-engine-and-model-specific-adapters). | Model-specific trained deltas, tokenizer compatibility, reversible state and CPU ownership checks. Keep Lightning SoloSpec disabled. |
| **E3** [Classic tokenizer](../src/tokenizer.c#L71), [Lightning](../src/nl_token.c#L54) and [DiffusionGemma](../src/dg_token.c#L36) have different token and chat policies. | Reuse compatible byte/BPE routines and structured request representation. Select formatting and tool parsing per supported template. | Exact token IDs, escaping, role boundaries, stop rules, reasoning and unsupported modalities. |
| **E4** [Chat APIs](../src/server.c#L439), [JEV](../src/main.c#L3150), [v4 requests](../src/main.c#L6278) and [video HTTP](../tools/flashhead_server.py#L153) have different execution and response paths. | Reuse request limits, cancellation conventions, error categories and timing definitions where possible. Expose only supported endpoints. | Probability schemas, streaming, binary responses, timeouts, loopback restrictions and credential boundaries. Keep [agent tools](../tools/local_agent.py) under host authority. |

### F. Media, deployment and portability

| Current special case | Share or change | Preserve |
| --- | --- | --- |
| **F1** [Vision input](../src/vision.c#L169) and [portrait input](../src/fh_media.c#L282) prepare images differently. [Speech features](../src/fh_wav.c#L51) and [LTX](../src/fh_vae.c#L143) are pinned to the Lite stack. | Reuse [dense attention](../src/gpu_dense_attn.inc) and [tiled convolution](../src/gpu_conv.inc). Share bounded I/O, tensor views, resampling and output sinks. Give each stage an explicit input and output description. | Crop, normalization, padding, time alignment, audio windows, latent scales, causality and noise semantics. Reuse an encoder only when these agree. |
| **F2** [Rendering](../src/flashhead.c#L98) combines model history with kiosk-specific color, seams, backdrop and quiet behavior. [Launcher](../tools/flashhead_local.py#L64) accepts explicit assets and executables with kiosk defaults. | Keep the current kiosk result as a named presentation preset. Separate post-processing from model inference. | Reference frame history, overlap and order of feedback to the next chunk. Changing a composite can affect later model inputs. |
| **F3** [Platform facilities](../src/platform.c#L482), [x86](../src/kernels_x86.c#L1) and [ARM](../src/kernels_arm.c#L1) depend on OS, build flags and instructions. | Report compiled and runtime capabilities separately. Reuse scheduling and memory observations with explicit availability. | Real instruction requirements, alignment, OS allocation semantics and numerical fallbacks. A vendor name never implies support. |
| **F4** [Make](../Makefile#L13), [Windows build](../build.bat#L8) and [release workflow](../.github/workflows/release.yml#L102) encode overlapping build assumptions. | Maintain a common source and feature inventory, document the exact binary used, and derive capability documentation from agreed records where feasible. | Toolchain differences, CPU-only links, optional Vulkan loading, platform-specific packaging and portable examples. |

### Liquid dispatch review

These decisions live inside functions. The [direct dependency count](MODULES.md#dependency-audit) cannot see them. The [runtime](../src/runtime/dispatch.c) translates the existing graph profiles into operation grants. Vulkan checks the layout and resources again. For example, a Liquid prompt kernel still needs its approved packed storage, even when a native Qwen matrix has the same dimensions. No additional device or family has been enabled. Retain every current guard until the replacement expresses its full meaning and the owner verifies both eligible and excluded cases.

| Current choice | What to share | What must stay explicit |
|---|---|---|
| [GGUF admission](../src/model.c#L6905) | Query support for a validated graph, mode and device before allocating. | Being able to read a tensor does not establish GPU execution, prefix restore or draft support for that graph. |
| [Packed projections](../src/gpu_vk.c#L2617) | Single-row dispatch already checks the block type. Express prompt eligibility through the same storage and shape description. | Preserve alignment, row stride, block size, address bounds, row selection and activation precision. Native Q4, GGUF Q4_K and Q6_K have different layouts. |
| [Attention](../src/gpu_vk.c#L2813) | Share a query group only if it reads the same KV rows with the same mask. | Current fast paths require dense F16 KV, one decode row and no query gate. Width 64 with 2 queries per KV head and width 128 with 4 have different row sizes and window rules. Preserve the general path. |
| [Gate and up projections](../src/gpu_vk.c#L2971) | Select fused dense SwiGLU by activation, dimensions and weight layouts. | Preserve the no-bias condition and Q4_K requirements. GELU and routed experts need their own behavior. |
| [Norm and residual](../src/gpu_vk.c#L2645) | Describe each scale and addition in evaluation order. [Fuse](../src/gpu_vk.c#L3440) only when intermediate values are disposable. | Multiplying by a learned scale and by one plus that scale produce different answers. Preserve the position of post-normalization, extra streams and draft features. |
| [State and replay](../src/gpu_vk.c#L4784) | Let the [runtime](../src/main.c#L2438) bound work by legal stopping points, capacity and the ability to restore. | Preserve greedy selection, tied head and full placement constraints. Keep short-convolution history distinct from DeltaNet state. A thinking boundary, cancellation or EOS must never publish later guesses. Fall back to single steps if a safe batch cannot be formed. |

The same GPU can run a Liquid Q4_K projection and a Qwen native Q4 projection. Both callers can share the request, memory checks and timing. Each needs a kernel that decodes its actual bytes. Removing a model-name check without replacing its constraints risks wrong answers.

## Practical acceptance criteria

Before changing behavior, write down the operation, eligible callers, excluded cases, reference revision, numerical tolerances and rollback route. Attach the following evidence before promotion. A missing device or model limits the claim to the cases actually checked.

1. **Selection.** Name two real consumers where possible and one near miss. Report eligibility, actual execution counts and fallback reasons separately. If only one model qualifies, explain the precise constraint and keep the result scoped to it.
2. **Correctness.** Compare identical input tokens, rows or media features before comparing complete outputs. Require exact IDs for unchanged tokenization and exact state transitions. For floating point use the declared operation tolerance, reject non-finite results and explain any changed winner on the same prefix. Never loosen a tolerance after seeing a failure.
3. **Recovery.** Exercise an unsupported shape, cancellation during work and a failed replacement. Verify the previous state is intact or invalidated, with no duplicate output. For device work also verify unknown completion cannot be reused.
4. **Measurement.** Use the [owner launchers](../scripts/README.md) with identical inputs, limits, precision, placement and cache policy. Separate cold load from warm runs. Alternate reference and candidate, report individual runs and medians, first visible output, useful throughput, peak host/device memory and transfers. Disclose any quality or latency tradeoff before changing a default.
5. **Coverage.** For a general text path include a dense or hybrid model such as Qwen 4B and a routed one such as Qwen 35B when eligible. Include Liquid for packed GGUF. For shared media math compare speech and video. A model outside the contract should demonstrate safe fallback or explicit rejection. Do not claim a speedup for an excluded path.

### Compatibility during migration

- **Another checkpoint** with the same validated schema uses existing routing and operations. Different tokenizer, revision, tensor coverage or adapter identity must trigger the appropriate validation.
- **Another device** gets a fresh plan. Compare CPU-only, integrated shared memory, discrete GPU, unavailable telemetry, failed probes and explicit pins. Verify supported x86 and ARM builds independently.
- **Another modality** supplies its own stage semantics, state and costs. A second video pipeline may reuse media handling and projections while requiring a new encoder or decoder. No automatic promotion to chat, speculative decoding or text forecasting.
- **Existing users** keep compatible profiles, old files and scripts. Compare classical text, the restricted v3 pilot, both native v4 families, v5 video and direct GGUF. Include malformed files, cancellation and allocation failure. Review intermediate values before output speed. Measure memory, transfer time and steady-state performance on matched workloads.

These are validation targets. A build or an isolated numerical probe alone cannot establish that the complete pipeline works.
