# vkllm engineering priorities

The goal is local AI on hardware people control, from low-power laptops to servers. Choose precision and execution strategy for the user's quality, latency, throughput, memory and power requirements. A useful improvement on one device can be a regression on another.

Planning baseline [225adf6](https://github.com/Topurrra/vkllm/commit/225adf6). This is an execution plan. The [support matrix](../SUPPORTED_MODELS.md) describes availability and the [architecture audit](UNIVERSAL_ARCHITECTURE.md) defines the U-series work. Use the [definition of done](../AGENTS.md#definition-of-done) for each model, device and deployment. Keep historical wave counts separate from readiness.

## First delivery — trustworthy placement and memory accounting

**Integrated locally against d7a98d5, owner checks pending.** [U4 memory reporting](MEMORY_REPORT.md) connects host planning, CPU counters and the [PC Vulkan snapshot](VULKAN_ACCOUNTING.md) on classic text. [U5 and U6](SESSION_LIFECYCLE.md) cover checkpoint ownership, failure recovery and request boundaries. [Local inference engine review](INFERENCE_REUSE.md) records source leads and license boundaries.

### Nemotron Lightning GPU sequence

The PC assessment at d7a98d5 found only optional Vulkan output scoring. The 23 Mamba, six attention and 23 MoE layers run on CPU. Keep the CPU reference available at every step.

1. **N1, PC owner.** Reuse the Vulkan allocation and evidence interfaces for a shared packed NVFP4 projection. Bind the Lightning head first. Its estimated payload falls from 1,344 to 189 MiB. Verify scaled scores, output tokens, staging, failure behavior and actual reservations after the head sizing fix. Stop on device loss or unexplained score drift.
2. **N2.** Add reusable FP8 projections and resident Mamba convolution and recurrence. Compare state after prefill, decode and reset before moving on.
3. **N3.** Add BF16 projections and causal grouped attention with FP8 KV. Check long prefixes and positions against CPU.
4. **N4.** Validate router choices, shared and routed experts, squared ReLU and CPU/GPU splitting. Six selected experts per layer at about 5.35 MiB each imply roughly 739 MiB per token if every weight is uploaded afresh. Measure cache reuse and transfers across topic changes before enabling automatic placement.

These are payload estimates. Workspace, alignment, driver overhead and device contention affect fit. Require matched end-to-end results before reporting full acceleration. SoloSpec remains a separate recovery and scoring task.

Finish **U4 for a matched Qwen3.5 4B Q4 request** first. A user should be able to tell what Auto expected, what actually ran, how much memory it needed and why anything fell back. This gives us a control before tuning larger models.

| Stage | Laptop architect | PC agent | Exit criteria |
|---|---|---|---|
| A. Inventory in parallel | Trace CPU planning, mapped and resident bytes, repack, scratch, KV and per-session state. Own the comparison schema. | Trace the existing Vulkan budget and allocation paths. Identify what the runtime actually knows after upload, partial placement or fallback. | Agree on byte units, operation names, ownership, lifetimes and unknown fields. No duplicate planner or new defaults. |
| B. Independent work | Reconcile planned, retained and peak costs across Auto and forecasts. Preserve explicit settings. | Implement a read-only snapshot of actual Vulkan allocation and placement evidence with a CPU-only stub. Record driver-reported budget separately from owned bytes. | One read-only interface, no per-token telemetry, no new GPU work. CPU-only build remains usable. |
| C. Single integration | Integrate the snapshot into existing reporting and planning comparisons. Review CLI, docs and compatibility. | Supply interface, patch, production build evidence and remaining unknowns. Review device reporting. | Report requested, planned and actual results separately. Never silently treat absent data as zero. |
| D. Owner evidence | Compare laptop CPU and applicable UMA results. | Prepare commands for the owner on the actual RTX device. | Reconcile each known component, explain differences and compare output quality before interpreting speed. Unmeasured paths remain unverified. |

Use the same checkpoint and tokenizer, prompt, context, seed, output limit and sampling. Establish a plain reference with approximate scoring and drafts disabled. Record cold and warm runs separately. Compare the same device before and after each change. Cross-device differences describe hardware and software together.

**Data contract.** For each component record scope, phase, backend, representation, planned bytes, actual allocated bytes if known, lifetime, evidence source and fallback reason. Keep model file size, mapped range, working set, private commit, allocation requests, reserved blocks, driver heap use and logical traffic distinct. A shared buffer belongs to one pool. Only overlapping lifetimes contribute to a simultaneous peak. Repeated layer visits add reads and state without duplicating shared weights. A missing measurement remains unknown. Record transfer staging separately from transferred bytes.

**First four workloads, in order**

1. Qwen3.5 4B Q4 controls basic CPU, repack, Vulkan placement and fallback. Require output and cache-continuation checks. Correct compact repack documentation against the allocation path.
2. Qwen4 35B A3B exercises hot experts. Compare Auto against the same settings with automatic expert caching disabled. Capture capacity, churn where available, time to first answer and sustained decode across topic changes. Preserve the discrete-device budget work in [0dad07a](https://github.com/Topurrra/vkllm/commit/0dad07a).
3. The owner's 27B dense Q4 exercises bandwidth, partial offload and paging. Verify actual architecture and checkpoint first. Distinguish forecast from measured transfer time.
4. Lightning separates base CPU graph, optional expanded Vulkan output head and draft costs. Compare the head against CPU. Keep Lightning SoloSpec unavailable for generation until target state recovery, trained tree scoring, acceptance and performance are proven. No new download is required for the first stage.

## Ownership and cross-machine integration

- Laptop owns shared plans, Auto, forecasts, platform, model accounting, CLI, build lists, common docs and final review. PC owns the Vulkan implementation, the matching CPU-only stub and the narrow GPU declaration. Freeze the interface before shared consumers integrate. Keep one writer per file.
- Follow the [shared sync policy](../AGENTS.md#working-across-machines). Commit and push reviewed work in sequence, exchange SHAs and confirm both machines agree with origin/main. Keep local settings, raw logs, models and credentials private. Record dependencies, evidence and next decisions in tracked documentation.
- U5 session isolation and U6 service recovery can be designed alongside U4. Implement concurrently only with independent ownership. Serialize shared model, loader and CLI changes. U7 updates the support matrix and evidence for each completed slice.
- Agents may review code and compile production builds. The owner writes and runs tests, inference, GPU probes and benchmarks. Record needed checks locally in testgaps.md when behavior changes. No promotion on failed parity, unexplained memory risk or missing performance evidence.

## What follows

| Priority | Domain and result | Why in this order |
|---|---|---|
| 1 | Correctness, memory and performance reporting through U4 and U7 | Diagnose allocation, bandwidth, transfer and compute costs before optimizing them. |
| 2 | Finish one fast, reliable CPU and Vulkan Qwen path, then hybrid MoE and large dense coverage | Improve the dominant measured bottleneck. Track first visible output, sustained committed tokens, quality, memory and failure recovery. |
| 3 | Complete existing model paths individually, starting with Lightning | Quantization, graph coverage and SoloSpec need separate evidence. LR3 requires a valid repeated graph. LR4 requires per-visit recovery. Keep experimental labels until validated. |
| 4 | Session isolation, cancellation and service maturity | U5 and U6 support safe concurrent work. Validate independent state, cache privacy, backpressure and recovery before adding more active jobs. |
| 5 | Compare shared workers, chunked prefill and continuous batching | Compare solo latency and aggregate throughput at 1, 2 and 4 clients. Measure p95 waiting and first answer. Keep a low-overhead single-user mode. |
| 6 | Optional native backends and scaling | Keep Vulkan portable. Compare CUDA first on a measured RTX bottleneck after existing obligations. Add ROCm and Metal with supported hardware and validation. Evaluate replicas before splitting a single model across devices. |

Speech recognition and synthesis can mature in parallel with a separate owner. First compare pinned FastConformer and GigaAM against the originals and evaluate Georgian OmniVoice pronunciation and audio quality. Then address live turn-taking, translation and longer recordings. FlashHead Lite has one historical UHD render. Pro and commercial readiness need independent evidence. See [native services](NATIVE_SERVICES.md) and [video deployment](VIDEO_DEPLOYMENT.md).

## Reusing upstream work

Prefer a proven, compatible implementation when it fits the shared operation contract and the evidence supports it. A C port can still be an adaptation. Before importing or translating code record the upstream URL, exact revision, source files, copyright holders, file-specific terms, bundled dependencies and local changes. Check model and data terms independently.

- [CTranslate2 v4.9.4](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/LICENSE) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) use MIT at the checked project roots. Preserve the copyright and permission notice in copies or substantial portions.
- [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) uses Apache 2.0 at the checked root. For redistribution include the license, mark modified files prominently, preserve applicable notices and carry forward relevant NOTICE attribution if supplied. Review [section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
- Verify each candidate at the actual pinned revision. Keep relevant notices with source and in distributed binary packages. Stop that import if rights are unclear. No project-wide vkllm license file was found at this baseline. The owner should choose explicit outbound terms before inviting downstream reuse. Do not select a license on the owner's behalf.

Promising starting points are [CT2 worker sharing](https://opennmt.net/CTranslate2/parallel.html), [llama.cpp Vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan) and [vLLM scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/). Compare existing vkllm operations first. These are candidates for study. This plan imports no third-party implementation.
