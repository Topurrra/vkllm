# Phase A experiments

> **Status update (PR #19 `7216737` + Phase 2.2) — Implemented / owner-sampled, full cross-model validation open.**
> The Windows CPU + Vulkan hybrid MoE acceleration baseline is merged in PR #19 (`7216737`): AVX2 fused `swiglu_quant_q8_rows`, Windows P-core worker ordering + active-pass pool spin, `repack_experts`, 32-lane subgroup `mm32`/`mm4_32` Vulkan shaders, fused `HC=4` mixers, `WT_KF4` GPU + 4-scale MSE role-protected `tools/requant.py`, Zipf hot-expert cache hysteresis, and 1-layer-ahead CPU cold-expert prefetch. Phase 2.2 adds the disk-backed `<model>.rp4` zero-RAM repack cache and GPU-head `DFlash2` top-`K` scoring (`VKLLM_GPU_DF_HEAD`). Open next steps: `INT8 dp4a` Vulkan kernels, mid-pass GPU PLE/expert deduplication, and full cross-model validation.

This page records the earlier experiments. [Phase B](PHASE_B.md) covers the newer CPU, Auto, advisor, MoE and GGUF changes and lists what remains deferred and why.

These are independent candidates for local inference. Keep a matched reference, use the same prompt, model, memory budget and thread count, and compare the first answer separately from total request time. Record load time and peak memory. Keep the current defaults until repeated unprofiled results and output checks support a change. Use one process at a time on the benchmark machine.

## Four-priority validation

Use fresh builds and an isolated INI. Run one comparison at a time. The older Desktop launcher `vkllm-four-tracks.ps1` pins previous executables and clears experimental environment variables. Keep it for reproducing the earlier results. Check diagnostic output separately from unprofiled timings. Combine switches only after isolated validation.

### 1. Compact CPU recurrent rollback

Use Qwen3.5 4B Q4 and its DFlash v1 sidecar, fixed block 4 with copying and adaptation off. Compare unset against `VKLLM_DFLASH_REPLAY=1`. Pin CPU target and draft, disable GPU prefill and check `DFLASH_REPLAY active=1`. Requires 128×128 DeltaNet heads, at least two undo positions, no SoloSpec adapter and no sparse/spilled KV. DFlash2 is excluded.

After the known row the target keeps one FP32 checkpoint. Each subsequent restorable row stores the normalized key, value input, scaled query, decay and beta per head. Rejection restores the checkpoint and replays only the accepted guesses. Full acceptance keeps live state. Save bytes include the checkpoint and records. Restore bytes count the checkpoint copy, while restore time includes replay. Auto reserves the reference size. Compare actual peak working set and request time. Check full and partial acceptance, immediate rejection, cancellation, continuation, copy overrides and near ties separately.

### 2. Smart Auto DFlash pilot

`--auto-dflash-pilot` implies Auto for one local Qwen3.5 or Qwen4 CLI request. Use an explicit sidecar via CLI or manual INI. Leave `VKLLM_DFLASH_PILOT` unset. Example with PowerShell variables for the new executable, isolated config, local target, draft and prompt.

```powershell
$pilot = @('--config',$ini,'-m',$target,'--draft-model',$draft,'--auto-dflash-pilot',
  '--gpu','0','--gpu-prefill-only','off','--draft-gpu-layers','0','--vision','off',
  '--threads','4','--batch','64','--context','16384','--kv-type','q8',
  '--temp','0','--effort','off','--presence-penalty','0','--fast-scores','off',
  '--skip-inputs','0','--mtp','off','--copy-ahead','off','--copy-index','off',
  '--spec-cost','off','--dflash-block','4','-n','96')
& $exe @pilot --dry-run
& $exe @pilot -p $prompt --profile
```

Check the preview reason, live `DFLASH_PILOT state=active` and nonzero verified guesses. Auto checks CPU placement, host evidence, draft header and estimated retained buffers. Full tensor compatibility still requires loading. An explicit `--dflash-adapt off` disables this pilot. An excluded pilot leaves the ordinary controller in charge if the underlying request is valid. Invalid files or an infeasible plan can still fail. This flag excludes server, pull, writes, tuning and forecast. It never installs a draft or saves a winner. Replace the flag with `--auto` for fixed, adaptive and separate cost controls. Match effective settings and omit profiling for timing.

### 3. Context-dependent grouped Q8

In the standard x86-64 CPU build, leave `VKLLM_Q8_MIN_CONTEXT` unset for the reference. Positive integers set the minimum occupied causal length at the first query of each batch, including that query. A batch crossing the threshold waits until the next dispatch. Try 1 for grouping throughout eligible batches, then 1024, 2048 and 4096 as experimental thresholds. Zero disables grouping. Check `PROFILE q8_schedule`. The threshold skips indexed, sparse, spill and GPU routes, incompatible KV layouts and shorter windows. The compile-time grouped build retains its original behavior when unset. Long-batch adjacent-row pairing remains a separate experiment.

Keep capacity fixed. Repeat short, intermediate and long retrieval tasks with balanced arm order. Track occupied positions, correct answers, request and first-answer times, prefill and scan times. Include cache restore and odd batches.

### 4. Expert prefetch value without reads

Enable the W24 trace below on plain CPU MoE decode. Compare mapped weights with `VKLLM_CPU_EXPERT_MIB=256` and `VKLLM_CPU_EXPERT_POLICY=guarded`. A disabled, shed or unsupported cache reports unknown residency. For each previous-set prediction, `PROFILE expert_prefetch` checks slot readiness immediately before demand admission. Resident plus absent plus unknown should equal scored rows times top-k. Useful plus unused absent predictions should equal all absent predictions. The known-byte counters price complete logical expert pairs. `unpriced_rows` counts rows with missing byte sizes independently of unknown residency.

Compare needed versus unused absent bytes across topic shifts. The trace cannot show OS page residency, available lead time, contention or displaced demand. It issues no speculative reads. Measure those costs before implementing a fetch policy.

## Four-track follow-up

The short laptop repeats predate these changes. Use fresh production builds with identical model files, flags and prompts. The old Desktop launcher pins the old executables and clears inherited `VKLLM_*` variables in child processes. Setting these variables outside that launcher will not exercise the new paths. Use a separate shell with a clean INI, remove each experimental setting after use and run one comparison at a time.

### W21 · DFlash depth

Compare fixed block 4, existing adaptation and the pilot separately. Start with Qwen3.5 4B Q4 and its local DFlash sidecar. Use CPU CLI text, greedy sampling and no other draft controller. Keep the same CPU, KV and scoring settings. Use longer code and prose prompts and record actual output counts. Compare continuation and cached state on top of fresh output.

| Configuration | CLI | Environment |
|---|---|---|
| Fixed control | `--dflash-block 4 --dflash-adapt off` | Pilot unset |
| Current adaptive | `--dflash-block 4 --dflash-adapt on` | Pilot unset |
| Pilot | `--dflash-block 4 --dflash-adapt on` | `VKLLM_DFLASH_PILOT=1` |

Pin `--temp 0 --effort off --gpu 0 --gpu-prefill-only off --draft-gpu-layers 0 --mtp off --copy-ahead off --copy-index off --spec-cost off --fast-scores off`. Use `--draft-model` with the matching sidecar. The active pilot needs an adaptive block of at least three including the known token. It excludes server, tool, multimodal, thinking-start and GPU requests. Check `DFLASH_PILOT state=active` on a diagnostic run. An inactive pilot leaves the existing controller in charge.

The known token and one target correction take two positions. The pilot limits the first proposal and subsequent proposals to the usable output and context budget, using the post-rollback position for redrafts. Three consecutive fully accepted proposals increase depth by one. Three consecutive proposals missing at least the last guess shrink it by one. The minimum is one guess and the maximum respects the requested block, draft model and safe verification width. Clipped and terminal rounds do not train the controller. `full` and `partial` count qualifying verification outcomes, and `tail_rows_avoided` counts clipped candidate rows. The policy starts fresh on each request. Cost trials remain a separate experiment. This is a heuristic, with no speed or parity claim.

### W24 · Expert prediction evidence

On plain CPU Qwen4 35B or MiniCPM5, enable `VKLLM_EXPERT_PREDICT=1` and `--profile`. Leave draft models unloaded and MTP off. Use separate unprofiled measurements for speed. The optional trace observes the existing router and never selects, fetches or evicts an expert.

Each `PROFILE expert_prediction` line covers one physical layer in one CLI request. The first valid singleton decode primes that layer. Subsequent rows score the previous set and the historically most frequent set at the same top-k before updating counts. Lower IDs win frequency ties. Invalid or duplicate IDs, multi-row calls, prompt and verification rows break adjacency. Only valid singleton decode rows train frequency. Prediction is unavailable above top-k 32 or when scratch allocation fails. Normal profiling remains available.

Divide each hit count by `scored_rows × topk` for assignment coverage. A zero denominator means no comparison. Each known-byte field sums logical gate/up plus down bytes of correct predictions. Check `unknown_byte_rows`. Repeated hits can name the same bytes. Actual page reads, displaced demand, latency and available prefetch lead time still need separate evidence. Use `observed_id_counts` to select frequent and rarely observed IDs for the same layer in DeltaPack. An absent ID has no observed demand in this sample.

### W19 and W25 · Kernel evidence

See [the assembly and dispatch review](PHASE_A_KERNELS.md) for the NT4 eligibility flag and Q8 scheduling counters. Record actual width coverage and scan time separately from whole-request time. Compare matched unprofiled workloads before selecting a kernel.

## CPU builds and runtime switches

| Track | Control and candidate | What to inspect |
|---|---|---|
| W19 | Default vs `-DVKLLM_EXPERIMENT_RP4_Q4_NT4=1` | On AVX2 with repacked Q4, split a four-token by four-output-row tile into two passes of two output rows. Eight accumulators replace sixteen, with possible extra activation reads. Check CPU ISA, repack, prompt and verification widths. Other types and VNNI paths stay on their existing kernels. |
| W25 | Default vs `-DVKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION=1`, then add `-DVKLLM_EXPERIMENT_Q8_PREFILL_PAIRS=1` to the grouped build | Share Q8 unpacking across adjacent prompt positions over the common causal interval, preserving each softmax. Short batches already use this in the grouped build. Confirm actual prompt length, attention time, retrieval and odd tails. The second switch alone has no effect. |
| W21 | Same DFlash2 sidecar and depth, with and without `VKLLM_DFLASH_RING=1` | Pin `--gpu 0 --draft-gpu-layers 0 --gpu-prefill-only off`. Only draft layers marked sliding with a positive window smaller than context use the ring. Read `DFLASH_RING layers` and `capacity_bytes_saved`. A zero count gives no comparison. |
| W24 | Mapped control, then `VKLLM_CPU_EXPERT_MIB=256` with `VKLLM_CPU_EXPERT_POLICY=popular`, `adaptive` or `guarded` | Guarded requires surviving demand from an earlier visit and a two-unit heat advantage for dynamic replacement. Compare admissions, unused evictions, fill time, hit rate, peak bytes and complete requests. `CPU_EXPERT_GUARD` reports cumulative cold skips. No predictive reads. |
| W20 | Vulkan build with `VKLLM_GPU_TRAFFIC=1` | Compare complete runs on an admitted GPU. On close, `GPU_TRAFFIC` reports queue submission attempts, side-queue subset, fence wait calls, failures and CPU wall milliseconds. No new synchronization. |
| W23 | Direct Llama-3 GGUF mixed Q4_0/Q8_0 plus F16 matrices | F16 matrices are expanded to F32 in the checked conversion arena. Source and resident sizes differ. At least one Q4_0 or Q8_0 matrix remains required. See [direct GGUF limits](FULL_GUIDE.md#wave-14-direct-gguf-and-architecture-assessments). |

Use fresh outputs for each compile-time variant. Changing flags alone does not necessarily invalidate a Make target. A command-line `CFLAGS` replacement must include the normal architecture, optimization and include flags.

**DFlash2 boundaries.** Only accepted features enter the CPU draft cache. Logical positions, RoPE and target KV remain absolute. In-memory snapshots retain occupied physical rows and require the same loaded model. The active ring refuses custom coordinates, image inputs and disk state. Leave it unset for those uses. Auto continues to reserve the full draft cache. The reported saving is a capacity delta, independent of whether Windows has touched those pages. Prompt lengths below the window cannot establish wrap correctness. Check just before, at and after wrap and after rejected guesses, reset and continuation. Separately, the activation-scale scratch allocation now charges float elements at their full byte width on all DFlash paths.

**Vulkan counter scope.** Upload requests include calls through `upload()`, including direct mapped writes. I/O fields count recorded input/output copy regions for target, draft and head buffers. They exclude other staging, expert transfers and replay multiplicity. A replay adds queue work without re-recording copy commands. Do not add these counters together or infer PCIe bandwidth, energy or shader time from them. Existing `VKLLM_GPU_PHASES` profiling is a separate diagnostic. Keep device selection, model, driver and offload fixed.

## Scoring allocator experiment

The normal executable uses the system allocator. For the separate build set `VKLLM_MIMALLOC_DIR` to a local mimalloc source checkout containing `src/static.c` and `include/mimalloc.h`. The Windows x64 reference used revision `a959ed113802407dfc01bc6a53a5a60fc6ec6f54`. Retain the upstream MIT license with redistributed experimental builds. No dependency is fetched.

```powershell
# From a disposable build shell in the vkllm checkout
$env:VKLLM_MIMALLOC_DIR = (Resolve-Path ..\mimalloc).Path
.\build.bat
Remove-Item Env:VKLLM_MIMALLOC_DIR
```

For Make, use `make GPU=0 VKLLM_MIMALLOC_DIR=../mimalloc`. The opt-in output is `vkllm-mi` or `vkllm-mi.exe`. Use the normal binary to roll back. Do not enable global malloc overrides. Only the per-request candidate, seen and speculative verification-logit buffers use the wrapper. All three are freed before leaving request scoring. No change to mapped weights, cJSON, worker arenas, aligned buffers or Vulkan memory.

`--profile on` prints `PROFILE scoring_allocator` with attempts, successful allocations and aggregate allocation/free wall time in microseconds. These calls sit outside parts of the generation timer. Compare process time and sustained request latency separately. Lazy page faults and first use are outside these call timings. Check idle private memory after bursts. Tiny call times are a reason to keep the normal allocator.

## DeltaPack evidence before a new format

With NumPy and an existing native MoE file, select a routed layer. MiniCPM5 starts with a dense layer.

```powershell
python tools/deltapack.py .\qwen4-35b-a38-heretic.q4pc --layer 1 --experts 0,1,2,3
python tools/deltapack.py .\minicpm5-15b.q4pc --layer 1 --experts 0,1,2,3
```

The tool prints JSON and leaves the file unchanged. Each expert is decoded through [xray](../tools/xray.py). The default sample is a four-expert prefix. Repeat with representative hot and rare IDs. The candidate base is the sample mean and singular values give the best in-sample residual rank error before factor rounding. `--max-elements` caps one matrix, not total process memory. SVD and its workspace can be expensive, so run it separately from timing runs.

For a disjoint screen, pass `--experts 0,1,2,3 --heldout-experts 4,5`. These IDs illustrate syntax only. Replace them with same-layer observations. The mean uses the training group only. Each expert, including each held-out one, still gets its own fitted residual SVD. This measures transfer of the shared base. It cannot establish transfer to new activations. Existing error fields continue to describe training experts. An omitted held-out group yields null summary values and an empty map.

`--max-experts` limits each group separately. `--max-working-bytes` defaults to 2,000,000,000 and checks the encoded slice plus six float32 matrix equivalents before decoding. This is a planning estimate. It excludes native solver workspace, Python overhead and other resident data. The existing element limit also applies. Run the screen separately from inference and keep the runtime format unchanged.

The active-byte estimate counts one shared base and top-k corrections for one token. The baseline uses the exact encoded gate/up row size. F16 storage and ideal multiply-accumulate ratios exclude metadata, padding, activation traffic and kernel overhead. Negative savings mean higher traffic. The screen excludes down projections and makes no model-quality prediction. Require held-out projection and activation results, router-sensitive quality, conversion and resident memory bounds, and end-to-end comparisons before implementing a new representation. See [feasibility study](DELTAPACK_FEASIBILITY.md).

## Colibri comparison

Reference reviewed at [JustVugg/colibri, 3f367b9](https://github.com/JustVugg/colibri/tree/3f367b9). These are source observations. No code was imported and no published speed is transferred to vkllm.

1. **W24, measure predictions before scheduling reads.** Colibri's [expert ledger](https://github.com/JustVugg/colibri/blob/3f367b9/c/expert_ledger.h#L1-L18) scores previous-token and router predictions by source and rank, including predictions it never read. [GLM](https://github.com/JustVugg/colibri/blob/3f367b9/c/glm53.c#L2625) and [DeepSeek](https://github.com/JustVugg/colibri/blob/3f367b9/c/deepseek_v41.c#L3750) use that ledger. First log would-have-hit bytes, misses, displaced demand and lead time by layer without I/O in vkllm. Correlated predictors can overstate confidence. Calibrate on the actual model.
2. **W24 and W21, overlap known work.** [Qwen's grouped path](https://github.com/JustVugg/colibri/blob/3f367b9/c/qwen38_core.h#L5484-L5501) identifies unique required experts and advises reads before computing the shared expert. Its [GGUF path](https://github.com/JustVugg/colibri/blob/3f367b9/c/qwen38_core.h#L2135-L2143) handles the reads separately. [N-gram hints](https://github.com/JustVugg/colibri/blob/3f367b9/c/qwen38_core.h#L3611-L3627) are another candidate for draft verification. Start with already routed demand, bounded bytes and a synchronous fallback. Do not change which experts the model selects.
3. **W20 and W24, make buffer lifetime explicit.** [Cache leases](https://github.com/JustVugg/colibri/blob/3f367b9/c/expert_store.h#L40-L60) and [completion-aware promotions](https://github.com/JustVugg/colibri/blob/3f367b9/c/qwen36_tier.c#L1799-L1889) keep active views alive until work finishes. vkllm currently joins CPU jobs before reuse. Require equivalent lifetime protection, failure cleanup and cancellation before asynchronous swaps.
4. **W23, stage broader GGUF support.** Study [checked split-file addressing and Windows offset reads](https://github.com/JustVugg/colibri/blob/3f367b9/c/gguf.h#L322-L420) separately from [native packed compute](https://github.com/JustVugg/colibri/blob/3f367b9/docs/gguf.md). Next compare one frequently used Qwen block type with a known reference. Require exact tokenizer and tensor mapping, peak staging estimates and parity before enabling it. A larger model fitting on disk says little about interactive throughput.
