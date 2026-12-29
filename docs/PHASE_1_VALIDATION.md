# Phase 1.7 — support and validation matrix

Use this alongside [supported packages and variants](../SUPPORTED_MODELS.md), [the engineering plan](ENGINEERING_PLAN.md) and [the nine acceptance gates](../AGENTS.md#definition-of-done). Each row describes the currently implemented route. **Implemented / unverified** applies to the Phase 1 changes in every row until the owner records a matched run. A partial GPU path leaves other operations on CPU. A dash means the route has no native implementation for that backend. An unsupported mode should be rejected before inference.

## Runtime inventory

| Model or package | CPU and integration | Vulkan coverage in source | Correctness and recovery comparison still required |
|---|---|---|---|
| Qwen3.5 / 3.6 dense and MoE | Native chat, CLI and HTTP. Vision and drafts depend on package | Eligible layers, head, expert cache and prompt-only placement | Same tokenizer, greedy tokens, recurrent state, fresh vs restored history and image positions. Check MTP and DFlash separately |
| Qwen4 35B A3B | Native chat with routed experts and Engram | Dense layers, eligible experts and head | Compare visible output, routing, topic shifts and cache churn while holding head placement fixed |
| MiniCPM5 15B MoE | Native text, ungated shared expert | Dense layers and eligible expert cache | Verify router bias, shared expert and fallback after eviction |
| Inkling-2-Mini | Converted IQ4_NL, repeated layers | Dense layers and hot experts, grouped prompt routes | Verify each visit and position. No generic snapshot restore |
| Llama and Mistral style including MiniCPM5 1B/2B | Native text and supported templates | Eligible layers and prompt kernels | Compare joint tokenization, sliding windows, replay after malformed history, ordinary and scoped slots |
| Gemma 4 text | Native text, shared KV on eligible variants | Eligible layers with shared-cache grouping | Compare local and global attention, shared KV, reset and partial offload. No multimodal claim |
| JEV | Decision JSON, CLI and HTTP | Eligible single-pass model work | Compare label, scores, invalid state handling, cancellation and next decision |
| Dense pilot v3 | Restricted manual CPU text | — | Verify accepted quant layouts and rejection of unsupported combinations |
| Llama-3 and dense Qwen3 direct GGUF | Raw CPU subset only | — | Compare exact IDs with original tokenizer, quant blocks and unsupported directory rejection |
| Sabi-Noema LoopRes v6 | Pinned LR01 raw CPU route | — | Both passes, nine mixtures, finite router projections, interruption. Reset only |
| Lightning v4 | CPU graph, chat and HTTP | Optional packed or expanded output projection only | Verify later rows and output against CPU. Further family work deferred to Phase 3. SoloSpec inspection does not enable generation |
| DiffusionGemma v4 | Single user turn, fixed sampler, CLI and HTTP | — | Match seed, canvas, end conditions and independent reset after cancellation |
| FlashHead Lite / Pro v5 | Portrait and WAV, CLI and video HTTP | Eligible projections and optional fused video operations | Validate Lite/LTX and Pro/Wan separately at same seed, decoded frames, audio sync and worker restart |
| FastConformer AS01 / AS02 | Georgian RNN-T, CLI and HTTP | Eligible projections | Compare transcript and framing per checkpoint, preprocessor boundaries, cancellation and next utterance |
| GigaAM GA01 | Formatted head, explicit ka/en/ru, one span | Eligible projections | Match each language and 30-second boundary, cancellation and clean retry |
| OmniVoice OV01 | Pinned Georgian synthesis to mono WAV | Eligible projections | Compare conditioning, seed, codec, sample rate, duration, playback and cancellation |
| Sherpa English/Russian ASR | External CPU library and pinned assets | — | Compare independent partial and final calls. Missing library must fail cleanly |

Historical runs are narrower than these rows. The [RTX 4060 accounting record](VULKAN_ACCOUNTING.md) covers specific Qwen allocations and the earlier expanded Lightning head. It does not validate packed scoring. The [UHD 620 Lite baseline](FLASHHEAD.md#owner-baseline-on-intel-uhd-620) predates current video changes. Older successful runs do not establish current parity or speed.

## Evidence by platform

| Build or device | Evidence available | Open work |
|---|---|---|
| Windows x64 CPU-only | 4B control on both machines, [laptop comparison](PHASE_0_RESULTS.md) and PC 35B | Compare other families with original implementations |
| Windows x64 Vulkan | RTX 4060 fixed-input checks and 4B disconnect recovery passed, Intel partial offload | Failed state replacement, prefill interruption and fault paths |
| Intel integrated GPU | UHD 620 Q4 probe passed, Auto chose CPU. [Four-layer comparison](PHASE_0_RESULTS.md) | Confirm full GPU paths and shared-pool pressure separately |
| NVIDIA discrete GPU | 4B output agreement and 35B divergence | Check per-operation accuracy and fault recovery |
| AMD integrated and discrete Vulkan | No current owner evidence | Repeat independently, including queue and staging limits |
| Linux x64, ARM64 and macOS | CI compiles/links Linux x64 (`GPU=0`, `GPU=1`) and macOS arm64 (`GPU=0`, `GPU=metal`, `GPU=1`); initial M1 Pro 0.8B Q8 runs recorded in [macOS workflows](MACOS_WORKFLOWS.md) | Mac/Metal work paused in favor of Windows CPU + Vulkan; full OS memory, worker recovery, MoltenVK and cross-family runtime parity remain open |
| CUDA, ROCm, Metal and NPU native paths | Opt-in Apple Silicon Metal (`V6–V18`, `WT_Q8A64`) checkpointed on dense Qwen text; CUDA/ROCm/NPU unsupported | Metal paused (*Implemented / unverified* for V8–V18 + V18 Q8 head score audit); resume after Windows CPU + Vulkan goals |

## Phase 1.7 — GPU evidence by device

Treat each device UUID and driver revision as a separate result. The observations below cover the named builds and workloads only.

| Device or build | Compiled route | Detected on current build | Executed on current build | Owner validation |
|---|---|---|---|---|
| Windows CPU-only | Reference operations and unavailable-device stubs | No Vulkan backend | 4B and PC 35B controls | 4B output matched |
| NVIDIA RTX 4060 | Vulkan decoder, optional head, experts, draft, dense and fused operations | 32.0.16.1742 | 4B and 35B layers, head placement varies by run | [Fixed-input scores and allocation sums passed for both, 4B service recovery passed](#finalpc-results) |
| Intel UHD 620 | Same Vulkan binary, device limits apply | 31.0.101.2145 | [Four-layer hybrid](PHASE_0_RESULTS.md) after correcting upload staging | Auto chose CPU. Full placement unverified |
| Other Intel, AMD, NVIDIA and mobile devices | Portable Vulkan source, individual pipeline eligibility unknown | Pending per UUID | Pending per operation | None recorded here |

Use `GPU_EVIDENCE` to identify an opened handle. Match the UUID and driver to the owner's device inventory. Check `GPU_EVIDENCE_PLACEMENT` against the layer plan and `GPU_EVIDENCE_ROUTE` for completed layer calls. Read grouped CPU/GPU use and replay counts from `GPU_EVIDENCE_EXECUTION`. Compare `GPU_EVIDENCE_OPS` before and after a request. Counts are cumulative per handle. An enabled pipeline, a reserved buffer or a submitted command alone cannot establish a correct result. Require the output comparison, successful completion, no device fault and the actual requested route before recording owner validation.

### December 2026 Windows results

December 20 local reports, laptop 024930-9aad1c67 (e06160a) and PC 024217-ee4e2aaf (bea8dd2, same engine). Each route had one diagnostic and three alternating fresh-process runs. Medians below use 4096 context, greedy seed 42, 64 answer tokens, MTP and fast scores off. First answer is measured inside generation. CPU and Auto can have different effective settings.

| Model and device | CPU to Auto prefill tok/s | CPU to Auto decode tok/s | First answer ms | Auto placement |
|---|---:|---:|---:|---|
| Qwen3.5 4B i5-8350U | 20.8 to 20.8 | 5.9 to 6.0 | 1301 to 1300 | CPU after slow but correct UHD 620 Q4 probe |
| Qwen3.5 4B i9-14900KF | 53.6 to 352.8 | 30.7 to 65.4 | 504 to 77 | RTX 4060, 32 layers and head |
| Qwen4 35B A3B i9-14900KF | 36.5 to 67.9 | 24.0 to 23.6 | 1043 to 560 | RTX 4060, 40 layers and head, 2174 expert slots, zero whole expert layers |

4B stdout agreed across machines and routes. PC full-process time fell from 2.864 to 2.736 s on 4B. On 35B it rose from 5.274 to 7.086 s despite generation falling from 3.703 to 3.280 s. Each 35B route produced a different continuation, so timings include different token workloads. GPU owned peak bytes reconciled at 3,543,363,072 and 7,064,445,440 respectively. No observed device loss or uncertain completion. These runs did not induce failures.

#### 35B layer investigation

PC report 20261220-032220-c0160be8, build 7f10a90, Q4 SHA prefix E2ED1A73. All ten routes returned 64 decisions. Every one of the 448 full-score rows selected the highest adjusted score. CPU and Auto reproduced stdout hashes FF2F83B0 and 19DE6A59. After 37 identical IDs, “sends a request to a specific” continued differently. Both candidates were seen and incurred the same 1.5 penalty.

| Step 37, zero-based | ID 2534, address | ID 26748, shelf | Address minus shelf |
|---|---:|---:|---:|
| CPU | 23.4098835 | 23.0542564 | +0.3556271 |
| Grouped Vulkan body, CPU head | 23.1627445 | 23.3473091 | −0.1845646 |
| Auto with full score readback | 23.1828938 | 23.3521652 | −0.1692714 |

The grouped body changed the sign before the final projection moved to the GPU. Grouped CPU-head, manual GPU-head, device pick, device draw and both Auto variants agreed on all 64 IDs. Original and controlled CPU scores matched. Scores already differ at step zero. With 40 Vulkan layers, CPU head and CPU routed experts, the first different ID versus CPU was at step 11 (“vast” versus “giant”). Adding the 2174-slot cache without grouped prefill changed scores at step 1 and IDs at 29 versus that layer-only run. Grouped prefill restored “vast” and reproduced Auto. These observations locate sensitivity in the body. They do not identify a faulty kernel or prove harmless rounding.

**Layer comparison on the PC**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "$HOME\Desktop\vkllm-phase1-pc.ps1" -TraceLayers35B
```

This separate 38-decision comparison requires builds with MoE tracing. One CPU reference is followed by three pairs with cooperative matrices at default and disabled in the child environment. The pairs are GPU layers with CPU routed experts, the same placement with CPU expert IDs and weights substituted, and grouped cached experts. All keep the CPU output head. Verify the cooperative matrix banner and effective placement in each log. Disabling cooperative matrices leaves other Vulkan kernels enabled. Compare original layer-only and grouped IDs through steps 11 and 37 before interpreting instrumentation.

The shared diagnostic records all residual streams and the normalized router input after the attention or recurrent update at MoE layers. Vulkan borrows the input staging region after upload and reads it at the existing hybrid wait. It does not split the layer sequence. `MOE_DIFF` reports relative L2 and maximum absolute error across each batch, expert set changes, order-only changes and maximum weight difference on common IDs. `MOE_ROUTE` prints the first changed set and last row per batch. A missing cooperative banner alone does not prove that a particular kernel ran.

The reference is a private temporary same-build stream of input IDs, vectors and expert decisions, limited to 256 MiB, 128 rows per batch and 64 selected experts per row. Use only the launcher's fresh synthetic run with matched weights. Do not import reference files. Cleanup runs on normal exit or handled errors. After a hard interruption check the reported temporary folder. At a changed input the diagnostic stops comparing and substituting. Ignore subsequent generations from that route. Fixed choices apply only to the uncached hybrid path with routed experts on CPU. They change the computation deliberately. The CPU reference is quantized. These are diagnostic runs, unsuitable for timing or proving quality.

Use the private PC launcher with `-Trace35B` and freshly built executables. This diagnostic targets that 40-layer PC fixture only. It reproduces the two original routes and controls for the batch (512), input policy and device placement in a separate sweep. Check effective layer and expert counts in every log. A 3671 MiB manual expert allowance approximates the observed Auto allocation, without guaranteeing identical slots. Compare only through the first different ID. Zero-based steps include a stop decision if reached. A small score gap can explain sensitivity but cannot prove numerical accuracy.

For plain greedy CLI text with fast scoring, tools, thinking and drafts off, `VKLLM_GREEDY_TRACE=ids` logs selected IDs under native selection. `scores` requests full logits instead of device top-1, then logs the two highest adjusted scores and seen flags. It preserves projection placement where supported. Check that the readback route reproduces native IDs first. The extra readback and logging invalidate speed comparisons. Logs contain recoverable token data. Use synthetic prompts only.

**4B service.** Laptop 025713-a31aa7d3 and 025823-faf24d71, PC 030025-a8ed3e5f. Both platforms returned the expected auth and malformed-request statuses, correct A/B/A answers, two overlapping API successes and healthy follow-up. Both reused 30/51 tokens on a changed question with an unchanged system prompt and gave identical answers across modes. Laptop prefill went from 1.519 to 0.708 s and 1.549 to 0.760 s. PC first token went from 39.17 to 81.34 ms and total from 71.44 to 371.55 ms. PC restore took 18.07 ms, fresh prefill 62.96 ms and parked state occupied 237,410,307 bytes. Queue depth changed with cache mode. These short runs establish reuse only. See the [controlled follow-up](ENGINEERING_PLAN.md#phase-2--adaptive-prefix-caching).

#### Layer comparison results

Owner report 20261220-033904-e1525f61, PC build c690f58, same 35B checkpoint. All seven runs exited successfully. The first different expert set in all six Vulkan runs was layer 0, zero-based prompt slot 3. The first seven selected IDs agreed. CPU selected 150 in eighth place and Vulkan selected 116. Of 38 prompt rows in that layer, eight differed in membership and ten more differed only in order with either cooperative setting. Before the first expert ran, residual relative L2 was 1.544% at default and 1.545% with cooperative matrices disabled. Normalized router input error was 1.723% in both.

| Vulkan route with CPU head | First output difference vs CPU, zero-based | Prompt set changes / 1,520 | Layer 39 residual / router input relative L2 |
|---|---:|---:|---:|
| CPU routed experts | 11 | 552 | 12.65% / 16.01% |
| Same, cooperative matrices off | 37 | 560 | 12.01% / 15.47% |
| CPU IDs and weights fixed | All 38 agreed | 200 | 2.48% / 3.01% |
| Fixed, cooperative matrices off | All 38 agreed | 206 | 2.43% / 2.95% |
| Grouped cache | 37 | 592 | 12.30% / 16.04% |
| Grouped, cooperative matrices off | All 38 agreed | 566 | 11.40% / 14.78% |

Counts in fixed runs describe choices observed before substitution. Both grouped runs processed 172 GPU and 11,988 CPU expert assignments during prefill. Compare only identical histories. The layer-only default route stopped matching inputs at slot 49, the layer-only cooperative-off and grouped default routes at 75. The controls show that routing feedback amplifies earlier differences on this workload. The first disagreement predates routing. Disabling cooperative matrices can change the trajectory but does not eliminate the initial drift. No default or tolerance change follows from this prompt.

#### First-layer results on the RTX 4060

Owner report 20261220-035657-e007d477 on af77162. All seven routes completed. The loaded first layer is DeltaNet with four 2048-wide residual streams, 16 key heads, 32 value heads, key/value dimensions of 128, convolution width 4 and Engram at layer 1. At zero-based prompt slot 3 the initial residuals matched exactly. The first measured difference was already in the mixed input. With cooperative matrices disabled the mixed difference was still 1.36039%.

| Layer 0 stage, default Vulkan layers vs CPU | Relative L2 at slot 3 |
|---|---:|
| Mixed input | 1.35275% |
| Injection | 0.000083% |
| QKV / Z / B and A | 1.80549% / 1.65239% / 1.61974% |
| Convolution / recurrent core / output projection | 2.05414% / 1.62509% / 1.66723% |

For QKV, Z and output respectively, the CPU matched its own Q8-rounded dot reference to relative errors 5.25e-8, 4.70e-8 and 8.04e-8. Vulkan full-activation reference errors were 1.153e-4, 7.55e-5 and 1.908e-4 at default, or 5.73e-8, 5.03e-8 and 8.21e-8 with cooperative matrices disabled. These projections consumed different mixed inputs. They cannot explain the earlier mixing drift.

At the eighth-expert cutoff CPU favored 150 over 116 by 0.000353813. Vulkan favored 116 by 0.00177956, or 0.00179672 with cooperative matrices off. Disabling the register DeltaNet kernel barely changed the initial core error and left this cutoff unchanged.

| Control | First unequal output step vs CPU, zero-based | Layer 39 prefill residual / router input relative L2 |
|---|---:|---:|
| Vulkan layers, CPU routed experts | 11 | 12.65% / 16.01% |
| CPU IDs, recomputed weights | 15 | 2.85% / 3.49% |
| CPU IDs and weights | All 38 matched | 2.48% / 3.01% |

Cooperative-off, register-off and grouped routes first differed at steps 37, 8 and 37 respectively. Expert membership and order account for much of the amplification in this example. The weighting control changes both weights and softmax arithmetic. No individual kernel is proven incorrect. Compare the first hyper-connection against a common double-precision calculation from identical inputs and stored weights. Keep accuracy relative to stored weights separate from original checkpoint quality. No default changes.

#### Hyperconnection accuracy

The PC run at `c6273be` found lower mixed-vector error on both Vulkan paths in all eight measured slots. For slot 3, relative L2 against decoded-weight FP64 was 1.355799e-2 on CPU, 8.584477e-5 on Vulkan and 1.124649e-7 on Vulkan without cooperative matrices. CPU normalization error was 2.026942e-7. CPU down and up projection errors against each projection's Q8-rounded input were 7.200411e-8 and 4.476179e-8, compared with 1.031875e-3 and 5.166492e-3 with full inputs. This isolates activation rounding in the two Q4 projections on this input. Injection used F32 weights.

Owner report `20261220-041817-6d04b889` on `ce384b7` completed all 12 runs. Full CPU activation precision executed 6,316 packed hyperconnection calls per full run with 3 MiB scratch. Mixed error fell in all eight sampled slots. Slot 3 reached 2.713461e-7, with down/up errors 2.90336e-7 and 2.861177e-7. Eighth expert agreement rose from 6/8 to 8/8. At slot 3 the ordered set matched Vulkan with 116 replacing 150, though weights differed.

Full CPU diverged at zero-based step 8 (10220 versus 369 on default CPU and both Vulkan controls). Default CPU first differed from those GPU controls at steps 11 and 37. Paired inputs ended at slot 46. QKV, Z and output errors against local full-input dots remained 0.002772, 0.001828 and 0.006755 versus 5.13e-8, 4.74e-8 and 7.61e-8 for rounded inputs.

| CPU policy, three timed medians after warm-up, 38 prompt and 38 output tokens | Prefill tok/s | Decode tok/s | First answer | Engine time |
|---|---:|---:|---:|---:|
| Default | 42.5 | 24.1 | 0.895 s | 2.466 s |
| Full HC | 40.2 | 19.8 | 0.945 s | 2.866 s |

Outputs were stable within each policy. Different continuations can change expert work. The 17.8% lower decode rate describes this workload only. Keep full precision opt-in. Whole-model quality remains unmeasured.

For optional reproduction, use the precision build with the matching Desktop wrapper.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "$HOME\Desktop\vkllm-phase1-pc.ps1" -CompareHC35B
```

The comparison adds a full-activation CPU route to the three reference captures below. It uses the CPU default record for all comparisons. Interpret paired stages only while the input history matches. Look for lower down, up and mixed error against FP64, then inspect the router cutoff and first token disagreement. Other projections still use their existing arithmetic. Identical generated tokens are not guaranteed.

After tracing, the launcher alternates the two CPU policies for a warm-up each and three timed runs each without trace or memory-report flags. Check the execution counts, median prompt and decode rates and output hashes. The prompt and token budget are matched. Different continuations can select different experts, which affects timing. Report any stopped run before interpreting the results.

Run this separately with the PC hyperconnection build and the original 35B prompt.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "$HOME\Desktop\vkllm-phase1-pc.ps1" -TraceHC35B
```

The launcher runs CPU, Vulkan layers with CPU experts, and the same Vulkan route with cooperative matrices disabled. It uses the same Vulkan-capable executable for all three. The trace requires identical layer-zero input bits across the first eight prompt slots. A mismatch stops comparison. The CPU route supplies the inputs for comparison. Each route independently computes the reference from those inputs and the loaded, decoded weights.

- `MOE_HC_INFO` identifies the rank and projection storage types (0 F32, 1 Q8, 2 Q4). `MOE_HC` reports relative L2 and maximum absolute error against the FP64 calculation, including per-stream RMS normalization, down projection, scaled SiLU, up projection, sigmoid-weighted mixing and the separate injection branch. Compare slot 3 and the summary counts over all eight slots. Lower error means closer to the stored model's arithmetic for that row.
- `MOE_DOT` checks individual projections using each backend's own input at slot 3. Compare full and Q8-rounded activation errors to separate local rounding from inherited differences. `MOE_STAGE` still measures the CPU/Vulkan difference. A forced reference trace adds work, so timing is unsuitable for throughput comparisons.
- This diagnostic cannot determine accuracy against original unquantized weights, whole-model output quality or another model's best execution policy. Keep the default paths unchanged until owner evidence identifies a reproducible source of error.

#### First-layer capture

Run the following on the PC with the dedicated stage build and the original synthetic prompt.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "$HOME\Desktop\vkllm-phase1-pc.ps1" -TraceStages35B
```

The seven variants are CPU, Vulkan layers with CPU experts, cooperative matrices disabled, register DeltaNet kernel disabled, CPU IDs only, CPU IDs plus weights, and grouped cache. Each switch changes one aspect of the plain layer control unless explicitly grouped. The register switch affects eligible recurrent layers only. Capture the loaded layer type and dimensions before interpreting the records.

- `MOE_STAGE` covers the first eight prompt rows at layer 0. Start with equal input, then inspect mixed activations and injection, the applicable projection and mixer stages, output and raw router scores. Check the first growing error at slot 3 alongside the other rows. Extra transfers and barriers make this diagnostic unsuitable for timing.
- `MOE_DOT` samples slot 3 for supported projections. It accumulates dequantized stored weights in double precision with each backend's own input, then with that input rounded to CPU Q8. Both errors use the full-input reference norm. This can distinguish local rounding from upstream drift. It is neither an original-weight reference nor a forced same-input cross-device comparison.
- `MOE_CUTOFF` ranks raw softmax-router logits and reports the gap between the last included and first excluded expert. Inspect actual selected IDs too, since softmax rounding can affect near ties.
- `fixed=2` uses CPU IDs and recomputes weights from the Vulkan run's logits on the host, retaining the configured normalization and scale. Compare against natural selection and `fixed=1` (CPU IDs and weights). This changes both the expert set and its ordering and can introduce host softmax rounding. Never compare after the prefix diverges.

The launcher sets the diagnostic environment only on its children. It needs the same fresh reference for all routes and sufficient unused staging space. It does not alter persistent settings. Stop on missing evidence or mismatched reference records.

### FinalPC results

Owner report `20261220-045202-bfd747c6`, launcher `3466105`, production binaries `ce384b7`, Windows i9-14900KF and RTX 4060 driver 32.0.16.1742. Collection complete with zero review items. The two packages loaded as QWEN4PC1 v2 and VKLLM001 v2.

| Fixed inputs, F16 KV and CPU head | Mean normalized difference / limit | Largest | Top word agreement | Result |
|---|---:|---:|---:|---|
| 4B, 32 GPU layers | 0.020 / 0.20 | 0.25 | 57/57 | Passed |
| 35B, 40 GPU layers, CPU experts | 0.191 / 0.26 | 2.73 | 51/57 | Passed |

The limits apply to the mean. The 35B score check excludes GPU expert work. Separate generation runs were stable within each route. 4B matched across CPU, Auto and CPU-only Auto. The known 35B wording difference persisted without a new defect signal.

| Placement | Owned bytes | Peak bytes | Execution |
|---|---:|---:|---|
| 4B Auto | 3,476,254,208 | 3,543,363,072 | 65 calls, GPU head |
| 35B Auto | 6,741,464,320 | 6,741,464,320 | 130 calls, 2,174 slots used, 172 GPU and 11,988 CPU grouped assignments, CPU head to preserve 256 MB headroom |
| 35B manual | 2,524,943,104 | 2,592,051,968 | CPU head and experts, zero GPU expert slots |

Allocation sums reconciled with no reported allocation, submit, wait or device-loss failures. One timed repeat per route gave CPU → Auto prefill, decode and first-answer time of 51.2 → 346.4 tok/s, 25.5 → 64.8 tok/s and 528 → 79 ms for 4B. For 35B these were 36.6 → 66.6 tok/s, 23.3 → 22.5 tok/s and 1,037 → 571 ms. These observations do not establish sustained speed.

4B HTTP returned the expected 401 and 400. A/B/A and the new question agreed across cache modes. The shared prefix reused 0 versus 30/51 tokens with first answer at 39 versus 92 ms in one observation. Both overlapping APIs returned 200. The server confirmed cancellation after stream reset and recovered. Each of three bursts accepted three requests and rejected two with queue-full 503. Health returned 200 and the recovery answer matched after each burst.

Close this Windows collection. Keep failed replacement and rollback, prefill cancellation, stalled transport, allocation and device failure, other devices and other families unverified. No repeat of the wording trace is requested.

### Consolidated PC collection

Run once on the prepared PC from any PowerShell directory. Close other inference jobs. The private wrapper selects the verified `ce384b7` binaries and both local models. Keep 36 GiB of host RAM available before the 35B stage. This conservative launcher threshold is specific to this collection.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$HOME\Desktop\vkllm-phase1-pc.ps1" -FinalPC
```

The shared launcher accepts `-Machine PC -FinalPC -Model4 ... -Model35 ... -BuildDir ... -BuildRevision ...` without the wrapper. Use the mode alone. It loads models sequentially and writes one Desktop `vkllm-phase1-PC-*.txt`. Keep the partial file on interruption. Rerunning starts a separate report.

| Area | Expected evidence |
|---|---|
| 1.3 | Both models run the existing `--gpu-check` with F16 KV, CPU head and fixed input including eight incremental positions. 35B uses CPU experts. Check the printed normalized error and top-word agreement against the engine thresholds. A numerical exit 2 is flagged for review and collection continues. |
| 1.4 | CPU and Auto each run a diagnostic and one uninstrumented repeat. Check target calls, buffer failures, role and heap sums and simultaneous peak contributions. Compare 35B Auto with CPU experts and head pinned on a separate 40-layer Vulkan run. 4B also exercises Auto on a CPU-only binary. |
| 1.5 | 4B uses queue depth two in both cache modes. Check A/B/A isolation, positive shared system reuse only when enabled, and identical answers after reconnect. |
| 1.6 | Check health, anonymous rejection, malformed request, overlapping chat APIs, a loopback reset after streamed content, server cancellation evidence and three five-request bursts. Expect accepted work and queue-full 503s, followed by health and the original answer after each burst. Missing contention is inconclusive. |
| 1.7 | Review device identity, executable and model hashes, placement and every REVIEW line. Stable 35B wording differences across routes are recorded independently. One repeat cannot establish a speedup. |

`Finished=True` means collection ended. Even zero review items require inspecting the reported routes and raw evidence. Timeouts, unexpected exits and detected device loss or uncertain completion stop collection. Review the partial report before retrying. Keep logs private until local paths have been reviewed.

The collection avoids forced out-of-memory conditions and driver disruption. Actual allocation failure, device loss, disk corruption, scoped checkpoint rollback, prefill interruption, long soaks, other models and other devices remain separate evidence gaps under the [owner sequence](#owner-evidence-sequence). Record only observed coverage.

### Automated Windows evidence collection

From the checkout, point the launcher at local weights and a matching production pair named `vkllm-cpu.exe` and `vkllm-vulkan.exe`. Use absolute paths. The two private Desktop launchers supply these settings on the owner's machines.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\phase1-windows.ps1 -Machine Laptop -Model4 "C:\Models\4b.vklm" -BuildDir "C:\Builds\phase1"
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\phase1-windows.ps1 -Machine PC -Model4 "C:\Models\4b.vklm" -Model35 "C:\Models\35b.vklm" -BuildDir "C:\Builds\phase1"
```

Each run writes one timestamped Desktop text report. It includes local paths, hardware identifiers, hashes, generated answers and logs. Review it before sharing. No downloads or personal INI changes. The launcher uses a temporary empty configuration and fresh processes. It warms each route with diagnostics, then alternates three 64-token runs per route. Compare model hashes, token counts, effective settings and device work before interpreting medians. Auto can choose CPU. A matching stdout hash only covers the printed text.

The 4B loopback server uses CPU on the laptop and Auto on the PC. It records authentication, alternating conversations with caching disabled and enabled, and overlapping calls to both APIs. A completed run means collection finished. Inspect the individual responses and queue times. A short overlap can show zero waiting. The full PC run adds 35B if supplied with at least 12 GiB available RAM. This threshold cannot guarantee fit.

Use `-Quick` for one 32-token timed run per route, `-Include35B` to request the larger model explicitly, `-CpuOnly` to avoid Vulkan or `-SkipServer` to isolate CLI work. Keep partial reports on failure. The launcher compares current CPU and Auto. Prior-build comparisons, other families, cancellation, disconnects and induced faults still need separate evidence.

Use `-ServerOnly` to repeat just the 4B HTTP comparison. The first three requests change the system prompt A/B/A to check isolation. The ordinary server keeps one system checkpoint. Switching to B replaces A, and a hybrid recurrent model cannot rewind an end-of-conversation slot to recover the earlier system state. Zero cached tokens on these three requests is expected on Qwen3.5. The fourth request keeps A's system prompt and changes the question. Look for a positive cached count below the total with caching enabled, zero with it disabled and the same nonempty answer. Queue settings also differ across runs, so compare these single requests before the overlap exercise.

Laptop Qwen3.5 4B CPU observation (e06160a, December 20, 2026): the fourth request reused 30 of 51 prompt tokens versus zero with caching disabled. Prefill took 0.708 s versus 1.519 s in one pair. All four answers matched across modes. This covers consecutive shared system prefixes only.

### Owner control on Windows

Check a safe upload refusal with an Auto-selected positive layer count against the same explicitly pinned count. Only the optional plan can fall back to CPU. Failed device work or uncertain completion must abort. File-only diagnostics should still work with an unrelated GPU head setting in the INI.

Use a local model-only INI and the same model library for each executable. Run from the checkout. Keep the CPU and Vulkan logs separate. The example uses the PC's private builds. Replace the two paths for another installation.

```powershell
$opts = @('--memory-report','--config','bench/rtx4060-check/4b.ini','--models-dir','H:\Models',
          '--temp','0','--effort','off','-n','128','-p','Explain how computer memory works.')
$env:VKLLM_GPU_TRAFFIC = '1'
.\bench\phase1\vkllm-cpu.exe @opts --gpu 0 --draft-gpu-layers 0 2>&1 | Tee-Object bench/phase1/cpu.log
.\bench\phase1\vkllm-baseline-vulkan.exe @opts --auto --auto-explain 2>&1 | Tee-Object bench/phase1/before.log
.\bench\phase1\vkllm-vulkan.exe @opts --auto --auto-explain 2>&1 | Tee-Object bench/phase1/after.log
Remove-Item Env:VKLLM_GPU_TRAFFIC
```

Compare the generated text separately from stderr and confirm identical effective settings for the two Vulkan builds. Reconcile current role and owned heap sums independently against reserved bytes, and the simultaneous role contributions against peak bytes. Repeat with the 35B INI and fresh log names. Compare a run without reporting and timing. For performance, warm each build and alternate at least three matched repetitions. Record medians separately for each model and route. Exercise [state and failure recovery](VULKAN_ACCOUNTING.md) independently. A normal completion cannot establish failure handling.

## Owner evidence sequence

1. **1.1–1.2** Identify the exact file and revision. Compare package identification with the full loader, conversion metadata and invalid-option rejection. Include explicit zero and off values. No implicit downloads or configuration writes.
2. **1.3** Compare CPU reference outputs first, then each accelerated operation. Record shape, data type, tolerances, maximum error, finite outputs, sampled rows versus full comparisons and dispatch counts. Exercise cancellation mid-operation, missing weights and unsupported shapes. [Operation contract](PROJECTION_CONTRACT.md).
3. **1.4** Use the [memory reporting commands](MEMORY_REPORT.md). Record OS process peak, retained requests, placement, mapping extent, workspace and device reservations separately. Compare matched inputs with reporting off and on. Record cold and warm runs independently. A dry run cannot measure a peak.
4. **1.5** Alternate two unrelated histories with identical answer text, change template or API and compare with cold generation. Repeat with scoped, unscoped and disabled caches. Inject corrupt, short and failed disk writes, allocation failure, cancellation during capture, truncated history and reset. A prior valid cache must survive failed replacement. [Session contract](SESSION_LIFECYCLE.md).
5. **1.6** Exercise fixed and chunked bodies, stalled reads and sends, client reset, half-close, full queue, cancellation during prefill, generation and speech, then a fresh request. Verify no stale answer, engine lease or pending worker remains. [Service limits](SERVICE_RECOVERY.md).
6. **1.7** Record each result against its specific row, revision and device. Update the support page only to the tested scope. Keep unsupported or unmeasured cells explicit. A successful compile alone never promotes a row.

For each owner result record date, Git SHA, executable/build flags, OS, CPU and RAM, GPU/driver, model digest, tokenizer, precision, exact command with private values removed, reference, tolerances, settings, output comparison, cold/warm repetitions, peak bytes, failure and recovery outcome, and unresolved gaps. Keep raw prompts, API keys, private models and logs outside Git. Compare speed only after matching quality and placement.

## Planned LUT execution layer validation gates

Every `L0–L5` route in the [hardware-adaptive LUT execution layer](LUT_EXECUTION_LAYER.md) stays opt-in and **Implemented / unverified** until the owner records matched evidence closing all three gates below before promoting any route to default (see [roadmap](ENGINEERING_PLAN.md#phase-2--hardware-adaptive-lut-execution-layer-planned-opt-in)).

- **Numerical & precision gates.** Separate bit-exact / FP32-LUT algebraic equivalence (`<= 1e-6` relative L2 via `projection_f32_compare` against the FP64 decoded-weight reference) from bounded `int16` activation-LUT quantization (`< 2e-4` relative L2, with zero silent weight requantization). Cover signed and affine zero-points (`d_b * q - m_b`), non-multiple-of-32 tails, integer overflow bounds across block accumulations, and multi-prompt KL divergence, perplexity and coding sanity checks.
- **Memory, cache & safety gates.** Reconcile `--memory-report` accounting across `RM_SCRATCH`, `MEMORY_NATIVE`, and `GPU_MEMORY` (0-byte unexpected delta on non-GPU routes and full ledger reconciliation on Vulkan routes). Record `.vklut` sidecar size and build time, verify SHA-256 corruption and metadata-mismatch rejection with clean fallback to the uncached route, enforce zero executable code in cache artifacts, and confirm preservation of MTP, SoloSpec, AutoCopy, KV caches and session isolation/rollback.
- **Matched end-to-end performance & roofline gates.** Run owner-controlled, matched comparisons holding model checkpoint, quantization, prompts, context length, sampler and hardware identical across current `vkllm`, LUT-enabled `vkllm`, `llama.cpp`, and specialist references (`T-MAC`, `bitnet.cpp` where applicable). Report TTFT, prefill and decode `tok/s`, RAM and VRAM peaks, achieved GB/s against the hardware roofline ceiling, and power/energy readings where exposed.
