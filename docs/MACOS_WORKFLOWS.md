# vkllm on Apple Silicon

**Partial support (M1 and newer) — checkpointed and paused while Windows CPU + Vulkan take priority.** All three executables link on an arm64 Mac. Unified memory lets Apple Silicon hold larger models, but active tuning is paused in favor of Windows x64 CPU and Vulkan (`i9` + discrete RTX and integrated Intel GPU laptops); see [engineering priorities](ENGINEERING_PLAN.md#active-hardware-focus--windows-cpu-and-vulkan-first-apple-silicon-paused). The owner still needs to confirm broader device execution, output quality, memory recovery and Windows workflow parity when macOS work resumes. Intel Macs are outside this scope.

## Build from the repository root

Install Xcode Command Line Tools. Each command produces a separate executable. Darwin still defaults to CPU.

| Command | Output | Intended use |
|---|---|---|
| `make -B CC=clang GPU=0` | `./vkllm` | Portable CPU reference |
| `make -B CC=clang CXX=clang++ GPU=metal` | `./vkllm-metal` | CPU plus explicit native Metal operations |
| `make -B CC=clang GPU=1` | `./vkllm-vulkan` | Vulkan via a separately installed macOS loader and MoltenVK |

Native Metal links Foundation, Metal and libc++. The Objective-C++ file owns ARC objects behind an opaque C handle. The portable build needs none of those dependencies. Metal compiles its embedded shader source on the selected device at session creation. A successful host build cannot validate those shaders.

## Choose a model

Use `--list-models` with the configured library or `--models-dir DIR`. `--setup` creates a local profile. See [configuration discovery](FULL_GUIDE.md#linux-and-macos) and the [model inventory](../SUPPORTED_MODELS.md). Existing Python conversion tools and their family-specific validation remain applicable. Use an existing native package or an explicitly supported direct GGUF route. A matching suffix alone does not establish compatibility.

Optional acquisition uses the existing download path. Review model terms and available disk space first.

```sh
./vkllm --pull Topurrra/Qwen3.5-4B-VKLM --pull-only
```

## Owner comparison

Set `MODEL` to the absolute path of a local classic text package. Begin with a dense Qwen model. Use the same package and settings on Windows and macOS. These examples assume the output names in the table above. The Desktop dashboard uses the local build directory instead.

```sh
./vkllm --memory-report --config /dev/null -m "$MODEL" --gpu 0 --temp 0 --mtp off --fast-scores off -c 2048 -n 48 -p "Explain why the sky looks blue."
./vkllm-metal --list-gpus
./vkllm-metal --memory-report --config /dev/null -m "$MODEL" --metal --temp 0 --mtp off --fast-scores off -c 2048 -n 48 -p "Explain why the sky looks blue."
```

`--config /dev/null` keeps saved GPU pins and model profiles out of this comparison. For normal use the Metal executable accepts `metal = on` in a dedicated INI or `--metal` on the CLI. Omit it for CPU. Metal is manual. Do not combine it with Auto placement, explicit GPU layer/device/head settings, shared prefix pages or tuning. The server uses the same serialized model session. An explicit setup failure reports an error. Unsupported operations rerun on the CPU.

| Operation | Native Metal eligibility | Reference or fallback |
|---|---|---|
| Matrix products | Validated rows with matching row size and sufficient workspace. F32, F16, Q8, Q4, Q2, Q3, Q2A, IQ4NL, KF4, GGUF Q4_K and Q6_K. ARM text activations retain their block scales and sums. | Shared CPU row dispatch. Exact singleton verification jobs stay on CPU. |
| Expert and draft paths | Matrix jobs submitted through the same decoder dispatcher, including routed experts. | Routing, acceptance, rejection and state remain with the runtime. Separate draft models remain CPU. |
| Causal attention | Contiguous initialized dense KV rows, F16/Q8/Q4, grouped heads and optional windows, width up to 512. | CPU maintains KV, rotary positions, paging, selected indices and verification forks. Large scans fall back. |
| Dense feed-forward | Paired SiLU or tanh-GELU gate and up activations. | Existing CPU function for other layouts and exact verification. |
| Vision | Validated F16/F32 patch, block and merger projections with full-precision inputs. | CPU preprocessing, encoder attention and quantized vision projections. |
| Other families | Dedicated speech, video, Lightning and DiffusionGemma entry points retain their existing CPU and eligible Vulkan paths. | No native Metal coverage claim for these graphs. |

The session allocates one shared arena capped at 64 MiB, one sixteenth of estimated available RAM, the device buffer limit and remaining recommended working set, whichever is smallest. These are admission limits, not measured optimal sizes. Eligible buffers are shared directly. Other rows use the arena. A dependent run waits once before publishing state and outputs. A failed command or nonfinite output disables further offload and triggers CPU recomputation. The opt-in pressure controller can release the arena at a serialized boundary. Restart to request Metal again. See [memory readings](MEMORY_REPORT.md#apple-silicon-memory-readings).

`METAL_OPEN` means setup succeeded. Inspect `METAL_ROUTE` for completed projection tiles, attention calls, gate calls, fallback jobs, transfers and failures. Counts accumulate over the session. Positive counters establish which operations completed. They cannot establish quality or full-layer offload. Full GPU layer counts continue to describe the Vulkan route.

## Vulkan compatibility

This build uses vendored headers. At runtime install a compatible [MoltenVK distribution](https://github.com/KhronosGroup/MoltenVK/blob/main/README.md). The loader checks the system MoltenVK framework and common /opt/homebrew/lib and /usr/local/lib dylibs. A Vulkan loader must also be able to find its ICD. Portability enumeration and the advertised portability subset are enabled. Discovery still requires Vulkan 1.2, buffer device addresses and a compute queue for eligibility. Existing identity, shader and admission requirements apply.

```sh
./vkllm-vulkan --list-gpus
./vkllm-vulkan --config /dev/null -m "$MODEL" --gpu-check
```

If discovery fails, record the loader and MoltenVK versions and the complete diagnostic. A listed device may still reject a shader. Check mode-specific placement and compare actual outputs before claiming Vulkan parity. Do not use the Vulkan check to certify native Metal.

## Application checks

Repeat the CPU and Metal comparison with a supported MoE package. Check short prompts, long prompts near context capacity, repeated turns, cancellation and retry. Compare full scores or first divergence where possible. Record the model revision, weight and KV formats, prompt, sampling, thread count, OS, chip, memory and build. Agree on numerical tolerances before marking a family validated.

For a vision-capable package add `--image "$IMAGE"` to the matched text commands. Use identical inputs and compare the answer and image token count. For serving, start the server below and issue the request from another terminal. Use a local non-sensitive prompt. Stop the stream, reconnect and stop the server with Ctrl+C.

```sh
./vkllm-metal --memory-report --config /dev/null -m "$MODEL" --metal --memory-pressure on --serve 127.0.0.1:8080
```

```sh
curl -fsS http://127.0.0.1:8080/health
curl -N -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Count to ten."}],"stream":true,"max_tokens":48}' http://127.0.0.1:8080/v1/chat/completions
```

Use matching assets for the independent media commands. Pick new output filenames. The examples assume Georgian-capable speech packages and a compatible FlashHead model. For optional [Sherpa](SHERPA.md) use an absolute path to a compatible arm64 dynamic library and its dependencies.

```sh
./vkllm --memory-report --transcribe -m "$ASR" --language ka --audio "$WAV" --gpu 0
./vkllm --memory-report --synthesize -m "$TTS" --text "გამარჯობა!" --output new.wav --seed 87021 --gpu 0
./vkllm --memory-report --animate -m "$VIDEO" --portrait "$PORTRAIT" --audio "$WAV" --video new.avi --gpu auto
```

See [recognition](ASR.md), [synthesis](OMNIVOICE.md), [video](FLASHHEAD.md) and [distribution](MACOS_DISTRIBUTION.md). No release, signing, optimization or benchmark approval is implied.

## Q8 performance and numerical isolation on Apple Silicon

The owner requested macOS optimization with reuse across compatible platforms. Runtime comparisons here cover Apple Silicon only. All new comparisons need owner execution. Use one local model revision and keep the same executable directory, prompt, thread count, context, sampling and cache policy. Run each mode separately. Keep the CPU reference with full scores and MTP disabled. Use a dense native Q8 package first.

| Mode | Eligible work | Evidence to read |
|---|---|---|
| CPU executable with `--gpu 0` | ARM64 SDOT shares inputs across four Q8 rows. Single-token CPU projections can write directly into the destination. | Compare the output and decode rate with the earlier executable. |
| Metal executable with `--metal-head` | Only the full Q8 vocabulary projection. Use `--fast-scores off`. | Expect mapped Q8 jobs and roughly one submission per full scoring step. |
| Metal executable with `--metal-q8` | Q8 projections with compatible aligned native rows. Attention, gates and other weights stay on CPU. | Check mapped jobs, batch count and first output divergence. |
| Metal executable with `--metal` | Mapped Q8 jobs plus eligible mixed operations described above. | Compare submissions, copied input, streamed weights, output and failure status. |

The three Metal switches are mutually exclusive. The Q8 route borrows the session's page-aligned file mapping through [Metal's no-copy buffer API](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29?language=objc). Only complete, aligned matrices inside the logical file extent can use it. The mapping and arena must fit half the observed host availability and the device's remaining recommended working set. A mapped view can still incur physical page-ins. Do not count its extent as an extra allocation or infer zero memory traffic. The two Q8-specific modes reject an unavailable mapping. Mixed mode can retain the original staged path. Separate draft files and temporary weights cannot reuse the target mapping.

Each group of up to eight independent matrix jobs shares a command buffer. Matrices with identical input pointers, shape and scales share one activation upload. Results publish after completion and a finite-value check. `METAL_WORK` reports submissions, mapped jobs, Q8 batches and staged weight bytes. Copy counters exclude GPU reads from the mapped file. Review these alongside `METAL_ROUTE`. If mapped jobs are zero, do not credit the new path for a speed or output result.

The earlier Metal F16 attention and F32 matrix code used serial floating-point reductions. They now follow the ARM grouping. The Q8 kernel preserves the CPU's four integer lanes, scale multiplication, fused accumulation and pairwise reduction. CPU and GPU transcendental functions can still round differently. Matching generated words is useful evidence but cannot prove equal logits. If the modes diverge, record the first different token and use the existing fixed-input logits workflow on the same token IDs before comparing later outputs.


### Q8 owner comparison

Run `bash scripts/macos-q8.sh` from the checkout. Choose the original symmetric Qwen3.5 0.8B Q8 file or pass its path as the first argument. The launcher adds the local affine model automatically. It prints a new `build/macos/q8-v18.*/report.log` path on every run. Preserve partial logs and rerun the same command after an interruption. See [V18](#v18-owner-comparison).

| M1 Pro 0.8B Q8, v2 single run | Decode tok/s | First answer | Submissions | Visible output |
|---|---:|---:|---:|---|
| CPU | 54.5 | 78 ms | 0 | Reference |
| Head | 53.2 | 93 ms | 48 | Matched |
| Q8 | 22.7 | 181 ms | 4,752 | Matched |
| Mixed | 14.2 | 215 ms | 7,986 | Diverged at Physics / Nature |

**Owner evidence for v3.** On M1 Pro with the same 20-token prompt and 48-token budget, three-run decode medians were 45.1 CPU, 51.1 head, 19.4 Q8 and 45.0 mixed. All twelve visible answers matched. Restoring GPU gate activation or attention independently changed the text. F32 siblings alone matched. V3 mixed used 1,296 submissions with CPU activation and attention. The CPU decline from a single v2 run needs a matched comparison.

**Owner evidence for v4.** Three-run decode medians on the same M1 Pro were 54.9 CPU, 55.4 head, 29.1 Q8 and 43.5 mixed. The archived v3 CPU measured 58.2. Mixed used 1,590 submissions including 294 attention scans and 1,176 fused gates. GPU attention reproduced the changed heading alone. The gate alone matched CPU. An independent ten-request oMLX 0.8.8 comparison produced the mixed heading each time at 146.1 tok/s median. That comparison used the same device, prompt, 48-token budget, temperature zero, thinking disabled and zero cached prompt tokens. The warm server used [MLX 8-bit affine weights](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-8bit/tree/45917392c34ba9b095b192a5acfad126ab764ed9) with groups of 64. The CLI used native symmetric Q8 blocks of 32. Process lifetime, quantization and timing boundaries differ. Text agreement does not establish exact logit parity.

### V5 decode path

**Validated for execution on M1 Pro with Qwen3.5 0.8B Q8.** This is partial acceleration. A native text run combines eligible dense recurrent layers until an attention layer, another incompatible consumer or the batch limit. The underlying operation contract is [DeltaDecodeRun](../src/operations/public/delta_decode.h). CPU and Vulkan retain their existing state and scheduling. No additional dependencies are required on those paths.

| Operation | Eligibility and behavior |
|---|---|
| CPU singleton projections | Direct four-row writes. Apple ARM64 SDOT uses vector scale conversion. Define `VKLLM_DECODE_SCRATCH` and `VKLLM_ARM_Q8_TABLE` for the earlier Apple choices. `VKLLM_ARM_Q8_REFERENCE` forces single-row ARM dispatch. |
| Mapped Q8 | Two input tokens share a weight row for even, unpaired prompts. Large even decode projections reuse the paired shader across row halves. Other shapes retain the original lane reduction. |
| DeltaNet + dense SwiGLU | A single committed token, one residual stream, 128-wide key/value heads, four convolution taps, F32 A/B projections and mapped native Q8 matrices. Supports grouped value heads. Unsupported geometry, validation, calibration, adapters, speculation, captures, profiling, skip paths and non-dense blocks retain the prior route. |
| Recurrent state | A shared input bank and separate tentative output. Each run packs RMS-normalized activations, computes QKV/Z and rates, performs convolution, normalizes Q/K, advances recurrence, gates and quantizes the output, and performs residual and dense MLP work. All dependent dispatches share one command buffer. The host only publishes hidden state, convolution history and bank changes together after successful completion. |
| Attention | The CPU writes KV. Compatible page-aligned buffers are read directly by Metal. Non-aligned views use staging. The CPU still handles rotary transforms, sampling and other unsupported work. |

For the local 0.8B file, check `METAL_DECODE enabled=1`, positive `delta_layers`, fewer `runs` than layers, `kv_direct`, `ring_direct`, `paired_rows`, and zero unexpected rejections, failures and fallbacks. Check submissions against the archived mixed control. `dispatches` counts operations inside recurrent runs only. Compare prompt tokens, actual generated text, first answer, committed decode, and host memory. A missing advanced shader can leave standard Metal operational. Zero accelerated layers do not validate the new path.

`VKLLM_METAL_COMPARE=v4` selects previous placement in the current binary. `gate`, `attention`, `v3` and `legacy` isolate placement choices. The separate archived binaries provide real previous-build controls. The OS file cache is uncontrolled. Retain first-run data separately and compare repeated medians and tails. For differences, compare fixed-input logits and state at the first divergent step.

Before broadening placement, repeat on a different dense family, an MoE package and another Apple generation. Compare 4B and 35B separately with matched context, output budget, threads, sampling and cache conditions. Check persistent state and long-context behavior, memory pressure, tail latency and comparable competitor builds separately. Other ARM64 and x86 platforms require their own owner comparisons.


### V6 mixed decode and prefill

**Validated for execution on the M1 Pro 0.8B Q8 comparison.** The M1 Pro V5 controls measured 75.0 CPU, 68.6 head, 28.2 mapped Q8 and 52.8 mixed decode tok/s. Mixed took 1,014 submissions, 288 recurrent runs and 91.62 MB of host readback. Its visible text matched the warm oMLX comparison above. The CPU heading still differed.

| Change | Evidence in the owner report |
|---|---|
| Command timing | METAL_TIME reports cumulative GPU milliseconds per command category and overlapping host wait time. Compare timed with submissions. The profile diagnostic isolates individual first-run stack dispatches in METAL_KERNEL. Its serialized timings include command overhead. Exclude it from throughput comparisons. |
| Resident intermediates | One hidden upload and readback per eligible run of up to 32 layers. Check runs and copied bytes. New KV rows, convolution history and state are published after success. |
| Mixed stack | Native gated Q8 attention with mapped F16 KV, Q/K normalization, ordinary text rotary positions and dense SwiGLU can join DeltaNet. Check joined_attention and submissions against no-chain. Windowed, indexed, shared KV, unsupported geometry or special consumers retain earlier routes. |
| Vocabulary selection | For unmasked single-token greedy decode with GPU sampling enabled and fast scores off, mapped Q8 scores and a two-pass reduction share a command. Only the winning score and ID return. Compare picks and output against no-pick. Other sampling modes use full scores. |
| Decode projections | Four rows share packed input for eligible unpaired Q8 matrices with at least 4096 rows divisible by four. Compare four_rows with no-four. |
| Prompt projections | Four prompt tokens share each weight row for unpaired Q8 batches divisible by four. Compare four_tokens and prompt rate against no-tile. Other shapes retain previous kernels. |

The shared C contract checks layer capabilities independently of family names. Metal dispatch, shared buffers and SIMD reductions are Apple-specific. CPU and Vulkan scheduling are unchanged. The v5 diagnostic uses the previous execution paths while retaining instrumentation. The archived V5 binaries are the timing controls. Gate and attention diagnostics isolate placement. Check for shader fallback messages, failed commands, zero counters, changed output and first-answer regressions before drawing speed conclusions.


### V7 cooperative Metal projections

**Validated for execution on the M1 Pro Qwen3.5 0.8B Q8 run.** The previous owner comparison measured 55.8 tok/s V6 mixed and 52.5 archived V5 mixed. Single diagnostics reached 60.6 tok/s without four-row decode and 152 ms to first answer without four-token prefill. V7 keeps the original V6 binary as a control and measures both switches off together. The warm oMLX result of 146.1 tok/s remains a separate reference with different quantization and timing boundaries.

The [C projection policy](../src/operations/public/q8_projection.h) takes shape, pairing and backend capabilities. The current consumer is Metal. CPU and Vulkan keep their existing scheduling. The new kernels use native symmetric Q8 rows and the existing state layout. Design references include [MLX 0.32.5 dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp) and [oMLX 0.8.8 recurrent preparation](https://github.com/jundot/omlx/blob/v0.8.8/omlx/patches/qwen35_gdn_prework.py). No MLX installation or model conversion is required.

| Owner run | What to compare |
|---|---|
| metal | METAL_V7 enabled=1. Check simd_q8, matrix_q8, simd_delta and fused_head at request completion. The initial dispatch threshold is 1,024 output rows. It is provisional. |
| packed vs float-q8 | Both expand cooperative decode to eligible matrices with four or more rows. Only float-q8 consumes available FP32 activations directly inside the stack. Check float_q8 and generated text. Prefill and unsupported paths retain packed input. |
| control | V6 placement with four-row decode and four-token prefill both disabled. |
| cpu, head, q8, cpu-v6, metal-v6 | Earlier placement controls and archived executables. Compare first round separately, then rotated repeats and medians. |
| no-simd, no-delta | Disable cooperative projections or the parallel recurrent update independently. The 128-wide update holds four state elements per lane across prediction and update. Reduction order can change logits. |
| no-matrix | Disable shared 8 × 8 prompt tiles. Compare prompt rate and first answer for the 20-token input. Short or paired jobs retain earlier routes. |
| no-fusion | Compare submissions with the normal mixed run. Eligible final stacks encode RMS normalization, the mapped vocabulary projection and greedy selection in the same command. GPU time for this head moves into stack time. Normalized features remain available for rescoring. |
| v6, v5, profile | Earlier paths in the new binary and serialized first-stack timing. Exclude diagnostics from speed medians. |

The launcher uses context 2048, 48 generated tokens, temperature zero, concurrency one, MTP and fast scores disabled. A shader compilation failure can leave V6 running. Check warnings, counters, CPU fallbacks, exact visible output, timing and peak memory before accepting gains. If text differs, compare fixed-prefix logits and recurrent state before selecting a default. The short prompt cannot establish long-context, cross-model or other-device parity.


### V8 Metal comparison

**Validated for execution on the M1 Pro 0.8B Q8 comparison.** V7 owner medians on M1 Pro were 86.6 tok/s default, 87.9 packed and 90.6 Float-Q8. Float matched the visible oMLX answer three times. Packed changed the wording. CPU measured 74.8 tok/s and finished this short request in 701 ms versus 708 ms for Float-Q8. The oMLX median was 146.1 tok/s with a warm server and affine groups of 64. Compare the same native Q8 file with V7 before drawing conclusions across formats.

Source review covered MLX 0.32.5 quantized block loading and matrix multiply, MLX-VLM 0.8.1 Qwen3.5 gate/up, key-contiguous recurrent state and MLX-LM 0d4d3d04 asynchronous sampling. The oMLX Q8 MLP prefill patch requires 16,384 tokens. This comparison uses 20. V8 uses original Metal kernels and retains the existing package and CPU state layouts.

| V8 change | METAL_V8 counter | Control and limits |
|---|---|---|
| Two adjacent SwiGLU output pairs per SIMD group | mlp | no-mlp uses the previous four-pair projection. |
| 16 × 16 tiled prompt with SIMD matrix multiply | prompt_mma | no-prefill uses earlier projection kernels. Requires Apple GPU family 7 or newer, 128 threads, 6 KiB shared memory and supported shapes. Includes single projections and fused gate/up. |
| Aligned 8-byte weight reads with shared block scales | stripes | no-layout retains the native four-byte reads. Aligned 256-column stripes only. No permanent weight copy. |
| Eight neighboring value columns across each SIMD group | grouped_state | no-state keeps V7 reduction order and register footprint. Uses 128-wide heads and four taps. |
| Submit the first four layers while encoding the remainder | overlapped | no-overlap uses one command. Normal runs of at least eight layers can add a submission per token. Check total time and CPU waits. Both commands must complete before publication. No speculative lookahead. |
| FP32 inputs for eligible prompt and standalone Q8 operations | direct_features | no-float retains V7 float decode but disables the expansion. packed uses packed input throughout. Existing packed CPU preparation remains available for fallback. |

The default mixed V8 mode is metal. Compare it with metal-v7 (archived binary with float-q8), float-q8 (V7 route in the new binary), packed and no-prefill. These plus cpu, cpu-v7, head and q8 run three times. The five other component controls, profile and v7 run once. Profile serializes first-stack operations and disables overlap and final fusion. For a clean speed comparison exclude diagnostics.

Check METAL_V8 at request completion, shader warnings, failures, route counters, output text, first answer, prompt rate, committed decode, process memory and total latency. Missing matrix support can leave decode operational. Changed float precision and reduction order need fixed-prefix comparisons before recommending defaults. The shared C eligibility helper is backend independent. Only Metal uses these new kernels. CPU and Vulkan scheduling remain unchanged.


### V9 decode and numerical diagnostics

**Validated for execution on the M1 Pro 0.8B Q8 comparison.** On the previous M1 Pro comparison, V8 mixed measured 89.6 decode tok/s, 198.5 prompt tok/s, 101 ms to first answer and 635 ms total. Disabling striped loads reached 95.8 decode tok/s once. Removing overlap took 635 ms once. These observations motivate the comparison. Neither change has demonstrated a repeated win yet.

The installed MLX 0.32.5 [8-bit reduction and vector loop](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/quantized.h) uses floating accumulation and separate affine scales and biases. The installed Qwen3.5 model uses BF16 scales. V9 retains native symmetric 32-value blocks and FP16 scales, uses direct scale loads and measures BF16 only for the single-use SwiGLU intermediate. It does not convert weights or require MLX.

| Three rotated rounds | Interpretation |
|---|---|
| cpu, cpu-v8, metal-v8 | Current CPU and archived CPU and mixed controls. Keep first-process times separate. |
| no-layout, no-overlap | Archived V8 with only one change per run. Check V8 stripes and overlapped counters. |
| base9 | Both changes together with the previous projection kernels. V9 omits speculative early submissions and scale shuffles. The V8 prompt matrix path remains available. |
| metal | V9 FP32 candidate. Check METAL_V9 enabled, direct_rows and long_rows together with V8 prompt_mma and V7 fused_head. |
| no-direct, no-long | Disable the aligned 8-byte reads or long reductions separately. Long contractions have two rows per SIMD group and independent partial sums. [Shape eligibility](../src/operations/public/q8_projection.h) is shared C. Metal requires complete 32-lane groups. CPU and Vulkan execution are unchanged. |
| bf16 | Round the gate/up output to BF16 with ties to even only when its immediate consumer can expand it to FP32. Verify bf16_pairs and compare text with metal. Weight and activation byte counters describe logical payload, not measured DRAM traffic or allocated memory. |

The five other diagnostics cover head, Q8, packed, V8 placement and serialized profiling. Use the normal output for visible parity. Avoid combining diagnostic times with speed medians. The archived oMLX comparison measured 146.1 tok/s with 8-bit affine weights and a warm server, so timings and quantization differ.

The last seven processes use full score rows. The launcher reads CPU token IDs from GREEDY_TRACE and supplies those IDs through VKLLM_GREEDY_PREFIX to the Metal, BF16, base9, head, attention and gate comparisons. This diagnostic applies only to eligible unconstrained greedy text. Each step records the natural prediction, CPU reference ID, penalized reference score, loss to the winner and top-two margin. The reference ID advances the prefix and presence set. Emitted replay text is forced. PREFIX_SUMMARY reports disagreement on the same CPU history. The trace disables device-only picking, so it cannot by itself establish fused-pick correctness.

RESIDUAL_SUMMARY compares fingerprints of the final prompt row after each layer and the completed hidden row for each decode step. A mismatch locates a numerical difference at a sampled boundary. Inspect RMS, peak and score margins before inferring a quality problem. Trace positions and layers are zero-based. Retain partial logs if a shader falls back or a reference is incomplete. Longer contexts, other families and Apple generations require separate owner measurements before broadening the defaults.


### V10 gate, vocabulary and attention comparison

**Implemented / unverified on top of c79f28e.** V9 owner medians on the M1 Pro were 103.7 decode tok/s, 206.9 prompt tok/s and 561 ms total. The V9 BF16 intermediate measured 103.6 decode tok/s. CPU favored Physics over Nature by 0.0503 at step 45. Metal favored Nature by 0.1492, and the attention diagnostic by 0.0113. These measurements do not establish which operation first changes the decision.

The installed MLX-VLM 0.8.1 Qwen3.5 MLP computes two projections followed by SwiGLU, and uses the embedding as the tied vocabulary projection. MLX 0.32.5 reads separate affine scale and bias arrays. Its vector attention source uses SIMD reductions and online softmax. V10 retains native symmetric Q8, existing model files and the ordered attention computation. Its [tile eligibility](../src/operations/public/q8_projection.h) is portable C. Only Metal consumes these new kernels. No MLX runtime is required.

| Three rotated rounds | Evidence to check |
|---|---|
| cpu, cpu-v9, metal-v9 | Match the archived V9 binaries and model digest. Separate first-process results from subsequent runs. |
| metal vs no-gate4 | METAL_V10 gate4 counts four adjacent gate/up pairs sharing FP32 inputs. Unsupported or unaligned dimensions retain earlier projections. |
| no-fold | The normal path integrates each pending residual addition into the next RMS normalization. Compare folded and dispatch counts. A run without a terminal consumer still writes the complete hidden row. |
| no-top | Eligible unmasked greedy decode reduces four vocabulary rows into a scored candidate before the existing final reductions. Compare top, picks and visible text. Full scores remain available through the previous paths. |
| split | Optional vocabulary-only value and scale planes duplicate mapped data in shared memory. Check split, split_bytes and split_ms before comparing decode. Skip above 512 MiB or half remaining session room. No disk conversion. |
| compact | BF16 storage for eligible normalized MLP inputs and SwiGLU outputs with FP32 accumulation. Check compact_norm, bf16_pairs and exact visible answers. The default stays FP32. |

Seven diagnostics include head, q8, v9, bf16, head-time, split-time and profile. The two head timers put projection and selection in a separate command after final normalization. weight_GB_s divides logical weight bytes by valid GPU command time including selection. It is effective throughput, not a DRAM counter. Exclude these extra submissions and serialized profiles from speed medians.

Seven fixed-prefix processes capture CPU, metal, compact, v9, head, attention and gate scores. VKLLM_ATTENTION_TRACE=1 enables bounded diagnostics on standalone dense F16 KV scans with at most 256 positions and no sliding window. The attention mode includes standalone decode. Chained stacks expose only their standalone scans. ATTENTION_TRACE shows maximum absolute local error for each stage using the GPU inputs to that stage. The CPU references are kv_dot, scaling, peak, expf, ordered sum, division and kv_axpy before output gating. Indices use flattened query/head/key for per-score operations, query/head for peak and sum, and query/head/channel for value output. ATTENTION_SUMMARY identifies the first scan with an observed difference in stage order. It cannot prove the cause of the later rank change. Check matched history, CPU margins, normal picks and unsupported paths separately.


### V11 grouped decode and rounding comparison

**Measured on M1 Pro** on the macOS worktree based on c79f28e. Historical owner run with the same M1 Pro, Qwen3.5 0.8B symmetric Q8 package, 20-token sky prompt, 2,048 context, 48 generated tokens, greedy, single request, MTP and fast scores off. See the [owner command](#q8-owner-comparison). Compare the three rounds by mode, including visible output, decode, prefill, first answer, total latency and memory. Report failed shader compilation, missing counters and fallback separately. The report includes executable hashes, build flags when available, system version and package digest.

The installed MLX-VLM 0.8.1 Qwen3.5 MLP projects gate and up independently. MLX 0.32.5 [selects four rows per SIMD group for Q8](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L487-L495). Its narrower option targets NVFP4 on a specific architecture. Its [encoder](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L392-L446) tracks buffer conflicts and its [evaluator](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/eval.cpp#L63-L80) batches commits. The vkllm decoder already submits a whole stack. Its shared arena requires ordering between consumers. V11 groups only independent outputs within that ordering. The narrower Q8 tile and local gate exchange are vkllm experiments.

| Question | Evidence |
|---|---|
| Does exponential rounding explain token 46? | Compare cpu, cpu-shared and attention at step 45 on the identical forced prefix. The optional VKLLM_SHARED_ATTENTION_EXP=1 scalar F16 KV path uses the same coefficients and operation sequence as Metal. EXP_SUMMARY counts matches to double exp rounded to float on disagreements. Check shared_error and both residual comparisons. Other full-stack differences can remain. |
| Can we save dispatches? | Compare metal vs no-batch. Q/K/V and recurrent QKV/Z with identical native Q8 stride and input use a common grid. Check METAL_V11 batches, saved_dispatch and host encode_ms. Unaligned inputs, long contractions and unavailable pipelines retain existing routes. |
| Where is bandwidth spent? | Compare profile-old, profile and profile-batch. METAL_BW divides total logical matrix bytes by summed isolated GPU durations for the first profiled step. Includes command overhead and cache effects. head-time covers vocabulary projection plus selection. Use ordinary runs for end-to-end speed. |
| Does gate/up benefit from separate accumulators? | Compare metal vs no-groups and groups-only vs best-v10. Two SIMD groups exchange four values via threadgroup memory. Check gate_groups. Compact storage retains the previous kernel. |
| Does more parallelism help small matrices? | Compare metal vs no-small. Eligible aligned normalized inputs up to 2,048 columns and 2,048 output rows use two rows per SIMD group. Check small. batch-only retains four rows and the prior gate kernel. |
| Which controls remain? | cpu-v10, metal-v10 and best-v10 use the archives. best-v10 disables vocabulary fusion. V11 keeps the full FP32 vocabulary projection, folded residual and native mapping. Split copies and early vocabulary reduction are outside the V11 path. compact retains the V10 BF16 comparison including its vocabulary path. |

V10 default reached 104.3 decode tok/s and best-v10 reached 105.7. The prior warm oMLX server median was 146.1 with affine group-64 weights. Different weight formats and process lifetimes limit direct comparison. Both the precision controls and projection eligibility are portable. Metal alone consumes the new dispatch kernels. Other devices and model families need matched owner evidence before adoption.


### V12 projection, state and prompt comparison

**Measured on M1 Pro.** The owner recorded V11 at 110.3 decode and 203.1 prompt tokens/s, with a 99 ms first answer and 534 ms total on the 20-token sky prompt. V11 and the warm oMLX server agreed on the 48 visible tokens. The default CPU disagreed at token 46. Use the [owner comparison](#q8-owner-comparison) on the same M1 Pro and Qwen3.5 0.8B Q8 package. Preserve the report and individual logs if interrupted. The working tree is based on c79f28e. Binary hashes distinguish uncommitted builds.

The local oMLX Qwen GDN patch in qwen35_gdn_prework.py combines convolution, normalization and gate preparation for eligible decode steps. Its chunked prefill threshold of 64 excludes this prompt. MLX-VLM retains a rolling convolution window and projects QKV, Z and the gates from the same normalized input. The [MLX vector dispatcher](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L565-L584) balances weight reuse against register pressure. vkllm already combines convolution and recurrent math. V12 groups independent work before that update and keeps native signed Q8, F32 rate weights and the existing model layout.

| V12 comparison | Expected evidence and boundaries |
|---|---|
| metal vs no-rates | rates counts F32 rate pairs appended to the QKV/Z grid. The separate rate dispatch remains for unmatched projections. Compare combined qkv_z_rates time with qkv_z plus rates. |
| no-triple | triple counts three independent Q8 projections on one input up to 2,048 columns with aligned, equal strides. Use two rows per SIMD group. Other grids retain V11 dispatch. |
| no-stream | stream counts aligned long projections with complete 512-column pairs, including eligible MLP down and recurrent or attention output. One SIMD group per row keeps the even and odd sums. Other widths and compact inputs retain the previous kernel. |
| no-ring | ring_writes counts writes to inactive shared convolution slots. Only ordinary committed decode with four taps and full rollback slack is eligible. The model advances position after success. A failed command can overwrite unused storage but must leave every live tap intact. Other runs retain staged copies. Compare ring_bytes_avoided and copied_out together. |
| no-wide | wide counts prompt work sharing weights across two 16-token panels when a partial panel can be eliminated. Requires 256 threads and 8 KiB shared storage. Compare prompt rate and first answer separately. |
| packed-prompt and cpu-shared | Compare default CPU, shared exponential CPU, attention-only, V11 and V12 fixed-prefix scores and stage fingerprints. The packed control keeps quantized prompt inputs on device. STAGE_SUMMARY locates the first different first-block tensor on DeltaNet prompts up to 256 tokens. Fingerprints measure equality, not error size. |

The launcher rotates three rounds including archived cpu-v11 and metal-v11. The v11 score trace uses V11 routing in the current executable for matching diagnostics. Head, Q8, head-time and three isolated profiles are outside speed medians. Check METAL_V12 counters, failed, rejected, cpu_fallback_jobs, visible output, memory and score margins. The shader library is compiled on device and can fall back to V11. Compare ordinary runs against the archive before attributing a gain. The prior oMLX 146.065 tok/s median uses warm server requests and affine group-64 weights.

The rolling-slot and tile predicates are portable C. Only Metal dispatches the new shaders. For cross-model evidence, repeat the same command with another dense native Q8 package and compare against its own archive. Other Apple generations, Windows and Linux, other quantizations, rollback, failures and sustained serving remain unverified.


### V13 GPU time and projection traffic

**Measured on M1 Pro** on the local macOS worktree based on c79f28e. Use the [owner comparison](#q8-owner-comparison). The M1 Pro baseline uses Qwen3.5 0.8B native symmetric Q8, 20 prompt tokens, a 48-token output budget, greedy sampling, context 2048, one request, MTP and fast scores off. Each run starts a new process with OS cache uncontrolled. V12 reached 110.3 decode and 199.6 prefill tokens/s. Its default Metal answer agreed with the warm oMLX 0.8.8 affine Q8 server on this prompt. The latter reached 146.065 and 510.14 tokens/s across ten requests. Different weight formats and process lifetimes limit direct attribution.

#### What V12 established

* In two 435 ms decode runs the stack commands account for about 411 ms across 48 runs with 47 integrated heads. The boundaries differ slightly. This places most elapsed time on the GPU. Host encoding alone was only a few milliseconds over the whole request.
* Profile matrix dimensions give 530,448,384 bytes of layer projections and 270,172,160 bytes of vocabulary projection per full step. Reading and writing the 18 recurrent states adds 37,748,736 bytes. A simple streaming model therefore needs about 838 MB per token before KV and other traffic. At 110.3 tok/s this is 92.5 GB/s and at 146.065 tok/s it is 122.5 GB/s. With the [M1 Pro specification](https://support.apple.com/en-us/111901) of 200 GB/s, an ideal single pass would take 4.19 ms. This is a model, not measured DRAM bandwidth. Caching, repeated reads, other operations and contention change the result. V12's isolated head reached 184.9 effective GB/s, so it is especially important to measure the rest of the stack.
* The V12 wide panel and one-row streaming path did not improve their intended end-to-end medians. V13 retains those implementations under v12. baseline13 restores the earlier tiles without enabling the four new execution paths.

#### Source review and controls

The installed oMLX scheduler wraps the MLX-LM generation batch step. That step queues the next result with async_eval before materializing the current tokens. vkllm must publish verified cache state and the selected token synchronously. V13 instead overlaps already independent prompt work and removes a prompt wait. The MLX 0.32.5 qmv_fast_impl uses separate scales and biases, eight Q8 weights per lane and four output rows. V13 keeps native row storage and reuses each scale across four lanes without a second weight allocation. The oMLX GDN chunk and quantized MLP prefill patches have thresholds of 64 and 16,384 respectively for this configuration. Neither explains the 20-token prefill gap.

| Report or comparison | How to interpret it |
|---|---|
| METAL_TRAFFIC | Successful single-command terminal steps only. Divide projection bytes, recurrent read/write bytes and logical KV payload by steps. Logical GB/s uses matched GPU intervals. The separate head timer and isolated profiles are excluded. |
| timeline12 and timeline | At up to three positions, sample ordered compute passes inside one command buffer. METAL_TIMELINE gives shares of summed GPU timestamp intervals. Input includes normalization and sibling projections. Attention includes preparation, scan, gating and output projection. Recurrent includes state update and output projection. Gate includes post-normalization. Sampling adds encoder boundaries. No per-operation CPU wait is introduced. Unsupported timestamps are reported as unavailable. |
| no-scales and no-short | Compare native scale reuse on complete 1,024-column panels and shared-memory attention for a single query, F16 KV, at most 256 positions and 256 channels. Unsupported shapes retain the old kernels. Check scale_rows and short_scans. |
| no-chain-prompt | Eligible native Q8 dense SwiGLU runs gate/up, activation packing and down projection in one GPU submission. Keep packed down input and validate before publication. Bias, adapters, verification, calibration, insufficient arena and other layouts keep the previous path. Check prompt_chains, submissions and first answer. |
| no-async | Existing independent F32 rate projections on the host run while Metal projects QKV and Z. The callback cannot use the Metal session. A missing sibling or failed GPU operation retains full recomputation. cpu_overlap_window_ms measures callback duration, not time saved. |
| CPU and score traces | Compare cpu, cpu-shared, v12, baseline13 and metal. Inspect step 45, layer 0 stage fingerprints and all residuals. The CPU default still uses libm. Its shared F16 exponential option previously matched the isolated Metal attention path. Layer 0 QKV uses different activation quantization and reduction order between CPU and Metal. |

Read PROMPT_SUMMARY together with first answer, prompt_wait_ms and the GPU command timers. Summed CPU layer wall times include waits. They exclude loading, prompt setup and the final vocabulary step. Use five-run MEDIAN lines for end-to-end comparisons. Time to first visible answer and total latency are separate. The controls are portable where they concern shape eligibility, precision and reporting. The SIMD and scheduling paths require Metal. Repeat with another eligible dense Q8 package before generalizing. No cross-device performance or production-readiness claim is implied.


### V14 projection reuse, extended attention and prompt execution

**Implemented / unverified** on the worktree based on c79f28e. Use the [owner comparison](#q8-owner-comparison) with the same Qwen3.5 0.8B Q8 package on the M1 Pro. Keep the model SHA, executable hashes and OS build in the report. The reference V13 medians were 125.7 decode and 212.9 prompt tokens/s, 94 ms first visible answer and 476 ms overall. The warm oMLX server reached 146.065 and 510.14 tokens/s with different affine weights. Compare five rotated fresh processes per ordinary mode, with filesystem cache uncontrolled, a single greedy request, 20 prompt tokens, 48 generated tokens and 2,048 context. Use the same-round V13 archive for speed. The v13 trace selects earlier routing inside the current binary for diagnostics.

V13 sampled input projections plus normalization at 29.3%, gate/up plus normalization at 23.2% and the vocabulary stage at 21.1% of sampled GPU time. Those shares include encoder overhead. MLX 0.32.5 uses four rows per SIMD group in its Q8 fast path. The installed oMLX MLP patch bypasses decode and short prompts. Its GDN decode implementation keeps temporary results in threadgroup storage. MLX-LM applies logits processors before greedy selection. The [MLX vector attention dispatcher](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp#L702-L748) specializes by head geometry. V14 preserves native signed Q8, the current state layout and ordered attention arithmetic.

| Comparison | What to inspect |
|---|---|
| metal vs no-panel | panels counts compatible sibling matrices using the same four-row scale loader as V13. Each 1,024-column panel broadcasts one scale per four lanes. Other column counts, incompatible strides and unaligned storage retain earlier dispatch. |
| no-registers | register_pairs counts two gate/up pairs per SIMD group without the prior threadgroup exchange. Preserve the pair fallback for compact storage and unsupported layouts. |
| no-final and audit-head | Every vocabulary row remains scored. The last greedy reduction uses eight SIMD groups when there are at least 256 first-pass winners. Keep the lowest ID on ties and propagate invalid candidates. The untimed audit repeats the old reduction on identical logits, compares all eight bytes and uses the old winner on mismatch. Require positive head_checks, head_differences=0 and actual parallel_final execution. Full score traces bypass this reduction. |
| long vs prior | Both use V14 with the new scan toggled. There are three timing pairs at 320 repeated words and one at 1,024, plus two pairs with natural greedy ID traces. Read the actual token lengths. LONG_IDS must have equal nonzero counts and no differences. Check extended_scans. Dense single-query F16 attention uses 256 workers and a bounded score buffer for 257–4,096 positions at widths up to 256. The V13 short scan stays active through position count 256. Older scan code covers larger or unsupported cases. |
| no-tail | prompt_tails counts eligible dense layer endings. Output projection, residual addition, post-normalization, SwiGLU, activation packing, down projection and final residual share one command buffer. Check submissions, first answer and total layer wall time. The joined_ms bucket includes the mixer. The next layer still consumes a published residual. Recurrence and prompt attention retain their existing execution paths. |
| CPU and V13 regression controls | Inspect the default and shared exponential CPU answers, fixed-prefix scores at step 45, seven DeltaNet prompt stages and 71 residual checkpoints when available. Investigate any changed fingerprint separately from token differences. The default CPU exponential remains unchanged. |

The prompt operation publishes only after successful completion and finite validation. Failure resumes at the output projection, preserving the already computed mixer state. Biases, hyperconnections, skip paths, adapters, calibration, speculative and instrumented work, incompatible layouts and insufficient memory retain prior routes. The eligibility checks and scale panel geometry use the shared C contracts. These shaders target Metal. Repeat on another supported dense Q8 package with its own archived controls before generalizing. Other Apple generations, Windows and Linux, non-Q8 weights, production load and rollback failures still need separate evidence.

### V15 precision and prompt packing

**Implemented / unverified** on the local changes based on c79f28e. Apple M1 Pro, macOS 27.3 build 26C62. The V14 owner report completed 72 runs. Enabling the joined tail changed the first prompt fingerprint at layer 1. Disabling it restored 24 prompt checkpoints, with the first decode difference at position 20. All 48 fixed-prefix greedy choices matched V13. This evidence does not isolate a specific floating-point instruction.

V15 returns to V13 sibling projections, gate/up and prompt normalization. It retains parallel greedy reduction and the extended scan. Four committed value rows load together with the original ascending FP32 FMA order and the staged current row last. Existing F16 eligibility, memory limits and fallback apply. The V14 executable is archived. The in-process v14 mode selects its three arithmetic changes for short traces.

Direct FP32 input can bypass unused activation packing for Q8 attention and recurrent projections. Independent jobs may request direct input by omitting both packed pointers. Layout, stride, arena or device rejection sends the caller through packing and regular dispatch before state updates. Verify mode retains normal dispatch. MLX 0.32.5 quantized.h qmv_fast_impl reuses an activation load across four output rows. Its affine group-64 arithmetic cannot replace native signed group-32 weights. Only Metal advertises this direct path. CPU and Vulkan keep their established layouts.

| Owner comparison | Acceptance evidence |
|---|---|
| metal vs eager, metal-v14 and metal-v13 | Five medians each. Check METAL_V15 direct_only_jobs above zero on eligible runs, zero with eager. Confirm GPU routing, no errors, output, memory and submissions. |
| metal vs v13 diagnostic | Require seven matched stages, 71 residual checkpoints with zero differences and identical greedy choices. Examine panel-only, registers-only and tail-only independently. CPU versus Metal at token 46 is a separate question. |
| long vs prior | Five fresh V15/V14 pairs each at 355 and 1,059 prompt tokens, 2,048 context, 48 output, greedy, MTP off, one request. Require 48 matching natural IDs per length against V14 and the same-build ordered fallback. |

Local oMLX 0.8.8 with MLX 0.32.5, Qwen3.5-0.8B-MLX-8bit, same user messages, thinking off, temperature zero, one request at a time. Exclude the first request per length. Five warm requests per length returned 48 output tokens with zero reported cached tokens. The server uses time to first token for prompt throughput and reports completion tokens over generation duration. Warm service, quantization, timing boundaries, and longer answer text differ from the vkllm CLI. The server context limit was not pinned to 2,048. These are comparison targets only.

| Prompt tokens | V14 decode | oMLX decode | oMLX prompt | oMLX median HTTP elapsed |
|---:|---:|---:|---:|---:|
| 20 | 120.6 | 130.61 | 480.51 | 414 ms |
| 355 | 109.4 | 128.38 | 1632.08 | 595 ms |
| 1059 | 87.8 | 127.79 | 1795.69 | 960 ms |

V14 had five, three and one timed samples respectively. Repeat with another compatible dense Q8 package and Apple GPU before generalizing. No production or cross-platform speed claim.

### V16 owner comparison

**Implemented / unverified** on the uncommitted worktree based on c79f28e. Start with the Apple M1 Pro, Qwen3.5 0.8B native Q8 and the package SHA recorded in V15. The launcher records build commands, OS, executable and model hashes. It rotates five fresh processes per timed mode with uncontrolled filesystem cache, concurrency one, context 2,048, greedy 48-token output and MTP disabled. Read actual token counts. Report first answer, prompt rate, committed decode rate, total time and observed peak memory separately. Exclude diagnostic traces from medians.

| Change | Eligibility and reference | Evidence to collect |
|---|---|---|
| Padded prompt tiles | Metal Q8 matrix path, 17+ tokens, 256 threads and sufficient shared memory. Same FP32 MMA order, 32-token panels with four floats of padding per shared row. | Compare no-padding and flat against padded counts, prompt time and residuals. |
| Joined normalization | Eligible dense prompt tails with no pending bias, adapter or alternate residual rules. Retains 16 FMA streams and uses integer square root rounding for normal positive FP32 means plus epsilon. | Compare no-join and separate. Check joined_norm, submissions, all seven first-block stages and 71 fingerprints against v15. Reject arithmetic drift. |
| Attention scores | Existing extended F16 scan for 257–4,096 positions, width divisible by eight up to 256. Eight lanes cooperate on each key. Values and denominator retain their order. | Compare serial (V15 score loop), prior (complete archived V15) and ordered (original attention). Require 48 matching natural IDs at each length, inspect parallel_scores. |
| Vocabulary projection | Complete aligned signed Q8 scale panels, direct FP32 input, terminal greedy selection only. Reduces four rows to a checked candidate. | Compare no-scale-top and scale_top. Audit-head recomputes all scores and requires 47 matching IDs and score bits. |
| Sibling projection reuse | Compatible direct Q8 siblings through 2,048 columns. Reuses existing four-row dispatch and direct per-lane scales. | Compare no-reuse and reused_inputs. Verify stable checkpoints against v15. |
| Attention exponential | Native Q8 queries with F16 KV on Apple ARM in ordinary dense attention. Paged, indexed, speculative verification and unsupported routes retain existing behavior. | Compare cpu, cpu-native and cpu-v15 at step 45. Explicit VKLLM_SHARED_ATTENTION_EXP=0 restores libm. Setting 1 retains the portable F16 diagnostic. Check natural text and fixed-prefix choices independently. |

The V15 owner run matched all 71 V13 residuals and seven stages. CPU native and Metal differed at token 46. The shared exponential selected the Metal token. V15 decode medians at 20, 355 and 1,059 tokens were 125.6, 120.8 and 108.6 tok/s. Prompt medians were 225.2, 562.7 and 532.9. Use same-session V15 archives for speed. Compare with the warm oMLX figures above only with the stated format and timing caveats.

Source review covered MLX 0.32.5 quantized.h qmm_t_impl and qmv_fast_impl, Steel attention and MLX-LM models/base.py. MLX pads staging and shares activation loads. Its online softmax and affine storage differ from the ordered denominator and signed Q8 layout here. New Metal pipelines remain capability checked. A failed V16 library retries V15. Check runtime compilation, actual counters, failure and fallback markers before interpreting timings. Cross-model, other-device, sustained load and production readiness remain open.

### V17 owner comparison

**Implemented / unverified** for vkllm inference on the worktree based on c79f28e. The archived V16 CPU and Metal binaries match the previous report hashes. The owner comparison covers native Q8 and a separate conversion of the local oMLX checkpoint. The original V16 binary must only receive the original model.

| V17 change | Comparison and acceptance |
|---|---|
| Timing conditions | Exclude warmups. Record UTC, load average, available thermal limits and battery or AC information. VARIABLE means max/min exceeds 1.2, a reason to check timing spread. Missing readings are unknown. |
| Attention | Restore the ordered V15 score kernel for eligible extended F16 scans. Compare parallel, ordered and prior at 355 and 1,059 tokens against long. Inspect IDs, GPU time and extended_scans. |
| Prefill | For tiled non-paired Q8 with 17+ tokens and rows divisible by 32, reuse the second accumulator for adjacent rows. Compare no-twin and single against twin counts. Partial rows keep the prior tile. |
| Weight reads | Reuse one symmetric scale per four lanes of an eligible 1,024-column-aligned input group. Compare no-share and shared_scales against the same native model. Check residuals and first-block stages. |
| Dispatch | Apply the final residual in the joined down-projection store, eliminating a dispatch and a temporary write/read. Keep post-completion finite validation before publishing. Compare no-fold-prompt and separate against folded_prompt. |
| Same-session comparison | Compare affine runs with oMLX before and after. Compare original symmetric runs with V16 archives. Keep the two sets separate. |

With the local dependencies and archives, expect 137 vkllm logs (five warmups, 45 short measurements, ten diagnostics, 68 long launches and nine score traces), a report, two server logs and two oMLX JSON files. For the original package require seven matching stages, 71 matching V16 checkpoints, 48 matching greedy choices and zero vocabulary audit differences. Check token 46, natural text, missing counters and rejected jobs. Compare the affine CPU and Metal outputs separately. Preserve the full directory for any discrepancy.

The script runs fresh vkllm processes with uncontrolled OS file cache. Each local oMLX server uses an isolated temporary profile, loopback, offline mode, one request at a time and SSD caching disabled. It exits before vkllm runs. Each bracket records one warmup plus five measured requests per length, checking reported model, prompt tokens, 48 generated tokens and zero cached prompt tokens. The server's prompt duration includes time to first token. The CLI uses context 2,048, temperature zero, no MTP or fast scores. Server context capacity, process lifetime, activation precision, timer boundaries and answer wording may differ. Compare end-to-end elapsed, visible-answer latency and throughput separately.

#### Importing MLX affine weights

The existing v2 directory gains type 10 for complete groups of 64 unsigned values. Each row begins with interleaved little-endian BF16 scale and bias pairs followed by the original unsigned codes. The portable CPU reference uses FP32 activations. Metal compiles the layout per session and retains the packed-input fallback. Mixed quantized layouts are rejected. The reader targets dense Qwen3.5 native text only. Vulkan, vision, MoE, MTP, external adapters, draft models and column skipping are outside this path. Keep these files local and use only an updated reader.

For a local checkout with the oMLX Python environment and NumPy, the production conversion is:

```sh
build/macos/omlx-local/.venv/bin/python tools/convert.py --mlx-affine64 --hf-dir build/macos/omlx-local/models/Qwen3.5-0.8B-MLX-8bit build/macos/qwen3.5-0.8b-mlx-affine64.vklm
```

Conversion completed for the installed checkpoint. Its 151 large packed text matrices retain codes and affine parameters. The 36 small recurrent rate projections expand to FP32 for the existing rate operation. Ordinary and Q/K norms use gamma minus one and the sanitized convolution loses its trailing singleton dimension. The delta output norm keeps its raw gamma. MLX 0.32.5 quantized.h, MLX-VLM Qwen3.5 sanitization and oMLX 0.8.8 server timing informed these decisions. Use the same source checkpoint for both sides. OMLX_ROOT, OMLX_MODEL and VKLLM_AFFINE_MODEL can override local locations. Without a local pair, only the original comparison runs.

Standalone M1 Pro oMLX medians were 146.62, 147.93 and 145.91 decode tokens/s for 20, 355 and 1,059 prompt tokens. Use the two new brackets for the actual comparison. Runtime shader compilation, cross-model quality, observed peak memory, CPU portability and other Apple GPU generations still require owner evidence.


### V18 owner comparison

**Implemented / unverified (paused checkpoint from `9ed0c63`).** Note from the V18 native Q8 head audit: `VK_HEAD18` (`project_four_direct`) flagged 13 of 47 score/token pairs despite matching generated text; keep `VKLLM_METAL_COMPARE=v17` and `no-head18` controls available when macOS validation resumes. Run
`bash scripts/macos-q8.sh /path/to/original-q8.vklm`. Pass the actual original
file including its legacy extension. The launcher looks for archived V17 binaries
in the build directory. Keep oMLX closed so the isolated before/after comparison
can use the local environment. Missing optional inputs mean a partial comparison.

Three V17 instrumented samples put input projections near 33%, gated MLP near
22% and the output head near 17% of decode GPU time. These are sampled shares,
not predicted savings. The MLX 0.32.5 quantized.h qmv_fast_impl loop shares one
activation slice over four outputs with direct per-row scale loads. V18 reuses
one four-row loop for compatible packed Q8 and affine64 projections, with two
successive 256-column stripes exposed to the compiler. Keep lane order, FP32
accumulation, gate exchange and winner checks. Existing row, stride, alignment
and device checks apply. Two-row projections and unsupported layouts retain
their prior path. Only Metal uses this SIMD scheduling. CPU and Vulkan remain
independent references.

| Comparison | Inspect |
|---|---|
| metal-v17 vs no-share | Archived V17 vs previous loops with scale broadcasts disabled. Explicit v17 restores the old behavior. |
| metal vs no-input18, no-gate18, no-head18 | Disable one loop at a time. Check input4, gate4, head4 on METAL_V18 and zero shared_scales on METAL_V17. A shader retry or missing counters needs investigation. |
| prior, ordered, input, gate, head18 vs long | Archived V17, no-share, then individual controls at both longer prompts. Require complete 48-token ID comparisons. |
| v16 fixed prefix and CPU | Require unchanged prompt and decode fingerprints vs v16 and no new token differences. Compare affine CPU and Metal separately. |

Review five-run medians, spreads, memory and routes. Keep both oMLX JSON files
and report.log. Check equivalent Q8 and affine layouts on another dense family
and another Apple GPU before generalizing. No change to the CPU or Vulkan math.
