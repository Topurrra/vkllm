# Dense LFM2 and LFM3 from local GGUF files

Use the original single-file GGUF v3 checkpoint. No conversion or companion tokenizer is required. CPU and Vulkan are implemented. Runtime accuracy, device coverage and speed await owner validation.

## Run

Start with an empty `empty.ini` to isolate the model from prior settings. These examples use LFM2-350M with 16 blocks. For another size, use its actual layer count or let Auto choose.

```powershell
$model = '.\LFM2-350M-Q4_K_M.gguf'
.\vkllm.exe --config empty.ini -m $model --gpu 0 --temp 0 -n 64 -p "What is a queue?"
.\vkllm.exe --config empty.ini -m $model --gpu 16 --gpu-check --kv-type f16
.\vkllm.exe --config empty.ini -m $model --auto --dry-run
.\vkllm.exe --config empty.ini -m $model --auto --serve
```

For a raw greedy comparison with a 51,200-position cache, run

```powershell
.\vkllm.exe --config empty.ini -m $model --raw -p "write snake game in python" -c 51200 -n 2400 --gpu 16 --gpu-head 1 --kv-type f16 --kv-initial 51200 --effort off --temp 0 --presence-penalty 0 --mtp off --fast-scores off
```

Use `--gpu 0 --gpu-head 0` for CPU. For partial offload set a smaller positive layer count. Check the reported layer count and output head placement. The existing GPU check compares layer scores with a CPU head. Compare full head scores separately on identical token histories. Use `--memory-report` as the first option for memory diagnostics.

## LFM3-1.7B and interactive chat

For the 24-layer LFM3-1.7B Q4_K_M checkpoint, use these commands with an empty configuration. Omit `-p` for a conversation. Use `/reset` to clear state and `/exit` to quit.

```powershell
$model = '.\LFM3-1.7B-Q4_K_M.gguf'
.\vkllm.exe --config empty.ini -m $model --gpu 24 --gpu-head 1 -c 8192 --kv-type f16 --effort off --temp 0 --presence-penalty 0
.\vkllm.exe --config empty.ini -m $model --gpu 0 --gpu-head 0 -c 8192 --effort on
```

The loader checks the 128,000-piece Liquid BPE profile and 293,320 merges. Chat starts with BOS and uses ChatML. The assistant prefix contains `<think>` by default or `<think></think>` with effort off. On a follow-up after reasoning, the CLI rebuilds the prefix with an empty thought. Raw text has no automatic BOS. Use text only. Tool calls, multimodal inputs, speculative drafts and other tokenizer profiles are outside this route.

The 1.7B checkpoint shares the existing projection, convolution, KV, attention and SwiGLU operators. Its 13 short convolutions use seven taps. Six global attention layers use scaled RoPE and five local layers use a 256-position window and their own unscaled base. A sigmoid scalar gates each query head before output projection. Both residual branches apply direct-weight RMS normalization before addition. See the [reference graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/lfm3.cpp).

The [LFM3-1.7B configuration](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json) rotates half of each global head. In the Q4_K_M file, `rope_freqs.weight` contains 32 unit divisors followed by 32 FP32 values of `1e30`. This makes rotation negligible for the latter pairs while preserving the full head layout. Only a complete trailing half of those divisors qualifies for the LFM3 exception to normal factor bounds. CPU and Vulkan share the resulting frequency table. Sliding attention still rotates all pairs.

For LFM3 greedy chat, use the environment settings below with mask 31 for all experimental kernels or 3 for the earlier K-only route. Use mask 15 and 16 GPU layers for the earlier LFM2 combination. Leave out temperature and penalty overrides for normal sampling.

## What runs

- The loader reads the per-block KV head counts. Zero selects short convolution. Positive counts must divide the query count and be uniform across attention blocks. The 350M Q4_K_M example has 10 convolutions and 6 attention blocks. Only attention blocks allocate KV.
- Each convolution projects B, C and X, filters B times X independently per channel, gates the result with C and projects back. Vulkan prompt processing reads previous rows before updating the ring. Decode retains the current input directly. State transfers and snapshots include this history.
- Attention uses per-head Q/K RMS normalization and split-half RoPE. Norms use the stored gamma. Both block kinds share residuals and dense SwiGLU. An omitted output projection ties to the token embedding.
- F32 and Q4_K/Q6_K stay mapped on the host. Vulkan uploads K blocks in their original 144/210-byte layouts per 256 weights and multiplies by float activations. F16 expands to F32. Q4_0 and Q8_0 use the existing row rearrangement. Filters require F16 or F32.
- The canonical 65,536-piece LFM2 byte BPE includes two visible user-defined pieces. Raw mode honors automatic BOS. Chat uses built-in ChatML roles, with IDs 6 and 7 around turns. IDs 2 and 7 stop generation. Embedded Jinja is never executed.

This route requires causal dense text, the matching RoPE tables and the supported vocabulary and tensor layout. It excludes MoE, multimodal models, split files, speculative decoding, tools, steering, approximate scores and sparse or SSD KV. The declared context is an upper bound. Auto estimates memory and does not predict GGUF throughput.

## Compare engines

Use one fresh process per run, one warm-up and at least three timed runs per engine. Alternate order. Record the model and binary hashes, device and driver, thread count, cache format, actual placement, prompt IDs, generated count, output and stop reason. Compare median reported throughput separately from wall time including startup. At temperature zero, disable repeat penalties on both engines. A common token cap allows different EOS lengths. Check output quality and use a shorter common length if one stops early. Equal prompt counts alone do not prove equal token IDs.

For independent review see the [llama.cpp LFM2 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/lfm2.cpp), [vocabulary handling](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp) and [GGML quantization layouts](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c).

## Experimental Vulkan decode

### Additional decode kernels

Use `VKLLM_GPU_FUSE` to select individual operations for raw or interactive CLI generation. Add the desired values together. Zero retains the previous implementation. All five operations use float activations.

| Value | Operation | Eligibility |
|---|---|---|
| 1 | Gate and up projections share input loads and emit SiLU times up directly. | Bias-free dense Q4_K pairs with equal shapes and `VKLLM_K_DECODE=1` or `portable`. |
| 2 | Q6_K projection loads both nibbles together and processes adjacent 210-byte blocks in pairs. This includes eligible output heads. | Even block count, 32-lane compute subgroups with arithmetic, and `VKLLM_K_DECODE=1` or `portable`. |
| 4 | Normalize the update when required, add the residual and normalize the next projection input in one dispatch. | Dense direct gamma, aligned single rows, no intervening operations. The final layer retains the ordinary output path. |
| 8 | Share each key and value across a query group, then merge split softmax states. | `VKLLM_GQA_DECODE=1`, dense FP16 KV and 32-lane compute arithmetic and shuffle. Supports 64×2 global and LFM3 128×4 global or sliding attention. The existing `paired_forwards` counter covers both geometries. |
| 16 | Reuse each decoded Q4_K or Q6_K weight row for up to eight input positions. | Multi-row dense float input, aligned K blocks and 32-lane subgroup arithmetic. Falls back to ordinary batched projection. `GPU_PREFILL packed_forwards` counts completed forwards using this kernel. |

For a combined run, set these variables in a separate PowerShell session before using the raw command above.

```powershell
$env:VKLLM_K_DECODE = '1'
$env:VKLLM_GQA_DECODE = '1'
$env:VKLLM_GPU_FUSE = '15'
$env:VKLLM_GPU_CHAIN = '8'
```

The `GPU_FUSE` line reports how many completed forwards used each path. Unsupported layouts or unavailable optional pipelines fall back. A zero count indicates no execution. The portable K setting selects the shared-memory reduction for ordinary K projections. With mask 15 the Q6 and attention overrides still require subgroups. For a portable baseline set the mask to zero. Compare chain limits 4, 8 and 16 using the same prompt and token budget. Check output and score changes because these reductions can reorder floating-point arithmetic.

### Measurement procedure

All switches default off. Use a fresh CLI process for each measurement. Keep the original prompt, context, weights and cache precision fixed. Set one variable at a time in the environment of the raw example above. Check the [settings table](SETTINGS.md) for values.

1. Record the original output and throughput with `VKLLM_GPU_TRAFFIC=1`. Repeat with `VKLLM_GPU_PHASES=4`. Compare output hashes, replay calls and submissions. A 512-token run with 512 eligible single-row replays should have 16 samples if timestamps are available. Intervals can include dependencies and transfers. Matrix size buckets use four bits per parameter as a proxy. Mode 4 excludes prefill batches, ordinary uncached submissions and chained batches.
2. With profiling off, compare `VKLLM_K_DECODE=1` and `portable`. Each workgroup computes up to eight rows. A subgroup reduction requires 32 lanes and compute arithmetic support. The portable reduction uses shared memory. Both use packed weights and float inputs. Reduction order can change scores.
3. Compare `VKLLM_GQA_DECODE=1` alone and alongside packed projections. Two query heads reuse key and value loads with an online softmax. Longer contexts reuse the existing split merge. Other geometries retain the ordinary path.
4. Compare `VKLLM_GPU_CHAIN=8` alone and with both kernels. One submission repeats a recorded single-row command buffer. Each step gathers the next embedding on the GPU and advances the rotary and cache positions. Chains shorten at attention grid changes, KV capacity, context and output limits. Inspect `GPU_DECODE` for completed K and GQA forwards, chain batches and steps. Pipeline availability alone does not establish execution. A missing optional pipeline leaves the ordinary path active.
5. Compare `VKLLM_K_DECODE=q8` against 1 and CPU with identical prompt IDs. This computes integer dot products after rounding each four-element activation group to signed values from -127 to 127. It preserves the Q4_K minimum correction. It changes arithmetic and adds work. Measure both accuracy and throughput before selecting it.

The K and GQA experiments allow CLI chat with float activations. Q8 activation experiments remain limited to raw requests or diagnostics. For independent score evidence, run the CPU and GPU raw commands with `VKLLM_GREEDY_TRACE=scores` and compare only up to the first different token. Exclude the first prefill prediction from decode error statistics. The trace includes the best and second-best scores and forces full scores back to the host. Run the existing `--gpu-check` separately for fixed-input layer comparisons with the CPU head. Winning-score agreement alone cannot establish full-logit parity or output quality.

Chaining requires full Vulkan placement, a tied packed K head, replay, GPU picking, zero temperature and zero presence penalty. LFM3 reasoning can chain. A forced loop exit rewinds the unconsumed inputs before substituting the closing marker. Sampling, speculation, hooks, server requests, full score traces and profiling use ordinary steps. The host commits inputs through the first stop or thinking marker. Later KV rows are outside the visible prefix, and the extra convolution ring slots preserve the live history. Cancellation discards the conversation. Failed submissions and invalid picks abort without retry. Traffic counters exclude direct shader stores to the mapped ID buffer. Chain steps count work executed, including any discarded suffix. Measure delivered answer tokens separately.

### Check the same prefix on both backends

The earlier 24-layer RTX 4060 run recorded 122.1 delivered tokens/s for one 475-token reply, with 480 chained steps. A different 1,445-token thinking reply recorded 115.1 tokens/s with no chaining. These owner observations predate the wide attention, sandwich fusion, packed prefill and thinking changes. The prompts and lengths differ. Neither result establishes a speedup.

Use a clean shell, the same model and F16 KV for all exports. Choose unused output filenames. The following commands use one build with both backends.

```powershell
$base = @('--config','empty.ini','-m',$model,'--kv-type','f16','-c','8192','--effort','off')
.\vkllm.exe @base --gpu 0 --gpu-head 0 --prompt-dump prompt.ids -p "Explain gravity."
$env:VKLLM_LIQUID_ROWS='1'
.\vkllm.exe @base --gpu 0 --gpu-head 0 --logits-test prompt.ids cpu.f32
$env:VKLLM_LIQUID_COMPARE='cpu.f32'
$env:VKLLM_K_DECODE='1'
$env:VKLLM_GQA_DECODE='1'
$env:VKLLM_GPU_FUSE='31'
.\vkllm.exe @base --gpu 24 --gpu-head 1 --logits-test prompt.ids single.f32
$env:VKLLM_LIQUID_ROWS='16'
.\vkllm.exe @base --gpu 24 --gpu-head 1 --logits-test prompt.ids batch.f32
```

Read `LIQUID_SCORES` for placement, disagreement count, mean absolute, RMS and maximum absolute error. Rows and vocabulary indices are zero-based. First disagreement -1 means every top choice matched. Full FP32 scores cost 512,000 bytes per LFM3 input token per export. Treat IDs and scores as private. These comparisons measure agreement under forced inputs. Check independently against the model reference and compare greedy chains separately.

For timing, enable `VKLLM_GPU_TRAFFIC=1`. Record the first prompt separately, use `/reset` in the same process and repeat the identical prompt at least three times. Compare median `LIQUID_PREFILL wall_ms` for masks 15 and 31. This includes host work and the output head. The first pass can include driver work. Compare delivered tokens, answer text, stop reason and chain counters separately. Keep earlier results open until the owner reports matched runs.
