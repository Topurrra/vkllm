# Nemotron 3.5 Lightning

Current source builds support [offline SoloSpec validation](SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) with `--solospec-check BASE.vklm DIR`. It validates both the 140 F32 LoRA adapter tensors and all 19 F32 `tree_head/model.safetensors` scorer tensors natively and hashes the full converted base. The CPU draft, carry extraction, and isolated multi-branch tree verification implementation is internal. Leave `solospec` empty for normal Lightning generation until the trained tree scorer forward pass and owner parity checks are complete.

Use ordinary `.vklm` commands. Omit `-p` for interactive chat. Set a system prompt with `-s TEXT`. The standard Lightning sampler supports temperature, top-k, top-p, presence penalty and seed. Use `--temp 0 --presence-penalty 0` for greedy comparisons.

```powershell
python tools/convert.py --download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 lightning.vklm
vkllm --setup -m lightning.vklm
vkllm -m lightning.vklm -s "Answer concisely." -t 4 -c 4096 -n 128
vkllm -m lightning.vklm -p "Why is the sky blue?"
vkllm -m lightning.vklm --auto --dry-run
vkllm -m lightning.vklm --serve
```

Serving supports both API dialects and alternating text-only turns. `-f FILE` supplies prompt text from a file and `--raw` bypasses chat formatting. Existing `.vktxt` packages remain available through the legacy `--text-cpu` path. Runtime validation is pending.

## Full 52-layer Vulkan acceleration (M3.1–M6.4 + C23 Clang ThinLTO, owner-verified on RTX 4060)

By default (or with `--gpu -1` / `--gpu 99`), Lightning offloads all 52 layers onto Vulkan (`nl_gemv32.comp` / `nl_ops32.comp` 32-lane warp subgroup shaders with portable `nl_gemv` / `nl_ops` fallback) while decoding the single BF16 input embedding row on CPU (saving 672 MiB VRAM):

- **Resident GPU backbone (~1.64 GiB):** 23 FP8 Mamba-2 layers (852 MiB) + 6 BF16/FP8-KV GQA Attention layers (268 MiB) + 23 NVFP4 MoE routers & shared experts (277 MiB) + packed NVFP4 131K `lm_head` (189 MiB) + recurrent SSM/conv state (~48 MiB) + FP8 KV cache (~48 MiB at 16K ctx).
- **Persistent warm NVFP4 expert cache + overlapped 4-row AVX2 cold experts:** Remaining VRAM up to the WDDM-safe `60%` device ceiling (or `--gpu-expert-cache MiB`) holds hot NVFP4 routed experts (~5.35 MiB/slot, **565 slots** measured on an 8 GB RTX 4060). `M5.1` persists hot expert heat tables (`ec_nl_<fp>.bin`) and bulk-restores `565/565` slots on startup (`VKLLM_GPU_ECACHE=0` to disable). On each MoE layer, the GPU runs the shared expert and cached routed experts asynchronously while 4-row register-blocked AVX2 CPU workers (`row_dot4_nvfp4`) evaluate cold routed experts in parallel, followed by a 1-expert/layer Zipf promotion. Async `PrefetchVirtualMemory` in `tp_open` cuts cold start 3× (`25.6 s → 8.4 s`, `VKLLM_TP_PREFETCH=0` to disable).
- **Batched Vulkan speculative verify & zero-replay device Mamba rollback (`M6.3`):** Full Vulkan Lightning automatically allocates up to 3 device-local Mamba state checkpoints (`snap_buf`, ~143 MiB allocated *after* the WDDM-capped hot-expert cache so 0 hot-expert slots are lost, falling back cleanly on tight VRAM) and pairs the shared zero-weight `TokenDraft` (`AutoCopy` 3-gram + `M6.1` code 2-gram, identifier stem, and block-delta indentation) with single-tile `T <= 4` (`gy = 1`) batched verification (`gpu_nl_full_verify` + `gpu_nl_full_commit`). Accepted drafts produce 2–4× tokens in one 4-row register-tiled pass over the 52 layers and `lm_head`; partial/zero acceptance rolls back `state_buf` on-device in ~0.25 ms with zero 52-layer replay. Kill-switches: `VKLLM_NL_SPEC=0`, `VKLLM_AUTO_COPY=0`, `VKLLM_SYNTAX_SPEC=0`.
- **Zero-thrash warm cache, ping-pong pipelining, & on-GPU greedy argmax (`M7.1`):**
  - `VKLLM_NL_EC_POL` (default `1`, set `0` for legacy policy): Zipf-stable warm-cache hysteresis (`1..8` resident restored frequency seeds, `0` non-resident, periodic halving every 512 clocks, `cand_freq >= min_f + 3` full-cache admission with 1/step decode & 4/chunk prefill eviction caps) plus 8-slice parallel staging for single-expert promotions.
  - `VKLLM_NL_ASYNC_CMD` (default `1`, set `0` for synchronous mid-layer fence wait): ping-pong auxiliary command buffer + fence (`aux_cmd`/`aux_fence`) allowing CPU cold-expert evaluation to overlap with GPU cached experts and immediately record the next layer without a mid-layer fence stall, combined with `g->defer = 1` barrier deduplication, concurrent `ws_up` slices, and coalesced 32 MiB startup uploads.
  - `VKLLM_NL_GPU_PICK` (default `1`, set `0` for full 524 KB D2H logits): on-GPU 131K greedy argmax (`NLF_OP_ARGMAX` / `NLF_OP_ARGMAX_MERGE` with IEEE-754 nonfinite checks, chat-mode added-token masking, and lowest-ID tie-breaking) reducing greedy D2H readback to 4 bytes/token (16 bytes for `T=4` verify), paired with fused parallel CPU cold-expert down-projection + weighted accumulate.
- **Mode controls:**
  - Default / `--gpu -1` / `--gpu 99`: full 52-layer Vulkan (automatically falls back to head-only or CPU if allocation fails or no Vulkan GPU is available when unpinned).
  - `--gpu 0 --gpu-head 1` or `VKLLM_NL_GPU=0`: output-head-only Vulkan offload.
  - `--gpu 0`: pure CPU execution.
- **Owner-verified RTX 4060 8 GB + i9-14900KF (16 threads, greedy 47-token answer, exact token parity across all modes):**
  - `--gpu 0` (CPU): prefill 2.6 tok/s, decode 4.7 tok/s, total 29.67 s.
  - `--gpu 0 --gpu-head 1` (head-only): prefill 8.3 tok/s, decode 10.7 tok/s, total 9.88 s.
  - `--gpu -1` (full 52-layer Vulkan + M5.1 warm cache + M5.3b batched prefill + M6.3 `spec verify T<=4` + M6.4 memory accounting & UMA coherent uploads + M7.1 zero-thrash cache, ping-pong pipelining, & on-GPU greedy argmax + Clang 23 C23 ThinLTO): DNS 23-tok decode **28.2–28.3 tok/s** (exact 47-tok parity, `6.50 s` total, `273 MiB` vs `3.44 GB` cache churn = 12.0× drop, `-59.6%` D2H, `-52.6%` fence waits, `163` startup submits); 144-tok batched prefill **63.7 tok/s** (`2.00×`); 256-tok C refactor decode **45.3 tok/s** (**9.64×** over CPU, `50%` copy draft accepted, `562/562` warm NVFP4 slots preserved); `MEMORY_NATIVE match=1` (`168,782,272` B) & `GPU_MEMORY valid=1` (`5,108,353,792` B reserved, 0-byte role/heap delta); native `--solospec-check` verified on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec` (140 LoRA + 19 `tree_head` tensors + 18.9 GB base). On integrated UMA GPUs, Lightning enforces a 4 GiB shared-RAM reserve, half-free expert cache cap, and direct host-coherent mapped uploads without staging copies.

## Optional Vulkan output layer

Use `--gpu 0 --gpu-head 1` to try a Vulkan vocabulary projection. Only the final matrix runs on the device. It expands to 1.3125 GiB of FP32 weights plus staging and driver allocations. The helper checks device identity and Q4 eligibility before the live open. The first full projection is compared with CPU scores before sampling. A failed check stops generation. No speed or long-run parity result is available. Recurrent layers, experts, attention and the sampler remain on CPU.

## Interactive CPU chat

```text
vkllm -m lightning.vklm -t 8 -c 4096 -n 128
```

Enter one user message per UTF-8 line, up to 65,536 bytes. Empty lines are ignored. Enter `/reset` on its own line to clear the conversation or `/exit` to quit. End-of-file also quits, and Ctrl+C cancels the command. Prompts and diagnostics go to stderr. Replies go to stdout, with `--ids` available in the legacy command. Use `-p` or `--prompt-ids` for a one-shot run.

Chat keeps the Lightning recurrent state and attention KV for one conversation in memory until reset or exit. The first turn uses the pinned template, with an empty system message by default. Later turns append the new user message and assistant header. Thinking is disabled and user messages containing reserved tokenizer markers are refused. Generation allows both model stop IDs and masks other added tokens to keep the dialogue structure intact.

The live history keeps generated token IDs in their original order and segmentation, including whitespace. Every assistant turn ends in the template's `<|im_end|>` and newline, including a turn stopped by EOS or by the output budget. Only the last token of a new prompt needs next-token scores. The final generated token at the budget and the closing tokens update decoder state without projecting scores.

`-c` covers the cached conversation, new prompt, full per-turn `-n` output budget, and two closing tokens. A turn that exceeds this capacity is refused before the decoder state advances. Shorten the message, use `/reset`, or start a new command with a larger context.

## NL3 manual integration

Allow about 38 GiB for the pinned source and exported package together, plus room for download caches and temporary files. The full export with `tokenizers==0.22.1` produced a 17.60 GiB file, including tokenizer, directory and alignment. To reuse an existing download, run `python tools/convert.py --hf-dir "path/to/snapshot" lightning.vklm` with a fresh output path. Keep the snapshot if you plan to repack. Chat only needs the finished package and a compatible executable.

See the [standard model guide](FULL_GUIDE.md#nemotron-lightning-and-diffusiongemma). `tools/text_pack.py` and `src/text_pack.c` use unified native VKLLM001 version 4 family 1. The importer checks the pinned source and streams 18,217 physical tensors (18,888,937,436 bytes) without MTP. Directory and tokenizer integrity are mandatory. The loader claims each expected tensor exactly once. Legacy VKTXT001 `.vktxt` packages remain readable. `tools/nl_token.py` packages byte-level BPE, added tokens and Unicode classes for `src/nl_token.c`. Rebuild with the same tokenizers version used for comparisons.

`src/nl_model.c` binds the packed projections and implements CPU Mamba, full causal attention, routed and shared experts, final RMS and full-vocabulary scoring. Two state banks protect recurrent updates. Failed steps end the request. Without `--interactive`, `src/text_cli.c` accepts a single user turn or explicit raw text/IDs. The FP32 tile reference below describes NL2. NL3 retains the mixed weights and computes on CPU. It does not claim bit parity with deployment kernels.

## NL1 contract

Target [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/bee7596271d1495f6992ae224aefde4410e816b8) at `bee7596271d1495f6992ae224aefde4410e816b8`. The [BF16 sibling](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json) agrees on architecture and layer order but lists 262144 positions versus 1048576, a different Transformers version and no mixed quantization. Use it only for architecture cross-checks.

### Disk contract

[config.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/config.json) and [hf_quant_config.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/hf_quant_config.json) agree on the 5981 quantized modules and 72 exclusions. ModelOpt 0.44.0rc5 specifies MIXED_PRECISION with static FP8 activations for 46 Mamba projections, W4A16_NVFP4 for 5935 matrices including the untied LM head, and static FP8 KV. Pin the original bytes of both manifests and [the index](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/model.safetensors.index.json) by SHA-256. Reject even reformatted metadata. Header-only inspection of all 52 shards matched 18,487 indexed tensors and 21,559,589,596 payload bytes. No weight or scale values were read.

All dimensions are C contiguous, little endian, linear weights [out,in] before packing. Layer i lives in model-(i+1 padded to five digits)-of-00052.safetensors. Prefix `backbone.layers.i.` owns BF16 norm.weight[2688] and the following `mixer.` fields. The stack in order is `MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME` (M Mamba, E MoE, A attention).

| Scope | Fields and logical shapes |
| --- | --- |
| M ×23 | FP8 in_proj [10304,2688], out_proj [2688,4096]. BF16 conv1d.weight[6144,1,4], conv1d.bias[6144], A_log, D and dt_bias each [64], norm.weight[4096]. |
| E ×23 | F32 gate.weight[128,2688] and gate.e_score_correction_bias[128]. NVFP4 experts.0 through experts.127 each up_proj [1856,2688] and down_proj [2688,1856]. shared_experts uses 3712 in place of 1856. |
| A ×6 | BF16 q_proj.weight[4096,2688], k_proj.weight and v_proj.weight[256,2688], o_proj.weight[2688,4096]. F32 k_proj.k_scale and v_proj.v_scale each [1]. |
| Boundaries | First shard BF16 backbone.embeddings.weight[131072,2688]. Last shard BF16 backbone.norm_f.weight[2688] and NVFP4 lm_head [131072,2688]. |
| Excluded MTP | Last shard has 270 tensors under mtp.layers. Layer 0 adds enorm and hnorm [2688] and eh_proj [2688,5376] to A without KV scales. Layer 1 adds final_layernorm [2688] to E. Include both block norms. All weights BF16 including the router, correction bias F32. Validate metadata then omit the entire predictor. |

Validate a shard's exact names against its index assignment and expected shapes, dtypes, adjacent byte intervals and payload length before decoding. No aliases, unindexed tensors, unsupported scale layouts, unknown variants or omitted MTP metadata. Reject duplicate header keys before insertion. Verify all shards before publishing. Payload identity and provenance remain caller responsibilities.

### Numeric reference and tiles

Follow ModelOpt [NVFP4QTensor](https://github.com/NVIDIA/Model-Optimizer/blob/a74d041ba116f6a0c824a37108e6abcd5e59fd0f/modelopt/torch/quantization/qtensor/nvfp4_tensor.py), [export utilities](https://github.com/NVIDIA/Model-Optimizer/blob/a74d041ba116f6a0c824a37108e6abcd5e59fd0f/modelopt/torch/export/quant_utils.py) and [FP8 eager](https://github.com/NVIDIA/Model-Optimizer/blob/a74d041ba116f6a0c824a37108e6abcd5e59fd0f/modelopt/torch/quantization/tensor_quant.py). These are source references, not an assertion of identical producer builds. All scales must be positive finite. Reject nonfinite inputs, outputs, underflow to zero of effective scales, malformed extents and unused companion fields.

- NVFP4 `.weight` U8 [R,K/2], low nibble first. E2M1 sign bit 3 and magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. Multiply each code by F32(`.weight_scale` F8_E4M3 [R,K/16] times `.weight_scale_2` F32 scalar []). Groups of 16 consecutive K values never cross rows. No swizzle, zero point or activation scale. Keep BF16 inputs in the deployment comparison.
- FP8 `.weight` F8_E4M3 [R,K] times `.weight_scale` F32 []. E4M3FN uses bias 7, subnormal step 2^-9, finite maximum 448 and reserved signed NaNs 0x7f/0xff. Carry `.input_scale` F32 [1] separately. For static fake quantization return s × E4M3FN(clamp(x/s, ±448)), nearest even. Apply at both Mamba projection inputs. Use the same rule with each K/V output scale before cache insertion when comparing FP8 KV. Do not fold activation scaling into weights.
- BF16 expands exactly by restoring 16 low zero bits. Output native little-endian F32 bytes, with ordinary F32 product rounding and no further low-bit quantization. This reference deliberately separates decoding from deployment BF16 rounding.
- Python accepts caller-owned immutable complete-row tiles, at most 65536 logical values. Flatten trailing axes (vectors as a single row). Maximum input bytes are 262144 for F32, 65536 + 8 for FP8 or 32768 + 4096 + 4 for NVFP4. Allow 262144 output bytes and an equal temporary buffer plus constant scalar work, independent of matrix or shard size. Release each tile before advancing. Errors raise ValueError and return no partial result.

### Token step

Use Transformers 5.8.1 [NemotronH](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/nemotron_h/modeling_nemotron_h.py) and [gated norm](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/zamba2/modeling_zamba2.py) as the equation reference. For a single unpadded sequence each mixer consumes prenorm RMS(x) with direct gamma and epsilon 1e-5. Add the mixer output to the original residual. Final RMS precedes lm_head. No projection biases. Compare isolated functions with F32 operands and accumulation. Reference BF16 residual casts, cache convolution precision, reduction order and casts of state for readout can change deployment results.

1. M follows cached `torch_forward` (lines 376–475). Split in_proj as gate[4096], xBC[6144], dt[64]. For each channel dot the previous three raw xBC values oldest first and the current one with the four taps, add bias then SiLU. Split as x[64,64], B[8,128], C[8,128]. For head h use group floor(h/8), step t = max(0.001, softplus(dt[h] + dt_bias[h])), decay = exp(-exp(A_log[h]) × t). The eager reference clamps only the minimum. Fused selective_state_update can omit this floor. Do not impose the 0.1 initialization ceiling. Per lane update F32 S[h,lane,j] = decay × S + (t × B[group,j]) × x[h,lane]. Read the new S dotted with C[group] plus D[h] × x. Multiply by SiLU(gate) before RMS over eight consecutive groups of 512 with mixer gamma, then apply out_proj.
2. E follows lines 596–761. F32 gate matmul produces 128 logits. Rank sigmoid(logit) + correction with lower ID winning ties (upstream unsorted topk does not guarantee tie order). One routing group survives, so select six globally. Weight by the original sigmoid divided by the sum of selected sigmoids plus 1e-20, then multiply by 2.5. Sum six weighted down(ReLU(up(x))²) outputs in selection order. Add the single unweighted shared expert once. No latent projection or GLU.
3. A at zero-based 5,12,19,26,33,42 follows lines 812–884. Causal full attention, 32 query heads of width 128 sharing two KV heads in contiguous groups of 16, scale 1/sqrt(128), softmax then V and output projection. Position indexes cache and mask only. The attention forward does not call rotary despite config rope fields. Attention belongs to NL3.

C11 functions operate on disjoint caller-owned contiguous spans counted in floats, with fixed checkpoint dimensions. Validate pointers, extents and finite arithmetic. Return a status and publish state and outputs only on success. Scratch may be clobbered. Zero the entire history and S per layer at reset. No allocation, mutable globals, implicit positions or cross-sequence sharing.

### Memory and reuse

- Main source payload 18,888,937,436 bytes excludes 2,670,652,160 bytes of MTP. Fully expanded F32 main parameters need 126,311,761,152 bytes plus 58 F32 activation/KV scales and bookkeeping. Routed weights total 29,374,808,064 logical elements, of which 1,376,944,128 are selected per token across 23 layers. Shared experts add 458,981,376 always active. Selection reduces arithmetic, never the full residency budget.
- Per sequence, 23 F32 S arrays require 48234496 bytes plus 1695744 bytes for three taps of F32 raw history. One reusable transaction buffer holds 524288 + 6144 + 4096 floats (2138112 bytes) for candidate state, convolution and output. Routing requires 128 scores, six IDs and weights and at most one 2688-float scratch row for merging, separate from caller projections.
- Six layers × two KV streams × two heads × 128 lanes require 3072 bytes per cached token at FP8, 6144 at BF16 or 12288 at F32. Budget by actual capacity, separately from logits, attention scratch, model mapping and importer metadata.
- Reuse `src/kernels.h:102–109` F32 dots and direct-gamma RMS for integration. Lines 111–129 implement different DeltaNet dynamics and FP16 cache operations. Neither supplies this SSM or static FP8. No mixed path in `tools/convert.py`. Keep GPU, Auto, speculative and unsupported cache modes closed.

### Text boundary

Use pinned [tokenizer.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/resolve/bee7596271d1495f6992ae224aefde4410e816b8/tokenizer.json) (SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`), [tokenizer_config.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/tokenizer_config.json), [chat_template.jinja](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/chat_template.jinja) and [generation_config.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/raw/bee7596271d1495f6992ae224aefde4410e816b8/generation_config.json). PreTrainedTokenizerFast, 131072 BPE entries, 1000 added-token records, no normalizer or automatic BOS/EOS. Isolate the exact case-sensitive Unicode Split regex with individual digits, then ByteLevel without another regex or space prefix. Preserve added-token flags including ordinary thinking delimiters 12/13. Existing GPT-4o and Qwen flags in `src/tokenizer.h:18–27` are insufficient evidence of parity.

Use the exact template (SHA-256 `58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9`) including the system turn, tool rendering and history truncation. Roles use im_start 10 and im_end 11. Generation appends `<|im_start|>assistant\n<think>\n` by default or `<|im_start|>assistant\n<think></think>` with thinking disabled. Stop on 2 (</s>) or 11. BOS is 1. Generation pad 0 differs from tokenizer pad/eos 11. Reject unverified tokenizer, template, padding or special-token behavior. No fallback to a generic chat format.

## NL2 integration handoff

The two isolated assignments target `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` revision `bee7596271d1495f6992ae224aefde4410e816b8`.

**Importer implemented in `tools/nemotron_lightning.py` (Python 3.10+).** Call `validate_manifests(config, quant, index)` on the three original byte strings (4,171,763 bytes combined). For each one-based shard 1–52 read and bound the little-endian u64 header length against the file size and 300,000-byte cap before allocating. Pass just the JSON bytes and actual remaining byte count to `validate_shard(shard, header, payload_size)`. It returns half-open byte intervals relative to the payload. Keep one parsed header, offset map and schema at a time. A successful single-shard check cannot certify the whole set or the provenance of payload bytes.

Pass the physical parameter name, zero-based first row, row count and matching immutable slices to `decode_tile(shard, name, first, rows, data, ...)`. Supply `weight_scale` and `weight_scale_2` for NVFP4, `weight_scale` and `input_scale` for FP8, only `kv_scale` for K/V. Keep the four-byte scalar companions identical across row tiles. Use the scale rows from the same offset in the logical matrix as the weights. Store `Tile.values` and retain `Tile.input_scale` or `Tile.kv_scale` when present. `fake_fp8(values, scale)` accepts up to 65,536 little-endian F32 elements and a decoded float scale. On `ValueError`, discard the staged conversion. The helper cannot detect a caller substituting another equal-length row slice. NL3 must bind slices to validated offsets and verify complete row coverage.

**CPU implemented in `src/nemotron_lightning.c` and `src/nemotron_lightning.h`.** Use `nl_mamba_step` after the 10,304-element projection and before out_proj. Supply 18,432 history and 524,288 S floats per Mamba layer per sequence, 534,528 scratch and 4,096 output floats. Use `nl_select_experts` on 128 logits and corrections with 128 scratch floats. Evaluate the six selected and one shared MLP externally. Call `nl_merge_experts` with the route, six contiguous 2,688-element rows in route order, the shared row, and separate 2,688-element scratch and output. Calls require nonoverlapping live spans and truthful capacities. No memory is retained by C. `NL_INVALID` indicates structural errors and `NL_NONFINITE` indicates numeric failure. Only `NL_OK` commits outputs and state. Cross-layer rollback remains the caller's job.

The former NL2 integration checklist is addressed by the manual path above. Requantization, acceleration and speculation remain out of scope.

**Owner checks for the coordinator.**

- Compare decoded rows and static FP8 round-trips with the pinned mixed model and ModelOpt, including ties, saturation, subnormals, malformed extents, missing scales and tile boundaries. Record maximum and RMS error before any optional native requantization.
- Feed identical saved projections to both eager F32 and C. Compare convolution history, S, readout and gated RMS per token, including steps below 0.001. Isolate BF16 and fused-kernel differences separately. Feed fixed gate logits to compare selected IDs, raw sigmoid weights, correction-only ranking, tie behavior and shared contribution.
- Check short buffers and nonfinite rollback. After integration compare single-step and chunked prefill, resumed continuation and a fresh reset with history, S and KV restored together. Check both stop IDs and record per-layer and next-token differences, peak memory and committed output.

**Review receipt.** Independent NL1 review preceded both assignments. A single writer handled both isolated components because parallel worker slots were occupied. Independent static review of NL2 covered fidelity, bounds, ownership and exclusions. Follow-up inspection confirmed duplicate keys fail before insertion and the merge rejects excessive total weight with F32 tolerance while allowing near-zero sigmoid sums. Pass the selector result unchanged. GCC 16.2 compiled the final private production object cleanly with C11, O2, Wall, Wextra, Wconversion, Werror, pedantic, fast math disabled and contraction off. No linking, Python execution, tests, weight reads, inference or benchmarks. The four files were untracked on main at review.

NL3 integrated for owner validation.
