# Importance-aware dense Q2A/Q3 pilot

Use `--dense-pilot importance` to choose Q2A or Q3 for each eligible dense MLP gate and up matrix in the middle layers. The experimental native v3 file loads with the manual CPU pilot. Use a current build that supports layout mode 4.

## Allocation rule

The converter checks the `QDIMAT01` artifact against the byte size and SHA-256 of the entire native source. For an eligible gate or up tensor, it encodes Q2A and Q3 with the same activation importance vector and scores the weights decoded from the packed rows. This includes reconstruction error from the stored scales and minima. The score is a float64 sum over all rows and input columns, using the squared weight differences multiplied by the corresponding column importance. The importance vector is the calibration mean square for each input channel divided by the average channel mean square, clipped to `[0.01, 50]`.

The converter chooses Q2A if the Q3 score is positive and the Q2A score is at most twice the Q3 score. It chooses Q3 when the Q2A score exceeds that budget or the Q3 score is zero. A Q3 source supplies its original packed rows as the Q3 candidate, so its Q3 score is zero. The fixed ratio of 2.0 is an experimental conversion threshold. Held-out model quality and CPU speed require separate measurements. Conversion scores both candidates before writing the chosen layout and uses bounded row slabs.

Calibrated, supported, width-aligned middle-layer down matrices use Q3. Gate, up and down matrices with missing or all-zero calibration, widths indivisible by 256, or unsupported source encodings retain their source rows. The first and last two layers, attention and recurrence, embeddings and output weights, and all tensors outside the covered MLP roles retain their source rows. The pilot uses the text-only dense native base and source restrictions of the [Wave 13 pilot](FULL_GUIDE.md#wave-13-dense-importance-low-bit-weights-and-quest-verify).

## Matched owner comparison

Use the local native base and calibration commands from the Wave 13 guide. Prefer an original native F32 base. A tensor that changes encoding from a quantized source requires `--allow-requantized-source` and calibration collected against that exact file.

```powershell
# $base, $stats and the fresh $out directory come from the Wave 13 guide.
$layouts = @{}
foreach ($arm in 'q4','q3','mixed','importance') {
    $layouts[$arm] = Join-Path $out ('pilot-' + $arm + '.vklm')
    python tools\requant.py $base $layouts[$arm] --dense-pilot $arm --dense-imatrix $stats
    if ($LASTEXITCODE) { throw "Dense layout $arm failed" }
    python tools\xray.py $layouts[$arm] --dense-layout
    if ($LASTEXITCODE) { throw "Dense layout $arm inspection failed" }
}
```

The Q4 and Q3 controls use their named types on eligible middle-layer MLP matrices. The fixed mixed arm uses Q2A on every eligible gate and up tensor and Q3 on eligible down tensors. All four arms use the same protected layers and calibrated scope. The importance arm may select Q3 for every scored tensor.

The embedded report records each source and final encoding, coverage, sample count, reason, packed bytes and additional rounding. It records the threshold and `weighted_sse.q2a` and `weighted_sse.q3` for every scored gate and up tensor. X-ray checks that the recorded decisions match the threshold, eligible roles and physical directory. It also reports the actual total, tensor payload, scale, tokenizer, directory and report bytes. Verifying the recorded scores requires the original source and calibration.

Run the four arms with the same CPU binary, threads, CPU-only flags, context, KV type, prompt IDs and generation settings as described in the Wave 13 guide. Use held-out coding, prose, instruction-following and long-context retrieval prompts. Define acceptable quality drift before comparing the arms. Record actual file bytes, process peak working set and private bytes, prefill time and committed decode throughput for matched completed workloads. Quality, runtime memory and speed await owner measurements.

## Native C23 Hadamard Rotation (`P2.2`) & Zipf `--slim-moe` (`P2.3`)

Zero-Python C23 model-surgery commands operate directly on `.vklm` or HuggingFace checkpoints without altering the `.vklm` header version:

- **Hadamard Outlier Rotation (`--convert --hadamard`, `--requant`):**
  ```powershell
  vkllm --requant input.vklm output-q2-had.vklm --quant q2 --hadamard [--hadamard-block 64|128]
  vkllm --convert hf_folder output-q2-had.vklm --quant q2 --hadamard
  ```
  Applies deterministic Rademacher + Fast Walsh-Hadamard block rotation (`HAD64`/`HAD128`, `src/core/public/hadamard.h`) to weights prior to weighted least-squares `WT_Q2A`/`WT_Q3`/`WT_TQ2` quantization and stores per-layer role masks in a `hadamard.map` (`WT_I64 [NL, 3]`) metadata tensor. At runtime, CPU (AVX2/NEON/scalar) and Vulkan (`ew.comp` `op=19`) rotate activations identically so `<R(w), R(x)> = <w, x>`. Verified on `SmolLM2-135M`: `538.93 MB → 166.55 MB` (`-69.1%`), `--gpu-check` `0.033` avg diff (`68/68` top-word match), `accounting=valid`.
- **Zipf Frequency-Guided MoE Cold-Tail Compression (`--slim-moe`):**
  ```powershell
  vkllm --slim-moe model.vklm model-slim.vklm --hot-ratio 0.25 --cold-quant q2 --hadamard [--imatrix stats.bin]
  ```
  Ranks routed experts per layer from `QIMAT01` imatrix + `ec_moe_*.bin` hot-expert frequency + router-norm fallback, keeps the top `hot_ratio` experts byte-for-byte untouched in `mlp.experts.{gate_up,down}_proj` (fitting cleanly into the Vulkan hot-expert VRAM pool, sized by `e_hot`), and compresses cold-tail experts into Hadamard-rotated `mlp.experts.cold_{gate_up,down}_proj` mapped via `moe.slim_map` (`WT_I64 [NL, E]`). Verified on `Qwen3-Coder-30B-A3B` (`17.22 GB → 11.85 GB`, `-31.2%`, `32/128` hot `Q4` + `96/128` cold Hadamard `Q2A`) and synthetic 4L 16E MoE Vulkan `--gpu-check` (`0.038` avg diff, `accounting=valid`).

## Native `WT_EXL3` (`P3.1`), `WT_MXFP4` (`P3.2`) & Biphasic `KV_BIPHASIC` (`P2.5`)

- **`WT_EXL3 = 12` (`Muse-Glimmer-1.5-30B` 2-Bit Trellis):** Stores packed `mul1` MCG-32 trellis tiles (`16×16` tiles, `k2` in `2..6` bits/weight) + `FWHT-128` `su`/`sv` signs directly in `.vklm` (`src/core/public/exl3_trellis.h`, Vulkan `src/shaders/exl3_gemv.comp`). Shrinks a 30B *dense* model to `~6.6 GB` for 100% VRAM-resident inference on 8 GB GPUs; verified via `--lut-check` (`k2=3..6`) and Ora `qtip_trellis` `--gpu-check` (`0.001` avg diff, `174/174` exact).
- **`WT_MXFP4 = 13` (Mistral-5 `NemoChonk` Block-32 MXFP4):** Stores `17 B` per 32 weights (`1 B` `UE8M0` shared power-of-two exponent + `16 B` `E2M1` packed nibbles) for both GPU VRAM and multi-threaded CPU/mmap execution (`src/kernels.c`, `src/shaders/{common.glsl,mm.comp,mm32.comp,mm4_32.comp}`). Stream-packed in `< 64 MB` RAM during zero-Python `--convert`, verified via `--lut-check` and 5/5 NemoChonk `--gpu-check` modes (`0.003` GPU-vs-CPU MoE diff, `153/153` exact).
- **`KV_BIPHASIC = 3` (`--kv-type biphasic`):** Stores 4 permanent lossless `FP16` attention sinks (`pos 0..3`) + a circular `FP16` live frontier (`512` tokens default, `VKLLM_KV_FRONTIER`) + a `HAD64` 2-bit Lloyd-Max temperature-equalized archive (`1/(1 - NMSE_K)`), merged in one pass via split-KV LSE (`qkprep.comp`, `attn.comp`). Reduces 128K KV cache on 30B `Qwen3-Coder` from `12.88 GB` FP16 to **`2.11 GB` (`6.1×` smaller)** inside 8 GB VRAM.
