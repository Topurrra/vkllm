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
