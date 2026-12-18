# Q3 four-row repacking feasibility (4.11.3e)

**Recommendation: HOLD implementation pending owner measurements.** A lossless code payload layout with small alignment padding is feasible for complete four-row groups of CPU dense-Q3 matrices. It could improve locality, but today's Q3 AVX2 path already groups four output rows around the same activation tile. Owner runs show costly verify projections, but do not isolate repacking. Only pursue an opt-in candidate if matched profiling shows Q3 matrices on the committed-token critical path; no new default follows from current results.

## Actual format and current dispatch

The format is defined in `tools/convert.py` (`T_Q3=6`, `quant_asym`, `row_bytes`), read by `src/kernels.c` (`qmat_row_bytes`, `asym_code`), and unpacked by `src/kernels_x86.c` (`group_q3`). Q3 uses blocks of 32 values, with `nb=cols/32`. It requires `cols % 256 == 0`; thus `nb % 8 == 0` and there is no partial eight-block group for an eligible row.

One source row consists of:

| Region | Bytes | Meaning |
|---|---:|---|
| Header | 4 | Two FP16 row factors: global scale `dsc` and global minimum factor `dmn`. |
| Block scales | `nb` | One unsigned byte `sc8[b]` for each block. |
| Block minimums | `nb` | One unsigned byte `mn8[b]` for each block. |
| Quantized codes | `12nb` | `nb/8` groups of 96 bytes. Each group encodes 256 values using two 32-byte low-bit planes and one 32-byte high-bit plane. |

Therefore `row_bytes = 4 + 14nb`; each decoded weight is `dsc * sc8[b] * q - dmn * mn8[b]` with `q∈[0,7]`. Block scales/minimums are bytes, not FP16. In each 96-byte group the first 64 bytes hold packed low two-bit vectors and the final 32 bytes hold the high bit for each of eight vectors. Keep the exact `asym_code` / `group_q3` mapping and source code bytes; repacking must not requantize.

Q2A (type 7) is a distinct 2-bit format: same 4-byte header and `2nb` metadata bytes, but 64 code bytes per eight-block group, no high-bit plane, `q∈[0,3]`, `4+10nb` bytes/row (2.5 bits/weight). Its four-row cell would be 64 metadata bytes + 256 code bytes = 320 bytes/group, versus Q3's 64+384=448. It must not pass through Q3's high-bit reader. Q2A is expert-oriented; current repack policy excludes routed experts. Any Q2A repack requires separate justification for expert duplication and memory.

Zero Q3 repack count is expected: `rp_mat` in `src/model.c` accepts Q8/Q4/KF4 only; the model-memory estimator has the same allowlist. A four-row Q3 AVX2 kernel already exists (`dot_rows4 → kq_dot_asym4 → dot_asym4`), but no packed Q3 representation/dispatcher exists. Even with Q3 admitted by type, eligibility must require file-backed 2-D weights, cols >=256 and divisible by 256, >=4 rows, CPU execution, and a supported role. Preserve existing exclusions for routed experts, LM head, skip-column copies, GPU-only layers and special paths. Non-x86 retains direct/reference Q3. Converter/requantizer falls back to Q4 with a note for widths not divisible by 256.

## Lossless candidate layout

For each group of four output rows, use a 64-byte header (four source `dsc,dmn` pairs of 4 bytes each, then 48 unused/padded bytes), followed by one 448-byte cell per eight-block group:

```text
four-row tile: 64 + 448 * G bytes, where G = cols / 256
  64-byte header: [row0 dsc/dmn][row1][row2][row3][48 padding]
  each group g:
    [row0 sc[8], mn[8]] ... [row3 sc[8], mn[8]]  = 64 B
    [row0 raw q[96]] ... [row3 raw q[96]]        = 384 B
```

Each cell is 64+4×96=448 bytes. Cell size and tile size are multiples of 64, assuming an aligned base. Each row code slice is 96 bytes, a multiple of 32. Keep the four rows' Q3 code bytes unchanged; reorder only their per-block scale/minimum bytes into the cell. The custom four-row reader loads each row's global factors from the tile header and that row's scale/minimum bytes from the current group. It must preserve the current affine dequantization, activation-sum correction and FMA/accumulation order. Any changed reduction order is a separate numerically tolerant candidate requiring its own validation.

Let G=nb/8. Four source rows occupy `16 + 448G` bytes. The padded tile occupies `64 + 448G`: 48 bytes extra per four rows, or 12 bytes/row. Set effective row stride to `16 + 112G`, so four row strides exactly equal one tile. Only complete rows (rows & ~3) are packed; tail rows continue from the original QMat. A compact 16-byte header would avoid the 48-byte pad, but shift group cells 16 mod 64; unaligned loads are possible, yet padded alignment makes the candidate simpler. Q4/KF4 existing cells are 64 + 4×128 = 576 bytes/group; Q8 is 64+4×256 =1,088 bytes/group. Q3 is not an expanded Q4 copy.

The current direct four-row kernel loops groups then rows, loading each row's group from a row-major matrix with large row stride. A cell-major candidate could improve spatial locality and simplify sequential traversal; it does not remove the existing four-row arithmetic or shared activation unpack. Whether row stride is the bottleneck is unknown.

## Memory, conversion and forecasting

For a matrix with R4 = rows & ~3 complete rows, source footprint is `R4*(4+14nb)`. Candidate footprint is `(R4/4)*(64+448G) = R4*(16+112G)`, exactly 12*R4 bytes larger before allocation rounding. Existing allocation prefers 2 MiB pages for large repacks; sum rounded allocations per matrix, not just a global rounded total. Each candidate exists alongside the file-backed original. Count the new CPU allocation and transient overlap; distinguish mapped file size, file-cache residency and private committed memory. Preserve source matrices for GPU upload, scalar/single-row paths, dequantization, and fallback. Share packed entries only when identity, type and shape are exactly the same; free once with owning model.

Conversion is one-time O(R4*nb) work: read factors and source codes, interleave scale/minimum bytes, copy code slices and write the header. No quantization or floating-point conversion is required. Lower-bound logical traffic is about one source read plus one candidate write. Actual startup cost, paging, NUMA behavior and peak resident memory are unmeasured. NT=1 can still use a four-output-row dot; it has no cross-token reuse, still pays allocation/copy cost, and needs its own measurement; the repack must preserve the ordinary Q3 path and default-off selection.

Auto's current repack accounting mirrors the Q8/Q4/KF4 allowlist and must remain unchanged until runtime supports Q3. A future implementation must add exact per-matrix candidate allocation, per-allocation alignment and peak overlap to CPU memory accounting. Do not count mapped source weights as newly allocated private memory, count header padding as weights, double-count `dsc/dmn`, or claim the repack reduces logical model traffic. Mark allocation estimates separately from observed residency/file cache.

## Evidence and decision gate

Wave 7's strict Qwen3.5-4B Q3 sweep has one 256-token observation per condition: 49,152 draft words at 10.93 tok/s (verify projections 15.820 s, NT=3 in 80/102 rounds); 65,536 at 10.77 tok/s (15.709 s, NT=3 in 79/100). Current repack reports zero Q3 matrices. These observations motivate examining Q3 verification but are not candidate-repack measurements. They do not establish that Q3 repacking beats direct Q3 or that the Q3/Q4 speed gap is caused by repacking: quantization/kernel, accepted widths, speculation and workload costs differ, and the Q4 rows at the same cutoffs still change quantization and layout together; there is no matched repack-only comparison.

Owner comparison after an opt-in candidate exists:
1. Same Q3 model, build, prompt, seed/sampler, context, draft words, cache state, threads, output length, power and competing load. Compare direct baseline with candidate off/on; hold any unrelated Q4/Q8 repack state fixed. Alternate run order and repeat warm, cold and sustained.
2. Record actual Q3 tensor roles/calls and time, NT=1/2/3/4, tails (rows mod 4 and forward widths), short/long prefill, verification, committed tokens/s, startup/copy time, memory peak, output/greedy parity, accepted prefix and rollback/cache continuation.
3. Check reference/non-x86 fallback, allocation failure and unsupported-width behavior. Compare Q4 repack on/off separately. A Q3/Q4 comparison changes quantization and cannot isolate repacking.
4. Keep Q2A expert costs/results separate; do not generalize a dense-Q3 outcome to routed-expert repacking.

**Proceed only if repeated owner runs reduce elapsed time per committed token without output/rollback divergence and with acceptable startup and peak-memory cost on the target laptop.** No speedup, quality, memory fit or universal default is claimed here.

## Related Wave 10 study: Q3 activation lookup (4.15.1)

**Decision: keep the native AVX2 Q3 path.** Activation lookup is independent of weight repacking. The exact lookup decomposes each unsigned three-bit code into three quartet masks, then combines signed activation sums as `T[m0] + 2*T[m1] + 4*T[m2]`. It must retain the original per-block scale, affine minimum subtraction and reduction order.

A direct int16 table costs 256 additional bytes per 32 activations (20 KiB at input width 2,560; 72 KiB at width 9,216). A complement table cuts storage but adds mask normalization and subtraction. AVX2 lookups need both bytes of each int16 sum and stay within 128-bit lanes. The current four-row dispatch does not carry a prepared activation-table lifetime across the projection; staging per callback repeats setup. Transposing native Q3 masks or separately packing weights adds work or storage. This is not evidence of a measured slowdown.

Reopen only after matched owner measurements show ordinary Q3 single-token projections matter. A width-one kernel call can also be a tail or one routed expert within wider verification, so use phase and route as well as tile width. Require exact sums, scales, minimums and tails, opt-out and portable fallback, and a setup-inclusive benefit in matched committed-token time and peak memory. No selector, Q2A, verifier or Auto change was added.
