# Phase A CPU kernels

> **Status update (PR #19 `7216737` + Phase 2.2) — Implemented / owner-sampled, full cross-model validation open.**
> The Windows CPU + Vulkan hybrid MoE acceleration baseline is merged in PR #19 (`7216737`): AVX2 fused `swiglu_quant_q8_rows`, Windows P-core worker ordering + active-pass pool spin, `repack_experts`, 32-lane subgroup `mm32`/`mm4_32` Vulkan shaders, fused `HC=4` mixers, `WT_KF4` GPU + 4-scale MSE role-protected `tools/requant.py`, Zipf hot-expert cache hysteresis, and 1-layer-ahead CPU cold-expert prefetch. Phase 2.2 adds the disk-backed `<model>.rp4` zero-RAM repack cache and GPU-head `DFlash2` top-`K` scoring (`VKLLM_GPU_DF_HEAD`). Open next steps: `INT8 dp4a` Vulkan kernels, mid-pass GPU PLE/expert deduplication, and full cross-model validation.

## W19 · NT4 reaches the right workload

The pinned 307-token survey reported 33.6 prompt tok/s for the reference and 33.4 for the split implementation. Lines 60 and 107 of `vkllm-phase-a-20261218-201451-e6171236.txt` show identical ordinary prompt `rp_q4` counts of `0/0/1130496/85917696/0` at widths 1/2/3/4/8. Width four covers 76 of 77 reported repacked Q4 tiles by weight-row count. The ordinary decode counters at lines 62 and 109 are all width one. A change to NT4 therefore targets prefill and eligible verification work. It cannot accelerate those singleton calls directly.

In `src/model.c`, `mm_prefill8` can consume full groups of eight for eligible 17–64 row jobs when compiled in. Check the width histogram on each build. In `src/kernels_x86.c`, runtime dispatch selects the AVX2, AVX-VNNI or AVX512-VNNI function. The split branch of `V(kq_rp4)` in `src/kernels_x86_dot.h` requires AVX2 without DPBUSD, repacked Q4, NT=4 and `VKLLM_EXPERIMENT_RP4_Q4_NT4=1`. It calls the pair kernel twice with different output offsets and the same activation input. The new `PROFILE cpu_projection` field `rp_q4_pair_nt4` reports eligibility when the same flags are applied across translation units. Combine it with the width histogram.

### Windows GCC assembly review

MinGW GCC 16.2.0, x64. Compile only. Use separate output files and set the selector to 0 and 1.

```powershell
foreach ($nt in 0,1) {
    gcc -O3 -mavx2 -mfma -mf16c -std=c11 -Wall -Wno-unused-function -Isrc -Isrc/third_party -S -masm=intel "-DVKLLM_EXPERIMENT_RP4_Q4_NT4=$nt" src/kernels_x86.c -o "$env:TEMP/vkllm-nt$nt.s"
}
```

| Assembly from this compile | Static inner-loop evidence |
|---|---|
| Reference `kq_rp4_avx2`, mode 8 → `.L262` → `.L207`, inner `.L218` within `.L217` | 32 `vpmaddubsw`, 4 vector FMAs and 55 explicit YMM memory operands based on RSP. The accumulator array is also addressed through RDX derived from stack-aligned R10. |
| Split `dot_rp4_q4_pair_nt4_avx2`, inner `.L184` | 64 `vpmaddubsw`, 8 vector FMAs and 40 explicit YMM memory operands based on RSP. All eight FMAs use stack operands. The caller issues a call followed by a tail jump for the other output pair. |

These are static instruction counts for different amounts of work per loop body. They cannot be subtracted to estimate runtime savings. The split still has stack traffic, including accumulator updates. The two passes can reload activations. The observations do not establish which cost dominates. Keep the existing default. A useful next kernel experiment would shorten activation lifetimes within the pair loop, then inspect generated accumulator accesses before timing. Require repeated unprofiled prefill and verification comparisons with matched thread count and output parity.

## W25 · Q8 attention dispatch

Grouped KV attention uses `att_q8_tiles` and `att_q8_tile_task` in `src/model.c`. Activation packing via `quantize_row_q8_grouped` is a separate operation. The optional x86-64 grouped build excludes the KV reference implementation. Eligibility requires Q8, valid K/V storage and row stride, positive head counts with an integral query/KV head ratio, and a head dimension divisible by 64. Quest verification bypasses this scheduler.

- Grouped pairs adjacent token rows for batches of 2–4. The extra prefill flag extends row pairing to larger batches. Indexed, Quest-selected and one-position-window inputs bypass adjacent-row pairing.
- Remaining rows can pair neighboring query heads that share a KV head. Odd heads run singly. When no pairs are possible the ordinary scheduler handles the batch.
- The paired task uses `kv_q8_dot2` and `kv_q8_axpy2` on the common interval, preserving separate softmaxes and handling edges separately. Different selectors or an empty intersection can split a scheduled tile into two scalar operations.

The new `PROFILE q8_schedule` counters use the dispatch thread. Multiply the sum of `row_pair_tiles` and `head_pair_tiles` by two, then add `single_heads` and `fallback_heads` for scheduled query heads. The counters cannot tell whether every tile shared data inside the worker.

The short survey measured 250.659 / 201.698 / 211.283 ms of attention scan for plain / grouped / paired and 12.571 / 12.793 / 13.029 s to first answer. The grouped scan saved about 49 ms, just 0.39% of the reference first-answer time. Prefill varied substantially between groups. Compare actual occupied lengths around 4K and higher, inspect odd tails and window boundaries, and verify retrieval and logits before drawing a long-context conclusion. Keep diagnostic traces separate from timing.
