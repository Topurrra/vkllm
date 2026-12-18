# AVX2 verification and activation packing audit (4.11.3b)

**Decision:** The next x86 kernel experiment should target register pressure in the *existing* three-token repacked Q4 loop, **if** the new request profiler shows that these projections dominate time per committed token. The production compilation examined below really does emit stack traffic in that loop. It does not demonstrate a speedup, a cache miss, a DRAM bottleneck, or that this loop dominates an actual generation. No kernel, layout, ABI, dispatch or default changed in this study.

## Which width is really executed?

Source anchors describe local vkllm `b5861c4`; follow the named functions if later edits move lines. In `src/main.c`'s ordinary speculative step (~1203–1210), the target sees one known token plus the bounded proposals, not just the number guessed. The server/CLI can also use plain decode, variable depth, copy proposals, or a shorter tail. `mm_task` in [model.c](../src/model.c#L199) tiles token rows in groups of at most four; each call covers four weight/output rows. Thus request width, forward chunk width, and microkernel NT are different quantities.

| NT | Typical producer, not a guarantee | Live mathematical sums per output-row tile |
|---|---|---:|
| 1 | Ordinary decode; a tail of any wider call | 4 |
| 2 | Known + one guess | 8 |
| 3 | Known + two guesses, including the reference MTP depth at full width | 12 |
| 4 | Known + three guesses; repeated four-token tiles during longer prefill/verification | 16 |

[dot_rows4](../src/kernels.c#L175) selects repacked mode 7 (Q8), 8 (Q4), or 9 (KF4). [kq_rp4 / dot_rp4](../src/kernels_x86_dot.h#L283) already instantiate all four constant NTs for each mode. [ISA dispatch](../src/kernels_x86.c#L221) selects baseline AVX2 or an available compiled VNNI variant; the results below are for **baseline AVX2 only**. Adding another width switch is not the opportunity.

- **Weights.** [rp_mat](../src/model.c#L111) only packs eligible matrices with complete 256-column groups and at least four rows, and uses `rows & ~3` for the new copy. The original view remains for output-row tails, noneligible shapes, and fallback. One packed cell spans four output rows by eight blocks of 32 columns: 64 B of FP16 scales plus 512 B compact nibbles (Q4/KF4), or 1,024 B of Q8. The Q4 cell is 576 B, *not* an expanded 8-bit copy. Q4 masks/shifts nibbles and subtracts eight times the activation block sum. KF4 uses a lookup shuffle and signed products; Q8 uses signed products without nibble unpack. Their pressure and arithmetic are not interchangeable.
- **Activations.** [quantize_row_q8](../src/kernels_x86.c#L73) computes one FP32 scale and one signed-quantized sum per 32 elements; stages eight blocks of int8 into a 256-byte group and transposes to dot-product order. Remaining incomplete groups use ordinary block order. [quant_rows](../src/model.c#L295) works row-by-row (serial below 65,536 elements). The dense MLP already shares one packed input across gate and up; its down projection needs a *different* post-activation input. DeltaNet already shares packed input across QKV, z, b and a ([dense_mlp](../src/model.c#L1058), [deltanet](../src/model.c#L687)). Re-quantization close in the call graph is not proof of redundant work.
- **Scheduling/cache.** [mm_run](../src/model.c#L254) gives workers contiguous four-aligned row chunks, sized from the row count, worker count and T (16–1,024 rows). Pool completion is synchronous. Each `mm_task` calls the dot routine again for each new four-token tile, revisiting the weight cell for wider prompts. That can be useful cache reuse rather than a second trip to DRAM. Short verification has only one tile at T=3. Long prefill and batch-1 decode need separate evidence; do not use a short-prompt aggregate to tune them.

## Compiler evidence: Q4, NT=3

Assembly only, unmodified production translation unit. Compiler: **WinLibs GCC 16.2.0 r3, x86_64-w64-mingw32, UCRT POSIX SEH**. From the repository root, the compile-only invocation used `gcc -O3 -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party -S -masm=intel -fverbose-asm src/kernels_x86.c -o <private-output>.s`. No link, binary execution, timing, calibration or GPU discovery was performed for this audit.

In **kq_rp4_avx2**, mode 8 branches to `.L262`; NT 2 goes to `.L205`, NT 3 to `.L206`, NT 1 falls through and NT 4 uses `.L207`. NT 3 initializes twelve 32-byte accumulators under an aligned stack-derived pointer. The following abridged instructions are from that path in this compiler build (labels/registers are not portable):

```asm
.L214:                                  # 256-column group
    vmovdqu     ymm5, YMMWORD PTR 224[r9]     # activation bytes
    vmovdqu     YMMWORD PTR 128[rsp], ymm5    # GCC %sfp
    ...
.L215:                                  # output row inside the group
    vpmaddubsw  ymm15, ymm6, YMMWORD PTR 128[rsp]
    ...
    vfmadd213ps ymm0, ymm1, YMMWORD PTR -32[rdx]
    vmovaps     YMMWORD PTR -32[rdx], ymm0   # accumulator
    ...
    jne         .L215
    add         rax, 576
    ...
    jne         .L214
```

The compiler hoists activation vectors for reuse across the four rows but stores some to stack and consumes them as memory operands. It also spills an intermediate multiply-add result to `96[rsp]` and folds the reload into a `vpaddw`. These operations are **inside** the accumulator/group loops, distinct from Windows' callee-saved XMM prologue. This is evidence of load/store and register pressure for this specific compilation. It is **not** evidence that the stack goes to DRAM, that every other compiler spills the same way, that prefetch is missing, or that widening ISA dispatch fixes it. A lower spill count alone is not a selection criterion.

## Local llama.cpp comparison

Inspected local llama.cpp **3c7ab9acc**, relative paths below. `ggml/src/ggml-cpu/arch/x86/repack.cpp:178–286` quantizes four activation rows into Q8_0 blocks with four FP16 scales and interleaved groups of eight bytes. `ggml/src/ggml-cpu/repack.cpp:4683–4706` uses this path for complete four-row groups, then converts leftover rows separately. A three-row request on this path is a **remainder**, not a four-row interleaved fast case. Its Q4_0 weight repacker separately forms four-row interleaved blocks (`repack.cpp:3540–3566`).

The useful comparison is matching producer layout to consumer tile and giving remainders their own route. Do not copy the packing format: vkllm keeps FP32 activation scales **and block sums**, transposes eight blocks *within each token row*, and uses different compact Q4/KF4 encodings. Nor should the implementation pad NT=3 to four and assume the extra row is free. No external code was reused.

## Ranked future experiments (none implemented)

| Priority | Candidate and intended workload | Why it could help; rejection conditions |
|---|---|---|
| 1 | **Shorten live ranges inside the repacked Q4 NT=3 kernel.** Start with baseline AVX2 on four-core x86 and isolate one group/subtile change. Evaluate processing fewer output rows or fewer unpacked vectors at once, with the same group and per-output reduction order. | The emitted loop demonstrably uses stack-backed vectors and accumulators. A smaller tile can instead reread weights or activations, increase loop work, or lose reuse. Compare compiler assembly *and* owner-measured inclusive projection and decode wall time per committed token. Keep old paths for NT=1/2/4, other ISAs and modes unless separately validated. |
| 2 | **Pack each activation directly into vkllm's group order** for full 256-column groups only if pack time is material. Start with the existing row layout rather than a second inter-row ABI. | Avoid some intermediate stores/reloads or shuffles in the eight-block staging step. Do not assume the entire source-level temporary reaches memory. Keep the same rounding, zero-block behavior, FP32 scales, block sums, lane order and tails. Compare isolated pack-stage impact and overall prompt/verify time; reject extra scratch or slower ordinary decode without net benefit. |
| 3 | **Evaluate bounded block-aware prefetch versus the current full-span hint** only when memory or front-end stalls are credible. Keep scheduling fixed for that comparison. | [mm_task](../src/model.c#L217) prefetches at `(r+1)*row_bytes` across `4*row_bytes`; [prefetch_lines](../src/kernels.h#L35) emits one hint per 64 B. For repack, `row_bytes` is a quarter of one full four-row block's footprint, not its next block boundary: most hinted bytes are within the current block. Extra instructions/cache pressure may hurt; hardware prefetch may already suffice. No fixed distance across x86 SKUs, NUMA or workload sizes. If proposed, bound hints to the allocated repack region and retain the existing fallback. |

**Owner evidence gate.** Start with matched production binaries, model revision, sampler/seed, power mode, cache warmth, threads and prompt. Record actual widths, drafted/accepted **and committed** tokens; distinguish prompt, ordinary decode and verification, and profile overhead. Compare the candidate and unchanged fallback at NT=1/2/3/4, longer prefill, output-row tails, unaligned input/strides and group-boundary columns, repack off, and Q4/Q8/KF4. Compare logits/greedy continuations, accepted prefix and tails. Use warm paired repeats and sustained runs; check on VNNI and ARM64/portable fallback before making any universal default. Logical cell sizes and observed compiler stack instructions are not bandwidth measurements. No owner checks have been run by this task.
