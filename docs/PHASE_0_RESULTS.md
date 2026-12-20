# Phase 0 migration results

**Scope** · The [direct dependency inventory](MODULES.md#dependency-audit) is empty. The allowed dependencies are unchanged. This is a compatibility refactor. The engine name, command line, package format and performance defaults remain unchanged. Starting Phase 2 requires the owner's separate decision.

## Laptop comparison before the Vulkan repair

All 72 processes in the main comparison completed and produced **one output hash per model** across both modes and all three builds. Auto's diagnostic Q4 probe passed on Intel UHD 620, reported lower speed than CPU and selected **CPU generation**. The Auto rows therefore measure selection and CPU execution.

Medians below compare merged `f0f35ed` → candidate. The earlier `b6d2ec4` column gives decode speed before the tensor changes. Rates are tokens/s. First answer is the engine’s time to visible text. Process time includes startup, discovery when enabled, and shutdown.

| Model | Mode | Earlier decode | Decode | Prefill | First answer ms | Process ms | Timed per build |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.8B | CPU | 17.9 | 18.1 → 18 | 79.4 → 74 | 341 → 367 | 2343 → 2384 | 3 |
| 0.8B | Auto | 18.1 | 18.1 → 17.9 | 78.6 → 76.8 | 345 → 353 | 2726 → 2752 | 3 |
| 4B | CPU | 6.2 | 6.2 → 5.9 | 20.2 → 20.2 | 1335 → 1341 | 7149 → 7356 | 3 |
| 4B | Auto | 6.2 | 6 → 6 | 19.5 → 17.4 | 1389 → 1552 | 7871 → 8061 | 3 |
| 35B | CPU | 4.7 | 4.6 → 4.5 | 9.5 → 8.8 | 3992 → 4342 | 13592 → 14118 | 3 |
| 35B | Auto | 6.2 | 5.9 → 5.4 | 11.5 → 11.4 | 3296 → 3346 | 10898 → 11547 | 3 |

- 4B Auto had equal median decode but the first answer took 163 ms longer. The 35B CPU median first answer took 350 ms longer.
- 35B Auto decode changed from 5.9 to 5.4 tokens/s. Timed rounds were 5.6, 5.9, 6.7 versus 4.5, 5.4, 6.7. Both ended at 6.7. Cache state and clocks were uncontrolled. This small sample cannot establish the cause. The CPU mode used direct Engram reads and Auto used the OS cache.
- The 4B and 35B CPU diagnostic processes reached approximately 2,541 and 9,204 MiB peak working set respectively in both the merged build and candidate. These are single OS observations, excluding any separate helper. Mapped file size, private commit and GPU allocations are different quantities.
- A separate 48-token 4B CPU repeat matched all ten outputs. Across four timed pairs the original ranged from 4.3 to 6.4 tokens/s and the candidate from 4.6 to 6.5. Medians were 4.70 and 5.55. The direction reversed from the shorter run. No reliable speedup or sustained performance conclusion follows.

## What broke on integrated graphics

The original forced Vulkan comparison (four layers, 16 output tokens requested) exited with Windows `0xC0000005` on **both** `f0f35ed` and the first candidate for 4B and 35B. No token rate exists for those runs. A debug capture of the 4B benchmark stopped in `memmove` from `upload` during `gpu_upload`, before generation.

A shared physical memory pool can still contain allocations that the CPU cannot write directly. The uploader had skipped staging on integrated devices. An unmapped destination then selected a copy through a missing staging buffer. The [uploader](../src/gpu_vk.c) now checks every destination range, uses only a coherent direct mapping or a checked transfer buffer and processes copies in chunks with the actual buffer capacity. Upload failure returns to the existing admission and fallback logic. Explicit device requirements still fail closed.

The first repair used 64 KiB of staging on this laptop. A subsequent review also restricted direct writes to coherent mappings and handled failed matrix scratch allocations. No change to Auto's recommendation or to GPU kernel eligibility.

## Final build on Intel UHD 620

The CPU control is the merged build. The candidate forced the last four layers onto Vulkan with the head and routed experts on CPU. Auto used CPU on both. These are **single timed observations** after separate diagnostics, 32 output tokens. The forced comparison measures two different placements. It cannot measure the speed of a Vulkan path that previously crashed.

| Model | CPU tok/s | Hybrid tok/s | First answer ms, CPU → hybrid | Auto tok/s, merged → final |
|---|---:|---:|---:|---:|
| 0.8B | 19.3 | 16.6 | 400 → 621 | 19.3 → 19 |
| 4B | 6.5 | 5 | 1400 → 2662 | 6.3 → 6.6 |
| 35B | 6.6 | 5.3 | 3114 → 3935 | 6.2 → 4.9 |

Each forced Vulkan diagnostic showed 33 layer calls, a 65,536-byte staging peak and zero live staging bytes after load. No device loss or uncertain completion was reported. The initial fix and final build each completed 24 runs with matching output per model. The last 35B Auto pair fell from 6.2 to 4.9 tokens/s while the preceding repair ran at 6.3 against 6.4. Treat this variability as an open performance question. On this workload, keep Auto on CPU. Full GPU placement and other devices remain unverified.

## What the runs covered

Windows x64, Core i5-8350U (4 cores, 8 logical), 39.84 GiB visible RAM, Intel UHD 620 driver 31.0.101.2145. MinGW GCC 16.2.0, C11, O3, AVX2/FMA/F16C, static link. The initial candidate used [source](../src) tree `48ac0830`, the first Vulkan repair `e85a4fb1`, and the final build `8e5f3463`. Only `gpu_vk.c` changed between these source trees. The CPU-only build excludes it. The original CPU and final Vulkan executable SHA-256 prefixes are `61C558806942` and `BA20A7EE0414`.

| Model | Reported weights | Prompt tokens | File SHA-256 prefix | 32-token output SHA-256 prefix |
|---|---|---:|---|---|
| Qwen3.5 0.8B | Q8 | 27 | 832944C4CAD0 | D040914BAB32 |
| Qwen3.5 4B Heretic | Q4 | 27 | 388F240101AF | B26CD42CE0A6 |
| Qwen4 35B Heretic | Q4 experts, dense and Engram | 38 | 9EA5FD161C38 | F688A4CEE66F |

One request per fresh process. Four threads, 4,096 context, F16 KV, greedy, seed 42, effort off, MTP and fast scoring off. No user INI or saved history. One diagnostic run per build and mode was excluded from timing. Timed runs rotated build order. The prompt was “Explain how computer memory works. Give three numbered examples in plain English.”

**Evidence still needed.** One fixed prompt does not validate long contexts, sampling, prefix restoration, rollback, other graphics drivers or accuracy. Before retiring reference builds, compare [shared projections](PROJECTION_CONTRACT.md#owner-comparison), native text sessions, worker cancellation and speech/video outputs on their original fixtures. Verify discrete GPU placement, Liquid replay and failed-request recovery separately. See the [validation matrix](PHASE_1_VALIDATION.md). No release or broader support claim follows from this sample.

## Reproduce on Windows

Use PowerShell from the checkout. Supply separate build directories for the three revisions. Each needs `vkllm-cpu.exe` and `vkllm-vulkan.exe` from the same compiler and flags. The optional earlier arm covers the original architecture baseline. Substitute local model paths if needed.

```powershell
$pair = @{
    Reference = '.\build\phase-zero-f0f35ed\build\baseline'
    Candidate = '.\build\phase-zero-final'
    Model4    = '.\qwen3.5-4b-heretic.q4pc'
    Revision  = "src=$(git rev-parse HEAD:src)"
}
$large = '.\qwen4-35b-a38-heretic.q4pc'
.\scripts\phase0-compare.ps1 @pair -Model35 $large -Small .\qwen3.5-0.8b.q4pc -Earlier .\build\phase-zero-b6d2ec4\build\baseline
.\scripts\phase0-compare.ps1 @pair -CpuOnly -Rounds 4 -Tokens 48
.\scripts\phase0-compare.ps1 @pair -Small .\qwen3.5-0.8b.q4pc -Model35 $large -VulkanLayers 4 -CpuControl -IncludeAuto -Rounds 1 -Tokens 32
```

The last command uses the reference CPU for the pinned comparison, then compares both builds with Auto. The old forced Vulkan route crashed on this driver. Avoid forcing it on the original build. Use the source revision that actually built the candidate. Each command writes a separate JSONL file under `bench/reports/`. Keep the files private until reviewed for local paths and machine information. A complete run ends with an `end` record. Exit 2 marks a group for review. Inspect all exit codes, hashes, device placement and the original logs before interpreting the medians. A timeout or uncertain device completion stops collection. Resolve the fault before restarting the affected command.
