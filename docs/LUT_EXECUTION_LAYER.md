# Hardware-Adaptive, Model-Specialized LUT Execution Layer

> **Status:** Implemented and verified (`Phases L0–L5` + `Wave M11.1`).
> **`--lut auto` is now the default** (kill-switch `--lut off` / `VKLLM_LUT=0`): roofline-calibrated LUT kernels activate automatically on non-uniform (`WT_KF4`, `WT_IQ4NL`), sub-4-bit (`WT_Q3`, `WT_Q2A`), and ternary (`WT_TQ2`) weights while leaving uniform `WT_Q4`/`WT_Q8`/`Q4_K` on existing `dp4a`/VNNI/SDOT paths with `0` extra VRAM and exact `RM_SCRATCH` reconciliation.

---

## 1. Purpose, Scope, and Non-Goals

### 1.1 Purpose
This document specifies a native **C23 + SIMD + Vulkan** hardware-adaptive, model-specialized Lookup-Table (LUT) execution layer for `vkllm`. It is conceptually inspired by **Neuron.ttf**'s demonstration that static neural-network weights can be compiled offline into compact lookup tables, while **explicitly rejecting** any font, OpenType, HarfBuzz, or text-shaping runtime.

The layer targets low-bit ($B \le 4$, non-uniform, asymmetric, and ternary/1.58-bit) matrix-vector and small-batch matrix-matrix operations across the full hardware spectrum `vkllm` serves:
- x86-64 laptops with integrated GPUs (e.g., Intel `i5-8350U` + UHD 620, AVX2, dual-channel DDR4),
- ARM64 laptops and workstations (Apple Silicon, Snapdragon X, NEON / `SDOT` / SVE2),
- Hybrid desktop/workstation PCs (e.g., `i9-14900KF` + RTX 4060 8 GB running partial CPU/GPU MoE offload),
- Multi-socket server CPUs (EPYC / Xeon with AVX-512BW/VBMI/VNNI) and discrete Vulkan GPUs (RTX, RDNA 3/4, Intel Arc).

### 1.2 Scope & Architectural Guardrails
Every component adheres to existing repository rules (`AGENTS.md`, `tools/architecture.json`, `docs/ENGINEERING_PLAN.md`):
1. **Phase 0 boundaries:** Zero violations of `tools/architecture.json` (`legacy_includes: {}`); new code sits in its owning module (`core`, `formats`, `operations`, `backends/cpu`, `backends/vulkan`, `auto`, `runtime`).
2. **Phase 2 hold:** Default execution paths and Smart Auto performance defaults remain **unchanged** until owner-run benchmarks validate each milestone. All LUT execution paths ship opt-in behind `--lut` / `VKLLM_LUT`.
3. **Higher-precision preservation (no silent requantization):** The LUT compiler is a **lossless layout and bit-plane transform** of stored weights. It never silently requantizes `WT_F32`, `WT_F16`, `WT_Q8`, `WT_Q8A64`, `WT_Q4`, `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A`, or ternary weights to lower bit-widths.
4. **Immutable source checkpoints:** `.vklm` and `.gguf` model files are never modified on disk. Optional compiled caches live exclusively as verifiable read-only sidecars in `rp_local_cache_dir`.
5. **Runtime feature preservation:** Existing **MTP / DFlash**, **SoloSpec + LiteTree**, **AutoCopy**, **KV cache** (`KV_F16`/`KV_Q8`/`KV_Q4`), **DeltaNet / Mamba recurrent state**, **Smart Auto**, and **`RM_SCRATCH` / `--memory-report` / `GPU_MEMORY`** accounting remain intact and composable.

### 1.3 Explicit Non-Goals
- **No font/OpenType runtime:** Zero dependency on FreeType, HarfBuzz, GSUB/GPOS, or `.ttf` containers.
- **No replacement of tensor cores or VNNI/SDOT where they already win:** Uniform `B >= 4` prefill (`T >= 16`) stays on `VK_KHR_cooperative_matrix` (`mm_coopw.comp` / `nl_coop.comp`), and uniform `WT_RP_Q8` / `WT_RP_Q4` CPU paths keep `AVX-VNNI` (`vpdpbusd`) and ARM `SDOT` (`vdotq_s32`) where roofline-superior.
- **No JIT code generation in cache files:** `.vklut` sidecars are strictly bounded data tables with zero executable code.
- **No silent quality degradation:** Any activation-LUT approximation must carry an explicit mathematical error bound and a bit-exact or FP32 reference check via `projection_f32_compare` (`src/tensor_projection.h:35`).

---

## 2. Code-Grounded Inventory & Gap Analysis (No Duplication)

### 2.1 Existing `vkllm` Capabilities to Reuse (Never Duplicate)

| Existing Capability | Verified Code Location | Current Semantics | Reuse Policy in LUT Layer |
|---|---|---|---|
| **Pre-transposed 4-row tiles (`WT_RP_*`)** | `src/core/public/weight_layout.h:45-115` (`WT_RP_Q8=40`, `WT_RP_Q4=41`, `WT_RP_KF4=42`, `weight_repack_tile`, `weight_unrepack_row`) | Packs 4 contiguous rows (`rows % 4 == 0`, `cols % 256 == 0`) into one contiguous pointer stream with zero cache-set aliasing. | Keep for `Q8`/`Q4`/`KF4` VNNI paths; mirror its 4-row cell geometry and exact invertibility for bit-plane LUT tiles. |
| **Package identity & model SHA-256** | `src/package_identity.c:8-197`, `src/model_hash.h:7` (`model_sha256`) | Identifies `.vklm`, `.gguf`, `VKTXT001`, and hashes immutable `MappedFile` contents with cancellation support. | Reuse `model_sha256` directly as the primary cache key for `.vklut` sidecars. |
| **Local sidecar cache & `VKRPK001` mmap pattern** | `src/model.c:487-511` (`rp_local_cache_dir`), `src/model.c:645-665` (`RP_CACHE_MAGIC "VKRPK001"`, `RpCacheHdr`, `RpCacheEnt`), `src/model.c:834` (`rp_bind_mapped`), `src/model.c:917-919` (`repack_journal.bin`), `src/gpu_vk.c:3368` (`ec_moe_<fp>.bin` / `ec_nl_<fp>.bin`) | Stores platform-local caches (`VKLLM_CACHE_DIR`, `LOCALAPPDATA\vkllm\cache`, `XDG_CACHE_HOME/vkllm`), validates headers/bounds, and `mmap`s read-only with 0 private RAM. | Reuse `rp_local_cache_dir` and journal/mmap lifecycle for `.vklut` (`VKLUT001`); upgrade 64-bit FNV-1a to SHA-256 + per-tensor CRC32C. |
| **Shared projection contract** | `src/tensor_projection.h:1-43` (`ProjectionWeights`, `Projection`, `ProjectionStatus`, `projection_bind`, `projection_f32_bytes`, `projection_f32_result`, `projection_f32_compare`) | Common checked shape, finite-value, cancellation, and reference-comparison contract for dense projections. | Use `projection_f32_compare` and `ProjectionStatus` semantics for all LUT kernel verification and fallback tests. |
| **Memory accounting & scratch budgets** | `src/model.c:8714,9450,10236-10523` (`RM_SCRATCH`, `rm_aligned`), `src/gpu_vk.c:11367` (`GPU_MEMORY` stderr ledger), `--memory-report` | Accounts every host scratch allocation (`m->qa`, `m->qad`, `m->sk_idx`, etc.) and Vulkan heap reservation/peak. | Allocate all activation LUT scratch buffers exclusively through `rm_aligned(m, RM_SCRATCH, ...)` so `--memory-report` reconciles cleanly. |
| **Smart Auto & analytical forecast** | `src/auto_candidates.c:55`, `src/auto_rank.c`, `src/forecast_model.c:249` (`fc_forecast_model`) | Ranks execution candidates by device roofline, memory budget, and measured bandwidth/compute. | Extend `auto_candidates.c` / `auto_rank.c` with LUT kernel cost terms instead of introducing a separate planner. |
| **Vulkan INT8 DP4A decode** | `src/shaders/mm_dp4a.comp:1-100`, `src/gpu_vk.c:3883-3966` (`dp4a_active`, `dp4a_mat_ok`) | `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`), 4×32-lane subgroups, supports `WT_Q8`, `WT_Q4`, `WT_IQ4NL`, `WT_KF4` for `nt = 1..8` dense and `nt = 1` cached MoE. | Preserve for uniform `WT_Q8` / `WT_Q4` on DP4A-capable GPUs; target `lut_gemv32.comp` at `WT_Q3`, `WT_Q2A`, `WT_IQ4NL`/`WT_KF4` codebook lookups, ternary, and weak-DP4A iGPUs. |
| **Vulkan tensor-core prefill & shared LUT** | `src/shaders/mm_coopw.comp:1-90`, `src/shaders/nl_coop.comp:25,110-168` (`shared float slut[256]`), `src/gpu_vk.c:1534,3957` (`coop_min = 16`) | 16×16×16 FP16→FP32 cooperative-matrix prefill (`T >= 16`) across `Q8`/`Q4`/`IQ4NL`/`KF4`/GGUF `Q4_K`/`Q6_K`, plus Nemotron Lightning FP8/NVFP4 `slut[256]`. | Keep for `T >= 16`; apply FLUTE bank-conflict-free replicated shared LUTs to `T <= 8` decode and non-uniform/sub-4-bit types. |
| **Weight-side nibble LUT & input skipping** | `src/kernels_x86.c:276-295` (`unpack_iq4nl`, `unpack_kf4`), `src/kernels_x86.c:958` (`cols_accum_q4`), `src/model.c:10260-10273` (`m->skip`) | `_mm256_shuffle_epi8` weight-side nibble unpack and sparse column accumulation (`cols_accum_q4`). | Reuse SIMD table idioms and keep `m->skip` / `cols_accum_q4` independent and unaffected. |

### 2.2 Verified Empirical Gaps (`G1`–`G4`)

| Gap ID | Verified Empirical Evidence | Root Cause in Current Code | How LUT Execution Resolves It |
|---|---|---|---|
| **`G1`: Sub-4-bit CPU MoE unpack compute wall** | `docs/FULL_GUIDE.md:1996-1998`: On Qwen4-35B-A3B (RTX 4060 8 GB + `i9-14900KF`), shrinking routed experts from **Q4** (`32.7 GB`, 1,316 VRAM cache slots) to **q3** (`28.7 GB`, 1,677 slots, PPL +3.2%) and **iq2_mix** (`26.8 GB`, 2,068 slots, PPL +9.2%) **reduced** decode speed from **34.0 → 31.9 → 31.6 tok/s** despite 27%–57% more hot VRAM slots and 22%–44% smaller CPU weight transfers. | Cold MoE experts run on CPU via `kq_dot_asym4` (`src/kernels.c:303-304`, `src/kernels_x86_dot.h:258-297`), which calls `group_q3` / `group_q2` (`src/kernels_x86.c:347-368`) on every 8-block group to bit-shift, mask, and expand weights into `int8` before multiplying via `gsum_u`. Unpack ALU latency dominates over DDR5 bandwidth. | Hoisted `g = 4` activation-LUT `vpshufb` (`L0`/`L1`/`L2`) consumes packed 4-bit bit-plane nibbles directly with **zero bit-unpacking**, executing 1 table lookup + 1 add per 4 weights and reusing a 16.5 KB L1D-resident LUT across all $K = 8$ experts. |
| **`G2`: Missing ARM64 SIMD kernels for sub-4-bit & non-uniform types** | `src/kernels.c:269-271`, `src/kernels_arm.c:111-177`: ARM64 `kq_dot_quant` / `kq_dot_quant4` only vectorizes `WT_Q8` (`SDOT` fast path only for `nt == 1 && mode == 0`), `WT_Q4`, and `WT_Q2`. **`WT_Q3`, `WT_Q2A`, `WT_IQ4NL`, and `WT_KF4` fall back to scalar C loops** (`dot_asym_ref`, `dot_iq4nl_ref`, `dot_kf4_ref` in `src/kernels.c:74-134`). | No NEON `vtbl1q_u8` / `vqtbl1q_u8` unpack or LUT matvec path exists in `src/kernels_arm.c`. | `L0` adds NEON `vqtbl1q_u8` lookup kernels for `WT_IQ4NL`/`WT_KF4` (weight-side LUT) and `WT_Q3`/`WT_Q2A` (activation-side `g = 4` LUT), eliminating the scalar C bottleneck on Apple Silicon and Snapdragon X. |
| **`G3`: CPU `int8` activation rounding drift on sensitive projections** | (1) `docs/PHASE_1_VALIDATION.md:98-140`: On Qwen4-35B-A3B layer 0 slot 3, CPU Q4 hyper-connection down/up projections showed relative L2 **`1.031875e-3`** and **`5.166492e-3`** against full-precision inputs (vs `7.20e-8` / `4.48e-8` against Q8-rounded inputs), yielding `1.355799e-2` mixed-input error (vs `8.58e-5` Vulkan / `1.12e-7` Vulkan coop-off) and flipping the 8th routed expert (`150` vs `116`, margin `3.54e-4`).<br>(2) `docs/FULL_GUIDE.md:1331-1332`: On Gemma 4 E2B `q8`, CPU `int8` activation rounding causes **KL 0.006–0.028** vs GPU **KL 0.001–0.009** (`--dense f32` is exact `KL 0.00000`). | CPU quantized projections quantize activations to `int8` ($\pm 127$, ~7-bit precision) in `quantize_row_q8` (`src/kernels_x86.c:101`) prior to `maddubs` / `vpdpbusd` / `SDOT`. | The `int16` activation-LUT path quantizes pre-summed `g = 4` entries to signed `[-4095, +4095]` (12-bit effective precision, **32× finer step size** than `int8`, rel L2 `< 2e-4`), and an optional FP16/FP32 LUT path matches full-input FP32 to `<= 1e-6` without sacrificing LUT throughput on low-bit weights. |
| **`G4`: No native ternary / 1.58-bit format & weak GPU non-uniform/iGPU decode** | (1) `src/core/public/weight_layout.h:10` has no ternary wire type (`TQ1_0`, `TQ2_0`, `I2_S`).<br>(2) `src/shaders/mm_dp4a.comp:27-44` unpacks `WT_IQ4NL`/`WT_KF4` via scalar bit-shifts into `IQ4W`/`KF4W` per nibble, does not support `WT_Q3`/`WT_Q2A`, and `nl_coop.comp:25,165-168` uses a single un-replicated `shared float slut[256]` vulnerable to bank conflicts on random index gathers.<br>(3) Older Intel iGPUs (UHD 620) lack `VK_KHR_cooperative_matrix` and have limited ALU throughput for bit-unpacking `WT_Q2A`/`WT_Q3`. | Absence of ternary weight descriptors/kernels (`TL1`/`TL2`/`I2_S`) and absence of a bank-conflict-free FLUTE-style shared-memory LUT Vulkan decode shader (`T <= 8`). | `L3` adds lossless ternary (`WT_TQ2` / `I2_S` with `TL1`/`TL2` LUTs); `L4` adds `lut_gemv32.comp` with bank-conflict-free replicated `f16vec2` codebook LUTs, non-straddling 3-bit tiles, and opt-in `LUT-GEMM` `g = 4` iGPU decode. |

---

## 3. Literature & License Audit Matrix

Every algorithmic technique adopted in this design is audited for provenance, license compatibility, hardware mechanism, and bottlenecks. All `vkllm` implementations are written **clean-room in C23 and GLSL** with zero copied third-party source files.

| Reference System | Source / Publication | License & Reuse Policy | Core Algorithm & Layout | Precision Model | Target Hardware Instructions | Known Bottlenecks / Failure Modes | Clean-Room Adoption in `vkllm` |
|---|---|---|---|---|---|---|---|
| **Neuron.ttf** | `M4cs/Neuron.ttf` (2025) | **Owner-confirmed free to use** (may be placed under `src/third_party/` if an offline reference utility is ever needed); `vkllm` runtime itself stays clean-room native C23/SIMD/Vulkan with zero font runtime | Offline compilation of static neural weights into fixed lookup tables evaluated without conventional FMA loops (demonstrated via OpenType GSUB/GPOS). | Exact discrete table lookup (tiny fixed toy networks). | Text shaping engine (unsuitable for LLM bandwidth/cache hierarchy). | Massive combinatorial table blowup for LLM hidden dims; font engine overhead orders of magnitude slower than SIMD. | **Offline compiler inspiration:** model-specialized table compilation keyed to checkpoint identity; native C23/SIMD/Vulkan runtime. |
| **T-MAC** | `microsoft/T-MAC` (EuroSys 2025, arXiv:2407.00088) | **MIT** — algorithms freely implementable clean-room | Bit-serial **bit-plane decomposition** of $B$-bit weights ($B \in \{1,2,3,4\}$); groups $g = 4$ weights per bit-plane into 4-bit indices into an online-built 16-entry activation subset-sum LUT; mirror-centered $\{-1,+1\}$. | `int8` or `int16` LUT entries (per-group or per-block scaling); exact FP16/FP32 LUT option. | x86 `vpshufb` (`_mm256_shuffle_epi8`), AVX-512 `vpermb`/`vpshufb`, ARM `vtbl1q_u8` / `vqtbl1q_u8`. | Loses to `vpdpbusd`/`SDOT` once $B \ge 4$ uniform or batch $T \ge 8$ because LUT cost scales linearly with $B$ and $T$ (activation LUT rebuilt per token). | **Primary CPU algorithm** for `WT_Q2A` ($B=2$), `WT_Q3` ($B=3$), and low-batch MoE cold experts (`L0`–`L2`), upgraded with overflow-proof `int16` block-32 LUTs. |
| **LUT-GEMM** | `naver-aics/lut-gemm` (ICLR 2024 / arXiv:2206.09557) | **Apache-2.0** — algorithms freely implementable clean-room | **BCQ** (Binary-Coding Quantization) generalized to uniform/asymmetric weights: $w = \sum_b \alpha_b c_b + z$, $c_b \in \{-1, +1\}$; GPU threads cooperatively build 16-entry $g=4$ activation LUTs in shared memory / registers and sum via indexed loads. | FP16 / FP32 activation LUT entries (algebraically exact for stored weights). | GPU shared memory (`LD.S` / SLM) + FP16/FP32 FMA; eliminates dequant shift/mask chains. | At $T \ge 8$–$16$, GPU becomes compute-bound and Tensor Cores (`VK_KHR_cooperative_matrix`) outperform scalar LUT accumulation. | **Experimental GPU iGPU decode (`L4`):** opt-in `g = 4` SLM LUT path for low-ALU iGPUs (UHD 620) at $T \le 4$; strictly benchmark-gated. |
| **FLUTE** | `HanGuo97/flute` (EMNLP 2024 Findings, arXiv:2407.10960) | **Apache-2.0** — algorithms freely implementable clean-room | **Weight-side codebook LUT** for arbitrary non-uniform $B \in \{2,3,4\}$-bit quantization on GPUs: packs weights offline into **non-straddling** 32-bit words, vectorizes lookups (`f16vec2` paired 256-entry table for 4-bit), and **replicates the LUT across shared-memory banks** to eliminate bank conflicts. | Exact FP16 codebook lookup + FP32 accumulation (matches dequantized FP16/FP32 weights). | Vulkan `shared` memory (`f16vec2` / `uint32` bank-stride replication), warp-level `subgroupAdd`, optional tensor-core feeding. | Shared memory capacity bounds replication factor for $B > 4$ (table size $2^B$); at high $T$, register pressure must be tuned carefully. | **Primary Vulkan `T <= 8` decode design (`L4`):** `lut_gemv32.comp` for `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A`, and ternary weights. |
| **bitnet.cpp** | `microsoft/BitNet` (ACL 2025, arXiv:2502.11880) | **MIT** — algorithms freely implementable clean-room | Ternary $\{-1, 0, +1\}$ kernels: **`TL1`** packs 2 ternary weights into 4 bits ($3^2=9 \le 16$ LUT entries, 2.0 bpw); **`TL2`** packs 3 ternary weights into 5 bits (4-bit mirrored index for 14 canonical states + 1 sign bit, 1.67 bpw); **`I2_S`** packs 2-bit weights for VNNI/SDOT prefill. | Lossless ternary representation; `int16` LUT accumulation (`TL1`/`TL2`) or `int8` VNNI (`I2_S`). | x86 `vpshufb` + `vpsignw` (`TL2`), ARM `vtbl1q_u8` (`TL1`), `vpdpbusd`/`SDOT` (`I2_S`). | `TL1`/`TL2` require specialized ternary-trained weights (1.58-bit checkpoints); `TL2` sign-bit application adds ALU overhead on ARM without `vpsignw`, making `TL1` preferred on ARM and `TL2` preferred on x86. | **Native ternary execution (`L3`):** lossless `WT_TQ2` / `I2_S` import + `TL1` (ARM) / `TL2` (x86) decode + `I2_S` VNNI/SDOT prefill for $T \ge 8$. |

---

## 4. Architecture

```mermaid
flowchart TD
    SRC["Immutable Checkpoint (.vklm / .gguf)"] --> ID["package_identity + model_sha256"]
    ID --> CACHE{"Optional .vklut Cache (VKLUT001) in rp_local_cache_dir?"}
    CACHE -- "Hit & SHA-256/CRC valid" --> MMAP["Read-Only mmap (0 private RAM)"]
    CACHE -- "Miss / Stale / Disabled" --> RT{"L0 On-the-Fly Kernel OR Offline Compiler"}
    RT -- "L0 (no cache needed)" --> INLINE["Direct Row/Group LUT Kernel"]
    RT -- "L1+ (--lut-compile)" --> BUILD["Offline Bit-Plane / Non-Straddling Compiler"]
    BUILD --> MMAP
    MMAP --> PLAN["Adaptive Roofline Planner (auto_candidates / auto_rank)"]
    INLINE --> PLAN
    PLAN -- "CPU B<=3 / ARM non-uniform / Ternary" --> HOIST["Shared-Activation LUT Builder (16.5 KB in L1D, RM_SCRATCH)"]
    HOIST --> CPUK["AVX2 vpshufb / AVX-512 vpermb / NEON vqtbl1q_u8 / Ref C23"]
    PLAN -- "CPU Uniform B>=4 or Prefill T>=8" --> VNNI["Existing WT_RP_* AVX-VNNI / ARM SDOT"]
    PLAN -- "Vulkan T<=8 Non-Uniform / Sub-4-bit / iGPU" --> VKLUT["lut_gemv32.comp (FLUTE Replicated SMEM / LUT-GEMM)"]
    PLAN -- "Vulkan T>=16 Prefill or Uniform DP4A" --> VKEX["Existing mm_coopw.comp / nl_coop.comp / mm_dp4a.comp"]
```

### 4.1 Offline Model Compiler & `.vklut` (`VKLUT001`) Optional Compiled Cache

Modeled directly on `vkllm`'s existing `VKRPK001` repack cache (`src/model.c:645-665, 785-945`) and persistent hot-expert sidecars (`ec_moe_<fp>.bin`, `src/gpu_vk.c:3368`), `.vklut` is a **strictly optional, read-only, data-only** compiled weight-layout sidecar stored inside `rp_local_cache_dir` (`src/model.c:487`).

#### Cache Key & Path
Each sidecar filename is derived from the full key tuple:
$$\text{key} = \text{SHA-256}(\texttt{package\_sha256} \,\|\, \texttt{quant\_sig} \,\|\, \texttt{isa\_tag} \,\|\, \texttt{compiler\_ver})$$
- `package_sha256`: 32-byte digest from `model_sha256` (`src/model_hash.h:7`) over the immutable source `.vklm` or `.gguf` mapping.
- `quant_sig`: canonical hash of `(tensor_index, wire_type, rows, cols)` across compiled tensors.
- `isa_tag`: target layout family (`LUT_ISA_CPU_BP4_X86`, `LUT_ISA_CPU_BP4_ARM`, `LUT_ISA_CPU_TL1`, `LUT_ISA_CPU_TL2`, `LUT_ISA_VK_FLUTE32`).
- `compiler_ver`: monotonic `uint32_t` layout version (`1`).

#### Binary Container Layout (`VKLUT001`)
```c
#define VKLUT_MAGIC   "VKLUT001"
#define VKLUT_VERSION 1u
/* Bounded validation ceiling matching src/model.c:9543 */
#define VKLUT_MAX_TENSORS DP_MAX_TENSORS /* 8192 */

typedef struct {
    char     magic[8];          /* "VKLUT001" */
    uint32_t version;           /* 1 */
    uint32_t compiler_ver;      /* layout compiler version */
    uint32_t isa_tag;           /* LutIsaTag */
    uint32_t n_entries;         /* 1 .. VKLUT_MAX_TENSORS */
    uint8_t  package_sha256[32];/* model_sha256() of immutable source file */
    uint8_t  header_sha256[32]; /* SHA-256 over header (with this field zeroed) + directory */
    uint64_t src_size;          /* source MappedFile.size */
    uint64_t dir_offset;        /* 64-byte aligned offset of LutCacheEnt[n_entries] */
    uint64_t total_size;        /* exact file byte length */
    uint64_t reserved[2];
} LutCacheHdr;

typedef struct {
    uint64_t src_off;           /* byte offset of source tensor in source MappedFile */
    uint64_t lut_off;           /* 64-byte aligned offset in .vklut payload */
    uint64_t nbytes;            /* exact payload byte length */
    int64_t  rows;              /* original rows */
    int64_t  cols;              /* original cols */
    uint32_t src_type;          /* original WT_* wire type */
    uint32_t lut_kind;          /* LutLayoutKind (BP4_Q2A, BP4_Q3, TL1, TL2, FLUTE_Q3, ...) */
    uint32_t payload_crc32c;    /* Castagnoli CRC32C of [lut_off, lut_off + nbytes) */
    uint32_t flags;             /* e.g. LUT_F_ZERO_BITMAP */
} LutCacheEnt;
```

#### Safety, Atomicity, and Fallback Invariants
1. **Strictly data-only:** Zero machine code, zero function pointers, zero dynamic symbols. Every `.vklut` file is mapped read-only (`PROT_READ` / `PAGE_READONLY`, zero private RSS).
2. **Bounded validation on open:** Reject and fall back immediately if `file_size < sizeof(LutCacheHdr)`, `magic != "VKLUT001"`, `n_entries == 0 || n_entries > VKLUT_MAX_TENSORS`, `total_size != file_size`, `dir_offset` is misaligned or overlaps payload, any `lut_off` is not 64-byte aligned or overflows `dir_offset`, `header_sha256` mismatches, or `package_sha256` mismatches the open model.
3. **Per-tensor CRC verification:** Before binding a tensor slice, verify `payload_crc32c` (fast hardware CRC32C or first-bind check, cached in memory for the session) so silent disk corruption cannot produce garbage logits.
4. **Atomic write & journaled eviction:** Write to `<key>.vklut.tmp`, `fsync`, atomic rename, and record in a bounded journal (mirroring `repack_journal.bin`, `src/model.c:917`) with a configurable cache cap (default 16 GiB, LRU eviction). A failed write never corrupts a prior valid cache.
5. **Automatic fallback:** If `--lut off`, `VKLLM_LUT=0`, cache missing, read-only cache dir, or validation fails, `vkllm` logs one concise stderr diagnostic and executes the existing baseline kernel transparently.

---

### 4.2 Activation-Dependent Subset-Sum LUT MatVec (`g = 4`) & Ternary (`TL1`/`TL2`)

#### 4.2.1 Centered `{-1, +1}` Bit-Plane Algebraic Reformulation
Consider any uniform or asymmetric $B$-bit quantized block of `QBLOCK = 32` weights (`WT_Q2A`: $B=2$; `WT_Q3`: $B=3$; `WT_Q4`: $B=4$ with $m_b = 8 d_b$):
$$w_j = d_b q_j - m_b, \qquad q_j = \sum_{p=0}^{B-1} 2^p u_{j,p}, \qquad u_{j,p} \in \{0, 1\}$$
where for `WT_Q3` / `WT_Q2A` (`src/core/public/weight_layout.h:25-33`), $d_b = \texttt{dsc} \cdot \texttt{sc8}[b]$ and $m_b = \texttt{dmn} \cdot \texttt{mn8}[b]$.

Substitute centered bipolar bits $c_{j,p} = 2 u_{j,p} - 1 \in \{-1, +1\}$, so $u_{j,p} = \frac{1 + c_{j,p}}{2}$:
$$q_j = \frac{2^B - 1}{2} + \frac{1}{2} \sum_{p=0}^{B-1} 2^p c_{j,p}$$
Expanding the 32-element block dot product $\sum_{j=0}^{31} w_j x_j$:
$$\sum_{j=0}^{31} w_j x_j = \frac{d_b}{2} \sum_{p=0}^{B-1} 2^p \underbrace{\sum_{m=0}^{7} \sum_{i=0}^{3} c_{4m+i, p}\, x_{4m+i}}_{\text{8 lookups of } g=4 \text{ subset sums}} \;+\; \underbrace{\left(\frac{2^B - 1}{2} d_b - m_b\right) \sum_{j=0}^{31} x_j}_{\text{exact affine zero-point correction}}$$

This form yields three decisive properties:
1. **Exactness:** Zero weight alteration; bit-planes $p = 0, \dots, B-1$ are an exact lossless permutation of stored bits.
2. **Mirror symmetry:** Partition each 32-element block into 8 groups of $g = 4$ activations $(x_{4m}, x_{4m+1}, x_{4m+2}, x_{4m+3})$. For 4-bit pattern $k = (u_3 u_2 u_1 u_0)_2 \in \{0, \dots, 15\}$:
   $$L_m[k] = \sum_{i=0}^{3} (2 u_i - 1) x_{4m+i} \implies L_m[15 - k] = -L_m[k]$$
   Building all 16 entries requires only **7 additions/subtractions** (compute $a = x_0 + x_1$, $b = x_0 - x_1$, $c = x_2 + x_3$, $d = x_2 - x_3$; form the 8 upper sums $\pm a \pm c, \pm a \pm d, \pm b \pm c, \pm b \pm d$; negate to produce the lower 8).
3. **Zero-point amortization:** The block activation sum $S_b = \sum_{j=0}^{31} x_j$ is computed once during LUT construction (identical in structure to `xd + nb` in `src/kernels_x86.c:105`), removing per-weight zero-point arithmetic from the inner loop.

#### 4.2.2 Split `int16` (`LUT_lo` / `LUT_hi`) Register Layout & Explicit Integer Overflow Proof
Hardware SIMD table instructions (`vpshufb` on AVX2/AVX-512, `vqtbl1q_u8` on ARM NEON) index **16-byte tables** using 4-bit indices (`0..15`). To achieve high numerical fidelity without `int8` rounding drift (`G3`), each 16-entry signed `int16` table $L_m[0..15]$ is split into two 16-byte vectors:
- `LUT_lo[m][0..15]`: low byte `uint8_t(L_m[k] & 0xFF)`
- `LUT_hi[m][0..15]`: high byte `int8_t(L_m[k] >> 8)` (arithmetic right shift / two's-complement high byte; note: in two's complement, $L_m[k] = 256 \cdot \text{signed}(\texttt{LUT\_hi}[m][k]) + \text{unsigned}(\texttt{LUT\_lo}[m][k])$ **identically for all signed `int16_t` values**!).

**Theorem (Overflow-Free Block-32 `int16` Accumulation):**
Let $L^{\text{f32}}_m[k]$ ($m \in \{0,\dots,7\}$, $k \in \{0,\dots,15\}$) be the exact FP32 subset sums for one `QBLOCK = 32` activation block $b$. Define the per-block LUT scale:
$$A_b = \max_{0 \le m < 8,\, 0 \le k < 16} \left|L^{\text{f32}}_m[k]\right|, \qquad s_b = \frac{A_b}{4095.0f}$$
and quantize each LUT entry to signed `int16`:
$$\hat{L}_m[k] = \operatorname{round}\!\left(\frac{L^{\text{f32}}_m[k]}{s_b}\right) \in [-4095, +4095].$$
Then for **every** bit-plane $p \in \{0, \dots, B-1\}$ and **every** weight pattern $(k_0, \dots, k_7) \in \{0,\dots,15\}^8$:
1. **Single-entry bound:** $|\hat{L}_m[k_m]| \le 4095 < 32767$.
2. **8-group block sum bound in `int16_t`:**
   $$\left|\sum_{m=0}^{7} \hat{L}_m[k_m]\right| \le \sum_{m=0}^{7} |\hat{L}_m[k_m]| \le 8 \times 4095 = 32{,}760 < 32{,}767 = \texttt{INT16\_MAX}.$$
   Hence accumulating all 8 groups of a `QBLOCK = 32` block in signed `int16_t` **never overflows and never requires saturating arithmetic**.
3. **Split-byte deferred reassembly bound (optional 8× fewer unpacks):**
   Because $\texttt{LUT\_lo}[m][k] \in [0, 255]$ and $\texttt{LUT\_hi}[m][k] \in [-16, +15]$ (since $4095 = 15 \cdot 256 + 255$ and $-4095 = (-16) \cdot 256 + 1$):
   - Summing 8 unsigned `LUT_lo` bytes in `uint16_t` gives $S_{\text{lo}} \in [0, 8 \times 255 = 2040] \ll 65535$.
   - Summing 8 signed `LUT_hi` bytes in `int16_t` (or directly in signed `int8_t`!) gives $S_{\text{hi}} \in [8 \times (-16) = -128,\; 8 \times 15 = +120] \subseteq [-128, +127]$!
   - **Remarkable consequence:** `S_hi` does not even overflow **signed `int8_t`** across all 8 groups of a 32-element block (`[-128, +120]`)! Recombining once per 32-element block via signed `int16_t sum16 = (int16_t)((S_hi << 8) + (int16_t)S_lo)` yields the **exact** 8-group `int16` dot sum in $[-32760, +32760]$ with only **one reassembly per 32 weights**!
4. **Cross-bit-plane widening to `int32_t`:**
   At each `QBLOCK = 32` boundary, widen each bit-plane's `sum16[p]` to `int32_t` and combine:
   $$\text{blk\_sum}_{32} = \sum_{p=0}^{B-1} (\text{int32\_t})\text{sum16}[p] \ll p$$
   For $B \le 4$, $|\text{blk\_sum}_{32}| \le (2^4 - 1) \times 32760 = 491{,}400 \ll 2^{31}-1$. Finally convert to FP32 and apply `0.5f * d_b * s_b * (float)blk_sum32 + (0.5f * (float)((1 << B) - 1) * d_b - m_b) * S_b`.

#### 4.2.3 Exact Tail Handling (`cols % 32 != 0`)
- Standard `WT_Q3` / `WT_Q2A` rows enforce `cols % 256 == 0` (`src/core/public/weight_layout.h:25`).
- For general projections or future ternary/non-uniform tensors where `cols % 32 != 0` (or `cols % 4 != 0`), the activation LUT builder zero-pads `x[j] = 0.0f` for $j \in [\text{cols}, \lceil \text{cols}/32 \rceil \cdot 32)$ and the weight compiler pads trailing bit-planes with `0` bits (corresponding to $c = -1$, which multiplies `0.0f` to exact `0`). Zero-point block sum $S_b$ only sums $j < \text{cols}$. Thus inner loops never branch on tail elements.

#### 4.2.4 Native Ternary (`TL1` & `TL2`) Formulations
For native 1.58-bit ternary weights $w_j \in \{-1, 0, +1\}$ with per-block or per-tensor scale $d_b$:
- **`TL1` (2 ternary weights → 4-bit nibble, `2.0 bpw`, preferred on ARM NEON):**
  Map $(w_0, w_1) \in \{-1, 0, +1\}^2$ bijectively to index $k = 3(w_0 + 1) + (w_1 + 1) \in \{0, \dots, 8\}$ (stored in a 4-bit nibble; two pairs per byte). Build 9-entry (16-byte padded) split-`int16` LUT $L[k] = w_0 x_0 + w_1 x_1$. Lookup uses a single `vqtbl1q_u8` / `vpshufb` with **zero sign-bit overhead**.
- **`TL2` (3 ternary weights → 5 bits = 4-bit index + 1 sign bit, `1.667 bpw`, preferred on x86 AVX2/AVX-512):**
  Map $(w_0, w_1, w_2) \in \{-1, 0, +1\}^3$ ($27$ states) using mirror symmetry: if the first non-zero weight is $-1$, set sign bit $s = 1$ and negate all 3 weights; otherwise $s = 0$. The remaining **14 canonical states** (`0..13`, including `(0,0,0)`) fit in a single 4-bit nibble (`0..13`), while the sign bit $s$ packs into a companion 1-bit sign plane (`1 bit / 3 weights`).
  - Lookup fetches `val = LUT[idx]` via `vpshufb`, then applies branchless negation via `_mm256_sign_epi16(val, sign_mask)` (where `sign_mask` is `+1` for $s=0$, `-1` for $s=1$).
  - Overflow proof for `TL1`/`TL2`: scale per-32 (or per-96 for `TL2` = 32 triples) LUT entries to $[-1023, +1023]$ so 32 triples sum to at most $32 \times 1023 = 32{,}736 < 32{,}767$ in `int16_t` before widening to `int32_t`.
- **`I2_S` (2-bit packed ternary for prefill `T >= 8`):**
  For prompt prefill ($T \ge 8$), unpack 2-bit ternary codes into signed `int8` $\{-1, 0, +1\}$ and dispatch to existing `AVX-VNNI` (`vpdpbusd`) / ARM `SDOT` (`vdotq_s32`) dot kernels where compute throughput exceeds LUT lookup throughput.

---

### 4.3 Hardware Lowering & Crossover Rules

| Target Backend / ISA | Primary LUT Instructions | Weight Types & Batch Regime | Anti-Regression Crossover Rule (Keep Baseline When...) |
|---|---|---|---|
| **x86-64 AVX2** (`i5-8350U`, `i9-14900KF`) | `_mm256_shuffle_epi8` (`vpshufb`) on split `LUT_lo`/`LUT_hi`, `_mm256_sign_epi16` (`TL2`), 4 output rows tiled across 2×128-bit lanes | `WT_Q2A` ($B=2$), `WT_Q3` ($B=3$), `WT_TQ2` (`TL2`) for **$T \le 4$** (especially MoE cold experts); `WT_Q4` only when `int16`-precision mode (`--lut-precision 16`) is requested | Keep `WT_RP_Q8` / `WT_RP_Q4` / `WT_RP_KF4` on `kq_dot_rp4` (`AVX-VNNI` `vpdpbusd`) for uniform $B \ge 4$ at default precision, and `I2_S` VNNI for ternary at **$T \ge 8$**. |
| **x86-64 AVX-512BW / VBMI** (Zen 4/5, Sapphire/Emerald Rapids) | `_mm512_shuffle_epi8` (512-bit 4×16-byte LUTs) or `_mm512_permutex2var_epi8` (`vpermi2b`, 128-byte 7-bit lookup for `g=6` or paired 4-bit codebooks) | `WT_Q2A`, `WT_Q3`, `WT_TQ2` (`TL2`), `WT_IQ4NL`/`WT_KF4` (`vpermi2b` paired lookup) for $T \le 8$ | Keep `vnni512` (`kq_rp4_vnni512`) for uniform $B \ge 4$ and `T >= 8` prefill. |
| **ARM64 NEON / SDOT** (Apple M-series, Snapdragon X) | `vqtbl1q_u8` (16-byte table lookup), `vpadalq_u8` (pairwise widen-accumulate `LUT_lo`), `vpaddlq_s8` (`LUT_hi`) | **`L0` immediate win:** `WT_IQ4NL` & `WT_KF4` (weight-side `vqtbl1q_u8` + `SDOT`), `WT_Q2A` & `WT_Q3` (`g=4` activation LUT), `WT_TQ2` (`TL1`) | Keep `kq_dot_quant4` (`vdotq_s32` SDOT) for `WT_Q8` and `WT_Q4` decode/prefill; use `I2_S` + `SDOT` for ternary at $T \ge 8$. |
| **ARM64 SVE2** (Neoverse V2 / future client) | `svtbl_u8` / `svtbl_s8` scalable vector table lookup | Same regimes as NEON, vector-length-agnostic | Same `SDOT`/`SMMLA` crossover at $B \ge 4$ or $T \ge 8$. |
| **Portable C23 Reference** (`lut_cpu_ref.c`) | Plain ISO C23 scalar table indexing | All LUT layouts, correctness oracle, unsupported ISA fallback | Always compiled; validated against `projection_f32_compare` and `dot_asym_reference` / `dot_iq4nl_reference` / `dot_kf4_reference`. |
| **Vulkan Discrete GPU** (`RTX 4060`, RDNA 3/4, Arc) | `lut_gemv32.comp`: **FLUTE** 256-entry `f16vec2` paired codebook LUT in `shared` memory with bank replication + non-straddling 3-bit packing + `subgroupAdd` | `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A`, `WT_TQ2` at **$T \le 8$** decode & cached MoE (`ex`, `nt = 1`) | **Hard rule:** Keep `mm_coopw.comp` / `nl_coop.comp` (`VK_KHR_cooperative_matrix`) for all **$T \ge 16$** prefill, and keep `mm_dp4a.comp` for uniform `WT_Q8` / `WT_Q4` where DP4A already saturates GDDR6 bandwidth. |
| **Vulkan Integrated GPU** (Intel `UHD 620`, Gen9.5/Xe UMA) | Experimental `lut_gemv32.comp` **`LUT-GEMM` `g = 4` SLM mode**: workgroup builds 16-entry FP16/FP32 activation LUT in Shared Local Memory (`subgroupSize` 8/16/32 safe) | `WT_Q2A`, `WT_Q3`, `WT_TQ2` at $T \le 4$ decode where 24-EU ALU unpack bottlenecks ~30 GB/s DDR4 | Strictly opt-in (`VKLLM_VK_LUT_GEMM=1`) until owner UHD 620 benchmarks beat `mm.comp`. |

#### Vulkan `lut_gemv32.comp` Bank-Conflict-Free Shared-Memory Design
`src/shaders/nl_coop.comp:25,165-168` currently stores `shared float slut[256]`, where 32 threads gathering random indices suffer multi-way shared-memory bank conflicts (`idx % 32`). `lut_gemv32.comp` eliminates bank conflicts using two FLUTE layouts:
1. **16-entry codebook (`WT_IQ4NL`, `WT_KF4`, 4-bit single-weight):**
   Declare `shared float16_t slut[16][32];` (1,024 bytes total; padded/strided so lane `l = gl_SubgroupInvocationID` reads `slut[nib][l]`). Because `l` maps 1-to-1 onto the 32 shared-memory banks (using `uint32` bank-aligned stride `slut32[16][32]` or 2× `f16vec2` pairs in 2,048 bytes), **every single lookup across a 32-lane warp is guaranteed 0-conflict**.
2. **256-entry paired codebook (`f16vec2 pair_lut[256][R]`):**
   One byte `b = (hi << 4) | lo` maps directly to `f16vec2(codebook[lo], codebook[hi])` in one 32-bit shared load (halving lookup instructions). Replicating $R = 4$ or $R = 8$ copies (4–8 KB SMEM, indexed by `lane & (R - 1)` with bank-offset swizzle) cuts worst-case conflicts by $R\times$ while leaving ample SMEM for 4–8 concurrent workgroups per SM/CU.
3. **Non-straddling 3-bit packing (`WT_Q3`):**
   Keep `vkllm`'s existing bit-plane separation (`G0`/`G1` low 2 bits + `H` high 1 bit per 256-weight group in `src/core/public/weight_layout.h:29-33`) or pack 10×3-bit codes per `uint32` (30 bits used, 2 zero bits) in `.vklut` `LUT_FLUTE_Q3` tiles so no 3-bit weight ever crosses a 32-bit word boundary.

---

### 4.4 Graph Specialization & Shared-Activation LUT Hoisting

Building the activation LUT once per normalized input vector $x \in \mathbb{R}^D$ and reusing it across every projection consuming $x$ is the single largest multiplicative win for CPU MoE and dense decode.

#### L1D Footprint & Amortization Analysis
For $D = 2048$ (e.g., Qwen4-35B-A3B):
- Number of `g = 4` groups: $G = D / 4 = 512$.
- Split `int16` LUT size: $512 \times (16\text{ B }\texttt{LUT\_lo} + 16\text{ B }\texttt{LUT\_hi}) = \mathbf{16{,}384\text{ B}}$ (16.0 KB).
- Per-`QBLOCK` scales $s_b$ + sums $S_b$: $64 \times 4\text{ B} \times 2 = \mathbf{512\text{ B}}$.
- **Total hoisted activation LUT footprint: 16.5 KB** — comfortably resident in a 48 KB L1D cache (`i9-14900KF`, Apple M-series, Snapdragon X) and fits inside a 32 KB L1D (`i5-8350U`) with 15.5 KB free for weight cache lines!

| Hoisting Site | Normalized Input $x$ | Projections Reusing One Activation LUT | Output Rows Amortizing 1 LUT Build (Qwen4-35B / Typical 7B–35B) |
|---|---|---|---|
| **Attention / DeltaNet QKV** | Post-RMSNorm hidden $x \in \mathbb{R}^D$ | `{Q, K, V}` or DeltaNet `{QKV, Z, B, A}` | 4,096–10,240 rows |
| **Dense FFN** | Post-FFN-RMSNorm hidden $x \in \mathbb{R}^D$ | `{gate_proj, up_proj}` | 11,008–28,672 rows |
| **MoE Cold Experts + Shared Expert** | Post-FFN-RMSNorm hidden $x \in \mathbb{R}^D$ | All $K = 6..8$ routed cold experts' `{gate_proj, up_proj}` + shared expert `{gate, up}` | **8,192–24,576 rows** (LUT build is `< 0.02%` of FLOPs!) |
| **MoE Expert `down_proj`** | SwiGLU output $h_e \in \mathbb{R}^{\text{MI}}$ | Single expert's `down_proj` ($D$ rows; MI = 512–1536 → LUT is only 4–12 KB) | 2,048–4,096 rows |

All hoisted LUT buffers are pre-allocated once at model load inside `RM_SCRATCH` via `rm_aligned(m, RM_SCRATCH, ...)` (`src/model.c:9450,10236`) — zero per-token `malloc`/`free`, fully visible to `--memory-report`.

#### Exact Zero-Block Skipping & Lossless Compression Policy
- **Exact zero-block skipping (`sc8[b] == 0 && mn8[b] == 0`):** In `WT_Q3` and `WT_Q2A`, a 32-weight block whose 8-bit scale and min are both zero contributes identically `0.0f`. During `.vklut` compilation (`L5`), emit a compact 1-bit-per-block non-zero bitmap (`LUT_F_ZERO_BITMAP`, 1 byte per 256 weights) **only if** the measured zero-block density exceeds 15% on that tensor (otherwise skip the bitmap to avoid branch misprediction overhead).
- **Lossless pattern/RLE compression:** Explicitly **gated** on `L5` roofline audit — never apply entropy/RLE compression unless `(saved DRAM bytes / DRAM_BW) > (decode_cycles / f_cpu)` by at least 1.25× on the target ISA. Sparse/zero-weight blocks are lossless; dense random nibbles are incompressible and stay uncompressed.

#### Preservation of Speculation, Caching & Scheduling
- **MTP / DFlash & SoloSpec (`T = 2..8` verify):** Hoisted LUT array scales linearly to `T <= 4` slots in `RM_SCRATCH` (66 KB for $T=4, D=2048$); above the planner's `T` crossover (typically $T \ge 8$), execution automatically switches to existing `WT_RP_*` / `I2_S` VNNI or Vulkan `mm_coopw.comp` without altering speculative draft/verify rollback logic.
- **AutoCopy & KV Cache:** Zero interaction with `KV_F16`/`KV_Q8`/`KV_Q4` layouts or `TokenDraft` suffix matching.

---

### 4.5 Adaptive Planner & Bounded Memory Budgets

The LUT layer plugs into `src/auto_candidates.c`, `src/auto_rank.c`, and `src/forecast_model.c` rather than creating a parallel heuristics engine:
1. **Per-tensor / per-shape / per-ISA cost model:** For each matrix `(type, rows, cols)` and token batch `T`:
   $$t_{\text{kernel}}(T) = \max\!\left(\frac{\text{bytes}_W + T \cdot \text{bytes}_{\text{act}}}{\text{BW}_{\text{eff}}},\; \frac{\text{ops}_{\text{lut/fma}}(T)}{\text{OPS}_{\text{isa}}}\right) + t_{\text{build\_lut}}(T, \text{reuse\_rows})$$
   The planner selects the LUT kernel iff $t_{\text{lut}}(T) < 0.95 \cdot t_{\text{baseline}}(T)$ (5% hysteresis margin to prevent oscillation) **and** scratch fits within the configured `RM_SCRATCH` / Vulkan shared-memory budget.
2. **CLI & Environment Controls:**
   - `--lut off` (default during Phase 2 hold) — disables all LUT kernels and `.vklut` caches.
   - `--lut auto` — enables roofline-calibrated LUT dispatch for verified milestones; honors explicit `--gpu`, `--dense`, and `--repack` pins.
   - `--lut on` — forces LUT execution on all supported wire types (useful for A/B owner benchmarking and accuracy audits).
   - `--lut-precision 16|32` — selects overflow-proof `int16` LUT (`16`, default) vs exact FP32 LUT (`32`) for sensitive projections (`G3` debugging/quality mode).
   - `--lut-cache-max-mb N` — caps total `.vklut` disk usage inside `rp_local_cache_dir` with deterministic LRU eviction.
   - **`VKLLM_LUT=0`** — hard kill-switch that overrides all CLI/INI settings and forces the baseline path immediately.

---

## 5. Module & C23 Interface Boundaries (`tools/architecture.json` Compliant)

Every new file obeys the exact acyclic dependency graph in `tools/architecture.json` (`legacy_includes: {}`).

### 5.1 File Placement & Owning Module

| File Path | Owning Module (`tools/architecture.json`) | Allowed Dependencies | Responsibility |
|---|---|---|---|
| `src/core/public/lut_layout.h` | `core` | `[]` (C23 stdlib + `core/public/weight_layout.h`) | Wire/layout enums (`WT_TQ2`, `LutLayoutKind`, `LutIsaTag`), tile geometry helpers, block bounds, `VKLUT001` header structs. |
| `src/formats/public/lut_cache.h`, `src/lut_cache.c` | `formats` | `[]` (+ `core`) | `.vklut` (`VKLUT001`) offline compiler, SHA-256 + CRC32C verifier, read-only `mmap` binder, atomic writer & LRU journal. |
| `src/operations/public/lut_plan.h`, `src/lut_op.c` | `operations` | `["memory"]` (+ `core`) | Shared LUT operation contract (`LutMat`, `LutActTable`), `RM_SCRATCH` sizing, `projection_f32_compare` test harness hooks, portable reference `lut_cpu_ref.c`. |
| `src/lut_cpu_ref.c`, `src/lut_cpu_x86.c`, `src/lut_cpu_arm.c` | `backends/cpu` | `["operations", "memory", "backends"]` (+ `core`) | Activation-LUT builders (`int16` split-byte & FP32), `AVX2` `vpshufb`, `AVX-512` `vpermb`, `ARM NEON` `vqtbl1q_u8` (`WT_IQ4NL`/`WT_KF4`/`WT_Q3`/`WT_Q2A`/`TL1`/`TL2`), `I2_S` VNNI/SDOT. |
| `src/shaders/lut_gemv32.comp`, `src/gpu_lut.c` | `backends/vulkan` | `["operations", "memory", "backends"]` (+ `core`) | FLUTE bank-conflict-free replicated SMEM decode shader (`T <= 8`), non-straddling 3-bit loader, experimental `LUT-GEMM` `g=4` iGPU path, Vulkan pipeline binding. |
| `src/auto_lut.c` (extends `auto_candidates.c` / `auto_rank.c`) | `auto` | `["operations", "formats", "backends", "memory"]` (+ `core`) | Per-ISA / per-shape roofline scoring, `T` crossover thresholds, `--lut auto` candidate integration. |
| `src/model.c` (minimal hooks) | `runtime` | `["models", "formats", "operations", "auto", "memory", "backends", ...]` | Shared-activation LUT hoisting across `{Q,K,V}`, `{gate,up}`, and MoE cold experts; `RM_SCRATCH` allocation; `rp_local_cache_dir` binding. |

> **Architecture compliance check:** No `core` or `formats` file includes `operations`, `backends`, `auto`, or `runtime`. `backends/cpu` and `backends/vulkan` never include each other or `formats`/`runtime`. `tools/architecture.json` `legacy_includes` remains `{}`.

### 5.2 Public C23 Header Signatures

#### `src/core/public/lut_layout.h`
```c
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/weight_layout.h"

/* Future native lossless 2-bit-packed ternary wire type (L3; never emitted silently). */
enum { WT_TQ2 = 11 };

typedef enum {
    LUT_KIND_NONE     = 0,
    LUT_KIND_BP4_Q2A  = 1, /* 2 bit-planes, g=4 nibbles, 4-row tiled */
    LUT_KIND_BP4_Q3   = 2, /* 3 bit-planes, g=4 nibbles, 4-row tiled */
    LUT_KIND_TL1      = 3, /* 2 ternary -> 4-bit nibble (9 states), ARM preferred */
    LUT_KIND_TL2      = 4, /* 3 ternary -> 4-bit canonical + 1-bit sign, x86 preferred */
    LUT_KIND_FLUTE_Q4 = 5, /* non-straddling 4-bit codebook tile for Vulkan SMEM */
    LUT_KIND_FLUTE_Q3 = 6  /* non-straddling 3-bit tile for Vulkan SMEM */
} LutLayoutKind;

typedef enum {
    LUT_ISA_REF       = 0,
    LUT_ISA_X86_AVX2  = 1,
    LUT_ISA_X86_AVX512 = 2,
    LUT_ISA_ARM_NEON  = 3,
    LUT_ISA_ARM_SVE2  = 4,
    LUT_ISA_VK_FLUTE  = 5,
    LUT_ISA_VK_IGPU   = 6
} LutIsaTag;

typedef enum {
    LUT_PREC_INT16    = 0, /* [-4095, +4095] block-32 scaled, overflow-proof */
    LUT_PREC_FP32     = 1  /* exact algebraic FP32 LUT entries */
} LutPrecision;

size_t lut_tile_bytes(LutLayoutKind kind, int64_t rows, int cols);
size_t lut_act_scratch_bytes(int cols, int max_tokens, LutPrecision prec);
```

#### `src/formats/public/lut_cache.h`
```c
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/lut_layout.h"

typedef struct LutCache LutCache;

typedef struct {
    const uint8_t *data;
    size_t         nbytes;
    int64_t        rows;
    int            cols;
    uint32_t       src_type;
    LutLayoutKind  kind;
    uint32_t       flags;
} LutTensorView;

typedef struct {
    const char *cache_dir;       /* from rp_local_cache_dir() */
    uint8_t     package_sha256[32];
    uint64_t    src_size;
    LutIsaTag   isa_tag;
    uint64_t    max_cache_bytes; /* deterministic LRU eviction cap */
    int         read_only;       /* 1 = never write, open existing only */
} LutCacheSpec;

int  lut_cache_open(const LutCacheSpec *spec, LutCache **out);
int  lut_cache_lookup(const LutCache *c, uint64_t src_off, LutTensorView *view);
int  lut_cache_compile_and_commit(const LutCacheSpec *spec, const uint8_t *src_base,
                                  const LutTensorView *tensors, size_t n_tensors,
                                  int (*cancel)(void *), void *ctx);
void lut_cache_close(LutCache *c);
```

#### `src/operations/public/lut_plan.h`
```c
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "core/public/lut_layout.h"

typedef enum {
    LUT_MODE_OFF  = 0,
    LUT_MODE_AUTO = 1,
    LUT_MODE_ON   = 2
} LutMode;

typedef struct {
    uint8_t     *lo;      /* [T][cols/4][16] low bytes (int16 mode) */
    int8_t      *hi;      /* [T][cols/4][16] high bytes (int16 mode) */
    float       *f32;     /* [T][cols/4][16] exact FP32 entries (FP32 mode, optional) */
    float       *scale;   /* [T][cols/32] per-block scale s_b = A_b / 4095 */
    float       *bsum;    /* [T][cols/32] per-block exact sum(x_j) */
    int          cols;
    int          nt;
    LutPrecision prec;
} LutActTable;

typedef struct {
    LutMode      mode;
    LutPrecision prec;
    LutIsaTag    cpu_isa;
    int          vk_flute_enabled;
    int          vk_igpu_lut_gemm;
    int          max_cpu_batch_t; /* default 4 on AVX2/NEON, 8 on AVX-512 */
} LutPlan;

int  lut_plan_should_use_cpu(const LutPlan *plan, int wire_type, int64_t rows, int cols, int nt);
int  lut_plan_should_use_vk(const LutPlan *plan, int wire_type, int64_t rows, int cols, int nt, int has_coop);
void lut_act_build_cpu(const float *x, int cols, int nt, LutPrecision prec, LutActTable *dst);
void lut_matvec_cpu(const LutTensorView *w, const LutActTable *act, float *y, int row0, int row1);
```

---

## 6. Numerical Precision Separation & Quality Guarantees

To prevent conflating weight quantization error with execution-kernel error (a distinction explicitly enforced in `docs/PHASE_1_VALIDATION.md:132`), `vkllm` separates three precision tiers:

| Execution Mode | Mathematical Relationship to Stored Weights | Measured / Analytical Relative L2 Error (vs FP64 Decoded-Weight Reference) | Comparison to Current CPU `int8` (`quantize_row_q8`) | Allowed Use Cases |
|---|---|---|---|---|
| **Tier A: Exact Algebraic LUT** (`LUT_PREC_FP32` on CPU; `f16vec2` FLUTE codebook with FP32 accumulation on Vulkan) | **Algebraically identical** to dequantizing stored weights to FP32/FP16 and evaluating $\sum_j w_j x_j$ in FP32. Only floating-point reassociation differs. | CPU `LUT_PREC_FP32`: **`<= 1e-6`**<br>Vulkan `f16vec2` FLUTE: **`<= 5e-5`** (matches existing Vulkan non-coop FP16/FP32) | Eliminates 100% of CPU `int8` activation quantization error (`G3`). | Verification oracle (`projection_f32_compare`), sensitive projections (hyper-connections, Gemma 4 sharp-softmax models, router gates when `--lut-precision 32`). |
| **Tier B: Overflow-Proof `int16` Block-32 LUT** (`LUT_PREC_INT16`, default CPU LUT mode) | Weights are **never modified**. Activation subset sums per `QBLOCK = 32` are scaled to signed `[-4095, +4095]` (12-bit effective mantissa, $\Delta = A_b / 4095$). | Worst-case per-entry quantization error $\le \frac{A_b}{8190}$; across uncorrelated Gaussian activations, **relative L2 `< 2.0e-4`** (typically `~5e-5–1.2e-4`). | **~10×–32× tighter** than `quantize_row_q8` (`[-127, +127]`, which produced `1.03e-3..5.17e-3` on Qwen4-35B hyper-connections and `KL 0.006–0.028` on Gemma 4 E2B). | Default high-throughput CPU LUT execution for `WT_Q2A`, `WT_Q3`, `WT_TQ2` (`TL1`/`TL2`), and optional `WT_Q4` accuracy mode. |
| **Tier C: Baseline `int8` VNNI / SDOT** (Existing `quantize_row_q8` + `kq_dot_rp4`) | Per-32-element symmetric `int8` activation rounding (`[-127, +127]`). | Relative L2 **`1.0e-3–5.2e-3`** on high-dynamic-range inputs (`docs/PHASE_1_VALIDATION.md:136`). | Baseline (`1.0×`). | Retained unchanged for uniform `WT_RP_Q8`/`WT_RP_Q4`/`WT_RP_KF4` unless user opts into `--lut on` or `--lut-precision 32`. |

**Quality Verification Gate (per `AGENTS.md` Gate 2 & `src/tensor_projection.h:35`):**
1. Every LUT kernel must pass `projection_f32_compare` against `dot_asym_reference` / `dot_iq4nl_reference` / `dot_kf4_reference` and an FP64 decoded-weight oracle across random, adversarial (outlier-spike, all-zero, tail-misaligned `cols % 32 != 0`), and real model layer snapshots.
2. Zero NaN/Inf outputs (`projection_f32_result`).
3. No silent weight requantization: `weight_type(output) == weight_type(input)` for every compiled `.vklut` tensor.

---

## 7. Phased Roadmap (`L0 → L5`) — Smallest High-Value Implementation First

Each milestone is independently testable, strictly opt-in behind `--lut` / `VKLLM_LUT`, and delivers measurable value before the next begins.

| Phase | Status | Deliverable | Target Gaps | File Format Change? | Concrete Owner Acceptance Criteria |
|---|---|---|---|---|---|
| **`L0` (MVP)** | **Verified** (`df08d21`) | 1. **ARM64 NEON `vqtbl1q_u8` kernels** in `src/backends/cpu/lut_cpu_arm.c` for `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A` (replacing scalar fallbacks).<br>2. **x86 AVX2 hoisted `vpshufb` `int16` LUT kernel** in `src/backends/cpu/lut_cpu_x86.c` operating directly on `WT_Q2A`/`WT_Q3`/`WT_Q4`/`WT_Q8`.<br>3. Portable C23 oracle `src/backends/cpu/lut_cpu_ref.c` + `--lut` / `VKLLM_LUT` wiring. | `G1`, `G2`, `G3` | **None** (operates directly on existing `.vklm` bytes) | • ARM64 builds verified (`armv8.2-a+dotprod` & `armv8-a`, `-Werror`); physical ARM64 run remains device-specific check.<br>• x86 `i9-14900KF` verified; zero regressions when `--lut off`. |
| **`L1`** | **Verified** (`0bea206`) | Offline bit-plane compiler + optional **`.vklut` (`VKLUT001`)** sidecar cache (`src/formats/lut_cache.c`) keyed by `model_sha256` inside `lut_default_cache_dir`, with SHA-256 header digest, per-tensor CRC32C, read-only `mmap`, LRU eviction journal, and AVX2 FP32 `vpermps` kernels. | `G1` (removes remaining runtime bit-gather overhead) | Optional local sidecar only (source `.vklm`/`.gguf` untouched) | • Corrupt/truncated/mismatched `.vklut` falls back cleanly.<br>• Second launch opens `.vklut` via `mmap` with **`+0.00 GB` private RAM** verified in `--memory-report`.<br>• `tools/architecture.py` passes with 0 findings. |
| **`L2`** | **Verified** (`63897a7`) | **Graph-level shared-activation LUT hoisting** in `src/model.c`: build L1D-resident `LutActTable` once per normalized hidden vector and share across `{Q,K,V}` / DeltaNet `{QKV,Z,BA}`, `{gate,up}`, and all `K = 6..8` MoE cold experts + shared expert; `RM_SCRATCH` accounting; `--lut-precision 32` for sensitive projections (`G3`). | `G1`, `G3` | None | • `--memory-report` reconciles `RM_SCRATCH` to exact byte delta.<br>• `Superintelligence-1`, `Qwen3-Coder`, and `Inkling-2` verified with zero drift/regression. |
| **`L3`** | **Verified** (`2c3f331`) | **Native lossless ternary / 1.58-bit support:** wire type `WT_TQ2 = 11`, `TL1` (ARM NEON) and `TL2` (x86 AVX2) LUT decode kernels, `I2_S` VNNI/SDOT prefill (`T >= 8`), GGUF `TQ1_0`/`TQ2_0`/`I2_S` & native `.vklm` import, plus `--lut-check` self-test. | `G4` | Additive wire type `WT_TQ2 = 11` (explicitly opt-in) | • `--lut-check` passes `WT_TQ2` `I2_S`, `TL1` (`TR=4/16`), `TL2` (`TR=4/16`), `int16`/`fp32`, outlier/zero, and 0.0f lossless `TQ1_0`/`TQ2_0`/`I2_S` round-trips. |
| **`L4`** | **Verified (RTX 4060)** (`8e5cc61`) | **Vulkan `lut_gemv32.comp` & `lut_gemv.comp`:** FLUTE bank-conflict-free replicated shared-memory codebook LUT (`f16vec2` paired 4-bit + quad-ternary + quad-Q2/Q3) for `T <= 8` decode & cached MoE (`WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A`, `WT_TQ2`), plus opt-in `LUT-GEMM` `g = 4` SLM decode (`VKLLM_VK_LUT_GEMM=1`) and `gpu_lut_selftest()`. | `G4` | None (zero extra VRAM) | • `--lut-check` Vulkan self-test passes all 5 formats (`FLUTE32` + portable + SLM, dense/ksplit/expert-miss, `GPU_MEMORY valid=1`).<br>• RTX 4060 warm A/B: `WT_KF4` **`33.4 → 41.1 tok/s` (`+23.1%`)**, `WT_IQ4NL` **`20.3 → 21.5 tok/s` (`+5.9%`)**, 0 extra VRAM, `GPU_EVIDENCE accounting=valid`. |
| **`L5`** | **Verified (RTX 4060)** | **Roofline-calibrated Smart Auto (`src/auto/auto_lut.c` + `LutPlan`)** wiring CPU & Vulkan FLUTE routing (`--auto-explain`, 5% hysteresis, Tensor-Core `T >= 16` preservation, 24-key Smart Auto `tracked[]` invariant intact), plus exact **`LUT_F_ZERO_BITMAP`** zero-block skipping (`> 15%` sparsity gate in `.vklut` + ref/AVX2/NEON kernels). | `G1`–`G4` | Optional trailing bitmap flag (`LUT_F_ZERO_BITMAP`) in `.vklut` | • `--lut-check` passes L5 sparse/dense/sub-slice 0.0f bit-exact parity + 4-tier roofline assertions.<br>• RTX 4060 `--lut auto` verified `5/5` (`0` failures): `WT_KF4` **`+17.3%`** (`31.8 → 37.3 tok/s`), `WT_IQ4NL` **`+4.9%`** (`20.4 → 21.4 tok/s`), `WT_Q4` bit-identical control, `GPU_EVIDENCE accounting=valid`. Phase 2 default-`off` gate preserved pending cross-device owner runs. |

---

## 8. Roofline Limits & Realistic End-to-End Performance Hypotheses

> **Discipline (per `AGENTS.md` Gate 8):** The numbers below are **analytical roofline bounds and testable hypotheses**, not claimed benchmark results. Memory-bound single-token decode ($T = 1$) can **never** exceed $\text{BW}_{\text{DRAM}} / \text{Bytes}_{\text{active\_per\_token}}$, regardless of kernel ALU speedup. Kernel speedups translate into end-to-end token/s gains only in proportion to the fraction of step time currently spent ALU-bound (Amdahl's Law).

### 8.1 Hardware Roofline & End-to-End Hypothesis Matrix

| Hardware Tier | Effective Memory Bandwidth | Primary Current Bottleneck | Kernel-Level Speedup Hypothesis (LUT vs Current Baseline) | Amdahl-Bounded End-to-End Decode Hypothesis ($T = 1$) | Prefill / TTFT Hypothesis ($T \ge 16$) |
|---|---|---|---|---|---|
| **x64 Laptop + iGPU**<br>`i5-8350U` + Intel UHD 620<br>(Dual-channel DDR4) | ~28–34 GB/s (shared host/iGPU UMA) | CPU: AVX2 without VNNI (`maddubs` + bit-unpack ALU wall on `Q3`/`Q2A` and ternary).<br>iGPU: 24-EU Gen9.5 ALU unpack limit, no coop-matrix. | • CPU `WT_Q2A`/`WT_Q3`: **1.6×–2.3×** vs `kq_dot_asym4_avx2`<br>• CPU `WT_TQ2` (`TL2`): **2.5×–3.5×** vs `WT_Q4` (combined bandwidth + ALU)<br>• UHD 620 `LUT-GEMM` `g=4`: **1.2×–1.6×** (experimental) | • Dense `Q4` models: **~1.0×** (already DDR4-bound at ~30 GB/s; no false claim of speedup)<br>• Sub-4-bit `Q2A`/`Q3` CPU decode: **+20% to +45%**<br>• Native 1.58-bit (`WT_TQ2`): **+60% to +110%** vs `Q4` (from `1.67 bpw` vs `4.5 bpw` DRAM reduction) | **Neutral (`~1.0×`)** for $B \ge 4$ (stays on tiled AVX2 / `mm.comp`); **+25%–40%** on `WT_TQ2` via `I2_S` + smaller weight reads. |
| **ARM64 Laptop**<br>Apple M-series / Snapdragon X<br>(LPDDR5 / Unified) | ~100–200 GB/s (M1/M2/M3/X Elite) | **Severe scalar C fallback (`G2`)** for `WT_IQ4NL`, `WT_KF4`, `WT_Q3`, `WT_Q2A` (`src/kernels.c:269-271`). | • `WT_IQ4NL`/`WT_KF4` (`vqtbl1q_u8` + `SDOT`): **3.5×–6.0×** vs scalar C<br>• `WT_Q3`/`WT_Q2A` (`g=4` NEON LUT): **4.0×–8.0×** vs scalar C<br>• `WT_TQ2` (`TL1`): **1.8×–2.5×** vs `WT_Q4` | • `WT_IQ4NL` (Inkling-2) / `WT_KF4` / `WT_Q3` / `WT_Q2A` CPU decode: **+150% to +400%** (moving from scalar compute wall to LPDDR5 roofline)<br>• `WT_Q8`/`WT_Q4`: **~1.0×** (unchanged SDOT baseline) | **+100% to +300%** on `WT_IQ4NL`/`WT_KF4`/`WT_Q3`/`WT_Q2A` (eliminating scalar fallback); neutral on `WT_Q8`/`WT_Q4`. |
| **Hybrid Desktop PC**<br>`i9-14900KF` + RTX 4060 8 GB<br>(DDR5 ~80 GB/s + GDDR6 272 GB/s) | CPU: ~75–85 GB/s DDR5<br>GPU: ~240–272 GB/s GDDR6 | **G1:** Qwen4-35B `q3`/`iq2_mix` cold CPU experts are unpack-bound in `kq_dot_asym4_avxvnni` (decode dropped `34.0 → 31.9 → 31.6 tok/s`, `docs/FULL_GUIDE.md:1996-1998`).<br>GPU `WT_IQ4NL` / `WT_Q3` lack bank-conflict-free FLUTE decode. | • CPU cold-expert `WT_Q2A`/`WT_Q3` hoisted `vpshufb`: **1.5×–2.2×** vs `kq_dot_asym4_avxvnni`<br>• RTX 4060 `lut_gemv32.comp` (`WT_IQ4NL`/`WT_Q3`, $T \le 8$): **1.15×–1.35×** vs scalar nibble unpack | • **Qwen4-35B-A3B `q3`/`iq2_mix` hybrid decode:** recover unpack regression and climb from `31.6–31.9 tok/s` to **~36–41 tok/s** (+15%–28%, bounded by ~300 µs/layer GPU floor + DDR5 cold-expert bandwidth)<br>• **Inkling-2-Mini 26B (`IQ4_NL`):** **+10%–18%** (GPU + CPU LUT)<br>• Dense `Q4`/`Q8` on RTX 4060: **~1.0×** (GDDR6-bound) | **Unchanged (`~1.0×`)** on GPU dense layers (`mm_coopw.comp` tensor cores kept for $T \ge 16$); **+10%–20%** on hybrid MoE prefill where CPU cold experts take ~1,450 ms (`docs/FULL_GUIDE.md:2008-2009`). |
| **Server CPU**<br>AMD EPYC / Intel Xeon<br>(8–12 ch DDR5, AVX-512BW/VBMI) | ~200–400 GB/s | Multi-socket NUMA + unpack ALU latency at high core counts for $B \le 3$ and ternary MoE; `int8` drift on sensitive models. | • `WT_Q2A`/`WT_Q3`/`WT_TQ2` (`vpshufb`/`vpermi2b` 512-bit): **1.8×–2.8×** vs AVX2/VNNI unpack | • Sub-4-bit MoE (`Q2A`/`Q3`) decode: **+25% to +50%** (approaching 200–400 GB/s DDR5 ceiling)<br>• Native 1.58-bit (`WT_TQ2`): **+80% to +140%** vs `Q4` | **+15%–35%** on $B \le 3$ / ternary at $T \le 8$; switches to `vnni512` / `I2_S` at $T \ge 8$ to avoid LUT compute ceiling. |

### 8.2 Key Amdahl Reality Checks
1. **Uniform `WT_Q4` / `WT_Q8` on high-bandwidth hardware is already bandwidth-bound:** On RTX 4060 (`272 GB/s`) or `i9-14900KF` (`~80 GB/s`) running uniform `WT_RP_Q4` / `WT_RP_Q8` at $T = 1$, existing `mm_dp4a.comp` and `kq_dot_rp4` already approach 75%–85% of theoretical DRAM bandwidth. LUT execution does **not** magically beat DRAM bandwidth for the same byte size; its decode gains come strictly from:
   - **Removing ALU unpack walls** where lower-bit weights were previously slower than higher-bit weights (`G1`: `WT_Q3`/`WT_Q2A` on x86; `G2`: ARM64 scalar fallbacks),
   - **Enabling genuinely fewer bytes per weight** (`L3`: 1.67 bpw `TL2` ternary vs 4.5 bpw `Q4`),
   - **Improving numerical fidelity at the same memory footprint** (`G3`: `int16` block-32 LUTs with 32× finer step size than `int8` `quantize_row_q8`),
   - **Eliminating GPU shared-memory bank conflicts** on non-uniform codebooks (`G4`: `WT_IQ4NL`/`WT_KF4`/`WT_Q3` in `lut_gemv32.comp`).
2. **GPU hybrid MoE floor (`docs/FULL_GUIDE.md:1188`):** Because a GPU expert step has a ~300 µs floor per layer on RTX 4060, speeding up CPU cold experts on Qwen4-35B-A3B improves total step latency only up to the point where cold-expert CPU work hides behind or matches the GPU floor plus DDR5 read time.
3. **Owner measurement rule:** Every hypothesis in Section 8.1 must be replaced with matched owner-measured cold/warm medians (recording revision, flags, device, model, prompt, context, output length, and `--memory-report` / `GPU_MEMORY` ledgers) before any phase is marked **Validated**.

### 8.3 Measured Verification Results (`i9-14900KF` + NVIDIA GeForce RTX 4060 8 GB)

Measured on the reference desktop (`Intel Core i9-14900KF`, 16 worker threads, AVX2 + AVX-VNNI, 64 GB DDR5, `NVIDIA GeForce RTX 4060 8 GB`, Windows 11, Clang C23 ThinLTO, `--temp 0 --seed 1 --gpu -1`, `--memory-report` as `argv[1]`):

| Check / Model | Format | `--lut off` (Baseline) | `--lut on` (L4) / `--lut auto` (L5) | Delta & Accounting Evidence |
|---|---|---|---|---|
| `--lut-check` (L3 + L4 + L5) | `WT_TQ2`, `WT_Q2A`, `WT_Q3`, `WT_IQ4NL`, `WT_KF4` | — | **PASS (`exit=0`)** | L3 (`I2_S`, `TL1`, `TL2`, lossless `TQ1_0`/`TQ2_0`/`I2_S`), L4 Vulkan (`FLUTE32` + portable + SLM, `GPU_MEMORY valid=1`), L5 (`LUT_F_ZERO_BITMAP` 0.0f bit-exact sparse/dense/sub-slice + 4-profile roofline planner). |
| `Qwen3-Coder-30B-A3B` (warm `1604/1604` slots) | `WT_KF4` | `33.4 tok/s` (L4) / `31.8 tok/s` (L5) | **`41.1 tok/s`** (`--lut on`, L4) / **`37.3 tok/s`** (`--lut auto`, L5) | **`+23.1%` (L4) / `+17.3%` (L5)** warm decode speedup via FLUTE32; `0` extra VRAM (`5,297,796,864 B` identical); `GPU_EVIDENCE accounting=valid`; `--auto-explain` reports `Vulkan iq4_nl/kf4=FLUTE`. |
| `Inkling-2-Mini 26B` (warm `553/553` slots) | `WT_IQ4NL` experts | `20.3 tok/s` (L4) / `20.4 tok/s` (L5) | **`21.5 tok/s`** (`--lut on`, L4) / **`21.4 tok/s`** (`--lut auto`, L5) | **`+5.9%` (L4) / `+4.9%` (L5)** warm decode speedup via FLUTE32 (beating M9.2's `18.3` record and `llama.cpp` `16.5` by `+30%`); `0` extra VRAM (`5,440,469,248 B` identical); `GPU_EVIDENCE accounting=valid`. |
| `Superintelligence-1` (73M control) | `WT_Q4` | `563.2 tok/s` | `559.8 tok/s` (`--lut auto`) | **Bit-identical greedy parity** (`q4/q8=dp4a/base` unchanged under `auto`); `0` extra VRAM (`76,941,824 B` identical); `GPU_EVIDENCE accounting=valid`. |
| Offline `.vklut` compile + `mmap` hit (`Superintelligence-1`) | `VKLUT001` (`AVX2-16r`) | — | **`140` tensors in `0.2 s`** | Second launch maps `0.03 GB` read-only with **`+0.00 GB private RAM`** and `GPU_EVIDENCE accounting=valid`. |

*Wave M11.1 Default `--lut auto` Promotion Verification (no `--lut` flag passed, `--memory-report` `accounting=valid`):* `Qwen3-Coder-30B-A3B` (`WT_KF4`, `lut-flute32 on`), `Inkling-2-Mini 26B` (`WT_IQ4NL`, `lut-flute32 on`), `Qwen3-Coder-30B-A3B` (`WT_Q4` uniform control, `dp4a`/VNNI preserved), and `LFM3-1.7B` (`Q4_K` direct GGUF control) all reconciled `RM_SCRATCH` and `GPU_EVIDENCE accounting=valid` cleanly via unified `lut_compute_scratch_bytes()`. Physical x64 UMA laptop (`i5-8350U + UHD 620`), physical ARM64 NEON laptop, and AVX-512 server CPU runs remain device-specific checks (`--lut off` / `VKLLM_LUT=0` kill-switch preserved).
