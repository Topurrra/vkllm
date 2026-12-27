# Phase B implementation and deferred work

> **Status update (PR #19 `7216737` + Phase 2.2) — Implemented / owner-sampled, full cross-model validation open.**
> The Windows CPU + Vulkan hybrid MoE acceleration baseline is merged in PR #19 (`7216737`): AVX2 fused `swiglu_quant_q8_rows`, Windows P-core worker ordering + active-pass pool spin, `repack_experts`, 32-lane subgroup `mm32`/`mm4_32` Vulkan shaders, fused `HC=4` mixers, `WT_KF4` GPU + 4-scale MSE role-protected `tools/requant.py`, Zipf hot-expert cache hysteresis, and 1-layer-ahead CPU cold-expert prefetch. Phase 2.2 adds the disk-backed `<model>.rp4` zero-RAM repack cache and GPU-head `DFlash2` top-`K` scoring (`VKLLM_GPU_DF_HEAD`). Open next steps: `INT8 dp4a` Vulkan kernels, mid-pass GPU PLE/expert deduplication, and full cross-model validation.

Nemotron Lightning and DiffusionGemma now use unified native version 4 `.vklm` containers with the regular model CLI. Existing `.vktxt` packages retain their legacy `--text-cpu` reader. These experimental paths support standard settings, host planning with `--auto --dry-run`, and serving with both API dialects. Lightning supports chat while DiffusionGemma accepts one user turn. Runtime validation remains pending.

The changes below are opt-in. Ordinary Auto and generation defaults stay in place. The [Phase A measurements](PHASE_A.md) describe older builds. No throughput or parity results are available for these changes.

## Current implementation

| Track | Entry point | Scope |
|---|---|---|
| NL4 | [Lightning interactive chat](NEMOTRON_LIGHTNING.md#interactive-cpu-chat) | One local CPU conversation with incremental token state and a bounded context. |
| W22 | [Importance-aware dense layout](QUANT_MIX.md) | Calibrated middle-layer Q2A or Q3 decisions and an inspectable report. |
| W23 | [Direct raw GGUF](#w23--gguf) | In-place K blocks and a narrow dense Qwen3 mapping. |
| W27 | [Read-only local agent](LOCAL_AGENT.md) | Optional Python host with explicit local file grants and bounded inference. |

## Local model advisor

Use either command as the first argument. These commands bypass INI loading. They do not start GPU discovery, contact a catalog, download a model, generate text or write settings.

```powershell
.\vkllm.exe --doctor
.\vkllm.exe --recommend --use-case coding --context 16384 .\models\qwen3.5-4b.vklm .\models\qwen4-35b-a3b-heretic.q4pc
```

- `--doctor` reports CPU identity, instruction support, suggested worker count, logical threads and reported RAM. Use the existing `--list-gpus` separately for live device discovery.
- `--recommend` inspects up to 128 explicit local paths individually. It accepts native files and the direct GGUF subset. It ranks candidates whose estimated host peak fits 75% of currently available RAM. This conservative budget is a local advisor rule. Auto has its own placement and reserve policies.
- The comparison uses full CPU preload, one slot, batch 64, Q8 KV where supported, no draft, no images and no repack. `chat` defaults to 4,096 tokens, `coding` to 16,384 and `long` to 65,536. An explicit context overrides these. Chat and coding prefer the lowest peak. Long prefers the largest estimated context ceiling and breaks ties by peak.
- The memory search stops at 1,048,576 tokens or an earlier GGUF header limit. It cannot establish usable context, answer quality or model speed. Unknown host availability, unsupported model types and incomplete estimates receive no rank. Exit status 1 means no recommendation or an unavailable CPU backend. Invalid usage returns 2. Check the actual model and settings with `--auto --dry-run`.

## W21 · Smart Auto 2.1 draft selection

This first selector covers one greedy, CPU-only native Qwen3.5 or Qwen4 request. Use `-p TEXT` for a live prompt or `--dry-run` to see the plan. For example, with local files and no conflicting manual INI entries, use these previews.

```powershell
.\vkllm.exe -m .\models\qwen3.5-4b.vklm --gpu 0 --temp 0 --effort off --auto-draft auto --dry-run
.\vkllm.exe -m .\models\qwen3.5-4b.vklm --gpu 0 --temp 0 --effort off --mtp off --draft-model .\models\qwen3.5-4b.dflash --auto-draft coding --dry-run
```

1. Auto prices the selected target and any explicitly supplied DFlash file. With no sidecar, it uses native MTP when present, enabled and affordable. Without a viable producer it can use plain decode. Requests below 18 output tokens suppress unpinned native MTP. An incompatible explicit request fails. DFlash still needs live tensor validation, even after the planning estimate passes.
2. With unpinned controls, `coding` keeps a fixed depth and `prose` requests acceptance-based adaptation. DFlash defaults to block 4, including the known token. Native MTP uses its configured draft cap. These are starting heuristics based on the different Phase A winners for Qwen 4B code and prose.
3. `auto` enables the existing request-local cost controller for output caps of at least 64 tokens if allowed. It compares elapsed time per committed token with plain decoding and eligible depths in balanced windows. A challenger must lower that cost by more than 8%. Short or incomplete windows cannot establish a winner. With less than 64 tokens, the producer keeps its configured depth.
4. Manual width and adaptation controls take precedence. Explicit `--spec-cost off` prevents automatic cost trials. The selector checks the loaded producer and block capacity before generation. No winner is saved. Ordinary `--auto` does not enable this policy.

Use full scores and text only. The selector disables unpinned copy-ahead, fast scores and vision. Remove conflicting pins or override them explicitly, for example with `--copy-ahead off --fast-scores off --vision off`. Keep it separate from the older DFlash pilot, other draft controllers, adapters, tools, paged or spilled KV, memory experiments, tuning, pulls, writes and serving. A draft model is never fetched or inferred from the filename.

## W19 · CPU decode

Both x86 candidates are off in production. Define the chosen macro consistently across the build, including the model and kernel translation units.

| Build flag | Scope | What to check |
|---|---|---|
| `-DVKLLM_EXPERIMENT_RP4_Q4_NT1=1` | Baseline AVX2, repacked Q4, one token. Each pair of activation vectors feeds all four rows in a single pass. The weight layout and final scale correction stay the same. | `PROFILE rp_q4_nt1 eligible` indicates ISA eligibility only. Inspect the generated inner loop and actual projection coverage before attributing a gain. |
| `-DVKLLM_EXPERIMENT_Q8_PACK_DECODE=1` | Reuses the grouped Q8 activation packer for 1–4 rows with at least 256 columns. Independent of the 17–64 row prompt switch. | Check `grouped_pack_rows` with profiling, packed bytes, scales, sums and tail handling. This changes activation packing, independent of KV format. |

## W24 · Routed CPU expert reads and reuse

- `VKLLM_EXPERT_DEMAND_MIB=1..16` bounds hints per eligible CPU MoE layer dispatch. After routing, a worker can request pages for complete down projections while gate/up work proceeds. It skips ready cache entries, deduplicates experts, accepts up to 16 spans and drops a batch if busy. A failed hint leaves the original mapped computation available. Memory pressure suspends submissions. Teardown joins the worker before unmapping.
- `EXPERT_DEMAND` reports submitted spans, requested bytes, busy skips and known cache hits. OS residency, physical reads and completion before use remain unknown. The limit bounds requests per dispatch, not total OS cache or worker memory. Preloaded weights may already be resident.
- Independently, `VKLLM_CPU_EXPERT_POLICY=reuse` needs a positive cache budget such as `VKLLM_CPU_EXPERT_MIB=256`. Reuse counts one visit per dispatch even when many tokens route to one expert. Admission requires at least three accumulated visits after decay. Replacement requires a two-unit lead over the victim. The existing spare slot protects published data during copying.
- Unset the variables to return to ordinary mapping. Neither feature changes router selection. Keep hinting and copying separate when attributing latency, stalls and peak memory.

## W23 · GGUF

The [direct loader](FULL_GUIDE.md#wave-14-direct-gguf-and-architecture-assessments) accepts Q4_K and Q6_K matrices in single-file GGUF v3 dense Llama-3 and qualifying dense Qwen3 text models on CPU. Each 256-column group occupies 144 or 210 source bytes respectively. See the GGML reference for [Q4_K scale packing](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L842-L848) and [Q6_K unpacking](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L1832-L1859).

**Memory.** Q4_K and Q6_K stay in the read-only file mapping. A projection decodes groups of eight into registers and reuses each group across up to four input rows. AVX2 uses vector arithmetic and other supported CPUs use the portable path. Embedding lookups decode the requested row. Initial loading still checks scales for nonfinite values. No full F32 copy of K matrices is retained. The 16 GiB conversion cap still applies to rearranged Q4_0/Q8_0 rows and expanded F16 tensors. Mapped pages can occupy physical RAM.

**Dense Qwen3.** The raw loader accepts a strict `qwen3` layout with 128-wide attention heads, per-head Q/K RMS normalization, split-half RoPE, ordinary SwiGLU and the 151,936-entry Qwen2 byte-BPE table. Hidden width can differ from combined query width. The path accepts tied embeddings, requires unscaled RoPE and skips automatic BOS insertion. Compare the same file with an independent implementation before relying on it. Reference layouts came from the directories of [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf) and [Qwen3-0.6B Q4_K_M](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q4_K_M.gguf). No inference was performed on those files. For the reference attention structure see [llama.cpp Qwen3](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp).

```powershell
.\vkllm.exe -m .\models\Qwen3-0.6B-Q4_K_M.gguf --raw --gpu 0 --mtp off --fast-scores off --temp 0 -c 4096 -n 64 -p "The capital of France is"
```

The direct reader never executes embedded chat templates. [Dense LFM2](LFM2.md) has its own built-in chat formatting and CPU and Vulkan routes. Llama-3 and Qwen3 GGUF remain raw CPU only. Hybrid Qwen3.5, Qwen4, Qwen3 MoE, split execution and vision remain outside this GGUF contract.

```powershell
python tools/gguf_inspect.py .\models\example-00001-of-00002.gguf
```

The optional standard-library inspector lists GGUF v2/v3 directories, tensor types, Qwen group names and tokenizer counts. It follows numbered siblings in the same directory, checks split numbering, conflicting fields and duplicate tensors, and skips weight payloads. Limits include 64 shards, 50,000 total tensors and 256 MiB of directory data across the set. Inspection cannot certify weight extents, tokenizer parity or execution. Native Qwen files continue to use the existing native path.

## Milestone M1 · Vulkan Virtual KV, GQA FlashDecoding, Workspace Lending, Resident Chaining & Adaptive Prefix Crossover

- **`O(1)` Vulkan Virtual KV (`gpu_kv_max` / `--gpu-kv-max`, `VKLLM_GPU_VIRTUAL_KV`, `VKLLM_GPU_KV_MAX`):** opt-in (`0` default) 3-zone physical KV cap per full-attention layer (`-1` = auto `4096` tokens when `context > 8192`, `>= 512` = fixed cap) that pages cold 16-token KV blocks to the local `C:` cache (`%LOCALAPPDATA%\vkllm\cache` / `$XDG_CACHE_HOME/vkllm` / `VKLLM_CACHE_DIR`). Exposed in CLI, `vkllm.ini`, and `--serve` `/v1/settings` `advanced.gpu_kv_max` (with hardware reload).
- **Shared-KV GQA FlashDecoding (`PL_ATTNGQA`, `attn_gqa.comp`, `VKLLM_GPU_ATTN_GQA`):** reuses KV reads across grouped query heads for `T = 1..8` decode and speculative verify steps; `VKLLM_GPU_ATTN_GQA=0` falls back to per-query attention.
- **Idle prefill workspace lending & persistent state staging (`VKLLM_GPU_WS_LEND`):** lends idle prefill `VkDeviceMemory` to the hot-expert cache during decode and avoids per-snapshot staging churn when capturing/restoring GPU state.
- **Universal resident GPU greedy chaining (`chain.comp`, `VKLLM_GPU_CHAIN`):** extends bounded greedy GPU decode chaining beyond LFM2 to eligible native `.vklm` models (`temperature <= 0`, no active drafter, `gpu_sample` + `gpu_replay` on), bounding chained steps against `thinking_budget - think_tokens` and preserving stop-token, `<think>`/`</think>`, and trim/truncate invariants.
- **Phase 2.6 adaptive prefix-cache crossover (`VKLLM_PREFIX_ADAPT`):** in `--serve`, computes `srv_snap_min_tokens` from fixed GPU DeltaNet/recurrent state bytes and online EMAs (`ema_prefill_tps`, `ema_restore_mbps`) so short system prompts skip net-negative GPU snapshot capture/restore while pure-attention models (`min_toks = 16`), scoped cache, and live in-place prefix hits stay unchanged (`VKLLM_PREFIX_ADAPT=0` forces `16`).

## Deferred work and reopening criteria

| Work on hold | Why | Reopen when |
|---|---|---|
| Scoring mimalloc and a global allocator switch | Scoring mimalloc lost all three matched rounds. Median decode was 5.89 versus 7.33 tok/s with the system allocator. The measured allocation time was too small to explain the gap. | A trace isolates a substantial allocator cost in a specific path. |
| DeltaPack shared gate/up mean | Rank-64 held-out relative weight errors were 98.85–101.47%. Task quality is unknown. | A different representation saves active bytes and passes activation, quality and peak-memory checks. |
| Blind MoE prefetch | Only 34.3–44.8% of predicted missing experts were needed across the earlier workloads. | Useful bytes arriving on time outweigh wasted reads and evictions. W24 currently hints only after routing. |
| NT4 split and automatic grouped or paired Q8 attention | The NT4 prefill comparison lost 23.26 to 25.05 tok/s. Plain attention won mean first-answer time at all three prompt sizes in the latest survey. The longest threshold runs ranged from 190.24 to 402.86 s. | A reproducible crossover survives load variation and retrieval and continuation checks. |
| Default drafting, automatic sidecar discovery and compact replay by default | The winning depth varied by workload. Replay reduced memory but lost code throughput in one comparison. | Confirm state restoration, first answer, sustained cost and memory on more devices. Keep explicit sidecar consent. |
| Other K/IQ formats, hybrid or MoE Qwen GGUF and split execution | These variants need additional codecs, recurrent or expert routing mappings, and lifetime checks for shared or split weights. | Validate each family and layout against a reference, then extend the planner and runtime together. |
| GPU-aware advisor, W20 placement changes and automatic GPU drafting | CPU host fit cannot predict device headroom, transfers or time to first answer. | Collect separate discrete RTX 4060 and shared-memory evidence with the existing GPU checks. |
| W16 and W30 Apple work, other vendor backends | Apple work remains deferred by owner choice. CUDA, NPU and HIP need device-specific execution and fallback evidence. | Reopen each backend separately with appropriate hardware and a CPU/Vulkan comparison. |
| Inkling and W35 trained architectures | No new Inkling download on this laptop. Research architectures require compatible weights or separate training. | Suitable local artifacts become available and the owner reopens the work. |

These deferrals leave unrelated roadmap items in their existing queues. The next integration decision is whether any opt-in path earns a wider rollout after owner validation.
