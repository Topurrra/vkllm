# vkllm Competitive Upgrade Roadmap (`Waves C0–C4`)

Grounded in the `v1.20.0` codebase and side-by-side comparisons against `llama.cpp`, `ik_llama.cpp`, `ExLlamaV3`, `TabbyAPI`, `vLLM`, `SGLang`, `TensorRT-LLM`, `mlx-lm`, `oMLX`, and `XeStrata`.

**Core identity we protect:** One ~3 MB zero-Python C23 + Vulkan executable with built-in Web Studio v2, Model Lab (`ML0`–`ML5`), 8 GB consumer MoE specialist cache, 75-language offline `TinyASR`, and `JEV /v1/decide`. Cluster tensor-parallel, RDMA, CUDA/SYCL toolchains, and Python server dependencies remain intentionally out of scope.

---

## Wave C0 — Trust, Truth & Public Benchmark Harness *(Shipped)*

| Item | Deliverable | Status |
|---|---|---|
| **C0.1** | Root `LICENSE` (`GNU AGPL-3.0-only`, SPDX declared in `README.md`) | **Shipped** |
| **C0.2** | `vkllm --bench` (`llama-bench` parity: `pp`/`tg` medians ± std-dev, effective decode `GB/s`, draft accept `%`, Markdown table & `vkllm.bench/v1` JSON) | **Shipped** |
| **C0.3** | `--vram-limit <MiB>` (`VKLLM_VRAM_LIMIT_MIB`) deterministic VRAM ceiling across `gpu_probe`, Smart Auto, `gpu_upload`, `ink_upload`, and `nl_gpu_upload` | **Shipped** |
| **C0.4** | Always-on `gpu: kernels:` capability banner (`prefill`, `decode`, `subgroup` + `subgroup_size_control` range) — zero silent fallbacks | **Shipped** |
| **C0.5** | Stale doc cleanup (`SETTINGS.md` `max_slots` continuous batching, `SUPPORTED_MODELS.md` Verification Tiers) | **Shipped** |

---

## Wave C1 — Structured Output Grammar & Agent Protocol Parity *(Shipped)*

| Item | Deliverable | Status |
|---|---|---|
| **C1.1** | Native C23 GBNF & JSON-Schema PDA masker (`--grammar`, `--grammar-file`, `--json-schema`, `--grammar-check`, OpenAI `response_format`, Anthropic `output_config.format`, top-level `grammar`, zero-malloc per-step masking with UTF-8 multi-byte split safety) | **Shipped** |
| **C1.2** | Table-driven `ToolFormatSpec` chat/tool registry + Mistral v3 / Tekken `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` / `[TOOL_RESULTS]` multi-call parsing & `tool_choice` forcing | **Shipped** |
| **C1.3** | `POST /v1/embeddings` (`float` & `base64`, `mean`/`last` pooling, `dimensions`, unit L2 norm, co-resident `--embed-model` / `VKLLM_EMBED_MODEL`) & stateful `POST/GET/DELETE /v1/responses` (OpenAI Responses API + SSE + `previous_response_id` radix continuation) | **Shipped** |

## Wave C2 — Matrix-Core Decode, Fused MoE & Multi-Vendor Vulkan *(Shipped)*

| Item | Deliverable | Status |
|---|---|---|
| **C2.1** | AMD RDNA & Intel Arc `VK_EXT_subgroup_size_control` (`min <= 32 <= max`, `VkPhysicalDeviceSubgroupSizeControlFeaturesEXT` + `pci.stage.flags`) across `has_coop`, `dp4a`, `nl_sub32`, `subgroup_k`, `PL_KFAST`/`PL_GQAFAST`/`PL_KPREFILL`, and `delta_wy`, plus dynamic `VkCooperativeMatrixPropertiesKHR` tile selection (`CM×CN×CK` specialization constants in `mm_coop.comp`, `VKLLM_COOP_TILE` override) | **Shipped** |
| **C2.2** | Small-batch Matrix-Core verify/decode (`coop_min = 4`, `2` for non-`dp4a` `IQ4_NL`/`KF4`/`Q4_K`/`Q6_K`), fused Vulkan `SwiGLU/GeGLU + Q8Act` (`q8act.comp`), and single-barrier L1-fused CPU MoE (`-fmoe` / `--fmoe` / `--no-fmoe`, `VKLLM_FMOE=0\|1`, default `on`) | **Shipped** |
| **C2.3** | 2-class Class-LRU expert cache (`ec_pol = 3`: probation vs protected specialists with stale demotion), `expert_hit_pct` in CLI stats & `--bench` JSON/Markdown, default-on MTP/DFlash depth autotuning, and sampled `gpu_chain` decode (GPU Top-K/Top-P & GPU Gumbel-Max chaining) | **Shipped** |

## Wave C3 — Unified Composable Memory & Cross-Client Prefix Cache *(Shipped)*

| Item | Deliverable | Status |
|---|---|---|
| **C3.1** | Composable 3-Tier Block KV (`VRAM -> Tier-2 Host RAM (--kv-ram-mb) -> Tier-3 Async NVMe worker`): `--kv-ssd` now keeps Vulkan GPU execution active, supports byte-exact `gpu_state_layer` snapshot save/restore (`SrvRadix`, `/v1/sessions`), and supports `gpu_vkv_truncate` speculative rollback (`AutoCopy` / `self_spec`) | **Shipped** |
| **C3.2** | Cross-Client Content-Hashed Radix (`SRV_RADIX_NODES = 32`, `NL_RADIX_NODES = 32`, 256-token chained block hashing, `base_end` + 4K recurrent interior checkpoints preserving DeltaNet/Mamba/GDP state, and GPU device-to-device `model_copy_seq_prefix` cross-slot KV cloning in `--max-slots` continuous batching; telemetry in `/health`) | **Shipped** |
| **C3.3** | Hadamard outlier-rotated 8-bit KV cache (`--kv-type q8_had`, `HAD64` on `Q/K/V` in `qkprep`/`qkprep32`/`attn` + CPU AVX2/NEON `KV_Q8` kernels, `KL < 0.001` at half the size of `f16`) & `WT_EXL3` 2-bit/3-bit trellis cold experts in `--slim-moe` (`--cold-quant exl3\|exl3_3b\|exl3_mix`) | **Shipped** |

## Wave C4 — Direct GGUF Fast-Path, Real-Weight Certs, Metal & 2-GPU Split *(Shipped)*

| Item | Deliverable | Status |
|---|---|---|
| **C4.1** | Full Direct GGUF Fast-Path (`GG_TENSORS_CAP=8192`, `48 GiB` arena): direct `-m model.gguf` for `Q2_K`–`Q6_K`, `Q4_1`/`Q5_0`/`Q5_1`, `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`, zero-copy `MXFP4`, `NVFP4`, and 3D MoE GGUF (`qwen2moe`, `qwen3moe`, `mixtral`, `gemma4`) with automatic `ffn_gate_exps` + `ffn_up_exps` fusion and Vulkan GPU Class-LRU hot-expert cache (`19/19` `--gpu-check` parity + real `LFM2-350M-Q4_K_M` & `BitNet-2B I2_S`) | **Shipped** |
| **C4.2** | Real-Weight Certifications & Zero-VRAM-Leak Test: real 16-layer MLA `BarraHome/llama3_2-1b-deepseek` (`52/52` `0.032` `--gpu-check`, `735.5` prefill / `103.6` decode tok/s, `PPL 45.34`) + `DeepseekV3` MLA MoE (`hdm<=1024` GPU unlock, optional `kv_a_layernorm`), real 24-block ViT Vision on `OCC-4B-q8.vklm` via CLI `--vision on --image` (`0.3 s` encode, `921.5` prefill / `42.4` decode tok/s) and `--serve` OpenAI `data:image/png;base64` (fixing a Windows `suffix_im` double-free), plus automated `--vram-leak-check [--cycles N]` (`0` leaked allocs/bytes, `+0.00 MiB` steady driver delta across `.vklm`, `.gguf`, and `--gpu-split`) | **Shipped** |
| **C4.3** | macOS Metal Single-Buffer Replay (`METAL_DECODE_LAYERS_MAX=128`, default `~1` submit/tok single `MTLCommandBuffer`, cached `DecodeReplayPlan` with `replay_hits` & `submits_per_run`) and 2-GPU Vulkan Layer Split (`--gpu-split R0,R1` / `DEV0:R0,DEV1:R1`, `VKLLM_GPU_SPLIT`, `gpu_plan_range` dual-handle pipeline; RTX 4060 `--gpu-split 0:1,0:1` `--gpu-check` `0.036` `53/56`, identical greedy output, `0` leaked VRAM) | **Shipped** |
