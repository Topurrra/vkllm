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

## Wave C1 — Structured Output Grammar & Agent Protocol Parity *(Next)*
- **C1.1 Native C23 GBNF & JSON-Schema Masker (`--grammar`, `--json-schema`, `response_format`):** Zero-dependency pushdown automaton masking invalid token logits before CPU/GPU sampling on `/v1/chat/completions` and `/v1/messages`.
- **C1.2 Table-Driven Chat/Tool Parsers + Mistral `[TOOL_CALLS]`:** Load model chat templates and unify tool parsing across Qwen, Gemma, Llama, Nemotron, and Mistral.
- **C1.3 `/v1/embeddings` & `/v1/responses`:** Co-resident compact embedding model under one memory budget alongside chat + JEV + TinyASR, plus OpenAI Responses API adapter.

## Wave C2 — Matrix-Core Decode, Fused MoE & Multi-Vendor Vulkan
- **C2.1 AMD RDNA & Intel Arc Subgroup-Control + Dynamic `coopmat` Tiles:** Honor `VK_EXT_subgroup_size_control` (`min <= 32 <= max`) across `dp4a`, `nl_sub32`, and `subgroup_k` in `src/gpu_vk.c`, and query driver `VkCooperativeMatrixPropertiesKHR` tile sizes dynamically.
- **C2.2 Small-Batch Matrix-Core Verify/Decode (`T = 2..8`) + Fused MoE (`-fmoe`):** Accelerate MTP/DFlash/tree verify and `--max-slots` decode on Tensor Cores / WMMA / XMX, plus fused `Gate+Up+SwiGLU+Down` MoE kernels on AVX2/AVX-512/NEON and Vulkan.
- **C2.3 Class-LRU Expert Cache + Spec Depth Autotune + Sampled GPU Chaining:** Report `expert_hit_pct`, auto-tune draft depth from rolling acceptance rate, and extend `gpu_chain` to sampled decode via GPU Gumbel sampling.

## Wave C3 — Unified Composable Memory & Cross-Client Prefix Cache
- **C3.1 Composable 3-Tier Block KV (`VRAM -> RAM -> Async NVMe`):** Replace CPU-only `kv_ssd` with a composable block manager that keeps GPU execution, prefix caching, sessions, and speculation active.
- **C3.2 Cross-Client Content-Hashed Radix:** Share identical system/tool prompt blocks across concurrent HTTP clients while preserving DeltaNet/Mamba recurrent checkpoints.
- **C3.3 Hadamard `q8_had` KV + `WT_EXL3` Cold Tail in `--slim-moe`:** Outlier-rotated 8-bit KV (`KL < 0.001`) and 2-bit trellis cold experts paired with Q4 hot VRAM experts.

## Wave C4 — Direct GGUF Fast-Path, Real-Weight Certs, Metal & 2-GPU Split
- **C4.1 Full Direct GGUF Fast-Path:** Direct loading for `Q2_K`–`Q6_K`, `IQ2`–`IQ4_XS`, `MXFP4`, `NVFP4`, and MoE GGUF with hot-expert cache.
- **C4.2 Real-Weight Certifications:** Certify real DeepSeek MLA weights, 1 end-to-end Vision tower (`Qwen3.5-VL` / `OCC-4B`), and automated model load/unload zero-VRAM-leak tests.
- **C4.3 macOS Metal Single-Buffer Replay (`~1` submit/tok) & 2-GPU Vulkan Layer Split (`--gpu-split`).**
