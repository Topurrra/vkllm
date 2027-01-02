# Supported Models in `vkllm`

Use the [Phase 1.7 validation matrix](docs/PHASE_1_VALIDATION.md) for backend scope, actual device evidence and outstanding comparisons.

**Verification Tiers:**
- **Owner-Verified (RTX 4060):** Real weights downloaded, converted/loaded, and benchmarked end-to-end on the reference RTX 4060 8 GB + i9-14900KF desktop.
- **Parity-Tested (Synthetic):** Full CPU-vs-Vulkan kernel math (`--gpu-check`) and converter verified on synthetic architecture fixtures; full real-weight certification pending.
- **Experimental / Unverified:** Code path exists in-tree, not yet certified end-to-end on real production weights.

**Experimental v4 models.** [Nemotron 3.5 Lightning 30B A3B NVFP4](docs/NEMOTRON_LIGHTNING.md) and **Nemotron-Cascade-3-30B-A3B** *(BF16 -> NVFP4 v4, owner-verified RTX 4060 `M11.2`: `effort=none/high`, forced `tool_choice`, AutoCopy `42.6 tok/s`, `NlRadix` `267/290` cached, `/v1/sessions` `59.8 ms`, `MEMORY_NATIVE match=1`)* plus [DiffusionGemma 26B A4B it](docs/DIFFUSIONGEMMA.md) use unified version 4 `.vklm` files and the standard `-m MODEL.vklm` workflow. Lightning supports chat, interactive history, full 52-layer Vulkan acceleration with `16×16×16` Tensor-Core prefill, end-to-end native `--solospec DIR` + 19-tensor `LiteTree` speculative decoding (greedy & lossless sampled), `NlRadix` multi-branch HTTP prefix caching + typing prefill, `<think>` effort streaming, and `< 30 ms` `/v1/sessions` persistent disk sessions across cold server restarts *(owner-verified RTX 4060 `M8.1`–`M8.4`: `562` warm NVFP4 slots, 4.2K Tensor-Core prefill `305.1–346.8 tok/s`, SoloSpec `4..8`-node tree up to `47.1 tok/s` greedy / `46.6 tok/s` sampled, `9.5 ms` `NlRadix` restore, `29.86 ms` cold-restart session load with bit-exact parity; `--gpu 0` for CPU, `--gpu 0 --gpu-head 1` for head-only)*. DiffusionGemma accepts one user turn with a fixed block schedule. Legacy `.vktxt` packages remain readable with `--text-cpu`. Decision and Fast-dLLM are separate models.

**Current source builds.** [Sabi-Noema LoopRes](docs/LOOPRES.md) has an opt-in raw CPU path. Older single-pass conversions lack its trained router. The [NVIDIA SoloSpec integration](docs/SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) supports both offline `--solospec-check` validation and live greedy `--solospec DIR` generation on Nemotron Lightning. Use [package identification](docs/UNIVERSAL_ARCHITECTURE.md#package-identification) before planning.

---

## Currently Supported

| Model Family | Variants / Examples | CPU | Vulkan GPU | Tensor Core Prefill | Speculative Decoding | Extra Features | Pre-converted (`.vklm`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Qwen4-35B-A3B** *(MoE + DeltaNet + Engram)* | Base, Heretic, Swift | Yes | Yes *(40 dense + hot-expert cache)* | Yes *(16+ tok)* | MTP + DFlash2 | SSD Engram, Vision *(CLI + `--serve` base64 OpenAI/Anthropic & Web Studio, Implemented / unverified)*, Control Vectors, Q4 / KF4 / Q3 / IQ2mix | [Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM) |
| **Qwen3.5 / Qwen3.6** *(Dense & MoE)* | `0.8B`, `2B`, `4B`, `9B`, `27B`, `35B-A3B` (Base / Heretic; *35B RTX 4060 verified: default INT8 `dp4a` + `M6.1` syntax drafting up to `78.2 tok/s` warm decode, `M7.3b` 4.4K prefill **`802.1 tok/s`**, `M6.2` `SrvRadix` `13.2×` TTFT*) | Yes | Yes | Yes *(16+ tok)* | MTP + DFlash + `M6.1` syntax/indent | Vision *(24-block ViT owner-verified RTX 4060 `C4.2` on `OCC-4B-q8.vklm`: CLI `--vision on --image` `0.3 s` encode, `921.5` prefill / `42.4` decode tok/s + `--serve` OpenAI `data:image/png;base64` HTTP `200`)*, MCP Tools, Control Vectors, KF4 (`--dense kf4`, CPU decode) | [Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM) |
| **Nemotron 3.5 Lightning & Cascade-3** *(Mamba-2 + GQA + NVFP4 MoE, 30B-A3B)* | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` & `nvidia/Nemotron-Cascade-3-30B-A3B` *(RTX 4060 verified `M11.2`: `effort=none/high`, forced `tool_choice`, AutoCopy `42.6 tok/s`, `NlRadix` `267/290` cached, `/v1/sessions` `59.8 ms`)* | Yes | Yes *(52-layer Vulkan backbone + `512`-tok prefill + Zipf warm NVFP4 expert sidecar + dual-queue `xfer_sem[2]` DMA + L2-fused FMA/`4×8` AVX2 + Smart Auto `NL_VNNI` cold experts + GPU 131K argmax; RTX 4060 verified: 562 slots, 4.2K prefill **`305.1–378+ tok/s`**, `4.7 → 61.8+ tok/s` SoloSpec)* | Yes *(16+ tok, M8.3)* | Native `SoloSpec` + 19-tensor `LiteTree` (`--solospec DIR`, Lightning) + Zero-weight `TokenDraft` `T<=4` (`M6.3`, Lightning & Cascade-3) | Unified v4 `.vklm`; native zero-Python C23 `--convert` (Lightning NVFP4 + Cascade-3 BF16→NVFP4 + `NLT1`, `M11.3`), `NlRadix` 16-node HTTP prefix cache + `/v1/chat/prefill` + `<think>` effort streaming, `< 30 ms` `/v1/sessions` `NLSTATE1` disk sessions, native OpenAI/Anthropic `tools` + forced `tool_choice` + JSON mode + Smart Context Shift, `--gpu -1`/`99`, `--solospec-check`, `--serve` | Native C23 `vkllm --convert` (zero Python) |
| **Qwen3-MoE / Qwen2-MoE / Mixtral** *(`Qwen3MoeForCausalLM` / `Qwen2MoeForCausalLM` / `MixtralForCausalLM`)* | `Qwen3-Coder-30B-A3B-Instruct` *(owner-verified RTX 4060: 4.4K prefill **`845.4 tok/s`**, **`48.5 tok/s`** warm decode)*, `Qwen3-30B-A3B`, `Qwen2-MoE`, Mixtral *(Implemented / unverified)* | Yes | Yes *(dense layers + default INT8 `dp4a` + persistent warm hot-expert cache)* | Yes *(16+ tok)* | Zero-VRAM `AutoCopy` + `M6.1` syntax/2-gram + GPU `--draft` Hybrid | Native C23 `--convert` from `.gguf` (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `Q3_K`, `Q2_K`, `BF16`/`F16`/`F32`) or `safetensors` into pre-transposed `WT_RP_*` `.vklm`; ChatML + Qwen `<tool_call>` tools; Web Studio 1-click HF `.gguf`/`.safetensors` download & auto-convert | Auto-convert from HF `.safetensors` / `-GGUF` |
| **Superintelligence 1** *(`reasoning_lm` / `superintelligence`, dense Value-Residual)* | `plasmova/Superintelligence-1` & `plasmova/Superintelligence-1-GGUF` (73M, *owner-verified RTX 4060*) | Yes | Yes *(all 20 layers + `S_V0` Value Residual)* | Yes *(16+ tok)* | Zero-VRAM `AutoCopy` *(RTX 4060 verified: 440–982 tok/s decode, 12,962 tok/s prefill)* | Native C23 `--convert` from `.gguf` or HF `.safetensors` (preserves `WT_Q8` for sub-1B/F16 sources); dual NeoX local/global RoPE, 1024 SWA, FP32 scalar attention gate, sandwich post-norms, 30.0 logit softcap, `CHAT_KIND_PHI3` with automatic `Reasoning effort` mapping (`--effort none\|low\|medium\|high`) | Auto-convert from HF `.safetensors` / `-GGUF` |
| **JEV (Decision Models)** | `autotrust/JEV-9B` (`Qwen3.5-9B` + merged LoRA + decision head) | Yes | Yes | Yes *(all decisions)* | N/A *(single-pass)* | `--decide` JSON probabilities (`noul`, `choice`, `score`) | [Topurrra/JEV-9B-VKLM](https://huggingface.co/Topurrra/JEV-9B-VKLM) |
| **Inkling-2-Mini** *(looped MoE, 26B)* | `inkling2_loop`: `OBLITERATUS/Inkling-2-Mini-OBLITERATED` (IQ4_NL GGUF) | Yes *(zero-malloc stack jobs + MT SiTU/gate/softcap, M9.2)* | Yes *(all 24 layers per pass: `inkattn32` 32-lane subgroup attention + GPU `lm_head` + default `--lut auto` FLUTE32 + async copy queue + coalesced `ew op=17/18` MoE prefill + hot-expert cache, M9.2–M11.1)* | Yes *(16+ tok: dense matmuls + the prompt chunk's routed experts, streamed and grouped)* | AutoCopy 4-tok conv rollback (`M10.1`) | Native zero-Python C23 `--convert --quant iq4nl` (multi-shard `-00001-of-000NN.gguf` + lossless `WT_IQ4NL`, `M11.3`), per-visit KV + conv state, persistent `/v1/sessions` & `SrvRadix` snapshots (`M9.2`), attention residuals, relative-position attention with sinks, SiTU MoE, Inkling chat template, `ink_passes` (loop-core depth, e.g. 4 = Inkblot-2-mini) | Native C23 `vkllm --convert` |
| **Llama-style dense** *(`LlamaForCausalLM`, `MistralForCausalLM`)* | `MiniCPM5-1B` / `-2B`, Llama 3.x (`3.2-1B-Instruct` tested), SmolLM2 (`135M`, `1.7B` tested), TinyLlama-1.1B-Chat (tested), Llama 2 / Mistral 7B (tokenizer and chat format tested, weights not run) | Yes | Yes *(all layers; long-context decode split over the positions)* | Yes *(16+ tok, incl. direct GGUF `Q4_K`/`Q6_K`)* | SoloSpec + Zero-VRAM `AutoCopy` *(Implemented / unverified)* | Tied embeddings, q/k/v/o + MLP biases, `rope_scaling` default / linear / llama3 / yarn / dynamic / longrope, sliding-window attention (Mistral), SentencePiece tokenizers, ChatML / Llama-3 / Mistral / Llama-2 / Zephyr chat formats (+ default system prompt), tools (MCP) in the MiniCPM5, Llama 3.1+, and Mistral `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` formats (`C1.2`), `draft_model` = a small `.vklm` of the same family, `kv_type`, `--serve`; no Gemma / Unigram tokenizers | — |
| **Gemma 4** *(text path; `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` / `gemma4_unified` / `gemma4` GGUF)* | `E2B` and `12B` (real weights verified), `E4B`, `31B`, and **`26B-A4B (MoE)`** *(CPU + Vulkan + direct `.gguf` + C23 `--convert` verified on synthetic fixtures `0.000`–`0.001` diff, `174/174`)* | Yes *(SWA KV ring buffer `-63%..-88%` KV RAM)* | Yes *(all layers + SWA KV ring buffer `-60%..-64%` VRAM + parallel dense/routed MoE GeGLU)* | Yes *(16+ tok)* | Zero-VRAM `AutoCopy` *(Implemented / unverified)* | Sliding (512 / 1024) + global layers with **SWA KV Ring Buffer** (`VKLLM_SWA_RING=1`, `M11.4`), 512-wide heads and proportional RoPE, unscaled attention, q/k/v norms, post norms + layer scalar, GeGLU dense & MoE (`router.scale`, `per_expert_scale`, sandwich norms), logit soft-cap, keys = values (12B / 31B), per-layer embeddings + shared KV (E-models), **direct `gemma4` `.gguf` loading** & **zero-Python C23 `--convert`** (`M11.3`/`M11.4c`), `<|turn>` chat with `effort = on` thinking, native `<tool_call>` tools (`M9.3`), `/v1/sessions` SWA ring persistence, `kv_type`, `--serve`; no vision / audio | Native C23 `vkllm --convert` or direct `.gguf` |
| **MiniCPM5-15B** *(MoE, full attention)* | `MiniCPM5-15B-A2.5B` | Yes | Yes *(28 layers' dense part + hot-expert cache)* | Yes *(16+ tok)* | Zero-VRAM `AutoCopy` *(Implemented / unverified)* | Sigmoid router + score bias + routed scale, dense layer 0, no q/k norm, ungated shared expert | — |
| **DeepSeek-V2 / V3 / R1 & LlamaMLA** *(Absorbed-Latent MLA Dense & MoE)* | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_r1`, `llamamla` (HF `.safetensors`) & `deepseek2` `.gguf` *(owner-verified RTX 4060 `C4.2`: 16-layer trained `BarraHome/llama3_2-1b-deepseek` **`52/52`** `0.032` `--gpu-check`, **`735.5`** prefill / **`103.6`** decode tok/s, `PPL 45.34`; plus `DeepseekV3` MoE+MLA `q_lora`+`kv_lora` Vulkan upload)* | Yes | Yes *(Vulkan `mla_attn.comp` absorbed latent KV up to `hdm<=1024` + optional `kv_a_layernorm` + hot-expert cache)* | Yes *(16+ tok dense/MoE)* | Standard decode | Single-head FP16 latent KV cache `[c_kv, k_pe]` (`L->nkv=1`), matrix-absorbed `k_b_proj`/`v_b_proj`, interleaved & NeoX-converted RoPE + YaRN `mscale` / `query_pre_attn_scalar`, grouped top-k sigmoid/softmax router (`n_group`/`topk_group` + `e_score_correction_bias`), dense early layers (`first_k_dense_replace`), shared experts, zero-Python C23 `--convert` (`M12.3`/`C4.2`) | Native C23 `vkllm --convert` |
| **Muse-Glimmer-1.5-30B** *(Dense + Native `WT_EXL3` 2-Bit Trellis)* | `muse_glimmer` / `muse_glimmer_text` (Standard BF16 & Ora `qtip_trellis` `mul1` `~6.6 GB`; *synthetic BF16 `0.033` `160/174` & Ora EXL3 `0.001` `174/174` `--gpu-check` verified*) | Yes | Yes *(Vulkan `exl3_gemv.comp` `mul1` + `FWHT-128`, 100% VRAM-resident 30B dense on 8 GB GPUs)* | Yes *(dense BF16/Q4/Q8)* | Standard decode | Native `WT_EXL3` (`k2=3..6`) & `HAD128_IQ2_XXS` embeddings, `embed_rms_norm`, full-width `attn_gate`, `post_norm_eps=1e-8`, `muse_out_mul` + softcap, NoPE full layers, Harmony chat (`CHAT_KIND_MUSE=7`), zero-Python C23 `--convert` (`P3.1`) | Native C23 `vkllm --convert` |
| **Mistral-5 NemoChonk** *(`Nano-95B-A7B` & `Flash-422B-A24B`)* | `NemoChonk-Nano-95B-A7B-Preview`, `NemoChonk-Flash-422B-A24B-Preview` (*synthetic 5-block GDP+DSA+3-stream+MXFP4 MoE `--gpu-check` verified across all 5 VRAM/hybrid/partial-offload modes: `0.003` GPU-vs-CPU MoE `153/153`*) | Yes *(multi-threaded `WT_MXFP4` mmap streaming)* | Yes *(Vulkan `gdp_step.comp` 3-Householder GDP + `nc_ops.comp` DSA sparse MQA + 3-stream `wide_residual` + VRAM/CPU hybrid `WT_MXFP4` MoE)* | Yes *(dense + latent projections)* | Standard decode | Native `tekken.json` (`n4-v6` 262K BPE), streaming `< 64 MB` C23 `--convert` (`params.json` + `consolidated-*.safetensors`), `[M*][-E]?` block folding, block-32 `WT_MXFP4` (`UE8M0`/`E2M1`) + `FP8_E4M3` dense, `dsa.sharing="full"`, clamped `squared_relu`, `NORMALIZED_SIGMOID` 512-expert latent MoE (`P3.2`), Tekken `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` tool calling (`C1.2`) | Native C23 `vkllm --convert` |
| **[SoulX-FlashHead Lite](docs/FLASHHEAD.md)** *(experimental)* | 1.3B Lite with pinned Wav2Vec2 and LTX VAE | Implemented | Eligible projections. Optional attention, FFN, convolution and FP16 products | N/A | N/A | `--animate`, portrait + WAV to AVI, optional persistent API. [UHD 620 reference result](docs/FLASHHEAD.md#owner-baseline-on-intel-uhd-620). New options unmeasured. | Local conversion to v5 |
| **[SoulX-FlashHead Pro](docs/FLASHHEAD.md#pro-with-the-wan-decoder)** *(experimental)* | Pinned Pro DiT, Wav2Vec2 and Wan 2.1 VAE | Implemented, awaiting owner parity | Shared eligible projections and optional fused operations | N/A | N/A | Same `--animate` and [loopback routes](docs/VIDEO_DEPLOYMENT.md). No measured performance. | Local v5 conversion with `--fh-variant pro` |
| **[Georgian FastConformer](docs/ASR.md)** *(experimental)* | Pinned lukab conversational and NVIDIA final Georgian RNN-T | Native, awaiting parity | Eligible projection operations | N/A | N/A | `--transcribe` and [synchronous API](docs/NATIVE_SERVICES.md). No live Georgian partials. | `tools/convert_asr.py` to v5 AS01 or AS02 |
| **[GigaAM Multilingual v2](docs/GIGAAM.md)** *(experimental)* | Pinned formatted head, `ka`, `en`, `ru` | Native F32 | Eligible projections | N/A | N/A | `--transcribe` or HTTP, one explicit language and one span up to 30 seconds | `tools/convert_speech.py gigaam` to v5 GA01 |
| **[OmniVoice Georgian](docs/OMNIVOICE.md)** *(experimental)* | Pinned voice and Higgs Audio V2 decoder | Native F32 | Eligible projections | N/A | N/A | `--synthesize` or HTTP, Georgian default voice to mono WAV | `tools/convert_speech.py omnivoice` to v5 OV01 |
| **[TinyASR 75-Language](docs/TINYASR.md)** *(native C23)* | INT4 Zipformer2 & Zapformer v10 (`.tzf`/`.tzf.gz`, ~30–38 MiB), Silero VAD, `tinylid` (78 langs), `tinypar` | Native C23 SIMD (`AVX-VNNI`/`AVX2`/`NEON`), oracle-verified (`55×` realtime) | CPU-only (keeps LLM VRAM free) | N/A | N/A | `--transcribe`, `--partial` streaming + `eou`, `--asr-check`, `--serve` Web Studio live Mic | Direct `.tzf` / `.tzf.gz` (`TelegramMessenger/TinyASR`, Apache-2.0) |

---

## Model file routes

| Route | Status | What is admitted |
|---|---|---|
| Local dense LFM2 `.gguf` | Experimental CPU and Vulkan, owner parity pending | [Single-file v3 LFM2](docs/LFM2.md) with canonical 65,536-entry BPE, gated short convolution, normalized grouped attention and dense SwiGLU. Raw text, built-in chat formatting and text serving. No MoE, vision or drafts. |
| Local LFM3-1.7B `.gguf` | Experimental CPU and Vulkan, owner parity pending | [Liquid text](docs/LFM2.md) with the 128,000-entry BPE, gated global and sliding attention, short convolution and post norms. Raw, ChatML, thinking control and text serving. No multimodal, tools or drafts. |
| Native v1/v2 `.vklm` and legacy `.q4pc` | Established text and decision routes | Feature support varies by family above, weight layout and execution device. |
| Native v3 `.vklm` | Opt-in dense pilot | Restricted manual CPU text route. See [quantization limits](docs/QUANT_MIX.md). |
| Native v4 `.vklm` | Experimental CPU & Vulkan text | [Lightning](docs/NEMOTRON_LIGHTNING.md) chat with full 52-layer Vulkan acceleration, `--solospec DIR` greedy `LiteTree` speculation, or optional output-head offload; or [DiffusionGemma](docs/DIFFUSIONGEMMA.md) CPU single turn. |
| Native v5 `.vklm` (`FH01`, `FH02`) | Experimental portrait animation | [Lite and Pro](docs/FLASHHEAD.md). Put `--animate` first. Video has its own `--auto`, diagnostics and separate HTTP service. Outside text setup, chat and `--pull`. No general text-to-video support. |
| Native `.tzf` / `.tzf.gz` (`TZF1`–`TZF7`) | Multilingual speech recognition (`TinyASR`) | `--transcribe` and `--serve` (`POST /v1/audio/transcriptions`, Web Studio live `Mic`) with auto-discovered `silero_vad.onnx[.gz]`, `tinylid.bin[.gz]`, `tinypar.tpar[.gz]` | [TinyASR guide](docs/TINYASR.md) |
| Native v5 `.vklm` (`AS01`, `AS02`, `GA01`, `OV01`) | Experimental recognition or synthesis | `--transcribe` for [FastConformer](docs/ASR.md) and [GigaAM](docs/GIGAAM.md). `--synthesize` for [OmniVoice](docs/OMNIVOICE.md). Also auto-discovered by `--serve` (`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`) and Web Studio `Mic`/`Speak`. [Service limits](docs/NATIVE_SERVICES.md). |
| Native v6 `.vklm` (`LR01`) | Experimental raw CPU, owner parity pending | [Pinned Sabi-Noema-1.5](docs/LOOPRES.md) only. One literal prompt with `--loopres -m FILE --raw -p TEXT --gpu 0`. No Auto, profile, GPU, serving, cache reuse or speculation. |
| Local Llama-3, Mistral, **Mixtral**, Qwen2/Qwen3, **Qwen2-MoE/Qwen3-MoE**, SmolLM2, BitNet, and **Gemma 4** `.gguf` | CPU and Vulkan GPU | [Single-file v3 fast-path](docs/PHASE_B.md#w23--gguf) (`C4.1`, `19/19` GPU parity): `F32`/`F16`/`BF16`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`, `TQ1_0`/`TQ2_0`/`I2_S`, zero-copy `MXFP4`, and `NVFP4`, including **3D MoE GGUF** (`qwen2moe`, `qwen3moe`, `mixtral`, `gemma4`) with automatic `gate_exps`+`up_exps` fusion and Vulkan hot-expert cache. Supports Vulkan GPU offload, `--gpu-split`, SWA KV ring buffer, `fast_scores`, `prefix_cache`, persistent `/v1/sessions`, `--auto`, `--serve`, and automatic chat templates; base models without a chat template require `--raw`. |
| Inkling-2-Mini IQ4_NL `.gguf` | Native C23 `--convert` | `vkllm --convert Inkling-2-Mini-00001-of-000NN.gguf inkling.vklm --quant iq4nl` (multi-shard auto-discovery + lossless `WT_IQ4NL`, zero Python). |
| GGUF control vectors | Separate existing feature | The existing control-vector reader is not an executable-model loader. |

See the [Wave 14 owner guide](docs/FULL_GUIDE.md#wave-14-direct-gguf-and-architecture-assessments) before choosing an artifact. A quantization name or `.gguf` suffix alone does not establish compatibility.

---

## Wave 14 assessments (not runnable backends)

| Artifact / path | Verdict | Blocking contract |
|---|---|---|
| Alpie Seed text GGUF | Assessed; unsupported | Qwen3.5-9B DeltaNet/full-attention hybrid, different tokenizer. The [directory inspector](docs/PHASE_B.md) can inventory files independently of runtime support. |
| Alpie Seed text + F16 mmproj | Assessed; unsupported | The publisher pairs the files, but exact projector tensors, preprocessing, feature insertion and multimodal positions are not verified for vkllm. |
| NVIDIA Nemotron 3.5 Decision 8B NVFP4 | Assessed; unsupported, no verified CPU fallback | A noncausal Ministral3 Safetensors encoder, mixed NVFP4/FP8, and decision labels/readout distinct from JEV. JEV `/v1/decide` is unchanged. |
| V-JEPA and VL-JEPA | [Assessed; text loader parked](docs/JEPA_COMPATIBILITY.md) | Visual latents are not generated text. The reviewed VL-JEPA uses a separate constrained text readout; no validated general-chat decoder and artifact contract. |
| Fast-dLLM v2 1.5B | [Assessed; prototype on hold](docs/BLOCK_DIFFUSION.md) | Target-only block diffusion needs its reference masks, refinement, commit and cache rules. It is not a DFlash drafter. |
| Spark-X2.6-4B or Spark with DSpark | [Assessed; both unsupported](docs/SPARK_DSPARK.md) | Spark-specific architecture and tokenizer; DSpark needs a separate coupled verifier. External GPU numbers do not qualify either path. |

---

## Roadmap & Remaining Kernel Tuning

All **`M0–M12.3`** milestones, **LUT Execution Layer (`L0–L5`)**, **TinyASR (`A1–A4`)**, **Tracks `P2–P3`**, **Web Studio v2 (`v1.19.0`)**, **Model Lab (`ML0–ML5`, `v1.20.0`)**, and **Competitive Waves `C0–C4`** (AGPL-3.0, `--bench`, `--vram-limit`, GBNF/JSON-Schema PDA masking, Mistral `[TOOL_CALLS]`, `/v1/embeddings`, `/v1/responses`, multi-vendor `subgroup_size_control` + dynamic `coopmat` tiles, `-fmoe`, Class-LRU `expert_hit_pct`, MTP/DFlash depth autotune, sampled `gpu_chain`, composable 3-tier `VRAM -> RAM -> Async NVMe` block KV, cross-client content-hashed Radix, `--kv-type q8_had`, `WT_EXL3` cold tail in `--slim-moe`, full direct GGUF fast-path with i-quants/MXFP4/MoE hot-expert cache, certified real-weight Vision & DeepSeek MLA, `--vram-leak-check`, macOS Metal single-buffer replay, and 2-GPU `--gpu-split`) have shipped and are owner-verified on RTX 4060 8 GB. See [INFERENCE_ROADMAP_M0_M6.md](docs/INFERENCE_ROADMAP_M0_M6.md), [MODEL_LAB_ROADMAP.md](docs/MODEL_LAB_ROADMAP.md), and [COMPETITIVE_ROADMAP.md](docs/COMPETITIVE_ROADMAP.md) for the full milestone record.

| Model | Architecture | Status |
| :--- | :--- | :--- |
| **Inkling-2-Mini** *(GPU, CPU & sessions)* | `inkling2_loop` | Verified (`M9.2`, RTX 4060 **`18.3 tok/s`** warm decode, `+10.9%` over `llama.cpp` `16.5 tok/s`): `inkattn32` 32-lane warp subgroup attention (16 → 3 barriers/tile), decode `dp4a`, async copy queue (`xp_async`), coalesced `ew op=17/18` MoE prefill, stack-allocated CPU jobs + multi-threaded SiTU/gate/softcap, persistent `/v1/sessions` & `SrvRadix` snapshots; `ink_passes` overrides loop-core depth (4 = Inkblot-2-mini). |

---

## Converting Any Supported Model

The examples below cover selected text families. For local `.gguf` files (including multi-shard `-00001-of-000NN.gguf` Inkling-2 `IQ4_NL` and Gemma 4 dense/MoE) or Hugging Face `safetensors` folders (including Nemotron 3.5 Lightning NVFP4, Nemotron-Cascade-3 BF16→NVFP4 v4, and Gemma 4 MoE), convert directly with zero Python dependencies using the built-in C23 converter:

```powershell
vkllm --convert C:\Downloads\Qwen3-8B-Instruct model.vklm --quant q4
vkllm --convert C:\Downloads\NVIDIA-Nemotron-Cascade-3-30B-A3B nemotron-cascade-3.vklm
vkllm --convert C:\Downloads\Inkling-2-Mini-00001-of-00004.gguf inkling-2-mini.vklm --quant iq4nl
vkllm --convert C:\Downloads\gemma-4-26B-A4B-it gemma4-26b-a4b.vklm --quant q4
```

Use the [v4 text instructions](docs/FULL_GUIDE.md#nemotron-lightning-and-diffusiongemma) for Lightning or DiffusionGemma. [FlashHead conversion](docs/FLASHHEAD.md#convert-existing-weights) takes three local checkpoints. Each route validates its own inputs.

```powershell
python tools\convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm --dense q4
```

Llama-style models (`LlamaForCausalLM`) convert the same way:

```powershell
python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8
python tools\convert.py --download meta-llama/Llama-3.2-3B-Instruct llama-3.2-3b.vklm --dense q4   # gated: hf auth login first
```

Inkling-2-Mini is converted from its llama.cpp GGUF (there are no Hugging Face safetensors for the abliterated model):

```powershell
python tools\convert.py --gguf Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf --experts iq4nl --dense iq4nl inkling-2-mini-q4.vklm
```

Or from a local Hugging Face folder (`--hf-dir`):

```powershell
python tools\convert.py --hf-dir path\to\hf_model model.vklm --dense q4
```
