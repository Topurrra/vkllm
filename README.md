# vkllm

[Website](https://topurrra.github.io/vkllm/) · [Full Guide](docs/FULL_GUIDE.md) · [Model Lab](docs/MODEL_LAB_ROADMAP.md) · [Settings](docs/SETTINGS.md) · [Supported Models](SUPPORTED_MODELS.md) · [Roadmap](docs/INFERENCE_ROADMAP_M0_M6.md) · [LUT Engine](docs/LUT_EXECUTION_LAYER.md) · [TinyASR](docs/TINYASR.md) · [Releases](https://github.com/Topurrra/vkllm/releases)

**vkllm** is a standalone native C23 + Vulkan LLM inference engine for Windows, Linux, and macOS (x64 & ARM64). It runs dense, hybrid Mamba/DeltaNet/GDP, 30B–35B MoE, 30B 2-bit trellis dense, and 95B–422B frontier MoE models on consumer 8 GB GPUs—with zero CUDA, Python, PyTorch, or ONNX Runtime dependencies. It ships as a single executable with a built-in Web Studio UI, OpenAI & Anthropic APIs, native tool calling, persistent disk sessions, 75-language offline speech recognition, and a zero-Python model converter.

## What's new in v1.20.0 (Model Lab ML0–ML5: Eval, Abliteration, Live GPU/CPU LoRA, Franken-Merging, VRAM Auto-Quant, Rollouts & Colab)

Read the full [v1.20.0 release notes](docs/releases/v1.20.0.md) (previous releases: [v1.19.0](docs/releases/v1.19.0.md), [v1.18.0](docs/releases/v1.18.0.md), [v1.17.0](docs/releases/v1.17.0.md), [v1.16.0](docs/releases/v1.16.0.md), [v1.15.0](docs/releases/v1.15.0.md), [v1.14.0](docs/releases/v1.14.0.md), [v1.13.0](docs/releases/v1.13.0.md), [v1.12.0](docs/releases/v1.12.0.md), [v1.11.0](docs/releases/v1.11.0.md), [v1.10.0](docs/releases/v1.10.0.md), [v1.9.0](docs/releases/v1.9.0.md)).

- **Model Lab (`ML0`–`ML5`, CLI + Web Studio `46.4 KB` gzipped):** Deterministic `--eval` scorecards (`ppl`, `coding`, `json`, `think`, `refusal`), 1-click `--abliterate` & `--bake-vector` weight surgery (`0%` runtime overhead), universal CPU & Vulkan GPU runtime `--lora` hot-swap (`250/250` Qwen3.6/Qwen4 DeltaNet modules) + `--merge-lora`, low-RAM streaming `--merge` (`linear`, `slerp`, `task`, `ties`, `dare-ties`, `passthrough` Franken-layers, MoE splices), sensitivity-guided `--vram-target` / `--size-target` auto mixed-bit quantizer, and batched `--rollout` (`grpo`/`dpo`/`sft` + `--verify-cmd`) paired with [tools/colab/vkllm_model_lab.ipynb](tools/colab/vkllm_model_lab.ipynb).
- **Agentic 24K-Prefill Hardening (`OpenCode` / `Claude Code`):** Single-step KV pre-allocation to `prompt_len`, WDDM-safe `KV_BIPHASIC` headroom clamping with graceful HTTP 503 fallback, and immediate SSE role deltas + keepalive heartbeats during long prefills.
- **Included from v1.19.0 & v1.18.0:** Hardened single-binary Preact **Web Studio v2** (multi-drive scanner, searchable Model Hub & Speculative Drafts Hub, 1-click `Continue →` on token-budget turns), Mistral-5 `NemoChonk-Nano-95B-A7B` GPU hot-expert cache (`2.0 s` startup, `8.6–13.4 tok/s`), direct `--convert --quant q2|q3 --hadamard`, direct `BitNet-b1.58-2B-4T` (`I2_S`) GGUF, `128K` Biphasic KV, and 75-language `TinyASR`.

## Quick start

### 1. Get `vkllm`
- **Prebuilt binaries:** Download the asset for your OS from [Releases](https://github.com/Topurrra/vkllm/releases/tag/v1.20.0) and verify with `SHA256SUMS.txt`.
- **Build from source:**
  - **Windows:** run `build.bat` (auto-detects LLVM Clang 19+ with C23 + ThinLTO; falls back to GCC / MSVC).
  - **Linux / macOS:** run `make` (Linux CPU + Vulkan) or `make CC=clang GPU=0` (macOS Apple Silicon CPU; see [macOS workflows](docs/MACOS_WORKFLOWS.md) for optional Metal/Vulkan).

### 2. Get or convert a model
```powershell
# Pull a pre-converted model and auto-configure for your PC
.\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM --auto

# Or convert any local .gguf or HuggingFace .safetensors folder natively (no Python needed)
.\vkllm.exe --convert model.gguf model.vklm --quant q4
```
You can also run supported dense `.gguf` files directly with `-m model.gguf`, or use `--setup` to pick a model and create a hardware profile.

### 3. Chat or launch Web Studio (`--serve`)
```powershell
.\vkllm.exe -m model.vklm                  # interactive CLI chat
.\vkllm.exe -m model.vklm -p "Explain DNS" # single prompt
.\vkllm.exe -m model.vklm --serve          # Web Studio + OpenAI/Anthropic server on http://127.0.0.1:8080
```

## Supported models & RTX 4060 (8 GB) benchmarks

Measured on **NVIDIA RTX 4060 8 GB + Intel i9-14900KF (16 threads, AVX2 + AVX-VNNI) + 64 GB DDR5, Windows 11**.

| Model | Architecture / Quant | Typical Speed (RTX 4060 8 GB) | Highlights |
|---|---|---|---|
| **Qwen3.6-35B-A3B** | Hybrid DeltaNet + Attn MoE (`Q4`) | **~60–78 tok/s** decode · **~771–802 tok/s** 4.4K prefill | Native MTP + syntax drafting, 40/40 GPU dense layers + hot-expert cache |
| **Qwen3-Coder-30B-A3B** | 128-expert MoE (`Q4` / `KF4`) | **~41–49 tok/s** decode · **~845 tok/s** 4.4K prefill | AutoCopy + syntax drafting; `+17%..+23%` decode via `--lut auto|on` on `KF4` |
| **Nemotron 3.5 Lightning & Cascade-3** | 52-layer Hybrid Mamba + MoE (`NVFP4`) | **~43–63 tok/s** decode · **~347–378 tok/s** prefill | Native `SoloSpec` + `LiteTree`, Cascade-3 `effort`/tools/sessions, Tensor Cores, C23 `--convert` |
| **Qwen4-35B-A3B** | Hybrid MoE + SSD Engram (`Q4`/`Q3`/`IQ2mix`) | **~34 tok/s** decode (MTP) · **~420 tok/s** 2K prefill | 11 GB Engram table streamed directly from SSD |
| **Qwen3.5-4B** | Dense (`Q4`) | **~62–178 tok/s** decode · **~1,412–5,187 tok/s** prefill | Fits completely in VRAM; optional GPU DFlash drafting |
| **Inkling-2-Mini 26B** | Looped MoE (`IQ4_NL`) | **~21.5–22.6 tok/s** decode | GPU `lm_head`, `inkattn32`, FLUTE LUT (`+5.9%`), AutoCopy conv rollback |
| **Gemma 4** (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`) | Dense & MoE (`.vklm` & direct `.gguf`) | **18.1 tok/s** (`12B Q4`) · **51–53 tok/s** (`E2B Q4`) | SWA KV ring buffer (`-63%..-88%` KV at 16K), `26B-A4B` MoE, direct `.gguf`, native `<tool_call>` |
| **Llama 3 / Mistral / Mixtral / LFM2-3** | Dense & MoE (`.vklm` & direct `.gguf`) | Hardware-dependent | Direct `.gguf` Tensor-Core prefill, persistent sessions, `--draft` |
| **BitNet / 1.58-bit Ternary** | Native `WT_TQ2` (`TQ1_0`/`TQ2_0`) & direct `I2_S` `.gguf` | **`53.4 tok/s`** decode · **`266.4 tok/s`** prefill (`BitNet-2B I2_S`) · **`584.9 tok/s`** (`SmolLM2-135M TQ2`) | Direct `ggml-model-i2_s.gguf` or lossless `--convert --quant tq2`, `68/68` CPU==GPU parity |
| **DeepSeek-V2 / V3 / R1 & LlamaMLA** | Absorbed-latent MLA (`GFLAG_MLA=32`, `.safetensors` & `deepseek2` `.gguf`) | **`103.6 tok/s`** decode · **`735.5 tok/s`** prefill (`1B 16L MLA`, `52/52` `0.032` diff) | Single-head FP16 latent KV cache `[c_kv, k_pe]`, optional `kv_a_layernorm`, grouped top-k sigmoid router, C23 `--convert` (`C4.2`) |
| **Muse-Glimmer-1.5-30B** | Dense (`WT_EXL3` `~6.6 GB` or `Q2 --hadamard` `10.8 GB`) | **`7.4 tok/s`** decode · **`23.4 tok/s`** prefill (`Q2 --hadamard`, 30/52 GPU layers) | Ora `WT_EXL3` 100% VRAM-resident on 8 GB GPUs (`0.001` diff) or BF16 `--convert --quant q2 --hadamard`, Harmony chat |
| **Mistral-5 NemoChonk** (`Nano-95B-A7B`, `Flash-422B-A24B`) | 3-Householder `GDP` + `DSA` + 3-stream `wide_residual` + 512E `WT_MXFP4` MoE | **`8.6–13.4 tok/s`** decode · **`24.5–29.4 tok/s`** prefill (`Nano-95B`, `2.0 s` load) | `tekken.json` 262K BPE, `562` warm `WT_MXFP4` GPU expert slots in 8 GB VRAM, demand-paged 64 GB RAM / NVMe `mmap` |
| **Superintelligence-1 (73M)** | Dense Value-Residual (`Q4`/`F16`) | **~440–982 tok/s** decode · **~14,377 tok/s** prefill | Full CPU & GPU support, Phi-3 effort control |
| **JEV-9B** | Decision model (`--decide`) | **~122 ms** / short decision | Single-pass calibrated probabilities (yes/no, choice, score) |

See [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md) for the full matrix. Native 75-language speech recognition ([TinyASR](docs/TINYASR.md), `~30–38 MiB` `.tzf.gz`, `55×` realtime CPU with Silero VAD, `tinylid`, `tinypar`, and live Web Studio Mic) and experimental speech synthesis / talking-portrait video (`--animate`, SoulX-FlashHead) are documented in [docs/TINYASR.md](docs/TINYASR.md), [docs/NATIVE_SERVICES.md](docs/NATIVE_SERVICES.md), and [docs/FLASHHEAD.md](docs/FLASHHEAD.md).

## Common commands & local server (`--serve`)

| Command | What it does |
|---|---|
| `vkllm -m FILE --auto` | Auto-tune GPU layers, KV cache, threads, and expert cache for this PC |
| `vkllm -m FILE --auto-explain` | Print the full Smart Auto memory, hardware, and LUT routing plan |
| `vkllm -m FILE --serve --max-slots 4` | Start Web Studio UI + true `2..8`-way continuous batching (`1.58×–2.37×` aggregate tok/s) |
| `vkllm -m FILE --solospec DIR` | Enable Nemotron Lightning native `SoloSpec` + `LiteTree` speculative decoding |
| `vkllm -m FILE --draft DRAFT` | Attach a DFlash / DFlash2 or smaller `.vklm`/`.gguf` speculative drafter |
| `vkllm -m FILE --lut auto` | Default-on roofline-calibrated CPU/Vulkan LUT kernels (`--lut off` disables; `--lut-compile` caches `.vklut`) |
| `vkllm --requant IN.vklm OUT.vklm --quant q2 --hadamard` | Native C23 Hadamard-rotated 2-bit/3-bit/ternary requantization (`-69%` from F32, zero Python) |
| `vkllm --slim-moe IN.vklm OUT.vklm --hot-ratio 0.25 --cold-quant exl3\|q2` | Keep top 25% hot MoE experts at Q4 for VRAM cache and compress cold tail to `WT_EXL3` 2/3-bit trellis (`C3.3`) or Hadamard 2-bit (`-31%` size) |
| `vkllm --extract-vector -m FILE --preset concise-think --out vec.gguf` | Extract contrast-pair SVD steering vector in ~1 s (`0` extra weight RAM) to cut `<think>` bloat or steer style |
| `vkllm --eval -m FILE --eval-baseline base.json` | Deterministic PPL, coding, JSON/tool, `<think>` budget, and over-refusal gate (`ML0`) |
| `vkllm --abliterate -m IN.vklm -o OUT.vklm` / `--bake-vector` | Permanent weight-space orthogonalization and control-vector baking with `0%` runtime overhead (`ML1`) |
| `vkllm -m FILE --lora ADAPTER:1.0` / `--merge-lora` | Universal PEFT `.safetensors` & GGUF runtime LoRA (CPU & Vulkan GPU, live `--serve` hot-swap) and streaming bake (`ML2`) |
| `vkllm --merge --method slerp\|ties\|dare-ties\|passthrough ... -o OUT.vklm` | Low-RAM streaming C23 model merging, Franken-layer stacking, and MoE expert splicing (`ML3`) |
| `vkllm --requant IN.vklm OUT.vklm --vram-target 8G` | Sensitivity-guided auto mixed-bit quantization (`Q8`/`KF4`/`Q3`/`Q2` + `HAD64`) for a target VRAM or file budget (`ML4`) |
| `vkllm -m FILE --json-schema SCHEMA -p "..."` | Strict C23 GBNF / JSON-Schema token masking (`--grammar`, `--grammar-file`, OpenAI `response_format`, Anthropic `output_config.format`, `--grammar-check`) (`C1.1`) |
| `vkllm -m FILE --serve --embed-model EMB.vklm` | Serve OpenAI `/v1/chat/completions`, `/v1/responses` (stateful `previous_response_id` + SSE), `/v1/embeddings` (`float` & `base64`), and Anthropic `/v1/messages` (`C1.3`) |
| `vkllm -m FILE --rollout PROMPTS.jsonl -o OUT.jsonl --n 8 --format grpo\|dpo\|sft` | Batched local rollout & verifier engine paired with [tools/colab/vkllm_model_lab.ipynb](tools/colab/vkllm_model_lab.ipynb) (`ML5`) |
| `vkllm -m FILE --kv-type q8_had\|biphasic -c 131072` | Hadamard-rotated 8-bit KV (`q8_had`, `KL < 0.001` at half `f16` size, `C3.3`) or Biphasic Working-Memory KV (`6.1×` smaller); combine with `--gpu-kv-max 4096 --kv-ram-mb 1024 --kv-ssd auto` for composable 3-tier `VRAM -> RAM -> Async NVMe` paging (`C3.1`) |
| `vkllm --bench -m FILE [--pp 512 --tg 128 --reps 3]` | Run reproducible `pp`/`tg` benchmark (`median ± std`, effective `GB/s`, draft accept `%`, MoE `expert_hit_pct`, optional `--bench-json` / `--vram-limit MiB`) (`C0.2`/`C2.3`) |
| `vkllm -m FILE -fmoe` | Fused Vulkan `SwiGLU/GeGLU+Q8Act` & CPU single-barrier L1-fused MoE (default `on`; `--no-fmoe` disables) + dynamic `coopmat` tiles + sampled `gpu_chain` (`C2.1`–`C2.3`) |
| `vkllm --lut-check` / `--asr-check` / `--gpu-check` / `--vram-leak-check` | Run offline LUT + Hadamard, TinyASR, CPU-vs-GPU parity, or multi-cycle zero-VRAM-leak self-tests (`C4.2`) |
| `vkllm -m FILE --gpu-split R0,R1` | Split GPU layers across 2 Vulkan devices (`R0,R1` auto-split or `DEV0:R0,DEV1:R1`, `VKLLM_GPU_SPLIT`) (`C4.3`) |
| `vkllm --memory-report -m FILE` | Log exact host/VRAM memory accounting (`GPU_MEMORY`, `MEMORY_NATIVE`) |
| `vkllm -m JEV.vklm --decide q.json` | Run single-pass JEV decision probabilities |
| `vkllm --identify FILE` | Inspect `.vklm` package version and route (reads at most 16 bytes) |

### Server APIs & Claude Code
`--serve` exposes:
- `GET /` — Built-in **Web Studio** (chat, Markdown, Regenerate/Edit, live telemetry, context gauge, persistent `/v1/sessions`, 1-click HuggingFace browse & pull)
- `POST /v1/chat/completions` — OpenAI chat, streaming, `tools`, `tool_choice`, JSON mode, vision
- `POST /v1/messages` — Anthropic messages (works with Claude Code):
  ```powershell
  set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
  set ANTHROPIC_AUTH_TOKEN=none
  claude
  ```
- `POST /v1/decide`, `GET /v1/models`, `GET /health`

## License

`vkllm` is licensed under the **[GNU Affero General Public License v3.0](LICENSE)** (`SPDX-License-Identifier: AGPL-3.0-only`). Third-party component notices (`Apache-2.0` Vulkan declarations, `MIT` cJSON, `stb_image`, and Preact) are generated by `python tools/release_notices.py`.

Multi-branch Radix prefix caching (`SrvRadix` / `NlRadix`), system-preserving Smart Context Shift, and persistent `/v1/sessions` are on by default. Set `VKLLM_API_KEY` when binding outside `127.0.0.1`.

### Essential `vkllm.ini` settings
Copy `vkllm-example.ini` to `vkllm.ini` (untracked) or override any key via `--name value` (underscores become dashes). Run `vkllm --show-config` to inspect effective values.

| Setting | Default | Purpose |
|---|---|---|
| `model`, `models_dir` | – | Default `.vklm`/`.gguf` file and model library folder |
| `context` | `16384` | Maximum conversation length in tokens |
| `gpu_layers`, `gpu_expert_cache` | `-1`, `-1` | GPU layers (`0` = CPU only, `-1` = auto) and MoE hot-expert VRAM cache |
| `kv_type` | `auto` | KV cache precision (`auto`, `f16`, `q8`, `q4`, `biphasic`) |
| `effort`, `temperature` | `auto`, `1.0` | Thinking effort (`off`/`auto`/`low`/`medium`/`high`/`xhigh`) and sampling |
| `mtp`, `draft_model` | `on`, empty | Built-in MTP or external DFlash / small-model drafter |
| `tools` | empty | MCP tools JSON file (`tools.example.json`) |

## Documentation

- [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md) — Model selection, conversion, control vectors, MCP tools, API details, and full benchmark tables
- [docs/SETTINGS.md](docs/SETTINGS.md) — Complete `vkllm.ini`, CLI flag, and environment variable reference
- [docs/INFERENCE_ROADMAP_M0_M6.md](docs/INFERENCE_ROADMAP_M0_M6.md) — Full milestone history (`M0`–`M10` + `L0`–`L5`) and kill-switches
- [docs/LUT_EXECUTION_LAYER.md](docs/LUT_EXECUTION_LAYER.md) — Hardware-adaptive LUT architecture, `.vklut` format, and roofline planner
- [docs/NEMOTRON_LIGHTNING.md](docs/NEMOTRON_LIGHTNING.md) — Nemotron 3.5 Lightning & `SoloSpec` guide
- [docs/NATIVE_SERVICES.md](docs/NATIVE_SERVICES.md) & [docs/FLASHHEAD.md](docs/FLASHHEAD.md) — Experimental native speech & portrait video services
- [docs/MODEL_DISTRIBUTION.md](docs/MODEL_DISTRIBUTION.md) — Pre-converted HuggingFace packages (`Topurrra/Qwen3.5-4B-VKLM`, `Topurrra/Qwen4-35B-A3B-VKLM`) and checksums
