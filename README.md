# vkllm

[Full Guide](docs/FULL_GUIDE.md) · [Settings](docs/SETTINGS.md) · [Supported Models](SUPPORTED_MODELS.md) · [Roadmap](docs/INFERENCE_ROADMAP_M0_M6.md) · [LUT Engine](docs/LUT_EXECUTION_LAYER.md) · [TinyASR](docs/TINYASR.md) · [Releases](https://github.com/Topurrra/vkllm/releases)

**vkllm** is a standalone native C23 + Vulkan LLM inference engine for Windows, Linux, and macOS (x64 & ARM64). It runs dense, hybrid Mamba/DeltaNet, and 30B–35B Mixture-of-Experts (MoE) models on consumer 8 GB GPUs by keeping dense layers and hot experts in VRAM while streaming cold experts on the CPU—with zero CUDA, Python, PyTorch, or ONNX Runtime dependencies. It ships as a single executable with a built-in Web Studio UI, OpenAI & Anthropic APIs, native tool calling, persistent disk sessions, and a zero-Python model converter.

## What's new in v1.15.0

Read the full [v1.15.0 release notes](docs/releases/v1.15.0.md) (previous releases: [v1.14.0](docs/releases/v1.14.0.md), [v1.13.0](docs/releases/v1.13.0.md), [v1.12.0](docs/releases/v1.12.0.md), [v1.11.0](docs/releases/v1.11.0.md), [v1.10.0](docs/releases/v1.10.0.md), [v1.9.0](docs/releases/v1.9.0.md)).

- **Native C23 75-Language Speech Recognition (`Waves A1–A4`):** Pure zero-dependency C23 port of [TinyASR](docs/TINYASR.md) (`~30–38 MiB` `.tzf.gz` Zipformer2 & Zapformer v10 models, `55×` realtime on CPU, built-in Silero VAD, 78-language `tinylid` auto-detection, `tinypar` paragraphing, hotword context biasing, 320 ms live streaming + neural end-of-turn `eou`), replacing external `sherpa-onnx` DLLs completely and upgrading Web Studio **Mic** with live partial preview & auto-stop.
- **Hardware-Adaptive LUT Execution Layer (`Phases L0–L5` + `M11.1`):** Default-on `--lut auto` activation-LUT and Vulkan FLUTE shared-memory shaders (`+17.3%` to `+23.1%` decode on `WT_KF4`, `+4.9%` to `+5.9%` on `WT_IQ4NL`, `0` extra VRAM), optional `.vklut` read-only `mmap` sidecar cache (`--lut-compile`, `+0.00 GB` private RAM), native lossless 1.58-bit ternary (`WT_TQ2` / BitNet), and roofline-calibrated Smart Auto planning (`--auto-explain`).
- **Model Coverage, Zero-Python `--convert` & SWA KV Ring Buffer (`Wave M11`):** Verified **Nemotron-Cascade-3-30B-A3B** end-to-end (`effort=none/high`, forced `tool_choice`, AutoCopy `42.6 tok/s`, `NlRadix`, `/v1/sessions` `59.8 ms`); 100% Python-free C23 `--convert` (Nemotron Lightning/Cascade-3 v4 + `NLT1`, multi-shard Inkling-2 `IQ4_NL`, Gemma 4 dense & MoE `.safetensors`/`.gguf`); **Gemma 4 `26B-A4B (MoE)`** + direct `gemma4` `.gguf` (CPU & Vulkan); and **Sliding-Window KV Ring Buffer** (`VKLLM_SWA_RING=1`, cutting `16K` KV cache by `63%–88%` on Gemma 4 & Superintelligence-1 with bit-identical wrap-around parity).
- **Faster Multi-Model Decode & Prefill (`Wave M10`):** Inkling-2 GPU `lm_head` + softcap picking + 4-token AutoCopy conv3d rollback (**`22.6 tok/s`**); Nemotron 3.5 Lightning Tensor-Core cold-expert streaming prefill (**`378+ tok/s`**) + Smart Auto W4A8 AVX-VNNI (**`61.8+ tok/s`** SoloSpec decode); Smart `q8` KV auto-budgeting; universal `tool_choice` enforcement.
- **Startup & CPU Fixes:** Automatically ignores an INI `solospec` adapter when launching non-pinned Nemotron v4 models (`Cascade-3`), and fixes `Superintelligence-1` / `LFM3` CPU (`--gpu 0`) scalar-gate scratch allocation.

## Quick start

### 1. Get `vkllm`
- **Prebuilt binaries:** Download the asset for your OS from [Releases](https://github.com/Topurrra/vkllm/releases/tag/v1.15.0) and verify with `SHA256SUMS.txt`.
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
| **BitNet / 1.58-bit Ternary** | Native `WT_TQ2` (`TQ1_0`/`TQ2_0`/`I2_S`) | CPU `TL1`/`TL2`/`I2_S` + Vulkan FLUTE | Lossless ternary import via `--convert` or direct `.gguf` |
| **Superintelligence-1 (73M)** | Dense Value-Residual (`Q4`/`F16`) | **~440–982 tok/s** decode · **~14,377 tok/s** prefill | Full CPU & GPU support, Phi-3 effort control |
| **JEV-9B** | Decision model (`--decide`) | **~122 ms** / short decision | Single-pass calibrated probabilities (yes/no, choice, score) |

See [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md) for the full matrix. Native 75-language speech recognition ([TinyASR](docs/TINYASR.md), `~30–38 MiB` `.tzf.gz`, `55×` realtime CPU with Silero VAD, `tinylid`, `tinypar`, and live Web Studio Mic) and experimental speech synthesis / talking-portrait video (`--animate`, SoulX-FlashHead) are documented in [docs/TINYASR.md](docs/TINYASR.md), [docs/NATIVE_SERVICES.md](docs/NATIVE_SERVICES.md), and [docs/FLASHHEAD.md](docs/FLASHHEAD.md).

## Common commands & local server (`--serve`)

| Command | What it does |
|---|---|
| `vkllm -m FILE --auto` | Auto-tune GPU layers, KV cache, threads, and expert cache for this PC |
| `vkllm -m FILE --auto-explain` | Print the full Smart Auto memory, hardware, and LUT routing plan |
| `vkllm -m FILE --serve` | Start Web Studio UI (`http://127.0.0.1:8080`) + OpenAI & Anthropic APIs |
| `vkllm -m FILE --solospec DIR` | Enable Nemotron Lightning native `SoloSpec` + `LiteTree` speculative decoding |
| `vkllm -m FILE --draft DRAFT` | Attach a DFlash / DFlash2 or smaller `.vklm`/`.gguf` speculative drafter |
| `vkllm -m FILE --lut auto` | Default-on roofline-calibrated CPU/Vulkan LUT kernels (`--lut off` disables; `--lut-compile` caches `.vklut`) |
| `vkllm --lut-check` / `--asr-check` / `--gpu-check` | Run offline LUT, TinyASR, or CPU-vs-GPU numerical parity self-tests |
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

Multi-branch Radix prefix caching (`SrvRadix` / `NlRadix`), system-preserving Smart Context Shift, and persistent `/v1/sessions` are on by default. Set `VKLLM_API_KEY` when binding outside `127.0.0.1`.

### Essential `vkllm.ini` settings
Copy `vkllm-example.ini` to `vkllm.ini` (untracked) or override any key via `--name value` (underscores become dashes). Run `vkllm --show-config` to inspect effective values.

| Setting | Default | Purpose |
|---|---|---|
| `model`, `models_dir` | – | Default `.vklm`/`.gguf` file and model library folder |
| `context` | `16384` | Maximum conversation length in tokens |
| `gpu_layers`, `gpu_expert_cache` | `-1`, `-1` | GPU layers (`0` = CPU only, `-1` = auto) and MoE hot-expert VRAM cache |
| `kv_type` | `auto` | KV cache precision (`auto`, `f16`, `q8`, `q4`) |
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
