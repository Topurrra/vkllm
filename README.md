# vkllm

A small inference engine for language models on ordinary PCs: C11 plus a Vulkan GPU backend, one ~1 MB program (`bin\vkllm.exe`), no Python at run time, no llama.cpp / PyTorch / ONNX.
It memory-maps a `.vklm` model file and runs on the CPU (AVX2 / AVX-VNNI, ARM64 NEON) and, with a Vulkan 1.2 driver, on the GPU too.
MoE models fit a small GPU: the GPU runs the dense part of every layer and a hot-expert cache; the CPU runs the rest at the same time.

Also: faster writing with the same answers (MTP, DFlash2 draft, SoloSpec LoRA draft, copy-ahead), smaller 3-bit / 2-bit / KF4 weights, control vectors, pictures, MCP tools, a local OpenAI / Anthropic server.

## What's new in v1.8.0

- **CPU & kernel speedups:** 4-row AVX2 register-blocked matmuls (`dot_rows4` / `dot_asym4`), contiguous 4-row `repack` (`Q4`/`KF4`/`Q8`), single-pass AVX2-fused DeltaNet state update, 4-row `q2_dot4` for two-step word scoring (`head2` now active for `Q3`/`KF4`/`IQ4_NL`), and huge-page allocations (`alloc_huge`) with silent fallback.
- **Speculation, guardrails & observability:** `dflash_adapt`, `mtp_adapt`, `loop_guard` (thinking-cycle breaker), `solospec` (CPU two-pass LoRA drafting + `convert.py --solospec-adapter`), and per-request `timings` in `--serve`.
- **Quantization, memory & long context:** `WT_KF4` (converter + CPU), `--dense q3`, host `ram_budget` tiered preload, PocketKV (`kv_sparse_pages` Quest selection + `kv_ssd` paged KV cache), and `gpu_prefill_only` for shared-RAM iGPUs.
- **Concurrent `--serve` & Vulkan:** `max_slots` dynamic conversation slots, `prefix_cache` with `cached_tokens` reporting, Inkling-2-Mini GPU grouped-expert prefill + `ink_passes` (4 = Inkblot-2-mini), async transfer-queue MoE prefill (`VKLLM_XP_ASYNC`), and subgroup/vendor reporting.
- **Pure-Python tools:** `tools/ceiling.py` (bandwidth/compute ceilings), `tools/xray.py` (zero-GPU `.vklm`/`.gguf` inspection & quant-drift diff), and 16-format GGUF decoders in `tools/gguf_read.py`.

## Supported models

| family | models |
|---|---|
| Qwen4 | **Qwen4-35B-A3B** (11 GB Engram table is read from the SSD) |
| Qwen3.5 / 3.6 | 0.8B to 35B-A3B |
| MiniCPM5 | 1B, 2B, 15B-A2.5B |
| Llama-style (`LlamaForCausalLM`) | Llama 3.x, SmolLM2, Mistral, TinyLlama |
| Gemma 4 (text) | E2B, E4B, 12B, 31B |
| Inkling-2-Mini | 26B looped MoE (GGUF) |
| JEV-9B | decision model, see [Decision Mode](#decision-mode---decide-jev) |

Sizes, RAM needs and which to pick: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#which-model), [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md).

## Quick start (Windows)

1. **Program.** Use `bin\vkllm.exe` (x64) or `bin\vkllm-arm64.exe` (Snapdragon), or build it with `build.bat` (Visual Studio "Native Tools Command Prompt", or MinGW-w64 UCRT GCC).
   Build natively on Windows: a Linux cross-build with `GCC 13-win32` runs the CPU layers about 2x slower.
2. **Model, the quick way.** Download a ready-made model and run it with settings that suit this PC:
   ```
   bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM --auto
   ```
3. **Model, convert it yourself** (once; needs Python 3.10+):
   ```
   pip install numpy huggingface_hub
   python tools\convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm
   ```
   Other models, `--dense q4`, smaller experts, LoRA: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md).
4. **Settings.** Copy `vkllm-example.ini` to `vkllm.ini` and set `model = qwen3.5-4b.vklm` (or pass `-m FILE`). `vkllm.ini` is not tracked by git.
5. **Run.** `bin\vkllm.exe` (chat), `bin\vkllm.exe -p "question"` (one answer). With a GPU, run `bin\vkllm.exe --gpu-check` once: it compares the CPU and the GPU on a test text.

Coming from qwen4pc? Old `.q4pc` files, `qwen4pc.ini` and `QWEN4PC_*` still work: [details](docs/FULL_GUIDE.md#coming-from-qwen4pc).

## Quick start (Linux, macOS)

```
make            # CPU + Vulkan (x86-64 AVX2 or ARM64 NEON)
make GPU=0      # CPU only (macOS: CPU only, untested)
./vkllm -m qwen3.5-4b.vklm
```

Needs gcc and `libdl`. Model conversion is the same as on Windows. More: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#linux-and-macos).

## Benchmarks

RTX 4060 8 GB, i9-14900KF (24 threads, AVX-VNNI), 64 GB DDR5, Windows 11. Greedy, one 400-token answer, `--preload --profile`. Run-to-run noise is about ±1 tok/s.

| model file | size | decode | VRAM used |
|---|---|---|---|
| Qwen4-35B-A3B **Q4** | 32.7 GB | **34 tok/s** (MTP), 31.6 tok/s (DFlash2 block 4) | 4.9 GB (2.6 dense + 2.3 cache) |
| Qwen3.5-4B Q4 | 3.1 GB | **59–62 tok/s** (v1.7.0); DFlash draft on the GPU: 87 tok/s code edit | whole model on the GPU |
| Inkling-2-Mini 26B (IQ4_NL) | 14.9 GiB | **17.2 tok/s** on the GPU (CPU alone 15.3–15.9, llama.cpp CPU 16.5) | 0.5 GB dense + 0.8 GB caches + 3.3 GB expert cache |
| MiniCPM5-15B-A2.5B (Q4 experts, 8-bit dense) | 9.2 GB | **36–42 tok/s** (CPU alone 34–36) | 5.0 GB (1.5 dense + 3.5 cache) |
| MiniCPM5-1B (8-bit / 4-bit) | 1.2 / 0.6 GB | **142 / 152 tok/s** at a short context, 97 / 100 at 4.4K tokens | 1.2 / 0.9 GB + KV cache |
| Gemma 4 E2B (8-bit / 4-bit) | 4.9 / 3 GB | **51 / 53 tok/s** at a short context, 37 / 38 at 3.4K tokens | 2.1 GB + KV cache (8-bit) |
| Gemma 4 12B (4-bit) | 6.7 GB | **15.8 tok/s** with 36 of 48 layers on the GPU (CPU alone 10.4) | 5.7 GB + KV cache |

**v1.7.0 on the same PC** (`bench/v160/run.py`, medians of 3, `--temp 0 --effort off --preload on`; v1.6.0 run in the same session):

| model, test | v1.6.0 | v1.7.0 |
|---|---|---|
| Qwen4-35B-A3B Q4, 2,037-token prompt | 176 tok/s, 3 different answers in 3 runs | **420 tok/s**, the same answer every run |
| Qwen4-35B-A3B Q4, grouped prefill off → on (2K) | 165 → 186 tok/s | 141 → 412 tok/s |
| MiniCPM5-15B-A2.5B, grouped prefill off → on (2K) | – | 231 → 635 tok/s |
| Qwen3.5-4B, 2,026-token prompt / answer | 364 / 42.8 tok/s | **1,412 / 61.5 tok/s** (same answer) |
| Qwen3.5-4B, short prompt at 128K context (q8 cache) | 308 / 62.0 tok/s | 862 / 62.6 tok/s |
| MiniCPM5-1B Q8, 2K prompt | ~1,180 tok/s | ~6,400 tok/s |
| Gemma 4 E2B Q4, 2K prompt | ~1,030 tok/s | ~2,970 tok/s |

The full table (q3 / iq2_mix experts, prompt speeds, quality) is in [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#benchmarks-full-table).

## Settings

Copy `vkllm-example.ini` to `vkllm.ini`. Every setting also works as `--name value` (underscores as dashes); the command line wins. `vkllm --show-config` prints what is in effect.
The ones most people change:

| setting | default | what it does |
|---|---|---|
| `model` | – | the `.vklm` file |
| `context` | `16384` | longest conversation, in tokens |
| `effort` | `auto` | thinking: `auto`, `off`, `on` (Qwen4 also `low`, `high`, `xhigh`) |
| `temperature` | `1.0` | `0` = always the most likely word |
| `gpu_layers` | `-1` | layers on the GPU: `0` none, `-1` as many as fit |
| `gpu_expert_cache` | `-1` | MB of GPU memory for the hot-expert cache of MoE models (`-1` automatic, `0` off) |
| `kv_type` | `auto` | key/value cache: `auto`, `f16`, `q8`, `q4` |
| `mtp`, `draft_tokens` | `on`, `2` | the model's own draft layer, and how many words it guesses |
| `draft_model` | empty | a DFlash / DFlash2 draft file, or a small `.vklm` model of the same family |
| `dflash_adapt` | `off` | with a DFlash draft: grow/shrink the tried block (2..`dflash_block`) with the recent acceptance rate |
| `loop_guard` | `on` | when the thinking repeats the same short n-gram many times in a row, end the thinking and force the answer |
| `preload` | `off` | read all weights into RAM at start |
| `tools` | empty | an MCP tools file (`tools.example.json`) |

All settings, the command line and the environment variables: [docs/SETTINGS.md](docs/SETTINGS.md).

## Autopilot (`--auto`) and one-command download (`--pull`)

`--auto` looks at the PC (CPU, RAM, GPU, VRAM, tensor cores) and the model file, and sets `gpu_layers`, `gpu_experts`, `gpu_expert_cache`, `preload`, `engram_cache`, `mtp` and `draft_model` to suit them.
Explicit settings stay constraints. With a local model, `--auto --dry-run` shows a CPU planning scenario without probing the GPU, running inference, downloading, or writing configuration. Unknown costs are listed separately. `--auto-write [FILE]` saves the settings atomically.

`--pull REPO[:FILE]` downloads a Hugging Face repo of `.vklm` models into `models/<repo-name>/` (with its `config.json`, skipping what is there) and then loads it like `-m`:

```
bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM                      # download once, then chat
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --auto --serve    # picks Q4 / IQ2mix for this PC
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q3.vklm --pull-only    # a named file, download only
```

It uses the Hugging Face CLI (`hf`) or `curl`; vkllm has no networking code of its own. Rules per GPU size, the RAM plan and more: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#autopilot---auto-and-one-command-download---pull).

Use `--auto --forecast -m MODEL` for a strictly offline CPU fit and target-pass forecast; `--forecast-json` emits `vkllm.forecast/v1`. It does not inspect the GPU, fetch models, or predict committed speed without matched observations. See [forecast and owner validation](docs/FULL_GUIDE.md#wave-8-forecast-and-owner-validation). For opt-in, matched timings from eligible real runs, set `--latency-history on`. See [Wave 9 owner comparisons](docs/FULL_GUIDE.md#wave-9-matched-owner-comparisons).

## Local Server (`--serve`)

`bin\vkllm.exe -m qwen3.5-4b.vklm --serve` starts an HTTP server on `127.0.0.1:8080` (`--serve 0.0.0.0:9000`, `--port N`, `--host ADDR`). It speaks the **OpenAI** and **Anthropic** APIs, and the JEV decision API.

| endpoint | what |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat, streaming, tools |
| `POST /v1/messages` | Anthropic messages (Claude Code works) |
| `POST /v1/decide` | JEV decisions |
| `GET /v1/models`, `GET /health` | model list, status |

```
set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_AUTH_TOKEN=none
claude
```

Every completion response and the final streaming event also carry a `timings` object (prefill / decode seconds and tokens per second, `ttft_s`, token counts), in addition to the usual `usage` fields.

One request at a time. A follow-up turn reads only the new tokens (prefix cache). On another address than 127.0.0.1 set `VKLLM_API_KEY`. Request fields, examples and limits: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#local-server-request-fields-prefix-cache-limits).

## Decision Mode (`--decide`, JEV)

`vkllm` runs **JEV** decision models ([autotrust/JEV-9B](https://huggingface.co/autotrust/JEV-9B)): one prefill pass, no text, calibrated probabilities for yes/no, choice and score questions.

```
bin\vkllm.exe -m jev-9b-q4.vklm --gpu -1 --decide questions.json
```

About 122 ms per short decision on the RTX 4060. Converting, input / output format, accuracy: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#decision-mode---decide-jev).

## Pre-converted models (Hugging Face)

- **[Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM)**: `Qwen3.5-4B-Heretic` Q4 (~3.1 GB, fits 100% in 4 GB+ VRAM) + optional DFlash draft.
- **[Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM)**: `Qwen4-35B-A3B-Heretic` in `Q4` (32.7 GB), calibrated `Q3` (28.7 GB) and `IQ2mix` (26.8 GB, fits 100% in 16 GB VRAM) + optional DFlash2 draft.

By hand: `hf download Topurrra/Qwen3.5-4B-VKLM --local-dir models/qwen3.5-4b`, then `bin\vkllm.exe --model models/qwen3.5-4b/Qwen3.5-4B-Heretic-Q4.vklm`.

## More

- [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md): the long guide (which model, tools / MCP, control vectors and Heretic models, DFlash, GPU, key/value cache, Llama-style and Gemma 4 models, Inkling-2-Mini, testing, file list).
- [docs/SETTINGS.md](docs/SETTINGS.md): every setting, command-line option and environment variable.
- [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md): model support matrix.
- Tests: `tests/run_tests.sh` (Linux / WSL: needs torch + transformers), `python tests/test_asym.py`, `python tests/test_dflash_gpu.py EXE MODEL DRAFT`.
- The GPU code was written and tested on an NVIDIA RTX 4060; other Vulkan 1.2 GPUs (AMD, Intel, Adreno) should work but are less tested. If the GPU output looks wrong, use `gpu_layers = 0`.
