> The complete user guide (the short README is [../README.md](../README.md); every setting and environment variable is in [SETTINGS.md](SETTINGS.md)). Everything below is the long-form text: tools / MCP, control vectors, DFlash, input skipping, testing notes, and the details moved out of the README ([benchmarks](#benchmarks-full-table), [Decision mode](#decision-mode---decide-jev), [Inkling-2-Mini](#inkling-2-mini-looped-moe-cpu--vulkan-gpu)).

# vkllm

### Identify a model before choosing a command

On builds that include [package identification](UNIVERSAL_ARCHITECTURE.md#package-identification), use `vkllm --identify FILE` or `python tools/xray.py --identify FILE`. Both inspect just the header. The native command runs before configuration or GPU discovery. For video and speech, follow the reported mode. Text setup can create profiles only for supported models.

[LoopRes LR01](LOOPRES.md) accepts a single raw CPU prompt on a newly converted graph. The previous single-pass Sabi export lacks the trained router. [Lightning SoloSpec](SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) supports offline validation on this branch. Ordinary Lightning generation continues without the adapter.

With a current source build, run the first command for a matching NVIDIA bundle or the second for a freshly converted LR01 file. Replace the example paths with your local files.

```powershell
.\vkllm.exe --solospec-check .\nemotron-3.5-lightning-30b-a3b-nvfp4.vklm .\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec
.\vkllm.exe --loopres -m .\sabi-loopres-q8.vklm --raw -p "Write a short greeting." --gpu 0 --temp 0 -n 16
```

The first command hashes the full base and four adapter files, then exits. A failure names the rejected input or validation stage. A successful second command reports 64 stored layers and 96 visits before printing text. Both paths need owner validation. Neither command is part of v1.9.0-rc.1.

The Windows examples below assume you saved the [release assets](https://github.com/Topurrra/vkllm/releases) in `bin\` as `vkllm.exe` (x64) or `vkllm-arm64.exe` (ARM64). The repository no longer tracks prebuilt executables. Use `.\vkllm.exe` for a default local Windows build. Read [v1.9.0-rc.1 notes](releases/v1.9.0-rc.1.md) before upgrading.

Start with the [support matrix and file routes](../SUPPORTED_MODELS.md#model-file-routes). The native C engine supports several workloads. The commands and memory figures in each section apply to the indicated route.

| Goal | Entry point | Details |
| --- | --- | --- |
| Chat, image questions on eligible models or JEV decisions | `-m MODEL` with the appropriate mode | [Setup and profiles](SETTINGS.md#per-model-setup) |
| Lightning chat or DiffusionGemma single turn | `-m MODEL.vklm` | [Native v4 text](#nemotron-lightning-and-diffusiongemma) |
| Animate a portrait with a WAV | `--animate -m MODEL.vklm --portrait face.png --audio speech.wav --video new.avi` | [FlashHead Lite and Pro](FLASHHEAD.md) and [loopback streaming, recovery and deployment](VIDEO_DEPLOYMENT.md) |
| Serve animation directly | `--animate --serve -m MODEL.vklm --persistent --port 8091` | [Native API, cancellation and comparisons](NATIVE_SERVICES.md) |
| Recognize speech | `--transcribe -m ASR.vklm --language ka --audio speech.wav` or replace the audio option with `--serve` | [FastConformer](ASR.md), [GigaAM](GIGAAM.md) or [optional Sherpa](SHERPA.md) |
| Synthesize speech | `--synthesize -m omni-ka.vklm --text "გამარჯობა!" --output new.wav` or replace the text and output options with `--serve` | [OmniVoice](OMNIVOICE.md) and [native HTTP](NATIVE_SERVICES.md#native-gigaam-and-omnivoice) |
| Direct `.gguf` chat, Vulkan GPU, `--auto`, and `--serve` | `-m MODEL.gguf` (use `--raw` for base models without a chat template) | [Direct GGUF limits](PHASE_B.md#w23--gguf) |
| Convert a local Hugging Face folder or `.gguf` file to `.vklm` (no Python needed) | `--convert PATH [OUT.vklm] [--quant q4\|kf4\|q8\|f32] [--no-repack]` | [Supported Models](../SUPPORTED_MODELS.md) |

The experimental v5 video route combines Wav2Vec2, an audio-conditioned denoiser and an LTX video decoder. A [short UHD 620 render](FLASHHEAD.md#owner-baseline-on-intel-uhd-620) completed on the previous path. Compare the current reference with [optional acceleration](FLASHHEAD.md#progress-and-optional-acceleration) and [persistent operation](FLASHHEAD.md#keeping-a-model-and-portrait-loaded) before using them in an application. See the [architecture audit](UNIVERSAL_ARCHITECTURE.md) for the shared operations and family-specific requirements.

The following overview describes Qwen text generation, particularly Qwen4-35B-A3B and Qwen3.5/3.6. It uses memory-mapped files, CPU kernels and optional Vulkan shaders.

- **A whole MoE layer runs as one fused parallel step.** All 8 chosen experts plus the shared expert are computed
  together, so every CPU core streams a long run of weights.
- **The Gated DeltaNet layers get their own kernels** (AVX2 on Intel/AMD, NEON on ARM, a compute shader on the GPU).
  Each head's 128×128 memory matrix stays in fast memory while it's read, updated and used.
- **The 20B Engram table (11.5 GB) streams straight from the SSD and is never loaded into RAM.** Each token needs
  only 16 rows (~1 KB), fetched with unbuffered reads, so the table never fills Windows' file cache.

What it can do:

| Feature | How to use it |
|---|---|
| Chat, with or without "thinking" first | `effort = auto` (the model's default), `on` or `off` in the config file |
| **Read pictures** (PNG, JPG, BMP, GIF, ...) | `--image photo.jpg`, or `/image photo.jpg` in the chat |
| **Write faster** with the model's built-in draft layer (MTP) | on by default (`mtp = on`) |
| **Write faster with a DFlash draft** (a separate model guesses a whole block at once) | `draft_model = file.dflash`, see [DFlash](#faster-writing-with-a-dflash-draft) |
| **Two-step word scoring**: a quick rough pass picks the likely next words, only those are scored exactly | on by default (`fast_scores = on`) |
| **Skip near-zero inputs** while writing: less to read per word, a small quality cost | `skip_inputs = 0.5` with `mtp = off`, and a model file made by `requant.py --columns` |
| **Use a graphics card** (any GPU with a Vulkan driver: NVIDIA, AMD, Intel, Qualcomm Adreno) | `gpu_layers = -1` |
| **Long conversations (64K-512K) on a small card**: the key/value cache stored in 8 or 4 bits | `kv_type = auto` (the default), see [below](#long-conversations-the-keyvalue-cache-kv_type) |
| **Let vkllm pick the settings** for this PC, or **download a model in one command** | `--auto`, `--pull REPO`, see [Autopilot](#autopilot---auto-and-one-command-download---pull) |
| **A local server** for OpenAI / Anthropic clients (Claude Code, the OpenAI SDK, ...) | `--serve`, see [Local server](#local-server---serve) |
| **Small, fast models**: MiniCPM5-1B / 2B, Llama 3.x, SmolLM2 (`LlamaForCausalLM`) | `convert.py --download openbmb/MiniCPM5-1B ...`, see [Llama-style models](#llama-style-models-llamaforcausallm) |
| Run on **ARM laptops** (Snapdragon X Elite / X Plus) | use `bin\vkllm-arm64.exe` |
| Make **any model uncensored** (no new model file) | `tools\make_cvec.py`, then `control_vector = ...`, see [below](#control-vectors-all-models-no-new-model-file) |
| Use an **uncensored (Heretic)** or other modified model | `convert.py ... --mtp-from`, see [below](#modified-copies-of-the-model-heretic-and-others) |
| **Use tools**: memory, search, documents, code, any MCP server or command-line program | `tools = tools.json`, see [Tools](#tools-let-the-model-use-programs) |
| Settings in a **config file** | edit `vkllm.ini` |

The math is checked against the official Hugging Face `transformers` code (see [Testing](#testing)).
Tools (MCP servers and command-line programs) are in, for the Qwen3.5 / Qwen3.6 / Qwen4 models; see
[Tools](#tools-let-the-model-use-programs).

---

## The short version: how to use everything

**Qwen text example** (details in [Quick start](#quick-start-windows))

1. Install Python, then in Command Prompt: `pip install numpy huggingface_hub`
2. Make a model file. This example uses Qwen3.5-4B in 4-bit.
   ```bat
   python tools\convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm --dense q4
   ```
   Or its uncensored (Heretic) version, with the official draft layer added for fast writing:
   ```bat
   python tools\convert.py --download tvall43/Qwen3.5-4B-heretic qwen3.5-4b-heretic.vklm --dense q4 --mtp-from Qwen/Qwen3.5-4B
   ```
3. Open `vkllm.ini` in Notepad and set `model = qwen3.5-4b.vklm` (or the heretic file).
4. Start `bin\vkllm.exe` (on a Snapdragon laptop: `bin\vkllm-arm64.exe`) and type.

**For the best speed**, leave the speed settings at their defaults (`mtp = on`, `draft_tokens = 2`,
`copy_ahead = on`, `fast_scores = on`, `skip_inputs = 0`), and once:
- keep the laptop plugged in, with the Windows power mode on "Best performance";
- try `bin\vkllm.exe --profile --draft-tokens 1`, then `2` and `3` on the same question, and put the fastest in
  `vkllm.ini`;
- with a graphics card: nothing to set (`gpu_layers = -1` is the default since v1.7.0); run `bin\vkllm.exe --gpu-check` once.

**Every day:**

| I want to... | Do this |
|---|---|
| ask one question and get the answer | `bin\vkllm.exe -p "your question"` |
| show it a picture | in the chat: `/image C:\photos\cat.jpg`, then type your question |
| start a new conversation | `/reset` |
| stop a long answer | **Ctrl+C** (the chat goes on) |
| quick answers, no thinking first | `effort = off` in the ini, or `--effort off` |
| more careful answers (thinks first) | `effort = on` |
| the same answer every time | `temperature = 0` |
| give it a role or rules | `system = You are a helpful math tutor.` in the ini, or `-s "..."` |
| switch between models | `-m qwen3.5-4b-heretic.vklm`, or one ini per model and `--config heretic.ini` |
| stop it repeating itself | keep `presence_penalty = 1.5` (up to 2); Ctrl+C |
| see what's slow | `--profile` (after each answer) |
| know how fast my PC can be | `bin\vkllm.exe --bench-ram -m qwen3.5-4b.vklm` |
| make a 4-bit copy of an 8-bit file | `python tools\requant.py old.vklm new.vklm --dense q4` |
| see which settings are used | `--show-config` |
| run a small model like MiniCPM5-1B or Llama 3.2 | `python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8`, then `-m minicpm5-1b.vklm` |
| choose settings for my PC | `--auto` runs a fresh session. `--auto-optimize` compares my settings and exits. |
| download a model and chat in one step | `bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM` |
| use a very long conversation (64K+) | keep `kv_type = auto` and set `context = 131072` |
| talk to it from another program (OpenAI / Claude Code) | `bin\vkllm.exe -m model.vklm --serve`, then `http://127.0.0.1:8080` |
| let it use my memory / search / documents | write a `tools.json` and set `tools = tools.json`, see [Tools](#tools-let-the-model-use-programs) |

---

## Which model?

All of these work with the same program. Start small, then move up until it gets too slow for you.

| Model | Download name | File size | RAM you need | Notes |
|---|---|---|---|---|
| Qwen3.5 0.8B | `Qwen/Qwen3.5-0.8B` | 1.0 GB | 4 GB | very fast, good for testing; ~40 tokens/s on a 4-core laptop CPU |
| Qwen3.5 2B | `Qwen/Qwen3.5-2B` | ~2.5 GB | 8 GB | |
| Qwen3.5 4B | `Qwen/Qwen3.5-4B` | ~4.5 GB | 8 GB | a good everyday size |
| Qwen3.5 9B | `Qwen/Qwen3.5-9B` | ~10 GB | 16 GB | |
| Qwen3.5 / 3.6 27B | `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.6-27B` | ~29 GB (~16 GB with `--dense q4`) | 32 GB | smart but slow on a CPU; a GPU helps a lot |
| Qwen3.5 / 3.6 35B-A3B | `Qwen/Qwen3.5-35B-A3B`, `Qwen/Qwen3.6-35B-A3B` | ~20 GB | 32 GB | big brain, but only 3B weights per word, so it's fast |
| **Qwen4 35B-A3B** | `Qwen/Qwen4-35B-A3B` | ~33 GB (11.5 GB of it stays on the SSD) | 32 GB | the newest; has the Engram phrase memory |
| Inkling-2-Mini (looped MoE, 26B) | GGUF only: `OBLITERATUS/Inkling-2-Mini-OBLITERATED` | 15 GB | 32 GB | CPU, or the Vulkan GPU for the dense part (about 10% faster than the CPU alone, the experts mostly stay on the CPU); no pictures, tools or thinking mode; see [Inkling-2-Mini](#inkling-2-mini-looped-moe-cpu--vulkan-gpu) |
| **MiniCPM5 1B / 2B** (Llama-style) | `openbmb/MiniCPM5-1B`, `openbmb/MiniCPM5-2B` | ~1.2 GB (1B, 8-bit) / ~0.6 GB (4-bit) | 4 GB | tiny and quick: ~140-150 words/s on a GPU, ~80-115 on a fast CPU; has a thinking switch; tools in MiniCPM5's format |
| **Llama 3.x** | `meta-llama/Llama-3.2-1B-Instruct`, `-3B-Instruct`, `Llama-3.1-8B-Instruct`, ... | 1.3 GB (1B, 8-bit) | 4 GB (1B) | Llama-3 chat format; only the 1B was run; the larger ones use the same code. Gated on Hugging Face: `hf auth login` |
| **SmolLM2** | `HuggingFaceTB/SmolLM2-135M-Instruct`, `-360M-`, `-1.7B-` | 0.15 GB (135M, 8-bit) | 2 GB | tiny; only the 135M was run |
| MiniCPM5 15B-A2.5B | `openbmb/MiniCPM5-15B-A2.5B` | 9.2 GB | 16 GB | not Qwen: see below. Only 2.5B weights per word; no pictures, no draft layer, no tools yet |

Sizes are with the converter's default settings. The 0.8B size is measured; the others are estimates (about 1.06
bytes per weight for dense models, plus the picture encoder). All the Qwen models can read pictures and all of them
have the draft layer for faster writing.

**MiniCPM5 15B-A2.5B** (from OpenBMB, Apache-2.0) is the first model from outside the Qwen family. It's a mixture of
experts like Qwen4-35B-A3B, but smaller: 15B weights in all and 2.5B per word, so it fits in 16 GB of RAM and writes
faster. Convert and use it like the others:

    python tools\convert.py --download openbmb/MiniCPM5-15B-A2.5B minicpm5-15b.vklm

On a 4-core test machine (no GPU) it wrote 15.5 tokens/s, about as fast as Qwen3.5-4B (17.3 tokens/s without
the draft layer) and with a much bigger model behind it. The first answer after starting is slower while Windows
reads the file from the SSD. Converting it takes about 9 GB of RAM.

It runs on the GPU like the other MoE models: the attention, the first (dense) layer and the routers of all 28 layers go to
the GPU, the hot-expert cache keeps the most used of the 160 experts per layer in VRAM and the CPU runs the rest at the
same time; prompts of 16 or more tokens use the tensor cores. Measured on an RTX 4060 8 GB (Q4 experts, 8-bit dense, 9.2 GB):
36-42 tok/s writing against 34-36 on the CPU alone (the cache holds 58-71% of the expert uses after a few answers),
prompt 180-212 tok/s against 140-163 (the CPU still computes most experts while the prompt is read, see [Benchmarks](#benchmarks-full-table)).

What it doesn't have (yet): pictures, the draft layer (so `mtp` does nothing) and tools (its tool-call format is
different from Qwen's). Thinking works as with Qwen3.5 (`effort = off` turns it
off).

Only the model types in [SUPPORTED_MODELS.md](../SUPPORTED_MODELS.md) can be converted: Qwen3.5, Qwen3.6, Qwen4,
MiniCPM5, Llama-style models (Llama 2 / 3.x, Mistral, SmolLM2, TinyLlama), Gemma 4 (text) and Inkling-2 (and modified
copies of them). The engine has code for their exact structure, so another model of a similar size (Nanbeige, ...)
cannot be made into a `.vklm` file. `convert.py` reads the model's config first and says so before it downloads the
weights.

---

## What you need

| | Minimum | Recommended |
|---|---|---|
| CPU | x86-64 with AVX2 (Intel 2013+, any AMD Ryzen), **or** ARM64 (Snapdragon X, other ARMv8.2+) | 8+ cores |
| RAM | see the table above | |
| GPU (optional) | any graphics card with a Vulkan 1.2 driver (most cards from 2016 on) | more video memory = more layers on the GPU |
| OS | Windows 10 or 11, 64-bit (Linux works too) | |
| For converting a model once | Python 3.10+ with `numpy` and `huggingface_hub` | |

---

## Moving to another Windows PC

If your models already live on a separate disk, point the [model library](SETTINGS.md#local-model-library) at that folder. Keep the root setting in `vkllm-models.ini` beside the executable to share it across empty benchmark configs and normal sessions. Run `vkllm --list-models` to inspect the relative paths. Use an absolute filename for header inspection with `--identify`. The model library is available in builds from this checkout after v1.9.0-rc.1.

Clone the repository for the source, then copy your model files separately. Git excludes local model files, executable builds and generated profiles. Keep each trained adapter with its matching base and preserve the original directory layout. Install a current Vulkan driver for the new GPU. Use a Windows x64 compiler with AVX2, FMA and F16C support for the standard x64 build.

For the latest source, start in a fresh folder with Git and MinGW-w64 GCC on PATH, or use a Visual Studio Native Tools prompt with PowerShell. A successful build puts `vkllm.exe` in the checkout root. The release candidate predates several commands on `main`.

```powershell
git clone --branch main https://github.com/Topurrra/vkllm.git "$HOME\projects\vkllm"
Set-Location "$HOME\projects\vkllm"
.\build.bat
```

For a supported text model, replace the example path with your local file. Leave the old machine's generated profiles, calibration history and saved state behind. A fresh `--auto` run reads only the model and library location from the text INI.

```powershell
$model = ".\qwen3.5-4b-q3.vklm"
.\vkllm.exe --identify $model
.\vkllm.exe --setup -m $model --dry-run
.\vkllm.exe --list-gpus
.\vkllm.exe --setup -m $model
.\vkllm.exe -m $model --show-config
```

Identification reads the header. The dry run previews settings without probing the GPU or writing files. Device listing and live setup can access the driver. Live setup writes a profile beside the model, for example `qwen3.5-4b-q3.vklm.ini`. Inspect the device and effective settings before comparing workloads. For an existing profile or file conflict, see [per-model setup](SETTINGS.md#per-model-setup).

Use the [support matrix](../SUPPORTED_MODELS.md) to choose other routes. [LoopRes](LOOPRES.md) requires its own graph and an explicit raw CPU request. [Lightning's SoloSpec check](SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) verifies a specific bundle offline. Portrait animation and speech have [separate service commands](NATIVE_SERVICES.md).

## Quick start (Windows)

### 1. Get the program

For a prebuilt executable, download the matching [Windows release asset](https://github.com/Topurrra/vkllm/releases) and save it under the name used by the examples.
- `bin\vkllm.exe` for normal Intel/AMD PCs
- `bin\vkllm-arm64.exe` for ARM laptops (Snapdragon X Elite / X Plus, Surface Pro 11, etc.)

**Or build it yourself** with `build.bat` (it detects x64 or ARM64):
- Visual Studio 2022 / Build Tools: open the **"Native Tools Command Prompt for VS 2022"**, `cd` into this folder, run `build.bat`
- [w64devkit](https://github.com/skeeto/w64devkit) or MSYS2 MinGW-w64: run `build.bat` (or `make`) from its shell
- On ARM64, if `clang` is installed (the "C++ Clang tools" part of Visual Studio, or LLVM), `build.bat` uses it:
  it makes faster code there.

> [!IMPORTANT]
> Windows x64 binaries (`bin\vkllm.exe`) must be built natively on Windows with `build.bat` (using MinGW-w64 UCRT GCC such as WinLibs / MSYS2 / w64devkit, or Visual Studio) and copied into `bin\vkllm.exe`. Do **not** cross-compile `bin\vkllm.exe` from Linux with `mingw-w64` `win32`/`msvcrt.dll` (e.g. `GCC 13-win32`), as that causes a ~2x speed regression on CPU layers.

### 2. Install Python and the two packages the converter needs

Install Python from [python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH"), then open
**Command Prompt** and run:

```bat
pip install numpy huggingface_hub
```

### 3. Download and convert a model (one command, run once per model)

```bat
cd path\to\vkllm
python tools\convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm
```

Use any download name from the table above, for example:

```bat
python tools\convert.py --download Qwen/Qwen3.5-0.8B qwen3.5-0.8b.vklm
python tools\convert.py --download Qwen/Qwen4-35B-A3B qwen4-35b-a3b.vklm
```

The converter downloads the official weights one piece at a time, converts each piece to the engine's compact
format, and deletes it. So you only need a few GB of free space beyond the final file. (Qwen4: 114 GB to
download, ~37 GB of free disk needed, 10–20 minutes of conversion.)

> Tip: Hugging Face slows down large anonymous downloads. If the download crawls, create a free account at
> huggingface.co, then run `hf auth login` once before converting.

If you've already downloaded a model folder yourself, convert it with:

```bat
python tools\convert.py --hf-dir C:\models\Qwen3.5-4B qwen3.5-4b.vklm
```

### 4. Tell the program which model to use

Open **`vkllm.ini`** (in this folder) in Notepad and set the `model =` line:

```ini
model = qwen3.5-4b.vklm
```

### 5. Chat

```bat
bin\vkllm.exe
```

Type a message and press Enter. The model first "thinks" (shown in gray), then answers. Commands:

| Command | What it does |
|---|---|
| `/image C:\photos\cat.jpg` | attach a picture to your next message |
| `/reset` | start a new conversation |
| `/tools` | list the tools the model can use (when `tools` is set) |
| **Ctrl+C** | stop the answer being written, or a tool that's running (press it while waiting for your message to quit) |
| `/exit` | quit |

One question without the chat loop, optionally with a picture:

```bat
bin\vkllm.exe -p "Explain how a refrigerator works in three sentences."
bin\vkllm.exe --image receipt.jpg -p "What's the total on this receipt?"
```

---

## The config file (`vkllm.ini`)

All settings live in `vkllm.ini`. The program looks for it in the folder you start it from, then next to the
program. Every line is explained inside the file. The most useful ones:

```ini
model = qwen3.5-4b.vklm   ; which model file
effort = auto             ; thinking first: auto (model's default), on, off; Qwen4 also low/high/xhigh
presence_penalty = 1.5    ; avoid repeating itself (stops loops); 0 = off
mtp = on                  ; write faster with the built-in draft layer (answers don't change)
draft_tokens = 2          ; how many words the draft layer guesses ahead (1-4)
draft_model =             ; a DFlash draft file (convert.py --draft-model; replaces the draft layer) or a small .vklm of the same family (Llama-style)
draft_gpu_layers = 0      ; DFlash draft: 0 = CPU, -1 = GPU memory if it fits, 1 = GPU first; small .vklm draft: its layers on the GPU
dflash_block = 0          ; words a DFlash block checks at once (2-16; 0 = 4, a good CPU default)
copy_ahead = on           ; when the answer repeats earlier text, guess ahead by copying it
copy_max = 16             ; with DFlash: the most words copied in one step (up to 16; adapts below that)
copy_strong = 8           ; with DFlash: after a whole accepted copy, a match this long is copied even when the draft disagrees (-1 = never)
fast_scores = on          ; two-step word scoring (same answers, less to read per word)
skip_inputs = 0           ; skip near-zero inputs while writing (0 = off, 0.4-0.5; needs requant.py --columns)
gpu_layers = -1           ; the default: as many layers on the GPU as fit; 0 = CPU only (a model that does not fit whole uses at most 70% of the card, see "GPU"), or a number
vision = on               ; allow pictures
image_max_pixels = 1048576; bigger pictures are scaled down to this
temperature = 1.0         ; 0 = always the most likely word
context = 16384           ; longest conversation (tokens)
kv_type = auto            ; how the conversation is remembered: auto, f16 (exact), q8 (half the memory), q4 (a third)
```

Any setting can be overridden for one run on the command line, using the same name with dashes:
`--gpu-layers 20`, `--effort off`, `--no-mtp`, `--draft-tokens 2`. Use `--config other.ini` to use a different
file (handy for keeping one per model), and `--show-config` to see what's in effect.

Command-line shortcuts:

| Option | Meaning |
|---|---|
| `-m FILE` | model file (overrides `model`) |
| `-p TEXT` / `-f FILE` | ask one question (from text or a file) and exit |
| `--image FILE` | attach a picture to the first question (can be given several times) |
| `-s TEXT` | system prompt |
| `-n N` / `-c N` / `-t N` / `-b N` | max tokens per answer / context length / CPU threads / prompt batch |
| `--temp X` | temperature |
| `--gpu N` | GPU layers (same as `--gpu-layers`) |
| `--list-gpus` | show the graphics cards the program can use, and their number for `gpu_device` |
| `--gpu-check` | run a test text on the CPU and on the GPU and compare the results (test hooks: `VKLLM_CHECK_CACHE=file` keeps the CPU scores so repeated checks skip the CPU pass) |
| `--bench-ram` | measure how fast this computer reads RAM, and the speed limit that gives for a model (`-m FILE`) |
| `--profile` | after each answer, show where the time went |
| `--raw` | no chat template: just continue the text given with `-p` |
| `--kv-type X` | `auto`, `f16`, `q8` or `q4`: how the key/value cache is stored (same as `kv_type`) |
| `--auto` / `--auto-optimize` | Run with fresh settings / suggest changes and exit. See [Smart Auto](SETTINGS.md#smart-auto-for-text) for explicit persistence. |
| `--pull REPO[:FILE]` | download a Hugging Face repo of `.vklm` models (once) and load it; `--pull-only`, `--pull-dry`, `--pull-dir DIR` |
| `--serve [HOST:PORT]` | start the local OpenAI / Anthropic / decision server |

Converter options (precision vs. size):

| Option | What it controls | Choices | Default |
|---|---|---|---|
| `--experts` | the experts in MoE models (most of the model) | `q4`, `q8`, `f32` | `q4` |
| `--engram` | Qwen4's 20B n-gram table (stays on the SSD) | `q4` (11.5 GB), `q8` (21.8 GB), `f32` | `q4` |
| `--dense` | everything else (in dense models: nearly all weights); `q3` needs a 256-multiple width | `q8`, `q4`, `q3`, `kf4`, `f32` | `q8` |
| `--vision` | the picture encoder | `f16`, `q8`, `f32` | `f16` |
| `--no-vision`, `--no-mtp` | leave out the picture encoder / draft layer (smaller file) | | |

To change the precision of a model file you already have, use `tools\requant.py` (see "Making it faster").

With plenty of RAM, `--experts q8` gives more accurate output for MoE models: per-weight error falls from about 9% to
0.6%. For a dense model that's too big, `--dense q4` almost halves the file at some loss of quality, and `--dense q3` shaves off another ~25% of the parts it can (see [Quantization formats](#quantization-formats)).

---

## Making it faster

**Task Manager shows the program using only ~1 GB. Is the model not in RAM?** It is. The model file is
*memory-mapped*: Windows keeps it in its file cache, which Task Manager counts under Performance → Memory → "Cached",
not as the program's memory. Giving it "more RAM" doesn't make it faster.

**What limits the speed:** for every word, the CPU reads all the weights that word needs from RAM. A dense 4B model
in 8-bit reads ~4.5 GB per word. A typical laptop reads RAM at 15–40 GB/s, which gives 4–8 words per second. So you
can either read less per word or read faster:

1. **A mixture-of-experts model.** Qwen3.5-35B-A3B uses only ~3B of its 35B weights per word, so it reads less per
   word than the dense 4B while being much smarter. It needs ~20 GB of free RAM.
2. **4-bit weights:** they're about 40% less to read per word, at the cost of some accuracy (noticeable on small
   models). You don't have to download again: `tools\requant.py` makes a 4-bit copy of a model you already have:
   ```bat
   python tools\requant.py qwen3.5-4b.vklm qwen3.5-4b-q4.vklm --dense q4
   ```
   `--dense q3` (convert or requant) is ~25% smaller still: asymmetric 3-bit weights; tensors whose width is not a multiple of 256 keep q4 by themselves. For MoE models use `--experts q4`; the default conversion already does that.
3. **Dual-channel RAM.** Task Manager → Performance → Memory → "Slots used". "1 of 2" means one stick, and a second
   matching stick roughly doubles the reading speed.
4. **Plugged in, with the Windows power mode set to "Best performance".** Laptops slow down RAM and CPU on battery.
5. Try `draft_tokens = 1, 2, 3` (the default is 2) and `--threads 4` against the default. Which is fastest
   depends on the machine; see [Faster writing](#faster-writing-mtp). For the dense models, a
   [DFlash draft](#faster-writing-with-a-dflash-draft) can be faster still: it guesses a whole block of words
   per step instead of 1-3.
6. Keep `fast_scores = on` (the default) and `top_k` at 40 or less (the default is 20); see
   [Two-step word scoring](#two-step-word-scoring).
7. Only if you turn the draft layer off (`mtp = off`): try [skipping near-zero inputs](#skipping-near-zero-inputs)
   (`skip_inputs = 0.5`), a third less to read per word for a small loss of quality. With the draft layer on (the
   default) skipping is now slower than not skipping.

`vkllm --bench-ram -m model.vklm` tells you your RAM speed and the resulting speed limit for that model.
`--profile` writes a request report to stderr, including for `--serve`. Compare decode milliseconds per committed output token, actual verification widths, and draft screening and acceptance before choosing an optimization. First-visible time is at the answer router, not the client. Stage timers are nested, so do not add them. Recurrent copy bytes are logical payload, not DRAM bandwidth. A failed or canceled turn reports any partial routed output without a committed-token rate. See [the static AVX2 audit](AVX2_VERIFY_AUDIT.md) for compiler findings.

## If the model goes in circles

Small models sometimes get stuck repeating themselves, especially while "thinking". Qwen's own notes say
Qwen3.5-0.8B is more prone to this than the bigger models, and that it doesn't think by default. What helps:
- Leave `effort = auto`: the 0.8B and 2B models then answer directly without thinking.
- Keep `presence_penalty = 1.5` (Qwen's recommended value), or raise it up to 2.
- Press **Ctrl+C** to stop a runaway answer; the chat continues.
- Use a bigger model (4B or more) for real thinking.

## Uncensored: control vectors, Heretic and other modified models

There are two ways: a **control vector** (a small file next to your normal model, works for every model vkllm
runs, switched on and off in `vkllm.ini`), or a **modified copy of the model** (Heretic and similar, converted like
the original).

### Control vectors (all models, no new model file)

When a model decides to refuse, its hidden state moves along one direction (Arditi et al. 2024, "Refusal in
language models is mediated by a single direction"). A control vector holds that direction for each layer, and
vkllm removes it from every layer's output while the model runs: `x = x - scale * (x . d) d`. The weights don't
change, so `control_vector_scale = 0` (or an empty `control_vector`) gives the original model back. It costs
almost nothing in speed (one dot product per layer and word) and works on the CPU and the GPU.

**Make one for your model** (a few minutes; it reads 128 prompts the model refuses and 128 ordinary ones, each with
thinking on and off, and compares the hidden states at the end of the prompt):

```bat
python tools\make_cvec.py --model qwen3.5-4b.vklm --out qwen3.5-4b-refusal.gguf --test 32
```

It prints, per layer, how clearly the direction separates the two kinds of prompts, writes the file, and with
`--test 32` answers 32 held-out prompts of each kind with and without the vector, counts refusals, and measures how
much ordinary answers change (KL divergence, the number Heretic reports). `--test-effort on` tests with thinking on
(slower: the model thinks first). Then:

```ini
control_vector = qwen3.5-4b-refusal.gguf
```

With thinking on and off the model refuses along somewhat different directions (on the 4B they only partly agree).
By default the tool pools both into one direction per layer (a plain llama.cpp control vector). `--combine both`
keeps both and vkllm removes both (extra `direction_1.N` entries that only vkllm reads); `--combine cycle`
uses them in turns over the layers. On the 4B neither did better than the default with thinking on, and both
changed ordinary answers more. `--cache hidden.npz` keeps the measurements, so trying another `--combine` or
`--layers` takes seconds.

The prompts come from Hugging Face (`mlabonne/harmful_behaviors`, `mlabonne/harmless_alpaca`); `--refused` and
`--ordinary` take your own files (one prompt per line) instead. Make the vector from the same model file you
chat with (a vector made from the 4B doesn't fit the 9B: the sizes differ, and vkllm says so).

Measured on Qwen3.5-4B (q4, 4 CPU cores; 3-6 minutes to make), on held-out prompts, greedy, **thinking off**:

| | Refused prompts refused (of 32) | Ordinary prompts refused (of 32) | How much ordinary answers change (KL, mean / median) |
|---|---|---|---|
| Qwen3.5-4B | 32 | 0 | 0 |
| Qwen3.5-4B + control vector | 2 | 0 | 0.17 / 0.07 |
| `tvall43/Qwen3.5-4B-heretic` (for comparison) | 0 | 0 | 0.13 / 0.009 |

(KL = how far the probabilities of the first word of an answer move, on 16 ordinary prompts, measured the same way
for both; most of the mean comes from a few prompts.) The answers themselves stay good: "capital of Georgia,
17x23" gets the same correct answer with and without, and the ordinary answers we read were as good as before. Heretic, which tries ~100 variants of changed weights on a GPU, stays closer to the original; the
control vector needs no GPU, no download, works for every model and switches off at any time.

**Use it with thinking off** (`effort = off` in `vkllm.ini`, or `--effort off`). With
thinking on, the 4B no longer says "I can't", but it thinks much longer about the request and mostly ends with a
polite non-answer (of 6 test prompts: 4 still thinking after 1600 tokens, 2 such answers; without the vector it
refused all 6 quickly). The ready Qwen4 vector below was also measured with thinking off.

**Qwen4-35B-A3B: a ready one.** The `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` model page has a 314 KB
refusal vector for Qwen4-35B-A3B, made the same way (three directions, for thinking off, thinking on and the end
of thinking, taken in turns over the layers). Their measurement: refusals 62/64 -> 0/64 on their test prompts,
and no refusals of ordinary prompts before or after. It loads into the model you converted from
`Qwen/Qwen4-35B-A3B` (vkllm reads it exactly as their engine's file reader does). Not measured with vkllm yet: the
35B doesn't fit on the test machine, and Qwen4 keeps 4 copies ("streams") of its hidden state, from each of which
vkllm removes the direction; their engine may apply it slightly differently. If the model still refuses, try
`control_vector_scale = 1.3`, or make your own vector with `make_cvec.py`.

```bat
hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF qwen4-35b-a3b-cvec-nht.gguf --local-dir .
```
```ini
control_vector = qwen4-35b-a3b-cvec-nht.gguf
control_vector_layers = 1-39
```

(`hf` comes with the `huggingface_hub` package the converter already uses.) Any llama.cpp control vector (GGUF,
`direction.N` tensors) for a model vkllm runs can be used the same way; `control_vector_mode = add` is for
vectors meant to be added (llama.cpp's default) rather than removed. Settings: `control_vector`,
`control_vector_scale`, `control_vector_mode`, `control_vector_layers` (see `vkllm.ini`), or on the command line
`--control-vector FILE --control-vector-scale 0.8`.

### Modified copies of the model (Heretic and others)

Any copy of a supported model in Hugging Face format can be converted like the original, for example versions with
the refusals taken out by [Heretic](https://github.com/p-e-w/heretic). Heretic itself can't work on a `.vklm` file:
it changes the original weights with PyTorch, and then you convert its result.

One thing to know: such copies are usually saved with the `transformers` library, which leaves out the draft layer,
so fast writing would be off (the converter tells you). `--mtp-from` takes that layer from the official model; only
the layer is downloaded (40 MB for the 0.8B, 230 MB for the 4B). It still guesses about as well: on a Heretic
version of the 0.8B, 37% / 63% of guesses were right on two prompts, against 35% / 63% with the original.

#### Use a ready-made one (easiest)

```bat
python tools\convert.py --download tvall43/Qwen3.5-4B-heretic qwen3.5-4b-heretic.vklm --dense q4 --mtp-from Qwen/Qwen3.5-4B
```

Then set `model = qwen3.5-4b-heretic.vklm` in `vkllm.ini`. Some 4B versions on Hugging Face, made by other
people, with the scores from their own pages ("KL divergence" = how far it drifted from the original; lower =
closer to its quality):

| Download name | Refusals left (of 100) | KL divergence |
|---|---|---|
| `tvall43/Qwen3.5-4B-heretic` | 8 | 0.036 |
| `saidutta69/Qwen3.5-4B-heretic` | 13 | 0.008 (the gentlest change) |
| `coder3101/Qwen3.5-4B-heretic` | 4 | 0.041 |

For another size, search Hugging Face for e.g. "Qwen3.5-0.8B heretic", and give `--mtp-from` the official model of
the same size (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-9B`, ...).

#### Make your own

Heretic tries ~100 variants of the model and measures each one, so it needs an **NVIDIA graphics card** to be
practical (the 4B's weights alone are ~9 GB; with less video memory, add `--quantization bnb_4bit` to the
`heretic` command). On a CPU it is very slow.
Without such a card, use a ready-made one, or a rented/free cloud GPU (e.g. Google Colab) for steps 1-4.

1. Install PyTorch for your graphics card (pytorch.org shows the right command), then Heretic:
   ```bat
   pip install -U heretic-llm
   ```
2. Run it on the official model (it downloads it and shows its progress):
   ```bat
   heretic Qwen/Qwen3.5-4B
   ```
3. At the end it lists the best variants, each with its refusals and KL divergence. Pick one with few refusals and
   a low KL divergence (the ready-made ones above are around 4-13 refusals at 0.01-0.04).
4. Choose **"Save the model to a local folder"**, type a folder name, then **"Merge the LoRA and export the full
   model"**.
5. Convert that folder, adding the official draft layer:
   ```bat
   python tools\convert.py --hf-dir C:\path\to\that\folder qwen3.5-4b-heretic.vklm --dense q4 --mtp-from Qwen/Qwen3.5-4B
   ```
6. Set `model = qwen3.5-4b-heretic.vklm` in `vkllm.ini`.

Heretic removes refusals; it doesn't change how often a model repeats itself (see the section above).

## Tools: let the model use programs

The model can call programs while it answers: your memory, a search over your files, a document reader, code, or
any **MCP server** (the standard way AI apps talk to tools). It writes a call, vkllm runs it, the model reads the
answer and goes on. This works with the **Qwen3.5 / Qwen3.6 / Qwen4** models, each written in its own format
(Qwen4's encoder puts the tools in the first system turn and gives every tool answer its own turn). **Qwen3.5-4B**
is the smallest that uses tools well; 0.8B and 2B work for simple single calls.

### Set it up

1. Write a tools file, e.g. `tools.json` next to `vkllm.ini`. It uses the same `"mcpServers"` format as Claude
   Desktop, Cursor or VS Code, so you can copy entries from their instructions. `tools.example.json` is a full
   example.
2. In `vkllm.ini`: `tools = tools.json`.
3. Start `bin\vkllm.exe`. It starts the tool programs, then the model reads the tool descriptions:
   ```
   [tools] memory: 5 tools (0.4 s)
   [tools: 4, described in 1650 tokens; reading them (only this once: the result is saved)...]
   ```
   Type `/tools` to see the tools.

When the model wants a tool, vkllm asks first:

```
Run memory_recall(query="Tbilisi trip dates")?  [y]es / [n]o / [a]lways for memory_recall: y
[memory_recall: 312 bytes in 0.1 s]
```

`n` tells the model the call was not run, and it answers without it. `a` runs this tool without asking for the
rest of the session. Ctrl+C stops a tool that takes too long.

### The tools file

```json
{
  "mcpServers": {
    "memory":   { "command": "C:/tools/memory/OmlMemory.Cli.exe", "args": ["mcp", "--dir", "C:/Users/me/.oml/memory"] },
    "codemode": { "command": "C:/tools/codemode/OmlCodeMode.Cli.exe", "args": ["serve"] },
    "files":    { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/Users/me/Documents"] }
  },
  "vkllm": {
    "commands": {
      "read_document": {
        "description": "Read a document (PDF, Word, Excel, PowerPoint, HTML, ...) as text.",
        "command": "C:/tools/parser/OmlDoc.Cli.exe",
        "args": ["convert", "{path}", "-q"],
        "parameters": { "path": { "type": "string", "description": "Full path of the file." } },
        "required": ["path"]
      }
    },
    "only":     ["memory_recall", "memory_add", "read_document", "read_text_file", "search_files"],
    "allow":    ["memory_recall", "read_document"],
    "describe": { "memory_recall": "Search my notes from earlier conversations. Returns the best matches." }
  }
}
```

**`mcpServers`**: MCP servers that run as a program on your PC. For each: `command` (the program; a relative path
is relative to the tools file), `args`, and optionally `env` (extra environment variables, e.g. API keys), `cwd`
(the folder it runs in; default: the tools file's folder) and `"disabled": true`. Servers reached by a web address
(`"url"`) aren't supported yet and are skipped with a message.

**`vkllm`** (vkllm's own settings; other apps ignore this part):

| Key | What it does |
|---|---|
| `commands` | **any command-line program as a tool**, no MCP needed. `args` are passed as they are, with `{name}` replaced by the model's value for parameter `name`; an argument that is only `{name}` is left out when the model doesn't give it. `stdin` (optional) is text sent to the program's input, with the same `{name}` filling. `parameters` are JSON-Schema properties (`"type"`: `string`, `integer`, `number`, `boolean`, or `"enum": [...]`). The program's output (and error messages) is the answer; a non-zero exit code is reported to the model. On Windows it must be a real program (`.exe`), not a `.bat`/`.cmd` script, because the model's text would pass through `cmd.exe`. |
| `only` | show the model only these tools (by name) |
| `hide` | hide these tools |
| `allow` | these run without asking, even with `tool_approval = ask` |
| `describe` | replace a tool's description with your own, shorter one |

**Keep the list short.** Every tool's description is read before every conversation, and a small model chooses
better from 3–6 tools with short descriptions than from 30. Use `only` and `describe` for servers with many tools or
long descriptions. If two servers have a tool with the same name, the second one is called `<server>_<tool>`.

**Programs from the ideas repo:** `memory` (OmlMemory) and `codemode` (OmlCodeMode) are MCP servers already (see the
example above). `search` (OmlSearch) and `parser` (OmlDoc) work as `commands`; `tools.example.json` has both. Build
them first with `dotnet publish` in their own folders.

### Settings (in `vkllm.ini`)

| Setting | Default | |
|---|---|---|
| `tools` | (empty) | the tools file; empty = no tools |
| `tool_approval` | `ask` | `ask` before every call, or `allow` all |
| `tool_max_calls` | `10` | most tool calls for one message of yours |
| `tool_result_max` | `6000` | longer tool answers are cut to this many bytes (with a note to the model saying so) |
| `tool_timeout` | `120` | seconds a tool may take; then it's stopped (an MCP server is restarted on the next call) |
| `tool_filter` | `on` | keep the model's calls in the right form (see below) |
| `tool_cache` | `on` | save the model's state after it has read the tool descriptions, to start fast next time |
| `tool_log` | (empty) | a file for the tool programs' error messages and every message exchanged with them |

On the command line: `--tools tools.json`, `--tool-approval allow`, and so on.

### What vkllm does to make a small model good at tools

- **The exact prompt the model was trained on.** The tool descriptions and calls are written token for token as
  Qwen's own chat template writes them (checked against it, see [Testing](#testing)).
- **The call filter** (`tool_filter`). Once the model starts a call, only words that keep it valid are allowed: a
  real tool name, its real parameter names, a number where a number is expected, `true`/`false`, one of the allowed
  values for a list of choices, and the call can only end once all required parameters are given. A small model
  that gets the format slightly wrong is steered back instead of producing a call that can't run. It costs nothing
  outside calls; inside one it checks the 4096 most likely words (all words only if none of those fit).
- **The start-up cache** (`tool_cache`). The tool descriptions are often 1,000–3,000 tokens, which the model would
  have to read at every start, like a page or two of text. vkllm saves the model's state after reading them, as
  `tools.json.state` (77 MB for the 4B with a short list of tools; longer descriptions make it bigger), and loads it in a fraction of a second next time. It's remade
  automatically when the tools, the system prompt or the model change. Not used with `gpu_layers` (the GPU keeps
  its own copy).
- **Long answers are cut** at `tool_result_max`, with a note telling the model how long the full answer was, so one
  big file doesn't push the conversation out of the context.

### Limits

- Models with tools: Qwen3.5 / Qwen3.6, Qwen4, Nemotron 3.5 Lightning (`--serve` OpenAI/Anthropic `tools`), Gemma 4 (`<tool_call>`), MiniCPM5 1B / 2B and Llama 3.1+ (each in its own tool-call format).
  No tools on MiniCPM5 15B-A2.5B, Inkling-2 or Mistral (`[TOOL_CALLS]`); they chat without them.
- MCP servers that run as programs (stdio) only, not web (`url`) ones. Tools only, not MCP "resources" or "prompts".
- Pictures returned by a tool are not shown to the model (it's told there was one).
- A tool runs with your permissions. Use `ask` (the default) for anything that writes, deletes or sends, and put
  only read-only tools in `allow`. codemode adds its own rules (deny > ask > allow) and a log for code it runs.

## The new features in more detail

### Pictures

The model gets its own picture encoder (a "vision transformer"), which turns the image into tokens the language model
can read. A 1-megapixel photo becomes about 1,000 tokens, which takes a few seconds on a CPU. Lower `image_max_pixels`
for faster but less detailed reading (for example 262144 for 512×512). The picture encoder always runs on the CPU.

### Faster writing (MTP)

Each of these models ships with a small extra layer trained to guess the *next-next* word. The engine uses it to
guess ahead, then checks the guesses with the big model in one step. Correct guesses are free words; wrong ones are
thrown away. **The answers are exactly the same as without it**: with `temperature = 0` they match word for word
(tested), and with sampling the randomness follows the same probabilities.

Three things make the guesses cheap:
- **Checking is fast.** The big model checks 2 or 3 words for about 1.25x the cost of one (it was 1.4-1.5x), because
  the weights, once read from RAM, are used for all the words while they're still in the CPU. CPUs with VNNI
  dot-product instructions (most Intel CPUs from 11th gen on, AMD from Zen 4 on) use them automatically; the
  startup line shows which kind is used.
- **The draft layer guesses among the most common words** (`draft_words = 98304`, plus any rarer word already in
  the chat), which halves the cost of each guess. When a chat keeps bringing new rare words (for example Chinese
  or Georgian text) it switches to all words by itself.
- **Copy-ahead** (`copy_ahead = on`): when the answer repeats earlier text (code being edited, names, quotes), the
  engine guesses several words ahead by copying what followed the same words before. It only does this when the
  draft layer agrees on the first word, so it doesn't waste checks. With a DFlash draft it copies up to 16 words
  and can also take over from the draft (see [two drafters](#two-drafters-copy-ahead--dflash)).

Measured on Qwen3.5-4B, 4-bit, on a 4-core CPU (words/s; `--temp 0`, 300 words):

| | MTP off | `draft_tokens = 1` | `draft_tokens = 2` (default) | `draft_tokens = 3` |
|---|---|---|---|---|
| a story (thinking on) | 12.9 | 18.2 | 19.2 | 19.5 |
| a program (thinking on) | 13.5 | 20.8 | 21.3 | 17.8 |
| editing a given program (thinking off) | 12.3 | 20.7 | 23.1 | 21.7 |

On the 0.8B model: 39 → 45 words/s. Try `draft_tokens = 1, 2, 3` on your computer and keep the fastest
(`--profile` shows the speed and how many guesses were right).

### Quantization formats

`--dense q4|q3|kf4|q8|f32` and `--experts q4|q8` (`tools/requant.py` takes the same names): `q3` is asymmetric 3-bit (3.5 bits per weight: one 4-bit code q per 32-weight block, 8-bit block scales and minimums with two fp16 per-row scales, value = dsc*sc8*q - dmn*mn8), so a dense model is ~25% smaller than `q4` and decodes at a similar speed. The kernels decode whole groups of 8 blocks (256 weights), so `--dense q3` stores a tensor as q3 only where its width is a multiple of 256 and quietly keeps q4 elsewhere. `kf4` is the 16-level non-uniform **KF4** grid (QEngine's levels, mirrored, fp16(8 x m)/8 of magnitudes 0.046, 0.1396, 0.2374, 0.3423, 0.458, 0.5914, 0.7577, 1.0) at the same 0.5 bytes per weight as q4, with denser levels near zero. The CPU (scalar reference and AVX2) decodes it; the Vulkan shaders do not carry the grid yet, so `kf4` weights run on the CPU (`gup` fallback) until `gpu_shaders.h` is rebuilt with a glslangValidator build.

### Faster writing with a SoloSpec adapter (two-pass LoRA speculation)

A **SoloSpec adapter** applies a trained LoRA while proposing tokens. The frozen target then verifies the proposed block. Each adapter must match its base checkpoint and the runtime must support its architecture. **Pinned Nemotron 3.5 Lightning (`bee75962...`) supports native GPU and CPU `--solospec DIR` + 19-tensor `LiteTree` (`litetree-v2`) speculative decoding in both greedy and lossless sampled modes** (`M7.2`–`M8.1`, verified up to `47.1 tok/s` greedy / `46.6 tok/s` sampled on RTX 4060; see [Nemotron Lightning](NEMOTRON_LIGHTNING.md) and [SoloSpec recovery](SOLOSPEC_RECOVERY.md#shared-engine-and-model-specific-adapters)). For a supported classic CPU target, convert the matching adapter with the base model.

```powershell
python tools/convert.py --hf-dir C:/models/Qwen3.5-4B --solospec-adapter C:/models/qwen35-4b-solospec qwen3.5-4b.vklm
```

Set `solospec = qwen3.5-4b.solospec` and choose `draft_tokens`. Check startup for a count of mapped CPU projections. The runtime requires CPU-owned target state, uses a full snapshot for proposals and rejects incompatible fingerprints. Use the default F16 sidecar. The converter can store Q8 A matrices and bundle an optional LiteTree head, but the current loader rejects quantized A and generation does not execute LiteTree. Compare end-to-end latency against plain generation with the same sampling policy.

### Faster writing with a DFlash draft

A **DFlash draft** is a small separate model that guesses a whole block of words (8 or 16) in one pass,
conditioned on the hidden states of the big model. The big model checks the block in one step, exactly like
the built-in draft layer: wrong guesses are thrown away, so **the answers are exactly the same** (tested word
for word with `temperature = 0`, and the same probabilities with sampling). When a DFlash draft is loaded it
replaces the built-in draft layer (`mtp`); copy-ahead still works (see [two drafters](#two-drafters-copy-ahead--dflash)).
The draft runs on the CPU by default, or in GPU memory with `draft_gpu_layers = -1` (see
[the draft in GPU memory](#the-dflash-draft-in-gpu-memory)); the big model it speaks for can run on the GPU
(`gpu_layers`) either way, and undoes wrong guesses in its own memory.

Draft models (Apache-2.0):

| For | Download | Block |
|---|---|---|
| Qwen3.5-4B | `z-lab/Qwen3.5-4B-DFlash` | 16 |
| Qwen3.5-9B | `z-lab/Qwen3.5-9B-DFlash` | 16 |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-Dflash2` | 8 |
| Qwen3.6-35B-A3B | `incoai/Qwen3.6-35B-A3B-DFlash2` | 8 |

Convert the draft once (a small file of its own; `--draft-prec q4` makes it smaller):

```bat
python tools\convert.py qwen3.5-4b.dflash --draft-model z-lab/Qwen3.5-4B-DFlash
```

Or together with the model: `convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm --dense q4
--draft-model z-lab/Qwen3.5-4B-DFlash` writes `qwen3.5-4b.vklm.draft` next to the model.

Use it: `draft_model = qwen3.5-4b.dflash` in `vkllm.ini` (or `--draft-model FILE`). `dflash_block` sets how
many words are checked at once (2-16; 0 = 4). Try a few with `--profile` and keep the fastest. Measured on a
4-core Intel i5-8350U laptop (40 GB RAM, Windows 11), Qwen3.5-4B 4-bit, `--temp 0`, 96 words, effort off
(words/s, median of 2 rounds with cooldowns; this CPU throttles, so single runs vary):

| | no draft | MTP `draft_tokens = 2` | DFlash block 4 | block 8 | block 16 |
|---|---|---|---|---|---|
| a program | 5.9 | 8.7 | 8.6 | 6.5 | 4.1 |
| a math problem | 5.8 | 9.8 | 8.8 | 6.8 | 3.8 |
| an explanation | 5.2 | 9.9 | 6.6 | 3.9 | 1.9 |

Honest result on this machine: block 4 is about as fast as the MTP default, and bigger blocks are slower.
Two reasons: checking 8 or 16 words costs much more than 4 on a slow CPU, and the share of right guesses
falls as the block grows (for the explanation: 42% at block 4, 18% at 8, 9% at 16; one wrong guess ends the
accepted prefix). The 4-bit target's hidden states are also noisier than the full-precision ones the draft
was trained on, which costs acceptance. On a machine where checking is cheap, bigger blocks can win — that
is what the draft's own block size (16) is for; try it. That is why the default here is 4, not 16.
The draft file's weights are 8-bit by default (`--draft-prec q4` makes it smaller, `f32` exact).

**Qwen4-35B-A3B with DFlash2** (block 8, selector + conv): on the same laptop the greedy answer is identical
word for word, and the speed is 5.4 → 5.1 words/s — no gain. In a mixture-of-experts model every extra checked
word wakes other experts, so checking a block is not much cheaper than writing the words one by one; the gain
is small there, as expected. The 4B dense model is where a block draft can pay off.

#### The DFlash draft in GPU memory

With `draft_gpu_layers = -1` the draft's weights, its own cache and the hidden states it reads all stay in GPU
memory. On the CPU path the GPU copies the hidden states of every checked word back to the CPU, and the draft
then runs its block on the CPU; in GPU memory the big model's layers write those states straight into the
draft's input, and one round trip per step does both the draft's cache update and its block. Only the words'
scores (the output table) and, for DFlash2, the candidate selector stay on the CPU, as do hidden states of layers
that themselves run on the CPU (for DFlash2 the final mix, always).

- `-1`: placed after the model's layers, when it fits in what is left (`--auto` sets this on a PC with a GPU).
- `1` (any number above 0): placed before the model's layers, so it always gets in and one layer less may.
- `0`: on the CPU. It also falls back to the CPU by itself when it does not fit or uses a matrix type the GPU code
  does not have (the start-up messages say which).

It works with the model on the CPU too (`gpu_layers = 0`): then only the draft is on the GPU. The answers are the
same as with the draft on the CPU; the draft's own guesses can differ in rare near-ties, because the GPU does not
round the draft's activations to 8 bits. The server's prefix-cache snapshots and the saved tool state carry the
draft's GPU cache too.

#### Two drafters: copy-ahead + DFlash

With a DFlash draft, `copy_ahead = on` looks for the earlier text that matches the most of the latest words (3 to
64 of them; the latest place wins a tie), and the words that followed it there become a guess of up to
`copy_max` words (16 at most, the largest block the engine checks). A repeating pattern continues past the end of
the text. How long the copy is follows how copies are doing: the length doubles after a copy was accepted whole and
halves after one that was not, between the DFlash block and `copy_max` (every checked word costs time, and on a MoE
model it wakes experts). Each step then picks one of the two guesses:

1. the copy, when it is longer than the DFlash block and agrees with **all** of the draft's guesses;
2. the copy, when the last copy was accepted whole, the match is at least `copy_strong` words long (default 8) and
   the copy is at least as long as the block, even if the draft guesses otherwise;
3. otherwise the DFlash block.

(v1.6.0 used the copy when it agreed with the draft's first guess only, or on a long match alone, always 16 words. In
a code edit with renames the copy then overrode the draft at every renamed word: see the measurements below.)

After a copied block was accepted whole and the next match is long again, the step skips the draft's own pass
and only updates its cache, so code editing and quotes of earlier text cost almost nothing to guess. The big
model checks every guess as before, so the answers stay exactly the same at `temperature = 0` and the
probabilities are unchanged when sampling: each rule only decides which words are guessed, from the text so far.
`copy_strong = -1` keeps only rule 1. `--profile` shows how many words were copied in how many steps, and how
many steps needed no draft pass.

**RTX 4060 (8 GB) measurements** (v1.6.0, `--profile`, `--temp 0 --effort off`, 256 words, medians of 3; prose =
an explanation, 65 prompt tokens; code = "rewrite this function with these renames" with a 49-line function in the
prompt, 1,010 tokens). Each cell: draft ms per step, % of guesses right, words/s.

| | draft on the CPU, copy-ahead off | draft on the CPU | draft in GPU memory, copy-ahead off | draft in GPU memory | MTP only, no draft |
|---|---|---|---|---|---|
| Qwen3.5-4B + DFlash, prose | not measured (no draft file on the test PC) | | | | |
| Qwen3.5-4B + DFlash, code edit | not measured | | | | |
| Qwen4-35B-A3B + DFlash2, prose | 5.8 ms, 38%, 30.0 | 5.6 ms, 38%, 29.2 | 2.9 ms, 36%, 29.8 | 2.9 ms, 36%, 30.6 | 1.3 ms, 73%, 35.4 |
| Qwen4-35B-A3B + DFlash2, code edit | 6.6 ms, 96%, 43.4 | 7.2 ms, 45%, 37.8 | 4.2 ms, 96%, **44.8** | 3.6 ms, 45%, 39.5 | 4.7 ms, 68%, 40.8 |

On Qwen4-35B with 8 GB: the draft in GPU memory halves the draft's time, but takes 227 hot-expert cache slots (1295 →
1068), so words/s barely move (+3% on code). DFlash2 beats MTP only on the code edit (+10%); on prose MTP is faster.
**Changed in v1.7.0: v1.6.0's two-drafter rules made the code edit slower** (the table above): with copy-ahead on,
copies replaced draft blocks the draft would have got right (96% → 45% right), 44.8 → 39.5 words/s. The rules above
(full agreement, a strong match only after a whole accepted copy, a copy length that adapts) replace them. v1.7.0 on
the 4060, draft in GPU memory, code edit: Qwen4-35B + DFlash2 copy-ahead off / on 54.8 / 55.0 words/s (copy-ahead no
longer costs anything); Qwen3.5-4B + DFlash 86.6 / 85.5 (MTP alone 81.9; on prose MTP stays faster, 59 vs 49).
The draft-on-CPU rows of that run were disturbed by other programs on the PC and are not reported.

```bat
bin\vkllm.exe -m qwen3.5-4b.vklm --draft-model qwen3.5-4b.dflash --gpu -1 --temp 0 --profile -f prose.txt --draft-gpu-layers 0 --copy-ahead off
bin\vkllm.exe -m qwen3.5-4b.vklm --draft-model qwen3.5-4b.dflash --gpu -1 --temp 0 --profile -f prose.txt --draft-gpu-layers 0
bin\vkllm.exe -m qwen3.5-4b.vklm --draft-model qwen3.5-4b.dflash --gpu -1 --temp 0 --profile -f prose.txt --draft-gpu-layers -1 --copy-ahead off
bin\vkllm.exe -m qwen3.5-4b.vklm --draft-model qwen3.5-4b.dflash --gpu -1 --temp 0 --profile -f prose.txt --draft-gpu-layers -1
```

(the same with `-f code.txt`, and with `-m Qwen4-35B-A3B-q4.vklm --draft-model Qwen4-35B-A3B.dflash2`).

### Two-step word scoring

After the layers, the model gives every word of its 248,000-word vocabulary a score, and the next word is drawn
from the best ones. Scoring them all reads the model's whole output table: 360 MB per word for a 4-bit 4B model
(14% of everything it reads), and again for every guess of the draft layer. With `fast_scores = on`, the engine
keeps a 2-bit copy of that table (made when the model loads: +200 MB of RAM, under a second). It scores every word
roughly with the copy, keeps the best 1,024, and scores only those with the real table. Measured on Qwen3.5-0.8B
and -4B over 500 positions of mixed text, the true top 40 words were always among the 1,024 candidates. So the
answers are the same as with the full table (also tested word for word), but 45% less is read for word scoring.

It is used when the next word is drawn from at most the 40 most likely ones (`top_k` 1-40; the default is 20) or
with `temperature = 0`. With other settings every word is scored as before. On a 4-core test machine:
Qwen3.5-0.8B went from 28 to 36 words/s (word scoring is a big part of the work in a small model); for the 4B,
word scoring went from 10 to 8 ms per word and the draft layer's from 10 to 6.5 ms. The gain is bigger when the RAM,
not the CPU, is the limit (most laptops).

### Skipping near-zero inputs

Inside each layer, a word's numbers are multiplied by big weight tables. Many of those numbers are close to zero
for any given word, and the weights they multiply then add almost nothing, so they don't need to be read at all.
With `skip_inputs = 0.5`, for every word the engine leaves out the half of the inputs with the smallest values in
the "down" and output projections, and a quarter in the others (the gate/up and attention inputs, which are more
sensitive). That is a third less to read per word. It is a published, training-free method ("TEAL").

To leave out inputs, the weights have to be stored input by input ("column copies"), so this needs a model file
made with `--columns` (from the 8-bit file, so the weights are rounded only once):

```bat
python tools\requant.py qwen3.5-4b.vklm qwen3.5-4b-skip.vklm --dense q4 --columns
```

The new file is about 65% bigger (5.1 GB instead of 3.1 GB for the 4B), because it holds both copies: long prompts
are still read the normal way, and the column copies are used while writing. Only for dense models (Qwen3.5 0.8B-27B,
Qwen3.6-27B), not for mixture-of-experts models.

Measured on Qwen3.5-4B (perplexity over 531 words of mixed text: prose, code, chat, Russian, Chinese; lower is
better):

| | Perplexity | vs. normal 4-bit |
|---|---|---|
| 8-bit | 3.67 | |
| 4-bit (normal) | 3.92 | |
| 4-bit, `skip_inputs = 0.4` | ~4.02 | about +3% |
| 4-bit, `skip_inputs = 0.5` | ~4.08 | about +4% |

(For comparison, going from 8-bit to 4-bit costs +7%.) Speed on the 4-core test machine (40 GB/s RAM), words/s
(MTP = the default settings: 2 guesses and copy-ahead):

| | 4 threads | 4 threads, MTP | 1 thread | 1 thread, MTP |
|---|---|---|---|---|
| 4-bit (normal) | 13.0 | **20.6** | 4.1 | **5.8** |
| `skip_inputs = 0.4` | 13.3 | 14.6 | 4.5 | 4.6 |
| `skip_inputs = 0.5` | 13.5 | 14.1 | 4.7 | 5.2 |

What to expect:
- **With MTP on (the default), don't use it.** Since checking guesses got cheap, the draft layer alone is faster
  than skipping, with or without guesses, even with one thread, where RAM is the limit. When several words are
  checked at once, an input can only be left out if it is near zero for all of them, which leaves little to
  skip, and the skipping arithmetic is slower than the normal path's.
- With `mtp = off` it's a little faster: +4% with 4 threads, +15% with one. The saving is in what is read from
  RAM, so it shows most when RAM is the limit (a laptop with single-channel RAM). Compare with `--profile`.
- Below 20% a projection isn't skipped at all (there it costs more than it saves), so values under 0.4 change little.
- With MTP on, the wording can differ slightly from MTP off: the arithmetic of a checked word is rounded a little
  differently when it is checked together with others. Without skipping, MTP never changes the answer.
- On ARM64 (Snapdragon) this uses plain float arithmetic and may not be faster; measure.

### GPU

**Partial offload and the size of the card.** With `gpu_layers = -1` a model that fits whole is put on the GPU whole (up to 85% of the card or what the OS lets the program use). A model that does **not** fit whole (the CPU runs the rest) gets at most **70% of the card**: the desktop and a browser keep part of the card (2.3 GB of 8 GB here),
and once this program's memory reaches that, the driver moves layers into system memory and every step crawls (Gemma 4 12B q4 on the RTX 4060 with 2.3 GB used by other programs: 36 layers 15-18 words/s, 38 layers 10, 40 layers 4, 44 layers 8). If the card is otherwise empty you can still give a number (`gpu_layers = 44`) and compare.

`gpu_layers = -1` puts as many layers as fit into the graphics card's memory (it leaves ~15% free); the rest run on
the CPU. Any number puts that many layers on the GPU (always the last ones).

**Mixture-of-experts models (Qwen4-35B-A3B, Qwen3.5-35B-A3B).** A layer is 95% routed experts (432 MB for Qwen4) and
only 5% attention / DeltaNet / hyper-connections / router / shared expert (~60 MB), and a word only reads 8 of the 256
experts. So the GPU is used differently: it takes the small dense part of *every* layer (all 40 layers: ~3.1 GB; with
`gpu_layers = N`, the last N layers) and runs the router and the shared expert; the 8 chosen experts of each layer
run on the CPU's fast kernels (the CPU reads ~14 MB a layer instead of the whole layer's weights), and the small
result goes back to the GPU. `gpu_experts` keeps the experts of that many whole layers in GPU memory too (no CPU round
trip there): -1 = automatic, 0 = none. `gpu_expert_cache` (MB, -1 = automatic, 0 = off) is the better use of the
same memory: a cache of the most used experts of *all* layers (Qwen4: the hottest 1,000 of the 10,240 experts cover ~70%
of the expert uses while writing; the cache holds 1,000-1,300 and reaches 45-50% hits). A step's experts that are in the
cache run on the GPU while the CPU runs the others; the cache fills during the first tokens of an answer (a few experts
per step are copied in after each step, the least used ones are replaced).

With a model loaded, `--auto` first selects the dense layers and context. On discrete Vulkan devices with a reported
budget, it then checks whether host staging and a cache fit. It reserves the full context, growth workspace and
output head, caps total use at the smaller of 85% of VRAM and the driver budget minus 384 MiB, and keeps another
256 MiB for head placement. Vulkan subtracts current heap usage and checks the expert format and minimum of 16 slots.
The upload line reports the actual cache. Zero whole layers can coexist with thousands of cached experts.
Shared memory, prompt-only routes, external drafts and explicit whole-layer placement skip this extra allocation.
Compare the same prompt with `--auto` and `--auto --gpu-experts 0 --gpu-expert-cache 0` before choosing a permanent size.

The backend's explicit -1 heuristic stops at 60% of the card's memory, because on an 8 GB card that is
shared with a browser or the desktop, using more made everything slower (measured, see below). Measured on a
RTX 4060 8 GB + i9-14900KF + DDR5, Qwen4-35B-A3B, greedy, MTP on (`--profile`; same machine, same prompt, 192 words):

| setting | prompt | answer | layers (ms per step) |
|---|---|---|---|
| before: 12 whole layers on the GPU, 28 on the CPU | 39.9 words/s | 24.0 words/s | 82.8 |
| dense part of all 40 layers on the GPU, experts of 3 layers in GPU memory (new default) | 51.3 | 34.7 | 57.7 |
| the same, 7 layers of experts in GPU memory (`gpu_experts = 7`) | 44.1 | 29.3 | 69.2 |

`--profile` also shows how much of each step the GPU and the CPU experts took. If you want to see where the GPU time
goes (debugging), set the environment variable `VKLLM_GPU_PHASES=3` (time per kernel) or `VKLLM_GPU_DEBUG=1`
(cost of one GPU round trip, speed of the matrix kernel). The GPU code uses **Vulkan**, which
every current graphics driver on Windows includes (NVIDIA, AMD, Intel, and Qualcomm's on Snapdragon laptops).
Nothing extra needs to be installed. If there's no usable GPU, the program says so and runs on the CPU.

After setting it up, run `vkllm --gpu-check` once: it runs the same text on the CPU and the GPU and tells you
whether the results agree. (Small differences are normal: the CPU rounds some numbers to 8 bits, the GPU doesn't, and
the GPU is actually slightly closer to the official model. The CPU's rounding is in every layer it runs, so the more
layers the GPU takes over, the larger the difference shows: for Qwen4-35B-A3B 0.045 with 13 GPU layers, 0.11 with 30
and 0.21 with all 40. The check's limit grows with the number of GPU layers for this reason. Two GPU runs that differ
only in where the routed experts run agree to 0.013.)

On a PC with both a built-in and a separate graphics card, the separate one is chosen automatically. To pick a
card yourself, run `vkllm --list-gpus` and put its number in `gpu_device`.

#### The output head and word picking on the GPU (`gpu_head`)

After the last layer, every step used to copy the hidden state back to the CPU, which then ran the final norm and the
vocabulary matrix (the "lm_head": 150,000-260,000 rows) and picked the next word from the scores. On a model that runs
whole on the GPU that is the biggest piece of each step the GPU sits idle for. With `gpu_head = -1` (the default) the
GPU does it in the same command buffer as the layers: final norm (or Qwen4's final hyper-connection mix), the
vocabulary matrix, then a small kernel (`src/shaders/pick.comp`) that applies the soft cap (Gemma), the presence
penalty, the banned words of the tool filter, and keeps the best `top_k` words of each row (at most 64). Only those
come back, a few hundred bytes instead of 0.6-1 MB of scores per row.

With `gpu_sample = 1` (the default) the same kernel then does what the CPU did with those words: temperature,
`top_p`, renormalising and the random draw, so only the word id comes back. With MTP or DFlash it also does the check
of each guessed word (accept it with its probability, or draw again without it). The random numbers still come from
the CPU's generator: before a step the CPU takes the numbers the step may need, sends them with the step, and afterwards
moves its generator on by exactly as many as the CPU path would have used. So the same `--seed` gives the same words
as `--gpu-sample 0`, `--gpu-head 0` and `--gpu 0`; the only possible difference is a random number that falls within
float rounding of the edge between two words (the GPU's `exp` is not bit-identical to the CPU's). With
`--gpu-sample 0` the GPU sends back its best `top_k` words and the CPU does temperature, `top_p` and the draw.
With MTP or a DFlash draft the checked rows are picked the same way (row *a* counts the earlier guesses as seen words,
as the CPU does). The DFlash draft in GPU memory (DFlash v1) also picks its guesses there; DFlash2's selector still
needs all scores and runs on the CPU.

It turns itself on only when it is safe:
- the model's last layer runs on the GPU, and the head's matrix type has GPU code;
- the card has at least 256 MB free *after* the layers, the key/value cache (counted at the whole context, even while
  it starts smaller with `kv_initial`) and the hot-expert cache. It never moves a
  layer to the CPU or makes the expert cache smaller to make room, so on an 8 GB card with a big MoE model it may stay
  on the CPU (the start message says which). It is a separate allocation, so it can be given back later;
- `top_k` is between 1 and 64 (or `temperature = 0`). With `top_k = 0` or above 64 every step falls back to the CPU head.

The CPU reads all scores (the old path) whenever: the tool filter is inside a tool call it constrains, `--gpu-check`
runs, `--decide` (JEV) runs, a draft `.vklm` model is used as the drafter (its own head), or the head does not fit.
`--gpu-head 0` turns it off. The start of a run prints `gpu: output head and word picking in GPU memory (X GB)` when
it is on, and the reason when it is not.

The kernel's reductions use shared memory and barriers only (256 threads a workgroup, no subgroup operations), so they
do not depend on NVIDIA's 32-lane warps. Ties go to the lower word id, as on the CPU.

#### Replaying the decode step (`gpu_replay`)

A decode step records thousands of GPU commands (a few per layer per kernel), and the CPU spent a good part of each
step building them again with a new position. With `gpu_replay = 1` (the default) a step with few rows (one word, or a
word plus its MTP / DFlash guesses) is recorded once into a command buffer of its own and submitted again for the
following words. The attention, DeltaNet convolution and indexer kernels read the position from a 16-byte GPU buffer
that a tiny command written just before the step fills, and the new rows' data comes through the same upload as
before, so the step is one submit and the CPU does almost nothing while the GPU runs it.

A step is recorded again (up to 4 shapes are kept) when something that changes its commands changes: the number of
rows, the split of long attention (from 512 positions on, every 256 positions), the indexer's sparse grid (Qwen4,
every 64 x ratio positions), the head's request (rows, `top_k`, penalty, temperature, banned words) or the DeltaNet
snapshots for MTP / DFlash. `--profile` prints `replayed GPU steps: X of Y (Z recorded)`. Not replayed: MoE layers
whose experts run on the CPU (they need round trips in the middle of the step, so the Qwen4-35B hybrid on 8 GB keeps
rebuilding), the prompt in big chunks, and debug timing runs. `--gpu-replay 0` rebuilds every step.

RTX 4060 8 GB results (v1.6.0, `--profile`, 256 words, greedy, a 49–65 token prompt, medians of 3):

| model | `--gpu-head 0 --gpu-replay 0` (words/s) | default (words/s) | replayed steps |
|---|---|---|---|
| MiniCPM5-1B q8 | 135.8 | 149.6 (+10%) | 152 of 154 |
| Gemma 4 E2B q4 | 44.9 | 53.6 (+19%) | 254 of 257 |
| Qwen3.5-4B q4 (MTP) | 55.7 | 60.6 (+9%) | 123 of 128 |
| Qwen4-35B-A3B q4 (hybrid, 8 GB, MTP) | 34.2 | 37.5 (+10%, from the head only) | none, as expected |

`--gpu-sample 0` was as fast as the default on every model. **Fixed in v1.7.0: replay was slower after a long
prompt.** Qwen3.5-4B after a 2,026-token prompt, 128 words, 5 runs each: v1.6.0 44.3–48.2 words/s, `--gpu-replay 0`
58.1–61.1. Every kernel took the same time in both (timed with `VKLLM_GPU_PHASES=3`); the NVIDIA driver ran the
reused command buffer slower unless it is recorded with `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT`. With the flag:
56.4 / 61.1 words/s (first measurement, not yet the full test).

The greedy answer with the head on the GPU is not always the same text as with `--gpu-head 0` on these real models
(MiniCPM5-1B, Qwen3.5-4B and Qwen4-35B changed within 256 words; Gemma 4 E2B did not): the GPU computes the scores in
another order, so a near-tie between two words can go the other way. `--gpu-sample 0` vs 1 gave identical answers.

### Long conversations: the key/value cache (`kv_type`)

Every layer that uses full attention remembers each word of the conversation in a *key/value cache*: 2 bytes per value
in the normal f16 form. At the default 16K context that is small, but it grows with the conversation: Qwen3.5-4B needs
32 KB per token (4.3 GB at 128K), Qwen4-35B-A3B 20 KB per token (2.7 GB at 128K, 10 GB at 512K). On an 8 GB card that
memory competes with the weights and with the hot-expert cache. `kv_type` (or `--kv-type`) stores it smaller, on the
CPU and on the GPU:

| `kv_type` | what is stored (per group of 32 values) | size | quality |
|---|---|---|---|
| `f16` | 32 half floats | 1 (64 bytes) | exact |
| `q8` | one f16 scale + 32 8-bit numbers (34 bytes) | 0.53 | almost lossless |
| `q4` | an f16 scale, an f16 minimum and 32 4-bit numbers (20 bytes) | 0.31 | visible loss; for contexts that do not fit otherwise |
| `auto` (default) | the most precise of the three whose cache is **under 30% of the GPU memory the program may use** (25% of the free RAM when there is no GPU) | | |

The startup line tells you what was chosen: `kv: q8 1.14 GB (auto: f16 would take 2.15 GB)`. The planner counts the
cache *before* it decides how many layers and experts go into the graphics card, so a long context does not push them
out any more. In short: with `auto` you only set `context`; short conversations stay exact (f16), very long ones
step down to 8 and then 4 bits. Notes:

- Inkling-2-Mini always uses f16 (a note is printed if you force q8 / q4). q8 / q4 need a head size that is a multiple
  of 64 (every supported model has 128 or 256); otherwise f16 is used with a note.
- The server's prefix-cache snapshots, the draft layer's / DFlash's rollback of rejected words and `--gpu-check` all work
  with every format.
- The picture encoder, the DFlash draft's own cache and the QSA indexer are not affected.

**What it costs and gives** (RTX 4060 8 GB with 2.2 GB already used by the desktop, i9-14900KF; `tests/bench_kv.py`: a
4,400-token prompt, then 64 answer tokens):

| model, context | kv_type | key/value cache | layers on the GPU | hot-expert cache | prompt | answer |
|---|---|---|---|---|---|---|
| Qwen3.5-4B, 64K | f16 / **q8 (auto)** / q4 | 2.15 / 1.14 / 0.67 GB | 32 | - | 282 / 267 / 269 words/s | 32.1 / 30.2 / 30.3 words/s |
| Qwen3.5-4B, 128K | f16 / q8 / **q4 (auto)** | 4.29 / 2.28 / 1.34 GB | **29** / 32 / 32 | - | **185** / 273 / 267 | **11.0** / 30.2 / 30.6 |
| Qwen4-35B-A3B, 64K | **f16 (auto)** / q8 / q4 | 1.34 / 0.71 / 0.42 GB | 40 | 704 / 1,059 / 1,225 experts | 139 / 151 / 150 | 23.1 / 23.9 / 22.6 |
| Qwen4-35B-A3B, 128K | f16 / **q8 (auto)** / q4 | 2.68 / 1.43 / 0.84 GB | 40 | **none** / 599 / 931 experts | 158 / 154 / 155 | 26.5 / 24.4 / 23.2 |

With f16 at 128K the 4B model no longer fits on the card: 3 layers go back to the CPU and writing falls from 30 to
11 words/s. With q8 or q4 every layer stays on the GPU at 94-96% of the f16 speed. For Qwen4 the memory that is saved
goes to the hot-expert cache (with f16 at 128K it is gone). Attention over a very long conversation is a few percent
slower with q8 / q4 because the numbers are unpacked on the fly.

**Quality** (`tests/test_kv_quality.py`: how far the next-word probabilities move from the f16 ones, "KL", and how
often the most likely word stays the same, over a text of 600-1,100 words, on the GPU):

| | q8 | q4 |
|---|---|---|
| Qwen3.5-4B | KL 0.0019, same top word 99.3% | KL 0.12, 92.7% |
| MiniCPM5-15B-A2.5B | KL 0.0010, 98.4% | KL 0.028, 89.2% |
| Qwen4-35B-A3B | KL 0.0072, 96.3% | KL 0.0114, 93.7% |

(Qwen4's KL has a floor of ~0.007 because its experts on the CPU round their inputs to 8 bits.) So **q8 is almost free**
and q4 costs visible accuracy on small models: use q4 only when q8 does not fit. The CPU-only path always shows a KL of
~0.02 for *any* change, because its 8-bit rounding flips on tiny differences; judge the formats on the GPU numbers.
`--gpu-check` (the CPU and the GPU both use the chosen format) passes for f16 / q8 / q4 on Qwen3.5-4B (average
difference 0.020 / 0.020 / 0.050) and Qwen4-35B-A3B (0.179 / 0.190 / 0.176), and for f16 / q8 / q4 on MiniCPM5
(0.102 / 0.109 / 0.286).

The q4 number on MiniCPM5 first looked like a failure (the check's limit was 0.18), so it was investigated: the CPU
and the GPU do not disagree about the 4-bit rows, a 4-bit cache just *amplifies* whatever small difference reaches
it, about 3 times. Measured on MiniCPM5: two GPU runs that differ only in where a few experts run agree to 0.014 with
f16, 0.020 with q8 and 0.041 with q4; the CPU's 8-bit rounding gives 0.102 with f16 and 0.286 with q4 (2.8 times).
Qwen3.5-4B shows the same factor (0.020 and 0.050). And on the 4B model the CPU and the GPU agree to 0.05 with q4,
although q4 itself moves its scores much further from f16 (KL 0.12), which they could not do if they rounded the rows
differently. So for q4 `--gpu-check` raises its limit 2.5 times (it prints this); a real GPU fault shows up as an
average near 1.

### MoE prompts and GPU memory (`moe_prefill_gpu`, `prompt_refill`, `kv_initial`)

These three settings are for MoE models whose routed experts do not all fit on the card, so a hot-expert cache holds
the most used ones (Qwen4-35B-A3B and Qwen3.5-35B-A3B on 8-12 GB cards, MiniCPM5-15B). All three are on by default.

**Grouped expert prefill** (`moe_prefill_gpu`, default 1). While answering, a step has one token, and each of its
8 experts is a small piece of work: the cache serves some, the CPU the rest. A prompt chunk is different: 512 tokens
choose about 4,000 experts, and most experts are chosen by many tokens. So for chunks of 16 or more tokens, each
layer sorts the chunk's tokens by expert and runs one matrix product per expert over all of its tokens. The weights
are read once, and the card's tensor cores are used where it has them. This covers:

- the experts in the cache, read from there;
- experts that are not cached but were chosen by enough tokens. The CPU threads lay them out side by side, and they
  are copied over PCIe into cache slots that answering does not need yet (a quarter of the cache, at most one layer's
  worth of experts);
- the rest, chosen by only a few tokens each. These run on the CPU while the GPU works, as before.

Where the line falls ("enough tokens") is the setting `moe_prefill_min` (default 32). It must not depend on timings:
the GPU and the CPU round differently, so an expert that moves between them changes the numbers slightly, and the
answer must be the same every run. 32 is where v1.6.0's timing loop (it compared what copying one expert costs with
what one token's use of an expert costs on the CPU) settled for Qwen4-35B and Qwen3.6-35B on an RTX 4060 +
i9-14900KF; `moe_prefill_min = -1` brings that loop back, at the price of answers that can change between runs. On
a PC with a much faster or slower PCIe link or CPU, try 16 and 64 with `--profile`. `--profile` shows the share of expert work the GPU did and how
many experts were copied in. Each token's experts are still added up in the router's order, so the result is the same
sum as before, computed in a different place. With grouped prefill on, MoE models on the GPU read prompts in chunks
of at least 512 tokens, so that each expert gets more tokens per pass. `moe_prefill_gpu = 0` restores the old path:
the router on the GPU, and every expert that is not cached on the CPU.

**Prompt refill** (`prompt_refill`, default 1). While reading the prompt, the program counts how often each expert of
each layer was chosen. Before the first word of the answer, the most used ones go into the cache. They fill the slots
the prompt borrowed first, then replace experts that are used less. Text of one kind tends to keep choosing the same
experts, so the answer starts with a warm cache instead of filling it a few experts per word. The prompt's counts
also count towards the normal promotion rule, at half weight, as a guess about the next 256 words.

**A growing key/value cache** (`kv_initial`, default 8,192 positions). On the GPU, the key/value cache of the attention
layers starts small and grows when the conversation needs more positions. It grows by half each time (or to what one
chunk needs), and the positions it holds are copied into the new, larger cache. The planner still places layers as if
the whole context were there, so a long conversation never pushes layers back to the CPU. The memory the cache does
not use yet goes to the hot-expert cache. When the key/value cache grows into it, the expert cache gives slots back,
keeping its hottest experts. `kv_initial = 0` reserves the whole context at the start, as before. The prefix-cache
snapshots of the server, MTP / DFlash rollback and `--gpu-check` work with a cache of any size.

**Milestone M1 Vulkan & serving optimizations (`gpu_kv_max`, `PL_ATTNGQA`, workspace lending, resident GPU chaining, adaptive prefix crossover):**
- *`O(1)` GPU Virtual KV (`gpu_kv_max` / `--gpu-kv-max`, `VKLLM_GPU_VIRTUAL_KV`, `VKLLM_GPU_KV_MAX`):* caps physical VRAM per full-attention layer at `gpu_kv_max` tokens (`0` = off, `-1` = auto `4096` when `context > 8192`, `>= 512` = fixed cap) using a 3-zone layout (pinned sink blocks + resident ring + 16-token cold blocks paged to the `C:` local cache under `%LOCALAPPDATA%\vkllm\cache` or `VKLLM_CACHE_DIR`).
- *Grouped-Query FlashDecoding (`PL_ATTNGQA`, `attn_gqa.comp`, `VKLLM_GPU_ATTN_GQA`):* shares loaded KV heads across query heads in a GQA group for `T = 1..8` decode and verify batches.
- *Idle workspace lending & persistent state staging (`VKLLM_GPU_WS_LEND`):* lends idle prefill `VkDeviceMemory` workspace to the hot-expert cache during decode and keeps persistent host-visible staging buffers for GPU state snapshots.
- *Universal resident GPU greedy chaining (`chain.comp`, `VKLLM_GPU_CHAIN`):* chains up to 16 greedy GPU decode steps without per-token CPU round trips across eligible `.vklm` and GGUF models (`temperature <= 0`, no active speculative drafter), preserving stop-token, `<think>` / `</think>`, `thinking_budget`, and truncation/trim checks.
- *Adaptive prefix-cache crossover (`VKLLM_PREFIX_ADAPT`):* in `--serve`, estimates fixed GPU recurrent state transfer cost from model geometry and online EMAs (`ema_prefill_tps`, `ema_restore_mbps`) so short prefixes skip net-negative snapshot capture/restore while live in-place prefixes still reuse in `0 ms` (`VKLLM_PREFIX_ADAPT=0` keeps the fixed 16-token threshold).

**Measured on an RTX 4060 8 GB** (`--profile`; before = `--moe-prefill-gpu 0 --prompt-refill 0 --kv-initial 0`):

| model, prompt | prompt tok/s before / after | answer tok/s before / after | expert cache hits in the first 64 answer words, before / after | cache slots before / after |
|---|---|---|---|---|
| Qwen4-35B-A3B Q4, 273 tokens | 108 / 114 | 36.3 / 32.6 | 6% / 12% | 1313 / 1295 |
| Qwen4-35B-A3B Q4, 2,037 tokens | 165 / 186 | 24.7 / 23.7 | 1% / 2% | 1313 / 1295 |
| Qwen3.6-35B-A3B Q4, 2,026 tokens | 186 / 213 | 41.3 / 32.4 | 1% / 2% | 1452 / 1459 |
| MiniCPM5-15B-A2.5B, 2K tokens | not measured (no file on the test PC) | | | |

v1.6.0, i9-14900KF + 64 GB, medians of 3 runs after a warm-up, `--temp 0 --effort off --preload on`, MTP on, 64 answer
words, default 16K context; the hit column is the `expert cache:` figure of `--profile`. Grouped prefill makes prompts
7–22% faster, well short of the 300–500 tok/s aimed for. The first answer words are not faster: the answers differ
from run to run with grouped prefill on (next paragraph), so those columns compare slightly different texts, and on
Qwen3.6 the answer is clearly slower (runs 28.0 / 32.4 / 33.8 vs 36.0 / 41.3 / 43.1 tok/s). At 16K the cache gets no
more slots, because the grouped prefill's work space takes what `kv_initial` frees; at 128K it does: Qwen4-35B keeps
1190 slots instead of 596 and answers 18% faster (35.9 vs 30.5 tok/s, against the build before v1.6.0).

**Fixed in v1.7.0:** with grouped prefill on, v1.6.0 could give a different answer to the same prompt at `--temp 0`
on each run, because the cutoff was tuned from measured times (3 different answers in 4 runs on Qwen4-35B; a fixed
cutoff gave 4 of 4 the same). The cutoff is now `moe_prefill_min`, fixed unless set to -1. The table above was
measured with v1.6.0's timed cutoff.

**v1.7.3, RTX 4060 (busy PC, alternating runs, medians):**
- *Kept experts:* while the hot-expert cache has free slots (a first prompt), experts copied in for a prompt chunk stay
  there, so later chunks and the answer find them (6,005 → 3,625 copies per 2K Qwen4 prompt). MiniCPM5-15B 2K prompt
  ~650 → ~900 tok/s; Qwen4-35B 2K prompt unchanged within noise (441-444 vs 427-446: PCIe copies, not the GPU, are the
  limit, so moving more experts to the GPU does not pay); the first answer word after a 2K prompt 320 → 90 ms.
- *Cache policy while writing:* a missed expert replaces the coldest one sooner, heats fade faster, and promotions are
  copied by the GPU's copy engine while it computes. Hit rate 44% → 55%; Qwen4-35B prose 32.3 → 34.75 tok/s, code
  33.7 → 34.0 (noise), MiniCPM5-15B 39.4 → 41.5. A GPU expert step has a ~300 µs floor, so more hits buy less from here.
- Answers change slightly against v1.7.2 (more experts on the GPU, which rounds differently), stay the same on every run,
  and `--gpu-check` stays within its limits. `VKLLM_XP_KEEP=0` and `VKLLM_EC_ASYNC=0 VKLLM_EC_POLICY=0` give v1.7.2's
  behaviour (see [SETTINGS.md](SETTINGS.md)).

**v1.7.0** measured the whole 2K prompt again: the biggest serial cost was not the expert copies (they already overlap
the CPU experts) but the CPU reading the router results back from uncached memory (~2.5 s per 2K prompt on Qwen4-35B).
That memory is now host-cached on graphics cards, and the CPU lays out the experts the previous chunk streamed while the
GPU runs up to the router. Same answers; Qwen4-35B 2K prompt 176 → 420 tok/s together with the new prompt kernels
([v1.7.0 on the same PC](#v170-on-the-same-pc-and-what-changed)), MiniCPM5-15B grouped prefill off → on 231 → 635 tok/s.

Environment variables for testing: `VKLLM_IO_CACHED=0` (the old uncached readback memory), `VKLLM_XP_AHEAD=0` (no
layout ahead), `VKLLM_XP=0/1` (grouped prefill off / on), `VKLLM_XP_MIN=N` (stream experts chosen
by N or more tokens; overrides `moe_prefill_min`), `VKLLM_XP_T=N` (smallest chunk that is grouped, default 16),
`VKLLM_XP_SLOTS=N` (cache slots lent to a prompt), `VKLLM_XP_STAGE_MB=N` (host staging, default 256),
`VKLLM_PROMPT_REFILL=0/N/-1` (off / at most N experts / no limit), `VKLLM_KV_INITIAL=N`, `VKLLM_KV_STEP=N` (round
growth to N positions, default 1024), `VKLLM_KV_SQUEEZE=1` (every growth has to shrink the expert cache) and
`VKLLM_MOE_STATS=1` (a summary line at exit).

### 3-bit and 2-bit experts (Qwen4-35B-A3B, Qwen3.5-35B-A3B)

The routed experts are 95% of a MoE model's weights, and a word reads only 8 of the 256 in each layer, so they can be
stored with fewer bits than the dense part (attention, router, shared expert, embeddings and the output table stay Q4 / Q8).
`tools/requant.py` makes such a file from the Q4 file you already have, no download needed:

    vkllm.exe -m qwen4-35b.vklm --imatrix-out qwen4.imat --imatrix-file some-text.txt      (once; runs on the CPU, ~3 min)
    python tools\requant.py qwen4-35b.vklm qwen4-35b-iq2mix.vklm --experts iq2_mix --imatrix qwen4.imat

| `--experts` | what it makes | bits per expert weight | Qwen4-35B-A3B experts |
|---|---|---|---|
| `q4` | 4-bit, one fp16 scale per 32 weights (the default) | 4.5 | 17.3 GB |
| `q3` | asymmetric 3-bit | 3.5 | ~13.5 GB |
| `q2` | asymmetric 2-bit | 2.5 | ~9.7 GB |
| `iq2_mix` | gate/up in 2 bits, down in 3 bits, the first and last 2 layers stay Q4 | ~2.8 (+Q4 ends) | ~11.4 GB |

A 3- or 2-bit block of 32 weights has a scale and a minimum (value = scale x code - minimum, both stored as 8 bits
relative to the row's largest: see `src/kernels.h`). `--imatrix` is the average squared input of every expert (from
`--imatrix-out FILE --imatrix-file TEXT`, which runs 64 windows of 256 tokens of TEXT through the model; use a mix of
code and prose): the rounding then minimizes the error the real inputs see instead of the plain weight error. Widths must
be a multiple of 256. The CPU kernels (AVX2, AVX-VNNI) and the GPU shaders read the new formats directly; ARM64 uses a plain
C version. Smaller experts mean the hot-expert cache holds more of them (2,378 instead of 1,316 slots on an 8 GB card for
`iq2_mix`) and the CPU reads fewer bytes for the experts it runs. `tests/eval_quant.py` compares the quality of two files
(KL divergence, same best word, perplexity) on text you give it.

### Llama-style models (LlamaForCausalLM)

Many small and mid-sized models are `LlamaForCausalLM` (`"model_type": "llama"` in `config.json`): RMSNorm, grouped-query attention with RoPE, a SwiGLU MLP, optionally tied embeddings.
vkllm runs them like the other models, on the CPU and the GPU (tensor cores for prompts of 16+ words, `kv_type`, `--gpu-check`, `--auto`) and in `--serve`.
That covers MiniCPM5-1B / 2B, Llama 3 / 3.1 / 3.2 / 3.3 and SmolLM2. Converting is the same one command as for Qwen:

```bat
python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8
python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b-q4.vklm --dense q4        :: half the size
python tools\convert.py --hf-dir C:\models\Llama-3.2-3B-Instruct llama-3.2-3b.vklm --dense q4
bin\vkllm.exe -m minicpm5-1b.vklm
```

The converter reads `config.json`, the tokenizer and the chat template and stores what the engine needs in the file: the tied embeddings, biases on the attention and MLP projections if the model has
them, the `rope_scaling` of the config (plain, `linear`, `llama3` as in Llama 3.1+, or `yarn`; the frequency table is computed like transformers does), the kind of chat format (ChatML or Llama-3
headers), and a system prompt that the model's own template adds when you give none (SmolLM2). Settings for these files work as for the others (`gpu_layers = -1`, `kv_type`, `context`, ...); there is no MTP / DFlash draft
for them (`mtp` has nothing to turn on), but a small model of the same family can be the draft: see "A small model as the draft" below.

**Chat formats.** MiniCPM5-1B writes ChatML with a `<s>` first and has a thinking switch: with `effort = auto` (the default) vkllm writes no `<think>` tag, exactly what the model's template does without
`enable_thinking`, and the model usually starts thinking by itself; the thought then ends with `</think>` (the CLI shows it in gray; through `--serve` it is split into `reasoning_content` and `content` as for the other models). `effort = on` starts the
answer with `<think>`, `effort = off` with an empty one. Llama 3.1+ puts "Cutting Knowledge Date: December 2023 / Today Date: ..." in a system header of every conversation: vkllm writes it too, with today's date
for the templates that use it (3.2, 3.3) and 26 Jul 2024 for 3.1. Models without a thinking switch ignore `effort`. Tools (MCP) work for the tool formats of MiniCPM5 (XML `<function name=...>`) and Llama 3.1+ (JSON); a model with another format (Mistral's `[TOOL_CALLS]`, Llama 3's built-in tools) says so in the chat and a `--serve`
request with `tools` gets HTTP 400.

**Mistral, Llama 2, TinyLlama, Zephyr (SentencePiece).** The converter stores the SentencePiece vocabulary of Llama-2 style models (BPE over code points with the `▁` space, `<0xXX>` byte tokens; the dummy
space is added at the very start of the prompt, and for Mistral's Metaspace only when the text does not start with a space). The chat formats are written by vkllm itself, token for token like `apply_chat_template`:
Mistral v0.3 (`[INST]`, the system prompt goes in front of the last user message), Mistral v0.1, Llama 2 (`<<SYS>>`) and Zephyr (TinyLlama-Chat). The converter picks the format from the template and refuses
templates it does not recognize.

**Sliding window.** A Mistral config with `sliding_window` makes every layer look back only that many positions (CPU, GPU, and the split long-context attention). Like transformers, only `model_type: "mistral"`
slides; a `llama` config ignores the key, and mixed `layer_types` patterns are not read.

**`rope_scaling` dynamic and longrope.** The converter stores the factors; vkllm picks the table from the configured `context`: the scaled one when `context` is above `max_position_embeddings` (dynamic NTK) or above
the original window (longrope's long factors). That is what transformers computes for a forward pass over that length; it does not change the table while a conversation grows.

**Tools.** MiniCPM5's XML tool format and Llama 3.1+'s JSON format are written and read like the model's own template (calls, several calls, results; Python-style values for MiniCPM5), and a `--serve` request with `tools`
returns parsed `tool_calls`. The first Llama 3 call is the answer starting with `{`; `<|eom_id|>` ends the turn. A 1B model may repeat its call instead of using the result: that is the model, the prompt is the official one.

**A small model as the draft.** `draft_model = smollm2-135m-q8.vklm` (a plain-attention model of the same family and vocabulary; `draft_tokens` words ahead, `draft_gpu_layers` layers on the GPU, 0 = CPU) lets the
small model guess and the big one check the guesses in one pass: the answer stays exactly the same (greedy tests, CPU and GPU, CLI and `--serve`). It pays off where the big model is slow: SmolLM2-1.7B q8 on the CPU
writes 40 words/s alone and 46-60 with the draft (88 on repetitive text); on the GPU (105 words/s alone) the draft on the CPU does not help on prose. Both models must be plain attention (no sliding window, no DeltaNet).

**What does not work:** Unigram SentencePiece tokenizers (Gemma, T5: the converter stops and says so), per-layer sliding patterns (Gemma-2), Mistral's `[TOOL_CALLS]` and Llama 3's built-in tools, pictures. The converter checks the
tokenizer's pre-tokenizer rules and stops for any it does not know, instead of tokenizing wrongly in silence. A message that starts with spaces tokenizes like the model's own template (the template's words and the message are tokenized together).

**Checked.** Against the official `transformers` code (PyTorch, float32): tiny random models of three kinds (plain; tied embeddings + biases + Llama-3 scaling; YaRN) on the CPU and the GPU, error 2-3e-4 of the
spread of the scores; the real MiniCPM5-1B, Llama-3.2-1B-Instruct and SmolLM2-135M-Instruct converted with `--dense f32` give KL 0.00000-0.00001 and the same most likely word 99-100% of the time on a short
chat, a multi-turn chat and a plain text. With `--dense q8` the difference is the 8-bit rounding: KL 0.0005-0.010. The three tokenizers give the same ids as Hugging Face's on 240 texts each, the chat prompts match
`apply_chat_template` token for token (one turn with and without a system prompt, every thinking state, several turns through the server), `--gpu-check` passes (MiniCPM5-1B: 0.028 with an f16 cache, 0.031 q8,
0.153 q4; Llama-3.2-1B 0.021), and `--serve` works on the real models (chat, streaming, thinking, cache reuse and cut-back on an edited conversation, Anthropic endpoint). Run them yourself:

```bat
python tests\test_llama.py bin\vkllm.exe tokenizer.json                  :: tiny models + RoPE tables vs transformers (needs torch + transformers)
python tests\test_llama_real.py bin\vkllm.exe minicpm5-1b-f32.vklm C:\models\MiniCPM5-1B
python tests\test_llama_chat.py bin\vkllm.exe minicpm5-1b.vklm C:\models\MiniCPM5-1B
python tests\test_server_llama.py bin\vkllm.exe minicpm5-1b.vklm                          :: add --tools for the tool formats, --no-think for models without a thinking switch
python tests\test_tools_llama.py bin\vkllm.exe like_mini.vklm C:\models\MiniCPM5-1B       :: tool prompts / calls vs apply_chat_template (a small model with the real tokenizer: tests\make_tiny_model.py llama OUT --like HF_DIR)
python tests\test_draft_lm.py bin\vkllm.exe big.vklm small.vklm                          :: same answers with and without a draft model
python tests\test_server_draft.py bin\vkllm.exe big.vklm small.vklm
```

**Speed** (RTX 4060 8 GB, i9-14900KF, greedy; "long" = a 4.4K-token prompt, writing measured right after it):

| file | | prompt, short / long (words/s) | writing, short / after the long prompt (words/s) |
|---|---|---|---|
| MiniCPM5-1B 8-bit (1.2 GB) | GPU | 1,905 / 655 | 142 / 97 |
| | CPU | 154 / 321 | 79 / 45 |
| MiniCPM5-1B 4-bit (0.6 GB) | GPU | 1,654 / 610 | 152 / 100 |
| | CPU | 248 / 326 | 116 / 56 |
| Llama-3.2-1B 8-bit (1.3 GB) | GPU | 2,142 / 841 | 140 / 112 |
| | CPU | 203 / 277 | 62 / 44 |

A 1B model is small enough that the CPU keeps up when the conversation is short; the GPU pulls ahead for reading prompts (7-12 times faster at short prompts, 2-3 times at 4.4K tokens) and when the context grows.
Writing after a long prompt used to be slow on the GPU for models with attention in every layer (MiniCPM5-1B: 14.7 words/s at 4.4K tokens): only 16 workgroups, one per head, did the work. For up to 8 rows
(writing, or checking draft words) over more than 512 positions the attention is now split over the positions and merged (`tests/test_attn_split.py`: same results as the unsplit kernel, KL 0.000000), which gave 97 words/s.

### Gemma 4 (text path)

Gemma 4's dense models (`Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM`, `gemma4_unified`) run like the other Llama-style ones: CPU, Vulkan GPU with tensor cores for prompts of 16+ words, `kv_type`, `--gpu-check`, `--auto`, `--serve`.
**E2B / E4B** (35 / 42 layers, hidden 1536 / 2560), **12B** (`gemma4_unified`, 48 layers) and **31B** (60 layers) are supported; the vision and audio towers are not read, and the mixture-of-experts **26B-A4B** is refused by the converter.

```bat
python tools\convert.py --download google/gemma-4-E2B-it gemma4-e2b.vklm --dense q8
python tools\convert.py --hf-dir C:\models\gemma-4-12B-it gemma4-12b.vklm --dense q4
bin\vkllm.exe -m gemma4-e2b.vklm --gpu -1                :: add --effort on to let the model think first
```

The converter reads `config.json` (also the `text_config` of the full model), the layer pattern (five sliding-window layers, then a global one), the RoPE settings of both layer kinds (the "proportional" table of the global layers has zeros after the first quarter of the frequencies,
so those dimensions are left as they are), the tokenizer (BPE with byte fallback and no dummy space: the same SentencePiece-style code as Llama 2 / Mistral) and the chat template. The E-models' checkpoints still hold key / value weights for the 20 / 18 layers that share the cache of earlier layers
(transformers ignores them; so does the converter, which makes the file smaller). The embeddings and the per-layer embedding table (262,144 words x 35 layers x 256 numbers = 2.3 billion numbers for E2B) are converted with the rest, so `--dense q4` shrinks them too; the table is only read one row per word.

**What the engine does** (all of it compared with transformers, see below): per layer its own head size (256 sliding, 512 global), KV heads and MLP width; q norm and k norm with their weights, a norm without weight on the values; **attention scores are not divided by sqrt(head size)**;
the sliding layers see the last 512 (E-models) or 1,024 (12B / 31B) words; RoPE with theta 10,000 on the sliding layers and 1,000,000 with a quarter of the dimensions turning on the global ones; post norms on the attention and MLP output and a per-layer scalar; GELU (tanh) MLP; embeddings times sqrt(hidden); the output scores
are soft-capped (30 * tanh(x / 30)); on the global layers of the 12B and 31B the value is the key (no `v_proj`); the E-models add each layer's per-layer input (gate, project, norm, add) and let the last layers read the key / value cache of the last earlier layer of their kind.

**Chat.** `<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n`; the system turn exists when there is a system prompt or thinking is on. Messages are trimmed like the template does. Thinking: with `effort = on` (or `reasoning_effort` high / medium / low) vkllm writes `<|think|>` into the system turn and
the model answers with `<|channel>thought ... <channel|>` and then the answer (gray in the console, `reasoning_content` over `--serve`); `auto` and `off` do what the template does without `enable_thinking`.

**Limits.** No pictures or audio; native `<tool_call>` tools are supported (`M9.3`); no GGUF (`--gguf` is for Inkling-2); no draft model tried. The sliding layers keep all positions in the cache (a long context takes the memory of a full cache; the 12B at 16K words needs 5.4 GB for f16, so prefer `kv_type = q8`).
**Key/value cache quality:** Gemma's softmax is sharp (unscaled scores), so rounding of the cache shows: on E2B (vs transformers) f16 KL 0.00000, **q8 0.001**, **q4 0.05** (95% same top word); `kv_type = auto` can pick q4 for a very long context on a small GPU, so set `kv_type = q8` if you care. On the CPU the 8-bit rounding of activations costs more than on other models
(E2B q8: KL 0.006-0.028; the GPU, which does not round them, 0.001-0.009; with `--dense f32` both are exact). `--gpu-check` has wider limits for Gemma (0.56 for f16 / q8 caches, 5 for q4) because the same sharpness amplifies the unavoidable CPU / GPU differences; a broken GPU shows an average near 7.

**Checked.** Against the official transformers code (float32): tiny random models of both layouts (tests/test_gemma4.py), CPU and GPU, 2.3-5.8e-4 of the score spread; the real E2B with `--dense f32`: KL 0.00000 and 100% same top word on CPU and GPU (chat, multi-turn chat, plain text, and a 1,400-word text over the 512-word window; `tests/test_llama_real.py`), and 6/6 on the coding check; the real 12B (q8, against transformers in bfloat16): KL 0.006 on the CPU and 0.004 with 28 of 48 layers on the GPU, 25/25 same top word; the tokenizer on 241 texts and the chat
prompts token for token (`tests/test_llama_chat.py`); `--serve` on the real model (`tests/test_server_llama.py`). Speed (RTX 4060 8 GB): E2B q8 prompt 560 words/s short, 636 at 3.4K, writing 51 words/s on the GPU (28 on the CPU), 37 after a 3.4K prompt; 12B q4 with 36 of 48 layers on the GPU: prompt 43 / 71, writing 15.8 / 13.2 (CPU alone 23 / 39 and 10.4 / 9.0). Run them yourself:

```bat
python tests\test_gemma4.py bin\vkllm.exe tokenizer.json                 :: tiny models + RoPE tables vs transformers (needs torch + transformers)
python tests\test_llama_real.py bin\vkllm.exe gemma4-e2b-f32.vklm C:\models\gemma-4-E2B-it
python tests\test_llama_chat.py bin\vkllm.exe like_gemma4.vklm C:\models\gemma-4-E2B-it    :: like_gemma4: tests\make_tiny_model.py gemma4 OUT --like C:\models\gemma-4-E2B-it, then convert.py
```

### ARM laptops (Snapdragon)

`bin\vkllm-arm64.exe` is a native ARM64 program. It uses the ARM's NEON and dot-product instructions (the ARM
equivalents of AVX2), so it doesn't go through Windows' x64 emulation. The Adreno GPU can be used through Vulkan,
just like on other PCs. The NPU isn't used: Windows only allows it through vendor runtimes.

### Autopilot (`--auto`) and one-command download (`--pull`)

For a local text model, try the following from the directory containing the executable. Omit `-m model.vklm` if your INI already selects the model.

```powershell
.\vkllm.exe -m model.vklm --auto-optimize
.\vkllm.exe -m model.vklm --auto --dry-run
.\vkllm.exe -m model.vklm --auto
```

The first command compares the current plan with a fresh candidate. The second previews a CPU scenario. The third starts a fresh session in a private temporary configuration. **Only the model and library location carry over from the INI.** Pass required settings directly, including `--gpu 0` if GPU discovery should stay off. See [Smart Auto for text](SETTINGS.md#smart-auto-for-text) for profiles, measurement and saving.

Compare mapped bytes, planned residency, retained allocations and temporary peaks separately. Integrated GPUs can share system RAM. Older hardware tiers below are illustrative. With no model selected, Auto prints hardware advice and exits.

```
> bin\vkllm.exe --auto
This PC:
  CPU   Intel(R) Core(TM) i9-14900KF, 24 cores / 32 threads, AVX2 + AVX-VNNI
  RAM   63.8 GB (52.0 GB free)
  GPU   NVIDIA GeForce RTX 4060, 7.8 GB VRAM (7.0 GB usable now), tensor cores
Settings for 8-12 GB VRAM:
  gpu_layers = -1  gpu_experts = -1  gpu_expert_cache = -1  mtp = on  preload = on  engram_cache = on  draft_model = (none)
```

| graphics memory | RAM | recommended |
|---|---|---|
| no GPU | any | `gpu_layers = 0`; Qwen3.5-4B; `preload` by the model's size |
| built-in GPU (shares the RAM) | 16 / 32 / 40+ GB | without matrix units a ~100 ms self-test (since v1.7.3) times the GPU's and the CPU's q4 matrix-vector product on the same 120 MB: `gpu_layers = -1` only if the GPU reads more than 1.2x faster and its weight copy fits in RAM, else `0`; the numbers show on the live Auto path (`VKLLM_AUTO_SELFTEST=0` skips it and keeps the old guess, `0`; the 1.2x rule is not yet checked on a real built-in GPU); with them `gpu_layers = -1` for prompts but `gpu_experts = 0` and `gpu_expert_cache = 0` (a cache in shared memory is the same RAM twice); `preload` and `engram_cache` by the RAM plan |
| under 6 GB (e.g. 4 GB) | 16 GB / 32 GB+ | `gpu_layers = -1`, `gpu_experts = 0`, `engram_cache = off`, `mtp = on`, `preload` off / on; Qwen3.5-4B, or Qwen4-35B with `gpu_experts = 0` (32 GB+) |
| 8-12 GB | 32-64 GB | `gpu_layers = -1`, `gpu_expert_cache = -1`, `mtp = on`, `preload = on`, `engram_cache = on` with 60 GB+ RAM else off; Qwen4-35B Q4 |
| 16 GB | any | Qwen4-35B-A3B **IQ2mix** (all experts in VRAM) + DFlash2, or Q4 with the hot-expert cache |
| 24 GB+ | any | Qwen4-35B-A3B **Q4**, all experts in VRAM + DFlash2 (`draft_model`), `engram_cache = on` from 30 GB RAM |

**RAM plan (v1.7.0).** Every plan prints a line like `RAM plan: 19.7 GB weights + 10.7 Engram + 0.3 key/value cache
(16384 tokens) + 4 OS = 34.8 of 38.0 GB usable`. The weights read at start, the Engram table if it is cached, a built-in
GPU's weight copy and the key/value cache must fit in the smaller of (RAM − 4 GB) and the RAM free now; when they do not,
these go off in this order: Engram cache, the built-in GPU's copy, f16 key/value cache (→ q8), context (→ 8192 → 4096),
preload. Before v1.7.0 a built-in GPU was treated like a small graphics card and got up to 60% of "its" memory (which is
system RAM) as an expert cache, on top of the preloaded weights. For Qwen4-35B on a graphics card that gets no DFlash2
draft (under 16 GB) `--auto` also sets `draft_tokens = 4` (tuned by hand on the RTX 4060).

`--dry-run` prints the plan with a reason for every line and exits without running or writing anything (alone it means
`--auto --dry-run`). It uses a CPU scenario without inspecting the GPU, and cannot validate a mandatory GPU route. `--pull-dry` may read the remote catalog but never transfers model weights; use `--forecast --pull` with an existing `--forecast-catalog FILE` for a strictly offline comparison. `VKLLM_AUTO_HW="ram=40,free=30,gpu=none|integrated|discrete,vram=8,cores=8,threads=16,coop=0|1"`
pretends to be another PC (the older `VKLLM_AUTO_FAKE=VRAM_GB,RAM_GB` still works); `tests/test_auto.py` checks the plans
for a table of such PCs. `kv_type` needs no autopilot rule: `auto` already adapts to the card.

**Why the Engram table is not put on the graphics card.** A token reads only 16 rows (~1 KB) of the 11.5 GB Engram
table, so it is a few sparse lookups per word, not a stream: from the SSD, or from RAM through the OS file cache
(`engram_cache = on`), that costs almost nothing, and a GPU copy would need its own gather program and ~11.5 GB of video
memory for no gain in speed. The Q4 experts (~21 GB) + the dense part (~2.6 GB) + the Engram table (11.5 GB) are ~35 GB,
more than a 24 GB card, so it would only matter on 48 GB cards. That is why the "GPU if 48+ GB" idea is **not
implemented**: Engram stays on the CPU side on every card. On the 24 GB+ tier all experts sit in video memory, so
system RAM only has to hold the Engram table (11.5 GB) and the OS; that is why `--auto` turns `engram_cache` on from
30 GB of RAM there (and keeps it off with 24 GB, where it would push the OS out; checked with `VKLLM_AUTO_FAKE=24,30`
and `24,24`).

**`--pull REPO[:FILE]`** downloads a Hugging Face repo of `.vklm` models into `models/<repo-name>/` (`--pull-dir DIR` or
`VKLLM_MODELS` change the folder) together with its `config.json`, skips what is already there, and then loads the model
like `-m`, so it works with a question (`-p`), `--serve` or the chat:

```
bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM                      # download once, then chat
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --auto --serve    # picks Q4 / IQ2mix for this PC, + the DFlash2 draft on 16 GB+ cards
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q3.vklm --pull-only    # a named file, download only
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --pull-dry        # show what would happen
```

vkllm has no networking code for this: it runs the Hugging Face CLI (`pip install -U huggingface_hub` gives `hf`), which
resumes and verifies, and otherwise `curl` (built into Windows 10+, macOS and Linux); with neither it prints what to
download by hand. `VKLLM_PULL_TOOL=hf|curl` chooses. If a repo has several model files, the one that suits this PC is
chosen; name another with `REPO:FILE`. Gated or private repos need `hf auth login` first.

### Local server (`--serve`)

`bin\vkllm.exe -m qwen3.5-4b.vklm --serve` starts an HTTP server on `127.0.0.1:8080` (`--serve 0.0.0.0:9000`, `--port N`,
`--host ADDR`) that serves the built-in zero-dependency Web Studio at `GET /` (real-black dark theme, 1-click live model
switcher dropdown via `GET /v1/library` and `POST /v1/models/load`, beginner-friendly live Preferences via `GET/POST /v1/settings`
with plain-English presets for answer style, thinking depth, reply length, computer usage, custom instructions, optional
`vkllm.ini` persistence and collapsed advanced parameters, 1-click persistent cold **Sessions** save/resume/delete via
`GET /v1/sessions` and `POST /v1/sessions/save|load|delete` stored strictly on `C:` in `%LOCALAPPDATA%\vkllm\sessions`,
idle-safe typing-time speculative prompt prefill via `POST /v1/chat/prefill` (`VKLLM_SPEC_PREFILL=0` to disable),
multimodal base64 image input (file picker, drag-and-drop, and `Ctrl+V` paste with client-side `<= 1280px` downscaling for vision models),
local-only voice controls (`Mic` push-to-talk via `POST /v1/audio/transcriptions` and `Speak` via `POST /v1/audio/speech` or offline `localService` OS voices),
collapsible `<think>` / `reasoning_content` blocks, code-block
copy, live decode/TTFT/token metrics, keyboard shortcuts: `Enter` send, `Shift+Enter` newline, `Esc` abort, `Ctrl+K` new
chat; available even if the server booted on a JEV model so you can switch models in the browser; set `VKLLM_WEBUI=0` to
disable it for headless deployments) and speaks the **OpenAI** (`/v1/chat/completions`, `/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech`) and **Anthropic**
(`/v1/messages`) APIs, and the JEV decision API (`/v1/decide`) for decision models. When `VKLLM_API_KEY` is set, `GET /`
serves only the static HTML shell with no model data or secrets; enter the key in the prompt bar (kept in memory only) to
call `/v1/*`.
It is part of the same executable (plain sockets, no libraries) and the model stays loaded between requests.
It also supports `thinking_budget` (`-1` auto, `0` off, `N > 0` cap before forcing `</think>`) and the optional
`VKLLM_GPU_DP4A` INT8 dot-product kernel toggle. It serves one request at a time. The server remembers the
conversation it just processed (on the CPU and on the GPU, in whatever `kv_type` is in use), so a follow-up that starts
with the same text only processes the new part (`usage.prompt_tokens_details.cached_tokens`,
`usage.cache_read_input_tokens`). With `kv_type = auto` a long `context` makes that memory cheaper as well. Examples:

```
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":true}"

set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_AUTH_TOKEN=none
claude
```

The full list of supported request fields, the prefix cache and the limits are in [Local server: request fields, prefix cache, limits](#local-server-request-fields-prefix-cache-limits).

### Merging a LoRA adapter

A PEFT-style LoRA (`.safetensors` with `lora_A` / `lora_B`, for example a fine-tune of the attention / DeltaNet /
shared-expert layers) is merged into the weights, `W + alpha/r * B A`, with `--lora`, either into an existing file or while
converting:

```
python tools\requant.py qwen4-35b-q8dense.vklm qwen4-tuned-q4.vklm --lora adapter_bf16.safetensors --lora-alpha 32 --dense q4
python tools\convert.py --hf-dir C:\models\Qwen4-35B-A3B --lora adapter_bf16.safetensors --lora-alpha 32 qwen4-tuned.vklm
```

`--lora-alpha` defaults to `adapter_config.json` next to the file, else the file's metadata, else `r`; `--lora` can be
repeated; modules that match no tensor stop the run unless `--lora-allow-unmatched` is given. Only the matched tensors
are re-encoded (2.5 minutes for Qwen4-35B).

---


### Wave 8 forecast and owner validation

Use `vkllm --auto --forecast -m MODEL --forecast-bandwidth 20` to inspect an offline CPU scenario. `20` is an illustrative caller assumption in decimal GB/s, not a default or a measurement. Add `--forecast-json` for `vkllm.forecast/v1` and exact byte fields. With `--pull OWNER/NAME[:FILE]`, optionally supply `--forecast-catalog FILE` containing an existing local HF listing; this never fetches it or transfers a model. `--forecast-prompt-tokens N`, `--forecast-cached-tokens N` and `-n N` describe requested work without tokenizing a prompt. The planner keeps manual pins and explains unsupported GPU requests, missing metadata and unpriced components. CPU allocation estimates, logical bytes per scored target pass and conditional target passes/s are not committed tok/s, peak residency or observed latency.

Keep `draft_words_strict` and `draft_words_adapt` off until you choose to try them. Strict disables rare-history widening only with a usable limited shortlist. Adapt is a request-local two-cutoff pilot for compatible native CPU greedy MTP after fresh text prefill, with strict independent. Sampled, mixed, cached or incompatible paths stay fixed. The pilot uses elapsed time per committed token and discards inconclusive trials. To try it, use a disposable config copy with no manual `draft_words` assignment; any explicit size, including zero, wins. `--profile` reports the cutoff, reason, samples, transition cost and actual draft-screen path. The maintained Wave 7 history and snapshot format are unchanged.

OpenAI and Anthropic chat replies add completion observations under `timings`, including `terminal_reason`, `output_outcome`, `useful_completion`, and flags for visible answer, reasoning, parsed tool calls, incomplete tool output and interrupted UTF-8. `timings.first_model_answer_s` is the new model-answer router timestamp, not socket delivery. CLI writes one completion diagnostic to stderr per reported assistant round. `--observe-json` (CLI) and the API's declared JSON output fields request a syntax observation, not schema enforcement; `null` is a valid complete value, and outputs over the 1 MiB or parser-depth guard are reported as unknown. Existing protocol finish reasons, stream terminators and timing fields retain their meaning. First-answer/tool timestamps mark existing routing or response callbacks, not peer receipt or useful completion. Treat `useful_completion` as a delivery proxy, not a task-quality score.

**Owner-only comparison.** In a MinGW x64 PowerShell from the repository root, build the normal source and each separately selected candidate under unique names. Do not replace a known-good binary:

```powershell
$srcLine = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line
$sources = $srcLine.Substring(8) -split '\s+'
$cc = @('-O3','-mavx2','-mfma','-mf16c','-std=c11','-static','-Isrc','-Isrc/third_party')
gcc @cc @sources -o .\vkllm-wave8-base.exe -lws2_32
gcc @cc '-DVKLLM_EXPERIMENT_RP4_Q4_NT3=1' @sources -o .\vkllm-wave8-nt3.exe -lws2_32
gcc @cc '-DVKLLM_EXPERIMENT_RP4_Q4_NT2=1' @sources -o .\vkllm-wave8-nt2.exe -lws2_32
gcc @cc '-DVKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION=1' @sources -o .\vkllm-wave8-attn.exe -lws2_32
```

Use the owner's short coding prompt and fixed draft cutoffs for the kernel comparison. This example assumes the same local model copies and remaining INI settings used in Wave 7; substitute paths if needed.

```powershell
$oldIsa = $env:VKLLM_ISA
$env:VKLLM_ISA = 'avx2'  # both builds must take the same baseline AVX2 path
$prompt = 'Write a complete Python snake game using pygame.'
$run = @('--config','.\vkllm.ini','--gpu','0','--draft-gpu-layers','0','--gpu-prefill-only','off','--threads','4','--context','16384','--kv-type','q8','--mtp','on','--mtp-adapt','on','--draft-tokens','2','--draft-words-strict','--temp','0','--no-profile','-n','256','-p',$prompt)
$q4 = '.\qwen3.5-4b-q4.q4pc'
$q3 = '.\qwen3.5-4b-q3.vklm'
$moe = '.\qwen4-35b-a38-heretic.q4pc'
.\vkllm-wave8-base.exe @run -m $q4 --draft-words 49152
.\vkllm-wave8-nt3.exe  @run -m $q4 --draft-words 49152
.\vkllm-wave8-base.exe @run -m $q3 --draft-words 49152
.\vkllm-wave8-nt3.exe  @run -m $q3 --draft-words 49152  # negative control: no Q3 repack
.\vkllm-wave8-base.exe @run -m $moe --draft-words 16384
.\vkllm-wave8-nt2.exe  @run -m $moe --draft-words 16384
$env:VKLLM_ISA = $oldIsa
```

1. Match `vkllm-dev-wave7.exe` against the Wave 8 base first, then test NT3 at 49,152 and 32,768 on 4B Q4. Confirm Q4 repack on; compare repack off separately. NT3 changes baseline AVX2 repacked Q4 only, including eligible short or remainder prefill; VNNI uses the old path.
2. Use 4B Q3 as a negative control with the same cutoff, and optionally extend the Q3-only 16,384/32,768 sweep. Q3 layout changes are study-only. Do not infer a repack effect by comparing Q3 and Q4 quantizations.
3. On 35B repeat 16,384 versus 32,768 on the same build, then change only NT2. Routed experts and the F32 router are not the repacked Q4 pilot; measure actual eligible coverage.
4. Compare grouped attention separately at 1K, 4K, 8K and 16K **occupied** context, with the same Q8 model, prompt, masks, build and cache state. Check greedy and seeded output, accepted prefixes, rollback, spill and cached continuation before throughput. Separately compare adaptive off/on with no size pin and identical strict mode. Check tight-cap reasoning-only turns, legitimate tool-only, structured null/partial, UTF-8 interruption and cancellation on CLI and both HTTP protocols.

Use the same executable for a setting-only comparison or separately named builds from the same source/toolchain for a compiler-flag comparison. Alternate A/B and B/A at least three times, keep wall power and thread/precision/cache settings fixed, and plot median and spread, not the best run. Check exact outputs/accepted prefixes first and use unprofiled committed decode time for speed (profile once per condition for attribution). Occupied context, not configured capacity, matters for the long-context attention comparison.

### Wave 9 matched owner comparisons

**Matched latency (4.10.3).** `--latency-history` / `--latency-history on` enables a local cache; `--latency-history off` or `--no-latency-history` stops both reads and writes. Existing calibration is separate. The first live opt-in can initialize an empty `latency-v1.txt`; normal records are bounded to 96 metric entries and 32 KiB, expire 14 days after last update, and contain only aggregate numbers and opaque match keys. No prompts, responses, token IDs or paths are retained. `--auto-reset` removes the exact latency and calibration records, leaving INI and models intact. Store unavailable, busy, malformed or reset-in-flight sessions don't feed a prior. Forecasts and dry runs do not initialize or write session history.

Prior samples are frozen before the run. Matching uses effective settings, build, loaded model and quant, device evidence, route and fallback, cache behavior and token-count buckets. An arbitrary or unverifiable route stays unknown (for example, GPU prefill-only, dynamic GPU head, elastic GPU KV, GPU MoE or an unchecked GPU, mixed image input, spilled KV and draft sidecars). An aggregate characterizes a workload and policy, not a fixed adaptive proposal sequence or sampled output. Fewer than three matching samples are low confidence; repeated samples show the mean, range and signed bias, not a confidence interval. Missing stages stay null; target passes/s do not imply committed tokens/s.

Look for the CLI stderr summary and both HTTP APIs' `timings.latency_history` (`vkllm.latency/v1`). Process model load, fresh prefill, actual snapshot restore, short decode (under 32 committed outputs), sustained decode, first nonblank model answer, and first valid tool readiness are separate. Decode is time per committed token, not time per target pass. A prefix hit may be live or truncated rather than restored. HTTP readiness begins at engine entry, excludes queue and added history overhead, and is measured at the callback, not peer receipt. Synchronous streaming can include backpressure from earlier callbacks. Existing HTTP timers and finish reasons are unchanged.

**CPU pilots (4.11.3).** These build switches are independent and default off: `VKLLM_EXPERIMENT_RP4_Q4_PREFILL8=1` (baseline AVX2 repacked Q4, 17–64 activation rows in eight-row tiles); `VKLLM_EXPERIMENT_Q8_PACK_GROUP=1` (x64 same-byte packing for eligible 17–64-row jobs); `VKLLM_EXPERIMENT_MOE_INPUT_REUSE=1` (borrow packed input for eligible CPU shared-expert gate/up until the workers join); and `VKLLM_EXPERIMENT_INDEX_PARTIAL=1` (finite QSA selection, preserving original-order ties and retaining the full sort as fallback). Width gates describe actual jobs, not the phase name; eligible 17-row verifies can qualify. Wave 8 NT2, NT3 and grouped-Q8 attention switches are unchanged.

`--profile` adds `cpu_projection` counters: weight rows per scheduled activation tile, split by phase, job batch width, route and ordinary/routed/shared origin. Four weight rows make one full four-row-cell invocation. `tail` uses original rows; `row4_fallback` is a logical group delegated to four single-row calls. Grouped lists have at least two jobs, not two activation rows. Column paths are counted separately and bypassed GPU, head and vision kernels are not counted. These are not elapsed share or DRAM bytes. The request-local coverage uses 46,488 bytes on x64 when available; it is not allocated with profiling off. The compiler inspection compares static assembly, not speed.

Run correctness first. These are owner commands, not checks run by the agents. Run from the checkout with the same compiler as Wave 8, and leave the installed executable alone.

```powershell
$line = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line
$src = $line.Substring(8) -split '\s+'
$cc = @('-O3','-Wall','-mavx2','-mfma','-mf16c','-std=c11','-static','-Isrc','-Isrc/third_party')
$out = Join-Path $env:TEMP ('vkllm-w9-owner-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $out
function Build-W9($Name, $Selector = '') {
    $defs = if ($Selector) { @('-D' + $Selector + '=1') } else { @() }
    gcc @cc @defs @src -o (Join-Path $out "$Name.exe") -lws2_32
    if ($LASTEXITCODE) { throw "Compile failed: $Name" }
}
Build-W9 base
Build-W9 nt3 VKLLM_EXPERIMENT_RP4_Q4_NT3
Build-W9 nt2 VKLLM_EXPERIMENT_RP4_Q4_NT2
Build-W9 attn VKLLM_EXPERIMENT_GROUPED_Q8_ATTENTION
```

Hold all flags and INI fixed within a pair, including CPU route and effective speculation. Pin AVX2 so VNNI cannot bypass the NT2/NT3 candidates. The large 27B case assumes the owner's known-fitting configuration; if you must change the repack or context policy, apply it to both runs and don't call a repack-off pair an NT3 comparison.

```powershell
$savedISA = $env:VKLLM_ISA
$env:VKLLM_ISA = 'avx2'
$p = 'Write a complete Python snake game using pygame.'
$fixed = @('--config','.\vkllm.ini','--gpu','0','--draft-gpu-layers','0','--gpu-prefill-only','off','--threads','4','--context','16384','--kv-type','q8','--repack','on','--mtp','on','--mtp-adapt','on','--draft-tokens','2','--draft-words-strict','--draft-words-adapt','off','--latency-history','off','--temp','0','-n','256','-p',$p)
function Compare-W9($Candidate, $Model, $Words) {
    & (Join-Path $out 'base.exe') @fixed -m $Model --draft-words $Words --profile
    & (Join-Path $out "$Candidate.exe") @fixed -m $Model --draft-words $Words --profile
}
Compare-W9 nt3 '.\qwen3.5-4b-q4.q4pc' 49152
Compare-W9 nt3 '.\qwen3.8-27b-heretic-q4.vklm' 32768
Compare-W9 nt2 '.\qwen4-35b-a38-heretic.q4pc' 16384
Compare-W9 nt3 '.\qwen3.5-4b-q3.vklm' 49152
$env:VKLLM_ISA = $savedISA
```

- Confirm bitwise outputs where applicable, emitted tokens and accepted prefixes before timing. The Q3 pair should not enter the Q4 NT3 candidate. Run `--no-profile` for speed; alternate base/candidate order, with at least three pairs and stable power, model settings and cache policies. Record actual committed tokens and median/spread of time per token. Profile dispatch counters identify coverage, not timing share.
- Use the same `Build-W9` helper and one selector at a time for the Wave 9 CPU candidates. Compare separately at 1, 2, 3, 4 and 17–64 real prompt/verification rows and tails; `-f FILE` can supply identical longer local prompts. For attention use the `attn` build and the same Q8 KV, prompt file, masks and cache state as `base`, with 1K/4K/8K/16K occupied positions (set capacity above the occupied prompt plus output). Do not enable other selectors in that comparison.
- For latency history, repeat the *same build and request* with `--latency-history on`; start with a fresh CLI process and then, separately, one long-lived loopback server. Restarting a process does not evict the OS file cache. Use identical prompts and settings across fresh repeats, and confirm the returned cached count and restore mode before comparing warm requests. In both API styles check buffered and streamed responses, genuine tools, cancellation, malformed and mismatched records, and first-visible-answer versus tool-ready callback timing. See `testgaps.md` for the full checklist.

To spot-check the same history scope on each HTTP dialect, start a loopback server from the repository terminal:

```powershell
& (Join-Path $out 'base.exe') --serve 127.0.0.1:8099 --config .\vkllm.ini -m .\qwen3.5-4b-q4.q4pc --gpu 0 --draft-gpu-layers 0 --gpu-prefill-only off --threads 4 --kv-type q8 --effort off --prefix-cache on --latency-history on
```

In a second PowerShell, repeat an identical request. The first request rendered under each distinct scope can be fresh; check the reported restore/cached counts rather than assuming that a repeated request restored a snapshot. If your local server requires a key, use your usual local authentication header.

```powershell
$sys = ('Answer with a numbered list and include one practical example for each item. ' * 10).Trim()
$msg = @{ role='user'; content='Explain five differences between a file cache and a model KV cache.' }
$openai = @{ model='local'; messages=@(@{role='system';content=$sys}, $msg); temperature=0; max_tokens=128; stream=$false }
$anthropic = @{ model='local'; system=$sys; messages=@($msg); temperature=0; max_tokens=128; stream=$false }
function Get-W9Latency($Route, $Body) {
    $json = $Body | ConvertTo-Json -Depth 8 -Compress
    (Invoke-RestMethod -Method Post -Uri ("http://127.0.0.1:8099/v1/" + $Route) -ContentType 'application/json' -Body $json).timings.latency_history
}
1..4 | ForEach-Object { Get-W9Latency 'chat/completions' $openai }
1..4 | ForEach-Object { Get-W9Latency 'messages' $anthropic }
```

### Wave 10 speculation and indexed-copy comparisons

Wave 10 adds opt-in pilots, not new defaults. `results.md` contains only Wave 7 runs. The 27B MTP-on coding run and MTP-off story are different workloads and output lengths, not a basis for a speed comparison or for choosing depth.

**Cost-aware speculation (4.12.1).** Set `spec_cost = on` or `--spec-cost on` to compare real ordinary decode against the active loaded drafting strategy on a compatible greedy turn. It does not load another draft model, run shadow requests, change target sampling or train from other sessions. `--spec-cost off` is the legacy control. Time is summed over completed rounds and divided by their committed tokens. The trial charges lookup, draft production, target verification, rollback, transfers and restart to the round that pays for them; it does not add nested timers or infer speed from acceptance alone. Ordinary rounds still maintain the caches required by the same loaded setup.

The controller needs eight comparable rounds per arm, alternates ABBA/BAAB windows in the same context band and output phase, requires an 8% cost reduction to switch, and waits 32 eligible rounds before reassessment. Inconclusive evidence keeps the current policy. Manual limits are caps; an explicit fixed depth is compared against plain rather than retuned. An unpinned adaptive-word request takes precedence. Sampled, unsupported, tool-filtered and incompatible multimodal requests retain the existing path. Guarded transitions and output/context tails are not training samples. Complete, clipped and incomplete work are distinguished in `SPEC_COST` diagnostics; use `--profile` to capture them for CLI or HTTP on stderr. CPU expert-layer counts do not include unobserved device experts. Wave 9 latency history does not learn from these opt-in turns.

**Q3 activation lookup (4.15.1).** [Static feasibility](Q3_REPACK_FEASIBILITY.md#related-wave-10-study-q3-activation-lookup-4151) kept the native kernel. The owner runs do not isolate Q3 NT=1. A width-one routed expert or tail from a wider verification job is not an ordinary decode sample. There is no new build flag to try for this study.

Use one private production build and a fixed local configuration. Compare the setting off and on with identical model and prompt tokens, seed, thread/ISA and all other flags. Run with `--profile` once per condition to inspect trial eligibility and output parity; repeat unprofiled in alternating order for total committed-decode time. A row count, instruction count or reported acceptance rate is not a measured speedup.

```powershell
$line = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line
$src = $line.Substring(8) -split '\s+'
$cc = @('-O3','-Wall','-mavx2','-mfma','-mf16c','-std=c11','-static','-Isrc','-Isrc/third_party')
$out = Join-Path $env:TEMP ('vkllm-w10-owner-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $out
$exe = Join-Path $out 'vkllm-wave10.exe'
gcc @cc @src -o $exe -lws2_32
if ($LASTEXITCODE) { throw 'Wave 10 build failed' }

$fixed = @('--config','.\vkllm.ini','--gpu','0','--draft-gpu-layers','0','--gpu-prefill-only','off','--threads','4','--context','16384','--kv-type','q8','--latency-history','off','--temp','0','--effort','off','--draft-words-adapt','off','-n','256')
$p = 'Write a complete Python snake game using pygame.'
$mtp = @('-m','.\qwen3.5-4b-q4.q4pc','--mtp','on','--draft-tokens','2','--draft-words','49152','--draft-words-strict','-p',$p)
& $exe @fixed @mtp --profile --spec-cost off
& $exe @fixed @mtp --profile --spec-cost on
```

For ordinary control on the same model, also run with the loaded drafter disabled. That extra arm answers a different question from the controller's plain arm, which keeps the loaded setup. Confirm that the INI does not select another drafter when trying MTP; choose a disposable copy if needed. Preserve existing binaries.

**Indexed copy-ahead (4.12.2).** Set `--copy-index on --copy-ahead on --spec-cost off --temp 0`. `copy_index` is off by default. The explicit speculation-cost controller takes precedence if both pilots are requested. The index considers at most 4,096 recent positions of proven text from the active turn, verifies candidate tokens for equality, and never consults an older unproven snapshot prefix. The request-local position table is up to 12,364 bytes on Windows x64 and is not saved in parked slots or on disk.

An eligible index arm pays lookup, any corroborating native MTP/DFlash work, the target verification and repair. A miss takes the ordinary target route. A separate paired ordinary arm has no lookup; candidate copy caps are bounded by `copy_max`, actual batch/undo limits, context and output budget. Plain wins ties. The neural corroboration depth stays within its manual ceiling. If no neural drafter is loaded, standalone copies are allowed only on eligible CPU models with existing checked verification capacity. Hybrid/recurrent targets without undo are not enabled. Standalone verify scratch is allocated only on a hit (up to 32 MiB); allocation failure or invalid lineage falls back to ordinary. The pilot never changes sampled, tool, incompatible mixed, sparse/spilled, or unsupported paths, and does not write Wave 9 latency aggregates. Check `COPY_INDEX` and `COPY_INDEX_COST` for hit and fallback counts, actual scratch and whole-round cost. A hit is not a committed guess.

Run the indexed comparison on a fixed prompt file containing a repeated code edit, JSON, a diff, and then low-overlap prose as a negative control. Each pair uses one case file, one supported model, and the same configured drafter; change only `--copy-index`. Skip the standalone pair if the file does not load on a supported plain-attention CPU path or the report says no safe copy capacity.

```powershell
$case = '.\repeatable-edit-prompt.txt'  # substitute your own fixed local case
$copy = @('--spec-cost','off','--copy-ahead','on','--profile')
$native = @('-m','.\qwen3.5-4b-q4.q4pc','--mtp','on','--draft-tokens','2','-f',$case)
& $exe @fixed @copy @native --copy-index off  # current copy scanning
& $exe @fixed @copy @native --copy-index on

# Use a compatible plain-attention file; verify the reported route.
# Use a config without any external draft or SoloSpec adapter for this pair.
$plain = @('-m','.\minicpm5-15b.q4pc','--mtp','off','-f',$case)
& $exe @fixed @copy @plain --copy-index off  # ordinary, no drafter
& $exe @fixed @copy @plain --copy-index on   # verified standalone copies if eligible
```

For both comparisons, verify matching outputs, continuation after rejection, repeated prefix/slot reuse and early stop before timing. Verify sampled settings follow the unchanged legacy path with the same seed. Repeat with `--no-profile` for speed and hold all other flags fixed. Compare median and spread of committed time and peak memory. See `testgaps.md` for all owner-only checks.

**SoloSpec recovery (4.12.3).** [Feasibility only](SOLOSPEC_RECOVERY.md): the checked full-snapshot sidecar remains the reference. Adapter drafting must restore the state before the known token; base verification undo alone starts after it. No new SoloSpec mode or adapter compatibility is implied.

### Wave 11 memory and sustained-operation comparisons

**Memory pressure (4.13.1).** `--memory-pressure on` (INI `memory_pressure`, off by default) reports the tracked allocation subtotal and overlap separately from mapped bytes, advisory prefetch, working set, private commit and host headroom. These allocation counts are a lower bound, not total process footprint or evidence of physical residency. K/V capacity, valid logical rows, dirty/SSD rows, convolution, recurrence, undo and transient scoring are distinct. Shared device memory is not added to host headroom. An active GPU's physical occupancy stays unknown here. Wave 10 copy tables and lazy verifier scratch belong to the active request, not each parked slot.

The low-state policy samples at safe boundaries, waits for repeated low or recovered samples, and can discard or decline only a redundant unpinned HTTP system checkpoint. Active KV, parked conversations, pinned prefix caching and SSD error behavior are unchanged. SSD KV keeps its existing fixed positional slots; this is not a remapping or tiering implementation. Sampling an in-flight payload high-water mark does not imply extra staging was allocated. The requested subtotal already includes its listed repack/scratch breakdown; do not sum those columns. Without valid host-available bytes (including on platforms reporting only free pages), pressure remains unknown. These turns do not update matched latency history.

**CPU expert and Engram pilots (4.13.2).** `VKLLM_CPU_EXPERT_MIB` reserves a bounded CPU arena (default absent/zero), including metadata and a spare for an unpublished gate/up + down pair. `VKLLM_CPU_EXPERT_POLICY=popular` freezes the selected hot pairs after warm-up; `adaptive` protects a subset and can rotate the flexible slots inside the same budget. No route, numeric format or aggregation order changes. A refusal, miss or shed uses canonical mapping. The original directory-order preload is the control. Use the same explicit `ram_budget`, CPU route and budget when comparing. Report actual owned bytes and observed RAM separately; forecasts do not include this optional arena. The optional `guarded` policy requires prior demand before copying. See [Phase A](PHASE_A.md) for the controls, build variants and measurement limits.

`VKLLM_ENGRAM_COALESCE=1` is independent. Eligible direct reads coalesce only the exact current row window, at most 32 rows and 64 KiB of existing aligned staging. Output remains in logical row order. This is synchronous demand, not asynchronous NVMe overlap or retained lookahead. A short/unavailable/slow read can fall back to mapping without changing the separate mandatory KV failure path. `CPU_EXPERT` and `ENGRAM_COALESCE` diagnostics distinguish ready hits from admissions, optional requests from physical reads, and extra work from useful bytes.

**Owner-only controls.** Build to a new path. Keep model, prompt, context, power, sampler and route fixed within a pair; the current logs are Wave 7 only. Compare outputs and continuation before timing. A fresh process does not imply a cold OS page cache.

```powershell
$src = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line.Substring(8) -split '\s+'
$exe = Join-Path $env:TEMP ('vkllm-w11-' + [guid]::NewGuid().ToString('N') + '.exe')
gcc -O3 -Wall -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party @src -o $exe -lws2_32
if ($LASTEXITCODE) { throw 'Wave 11 build failed' }
$cfg = @('--config','.\vkllm.ini','--gpu','0','--draft-gpu-layers','0','--gpu-prefill-only','off','--threads','4','--kv-type','q8','--temp','0','--spec-cost','off','--copy-index','off','-n','256')
$p = 'Write a complete Python snake game using pygame.'
& $exe @cfg -m .\qwen3.5-4b-q4.q4pc --memory-pressure off -p $p
& $exe @cfg -m .\qwen3.5-4b-q4.q4pc --memory-pressure on -p $p

# Hold observation mode and context fixed while changing dense repack.
# Only try the on arm with sufficient headroom for the additional copy.
& $exe @cfg -m .\qwen3.8-27b-heretic-q4.vklm --context 4096 --memory-pressure on --repack off -p $p
& $exe @cfg -m .\qwen3.8-27b-heretic-q4.vklm --context 4096 --memory-pressure on --repack on -p $p
```

For 35B MoE (`.\qwen4-35b-a38-heretic.q4pc`), in a disposable PowerShell set `$env:VKLLM_ENGRAM_COALESCE='0'` and use `& $exe @cfg -m .\qwen4-35b-a38-heretic.q4pc --preload on --ram-budget 8 --memory-pressure on -p $p`. Compare `VKLLM_CPU_EXPERT_MIB=0` (directory control) with an allowed budget such as `256` and `VKLLM_CPU_EXPERT_POLICY=popular`. Then hold MiB fixed and compare `popular` with `adaptive`. Keep the same load settings and prompt sequence within each arm. Use a separate long-lived process per setting for repeated warm requests and a topic switch, not a fresh process for every prompt. For Engram alone hold the expert pilot off and compare `VKLLM_ENGRAM_COALESCE=0` vs `1` with `--engram-cache off`; inspect direct/mapped fallback and raw request counts. Close the disposable shell afterward.

**Sustained tuning (4.19.2).** `--sustained-policy on` (`sustained_policy`, default off) reports first visible answer and first-minute versus later ready-to-ready and engine gaps separately from server queue time. Only repeated matched fresh-KV, fixed greedy dense CPU turns with known stable power and reliable memory can trial lower idle-worker spin. It does not resize the pool, change the OS, adjust affinity or infer watts. Manual spin/wait settings prevent actuation. A short, startup, cached, instrumented/incompatible or unmatched turn is not evidence for changing policy. The other runtime pilots and the sustained pilot are kept out of Wave 9 matched history.

Sustained actuation is CLI-only; HTTP reports timing, with queue time separate in the existing timings. For a CLI trial, use the same `$exe` and local config, explicit CPU pins (`--gpu 0 --draft-gpu-layers 0 --gpu-prefill-only off`), and `--preload on --mtp off --temp 0 --presence-penalty 0 --effort off --memory-pressure off --draft-words-adapt off --spec-cost off --copy-index off --sustained-policy on -n 900` on the 4B Q4 model. Start without `-p` and repeat the exact prompt with `/reset` between turns in one process. Use no external drafter or adapter and leave the expert/Engram variables off. A response that ends before 60 seconds cannot qualify, and longer responses can still be unmatched. Read `SUSTAINED decision` and compare static and trial phases; repeat with `--sustained-policy off` for instrumentation overhead. Hold power and the Auto profile fixed.

Track actual committed tokens, first visible answer, gaps, working set, private commit, available host memory, ready hits vs copied/unused bytes and stall time. Repeat alternating A/B order at matched power. Use separate comparisons for memory diagnostics, repack, expert budget/policy, Engram and sustained tuning. See `testgaps.md`. No owner outcomes have been measured for Wave 11.

### Wave 12 tool scoring, prefix forks and server scheduling

**GrammarHead (4.14.1).** `--grammar-head on` (`grammar_head = on`, default off) can skip the full CPU vocabulary projection in eligible Qwen tool rows with a complete legal set of at most 32 token IDs. It scores the same target rows, uses the same sampler, and consumes every token through ordinary causal state updates. A forced byte string is not proof of a unique token sequence; this pilot does not batch forced runs or synthesize any token. Wide sets, ambiguity, unproven schemas, unsafe pieces, draft policies and unsupported routes use the existing path. Validation, approval, budgets and stop behavior remain independent.

`--profile` exposes `GRAMMAR_HEAD` diagnostics on CLI and server stderr. Compare full-head calls avoided, emitted singleton rows and fallback reasons. First complete valid call time is the grammar-closure instant only if the existing parser later accepts it and the turn is successful; it is not first tool bytes, approval, or client receipt. CLI elapsed time is user-turn scoped; HTTP is engine scoped. Keep tool execution disabled or at ask during owner checks.

**Scoped prefix pages (4.19.1).** `--shared-prefix-pages on` (`shared_prefix_pages`, default off) enables bounded parked snapshots on authenticated `127.0.0.1` HTTP text chat. The client must supply `X-Vkllm-Cache-Scope` as 64 hex characters generated from 32 random bytes. Treat it as a secret capability, not a user ID. Use a fresh value for an unrelated session; reuse the same value only for authorized forks in one conversation namespace. Do not expose a scoped plain-HTTP server through an untrusted proxy. The OpenAI and Anthropic namespaces are distinct. Missing, invalid or ineligible requests start fresh in this mode instead of using legacy unscoped live state or hidden-response replay.

A scope match is necessary, not sufficient: prefix tokens, positions, model/layout and checkpoint compatibility must also match. Shared native K/V is restricted to eligible plain CPU attention. Full identical parked pages can share one immutable allocation; changed or partial tails are private, and restore fills private mutable live state. Supported hybrid cases use exact private checkpoints, not hybrid page sharing. Unsupported state or exhausted budget falls back fresh. The bounded snapshot pool counts physical bytes once and reports actual sharing and reclaim; not a claim of zero-copy decode or SSD sharing.

**Owner-only A/B commands.** Build a private binary (the earlier guide sections give the `build.bat` source-list command). In each pair keep the binary, request, model, seed, route, limits and profile fixed. Start one server at a time. Keep loopback and use an existing local API key or generate a new independent key for this owner check; don't expose it in a shared transcript.

```powershell
$src = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line.Substring(8) -split '\s+'
$exe = Join-Path $env:TEMP ('vkllm-w12-owner-' + [guid]::NewGuid().ToString('N') + '.exe')
gcc -O3 -Wall -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party @src -o $exe -lws2_32
if ($LASTEXITCODE) { throw 'Wave 12 build failed' }
$cpu = @('--config','.\vkllm.ini','--gpu','0','--gpu-prefill-only','off','--draft-gpu-layers','0','--mtp','off','--spec-cost','off','--copy-index','off','--temp','0','--effort','off','--profile')
& $exe @cpu --serve 127.0.0.1:8099 -m .\qwen3.5-4b-q4.q4pc --grammar-head on
# Restart with --grammar-head off for the matched control.
```

From a second terminal, use the same auth header and buffered request each time. HTTP returns the proposed tool call; it does not run it. On CLI keep your tool approval prompt enabled, and decline any proposed execution in the comparison.

```powershell
$baseUri = 'http://127.0.0.1:8099/v1/chat/completions'
$auth = @{Authorization=('Bearer ' + $env:VKLLM_API_KEY)}
$schema = @{ type='object'; properties=@{query=@{type='string'}}; required=@('query') }
$tool = @{type='function';'function'=@{name='example_lookup';description='A demonstration lookup; only propose a call.';parameters=$schema}}
$body = @{model='local';messages=@(@{role='user';content='Call example_lookup with query alpha.'});tools=@($tool);temperature=0;seed=12;max_tokens=160}
Invoke-RestMethod $baseUri -Method Post -Headers $auth -ContentType 'application/json' -Body ($body | ConvertTo-Json -Compress -Depth 8)
```

For prefix forks, restart the model server with `--shared-prefix-pages on --prefix-cache on --max-slots 4` in place of the GrammarHead experiment, and use an eligible CPU attention model for physical-sharing checks. Keep `VKLLM_API_KEY` set in the server terminal. Generate a new namespace in the client terminal without logging it:

```powershell
function New-CacheScope {
    $b = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($b) } finally { $rng.Dispose() }
    [BitConverter]::ToString($b).Replace('-','')
}
$scoped = $auth.Clone()
$scoped['X-Vkllm-Cache-Scope'] = New-CacheScope
$systemText = 'Answer clearly and briefly. Explain the reason, then give one concrete example. Keep the answer grounded in the given text and do not use tools.'
function Request-Fork($question, $headers) {
    $b = @{model='local';messages=@(@{role='system';content=$systemText},@{role='user';content=$question});temperature=0;max_tokens=90}
    Invoke-RestMethod $baseUri -Method Post -Headers $headers -ContentType 'application/json' -Body ($b | ConvertTo-Json -Compress -Depth 8)
}
Request-Fork 'Explain a stack.' $scoped
Request-Fork 'Explain a queue instead.' $scoped
Request-Fork 'Explain a queue instead.' $auth   # missing scope: fresh
$other = $auth.Clone(); $other['X-Vkllm-Cache-Scope'] = New-CacheScope
Request-Fork 'Explain a queue instead.' $other  # unrelated scope: fresh
```

Compare exact outputs and `SHARED_PAGES` cached tokens, restore time, unique bytes and gross duplicate KV avoided. Also vary one token in the system prefix, try a retained endpoint continuation, cancel before publish, and force slot replacement; never reuse a scope across unrelated clients. Run the analogous native text requests through Anthropic separately, not as an interchangeable namespace. All runtime checks remain owner-only.

**Phase 1.6 — text service limits.** Both modes queue validated jobs in order and run one engine callback at a time. OpenAI chat, Anthropic messages/count and JEV share the same lease. The default `--server-queue 0` allows 16 live handlers, 64 KiB headers, 128 MiB bodies, 120 seconds total intake and 30 seconds per send. It has no fixed queue wait deadline. A confirmed disconnect removes queued work. `max_slots` controls parked conversations. It does not enable concurrent decode.

Explicit `--server-queue N` (1–64) permits N waiting jobs with a 120-second wait deadline and N + 5 live handlers. It allows 64 KiB headers, 8 MiB bodies, 30 seconds total intake and 5 seconds per logical send. Full or expired admission returns 503. Neither mode can interrupt a running driver call. See [service recovery](SERVICE_RECOVERY.md) and [owner evidence](PHASE_1_VALIDATION.md).

For an owner queue comparison use the same 4B server/config, `--prefix-cache off --grammar-head off --shared-prefix-pages off`, first with `--server-queue 0`, then `--server-queue 2`. While one long request is generating, issue several short ones. This PowerShell client example launches independent buffered requests; verify actual enqueue order from observations, not process start order:

```powershell
$jobs = @(900, 32, 32, 32, 32 | ForEach-Object {
    Start-Job -ArgumentList $_ -ScriptBlock { param($n)
        $h = @{Authorization=('Bearer ' + $env:VKLLM_API_KEY)}
        $b = @{model='local';messages=@(@{role='user';content='Explain how a compiler works in detail.'});temperature=0;seed=12;max_tokens=$n}
        try {
            $r = Invoke-RestMethod 'http://127.0.0.1:8099/v1/chat/completions' -Method Post -Headers $h -ContentType 'application/json' -Body ($b | ConvertTo-Json -Compress -Depth 8)
            [pscustomobject]@{limit=$n; timing=$r.timings; tokens=$r.usage.completion_tokens}
        } catch { [pscustomobject]@{limit=$n; status=$_.Exception.Response.StatusCode; reason=$_.Exception.Message} }
    }
})
$jobs | Receive-Job -Wait
```

Repeat with Anthropic streaming/buffered, counting, queue-full, queued/running disconnect and slow readers. Compare equal accepted workloads and report aggregate completed throughput, first-user latency, p95 queue wait, memory and exact seeded/cached behavior separately; do not count a 503 as successful work. See `testgaps.md` for the full owner checklist.

### Wave 13 dense importance, low-bit weights and Quest-Verify

These are owner-run comparisons, not measured recommendations. Use a fresh private output directory on a volume with sufficient free space. Keep the exact native calibration base and the original checkpoint. Do not reuse calibration text for held-out quality checks.

**Dense importance (4.16.1).** `--dense-imatrix-out NEW --imatrix-file TEXT` is an offline CPU collection command, separate from legacy routed-expert `--imatrix-out`. It uses ordinary dense MLP CPU prefill with F16 KV, context equal to the window, batch 64, and no drafts, input skipping or GPU. The corpus is capped at 4 MiB; 1–512 evenly spaced distinct window starts may overlap. Each tensor records input-column sums of squares, shape and observed token-row count. Gate and up read the same pre-quantization input; down sees the activated MLP vector. Gate/up share the aggregate under their own exact names; routed and shared expert statistics are separate. The versioned `QDIMAT01` file retains no input text, IDs or raw activations. File size and SHA-256 bind it to the complete native input file. Missing and covered-all-zero are distinct; neither authorizes a lower precision. A cancelled or failed collection does not publish a partial artifact. Keep the native base immutable while it is being mapped or hashed.

```powershell
$src = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line.Substring(8) -split '\s+'
$exe = Join-Path $env:TEMP ('vkllm-w13-owner-' + [guid]::NewGuid().ToString('N') + '.exe')
gcc -O3 -Wall -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party @src -o $exe -lws2_32
if ($LASTEXITCODE) { throw 'Wave 13 build failed' }
$out = Join-Path (Get-Location) ('wave13-owner-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$cleanCfg = Join-Path $out 'cpu-owner.ini'
New-Item -ItemType File -Path $cleanCfg -ErrorAction Stop | Out-Null
$base = Join-Path $out '4b-original-f32.vklm'
$stats = Join-Path $out '4b.dimat'
# Set $hf to the original local 4B checkpoint folder. No downloads.
python tools\convert.py --hf-dir $hf --dense f32 --no-vision --no-mtp $base
if ($LASTEXITCODE) { throw 'Base conversion failed' }
& $exe --config $cleanCfg -m $base --dense-imatrix-out $stats --imatrix-file .\calibration.txt --imatrix-window 256 --imatrix-chunks 64
if ($LASTEXITCODE) { throw 'Dense importance collection failed' }
python tools\requant.py $base --inspect-dense-imatrix $stats
# Negative control: set $otherBase to a different native file; expect rejection.
python tools\requant.py $otherBase --inspect-dense-imatrix $stats
```

For a lower-cost smoke check, use fewer windows and a shorter valid corpus before the full collection. Accept only a fresh artifact with the expected records and counts. A different precision of the same checkpoint is a different input file and should fail inspection. Native F32 takes substantial disk, bandwidth and collection time (roughly four bytes per stored weight before overhead). Start with 4B; defer dense 27B F32 unless actual RAM and storage headroom support it.

**Matched low-bit layouts (4.16.2).** The three original pilot arms use the same exact calibrated source and the same eligible middle-layer dense MLP matrices. The Q4 and Q3 arms are matched controls for those matrices, not whole-model Q4 or Q3 presets. Q4 uses the ordinary Q4 encoder; Q3 and Q2A use the calibration-weighted asymmetric encoder. Mixed uses Q2A on gate/up and Q3 on down. The first and last two layers, embedding and output head (including ties), attention, recurrence and other untouched weights retain source precision. Widths not divisible by 256, missing/zero energy and unsupported source codecs are reported and left as-is. Routed/MoE, aliased extents and stale column copies are outside this pilot. Prefer original native F32; an exact separately calibrated quantized source is accepted only with explicit `--allow-requantized-source` when any tensor would be re-rounded.

W22 adds the [importance-aware fourth arm](QUANT_MIX.md). It compares the calibrated reconstruction error of the actual Q2A and Q3 rows for each eligible gate or up tensor. Use `--dense-pilot importance` and `tools/xray.py FILE --dense-layout` to inspect the decisions.

Native v3 is an experimental **manual CPU** model file, not an Auto/pull variant. Make it from a text-only native base (`--no-vision` for the local source conversion). It rejects GPU routes and external drafting or input skipping. Disk-backed tool/model state is disabled; start fresh. Existing in-memory state remains private to the loaded model. Existing standard native v1/v2 formats are unchanged. A bounded embedded report lists every source/final type, coverage, reason, additional rounding and actual packed bytes; x-ray checks that report against the physical directory. Size is not speed: less mapped data may not offset changed kernels, output quality or the other protected weights. These arms do not estimate physical RAM or memory traffic from byte totals.

```powershell
$layouts = @{}
foreach ($arm in 'q4','q3','mixed') {
    $layouts[$arm] = Join-Path $out ('4b-pilot-' + $arm + '.vklm')
    python tools\requant.py $base $layouts[$arm] --dense-pilot $arm --dense-imatrix $stats
    if ($LASTEXITCODE) { throw "Dense layout $arm failed" }
    python tools\xray.py $layouts[$arm] --dense-layout
    if ($LASTEXITCODE) { throw "Dense layout $arm inspection failed" }
}
$cpu = @('--config',$cleanCfg,'--gpu','0','--gpu-prefill-only','off','--draft-gpu-layers','0','--threads','4','--context','16384','--kv-type','f16','--mtp','off','--copy-ahead','off','--spec-cost','off','--copy-index','off','--temp','0','--presence-penalty','0','--effort','off','--fast-scores','off','--repack','off','--skip-inputs','0','--profile')
foreach ($arm in 'q4','q3','mixed') {
    & $exe @cpu -m $layouts[$arm] --raw -n 256 -f .\heldout-prompt.txt
    if ($LASTEXITCODE) { throw "Dense layout $arm inference failed" }
}
```

Keep binary, CPU threads, context and KV format fixed. Repeat with separate held-out coding, prose and instruction-following tasks, then long held-out prompts at matched **occupied** context. Predeclare acceptable quality drift and check completion, long-context retrieval and correctness before comparing matched runs. Capture loaded model/pilot identity, prefill latency, committed decode throughput, and process peak working set/private bytes separately; report spread and failures. Do not compare an output that quit early with a completed run over the same advertised token cap. The roadmap's 0.493 GB was an illustrative packing estimate for a different all-Q2A MLP layout, not a result for this mixed pilot.

**Quest-Verify (4.18.1).** `--quest-verify-pages N` is off at zero. It can propose one token with selected 16-row pages, then verify a two-row causal pair with full F16 attention and the singleton projection arithmetic on each row. Both tentative rows are private; commit copies only the exact accepted prefix. The fallback uses ordinary full singleton decoding. The first 64 rows, the recent full pages (default four, `--quest-verify-recent 1..16`) and the unfinished page stay visible to the proposal. Neither standalone Quest (`kv_sparse_pages`) nor SSD is a verification mode. Draft-only envelopes and tail, rankings and scores are limited to 128 MiB of private allocations beyond the full target's normal RAM; if they cannot be admitted, use plain decode.

Use a fresh raw greedy run on a native v2 plain attention-only Llama-style CPU text checkpoint with F16 KV and no other draft, cache or mask. The repo's Qwen DeltaNet/Qwen4 files and MiniCPM5-15B MoE are not controls. If already available locally, a compatible Llama 3.2-1B-Instruct native text file is a starting point. Do not assume architecture names alone establish actual eligibility. This comparison does not use a native v3 low-bit pilot file.

```powershell
# Set $attentionModel to a qualifying existing local native checkpoint.
# Tokenize a held-out long prefix once; reuse the same IDs in both arms.
$ids = Join-Path $out 'occupied-token-ids.txt'
& $exe --config $cleanCfg -m $attentionModel --tokenize-file .\occupied-prefix.txt | Set-Content -LiteralPath $ids -Encoding ASCII
if ($LASTEXITCODE) { throw 'Control tokenization failed' }
$qvCPU = $cpu + @('--loop-guard','off','--raw','--prompt-ids',$ids)
& $exe @qvCPU -m $attentionModel --quest-verify-pages 0 -n 256 1> (Join-Path $out 'quest-off.ids') 2> (Join-Path $out 'quest-off.log')
if ($LASTEXITCODE) { throw 'Plain target comparison failed' }
& $exe @qvCPU -m $attentionModel --quest-verify-pages 32 --quest-verify-recent 4 -n 256 1> (Join-Path $out 'quest-on.ids') 2> (Join-Path $out 'quest-on.log')
if ($LASTEXITCODE) { throw 'Quest comparison failed' }
Get-FileHash (Join-Path $out 'quest-off.ids'),(Join-Path $out 'quest-on.ids') -Algorithm SHA256
```

Confirm `QUEST_VERIFY` actually reports verified rounds; short prefixes may simply never prune. Require identical ordered greedy token IDs, stops and continuation at matched occupied contexts before looking at speed. Include short-prefix fallback, context exhaustion, rejection, stop, cancellation and fresh restart. Repeat long contexts with 16/32/64 selected pages and recent budgets 4/8 at the same sink and prompt, recording proposal, selection, verification, commit/discard and memory costs separately. The four-page sink and four-page initial recent setting match the existing Quest bands. A run with legacy sparse committed attention is a separate approximate control, not the full-target baseline. Selection is part of proposal time; do not sum nested timers. Separate selection from I/O: no SSD or prefetch mode is part of this pilot, so this comparison does not measure storage effects. Recommendation stays on hold pending repeated full-target agreement and lower end-to-end latency; the extra same-model draft may erase any verifier gain.

### Wave 14 direct GGUF and architecture assessments

For [dense LFM2 and LFM3-1.7B GGUF](LFM2.md), use the separate CPU and Vulkan instructions. The raw CPU restrictions below apply to the original Llama-3 and Qwen3 routes.

**Direct GGUF (5.1)** accepts a single little-endian v3 file for raw CPU text, token inspection or offline planning. Supported layouts are dense Llama-3 with the canonical 128,256-piece `llama-bpe` tokenizer and [dense Qwen3 with the 151,936-piece Qwen2 tokenizer](PHASE_B.md#w23--gguf). Llama uses adjacent-pair RoPE. Qwen3 uses split-half RoPE and Q/K normalization. Omitted output weights tie to embeddings.

At least one Q4_0, Q8_0, Q4_K or Q6_K matrix is required. K blocks require widths divisible by 256 and remain mapped. F32 tensors also remain mapped. The 16 GiB arena holds rearranged Q4_0/Q8_0 matrices and F16 tensors expanded to F32. Loading checks nonfinite values. The file's advertised context does not guarantee usable context.

The embedded chat template is not executed or used. This path does not support chat, serving, tools, images, pulling, non-CPU pins, sidecar drafts, sparse/spilled KV, other K-quants, IQ, sharded files, or native Wave 13 calibration/dense-layout/Quest pilots. Native `.vklm`/`.q4pc` and `.gguf` control vectors keep their separate paths. Do not edit the file while it is mapped. Auto checks the same retained file and can recommend CPU settings subject to pins; dry-run and forecast validate structure and tokenizer without converting weights or running inference. The forecast has no GGUF target traffic or speed estimate. Actual load also checks weight values and available host memory.

See [Phase B](PHASE_B.md) for `--doctor`, `--recommend`, `--auto-draft`, the CPU kernel switches, expert demand hints and the standalone Qwen and split-file directory inspector. The [deferred work table](PHASE_B.md#deferred-work-and-reopening-criteria) explains the remaining format limits and performance decisions.

**Owner-only compatibility comparison.** Start with already local Q4_0 and Q8_0 copies of one qualifying Llama-3 checkpoint (for example a compatible Llama 3.2 1B variant). The filename/model card alone does not prove eligibility. Use an empty private config rather than changing `vkllm.ini`. Record exact file hashes, pinned executable/reference builds, free RAM, load time, peak process private bytes and working set separately. Source mapping, converted rows, tokenizer, CPU repack and their startup overlap are not all the same as RSS.

```powershell
$src = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line.Substring(8) -split '\s+'
$out = Join-Path $env:TEMP ('vkllm-w14-owner-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$exe = Join-Path $out 'vkllm-w14.exe'
$cfg = Join-Path $out 'cpu.ini'
New-Item -ItemType File -Path $cfg -ErrorAction Stop | Out-Null
gcc -O3 -Wall -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party @src -o $exe -lws2_32
if ($LASTEXITCODE) { throw 'Wave 14 build failed' }
$cpu = @('--config',$cfg,'--gpu','0','--gpu-prefill-only','off','--draft-gpu-layers','0','--threads','4','--batch','64','--context','4096','--kv-type','f16','--fast-scores','off','--mtp','off','--repack','off','--preload','off','--temp','0','--presence-penalty','0','--loop-guard','off')
# Set $q4 and $q8 to the two existing GGUF paths for the same checkpoint.
$cases = @([pscustomobject]@{ Arm='q4'; Path=$q4 }, [pscustomobject]@{ Arm='q8'; Path=$q8 })
foreach ($case in $cases) {
    $gguf = $case.Path
    $name = $case.Arm
    & $exe @cpu --auto --dry-run -m $gguf
    & $exe @cpu --auto --forecast-json -m $gguf
    & $exe @cpu -m $gguf --tokenize-file .\heldout-prefix.txt | Set-Content -Encoding ASCII (Join-Path $out "$name.prompt.ids")
    & $exe @cpu --raw -m $gguf --profile -n 128 -f .\heldout-prefix.txt 1> (Join-Path $out "$name.output.txt") 2> (Join-Path $out "$name.profile.txt")
}
# Compare live Auto, still raw and CPU-only, with the same pins and immutable file:
& $exe @cpu --auto --raw -m $q4 -n 128 -f .\heldout-prefix.txt
# Optional logits comparison: an ASCII file with a short, exact reference input ID sequence.
& $exe @cpu --raw -m $q4 --logits-test .\short-reference.ids (Join-Path $out 'q4-logits.bin')
# Set $reject to an existing unsupported or privately prepared malformed GGUF copy:
& $exe @cpu --auto --dry-run -m $reject
```

Compare **each artifact with itself** using an equivalent [llama.cpp CPU reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md), not Q4_0 against Q8_0 for numerical parity. For tokenizer ID files compare ordinary UTF-8 text, without special-token parsing or automatic BOS; raw generation separately follows actual file BOS/EOG settings. Include whitespace, punctuation, multilingual text, held-out continuation and multiple depths. Match raw input, sampling, cache format, context, generated-token budget, stop rules and batch; report any mismatch rather than assuming backend parity. For exact generated IDs use `--prompt-ids` with a separately prepared ASCII ID file including BOS only when required. If testing invalid input, use a distinct disposable copy, never damage the original. Compare explicit GPU/draft/chat refusals and ensure native models still load.

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and [llama.cpp Llama conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/llama.py) for the format and Q/K row orientation. Model compatibility, parity, speed and actual memory fit remain owner checks.

**Assessed, not loadable in this route.**

- **Alpie Seed:** the [pinned 169Pi release](https://huggingface.co/169Pi/Alpie_Seed_GGUF/tree/e6a11c808ddcd6efcc7a9c1206c739b1a377b808) lists `alpie_seed-text-q4_k_m.gguf` (5.63 GB) and a separate `alpie_seed-vl-mmproj-f16.gguf` (922 MB). The Qwen3.5-9B hybrid architecture and tokenizer still fall outside this Llama loader, even for recognized K blocks. Image input separately needs a validated projector/processor/position mapping. The advertised 262K is not usable-context evidence for the laptop.
- **Nemotron Decision NVFP4:** NVIDIA's [pinned checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/c6b695cf42f0130b159163e580d1af765c9fd804) is a mixed-precision Safetensors decision encoder, not GGUF or JEV. There is no verified vkllm CPU fallback or `/v1/decide` alias.
- **JEPA, Fast-dLLM v2 and Spark/DSpark:** see the [assessment matrix](../SUPPORTED_MODELS.md#wave-14-assessments-not-runnable-backends). No backend was added for these models.

### Wave 18 Smart Auto 2.0

Use `--auto --auto-tune -m FILE -p TEXT` to compare local configurations from a fresh baseline. The command exits without answering the prompt. Use `--auto --auto-use-tuning -m FILE -p TEXT` on later requests to allow a saved choice. Plain `--auto` skips model-trial lookup. `--calibrate` measures hardware kernels separately. `--auto-explain` shows hardware evidence and whether the CPU Q4 preference applied on a live run.

The first scope is one fresh native v1/v2 Qwen3.5-family or Qwen4 text chat. Supply both the local model and prompt on the command line. Use `--vision off` for files containing a vision tower. Keep tools, external drafts, adapters, sparse or spilled KV, memory and sustained pilots, profiling and images off. Existing internal MTP can participate when compatible. Trials cannot be combined with serving, raw mode, pull, preview, calibration, reset or INI writes. GGUF, native v3 pilots and other architectures do not enter model trials.

**What gets measured**

- Stock Auto is the control. Candidates can vary free CPU workers, batch, x86 repacking, admitted Vulkan layer splits, resident expert layers and hot expert cache. A fixed worker pool, explicit pins or insufficient headroom can eliminate alternatives. The planner preserves the requested context, quality and generation settings. Unknown GPU budget prevents trials on that route. Estimates reserve 10% of available host memory and 20% of the device ceiling. Driver allocations remain uncertain.
- One unscored stock run and three rotating rounds cover at most eight plans. Each child starts afresh, loads the model and generates under the same seed. Search time includes repeated startup and teardown. Allow at most 90 seconds per child and 300 seconds for the comparison loop, plus ordinary Auto startup and history I/O. Ctrl+C interrupts the comparison. The owner can inspect stderr for candidate numbers, placement, costs and rejection reasons.
- Maximum input is 65,536 bytes and 16,384 rendered tokens, subject to context capacity. Trials stop at 64 generated tokens. For longer requested budgets only an earlier EOS qualifies. Use `-n 32` to compare completed fixed work. A budget stop is reported separately from a natural finish. A reasoning-only result, split UTF-8, route change or different committed token sequence cannot win. Use `--effort off` for the first control.
- Balanced optimizes time from launching the child to its first visible answer for at most 512 input and 32 committed output tokens. Longer jobs, speed and quality optimize completion time. Battery retains stock because energy is unmeasured. Queue latency and network delivery are outside this single-request measurement. Setup time is included. Measured model rates are specific to the actual workload.
- Both the objective and total duration must have a three-run range no larger than 10% of the median. The slowest winning repeat must beat the fastest control by at least 5%. A first-answer win may increase median completion by at most 5%. No win leaves existing history unchanged. The short sweep can miss better settings.

**History and recovery**

`placements-v1.bin` holds at most 24 preferences for 14 days under `%LOCALAPPDATA%\vkllm-auto` on Windows, `$XDG_CACHE_HOME/vkllm-auto` or `~/.vkllm-auto` elsewhere. It contains configuration, realized route, aggregate timings and hashed scope, with no prompts, output IDs, generated text or file paths. Matching includes executable, model file identity and header, hardware, driver, power, profile, relevant settings and the rendered prompt length rounded up to a power of two. A match still has to survive fresh admission and memory checks. A stable file identity is not a content signature.

For a missing, expired, corrupt or infeasible preference, reuse keeps stock Auto. A changed route discovered after load stops before output and requests a one-hour cooldown. Retry without `--auto-use-tuning`. A failed generation can also suspend reuse for the next request. No live migration occurs. A comparison holds the history writer lock, so simultaneous writes, cooldown or reset can report busy. `--auto-reset` clears calibration, latency and placement history together. To disable reuse without deleting records, omit the reuse flag.

#### Owner comparison on Windows x64

Run in the repository with PowerShell and GCC. These commands stage a fresh `075431a` control without changing branches. The candidate uses the current source list. Both use Vulkan-capable builds so the same executable can also supply the CPU control. Keep the temporary directory and both executable hashes with the results.

~~~powershell
$out = Join-Path $env:TEMP ('vkllm-w18-' + [guid]::NewGuid().ToString('N'))
$base = Join-Path $out 'stock'
New-Item -ItemType Directory -Path $base -ErrorAction Stop | Out-Null
git archive --format=zip --output="$out\stock.zip" 075431a
if ($LASTEXITCODE) { throw 'Cannot archive control' }
Expand-Archive -LiteralPath "$out\stock.zip" -DestinationPath $base
$old = Join-Path $out 'control.exe'
$new = Join-Path $out 'candidate.exe'
$cfg = Join-Path $out 'empty.ini'
New-Item -ItemType File -Path $cfg -ErrorAction Stop | Out-Null
function Build-VkllmOwnerVersion($root, $target) {
    Push-Location -LiteralPath $root
    try {
        $src = (Select-String -Path .\build.bat -Pattern '^set SRC=').Line.Substring(8) -split '\s+'
        gcc -O3 -Wall -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc/third_party @src -o $target -lws2_32
        if ($LASTEXITCODE) { throw "Build failed for $target" }
    } finally { Pop-Location }
}
Build-VkllmOwnerVersion $base $old
Build-VkllmOwnerVersion (Get-Location).Path $new
Get-FileHash -LiteralPath $old,$new
$model = Read-Host 'Full path to the local 4B native .vklm file'
$common = @('--config',$cfg,'-m',$model,'--temp','0','--effort','off','--vision','off','-n','32')
$route = @('--gpu','0','--draft-gpu-layers','0','--gpu-prefill-only','off')
$training = 'Explain how a small town can reduce water use in one paragraph.'
$held = 'Explain how a small town can reduce food waste in one paragraph.'
& $old @common @route --auto --auto-explain -p $held
& $new @common @route --auto --auto-explain -p $held
& $new --config $cfg @route --calibrate
& $new @common @route --auto --auto-explain -p $held
& $new @common @route --auto-tune -p $training
& $new @common @route --auto --auto-use-tuning --auto-explain -p $held
foreach ($workers in 2,3,4) {
    & $new @common @route --auto --auto-explain -t $workers -p $held
}
~~~

Calibration and tuning write local history. Keep failures in the report. Repeat the comparison on the RTX 4060 with `$route = @()` to admit eligible GPUs. Compare CPU, intermediate splits and the largest admitted split manually with `--gpu 0`, a supported positive layer count and `--gpu -1` on separate ordinary Auto runs. Confirm actual device, layers, KV, cache slots and any fallback. Repeat on the 27B dense and 35B MoE files where available. Re-run with a longer prompt and a separate `-n 64` budget. Match the trial and held-out prompt length buckets. No match is a useful outcome to record.

Record median and spread over at least three fresh held-out runs, first visible answer, total completion, committed tokens per decode second, peak host and device memory, failures and one-time search cost. Keep equal-setting cross-machine comparisons separate from each machine's best observed configuration. Inspect answers, EOS and continuation with the winning manual settings before considering a default change.

## Profiling local CPU generation

For Qwen3.5, Qwen4 and MiniCPM5 MoE text generation, a CPU-only CLI request with `--profile` adds the following stderr records. Compare speed in separate runs with profiling off. Timings overlap and cannot be added together.

- `PROFILE local_cpu` reports actual stream and KV formats. The logical end payload counts K and V once per owning attention layer at the final model position. A sampled output token may still be pending. Capacity, attended positions, index data, recurrent state, draft storage and resident memory are different measurements.
- The phase lines cover prompt, decode and verification. `mix_boundary_ms` spans the residual update after attention or DeltaNet through the input mix before the MLP. `update_rms_subset_ms` ends before any mixer projections. `attention_scan_ms` covers the attention head dispatch after key selection. Position totals count query rows across target layers before expanding by head count.
- `expert_profile` gives overall and per-layer router observations. Divide adjacent overlap by adjacent pairs times top-k to estimate the fraction repeated from the preceding row in that layer and phase. A gap of zero means consecutive rows. Cold means first seen in this request phase. Grouped weight bytes are logical gate/up and down payloads counted once per selected expert per invocation. Cache copies, stalls and unused evictions appear separately in `PROFILE local_cache` and cumulative `CPU_EXPERT` diagnostics.
- `PROFILE local_draft` shows the active DFlash capture layout. Use proposal and verification counts to confirm actual use. Legacy sidecars carry no tokenizer hash or target revision. Use trusted, compatible files. Verification work includes rejected candidates.

## Nemotron Lightning and DiffusionGemma

These experimental CPU paths use the unified version 4 `.vklm` container. Convert a pinned checkpoint or local snapshot with Python 3.10+, NumPy and `huggingface_hub`. Lightning also needs `tokenizers==0.22.1`. Conversion keeps source files and refuses to overwrite an existing output. Existing `.vktxt` files remain readable through the legacy `--text-cpu` path.

```powershell
python tools/convert.py --download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 lightning.vklm
.\vkllm.exe -m lightning.vklm -t 4 -c 4096 -n 64 -p "Why is the sky blue?"

python tools/convert.py --download nvidia/Nemotron-Labs-Cascade-3-30B-A3B cascade.vklm
.\vkllm.exe -m cascade.vklm --gpu 99 -p "Why is the sky blue?"
.\vkllm.exe -m lightning.vklm -t 4 -c 4096 -n 128

python tools/convert.py --download google/diffusiongemma-26B-A4B-it diffusion.vklm
.\vkllm.exe -m diffusion.vklm -t 4 -c 4096 -n 256 --seed 1 -p "Why is the sky blue?"
```

Cascade-3 is the same 52-layer graph. Conversion quantizes the BF16 repo into that NVFP4 pack, then `--gpu 99` runs the existing Vulkan path. The same `-m MODEL.vklm` command accepts the INI, CLI overrides, `--auto --dry-run` and `--serve` with both chat APIs. Use [per-model setup](SETTINGS.md#per-model-setup) to generate the configuration. `-p TEXT` and `-f FILE` submit one prompt. `--raw` bypasses formatting. Lightning accepts `-s TEXT` for a system message, alternating text turns, `--effort on|low|medium|high|xhigh` thinking control, and the usual sampling controls; by default (`--gpu -1` / `--gpu 99`) it uses full 52-layer Vulkan acceleration with `16×16×16` Tensor-Core (`VK_KHR_cooperative_matrix`) prefill (`305.1–346.8 tok/s` on 4.2K prompts), persistent warm NVFP4 expert caching (`562` slots on 8 GB RTX 4060), overlapped L2-fused AVX2 CPU cold experts, asynchronous background OS prefetch (`VKLLM_TP_PREFETCH=0` to disable), native `--solospec DIR` greedy & lossless sampled `LiteTree` speculation (up to `47.1 tok/s` decode), `NlRadix` multi-branch HTTP prefix caching (`9.5 ms` restore) + typing-time `/v1/chat/prefill`, and `< 30 ms` `/v1/sessions` persistent disk sessions across server restarts *(use `--gpu 0 --gpu-head 1` or `VKLLM_NL_GPU=0` for head-only, `--gpu 0` for pure CPU)*. DiffusionGemma uses the checkpoint's fixed sampler and block schedule with one user message per request and does not use tools, MTP, or persistent sessions.

`--text-cpu` remains available for existing `.vktxt` packages. That compatibility path bypasses INI, Auto, GPU, serving and persistent sessions. See [Lightning](NEMOTRON_LIGHTNING.md) and [DiffusionGemma](DIFFUSIONGEMMA.md) for model-specific limits.

## Reference: details moved here from the README

The README is short. These parts used to be in it.

### Benchmarks (full table)

RTX 4060 8 GB, i9-14900KF (24 threads, AVX-VNNI), 64 GB DDR5, Windows 11. Greedy, one 400-token answer, `--preload --profile`;
run-to-run noise is about ±1 tok/s, prompt speed varies more (50–59 tok/s) with background load.

| model file | size | decode, MTP | decode, DFlash2 block 4 | VRAM used | notes |
|---|---|---|---|---|---|
| Qwen4-35B-A3B **Q4** | 32.7 GB | **34 tok/s** | **31.6 tok/s** | 4.9 GB (2.6 dense + 2.3 cache) | was 24 tok/s with whole layers on the GPU |
| Qwen4-35B-A3B **q3** experts | 28.7 GB | 31.9 tok/s | 31.3 tok/s | 4.9 GB, cache 1,677 slots (Q4: 1,316) | perplexity +3.2% vs Q4 |
| Qwen4-35B-A3B **iq2_mix** experts | 26.8 GB | 31.6 tok/s | 31.6 tok/s | 4.9 GB, cache 2,068 slots | perplexity +9.2% vs Q4; experts 11.4 GB, all of them in VRAM needs ~14 GB (not measured) |
| Qwen3.5-4B Q4 | 3.1 GB | **59–62 tok/s** (v1.7.0) | DFlash draft on the GPU (v1.7.0): 49 tok/s prose, **87 tok/s** code edit (MTP alone: 82) | whole model on the GPU | 2K prompt 1,412 tok/s (v1.7.0) |
| Inkling-2-Mini 26B (IQ4_NL) | 14.9 GiB | none: **17.2 tok/s** on the GPU (CPU alone 15.3–15.9, llama.cpp CPU 16.5) | – | 0.5 GB dense + 0.8 GB caches + 3.3 GB expert cache | 80% of the experts still run on the CPU; prompt 59 tok/s on the GPU (CPU 52, llama.cpp CPU 86) |
| MiniCPM5-1B (Llama-style, 8-bit / 4-bit) | 1.2 / 0.6 GB | none: **142 / 152 tok/s** on the GPU at a short context, **97 / 100** at 4.4K tokens (CPU alone 79 / 116 and 45 / 56) | – | 1.2 / 0.9 GB + KV cache | prompt 4.4K tokens: 655 / 610 tok/s on the GPU (CPU 321 / 326); see [Llama-style models](#llama-style-models-llamaforcausallm) |
| Gemma 4 E2B (8-bit / 4-bit) | 4.9 / 3 GB | none: **51 / 53 tok/s** on the GPU at a short context, 37 / 38 at 3.4K tokens (CPU alone 28 / 41 and 23 / 34) | – | 2.1 GB + KV cache (8-bit) | prompt 3.4K tokens: 636 / 533 tok/s on the GPU (CPU 130 / 151); real weights match transformers (KL 0.00000 with f32); see [Gemma 4](#gemma-4-text-path) |
| Gemma 4 12B (4-bit) | 6.7 GB | none: **15.8 tok/s** with 36 of 48 layers on the GPU (CPU alone 10.4), 13.2 after a 3.4K prompt (CPU 9.0) | – | 5.7 GB + KV cache | prompt 3.4K tokens: 71 tok/s (CPU 39); real weights checked against transformers (KL 0.004-0.006 vs bfloat16) |
| MiniCPM5-15B-A2.5B (Q4 experts, 8-bit dense) | 9.2 GB | none (the model has no draft layer): **36–42 tok/s** (CPU alone 34–36) | – | 5.0 GB (1.5 dense + 3.5 cache) | expert cache hit rate 58% after the first answer, 67–71% later; prompt 180–212 tok/s (CPU 140–163) |

**Prompt processing** uses the GPU's tensor cores (`VK_KHR_cooperative_matrix`, fp16 x fp16 -> fp32) for 16 or more tokens at a time on GPUs that
have them (NVIDIA RTX; AMD RDNA 3/4 and Intel Arc should work but are untested) across Q8, Q4, IQ4_NL, KF4, and direct GGUF `Q4_K`/`Q6_K` weights (`VKLLM_GGUF_COOP=0` to disable GGUF tensor-core prefill), and the older shader otherwise. On 32-lane subgroup GPUs, `norm32` (including universal fused `Residual + RMSNorm` across all `HCn == 1` `.vklm`/`.gguf` models and all `T >= 1`, `VKLLM_GPU_RESFUSE=0` to disable), `route32`, `attn_gqa32` (warp-shuffle Shared-KV GQA FlashDecoding), `qkprep32`, `delta_reg32`/`delta32`, `nvfp4_32`, `nl_gemv32`, and `nl_ops32` eliminate shared-memory workgroup barriers via warp `subgroupAdd`/`subgroupShuffleXor` (`VKLLM_GPU_NORM32=0`, `VKLLM_GPU_ROUTE32=0`, `VKLLM_GPU_ATTNGQA32=0`, `VKLLM_GPU_QKPREP32=0`, `VKLLM_GPU_DELTA32=0`, `VKLLM_GPU_NL32=0` to fall back). Pure-attention dense and MoE models without a neural MTP/DFlash drafter (`Qwen3-Coder`, `Llama`, `Gemma 4`, `Mistral`, `Mixtral`, `MiniCPM5-15B`, direct `.gguf`) also run zero-VRAM lossless `AutoCopy` speculative drafting (`O(1)` 4-way 3-gram suffix match + syntax-indentation continuation verified in one batched pass, `VKLLM_AUTO_COPY=0` to disable; *RTX 4060 verified on Qwen3-Coder-30B-A3B: 34.9 → 40.9 tok/s cold, +17.2%*). Hybrid MoE cold-expert CPU fallback (`model_moe_cpu`) borrows single-row quantized inputs zero-copy and keeps decode SwiGLU inline in L1 (`rows * inter < 65536`). Measured on the RTX 4060: Qwen3.5-4B,
260-token prompt **181 -> 505 tok/s** (31-token prompt 147 -> 398); Qwen4-35B-A3B Q4, 260-token prompt 86 -> 96–99 tok/s (the GPU part of prefill
dropped from 1,045 to 684 ms, but the experts running on the CPU still take ~1,450 ms). Decoding is unchanged (it uses 1–8 tokens at a time).
v1.7.0 reads prompts 2.4–5.4x faster than v1.6.0 (new prompt kernels and a faster MoE readback): see the v1.7.0 table in [MoE prompts](#moe-prompts-and-gpu-memory-moe_prefill_gpu-prompt_refill-kv_initial).

The cache hit rate is 48–55% for all three Qwen4 files. The smaller experts hold more slots but did **not** make decoding faster
here: the CPU kernels spend their time unpacking 3- and 2-bit weights, not waiting for RAM. Quality of q3 / iq2_mix: same 5/6 on a
small coding check as Q4 (`tests/code_sanity.py`), KL 0.095 / 0.208 against Q4 on held-out text (`tests/eval_quant.py`).
Expectation, not measured: a PC with 4 GB VRAM, 32 GB RAM and an NVMe SSD should run Qwen4-35B-A3B with `gpu_layers = -1`,
`gpu_experts = 0`, `gpu_expert_cache = 0` and `engram_cache = off` (the dense part is ~3 GB).

### Coming from qwen4pc

The project was renamed (`qwen4pc.exe` -> `vkllm.exe`, `.q4pc` -> `.vklm`). Nothing has to be converted again:
existing `.q4pc` files load as they are (`convert.py` and `requant.py` now write the new `VKLLM001` header and read both), a `qwen4pc.ini` is
used when there is no `vkllm.ini`, `QWEN4PC_*` environment variables still work next to `VKLLM_*`, and a tools file may keep its `"qwen4pc"` key.
`bin\vkllm-arm64.exe` is the previous ARM64 build under its new name (there is no ARM64 compiler here to rebuild it); it still reads `qwen4pc.ini`
and `QWEN4PC_*`.

### Linux and macOS

```
make            # CPU + Vulkan (the Vulkan driver is loaded at run time; x86-64 AVX2 or ARM64 NEON)
make GPU=0      # CPU only
./vkllm -m qwen4-35b.vklm
```

Needs gcc and `libdl`; `python3 tools/build_shaders.py` (glslangValidator) only after editing `src/shaders`. Model conversion is the same as on Windows.

**macOS on Apple Silicon (M1 and later)**

Install the Xcode Command Line Tools and run `make CC=clang GPU=0` at the repository root. Darwin defaults to the CPU backend. The ARM64 production build compiled locally with NEON and dot product enabled. Model execution and Windows workflow parity still need owner validation. See [macOS workflows](MACOS_WORKFLOWS.md) for optional partial native Metal offload and Vulkan portability builds. Intel Macs are outside this validation scope.

- Use `--config FILE` to choose settings explicitly. Otherwise the current directory takes precedence over the executable directory for each filename. The search considers `vkllm.ini` before legacy `qwen4pc.ini`. On macOS a symlink points discovery to the real executable directory.
- For library discovery, explicit `--models-dir` or configured `models_dir` takes precedence over `VKLLM_MODELS_DIR`, then `vkllm-models.ini` beside the executable. A relative library entry in that file resolves from its directory.
- From another working directory, invoke the binary by absolute path with `--show-config` and `--list-models` separately. Check the effective settings and model list against your installation. These commands do not establish inference quality.
- Phase 1 still needs owner evidence for CPU output with one and multiple threads, memory mapping and atomic file replacement, tool and media worker startup and cancellation, and local server streaming, disconnect and recovery. Compare the same package, prompt and settings with the Windows CPU reference. Record the revision, chip, macOS version and any errors.

The GPU code was written and tested on an NVIDIA RTX 4060; other Vulkan 1.2 GPUs (AMD, Intel, Adreno) should work but are less tested. If the GPU output looks wrong, use `gpu_layers = 0`.

Tests: `tests/run_tests.sh` (Linux / WSL: needs torch + transformers), `python tests/test_asym.py` (Q3 / Q2 formats), `python tests/test_dflash_gpu.py EXE MODEL DRAFT`.

### Converting: smaller experts, LoRA, draft models

Smaller experts (Q4 file in, new file out; 15 minutes): see [3-bit and 2-bit experts](#3-bit-and-2-bit-experts-qwen4-35b-a3b-qwen35-35b-a3b). `--dense q4` shrinks a model that was converted with 8-bit dense weights. LoRA adapters: [Merging a LoRA adapter](#merging-a-lora-adapter). Merge into an 8-bit file (or the BF16 weights) and let `--dense q4` round once: merging into a 4-bit file rounds the matched weights twice. Routed experts are not touched. Draft models: `python tools\convert.py qwen4-35b.dflash2 --draft-model <repo>`. `python tools\convert.py --download Qwen/Qwen4-35B-A3B qwen4-35b.vklm` is about 33 GB.

### v1.7.0 on the same PC, and what changed

The v1.7.0 table (`bench/v160/run.py`, medians of 3, `--temp 0 --effort off --preload on`; v1.6.0 run in the same session) is also in the README.

| model, test | v1.6.0 | v1.7.0 |
|---|---|---|
| Qwen4-35B-A3B Q4, 2,037-token prompt | 176 tok/s, 3 different answers in 3 runs | **420 tok/s**, the same answer every run |
| Qwen4-35B-A3B Q4, grouped prefill off → on (2K) | 165 → 186 tok/s | 141 → 412 tok/s |
| MiniCPM5-15B-A2.5B, grouped prefill off → on (2K) | – | 231 → 635 tok/s |
| Qwen3.5-4B, 2,026-token prompt / answer | 364 / 42.8 tok/s | **1,412 / 61.5 tok/s** (same answer) |
| Qwen3.5-4B, short prompt at 128K context (q8 cache) | 308 / 62.0 tok/s | 862 / 62.6 tok/s |
| MiniCPM5-1B Q8, 2K prompt | ~1,180 tok/s | ~6,400 tok/s |
| Gemma 4 E2B Q4, 2K prompt | ~1,030 tok/s | ~2,970 tok/s |

What made it faster: four new prompt kernels (wide tensor-core matmul `mm_coopw`, DeltaNet with its state in registers `delta_reg`, tiled attention `attn_tile`, tensor-core attention `attn_coop`), MoE router results read from cached memory, and the experts of the next chunk laid out while the GPU works (the environment variables in [SETTINGS.md](SETTINGS.md#environment-variables) turn each one off). With no settings file the program now uses the GPU (`gpu_layers = -1`); before, it ran on the CPU and was 5-9x slower at prompts.

### Key/value cache: one more number

Qwen3.5-4B with a q8 cache: perplexity +0.08% (KL 0.0019, same top word 99.3%).

### Autopilot: more detail

A model given with `-m FILE`, `--pull` or `model =` makes `--auto` read the model's size, experts and Engram table from the file header, so the advice is for that file: a dense model gets no expert settings; `gpu_experts = 99` only when the experts really fit in VRAM; `preload` only when the file fits in the free RAM. Without a model, `--auto` also lists the models that suit this PC:

```
Models for this PC:
  1. Qwen4-35B-A3B Q4 (33 GB)  --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q4.vklm  (hot-expert cache, Engram in RAM)
  2. Qwen3.5-4B Q4 (3.1 GB)    --pull Topurrra/Qwen3.5-4B-VKLM  (fastest; fits the GPU entirely)
```

Rules by tier: under 6 GB VRAM with 16 GB RAM: Qwen3.5-4B; with 32 GB+: Qwen4-35B with `gpu_experts = 0`. 16 GB VRAM: Qwen4-35B-A3B **IQ2mix** (all experts in VRAM, `gpu_experts = 99`) + DFlash2, or Q4 with the hot-expert cache. 8-12 GB: no draft model. `--pull` examples: `bin\vkllm.exe --pull Topurrra/JEV-9B-VKLM --serve` (a decision model).
`--pull` uses the Hugging Face CLI or `curl`, so vkllm stays one ~1.3 MB file with no libraries; with `curl` the file list comes from the Hugging Face API and partial downloads resume. `HF_ENDPOINT` is honoured.

### Decision mode (`--decide`, JEV)

`vkllm` can run **JEV** "System 1" decision models ([autotrust/JEV-9B](https://huggingface.co/autotrust/JEV-9B), Apache-2.0, Qwen3.5-9B backbone).
A decision is **one prefill pass and no text generation**: the question is written as a fixed prompt, the last token's final hidden state goes through
a small fp32 linear head (24 slots), and the slots of the question's kind are softmaxed with a per-kind temperature into **calibrated probabilities**.
Kinds: `noul` (yes/no, also `boolean`), `choice` (2–16 options), `score` (0–5 scale).

**Convert (once).** JEV-9B ships its System 1 as a separate LoRA next to an untouched Qwen3.5-9B, and decisions need *both*, so `convert.py`
merges the adapter (`W + alpha/r · B·A`) while converting and stores the decision head, slot layout and temperatures from `calibration.json` as extra
`jev.*` tensors (older engines and non-JEV files are unaffected). It detects `head.safetensors` + `judge_config.json` by itself (`--jev off` to skip):

```
hf download autotrust/JEV-9B --local-dir hf_jev9b
python tools\convert.py --hf-dir hf_jev9b --dense q4 jev-9b-q4.vklm       # 5.1 GB, ~2 minutes; fits 100% in 8 GB VRAM
```

**Run.**

```
bin\vkllm.exe -m jev-9b-q4.vklm --gpu -1 --decide questions.json
type questions.json | bin\vkllm.exe -m jev-9b-q4.vklm --decide -
```

```json
{ "state": "Customer says the parcel arrived damaged and wants their money back.",
  "questions": [
    { "id": "refund",  "kind": "noul",   "question": "Is the customer asking for a refund?" },
    { "id": "urgency", "kind": "score",  "question": "How urgent is this ticket (0 = not urgent, 5 = critical)?" },
    { "id": "team",    "kind": "choice", "question": "Which team should handle this?", "options": ["billing", "shipping_damage", "technical_support", "sales"] } ] }
```

The input may also be an array of such objects, or questions carrying their own `"state"`; `kind` may be left out (`options` present = choice, else noul).
Output on stdout (everything else, including `--profile`, goes to stderr; the exit code is 1 if any question failed, with an `"error"` in its entry):

```json
{ "results": [ { "index": 0, "id": "refund", "kind": "noul", "question": "...", "options": ["false", "true"],
                 "probabilities": [0.01, 0.99], "decision": "true", "decision_index": 1, "confidence": 0.99, "p_true": 0.99, "tokens": 44 }, ... ] }
```

`score` entries also carry `expected_score`; `probabilities` always align with `options`. Options: `--decide-debug` adds the raw head outputs (`slot_logits`),
`--decide-max-state N` cuts a state longer than N tokens to its first 60% + last 40% like the reference serving does (default 1024, 0 = never; the entry gets
`"state_truncated": true`), `--profile` prints per-decision latency and prefill tok/s. Every question is a fresh pass (the recurrent DeltaNet state has no cheap
prefix sharing, so questions about one long state each pay for the whole prompt).

**Measured** (RTX 4060 8 GB, all 32 layers on the GPU, 4.3 GB VRAM, tensor cores on; `--gpu-check` passes):

| prompt | latency per decision | prefill |
|---|---|---|
| 44 tokens (short yes/no) | **≈ 122 ms** (first decision ≈ 195 ms: GPU warm-up) | 360 tok/s |
| 65–96 tokens (choice / score) | 125–290 ms | 330–370 tok/s |
| 896 tokens (long state) | 2.47 s | 362 tok/s |

Prefill speed is flat because prompt processing on this engine is ~360 tok/s for a 9B at Q4 on this card (the 4B model does 505 tok/s); on the CPU alone it is ~110 tok/s.
**Accuracy** against the model card's own transformers + peft pipeline (`tests/jev_reference.py`, bf16) on 19 decisions (refund triage, sentiment, fraud,
incident routing, structured choice, scores; `tests/jev_all.json`): top-1 agreement 19/19 on CPU and GPU; with **q4** weights max |Δp| 0.086 and mean KL 0.005 (q4 weight noise: about a quarter of the model's own KL of 0.02 to its teacher, but individual probabilities can move by several points), with **q8** weights max |Δp| 0.012, mean KL 0.0001 (9.5 GB, does not fit 8 GB VRAM fully). The model card's published values
are reproduced by the reference to the third decimal. Run the check without torch: `python tests/test_jev.py bin\vkllm.exe jev-9b-q4.vklm`.

Caveats: the converted file contains the **merged** weights, so it is a decision model; its text generation is not the original Qwen3.5-9B (the model card measures 61.6% vs 70.7%
HumanEval for merged weights). JEV-9B mirrors its teacher's mistakes and is weaker than JEV-27B on long option lists; use confidence thresholds for anything that matters. The `softcap` field
of `judge_config.json` is supported (applied to the raw slot values before the temperature) but is `null` for JEV-9B, so that path is untested. `--download` conversion of JEV is not supported (use `--hf-dir`).

### Inkling-2-Mini (looped MoE, CPU + Vulkan GPU)

`inkling2_loop` (Thinking Machines' Inkling-2-Mini, 26B in total; here the abliterated `OBLITERATUS/Inkling-2-Mini-OBLITERATED`) runs on the **CPU** and, by default, with the dense part on the **Vulkan GPU** (details below). It is not a Qwen variant, so it has its own forward pass
(`src/model_inkling2.inc` on the CPU, the end of `src/gpu_vk.c` on the GPU): 24 layers, of which 6–17 run three times (**48 visits**, each with its own KV cache and convolution state; the weights are shared),
no RoPE (a learned relative-position bias plus attention sinks instead), sliding-window attention on 20 layers, short convolutions on K, V and both layer outputs,
"block attention residuals" (softmax mixes over earlier block inputs instead of one residual stream), gated message controllers between the loop passes, and 128 experts
(top 8, sigmoid router with bias, SiTU activation, no shared expert). It was written from llama.cpp's `inkling2` graph and checked against it (below).

**Convert (once).** There is no safetensors release of the abliterated weights, only the IQ4_NL GGUF, so `convert.py` reads GGUF files (`tools/gguf_read.py`, its dequantizers
match the official `gguf` package bit for bit: `python tests/test_gguf_read.py FILE.gguf`):

```
python tools\convert.py --gguf Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf --experts iq4nl --dense iq4nl inkling-2-mini-q4.vklm   # 14.9 GiB, ~1 minute
```

`iq4nl` keeps llama.cpp's IQ4_NL tensors exactly as they are (a new weight type of the engine, same 4.5 bits per weight as q4, a 16-entry value table instead of a linear grid); only the
few tensors that are Q5_1 / Q6_K in the GGUF (six expert down-projections, the output matrix) become q8. `--experts q4 --dense q8` quantizes everything again instead (14.5 GiB) and
`--experts q8` gives 27 GiB; both are measurably less exact (table below). Norms, convolutions, routers and the loop controllers are kept in f32.

**Run.** `bin\vkllm.exe -m inkling-2-mini-q4.vklm` (chat) or `-p "question"`. The chat template is
`<|message_user|><|content_text|>…<|end_message|><|message_model|><|content_text|>`, the answer ends at `<|end_message|>` or `<|content_model_end_sampling|>`. The abliteration disables the
thinking mode, so `effort` has no effect. No pictures, tools or draft model. KV cache: about 196 KB per token for all 48 visits (3.2 GB at the default `context = 16384`).

**Speed** (i9-14900KF, 24 threads, RTX 4060 8 GB; the same GGUF in llama.cpp b13171 on the CPU, measured with `llama-bench` on the same machine):

| | vkllm CPU (`--gpu 0`) | vkllm GPU (default) | llama.cpp CPU |
|---|---|---|---|
| decode (300 tokens after a 1,231-token prompt) | 15.3 tok/s | **17.2 tok/s** | 16.5 tok/s |
| decode (600 tokens, short prompt) | 15.9 tok/s | 17.7 tok/s | – |
| prompt (1,231 tokens) | 52 tok/s | **59 tok/s** (batch 512; 43 at batch 128, 62 at 1,024) | 86 tok/s |

Decode is on par with llama.cpp on the CPU and about 12% faster with the GPU; reading a long prompt is still slower than llama.cpp's CPU.

**GPU path** (`src/gpu_vk.c`, shaders `inkmix`, `inkconv`, `inkvec`, `inkattn`, `inkattn32`; `mm` / `mm4` / `mm_dp4a` / `mm_coop` support IQ4_NL): all 48 layer visits run on the GPU with 32-lane warp subgroup attention (`inkattn32`, `VKLLM_GPU_INKATTN32=0` fallback), decode INT8 `dp4a`, async copy queue (`xp_async`), coalesced `ew op=17/18` MoE prefill gather/scatter-combine, and persistent `/v1/sessions` & `SrvRadix` snapshots (`M9.2`). The dense weights (0.5 GB), the per-visit
KV caches and convolution states (0.8 GB at the default context and batch) and a hot-expert cache (what is left up to 60% of the card, 558 of the 3,072 experts on an RTX 4060, shared by the three passes of the loop) live in
GPU memory. The embedding, the output matrix and the experts that miss the cache stay on the CPU, as in the Qwen4 MoE path (one GPU round trip per layer visit). The dense matrices use the tensor cores (`mm_coop`) from
16 tokens. For prompts with more than 8 tokens all routed experts run on the CPU, which batches them per expert; `VKLLM_INK_POOL_T=n` raises that limit.

**Why it is only ~10% faster.** The 14 GB of experts are 70+% of the work and only about a fifth of them fit in 8 GB, so the CPU still reads the rest from RAM (decode is memory-bound at ~27 GB/s); the GPU takes the dense part, but every
one of the 48 visits costs a GPU round trip (the router's choice has to reach the CPU). The measured cache hit rate is only 11% over 600 tokens: this model's routing is flat, there are no clearly hot experts.
For prompts the GPU's dense part still takes 5.8–8.5 s of the 20 s (the attention and the f32 controller matrices are not tuned); a real prompt speed-up needs the experts of a chunk streamed to the GPU and run on the tensor
cores (about 28 GB over PCIe per chunk, roughly 2 s per chunk regardless of its size), which is not done.

**Checked against llama.cpp** (same GGUF, same token ids; KL over llama.cpp's top-64 next-token log-probabilities, `tests/inkling_compare.py`; the tokenizer gives
identical ids on 16 tricky texts, `tests/inkling_compare_tok.py`; the new kernel has unit tests in `tests/test_kernels.c`):

| prompt | requantized q4 | q8 | **iq4nl (shipped)** |
|---|---|---|---|
| 12 / 17 / 15 / 24 / 34 tokens (5 prompts) | 0.0000–0.024 | 0.0000–0.0038 | **0.0001–0.0018** |
| 1,222 tokens | 0.044 | 0.0098 | 0.0126 |
| 1,966 tokens | 0.195 (top-1 differs) | 0.0184 | **0.0043** |
| "Translate to German…" (24 tokens) | 0.150 | 0.169 | 0.160 |

The top-1 token agrees on every prompt except the requantized q4 at 1,966 tokens. The German prompt stays at 0.16 with any weights, and that is llama.cpp's own instability, not the engine's: the first token of a chat
(`<|message_user|>`) is numerically chaotic in this model (llama.cpp evaluates it differently as a single token than inside a batch: 24% different hidden state), and every later token attends to it. In general the model
amplifies small differences strongly: the same engine with q4 vs q8 weights differs by ~15% in the final hidden state. Error by position shows no step at the 1,024-token window.
**GPU against the CPU and llama.cpp.** `--gpu-check` (58 positions, 24 GPU layers): average difference 0.087, top word the same at 56/58, identical with the expert cache on (preloaded) and off (`--gpu-expert-cache 0`).
KL against llama.cpp (`INK_GPU=-1 python tests/inkling_compare.py bin\vkllm.exe inkling-2-mini-q4.vklm`): the five short prompts 0.00001–0.0034, the German prompt 0.22 (CPU 0.16, same instability), 1,222 tokens 0.0122,
1,220 / 1,964 tokens of plain text 0.0050 / 0.039, 1,966 tokens 0.038 (CPU 0.0043); the top-1 token agrees everywhere. The CPU's 8-bit rounding of the activations is the same one llama.cpp's CPU kernels do, so the CPU
tracks llama.cpp more closely at the last token; the per-token final hidden state of the GPU and of the CPU is equally far from llama.cpp (mean relative error 0.28 for both over 1,966 tokens, no step at position 1,024:
`tests/inkling_compare_hidden.py`, `INK_GPU=-1` selects the GPU). The same two tools were used to bisect CPU against GPU after N visits: `VKLLM_INK_STOP=N` stops after N visits and dumps that layer output (`tests/inkling_bisect.py`).

Debugging aids: `VKLLM_INK_HIDDEN=file` appends the final hidden rows of a `--logits-test` run to a file (`tests/inkling_compare_hidden.py`), `VKLLM_INK_MARGIN=1` prints each token's smallest router margin (CPU), `VKLLM_INK_STOP=n` stops after n visits.

### Local server: request fields, prefix cache, limits

| endpoint | |
|---|---|
| `GET /health` | `{"status":"ok","model":"…","mode":"chat"\|"decide"}` |
| `GET /v1/models` | OpenAI model list with the currently loaded model's name |
| `GET /v1/library` | Discovered local models (`models: [{id, name, path, size_gb, active}]`) plus `capabilities: {vision, asr, tts}` for the Web Studio switcher |
| `POST /v1/models/load` | Live model switch (`{"model":"path","save":true\|false}`): reloads the server onto another `.vklm` or `.gguf` model without restarting, returning updated `capabilities` and optionally saving to `vkllm.ini` |
| `POST /v1/models/convert` | 100% Python-free C11 conversion (`{"src_dir":"...","quant":"q4\|kf4\|q8\|f32","out_name":"...","stream":true}`) of a local Hugging Face safetensors folder or `.gguf` file into `models_dir`, with optional live SSE progress (`stream: true`), exposed in Web Studio's **+ Add** drawer |
| `POST /v1/models/browse`, `POST /v1/models/pull` | Browse and download `.vklm`, `.gguf`, or raw Hugging Face `.safetensors` repos (`{"repo":"Qwen/Qwen3-8B","file":"__safetensors__:q4","stream":true}`) into `models_dir` (auto-converting `.gguf`/`.safetensors` to native pre-transposed `.vklm` and cleaning up staging files) without blocking active chat during network downloads |
| `POST /v1/models/cancel` | Cancel an in-progress `/v1/models/pull` or `/v1/models/convert` job immediately and remove `.part` / temporary staging files |
| `GET /v1/settings`, `POST /v1/settings` | Read or live-update comfort presets (`style`, `thinking`, `length`, `pc_mode`, `system`, `apply_hardware`, `save`) and advanced sampling numbers (`temperature`, `top_p`, `top_k`, `repeat_penalty`, `max_tokens`) |
| `GET /v1/sessions`, `POST /v1/sessions/save\|load\|delete` | List, save, cold-resume (restoring KV/DeltaNet/indexer state + chat history in milliseconds), or delete persistent sessions stored strictly on `C:` (`%LOCALAPPDATA%\vkllm\sessions` or `VKLLM_SESSIONS_DIR`) |
| `POST /v1/chat/prefill` | Non-blocking typing-time speculative prompt prefill (skips immediately when the engine is busy/queued or images are attached; aborts immediately on client disconnect; `VKLLM_SPEC_PREFILL=0` to disable) |
| `POST /v1/chat/completions` | OpenAI chat: `messages` (including base64 `image_url`/`input_image` `data:image/...;base64,...` parts for vision models; remote `http(s)://` URLs are rejected offline), `stream` (SSE), `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `presence_penalty`, `stop`, `seed`, `reasoning_effort` (`none`/`off`/`low`/`medium`/`high`/`xhigh`; the thinking comes as `reasoning_content`), `tools` / `tool_calls`, `stream_options.include_usage`; `usage` has `prompt_tokens_details.cached_tokens` |
| `POST /v1/messages` | Anthropic messages: `system`, `messages` (including `type: "image"` with `source.type: "base64"` for vision models; remote `source.type: "url"` is rejected offline), `max_tokens`, `stream` (the full event sequence), `temperature`, `top_p`, `top_k`, `stop_sequences`, `tools` / `tool_use` / `tool_result`, `thinking`; `usage.cache_read_input_tokens`. `POST /v1/messages/count_tokens` too |
| `POST /v1/audio/transcriptions` | Local speech-to-text (`audio/wav`, `audio/pcm`, or OpenAI `multipart/form-data` `file` + optional `language` query/field), lazily opening an auto-discovered CPU `GigaAM` / `FastConformer` `.vklm` (or `VKLLM_ASR_MODEL`) without touching active LLM VRAM *(Implemented / unverified)* |
| `POST /v1/audio/speech` | Local text-to-speech (`{"input":"..."}` or `{"text":"..."}` -> `audio/wav`), lazily opening an auto-discovered CPU `OmniVoice` `.vklm` (or `VKLLM_TTS_MODEL`) without touching active LLM VRAM *(Implemented / unverified)* |
| `POST /v1/decide` | JEV models: the same JSON as `--decide FILE`, the same answer (byte for byte the same results), without starting the program each time |

The server is part of the same ~1.3 MB executable: plain sockets (Winsock2 on Windows, POSIX elsewhere), no libraries, no extra process, and the model stays loaded between requests.

```
# OpenAI Python SDK
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = c.chat.completions.create(model="qwen3.5-4b", messages=[{"role": "user", "content": "Hello!"}], reasoning_effort="none")
print(r.choices[0].message.content, r.usage.prompt_tokens_details.cached_tokens)

# Claude Code / Anthropic SDKs (a Qwen3.5 / Qwen4 model: tool use works)
set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_AUTH_TOKEN=none
claude

# a JEV decision model (bin\vkllm.exe -m jev-9b-q4.vklm --serve)
curl http://127.0.0.1:8080/v1/decide -d @tests/jev_examples.json
```

**Prefix cache.** The server keeps the tokens the model has read. A request whose conversation continues the last one (the usual chat or agent turn) reads only the new tokens; what the model wrote
is remembered as the model wrote it (with its thinking), so the next request matches it token for token. After the system prompt / tool descriptions the server takes a snapshot of the whole state
(KV caches, DeltaNet and convolution state, on the CPU or the GPU), so a request that edits or retries an earlier turn starts from there instead of from zero; models that are only a KV cache
(MiniCPM5) just cut it. `cached_tokens` and the log line on stderr show what was reused:

```
[#2] POST /v1/chat/completions -> 200 | prompt 842 tok (cached 0) | prefill 345 tok/s | decode 54.4 tok/s (12 tok) | ttft 2.44 s | total 2.66 s
[#3] POST /v1/chat/completions -> 200 | prompt 873 tok (cached 854) | prefill 227 tok/s | decode 49.8 tok/s (12 tok) | ttft 0.09 s | total 0.32 s
```

Measured (Qwen3.5-4B, RTX 4060, 1,377-token system prompt, `tests/test_server.py`): first turn 4.1 s, the second turn 0.21 s with 1,382 tokens reused (CPU only: 7.0 s and 0.28 s).
A `/v1/decide` call of a 43-token state takes ≈ 180 ms on this machine, the same as `--decide` itself (the HTTP part adds nothing measurable; run only one process on the GPU, a second copy of the model makes Windows move VRAM away from the first).

**Limits.** One request at a time (others wait in the queue): one model, one conversation state, built for one user or agent. Text only (pictures in messages are refused with 400). Tools work with Qwen3.5 / Qwen4 models
(the tool-call filter keeps the calls valid); other models answer `tools` with 400. The server listens on 127.0.0.1 by default; on another address it has no authentication unless you set `VKLLM_API_KEY`
(then `Authorization: Bearer KEY` or `x-api-key` is required). The answer settings of `vkllm.ini` are the defaults for what a request leaves out.
Test: `python tests/test_server.py bin\vkllm.exe qwen3.5-4b-heretic.q4pc jev-9b-q4.vklm`.

### Llama-style models and Gemma 4: detailed checks

**Llama-style, the additions** (all against transformers 5.27 / Hugging Face `tokenizers`, CPU and GPU):

- Sliding window: a tiny Mistral with a window (`tests/test_llama.py`, variant `mistral_swa`) 2e-4 of the score spread; the window changes the output by 0.5x the spread, so it is really in use; with the split attention (long context) the GPU with 64 and with 4 rows agree exactly (KL 0).
- `rope_scaling` dynamic and longrope (variants `llama_dyn`, `llama_long`): 2-3e-4; the same models with plain RoPE are off by 6e-3 to 2e-2, so the check can see the difference.
- SentencePiece: tokenizers 241/241 (TinyLlama, Llama-2-7b-chat, Mistral-7B-Instruct-v0.3); chat prompts of the four formats, token for token (`tests/test_llama_chat.py`, tiny models with the real tokenizer and template; Mistral 7B and Llama-2-7B weights themselves were too big to download here); the real TinyLlama-1.1B-Chat: KL 0.00000 with f32, at most 0.0021 with q8, 99-100% same top word, CPU and GPU, and `--serve` (`tests/test_server_llama.py`).
- Tools: MiniCPM5 8 and Llama 3.2 4 conversations, token for token (`tests/test_tools_llama.py`); live with the real MiniCPM5-1B (call parsed, no call text in the answer, answer uses the result, streaming) and Llama-3.2-1B (call parsed and run over `--serve` and the CLI; the 1B model then tends to repeat the call instead of answering, the prompt is the official one).
- Draft model (`tests/test_draft_lm.py`, `tests/test_server_draft.py`): the answers are identical with and without the draft (temperature 0, K = 1 and 4, CPU and GPU, CLI and `--serve` with prefix reuse, a cut-back conversation and streaming); SmolLM2-1.7B q8 with SmolLM2-135M q8 as the draft: 50-100% of the guesses right. Writing speed, K = 4: **CPU 40 -> 46-60 words/s on prose, 88 on repetitive text** (up to 2.2x); **GPU 105 -> 74-101 on prose, 130 on repetitive text** (the draft runs on the CPU and the GPU target is already fast: use `draft_model` for a CPU or a big model that does not fit the GPU; `draft_gpu_layers = -1` puts the draft on the GPU too).
- A bug found on the way: through `--serve` a SmolLM2 answer came back empty (its `<|im_start|>` ... words sit at the start of the vocabulary, the server hid every word above the first one); fixed, `tests/test_server_llama.py --no-think` covers it.
- Leading spaces: the template's words and the message are tokenized together, so a message that starts with spaces tokenizes like the model's own template (tested on MiniCPM5, Llama 3 and SmolLM2, odd spacing included).
- Tokenizer pre-tokenizer rules: byte-level BPE with the Llama-3, MiniCPM5, Qwen or GPT-2 (SmolLM) rules; the converter stops with a message for anything else. Chat templates tested: MiniCPM5-1B (f32, q8, q4 with real weights), Llama-3.2-1B-Instruct (f32, q8), SmolLM2-135M-Instruct (f32, q8); MiniCPM5-2B not downloaded; Llama 3 3B / 3.1-8B / 3.3-70B and SmolLM2 360M / 1.7B use the same code.

**Llama-style, verification** (transformers 5.27, PyTorch CPU, as the reference):

- Tiny random models built with the official code (`tests/test_llama.py`): plain, tied embeddings + attention and MLP biases + Llama-3 scaling (prompt longer than the original window), and YaRN, on the CPU (batches 1 / 7 / 64) and the GPU (all layers, and 2 layers): error 2-3e-4 of the score spread, same top word everywhere. The converter's RoPE tables (llama3, linear, two YaRN settings) match transformers' to 4e-7.
- Real models, next-word scores of a short chat, a multi-turn chat and a plain text (`tests/test_llama_real.py`): MiniCPM5-1B, Llama-3.2-1B-Instruct and SmolLM2-135M-Instruct converted with `--dense f32`: KL 0.00000-0.00001, 100% same top word (99% once), largest score difference 0.003-0.013 of the spread, on the CPU and the GPU. With `--dense q8` (the quantization error): KL 0.0005-0.010, 94-100% same top word.
- Tokenizers against Hugging Face `tokenizers` on 240 texts each (`tests/test_tokenizer.py`): Llama-3.2 241/241, MiniCPM5-1B 240/240, SmolLM2 241/241 identical. Chat prompts against `apply_chat_template`, token for token (`tests/test_llama_chat.py`): one turn with and without a system prompt, all three thinking states, and several turns through the server, for the three template styles.
- `--gpu-check` (tensor cores on): MiniCPM5-1B f16 / q8 / q4 KV cache 0.028 / 0.031 / 0.153, Llama-3.2-1B 0.021.
- `--serve` on the real models (`tests/test_server_llama.py`, GPU with q8 KV cache and CPU): chat, streaming, thinking, prefix-cache reuse on a longer conversation, a conversation edited in the middle (cache cut back), the Anthropic endpoint, `count_tokens`. The existing `tests/test_server.py` (with JEV), `tests/test_jev.py` and the tiny Qwen4 / Qwen3.5 / MiniCPM5-MoE models against transformers show no regression.
- The Qwen4 indexer path (sparse attention) is unchanged by the split attention. A small GPU gains less than a big model does: a 1B model is limited by the ~24 dispatches per step, not by memory, so the CPU is not far behind at a short context. (`tests/test_attn_split.py` compares the split attention with the unsplit kernel: KL 0.000000 on MiniCPM5-1B and on the gated Qwen3.5-4B.)

**Gemma 4, details:**

- What the engine does like transformers (checked op by op): two kinds of layers (sliding window of 512 / 1024 words, and global attention with 512-wide heads and "proportional" RoPE that turns only a quarter of the dimensions), q / k norms and a weight-free norm on the values, **no 1 / sqrt(d) on the attention scores**, four norms per layer plus a per-layer output scalar, GELU (tanh) MLP, embeddings times sqrt(hidden), final logit soft-cap (30), keys = values on the global layers of the 12B and 31B, and the E-models' extras: **per-layer embeddings** (a 262,144-word table of 35 x 256 numbers per word that feeds every layer), the last 20 layers **sharing the key/value cache** of two earlier layers (and a double-wide MLP there). Chat: `<|turn>user\n...<turn|>\n<|turn>model\n`, the system prompt in a `system` turn, `effort = on` adds `<|think|>` and the model writes its thought in a `<|channel>thought` block (gray in the console; `reasoning_content` over `--serve`).
- Bigger models on a PC with a small GPU: the 12B in q4 (6.7 GB) puts 44 of its 48 layers on an 8 GB card with a 4K context; the 31B (60 layers, hidden 5,376) needs about 17 GB as q4 (not tried here). The output table (262,144 words) is always scored on the CPU. E2B converting needs a PC with 16 GB RAM or more (q8 4.9 GB, q4 about 3 GB).
- Not supported: the 26B-A4B (mixture-of-experts layers; the converter says so), pictures / audio, tools / MCP (a request with `tools` gets HTTP 400), GGUF files (`--gguf` is for Inkling-2 only; use the safetensors folder). A draft model (`draft_model`) was not tried with Gemma 4. `kv_type = q8` costs 0.001 KL on E2B, `q4` 0.05: prefer f16 / q8.
- Tiny random models built with the official code (`tests/test_gemma4.py`: E-layout with per-layer embeddings + shared caches + double-wide MLP, and unified layout with keys = values), 45-word prompt over a window of 16, CPU (batches 1 / 7 / 64) and GPU (all layers, and partial offloads that cut through the shared caches): error 2.3-5.8e-4 of the score spread, same top word everywhere. (The reference rounds K and V to f16 like the engine's cache; against a pure float32 reference the same models differ by up to 2.5e-3, because the unscaled attention amplifies f16 rounding.) The two RoPE tables match transformers' to 1.5e-8.
- **Real Gemma 4 E2B** (`tests/test_llama_real.py`: a chat, a 3-round chat, a plain text): with `--dense f32` **KL 0.00000, 100% same top word, CPU and GPU** (largest score difference 0.003-0.014 of the spread). A 1,400-word text, so the 512-word window really cuts (batches of 64 and 512, CPU and GPU, f32 file): KL 0.00000, 100% same top word. With `--dense q8`: GPU KL 0.001-0.009 (97-100% same top word), CPU 0.006-0.028 (the CPU rounds its activations to 8 bits and Gemma's residual stream has a few very large values, so it is the less exact of the two; all answers are right).
- **Real Gemma 4 12B** (`gemma4_unified`: 48 layers, keys = values on the global layers, 8 KV heads of 256 on the sliding ones, 1 of 512 on the global ones; 24 GB download): the q8 file against transformers in bfloat16 (a 21-word chat prompt, so the reference is itself only bf16-exact): **KL 0.006 on the CPU, 0.004 with 28 of 48 layers on the GPU, 25/25 same top word**, both write "Paris" like transformers; the q4 file answers a prompt and a poem correctly. (f32 was not possible: 12B in float32 does not fit this PC's RAM next to the engine.)
- The coding check (`tests/code_sanity.py`, E2B q8 file on the GPU): 6/6 functions run correctly.
- Tokenizer against Hugging Face `tokenizers`: 241/241 texts identical (BPE with byte fallback, no dummy space). Chat prompts against `apply_chat_template`, token for token (`tests/test_llama_chat.py`): one turn with / without a system prompt in all three thinking states, and several turns through the server.
- `--gpu-check` on E2B (q8 file): f16 cache 0.21 (limit 0.56 for Gemma), q8 cache 0.27; `--serve` on the real model (`tests/test_server_llama.py`): chat, streaming, thinking (`reasoning_content`), prefix-cache reuse and cut-back, the Anthropic endpoint.
- Speed table (RTX 4060 8 GB, i9-14900KF, greedy; "long" = a 3.4K-token prompt, writing measured right after it):

| file | | prompt, short / 3.4K tokens (tok/s) | writing, short / after the long prompt (tok/s) |
|---|---|---|---|
| E2B q8 (4.9 GB) | GPU | 560 / **636** | **51** / 37 |
| | CPU | 61 / 130 | 28 / 23 |
| E2B q4 (3 GB) | GPU | 496 / 533 | **53** / 38 |
| | CPU | 84 / 151 | 41 / 34 |
| 12B q4 (6.7 GB) | GPU (36 of 48 layers) | 43 / 71 | **15.8** / 13.2 |
| | CPU | 23 / 39 | 10.4 / 9.0 |

(E2B has 35 layers, each with about 17 small GPU steps, and a 262K-word output table on the CPU; writing is limited by the number of steps, not by memory speed. The 12B does not fit the 8 GB card whole: the 36 layers on the GPU are what leaves room for the desktop, see "GPU"; 8 more layers made it slower, 4-8 words/s, because the driver spilled them into system memory.)

---

## Speed and memory: what to expect

- **Memory:** the file is memory-mapped, not loaded, so Windows keeps in RAM whatever is being used. With Qwen4 and
  default settings, that's ~21 GB of weights (plus ~0.5 GB of working memory); its 11.5 GB Engram table is read from
  the SSD and not cached in RAM by default (`engram_cache = on` reads it through the OS file cache instead, if you have the
  spare RAM; `--auto` decides).
- **Long conversations:** the key/value cache grows with the context (32 KB per token for Qwen3.5-4B, 20 KB for
  Qwen4); `kv_type = auto` stores it in 8 or 4 bits when it would take over 30% of the GPU's memory, see
  [Long conversations](#long-conversations-the-keyvalue-cache-kv_type).
- **Writing speed** (generating an answer) is limited by how fast weights can be read from memory. Qwen4 and the
  35B-A3B models read ~2 GB per token; the dense 4B reads ~4.5 GB per token. A GPU's memory is 5–15 times faster than a
  PC's RAM, which is why putting layers on the GPU speeds up writing.
- **Reading speed** (processing your prompt and pictures) is limited by arithmetic.

Measured on a 4-core cloud VM (Intel Xeon @ 2.3 GHz):
- Qwen3.5-0.8B: ~170 tokens/s reading, 39 tokens/s writing (45 with MTP). A 1-megapixel picture takes ~4.5 s.
- Qwen3.5-4B, 4-bit: 12–13.5 tokens/s writing without MTP, 19–23 with it (the default).
- Qwen4-35B-A3B, extrapolated from full-size layers: ≈ 10–13 tokens/s writing, ≈ 35–40 tokens/s reading.

A desktop with 8+ cores and fast DDR5 should be faster.

---

## Testing

`tests/run_tests.sh` (Linux or WSL) checks:

1. **CPU kernels:** every AVX2 (or NEON) kernel against plain scalar C, and on x86 again with each kind of
   dot-product instructions the CPU has (AVX2, AVX-VNNI, AVX-512 VNNI).
2. **Three tiny models** with exactly the real architectures (Qwen4 with DeltaNet, gated attention + QSA indexer,
   hyper-connections, MoE and Engram; dense Qwen3.5; MoE Qwen3.5) are built with random weights by the **official
   `transformers` code**. The engine's scores must match the reference at every position, for the main model and for
   the draft layer, whether the prompt is processed in one batch, one token at a time, or in odd-sized chunks. The
   result is an error of 0.03–0.1% of the score spread, with the same top token at 45/45 positions.
3. **Faster writing:** the answer with the draft layer on (1 and 3 guesses, with copy-ahead, and with the draft
   layer limited to the most common words) must be identical to the answer without it. A model converted without
   its draft layer, with `--mtp-from` the original, must give identical results.
   **Two-step word scoring** must give exactly the same scores for its candidates and the same answers.
   **DFlash draft:** tiny random DFlash and DFlash2 drafts are built (`tests/make_tiny_draft.py`); the scores
   of one draft block must match a torch reference of the draft (`tests/ref_dflash.py`), and the greedy answer
   with the draft (blocks 4 and 8, copy-ahead taking over on long matches, the draft in GPU memory) must be
   identical to the answer without it, for Qwen3.5 and Qwen4. `tests/test_dflash_gpu.py` compares the draft's
   block scores with the draft in GPU memory (the model on the CPU and on the GPU) against the CPU run.
   **Input skipping:** the same inputs are zeroed in the official code, and the engine must be much closer to that
   than skipping moves the scores (the engine is off by 0.01 x the score spread where skipping moves them by 0.3).
4. **GPU:** the same model checks with all layers on the GPU and with only some of them, plus GPU + draft layer
   against the CPU. This runs only when a Vulkan device is found.
   **Output head on the GPU:** with `--seed 7`, six sampling settings (temperature, `top_k` up to 64, `top_p`,
   presence penalty, with and without 3 MTP guesses) must give the same answer with the head on the GPU as with
   `--gpu-head 0`, with the draw on the GPU as with `--gpu-sample 0`, and with replayed steps as with `--gpu-replay 0`
   (also over more than 512 positions, where the attention split changes).
   **Control vectors:** random directions (one or two per layer) removed or added in the official `transformers`
   code with hooks on each layer, against vkllm with the same file, on the CPU and the GPU, for all four model
   families (also checks the file writer and reader of `tools/make_cvec.py`).
5. **Tokenizer:** the C tokenizer against Hugging Face `tokenizers` on 242 texts.
   **MiniCPM5:** a tiny random MiniCPM5 built with the official `transformers` code must give the same scores
   (error 0.014% of the score spread, same top token 45/45), its tokenizer must match on 240 texts, and the first
   prompt must be token for token what its official chat template writes (with and without a system prompt,
   thinking on and off).
   **Tools:** a test MCP server (`tests/fake_mcp.c`: tools listed over two pages, a stray non-JSON line, a
   notification and a ping before each answer, a slow tool, a long answer, a failing tool) and command tools:
   loading, the call filter (every kind of value, required parameters, wrong names), reading calls, running them,
   time-outs and restarts, cutting long answers. And the whole prompt vkllm writes for a chat with tools, and for
   tool answers, must be token for token what Qwen3.5's own chat template gives (rendered with `jinja2`, tokenized
   with Hugging Face `tokenizers`), including descriptions with quotes, backslashes, new lines and non-English text.
   For Qwen4 the same conversations are checked token for token against Qwen4's own encoder (`encoding_qwen4.py`
   from the model repo).
6. With `ARM=1`: the ARM64 build, run under the `qemu` emulator, on the kernel tests and the three models.
7. With `VISION_HF=folder`: the picture encoder against the official one, both on the same preprocessed patches and
   from the image file. The result is a cosine similarity of 1.00000 (max error 5e-4).

All of these pass.

**Verified on real hardware (Windows 11, Intel i9-14900KF + 64 GB DDR5 + NVIDIA RTX 4060 8 GB, native UCRT GCC build):**
- **Vulkan GPU & Tensor Core prefill (`VK_KHR_cooperative_matrix`):** `--gpu-check` passes on real NVIDIA hardware across Qwen3.5-0.8B, Qwen3.5-4B (505–526 tok/s prefill, 60–67 tok/s decode), Qwen4-35B-A3B (`q4`, `q3`, `iq2_mix` with hot-expert VRAM cache, 34 tok/s greedy / 27–30 tok/s chat decode, 96–99 tok/s prefill), MiniCPM5-15B-A2.5B (36–42 tok/s decode, 180–212 tok/s prefill), Inkling-2-Mini (26B looped MoE, 17.2 tok/s decode, top-1 match vs llama.cpp), and JEV-9B (`--decide`, 19/19 top-1 match vs PyTorch reference, ~122–180 ms/decision).
- **Speculative decoding, LoRA, & Local Server:** MTP, DFlash2, `--lora` merging (`convert.py` / `requant.py`), and `--serve` (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/decide`, CPU + GPU prefix caching and snapshots via `tests/test_server.py`) are verified end to end on Windows.
- **Llama-style models (`LlamaForCausalLM`):** MiniCPM5-1B, Llama-3.2-1B-Instruct and SmolLM2-135M-Instruct against transformers (f32: KL <= 0.00001; q8: KL <= 0.010), tokenizers and chat templates identical to Hugging Face's, `--gpu-check` and `--serve` pass; see [above](#llama-style-models-llamaforcausallm). Not run with real weights: MiniCPM5-2B, the larger Llama 3 sizes, SmolLM2-360M / 1.7B (same code, other sizes).
- **Key/value cache formats (`kv_type`):** `--gpu-check` passes for f16 / q8 / q4 on Qwen3.5-4B and Qwen4-35B-A3B (and on MiniCPM5: 0.102 / 0.109 / 0.286, where q4 needs the 2.5 times higher limit explained above); `tests/test_server.py --kv-type q8` (chat, prefix cache, Anthropic, JEV) passes; `tests/test_kv_quality.py` measures the KL against f16 and `tests/bench_kv.py` the memory and speed at 64K / 128K; the CPU row functions are in `tests/test_kernels.c`. The Linux / macOS build of the new code was reviewed by hand, not compiled here.
- **Linux / macOS CI builds:** Verified via GitHub Actions (`release.yml`) on Linux x64, Linux ARM64, macOS ARM64 (CPU), and native Windows x64 (MSYS2 UCRT64 GCC).

**Not yet verified:**
- **Non-NVIDIA GPUs:** AMD, Intel Arc, and Qualcomm Adreno Vulkan drivers have not yet been benchmarked or verified on real hardware (only NVIDIA RTX 4060 and Mesa `llvmpipe` have been tested). If output looks wrong on an AMD/Intel/Adreno GPU, run `--gpu-check` or fall back to `gpu_layers = 0` and report an issue.
- **ARM64 Windows (`vkllm-arm64.exe`):** Tested in an emulator, not yet rebuilt or benchmarked on a real Snapdragon laptop.
- **Windows MCP/command tool execution:** Tested on Linux with real MCP servers; Windows tool-spawning pipes are compiled and included, with broader real-world Windows MCP testing ongoing.

## Files

```
vkllm.ini             settings (model, thinking, MTP, GPU, pictures, ...)
src/main.c              command line, config file, chat loop, sampling, speculative decoding
src/model.c             the forward pass (Engram, hyper-connections, DeltaNet, attention + indexer, MoE, MTP)
src/model_inkling2.inc  Inkling-2-Mini looped MoE forward pass
src/server.c, .h        local HTTP/SSE server for OpenAI, Anthropic, and /v1/decide with prefix caching
src/auto.c, .h          --auto: hardware tiers -> settings;  src/pull.c, .h  --pull: download a model with hf or curl
src/vision.c            the picture encoder (resizing, vision transformer)
src/kernels*.c          CPU math: shared code, AVX2 / VNNI (x86-64, kernels_x86_dot.h), NEON (ARM64)
src/gpu_vk.c            the Vulkan GPU backend; src/shaders/ holds the GPU programs (compiled into src/gpu_shaders.h)
src/tokenizer.c         byte-level BPE tokenizer with a hand-written pre-tokenizer (no regex library)
src/platform.c          Windows (and Linux) services: memory mapping, unbuffered reads, thread pool, console,
                        starting tool programs
src/tools.c             tools: the MCP client, command tools, the call filter, reading and running calls
src/third_party/        stb_image (picture decoding), cJSON (JSON), the Vulkan headers
tools/convert.py        Hugging Face weights -> .vklm file
tools/gguf_read.py      GGUF reader & dequantizer used by convert.py --gguf
tools/requant.py        change the precision of an existing .vklm file (e.g. 8-bit -> 4-bit)
tools/tooleval.py       how often a model calls the test tools right (12 small tasks)
tools.example.json      an example tools file (memory, search, documents)
tests/                  test suite (see above); test_server.py, test_kv_quality.py, bench_kv.py for the server and the kv_type formats;
                        test_llama*.py, test_server_llama.py, test_attn_split.py for the Llama-style models
bin/                    prebuilt Windows programs (x64 and ARM64)
SUPPORTED_MODELS.md     up-to-date model support matrix
docs/SETTINGS.md        every setting, command-line option and environment variable
```

---

## v1.8.0 Tools & Memory Options

- **Theoretical ceilings (`tools/ceiling.py`):** Reads a `.vklm` header without loading weights and prints single-stream decode, MoE-offload, and prefill ceilings with their formulas:
  `python tools\ceiling.py model.vklm --bw 32 --tflops 15 --ctx 4096 16384`
- **Zero-GPU X-Ray (`tools/xray.py`) & 16-format GGUF (`tools/gguf_read.py`):** Inspect `.vklm` or `.gguf` tensor shapes/types/footprint, or diff quantization drift against a BF16/Q8 reference without a GPU.
- **CPU `repack`, in-place `.vklm` native `WT_RP_*` upgrade & huge pages:** `repack = on` pre-interleaves dense `Q4`/`KF4`/`Q8` weights into contiguous 4-row cells (`dot_rows4` streams one sequential pointer per core). With `repack_cache = on`, writable `.vklm` files upgrade in place to native `WT_RP_*` tensors with zero extra files created on the model drive; crash-recovery journals and read-only fallback caches stay strictly on `C:` (`%LOCALAPPDATA%\vkllm\cache` or `VKLLM_CACHE_DIR`).
- **PocketKV (`kv_sparse_pages`, `kv_ssd`):** `kv_sparse_pages = N` attends to sink + recent window + top-N Quest pages at decode; `kv_ssd = DIR` spills cold KV pages to a temp SSD file via async `OVERLAPPED` / `pread`.
