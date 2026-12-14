> The complete user guide (the short README is [../README.md](../README.md)). Everything below is the long-form text: tools / MCP, control vectors, DFlash, input skipping, testing notes.

# vkllm

An LLM engine written from scratch in C for the newest Qwen models on a **Windows PC**:
**Qwen4-35B-A3B** (with its 20-billion-parameter **Engram** n-gram table), plus the smaller **Qwen3.5 / Qwen3.6**
models from 0.8B up to 35B-A3B, so you can pick one that's comfortable for your computer.

There's no llama.cpp, no PyTorch, no ONNX: about 8,400 lines of hand-written C and GPU shaders that talk to Windows
directly (memory-mapped files, unbuffered SSD reads, Win32 threads, Vulkan). It does things a general engine
doesn't:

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
For a plain-language explanation of how everything works, read **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)**.
Tools (MCP servers and command-line programs) are in, for the Qwen3.5 / Qwen3.6 / Qwen4 models; see
[Tools](#tools-let-the-model-use-programs). What's done and what's next is in **[TOOLS_PLAN.md](TOOLS_PLAN.md)**.

---

## The short version: how to use everything

**Set up once** (details in [Quick start](#quick-start-windows)):

1. Install Python, then in Command Prompt: `pip install numpy huggingface_hub`
2. Make a model file. Qwen3.5-4B in 4-bit is the best balance for most PCs:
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
| get the best settings for my PC | `bin\vkllm.exe --auto` (prints them), `--auto-write` (puts them in `vkllm.ini`) |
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
| Inkling-2-Mini (looped MoE, 26B) | GGUF only: `OBLITERATUS/Inkling-2-Mini-OBLITERATED` | 15 GB | 32 GB | CPU, or the Vulkan GPU for the dense part (about 10% faster than the CPU alone, the experts mostly stay on the CPU); no pictures, tools or thinking mode; see the README section "Inkling-2-Mini" |
| **MiniCPM5 1B / 2B** (Llama-style) | `openbmb/MiniCPM5-1B`, `openbmb/MiniCPM5-2B` | ~1.2 GB (1B, 8-bit) / ~0.6 GB (4-bit) | 4 GB | tiny and quick: ~140-150 words/s on a GPU, ~80-115 on a fast CPU; has a thinking switch; no tools yet |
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
prompt 180-212 tok/s against 140-163 (the CPU still computes most experts while the prompt is read, see README).

What it doesn't have (yet): pictures, the draft layer (so `mtp` does nothing) and tools (its tool-call format is
different from Qwen's). Thinking works as with Qwen3.5 (`effort = off` turns it
off).

Only the models in this table can be converted: Qwen3.5, Qwen3.6, Qwen4 and MiniCPM5 (and modified copies of
them). The engine has code for their exact structure, so another model of a similar size (Llama, Mistral, Gemma,
Nanbeige, ...) cannot be made into a `.vklm` file. `convert.py` reads the model's
config first and says so before it downloads the weights.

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

## Quick start (Windows)

### 1. Get the program

**Easiest:** use a ready-made program from the `bin` folder:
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
| `--auto` / `--auto-write [FILE]` | set the speed settings for this PC and the model / write them into `vkllm.ini` and exit |
| `--pull REPO[:FILE]` | download a Hugging Face repo of `.vklm` models (once) and load it; `--pull-only`, `--pull-dry`, `--pull-dir DIR` |
| `--serve [HOST:PORT]` | start the local OpenAI / Anthropic / decision server |

Converter options (precision vs. size):

| Option | What it controls | Choices | Default |
|---|---|---|---|
| `--experts` | the experts in MoE models (most of the model) | `q4`, `q8`, `f32` | `q4` |
| `--engram` | Qwen4's 20B n-gram table (stays on the SSD) | `q4` (11.5 GB), `q8` (21.8 GB), `f32` | `q4` |
| `--dense` | everything else (in dense models: nearly all weights) | `q8`, `q4`, `f32` | `q8` |
| `--vision` | the picture encoder | `f16`, `q8`, `f32` | `f16` |
| `--no-vision`, `--no-mtp` | leave out the picture encoder / draft layer (smaller file) | | |

To change the precision of a model file you already have, use `tools\requant.py` (see "Making it faster").

With plenty of RAM, `--experts q8` gives more accurate output for MoE models: per-weight error falls from about 9% to
0.6%. For a dense model that's too big, `--dense q4` almost halves the file at some loss of quality.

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
   For MoE models use `--experts q4`; the default conversion already does that.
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
`--profile` shows where the time goes. Ideas for going further, with measurements, are in
[SPEED_PLAN.md](SPEED_PLAN.md).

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

- Qwen3.5 / Qwen3.6 only; Qwen4 models chat without tools.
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
per step are copied in after each step, the least used ones are replaced). Automatic stops at 60% of the card's memory, because on an 8 GB card that is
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

**v1.7.0** measured the whole 2K prompt again: the biggest serial cost was not the expert copies (they already overlap
the CPU experts) but the CPU reading the router results back from uncached memory (~2.5 s per 2K prompt on Qwen4-35B).
That memory is now host-cached on graphics cards, and the CPU lays out the experts the previous chunk streamed while the
GPU runs up to the router. Same answers; Qwen4-35B 2K prompt 176 → 420 tok/s together with the new prompt kernels
(README, "v1.7.0 on the same PC"), MiniCPM5-15B grouped prefill off → on 231 → 635 tok/s.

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

**Limits.** No pictures or audio; no tools (MCP: a `--serve` request with `tools` gets HTTP 400, Gemma's tool format is not written); no GGUF (`--gguf` is for Inkling-2); no draft model tried. The sliding layers keep all positions in the cache (a long context takes the memory of a full cache; the 12B at 16K words needs 5.4 GB for f16, so prefer `kv_type = q8`).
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

**`--auto`** looks at the PC (the CPU and its instruction sets, RAM, the graphics card, its memory and how much of it
the OS lets the program use) and sets `gpu_layers`, `gpu_experts`, `gpu_expert_cache`, `preload`, `engram_cache`, `mtp` and
`draft_model` to suit it and the model file. Settings you give yourself (in `vkllm.ini` or on the command line) always
win. Without a model it prints what it found and exits; with a model (`-m`, `--pull` or `model =`) it applies the
settings and runs. `--auto-write [FILE]` writes the same settings into `vkllm.ini` (or FILE) instead, replacing existing
`key = value` lines and keeping everything else.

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
| built-in GPU (shares the RAM) | 16 / 32 / 40+ GB | without matrix units `gpu_layers = 0` (a guess, not measured: same RAM bandwidth as the CPU, and its weight copy would take shared RAM); with them `gpu_layers = -1` for prompts but `gpu_experts = 0` and `gpu_expert_cache = 0` (a cache in shared memory is the same RAM twice); `preload` and `engram_cache` by the RAM plan |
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
`--auto --dry-run`). `VKLLM_AUTO_HW="ram=40,free=30,gpu=none|integrated|discrete,vram=8,cores=8,threads=16,coop=0|1"`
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
`--host ADDR`) that speaks the **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Anthropic** (`/v1/messages`) APIs,
and the JEV decision API (`/v1/decide`) for decision models. It is part of the same executable (plain sockets, no
libraries) and the model stays loaded between requests. It serves one request at a time. The server remembers the
conversation it just processed (on the CPU and on the GPU, in whatever `kv_type` is in use), so a follow-up that starts
with the same text only processes the new part (`usage.prompt_tokens_details.cached_tokens`,
`usage.cache_read_input_tokens`). With `kv_type = auto` a long `context` makes that memory cheaper as well. Examples:

```
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":true}"

set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_AUTH_TOKEN=none
claude
```

The README has the full list of supported request fields.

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
SPEED_PLAN.md           speed measurements and ideas;  TOOLS_PLAN.md  tool use: what's done, what's next
```
