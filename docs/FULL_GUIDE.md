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
- with a graphics card: set `gpu_layers = -1`, then run `bin\vkllm.exe --gpu-check` once.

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
draft_model =             ; a DFlash draft file (convert.py --draft-model); replaces the draft layer
dflash_block = 0          ; words a DFlash block checks at once (2-16; 0 = 4, a good CPU default)
copy_ahead = on           ; when the answer repeats earlier text, guess ahead by copying it
fast_scores = on          ; two-step word scoring (same answers, less to read per word)
skip_inputs = 0           ; skip near-zero inputs while writing (0 = off, 0.4-0.5; needs requant.py --columns)
gpu_layers = 0            ; 0 = CPU only, -1 = as many layers on the GPU as fit, or a number
vision = on               ; allow pictures
image_max_pixels = 1048576; bigger pictures are scaled down to this
temperature = 1.0         ; 0 = always the most likely word
context = 16384           ; longest conversation (tokens)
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
  draft layer agrees on the first word, so it doesn't waste checks.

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
replaces the built-in draft layer (`mtp`); copy-ahead still works. The draft itself runs on the CPU, but the big
model it speaks for can run on the GPU (`gpu_layers`): the GPU hands the hidden states the draft reads back to the
CPU, and undoes wrong guesses in its own memory.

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

### ARM laptops (Snapdragon)

`bin\vkllm-arm64.exe` is a native ARM64 program. It uses the ARM's NEON and dot-product instructions (the ARM
equivalents of AVX2), so it doesn't go through Windows' x64 emulation. The Adreno GPU can be used through Vulkan,
just like on other PCs. The NPU isn't used: Windows only allows it through vendor runtimes.

---

## Speed and memory: what to expect

- **Memory:** the file is memory-mapped, not loaded, so Windows keeps in RAM whatever is being used. With Qwen4 and
  default settings, that's ~21 GB of weights (plus ~0.5 GB of working memory); its 11.5 GB Engram table is read from
  the SSD and never cached in RAM.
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
   with the draft (blocks 4 and 8) must be identical to the answer without it, for Qwen3.5 and Qwen4.
   **Input skipping:** the same inputs are zeroed in the official code, and the engine must be much closer to that
   than skipping moves the scores (the engine is off by 0.01 x the score spread where skipping moves them by 0.3).
4. **GPU:** the same model checks with all layers on the GPU and with only some of them, plus GPU + draft layer
   against the CPU. This runs only when a Vulkan device is found.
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

All of these pass. Also checked by hand: the real Qwen3.5-0.8B gives the same answers with and without MTP and
with and without the GPU, and with a picture it gives the same answer word for word as the official `transformers`
code.

**Not verified:**
- The GPU code was tested only with Mesa's *software* Vulkan driver (llvmpipe), because the build machine has no
  graphics card. The results were correct, but speed on real NVIDIA/AMD/Intel/Adreno cards hasn't been measured, and a
  driver bug on a particular card can't be ruled out. If the output looks wrong with the GPU on, try `gpu_layers = 0`
  and please report it.
- The ARM64 code was tested in an emulator, not on a real Snapdragon laptop, so its speed is unknown.
- The Windows `.exe` files are cross-compiled on Linux (MinGW-w64 for x64, zig/clang for ARM64) from the same tested
  source, but weren't run on real Windows.
- Tools were run on Linux with the real Qwen3.5-4B (several calls in one answer, the real OmlMemory MCP server,
  the start-up cache). The Windows process code (starting tool programs, pipes, stopping them) is compiled but
  wasn't run on real Windows.
- The big models (27B, 35B, Qwen4) weren't downloaded and run end to end. The architectures are covered by the tiny
  models, and the real 0.8B was run in full.

## Files

```
vkllm.ini         settings (model, thinking, MTP, GPU, pictures, ...)
src/main.c          command line, config file, chat loop, sampling, speculative decoding
src/model.c         the forward pass (Engram, hyper-connections, DeltaNet, attention + indexer, MoE, MTP)
src/vision.c        the picture encoder (resizing, vision transformer)
src/kernels*.c      CPU math: shared code, AVX2 / VNNI (x86-64, kernels_x86_dot.h), NEON (ARM64)
src/gpu_vk.c        the Vulkan GPU backend; src/shaders/ holds the GPU programs (compiled into src/gpu_shaders.h)
src/tokenizer.c     byte-level BPE tokenizer with a hand-written pre-tokenizer (no regex library)
src/platform.c      Windows (and Linux) services: memory mapping, unbuffered reads, thread pool, console,
                    starting tool programs
src/tools.c         tools: the MCP client, command tools, the call filter, reading and running calls
src/third_party/    stb_image (picture decoding), cJSON (JSON), the Vulkan headers
tools/convert.py    Hugging Face weights -> .vklm file
tools/requant.py    change the precision of an existing .vklm file (e.g. 8-bit -> 4-bit)
tools/tooleval.py   how often a model calls the test tools right (12 small tasks)
tools.example.json  an example tools file (memory, search, documents)
tests/              test suite (see above)
bin/                prebuilt Windows programs (x64 and ARM64)
SPEED_PLAN.md       speed measurements and ideas;  TOOLS_PLAN.md  tool use: what's done, what's next
```
