# vkllm

A small, dependency-free inference engine for **Qwen4-35B-A3B**, Qwen3.5 / 3.6, MiniCPM5, Llama-style models (`LlamaForCausalLM`: MiniCPM5-1B / 2B, Llama 3.x, SmolLM2, Mistral, TinyLlama) and **Gemma 4** (E2B / E4B / 12B / 31B, text) on ordinary PCs: C11 plus a Vulkan
compute backend, one ~1 MB program (`bin\vkllm.exe`), no Python at run time, no llama.cpp / PyTorch / ONNX. It memory-maps a
`.vklm` model file, runs on the CPU (AVX2 / AVX-VNNI, ARM64 NEON) and, if there is a Vulkan 1.2 driver, on the GPU too.

- **Sparse MoE on a small GPU.** The GPU runs the dense part of *every* layer (attention / DeltaNet, router, shared expert). The
  routed experts are split: a **hot-expert VRAM cache** keeps the most used ones of all layers on the GPU, the CPU runs the rest at the same time.
- **Fast writing, same answers.** MTP (the model's own draft layer) and **DFlash2** (a separate block draft, on the CPU or in GPU memory) guess several words per step, and copy-ahead copies repeated text up to 16 words at a time; wrong guesses are undone.
- **Smaller experts.** Q4, asymmetric **Q3** and **`iq2_mix`** (Q2 gate/up + Q3 down), made from a Q4 file with an activation-weighted calibration (`tools/requant.py --imatrix`).
- **Qwen4's 11 GB Engram table is read straight from the SSD**, not held in RAM.
- Also: control vectors (steer / "uncensor" without a new file), pictures (vision encoder), MCP tools.

## Benchmarks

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
| Gemma 4 E2B (8-bit / 4-bit) | 4.9 / 3 GB | none: **51 / 53 tok/s** on the GPU at a short context, 37 / 38 at 3.4K tokens (CPU alone 28 / 41 and 23 / 34) | – | 2.1 GB + KV cache (8-bit) | prompt 3.4K tokens: 636 / 533 tok/s on the GPU (CPU 130 / 151); real weights match transformers (KL 0.00000 with f32); see [Gemma 4](#gemma-4-text-gemma4forconditionalgeneration--gemma4forcausallm--gemma4_unified) |
| Gemma 4 12B (4-bit) | 6.7 GB | none: **15.8 tok/s** with 36 of 48 layers on the GPU (CPU alone 10.4), 13.2 after a 3.4K prompt (CPU 9.0) | – | 5.7 GB + KV cache | prompt 3.4K tokens: 71 tok/s (CPU 39); real weights checked against transformers (KL 0.004-0.006 vs bfloat16) |
| MiniCPM5-15B-A2.5B (Q4 experts, 8-bit dense) | 9.2 GB | none (the model has no draft layer): **36–42 tok/s** (CPU alone 34–36) | – | 5.0 GB (1.5 dense + 3.5 cache) | expert cache hit rate 58% after the first answer, 67–71% later; prompt 180–212 tok/s (CPU 140–163) |

**Prompt processing** uses the GPU's tensor cores (`VK_KHR_cooperative_matrix`, fp16 x fp16 -> fp32) for 16 or more tokens at a time on GPUs that
have them (NVIDIA RTX; AMD RDNA 3/4 and Intel Arc should work but are untested), and the older shader otherwise. Measured on the RTX 4060: Qwen3.5-4B,
260-token prompt **181 -> 505 tok/s** (31-token prompt 147 -> 398); Qwen4-35B-A3B Q4, 260-token prompt 86 -> 96–99 tok/s (the GPU part of prefill
dropped from 1,045 to 684 ms, but the experts running on the CPU still take ~1,450 ms). Decoding is unchanged (it uses 1–8 tokens at a time).
v1.7.0 reads prompts 2.4–5.4x faster than v1.6.0 (new prompt kernels and a faster MoE readback): see [the v1.7.0 table](#moe-prompts-and-gpu-memory-moe_prefill_gpu-prompt_refill-kv_initial).

The cache hit rate is 48–55% for all three Qwen4 files. The smaller experts hold more slots but did **not** make decoding faster
here: the CPU kernels spend their time unpacking 3- and 2-bit weights, not waiting for RAM. Quality of q3 / iq2_mix: same 5/6 on a
small coding check as Q4 (`tests/code_sanity.py`), KL 0.095 / 0.208 against Q4 on held-out text (`tests/eval_quant.py`).
Expectation, not measured: a PC with 4 GB VRAM, 32 GB RAM and an NVMe SSD should run Qwen4-35B-A3B with `gpu_layers = -1`,
`gpu_experts = 0`, `gpu_expert_cache = 0` and `engram_cache = off` (the dense part is ~3 GB).

## Quick start (Windows)

1. **Program.** Use the ready-made `bin\vkllm.exe` (x64) or `bin\vkllm-arm64.exe` (Snapdragon), or build it: `build.bat`
   (Visual Studio "Native Tools Command Prompt", or MinGW-w64 UCRT GCC: WinLibs / MSYS2 / w64devkit).
   > **Build `bin\vkllm.exe` natively on Windows** (UCRT GCC or Visual Studio). A Linux cross-build with `GCC 13-win32` (`msvcrt.dll`)
   > runs the CPU layers about 2x slower.
2. **Model (once).** The quickest way: `bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM --auto` downloads a ready-made model from Hugging Face and runs it with settings that suit this PC
   (see [Autopilot and one-command download](#autopilot---auto-and-one-command-download---pull)). To convert a model yourself, install Python 3.10+ and then:
   ```
   pip install numpy huggingface_hub
   python tools\convert.py --download Qwen/Qwen4-35B-A3B qwen4-35b.vklm          # ~33 GB; other models: see docs\FULL_GUIDE.md
   ```
   Optional, smaller experts (Q4 file in, new file out; 15 minutes):
   ```
   bin\vkllm.exe -m qwen4-35b.vklm --imatrix-out qwen4.imat --imatrix-file some-code-and-prose.txt   # 3 minutes, CPU
   python tools\requant.py qwen4-35b.vklm qwen4-35b-iq2mix.vklm --experts iq2_mix --imatrix qwen4.imat   # or q3
   ```
   `--dense q4` shrinks a model that was converted with 8-bit dense weights.
   **LoRA adapters** (PEFT-style `.safetensors` with `lora_A` / `lora_B`, e.g. a fine-tune of the attention / DeltaNet / shared-expert layers) are merged with `--lora`, `W + alpha/r * B A`:
   ```
   python tools\requant.py qwen4-35b-q8dense.vklm qwen4-tuned-q4.vklm --lora adapter_bf16.safetensors --lora-alpha 32 --dense q4   # 2.5 minutes, only the matched tensors are re-encoded
   python tools\convert.py --hf-dir C:\models\Qwen4-35B-A3B --lora adapter_bf16.safetensors --lora-alpha 32 qwen4-tuned.vklm      # or merge while converting the BF16 weights (--download works too)
   ```
   `--lora-alpha` defaults to `adapter_config.json` next to the file, else the file's metadata, else `r`; `--lora` can be repeated; unmatched adapter modules stop the run unless `--lora-allow-unmatched` is given.
   Merge into an 8-bit file (or the BF16 weights) and let `--dense q4` round once: merging into a 4-bit file rounds the matched weights twice. Routed experts are not touched. Draft models: `python tools\convert.py qwen4-35b.dflash2 --draft-model <repo>`.
3. **Settings.** Copy `vkllm-example.ini` to `vkllm.ini` and set `model = qwen4-35b.vklm` (or pass `-m FILE`). `vkllm.ini` is not tracked by git.
4. **Run.** `bin\vkllm.exe` (chat), `bin\vkllm.exe -p "question"` (one answer). With a GPU run `bin\vkllm.exe --gpu-check` once:
   it runs a test text on the CPU and the GPU and says whether they agree.

**Coming from qwen4pc?** The project was renamed (`qwen4pc.exe` -> `vkllm.exe`, `.q4pc` -> `.vklm`). Nothing has to be converted again:
existing `.q4pc` files load as they are (`convert.py` and `requant.py` now write the new `VKLLM001` header and read both), a `qwen4pc.ini` is
used when there is no `vkllm.ini`, `QWEN4PC_*` environment variables still work next to `VKLLM_*`, and a tools file may keep its `"qwen4pc"` key.
`bin\vkllm-arm64.exe` is the previous ARM64 build under its new name (there is no ARM64 compiler here to rebuild it); it still reads `qwen4pc.ini`
and `QWEN4PC_*`.

## Quick start (Linux)

```
make            # CPU + Vulkan (the Vulkan driver is loaded at run time; x86-64 AVX2 or ARM64 NEON)
make GPU=0      # CPU only
./vkllm -m qwen4-35b.vklm
```
Needs gcc and `libdl`; `python3 tools/build_shaders.py` (glslangValidator) only after editing `src/shaders`. Model conversion is the same as above.

## macOS (CPU only, untested)

`make GPU=0` (the Makefile also does this by itself on macOS) should build the CPU version for Apple Silicon (NEON) or Intel (AVX2).
There is no Metal backend, and I have not been able to build or run it on a Mac.

## Autopilot (`--auto`) and one-command download (`--pull`)

**`--auto`** looks at the PC (CPU and its instruction sets, RAM, GPU and its VRAM / what the OS lets the program use, tensor cores) and sets `gpu_layers`, `gpu_experts`, `gpu_expert_cache`, `preload`, `engram_cache`, `mtp`, `draft_model` to suit it and the model file.
Settings you give yourself (in `vkllm.ini` or on the command line) always win. Without a model it prints what this PC has, the settings and the models that suit it, and exits:

```
> bin\vkllm.exe --auto
This PC:
  CPU   Intel(R) Core(TM) i9-14900KF, 24 cores / 32 threads, AVX2 + AVX-VNNI
  RAM   63.8 GB (52.0 GB free)
  GPU   NVIDIA GeForce RTX 4060, 7.8 GB VRAM (7.0 GB usable now), tensor cores
Settings for 8-12 GB VRAM:
  gpu_layers = -1  gpu_experts = -1  gpu_expert_cache = -1  mtp = on  preload = on  engram_cache = on  draft_model = (none)
Models for this PC:
  1. Qwen4-35B-A3B Q4 (33 GB)  --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q4.vklm  (hot-expert cache, Engram in RAM)
  2. Qwen3.5-4B Q4 (3.1 GB)    --pull Topurrra/Qwen3.5-4B-VKLM  (fastest; fits the GPU entirely)
```

With a model (`-m FILE`, `--pull`, or `model =` in the ini) `--auto` applies the settings and runs; it reads the model's size, experts and Engram table from the file header, so the advice is for that file
(a dense model gets no expert settings; `gpu_experts = 99` only when the experts really fit in VRAM; `preload` only when the file fits in the free RAM). **`--auto-write [FILE]`** writes the same settings into `vkllm.ini`
(or FILE) instead, replacing existing `key = value` lines and keeping everything else, and exits. The rules:

| GPU memory | RAM | recommended |
|---|---|---|
| no GPU | any | `gpu_layers = 0`, Qwen3.5-4B; `preload` by the model's size |
| built-in GPU (shares the RAM) | 16 / 32 / 40+ GB | without matrix units `gpu_layers = 0` (a guess: same RAM bandwidth as the CPU, and its weight copy takes shared RAM); with them `gpu_layers = -1` for prompts, but `gpu_experts = 0` and `gpu_expert_cache = 0` (a cache in shared memory is the same RAM twice). `preload` and `engram_cache` by the RAM plan below |
| under 6 GB (e.g. 4 GB) | 16 GB / 32 GB+ | `gpu_layers = -1`, `gpu_experts = 0`, `engram_cache = off`, `mtp = on`, `preload` off / on; Qwen3.5-4B, or Qwen4-35B with `gpu_experts = 0` (32 GB+ RAM) |
| 8–12 GB | 32–64 GB | `gpu_layers = -1`, `gpu_expert_cache = -1`, `mtp = on`, `preload = on`, `engram_cache = on` with 60 GB+ RAM else off, no draft model; Qwen4-35B Q4 |
| 16 GB | any | Qwen4-35B-A3B **IQ2mix** (all experts in VRAM, `gpu_experts = 99`) + DFlash2, or Q4 with the hot-expert cache |
| 24 GB+ | any | Qwen4-35B-A3B **Q4**, all experts in VRAM + DFlash2 (`draft_model`), `engram_cache = on` from 30 GB RAM |

**RAM plan** (printed with every plan): weights read at start + the Engram table if cached + a built-in GPU's weight copy + the key/value cache + 4 GB for the OS must fit in the smaller of (RAM − 4 GB) and the RAM free now; when it does not, these go off in this order: Engram cache, the built-in GPU's copy, f16 key/value cache (→ q8), context (→ 8192 → 4096), preload. For Qwen4-35B on a graphics card that gets no DFlash2 draft (under 16 GB) it also sets `draft_tokens = 4` (tuned by hand on the RTX 4060; not measured on other cards).

**`--dry-run`** prints the plan with the reasons and exits without running or writing anything (alone it means `--auto --dry-run`). `VKLLM_AUTO_HW="ram=40,free=30,gpu=none|integrated|discrete,vram=8,cores=8,threads=16,coop=0|1"` pretends to be another PC (the older `VKLLM_AUTO_FAKE=VRAM_GB,RAM_GB` still works); `tests/test_auto.py` checks the plans for a table of such PCs.

**`--pull REPO[:FILE]`** downloads a Hugging Face repo of `.vklm` models into `models/<repo-name>/` (`--pull-dir DIR` or `VKLLM_MODELS` change the folder) together with its `config.json`, skips what is
already there, and then loads the model like `-m` would, so it works with a question (`-p`), `--serve` or interactive chat:

```
bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM                      # download once, then chat
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --auto --serve    # picks Q4 / IQ2mix for this PC, + the DFlash2 draft model on 16 GB+ cards
bin\vkllm.exe --pull Topurrra/JEV-9B-VKLM --serve                  # a decision model
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q3.vklm --pull-only    # a named file, download only
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --pull-dry        # show what would happen
```

vkllm has no networking code of its own (it stays one ~1.3 MB file with no libraries): it runs the Hugging Face CLI (`pip install -U huggingface_hub` gives `hf`), which resumes and verifies, and otherwise `curl`
(built into Windows 10+, macOS and Linux; the file list comes from the Hugging Face API, partial downloads resume). With neither, it prints what to download by hand. `VKLLM_PULL_TOOL=hf|curl` chooses, `HF_ENDPOINT` is honoured.
If a repo has several model files, the one that suits this PC is chosen (the list is printed); name another with `REPO:FILE`. Gated or private repos need `hf auth login` first.

## Long contexts: the key/value cache (`kv_type`)

Every full-attention layer remembers each token of the conversation in a key/value cache, 2 bytes per value in f16. That is small at the default 16K context, but it grows with the context: Qwen3.5-4B needs 32 KB per token
(4.3 GB at 128K), Qwen4-35B-A3B 20 KB per token (2.7 GB at 128K, 10 GB at 512K). On an 8 GB card that memory competes with the dense weights and the hot-expert cache. `kv_type` (or `--kv-type`) stores it smaller, on the CPU and the GPU:

| `kv_type` | row of one position and kv head (hd values) | size vs f16 | quality |
|---|---|---|---|
| `f16` | hd half floats | 1 | exact |
| `q8` | per block of 32 values: f16 scale + 32 int8 (34 bytes / 32 values) | 0.53 | almost lossless |
| `q4` | per block of 32: f16 scale + f16 minimum + 16 bytes of nibbles (20 bytes / 32 values) | 0.31 | visible loss, for contexts that do not fit otherwise |
| `auto` (default) | the most precise of the three whose cache takes **under 30% of the GPU memory the program may use** (25% of the free RAM without a GPU) | | |

The startup line says what was chosen: `kv: q8 1.14 GB (auto: f16 would take 2.15 GB)`. The planner counts the cache before it decides how many layers and experts go into VRAM, so a long context no longer pushes them out.
Not used by Inkling-2 (always f16), and q8 / q4 need a head size that is a multiple of 64 (all supported models have 128 or 256). The snapshots of the server's prefix cache, MTP / DFlash rollback and `--gpu-check` work with all three.

**Memory and speed** (RTX 4060 8 GB with 2.2–2.3 GB already used by the desktop, i9-14900KF, `tests/bench_kv.py`: a 4,400-token prompt, then 64 answer tokens):

| model, context | kv_type | KV cache | layers on GPU | hot-expert cache | GPU memory added | prompt | answer |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B, 64K | f16 / **q8 (auto)** / q4 | 2.15 / 1.14 / 0.67 GB | 32 | – | 4.9 / 3.9 / 3.5 GB | 282 / 267 / 269 tok/s | 32.1 / 30.2 / 30.3 tok/s |
| Qwen3.5-4B, 128K | f16 / q8 / **q4 (auto)** | 4.29 / 2.28 / 1.34 GB | **29** / 32 / 32 | – | 5.4 / 4.9 / 4.0 GB | **185** / 273 / 267 tok/s | **11.0** / 30.2 / 30.6 tok/s |
| Qwen4-35B-A3B, 64K | **f16 (auto)** / q8 / q4 | 1.34 / 0.71 / 0.42 GB | 40 | 704 / 1,059 / 1,225 slots | 4.8 / 4.8 / 4.8 GB | 139 / 151 / 150 tok/s | 23.1 / 23.9 / 22.6 tok/s |
| Qwen4-35B-A3B, 128K | f16 / **q8 (auto)** / q4 | 2.68 / 1.43 / 0.84 GB | 40 | **none** / 599 / 931 slots | 5.0 / 4.8 / 4.8 GB | 158 / 154 / 155 tok/s | 26.5 / 24.4 / 23.2 tok/s |

With f16 at 128K the 4B model no longer fits on the card (3 layers go back to the CPU: decode falls from 30 to 11 tok/s); q8 / q4 keep all layers on the GPU at 94–96% of the f16 speed. For Qwen4 the saved memory goes to the hot-expert cache (with f16 at 128K it is gone).
Attention over a very long context is slightly slower with q8 / q4 (the values are unpacked on the fly), which is why the speed column drops a few percent.

**Quality** (`tests/test_kv_quality.py`: KL divergence of the next-word probabilities against f16, and how often the most likely word is the same, over a ~1,100-token text, GPU):

| | q8 | q4 |
|---|---|---|
| Qwen3.5-4B | KL 0.0019, same top word 99.3%, perplexity +0.08% | KL 0.12, same top word 92.7% |
| Qwen4-35B-A3B (600 tokens; the CPU experts' own 8-bit rounding sets a floor of ~0.007) | KL 0.0072, 96.3% | KL 0.0114, 93.7% |

q8 is almost free; q4 costs visible accuracy on the small dense model (perplexity of a text is a poor measure here: it can even drop while the distribution moves), so use it only when q8 does not fit. The CPU-only path always shows a KL of ~0.02 for *any* change,
because its 8-bit activation rounding flips on tiny differences; judge the formats on the GPU numbers. `--gpu-check` passes for f16 / q8 / q4 on Qwen3.5-4B (0.020 / 0.020 / 0.050) and Qwen4-35B-A3B (0.179 / 0.190 / 0.176); on MiniCPM5 f16 / q8 / q4 give 0.102 / 0.109 / 0.286. A 4-bit cache amplifies any small difference that reaches it about 3 times (two GPU runs that differ only in where a few experts run: 0.014 / 0.020 / 0.041), so the `--gpu-check` limit is 2.5 times higher for q4 (still far below the ~1 of a real fault).

## MoE prompts and GPU memory (`moe_prefill_gpu`, `prompt_refill`, `kv_initial`)

Three things make a MoE model with a hot-expert cache (Qwen4-35B-A3B, Qwen3.5-35B-A3B, MiniCPM5-15B) read prompts faster and use the card's memory better. All three are on by default and only matter when the model's routed experts do not all fit in GPU memory.

- **Grouped expert prefill** (`moe_prefill_gpu = 1`). In a prompt chunk of 16 or more tokens, the tokens are sorted by the expert they chose, and each expert runs once over all of its tokens on the GPU (tensor cores where the card has them). Cached experts run from the cache. Experts used by several tokens of the chunk are copied in for it, into cache slots that answering does not need yet; the CPU threads prepare them side by side while the GPU works. Experts chosen by fewer than `moe_prefill_min` tokens (default 32) still run on the CPU at the same time. Each token's experts are added up in the router's order, as before. With it on, MoE models on the GPU read prompts in chunks of at least 512 tokens. `0` runs a prompt's experts the old way: the CPU computes every one that is not cached.
- **Prompt refill** (`prompt_refill = 1`). While a prompt is read, the program counts which experts it chose in every layer. Before the first word of the answer, the most used of them go into the hot-expert cache, filling the slots lent to the prompt first and then replacing colder experts. The answer starts with a warm cache instead of filling it a few experts per word.
- **A growing key/value cache** (`kv_initial = 8192`). On the GPU the cache of the attention layers starts with 8,192 positions and grows by half when a conversation needs more, keeping what it holds. The planner still places the layers as if the whole context were there, so nothing moves back to the CPU later. The memory not used yet goes to the hot-expert cache, which gives it back (its coldest experts first) when the conversation grows. `0` reserves the whole context at the start, as before.

`--profile` shows them at work: `grouped prefill: N layer chunks, X% of their expert uses on the GPU, N experts streamed in | prompt refill: N experts | kv cache: N positions`. `--gpu-check` covers both prefill paths.

**Measured on an RTX 4060 8 GB** (`--profile`, before = `--moe-prefill-gpu 0 --prompt-refill 0 --kv-initial 0`):

| model, prompt | before: prompt | after: prompt | before: first 64 answer words | after: first 64 answer words | hot-expert cache slots before / after |
|---|---|---|---|---|---|
| Qwen4-35B-A3B Q4, 273 tokens | 108 tok/s | 114 tok/s | 36.3 tok/s | 32.6 tok/s | 1313 / 1295 |
| Qwen4-35B-A3B Q4, 2,037 tokens | 165 tok/s | 186 tok/s | 24.7 tok/s | 23.7 tok/s | 1313 / 1295 |
| Qwen3.6-35B-A3B Q4, 2,026 tokens | 186 tok/s | 213 tok/s | 41.3 tok/s | 32.4 tok/s | 1452 / 1459 |
| MiniCPM5-15B-A2.5B, 2K tokens | not measured in v1.6.0 (no file on the test PC) | | | | |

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

What made it faster: four new prompt kernels (wide tensor-core matmul `mm_coopw`, DeltaNet with its state in registers `delta_reg`, tiled attention `attn_tile`, tensor-core attention `attn_coop`), MoE router results read from cached memory, and the experts of the next chunk laid out while the GPU works (see the environment variables under [Settings and command line](#settings-and-command-line) to turn each one off). With no settings file the program now uses the GPU (`gpu_layers = -1`); before, it ran on the CPU and was 5-9x slower at prompts.

v1.6.0, i9-14900KF + 64 GB, medians of 3 runs after a warm-up, `--temp 0 --effort off --preload on`, MTP on, default 16K context. Prompts read 7–22% faster. The first answer words are not faster yet: with grouped prefill the answer can differ from run to run (see below), so the two answer columns compare slightly different texts, and on Qwen3.6 the answer is clearly slower (28.0 / 32.4 / 33.8 vs 36.0 / 41.3 / 43.1). The cache gets no more slots at 16K: the memory `kv_initial` frees is taken by the grouped prefill's work space. At 128K context it does help: Qwen4-35B keeps 1190 slots instead of 596, and answers 18% faster (35.9 vs 30.5 tok/s).

**Fixed in v1.7.0:** in v1.6.0 the same prompt at `--temp 0` could give a different answer on each run, because the cutoff between experts copied to the GPU and experts run on the CPU was tuned from measured times, and the two compute slightly different numbers (3 different answers in 4 runs on Qwen4-35B). The cutoff is now the setting `moe_prefill_min` (default 32, the value the timing loop settled on for Qwen4-35B and Qwen3.6-35B on the test PC). `moe_prefill_min = -1` brings back the timing loop.

## Settings and command line

Every `vkllm.ini` setting also works as `--name value` (underscores as dashes); the command line wins. `vkllm --show-config` prints the settings in effect.

| setting | default | meaning |
|---|---|---|
| `model` | – | the `.vklm` file |
| `gpu_layers` | `-1` | layers on the GPU: 0 none, -1 as many as fit. With no usable GPU the program says so in one line and runs on the CPU. Before v1.7.0 the default was 0, so without a settings file everything ran on the CPU (RTX 4060: prompts 5-9x and answers up to 2x slower). For MoE models: layers whose dense part runs on the GPU |
| `gpu_expert_cache` | `-1` | MB of GPU memory for the hot-expert cache (-1 automatic, up to 60% of the card; 0 off) |
| `gpu_experts` | `-1` | MoE: whole layers of experts kept in GPU memory (-1 automatic = none while the cache is on, 0 none, N layers) |
| `moe_prefill_gpu` | `1` | MoE on the GPU: prompt chunks run their experts grouped on the GPU, the rarely chosen ones on the CPU (0 = the CPU runs all experts that are not cached) |
| `moe_prefill_min` | `32` | with `moe_prefill_gpu`: an expert the cache lacks is copied to the GPU when at least this many tokens of a chunk chose it (-1 = tuned from timings: the same prompt can then give a different answer each run) |
| `prompt_refill` | `1` | MoE on the GPU: before answering, put the experts the prompt used most into the hot-expert cache (0 off) |
| `kv_initial` | `8192` | GPU: positions the key/value cache starts with; it grows when the conversation needs more, and until then the memory serves the hot-expert cache (0 = the whole context at once) |
| `gpu_device` | `-1` | which GPU (`--list-gpus`) |
| `gpu_sample` | `1` | with the output head on the GPU, temperature, `top_p`, the presence penalty and the random draw run there too and only the word comes back (0: the CPU does the draw); same words for the same `--seed` |
| `gpu_replay` | `1` | record a decode step's GPU commands once and submit them again for the next words; recorded again when the rows, the sampling settings or the attention split change (0: rebuild every step) |
| `gpu_head` | `-1` | the output head (final norm + lm_head) and word picking on the GPU when the whole model is there and the card has room left over (-1 automatic, 0 never): only the picked words come back, not the scores of every word |
| `mtp`, `draft_tokens` | on, 2 | the model's own draft layer; how many words it guesses |
| `draft_model`, `dflash_block` | empty, 4 | a DFlash / DFlash2 draft file (replaces MTP), **or a small `.vklm` model of the same family and tokenizer** (plain attention: Llama-style, MiniCPM5-1B) that guesses `draft_tokens` words ahead for the big one; words checked per step (2–16) |
| `draft_gpu_layers` | 0 | a DFlash / DFlash2 draft in GPU memory: 0 = CPU, -1 = if it fits after the model's layers (`--auto` sets this), 1 = before them; for a draft `.vklm` model: its layers on the GPU (0 = CPU, -1 = as many as fit) |
| `copy_ahead`, `copy_max`, `copy_strong` | on, 16, 8 | when the answer repeats earlier text, guess by copying it; with DFlash: up to `copy_max` words in one step (fewer while copies are not accepted whole), used when it agrees with all of the draft's guesses, or after a whole accepted copy when the match is `copy_strong` words long (-1 = never) |
| `engram_cache` | off | Qwen4: read the 11 GB Engram table through the Windows file cache (needs spare RAM) |
| `preload` | off | read all weights into RAM at start |
| `effort` | auto | thinking: auto, off, on (Qwen4 also low, high, xhigh; Llama-style models: only MiniCPM5 has a switch, auto writes no `<think>` tag) |
| `context`, `max_tokens`, `temperature`, `top_k`, `top_p` | 16384, 8192, 1.0, 20, 0.95 | answer settings (`temperature = 0`: always the most likely word) |
| `kv_type` | auto | key/value cache of the attention layers: `auto` (the most precise that fits), `f16`, `q8`, `q4`; see [Long contexts](#long-contexts-the-keyvalue-cache-kv_type) |
| `control_vector`, `control_vector_scale` | empty, 1 | steer the model with a GGUF control vector |
| `vision`, `tools` | on, empty | pictures; an MCP tools file (`tools.example.json`) |

| command line | |
|---|---|
| `-m FILE`, `-p TEXT`, `-f FILE`, `-n N`, `-c N`, `-t N`, `--temp X` | model, one question, question from a file, max tokens, context, CPU threads, temperature |
| `--gpu N`, `--list-gpus`, `--gpu-check` | GPU layers, show GPUs, compare GPU and CPU results |
| `--gpu-head 0` | keep the output head and word picking on the CPU (to compare speed or answers) |
| `--gpu-sample 0` | the GPU sends back its best `top_k` words and the CPU does temperature, `top_p` and the draw |
| `--gpu-replay 0` | rebuild the GPU commands of every decode step (to compare speed or answers) |
| `--decide FILE` (`-` = stdin), `--decide-max-state N`, `--decide-debug` | JEV decision mode, see [Decision Mode](#decision-mode---decide-jev) |
| `--auto`, `--auto-write [FILE]` | look at this PC and set the settings to suit it / save them in `vkllm.ini`, see [Autopilot](#autopilot---auto-and-one-command-download---pull) |
| `--pull REPO[:FILE]`, `--pull-dir DIR`, `--pull-only`, `--pull-dry` | download a `.vklm` model from Hugging Face and use it |
| `--serve [HOST:PORT]`, `--port N`, `--host ADDR` | local HTTP server (OpenAI, Anthropic, JEV), see [Local Server](#local-server---serve); default `127.0.0.1:8080` |
| `--profile` | after each answer: where the time went (layers, GPU wait, CPU experts, expert cache hits, draft) |
| `--imatrix-out F --imatrix-file TEXT` | record expert input statistics for `requant.py --imatrix` (CPU) |
| `--config FILE`, `--show-config`, `--image FILE`, `--raw` | other settings file, print settings, attach a picture, no chat template |

Environment variables: `VKLLM_COOP=0` turns the tensor-core kernel off, `VKLLM_COOP_MIN=N` sets the smallest token count that uses it (default 16), `VKLLM_COOP_WIDE=N` the smallest that uses the wide one (64 rows x 64 tokens per workgroup, `mm_coopw`; default 32, 0 = never). The wide kernel computes the same sums in the same order, so answers are identical; on an RTX 4060 it reads a 2,026-token prompt on Qwen3.5-4B at 672 tok/s instead of 327, MiniCPM5-1B +11%, Qwen4-35B-A3B +23% (v1.7.0; medians of 3; each number below is against the build just before that change). `VKLLM_DELTA_REG=N`: from N tokens on, the DeltaNet layers use the kernel that keeps each head's state in registers (`delta_reg`, default 1 = always where dk = dv = 128; 0 = the old kernel). It is 12-15x faster per call: Qwen3.5-4B reads a 2,026-token prompt at 936 tok/s instead of 664, Qwen4-35B-A3B at 241 instead of 209. Same arithmetic, but the GPU compiler rounds its unrolled loops slightly differently, so a long answer can differ at a near-tie (Qwen4-35B: after ~5 words of a 2K-prompt answer; Qwen3.5-4B: identical in our runs); `--gpu-check` passes (0.020 / 0.209). `VKLLM_ATTN_TILE=N`: from N tokens on (default 9, i.e. every prompt chunk; 0 = never), attention reads each 64-position block of the key/value cache once for 8 query rows that share it (`attn_tile`) instead of once per row. Same arithmetic in the same order: logits bit-identical on Qwen3.5-4B (f16 / q8 / q4 cache), MiniCPM5-1B and Gemma 4 E2B (past its sliding window). 2K prompts: Qwen3.5-4B 934 → 1,180 tok/s, MiniCPM5-1B 1,320 → 2,230, Gemma 4 E2B 1,033 → 1,672; a 9.5K prompt on Qwen3.5-4B 325 → 600; writing speed unchanged. MoE prompts on a graphics card: the router results are read back from cached host memory (`VKLLM_IO_CACHED=0` = the old uncached kind, which cost ~2.5 s per 2K prompt on Qwen4-35B), and `VKLLM_XP_AHEAD=0` turns off laying out the likely experts while the GPU works; answers identical, Qwen4-35B 2K prompt ~250 → 330-390 tok/s, MiniCPM5-15B 326 → 463. `VKLLM_ATTN_COOP=N`: from N tokens on (default 9; 0 = never) prompt attention runs on the tensor cores (`attn_coop`: 16 rows per workgroup, fp16 Q/K/V and weights, fp32 sums and softmax). Not bit-identical to `attn_tile` (largest logit difference 0.09 with an f16 cache, up to ~1 with a q4 cache); `--gpu-check` stays within its limits and the greedy 2K-prompt answers we compared were identical. 2K prompts: Qwen3.5-4B 1,225 → 1,439 tok/s, MiniCPM5-1B 2,310 → 6,400, Gemma 4 E2B 1,713 → 2,967; Qwen3.5-4B at 9.5K tokens 549 → 816. `VKLLM_ATTN_COOP=0` gives the exact kernel back. Other programs using the CPU: a step of the CPU thread pool ends when its tasks are done (it used to wait for every helper thread, so one thread paused by Windows stalled it), idle helpers sleep sooner, and the main thread runs at above-normal priority (`VKLLM_POOL_PRIO=0` turns that off; `VKLLM_POOL_SPIN` / `VKLLM_POOL_WAIT` set the spin lengths). With the PC 55–100% busy with other work, Qwen3.5-4B writes at 59 tok/s instead of 4.4 and Qwen4-35B at 20 instead of 0.5. For debugging: `VKLLM_GPU_PHASES=1|2|3` (GPU time per phase / kernel), `VKLLM_GPU_DEBUG=1`, `VKLLM_CHECK_CACHE=file` (keep the CPU scores of `--gpu-check`).

## Local Server (`--serve`)

`bin\vkllm.exe -m qwen3.5-4b.vklm --serve` starts an HTTP server on `127.0.0.1:8080` (`--serve 0.0.0.0:9000`, `--port N`, `--host ADDR`) that speaks the **OpenAI** and **Anthropic**
APIs, and the JEV decision API for decision models. It is part of the same ~1.3 MB executable: plain sockets (Winsock2 on Windows, POSIX elsewhere), no libraries, no extra process, and the model stays loaded between requests.

| endpoint | |
|---|---|
| `GET /health` | `{"status":"ok","model":"…","mode":"chat"|"decide"}` |
| `GET /v1/models` | OpenAI model list with the loaded file's name |
| `POST /v1/chat/completions` | OpenAI chat: `messages`, `stream` (SSE), `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `presence_penalty`, `stop`, `seed`, `reasoning_effort` (`none`/`off`/`low`/`medium`/`high`/`xhigh`; the thinking comes as `reasoning_content`), `tools` / `tool_calls`, `stream_options.include_usage`; `usage` has `prompt_tokens_details.cached_tokens` |
| `POST /v1/messages` | Anthropic messages: `system`, `messages`, `max_tokens`, `stream` (the full event sequence), `temperature`, `top_p`, `top_k`, `stop_sequences`, `tools` / `tool_use` / `tool_result`, `thinking`; `usage.cache_read_input_tokens`. `POST /v1/messages/count_tokens` too |
| `POST /v1/decide` | JEV models: the same JSON as `--decide FILE`, the same answer (byte for byte the same results), without starting the program each time |

```
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":true}"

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

## Decision Mode (`--decide`, JEV)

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

## Llama-style models (`LlamaForCausalLM`)

Plain dense decoders (RMSNorm, grouped-query attention with RoPE, SwiGLU MLP; `"model_type": "llama"`) run like the other families: on the CPU, on the Vulkan GPU
(tensor-core prompt processing, `kv_type`, `--gpu-check`, `--auto`) and in `--serve` (OpenAI / Anthropic, prefix cache). One `convert.py` run makes the file:

```
python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8      # or --dense q4 (0.6 GB)
python tools\convert.py --download meta-llama/Llama-3.2-3B-Instruct llama-3.2-3b.vklm --dense q4     # gated: hf auth login first
python tools\convert.py --download HuggingFaceTB/SmolLM2-360M-Instruct smollm2.vklm --dense q8
bin\vkllm.exe -m minicpm5-1b.vklm              # chat;  --serve for the HTTP server
```

| model | chat template | tested with real weights |
|---|---|---|
| MiniCPM5-1B (openbmb) | ChatML + `<s>`, `enable_thinking` switch (`effort`: auto = no `<think>` tag, the model decides; on / off) | yes: f32, q8, q4 |
| MiniCPM5-2B | the same (config with the same layout, hidden 2048) | no (not downloaded) |
| Llama 3.x (3.2-1B-Instruct tested; 3B, 3.1-8B, 3.3-70B use the same code) | Llama-3 headers, the 3.1+ system header with the knowledge cut-off and today's date | Llama-3.2-1B-Instruct: f32, q8 |
| SmolLM2 (135M tested; 360M, 1.7B) | ChatML with the template's own default system prompt | SmolLM2-135M-Instruct: f32, q8 |

What the converter takes from the model's folder: tied embeddings, optional q / k / v / o and MLP biases, `rope_scaling` of type default, linear, **llama3** and **yarn** (the table is computed
like transformers does and stored as a `rope.inv_freq` tensor; YaRN's attention factor becomes a score multiplier), the head size when `head_dim` is missing, the chat template style
(ChatML or Llama-3 headers, with or without a BOS token and a `<think>` switch) and the template's default system prompt. Tokenizers: byte-level BPE with the Llama-3, MiniCPM5, Qwen or GPT-2 (SmolLM)
pre-tokenizer rules; the converter stops with a message for anything else.

**Also supported (Mistral / Llama-2 / TinyLlama family, SmolLM):**

- **SentencePiece tokenizers** (Llama 2, Mistral 7B v0.1-v0.3, TinyLlama, Zephyr): converted into the model file (BPE over code points with the `▁` space, `<0xXX>` byte tokens). They give the same ids as Hugging Face's `tokenizers` (Llama-2-7b-chat, Mistral-7B-Instruct-v0.3 and TinyLlama: 241/241 texts each). Chat formats, hand-written and compared token for token with `apply_chat_template`: Mistral v0.3 (`[INST]`), Mistral v0.1, Llama 2 (`<<SYS>>`), Zephyr. Unigram SentencePiece models (Gemma, T5) are still refused by the converter.
- **Sliding-window attention** (Mistral with `sliding_window` in the config): every layer looks back only that many positions, on the CPU and the GPU (including the split long-context attention). As in transformers, only `model_type: "mistral"` slides; `llama` configs ignore the key.
- **`rope_scaling` dynamic and longrope** (Phi-3 style short / long factors): the table is chosen from the configured `context` (the scaled one when `context` is above `max_position_embeddings` / the original window), which is what transformers does for a forward over that length.
- **Tools (MCP) and `--serve` `tools`** for the formats of **MiniCPM5** (`<function name="..."><param>`) and **Llama 3.1+** (JSON, `Environment: ipython`). Prompts with tools, calls and tool results match `apply_chat_template` token for token. Not supported: Mistral's `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` and Llama 3's built-in tools (brave_search, ...); a request with `tools` for such a model gets HTTP 400.
- **A small model as the draft** (`draft_model = small.vklm`): see the settings table; the answer stays the same.
- **Leading spaces:** the template's words and the message are tokenized together now, so a message that starts with spaces tokenizes like the model's own template (tested on MiniCPM5, Llama 3 and SmolLM2, odd spacing included).

**Not supported:** Unigram tokenizers (Gemma, T5), mixed per-layer sliding patterns (Gemma-2), the tool formats named above, pictures. MTP / DFlash drafts do not exist for these models (use `draft_model` with a small model).

**Verification of the additions** (all against transformers 5.27 / Hugging Face `tokenizers`, CPU and GPU):

- Sliding window: a tiny Mistral with a window (`tests/test_llama.py`, variant `mistral_swa`) 2e-4 of the score spread; the window changes the output by 0.5x the spread, so it is really in use; with the split attention (long context) the GPU with 64 and with 4 rows agree exactly (KL 0).
- `rope_scaling` dynamic and longrope (variants `llama_dyn`, `llama_long`): 2-3e-4; the same models with plain RoPE are off by 6e-3 to 2e-2, so the check can see the difference.
- SentencePiece: tokenizers 241/241 (TinyLlama, Llama-2-7b-chat, Mistral-7B-Instruct-v0.3); chat prompts of the four formats, token for token (`tests/test_llama_chat.py`, tiny models with the real tokenizer and template; Mistral 7B and Llama-2-7B weights themselves were too big to download here); the real TinyLlama-1.1B-Chat: KL 0.00000 with f32, at most 0.0021 with q8, 99-100% same top word, CPU and GPU, and `--serve` (`tests/test_server_llama.py`).
- Tools: MiniCPM5 8 and Llama 3.2 4 conversations, token for token (`tests/test_tools_llama.py`); live with the real MiniCPM5-1B (call parsed, no call text in the answer, answer uses the result, streaming) and Llama-3.2-1B (call parsed and run over `--serve` and the CLI; the 1B model then tends to repeat the call instead of answering, the prompt is the official one).
- Draft model (`tests/test_draft_lm.py`, `tests/test_server_draft.py`): the answers are identical with and without the draft (temperature 0, K = 1 and 4, CPU and GPU, CLI and `--serve` with prefix reuse, a cut-back conversation and streaming); SmolLM2-1.7B q8 with SmolLM2-135M q8 as the draft: 50-100% of the guesses right. Writing speed, K = 4: **CPU 40 -> 46-60 words/s on prose, 88 on repetitive text** (up to 2.2x); **GPU 105 -> 74-101 on prose, 130 on repetitive text** (the draft runs on the CPU and the GPU target is already fast: use `draft_model` for a CPU or a big model that does not fit the GPU; `draft_gpu_layers = -1` puts the draft on the GPU too).
- A bug found on the way: through `--serve` a SmolLM2 answer came back empty (its `<|im_start|>` ... words sit at the start of the vocabulary, the server hid every word above the first one); fixed, `tests/test_server_llama.py --no-think` covers it.

**Verification** (transformers 5.27, PyTorch CPU, as the reference):

- Tiny random models built with the official code (`tests/test_llama.py`): plain, tied embeddings + attention and MLP biases + Llama-3 scaling (prompt longer than the original window), and YaRN, on the CPU (batches 1 / 7 / 64) and the GPU (all layers, and 2 layers): error 2-3e-4 of the score spread, same top word everywhere. The converter's RoPE tables (llama3, linear, two YaRN settings) match transformers' to 4e-7.
- Real models, next-word scores of a short chat, a multi-turn chat and a plain text (`tests/test_llama_real.py`): MiniCPM5-1B, Llama-3.2-1B-Instruct and SmolLM2-135M-Instruct converted with `--dense f32`: KL 0.00000-0.00001, 100% same top word (99% once), largest score difference 0.003-0.013 of the spread, on the CPU and the GPU. With `--dense q8` (the quantization error): KL 0.0005-0.010, 94-100% same top word.
- Tokenizers against Hugging Face `tokenizers` on 240 texts each (`tests/test_tokenizer.py`): Llama-3.2 241/241, MiniCPM5-1B 240/240, SmolLM2 241/241 identical. Chat prompts against `apply_chat_template`, token for token (`tests/test_llama_chat.py`): one turn with and without a system prompt, all three thinking states, and several turns through the server, for the three template styles.
- `--gpu-check` (tensor cores on): MiniCPM5-1B f16 / q8 / q4 KV cache 0.028 / 0.031 / 0.153, Llama-3.2-1B 0.021.
- `--serve` on the real models (`tests/test_server_llama.py`, GPU with q8 KV cache and CPU): chat, streaming, thinking, prefix-cache reuse on a longer conversation, a conversation edited in the middle (cache cut back), the Anthropic endpoint, `count_tokens`. The existing `tests/test_server.py` (with JEV), `tests/test_jev.py` and the tiny Qwen4 / Qwen3.5 / MiniCPM5-MoE models against transformers show no regression.

**Speed** (RTX 4060 8 GB, i9-14900KF, greedy; the long prompt is 4.4K tokens, decode measured right after it):

| model file | | prompt, short / 4.4K tokens (tok/s) | writing, short context / at 4.4K (tok/s) |
|---|---|---|---|
| MiniCPM5-1B q8 (1.2 GB) | GPU / CPU | 1,905 / **655** and 154 / 321 | **142 / 97** and 79 / 45 |
| MiniCPM5-1B q4 (0.6 GB) | GPU / CPU | 1,654 / **610** and 248 / 326 | **152 / 100** and 116 / 56 |
| Llama-3.2-1B q8 (1.3 GB) | GPU / CPU | 2,142 / **841** and 203 / 277 | **140 / 112** and 62 / 44 |

Writing after a long prompt used to crawl on the GPU for a model that is attention in every layer: MiniCPM5-1B went **from 14.7 to 97 tok/s** at 4.4K tokens, because one workgroup per head cannot fill the GPU. Attention over more than 512
positions for up to 8 rows (decoding, and checking draft words) is now split over the positions (several workgroups per head, then a small merge; `tests/test_attn_split.py` compares it with the unsplit kernel: KL 0.000000 on MiniCPM5-1B and on the gated Qwen3.5-4B).
The Qwen4 indexer path (sparse attention) is unchanged. A small GPU gains less than a big model does: a 1B model is limited by the ~24 dispatches per step, not by memory, so the CPU is not far behind at a short context.

## Gemma 4 (text: `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` / `gemma4_unified`)

Google's Gemma 4 dense models run on the CPU and the Vulkan GPU (tensor cores for prompts of 16+ words, `kv_type`, `--gpu-check`, `--auto`, `--serve`): **E2B** and **E4B** (per-layer embeddings, shared key/value caches), **12B** (`gemma4_unified`) and **31B** (keys = values on the global layers, no per-layer embeddings). Only the text path is
implemented: the vision and audio towers are left out by the converter.

```bat
python tools\convert.py --download google/gemma-4-E2B-it gemma4-e2b.vklm --dense q8      :: 4.9 GB (q4: about 3 GB); needs a PC with 16 GB RAM or more while converting
bin\vkllm.exe -m gemma4-e2b.vklm --gpu -1                  :: chat;  --serve for the HTTP server;  --effort on turns the model's thinking on
python tools\convert.py --download google/gemma-4-12B-it gemma4-12b.vklm --dense q4
```

What the engine does like transformers (checked op by op): two kinds of layers (sliding window of 512 / 1024 words, and global attention with 512-wide heads and "proportional" RoPE that turns only a quarter of the dimensions), q / k norms and a weight-free norm on the values, **no 1 / sqrt(d) on the attention scores**,
four norms per layer plus a per-layer output scalar, GELU (tanh) MLP, embeddings times sqrt(hidden), final logit soft-cap (30), keys = values on the global layers of the 12B and 31B, and the E-models' extras: **per-layer embeddings** (a 262,144-word table of 35 x 256 numbers per word that feeds every layer),
the last 20 layers **sharing the key/value cache** of two earlier layers (and a double-wide MLP there). Chat: `<|turn>user\n...<turn|>\n<|turn>model\n`, the system prompt in a `system` turn, `effort = on` adds `<|think|>` and the model writes its thought in a `<|channel>thought` block (gray in the console; `reasoning_content` over `--serve`).

**Bigger models on a PC with a small GPU:** the 12B in q4 (6.7 GB) puts 44 of its 48 layers on an 8 GB card with a 4K context; the 31B (60 layers, hidden 5,376) needs about 17 GB as q4 (not tried here). The output table (262,144 words) is always scored on the CPU.

**Not supported:** the 26B-A4B (mixture-of-experts layers; the converter says so), pictures / audio, tools / MCP (Gemma's own tool format is not written; a request with `tools` gets HTTP 400), GGUF files (`--gguf` is for Inkling-2 only; use the safetensors folder). A draft model (`draft_model`) was not tried with Gemma 4.
The sliding layers keep every position (not only the last 512 / 1,024), so a very long context needs the memory of a full cache: **`kv_type = q8` costs 0.001 KL on E2B, `q4` 0.05** (Gemma does not scale its scores, so the softmax is sharp and key/value rounding shows more than in other models): prefer f16 / q8.

**Verification** (transformers 5.27, PyTorch CPU float32 as the reference):

- Tiny random models built with the official code (`tests/test_gemma4.py`: E-layout with per-layer embeddings + shared caches + double-wide MLP, and unified layout with keys = values), 45-word prompt over a window of 16, CPU (batches 1 / 7 / 64) and GPU (all layers, and partial offloads that cut through the shared caches): error 2.3-5.8e-4 of the score spread, same top word everywhere.
  (The reference rounds K and V to f16 like the engine's cache; against a pure float32 reference the same models differ by up to 2.5e-3, because the unscaled attention amplifies f16 rounding.) The two RoPE tables match transformers' to 1.5e-8.
- **Real Gemma 4 E2B** (`tests/test_llama_real.py`: a chat, a 3-round chat, a plain text): with `--dense f32` **KL 0.00000, 100% same top word, CPU and GPU** (largest score difference 0.003-0.014 of the spread). A 1,400-word text, so the 512-word window really cuts (batches of 64 and 512, CPU and GPU, f32 file): KL 0.00000, 100% same top word. With `--dense q8`: GPU KL 0.001-0.009 (97-100% same top word), CPU 0.006-0.028 (the CPU rounds its activations to 8 bits and Gemma's residual stream has a few very large values, so it is the less exact of the two; all answers are right).
- **Real Gemma 4 12B** (`gemma4_unified`: 48 layers, keys = values on the global layers, 8 KV heads of 256 on the sliding ones, 1 of 512 on the global ones; 24 GB download): the q8 file against transformers in bfloat16 (a 21-word chat prompt, so the reference is itself only bf16-exact): **KL 0.006 on the CPU, 0.004 with 28 of 48 layers on the GPU, 25/25 same top word**, both write "Paris" like transformers; the q4 file answers a prompt and a poem correctly.
  (f32 was not possible: 12B in float32 does not fit this PC's RAM next to the engine.)
- The coding check (`tests/code_sanity.py`, E2B q8 file on the GPU): 6/6 functions run correctly.
- Tokenizer against Hugging Face `tokenizers`: 241/241 texts identical (BPE with byte fallback, no dummy space). Chat prompts against `apply_chat_template`, token for token (`tests/test_llama_chat.py`): one turn with / without a system prompt in all three thinking states, and several turns through the server.
- `--gpu-check` on E2B (q8 file): f16 cache 0.21 (limit 0.56 for Gemma), q8 cache 0.27; `--serve` on the real model (`tests/test_server_llama.py`): chat, streaming, thinking (`reasoning_content`), prefix-cache reuse and cut-back, the Anthropic endpoint.

**Speed** (RTX 4060 8 GB, i9-14900KF, greedy; "long" = a 3.4K-token prompt, writing measured right after it):

| file | | prompt, short / 3.4K tokens (tok/s) | writing, short / after the long prompt (tok/s) |
|---|---|---|---|
| E2B q8 (4.9 GB) | GPU | 560 / **636** | **51** / 37 |
| | CPU | 61 / 130 | 28 / 23 |
| E2B q4 (3 GB) | GPU | 496 / 533 | **53** / 38 |
| | CPU | 84 / 151 | 41 / 34 |
| 12B q4 (6.7 GB) | GPU (36 of 48 layers) | 43 / 71 | **15.8** / 13.2 |
| | CPU | 23 / 39 | 10.4 / 9.0 |

(E2B has 35 layers, each with about 17 small GPU steps, and a 262K-word output table on the CPU; writing is limited by the number of steps, not by memory speed. The 12B does not fit the 8 GB card whole: the 36 layers on the GPU are what leaves room for the desktop, see "GPU" in the full guide; 8 more layers made it slower, 4-8 words/s, because the driver spilled them into system memory.)

## Inkling-2-Mini (looped MoE, CPU + Vulkan GPU)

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

**GPU path** (`src/gpu_vk.c`, new shaders `inkmix`, `inkconv`, `inkvec`, `inkattn`; `mm` / `mm4` / `mm_coop` got the IQ4_NL table lookup): all 48 layer visits run on the GPU: the depth mixing, the loop
controllers, the convolutions, the attention with the relative-position bias and sinks (local layers use a ring buffer of window + batch rows), the router and the cached experts. The dense weights (0.5 GB), the per-visit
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

## Pre-converted models (Hugging Face)

Ready-to-run `.vklm` models (and DFlash drafts) are available on Hugging Face:

* **[Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM)** — `Qwen3.5-4B-Heretic` Q4 (~3.1 GB, fits 100% in 4 GB+ VRAM) + optional DFlash draft.
* **[Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM)** — `Qwen4-35B-A3B-Heretic` in `Q4` (32.7 GB), calibrated `Q3` (28.7 GB), and `IQ2mix` (26.8 GB, fits 100% in 16 GB VRAM) + optional DFlash2 draft.

Quickest way to try `vkllm` (no Python conversion needed; see [Autopilot and one-command download](#autopilot---auto-and-one-command-download---pull)):

```powershell
.\bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM --auto
```

Or for `Qwen4-35B-A3B` (it picks `Q4` or `IQ2mix` for your GPU, and fetches the DFlash2 draft on a 16 GB+ card):

```powershell
.\bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --auto
.\bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q4.vklm --serve     # a named file
```

By hand: `hf download Topurrra/Qwen3.5-4B-VKLM --local-dir models/qwen3.5-4b`, then `.\bin\vkllm.exe --model models/qwen3.5-4b/Qwen3.5-4B-Heretic-Q4.vklm`.

## More

- Every setting is explained in the comments of `vkllm-example.ini`.
- The long guide (which model to pick, tools / MCP, control vectors and Heretic models, DFlash, input skipping,
  testing, file list): [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md).
- Tests: `tests/run_tests.sh` (Linux / WSL: needs torch + transformers), `python tests/test_asym.py` (Q3 / Q2 formats), `python tests/test_dflash_gpu.py EXE MODEL DRAFT`.
- The GPU code was written and tested on an NVIDIA RTX 4060; other Vulkan 1.2 GPUs (AMD, Intel, Adreno) should work but are less tested. If the GPU output looks wrong, use `gpu_layers = 0`.
