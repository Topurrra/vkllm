# vkllm

A small, dependency-free inference engine for **Qwen4-35B-A3B**, Qwen3.5 / 3.6 and MiniCPM5 on ordinary PCs: C11 plus a Vulkan
compute backend, one ~1 MB program (`bin\vkllm.exe`), no Python at run time, no llama.cpp / PyTorch / ONNX. It memory-maps a
`.vklm` model file, runs on the CPU (AVX2 / AVX-VNNI, ARM64 NEON) and, if there is a Vulkan 1.2 driver, on the GPU too.

- **Sparse MoE on a small GPU.** The GPU runs the dense part of *every* layer (attention / DeltaNet, router, shared expert). The
  routed experts are split: a **hot-expert VRAM cache** keeps the most used ones of all layers on the GPU, the CPU runs the rest at the same time.
- **Fast writing, same answers.** MTP (the model's own draft layer) and **DFlash2** (a separate block draft) guess several words per step; wrong guesses are undone.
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
| Qwen3.5-4B Q4 | 3.1 GB | not measured | 31 tok/s (short test) | whole model on the GPU | |

**Prompt processing** uses the GPU's tensor cores (`VK_KHR_cooperative_matrix`, fp16 x fp16 -> fp32) for 16 or more tokens at a time on GPUs that
have them (NVIDIA RTX; AMD RDNA 3/4 and Intel Arc should work but are untested), and the older shader otherwise. Measured on the RTX 4060: Qwen3.5-4B,
260-token prompt **181 -> 505 tok/s** (31-token prompt 147 -> 398); Qwen4-35B-A3B Q4, 260-token prompt 86 -> 96–99 tok/s (the GPU part of prefill
dropped from 1,045 to 684 ms, but the experts running on the CPU still take ~1,450 ms). Decoding is unchanged (it uses 1–8 tokens at a time).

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
2. **Model (once).** Install Python 3.10+ and then:
   ```
   pip install numpy huggingface_hub
   python tools\convert.py --download Qwen/Qwen4-35B-A3B qwen4-35b.vklm          # ~33 GB; other models: see docs\FULL_GUIDE.md
   ```
   Optional, smaller experts (Q4 file in, new file out; 15 minutes):
   ```
   bin\vkllm.exe -m qwen4-35b.vklm --imatrix-out qwen4.imat --imatrix-file some-code-and-prose.txt   # 3 minutes, CPU
   python tools\requant.py qwen4-35b.vklm qwen4-35b-iq2mix.vklm --experts iq2_mix --imatrix qwen4.imat   # or q3
   ```
   `--dense q4` shrinks a model that was converted with 8-bit dense weights. Draft models: `python tools\convert.py qwen4-35b.dflash2 --draft-model <repo>`.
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

## Settings and command line

Every `vkllm.ini` setting also works as `--name value` (underscores as dashes); the command line wins. `vkllm --show-config` prints the settings in effect.

| setting | default | meaning |
|---|---|---|
| `model` | – | the `.vklm` file |
| `gpu_layers` | `-1` | layers on the GPU: 0 none, -1 as many as fit. For MoE models: layers whose dense part runs on the GPU |
| `gpu_expert_cache` | `-1` | MB of GPU memory for the hot-expert cache (-1 automatic, up to 60% of the card; 0 off) |
| `gpu_experts` | `-1` | MoE: whole layers of experts kept in GPU memory (-1 automatic = none while the cache is on, 0 none, N layers) |
| `gpu_device` | `-1` | which GPU (`--list-gpus`) |
| `mtp`, `draft_tokens` | on, 3 | the model's own draft layer; how many words it guesses |
| `draft_model`, `dflash_block` | empty, 4 | a DFlash / DFlash2 draft file (replaces MTP); words checked per step (2–16) |
| `engram_cache` | off | Qwen4: read the 11 GB Engram table through the Windows file cache (needs spare RAM) |
| `preload` | off | read all weights into RAM at start |
| `effort` | auto | thinking: auto, off, on (Qwen4 also low, high, xhigh) |
| `context`, `max_tokens`, `temperature`, `top_k`, `top_p` | 16384, 8192, 1.0, 20, 0.95 | answer settings (`temperature = 0`: always the most likely word) |
| `control_vector`, `control_vector_scale` | empty, 1 | steer the model with a GGUF control vector |
| `vision`, `tools` | off, empty | pictures; an MCP tools file (`tools.example.json`) |

| command line | |
|---|---|
| `-m FILE`, `-p TEXT`, `-f FILE`, `-n N`, `-c N`, `-t N`, `--temp X` | model, one question, question from a file, max tokens, context, CPU threads, temperature |
| `--gpu N`, `--list-gpus`, `--gpu-check` | GPU layers, show GPUs, compare GPU and CPU results |
| `--profile` | after each answer: where the time went (layers, GPU wait, CPU experts, expert cache hits, draft) |
| `--imatrix-out F --imatrix-file TEXT` | record expert input statistics for `requant.py --imatrix` (CPU) |
| `--config FILE`, `--show-config`, `--image FILE`, `--raw` | other settings file, print settings, attach a picture, no chat template |

Environment variables: `VKLLM_COOP=0` turns the tensor-core kernel off, `VKLLM_COOP_MIN=N` sets the smallest token count that uses it (default 16). For debugging: `VKLLM_GPU_PHASES=1|2|3` (GPU time per phase / kernel), `VKLLM_GPU_DEBUG=1`, `VKLLM_CHECK_CACHE=file` (keep the CPU scores of `--gpu-check`).

## Pre-converted models (Hugging Face)

Ready-to-run `.vklm` models (and DFlash drafts) are available on Hugging Face:

* **[Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM)** — `Qwen3.5-4B-Heretic` Q4 (~3.1 GB, fits 100% in 4 GB+ VRAM) + optional DFlash draft.
* **[Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM)** — `Qwen4-35B-A3B-Heretic` in `Q4` (32.7 GB), calibrated `Q3` (28.7 GB), and `IQ2mix` (26.8 GB, fits 100% in 16 GB VRAM) + optional DFlash2 draft.

Quickest way to try `vkllm` (no Python conversion needed):

```powershell
hf download Topurrra/Qwen3.5-4B-VKLM --local-dir models/qwen3.5-4b
.\bin\vkllm.exe --model models/qwen3.5-4b/Qwen3.5-4B-Heretic-Q4.vklm --gpu -1
```

Or for `Qwen4-35B-A3B` (`Q4`):

```powershell
hf download Topurrra/Qwen4-35B-A3B-VKLM config.json Qwen4-35B-A3B-Heretic-Q4.vklm --local-dir models/qwen4-35b
.\bin\vkllm.exe --model models/qwen4-35b/Qwen4-35B-A3B-Heretic-Q4.vklm --gpu -1
```

## More

- Every setting is explained in the comments of `vkllm-example.ini`.
- The long guide (which model to pick, tools / MCP, control vectors and Heretic models, DFlash, input skipping,
  testing, file list): [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md).
- Tests: `tests/run_tests.sh` (Linux / WSL: needs torch + transformers), `python tests/test_asym.py` (Q3 / Q2 formats), `python tests/test_dflash_gpu.py EXE MODEL DRAFT`.
- The GPU code was written and tested on an NVIDIA RTX 4060; other Vulkan 1.2 GPUs (AMD, Intel, Adreno) should work but are less tested. If the GPU output looks wrong, use `gpu_layers = 0`.
