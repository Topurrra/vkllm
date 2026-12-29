# vkllm

[Documentation index](docs/README.md) · [Architecture review](docs/PHASE_0.html) · [Owner benchmark scripts](scripts/README.md)

See the [engineering priorities](docs/ENGINEERING_PLAN.md) for active work, validation criteria and the path from laptops to multi-user servers. See the [validation matrix](docs/PHASE_1_VALIDATION.md) for actual device evidence. Put [`--memory-report`](docs/MEMORY_REPORT.md) first to log process memory without enabling Auto. The [text service](docs/SERVICE_RECOVERY.md) now caps default connection handlers at 16.

vkllm is a native C23 inference engine for local text generation, image understanding on selected models, and JEV decisions. It also includes experimental [speech recognition and synthesis](docs/NATIVE_SERVICES.md) and [talking portrait video](#portrait-animation-experimental) from a still image and speech.

The engine runs on CPU with optional Vulkan acceleration. Supported operations depend on the model and device. On compatible mixture-of-experts models, the GPU can hold dense layers and frequently used experts while the CPU handles other experts. The native runtime needs no CUDA, Python, PyTorch or ONNX Runtime. Conversion and the optional video HTTP wrapper use Python.

Text features include quantized weights, MTP, DFlash, SoloSpec, copy-ahead, control vectors, MCP tools and local OpenAI and Anthropic APIs. Check [model and feature support](SUPPORTED_MODELS.md) before choosing a file.

## Set up a local model

Moving to another machine? [Start from a clean checkout and regenerate the profile](docs/FULL_GUIDE.md#moving-to-another-windows-pc). The [development status](docs/UNIVERSAL_ARCHITECTURE.md#current-integration-and-open-work) separates the work on `main` from release builds.

On a build from this checkout, run `vkllm --identify FILE` to see the package version and intended mode. This reads at most 16 bytes, skips profiles and device discovery, and leaves the file untouched. A recognized header still needs its normal loader checks. See [package routes](docs/UNIVERSAL_ARCHITECTURE.md#package-identification) for the offline tools and limits.

This checkout also includes experimental [LoopRes raw CPU inference](docs/LOOPRES.md) for a freshly converted v6 LR01 package and end-to-end [native Lightning SoloSpec + LiteTree inference](docs/SOLOSPEC_RECOVERY.md#ss3-native-lightning-cpu-reference) (`--solospec DIR` and `--solospec-check`). See the [M0–M9 inference roadmap](docs/INFERENCE_ROADMAP_M0_M6.md) for the verified milestones through `v1.13.0` (`Wave M8` + `Wave M9`, RTX 4060 verified `5/5`, `0` failures).

Keep models anywhere. Set `models_dir = D:\Models` in `vkllm.ini` or use `vkllm --list-models --models-dir D:\Models` for a one-time listing. A configured [model library](docs/SETTINGS.md#local-model-library) includes subfolders. Use `vkllm --setup` to choose a supported model and create a device profile, then `vkllm -m model.vklm` to chat. Portrait animation uses the separate command below.

## What's new in v1.13.0

[Read the full v1.13.0 release notes](docs/releases/v1.13.0.md), the [M0–M9 inference roadmap](docs/INFERENCE_ROADMAP_M0_M6.md), and the [Nemotron Lightning guide](docs/NEMOTRON_LIGHTNING.md).

- **Universal Multi-Model Kernel & Zero-Spill Wave (`M9.1`, RTX 4060 verified):** Unlocked default-on AVX2 / AVX-VNNI / AVX512-VNNI 8-token `WT_RP_Q4` prefill across all classic models (`VKLLM_RP4_PREFILL8=0` kill-switch), eliminated register spilling in `delta_wy.comp` and Qwen4 `WT_Q3`/`WT_Q2A` multi-token kernels, upgraded Nemotron Lightning NVFP4 cold experts to FMA + L1D-tiled `4×8` + opt-in `VKLLM_NL_VNNI=1` W4A8 AVX-VNNI, and fixed 4 double-prefixed `env_get` flags (`NL_EC_POL`, `NL_ASYNC_CMD`, `NL_SPEC`, `NL_SS_GPU_DRAFT`). **RTX 4060 results:** `Qwen3-Coder-30B` **`48.5 tok/s`** C refactor decode (new record) & `721.7 tok/s` 4.2K prefill; `Qwen3.6-35B` `4,166`-tok prefill **`681.7 → 771.3 tok/s`** (`+13.1%` with opt-in `VKLLM_DELTA_WY=1`); `Nemotron Lightning` DNS **`59.7 / 29.7 tok/s`** (`VKLLM_NL_SS_GPU_DRAFT=1` **`63.0 / 29.2 tok/s`**, exact parity).
- **Inkling-2-Mini GPU, CPU & Session Parity (`M9.2`, RTX 4060 verified):** Added 32-lane warp subgroup attention (`inkattn32.comp`, 16 → 3 barriers/tile), decode INT8 `dp4a`, async copy queue (`xp_async`), and coalesced `ew op=17/18` GPU gather/scatter-combine for Inkling-2-Mini; eliminated per-visit `malloc`/`free` and parallelized `SiTU`/gate/softcap; enabled Inkling-2 persistent `/v1/sessions` and `SrvRadix` snapshots. **RTX 4060 result:** `inkling-2-mini-q4.vklm` **`17.5 tok/s` cold / `18.3 tok/s` warm decode** (new record, up from `17.2 tok/s`, `+10.9%` over `llama.cpp` `16.5 tok/s`).
- **Direct `.gguf` Parity & Gemma 4 Native Tool Calling (`M9.3`, Gemma 4 12B RTX 4060 verified; direct `.gguf` sessions/`--draft` & Gemma 4 `tools` implemented):** Enabled `/v1/sessions` persistent disk sessions and external `--draft` speculative drafters on direct `.gguf` models, and added native `<tool_call>` tool calling (`tools` / MCP / OpenAI / Anthropic) for Gemma 4. **RTX 4060 result:** `gemma4-12b-q4.vklm` **`18.1 tok/s` decode** (new record, `+14.6%` over `15.8 tok/s`).
- **Universal Context Shift, Lightning Tool Calling / JSON Mode & Web Studio UX (`M9.4`, RTX 4060 verified):** Added system-preserving Smart Context Shift (`VKLLM_CTX_SHIFT=0` kill-switch; verified on `Superintelligence-1` `--context 512`: oversized multi-turn shifted to `22 / 512` `HTTP 200`, `CTX_SHIFT=0` `HTTP 400`), native OpenAI/Anthropic `tools` (`get_weather({"city":"Tbilisi"})` → `finish_reason=tool_calls` → post-tool answer) and JSON mode (`{"status": "ok", "wave": 9}`) on Nemotron Lightning, and Web Studio 1-click **Regenerate**, **Edit**, active session **Update**, and live **Context** fill gauge.
- **`NlRadix` Prefix Cache, Typing Prefill, Lossless Sampled `SoloSpec`, & `<think>` Streaming (`M8.1`):** 16-node zero-VRAM `NlRadix` Mamba+KV prefix tree (`9.5 ms` restore, `99.98%` Regenerate cache), cancellable `/v1/chat/prefill`, lossless non-greedy `SoloSpec` (`41.9–46.6 tok/s`, `-49%` Vulkan submits), and explicit `effort` thinking (`reasoning_content` streaming).
- **`512`-Token Zero-Slot-Loss Prefill, `16×16×16` Tensor-Core GEMM & O(1) E4M3 Quant (`M8.2`, `M8.3`):** Workspace-aliased `512`-token prefill (`562/562` hot NVFP4 slots preserved), L2-fused AVX2 cold experts, `nl_coop.comp` `VK_KHR_cooperative_matrix` Tensor Cores for `batch >= 16`, and O(1) exact `roundEven` E4M3 quantization — lifting 4.2K Lightning prefill to **`305.1 tok/s` CLI / `346.8 tok/s` (`12.18 s`) `--serve`** (`2.24×–2.46×` faster than `M8.1`, GPU `fence_ms` cut `2.19×`).
- **Persistent Disk Sessions Across Cold Restarts (`M8.4`):** Atomic `NLSTATE1` `/v1/sessions` `save`/`load`/`delete` for Nemotron Lightning plus canonical 6-layer CPU/GPU KV packing — saving `4,290`-token conversations (`60.2 MiB`) in **`50 ms`** and resuming across full server restarts in **`29.86 ms`** (**`778×` faster** than re-prefill, bit-exact greedy parity, `99.35%` Turn 2 cache).

For Windows, Linux and macOS select the matching asset from [v1.13.0](https://github.com/Topurrra/vkllm/releases/tag/v1.13.0) and verify against `SHA256SUMS.txt`.

## Previous changes in v1.12.0

[Read the full v1.12.0 release notes](docs/releases/v1.12.0.md) and the [M0–M9 inference roadmap](docs/INFERENCE_ROADMAP_M0_M6.md).

- **Coalesced GPU Gather/Scatter-Combine & Wave MoE Prefill (`M7.3b`):** Added `ew.comp` `op=17` gather and bit-identical `op=18` indexed scatter-combine (`VKLLM_XP_GPU_PERM=1`, zero extra VRAM), direct `HOST_CACHED` IO pointers for CPU cold experts, overlapped CPU/GPU recording, and `2048`-token wave chunks for `E >= 256` — lifting RTX 4060 4.4K prefill to **`845.4 tok/s`** on `Qwen3-Coder-30B` (`+16.0%`, `local_recorded` **`27.67 → 0.50 GB`**, bit-identical greedy output) and **`802.1 tok/s`** on `Qwen3.6-35B` (`+34.6%`, `local_recorded` **`20.96 → 0.25 GB`**).
- **Dual-Queue DMA Promotion & Adaptive SoloSpec Prose Crossover (`M7.3a`, `M7.4`):** Dedicated per-slot Lightning DMA semaphores (`xfer_sem[2]`) with non-blocking mid-step fence polling pushed SoloSpec C refactor to a new RTX 4060 record of **`47.1 tok/s`** (**`10.0×` CPU**, `5.80 tok/round`), while `VKLLM_NL_SS_ADAPT=1` lifted SoloSpec hard novel prose **`28.4 → 35.8 tok/s` (`+26.1%`)**.
- **Web Studio Live Telemetry, Scoped SoloSpec & Extended Converters (`M7.4`):** Live `Prefill`, `Decode`, `TTFT`, `Cache %`, and `Draft` (`MTP`, `SoloSpec`, `Copy`, `Model`, `DFlash`, `Hybrid`) header pills across classic and Lightning turns (verified live at **`180 tok/s` prefill**, **`46.6 tok/s` decode**, `Draft Copy 59%` over 2,744 tokens); `SoloSpec` toggle scoped strictly to pinned Lightning `bee75962...` with a `vkllm.ini` directory guard on classic models; `Qwen2-MoE` / `Mixtral` converter fixes; and experimental `Nemotron-Labs-Cascade-3-30B-A3B` BF16 → NVFP4 v4 export.
- **Gated Memory Audit & Shared-Memory Safety (`M7.5`):** `MEMORY_AUDIT` (`discrete_8gb` / `uma_16gb`) emitted strictly under `--memory-report` (`0` lines otherwise) with a fail-closed 4 GiB shared-RAM reserve on UMA GPUs (`GPU_MEMORY valid=1`, `MEMORY_NATIVE match=1`).

For Windows, Linux and macOS select the matching asset from [v1.12.0](https://github.com/Topurrra/vkllm/releases/tag/v1.12.0) and verify against `SHA256SUMS.txt`.

## Previous changes in v1.11.0

[Read the full v1.11.0 release notes](docs/releases/v1.11.0.md) and the [M0–M7 inference roadmap](docs/INFERENCE_ROADMAP_M0_M6.md).

- **Native Nemotron Lightning `SoloSpec` + 19-tensor `LiteTree` (`M7.2`):** Live `--solospec DIR` greedy speculative decoding with `< 0.5 s` fast attach, 8-token register-tiled `nl_gemv32`/`nl_gemv`, 40-layer BF16 LoRA Vulkan masked draft + single-unpack multi-token AVX2 cold experts (`row_dot2_nvfp4_multi`), parallel 19-tensor `litetree-v2` `TreeHead` (`4..8`-node confidence-pruned tree), depth-grouped 52-layer Vulkan tree verification, and non-aliasing KV compaction — reaching **`45.8 tok/s`** warm decode (**`5.80 tok/round`**, `68.5%` acceptance, `561/561` warm NVFP4 slots preserved, `MEMORY_NATIVE match=1`, `GPU_MEMORY valid=1`).
- **Zero-thrash pipelined Vulkan Lightning & Smart Auto 40-layer MoE fix (`M7.1`):** Zipf warm-cache hysteresis (`12.0×` less promotion churn), ping-pong `aux_cmd`/`aux_fence` CPU/GPU cold-expert pipelining (`-52.6%` waits), on-GPU 131K greedy argmax (`4 B` D2H, `-59.6%` D2H), fused parallel CPU cold experts (`28.2–28.3 tok/s` DNS, `45.3 tok/s` AutoCopy coding), and Smart Auto `< 0` sentinel + opportunistic `repack_experts` shedding restoring `40/40` GPU layers + `1,637` hot slots on `Qwen3.6-35B-A3B`.

For Windows, Linux and macOS select the matching asset from [v1.11.0](https://github.com/Topurrra/vkllm/releases/tag/v1.11.0) and verify against `SHA256SUMS.txt`.

## Previous changes in v1.10.0

[Read the full v1.10.0 release notes](docs/releases/v1.10.0.md).

- **Default Vulkan INT8 `dp4a` & adaptive MoE prefill (`M5.3a`, `M5.4`):** 4-lane quarter-block coalesced signed INT8 `dp4a` + 4-slot sub-slice `qx_tab` promoted to default (`Qwen3-Coder-30B` `34.8 → 46.8 tok/s` `+34.5%`, `Qwen3.6-35B` `65.2 → 70.4 tok/s`, prefill up to `202.7 tok/s`), paired with lazy top-down warm-cache slot lending.
- **Zero-weight syntax drafting & Nemotron Lightning batched prefill / `T<=4` verify (`M5.3b`, `M6.1`, `M6.3`):** Code 2-gram, BPE identifier stem, and block-delta indentation drafting (`Qwen3-Coder-30B` `48.4 tok/s`, `Qwen3.6-35B` `78.2 tok/s` warm decode); Nemotron 3.5 Lightning batched Vulkan prefill (`31.8 → 63.7 tok/s` `2.00×`) + single-tile `T <= 4` speculative verify & on-device Mamba rollback (`42.8 tok/s` coding decode, `9.1×` over CPU), plus native 19-tensor `--solospec-check` and LoopRes `LR01` validation.
- **Multi-branch `SrvRadix` prefix tree & LPM serving (`M6.2`):** 16-node multi-branch KV/DeltaNet prefix tree cache active even with `--max-slots 1` (automatic interior branch-split materialization), condvar LPM request scheduling, and zero-malloc stack SSE (`Qwen3.6-35B` `--serve`: `557/579` prefix hit, **13.2× faster TTFT** `1.45 s → 0.11 s`, `69.6 tok/s` HTTP decode).
- **Cross-device memory reconciliation, UMA protection & Metal `V18` parity (`M6.4`):** Exact 0-byte `MEMORY_NATIVE` & 3D MoE `repack_experts` planned-vs-loaded matching, full 52-layer Vulkan Lightning `GPU_EVIDENCE` / `gpu_snapshot`, UMA 4 GiB shared-RAM reserve + zero-staging host-coherent uploads, and Apple Silicon Metal `V18` split-head Q8 score parity fix.

## Previous changes in v1.9.0

[Read the full v1.9.0 release notes](docs/releases/v1.9.0.md).

- **C23 + Clang ThinLTO primary toolchain:** Upgraded to `-std=c23` with LLVM Clang 19+ ThinLTO + LLD (4.4× faster builds, standalone static CRT on Windows, full 256-bit AVX2/AVX-VNNI codegen, +4% to +8% faster prefill/decode over GCC 16).
- **Hybrid Vulkan & MoE acceleration (`M0–M5.2`):** Native pre-transposed `WT_RP_*` on-disk layout (`+0 GB` RAM), Vulkan O(1) Virtual KV + workspace lending, 32-lane warp subgroup shaders, direct GGUF `Q4_K`/`Q6_K` Tensor Core prefill, persistent warm hot-expert cache sidecars (`M5.1`), universal zero-VRAM `AutoCopy` drafting, and GPU external neural draft + Hybrid `AutoCopy` (`M5.2`).
- **Expanded models & zero-Python converter:** Full 52-layer Vulkan engine for **Nemotron 3.5 Lightning 30B NVFP4**, **Qwen3-MoE** (`Qwen3-Coder-30B-A3B`), **Superintelligence-1 (73M)** GGUF/HF Value-Residual support, streaming native C23 `--convert` for `.gguf` and `.safetensors`, and real-black **Web Studio** (`--serve`) with 1-click HuggingFace browse/download progress, hot-swappable target/draft models, base64 Vision, and local Speech routes.
- **Setup, Smart Auto & native services:** Per-model `--setup` profiles, `--auto --dry-run` memory-aware planning, direct dense Llama-3/Qwen3/LFM2/LFM3 GGUF loading, and experimental FlashHead, FastConformer, GigaAM, and OmniVoice listeners ([Native services](docs/NATIVE_SERVICES.md)).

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
| Superintelligence 1 | 73M dense Value-Residual reasoning model (GGUF & HF `.safetensors`) |
| [SoulX-FlashHead Lite and Pro](docs/FLASHHEAD.md) | Portrait and speech to video with sound, experimental |
| [Georgian FastConformer](docs/ASR.md) | Experimental native AS01 and AS02 utterance recognition with CPU and optional Vulkan projections |
| [GigaAM Multilingual v2](docs/GIGAAM.md) | Experimental full-utterance transcription for explicit Georgian, English or Russian |
| [OmniVoice Georgian](docs/OMNIVOICE.md) | Experimental text-to-speech with the default instructed voice and a 24 kHz WAV decoder |
| [English and Russian Nemotron ASR](docs/SHERPA.md) | Optional Sherpa-ONNX 2.0.3 CPU library and pinned INT8 bundle |

Sizes, RAM needs and which to pick: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#which-model), [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md).

Experimental paths include [Nemotron Lightning CPU chat](docs/NEMOTRON_LIGHTNING.md), [direct dense Qwen3 and Llama-3 GGUF](docs/PHASE_B.md#w23--gguf), [calibrated dense quantization](docs/QUANT_MIX.md) and a [local read-only agent host](docs/LOCAL_AGENT.md).

Nemotron Lightning and DiffusionGemma use native version 4 `.vklm` files. Convert and run them with the standard `-m MODEL.vklm` flow. Lightning starts interactive chat by default. DiffusionGemma takes one user turn. See the [full guide](docs/FULL_GUIDE.md#nemotron-lightning-and-diffusiongemma).

## Portrait animation (experimental)

Use a current build with `--animate --help`. With the [three required checkpoints](docs/FLASHHEAD.md#convert-existing-weights) under `.\models`, run these commands from the checkout.

```powershell
python tools/convert.py --flashhead-dir .\models flashhead-lite.vklm
.\vkllm.exe --animate -m flashhead-lite.vklm --portrait portrait.png --audio speech.wav --video reply.avi --gpu auto
```

Put `--animate` first. Use a centered PNG or JPEG, a PCM16 WAV up to 35 seconds and a new AVI filename. Version 5 supports Lite (`FH01`, LTX) and Pro (`FH02`, Wan). Select Pro during conversion with `--fh-variant pro`. Use `--gpu 0` for CPU only. `--auto --diagnostics` reports device and memory decisions without rendering.

### Native video and speech services

The same executable now hosts [binary HTTP endpoints](docs/NATIVE_SERVICES.md). Each command starts its own process. The chat server remains available with plain `--serve`.

~~~powershell
.\vkllm.exe --animate --serve -m flashhead-lite.vklm --host 127.0.0.1 --port 8091 --persistent --timeout 1800
.\vkllm.exe --transcribe --serve -m ka-conversation.vklm --language ka --host 127.0.0.1 --port 8092
.\vkllm.exe --transcribe --serve -m gigaam.vklm --language en --port 8092
.\vkllm.exe --synthesize --serve -m omni-ka.vklm --port 8093
~~~

FlashHead serves AVI without Python. Supply FFmpeg for MP4. Keep the [Python wrapper](tools/flashhead_server.py) for comparison. Speech and native video HTTP are experimental and await owner parity and timing. Choose one recognizer per port. [Convert a local GigaAM or OmniVoice checkpoint](docs/NATIVE_SERVICES.md#native-gigaam-and-omnivoice) to `.vklm` once. Both run in the executable with CPU and optional Vulkan projections.

The [local deployment guide](docs/VIDEO_DEPLOYMENT.md) covers synchronized clip streaming, original-audio fallback, supervision, licensing and versioned installation. Keep Lite out of commercial deployments pending clearance for its LTX decoder. Pro, streaming and device performance await owner validation.

The video plays at 512 × 512 and 25 frames/s. One [Intel UHD 620 owner run](docs/FLASHHEAD.md#owner-baseline-on-intel-uhd-620) took 20 min 30 s to render 0.96 seconds. The current build adds stage progress, [optional Vulkan operations](docs/FLASHHEAD.md#progress-and-optional-acceleration) (`--fast`), separate `--fp16` arithmetic and a [persistent loopback server](docs/FLASHHEAD.md#keeping-a-model-and-portrait-loaded). Speed and quality with these options still need comparison.

## Quick start (Windows)

1. **Program.** Save `vkllm-windows-x64.exe` as `bin\vkllm.exe` or `vkllm-windows-arm64.exe` as `bin\vkllm-arm64.exe`. Create the folder if needed. You can also run `build.bat` with a Visual Studio Native Tools Command Prompt or MinGW-w64 UCRT GCC. For a local build use `.\vkllm.exe` in the examples.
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
make                 # Linux CPU + Vulkan
make CC=clang GPU=0  # macOS Apple Silicon CPU build
./vkllm -m qwen3.5-4b.vklm
```

On macOS install the Xcode Command Line Tools. The [Apple Silicon guide](docs/MACOS_WORKFLOWS.md) covers the CPU build, opt-in partial Metal offload and optional Vulkan portability build. Runtime parity is pending. Linux needs GCC and `libdl`. More: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#linux-and-macos).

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

For the classic text and decision routes, copy `vkllm-example.ini` to `vkllm.ini`. Use `--name value` with underscores changed to dashes to override a setting. `vkllm --show-config` prints effective values. The table gives classic defaults. Native v4 has a smaller option set, and [animation settings](docs/SETTINGS.md#portrait-animation) are separate.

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

If your INI already selects a text model, run `vkllm --auto` for a fresh session or `vkllm --auto-optimize` to see suggested changes and exit. Both leave your files intact.

**Existing users:** `--auto` now takes only the model and library location from the INI. Pass any required overrides explicitly, including `--gpu 0` for CPU-only use. Launch without Auto to keep your saved settings. See [Smart Auto modes](docs/SETTINGS.md#smart-auto-for-text) for previews, temporary files and saving.

Use `--pull REPO[:FILE]` for compatible text catalogs like the examples below. It downloads the selection into `models/<repo-name>/` and can load it like `-m`. Use the [FlashHead converter or launcher](docs/FLASHHEAD.md) for portrait animation.

```
bin\vkllm.exe --pull Topurrra/Qwen3.5-4B-VKLM                      # download once, then chat
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM --auto --serve    # picks Q4 / IQ2mix for this PC
bin\vkllm.exe --pull Topurrra/Qwen4-35B-A3B-VKLM:Qwen4-35B-A3B-Heretic-Q3.vklm --pull-only    # a named file, download only
```

It uses the Hugging Face CLI (`hf`) or `curl`; vkllm has no networking code of its own. Rules per GPU size, the RAM plan and more: [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md#autopilot---auto-and-one-command-download---pull).

Use `--auto --forecast -m MODEL` for a strictly offline CPU plan. Native target-pass estimates cover eligible dense Qwen3.5/3.6 and Qwen4 MoE. `--forecast-json` emits `vkllm.forecast/v1`. It does not inspect the GPU, fetch models, or predict committed speed without matched observations. See [forecast and owner validation](docs/FULL_GUIDE.md#wave-8-forecast-and-owner-validation). For opt-in, matched timings from eligible real runs, set `--latency-history on`. See [Wave 9 owner comparisons](docs/FULL_GUIDE.md#wave-9-matched-owner-comparisons).

## Local Server (`--serve`)

`bin\vkllm.exe -m qwen3.5-4b.vklm --serve` starts an HTTP server on `127.0.0.1:8080` (`--serve 0.0.0.0:9000`, `--port N`, `--host ADDR`). It speaks the **OpenAI** and **Anthropic** APIs for supported chat models. JEV models use the decision API. [Portrait animation](docs/FLASHHEAD.md#loopback-api) has its own service on port 8091.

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

For provenance, licensing and checksum guidance see [sharing model packages](docs/MODEL_DISTRIBUTION.md).

- **[Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM)** offers `Qwen3.5-4B-Heretic` Q4 (about 3.1 GB) and an optional DFlash draft.
- **[Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM)** offers `Qwen4-35B-A3B-Heretic` in `Q4` (32.7 GB), calibrated `Q3` (28.7 GB) and `IQ2mix` (26.8 GB) plus an optional DFlash2 draft.

These are file sizes. Memory use also depends on placement, context, caches, workspaces, drafts and available device memory.

By hand: `hf download Topurrra/Qwen3.5-4B-VKLM --local-dir models/qwen3.5-4b`, then `bin\vkllm.exe --model models/qwen3.5-4b/Qwen3.5-4B-Heretic-Q4.vklm`.

## More

- [docs/FULL_GUIDE.md](docs/FULL_GUIDE.md): the long guide (which model, tools / MCP, control vectors and Heretic models, DFlash, GPU, key/value cache, Llama-style and Gemma 4 models, Inkling-2-Mini, testing, file list).
- [docs/SETTINGS.md](docs/SETTINGS.md): every setting, command-line option and environment variable.
- [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md): model support matrix.
- [Shared architecture and special cases](docs/UNIVERSAL_ARCHITECTURE.md) lists reusable engine features, current limits and proposed changes.
- Tests: `tests/run_tests.sh` (Linux / WSL: needs torch + transformers), `python tests/test_asym.py`, `python tests/test_dflash_gpu.py EXE MODEL DRAFT`.
- Earlier GPU text measurements used an NVIDIA RTX 4060. Vulkan support varies by operation, driver and device. For a CPU comparison use `gpu_layers = 0` for text or `--gpu 0` with `--animate`.
