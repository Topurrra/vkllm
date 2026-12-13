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
| Inkling-2-Mini 26B (IQ4_NL) | 14.9 GiB | none: **17.2 tok/s** on the GPU (CPU alone 15.3–15.9, llama.cpp CPU 16.5) | – | 0.5 GB dense + 0.8 GB caches + 3.3 GB expert cache | 80% of the experts still run on the CPU; prompt 59 tok/s on the GPU (CPU 52, llama.cpp CPU 86) |
| MiniCPM5-15B-A2.5B (Q4 experts, 8-bit dense) | 9.2 GB | none (the model has no draft layer): **36–42 tok/s** (CPU alone 34–36) | – | 5.0 GB (1.5 dense + 3.5 cache) | expert cache hit rate 58% after the first answer, 67–71% later; prompt 180–212 tok/s (CPU 140–163) |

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
| `--decide FILE` (`-` = stdin), `--decide-max-state N`, `--decide-debug` | JEV decision mode, see [Decision Mode](#decision-mode---decide-jev) |
| `--serve [HOST:PORT]`, `--port N`, `--host ADDR` | local HTTP server (OpenAI, Anthropic, JEV), see [Local Server](#local-server---serve); default `127.0.0.1:8080` |
| `--profile` | after each answer: where the time went (layers, GPU wait, CPU experts, expert cache hits, draft) |
| `--imatrix-out F --imatrix-file TEXT` | record expert input statistics for `requant.py --imatrix` (CPU) |
| `--config FILE`, `--show-config`, `--image FILE`, `--raw` | other settings file, print settings, attach a picture, no chat template |

Environment variables: `VKLLM_COOP=0` turns the tensor-core kernel off, `VKLLM_COOP_MIN=N` sets the smallest token count that uses it (default 16). For debugging: `VKLLM_GPU_PHASES=1|2|3` (GPU time per phase / kernel), `VKLLM_GPU_DEBUG=1`, `VKLLM_CHECK_CACHE=file` (keep the CPU scores of `--gpu-check`).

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
