# Supported Models in `vkllm`

This file tracks every model family supported by **`vkllm`** and what features work on each. Update this table whenever a new model or backend capability is added.

---

## Currently Supported

| Model Family | Variants / Examples | CPU | Vulkan GPU | Tensor Core Prefill | Speculative Decoding | Extra Features | Pre-converted (`.vklm`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **Qwen4-35B-A3B** *(MoE + DeltaNet + Engram)* | Base, Heretic, Swift | Yes | Yes *(40 dense + hot-expert cache)* | Yes *(16+ tok)* | MTP + DFlash2 | SSD Engram, Vision, Control Vectors, Q4 / KF4 / Q3 / IQ2mix | [Topurrra/Qwen4-35B-A3B-VKLM](https://huggingface.co/Topurrra/Qwen4-35B-A3B-VKLM) |
| **Qwen3.5 / Qwen3.6** *(Dense & MoE)* | `0.8B`, `2B`, `4B`, `9B`, `27B`, `35B-A3B` (Base / Heretic) | Yes | Yes | Yes *(16+ tok)* | MTP + DFlash | Vision, MCP Tools, Control Vectors, KF4 (`--dense kf4`, CPU decode) | [Topurrra/Qwen3.5-4B-VKLM](https://huggingface.co/Topurrra/Qwen3.5-4B-VKLM) |
| **JEV (Decision Models)** | `autotrust/JEV-9B` (`Qwen3.5-9B` + merged LoRA + decision head) | Yes | Yes | Yes *(all decisions)* | N/A *(single-pass)* | `--decide` JSON probabilities (`noul`, `choice`, `score`) | [Topurrra/JEV-9B-VKLM](https://huggingface.co/Topurrra/JEV-9B-VKLM) |
| **Inkling-2-Mini** *(looped MoE, 26B)* | `inkling2_loop`: `OBLITERATUS/Inkling-2-Mini-OBLITERATED` (IQ4_NL GGUF) | Yes | Yes *(all 24 layers per pass: dense part + hot-expert cache; prompt chunks stream their routed experts, grouped per expert)* | Yes *(16+ tok: dense matmuls + the prompt chunk's routed experts, streamed and grouped)* | None | GGUF import (`convert.py --gguf`, native IQ4_NL weights), per-visit KV + conv state, attention residuals, relative-position attention with sinks, SiTU MoE, Inkling chat template, `ink_passes` (loop-core depth, e.g. 4 = Inkblot-2-mini) | — |
| **Llama-style dense** *(`LlamaForCausalLM`, `MistralForCausalLM`)* | `MiniCPM5-1B` / `-2B`, Llama 3.x (`3.2-1B-Instruct` tested), SmolLM2 (`135M`, `1.7B` tested), TinyLlama-1.1B-Chat (tested), Llama 2 / Mistral 7B (tokenizer and chat format tested, weights not run) | Yes | Yes *(all layers; long-context decode split over the positions)* | Yes *(16+ tok)* | SoloSpec *(two-pass; `--solospec-adapter` sidecar, CPU draft)* | Tied embeddings, q/k/v/o + MLP biases, `rope_scaling` default / linear / llama3 / yarn / dynamic / longrope, sliding-window attention (Mistral), SentencePiece tokenizers, ChatML / Llama-3 / Mistral / Llama-2 / Zephyr chat formats (+ default system prompt), tools (MCP) in the MiniCPM5 and Llama 3.1+ formats, `draft_model` = a small `.vklm` of the same family, `kv_type`, `--serve`; no Mistral `[TOOL_CALLS]`, no Gemma / Unigram tokenizers | — |
| **Gemma 4** *(text path; `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` / `gemma4_unified`)* | `E2B` and `12B` (both tested on real weights), `E4B` and `31B` (same code paths: tiny-model tests only) | Yes | Yes *(all layers; split long-context attention; partial offload keeps shared caches together)* | Yes *(16+ tok)* | None | Sliding (512 / 1024) + global layers with 512-wide heads and proportional RoPE, unscaled attention, q/k/v norms, post norms + layer scalar, GELU MLP, logit soft-cap, keys = values (12B / 31B), per-layer embeddings + shared KV (E-models), SentencePiece-style BPE, `<|turn>` chat with `effort = on` thinking (`reasoning_content`), `kv_type` (prefer f16 / q8), `--serve`; no vision / audio, no tools, no 26B-A4B (MoE), no GGUF | — |
| **MiniCPM5-15B** *(MoE, full attention)* | `MiniCPM5-15B-A2.5B` | Yes | Yes *(28 layers' dense part + hot-expert cache)* | Yes *(16+ tok)* | None *(the model has no MTP / draft layer)* | Sigmoid router + score bias + routed scale, dense layer 0, no q/k norm, ungated shared expert | — |

---

## In Progress / Next Up

| Model | Architecture | Target Support |
| :--- | :--- | :--- |
| **Inkling-2-Mini** *(prompt speed on the GPU)* | `inkling2_loop` | Done ✅: a prompt chunk's routed experts stream to the GPU and run grouped per expert (`moe_prefill_gpu` / `moe_prefill_min`, placement depends only on the router); `ink_passes` overrides the loop-core depth (4 = Inkblot-2-mini). Remaining: tune the attention / f32 controller kernels |

---

## Converting Any Supported Model

```powershell
python tools\convert.py --download Qwen/Qwen3.5-4B qwen3.5-4b.vklm --dense q4
```

Llama-style models (`LlamaForCausalLM`) convert the same way:

```powershell
python tools\convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8
python tools\convert.py --download meta-llama/Llama-3.2-3B-Instruct llama-3.2-3b.vklm --dense q4   # gated: hf auth login first
```

Inkling-2-Mini is converted from its llama.cpp GGUF (there are no Hugging Face safetensors for the abliterated model):

```powershell
python tools\convert.py --gguf Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf --experts iq4nl --dense iq4nl inkling-2-mini-q4.vklm
```

Or from a local Hugging Face folder (`--hf-dir`):

```powershell
python tools\convert.py --hf-dir path\to\hf_model model.vklm --dense q4
```
