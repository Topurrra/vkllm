# vkllm Model Lab Roadmap (`ML0`–`ML5`)

> **Goal:** Turn `vkllm` from a fast local inference engine into a complete, zero-Python-overhead **Model Lab** for measuring, steering, abliterating, merging, adapting, quantizing, and post-training local LLMs — combining native C23 weight surgery on your workstation with a clean Google Colab GPU bridge for QLoRA fine-tuning and RL (`DPO` / `GRPO`).

---

## 1. Existing Primitives & Shipped Model Lab Stack (`v1.20.0`)

All six Model Lab waves (`ML0`–`ML5`) are now implemented and verified in `v1.20.0`, built directly on top of `vkllm`'s native C23 + Vulkan engine:

| Capability | Existing CLI / Engine Surface | Status in `v1.20.0` |
|---|---|---|
| **Activation Steering (Control Vectors)** | `--extract-vector` (0-extra-RAM contrast-pair SVD direction extractor -> `.gguf` / `.cvec`) & `--control-vector PATH[:SCALE]` across dense, MoE, Qwen4 Hyper-Connections, Inkling-2, and Nemotron Lightning | Shipped (`P2.1`, `P2.4`) |
| **Calibration & Quantization / Requantization** | `--imatrix-out`, `--dense-imatrix-out`, `--convert --quant q2|tq2|q3|q4|kf4|q8 --hadamard`, `--requant`, Hadamard 2-bit trellis (`WT_Q2_HAD`), MXFP4 (`WT_MXFP4`) | Shipped (`P2.2`, `P2.3`, `P3.1`) |
| **Low-Rank Adapter Plumbing** | `SoloSpec` rank-decomposed delta projection machinery in `src/model.c` & `src/gpu_vk.c` | Shipped (Nemotron-scoped) |
| **Streaming `.safetensors` / `.vklm` I/O** | Memory-mapped shard reader/writer (`src/convert.c`) converting 30B–422B models without FP16 RAM blowups | Shipped (`P3.2`) |
| **Model Lab Eval Gate (`ML0`)** | `--eval` deterministic sliding-window FP64 PPL, coding/JSON/tool micro-suite, `<think>` meter, over-refusal probe, and `--eval-baseline` delta card | **Shipped (`ML0`)** |
| **Weight-Space Surgery & Abliteration (`ML1`)** | `--abliterate` (auto Cohen's `d` layer selection + post-norm-compensated orthogonalization) & `--bake-vector` (`--mode add\|project\|scale`, exact FP32 residual bias or matrix bake) | **Shipped (`ML1`)** |
| **Universal Runtime LoRA & Streaming Bake (`ML2`)** | `--lora PATH[:SCALE]` (up to 4 stacked PEFT `.safetensors` / GGUF adapters on CPU & Vulkan GPU + `/v1/settings` live hot-swap) & `--merge-lora` streaming `.vklm` fusion | **Shipped (`ML2`)** |
| **Streaming Model Merging & Franken-Models (`ML3`)** | `--merge RECIPE.json -o OUT.vklm` (or direct `--method linear\|slerp\|task\|ties\|dare-ties\|dare-linear\|passthrough`, Franken-layer stacking, MoE `expert_splices`, `lab.provenance`) | **Shipped (`ML3`)** |
| **Auto Mixed-Bit Quant & Web Studio Model Lab (`ML4`)** | `--convert` / `--requant` `--vram-target 8G` / `--size-target` sensitivity-guided knapsack (`QDIMAT01`/`QIMAT01` + auto `HAD64`), live CPU/GPU `--control-vector` & `--lora` sliders (`/v1/settings`), `/v1/models/lab` SSE workflows, and Before/After Eval Scorecards | **Shipped (`ML4`)** |
| **Local Rollout Engine & Colab QLoRA / RL Bridge (`ML5`)** | `--rollout PROMPTS.jsonl -o OUT.jsonl --n 4 --format grpo\|dpo\|sft [--verify-cmd CMD]` (continuous-batched `T <= 8` + prefix-snapshot decode), Web Studio **Rollouts** tab, and `tools/colab/vkllm_model_lab.ipynb` (Unsloth 4-bit QLoRA SFT / TRL DPO / GRPO -> PEFT LoRA) | **Shipped (`ML5`)** |
| **Web Studio Control Plane** | `--serve` interactive Preact UI (`ui/src/*`) with library scanning, download/convert modals, 5-tab Model Lab, live SSE streaming, and `/v1/settings` | Shipped (`v1.20.0`, `ML4` + `ML5`) |

---

## 2. Mapping All 8 Model-Improvement Techniques to Waves `ML0`–`ML5`

| # | Technique | Target Wave | Where It Runs | Core Deliverable |
|---|---|---|---|---|
| 1 | **Fine-Tuning (SFT / QLoRA)** | `ML5` | Google Colab GPU + local `vkllm` | `tools/colab/vkllm_model_lab.ipynb` (Unsloth QLoRA) -> `.safetensors` / LoRA / `.vklm` |
| 2 | **Weight-Space Programming** | `ML1` | Native C23 (`vkllm`) | `--bake-vector` permanent rank-1 weight folding with `0` runtime overhead |
| 3 | **Abliteration** | `ML1` | Native C23 (`vkllm`) | `--abliterate` automated multi-layer orthogonalization (`W' = W - (W r) r^T`) |
| 4 | **Quantization & Requantization** | `ML4` | Native C23 (`vkllm`) | `--convert --vram-target 8G --imatrix CAL.imat` Hessian-guided mixed-bit allocation |
| 5 | **LoRA (Runtime + Merged)** | `ML2` | Native C23 (`vkllm`) | `--lora PATH[:SCALE]` (PEFT `.safetensors` / GGUF) + `--merge-lora` streaming bake |
| 6 | **Model Merging ("Franken-Models")** | `ML3` | Native C23 (`vkllm`) | `--merge RECIPE.json` streaming Linear / SLERP / TIES / DARE-TIES / layer-stacking |
| 7 | **Activation Steering (Control Vectors)** | `ML1` + `ML4` | Native C23 + Web Studio | Already shipped (`--extract-vector`, `--control-vector`); add baking (`ML1`) + live UI sliders (`ML4`) |
| 8 | **Reinforcement Learning (GRPO / DPO)** | `ML5` | Local `vkllm` rollouts + Colab GPU | `vkllm --rollout` local candidate + deterministic test/judge scorer -> Colab DPO/GRPO |

---

## 3. Dependency Graph

```mermaid
flowchart LR
    ML0["ML0: --eval Quality & Speed Gate"]
    ML1["ML1: Weight-Space Programming & --abliterate"]
    ML2["ML2: Universal --lora & --merge-lora"]
    ML3["ML3: Streaming --merge (Franken-Models)"]
    ML4["ML4: Auto Mixed-Bit Quant & Web Studio Lab"]
    ML5["ML5: --rollout + Colab QLoRA / DPO / GRPO"]

    ML0 --> ML1
    ML0 --> ML2
    ML0 --> ML3
    ML1 --> ML4
    ML2 --> ML4
    ML3 --> ML4
    ML2 --> ML5
    ML0 --> ML5
```

Recommended execution order: **`ML0` -> `ML1` -> `ML2` -> `ML3` -> `ML4` -> `ML5`**.

---

## 4. Phased Roadmap & Acceptance Criteria

### Wave ML0 — Deterministic `--eval` Quality & Safety Gate (Shipped)
**Why first:** Without an automated, reproducible before/after measurement gate, weight surgery, abliteration, merges, and aggressive 2/3-bit quants can silently degrade reasoning or tool calling.

- **CLI Surface (Shipped):**
  - `vkllm --eval -m MODEL.vklm [--eval-ppl CORPUS.txt] [--eval-window 512] [--eval-suite all|ppl,coding,json,think,refusal] [--eval-baseline BASE.json] [--eval-out REPORT.json]`
- **Core Capabilities:**
  - **Sliding-Window Perplexity (`PPL`):** Deterministic chunked NLL/PPL over a compact bundled or user-supplied text/code corpus with exact token count and `tok/s` timing.
  - **Coding & Tool-Call Micro-Suite:** Fixed-seed (`--seed 42 --temp 0`) prompts checking JSON schema validity, tool-call syntax, and concise code correctness.
  - **`<think>` Budget & Refusal Meter:** Measures average reasoning token count and benign vs. over-refusal rate so steering and abliteration changes are quantified directly.
  - **Delta Report:** Compares `--eval-baseline` vs. candidate and emits a compact JSON + Markdown delta table (`PPL delta`, `tool pass %`, `avg think tokens`, `refusal %`, `decode tok/s`, `VRAM GB`).
- **Acceptance Criteria:**
  - Runs deterministically across dense, MoE, and hybrid attention/DeltaNet models with `0` Python dependencies.
  - Produces repeatable PPL within `< 0.001` across consecutive runs on the same hardware.

---

### Wave ML1 — Weight-Space Programming & Native Abliteration (`#2`, `#3`, `#7`) (Shipped)
**Why next:** Builds directly on the shipped `--extract-vector` (`P2.4`) contrast-pair SVD pipeline and gives immediate, zero-overhead permanent model edits on local `.vklm` files.

- **CLI Surface (Shipped):**
  - `vkllm --abliterate -m MODEL.vklm -o OUT.vklm [--preset refusal|concise-think] [--pos POS.txt --neg NEG.txt] [--layers auto|10-28] [--strength 1.0] [--save-cvec VEC.gguf] [--imatrix CAL.imat]`
  - `vkllm --bake-vector VEC.gguf[:SCALE] [...] -m MODEL.vklm -o OUT.vklm [--mode add|project|scale] [--layers FIRST-LAST] [--imatrix CAL.imat]`
- **Core Capabilities:**
  - **Automated Multi-Layer Direction Selection:** Scores each layer's contrast-pair separation (refusal, sycophancy, overthinking, verbosity) and selects optimal layer ranges automatically unless `--layers` is pinned.
  - **Residual-Writing Orthogonalization (`--abliterate`):** Projects out the target unit direction `r` from residual-writing matrices (`self_attn.o_proj` and `mlp.down_proj` / MoE expert `down_proj`) via `W' = W - strength * (W r) r^T`.
  - **Permanent Steering Baking (`--bake-vector`):** Folds one or more `--control-vector` directions into `.vklm` weights (dequantize block -> apply directional update -> imatrix-aware re-pack) across `WT_Q4`, `WT_KF4`, `WT_Q8`, `WT_Q2_HAD`, and `WT_MXFP4`.
- **Acceptance Criteria:**
  - Output `.vklm` runs with **0% runtime latency overhead** and `0` extra VRAM compared to the unedited base model.
  - `--eval` confirms target behavior shift (e.g., refusal drop or `<think>` token reduction) while keeping `PPL` drift within `< 0.15` on the calibration corpus.

---

### Wave ML2 — Universal Runtime LoRA & Streaming LoRA Baking (`#5`) (Shipped)
**Why:** Unlocks the entire ecosystem of community and user-trained HuggingFace PEFT / GGUF LoRA adapters on both dense and MoE models — either hot-swapped live in `--serve` or baked permanently into `.vklm`.

- **CLI & Server Surface (Shipped):**
  - Runtime (repeatable up to 4): `vkllm -m MODEL.vklm --lora ADAPTER_DIR[:SCALE] [--lora ADAPTER2.gguf[:SCALE]]`
  - Eval with LoRA: `vkllm --eval -m MODEL.vklm --lora ADAPTER_DIR[:SCALE] --eval-baseline base.json`
  - Permanent streaming bake: `vkllm --merge-lora -m BASE.vklm ADAPTER_DIR[:SCALE] [...] -o OUT.vklm [--imatrix CAL.imat]`
  - Live `--serve` hot-swap: `POST /v1/settings` with `{"lora": "ADAPTER_DIR:1.0"}` or `{"lora_scales": [0.5]}` (zero base-model reload)
- **Core Capabilities:**
  - **PEFT `.safetensors` + GGUF LoRA Loader:** Parses `adapter_config.json` (`r`, `lora_alpha`, `target_modules`) and `adapter_model.safetensors`, mapping `q/k/v/o_proj` and `gate/up/down_proj` onto `vkllm` layer layouts (generalizing the existing `SoloSpec` low-rank delta path).
  - **Multi-Adapter Hot-Swap in `--serve`:** Attach, toggle, or adjust adapter scales via `/v1/settings` without reloading base weights.
  - **Streaming C23 `--merge-lora`:** Fuses `W + (alpha / r) * scale * (B @ A)` tensor-by-tensor directly into `.vklm` blocks with bounded RAM (`< 2 GB` scratch even for 30B–95B models).
- **Acceptance Criteria:**
  - Runtime `--lora` and baked `--merge-lora` match within expected quantization tolerance on `--eval` logits/PPL.
  - Supports stacking at least 2 simultaneous LoRA adapters with independent scales.

---

### Wave ML3 — Streaming C23 Model Merging / "Franken-Models" (`#6`) (Shipped)
**Why:** Standard Python merge tools (`mergekit`) frequently require 64–128 GB RAM to hold multiple FP16 checkpoints. `vkllm` streams tensors one chunk/layer at a time directly from mmap'd `.vklm` or HuggingFace `.safetensors` shards into a quantized `.vklm` with `< 256 MB` scratch RAM.

- **CLI Surface (Shipped):**
  - Recipe mode: `vkllm --merge RECIPE.json -o OUT.vklm [--quant q4|kf4|iq4nl|q3|q2|tq2|q8|f32] [--hadamard] [--imatrix CAL.imat]`
  - Direct CLI shorthand: `vkllm --merge --method linear|slerp|task|ties|dare-ties|dare-linear|passthrough [-b BASE.vklm] MODEL_A[:W] MODEL_B[:W] [...] -o OUT.vklm [--slerp-t 0.5] [--density 0.5] [--seed 42]`
- **Supported Merge Algorithms:**
  - **Linear / Weighted Average** (`sum(w_i * T_i)`)
  - **SLERP** (Spherical Linear Interpolation per row with scalar `t`, layer-depth `t_curve`, and `filter_overrides`)
  - **Task Arithmetic** (`base + lambda * sum(w_i * (M_i - base))`)
  - **TIES, DARE-TIES & DARE-Linear** (Quickselect magnitude trimming, stateless SplitMix64 Bernoulli drop + rescale, consensus sign election, disjoint merge — bit-exact across thread counts)
  - **Passthrough Layer Stacking ("Franken-Dense" / "Franken-MoE") & `expert_splices`:** Slice and re-index layer ranges from compatible checkpoints (updating `C_LAYERS` and per-layer `layer_types`), optionally splice domain-specialist MoE experts + router rows, un-rotate Hadamard inputs cleanly, and embed UTF-8 JSON provenance (`lab.provenance`).
- **Acceptance Criteria:**
  - Merges two 30B models into a quantized `.vklm` within `< 12 GB` peak RAM.
  - Deterministic output checksum for identical recipe + seed, verified by `--eval`.

---

### Wave ML4 — Auto Mixed-Bit Quantization & Web Studio Model Lab UI (`#4`, `#7`) (Shipped)
**Why:** Makes advanced quantization and model surgery effortless to drive visually without memorizing long CLI flags.

- **Engine Capability (`--vram-target` / `--size-target` Auto Mixed-Bit Quant — Shipped):**
  - `vkllm --convert SRC_DIR OUT.vklm --vram-target 8G [--size-target 6.4G] [--imatrix CAL.imat] [--dense-imatrix DCAL.dimat]`
  - `vkllm --requant IN.vklm OUT.vklm --vram-target 8G [--size-target 6.4G] [--imatrix CAL.imat] [--dense-imatrix DCAL.dimat]`
  - Uses per-tensor sensitivity scores from `QDIMAT01` (`--dense-imatrix-out`), `QIMAT01` (`--imatrix-out`), sampled weight RMS/crest outlier energy, and architectural role priors to solve a greedy marginal-distortion/byte knapsack under the target VRAM/file budget — keeping sensitive attention, router, shared-expert, and `lm_head` tensors at `Q8`/`KF4`/`Q4` while compressing insensitive FFN/expert blocks to `Q3`/`Q2A` (+ automatic `HAD64` outlier rotation and `lab.provenance` metadata).
- **Web Studio (`--serve`) Model Lab Tab & Live Steering Controls (Shipped):**
  - **Live Steering & LoRA Sliders:** Attach, detach, and adjust `--control-vector` (scale `-2.5..+2.5`, `project` vs `add`) and `--lora` scales live on CPU and Vulkan GPU via `/v1/settings` with zero base-model reload (`< 20 ms`).
  - **1-Click Surgery, Auto-Quant & Eval Jobs (`/v1/models/lab`):** Launch `--eval`, `--extract-vector`, `--abliterate`, `--bake-vector`, `--merge-lora`, `--merge` (SLERP / Linear / TIES / DARE-TIES / Franken-Layers), and `--requant --vram-target` in background SSE jobs with cancel support.
  - **Before/After Eval Scorecards:** 6-metric visual diff (`PPL`, `Coding`, `JSON & Tools`, `<think>` budget, `Over-refusal`, `Decode speed`) with baseline pinning and saved report history.
- **Acceptance Criteria (Verified):**
  - On `Qwen3-0.6B-q8.vklm`, `--size-target 527.5M` (`527.27 MB`, smaller than uniform Q3 `527.47 MB`) achieved **`PPL = 33.2561`** vs uniform Q3 **`PPL = 61.4274`** (**-28.17 PPL better** and **+65% faster prefill**), and `--vram-target 500M` (`424.94 MB`) achieved **`PPL = 41.9784`**.
  - Web Studio Model Lab tab completed an end-to-end live steering (`27 layers active`) + baseline & steered `--eval` scorecard diff workflow in the browser with 0 console/CSP errors.

---

### Wave ML5 — Local Rollout Engine + Google Colab Fine-Tuning & RL Bridge (`#1`, `#8`) (Shipped)
**Why:** Training gradients (QLoRA SFT, DPO, GRPO) need 16–80 GB GPU VRAM best offloaded to Google Colab, while generating rollouts and running local unit-test / deterministic verifiers is fast and free on your workstation with `vkllm`.

- **Local Side (`vkllm --rollout` & Web Studio Rollouts Tab — Shipped):**
  - `vkllm -m MODEL.vklm --rollout PROMPTS.jsonl -o ROLLOUTS.jsonl --n 8 --temp 0.8 --format grpo|dpo|sft [--verifier auto|json|number|contains] [--verify-cmd "python grade.py"]`
  - Uses `T = min(N, 8)` continuous-batched decode (`model_cont_batch_ok` + `model_decode_batch`) or shared-prefix snapshots (`model_snap_take` / `model_snap_restore`) to sample `N` completions per prompt with deterministic SplitMix64 sampling, scores them via built-in rubrics or external `--verify-cmd`, and emits TRL/Unsloth-ready **GRPO** (`completions`, `rewards`, `advantages`), **DPO** (`prompt`, `chosen`, `rejected`), or **SFT** (`messages`) JSONL datasets.
  - Also available in Web Studio (**Model Lab → Rollouts**) via `POST /v1/models/lab` (`op: "rollout"`, built-in verifiers only for zero-RCE safety).
- **Colab Side (`tools/colab/vkllm_model_lab.ipynb` — Shipped):**
  - Single-click Google Colab notebook supporting **Unsloth 4-bit QLoRA SFT**, **TRL DPO**, and **TRL GRPO** on T4 / L4 / A100 GPUs with `load_vkllm_rollouts()` auto-adaptation across `grpo`/`dpo`/`sft` JSONL and matched deterministic reward functions.
  - Exports PEFT LoRA (`vkllm_lora_adapter.zip` -> `vkllm --lora` / `--merge-lora`) or merged 16-bit `.safetensors` (`vkllm --convert --vram-target 8G`).
- **Acceptance Criteria (Verified):**
  - Verified `vkllm --rollout` on `Qwen3-0.6B-q8.vklm` across `grpo` (`299.4 tok/s`, mean reward `0.688`), `dpo` (`284.4 tok/s`, 4 pairs), `sft` (`285.5 tok/s`, 3 filtered traces), and `--verify-cmd` (`278.5 tok/s`, mean reward `1.000`).
  - Verified `tools/colab/vkllm_model_lab.ipynb` (`6/6` valid Python AST cells) loads and grades real `vkllm --rollout` JSONL outputs cleanly, and verified Web Studio **Model Lab → Rollouts** end-to-end (`228.7 t/s`, 0 console/CSP errors).

---

## 5. Safety & Quality Guardrails

1. **Never overwrite base models in place:** All surgery commands (`--abliterate`, `--bake-vector`, `--merge-lora`, `--merge`) require an explicit `-o OUT.vklm` output path.
2. **Embedded provenance metadata:** Every modified `.vklm` records its parent model hash, operation type, recipe/vector checksum, and `--eval` summary in `.vklm` metadata so variants stay traceable.
3. **Zero protected-file sprawl:** Keep Model Lab modules cleanly isolated behind narrow C23 interfaces (`src/eval.*`, `src/lab.*`, `tools/colab/*`) while preserving `vkllm`'s single-compiler C23 build and zero-Python core inference guarantee.
