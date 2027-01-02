# vkllm settings reference

## Local model library

To share a library across configurations, put a UTF-8 file named `vkllm-models.ini` beside the executable. It accepts one setting.

```ini
models_dir = D:\Models
```

Use any directory, including a path with spaces. On Linux, for example, use `models_dir = /mnt/models`. You can also set this key in the regular INI. From highest to lowest priority, the search root comes from `--models-dir DIR`, the active text INI, `VKLLM_MODELS_DIR`, then the executable's library file. An explicit empty value disables library lookup. Relative INI roots use the directory containing that INI. CLI and environment roots use the working directory. The optional library file still applies with `--config`. Without a root, setup and listing use the current directory only.

```powershell
.\vkllm.exe --list-models
.\vkllm.exe --setup -m family\model.vklm --dry-run
.\vkllm.exe -m model.vklm --auto
.\vkllm.exe --models-dir "E:\Shared Models" -m family\model.vklm
```

An absolute filename is used as supplied. An existing relative file in the working directory takes precedence, followed by a file beside the active config. Otherwise a bare filename must be unique across the library. Specify a path relative to the library root to disambiguate, or an absolute path to bypass search. Parent traversal is rejected during library search. Discovery skips links and junctions inside the tree and fails on incomplete scans, including paths deeper than 64 subdirectories. Keep unrelated folders outside the library. Model names are matched as filenames, without aliases or automatic downloads.

The same search works for text model, draft and SoloSpec file settings. `--recommend`, `--text-cpu` and native animation, transcription and synthesis accept `--models-dir` after the mode, or use the environment or library file. These dedicated modes ignore the text INI. Use explicit paths with `--identify`, `--solospec-check`, external speech libraries and converter tools. The download destination for `--pull` is independent.

## Smart Auto for text

| Goal | Command |
|---|---|
| Run with saved settings | `vkllm` |
| Start a fresh automatic session | `vkllm --auto` |
| Keep the automatic session on the CPU | `vkllm --auto --gpu 0` |
| Compare the current configuration with a fresh plan and exit | `vkllm --auto-optimize` |
| Preview either plan offline | Add `--dry-run` to either Auto command. This uses CPU evidence only. |

**Fresh sessions.** Supply `-m FILE` or set `model` in the INI. With no model, `--auto` prints hardware advice. Only `model` and `models_dir` carry over from the INI, including an explicit `--config FILE`. Per-model profiles are bypassed. Auto starts from built-in defaults, then applies eligible hardware choices. Command-line settings win regardless of order. Reapply any required context, sampler, system prompt, tool or GPU restrictions explicitly. For example, `--auto --gpu 0 --temp 0 --effort off` requests CPU-only, greedy generation without thinking.

For live text runs, vkllm writes the model and plan to a private temporary INI and reads it back before loading. A failed write or mismatch stops startup. Windows deletes it when the process closes the handle. POSIX removes the directory entry immediately. Each process has its own file. Previews and advice create no session file.

**Advice.** `--auto-optimize` requires a local text model. It reads the normal INI and any applicable model profile, shows differences for plan settings and exits. It can probe hardware and use compatible calibration. Add `-p "representative prompt"` to look up a matching local Qwen trial if available. This runs no generation or tuning trials. A different default or a memory estimate alone cannot predict a speedup. A CPU configuration that exceeds available RAM can still receive advice. Some routes only support a settings comparison.

**Existing workflows.** Use `--auto-explain` alone to plan with manual constraints, or `--auto --auto-explain` for the fresh plan. Use `--auto-write [FILE]` separately to persist a pin-aware plan, or `--setup` for a model profile. Neither is needed for normal sessions. `--auto-reset` clears local history and does not reset the INI. Dedicated speech and animation commands keep their own option handling.

## Per-model setup

```powershell
.\vkllm.exe --setup
.\vkllm.exe --setup -m lightning.vklm --dry-run
.\vkllm.exe --setup -m lightning.vklm
.\vkllm.exe -m lightning.vklm
.\vkllm.exe -m lightning.vklm --show-config
```

The menu and `--list-models` list local `.vklm`, `.q4pc` and `.gguf` files by suffix. Each route still checks the file and supported modes. A v5 FlashHead package needs [portrait animation](#portrait-animation) instead of a text profile. Enter a number, provide a path or cancel with 0. Scripts and harnesses can supply `-m FILE` directly. Setup exits after saving. Use `--dry-run` for an offline preview. It neither writes nor probes the GPU. Live setup can check a GPU for supported models. GGUF still needs `--raw -p "Hello"` for inference.

The generated file sits beside the resolved model, for example `lightning.vklm.ini`. It records an identity check for the file, CPU, RAM and available display inventory. The check uses file metadata and the first 4 KiB. It detects likely changes and provides no authentication. A stale profile is skipped. Repeat setup to refresh it. Unrelated existing files are protected. Keep a separate copy before changing devices if you want both profiles.

A matching profile replaces model defaults from the generic INI. General settings such as the system prompt, quiet mode, server queue and tool policy remain with the main configuration. The profile cannot redirect the model or specify tool commands. CLI settings take priority. Use `--config FILE` to bypass automatic profile lookup. Edit the assignment below a generated comment to pin a value. Setup preserves manual pins and refuses conflicting replacements. Use `--auto` for a fresh plan. Generated GPU selections require fresh admission.

The setup plan depends on the model and hardware. It cannot predict a measured winner. For example, `--auto-profile battery` reduces unpinned CPU workers. The native v4 planner selects mapped weights, sequence capacity, workers and output budget from family limits, CPU count and available memory. It reports a workspace lower bound. Supported v1/v2 models use Smart Auto's candidate and device checks. The v3 dense pilot is restricted to manual CPU text. See [file routes](../SUPPORTED_MODELS.md#model-file-routes).

Nemotron Lightning supports temperature, top-k, top-p, presence penalty and seed. DiffusionGemma uses a fixed sampler with a seed. Both default to CPU. Lightning supports opt-in [Vulkan output projection](NEMOTRON_LIGHTNING.md#optional-vulkan-output-layer).

## Portrait animation

Start with `vkllm --animate --help`. Place `--animate` first. Its dedicated parser bypasses the text INI, profiles, `--setup` and chat server. See [FlashHead Lite and Pro](FLASHHEAD.md) for conversion, input limits and API settings.

Use `--animate --serve` (8091), `--transcribe --serve` (8092) or `--synthesize --serve` (8093) for the [native services](NATIVE_SERVICES.md). Each loads an explicit model and defaults to loopback. Set `VKLLM_FLASHHEAD_TOKEN` for video or `VKLLM_SPEECH_TOKEN` for each speech process before launch. Text API keys and generated INI settings do not apply. GigaAM requires a language pin of `ka`, `en` or `ru`. OmniVoice accepts `ka` and `--seed 0..2147483647` (default 87021), fixed for each request on the listener.

| Option | Effect in animation mode |
| --- | --- |
| `-m FILE` | Native v5 package for pinned Lite (`FH01`) or Pro (`FH02`) |
| `--auto` | Plan animation threads, host workspace and optional F32 operations using available device evidence. Separate from text profiles. |
| `--ram-limit-mib N` | Cap model mapping plus counted live tensor storage. Excludes GPU, driver, process and media overhead. |
| `--diagnostics` | Inspect the model and open the selected backend, then emit JSON without rendering. Provide no media paths. |
| `--segments` | Publish sequential self-contained AVI clips beside the output prefix. |
| `--portrait IMAGE --audio WAV --video NEW.avi` | JPEG or PNG and PCM16 speech to a new AVI with sound |
| `--gpu auto` | Attempt eligible Vulkan projections with CPU fallback |
| `--gpu 0` | CPU only |
| `--gpu -1` or `--gpu-device N` | Require Vulkan for eligible projections. Other operations still use CPU. An explicit device conflicts with CPU only. |
| `-t N`, `--seed N` | CPU workers and sampling seed. The seed defaults to 42 and accepts 0 through 2147483647. |
| `--progress` or `--no-progress` | Show or hide stage progress and rough stage ETA. Enabled by default for native CLI. Pass `--progress` to forward service logs to the console. |
| `--gpu-attention`, `--gpu-conv`, `--gpu-ffn` | Opt into individual Vulkan operations where supported. |
| `--fast` | Request all three operations above. Default off. |
| `--fp16` | Opt into eligible Vulkan half products on mixed-weight packages. The launcher's `--f16` selects storage only. |

The separate HTTP launcher accepts `--persistent` for one warm model and a one-entry portrait cache. Its default 600-second deadline is shorter than the [owner's UHD 620 reference render](FLASHHEAD.md#owner-baseline-on-intel-uhd-620). See [worker lifetime and timeout guidance](FLASHHEAD.md#keeping-a-model-and-portrait-loaded). For `--supervise`, `--first-clip-timeout`, `fallback` and streaming see [local deployment](VIDEO_DEPLOYMENT.md).

The settings below apply to the text and decision routes where supported.

## General settings

Every setting of `vkllm.ini` (copy of [`../vkllm-example.ini`](../vkllm-example.ini)), every command-line option and every environment variable.

- vkllm reads `vkllm.ini` from the folder you start it in, or else from the folder the program is in. `--config FILE` uses another file.
- Lines starting with `;` or `#` are comments.
- Every setting also works on the command line as `--name value` (underscores as dashes): `--gpu-layers 20`, `--no-mtp`, `--effort off`. The command line wins.
- `vkllm --show-config` prints the settings in effect.
- A relative path in a setting is relative to the settings file's folder.
- Long-form text for each feature: [FULL_GUIDE.md](FULL_GUIDE.md).

Contents: [Model and answers](#model-and-answers) | [Key/value cache](#keyvalue-cache) | [Writing faster](#writing-faster) | [Pictures](#pictures) | [GPU](#gpu) | [Tools](#tools) | [CPU and memory](#cpu-and-memory) | [Control vector](#control-vector) | [Command line](#command-line) | [Environment variables](#environment-variables)

## Model and answers

For eligible text models, `--auto-explain` includes [estimated memory and load-time counters](MEMORY_REPORT.md). Add `--dry-run` for estimates only. This does not enable pressure-based cache eviction.

Put `--memory-report` before all other options to report host and mapping counters without enabling Auto. The prefix works with text, decision, speech and video commands. A dry run has no loaded-model observations.

| setting | default | what it does |
|---|---|---|
| `model` | empty | Path to a model file. An absolute path on another drive works, e.g. `model = H:\Models\qwen4-35b-heretic-fable5-q4.vklm`. Use single backslashes and no quotes in the INI. Override with `-m FILE`. |
| `models_dir` | empty | Optional recursive [local model library](#local-model-library). Override with `--models-dir DIR`. List candidates with `--list-models`. |
| `loop_guard` | `on` | While the model thinks: when its reasoning falls into a short repetitive loop (the same n-gram repeated many times in a row - a token cycle of 1 word repeated 8 times, or 2-8 words repeated 4 times), end the thinking and force the answer instead of repeating to the length limit. `off` disables it. Works wherever the chat format has a separate thinking block (Qwen3.5/Qwen4, the MiniCPM5 / Llama ` thinking` switch, Gemma 4); models without one are unaffected. |
| `ink_passes` | `0` | Inkling-2: run the loop core this many times instead of the model file's own depth (e.g. 4, the depth Inkblot-2-mini uses; the native file has 2). Every pass uses its own per-visit KV cache and convolution state, so the per-visit GPU caches and CPU memory grow with the depth; a depth the build cannot hold fails at load with the numbers (visits vs `INK_MAXV`, block streams vs `INK_POOL` in `src/ink.h`), and a depth over the GPU budget logs the cache sizes and falls back to the CPU. A line is logged when it differs from the native depth. 0 = the model's own value. |
| `effort` | `auto` | Thinking before answering. `auto` = what the model does by default (Qwen3.5-0.8B and -2B: off, the other models: on). Or `off`, `on`. Qwen4 also has `low`, `high`, `xhigh`. Llama-style models (MiniCPM5-1B / 2B, Llama 3.x, SmolLM2): only MiniCPM5 has a `<think>` switch; with `auto` no `<think>` tag is written, as in its own template (the model thinks by itself); the others ignore `effort`. |
| `thinking_budget` | `-1` | Maximum thinking tokens before forcing `</think>` to transition into the final answer. `-1` = automatic (model default), `0` = no thinking, `N > 0` = explicit token cap. |
| `system` | empty | Instructions for the assistant (optional). Use `\n` for a line break. |
| `max_tokens` | `8192` | Longest answer, in tokens. |
| `context` | `16384` | Longest conversation, in tokens. Each 1000 tokens takes a little memory. |
| `temperature` | `1.0` | `0` = always pick the most likely word (repeatable). 0.6-1.0 = more varied. |
| `top_k` | `20` | Pick among the `top_k` most likely words. |
| `top_p` | `0.95` | Pick among the most likely words whose probabilities add up to `top_p`. |
| `presence_penalty` | `1.5` | Makes the model avoid words it already used in this answer, which stops it from going in circles. 1.5 is Qwen's recommended value; 0 = off (Qwen suggests 0 for precise coding). |
| `seed` | `0` | 0 = a different random answer each time. |
| `fast_scores` | `on` | Two-step word scoring uses a compact index to shortlist candidates, then scores those candidates exactly. The shortlist is approximate and can change answers. Turn this off for a full-vocabulary reference; request constraints can also require the full path. |
| `skip_inputs` | `0` | While writing, leave out the weights of each layer's inputs that are close to zero for the current word: 0.5 skips the smallest half of the inputs of the down/output projections and a quarter of the others (a third less to read per word, perplexity about +4%; 0.4: about +3%). 0 = off. Needs a model file with column copies, made once with `python tools\requant.py qwen3.5-4b.vklm qwen3.5-4b-skip.vklm --dense q4 --columns`. Only worth it with `mtp = off`: with the draft layer on, not skipping is faster. |
| `max_slots` | `1` | `--serve`: concurrent active conversations. `1` = single-stream fast path (chained greedy decode). `2`–`8` = Wave `M12.2` true continuous batching (`SrvContBatch`): active HTTP requests share weights and hot experts in a single batched `T > 1` decode step with per-slot longest-common-prefix reuse (`1.58×`–`2.37×` aggregate tok/s on 4 live streams). Worker threads always keep `/health` and `/v1/models` responsive. |
| `prefix_cache` | `on` | `--serve`: reuse the KV prefix a request shares with an earlier conversation slot (system prompt, tool descriptions, previous turns) instead of prefilling it again; the reused length is reported as `cached_tokens` (OpenAI `usage.prompt_tokens_details.cached_tokens`, Anthropic `usage.cache_read_input_tokens`, `timings`). `off` = prefill the whole prompt on every request. Hybrid DeltaNet/conv models rewind only to exact saved checkpoints, never truncating recurrent state mid-sequence. |
| `sustained_policy` | `off` | Process-local balanced/battery timing and idle-spin pilot for matched eligible CPU turns. Does not change OS settings, thread count, or persistent history. |
| `server_queue` | `0` | One active text job. Zero caps live handlers at 16 with no engine wait deadline. Values 1–64 cap waiting jobs, enable a 120 s queue deadline and set a handler cap of N + 5. See [service limits](SERVICE_RECOVERY.md). |
| `shared_prefix_pages` | `off` | Authenticated loopback CPU snapshot sharing with a secret cache scope and exact prefix checks. Unscoped or incompatible turns start fresh in this mode. |
| `memory_pressure` | `off` | Safe-boundary memory observations and optional shedding of the redundant unpinned HTTP system checkpoint; active and parked turns are preserved. [Wave 11 guide](FULL_GUIDE.md#wave-11-memory-and-sustained-operation-comparisons). |
| `latency_history` | `off` | Opt in to bounded, local aggregate timings for eligible CLI and HTTP generation. Set `--latency-history off` to disable reads and writes; `--auto-reset` removes this history and Auto calibration, not the INI or models. [Matching and units](FULL_GUIDE.md#wave-9-matched-owner-comparisons). |
| `quiet` | `off` | Print less. |

## Key/value cache

The attention layers remember every token of the conversation in a key/value cache that grows with the context: Qwen3.5-4B needs 32 KB per token (4 GB at 128K tokens), Qwen4-35B 20 KB per token (10 GB at 512K).

| setting | default | what it does |
|---|---|---|
| `kv_type` | `auto` | `f16` = full precision (2 bytes per value). `q8` = about half the size, almost no loss. `q8_had` = Hadamard-rotated 8-bit (`KV_Q8_HAD = 4`, `C3.3`: `HAD64` outlier rotation before INT8 quantization, same size as `q8` with `KL < 0.001`). `q4` = about a third of the size, a visible loss: only for very long contexts that do not fit otherwise. `biphasic` = Biphasic Working-Memory KV (`KV_BIPHASIC = 3`, `P2.5`): keeps 4 permanent lossless `FP16` attention sinks (`pos 0..3`) + a circular `FP16` live frontier (`512` tokens default, configurable via `VKLLM_KV_FRONTIER`) paired with a `HAD64` 2-bit Lloyd-Max temperature-equalized archive (`~6.1×` smaller than `f16`, unlocking `128K–512K+` context in 8 GB VRAM). `auto` = the most precise one whose cache takes under 30% of the GPU memory the program may use (25% of the free RAM without a GPU), so a long context does not push the dense weights and the hot-expert cache out of VRAM. The startup line says which one it picked (`kv: q8 1.07 GB (auto: f16 would take 2.15 GB)`). Not used by Inkling-2 (always f16). Gemma 4: its attention scores are not scaled, so the cache rounding shows more (E2B vs the official code: q8 KL 0.001, q4 0.05): use f16 or q8, not q4. |
| `kv_initial` | `8192` | GPU key/value cache: positions it starts with. It grows (by half, keeping its contents) when a conversation needs more, up to `context`; until then the memory it would take serves the hot-expert cache, which gives it back. 0 = reserve the whole context at the start. |
| `gpu_kv_max` | `0` | GPU long-context `O(1)` 3-Tier Virtual KV cap in tokens (`--gpu-kv-max N`, `C3.1`). `0` = off (classic linear `kv_grow`). `-1` = automatic `4096` tokens when `context > 8192`. `>= 256` = fixed physical GPU KV ring per full-attention layer using composable 3-tier paging (`VRAM -> Tier-2 Host RAM (--kv-ram-mb) -> Tier-3 Async NVMe`), keeping snapshots, `SrvRadix`, `/v1/sessions`, and `AutoCopy` active. Also configurable in `--serve` via `/v1/settings` `advanced.gpu_kv_max` (reloads hardware when `apply_hardware: true`). |
| `kv_ram_mb` | `1024` | Tier-2 host RAM block cache budget in MB between VRAM and async NVMe for 3-Tier Virtual KV (`--kv-ram-mb N`, `VKLLM_KV_RAM_MB` overrides; `0` = direct VRAM-to-NVMe). |
| `gpu_split` | empty | Split GPU layers across 2 Vulkan devices (`--gpu-split R0,R1` for proportional auto-split across top 2 GPUs, or `--gpu-split DEV0:R0,DEV1:R1` for explicit Vulkan device indices; `VKLLM_GPU_SPLIT` overrides). |
| `--vram-limit MiB` / `VKLLM_VRAM_LIMIT_MIB` | off | Optional deterministic VRAM cap in MiB (`64`–`1048576`) applied across Vulkan probing, Smart Auto planning, and layer/cache upload so 4 GB / 8 GB memory envelopes can be tested reproducibly on larger GPUs. |
| `--vram-leak-check [--cycles N]` | off | Run `N` full model load, prefill, decode, and unload cycles (default `5`) on `.vklm`, `.gguf`, or `--gpu-split` and verify `0` leaked Vulkan allocations/bytes plus steady driver heap delta (`C4.2`). |
| `--bench` | off | Reproducible `pp`/`tg` benchmark (`--pp 512`, `--tg 128`, `--reps 3`, `--warmup 1`, `--bench-json`, `--bench-out FILE.json`): prints a `llama-bench`-style Markdown table with median ± std-dev `tok/s`, effective decode bandwidth (`GB/s`), and speculation acceptance `%`. |
| `kv_sparse_pages` | `0` | Quest sparse attention while writing: each decode step attends to the first 64 tokens (the sink), the last 64 plus the unfinished page, and the best `kv_sparse_pages` 16-token pages in between. Every full page keeps a min/max key envelope while it is written; the best pages are the highest max-over-heads sum of relu(q).kmax + min(q, 0).kmin (the same upper bound as the reference PocketKV Quest index). The selected positions are read with the ordinary attention math, and the list is chosen so attending to every candidate page gives exactly full attention, so short conversations (or a page budget that covers them) stay bit-for-bit unchanged. The model's own sparse indexer (Qwen4) and sliding-window layers keep their behavior; the feature runs on the CPU, so the GPU stays off while it is on. With q8/q4 caches the envelope comes from the pre-quantisation keys, so the bound is approximate there (it only picks which pages). 0 = full attention over the whole conversation, unchanged. |
| `kv_ssd` | empty | `auto` / `on` / `1` (creates a temporary `C:`-only spill file under `%LOCALAPPDATA%\vkllm\cache\kv_spill.bin` or `VKLLM_CACHE_DIR`, never touching the model drive) or an explicit path like `C:\Temp\vkllm-kv.tmp`: name of the temporary spill file for the 16-token pages of the attention caches. When set, only the most recent pages stay in RAM (an eighth of the context pages per layer, at least 64 pages = 1024 tokens; the 4 sink pages are pinned) and the rest spill to that file; pages the attention touches are read back on demand (synchronously). The file uses OVERLAPPED I/O on Windows and pread/pwrite elsewhere, is created empty at load, emptied on every conversation start, and is removed (or unlinked) when the model is unloaded or the program exits. While it is on, the model runs on the CPU only, and the server snapshot pool / prefix reuse, truncation, conversation state saving and the SoloSpec sidecar are switched off, so a spilled page always matches one uninterrupted run of writes. A failed or short read of either K or V aborts the turn and discards unsafe state. Failed spill writes keep the valid page in RAM. Already-streamed text cannot be retracted. Pair it with `kv_sparse_pages`: without it the dense layers read their whole history back every step. |

Details and measurements: [FULL_GUIDE, kv_type](FULL_GUIDE.md#long-conversations-the-keyvalue-cache-kv_type).

## Writing faster

### MTP (the model's own draft layer)

The model has a small built-in "draft" layer that guesses the next word(s); the big model checks the guesses all at once. The answers are exactly the same, just faster.

| setting | default | what it does |
|---|---|---|
| `mtp` | `on` | Use the draft layer. |
| `draft_tokens` | `2` | (`vkllm-example.ini` sets 3.) How many words to guess ahead (1-4). Try 1, 2 and 3 with `--profile` and keep the fastest. |
| `draft_words` | `98304` | The draft layer guesses among this many of the most common words (plus rarer words already in the chat); scoring fewer words makes each guess cheaper. 0 = all words. It switches to all words by itself when the chat keeps bringing new rare ones (e.g. Chinese or Georgian text). |
| `draft_words_strict` | `off` | Keep a usable draft shortlist from widening on rare-history ratio. Bare `--draft-words-strict` means on; `--draft-words-strict off` or `--no-draft-words-strict` means off. `draft_words=0`, missing or unusable shortlist still means full vocabulary. No change to target scoring. |
| `spec_cost` | `off` | Request-local greedy trial against ordinary decoding, retaining the same loaded drafter and comparing elapsed time per committed token. Leaves seeded sampled paths unchanged. `--spec-cost off` is the legacy control. [Wave 10 scope and commands](FULL_GUIDE.md#wave-10-speculation-and-indexed-copy-comparisons). |
| `draft_words_adapt` | `off` | Experimental request-local draft cutoff comparison for compatible native CPU greedy MTP with fresh text history. A manual CLI/INI `draft_words` value (including 0) wins. This compares committed-time cost, not draft acceptance. Strict is independent, and the selected cutoff is never persisted. |
| `copy_index` | `off` | Request-local exact suffix matches, checked by ordinary target verification, for compatible greedy runs. Requires `copy_ahead=on`; `spec_cost=on` takes precedence. [Routes, memory and commands](FULL_GUIDE.md#wave-10-speculation-and-indexed-copy-comparisons). |
| `copy_ahead` | `on` | When the answer repeats earlier text (code being edited, names, quotes), guess several words ahead by copying what came next there. |
| `mtp_adapt` | `off` | With the built-in draft layer (`mtp`): adapt the guess-ahead depth to the recent acceptance rate - after 3 consecutive good steps (70%+ of the guesses right) one more token is guessed ahead, after 3 bad ones (40%-) one fewer, always between 1 and `draft_tokens`. The target model checks every guess either way, so the answers stay exactly the same; `off` keeps the depth fixed. |

For Qwen4 / MoE models, environment variables tune confidence-gated MTP chaining (`VKLLM_MTP_HC_CHAIN`, `VKLLM_MTP_HC_MARGIN`, `VKLLM_MTP_MOE_MARGIN`) and lossless syntax-aware newline indentation drafting (`VKLLM_SYNTAX_SPEC`) alongside `mtp` and `copy_ahead`. Target verification keeps outputs exact. For Nemotron 3.5 Lightning, `VKLLM_NL_PREFILL_CHUNK` (default `512`, range `1..512`, stepped down automatically within VRAM/UMA caps without losing hot-expert slots), `VKLLM_NL_COLD_FUSED` (default `1`, set `0` for 2-stage 32-row split), and `VKLLM_NL_COOP` (default `1`, set `0` to disable `VK_KHR_cooperative_matrix` Tensor-Core prefill on `batch >= 16`) control large-prompt prefill acceleration.

### SoloSpec (two-pass LoRA speculative decoding)

SoloSpec drafts tokens with LoRA deltas, verifies them with the base model and restores rejected state. Convert a compatible PEFT checkpoint with `tools/convert.py --solospec-adapter`. The [reader and recovery limits](SOLOSPEC_RECOVERY.md#shared-engine-and-model-specific-adapters) cover F16 projection pairs and checkpoint identity. A converted package alone does not establish module coverage or output parity.

| setting | default | what it does |
|---|---|---|
| `solospec` | empty | Matching `.solospec` file for an eligible CPU-owned target (`draft_tokens` bounds the proposal; Inkling, sparse or spilled KV, active DFlash, a GPU head or GPU decode disable that classic path), **or** the pinned Nemotron 3.5 Lightning `SoloSpec` + 19-tensor `LiteTree` adapter directory (`--solospec DIR` / Web Studio `SoloSpec` toggle on full 52-layer Vulkan `--gpu -1`/`99` or CPU `--gpu 0`, supporting both greedy and lossless sampled decoding via `VKLLM_NL_SS_SAMPLE=1` default / `=0` greedy-only; directory values saved in `vkllm.ini` are ignored automatically when loading classic models). For Lightning, `VKLLM_NL_SS_ADAPT` (default `1`) pauses SoloSpec for 16 tokens onto `AutoCopy`/single-step after 3 consecutive rounds with `<= 1` accepted draft on hard novel prose (owner-verified RTX 4060: `28.4 → 35.8 tok/s`, `+26.1%`; switching between `T=8` tree verify and single-token/AutoCopy verify during a cooldown can tie-break 1 ULP differently while remaining target-verified; set `VKLLM_NL_SS_ADAPT=0` to force tree verify every round). |

### DFlash draft and small draft models

A DFlash draft is a separate small model that guesses a whole block of words in one pass, conditioned on the hidden states of the big model. When loaded it replaces the built-in draft layer (`mtp`); the answers stay exactly the same. Make the draft file once, e.g. `python tools\convert.py qwen3.5-4b.dflash --draft-model z-lab/Qwen3.5-4B-DFlash`.

| setting | default | what it does |
|---|---|---|
| `draft_model` | empty | A DFlash / DFlash2 draft file (e.g. `qwen4-35b.dflash2`), **or**, for a Llama-style model (MiniCPM5-1B, Llama 3, SmolLM2, Mistral), a small `.vklm` model of the same family and vocabulary (e.g. `smollm2-135m-q8.vklm`) that guesses `draft_tokens` words ahead for the big one (plain attention only; the answers stay the same). Helps most on the CPU. |
| `draft_gpu_layers` | `0` | Where the draft runs. A DFlash / DFlash2 draft: 0 = on the CPU, -1 = in GPU memory when it fits after the model's layers (its weights, its cache and the hidden states it reads stay there: no copies to the CPU per step; it falls back to the CPU by itself when VRAM is short), 1 = in GPU memory before the model's layers. On Vulkan with a GPU output head (`gpu_head = -1`), `DFlash2` now scores top-`K` selector candidates directly on the GPU inside the draft forward (`VKLLM_GPU_DF_HEAD=0` falls back to CPU shortlist scoring). A small `.vklm` draft model: its layers on the GPU (0 = CPU, -1 = as many as fit). `--auto` sets -1 on a GPU. |
| `dflash_adapt` | `off` | With a DFlash draft: adapt the number of tried tokens to the recent acceptance rate - after 3 consecutive good blocks (70%+ of the guesses right) one more token is tried, after 3 bad ones (45%-) one fewer, always between 2 and `dflash_block` and never above the block the draft model supports. The target model checks every guess either way, so the accepted text does not depend on the length; `off` keeps the block fixed. |
| `dflash_block` | `0` | (`vkllm-example.ini` sets 4.) How many words to check at once (2-16). 0 = 4, measured fastest on a 4-core CPU. Bigger blocks (the drafts themselves use 16 for the 4B, 8 for Qwen4) only pay off when checking is cheap and most guesses are right; try 4, 8 and 16 with `--profile` and keep the fastest. |
| `copy_max` | `16` | Two drafters (with `copy_ahead = on`): when the answer repeats earlier text, the earlier occurrence that matches the most of the latest words is copied as the guess, up to `copy_max` words (16 at most; fewer while copies are not accepted whole) instead of the DFlash block. It is used when it is longer than the block and agrees with all of the draft's guesses, or, after a copy was accepted whole, when it matches at least `copy_strong` earlier words. |
| `copy_strong` | `8` | After a copied block was accepted whole, a long match (at least this many earlier words) skips the draft's own pass. The answers stay exactly the same (the big model checks every guess). -1 = only the first rule. |

## Pictures

| setting | default | what it does |
|---|---|---|
| `vision` | `on` | (`vkllm-example.ini` sets off, which saves the picture encoder's memory.) Lets you attach pictures (`--image FILE`, or `/image FILE` in the chat). |
| `image_max_pixels` | `1048576` | Bigger pictures are scaled down to about this many pixels. Fewer = faster, less detail. |

## GPU

| setting | default | what it does |
|---|---|---|
| `gpu_layers` | `-1` | How many layers to run on the graphics card (Vulkan): 0 = none (CPU only), -1 = as many as fit in its memory, or a number. With no usable GPU the program says so in one line and runs on the CPU. Before v1.7.0 the default was 0, so without a settings file everything ran on the CPU (RTX 4060: prompts 5-9x and answers up to 2x slower). For MoE models: layers whose dense part runs on the GPU. |
| `gpu_prefill_only` | `0` | Prompt chunks (16+ tokens; not DFlash verify batches) run on the GPU while single-token decode stays on the CPU: for built-in GPUs that share the RAM (e.g. Intel UHD), where prefill is compute-bound and decode is limited by the RAM bandwidth both share. Needs every layer to fit in the GPU's memory (otherwise the run stays on the CPU), works without the sparse indexer, and keeps the key/value cache in f16 on both sides so it crosses the CPU/GPU boundary exactly; `gpu_layers` still routes everything when the mode is off. `--auto` recommends it (with `gpu_layers = 0`) for a built-in GPU without matrix units. |
| `gpu_device` | `-1` | Which GPU: -1 = automatic (a separate graphics card if there is one), or the number that `vkllm --list-gpus` shows. |
| `gpu_head` | `-1` | The output head (final norm + the vocabulary matrix) and the choice of the next word on the GPU, so each step sends back a few word ids instead of the scores of every word. Only when the last layer runs on the GPU and the card still has 256 MB free after the layers, the key/value cache and the expert cache (it never takes their place). -1 = automatic, 0 = never (the CPU does it, as before). |
| `gpu_sample` | `1` | With the output head on the GPU: temperature, `top_p`, the presence penalty and the random draw there too, so only the chosen word comes back. The same `--seed` gives the same words as on the CPU. 0 = the GPU sends back its best `top_k` words and the CPU does the rest. |
| `gpu_replay` | `1` | Record a decode step's GPU commands once and submit them again for the following words (the position is read from GPU memory), instead of rebuilding thousands of commands on the CPU every word. Recorded again when the number of rows, the sampling settings or the attention split (every 256 positions from 512 on) change. 0 = rebuild every step. |

### MoE models on the GPU (Qwen4-35B-A3B, Qwen3.5/3.6-35B-A3B, MiniCPM5-15B)

The GPU keeps the small dense part of EVERY layer (attention / DeltaNet, hyper-connections, router, shared expert: ~3 GB in total for Qwen4-35B-A3B) and runs it there; what is left of the GPU's memory holds the 432 MB routed-expert blocks of whole layers. The experts of the other layers run on the CPU, which only has to read the 8 experts a word picks (~14 MB a layer) instead of the whole layer. `gpu_layers = -1` does it.

| setting | default | what it does |
|---|---|---|
| `gpu_experts` | `-1` | Layers whose experts are kept in GPU memory: -1 = as many as fit (automatic = none while the hot-expert cache is on), 0 = none (all experts on the CPU: frees ~3.5 GB of GPU memory), or a number. |
| `gpu_expert_cache` | `-1` | Maximum MiB for frequently used routed experts across layers. Misses run on CPU. Set 0 to disable. With this setting unset, `--auto` prices a cache after layer placement, context growth, output head and staging on eligible discrete GPUs. Vulkan checks the live budget and reports actual slots. An explicit -1 uses the backend heuristic (up to 60% total card use). `gpu_experts = 0` only disables whole expert layers. |
| `moe_prefill_gpu` | `1` | Prompts of MoE models on the GPU: the experts of a prompt chunk run grouped on the GPU (one pass per expert over all the tokens that chose it); experts not in the cache are copied in for it if enough tokens chose them, the others run on the CPU meanwhile. 1 = on (prompts are then read in chunks of at least 512 tokens), 0 = off (the CPU runs every expert that is not cached, as while answering). |
| `moe_prefill_min` | `32` | With `moe_prefill_gpu`: an expert the hot-expert cache lacks is copied to the GPU for a prompt chunk when at least this many of the chunk's tokens chose it; the CPU runs the rest. Fixed, so the same prompt always gives the same answer. -1 = tune it from measured times while running (can be faster, but answers can then change between runs). |
| `fmoe` | `on` | Fused MoE kernels: Vulkan fused `SwiGLU/GeGLU + Q8Act` (`q8act.comp`) and CPU single-barrier L1-fused `Gate+Up -> SwiGLU+Q8 -> Down` when active experts saturate all threads (`-fmoe` / `--no-fmoe`, `VKLLM_FMOE=0\|1`). |
| `prompt_refill` | `1` | Before the first word of an answer, put the experts the prompt used most into the hot-expert cache. 1 = on, 0 = off. |

Details: [FULL_GUIDE, MoE prompts](FULL_GUIDE.md#moe-prompts-and-gpu-memory-moe_prefill_gpu-prompt_refill-kv_initial) and [GPU](FULL_GUIDE.md#gpu).

## Tools

Programs the model may use: memory, search, documents, code, ... (Qwen3.5 / Qwen3.6 models). See [FULL_GUIDE, Tools](FULL_GUIDE.md#tools-let-the-model-use-programs) and `tools.example.json`.

| setting | default | what it does |
|---|---|---|
| `tools` | empty | A JSON file listing the tools, in the usual "mcpServers" format (e.g. `tools.json`). Empty = no tools. A relative path is relative to the settings file's folder. |
| `tool_approval` | `ask` | `ask` = ask before every call ([y]es / [n]o / [a]lways for that tool), `allow` = never ask. Tools listed under "allow" in the tools file always run without asking. |
| `tool_max_calls` | `10` | At most this many tool calls for one message of yours. |
| `tool_result_max` | `6000` | Longer tool answers are cut to this many bytes (a small model reads long answers poorly). |
| `tool_timeout` | `120` | Seconds a tool may take before it is stopped. |
| `grammar_head` | `off` | Exact small-set CPU scoring for bounded native Qwen tool syntax. Uncertain or unsupported states use the original full head. Does not change tool validation or approval. |
| `tool_filter` | `on` | Keep the model's tool calls in the right form: only real tool and parameter names, numbers where a number is expected, all required parameters given. |
| `tool_cache` | `on` | Save the model's state after it has read the tool descriptions (next to the tools file, as `tools.json.state`), so the next start skips reading them again. CPU only. |
| `tool_log` | empty | File for the tool programs' error messages and the messages exchanged with them (empty = none). |

## CPU and memory

| setting | default | what it does |
|---|---|---|
| `threads` | `0` | 0 = use all physical cores. |
| `batch` | `128` | Prompt tokens processed together (bigger = faster reading, a bit more memory). |
| `preload` | `off` | Read all weights into RAM at the start instead of on demand (see `ram_budget` for big MoE models). |
| `ram_budget` | `0` | Host RAM the preload may use, in GB. `0` = auto: the physical RAM minus OS/desktop headroom (12% of the RAM, 2.5-8 GB) and ~1 GB for the program. With `preload = on`, the dense weights and as many routed experts as this holds are preloaded; the remaining experts stay disk-backed and are read from the NVMe per miss, so a 35B+ MoE model never over-commits a small laptop - the startup prints one line with the RAM / disk expert split. A model that fits entirely keeps the old behavior. |
| `repack` | `off` | x86 only: at load time copy the dense 8-bit / 4-bit (q8, q4, kf4) weights into RAM pre-transposed into the order the 4-row CPU kernel reads (each 8-block group transposed, 4-bit values stay packed), so decode and verify stream contiguous groups instead of re-transposing every token. For Q4, KF4 and Q8, the added payload equals the original bytes for eligible complete four-row groups. Remaining rows use the original mapping. Allocator rounding can add overhead. The load and `model:` lines report packed payload. Excluded: the routed experts, the output table, layers offloaded to the GPU, the column copies `skip_inputs` uses. Answers are bit-for-bit the same as `off`, and it combines with `preload`, `skip_inputs`, `kv_ssd` and `kv_sparse_pages`. |
| `repack_experts` | `off` | x86-64 only (`on`/`off`): pre-transpose CPU-executed MoE routed experts into 2 MB huge pages (`WT_RP_Q4`/`WT_RP_KF4`/`WT_RP_Q8`) when sufficient free RAM is available. Stops automatically if free RAM drops below 3.5 GiB headroom. Keeps the original mapped expert tables intact for GPU hot-expert cache uploads. |
| `repack_cache` | `on` | x86-64 only (`on`/`off`): upgrades writable `.vklm` files in place to native 4-row `WT_RP_*` weights (0 extra files on the model drive) and memory-maps them on subsequent launches in `< 1 s` with `+0 GB` private RAM. Crash-recovery journals and read-only fallback caches are kept strictly on `C:` (`%LOCALAPPDATA%\vkllm\cache` or `VKLLM_CACHE_DIR`). `VKLLM_REPACK_CACHE=0` forces in-RAM repack. |
| `engram_cache` | `off` | Qwen4 only: read the 11 GB Engram table through Windows' file cache (needs spare RAM). |

## Control vector

Steers the model while it runs, without changing the model file ("uncensored", concise thinking, or style steering) across standard dense/MoE models, **Qwen4 4-stream `HC`**, **Inkling-2 48-visit looped models**, and **Nemotron 3.5 Lightning / Cascade-3** (`P2.4`). Extract a rank-$K$ SVD steering vector natively in pure C23 (~1 second, zero Python, zero extra weight RAM):

```
vkllm --extract-vector -m qwen3-0.6b.vklm --preset concise-think --out concise.gguf [--rank 1..4]
```

Presets include `concise-think` (cuts `<think>` overthinking bloat), `refusal`, and `coding`, or supply custom `--pos FILE --neg FILE` contrast pairs. For Qwen4-35B-A3B there is also a ready refusal vector (`qwen4-35b-a3b-cvec-nht.gguf` from `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`); use it with `control_vector_layers = 1-39`.

| setting | default | what it does |
|---|---|---|
| `control_vector` | empty | The control vector file. Empty = off (the original model). |
| `control_vector_scale` | `1` | 1 = fully. Lower it if answers get worse; raise it (up to about 1.5) if the model still refuses. |
| `control_vector_mode` | `project` | `project` = remove the direction (refusal vectors); `add` = push along it (other kinds of vectors). |
| `control_vector_layers` | empty | Only these layers, e.g. `1-39`. Empty = every layer the file has. |

## Command line

| option | what it does |
|---|---|
| `-m FILE`, `-p TEXT`, `-f FILE`, `-n N`, `-c N`, `-t N`, `--temp X` | model, one question, question from a file, max tokens, context, CPU threads, temperature |
| `--gpu N`, `--list-gpus`, `--gpu-check` | GPU layers, show GPUs, compare GPU and CPU results |
| `--gpu-head 0` | keep the output head and word picking on the CPU (to compare speed or answers) |
| `--gpu-sample 0` | the GPU sends back its best `top_k` words and the CPU does temperature, `top_p` and the draw |
| `--gpu-replay 0` | rebuild the GPU commands of every decode step (to compare speed or answers) |
| `--decide FILE` (`-` = stdin), `--decide-max-state N`, `--decide-debug` | JEV decision mode, see [FULL_GUIDE, Decision mode](FULL_GUIDE.md#decision-mode---decide-jev) |
| `--auto`, `--auto-optimize`, `--auto-explain`, `--auto-write [FILE]`, `--dry-run` | [Smart Auto for text](#smart-auto-for-text) covers fresh sessions, advice, explanations, persistence and offline previews. |
| `--auto --forecast`, `--forecast-json` | Offline effective CPU/metadata scenario and conditional target-pass forecast. Optional `--forecast-bandwidth GB/S` is assumed decimal GB/s; `--forecast-catalog FILE` supplies an offline listing with `--pull`. |
| `--doctor`, `--recommend [--use-case chat\|coding\|long] [--context N] FILE...` | Standalone first arguments for offline CPU diagnostics and memory ranking. No INI or device discovery. |
| `--auto-draft auto\|coding\|prose` | One CPU Qwen text prompt or dry run. Requires greedy decoding and reasoning off. See [Phase B](PHASE_B.md) for explicit draft and pin handling. |
| `VKLLM_EXPERT_DEMAND_MIB`, `VKLLM_CPU_EXPERT_POLICY=reuse` | Independent opt-in CPU MoE experiments. The first caps routed page hints at 1–16 MiB per layer dispatch. The second needs a positive `VKLLM_CPU_EXPERT_MIB` budget. See [limits and counters](PHASE_B.md). |
| `-m FILE.gguf` | Direct local `.gguf` v3 models (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen2moe`, `qwen3`, `qwen3moe`, `lfm2`, `lfm3`, `gemma4`, `bitnet`) covering `F32`/`F16`/`BF16`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`, `TQ1_0`/`TQ2_0`/`I2_S`, zero-copy `MXFP4`, and `NVFP4`, including 3D MoE GGUF with Vulkan hot-expert cache (`C4.1`): supports CPU, Vulkan GPU offload (`gpu_layers`, `gpu_device`, `gpu_split`, `gpu_head`, `gpu_prefill_only`), `fast_scores`, `prefix_cache`, `--auto`, `--serve`, and built-in chat templates. Base `.gguf` models without a chat template require `--raw`. |
| `--convert DIR\|FILE.gguf [OUT.vklm]` | 100% Python-free C23 `safetensors` / `.gguf` -> `.vklm` converter for local Hugging Face folders or single-file `.gguf` models. If `OUT.vklm` is omitted, derives `<name>-<quant>.vklm` inside `models_dir` (or `.`). Options: `--quant q2\|q3\|q4\|kf4\|iq4nl\|q8\|tq2\|f32` (default `q4`), `--hadamard`, `--hadamard-block 64\|128`, `--dense`, `--experts`, `--no-repack`, `-t N`, `-q`. |
| `--requant IN.vklm OUT.vklm` | Pure C23 `.vklm` -> `.vklm` requantizer with optional Hadamard outlier rotation (`--quant q2\|q3\|tq2\|q4\|kf4\|q8`, `--hadamard`, `--hadamard-block 64\|128`, `--keep-head`, `--no-keep-head`). |
| `--slim-moe IN.vklm OUT.vklm` | Pure C23 Zipf MoE hot/cold splitter: keeps the hottest `--hot-ratio` (default `0.25`) routed experts byte-for-byte intact for the GPU hot-expert pool and compresses cold-tail experts with `--cold-quant q2\|tq2\|q3` + `--hadamard` (`--imatrix FILE`, `--ecache FILE`). |
| `--text-cpu -m FILE --interactive` | [Nemotron Lightning](NEMOTRON_LIGHTNING.md) only. Put `--text-cpu` first. Context covers all turns. `/reset` and `/exit` control the session. |
| `--observe-json` | Diagnose declared structured CLI output as one whole value without enforcing a schema, changing generation, or changing the exit status. |
| `--pull REPO[:FILE]`, `--pull-dir DIR`, `--pull-only`, `--pull-dry` | download a `.vklm` model from Hugging Face and use it |
| `--serve [HOST:PORT]`, `--port N`, `--host ADDR` | local HTTP server (OpenAI, Anthropic, JEV); default `127.0.0.1:8080`, see [FULL_GUIDE, Local server](FULL_GUIDE.md#local-server---serve) |
| `--profile` | Opt-in request report to stderr: prompt/decode wall time, verification widths, proposal outcomes, vocabulary stages, and logical recurrent copy bytes. Failed or canceled turns show partial routed output, not a committed-token rate. Nested timings are not additive. |
| `--imatrix-out F --imatrix-file TEXT` | record expert input statistics for `requant.py --imatrix` (CPU) |
| `--dense-imatrix-out NEW --imatrix-file TEXT` | collect dense MLP input-column importance on CPU; writes a separate exact-model `QDIMAT01` artifact to a new path. Inspect with `tools/requant.py BASE --inspect-dense-imatrix FILE`. |
| `--quest-verify-pages N [--quest-verify-recent N]` | default `0` (off). Fresh raw greedy CPU/F16 pilot for plain attention-only native text models. Sparse proposals only; exact full target. Middle pages 1–128, recent pages 1–16 (default 4). No competing drafter, legacy sparse attention or SSD. |
| `--config FILE`, `--show-config`, `--image FILE`, `--raw` | other settings file, print settings, attach a picture, no chat template |

`tools/requant.py BASE NEW --dense-pilot q4|q3|mixed|importance --dense-imatrix FILE` writes a text-only experimental native v3 layout. It uses the matching dense artifact and copies protected weights. Load with manual CPU flags (`--gpu 0 --gpu-prefill-only off --draft-gpu-layers 0`), not Auto or pull. Disk state, external drafts and input skipping are unavailable in this pilot. See the [Wave 13 owner commands](FULL_GUIDE.md#wave-13-dense-importance-low-bit-weights-and-quest-verify). The [importance policy](QUANT_MIX.md) uses a 2× Q3 weighted error ceiling for the Q2A candidate.

## Environment variables

Defaults are right for almost everyone. Most of these switch one kernel off so you can compare speed or answers. Speed numbers are RTX 4060, v1.7.0, medians of 3; each number is against the build just before that change.

### Hugging Face download and server

| variable | default | effect |
|---|---|---|
| `VKLLM_MODELS` | `models/` | Folder `--pull` downloads into (same as `--pull-dir`). |
| `VKLLM_MODELS_DIR` | unset | Search root for existing local models and drafts. Also used by the Python benchmark helper. |
| `VKLLM_PULL_TOOL` | automatic | `hf` or `curl`: which tool `--pull` uses. `HF_ENDPOINT` is honoured. |
| `VKLLM_API_KEY` | unset | `--serve` on an address other than 127.0.0.1 has no authentication unless this is set; then `Authorization: Bearer KEY` or `x-api-key` is required. |
| `VKLLM_CACHE_DIR` | `%LOCALAPPDATA%\vkllm\cache` | Directory on `C:` (or another local fast drive) for repack crash-recovery journals, read-only `.rp4` fallback caches, and `kv_ssd = auto` temporary NVMe KV spill files so zero extra files are created on the model drive. |
| `VKLLM_SESSIONS_DIR` | `%LOCALAPPDATA%\vkllm\sessions` | Directory on `C:` (or `$XDG_CACHE_HOME/vkllm/sessions` on POSIX) where `--serve` stores 1-click persistent cold sessions (`<id>.state` + `<id>.json` + `index.json`), never touching the model drive. |
| `VKLLM_SPEC_PREFILL` | on | `--serve`: non-blocking typing-time speculative prompt prefill (`POST /v1/chat/prefill`). Set `VKLLM_SPEC_PREFILL=0` to disable it. |
| `VKLLM_WEBUI` | on | Built-in zero-dependency dark-theme Web Studio at `GET /` (and `/index.html`) in `--serve` (available for both chat and JEV servers, with 1-click live model switching via `GET /v1/library` + `POST /v1/models/load`, **+ Add** local safetensors/`.gguf` converter and Hugging Face `.vklm`/`.gguf`/`.safetensors` downloader with live SSE progress and cancel via `/v1/models/browse`, `/v1/models/pull`, `/v1/models/convert`, `/v1/models/cancel`, live preferences via `GET/POST /v1/settings`, 1-click cold sessions via `/v1/sessions*`, and idle-safe typing prefill via `/v1/chat/prefill`). Set `VKLLM_WEBUI=0` to disable it for headless API-only deployments. |
| `VKLLM_GPU_DP4A` | unset | Optional Vulkan INT8 `dp4a` packed dot-product kernel toggle (`1` enable, `0` disable) for eligible quantized matrix-vector paths. |
| `VKLLM_GPU_GUMBEL` | on | Optional Vulkan full-vocabulary Gumbel-Max sampling (`top_k = 0`, `top_p = 1.0`, `temperature > 0`) directly on the GPU output head without returning the full logit vector to the CPU (`0` disables). |
| `VKLLM_SELF_SPEC` | on (`1`) | Zero-extra-VRAM GPU-only self-speculative drafting (`P2.1`) for GPU-head MoE models with a hot-expert cache (`Qwen3-Coder-30B`, `Inkling-2-Mini`, etc.): activates automatically on greedy runs (`temperature = 0, presence_penalty = 0`) to draft `1..3` tokens from resident VRAM hot experts (or 1 loop pass on `Inkling-2`) and verify losslessly in one batched pass, paired with Hybrid `AutoCopy`. Set `0` to disable, `2` to force-enable under sampling/penalties; tune with `VKLLM_SELF_SPEC_TOPK` (default `4` for top-8 MoE) and `VKLLM_SELF_SPEC_PASSES` (default `1` on looped models). |
| `VKLLM_KV_DCBOX` | unset | Optional DC-Box sparse/NVMe KV page selection controls (with `VKLLM_KV_REFRESH` for periodic bound refresh and `VKLLM_KV_NOCACHE` to disable the in-RAM page cache when benchmarking `kv_ssd`). |
| `VKLLM_AUTO_HW` | unset | Pretend to be another PC for `--auto`: `"ram=40,free=30,gpu=none\|integrated\|discrete,vram=8,cores=8,threads=16,coop=0\|1"`. The older `VKLLM_AUTO_FAKE=VRAM_GB,RAM_GB` still works. |
| `VKLLM_AUTO_SELFTEST` | automatic | `--auto` on a PC whose GPU is built-in and has no matrix units runs a ~100 ms self-test (the GPU's and the CPU's q4 matrix-vector kernels read the same ~120 MB of weights; the GPU is used when it is over 1.2x faster) and prints both speeds. `0` never runs it, `2` always runs it (to see the numbers on any GPU; the plan only uses them for such a built-in GPU). Skipped when `gpu_layers` is set by you or `VKLLM_AUTO_HW` pretends. Nothing is cached. |
| `QWEN4PC_*` | | Old names of the `VKLLM_*` variables; they still work. |

### Prompt kernels (GPU)

| variable | default | effect |
|---|---|---|
| `VKLLM_COOP` | on | `0` turns the tensor-core kernel off. |
| `VKLLM_COOP_MIN` | `16` | Smallest token count that uses the tensor-core kernel. |
| `VKLLM_COOP_WIDE` | `32` | Smallest token count that uses the wide kernel (`mm_coopw`: 64 rows x 64 tokens per workgroup); 0 = never. Computes the same sums in the same order, so answers are identical. A 2,026-token prompt on Qwen3.5-4B: 672 tok/s instead of 327; MiniCPM5-1B +11%; Qwen4-35B-A3B +23%. |
| `VKLLM_DELTA_REG` | `1` | From N tokens on, the DeltaNet layers use the kernel that keeps each head's state in registers (`delta_reg`; 1 = always where dk = dv = 128; 0 = the old kernel). 12-15x faster per call: Qwen3.5-4B reads a 2,026-token prompt at 936 tok/s instead of 664, Qwen4-35B-A3B at 241 instead of 209. Same arithmetic, but the GPU compiler rounds its unrolled loops slightly differently, so a long answer can differ at a near-tie (Qwen4-35B: after ~5 words of a 2K-prompt answer; Qwen3.5-4B: identical in our runs); `--gpu-check` passes (0.020 / 0.209). |
| `VKLLM_ATTN_TILE` | `9` | From N tokens on (9 = every prompt chunk; 0 = never), attention reads each 64-position block of the key/value cache once for 8 query rows that share it (`attn_tile`) instead of once per row. Same arithmetic in the same order: logits bit-identical on Qwen3.5-4B (f16 / q8 / q4 cache), MiniCPM5-1B and Gemma 4 E2B (past its sliding window). 2K prompts: Qwen3.5-4B 934 -> 1,180 tok/s, MiniCPM5-1B 1,320 -> 2,230, Gemma 4 E2B 1,033 -> 1,672; a 9.5K prompt on Qwen3.5-4B 325 -> 600; writing speed unchanged. |
| `VKLLM_ATTN_COOP` | `9` | From N tokens on (0 = never) prompt attention runs on the tensor cores (`attn_coop`: 16 rows per workgroup, fp16 Q/K/V and weights, fp32 sums and softmax). Not bit-identical to `attn_tile` (largest logit difference 0.09 with an f16 cache, up to ~1 with a q4 cache); `--gpu-check` stays within its limits and the greedy 2K-prompt answers we compared were identical. 2K prompts: Qwen3.5-4B 1,225 -> 1,439 tok/s, MiniCPM5-1B 2,310 -> 6,400, Gemma 4 E2B 1,713 -> 2,967; Qwen3.5-4B at 9.5K tokens 549 -> 816. `0` gives the exact kernel back. |
| `VKLLM_ATTN_VERIFY_DECODE` | `0` | Which attention kernel a speculative-check batch (the known next word plus up to 16 drafts: MTP `draft_tokens`, DFlash `dflash_block`) uses. Batches of up to 8 rows are always per-row decode attention (`attn.comp`, split over the positions at long context, `ATT_SPLIT_T` = 8); batches of 9-16 rows (DFlash blocks 10-16) get the tile / tensor-core prompt kernels (`VKLLM_ATTN_TILE` / `VKLLM_ATTN_COOP`, which share each key/value read across the batch's rows). `1` forces those larger verify batches to the per-row kernel as well (one workgroup per query head per row, no position splits beyond 8 rows); try it when a draft block of 10-16 rows is slow at long context. `0` = the kernels above, unchanged. |

### MoE prompts (GPU)

| variable | default | effect |
|---|---|---|
| `VKLLM_IO_CACHED` | on | `0` = the old uncached memory for router results (cost ~2.5 s per 2K prompt on Qwen4-35B). With it on, the router results are read back from cached host memory. |
| `VKLLM_XP_AHEAD` | on | `0` turns off laying out the likely experts while the GPU works. With both on (answers identical): Qwen4-35B 2K prompt ~250 -> 330-390 tok/s, MiniCPM5-15B 326 -> 463. |
| `VKLLM_XP_ASYNC` | follows `VKLLM_EC_ASYNC` | Grouped prompt prefill on a discrete GPU with a copy-only queue: each layer's expert copies staging -> cache run on the copy queue while the compute queue runs (split submits ordered by a semaphore per layer, double-buffered transfer command buffers, no host waits added); the copied bytes are the same as the synchronous path, so the answers are identical. `0` = the copies stay on the compute queue. Also off with `VKLLM_EC_ASYNC=0` / `VKLLM_EC_DMA=0` (the old synchronous behavior), on UMA GPUs (nothing is staged) and for Inkling-2 (not measured). |
| `VKLLM_XP` | on | `0` / `1`: grouped prefill off / on. |
| `VKLLM_XP_MIN` | `32` | Stream experts chosen by N or more tokens; overrides `moe_prefill_min`. |
| `VKLLM_FMOE` | `1` | Override `fmoe` (`0` = disable fused GPU `SwiGLU/GeGLU+Q8Act` and CPU single-barrier L1-fused MoE; `1` = enable). |
| `VKLLM_COOP_TILE` | auto | Override Vulkan `VK_KHR_cooperative_matrix` tile shape `MxNxK` (e.g. `16x16x16`, `8x16x16`); default queries driver properties dynamically. |
| `VKLLM_GPU_CHAIN_SAMPLE` | `1` | Set to `0` to disable multi-step GPU replay chaining for sampled decode (`temperature > 0`). |
| `VKLLM_XP_WAVE` | `1` | Large-prompt MoE prefill uses an expert-count-aware chunk (`2048` for `>= 256` experts on hosts with `>= 16 GiB` free RAM, else `1024`; override `512–2048` via `VKLLM_XP_WAVE_CHUNK`), overlaps CPU expert rows with GPU command recording, and reads/writes `HOST_CACHED` IO directly without extra host `memcpy`s. `0` keeps the 512-token chunk and serial order. Owner-verified RTX 4060 (4.4K prompts): `Qwen3-Coder-30B` `728.8 → 845.4 tok/s` (`+16.0%`), `Qwen3.6-35B` `596.0 → 802.1 tok/s` (`+34.6%`). |
| `VKLLM_XP_GPU_PERM` | `1` | Coalesced GPU compute gather (`ew` op 17) and indexed scatter-combine (`ew` op 18) in grouped MoE prefill, replacing per-row `vkCmdCopyBuffer` regions and `vkCmdFillBuffer(S_DS)` with bit-identical IEEE-754 accumulation (RTX 4060 4.4K prompts: `local_recorded` cut `27.67 → 0.50 GB` on `Qwen3-Coder-30B` and `20.96 → 0.25 GB` on `Qwen3.6-35B`, bit-identical greedy output). `0` restores `vkCmdCopyBuffer` gather/scatter. |
| `VKLLM_DELTA_WY` | `0` | Opt-in chunkwise DeltaNet for 64 or more tokens when `dk = dv = 128` and no speculative snapshots are active. The first kernel over-decayed the chunk correction, moved Qwen3.6 expert rows to the CPU, and slowed prefill. Unset keeps `delta_reg32`. `1` uses the corrected kernel and falls back to `delta_reg32` if the 32-lane pipeline or 36 KB shared-memory path is unavailable. |
| `VKLLM_XP_KEEP` | on | `0` = v1.7.2: streamed experts only borrow cache slots. On: while the hot-expert cache has free slots (an even share per layer), streamed experts stay in it, so the prompt's later chunks run them on the GPU without copying them again and the refill before the answer copies less (Qwen4-35B 2K prompt: 6005 -> 3625 experts copied, first answer step ~320 -> ~90 ms). Changes the answer slightly (GPU rounding), the same every run. With `moe_prefill_min = 32` and `VKLLM_XP_KEEP=0` the prefill is exactly v1.7.2's. |
| `VKLLM_XP_BAL` | off | Experiment: N > 0 streams, per layer and chunk, the most chosen experts while fixed time estimates say the GPU finishes before the CPU (N = one copy's cost in CPU rows; 47 was balanced on an RTX 4060). Deterministic, but not measurably faster than the default. |
| `VKLLM_XP_PROF` | | `1`: prints where grouped prefill time goes (CPU layout, CPU experts, waits, GPU copies and expert products from GPU timestamps); `2`: also one line per layer and chunk. |
| `VKLLM_EC_ASYNC` | `1` | MoE decoding on a discrete GPU with a copy-only queue: the hot-expert cache's promotions are laid out while the GPU runs up to each layer's router and copied by the copy queue beside the computing (usable from the next step). `0` = the old synchronous copies after each step (and the old policy). `VKLLM_EC_DMA=0` leaves the copy queue out entirely. |
| `VKLLM_GPU_XFER_Q` | `1` | Dual-queue expert promotion. Qwen keeps the existing copy-queue path and waits at the end of the step so cache residency stays timing-independent. Nemotron Lightning copies promoted NVFP4 experts on the DMA queue with a 2-slot staging ring and dedicated per-slot semaphores (`xfer_sem[2]` waited at `COMPUTE_SHADER_BIT`), non-blocking mid-step fence polling, and step-end publication (`slot_of = -2` until the fence signals). `0` restores compute-queue Lightning copies. |
| `VKLLM_EC_NONBLOCK` | off | `1` skips the Qwen step-end wait for the copy queue; the next cache lookup still waits and publishes first. Default remains off so greedy output stays independent of copy timing. |
| `VKLLM_HOST_EX_PIN_MB` | off | Not enabled. On 64 GB hosts the mapped `.vklm` pages already stay in the OS cache after first touch; a second packed pin would duplicate RAM. Revisit only if owner traces show re-promotion memcpy stalls after topic switches. |
| `VKLLM_EC_POLICY` | `1` with the side queue | Replacement policy of the hot-expert cache while decoding: `1` = a missed expert replaces the coldest one when its heat is higher by 2, up to 16 per step, heats halve every 64 steps, the prompt refill weighs 16; `0` = the old one (2x + 2, 4 per step, 256 steps, 128). Single numbers: `VKLLM_EC_HMUL`, `VKLLM_EC_HADD`, `VKLLM_EC_BUD`, `VKLLM_EC_HALVE`, `VKLLM_EC_RW`; `VKLLM_EC_PL` = copies per layer step (1-4, default 1). |
| `VKLLM_EC_PROF` | | `1`: prints where decoding MoE layer time goes (router wait, CPU experts, wait after, promotions) and distinct hit / missed experts per layer step; `2`: also per-layer hit rates and CPU time by missed count; `3`: also writes the router's choices to `ec_trace.txt` in the current folder (for replaying cache policies). |
| `VKLLM_XP_T` | `16` | Smallest chunk that is grouped. |
| `VKLLM_XP_SLOTS` | | Cache slots lent to a prompt. |
| `VKLLM_XP_STAGE_MB` | `256` | Host staging memory, MB. |
| `VKLLM_PROMPT_REFILL` | | `0` / N / `-1`: off / at most N experts / no limit. |
| `VKLLM_KV_INITIAL` | | Same as `kv_initial`. |
| `VKLLM_GPU_VIRTUAL_KV`, `VKLLM_GPU_KV_MAX` | off | Override 3-zone `O(1)` Vulkan Virtual KV enablement (`0`/`1`) and physical token cap (`gpu_kv_max`, paged to `C:` local cache). |
| `VKLLM_GPU_ATTN_GQA` | on | `0` disables `PL_ATTNGQA` (`attn_gqa.comp`) shared-KV Grouped-Query FlashDecoding (`T = 1..8`) and falls back to per-query attention. |
| `VKLLM_GPU_WS_LEND` | on | `0` disables `VkDeviceMemory` idle prefill workspace lending to the hot-expert cache and persistent state staging buffers. |
| `VKLLM_GPU_CHAIN` | on | `0` disables universal resident GPU greedy decode chaining (`chain.comp`); `N >= 2` sets the chain batch bound (clamped to `16`). |
| `VKLLM_PREFIX_ADAPT` | on | `--serve` adaptive prefix-cache crossover: compares model fixed recurrent state restore cost against measured prefill speed (`ema_prefill_tps` / `ema_restore_mbps`) so short system prompts are not snapshot-restored when fresh prefill is faster. `0` restores the fixed 16-token threshold. |
| `VKLLM_KV_STEP` | `1024` | Round the growth of the GPU key/value cache to N positions. |
| `VKLLM_KV_SQUEEZE` | off | `1` = every growth has to shrink the expert cache. |
| `VKLLM_MOE_STATS` | off | `1` = print a summary line at exit. |
| `--hc-precision default\|full` | unset | CLI-only CPU comparison for multi-stream text models. Use a single fresh `-p` prompt with `--gpu 0 --mtp off --fast-scores off --effort off --temp 0`. `default` measures ordinary execution. `full` keeps FP32 activations for supported packed hyperconnection down and up projections, including the final mixer. The injection projection keeps its normal route. Requires extra per-worker scratch. Auto, tuning, latency history, serving and saved conversation reuse are excluded. Check `HC_EXECUTION` for the actual number of full-activation projections. |
| `VKLLM_MOE_HC` | off | `1` adds layer-zero hyperconnection captures and an FP64 reference to the staged MoE trace. Requires `VKLLM_MOE_STAGES=1` and the paired record/compare workflow described in [Phase 1 validation](PHASE_1_VALIDATION.md). Diagnostic only. |

### CPU thread pool

A step of the CPU thread pool ends when its tasks are done (it used to wait for every helper thread, so one thread paused by Windows stalled it), idle helpers sleep sooner, and the main thread runs at above-normal priority. With the PC 55-100% busy with other work, Qwen3.5-4B writes at 59 tok/s instead of 4.4 and Qwen4-35B at 20 instead of 0.5.

| variable | default | effect |
|---|---|---|
| `VKLLM_POOL_PRIO` | on | `0` turns off the above-normal priority of the main thread. |
| `VKLLM_POOL_SPIN`, `VKLLM_POOL_WAIT` | | Set the spin lengths of the thread pool. |

### Inkling-2-Mini

| variable | default | effect |
|---|---|---|
| `VKLLM_INK_POOL_T` | `8` | For prompts with more than 8 tokens all routed experts run on the CPU, which batches them per expert; this raises that limit. |
| `VKLLM_INK_HIDDEN` | | `file`: append the final hidden rows of a `--logits-test` run to a file (`tests/inkling_compare_hidden.py`). |
| `VKLLM_INK_MARGIN` | off | `1` prints each token's smallest router margin (CPU). |
| `VKLLM_INK_STOP` | | `n`: stop after n visits and dump that layer output (`tests/inkling_bisect.py`). |

### Debugging

| variable | effect |
|---|---|
| `VKLLM_GPU_PHASES=1\|2\|3\|4` | 1 times phases with extra waits, 2 measures host submit and wait per kernel, 3 collects GPU dispatch timestamps without replay, 4 samples every 32nd eligible single-row Vulkan replay without extra submissions. Read measured forward counts and dropped buffers. |
| `VKLLM_K_DECODE=0\|1\|portable\|q8` | Experimental [Liquid](LFM2.md) packed Q4_K/Q6_K single-row projection. Default 0. Use 1 for FP32 activations with a 32-lane subgroup reduction where available, portable for shared memory, q8 for symmetric per-four-value activation quantization for raw CLI or diagnostics only. Float paths also support CLI chat. |
| `VKLLM_GQA_DECODE=0\|1` | Experimental FP16 Liquid grouped attention. Default 0. Two queries per 64-wide KV head, or four per 128-wide KV head with mask bit 8 and suitable subgroups. |
| `VKLLM_GPU_FUSE=0..31` | Experimental [Liquid kernels](LFM2.md#additional-decode-kernels), default 0. Add 1 for SwiGLU, 2 for Q6_K, 4 for residual and RMSNorm including sandwich norms, 8 for grouped attention and 16 for multi-row K prefill. Bits 1 and 2 require `VKLLM_K_DECODE=1` or `portable`. Bit 8 requires `VKLLM_GQA_DECODE=1`. |
| `VKLLM_GPU_CHAIN=0\|2\|4\|8\|16` | Maximum GPU-resident greedy steps per submission in Liquid raw or interactive CLI generation including LFM3 thinking. Default 0. Requires full offload, tied packed head, replay, GPU sampling and zero temperature and presence penalty. Profiling disables chaining. |
| `VKLLM_GPU_TRAFFIC=1` | Cumulative queue/wait timings and recorded logical I/O bytes. Liquid CLI also prints prompt wall time and initial position. See [scope](PHASE_A.md). |
| `VKLLM_LIQUID_ROWS=1..16` | Optional Liquid `--logits-test IDS OUTPUT` batch size for full-score export. Uses fresh output files. Set 1 for single-row decode. Unset preserves the original diagnostic. |
| `VKLLM_LIQUID_COMPARE=FILE` | Optional FP32 reference for that export. Same model, vocabulary order, input IDs and number of rows required. Reports top-1 changes and score errors. Unset disables comparison. |
| `VKLLM_CPU_EXPERT_MIB`, `VKLLM_CPU_EXPERT_POLICY` | Optional CPU cache budget and `popular`, `adaptive` or `guarded` admission. Unset budget disables the cache. |
| `VKLLM_DFLASH_RING=1` | Experimental CPU-only DFlash2 sliding layer storage, ordinary text positions only. Disables disk state when active. |
| `VKLLM_MIMALLOC_DIR` | Build-time path to optional mimalloc source. Produces a separate scoring allocator executable. |
| `VKLLM_GPU_DEBUG=1` | GPU debug output. |
| `VKLLM_CHECK_CACHE=file` | Keep the CPU scores of `--gpu-check`, so repeated checks skip the CPU pass. |

### Structured output, embeddings & Responses API (`Wave C1`)

| Option / Endpoint | Default | Effect |
|---|---|---|
| `--grammar "<GBNF>"` / `--grammar-file PATH` | off | Enforce a zero-dependency C23 GBNF pushdown automaton before sampling (CLI or HTTP `"grammar"` field). |
| `--json-schema "<JSON\|PATH>"` | off | Compile a JSON Schema (`properties`, `required`, `additionalProperties`, `enum`, `const`, `anyOf`/`oneOf`/`allOf`, `$defs`/`$ref`, `items`/`minItems`/`maxItems`, `format`) into a GBNF token mask. |
| `--grammar-check` | — | Run the offline GBNF, JSON-Schema, UTF-8 boundary, and Mistral `[TOOL_CALLS]` self-test suite. |
| `embed_model` / `--embed-model PATH` / `VKLLM_EMBED_MODEL` | empty | Optional co-resident embedding model (`.vklm` or `.gguf`) for `POST /v1/embeddings` alongside the active chat model (falls back to active model hidden-state pooling when unset). |
| `POST /v1/embeddings` | — | OpenAI-compatible embeddings (`float` & `base64`, `mean` / `last` pooling, optional `dimensions` truncation, unit L2 norm). |
| `POST/GET/DELETE /v1/responses` | — | OpenAI Responses API adapter supporting `instructions`, `input` items, `tools`, `text.format` (`json_object`/`json_schema`), `previous_response_id` stateful continuation, and SSE streaming. |
