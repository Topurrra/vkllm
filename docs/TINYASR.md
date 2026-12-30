# Native Multilingual Speech Recognition (TinyASR)

`vkllm` includes a pure C23 native port of [tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0) — bringing 75-language on-device speech recognition, Silero VAD, 78-language spoken language identification (`tinylid`), automatic paragraph formatting (`tinypar`), and neural end-of-turn (`eou`) detection with **zero external DLLs, Rust toolchains, Python, or ONNX Runtime**.

## Features

- **Tiny INT4 models (`~30–38 MiB` per language pack):** Directly loads `.tzf` and `.tzf.gz` bundles (`TZF1`..`TZF7`) covering both **Zipformer2** (`arch=0`, e.g., `en-ru-uk.tzf.gz`) and **Zapformer v10** (`arch=1`, `dec_conv2_k=4`, e.g., `ka-hy.tzf.gz` Georgian + Armenian).
- **Zero-RAM `mmap` sidecar caching:** First open of a `.tzf.gz` inflates atomically via built-in RFC 1951/1952 DEFLATE into `VKLLM_CACHE_DIR` (`%LOCALAPPDATA%\vkllm\cache` / `~/.cache/vkllm`, keyed by SHA-256) and maps it read-only on subsequent runs (`0.25 s` load, `~55×` realtime on CPU).
- **Automatic companion loading:** Place `silero_vad.onnx.gz`, `tinylid.bin.gz`, and `tinypar.tpar.gz` alongside your `.tzf.gz` model (or set `VKLLM_VAD_MODEL`, `VKLLM_LID_MODEL`, `VKLLM_PARA_MODEL`) and `vkllm` activates them automatically.
- **Full-context + 320 ms live streaming:** Constant `~2–3 MiB` sliding-window audio RAM for long files (up to 1 hour), punctuation, capitalization, word-level timestamps, hotword context biasing (`--context-bias`), and live dual-pass streaming (`--partial` / `?partial=1`) with neural `eou` turn probabilities.

## CLI Usage

```powershell
# Offline self-test (built-in kernels/gzip/text + optional real models folder)
.\vkllm.exe --asr-check
.\vkllm.exe --asr-check "C:\Models\tinyasr"

# Transcribe a WAV file (auto-detects language via tinylid when available)
.\vkllm.exe --transcribe -m "C:\Models\tinyasr\en-ru-uk.tzf.gz" --audio speech.wav

# Explicit language, greedy (--beam 1) vs beam search (--beam 4), hotword bias, or streaming mode
.\vkllm.exe --transcribe -m "C:\Models\tinyasr\ka-hy.tzf.gz" --language ka --beam 4 --audio georgian.wav
.\vkllm.exe --transcribe -m "C:\Models\tinyasr\en-ru-uk.tzf.gz" --language en --partial --audio speech.wav

# Standalone HTTP speech server (POST /v1/audio/transcriptions)
.\vkllm.exe --transcribe --serve -m "C:\Models\tinyasr\en-ru-uk.tzf.gz" --language auto --port 8092
```

## Web Studio & Chat Server Integration (`--serve`)

Set `VKLLM_ASR_MODEL` to a `.tzf.gz` file (or place a `.tzf.gz` in your configured `models_dir` / `C:\Models`):

```powershell
$env:VKLLM_ASR_MODEL = "C:\Models\tinyasr\en-ru-uk.tzf.gz"
.\vkllm.exe --serve
```

Web Studio's **Mic** button streams live `?partial=1` previews while you speak and automatically finishes using neural `eou` / pause detection, returning punctuated text with auto-detected language into the chat input box.
