# GigaAM Multilingual v2

vkllm includes a native GigaAM Multilingual v2 transcription path for the pinned [model release](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8). The graph follows the checkpoint's 64-bin HTK frontend, Zapformer encoder, language conditioning and formatted RNN-T head. See [graph and tensor details](GIGAAM_GRAPH.md) and the offline [speech package converter](../tools/convert_speech.py).

## Convert and run

Use the pinned local `config.json`, `model.safetensors` and `e2e_tokenizer.model`. Use Python 3.11+, NumPy and SentencePiece for offline conversion. Then transcribe one clip with an explicit language.

```powershell
python tools\convert_speech.py gigaam C:\models\full-context -o .\gigaam.vklm
.\vkllm.exe --transcribe -m .\gigaam.vklm --language en --audio .\sample.wav
```

Supported language tags are `ka`, `en` and `ru`. Each HTTP listener uses one selected model and language.

```powershell
.\vkllm.exe --transcribe -m .\gigaam.vklm --language en --serve --port 8092
```

Use `--gpu auto` for automatic selection, `--gpu 0` for CPU or `--gpu -1` to require Vulkan setup. Use `--gpu-device N` to pin a device. Set `VKLLM_SPEECH_TOKEN` to require bearer authentication. See [HTTP and original-service comparison commands](NATIVE_SERVICES.md#native-gigaam-and-omnivoice).

## Scope and comparison

The native path handles a single utterance up to 30 seconds. It does not automatically detect language, run VAD, segment long recordings, stream partial results, or switch languages within a listener. Supply audio suitable for the model's 16 kHz mono input. The graph's minimum input and frame constraints are documented in [GIGAAM_GRAPH.md](GIGAAM_GRAPH.md).

For comparison with AI-Guide's full-context GigaAM worker, use identical WAV clips, explicit language and equivalent model revision. Compare transcript text, punctuation, casing and span boundaries. Record cold startup and warm request times separately. For HTTP compare the same request interval. Report audio duration, real-time factor (elapsed time divided by audio duration), execution device and precision. Compare CPU and Vulkan on identical audio.

The commands and output parity still need owner validation.
