# English and Russian Nemotron ASR

vkllm can host the AI-Guide English and Russian Nemotron model through the
Sherpa-ONNX 2.0.3 C API. The adapter loads the CPU runtime on demand from an
explicit absolute path. Inference uses Sherpa's ONNX Runtime CPU provider.
The route requires neither CUDA nor a Python environment, and normal builds
have no link dependency on Sherpa or ONNX Runtime. This route uses the upstream
ONNX directory directly. Native `.vklm` packaging and Vulkan execution for
Nemotron are open work.

## Provision the runtime and weights

1. Extract the shared CPU library package for your OS and architecture.
   On Windows x64 use the [2.0.3 x64 library archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MD-Release-no-tts-lib.tar.bz2).
   Keep the included `onnxruntime.dll` alongside `sherpa-onnx-c-api.dll`. The
   MD build uses the Microsoft Visual C++ Redistributable. Linux and macOS
   shared CPU packages are listed on the [Sherpa 2.0.3 release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.3).
2. Use the existing AI-Guide `en-ru` weight directory or fetch the four files
   listed below from the same pinned revision. vkllm checks size and SHA-256
   before opening the models. The startup timing includes that read.
   [Pinned ONNX bundle](https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11/tree/424ce58898995b713f84341f2e1492f9207a26aa)
3. Set the runtime and model paths for the commands below. The downloaded
   model is subject to NVIDIA's model terms. The vendored header and its
   accompanying Apache license are in [src/third_party/sherpa-onnx](../src/third_party/sherpa-onnx).
   [NVIDIA Nemotron model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)

| File | Bytes | SHA-256 |
|---|---:|---|
| `encoder.int8.onnx` | 657,601,518 | `f79c3fcc149f268b54b7d5754bdc2ba5c47c16b1fc70d15728a56f6efbf60ca5` |
| `decoder.int8.onnx` | 14,978,075 | `19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0` |
| `joiner.int8.onnx` | 9,504,438 | `4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce` |
| `tokens.txt` | 131,440 | `729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a` |

## Transcribe

```powershell
$Vkllm = ".\vkllm.exe"
$Sherpa = "C:\speech\sherpa\lib\sherpa-onnx-c-api.dll"
$Models = "C:\speech\models\en-ru"
$English = "C:\speech\samples\english.wav"
$Russian = "C:\speech\samples\russian.wav"
& $Vkllm --transcribe -m $Models --sherpa-library $Sherpa --language en --audio $English
& $Vkllm --transcribe -m $Models --sherpa-library $Sherpa --language ru --audio $Russian
```

Each successful invocation emits one JSON object with `text`, `language` and
`model`. PCM16 WAVE can be mono or stereo at 8–96 kHz and up to 20 seconds.
The HTTP route keeps AI-Guide's 3,900,000-byte WAV limit. It also accepts raw
little-endian 16 kHz mono PCM16 via `audio/pcm` or `application/octet-stream`.
Each listener pins its language.
Final requests use the whole clip, a 6,400-sample silence tail and the
end-of-input signal. Partial requests use at most the last four seconds with
no silence tail. The adapter uses a fresh recognizer stream for every request.

```powershell
& $Vkllm --transcribe -m $Models --sherpa-library $Sherpa --language en --serve --host 127.0.0.1 --port 8092
```

From a second shell, with the same `$English` path, submit the clip to the
warm recognizer. If the listener was started with `VKLLM_SPEECH_TOKEN`, add
the corresponding bearer authorization header.

```powershell
curl.exe --fail-with-body -H "Content-Type: audio/wav" --data-binary "@$English" -w "`n%{time_total}s`n" "http://127.0.0.1:8092/v1/audio/transcriptions?language=en&model=nemotron&mode=realtime&partial=false"
```

## Owner comparison

Use the same pinned model, language, audio and partial setting in both
deployments. Configure the AI-Guide URL as the existing transcription endpoint
and add its normal authorization header if required. Submit the same binary
body and equivalent query options. Compare transcript text against both
implementations and a written reference. Include English and Russian speech,
a near-silent clip that returns an empty transcript, a sub-150 ms clip that
returns an empty transcript, and stereo at a non-16 kHz rate. A truncated WAVE
or clip beyond the duration limit should return HTTP 400 for an otherwise
admitted body. A raw or HTTP body over the route's byte limit may return 413.

For cold comparison, record the CLI's separate load and transcription timings
and application peak resident memory. For warm comparison, start each server
once, send one warm-up request, then repeat the same files at concurrency one.
Compare median and p95 wall time, peak process memory and real-time factor
(request seconds divided by audio seconds). Use the same runtime release,
thread and host limits where possible. Both paths use four Sherpa threads.
AI-Guide also disables ORT inter- and intra-op spinning through a provider
config file. vkllm uses the default CPU provider scheduling; CPU use and latency
may differ. The C preprocessing follows the same rate conversion, gain and
silence policy, with floating-point accumulation differences possible. No
runtime parity or performance results are recorded here.

## Graph and Vulkan work

The published ONNX graph headers and bounded byte ranges show that the encoder
has 128 input features, a 41-frame window with 32-frame shifts, subsampling
factor eight, channel cache metadata `24 × 56 × 1024` and time cache metadata
`24 × 1024 × 8`. The encoder's language prompt IDs are 0 for `en-US` and 11
for `ru-RU`. The decoder has two 640-wide LSTM layers and the joiner combines
1024-wide encoder states and 640-wide predictor states into 13,088 logits.
The tokenizer lists 13,088 IDs including the last ID for blank. The decoder
uses two ORT-specific `com.microsoft::DynamicQuantizeLSTM` operators. The
joiner uses ONNX `DynamicQuantizeLinear` and `MatMulInteger`. Vulkan support
requires a complete encoder inventory, a port or equivalent of the quantized
predictor and joiner with matching quantization behavior, cache progression,
the feature extractor and RNNT decoding. An isolated Vulkan attention kernel
does not establish support for this graph.

With the full local bundle, Python 3.11 or newer can inspect the top-level
operators, input and output types and shapes, initializer types, model
metadata and token ID range offline. It skips raw protobuf weight payloads
unless SHA-256 is requested and never loads a runtime.

```powershell
python tools/inspect_sherpa.py "$Models" --sha256
```
