# Native video, transcription and synthesis services

**Experimental.** The owner has rendered one short Lite video with the earlier CLI. The new HTTP and speech paths still need owner comparisons. The video service uses the renderer in the same executable. The speech service runs one selected recognizer or synthesizer per process. Neither changes the text INI or the existing chat server.

| Mode | Served operation | Required runtime |
| --- | --- | --- |
| `--animate --serve` | Full video and ordered video clips | vkllm plus an FH01 or FH02 model. Optional FFmpeg with libx264 and AAC for MP4. |
| `--transcribe --serve` with AS01 or AS02 | Georgian full utterance | vkllm and a [converted FastConformer](ASR.md). CPU and eligible Vulkan projections. |
| `--transcribe --serve` with GA01 | Formatted Georgian, English or Russian transcription | [GigaAM](GIGAAM.md) with one explicit language per process. |
| `--synthesize --serve` with OV01 | Default Georgian voice to PCM16 WAV | [OmniVoice](OMNIVOICE.md) including its decoder. |
| `--transcribe --serve -m MODEL.tzf.gz --language auto` | 75-language full-context & live partial recognition (`TinyASR`) | [Native C23 TinyASR guide](TINYASR.md). Zero external DLLs, CUDA, or Python required. |

Keep the AI-Guide service for reference voices, multi-span audio, live Georgian partials, automatic language identification, WebSockets, persistent job queues and per-client keys. Use the native services behind the application backend. Do not route traffic from a browser directly to these listeners.

## Start the video service

From the vkllm checkout use a freshly built binary. In the owner build folder, set `$exe = '.\build\native-speech\vkllm.exe'` instead of the root executable in the examples. The commands assume PowerShell and a model you have permission to use. See [deployment restrictions and operating guidance](VIDEO_DEPLOYMENT.md) before using customer media.

~~~powershell
$exe = '.\vkllm.exe'
$model = '.\flashhead-lite-f16.vklm'
$env:VKLLM_FLASHHEAD_TOKEN = [guid]::NewGuid().ToString('N')
& $exe --animate --serve -m $model --host 127.0.0.1 --port 8091 --persistent --gpu auto --auto --progress --timeout 1800
~~~

Supply the same token privately to the backend or second shell. Windows shells already open do not inherit changes from a different shell. For a local comparison it is convenient to set the token once in a parent shell and open another shell from it before starting the listener. Keep secrets out of command histories and logs. The service is plain HTTP. Leave it on loopback. Non-loopback binds require a nonempty service token. Use a protected network and a TLS proxy for a remote deployment. The Host header must identify the bound host and correct port, or the local destination address on a wildcard bind.

* Keep `--animate` first or use `--serve --animate`. Only startup arguments select the model, Vulkan device, CPU threads, operation flags and RAM limit. `--gpu 0` forces CPU and `--gpu -1` requires Vulkan. The isolated device admission and live identity checks remain in the renderer.
* The controller validates the model directory at startup. On the first render it launches the same executable in worker mode. `--persistent` keeps its mapped model, Vulkan context and one prepared portrait across matching requests. Switching between complete-file and streaming requests restarts that worker. A cancelled or failed render is never automatically replayed. A following request can start a fresh worker.
* Omit `--ffmpeg` for AVI. To return MP4, supply an explicit path, for example `--ffmpeg (Get-Command ffmpeg.exe).Source`. The process reads the finished AVI from private local storage. No shell or user-selected input URL is used. Compare the returned MIME type before choosing a filename. FFmpeg is separate from inference.
* The default render and encode timeout is 600 seconds. `--first-clip-timeout` can shorten the first streaming clip budget. Leave that switch out when measuring a slow device. The historical Intel UHD 620 run took 1,230.08 seconds for 24 frames. Even 1,800 seconds may be too short for longer inputs.

## Send a request

In a second shell set `$portrait` and `$wav` to a consented small PNG/JPEG and a short PCM16 WAV. Use a clip around one second for the first measurement. A longer input can require multiple expensive render windows. For the local kiosk sample, these commands only read AI-Guide files and write outputs to the current folder. The trimming command uses a separately installed FFmpeg. With a prepared short WAV, set `$wav` directly and skip trimming.

~~~powershell
$kiosk = "$HOME\Desktop\AI-Guide\Ai\kiosk"
$portrait = "$kiosk\kiosk-flashhead\static\guide.png"
ffmpeg.exe -n -loglevel error -i "$kiosk\public\samples\guide-0-amber.wav" -t 0.96 -ar 16000 -ac 1 -c:a pcm_s16le .\owner-short.wav
$wav = (Resolve-Path .\owner-short.wav).Path
$api = 'http://127.0.0.1:8091'
$auth = @{ Authorization = "Bearer $env:VKLLM_FLASHHEAD_TOKEN" }
Invoke-RestMethod "$api/healthz" -Headers $auth
Invoke-RestMethod "$api/readyz" -Headers $auth
$body = @{
    portrait = [Convert]::ToBase64String([IO.File]::ReadAllBytes($portrait))
    wav = [Convert]::ToBase64String([IO.File]::ReadAllBytes($wav))
    seed = 42
} | ConvertTo-Json -Compress
$id = [guid]::NewGuid().ToString('N')
$headers = $auth + @{ 'X-Request-ID' = $id }
$id
Measure-Command { Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$api/v1/animate" -Headers $headers -ContentType 'application/json' -Body $body -OutFile .\native.avi -TimeoutSec 1900 }
ffprobe.exe -v error -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,sample_rate -of json .\native.avi
~~~

When idle, both health routes should return HTTP 200 with `{"status":"ok"}`. An authenticated HEAD has the same headers and no body. During generation readiness becomes 503 while liveness stays 200. A keyed route without the matching bearer token should return 401. Readiness indicates available capacity and required files. It does not certify a completed render.

For exactly 15,360 input samples at 16 kHz, expect a 512 × 512 video with 24 frames at 25 fps and a mono 16 kHz audio track. AVI carries raw BGR video and PCM16. MP4 carries H.264 and AAC. Audio encoder padding can affect container duration. Without FFprobe, open the complete file locally and check the face, lip motion, audio, orientation and finish.

The server handles at most eight HTTP connections and admits one inference request at a time. Busy generation returns 503. Requests need one Content-Length and one Content-Type. Chunked uploads are unsupported. The 30-second intake includes headers and body. Use a JSON object containing only standard base64 `portrait` and `wav`, optional decimal integer `seed` from 0 to 2147483647 (default 42, digit strings accepted), and optional `"fallback":"audio"`. The limits are 32 MiB for JSON, 12 MiB for image bytes, 8 MiB for WAV, 35 seconds, one or two channels and 8–48 kHz. Malformed data should fail before admission to the renderer. Invalid image content beyond the signature is handled during decoding. A handled pre-response generation or encoding failure can return the original WAV only when requested. Check `X-FlashHead-Fallback: audio` and `audio/wav`. Without fallback expect 504 on deadline or 500 on render failure.

## Interrupt a turn

While a long request is active, use the printed request ID from another authorized shell. Use a fresh ID per request with 1–96 ASCII letters, digits, periods, underscores or hyphens. The ID is separate from authentication.

~~~powershell
$id = Read-Host 'Request ID'
$headers = @{ Authorization = "Bearer $env:VKLLM_FLASHHEAD_TOKEN"; 'X-Request-ID' = $id }
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8091/v1/animate/cancel' -Headers $headers -Body ''
~~~

A matching job returns 200 with `cancelling`. An unknown or completed ID returns 404. The original connection can receive 499 before media headers. After headers, discard incomplete results. A cancellation race can finish a clip already in transit. The server also watches for confirmed transport errors and kills the renderer or encoder on cancellation or deadline. A graceful TCP half-close can remain indistinguishable from a client waiting for video. Use the explicit cancellation route. A stalled driver or OS write can delay retirement. Allow cleanup before retrying a new ID. Use Ctrl+C for shutdown and a service manager for process-tree recovery.

For streaming, use the same payload at `/v1/animate/stream`. Require sequential MIME parts and the terminal boundary as described in the [multipart client rules](VIDEO_DEPLOYMENT.md#multipart-client-rules). After a failure midway the server closes the stream without a success boundary. Never play or save the entire multipart body as one video file.

## Compare against the Python wrapper

Stop the native listener. Use the same binary, GPU flags, exact model, portrait, WAV, seed, persistence mode and timeout. Run the existing wrapper in the server shell.

~~~powershell
python tools/flashhead_server.py --exe $exe --model $model --gpu auto --auto --persistent --progress --timeout 1800 --port 8091
~~~

Repeat the request above with a fresh ID and save to `wrapper.avi`. Use `Get-FileHash .\native.avi, .\wrapper.avi` for a deterministic same-device comparison. Compare decoded frames and audio if hashes differ. For MP4 compare decoded outputs and timing after AAC priming. Repeat with `--gpu 0` on both sides and with `--gpu -1` on each supported Intel, AMD or NVIDIA device. Record any per-operation fallbacks. The Python wrapper remains available for comparison and its separate `--supervise` option. The native listener has no Python runtime dependency.

Measure cold startup, first playable clip and final byte separately. Use the client's multipart reader to time the first complete part. Record at least three warm same-route requests, elapsed seconds, frame count, generated frames per elapsed second, peak working set and GPU memory. Record fallback and cancellations separately. The 25 fps playback rate is independent of rendering speed.

## Compare speech with AI-Guide

Use [TinyASR `.tzf.gz`](TINYASR.md) or [AS01/AS02 conversion and CLI instructions](ASR.md). Launch a dedicated process on port 8092 with the matching language (`--language auto` for TinyASR). Use a different token from the video listener. Raw PCM requests must be little-endian mono PCM16 at 16 kHz. For PCM16 WAV, supported rates are 8–96 kHz with one or two channels. HTTP also enforces AI-Guide's 3,900,000-byte limit on realtime WAV (20 seconds maximum) and 12,000,000-byte limit for full-context WAV (30 seconds); TinyASR accepts up to 64 MiB. Raw limits are 640,000 and 960,000 bytes respectively. The first limit reached wins. The command below uses the conversational Georgian model.

~~~powershell
& $exe --transcribe --serve -m .\ka-conversation.vklm --language ka --gpu auto --port 8092
~~~

In the client shell point `$env:AI_GUIDE_URL` at the original speech server origin and provision the two keys separately. Keep the same clean recording and use a second recording with background speech.

~~~powershell
$clip = (Resolve-Path .\ka.wav).Path
$route = '/v1/audio/transcriptions?language=ka&mode=full-context&model=ka-fastconformer&partial=false'
$audio = @{ Method='Post'; InFile=$clip; ContentType='audio/wav'; UseBasicParsing=$true; TimeoutSec=180 }
$native = @{ Authorization="Bearer $env:VKLLM_SPEECH_TOKEN" }
$original = @{ Authorization="Bearer $env:AI_GUIDE_SPEECH_TOKEN" }
Measure-Command { $a = Invoke-RestMethod @audio -Headers $native -Uri "http://127.0.0.1:8092$route" }
Measure-Command { $b = Invoke-RestMethod @audio -Headers $original -Uri "$env:AI_GUIDE_URL$route" }
$a
$b
~~~

Expect JSON containing `text`, `language` and `model` for ordinary speech. Compare transcript and punctuation with the original deployment, then compare both against a human transcript. On very short or quiet audio expect empty text. For AS02 use `model=nvidia-fastconformer&language=ka&mode=realtime&partial=false`. For the Sherpa adapter use `model=nemotron&mode=realtime&language=en` or `language=ru` with the same language selected at startup. Compare partial and final results separately. Unsupported selections return an error. Request cancellation uses `/v1/audio/transcriptions/cancel` and the matching request ID. Speech cancellation is cooperative between projections or decoder steps. An in-flight driver or external library call has to return first.

Separate cold startup from warm responses. Record the median and slowest of at least five warm runs, audio duration, real-time factor (elapsed seconds divided by audio seconds), peak memory, device, model hash and precision. A factor below 1 indicates faster than the recording duration. Keep the original routing until language quality, failure recovery and latency are acceptable. No runtime comparisons have been run by agents.

## Native GigaAM and OmniVoice

Use a 64-bit build. Only offline conversion needs Python 3.11 or later with NumPy and, for GigaAM, SentencePiece. Runtime inference uses the executable and one package per process. It needs no Python server, CUDA, PyTorch, ONNX Runtime or external codec. Use trusted local snapshots from the revisions in the family guides. The paths below are examples. Conversion checks source hashes and writes a new destination. Preserve the source files. Neither the converter nor the service downloads weights.

~~~powershell
$exe = '.\build\native-speech\vkllm.exe'
python -m pip install numpy sentencepiece
python tools\convert_speech.py gigaam C:\models\full-context -o .\gigaam.vklm
python tools\convert_speech.py omnivoice C:\models\voice-ka --codec C:\models\voice\audio_tokenizer -o .\omni-ka.vklm
& $exe --transcribe -m .\gigaam.vklm --language ka --audio .\ka.wav --gpu 0
& $exe --synthesize -m .\omni-ka.vklm --text 'გამარჯობა!' --output .\ka-cpu.wav --gpu 0
~~~

The expected F32 packages are **3,097,846,848 bytes** with 639 entries for GA01 and **2,546,559,680 bytes** with 449 entries for OV01. These sizes follow from the pinned tensor directories. They exclude runtime workspace, device allocations and source files. The native loader checks the directory and tokenizer. Protect the package separately against payload modification. An inspector report alone cannot establish inference correctness.

Expect formatted transcript JSON on standard output and a new mono 24 kHz PCM16 WAV from synthesis. The CLI will not replace an existing WAV. Repeat with `--gpu -1` and a fresh output name to require Vulkan device setup. Set `--gpu-device N` to pin a device. The default `--gpu auto` can revert to CPU after a device failure. Even a forced device runs unsupported operations on CPU. Look for actual CPU and Vulkan projection counts on standard error. No real-time guarantee applies to either graph.

### Start the listeners

Set `VKLLM_SPEECH_TOKEN` privately in each process and pass the matching bearer to its client. Launch each command in a separate shell. Either server works independently. Stop any prior listener on the same port first. On a laptop start one graph at a time when measuring memory and speed.

~~~powershell
& $exe --transcribe --serve -m .\gigaam.vklm --language ka --port 8092 --gpu auto
& $exe --synthesize --serve -m .\omni-ka.vklm --port 8093 --gpu auto --seed 87021
~~~

The client shell below uses an existing local mono Georgian voice recording. Set `AI_GUIDE_URL` to the original speech server base URL and use its separate credentials for the comparison. To compare voice design, disable reference audio on the reference side and match its instruction to `female, young adult`. A deployed reference WAV changes the task.

~~~powershell
$native = @{Authorization="Bearer $env:VKLLM_SPEECH_TOKEN"}
$original = @{Authorization="Bearer $env:AI_GUIDE_SPEECH_TOKEN"}
$asr = '/v1/audio/transcriptions?mode=full-context&language=ka&model=gigaam&partial=false'
$clip = (Resolve-Path .\ka.wav).Path
$audio = @{Method='Post'; InFile=$clip; ContentType='audio/wav'; TimeoutSec=1800}
Measure-Command { $a = Invoke-RestMethod @audio -Headers $native -Uri "http://127.0.0.1:8092$asr" }
Measure-Command { $b = Invoke-RestMethod @audio -Headers $original -Uri "$env:AI_GUIDE_URL$asr" }
$a
$b
$voice = '/v1/audio/speech'
$body = @{input='გამარჯობა!'; language='ka'; model='omnivoice'; response_format='wav'} | ConvertTo-Json -Compress
$tts = @{Method='Post'; ContentType='application/json'; Body=[Text.Encoding]::UTF8.GetBytes($body); TimeoutSec=1800}
Measure-Command { Invoke-WebRequest -UseBasicParsing @tts -Headers $native -Uri "http://127.0.0.1:8093$voice" -OutFile .\ka-native.wav }
Measure-Command { Invoke-WebRequest -UseBasicParsing @tts -Headers $original -Uri "$env:AI_GUIDE_URL$voice" -OutFile .\ka-original.wav }
~~~

- GigaAM accepts one 20 ms to 30 s span. The shared speech gate returns empty text for clips shorter than 150 ms or below its volume threshold. For `en` and `ru`, change the startup pin, request language and clip together. Expect text, model, language, script labels and one segment covering the clip for spoken text. Empty text has no segments. Script counts describe the output. They cannot identify the input language before decoding. A mismatched selection or partial request returns 400.
- OmniVoice accepts a flat JSON object up to 64 KiB. Supply `input` (1 to 500 UTF-8 characters) and `language: "ka"`. The optional model is `omnivoice` or null, the optional voice is `default` and the only response format is `wav`. Unknown or repeated fields, control tokens and estimated duration above 30 s return 422. The server returns `audio/wav` with `X-Voice-Engine: omnivoice-voice-ka`. Trimming, fades and padding change final duration. Compare decoded duration, pronunciation, pauses, noise and intelligibility. A matching seed does not align native and PyTorch random streams.
- Use the same health and readiness checks as video. Set a unique `X-Request-ID` and cancel via the corresponding POST route suffixed with `/cancel`. Both services serialize work and retain weights. Cancellation is cooperative. Verify a fresh request after interruption and discard incomplete responses. The HTTP listener has no model switching or job queue.
- Measure startup separately. Record the first request, at least five warm wall times, the median, the slowest, device, peak RAM and VRAM. Divide ASR elapsed time by input seconds and TTS elapsed time by returned audio seconds. The native TTS log splits token generation from codec and WAV processing. Compare like intervals. Check [recognition internals](GIGAAM_GRAPH.md), [acoustic token generation](OMNIVOICE_GRAPH.md) and [waveform decoding](OMNI_CODEC.md) when a reference diverges.
