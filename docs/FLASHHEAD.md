# SoulX-FlashHead in vkllm

For a checkout outside the kiosk project, use `tools/flashhead_local.py --preset portable --exe PATH --portrait IMAGE --audio WAV`. Supply all three paths before model preparation. The default `kiosk` preset retains local example paths. Add `--short` explicitly to trim the example audio.

**Experimental.** A centered portrait and PCM16 WAV drive FlashHead Lite or Pro. Only the earlier Lite path has owner render evidence. One [owner render on Intel UHD 620](#owner-baseline-on-intel-uhd-620) produced a 512 × 512 AVI with audio at 25 frames/s playback. The [new acceleration options](#progress-and-optional-acceleration) await runtime comparison. The native C renderer needs no Python, CUDA, PyTorch, ONNX Runtime or FFmpeg. Conversion uses Python and NumPy. The native HTTP listener also runs without Python. The [owner comparison guide](NATIVE_SERVICES.md) covers the retained Python wrapper. The chat server and INI are independent.

Use a portrait and voice you have permission to animate. Identify generated media when presenting it to others. Use a trusted local client on the same machine.

**Deployment.** Read [model licensing, streaming, recovery and distribution](VIDEO_DEPLOYMENT.md) first. The publisher lists the Pro workflow under Apache 2.0. Keep Lite restricted to research pending separate clearance. Pro and the new streaming path need owner validation. The following Lite instructions reproduce the existing research setup.

## First short clip

Build the current checkout with `build.bat` on Windows or `make` on a supported Unix host. Check `.\vkllm.exe --animate --help` on Windows or `./vkllm --animate --help` on Unix. Older binaries may predate animation. Use the same executable for all commands.

The optional launcher can fetch missing pinned weights, convert them and render a short clip. The example uses PowerShell from the checkout with Python, NumPy and curl available.

```powershell
python tools/flashhead_local.py --exe .\vkllm.exe --portrait portrait.png --audio speech.wav --f16 --short --clean
```

Provide your own files with `--portrait` and `--audio`. Omitting these flags uses one kiosk's example assets under `Desktop/AI-Guide`. The launcher looks for a checkout-local executable under `build/fh-commercial`, then `build/fh-opt`, then `build/fh-native`, then the checkout root. Pass `--exe` explicitly for reproducible comparisons.

Allow around 12.5 GB free for the first `--f16` run. The launcher downloads three files to `hf_download_tmp/flashhead-lite`, verifies them during conversion and reuses `flashhead-lite-f16.vklm` on later runs. Omitting `--f16` selects a separate F32 package. Rerun to resume interrupted transfers where the host supports byte ranges. `--clean` removes only new downloads after successful conversion. `--short` limits output to the first 0.96 seconds. The timestamped AVI goes into the project root by default.

## Convert existing weights

Use a local folder with the three relative paths below. A kiosk installation's **models** directory works if it has this layout. The converter does not need the application, installer, 3D avatar or speaker profile.

| Relative path | Source |
| --- | --- |
| `flashhead/Model_Lite/diffusion_pytorch_model.safetensors` | [SoulX-FlashHead Lite](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/74d81686a7bd750b276ec1ade295bc4077c5868a/Model_Lite) |
| `flashhead/VAE_LTX/diffusion_pytorch_model.safetensors` | [LTX VAE](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/74d81686a7bd750b276ec1ade295bc4077c5868a/VAE_LTX) |
| `wav2vec/model.safetensors` | [Wav2Vec2 base 960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) |

Run from the vkllm checkout. Replace the example paths with local files. Start with F32 for reference comparisons.

```powershell
python tools/convert.py --flashhead-dir .\models flashhead-lite.vklm
```

The optional `--fh-f16` conversion switch narrows tensors of rank two or higher. Vectors stay F32. The default computation remains F32. The runtime `--fp16` switch is independent. Predicted file sizes including alignment and directory are 8,161,974,336 bytes for F32 and 4,083,473,216 bytes for mixed F16. Allow space for a complete temporary file alongside any existing destination. Packaging replaces the destination after writing and flushing.

### Pro with the Wan decoder

Use the same pinned Wav2Vec2 file and replace both Lite inputs with the following files under the conversion root.

- [`flashhead/Model_Pro/diffusion_pytorch_model.safetensors`](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/74d81686a7bd750b276ec1ade295bc4077c5868a/Model_Pro)
- [`flashhead/VAE_Wan/Wan2.1_VAE.pth`](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/tree/74d81686a7bd750b276ec1ade295bc4077c5868a/VAE_Wan)

```powershell
python tools/convert.py --flashhead-dir .\models --fh-variant pro --fh-f16 flashhead-pro-f16.vklm
.\vkllm.exe --animate -m flashhead-pro-f16.vklm --diagnostics --auto
.\vkllm.exe --animate -m flashhead-pro-f16.vklm --portrait portrait.png --audio speech.wav --video pro.avi --gpu auto
```

Alternatively pass `--variant pro` to the optional local launcher to fetch missing inputs explicitly. The sources total about 6.92 GB. Allow extra space for the package and video. The Pro converter verifies the exact SHA-256 before reading Wan ZIP metadata and accepts only the expected storage and tensor records. This is a restricted decoder for the pinned archive. Never replace it with general pickle loading. The graph uses 1,249 tensors and the v5 family tag `FH02`. A Lite package cannot be retagged or converted by replacing just its decoder.

### Package contract

For Lite the converter checks the three sizes and SHA-256 values pinned in the kiosk's `setup.py`. It keeps all 1,245 original tensors, including unused auxiliary heads. Architecture and preprocessing settings are fixed to those revisions. It writes one versioned `.vklm` with magic `VKLLM001`, version 5 and family `FH01`. For both variants the 64-byte header is followed by sorted 128-byte records containing a 96-byte name, rank, six dimensions and half flag. Tensor offsets advance in that order, aligned to 64 bytes. The reader checks the full layout and length before mapping tensor views. The schema fingerprint detects layout mistakes. It cannot authenticate payloads or detect arbitrary changed weight bytes. Load only trusted packages.

## Render locally

This example uses the F32 package from offline conversion. Substitute `flashhead-lite-f16.vklm` if you used the short-clip command above.

```powershell
$exe = '.\vkllm.exe'
& $exe --animate -m flashhead-lite.vklm --portrait portrait.png --audio speech.wav --video reply.avi --gpu auto --seed 42
```

- Put `--animate` first. It bypasses chat configuration, profiles and the text loader. Choose a new AVI filename. An existing file is never overwritten. The renderer attempts to remove partial output after a handled error. Abrupt process termination can leave a partial file.
- Accepts JPEG or PNG up to 12 MiB and 16 million pixels. Images are resized bilinearly and center cropped. Use a centered face without relying on EXIF orientation or face detection.
- Accepts PCM16 mono or stereo WAV from 8 through 48 kHz, longer than zero and at most 35 seconds. The native path mixes down and resamples to 16 kHz. Output is indexed, uncompressed RGB24 AVI with mono PCM16, padded to the last video frame. It costs about 19.7 MB per second, up to about 690 MB per request.
- `--gpu auto` attempts Vulkan and recomputes a failed projection on the CPU. `--gpu 0` forces CPU. `--gpu -1` or an explicit `--gpu-device N` requires Vulkan for eligible projections and fails on device or numerical errors. Small and unaligned operations still use CPU. `-t N` selects CPU workers. `--seed` accepts 0 through 2147483647, default 42.
- Start with under 0.96 seconds of speech. Even a very short request runs one full 33-frame window plus reference encoding. No real-time rate has been established. CPU fallback may take considerable time.

## Progress and optional acceleration

For optional video planning and resource caps use `--auto`, `--ram-limit-mib N` and `--diagnostics` as described in the [deployment guide](VIDEO_DEPLOYMENT.md#resource-limits-and-recovery). To publish indexed clips locally use `--segments --video take.avi`. A new, private directory is recommended. The renderer writes `take.avi.000000.avi`, `take.avi.000001.avi` and so on without creating a master AVI. It closes and publishes each file before preparing the following motion history. A later failure leaves any previously published clips intact. Check the exit status. POSIX segment publishing requires a filesystem supporting hard links.

The native CLI prints elapsed time, stage completion and a rough stage ETA after enough work completes. Audio feature extraction has 20 units, denoising has 120 layer visits and Lite decoding has 46 operations. Progress is throttled between boundaries. A VAE layer at a higher resolution can take much longer than an early layer. An active GPU submission can delay updates. `--no-progress` hides the periodic and chunk lines. Final timing and operation counts stay available.

| Switch | What changes |
| --- | --- |
| No acceleration switches | Original F32 calculations, CPU attention and existing projection backend. Use this as the reference. |
| `--gpu-attention` | Noncausal Vulkan attention for Wav2Vec2 and DiT self/cross-attention. The grouped attention result stays on the device through the output projection. |
| `--gpu-ffn` | Keep the denoiser's hidden rows in Vulkan memory between projections. Add bias and tanh GELU on the GPU. Wav2Vec2 uses a different activation and keeps its own path. |
| `--gpu-conv` | Fuse eligible VAE 1×1×1 and 3×3×3 convolutions, bias and residual addition. Use bounded temporal slabs and spatial tiles directly, avoiding the host-expanded patch matrix. |
| `--fast` | Request all three operations above. This is an experimental selection. Actual speed depends on the GPU, copies and driver. |
| `--fp16` | Separately request native half products for eligible standalone projections using F16 weights. Requires Vulkan `shaderFloat16` and a usable pipeline. Products widen before F32 summation. Fused operations above retain F32 math. |
| `--persistent` | HTTP launcher only. Keep one native model session and the most recent eligible portrait between requests. |

The renderer reports enabled pipelines, then actual operation counts. A supported device can still skip a shape for memory or layout reasons. Fused attention and feed-forward counts are separate from ordinary projection counts. Comparing only Vulkan projection counts across modes can give a misleading result. `--fp16` may change the picture. When a sampled half result disagrees, the renderer disables that path for the session and retries in F32. A GPU submission failure can require CPU recovery in automatic mode. Explicit GPU requirements remain in force. All numerical checks cover only part of the pipeline.

### Short comparison on a laptop or RTX 4060

Use the same build, mixed package, input files, seed, thread count and GPU selection. Keep each output with its log. The launcher reuses an existing `flashhead-lite-f16.vklm` in the checkout. Take the executable and inputs from the machine doing the work. Use `--gpu-device N` to select an explicit Vulkan device when several are present.

```powershell
$common = @('tools/flashhead_local.py', '--exe', '.\vkllm.exe', '--f16', '--short',
            '--portrait', 'portrait.png', '--audio', 'speech.wav', '--seed', '42', '--progress')
python @common --output reference.avi
python @common --fast --output fast.avi
python @common --fast --fp16 --output fast-half.avi
```

Compare the baseline and `--fast` first. Then measure half arithmetic separately. Isolate a regression with just one of the three individual operation switches. Check the actual GPU line, fallback counters, per-stage times, peak host and device memory, talking motion and identity. Confirm longer speech across a chunk boundary before relying on the kiosk. Stop and use the reference settings if quality regresses. No run above is performed automatically.

### Owner baseline on Intel UHD 620

One owner-rendered Windows clip used the earlier reference build, four CPU threads, automatic Vulkan, mixed F16 storage, F32 compute and the short launcher. The 4,083,473,216-byte v5 package contained 1,245 tensors. The saved AVI had 24 frames, 512 × 512, 25 fps and 16 kHz mono sound. That is 0.96 seconds of playback.

| Interval from the original log | Seconds | Share |
| --- | ---: | ---: |
| Input, setup within the renderer and portrait encoding | 20.90 | 1.7% |
| Audio features and denoising together | 778.60 | 63.3% |
| VAE decoding through color, compositing and file completion | 430.58 | 35.0% |
| Total inside the renderer | 1,230.08 | 100% |

This is 20 min 30 s of rendering, about 0.0195 output frames per second. It excludes downloading, conversion and process/device initialization. The earlier path reported 12,837 Vulkan and 25 CPU projections. Those are call counts. CPU attention and other work also took time. One short clip establishes a working example. It cannot establish speed for longer clips, any of the new options or an RTX 4060.

## Loopback API

Start a current native build. The example assumes an unkeyed loopback listener. For a shared machine set a bearer token as described below.

```powershell
.\vkllm.exe --animate --serve -m flashhead-lite.vklm --gpu auto --port 8091 --timeout 1800
```

POST JSON to `http://127.0.0.1:8091/v1/animate`. The `portrait` and `wav` fields contain standard base64 file bytes without a data URL prefix. The optional `seed` has the CLI range. The client cannot select a model, filesystem path, executable, device or URL. Supply a Content-Length, use `application/json` and stay within 32 MiB for the entire body, 12 MiB for the decoded portrait and 8 MiB for decoded WAV. Use ordinary PCM WAV for compatibility across Python versions.

```powershell
$body = @{
    portrait = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path portrait.png).Path))
    wav      = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path speech.wav).Path))
    seed     = 42
} | ConvertTo-Json -Compress
Invoke-WebRequest -UseBasicParsing -Method Post -Uri http://127.0.0.1:8091/v1/animate -ContentType application/json -Body $body -OutFile api-reply.avi -TimeoutSec 1900
```

By default a successful response is `video/x-msvideo`. Pass `--ffmpeg C:\path\to\ffmpeg.exe` to the **server** for H.264/AAC `video/mp4` and save the response as `.mp4`. This requires a local FFmpeg with libx264 and AAC. The example assumes authentication is disabled. To require a bearer token, set `VKLLM_FLASHHEAD_TOKEN` before starting the server and send a matching `Authorization: Bearer …` header. The listener removes this variable from child environments. Keep the service on loopback.

For early playback use [`POST /v1/animate/stream`](VIDEO_DEPLOYMENT.md#multipart-client-rules). The server also supports `--first-clip-timeout`, `/healthz`, `/readyz`, optional original-WAV fallback and [request cancellation](NATIVE_SERVICES.md#interrupt-a-turn). Use your service manager for listener restarts. `--supervise` belongs to the Python comparison wrapper.

The server handles one job at a time. It allows 30 seconds for request intake. The combined render and optional encode deadline defaults to 600 seconds. Use an explicit longer deadline on slow systems. The example above allows 1,800 seconds, longer than the single short UHD 620 observation. Longer clips can require substantially more. Detected resets and explicit cancellation stop the active worker. A graceful close may remain undetectable until a write or the deadline. Errors return JSON, including HTTP 500 on native failure and 504 on timeout.

### Keeping a model and portrait loaded

The default starts a fresh renderer per request. For repeated calls from one trusted local app, use the following after validating the equivalent one-shot flags.

```powershell
.\vkllm.exe --animate --serve -m flashhead-lite-f16.vklm --gpu auto --persistent --progress --timeout 1800
```

Send the same JSON to the same endpoint. The service owns the model, device, flags and temporary files. With `--progress`, native logs appear on the operator's console. The original endpoint returns a complete video. The stream endpoint returns completed pieces. Switching routes restarts the worker. To opt into the new Vulkan operations, add `--fast` when starting the server. Stop and restart the service to change settings or replace the model.

The first request loads the model. The worker can keep one portrait entry, about 3.6 MiB for Lite or 5.25 MiB for Pro for resized RGB and reference latents plus a small random-number state. A hit requires identical prepared pixels and matching backend and computation settings. The audio, diffusion seed and motion history start fresh per job. Restoring the post-encoding noise state keeps later history draws aligned. A renderer failure, bad reply or timeout discards the worker. The next request starts cold. Normal shutdown releases the model. Force-killing the parent during a render can leave the child running until it finishes. Use the normal shutdown path.

Caching saves setup and repeated portrait encoding. Every new recording still requires denoising and decoding. On the baseline clip the entire initial interval accounted for only 1.7% of renderer time.

## What executes

The reference is the [pinned upstream FlashHead implementation](https://github.com/Soul-AILab/SoulX-FlashHead/tree/95eb6daa3fef29601cd72ac57b5dbc25dbc59f8b), with the single-device, eager attention choices from the kiosk's `ampere.patch` and the compositing policy from `render.py`. No code or configuration in AI-Guide is changed.

Both graphs share media handling, the audio encoder, DiT blocks, checked projections, cancellation, cache ownership and the presentation rules. The list below describes Lite.

1. `fh_media.c` reads media. The kiosk repeats the portrait 33 times. The causal encoder in `fh_vae.c` has replicated temporal boundaries and per-voxel normalization, so it computes the identical posterior parameters once. It samples five separate latent frames from them using a dedicated noise stream. One reference latent initializes motion. The full 33-frame encoder remains available for parity comparisons.
2. `fh_wav.c` normalizes an eight-second trailing window padded with initial silence. Seven valid convolutions produce 399 features. The first uses per-channel GroupNorm over time. The upstream interpolation aligns endpoints, so rows 0, 2, …, 398 become 200 rows. Projection, grouped positional convolution and 12 post-norm encoder blocks produce 200 × 12 × 768 features.
3. `fh_dit.c` gathers five audio frames for the first latent and 12 for each subsequent latent. It projects 32 audio tokens per latent, runs 30 transformer blocks with 3D rotary self-attention and frame-specific cross-attention, and performs four shifted denoising steps. Motion latents are fixed at every step.
4. `fh_vae.c` decodes five latent frames into 33 RGB frames. `fh_color.c` matches per-frame Lab statistics to the portrait. The next chunk uses two latents re-encoded from the last nine corrected frames and steered 12% toward the reference. `flashhead.c` blends five overlapping frames, preserves the backdrop, softens motion in longer speech gaps and emits up to 24 new frames per chunk. All-silent clips keep standby motion.
5. The checked Vulkan context reuses device identity checks, the private queue, bounded fence waits and CPU reference operations. The reference path lowers convolutions into matrices. Optional direct convolution, attention and feed-forward paths share staging, memory checks and dispatch. Most tensors remain host-owned. Each operation validates sampled results and checks for nonfinite outputs. These checks cannot prove whole-model correctness.

### What changes in Pro

The validated graph selects a 4 × 8 × 8 temporal and spatial VAE stride. Wan uses its own causal convolutions, attention and channel scaling. Its nine 64 × 64 × 16 latent frames become a 9 × 32 × 32 grid using 2 × 2 patches. The input convolution flattens channels before patch coordinates. The output head emits patch coordinates before channels. The first latent uses five audio centers and subsequent latents use eight each. Five history frames leave 28 new frames per window. The same five-frame seam blend holds uncertain frames until the next window. Stream parts are bounded to 24 frames and can have different lengths. Use the supplied time offsets.

A Pro window has 9,216 attention tokens, compared with 1,280 for Lite. Do not extrapolate Lite timing, memory or quality to Pro. Verify Wan encoder and decoder intermediates and cross-window continuity independently.

The shared convolution dispatcher can stage prior input planes and leading zeros for Wan. Lite retains edge replication. The Wan middle block has one 384-channel spatial attention head, exceeding the Vulkan shader's 128-channel limit. Its attention scores and weighted sums use the CPU implementation shared with Wav2Vec2. Its projections can use Vulkan. The graph retains causal feature history, which can require several GiB at full resolution. The host planner uses provisional stage allowances of 1,280 MiB for Lite and 3,072 MiB for Pro. These are planning inputs, not measured peaks.

## Limits and next work

This is hybrid inference. Normalization, layout changes, sampling, color and media handling still use CPU. Host round trips and synchronous submissions can dominate. The decoder can retain roughly 792 MiB of activation volumes plus scratch, video buffers, mapped weights and driver allocations. Fused residual convolutions can require a temporary output volume for safe retry. Device workspaces and a current weight matrix can remain allocated in a persistent worker. Shared GPU memory consumes host RAM. File size alone cannot predict fit. No measured minimum VRAM or post-change device performance is available.

The current path has no teacher checkpoint, arbitrary architectures, distributed execution, FP8, BF16 accumulation, integer weight quantization, live webcam streaming, concurrent rendering or chat-server integration. Native noise uses a separate implementation from PyTorch. Seeds do not imply identical CUDA samples. Resampling, color arithmetic, F32 accumulation, resize rounding and optional MP4 settings can differ from the kiosk. No face detection, kiosk sharpening filter or automatic deployment is included.

Compare matched intermediate tensors and visual quality before changing defaults. Check lip sync, identity, transitions across chunks, sustained memory use and recovery after interrupted jobs. Keep integer quantization and additional lower-precision kernels deferred pending those results.
