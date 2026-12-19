# Local avatar deployment

This guide covers the experimental v5 animation runtime. A successful build establishes neither visual parity nor interactive speed. The [owner observation](FLASHHEAD.md#owner-baseline-on-intel-uhd-620) is for the original Lite path only. Keep the existing speech and idle display available independently.

## Before a pilot

1. Confirm the exact model, voice, image, generated media and service rights for the deployment. Use consented assets, disclose generated media, and define retention and access rules.
2. The [checkpoint publisher](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B/blob/74d81686a7bd750b276ec1ade295bc4077c5868a/README.md) lists Pro with Wan VAE under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). This is a royalty-free license with conditions including redistribution notices. Preserve the applicable notices, license and modification information for converted files. Check [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) and each pinned input as well.
3. Keep Lite out of commercial deployments pending written clearance. The Lite package uses LTX-Video 0.9. Its [specific license](https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.license.txt#L168) restricts the permitted purpose to research or academic use. Changing the container, compute backend or hosting arrangement does not settle those rights.
4. Have the rights holders approve vkllm redistribution terms. The checkout does not grant a blanket distribution license. Review all linked components, runtime libraries, codecs and upstream notices with the exact build. The optional [FFmpeg binary](https://ffmpeg.org/legal.html) is supplied separately. This project does not infer approval or sign a release.
5. Use a dedicated local account, a private encrypted temporary directory and loopback. Set `VKLLM_FLASHHEAD_TOKEN` in the service environment and keep it in the trusted application backend. Avoid recording portraits, speech, tokens or full request bodies in logs. The native renderer runs locally. Other parts of a kiosk can have their own network dependencies.

## Start and integrate

Build the current checkout. Use an independently verified package produced by the [offline converter](FLASHHEAD.md#convert-existing-weights). This example assumes a Windows build. The executable serves the API and runs the renderer itself. Python 3.10+ is optional for [comparing against the old wrapper](NATIVE_SERVICES.md).

```powershell
$exe = '.\vkllm.exe'
$model = '.\flashhead-pro-f16.vklm'
& $exe --animate -m $model --auto --diagnostics
& $exe --animate --serve -m $model --host 127.0.0.1 --gpu auto --auto --persistent --timeout 1800 --first-clip-timeout 3 --port 8091
```

The three-second first-clip budget illustrates a kiosk fallback policy. Omit it during a slow device evaluation. A slow device can otherwise spend the whole interaction restarting an unfinished renderer. Disable video for that session after a missed deadline and continue with idle plus speech. `--timeout` is the overall rendering and optional encoding budget. Use `--ffmpeg PATH` for independent MP4 clips when the client cannot decode AVI. The media players and UI remain application responsibilities.

| Request | Contract |
| --- | --- |
| `GET` or `HEAD /healthz` | The HTTP listener can respond. |
| `GET` or `HEAD /readyz` | 200 when the job slot is free and the configured files are available. 503 otherwise. This does not establish that the model loads, that GPU work succeeds or that a deadline is achievable. |
| `POST /v1/animate` | Existing complete AVI or MP4 response. |
| `POST /v1/animate/stream` | Same [JSON request and limits](FLASHHEAD.md#loopback-api). Returns `multipart/mixed` with a boundary parameter, one independently playable AVI or MP4 per part. Requires the complete WAV as input. |
| `POST /v1/animate/cancel` | Send an empty body and the matching `X-Request-ID` from the original request. See [interrupt a turn](NATIVE_SERVICES.md#interrupt-a-turn). |

Both generation routes accept an optional JSON field `"fallback":"audio"`. On a handled renderer or encoder error before response headers, that option allows a 200 `audio/wav` reply containing the original WAV with `X-FlashHead-Fallback: audio`. Determine the actual type before playback. Authentication, bad input and admission errors remain errors. If the service is busy, offline or late, play the locally held WAV with the idle image. Use a single playback owner so speech is never doubled.

### Multipart client rules

- Use a streaming HTTP client. Read the boundary from the response. Parse each header block, consume its exact `Content-Length`, then the CRLF. Cap each part at 64 MiB. Do not concatenate standalone files, assume each contains a full window, or pass the multipart URL directly to a video element.
- Verify consecutive `X-Sequence` values from zero, `X-Frame-Offset` and `X-Sample-Offset` from zero, and positive `X-Frame-Count` and `X-Sample-Count`. `X-Frame-Rate` is 25 and `X-Sample-Rate` is 16000. There are 640 timeline samples per emitted frame. The last frame can contain silence padding. The timestamps describe the native timeline before optional AAC priming.
- Queue parts in order and release old buffers promptly. Either play their muxed audio or mute the clips and drive playback from one original WAV clock. For the latter, use frame offsets divided by 25 as start times. Skip stale video if playback falls behind. Never replay speech when changing modes.
- Require the terminal MIME boundary and the expected total frame count, rounded up from the input duration, before marking the full result successful. After a midstream failure the server closes without a terminator. Discard unfinished media and use the idle display. Resume speech from the actual played time if necessary. Do not automatically retry an already audible turn.
- Assign a fresh request ID to each turn. Cancel the previous ID before switching avatars and discard late responses on the client. A confirmed connection error or failed write stops the job. A TCP half-close or silent client can remain indistinguishable from a client awaiting a response until the next write or deadline.

## Resource limits and recovery

One job is admitted at a time. Up to eight active HTTP handlers can coexist. A second admitted connection requesting generation while the job slot is occupied receives 503. Excess connections may close immediately. The intake budget is 30 seconds. Streaming writes also have a 30-second per-part limit within the overall deadline. No request can set executable paths, model selection, processing switches or timeouts.

`--persistent` retains the native session and up to one prepared portrait. It starts cold after a failure or a change between complete and segmented output. The service removes request files on handled completion and failure. In-memory portrait retention lasts until eviction or worker exit. Omit persistence when that is inappropriate.

The native service uses a separate renderer child of the same executable. Use an OS service manager for listener recovery and process-tree cleanup. The retained Python wrapper’s `--supervise` monitors the HTTP accept loop separately from the native worker deadline. On a crash or 30 seconds without a heartbeat it retires the process tree and attempts at most three restarts per five minutes with 1, 2 and 4 second delays. It never replays requests. The Windows child requires job-object assignment. POSIX uses a private process group. If supervision cannot start in the host sandbox, use the system service manager for process-tree cleanup and omit the switch. Forced termination, power loss and filesystem errors can leave temporary files. Set up private storage quotas and supervised cleanup on the host.

`--auto` uses validated graph geometry, physical core count, observed host availability and the checked Vulkan device budget. It leaves one core for the application on machines with more than two cores unless threads are pinned. It only requests optional F32 fusion when sufficient headroom is reported. Manual compute selections win. FP16 products always require explicit opt-in. Reported operations can still fall back on a particular shape. No throughput is inferred from the Q4 probe.

`--ram-limit-mib N` caps the combined size of the mapped model and tracked live tensor payloads, including the portrait cache. Auto also bounds that budget to 80% of available host memory at session start when known. The guard charges the full mapping once. Device allocations, driver, OS, thread stacks, allocator overhead, image decoder, media I/O, application, HTTP and FFmpeg costs are separate. Use an OS job or cgroup for a process-wide ceiling. Keep headroom for shared memory and disk. `--diagnostics` opens the selected device and validates the directory without rendering. It emits machine-readable JSON including unknowns. It can still invoke a driver. A live driver hang is outside the isolated probe.

## Build, install and roll back

The offline builder uses a fixed runtime file list, one platform executable, optional comparison scripts, operating guides, attribution and a SHA-256 manifest. It excludes models, media, converters, personal settings, tokens, Python and FFmpeg. Use a fresh, trusted build and give every build a distinct version. Explicitly supply reviewed legal documents for external distribution. The tool checks their presence and format only.

```powershell
python tools/package_video.py build --exe .\vkllm.exe --version pilot-01 --output pilot-01.zip
python tools/package_video.py install --kit pilot-01.zip --sha256 TRUSTED_DIGEST --root .\releases --internal
```

The default kit is marked `internal-only`. For a reviewed build add `--terms FILE --build-notices FILE` to the build command with the approved UTF-8 texts and omit `--internal` on installation. The result is marked `terms-supplied`. Obtain the archive digest through a separately trusted channel. Hashes alone do not authenticate the publisher. Sign the release through the distributor's normal release process.

Installation verifies the archive and checks every manifest entry before publishing a new `runtime-VERSION` directory. Keep the model outside versioned directories and verify its digest separately. Stop the old listener, select the new directory in the service manager and start its scripts and matching executable together. On failure select the previous directory and known-good model. The installer never changes the live selection or removes a previous version.

## Acceptance before customer deployment

Use matched 5, 15 and 30 second recordings on the actual kiosk with the speech engine and browser running. Record cold and warm time to first audible reply, first playable part, p95 latency, playback underruns, lip sync, peak host and GPU memory, fallback frequency and return to idle. A possible interactive target is p95 under three seconds from WAV readiness to the first playable part and sustained throughput of at least 25 output frames per second. These are targets. Include an eight-hour soak, faults and rollback. Keep the audio-only path available until the chosen hardware, licenses and quality are approved.
