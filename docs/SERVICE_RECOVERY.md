# Phase 1.6 — service limits and recovery

Every text API uses one active model callback. Admitted waiters get the engine in validated enqueue order. Health and metadata skip the model queue but still need a connection handler. A conversation slot stores state. It cannot execute a second generation concurrently.

| Text service limit | Default, `--server-queue 0` | Explicit `--server-queue N`, 1–64 |
|---|---|---|
| Live handlers including control requests | 16 | N + 5 |
| Waiting jobs | Within handler cap, no fixed model wait timeout | N with 120 s maximum wait |
| Maximum header and body | 64 KiB and 128 MiB | 64 KiB and 8 MiB |
| Intake deadline | 120 s total with idle limits of 15 s for headers and 60 s for body reads | 30 s total |
| Per logical send | 30 s | 5 s |
| Poll interval for waiters | 10 ms | 50 ms |

Overload before parsing gets a best-effort 503 followed by close. A full or expired engine queue returns a 503 API error while the socket is usable. A failed intake can close without a response. Retrying after partial output can duplicate work. The service never automatically replays that request.

A confirmed disconnect removes a waiting job or cancels active work at the next safe check. A client may finish writing and still receive a response. A write half-close alone cannot establish cancellation. After a stream starts, a later failure cannot retract sent bytes. A response buffer failure discards incomplete text. The limits above bound handlers and individual operations. They provide neither a process-wide memory quota nor a deadline on active inference.

[Speech and video](NATIVE_SERVICES.md) use a separate transport with bounded handlers and a single occupied request. Speech checks cancellation around input conversion and CPU projection groups. Video isolates rendering in a worker and checks deadlines during rendering and delivery. An in-process device call may still block until the driver returns. Device failure and state recovery require separate PC verification. Do not reuse uncertain device state or retry a partial stream.

### Vulkan request failures

Check `gpu_failed` before publishing draft state, reusing a checkpoint or consuming results. A failed submit, device loss or failed wait invalidates that handle for later requests. The service must discard the affected generation. Never reissue a partially streamed response. CPU recomputation is limited to eligible operations with intact inputs and safe completion. Explicit placement requirements still apply.

Close and reload for a new request after a retired failure. An uncertain completion quarantines the Vulkan resources and blocks new device opens in the process. Restart the process in that case. The [Vulkan recovery notes](VULKAN_ACCOUNTING.md) explain the per-fence timeout and owner checks.

See [owner checks](PHASE_1_VALIDATION.md#owner-evidence-sequence) and the [queue examples](FULL_GUIDE.md).
