# Comparing planned and loaded memory

For a local text model using the metadata-based Auto planner, add `--auto-explain`. The report goes to standard error. Dry runs stop after planning. Normal text loads report again after the target and any external draft are loaded. This view does not turn on the memory-pressure controller, change placement, wait for the GPU or add per-token sampling.

Native family-specific text, LoopRes and media entry points have separate loaders. This report does not certify their placement. A completed load is not a measurement of a long conversation's peak.

## Owner example on Windows

From the repository root, choose the executable you built and a compatible local Qwen3.5 4B model. A temporary empty configuration keeps existing profiles out of the comparison. The following example uses the laptop build and local checkpoint.

```powershell
$exe = '.\build\u4-final\vkllm-cpu.exe'
$model = '.\qwen3.5-4b-heretic.q4pc'
$config = New-TemporaryFile
$opts = @('--config', $config.FullName, '-m', $model, '--auto-explain', '--gpu', '0', '--draft-gpu-layers', '0', '--gpu-prefill-only', 'off', '--kv-type', 'q8', '--mtp', 'off', '--fast-scores', 'off', '--repack', 'on')
& $exe @opts --dry-run
& $exe @opts --temp 0 -n 32 -p 'Explain a cache in one sentence.' 2>&1 | Tee-Object -FilePath '.\build\u4-final\memory-report.txt'
Remove-Item -LiteralPath $config.FullName
```

The example checks one CPU path. Keep checkpoint, input, context and settings identical when comparing builds. For an integrated or discrete GPU use a Vulkan build, allow device discovery and remove the explicit CPU placement pins. Confirm the selected device before comparing logs. Only use the same checkpoint for direct comparisons.

## Reading the output

- **MEMORY plan** reports the planned pool, context, prompt and decode GPU layer counts, and cache format. A prompt-only layer is eligible for sufficiently large prompt chunks. It need not run for every prompt. The device estimate includes growth overlap. The incomplete mask and Auto notes flag unknown components. A zero estimate with missing evidence is not proof of zero cost.
- **MEMORY components** separates the target file range, planned cache residency, payload before rounding, budget after rounding, attention, recurrence, undo storage, scratch, snapshots, temporary workspace and draft. These fields overlap. Do not sum them to reconstruct a peak. The draft can be an external model or a DFlash sidecar.
- **MEMORY observed** samples process and host counters after load. The OS working set includes resident mapped pages. Private commit and [Windows process commit headroom](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex) are separate quantities. None can be added to the working set to obtain total RAM. Unknown counters print `unknown`.
- **MEMORY target / draft** reports tracked allocation requests. Includes bookkeeping, weight I/O, GGUF, packed weights, CPU KV capacity, convolution, recurrent state, undo, workspace and draft storage. File mappings and prefetch requests are separate. A zero live KV length after load is expected. Treat any overflow flag as invalidating the subtotal. Allocation counts exclude uninstrumented buffers, allocator overhead and OS residency.
- **MEMORY placement** reports loaded dense-layer placement and output head independently. This is eligibility at load time, not a dispatch trace. A changed layer plan can reflect fallback. A reason must come from the backend diagnostic. Compare mapped and repacked payloads, and CPU KV capacity only with matching formats and placement. A match of 1 means equal bytes for that field. Zero needs investigation. Unknown means the comparison is unavailable. KV upper bounds can differ from runtime choices.

### One shared pool

Auto computes two alternative host requirements. The primary path contains host costs, plus device allocations only on a shared-memory route. Optional GPU fallback can overlap CPU storage, upload staging and remaining shared device buffers. The greater of the two requirements drives the host check. The fallback field is unknown when no separate fallback estimate exists. Dedicated VRAM is checked independently. The pool label describes the planning policy. It does not prove a specific BIOS carve-out or live residency.

The CPU forecast JSON adds `host_pool_required_bytes`, `repack_payload_bytes`, `cpu_kv_capacity_bytes` and `cpu_recurrent_capacity_bytes` for priced scenarios. Existing peak fields keep their meanings. Recurrent capacity includes convolution where applicable. Runtime counters separate those two components.

### Limits and next step

Classic text with `--auto-explain` or `--memory-pressure on` emits `GPU_ROUTE` at load and serialized generation boundaries. Read the role and reason alongside actual placement. An abandoned setup may also appear before fallback. With a live context, `GPU_EVIDENCE` reports the [Vulkan snapshot](VULKAN_ACCOUNTING.md) once per distinct handle at that boundary. CPU-only runs need no device record.

Compare vkllm reservations, their peaks, driver heap use and traffic separately. Two handles on one UUID can observe the same heap. Never sum their driver readings or assume their peaks coincide. Counters may span earlier turns. Missing values in the separate pressure summary remain unknown. Pressure mode can evict optional cached state, so leave it unchanged for matched comparisons.

See the [work split](ENGINEERING_PLAN.md), [forecast accounting](FORECAST_ACCOUNTING.md) and [clone review](INFERENCE_REUSE.md).
