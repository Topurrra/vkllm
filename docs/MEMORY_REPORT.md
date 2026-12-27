# Comparing planned and loaded memory

For a local text model using the metadata-based Auto planner, add `--auto-explain`. The report goes to standard error. Dry runs stop after planning. Normal text loads report again after the target and any external draft are loaded. This view does not turn on the memory-pressure controller, change placement, wait for the GPU or add per-token sampling.

## Phase 1.4 — compare across runtimes

Place `--memory-report` first to collect measurements without enabling Auto, calibration or cache eviction. For example, `vkllm --memory-report --animate ...` or `vkllm --memory-report --transcribe ...`. Keep the flag before mode selectors. Logs go to standard error. Additional model reports depend on the loader.

- `MEMORY_PROCESS` reports process ID, route and boundary. RSS and its OS high-water mark include resident mapped pages. Mapped views count successful vkllm file mappings by extent, including simultaneous views of the same file. Their peak is process lifetime. They exclude external library mappings. Neither peak is a request delta. Never add these fields to one another.
- `MEMORY_SESSION` separates parked state and replay storage from shared pages and live token capacity. The Auto upper bound allows 32 optional replay entries and one replacement of up to 512 KiB each. Scoped mode skips replay. Snapshots and span buffers need independent lifetimes.
- `MEMORY_NATIVE` labels Lightning's retained host subtotal and DiffusionGemma's workspace estimate alongside the planner's `planned=<bytes>` figure and exact `match=0|1` check. `MEMORY_VIDEO` separates budgeted workspace from tracked tensor bytes. Video HTTP forwards the flag to the rendering child. Read each PID separately. Speech reports process-level measurements. Internal library allocations, tokenizer overhead and transient buffers may lack detailed counters.
- The operator sees start, successful load, completed inference attempts and normal exit as applicable. A forced exit or invalid request may omit later records. The OS peak can include other requests. A dry run reports no model load. No telemetry changes a placement decision. Use `--auto-explain` separately when comparing with a compatible Auto plan.

## Apple Silicon memory readings

Run `./vkllm --memory-report --show-config` from the build directory for startup and exit observations without loading weights. Look for `MEMORY_PROCESS` on standard error. Values are bytes. Unknown fields remain unknown even when another measurement is available.

| Field | Interpretation on macOS |
|---|---|
| `host_total` | Physical memory shared by CPU and integrated graphics. Count this capacity once. |
| `host_free` | Mach free pages excluding speculative pages. |
| `host_available` | Planning estimate from Mach free pages including speculative pages, plus inactive pages capped at the file-backed page count. |
| `phys_footprint` | Current task footprint from Mach. Read independently of RSS and mapped views. |
| `private_commit`, `commit_room` | Unknown on this path. |

The [Mach VM statistics definitions](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h) include speculative pages in the free count. The estimate never adds purgeable pages separately. The inactive and file-backed counts describe overlapping populations. The estimate can overstate immediately reclaimable space, especially if inactive pages are dirty or anonymous. It cannot guarantee an allocation or predict swap.

Smart Auto, host admission checks and the optional pressure controller consume the same availability estimate. A failed or inconsistent Mach observation leaves availability unknown. The controller keeps its existing sample interval and recovery thresholds. The existing shared-pool planner compares the larger of primary and fallback peaks against host room, including overlapping device allocations when applicable. The opt-in [Metal session](MACOS_WORKFLOWS.md) reports one shared workspace separately. It is allocated after CPU model load, outside Auto. Do not add that allocation to observed RSS. Under sustained low pressure the enabled controller drops the workspace at a serialized boundary and continues on CPU. Actual combined peaks and recovery still need device evidence.

## Owner example on Windows

From the repository root, choose the executable you built and a compatible local Qwen3.5 4B model. A temporary empty configuration keeps existing profiles out of the comparison. The following example uses the laptop build and local checkpoint.

```powershell
$exe = '.\build\u56\vkllm-cpu.exe'
$model = '.\qwen3.5-4b-heretic.q4pc'
$config = New-TemporaryFile
$opts = @('--memory-report', '--config', $config.FullName, '-m', $model, '--auto-explain', '--gpu', '0', '--draft-gpu-layers', '0', '--gpu-prefill-only', 'off', '--kv-type', 'q8', '--mtp', 'off', '--fast-scores', 'off', '--repack', 'on')
& $exe @opts --dry-run
& $exe @opts --temp 0 -n 32 -p 'Explain a cache in one sentence.' 2>&1 | Tee-Object -FilePath '.\build\u56\memory-report.txt'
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

Classic text with `--memory-report`, `--auto-explain` or `--memory-pressure on` emits `GPU_ROUTE` at load and serialized generation boundaries. Read the role and reason alongside actual placement. An abandoned setup may also appear before fallback. With a live context, `GPU_EVIDENCE` reports the [Vulkan snapshot](VULKAN_ACCOUNTING.md) once per distinct handle at that boundary. Full 52-layer Vulkan Lightning and head-only Vulkan Lightning also emit `GPU_EVIDENCE` (`role=target` or `role=projection`) at `load-complete`, `turn-end`, and `close` when `--memory-report` is active. CPU-only runs need no device record.

Compare vkllm reservations, their peaks, driver heap use and traffic separately. Two handles on one UUID can observe the same heap. Never sum their driver readings or assume their peaks coincide. Counters may span earlier turns. Missing values in the separate pressure summary remain unknown. Pressure mode can evict optional cached state, so leave it unchanged for matched comparisons.

See the [work split](ENGINEERING_PLAN.md), [forecast accounting](FORECAST_ACCOUNTING.md) and [clone review](INFERENCE_REUSE.md).


The V5 `METAL_DECODE` record reports bytes for directly bound model-owned allocations (`shared_bytes`) separately from additional tentative recurrent banks (`state_extra`). Only the latter adds state storage. Both share the admission budget with the mapped weights and arena. The model owns the primary banks, KV and convolution rings. Rounded ring sizes are counted in host allocation totals. On session teardown, committed alternate state is restored to primary storage before GPU resources are released. For the 18 × 16 × 128 × 128 F32 example, fully eligible tentative banks add 18 MiB. Verify actual footprint, failed admission and pressure teardown on device.
