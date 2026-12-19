# Vulkan memory and placement evidence

**Phase A, U4.2 · Partial validation** against `225adf6` on `main`, including the hot-expert policy from `0dad07a`. Scope is the existing Vulkan backend and its CPU-only stub. The snapshot describes one live handle.

## RTX 4060 owner observations

**Validated for close-time accounting only.** The owner ran the Windows Vulkan build corresponding to `be596ed` with traffic reporting enabled, greedy sampling and a 128-token limit. In all four reports, current role and heap totals independently matched reserved bytes. The sum of role contributions at the simultaneous peak matched the reported peak. The Nemotron upload failed after successful allocation.

| Route | Reserved bytes | Peak bytes | Placement and outcome |
|---|---:|---:|---|
| Qwen3.5 4B Auto | 3,610,619,392 | 3,677,728,256 | 32 layers and output head on GPU. Visible answer. |
| Qwen4 35B Auto | 6,540,637,440 | 6,540,637,440 | 40 layers, zero whole expert layers, 1,981 mapped slots and 16 pending. The output head stayed on CPU to preserve the memory margin. |
| Qwen4 35B cache off | 2,960,293,888 | 3,027,402,752 | 40 layers and output head on GPU, zero cache slots. |
| Nemotron Lightning native head before fix | 2,835,377,664 | 2,835,377,664 | Upload failed with device loss. The report suppressed driver budget data. |

Both 35B runs exhausted the token limit during reasoning without a visible answer. These single runs have different head placement and establish no speed or quality comparison. Repeat with reasoning disabled and matched head placement for performance work.

**Implemented / unverified fix.** The native head passed matrix dimensions to the shared sizing helper in the wrong order. Its 10,752-byte weight buffer could not hold the first 16,773,120-byte copy. The corrected one-vector projection requires 1,409,286,144 weight bytes for this checkpoint. The uploader now checks both buffer ranges before each batch. Owner validation of upload, first-step score agreement and generation remains outstanding.

## Integration contract

The complete public C declarations are in [gpu.h](../src/gpu.h). Include it directly. No Vulkan SDK types, handles, borrowed pointers or model paths escape.

```c
int gpu_snapshot(const Gpu *g, GpuSnapshot *out);
```

Call from the context's owning thread after setup and at existing boundaries between requests, after state growth, or before closing. Serialize with every operation, stats reset, reconfiguration and close. Never read the context from a monitoring thread. Publish a copy under the caller's existing synchronization. The snapshot allocates no buffers, records no commands, waits on no fences and resets no counters. It walks heaps, types, uploaded layers and occupied slots. It may query the driver's current memory budget once. Keep it out of the token loop.

| Return | Meaning |
|---|---|
| `GPU_SNAPSHOT_OK` | Inspect the validity fields below. A live handle alone says nothing about successful execution. |
| `GPU_SNAPSHOT_NO_CONTEXT` | Vulkan build, null or unopened context. |
| `GPU_SNAPSHOT_NO_BACKEND` | CPU-only build. |
| `GPU_SNAPSHOT_ARGUMENT` | Null destination. |

Non-OK results clear a supplied destination. Report unavailable metrics as unknown. A zeroed destination from a failed call provides no measurements. Use named fields and rebuild consumers with the same header. The native struct is not a wire format.

**Laptop integration.** In the model owner, sample each distinct live target, separate draft and operation handle once. Keep the return code, sample point, device identity and model revision with each copy. Take the request-end copy before calling `gpu_stats` or `gpu_moe_stats`. Keep a pre-close copy when abandoning a partially initialized handle. Join CPU routing and fallback reasons from the caller, which also knows about rejected devices, later policy decisions and models that never opened Vulkan. Use the existing forecast for predicted costs. No snapshot is an admission rule. Never feed a measured high-water mark back into the placement policy as a guaranteed budget.

## Allocation semantics

All sizes are bytes. `accounting_valid` gates the allocation breakdown and matrix byte totals. On a counter invariant failure the ledger stops updating. `buffer_failures` is the saturating count of unsuccessful buffer constructions, including creation, selection, allocation, binding, required mapping and address lookup. A failed optional attempt can coexist with a successful route.

| Field in `GpuAllocation` | Meaning |
|---|---|
| `requested` | Sum of live allocator inputs. Can include layout alignment, retained capacity and padding. |
| `buffer` | Sum of live Vulkan buffer sizes, including the existing 256-byte minimum for zero requests. |
| `reserved` and `count` | Live explicit Vulkan memory allocation bytes and object count. Reservations include driver-required alignment. Physical page residency is unknown. |
| `device_local`, `host_visible` | Subsets of reserved bytes selected by memory type. They may overlap, including on discrete GPUs. Never add them. |
| `peak_reserved` | Highest simultaneous reservation in this group since handle creation, including short-lived allocations. |

Each successful `vkAllocateMemory` in the buffer path charges one owner. Binding, mapping or address failure unwinds that charge during cleanup. Allocation metadata travels with the buffer on a KV replacement. Both old and new buffers are live until the old one is released. Expert eviction within the pool changes mappings without freeing the pool. Aliased KV readers, tensor views, replay addresses and shared operation I/O have no extra allocation charge.

For valid samples, the sums of role reservations, heap-owned reservations and type reservations each equal `total.reserved`. They describe the same memory. `at_peak[role]` records the composition at the first occurrence of the highest total. Its sum equals `total.peak_reserved`. Independently measured role peaks, heap peaks and peaks of separate contexts can occur at different times.

| Role suffix after `GPU_MEM_` | Physical owners |
|---|---|
| `WEIGHTS` | Layer weight buffers including fully placed experts, vectors and Inkling output parameters. |
| `STATE` | Recurrent, rollback and index state. Inkling visit buffers combine KV and convolution state. |
| `KV` | Standalone attention KV owners, including a live growth replacement. |
| `EXPERT_CACHE` | Gate/up and down pools, including their zero slot and alignment. |
| `STAGING`, `IO` | Upload and expert staging, then exchange buffers including shared operation I/O. |
| `WORKSPACE` | Persistent scratch, grouped expert rows, Inkling scratch and general operation workspace. |
| `TEMPORARY` | Short-lived state transfer buffers and private probe buffers on their own handle. A destroyed probe has no surviving sample. |
| `HEAD`, `HEAD_WORK` | Output projection weights and associated parameters, then device work buffers. Includes native output-only contexts. |
| `DRAFT_WEIGHTS`, `DRAFT_WORK` | DFlash weights and combined state, KV and scratch. |
| `OP_WEIGHTS` | Retained general operation weight capacity. |

Mixed buffers remain whole. Driver-private pipeline memory, command pools, descriptors, CPU allocations, mappings of model files, physical paging, allocator fragmentation outside explicit reservations and process-wide simultaneous peaks are outside this ledger.

## Device and placement

Raw index, UUID, name, vendor, product, driver and API version identify the opened physical device. A zero UUID is unavailable. `kind`, heap flags and type flags use Vulkan numeric encodings. Each memory type points to exactly one heap. Heap class is a topology inference. Discrete device-local heaps are classified dedicated (1), other discrete heaps and integrated or CPU heaps shared (2), other topologies unknown (0). Host visibility alone cannot classify a heap.

`budget_known` gates every heap's raw `budget` and `usage` from the same driver sample. Preserve reported zeros. An absent extension or suppressed query leaves both unknown. Usage is the driver's process estimate and may include other contexts or driver allocations. Never sum repeated samples of the same heap across handles or add usage to owned bytes. Do not interpret a budget as free memory.

- `plan_known` gates the original backend request and placement estimate. Layer and expert arguments can be automatic (-1). Cache requests use MiB. Inkling plans its physical layers together. The original plan can omit later allocations such as the head and can differ from current allocations after resizing or fallback.
- `layers_ready` gates the completed physical upload range `[first_layer,end_layer)`, `model_layers`, whole expert count and bit mask. Bit `l % 64` of word `l / 64` denotes fully resident routed experts. `prefill_only` means the layer route excludes decode. A partial suffix leaves earlier layers outside that GPU route. Layer placement does not imply full graph acceleration.
- `cache_slots` excludes the sentinel. `cache_used` counts assigned slots including pending work. `cache_mapped` counts consistent forward and reverse mappings. `cache_pending` counts side-queue entries, including the `cache_submitted` subset. `cache_lent` is temporary grouped-prefill capacity. These counts overlap. Disabling a cache may leave allocated buffers until close.
- `head_attempted` and `draft_attempted` record setup calls. Ready flags indicate present resources. A released head can also be absent. `head_served` is the existing standard head's request-mode signal. A native head-only context has no decoder upload. `operation_context` indicates the general operation path. `operation_failed`, `completion_unknown` and `device_lost` are positive observations only. Loss reporting covers instrumented submit/wait and private operation errors. Fatal exits may produce no snapshot. Keep existing quarantine and lifetime rules.
- Single formats use `WT_*` or `KV_*` codes, with -1 for unknown or inapplicable. Matrix masks use bit `WT_*`. Layer, draft and head matrix bytes include uploaded values, scales and minima, excluding inter-section alignment, separate vectors and the expert pool. The native head uses an expanded FP32 matrix and FP32 shader path. Immutable operation weights distinguish packed FP16 from expanded FP32. Unknown compute precision stays unknown. KV positions are allocated capacity, not occupied tokens. Mixed state has no separate KV capacity claim.
- `layer_calls` counts entries to the layer and Inkling paths, with replay calls reported separately. Calls do not certify completion. Cache hits, uses and promotions cover the existing `gpu_stats` interval. Grouped CPU/GPU uses and streamed experts cover only grouped prefill since `gpu_moe_stats`. Queue completions count published side-queue work. These existing counters retain their original widths and reset behavior. Compare short, matched intervals and reject wrapped values.
- `traffic_known` gates existing opt-in lifetime counters on the regular path. Upload requests, recorded I/O copy bytes, queue attempts, side-queue subset, failures and host submit/wait seconds have different meanings. Replay can reuse recorded commands. Mapped writes, private operations and physical bus traffic lack complete coverage.

## Owner evidence and acceptance

With `VKLLM_GPU_TRAFFIC=1`, close emits `GPU_MEMORY`, `GPU_PLACEMENT`, one `GPU_HEAP` per heap and `GPU_ALLOCATION` for roles with a nonzero peak. The existing `GPU_TRAFFIC` line remains available for the regular model path. These are per-context diagnostics before teardown. A CPU-only run has no GPU report. A context rejected before initialization may also produce none. Treat missing output as missing evidence.

1. Capture device, driver, OS, revision, flags, model digest, workload, sampling, concurrency, cache state and logs. Compare the same build settings against `225adf6`. Verify identical placement, deterministic output where applicable, and no additional GPU work. Compare cold and warm latency and throughput separately over at least three matched runs. No speed or overhead claim is established.
2. Reconcile the sums above at load, after prefill, after decode, after growth and before close. Check a dense model, MoE with cache enabled and disabled, head-only projection, shared KV, draft and operation paths. Expect zero full expert layers to coexist with nonzero cache use. Verify peak overlap and bounded growth under pressure.
3. Repeat on integrated and discrete devices, missing budget support, partial offload and failed setup. Confirm that CPU-only builds return the stub status through the integration caller. Record loss, failed waits, allocation rollback, cache shrink and cancellation through owner-controlled validation. Never force device loss on a working desktop.

**Gate status.** Compatibility and CPU fallback require owner comparisons. Acceleration, memory, performance, failure recovery and sustained use remain unverified. Backend integration is implemented. Shared request reporting awaits the model owner. Format conversion, tokenizer and new model capabilities are outside this change because the package and generation paths remain unchanged. No upstream implementation or new dependency was imported.
