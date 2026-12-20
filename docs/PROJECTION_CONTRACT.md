# Shared projection contract

## Shared operation

Use the shared checked F32 operation in [tensor_projection.h](../src/tensor_projection.h) for dense row dimensions, byte counts, finite outputs and CPU/reference comparison. `projection_f32_bytes` validates dimensions and reports plain F32 weight/output bytes without requiring a host weight pointer; this also covers a resident device head.

```text
project_rows(X, W, optional_bias, Y, rows, in, out, weight_type, policy, stop)
Y[r, j] = dot(X[r, 0:in], W[j, 0:in]) + bias[j]
```

`ProjectionStatus` reports invalid dimensions, non-finite output, cancellation and numerical mismatch for the shared helpers. Device unsupported/failure remains the dispatcher's status. `projection_f32_result` checks result finiteness and cancellation; `projection_f32_compare` checks the caller's absolute-plus-relative threshold. `projection_cpu_cancel` runs the shared tiled F16/F32 CPU reference and checks the runtime callback on the calling thread between joined groups of at most 256 tiles. Its output can be partial after cancellation and must be discarded. The legacy signal-flag form remains available for FlashHead. The caller owns stride/layout, aliasing and dispatch policy. A cancelled or failed device operation must not be retried until it has safely ended; discard partial outputs before retry.

## Phase 1.3 — Vulkan dispatch

`gpu_project` consumes contiguous input and weight rows and writes dense F32 output. Its `packed` flag selects the optional raw half-weight pipeline and requires half storage. The shared argument check covers byte arithmetic, alignment, output overlap and cancellation in both builds. A valid CPU-only request returns 1 for reference dispatch. Invalid operands or cancellation return -1. Vulkan also returns 1 for layouts outside the kernel or device limits. It checks finite weights on upload, inputs by tile and every output before copy. Only immutable weights may reuse a cached upload.

Discard partial output on error. Check cancellation before upload, between staging batches and tiles, and after the final fence. Speech and video consumers apply the sampled CPU check. An optional route may recompute a completed, untrusted projection with live original inputs. A sticky device failure aborts the request. The fused attention, convolution and feed-forward paths retain their separate shape rules and sample comparisons.

## Lifetime and cost

- Keep inputs, outputs and optional bias valid through completion. Require disjoint inputs and outputs. A device may retain its own validated weight copy while the session owns it. Never retain a borrowed host pointer beyond its agreed lifetime.
- Check output bytes as `rows × out × sizeof(float)`. For plain F16 or F32 matrices check `out × in × element_bytes`. Price compressed weights using the actual block layout. Limit temporary CPU storage to worker tiles and output buffers.
- [Lightning](../src/nl_model.c) can keep its NVFP4 matrix packed on a compatible Vulkan path. Its logical matrix occupies 189 MiB packed or 1,344 MiB expanded. The fallback, scale table, staging and validation rules are in [Vulkan accounting](VULKAN_ACCOUNTING.md).
- [FlashHead](../src/fh_model.c) uses mapped weights and short-lived batches. Preserve its cancellation points and account for activation workspace, staging, output and device usage. Its limits apply to that session.

## Dispatch and recovery

[Shared CPU code](../src/tensor_projection.c) provides tiled F16/F32 projection, sampled device agreement checks, all-element result-finiteness checks, numerical comparison and bias handling. Keep the packed Lightning CPU decoder: it uses a different weight view, and its GPU weights can remain resident without manufacturing a host tensor view. Attention and fused convolution or feed-forward kernels retain their own semantics.

FlashHead can retry eligible operations when the inputs remain live, the device operation has ended safely and caller policy permits fallback. Lightning uses CPU when no head device is configured. With a GPU head, it compares the first row against the CPU reference and stops on a bad result. Preserve fence checks and device quarantine after uncertain submission.

## Borrowed matrix views

Use `projection_bind` for a validated mapped matrix. Supply the readable weight span in bytes, storage flag (0 for F32 or 1 for F16) and contiguous dimensions. Use `projection_bind_f32` for a raw F32 matrix when the caller guarantees the implied allocation lengths. Neither function owns or copies the weights. X and W may share read-only storage. Y must be disjoint from both. Keep any bias separate from Y through the final addition.

The CPU, Vulkan and CPU-only stub reject invalid dimensions, unaligned pointers, address overflow and overlapping output. The binder also rejects a short weight span and clears the result on failure. A pointer and a shape cannot prove the size of a raw allocation. The loader still owns file bounds and the caller keeps all buffers alive until work completes.

| Consumer | Storage and behavior retained |
|---|---|
| FastConformer | Raw F32, callback cancellation, stop on device disagreement |
| Speech graph | Raw F32, check whether the weights are inside the immutable mapping before allowing upload reuse |
| FlashHead | Checked mapped F16/F32 span or temporary F32, signal cancellation, caller-controlled retry |
| LoopRes | Raw F32, CPU execution, interruption and finite-value check |

The internal C `Projection` structure changed. Rebuild native callers and use a binder instead of passing a `V5Tensor *`. Include the header for the declarations you use. For example, `gpu.h` now treats the model as opaque. The command line, HTTP schema and serialized tensor fields are unchanged. Existing model files require no conversion.

## Owner comparison

Use the same model, inputs and device settings with the pre-refactor revision `b6d2ec4` and the candidate. Compare CPU and selected Vulkan routes separately. Check single-row, odd-size and batched projections, both weight precisions, optional bias, intermediate values and final outputs. Check fallback, interruption, device failure and resource use. Keep Lightning's packed head and GGUF block matrices on their existing paths. For metadata changes, compare model identification, GGUF tokenizer IDs and offline recommendations with the same capacity inputs. Treat unmatched devices or missing models as unverified.

The source build shares checked F32 projection sizes across FlashHead, FastConformer, speech graph projections, LoopRes and Lightning's resident head. FastConformer, speech graph and LoopRes CPU references now use the common cancellation-aware tiled implementation; LoopRes also checks its linear outputs for finite values. FlashHead retains its signal-based interruption path. Lightning's FP32 validation and each GPU runtime's ownership/retry policy remain runtime-specific. No family graph wiring was changed. Runtime/reference comparisons, cancellation and numerical checks across CPU and Vulkan remain owner validation work.
