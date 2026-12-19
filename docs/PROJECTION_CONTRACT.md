# Shared projection contract

## Shared operation

Use the shared checked F32 operation in [tensor_projection.h](../src/tensor_projection.h) for dense row dimensions, byte counts, finite outputs and CPU/reference comparison. `projection_f32_bytes` validates dimensions and reports plain F32 weight/output bytes without requiring a host weight pointer; this also covers a resident device head.

```text
project_rows(X, W, optional_bias, Y, rows, in, out, weight_type, policy, stop)
Y[r, j] = dot(X[r, 0:in], W[j, 0:in]) + bias[j]
```

`ProjectionStatus` reports invalid dimensions, non-finite output, cancellation and numerical mismatch for the shared helpers. Device unsupported/failure remains the dispatcher's status. `projection_f32_result` checks result finiteness and cancellation; `projection_f32_compare` checks the caller's absolute-plus-relative threshold. The caller owns stride/layout, aliasing and dispatch policy. A cancelled or failed device operation must not be retried until it has safely ended; discard partial outputs before retry.

## Lifetime and cost

- Keep inputs, outputs and optional bias valid through completion. Require disjoint inputs and outputs. A device may retain its own validated weight copy while the session owns it. Never retain a borrowed host pointer beyond its agreed lifetime.
- Check output bytes as `rows × out × sizeof(float)`. For plain F16 or F32 matrices check `out × in × element_bytes`. Price compressed weights using the actual block layout. Limit temporary CPU storage to worker tiles and output buffers.
- [Lightning](../src/nl_model.c) decodes packed NVFP4 rows to FP32 in `head_rows`. [Vulkan](../src/gpu_vk.c) streams them into resident buffers in `gpu_nl_head_setup`. Its 131,072 × 2,688 matrix takes 1,409,286,144 bytes before staging and device overhead. Preserve bounded uploads and a single resident copy. An F16 head would require new numerical and admission checks.
- [FlashHead](../src/fh_model.c) uses mapped weights and short-lived batches. Preserve its cancellation points and account for activation workspace, staging, output and device usage. Its limits apply to that session.

## Dispatch and recovery

[Shared CPU code](../src/tensor_projection.c) provides tiled projection, sampled device agreement checks, shared all-element F32 reference comparison and bias/finite checks. Keep the media F16/F32 paths and the packed Lightning CPU decoder. They use different weight views; Lightning's GPU weights can remain resident without manufacturing a host tensor view. Attention and fused convolution or feed-forward kernels retain their own semantics.

FlashHead can retry eligible operations when the inputs remain live, the device operation has ended safely and caller policy permits fallback. Lightning uses CPU when no head device is configured. With a GPU head, it compares the first row against the CPU reference and stops on a bad result. Preserve fence checks and device quarantine after uncertain submission.

## Migration order

1. One integrator owns the shared declarations, checked sizes, statuses and dispatch policy in `tensor_projection.h/.c`.
2. The Lightning owner adapts `nl_model.c`, `gpu.h` and the private resident-head path in `gpu_vk.c`. The media owner can work independently in `fh_model.c` once the contract is fixed.
3. Review dispatch and overlapping peaks together. Before promotion, the owner compares intermediate rows, first-row rejection, forced-device failure, cancellation, device loss, upload counts, peak host/device memory and matched performance on both paths.

The source build now shares size checks across the media paths and Lightning uploads. Lightning uses the common full-result validator and compares its first GPU row at the existing tolerances. The LoopRes router also uses the shared CPU matrix projection and result checker. GPU ownership and retry policy remain with each runtime. Cross-device comparisons are pending.
