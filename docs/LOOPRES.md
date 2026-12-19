# LoopRes packages and execution plan

**LR2 adds an opt-in manual raw CPU route for canonical LR01 packages.** This route is limited to the pinned Sabi-Noema-1.5 graph and its matching trained adapter. Header recognition, X-ray inspection and graph-layout checks do not establish that a file is executable; the native loader must validate the full package and graph. Generic model readers continue to refuse v6 LR01, and Auto/setup do not select it. The older single-pass Q8 export remains unusable for this route. Changing its version number cannot add the missing pass or trained router.

## What gets converted

The first binding targets [sabicap/sabi-noema-1.5 at 5124b31](https://huggingface.co/sabicap/sabi-noema-1.5/tree/5124b31c9d04218c82623a0bd963a4db5e16ef99). [Source checks](../tools/loopres.py) cover the canonical base and adapter configurations, tokenizer, chat template, 12 base shards and [router payload](https://huggingface.co/sabicap/sabi-noema-1.5/blob/5124b31c9d04218c82623a0bd963a4db5e16ef99/loopres_adapter/adapter.safetensors). The payload is 24,059,400 bytes with LFS SHA-256 `f13eb906d4e923cb829a90147ec4a7a1461331e7da51d958abbc19664f4de119`. The Xet transfer ETag is a different identifier.

The adapter header contains **23 BF16 tensors** even though the model card describes FP32. The converter reuses the existing BF16 decoder to widen each value exactly to F32. It stores nine A/B pairs, two normalization weights, a loop key, relative bias and pseudo weights in the ordinary directory. The [shared checkpoint reader](../tools/checkpoint_io.py) checks names, dimensions, types and complete, non-overlapping extents. The existing quantizer handles the base. LR01 is text only and excludes MTP, vision and extra adapters.

The known Hub ID or a local `loopres_adapter` entry triggers a refusal unless `--loopres` is supplied. Keep the adapter directory when copying a snapshot. A renamed source with all distinguishing files removed or an unrecognized Hub fork may look exactly like a normal model.

## Owner commands

With a complete local snapshot and NumPy installed, run from the repository root and replace the snapshot path. Conversion remains opt-in and does not make the source's older single-pass export runnable.

```powershell
$source = "D:\models\sabi-noema-1.5"
python .\tools\convert.py --loopres --hf-dir $source --dense q8 .\sabi-loopres-q8.vklm
python .\tools\xray.py --loopres-layout .\sabi-loopres-q8.vklm
```

For an intentional large download, replace the conversion line with the following command. It needs `huggingface_hub`. Base shards are processed one at a time and removed from the dedicated download directory unless you pass `--keep`.

```powershell
python .\tools\convert.py --loopres --download sabicap/sabi-noema-1.5 --dense q8 .\sabi-loopres-q8.vklm
```

Use a fresh destination on a filesystem with hard-link support. The converter stages beside it and publishes only after the last verified shard. Inspect any reported source mismatch or space error before retrying. Expect 96 visits, 23 router tensors and `execution_status: not-validated` from X-ray. Offline inspection covers the schedule and router directory. The loader still checks the full native layout.

### Manual raw CPU inference

Use only the converted canonical LR01 file produced from the pinned base and matching adapter above. This is a single raw text request. From the repository root:

```powershell
.\vkllm.exe --loopres -m .\sabi-loopres-q8.vklm --raw -p "Write a short greeting." --gpu 0 --temp 0 -n 16
```

Put `--loopres` first to bypass automatic INI loading. Select the model on the command line. Context defaults to 4,096 tokens (1–8,192), batch to 16 (1–128), and generation to 128 tokens with greedy full scores and F16 KV. Supported controls include `-c`, `-b`, `-n`, `-t`, `--temp`, `--seed`, `--top-k`, `--top-p`, `--presence-penalty`, `--quiet` and `--gpu 0`. The loader should report 64 stored layers and 96 independent visits. A successful run still needs comparison with the patched reference.

The route excludes external profiles, Auto, GPU offload, serving, speculation, images and session reuse. A v6 header alone cannot enable execution. The [native reader](../src/loopres.c) checks the exact canonical graph record, layout, tensor roles and state geometry. Its record digest covers graph metadata only. The converter separately verifies the source weights before quantization. An incompatible or missing router stops loading.

## LR01 layout

The first 16 bytes are `VKLLM001`, little-endian uint32 version 6 and ASCII `LR01`. Starting at byte 16, reuse the classic fields from tensor count through layer types with absolute file offsets. This makes 564 fixed bytes. The next uint32 gives the byte length of a canonical UTF-8 JSON record contained entirely within the first 4,096 bytes. It records the required operation, pinned source, graph schedule, binding config, router names and source/stored types. Weights, tokenizer and directory use the normal writer.

Each span names a half-open physical layer range, pass index and first state slot. The four state offsets are 0, 16, 48 and 80. Mix before logical visits 48, 52, 56, 60, 64, 68, 72, 76 and 80. A repeated visit shares the original weights and owns its own mutable state. There is one token position across all visits.

The CPU path uses two banks of 17 hidden rows per batch element, two width-5,120 scratch rows and one width-128 scratch row. It uses `4 × (36 × 5120 + 128) × max(batch, 17)` bytes of router scratch. The decoder keeps its existing internal 17-row minimum. This excludes model weights, ordinary decoder workspace, KV and recurrent state. The physical weights remain mapped once. Each visit has a separate layer-state entry. A failed chunk discards live sequence state through the ordinary decoder error path.

## First model and evidence

The pinned [adapter configuration](https://huggingface.co/sabicap/sabi-noema-1.5/blob/5124b31c9d04218c82623a0bd963a4db5e16ef99/loopres_adapter/adapter_config.json) and [forward implementation](https://huggingface.co/sabicap/sabi-noema-1.5/blob/5124b31c9d04218c82623a0bd963a4db5e16ef99/vllm-loopres/vllm_loopres/model.py) specify a fixed schedule with learned residual mixing. Routing chooses how to combine hidden states. It does not decide whether to skip a required pass.

| Stored layers, zero-based | Visits per token | Work |
| --- | ---: | --- |
| 0–15 | 16 | Run the prefix once and retain the required residual inputs. |
| 16–47 | 64 | Run the same 32 layers twice. Each pass has eight groups of four layers. Apply the trained router at the second pass's group boundaries and at exit. |
| 48–63 | 16 | Run the final layers once, then the output head. |

The config selects two passes even though the adapter can describe up to three. This is **96 layer visits over 64 distinct layers**. The 50% increase in layer visits is a work count. Runtime also depends on the router, cache traffic, batch and device. Keep all 23 widened router tensors, full independent KV and Gated DeltaNet state for each pass, and the upstream [residual mixing rules](https://huggingface.co/sabicap/sabi-noema-1.5/blob/5124b31c9d04218c82623a0bd963a4db5e16ef99/vllm-loopres/vllm_loopres/loopres_router.py).

**Do not run the existing 27B Q8 export.** Its directory lists 64 layers and no identifiable router tensors. A plain layer walk can produce fluent text while omitting the second pass. Create a fresh LR01 file from the verified base plus matching adapter, then use the explicit manual raw CPU route above. A legacy export with no identifying metadata may be indistinguishable from a normal checkpoint. Do not block every 64-layer file or infer a loop from the filename.

## Delivery order

### LR1 — Identity and conversion implemented, owner checks pending

- Extend the existing versioned text container with a required feature and a validated table of loop spans, visit counts, state policy, router sites, tensor references, precision and supported mixing operations. Select a version or compatibility guard that old readers reject. Keep normal one-visit packages compatible.
- Import the adapter config and payload in the same conversion. Validate all trained shapes, tensor counts, source identity, hidden width, visit bounds, arithmetic and legal execution order. If the source requires looping and the adapter is absent, fail conversion. If a required feature or state policy is unsupported, fail load before allocation or generation. Never silently flatten a required loop.
- Start with the observed fixed-span schedule. Add other policies only with a second real checkpoint and reference outputs. Keep `A_FULL`, group width, rank, window, prelude and exit routing settings in the binding or validated data. They are not device or family defaults.

### LR2 — One visit schedule, independent state (implemented; owner parity pending)

- Compile a bounded list of visits once. Each visit references shared physical weights and a separate logical state owner. For repeated layers, index mutable KV, recurrent and convolution state by sequence, layer and pass. Advance the user-visible token position once per token. A repeated visit must not append another user token or change RoPE position.
- The current implementation is restricted to the manual raw CPU CLI path. It repeats physical layers 16–47 to produce 96 total visits over 64 stored layers, with 96 independent mutable states. It advances the user token position once across visits and applies the learned router at nine boundaries. It does not enable serving, sessions, speculative modes, GPU or automatic placement. Retain the ordinary fast path for models without loops.
- Use a trusted patched reference to compare router inputs, mixtures, intermediate outputs, per-pass state, final logits and greedy IDs. Include a case that visibly differs from a single pass. Stop at the first unexplained mismatch.

### LR3 — Planning, caching and Vulkan

- In Smart Auto count physical weights once, repeated reads per visit, per-pass state, router parameters, residual bank scratch, concurrent sequences and snapshot replacement peaks. Report the selected loop count and required memory. Keep unknown headroom explicit. Forecast layer work and bytes separately from measured latency.
- Bind cache identity to model, schedule, router and state schema. Restore, reset, cancellation and failure must cover every pass. Reject old or incomplete caches. Refuse unsupported spill, partial offload or prefix reuse until each preserves all state.
- Reuse CPU and Vulkan projections. Compare a reference CPU router with any optimized kernel. Permit a fallback only at a clean boundary with coherent state and budgeted transfers. Measure resident memory and latency on CPU, integrated and discrete Vulkan devices before enabling automatic placement.

### LR4 — Speculation and release

Use the [shared SoloSpec recovery contract](SOLOSPEC_RECOVERY.md#delivery-order) for all state owners. Keep speculative modes off until rejected proposals, accepted prefixes and continuation are correct across both passes. Validate each of MTP, external drafts and SoloSpec separately. An uncertain restore aborts the turn and prevents cache publication. Publish a new Sabi conversion only after the owner has verified the exact file and both passes against the patched reference.
